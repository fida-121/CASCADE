"""CASCADE milestone 15. Diagnostic clearance from Panda collision bounds to preview spheres."""
import json
import time
from collections import deque

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from scipy.spatial.transform import Rotation
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

from cascade_obstacle_pipeline.robot_self_filter_node import BASE_FRAME, load_shapes

BASE_TOPIC = '/cascade/perception/obstacles/'
MARKER_NS = 'cascade_obstacle_spheres'
MAX_SPHERES = 4096
MAX_SHAPES = 64
MAX_AGE_NS = 350_000_000
BUDGET_S = 0.025


def clearance_to_box(points, rotation, center, half_size, radius):
    """Signed sphere-to-box clearance in metres, using a common sphere radius."""
    local = np.einsum('ij,jk->ik', points - center, rotation)
    delta = np.abs(local) - half_size
    outside = np.maximum(delta, 0.0)
    return np.sqrt(np.einsum('ij,ij->i', outside, outside)) + np.minimum(
        delta.max(axis=1), 0.0) - radius


def pose_components(pose):
    q, p = pose.orientation, pose.position
    rotation = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
    offset = np.array([p.x, p.y, p.z])
    if not np.isfinite(offset).all():
        raise ValueError('Nonfinite marker pose')
    return rotation, offset


class ObstacleDistanceNode(Node):
    def __init__(self):
        super().__init__('obstacle_distance_node')
        self.shapes = []
        self.links = ()
        self.pending = None
        self.last_received = None
        self.next_idle_report = 0.0
        self.timings = deque(maxlen=100)
        self.budget_misses = 0
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self)
        self.status = self.create_publisher(String, BASE_TOPIC + 'minimum_distance_status', 5)
        self.marker_sub = self.create_subscription(
            MarkerArray, BASE_TOPIC + 'spheres', self.receive_markers,
            QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE))
        self.model_sub = self.create_subscription(
            String, '/robot_description', self.receive_model,
            QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                       durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.timer = self.create_timer(0.02, self.process)

    def receive_model(self, message):
        self.shapes, self.links = [], ()
        try:
            shapes = load_shapes(message.data)
            if len(shapes) > MAX_SHAPES:
                raise ValueError(f'Model exceeds {MAX_SHAPES} collision shapes')
            boxes = []
            for shape in shapes:
                local_center = (shape.lower + shape.upper) * 0.5
                center = shape.offset + shape.rotation @ local_center
                half_size = (shape.upper - shape.lower) * 0.5
                boxes.append((shape.link, shape.rotation, center, half_size))
            self.shapes = boxes
            self.links = tuple(sorted({box[0] for box in boxes}))
        except (ValueError, RuntimeError, OSError, KeyError) as error:
            self.get_logger().error(f'Robot collision model unavailable: {error}')

    def receive_markers(self, message):
        for marker in message.markers:
            if marker.action == Marker.DELETEALL or (marker.ns == MARKER_NS and marker.id == 0):
                now = time.monotonic()
                self.pending = (marker, now)
                self.last_received = now

    def report(self, valid, reason, **fields):
        self.status.publish(String(data=json.dumps({
            'valid': valid, 'reason': reason, 'frame_id': BASE_FRAME,
            'budget_misses': self.budget_misses, **fields}, allow_nan=False)))

    def process(self):
        started = time.monotonic()
        if self.pending is None:
            if started >= self.next_idle_report and (
                    self.last_received is None or started - self.last_received > MAX_AGE_NS / 1e9):
                self.next_idle_report = started + 0.5
                self.report(False, 'no fresh sphere marker')
            return

        marker, arrival = self.pending
        stamp = Time.from_msg(marker.header.stamp, clock_type=self.get_clock().clock_type)
        metadata = {'stamp_ns': stamp.nanoseconds, 'sphere_count': len(marker.points)}
        try:
            if marker.action != Marker.ADD or not marker.points:
                raise ValueError('no obstacle spheres in preview')
            if marker.type != Marker.SPHERE_LIST or marker.header.frame_id != BASE_FRAME:
                raise ValueError('unexpected sphere marker type or frame')
            if not 0 < stamp.nanoseconds or not self.fresh(stamp, arrival):
                raise ValueError('sphere observation stale or clock mismatch')
            if len(marker.points) > MAX_SPHERES:
                raise ValueError(f'observation exceeds {MAX_SPHERES} spheres')
            if not self.shapes:
                raise ValueError('robot collision model unavailable')

            transforms = {BASE_FRAME: (np.eye(3), np.zeros(3))}
            for link in self.links:
                if link != BASE_FRAME:
                    transform = self.tf.lookup_transform(BASE_FRAME, link, stamp).transform
                    q, t = transform.rotation, transform.translation
                    transforms[link] = (
                        Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix(),
                        np.array([t.x, t.y, t.z]))
                self.check_budget(started)

            scale = np.array([marker.scale.x, marker.scale.y, marker.scale.z])
            if not np.isfinite(scale).all() or scale[0] <= 0 or not np.allclose(scale, scale[0]):
                raise ValueError('expected a positive uniform sphere scale')
            points = np.array([(p.x, p.y, p.z) for p in marker.points])
            rotation, offset = pose_components(marker.pose)
            points = np.einsum('ij,kj->ik', points, rotation) + offset
            if not np.isfinite(points).all():
                raise ValueError('nonfinite sphere coordinates')

            best = float('inf')
            nearest_link, nearest_index = None, None
            for link, shape_rotation, shape_center, half_size in self.shapes:
                link_rotation, translation = transforms[link]
                distances = clearance_to_box(
                    points, link_rotation @ shape_rotation,
                    translation + link_rotation @ shape_center, half_size, scale[0] * 0.5)
                index = int(distances.argmin())
                distance = float(distances[index])
                if distance < best:
                    best, nearest_link, nearest_index = distance, link, index
                self.check_budget(started)

            if not self.fresh(stamp, arrival):
                raise ValueError('clearance result expired')
            if nearest_index is None or not np.isfinite(best):
                raise ValueError('no finite clearance result')
            latency_ms = (time.monotonic() - started) * 1000
            self.timings.append(latency_ms)
            p95_ms, max_ms = float(np.percentile(self.timings, 95)), max(self.timings)
            self.check_budget(started)
            self.report(True, 'diagnostic sphere-to-box clearance',
                        clearance_m=best, nearest_link=nearest_link,
                        nearest_sphere_center_m=points[nearest_index].tolist(),
                        processing_ms=round(latency_ms, 2),
                        p95_processing_ms=round(p95_ms, 2),
                        max_processing_ms=round(max_ms, 2),
                        observation_age_ms=round((self.get_clock().now() - stamp).nanoseconds / 1e6, 2),
                        **metadata)
        except TransformException:
            if self.fresh(stamp, arrival):
                return
            self.report(False, 'timestamped robot transforms unavailable', **metadata)
        except TimeoutError as error:
            self.budget_misses += 1
            self.report(False, str(error), **metadata)
        except ValueError as error:
            self.report(False, str(error), **metadata)
        self.pending = None

    def fresh(self, stamp, arrival):
        age_ns = (self.get_clock().now() - stamp).nanoseconds
        return 0 <= age_ns <= MAX_AGE_NS and time.monotonic() - arrival <= MAX_AGE_NS / 1e9

    @staticmethod
    def check_budget(started):
        if time.monotonic() - started > BUDGET_S:
            raise TimeoutError('distance computation exceeded 25 ms budget')


def main():
    rclpy.init()
    node = ObstacleDistanceNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
