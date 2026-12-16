"""Publish a preview of voxel spheres from valid, fresh self-filtered clouds."""

import json
import math
import time

import numpy as np
import rclpy
from builtin_interfaces.msg import Duration
from geometry_msgs.msg import Point
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from scipy.spatial import cKDTree
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import ColorRGBA, String
from visualization_msgs.msg import Marker, MarkerArray


class ObstacleSphereNode(Node):
    def __init__(self):
        super().__init__('obstacle_sphere_node')
        self.declare_parameter('voxel_size_m', 0.025)
        self.declare_parameter('radius_padding_m', 0.005)
        self.declare_parameter('sphere_min_persistence_s', 0.6)
        self.declare_parameter('sphere_min_observations', 4)
        self.declare_parameter('sphere_match_radius_m', 0.035)
        self.declare_parameter('sphere_max_gap_s', 0.35)
        self.voxel = float(self.get_parameter('voxel_size_m').value)
        self.padding = float(self.get_parameter('radius_padding_m').value)
        if not np.isfinite([self.voxel, self.padding]).all() or self.voxel <= 0 or self.padding < 0:
            raise ValueError('Voxel size must be positive and padding must be nonnegative.')
        self.radius = math.sqrt(3) * self.voxel / 2 + self.padding
        base = '/cascade/perception/obstacles/'
        self.markers = self.create_publisher(MarkerArray, base + 'spheres', 10)
        self.status = self.create_publisher(String, base + 'spheres_status', 10)
        self.cloud_sub = self.create_subscription(
            PointCloud2, base + 'self_filtered_cloud', self.receive_cloud, qos_profile_sensor_data)
        self.status_sub = self.create_subscription(
            String, base + 'self_filter_status', self.receive_status, 10)
        self.reports = {}
        self.pending = None
        self.last_output = None
        self.cleared = True
        self.history = None
        self.timer = self.create_timer(0.02, self.process)

    @staticmethod
    def stamp_ns(stamp):
        return stamp.sec * 1_000_000_000 + stamp.nanosec

    def receive_status(self, msg):
        try:
            report = json.loads(msg.data)
            self.reports[int(report['stamp_ns'])] = report
            while len(self.reports) > 16:
                del self.reports[next(iter(self.reports))]
        except (ValueError, KeyError, TypeError):
            self.get_logger().warn('Invalid self-filter status.', throttle_duration_sec=2.0)

    def receive_cloud(self, msg):
        self.pending = (msg, time.monotonic())

    def process(self):
        now = time.monotonic()
        if self.pending is not None:
            cloud, received = self.pending
            stamp = self.stamp_ns(cloud.header.stamp)
            report = self.reports.get(stamp)
            if report is not None or now - received > 0.15:
                self.pending = None
                age = (self.get_clock().now() - Time.from_msg(cloud.header.stamp)).nanoseconds / 1e9
                if (not report or not report.get('valid') or cloud.header.frame_id != 'panda_link0'
                        or not 0 <= age <= 0.45):
                    self.clear('Self-filter status or cloud is unavailable or stale.')
                    return
                try:
                    points = point_cloud2.read_points_numpy(
                        cloud, field_names=('x', 'y', 'z'), skip_nans=True).reshape(-1, 3)
                    points = points[np.isfinite(points).all(axis=1)]
                    cells = np.unique(np.floor(points / self.voxel).astype(np.int64), axis=0)
                    centers = (cells.astype(np.float64) + 0.5) * self.voxel
                    candidate_count = len(centers)
                    centers = self.confirm_centers(centers, stamp)
                    self.publish_marker(cloud.header, centers)
                    self.status.publish(String(data=json.dumps({
                        'valid': True, 'frame_id': cloud.header.frame_id, 'stamp_ns': stamp,
                        'input_points': len(points), 'sphere_count': len(centers),
                        'candidate_spheres': candidate_count,
                        'pending_spheres': candidate_count - len(centers),
                        'voxel_size_m': self.voxel, 'sphere_radius_m': self.radius,
                    })))
                    self.last_output, self.cleared = now, False
                except Exception as error:
                    self.clear(f'Sphere conversion failed: {error}')
                    self.get_logger().error(str(error), throttle_duration_sec=2.0)
        if self.last_output is not None and now - self.last_output > 0.6 and not self.cleared:
            self.clear('Filtered cloud stopped.')

    def confirm_centers(self, centers, stamp):
        """Confirm current preview voxels using nearby observations in fresh frames."""
        duration = float(self.get_parameter('sphere_min_persistence_s').value)
        minimum = int(self.get_parameter('sphere_min_observations').value)
        radius = float(self.get_parameter('sphere_match_radius_m').value)
        max_gap = float(self.get_parameter('sphere_max_gap_s').value)
        if (not np.isfinite([duration, radius, max_gap]).all() or duration < 0
                or minimum < 1 or radius <= 0 or max_gap <= 0):
            raise ValueError('Invalid sphere persistence settings.')
        settings = (duration, minimum, radius, max_gap)
        if not len(centers):
            self.history = None
            return centers
        first_seen = np.full(len(centers), stamp, dtype=np.int64)
        observations = np.ones(len(centers), dtype=np.int64)
        if self.history is not None:
            previous_stamp, previous_centers, previous_first, previous_count, previous_settings = self.history
            gap = (stamp - previous_stamp) / 1e9
            if previous_settings == settings and 0 < gap <= max_gap:
                distances, indices = cKDTree(previous_centers).query(
                    centers, k=1, distance_upper_bound=np.nextafter(radius, np.inf))
                matched = np.isfinite(distances)
                first_seen[matched] = previous_first[indices[matched]]
                observations[matched] = previous_count[indices[matched]] + 1
        self.history = (stamp, centers.copy(), first_seen, observations, settings)
        elapsed = (stamp - first_seen) / 1e9
        return centers[(elapsed >= duration) & (observations >= minimum)]

    def publish_marker(self, header, centers):
        marker = Marker()
        marker.header = header
        marker.ns, marker.id = 'cascade_obstacle_spheres', 0
        marker.type, marker.action = Marker.SPHERE_LIST, Marker.ADD
        marker.pose.orientation.w = 1.0
        marker.scale.x = marker.scale.y = marker.scale.z = 2 * self.radius
        marker.color = ColorRGBA(r=1.0, g=0.35, b=0.0, a=0.65)
        marker.lifetime = Duration(sec=0, nanosec=500_000_000)
        marker.points = [Point(x=float(x), y=float(y), z=float(z)) for x, y, z in centers]
        self.markers.publish(MarkerArray(markers=[marker]))

    def clear(self, reason):
        self.history = None
        if not self.cleared:
            marker = Marker()
            marker.header.frame_id = 'panda_link0'
            marker.header.stamp = self.get_clock().now().to_msg()
            marker.ns, marker.id, marker.action = 'cascade_obstacle_spheres', 0, Marker.DELETE
            self.markers.publish(MarkerArray(markers=[marker]))
        self.status.publish(String(data=json.dumps({'valid': False, 'reason': reason})))
        self.cleared = True


def main(args=None):
    rclpy.init(args=args)
    node = ObstacleSphereNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
