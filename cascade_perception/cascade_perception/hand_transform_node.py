#!/usr/bin/env python3
"""Transform measured hands and assign persistent IDs in the robot frame."""
from copy import deepcopy
import time
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.time import Time
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from rclpy.executors import ExternalShutdownException
from tf2_ros import Buffer, TransformListener, TransformException
from cascade_interfaces.msg import HandStateArray, HandTrackStatus, HandTrackStatusArray
from cascade_perception.utils.tracking_utils import Detection, HandTracker

NAN = float('nan')


def xyz(point):
    return np.array([point.x, point.y, point.z], dtype=np.float64)


def set_xyz(point, vector):
    point.x, point.y, point.z = map(float, vector)


def rotation_matrix(q):
    a = np.array([q.x, q.y, q.z, q.w], dtype=np.float64)
    norm = np.linalg.norm(a)
    if not np.isfinite(norm) or norm < 1e-10:
        raise ValueError('Invalid quaternion')
    x, y, z, w = a / norm
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def stamp_seconds(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


def write_stamp(stamp, seconds):
    ns = round(seconds*1e9)
    stamp.sec, stamp.nanosec = divmod(ns, 1_000_000_000)


class HandTransformNode(Node):
    def __init__(self):
        super().__init__('hand_transform_node')
        defaults = dict(source_frame='cascade_camera_color_optical_frame',
                        target_frame='panda_link0', association_gate=0.22,
                        lost_timeout=3.0, prediction_timeout=0.30,
                        reacquisition_gate=0.40, max_velocity_gap=0.15,
                        ambiguity_margin=0.015, handedness_penalty=0.06,
                        measurement_std=0.02, acceleration_std=3.0,
                        input_timeout=0.25)
        for name, value in defaults.items():
            self.declare_parameter(name, value)
        p = lambda name: self.get_parameter(name).value
        self.source_frame, self.target_frame = p('source_frame'), p('target_frame')
        self.input_timeout = p('input_timeout')
        if self.input_timeout <= 0:
            raise ValueError('input_timeout must be positive')
        self.tracker = HandTracker(gate=p('association_gate'), lost_timeout=p('lost_timeout'),
                                   max_velocity_gap=p('max_velocity_gap'),
                                   prediction_timeout=p('prediction_timeout'),
                                   reacquisition_gate=p('reacquisition_gate'),
                                   ambiguity_margin=p('ambiguity_margin'),
                                   handedness_penalty=p('handedness_penalty'),
                                   measurement_std=p('measurement_std'),
                                   acceleration_std=p('acceleration_std'))
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        qos = QoSProfile(depth=1, history=HistoryPolicy.KEEP_LAST,
                         reliability=ReliabilityPolicy.BEST_EFFORT)
        self.hands_pub = self.create_publisher(HandStateArray,
                          '/cascade/perception/hands/robot_frame', qos)
        self.status_pub = self.create_publisher(HandTrackStatusArray,
                           '/cascade/perception/hands/tracking_status', qos)
        self.sub = self.create_subscription(HandStateArray,
                   '/cascade/perception/hands/camera_frame', self.callback, qos)
        self.last_received = time.monotonic()
        self.last_valid_received = self.last_received
        self.last_header = HandStateArray().header
        self.last_header.frame_id = self.target_frame
        self.stale_sent = False
        self.last_report = time.monotonic()
        self.count = self.failed = 0
        self.total_ms = self.max_ms = 0.
        self.create_timer(0.05, self.watchdog)
        self.create_timer(5., self.report)
        self.get_logger().info('Robot-frame tracking initialized: persistent IDs + velocity + occlusion status')

    def transform_measurements(self, msg):
        if not msg.observation_valid or msg.header.frame_id != self.source_frame:
            raise ValueError('Invalid camera observation or frame')
        stamp = Time.from_msg(msg.header.stamp)
        if stamp.nanoseconds <= 0:
            raise ValueError('Invalid acquisition timestamp')
        tf = self.tf_buffer.lookup_transform(self.target_frame, self.source_frame, stamp)
        r = rotation_matrix(tf.transform.rotation)
        t = xyz(tf.transform.translation)
        if not np.isfinite(t).all():
            raise ValueError('Invalid translation')
        output = deepcopy(msg)
        output.header.frame_id = self.target_frame
        detections = []
        for hand in output.hands:
            if len(hand.landmarks) != 21 or len(hand.landmark_valid) != 21:
                raise ValueError('Invalid landmark array length')
            for i, point in enumerate(hand.landmarks):
                v = xyz(point)
                valid = bool(hand.landmark_valid[i] and np.isfinite(v).all())
                hand.landmark_valid[i] = valid
                set_xyz(point, r @ v + t if valid else (NAN, NAN, NAN))
            palm = xyz(hand.palm_center)
            hand.palm_valid = bool(hand.palm_valid and np.isfinite(palm).all())
            palm = r @ palm + t if hand.palm_valid else np.full(3, NAN)
            set_xyz(hand.palm_center, palm)
            hand.tracking_id = 0
            hand.velocity_valid = False
            set_xyz(hand.palm_velocity, (0., 0., 0.))
            detections.append(Detection(palm, hand.handedness,
                              float(hand.handedness_confidence)) if hand.palm_valid else None)
        return output, detections

    def publish_status(self, header, valid, uncertain, stale=False, allow_prediction=True):
        status = HandTrackStatusArray()
        status.header = header
        status.observation_valid = bool(valid)
        status.input_stale = bool(stale)
        status.tracking_uncertain = bool(uncertain or stale or self.tracker.unresolved_loss)
        status.unresolved_loss = self.tracker.unresolved_loss
        for track, state, prediction, std in self.tracker.statuses(
                stamp_seconds(header.stamp), allow_prediction=allow_prediction):
            item = HandTrackStatus()
            item.tracking_id = track.id
            item.state = state
            item.handedness = track.handedness
            write_stamp(item.last_observed_stamp, track.stamp)
            set_xyz(item.last_filtered_palm, track.position)
            item.prediction_valid = prediction is not None and bool(np.isfinite(prediction).all())
            set_xyz(item.predicted_palm, prediction if item.prediction_valid else (NAN, NAN, NAN))
            item.predicted_position_std = std if item.prediction_valid else NAN
            status.tracks.append(item)
        self.status_pub.publish(status)

    def callback(self, msg):
        start = time.perf_counter()
        self.last_received = time.monotonic()
        stamp = stamp_seconds(msg.header.stamp)
        try:
            output, detections = self.transform_measurements(msg)
            if self.tracker.last_stamp is not None and stamp <= self.tracker.last_stamp:
                raise ValueError('Duplicate/out-of-order acquisition timestamp; restart after clock reset')
            assignments, uncertain = self.tracker.step(detections, stamp)
            for i, track in assignments.items():
                hand = output.hands[i]
                hand.tracking_id = track.id
                hand.velocity_valid = track.velocity_valid
                if track.velocity_valid:
                    set_xyz(hand.palm_velocity, track.velocity)
            self.last_header = deepcopy(output.header)
            self.last_valid_received = self.last_received
            self.stale_sent = False
            self.hands_pub.publish(output)
            self.publish_status(output.header, True, uncertain)
            ms = (time.perf_counter() - start)*1000.
            self.count += 1
            self.total_ms += ms
            self.max_ms = max(self.max_ms, ms)
        except (TransformException, ValueError, RuntimeError) as exc:
            self.failed += 1
            self.tracker.step([], stamp, observation_valid=False)
            output = HandStateArray()
            output.header = deepcopy(msg.header)
            output.header.frame_id = self.target_frame
            self.last_header = deepcopy(output.header)
            output.observation_valid = False
            self.hands_pub.publish(output)
            self.publish_status(output.header, False, True, allow_prediction=False)
            self.get_logger().warning(str(exc), throttle_duration_sec=2.0)

    def watchdog(self):
        age = time.monotonic() - self.last_received
        valid_age = time.monotonic() - self.last_valid_received
        if valid_age > self.tracker.lost_timeout and self.tracker.tracks:
            self.tracker.retire_all()
            self.stale_sent = False
        if age <= self.input_timeout:
            return
        self.tracker.mark_missing()
        if self.stale_sent:
            return
        output = HandStateArray()
        output.header = deepcopy(self.last_header)
        output.observation_valid = False
        self.hands_pub.publish(output)
        self.publish_status(output.header, False, True, stale=True, allow_prediction=False)
        self.stale_sent = True
        self.get_logger().warning('Hand observations stale; not a clear workspace')

    def report(self):
        elapsed = time.monotonic() - self.last_report
        avg = self.total_ms / max(self.count, 1)
        self.get_logger().info(f'Tracked: {self.count/elapsed:.1f} FPS | '
                               f'Processing avg: {avg:.2f} ms | Max: {self.max_ms:.2f} ms | '
                               f'Failed: {self.failed} | Live IDs: {list(self.tracker.tracks)} | '
                               f'Unresolved loss: {self.tracker.unresolved_loss}')
        self.count = self.failed = 0
        self.total_ms = self.max_ms = 0.
        self.last_report = time.monotonic()


def main(args=None):
    rclpy.init(args=args)
    node = HandTransformNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
