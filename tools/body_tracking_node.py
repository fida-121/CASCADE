#!/usr/bin/env python3
"""CASCADE step 1: RGB-only upper-body visibility probe (ROS 2 Humble).
No metric depth, no collision objects, no motion commands.
Run as a standalone script using the existing camera publisher.
"""
import math
import time
from collections import Counter

import cv2
import mediapipe as mp
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from rclpy.executors import ExternalShutdownException
from sensor_msgs.msg import Image

JOINTS = {11: 'L shoulder', 12: 'R shoulder', 13: 'L elbow',
          14: 'R elbow', 15: 'L wrist', 16: 'R wrist'}
ARMS = {'L': (11, 13, 15), 'R': (12, 14, 16)}
COLORS = {'L': (60, 220, 60), 'R': (255, 180, 30)}  # BGR


def classify(lm, width, height, threshold):
    """Return (status, pixel) without clipping off-image landmarks."""
    x, y, v = float(lm.x), float(lm.y), float(lm.visibility)
    if not all(math.isfinite(a) for a in (x, y, v)):
        return 'invalid', None
    if not (0 <= x < 1 and 0 <= y < 1):
        return 'outside', None
    pixel = (min(width - 1, int(x * width)), min(height - 1, int(y * height)))
    return ('visible' if v >= threshold else 'low_visibility'), pixel


class BodyTrackingNode(Node):
    def __init__(self):
        super().__init__('body_tracking_node')
        defaults = {'model_complexity': 1, 'target_fps': 10.0,
                    'input_width': 640, 'visibility_threshold': 0.65,
                    'detection_confidence': 0.6, 'tracking_confidence': 0.6,
                    'publish_debug_image': True}
        for key, value in defaults.items():
            self.declare_parameter(key, value)
        p = lambda key: self.get_parameter(key).value
        self.fps = float(p('target_fps'))
        self.width = int(p('input_width'))
        self.threshold = float(p('visibility_threshold'))
        self.debug = p('publish_debug_image')
        complexity = int(p('model_complexity'))
        if not math.isfinite(self.fps) or not 0 < self.fps <= 30 or self.width < 128:
            raise ValueError('target_fps must be in (0,30]; input_width >= 128')
        if complexity not in (0, 1, 2):
            raise ValueError('model_complexity must be 0, 1 or 2')
        if not all(0 <= float(p(k)) <= 1 for k in ('visibility_threshold', 'detection_confidence', 'tracking_confidence')):
            raise ValueError('Confidence thresholds must be in [0,1]')
        self.bridge = CvBridge()
        self.pose = mp.solutions.pose.Pose(
            static_image_mode=False, model_complexity=complexity,
            smooth_landmarks=True, enable_segmentation=False,
            min_detection_confidence=p('detection_confidence'),
            min_tracking_confidence=p('tracking_confidence'))
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT,
                         durability=DurabilityPolicy.VOLATILE)
        self.pub = self.create_publisher(Image, '/cascade/perception/body/debug_image', qos)
        self.sub = self.create_subscription(Image, '/cascade/camera/color/image_raw', self.on_image, qos)
        self.last_input = None
        self.last_stamp = None
        self.last_start = -math.inf
        self.window_start = time.monotonic()
        self.stats = Counter()
        self.infer_sum = self.infer_max = self.total_sum = self.total_max = 0.0
        self.timer = self.create_timer(5.0, self.report)
        self.get_logger().info(f'Upper-body probe: complexity={complexity}, cap={self.fps:g} Hz, '
                               f'width={self.width}, visibility={self.threshold:g}; RGB ONLY')

    def on_image(self, msg):
        start = time.monotonic()
        self.last_input = start
        self.stats['received'] += 1
        # Latest available input only; no extra Python inference threads or backlog.
        if start - self.last_start < 1.0 / self.fps:
            self.stats['rate_skipped'] += 1
            return
        stamp = (msg.header.stamp.sec, msg.header.stamp.nanosec)
        if self.last_stamp is not None and stamp <= self.last_stamp:
            self.stats['nonmonotonic'] += 1
            return
        self.last_stamp = stamp
        self.last_start = start
        try:
            bgr = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            h, w = bgr.shape[:2]
            if w > self.width:
                bgr = cv2.resize(bgr, (self.width, max(1, round(h*self.width/w))), interpolation=cv2.INTER_AREA)
            h, w = bgr.shape[:2]
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            t = time.monotonic()
            result = self.pose.process(rgb)
            infer = (time.monotonic() - t)*1000
            states = {i: ('no_pose', None) for i in JOINTS}
            pose_found = result.pose_landmarks is not None
            if pose_found:
                landmarks = result.pose_landmarks.landmark
                states = {i: classify(landmarks[i], w, h, self.threshold) for i in JOINTS}
            if self.debug:
                canvas = bgr.copy()
                for side, chain in ARMS.items():
                    color = COLORS[side]
                    for a,b in zip(chain, chain[1:]):
                        if states[a][0] == states[b][0] == 'visible':
                            cv2.line(canvas, states[a][1], states[b][1], color, 3, cv2.LINE_AA)
                    for i in chain:
                        state, xy = states[i]
                        if xy is None:
                            continue
                        col = color if state == 'visible' else (0, 165, 255)
                        cv2.circle(canvas, xy, 5, col, -1 if state == 'visible' else 2, cv2.LINE_AA)
                        label = f'{JOINTS[i]} {landmarks[i].visibility:.2f}'
                        cv2.putText(canvas, label, (max(0, min(w-130, xy[0]+6)), max(14, xy[1]-6)),
                                    cv2.FONT_HERSHEY_SIMPLEX, .42, col, 1, cv2.LINE_AA)
                visible = sum(s == 'visible' for s, _ in states.values())
                cv2.putText(canvas, f'Pose: {"YES" if pose_found else "NO"} | visible joints {visible}/6',
                            (8, 20), cv2.FONT_HERSHEY_SIMPLEX, .5, (255,255,255), 1, cv2.LINE_AA)
                cv2.putText(canvas, f'RGB only | infer {infer:.1f} ms', (8, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, .5, (255,255,255), 1, cv2.LINE_AA)
                out = self.bridge.cv2_to_imgmsg(canvas, encoding='bgr8')
                out.header = msg.header
                self.pub.publish(out)
            self.stats['processed'] += 1
            self.stats['pose'] += int(pose_found)
            for i, (state, _) in states.items():
                self.stats[(i, state)] += 1
            for side, chain in ARMS.items():
                self.stats[side+'complete'] += int(all(states[i][0] == 'visible' for i in chain))
            self.infer_sum += infer
            self.infer_max = max(self.infer_max, infer)
            total = (time.monotonic() - start)*1000
            self.total_sum += total
            self.total_max = max(self.total_max, total)
        except Exception as exc:
            self.stats['failed'] += 1
            if self.stats['failed'] == 1:
                self.get_logger().error(f'Pose processing failed: {exc}')

    def report(self):
        now = time.monotonic()
        dt = now - self.window_start
        n = self.stats['processed']
        if self.last_input is None or now - self.last_input > 1.0:
            self.get_logger().warning('No recent RGB input; debug image may be stale. Coverage UNKNOWN.')
        if n:
            pct = lambda x: 100.0*x/n
            joints = ' | '.join(f'{JOINTS[i]} {pct(self.stats[(i,"visible")]):.0f}%' for i in JOINTS)
            self.get_logger().info(f'Pose: {n/dt:.1f} FPS | Found: {pct(self.stats["pose"]):.1f}% | '
                                   f'Complete L/R: {pct(self.stats["Lcomplete"]):.1f}%/{pct(self.stats["Rcomplete"]):.1f}% | '
                                   f'Inference avg/max: {self.infer_sum/n:.1f}/{self.infer_max:.1f} ms | '
                                   f'Total avg/max: {self.total_sum/n:.1f}/{self.total_max:.1f} ms | '
                                   f'Failed: {self.stats["failed"]} | Rate skipped: {self.stats["rate_skipped"]} | '
                                   f'Nonmonotonic: {self.stats["nonmonotonic"]}')
            self.get_logger().info('Joint visibility (all processed frames): '+joints)
        else:
            self.get_logger().warning(f'No processed pose frames | Received: {self.stats["received"]} | Failed: {self.stats["failed"]}')
        self.stats.clear()
        self.window_start = now
        self.infer_sum = self.infer_max = self.total_sum = self.total_max = 0.0


def main():
    rclpy.init()
    node = None
    try:
        node = BodyTrackingNode()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.pose.close()
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
