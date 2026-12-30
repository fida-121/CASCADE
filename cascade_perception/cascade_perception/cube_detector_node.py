"""Publish markerless cube poses from the shared CASCADE RGB-D stream."""

import json
import time
from threading import Condition, Thread

import cv2
import message_filters
import numpy as np
import rclpy
from cascade_interfaces.msg import CubeState, CubeStateArray
from cv_bridge import CvBridge, CvBridgeError
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener

from .cube_detector_core import COLOR_NAMES, MAX_AGE, Calibration, CubeDetector, Intrinsics, Tracker


PREVIEW_TOPIC = "/cascade/perception/cubes/preview"
PREVIEW_HOLD_SEC = 0.20


class CubeDetectorNode(Node):
    """Process the latest synchronized image pair on a dedicated worker."""

    def __init__(self):
        super().__init__("cube_detector_node")
        calibration_path = self.declare_parameter("calibration_path", "").value
        if not calibration_path:
            raise ValueError("Set calibration_path to the v11 calibration JSON file.")

        self.calibration = Calibration()
        self.calibration.load(calibration_path)
        if any(value is None for value in (
            self.calibration.workspace, self.calibration.plane, self.calibration.T_cam_ws
        )):
            raise ValueError("The calibration JSON must contain a workspace and a fitted plane.")
        if not any(bounds.calibrated for bounds in self.calibration.colors.values()):
            raise ValueError("Calibrate at least one cube color in the v11 app.")

        self.output_frame = "panda_link0"
        self.bridge = CvBridge()
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.preview_mode = self.declare_parameter("preview_mode", False).value
        cube_topic = PREVIEW_TOPIC if self.preview_mode else "/cascade/perception/cubes"
        self.publisher = self.create_publisher(CubeStateArray, cube_topic, 5)
        if self.preview_mode:
            self.raw_publisher = self.create_publisher(CubeStateArray, f"{PREVIEW_TOPIC}/raw", 5)
            self.status_publisher = self.create_publisher(String, f"{PREVIEW_TOPIC}/status", 5)
        self.camera_info = None
        self.info_sub = self.create_subscription(
            CameraInfo, "/cascade/camera/color/camera_info",
            self.receive_camera_info, qos_profile_sensor_data,
        )
        self.color_sub = message_filters.Subscriber(
            self, Image, "/cascade/camera/color/image_raw",
            qos_profile=qos_profile_sensor_data,
        )
        self.depth_sub = message_filters.Subscriber(
            self, Image, "/cascade/camera/aligned_depth/image_raw",
            qos_profile=qos_profile_sensor_data,
        )
        self.sync = message_filters.ApproximateTimeSynchronizer(
            [self.color_sub, self.depth_sub], queue_size=5, slop=0.02,
        )
        self.sync.registerCallback(self.receive_pair)

        self.pending = None
        self.condition = Condition()
        self.stopping = False
        self.detector = None
        self.intrinsics = None
        self.tracker = Tracker() if self.preview_mode else None
        self.worker = Thread(target=self.process_frames, name="cube-detector")
        self.worker.start()
        self.get_logger().info("Waiting for color, aligned depth, and color CameraInfo.")

    def receive_camera_info(self, msg):
        self.camera_info = msg

    def receive_pair(self, color, depth):
        if self.camera_info is None:
            return
        with self.condition:
            self.pending = (color, depth, self.camera_info, time.monotonic())
            self.condition.notify()

    def process_frames(self):
        while True:
            with self.condition:
                self.condition.wait_for(lambda: self.stopping or self.pending is not None)
                if self.stopping:
                    return
                color, depth, info, received_at = self.pending
                self.pending = None

            stamp = Time.from_msg(color.header.stamp, clock_type=self.get_clock().clock_type)
            if not self.is_fresh(stamp, received_at):
                self.get_logger().warn(
                    "Dropping out-of-date image pair. Check camera timestamps and ROS time.",
                    throttle_duration_sec=5.0,
                )
                continue
            try:
                result, raw, status = self.detect_cubes(color, depth, info, stamp, received_at)
                if self.is_fresh(stamp, received_at) and rclpy.ok():
                    self.publisher.publish(result)
                    if self.preview_mode:
                        self.raw_publisher.publish(raw)
                        self.status_publisher.publish(status)
            except (cv2.error, CvBridgeError, ValueError, TransformException) as error:
                self.get_logger().warn(str(error), throttle_duration_sec=5.0)

    def is_fresh(self, stamp, received_at):
        age = (self.get_clock().now() - stamp).nanoseconds / 1e9
        local_age = time.monotonic() - received_at
        return stamp.nanoseconds > 0 and 0 <= age <= MAX_AGE and local_age <= MAX_AGE

    def detect_cubes(self, color, depth, info, stamp, received_at):
        if info.header.frame_id != color.header.frame_id:
            raise ValueError("Color image and CameraInfo frame IDs differ.")
        if (color.width, color.height) != (depth.width, depth.height):
            raise ValueError("Aligned depth dimensions differ from the color image.")
        if (info.width, info.height) != (color.width, color.height):
            raise ValueError("Color CameraInfo dimensions differ from the color image.")
        if depth.encoding != "32FC1":
            raise ValueError(f"Expected 32FC1 aligned depth, received {depth.encoding}.")

        intrinsics = Intrinsics(info.width, info.height, info.k[0], info.k[4], info.k[2], info.k[5])
        if not np.isfinite(info.k).all() or min(intrinsics.fx, intrinsics.fy) <= 0:
            raise ValueError("Color CameraInfo has invalid intrinsics.")
        saved = self.calibration.intrinsics
        if saved and any(
            key not in saved or not np.isclose(
                saved[key], value, atol=(5.0 if key in ("fx", "fy") else 0.5), rtol=0.0
            )
            for key, value in intrinsics.to_dict().items()
        ):
            raise ValueError("Camera intrinsics differ from the calibration JSON. Recalibrate with the active stream.")
        if self.detector is None or intrinsics != self.intrinsics:
            self.detector = CubeDetector(intrinsics, self.calibration.cube_mm)
            self.intrinsics = intrinsics
            if self.tracker is not None:
                self.tracker.reset()

        bgr = self.bridge.imgmsg_to_cv2(color, desired_encoding="bgr8")
        depth_m = self.bridge.imgmsg_to_cv2(depth, desired_encoding="passthrough")
        depth_mm = np.where(np.isfinite(depth_m) & (depth_m > 0), depth_m * 1000.0, 0.0)
        masks = self.detector.segment(bgr, self.calibration, depth_mm)
        detections = self.detector.detect(depth_mm, masks, self.calibration, frame_time=received_at)

        verified = [item for item in detections if item.verified]
        if self.tracker is None:
            strict = [item for item in verified if not item.ambiguous]
            transform = self.lookup_camera_transform(color.header.frame_id, stamp) if strict else None
            return self.to_cube_array(strict, color.header.stamp, transform), None, None

        self.tracker.update(verified, received_at)
        tracked = self.tracker.snapshot(self.calibration, intrinsics, t=received_at)
        observed_colors = {item.color for item in verified}
        now = time.monotonic()
        visible = [
            item for item in tracked
            if item.state != "STALE" and (
                item.color in observed_colors or now - item.measured_at <= PREVIEW_HOLD_SEC
            )
        ]
        transform = self.lookup_camera_transform(color.header.frame_id, stamp) if verified or visible else None
        result = self.to_cube_array(visible, color.header.stamp, transform)
        raw = self.to_cube_array(verified, color.header.stamp, transform)
        status = String()
        status.data = json.dumps({
            "stamp_ns": stamp.nanoseconds,
            "cubes": [
                {
                    "id": item.id,
                    "color": item.color.lower(),
                    "state": item.state,
                    "observed": item.color in observed_colors,
                    "orientation_ambiguous": bool(item.det.ambiguous),
                    "last_observation_age_ms": round((now - item.measured_at) * 1000, 1),
                }
                for item in visible
            ],
        })
        return result, raw, status

    def lookup_camera_transform(self, source_frame, stamp):
        tf = self.tf_buffer.lookup_transform(self.output_frame, source_frame, stamp).transform
        rotation = Rotation.from_quat([tf.rotation.x, tf.rotation.y, tf.rotation.z, tf.rotation.w])
        translation = np.array([tf.translation.x, tf.translation.y, tf.translation.z])
        return rotation, translation

    def to_cube_array(self, detections, stamp, transform):
        result = CubeStateArray()
        result.header.stamp = stamp
        result.header.frame_id = self.output_frame
        if not detections:
            return result

        rotation, translation = transform
        for item in detections:
            cube = CubeState()
            cube.id = COLOR_NAMES.index(item.color) + 1
            cube.color = item.color.lower()
            position = rotation.apply(item.center_cam / 1000.0) + translation
            x, y, z, w = (rotation * Rotation.from_matrix(item.R_cam)).as_quat()
            cube.pose.position.x, cube.pose.position.y, cube.pose.position.z = map(float, position)
            cube.pose.orientation.x = float(x)
            cube.pose.orientation.y = float(y)
            cube.pose.orientation.z = float(z)
            cube.pose.orientation.w = float(w)
            result.cubes.append(cube)
        return result

    def stop(self):
        with self.condition:
            self.stopping = True
            self.condition.notify()
        self.worker.join()


def main(args=None):
    """Run the detector until ROS shuts down."""
    rclpy.init(args=args)
    node = None
    try:
        node = CubeDetectorNode()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.stop()
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
