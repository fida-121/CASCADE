
#!/usr/bin/env python3

import time

import numpy as np
import pyrealsense2 as rs

import rclpy
from rclpy.node import Node
from rclpy.time import Time
from rclpy.qos import qos_profile_sensor_data
from rclpy.executors import ExternalShutdownException

from sensor_msgs.msg import Image, CameraInfo
from cv_bridge import CvBridge


class CameraPublisher(Node):

    def __init__(self):
        super().__init__('camera_publisher')

        # -------------------------------------------------
        # ROS parameters
        # -------------------------------------------------

        self.declare_parameter('width', 1280)
        self.declare_parameter('height', 720)
        self.declare_parameter('fps', 30)

        self.declare_parameter('serial_number', '')
        self.declare_parameter('auto_exposure', True)
        self.declare_parameter('manual_exposure', 500)

        self.declare_parameter(
            'frame_id',
            'cascade_camera_color_optical_frame'
        )

        self.declare_parameter('frame_timeout_ms', 1000)
        self.declare_parameter('max_pair_skew_ms', 25.0)

        self.width = self.get_parameter('width').value
        self.height = self.get_parameter('height').value
        self.fps = self.get_parameter('fps').value

        self.serial = self.get_parameter('serial_number').value
        self.auto_exposure = self.get_parameter('auto_exposure').value
        self.manual_exposure = self.get_parameter('manual_exposure').value

        self.frame_id = self.get_parameter('frame_id').value
        self.timeout = self.get_parameter('frame_timeout_ms').value
        self.max_skew = self.get_parameter('max_pair_skew_ms').value

        # -------------------------------------------------
        # ROS publishers
        # -------------------------------------------------

        self.bridge = CvBridge()

        self.color_pub = self.create_publisher(
            Image,
            '/cascade/camera/color/image_raw',
            qos_profile_sensor_data
        )

        self.depth_pub = self.create_publisher(
            Image,
            '/cascade/camera/aligned_depth/image_raw',
            qos_profile_sensor_data
        )

        self.info_pub = self.create_publisher(
            CameraInfo,
            '/cascade/camera/color/camera_info',
            qos_profile_sensor_data
        )

        # -------------------------------------------------
        # Runtime variables
        # -------------------------------------------------

        self.pipeline = rs.pipeline()
        self.align = rs.align(rs.stream.color)
        self.pipeline_started = False

        self.frame_count = 0
        self.dropped_count = 0
        self.last_report = time.monotonic()
        self.last_warning = 0.0
        self.warned_timestamp = False
        self.last_frame_number = None

    def start_camera(self):

        config = rs.config()

        if self.serial:
            config.enable_device(self.serial)

        config.enable_stream(
            rs.stream.color,
            self.width,
            self.height,
            rs.format.bgr8,
            self.fps
        )

        config.enable_stream(
            rs.stream.depth,
            self.width,
            self.height,
            rs.format.z16,
            self.fps
        )

        self.get_logger().info('Starting RealSense RGB-D streams...')

        profile = self.pipeline.start(config)
        self.pipeline_started = True

        device = profile.get_device()

        self.depth_scale = (
            device.first_depth_sensor().get_depth_scale()
        )

        self.configure_sensors(device)

        # Obtain actual intrinsics for the active RGB stream.
        color_profile = profile.get_stream(
            rs.stream.color
        ).as_video_stream_profile()

        intrinsics = color_profile.get_intrinsics()

        self.camera_info = self.create_camera_info(intrinsics)

        self.get_logger().info(
            f'Camera: {device.get_info(rs.camera_info.name)}'
        )

        self.get_logger().info(
            f'Resolution: {self.width}x{self.height}, '
            f'FPS: {self.fps}'
        )

        self.get_logger().info(
            f'Depth scale: {self.depth_scale} metres/unit'
        )

        self.get_logger().info(
            f'Intrinsics: fx={intrinsics.fx:.3f}, '
            f'fy={intrinsics.fy:.3f}, '
            f'cx={intrinsics.ppx:.3f}, '
            f'cy={intrinsics.ppy:.3f}'
        )

        self.get_logger().info(
            f'Distortion model: {intrinsics.model}'
        )

        # Discard initial frames while camera settings settle.
        for _ in range(15):
            self.pipeline.wait_for_frames(self.timeout)

        self.last_report = time.monotonic()

        self.get_logger().info(
            'CASCADE shared RGB-D publisher ready.'
        )

    def configure_sensors(self, device):

        for sensor in device.query_sensors():

            # Request SDK global timestamps where supported.
            if sensor.supports(rs.option.global_time_enabled):
                try:
                    sensor.set_option(
                        rs.option.global_time_enabled, 1.0
                    )
                except RuntimeError as exc:
                    self.get_logger().warning(
                        f'Could not enable global time: {exc}'
                    )

            name = sensor.get_info(rs.camera_info.name)

            if 'RGB' not in name and 'Color' not in name:
                continue

            if sensor.supports(rs.option.enable_auto_exposure):

                sensor.set_option(
                    rs.option.enable_auto_exposure,
                    float(self.auto_exposure)
                )

            if not self.auto_exposure:

                if sensor.supports(rs.option.exposure):

                    exposure_range = sensor.get_option_range(
                        rs.option.exposure
                    )

                    exposure = float(np.clip(
                        self.manual_exposure,
                        exposure_range.min,
                        exposure_range.max
                    ))

                    sensor.set_option(
                        rs.option.exposure,
                        exposure
                    )

                    self.get_logger().info(
                        f'Manual RGB exposure: {exposure}'
                    )
            else:
                self.get_logger().info(
                    'RGB auto exposure enabled.'
                )

    def create_camera_info(self, intr):

        msg = CameraInfo()

        msg.header.frame_id = self.frame_id

        msg.width = intr.width
        msg.height = intr.height

        coefficients = [float(c) for c in intr.coeffs]

        # Preserve the native distortion model when it differs
        # from the standard ROS Brown-Conrady convention.
        if intr.model == rs.distortion.none:
            msg.distortion_model = 'plumb_bob'
            msg.d = [0.0] * 5

        elif intr.model == rs.distortion.brown_conrady:
            msg.distortion_model = 'plumb_bob'
            msg.d = coefficients

        else:
            msg.distortion_model = (
                'realsense_' + str(intr.model).split('.')[-1]
            )
            msg.d = coefficients

            self.get_logger().warning(
                'Native RealSense distortion model retained. '
                'Downstream deprojection must support this model.'
            )

        msg.k = [
            float(intr.fx), 0.0, float(intr.ppx),
            0.0, float(intr.fy), float(intr.ppy),
            0.0, 0.0, 1.0
        ]

        msg.r = [
            1.0, 0.0, 0.0,
            0.0, 1.0, 0.0,
            0.0, 0.0, 1.0
        ]

        msg.p = [
            float(intr.fx), 0.0, float(intr.ppx), 0.0,
            0.0, float(intr.fy), float(intr.ppy), 0.0,
            0.0, 0.0, 1.0, 0.0
        ]

        return msg

    def get_frame_stamp(self, frame, receipt_time):

        domain = frame.get_frame_timestamp_domain()

        epoch_domains = (
            rs.timestamp_domain.global_time,
            rs.timestamp_domain.system_time
        )

        if domain in epoch_domains:

            timestamp_ns = int(
                frame.get_timestamp() * 1_000_000
            )

            # Reject timestamps that clearly do not match
            # the ROS wall-clock epoch.
            difference = abs(
                receipt_time.nanoseconds - timestamp_ns
            )

            if timestamp_ns > 0 and difference < 5_000_000_000:
                return Time(
                    nanoseconds=timestamp_ns,
                    clock_type=receipt_time.clock_type
                ).to_msg()

        # Fallback: receipt timestamp, not true acquisition time.
        if not self.warned_timestamp:

            self.get_logger().warning(
                'Camera epoch timestamp unavailable. '
                'Using host receipt timestamps.'
            )

            self.warned_timestamp = True

        return receipt_time.to_msg()

    def publish_frame(self):

        frames = self.pipeline.wait_for_frames(self.timeout)
        receipt_time = self.get_clock().now()

        raw_color = frames.get_color_frame()
        raw_depth = frames.get_depth_frame()

        if not raw_color or not raw_depth:
            self.dropped_count += 1
            return

        # Check temporal separation when timestamps share
        # a common domain.
        if (
            raw_color.get_frame_timestamp_domain()
            == raw_depth.get_frame_timestamp_domain()
        ):

            skew_ms = abs(
                raw_color.get_timestamp()
                - raw_depth.get_timestamp()
            )

            if skew_ms > self.max_skew:
                self.dropped_count += 1
                return

        frame_number = raw_color.get_frame_number()

        if frame_number == self.last_frame_number:
            self.dropped_count += 1
            return

        # Align depth pixels to the RGB image.
        aligned_frames = self.align.process(frames)

        color_frame = aligned_frames.get_color_frame()
        depth_frame = aligned_frames.get_depth_frame()

        if not color_frame or not depth_frame:
            self.dropped_count += 1
            return

        color_image = np.asanyarray(
            color_frame.get_data()
        )

        raw_depth_image = np.asanyarray(
            depth_frame.get_data()
        )

        if color_image.shape[:2] != raw_depth_image.shape:
            self.dropped_count += 1
            return

        # Convert RealSense depth units into metres.
        depth_image = (
            raw_depth_image.astype(np.float32)
            * self.depth_scale
        )

        # Never invent depth values for missing measurements.
        depth_image[raw_depth_image == 0] = np.nan

        # All three messages use the same observation timestamp.
        stamp = self.get_frame_stamp(
            raw_color, receipt_time
        )

        color_msg = self.bridge.cv2_to_imgmsg(
            color_image, encoding='bgr8'
        )

        depth_msg = self.bridge.cv2_to_imgmsg(
            depth_image, encoding='32FC1'
        )

        for msg in (color_msg, depth_msg, self.camera_info):
            msg.header.stamp = stamp
            msg.header.frame_id = self.frame_id

        self.color_pub.publish(color_msg)
        self.depth_pub.publish(depth_msg)
        self.info_pub.publish(self.camera_info)

        self.last_frame_number = frame_number
        self.frame_count += 1

    def report_performance(self):

        elapsed = time.monotonic() - self.last_report

        if elapsed >= 5.0:

            actual_fps = self.frame_count / elapsed

            self.get_logger().info(
                f'Published: {actual_fps:.1f} FPS | '
                f'Dropped/rejected: {self.dropped_count}'
            )

            self.frame_count = 0
            self.dropped_count = 0
            self.last_report = time.monotonic()

    def run(self):

        while rclpy.ok():

            rclpy.spin_once(self, timeout_sec=0.0)

            try:
                self.publish_frame()

            except RuntimeError as exc:

                if not rclpy.ok():
                    break

                now = time.monotonic()

                if now - self.last_warning >= 2.0:
                    self.get_logger().error(
                        f'Camera acquisition failed: {exc}'
                    )
                    self.last_warning = now

                # Do not republish stale frames.
                time.sleep(0.1)

            self.report_performance()

    def stop_camera(self):

        if self.pipeline_started:

            try:
                self.pipeline.stop()
            finally:
                self.pipeline_started = False


def main(args=None):

    rclpy.init(args=args)
    node = CameraPublisher()

    try:
        node.start_camera()
        node.run()

    except (KeyboardInterrupt, ExternalShutdownException):
        pass

    finally:
        node.stop_camera()
        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
