#!/usr/bin/env python3
"""Preserve optical-frame range returns or forward one existing OctoMap."""
import json
import math

import numpy as np
import rclpy
from moveit_msgs.msg import PlanningScene
from octomap_msgs.msg import Octomap
from rclpy.node import Node
from rclpy.time import Time
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, PointCloud2, PointField
from std_msgs.msg import Header, String


def stamp_ns(stamp):
    return stamp.sec * 1_000_000_000 + stamp.nanosec


def depth_points(image, intrinsics, stride):
    """Deproject the rectified, color-aligned image without changing its origin."""
    if image.encoding not in ('16UC1', '32FC1'):
        raise ValueError(f'unsupported depth encoding {image.encoding}')
    dtype = np.dtype(('>' if image.is_bigendian else '<') +
                     ('u2' if image.encoding == '16UC1' else 'f4'))
    depth = np.ndarray((image.height, image.width), dtype=dtype, buffer=image.data,
                       strides=(image.step, dtype.itemsize))[::stride, ::stride]
    depth = depth.astype(np.float32)
    if image.encoding == '16UC1':
        depth *= 0.001
    rows, cols = np.nonzero(np.isfinite(depth) & (depth >= 0.15) & (depth <= 2.5))
    z = depth[rows, cols]
    fx, fy, cx, cy = intrinsics
    return np.column_stack(((cols * stride - cx) * z / fx,
                            (rows * stride - cy) * z / fy, z)).astype('<f4')


class MapInput(Node):
    def __init__(self):
        super().__init__('cascade_map_input')
        mode = self.declare_parameter('mode', 'depth').value
        self.heartbeat = self.create_publisher(Header, '/cascade/replan/map_source', 10)
        if self.declare_parameter('clearance_guard', False).value:
            self.clearance = self.create_publisher(Header, '/cascade/replan/clearance', 10)
            self.detour_clearance = self.create_publisher(
                Header, '/cascade/replan/detour_clearance', 10)
            self.detour_min_clearance_m = float(
                self.declare_parameter('detour_min_clearance_m', 0.035).value)
            self.create_subscription(String, '/cascade/avoidance/preview/status',
                                     self.on_clearance, 10)
        if mode == 'depth':
            self.info = None
            self.last_stamp = 0
            self.cloud = self.create_publisher(PointCloud2, '/cascade/replan/mapping_cloud',
                                               qos_profile_sensor_data)
            self.create_subscription(CameraInfo, '/cascade/camera/color/camera_info',
                                     self.on_info, qos_profile_sensor_data)
            self.create_subscription(Image, '/cascade/camera/aligned_depth/image_raw',
                                     self.on_depth, qos_profile_sensor_data)
        elif mode == 'external':
            topic = self.declare_parameter('octomap_topic', '').value
            if not topic or topic == '/planning_scene':
                raise ValueError('supply the existing Octomap message topic')
            self.scene = self.create_publisher(PlanningScene, '/planning_scene', 10)
            self.create_subscription(Octomap, topic, self.on_map, qos_profile_sensor_data)
        elif mode == 'spheres':
            self.scene = self.create_publisher(PlanningScene, '/planning_scene', 10)
            self.sphere_maps = {}
            self.sphere_reports = {}
            self.sphere_min_stamp = 0
            self.last_sphere_stamp = 0
            self.create_subscription(Octomap, '/cascade/replan/sphere_octomap',
                                     self.on_sphere_map, 10)
            self.create_subscription(String, '/cascade/perception/obstacles/spheres_status',
                                     self.on_sphere_status, 10)
        else:
            raise ValueError(f'invalid map mode {mode}')

    def on_clearance(self, status):
        header = Header()
        detour_header = Header()
        try:
            data = json.loads(status.data)
            age = float(data.get('observation_age_ms'))
            state = data.get('state')
            clr = data.get('clearance_m')
            reason = str(data.get('reason', '')).lower()
            sensor_fault = any(k in reason for k in ('stale', 'invalid', 'non-numeric', 'no fresh'))
            if math.isfinite(age) and 0 <= age <= 1100:
                now = self.get_clock().now().nanoseconds
                stamp = Time(nanoseconds=now - int(age * 1_000_000)).to_msg()
                if state == 'CLEAR':
                    header.stamp = stamp
                    detour_header.stamp = stamp
                elif not sensor_fault and clr is not None:
                    clr_val = float(clr)
                    if math.isfinite(clr_val) and clr_val >= self.detour_min_clearance_m:
                        detour_header.stamp = stamp
        except (TypeError, ValueError, AttributeError):
            pass
        self.clearance.publish(header)
        self.detour_clearance.publish(detour_header)

    def fresh(self, header):
        stamp = stamp_ns(header.stamp)
        return bool(header.frame_id) and stamp > 0 and (
            0 <= self.get_clock().now().nanoseconds - stamp <= 1_500_000_000)

    def on_info(self, info):
        # Prefer rectified projection data. CASCADE's aligned image uses the color intrinsics.
        intrinsics = (info.p[0], info.p[5], info.p[2], info.p[6])
        if intrinsics[0] <= 0 or intrinsics[1] <= 0:
            intrinsics = (info.k[0], info.k[4], info.k[2], info.k[5])
        if all(math.isfinite(value) for value in intrinsics) and min(intrinsics[:2]) > 0:
            self.info = (info.header.frame_id, info.width, info.height, intrinsics)

    def on_depth(self, image):
        stamp = stamp_ns(image.header.stamp)
        if not self.fresh(image.header) or stamp - self.last_stamp < 190_000_000:
            return
        if self.info is None or self.info[:3] != (image.header.frame_id, image.width, image.height):
            return
        try:
            points = depth_points(image, self.info[3], stride=4)
        except (ValueError, TypeError, BufferError) as error:
            self.get_logger().warning(str(error), throttle_duration_sec=2.0)
            return
        if not len(points):
            return
        cloud = PointCloud2()
        cloud.header = image.header
        cloud.height, cloud.width = 1, len(points)
        cloud.fields = [PointField(name=name, offset=offset, datatype=PointField.FLOAT32, count=1)
                        for name, offset in zip(('x', 'y', 'z'), (0, 4, 8))]
        cloud.is_dense = True
        cloud.point_step = 12
        cloud.row_step = 12 * cloud.width
        cloud.data = points.tobytes()
        self.cloud.publish(cloud)
        self.heartbeat.publish(image.header)
        self.last_stamp = stamp

    def on_map(self, message):
        if not self.fresh(message.header) or message.id != 'OcTree' or not message.data:
            self.get_logger().warning('Ignoring empty, stale or unsupported OctoMap',
                                      throttle_duration_sec=2.0)
            return
        if message.header.frame_id != 'panda_link0':
            self.get_logger().error('External map must be published in panda_link0.',
                                    throttle_duration_sec=2.0)
            return
        scene = PlanningScene()
        scene.is_diff = True
        scene.robot_state.is_diff = True
        scene.world.octomap.header = message.header
        scene.world.octomap.origin.orientation.w = 1.0
        scene.world.octomap.octomap = message
        self.scene.publish(scene)
        self.heartbeat.publish(message.header)

    def on_sphere_status(self, message):
        try:
            report = json.loads(message.data)
            if report.get('valid') is True:
                stamp = report.get('stamp_ns')
                if report.get('frame_id') == 'panda_link0' and type(stamp) is int:
                    self.receive_sphere_snapshot(stamp, self.sphere_reports, True)
                    return
        except (ValueError, AttributeError, TypeError):
            pass
        self.sphere_min_stamp = self.get_clock().now().nanoseconds
        self.sphere_maps.clear()
        self.sphere_reports.clear()

    def on_sphere_map(self, message):
        self.receive_sphere_snapshot(stamp_ns(message.header.stamp), self.sphere_maps, message)

    def receive_sphere_snapshot(self, stamp, samples, value):
        age = self.get_clock().now().nanoseconds - stamp
        if (stamp <= max(self.sphere_min_stamp, self.last_sphere_stamp) or
                not 0 <= age <= 1_200_000_000):
            return
        samples[stamp] = value
        if len(samples) > 8:
            del samples[min(samples)]
        if stamp in self.sphere_maps and stamp in self.sphere_reports:
            self.on_map(self.sphere_maps.pop(stamp))
            self.sphere_reports.pop(stamp)
            self.last_sphere_stamp = stamp


def main():
    rclpy.init()
    node = MapInput()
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
