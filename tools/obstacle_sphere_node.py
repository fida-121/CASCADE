#!/usr/bin/env python3
"""Convert a filtered obstacle cloud into conservative voxel spheres."""

import json
import math
import time

import numpy as np
import rclpy
from builtin_interfaces.msg import Duration
from geometry_msgs.msg import Point
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import ColorRGBA, String
from visualization_msgs.msg import Marker, MarkerArray


class ObstacleSphereNode(Node):
    def __init__(self):
        super().__init__("obstacle_sphere_node")

        self.declare_parameter(
            "input_topic",
            "/cascade/perception/obstacles/self_filtered_cloud",
        )
        self.declare_parameter(
            "marker_topic",
            "/cascade/perception/obstacles/spheres",
        )
        self.declare_parameter(
            "status_topic",
            "/cascade/perception/obstacles/spheres_status",
        )
        self.declare_parameter("voxel_size_m", 0.025)
        self.declare_parameter("radius_padding_m", 0.005)
        self.declare_parameter("marker_lifetime_s", 0.5)

        self.voxel_size = float(self.get_parameter("voxel_size_m").value)
        self.padding = float(self.get_parameter("radius_padding_m").value)
        self.lifetime = float(self.get_parameter("marker_lifetime_s").value)

        if self.voxel_size <= 0.0 or self.padding < 0.0 or self.lifetime <= 0.0:
            raise ValueError(
                "voxel_size_m and marker_lifetime_s must be positive; "
                "radius_padding_m must be nonnegative."
            )

        marker_topic = self.get_parameter("marker_topic").value
        status_topic = self.get_parameter("status_topic").value

        self.marker_pub = self.create_publisher(MarkerArray, marker_topic, 10)
        self.status_pub = self.create_publisher(String, status_topic, 10)
        self.cloud_sub = self.create_subscription(
            PointCloud2,
            self.get_parameter("input_topic").value,
            self.receive_cloud,
            qos_profile_sensor_data,
        )

        self.get_logger().info(
            f"Listening for filtered cloud; voxel={self.voxel_size * 1000:.0f} mm, "
            f"padding={self.padding * 1000:.0f} mm."
        )

    @staticmethod
    def read_xyz(msg):
        values = point_cloud2.read_points(
            msg, field_names=("x", "y", "z"), skip_nans=True
        )
        if isinstance(values, np.ndarray):
            if values.dtype.names:
                points = np.column_stack(
                    (values["x"], values["y"], values["z"])
                )
            else:
                points = values.reshape((-1, 3))
        else:
            points = np.asarray(list(values), dtype=np.float64).reshape((-1, 3))

        points = np.asarray(points, dtype=np.float64)
        if points.size == 0:
            return np.empty((0, 3), dtype=np.float64)
        return points[np.isfinite(points).all(axis=1)]

    def receive_cloud(self, msg):
        started = time.perf_counter()
        try:
            points = self.read_xyz(msg)
            if len(points):
                voxel_indices = np.floor(points / self.voxel_size).astype(np.int64)
                occupied = np.unique(voxel_indices, axis=0)
                centers = (occupied.astype(np.float64) + 0.5) * self.voxel_size
            else:
                occupied = np.empty((0, 3), dtype=np.int64)
                centers = np.empty((0, 3), dtype=np.float64)

            radius = (math.sqrt(3.0) * 0.5 * self.voxel_size) + self.padding
            self.publish_markers(msg, centers, radius)

            elapsed_ms = (time.perf_counter() - started) * 1000.0
            self.status_pub.publish(
                String(
                    data=json.dumps(
                        {
                            "valid": bool(msg.header.frame_id),
                            "frame_id": msg.header.frame_id,
                            "input_points": int(len(points)),
                            "sphere_count": int(len(occupied)),
                            "voxel_size_m": self.voxel_size,
                            "sphere_radius_m": radius,
                            "processing_ms": round(elapsed_ms, 2),
                        }
                    )
                )
            )
            self.get_logger().info(
                f"Sphere geometry: {len(points)} points -> {len(occupied)} spheres "
                f"(radius {radius * 1000:.1f} mm, {elapsed_ms:.1f} ms)",
                throttle_duration_sec=2.0,
            )
        except Exception as exc:
            self.get_logger().error(f"Could not convert obstacle cloud: {exc}")

    def publish_markers(self, cloud, centers, radius):
        marker = Marker()
        marker.header = cloud.header
        marker.ns = "cascade_obstacle_spheres"
        marker.id = 0
        marker.type = Marker.SPHERE_LIST
        marker.action = Marker.ADD
        marker.pose.orientation.w = 1.0
        marker.scale.x = marker.scale.y = marker.scale.z = 2.0 * radius
        marker.color = ColorRGBA(r=1.0, g=0.35, b=0.0, a=0.65)
        marker.lifetime = Duration(
            sec=int(self.lifetime),
            nanosec=int((self.lifetime % 1.0) * 1_000_000_000),
        )
        marker.points = [
            Point(x=float(x), y=float(y), z=float(z))
            for x, y, z in centers
        ]
        self.marker_pub.publish(MarkerArray(markers=[marker]))


def main(args=None):
    rclpy.init(args=args)
    node = ObstacleSphereNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
