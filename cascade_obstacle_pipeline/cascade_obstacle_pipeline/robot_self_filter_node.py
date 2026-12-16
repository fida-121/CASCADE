"""CASCADE milestone 13: diagnostic Panda self-filter based on URDF and TF.

Subscribes to the existing foreground cloud. Publishes accepted environment
points and removed robot-model points on separate preview topics.
"""

from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote
import re
import time
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation


BASE_FRAME = "panda_link0"
PANDA_LINK = re.compile(r"panda_(?:link[0-8]|hand|leftfinger|rightfinger)")


@dataclass
class Shape:
    link: str
    offset: np.ndarray
    rotation: np.ndarray
    kind: str
    lower: np.ndarray
    upper: np.ndarray
    values: np.ndarray

    def contains(self, points, link_rotation, link_translation, padding):
        rotation = link_rotation @ self.rotation
        origin = link_translation + link_rotation @ self.offset
        local = (points - origin) @ rotation
        candidate = np.flatnonzero(np.all(
            (local >= self.lower - padding) & (local <= self.upper + padding), axis=1,
        ))
        if not len(candidate):
            return candidate
        q = local[candidate]
        if self.kind == "box":
            return candidate
        if self.kind == "sphere":
            return candidate[np.linalg.norm(q, axis=1) <= self.values[0] + padding]
        if self.kind == "cylinder":
            radial = np.linalg.norm(q[:, :2], axis=1)
            return candidate[(radial <= self.values[0] + padding)
                             & (np.abs(q[:, 2]) <= self.values[1] / 2 + padding)]
        # AABB broad phase followed by the fine collision mesh's convex hull.
        # Chunk the half-space tests to bound temporary memory.
        accepted = np.zeros(len(q), dtype=bool)
        normals, offsets = self.values[:, :3], self.values[:, 3]
        for start in range(0, len(q), 256):
            block = q[start:start + 256]
            accepted[start:start + len(block)] = np.all(
                block @ normals.T + offsets <= padding, axis=1,
            )
        return candidate[accepted]


def vector(text, default):
    values = np.asarray([float(v) for v in text.split()] if text else default, dtype=float)
    if values.shape != (3,) or not np.isfinite(values).all():
        raise ValueError("Invalid URDF vector.")
    return values


def stl_vertices(path):
    data = path.read_bytes()
    if len(data) >= 84:
        count = int.from_bytes(data[80:84], "little")
        if len(data) == 84 + 50 * count and count:
            dtype = np.dtype([
                ("normal", "<f4", (3,)),
                ("vertices", "<f4", (3, 3)),
                ("attribute", "<u2"),
            ])
            return np.frombuffer(data, dtype=dtype, count=count, offset=84)["vertices"].reshape(-1, 3)
    rows = re.findall(rb"^\s*vertex\s+(\S+)\s+(\S+)\s+(\S+)", data, re.M)
    if not rows:
        raise ValueError(f"No vertices in STL: {path}")
    return np.asarray(rows, dtype=float)


def mesh_vertices(filename):
    if filename.startswith("package://"):
        from ament_index_python.packages import get_package_share_directory
        package, relative = filename[len("package://"):].split("/", 1)
        path = Path(get_package_share_directory(package)) / relative
    elif filename.startswith("file://"):
        path = Path(unquote(filename[len("file://"):]))
    else:
        path = Path(filename)
        if not path.is_absolute():
            raise ValueError(f"Unsupported relative URDF mesh path: {filename}")
    if path.suffix.lower() == ".stl":
        return stl_vertices(path)
    if path.suffix.lower() == ".obj":
        return np.array([
            [float(v) for v in line.split()[1:4]]
            for line in path.read_text().splitlines()
            if line.startswith("v ")
        ])
    raise ValueError(f"Unsupported collision mesh format: {path.suffix}")


def load_shapes(xml, vertex_loader=mesh_vertices):
    root = ET.fromstring(xml)
    shapes = []
    for link in root.findall("link"):
        name = link.get("name", "")
        # Omit the coarse *_sc collision-only links and unrelated environment models.
        if not PANDA_LINK.fullmatch(name):
            continue
        for collision in link.findall("collision"):
            origin = collision.find("origin")
            offset = vector(origin.get("xyz") if origin is not None else None, [0, 0, 0])
            rpy = vector(origin.get("rpy") if origin is not None else None, [0, 0, 0])
            rotation = Rotation.from_euler("xyz", rpy).as_matrix()
            geometry = collision.find("geometry")
            if geometry is None or len(geometry) != 1:
                raise ValueError(f"Invalid collision geometry for {name}.")
            item = geometry[0]
            kind = item.tag
            if kind == "mesh":
                scale = vector(item.get("scale"), [1, 1, 1])
                vertices = np.asarray(vertex_loader(item.attrib["filename"]), dtype=float) * scale
                if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all():
                    raise ValueError(f"Invalid mesh for {name}.")
                hull = ConvexHull(vertices)
                values = np.unique(np.round(hull.equations, 9), axis=0)
                lower, upper = vertices.min(axis=0), vertices.max(axis=0)
            else:
                if kind == "box":
                    values = vector(item.get("size"), [0, 0, 0])
                    upper = values / 2
                elif kind == "sphere":
                    values = np.array([float(item.attrib["radius"])])
                    upper = np.repeat(values[0], 3)
                elif kind == "cylinder":
                    values = np.array([float(item.attrib["radius"]), float(item.attrib["length"])])
                    upper = np.array([values[0], values[0], values[1] / 2])
                else:
                    raise ValueError(f"Unsupported collision shape {kind} in {name}.")
                if np.any(values <= 0) or not np.isfinite(values).all():
                    raise ValueError(f"Invalid primitive dimensions in {name}.")
                lower = -upper
            shapes.append(Shape(name, offset, rotation, kind, lower, upper, values))
    links = {shape.link for shape in shapes}
    if not {f"panda_link{i}" for i in range(8)} <= links:
        raise ValueError(f"Expected collision geometry on panda_link0 through panda_link7; found {sorted(links)}.")
    return shapes


def robot_mask(points, shapes, transforms, padding):
    mask = np.zeros(len(points), dtype=bool)
    for shape in shapes:
        remaining = np.flatnonzero(~mask)
        if not len(remaining):
            break
        rotation, translation = transforms[shape.link]
        contained = shape.contains(points[remaining], rotation, translation, padding)
        mask[remaining[contained]] = True
    return mask


def main():
    import json
    from array import array

    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy, qos_profile_sensor_data
    from rclpy.time import Time
    from sensor_msgs.msg import PointCloud2, PointField
    from sensor_msgs_py import point_cloud2
    from std_msgs.msg import String
    from tf2_ros import Buffer, TransformException, TransformListener

    class Preview(Node):
        def __init__(self):
            super().__init__("robot_self_filter")
            self.declare_parameter("padding_m", 0.005)
            self.declare_parameter("enabled", True)
            self.declare_parameter("robot_description_topic", "/robot_description")
            self.shapes = []
            self.links = []
            self.pending = None
            self.tf = Buffer()
            self.listener = TransformListener(self.tf, self)
            prefix = "/cascade/perception/obstacles/"
            self.filtered = self.create_publisher(PointCloud2, prefix + "self_filtered_cloud", qos_profile_sensor_data)
            self.removed = self.create_publisher(PointCloud2, prefix + "robot_points", qos_profile_sensor_data)
            self.status = self.create_publisher(String, prefix + "self_filter_status", 5)
            durable = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                                 reliability=ReliabilityPolicy.RELIABLE)
            self.description_sub = self.create_subscription(
                String, self.get_parameter("robot_description_topic").value,
                self.receive_description, durable,
            )
            self.cloud_sub = self.create_subscription(
                PointCloud2, prefix + "foreground_cloud", self.receive_cloud, qos_profile_sensor_data,
            )
            self.timer = self.create_timer(0.02, self.process)
            self.get_logger().info("Waiting for Panda collision description, timestamped TF and obstacle cloud.")

        def receive_description(self, msg):
            try:
                shapes = load_shapes(msg.data)
                self.shapes = shapes
                self.links = sorted({shape.link for shape in shapes})
                self.get_logger().info(f"Loaded {len(shapes)} collision shapes: {', '.join(self.links)}")
            except Exception as error:
                self.shapes = []
                self.links = []
                self.get_logger().error(f"Collision model unavailable: {error}")

        def receive_cloud(self, msg):
            self.pending = (msg, time.monotonic())

        def point_cloud(self, points, header):
            cloud = PointCloud2()
            cloud.header = header
            cloud.height = 1
            cloud.width = len(points)
            cloud.fields = [
                PointField(name=name, offset=4*i, datatype=PointField.FLOAT32, count=1)
                for i, name in enumerate(("x", "y", "z"))
            ]
            cloud.is_bigendian = False
            cloud.point_step = 12
            cloud.row_step = 12 * len(points)
            cloud.is_dense = True
            cloud.data = array("B", np.ascontiguousarray(points, dtype="<f4").tobytes())
            return cloud

        def publish_result(self, msg, points, mask, valid, reason, started):
            # An unavailable model or TF must never appear as a filtered result.
            empty = np.empty((0, 3), dtype=np.float32)
            self.filtered.publish(self.point_cloud(points[~mask] if valid else empty, msg.header))
            self.removed.publish(self.point_cloud(points[mask] if valid else empty, msg.header))
            self.status.publish(String(data=json.dumps({
                "valid": bool(valid), "reason": reason, "frame_id": msg.header.frame_id,
                "stamp_ns": msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec,
                "input_points": len(points), "removed_robot_points": int(mask.sum()),
                "retained_points": int((~mask).sum()) if valid else 0, "links": self.links,
                "processing_ms": round((time.perf_counter()-started)*1000, 2),
            })))

        def process(self):
            if self.pending is None:
                return
            msg, arrival = self.pending
            stamp = Time.from_msg(msg.header.stamp, clock_type=self.get_clock().clock_type)
            started = time.perf_counter()
            reason = ""
            transforms = {}
            padding = float(self.get_parameter("padding_m").value)
            age = (self.get_clock().now() - stamp).nanoseconds / 1e9
            if msg.header.frame_id != BASE_FRAME:
                reason = "unexpected cloud frame"
            elif not 0 <= age <= .45:
                reason = "cloud timestamp stale or clock mismatch"
            elif not self.get_parameter("enabled").value:
                reason = "preview filtering disabled"
            elif not np.isfinite(padding) or padding < 0:
                reason = "invalid self-filter padding"
            elif not self.shapes:
                reason = "robot collision description unavailable"
            else:
                try:
                    for link in self.links:
                        if link == BASE_FRAME:
                            transforms[link] = (np.eye(3), np.zeros(3))
                            continue
                        tf = self.tf.lookup_transform(BASE_FRAME, link, stamp).transform
                        q, t = tf.rotation, tf.translation
                        transforms[link] = (
                            Rotation.from_quat([q.x,q.y,q.z,q.w]).as_matrix(),
                            np.array([t.x,t.y,t.z]),
                        )
                except (TransformException, ValueError) as error:
                    if time.monotonic() - arrival < .15:
                        return  # Allow the executor to receive the corresponding TF.
                    reason = f"timestamped link TF unavailable: {error}"

            self.pending = None
            try:
                points = point_cloud2.read_points_numpy(
                    msg, field_names=("x","y","z"), skip_nans=True,
                ).reshape(-1,3)
                points = points[np.isfinite(points).all(axis=1)]
                if reason:
                    # Any missing model/TF produces unchanged measured points and invalid status.
                    mask = np.zeros(len(points), dtype=bool)
                else:
                    mask = robot_mask(points, self.shapes, transforms, padding)
                    if (self.get_clock().now() - stamp).nanoseconds / 1e9 > .45:
                        reason = "self-filter calculation expired"
                        mask[:] = False
                self.publish_result(msg, points, mask, not reason, reason or "diagnostic self-filter preview", started)
                if reason:
                    self.get_logger().warn(reason, throttle_duration_sec=2.0)
            except Exception as error:
                self.get_logger().error(f"Self-filter error: {error}", throttle_duration_sec=2.0)
                self.filtered.publish(self.point_cloud(np.empty((0, 3)), msg.header))
                self.removed.publish(self.point_cloud(np.empty((0, 3)), msg.header))
                self.status.publish(String(data=json.dumps({
                    "valid": False, "reason": str(error), "frame_id": msg.header.frame_id,
                    "stamp_ns": msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec,
                    "removed_robot_points": 0,
                })))

    rclpy.init()
    node = Preview()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
