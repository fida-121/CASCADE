"""CASCADE milestone 13: diagnostic Panda self-filter based on URDF and TF.

Subscribes to the existing foreground cloud. Publishes accepted environment
points and removed robot-model points on separate preview topics.
Includes vectorized camera ray-shadow masking to remove stereo occlusion /
flying-pixel artifacts directly beneath moving robot links without inflating
3D link volumes.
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
DEFAULT_CAMERA_FRAME = "cascade_camera_color_optical_frame"
PANDA_LINK = re.compile(r"panda_(?:link[0-8]|hand|leftfinger|rightfinger)")


def _ray_hits_aabb(origin, directions, lower, upper):
    """Vectorized slab test for segments origin + t * directions, t in [0, 1]."""
    n = len(directions)
    t_enter = np.zeros(n, dtype=float)
    t_exit = np.ones(n, dtype=float)
    valid = np.ones(n, dtype=bool)
    for axis in range(3):
        d = directions[:, axis]
        o = origin[axis]
        lo = lower[axis]
        hi = upper[axis]
        parallel = np.abs(d) < 1e-12
        if np.any(parallel):
            if o < lo or o > hi:
                valid &= ~parallel
        non_parallel = ~parallel & valid
        if not np.any(non_parallel):
            continue
        inv_d = 1.0 / d[non_parallel]
        t1 = (lo - o) * inv_d
        t2 = (hi - o) * inv_d
        t_enter[non_parallel] = np.maximum(t_enter[non_parallel], np.minimum(t1, t2))
        t_exit[non_parallel] = np.minimum(t_exit[non_parallel], np.maximum(t1, t2))
    return valid & (t_enter <= t_exit)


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

    def occludes(self, points, link_rotation, link_translation, camera_origin, padding):
        """Return indices of points whose segment from camera_origin intersects this padded shape.

        Points strictly closer to the camera than the link have t_enter > 1 and are NOT masked.
        """
        rotation = link_rotation @ self.rotation
        origin = link_translation + link_rotation @ self.offset
        c_local = (camera_origin - origin) @ rotation
        p_local = (points - origin) @ rotation
        directions = p_local - c_local

        hit_aabb = _ray_hits_aabb(c_local, directions, self.lower - padding, self.upper + padding)
        candidate = np.flatnonzero(hit_aabb)
        if not len(candidate) or self.kind == "box":
            return candidate

        d = directions[candidate]
        if self.kind == "sphere":
            radius = self.values[0] + padding
            dd = np.einsum("ij,ij->i", d, d)
            od = d @ c_local
            t_star = np.zeros(len(d), dtype=float)
            nz = dd > 1e-12
            t_star[nz] = np.clip(-od[nz] / dd[nz], 0.0, 1.0)
            closest = c_local + t_star[:, None] * d
            return candidate[np.einsum("ij,ij->i", closest, closest) <= radius * radius]

        if self.kind == "cylinder":
            radius = self.values[0] + padding
            half_len = self.values[1] * 0.5 + padding
            t_enter = np.zeros(len(d), dtype=float)
            t_exit = np.ones(len(d), dtype=float)
            valid = np.ones(len(d), dtype=bool)
            dz = d[:, 2]
            oz = c_local[2]
            parallel_z = np.abs(dz) < 1e-12
            if np.any(parallel_z) and (oz < -half_len or oz > half_len):
                valid &= ~parallel_z
            nz_z = ~parallel_z & valid
            if np.any(nz_z):
                inv_dz = 1.0 / dz[nz_z]
                t1 = (-half_len - oz) * inv_dz
                t2 = (half_len - oz) * inv_dz
                t_enter[nz_z] = np.maximum(t_enter[nz_z], np.minimum(t1, t2))
                t_exit[nz_z] = np.minimum(t_exit[nz_z], np.maximum(t1, t2))
            valid &= (t_enter <= t_exit)
            if not np.any(valid):
                return np.empty(0, dtype=np.intp)
            sub_idx = np.flatnonzero(valid)
            d_xy = d[sub_idx, :2]
            o_xy = c_local[:2]
            dd_xy = np.einsum("ij,ij->i", d_xy, d_xy)
            od_xy = d_xy @ o_xy
            t_star = t_enter[sub_idx].copy()
            nz_xy = dd_xy > 1e-12
            t_star[nz_xy] = np.clip(-od_xy[nz_xy] / dd_xy[nz_xy],
                                    t_enter[sub_idx][nz_xy], t_exit[sub_idx][nz_xy])
            closest_xy = o_xy + t_star[:, None] * d_xy
            hit = np.einsum("ij,ij->i", closest_xy, closest_xy) <= radius * radius
            return candidate[sub_idx[hit]]

        # Convex hull half-space clipping (Cyrus-Beck) for mesh collision shapes.
        normals, offsets = self.values[:, :3], self.values[:, 3]
        num = padding - offsets - (normals @ c_local)  # shape (M,)
        accepted = np.zeros(len(d), dtype=bool)
        for start in range(0, len(d), 256):
            block = d[start:start + 256]
            denom = block @ normals.T  # shape (B, M)
            t_min = np.zeros(len(block), dtype=float)
            t_max = np.ones(len(block), dtype=float)
            # Parallel planes where camera origin is already outside -> miss.
            parallel_out = (np.abs(denom) <= 1e-12) & (num[None, :] < 0.0)
            ok = ~np.any(parallel_out, axis=1)
            pos = denom > 1e-12
            neg = denom < -1e-12
            if np.any(pos):
                ratios_exit = np.where(pos, num[None, :] / np.where(pos, denom, 1.0), np.inf)
                t_max = np.minimum(t_max, ratios_exit.min(axis=1))
            if np.any(neg):
                ratios_enter = np.where(neg, num[None, :] / np.where(neg, denom, -1.0), -np.inf)
                t_min = np.maximum(t_min, ratios_enter.max(axis=1))
            accepted[start:start + len(block)] = ok & (t_min <= t_max)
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


def robot_mask(points, shapes, transforms, padding, *, hand_padding=None):
    mask = np.zeros(len(points), dtype=bool)
    for shape in shapes:
        remaining = np.flatnonzero(~mask)
        if not len(remaining):
            break
        rotation, translation = transforms[shape.link]
        shape_padding = padding
        if shape.link in ("panda_hand", "panda_leftfinger", "panda_rightfinger") and hand_padding is not None:
            shape_padding = hand_padding
        contained = shape.contains(points[remaining], rotation, translation, shape_padding)
        mask[remaining[contained]] = True
    return mask


def shadow_mask(points, shapes, transforms, camera_origin, shadow_padding, *, existing_mask=None):
    """Mask points occluded along the camera-to-point ray by any robot collision shape."""
    mask = np.zeros(len(points), dtype=bool)
    already_removed = existing_mask if existing_mask is not None else mask
    for shape in shapes:
        remaining = np.flatnonzero(~(mask | already_removed))
        if not len(remaining):
            break
        rotation, translation = transforms[shape.link]
        occluded = shape.occludes(points[remaining], rotation, translation,
                                  camera_origin, shadow_padding)
        mask[remaining[occluded]] = True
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
            self.declare_parameter("padding_m", 0.035)
            self.declare_parameter("hand_padding_m", 0.045)  # Zero inherits padding_m.
            self.declare_parameter("shadow_filter_enabled", True)
            self.declare_parameter("shadow_padding_m", 0.025)
            self.declare_parameter("camera_frame", DEFAULT_CAMERA_FRAME)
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

        def publish_result(self, msg, points, mask, removed_shadow, shadow_active, valid, reason, started):
            # An unavailable model or TF must never appear as a filtered result.
            empty = np.empty((0, 3), dtype=np.float32)
            self.filtered.publish(self.point_cloud(points[~mask] if valid else empty, msg.header))
            self.removed.publish(self.point_cloud(points[mask] if valid else empty, msg.header))
            self.status.publish(String(data=json.dumps({
                "valid": bool(valid), "reason": reason, "frame_id": msg.header.frame_id,
                "stamp_ns": msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec,
                "input_points": len(points), "removed_robot_points": int(mask.sum()),
                "removed_shadow_points": int(removed_shadow) if valid else 0,
                "shadow_filter_active": bool(shadow_active),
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
            camera_origin = None
            padding = float(self.get_parameter("padding_m").value)
            hand_padding = float(self.get_parameter("hand_padding_m").value)
            shadow_enabled = bool(self.get_parameter("shadow_filter_enabled").value)
            shadow_padding = float(self.get_parameter("shadow_padding_m").value)
            camera_frame = str(self.get_parameter("camera_frame").value)
            age = (self.get_clock().now() - stamp).nanoseconds / 1e9
            if msg.header.frame_id != BASE_FRAME:
                reason = "unexpected cloud frame"
            elif not 0 <= age <= .45:
                reason = "cloud timestamp stale or clock mismatch"
            elif not self.get_parameter("enabled").value:
                reason = "preview filtering disabled"
            elif not np.isfinite(padding) or padding < 0:
                reason = "invalid self-filter padding"
            elif not np.isfinite(hand_padding) or hand_padding < 0:
                reason = "invalid panda_hand self-filter padding"
            elif not np.isfinite(shadow_padding) or shadow_padding < 0:
                reason = "invalid shadow_padding_m"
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
                            Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix(),
                            np.array([t.x, t.y, t.z]),
                        )
                except (TransformException, ValueError) as error:
                    if time.monotonic() - arrival < .15:
                        return  # Allow the executor to receive the corresponding TF.
                    reason = f"timestamped link TF unavailable: {error}"

                if not reason and shadow_enabled and camera_frame:
                    try:
                        cam_tf = self.tf.lookup_transform(BASE_FRAME, camera_frame, Time()).transform
                        ct = cam_tf.translation
                        vec = np.array([ct.x, ct.y, ct.z], dtype=float)
                        if np.isfinite(vec).all():
                            camera_origin = vec
                    except (TransformException, ValueError) as error:
                        self.get_logger().warn(
                            f"Camera TF ({camera_frame}) unavailable; shadow filter skipped: {error}",
                            throttle_duration_sec=5.0,
                        )

            self.pending = None
            try:
                points = point_cloud2.read_points_numpy(
                    msg, field_names=("x", "y", "z"), skip_nans=True,
                ).reshape(-1, 3)
                points = points[np.isfinite(points).all(axis=1)]
                removed_shadow = 0
                shadow_active = False
                if reason:
                    # Any missing model/TF produces unchanged measured points and invalid status.
                    mask = np.zeros(len(points), dtype=bool)
                else:
                    mask = robot_mask(
                        points, self.shapes, transforms, padding,
                        hand_padding=hand_padding or None,
                    )
                    if shadow_enabled and camera_origin is not None and len(points):
                        s_mask = shadow_mask(
                            points, self.shapes, transforms, camera_origin,
                            shadow_padding, existing_mask=mask,
                        )
                        removed_shadow = int(s_mask.sum())
                        mask |= s_mask
                        shadow_active = True
                    if (self.get_clock().now() - stamp).nanoseconds / 1e9 > .45:
                        reason = "self-filter calculation expired"
                        mask[:] = False
                        removed_shadow = 0
                self.publish_result(
                    msg, points, mask, removed_shadow, shadow_active,
                    not reason, reason or "diagnostic self-filter preview", started,
                )
                if reason:
                    self.get_logger().warn(reason, throttle_duration_sec=2.0)
            except Exception as error:
                self.get_logger().error(f"Self-filter error: {error}", throttle_duration_sec=2.0)
                self.filtered.publish(self.point_cloud(np.empty((0, 3)), msg.header))
                self.removed.publish(self.point_cloud(np.empty((0, 3)), msg.header))
                self.status.publish(String(data=json.dumps({
                    "valid": False, "reason": str(error), "frame_id": msg.header.frame_id,
                    "stamp_ns": msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec,
                    "removed_robot_points": 0, "removed_shadow_points": 0,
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
