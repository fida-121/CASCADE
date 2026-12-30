"""Publish a preview of voxel spheres from valid, fresh self-filtered clouds."""

import json
import math
from cascade_interfaces.msg import CubeStateArray
from geometry_msgs.msg import Pose
from moveit_msgs.msg import CollisionObject
from shape_msgs.msg import SolidPrimitive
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
        self.declare_parameter('sphere_min_points_per_voxel', 4)
        self.declare_parameter('sphere_min_neighbor_voxels', 1)
        self.declare_parameter('cube_exclude_enabled', True)
        self.declare_parameter('cube_exclude_radius_m', 0.075)
        self.declare_parameter('cube_exclude_top_margin_m', 0.055)
        self.declare_parameter('cube_exclude_hold_s', 3.5)
        self.declare_parameter('stack_exclude_xy', [0.42, 0.00])
        self.declare_parameter('stack_exclude_radius_m', 0.075)
        self.declare_parameter('stack_exclude_max_z_m', 0.30)
        self.declare_parameter('publish_static_table', True)
        self.declare_parameter('static_table_top_z_m', -0.025)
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
        self.cube_cache = {}  # color -> (x, y, z, last_seen_mono)
        self.cubes_sub = self.create_subscription(
            CubeStateArray, '/cascade/perception/cubes/preview', self.receive_cubes, 10)
        self.collision_pub = self.create_publisher(CollisionObject, '/collision_object', 10)
        self.table_timer = self.create_timer(2.0, self.publish_static_table)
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

    def receive_cubes(self, msg):
        now = time.monotonic()
        for cube in msg.cubes:
            p = cube.pose.position
            if 0.0 <= float(p.z) <= 0.35:
                self.cube_cache[cube.color.lower()] = (float(p.x), float(p.y), float(p.z), now)

    def publish_static_table(self):
        if not bool(self.get_parameter('publish_static_table').value):
            return
        top_z = float(self.get_parameter('static_table_top_z_m').value)
        thickness = 0.04
        obj = CollisionObject()
        obj.header.frame_id = 'panda_link0'
        obj.header.stamp = self.get_clock().now().to_msg()
        obj.id = 'cascade_table'
        obj.operation = CollisionObject.ADD
        box = SolidPrimitive()
        box.type = SolidPrimitive.BOX
        box.dimensions = [1.00, 1.60, thickness]
        pose = Pose()
        pose.position.x = 0.66
        pose.position.y = 0.0
        pose.position.z = top_z - thickness / 2.0
        pose.orientation.w = 1.0
        obj.primitives.append(box)
        obj.primitive_poses.append(pose)
        self.collision_pub.publish(obj)

    def filter_cube_points(self, points, now):
        if not len(points) or not bool(self.get_parameter('cube_exclude_enabled').value):
            return points
        keep = np.ones(len(points), dtype=bool)
        r_cube = float(self.get_parameter('cube_exclude_radius_m').value)
        top_margin = float(self.get_parameter('cube_exclude_top_margin_m').value)
        hold_s = float(self.get_parameter('cube_exclude_hold_s').value)
        r2 = r_cube * r_cube
        for _color, (cx, cy, cz, ts) in list(self.cube_cache.items()):
            if now - ts > hold_s:
                continue
            in_cube = (
                ((points[:, 0] - cx) ** 2 + (points[:, 1] - cy) ** 2 <= r2)
                & (points[:, 2] <= cz + top_margin)
            )
            keep &= ~in_cube
        stack_xy = self.get_parameter('stack_exclude_xy').value
        r_stack = float(self.get_parameter('stack_exclude_radius_m').value)
        z_stack = float(self.get_parameter('stack_exclude_max_z_m').value)
        if stack_xy is not None and len(stack_xy) == 2 and r_stack > 0.0:
            sx, sy = float(stack_xy[0]), float(stack_xy[1])
            in_stack = (
                ((points[:, 0] - sx) ** 2 + (points[:, 1] - sy) ** 2 <= r_stack * r_stack)
                & (points[:, 2] <= z_stack)
            )
            keep &= ~in_stack
        return points[keep]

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
                    points = self.filter_cube_points(points, now)
                    cells, counts = np.unique(
                        np.floor(points / self.voxel).astype(np.int64), axis=0, return_counts=True)
                    raw_cells = len(cells)
                    cells, sparse_dropped, isolated_dropped = self.filter_sparse_cells(cells, counts)
                    centers = (cells.astype(np.float64) + 0.5) * self.voxel
                    candidate_count = len(centers)
                    centers = self.confirm_centers(centers, stamp)
                    self.publish_marker(cloud.header, centers)
                    self.status.publish(String(data=json.dumps({
                        'valid': True, 'frame_id': cloud.header.frame_id, 'stamp_ns': stamp,
                        'input_points': len(points), 'sphere_count': len(centers),
                        'candidate_spheres': candidate_count,
                        'pending_spheres': candidate_count - len(centers),
                        'raw_voxels': raw_cells,
                        'dropped_sparse_voxels': sparse_dropped,
                        'dropped_isolated_voxels': isolated_dropped,
                        'voxel_size_m': self.voxel, 'sphere_radius_m': self.radius,
                    })))
                    self.last_output, self.cleared = now, False
                except Exception as error:
                    self.clear(f'Sphere conversion failed: {error}')
                    self.get_logger().error(str(error), throttle_duration_sec=2.0)
        if self.last_output is not None and now - self.last_output > 0.6 and not self.cleared:
            self.clear('Filtered cloud stopped.')

    def filter_sparse_cells(self, cells, counts):
        min_pts = max(1, int(self.get_parameter('sphere_min_points_per_voxel').value))
        min_neighbors = max(0, int(self.get_parameter('sphere_min_neighbor_voxels').value))
        raw_len = len(cells)
        if not raw_len:
            return cells, 0, 0
        dense = counts >= min_pts
        cells = cells[dense]
        sparse_dropped = raw_len - len(cells)
        if min_neighbors <= 0 or not len(cells):
            return cells, sparse_dropped, 0
        cell_set = {tuple(c) for c in cells.tolist()}
        keep = np.zeros(len(cells), dtype=bool)
        for idx, (cx, cy, cz) in enumerate(cells.tolist()):
            neighbors = 0
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        if dx == 0 and dy == 0 and dz == 0:
                            continue
                        if (cx + dx, cy + dy, cz + dz) in cell_set:
                            neighbors += 1
                            if neighbors >= min_neighbors:
                                break
                    if neighbors >= min_neighbors:
                        break
                if neighbors >= min_neighbors:
                    break
            keep[idx] = neighbors >= min_neighbors
        before_iso = len(cells)
        cells = cells[keep]
        return cells, sparse_dropped, before_iso - len(cells)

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
