#!/usr/bin/env python3
"""Pick and stack detected cubes from /cascade/perception/cubes/preview using /htm_motion.

Real-time tracking & replanning (enabled by default; disable with --no-live-replan):
  1. Pre-pick fresh observation: flushes stale ROS buffers and re-measures pose + RGB yaw
     right before picking each cube, waiting for it to settle.
  2. Mid-transit watch (pick_above): cancels and replans if the cube moves > --replan-pos-mm
     while the arm is moving toward it.
  3. Pre-descent verification at pick_above: pauses briefly (--verify-above-sec) right above
     the cube to check if it moved elsewhere (safe under overhead self-occlusion because a
     moved cube becomes visible at its new location).
  4. Mid-descent watch (pick_pose): if the cube is moved during descent, cancels descent,
     retreats vertically to pick_above, re-observes, and replans.
  5. Missed-grasp recovery: if gripper_grasp fails (e.g. cube pulled away at the last moment),
     retreats, re-observes where the cube went, and retries.
"""
import argparse
import math
import statistics
import time
from virtual_cube_scene import VirtualCubeScene

import cv2
import numpy as np
import rclpy
import tf2_ros
from cascade_interfaces.msg import CubeStateArray
from cascade_manipulation_msgs.action import HTMMotion
from franka_msgs.action import Grasp, Move
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from geometry_msgs.msg import PoseStamped
from moveit_msgs.srv import GetPositionIK
from sensor_msgs.msg import CameraInfo, Image, JointState
from std_msgs.msg import Float64MultiArray, String
from std_srvs.srv import SetBool, Trigger

MEASURED_CUBE_HEIGHTS_M = {
    'blue': 0.05019,
    'yellow': 0.04933,
    'green': 0.05026,
    'red': 0.04932,
    'grey': 0.04978,
}

_CUBE_HALF = 0.025
_CUBE_CORNERS = np.array(
    [[sx, sy, sz] for sx in (-_CUBE_HALF, _CUBE_HALF)
     for sy in (-_CUBE_HALF, _CUBE_HALF)
     for sz in (-_CUBE_HALF, _CUBE_HALF)],
    dtype=np.float64,
)


def quat_to_rot_matrix(x: float, y: float, z: float, w: float) -> np.ndarray:
    """Convert xyzw quaternion to a 3x3 rotation matrix."""
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ], dtype=np.float64)


def wrap_mod90(rad: float) -> float:
    """Fold an angle into [-pi/4, +pi/4] using 4-fold square symmetry."""
    return 0.25 * math.atan2(math.sin(4.0 * rad), math.cos(4.0 * rad))


def circular_mean_mod90(angles_rad) -> float:
    """Circular mean modulo 90 degrees via 4*theta doubling (safe across +-45 deg)."""
    s = sum(math.sin(4.0 * a) for a in angles_rad)
    c = sum(math.cos(4.0 * a) for a in angles_rad)
    return 0.25 * math.atan2(s, c)


def robust_yaw_mod90(angles_rad, inlier_deg: float = 10.0):
    """Circular L1-median inlier mean plus (p75, max) deviation across all samples (mod 90 deg)."""
    best = min(angles_rad, key=lambda c: sum(abs(wrap_mod90(a - c)) for a in angles_rad))
    inliers = [a for a in angles_rad if abs(math.degrees(wrap_mod90(a - best))) <= inlier_deg]
    if not inliers:
        inliers = [best]
    mean_rad = circular_mean_mod90(inliers)
    devs = sorted(abs(math.degrees(wrap_mod90(a - mean_rad))) for a in angles_rad)
    p75 = devs[min(len(devs) - 1, int(math.ceil(0.75 * len(devs))) - 1)]
    return mean_rad, p75, devs[-1]


def extract_cube_orientation(x: float, y: float, z: float, w: float):
    """Return (yaw_rad_mod90, tilt_deg, up_axis_label) under 24-fold cube symmetry."""
    R = quat_to_rot_matrix(x, y, z, w)
    axis_names = ('X', 'Y', 'Z')
    z_dots = (float(R[2, 0]), float(R[2, 1]), float(R[2, 2]))
    up_idx = max(range(3), key=lambda k: abs(z_dots[k]))
    up_sign = 1.0 if z_dots[up_idx] >= 0.0 else -1.0
    cos_tilt = max(-1.0, min(1.0, abs(z_dots[up_idx])))
    tilt_deg = math.degrees(math.acos(cos_tilt))
    up_label = ('+' if up_sign > 0.0 else '-') + axis_names[up_idx]

    h1 = (up_idx + 1) % 3
    h2 = (up_idx + 2) % 3
    a1 = math.atan2(float(R[1, h1]), float(R[0, h1]))
    a2 = math.atan2(float(R[1, h2]), float(R[0, h2]))
    yaw_rad = 0.25 * math.atan2(
        math.sin(4.0 * a1) + math.sin(4.0 * a2),
        math.cos(4.0 * a1) + math.cos(4.0 * a2),
    )
    return yaw_rad, tilt_deg, up_label


def decode_bgr(msg: Image) -> np.ndarray:
    """Decode ROS rgb8/bgr8 Image message into BGR numpy array without cv_bridge."""
    arr = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)[:, :msg.width * 3]
    img = arr.reshape(msg.height, msg.width, 3)
    if msg.encoding == 'rgb8':
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    if msg.encoding == 'bgr8':
        return img.copy()
    raise ValueError(f'Unsupported color encoding: {msg.encoding}')


def project_cube_hull(center: np.ndarray, yaw_deg: float, R_wc: np.ndarray,
                      t_wc: np.ndarray, fx: float, fy: float, cx_i: float,
                      cy_i: float, u1: int, v1: int) -> np.ndarray:
    """Project an upright 50 mm cube convex hull into cropped image coordinates."""
    rad = math.radians(yaw_deg)
    c, s = math.cos(rad), math.sin(rad)
    Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    pts_w = _CUBE_CORNERS @ Rz.T + center
    pts_c = (pts_w - t_wc) @ R_wc
    u = fx * pts_c[:, 0] / pts_c[:, 2] + cx_i - u1
    v = fy * pts_c[:, 1] / pts_c[:, 2] + cy_i - v1
    return cv2.convexHull(np.column_stack([u, v]).astype(np.float32)).astype(np.int32)


def _hull_centroid(poly: np.ndarray) -> np.ndarray:
    m = cv2.moments(poly)
    if m['m00'] < 1e-6:
        return poly.reshape(-1, 2).mean(axis=0).astype(np.float64)
    return np.array([m['m10'] / m['m00'], m['m01'] / m['m00']], dtype=np.float64)


def fit_rgb_silhouette_yaw(bgr: np.ndarray, info: CameraInfo, R_wc: np.ndarray,
                           t_wc: np.ndarray, cube_xyz, pad: int = 44):
    """Estimate cube yaw (mod 90 deg) via centroid-aligned 3D upright-cube silhouette IoU."""
    fx, fy, cx_i, cy_i = float(info.k[0]), float(info.k[4]), float(info.k[2]), float(info.k[5])
    center = np.array(cube_xyz, dtype=np.float64)
    p_c = R_wc.T @ (center - t_wc)
    if p_c[2] <= 0.1:
        return None
    u0 = int(round(fx * p_c[0] / p_c[2] + cx_i))
    v0 = int(round(fy * p_c[1] / p_c[2] + cy_i))
    u1, u2 = max(0, u0 - pad), min(int(info.width), u0 + pad)
    v1, v2 = max(0, v0 - pad), min(int(info.height), v0 + pad)
    if (u2 - u1) < 20 or (v2 - v1) < 20:
        return None

    crop = bgr[v1:v2, u1:u2]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    cy_c, cx_c = v0 - v1, u0 - u1
    patch_hsv = hsv[max(0, cy_c - 5):cy_c + 5, max(0, cx_c - 5):cx_c + 5]
    if patch_hsv.size == 0:
        return None

    s_med = float(np.median(patch_hsv[:, :, 1]))
    if s_med >= 55.0:
        ph = patch_hsv[:, :, 0].astype(np.float64) * (2.0 * math.pi / 180.0)
        h_med = (math.atan2(float(np.median(np.sin(ph))), float(np.median(np.cos(ph))))
                 * 180.0 / (2.0 * math.pi)) % 180.0
        dh = np.abs(hsv[:, :, 0].astype(np.float64) - h_med)
        dh = np.minimum(dh, 180.0 - dh)
        mask = (
            (dh <= 15.0)
            & (hsv[:, :, 1] >= max(45, int(0.40 * s_med)))
            & (hsv[:, :, 2] >= 35)
        ).astype(np.uint8)
        seg_mode = 'HSV'
    else:
        lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float32)
        lab_patch = lab[max(0, cy_c - 5):cy_c + 5, max(0, cx_c - 5):cx_c + 5].reshape(-1, 3)
        ref = np.median(lab_patch, axis=0)
        dist = np.linalg.norm(lab - ref, axis=2)
        mask = ((dist <= 13.0) & (hsv[:, :, 1] <= 50)).astype(np.uint8)
        seg_mode = 'Lab'

    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), dtype=np.uint8))
    num, labels, _, centroids = cv2.connectedComponentsWithStats(mask)
    if num <= 1:
        return None
    best = min(
        range(1, num),
        key=lambda k: (centroids[k][0] - cx_c) ** 2 + (centroids[k][1] - cy_c) ** 2,
    )
    if math.hypot(centroids[best][0] - cx_c, centroids[best][1] - cy_c) > 22.0:
        return None

    mask_bool = labels == best
    area = int(np.count_nonzero(mask_bool))
    ref_hull = project_cube_hull(center, 0.0, R_wc, t_wc, fx, fy, cx_i, cy_i, u1, v1)
    expected_area = float(cv2.contourArea(ref_hull))
    if expected_area < 100.0 or not (0.65 * expected_area <= area <= 1.35 * expected_area):
        return None

    ys, xs = np.nonzero(mask_bool)
    mask_c = np.array([float(xs.mean()), float(ys.mean())], dtype=np.float64)
    size_h, size_w = mask_bool.shape

    def score_deg(deg: float) -> float:
        poly = project_cube_hull(center, deg, R_wc, t_wc, fx, fy, cx_i, cy_i, u1, v1)
        shift = np.rint(mask_c - _hull_centroid(poly)).astype(np.int32)
        cand = np.zeros((size_h, size_w), dtype=np.uint8)
        cv2.fillConvexPoly(cand, poly + shift, 1)
        inter = int(np.count_nonzero(cand & mask_bool))
        union = area + int(np.count_nonzero(cand)) - inter
        return inter / union if union > 0 else 0.0

    best_yaw, best_iou = 0.0, -1.0
    for deg in range(-45, 45):
        iou = score_deg(float(deg))
        if iou > best_iou:
            best_iou, best_yaw = iou, float(deg)
    for k in range(-8, 9):
        deg = best_yaw + 0.25 * k
        iou = score_deg(deg)
        if iou > best_iou:
            best_iou, best_yaw = iou, deg

    return wrap_mod90(math.radians(best_yaw)), best_iou, area, expected_area, seg_mode


def make_htm(xyz, yaw: float = 0.0):
    """Downward-pointing panda_link8 HTM rotated CCW by yaw (folded to [-45, +45] deg)."""
    yaw = wrap_mod90(yaw)
    c, s = math.cos(yaw), math.sin(yaw)

    inv_s2 = 0.7071067811865476
    r00, r01 = inv_s2, -inv_s2
    r10, r11 = -inv_s2, -inv_s2
    n00 = c * r00 - s * r10
    n01 = c * r01 - s * r11
    n10 = s * r00 + c * r10
    n11 = s * r01 + c * r11

    return [
        n00, n01, 0.0, float(xyz[0]),
        n10, n11, 0.0, float(xyz[1]),
        0.0, 0.0, -1.0, float(xyz[2]),
        0.0, 0.0, 0.0, 1.0,
    ]


def htm_to_quat_xyzw(htm):
    """Extract normalized (x, y, z, w) quaternion from 16-element row-major HTM."""
    R = np.array(htm, dtype=np.float64).reshape(4, 4)[:3, :3]
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w, x, y, z = 0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w, x, y, z = (R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w, x, y, z = (R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w, x, y, z = (R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s
    n = math.sqrt(x * x + y * y + z * z + w * w)
    return (x / n, y / n, z / n, w / n)


class CubeHTMStacker(Node):
    def __init__(self, args):
        super().__init__('cube_htm_stacker')
        self.args = args
        self._msg_count = 0
        self._samples = {}
        self._collect_cubes = False
        self._last_preview_stamp = None
        self._latest_live = {}  # color -> (x, y, z, yaw_rad, stamp_mono)
        self._camera_info = None
        self._last_color_stamp = None
        self._rgb_frames = []
        self._collect_rgb = False
        self._tf_buffer = None
        self._tf_listener = None

        self.create_subscription(
            CubeStateArray, '/cascade/perception/cubes/preview', self.on_cubes, 10
        )
        if args.use_yaw and args.yaw_source == 'rgb':
            self._tf_buffer = tf2_ros.Buffer()
            self._tf_listener = tf2_ros.TransformListener(self._tf_buffer, self)
            self.create_subscription(
                CameraInfo, '/cascade/camera/color/camera_info',
                self._on_camera_info, qos_profile_sensor_data
            )
            self.create_subscription(
                Image, '/cascade/camera/color/image_raw',
                self._on_color_image, qos_profile_sensor_data
            )

        self.htm_client = ActionClient(self, HTMMotion, '/htm_motion')
        self.move_client = ActionClient(self, Move, '/panda_gripper/move')
        self.grasp_client = ActionClient(self, Grasp, '/panda_gripper/grasp')
        self._joint_state = None
        self._replanner_status = ''
        self._replanner_armed = False
        if args.use_replanner:
            self.create_subscription(JointState, '/joint_states', self._on_joint_state, 10)
            self.create_subscription(String, '/cascade_replanner/status', self._on_replanner_status, 10)
            self.ik_client = self.create_client(GetPositionIK, '/compute_ik')
            self.replan_target_pub = self.create_publisher(
                Float64MultiArray, '/cascade_replanner/target_joints', 10
            )
            self.replan_enable_cli = self.create_client(SetBool, '/cascade_replanner/enable')
            self.replan_start_cli = self.create_client(Trigger, '/cascade_replanner/start')
            self.replan_retreat_cli = self.create_client(Trigger, '/cascade_replanner/retreat')

    def _on_camera_info(self, msg: CameraInfo):
        self._camera_info = msg

    def _on_color_image(self, msg: Image):
        if not self._collect_rgb:
            return
        stamp = (msg.header.stamp.sec, msg.header.stamp.nanosec)
        if stamp == self._last_color_stamp:
            return
        self._last_color_stamp = stamp
        try:
            self._rgb_frames.append(decode_bgr(msg))
        except ValueError as exc:
            self.get_logger().warn(str(exc))

    def on_cubes(self, msg: CubeStateArray):
        stamp = (msg.header.stamp.sec, msg.header.stamp.nanosec)
        if stamp == self._last_preview_stamp:
            return
        self._last_preview_stamp = stamp

        now = time.monotonic()
        valid_any = False
        for cube in msg.cubes:
            p = cube.pose.position
            if not (self.args.min_cube_z <= float(p.z) <= self.args.max_cube_z):
                continue
            valid_any = True
            o = cube.pose.orientation
            yaw_rad, tilt_deg, up_label = extract_cube_orientation(o.x, o.y, o.z, o.w)
            key = cube.color.lower()
            self._latest_live[key] = (float(p.x), float(p.y), float(p.z), yaw_rad, now)
            if self._collect_cubes:
                self._samples.setdefault(key, []).append(
                    (int(cube.id), float(p.x), float(p.y), float(p.z), yaw_rad, tilt_deg, up_label)
                )
        if self._collect_cubes and valid_any:
            self._msg_count += 1

    def _flush_subscriptions(self, duration_s: float = 0.08):
        """Drain any queued ROS messages so the next observation only uses fresh frames."""
        self._collect_cubes = False
        self._collect_rgb = False
        end = time.monotonic() + duration_s
        while rclpy.ok() and time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.01)

    def _summarize_samples(self, target_color: str | None = None):
        cubes = []
        for color, rows in self._samples.items():
            if target_color is not None and color != target_color:
                continue
            cube_id = rows[-1][0]
            xs = [r[1] for r in rows]
            ys = [r[2] for r in rows]
            zs = [r[3] for r in rows]
            x = statistics.median(xs)
            y = statistics.median(ys)
            z = statistics.median(zs)
            inlier_xy = [(px, py) for px, py in zip(xs, ys) if math.hypot(px - x, py - y) <= 0.025]
            if len(inlier_xy) < 3:
                inlier_xy = list(zip(xs, ys))
            ixs = [p[0] for p in inlier_xy]
            iys = [p[1] for p in inlier_xy]
            xy_span_mm = math.hypot(max(ixs) - min(ixs), max(iys) - min(iys)) * 1000.0
            yaws = [r[4] for r in rows]
            det_yaw_mean, det_p75_deg, det_max_deg = robust_yaw_mod90(yaws)
            tilt_med = statistics.median(r[5] for r in rows)
            up_label = max(set(r[6] for r in rows), key=lambda lbl: sum(r[6] == lbl for r in rows))
            cubes.append({
                'id': cube_id,
                'color': color,
                'x': x,
                'y': y,
                'z': z,
                'xy_span_mm': xy_span_mm,
                'det_yaw_rad': det_yaw_mean,
                'det_p75_deg': det_p75_deg,
                'det_max_deg': det_max_deg,
                'tilt_deg': tilt_med,
                'up_label': up_label,
                'n': len(rows),
                'msg_count': self._msg_count,
                'rgb': None,
            })
        return sorted(cubes, key=lambda c: c['id'])

    def collect_cubes(self, timeout_s: float = 5.0, include_rgb: bool = True):
        """Capture a fresh snapshot of all visible cubes."""
        self._flush_subscriptions()
        self._samples = {}
        self._msg_count = 0
        self._collect_cubes = True
        deadline = time.monotonic() + timeout_s
        first_seen_at = None
        target_msgs = max(1, int(self.args.yaw_samples))
        try:
            while rclpy.ok() and time.monotonic() < deadline:
                rclpy.spin_once(self, timeout_sec=0.03)
                if self._msg_count > 0 and first_seen_at is None:
                    first_seen_at = time.monotonic()
                if self._msg_count >= target_msgs:
                    break
                if first_seen_at is not None and (time.monotonic() - first_seen_at) >= self.args.sample_time:
                    break
        finally:
            self._collect_cubes = False

        cubes = self._summarize_samples()
        if include_rgb and cubes and self.args.use_yaw and self.args.yaw_source == 'rgb':
            self._populate_rgb_yaws(cubes)
        return cubes

    def observe_cube_fresh(self, color: str, wait_timeout_s: float):
        """Wait for a single target cube to be freshly observed and stationary, then fit RGB yaw."""
        color = color.lower()
        overall_deadline = time.monotonic() + wait_timeout_s
        target_msgs = max(3, int(self.args.yaw_samples))
        attempt = 0

        while rclpy.ok() and time.monotonic() < overall_deadline:
            attempt += 1
            self._flush_subscriptions()
            self._samples = {}
            self._msg_count = 0
            self._collect_cubes = True

            window_deadline = min(overall_deadline, time.monotonic() + max(self.args.sample_time, 1.0))
            first_hit = None
            try:
                while rclpy.ok() and time.monotonic() < window_deadline:
                    rclpy.spin_once(self, timeout_sec=0.03)
                    rows = self._samples.get(color, [])
                    if rows and first_hit is None:
                        first_hit = time.monotonic()
                    if len(rows) >= target_msgs:
                        break
                    if first_hit is not None and (time.monotonic() - first_hit) >= self.args.sample_time:
                        break
            finally:
                self._collect_cubes = False

            matches = self._summarize_samples(target_color=color)
            if not matches or matches[0]['n'] < 3:
                continue

            c = matches[0]
            if c['xy_span_mm'] > self.args.settle_pos_mm:
                self.get_logger().info(
                    f"{color}: still moving (xy span {c['xy_span_mm']:.1f} mm > "
                    f"{self.args.settle_pos_mm:.1f} mm), waiting for cube to settle (attempt {attempt})..."
                )
                continue

            if self.args.use_yaw and self.args.yaw_source == 'rgb':
                self._populate_rgb_yaws([c])
            return c

        return None

    def check_cube_relocated(self, color: str, ref_xy, check_sec: float = 0.25) -> bool:
        """Brief pre-descent check at pick_above: returns True if cube is freshly seen elsewhere.

        If the cube is still directly beneath the gripper, the overhead camera may be occluded
        (no fresh detection) or see it near ref_xy -> returns False so descent proceeds.
        If the cube moved away from under the gripper, it becomes visible at its new XY -> True.
        """
        color = color.lower()
        self._flush_subscriptions(duration_s=0.05)
        start = time.monotonic()
        end = start + check_sec
        replan_thresh_m = self.args.replan_pos_mm / 1000.0
        last_ts = start
        shifted_hits = 0
        last_shift_mm = 0.0

        while rclpy.ok() and time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.02)
            live = self._latest_live.get(color)
            if live is not None and live[4] > last_ts:
                last_ts = live[4]
                shift_m = math.hypot(live[0] - ref_xy[0], live[1] - ref_xy[1])
                if shift_m > replan_thresh_m:
                    shifted_hits += 1
                    last_shift_mm = shift_m * 1000.0
                    if shifted_hits >= 2:
                        self.get_logger().warn(
                            f'{color} detected {last_shift_mm:.1f} mm away while hovering above '
                            f'(> {self.args.replan_pos_mm:.1f} mm) -> aborting descent & replanning!'
                        )
                        return True
        return False

    def _populate_rgb_yaws(self, cubes, timeout_s: float = 3.0):
        self._rgb_frames = []
        self._last_color_stamp = None
        self._collect_rgb = True
        target_frames = max(1, int(self.args.rgb_samples))
        deadline = time.monotonic() + timeout_s
        try:
            while rclpy.ok() and time.monotonic() < deadline:
                rclpy.spin_once(self, timeout_sec=0.02)
                if self._camera_info is not None and len(self._rgb_frames) >= target_frames:
                    break
        finally:
            self._collect_rgb = False

        if self._camera_info is None or not self._rgb_frames:
            self.get_logger().warn('No RGB images/CameraInfo received for --yaw-source rgb')
            return

        cam_frame = self._camera_info.header.frame_id
        tf = None
        tf_deadline = time.monotonic() + 1.0
        while rclpy.ok() and time.monotonic() < tf_deadline:
            try:
                tf = self._tf_buffer.lookup_transform('panda_link0', cam_frame, rclpy.time.Time()).transform
                break
            except Exception:
                rclpy.spin_once(self, timeout_sec=0.05)

        if tf is None:
            self.get_logger().warn(f'TF lookup panda_link0 -> {cam_frame} failed for --yaw-source rgb')
            return

        R_wc = quat_to_rot_matrix(tf.rotation.x, tf.rotation.y, tf.rotation.z, tf.rotation.w)
        t_wc = np.array([tf.translation.x, tf.translation.y, tf.translation.z], dtype=np.float64)

        for c in cubes:
            cube_xyz = (c['x'], c['y'], c['z'])
            yaws, ious, areas = [], [], []
            seg_mode = None
            exp_area = None
            for bgr in self._rgb_frames:
                res = fit_rgb_silhouette_yaw(bgr, self._camera_info, R_wc, t_wc, cube_xyz)
                if res is None:
                    continue
                y_rad, iou, area, exp_area, seg_mode = res
                if iou >= self.args.min_rgb_iou:
                    yaws.append(y_rad)
                    ious.append(iou)
                    areas.append(area)
            if yaws:
                mean_rad, p75_deg, max_deg = robust_yaw_mod90(yaws)
                c['rgb'] = {
                    'yaw_rad': mean_rad,
                    'p75_deg': p75_deg,
                    'max_deg': max_deg,
                    'mean_iou': float(statistics.mean(ious)),
                    'mean_area': float(statistics.mean(areas)),
                    'exp_area': float(exp_area or 0.0),
                    'n_ok': len(yaws),
                    'n_total': len(self._rgb_frames),
                    'mode': seg_mode,
                }
            else:
                c['rgb'] = {
                    'n_ok': 0,
                    'n_total': len(self._rgb_frames),
                }
        self._rgb_frames = []

    def _on_joint_state(self, msg: JointState):
        self._joint_state = msg

    def _on_replanner_status(self, msg: String):
        self._replanner_status = msg.data

    def _call_srv(self, client, req, timeout_s: float = 5.0):
        if not client.wait_for_service(timeout_sec=timeout_s):
            self.get_logger().error(f'Service {client.srv_name} unavailable')
            return None
        fut = client.call_async(req)
        rclpy.spin_until_future_complete(self, fut, timeout_sec=timeout_s)
        return fut.result() if fut.done() else None

    def _make_seed_js(self, seed_q):
        seed_js = JointState()
        seed_js.header = self._joint_state.header
        seed_js.name = list(self._joint_state.name)
        seed_js.position = list(self._joint_state.position)
        idx_map = {name: i for i, name in enumerate(seed_js.name)}
        for k, val in enumerate(seed_q, start=1):
            jname = f'panda_joint{k}'
            if jname in idx_map:
                seed_js.position[idx_map[jname]] = float(val)
        return seed_js

    def _compute_ik_joints(self, target_xyz, yaw: float):
        deadline = time.monotonic() + 3.0
        while rclpy.ok() and self._joint_state is None and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.05)
        if self._joint_state is None:
            self.get_logger().error('No /joint_states received for /compute_ik')
            return None

        htm = make_htm(target_xyz, yaw)
        qx, qy, qz, qw = htm_to_quat_xyzw(htm)
        ps = PoseStamped()
        ps.header.frame_id = 'panda_link0'
        ps.header.stamp = self.get_clock().now().to_msg()
        ps.pose.position.x = float(target_xyz[0])
        ps.pose.position.y = float(target_xyz[1])
        ps.pose.position.z = float(target_xyz[2])
        ps.pose.orientation.x = float(qx)
        ps.pose.orientation.y = float(qy)
        ps.pose.orientation.z = float(qz)
        ps.pose.orientation.w = float(qw)

        x, y = float(target_xyz[0]), float(target_xyz[1])
        q1_nom = max(-2.6, min(2.6, math.atan2(y, x)))
        r_xy = math.hypot(x, y)

        # Two upright (q3=0, q5=0) seeds pointing directly toward (x, y)
        mid_seed = [q1_nom, -0.10, 0.0, -2.55, 0.0, 2.45, 0.7854]
        far_seed = [q1_nom,  0.75, 0.0, -1.45, 0.0, 2.20, 0.7854]
        candidates = (
            [self._make_seed_js(mid_seed), self._make_seed_js(far_seed)]
            if r_xy < 0.58
            else [self._make_seed_js(far_seed), self._make_seed_js(mid_seed)]
        )

        best_q = None
        best_cost = float('inf')
        last_code = 'timeout'

        def solve_seed(seed_js):
            nonlocal last_code
            req = GetPositionIK.Request()
            req.ik_request.group_name = 'panda_arm'
            req.ik_request.ik_link_name = 'panda_link8'
            req.ik_request.pose_stamped = ps
            req.ik_request.robot_state.joint_state = seed_js
            req.ik_request.avoid_collisions = True
            req.ik_request.timeout.sec = 0
            req.ik_request.timeout.nanosec = 400_000_000
            res = self._call_srv(self.ik_client, req, timeout_s=2.0)
            if res is None or res.error_code.val != 1:
                last_code = res.error_code.val if res is not None else 'timeout'
                return None
            by_name = dict(zip(res.solution.joint_state.name, res.solution.joint_state.position))
            try:
                return [float(by_name[f'panda_joint{k}']) for k in range(1, 8)]
            except KeyError as exc:
                self.get_logger().error(f'IK solution missing joint: {exc}')
                return None

        def posture_cost(q):
            dq1 = math.atan2(math.sin(q[0] - q1_nom), math.cos(q[0] - q1_nom))
            return 3.0 * abs(q[2]) + 1.5 * abs(q[4]) + 1.0 * abs(dq1)

        for seed_js in candidates:
            q = solve_seed(seed_js)
            if q is not None:
                c = posture_cost(q)
                if c < best_cost:
                    best_cost, best_q = c, q

        # Fall back to live-state seeding only if upright seeds fail or twist badly
        if best_q is None or abs(best_q[2]) > 0.35:
            q_live = solve_seed(self._joint_state)
            if q_live is not None:
                c_live = posture_cost(q_live)
                if c_live < best_cost:
                    best_cost, best_q = c_live, q_live

        if best_q is None:
            self.get_logger().error(
                f'/compute_ik failed for {target_xyz} yaw={math.degrees(yaw):+.1f}deg (code={last_code})'
            )
            return None

        self.get_logger().debug(
            f'IK upright pick: j1={math.degrees(best_q[0]):+.1f} j3={math.degrees(best_q[2]):+.1f} '
            f'j5={math.degrees(best_q[4]):+.1f} deg'
        )
        return best_q

    def _current_arm_joints(self):
        if self._joint_state is None:
            return None
        by_name = dict(zip(self._joint_state.name, self._joint_state.position))
        if not all(f'panda_joint{k}' in by_name for k in range(1, 8)):
            return None
        return [float(by_name[f'panda_joint{k}']) for k in range(1, 8)]

    def _send_via_replanner(self, target_xyz, yaw: float, watch_color=None, watch_ref_xy=None) -> str:
        if not self._replanner_armed:
            res = self._call_srv(self.replan_enable_cli, SetBool.Request(data=True), timeout_s=5.0)
            if res is None or not res.success:
                self.get_logger().error(f'Failed to arm cascade_replanner: {getattr(res, "message", "timeout")}')
                return 'failed'
            self._replanner_armed = True

        q_goal = self._compute_ik_joints(target_xyz, yaw)
        if q_goal is None:
            return 'ik_failed'

        msg = Float64MultiArray()
        msg.data = q_goal
        self.replan_target_pub.publish(msg)
        t_wait = time.monotonic() + 0.15
        while rclpy.ok() and time.monotonic() < t_wait:
            rclpy.spin_once(self, timeout_sec=0.03)

        start_deadline = time.monotonic() + self.args.replanner_timeout
        last_log = 0.0
        while rclpy.ok() and time.monotonic() < start_deadline:
            res = self._call_srv(self.replan_start_cli, Trigger.Request(), timeout_s=5.0)
            if res is not None and res.success:
                break
            msg_txt = getattr(res, 'message', 'timeout')
            transient = any(
                k in msg_txt.lower()
                for k in ('clearance=0', 'not ready', 'busy', 'already', 'stopping', 'holding', 'waiting')
            )
            if not transient:
                self.get_logger().error(f'cascade_replanner/start failed: {msg_txt}')
                return 'failed'
            now = time.monotonic()
            if now - last_log >= 2.0:
                self.get_logger().info(f'Waiting for replanner clearance/readiness ({msg_txt})...')
                last_log = now
            # If the target cube moved again while waiting for clearance, re-observe cleanly
            if watch_color and watch_ref_xy is not None:
                live = self._latest_live.get(watch_color)
                if live is not None and math.hypot(live[0] - watch_ref_xy[0], live[1] - watch_ref_xy[1]) > (self.args.replan_pos_mm / 1000.0):
                    self.get_logger().warn(f'{watch_color} shifted again while waiting for clearance -> re-observing!')
                    return 'replanned'
            self.replan_target_pub.publish(msg)
            t_retry = time.monotonic() + 0.35
            while rclpy.ok() and time.monotonic() < t_retry:
                rclpy.spin_once(self, timeout_sec=0.04)
        else:
            self.get_logger().error('Timed out waiting for cascade_replanner to become ready')
            return 'failed'

        replan_thresh_m = self.args.replan_pos_mm / 1000.0
        move_started = time.monotonic()
        last_checked_ts = move_started
        last_tick = move_started
        last_wait_log = 0.0
        shift_streak = 0
        deadline = move_started + self.args.replanner_timeout

        while rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.04)
            now = time.monotonic()
            dt = now - last_tick
            last_tick = now
            st_cur = self._replanner_status.upper()
            if st_cur.startswith(('WAITING', 'STOPPING', 'REPLANNING')):
                # Do not time out while safely waiting on an obstacle or computing a detour.
                deadline += dt
                if now - last_wait_log >= 5.0:
                    self.get_logger().info(f'Obstacle wait/replan active: {self._replanner_status}')
                    last_wait_log = now

            if watch_color and watch_ref_xy is not None:
                live = self._latest_live.get(watch_color)
                if live is not None and live[4] > last_checked_ts:
                    last_checked_ts = live[4]
                    shift_m = math.hypot(live[0] - watch_ref_xy[0], live[1] - watch_ref_xy[1])
                    shift_streak = shift_streak + 1 if shift_m > replan_thresh_m else 0
                    if shift_streak >= 3:
                        self.get_logger().warn(
                            f'{watch_color} moved {shift_m * 1000.0:.1f} mm mid-motion -> replanning via cascade_replanner!'
                        )
                        return 'replanned'

            q_now = self._current_arm_joints()
            if q_now is not None and (time.monotonic() - move_started) > 0.35:
                max_err = max(abs(a - b) for a, b in zip(q_now, q_goal))
                st_up = self._replanner_status.upper()
                if max_err < 0.035 and ('IDLE' in st_up or not st_up):
                    return 'ok'
                if 'FAULT' in st_up or 'DISARMED' in st_up:
                    self.get_logger().error(f'cascade_replanner stopped with status: {self._replanner_status}')
                    self._replanner_armed = False
                    return 'failed'

        self.get_logger().error(f'Timed out waiting for cascade_replanner at {target_xyz}')
        return 'failed'

    def send_htm(self, xyz, yaw: float = 0.0, v_scale: float = 0.15,
                 watch_color: str | None = None, watch_ref_xy=None) -> str:
        """Execute an HTM motion via /htm_motion or cascade_replanner. Returns 'ok', 'replanned', or 'failed'."""
        clamped_z = max(float(xyz[2]), self.args.min_link8_z)
        if self.args.use_replanner:
            return self._send_via_replanner(
                [float(xyz[0]), float(xyz[1]), clamped_z], yaw, watch_color, watch_ref_xy
            )
        target = [float(xyz[0]), float(xyz[1]), clamped_z]
        if clamped_z != float(xyz[2]):
            self.get_logger().warn(
                f'Clamped link8 z from {xyz[2]:.4f} to min_link8_z={clamped_z:.4f}'
            )

        if not self.htm_client.wait_for_server(timeout_sec=5.0):
            self.get_logger().error('/htm_motion action server unavailable')
            return 'failed'

        goal = HTMMotion.Goal()
        goal.htm = make_htm(target, yaw)
        goal.v_scale = float(v_scale)

        send_fut = self.htm_client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, send_fut)
        gh = send_fut.result()
        if gh is None or not gh.accepted:
            self.get_logger().error(f'HTM goal rejected for {target}')
            return 'failed'

        res_fut = gh.get_result_async()
        replan_thresh_m = self.args.replan_pos_mm / 1000.0
        move_started = time.monotonic()
        last_checked_ts = move_started
        shift_streak = 0

        while rclpy.ok() and not res_fut.done():
            rclpy.spin_once(self, timeout_sec=0.03)
            if watch_color and watch_ref_xy is not None:
                live = self._latest_live.get(watch_color)
                if live is not None and live[4] > last_checked_ts:
                    last_checked_ts = live[4]
                    shift_m = math.hypot(live[0] - watch_ref_xy[0], live[1] - watch_ref_xy[1])
                    if shift_m > replan_thresh_m:
                        shift_streak += 1
                    else:
                        shift_streak = 0
                    if shift_streak >= 3:
                        self.get_logger().warn(
                            f'{watch_color} moved {shift_m * 1000.0:.1f} mm mid-motion '
                            f'(> {self.args.replan_pos_mm:.1f} mm) -> cancelling & replanning!'
                        )
                        cancel_fut = gh.cancel_goal_async()
                        rclpy.spin_until_future_complete(self, cancel_fut, timeout_sec=2.0)
                        rclpy.spin_until_future_complete(self, res_fut, timeout_sec=3.0)
                        return 'replanned'

        res = res_fut.result()
        if res is None or not res.result.success:
            err = res.result.error if res is not None else 'no result'
            self.get_logger().error(f'HTM motion failed at {target}: {err}')
            return 'failed'
        return 'ok'

    def gripper_open(self, width: float = 0.08, speed: float = 0.1) -> bool:
        if not self.move_client.wait_for_server(timeout_sec=5.0):
            self.get_logger().error('/panda_gripper/move unavailable')
            return False
        goal = Move.Goal(width=float(width), speed=float(speed))
        fut = self.move_client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, fut)
        gh = fut.result()
        if gh is None or not gh.accepted:
            return False
        res_fut = gh.get_result_async()
        rclpy.spin_until_future_complete(self, res_fut)
        res = res_fut.result()
        return bool(res and res.result.success)

    def gripper_grasp(self, width: float, force: float, speed: float = 0.05) -> bool:
        if not self.grasp_client.wait_for_server(timeout_sec=5.0):
            self.get_logger().error('/panda_gripper/grasp unavailable')
            return False
        goal = Grasp.Goal()
        goal.width = float(width)
        goal.speed = float(speed)
        goal.force = float(force)
        goal.epsilon.inner = 0.015
        goal.epsilon.outer = 0.015
        fut = self.grasp_client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, fut)
        gh = fut.result()
        if gh is None or not gh.accepted:
            return False
        res_fut = gh.get_result_async()
        rclpy.spin_until_future_complete(self, res_fut)
        res = res_fut.result()
        return bool(res and res.result.success)

    def _select_pick_yaw(self, c, place_yaw: float, yaw_offset: float) -> float:
        if not self.args.use_yaw:
            return place_yaw

        if self.args.yaw_source == 'rgb':
            info = c['rgb']
            min_ok = max(3, info['n_total'] // 2) if info is not None else 3
            if info is not None and info['n_ok'] >= min_ok and info['p75_deg'] <= self.args.max_yaw_spread_deg:
                return wrap_mod90(info['yaw_rad'] + yaw_offset)
            self.get_logger().warn(
                f"{c['color']}: RGB silhouette yaw unavailable/noisy -> falling back to detector yaw"
            )

        min_obs = max(3, c['msg_count'] // 2)
        if c['n'] < min_obs:
            self.get_logger().warn(
                f"{c['color']}: only {c['n']}/{c['msg_count']} frames (< {min_obs}), "
                f"falling back to yaw={math.degrees(place_yaw):+.1f} deg"
            )
            return place_yaw
        if c['tilt_deg'] > self.args.max_tilt_deg:
            self.get_logger().warn(
                f"{c['color']}: tilt {c['tilt_deg']:.1f} deg > max_tilt_deg "
                f"({self.args.max_tilt_deg:.1f}), falling back to yaw={math.degrees(place_yaw):+.1f} deg"
            )
            return place_yaw
        if c['det_p75_deg'] > self.args.max_yaw_spread_deg:
            self.get_logger().warn(
                f"{c['color']}: detector yaw p75 {c['det_p75_deg']:.1f} deg > max_yaw_spread_deg "
                f"({self.args.max_yaw_spread_deg:.1f}), falling back to yaw={math.degrees(place_yaw):+.1f} deg"
            )
            return place_yaw
        return wrap_mod90(c['det_yaw_rad'] + yaw_offset)

    def _log_cube_observation(self, c, label: str):
        rgb_str = ''
        if c['rgb'] is not None:
            r = c['rgb']
            if r['n_ok'] > 0:
                rgb_str = (
                    f" | rgb[{r['mode']}]={math.degrees(r['yaw_rad']):+.1f}deg "
                    f"(IoU={r['mean_iou']:.3f}, p75={r['p75_deg']:.1f}deg, "
                    f"area={r['mean_area']:.0f}/{r['exp_area']:.0f}px, n={r['n_ok']}/{r['n_total']})"
                )
            else:
                rgb_str = f" | rgb=NONE (0/{r['n_total']})"
        self.get_logger().info(
            f"  [{label}] {c['color']}(id={c['id']}, n={c['n']}, xy_span={c['xy_span_mm']:.1f}mm): "
            f"pos=({c['x']:.3f}, {c['y']:.3f}, {c['z']:.3f}) "
            f"up={c['up_label']} tilt={c['tilt_deg']:.1f}deg "
            f"det_yaw={math.degrees(c['det_yaw_rad']):+.1f}deg "
            f"(p75={c['det_p75_deg']:.1f}deg){rgb_str}"
        )

    def _reobserve_with_home_fallback(self, color: str, home, v_fast: float):
        c = self.observe_cube_fresh(color, wait_timeout_s=self.args.observe_timeout)
        if c is not None:
            return c
        self.get_logger().warn(
            f'{color} not seen cleanly within {self.args.observe_timeout:.1f}s '
            f'(possible arm occlusion); moving to home and retrying...'
        )
        if self.send_htm(home, yaw=0.0, v_scale=v_fast) != 'ok':
            return None
        return self.observe_cube_fresh(color, wait_timeout_s=self.args.reobserve_timeout)

    def _prompt_bring_cube_near(
        self, color: str, pick_pose, stage: str, home, v_fast: float,
        place_yaw: float, yaw_offset: float, z_tcp: float, z_app: float,
    ):
        import select
        import sys

        r_xy = math.hypot(pick_pose[0], pick_pose[1])
        last_failed_xy = (
            pick_pose[0] - self.args.pick_x_offset,
            pick_pose[1] - self.args.pick_y_offset,
        )
        self.get_logger().warn(
            f"{color} is unreachable at link8={[round(v, 3) for v in pick_pose]} "
            f"(r_xy={r_xy:.3f}m, stage={stage}). Watching camera to auto-resume once moved closer."
        )
        print(
            "\n" + "=" * 74 + "\n"
            f"[UNREACHABLE CUBE] '{color}' at x={pick_pose[0]:.3f}m, y={pick_pose[1]:.3f}m "
            f"(r_xy={r_xy:.3f}m; failed IK on {stage})\n"
            f"  -> Move the '{color}' cube closer to the robot (within ~0.72 m) and pull\n"
            "     your hand clear -- the arm will AUTOMATICALLY resume once stable & reachable.\n"
            f"  -> Optional: type 's'+Enter to skip '{color}', or 'q'+Enter to stop.\n"
            + "=" * 74,
            flush=True,
        )

        anchor_xy = None
        stable_since = None
        last_status_log = time.monotonic()

        while rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.05)
            now = time.monotonic()

            # Non-blocking check for optional s (skip) / q (quit) / Enter (force re-check)
            force_check = False
            try:
                if sys.stdin and not sys.stdin.closed:
                    ready, _, _ = select.select([sys.stdin], [], [], 0.0)
                    if ready:
                        ans = sys.stdin.readline().strip().lower()
                        if ans in ('q', 'quit'):
                            return 'quit', None
                        if ans in ('s', 'skip'):
                            self.get_logger().warn(f"Skipping '{color}' at user request.")
                            return 'skip', None
                        force_check = True
            except Exception:
                pass

            live = self._latest_live.get(color)
            if not force_check:
                if live is None or (now - live[4]) > 0.8:
                    anchor_xy = None
                    stable_since = None
                    continue

                lx, ly = live[0], live[1]
                if math.hypot(lx - last_failed_xy[0], ly - last_failed_xy[1]) < 0.020:
                    anchor_xy = None
                    stable_since = None
                    if now - last_status_log >= 5.0:
                        self.get_logger().info(
                            f"Still waiting for '{color}' to be moved closer "
                            f"(currently r_xy={math.hypot(lx, ly):.3f}m)..."
                        )
                        last_status_log = now
                    continue

                if anchor_xy is None or math.hypot(lx - anchor_xy[0], ly - anchor_xy[1]) > 0.012:
                    anchor_xy = (lx, ly)
                    stable_since = now
                    continue

                # Wait 1.0 s of stillness so user finishes placing cube and clears hand
                if (now - stable_since) < 1.0:
                    continue

            self._flush_subscriptions(0.15)
            new_c = self._reobserve_with_home_fallback(color, home, v_fast)
            if new_c is None:
                anchor_xy = None
                stable_since = None
                continue

            new_yaw = self._select_pick_yaw(new_c, place_yaw, yaw_offset)
            nx = new_c['x'] + self.args.pick_x_offset
            ny = new_c['y'] + self.args.pick_y_offset
            nz = new_c['z'] + z_tcp
            new_pick_pose = [nx, ny, nz]
            new_pick_above = [nx, ny, nz + z_app]
            new_r = math.hypot(nx, ny)

            reachable = True
            if self.args.use_replanner:
                if self._compute_ik_joints(new_pick_above, new_yaw) is None:
                    reachable = False
                elif not self.args.hover_only and self._compute_ik_joints(new_pick_pose, new_yaw) is None:
                    reachable = False
            else:
                reachable = new_r <= 0.74

            if reachable:
                self.get_logger().info(
                    f"'{color}' moved into workspace at x={nx:.3f}m, y={ny:.3f}m "
                    f"(r_xy={new_r:.3f}m) -> auto-resuming!"
                )
                return 'retry', new_c

            last_failed_xy = (new_c['x'], new_c['y'])
            anchor_xy = None
            stable_since = None
            last_status_log = time.monotonic()
            self.get_logger().warn(
                f"'{color}' moved to x={nx:.3f}m, y={ny:.3f}m (r_xy={new_r:.3f}m), "
                "still outside IK reach -- slide it a bit closer (within ~0.72 m)."
            )

        return 'quit', None

    def _vscene(self):
        if getattr(self, 'args', None) is not None and getattr(self.args, 'no_virtual_cubes', False):
            return None
        if not hasattr(self, '_virtual_scene'):
            self._virtual_scene = VirtualCubeScene(self)
        return self._virtual_scene

    def run(self):
        if self.args.colors:
            color_order = [c.lower() for c in self.args.colors]
            initial_by_color = {}
        else:
            initial = self.collect_cubes(include_rgb=False)
            if not initial:
                self.get_logger().error('No cubes received on /cascade/perception/cubes/preview')
                return
            color_order = [c['color'] for c in initial]
            initial_by_color = {c['color']: c for c in initial}

        vs = self._vscene()
        if vs is not None:
            spawn_map = dict(initial_by_color)
            if not spawn_map:
                detected = self.collect_cubes(include_rgb=False) or []
                spawn_map = {c['color']: c for c in detected}
            if spawn_map:
                vs.sync_all(
                    spawn_map, self.args.pick_x_offset, self.args.pick_y_offset,
                    MEASURED_CUBE_HEIGHTS_M, self.args.cube_height,
                )

        place_yaw = wrap_mod90(math.radians(self.args.place_yaw_deg))
        yaw_offset = math.radians(self.args.yaw_offset_deg)
        live_replan = not self.args.no_live_replan

        self.get_logger().info(
            f'Real-time stack plan: order={color_order}, use_yaw={self.args.use_yaw}, '
            f'yaw_source={self.args.yaw_source}, place_yaw={math.degrees(place_yaw):+.1f} deg, '
            f'live_replan={live_replan} (thresh={self.args.replan_pos_mm:.1f} mm, '
            f'verify_above={self.args.verify_above_sec:.2f} s)'
        )

        home = [0.30, 0.00, 0.48]
        bx, by, bz = self.args.place
        z_tcp = self.args.tcp_z_offset
        z_app = self.args.approach_z
        v_fast = self.args.v_fast
        v_slow = self.args.v_slow
        cum_height = 0.0

        for i, color in enumerate(color_order):
            if self.args.reobserve_from_home and i > 0:
                self.get_logger().info(f'Moving to home for unobstructed view of {color}...')
                if self.send_htm(home, yaw=0.0, v_scale=v_fast) != 'ok':
                    return

            c = self._reobserve_with_home_fallback(color, home, v_fast)
            if c is None:
                self.get_logger().error(f'{color} still not detected; aborting stack.')
                return

            prev = initial_by_color.get(color)
            if prev is not None:
                shift_mm = math.hypot(c['x'] - prev['x'], c['y'] - prev['y']) * 1000.0
                if shift_mm >= 3.0:
                    self.get_logger().info(
                        f'{color} moved {shift_mm:.1f} mm since startup -> using live pose!'
                    )

            h = MEASURED_CUBE_HEIGHTS_M.get(color, self.args.cube_height)
            place_z = bz + z_tcp + cum_height
            place_above = [bx, by, place_z + z_app]
            place_pose = [bx, by, place_z]

            skipped = False
            replan_count = 0
            while True:
                self._log_cube_observation(c, f'LIVE {i + 1}/{len(color_order)}')
                pick_yaw = self._select_pick_yaw(c, place_yaw, yaw_offset)

                pick_x = c['x'] + self.args.pick_x_offset
                pick_y = c['y'] + self.args.pick_y_offset
                pick_z = c['z'] + z_tcp
                pick_above = [pick_x, pick_y, pick_z + z_app]
                pick_pose = [pick_x, pick_y, pick_z]
                vs = self._vscene()
                if vs is not None:
                    vs.upsert_world_cube(color, [pick_x, pick_y, c['z']], pick_yaw, h)

                self.get_logger().info(
                    f"[{i + 1}/{len(color_order)}] {color}: "
                    f"pick link8={[round(v, 3) for v in pick_pose]} yaw={math.degrees(pick_yaw):+.1f}deg -> "
                    f"place link8={[round(v, 3) for v in place_pose]} yaw={math.degrees(place_yaw):+.1f}deg"
                )

                # Pre-check pick reachability before moving so out-of-reach cubes never abort the run
                if self.args.use_replanner:
                    failed_stage = None
                    if self._compute_ik_joints(pick_above, pick_yaw) is None:
                        failed_stage = 'pick_above'
                    elif not self.args.hover_only and self._compute_ik_joints(pick_pose, pick_yaw) is None:
                        failed_stage = 'pick_pose'
                    if failed_stage is not None:
                        action, new_c = self._prompt_bring_cube_near(
                            color, pick_pose, failed_stage, home, v_fast,
                            place_yaw, yaw_offset, z_tcp, z_app,
                        )
                        if action == 'retry':
                            c = new_c
                            replan_count = 0
                            continue
                        if action == 'skip':
                            skipped = True
                            break
                        return

                if not self.args.hover_only:
                    if not self.gripper_open(0.08):
                        self.get_logger().error('Failed to open gripper')
                        return

                watch_c = color if live_replan else None
                watch_xy = (c['x'], c['y']) if live_replan else None

                # Phase A: Transit to pick_above (watched)
                status = self.send_htm(
                    pick_above, yaw=pick_yaw, v_scale=v_fast,
                    watch_color=watch_c, watch_ref_xy=watch_xy,
                )
                if status == 'replanned':
                    replan_count += 1
                    if replan_count > self.args.max_replans:
                        self.get_logger().error(f'{color}: exceeded {self.args.max_replans} replans.')
                        return
                    c = self._reobserve_with_home_fallback(color, home, v_fast)
                    if c is None:
                        self.get_logger().error(f'{color} lost during transit replan.')
                        return
                    continue
                if status == 'ik_failed':
                    action, new_c = self._prompt_bring_cube_near(
                        color, pick_pose, 'pick_above', home, v_fast,
                        place_yaw, yaw_offset, z_tcp, z_app,
                    )
                    if action == 'retry':
                        c = new_c
                        replan_count = 0
                        continue
                    if action == 'skip':
                        skipped = True
                        break
                    return
                if status != 'ok':
                    return

                # Phase B: Pre-descent check right at pick_above
                if live_replan and self.args.verify_above_sec > 0.0:
                    if self.check_cube_relocated(color, (c['x'], c['y']), self.args.verify_above_sec):
                        replan_count += 1
                        if replan_count > self.args.max_replans:
                            self.get_logger().error(f'{color}: exceeded {self.args.max_replans} replans.')
                            return
                        c = self._reobserve_with_home_fallback(color, home, v_fast)
                        if c is None:
                            self.get_logger().error(f'{color} lost during pre-descent replan.')
                            return
                        continue

                if self.args.hover_only:
                    if self.args.hover_pause > 0.0:
                        time.sleep(self.args.hover_pause)
                    if self.send_htm(place_above, yaw=place_yaw, v_scale=v_fast) != 'ok':
                        return
                    break

                # Phase C: Descent to pick_pose (also watched)
                status = self.send_htm(
                    pick_pose, yaw=pick_yaw, v_scale=v_slow,
                    watch_color=watch_c, watch_ref_xy=watch_xy,
                )
                if status == 'replanned':
                    if self.send_htm(pick_above, yaw=pick_yaw, v_scale=v_fast) != 'ok':
                        return
                    replan_count += 1
                    if replan_count > self.args.max_replans:
                        self.get_logger().error(f'{color}: exceeded {self.args.max_replans} replans.')
                        return
                    c = self._reobserve_with_home_fallback(color, home, v_fast)
                    if c is None:
                        self.get_logger().error(f'{color} lost during descent replan.')
                        return
                    continue
                if status == 'ik_failed':
                    self.send_htm(home, yaw=place_yaw, v_scale=v_fast)
                    action, new_c = self._prompt_bring_cube_near(
                        color, pick_pose, 'pick_pose', home, v_fast,
                        place_yaw, yaw_offset, z_tcp, z_app,
                    )
                    if action == 'retry':
                        c = new_c
                        replan_count = 0
                        continue
                    if action == 'skip':
                        skipped = True
                        break
                    return
                if status != 'ok':
                    return

                # Phase D: Grasp (with missed-grasp relocation recovery)
                if not self.gripper_grasp(self.args.grasp_width, self.args.grasp_force):
                    self.get_logger().warn(
                        f'Grasp failed on {color} (cube may have moved); retreating to re-check...'
                    )
                    self.gripper_open(0.08)
                    if self.send_htm(pick_above, yaw=pick_yaw, v_scale=v_fast) != 'ok':
                        return
                    if not live_replan or replan_count >= self.args.max_replans:
                        self.get_logger().error(f'Aborting after failed grasp on {color}.')
                        return
                    replan_count += 1
                    c = self._reobserve_with_home_fallback(color, home, v_fast)
                    if c is None:
                        self.get_logger().error(f'{color} not found after missed grasp.')
                        return
                    continue

                vs = self._vscene()
                if vs is not None:
                    vs.attach_cube(color, z_tcp, h)

                if self.send_htm(pick_above, yaw=pick_yaw, v_scale=v_fast) != 'ok':
                    return
                if self.send_htm(place_above, yaw=place_yaw, v_scale=v_fast) != 'ok':
                    return
                if self.send_htm(place_pose, yaw=place_yaw, v_scale=v_slow) != 'ok':
                    return
                if not self.gripper_open(0.08):
                    self.get_logger().error('Failed to release cube')
                    return
                vs = self._vscene()
                if vs is not None:
                    vs.detach_and_place_cube(color, [bx, by, bz + cum_height], place_yaw, h)
                if self.send_htm(place_above, yaw=place_yaw, v_scale=v_fast) != 'ok':
                    return
                break

            if not skipped:
                cum_height += h

        self.send_htm(home, yaw=0.0, v_scale=v_fast)
        self.get_logger().info('Stacking sequence complete.')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--place', nargs=3, type=float, default=[0.42, 0.00, 0.030],
                        help='Base stack cube-center XYZ in panda_link0 (meters)')
    parser.add_argument('--cube-height', type=float, default=0.050,
                        help='Fallback cube height increment for unlisted colors (m)')
    parser.add_argument('--tcp-z-offset', type=float, default=0.105,
                        help='panda_link8 height above cube center at grasp (m)')
    parser.add_argument('--min-link8-z', type=float, default=0.115,
                        help='Safety floor for panda_link8 Z (m)')
    parser.add_argument('--min-cube-z', type=float, default=0.010,
                        help='Ignore detections below this Z in panda_link0 (m)')
    parser.add_argument('--max-cube-z', type=float, default=0.075,
                        help='Ignore detections above this Z (filters robot arm false positives)')
    parser.add_argument('--approach-z', type=float, default=0.22,
                        help='Hover height above pick/place (m)')
    parser.add_argument('--pick-x-offset', type=float, default=0.0,
                        help='X offset added to detected cube position in panda_link0 (m)')
    parser.add_argument('--pick-y-offset', type=float, default=0.0,
                        help='Y offset added to detected cube position in panda_link0 (m)')
    parser.add_argument('--grasp-width', type=float, default=0.050, help='Cube width (m)')
    parser.add_argument('--grasp-force', type=float, default=20.0, help='Grasp force (N)')
    parser.add_argument('--v-fast', type=float, default=0.15, help='Transit velocity scale (0-1)')
    parser.add_argument('--v-slow', type=float, default=0.05, help='Descent velocity scale (0-1)')
    parser.add_argument('--colors', nargs='*', default=[],
                        help='Optional ordered color subset, e.g. --colors blue yellow red')
    parser.add_argument('--use-yaw', action='store_true',
                        help='Align gripper yaw to each cube (mod 90 deg) at pick, rotate to --place-yaw-deg at place')
    parser.add_argument('--yaw-source', choices=['rgb', 'detector'], default='rgb',
                        help='Yaw estimator when --use-yaw is enabled (default: rgb silhouette IoU)')
    parser.add_argument('--rgb-samples', type=int, default=8,
                        help='Number of unique RGB frames to aggregate for --yaw-source rgb')
    parser.add_argument('--min-rgb-iou', type=float, default=0.75,
                        help='Minimum silhouette IoU for accepting an RGB yaw fit')
    parser.add_argument('--place-yaw-deg', type=float, default=0.0,
                        help='Target tower yaw in panda_link0 (deg, folded to [-45, +45])')
    parser.add_argument('--yaw-offset-deg', type=float, default=0.0,
                        help='Optional constant trim added to detected pick yaw (deg)')
    parser.add_argument('--max-tilt-deg', type=float, default=20.0,
                        help='Fallback to place yaw if detected cube tilts more than this from +Z (deg)')
    parser.add_argument('--max-yaw-spread-deg', type=float, default=8.0,
                        help='Fallback to place yaw if multi-frame yaw p75 spread exceeds this (deg)')
    parser.add_argument('--yaw-samples', type=int, default=10,
                        help='Number of preview frames to aggregate for median pose and detector yaw')
    parser.add_argument('--sample-time', type=float, default=1.2,
                        help='Max seconds to wait for additional preview frames per observation')
    parser.add_argument('--settle-pos-mm', type=float, default=10.0,
                        help='Max XY motion (mm) across observation window to consider cube stationary')
    parser.add_argument('--observe-timeout', type=float, default=3.0,
                        help='Seconds to wait for next cube before moving to home')
    parser.add_argument('--reobserve-timeout', type=float, default=8.0,
                        help='Seconds to wait for cube after moving to home or during replan')
    parser.add_argument('--reobserve-from-home', action='store_true',
                        help='Always move to home between cubes for an unobstructed camera view')
    parser.add_argument('--live-replan', action='store_true',
                        help='Kept for backward compatibility (live replanning is now ON by default)')
    parser.add_argument('--no-live-replan', action='store_true',
                        help='Disable mid-transit, pre-descent, and mid-descent live replanning')
    parser.add_argument('--replan-pos-mm', type=float, default=25.0,
                        help='XY shift (mm) that triggers cancel + replan during approach/hover/descent')
    parser.add_argument('--verify-above-sec', type=float, default=0.25,
                        help='Seconds to verify cube has not relocated before descending from pick_above')
    parser.add_argument('--max-replans', type=int, default=5,
                        help='Maximum replan/retry attempts per cube')
    parser.add_argument('--hover-pause', type=float, default=2.0,
                        help='Pause seconds above pick cube during --hover-only for visual alignment check')
    parser.add_argument('--use-replanner', action='store_true',
                        help='Route motion through MoveIt /compute_ik + cascade_replanner (Stage 3 obstacle avoidance)')
    parser.add_argument('--replanner-timeout', type=float, default=60.0,
                        help='Max seconds to wait for cascade_replanner (includes obstacle HOLD time)')
    parser.add_argument('--no-virtual-cubes', action='store_true',
                        help='Disable MoveIt/RViz virtual cube pick-and-stack visualization')
    parser.add_argument('--hover-only', action='store_true',
                        help='Dry run: move only to hover poses above pick and place')
    args = parser.parse_args()

    rclpy.init()
    node = CubeHTMStacker(args)
    try:
        node.run()
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
