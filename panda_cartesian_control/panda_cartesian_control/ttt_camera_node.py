#!/usr/bin/env python3
"""
ttt_camera_node.py
=========================
Production camera vision for TicTacToe. This is the deployable version:
NO calibration mode, NO interactive threshold editing. It runs with the
HSV ranges you already calibrated (copied in below verbatim) and a fixed
manual exposure of 500.

Detection is now split into two independent concerns that used to be
tangled together:

  1. COLOR DETECTION - "is this pixel a black piece / a red piece?"
     Black has TWO calibrated HSV windows (black_variant_a /
     black_variant_b) because its appearance measurably shifts with
     background (on the yellow platform vs. on the table). Both windows
     are OR'd into a single mask before contour extraction, so a black
     piece is detected the same way regardless of which window it
     happens to fall in.
     Red has ONE calibrated HSV window because its appearance does not
     change with background - there is no "on_grid" vs "general" red
     range, just "red".

  2. LOCATION CLASSIFICATION - "is this detected piece on the grid or
     not?" This is decided PURELY by geometry: whether the piece's
     centroid falls inside the yellow platform's rotated bounding box
     (see classify_by_grid()). It no longer depends on which color
     range fired. This applies identically to red and black, so
     unplayed RED pieces are now actually tracked too (previously
     red_general was computed nowhere and only black feed the
     unplayed-piece pipeline).

USAGE
-----
    python ttt_camera_node.py                 # live window
    python ttt_camera_node.py --no-display     # headless (SSH)
    python ttt_camera_node.py --print-json     # emit board state as JSON per frame
    python ttt_camera_node.py --once           # grab a single frame then exit
    python ttt_camera_node.py --debug          # print per-contour area/circularity

EXPOSURE CONTROL
-----------------
    Starts manual at 500. Adjustable live:
        a       -> toggle auto-exposure on/off
        + or =  -> increase manual exposure (only applies when auto is off)
        - or _  -> decrease manual exposure
    Current mode/value is drawn in the top-left of the window.

Left-click in the live window prints the HSV at that point and which
calibrated range(s) it falls in - handy for a quick sanity check without
re-entering calibration mode. Press 'q' to quit.

ROS2 INTEGRATION
-----------------
Publishes DetectedObjects on 'detected_objects/robot_frame' every frame
the platform anchor is found:
    - ids 0-8   : the 9 grid cells, always published, with `state` set to
                  0 (empty) / 1 (human/red) / 2 (robot/black) from the
                  occupancy detector.
    - ids >=100 : unplayed pieces (both black AND red now - see module
                  docstring above), dynamically assigned and held stable
                  frame-to-frame by nearest-position matching WITHIN the
                  same color (a red piece can never be re-matched onto a
                  black piece's tracked id or vice versa). `state` on
                  these entries reuses the same 1=red / 2=black encoding
                  as the grid cells, instead of always being 0.
Subscribes to 'tag_picked' (std_msgs/Int32): as soon as pick_place_server
grasps a tag, that id is dropped from tracking so it stops being
published (and, since ids are never reused, can't be re-detected as a
"new" unplayed piece).
"""

import argparse
import json
import math
import time

import cv2
import numpy as np

try:
    import pyrealsense2 as rs
except ImportError:
    print("pyrealsense2 not found. Install with: pip install pyrealsense2")
    raise

import rclpy
from rclpy.node import Node
from std_msgs.msg import Int32
from panda_cartesian_control_msgs.msg import DetectedObject, DetectedObjects

# --------------------------------------------------------------------------
# Workspace Region of Interest (ROI)
# --------------------------------------------------------------------------
# ROI_X_MIN = 453
# ROI_X_MAX = 987
# ROI_Y_MIN = 218
# ROI_Y_MAX = 453
# --------------------------------------------------------------------------
# Workspace Region of Interest (ROI)
# --------------------------------------------------------------------------
ROI_X_MIN = 195
ROI_X_MAX = 926
ROI_Y_MIN = 258
ROI_Y_MAX = 589

# Physical Board Geometry
PLATFORM_WIDTH_M = 0.221
PLATFORM_HEIGHT_M = 0.221
GRID_OFFSET_X_M = 0.0315
GRID_OFFSET_Y_M = 0.0315
CELL_SPACING_X_M = 0.080
CELL_SPACING_Y_M = 0.080
CYLINDER_DIAMETER_M = 0.04

PICK_Z_HEIGHT = 0.1275
PLACE_Z_HEIGHT = 0.165
GRASP_WIDTH = 0.039

# BASE_T_CAMERA = np.array([
#     [-0.0000101775, -0.964732004, -0.055322304, 0.558715725],
#     [-0.965277885,  -0.002554345,  0.044708214, 0.042059743],
#     [-0.046342000,   0.057190000, -0.997287000, 1.728049000],
#     [ 0.0,           0.0,          0.0,           1.0],
# ])
BASE_T_CAMERA = np.array([
    [-0.04816133427995496,  0.9987410709573736,  0.014027083206865631, 0.42359164007287303],
    [ 0.9987799195633955,   0.04800023400894861, 0.011603870562167246, 0.07113810872024497],
    [ 0.010915958836117054, 0.014568826926148637, -0.9998342818310864, 1.1909681398209173],
    [ 0.0,                  0.0,                 0.0,                 1.0],
])

# Calibrated Color Ranges - fixed, no live editing in this script.
#
# 'black_variant_a' / 'black_variant_b': two calibrated HSV windows for
# black pieces under different backgrounds/lighting (on the yellow
# platform vs. off it). Both are used together for ANY black detection -
# which window fires no longer determines on_grid vs general; see
# classify_by_grid() for that.
#
# 'red': a single calibrated HSV window. Red's appearance does not
# change with background, so there is only one range, used for both
# on_grid and general red detection.
COLOR_RANGES = {
    'yellow':          {'lower': np.array([10, 120, 100]), 'upper': np.array([32, 255, 255])},
    'black_variant_a': {'lower': np.array([7.0, 5.850000000000001, 58.849999999999994]),
                         'upper': np.array([42.15, 200.15, 143.15])},
    'black_variant_b': {'lower': np.array([0.0, 0.0, 59.0]),
                         'upper': np.array([179.0, 67.39999999999999, 108.19999999999999])},
    'red':             {'lower': np.array([135, 80, 90]), 'upper': np.array([180, 255, 255])},
}

# All calibrated ranges that count as "black" / "red" for detection.
# Masks from every range in a group are OR'd together before contour
# extraction (see detect_color_centroids).
BLACK_RANGE_KEYS = ['black_variant_a', 'black_variant_b']
RED_RANGE_KEYS = ['red']

# Occupancy / piece-color state codes, shared between grid cells and
# unplayed pieces: 0 = empty (grid cells only), 1 = red, 2 = black.
STATE_EMPTY = 0
STATE_RED = 2
STATE_BLACK = 1

# Area acceptance window, as independent multipliers of the geometrically-
# expected piece area (pi*r^2 from CYLINDER_DIAMETER_M and px_per_meter).
# Change AREA_MIN_RATIO and AREA_MAX_RATIO separately - lowering one does
# not move the other. See detect_color_centroids() for how they're used.
AREA_MIN_RATIO = 0.2
AREA_MAX_RATIO = 1.5

# Exposure is manual, starts at this value, and can be tuned live
# (RealSense D400-series color sensor).
EXPOSURE_MIN = 1
EXPOSURE_MAX = 10000
EXPOSURE_STEP = 50
DEFAULT_EXPOSURE = 500

# Max distance (m, in robot base frame) between an unplayed-piece
# detection this frame and a previously tracked tag's last known
# position before we treat it as the SAME physical piece. Keeps a
# stationary piece's tag id stable across frames instead of getting a
# new id every frame. Matching only ever happens within the same color
# (see match_or_assign_tag).
TAG_MATCH_THRESHOLD_M = 0.08

# First dynamic tag id handed out to an unplayed piece. Ids increment
# monotonically and are never reused (including after a pick), per
# ttt_game_node / pick_place_server's expectation of a stable id per
# physical piece for the lifetime it's tracked. Black and red unplayed
# pieces share this same id sequence - they're told apart downstream by
# the `state` field (STATE_RED / STATE_BLACK), not by id range.
FIRST_DYNAMIC_TAG_ID = 100


class TicTacToeVision:
    def __init__(self, node: Node):
        self.node = node
        self.current_hsv = None
        self.color_sensor = None
        self.auto_exposure = False
        self.exposure = DEFAULT_EXPOSURE

        # tag_id -> {"pos": (x, y, z), "color": STATE_RED/STATE_BLACK}
        # last known robot-frame position + color, for unplayed piece id
        # stability across frames.
        self.tracked_pieces = {}
        self.next_tag_id = FIRST_DYNAMIC_TAG_ID

        self.setup_realsense()

        self.publisher = self.node.create_publisher(
            DetectedObjects, 'detected_objects/robot_frame', 10)
        self.tag_picked_sub = self.node.create_subscription(
            Int32, 'tag_picked', self.tag_picked_callback, 10)

    # ------------------------------------------------------------------
    # ROS callbacks
    # ------------------------------------------------------------------
    def tag_picked_callback(self, msg: Int32):
        tag_id = msg.data
        if tag_id in self.tracked_pieces:
            del self.tracked_pieces[tag_id]
            self.node.get_logger().info(f"Tag {tag_id} picked - dropped from vision tracking.")

    # ------------------------------------------------------------------
    # RealSense setup / exposure control
    # ------------------------------------------------------------------
    def setup_realsense(self):
        self.pipeline = rs.pipeline()
        config = rs.config()
        config.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 30)
        config.enable_stream(rs.stream.depth, 1280, 720, rs.format.z16, 30)
        profile = self.pipeline.start(config)

        intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        self.camera_matrix = np.array(
            [[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1]],
            dtype=np.float64)

        # Locate the color sensor so we can drive its exposure.
        device = profile.get_device()
        for sensor in device.query_sensors():
            name = sensor.get_info(rs.camera_info.name)
            if 'RGB' in name or name.lower().startswith('rgb'):
                self.color_sensor = sensor
                break

        if self.color_sensor is not None:
            self.apply_exposure_settings()
        else:
            print("[WARN] Could not locate color sensor; exposure left at camera default.")

    def apply_exposure_settings(self):
        if self.color_sensor is None:
            return
        try:
            self.color_sensor.set_option(rs.option.enable_auto_exposure, 1.0 if self.auto_exposure else 0.0)
            if not self.auto_exposure:
                self.color_sensor.set_option(rs.option.exposure, float(self.exposure))
        except Exception as e:
            print(f"[WARN] Failed to set exposure options: {e}")

    def toggle_auto_exposure(self):
        self.auto_exposure = not self.auto_exposure
        self.apply_exposure_settings()
        print(f"[EXPOSURE] auto_exposure={self.auto_exposure}")

    def adjust_exposure(self, delta):
        if self.auto_exposure:
            print("[EXPOSURE] Turn off auto-exposure ('a') before adjusting manually.")
            return
        self.exposure = int(np.clip(self.exposure + delta, EXPOSURE_MIN, EXPOSURE_MAX))
        self.apply_exposure_settings()
        print(f"[EXPOSURE] manual exposure={self.exposure}")

    # ------------------------------------------------------------------
    # Geometry helpers
    # ------------------------------------------------------------------
    def transform_to_base(self, cam_xyz, target_z):
        cam_point = np.array([*cam_xyz, 1.0])
        base_point = BASE_T_CAMERA @ cam_point
        return base_point[0], base_point[1], target_z

    # ------------------------------------------------------------------
    # Diagnostic click (no calibration - just prints HSV / matches)
    # ------------------------------------------------------------------
    def mouse_callback(self, event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN or self.current_hsv is None:
            return

        y1, y2 = max(0, y - 2), min(self.current_hsv.shape[0], y + 3)
        x1, x2 = max(0, x - 2), min(self.current_hsv.shape[1], x + 3)
        patch = self.current_hsv[y1:y2, x1:x2]
        h_avg, s_avg, v_avg = patch.mean(axis=(0, 1)).astype(int)

        print(f"\n[CLICK] Coordinates: ({x}, {y})")
        print(f"        HSV Values -> H: {h_avg}, S: {s_avg}, V: {v_avg}")
        for name, rng in COLOR_RANGES.items():
            lo, hi = rng['lower'], rng['upper']
            hit = all(lo[i] <= (h_avg, s_avg, v_avg)[i] <= hi[i] for i in range(3))
            if hit:
                print(f"        *** Matches '{name}' range! ***")

    # ------------------------------------------------------------------
    # Detection pipeline
    # ------------------------------------------------------------------
    def detect_platform_anchor(self, hsv):
        lower = np.asarray(COLOR_RANGES['yellow']['lower'], dtype=np.float64)
        upper = np.asarray(COLOR_RANGES['yellow']['upper'], dtype=np.float64)
        mask = cv2.inRange(hsv, lower, upper)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        largest_c = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest_c) < 3000:
            return None
        return cv2.minAreaRect(largest_c)

    def compute_grid_cells(self, rect, depth_frame, display_frame):
        box = cv2.boxPoints(rect).astype(np.int32)
        if display_frame is not None:
            cv2.drawContours(display_frame, [box], 0, (255, 0, 0), 2)

        s = box.sum(axis=1)
        diff = np.diff(box, axis=1)
        tl = box[np.argmin(s)]
        br = box[np.argmax(s)]
        tr = box[np.argmin(diff)]
        bl = box[np.argmax(diff)]

        cell_poses_cam = []
        cell_poses_robot = []

        for r in range(3):
            for c in range(3):
                u_frac = (GRID_OFFSET_X_M + c * CELL_SPACING_X_M) / PLATFORM_WIDTH_M
                v_frac = (GRID_OFFSET_Y_M + r * CELL_SPACING_Y_M) / PLATFORM_HEIGHT_M

                top_pt = (1 - u_frac) * tl + u_frac * tr
                bot_pt = (1 - u_frac) * bl + u_frac * br
                pixel_pt = (1 - v_frac) * top_pt + v_frac * bot_pt

                px, py = int(pixel_pt[0]), int(pixel_pt[1])
                # Per-cell marker drawing intentionally omitted; the
                # platform bounding box above is the only grid overlay.

                z_dist = depth_frame.get_distance(px, py)
                if z_dist <= 0:
                    z_dist = 1.0

                x_cam = (px - self.camera_matrix[0, 2]) * z_dist / self.camera_matrix[0, 0]
                y_cam = (py - self.camera_matrix[1, 2]) * z_dist / self.camera_matrix[1, 1]

                rx, ry, rz = self.transform_to_base([x_cam, y_cam, z_dist], PLACE_Z_HEIGHT)

                cell_poses_cam.append((px, py))
                cell_poses_robot.append((rx, ry, rz))

        return cell_poses_cam, cell_poses_robot

    def detect_color_centroids(self, hsv, range_keys, px_per_meter, debug=False, label=None):
        """range_keys is a single COLOR_RANGES key or a list of keys.
        Masks from every range in range_keys are OR'd together BEFORE
        contour extraction, so e.g. black_variant_a and black_variant_b
        are treated as one physical-color detector rather than two
        separate purposes. This function only answers "where are pixels
        of this color" - it does NOT decide on_grid vs. general. That
        classification is geometric and happens afterward in
        classify_by_grid()."""
        if isinstance(range_keys, str):
            range_keys = [range_keys]

        mask = None
        for key in range_keys:
            lower = np.asarray(COLOR_RANGES[key]['lower'], dtype=np.float64)
            upper = np.asarray(COLOR_RANGES[key]['upper'], dtype=np.float64)
            cat_mask = cv2.inRange(hsv, lower, upper)
            mask = cat_mask if mask is None else cv2.bitwise_or(mask, cat_mask)

        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        expected_radius_px = (CYLINDER_DIAMETER_M / 2.0) * px_per_meter
        expected_area_px = math.pi * expected_radius_px ** 2
        MIN_CIRCULARITY = 0.4

        if debug:
            tag = label or "+".join(range_keys)
            print(f"[{tag}] mask_pixels={cv2.countNonZero(mask)} "
                  f"contours={len(contours)} expected_area={expected_area_px:.0f}")

        centroids = []
        for c in contours:
            hull = cv2.convexHull(c)
            area = cv2.contourArea(hull)
            perimeter = cv2.arcLength(hull, True)
            if perimeter == 0:
                continue
            circularity = 4 * math.pi * area / (perimeter * perimeter)

            if debug and area > 20:
                tag = label or "+".join(range_keys)
                print(f"    [{tag}] contour area={area:.0f} "
                      f"(range {expected_area_px*AREA_MIN_RATIO:.0f}-"
                      f"{expected_area_px*AREA_MAX_RATIO:.0f}) "
                      f"circularity={circularity:.2f}")

            if area < expected_area_px * AREA_MIN_RATIO or area > expected_area_px * AREA_MAX_RATIO:
                continue
            if circularity < MIN_CIRCULARITY:
                continue

            M = cv2.moments(hull)
            if M['m00'] != 0:
                cx = int(M['m10'] / M['m00'])
                cy = int(M['m01'] / M['m00'])
                centroids.append((cx, cy))
        return centroids

    def classify_by_grid(self, centroids, platform_box):
        """The ONLY place on_grid vs. general is decided. Purely
        geometric: a centroid counts as on_grid if it falls inside the
        yellow platform's rotated bounding box, regardless of which
        color range originally detected it. Returns (on_grid, general)."""
        on_grid, general = [], []
        for cx, cy in centroids:
            inside = cv2.pointPolygonTest(
                platform_box.astype(np.float32), (float(cx), float(cy)), False) >= 0
            (on_grid if inside else general).append((cx, cy))
        return on_grid, general

    def map_board_occupancy(self, cell_pixels, red_pts, black_pts):
        """Returns a 9-element list, one per grid cell: 0 empty,
        1 = human (red) occupies the cell, 2 = robot (black) occupies it.

        Assigns each detected piece to its NEAREST cell only (not every
        cell within threshold), and resolves cell conflicts between
        differently-colored candidates by nearest distance. This is what
        actually enforces "one piece -> at most one cell"; previously
        every cell within RADIUS_THRESHOLD_PX of any piece was marked
        occupied independently, so a single piece near the middle of the
        grid could satisfy the distance check for several cells at once."""
        board = [STATE_EMPTY] * 9
        RADIUS_THRESHOLD_PX = 35

        # (distance, cell_idx, color_code) - one candidate per piece,
        # using only that piece's nearest cell.
        candidates = []
        for px, py in red_pts:
            dists = [np.hypot(cx - px, cy - py) for cx, cy in cell_pixels]
            idx = int(np.argmin(dists))
            if dists[idx] < RADIUS_THRESHOLD_PX:
                candidates.append((dists[idx], idx, STATE_RED))
        for px, py in black_pts:
            dists = [np.hypot(cx - px, cy - py) for cx, cy in cell_pixels]
            idx = int(np.argmin(dists))
            if dists[idx] < RADIUS_THRESHOLD_PX:
                candidates.append((dists[idx], idx, STATE_BLACK))

        # Closest piece claims its cell first; if two different pieces
        # both nominate the same cell, the closer one wins and the
        # conflict is reported instead of silently overwritten.
        candidates.sort(key=lambda t: t[0])
        claimed = set()
        symbol = {STATE_RED: 'R', STATE_BLACK: 'B'}
        for dist, idx, code in candidates:
            if idx in claimed:
                print(f"[WARN] cell {idx} already claimed; ignoring extra "
                      f"{symbol[code]} candidate at distance {dist:.1f}px")
                continue
            board[idx] = code
            claimed.add(idx)

        return board

    def match_or_assign_tag(self, xyz, color_code):
        """Match a robot-frame unplayed-piece detection to an existing
        tracked tag id (nearest, WITHIN THE SAME COLOR, within
        TAG_MATCH_THRESHOLD_M), or hand out a new monotonically-
        increasing id if none matches. Restricting matches to the same
        color prevents a red piece from ever stealing/merging into a
        black piece's tracked id (or vice versa) just because it's
        physically nearby."""
        best_id = None
        best_dist = TAG_MATCH_THRESHOLD_M
        for tag_id, info in self.tracked_pieces.items():
            if info["color"] != color_code:
                continue
            dist = math.dist(xyz, info["pos"])
            if dist < best_dist:
                best_dist = dist
                best_id = tag_id

        if best_id is not None:
            self.tracked_pieces[best_id]["pos"] = xyz
            return best_id

        tag_id = self.next_tag_id
        self.next_tag_id += 1
        self.tracked_pieces[tag_id] = {"pos": xyz, "color": color_code}
        return tag_id

    def extract_unplayed_pieces(self, red_general, black_general, cell_pixels, depth_frame):
        """Returns a list of (tag_id, x, y, z, color_code) in robot frame
        for loose pieces off the board - both red and black (previously
        only black was ever passed in here; red_general was computed
        nowhere). Both colors are processed together so the "seen this
        frame" bookkeeping used to prune stale tracked ids covers both -
        pruning per-color-call would have wrongly deleted the other
        color's still-visible tags every frame."""
        unplayed_robot = []
        RADIUS_THRESHOLD_PX = 40
        seen_this_frame = set()

        for points, color_code in [(red_general, STATE_RED), (black_general, STATE_BLACK)]:
            for px, py in points:
                on_board = False
                for cx, cy in cell_pixels:
                    if np.hypot(cx - px, cy - py) < RADIUS_THRESHOLD_PX:
                        on_board = True
                        break

                if not on_board:
                    z_dist = depth_frame.get_distance(px, py)
                    if z_dist <= 0:
                        z_dist = 1.0
                    x_cam = (px - self.camera_matrix[0, 2]) * z_dist / self.camera_matrix[0, 0]
                    y_cam = (py - self.camera_matrix[1, 2]) * z_dist / self.camera_matrix[1, 1]

                    rx, ry, rz = self.transform_to_base([x_cam, y_cam, z_dist], PICK_Z_HEIGHT)
                    xyz = (rx, ry, rz)
                    tag_id = self.match_or_assign_tag(xyz, color_code)
                    seen_this_frame.add(tag_id)
                    unplayed_robot.append((tag_id, rx, ry, rz, color_code))

        # Drop tracked pieces that weren't seen this frame (picked up,
        # occluded briefly, or moved onto the grid) so stale ids don't
        # accumulate forever; a real re-appearance just gets rematched
        # or gets a fresh id, which is fine since it wasn't picked yet.
        for tag_id in list(self.tracked_pieces.keys()):
            if tag_id not in seen_this_frame:
                del self.tracked_pieces[tag_id]

        return unplayed_robot

    def process_frame(self, frame, depth_frame, display_frame=None, debug=False):
        roi_mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        roi_mask[ROI_Y_MIN:ROI_Y_MAX, ROI_X_MIN:ROI_X_MAX] = 255
        masked_frame = cv2.bitwise_and(frame, frame, mask=roi_mask)

        blurred_frame = cv2.GaussianBlur(masked_frame, (5, 5), 0)

        hsv = cv2.cvtColor(blurred_frame, cv2.COLOR_BGR2HSV)
        self.current_hsv = hsv

        if display_frame is not None:
            cv2.rectangle(display_frame, (ROI_X_MIN, ROI_Y_MIN), (ROI_X_MAX, ROI_Y_MAX), (0, 255, 0), 2)

        result = {
            "timestamp": time.time(),
            "platform_found": False,
            "board_state": [STATE_EMPTY] * 9,
            "grid_poses_cam": [],
            "grid_poses_robot": [],
            "unplayed_pieces_robot": [],
            "red_on_grid_pixels": [],
            "black_on_grid_pixels": [],
            "red_general_pixels": [],
            "black_general_pixels": [],
        }

        platform_rect = self.detect_platform_anchor(hsv)
        if platform_rect is None:
            return result

        result["platform_found"] = True
        (_, _), (rect_w_px, rect_h_px), _ = platform_rect
        px_per_meter = ((rect_w_px / PLATFORM_WIDTH_M) + (rect_h_px / PLATFORM_HEIGHT_M)) / 2.0

        cell_poses_cam, cell_poses_robot = self.compute_grid_cells(platform_rect, depth_frame, display_frame)

        # Rotated-rect corners of the yellow platform. This is the single
        # source of truth for on_grid vs. general classification - see
        # classify_by_grid().
        platform_box = cv2.boxPoints(platform_rect)

        # Detect ALL black pixels (both calibrated background variants
        # OR'd together) and ALL red pixels (single range) in one pass
        # each, with no notion yet of on_grid vs. general.
        black_all = self.detect_color_centroids(
            hsv, BLACK_RANGE_KEYS, px_per_meter, debug=debug, label='black')
        red_all = self.detect_color_centroids(
            hsv, RED_RANGE_KEYS, px_per_meter, debug=debug, label='red')

        # THEN classify purely by geometry - identical logic for both
        # colors, independent of which HSV range produced each centroid.
        black_on_grid, black_general = self.classify_by_grid(black_all, platform_box)
        red_on_grid, red_general = self.classify_by_grid(red_all, platform_box)

        if display_frame is not None:
            for rx, ry in red_on_grid:
                cv2.circle(display_frame, (rx, ry), 15, (0, 0, 255), 2)
                cv2.putText(display_frame, 'RED', (rx - 15, ry - 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
            for bx, by in black_on_grid:
                cv2.circle(display_frame, (bx, by), 15, (255, 255, 255), 3)
                cv2.circle(display_frame, (bx, by), 15, (0, 0, 0), 2)
                cv2.putText(display_frame, 'BLACK', (bx - 20, by - 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            for bx, by in black_general:
                cv2.circle(display_frame, (bx, by), 12, (200, 200, 0), 2)
                cv2.putText(display_frame, 'BLK-GEN', (bx - 25, by - 18),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 200, 0), 1)
            for rx, ry in red_general:
                cv2.circle(display_frame, (rx, ry), 12, (0, 128, 255), 2)
                cv2.putText(display_frame, 'RED-GEN', (rx - 25, ry - 18),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 128, 255), 1)

        board_matrix = self.map_board_occupancy(cell_poses_cam, red_on_grid, black_on_grid)
        unplayed_robot_pieces = self.extract_unplayed_pieces(
            red_general, black_general, cell_poses_cam, depth_frame)

        result["board_state"] = board_matrix
        result["grid_poses_cam"] = cell_poses_cam
        result["grid_poses_robot"] = [list(p) for p in cell_poses_robot]
        result["unplayed_pieces_robot"] = [list(p) for p in unplayed_robot_pieces]
        result["red_on_grid_pixels"] = red_on_grid
        result["black_on_grid_pixels"] = black_on_grid
        result["red_general_pixels"] = red_general
        result["black_general_pixels"] = black_general
        return result

    # ------------------------------------------------------------------
    # ROS publishing
    # ------------------------------------------------------------------
    def publish_detected_objects(self, result):
        if not result["platform_found"]:
            return

        msg = DetectedObjects()

        for cell_id in range(9):
            x, y, z = result["grid_poses_robot"][cell_id]
            obj = DetectedObject()
            obj.id = cell_id
            obj.x, obj.y, obj.z = float(x), float(y), float(z)
            obj.yaw = 0.0
            obj.state = int(result["board_state"][cell_id])
            msg.objects.append(obj)

        # unplayed_pieces_robot entries are (tag_id, x, y, z, color_code);
        # color_code reuses STATE_RED/STATE_BLACK so downstream consumers
        # can tell red and black unplayed pieces apart via `state`
        # instead of it always being 0.
        for tag_id, x, y, z, color_code in result["unplayed_pieces_robot"]:
            obj = DetectedObject()
            obj.id = int(tag_id)
            obj.x, obj.y, obj.z = float(x), float(y), float(z)
            obj.yaw = 0.0
            obj.state = int(color_code)
            msg.objects.append(obj)

        self.publisher.publish(msg)

    # ------------------------------------------------------------------
    # Overlay / main loop
    # ------------------------------------------------------------------
    def draw_hud(self, display_frame):
        exp_str = "AUTO" if self.auto_exposure else f"MANUAL={self.exposure}"
        line = f"Exposure: {exp_str}  ('a' toggle, +/- adjust, 'q' quit)"
        cv2.putText(display_frame, line, (10, 20), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(display_frame, line, (10, 20), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (0, 255, 0), 1, cv2.LINE_AA)

    def run(self, once=False, no_display=False, print_json=False, debug=False):
        if not no_display:
            cv2.namedWindow('TicTacToe Vision')
            cv2.setMouseCallback('TicTacToe Vision', self.mouse_callback)

        try:
            while rclpy.ok():
                # Process any pending subscription callbacks (tag_picked)
                # without blocking on the (much slower) camera loop.
                rclpy.spin_once(self.node, timeout_sec=0.0)

                frames = self.pipeline.wait_for_frames()
                color_frame = frames.get_color_frame()
                depth_frame = frames.get_depth_frame()
                if not color_frame or not depth_frame:
                    continue

                frame = np.asanyarray(color_frame.get_data())
                display_frame = None if no_display else frame

                result = self.process_frame(frame, depth_frame, display_frame, debug=debug)
                self.publish_detected_objects(result)

                if print_json:
                    print(json.dumps(result))

                if not no_display:
                    self.draw_hud(display_frame)
                    cv2.imshow('TicTacToe Vision', display_frame)
                    key = cv2.waitKey(1) & 0xFF

                    if key == ord('q'):
                        break
                    elif key == ord('a'):
                        self.toggle_auto_exposure()
                    elif key in (ord('+'), ord('=')):
                        self.adjust_exposure(EXPOSURE_STEP)
                    elif key in (ord('-'), ord('_')):
                        self.adjust_exposure(-EXPOSURE_STEP)

                if once:
                    break
        finally:
            self.pipeline.stop()
            if not no_display:
                cv2.destroyAllWindows()


def main():
    rclpy.init()
    node = Node('ttt_camera_node')

    parser = argparse.ArgumentParser()
    parser.add_argument("--once", action="store_true", help="grab one frame then exit")
    parser.add_argument("--no-display", action="store_true", help="no cv2 window (headless/SSH)")
    parser.add_argument("--print-json", action="store_true", help="print JSON board state each frame")
    parser.add_argument("--debug", action="store_true", help="print per-contour area/circularity diagnostics")

    # [KEY FIX]: parse_known_args() ignores "--ros-args" and "-r __node:=ttt_camera_node"
    # instead of crashing the script.
    args, unknown = parser.parse_known_args()

    vision = TicTacToeVision(node)
    try:
        vision.run(once=args.once, no_display=args.no_display,
                   print_json=args.print_json, debug=args.debug)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()