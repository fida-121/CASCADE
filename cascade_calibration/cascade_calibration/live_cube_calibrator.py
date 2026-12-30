#!/usr/bin/env python3
"""Interactive live GUI calibrator for CASCADE cube HSV ranges.

Features:
  - Live camera view from /cascade/camera/color/image_raw
  - Click toolbar tabs or press 1-5 to select Blue / Yellow / Green / Red / Grey
  - Short-click (13x13 patch) or click-and-drag box on any cube to sample HSV
  - Multi-sample pooling across lit/shaded faces or multiple positions
  - Real-time HSV trackbars (supports Red hue wrap-around where h_lo > h_hi)
  - Overlay mask (M), split raw/mask view (V), all-5-colors check (A), pause (Space)
  - Preserves workspace, plane, T_cam_ws, cube_mm, intrinsics, and samples from base JSON
"""
import argparse
from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path
import shutil
import time

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image

try:
    from cascade_perception.cube_detector_core import (
        COLOR_NAMES,
        DEFAULTS,
        HSVRange,
        estimate_range,
    )
except ImportError:
    COLOR_NAMES = ['Blue', 'Yellow', 'Green', 'Red', 'Grey']
    from dataclasses import dataclass

    @dataclass
    class HSVRange:
        h_lo: int = 0
        h_hi: int = 179
        s_lo: int = 0
        s_hi: int = 255
        v_lo: int = 0
        v_hi: int = 255
        calibrated: bool = False

        def mask(self, hsv):
            if self.h_lo <= self.h_hi:
                return cv2.inRange(
                    hsv, (self.h_lo, self.s_lo, self.v_lo), (self.h_hi, self.s_hi, self.v_hi)
                )
            a = cv2.inRange(hsv, (self.h_lo, self.s_lo, self.v_lo), (179, self.s_hi, self.v_hi))
            b = cv2.inRange(hsv, (0, self.s_lo, self.v_lo), (self.h_hi, self.s_hi, self.v_hi))
            return cv2.bitwise_or(a, b)

    DEFAULTS = {
        'Blue': HSVRange(100, 130, 90, 255, 40, 255),
        'Yellow': HSVRange(20, 35, 90, 255, 90, 255),
        'Green': HSVRange(40, 85, 70, 255, 40, 255),
        'Red': HSVRange(170, 8, 110, 255, 50, 255),
        'Grey': HSVRange(0, 179, 0, 55, 70, 170),
    }

    def estimate_range(patch_hsv: np.ndarray, grey: bool = False) -> HSVRange:
        H, S, V = (patch_hsv[:, i].astype(np.float64) for i in range(3))
        s5, s95 = np.percentile(S, [5, 95])
        v5, v95 = np.percentile(V, [5, 95])
        if grey:
            return HSVRange(
                0, 179, 0, int(min(100, s95 + 18)),
                int(max(0, v5 - 25)), int(min(255, v95 + 25)), True
            )
        ang = H * 2.0 * np.pi / 180.0
        mean_h = (np.degrees(np.arctan2(np.sin(ang).mean(), np.cos(ang).mean())) / 2.0) % 180.0
        shift = 90.0 - mean_h
        h_s = (H + shift) % 180.0
        h5, h95 = np.percentile(h_s, [5, 95])
        pad_h = max(4.0, (h95 - h5) * 0.5)
        lo = max(0.0, h5 - pad_h)
        hi = min(179.9, h95 + pad_h)
        h_lo, h_hi = int(round((lo - shift) % 180.0)), int(round((hi - shift) % 180.0))
        return HSVRange(
            h_lo, h_hi, int(max(30, s5 - 30)), 255, int(max(25, v5 - 35)), 255, True
        )


DRAW_BGR = {
    'Blue': (220, 140, 20),
    'Yellow': (0, 210, 255),
    'Green': (60, 200, 60),
    'Red': (40, 40, 240),
    'Grey': (180, 180, 180),
}

TOOLBAR_H = 44
STATUS_H = 30
WIN_MAIN = 'CASCADE Live Cube Calibrator'
WIN_CTRL = 'HSV Fine-Tune'


def decode_bgr(msg: Image) -> np.ndarray:
    """Decode ROS bgr8/rgb8 Image message without cv_bridge."""
    arr = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)[:, :msg.width * 3]
    img = arr.reshape(msg.height, msg.width, 3)
    if msg.encoding == 'bgr8':
        return img.copy()
    if msg.encoding == 'rgb8':
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    raise ValueError(f'Unsupported image encoding: {msg.encoding}')


def compute_hsv_range(rng_dict: dict) -> HSVRange:
    return HSVRange(
        h_lo=int(rng_dict['h_lo']),
        h_hi=int(rng_dict['h_hi']),
        s_lo=int(rng_dict['s_lo']),
        s_hi=int(rng_dict['s_hi']),
        v_lo=int(rng_dict['v_lo']),
        v_hi=int(rng_dict['v_hi']),
        calibrated=bool(rng_dict.get('calibrated', True)),
    )


def hsv_mask(hsv_img: np.ndarray, rng: HSVRange) -> np.ndarray:
    return rng.mask(hsv_img)


class CalibrationState:
    """Holds per-color HSV ranges, sample pools, workspace overlay, and JSON metadata."""

    def __init__(self, base_json: Path | None):
        self.base_json = base_json
        self.base_data = {}
        self.colors = {name: HSVRange(**asdict(DEFAULTS[name])) for name in COLOR_NAMES}
        self.orig_colors = {}
        self.samples = {name: [] for name in COLOR_NAMES}
        self.modified = set()
        self.workspace_pts = None

        if base_json is not None and base_json.exists():
            with open(base_json, 'r', encoding='utf-8') as f:
                self.base_data = json.load(f)
            raw_colors = self.base_data.get('colors', {})
            for name in COLOR_NAMES:
                if name in raw_colors:
                    self.colors[name] = compute_hsv_range(raw_colors[name])
            ws = self.base_data.get('workspace')
            if ws and len(ws) >= 3:
                self.workspace_pts = np.array(ws, dtype=np.int32).reshape(-1, 1, 2)

        self.orig_colors = {name: HSVRange(**asdict(self.colors[name])) for name in COLOR_NAMES}

    def add_patch(self, color_name: str, patch_hsv: np.ndarray) -> HSVRange:
        flat = patch_hsv.reshape(-1, 3).astype(np.uint8)
        if flat.shape[0] < 1:
            return self.colors[color_name]
        self.samples[color_name].append(flat)
        all_px = np.vstack(self.samples[color_name])
        new_rng = estimate_range(all_px, grey=(color_name == 'Grey'))
        self.colors[color_name] = new_rng
        self.modified.add(color_name)
        return new_rng

    def undo_last(self, color_name: str) -> HSVRange:
        if self.samples[color_name]:
            self.samples[color_name].pop()
        if self.samples[color_name]:
            all_px = np.vstack(self.samples[color_name])
            self.colors[color_name] = estimate_range(all_px, grey=(color_name == 'Grey'))
            self.modified.add(color_name)
        else:
            self.colors[color_name] = HSVRange(**asdict(self.orig_colors[color_name]))
            self.modified.discard(color_name)
        return self.colors[color_name]

    def clear_color(self, color_name: str) -> HSVRange:
        self.samples[color_name] = []
        self.colors[color_name] = HSVRange(**asdict(self.orig_colors[color_name]))
        self.modified.discard(color_name)
        return self.colors[color_name]

    def set_manual_range(self, color_name: str, h_lo: int, h_hi: int,
                         s_lo: int, s_hi: int, v_lo: int, v_hi: int):
        self.colors[color_name] = HSVRange(
            h_lo=int(np.clip(h_lo, 0, 179)),
            h_hi=int(np.clip(h_hi, 0, 179)),
            s_lo=int(np.clip(s_lo, 0, 255)),
            s_hi=int(np.clip(s_hi, 0, 255)),
            v_lo=int(np.clip(v_lo, 0, 255)),
            v_hi=int(np.clip(v_hi, 0, 255)),
            calibrated=True,
        )
        self.modified.add(color_name)

    def build_output_dict(self, camera_info: CameraInfo | None,
                          update_intrinsics: bool, note_suffix: str = '') -> dict:
        if self.base_data:
            data = json.loads(json.dumps(self.base_data))
        else:
            data = {
                'cube_mm': 50.0,
                'workspace': None,
                'colors': {},
                'plane': None,
                'T_cam_ws': None,
                'T_robot_cam': None,
                'intrinsics': None,
                'samples': {name: [] for name in COLOR_NAMES},
                'exposure': None,
                'white_balance_locked': False,
                'notes': '',
            }
        data.setdefault('colors', {})
        for name in COLOR_NAMES:
            data['colors'][name] = asdict(self.colors[name])

        if update_intrinsics and camera_info is not None:
            data['intrinsics'] = {
                'width': int(camera_info.width),
                'height': int(camera_info.height),
                'fx': float(camera_info.k[0]),
                'fy': float(camera_info.k[4]),
                'ppx': float(camera_info.k[2]),
                'ppy': float(camera_info.k[5]),
            }

        stamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        tag = f'Live lighting recalib {stamp}'
        if self.modified:
            tag += f' (updated: {", ".join(sorted(self.modified))})'
        if note_suffix:
            tag += f' {note_suffix}'
        existing = str(data.get('notes') or '').strip()
        data['notes'] = f'{existing} | {tag}' if existing else tag
        return data

    def save(self, out_path: Path, in_place: bool, camera_info: CameraInfo | None,
             update_intrinsics: bool) -> Path:
        target = out_path.expanduser().resolve()
        if target.exists():
            if in_place:
                bak = target.with_name(
                    f'{target.name}.bak_{datetime.now().strftime("%Y%m%d_%H%M%S")}'
                )
                shutil.copy2(target, bak)
                print(f'Backed up existing file to {bak}')
            else:
                ts = datetime.now().strftime('%Y%m%d_%H%M%S')
                target = target.with_name(f'{target.stem}_{ts}{target.suffix}')

        payload = self.build_output_dict(camera_info, update_intrinsics)
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, 'w', encoding='utf-8') as f:
            json.dump(payload, f, indent=2)
        return target


class LiveCubeCalibratorNode(Node):
    def __init__(self, args):
        super().__init__('live_cube_calibrator')
        self.args = args
        self.latest_bgr = None
        self.latest_info = None
        self.frame_count = 0

        self.create_subscription(
            CameraInfo, args.camera_info_topic, self._on_info, qos_profile_sensor_data
        )
        self.create_subscription(
            Image, args.image_topic, self._on_image, qos_profile_sensor_data
        )

    def _on_info(self, msg: CameraInfo):
        self.latest_info = msg

    def _on_image(self, msg: Image):
        try:
            self.latest_bgr = decode_bgr(msg)
            self.frame_count += 1
        except ValueError as exc:
            self.get_logger().warn(str(exc))


class CalibratorGUI:
    def __init__(self, node: LiveCubeCalibratorNode, state: CalibrationState, args):
        self.node = node
        self.state = state
        self.args = args

        self.active_idx = 0
        self.view_mode = 'overlay'  # 'overlay', 'raw', 'split', 'all'
        self.paused = False
        self.frozen_bgr = None
        self.disp_scale = 1.0
        self.img_w = 1280
        self.img_h = 720
        self.buttons = []

        self.dragging = False
        self.drag_start = None
        self.drag_end = None
        self.cursor_xy = None
        self.status_msg = 'Click/drag on a cube to sample. Keys: 1-5 color, M/V/A view, Space pause, S save, Q quit.'
        self.status_until = time.monotonic() + 8.0
        self._syncing_bars = True  # Guard against trackbar callbacks firing during setup
        self.should_quit = False

        cv2.namedWindow(WIN_MAIN, cv2.WINDOW_AUTOSIZE)
        cv2.namedWindow(WIN_CTRL, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WIN_CTRL, 420, 260)

        for bar, max_val in [
            ('H lo', 179), ('H hi', 179),
            ('S lo', 255), ('S hi', 255),
            ('V lo', 255), ('V hi', 255),
        ]:
            cv2.createTrackbar(bar, WIN_CTRL, 0, max_val, self._on_trackbar)

        cv2.setMouseCallback(WIN_MAIN, self._on_mouse)
        self._sync_trackbars()

    @property
    def active_color(self) -> str:
        return COLOR_NAMES[self.active_idx]

    def _set_status(self, msg: str, duration: float = 4.0):
        self.status_msg = msg
        self.status_until = time.monotonic() + duration
        print(msg)

    def _sync_trackbars(self):
        rng = self.state.colors[self.active_color]
        self._syncing_bars = True
        cv2.setTrackbarPos('H lo', WIN_CTRL, int(rng.h_lo))
        cv2.setTrackbarPos('H hi', WIN_CTRL, int(rng.h_hi))
        cv2.setTrackbarPos('S lo', WIN_CTRL, int(rng.s_lo))
        cv2.setTrackbarPos('S hi', WIN_CTRL, int(rng.s_hi))
        cv2.setTrackbarPos('V lo', WIN_CTRL, int(rng.v_lo))
        cv2.setTrackbarPos('V hi', WIN_CTRL, int(rng.v_hi))
        self._syncing_bars = False

    def _on_trackbar(self, _val):
        if self._syncing_bars:
            return
        h_lo = cv2.getTrackbarPos('H lo', WIN_CTRL)
        h_hi = cv2.getTrackbarPos('H hi', WIN_CTRL)
        s_lo = cv2.getTrackbarPos('S lo', WIN_CTRL)
        s_hi = cv2.getTrackbarPos('S hi', WIN_CTRL)
        v_lo = cv2.getTrackbarPos('V lo', WIN_CTRL)
        v_hi = cv2.getTrackbarPos('V hi', WIN_CTRL)
        self.state.set_manual_range(self.active_color, h_lo, h_hi, s_lo, s_hi, v_lo, v_hi)

    def _select_color(self, idx: int):
        self.active_idx = idx % len(COLOR_NAMES)
        self._sync_trackbars()
        c = self.active_color
        r = self.state.colors[c]
        self._set_status(
            f'Selected {c}: H[{r.h_lo},{r.h_hi}] S[{r.s_lo},{r.s_hi}] V[{r.v_lo},{r.v_hi}] '
            f'({len(self.state.samples[c])} patch(es))',
            3.0,
        )

    def _current_bgr(self) -> np.ndarray | None:
        if self.paused and self.frozen_bgr is not None:
            return self.frozen_bgr
        return self.node.latest_bgr

    def _disp_to_img(self, dx: int, dy: int):
        iy = int(round((dy - TOOLBAR_H) / self.disp_scale))
        ix = int(round(dx / self.disp_scale))
        if self.view_mode == 'split' and ix >= self.img_w:
            ix -= self.img_w
        ix = max(0, min(self.img_w - 1, ix))
        iy = max(0, min(self.img_h - 1, iy))
        return ix, iy

    def _handle_button(self, action: str):
        if action.startswith('color:'):
            self._select_color(int(action.split(':')[1]))
        elif action == 'mode':
            order = ['overlay', 'split', 'all', 'raw']
            self.view_mode = order[(order.index(self.view_mode) + 1) % len(order)]
            self._set_status(f'View mode: {self.view_mode}', 2.5)
        elif action == 'pause':
            self._toggle_pause()
        elif action == 'undo':
            r = self.state.undo_last(self.active_color)
            self._sync_trackbars()
            self._set_status(
                f'Undo {self.active_color} -> H[{r.h_lo},{r.h_hi}] S[{r.s_lo},{r.s_hi}] V[{r.v_lo},{r.v_hi}]'
            )
        elif action == 'clear':
            self.state.clear_color(self.active_color)
            self._sync_trackbars()
            self._set_status(f'Reset {self.active_color} to base JSON values.')
        elif action == 'save':
            self._save()

    def _toggle_pause(self):
        if not self.paused:
            if self.node.latest_bgr is not None:
                self.frozen_bgr = self.node.latest_bgr.copy()
                self.paused = True
                self._set_status('Frame PAUSED (drag/click freely; press Space to resume live feed).', 3.0)
        else:
            self.paused = False
            self.frozen_bgr = None
            self._set_status('Resumed live camera feed.', 2.0)

    def _save(self):
        saved = self.state.save(
            Path(self.args.output),
            in_place=self.args.in_place,
            camera_info=self.node.latest_info,
            update_intrinsics=self.args.update_intrinsics,
        )
        self._set_status(f'Saved calibration to {saved}', 6.0)

    def _sample_region(self, p1, p2):
        bgr = self._current_bgr()
        if bgr is None:
            return
        x1, y1 = min(p1[0], p2[0]), min(p1[1], p2[1])
        x2, y2 = max(p1[0], p2[0]), max(p1[1], p2[1])
        if (x2 - x1) < 4 and (y2 - y1) < 4:
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            rad = self.args.click_radius
            x1, x2 = max(0, cx - rad), min(bgr.shape[1], cx + rad + 1)
            y1, y2 = max(0, cy - rad), min(bgr.shape[0], cy + rad + 1)
        else:
            x1, x2 = max(0, x1), min(bgr.shape[1], x2)
            y1, y2 = max(0, y1), min(bgr.shape[0], y2)

        patch_bgr = bgr[y1:y2, x1:x2]
        if patch_bgr.size == 0:
            return
        patch_hsv = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2HSV)
        r = self.state.add_patch(self.active_color, patch_hsv)
        self._sync_trackbars()
        total_px = sum(p.shape[0] for p in self.state.samples[self.active_color])
        self._set_status(
            f'Sampled {self.active_color} ({patch_bgr.shape[1]}x{patch_bgr.shape[0]} px, '
            f'total {total_px} px / {len(self.state.samples[self.active_color])} patch(es)) -> '
            f'H[{r.h_lo},{r.h_hi}] S[{r.s_lo},{r.s_hi}] V[{r.v_lo},{r.v_hi}]',
            5.0,
        )

    def _on_mouse(self, event, x, y, _flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN and y < TOOLBAR_H:
            for bx1, by1, bx2, by2, action, _label in self.buttons:
                if bx1 <= x <= bx2 and by1 <= y <= by2:
                    self._handle_button(action)
                    return
            return

        if y < TOOLBAR_H or y >= TOOLBAR_H + int(round(self.img_h * self.disp_scale)):
            self.cursor_xy = None
            return

        img_pt = self._disp_to_img(x, y)
        self.cursor_xy = img_pt

        if event == cv2.EVENT_LBUTTONDOWN:
            self.dragging = True
            self.drag_start = img_pt
            self.drag_end = img_pt
        elif event == cv2.EVENT_MOUSEMOVE and self.dragging:
            self.drag_end = img_pt
        elif event == cv2.EVENT_LBUTTONUP and self.dragging:
            self.dragging = False
            self._sample_region(self.drag_start, img_pt)
            self.drag_start = None
            self.drag_end = None
        elif event == cv2.EVENT_RBUTTONDOWN:
            self._handle_button('undo')

    def _draw_contours(self, canvas: np.ndarray, mask: np.ndarray, bgr_color, label: str):
        clean = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), dtype=np.uint8))
        contours, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 120:
                continue
            cv2.drawContours(canvas, [cnt], -1, bgr_color, 2)
            x, y, _w, _h = cv2.boundingRect(cnt)
            cv2.putText(
                canvas, f'{label} {int(area)}px', (x, max(16, y - 5)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, bgr_color, 2, cv2.LINE_AA
            )

    def _build_toolbar(self, width: int) -> np.ndarray:
        bar = np.full((TOOLBAR_H, width, 3), (38, 38, 42), dtype=np.uint8)
        self.buttons = []
        x = 8
        for i, name in enumerate(COLOR_NAMES):
            bw = 112
            is_sel = (i == self.active_idx)
            mod_mark = '*' if name in self.state.modified else ''
            cnt = len(self.state.samples[name])
            label = f'{i + 1}:{name}{mod_mark}' + (f'({cnt})' if cnt else '')
            bg = DRAW_BGR[name] if is_sel else (68, 68, 74)
            fg = (15, 15, 15) if (is_sel and name in ('Yellow', 'Grey', 'Green')) else (245, 245, 245)
            cv2.rectangle(bar, (x, 6), (x + bw, TOOLBAR_H - 6), bg, -1)
            if is_sel:
                cv2.rectangle(bar, (x, 6), (x + bw, TOOLBAR_H - 6), (255, 255, 255), 2)
            cv2.putText(
                bar, label, (x + 6, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.5, fg, 1, cv2.LINE_AA
            )
            self.buttons.append((x, 6, x + bw, TOOLBAR_H - 6, f'color:{i}', label))
            x += bw + 6

        actions = [
            ('mode', f'View:{self.view_mode}', 124, (85, 85, 100)),
            ('pause', 'LIVE' if not self.paused else 'PAUSED', 86,
             (50, 120, 50) if not self.paused else (0, 120, 210)),
            ('undo', 'Undo', 66, (85, 85, 95)),
            ('clear', 'Reset', 68, (85, 70, 70)),
            ('save', 'SAVE', 74, (40, 145, 65)),
        ]
        for action, label, bw, bg in actions:
            if x + bw > width - 6:
                break
            cv2.rectangle(bar, (x, 6), (x + bw, TOOLBAR_H - 6), bg, -1)
            cv2.putText(
                bar, label, (x + 8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA
            )
            self.buttons.append((x, 6, x + bw, TOOLBAR_H - 6, action, label))
            x += bw + 6
        return bar

    def render(self):
        bgr = self._current_bgr()
        if bgr is None:
            wait = np.full((360, 960, 3), (30, 30, 34), dtype=np.uint8)
            cv2.putText(
                wait, f'Waiting for image on {self.args.image_topic} ...',
                (30, 185), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (220, 220, 220), 2, cv2.LINE_AA
            )
            cv2.imshow(WIN_MAIN, wait)
            self._process_key(cv2.waitKey(30) & 0xFF)
            return

        self.img_h, self.img_w = bgr.shape[:2]
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        active = self.active_color
        active_rng = self.state.colors[active]

        if self.view_mode == 'raw':
            vis = bgr.copy()
        elif self.view_mode == 'overlay':
            mask = hsv_mask(hsv, active_rng)
            vis = (bgr.astype(np.float32) * 0.28).astype(np.uint8)
            vis[mask > 0] = bgr[mask > 0]
            self._draw_contours(vis, mask, DRAW_BGR[active], active)
        elif self.view_mode == 'all':
            vis = bgr.copy()
            for name in COLOR_NAMES:
                m = hsv_mask(hsv, self.state.colors[name])
                self._draw_contours(vis, m, DRAW_BGR[name], name)
        else:  # split
            mask = hsv_mask(hsv, active_rng)
            left = bgr.copy()
            right = np.zeros_like(bgr)
            right[mask > 0] = bgr[mask > 0]
            self._draw_contours(left, mask, DRAW_BGR[active], active)
            self._draw_contours(right, mask, DRAW_BGR[active], active)
            vis = np.hstack([left, right])

        if self.state.workspace_pts is not None:
            cv2.polylines(vis, [self.state.workspace_pts], True, (255, 255, 255), 1, cv2.LINE_AA)
            if self.view_mode == 'split':
                shifted = self.state.workspace_pts + np.array([[[self.img_w, 0]]], dtype=np.int32)
                cv2.polylines(vis, [shifted], True, (255, 255, 255), 1, cv2.LINE_AA)

        if self.dragging and self.drag_start and self.drag_end:
            cv2.rectangle(vis, self.drag_start, self.drag_end, DRAW_BGR[active], 2)

        max_w = 1280 if self.view_mode != 'split' else 1500
        self.disp_scale = min(1.0, max_w / float(vis.shape[1]))
        if self.disp_scale < 1.0:
            vis = cv2.resize(
                vis, (int(round(vis.shape[1] * self.disp_scale)),
                      int(round(vis.shape[0] * self.disp_scale))),
                interpolation=cv2.INTER_AREA,
            )

        toolbar = self._build_toolbar(vis.shape[1])
        status = np.full((STATUS_H, vis.shape[1], 3), (28, 28, 32), dtype=np.uint8)
        probe = ''
        if self.cursor_xy is not None:
            cx, cy = self.cursor_xy
            h_v, s_v, v_v = (int(hsv[cy, cx, k]) for k in range(3))
            probe = f' | ({cx},{cy}) HSV=({h_v},{s_v},{v_v})'
        msg = self.status_msg if time.monotonic() < self.status_until else (
            f'Active: {active} H[{active_rng.h_lo},{active_rng.h_hi}] '
            f'S[{active_rng.s_lo},{active_rng.s_hi}] V[{active_rng.v_lo},{active_rng.v_hi}]'
            f' | [1-5] color [M] overlay [V] split [A] all [Space] pause [U] undo [S] save [Q] quit'
        )
        cv2.putText(
            status, msg + probe, (10, 20),
            cv2.FONT_HERSHEY_SIMPLEX, 0.46, (235, 235, 235), 1, cv2.LINE_AA
        )

        frame = np.vstack([toolbar, vis, status])
        cv2.imshow(WIN_MAIN, frame)
        self._process_key(cv2.waitKey(20) & 0xFF)

    def _process_key(self, key: int):
        if key == 255:
            return
        if key in (ord('q'), ord('Q'), 27):
            self.should_quit = True
        elif ord('1') <= key <= ord('5'):
            self._select_color(key - ord('1'))
        elif key in (ord('m'), ord('M')):
            self.view_mode = 'raw' if self.view_mode == 'overlay' else 'overlay'
        elif key in (ord('v'), ord('V')):
            self.view_mode = 'overlay' if self.view_mode == 'split' else 'split'
        elif key in (ord('a'), ord('A')):
            self.view_mode = 'overlay' if self.view_mode == 'all' else 'all'
        elif key == ord(' '):
            self._toggle_pause()
        elif key in (ord('u'), ord('U')):
            self._handle_button('undo')
        elif key in (ord('c'), ord('C')):
            self._handle_button('clear')
        elif key in (ord('s'), ord('S')):
            self._save()


def main():
    parser = argparse.ArgumentParser(description='Interactive live cube HSV calibrator')
    parser.add_argument(
        '--base-json', type=str,
        default=str(Path.home() / 'cascade_ws' / 'cascade_cube_calibration.json'),
        help='Existing calibration JSON to inherit plane/workspace/T_cam_ws/intrinsics from',
    )
    parser.add_argument(
        '--output', type=str,
        default=str(Path.home() / 'cascade_ws' / 'cascade_cube_calibration_lit.json'),
        help='Output JSON path (timestamp appended if file exists unless --in-place is set)',
    )
    parser.add_argument(
        '--in-place', action='store_true',
        help='Allow overwriting --output (creates a timestamped .bak copy first)',
    )
    parser.add_argument(
        '--update-intrinsics', action='store_true',
        help='Update JSON intrinsics from live CameraInfo instead of keeping base JSON intrinsics',
    )
    parser.add_argument('--click-radius', type=int, default=6,
                        help='Half-size (px) for short-click sampling patch (default 6 -> 13x13)')
    parser.add_argument('--image-topic', type=str, default='/cascade/camera/color/image_raw')
    parser.add_argument('--camera-info-topic', type=str, default='/cascade/camera/color/camera_info')
    args, ros_args = parser.parse_known_args()

    base_path = Path(args.base_json).expanduser() if args.base_json else None
    if base_path is not None and not base_path.exists():
        print(f'Warning: base JSON not found at {base_path}; starting with defaults.')
        base_path = None

    state = CalibrationState(base_path)
    rclpy.init(args=ros_args)
    node = LiveCubeCalibratorNode(args)
    gui = CalibratorGUI(node, state, args)
    try:
        while rclpy.ok() and not gui.should_quit:
            rclpy.spin_once(node, timeout_sec=0.02)
            gui.render()
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
