#!/usr/bin/env python3
"""Synchronized 15 Hz hand + cube dataset recorder in panda_link0 for LSTM/Transformer training."""
import csv
import json
import os
import threading
import time
from datetime import datetime

import numpy as np
import rclpy
from cascade_interfaces.msg import CubeStateArray, HandStateArray
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import String


CUBE_COLORS = ['blue', 'yellow', 'green', 'red', 'grey']  # maps cube.id 1..5 -> index 0..4
MAX_HANDS = 2   # slot 0 = Right, slot 1 = Left
NUM_LANDMARKS = 21
NUM_CUBES = len(CUBE_COLORS)


def stamp_to_ns(stamp) -> int:
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


class DatasetRecorderNode(Node):
    def __init__(self):
        super().__init__('cascade_dataset_recorder')

        self.rate_hz = float(self.declare_parameter('rate_hz', 15.0).value)
        self.out_dir = os.path.expanduser(
            self.declare_parameter('output_dir', '~/cascade_datasets/stacking_v1').value
        )
        self.participant_id = str(self.declare_parameter('participant_id', 'P01').value)
        self.layout_id = str(self.declare_parameter('layout_id', 'L01').value)
        self.max_stale_s = float(self.declare_parameter('max_stale_s', 0.35).value)

        os.makedirs(os.path.join(self.out_dir, 'episodes'), exist_ok=True)
        self.manifest_path = os.path.join(self.out_dir, 'manifest.csv')
        self._ensure_manifest()

        self.lock = threading.Lock()
        self.latest_hands = None
        self.latest_hands_rx = 0.0
        self.latest_cubes = None
        self.latest_cubes_rx = 0.0
        self.latest_cube_observed = {}  # cube_id -> bool

        self.recording = False
        self.episode_start_mono = 0.0
        self.episode_idx = self._next_episode_index()
        self.frames = []

        self.create_subscription(
            HandStateArray, '/cascade/perception/hands/robot_frame',
            self.on_hands, qos_profile_sensor_data,
        )
        self.create_subscription(
            CubeStateArray, '/cascade/perception/cubes/preview',
            self.on_cubes, 10,
        )
        self.create_subscription(
            String, '/cascade/perception/cubes/preview/status',
            self.on_cube_status, 10,
        )
        self.timer = self.create_timer(1.0 / self.rate_hz, self.on_tick)

        self.get_logger().info(
            f'Recorder ready @ {self.rate_hz:.1f} Hz | out={self.out_dir} | '
            f'participant={self.participant_id} | layout={self.layout_id}'
        )

    def _ensure_manifest(self):
        if not os.path.isfile(self.manifest_path):
            with open(self.manifest_path, 'w', newline='') as f:
                csv.writer(f).writerow([
                    'episode_id', 'filename', 'participant_id', 'layout_id',
                    'timestamp_iso', 'rate_hz', 'num_frames', 'duration_s',
                    'hand_valid_frac', 'notes',
                ])

    def _next_episode_index(self) -> int:
        if not os.path.isfile(self.manifest_path):
            return 1
        with open(self.manifest_path, 'r', newline='') as f:
            return max(1, sum(1 for _ in f))

    def on_hands(self, msg: HandStateArray):
        with self.lock:
            self.latest_hands = msg
            self.latest_hands_rx = time.monotonic()

    def on_cubes(self, msg: CubeStateArray):
        with self.lock:
            self.latest_cubes = msg
            self.latest_cubes_rx = time.monotonic()

    def on_cube_status(self, msg: String):
        try:
            data = json.loads(msg.data)
            obs = {int(c['id']): bool(c.get('observed', False)) for c in data.get('cubes', [])}
            with self.lock:
                self.latest_cube_observed = obs
        except (ValueError, KeyError, TypeError):
            pass

    def start_episode(self):
        with self.lock:
            if self.recording:
                print('Already recording. Press "e" to save or "x" to discard.')
                return
            self.frames = []
            self.episode_start_mono = time.monotonic()
            self.recording = True
        print(f'[REC START] ep_{self.episode_idx:04d} (participant={self.participant_id}, layout={self.layout_id})')

    def discard_episode(self):
        with self.lock:
            n = len(self.frames)
            self.recording = False
            self.frames = []
        print(f'[DISCARDED] Dropped {n} frames.')

    def stop_and_save(self, notes: str = ''):
        with self.lock:
            if not self.recording:
                print('Not currently recording.')
                return
            self.recording = False
            frames = self.frames
            self.frames = []

        if not frames:
            print('[EMPTY] No frames captured; nothing saved.')
            return

        ep_id = f'ep_{self.episode_idx:04d}'
        fname = f'{ep_id}_{self.participant_id}_{self.layout_id}.npz'
        fpath = os.path.join(self.out_dir, 'episodes', fname)

        arrays = {k: np.stack([fr[k] for fr in frames], axis=0) for k in frames[0]}
        arrays['cube_colors'] = np.array(CUBE_COLORS)
        arrays['frame_id'] = np.array('panda_link0')
        arrays['rate_hz'] = np.array(self.rate_hz, dtype=np.float32)
        np.savez_compressed(fpath, **arrays)

        duration_s = float(arrays['t_rel_s'][-1] - arrays['t_rel_s'][0]) if len(frames) > 1 else 0.0
        hand_frac = float(np.any(arrays['hand_valid'] > 0, axis=1).mean())
        with open(self.manifest_path, 'a', newline='') as f:
            csv.writer(f).writerow([
                ep_id, os.path.join('episodes', fname), self.participant_id,
                self.layout_id, datetime.now().isoformat(timespec='seconds'),
                f'{self.rate_hz:.1f}', len(frames), f'{duration_s:.2f}',
                f'{hand_frac:.3f}', notes,
            ])

        self.episode_idx += 1
        print(f'[SAVED] {fpath} | frames={len(frames)} | dur={duration_s:.2f}s | hand_valid={hand_frac:.1%}')

    def on_tick(self):
        now_mono = time.monotonic()
        now_ns = self.get_clock().now().nanoseconds

        with self.lock:
            if not self.recording:
                return
            hands_msg = self.latest_hands
            hands_age = now_mono - self.latest_hands_rx if hands_msg is not None else float('inf')
            cubes_msg = self.latest_cubes
            cubes_age = now_mono - self.latest_cubes_rx if cubes_msg is not None else float('inf')
            cube_obs = dict(self.latest_cube_observed)
            t_rel = now_mono - self.episode_start_mono

        hand_valid = np.zeros(MAX_HANDS, dtype=np.uint8)
        hand_tid = np.full(MAX_HANDS, -1, dtype=np.int32)
        hand_palm_xyz = np.full((MAX_HANDS, 3), np.nan, dtype=np.float32)
        hand_palm_vel = np.full((MAX_HANDS, 3), np.nan, dtype=np.float32)
        hand_vel_valid = np.zeros(MAX_HANDS, dtype=np.uint8)
        hand_lm_xyz = np.full((MAX_HANDS, NUM_LANDMARKS, 3), np.nan, dtype=np.float32)
        hand_lm_valid = np.zeros((MAX_HANDS, NUM_LANDMARKS), dtype=np.uint8)

        if hands_msg is not None and hands_msg.observation_valid and hands_age <= self.max_stale_s:
            used_slots = set()
            for h in hands_msg.hands:
                label = (h.handedness or '').strip().lower()
                pref = 0 if label == 'right' else (1 if label == 'left' else None)
                if pref is not None and pref not in used_slots:
                    slot = pref
                else:
                    free = [s for s in range(MAX_HANDS) if s not in used_slots]
                    if not free:
                        continue
                    slot = free[0]
                used_slots.add(slot)

                hand_tid[slot] = int(h.tracking_id)
                if h.palm_valid:
                    hand_valid[slot] = 1
                    hand_palm_xyz[slot] = [h.palm_center.x, h.palm_center.y, h.palm_center.z]
                if h.velocity_valid:
                    hand_vel_valid[slot] = 1
                    hand_palm_vel[slot] = [h.palm_velocity.x, h.palm_velocity.y, h.palm_velocity.z]
                for i in range(min(NUM_LANDMARKS, len(h.landmarks))):
                    if h.landmark_valid[i]:
                        p = h.landmarks[i]
                        hand_lm_valid[slot, i] = 1
                        hand_lm_xyz[slot, i] = [p.x, p.y, p.z]

        cube_valid = np.zeros(NUM_CUBES, dtype=np.uint8)
        cube_observed = np.zeros(NUM_CUBES, dtype=np.uint8)
        cube_xyz = np.full((NUM_CUBES, 3), np.nan, dtype=np.float32)
        cube_quat = np.full((NUM_CUBES, 4), np.nan, dtype=np.float32)

        if cubes_msg is not None and cubes_age <= self.max_stale_s:
            for c in cubes_msg.cubes:
                idx = int(c.id) - 1
                if not (0 <= idx < NUM_CUBES):
                    continue
                cube_valid[idx] = 1
                cube_observed[idx] = 1 if cube_obs.get(int(c.id), False) else 0
                cube_xyz[idx] = [c.pose.position.x, c.pose.position.y, c.pose.position.z]
                cube_quat[idx] = [
                    c.pose.orientation.x, c.pose.orientation.y,
                    c.pose.orientation.z, c.pose.orientation.w,
                ]

        frame = {
            't_rel_s': np.float64(t_rel),
            'stamp_ns': np.int64(now_ns),
            'hand_age_ms': np.float32(hands_age * 1000.0 if np.isfinite(hands_age) else -1.0),
            'cube_age_ms': np.float32(cubes_age * 1000.0 if np.isfinite(cubes_age) else -1.0),
            'hand_valid': hand_valid,
            'hand_tracking_id': hand_tid,
            'hand_palm_xyz': hand_palm_xyz,
            'hand_palm_vel': hand_palm_vel,
            'hand_vel_valid': hand_vel_valid,
            'hand_landmarks_xyz': hand_lm_xyz,
            'hand_landmarks_valid': hand_lm_valid,
            'cube_valid': cube_valid,
            'cube_observed': cube_observed,
            'cube_xyz': cube_xyz,
            'cube_quat_xyzw': cube_quat,
        }
        with self.lock:
            if self.recording:
                self.frames.append(frame)


def cli_loop(node: DatasetRecorderNode):
    print(
        '\nCommands:\n'
        '  s            -> start recording episode\n'
        '  e [notes]    -> stop and save episode\n'
        '  x            -> discard current episode\n'
        '  p <ID>       -> set participant_id (e.g. p P02)\n'
        '  l <ID>       -> set layout_id (e.g. l L02)\n'
        '  q            -> quit\n'
    )
    while rclpy.ok():
        try:
            line = input('recorder> ').strip()
        except (EOFError, KeyboardInterrupt):
            rclpy.shutdown()
            return
        if not line:
            continue
        parts = line.split(maxsplit=1)
        cmd = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ''
        if cmd == 's':
            node.start_episode()
        elif cmd == 'e':
            node.stop_and_save(notes=arg)
        elif cmd == 'x':
            node.discard_episode()
        elif cmd == 'p' and arg:
            node.participant_id = arg
            print(f'participant_id = {node.participant_id}')
        elif cmd == 'l' and arg:
            node.layout_id = arg
            print(f'layout_id = {node.layout_id}')
        elif cmd == 'q':
            if node.recording:
                node.discard_episode()
            rclpy.shutdown()
            return
        else:
            print('Unknown command. Use: s, e [notes], x, p <ID>, l <ID>, q')


def main():
    rclpy.init()
    node = DatasetRecorderNode()
    cli = threading.Thread(target=cli_loop, args=(node,), daemon=True)
    cli.start()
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
