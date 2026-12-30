#!/usr/bin/env python3
"""CASCADE clearance preview node: maps minimum sphere-to-Panda clearance to CLEAR / SLOW / HOLD.

Diagnostic / preview node only (not a safety-rated stop controller).

Subscribes:
  /cascade/perception/obstacles/minimum_distance_status (std_msgs/String JSON)
Publishes:
  /cascade/avoidance/preview/status (std_msgs/String JSON)
"""
import argparse
import json
import math
import sys
import time

HOLD_M = 0.050
RELEASE_M = 0.075
SLOW_M = 0.100
RELEASE_HOLD_S = 0.50
MAX_AGE_MS = 1100.0


class AvoidancePreviewMachine:
    def __init__(self, allow_empty_clear: bool = False):
        self.allow_empty_clear = allow_empty_clear
        self.in_hold = True
        self.release_since = None

    def step(self, payload: dict, now_s: float) -> dict:
        valid = bool(payload.get('valid', False))
        reason = str(payload.get('reason', 'unknown'))
        age_ms = payload.get('observation_age_ms')
        clearance_m = payload.get('clearance_m')

        if not valid:
            if (self.allow_empty_clear and
                    reason == 'no obstacle spheres in preview' and
                    payload.get('sphere_count') == 0):
                clearance_m = float('inf')
                age_ms = 0.0
                valid = True
                reason = 'empty workspace (no obstacle spheres)'
            else:
                self.in_hold = True
                self.release_since = None
                return self._msg('HOLD', reason, None, 0.0, age_ms)

        try:
            age_val = float(age_ms)
            clr_val = float(clearance_m)
        except (TypeError, ValueError):
            self.in_hold = True
            self.release_since = None
            return self._msg('HOLD', 'non-numeric clearance or age', None, 0.0, None)

        if not math.isfinite(age_val) or age_val < 0.0 or age_val > MAX_AGE_MS:
            self.in_hold = True
            self.release_since = None
            return self._msg('HOLD', 'stale or clock-inconsistent clearance', clr_val, 0.0, age_val)

        if math.isnan(clr_val):
            self.in_hold = True
            self.release_since = None
            return self._msg('HOLD', 'invalid clearance value', None, 0.0, age_val)

        if clr_val <= HOLD_M:
            self.in_hold = True
            self.release_since = None
            return self._msg('HOLD', 'clearance at or below 50 mm', clr_val, 0.0, age_val)

        if self.in_hold:
            if clr_val < RELEASE_M:
                self.release_since = None
                return self._msg('HOLD', 'waiting for clearance >= 75 mm to release hold',
                                 clr_val, 0.0, age_val)
            if self.release_since is None:
                self.release_since = now_s
            if now_s - self.release_since < RELEASE_HOLD_S:
                return self._msg('HOLD', 'waiting 0.5 s release dwell at >= 75 mm',
                                 clr_val, 0.0, age_val)
            self.in_hold = False
            self.release_since = None

        if clr_val < SLOW_M:
            scale = max(0.0, min(1.0, (clr_val - HOLD_M) / (SLOW_M - HOLD_M)))
            return self._msg('SLOW', 'clearance between 50 mm and 100 mm',
                             clr_val, round(scale, 3), age_val)

        return self._msg('CLEAR', reason if reason else 'clearance >= 100 mm',
                         clr_val, 1.0, age_val)

    @staticmethod
    def _msg(state, reason, clearance_m, speed_scale, observation_age_ms):
        clr = None
        if clearance_m is not None:
            val = float(clearance_m)
            if math.isfinite(val):
                clr = round(val, 4)
        age = None
        if observation_age_ms is not None:
            val = float(observation_age_ms)
            if math.isfinite(val):
                age = round(val, 2)
        return {
            'state': state,
            'reason': reason,
            'clearance_m': clr,
            'speed_scale': float(speed_scale),
            'observation_age_ms': age,
        }


def run_self_test():
    m = AvoidancePreviewMachine()
    for step_out in [
        m.step({'valid': False, 'reason': 'no fresh sphere marker'}, 0.0),
        m.step({'valid': True, 'clearance_m': 0.04, 'observation_age_ms': 10.0}, 0.1),
        m.step({'valid': True, 'clearance_m': 0.08, 'observation_age_ms': 10.0}, 0.2),
        m.step({'valid': True, 'clearance_m': 0.08, 'observation_age_ms': 10.0}, 0.5),
    ]:
        assert step_out['state'] == 'HOLD'
        json.dumps(step_out, allow_nan=False)

    r = m.step({'valid': True, 'clearance_m': 0.08, 'observation_age_ms': 10.0}, 0.75)
    assert r['state'] == 'SLOW' and 0.5 < r['speed_scale'] < 0.7
    json.dumps(r, allow_nan=False)

    c = m.step({'valid': True, 'clearance_m': 0.12, 'observation_age_ms': 10.0}, 0.8)
    assert c['state'] == 'CLEAR'
    json.dumps(c, allow_nan=False)

    h = m.step({'valid': True, 'clearance_m': 0.12, 'observation_age_ms': 650.0}, 0.9)
    assert h['state'] == 'HOLD'
    json.dumps(h, allow_nan=False)

    # Test --allow-empty-clear through dwell and release with strict JSON serialization.
    me = AvoidancePreviewMachine(allow_empty_clear=True)
    empty_msg = {'valid': False, 'reason': 'no obstacle spheres in preview', 'sphere_count': 0}
    d1 = me.step(empty_msg, 1.0)
    assert d1['state'] == 'HOLD' and d1['clearance_m'] is None
    json.dumps(d1, allow_nan=False)
    d2 = me.step(empty_msg, 1.6)
    assert d2['state'] == 'CLEAR' and d2['clearance_m'] is None
    json.dumps(d2, allow_nan=False)
    print('cascade_avoidance_preview self-test PASSED')


def main(argv=None):
    parser = argparse.ArgumentParser(description='CASCADE clearance preview node.')
    parser.add_argument('--self-test', action='store_true', help='Run unit checks without ROS')
    parser.add_argument('--allow-empty-clear', action='store_true',
                        help='Treat valid empty-workspace (0 spheres) as CLEAR for mock tests')
    args = parser.parse_args(argv)

    if args.self_test:
        run_self_test()
        return 0

    import rclpy
    from rclpy.node import Node
    from std_msgs.msg import String

    class AvoidancePreviewNode(Node):
        def __init__(self):
            super().__init__('cascade_avoidance_preview')
            self.machine = AvoidancePreviewMachine(allow_empty_clear=args.allow_empty_clear)
            self.last_rx = None
            self.pub = self.create_publisher(String, '/cascade/avoidance/preview/status', 10)
            self.create_subscription(
                String, '/cascade/perception/obstacles/minimum_distance_status',
                self.on_distance, 10)
            self.create_timer(0.1, self.on_watchdog)

        def on_distance(self, msg: String):
            self.last_rx = time.monotonic()
            try:
                payload = json.loads(msg.data)
            except json.JSONDecodeError:
                payload = {'valid': False, 'reason': 'invalid JSON'}
            out = self.machine.step(payload, self.last_rx)
            self.pub.publish(String(data=json.dumps(out, allow_nan=False)))

        def on_watchdog(self):
            now = time.monotonic()
            if self.last_rx is None or (now - self.last_rx) > (MAX_AGE_MS / 1000.0):
                out = self.machine.step({'valid': False, 'reason': 'distance topic timeout'}, now)
                self.pub.publish(String(data=json.dumps(out, allow_nan=False)))

    rclpy.init()
    node = AvoidancePreviewNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == '__main__':
    sys.exit(main())
