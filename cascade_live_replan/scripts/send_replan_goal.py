#!/usr/bin/env python3
"""Send dynamic joint targets, arm/start, or command a retreat on cascade_replanner.

Usage examples:
  # Arm, send a 7-joint target, and start execution:
  python3 send_replan_goal.py --target 0.35 -0.45 0.0 -2.10 0.0 1.65 0.7854

  # Command an immediate retreat to home_joints:
  python3 send_replan_goal.py --retreat

  # Disarm the supervisor:
  python3 send_replan_goal.py --disable
"""
import argparse
import sys
import time

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray, String
from std_srvs.srv import SetBool, Trigger


class ReplanGoalClient(Node):
    def __init__(self):
        super().__init__('cascade_replan_goal_client')
        self.target_pub = self.create_publisher(
            Float64MultiArray, '/cascade_replanner/target_joints', 10)
        self.enable_cli = self.create_client(SetBool, '/cascade_replanner/enable')
        self.start_cli = self.create_client(Trigger, '/cascade_replanner/start')
        self.retreat_cli = self.create_client(Trigger, '/cascade_replanner/retreat')
        self.latest_status = None
        self.create_subscription(String, '/cascade_replanner/status', self._on_status, 10)

    def _on_status(self, msg: String):
        self.latest_status = msg.data
        self.get_logger().info(f'[replanner] {msg.data}')

    def call_service(self, client, request, timeout_s=5.0):
        if not client.wait_for_service(timeout_sec=timeout_s):
            raise RuntimeError(f'Service {client.srv_name} not available')
        future = client.call_async(request)
        rclpy.spin_until_future_complete(self, future, timeout_sec=timeout_s)
        if not future.done():
            raise RuntimeError(f'Service {client.srv_name} timed out')
        return future.result()

    def set_enabled(self, enabled: bool):
        req = SetBool.Request()
        req.data = enabled
        res = self.call_service(self.enable_cli, req)
        self.get_logger().info(f'enable({enabled}) -> success={res.success}: {res.message}')
        return res.success

    def send_target_and_start(self, joints):
        if len(joints) != 7:
            raise ValueError('Expected exactly 7 joint angles in radians')
        msg = Float64MultiArray()
        msg.data = [float(q) for q in joints]
        self.target_pub.publish(msg)
        # Allow DDS delivery before triggering ~/start.
        deadline = time.monotonic() + 0.25
        while time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.05)
        res = self.call_service(self.start_cli, Trigger.Request())
        self.get_logger().info(f'start() -> success={res.success}: {res.message}')
        return res.success

    def trigger_retreat(self):
        res = self.call_service(self.retreat_cli, Trigger.Request())
        self.get_logger().info(f'retreat() -> success={res.success}: {res.message}')
        return res.success


def main(argv=None):
    parser = argparse.ArgumentParser(description='Control cascade_replanner dynamically.')
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--target', nargs=7, type=float, metavar='Q',
                       help='7 Panda joint angles in radians')
    group.add_argument('--retreat', action='store_true',
                       help='Stop active motion and back up to home_joints')
    group.add_argument('--disable', action='store_true',
                       help='Disarm cascade_replanner')
    parser.add_argument('--skip-enable', action='store_true',
                        help='Do not call ~/enable before ~/start')
    parser.add_argument('--watch', action='store_true',
                        help='Keep printing ~/status updates until Ctrl+C')
    args = parser.parse_args(argv)

    rclpy.init()
    node = ReplanGoalClient()
    try:
        if args.disable:
            node.set_enabled(False)
        elif args.retreat:
            node.trigger_retreat()
        else:
            if not args.skip_enable:
                if not node.set_enabled(True):
                    return 1
            if not node.send_target_and_start(args.target):
                return 1
        if args.watch:
            rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
    return 0


if __name__ == '__main__':
    sys.exit(main())
