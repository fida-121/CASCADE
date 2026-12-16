"""Launch the demo and capture a reference on Enter in the same terminal."""

import select
import signal
import subprocess
import sys

import rclpy
from rclpy.node import Node
from std_srvs.srv import Trigger


def main():
    rclpy.init(args=[])
    node = Node('cascade_capture_console')
    client = node.create_client(Trigger, '/cascade/perception/obstacles/capture_reference')
    process = None
    result = 0
    pending = None
    announced = False
    interactive = sys.stdin.isatty()
    try:
        process = subprocess.Popen(
            ['ros2', 'launch', 'cascade_obstacle_pipeline', 'cascade_demo.launch.py', *sys.argv[1:]])
        if not interactive:
            print('No interactive terminal. Call /cascade/perception/obstacles/capture_reference manually.', flush=True)
        while rclpy.ok() and process.poll() is None:
            rclpy.spin_once(node, timeout_sec=0.05)
            if client.service_is_ready() and not announced:
                if interactive:
                    print('\nCapture service ready. Clear the table, then press Enter. '
                          'Keep the scene fixed until Reference ready appears.', flush=True)
                announced = True
            if pending is not None and pending.done():
                try:
                    response = pending.result()
                    print(f'Capture success={response.success}: {response.message}', flush=True)
                except Exception as error:
                    print(f'Capture request failed: {error}', flush=True)
                pending = None
            if interactive and select.select([sys.stdin], [], [], 0)[0]:
                line = sys.stdin.readline()
                if not line:
                    interactive = False
                elif not line.strip() and announced and pending is None and client.service_is_ready():
                    pending = client.call_async(Trigger.Request())
                elif not line.strip() and not announced:
                    print('Capture service is still starting.', flush=True)
        if process.poll() is not None:
            result = process.returncode
    except KeyboardInterrupt:
        pass
    finally:
        if process is not None and process.poll() is None:
            process.send_signal(signal.SIGINT)
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    raise SystemExit(result)
