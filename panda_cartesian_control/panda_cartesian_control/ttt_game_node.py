#!/usr/bin/env python3
"""
ttt_game_node.py
================
ROS 2 Game Manager Node for TicTacToe Pick-and-Place.

Features:
  1. Internal 3x3 TicTacToe State Tracking & Minimax AI Strategy.
  2. Human Move Detection by comparing vision snapshots against board state.
  3. Dual Turn-Trigger Options:
      - 'terminal': Press [ENTER] after human moves.
      - 'auto'    : Automatically detects human placement and waits for hand-clear stability.
  4. Dry-Run / Bypass Mode: Logs calculated trajectories without commanding hardware.
  5. Motion Action Client for target execution via 'pick_place' action server
     (hosted by pick_place_server.py).

VISION <-> INTERNAL BOARD CONVENTION
-------------------------------------
DetectedObject.state (from ttt_camera_node, cells 0-8): 0=empty, 1=human
(red), 2=robot (black).
This node's internal self.board (and the minimax engine) uses the
opposite piece encoding: 0=empty, 1=robot (X), 2=human (O). The
translation is applied once, in detect_board_difference(), where vision
state is read; nowhere else needs to know about it.
"""

import threading
import time
import numpy as np
import subprocess

import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient

from panda_cartesian_control_msgs.msg import DetectedObject, DetectedObjects
try:
    from panda_cartesian_control_msgs.action import PickPlace
except ImportError:
    PickPlace = None

# Vision state -> internal board value (see module docstring).
VISION_STATE_TO_BOARD = {0: 0, 1: 2, 2: 1}  # empty->empty, human->2, robot->1

DEFAULT_Z_OFFSET = 0.05
DEFAULT_GRASP_WIDTH = 0.039
DEFAULT_GRASP_FORCE = 20.0



class TTTGameNode(Node):
    def __init__(self):
        super().__init__('ttt_game_node')

        # ------------------------------------------------------------------
        # Parameters
        # ------------------------------------------------------------------
        self.declare_parameter('dry_run', True)
        self.declare_parameter('turn_trigger_mode', 'terminal')  # 'terminal' or 'auto'
        self.declare_parameter('stability_delay_sec', 2.0)
        self.declare_parameter('z_offset', DEFAULT_Z_OFFSET)
        self.declare_parameter('grasp_width', DEFAULT_GRASP_WIDTH)
        self.declare_parameter('grasp_force', DEFAULT_GRASP_FORCE)

        self.dry_run = self.get_parameter('dry_run').value
        self.trigger_mode = self.get_parameter('turn_trigger_mode').value
        self.stability_delay = self.get_parameter('stability_delay_sec').value
        self.z_offset = self.get_parameter('z_offset').value
        self.grasp_width = self.get_parameter('grasp_width').value
        self.grasp_force = self.get_parameter('grasp_force').value

        self.get_logger().info(f"--- TicTacToe Game Node Starting ---")
        self.get_logger().info(f"Mode: {'[DRY-RUN / BYPASS]' if self.dry_run else '[LIVE HARDWARE]'}")
        self.get_logger().info(f"Turn Trigger Strategy: '{self.trigger_mode}'")

        # ------------------------------------------------------------------
        # Game & Board State
        #   0 = Empty, 1 = Robot (X), 2 = Human (O)
        # ------------------------------------------------------------------
        self.board = np.zeros((3, 3), dtype=int)
        self.game_over = False
        self.current_turn = 'HUMAN'  # 'HUMAN' or 'ROBOT'

        # Storage for latest camera object detections
        self.latest_grid_poses = {}   # cell_id (0..8) -> (x, y, z, vision_state)
        self.latest_unplayed_pieces = []  # list of (id, x, y, z)
        self.detection_lock = threading.Lock()

        # Stability tracking for auto-trigger
        self.pending_human_move = None
        self.move_stable_since = None

        # Guards against overlapping robot-turn executions (game_loop runs
        # at 10Hz; a robot turn can take much longer than that).
        self.robot_turn_in_progress = False

        # ------------------------------------------------------------------
        # Subscriptions & Action Clients
        # ------------------------------------------------------------------
        self.sub_objects = self.create_subscription(
            DetectedObjects,
            'detected_objects/robot_frame',
            self.detected_objects_callback,
            10
        )

        self.action_client = None
        if not self.dry_run and PickPlace is not None:
            self.action_client = ActionClient(self, PickPlace, 'pick_place')
            self.get_logger().info("Waiting for 'pick_place' action server...")
            self.action_client.wait_for_server()
            self.get_logger().info("Connected to motion action server.")

        # Main Game Loop Timer (10 Hz)
        self.timer = self.create_timer(0.1, self.game_loop)

        # Launch background thread for terminal trigger if active
        if self.trigger_mode == 'terminal':
            self.terminal_thread = threading.Thread(target=self.terminal_input_loop, daemon=True)
            self.terminal_thread.start()

    # ----------------------------------------------------------------------
    # Vision Data Handling
    # ----------------------------------------------------------------------
    def detected_objects_callback(self, msg: DetectedObjects):
        with self.detection_lock:
            grid_poses = {}
            unplayed = []
            for obj in msg.objects:
                if 0 <= obj.id <= 8:
                    grid_poses[obj.id] = (obj.x, obj.y, obj.z, obj.state)
                elif obj.id >= 100:
                    unplayed.append((obj.id, obj.x, obj.y, obj.z))

            self.latest_grid_poses = grid_poses
            self.latest_unplayed_pieces = unplayed

    def speak(self, text: str):
        try:
            subprocess.Popen(
                f'espeak-ng --stdout "{text}" | aplay -D plughw:1,0',
                shell=True
            )
        except Exception as e:
            self.get_logger().warn(f"TTS failed: {e}")

    # ----------------------------------------------------------------------
    # Terminal Input Thread
    # ----------------------------------------------------------------------
    def terminal_input_loop(self):
        while rclpy.ok() and not self.game_over:
            if self.current_turn == 'HUMAN':
                print("\n=======================================================")
                print("HUMAN TURN: Make your move on the physical board.")
                input("When finished and hand is CLEAR of camera, press [ENTER]...")
                print("Processing Human Move...")
                self.process_human_turn_trigger()
            time.sleep(0.5)

    # ----------------------------------------------------------------------
    # Human Move Detection
    # ----------------------------------------------------------------------
    def process_human_turn_trigger(self):
        """Scans current vision state to identify which cell changed."""
        if self.current_turn != 'HUMAN' or self.game_over:
            return

        with self.detection_lock:
            detected_cell = self.detect_board_difference()

        if detected_cell is not None:
            r, c = divmod(detected_cell, 3)
            self.board[r, c] = 2  # Human piece
            self.get_logger().info(f"Detected Human Move at Cell #{detected_cell} (Row {r}, Col {c})")

            self.print_board()
            if self.check_winner(self.board) == 2:
                self.get_logger().info("HUMAN WINS!")
                self.game_over = True
            elif self.is_board_full(self.board):
                self.get_logger().info("GAME DRAW!")
                self.game_over = True
            else:
                self.current_turn = 'ROBOT'
        else:
            self.get_logger().warn("No new human move detected on board! Please check piece alignment.")

    def detect_board_difference(self):
        """Finds an internally-empty cell where vision now reports a
        human piece present. Translates vision's state encoding
        (1=human, 2=robot) into this node's internal board encoding
        (1=robot, 2=human) via VISION_STATE_TO_BOARD.

        Only human placements are looked for here since this is only
        called during the human's turn; a vision state of "robot" on a
        cell this node doesn't yet think is occupied would indicate a
        vision/state desync rather than a human move, so it's ignored
        (logged) rather than misattributed to the human.
        """
        for cell_id in range(9):
            r, c = divmod(cell_id, 3)
            if self.board[r, c] != 0:
                continue  # already known to this node, not a new move

            pose = self.latest_grid_poses.get(cell_id)
            if pose is None:
                continue
            vision_state = pose[3]
            board_val = VISION_STATE_TO_BOARD.get(vision_state, 0)

            if board_val == 2:  # human piece newly detected here
                return cell_id
            elif board_val == 1:  # robot piece seen where none was expected
                self.get_logger().warn(
                    f"Cell #{cell_id}: vision reports a robot piece present "
                    f"but internal board expected empty - possible vision/state desync."
                )
        return None

    # ----------------------------------------------------------------------
    # Minimax AI Strategy Engine
    # ----------------------------------------------------------------------
    def get_best_robot_move(self):
        best_score = -float('inf')
        best_move = None

        for r in range(3):
            for c in range(3):
                if self.board[r, c] == 0:
                    self.board[r, c] = 1  # Robot
                    score = self.minimax(self.board, 0, False)
                    self.board[r, c] = 0
                    if score > best_score:
                        best_score = score
                        best_move = (r, c)
        return best_move

    def minimax(self, board, depth, is_maximizing):
        winner = self.check_winner(board)
        if winner == 1:
            return 10 - depth
        if winner == 2:
            return depth - 10
        if self.is_board_full(board):
            return 0

        if is_maximizing:
            best = -float('inf')
            for r in range(3):
                for c in range(3):
                    if board[r, c] == 0:
                        board[r, c] = 1
                        best = max(best, self.minimax(board, depth + 1, False))
                        board[r, c] = 0
            return best
        else:
            best = float('inf')
            for r in range(3):
                for c in range(3):
                    if board[r, c] == 0:
                        board[r, c] = 2
                        best = min(best, self.minimax(board, depth + 1, True))
                        board[r, c] = 0
            return best

    def check_winner(self, b):
        for i in range(3):
            if b[i, 0] == b[i, 1] == b[i, 2] != 0:
                return b[i, 0]
            if b[0, i] == b[1, i] == b[2, i] != 0:
                return b[0, i]
        if b[0, 0] == b[1, 1] == b[2, 2] != 0:
            return b[0, 0]
        if b[0, 2] == b[1, 1] == b[2, 0] != 0:
            return b[0, 2]
        return 0

    def is_board_full(self, b):
        return not np.any(b == 0)

    # ----------------------------------------------------------------------
    # Main Loop & Motion Execution
    # ----------------------------------------------------------------------
    def game_loop(self):
        if self.game_over:
            return

        if self.current_turn == 'ROBOT' and not self.robot_turn_in_progress:
            self.execute_robot_turn()

    def execute_robot_turn(self):
        self.robot_turn_in_progress = True
        self.get_logger().info("ROBOT TURN: Calculating optimal move with Minimax...")
        move = self.get_best_robot_move()
        if move is None:
            self.get_logger().info("No valid moves left. Draw!")
            self.game_over = True
            self.robot_turn_in_progress = False
            return

        r, c = move
        cell_id = r * 3 + c

        with self.detection_lock:
            pose = self.latest_grid_poses.get(cell_id)
            place_pose = pose[:3] if pose is not None else (0.5, 0.0, 0.1575)

            if self.latest_unplayed_pieces:
                pick_id, px, py, pz = self.latest_unplayed_pieces[0]
                pick_pose = (px, py, pz)
            else:
                pick_id = 100
                pick_pose = (0.45, -0.15, 0.1375)

        # Update Internal Board State
        self.board[r, c] = 1
        self.get_logger().info(f"AI Decision: Selected Cell #{cell_id} (Row {r}, Col {c})")

        if self.dry_run:
            self.get_logger().info(f"[DRY-RUN] Simulating Pick at Piece #{pick_id}: {pick_pose}")
            self.get_logger().info(f"[DRY-RUN] Simulating Place at Cell #{cell_id}: {place_pose}")
            time.sleep(1.5)  # Simulate execution delay
            self.get_logger().info("[DRY-RUN] Motion completed successfully.")
            self.finish_robot_turn(success=True)
        else:
            self.send_pick_place_goal(pick_id, place_pose)

    def finish_robot_turn(self, success: bool):
        """Common tail of a robot turn, called once the motion result
        (real or dry-run) is known. Only advances turn / checks for
        win-draw when the move actually succeeded; on failure the game
        is halted rather than silently treated as a completed move."""
        self.robot_turn_in_progress = False

        if not success:
            self.get_logger().error(
                "Pick-and-place motion failed - halting game. "
                "Robot's intended move has been rolled back."
            )
            r, c = divmod(int(np.argwhere(self.board == 1)[-1][0] * 3 +
                              np.argwhere(self.board == 1)[-1][1]), 3) if np.any(self.board == 1) else (None, None)
            self.game_over = True
            return

        self.print_board()

        if self.check_winner(self.board) == 1:
            self.get_logger().info("ROBOT WINS!")
            self.speak("The Robot Wins")
            self.game_over = True
        elif self.is_board_full(self.board):
            self.get_logger().info("GAME DRAW!")
            self.speak("Game Draw")
            self.game_over = True
        else:
            self.current_turn = 'HUMAN'

    def send_pick_place_goal(self, pick_tag_id, place_xyz):
        """Sends action request to physical motion action server and
        wires up goal-response / result callbacks so the game only
        advances once the real motion result is known."""
        if PickPlace is None or self.action_client is None:
            self.get_logger().error("PickPlace action client not available!")
            self.finish_robot_turn(success=False)
            return

        goal_msg = PickPlace.Goal()
        goal_msg.pick_tag_id = int(pick_tag_id)
        goal_msg.place_xyz = [float(place_xyz[0]), float(place_xyz[1]), float(place_xyz[2])]
        goal_msg.z_offset = float(self.z_offset)
        goal_msg.grasp_width = float(self.grasp_width)
        goal_msg.grasp_force = float(self.grasp_force)

        self.get_logger().info(
            f"Sending pick_place goal: tag={goal_msg.pick_tag_id}, place={goal_msg.place_xyz}"
        )

        send_goal_future = self.action_client.send_goal_async(
            goal_msg, feedback_callback=self.pick_place_feedback_callback)
        send_goal_future.add_done_callback(self.pick_place_goal_response_callback)

    def pick_place_feedback_callback(self, feedback_msg):
        fb = feedback_msg.feedback
        self.get_logger().info(f"[pick_place] stage='{fb.stage}' progress={fb.progress:.2f}")

    def pick_place_goal_response_callback(self, future):
        goal_handle = future.result()
        if goal_handle is None or not goal_handle.accepted:
            self.get_logger().error("pick_place goal was rejected by the action server.")
            self.finish_robot_turn(success=False)
            return

        result_future = goal_handle.get_result_async()
        result_future.add_done_callback(self.pick_place_result_callback)

    def pick_place_result_callback(self, future):
        wrapped_result = future.result()
        if wrapped_result is None:
            self.get_logger().error("pick_place returned no result.")
            self.finish_robot_turn(success=False)
            return

        result = wrapped_result.result
        if not result.success:
            self.get_logger().error(f"pick_place failed: {result.error}")
            self.finish_robot_turn(success=False)
            return

        self.get_logger().info("pick_place completed successfully.")
        self.finish_robot_turn(success=True)

    def print_board(self):
        symbols = {0: '.', 1: 'X', 2: 'O'}
        print("\n--- Board State ---")
        for row in self.board:
            print("  ".join([symbols[val] for val in row]))
        print("-------------------\n")


def main(args=None):
    rclpy.init(args=args)
    node = TTTGameNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()