
#!/usr/bin/env python3

import time

import cv2
import numpy as np
import mediapipe as mp
import message_filters

import rclpy
from rclpy.node import Node
from rclpy.qos import (
    QoSProfile,
    ReliabilityPolicy,
    HistoryPolicy,
    DurabilityPolicy
)
from rclpy.executors import ExternalShutdownException

from sensor_msgs.msg import Image, CameraInfo
from geometry_msgs.msg import Point
from cv_bridge import CvBridge

from cascade_interfaces.msg import HandState
from cascade_interfaces.msg import HandStateArray

from cascade_perception.utils.depth_utils import (
    camera_info_to_intrinsics,
    deproject_landmark
)


class HandTrackingNode(Node):

    def __init__(self):

        super().__init__('hand_tracking_node')

        # =================================================
        # ROS PARAMETERS
        # =================================================

        self.declare_parameter('max_num_hands', 2)
        self.declare_parameter('model_complexity', 0)
        self.declare_parameter('detection_confidence', 0.6)
        self.declare_parameter('tracking_confidence', 0.6)
        self.declare_parameter('publish_debug_image', True)

        # Depth processing parameters
        self.declare_parameter('depth_radius', 2)
        self.declare_parameter('min_depth', 0.25)
        self.declare_parameter('max_depth', 2.0)
        self.declare_parameter('min_depth_samples', 5)
        self.declare_parameter('max_depth_spread', 0.04)

        self.max_hands = self.get_parameter(
            'max_num_hands'
        ).value

        self.complexity = self.get_parameter(
            'model_complexity'
        ).value

        self.detection_confidence = self.get_parameter(
            'detection_confidence'
        ).value

        self.tracking_confidence = self.get_parameter(
            'tracking_confidence'
        ).value

        self.publish_debug = self.get_parameter(
            'publish_debug_image'
        ).value

        self.depth_params = {
            'radius': self.get_parameter(
                'depth_radius'
            ).value,

            'min_depth': self.get_parameter(
                'min_depth'
            ).value,

            'max_depth': self.get_parameter(
                'max_depth'
            ).value,

            'min_samples': self.get_parameter(
                'min_depth_samples'
            ).value,

            'max_spread': self.get_parameter(
                'max_depth_spread'
            ).value
        }

        # =================================================
        # MEDIAPIPE INITIALIZATION
        # =================================================

        self.mp_hands = mp.solutions.hands
        self.mp_draw = mp.solutions.drawing_utils
        self.mp_styles = mp.solutions.drawing_styles

        self.tracker = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=self.max_hands,
            model_complexity=self.complexity,
            min_detection_confidence=self.detection_confidence,
            min_tracking_confidence=self.tracking_confidence
        )

        self.bridge = CvBridge()

        # =================================================
        # ROS QUALITY OF SERVICE
        # =================================================

        image_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=3,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE
        )

        output_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE
        )

        # =================================================
        # ROS PUBLISHERS
        # =================================================

        self.debug_pub = self.create_publisher(
            Image,
            '/cascade/perception/hands/debug_image',
            output_qos
        )

        self.hands_pub = self.create_publisher(
            HandStateArray,
            '/cascade/perception/hands/camera_frame',
            output_qos
        )

        # =================================================
        # SYNCHRONIZED ROS SUBSCRIBERS
        # =================================================

        self.color_sub = message_filters.Subscriber(
            self,
            Image,
            '/cascade/camera/color/image_raw',
            qos_profile=image_qos
        )

        self.depth_sub = message_filters.Subscriber(
            self,
            Image,
            '/cascade/camera/aligned_depth/image_raw',
            qos_profile=image_qos
        )

        self.info_sub = message_filters.Subscriber(
            self,
            CameraInfo,
            '/cascade/camera/color/camera_info',
            qos_profile=image_qos
        )

        self.synchronizer = message_filters.TimeSynchronizer(
            [
                self.color_sub,
                self.depth_sub,
                self.info_sub
            ],
            queue_size=3
        )

        self.synchronizer.registerCallback(
            self.image_callback
        )

        # =================================================
        # PERFORMANCE MONITORING
        # =================================================

        self.frame_count = 0
        self.hand_count = 0

        self.inference_total = 0.0
        self.inference_max = 0.0

        self.processing_total = 0.0
        self.processing_max = 0.0

        self.valid_landmark_count = 0
        self.total_landmark_count = 0

        self.failed_frames = 0

        self.last_report = time.monotonic()

        self.get_logger().info(
            'CASCADE 3D hand tracker initialized.'
        )

        self.get_logger().info(
            f'Max hands: {self.max_hands} | '
            f'Model complexity: {self.complexity}'
        )

        self.get_logger().info(
            'Waiting for synchronized RGB-D observations...'
        )

    # =====================================================
    # HANDEDNESS CLASSIFICATION
    # =====================================================

    def get_handedness(self, classifications, index):

        label = 'Unknown'
        confidence = 0.0

        if index < len(classifications):

            entries = classifications[index].classification

            if entries:

                classification = entries[0]

                # MediaPipe legacy Hands assumes mirrored
                # input. Our RealSense images are unmirrored.
                label = {
                    'Left': 'Right',
                    'Right': 'Left'
                }.get(
                    classification.label,
                    'Unknown'
                )

                confidence = float(classification.score)

        return label, confidence

    # =====================================================
    # VALIDATE SYNCHRONIZED CAMERA MESSAGES
    # =====================================================

    def validate_camera_messages(
        self,
        color_msg,
        depth_msg,
        info_msg
    ):

        if not (
            color_msg.header.frame_id
            == depth_msg.header.frame_id
            == info_msg.header.frame_id
        ):
            raise ValueError('Camera frame mismatch')

        if not color_msg.header.frame_id:
            raise ValueError('Empty camera frame ID')

        expected_shape = (
            color_msg.height,
            color_msg.width
        )

        if (
            depth_msg.height,
            depth_msg.width
        ) != expected_shape:
            raise ValueError('RGB-depth size mismatch')

        if (
            info_msg.height,
            info_msg.width
        ) != expected_shape:
            raise ValueError('CameraInfo size mismatch')

        if depth_msg.encoding != '32FC1':
            raise ValueError(
                f'Unexpected depth encoding: '
                f'{depth_msg.encoding}'
            )

    # =====================================================
    # MAIN SYNCHRONIZED CALLBACK
    # =====================================================

    def image_callback(
        self,
        color_msg,
        depth_msg,
        info_msg
    ):

        processing_start = time.perf_counter()

        observation = HandStateArray()
        observation.header = color_msg.header
        observation.observation_valid = False

        try:

            # ---------------------------------------------
            # Validate RGB-D data
            # ---------------------------------------------

            self.validate_camera_messages(
                color_msg,
                depth_msg,
                info_msg
            )

            frame = self.bridge.imgmsg_to_cv2(
                color_msg,
                desired_encoding='bgr8'
            )

            depth_image = self.bridge.imgmsg_to_cv2(
                depth_msg,
                desired_encoding='32FC1'
            )

            if frame.shape[:2] != depth_image.shape:
                raise ValueError(
                    'Converted RGB-depth shape mismatch'
                )

            intrinsics = camera_info_to_intrinsics(
                info_msg
            )

            # ---------------------------------------------
            # MediaPipe hand inference
            # ---------------------------------------------

            rgb = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            rgb.flags.writeable = False

            inference_start = time.perf_counter()

            results = self.tracker.process(rgb)

            inference_ms = (
                time.perf_counter() - inference_start
            ) * 1000.0

            hands = results.multi_hand_landmarks or []

            classifications = (
                results.multi_handedness or []
            )

            num_hands = len(hands)

            # ---------------------------------------------
            # Reconstruct metric 3D landmarks
            # ---------------------------------------------

            valid_landmarks = 0

            for i, landmarks in enumerate(hands):

                hand, valid_count = self.reconstruct_hand(
                    landmarks,
                    classifications,
                    i,
                    depth_image,
                    intrinsics
                )

                observation.hands.append(hand)

                valid_landmarks += valid_count

            # Processing succeeded. Individual landmarks
            # and palms have their own validity flags.
            observation.observation_valid = True

        except Exception as exc:

            self.failed_frames += 1

            observation.observation_valid = False
            observation.hands = []

            self.hands_pub.publish(observation)

            self.get_logger().error(
                f'Hand tracking failed: {exc}',
                throttle_duration_sec=2.0
            )

            self.report_performance()

            return

        # Publish 3D observations before debug rendering.
        self.hands_pub.publish(observation)

        # ---------------------------------------------
        # Debug visualization
        # ---------------------------------------------

        if self.publish_debug:

            try:

                self.publish_debug_image(
                    frame,
                    color_msg.header,
                    hands,
                    observation,
                    inference_ms
                )

            except Exception as exc:

                self.get_logger().warning(
                    f'Debug rendering failed: {exc}',
                    throttle_duration_sec=2.0
                )

        # ---------------------------------------------
        # Performance statistics
        # ---------------------------------------------

        processing_ms = (
            time.perf_counter() - processing_start
        ) * 1000.0

        self.frame_count += 1
        self.hand_count += num_hands

        self.inference_total += inference_ms

        self.inference_max = max(
            self.inference_max,
            inference_ms
        )

        self.processing_total += processing_ms

        self.processing_max = max(
            self.processing_max,
            processing_ms
        )

        self.valid_landmark_count += valid_landmarks

        self.total_landmark_count += (
            21 * num_hands
        )

        self.report_performance()

    # =====================================================
    # 3D HAND RECONSTRUCTION
    # =====================================================

    def reconstruct_hand(
        self,
        landmarks,
        classifications,
        index,
        depth_image,
        intrinsics
    ):

        hand = HandState()

        # Persistent IDs will be implemented later.
        hand.tracking_id = 0

        label, confidence = self.get_handedness(
            classifications,
            index
        )

        hand.handedness = label
        hand.handedness_confidence = confidence

        if len(landmarks.landmark) != 21:
            raise ValueError(
                'Expected 21 MediaPipe landmarks'
            )

        points = []
        validity = []

        reconstructed = {}

        valid_count = 0

        # ---------------------------------------------
        # Deproject all 21 landmarks
        # ---------------------------------------------

        for j, landmark in enumerate(
            landmarks.landmark
        ):

            xyz = deproject_landmark(
                landmark,
                depth_image,
                intrinsics,
                **self.depth_params
            )

            point = Point()

            if xyz is not None:

                point.x = float(xyz[0])
                point.y = float(xyz[1])
                point.z = float(xyz[2])

                reconstructed[j] = xyz

                validity.append(True)

                valid_count += 1

            else:

                # Never replace invalid depth with a
                # fabricated position.
                point.x = float('nan')
                point.y = float('nan')
                point.z = float('nan')

                validity.append(False)

            points.append(point)

        hand.landmarks = points
        hand.landmark_valid = validity

        # ---------------------------------------------
        # Calculate representative palm centre
        # ---------------------------------------------

        palm_indices = [0, 5, 9, 13, 17]

        palm_points = [
            reconstructed[j]
            for j in palm_indices
            if j in reconstructed
        ]

        if len(palm_points) >= 3:

            palm = np.mean(
                palm_points,
                axis=0
            )

            hand.palm_center.x = float(palm[0])
            hand.palm_center.y = float(palm[1])
            hand.palm_center.z = float(palm[2])

            hand.palm_valid = True

        else:

            hand.palm_center.x = float('nan')
            hand.palm_center.y = float('nan')
            hand.palm_center.z = float('nan')

            hand.palm_valid = False

        # ---------------------------------------------
        # Velocity is not implemented in this stage.
        # ---------------------------------------------

        hand.palm_velocity.x = 0.0
        hand.palm_velocity.y = 0.0
        hand.palm_velocity.z = 0.0

        hand.velocity_valid = False

        return hand, valid_count

    # =====================================================
    # DEBUG VISUALIZATION
    # =====================================================

    def publish_debug_image(
        self,
        frame,
        header,
        hands,
        observation,
        inference_ms
    ):

        display = frame.copy()

        height, width = display.shape[:2]

        total_valid = 0

        for i, landmarks in enumerate(hands):

            hand = observation.hands[i]

            # Draw the MediaPipe hand skeleton.
            self.mp_draw.draw_landmarks(
                display,
                landmarks,
                self.mp_hands.HAND_CONNECTIONS,
                self.mp_styles.get_default_hand_landmarks_style(),
                self.mp_styles.get_default_hand_connections_style()
            )

            # -----------------------------------------
            # Visualize 3D landmark validity
            # Green = valid depth
            # Red   = invalid depth
            # -----------------------------------------

            for j, landmark in enumerate(
                landmarks.landmark
            ):

                if not np.isfinite(
                    [landmark.x, landmark.y]
                ).all():
                    continue

                u = int(landmark.x * width)
                v = int(landmark.y * height)

                if not (
                    0 <= u < width
                    and 0 <= v < height
                ):
                    continue

                if hand.landmark_valid[j]:

                    color = (0, 255, 0)

                else:

                    color = (0, 0, 255)

                cv2.circle(
                    display,
                    (u, v),
                    5,
                    color,
                    -1
                )

            valid_count = sum(hand.landmark_valid)

            total_valid += valid_count

            # -----------------------------------------
            # Wrist pixel for annotation
            # -----------------------------------------

            wrist = landmarks.landmark[0]

            if not np.isfinite(
                [wrist.x, wrist.y]
            ).all():
                continue

            u = int(wrist.x * width)
            v = int(wrist.y * height)

            u = max(5, min(width - 300, u))
            v = max(75, min(height - 65, v))

            label = (
                f'{hand.handedness} '
                f'({hand.handedness_confidence:.2f}) '
                f'| {valid_count}/21'
            )

            cv2.putText(
                display,
                label,
                (u, v - 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2
            )

            # -----------------------------------------
            # Display metric palm coordinates
            # -----------------------------------------

            if hand.palm_valid:

                x = hand.palm_center.x
                y = hand.palm_center.y
                z = hand.palm_center.z

                coordinates = (
                    f'X:{x:.3f} '
                    f'Y:{y:.3f} '
                    f'Z:{z:.3f} m'
                )

                text_color = (0, 255, 0)

            else:

                coordinates = 'Palm depth invalid'

                text_color = (0, 0, 255)

            cv2.putText(
                display,
                coordinates,
                (u, v + 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                text_color,
                2
            )

        # ---------------------------------------------
        # Global debug information
        # ---------------------------------------------

        num_hands = len(hands)

        status = (
            f'Hands: {num_hands} | '
            f'Valid 3D: {total_valid}/{21 * num_hands} | '
            f'Inference: {inference_ms:.1f} ms'
        )

        cv2.putText(
            display,
            status,
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 0),
            2
        )

        cv2.putText(
            display,
            'CAMERA FRAME | Units: metres',
            (15, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2
        )

        debug_msg = self.bridge.cv2_to_imgmsg(
            display,
            encoding='bgr8'
        )

        debug_msg.header = header

        self.debug_pub.publish(debug_msg)

    # =====================================================
    # PERFORMANCE MONITORING
    # =====================================================

    def report_performance(self):

        elapsed = time.monotonic() - self.last_report

        if elapsed < 5.0:
            return

        if self.frame_count > 0:

            fps = self.frame_count / elapsed

            avg_inference = (
                self.inference_total
                / self.frame_count
            )

            avg_processing = (
                self.processing_total
                / self.frame_count
            )

            avg_hands = (
                self.hand_count
                / self.frame_count
            )

            if self.total_landmark_count > 0:

                validity_percentage = (
                    100.0
                    * self.valid_landmark_count
                    / self.total_landmark_count
                )

                validity_text = (
                    f'{validity_percentage:.1f}%'
                )

            else:

                validity_text = 'N/A (no hands)'

            self.get_logger().info(
                f'Processed: {fps:.1f} FPS | '
                f'Inference avg: {avg_inference:.1f} ms | '
                f'Inference max: {self.inference_max:.1f} ms | '
                f'Processing avg: {avg_processing:.1f} ms | '
                f'Processing max: {self.processing_max:.1f} ms | '
                f'Hands/frame: {avg_hands:.2f} | '
                f'Valid 3D: {validity_text} | '
                f'Failed: {self.failed_frames}'
            )

        else:

            self.get_logger().warning(
                f'No successfully processed observations | '
                f'Failed: {self.failed_frames}'
            )

        # Reset counters for the next reporting interval.
        self.frame_count = 0
        self.hand_count = 0

        self.inference_total = 0.0
        self.inference_max = 0.0

        self.processing_total = 0.0
        self.processing_max = 0.0

        self.valid_landmark_count = 0
        self.total_landmark_count = 0

        self.failed_frames = 0

        self.last_report = time.monotonic()

    # =====================================================
    # CLEANUP
    # =====================================================

    def destroy_node(self):

        self.tracker.close()

        return super().destroy_node()


# =========================================================
# MAIN
# =========================================================

def main(args=None):

    rclpy.init(args=args)

    node = HandTrackingNode()

    try:

        rclpy.spin(node)

    except (KeyboardInterrupt, ExternalShutdownException):

        pass

    finally:

        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
