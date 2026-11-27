
#!/usr/bin/env python3
"""
Select a new pixel ROI for ttt_camera_node.py using the RealSense color camera.

Controls:
  Left-click  : add a workspace corner/point
  Right-click : undo last point
  c           : clear points
  s           : calculate and print ROI constants from selected points
  q / Esc     : quit

Click at least two points; for a rectangular workspace, click the outer corners.
The script reports pixel coordinates only. It does not move the robot.
"""

import cv2
import numpy as np
import pyrealsense2 as rs

WIDTH, HEIGHT, FPS = 1280, 720, 30
WINDOW = "Select ROI points | left=add right=undo c=clear s=calculate q=quit"

selected_points = []
latest_image = None
last_roi = None


def on_mouse(event, x, y, flags, userdata):
    global selected_points
    if event == cv2.EVENT_LBUTTONDOWN:
        selected_points.append((int(x), int(y)))
        print(f"Selected point {len(selected_points)}: x={x}, y={y}")
    elif event == cv2.EVENT_RBUTTONDOWN:
        if selected_points:
            removed = selected_points.pop()
            print(f"Removed point: x={removed[0]}, y={removed[1]}")


def calculate_roi(points):
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    # OpenCV ROI slicing uses [min:max], so max values are exclusive.
    x_min = max(0, min(xs))
    x_max = min(WIDTH, max(xs) + 1)
    y_min = max(0, min(ys))
    y_max = min(HEIGHT, max(ys) + 1)
    return x_min, x_max, y_min, y_max


def main():
    global latest_image, last_roi, selected_points

    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, WIDTH, HEIGHT, rs.format.bgr8, FPS)

    try:
        pipeline.start(config)
        for _ in range(10):
            pipeline.wait_for_frames()

        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(WINDOW, on_mouse)

        print("\nClick the outermost workspace points you want included.")
        print("For a rectangle, click its opposite corners (or all four corners).")
        print("Press 's' to calculate ROI constants; 'q' to quit.\n")

        while True:
            frames = pipeline.wait_for_frames()
            color_frame = frames.get_color_frame()
            if not color_frame:
                continue

            latest_image = np.asanyarray(color_frame.get_data())
            display = latest_image.copy()

            if selected_points:
                for i, (x, y) in enumerate(selected_points, start=1):
                    cv2.circle(display, (x, y), 6, (0, 0, 255), -1)
                    cv2.putText(display, str(i), (x + 8, y - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)

                if len(selected_points) >= 2:
                    x1, x2, y1, y2 = calculate_roi(selected_points)
                    cv2.rectangle(display, (x1, y1), (x2 - 1, y2 - 1), (0, 255, 0), 2)

            cv2.putText(display, f"Selected points: {len(selected_points)}",
                        (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.imshow(WINDOW, display)
            key = cv2.waitKey(1) & 0xFF

            if key == ord('c'):
                selected_points.clear()
                last_roi = None
                print("Cleared selected points.")
            elif key == ord('s'):
                if len(selected_points) < 2:
                    print("Select at least two points first.")
                    continue
                last_roi = calculate_roi(selected_points)
                x_min, x_max, y_min, y_max = last_roi
                print("\nUse these values in ttt_camera_node.py:")
                print(f"ROI_X_MIN = {x_min}")
                print(f"ROI_X_MAX = {x_max}")
                print(f"ROI_Y_MIN = {y_min}")
                print(f"ROI_Y_MAX = {y_max}")
                print("\nCheck the green rectangle includes the full area you want to detect.\n")
            elif key in (ord('q'), 27):
                break

    finally:
        pipeline.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
