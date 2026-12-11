# CASCADE — Human perception and hand tracking

**Collaborative Anticipatory Stacking with Collision-Aware Dynamic Execution**  
Franka Emika Panda | Intel RealSense D455 | ROS 2 Humble | Ubuntu 22.04 | Docker

Development branch: `development`. The stable `main` branch and original real-hardware launch must remain unchanged. This README documents the tested earlier pipeline and the new tracking update, whose ROS/hardware integration remains to be tested locally.

## 1. Pipeline

```text
D455 -> camera_publisher -> RGB + aligned depth + CameraInfo
      -> hand_tracking_node (MediaPipe, metric deprojection)
      -> /cascade/perception/hands/camera_frame
      -> hand_transform_node (static TF, association, Kalman velocity)
         |-> /cascade/perception/hands/robot_frame (MEASURED hands only)
         |-> /cascade/perception/hands/tracking_status (track diagnostics)
      -> hand_visualization_node -> MarkerArray -> RViz
```

The camera is owned exclusively by `camera_publisher`. Default image size is 1280 x 720 at 30 FPS. RGB is BGR8, aligned depth is 32FC1 in metres with invalid pixels set to NaN. CameraInfo carries the D455's native inverse Brown-Conrady distortion model. Exact ROS message timestamp matching is used, not a guarantee of simultaneous sensor exposure.

## 2. Apply the tracking update (first time only)

On the **host**, download and extract `cascade_tracking_update.zip` into `~/Downloads`. This directory includes the installer, source files, this README and tests. The installer defaults to dry run, requires the `development` branch, checks the existing package entry points, modifies only the named package files, and backs up overwritten files outside the repository. It does not commit or push anything. Stop the old pipeline first. Review and save any local changes before applying.

```bash
cd ~/cascade/panda_ros2
git status --short
git branch --show-current
python3 ~/Downloads/cascade_tracking_update/apply_update.py "$PWD"
# Inspect the proposed file changes before applying:
python3 ~/Downloads/cascade_tracking_update/apply_update.py "$PWD" --apply
git status --short
git diff --stat
```

The installer leaves `camera_publisher.py`, `hand_tracking_node.py`, the existing manipulation packages, Docker and original Franka hardware configuration unchanged. It adds two messages, updates CMake/package dependencies, replaces the transform and visualization nodes, and adds a launch file. The four existing `setup.py` entry points must be present. The installer may stop if your local files differ from the expected structure; do not force it through a failed preflight. The package paths are relative to the host repository root, which is bind-mounted as `~/cascade_ws/src` inside Docker.

Inside Docker, build the new interfaces and nodes:

```bash
cd ~/cascade_ws
source /opt/ros/humble/setup.bash
source install/setup.bash
colcon build --symlink-install --packages-select cascade_interfaces cascade_perception cascade_bringup
source install/setup.bash
ros2 interface package cascade_interfaces
ros2 pkg executables cascade_perception
ros2 launch cascade_bringup perception.launch.py --show-args
```

Expected interface list: HandState, HandStateArray, SafetyState, HandTrackStatus, HandTrackStatusArray. The existing four perception executables are unchanged.

Run synthetic association tests:

```bash
cd ~/cascade_ws/src/cascade_perception
PYTHONPATH="$PWD:$PYTHONPATH" python3 test/test_tracking_utils.py
```

Seven deterministic tests cover detection order, short occlusion/reacquisition, lost-state latching, ambiguous matching, invalid depth/timestamps, constant velocity convergence and stale-track retirement. These tests do not verify ROS integration or real-world accuracy.

## 3. Clean startup (before each session)

Stop previous CASCADE nodes and fake MoveIt with Ctrl+C in their own terminals. Check any remaining processes using:

```bash
ps -eo pid,args | grep -E '[c]amera_publisher|[h]and_tracking_node|[h]and_transform_node|[h]and_visualization_node|[s]tatic_transform_publisher|[m]oveit_fake.launch.py'
ros2 node list
```

If a known CASCADE process remains, stop its specific PID with `kill -INT <PID>` after confirming it belongs to this session. Do not kill unrelated ROS processes or blindly stop physical robot controllers. If the ROS CLI graph is stale, `ros2 daemon stop` then `ros2 daemon start` refreshes discovery; it does not stop nodes. Keep the physical robot stationary and use fake hardware only.

## 4. Recommended: one-command bringup

In a container terminal:

```bash
cd ~/cascade_ws
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 launch cascade_bringup perception.launch.py
```

This starts exactly one of each perception process and includes `moveit_fake.launch.py` by default. Do not also start the six manual processes. Use Ctrl+C in the launch terminal to stop the launched session.

Other examples (run separately, not simultaneously):

```bash
# Perception only, without fake MoveIt/RViz
ros2 launch cascade_bringup perception.launch.py with_fake_robot:=false

# Test lightweight MediaPipe
ros2 launch cascade_bringup perception.launch.py model_complexity:=0

# Benchmark without 2D debug rendering
ros2 launch cascade_bringup perception.launch.py publish_debug_image:=false

# Experimental partial-occlusion tuning
ros2 launch cascade_bringup perception.launch.py model_complexity:=1 detection_confidence:=0.5 tracking_confidence:=0.7
```

Launch arguments are startup settings, not live parameter updates. Complexity 1 improved close-hand detection in the user's test, but full overlap still hides a hand. The launch file reduces duplicate startup mistakes but cannot prevent a second manually launched process. It deliberately never starts real hardware.

## 5. Manual six-terminal startup (alternative / debugging)

Use this only when the centralized launch is **not running**. Each command is executed in a separate Docker terminal, in this order.

### Terminal 1 — Fake Panda, MoveIt, RViz

```bash
cd ~/cascade_ws
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 launch franka_moveit_config moveit_fake.launch.py
```

### Terminal 2 — RealSense

```bash
cd ~/cascade_ws
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 run cascade_perception camera_publisher
```

### Terminal 3 — Static camera calibration

```bash
cd ~/cascade_ws
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 run tf2_ros static_transform_publisher \
  --x 0.423591640073 --y 0.071138108720 --z 1.190968139821 \
  --qx 0.689868232625 --qy 0.723877726229 \
  --qz 0.009039060238 --qw 0.001074464740 \
  --frame-id panda_link0 \
  --child-frame-id cascade_camera_color_optical_frame
```

This is the existing Tic-Tac-Toe calibration, reused because camera mounting is unchanged. Its rotation is orthonormal; absolute physical 3D accuracy has not been verified. Do not broadcast a duplicate TF. Revalidate after any camera movement.

### Terminal 4 — MediaPipe and metric reconstruction

```bash
cd ~/cascade_ws
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 run cascade_perception hand_tracking_node --ros-args \
  -p model_complexity:=1 -p detection_confidence:=0.6 -p tracking_confidence:=0.6
```

### Terminal 5 — Transform, track IDs, velocity and occlusion

```bash
cd ~/cascade_ws
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 run cascade_perception hand_transform_node
```

### Terminal 6 — RViz markers

```bash
cd ~/cascade_ws
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 run cascade_perception hand_visualization_node
```

Only Terminal 4 starts `hand_tracking_node`. Only Terminal 6 starts `hand_visualization_node`.

## 6. Configure and check RViz

Set Global Options > Fixed Frame to `panda_link0`. Add a MarkerArray display, set Topic to `/cascade/perception/hands/markers`, Reliability to Reliable if required. The default `visualization_marker_array` topic is not the CASCADE topic. Save your RViz config separately (File > Save Config As); the new launch includes the existing fake MoveIt launch and does not overwrite its RViz configuration.

Measured hands: coloured joint spheres, lines, yellow palm, white ID and speed label. Colours follow IDs (palette repeats every four IDs); grey denotes an unassociated measured hand. Amber translucent sphere and PREDICTED label indicate short occlusion; no synthetic skeleton is created. Markers disappear when no longer applicable and have a 300 ms display lifetime. Display lifetime is not a safety watchdog.

## 7. Verification commands

In a seventh terminal for the manual startup, or a second terminal for the centralized launch:

```bash
cd ~/cascade_ws
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 node list | sort | uniq -c
ros2 topic list | grep cascade
ros2 topic info /cascade/perception/hands/camera_frame
ros2 topic info /cascade/perception/hands/robot_frame
ros2 topic info /cascade/perception/hands/tracking_status
ros2 topic info /cascade/perception/hands/markers
```

Exactly one publisher per hand topic and one instance of each named perception node are expected. The marker publisher emits two marker arrays per observation (measured and status), so its reported rate need not equal the hand-frame rate.

```bash
ros2 topic echo /cascade/perception/hands/robot_frame --qos-reliability best_effort --once | grep -E -A 4 'tracking_id:|palm_center:|palm_velocity:|velocity_valid:'
ros2 topic echo /cascade/perception/hands/tracking_status --qos-reliability best_effort --once
ros2 topic hz /cascade/perception/hands/robot_frame
```

Optional RGB debug window:

```bash
ros2 run rqt_image_view rqt_image_view
# Select /cascade/perception/hands/debug_image
```

## 8. Tracking design and topic semantics

| Parameter | Initial value |
| --- | --- |
| Maximum measured hands | 2 |
| Maximum active tracks, including occluded | 2 |
| Association gate | 0.22 m |
| Reacquisition gate (confident same handedness, missed track) | 0.40 m |
| Ambiguity margin | 0.015 m cost difference |
| Handedness mismatch penalty | 0.06 m when both confidences >= 0.75 |
| Identity retention (`lost_timeout`) | 3.0 s |
| Maximum position prediction (`prediction_timeout`) | 0.30 s |
| Max continuous velocity measurement gap | 0.15 s |
| Measurement noise std | 0.02 m |
| Model acceleration std | 3.0 m/s^2 |
| Missing-input diagnostic timeout | 0.25 s |

Global one-to-one assignment enumerates at most 9 possibilities for two detections and two tracks. New IDs are withheld while an existing track is unmatched. After 300 ms, reacquisition uses the last filtered position instead of extrapolation. It uses predicted palm proximity with a soft handedness penalty. Near-equivalent assignments are withheld, rather than forcing ambiguous identities. A per-axis constant-velocity Kalman filter uses actual observation timestamps; its covariance is a model estimate, not a bound on actual error. No extra processing threads or external tracker dependencies are introduced. The filter does not change measured landmark positions.

`robot_frame`: existing HandStateArray; positive IDs are persistent within a session, zero means unassociated. Velocity becomes valid after a consecutive accepted measurement update, and is invalidated upon reacquisition after occlusion or excessive measurement gap. A valid observation can contain zero hands or invalid individual landmarks; it never establishes workspace clearance.

`tracking_status`: new HandTrackStatusArray; same acquisition header; `observation_valid`, `input_stale`, `tracking_uncertain`, `unresolved_loss` and a list of statuses. State constants are UNKNOWN=0, VISIBLE=1, OCCLUDED=2, LOST=3. An OCCLUDED track may be retained with no valid prediction. A predicted palm is valid only for short occlusion and never appears in the measured hand array. Ambiguous detections get ID zero and no velocity. A lost track retains a diagnostic record (up to 16 retired IDs); new detections may get new IDs. `unresolved_loss` remains latched until tracker restart, including after ordinary disappearance; it is intentionally conservative and is not a clearance or safety reset mechanism. Restart clears diagnostic history, not any physical hazard. No exit recognition has been implemented. Duplicate/nonmonotonic timestamps are rejected; restart after an actual clock reset. A missing-input diagnostic publishes invalid observations using the last input header, not a fabricated acquisition time. A downstream supervisor must have its own freshness watchdog; this node's watchdog is not a safety-rated mechanism.

## 9. Acceptance tests with physical robot stationary

1. Show both separated hands. Check that IDs are distinct and colours stable.
2. Alternate which hand enters first and move them around; check order changes do not swap IDs.
3. Briefly cross or overlap hands. Measured hand count can drop. Look for OCCLUDED status and an amber prediction where possible; no second measured hand is fabricated. Separate after 0.5, 1 and 2 seconds and check identity recovery when association is unambiguous.
4. Keep one hand hidden longer than 300 ms. Check OCCLUDED with prediction_valid=false while its ID is retained. After more than 3 seconds without a measurement, check LOST, no predicted palm and sticky unresolved_loss. Reappearance may receive a different ID.
5. Move slowly along a known axis. Verify estimated velocity direction; stop and verify it trends towards zero. Use a measured distance/time to assess numerical accuracy.
6. Stop the camera or hand tracker. Check input_stale/invalid observation; markers must expire. Restore it and retest. Do not command the physical robot.
7. Benchmark with zero, one and two hands and with debug rendering on/off.

```bash
python3 ~/cascade_ws/src/tools/benchmark_hand_tracking.py --seconds 30
```

The optional diagnostic subscriber reports valid robot-frame rate, interarrival intervals, header-to-subscriber age and matched topic-arrival deltas. It adds subscriber overhead; stop it after testing. Header age is not a verified acquisition-to-output latency when the camera publisher falls back to receipt timestamps or clocks differ. Topic-arrival deltas include diagnostic scheduling effects. No hard real-time guarantee is implied.

For quantitative calibration verification, use independently surveyed reference points in robot coordinates across the workspace and at multiple heights (not just a single plane). Compare measured 3D points to ground truth, record residuals/RMSE/max error, and repeat after changing the mount. A hand landmark alone is not a precise calibration target. No numeric accuracy or latency acceptance claim should be made without these measurements.

## 10. Known limitations and next phase

One overhead RGB-D camera cannot see an entirely occluded hand, nor does hand-only tracking cover the whole human body. Partial overlap may improve with MediaPipe complexity 1, but complete overlap cannot be reliably resolved. A short prediction is not a measured hand, and uncertainty can grow quickly. Depth registration may introduce geometric error, especially at occlusion boundaries. The calibration and absolute accuracy are still to be validated. This is an experimental, non-safety-rated perception pipeline; do not use it as the sole protective system for physical human–robot collaboration. Phase 3 must be tested on fake hardware, conservatively handle stale/invalid/uncertain observations, and separately validate appropriate protective systems and stopping behaviour before physical human proximity.

Earlier measured performance (complexity 0, before this update): camera publisher ~29.4 FPS; ROS RGB/depth subscriber ~27.4 Hz; reconstructed single-hand landmark validity 98.9–99.8%, two-hand interval ~96.8%; processing average ~27–29 ms with hands. These are historical observations, not guarantees for the new tracker or complexity 1. Landmark validity is not position accuracy.

After local acceptance tests pass, review changes and commit to `development`:

```bash
cd ~/cascade/panda_ros2
git status
git diff --stat
git add cascade_interfaces cascade_perception cascade_bringup README_PERCEPTION.md tools/benchmark_hand_tracking.py
git diff --cached --stat
git commit -m "Add persistent hand tracking, occlusion diagnostics and centralized perception bringup"
git push origin development
```

Do not merge into main until the integration has been reviewed.
