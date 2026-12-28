# CASCADE Stage 3 — Real-Hardware Runbook (Domain 43)

> **Safety Reminder:** Keep the physical Franka E-stop in hand, verify the workspace is clear during reference capture and arming, and in RViz click **Plan** only (never **Execute** or **Plan & Execute**, which bypass `cascade_replanner`).

---

## Optional: Rebuild After Code/Config Changes

Run only if you modified C++ files (`replanner.cpp`, `sphere_octomap.cpp`) or if `install/` does not use symlinks:

```bash
cd ~/cascade_ws
source /opt/ros/humble/setup.bash
colcon build --symlink-install --packages-select cascade_obstacle_pipeline cascade_live_replan
source ~/cascade_ws/install/setup.bash
```

---

## Terminal 1 — Main Stage 3 Stack

Replace `<YOUR_ROBOT_IP>` with your Panda FCI IP address.

```bash
cd ~/cascade_ws
export ROS_DOMAIN_ID=43
export ROS_LOCALHOST_ONLY=1
source /opt/ros/humble/setup.bash
source ~/cascade_ws/install/setup.bash
ros2 launch cascade_live_replan live_replan.launch.py \
  mode:=real_execute \
  map_source:=spheres \
  robot_ip:=<YOUR_ROBOT_IP> \
  pipeline:=ompl_chomp \
  start_camera:=true \
  start_obstacle_pipeline:=true
```

---

## Terminal 2 — Obstacle Distance Node

Publishes `/cascade/perception/obstacles/minimum_distance_status` for the clearance gate.

```bash
cd ~/cascade_ws
export ROS_DOMAIN_ID=43
export ROS_LOCALHOST_ONLY=1
source /opt/ros/humble/setup.bash
source ~/cascade_ws/install/setup.bash
python3 ~/cascade_ws/src/tools/obstacle_distance_node.py
```

---

## Terminal 3 — Clearance Preview Gate

Runs the `CLEAR` / `SLOW` / `HOLD` state machine (`--allow-empty-clear` allows `0` spheres to transition to `CLEAR` after the 0.5 s dwell).

```bash
cd ~/cascade_ws
export ROS_DOMAIN_ID=43
export ROS_LOCALHOST_ONLY=1
source /opt/ros/humble/setup.bash
source ~/cascade_ws/install/setup.bash
python3 ~/cascade_ws/src/tools/cascade_avoidance_preview.py --allow-empty-clear
```

---

## Terminal 4 — Live Replanner Status Monitor

```bash
cd ~/cascade_ws
export ROS_DOMAIN_ID=43
export ROS_LOCALHOST_ONLY=1
source /opt/ros/humble/setup.bash
source ~/cascade_ws/install/setup.bash
ros2 topic echo /cascade_replanner/status
```

---

## Terminal 5 — Checks, Reference Capture, Arming & Motion Commands

### 1. Export Environment

```bash
cd ~/cascade_ws
export ROS_DOMAIN_ID=43
export ROS_LOCALHOST_ONLY=1
source /opt/ros/humble/setup.bash
source ~/cascade_ws/install/setup.bash
```

### 2. Verify Controllers Are Active

```bash
ros2 control list_controllers
```

### 3. Capture Empty-Scene Depth Reference

Keep the workspace clear and still until all 20 frames finish collecting:

```bash
ros2 service call /cascade/perception/obstacles/capture_reference std_srvs/srv/Trigger "{}"
```

### 4. Set Self-Filter Padding (if `obstacle_pipeline.launch.py` still passes `0.005`)

```bash
ros2 param set /robot_self_filter padding_m 0.035
ros2 param set /robot_self_filter hand_padding_m 0.045
```

Confirm shadow filtering is active:

```bash
timeout 3s ros2 topic echo /cascade/perception/obstacles/self_filter_status --once
```

### 5. Confirm Clearance Is `CLEAR`

```bash
timeout 3s ros2 topic echo /cascade/avoidance/preview/status --once
```

### 6. Arm `cascade_replanner`

```bash
ros2 service call /cascade_replanner/enable std_srvs/srv/SetBool "{data: true}"
```

### 7. Command Motions

* **RViz:** Drag the orange goal marker and click **Plan** only (`cascade_replanner` captures `/display_planned_path` and executes with hold-at-zone + auto-resume).
* **CLI Goals (150 mm above table, `x = 0.36 m` to stay outside the spatial slow zone):**

  **Wide Left (`x = 0.36 m, y = +0.38 m, z_tcp = 0.15 m`):**
  ```bash
  python3 ~/cascade_ws/src/cascade_live_replan/scripts/send_replan_goal.py \
    --target 0.8124 0.2065 0.0 -2.3164 0.0 2.5229 0.7854 --watch
  ```

  **Wide Right (`x = 0.36 m, y = -0.38 m, z_tcp = 0.15 m`):**
  ```bash
  python3 ~/cascade_ws/src/cascade_live_replan/scripts/send_replan_goal.py \
    --target -0.8124 0.2065 0.0 -2.3164 0.0 2.5229 0.7854 --watch
  ```

  **Ready / Home:**
  ```bash
  python3 ~/cascade_ws/src/cascade_live_replan/scripts/send_replan_goal.py \
    --target 0.0 -0.7854 0.0 -2.3562 0.0 1.5708 0.7854 --watch
  ```

---

## Key Stability Configs Applied

* **`cascade_obstacle_pipeline/config/pipeline.yaml`:** `monitoring_pixel_crop_enabled: true`, `cluster_noise_voxel_m: 0.015`, `target_fps: 10.0`, `publish_debug_image: false`.
* **`cascade_live_replan/config/real_speed_zones.yaml`:** `source_timeout_s: 1.5`, `scene_timeout_s: 1.5`.
* **`cascade_live_replan/scripts/map_input.py`:** Freshness window raised from `600_000_000` ns (600 ms) to `1_000_000_000` ns (1.0 s).