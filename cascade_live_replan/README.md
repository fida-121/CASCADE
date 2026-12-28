# CASCADE live replanning

This ROS 2 Humble package augments CASCADE's installed Franka MoveIt launch. It uses
MoveIt's combined MoveGroup action to keep the planning scene monitor and the
ros2_control trajectory within one execution path. MoveIt invalidates the remaining
trajectory on a scene change and stops its controller goal. The supervisor owns
the retry policy and cancels its own MoveGroup goal on disarm, stale inputs, a
clearance interlock trip or transition into a slower zone.

A retry starts from MoveIt's latest measured state after a terminal MoveGroup
result and a window of fresh, near-zero Panda joint velocities. It targets the
same joint goal. An ordinary path blockage can be bypassed while the obstacle
is present. A blocked goal waits and retries. A stale input disarms the test.
A cancellation timeout or unexpected controller failure latches a fault for
operator inspection.

For mock runs, `EXECUTING` means fresh joint feedback shows motion from the
dispatch pose. Humble's combined MoveGroup action does not send a feedback
event when execution starts. The supervisor uses `execution_timeout_s` for
the combined planning and execution request after acceptance, and retains
the shorter planning watchdog for plan-only runs.

The initial field test is plan-only with the real camera and real joint
feedback. The mock motion launch checks ROS domain 42, localhost isolation and a
reported active mock hardware component for all seven Panda joints. The real
plan-only launch disables MoveIt trajectory execution and omits the legacy
Cartesian and pick/place application nodes. Use the lab's normal motion
inhibition during real plan-only commissioning.

## Build

From the CASCADE Humble container, extract the package under
`~/cascade_ws/src/cascade_live_replan`. It reuses the existing installed
`cascade_obstacle_pipeline`, `cascade_bringup` and `franka_moveit_config`.

```bash
cd ~/cascade_ws
source /opt/ros/humble/setup.bash
source install/setup.bash
colcon build --symlink-install --packages-select cascade_live_replan
source install/setup.bash
```

If the underlay lacks CHOMP, OMPL, or MoveIt perception, install the matching
Humble packages via your CASCADE image dependency process. Check that
`moveit_planners_chomp`, `moveit_planners_ompl` and `moveit_ros_perception`
resolve with `ros2 pkg prefix`.

Copy `src/cascade_live_replan/config/speed_zones.yaml` to a writable config
and fill in `target_joints` with seven known, valid positions in radians, in
Panda joint 1–7 order. Inspect the intended start and goal using RViz Plan
before attempting execution. The packaged sample intentionally supplies no
usable goal. Zone defaults are commissioning examples. The end-effector's
base-frame X selects the zone, with separate entry and exit boundaries.
The request sets both scaling factors, and the configured MoveIt adapter
time-parameterizes the final path. Crossing into the slow region interrupts a
normal-speed mock request and triggers a new plan at the slower limits.

## Test 1 · Mock Panda, repeatable injected map

Use separate terminals in the same CASCADE container. Stop any other CASCADE
launch sharing domain 42. In each terminal use the same environment.

```bash
cd ~/cascade_ws
source install/setup.bash
export ROS_DOMAIN_ID=42 ROS_LOCALHOST_ONLY=1
```

1. Start the synthetic OctoMap publisher in terminal 1.

   ```bash
   ros2 run cascade_live_replan octomap_fixture
   ```

2. Start MoveIt and the supervisor in terminal 2. Substitute your saved zone file.

   ```bash
   ros2 launch cascade_live_replan live_replan.launch.py mode:=fake_execute \
     map_source:=external octomap_topic:=/cascade/replan/test_octomap \
     zones_file:="$HOME/cascade-replan-zones.yaml"
   ```

3. In terminal 3 verify that the hardware component reports
   `fake_components/GenericSystem` or `mock_components/GenericSystem`.
   The existing CASCADE fake Panda was previously configured to claim the
   effort interfaces and stayed stationary. Configure the mock position
   controller for this test. Run these commands only in the isolated mock session.

   ```bash
   ros2 control list_hardware_components
   SHARE="$(ros2 pkg prefix --share cascade_live_replan)"
   ros2 run controller_manager spawner cascade_fake_arm_controller --inactive \
     -t joint_trajectory_controller/JointTrajectoryController \
     -p "$SHARE/config/fake_position_controller.yaml"
   ros2 control switch_controllers --deactivate panda_arm_controller \
     --activate cascade_fake_arm_controller --strict
   ros2 control list_controllers
   ros2 action info /cascade_fake_arm_controller/follow_joint_trajectory
   ```

   If the mock position controller is already active, skip spawning and
   switching. Check that MoveIt names it as the trajectory action client.
   The supervisor sends moves through MoveIt and does not send parallel
   controller goals.

4. In RViz2 use the **MotionPlanning** display. Enable **Scene Geometry →
   Show Scene Geometry** and the **Planned Path** display. Confirm the
   configured topics are `/monitored_planning_scene` and
   `/display_planned_path`. Use **Plan** to preview the baseline route.
   Keep RViz execution controls idle during supervisor tests so the
   supervisor is the only client starting motions.

   Verify MoveIt contains an OctoMap. The component mask 32 requests OCTOMAP.

   ```bash
   ros2 service call /get_planning_scene moveit_msgs/srv/GetPlanningScene \
     '{components: {components: 32}}'
   ros2 param get /move_group planning_pipelines
   ros2 param get /move_group default_planning_pipeline
   ```

   Look for `world.octomap.octomap.id: OcTree`, nonempty data, and
   the expected resolution and frame. For a raw scene check,
   use `ros2 topic echo /monitored_planning_scene --field world.octomap --full-length`
   and inspect a geometry update. State-only diffs may omit the map.

5. Watch `ros2 topic echo /cascade_replanner/status` and, in a separate
   terminal, the controller's action status. Enable the supervisor and start
   a baseline run, then repeat from the same start pose for each obstacle test.

   ```bash
   ros2 topic echo /cascade_fake_arm_controller/follow_joint_trajectory/_action/status
   ```

   ```bash
   ros2 service call /cascade_replanner/enable std_srvs/srv/SetBool '{data: true}'
   ros2 service call /cascade_replanner/start std_srvs/srv/Trigger '{}'
   ```

6. During the mock motion, set a test box on a **future** part of the swept
   path while leaving space to detour. Keep the obstacle away from the current
   robot pose and the target. Replace the first three example numbers with the
   center from your RViz scene. Each group is `cx, cy, cz, dx, dy, dz` in metres.

   ```bash
   ros2 param set /cascade_octomap_fixture boxes '[0.45, 0.0, 0.35, 0.10, 0.12, 0.12]'
   ```

   Pass when the original trajectory terminates, measured joint velocities
   settle, a new trajectory takes a different route, and the mock Panda
   reaches the same goal while occupied voxels remain visible. A motion that
   completes the original path means this box did not invalidate the tested
   path or was inserted too late.

7. For **blocked and clear**, put an obstacle at the goal's swept link pose
   while the arm is still clear of it. Expect **STOPPING → WAITING →
   REPLANNING** and no new executing goal while that target is blocked.
   Clear the map and verify the new plan reaches the original target.

   ```bash
   ros2 service call /cascade_octomap_fixture/clear std_srvs/srv/Trigger '{}'
   ```

   Separately stop the map publisher or call the disable service during mock
   motion. Check that the goal terminates, the robot settles and no goal
   restarts automatically when inputs recover. Record map arrival, action
   status and `/joint_states` together when measuring detection-to-stop time.

   ```bash
   ros2 service call /cascade_replanner/enable std_srvs/srv/SetBool '{data: false}'
   ```

The named fixture topic is the only mock launch path that omits the existing
CASCADE clearance-preview gate. Other mock map sources require current CLEAR
updates on `/cascade/avoidance/preview/status` from your existing perception
and avoidance pipeline.

## Camera-backed mock test with filtered spheres

Use this mode to include only CASCADE's filtered foreground sphere volumes in
the MoveIt OctoMap. Keep the Panda on mock hardware and the camera in its
calibrated position. Run the commands in the same domain-42 environment as
Test 1. Stop the previous MoveIt launch and synthetic fixture. If the camera is
already running in this ROS domain, add `start_camera:=false`.

```bash
ros2 launch cascade_live_replan live_replan.launch.py mode:=fake_execute \
  map_source:=spheres pipeline:=ompl_chomp zones_file:="$HOME/cascade-replan-zones.yaml"
```

Start the existing obstacle-only launch in a separate terminal if it is not
running. Use your calibrated ROI and metric workspace arguments if you
normally override the defaults. Keep the existing distance and clearance
preview nodes running for motion tests.

```bash
ros2 launch cascade_obstacle_pipeline obstacle_pipeline.launch.py
```

With the table empty and the mock arm idle, capture the reference frame:

```bash
ros2 service call /cascade/perception/obstacles/capture_reference std_srvs/srv/Trigger '{}'
```

After reference capture, place a cube in the configured region. Check that its
sphere preview and occupied voxels coincide in RViz. Remove the cube and check
that those voxels disappear when the sphere pipeline reports a new valid
observation. The map is rebuilt from each matched sphere snapshot and valid
status, so there is no ray clearing from sphere centroids. A missing or invalid
update stops map refresh; the mock supervisor's input freshness and clearance
gates still apply. An empty valid sphere snapshot contains no occupied voxels,
and the independent preview may still report HOLD if clearance is unknown.

The sphere map omits surfaces rejected by the foreground filters, including
the table if it is part of the background reference. If your planned path must
treat the table as a collision surface, include an explicit table collision
object alongside the sphere map. The hardware map acceptance procedure below
uses plan-only mode. In a separate terminal, verify the occupancy stream:

```bash
timeout 8s ros2 topic echo /cascade/replan/sphere_octomap \
  --once --qos-reliability best_effort --field header
timeout 8s ros2 service call /get_planning_scene moveit_msgs/srv/GetPlanningScene \
  '{components: {components: 32}}'
```

## Test 2 · Real Panda, plan only

With the lab's motion inhibition enabled, use the current real robot domain
and the lab-approved robot IP. Stop any other launch owning the same camera,
controller manager or MoveIt namespace. Place a fixed obstacle before enabling
planning. Use the same inspect, enable and start services as above.

```bash
export ROS_DOMAIN_ID=43 ROS_LOCALHOST_ONLY=1
ros2 launch cascade_live_replan live_replan.launch.py mode:=real_plan_only \
  robot_ip:=YOUR_PANDA_IP map_source:=spheres pipeline:=ompl_chomp \
  zones_file:="$HOME/cascade-replan-real-zones.yaml"
```

Start the same obstacle-only launch and capture an empty-table reference on
domain 43. Check the existing `panda_arm_controller` and live joint feedback
with `ros2 control list_controllers` and `ros2 topic echo /joint_states --once`.
Use RViz **Plan** to compare the original route with a route around a fixed
cube. The plan-only launch does not dispatch a physical trajectory.

The depth mode uses the raw, color-aligned depth image and camera intrinsics to
produce an optical-frame mapping cloud. It retains background depth returns
for OctoMap ray clearing. Compare empty scene, fixed obstacle and obstacle
removed in RViz. A fresh camera stream and scene receipt indicate pipeline
liveness. They do not prove that an occluded area was observed. If you already
have a continuously updated Octomap publisher, use `map_source:=external
octomap_topic:=/your/topic`. That topic must publish fresh `OcTree` snapshots
in `panda_link0` and replace cleared occupancy. If another process owns it or
the depth camera, add `start_camera:=false` as appropriate.

Confirm `ros2 param get /move_group allow_trajectory_execution` reports false.
If CHOMP rejects the start state, resolve the live gripper joint feedback
mismatch before using plan-only results to evaluate the planner. Keep the
loaded robot joint limits.

## Supervised physical controller cancellation test

Use this separate launch after the hardware plan-only check. The lab operator
chooses a short, previously verified path in a clear workcell and keeps the
independent physical stop available. Keep everyone outside the workspace and
do not introduce a moving obstacle during this test.

```bash
export ROS_DOMAIN_ID=43 ROS_LOCALHOST_ONLY=1
ros2 launch cascade_live_replan live_replan.launch.py mode:=real_controller_test \
  robot_ip:=YOUR_PANDA_IP map_source:=spheres pipeline:=ompl_chomp
```

This mode enables RViz trajectory execution through the existing Panda
controller and leaves the CASCADE replanner unstarted. Confirm the controller
and its action server are active. Start the stop-test recorder and the
cancel-only tool on the same ROS domain. Plan the verified motion in RViz,
review it, and use **Execute** once. Press Enter in the cancel tool as soon as
it reports the executing goal. Check that the recorder sees a canceled
terminal status for the same goal and fresh joint feedback showing standstill.
This tests cancellation and observed motion after it. It does not validate
camera-triggered stopping or automatic physical replanning.

## Planner comparison and limitations

Run the same snapshot and target with standalone `pipeline:=chomp` and
`pipeline:=ompl_chomp` if CHOMP fails to find a detour. In hybrid mode, choose
**OMPL** in RViz's **Context** tab. The launch exposes only the OMPL pipeline
in this mode, and its CHOMP optimizer adapter uses the OMPL trajectory as a
seed before time parameterization. The standalone CHOMP pipeline is available
in the separate `pipeline:=chomp` launch, which uses spline initialization.
There is no automatic OMPL-only route in hybrid mode.
Inspect MoveIt's pipeline logs and displayed path. For a collision check of
the baseline against the new map, submit joint states sampled along that
baseline to `/check_state_validity` and confirm an invalid one. Repeat for
states along the detour. MoveIt's checks use sampled states. The package does
not promise a continuous collision guarantee or a deadline for replanning.

The distribution includes an RViz procedure for the integrated test. It has
not been compiled or exercised against the lab's actual ROS overlay in the
delivery workspace.
