#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <control_msgs/action/follow_joint_trajectory.hpp>
#include <controller_manager_msgs/srv/list_hardware_components.hpp>
#include <moveit_msgs/action/move_group.hpp>
#include <moveit_msgs/msg/display_trajectory.hpp>
#include <moveit_msgs/msg/move_it_error_codes.hpp>
#include <moveit_msgs/msg/planning_scene.hpp>
#include <moveit_msgs/srv/get_state_validity.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_action/rclcpp_action.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <std_msgs/msg/float64_multi_array.hpp>
#include <std_msgs/msg/header.hpp>
#include <std_msgs/msg/string.hpp>
#include <std_srvs/srv/set_bool.hpp>
#include <std_srvs/srv/trigger.hpp>
#include <tf2/exceptions.h>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>
#include <trajectory_msgs/msg/joint_trajectory_point.hpp>

using namespace std::chrono_literals;

class Replanner : public rclcpp::Node
{
  using Move = moveit_msgs::action::MoveGroup;
  using Handle = rclcpp_action::ClientGoalHandle<Move>;
  using FollowTraj = control_msgs::action::FollowJointTrajectory;
  using Error = moveit_msgs::msg::MoveItErrorCodes;
  using Validity = moveit_msgs::srv::GetStateValidity;
  using Hardware = controller_manager_msgs::srv::ListHardwareComponents;
  using Clock = std::chrono::steady_clock;
  using Stamp = Clock::time_point;
  enum class Phase {
    Disarmed, Idle, Planning, Executing, Stopping, Waiting, Replanning, Retreating, Fault
  };

public:
  Replanner() : Node("cascade_replanner"), tf_(get_clock()), tf_listener_(tf_)
  {
    execute_mock_ = declare_parameter("execute_mock", false);
    execute_real_ = declare_parameter("execute_real", false);
    if (execute_mock_ && execute_real_) {
      throw std::runtime_error("Cannot enable both execute_mock and execute_real");
    }
    execute_ = execute_mock_ || execute_real_;
    clearance_required_ = declare_parameter("clearance_guard", true);
    if (execute_mock_ && (!env_equals("ROS_DOMAIN_ID", "42") ||
                          !env_equals("ROS_LOCALHOST_ONLY", "1"))) {
      throw std::runtime_error("Mock execution requires isolated ROS domain 42 and localhost only");
    }
    if (execute_real_ && (!env_equals("ROS_DOMAIN_ID", "43") ||
                          !env_equals("ROS_LOCALHOST_ONLY", "1"))) {
      throw std::runtime_error("Real execution requires isolated ROS domain 43 and localhost only");
    }
    if (execute_real_ && !clearance_required_) {
      throw std::runtime_error("Real execution requires clearance_guard:=true");
    }

    pipeline_ = declare_parameter("pipeline_id", std::string("ompl"));
    pipeline_label_ = declare_parameter("pipeline_label", pipeline_);
    target_ = declare_parameter("target_joints", std::vector<double>{0.0});
    home_joints_ = declare_parameter(
        "home_joints",
        std::vector<double>{0.0, -0.7854, 0.0, -2.3562, 0.0, 1.5708, 0.7854});
    max_replan_attempts_ = static_cast<int>(declare_parameter("max_replan_attempts", 2));
    retreat_on_replan_limit_ = declare_parameter("retreat_on_replan_limit", false);
    accept_rviz_plans_ = declare_parameter("accept_rviz_plans", execute_);
    goal_tolerance_rad_ = seconds("goal_tolerance_rad", 0.02);
    slow_x_ = declare_parameter("slow_x_m", 0.40);
    slow_exit_x_ = declare_parameter("slow_exit_x_m", 0.38);
    normal_v_ = declare_parameter("normal_velocity", execute_real_ ? 0.08 : 0.15);
    normal_a_ = declare_parameter("normal_acceleration", execute_real_ ? 0.06 : 0.12);
    slow_v_ = declare_parameter("slow_velocity", execute_real_ ? 0.04 : 0.06);
    slow_a_ = declare_parameter("slow_acceleration", execute_real_ ? 0.03 : 0.05);
    if (execute_real_) {
      // Enforce conservative hard ceiling on physical hardware.
      normal_v_ = std::min(normal_v_, 0.15);
      normal_a_ = std::min(normal_a_, 0.12);
      slow_v_ = std::min(slow_v_, normal_v_);
      slow_a_ = std::min(slow_a_, normal_a_);
    }

    soft_brake_enabled_ = declare_parameter("soft_brake_enabled", execute_real_);
    brake_action_name_ = declare_parameter(
        "brake_action_name",
        std::string("/panda_arm_controller/follow_joint_trajectory"));
    soft_brake_duration_ = seconds("soft_brake_duration_s", 0.30);
    soft_brake_max_step_ = seconds("soft_brake_max_step_rad", 0.08);

    planning_time_ = seconds("planning_time_s", 2.5);
    dispatch_timeout_ = seconds("dispatch_timeout_s", 4.0);
    execution_timeout_ = seconds("execution_timeout_s", 35.0);
    stop_timeout_ = seconds("stop_timeout_s", 4.0);
    retry_interval_ = seconds("retry_interval_s", 0.75);
    source_timeout_ = seconds("source_timeout_s", 0.65);
    scene_timeout_ = seconds("scene_timeout_s", 1.0);
    joint_timeout_ = seconds("joint_timeout_s", 0.30);
    standstill_time_ = seconds("standstill_s", 0.20);
    standstill_velocity_ = seconds("standstill_velocity", 0.01);
    clearance_stamp_timeout_ = seconds("clearance_stamp_timeout_s", 0.80);
    clearance_rx_timeout_ = seconds("clearance_rx_timeout_s", 0.60);
    validity_timeout_ = seconds("validity_timeout_s", 1.0);
    obstacle_replan_wait_ = seconds("obstacle_replan_wait_s", 10.0);
    obstacle_replan_retry_ = seconds("obstacle_replan_retry_s", 3.0);
    detour_planning_time_ = seconds("detour_planning_time_s", 4.0);
    detour_planning_attempts_ = std::max(
        1, static_cast<int>(declare_parameter("detour_planning_attempts", 3)));

    if (!(std::isfinite(slow_x_) && std::isfinite(slow_exit_x_) &&
          slow_exit_x_ < slow_x_ && 0 < slow_v_ && slow_v_ <= normal_v_ &&
          normal_v_ <= 1 && 0 < slow_a_ && slow_a_ <= normal_a_ && normal_a_ <= 1)) {
      throw std::runtime_error("Invalid speed zone configuration");
    }
    if (max_replan_attempts_ < 0) {
      throw std::runtime_error("max_replan_attempts must be non-negative");
    }
    if (home_joints_.size() != joints_.size() ||
        !std::all_of(home_joints_.begin(), home_joints_.end(),
                     [](double q) { return std::isfinite(q); })) {
      throw std::runtime_error("home_joints must contain 7 finite joint angles in radians");
    }
    for (size_t i = 0; i < joints_.size(); ++i) {
      joints_[i] = "panda_joint" + std::to_string(i + 1);
    }

    move_ = rclcpp_action::create_client<Move>(this, "/move_action");
    if (execute_real_ && soft_brake_enabled_) {
      brake_ = rclcpp_action::create_client<FollowTraj>(this, brake_action_name_);
    }
    validity_ = create_client<Validity>("/check_state_validity");
    hardware_ = create_client<Hardware>("/controller_manager/list_hardware_components");
    status_ = create_publisher<std_msgs::msg::String>("~/status", rclcpp::QoS(10).transient_local());
    display_ = create_publisher<moveit_msgs::msg::DisplayTrajectory>("/display_planned_path", 10);

    joints_sub_ = create_subscription<sensor_msgs::msg::JointState>(
        "/joint_states", rclcpp::SensorDataQoS().keep_last(1),
        [this](const sensor_msgs::msg::JointState & msg) { on_joints(msg); });
    target_sub_ = create_subscription<std_msgs::msg::Float64MultiArray>(
        "~/target_joints", 10,
        [this](const std_msgs::msg::Float64MultiArray & msg) { on_target(msg); });
    if (execute_ && accept_rviz_plans_) {
      rviz_plan_sub_ = create_subscription<moveit_msgs::msg::DisplayTrajectory>(
          "/display_planned_path", 5,
          [this](const moveit_msgs::msg::DisplayTrajectory & msg) { on_rviz_plan(msg); });
    }
    source_sub_ = create_subscription<std_msgs::msg::Header>(
        "/cascade/replan/map_source", 10, [this](const std_msgs::msg::Header & msg) {
          if (fresh(msg.stamp, source_timeout_) && rclcpp::Time(msg.stamp) > source_stamp_) {
            source_stamp_ = rclcpp::Time(msg.stamp);
          }
        });
    if (execute_ && clearance_required_) {
      clearance_sub_ = create_subscription<std_msgs::msg::Header>(
          "/cascade/replan/clearance", 10, [this](const std_msgs::msg::Header & msg) {
            clearance_stamp_ = msg.stamp;
            clearance_received_ = Clock::now();
            if (in_flight_ && !detour_active_ && !clearance_ready()) {
              mark_obstacle_hold(true);
              request_stop(true, "clearance HOLD; pausing until CLEAR or detour timeout");
            }
          });
      detour_clearance_sub_ = create_subscription<std_msgs::msg::Header>(
          "/cascade/replan/detour_clearance", 10, [this](const std_msgs::msg::Header & msg) {
            detour_clearance_stamp_ = msg.stamp;
            detour_clearance_received_ = Clock::now();
            if (in_flight_ && detour_active_ && !detour_clearance_ready()) {
              detour_active_ = false;
              mark_obstacle_hold(true);
              request_stop(true, "emergency clearance drop during detour; pausing");
            }
          });
    }
    scene_sub_ = create_subscription<moveit_msgs::msg::PlanningScene>(
        "/monitored_planning_scene", 5, [this](const moveit_msgs::msg::PlanningScene & msg) {
          const auto & map = msg.world.octomap;
          if (!map.octomap.data.empty() && map.octomap.id == "OcTree" &&
              map.header.frame_id == "panda_link0") {
            scene_received_ = Clock::now();
          } else if (!msg.is_diff) {
            scene_received_ = {};
          }
        });

    enable_ = create_service<std_srvs::srv::SetBool>(
        "~/enable", [this](std_srvs::srv::SetBool::Request::SharedPtr req,
                            std_srvs::srv::SetBool::Response::SharedPtr res) {
          if (!req->data) {
            enabled_ = false;
            retreating_ = false;
            replan_attempts_ = 0;
            clear_obstacle_state();
            if (in_flight_) {
              request_stop(false, "operator disabled");
            } else if (phase_ != Phase::Fault) {
              transition(Phase::Disarmed, "operator disabled");
            }
            res->success = true;
            res->message = "Disabled";
            return;
          }
          update_zone();
          if (in_flight_ || phase_ == Phase::Stopping || phase_ == Phase::Fault) {
            res->message = "Goal, stopping or fault outstanding";
          } else if (!inputs_ready()) {
            res->message = "Inputs not ready: " + inputs_diag();
          } else if (!valid_start()) {
            res->message = "MoveIt has not confirmed a collision-free current state";
          } else if (execute_ && (!hardware_verified() || !standstill())) {
            res->message = "Need verified " + std::string(execute_real_ ? "real" : "mock") +
                           " hardware (" + std::to_string(hardware_verified()) +
                           ") and measured standstill (" + std::to_string(standstill()) + ")";
          } else {
            enabled_ = true;
            retreating_ = false;
            replan_attempts_ = 0;
            clear_obstacle_state();
            transition(Phase::Idle, "operator enabled");
            res->success = true;
            res->message = "Enabled. Call start or click Plan in RViz for a new target";
          }
        });

    start_ = create_service<std_srvs::srv::Trigger>(
        "~/start", [this](std_srvs::srv::Trigger::Request::SharedPtr,
                           std_srvs::srv::Trigger::Response::SharedPtr res) {
          update_zone();
          if (!enabled_ || phase_ != Phase::Idle) {
            res->message = "Not ready to start: enabled=" + std::to_string(enabled_) +
                           " valid_start=" + std::to_string(valid_start()) +
                           " " + inputs_diag();
            return;
          }
          if (ready_to_send(false, false)) {
            clear_obstacle_state();
            replan_attempts_ = 0;
            retreating_ = false;
            send(false, false, false);
            res->success = true;
            res->message = "Requested " + pipeline_label_ + " planning to target";
            return;
          }
          if (core_inputs_ready() && (!execute_ || (hardware_verified() && standstill())) &&
              move_->action_server_is_ready() && target_.size() == joints_.size() &&
              std::all_of(target_.begin(), target_.end(), [](double q) { return std::isfinite(q); })) {
            clear_obstacle_state();
            replan_attempts_ = 0;
            retreating_ = false;
            mark_obstacle_hold(!clearance_ready());
            retry_started_ = Clock::now();
            transition(Phase::Waiting, "obstacle present at start; waiting before detour replan");
            res->success = true;
            res->message = "Queued target in WAITING (obstacle present at start)";
            return;
          }
          res->message = "Not ready to start: enabled=" + std::to_string(enabled_) +
                         " valid_start=" + std::to_string(valid_start()) +
                         " " + inputs_diag();
        });

    retreat_ = create_service<std_srvs::srv::Trigger>(
        "~/retreat", [this](std_srvs::srv::Trigger::Request::SharedPtr,
                             std_srvs::srv::Trigger::Response::SharedPtr res) {
          update_zone();
          if (!enabled_ || phase_ == Phase::Fault || phase_ == Phase::Disarmed) {
            res->message = "Supervisor must be enabled and fault-free to retreat";
            return;
          }
          if (at_joints(home_joints_)) {
            res->success = true;
            res->message = "Already at safe home pose";
            return;
          }
          retreating_ = true;
          if (in_flight_) {
            request_stop(true, "operator requested retreat to safe home pose");
            res->success = true;
            res->message = "Stopping active motion before retreating to home";
          } else if (ready_to_send(true)) {
            send(false, true);
            res->success = true;
            res->message = "Retreating to safe home pose";
          } else {
            retry_started_ = Clock::now();
            transition(Phase::Waiting, "retreat queued until inputs and standstill are ready");
            res->success = true;
            res->message = "Retreat queued";
          }
        });

    timer_ = create_wall_timer(50ms, [this] { tick(); });
    const std::string mode_label =
        execute_real_ ? "real execution mode (soft-brake + hold/resume)"
                      : (execute_mock_ ? "mock execution mode" : "plan-only mode");
    transition(Phase::Disarmed, mode_label);
  }

private:
  static constexpr const char * group_ = "panda_manipulator";
  static constexpr std::array<double, 7> kJointMin{
      -2.8773, -1.7428, -2.8773, -3.0518, -2.8773, 0.0025, -2.8773};
  static constexpr std::array<double, 7> kJointMax{
      2.8773, 1.7428, 2.8773, -0.0898, 2.8773, 3.7325, 2.8773};

  static bool env_equals(const char * name, const std::string & expected)
  {
    const char * value = std::getenv(name);
    return value && value == expected;
  }

  double seconds(const std::string & name, double value)
  {
    const double configured = declare_parameter(name, value);
    if (!std::isfinite(configured) || configured <= 0) {
      throw std::runtime_error("Parameter must be finite and positive: " + name);
    }
    return configured;
  }

  static double elapsed(Stamp since)
  {
    return std::chrono::duration<double>(Clock::now() - since).count();
  }

  bool fresh(const builtin_interfaces::msg::Time & stamp, double max_age) const
  {
    const double age = (now() - rclcpp::Time(stamp)).seconds();
    return (stamp.sec != 0 || stamp.nanosec != 0) && age >= 0 && age <= max_age;
  }

  bool at_joints(const std::vector<double> & desired) const
  {
    if (desired.size() != joints_.size() || !fresh(joint_stamp_, joint_timeout_)) {
      return false;
    }
    for (size_t i = 0; i < joints_.size(); ++i) {
      if (std::abs(joint_positions_[i] - desired[i]) > goal_tolerance_rad_) {
        return false;
      }
    }
    return true;
  }

  void on_target(const std_msgs::msg::Float64MultiArray & msg)
  {
    if (msg.data.size() != joints_.size() ||
        !std::all_of(msg.data.begin(), msg.data.end(), [](double q) { return std::isfinite(q); })) {
      RCLCPP_WARN(get_logger(), "Ignored invalid target_joints (expected 7 finite radians)");
      return;
    }
    if (in_flight_ || phase_ == Phase::Stopping || phase_ == Phase::Fault) {
      RCLCPP_WARN(get_logger(), "Ignored target_joints update while motion or fault is active");
      return;
    }
    target_ = msg.data;
    RCLCPP_INFO(get_logger(), "Updated target_joints via ~/target_joints");
  }

  void on_rviz_plan(const moveit_msgs::msg::DisplayTrajectory & msg)
  {
    // Only capture new goals from RViz "Plan" when supervisor is armed and idle,
    // and ignore trajectories published by our own recent execution.
    if (!enabled_ || phase_ != Phase::Idle || in_flight_ ||
        (last_finish_ != Stamp{} && elapsed(last_finish_) < 1.0)) {
      return;
    }
    if (msg.trajectory.empty()) {
      return;
    }
    const auto & jt = msg.trajectory.back().joint_trajectory;
    if (jt.points.empty()) {
      return;
    }
    const auto & last_pt = jt.points.back();
    std::vector<double> rviz_target(joints_.size(), 0.0);
    for (size_t j = 0; j < joints_.size(); ++j) {
      const auto it = std::find(jt.joint_names.begin(), jt.joint_names.end(), joints_[j]);
      if (it == jt.joint_names.end()) {
        return;
      }
      const auto idx = static_cast<size_t>(std::distance(jt.joint_names.begin(), it));
      if (idx >= last_pt.positions.size() || !std::isfinite(last_pt.positions[idx])) {
        return;
      }
      rviz_target[j] = last_pt.positions[idx];
    }
    if (at_joints(rviz_target)) {
      return;
    }
    target_ = rviz_target;
    replan_attempts_ = 0;
    retreating_ = false;
    RCLCPP_INFO(get_logger(), "Captured new target from RViz Plan; executing with hold/resume");
    if (ready_to_send(false)) {
      send(false, false);
    } else {
      retry_started_ = Clock::now();
      transition(Phase::Waiting, "RViz target queued; waiting for CLEAR and standstill");
    }
  }

  void on_joints(const sensor_msgs::msg::JointState & msg)
  {
    if (!fresh(msg.header.stamp, joint_timeout_)) {
      return;
    }
    const double gap = (rclcpp::Time(msg.header.stamp) - rclcpp::Time(joint_stamp_)).seconds();
    if (gap <= 0) {
      return;
    }
    bool has_velocities = true;
    bool stopped = true;
    bool moved = false;
    std::array<double, 7> positions;
    std::array<double, 7> velocities{};
    for (size_t j = 0; j < joints_.size(); ++j) {
      const auto it = std::find(msg.name.begin(), msg.name.end(), joints_[j]);
      const auto i = static_cast<size_t>(std::distance(msg.name.begin(), it));
      if (it == msg.name.end() || i >= msg.position.size() || !std::isfinite(msg.position[i])) {
        return;
      }
      positions[j] = msg.position[i];
      moved = moved || std::abs(positions[j] - goal_start_positions_[j]) > 0.001;
      if (i >= msg.velocity.size() || !std::isfinite(msg.velocity[i])) {
        has_velocities = false;
      } else {
        velocities[j] = msg.velocity[i];
        stopped = stopped && std::abs(velocities[j]) <= standstill_velocity_;
      }
    }
    const auto received = Clock::now();
    if (!has_velocities || !stopped) {
      still_since_ = {};
    } else if (still_since_ == Stamp{} || elapsed(joint_received_) > joint_timeout_) {
      still_since_ = received;
    }
    joint_positions_ = positions;
    joint_velocities_ = velocities;
    has_joint_velocities_ = has_velocities;
    joint_state_ = msg;
    joint_stamp_ = msg.header.stamp;
    joint_received_ = received;
    if (execute_ && in_flight_ && goal_ && moved &&
        (phase_ == Phase::Planning || phase_ == Phase::Replanning)) {
      transition(Phase::Executing,
                 execute_real_ ? "real joint feedback shows motion"
                               : "mock joint feedback shows motion");
    }
  }

  bool standstill() const
  {
    return still_since_ != Stamp{} && elapsed(still_since_) >= standstill_time_ &&
           fresh(joint_stamp_, joint_timeout_) && elapsed(joint_received_) <= joint_timeout_;
  }

  void update_zone()
  {
    zone_valid_ = false;
    try {
      const auto tool = tf_.lookupTransform("panda_link0", "panda_link8", tf2::TimePointZero);
      const auto x = tool.transform.translation.x;
      zone_valid_ = fresh(tool.header.stamp, joint_timeout_) && std::isfinite(x);
      if (zone_valid_) {
        slow_ = x >= (slow_ ? slow_exit_x_ : slow_x_);
      }
    } catch (const tf2::TransformException &) {
      // The next timer tick will try again. Motion is inhibited in the meantime.
    }
  }

  bool joints_ready() const
  {
    return fresh(joint_stamp_, joint_timeout_) && elapsed(joint_received_) <= joint_timeout_;
  }

  bool source_ready() const
  {
    return source_stamp_.nanoseconds() > 0 &&
           fresh(static_cast<builtin_interfaces::msg::Time>(source_stamp_), source_timeout_);
  }

  bool scene_ready() const
  {
    return scene_received_ != Stamp{} && elapsed(scene_received_) <= scene_timeout_;
  }

  // Core sensing/robot health (excluding transient clearance HOLD).
  bool core_inputs_ready() const
  {
    return zone_valid_ && joints_ready() && source_ready() && scene_ready();
  }

  bool inputs_ready() const
  {
    return clearance_ready() && core_inputs_ready();
  }

  std::string inputs_diag() const
  {
    return "clearance=" + std::to_string(clearance_ready()) +
           " zone=" + std::to_string(zone_valid_) +
           " joints=" + std::to_string(joints_ready()) +
           " map_src=" + std::to_string(source_ready()) +
           " scene=" + std::to_string(scene_ready());
  }

  bool clearance_ready() const
  {
    return !execute_ || !clearance_required_ ||
           (fresh(clearance_stamp_, clearance_stamp_timeout_) &&
            clearance_received_ != Stamp{} &&
            elapsed(clearance_received_) <= clearance_rx_timeout_);
  }

  bool detour_clearance_ready() const
  {
    return !execute_ || !clearance_required_ || clearance_ready() ||
           (fresh(detour_clearance_stamp_, clearance_stamp_timeout_) &&
            detour_clearance_received_ != Stamp{} &&
            elapsed(detour_clearance_received_) <= clearance_rx_timeout_);
  }

  bool active_clearance_ready() const
  {
    return detour_active_ ? detour_clearance_ready() : clearance_ready();
  }

  void mark_obstacle_hold(bool from_clearance)
  {
    if (!obstacle_blocked_) {
      obstacle_blocked_ = true;
      obstacle_wait_started_ = Clock::now();
      detour_tried_ = false;
    }
    if (from_clearance) {
      waiting_for_clearance_hold_ = true;
    }
  }

  void clear_obstacle_state()
  {
    detour_active_ = false;
    obstacle_blocked_ = false;
    waiting_for_clearance_hold_ = false;
    detour_tried_ = false;
    obstacle_wait_started_ = {};
  }

  bool hardware_verified() const { return hardware_ok_ && elapsed(hardware_received_) <= 1.0; }

  bool ready_to_send(bool retreat, bool detour = false) const
  {
    const auto & goal_vec = retreat ? home_joints_ : target_;
    const bool clr_ok = detour ? detour_clearance_ready() : clearance_ready();
    return core_inputs_ready() && clr_ok && valid_start() &&
           (!execute_ || (hardware_verified() && standstill())) &&
           move_->action_server_is_ready() && goal_vec.size() == joints_.size() &&
           std::all_of(goal_vec.begin(), goal_vec.end(), [](double q) { return std::isfinite(q); });
  }

  bool valid_start() const
  {
    return state_valid_ && elapsed(validity_received_) <= validity_timeout_;
  }

  void check_start_state()
  {
    if (in_flight_ || !core_inputs_ready() || !validity_->service_is_ready() ||
        elapsed(last_validity_request_) < 0.15) {
      return;
    }
    if (validity_request_id_ >= 0) {
      if (elapsed(last_validity_request_) <= validity_timeout_) {
        return;
      }
      validity_->remove_pending_request(validity_request_id_);
      validity_request_id_ = -1;
      state_valid_ = false;
    }
    last_validity_request_ = Clock::now();
    auto request = std::make_shared<Validity::Request>();
    request->group_name = group_;
    request->robot_state.is_diff = true;
    request->robot_state.joint_state = joint_state_;
    auto future = validity_->async_send_request(
        request, [this](rclcpp::Client<Validity>::SharedFuture response) {
          validity_request_id_ = -1;
          state_valid_ = response.get()->valid &&
                         elapsed(last_validity_request_) <= validity_timeout_;
          validity_received_ = last_validity_request_;
        });
    validity_request_id_ = future.request_id;
  }

  void verify_hardware()
  {
    if (!execute_ || !hardware_->service_is_ready() || elapsed(last_hardware_request_) < 0.4) {
      return;
    }
    if (hardware_request_id_ >= 0) {
      if (elapsed(last_hardware_request_) <= 0.8) {
        return;
      }
      hardware_->remove_pending_request(hardware_request_id_);
      hardware_request_id_ = -1;
      hardware_ok_ = false;
    }
    last_hardware_request_ = Clock::now();
    auto future = hardware_->async_send_request(
        std::make_shared<Hardware::Request>(), [this](rclcpp::Client<Hardware>::SharedFuture reply) {
          hardware_request_id_ = -1;
          const auto components = reply.get();
          size_t arm_count = 0;
          for (const auto & component : components->component) {
            bool all_joints = true;
            bool any_joint = false;
            for (const auto & joint : joints_) {
              const auto found = std::any_of(component.command_interfaces.begin(),
                  component.command_interfaces.end(), [&joint](const auto & iface) {
                    return iface.name == joint + "/position" || iface.name == joint + "/effort" ||
                           iface.name == joint + "/velocity";
                  });
              all_joints = all_joints && found;
              any_joint = any_joint || found;
            }
            if (!any_joint) {
              continue;
            }
            const auto & type = component.class_type;
            const bool expected_type = execute_real_
                ? (type == "franka_hardware/FrankaMultiHardwareInterface" ||
                   type == "franka_hardware/FrankaHardwareInterface")
                : (type == "fake_components/GenericSystem" ||
                   type == "mock_components/GenericSystem");
            if (!all_joints || !expected_type || component.state.label != "active") {
              hardware_ok_ = false;
              return;
            }
            ++arm_count;
          }
          hardware_ok_ = arm_count == 1;
          hardware_received_ = Clock::now();
        });
    hardware_request_id_ = future.request_id;
  }

  bool send_soft_brake()
  {
    if (!execute_real_ || !soft_brake_enabled_ || !brake_ || !brake_->action_server_is_ready() ||
        !joints_ready() || !has_joint_velocities_ || standstill()) {
      return false;
    }
    FollowTraj::Goal brake_goal;
    brake_goal.trajectory.joint_names.assign(joints_.begin(), joints_.end());

    double max_qd = 0.0;
    for (double v : joint_velocities_) {
      max_qd = std::max(max_qd, std::abs(v));
    }

    // Tighten stopping distance whenever panda_link8 is in the low-Z pick/place descent zone.
    double z_link8 = 1.0;
    try {
      z_link8 = tf_.lookupTransform("panda_link0", "panda_link8", tf2::TimePointZero)
                    .transform.translation.z;
    } catch (const std::exception &) {
    }

    double lead_s = std::clamp(elapsed(joint_received_), 0.0, 0.025) + 0.010;
    double step_cap = soft_brake_max_step_;
    double max_t = std::max(soft_brake_duration_, 0.40);
    if (z_link8 < 0.28) {
      max_t = std::min(max_t, 0.25);
      step_cap = std::min(step_cap, 0.035);
    }

    // Single-point C2 quintic deceleration from the controller's live 1 kHz state at t=0.
    // For D = 0.5 * v * T (a0 = a1 = v1 = 0), peak deceleration is 1.5 * |v| / T.
    const double max_decel_rad_s2 = 1.50;
    double t_stop = std::clamp(
        std::max(std::min(soft_brake_duration_, max_t), 1.5 * max_qd / max_decel_rad_s2),
        0.16, max_t);
    if (max_qd > 1e-4 && step_cap > 0.0) {
      const double t_step_cap = 2.0 * std::max(0.0, (step_cap / max_qd) - lead_s);
      t_stop = std::max(0.14, std::min(t_stop, t_step_cap));
    }

    // Guard: never let the braking endpoint overshoot past the active target (e.g., grasp -> table).
    double proj = 0.0;
    double scale_step = 1.0;
    const auto & goal_vec = retreating_ ? home_joints_ : target_;
    if (goal_vec.size() == joints_.size()) {
      double dot_uu = 0.0;
      double dot_qu = 0.0;
      for (size_t i = 0; i < joints_.size(); ++i) {
        const double u = goal_vec[i] - joint_positions_[i];
        dot_uu += u * u;
        dot_qu += joint_velocities_[i] * u;
      }
      if (dot_uu > 1e-6 && dot_qu > 1e-6) {
        const double max_frac = 0.75;
        const double max_eq_time = max_frac * dot_uu / dot_qu;
        proj = ((lead_s + 0.5 * t_stop) * dot_qu) / dot_uu;
        if (proj > max_frac) {
          lead_s = std::min(lead_s, 0.35 * max_eq_time);
          t_stop = std::clamp(2.0 * (max_eq_time - lead_s), 0.10, t_stop);
          const double actual_eq_time = lead_s + 0.5 * t_stop;
          if (actual_eq_time > max_eq_time && actual_eq_time > 1e-4) {
            scale_step = std::clamp(max_eq_time / actual_eq_time, 0.0, 1.0);
          }
        }
      }
    }

    trajectory_msgs::msg::JointTrajectoryPoint p_stop;
    p_stop.positions.resize(7);
    p_stop.velocities.assign(7, 0.0);
    p_stop.accelerations.assign(7, 0.0);
    p_stop.time_from_start = rclcpp::Duration::from_seconds(t_stop);

    for (size_t i = 0; i < joints_.size(); ++i) {
      const double total_step = (lead_s + 0.5 * t_stop) * joint_velocities_[i] * scale_step;
      const double clamped_step = std::clamp(total_step, -step_cap, step_cap);
      p_stop.positions[i] = std::clamp(joint_positions_[i] + clamped_step, kJointMin[i], kJointMax[i]);
    }
    brake_goal.trajectory.points.push_back(p_stop);

    rclcpp_action::Client<FollowTraj>::SendGoalOptions options;
    options.goal_response_callback = [this](const auto & handle) {
      if (!handle) {
        RCLCPP_WARN(get_logger(), "Soft-brake goal rejected by controller; cancelling MoveGroup directly");
      }
      if (phase_ == Phase::Stopping || phase_ == Phase::Fault) {
        cancel_owned();
      }
    };

    RCLCPP_INFO(get_logger(),
                "Dispatching %.2fs S-curve soft-brake (z=%.3fm, max|qd|=%.3f, proj=%.2f, scale=%.2f)",
                t_stop, z_link8, max_qd, proj, scale_step);
    brake_->async_send_goal(brake_goal, options);
    return true;
  }

  void transition(Phase next, const std::string & reason)
  {
    phase_ = next;
    const char * names[] = {"DISARMED", "IDLE", "PLANNING", "EXECUTING", "STOPPING",
                           "WAITING", "REPLANNING", "RETREATING", "FAULT"};
    std_msgs::msg::String status;
    status.data = std::string(names[static_cast<size_t>(next)]) + " " + reason;
    if (next == Phase::Stopping || next == Phase::Waiting ||
        next == Phase::Retreating || next == Phase::Fault) {
      RCLCPP_WARN(get_logger(), "%s", status.data.c_str());
    } else {
      RCLCPP_INFO(get_logger(), "%s", status.data.c_str());
    }
    status_->publish(status);
  }

  void send(bool retry, bool retreat, bool detour = false)
  {
    const auto & goal_vec = retreat ? home_joints_ : target_;
    const bool use_slow = slow_ || detour;
    Move::Goal action;
    auto & request = action.request;
    request.group_name = group_;
    request.pipeline_id = pipeline_;
    request.planner_id = pipeline_ == "ompl" ? "RRTConnectkConfigDefault" : "CHOMP";
    request.allowed_planning_time = detour ? std::max(planning_time_, detour_planning_time_) : planning_time_;
    request.num_planning_attempts = detour ? detour_planning_attempts_ : 1;
    request.max_velocity_scaling_factor = use_slow ? slow_v_ : normal_v_;
    request.max_acceleration_scaling_factor = use_slow ? slow_a_ : normal_a_;
    request.start_state.is_diff = true;
    moveit_msgs::msg::Constraints constraints;
    for (size_t i = 0; i < joints_.size(); ++i) {
      moveit_msgs::msg::JointConstraint joint;
      joint.joint_name = joints_[i];
      joint.position = goal_vec[i];
      joint.tolerance_above = joint.tolerance_below = 0.005;
      joint.weight = 1.0;
      constraints.joint_constraints.push_back(joint);
    }
    request.goal_constraints.push_back(constraints);
    action.planning_options.plan_only = !execute_;
    action.planning_options.replan = false;
    action.planning_options.planning_scene_diff.is_diff = true;
    action.planning_options.planning_scene_diff.robot_state.is_diff = true;

    in_flight_ = true;
    retreating_ = retreat;
    detour_active_ = detour;
    goal_start_positions_ = joint_positions_;
    goal_slow_ = use_slow;
    retry_after_stop_ = false;
    sent_ = Clock::now();
    const Phase next_phase = retreat ? Phase::Retreating
                                     : ((retry || detour) ? Phase::Replanning : Phase::Planning);
    transition(next_phase,
               pipeline_label_ + (retreat ? " retreat to home" : (detour ? " detour around obstacle" : "")) +
               (use_slow ? " (slow)" : " (normal)"));

    rclcpp_action::Client<Move>::SendGoalOptions options;
    options.goal_response_callback = [this](Handle::SharedPtr goal) {
      if (!goal) {
        in_flight_ = false;
        fault("MoveGroup rejected the goal");
        return;
      }
      goal_ = goal;
      if (phase_ == Phase::Stopping || phase_ == Phase::Fault) {
        cancel_owned();
      }
    };
    options.result_callback = [this](const Handle::WrappedResult & result) { finish(result); };
    move_->async_send_goal(action, options);
  }

  void cancel_owned()
  {
    if (!goal_) {
      return;
    }
    const auto id = goal_->get_goal_id();
    move_->async_cancel_goal(goal_, [this, id](auto response) {
      if (!goal_ || goal_->get_goal_id() != id) {
        return;
      }
      if (response->return_code != 0 || response->goals_canceling.empty()) {
        RCLCPP_WARN(get_logger(), "Cancel not acknowledged (code %d); waiting for terminal result",
                    static_cast<int>(response->return_code));
      }
    });
  }

  void request_stop(bool retry, const std::string & reason)
  {
    if (phase_ == Phase::Fault || phase_ == Phase::Stopping) {
      retry_after_stop_ = retry_after_stop_ && retry;
      return;
    }
    retry_after_stop_ = retry;
    stop_started_ = Clock::now();
    transition(Phase::Stopping, reason);
    if (!send_soft_brake()) {
      cancel_owned();
    }
  }

  void fault(const std::string & reason)
  {
    enabled_ = false;
    retreating_ = false;
    replan_attempts_ = 0;
    retry_after_stop_ = false;
    clear_obstacle_state();
    transition(Phase::Fault, reason);
  }

  void finish(const Handle::WrappedResult & result)
  {
    goal_.reset();
    in_flight_ = false;
    state_valid_ = false;
    last_finish_ = Clock::now();
    const auto code = result.result ? result.result->error_code.val : Error::FAILURE;
    RCLCPP_INFO(get_logger(), "MoveGroup result %d / MoveIt code %d",
                static_cast<int>(result.code), code);
    if (phase_ == Phase::Fault) {
      return;
    }
    if (phase_ == Phase::Stopping) {
      still_since_ = {};
      if (result.code == rclcpp_action::ResultCode::UNKNOWN) {
        fault("Could not confirm terminal controller state");
      }
      return;
    }
    if (result.code == rclcpp_action::ResultCode::SUCCEEDED && code == Error::SUCCESS) {
      if (!execute_ && !result.result->planned_trajectory.joint_trajectory.points.empty()) {
        moveit_msgs::msg::DisplayTrajectory display;
        display.trajectory_start = result.result->trajectory_start;
        display.trajectory.push_back(result.result->planned_trajectory);
        display_->publish(display);
      }
      const bool was_retreating = retreating_;
      retreating_ = false;
      replan_attempts_ = 0;
      clear_obstacle_state();
      if (was_retreating) {
        transition(Phase::Idle, execute_ ? "retreated to safe home pose"
                                         : "plan-only retreat published");
      } else {
        transition(Phase::Idle, execute_ ? "target reached" : "plan-only result published");
      }
      return;
    }

    const bool was_detour = detour_active_;
    const bool was_planning = (phase_ == Phase::Planning || phase_ == Phase::Replanning);
    detour_active_ = false;

    const bool obstacle_or_plan_failure =
        code == Error::MOTION_PLAN_INVALIDATED_BY_ENVIRONMENT_CHANGE ||
        code == Error::PLANNING_FAILED ||
        code == Error::START_STATE_IN_COLLISION ||
        (code == Error::TIMED_OUT && phase_ != Phase::Executing) ||
        code == Error::INVALID_MOTION_PLAN ||
        code == Error::GOAL_IN_COLLISION ||
        code == Error::PREEMPTED ||
        code == Error::CONTROL_FAILED ||
        (was_detour && was_planning);

    if (execute_ && obstacle_or_plan_failure) {
      still_since_ = {};
      if (!retreating_) {
        mark_obstacle_hold(false);
        if (was_detour || detour_tried_) {
          request_stop(
              true,
              "no safe path around persistent obstacle (MoveIt code " +
              std::to_string(code) + "); waiting");
          return;
        }
        request_stop(
            true,
            "obstacle invalidated path; waiting " +
            std::to_string(static_cast<int>(std::round(obstacle_replan_wait_))) +
            "s before detour replan");
        return;
      }
      request_stop(true, "retreat path blocked; holding until obstacle clears");
      return;
    }

    if (!execute_) {
      RCLCPP_ERROR(get_logger(), "Plan-only request failed with MoveIt code %d", code);
      retreating_ = false;
      replan_attempts_ = 0;
      transition(Phase::Idle, "plan rejected; inspect MoveIt logs");
      return;
    }
    fault("Planning or execution failed; inspect the MoveIt result");
  }

  void tick()
  {
    verify_hardware();
    update_zone();
    check_start_state();
    if (phase_ == Phase::Fault || phase_ == Phase::Disarmed) {
      return;
    }
    if (phase_ == Phase::Stopping) {
      if (elapsed(stop_started_) > stop_timeout_) {
        double max_vel = -1.0;
        if (has_joint_velocities_) {
          max_vel = 0.0;
          for (size_t i = 0; i < joints_.size(); ++i) {
            max_vel = std::max(max_vel, std::fabs(joint_velocities_[i]));
          }
        }
        fault("Timed out waiting for terminal result and standstill "
              "(in_flight=" + std::to_string(in_flight_) +
              " has_goal=" + std::to_string(goal_ != nullptr) +
              " standstill=" + std::to_string(standstill()) +
              " max_vel=" + std::to_string(max_vel) +
              " joint_age=" + std::to_string(elapsed(joint_received_)) + ")");
      } else if (!in_flight_ && (!execute_ || standstill())) {
        if (enabled_ && retry_after_stop_) {
          retry_started_ = Clock::now();
          transition(Phase::Waiting,
                     retreating_ ? "holding before retreat to home"
                                 : "holding in place; will auto-resume when CLEAR");
        } else {
          retreating_ = false;
          replan_attempts_ = 0;
          clear_obstacle_state();
          transition(Phase::Disarmed, "stop complete");
        }
      }
      return;
    }
    // Only disarm if core robot/perception feeds fail — NOT on transient clearance HOLD.
    if (enabled_ && (!core_inputs_ready() || (execute_ && !hardware_verified()))) {
      enabled_ = false;
      retreating_ = false;
      replan_attempts_ = 0;
      if (in_flight_) {
        request_stop(false, "stale core inputs (" + inputs_diag() + ")");
      } else {
        transition(Phase::Disarmed, "stale core inputs (" + inputs_diag() + ")");
      }
      return;
    }
    // Pause & hold when active clearance guard trips (normal >=100mm, detour emergency >=35mm).
    if (enabled_ && in_flight_ && !active_clearance_ready()) {
      const bool was_detour = detour_active_;
      detour_active_ = false;
      mark_obstacle_hold(true);
      request_stop(true, was_detour
                             ? "emergency clearance timeout during detour; pausing"
                             : "clearance HOLD; pausing until CLEAR or detour timeout");
      return;
    }
    if (in_flight_) {
      const auto age = elapsed(sent_);
      const double exec_limit = detour_active_ ? std::max(execution_timeout_, 60.0) : execution_timeout_;
      const bool planning_overdue = !execute_ && age > dispatch_timeout_ + planning_time_;
      if ((!goal_ && age > dispatch_timeout_) || planning_overdue || age > exec_limit) {
        enabled_ = false;
        retreating_ = false;
        replan_attempts_ = 0;
        clear_obstacle_state();
        request_stop(false, "MoveGroup goal deadline exceeded");
      } else if (execute_ && slow_ && !goal_slow_) {
        request_stop(true, "entered slow zone during a normal-speed request");
      }
    } else if (phase_ == Phase::Waiting) {
      if (retreating_) {
        if (elapsed(retry_started_) >= retry_interval_) {
          if (ready_to_send(true, false)) {
            send(false, true, false);
          } else {
            RCLCPP_WARN_THROTTLE(
                get_logger(), *get_clock(), 2000,
                "HOLDING: waiting for CLEAR/free retreat path (clearance=%d valid_start=%d standstill=%d)",
                static_cast<int>(clearance_ready()),
                static_cast<int>(valid_start()),
                static_cast<int>(standstill()));
          }
        }
      } else if (waiting_for_clearance_hold_ && clearance_ready()) {
        // Obstacle cleared before or after detour wait -> immediately resume normal path.
        clear_obstacle_state();
        if (elapsed(retry_started_) >= retry_interval_ && ready_to_send(false, false)) {
          send(true, false, false);
        }
      } else if (!obstacle_blocked_) {
        if (elapsed(retry_started_) >= retry_interval_) {
          if (ready_to_send(false, false)) {
            send(true, false, false);
          } else {
            RCLCPP_WARN_THROTTLE(
                get_logger(), *get_clock(), 2000,
                "HOLDING: waiting to resume (clearance=%d valid_start=%d standstill=%d)",
                static_cast<int>(clearance_ready()),
                static_cast<int>(valid_start()),
                static_cast<int>(standstill()));
          }
        }
      } else {
        const double waited = elapsed(obstacle_wait_started_);
        const bool wait_elapsed = detour_tried_
                                      ? (elapsed(retry_started_) >= obstacle_replan_retry_)
                                      : (waited >= obstacle_replan_wait_ &&
                                         elapsed(retry_started_) >= retry_interval_);
        if (!wait_elapsed) {
          if (!detour_tried_) {
            RCLCPP_INFO_THROTTLE(
                get_logger(), *get_clock(), 2000,
                "WAITING: obstacle persisting (%.1f / %.1fs) before detour replan "
                "(clearance=%d detour_clr=%d valid_start=%d)",
                waited, obstacle_replan_wait_,
                static_cast<int>(clearance_ready()),
                static_cast<int>(detour_clearance_ready()),
                static_cast<int>(valid_start()));
          } else {
            RCLCPP_WARN_THROTTLE(
                get_logger(), *get_clock(), 2000,
                "WAITING: no safe path available; retrying detour in %.1fs "
                "(clearance=%d detour_clr=%d valid_start=%d)",
                std::max(0.0, obstacle_replan_retry_ - elapsed(retry_started_)),
                static_cast<int>(clearance_ready()),
                static_cast<int>(detour_clearance_ready()),
                static_cast<int>(valid_start()));
          }
        } else if (ready_to_send(false, true)) {
          detour_tried_ = true;
          RCLCPP_INFO(
              get_logger(),
              "Obstacle persisted %.1fs -> replanning slow collision-free detour around OctoMap",
              waited);
          send(true, false, true);
        } else {
          RCLCPP_WARN_THROTTLE(
              get_logger(), *get_clock(), 2000,
              "WAITING: obstacle persisted %.1fs but cannot safely start detour "
              "(detour_clr=%d valid_start=%d standstill=%d)",
              waited,
              static_cast<int>(detour_clearance_ready()),
              static_cast<int>(valid_start()),
              static_cast<int>(standstill()));
        }
      }
    }
  }

  bool execute_mock_ = false, execute_real_ = false, execute_ = false;
  bool enabled_ = false, slow_ = false, zone_valid_ = false;
  bool clearance_required_ = true, soft_brake_enabled_ = false;
  bool retreat_on_replan_limit_ = false, accept_rviz_plans_ = false;
  bool in_flight_ = false, goal_slow_ = false, retry_after_stop_ = false, hardware_ok_ = false;
  bool retreating_ = false, has_joint_velocities_ = false;
  int max_replan_attempts_ = 2, replan_attempts_ = 0;
  double goal_tolerance_rad_ = 0.02;
  Phase phase_ = Phase::Disarmed;
  std::string pipeline_, pipeline_label_, brake_action_name_;
  std::vector<double> target_, home_joints_;
  std::array<std::string, 7> joints_;
  std::array<double, 7> joint_positions_{}, joint_velocities_{}, goal_start_positions_{};
  double slow_x_, slow_exit_x_, normal_v_, normal_a_, slow_v_, slow_a_;
  double soft_brake_duration_, soft_brake_max_step_;
  double planning_time_, dispatch_timeout_, execution_timeout_, stop_timeout_, retry_interval_;
  double source_timeout_, scene_timeout_, joint_timeout_, standstill_time_, standstill_velocity_;
  double clearance_stamp_timeout_, clearance_rx_timeout_, validity_timeout_;
  double obstacle_replan_wait_ = 10.0, obstacle_replan_retry_ = 3.0, detour_planning_time_ = 4.0;
  int detour_planning_attempts_ = 3;
  bool detour_active_ = false, obstacle_blocked_ = false;
  bool waiting_for_clearance_hold_ = false, detour_tried_ = false;
  bool state_valid_ = false;
  int64_t hardware_request_id_ = -1, validity_request_id_ = -1;
  Stamp validity_received_{}, last_validity_request_{}, last_finish_{};
  builtin_interfaces::msg::Time joint_stamp_, clearance_stamp_, detour_clearance_stamp_;
  sensor_msgs::msg::JointState joint_state_;
  Stamp clearance_received_{}, detour_clearance_received_{}, obstacle_wait_started_{};
  rclcpp::Time source_stamp_{0, 0, RCL_ROS_TIME};
  Stamp joint_received_{}, still_since_{}, scene_received_{}, last_hardware_request_{};
  Stamp hardware_received_{}, sent_{}, stop_started_{}, retry_started_{};
  tf2_ros::Buffer tf_;
  tf2_ros::TransformListener tf_listener_;
  Handle::SharedPtr goal_;
  rclcpp_action::Client<Move>::SharedPtr move_;
  rclcpp_action::Client<FollowTraj>::SharedPtr brake_;
  rclcpp::Client<Hardware>::SharedPtr hardware_;
  rclcpp::Client<Validity>::SharedPtr validity_;
  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr joints_sub_;
  rclcpp::Subscription<std_msgs::msg::Float64MultiArray>::SharedPtr target_sub_;
  rclcpp::Subscription<moveit_msgs::msg::DisplayTrajectory>::SharedPtr rviz_plan_sub_;
  rclcpp::Subscription<std_msgs::msg::Header>::SharedPtr source_sub_, clearance_sub_, detour_clearance_sub_;
  rclcpp::Subscription<moveit_msgs::msg::PlanningScene>::SharedPtr scene_sub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr status_;
  rclcpp::Publisher<moveit_msgs::msg::DisplayTrajectory>::SharedPtr display_;
  rclcpp::Service<std_srvs::srv::SetBool>::SharedPtr enable_;
  rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr start_, retreat_;
  rclcpp::TimerBase::SharedPtr timer_;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  try {
    rclcpp::spin(std::make_shared<Replanner>());
  } catch (const std::exception & error) {
    RCLCPP_FATAL(rclcpp::get_logger("cascade_replanner"), "%s", error.what());
    rclcpp::shutdown();
    return 1;
  }
  rclcpp::shutdown();
  return 0;
}
