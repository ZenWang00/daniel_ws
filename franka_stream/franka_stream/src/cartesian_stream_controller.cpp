// Cartesian pose streaming controller for the Franka FR3.
//
// A remote PC streams absolute poses (geometry_msgs/PoseStamped, base frame fr3_link0, O_T_EE)
// on ~/target at any rate (typically 30-200 Hz). At 1 kHz the controller:
//   1. clamps the target to the workspace box and rejects targets too far from the reference;
//   2. moves the reference towards the target with Ruckig (velocity, acceleration and jerk limits);
//   3. sends the reference to the robot through the Cartesian pose interface: the robot's own
//      controller tracks it and does the inverse kinematics.
// If no target arrives for target_timeout seconds the reference brakes to a stop and holds.
// On activation the reference is the measured pose, so the robot holds still until a target arrives.

#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <tuple>
#include <vector>

#include <Eigen/Geometry>
#include <controller_interface/controller_interface.hpp>
#include <franka_msgs/srv/set_full_collision_behavior.hpp>
#include <franka_semantic_components/franka_cartesian_pose_interface.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <pluginlib/class_list_macros.hpp>
#include <rclcpp/rclcpp.hpp>
#include <ruckig/ruckig.hpp>

#include "ruckig_failure_snapshot.hpp"
#include "ruckig_policy.hpp"

#ifndef FRANKA_STREAM_RUCKIG_VERSION
#define FRANKA_STREAM_RUCKIG_VERSION "unknown"
#endif

namespace franka_stream {

using CallbackReturn = rclcpp_lifecycle::node_interfaces::LifecycleNodeInterface::CallbackReturn;

namespace {
double now_s() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
// Rotation vector (base frame) of q, shortest way.
Eigen::Vector3d log_q(Eigen::Quaterniond q) {
  if (q.w() < 0.0) q.coeffs() *= -1.0;
  const double s = q.vec().norm();
  if (s < 1e-12) return 2.0 * q.vec();
  return q.vec() / s * 2.0 * std::atan2(s, q.w());
}
Eigen::Quaterniond exp_q(const Eigen::Vector3d& r) {
  const double a = r.norm();
  if (a < 1e-12) return Eigen::Quaterniond::Identity();
  return Eigen::Quaterniond(Eigen::AngleAxisd(a, r / a));
}
}  // namespace

class CartesianStreamController : public controller_interface::ControllerInterface {
 public:
  controller_interface::InterfaceConfiguration command_interface_configuration() const override {
    return {controller_interface::interface_configuration_type::INDIVIDUAL,
            pose_->get_command_interface_names()};
  }

  controller_interface::InterfaceConfiguration state_interface_configuration() const override {
    auto names = pose_->get_state_interface_names();
    names.push_back(get_node()->get_parameter("robot_time_interface").as_string());
    return {controller_interface::interface_configuration_type::INDIVIDUAL, names};
  }

  CallbackReturn on_init() override {
    auto_declare<std::string>("robot_time_interface", "fr3/robot_time");
    auto_declare<std::vector<double>>("workspace_min", {0.0, -0.70, 0.02});
    auto_declare<std::vector<double>>("workspace_max", {0.85, 0.70, 0.90});
    auto_declare<double>("max_linear_velocity", 0.3);       // m/s, per axis
    auto_declare<double>("max_linear_acceleration", 2.0);   // m/s^2
    auto_declare<double>("max_linear_jerk", 30.0);          // m/s^3
    auto_declare<double>("max_angular_velocity", 1.0);      // rad/s, per axis
    auto_declare<double>("max_angular_acceleration", 5.0);  // rad/s^2
    auto_declare<double>("max_angular_jerk", 50.0);         // rad/s^3
    auto_declare<double>("target_timeout", 0.2);            // s without targets -> brake and hold
    auto_declare<double>("max_target_distance", 0.15);      // m from the reference, else rejected
    auto_declare<double>("max_target_angle", 0.8);          // rad from the reference, else rejected
    pose_ = std::make_unique<franka_semantic_components::FrankaCartesianPoseInterface>(false);
    return CallbackReturn::SUCCESS;
  }

  CallbackReturn on_configure(const rclcpp_lifecycle::State&) override {
    auto node = get_node();
    const auto lo = node->get_parameter("workspace_min").as_double_array();
    const auto hi = node->get_parameter("workspace_max").as_double_array();
    if (lo.size() != 3 || hi.size() != 3) {
      RCLCPP_ERROR(node->get_logger(), "workspace_min/max need 3 values");
      return CallbackReturn::ERROR;
    }
    ws_min_ = Eigen::Vector3d(lo[0], lo[1], lo[2]);
    ws_max_ = Eigen::Vector3d(hi[0], hi[1], hi[2]);
    timeout_ = node->get_parameter("target_timeout").as_double();
    max_distance_ = node->get_parameter("max_target_distance").as_double();
    max_angle_ = node->get_parameter("max_target_angle").as_double();
    const char* lin[3] = {"max_linear_velocity", "max_linear_acceleration", "max_linear_jerk"};
    const char* ang[3] = {"max_angular_velocity", "max_angular_acceleration", "max_angular_jerk"};
    for (size_t i = 0; i < 6; ++i) {
      const bool rot = i >= 3;
      input_.max_velocity[i] = node->get_parameter(rot ? ang[0] : lin[0]).as_double();
      input_.max_acceleration[i] = node->get_parameter(rot ? ang[1] : lin[1]).as_double();
      input_.max_jerk[i] = node->get_parameter(rot ? ang[2] : lin[2]).as_double();
    }
    RCLCPP_INFO(node->get_logger(),
                "Ruckig build version=%s; synchronization=Time; "
                "duration_discretization=Continuous, then Discrete on a numerical failure",
                FRANKA_STREAM_RUCKIG_VERSION);

    // Same collision thresholds as the official Franka example controllers.
    auto client = node->create_client<franka_msgs::srv::SetFullCollisionBehavior>(
        "service_server/set_full_collision_behavior");
    auto req = std::make_shared<franka_msgs::srv::SetFullCollisionBehavior::Request>();
    req->lower_torque_thresholds_nominal = req->lower_torque_thresholds_acceleration = {
        25.0, 25.0, 22.0, 20.0, 19.0, 17.0, 14.0};
    req->upper_torque_thresholds_nominal = req->upper_torque_thresholds_acceleration = {
        35.0, 35.0, 32.0, 30.0, 29.0, 27.0, 24.0};
    req->lower_force_thresholds_nominal = req->lower_force_thresholds_acceleration = {
        30.0, 30.0, 30.0, 25.0, 25.0, 25.0};
    req->upper_force_thresholds_nominal = req->upper_force_thresholds_acceleration = {
        40.0, 40.0, 40.0, 35.0, 35.0, 35.0};
    if (!client->wait_for_service(std::chrono::seconds(5))) {
      RCLCPP_ERROR(node->get_logger(), "Collision behavior service not available");
      return CallbackReturn::ERROR;
    }
    auto future = client->async_send_request(req);
    if (future.wait_for(std::chrono::seconds(5)) != std::future_status::ready ||
        !future.get()->success) {
      RCLCPP_ERROR(node->get_logger(), "Failed to set the collision behavior");
      return CallbackReturn::ERROR;
    }

    target_sub_ = node->create_subscription<geometry_msgs::msg::PoseStamped>(
        "~/target", rclcpp::SensorDataQoS(),
        [this](const geometry_msgs::msg::PoseStamped::SharedPtr msg) {
          const auto& p = msg->pose.position;
          const auto& o = msg->pose.orientation;
          Eigen::Vector3d pos(p.x, p.y, p.z);
          Eigen::Quaterniond quat(o.w, o.x, o.y, o.z);
          if (!pos.allFinite() || !quat.coeffs().allFinite() || quat.norm() < 0.5) {
            RCLCPP_WARN_THROTTLE(get_node()->get_logger(), *get_node()->get_clock(), 1000,
                                 "Invalid target ignored");
            return;
          }
          std::lock_guard<std::mutex> lock(mutex_);
          new_pos_ = pos;
          new_quat_ = quat.normalized();
          new_time_ = now_s();
        });
    // Warnings are printed here, outside the real-time loop.
    log_timer_ = node->create_wall_timer(std::chrono::milliseconds(500), [this]() {
      RuckigFailureSnapshot failure;
      if (failure_mailbox_.take(failure)) {
        const auto record = failure_json(failure, FRANKA_STREAM_RUCKIG_VERSION);
        RCLCPP_ERROR(get_node()->get_logger(), "Ruckig failure input: %s", record.c_str());
      }
      const int fallbacks = discrete_steps_.exchange(0);
      if (fallbacks > 0) {
        RCLCPP_INFO(get_node()->get_logger(),
                    "Ruckig: %d steps used Discrete after a Continuous numerical failure",
                    fallbacks);
      }
      const int n = rejected_.exchange(0);
      if (n > 0) {
        RCLCPP_WARN(get_node()->get_logger(),
                    "%d targets rejected: farther than %.2f m / %.2f rad from the reference", n,
                    max_distance_, max_angle_);
      }
    });
    return CallbackReturn::SUCCESS;
  }

  CallbackReturn on_activate(const rclcpp_lifecycle::State&) override {
    if (!pose_->assign_loaned_command_interfaces(command_interfaces_) ||
        !pose_->assign_loaned_state_interfaces(state_interfaces_)) {
      RCLCPP_ERROR(get_node()->get_logger(), "Cartesian pose interfaces unavailable");
      pose_->release_interfaces();
      return CallbackReturn::ERROR;
    }
    std::tie(quat_, pos_) = pose_->getCurrentOrientationAndTranslation();  // franka_ros2 >= 3.5
    if (!pos_.allFinite() || !quat_.coeffs().allFinite() || quat_.norm() < 0.5) {
      RCLCPP_ERROR(get_node()->get_logger(), "Invalid measured pose");
      pose_->release_interfaces();
      return CallbackReturn::ERROR;
    }
    quat_.normalize();
    target_pos_ = pos_;
    target_quat_ = quat_;
    target_time_ = -1.0;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      new_time_ = -1.0;
    }
    for (size_t i = 0; i < 6; ++i) {
      input_.current_velocity[i] = input_.current_acceleration[i] = 0.0;
      input_.target_velocity[i] = input_.target_acceleration[i] = 0.0;
    }
    last_robot_time_ = robot_time();
    RCLCPP_INFO(get_node()->get_logger(), "Active: holding [%.3f %.3f %.3f]", pos_.x(), pos_.y(),
                pos_.z());
    if ((pos_.cwiseMax(ws_min_).cwiseMin(ws_max_) - pos_).norm() > 1e-6) {
      RCLCPP_WARN(get_node()->get_logger(),
                  "The robot is OUTSIDE the workspace box: the first target will pull it inside. "
                  "Fix workspace_min/max in controllers.yaml.");
    }
    return CallbackReturn::SUCCESS;
  }

  CallbackReturn on_deactivate(const rclcpp_lifecycle::State&) override {
    pose_->release_interfaces();
    return CallbackReturn::SUCCESS;
  }

  controller_interface::return_type update(const rclcpp::Time&, const rclcpp::Duration&) override {
    // Advance with the robot clock: the robot differentiates the commands at its own timestamps.
    const double t = robot_time();
    const double dt = std::min(t - last_robot_time_, 0.01);
    last_robot_time_ = t;
    if (dt <= 0.0) {
      return write();
    }

    // 1. Latest target from the subscription (never blocks the loop).
    if (mutex_.try_lock()) {
      if (new_time_ > target_time_) {
        const Eigen::Vector3d p = new_pos_.cwiseMax(ws_min_).cwiseMin(ws_max_);
        if ((p - pos_).norm() <= max_distance_ && new_quat_.angularDistance(quat_) <= max_angle_) {
          target_pos_ = p;
          target_quat_ = new_quat_;
        } else {
          rejected_++;
        }
        target_time_ = new_time_;
      }
      mutex_.unlock();
    }

    // 2. Ruckig step. Rotations are rotation vectors about the current reference orientation,
    //    re-based every cycle, so the rotational state starts at 0 and stays small.
    const double target_age = target_time_ > 0.0 ? now_s() - target_time_ : -1.0;
    const bool fresh = target_time_ > 0.0 && target_age <= timeout_;
    const Eigen::Vector3d rot_target = log_q(target_quat_ * quat_.conjugate());
    for (size_t i = 0; i < 3; ++i) {
      input_.current_position[i] = pos_[i];
      input_.current_position[i + 3] = 0.0;
      input_.target_position[i] = target_pos_[i];
      input_.target_position[i + 3] = rot_target[i];
    }
    input_.control_interface =
        fresh ? ruckig::ControlInterface::Position : ruckig::ControlInterface::Velocity;
    otg_.delta_time = dt;
    const auto step = update_ruckig(otg_, input_, output_);
    const auto result = step.result;
    if (step.used_discrete) {
      discrete_steps_++;
    }
    if (result < 0) {
      // Fixed-size bounded copy only; JSON formatting runs in log_timer_, not update().
      const bool captured = failure_mailbox_.capture(
          input_, static_cast<int>(result), dt, t, target_age, now_s(), fresh,
          {quat_.x(), quat_.y(), quat_.z(), quat_.w()},
          {target_quat_.x(), target_quat_.y(), target_quat_.z(), target_quat_.w()});
      RCLCPP_ERROR(get_node()->get_logger(),
                   "Ruckig error: stopping; result=%d continuous_result=%d used_discrete=%d "
                   "dt_s=%.9g robot_time_s=%.9g "
                   "fresh=%d target_age_s=%.9g input_snapshot_queued=%d",
                   static_cast<int>(result), static_cast<int>(step.continuous_result),
                   static_cast<int>(step.used_discrete), dt, t, static_cast<int>(fresh), target_age,
                   static_cast<int>(captured));
      return controller_interface::return_type::ERROR;
    }
    for (size_t i = 0; i < 3; ++i) {
      pos_[i] = output_.new_position[i];
    }
    quat_ = (exp_q(Eigen::Vector3d(output_.new_position[3], output_.new_position[4],
                                   output_.new_position[5])) *
             quat_)
                .normalized();
    input_.current_velocity = output_.new_velocity;
    input_.current_acceleration = output_.new_acceleration;
    if (!fresh) {  // holding: keep the target on the reference, so a new stream starts from here
      target_pos_ = pos_;
      target_quat_ = quat_;
    }
    return write();
  }

 private:
  double robot_time() const { return state_interfaces_.back().get_optional().value_or(0.0); }

  controller_interface::return_type write() {
    if (!pos_.allFinite() || !quat_.coeffs().allFinite() || !pose_->setCommand(quat_, pos_)) {
      RCLCPP_ERROR(get_node()->get_logger(), "Invalid pose command: stopping");
      return controller_interface::return_type::ERROR;
    }
    return controller_interface::return_type::OK;
  }

  std::unique_ptr<franka_semantic_components::FrankaCartesianPoseInterface> pose_;
  rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr target_sub_;
  rclcpp::TimerBase::SharedPtr log_timer_;

  ruckig::Ruckig<6> otg_{0.001};
  ruckig::InputParameter<6> input_;
  ruckig::OutputParameter<6> output_;
  RuckigFailureMailbox failure_mailbox_;

  // Written by the subscription, read by update() under try_lock.
  std::mutex mutex_;
  Eigen::Vector3d new_pos_ = Eigen::Vector3d::Zero();
  Eigen::Quaterniond new_quat_ = Eigen::Quaterniond::Identity();
  double new_time_ = -1.0;

  // Real-time state.
  Eigen::Vector3d pos_, target_pos_, ws_min_, ws_max_;
  Eigen::Quaterniond quat_, target_quat_;
  double target_time_ = -1.0, last_robot_time_ = 0.0;
  double timeout_ = 0.2, max_distance_ = 0.15, max_angle_ = 0.8;
  std::atomic<int> rejected_{0};
  std::atomic<int> discrete_steps_{0};  // counted in update(), printed by log_timer_
};

}  // namespace franka_stream

PLUGINLIB_EXPORT_CLASS(franka_stream::CartesianStreamController,
                       controller_interface::ControllerInterface)
