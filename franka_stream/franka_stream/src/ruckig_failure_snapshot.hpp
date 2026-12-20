#pragma once

#include <array>
#include <atomic>
#include <cmath>
#include <iomanip>
#include <locale>
#include <sstream>
#include <string>

#include <ruckig/input_parameter.hpp>

namespace franka_stream {

// Only fixed-size values cross from update() to the non-real-time log timer.
// No Ruckig InputParameter copy: it also contains dynamically sized containers.
struct RuckigFailureSnapshot {
  std::array<double, 6> current_position{}, current_velocity{}, current_acceleration{};
  std::array<double, 6> target_position{}, target_velocity{}, target_acceleration{};
  std::array<double, 6> max_velocity{}, max_acceleration{}, max_jerk{};
  std::array<double, 6> min_velocity{}, min_acceleration{};
  std::array<bool, 6> enabled{};
  std::array<int, 6> per_dof_control_interface{}, per_dof_synchronization{};
  std::array<double, 4> reference_quaternion_xyzw{}, target_quaternion_xyzw{};
  int result = 0, control_interface = 0, synchronization = 0, duration_discretization = 0;
  double dt_s = 0., robot_time_s = 0., target_age_s = 0., captured_at_steady_s = 0.;
  double minimum_duration = 0.;
  bool fresh = false, has_minimum_duration = false;
};

class RuckigFailureMailbox {
 public:
  // Single bounded attempt. Preserve an older pending record rather than overwrite it.
  bool capture(const ruckig::InputParameter<6>& input, int result, double dt, double robot_time,
               double target_age, double captured_at, bool fresh,
               const std::array<double, 4>& reference_quaternion,
               const std::array<double, 4>& target_quaternion) noexcept {
    int empty = 0;
    if (!state_.compare_exchange_strong(empty, 1, std::memory_order_acquire)) return false;
    value_.current_position = input.current_position;
    value_.current_velocity = input.current_velocity;
    value_.current_acceleration = input.current_acceleration;
    value_.target_position = input.target_position;
    value_.target_velocity = input.target_velocity;
    value_.target_acceleration = input.target_acceleration;
    value_.max_velocity = input.max_velocity;
    value_.max_acceleration = input.max_acceleration;
    value_.max_jerk = input.max_jerk;
    value_.enabled = input.enabled;
    for (size_t i = 0; i < 6; ++i) {
      value_.min_velocity[i] = input.min_velocity ? (*input.min_velocity)[i] : -input.max_velocity[i];
      value_.min_acceleration[i] = input.min_acceleration ? (*input.min_acceleration)[i] : -input.max_acceleration[i];
      value_.per_dof_control_interface[i] = static_cast<int>(input.per_dof_control_interface ?
          (*input.per_dof_control_interface)[i] : input.control_interface);
      value_.per_dof_synchronization[i] = static_cast<int>(input.per_dof_synchronization ?
          (*input.per_dof_synchronization)[i] : input.synchronization);
    }
    value_.reference_quaternion_xyzw = reference_quaternion;
    value_.target_quaternion_xyzw = target_quaternion;
    value_.result = result;
    value_.control_interface = static_cast<int>(input.control_interface);
    value_.synchronization = static_cast<int>(input.synchronization);
    value_.duration_discretization = static_cast<int>(input.duration_discretization);
    value_.dt_s = dt;
    value_.robot_time_s = robot_time;
    value_.target_age_s = target_age;
    value_.captured_at_steady_s = captured_at;
    value_.fresh = fresh;
    value_.has_minimum_duration = input.minimum_duration.has_value();
    value_.minimum_duration = input.minimum_duration.value_or(0.);
    state_.store(2, std::memory_order_release);
    return true;
  }

  bool take(RuckigFailureSnapshot& value) noexcept {
    int ready = 2;
    if (!state_.compare_exchange_strong(ready, 3, std::memory_order_acquire)) return false;
    value = value_;
    state_.store(0, std::memory_order_release);
    return true;
  }

 private:
  static_assert(std::atomic<int>::is_always_lock_free, "Failure mailbox must not lock update()");
  std::atomic<int> state_{0};  // empty, writing, ready, reading
  RuckigFailureSnapshot value_;
};

inline const char* ruckig_result_name(int result) {
  switch (result) {
    case -1: return "Error";
    case -100: return "ErrorInvalidInput";
    case -101: return "ErrorTrajectoryDuration";
    case -102: return "ErrorPositionalLimits";
    case -104: return "ErrorZeroLimits";
    case -110: return "ErrorExecutionTimeCalculation";
    case -111: return "ErrorSynchronizationCalculation";
    default: return "Unknown";
  }
}

// These formatting helpers are called only by the non-real-time timer.
inline void failure_json_number(std::ostream& out, double value) {
  if (std::isfinite(value)) out << value;
  else if (std::isnan(value)) out << "\"NaN\"";
  else out << (value > 0 ? "\"Infinity\"" : "\"-Infinity\"");
}

template <typename T, size_t N>
inline void failure_json_array(std::ostream& out, const std::array<T, N>& values) {
  out << '[';
  for (size_t i = 0; i < N; ++i) {
    if (i) out << ',';
    failure_json_number(out, values[i]);
  }
  out << ']';
}

inline std::string failure_json(const RuckigFailureSnapshot& s, const char* build_version) {
  std::ostringstream out;
  out.imbue(std::locale::classic());
  out << std::setprecision(17) << "{\"schema\":1,\"ruckig_build_version\":"
      << std::quoted(build_version) << ",\"result\":" << s.result
      << ",\"result_name\":\"" << ruckig_result_name(s.result) << "\"";
  const auto scalar = [&out](const char* name, double value) {
    out << ",\"" << name << "\":";
    failure_json_number(out, value);
  };
  scalar("dt_s", s.dt_s);
  scalar("robot_time_s", s.robot_time_s);
  scalar("target_age_s", s.target_age_s);
  scalar("captured_at_steady_s", s.captured_at_steady_s);
  out << ",\"fresh\":" << (s.fresh ? "true" : "false")
      << ",\"control_interface\":" << s.control_interface
      << ",\"synchronization\":" << s.synchronization
      << ",\"duration_discretization\":" << s.duration_discretization
      << ",\"minimum_duration\":";
  if (s.has_minimum_duration) failure_json_number(out, s.minimum_duration);
  else out << "null";
  const auto array = [&out](const char* name, const auto& values) {
    out << ",\"" << name << "\":";
    failure_json_array(out, values);
  };
  array("current_position", s.current_position);
  array("current_velocity", s.current_velocity);
  array("current_acceleration", s.current_acceleration);
  array("target_position", s.target_position);
  array("target_velocity", s.target_velocity);
  array("target_acceleration", s.target_acceleration);
  array("max_velocity", s.max_velocity);
  array("max_acceleration", s.max_acceleration);
  array("max_jerk", s.max_jerk);
  array("effective_min_velocity", s.min_velocity);
  array("effective_min_acceleration", s.min_acceleration);
  array("enabled", s.enabled);
  array("effective_per_dof_control_interface", s.per_dof_control_interface);
  array("effective_per_dof_synchronization", s.per_dof_synchronization);
  array("reference_quaternion_xyzw", s.reference_quaternion_xyzw);
  array("target_quaternion_xyzw", s.target_quaternion_xyzw);
  out << '}';
  return out.str();
}

}  // namespace franka_stream
