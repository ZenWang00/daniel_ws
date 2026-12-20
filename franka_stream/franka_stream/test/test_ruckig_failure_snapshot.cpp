#include "../src/ruckig_failure_snapshot.hpp"

#include <atomic>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <thread>
#include <type_traits>

using franka_stream::RuckigFailureMailbox;
using franka_stream::RuckigFailureSnapshot;

namespace {
void require(bool success, const char* message) {
  if (!success) throw std::runtime_error(message);
}

ruckig::InputParameter<6> sample(double marker) {
  ruckig::InputParameter<6> input;
  input.current_position.fill(marker);
  input.current_velocity.fill(marker + 1.);
  input.current_acceleration.fill(marker + 2.);
  input.target_position.fill(marker + 3.);
  input.target_velocity.fill(marker + 4.);
  input.target_acceleration.fill(marker + 5.);
  input.max_velocity.fill(0.3);
  input.max_acceleration.fill(2.);
  input.max_jerk.fill(30.);
  return input;
}

bool put(RuckigFailureMailbox& mailbox, const ruckig::InputParameter<6>& input) {
  return mailbox.capture(input, -111, 0.001, 149.464, 0.0154277347, 100.25, true,
                         {0., 0., 0., 1.}, {0., 0., 0.1, 0.99498743710662});
}
}  // namespace

int main() {
  static_assert(std::is_trivially_copyable<RuckigFailureSnapshot>::value);
  RuckigFailureMailbox mailbox;
  RuckigFailureSnapshot output;
  require(!mailbox.take(output), "empty mailbox read");
  auto input = sample(1.1234567890123457);
  input.duration_discretization = ruckig::DurationDiscretization::Discrete;
  require(put(mailbox, input), "first record rejected");
  require(!put(mailbox, sample(2.)), "pending evidence overwritten");
  input.current_position.fill(99.);  // producer mutation cannot alter captured evidence
  require(mailbox.take(output), "record missing");
  require(output.current_position[0] == 1.1234567890123457, "snapshot aliases input");
  require(output.min_velocity[0] == -0.3 && output.min_acceleration[0] == -2., "symmetric limits lost");
  require(output.result == -111 && output.fresh && output.target_age_s == 0.0154277347, "metadata lost");
  require(output.duration_discretization == static_cast<int>(ruckig::DurationDiscretization::Discrete), "timing policy lost");
  require(!output.has_minimum_duration, "unset minimum duration changed");
  require(!mailbox.take(output), "same record read twice");
  const auto json = franka_stream::failure_json(output, "0.12.2");
  require(json.find("1.1234567890123457") != std::string::npos, "double precision lost");
  require(json.find("\"result_name\":\"ErrorSynchronizationCalculation\"") != std::string::npos, "result name missing");
  require(json.find("\"minimum_duration\":null") != std::string::npos, "optional duration missing");

  input.min_velocity = std::array<double, 6>{-0.1, -0.2, -0.3, -0.4, -0.5, -0.6};
  input.min_acceleration = std::array<double, 6>{-1., -2., -3., -4., -5., -6.};
  input.minimum_duration = 0.001;
  input.per_dof_control_interface = std::array<ruckig::ControlInterface, 6>{};
  (*input.per_dof_control_interface)[2] = ruckig::ControlInterface::Velocity;
  input.per_dof_synchronization = std::array<ruckig::Synchronization, 6>{};
  (*input.per_dof_synchronization)[4] = ruckig::Synchronization::None;
  input.enabled[3] = false;
  require(put(mailbox, input) && mailbox.take(output), "mailbox not reusable");
  require(output.min_velocity[5] == -0.6 && output.min_acceleration[4] == -5., "explicit limits lost");
  require(output.per_dof_control_interface[2] == static_cast<int>(ruckig::ControlInterface::Velocity), "per-axis interface lost");
  require(output.per_dof_synchronization[4] == static_cast<int>(ruckig::Synchronization::None), "per-axis sync lost");
  require(!output.enabled[3] && output.has_minimum_duration && output.minimum_duration == 0.001, "optional fields lost");
  output.current_velocity[0] = std::numeric_limits<double>::quiet_NaN();
  output.current_acceleration[1] = std::numeric_limits<double>::infinity();
  const auto exceptional_json = franka_stream::failure_json(output, "unknown");
  require(exceptional_json.find("\"NaN\"") != std::string::npos && exceptional_json.find("\"Infinity\"") != std::string::npos,
          "non-finite evidence must be strings, not invalid JSON tokens");

  // The reader and writer must never observe a partially replaced record.
  constexpr int records = 20000;
  std::atomic<bool> corrupt{false};
  std::thread producer([&] {
    for (int i = 1; i <= records; ++i) {
      auto next = sample(i);
      while (!put(mailbox, next)) std::this_thread::yield();
    }
  });
  std::thread consumer([&] {
    RuckigFailureSnapshot next;
    for (int i = 1; i <= records; ++i) {
      while (!mailbox.take(next)) std::this_thread::yield();
      for (size_t axis = 0; axis < 6; ++axis) {
        if (next.current_position[axis] != i || next.target_acceleration[axis] != i + 5.) corrupt = true;
      }
    }
  });
  producer.join();
  consumer.join();
  require(!corrupt, "torn or reordered record");
  std::cout << json << '\n' << exceptional_json << '\n';
  std::cout << "PASS failure snapshot: fixed copy, metadata, precision, non-finite JSON, 20000 concurrent records\n";
}
