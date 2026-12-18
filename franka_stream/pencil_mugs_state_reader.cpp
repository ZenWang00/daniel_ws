// Read-only joint / Cartesian state for an offline pencil-mug path check.
// No control, recovery, gripper motion, or configuration commands.
#include <franka/gripper.h>
#include <franka/robot.h>
#include <iomanip>
#include <iostream>
#include <stdexcept>

template <typename T> void array(const T& values) {
  std::cout << '[';
  for (std::size_t i = 0; i < values.size(); ++i) {
    if (i) std::cout << ',';
    std::cout << values[i];
  }
  std::cout << ']';
}

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  try {
    franka::Robot robot(argv[1], franka::RealtimeConfig::kIgnore);
    const auto state = robot.readOnce();
    franka::Gripper gripper(argv[1]);
    const auto fingers = gripper.readOnce();
    std::cout << std::setprecision(17) << "{\"q\":";
    array(state.q);
    std::cout << ",\"dq\":"; array(state.dq);
    std::cout << ",\"O_T_EE\":"; array(state.O_T_EE);
    std::cout << ",\"F_T_EE\":"; array(state.F_T_EE);
    std::cout << ",\"elbow\":"; array(state.elbow);
    std::cout << ",\"robot_mode\":" << static_cast<int>(state.robot_mode)
              << ",\"time_ms\":" << state.time.toMSec()
              << ",\"gripper_width_m\":" << fingers.width
              << ",\"gripper_is_grasped\":" << (fingers.is_grasped ? "true" : "false")
              << ",\"motion_commands_sent\":false}\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "Read-only state query failed: " << error.what() << '\n';
    return 1;
  }
}
