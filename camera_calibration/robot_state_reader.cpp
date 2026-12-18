// Read-only, finite-duration libfranka state stream for calibration observations.
#include <franka/robot.h>
#include <franka/robot_state.h>

#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

int main(int argc, char** argv) {
  if (argc < 2 || argc > 3) {
    std::cerr << "Usage: robot_state_reader ROBOT_IP [DURATION_SECONDS (0,120]]\n";
    return 2;
  }
  try {
    double duration_s = 30.0;
    if (argc == 3) {
      std::size_t consumed = 0;
      duration_s = std::stod(argv[2], &consumed);
      if (consumed != std::string(argv[2]).size()) {
        throw std::invalid_argument("Invalid duration");
      }
    }
    if (!std::isfinite(duration_s) || duration_s <= 0.0 || duration_s > 120.0) {
      throw std::invalid_argument("Duration must be greater than 0 and at most 120 seconds");
    }
    franka::Robot robot(argv[1], franka::RealtimeConfig::kIgnore);
    using Clock = std::chrono::steady_clock;
    const auto started = Clock::now();
    auto last_emit = started - std::chrono::milliseconds(10);
    std::cout << std::setprecision(17);
    robot.read([&](const franka::RobotState& state) {
      const auto now = Clock::now();
      if (std::chrono::duration<double>(now - started).count() >= duration_s) {
        return false;
      }
      if (now - last_emit >= std::chrono::milliseconds(10)) {
        std::cout << "{\"O_T_EE\":[";
        for (std::size_t index = 0; index < state.O_T_EE.size(); ++index) {
          if (index != 0) std::cout << ',';
          std::cout << state.O_T_EE[index];
        }
        std::cout << "],\"F_T_EE\":[";
        for (std::size_t index = 0; index < state.F_T_EE.size(); ++index) {
          if (index != 0) std::cout << ',';
          std::cout << state.F_T_EE[index];
        }
        std::cout << "],\"time_ms\":" << state.time.toMSec()
                  << ",\"robot_mode\":" << static_cast<int>(state.robot_mode)
                  << ",\"is_idle\":"
                  << (state.robot_mode == franka::RobotMode::kIdle ? "true" : "false")
                  << '}' << std::endl;
        if (!std::cout) throw std::runtime_error("State output stream closed");
        last_emit = now;
      }
      return true;
    });
    return 0;
  } catch (const std::exception& exception) {
    std::cerr << "Read-only robot state stream failed: " << exception.what() << '\n';
    return 1;
  }
}
