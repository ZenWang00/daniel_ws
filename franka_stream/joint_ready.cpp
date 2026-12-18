// One-shot joint motion using libfranka's official example MotionGenerator.
// Planning is entirely offline. Only --execute can call robot.control().
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include <franka/exception.h>
#include <franka/robot.h>

#include "examples_common.h"

namespace {
using Joints = std::array<double, 7>;
constexpr double kStartTolerance = 0.01;
constexpr std::uint64_t kMaxPlanMilliseconds = 600000;

struct Options {
  std::string mode;
  std::string destination;
  double speed = 0.05;
  Joints start{};
  Joints target{};
};

struct Sample {
  double time_s;
  Joints q;
};

struct Plan {
  std::vector<Sample> samples;
  Joints max_speed{};
  double duration_s = 0.;
};

void usage(std::ostream& out) {
  out << "Usage:\n"
      << "  joint_ready --read-only HOST\n"
      << "  joint_ready --plan OUTPUT.json [--speed FACTOR] --start Q1 ... Q7 --target Q1 ... Q7\n"
      << "  joint_ready --execute HOST [--speed FACTOR] --start Q1 ... Q7 --target Q1 ... Q7\n"
      << "Angles are radians. --start must be the reviewed desired joint state q_d.\n"
      << "Speed defaults to 0.05; accepted range is (0, 0.05].\n"
      << "--execute performs exactly one motion, with no automatic error recovery,\n"
      << "collision/impedance configuration, or gripper commands.\n";
}

double number(const char* text) {
  std::size_t parsed = 0;
  const std::string input(text);
  const double result = std::stod(input, &parsed);
  if (parsed != input.size() || !std::isfinite(result)) {
    throw std::invalid_argument("Expected a finite number: " + input);
  }
  return result;
}

Options parse(int argc, char** argv) {
  if (argc < 3) throw std::invalid_argument("Missing mode or destination");
  Options options;
  options.mode = argv[1];
  options.destination = argv[2];
  if (options.mode == "--read-only") {
    if (argc != 3) throw std::invalid_argument("--read-only takes only HOST");
    return options;
  }
  if (options.mode != "--plan" && options.mode != "--execute") {
    throw std::invalid_argument("Explicit --plan, --read-only or --execute required");
  }
  bool have_start = false, have_target = false, have_speed = false;
  for (int i = 3; i < argc;) {
    const std::string flag = argv[i++];
    if (flag == "--speed" && !have_speed && i < argc) {
      options.speed = number(argv[i++]);
      have_speed = true;
    } else if ((flag == "--start" || flag == "--target") && i + 7 <= argc) {
      const bool is_start = flag == "--start";
      bool& present = is_start ? have_start : have_target;
      if (present) throw std::invalid_argument("Repeated " + flag);
      Joints& values = is_start ? options.start : options.target;
      for (double& value : values) value = number(argv[i++]);
      present = true;
    } else {
      throw std::invalid_argument("Unknown, repeated or incomplete argument: " + flag);
    }
  }
  if (!have_start || !have_target || options.speed <= 0. || options.speed > 0.05) {
    throw std::invalid_argument("Require --start, --target and speed in (0, 0.05]");
  }
  return options;
}

template <std::size_t N>
void array_json(std::ostream& out, const std::array<double, N>& values) {
  out << '[';
  for (std::size_t i = 0; i < N; ++i) {
    if (i) out << ',';
    out << values[i];
  }
  out << ']';
}

double max_error(const Joints& a, const Joints& b) {
  double result = 0.;
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
      throw std::runtime_error("Non-finite joint state");
    }
    result = std::max(result, std::abs(a[i] - b[i]));
  }
  return result;
}

Plan make_plan(const Options& options) {
  MotionGenerator generator(options.speed, options.target);
  franka::RobotState state{};
  state.q = options.start;
  state.q_d = options.start;
  Plan plan;
  Joints previous = options.start;
  for (std::uint64_t ms = 0; ms <= kMaxPlanMilliseconds; ++ms) {
    const auto command = generator(state, franka::Duration(ms == 0 ? 0 : 1));
    max_error(command.q, options.start);  // Check all generated values are finite.
    if (ms) {
      for (std::size_t i = 0; i < 7; ++i) {
        plan.max_speed[i] = std::max(plan.max_speed[i], std::abs(command.q[i] - previous[i]) / .001);
      }
    }
    if (ms % 10 == 0 || command.motion_finished) {
      plan.samples.push_back({static_cast<double>(ms) / 1000., command.q});
    }
    previous = command.q;
    if (command.motion_finished) {
      if (max_error(command.q, options.target) > 1e-9) {
        throw std::runtime_error("Offline generator did not finish at the target");
      }
      plan.duration_s = static_cast<double>(ms) / 1000.;
      return plan;
    }
  }
  throw std::runtime_error("Offline plan exceeded the 600 second duration limit");
}

void write_plan(const Options& options, const Plan& plan) {
  std::ofstream out(options.destination);
  if (!out) throw std::runtime_error("Cannot open plan output file");
  out << std::setprecision(17)
      << "{\"mode\":\"offline_plan\",\"motion_commands_sent\":false,\"speed_factor\":" << options.speed
      << ",\"integration_dt_s\":0.001,\"sample_dt_s\":0.01,\"duration_s\":" << plan.duration_s
      << ",\"start_q\":";
  array_json(out, options.start);
  out << ",\"target_q\":";
  array_json(out, options.target);
  out << ",\"max_sampled_joint_speed_rad_s\":";
  array_json(out, plan.max_speed);
  out << ",\"profile\":\"official MotionGenerator; execution additionally uses libfranka rate limiting and default low-pass filtering\",\"samples\":[\n";
  for (std::size_t i = 0; i < plan.samples.size(); ++i) {
    if (i) out << ",\n";
    out << "{\"time_s\":" << plan.samples[i].time_s << ",\"q\":";
    array_json(out, plan.samples[i].q);
    out << '}';
  }
  out << "\n]}\n";
  out.close();
  if (!out) throw std::runtime_error("Failed writing offline plan");
  std::cout << "Offline plan: " << plan.samples.size() << " samples, " << plan.duration_s << " s\n";
}

void write_state(const franka::RobotState& state, const char* phase = "read_only", bool moved = false) {
  std::cout << std::setprecision(17) << "{\"phase\":\"" << phase << "\",\"q\":";
  array_json(std::cout, state.q);
  std::cout << ",\"q_d\":";
  array_json(std::cout, state.q_d);
  std::cout << ",\"dq\":";
  array_json(std::cout, state.dq);
  std::cout << ",\"dq_d\":";
  array_json(std::cout, state.dq_d);
  std::cout << ",\"robot_mode\":" << static_cast<int>(state.robot_mode) << ",\"O_T_EE\":";
  array_json(std::cout, state.O_T_EE);
  std::cout << ",\"F_T_EE\":";
  array_json(std::cout, state.F_T_EE);
  std::cout << ",\"time_ms\":" << state.time.toMSec() << ",\"motion_commands_sent\":"
            << (moved ? "true" : "false") << "}\n" << std::flush;
}

void validate_start(const franka::RobotState& state, const Joints& approved) {
  if (max_error(state.q, approved) >= kStartTolerance ||
      max_error(state.q_d, approved) >= kStartTolerance) {
    throw std::runtime_error("Measured or desired starting joints differ from approved start by >= 0.01 rad");
  }
}

void execute(const Options& options, const Plan& plan) {
  franka::Robot robot(options.destination);
  const auto initial = robot.readOnce();
  if (initial.robot_mode != franka::RobotMode::kIdle) {
    throw std::runtime_error("Robot must already be Idle; no automatic recovery is performed");
  }
  validate_start(initial, options.start);
  write_state(initial, "execution_start");
  MotionGenerator generator(options.speed, options.target);
  bool first = true;
  double elapsed = 0.;
  auto callback = [&](const franka::RobotState& state, franka::Duration period) -> franka::JointPositions {
    if (first) {
      validate_start(state, options.start);
      first = false;
    }
    elapsed += period.toSec();
    if (elapsed > plan.duration_s + 2.) throw std::runtime_error("Joint motion exceeded its planned duration");
    // Match the offline q_d seed, rather than introducing an initial q-to-q_d jump.
    auto desired_seed = state;
    desired_seed.q = state.q_d;
    return generator(desired_seed, period);
  };
  robot.control(callback, franka::ControllerMode::kJointImpedance, true);
  const auto final = robot.readOnce();
  write_state(final, "execution_end", true);
  const double error = max_error(final.q, options.target);
  std::cout << std::setprecision(17) << "{\"complete\":" << (error < kStartTolerance ? "true" : "false")
            << ",\"target_max_error_rad\":" << error << ",\"q\":";
  array_json(std::cout, final.q);
  std::cout << "}\n";
  if (error >= kStartTolerance) throw std::runtime_error("Final joint error is >= 0.01 rad");
}
}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc == 2 && std::string(argv[1]) == "--help") {
      usage(std::cout);
      return 0;
    }
    const auto options = parse(argc, argv);
    if (options.mode == "--read-only") {
      franka::Robot robot(options.destination);
      write_state(robot.readOnce());
      return 0;
    }
    const auto plan = make_plan(options);
    if (options.mode == "--plan") {
      write_plan(options, plan);
    } else if (options.mode == "--execute") {
      execute(options, plan);
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "joint_ready: " << error.what() << '\n';
    return 2;
  }
}
