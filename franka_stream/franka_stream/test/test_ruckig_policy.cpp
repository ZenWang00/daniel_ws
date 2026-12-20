#include "../src/ruckig_policy.hpp"

#include <Eigen/Geometry>

#include <array>
#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>

namespace {

void require(bool condition, const std::string& message) {
  if (!condition) throw std::runtime_error(message);
}

ruckig::InputParameter<6> make_input() {
  ruckig::InputParameter<6> input;
  input.max_velocity = {.3, .3, .3, 1., 1., 1.};
  input.max_acceleration = {2., 2., 2., 5., 5., 5.};
  input.max_jerk = {30., 30., 30., 50., 50., 50.};
  return input;
}

void test_near_stationary_synchronization() {
  // The first input is the public upstream #160 reproduction, with the
  // controller's limits; the second translates it into our positive-X workspace.
  // These are numerical test inputs, not a reconstruction of a hardware fault.
  for (bool workspace_position : {false, true}) {
    ruckig::Ruckig<6> otg(.001);
    auto input = make_input();
    input.current_position = {
        -.04895883258572608, .1992637939208025, -.2914660630142018, 0., 0., 0.};
    input.target_position = {
        -.04895883258572691, .1992637939208025, -.2914660630142018, 0., 0., 0.};
    if (workspace_position) {
      input.current_position = {.282, -.244, .449, 0., 0., 0.};
      input.target_position = {.282 - 8.3e-16, -.244, .449, 0., 0., 0.};
    }
    input.current_velocity = {
        1.425883388427091e-14, -9.520201039439915e-20, -9.656571194417352e-20,
        0., 0., 0.};
    input.current_acceleration = {-2.370282711878416e-12, 0., 3.469446951953614e-18,
                                  0., 0., 0.};
    // Older Ruckig exposes a non-template member; newer versions provide a
    // defaulted template. The ordinary call supports both for this valid input.
    require(otg.validate_input(input, true, true), "near-stationary input invalid");

    ruckig::Trajectory<6> continuous;
    const auto baseline = otg.calculate(input, continuous);
    // A later upstream version may fix the continuous case. The production
    // policy must work either way, so don't require a bug in a future library.
    require(baseline >= 0 || baseline == ruckig::Result::ErrorSynchronizationCalculation,
            "unexpected continuous baseline error");
    std::cout << "near_stationary continuous_result=" << static_cast<int>(baseline)
              << " workspace_position=" << workspace_position << '\n';

    franka_stream::configure_ruckig_timing(input);
    require(input.synchronization == ruckig::Synchronization::Time,
            "controller timing policy changed synchronization");
    ruckig::OutputParameter<6> output;
    require(otg.update(input, output) >= 0, "discrete near-stationary calculation failed");
    require(output.trajectory.get_duration() >= .001 - 1e-12,
            "near-stationary trajectory shorter than a controller sample");
    for (size_t i = 0; i < 6; ++i) {
      require(std::abs(output.new_position[i] - input.target_position[i]) < 1e-12,
              "near-stationary endpoint not reached");
      require(std::abs(output.new_velocity[i]) < 1e-10,
              "near-stationary endpoint not at rest");
      require(std::abs(output.new_acceleration[i]) < 1e-10,
              "near-stationary endpoint retains acceleration");
    }
  }
}

Eigen::Vector3d rotation_vector(Eigen::Quaterniond q) {
  if (q.w() < 0.) q.coeffs() *= -1.;
  const double sine = q.vec().norm();
  if (sine < 1e-12) return 2. * q.vec();
  return q.vec() / sine * 2. * std::atan2(sine, q.w());
}

Eigen::Quaterniond rotation(const Eigen::Vector3d& r) {
  const double angle = r.norm();
  if (angle < 1e-12) return Eigen::Quaterniond::Identity();
  return Eigen::Quaterniond(Eigen::AngleAxisd(angle, r / angle));
}

void test_stream(int scenario, unsigned seed) {
  ruckig::Ruckig<6> otg(.001);
  auto input = make_input();
  franka_stream::configure_ruckig_timing(input);
  ruckig::OutputParameter<6> output;
  Eigen::Vector3d position(.17, -.265, .402), target_position = position;
  Eigen::Quaterniond orientation(Eigen::AngleAxisd(2.7, Eigen::Vector3d(.3, .4, .5).normalized()));
  Eigen::Quaterniond target_orientation = orientation;
  const auto initial_position = position;
  const auto initial_orientation = orientation;
  std::mt19937 generator(seed);
  std::uniform_real_distribution<double> unit(-1., 1.);
  double elapsed = 0., last_target = -1.;
  double maximum_movement = 0.;

  for (int tick = 0; tick < 6000; ++tick) {
    // Exercise varying robot-clock increments and a few missed host cycles.
    const double dt = tick % 503 == 0 ? .008 : .001 * (1. + .15 * unit(generator));
    elapsed += dt;
    if (scenario != 0 && tick >= 1000 && tick < 4000 && tick % 20 == 0) {
      if (scenario == 1) {
        target_position = initial_position + Eigen::Vector3d(.01, -.01, .005);
        target_orientation = rotation(Eigen::Vector3d(.01, -.01, .005)) * initial_orientation;
      } else if (scenario == 2) {
        target_position = position + Eigen::Vector3d(.0006 * std::cos(elapsed),
                                                    .0006 * std::sin(elapsed), -.0001);
        target_orientation = rotation(Eigen::Vector3d(.001 * std::sin(elapsed), 0.,
                                                       .001 * std::cos(elapsed))) * orientation;
      } else {
        target_position = position + Eigen::Vector3d(.03 * unit(generator),
                                                    .03 * unit(generator), .01 * unit(generator));
        target_orientation = rotation(Eigen::Vector3d(.03 * unit(generator),
                                                       .03 * unit(generator), .03 * unit(generator))) *
                             orientation;
      }
      last_target = elapsed;
    }
    const bool fresh = last_target > 0. && elapsed - last_target <= .2;
    const auto relative_rotation = rotation_vector(target_orientation * orientation.conjugate());
    for (size_t i = 0; i < 3; ++i) {
      input.current_position[i] = position[i];
      input.current_position[i + 3] = 0.;
      input.target_position[i] = target_position[i];
      input.target_position[i + 3] = relative_rotation[i];
    }
    input.control_interface = fresh ? ruckig::ControlInterface::Position
                                    : ruckig::ControlInterface::Velocity;
    otg.delta_time = dt;
    const auto result = otg.update(input, output);
    require(result >= 0, "stream calculation failed scenario=" + std::to_string(scenario));
    for (size_t i = 0; i < 6; ++i) {
      require(std::isfinite(output.new_position[i]) && std::isfinite(output.new_velocity[i]) &&
                  std::isfinite(output.new_acceleration[i]), "stream output is nonfinite");
      require(std::abs(output.new_velocity[i]) <= input.max_velocity[i] + 1e-9,
              "stream velocity limit exceeded");
      require(std::abs(output.new_acceleration[i]) <= input.max_acceleration[i] + 1e-9,
              "stream acceleration limit exceeded");
      require(std::abs(output.new_acceleration[i] - input.current_acceleration[i]) <=
                  input.max_jerk[i] * dt + 1e-8, "stream jerk limit exceeded");
      require(std::abs(output.new_position[i] - input.current_position[i]) <=
                  input.max_velocity[i] * dt + 1e-8, "stream position increment exceeded limit");
    }
    for (size_t i = 0; i < 3; ++i) position[i] = output.new_position[i];
    orientation = (rotation(Eigen::Vector3d(output.new_position[3], output.new_position[4],
                                            output.new_position[5])) * orientation).normalized();
    input.current_velocity = output.new_velocity;
    input.current_acceleration = output.new_acceleration;
    if (!fresh) {
      target_position = position;
      target_orientation = orientation;
    }
    maximum_movement = std::max(maximum_movement, (position - initial_position).norm());
  }
  require(input.control_interface == ruckig::ControlInterface::Velocity,
          "expired stream did not use braking interface");
  for (size_t i = 0; i < 6; ++i) {
    require(std::abs(input.current_velocity[i]) < 1e-9, "stream did not stop after timeout");
    require(std::abs(input.current_acceleration[i]) < 1e-9, "stream stop retains acceleration");
  }
  require(scenario == 0 ? maximum_movement < 1e-12 : maximum_movement > 1e-4,
          "idle/moving stream behavior changed");
}

void test_invalid_limits_still_fail() {
  ruckig::Ruckig<6> otg(.001);
  auto input = make_input();
  franka_stream::configure_ruckig_timing(input);
  input.max_jerk[0] = -1.;
  ruckig::OutputParameter<6> output;
  require(otg.update(input, output) == ruckig::Result::ErrorInvalidInput,
          "invalid limits were not rejected");
}

}  // namespace

int main() {
  try {
    test_near_stationary_synchronization();
    for (int scenario = 0; scenario < 4; ++scenario) {
      for (unsigned seed = 1; seed <= 4; ++seed) test_stream(scenario, seed);
    }
    test_invalid_limits_still_fail();
    std::cout << "PASS discrete timing: endpoint regression, idle, changed targets, "
                 "streaming, timeout braking and unchanged per-axis limits\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "FAIL " << error.what() << '\n';
    return 1;
  }
}
