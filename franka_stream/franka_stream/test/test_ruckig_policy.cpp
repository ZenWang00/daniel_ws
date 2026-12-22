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

    ruckig::OutputParameter<6> output;
    const auto step = franka_stream::update_ruckig(otg, input, output);
    require(input.synchronization == ruckig::Synchronization::Time,
            "controller timing policy changed synchronization");
    require(step.result >= 0, "near-stationary calculation failed");
    require(step.used_discrete == (baseline < 0) && step.continuous_result == baseline,
            "Discrete must run only after a Continuous failure");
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

void test_station_failure() {
  // Exact input recorded on M70q at the end of the automatic turn, session ie5ulf80
  // (2026-12-22). rz needs 3.99999997 ms and Discrete asked for 4 samples.
  auto input = make_input();
  input.current_position = {0.21185980740751045, -0.61922442905247266, 0.42989067616817589,
                            0., 0., 0.};
  input.current_velocity = {-7.0889617845009283e-09, -1.5634488556541711e-08,
                            -4.245338318882616e-09, -1.9059935246571927e-05,
                            5.128183097696078e-06, 0.00040000000076307577};
  input.current_acceleration = {0., 0., 0., 0.05012863370219295, 7.011873997164741e-05,
                                -0.19999999872738794};
  input.target_position = {0.2118598073720932, -0.6192244291305542, 0.42989067614696197,
                           1.3764235078095485e-08, 5.875140159311981e-08,
                           5.333333507606738e-07};
  auto previous = input;
  previous.duration_discretization = ruckig::DurationDiscretization::Discrete;
  ruckig::Ruckig<6> old(.0010000000002037268), otg(.0010000000002037268);
  ruckig::OutputParameter<6> old_output, output;
  std::cout << "station_input discrete_result=" << static_cast<int>(old.update(previous, old_output))
            << '\n';
  require(franka_stream::update_ruckig(otg, input, output).result >= 0,
          "recorded station input still fails");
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

// The sequence that stopped the station: 50 Hz targets turning at 0.3 rad/s, or moving
// at 1 cm/s, that stop and stay fixed while the reference settles.
void test_turn_then_hold(int stops) {
  std::mt19937_64 generator(7);
  std::uniform_real_distribution<double> unit(-1., 1.);
  long steps = 0, discrete = 0;
  for (int stop = 0; stop < stops; ++stop) {
    const bool turn = stop % 4 != 0;
    ruckig::Ruckig<6> otg(.001);
    auto input = make_input();
    ruckig::OutputParameter<6> output;
    Eigen::Vector3d position(.21, -.62, .43), target_position = position;
    Eigen::Quaterniond orientation = rotation(Eigen::Vector3d(1.2, .3, -2.));
    Eigen::Quaterniond target_orientation = orientation;
    const Eigen::Vector3d axis =
        Eigen::Vector3d(unit(generator), unit(generator), unit(generator)).normalized();
    const double moving = .2 + .5 * std::abs(unit(generator));
    for (int tick = 0; tick < static_cast<int>((moving + .6) * 1000.); ++tick) {
      const double dt = tick % 400 == 399 ? .002 : .001 * (1. + 1e-7 * unit(generator));
      if (tick % 20 == 0 && tick * .001 < moving) {
        if (turn) target_orientation = (rotation(axis * .3 * .02) * target_orientation).normalized();
        else target_position += axis * .01 * .02;
      }
      const auto relative = rotation_vector(target_orientation * orientation.conjugate());
      for (size_t i = 0; i < 3; ++i) {
        input.current_position[i] = position[i];
        input.current_position[i + 3] = 0.;
        input.target_position[i] = target_position[i];
        input.target_position[i + 3] = relative[i];
      }
      otg.delta_time = dt;
      const auto step = franka_stream::update_ruckig(otg, input, output);
      require(step.result >= 0, "settling failed at stop " + std::to_string(stop));
      ++steps;
      discrete += step.used_discrete;
      for (size_t i = 0; i < 6; ++i) {
        require(std::abs(output.new_velocity[i]) <= input.max_velocity[i] + 1e-9 &&
                    std::abs(output.new_acceleration[i]) <= input.max_acceleration[i] + 1e-9 &&
                    std::abs(output.new_acceleration[i] - input.current_acceleration[i]) <=
                        input.max_jerk[i] * dt + 1e-8,
                "settling exceeded a limit");
      }
      for (size_t i = 0; i < 3; ++i) position[i] = output.new_position[i];
      orientation = (rotation(Eigen::Vector3d(output.new_position[3], output.new_position[4],
                                              output.new_position[5])) * orientation).normalized();
      input.current_velocity = output.new_velocity;
      input.current_acceleration = output.new_acceleration;
    }
    require((position - target_position).norm() < 1e-7 &&
                orientation.angularDistance(target_orientation) < 1e-7,
            "settling missed the target");
  }
  std::cout << "turn_then_hold stops=" << stops << " steps=" << steps
            << " discrete_steps=" << discrete << '\n';
}

void test_stream(int scenario, unsigned seed) {
  ruckig::Ruckig<6> otg(.001);
  auto input = make_input();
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
    const auto result = franka_stream::update_ruckig(otg, input, output).result;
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
  input.max_jerk[0] = -1.;
  ruckig::OutputParameter<6> output;
  const auto step = franka_stream::update_ruckig(otg, input, output);
  require(step.result == ruckig::Result::ErrorInvalidInput && !step.used_discrete,
          "invalid limits were not rejected at once");
}

}  // namespace

int main(int argc, char** argv) {
  try {
    test_near_stationary_synchronization();
    test_station_failure();
    test_turn_then_hold(argc > 1 ? std::stoi(argv[1]) : 1000);
    for (int scenario = 0; scenario < 4; ++scenario) {
      for (unsigned seed = 1; seed <= 4; ++seed) test_stream(scenario, seed);
    }
    test_invalid_limits_still_fail();
    std::cout << "PASS Ruckig policy: endpoint regressions, settling, idle, changed targets, "
                 "streaming, timeout braking and unchanged per-axis limits\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "FAIL " << error.what() << '\n';
    return 1;
  }
}
