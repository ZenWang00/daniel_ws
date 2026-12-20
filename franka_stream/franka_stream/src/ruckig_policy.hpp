#pragma once

#include <ruckig/ruckig.hpp>

namespace franka_stream {

inline void configure_ruckig_timing(ruckig::InputParameter<6>& input) {
  // Reach targets on a controller sample. Continuous synchronization can fail
  // at an almost-stationary endpoint with a duration far below one sample
  // (Ruckig ErrorSynchronizationCalculation, upstream issue #160). Discrete
  // duration retains Time synchronization and every velocity/acceleration/jerk
  // limit; it does not snap the state, ignore errors, or disable any robot check.
  input.duration_discretization = ruckig::DurationDiscretization::Discrete;
}

}  // namespace franka_stream
