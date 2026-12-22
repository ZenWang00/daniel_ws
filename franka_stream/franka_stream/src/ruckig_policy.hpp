#pragma once

#include <ruckig/ruckig.hpp>

namespace franka_stream {

struct RuckigStep {
  ruckig::Result result;             // the result to act on
  ruckig::Result continuous_result;  // the first attempt
  bool used_discrete = false;        // the first attempt failed and the second one ran
};

// One control step. The six axes must arrive together, and each duration mode has
// inputs near standstill for which Ruckig 0.9.2 finds no common duration (-111):
//   Continuous uses the exact minimum duration and can fail when almost nothing is
//     left to move (upstream issue #160).
//   Discrete rounds the duration up to a controller sample. It can fail when an axis
//     needs a hair less than a whole number of samples, because no profile exists
//     that is slower by only ~1e-11 s (station sessions ud22z85z and ie5ulf80).
// The same step is therefore calculated with Continuous first and, only after a
// numerical failure, with Discrete. Targets, Time synchronization and every
// velocity/acceleration/jerk limit are the same in both. Nothing is snapped or
// skipped: when both fail, or the input is invalid, the caller still gets the error.
inline RuckigStep update_ruckig(ruckig::Ruckig<6>& otg, ruckig::InputParameter<6>& input,
                                ruckig::OutputParameter<6>& output) {
  input.duration_discretization = ruckig::DurationDiscretization::Continuous;
  const auto first = otg.update(input, output);
  if (first != ruckig::Result::ErrorSynchronizationCalculation &&
      first != ruckig::Result::ErrorExecutionTimeCalculation) {
    return {first, first, false};
  }
  input.duration_discretization = ruckig::DurationDiscretization::Discrete;
  return {otg.update(input, output), first, true};
}

}  // namespace franka_stream
