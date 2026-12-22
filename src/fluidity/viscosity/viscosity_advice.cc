#include "fluidity/viscosity/viscosity_advice.h"

#include <cassert>
#include <cmath>
#include <numbers>
#include <optional>

namespace fluidity::viscosity {

std::optional<double> ComputeViscosityToSmoothingRatio(double viscous_effect_per_step, double own_motion_kept) {
  assert(viscous_effect_per_step >= 0 && own_motion_kept >= 0 && own_motion_kept <= 1);
  // Step 1: pure FLIP keeps all its own motion, so the transfer smooths nothing and the ratio has no value.
  if (own_motion_kept == 1) {
    return std::nullopt;
  }
  // Step 2: r = nu / nu_num with nu_num = (1 - own_motion_kept) h^2 / (4 dt) and N = nu dt / h^2.
  return 4.0 * viscous_effect_per_step / (1.0 - own_motion_kept);
}

double ComputeFourCellFeatureChange(double viscosity, double density, double run_duration, double cell_width) {
  assert(viscosity >= 0 && density > 0 && run_duration >= 0 && cell_width > 0);
  // Step 1: D = nu T / h^2 with nu = viscosity / density.
  const double kinematic_viscosity = viscosity / density;
  const double diffusion_number = kinematic_viscosity * run_duration / (cell_width * cell_width);
  // Step 2: expm1 keeps every digit when the exponent is tiny; 1 - exp(-x) would cancel to the first digits of x.
  const double exponent = std::numbers::pi * std::numbers::pi * diffusion_number / 4.0;
  return -std::expm1(-exponent);
}

double ComputeReynoldsNumber(double viscosity, double density, double smallest_domain_extent, double gravity_size) {
  assert(viscosity > 0 && density > 0 && smallest_domain_extent > 0 && gravity_size >= 0);
  // Step 1: the speed of a fall over the smallest extent.
  const double fall_speed = std::sqrt(2.0 * gravity_size * smallest_domain_extent);
  // Step 2: Re = U L / nu with nu = viscosity / density.
  const double kinematic_viscosity = viscosity / density;
  return fall_speed * smallest_domain_extent / kinematic_viscosity;
}

}  // namespace fluidity::viscosity
