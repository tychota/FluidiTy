// The numbers behind the advice to set a liquid's viscosity to 0.
//
// Purpose: tell the step's planner whether a viscosity is visible next to the smoothing the particle-grid transfer
//   already applies, and how large the flow is. Nothing in the viscous solve depends on these numbers.
//
// Idea: two judgments decide the advice. The ratio of the physical viscosity to the transfer's own smoothing must
//   reach kNegligibleViscosityRatio, and the smallest feature a transfer keeps, a sine
//   kSmallestVisibleWavelengthInCells cells long, must decay by at least kNegligibleViscousChange over the run. The
//   planner advises 0 when either figure is below its threshold. The Reynolds number is printed for information only.
//   The smoothing formula is this project's derivation from the XPIC filter analysis, not a figure from the literature.
//
// Words:
//   own_motion_kept  the share of its own velocity a particle keeps in the transfer; 0 takes the grid value alone, 1
//   keeps all of its own motion (pure FLIP)
// Owns:    kNegligibleViscosityRatio, kSmallestVisibleWavelengthInCells, kNegligibleViscousChange,
//          ComputeViscosityToSmoothingRatio, ComputeFourCellFeatureChange, ComputeReynoldsNumber
// Uses:    CPU-only guard (base/cpu_only.h)
// Used by: the step's planner
// Read:    docs/method-paper/fluidity-method.typ <sec-viscosity-advice>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <optional>

namespace fluidity::viscosity {

// Judgments (literature-practice.md topic 1), not measured values.
// Advise 0 below: total damping changes by less than 10 %.
inline constexpr double kNegligibleViscosityRatio = 0.1;
// The transfer removes the 2-cell mode (XPIC).
inline constexpr double kSmallestVisibleWavelengthInCells = 4;
// Advise 0 below: a 4-cell feature changes by less than 1 %.
inline constexpr double kNegligibleViscousChange = 0.01;

// Returns the physical viscosity over the transfer's own smoothing, r = 4 N / (1 - own_motion_kept). No unit.
// N = viscous_effect_per_step (ComputeViscousEffectPerStep at the smallest cell and the largest step);
// own_motion_kept is that of the liquid (the share of its own velocity a particle keeps; 0 takes the grid value alone).
// The smoothing nu_num = (1 - own_motion_kept) h^2 / (4 dt) is this project's derivation from the XPIC filter analysis
// (design section 5.8), not a figure from the literature. With the largest step nu_num is smallest, so r is an upper
// bound over the run (the cautious side). Empty when own_motion_kept == 1: pure FLIP has no smoothing figure. Example:
// N 1e-4, own_motion_kept 0.95 gives 0.008. Requires: viscous_effect_per_step >= 0, 0 <= own_motion_kept <= 1 (debug
// assertion).
std::optional<double> ComputeViscosityToSmoothingRatio(double viscous_effect_per_step, double own_motion_kept);

// Returns the share, 0 to 1 and without unit, by which a sine feature kSmallestVisibleWavelengthInCells cells long
// decays over the run: -expm1(-kappa^2 nu T), kappa = 2 pi / (4 h), so -expm1(-pi^2 D / 4) with D = nu T / h^2 and
// nu = viscosity / density. Example: 1e-3 Pa s, 1000 kg/m3, T 10 s, h 0.01 m: D 0.1, 0.2186563. The advice threshold
// 0.01 is D = 4.0732477e-3.
// Requires: viscosity >= 0, density > 0, run_duration >= 0, cell_width > 0 (debug assertion).
double ComputeFourCellFeatureChange(double viscosity, double density, double run_duration, double cell_width);

// Returns Re = U L / nu, without unit, with U = sqrt(2 g L) (the speed of a fall over the box's smallest extent L)
// and nu = viscosity / density. Printed for information only. Example: water (1e-3 Pa s, 1000 kg/m3), L 1 m,
// g 9.81: 4.43e6.
// Requires: viscosity > 0, density > 0, smallest_domain_extent > 0, gravity_size >= 0 (debug assertion).
double ComputeReynoldsNumber(double viscosity, double density, double smallest_domain_extent, double gravity_size);

}  // namespace fluidity::viscosity
