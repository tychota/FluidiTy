// The gas law of an enclosed air pocket, and the numbers the step takes from it.
//
// Purpose: give the one place that turns a pocket's volume into its pressure, and the formulas for its gas amount,
//   its equivalent radius and its step limit.
//
// Idea: an enclosed pocket holds a fixed amount of gas that is squeezed without heat flowing in or out, so
//   pressure V^heat_ratio stays constant. Its pressure follows from its volume. The gas amount V p^(1 / heat_ratio)
//   is the quantity that adds when two pockets merge. A pocket is as stiff as a sphere of the same volume, so its
//   equivalent radius sets the shortest time in which it can ring: a longer step would skip past a swing of the
//   pocket's volume.
//   Precision: the plain formulas are used. The expm1 and log1p paths for a small compression are not ported,
//   because the digits they keep are far below what the pressure equations resolve.
//
// Owns:    ComputeAirPocketPressure, ComputeGasAmount, ComputeEquivalentRadius, ComputeAirPocketStepLimit
// Uses:    math::Pow, math::Cbrt, math::Sqrt (base/scalar_math.h), FLUIDITY_CPU_AND_GPU (base/cpu_and_gpu.h)
// Used by: the air pocket stage, which sets the pressure above atmosphere of each enclosed resolved pocket and
//   checks the step against the limit
// Read:    docs/method-paper/fluidity-method.typ <sec-pressure>

#pragma once

#include <cassert>
#include <numbers>

#include "fluidity/base/cpu_and_gpu.h"
#include "fluidity/base/scalar_math.h"

namespace fluidity::pressure {

// Computes the absolute pressure of an enclosed pocket: rest_pressure * (rest_volume / air_volume)^heat_ratio.
// Requires: rest_volume, rest_pressure, air_volume and heat_ratio are finite and positive. rest_volume and
//   air_volume are in m3, rest_pressure in Pa, heat_ratio has no unit.
// Returns: the pressure in Pa, absolute. Subtract the atmosphere pressure for the pressure above atmosphere.
// Example: halving the volume of a pocket at 101325 Pa with heat_ratio 1.4 gives 101325 * 2^1.4 Pa.
FLUIDITY_CPU_AND_GPU inline double
ComputeAirPocketPressure(double rest_volume, double rest_pressure, double air_volume, double heat_ratio) {
  assert(math::IsFinite(rest_volume) && rest_volume > 0);
  assert(math::IsFinite(rest_pressure) && rest_pressure > 0);
  assert(math::IsFinite(air_volume) && air_volume > 0);
  assert(math::IsFinite(heat_ratio) && heat_ratio > 0);
  return rest_pressure * math::Pow(rest_volume / air_volume, heat_ratio);
}

// Computes the gas amount of a pocket: V p^(1 / heat_ratio), in m3 Pa^(1/heat_ratio). Two pockets that merge
// hold the sum of their amounts.
// Requires: volume (m3) and pressure (Pa, absolute) and heat_ratio (no unit) are finite and positive.
// Example: (1e-3 m3, 101325 Pa) and (2e-3 m3, 120000 Pa) merge into the sum of their two amounts.
FLUIDITY_CPU_AND_GPU inline double ComputeGasAmount(double volume, double pressure, double heat_ratio) {
  assert(math::IsFinite(volume) && volume > 0);
  assert(math::IsFinite(pressure) && pressure > 0);
  assert(math::IsFinite(heat_ratio) && heat_ratio > 0);
  return volume * math::Pow(pressure, 1 / heat_ratio);
}

// Computes the radius of the sphere that has the volume: cbrt(3 V / (4 pi)), in m.
// Requires: volume is finite and not negative, in m3.
// Example: 4 pi 0.02^3 / 3 m3 gives 0.02 m.
FLUIDITY_CPU_AND_GPU inline double ComputeEquivalentRadius(double volume) {
  assert(math::IsFinite(volume) && volume >= 0);
  return math::Cbrt(3 * volume / (4 * std::numbers::pi));
}

// Computes the longest step an enclosed pocket allows: 0.5 radius sqrt(liquid_density / (3 heat_ratio pressure)),
// in s.
// Requires: equivalent_radius (m) is finite and not negative; liquid_density (kg/m3), pressure (Pa, absolute) and
//   heat_ratio (no unit) are finite and positive.
// Example: radius 0.02 m, 1000 kg/m3, 101325 Pa and heat_ratio 1.4 give 4.8474914e-4 s.
// clang-tidy: the swappable-parameters check flags the three adjacent doubles that follow the order of the formula.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
FLUIDITY_CPU_AND_GPU inline double
ComputeAirPocketStepLimit(double equivalent_radius, double liquid_density, double pressure, double heat_ratio) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  assert(math::IsFinite(equivalent_radius) && equivalent_radius >= 0);
  assert(math::IsFinite(liquid_density) && liquid_density > 0);
  assert(math::IsFinite(pressure) && pressure > 0);
  assert(math::IsFinite(heat_ratio) && heat_ratio > 0);
  return 0.5 * equivalent_radius * math::Sqrt(liquid_density / (3 * heat_ratio * pressure));
}

}  // namespace fluidity::pressure
