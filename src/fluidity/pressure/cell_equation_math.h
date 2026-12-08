// The per-element formulas of the pressure equations: one connection, one cell, and the check after the solve.
//
// Purpose: give the one place that turns densities, distances and areas into what a connection passes per pascal,
//   and that corrects a face velocity and measures what is left of a cell's balance.
//
// Idea: a connection between two cells carries a face piece of open area A over a pressure distance d. The liquid
//   on that path has mass per area m' = face_density d, so a pressure difference of 1 Pa changes the velocity by
//   dt / m' in one step and the flow by A dt / m'. A cell may also be squeezed: its volume answers its pressure with
//   a squeeze allowance V / (K dt). After the pressure has corrected the velocities, the volume error of a cell is
//   what is left of its balance; it is 0 where the cell's equation holds exactly.
//   Precision: the plain formulas are used, with no check that a product is representable.
//
// Owns:    ConnectionCoefficients, ComputeFaceDensity, ComputeConnectionCoefficients, ComputeSqueezeAllowance,
//          ComputeVelocityAfterPressure, ComputeVolumeErrorOfCell, ComputeMaterialFaceCoefficients,
//          ComputeGasSqueezeAllowance, ComputeMaterialVelocityAfterPressure
// Uses:    math::kPositiveInfinity (base/scalar_math.h), FLUIDITY_CPU_AND_GPU (base/cpu_and_gpu.h)
// Used by: the pressure equations, which build each cell's equation and check the corrected velocities
// Read:    docs/method-paper/fluidity-method.typ <sec-pressure>

#pragma once

#include <cassert>

#include "fluidity/base/cpu_and_gpu.h"
#include "fluidity/base/scalar_math.h"

namespace fluidity::pressure {

// What one connection or material face passes per pascal.
//   flow_per_pressure = dt A^2 / m and velocity_per_pressure = dt A / m, with m the liquid mass on the path.
struct ConnectionCoefficients {
  double velocity_per_pressure = 0;  // (m/s)/Pa. Change of the face piece's velocity per 1 Pa across it in one step.
  double flow_per_pressure = 0;  // m3/(Pa s). Change of its flow per 1 Pa across it in one step.
};

// Computes the density of the liquid on the path between two cell centres, the two parts in series (kg/m3):
// (density_low distance_low + density_high distance_high) / (distance_low + distance_high).
//
// Two equal densities give that density.
//
// Requires: the densities are positive; the distances (m) are non-negative with a positive sum, each the part of
//   the pressure distance that lies in its cell.
//
// clang-tidy: the two cells follow each other as (density, distance) pairs, low then high; the swappable-parameters
// check flags the distance of the low cell and the density of the high cell.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
FLUIDITY_CPU_AND_GPU inline double
ComputeFaceDensity(double density_low, double distance_low, double density_high, double distance_high) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  assert(density_low > 0 && density_high > 0);
  assert(distance_low >= 0 && distance_high >= 0 && distance_low + distance_high > 0);
  const double mass_per_area_low = density_low * distance_low;
  const double mass_per_area_high = density_high * distance_high;
  return (mass_per_area_low + mass_per_area_high) / (distance_low + distance_high);
}

// Computes the coefficients of one connection: velocity_per_pressure = step_duration / (face_density
// pressure_distance) in (m/s)/Pa, and flow_per_pressure = open_area velocity_per_pressure in m3/(Pa s).
//
// Requires: open_area (m2) is non-negative; face_density (kg/m3), pressure_distance (m) and step_duration (s) are
//   positive and finite.
//
// clang-tidy: the area, the density, the distance and the duration are distinct quantities in the order of the
// formula; the swappable-parameters check flags the four doubles.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
FLUIDITY_CPU_AND_GPU inline ConnectionCoefficients
ComputeConnectionCoefficients(double open_area, double face_density, double pressure_distance, double step_duration) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  assert(open_area >= 0 && face_density > 0 && pressure_distance > 0 && step_duration > 0);
  const double velocity_per_pressure = step_duration / (face_density * pressure_distance);
  return {.velocity_per_pressure = velocity_per_pressure, .flow_per_pressure = open_area * velocity_per_pressure};
}

// Computes how much a cell may be squeezed, filled_volume / (bulk_stiffness step_duration), in m3/(Pa s). It is 0
// when bulk_stiffness is +infinity, a liquid that cannot be squeezed.
//
// Requires: filled_volume (m3) is non-negative; bulk_stiffness (Pa) is positive, possibly +infinity;
//   step_duration (s) is positive.
FLUIDITY_CPU_AND_GPU inline double
ComputeSqueezeAllowance(double filled_volume, double bulk_stiffness, double step_duration) {
  assert(filled_volume >= 0 && bulk_stiffness > 0 && step_duration > 0);
  if (bulk_stiffness == math::kPositiveInfinity) {
    return 0;
  }
  return filled_volume / (bulk_stiffness * step_duration);
}

// Computes the velocity of a face piece after the pressure has corrected it (m/s):
// velocity_before_pressure + velocity_per_pressure (pressure_low - pressure_high + pressure_jump).
// A higher pressure in the low cell pushes the velocity along low to high. At a missing end the caller passes the
// reference pressure of that end.
//
// Requires: velocity_per_pressure is in (m/s)/Pa; the pressures and pressure_jump are in Pa, all finite.
//
// clang-tidy: the velocity, its coefficient and the three pressure terms follow the formula; the
// swappable-parameters check flags the adjacent doubles.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
FLUIDITY_CPU_AND_GPU inline double ComputeVelocityAfterPressure(
    double velocity_before_pressure,
    double velocity_per_pressure,
    double pressure_low,
    double pressure_high,
    double pressure_jump
) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  const double lifted_pressure_difference = pressure_low - pressure_high + pressure_jump;
  return velocity_before_pressure + velocity_per_pressure * lifted_pressure_difference;
}

// Computes what is left of a cell's balance after the velocities are corrected (m3/s):
// flow_imbalance + added_volume_rate - squeeze_allowance (pressure - carried_pressure).
// It is 0 where the cell's equation holds exactly. When pressure equals carried_pressure the squeeze term cancels.
//
// Requires: flow_imbalance and added_volume_rate are in m3/s, computed from the corrected velocities;
//   squeeze_allowance is in m3/(Pa s); pressure and carried_pressure are in Pa.
//
// clang-tidy: the five terms follow the formula; the swappable-parameters check flags the adjacent doubles.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
FLUIDITY_CPU_AND_GPU inline double ComputeVolumeErrorOfCell(
    double flow_imbalance,
    double added_volume_rate,
    double squeeze_allowance,
    double pressure,
    double carried_pressure
) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  const double squeeze_flow = squeeze_allowance * (pressure - carried_pressure);
  return flow_imbalance + added_volume_rate - squeeze_flow;
}

// Computes the coefficients of one blocking-material face, whose blocked_area and face_mass replace the open area
// and the liquid mass of a connection: velocity_per_pressure = step_duration blocked_area / face_mass in (m/s)/Pa,
// and flow_per_pressure = step_duration blocked_area^2 / face_mass in m3/(Pa s). The flow carries the area twice:
// the pressure pushes the material through the area, and the moved material passes that area again as flow.
//
// Requires: blocked_area (m2), face_mass (kg) and step_duration (s) are positive and finite.
//
// clang-tidy: the area, the mass and the duration are distinct quantities in the order of the formula; the
// swappable-parameters check flags the three doubles.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
FLUIDITY_CPU_AND_GPU inline ConnectionCoefficients
ComputeMaterialFaceCoefficients(double blocked_area, double face_mass, double step_duration) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  assert(blocked_area > 0 && face_mass > 0 && step_duration > 0);
  const double velocity_per_pressure = step_duration * blocked_area / face_mass;
  return {.velocity_per_pressure = velocity_per_pressure, .flow_per_pressure = blocked_area * velocity_per_pressure};
}

// Computes how much a sealed gas blob may be squeezed, gas_volume / (heat_ratio background_pressure step_duration),
// in m3/(Pa s).
//
// Requires: gas_volume (m3) is non-negative; background_pressure (Pa absolute), heat_ratio (no unit) and
//   step_duration (s) are positive and finite.
//
// clang-tidy: the volume, the pressure, the ratio and the duration follow the formula; the swappable-parameters
// check flags the four doubles.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
FLUIDITY_CPU_AND_GPU inline double
ComputeGasSqueezeAllowance(double gas_volume, double background_pressure, double heat_ratio, double step_duration) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  assert(gas_volume >= 0 && background_pressure > 0 && heat_ratio > 0 && step_duration > 0);
  return gas_volume / (heat_ratio * background_pressure * step_duration);
}

// Computes the velocity of a blocking-material face after the pressure has pushed it (m/s):
// velocity_before_pressure + velocity_per_pressure (pressure_low - pressure_high). A higher pressure at the low end
// pushes the material along low to high. An unsolved end passes pressure 0.
//
// Requires: velocity_per_pressure is in (m/s)/Pa; the pressures are in Pa, all finite.
//
// clang-tidy: the velocity, its coefficient and the two pressures follow the formula; the swappable-parameters
// check flags the adjacent doubles.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
FLUIDITY_CPU_AND_GPU inline double ComputeMaterialVelocityAfterPressure(
    double velocity_before_pressure,
    double velocity_per_pressure,
    double pressure_low,
    double pressure_high
) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  return velocity_before_pressure + velocity_per_pressure * (pressure_low - pressure_high);
}

}  // namespace fluidity::pressure
