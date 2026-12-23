// The deformation rate points of the viscous operator, and the formulas of their weights.
//
// Purpose: name what one rate point is and give the one place that turns volumes and viscosities into the weight of
//   a stretch point, of a shear point and of a cell's mixed liquid, so the CPU and the GPU build the same numbers.
//
// Idea: the viscous force of a cell comes from the rate at which the liquid in it deforms. The module measures that
//   rate at rate points. A stretch point sits at a cell and measures the stretch along one axis. A shear point
//   measures the shear between two axes, either at a cell edge shared by cells of one size (edge shear point) or at
//   a cell centre from a local fit (fitted shear point). Each rate point is a sum of face velocities times
//   coefficients (1/m), plus the part of the rate that known velocities fix. Its weight (kg m2/s) says how much the
//   viscous work counts: 2 viscosity volume for a stretch point; 4 viscosity volume for a shear point, whose entry
//   appears twice in the deformation tensor. A shear point reads the liquid of four cell quarters that meet at an
//   edge. Their viscosity is the volume-weighted harmonic mean: the viscous stress of layers that shear in series
//   is the same through each, so their rates add up to the total rate, and the mean viscosity is the total volume
//   over the sum of volume over viscosity. A stiff layer beside a thin one then gives a thin result, as a spring in
//   series would. The viscosity of the liquid in one cell, made of several liquids, is the volume-weighted
//   arithmetic mean, because the liquids mix side by side in one place and add up their stresses.
//   Precision: the plain formulas are used, with no check that a product is representable.
//
// Owns:    kMaxFacesPerRatePoint, kMaxRatePointsPerCell, kSolidPlaneTolerance, RatePointKind, FaceCoefficient,
//          RatePointUse, DeformationRatePoint, ComputeStretchWeight, ComputeShearWeight, ComputeMixtureViscosity,
//          ComputeViscousEffectPerStep, kFirstMaterialUnknown
// Uses:    Axis (base/axis.h), CellId, FacePlaceIndex (grid/grid_ids.h), FLUIDITY_CPU_AND_GPU (base/cpu_and_gpu.h)
// Used by: the rate point builder, the viscous operator and the step's planner
// Read:    docs/method-paper/fluidity-method.typ <sec-viscosity-rate-points>

#pragma once

#include <cassert>
#include <cstdint>

#include "fluidity/base/axis.h"
#include "fluidity/base/cpu_and_gpu.h"
#include "fluidity/grid/grid_ids.h"

namespace fluidity::viscosity {

// The most face pieces one rate point reads: four on each side of a big cell.
inline constexpr int kMaxFacesPerRatePoint = 8;

// The most rate points one cell owns: 3 stretch points and 12 shear points (3 axis pairs, 4 quarters each).
inline constexpr int kMaxRatePointsPerCell = 15;

// No unit. A share of a cell width, a cell volume or a face area. A solid plane within this share of a cell width of
// a cell face plane lies on it (round-off of a position such as 0.1, which is not a binary number). A cell whose open
// volume share, and every face piece whose open area share, lies within it of 0 or 1 is not crossed by a solid. A
// face piece whose open area share is at most it is closed for the rate points.
inline constexpr double kSolidPlaneTolerance = 1.0e-9;

// What a rate point measures and where.
enum class RatePointKind : std::uint8_t {
  kStretch,  // Rate of stretch along one axis, at a cell. Papers: normal strain rate.
  kEdgeShear,  // Rate of shear between two axes, at a cell edge shared by same-size cells.
  kFittedShear,  // Rate of shear between two axes, at a cell centre, from a local fit.
};

// The first value of FaceCoefficient::face_piece_index that names a material face unknown, not a face place: the entry
// kFirstMaterialUnknown + m is the coefficient of the velocity w of material face m (the m-th entry of
// RatePointInputs::material_faces). No grid has that many face places, so a value at or above it is never a place.
inline constexpr std::uint32_t kFirstMaterialUnknown = 0x80000000U;

// One face piece of a rate point and the coefficient of its velocity. An entry at or above kFirstMaterialUnknown is the
// coefficient of a material face's velocity instead.
struct FaceCoefficient {
  grid::FacePlaceIndex face_piece_index{};  // Valid for one grid version only.
  double coefficient = 0;  // 1/m. Multiplies the face velocity.
};

// One use of a rate point by a face, an entry of the list by face: the index of the rate point and the stored
// coefficient it holds on that face. 16 bytes, as FaceCoefficient, so the list keeps its memory.
struct RatePointUse {
  std::uint32_t point_index = 0;  // Index into the rate point array.
  double coefficient = 0;  // Stored (scaled) coefficient, in 1/m times sqrt(step duration x point weight).
};
static_assert(sizeof(RatePointUse) == sizeof(FaceCoefficient), "the list by face keeps the memory of the coefficients");

// One entry of the deformation rate measured at one place. Papers: one matrix row of the strain operator. 40 bytes.
struct DeformationRatePoint {
  RatePointKind kind = RatePointKind::kStretch;
  Axis first_axis = Axis::kX;
  Axis second_axis = Axis::kX;  // Equal to first_axis for kStretch.
  grid::CellId cell{};  // Stable id of the active cell the rate point belongs to.
  std::int32_t first_coefficient = 0;  // Index into the coefficient array.
  std::int32_t coefficient_count = 0;  // 1..kMaxFacesPerRatePoint.
  double point_weight = 0;  // kg m2/s. 2 x viscosity x volume, doubled for shear.
  double rate_from_solids = 0;  // 1/s. The part of the rate fixed by known velocities.
};

// Computes the weight of a stretch point (kg m2/s): 2 x viscosity x filled_volume.
//
// Requires: viscosity (Pa s) and filled_volume (m3) are non-negative and finite.
FLUIDITY_CPU_AND_GPU inline double ComputeStretchWeight(double viscosity, double filled_volume) {
  assert(viscosity >= 0 && filled_volume >= 0);
  return 2.0 * viscosity * filled_volume;
}

// Computes the weight of a shear point over the four liquid quarters at one edge (kg m2/s):
// 4 x harmonic_mean_viscosity x total_volume, with harmonic_mean_viscosity = total_volume / sum(volume / viscosity)
// over the quarters that hold liquid. A quarter without liquid (volume 0) counts for nothing, whatever its viscosity.
//
// Example: volumes {1, 3, 0, 0} x 1e-6 m3 and viscosities {1, 10, 5, 5} Pa s give 4 (4 / 1.3) 4e-6 = 4.923e-5. The
// volume-weighted arithmetic mean, 7.75 Pa s, would give 1.24e-4.
//
// Returns 0 when no quarter holds liquid, and when a quarter that holds liquid has viscosity 0: that liquid has no
// viscous stress to carry, and the shear point is not made.
//
// Requires: the four volumes (m3) and viscosities (Pa s) are non-negative and finite.
// clang-tidy: the two arrays are plain C arrays because shared code may not use std::array on the device.
// NOLINTBEGIN(modernize-avoid-c-arrays)
FLUIDITY_CPU_AND_GPU inline double ComputeShearWeight(const double filled_volume[4], const double viscosity[4]) {
  // NOLINTEND(modernize-avoid-c-arrays)
  double total_volume = 0;
  double volume_over_viscosity = 0;
  for (int quarter = 0; quarter < 4; ++quarter) {
    assert(filled_volume[quarter] >= 0 && viscosity[quarter] >= 0);
    if (filled_volume[quarter] > 0) {
      if (viscosity[quarter] <= 0) {
        return 0.0;
      }
      total_volume += filled_volume[quarter];
      volume_over_viscosity += filled_volume[quarter] / viscosity[quarter];
    }
  }
  if (total_volume <= 0) {
    return 0.0;
  }
  const double harmonic_mean_viscosity = total_volume / volume_over_viscosity;
  return 4.0 * harmonic_mean_viscosity * total_volume;
}

// Computes the viscosity of the liquid of one cell (Pa s): the mean of the ingredients' viscosities weighted by their
// volumes, sum(volume viscosity) / sum(volume). Returns 0 for no ingredient or no volume.
//
// Requires: ingredient_volume (m3, or volume fractions: only their ratios count) and ingredient_viscosity (Pa s)
//   point to ingredient_count non-negative finite values each; ingredient_count is not negative.
//   The pointers may be null when ingredient_count is 0.
FLUIDITY_CPU_AND_GPU inline double
ComputeMixtureViscosity(const double* ingredient_volume, const double* ingredient_viscosity, int ingredient_count) {
  assert(ingredient_count >= 0);
  double total_volume = 0;
  double volume_times_viscosity = 0;
  for (int ingredient = 0; ingredient < ingredient_count; ++ingredient) {
    assert(ingredient_volume[ingredient] >= 0 && ingredient_viscosity[ingredient] >= 0);
    total_volume += ingredient_volume[ingredient];
    volume_times_viscosity += ingredient_volume[ingredient] * ingredient_viscosity[ingredient];
  }
  if (total_volume <= 0) {
    return 0.0;
  }
  return volume_times_viscosity / total_volume;
}

// Computes the diffusion number of a step, with no unit: viscosity (Pa s) x step_duration (s) / (density (kg/m3) x
// cell_width^2 (m2)). It says how far viscosity spreads a velocity in one step, in cell widths squared.
//
// Example: 1e-3 Pa s, 0.01 s, 1000 kg/m3 and 0.01 m give 1e-4.
//
// Requires: density and cell_width are positive; viscosity and step_duration are non-negative; all are finite.
//
// clang-tidy: the viscosity, the duration, the density and the width are distinct quantities in the order of the
// formula; the swappable-parameters check flags the four doubles.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
FLUIDITY_CPU_AND_GPU inline double
ComputeViscousEffectPerStep(double viscosity, double step_duration, double density, double cell_width) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  assert(viscosity >= 0 && step_duration >= 0 && density > 0 && cell_width > 0);
  return viscosity * step_duration / (density * cell_width * cell_width);
}

}  // namespace fluidity::viscosity
