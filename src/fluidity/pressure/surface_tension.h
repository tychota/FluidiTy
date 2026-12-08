// The curvature of the liquid surface at a cell, and the longest step surface tension allows.
//
// Purpose: give the one place that turns the distance to the liquid surface around a cell into its curvature, and
//   the one formula for the step limit of surface tension.
//
// Idea: the distance to the surface is a field whose zero level is the surface. Its curvature at a surface cell is
//   the sum of the rates at which its unit gradient spreads along the axes, which centred differences give from the
//   cell's centre and 18 points around it. Those curvature points lie at the cell's own width, also beside a cell
//   of another size level: they are points, not neighbour cells. They are the 6 face points and the 12 edge points
//   of the 3 x 3 x 3 block around the centre, in the order z, then y, then x, with offsets -1, 0, 1 each; the 8
//   corners are not needed. The curvature is the sum over the axes of (H_aa - n_a (H n)_a) / |g|, with g the
//   gradient, H the matrix of second derivatives and n = g / |g|. It is 2 / R on a sphere of radius R and 0 on a
//   plane. Surface tension also limits the step: a capillary wave of wavelength 2 w would otherwise grow without
//   bound.
//
// Owns:    DistancesAtCurvaturePoints, kMinSurfaceGradient, kMinAirGradientLength, kCurvaturePointCount,
//          ToCurvaturePointOffset, ComputeCurvaturePointGradientLength, ComputeSurfaceCurvature,
//          ComputeSurfaceTensionStepLimit
// Uses:    CellPlaceIndex, CellCoord (grid/grid_ids.h), PressureError (pressure/pressure_error.h), math::Sqrt,
//          math::IsFinite (base/scalar_math.h), FLUIDITY_CPU_AND_GPU (base/cpu_and_gpu.h)
// Used by: FindLiquidSurface, which stores the curvature of each surface cell, and the step limit check
// Read:    docs/method-paper/fluidity-method.typ <sec-liquid-surface>

#pragma once

#include <cassert>
#include <cstddef>
#include <numbers>

#include "fluidity/base/cpu_and_gpu.h"
#include "fluidity/base/scalar_math.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/pressure/pressure_error.h"

namespace fluidity::pressure {

// The number of curvature points of a cell: 18.
inline constexpr int kCurvaturePointCount = 18;

// The number of distances a curvature record holds: the cell's centre and its 18 curvature points.
inline constexpr int kCurvatureValueCount = kCurvaturePointCount + 1;

// No unit. A gradient shorter than this has no direction: ComputeSurfaceCurvature gives kSurfaceDirectionUnclear.
inline constexpr double kMinSurfaceGradient = 1e-8;

// No unit. An air cell takes a curvature only when the gradient of its distance field, from its 6 face points, is at
// least this long. The gradient of a distance field has length 1, and the curvature points' own error on a curved
// surface is small (on a sphere of 8 widths radius the length is at least 0.993). The curvature points of an air cell
// reach one cell farther from the surface than those of a liquid cell, so near a second surface they span the kink of
// the field, where the length falls: for two drops of 8 widths radius it is 0.08 at the worst air cell when the drops
// are 1 width apart, 0.37 at 1.5 widths, 0.5 at 2 and 0.75 at 2.5, and the curvature there is not the curvature of
// either surface
// (-22,800 1/m where 2 / R is 250 1/m). Of an exact distance field (|x| - R), 0.9 keeps every cell of a clean field
// with room to spare and drops those cells. The smoothed particle distance that particles give (pressure/
// smoothed_distance_math.h) is a distance to within a few hundredths of a width near the surface: on a drop of 8 and of
// 16 widths radius from particles every air cell beside the surface has a gradient length of 0.94 to 1.06 and passes.
// Where the smoothing reads two surfaces within 4 widths of each other the length falls and the guard drops the cell:
// see the entry "The limit of a smoothed particle distance" in docs/known-open-physics.md.
inline constexpr double kMinAirGradientLength = 0.9;

// The distances around one surface cell: the smoothed particle distance (pressure/smoothed_distance_math.h) at the
// cell's centre and at its 18 curvature points, all read from the liquid in a ball of 4 widths of the cell around the
// point, so the second differences of ComputeSurfaceCurvature read one field. The CUDA compiler does not index a
// std::array, so the 18 values are a plain C array.
// NOLINTBEGIN(modernize-avoid-c-arrays)
struct DistancesAtCurvaturePoints {
  grid::CellPlaceIndex cell_index;  // The surface cell, valid for one grid version only.
  // m, the distance at the cell centre. It is the second difference's own centre. The weight of the curvatures at the
  // crossing of a liquid-to-air connection comes from the centres of both cells' records when both stay on the sides
  // of the present classification, else from both present centres (ComputeShareCentreDistances), so a share never
  // mixes two fields; a cell's own second differences always use its record's centre.
  double centre_distance;
  // m, distance_to_surface at each curvature point, in the order of ToCurvaturePointOffset.
  double distance[kCurvaturePointCount];
};
// NOLINTEND(modernize-avoid-c-arrays)
// A GPU half writes this record and the CPU reads it back: cell_index at 0, centre_distance at 8, distance at 16.
static_assert(sizeof(DistancesAtCurvaturePoints) == 160, "the CPU and the GPU read one layout");
static_assert(offsetof(DistancesAtCurvaturePoints, centre_distance) == 8, "the CPU and the GPU read one layout");
static_assert(offsetof(DistancesAtCurvaturePoints, distance) == 16, "the CPU and the GPU read one layout");

// The offset of curvature point `point` from the cell's centre, in units of the cell's width. Each coordinate is in
// {-1, 0, 1}. The points go by z, then y, then x, and leave out the centre and the 8 corners. The lowest layer
// (z = -1) holds points 0..4: (0,-1,-1), (-1,0,-1), (0,0,-1), (1,0,-1), (0,1,-1). The middle layer (z = 0) holds
// points 5..12: (-1,-1,0), (0,-1,0), (1,-1,0), (-1,0,0), (1,0,0), (-1,1,0), (0,1,0), (1,1,0). The top layer (z = 1)
// holds points 13..17 like the lowest.
// Requires: 0 <= point < kCurvaturePointCount.
// Example: ToCurvaturePointOffset(2) is {x = 0, y = 0, z = -1}.
FLUIDITY_CPU_AND_GPU constexpr grid::CellCoord ToCurvaturePointOffset(int point) noexcept {
  assert(point >= 0 && point < kCurvaturePointCount);
  // Walk the 27 offsets by z, then y, then x; count only the points, skipping the centre (no nonzero coordinate) and
  // the corners (three nonzero coordinates). No table: GPU code cannot read a namespace-scope array.
  int next_point = 0;
  for (int offset_number = 0; offset_number < 27; ++offset_number) {
    const int dx = offset_number % 3 - 1;
    const int dy = (offset_number / 3) % 3 - 1;
    const int dz = offset_number / 9 - 1;
    const int nonzero_count = (dx != 0 ? 1 : 0) + (dy != 0 ? 1 : 0) + (dz != 0 ? 1 : 0);
    if (nonzero_count != 1 && nonzero_count != 2) {
      continue;
    }
    if (next_point == point) {
      return {.x = dx, .y = dy, .z = dz};
    }
    ++next_point;
  }
  return {.x = 0, .y = 0, .z = 0};
}

// Computes the length of the gradient of the distance field at a cell, in no unit: g = (d(+a) - d(-a)) / (2 w) on each
// axis a from the 6 face points, as ComputeSurfaceCurvature takes it, and |g|.
// Requires: distance holds the 18 values at the curvature points in the order of ToCurvaturePointOffset (m);
//   cell_width > 0 (m).
// Returns: |g|, NaN when a face point is NaN.
// Example: the distances x - 0.5 m of a plane normal to x, at 8 widths of 0.05 m: 1.
// NOLINTBEGIN(modernize-avoid-c-arrays)
FLUIDITY_CPU_AND_GPU inline double
ComputeCurvaturePointGradientLength(const double distance[kCurvaturePointCount], double cell_width) {
  assert(cell_width > 0);
  double gradient[3] = {0, 0, 0};
  for (int point = 0; point < kCurvaturePointCount; ++point) {
    const grid::CellCoord offset = ToCurvaturePointOffset(point);
    const int step[3] = {offset.x, offset.y, offset.z};
    const int nonzero_count = (step[0] != 0 ? 1 : 0) + (step[1] != 0 ? 1 : 0) + (step[2] != 0 ? 1 : 0);
    if (nonzero_count != 1) {
      continue;
    }
    for (int axis = 0; axis < 3; ++axis) {
      if (step[axis] != 0) {
        gradient[axis] += step[axis] * distance[point] / (2 * cell_width);
      }
    }
  }
  return math::Sqrt(gradient[0] * gradient[0] + gradient[1] * gradient[1] + gradient[2] * gradient[2]);
}
// NOLINTEND(modernize-avoid-c-arrays)

// The curvature of the liquid surface at a cell, in 1/m, by centred differences at the cell's own width.
// Computes gradient g = (d(+a) - d(-a)) / (2 w) on each axis a, second derivatives H_aa = (d(+a) + d(-a) - 2 c) / w^2
// and H_ab = (sum of s_a s_b d(s_a a + s_b b)) / (4 w^2), and writes
// sum over axes of (H_aa - n_a (H n)_a) / |g|, n = g / |g|.
// Requires: center_distance is the distance_to_surface at the cell centre (m); distance holds the 18 values at the
//   curvature points in the order of ToCurvaturePointOffset (m); cell_width > 0 (m); surface_curvature is not null
//   and does not alias distance.
// Returns: kNone and writes *surface_curvature; kNotFinite when an input or a result is not finite; and
//   kSurfaceDirectionUnclear when |g| < kMinSurfaceGradient. On an error *surface_curvature is not written.
// Example: a sphere of radius R with distance |x| - R gives 2 / R, within 2 % for R = 8 w.
// The distances are a plain C array, as in the design: the CUDA compiler does not index a std::array.
// NOLINTBEGIN(modernize-avoid-c-arrays)
FLUIDITY_CPU_AND_GPU inline PressureError ComputeSurfaceCurvature(
    double center_distance,
    const double distance[kCurvaturePointCount],
    double cell_width,
    double* surface_curvature
) {
  assert(surface_curvature != nullptr);
  assert(cell_width > 0);
  double gradient[3] = {0, 0, 0};
  // The diagonal of H starts at -2 c and gains the two points on each axis; the off-diagonal terms gain the four
  // edge points of each pair of axes.
  double second_derivative[3][3] = {
      {-2 * center_distance, 0, 0},
      {0, -2 * center_distance, 0},
      {0, 0, -2 * center_distance},
  };
  for (int point = 0; point < kCurvaturePointCount; ++point) {
    const grid::CellCoord offset = ToCurvaturePointOffset(point);
    const int step[3] = {offset.x, offset.y, offset.z};
    const double point_distance = distance[point];
    int first_axis = -1;
    int second_axis = -1;
    for (int axis = 0; axis < 3; ++axis) {
      if (step[axis] == 0) {
        continue;
      }
      if (first_axis < 0) {
        first_axis = axis;
      } else {
        second_axis = axis;
      }
    }
    if (second_axis < 0) {
      gradient[first_axis] += step[first_axis] * point_distance / (2 * cell_width);
      second_derivative[first_axis][first_axis] += point_distance;
    } else {
      const double mixed_contribution = step[first_axis] * step[second_axis] * (point_distance / 4);
      second_derivative[first_axis][second_axis] += mixed_contribution;
      second_derivative[second_axis][first_axis] += mixed_contribution;
    }
  }
  const double inverse_square_width = 1 / (cell_width * cell_width);
  for (auto& second_derivative_line : second_derivative) {
    for (double& entry : second_derivative_line) {
      entry *= inverse_square_width;
    }
  }
  const double gradient_length =
      math::Sqrt(gradient[0] * gradient[0] + gradient[1] * gradient[1] + gradient[2] * gradient[2]);
  if (!math::IsFinite(gradient_length)) {
    return PressureError::kNotFinite;
  }
  if (gradient_length < kMinSurfaceGradient) {
    return PressureError::kSurfaceDirectionUnclear;
  }
  double curvature = 0;
  for (int axis = 0; axis < 3; ++axis) {
    const double normal_axis = gradient[axis] / gradient_length;
    double hessian_times_normal = 0;
    for (int other = 0; other < 3; ++other) {
      hessian_times_normal += second_derivative[axis][other] * (gradient[other] / gradient_length);
    }
    curvature += (second_derivative[axis][axis] - normal_axis * hessian_times_normal) / gradient_length;
  }
  if (!math::IsFinite(curvature)) {
    return PressureError::kNotFinite;
  }
  *surface_curvature = curvature;
  return PressureError::kNone;
}
// NOLINTEND(modernize-avoid-c-arrays)

// The longest step surface tension allows at a surface cell, in s: sqrt((rho_low + rho_high) w^3 / (4 pi sigma)).
// The caller takes the smallest over the surface cells.
// Requires: density_low and density_high are the densities (kg/m3) on the two sides of the surface, cell_width is the
//   cell's width (m) and surface_tension is sigma (N/m); all finite and positive except that a density may be 0.
// Returns: the limit, or NaN when an input is NaN.
// Example: water against air (0, 1000), sigma = 0.0728, w = 0.035 gives 0.216487 s.
//
// clang-tidy: the four doubles are different quantities in the order the design fixes; the swappable-parameters check
// flags them.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
FLUIDITY_CPU_AND_GPU inline double
ComputeSurfaceTensionStepLimit(double density_low, double density_high, double cell_width, double surface_tension) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  constexpr double kPi = std::numbers::pi;
  assert(cell_width > 0);
  assert(surface_tension > 0);
  const double width_cubed = cell_width * cell_width * cell_width;
  return math::Sqrt((density_low + density_high) * width_cubed / (4 * kPi * surface_tension));
}

}  // namespace fluidity::pressure
