// The smoothed particle distance: how far a point is from the liquid surface, read from the liquid around it.
//
// Purpose: give the one place that turns the liquid in a ball around a point into a distance to the surface,
//   for the curvature of a surface that particles describe.
//
// Idea: the distance to the nearest particle's ball is rough at the scale of a particle (balls half a cell wide,
//   the terraces of the lattice, the staircase of the cells), and the second differences of the curvature turn a
//   roughness of height a and wavelength L into an error of about a (2 pi / L)^2. So the curvature is not read from
//   that field but from a smoothed one: the liquid in a ball of radius h = 4 cell widths around the point is
//   averaged with the weight (1 - q^2 / h^2)^3 at distance q from the point, and the distance rho from the point to
//   the weighted centre of that liquid gives the distance to the surface. For a flat surface of continuous liquid the
//   centre lies at a known distance, rho / h = G(b) with b = -D / h and D the signed height of the point above the
//   surface (negative in liquid); G is inverted for b, so the result is the distance exactly for a plane. For a
//   sphere the level sets are spheres by symmetry, so the curvature that the second differences of the 18 points read
//   is 2 / r as for |x| - R. The profile is G(b) = (1 - b^2)^5 / (10 (Q(b) + 128 / 315)) with Q(t) = t - 4 t^3 / 3 + 6
//   t^5 / 5 - 4 t^7 / 7 + t^9 / 9 (the integral of (1 - t^2)^4 from 0 to t), falling from 1 at b = -1 to 0 at b = 1 and
//   0.246 at b = 0. Roughness shorter than h is smoothed away; so is a real feature of that size: a drop or a sheet
//   thinner than about h reads a curvature that belongs to neither surface (docs/known-open-physics.md). Example: a
//   plane of liquid at z <= 0 seen from the height 0 has its weighted centre 0.246 h below the point, so the distance
//   is 0 to within the 60 bisection steps.
//
// Owns:    kSmoothingRadiusInWidths, CellLiquidMoments, ComputeFlatLiquidCentreOffset, ComputeScaledDepthOfFlatLiquid,
//          ComputeSmoothingWeight, ComputeSmoothedDistanceFromSums
// Uses:    FLUIDITY_CPU_AND_GPU (base/cpu_and_gpu.h), Vec3, math::Length (base/vec3.h)
// Used by: the steps of the distance to the liquid surface (pressure/distance_to_surface_steps.h)
// Read:    docs/method-paper/fluidity-method.typ <sec-liquid-surface>

#pragma once

#include "fluidity/base/cpu_and_gpu.h"
#include "fluidity/base/vec3.h"

namespace fluidity::pressure {

// No unit. The radius of the ball of liquid around a point, in widths of the cell whose record is being filled. At
// least 3 widths, since a curvature point of an air cell lies up to 2.96 widths from the liquid it touches; 4 keeps
// the smoothed value inside [-h, h] with one width to spare and measured best on a drop of 8 and of 16 widths.
inline constexpr double kSmoothingRadiusInWidths = 4.0;

// The liquid of the read particles whose position lies in one cell place. A cell with no particle has 0 and 0.
struct CellLiquidMoments {
  double liquid_volume = 0;  // m3, the sum of the rest volumes (w_p / 2)^3 of the particles in the cell.
  Vec3 liquid_moment = {};  // m3 m, the sum of rest volume times (particle position - cell centre), world axes.
};
static_assert(sizeof(CellLiquidMoments) == 32, "the CPU and the GPU read one layout");

// Computes G(b), the distance from a point to the weighted centre of a flat half-space of liquid, in units of h, for a
// point at b = -D / h (D the signed height above the surface, below 0 in liquid). No unit. 1 for b <= -1, 0 for b >= 1,
// and (1 - b^2)^5 / (10 (Q(b) + 128 / 315)) between. Decreasing in b. Accurate to about 1e-11 relative for b >= -0.9;
// below that the polynomial Q + 128 / 315 loses digits, and the curvature points never read there (a point is at most
// 2.96 widths = 0.74 h out).
// Example: G(0) = 315 / 1280 = 0.24609375.
FLUIDITY_CPU_AND_GPU inline double ComputeFlatLiquidCentreOffset(double scaled_depth) noexcept {
  if (scaled_depth <= -1.0) {
    return 1.0;
  }
  if (scaled_depth >= 1.0) {
    return 0.0;
  }
  const double square = scaled_depth * scaled_depth;
  const double one_minus_square = 1.0 - square;
  const double fifth_power =
      one_minus_square * one_minus_square * one_minus_square * one_minus_square * one_minus_square;
  const double integral = scaled_depth
      * (1.0 + (square * (-4.0 / 3.0 + (square * (6.0 / 5.0 + (square * (-4.0 / 7.0 + (square / 9.0))))))));
  return fifth_power / (10.0 * (integral + (128.0 / 315.0)));
}

// Inverts ComputeFlatLiquidCentreOffset: the b in [-1, 1] with G(b) = offset_over_radius, by 60 bisection steps (a
// fixed count, no table, so the same bits on every processor). An offset of 1 or more gives -1 and of 0 or less
// gives 1. A NaN gives -1: the caller checks that its inputs are finite. Example:
// ComputeScaledDepthOfFlatLiquid(0.24609375) is 0 to 1e-17.
FLUIDITY_CPU_AND_GPU inline double ComputeScaledDepthOfFlatLiquid(double offset_over_radius) noexcept {
  if (!(offset_over_radius < 1.0)) {
    return -1.0;
  }
  if (!(offset_over_radius > 0.0)) {
    return 1.0;
  }
  double low = -1.0;
  double high = 1.0;
  for (int step = 0; step < 60; ++step) {
    const double middle = 0.5 * (low + high);
    if (ComputeFlatLiquidCentreOffset(middle) > offset_over_radius) {
      low = middle;
    } else {
      high = middle;
    }
  }
  return 0.5 * (low + high);
}

// Computes the weight of liquid at squared distance `squared_offset` (m2) from the point, for the smoothing radius
// whose square is `squared_radius` (m2): (1 - squared_offset / squared_radius)^3, 0 at and beyond the radius. No unit.
// Example: 0.75 at half the radius gives 0.421875.
FLUIDITY_CPU_AND_GPU constexpr double ComputeSmoothingWeight(double squared_offset, double squared_radius) noexcept {
  if (!(squared_offset < squared_radius)) {
    return 0.0;
  }
  const double base = 1.0 - (squared_offset / squared_radius);
  return base * base * base;
}

// Computes the smoothed distance at `point` (m, world) from the two sums over the liquid in the ball of radius
// `smoothing_radius` (m): `weight_sum` = sum of liquid volume times weight (m3) and `weighted_position_sum` = sum of
// liquid volume times weight times the liquid's centroid position (m3 m, world). Returns the smoothing radius when
// weight_sum is 0 (no liquid in reach); else -h b with b the inverse of the flat profile at |point - weighted centre| /
// h, negative inside the liquid, in [-h, h]. Requires: smoothing_radius > 0; the sums finite (not checked). Example: a
// plane of liquid at z <= 0 and a point at z = 0 give 0 (to 1e-12 h).
FLUIDITY_CPU_AND_GPU inline double ComputeSmoothedDistanceFromSums(
    Vec3 point,
    double weight_sum,
    Vec3 weighted_position_sum,
    double smoothing_radius
) noexcept {
  if (!(weight_sum > 0.0)) {
    return smoothing_radius;
  }
  const Vec3 weighted_centre = {
      .x = weighted_position_sum.x / weight_sum,
      .y = weighted_position_sum.y / weight_sum,
      .z = weighted_position_sum.z / weight_sum,
  };
  const double centre_offset = math::Length(point - weighted_centre);
  const double scaled_depth = ComputeScaledDepthOfFlatLiquid(centre_offset / smoothing_radius);
  return -scaled_depth * smoothing_radius;
}

}  // namespace fluidity::pressure
