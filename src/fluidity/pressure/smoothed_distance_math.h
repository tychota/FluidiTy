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
//   sphere the surfaces of equal distance are spheres by symmetry, so the curvature that the second differences of the
//   18 points read is 2 / r as for |x| - R. The profile is G(b) = (1 - b^2)^5 / (10 (Q(b) + 128 / 315)) with Q(t) = t -
//   4 t^3 / 3 + 6 t^5 / 5 - 4 t^7 / 7 + t^9 / 9 (the integral of (1 - t^2)^4 from 0 to t), falling from 1 at b = -1 to
//   0 at b = 1 and 0.246 at b = 0. Roughness shorter than h is smoothed away; so is a real feature of that size: a drop
//   or a sheet thinner than about h reads a curvature that belongs to neither surface (docs/known-open-physics.md).
//   Example: a plane of liquid at z <= 0 seen from the height 0 has its weighted centre 0.246 h below the point, so the
//   distance is 0 to within the 60 bisection steps.
//
// Owns:    kSmoothingRadiusInWidths, CellLiquidMoments, ComputeFlatLiquidCentreOffset, ComputeScaledDepthOfFlatLiquid,
//          ComputeSmoothingWeight, ComputeSmoothedDistanceFromSums, AxisMirrorPlanes, MirrorBox, ComputeHasMirrorPlane,
//          ComputeFoldedCoordinate, ComputeFoldedPoint, ComputeIsInsideMirrorBox, kMaxMirrorPeriods,
//          ApplyAxisMirrorImages
// Uses:    FLUIDITY_CPU_AND_GPU (base/cpu_and_gpu.h), Vec3, math::Length (base/vec3.h), math::Floor, math::Min
//          (base/scalar_math.h)
// Used by: the steps of the distance to the liquid surface (pressure/distance_to_surface_steps.h)
// Read:    docs/method-paper/fluidity-method.typ <sec-liquid-surface>

#pragma once

#include "fluidity/base/cpu_and_gpu.h"
#include "fluidity/base/scalar_math.h"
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

// The walls that bound the smoothing of one record on one axis: a low plane and a high plane, each present or absent.
// The planes are world coordinates in m. Meaningful: `low` when has_low, `high` when has_high; with both, low < high.
struct AxisMirrorPlanes {
  bool has_low = false;
  bool has_high = false;
  double low = 0;  // m.
  double high = 0;  // m.
};

// The mirror box of one record: the walls found along the three axes through the record's cell. Every one of the
// record's 19 values reads the liquid of this box and its mirror images, so their second differences stay consistent.
struct MirrorBox {
  AxisMirrorPlanes x;
  AxisMirrorPlanes y;
  AxisMirrorPlanes z;
};

// Says whether any axis of `box` has a plane. A box with none leaves every sum of the smoothing as it was before the
// mirror: the identity image only.
FLUIDITY_CPU_AND_GPU constexpr bool ComputeHasMirrorPlane(const MirrorBox& box) noexcept {
  return box.x.has_low || box.x.has_high || box.y.has_low || box.y.has_high || box.z.has_low || box.z.has_high;
}

// Folds one coordinate (m) back into the planes of one axis: a coordinate inside them is returned as it is, bit for
// bit; past one plane it is reflected across it; with both planes it is the triangle wave of period 2 (high - low), so
// a point far outside reads the point it is the mirror image of. Example: planes 0 and 1, coordinate -0.25 gives 0.25,
// 1.25 gives 0.75, 2.25 gives 0.25.
FLUIDITY_CPU_AND_GPU inline double ComputeFoldedCoordinate(double coordinate, const AxisMirrorPlanes& planes) noexcept {
  const bool is_below_low = planes.has_low && coordinate < planes.low;
  const bool is_above_high = planes.has_high && coordinate > planes.high;
  if (!is_below_low && !is_above_high) {
    return coordinate;
  }
  if (planes.has_low && planes.has_high) {
    // One reflection puts a point at most one box width past a plane back in the box: that is the exact reflection, so
    // a point past a wall and its mirror point are the same double. A point farther out takes the triangle wave.
    if (is_below_low && (2.0 * planes.low) - coordinate <= planes.high) {
      return (2.0 * planes.low) - coordinate;
    }
    if (is_above_high && (2.0 * planes.high) - coordinate >= planes.low) {
      return (2.0 * planes.high) - coordinate;
    }
    const double box_width = planes.high - planes.low;
    const double period = 2.0 * box_width;
    const double offset = coordinate - planes.low;
    const double wrapped_offset = offset - (period * math::Floor(offset / period));
    return planes.low + (wrapped_offset <= box_width ? wrapped_offset : period - wrapped_offset);
  }
  if (is_below_low) {
    return (2.0 * planes.low) - coordinate;
  }
  return (2.0 * planes.high) - coordinate;
}

// Folds `point` (m, world) into `box`, axis by axis (ComputeFoldedCoordinate). A point inside the box is returned bit
// for bit.
FLUIDITY_CPU_AND_GPU inline Vec3 ComputeFoldedPoint(Vec3 point, const MirrorBox& box) noexcept {
  return {
      .x = ComputeFoldedCoordinate(point.x, box.x),
      .y = ComputeFoldedCoordinate(point.y, box.y),
      .z = ComputeFoldedCoordinate(point.z, box.z),
  };
}

// Says whether `coordinate` (m) lies in the planes of one axis, the planes included.
FLUIDITY_CPU_AND_GPU constexpr bool
ComputeIsInsideAxisPlanes(double coordinate, const AxisMirrorPlanes& planes) noexcept {
  const bool is_below_low = planes.has_low && coordinate < planes.low;
  const bool is_above_high = planes.has_high && coordinate > planes.high;
  return !is_below_low && !is_above_high;
}

// Says whether `position` (m, world) lies in `box`, the planes included.
FLUIDITY_CPU_AND_GPU constexpr bool ComputeIsInsideMirrorBox(Vec3 position, const MirrorBox& box) noexcept {
  return ComputeIsInsideAxisPlanes(position.x, box.x) && ComputeIsInsideAxisPlanes(position.y, box.y)
      && ComputeIsInsideAxisPlanes(position.z, box.z);
}

// The most periods on each side of the box that the images of an axis with two planes are taken over. A box one cell
// width wide, with the radius of 4 widths, needs 4; a box narrower than a 29th of the radius needs more than this, and
// reads only the 16 nearest periods (docs/known-open-physics.md).
inline constexpr int kMaxMirrorPeriods = 16;

// Calls apply_image(image) with each mirror image (m) of the coordinate `centroid_coordinate` across the planes of one
// axis, in a fixed order, so the sums are the same bits on both processors and in any thread order:
//   no plane: the coordinate itself, once;
//   one plane P: the coordinate, then 2 P - coordinate;
//   both planes, width L = high - low: for each integer k from -n to n, ascending, the coordinate + 2 k L, then
//   2 low - coordinate + 2 k L; n = floor((L + radius) / (2 L)) + 2, at most kMaxMirrorPeriods. That reaches every
//   image within `smoothing_radius` (m) of a point inside the box.
// The caller keeps only the images within the radius of the point. Requires: finite arguments; low < high with both.
template <typename ApplyImage>
FLUIDITY_CPU_AND_GPU inline void ApplyAxisMirrorImages(
    double centroid_coordinate,
    const AxisMirrorPlanes& planes,
    double smoothing_radius,
    ApplyImage apply_image
) noexcept {
  if (planes.has_low && planes.has_high) {
    const double box_width = planes.high - planes.low;
    const double period = 2.0 * box_width;
    const double needed_periods = math::Floor((box_width + smoothing_radius) / period) + 2.0;
    const int period_count = static_cast<int>(math::Min(needed_periods, static_cast<double>(kMaxMirrorPeriods)));
    for (int period_number = -period_count; period_number <= period_count; ++period_number) {
      const double shift = static_cast<double>(period_number) * period;
      apply_image(centroid_coordinate + shift);
      apply_image(((2.0 * planes.low) - centroid_coordinate) + shift);
    }
    return;
  }
  apply_image(centroid_coordinate);
  if (planes.has_low) {
    apply_image((2.0 * planes.low) - centroid_coordinate);
  } else if (planes.has_high) {
    apply_image((2.0 * planes.high) - centroid_coordinate);
  }
}

}  // namespace fluidity::pressure
