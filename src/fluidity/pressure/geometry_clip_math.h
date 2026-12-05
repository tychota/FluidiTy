// The open area of a face piece, its blocked part shared out to its corners, and the liquid share of a pressure
// connection.
//
// Purpose: give the one place that clips a face piece against a solid and against the liquid surface, so no other
//   function of the solver computes an open area.
//
// Idea: a face piece is a square of four corners, each with a distance to the nearest solid and a distance to the
//   liquid surface. The square is cut along the diagonal from corner 0 to corner 3 into the triangles {0,1,3} and
//   {0,2,3}. Inside each triangle a distance is linear, so the part with distance > 0 is a polygon found by clipping
//   the triangle at the line where the distance is 0. The open part has solid distance > 0. The blocked part is the
//   rest, solid distance <= 0, so the two parts add to the whole area, and a piece with every distance 0 is
//   closed. A corner's share of the blocked part is the integral of its linear weight over that part; the weights of
//   the three corners of a triangle add to 1, so the corner areas add to the blocked area. A liquid share is the part
//   of a line between two cell centres that lies in liquid, found from the two centre distances.
//
// Words:
//   corner weight  inside one triangle, 1 at the corner and 0 at the other two, linear between
// Owns:    ComputeBlockedCornerAreas, FaceAreas, ComputeFaceAreas, kMinLiquidShare, LiquidShare, ComputeLiquidShare
// Uses:    nothing
// Used by: FindLiquidSurface, and the solids module for the corner areas of its faces
// Read:    docs/method-paper/fluidity-method.typ <sec-liquid-surface>

#pragma once

#include <cstdint>

#include "fluidity/base/cpu_and_gpu.h"

namespace fluidity::pressure {

// The corner arrays are plain C arrays, as in the signatures of the design: the CUDA compiler does not index a
// std::array, and this header is shared with GPU code.
// NOLINTBEGIN(modernize-avoid-c-arrays)

// The smallest liquid_share of a liquid-to-air piece.
inline constexpr double kMinLiquidShare = 0.05;

// The areas of one face piece. Both are m2.
struct FaceAreas {
  double open_area = 0;  // Where the solid distance is above 0.
  double air_open_area = 0;  // Where the solid distance and the liquid surface distance are both above 0.
};

// The share of a connection that lies in liquid.
struct LiquidShare {
  double share = 1;  // From kMinLiquidShare to 1.
  bool was_raised = false;  // True when share was raised to kMinLiquidShare. Counted in lengthened_distance_count.
};

namespace clip_detail {

// Which side of the line where a function is 0 a clip keeps.
enum class ClipSide : std::uint8_t {
  kAboveZero,
  kZeroOrBelow,
};

// A point of a triangle by its three corner weights, which add to 1.
struct TrianglePoint {
  double weight[3];
};

// A convex polygon of at most 5 points: a triangle cut by two lines gains at most one point each.
struct TrianglePolygon {
  TrianglePoint points[5];
  int point_count;
};

// Gives the corner number of the piece at point `point_number` (0 to 2) of triangle `triangle_number` (0 or 1): the
// triangles are {0,1,3} and {0,2,3}. A function, not a table: GPU code cannot read a namespace-scope array.
FLUIDITY_CPU_AND_GPU constexpr int ComputeTriangleCorner(int triangle_number, int point_number) {
  if (point_number == 0) {
    return 0;
  }
  return point_number == 1 ? 1 + triangle_number : 3;
}

// Gives the value at a point of the linear function whose values at the three triangle corners are `corner_values`.
FLUIDITY_CPU_AND_GPU inline double ComputeValueAt(const TrianglePoint& point, const double corner_values[3]) {
  return point.weight[0] * corner_values[0] + point.weight[1] * corner_values[1] + point.weight[2] * corner_values[2];
}

// Keeps the part of `polygon` where the linear function `corner_values` is above 0 (`kAboveZero`) or at most 0
// (`kZeroOrBelow`). Cuts each edge where the function changes side. A polygon whose points are all dropped comes back
// empty.
FLUIDITY_CPU_AND_GPU inline TrianglePolygon
ComputeClippedPolygon(const TrianglePolygon& polygon, const double corner_values[3], ClipSide side) {
  TrianglePolygon clipped{};
  for (int point_number = 0; point_number < polygon.point_count; ++point_number) {
    const TrianglePoint& current = polygon.points[point_number];
    const TrianglePoint& next = polygon.points[(point_number + 1) % polygon.point_count];
    const double current_value = ComputeValueAt(current, corner_values);
    const double next_value = ComputeValueAt(next, corner_values);
    const bool current_is_kept = side == ClipSide::kAboveZero ? current_value > 0.0 : current_value <= 0.0;
    const bool next_is_kept = side == ClipSide::kAboveZero ? next_value > 0.0 : next_value <= 0.0;
    if (current_is_kept) {
      clipped.points[clipped.point_count++] = current;
    }
    if (current_is_kept != next_is_kept) {
      // The two values are on different sides of 0 (or one is 0), so their difference is not 0.
      const double cut_fraction = current_value / (current_value - next_value);
      TrianglePoint cut{};
      for (int corner = 0; corner < 3; ++corner) {
        cut.weight[corner] = current.weight[corner] + cut_fraction * (next.weight[corner] - current.weight[corner]);
      }
      clipped.points[clipped.point_count++] = cut;
    }
  }
  return clipped;
}

// Gives the whole triangle as a polygon.
FLUIDITY_CPU_AND_GPU inline TrianglePolygon BuildWholeTriangle() {
  TrianglePolygon polygon{};
  polygon.points[0] = {{1.0, 0.0, 0.0}};
  polygon.points[1] = {{0.0, 1.0, 0.0}};
  polygon.points[2] = {{0.0, 0.0, 1.0}};
  polygon.point_count = 3;
  return polygon;
}

// The values of a function at the three corners of one triangle.
struct TriangleValues {
  double value[3];
};

// Gives the corner values of triangle `triangle_number` out of the four corner values of the piece.
FLUIDITY_CPU_AND_GPU inline TriangleValues ComputeTriangleValues(const double piece_values[4], int triangle_number) {
  TriangleValues triangle_values{};
  for (int corner = 0; corner < 3; ++corner) {
    triangle_values.value[corner] = piece_values[ComputeTriangleCorner(triangle_number, corner)];
  }
  return triangle_values;
}

// Gives the fraction of the triangle's area that `polygon` covers, from 0 to 1. The fan of triangles from the first
// point has the area fraction |cross product| of its two edges in corner-weight coordinates.
FLUIDITY_CPU_AND_GPU inline double ComputeAreaFraction(const TrianglePolygon& polygon) {
  double fraction = 0.0;
  for (int point_number = 1; point_number + 1 < polygon.point_count; ++point_number) {
    const TrianglePoint& first = polygon.points[0];
    const TrianglePoint& second = polygon.points[point_number];
    const TrianglePoint& third = polygon.points[point_number + 1];
    const double edge_a_1 = second.weight[1] - first.weight[1];
    const double edge_a_2 = second.weight[2] - first.weight[2];
    const double edge_b_1 = third.weight[1] - first.weight[1];
    const double edge_b_2 = third.weight[2] - first.weight[2];
    const double cross = edge_a_1 * edge_b_2 - edge_a_2 * edge_b_1;
    fraction += cross > 0.0 ? cross : 0.0;
  }
  return fraction;
}

// Adds to `corner_fraction[0..2]` the integral over `polygon` of each corner weight, in units of the triangle's area.
// The weight is linear, so each fan triangle gives its area times the mean of its three point weights.
FLUIDITY_CPU_AND_GPU inline void ApplyCornerWeightIntegrals(const TrianglePolygon& polygon, double corner_fraction[3]) {
  for (int point_number = 1; point_number + 1 < polygon.point_count; ++point_number) {
    TrianglePolygon fan{};
    fan.points[0] = polygon.points[0];
    fan.points[1] = polygon.points[point_number];
    fan.points[2] = polygon.points[point_number + 1];
    fan.point_count = 3;
    const double fan_fraction = ComputeAreaFraction(fan);
    for (int corner = 0; corner < 3; ++corner) {
      const double mean_weight =
          (fan.points[0].weight[corner] + fan.points[1].weight[corner] + fan.points[2].weight[corner]) / 3.0;
      corner_fraction[corner] += fan_fraction * mean_weight;
    }
  }
}

}  // namespace clip_detail

// Shares the blocked part of a face piece out to its four corners: corner_area[c] is the integral over the blocked
// part of corner c's linear weight, taken in the two triangles {0,1,3} and {0,2,3} that give open_area. The corner
// areas are >= 0 and add to area - open_area within round-off. The blocked part has distance_to_solid <= 0, so a
// piece with all four distances 0 is blocked whole.
// distance_to_solid: m at the piece's 4 corners, in grid::FindCornerPlaces order. area: m2, the piece's whole area.
// corner_area: m2, written for the 4 corners; must not alias distance_to_solid.
FLUIDITY_CPU_AND_GPU inline void
ComputeBlockedCornerAreas(const double distance_to_solid[4], double area, double corner_area[4]) {
  double corner_fraction[4] = {0.0, 0.0, 0.0, 0.0};
  for (int triangle_number = 0; triangle_number < 2; ++triangle_number) {
    const clip_detail::TriangleValues triangle_distance =
        clip_detail::ComputeTriangleValues(distance_to_solid, triangle_number);
    const clip_detail::TrianglePolygon blocked_part = clip_detail::ComputeClippedPolygon(
        clip_detail::BuildWholeTriangle(),
        triangle_distance.value,
        clip_detail::ClipSide::kZeroOrBelow
    );
    double triangle_corner_fraction[3] = {0.0, 0.0, 0.0};
    clip_detail::ApplyCornerWeightIntegrals(blocked_part, triangle_corner_fraction);
    for (int corner = 0; corner < 3; ++corner) {
      corner_fraction[clip_detail::ComputeTriangleCorner(triangle_number, corner)] += triangle_corner_fraction[corner];
    }
  }
  // Each triangle is half the piece, and the fractions above are of one triangle.
  for (int corner = 0; corner < 4; ++corner) {
    corner_area[corner] = 0.5 * area * corner_fraction[corner];
  }
}

// Gives the open area and the air open area of one face piece, over the triangles {0,1,3} and {0,2,3} as
// ComputeBlockedCornerAreas does. A corner distance of exactly 0 counts as blocked and as inside liquid.
// distance_to_surface: m at the 4 corners, negative inside the liquid. distance_to_solid: m at the 4 corners, negative
// inside a solid. Both in grid::FindCornerPlaces order. area: m2, the piece's whole area.
FLUIDITY_CPU_AND_GPU inline FaceAreas
ComputeFaceAreas(const double distance_to_surface[4], const double distance_to_solid[4], double area) {
  double open_fraction = 0.0;
  double air_open_fraction = 0.0;
  for (int triangle_number = 0; triangle_number < 2; ++triangle_number) {
    const clip_detail::TriangleValues triangle_solid_distance =
        clip_detail::ComputeTriangleValues(distance_to_solid, triangle_number);
    const clip_detail::TriangleValues triangle_surface_distance =
        clip_detail::ComputeTriangleValues(distance_to_surface, triangle_number);
    const clip_detail::TrianglePolygon open_part = clip_detail::ComputeClippedPolygon(
        clip_detail::BuildWholeTriangle(),
        triangle_solid_distance.value,
        clip_detail::ClipSide::kAboveZero
    );
    const clip_detail::TrianglePolygon air_open_part = clip_detail::ComputeClippedPolygon(
        open_part,
        triangle_surface_distance.value,
        clip_detail::ClipSide::kAboveZero
    );
    open_fraction += clip_detail::ComputeAreaFraction(open_part);
    air_open_fraction += clip_detail::ComputeAreaFraction(air_open_part);
  }
  return {.open_area = 0.5 * area * open_fraction, .air_open_area = 0.5 * area * air_open_fraction};
}

// Gives the part of the line between two cell centres that lies in liquid, from the two centre distances to the
// liquid surface: distance_liquid / (distance_liquid - distance_other), where the line crosses the surface. The share
// is raised to at least kMinLiquidShare (was_raised then), and it is 1 when the other centre is not farther out than
// the liquid one: the line does not leave the liquid.
// distance_liquid: m, at the centre of the liquid cell, normally negative. distance_other: m, at the other centre.
FLUIDITY_CPU_AND_GPU inline LiquidShare ComputeLiquidShare(double distance_liquid, double distance_other) {
  if (!(distance_other > distance_liquid)) {
    return {.share = 1.0, .was_raised = false};
  }
  const double share = distance_liquid / (distance_liquid - distance_other);
  if (share >= 1.0) {
    return {.share = 1.0, .was_raised = false};
  }
  if (share < kMinLiquidShare) {
    return {.share = kMinLiquidShare, .was_raised = true};
  }
  return {.share = share, .was_raised = false};
}

// NOLINTEND(modernize-avoid-c-arrays)

}  // namespace fluidity::pressure
