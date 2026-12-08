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
//   rest, solid distance <= 0, so the two parts add to the whole area. A corner's share of the blocked part is the
//   integral of its linear weight over that part; the weights of the three corners of a triangle add to 1, so the
//   corner areas add to the blocked area. A liquid share is the part of a line between two cell centres that lies in
//   liquid, found from the two centre distances.
//
//   A cell is the same idea in 3D. Its eight corners are cut into six tetrahedra that share the diagonal from corner 0
//   to corner 7, so two neighbouring cells cut their shared face along the same diagonal. Inside a tetrahedron the
//   distances are linear. A tetrahedron cut by a plane where a distance is 0 leaves one tetrahedron or a prism cut
//   into three on the side kept, so the volumes are sums of exact tetrahedron volumes.
//
//   A solid or a liquid surface that lies on grid planes has distance exactly 0 at the corners on a plane, and the cut
//   triangle or tetrahedron may then have every vertex on a plane although the open space fills it. The rule for such
//   a piece does not depend on the diagonal: a triangle or tetrahedron whose solid distances are all exactly 0 is open
//   when any corner of its whole face piece or cell has a solid distance above 0, and blocked otherwise; one whose
//   surface distances are all exactly 0 holds liquid when any corner of its whole face piece or cell has a surface
//   distance below 0, else air when any such corner has a surface distance above 0, else neither. Every other piece is
//   clipped at the zero of its linear distance. A cell or face piece whose corners are all 0 is therefore blocked: a
//   channel one cell wide between two solids on grid planes is closed, because corner values cannot tell it from a
//   solid one cell thick. Use thick solids, or solids off the grid planes, to keep such a channel open.
//
//   The solid surface that a cell's liquid touches (ComputeLiquidCoveredSolid) reads the corners the same way: a
//   triangle of three cell corners at solid distance 0 is solid surface only inside the cell, between an open
//   tetrahedron and one with a corner below 0 (a plane through the cell's diagonal), and a cell face whose four corners
//   are 0 is solid surface whole. So for solids and liquid surfaces whose boundaries in a cell lie on grid planes or on
//   one plane through cell corners, the volumes, areas and centres here are the true ones and do not change when the
//   scene is mirrored or turned (geometry_clip_math.zero_corners.test.cc). The corner shares of
//   ComputeBlockedCornerAreas are the exception by design: they follow the fixed triangles for every distance.
//
// Words:
//   corner weight  inside one triangle, 1 at the corner and 0 at the other two, linear between
// Owns:    ComputeBlockedCornerAreas, FaceAreas, ComputeFaceAreas, kMinLiquidShare, LiquidShare, ComputeLiquidShare,
//          ShareCentreDistances, ComputeShareCentreDistances,
//          ToTetrahedronCorner, CellVolumes, ComputeCellVolumes, CheckCellSplitBySolid, ComputeCellEighthVolumes,
//          CoveredPart, ComputeLiquidCoveredSolid, ComputeLiquidCoveredOpenCentre
// Uses:    PressureError (pressure/pressure_error.h), Vec3 (base/vec3.h), Axis (base/axis.h)
// Used by: FindLiquidSurface, and the solids module for the corner areas of its faces
// Read:    docs/method-paper/fluidity-method.typ <sec-liquid-surface>

#pragma once

#include <cstdint>

#include "fluidity/base/axis.h"
#include "fluidity/base/cpu_and_gpu.h"
#include "fluidity/base/scalar_math.h"
#include "fluidity/base/vec3.h"
#include "fluidity/pressure/pressure_error.h"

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

// Gives true when all three values are exactly 0.
FLUIDITY_CPU_AND_GPU inline bool ComputeAreAllZero(const double values[3]) {
  return values[0] == 0.0 && values[1] == 0.0 && values[2] == 0.0;
}

// Whether any corner of a whole face piece or cell has a solid distance above 0.
enum class CornerOpenness : std::uint8_t {
  kSomeCornerOpen,
  kNoCornerOpen,
};

// What the surface distances at the corners of a whole face piece or cell say about a piece whose own surface
// distances are all exactly 0: liquid when any corner is below 0, else air when any corner is above 0, else neither
// (every corner is 0).
enum class CornerWetness : std::uint8_t {
  kSomeCornerWet,
  kOnlyAirAndSurfaceCorners,
  kAllCornersOnSurface,
};

// Gives whether any of the `count` solid distances is above 0.
FLUIDITY_CPU_AND_GPU inline CornerOpenness ComputeCornerOpenness(const double distance_to_solid[], int count) {
  CornerOpenness openness = CornerOpenness::kNoCornerOpen;
  for (int corner = 0; corner < count; ++corner) {
    openness = distance_to_solid[corner] > 0.0 ? CornerOpenness::kSomeCornerOpen : openness;
  }
  return openness;
}

// Gives what the `count` surface distances say about a piece of their face piece or cell: kSomeCornerWet when any is
// below 0, kOnlyAirAndSurfaceCorners when none is below 0 and any is above 0, kAllCornersOnSurface otherwise.
FLUIDITY_CPU_AND_GPU inline CornerWetness ComputeCornerWetness(const double distance_to_surface[], int count) {
  bool has_wet_corner = false;
  bool has_air_corner = false;
  for (int corner = 0; corner < count; ++corner) {
    has_wet_corner = has_wet_corner || distance_to_surface[corner] < 0.0;
    has_air_corner = has_air_corner || distance_to_surface[corner] > 0.0;
  }
  if (has_wet_corner) {
    return CornerWetness::kSomeCornerWet;
  }
  return has_air_corner ? CornerWetness::kOnlyAirAndSurfaceCorners : CornerWetness::kAllCornersOnSurface;
}

// Gives whether a piece whose surface distances are all exactly 0 holds the side `side` of the surface, given
// `wetness` of its whole face piece or cell: liquid (`kZeroOrBelow`) when some corner is wet, air (`kAboveZero`) when
// no corner is wet and some is above 0. With every corner 0 it holds neither.
FLUIDITY_CPU_AND_GPU inline bool ComputeHoldsSide(CornerWetness wetness, ClipSide side) {
  if (side == ClipSide::kZeroOrBelow) {
    return wetness == CornerWetness::kSomeCornerWet;
  }
  return wetness == CornerWetness::kOnlyAirAndSurfaceCorners;
}

// Gives the open part of a triangle: where its solid distance is above 0. A triangle whose three solid distances are
// all exactly 0 is open whole when `piece_openness` is kSomeCornerOpen (any corner of the whole face piece has a solid
// distance above 0) and blocked otherwise, so the part does not depend on the diagonal of the piece.
FLUIDITY_CPU_AND_GPU inline TrianglePolygon
ComputeOpenPartOfTriangle(const TriangleValues& triangle_solid_distance, CornerOpenness piece_openness) {
  if (ComputeAreAllZero(triangle_solid_distance.value)) {
    return piece_openness == CornerOpenness::kSomeCornerOpen ? BuildWholeTriangle() : TrianglePolygon{};
  }
  return ComputeClippedPolygon(BuildWholeTriangle(), triangle_solid_distance.value, ClipSide::kAboveZero);
}

// Gives the part of `open_part` that lies in liquid (`kZeroOrBelow`) or in air (`kAboveZero`): the part with surface
// distance at most 0, or above 0. A triangle whose three surface distances are all exactly 0 is liquid whole when
// `piece_wetness` is kSomeCornerWet (any corner of the whole face piece has a surface distance below 0), air whole
// when it is kOnlyAirAndSurfaceCorners (no corner below 0, some above 0), and neither when every corner is 0, so the
// parts do not depend on the diagonal of the piece.
FLUIDITY_CPU_AND_GPU inline TrianglePolygon ComputeSurfaceSideOfTriangle(
    const TrianglePolygon& open_part,
    const TriangleValues& triangle_surface_distance,
    CornerWetness piece_wetness,
    ClipSide side
) {
  if (ComputeAreAllZero(triangle_surface_distance.value)) {
    return ComputeHoldsSide(piece_wetness, side) ? open_part : TrianglePolygon{};
  }
  return ComputeClippedPolygon(open_part, triangle_surface_distance.value, side);
}

}  // namespace clip_detail

// Shares the blocked part of a face piece out to its four corners: corner_area[c] is the integral over the blocked
// part of corner c's linear weight, taken in the two triangles {0,1,3} and {0,2,3} that give open_area. The corner
// areas are >= 0 and add to area - open_area within round-off. The blocked part has distance_to_solid <= 0, except
// that a triangle whose three distances are all exactly 0 is open whole when any of the piece's four solid distances is
// above 0, and blocked otherwise: the rule of ComputeFaceAreas.
// distance_to_solid: m at the piece's 4 corners, in grid::FindCornerPlaces order; finite distances, the caller checks
// (a NaN distance gives areas that no longer add up). area: m2, the piece's whole area.
// corner_area: m2, written for the 4 corners; must not alias distance_to_solid.
FLUIDITY_CPU_AND_GPU inline void
ComputeBlockedCornerAreas(const double distance_to_solid[4], double area, double corner_area[4]) {
  double corner_fraction[4] = {0.0, 0.0, 0.0, 0.0};
  const clip_detail::CornerOpenness piece_openness = clip_detail::ComputeCornerOpenness(distance_to_solid, 4);
  const bool piece_has_open_corner = piece_openness == clip_detail::CornerOpenness::kSomeCornerOpen;
  for (int triangle_number = 0; triangle_number < 2; ++triangle_number) {
    const clip_detail::TriangleValues triangle_distance =
        clip_detail::ComputeTriangleValues(distance_to_solid, triangle_number);
    const bool is_blocked_whole = clip_detail::ComputeAreAllZero(triangle_distance.value) && !piece_has_open_corner;
    const bool is_open_whole = clip_detail::ComputeAreAllZero(triangle_distance.value) && piece_has_open_corner;
    clip_detail::TrianglePolygon blocked_part{};
    if (is_blocked_whole) {
      blocked_part = clip_detail::BuildWholeTriangle();
    } else if (!is_open_whole) {
      blocked_part = clip_detail::ComputeClippedPolygon(
          clip_detail::BuildWholeTriangle(),
          triangle_distance.value,
          clip_detail::ClipSide::kZeroOrBelow
      );
    }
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
// ComputeBlockedCornerAreas does. A corner distance of exactly 0 counts as blocked and as inside liquid, except for a
// triangle whose three distances are all exactly 0 (the rule that makes the areas of a surface on grid planes the same
// whichever way the piece is cut): a triangle whose solid distances are all 0 is open whole when any of the piece's
// four solid distances is above 0 and blocked otherwise; one whose surface distances are all 0 is liquid whole when any
// of the piece's four surface distances is below 0; if none is below 0 and any is above 0 it is air whole; with all
// four 0 it is neither. So a piece lying in a solid plane (all four solid distances 0) is closed, a piece with two
// adjacent edges on solid planes is open whole, and a piece between two solid planes, perpendicular to both, is closed:
// its four corners are all 0, so a one-cell channel between two solids on grid planes is closed.
//
// distance_to_surface: m at the 4 corners, negative inside the liquid. distance_to_solid: m at the 4 corners, negative
// inside a solid. Both in grid::FindCornerPlaces order; finite distances, the caller checks (a NaN distance gives a
// finite open area with no sign of it). area: m2, the piece's whole area.
FLUIDITY_CPU_AND_GPU inline FaceAreas
ComputeFaceAreas(const double distance_to_surface[4], const double distance_to_solid[4], double area) {
  double open_fraction = 0.0;
  double air_open_fraction = 0.0;
  const clip_detail::CornerOpenness piece_openness = clip_detail::ComputeCornerOpenness(distance_to_solid, 4);
  const clip_detail::CornerWetness piece_wetness = clip_detail::ComputeCornerWetness(distance_to_surface, 4);
  for (int triangle_number = 0; triangle_number < 2; ++triangle_number) {
    const clip_detail::TriangleValues triangle_solid_distance =
        clip_detail::ComputeTriangleValues(distance_to_solid, triangle_number);
    const clip_detail::TriangleValues triangle_surface_distance =
        clip_detail::ComputeTriangleValues(distance_to_surface, triangle_number);
    const clip_detail::TrianglePolygon open_part =
        clip_detail::ComputeOpenPartOfTriangle(triangle_solid_distance, piece_openness);
    const clip_detail::TrianglePolygon air_open_part = clip_detail::ComputeSurfaceSideOfTriangle(
        open_part,
        triangle_surface_distance,
        piece_wetness,
        clip_detail::ClipSide::kAboveZero
    );
    open_fraction += clip_detail::ComputeAreaFraction(open_part);
    air_open_fraction += clip_detail::ComputeAreaFraction(air_open_part);
  }
  return {.open_area = 0.5 * area * open_fraction, .air_open_area = 0.5 * area * air_open_fraction};
}

// Gives the part of the line between two cell centres that lies in liquid, from the two centre distances to the
// liquid surface, before it is raised: distance_liquid / (distance_liquid - distance_other), where the line crosses the
// surface. It is the weight of the curvatures at the crossing of the connection; ComputeLiquidShare raises it for the
// pressure distance. No unit, from 0 to 1: 1 when the other centre is not farther out than the liquid one (the line
// does not leave the liquid) and when a distance is NaN, 0 for a liquid centre at or above the surface.
// distance_liquid: m, at the centre of the liquid cell, normally negative. distance_other: m, at the other centre.
// Example: -0.0125 m and 0.0375 m give 0.0125 / 0.05 = 0.25; -0.001 m and 0.1 m give 0.0099 (ComputeLiquidShare
//   gives 0.05).
FLUIDITY_CPU_AND_GPU inline double ComputeUnraisedLiquidShare(double distance_liquid, double distance_other) {
  if (!(distance_other > distance_liquid)) {
    return 1.0;
  }
  const double share = distance_liquid / (distance_liquid - distance_other);
  if (share >= 1.0) {
    return 1.0;
  }
  return share < 0.0 ? 0.0 : share;
}

// Gives the part of the line between two cell centres that lies in liquid, from the two centre distances to the
// liquid surface: ComputeUnraisedLiquidShare, raised to at least kMinLiquidShare (was_raised then), for the pressure
// distance.
// distance_liquid: m, at the centre of the liquid cell, normally negative. distance_other: m, at the other centre.
// Both are finite distances, the caller checks (a NaN distance gives 1, not raised).
FLUIDITY_CPU_AND_GPU inline LiquidShare ComputeLiquidShare(double distance_liquid, double distance_other) {
  const double share = ComputeUnraisedLiquidShare(distance_liquid, distance_other);
  if (share >= 1.0) {
    return {.share = 1.0, .was_raised = false};
  }
  if (share < kMinLiquidShare) {
    return {.share = kMinLiquidShare, .was_raised = true};
  }
  return {.share = share, .was_raised = false};
}

// The two centre distances that the share of a liquid-to-air connection is made from, in m.
struct ShareCentreDistances {
  double liquid;  // At the liquid cell's centre.
  double other;  // At the air end's centre.
};

// Chooses the two centre distances of a liquid-to-air connection: the smoothed ones of both cells when both stay on the
// sides of the present classification (the liquid one below 0, the other at or above 0), else the present ones of
// both, so the two always belong to one field. A smoothed value across 0 (a feature thinner than the smoothing radius)
// would put the crossing outside the line between the centres. A cell with no smoothed centre has shift 0, and a pair
// with one such cell takes the present distances, as a pair with a NaN does.
// liquid_present, other_present: m, the present centre distances. liquid_shift, other_shift: m, smoothed minus present
// (0: none). Example: present -0.067 and 0.329 with shifts +0.127 and +0.643 (smoothed +0.060 and +0.972) give
// -0.067 and 0.329; shifts -0.01 and +0.02 give -0.077 and 0.349.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: four distances in m; the names say which is which.
FLUIDITY_CPU_AND_GPU inline ShareCentreDistances
ComputeShareCentreDistances(double liquid_present, double liquid_shift, double other_present, double other_shift) {
  // The smoothed centre is rebuilt as present + shift, which can differ from the record's value by one rounding step,
  // and a shift of exactly 0 is read as "no smoothed centre".
  const double smoothed_liquid = liquid_present + liquid_shift;
  const double smoothed_other = other_present + other_shift;
  const bool has_both_smoothed = liquid_shift != 0.0 && other_shift != 0.0;
  const bool is_smoothed_pair_kept = has_both_smoothed && smoothed_liquid < 0.0 && smoothed_other >= 0.0;
  if (is_smoothed_pair_kept) {
    return {.liquid = smoothed_liquid, .other = smoothed_other};
  }
  return {.liquid = liquid_present, .other = other_present};
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// The volumes of one cell. All are m3.
struct CellVolumes {
  double filled_volume = 0;  // Where the surface distance is below 0 and the solid distance above 0: open liquid.
  double air_volume = 0;  // Where the surface distance and the solid distance are both above 0: open air.
  double open_volume = 0;  // Where the solid distance is above 0: open liquid and open air.
};

namespace clip_detail {

// A point of a cell in units of the cell width, with the two linear distances at that point.
struct CellPoint {
  double position[3];  // Cell widths from corner 0, each from 0 to 1.
  double distance[2];  // Index 0: m to the liquid surface. Index 1: m to the solid.
};

// Four points, the corners of one tetrahedron.
struct CellTetrahedron {
  CellPoint point[4];
};

// A tetrahedron cut into at most 3 tetrahedra.
struct CellTetrahedra {
  CellTetrahedron tetrahedron[3];
  int tetrahedron_count;
};

// Gives bit `axis` (0 = x, 1 = y, 2 = z) of cell corner `corner`: 0 or 1. Unsigned arithmetic, as bit operations need.
FLUIDITY_CPU_AND_GPU constexpr int ComputeCornerBit(int corner, int axis) {
  return static_cast<int>((static_cast<unsigned>(corner) >> static_cast<unsigned>(axis)) & 1U);
}

// Gives the corner that shares the cell edge along `axis` with cell corner `corner`.
FLUIDITY_CPU_AND_GPU constexpr int ComputeCornerAcrossEdge(int corner, int axis) {
  return static_cast<int>(static_cast<unsigned>(corner) ^ (1U << static_cast<unsigned>(axis)));
}

// Gives the point on the edge from `kept` to `dropped` where distance `field` times `sign` is 0. Both distances are
// linear on an edge, so they are cut the same way. `kept` has the value above 0 and `dropped` has it at most 0, so
// the two values differ.
FLUIDITY_CPU_AND_GPU inline CellPoint
ComputeEdgeCut(const CellPoint& kept, const CellPoint& dropped, int field, double sign) {
  const double kept_value = sign * kept.distance[field];
  const double dropped_value = sign * dropped.distance[field];
  const double cut_fraction = kept_value / (kept_value - dropped_value);
  CellPoint cut{};
  for (int axis = 0; axis < 3; ++axis) {
    cut.position[axis] = kept.position[axis] + cut_fraction * (dropped.position[axis] - kept.position[axis]);
  }
  for (int index = 0; index < 2; ++index) {
    cut.distance[index] = kept.distance[index] + cut_fraction * (dropped.distance[index] - kept.distance[index]);
  }
  return cut;
}

// Gives the three tetrahedra of a triangular prism whose triangles are (a, b, c) and (a_end, b_end, c_end), joined by
// the edges a to a_end, b to b_end and c to c_end.
FLUIDITY_CPU_AND_GPU inline CellTetrahedra BuildPrismTetrahedra(
    const CellPoint& a,
    const CellPoint& b,
    const CellPoint& c,
    const CellPoint& a_end,
    const CellPoint& b_end,
    const CellPoint& c_end
) {
  CellTetrahedra result{};
  result.tetrahedron[0] = {{a, b, c, a_end}};
  result.tetrahedron[1] = {{b, c, a_end, b_end}};
  result.tetrahedron[2] = {{c, a_end, b_end, c_end}};
  result.tetrahedron_count = 3;
  return result;
}

// Keeps the part of `input` where distance `field` times `sign` is above 0. Points with the value 0 or below are
// dropped. Gives 0 tetrahedra when all four are dropped, 1 when one or four are kept, and 3 when two or three are kept
// (the kept part is a prism, cut into 3 tetrahedra).
FLUIDITY_CPU_AND_GPU inline CellTetrahedra
ComputeClippedTetrahedron(const CellTetrahedron& input, int field, double sign) {
  CellPoint kept[4];
  CellPoint dropped[4];
  int kept_count = 0;
  int dropped_count = 0;
  for (const CellPoint& point : input.point) {
    if (sign * point.distance[field] > 0.0) {
      kept[kept_count++] = point;
    } else {
      dropped[dropped_count++] = point;
    }
  }
  CellTetrahedra result{};
  if (kept_count == 4) {
    result.tetrahedron[0] = input;
    result.tetrahedron_count = 1;
  } else if (kept_count == 1) {
    CellTetrahedron corner_piece{};
    corner_piece.point[0] = kept[0];
    corner_piece.point[1] = ComputeEdgeCut(kept[0], dropped[0], field, sign);
    corner_piece.point[2] = ComputeEdgeCut(kept[0], dropped[1], field, sign);
    corner_piece.point[3] = ComputeEdgeCut(kept[0], dropped[2], field, sign);
    result.tetrahedron[0] = corner_piece;
    result.tetrahedron_count = 1;
  } else if (kept_count == 3) {
    result = BuildPrismTetrahedra(
        kept[0],
        kept[1],
        kept[2],
        ComputeEdgeCut(kept[0], dropped[0], field, sign),
        ComputeEdgeCut(kept[1], dropped[0], field, sign),
        ComputeEdgeCut(kept[2], dropped[0], field, sign)
    );
  } else if (kept_count == 2) {
    // The kept part has the points kept[0], the cuts on its two edges to dropped[0] and dropped[1], and the same for
    // kept[1]: a prism between the two triangles at kept[0] and at kept[1].
    result = BuildPrismTetrahedra(
        kept[0],
        ComputeEdgeCut(kept[0], dropped[0], field, sign),
        ComputeEdgeCut(kept[0], dropped[1], field, sign),
        kept[1],
        ComputeEdgeCut(kept[1], dropped[0], field, sign),
        ComputeEdgeCut(kept[1], dropped[1], field, sign)
    );
  }
  return result;
}

// Gives the volume of a tetrahedron in cubic cell widths.
FLUIDITY_CPU_AND_GPU inline double ComputeTetrahedronVolume(const CellTetrahedron& tetrahedron) {
  double edge[3][3];
  for (int vertex = 0; vertex < 3; ++vertex) {
    for (int axis = 0; axis < 3; ++axis) {
      edge[vertex][axis] = tetrahedron.point[vertex + 1].position[axis] - tetrahedron.point[0].position[axis];
    }
  }
  const double determinant = edge[0][0] * (edge[1][1] * edge[2][2] - edge[1][2] * edge[2][1])
      - edge[0][1] * (edge[1][0] * edge[2][2] - edge[1][2] * edge[2][0])
      + edge[0][2] * (edge[1][0] * edge[2][1] - edge[1][1] * edge[2][0]);
  return (determinant < 0.0 ? -determinant : determinant) / 6.0;
}

// Gives the sum of the volumes of the tetrahedra in cubic cell widths.
FLUIDITY_CPU_AND_GPU inline double ComputeTotalVolume(const CellTetrahedra& tetrahedra) {
  double volume = 0.0;
  for (int index = 0; index < tetrahedra.tetrahedron_count; ++index) {
    volume += ComputeTetrahedronVolume(tetrahedra.tetrahedron[index]);
  }
  return volume;
}

// Gives true when all four points of `tetrahedron` have distance `field` exactly 0.
FLUIDITY_CPU_AND_GPU inline bool ComputeAreAllZero(const CellTetrahedron& tetrahedron, int field) {
  bool are_all_zero = true;
  for (const CellPoint& point : tetrahedron.point) {
    are_all_zero = are_all_zero && point.distance[field] == 0.0;
  }
  return are_all_zero;
}

// Gives the open part of `whole`, a tetrahedron of a cell: where its solid distance (index 1) is above 0. A tetrahedron
// whose four solid distances are all exactly 0 is open whole when `cell_openness` is kSomeCornerOpen (any of the cell's
// eight corners has a solid distance above 0) and blocked otherwise, so the part does not depend on the diagonal of the
// cell.
FLUIDITY_CPU_AND_GPU inline CellTetrahedra
ComputeOpenPartOfTetrahedron(const CellTetrahedron& whole, CornerOpenness cell_openness) {
  if (ComputeAreAllZero(whole, 1)) {
    CellTetrahedra open_whole{};
    if (cell_openness == CornerOpenness::kSomeCornerOpen) {
      open_whole.tetrahedron[0] = whole;
      open_whole.tetrahedron_count = 1;
    }
    return open_whole;
  }
  return ComputeClippedTetrahedron(whole, 1, 1.0);
}

// Gives the part of `open_piece`, a piece of the open part of `whole`, that lies in liquid (`sign` -1: surface distance
// below 0) or in air (`sign` 1: above 0). A tetrahedron `whole` of the cell whose four surface distances are all
// exactly 0 is liquid whole when `cell_wetness` is kSomeCornerWet (any of the cell's eight corners has a surface
// distance below 0), air whole when it is kOnlyAirAndSurfaceCorners (no corner below 0, some above 0), and neither when
// every corner is 0. The surface distance of `whole` is read from `whole`, because a piece cut from it carries cut
// points whose distances are not the corner values. clang-tidy: `whole` and `open_piece` are two tetrahedra of
// different meaning; the swappable-parameters check flags them. NOLINTBEGIN(bugprone-easily-swappable-parameters)
FLUIDITY_CPU_AND_GPU inline CellTetrahedra ComputeSurfaceSideOfPiece(
    const CellTetrahedron& whole,
    const CellTetrahedron& open_piece,
    CornerWetness cell_wetness,
    double sign
) {
  if (ComputeAreAllZero(whole, 0)) {
    CellTetrahedra kept_whole{};
    const ClipSide side = sign < 0.0 ? ClipSide::kZeroOrBelow : ClipSide::kAboveZero;
    if (ComputeHoldsSide(cell_wetness, side)) {
      kept_whole.tetrahedron[0] = open_piece;
      kept_whole.tetrahedron_count = 1;
    }
    return kept_whole;
  }
  return ComputeClippedTetrahedron(open_piece, 0, sign);
}
// NOLINTEND(bugprone-easily-swappable-parameters)

}  // namespace clip_detail

// Gives the cell corner (0 to 7, bit 0 = x, 1 = y, 2 = z) of vertex 0 to 3 of tetrahedron 0 to 5. The tetrahedra are
// {0,1,3,7} {0,1,5,7} {0,2,3,7} {0,2,6,7} {0,4,5,7} {0,4,6,7}: all share the diagonal from corner 0 to corner 7, so
// neighbouring cells cut their common face along the same diagonal. A function, not a namespace-scope table: GPU code
// cannot read one.
FLUIDITY_CPU_AND_GPU constexpr int ToTetrahedronCorner(int tetrahedron, int vertex) {
  constexpr int kCorners[6][4] = {{0, 1, 3, 7}, {0, 1, 5, 7}, {0, 2, 3, 7}, {0, 2, 6, 7}, {0, 4, 5, 7}, {0, 4, 6, 7}};
  return kCorners[tetrahedron][vertex];
}

// Gives the liquid, air and open volumes of one cell, cut into the six tetrahedra of ToTetrahedronCorner. Inside a
// tetrahedron both distances are linear in the corner values. A distance of exactly 0 counts as blocked for the solid
// and as not liquid for the surface, except for a tetrahedron whose four distances are all exactly 0 (the rule that
// makes the volumes of a surface on grid planes the same whichever way the cell is cut): one whose four solid
// distances are 0 is open whole when any of the cell's eight solid distances is above 0 and blocked otherwise, and one
// whose four surface distances are 0 is liquid whole when any of the cell's eight surface distances is below 0, air
// whole when none is below 0 and any is above 0, and neither when all eight are 0. So a cell with all eight solid
// distances 0 is blocked, and a cell keeps its whole volume between solid planes only when it has a corner above 0: a
// one-cell channel between two solids on grid planes (all eight corners 0) is closed, as corner values cannot tell it
// from a solid one cell thick.
//
// distance_to_surface: m at the 8 corners, negative inside the liquid. distance_to_solid: m at the 8 corners, negative
// inside a solid. Both in grid::FindCornerPlaces order. cell_width: m, the cell's edge.
// clang-tidy: the adjacent pair follows the design's signature order; the swappable-parameters check flags it.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
FLUIDITY_CPU_AND_GPU inline CellVolumes
ComputeCellVolumes(const double distance_to_surface[8], const double distance_to_solid[8], double cell_width) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  double filled_cell_widths = 0.0;
  double air_cell_widths = 0.0;
  double open_cell_widths = 0.0;
  const clip_detail::CornerOpenness cell_openness = clip_detail::ComputeCornerOpenness(distance_to_solid, 8);
  const clip_detail::CornerWetness cell_wetness = clip_detail::ComputeCornerWetness(distance_to_surface, 8);
  for (int tetrahedron_number = 0; tetrahedron_number < 6; ++tetrahedron_number) {
    clip_detail::CellTetrahedron whole{};
    for (int vertex = 0; vertex < 4; ++vertex) {
      const int corner = ToTetrahedronCorner(tetrahedron_number, vertex);
      for (int axis = 0; axis < 3; ++axis) {
        whole.point[vertex].position[axis] = static_cast<double>(clip_detail::ComputeCornerBit(corner, axis));
      }
      whole.point[vertex].distance[0] = distance_to_surface[corner];
      whole.point[vertex].distance[1] = distance_to_solid[corner];
    }
    const clip_detail::CellTetrahedra open_part = clip_detail::ComputeOpenPartOfTetrahedron(whole, cell_openness);
    open_cell_widths += clip_detail::ComputeTotalVolume(open_part);
    for (int index = 0; index < open_part.tetrahedron_count; ++index) {
      const clip_detail::CellTetrahedra filled_part =
          clip_detail::ComputeSurfaceSideOfPiece(whole, open_part.tetrahedron[index], cell_wetness, -1.0);
      filled_cell_widths += clip_detail::ComputeTotalVolume(filled_part);
      const clip_detail::CellTetrahedra air_part =
          clip_detail::ComputeSurfaceSideOfPiece(whole, open_part.tetrahedron[index], cell_wetness, 1.0);
      air_cell_widths += clip_detail::ComputeTotalVolume(air_part);
    }
  }
  const double cell_volume = cell_width * cell_width * cell_width;
  return {
      .filled_volume = cell_volume * filled_cell_widths,
      .air_volume = cell_volume * air_cell_widths,
      .open_volume = cell_volume * open_cell_widths,
  };
}

namespace clip_detail {

// Writes into `group` the lowest corner number reached from each corner along open cell edges, and -1 for a corner that
// is not open. An edge is open when both of its corners have a solid distance above 0.
FLUIDITY_CPU_AND_GPU inline void ComputeOpenGroups(const double distance_to_solid[8], int group[8]) {
  for (int corner = 0; corner < 8; ++corner) {
    group[corner] = distance_to_solid[corner] > 0.0 ? corner : -1;
  }
  // One pass over every edge carries the lowest number at least one edge on. The shortest path between two corners of a
  // group, along open edges only, has at most 4 edges (open corners 0, 2, 3, 4, 5 need 4: 3-2-0-4-5), so 4 passes
  // spread it over a group.
  for (int pass = 0; pass < 4; ++pass) {
    for (int corner = 0; corner < 8; ++corner) {
      for (int axis = 0; axis < 3; ++axis) {
        const int neighbour = ComputeCornerAcrossEdge(corner, axis);
        const bool is_open_edge = group[corner] >= 0 && group[neighbour] >= 0;
        if (is_open_edge) {
          const int lowest = group[corner] < group[neighbour] ? group[corner] : group[neighbour];
          group[corner] = lowest;
          group[neighbour] = lowest;
        }
      }
    }
  }
}

}  // namespace clip_detail

// Finds a thin solid that leaves liquid on two sides inside one cell. A corner is open when its solid distance is above
// 0 and wet when its surface distance is below 0. An edge of the cell is open when both of its corners are open: the
// solid distance is linear along the edge, so no solid crosses it. The open corners fall into groups joined along open
// edges. Returns kCellSplitBySolid when two or more groups each hold a wet corner, kNone otherwise. Two wet corners
// joined through an open corner that is not wet are one group. Open groups without a wet corner do not count. A corner
// at surface distance exactly 0 is not wet: it holds no liquid, as in ComputeCellVolumes. Only the 12 cube edges join
// corners. The diagonals of the six tetrahedra are deliberately not used: corners 0 and 7 wet and open with the other
// six solid are two groups, a split, although the tetrahedra join them along the body diagonal. Do not change one
// rule to match the other.
// distance_to_surface: m at the 8 corners. distance_to_solid: m at the 8 corners. Both in grid::FindCornerPlaces order.
// clang-tidy: the adjacent pair follows the design's signature order; the swappable-parameters check flags it.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
FLUIDITY_CPU_AND_GPU inline PressureError
CheckCellSplitBySolid(const double distance_to_surface[8], const double distance_to_solid[8]) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  int group[8];
  clip_detail::ComputeOpenGroups(distance_to_solid, group);
  // A group is counted at its lowest wet corner: a wet corner whose group has no lower wet corner.
  int wet_group_count = 0;
  for (int corner = 0; corner < 8; ++corner) {
    bool is_first_wet_corner_of_group = group[corner] >= 0 && distance_to_surface[corner] < 0.0;
    for (int earlier = 0; earlier < corner; ++earlier) {
      const bool is_wet_in_same_group = group[earlier] == group[corner] && distance_to_surface[earlier] < 0.0;
      is_first_wet_corner_of_group = is_first_wet_corner_of_group && !is_wet_in_same_group;
    }
    wet_group_count += is_first_wet_corner_of_group ? 1 : 0;
  }
  return wet_group_count >= 2 ? PressureError::kCellSplitBySolid : PressureError::kNone;
}

namespace clip_detail {

// A convex polygon of cell points: a triangle or quadrilateral cut by one plane has at most 5 points.
struct CellPolygon {
  CellPoint point[5];
  int point_count;
};

// Keeps the part of `polygon` where distance `field` times `sign` is above 0, as ComputeClippedTetrahedron does for a
// tetrahedron. Both distances and the position are linear along an edge, so a cut point is found by ComputeEdgeCut.
FLUIDITY_CPU_AND_GPU inline CellPolygon ComputeClippedCellPolygon(const CellPolygon& polygon, int field, double sign) {
  CellPolygon clipped{};
  for (int point_number = 0; point_number < polygon.point_count; ++point_number) {
    const CellPoint& current = polygon.point[point_number];
    const CellPoint& next = polygon.point[(point_number + 1) % polygon.point_count];
    const bool current_is_kept = sign * current.distance[field] > 0.0;
    const bool next_is_kept = sign * next.distance[field] > 0.0;
    if (current_is_kept) {
      clipped.point[clipped.point_count++] = current;
    }
    if (current_is_kept && !next_is_kept) {
      clipped.point[clipped.point_count++] = ComputeEdgeCut(current, next, field, sign);
    } else if (!current_is_kept && next_is_kept) {
      clipped.point[clipped.point_count++] = ComputeEdgeCut(next, current, field, sign);
    }
  }
  return clipped;
}

// Gives the polygon where the solid distance (index 1) of `tetrahedron` is 0: a triangle when one point is open or one
// is blocked, a quadrilateral when two are each, and no points when all four are on one side. A point is open when its
// solid distance is above 0, as everywhere in this header. The polygon's points carry the surface distance too. A
// blocked point at solid distance exactly 0 is itself a point of the polygon, so one open point and three at 0 give
// the triangle of those three; ComputeIsSolidSurfaceOfTetrahedron says whether that triangle is a solid surface.
FLUIDITY_CPU_AND_GPU inline CellPolygon ComputeSolidSurfacePolygon(const CellTetrahedron& tetrahedron) {
  CellPoint open[4];
  CellPoint blocked[4];
  int open_count = 0;
  int blocked_count = 0;
  for (const CellPoint& point : tetrahedron.point) {
    if (point.distance[1] > 0.0) {
      open[open_count++] = point;
    } else {
      blocked[blocked_count++] = point;
    }
  }
  CellPolygon polygon{};
  if (open_count == 1) {
    polygon.point[0] = ComputeEdgeCut(open[0], blocked[0], 1, 1.0);
    polygon.point[1] = ComputeEdgeCut(open[0], blocked[1], 1, 1.0);
    polygon.point[2] = ComputeEdgeCut(open[0], blocked[2], 1, 1.0);
    polygon.point_count = 3;
  } else if (open_count == 3) {
    polygon.point[0] = ComputeEdgeCut(open[0], blocked[0], 1, 1.0);
    polygon.point[1] = ComputeEdgeCut(open[1], blocked[0], 1, 1.0);
    polygon.point[2] = ComputeEdgeCut(open[2], blocked[0], 1, 1.0);
    polygon.point_count = 3;
  } else if (open_count == 2) {
    // The four edges between an open and a blocked point, in the order that goes round the quadrilateral.
    polygon.point[0] = ComputeEdgeCut(open[0], blocked[0], 1, 1.0);
    polygon.point[1] = ComputeEdgeCut(open[0], blocked[1], 1, 1.0);
    polygon.point[2] = ComputeEdgeCut(open[1], blocked[1], 1, 1.0);
    polygon.point[3] = ComputeEdgeCut(open[1], blocked[0], 1, 1.0);
    polygon.point_count = 4;
  }
  return polygon;
}

// Keeps the half of `tetrahedron` whose position along `axis` (0 = x, 1 = y, 2 = z) is above 0.5 (`high_bit` 1) or
// below it (`high_bit` 0). A point on the mid-plane belongs to neither half, so the two halves add to the whole. The
// distances of the result's points are overwritten by the plane distance (index 0), which is no longer needed.
// clang-tidy: two adjacent ints of one meaning each, an axis and a side bit; the swappable-parameters check flags them.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
FLUIDITY_CPU_AND_GPU inline CellTetrahedra
ComputeHalfOfTetrahedron(const CellTetrahedron& tetrahedron, int axis, int high_bit) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  CellTetrahedron input = tetrahedron;
  for (CellPoint& point : input.point) {
    point.distance[0] = point.position[axis] - 0.5;
  }
  return ComputeClippedTetrahedron(input, 0, high_bit == 1 ? 1.0 : -1.0);
}

// Gives the volume, in cubic cell widths, of the part of `tetrahedron` that lies in cell eighth `eighth` (bit 0 = high
// x, bit 1 = high y, bit 2 = high z), cutting the x, y and z mid-planes in turn.
FLUIDITY_CPU_AND_GPU inline double ComputeVolumeInEighth(const CellTetrahedron& tetrahedron, int eighth) {
  const CellTetrahedra x_half = ComputeHalfOfTetrahedron(tetrahedron, 0, ComputeCornerBit(eighth, 0));
  double volume = 0.0;
  for (int x_index = 0; x_index < x_half.tetrahedron_count; ++x_index) {
    const CellTetrahedra y_half = ComputeHalfOfTetrahedron(x_half.tetrahedron[x_index], 1, ComputeCornerBit(eighth, 1));
    for (int y_index = 0; y_index < y_half.tetrahedron_count; ++y_index) {
      const CellTetrahedra z_half =
          ComputeHalfOfTetrahedron(y_half.tetrahedron[y_index], 2, ComputeCornerBit(eighth, 2));
      volume += ComputeTotalVolume(z_half);
    }
  }
  return volume;
}

// Adds the volume of each tetrahedron of `tetrahedra` to the cell eighth it lies in, in cubic cell widths.
// eighth_cell_widths: 8 cubic cell widths, bit 0 = high x, bit 1 = high y, bit 2 = high z; only added to.
FLUIDITY_CPU_AND_GPU inline void ApplyEighthVolumes(const CellTetrahedra& tetrahedra, double eighth_cell_widths[8]) {
  for (int index = 0; index < tetrahedra.tetrahedron_count; ++index) {
    for (int eighth = 0; eighth < 8; ++eighth) {
      eighth_cell_widths[eighth] += ComputeVolumeInEighth(tetrahedra.tetrahedron[index], eighth);
    }
  }
}

// Gives the tetrahedron whose four points are corners ToTetrahedronCorner(tetrahedron_number, 0 to 3) of the cell,
// with the corner distances.
// clang-tidy: two adjacent arrays of one meaning each, surface and solid distances, in the order of the other
// functions here; the swappable-parameters check flags them.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
FLUIDITY_CPU_AND_GPU inline CellTetrahedron
BuildCellTetrahedron(int tetrahedron_number, const double distance_to_surface[8], const double distance_to_solid[8]) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  CellTetrahedron whole{};
  for (int vertex = 0; vertex < 4; ++vertex) {
    const int corner = ToTetrahedronCorner(tetrahedron_number, vertex);
    for (int axis = 0; axis < 3; ++axis) {
      whole.point[vertex].position[axis] = static_cast<double>(ComputeCornerBit(corner, axis));
    }
    whole.point[vertex].distance[0] = distance_to_surface[corner];
    whole.point[vertex].distance[1] = distance_to_solid[corner];
  }
  return whole;
}

}  // namespace clip_detail

// Gives the liquid volume of each of the 8 eighths of a cell: the open liquid of ComputeCellVolumes (surface distance
// below 0, solid distance above 0, same six tetrahedra and same zero rules), with each clipped piece cut by the cell's
// three mid-planes and its volume added to the eighth it lies in. The 8 values are >= 0 and add to
// ComputeCellVolumes(...).filled_volume within round-off.
// distance_to_surface: m at the 8 corners, negative inside the liquid. distance_to_solid: m at the 8 corners, negative
// inside a solid. Both in grid::FindCornerPlaces order. cell_width: m, the cell's edge.
// filled_volume_in_cell_eighth: m3, written for the 8 eighths, bit 0 = high x, bit 1 = high y, bit 2 = high z; must not
// alias the distances.
FLUIDITY_CPU_AND_GPU inline void ComputeCellEighthVolumes(
    const double distance_to_surface[8],
    const double distance_to_solid[8],
    double cell_width,
    double filled_volume_in_cell_eighth[8]
) {
  double eighth_cell_widths[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  const clip_detail::CornerOpenness cell_openness = clip_detail::ComputeCornerOpenness(distance_to_solid, 8);
  const clip_detail::CornerWetness cell_wetness = clip_detail::ComputeCornerWetness(distance_to_surface, 8);
  for (int tetrahedron_number = 0; tetrahedron_number < 6; ++tetrahedron_number) {
    const clip_detail::CellTetrahedron whole =
        clip_detail::BuildCellTetrahedron(tetrahedron_number, distance_to_surface, distance_to_solid);
    const clip_detail::CellTetrahedra open_part = clip_detail::ComputeOpenPartOfTetrahedron(whole, cell_openness);
    for (int index = 0; index < open_part.tetrahedron_count; ++index) {
      const clip_detail::CellTetrahedra filled_part =
          clip_detail::ComputeSurfaceSideOfPiece(whole, open_part.tetrahedron[index], cell_wetness, -1.0);
      clip_detail::ApplyEighthVolumes(filled_part, eighth_cell_widths);
    }
  }
  const double cell_volume = cell_width * cell_width * cell_width;
  for (int eighth = 0; eighth < 8; ++eighth) {
    filled_volume_in_cell_eighth[eighth] = cell_volume * eighth_cell_widths[eighth];
  }
}

// A part of a surface: where its centre is and how large it is.
struct CoveredPart {
  Vec3 centre_offset{};  // m from the cell's low corner (corner 0). The cell's centre when area is 0.
  double area = 0;  // m2. 0 when the cell has no such part.
};

namespace clip_detail {

// The running sums of a covered surface, in cell widths: the area, and the area times the centre.
struct CoveredSums {
  double area_cell_widths;
  double area_times_centre[3];
};

// Adds to `sums` the area of `polygon` and its area times its centroid. The fan of triangles from the first point:
// area = half the length of the cross product of its two edges.
FLUIDITY_CPU_AND_GPU inline void ApplyCoveredPolygon(const CellPolygon& polygon, CoveredSums& sums) {
  for (int point_number = 1; point_number + 1 < polygon.point_count; ++point_number) {
    const CellPoint& first = polygon.point[0];
    const CellPoint& second = polygon.point[point_number];
    const CellPoint& third = polygon.point[point_number + 1];
    const Vec3 fan_edge_one = {
        .x = second.position[0] - first.position[0],
        .y = second.position[1] - first.position[1],
        .z = second.position[2] - first.position[2],
    };
    const Vec3 fan_edge_two = {
        .x = third.position[0] - first.position[0],
        .y = third.position[1] - first.position[1],
        .z = third.position[2] - first.position[2],
    };
    const double fan_area = 0.5 * math::Length(math::Cross(fan_edge_one, fan_edge_two));
    sums.area_cell_widths += fan_area;
    for (int axis = 0; axis < 3; ++axis) {
      const double fan_centre = (first.position[axis] + second.position[axis] + third.position[axis]) / 3.0;
      sums.area_times_centre[axis] += fan_area * fan_centre;
    }
  }
}

// Gives the face of the cell perpendicular to `axis` (0 = x, 1 = y, 2 = z) on its low side (`side_bit` 0) or high side
// (`side_bit` 1) as a quadrilateral of its four corners, in order round the square. The points carry the corners'
// surface and solid distances.
// clang-tidy: the adjacent pair follows the signature order of the other functions here; the swappable-parameters check
// flags it.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
FLUIDITY_CPU_AND_GPU inline CellPolygon
BuildCellFacePolygon(int axis, int side_bit, const double distance_to_surface[8], const double distance_to_solid[8]) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  CellPolygon face{};
  const int first_in_plane = (axis + 1) % 3;
  const int second_in_plane = (axis + 2) % 3;
  // The corners of the square in order round it, as (bit along the first axis, bit along the second axis).
  const int first_bit[4] = {0, 1, 1, 0};
  const int second_bit[4] = {0, 0, 1, 1};
  // The change of corner number for one step along x, y and z.
  const int corner_step[3] = {1, 2, 4};
  for (int point_number = 0; point_number < 4; ++point_number) {
    const int corner = side_bit * corner_step[axis] + first_bit[point_number] * corner_step[first_in_plane]
        + second_bit[point_number] * corner_step[second_in_plane];
    for (int position_axis = 0; position_axis < 3; ++position_axis) {
      face.point[point_number].position[position_axis] = static_cast<double>(ComputeCornerBit(corner, position_axis));
    }
    face.point[point_number].distance[0] = distance_to_surface[corner];
    face.point[point_number].distance[1] = distance_to_solid[corner];
  }
  face.point_count = 4;
  return face;
}

// Gives true when all four corners of `face` have solid distance exactly 0.
FLUIDITY_CPU_AND_GPU inline bool ComputeIsFaceOnSolidPlane(const CellPolygon& face) {
  bool is_on_solid_plane = true;
  for (int point_number = 0; point_number < face.point_count; ++point_number) {
    is_on_solid_plane = is_on_solid_plane && face.point[point_number].distance[1] == 0.0;
  }
  return is_on_solid_plane;
}

// Adds to `sums` the wet part of `face`, a quadrilateral of the cell's corners in order round the square: each of the
// triangles (point 0, 1, 2) and (point 0, 2, 3), which are the face piece's triangles {0,1,3} and {0,2,3}, is cut to
// where the surface distance is below 0, except that a triangle whose three surface distances are all exactly 0 is wet
// whole when `cell_wetness` is kSomeCornerWet (any corner of the whole cell has a surface distance below 0) and dry
// otherwise.
FLUIDITY_CPU_AND_GPU inline void
ApplyWetPartOfFace(const CellPolygon& face, CornerWetness cell_wetness, CoveredSums& sums) {
  for (int second_point = 1; second_point <= 2; ++second_point) {
    CellPolygon triangle{};
    triangle.point[0] = face.point[0];
    triangle.point[1] = face.point[second_point];
    triangle.point[2] = face.point[second_point + 1];
    triangle.point_count = 3;
    const bool are_surface_distances_all_zero = triangle.point[0].distance[0] == 0.0
        && triangle.point[1].distance[0] == 0.0 && triangle.point[2].distance[0] == 0.0;
    if (are_surface_distances_all_zero) {
      if (cell_wetness == CornerWetness::kSomeCornerWet) {
        ApplyCoveredPolygon(triangle, sums);
      }
    } else {
      ApplyCoveredPolygon(ComputeClippedCellPolygon(triangle, 0, -1.0), sums);
    }
  }
}

// Gives the cell corner across the inner triangle of tetrahedron `tetrahedron_number` that leaves out its vertex
// `left_out_vertex` (1 or 2, a middle vertex): the triangle joins corners 0 and 7 and the tetrahedron's other middle
// vertex, and the corner given is the fourth corner of the other tetrahedron of ToTetrahedronCorner that holds it.
FLUIDITY_CPU_AND_GPU constexpr int ComputeCornerAcrossInnerTriangle(int tetrahedron_number, int left_out_vertex) {
  const int shared_corner = ToTetrahedronCorner(tetrahedron_number, 3 - left_out_vertex);
  int across_corner = shared_corner;
  for (int other = 0; other < 6; ++other) {
    const int first_middle = ToTetrahedronCorner(other, 1);
    const int second_middle = ToTetrahedronCorner(other, 2);
    const bool is_other_holder =
        other != tetrahedron_number && (first_middle == shared_corner || second_middle == shared_corner);
    if (is_other_holder) {
      across_corner = first_middle == shared_corner ? second_middle : first_middle;
    }
  }
  return across_corner;
}

// Gives whether the zero set of the solid distance in tetrahedron `tetrahedron_number` of the cell is solid surface:
// true, except when the tetrahedron has one corner above 0 and three at solid distance exactly 0. Those three are a
// triangle of cell corners, and it is solid surface only between open space and solid: when it lies inside the cell
// (it holds corners 0 and 7) and the fourth corner of the other tetrahedron that holds it is below 0, as on a solid
// plane x = y through the cell's diagonal. Between two open tetrahedra it joins corners that a solid only touches (the
// inner triangles of a cell with solid planes on two of its faces). In a cell face it is either part of a face whose
// four corners are 0, which ComputeLiquidCoveredSolid counts whole, or it only touches a solid (the opening of a pit).
// distance_to_solid: m at the cell's 8 corners.
FLUIDITY_CPU_AND_GPU inline bool
ComputeIsSolidSurfaceOfTetrahedron(int tetrahedron_number, const double distance_to_solid[8]) {
  int open_count = 0;
  int open_vertex = 0;
  bool are_blocked_corners_zero = true;
  for (int vertex = 0; vertex < 4; ++vertex) {
    const double corner_distance = distance_to_solid[ToTetrahedronCorner(tetrahedron_number, vertex)];
    if (corner_distance > 0.0) {
      ++open_count;
      open_vertex = vertex;
    } else {
      are_blocked_corners_zero = are_blocked_corners_zero && corner_distance == 0.0;
    }
  }
  const bool is_triangle_of_zero_corners = open_count == 1 && are_blocked_corners_zero;
  if (!is_triangle_of_zero_corners) {
    return true;
  }
  const bool is_inner_triangle = open_vertex == 1 || open_vertex == 2;
  if (!is_inner_triangle) {
    return false;
  }
  return distance_to_solid[ComputeCornerAcrossInnerTriangle(tetrahedron_number, open_vertex)] < 0.0;
}

// Gives true when the surface distance of `tetrahedron` is a multiple of its solid distance at its four points
// (surface_i * solid_j == surface_j * solid_i for each pair), so the polygon where the solid distance is 0 lies where
// the surface distance is 0 too: the liquid surface lies on the solid's plane, or the surface distance is 0 on the
// whole tetrahedron.
FLUIDITY_CPU_AND_GPU inline bool ComputeIsSurfaceOnSolidZero(const CellTetrahedron& tetrahedron) {
  bool is_multiple = true;
  for (int first = 0; first < 4; ++first) {
    for (int second = first + 1; second < 4; ++second) {
      const CellPoint& first_point = tetrahedron.point[first];
      const CellPoint& second_point = tetrahedron.point[second];
      const double first_cross = first_point.distance[0] * second_point.distance[1];
      const double second_cross = second_point.distance[0] * first_point.distance[1];
      is_multiple = is_multiple && first_cross == second_cross;
    }
  }
  return is_multiple;
}

// Adds to `sums` the wet part of the solid surface polygon of `tetrahedron`, a tetrahedron of the cell: the part where
// the surface distance is below 0. When the polygon lies in the surface (ComputeIsSurfaceOnSolidZero) that cut has no
// meaning, and the side of the open space decides: the polygon is wet whole when the tetrahedron's open corners (solid
// distance above 0) are below the surface, dry when they are above it, and, when they are on it too, wet whole when
// `cell_wetness` is kSomeCornerWet (any corner of the whole cell has a surface distance below 0).
FLUIDITY_CPU_AND_GPU inline void
ApplyWetPartOfSolidSurface(const CellTetrahedron& tetrahedron, CornerWetness cell_wetness, CoveredSums& sums) {
  const CellPolygon polygon = ComputeSolidSurfacePolygon(tetrahedron);
  if (!ComputeIsSurfaceOnSolidZero(tetrahedron)) {
    ApplyCoveredPolygon(ComputeClippedCellPolygon(polygon, 0, -1.0), sums);
    return;
  }
  double open_surface_distance[4];
  int open_count = 0;
  for (const CellPoint& point : tetrahedron.point) {
    if (point.distance[1] > 0.0) {
      open_surface_distance[open_count++] = point.distance[0];
    }
  }
  const CornerWetness open_side_wetness = ComputeCornerWetness(open_surface_distance, open_count);
  const bool is_open_side_on_surface = open_side_wetness == CornerWetness::kAllCornersOnSurface;
  const bool is_wet = open_side_wetness == CornerWetness::kSomeCornerWet
      || (is_open_side_on_surface && cell_wetness == CornerWetness::kSomeCornerWet);
  if (is_wet) {
    ApplyCoveredPolygon(polygon, sums);
  }
}

}  // namespace clip_detail

// Gives the solid surface that liquid touches in one cell: the solid's boundary in the closed cell, on its open side,
// where the surface distance is below 0. It has two kinds of part.
//   First, in each of the six tetrahedra of ToTetrahedronCorner, the polygon where the solid distance is 0, when
//   ComputeIsSolidSurfaceOfTetrahedron says it is solid surface: a triangle of three cell corners at solid distance
//   exactly 0 counts only when it lies inside the cell between an open tetrahedron and one whose fourth corner is below
//   0 (a solid plane x = y through the cell's diagonal), never in a cell face. Such a polygon is cut where the surface
//   distance is below 0 (ApplyWetPartOfSolidSurface); when the surface lies on it, the open side decides.
//   Second, each cell face whose four corners all have solid distance 0, whole (area cell_width^2, centre at the face's
//   centre before the surface cut), when the cell has a corner above 0; a cell with all eight solid distances 0 counts
//   no face. Corner values cannot tell such a face from one that solids only touch along two opposite edges; it is
//   taken as solid, as ComputeFaceAreas closes it. The face is cut triangle by triangle (the face piece's {0,1,3} and
//   {0,2,3}): a triangle whose three surface distances are all exactly 0 is wet whole when any corner of the cell is
//   below 0, dry otherwise (the triangle split of ComputeFaceAreas, with the wetness of the whole cell).
// The area is the sum of the part areas and the centre is their area-weighted centroid. For solids and liquid surfaces
// whose boundaries in the cell lie on grid planes or on one plane through cell corners, they are the true area and
// centre, whichever way the cell is mirrored or turned; a solid face with open cells on both sides is counted by both,
// once from each side.
// distance_to_surface: m at the 8 corners, negative inside the liquid. distance_to_solid: m at the 8 corners, negative
// inside a solid. Both in grid::FindCornerPlaces order. cell_width: m, the cell's edge.
FLUIDITY_CPU_AND_GPU inline CoveredPart
ComputeLiquidCoveredSolid(const double distance_to_surface[8], const double distance_to_solid[8], double cell_width) {
  clip_detail::CoveredSums sums = {};
  const clip_detail::CornerWetness cell_wetness = clip_detail::ComputeCornerWetness(distance_to_surface, 8);
  for (int tetrahedron_number = 0; tetrahedron_number < 6; ++tetrahedron_number) {
    if (clip_detail::ComputeIsSolidSurfaceOfTetrahedron(tetrahedron_number, distance_to_solid)) {
      const clip_detail::CellTetrahedron whole =
          clip_detail::BuildCellTetrahedron(tetrahedron_number, distance_to_surface, distance_to_solid);
      clip_detail::ApplyWetPartOfSolidSurface(whole, cell_wetness, sums);
    }
  }
  const bool cell_has_open_corner =
      clip_detail::ComputeCornerOpenness(distance_to_solid, 8) == clip_detail::CornerOpenness::kSomeCornerOpen;
  const int counted_face_count = cell_has_open_corner ? 6 : 0;
  for (int face_number = 0; face_number < counted_face_count; ++face_number) {
    const clip_detail::CellPolygon face =
        clip_detail::BuildCellFacePolygon(face_number % 3, face_number / 3, distance_to_surface, distance_to_solid);
    if (clip_detail::ComputeIsFaceOnSolidPlane(face)) {
      clip_detail::ApplyWetPartOfFace(face, cell_wetness, sums);
    }
  }
  CoveredPart covered{};
  if (sums.area_cell_widths > 0.0) {
    covered.area = cell_width * cell_width * sums.area_cell_widths;
    covered.centre_offset = {
        .x = cell_width * sums.area_times_centre[0] / sums.area_cell_widths,
        .y = cell_width * sums.area_times_centre[1] / sums.area_cell_widths,
        .z = cell_width * sums.area_times_centre[2] / sums.area_cell_widths,
    };
  } else {
    covered.centre_offset = {.x = 0.5 * cell_width, .y = 0.5 * cell_width, .z = 0.5 * cell_width};
  }
  return covered;
}

// Gives the centre of the open part of a face piece that lies in liquid: the part of the triangles {0,1,3} and {0,2,3}
// where the solid distance is above 0 and the surface distance is at most 0, with the all-zero rule of ComputeFaceAreas
// for a triangle whose three distances are all exactly 0 (as ComputeFaceAreas counts liquid). When
// that part is empty the centre is the piece's centre. The piece is a square, so its side is sqrt(area).
// distance_to_surface: m at the piece's 4 corners, negative inside the liquid. distance_to_solid: m at the 4 corners,
// negative inside a solid. Both in grid::FindCornerPlaces order. area: m2, the piece's whole area. axis: the axis the
// piece is normal to; its corners vary along the other two axes, the lower first (bit 0 of the corner is the lower).
// Returns m from the piece's low corner (corner 0), 0 along `axis`.
FLUIDITY_CPU_AND_GPU inline Vec3 ComputeLiquidCoveredOpenCentre(
    const double distance_to_surface[4],
    const double distance_to_solid[4],
    double area,
    Axis axis
) {
  double fraction_sum = 0.0;
  double fraction_times_centre[2] = {0.0, 0.0};
  const clip_detail::CornerOpenness piece_openness = clip_detail::ComputeCornerOpenness(distance_to_solid, 4);
  const clip_detail::CornerWetness piece_wetness = clip_detail::ComputeCornerWetness(distance_to_surface, 4);
  for (int triangle_number = 0; triangle_number < 2; ++triangle_number) {
    const clip_detail::TriangleValues triangle_solid_distance =
        clip_detail::ComputeTriangleValues(distance_to_solid, triangle_number);
    const clip_detail::TriangleValues triangle_surface_distance =
        clip_detail::ComputeTriangleValues(distance_to_surface, triangle_number);
    const clip_detail::TrianglePolygon open_part =
        clip_detail::ComputeOpenPartOfTriangle(triangle_solid_distance, piece_openness);
    const clip_detail::TrianglePolygon wet_open_part = clip_detail::ComputeSurfaceSideOfTriangle(
        open_part,
        triangle_surface_distance,
        piece_wetness,
        clip_detail::ClipSide::kZeroOrBelow
    );
    // Position of each point in units of the piece's side, from its corner weights.
    double point_position[5][2] = {};
    for (int point_number = 0; point_number < wet_open_part.point_count; ++point_number) {
      for (int corner = 0; corner < 3; ++corner) {
        const int piece_corner = clip_detail::ComputeTriangleCorner(triangle_number, corner);
        const double weight = wet_open_part.points[point_number].weight[corner];
        point_position[point_number][0] += weight * clip_detail::ComputeCornerBit(piece_corner, 0);
        point_position[point_number][1] += weight * clip_detail::ComputeCornerBit(piece_corner, 1);
      }
    }
    for (int point_number = 1; point_number + 1 < wet_open_part.point_count; ++point_number) {
      clip_detail::TrianglePolygon fan{};
      fan.points[0] = wet_open_part.points[0];
      fan.points[1] = wet_open_part.points[point_number];
      fan.points[2] = wet_open_part.points[point_number + 1];
      fan.point_count = 3;
      const double fan_fraction = clip_detail::ComputeAreaFraction(fan);
      fraction_sum += fan_fraction;
      for (int in_plane = 0; in_plane < 2; ++in_plane) {
        const double fan_centre = (point_position[0][in_plane] + point_position[point_number][in_plane]
                                   + point_position[point_number + 1][in_plane])
            / 3.0;
        fraction_times_centre[in_plane] += fan_fraction * fan_centre;
      }
    }
  }
  double first_position = 0.5;
  double second_position = 0.5;
  if (fraction_sum > 0.0) {
    first_position = fraction_times_centre[0] / fraction_sum;
    second_position = fraction_times_centre[1] / fraction_sum;
  }
  const double piece_side = math::Sqrt(area);
  const double first_offset = piece_side * first_position;
  const double second_offset = piece_side * second_position;
  if (axis == Axis::kX) {
    return {.x = 0.0, .y = first_offset, .z = second_offset};
  }
  if (axis == Axis::kY) {
    return {.x = first_offset, .y = 0.0, .z = second_offset};
  }
  return {.x = first_offset, .y = second_offset, .z = 0.0};
}

// NOLINTEND(modernize-avoid-c-arrays)

}  // namespace fluidity::pressure
