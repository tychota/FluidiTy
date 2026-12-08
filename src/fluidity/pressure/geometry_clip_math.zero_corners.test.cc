// Every set of corners at distance exactly 0 that solids and liquid surfaces on grid planes, or on one plane through
// cell corners, give a cell, under the 48 turns and mirrors of the cube: the clip of geometry_clip_math.h against the
// true geometry of the scene, built here from its cells and planes without the clip.
//
// A scene near one cell [0, 1]^3 (cell widths from corner 0) has a solid part and a liquid part.
//   The solid is either cells beside the cell that touch it at exactly a set of its corners (all eight: the cell itself
//   is solid), or the side of a plane through cell corners. The liquid is either the cell (liquid, with air cells
//   beside it that touch it at a set of corners), or air (with liquid cells beside it), or the side of a plane through
//   cell corners, or every corner on the surface.
//   Corner distances are the true distances to those cells and planes, with a far spherical shell (radius 3 cell
//   widths round the cell's centre) for corners that nothing near touches.
//   The true geometry: touching cells leave the whole cell open, and each cell face whose four corners they touch is
//   solid surface (corner values cannot tell it from a face that solids only touch along two edges; the clip takes it
//   as solid, as here); a plane cuts the cell along itself. Volumes integrate the exact cross-section area over z
//   (Simpson's rule on each quarter of the cell, where the area is quadratic), areas and centres come
//   from polygons clipped by the planes.
//   Readings the corners cannot tell apart are fixed as the clip fixes them: a cell with all eight solid distances 0
//   is solid; a cell or face piece with all its surface distances 0 holds neither liquid nor air, and its solid surface
//   is dry.
// The blocked corner areas are the integrals of the corner weights of the triangles {0,1,3} and {0,2,3} over the true
// blocked part: the triangles are fixed for every distance, so they are compared with the geometry, not with a mirror.

#include "fluidity/pressure/geometry_clip_math.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <numbers>
#include <set>
#include <string>
#include <vector>

#include "fluidity/base/axis.h"
#include "fluidity/base/vec3.h"

namespace fluidity::pressure {
namespace {

// NOLINTBEGIN(readability-function-cognitive-complexity)

constexpr double kCellWidth = 0.1;  // m
constexpr unsigned kAllCorners = 255U;  // The set of all eight corners, one bit per corner number.
// Cell widths from every corner of the cell to a far spherical shell of radius 3 round its centre.
constexpr double kFarDistance = 3.0 - std::numbers::sqrt3 / 2.0;
// Quarters of a cell width: every corner of a region cut by two planes through cell corners and the mid-planes of the
// cell has a height that is a multiple of a quarter (the planes' normals have entries -1, 0 and 1), so the
// cross-section area is quadratic between quarters and Simpson's rule on each quarter is exact.
constexpr int kIntervalsPerCellWidth = 4;

int ToBit(unsigned value, int index) {
  return static_cast<int>((value >> static_cast<unsigned>(index)) & 1U);
}

unsigned ToCornerBit(int corner) {
  return 1U << static_cast<unsigned>(corner);
}

using Point2 = std::array<double, 2>;
using Point3 = std::array<double, 3>;  // Cell widths from corner 0.

// ---- The cube's turns and mirrors ----

// Coordinate `axis` of a point goes to coordinate `target_axis[axis]`, as 1 minus itself when bit `axis` of
// `flipped_axes` is set.
struct CubeSymmetry {
  std::array<int, 3> target_axis;
  unsigned flipped_axes;
};

std::vector<CubeSymmetry> BuildCubeSymmetries() {
  std::vector<CubeSymmetry> symmetries;
  std::array<int, 3> target_axis = {0, 1, 2};
  do {
    for (unsigned flipped_axes = 0; flipped_axes < 8; ++flipped_axes) {
      symmetries.push_back({.target_axis = target_axis, .flipped_axes = flipped_axes});
    }
  } while (std::ranges::next_permutation(target_axis).found);
  return symmetries;
}

int ApplyToCorner(const CubeSymmetry& symmetry, int corner) {
  unsigned image = 0;
  for (int axis = 0; axis < 3; ++axis) {
    const bool is_image_bit_set = ToBit(static_cast<unsigned>(corner), axis) != ToBit(symmetry.flipped_axes, axis);
    image |= (is_image_bit_set ? 1U : 0U) << static_cast<unsigned>(symmetry.target_axis[axis]);
  }
  return static_cast<int>(image);
}

unsigned ApplyToCornerSet(const CubeSymmetry& symmetry, unsigned corner_set) {
  unsigned image = 0;
  for (int corner = 0; corner < 8; ++corner) {
    if (ToBit(corner_set, corner) != 0) {
      image |= ToCornerBit(ApplyToCorner(symmetry, corner));
    }
  }
  return image;
}

// ---- Planes through cell corners ----

// The plane normal . p + offset = 0, p in cell widths from corner 0; its positive side is normal . p + offset > 0.
struct CornerPlane {
  std::array<int, 3> normal;
  int offset;
};

// The 28 sides of planes through cell corners: the 6 planes through two opposite edges (x = y, x + y = 1 and the like)
// and the 8 planes through the three neighbours of one corner, each with either side positive.
std::vector<CornerPlane> BuildCornerPlanes() {
  std::vector<CornerPlane> planes = {
      {.normal = {1, -1, 0}, .offset = 0},
      {.normal = {1, 0, -1}, .offset = 0},
      {.normal = {0, 1, -1}, .offset = 0},
      {.normal = {1, 1, 0}, .offset = -1},
      {.normal = {1, 0, 1}, .offset = -1},
      {.normal = {0, 1, 1}, .offset = -1},
  };
  for (unsigned corner = 0; corner < 8; ++corner) {
    CornerPlane plane = {.normal = {1, 1, 1}, .offset = -1};
    for (int axis = 0; axis < 3; ++axis) {
      if (ToBit(corner, axis) != 0) {
        plane.normal[static_cast<std::size_t>(axis)] = -1;
        plane.offset += 1;
      }
    }
    planes.push_back(plane);
  }
  const std::size_t one_side_count = planes.size();
  for (std::size_t index = 0; index < one_side_count; ++index) {
    const CornerPlane& plane = planes[index];
    planes.push_back({.normal = {-plane.normal[0], -plane.normal[1], -plane.normal[2]}, .offset = -plane.offset});
  }
  return planes;
}

CornerPlane ApplyToPlane(const CubeSymmetry& symmetry, const CornerPlane& plane) {
  CornerPlane image = {.normal = {0, 0, 0}, .offset = plane.offset};
  for (int axis = 0; axis < 3; ++axis) {
    const int normal_entry = plane.normal[static_cast<std::size_t>(axis)];
    const bool is_flipped = ToBit(symmetry.flipped_axes, axis) != 0;
    image.normal[static_cast<std::size_t>(symmetry.target_axis[axis])] = is_flipped ? -normal_entry : normal_entry;
    image.offset += is_flipped ? normal_entry : 0;
  }
  return image;
}

CornerPlane ComputeOtherSide(const CornerPlane& plane) {
  return {.normal = {-plane.normal[0], -plane.normal[1], -plane.normal[2]}, .offset = -plane.offset};
}

double ComputePlaneValue(const CornerPlane& plane, const Point3& point) {
  return plane.normal[0] * point[0] + plane.normal[1] * point[1] + plane.normal[2] * point[2] + plane.offset;
}

double ComputeNormalLength(const CornerPlane& plane) {
  return std::sqrt(
      static_cast<double>(
          plane.normal[0] * plane.normal[0] + plane.normal[1] * plane.normal[1] + plane.normal[2] * plane.normal[2]
      )
  );
}

bool ComputeIsSamePlaneSide(const CornerPlane& first, const CornerPlane& second) {
  return first.normal == second.normal && first.offset == second.offset;
}

Point3 ToCornerPoint(int corner) {
  return {
      static_cast<double>(ToBit(static_cast<unsigned>(corner), 0)),
      static_cast<double>(ToBit(static_cast<unsigned>(corner), 1)),
      static_cast<double>(ToBit(static_cast<unsigned>(corner), 2)),
  };
}

// ---- Scenes ----

enum class SolidForm : std::uint8_t {
  kTouchingCells,  // Solid cells beside the cell touch it at exactly `zero_corners`; all eight: the cell is solid.
  kSideOfPlane,  // The solid is the side of `plane` where its value is below 0.
};

struct SolidScene {
  SolidForm form;
  unsigned zero_corners;
  CornerPlane plane;
};

enum class LiquidForm : std::uint8_t {
  kLiquidCell,  // The cell is liquid; air cells beside it touch it at exactly `zero_corners` (not all eight).
  kAirCell,  // The cell is air; liquid cells beside it touch it at exactly `zero_corners` (not all eight).
  kEveryCornerOnSurface,  // All eight surface distances 0.
  kSideOfPlane,  // The liquid is the side of `plane` where its value is below 0.
};

struct LiquidScene {
  LiquidForm form;
  unsigned zero_corners;
  CornerPlane plane;
};

SolidScene ApplyToSolid(const CubeSymmetry& symmetry, const SolidScene& scene) {
  return {
      .form = scene.form,
      .zero_corners = ApplyToCornerSet(symmetry, scene.zero_corners),
      .plane = ApplyToPlane(symmetry, scene.plane),
  };
}

LiquidScene ApplyToLiquid(const CubeSymmetry& symmetry, const LiquidScene& scene) {
  return {
      .form = scene.form,
      .zero_corners = ApplyToCornerSet(symmetry, scene.zero_corners),
      .plane = ApplyToPlane(symmetry, scene.plane),
  };
}

// A key that tells scenes apart, so a scene's image can be found in a list.
using SceneKey = std::array<int, 6>;

SceneKey ToKey(int form, unsigned zero_corners, const CornerPlane& plane) {
  return {form, static_cast<int>(zero_corners), plane.normal[0], plane.normal[1], plane.normal[2], plane.offset};
}

SceneKey ToSolidKey(const SolidScene& scene) {
  const bool is_plane = scene.form == SolidForm::kSideOfPlane;
  const CornerPlane plane = is_plane ? scene.plane : CornerPlane{.normal = {0, 0, 0}, .offset = 0};
  return ToKey(static_cast<int>(scene.form), is_plane ? 0U : scene.zero_corners, plane);
}

SceneKey ToLiquidKey(const LiquidScene& scene) {
  const bool is_plane = scene.form == LiquidForm::kSideOfPlane;
  const CornerPlane plane = is_plane ? scene.plane : CornerPlane{.normal = {0, 0, 0}, .offset = 0};
  return ToKey(static_cast<int>(scene.form), is_plane ? 0U : scene.zero_corners, plane);
}

// The cells beside the cell (offsets of -1, 0 or 1 on each axis) that touch the cell at exactly `zero_corners`: one
// across each face whose four corners are in the set, then one across each edge of the set left, then one at each
// corner left.
std::vector<std::array<int, 3>> BuildTouchingCells(unsigned zero_corners) {
  std::vector<std::array<int, 3>> cells;
  unsigned touched = 0;
  for (int nonzero_count = 1; nonzero_count <= 3; ++nonzero_count) {
    for (int code = 0; code < 27; ++code) {
      const std::array<int, 3> offset = {code % 3 - 1, (code / 3) % 3 - 1, code / 9 - 1};
      const int offset_nonzero_count = (offset[0] != 0 ? 1 : 0) + (offset[1] != 0 ? 1 : 0) + (offset[2] != 0 ? 1 : 0);
      if (offset_nonzero_count != nonzero_count) {
        continue;
      }
      unsigned cell_touched = 0;
      for (int corner = 0; corner < 8; ++corner) {
        bool is_touched = true;
        for (int axis = 0; axis < 3; ++axis) {
          const int corner_bit = ToBit(static_cast<unsigned>(corner), axis);
          const int axis_offset = offset[static_cast<std::size_t>(axis)];
          is_touched = is_touched && (axis_offset == 0 || (axis_offset == 1) == (corner_bit == 1));
        }
        cell_touched |= is_touched ? ToCornerBit(corner) : 0U;
      }
      const bool is_inside_set = (cell_touched & ~zero_corners) == 0U;
      const bool adds_corners = (cell_touched & ~touched) != 0U;
      if (is_inside_set && adds_corners) {
        cells.push_back(offset);
        touched |= cell_touched;
      }
    }
  }
  return cells;
}

// Cell widths from each corner to the nearest of the touching cells of `zero_corners`, or to the far shell.
std::array<double, 8> ComputeDistancesToTouchingCells(unsigned zero_corners) {
  const std::vector<std::array<int, 3>> cells = BuildTouchingCells(zero_corners);
  std::array<double, 8> distance{};
  for (int corner = 0; corner < 8; ++corner) {
    const Point3 point = ToCornerPoint(corner);
    double nearest = kFarDistance;
    for (const std::array<int, 3>& cell : cells) {
      double square = 0.0;
      for (std::size_t axis = 0; axis < 3; ++axis) {
        const double excess = std::max({cell[axis] - point[axis], 0.0, point[axis] - (cell[axis] + 1.0)});
        square += excess * excess;
      }
      nearest = std::min(nearest, std::sqrt(square));
    }
    distance[static_cast<std::size_t>(corner)] = nearest;
  }
  return distance;
}

std::array<double, 8> ComputePlaneDistances(const CornerPlane& plane) {
  std::array<double, 8> distance{};
  for (int corner = 0; corner < 8; ++corner) {
    distance[static_cast<std::size_t>(corner)] =
        kCellWidth * ComputePlaneValue(plane, ToCornerPoint(corner)) / ComputeNormalLength(plane);
  }
  return distance;
}

std::array<double, 8> ComputeSolidDistances(const SolidScene& scene) {
  if (scene.form == SolidForm::kSideOfPlane) {
    return ComputePlaneDistances(scene.plane);
  }
  if (scene.zero_corners == kAllCorners) {
    return {};
  }
  std::array<double, 8> distance = ComputeDistancesToTouchingCells(scene.zero_corners);
  for (double& corner_distance : distance) {
    corner_distance *= kCellWidth;
  }
  return distance;
}

std::array<double, 8> ComputeSurfaceDistances(const LiquidScene& scene) {
  if (scene.form == LiquidForm::kSideOfPlane) {
    return ComputePlaneDistances(scene.plane);
  }
  if (scene.form == LiquidForm::kEveryCornerOnSurface) {
    return {};
  }
  const double sign = scene.form == LiquidForm::kLiquidCell ? -1.0 : 1.0;
  std::array<double, 8> distance = ComputeDistancesToTouchingCells(scene.zero_corners);
  for (double& corner_distance : distance) {
    corner_distance = corner_distance == 0.0 ? 0.0 : sign * kCellWidth * corner_distance;
  }
  return distance;
}

// ---- The true geometry ----

// A part of the cell: nothing, or the points on the positive side of every plane of `sides` (no plane: the whole cell).
struct CellRegion {
  bool is_empty;
  std::vector<CornerPlane> sides;
};

CellRegion ToOpenRegion(const SolidScene& scene) {
  if (scene.form == SolidForm::kSideOfPlane) {
    return {.is_empty = false, .sides = {scene.plane}};
  }
  return {.is_empty = scene.zero_corners == kAllCorners, .sides = {}};
}

// The liquid of the cell. A cell with every surface distance 0 holds neither liquid nor air (the clip's reading).
CellRegion ToLiquidRegion(const LiquidScene& scene) {
  if (scene.form == LiquidForm::kSideOfPlane) {
    return {.is_empty = false, .sides = {ComputeOtherSide(scene.plane)}};
  }
  return {.is_empty = scene.form != LiquidForm::kLiquidCell, .sides = {}};
}

CellRegion ToAirRegion(const LiquidScene& scene) {
  if (scene.form == LiquidForm::kSideOfPlane) {
    return {.is_empty = false, .sides = {scene.plane}};
  }
  return {.is_empty = scene.form != LiquidForm::kAirCell, .sides = {}};
}

CellRegion ComputeIntersection(const CellRegion& first, const CellRegion& second) {
  CellRegion both = {.is_empty = first.is_empty || second.is_empty, .sides = first.sides};
  for (const CornerPlane& plane : second.sides) {
    both.sides.push_back(plane);
  }
  return both;
}

// Keeps the part of a convex polygon where first * u + second * v + constant >= 0.
std::vector<Point2> ComputeKeptPart(const std::vector<Point2>& polygon, double first, double second, double constant) {
  std::vector<Point2> kept;
  for (std::size_t index = 0; index < polygon.size(); ++index) {
    const Point2& current = polygon[index];
    const Point2& next = polygon[(index + 1) % polygon.size()];
    const double current_value = first * current[0] + second * current[1] + constant;
    const double next_value = first * next[0] + second * next[1] + constant;
    if (current_value >= 0.0) {
      kept.push_back(current);
    }
    if ((current_value >= 0.0) != (next_value >= 0.0)) {
      const double fraction = current_value / (current_value - next_value);
      kept.push_back({current[0] + fraction * (next[0] - current[0]), current[1] + fraction * (next[1] - current[1])});
    }
  }
  return kept;
}

double ComputeArea(const std::vector<Point2>& polygon) {
  double twice_area = 0.0;
  for (std::size_t index = 0; index < polygon.size(); ++index) {
    const Point2& current = polygon[index];
    const Point2& next = polygon[(index + 1) % polygon.size()];
    twice_area += current[0] * next[1] - next[0] * current[1];
  }
  return 0.5 * std::abs(twice_area);
}

// A box of the cell, cell widths: low and high along x, y and z.
struct CellBox {
  std::array<double, 3> low;
  std::array<double, 3> high;
};

// The area of the cross-section of `region` at `height` (z, cell widths) inside `box`, square cell widths.
double ComputeCrossSectionArea(const CellRegion& region, const CellBox& box, double height) {
  std::vector<Point2> section = {
      {box.low[0], box.low[1]},
      {box.high[0], box.low[1]},
      {box.high[0], box.high[1]},
      {box.low[0], box.high[1]},
  };
  for (const CornerPlane& plane : region.sides) {
    section = ComputeKeptPart(section, plane.normal[0], plane.normal[1], plane.normal[2] * height + plane.offset);
  }
  return section.size() < 3 ? 0.0 : ComputeArea(section);
}

// The volume of `region` inside `box`, cubic cell widths: Simpson's rule on each quarter of the cell along z.
double ComputeRegionVolume(const CellRegion& region, const CellBox& box) {
  if (region.is_empty) {
    return 0.0;
  }
  if (region.sides.empty()) {
    return (box.high[0] - box.low[0]) * (box.high[1] - box.low[1]) * (box.high[2] - box.low[2]);
  }
  const int interval_count =
      static_cast<int>(std::lround((box.high[2] - box.low[2]) * static_cast<double>(kIntervalsPerCellWidth)));
  double volume = 0.0;
  for (int interval = 0; interval < interval_count; ++interval) {
    const double low_z = box.low[2] + static_cast<double>(interval) / kIntervalsPerCellWidth;
    const double high_z = box.low[2] + static_cast<double>(interval + 1) / kIntervalsPerCellWidth;
    const double middle_area = ComputeCrossSectionArea(region, box, 0.5 * (low_z + high_z));
    volume += (high_z - low_z) / 6.0
        * (ComputeCrossSectionArea(region, box, low_z) + 4.0 * middle_area
           + ComputeCrossSectionArea(region, box, high_z));
  }
  return volume;
}

// The box of cell eighth `eighth` (0 to 7), or the whole cell for kWholeCell.
constexpr int kWholeCell = 8;

CellBox ToBox(int eighth) {
  if (eighth == kWholeCell) {
    return {.low = {0.0, 0.0, 0.0}, .high = {1.0, 1.0, 1.0}};
  }
  CellBox box{};
  for (int axis = 0; axis < 3; ++axis) {
    const double low = 0.5 * ToBit(static_cast<unsigned>(eighth), axis);
    box.low[static_cast<std::size_t>(axis)] = low;
    box.high[static_cast<std::size_t>(axis)] = low + 0.5;
  }
  return box;
}

// The volumes of regions already integrated, by box and planes, so a region shared by many scenes is integrated once.
using VolumeKey = std::vector<int>;
using KnownVolumes = std::map<VolumeKey, double>;

// The volume of `region` inside the box of `eighth` (or kWholeCell), cubic cell widths.
double FindRegionVolume(const CellRegion& region, int eighth, KnownVolumes& known_volumes) {
  if (region.is_empty || region.sides.empty()) {
    return ComputeRegionVolume(region, ToBox(eighth));
  }
  VolumeKey key = {eighth};
  for (const CornerPlane& plane : region.sides) {
    key.push_back(plane.normal[0]);
    key.push_back(plane.normal[1]);
    key.push_back(plane.normal[2]);
    key.push_back(plane.offset);
  }
  const auto known = known_volumes.find(key);
  if (known != known_volumes.end()) {
    return known->second;
  }
  const double volume = ComputeRegionVolume(region, ToBox(eighth));
  known_volumes.emplace(key, volume);
  return volume;
}

// A flat polygon of the cell, cell widths, in order round it.
using CellPolygon3 = std::vector<Point3>;

// Keeps the part of a flat convex polygon where `plane` is at least 0.
CellPolygon3 ComputeKeptPart3(const CellPolygon3& polygon, const CornerPlane& plane) {
  CellPolygon3 kept;
  for (std::size_t index = 0; index < polygon.size(); ++index) {
    const Point3& current = polygon[index];
    const Point3& next = polygon[(index + 1) % polygon.size()];
    const double current_value = ComputePlaneValue(plane, current);
    const double next_value = ComputePlaneValue(plane, next);
    if (current_value >= 0.0) {
      kept.push_back(current);
    }
    if ((current_value >= 0.0) != (next_value >= 0.0)) {
      const double fraction = current_value / (current_value - next_value);
      Point3 cut{};
      for (std::size_t axis = 0; axis < 3; ++axis) {
        cut[axis] = current[axis] + fraction * (next[axis] - current[axis]);
      }
      kept.push_back(cut);
    }
  }
  return kept;
}

// The polygon where `plane` is 0 inside the cell, in order round it: the cell corners on it and the points where it
// crosses cell edges, sorted by angle round their mean.
CellPolygon3 ComputePlaneInCell(const CornerPlane& plane) {
  CellPolygon3 points;
  for (int corner = 0; corner < 8; ++corner) {
    if (ComputePlaneValue(plane, ToCornerPoint(corner)) == 0.0) {
      points.push_back(ToCornerPoint(corner));
    }
    for (int axis = 0; axis < 3; ++axis) {
      if (ToBit(static_cast<unsigned>(corner), axis) != 0) {
        continue;
      }
      const Point3 low = ToCornerPoint(corner);
      const Point3 high = ToCornerPoint(static_cast<int>(static_cast<unsigned>(corner) | ToCornerBit(axis)));
      const double low_value = ComputePlaneValue(plane, low);
      const double high_value = ComputePlaneValue(plane, high);
      if (low_value * high_value < 0.0) {
        Point3 crossing = low;
        crossing[static_cast<std::size_t>(axis)] = low_value / (low_value - high_value);
        points.push_back(crossing);
      }
    }
  }
  Point3 mean = {0.0, 0.0, 0.0};
  for (const Point3& point : points) {
    for (std::size_t axis = 0; axis < 3; ++axis) {
      mean[axis] += point[axis] / static_cast<double>(points.size());
    }
  }
  // Two directions in the plane: across the normal from a cell axis the normal is not along, then across both.
  const Vec3 plane_normal = {.x = 1.0 * plane.normal[0], .y = 1.0 * plane.normal[1], .z = 1.0 * plane.normal[2]};
  const Vec3 axis_off_normal =
      plane.normal[0] == 0 ? Vec3{.x = 1.0, .y = 0.0, .z = 0.0} : Vec3{.x = 0.0, .y = 1.0, .z = 0.0};
  const Vec3 u_direction = math::Cross(plane_normal, axis_off_normal);
  const Vec3 v_direction = math::Cross(plane_normal, u_direction);
  std::ranges::sort(points, [&](const Point3& left, const Point3& right) {
    const Vec3 left_from_mean = {.x = left[0] - mean[0], .y = left[1] - mean[1], .z = left[2] - mean[2]};
    const Vec3 right_from_mean = {.x = right[0] - mean[0], .y = right[1] - mean[1], .z = right[2] - mean[2]};
    return std::atan2(math::Dot(left_from_mean, v_direction), math::Dot(left_from_mean, u_direction))
        < std::atan2(math::Dot(right_from_mean, v_direction), math::Dot(right_from_mean, u_direction));
  });
  return points;
}

CellPolygon3 ComputeCellFaceSquare(int axis, int side) {
  const int first_in_plane = (axis + 1) % 3;
  const int second_in_plane = (axis + 2) % 3;
  const std::array<std::array<double, 2>, 4> in_plane = {{{0.0, 0.0}, {1.0, 0.0}, {1.0, 1.0}, {0.0, 1.0}}};
  CellPolygon3 square;
  for (const std::array<double, 2>& point : in_plane) {
    Point3 corner{};
    corner[static_cast<std::size_t>(axis)] = side;
    corner[static_cast<std::size_t>(first_in_plane)] = point[0];
    corner[static_cast<std::size_t>(second_in_plane)] = point[1];
    square.push_back(corner);
  }
  return square;
}

// The running area and area times centre of flat polygons, square cell widths and cubic cell widths.
struct AreaSums {
  double area = 0.0;
  std::array<double, 3> area_times_centre = {0.0, 0.0, 0.0};
};

void ApplyPolygon(const CellPolygon3& polygon, AreaSums& sums) {
  for (std::size_t point_number = 1; point_number + 1 < polygon.size(); ++point_number) {
    const Point3& first = polygon[0];
    const Point3& second = polygon[point_number];
    const Point3& third = polygon[point_number + 1];
    const Vec3 first_edge = {.x = second[0] - first[0], .y = second[1] - first[1], .z = second[2] - first[2]};
    const Vec3 second_edge = {.x = third[0] - first[0], .y = third[1] - first[1], .z = third[2] - first[2]};
    const double fan_area = 0.5 * math::Length(math::Cross(first_edge, second_edge));
    sums.area += fan_area;
    for (std::size_t axis = 0; axis < 3; ++axis) {
      sums.area_times_centre[axis] += fan_area * (first[axis] + second[axis] + third[axis]) / 3.0;
    }
  }
}

// The solid surface of the cell on its open side, wet part: each solid cell face (four touched corners) or the solid
// plane, kept where the liquid is. A liquid plane on the solid plane wets it whole when the liquid is on the open side.
AreaSums ComputeTrueCoveredSolid(const SolidScene& solid, const LiquidScene& liquid) {
  std::vector<CellPolygon3> surfaces;
  if (solid.form == SolidForm::kSideOfPlane) {
    surfaces.push_back(ComputePlaneInCell(solid.plane));
  } else if (solid.zero_corners != kAllCorners) {
    for (int face_number = 0; face_number < 6; ++face_number) {
      const int axis = face_number % 3;
      const int side = face_number / 3;
      unsigned face_corners = 0;
      for (int corner = 0; corner < 8; ++corner) {
        face_corners |= ToBit(static_cast<unsigned>(corner), axis) == side ? ToCornerBit(corner) : 0U;
      }
      if ((face_corners & ~solid.zero_corners) == 0U) {
        surfaces.push_back(ComputeCellFaceSquare(axis, side));
      }
    }
  }
  AreaSums sums;
  for (const CellPolygon3& surface : surfaces) {
    if (liquid.form == LiquidForm::kLiquidCell) {
      ApplyPolygon(surface, sums);
    } else if (liquid.form == LiquidForm::kSideOfPlane) {
      const CornerPlane liquid_side = ComputeOtherSide(liquid.plane);
      const bool is_on_solid_plane = solid.form == SolidForm::kSideOfPlane
          && (ComputeIsSamePlaneSide(liquid.plane, solid.plane) || ComputeIsSamePlaneSide(liquid_side, solid.plane));
      if (!is_on_solid_plane) {
        ApplyPolygon(ComputeKeptPart3(surface, liquid_side), sums);
      } else if (ComputeIsSamePlaneSide(liquid_side, solid.plane)) {
        ApplyPolygon(surface, sums);
      }
    }
  }
  return sums;
}

// ---- Face pieces ----

// A face of the cell: normal to `axis` (0 to 2), on its low (`side` 0) or high (`side` 1) side.
struct CellFace {
  int axis;
  int side;
};

// The cell corner of corner `piece_corner` (bit 0 along the lower in-plane axis) of `face`: the grid::FindCornerPlaces
// order.
int ToCellCorner(const CellFace& face, int piece_corner) {
  const std::array<int, 3> corner_step = {1, 2, 4};  // The change of corner number for one step along x, y and z.
  const std::size_t lower_axis = face.axis == 0 ? 1 : 0;
  const std::size_t higher_axis = face.axis == 2 ? 1 : 2;
  const auto piece = static_cast<unsigned>(piece_corner);
  return face.side * corner_step[static_cast<std::size_t>(face.axis)] + ToBit(piece, 0) * corner_step[lower_axis]
      + ToBit(piece, 1) * corner_step[higher_axis];
}

struct TrueFace {
  double open_area;  // square cell widths
  double air_open_area;  // square cell widths
  std::array<double, 4> blocked_corner_area;  // square cell widths
  Point2 open_liquid_centre;  // cell widths
};

// A region of the cell restricted to the face, as kept-part clips in the piece's (u, v).
std::vector<Point2> ComputeFacePart(const CellRegion& region, int axis, int side, const std::vector<Point2>& polygon) {
  if (region.is_empty) {
    return {};
  }
  const std::size_t lower_axis = axis == 0 ? 1 : 0;
  const std::size_t higher_axis = axis == 2 ? 1 : 2;
  std::vector<Point2> part = polygon;
  for (const CornerPlane& plane : region.sides) {
    const double constant = plane.normal[static_cast<std::size_t>(axis)] * side + plane.offset;
    part = ComputeKeptPart(part, plane.normal[lower_axis], plane.normal[higher_axis], constant);
  }
  return part;
}

Point2 ComputeCentroid(const std::vector<Point2>& polygon) {
  double twice_area = 0.0;
  Point2 sum = {0.0, 0.0};
  for (std::size_t index = 0; index < polygon.size(); ++index) {
    const Point2& current = polygon[index];
    const Point2& next = polygon[(index + 1) % polygon.size()];
    const double cross = current[0] * next[1] - next[0] * current[1];
    twice_area += cross;
    sum[0] += (current[0] + next[0]) * cross;
    sum[1] += (current[1] + next[1]) * cross;
  }
  return {sum[0] / (3.0 * twice_area), sum[1] / (3.0 * twice_area)};
}

TrueFace ComputeTrueFace(
    const SolidScene& solid,
    const LiquidScene& liquid,
    int axis,
    int side,
    const std::array<double, 4>& piece_surface_distance
) {
  bool is_solid_face = solid.form == SolidForm::kTouchingCells;
  for (int piece_corner = 0; piece_corner < 4; ++piece_corner) {
    is_solid_face =
        is_solid_face && ToBit(solid.zero_corners, ToCellCorner({.axis = axis, .side = side}, piece_corner)) != 0;
  }
  CellRegion open = ToOpenRegion(solid);
  open.is_empty = open.is_empty || is_solid_face;
  const std::vector<Point2> square = {{0.0, 0.0}, {1.0, 0.0}, {1.0, 1.0}, {0.0, 1.0}};
  const std::vector<Point2> open_part = ComputeFacePart(open, axis, side, square);
  TrueFace face = {
      .open_area = open_part.size() < 3 ? 0.0 : ComputeArea(open_part),
      .air_open_area = 0.0,
      .blocked_corner_area = {0.0, 0.0, 0.0, 0.0},
      .open_liquid_centre = {0.5, 0.5},
  };
  const bool is_piece_on_surface = std::ranges::all_of(piece_surface_distance, [](double value) {
    return value == 0.0;
  });
  if (!is_piece_on_surface && open_part.size() >= 3) {
    const std::vector<Point2> air_part = ComputeFacePart(ToAirRegion(liquid), axis, side, open_part);
    face.air_open_area = air_part.size() < 3 ? 0.0 : ComputeArea(air_part);
    const std::vector<Point2> liquid_part = ComputeFacePart(ToLiquidRegion(liquid), axis, side, open_part);
    if (liquid_part.size() >= 3 && ComputeArea(liquid_part) > 0.0) {
      face.open_liquid_centre = ComputeCentroid(liquid_part);
    }
  }
  // The blocked part of each triangle {0,1,3} and {0,2,3}, and the integral of each corner's weight over it: its area
  // times the weight at its centroid.
  const std::array<std::array<int, 3>, 2> triangles = {{{0, 1, 3}, {0, 2, 3}}};
  for (const std::array<int, 3>& triangle : triangles) {
    std::vector<Point2> triangle_points;
    for (const int piece_corner : triangle) {
      const auto piece = static_cast<unsigned>(piece_corner);
      triangle_points.push_back({static_cast<double>(ToBit(piece, 0)), static_cast<double>(ToBit(piece, 1))});
    }
    std::vector<Point2> blocked_part;
    if (open.is_empty) {
      blocked_part = triangle_points;
    } else if (!open.sides.empty()) {
      const CornerPlane solid_side = ComputeOtherSide(open.sides[0]);
      const double constant = solid_side.normal[static_cast<std::size_t>(axis)] * side + solid_side.offset;
      const std::size_t lower_axis = axis == 0 ? 1 : 0;
      const std::size_t higher_axis = axis == 2 ? 1 : 2;
      blocked_part =
          ComputeKeptPart(triangle_points, solid_side.normal[lower_axis], solid_side.normal[higher_axis], constant);
    }
    if (blocked_part.size() < 3 || ComputeArea(blocked_part) == 0.0) {
      continue;
    }
    const double blocked_area = ComputeArea(blocked_part);
    const Point2 centroid = ComputeCentroid(blocked_part);
    // Corner weights at the centroid: barycentric coordinates in the triangle.
    const Point2& first = triangle_points[0];
    const Point2& second = triangle_points[1];
    const Point2& third = triangle_points[2];
    const double determinant =
        (second[1] - third[1]) * (first[0] - third[0]) + (third[0] - second[0]) * (first[1] - third[1]);
    const double first_weight =
        ((second[1] - third[1]) * (centroid[0] - third[0]) + (third[0] - second[0]) * (centroid[1] - third[1]))
        / determinant;
    const double second_weight =
        ((third[1] - first[1]) * (centroid[0] - third[0]) + (first[0] - third[0]) * (centroid[1] - third[1]))
        / determinant;
    const std::array<double, 3> weight = {first_weight, second_weight, 1.0 - first_weight - second_weight};
    for (std::size_t vertex = 0; vertex < 3; ++vertex) {
      face.blocked_corner_area[static_cast<std::size_t>(triangle[vertex])] += blocked_area * weight[vertex];
    }
  }
  return face;
}

// ---- The comparison ----

// Volumes and areas to 1e-15 of the cell's volume or face area, centres to 1e-15 m.
constexpr double kVolumeTolerance = 1e-15 * kCellWidth * kCellWidth * kCellWidth;  // m3
constexpr double kAreaTolerance = 1e-15 * kCellWidth * kCellWidth;  // m2
constexpr double kCentreTolerance = 1e-15;  // m

struct Mismatches {
  int count = 0;
  std::string first;  // The first few, for the failure message.
};

std::string ToSceneText(const SolidScene& solid, const LiquidScene& liquid);

// One quantity of one scene: of the cell (face_number -1) or of one face piece, with an index (-1 when it has none).
struct Quantity {
  const char* name;
  int face_number;
  int index;
};

// Counts a mismatch when the clip and the true value differ by more than `tolerance`; the label is built only then.
void CheckNear(
    Mismatches& mismatches,
    const SolidScene& solid,
    const LiquidScene& liquid,
    const Quantity& quantity,
    double clipped,
    double expected,
    double tolerance
) {
  if (std::abs(clipped - expected) <= tolerance) {
    return;
  }
  if (mismatches.count < 8) {
    mismatches.first += ToSceneText(solid, liquid) + ": " + quantity.name + " face "
        + std::to_string(quantity.face_number) + " index " + std::to_string(quantity.index) + ": clip "
        + std::to_string(clipped) + ", true " + std::to_string(expected) + "\n";
  }
  ++mismatches.count;
}

std::string ToSceneText(const SolidScene& solid, const LiquidScene& liquid) {
  const auto describe_plane = [](const CornerPlane& plane) {
    return "plane (" + std::to_string(plane.normal[0]) + "," + std::to_string(plane.normal[1]) + ","
        + std::to_string(plane.normal[2]) + ") " + std::to_string(plane.offset);
  };
  const std::string solid_text = solid.form == SolidForm::kSideOfPlane
      ? "solid " + describe_plane(solid.plane)
      : "solid touching corners " + std::to_string(solid.zero_corners);
  std::string liquid_text = "every corner on the surface";
  if (liquid.form == LiquidForm::kSideOfPlane) {
    liquid_text = "liquid " + describe_plane(liquid.plane);
  } else if (liquid.form != LiquidForm::kEveryCornerOnSurface) {
    liquid_text = std::string(liquid.form == LiquidForm::kLiquidCell ? "liquid" : "air") + " cell touching corners "
        + std::to_string(liquid.zero_corners);
  }
  return solid_text + ", " + liquid_text;
}

// Compares every clip of the cell and its six face pieces with the true geometry of one scene.
// What the checks of one test share: the volumes already integrated, the face pieces already checked (a face piece's
// clip and true values depend only on its corner distances here), and the mismatches.
// Which clips a test compares: the cell's volumes, its solid surface and its face pieces, or the liquid volumes of its
// eighths.
enum class CheckedClips : std::uint8_t {
  kCellAndFacePieces,
  kCellEighths,
};

struct CheckState {
  CheckedClips checked_clips = CheckedClips::kCellAndFacePieces;
  KnownVolumes known_volumes;
  std::set<std::array<double, 8>> checked_pieces;
  Mismatches mismatches;
};

// Compares the liquid volume of each eighth of the cell with the true geometry of one scene.
void CheckEighths(
    const SolidScene& solid,
    const LiquidScene& liquid,
    const std::array<double, 8>& distance_to_solid,
    const std::array<double, 8>& distance_to_surface,
    CheckState& state
) {
  const double cell_volume = kCellWidth * kCellWidth * kCellWidth;
  const CellRegion filled = ComputeIntersection(ToOpenRegion(solid), ToLiquidRegion(liquid));
  std::array<double, 8> eighth_volume{};
  ComputeCellEighthVolumes(distance_to_surface.data(), distance_to_solid.data(), kCellWidth, eighth_volume.data());
  for (int eighth = 0; eighth < 8; ++eighth) {
    CheckNear(
        state.mismatches,
        solid,
        liquid,
        {.name = "eighth volume", .face_number = -1, .index = eighth},
        eighth_volume[static_cast<std::size_t>(eighth)],
        cell_volume * FindRegionVolume(filled, eighth, state.known_volumes),
        kVolumeTolerance
    );
  }
}

void CheckScene(
    const SolidScene& solid,
    const LiquidScene& liquid,
    const std::array<double, 8>& distance_to_solid,
    const std::array<double, 8>& distance_to_surface,
    CheckState& state
) {
  if (state.checked_clips == CheckedClips::kCellEighths) {
    CheckEighths(solid, liquid, distance_to_solid, distance_to_surface, state);
    return;
  }
  KnownVolumes& known_volumes = state.known_volumes;
  Mismatches& mismatches = state.mismatches;
  const double cell_volume = kCellWidth * kCellWidth * kCellWidth;
  const double face_area = kCellWidth * kCellWidth;

  const CellRegion open = ToOpenRegion(solid);
  const CellRegion filled = ComputeIntersection(open, ToLiquidRegion(liquid));
  const CellRegion air = ComputeIntersection(open, ToAirRegion(liquid));
  const CellVolumes volumes = ComputeCellVolumes(distance_to_surface.data(), distance_to_solid.data(), kCellWidth);
  CheckNear(
      mismatches,
      solid,
      liquid,
      {.name = "open_volume", .face_number = -1, .index = -1},
      volumes.open_volume,
      cell_volume * FindRegionVolume(open, kWholeCell, known_volumes),
      kVolumeTolerance
  );
  CheckNear(
      mismatches,
      solid,
      liquid,
      {.name = "filled_volume", .face_number = -1, .index = -1},
      volumes.filled_volume,
      cell_volume * FindRegionVolume(filled, kWholeCell, known_volumes),
      kVolumeTolerance
  );
  CheckNear(
      mismatches,
      solid,
      liquid,
      {.name = "air_volume", .face_number = -1, .index = -1},
      volumes.air_volume,
      cell_volume * FindRegionVolume(air, kWholeCell, known_volumes),
      kVolumeTolerance
  );

  const CoveredPart covered =
      ComputeLiquidCoveredSolid(distance_to_surface.data(), distance_to_solid.data(), kCellWidth);
  const AreaSums true_covered = ComputeTrueCoveredSolid(solid, liquid);
  CheckNear(
      mismatches,
      solid,
      liquid,
      {.name = "liquid_covered_area", .face_number = -1, .index = -1},
      covered.area,
      face_area * true_covered.area,
      kAreaTolerance
  );
  if (true_covered.area > 0.0) {
    const std::array<double, 3> clipped_centre = {
        covered.centre_offset.x,
        covered.centre_offset.y,
        covered.centre_offset.z,
    };
    for (std::size_t axis = 0; axis < 3; ++axis) {
      const double true_centre = kCellWidth * true_covered.area_times_centre[axis] / true_covered.area;
      CheckNear(
          mismatches,
          solid,
          liquid,
          {.name = "liquid_covered_solid_centre", .face_number = -1, .index = static_cast<int>(axis)},
          clipped_centre[axis],
          true_centre,
          kCentreTolerance
      );
    }
  }

  for (int face_number = 0; face_number < 6; ++face_number) {
    const int axis = face_number % 3;
    const int side = face_number / 3;
    std::array<double, 4> piece_solid{};
    std::array<double, 4> piece_surface{};
    for (int piece_corner = 0; piece_corner < 4; ++piece_corner) {
      const auto cell_corner = static_cast<std::size_t>(ToCellCorner({.axis = axis, .side = side}, piece_corner));
      piece_solid[static_cast<std::size_t>(piece_corner)] = distance_to_solid[cell_corner];
      piece_surface[static_cast<std::size_t>(piece_corner)] = distance_to_surface[cell_corner];
    }
    const std::array<double, 8> piece_distances = {
        piece_solid[0],
        piece_solid[1],
        piece_solid[2],
        piece_solid[3],
        piece_surface[0],
        piece_surface[1],
        piece_surface[2],
        piece_surface[3],
    };
    if (!state.checked_pieces.insert(piece_distances).second) {
      continue;
    }
    const TrueFace true_face = ComputeTrueFace(solid, liquid, axis, side, piece_surface);
    const FaceAreas areas = ComputeFaceAreas(piece_surface.data(), piece_solid.data(), face_area);
    CheckNear(
        mismatches,
        solid,
        liquid,
        {.name = "open_area", .face_number = face_number, .index = -1},
        areas.open_area,
        face_area * true_face.open_area,
        kAreaTolerance
    );
    CheckNear(
        mismatches,
        solid,
        liquid,
        {.name = "air_open_area", .face_number = face_number, .index = -1},
        areas.air_open_area,
        face_area * true_face.air_open_area,
        kAreaTolerance
    );
    std::array<double, 4> corner_area{};
    ComputeBlockedCornerAreas(piece_solid.data(), face_area, corner_area.data());
    for (std::size_t piece_corner = 0; piece_corner < 4; ++piece_corner) {
      CheckNear(
          mismatches,
          solid,
          liquid,
          {.name = "blocked corner area", .face_number = face_number, .index = static_cast<int>(piece_corner)},
          corner_area[piece_corner],
          face_area * true_face.blocked_corner_area[piece_corner],
          kAreaTolerance
      );
    }
    const std::array<Axis, 3> axes = {Axis::kX, Axis::kY, Axis::kZ};
    const Axis face_axis = axes[static_cast<std::size_t>(axis)];
    const Vec3 centre = ComputeLiquidCoveredOpenCentre(piece_surface.data(), piece_solid.data(), face_area, face_axis);
    const std::array<double, 3> centre_offset = {centre.x, centre.y, centre.z};
    const std::size_t lower_axis = axis == 0 ? 1 : 0;
    const std::size_t higher_axis = axis == 2 ? 1 : 2;
    CheckNear(
        mismatches,
        solid,
        liquid,
        {.name = "liquid_covered_open_centre", .face_number = face_number, .index = 0},
        centre_offset[lower_axis],
        kCellWidth * true_face.open_liquid_centre[0],
        kCentreTolerance
    );
    CheckNear(
        mismatches,
        solid,
        liquid,
        {.name = "liquid_covered_open_centre", .face_number = face_number, .index = 1},
        centre_offset[higher_axis],
        kCellWidth * true_face.open_liquid_centre[1],
        kCentreTolerance
    );
  }
}

// Checks every pair of a solid of `solids` and a liquid of `liquids`, both lists closed under the cube's turns and
// mirrors: each pair that is the least of its images, under each of the 48 symmetries. Gives the scenes checked.
int CheckEveryImage(
    const std::vector<SolidScene>& solids,
    const std::vector<LiquidScene>& liquids,
    CheckedClips checked_clips,
    Mismatches& mismatches
) {
  const std::vector<CubeSymmetry> symmetries = BuildCubeSymmetries();
  std::vector<std::array<double, 8>> solid_distances;
  solid_distances.reserve(solids.size());
  for (const SolidScene& solid : solids) {
    solid_distances.push_back(ComputeSolidDistances(solid));
  }
  std::vector<std::array<double, 8>> surface_distances;
  surface_distances.reserve(liquids.size());
  for (const LiquidScene& liquid : liquids) {
    surface_distances.push_back(ComputeSurfaceDistances(liquid));
  }
  std::map<SceneKey, int> solid_number;
  for (std::size_t index = 0; index < solids.size(); ++index) {
    solid_number[ToSolidKey(solids[index])] = static_cast<int>(index);
  }
  std::map<SceneKey, int> liquid_number;
  for (std::size_t index = 0; index < liquids.size(); ++index) {
    liquid_number[ToLiquidKey(liquids[index])] = static_cast<int>(index);
  }
  // image_of_solid[s][i]: the number of the image of solid i under symmetry s; the same for liquids.
  std::vector<std::vector<int>> image_of_solid(symmetries.size());
  std::vector<std::vector<int>> image_of_liquid(symmetries.size());
  for (std::size_t symmetry = 0; symmetry < symmetries.size(); ++symmetry) {
    for (const SolidScene& solid : solids) {
      image_of_solid[symmetry].push_back(solid_number.at(ToSolidKey(ApplyToSolid(symmetries[symmetry], solid))));
    }
    for (const LiquidScene& liquid : liquids) {
      image_of_liquid[symmetry].push_back(liquid_number.at(ToLiquidKey(ApplyToLiquid(symmetries[symmetry], liquid))));
    }
  }
  CheckState state;
  state.checked_clips = checked_clips;
  int scene_count = 0;
  for (std::size_t solid_index = 0; solid_index < solids.size(); ++solid_index) {
    for (std::size_t liquid_index = 0; liquid_index < liquids.size(); ++liquid_index) {
      bool is_least_image = true;
      for (std::size_t symmetry = 0; symmetry < symmetries.size(); ++symmetry) {
        const auto image_solid = static_cast<std::size_t>(image_of_solid[symmetry][solid_index]);
        const auto image_liquid = static_cast<std::size_t>(image_of_liquid[symmetry][liquid_index]);
        const bool is_less = image_solid < solid_index || (image_solid == solid_index && image_liquid < liquid_index);
        is_least_image = is_least_image && !is_less;
      }
      if (!is_least_image) {
        continue;
      }
      // Each distinct image once: a symmetry that maps the scene onto an image already checked gives the same scene.
      std::vector<std::array<std::size_t, 2>> checked_images;
      for (std::size_t symmetry = 0; symmetry < symmetries.size(); ++symmetry) {
        const std::array<std::size_t, 2> image = {
            static_cast<std::size_t>(image_of_solid[symmetry][solid_index]),
            static_cast<std::size_t>(image_of_liquid[symmetry][liquid_index]),
        };
        if (std::ranges::find(checked_images, image) != checked_images.end()) {
          continue;
        }
        checked_images.push_back(image);
        CheckScene(solids[image[0]], liquids[image[1]], solid_distances[image[0]], surface_distances[image[1]], state);
        ++scene_count;
      }
    }
  }
  mismatches = state.mismatches;
  return scene_count;
}

// ---- Lists of scenes ----

constexpr CornerPlane kNoPlane = {.normal = {0, 0, 0}, .offset = 0};

std::vector<SolidScene> BuildTouchingSolids() {
  std::vector<SolidScene> solids;
  for (unsigned zero_corners = 0; zero_corners <= kAllCorners; ++zero_corners) {
    solids.push_back({.form = SolidForm::kTouchingCells, .zero_corners = zero_corners, .plane = kNoPlane});
  }
  return solids;
}

std::vector<SolidScene> BuildSolidPlanes() {
  std::vector<SolidScene> solids;
  for (const CornerPlane& plane : BuildCornerPlanes()) {
    solids.push_back({.form = SolidForm::kSideOfPlane, .zero_corners = 0, .plane = plane});
  }
  return solids;
}

// The sets of corners that a union of whole cell faces covers: solids or liquid boundaries on the cell's faces.
std::vector<unsigned> BuildFaceUnions() {
  std::vector<unsigned> sets;
  for (unsigned faces = 0; faces < 64; ++faces) {
    unsigned corners = 0;
    for (int face_number = 0; face_number < 6; ++face_number) {
      if (ToBit(faces, face_number) == 0) {
        continue;
      }
      for (int corner = 0; corner < 8; ++corner) {
        corners |= ToBit(static_cast<unsigned>(corner), face_number % 3) == face_number / 3 ? ToCornerBit(corner) : 0U;
      }
    }
    if (std::ranges::find(sets, corners) == sets.end()) {
      sets.push_back(corners);
    }
  }
  return sets;
}

std::vector<LiquidScene> BuildLiquidCells(const std::vector<unsigned>& zero_sets) {
  std::vector<LiquidScene> liquids;
  for (const LiquidForm form : {LiquidForm::kLiquidCell, LiquidForm::kAirCell}) {
    for (const unsigned zero_corners : zero_sets) {
      if (zero_corners != kAllCorners) {
        liquids.push_back({.form = form, .zero_corners = zero_corners, .plane = kNoPlane});
      }
    }
  }
  liquids.push_back({.form = LiquidForm::kEveryCornerOnSurface, .zero_corners = kAllCorners, .plane = kNoPlane});
  return liquids;
}

std::vector<LiquidScene> BuildLiquidPlanes() {
  std::vector<LiquidScene> liquids;
  for (const CornerPlane& plane : BuildCornerPlanes()) {
    liquids.push_back({.form = LiquidForm::kSideOfPlane, .zero_corners = 0, .plane = plane});
  }
  return liquids;
}

std::vector<unsigned> BuildEveryCornerSet() {
  std::vector<unsigned> sets;
  for (unsigned corners = 0; corners <= kAllCorners; ++corners) {
    sets.push_back(corners);
  }
  return sets;
}

void CheckNoMismatch(const Mismatches& mismatches, int scene_count) {
  EXPECT_GT(scene_count, 0);
  EXPECT_EQ(mismatches.count, 0) << mismatches.first;
}

// Solid cells touching the cell at each of the 256 corner sets, with the cell liquid, air or every corner on the
// surface. The cell keeps its whole volume (a solid cell when all eight are touched), and the faces whose four corners
// are touched are its solid surface, whole; no inner triangle of touched corners is.
TEST(GeometryClipOnZeroCorners, TouchingSolidCells_MatchTheTrueGeometry) {
  const std::vector<LiquidScene> liquids = {
      {.form = LiquidForm::kLiquidCell, .zero_corners = 0, .plane = kNoPlane},
      {.form = LiquidForm::kAirCell, .zero_corners = 0, .plane = kNoPlane},
      {.form = LiquidForm::kEveryCornerOnSurface, .zero_corners = kAllCorners, .plane = kNoPlane},
  };
  Mismatches mismatches;
  const int scene_count = CheckEveryImage(BuildTouchingSolids(), liquids, CheckedClips::kCellAndFacePieces, mismatches);
  CheckNoMismatch(mismatches, scene_count);
}

// Air cells touching a liquid cell, and liquid cells touching an air cell, at each corner set, in an open cell.
TEST(GeometryClipOnZeroCorners, TouchingSurfaceCells_MatchTheTrueGeometry) {
  const std::vector<SolidScene> solids = {{.form = SolidForm::kTouchingCells, .zero_corners = 0, .plane = kNoPlane}};
  Mismatches mismatches;
  const int scene_count =
      CheckEveryImage(solids, BuildLiquidCells(BuildEveryCornerSet()), CheckedClips::kCellAndFacePieces, mismatches);
  CheckNoMismatch(mismatches, scene_count);
}

// Solids on whole cell faces under liquid or air whose boundaries are on whole cell faces: each solid face is wet
// whole or dry whole.
TEST(GeometryClipOnZeroCorners, SolidFacesUnderSurfaceFaces_MatchTheTrueGeometry) {
  std::vector<SolidScene> solids;
  for (const unsigned zero_corners : BuildFaceUnions()) {
    solids.push_back({.form = SolidForm::kTouchingCells, .zero_corners = zero_corners, .plane = kNoPlane});
  }
  Mismatches mismatches;
  const int scene_count =
      CheckEveryImage(solids, BuildLiquidCells(BuildFaceUnions()), CheckedClips::kCellAndFacePieces, mismatches);
  CheckNoMismatch(mismatches, scene_count);
}

// A solid plane through cell corners, under liquid or air whose boundaries are on whole cell faces.
TEST(GeometryClipOnZeroCorners, SolidPlanesUnderSurfaceFaces_MatchTheTrueGeometry) {
  Mismatches mismatches;
  const int scene_count = CheckEveryImage(
      BuildSolidPlanes(),
      BuildLiquidCells(BuildFaceUnions()),
      CheckedClips::kCellAndFacePieces,
      mismatches
  );
  CheckNoMismatch(mismatches, scene_count);
}

// The solid planes through two opposite cell edges (a normal with an entry 0, as x = y), or the solid planes through
// the three neighbours of one corner (as x + y + z = 1).
std::vector<SolidScene> BuildSolidPlanesOfShape(int zero_normal_entry_count) {
  std::vector<SolidScene> solids;
  for (const SolidScene& solid : BuildSolidPlanes()) {
    const int count = static_cast<int>(std::ranges::count(solid.plane.normal, 0));
    if (count == zero_normal_entry_count) {
      solids.push_back(solid);
    }
  }
  return solids;
}

// A solid plane through two opposite cell edges under a liquid plane through cell corners: the same plane, with the
// liquid on either side, included.
TEST(GeometryClipOnZeroCorners, SolidPlanesThroughEdgesUnderLiquidPlanes_MatchTheTrueGeometry) {
  Mismatches mismatches;
  const int scene_count =
      CheckEveryImage(BuildSolidPlanesOfShape(1), BuildLiquidPlanes(), CheckedClips::kCellAndFacePieces, mismatches);
  CheckNoMismatch(mismatches, scene_count);
}

// A solid plane through the three neighbours of a corner under a liquid plane through cell corners, the same plane
// included.
TEST(GeometryClipOnZeroCorners, SolidPlanesThroughThreeCornersUnderLiquidPlanes_MatchTheTrueGeometry) {
  Mismatches mismatches;
  const int scene_count =
      CheckEveryImage(BuildSolidPlanesOfShape(0), BuildLiquidPlanes(), CheckedClips::kCellAndFacePieces, mismatches);
  CheckNoMismatch(mismatches, scene_count);
}

// Solid cells on whole cell faces under a liquid plane through cell corners.
TEST(GeometryClipOnZeroCorners, SolidFacesUnderLiquidPlanes_MatchTheTrueGeometry) {
  std::vector<SolidScene> solids;
  for (const unsigned zero_corners : BuildFaceUnions()) {
    solids.push_back({.form = SolidForm::kTouchingCells, .zero_corners = zero_corners, .plane = kNoPlane});
  }
  Mismatches mismatches;
  const int scene_count = CheckEveryImage(solids, BuildLiquidPlanes(), CheckedClips::kCellAndFacePieces, mismatches);
  CheckNoMismatch(mismatches, scene_count);
}

// The liquid volume of each eighth of the cell under liquid everywhere, with solid cells touching it at each corner
// set.
TEST(GeometryClipOnZeroCorners, CellEighthsBesideTouchingSolidCells_MatchTheTrueGeometry) {
  const std::vector<LiquidScene> liquid_everywhere = {
      {.form = LiquidForm::kLiquidCell, .zero_corners = 0, .plane = kNoPlane},
  };
  Mismatches mismatches;
  const int scene_count =
      CheckEveryImage(BuildTouchingSolids(), liquid_everywhere, CheckedClips::kCellEighths, mismatches);
  CheckNoMismatch(mismatches, scene_count);
}

// The liquid volume of each eighth of the cell: a solid plane through cell corners under liquid everywhere, and an
// open cell under a liquid plane through cell corners.
TEST(GeometryClipOnZeroCorners, CellEighthsBesidePlanes_MatchTheTrueGeometry) {
  const std::vector<LiquidScene> liquid_everywhere = {
      {.form = LiquidForm::kLiquidCell, .zero_corners = 0, .plane = kNoPlane},
  };
  Mismatches mismatches;
  int scene_count = CheckEveryImage(BuildSolidPlanes(), liquid_everywhere, CheckedClips::kCellEighths, mismatches);
  CheckNoMismatch(mismatches, scene_count);
  const std::vector<SolidScene> open_cell = {{.form = SolidForm::kTouchingCells, .zero_corners = 0, .plane = kNoPlane}};
  scene_count = CheckEveryImage(open_cell, BuildLiquidPlanes(), CheckedClips::kCellEighths, mismatches);
  CheckNoMismatch(mismatches, scene_count);
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::pressure
