#include "fluidity/viscosity/testing/edge_rules_reference.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <numbers>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "fluidity/base/axis.h"
#include "fluidity/base/mat3.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/contact_error.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/pressure/failure_mapping.h"
#include "fluidity/pressure/geometry_snapshot.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/liquid_surface.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/testing/pressure_scenes.h"
#include "fluidity/pressure/viscosity_geometry.h"
#include "fluidity/viscosity/deformation_rate.h"
#include "fluidity/viscosity/fitted_change.h"
#include "fluidity/viscosity/testing/nearby_face_positions_reference.h"
#include "fluidity/viscosity/testing/rate_point_sets_reference.h"
#include "fluidity/viscosity/testing/viscosity_scenes.h"
#include "fluidity/viscosity/viscosity_error.h"

namespace fluidity::viscosity {

// Everything a view reads that is not in the solids and near face lists. The grid and the geometry are those of a
// shared viscosity scene (read in place) or the ones built here.
struct EdgeRuleSceneData::Owned {
  const grid::StaggeredGrid* staggered_grid = nullptr;
  const pressure::GeometrySnapshot* geometry = nullptr;
  grid::GridTables tables{};
  std::vector<grid::CellId> cell_list;
  std::unique_ptr<grid::GeometricGrid> own_checker;  // Null for a random grid, whose checker belongs to `built`.
  const grid::GeometricGrid* checker = nullptr;
  std::vector<double> cell_viscosity;
  std::unique_ptr<RatePointGeometry> rate_point_geometry;
  std::unique_ptr<testing::ViscousScene> viscous_scene;  // Keeps a named scene's grid and geometry alive.
  std::unique_ptr<grid::TestGrid> test_grid;  // The grid of a hand scene.
  pressure::SurfaceArrays surface;
  pressure::SolidArrays solid;
  pressure::PressureBuffersHeld held;
  pressure::GeometrySnapshot snapshot;  // Of the buffers above.
};

namespace {

// A solid that stays where it is.
constexpr contact::SolidMotion kNoMotion = {};

constexpr std::array<Axis, 3> kAxes = {Axis::kX, Axis::kY, Axis::kZ};
constexpr double kInfinity = std::numeric_limits<double>::infinity();

// How far a column of a solid's axes may be from a world axis and still count as that axis.
constexpr double kAxisAlignmentTolerance = 1e-9;

// How far apart the coefficient and the velocity of two results may be, relative, before CheckEdgeRules reports them.
constexpr double kResultRelativeTolerance = 1e-14;

int ToIndex(Axis axis) {
  return static_cast<int>(axis);
}

// The axis that is neither `first` nor `second`.
Axis FindThirdAxis(Axis first, Axis second) {
  for (const Axis axis : kAxes) {
    if (axis != first && axis != second) {
      return axis;
    }
  }
  return first;
}

Vec3 ToVec3WithAlongAxis(Vec3 vector, Axis axis, double value) {
  switch (axis) {
    case Axis::kX:
      vector.x = value;
      break;
    case Axis::kY:
      vector.y = value;
      break;
    case Axis::kZ:
      vector.z = value;
      break;
  }
  return vector;
}

// A world axis with a sign: the direction a column of a solid's axes points to.
struct SignedAxis {
  Axis axis = Axis::kX;
  int sign = 1;
};

// The world axis that `column` points along (within kAxisAlignmentTolerance), or none for a tilted column.
std::optional<SignedAxis> FindWorldAxisOfColumn(Vec3 column) {
  for (const Axis axis : kAxes) {
    const double along = math::ComputeAlongAxis(column, axis);
    const Vec3 across = ToVec3WithAlongAxis(column, axis, 0.0);
    const bool is_aligned = std::abs(std::abs(along) - 1.0) <= kAxisAlignmentTolerance
        && std::abs(across.x) + std::abs(across.y) + std::abs(across.z) <= kAxisAlignmentTolerance;
    if (is_aligned) {
      return SignedAxis{.axis = axis, .sign = along > 0 ? 1 : -1};
    }
  }
  return std::nullopt;
}

// The columns of a pose's axes: the solid's own x, y and z axes in the world.
std::array<Vec3, 3> ToColumns(const Mat3& axes) {
  return {
      Vec3{.x = axes.xx, .y = axes.yx, .z = axes.zx},
      Vec3{.x = axes.xy, .y = axes.yy, .z = axes.zy},
      Vec3{.x = axes.xz, .y = axes.yz, .z = axes.zz},
  };
}

// One flat face of a solid that rule (a) may take, in world axes.
struct CandidateFace {
  Axis axis = Axis::kX;  // The face is perpendicular to this axis.
  int normal_sign = 1;  // The out-of-solid normal is normal_sign along `axis`.
  double plane = 0;  // m, world coordinate along `axis`.
  bool is_cylinder_cap = false;
  // Extent on each world axis (the entry of `axis` is unused): the face covers low <= x <= high. +-infinity: unbounded.
  std::array<double, 3> low = {-kInfinity, -kInfinity, -kInfinity};
  std::array<double, 3> high = {kInfinity, kInfinity, kInfinity};
  // A cylinder cap: Q lies within `radius` of `disk_centre` on the two axes across `axis`.
  Vec3 disk_centre{};
  double radius = 0;
};

// Lists the flat faces of `solid` that rule (a) may take (the candidates of design 06 step 3), empty for a sphere and
// for a solid whose own axes are not along the world axes up to quarter turns.
std::vector<CandidateFace> FindDomainBoxFaces(const contact::Solid& solid) {
  std::vector<CandidateFace> faces;
  const std::array<bool, 6> is_closed = {
      solid.closed.left,
      solid.closed.right,
      solid.closed.front,
      solid.closed.back,
      solid.closed.bottom,
      solid.closed.top,
  };
  for (std::size_t side = 0; side < 6; ++side) {
    if (!is_closed[side]) {
      continue;
    }
    const Axis axis = kAxes[side / 2];
    const bool is_high_side = side % 2 == 1;
    const double centre = math::ComputeAlongAxis(solid.pose_at_step_start.origin, axis);
    const double half = math::ComputeAlongAxis(solid.half_size, axis);
    faces.push_back({
        .axis = axis,
        .normal_sign = is_high_side ? -1 : 1,
        .plane = is_high_side ? centre + half : centre - half,
    });
  }
  return faces;
}

std::vector<CandidateFace> FindFlatSolidFaces(const contact::Solid& solid) {
  std::vector<CandidateFace> faces;
  const contact::SolidPose pose = solid.pose_at_step_start;
  const std::optional<SignedAxis> normal = FindWorldAxisOfColumn(ToColumns(pose.axes)[2]);
  if (normal.has_value()) {
    faces.push_back({
        .axis = normal->axis,
        .normal_sign = normal->sign,
        .plane = math::ComputeAlongAxis(pose.origin, normal->axis),
    });
  }
  return faces;
}

std::vector<CandidateFace> FindPlateFaces(const contact::Solid& solid) {
  std::vector<CandidateFace> faces;
  const contact::SolidPose pose = solid.pose_at_step_start;
  const std::optional<SignedAxis> normal = FindWorldAxisOfColumn(ToColumns(pose.axes)[2]);
  if (normal.has_value()) {
    const double middle = math::ComputeAlongAxis(pose.origin, normal->axis);
    faces.push_back({
        .axis = normal->axis,
        .normal_sign = normal->sign,
        .plane = middle + (normal->sign * solid.half_size.z),
    });
    faces.push_back({
        .axis = normal->axis,
        .normal_sign = -normal->sign,
        .plane = middle - (normal->sign * solid.half_size.z),
    });
  }
  return faces;
}

// The world axis and direction of each of a box's own three axes, or nothing when one is not along a world axis.
std::optional<std::array<SignedAxis, 3>> FindWorldAxesOfBox(const contact::SolidPose& pose) {
  const std::array<Vec3, 3> columns = ToColumns(pose.axes);
  std::array<SignedAxis, 3> world_of_own{};
  for (std::size_t own = 0; own < 3; ++own) {
    const std::optional<SignedAxis> found = FindWorldAxisOfColumn(columns[own]);
    if (!found.has_value()) {
      return std::nullopt;
    }
    world_of_own[own] = *found;
  }
  return world_of_own;
}

std::vector<CandidateFace> FindBoxFaces(const contact::Solid& solid) {
  std::vector<CandidateFace> faces;
  const contact::SolidPose pose = solid.pose_at_step_start;
  const std::optional<std::array<SignedAxis, 3>> world_of_own = FindWorldAxesOfBox(pose);
  if (!world_of_own.has_value()) {
    return faces;
  }
  const std::array<double, 3> own_half = {solid.half_size.x, solid.half_size.y, solid.half_size.z};
  std::array<double, 3> low{};
  std::array<double, 3> high{};
  for (std::size_t own = 0; own < 3; ++own) {
    const SignedAxis world = (*world_of_own)[own];
    const auto world_index = static_cast<std::size_t>(ToIndex(world.axis));
    const double centre = math::ComputeAlongAxis(pose.origin, world.axis);
    low[world_index] = centre - own_half[own];
    high[world_index] = centre + own_half[own];
  }
  for (std::size_t own = 0; own < 3; ++own) {
    const SignedAxis world = (*world_of_own)[own];
    const double centre = math::ComputeAlongAxis(pose.origin, world.axis);
    for (const int side : {1, -1}) {
      faces.push_back({
          .axis = world.axis,
          .normal_sign = side * world.sign,
          .plane = centre + (side * world.sign * own_half[own]),
          .low = low,
          .high = high,
      });
    }
  }
  return faces;
}

std::vector<CandidateFace> FindCylinderCapFaces(const contact::Solid& solid) {
  std::vector<CandidateFace> faces;
  const contact::SolidPose pose = solid.pose_at_step_start;
  const std::optional<SignedAxis> along = FindWorldAxisOfColumn(ToColumns(pose.axes)[2]);
  if (!along.has_value()) {
    return faces;
  }
  const double middle = math::ComputeAlongAxis(pose.origin, along->axis);
  for (const int side : {1, -1}) {
    faces.push_back({
        .axis = along->axis,
        .normal_sign = side * along->sign,
        .plane = middle + (side * along->sign * solid.half_size.z),
        .is_cylinder_cap = true,
        .disk_centre = pose.origin,
        .radius = solid.half_size.x,
    });
  }
  return faces;
}

std::vector<CandidateFace> FindCandidateFaces(const contact::Solid& solid) {
  switch (solid.shape) {
    case contact::SolidShape::kDomainBox:
      return FindDomainBoxFaces(solid);
    case contact::SolidShape::kFlatSolid:
      return FindFlatSolidFaces(solid);
    case contact::SolidShape::kPlate:
      return FindPlateFaces(solid);
    case contact::SolidShape::kBox:
      return FindBoxFaces(solid);
    case contact::SolidShape::kCylinder:
      return FindCylinderCapFaces(solid);
    case contact::SolidShape::kSphere:
      break;
  }
  return {};
}

// Whether Q lies on the extent of `face` on the two axes across its own, each widened by `widening` (m).
bool ComputeIsInsideExtent(const CandidateFace& face, Vec3 point_q, double widening) {
  if (face.is_cylinder_cap) {
    double squared_distance = 0;
    for (const Axis axis : kAxes) {
      if (axis != face.axis) {
        const double offset = math::ComputeAlongAxis(point_q, axis) - math::ComputeAlongAxis(face.disk_centre, axis);
        squared_distance += offset * offset;
      }
    }
    return std::sqrt(squared_distance) <= face.radius + widening;
  }
  return std::ranges::all_of(kAxes, [&](Axis axis) {
    if (axis == face.axis) {
      return true;
    }
    const double coordinate = math::ComputeAlongAxis(point_q, axis);
    const auto index = static_cast<std::size_t>(ToIndex(axis));
    return coordinate >= face.low[index] - widening && coordinate <= face.high[index] + widening;
  });
}

std::unexpected<ViscosityFailure> BuildBadInput() {
  return std::unexpected(ViscosityFailure{.error = ViscosityError::kBadInput});
}

// Where to look for the three other cells around an edge: the lowest cell's centre, the pair's axes, the signed width
// to step along each, and the size level every cell must have.
struct EdgeCellProbe {
  Vec3 centre;
  Axis derivative;
  Axis along_axis;
  double step_derivative;  // m, signed: toward the other cell along `derivative`.
  double step_along;  // m, signed: toward the other cell along `along_axis`.
  grid::SizeLevel size_level;
};

// Whether the three cells that share the edge with the lowest cell are all of its size.
bool ComputeAreCellsAroundEdgeOneSize(const EdgeRuleScene& scene, const EdgeCellProbe& probe) {
  for (const bool is_derivative_shifted : {false, true}) {
    for (const bool is_along_shifted : {false, true}) {
      if (!is_derivative_shifted && !is_along_shifted) {
        continue;
      }
      Vec3 position = probe.centre;
      position = ToVec3WithAlongAxis(
          position,
          probe.derivative,
          math::ComputeAlongAxis(position, probe.derivative) + (is_derivative_shifted ? probe.step_derivative : 0.0)
      );
      position = ToVec3WithAlongAxis(
          position,
          probe.along_axis,
          math::ComputeAlongAxis(position, probe.along_axis) + (is_along_shifted ? probe.step_along : 0.0)
      );
      const std::optional<grid::CellId> found = scene.rate_point_geometry.checker->ContainingCell(position);
      if (found.has_value() && grid::ToSizeLevel(*found) != probe.size_level) {
        return false;
      }
    }
  }
  return true;
}

// The four cells of one size around an edge, numbered cell_number = side_first + 2 side_second where side 0 is the
// cell on the low side of the edge along that axis of the plane of the edge (cell number 0 lies on the low side along
// both axes). Their coordinates are those of cell 0 plus the sides.
struct EdgeCells {
  Axis edge_axis = Axis::kX;
  Axis first_axis = Axis::kX;  // The lower axis of the plane of the edge (x before y before z).
  Axis second_axis = Axis::kY;
  grid::SizeLevel size_level{};
  std::array<std::int32_t, 3> low_cell{};  // Coordinates of cell 0: the edge-axis coordinate is the named cell's.
  std::array<bool, 4> is_present{};  // Whether the cell is an active cell of the grid at this size level.
};

grid::CellId ToCellIdOfCoordinates(grid::SizeLevel size_level, const std::array<std::int32_t, 3>& coordinates) {
  return grid::ToCellId(size_level, {.x = coordinates[0], .y = coordinates[1], .z = coordinates[2]});
}

bool ComputeIsActiveCell(const grid::GridTables& tables, grid::CellId cell) {
  const grid::CellPlaceIndex place = grid::FindCellPlace(tables, cell);
  return place.value != grid::kNoIndex && grid::ComputeIsActiveCellPlace(tables, place);
}

// The coordinates of cell `cell_number` of `cells`.
std::array<std::int32_t, 3> ToCoordinatesOfEdgeCell(const EdgeCells& cells, std::uint32_t cell_number) {
  std::array<std::int32_t, 3> coordinates = cells.low_cell;
  coordinates[static_cast<std::size_t>(ToIndex(cells.first_axis))] += static_cast<std::int32_t>(cell_number % 2U);
  coordinates[static_cast<std::size_t>(ToIndex(cells.second_axis))] += static_cast<std::int32_t>(cell_number / 2U);
  return coordinates;
}

// Finds the four cells around `edge`. Requires a corner number of 0 to 3 and a named cell of the grid.
EdgeCells FindEdgeCells(const grid::GridTables& tables, const RateEdge& edge) {
  EdgeCells cells;
  cells.edge_axis = edge.edge_axis;
  cells.first_axis = edge.edge_axis == Axis::kX ? Axis::kY : Axis::kX;
  cells.second_axis = edge.edge_axis == Axis::kZ ? Axis::kY : Axis::kZ;
  cells.size_level = grid::ToSizeLevel(edge.lowest_cell);
  const grid::CellCoord named = grid::ToCellCoord(edge.lowest_cell);
  cells.low_cell = {named.x, named.y, named.z};
  const bool is_first_high = edge.corner_number % 2 == 1;
  const bool is_second_high = edge.corner_number / 2 == 1;
  // The named cell lies on the low side of the edge along an axis when the edge is on its high side.
  cells.low_cell[static_cast<std::size_t>(ToIndex(cells.first_axis))] -= is_first_high ? 0 : 1;
  cells.low_cell[static_cast<std::size_t>(ToIndex(cells.second_axis))] -= is_second_high ? 0 : 1;
  for (std::uint32_t cell_number = 0; cell_number < 4; ++cell_number) {
    cells.is_present[static_cast<std::size_t>(cell_number)] = ComputeIsActiveCell(
        tables,
        ToCellIdOfCoordinates(cells.size_level, ToCoordinatesOfEdgeCell(cells, cell_number))
    );
  }
  return cells;
}

// Whether a cell at the edge is crossed by a solid, by ComputeIsCellCrossedBySolid (design 06 decision 46).
bool ComputeIsAnyEdgeCellCrossed(const EdgeRuleScene& scene, const EdgeCells& cells) {
  for (std::uint32_t cell_number = 0; cell_number < 4; ++cell_number) {
    const bool is_crossed = cells.is_present[static_cast<std::size_t>(cell_number)]
        && ComputeIsCellCrossedBySolid(
                                scene.rate_point_geometry,
                                ToCellIdOfCoordinates(cells.size_level, ToCoordinatesOfEdgeCell(cells, cell_number))
        );
    if (is_crossed) {
      return true;
    }
  }
  return false;
}

}  // namespace

std::expected<EdgePair, ViscosityFailure>
FindEdgePair(const EdgeRuleScene& scene, const RateEdge& edge, Axis derivative) {
  const grid::GridTables tables = scene.staggered_grid.tables(RunOn::kCpu);
  const grid::CellPlaceIndex place = grid::FindCellPlace(tables, edge.lowest_cell);
  const bool is_valid = edge.corner_number >= 0 && edge.corner_number <= 3 && derivative != edge.edge_axis
      && place.value != grid::kNoIndex && grid::ComputeIsActiveCellPlace(tables, place);
  if (!is_valid) {
    return BuildBadInput();
  }
  const Axis first_axis = edge.edge_axis == Axis::kX ? Axis::kY : Axis::kX;
  const bool is_first_high = edge.corner_number % 2 == 1;
  const bool is_second_high = edge.corner_number / 2 == 1;
  const auto is_high_on = [&](Axis axis) {
    return axis == first_axis ? is_first_high : is_second_high;
  };
  const Axis along_axis = FindThirdAxis(edge.edge_axis, derivative);
  const bool is_derivative_high = is_high_on(derivative);
  const bool is_along_high = is_high_on(along_axis);
  const grid::SizeLevel size_level = grid::ToSizeLevel(edge.lowest_cell);
  const double cell_width = grid::ComputeCellWidth(tables.frame, size_level);
  const Vec3 centre = grid::ComputeCellCenter(tables, place);

  const EdgeCellProbe probe = {
      .centre = centre,
      .derivative = derivative,
      .along_axis = along_axis,
      .step_derivative = is_derivative_high ? cell_width : -cell_width,
      .step_along = is_along_high ? cell_width : -cell_width,
      .size_level = size_level,
  };
  if (!ComputeAreCellsAroundEdgeOneSize(scene, probe)) {
    return BuildBadInput();
  }
  if (ComputeIsAnyEdgeCellCrossed(scene, FindEdgeCells(tables, edge))) {
    return BuildBadInput();
  }

  const grid::CellCoord coordinate = grid::ToCellCoord(edge.lowest_cell);
  const std::array<std::int32_t, 3> base = {coordinate.x, coordinate.y, coordinate.z};
  EdgePair pair;
  pair.along_axis = along_axis;
  pair.cell_width = cell_width;
  pair.point_q = centre;
  pair.point_q = ToVec3WithAlongAxis(
      pair.point_q,
      derivative,
      math::ComputeAlongAxis(centre, derivative) + (is_derivative_high ? 0.5 * cell_width : -0.5 * cell_width)
  );
  pair.point_q = ToVec3WithAlongAxis(
      pair.point_q,
      along_axis,
      math::ComputeAlongAxis(centre, along_axis) + (is_along_high ? 0.5 * cell_width : -0.5 * cell_width)
  );
  for (std::size_t face_number = 0; face_number < 2; ++face_number) {
    std::array<std::int32_t, 3> high_cell = base;
    high_cell[static_cast<std::size_t>(ToIndex(derivative))] += is_derivative_high ? 1 : 0;
    // The lower face of the pair is the lowest cell's own when the edge is on its high side along the pair's axis.
    const int along_offset = is_along_high ? static_cast<int>(face_number) : static_cast<int>(face_number) - 1;
    high_cell[static_cast<std::size_t>(ToIndex(along_axis))] += along_offset;
    const grid::FacePieceId piece =
        grid::ToFacePieceId(derivative, size_level, {.x = high_cell[0], .y = high_cell[1], .z = high_cell[2]});
    pair.faces[face_number] = grid::FindFacePlace(tables, piece);
  }
  return pair;
}

namespace {

bool ComputeIsRead(FaceClass face_class) {
  return face_class == FaceClass::kSolved || face_class == FaceClass::kSolidFlowFace;
}

// The solid of rule (a): the first (lowest index) whose face satisfies the test of design 06 step 3, or -1.
int FindRuleASolid(
    const EdgeRuleScene& scene,
    Axis along_axis,
    int normal_sign,
    Vec3 point_q,
    double cell_width,
    EdgeRuleVariant variant
) {
  const double tolerance_length = kSolidPlaneTolerance * cell_width;
  if (variant.nearest_solid_from_q) {
    int nearest = -1;
    double nearest_distance = kInfinity;
    for (std::size_t index = 0; index < scene.solids.size(); ++index) {
      const contact::Solid& shape = scene.solids[index].shape;
      const double distance =
          std::abs(contact::ComputeDistanceToSolid(shape, shape.pose_at_step_start, point_q).distance);
      if (distance < nearest_distance) {
        nearest = static_cast<int>(index);
        nearest_distance = distance;
      }
    }
    return nearest;
  }
  for (std::size_t index = 0; index < scene.solids.size(); ++index) {
    for (const CandidateFace& face : FindCandidateFaces(scene.solids[index].shape)) {
      if (face.is_cylinder_cap && variant.cylinder_cap_slides) {
        continue;
      }
      const bool is_toward_read_face = face.axis == along_axis && face.normal_sign == normal_sign;
      const bool is_on_plane = std::abs(face.plane - math::ComputeAlongAxis(point_q, along_axis)) <= tolerance_length;
      const double widening = variant.extent_without_tolerance ? 0.0 : tolerance_length;
      if (is_toward_read_face && is_on_plane && ComputeIsInsideExtent(face, point_q, widening)) {
        return static_cast<int>(index);
      }
    }
  }
  return -1;
}

// The face place of `axis` whose high cell is the cell at `coordinates`, or kNoIndex beyond the grid.
grid::FacePlaceIndex FindFaceAtCell(
    const grid::GridTables& tables,
    Axis axis,
    grid::SizeLevel size_level,
    const std::array<std::int32_t, 3>& coordinates
) {
  return grid::FindFacePlace(
      tables,
      grid::ToFacePieceId(axis, size_level, {.x = coordinates[0], .y = coordinates[1], .z = coordinates[2]})
  );
}

// Whether the face of `axis` whose high cell is at `high_cell` is an open connection (Rule (b) in the header, the
// rebuild's own rule, which departs from main's IsOpenCutConnection): the face piece has an open area above 0 and both
// cells it joins hold liquid (filled_volume above 0, whatever the content at the centre).
bool ComputeIsOpenConnection(
    const EdgeRuleScene& scene,
    const grid::GridTables& tables,
    Axis axis,
    grid::SizeLevel size_level,
    const std::array<std::int32_t, 3>& high_cell
) {
  const grid::FacePlaceIndex face = FindFaceAtCell(tables, axis, size_level, high_cell);
  if (face.value == grid::kNoIndex || scene.geometry.face_pieces->data()[face.value].open_area <= 0.0) {
    return false;
  }
  std::array<std::int32_t, 3> low_cell = high_cell;
  low_cell[static_cast<std::size_t>(ToIndex(axis))] -= 1;
  return std::ranges::all_of(std::array{low_cell, high_cell}, [&](const std::array<std::int32_t, 3>& coordinates) {
    const grid::CellPlaceIndex place = grid::FindCellPlace(tables, ToCellIdOfCoordinates(size_level, coordinates));
    return place.value != grid::kNoIndex && scene.geometry.cells->data()[place.value].filled_volume > 0.0;
  });
}

// The volume of liquid of cell `cell_number` of `cells` at the quarter that faces the edge: the two eighths of the cell
// on the edge's side along both plane axes (cell number 0 lies on the low side, so its quarter is the high side).
double ComputeWetQuarterVolume(
    const EdgeRuleScene& scene,
    const grid::GridTables& tables,
    const EdgeCells& cells,
    std::uint32_t cell_number
) {
  const grid::CellPlaceIndex place =
      grid::FindCellPlace(tables, ToCellIdOfCoordinates(cells.size_level, ToCoordinatesOfEdgeCell(cells, cell_number)));
  const bool is_first_high =
      cell_number % 2U == 0;  // The edge is on the high side of a cell that lies on the low side.
  const bool is_second_high = cell_number / 2U == 0;
  const pressure::CellEighthGeometry& eighths = scene.rate_point_geometry.cell_eighths[place.value];
  double volume = 0;
  for (std::uint32_t eighth = 0; eighth < 8; ++eighth) {
    const bool is_in_first_side =
        ((eighth >> static_cast<unsigned>(ToIndex(cells.first_axis))) & 1U) == (is_first_high ? 1U : 0U);
    const bool is_in_second_side =
        ((eighth >> static_cast<unsigned>(ToIndex(cells.second_axis))) & 1U) == (is_second_high ? 1U : 0U);
    if (is_in_first_side && is_in_second_side) {
      volume += eighths.filled_volume_in_cell_eighth[eighth];
    }
  }
  return volume;
}

// The wet quarters around the edge as a mask: bit n is set when cell number n holds liquid at its quarter of the edge.
unsigned FindWetQuarterMask(const EdgeRuleScene& scene, const grid::GridTables& tables, const EdgeCells& cells) {
  unsigned mask = 0;
  for (std::uint32_t cell_number = 0; cell_number < 4; ++cell_number) {
    if (cells.is_present[static_cast<std::size_t>(cell_number)]
        && ComputeWetQuarterVolume(scene, tables, cells, cell_number) > 0.0) {
      mask |= 1U << cell_number;
    }
  }
  return mask;
}

// Whether the wet quarters in `wet_mask` connect through open connections (Rule (b) in the header; the walk is main's
// CutEdgeLiquidIsConnected, over the rebuild's open connections).
bool ComputeAreWetQuartersConnected(
    const EdgeRuleScene& scene,
    const grid::GridTables& tables,
    const EdgeCells& cells,
    unsigned wet_mask
) {
  // Each joined pair of quarters, the axis of the face between their cells and the cell on that face's high side.
  struct Joint {
    unsigned pair_mask;
    Axis face_axis;
    std::uint32_t high_cell;
  };
  const std::array<Joint, 4> joints = {
      Joint{.pair_mask = 0b0011U, .face_axis = cells.first_axis, .high_cell = 1},
      Joint{.pair_mask = 0b1100U, .face_axis = cells.first_axis, .high_cell = 3},
      Joint{.pair_mask = 0b0101U, .face_axis = cells.second_axis, .high_cell = 2},
      Joint{.pair_mask = 0b1010U, .face_axis = cells.second_axis, .high_cell = 3},
  };
  std::array<unsigned, 4> connections{};
  for (std::size_t index = 0; index < joints.size(); ++index) {
    const Joint& joint = joints[index];
    const bool is_open = ComputeIsOpenConnection(
        scene,
        tables,
        joint.face_axis,
        cells.size_level,
        ToCoordinatesOfEdgeCell(cells, joint.high_cell)
    );
    if ((wet_mask & joint.pair_mask) == joint.pair_mask && is_open) {
      connections[index] = joint.pair_mask;
    }
  }
  unsigned reached = wet_mask & (0U - wet_mask);
  for (int pass = 0; pass < 3 && reached != wet_mask; ++pass) {
    for (const unsigned connection : connections) {
      if ((reached & connection) != 0U) {
        reached |= connection;
      }
    }
  }
  return reached == wet_mask;
}

// What the search for the pair of rule (b) reads. `nominal_lower_cell` is the cell of the nominal pair's lower face.
struct ReplacementQuery {
  const EdgeRuleScene& scene;
  const grid::GridTables& tables;
  const EdgeCells& cells;
  unsigned wet_mask = 0;
  Axis derivative = Axis::kX;  // The axis of the differentiated velocity: the axis of the faces of the pair.
  Axis along_axis = Axis::kX;  // The axis the pair differentiates along.
  std::array<std::int32_t, 3> nominal_lower_cell{};
  double cell_width = 0;
  EdgeRuleVariant variant;
};

// The best pair so far: its faces and the squared offset (in cells) of its lower face's cell from the nominal pair's.
struct BestPair {
  std::array<grid::FacePlaceIndex, 2> faces;
  std::int64_t squared_offset;
};

std::int64_t
ComputeSquaredOffset(const std::array<std::int32_t, 3>& cell, const std::array<std::int32_t, 3>& nominal_cell) {
  std::int64_t offset = 0;
  for (std::size_t axis = 0; axis < 3; ++axis) {
    const std::int64_t difference = std::int64_t{cell[axis]} - nominal_cell[axis];
    offset += difference * difference;
  }
  return offset;
}

// Applies the pair of the faces of the query's axis at the cells `lower_cell` and `upper_cell` to `best`: it must be
// two faces that are read, and it replaces `best` when its squared offset is smaller, or equal with a lower face place.
void ApplyCandidatePair(
    const ReplacementQuery& query,
    const std::array<std::int32_t, 3>& lower_cell,
    const std::array<std::int32_t, 3>& upper_cell,
    std::optional<BestPair>& best
) {
  const std::array<grid::FacePlaceIndex, 2> faces = {
      FindFaceAtCell(query.tables, query.derivative, query.cells.size_level, lower_cell),
      FindFaceAtCell(query.tables, query.derivative, query.cells.size_level, upper_cell),
  };
  const bool is_every_face_read = std::ranges::all_of(faces, [&](grid::FacePlaceIndex face) {
    return face.value != grid::kNoIndex
        && ComputeIsRead(ComputeFaceClass(query.scene, face, query.cell_width, query.variant));
  });
  if (!is_every_face_read) {
    return;
  }
  const std::int64_t offset = ComputeSquaredOffset(lower_cell, query.nominal_lower_cell);
  const bool is_better = !best.has_value() || offset < best->squared_offset
      || (offset == best->squared_offset && faces[0].value < best->faces[0].value);
  if (is_better) {
    best = BestPair{.faces = faces, .squared_offset = offset};
  }
}

// Applies every pair made from the wet cell `wet_cell` and its neighbour on `side` (-1 or +1) along the query's
// `along_axis`, when the two share an open connection.
void ApplyPairsOfNeighbour(
    const ReplacementQuery& query,
    const std::array<std::int32_t, 3>& wet_cell,
    int side,
    std::optional<BestPair>& best
) {
  const auto along_index = static_cast<std::size_t>(ToIndex(query.along_axis));
  std::array<std::int32_t, 3> neighbour = wet_cell;
  neighbour[along_index] += side;
  if (!ComputeIsActiveCell(query.tables, ToCellIdOfCoordinates(query.cells.size_level, neighbour))) {
    return;
  }
  const std::array<std::int32_t, 3>& low_cell = side > 0 ? wet_cell : neighbour;
  const std::array<std::int32_t, 3>& high_cell = side > 0 ? neighbour : wet_cell;
  if (!ComputeIsOpenConnection(query.scene, query.tables, query.along_axis, query.cells.size_level, high_cell)) {
    return;
  }
  const auto derivative_index = static_cast<std::size_t>(ToIndex(query.derivative));
  for (const int derivative_shift : {0, 1}) {
    std::array<std::int32_t, 3> lower_cell = low_cell;
    std::array<std::int32_t, 3> upper_cell = high_cell;
    lower_cell[derivative_index] += derivative_shift;
    upper_cell[derivative_index] += derivative_shift;
    ApplyCandidatePair(query, lower_cell, upper_cell, best);
  }
}

// The pair of rule (b): the nearest candidate pair (Rule (b) in the header) for the derivative of the velocity along
// `derivative`, differentiated along `along_axis`, or none. A candidate is two faces of axis `derivative`, both read,
// whose cells low and high are neighbours along `along_axis` that share an open connection, and one of which is a wet
// cell around the edge. Smallest squared offset of the lower face's cell from the nominal pair's; a tie goes to the
// lower face place of the lower face.
std::optional<std::array<grid::FacePlaceIndex, 2>> FindReplacementPair(const ReplacementQuery& query) {
  std::optional<BestPair> best;
  for (std::uint32_t cell_number = 0; cell_number < 4; ++cell_number) {
    if ((query.wet_mask & (1U << cell_number)) == 0U) {
      continue;
    }
    const std::array<std::int32_t, 3> wet_cell = ToCoordinatesOfEdgeCell(query.cells, cell_number);
    for (const int side : {-1, 1}) {
      ApplyPairsOfNeighbour(query, wet_cell, side, best);
    }
  }
  if (!best.has_value()) {
    return std::nullopt;
  }
  return best->faces;
}

// Rule (b) for a derivative whose result so far is `result` (classes set): the replacement pair when there is one. A
// derivative with no usable pair keeps its classes, with no solid, no coefficient and no replacement pair, and is
// flagged has_no_face_pair (the edge makes no rate point); it is not a failure. The variant `fail_on_no_pair` makes it
// one, for the test that shows the hand table catches that.
std::expected<EdgeRuleResult, ViscosityFailure> ApplyRuleB(const ReplacementQuery& query, EdgeRuleResult result) {
  const std::optional<std::array<grid::FacePlaceIndex, 2>> replacement = FindReplacementPair(query);
  if (!replacement.has_value()) {
    if (query.variant.fail_on_no_pair) {
      return std::unexpected(ViscosityFailure{.error = ViscosityError::kNoFacePairForShear});
    }
    result.has_no_face_pair = true;
    return result;
  }
  result.replacement_faces = *replacement;
  return result;
}

// The coefficient of rule (a) on the read face: sign x 0.5 / sqrt(d (d + lambda)).
double ComputeStickCoefficient(int sign, double stick_distance, double slip_length) {
  return sign * 0.5 / std::sqrt(stick_distance * (stick_distance + slip_length));
}

std::string ToText(Axis axis) {
  const char letter = "XYZ"[ToIndex(axis)];
  return std::string{letter};
}

constexpr std::array<std::string_view, 6> kClassWords = {
    "solved",
    "solid_flow",
    "no_place",
    "near_material",
    "in_free_solid",
    "not_read",
};

std::string ToText(const EdgeRuleResult& result) {
  std::ostringstream text;
  text.precision(17);
  text << "classes " << kClassWords[static_cast<std::size_t>(result.face_class[0])] << " "
       << kClassWords[static_cast<std::size_t>(result.face_class[1])] << " solid " << result.solid_index << " d "
       << result.stick_distance << " coefficient " << result.coefficient << " velocity " << result.velocity.x << " "
       << result.velocity.y << " " << result.velocity.z << " replacement faces " << result.replacement_faces[0].value
       << " " << result.replacement_faces[1].value << (result.has_no_face_pair ? " no face pair" : "");
  return text.str();
}

std::string ToText(const std::expected<EdgeRuleResult, ViscosityFailure>& answer) {
  if (!answer.has_value()) {
    return "status " + std::to_string(static_cast<int>(answer.error().error));
  }
  return ToText(*answer);
}

bool ComputeAreClose(double first, double second) {
  return std::abs(first - second) <= kResultRelativeTolerance * std::max(std::abs(first), std::abs(second))
      || std::abs(first - second) <= 1e-300;
}

bool ComputeAreResultsEqual(const EdgeRuleResult& first, const EdgeRuleResult& second) {
  return first.face_class == second.face_class && first.solid_index == second.solid_index
      && first.stick_distance == second.stick_distance && ComputeAreClose(first.coefficient, second.coefficient)
      && first.replacement_faces[0].value == second.replacement_faces[0].value
      && first.replacement_faces[1].value == second.replacement_faces[1].value
      && first.has_no_face_pair == second.has_no_face_pair && ComputeAreClose(first.velocity.x, second.velocity.x)
      && ComputeAreClose(first.velocity.y, second.velocity.y) && ComputeAreClose(first.velocity.z, second.velocity.z);
}

bool ComputeAreAnswersEqual(
    const std::expected<EdgeRuleResult, ViscosityFailure>& first,
    const std::expected<EdgeRuleResult, ViscosityFailure>& second
) {
  if (!first.has_value() || !second.has_value()) {
    return !first.has_value() && !second.has_value() && first.error().error == second.error().error;
  }
  return ComputeAreResultsEqual(*first, *second);
}

}  // namespace

FaceClass
ComputeFaceClass(const EdgeRuleScene& scene, grid::FacePlaceIndex face, double cell_width, EdgeRuleVariant variant) {
  if (face.value == grid::kNoIndex) {
    return FaceClass::kMissingNoPlace;
  }
  if (std::ranges::any_of(scene.near_face_places, [face](grid::FacePlaceIndex near_face) {
        return near_face.value == face.value;
      })) {
    return FaceClass::kMissingNearMaterial;
  }
  const grid::GridTables tables = scene.staggered_grid.tables(RunOn::kCpu);
  const Vec3 centre = grid::ComputeFacePosition(tables, face);
  const double tolerance_length = kSolidPlaneTolerance * cell_width;
  const auto find_distance = [&centre](const EdgeRuleSolid& solid) {
    return contact::ComputeDistanceToSolid(solid.shape, solid.shape.pose_at_step_start, centre).distance;
  };
  const bool is_in_free_solid = std::ranges::any_of(scene.solids, [&](const EdgeRuleSolid& solid) {
    return solid.is_free && find_distance(solid) <= tolerance_length;
  });
  if (is_in_free_solid) {
    return FaceClass::kMissingInFreeSolid;
  }
  const pressure::FacePieceGeometry& piece = scene.geometry.face_pieces->data()[face.value];
  const bool is_closed = piece.open_area <= kSolidPlaneTolerance * grid::ComputeFaceArea(tables, face);
  const bool has_inertia =
      piece.ends == pressure::FacePieceEnds::kLiquidToLiquid || piece.ends == pressure::FacePieceEnds::kLiquidToAir;
  if (has_inertia && !is_closed) {
    return FaceClass::kSolved;
  }
  const bool is_on_fixed_solid = std::ranges::any_of(scene.solids, [&](const EdgeRuleSolid& solid) {
    return !solid.is_free && std::abs(find_distance(solid)) <= tolerance_length;
  });
  const bool is_solid_flow_face =
      is_closed && piece.ends == pressure::FacePieceEnds::kLiquidToSolid && is_on_fixed_solid;
  if (is_solid_flow_face && !variant.class_from_face_inertia_alone) {
    return FaceClass::kSolidFlowFace;
  }
  return FaceClass::kMissingNotRead;
}

std::expected<EdgeRuleResult, ViscosityFailure>
ComputeEdgeRuleResult(const EdgeRuleScene& scene, const RateEdge& edge, Axis derivative, EdgeRuleVariant variant) {
  const std::expected<EdgePair, ViscosityFailure> pair = FindEdgePair(scene, edge, derivative);
  if (!pair.has_value()) {
    return std::unexpected(pair.error());
  }
  const grid::GridTables tables = scene.staggered_grid.tables(RunOn::kCpu);
  const EdgeCells cells = FindEdgeCells(tables, edge);
  const unsigned wet_mask = FindWetQuarterMask(scene, tables, cells);
  if (!ComputeAreWetQuartersConnected(scene, tables, cells, wet_mask)) {
    return std::unexpected(ViscosityFailure{.error = ViscosityError::kLiquidAtEdgeNotConnected});
  }
  EdgeRuleResult result;
  for (std::size_t face_number = 0; face_number < 2; ++face_number) {
    result.face_class[face_number] = ComputeFaceClass(scene, pair->faces[face_number], pair->cell_width, variant);
  }
  const bool is_lower_read = ComputeIsRead(result.face_class[0]);
  const bool is_upper_read = ComputeIsRead(result.face_class[1]);
  if (is_lower_read && is_upper_read) {
    return result;  // Both read: the nominal pair.
  }
  // The cell of the nominal pair's lower face: one cell further than cell 0 along `derivative` (the edge's plane lies
  // on the low side of that cell's faces), and cell 0's own coordinate along the axis the pair differentiates along.
  std::array<std::int32_t, 3> nominal_lower_cell = cells.low_cell;
  nominal_lower_cell[static_cast<std::size_t>(ToIndex(derivative))] += 1;
  const ReplacementQuery query = {
      .scene = scene,
      .tables = tables,
      .cells = cells,
      .wet_mask = wet_mask,
      .derivative = derivative,
      .along_axis = pair->along_axis,
      .nominal_lower_cell = nominal_lower_cell,
      .cell_width = pair->cell_width,
      .variant = variant,
  };
  if (!is_lower_read && !is_upper_read) {
    return ApplyRuleB(query, result);  // Both missing: rule (b).
  }
  const int sign = is_upper_read ? 1 : -1;
  const FaceClass missing_class = result.face_class[is_upper_read ? 0 : 1];
  const double stick_distance = 0.5 * pair->cell_width;
  if (missing_class == FaceClass::kMissingNearMaterial) {
    result.stick_distance = stick_distance;
    result.coefficient = ComputeStickCoefficient(sign, stick_distance, 0.0);
    return result;
  }
  const int solid_index = FindRuleASolid(scene, pair->along_axis, sign, pair->point_q, pair->cell_width, variant);
  if (solid_index < 0) {
    return ApplyRuleB(query, result);  // No solid on the plane: rule (b).
  }
  const EdgeRuleSolid& solid = scene.solids[static_cast<std::size_t>(solid_index)];
  const double slip_length = solid.is_free ? 0.0 : solid.slip_length;
  result.solid_index = solid_index;
  result.stick_distance = stick_distance;
  result.coefficient = ComputeStickCoefficient(sign, stick_distance, slip_length);
  result.velocity = contact::ComputeSolidVelocity(solid.shape, solid.shape.pose_at_step_start, pair->point_q);
  return result;
}

bool ComputeIsEdgeWithoutRatePoint(const EdgeRuleScene& scene, const RateEdge& edge) {
  return std::ranges::any_of(kAxes, [&](Axis derivative) {
    if (derivative == edge.edge_axis) {
      return false;
    }
    const std::expected<EdgeRuleResult, ViscosityFailure> result = ComputeEdgeRuleResult(scene, edge, derivative);
    return result.has_value() && result->has_no_face_pair;
  });
}

std::vector<RatePointReference> BuildRatePointSetsReferenceOfScene(const EdgeRuleScene& scene) {
  const auto is_edge_without_pair = [&scene](const RatePointReference& point) {
    const RateEdge edge = {
        .lowest_cell = point.cell,
        .edge_axis = FindThirdAxis(point.first_axis, point.second_axis),
        .corner_number = std::countr_zero(static_cast<unsigned>(point.quarters)),
    };
    return ComputeIsEdgeWithoutRatePoint(scene, edge);
  };
  const RatePointRule rule;
  return BuildRatePointSetsReferenceWithoutEdges(scene.rate_point_geometry, rule, is_edge_without_pair);
}

std::vector<grid::FacePlaceIndex> ComputeReadFaces(const EdgeRuleScene& scene, grid::CellId cell, Axis axis) {
  const grid::GridTables tables = scene.staggered_grid.tables(RunOn::kCpu);
  const double cell_width = grid::ComputeCellWidth(tables.frame, grid::ToSizeLevel(cell));
  std::vector<grid::FacePlaceIndex> read_faces;
  for (const NearbyFacePositionReference& candidate :
       BuildNearbyFacePositionsReference(*scene.rate_point_geometry.checker, tables, cell, axis)) {
    if (ComputeIsRead(ComputeFaceClass(scene, candidate.face_place, cell_width))) {
      read_faces.push_back(candidate.face_place);
    }
  }
  return read_faces;
}

std::expected<void, std::string> CheckEdgeRules(
    const EdgeRuleScene& scene,
    const std::function<std::expected<EdgeRuleResult, ViscosityFailure>(RateEdge, Axis)>& build_result_of
) {
  for (const RatePointReference& point : BuildRatePointSetsReference(scene.rate_point_geometry)) {
    if (point.kind != RatePointKind::kEdgeShear) {
      continue;
    }
    const RateEdge edge = {
        .lowest_cell = point.cell,
        .edge_axis = FindThirdAxis(point.first_axis, point.second_axis),
        .corner_number = std::countr_zero(static_cast<unsigned>(point.quarters)),
    };
    for (const Axis derivative : {point.first_axis, point.second_axis}) {
      const std::expected<EdgeRuleResult, ViscosityFailure> expected = ComputeEdgeRuleResult(scene, edge, derivative);
      const grid::CellCoord named = grid::ToCellCoord(edge.lowest_cell);
      std::ostringstream where;
      where << "edge cell {" << named.x << "," << named.y << "," << named.z << "} at size level "
            << static_cast<int>(grid::ToSizeLevel(edge.lowest_cell)) << " (id " << edge.lowest_cell.value << ") along "
            << ToText(edge.edge_axis) << " corner " << edge.corner_number << " derivative of u_" << ToText(derivative);
      const std::expected<EdgeRuleResult, ViscosityFailure> built = build_result_of(edge, derivative);
      if (!ComputeAreAnswersEqual(built, expected)) {
        return std::unexpected(
            where.str() + ": build gives " + ToText(built) + "; reference gives " + ToText(expected)
        );
      }
    }
  }
  return {};
}

bool ComputeAreSolidPlanesOffCellPlanes(const grid::GridFrame& frame, const contact::Solid& solid) {
  const std::vector<CandidateFace> faces = FindCandidateFaces(solid);
  if (faces.empty()) {
    ADD_FAILURE() << "the solid has no plane along the world axes";
    return false;
  }
  const double smallest_width = grid::ComputeCellWidth(frame, static_cast<grid::SizeLevel>(frame.size_level_count - 1));
  return std::ranges::any_of(faces, [&](const CandidateFace& face) {
    const double plane_in_cells = (face.plane - math::ComputeAlongAxis(frame.origin, face.axis)) / smallest_width;
    return std::abs(plane_in_cells - std::round(plane_in_cells)) > kSolidPlaneTolerance;
  });
}

bool ComputeIsAnyCellCrossedBySolid(const EdgeRuleScene& scene) {
  return std::ranges::any_of(scene.rate_point_geometry.checker->ActiveCells(), [&](grid::CellId cell) {
    return ComputeIsCellCrossedBySolid(scene.rate_point_geometry, cell);
  });
}

std::vector<grid::FacePlaceIndex> FindNearFacesInLayer(const EdgeRuleScene& scene, double low_z, double high_z) {
  const grid::GridTables tables = scene.staggered_grid.tables(RunOn::kCpu);
  struct LiquidCell {
    Vec3 centre;
    double width;
  };
  std::vector<LiquidCell> liquid_cells;
  const std::uint32_t cell_place_count = tables.block_count * static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
  for (std::uint32_t place = 0; place < cell_place_count; ++place) {
    const grid::CellPlaceIndex cell{place};
    if (grid::ComputeIsActiveCellPlace(tables, cell)
        && scene.geometry.cells->data()[place].content == pressure::CellContent::kLiquid) {
      liquid_cells.push_back({
          .centre = grid::ComputeCellCenter(tables, cell),
          .width = grid::ComputeCellWidth(tables.frame, grid::ToSizeLevel(tables, grid::ToCellBlockIndex(cell))),
      });
    }
  }
  std::vector<grid::FacePlaceIndex> near_faces;
  const std::uint32_t face_place_count = tables.block_count * static_cast<std::uint32_t>(grid::kFacePlacesPerBlock);
  for (std::uint32_t place = 0; place < face_place_count; ++place) {
    if (tables.face_piece_kinds[place] == grid::FacePieceKind::kNotAPiece) {
      continue;
    }
    const Vec3 centre = grid::ComputeFacePosition(tables, grid::FacePlaceIndex{place});
    if (centre.z < low_z || centre.z > high_z) {
      continue;
    }
    const bool is_near_liquid = std::ranges::any_of(liquid_cells, [&](const LiquidCell& liquid) {
      const double reach = kFitReach * liquid.width;
      return std::abs(centre.x - liquid.centre.x) <= reach && std::abs(centre.y - liquid.centre.y) <= reach
          && std::abs(centre.z - liquid.centre.z) <= reach;
    });
    if (is_near_liquid) {
      near_faces.push_back(grid::FacePlaceIndex{place});
    }
  }
  return near_faces;
}

EdgeRuleSceneData::EdgeRuleSceneData() : owned(std::make_unique<Owned>()) {
}

EdgeRuleSceneData::~EdgeRuleSceneData() = default;

EdgeRuleScene EdgeRuleSceneData::Scene() const {
  return {
      .staggered_grid = *owned->staggered_grid,
      .geometry = *owned->geometry,
      .solids = solids,
      .near_face_places = near_face_places,
      .rate_point_geometry = *owned->rate_point_geometry,
  };
}

namespace {

// Finishes `data->owned` once its grid, geometry and checker are set: the tables, the cell list and the rate point
// geometry that the crossed-cell test reads.
void BuildOwnedRatePointGeometry(EdgeRuleSceneData& data) {
  EdgeRuleSceneData::Owned& owned_parts = *data.owned;
  owned_parts.tables = owned_parts.staggered_grid->tables(RunOn::kCpu);
  const std::size_t cell_place_count = std::size_t{owned_parts.tables.block_count} * grid::kCellPlacesPerBlock;
  if (owned_parts.checker == nullptr) {
    for (std::size_t place = 0; place < cell_place_count; ++place) {
      const grid::CellPlaceIndex cell{static_cast<std::uint32_t>(place)};
      if (grid::ComputeIsActiveCellPlace(owned_parts.tables, cell)) {
        owned_parts.cell_list.push_back(grid::ToCellId(owned_parts.tables, cell));
      }
    }
    owned_parts.own_checker = std::make_unique<grid::GeometricGrid>(owned_parts.tables.frame, owned_parts.cell_list);
    owned_parts.checker = owned_parts.own_checker.get();
  }
  if (owned_parts.cell_viscosity.empty()) {
    // Every cell has a viscosity (design 06: every cell with filled volume has one, air surface cells included), so
    // the hand scenes and the random grids carry edge shear points wherever liquid is.
    owned_parts.cell_viscosity.assign(cell_place_count, 1.0);
  }
  const std::size_t face_place_count = std::size_t{owned_parts.tables.block_count} * grid::kFacePlacesPerBlock;
  owned_parts.rate_point_geometry = std::make_unique<RatePointGeometry>(BuildRatePointGeometry(
      *owned_parts.checker,
      owned_parts.tables,
      std::span<const pressure::CellGeometry>(owned_parts.geometry->cells->data(), cell_place_count),
      std::span<const pressure::FacePieceGeometry>(owned_parts.geometry->face_pieces->data(), face_place_count),
      std::span<const pressure::CellEighthGeometry>(owned_parts.geometry->cell_eighths->data(), cell_place_count),
      owned_parts.cell_viscosity
  ));
}

// The context of the solid distance function: the solids, and the width for the plane rule (0: no snapping).
struct SolidDistanceContext {
  std::span<const EdgeRuleSolid> solids;
  double snap_width = 0;  // m.
};

double ComputeSolidDistanceAt(Vec3 position, const void* context) {
  const SolidDistanceContext& distance_context = *static_cast<const SolidDistanceContext*>(context);
  double nearest = kInfinity;
  for (const EdgeRuleSolid& solid : distance_context.solids) {
    nearest = std::min(
        nearest,
        contact::ComputeDistanceToSolid(solid.shape, solid.shape.pose_at_step_start, position).distance
    );
  }
  return distance_context.snap_width > 0 ? testing::SnapSolidDistance(nearest, distance_context.snap_width) : nearest;
}

// The distance to the surface of liquid that fills the grid below the height (m) behind `context`.
double ComputeDistanceBelowHeight(Vec3 position, const void* context) {
  return position.z - *static_cast<const double*>(context);
}

// The surface of the random grids: a plane tilted by 20 degrees about y through {1.5, 1.5, 1.45}, liquid below it.
constexpr double kSurfaceTiltRadians = 20.0 * std::numbers::pi / 180.0;

double ComputeDistanceToTiltedPlane(Vec3 position, const void* /*context*/) {
  const double normal_x = -std::sin(kSurfaceTiltRadians);
  const double normal_z = std::cos(kSurfaceTiltRadians);
  return ((position.x - 1.5) * normal_x) + ((position.z - 1.45) * normal_z);
}

// Builds the buffers and the geometry of `data->owned->staggered_grid` from a surface function and the solids of
// `data->solids`, into the members of owned.
std::expected<void, pressure::PressureFailure> BuildGeometry(
    EdgeRuleSceneData& data,
    pressure::SurfaceDistanceFunction surface_function,
    const void* surface_context,
    const SolidDistanceContext& solid_context
) {
  EdgeRuleSceneData::Owned& owned_parts = *data.owned;
  const grid::StaggeredGrid& staggered_grid = *owned_parts.staggered_grid;
  auto surface = pressure::BuildSurfaceFromFunction(staggered_grid, surface_function, surface_context, 0.0);
  if (!surface.has_value()) {
    return std::unexpected(pressure::ToPressureFailure(surface.error()));
  }
  owned_parts.surface = std::move(*surface);
  auto solid = pressure::BuildSolidFromFunction(staggered_grid, ComputeSolidDistanceAt, nullptr, &solid_context);
  if (!solid.has_value()) {
    return std::unexpected(pressure::ToPressureFailure(solid.error()));
  }
  owned_parts.solid = std::move(*solid);
  const grid::GridTables tables = staggered_grid.tables(RunOn::kCpu);
  const std::uint32_t block_count = staggered_grid.counts().cell_blocks;
  const pressure::BufferSizes sizes = {
      .max_cells = block_count * 64,
      .max_face_pieces = block_count * 240,
      .max_corners = block_count * 125,
      .max_air_pockets = 8,
      .max_free_solids = 3,
      .max_free_solid_pushes = 64,
      .has_viscous_ingredient = true,
      .size_level_count = tables.frame.size_level_count,
  };
  auto held = pressure::BuildHeldPressureBuffers(sizes, RunOn::kCpu);
  if (!held.has_value()) {
    return std::unexpected(held.error());
  }
  owned_parts.held = std::move(*held);
  const pressure::LiquidSurfaceInputs surface_inputs = {
      .grid = &staggered_grid,
      .blocks = staggered_grid.all_blocks(),
      .distance_to_surface = owned_parts.surface.distances(),
      .solids = owned_parts.solid.coverage(),
      .step_start_time = 0.0,
      .step_duration = pressure::kEquationStepDuration,
      .has_viscous_ingredient = true,
      .step_try = pressure::kEquationStepTry,
  };
  const std::expected<pressure::GeometrySnapshot, pressure::PressureFailure> snapshot =
      pressure::FindLiquidSurface(surface_inputs, *owned_parts.held.buffers);
  if (!snapshot.has_value()) {
    return std::unexpected(snapshot.error());
  }
  owned_parts.snapshot = *snapshot;
  owned_parts.geometry = &owned_parts.snapshot;
  return {};
}

std::unexpected<pressure::PressureFailure> BuildPressureBadInput() {
  return std::unexpected(pressure::PressureFailure{.error = pressure::PressureError::kBadInput});
}

}  // namespace

std::unique_ptr<EdgeRuleSceneData> BuildEdgeRuleScene(const testing::ViscousScene& scene) {
  auto data = std::make_unique<EdgeRuleSceneData>();
  // A free-solid record names no solid and a driven solid reports its reaction too: the mapping is exact only for no
  // record, or one record for each solid that reports a reaction.
  const std::size_t record_count = scene.pressure_scene->arrays.free_solids.size();
  const auto reacting_count =
      static_cast<std::size_t>(std::ranges::count_if(scene.solids, [](const contact::Solid& solid) {
        return solid.reports_reaction;
      }));
  const bool is_mapping_exact = record_count == 0 || record_count == reacting_count;
  EXPECT_TRUE(is_mapping_exact) << record_count << " free-solid records for " << reacting_count
                                << " solids that report a reaction: which are free cannot be told";
  for (std::size_t index = 0; index < scene.solids.size(); ++index) {
    const bool is_free = is_mapping_exact && record_count > 0 && scene.solids[index].reports_reaction;
    data->solids.push_back(
        {.shape = scene.solids[index], .slip_length = scene.solid_slip_length[index], .is_free = is_free}
    );
  }
  data->owned->staggered_grid = &scene.pressure_scene->test_grid.grid;
  data->owned->geometry = &scene.pressure_scene->geometry;
  data->owned->cell_viscosity = scene.cell_viscosity;
  BuildOwnedRatePointGeometry(*data);
  return data;
}

std::expected<std::unique_ptr<EdgeRuleSceneData>, pressure::PressureFailure> BuildRandomGridEdgeRuleScene(
    const grid::RandomGridsWithCheckers& built,
    std::size_t grid_number,
    const RandomGridBox& box
) {
  if (grid_number >= built.grids.size()) {
    return BuildPressureBadInput();
  }
  auto data = std::make_unique<EdgeRuleSceneData>();
  const contact::Solid solid = contact::ToSolid(box.shape, kNoMotion, 1);
  data->solids.push_back({
      .shape = solid,
      .slip_length = 0.0,
      .is_free = false,
  });
  data->owned->staggered_grid = &built.grids[grid_number].grid;
  data->owned->checker = &built.checkers[grid_number];
  const SolidDistanceContext solid_context = {.solids = data->solids, .snap_width = 0.0};
  const std::expected<void, pressure::PressureFailure> geometry =
      BuildGeometry(*data, ComputeDistanceToTiltedPlane, nullptr, solid_context);
  if (!geometry.has_value()) {
    return std::unexpected(geometry.error());
  }
  BuildOwnedRatePointGeometry(*data);
  return data;
}

std::expected<std::unique_ptr<EdgeRuleSceneData>, pressure::PressureFailure> BuildHandEdgeRuleScene(
    const HandSceneSettings& settings
) {
  const bool is_valid = settings.cell_counts[0] >= 1 && settings.cell_counts[1] >= 1 && settings.cell_counts[2] >= 1
      && settings.cell_width > 0.0 && std::isfinite(settings.cell_width);
  if (!is_valid) {
    return BuildPressureBadInput();
  }
  auto data = std::make_unique<EdgeRuleSceneData>();
  const Vec3 high_corner = {
      .x = settings.cell_counts[0] * settings.cell_width,
      .y = settings.cell_counts[1] * settings.cell_width,
      .z = settings.cell_counts[2] * settings.cell_width,
  };
  const contact::Solid domain = contact::ToSolid(
      contact::DomainBox{.low_corner = {}, .high_corner = high_corner, .closed = settings.closed_sides},
      1
  );
  data->solids.push_back({.shape = domain, .slip_length = settings.domain_slip_length, .is_free = false});
  for (const EdgeRuleSolid& solid : settings.solids) {
    EdgeRuleSolid numbered = solid;
    numbered.shape.solid_id = static_cast<std::uint32_t>(data->solids.size() + 1);
    if (contact::CheckSolid(numbered.shape, pressure::kEquationStepDuration) != contact::ContactError::kNone) {
      return BuildPressureBadInput();
    }
    data->solids.push_back(numbered);
  }
  auto built_grid = pressure::BuildBoxGrid(
      RunOn::kCpu,
      {},
      settings.cell_width,
      {.x = settings.cell_counts[0], .y = settings.cell_counts[1], .z = settings.cell_counts[2]}
  );
  if (!built_grid.has_value()) {
    return std::unexpected(pressure::ToPressureFailure(built_grid.error()));
  }
  data->owned->test_grid = std::make_unique<grid::TestGrid>(std::move(*built_grid));
  data->owned->staggered_grid = &data->owned->test_grid->grid;
  const double liquid_height = settings.liquid_height;
  const SolidDistanceContext solid_context = {.solids = data->solids, .snap_width = settings.cell_width};
  const std::expected<void, pressure::PressureFailure> geometry =
      BuildGeometry(*data, ComputeDistanceBelowHeight, &liquid_height, solid_context);
  if (!geometry.has_value()) {
    return std::unexpected(geometry.error());
  }
  BuildOwnedRatePointGeometry(*data);
  return data;
}

namespace {

std::optional<std::size_t> FindWord(std::string_view word, std::span<const std::string_view> words) {
  for (std::size_t index = 0; index < words.size(); ++index) {
    if (words[index] == word) {
      return index;
    }
  }
  return std::nullopt;
}

std::optional<Axis> ToAxisFromWord(std::string_view word) {
  if (word == "X") {
    return Axis::kX;
  }
  if (word == "Y") {
    return Axis::kY;
  }
  if (word == "Z") {
    return Axis::kZ;
  }
  return std::nullopt;
}

// The status a table word names: ok or no_pair (no status; no_pair is also a result flag, see ReadEdgeRuleCases) or
// not_connected.
std::optional<ViscosityError> ToStatusFromWord(std::string_view word) {
  if (word == "ok" || word == "no_pair") {
    return ViscosityError::kNone;
  }
  if (word == "not_connected") {
    return ViscosityError::kLiquidAtEdgeNotConnected;
  }
  return std::nullopt;
}

// Reads `-` (no pair: `cell` stays empty) or x,y,z into `cell`. Returns whether the word is one of the two.
bool ToPairCellFromWord(const std::string& word, std::optional<grid::CellCoord>& cell) {
  if (word == "-") {
    return true;
  }
  std::istringstream parts(word);
  grid::CellCoord found{};
  char first_comma = 0;
  char second_comma = 0;
  const bool is_read = static_cast<bool>(parts >> found.x >> first_comma >> found.y >> second_comma >> found.z);
  if (!is_read || first_comma != ',' || second_comma != ',') {
    return false;
  }
  cell = found;
  return true;
}

}  // namespace

std::expected<std::vector<EdgeRuleCase>, std::string> ReadEdgeRuleCases(const std::string& path) {
  std::ifstream file(path);
  if (!file.is_open()) {
    return std::unexpected("cannot open " + path);
  }
  std::vector<EdgeRuleCase> cases;
  std::string line;
  int line_number = 0;
  while (std::getline(file, line)) {
    ++line_number;
    const std::size_t comment_start = line.find('#');
    if (comment_start != std::string::npos) {
      line.erase(comment_start);
    }
    std::istringstream fields(line);
    EdgeRuleCase one_case;
    std::string edge_axis_word;
    std::string derivative_word;
    std::string class_low_word;
    std::string class_high_word;
    std::string status_word;
    std::string pair_word;
    int size_level = 0;
    std::int32_t cell_x = 0;
    std::int32_t cell_y = 0;
    std::int32_t cell_z = 0;
    if (!(fields >> one_case.name)) {
      continue;  // A blank line or a comment.
    }
    const bool is_read = static_cast<bool>(
        fields >> one_case.scene_name >> size_level >> cell_x >> cell_y >> cell_z >> edge_axis_word
        >> one_case.edge.corner_number >> derivative_word >> class_low_word >> class_high_word
        >> one_case.expected.solid_index >> one_case.expected.stick_distance >> one_case.expected.coefficient
        >> one_case.expected.velocity.x >> one_case.expected.velocity.y >> one_case.expected.velocity.z >> status_word
        >> pair_word
    );
    const std::optional<Axis> edge_axis = ToAxisFromWord(edge_axis_word);
    const std::optional<Axis> derivative = ToAxisFromWord(derivative_word);
    const std::optional<std::size_t> class_low = FindWord(class_low_word, kClassWords);
    const std::optional<std::size_t> class_high = FindWord(class_high_word, kClassWords);
    const std::optional<ViscosityError> status = ToStatusFromWord(status_word);
    std::optional<grid::CellCoord> pair_cell;
    const bool is_pair_understood = ToPairCellFromWord(pair_word, pair_cell);
    if (!is_read || !edge_axis.has_value() || !derivative.has_value() || !class_low.has_value()
        || !class_high.has_value() || !status.has_value() || !is_pair_understood) {
      return std::unexpected(path + ":" + std::to_string(line_number) + ": a field is missing or not understood");
    }
    one_case.expected_status = *status;
    one_case.expected.has_no_face_pair = status_word == "no_pair";
    one_case.replacement_lower_cell = pair_cell;
    one_case.edge.lowest_cell =
        grid::ToCellId(static_cast<grid::SizeLevel>(size_level), {.x = cell_x, .y = cell_y, .z = cell_z});
    one_case.edge.edge_axis = *edge_axis;
    one_case.derivative = *derivative;
    one_case.expected.face_class = {static_cast<FaceClass>(*class_low), static_cast<FaceClass>(*class_high)};
    cases.push_back(one_case);
  }
  return cases;
}

namespace {

// The scene of a viscosity scene builder as edge rule data, or null with a failed check. The ViscousScene is kept in
// the data.
template <typename Settings>
std::unique_ptr<EdgeRuleSceneData> BuildFromViscousScene(const Settings& settings) {
  auto built = testing::BuildViscousScene(settings);
  if (!built.has_value()) {
    ADD_FAILURE() << "the scene did not build, error " << static_cast<int>(built.error().error);
    return nullptr;
  }
  std::unique_ptr<testing::ViscousScene> scene = std::move(*built);
  std::unique_ptr<EdgeRuleSceneData> data = BuildEdgeRuleScene(*scene);
  data->owned->viscous_scene = std::move(scene);
  return data;
}

std::unique_ptr<EdgeRuleSceneData> BuildFromHandSettings(const HandSceneSettings& settings) {
  auto built = BuildHandEdgeRuleScene(settings);
  if (!built.has_value()) {
    ADD_FAILURE() << "the hand scene did not build, error " << static_cast<int>(built.error().error);
    return nullptr;
  }
  return std::move(*built);
}

// A fixed box of the hand scenes (world axes), slip length `slip_length`.
EdgeRuleSolid BuildFixedBox(Vec3 low, Vec3 high, double slip_length) {
  const contact::Box box = {
      .center = {.x = 0.5 * (low.x + high.x), .y = 0.5 * (low.y + high.y), .z = 0.5 * (low.z + high.z)},
      .axes = kIdentity,
      .half_size = {.x = 0.5 * (high.x - low.x), .y = 0.5 * (high.y - low.y), .z = 0.5 * (high.z - low.z)},
  };
  const contact::Solid solid = contact::ToSolid(box, kNoMotion, 1);
  return {
      .shape = solid,
      .slip_length = slip_length,
      .is_free = false,
  };
}

constexpr contact::ClosedSides kAllClosed = {
    .left = true,
    .right = true,
    .front = true,
    .back = true,
    .bottom = true,
    .top = true,
};

// A world-axis cylinder along z of radius 0.375 at x 0.5, y 0.5 whose top cap is on the plane z 0.5, in a grid of 8 x 8
// x 6 cells of 1/8 m. `angular_velocity` is the cylinder's spin about its centre (rad/s).
HandSceneSettings BuildCylinderCapSettings(bool is_free, Vec3 angular_velocity) {
  const contact::Cylinder cylinder = {
      .center = {.x = 0.5, .y = 0.5, .z = 0.375},
      .axis = {.x = 0.0, .y = 0.0, .z = 1.0},
      .radius = 0.375,
      .half_height = 0.125,
  };
  const contact::SolidMotion motion = {.linear_velocity = {}, .angular_velocity = angular_velocity};
  return {
      .cell_counts = {8, 8, 6},
      .cell_width = 0.125,
      .closed_sides = kAllClosed,
      .domain_slip_length = 0.0,
      .solids = {{.shape = contact::ToSolid(cylinder, motion, 1), .slip_length = 0.0, .is_free = is_free}},
  };
}

// The named scenes built from hand settings (the grid, the solids and the liquid of HandSceneSettings), or nothing for
// a name that is not one of them.
std::optional<std::unique_ptr<EdgeRuleSceneData>> BuildNamedHandScene(std::string_view scene_name) {
  const double w = 0.125;
  if (scene_name == "boxes_seam") {
    // A: x 1/4 to 1/2, B: x 1/2 to 3/4, both with the top on z 1/2, touching on the line x 1/2, z 1/2.
    return BuildFromHandSettings({
        .cell_counts = {8, 4, 8},
        .cell_width = w,
        .closed_sides = kAllClosed,
        .solids = {
            BuildFixedBox({.x = 0.25, .y = 0.125, .z = 0.25}, {.x = 0.5, .y = 0.375, .z = 0.5}, 0.0),
            BuildFixedBox({.x = 0.5, .y = 0.125, .z = 0.375}, {.x = 0.75, .y = 0.375, .z = 0.5}, w),
        },
    });
  }
  if (scene_name == "boxes_overlap") {
    // A and B overlap in x 3/8 to 5/8, both with the top on z 1/2; B has the slip length w, A none.
    return BuildFromHandSettings({
        .cell_counts = {8, 4, 8},
        .cell_width = w,
        .closed_sides = kAllClosed,
        .solids = {
            BuildFixedBox({.x = 0.25, .y = 0.125, .z = 0.25}, {.x = 0.625, .y = 0.375, .z = 0.5}, 0.0),
            BuildFixedBox({.x = 0.375, .y = 0.125, .z = 0.375}, {.x = 0.75, .y = 0.375, .z = 0.5}, w),
        },
    });
  }
  if (scene_name == "box_border") {
    // A ends 1e-12 m short of the plane x 1/2 (inside the plane tolerance, so its plane is snapped onto it); B stands
    // beside it up to z 5/8, so the top face of A at z 1/2 is the only solid on the plane and Q is just beyond its
    // border.
    return BuildFromHandSettings({
        .cell_counts = {8, 4, 8},
        .cell_width = w,
        .closed_sides = kAllClosed,
        .solids = {
            BuildFixedBox({.x = 0.25, .y = 0.125, .z = 0.25}, {.x = 0.5 - 1e-12, .y = 0.375, .z = 0.5}, 0.0),
            BuildFixedBox({.x = 0.5, .y = 0.125, .z = 0.25}, {.x = 0.75, .y = 0.375, .z = 0.625}, w),
        },
    });
  }
  if (scene_name == "cylinder_cap_fixed") {
    return BuildFromHandSettings(BuildCylinderCapSettings(false, {}));
  }
  if (scene_name == "cylinder_cap_free") {
    return BuildFromHandSettings(BuildCylinderCapSettings(true, {.x = 0.3, .y = -0.2, .z = 0.5}));
  }
  if (scene_name == "air_face") {
    // Liquid below z 1/2 in a closed box of 4 x 4 x 10 cells of 0.1 m.
    return BuildFromHandSettings({
        .cell_counts = {4, 4, 10},
        .cell_width = 0.1,
        .closed_sides = kAllClosed,
        .solids = {},
        .liquid_height = 0.5,
    });
  }
  if (scene_name == "air_face_tie") {
    // Liquid below z 1/2 in a closed box of 4 x 4 x 6 cells of 0.1 m, and the x face on the plane x 0.2 in the z cell 3
    // a near material face: the pairs on that plane are missing a face, so the nearest pairs left are one cell to
    // each side, at one squared offset of 2.
    std::unique_ptr<EdgeRuleSceneData> data = BuildFromHandSettings({
        .cell_counts = {4, 4, 6},
        .cell_width = 0.1,
        .closed_sides = kAllClosed,
        .solids = {},
        .liquid_height = 0.5,
    });
    if (data != nullptr) {
      const grid::GridTables tables = data->Scene().staggered_grid.tables(RunOn::kCpu);
      data->near_face_places = {FindFaceAtCell(tables, Axis::kX, grid::SizeLevel{0}, {2, 1, 3})};
    }
    return data;
  }
  if (scene_name == "air_face_on_box") {
    // Liquid below z 1/2 in a box of 4 x 4 x 6 cells of 0.1 m, closed at the front, back, bottom and top and open at
    // both x ends (a closed x end beside the cell x 0 would make it solid, between the end and the box), on a fixed box
    // x 0.1 to 0.3, z 0 to 0.4 that spans the box in y: the liquid in the columns x 1 and 2 has no open connection
    // below it.
    return BuildFromHandSettings({
        .cell_counts = {4, 4, 6},
        .cell_width = 0.1,
        .closed_sides = {.left = false, .right = false, .front = true, .back = true, .bottom = true, .top = true},
        .solids = {BuildFixedBox({.x = 0.1, .y = 0.0, .z = 0.0}, {.x = 0.3, .y = 0.4, .z = 0.4}, 0.0)},
        .liquid_height = 0.5,
    });
  }
  if (scene_name == "air_film") {
    // A film of liquid 0.03 m deep on the floor of a closed box of 4 x 4 x 3 cells of 0.1 m: every cell with liquid
    // has its centre (0.05 m up) in air, so no cell of the scene has an equation.
    return BuildFromHandSettings({
        .cell_counts = {4, 4, 3},
        .cell_width = 0.1,
        .closed_sides = kAllClosed,
        .solids = {},
        .liquid_height = 0.03,
    });
  }
  if (scene_name == "one_layer_open") {
    // A box of 4 x 4 x 1 cells of 0.1 m full of liquid, closed only on the left (the domain box needs one closed side)
    // and open at the bottom and the top: no solid has a face there, and no cell has a neighbour above or below.
    return BuildFromHandSettings({
        .cell_counts = {4, 4, 1},
        .cell_width = 0.1,
        .closed_sides = {.left = true, .right = false, .front = false, .back = false, .bottom = false, .top = false},
        .solids = {},
    });
  }
  if (scene_name == "diagonal_liquid") {
    // A closed box of 4 x 4 x 8 cells of 0.1 m full of liquid, with a fixed box in the cell x 2, z 4 and another in the
    // cell x 1, z 5, both spanning y: around the edge x 0.2, z 0.5 only the cells x 1, z 4 and x 2, z 5 hold liquid.
    // The box is 8 cells high so that the cell x 2, z 5 does not touch the closed top, which would make it solid.
    return BuildFromHandSettings({
        .cell_counts = {4, 4, 8},
        .cell_width = 0.1,
        .closed_sides = kAllClosed,
        .solids = {
            BuildFixedBox({.x = 0.2, .y = 0.0, .z = 0.4}, {.x = 0.3, .y = 0.4, .z = 0.5}, 0.0),
            BuildFixedBox({.x = 0.1, .y = 0.0, .z = 0.5}, {.x = 0.2, .y = 0.4, .z = 0.6}, 0.0),
        },
    });
  }
  if (scene_name == "closed_side_layer") {
    // A stretched layer: 16 x 2 x 16 cells of 1/16 m, liquid below z 1/2, every side closed.
    return BuildFromHandSettings({
        .cell_counts = {16, 2, 16},
        .cell_width = 0.0625,
        .closed_sides = kAllClosed,
        .solids = {},
        .liquid_height = 0.5,
    });
  }
  if (scene_name == "fitted_box_off_plane") {
    // The plane x 0.4125 is 0.3 of a cell width above the cell plane x 3/8: the cells x 3 are crossed.
    return BuildFromHandSettings({
        .cell_counts = {8, 4, 8},
        .cell_width = w,
        .closed_sides = kAllClosed,
        .solids = {BuildFixedBox({.x = 0.4125, .y = 0.125, .z = 0.25}, {.x = 0.75, .y = 0.375, .z = 0.5}, 0.0)},
    });
  }
  return std::nullopt;
}

}  // namespace

std::unique_ptr<EdgeRuleSceneData> BuildNamedEdgeRuleScene(std::string_view scene_name) {
  if (scene_name == "channel_n4") {
    testing::ShearChannelSettings settings;
    settings.n = 4;
    return BuildFromViscousScene(settings);
  }
  if (scene_name == "channel_n4_base_slip") {
    testing::ShearChannelSettings settings;
    settings.n = 4;
    settings.base_slip_length = 0.25;
    return BuildFromViscousScene(settings);
  }
  if (scene_name == "channel_n4_top_speed") {
    testing::ShearChannelSettings settings;
    settings.n = 4;
    settings.top_speed = 1.0;
    return BuildFromViscousScene(settings);
  }
  if (scene_name == "block_size_change") {
    testing::LiquidBlockInAirSettings settings;
    settings.layout = testing::SceneLayout::kSizeChange;
    settings.n = 8;
    return BuildFromViscousScene(settings);
  }
  if (scene_name == "closed_box_n2") {
    return BuildFromViscousScene(testing::ClosedBoxSettings{.n = 2, .w = 0.1});
  }
  if (scene_name == "floating_cube") {
    return BuildFromViscousScene(
        testing::FloatingCubeSettings{
            .domain = {.x = 1.5, .y = 1.5, .z = 1.5},
            .w = 0.25,
            .cube = {.centre = {.x = 0.75, .y = 0.75, .z = 0.75}, .side = 0.5},
            .densities = {.liquid = 1000.0, .cube = 500.0},
        }
    );
  }
  if (scene_name == "near_layer_low" || scene_name == "near_layer_mid") {
    testing::LiquidBlockInAirSettings settings;
    settings.n = 8;
    std::unique_ptr<EdgeRuleSceneData> data = BuildFromViscousScene(settings);
    if (data != nullptr) {
      const bool is_low = scene_name == "near_layer_low";
      data->near_face_places = FindNearFacesInLayer(data->Scene(), is_low ? 0.25 : 0.5, is_low ? 0.375 : 0.625);
    }
    return data;
  }
  if (std::optional<std::unique_ptr<EdgeRuleSceneData>> hand_scene = BuildNamedHandScene(scene_name);
      hand_scene.has_value()) {
    return std::move(*hand_scene);
  }
  ADD_FAILURE() << "no scene named " << scene_name;
  return nullptr;
}

namespace {

// The faces of the pair the table names: the lower face at `lower_cell` and the upper face one cell further along the
// axis the pair differentiates along (the axis that is neither the edge's nor `derivative`).
std::array<grid::FacePlaceIndex, 2>
FindTabledReplacementFaces(const EdgeRuleScene& scene, const EdgeRuleCase& one_case, grid::CellCoord lower_cell) {
  const grid::GridTables tables = scene.staggered_grid.tables(RunOn::kCpu);
  const grid::SizeLevel size_level = grid::ToSizeLevel(one_case.edge.lowest_cell);
  const std::array<std::int32_t, 3> lower = {lower_cell.x, lower_cell.y, lower_cell.z};
  std::array<std::int32_t, 3> upper = lower;
  upper[static_cast<std::size_t>(ToIndex(FindThirdAxis(one_case.edge.edge_axis, one_case.derivative)))] += 1;
  return {
      FindFaceAtCell(tables, one_case.derivative, size_level, lower),
      FindFaceAtCell(tables, one_case.derivative, size_level, upper),
  };
}

bool ComputeAreSameFaces(
    const std::array<grid::FacePlaceIndex, 2>& first,
    const std::array<grid::FacePlaceIndex, 2>& second
) {
  return first[0].value == second[0].value && first[1].value == second[1].value;
}

// The tolerance of the table's numbers (relative, with a small absolute part), as in the table's header.
constexpr double kTableTolerance = 1e-14;

bool ComputeIsClose(double actual, double expected) {
  return std::abs(actual - expected) <= (kTableTolerance * std::abs(expected)) + 1e-15;
}

// Whether the answer is the table's.
bool ComputeIsAsTabled(
    const EdgeRuleScene& scene,
    const EdgeRuleCase& one_case,
    const std::expected<EdgeRuleResult, ViscosityFailure>& answer
) {
  if (one_case.expected_status != ViscosityError::kNone) {
    return !answer.has_value() && answer.error().error == one_case.expected_status;
  }
  if (!answer.has_value()) {
    return false;
  }
  const EdgeRuleResult& expected = one_case.expected;
  const bool is_pair_tabled =
      answer->replacement_faces[0].value == grid::kNoIndex ? !one_case.replacement_lower_cell.has_value()
                                                           : one_case.replacement_lower_cell.has_value()
          && ComputeAreSameFaces(FindTabledReplacementFaces(scene, one_case, *one_case.replacement_lower_cell),
                                 answer->replacement_faces);
  return is_pair_tabled && answer->has_no_face_pair == expected.has_no_face_pair
      && answer->face_class == expected.face_class && answer->solid_index == expected.solid_index
      && ComputeIsClose(answer->stick_distance, expected.stick_distance)
      && ComputeIsClose(answer->coefficient, expected.coefficient)
      && ComputeIsClose(answer->velocity.x, expected.velocity.x)
      && ComputeIsClose(answer->velocity.y, expected.velocity.y)
      && ComputeIsClose(answer->velocity.z, expected.velocity.z);
}

}  // namespace

int ComputeOffTableCaseCount(
    const std::string& table_path,
    const std::vector<std::string_view>& scene_names,
    EdgeRuleVariant variant
) {
  const std::expected<std::vector<EdgeRuleCase>, std::string> loaded = ReadEdgeRuleCases(table_path);
  if (!loaded.has_value()) {
    ADD_FAILURE() << loaded.error();
    return -1;
  }
  const bool is_rule = !variant.class_from_face_inertia_alone && !variant.cylinder_cap_slides
      && !variant.nearest_solid_from_q && !variant.extent_without_tolerance && !variant.fail_on_no_pair;
  int off_table_count = 0;
  for (const std::string_view scene_name : scene_names) {
    const std::unique_ptr<EdgeRuleSceneData> data = BuildNamedEdgeRuleScene(scene_name);
    if (data == nullptr) {
      return -1;
    }
    const EdgeRuleScene scene = data->Scene();
    for (const EdgeRuleCase& one_case : *loaded) {
      if (one_case.scene_name != scene_name) {
        continue;
      }
      const std::expected<EdgeRuleResult, ViscosityFailure> answer =
          ComputeEdgeRuleResult(scene, one_case.edge, one_case.derivative, variant);
      const bool is_as_tabled = ComputeIsAsTabled(scene, one_case, answer);
      if (!is_as_tabled && is_rule) {
        ADD_FAILURE() << one_case.name << ": the table gives status " << static_cast<int>(one_case.expected_status)
                      << " solid " << one_case.expected.solid_index << " coefficient " << one_case.expected.coefficient
                      << " d " << one_case.expected.stick_distance << ", the reference gives " << ToText(answer);
      }
      off_table_count += is_as_tabled ? 0 : 1;
    }
  }
  return off_table_count;
}

}  // namespace fluidity::viscosity
