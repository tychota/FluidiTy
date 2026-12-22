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
struct WallFace {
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
std::vector<WallFace> FindDomainBoxFaces(const contact::Solid& solid) {
  std::vector<WallFace> faces;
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

std::vector<WallFace> FindFlatSolidFaces(const contact::Solid& solid) {
  std::vector<WallFace> faces;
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

std::vector<WallFace> FindPlateFaces(const contact::Solid& solid) {
  std::vector<WallFace> faces;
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

std::vector<WallFace> FindBoxFaces(const contact::Solid& solid) {
  std::vector<WallFace> faces;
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

std::vector<WallFace> FindCylinderCapFaces(const contact::Solid& solid) {
  std::vector<WallFace> faces;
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

std::vector<WallFace> FindWallFaces(const contact::Solid& solid) {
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
bool ComputeIsInsideExtent(const WallFace& face, Vec3 point_q, double widening) {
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
    for (const WallFace& face : FindWallFaces(scene.solids[index].shape)) {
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
       << result.velocity.y << " " << result.velocity.z;
  return text.str();
}

bool ComputeAreClose(double first, double second) {
  return std::abs(first - second) <= kResultRelativeTolerance * std::max(std::abs(first), std::abs(second))
      || std::abs(first - second) <= 1e-300;
}

bool ComputeAreResultsEqual(const EdgeRuleResult& first, const EdgeRuleResult& second) {
  return first.face_class == second.face_class && first.solid_index == second.solid_index
      && first.stick_distance == second.stick_distance && ComputeAreClose(first.coefficient, second.coefficient)
      && ComputeAreClose(first.velocity.x, second.velocity.x) && ComputeAreClose(first.velocity.y, second.velocity.y)
      && ComputeAreClose(first.velocity.z, second.velocity.z);
}

}  // namespace

FaceClass
ComputeFaceClass(const EdgeRuleScene& scene, grid::FacePlaceIndex face, double cell_width, EdgeRuleVariant variant) {
  if (face.value == grid::kNoIndex) {
    return FaceClass::kMissingNoPlace;
  }
  if (std::ranges::any_of(scene.near_face_places, [face](grid::FacePlaceIndex near) {
        return near.value == face.value;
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
  EdgeRuleResult result;
  for (std::size_t face_number = 0; face_number < 2; ++face_number) {
    result.face_class[face_number] = ComputeFaceClass(scene, pair->faces[face_number], pair->cell_width, variant);
  }
  const bool is_lower_read = ComputeIsRead(result.face_class[0]);
  const bool is_upper_read = ComputeIsRead(result.face_class[1]);
  if (is_lower_read == is_upper_read) {
    return result;  // Both read, or both missing (rule (b), left to the builder).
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
    return result;  // No wall on the plane: rule (b).
  }
  const EdgeRuleSolid& solid = scene.solids[static_cast<std::size_t>(solid_index)];
  const double slip_length = solid.is_free ? 0.0 : solid.slip_length;
  result.solid_index = solid_index;
  result.stick_distance = stick_distance;
  result.coefficient = ComputeStickCoefficient(sign, stick_distance, slip_length);
  result.velocity = contact::ComputeSolidVelocity(solid.shape, solid.shape.pose_at_step_start, pair->point_q);
  return result;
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

std::expected<void, std::string>
CheckEdgeRules(const EdgeRuleScene& scene, const std::function<EdgeRuleResult(RateEdge, Axis)>& build_result_of) {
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
      std::ostringstream where;
      where << "edge cell " << edge.lowest_cell.value << " along " << ToText(edge.edge_axis) << " corner "
            << edge.corner_number << " derivative of u_" << ToText(derivative);
      if (!expected.has_value()) {
        return std::unexpected(
            where.str() + ": the reference failed with error "
            + std::to_string(static_cast<int>(expected.error().error))
        );
      }
      const EdgeRuleResult built = build_result_of(edge, derivative);
      if (!ComputeAreResultsEqual(built, *expected)) {
        return std::unexpected(
            where.str() + ": build gives " + ToText(built) + "; reference gives " + ToText(*expected)
        );
      }
    }
  }
  return {};
}

bool ComputeAreSolidPlanesOffCellPlanes(const grid::GridFrame& frame, const contact::Solid& solid) {
  const std::vector<WallFace> faces = FindWallFaces(solid);
  if (faces.empty()) {
    ADD_FAILURE() << "the solid has no plane along the world axes";
    return false;
  }
  const double smallest_width = grid::ComputeCellWidth(frame, static_cast<grid::SizeLevel>(frame.size_level_count - 1));
  return std::ranges::any_of(faces, [&](const WallFace& face) {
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
  EdgeRuleSceneData::Owned& owned = *data.owned;
  owned.tables = owned.staggered_grid->tables(RunOn::kCpu);
  const std::size_t cell_place_count = std::size_t{owned.tables.block_count} * grid::kCellPlacesPerBlock;
  if (owned.checker == nullptr) {
    for (std::size_t place = 0; place < cell_place_count; ++place) {
      const grid::CellPlaceIndex cell{static_cast<std::uint32_t>(place)};
      if (grid::ComputeIsActiveCellPlace(owned.tables, cell)) {
        owned.cell_list.push_back(grid::ToCellId(owned.tables, cell));
      }
    }
    owned.own_checker = std::make_unique<grid::GeometricGrid>(owned.tables.frame, owned.cell_list);
    owned.checker = owned.own_checker.get();
  }
  if (owned.cell_viscosity.empty()) {
    // Every cell has a viscosity (design 06: every cell with filled volume has one, air surface cells included), so
    // the hand scenes and the random grids carry edge shear points wherever liquid is.
    owned.cell_viscosity.assign(cell_place_count, 1.0);
  }
  const std::size_t face_place_count = std::size_t{owned.tables.block_count} * grid::kFacePlacesPerBlock;
  owned.rate_point_geometry = std::make_unique<RatePointGeometry>(BuildRatePointGeometry(
      *owned.checker,
      owned.tables,
      std::span<const pressure::CellGeometry>(owned.geometry->cells->data(), cell_place_count),
      std::span<const pressure::FacePieceGeometry>(owned.geometry->face_pieces->data(), face_place_count),
      std::span<const pressure::CellEighthGeometry>(owned.geometry->cell_eighths->data(), cell_place_count),
      owned.cell_viscosity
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
  EdgeRuleSceneData::Owned& owned = *data.owned;
  const grid::StaggeredGrid& staggered_grid = *owned.staggered_grid;
  auto surface = pressure::BuildSurfaceFromFunction(staggered_grid, surface_function, surface_context, 0.0);
  if (!surface.has_value()) {
    return std::unexpected(pressure::ToPressureFailure(surface.error()));
  }
  owned.surface = std::move(*surface);
  auto solid = pressure::BuildSolidFromFunction(staggered_grid, ComputeSolidDistanceAt, nullptr, &solid_context);
  if (!solid.has_value()) {
    return std::unexpected(pressure::ToPressureFailure(solid.error()));
  }
  owned.solid = std::move(*solid);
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
  owned.held = std::move(*held);
  const pressure::LiquidSurfaceInputs surface_inputs = {
      .grid = &staggered_grid,
      .blocks = staggered_grid.all_blocks(),
      .distance_to_surface = owned.surface.distances(),
      .solids = owned.solid.coverage(),
      .step_start_time = 0.0,
      .step_duration = pressure::kEquationStepDuration,
      .has_viscous_ingredient = true,
      .step_try = pressure::kEquationStepTry,
  };
  const std::expected<pressure::GeometrySnapshot, pressure::PressureFailure> snapshot =
      pressure::FindLiquidSurface(surface_inputs, *owned.held.buffers);
  if (!snapshot.has_value()) {
    return std::unexpected(snapshot.error());
  }
  owned.snapshot = *snapshot;
  owned.geometry = &owned.snapshot;
  return {};
}

std::unexpected<pressure::PressureFailure> BuildPressureBadInput() {
  return std::unexpected(pressure::PressureFailure{.error = pressure::PressureError::kBadInput});
}

}  // namespace

std::unique_ptr<EdgeRuleSceneData> BuildEdgeRuleScene(const testing::ViscousScene& scene) {
  auto data = std::make_unique<EdgeRuleSceneData>();
  std::size_t record_count = scene.pressure_scene->arrays.free_solids.size();
  for (std::size_t index = 0; index < scene.solids.size(); ++index) {
    const bool is_free = scene.solids[index].reports_reaction && record_count > 0;
    record_count -= is_free ? 1 : 0;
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
        >> one_case.expected.velocity.x >> one_case.expected.velocity.y >> one_case.expected.velocity.z
    );
    const std::optional<Axis> edge_axis = ToAxisFromWord(edge_axis_word);
    const std::optional<Axis> derivative = ToAxisFromWord(derivative_word);
    const std::optional<std::size_t> class_low = FindWord(class_low_word, kClassWords);
    const std::optional<std::size_t> class_high = FindWord(class_high_word, kClassWords);
    if (!is_read || !edge_axis.has_value() || !derivative.has_value() || !class_low.has_value()
        || !class_high.has_value()) {
      return std::unexpected(path + ":" + std::to_string(line_number) + ": a field is missing or not understood");
    }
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
    // beside it up to z 5/8, so the top face of A at z 1/2 is the only wall on the plane and Q is just beyond its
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
  ADD_FAILURE() << "no scene named " << scene_name;
  return nullptr;
}

}  // namespace fluidity::viscosity
