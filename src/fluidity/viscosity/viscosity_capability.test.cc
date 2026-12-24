#include "fluidity/viscosity/viscosity_capability.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <vector>

#include "fluidity/base/mat3.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/viscosity/deformation_rate.h"
#include "fluidity/viscosity/viscosity_error.h"

namespace fluidity::viscosity {
namespace {

// ---- Each exclusion ------------------------------------------------------------------------------------------

ViscositySceneSummary BuildSummaryWithOnly(bool ViscositySceneSummary::* flag) {
  ViscositySceneSummary scene;
  scene.has_viscous_ingredient = true;
  scene.*flag = true;
  return scene;
}

// Checks that a scene with only this flag is rejected with the error, and that the failure holds nothing else.
void CheckRejectedWithOnly(bool ViscositySceneSummary::* flag, ViscosityError expected) {
  const auto result = CheckViscosityCanRun(BuildSummaryWithOnly(flag));
  ASSERT_FALSE(result.has_value());
  EXPECT_EQ(result.error().error, expected);
  EXPECT_EQ(result.error().cell_index.value, grid::kNoIndex);
  EXPECT_EQ(result.error().face_piece_index.value, grid::kNoIndex);
  EXPECT_EQ(result.error().magnitude, 0.0);
  EXPECT_EQ(result.error().limit, 0.0);
}

// One line per exclusion of 5.7 still in place, in the order of ViscosityError.
TEST(ViscosityCapability, EachExclusion_IsRejectedWithItsOwnError) {
  CheckRejectedWithOnly(
      &ViscositySceneSummary::has_solid_through_cells,
      ViscosityError::kSolidThroughCellsNotSupported
  );
  CheckRejectedWithOnly(
      &ViscositySceneSummary::has_size_change_at_surface_solid_or_viscosity_change,
      ViscosityError::kSizeChangeNotSupported
  );
  CheckRejectedWithOnly(
      &ViscositySceneSummary::has_thin_solid_in_viscous_liquid,
      ViscosityError::kThinSolidNotSupported
  );
}

// The inclined solid is lifted: its flag alone runs.
TEST(ViscosityCapability, InclinedSolid_Runs) {
  EXPECT_TRUE(CheckViscosityCanRun(BuildSummaryWithOnly(&ViscositySceneSummary::has_inclined_solid)).has_value());
}

TEST(ViscosityCapability, ExclusionErrors_AreInEnumOrder) {
  EXPECT_LT(ViscosityError::kSolidThroughCellsNotSupported, ViscosityError::kInclinedSolidNotSupported);
  EXPECT_LT(ViscosityError::kInclinedSolidNotSupported, ViscosityError::kSizeChangeNotSupported);
  EXPECT_LT(ViscosityError::kSizeChangeNotSupported, ViscosityError::kThinSolidNotSupported);
}

TEST(ViscosityCapability, SeveralExclusions_ReportsTheFirstInEnumOrder) {
  ViscositySceneSummary scene = BuildSummaryWithOnly(&ViscositySceneSummary::has_thin_solid_in_viscous_liquid);
  scene.has_size_change_at_surface_solid_or_viscosity_change = true;
  EXPECT_EQ(CheckViscosityCanRun(scene).error().error, ViscosityError::kSizeChangeNotSupported);
  // The lifted inclined solid changes nothing.
  scene.has_inclined_solid = true;
  EXPECT_EQ(CheckViscosityCanRun(scene).error().error, ViscosityError::kSizeChangeNotSupported);
  scene.has_solid_through_cells = true;
  EXPECT_EQ(CheckViscosityCanRun(scene).error().error, ViscosityError::kSolidThroughCellsNotSupported);
}

TEST(ViscosityCapability, NoFlagOrNoViscousIngredient_Runs) {
  ViscositySceneSummary scene;
  scene.has_viscous_ingredient = true;
  EXPECT_TRUE(CheckViscosityCanRun(scene).has_value());
  scene.has_viscous_ingredient = false;
  scene.has_solid_through_cells = true;
  scene.has_inclined_solid = true;
  scene.has_size_change_at_surface_solid_or_viscosity_change = true;
  scene.has_thin_solid_in_viscous_liquid = true;
  EXPECT_TRUE(CheckViscosityCanRun(scene).has_value());
}

// ---- The step's rule for the flags, written out --------------------------------------------------------------
//
// This is 5.7, "How the step fills the flags", on a hand scene. The step itself is a later module; nothing here is
// production code. Coordinates are world metres. A scene holds boxes of viscous cells, each a ViscousLiquidBox of
// cells of one width. The face planes of a box are at its low corner plus whole cell widths, so each box must start on
// the planes of its own width counted from the grid origin, as the boxes of a size level do (5.7 counts from the grid
// origin; the hand scenes carry no grid origin, so the low corner stands for it).

using Triple = std::array<double, 3>;
constexpr double kInfinity = std::numeric_limits<double>::infinity();

enum class Movement : std::uint8_t {
  kFixed,
  kDriven,
  kFree,
};

struct HandSolid {
  contact::Solid solid;
  Movement movement = Movement::kFixed;
};

// Cells of viscous liquid: the box from low_corner to high_corner, in cells of cell_width.
struct ViscousLiquidBox {
  Triple low_corner;
  Triple high_corner;
  double cell_width;
};

struct HandScene {
  std::vector<HandSolid> solids;
  std::vector<ViscousLiquidBox> liquid_boxes;
  bool has_viscous_ingredient = true;
  bool size_change_is_touched = false;  // Given by the scene: it needs cell sizes that this hand scene lacks.
};

Vec3 ToVec3(const Triple& triple) {
  return {.x = triple[0], .y = triple[1], .z = triple[2]};
}

Triple ToTriple(Vec3 vector) {
  return {vector.x, vector.y, vector.z};
}

// Column column_index of the matrix: the solid's own axis in world.
Triple ComputeOwnAxis(Mat3 matrix, int column_index) {
  switch (column_index) {
    case 0:
      return {matrix.xx, matrix.yx, matrix.zx};
    case 1:
      return {matrix.xy, matrix.yy, matrix.zy};
    default:
      return {matrix.xz, matrix.yz, matrix.zz};
  }
}

// The world axis (0, 1, 2) that an own axis lies along, or -1 when it is not a world axis (up to its sign).
int ComputeWorldAxis(Triple own_axis) {
  constexpr double kAlignedTolerance = 1.0e-12;
  for (int world_axis = 0; world_axis < 3; ++world_axis) {
    if (std::abs(std::abs(own_axis[static_cast<std::size_t>(world_axis)]) - 1.0) <= kAlignedTolerance) {
      return world_axis;
    }
  }
  return -1;
}

bool ComputeAxesAreQuarterTurns(const contact::Solid& solid) {
  for (int own_index = 0; own_index < 3; ++own_index) {
    if (ComputeWorldAxis(ComputeOwnAxis(solid.pose_at_step_start.axes, own_index)) < 0) {
      return false;
    }
  }
  return true;
}

bool ComputeIsRound(const contact::Solid& solid) {
  return solid.shape == contact::SolidShape::kSphere || solid.shape == contact::SolidShape::kCylinder;
}

// Half the size of the solid's bounding box along each world axis, for the shapes of finite size.
Triple ComputeWorldHalfExtent(const contact::Solid& solid) {
  const Triple half_size = ToTriple(solid.half_size);
  if (solid.shape == contact::SolidShape::kSphere) {
    return {half_size[0], half_size[0], half_size[0]};
  }
  Triple half_extent{0, 0, 0};
  if (solid.shape == contact::SolidShape::kCylinder) {
    // The round part reaches half_size[0] across the axis, the length half_size[2] along it.
    const Triple axis = ComputeOwnAxis(solid.pose_at_step_start.axes, 2);
    for (std::size_t world_axis = 0; world_axis < 3; ++world_axis) {
      half_extent[world_axis] = half_size[2] * std::abs(axis[world_axis])
          + half_size[0] * std::sqrt(std::max(0.0, 1.0 - axis[world_axis] * axis[world_axis]));
    }
    return half_extent;
  }
  for (int own_index = 0; own_index < 3; ++own_index) {
    const Triple own_axis = ComputeOwnAxis(solid.pose_at_step_start.axes, own_index);
    for (std::size_t world_axis = 0; world_axis < 3; ++world_axis) {
      half_extent[world_axis] += std::abs(own_axis[world_axis]) * half_size[static_cast<std::size_t>(own_index)];
    }
  }
  return half_extent;
}

// A plane of a solid whose axes are world axes: its world axis, its position and the extent of the face along the
// other two axes (infinite for a plane or plate).
struct SolidPlane {
  int axis = 0;
  double position = 0;
  Triple lateral_low{-kInfinity, -kInfinity, -kInfinity};
  Triple lateral_high{kInfinity, kInfinity, kInfinity};
};

std::vector<SolidPlane> ComputePlanes(const contact::Solid& solid) {
  std::vector<SolidPlane> planes;
  if (!ComputeAxesAreQuarterTurns(solid)) {
    return planes;
  }
  const Triple origin = ToTriple(solid.pose_at_step_start.origin);
  const Triple half_size = ToTriple(solid.half_size);
  const int normal_axis = ComputeWorldAxis(ComputeOwnAxis(solid.pose_at_step_start.axes, 2));
  const auto normal_index = static_cast<std::size_t>(normal_axis);
  if (solid.shape == contact::SolidShape::kFlatSolid) {
    planes.push_back({.axis = normal_axis, .position = origin[normal_index]});
  } else if (solid.shape == contact::SolidShape::kPlate) {
    planes.push_back({.axis = normal_axis, .position = origin[normal_index] - half_size[2]});
    planes.push_back({.axis = normal_axis, .position = origin[normal_index] + half_size[2]});
  } else if (solid.shape == contact::SolidShape::kBox || solid.shape == contact::SolidShape::kDomainBox) {
    const Triple half_extent = ComputeWorldHalfExtent(solid);
    const std::array<bool, 6> side_is_solid = {
        solid.closed.left,
        solid.closed.right,
        solid.closed.front,
        solid.closed.back,
        solid.closed.bottom,
        solid.closed.top,
    };
    for (int own_index = 0; own_index < 3; ++own_index) {
      const int world_axis = ComputeWorldAxis(ComputeOwnAxis(solid.pose_at_step_start.axes, own_index));
      const auto world_index = static_cast<std::size_t>(world_axis);
      for (int end = 0; end < 2; ++end) {
        const bool is_domain_box = solid.shape == contact::SolidShape::kDomainBox;
        const int side_number = own_index * 2 + end;
        if (is_domain_box && !side_is_solid[static_cast<std::size_t>(side_number)]) {
          continue;
        }
        SolidPlane plane{.axis = world_axis};
        plane.position = origin[world_index] + (end == 0 ? -1.0 : 1.0) * half_size[static_cast<std::size_t>(own_index)];
        for (std::size_t other = 0; other < 3; ++other) {
          plane.lateral_low[other] = origin[other] - half_extent[other];
          plane.lateral_high[other] = origin[other] + half_extent[other];
        }
        planes.push_back(plane);
      }
    }
  }
  return planes;
}

// The boxes of viscous cells that the plane touches: its position is within kSolidPlaneTolerance x cell_width of the
// box's extent along its axis, and its face overlaps the box with a positive area along the other two axes (a face that
// only meets the box along an edge does not touch it).
std::vector<const ViscousLiquidBox*> FindLiquidBoxesTouchedBy(const SolidPlane& plane, const HandScene& scene) {
  std::vector<const ViscousLiquidBox*> touched;
  const auto axis_index = static_cast<std::size_t>(plane.axis);
  for (const ViscousLiquidBox& liquid_box : scene.liquid_boxes) {
    const double slack = kSolidPlaneTolerance * liquid_box.cell_width;
    bool is_touched = plane.position >= liquid_box.low_corner[axis_index] - slack
        && plane.position <= liquid_box.high_corner[axis_index] + slack;
    for (std::size_t other = 0; other < 3; ++other) {
      if (other != axis_index) {
        is_touched = is_touched && plane.lateral_low[other] < liquid_box.high_corner[other]
            && plane.lateral_high[other] > liquid_box.low_corner[other];
      }
    }
    if (is_touched) {
      touched.push_back(&liquid_box);
    }
  }
  return touched;
}

// true when the plane is off the face planes of the box's cells: t = (p - o) / w has |t - round(t)| > tolerance.
bool ComputePlaneIsOffCellPlanes(const SolidPlane& plane, const ViscousLiquidBox& liquid_box) {
  const double cells_from_origin =
      (plane.position - liquid_box.low_corner[static_cast<std::size_t>(plane.axis)]) / liquid_box.cell_width;
  return std::abs(cells_from_origin - std::round(cells_from_origin)) > kSolidPlaneTolerance;
}

// true when the plane of a flat solid, or a plate with the given reach on each side of it, meets the box.
bool ComputePlaneMeetsLiquidBox(const contact::Solid& solid, double reach, const ViscousLiquidBox& liquid_box) {
  const Triple origin = ToTriple(solid.pose_at_step_start.origin);
  const Triple normal = ComputeOwnAxis(solid.pose_at_step_start.axes, 2);
  double lowest = kInfinity;
  double highest = -kInfinity;
  for (std::size_t corner = 0; corner < 8; ++corner) {
    double distance = 0;
    for (std::size_t axis = 0; axis < 3; ++axis) {
      const bool is_high = ((corner >> axis) % 2) != 0;
      const double coordinate = is_high ? liquid_box.high_corner[axis] : liquid_box.low_corner[axis];
      distance += (coordinate - origin[axis]) * normal[axis];
    }
    lowest = std::min(lowest, distance);
    highest = std::max(highest, distance);
  }
  return lowest <= reach && highest >= -reach;
}

// true when the bounding box of the solid meets the box, closed, with the slack kSolidPlaneTolerance x cell_width
// that the plane test uses.
bool ComputeBoundsMeetLiquidBox(const contact::Solid& solid, const ViscousLiquidBox& liquid_box) {
  const double slack = kSolidPlaneTolerance * liquid_box.cell_width;
  const Triple origin = ToTriple(solid.pose_at_step_start.origin);
  const Triple half_extent = ComputeWorldHalfExtent(solid);
  bool overlaps = true;
  for (std::size_t axis = 0; axis < 3; ++axis) {
    overlaps = overlaps && origin[axis] - half_extent[axis] <= liquid_box.high_corner[axis] + slack
        && origin[axis] + half_extent[axis] >= liquid_box.low_corner[axis] - slack;
  }
  return overlaps;
}

// true when the solid touches the box of viscous cells. A box, sphere or cylinder is tested by its bounding box: exact
// for an aligned box, a superset for a round or turned solid (the step uses the cells that the surface reaches). The
// hand scenes keep such solids well inside or well outside the liquid.
bool ComputeSolidTouchesLiquidBox(const contact::Solid& solid, const ViscousLiquidBox& liquid_box) {
  if (solid.shape == contact::SolidShape::kPlate) {
    return ComputePlaneMeetsLiquidBox(solid, solid.half_size.z, liquid_box);
  }
  if (solid.shape == contact::SolidShape::kFlatSolid) {
    return ComputePlaneMeetsLiquidBox(solid, 0.0, liquid_box);
  }
  return ComputeBoundsMeetLiquidBox(solid, liquid_box);
}

// true when the solid touches a cell of viscous liquid. A domain box always does.
bool ComputeSolidTouchesViscousLiquid(const contact::Solid& solid, const HandScene& scene) {
  if (solid.shape == contact::SolidShape::kDomainBox) {
    return true;
  }
  return std::ranges::any_of(scene.liquid_boxes, [&solid](const ViscousLiquidBox& liquid_box) {
    return ComputeSolidTouchesLiquidBox(solid, liquid_box);
  });
}

// The smallest cell width among the boxes that the solid touches (infinite when it touches none).
double ComputeSmallestTouchedCellWidth(const contact::Solid& solid, const HandScene& scene) {
  double smallest_width = kInfinity;
  for (const ViscousLiquidBox& liquid_box : scene.liquid_boxes) {
    if (ComputeSolidTouchesLiquidBox(solid, liquid_box)) {
      smallest_width = std::min(smallest_width, liquid_box.cell_width);
    }
  }
  return smallest_width;
}

bool ComputeSolidIsInclined(const HandSolid& hand_solid, const HandScene& scene) {
  const contact::Solid& solid = hand_solid.solid;
  if (solid.shape == contact::SolidShape::kDomainBox || !ComputeSolidTouchesViscousLiquid(solid, scene)) {
    return false;
  }
  return hand_solid.movement == Movement::kFree || ComputeIsRound(solid) || !ComputeAxesAreQuarterTurns(solid);
}

bool ComputeHasInclinedSolid(const HandScene& scene) {
  return std::ranges::any_of(scene.solids, [&scene](const HandSolid& hand_solid) {
    return ComputeSolidIsInclined(hand_solid, scene);
  });
}

// true when a plane of the solid touches a box and is off the box's cell planes, or moves along its normal.
bool ComputeAnyPlaneLeavesCellPlanes(const HandSolid& hand_solid, const HandScene& scene) {
  const contact::Solid& solid = hand_solid.solid;
  const bool is_driven = hand_solid.movement == Movement::kDriven;
  const Triple linear_velocity = ToTriple(solid.motion.linear_velocity);
  for (const SolidPlane& plane : ComputePlanes(solid)) {
    const bool moves_along_normal = is_driven && linear_velocity[static_cast<std::size_t>(plane.axis)] != 0;
    for (const ViscousLiquidBox* liquid_box : FindLiquidBoxesTouchedBy(plane, scene)) {
      if (ComputePlaneIsOffCellPlanes(plane, *liquid_box) || moves_along_normal) {
        return true;
      }
    }
  }
  return false;
}

bool ComputeSolidIsThroughCells(const HandSolid& hand_solid, const HandScene& scene) {
  const contact::Solid& solid = hand_solid.solid;
  if (hand_solid.movement == Movement::kFree || !ComputeSolidTouchesViscousLiquid(solid, scene)) {
    return false;
  }
  const bool is_driven = hand_solid.movement == Movement::kDriven;
  if (ComputeIsRound(solid)) {
    // A round driven solid touching viscous liquid always counts, whatever its motion: it has no plane on the cell
    // planes (5.7).
    return is_driven;
  }
  if (!ComputeAxesAreQuarterTurns(solid)) {
    return false;
  }
  // A spin about the normal of a plate or flat solid leaves its shape unchanged, so it is not a turn.
  const bool turns = math::Length(contact::ComputeShapeTurningAngularVelocity(solid)) != 0.0;
  if (is_driven && turns) {
    return true;  // It turns, so it leaves the face planes within the step.
  }
  return ComputeAnyPlaneLeavesCellPlanes(hand_solid, scene);
}

bool ComputeHasSolidThroughCells(const HandScene& scene) {
  return std::ranges::any_of(scene.solids, [&scene](const HandSolid& hand_solid) {
    return ComputeSolidIsThroughCells(hand_solid, scene);
  });
}

// The box of viscous cells that holds the point, or null.
const ViscousLiquidBox* FindLiquidBoxHolding(const Triple& point, const HandScene& scene) {
  for (const ViscousLiquidBox& liquid_box : scene.liquid_boxes) {
    bool is_inside = true;
    for (std::size_t axis = 0; axis < 3; ++axis) {
      is_inside = is_inside && point[axis] >= liquid_box.low_corner[axis] && point[axis] < liquid_box.high_corner[axis];
    }
    if (is_inside) {
      return &liquid_box;
    }
  }
  return nullptr;
}

bool ComputeHasThinSolidInViscousLiquid(const HandScene& scene) {
  for (const HandSolid& hand_solid : scene.solids) {
    const contact::Solid& solid = hand_solid.solid;
    const bool is_plate_or_box = solid.shape == contact::SolidShape::kPlate || solid.shape == contact::SolidShape::kBox;
    if (!is_plate_or_box || !ComputeSolidTouchesViscousLiquid(solid, scene)) {
      continue;
    }
    const Triple origin = ToTriple(solid.pose_at_step_start.origin);
    const Triple half_size = ToTriple(solid.half_size);
    const int first_own_index = solid.shape == contact::SolidShape::kPlate ? 2 : 0;
    for (int own_index = first_own_index; own_index < 3; ++own_index) {
      const Triple own_axis = ComputeOwnAxis(solid.pose_at_step_start.axes, own_index);
      // Probe points 0.1 w beyond each face, at the centre of the face along the other axes, with w the smallest cell
      // width among the boxes the solid touches. A limit of this hand rule: liquid on both sides that is away from the
      // face centre is not seen.
      const double probe_distance =
          half_size[static_cast<std::size_t>(own_index)] + 0.1 * ComputeSmallestTouchedCellWidth(solid, scene);
      Triple low_probe = origin;
      Triple high_probe = origin;
      for (std::size_t axis = 0; axis < 3; ++axis) {
        low_probe[axis] -= probe_distance * own_axis[axis];
        high_probe[axis] += probe_distance * own_axis[axis];
      }
      const ViscousLiquidBox* low_liquid_box = FindLiquidBoxHolding(low_probe, scene);
      const ViscousLiquidBox* high_liquid_box = FindLiquidBoxHolding(high_probe, scene);
      if (low_liquid_box == nullptr || high_liquid_box == nullptr) {
        continue;
      }
      const double thickness = 2.0 * half_size[static_cast<std::size_t>(own_index)];
      if (thickness < low_liquid_box->cell_width || thickness < high_liquid_box->cell_width) {
        return true;
      }
    }
  }
  return false;
}

ViscositySceneSummary BuildSummary(const HandScene& scene) {
  return {
      .has_viscous_ingredient = scene.has_viscous_ingredient,
      .has_solid_through_cells = ComputeHasSolidThroughCells(scene),
      .has_inclined_solid = ComputeHasInclinedSolid(scene),
      .has_size_change_at_surface_solid_or_viscosity_change = scene.size_change_is_touched,
      .has_thin_solid_in_viscous_liquid = ComputeHasThinSolidInViscousLiquid(scene),
  };
}

// ---- The scenes -----------------------------------------------------------------------------------------------

constexpr double kCell = 0.25;  // m. A binary number, so the cell planes are exact.

contact::Solid BuildBox(Triple center, Mat3 axes, Triple half_size) {
  contact::Solid solid;
  solid.shape = contact::SolidShape::kBox;
  solid.solid_id = 1;
  solid.pose_at_step_start = {.origin = ToVec3(center), .axes = axes};
  solid.half_size = ToVec3(half_size);
  return solid;
}

contact::Solid BuildSphere(Triple center, double radius) {
  contact::Solid solid;
  solid.shape = contact::SolidShape::kSphere;
  solid.solid_id = 1;
  solid.pose_at_step_start = {.origin = ToVec3(center), .axes = kIdentity};
  solid.half_size = ToVec3({radius, radius, radius});
  return solid;
}

// A plate with its normal along Z, unbounded sideways.
contact::Solid BuildPlate(Triple center, double half_thickness) {
  contact::Solid solid;
  solid.shape = contact::SolidShape::kPlate;
  solid.solid_id = 1;
  solid.pose_at_step_start = {.origin = ToVec3(center), .axes = kIdentity};
  solid.half_size = ToVec3({0, 0, half_thickness});
  return solid;
}

// A flat solid with its surface at z = height, solid below.
contact::Solid BuildFlatSolid(double height) {
  contact::Solid solid;
  solid.shape = contact::SolidShape::kFlatSolid;
  solid.solid_id = 1;
  solid.pose_at_step_start = {.origin = ToVec3({0, 0, height}), .axes = kIdentity};
  return solid;
}

// Viscous liquid in [0, 2] m on each axis, in cells of kCell.
HandScene BuildSceneInCube() {
  HandScene scene;
  scene.liquid_boxes = {{.low_corner = {0, 0, 0}, .high_corner = {2, 2, 2}, .cell_width = kCell}};
  return scene;
}

// A fixed box of half size 0.5 m centred at (1 + shift, 1, 1) m: its x planes are at 0.5 and 1.5 m, plus shift.
HandScene BuildSceneWithBoxShiftedAlongX(double shift) {
  HandScene scene = BuildSceneInCube();
  scene.solids.push_back(
      {.solid = BuildBox({1.0 + shift, 1, 1}, kIdentity, {0.5, 0.5, 0.5}), .movement = Movement::kFixed}
  );
  return scene;
}

// The box of half size 0.5 m centred at (1, 1, 1) m, with viscous liquid only above its top plane z = 1.5 m, so
// that its top is the one plane that touches liquid.
HandScene BuildSceneWithBoxBelowLiquid(Triple linear_velocity) {
  HandScene scene;
  scene.liquid_boxes = {{.low_corner = {0, 0, 1.5}, .high_corner = {2, 2, 2}, .cell_width = kCell}};
  contact::Solid box = BuildBox({1, 1, 1}, kIdentity, {0.5, 0.5, 0.5});
  box.motion.linear_velocity = ToVec3(linear_velocity);
  scene.solids.push_back({.solid = box, .movement = Movement::kDriven});
  return scene;
}

TEST(ViscositySceneSummary, FlagsOfSection5_7_InclinedSolid) {
  // A free box at rest: it may turn, so it counts.
  HandScene free_box = BuildSceneInCube();
  free_box.solids.push_back({.solid = BuildBox({1, 1, 1}, kIdentity, {0.3, 0.3, 0.3}), .movement = Movement::kFree});
  EXPECT_TRUE(BuildSummary(free_box).has_inclined_solid);

  // A sphere.
  HandScene sphere = BuildSceneInCube();
  sphere.solids.push_back({.solid = BuildSphere({1, 1, 1}, 0.3), .movement = Movement::kFixed});
  EXPECT_TRUE(BuildSummary(sphere).has_inclined_solid);

  // An axis-aligned driven box.
  HandScene driven_box = BuildSceneInCube();
  contact::Solid box = BuildBox({1, 1, 1}, kIdentity, {0.3, 0.3, 0.3});
  box.motion.linear_velocity = ToVec3({1, 0, 0});
  driven_box.solids.push_back({.solid = box, .movement = Movement::kDriven});
  EXPECT_FALSE(BuildSummary(driven_box).has_inclined_solid);

  // A box turned 30 degrees about Y and driven.
  HandScene turned_box = BuildSceneInCube();
  const Mat3 turn = math::Rotation(ToVec3({0, std::numbers::pi / 6, 0}));
  turned_box.solids.push_back({.solid = BuildBox({1, 1, 1}, turn, {0.3, 0.3, 0.3}), .movement = Movement::kDriven});
  EXPECT_TRUE(BuildSummary(turned_box).has_inclined_solid);

  // A box that is a quarter turn about Z is still aligned.
  HandScene quarter_box = BuildSceneInCube();
  const Mat3 quarter_turn = {.xx = 0, .xy = -1, .xz = 0, .yx = 1, .yy = 0, .yz = 0, .zx = 0, .zy = 0, .zz = 1};
  quarter_box.solids.push_back(
      {.solid = BuildBox({1, 1, 1}, quarter_turn, {0.3, 0.2, 0.1}), .movement = Movement::kFixed}
  );
  EXPECT_FALSE(BuildSummary(quarter_box).has_inclined_solid);

  // A free solid away from the liquid does not touch it.
  HandScene far_free_box = BuildSceneInCube();
  far_free_box.solids.push_back(
      {.solid = BuildBox({5, 5, 5}, kIdentity, {0.3, 0.3, 0.3}), .movement = Movement::kFree}
  );
  EXPECT_FALSE(BuildSummary(far_free_box).has_inclined_solid);
}

TEST(ViscositySceneSummary, FlagsOfSection5_7_SolidThroughCells) {
  // A fixed box with a plane 0.3 w off the cell planes: through cells.
  EXPECT_TRUE(BuildSummary(BuildSceneWithBoxShiftedAlongX(0.3 * kCell)).has_solid_through_cells);
  // The same 0.5 x kSolidPlaneTolerance x w off: on the planes.
  EXPECT_FALSE(
      BuildSummary(BuildSceneWithBoxShiftedAlongX(0.5 * kSolidPlaneTolerance * kCell)).has_solid_through_cells
  );
  // The same 2 x kSolidPlaneTolerance x w off: off the planes.
  EXPECT_TRUE(BuildSummary(BuildSceneWithBoxShiftedAlongX(2.0 * kSolidPlaneTolerance * kCell)).has_solid_through_cells);

  // A plane at 0.1 m with w 0.005 m is on the planes (here (0.1 - 0) / 0.005 is exactly 20); 2 x kSolidPlaneTolerance
  // x w off is not.
  constexpr double kSmallCell = 0.005;
  HandScene plane_in_small_cells;
  plane_in_small_cells.liquid_boxes = {
      {.low_corner = {0, 0, 0}, .high_corner = {0.5, 0.5, 0.5}, .cell_width = kSmallCell},
  };
  plane_in_small_cells.solids.push_back({.solid = BuildFlatSolid(0.1), .movement = Movement::kFixed});
  EXPECT_FALSE(BuildSummary(plane_in_small_cells).has_solid_through_cells);
  plane_in_small_cells.solids.front().solid = BuildFlatSolid(0.1 + 2.0 * kSolidPlaneTolerance * kSmallCell);
  EXPECT_TRUE(BuildSummary(plane_in_small_cells).has_solid_through_cells);
  // The same plane for cells that start at 0.03 m: (0.1 - 0.03) / 0.005 is 14 plus a round-off of about 2e-15, so
  // only the tolerance keeps it on the planes.
  HandScene plane_in_shifted_cells;
  plane_in_shifted_cells.liquid_boxes = {
      {.low_corner = {0.03, 0.03, 0.03}, .high_corner = {0.53, 0.53, 0.53}, .cell_width = kSmallCell},
  };
  plane_in_shifted_cells.solids.push_back({.solid = BuildFlatSolid(0.1), .movement = Movement::kFixed});
  EXPECT_FALSE(BuildSummary(plane_in_shifted_cells).has_solid_through_cells);

  // An axis-aligned driven box moving along its plane, and one moving along its normal.
  EXPECT_FALSE(BuildSummary(BuildSceneWithBoxBelowLiquid({1, 0, 0})).has_solid_through_cells);
  EXPECT_TRUE(BuildSummary(BuildSceneWithBoxBelowLiquid({0, 0, 1})).has_solid_through_cells);

  // A driven box that turns leaves the planes.
  HandScene turning = BuildSceneWithBoxBelowLiquid({1, 0, 0});
  turning.solids.front().solid.motion.angular_velocity = ToVec3({0, 0, 1});
  EXPECT_TRUE(BuildSummary(turning).has_solid_through_cells);

  // A plate on the cell planes (z = 0.75 and 1.25 m) that spins about its normal does not turn: it keeps its shape.
  // Spinning about an axis along its face, it turns.
  HandScene spinning_plate = BuildSceneInCube();
  spinning_plate.solids.push_back({.solid = BuildPlate({1, 1, 1}, 2.0 * kCell), .movement = Movement::kDriven});
  spinning_plate.solids.front().solid.motion.angular_velocity = ToVec3({0, 0, 1});
  EXPECT_FALSE(BuildSummary(spinning_plate).has_solid_through_cells);
  spinning_plate.solids.front().solid.motion.angular_velocity = ToVec3({1, 0, 0});
  EXPECT_TRUE(BuildSummary(spinning_plate).has_solid_through_cells);

  // A round driven solid touching viscous liquid counts; a round fixed solid does not set this flag.
  HandScene round_solid = BuildSceneInCube();
  round_solid.solids.push_back({.solid = BuildSphere({1, 1, 1}, 0.3), .movement = Movement::kDriven});
  EXPECT_TRUE(BuildSummary(round_solid).has_solid_through_cells);
  round_solid.solids.front().movement = Movement::kFixed;
  EXPECT_FALSE(BuildSummary(round_solid).has_solid_through_cells);
  // A round driven solid far from the liquid touches none of it: no flag.
  HandScene far_round_solid = BuildSceneInCube();
  far_round_solid.solids.push_back({.solid = BuildSphere({5, 5, 5}, 0.3), .movement = Movement::kDriven});
  EXPECT_FALSE(BuildSummary(far_round_solid).has_solid_through_cells);

  // A free box sets only has_inclined_solid.
  HandScene free_box = BuildSceneWithBoxShiftedAlongX(0.3 * kCell);
  free_box.solids.front().movement = Movement::kFree;
  EXPECT_FALSE(BuildSummary(free_box).has_solid_through_cells);
}

TEST(ViscositySceneSummary, FlagsOfSection5_7_PlaneIsTestedAgainstTheCellsItTouches) {
  // Small cells of 0.25 m below z = 1 m and big cells of 0.5 m above. A plane at z = 1.25 m is on the planes of the
  // small cells and off those of the big cells that it touches. Testing it against the smallest width alone passes it.
  HandScene scene;
  scene.liquid_boxes = {
      {.low_corner = {0, 0, 0}, .high_corner = {2, 2, 1}, .cell_width = 0.25},
      {.low_corner = {0, 0, 1}, .high_corner = {2, 2, 2}, .cell_width = 0.5},
  };
  scene.solids.push_back({.solid = BuildFlatSolid(1.25), .movement = Movement::kFixed});
  EXPECT_TRUE(BuildSummary(scene).has_solid_through_cells);
  // At z = 1.5 m it is on the planes of the cells it touches.
  scene.solids.front().solid = BuildFlatSolid(1.5);
  EXPECT_FALSE(BuildSummary(scene).has_solid_through_cells);
  // At z = 0.75 m it touches only the small cells, and is on their planes, though off the planes of the big cells.
  scene.solids.front().solid = BuildFlatSolid(0.75);
  EXPECT_FALSE(BuildSummary(scene).has_solid_through_cells);
}

TEST(ViscositySceneSummary, FlagsOfSection5_7_DomainBoxClosedSides) {
  contact::Solid domain;
  domain.shape = contact::SolidShape::kDomainBox;
  domain.solid_id = 1;
  domain.pose_at_step_start = {.origin = ToVec3({1, 1, 1}), .axes = kIdentity};
  domain.half_size = ToVec3({0.75, 0.75, 0.75});
  HandScene scene = BuildSceneInCube();
  scene.solids.push_back({.solid = domain, .movement = Movement::kFixed});
  EXPECT_FALSE(BuildSummary(scene).has_solid_through_cells);
  EXPECT_FALSE(BuildSummary(scene).has_inclined_solid);
  // The closed x sides at 0.3 w off the cell planes.
  scene.solids.front().solid.half_size.x = 0.75 + 0.3 * kCell;
  EXPECT_TRUE(BuildSummary(scene).has_solid_through_cells);
  // The same two sides open: they are not a solid.
  scene.solids.front().solid.closed.right = false;
  scene.solids.front().solid.closed.left = false;
  EXPECT_FALSE(BuildSummary(scene).has_solid_through_cells);
}

TEST(ViscositySceneSummary, FlagsOfSection5_7_ThinSolid) {
  // A plate 0.5 w thick with viscous liquid on both sides.
  HandScene thin = BuildSceneInCube();
  thin.solids.push_back({.solid = BuildPlate({1, 1, 1}, 0.25 * kCell), .movement = Movement::kFixed});
  EXPECT_TRUE(BuildSummary(thin).has_thin_solid_in_viscous_liquid);

  // The same 1.5 w thick.
  HandScene thick = BuildSceneInCube();
  thick.solids.push_back({.solid = BuildPlate({1, 1, 1}, 0.75 * kCell), .movement = Movement::kFixed});
  EXPECT_FALSE(BuildSummary(thick).has_thin_solid_in_viscous_liquid);

  // The same 0.5 w thick with liquid on one side: the liquid ends at the plate's middle plane z = 1 m.
  HandScene one_side;
  one_side.liquid_boxes = {{.low_corner = {0, 0, 0}, .high_corner = {2, 2, 1}, .cell_width = kCell}};
  one_side.solids.push_back({.solid = BuildPlate({1, 1, 1}, 0.25 * kCell), .movement = Movement::kFixed});
  EXPECT_FALSE(BuildSummary(one_side).has_thin_solid_in_viscous_liquid);

  // A box 0.5 w thick along X is thin; a box 2 w along every axis is not; a driven or free one counts as well.
  HandScene thin_box = BuildSceneInCube();
  thin_box.solids.push_back(
      {.solid = BuildBox({1, 1, 1}, kIdentity, {0.25 * kCell, 0.5, 0.5}), .movement = Movement::kDriven}
  );
  EXPECT_TRUE(BuildSummary(thin_box).has_thin_solid_in_viscous_liquid);
  thin_box.solids.front().movement = Movement::kFree;
  EXPECT_TRUE(BuildSummary(thin_box).has_thin_solid_in_viscous_liquid);
  HandScene thick_box = BuildSceneInCube();
  thick_box.solids.push_back(
      {.solid = BuildBox({1, 1, 1}, kIdentity, {kCell, kCell, kCell}), .movement = Movement::kFixed}
  );
  EXPECT_FALSE(BuildSummary(thick_box).has_thin_solid_in_viscous_liquid);
}

TEST(ViscositySceneSummary, FlagsOfSection5_7_NoSolid_OnlyGivenFlagsSet) {
  HandScene scene = BuildSceneInCube();
  const ViscositySceneSummary summary = BuildSummary(scene);
  EXPECT_TRUE(summary.has_viscous_ingredient);
  EXPECT_FALSE(summary.has_solid_through_cells);
  EXPECT_FALSE(summary.has_inclined_solid);
  EXPECT_FALSE(summary.has_size_change_at_surface_solid_or_viscosity_change);
  EXPECT_FALSE(summary.has_thin_solid_in_viscous_liquid);
  scene.size_change_is_touched = true;
  EXPECT_TRUE(BuildSummary(scene).has_size_change_at_surface_solid_or_viscosity_change);
}

}  // namespace
}  // namespace fluidity::viscosity
