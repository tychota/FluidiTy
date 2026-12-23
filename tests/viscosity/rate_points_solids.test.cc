// Functional test of the near material faces and the free solids in the edge shear points of BuildRatePoints: every
// edge of the scene of the units (rate_points.solids.test.cc) follows the exact reference of the edge rules, with the
// near faces of its springy bottom layer and its free box mapped from the records to the two lists of the reference
// (EdgeRuleScene::near_face_places and the is_free flag of its solids).
//
// The scene: LiquidBlockInAirSettings, kSameSize, n 8, w = 1/8 m, liquid [1/4, 3/4]^3, a springy layer z in [1/4, 3/8]
// whose faces within kFitReach of a liquid cell are near faces, and a free box 0.125 m wide at (0.4375, 0.4375,
// 0.5625), its planes on the 1/8 lattice.

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "fluidity/base/axis.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/touching_cells.h"
#include "fluidity/pressure/geometry_snapshot.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/viscosity_geometry.h"
#include "fluidity/viscosity/deformation_rate.h"
#include "fluidity/viscosity/rate_point_steps.h"
#include "fluidity/viscosity/testing/edge_rules_reference.h"
#include "fluidity/viscosity/testing/rate_point_fixture.h"
#include "fluidity/viscosity/testing/viscosity_scenes.h"
#include "fluidity/viscosity/viscosity_error.h"
#include "fluidity/viscosity/viscous_solid_types.h"

namespace fluidity::viscosity {
namespace {

// NOLINTBEGIN(readability-function-cognitive-complexity): a test expands one branch for each EXPECT_ macro.

// The class of rule M of the reference for the class of the steps.
FaceClass ToReferenceClass(EdgeFaceClass face_class) {
  switch (face_class) {
    case EdgeFaceClass::kSolved:
      return FaceClass::kSolved;
    case EdgeFaceClass::kSolidFlowFace:
      return FaceClass::kSolidFlowFace;
    case EdgeFaceClass::kMissingNoPlace:
      return FaceClass::kMissingNoPlace;
    case EdgeFaceClass::kMissingNotRead:
      return FaceClass::kMissingNotRead;
    case EdgeFaceClass::kMissingNearMaterial:
      return FaceClass::kMissingNearMaterial;
    case EdgeFaceClass::kMissingInFreeSolid:
      return FaceClass::kMissingInFreeSolid;
  }
  return FaceClass::kMissingNotRead;
}

// What the steps read of a scene, kept alive while they run.
struct StepsOfScene {
  std::vector<contact::Solid> solids;
  std::vector<double> solid_slip_length;
  std::vector<double> cell_viscosity;
  std::vector<ViscousMaterialFace> material_faces;
  std::vector<FreeSolidForViscousSolve> free_solids;
  std::vector<double> free_solid_motion;
  EdgeShearInputs inputs{};

  // Reads `scene`; `viscosity` (Pa s) is the one of every cell place when `cell_viscosity_by_place` is empty.
  StepsOfScene(const EdgeRuleScene& scene, std::span<const double> cell_viscosity_by_place) {
    const grid::GridTables tables = scene.staggered_grid.tables(RunOn::kCpu);
    for (const EdgeRuleSolid& solid : scene.solids) {
      solids.push_back(solid.shape);
      solid_slip_length.push_back(solid.slip_length);
    }
    for (const grid::FacePlaceIndex near_face : scene.near_face_places) {
      material_faces.push_back({.face_piece_index = near_face, .material_set = 0, .face_mass = 1.0});
    }
    for (std::size_t index = 0; index < scene.solids.size(); ++index) {
      const EdgeRuleSolid& solid = scene.solids[index];
      if (!solid.is_free) {
        continue;
      }
      free_solids.push_back({
          .mass = 1.0,
          .inertia_at_start =
              {.xx = 1.0, .xy = 0.0, .xz = 0.0, .yx = 0.0, .yy = 1.0, .yz = 0.0, .zx = 0.0, .zy = 0.0, .zz = 1.0},
          .origin_at_start = solid.shape.pose_at_step_start.origin,
          .solid_entry = static_cast<std::uint32_t>(index),
      });
      const contact::SolidMotion& motion = solid.shape.motion;
      for (const double value : {
               motion.linear_velocity.x,
               motion.linear_velocity.y,
               motion.linear_velocity.z,
               motion.angular_velocity.x,
               motion.angular_velocity.y,
               motion.angular_velocity.z,
           }) {
        free_solid_motion.push_back(value);
      }
    }
    const std::size_t place_count = std::size_t{tables.block_count} * grid::kCellPlacesPerBlock;
    cell_viscosity.assign(place_count, 1.0);
    for (std::size_t place = 0; place < cell_viscosity_by_place.size() && place < place_count; ++place) {
      cell_viscosity[place] = cell_viscosity_by_place[place];
    }
    inputs = {
        .tables = tables,
        .geometry = pressure::ToGeometrySnapshotOnProcessor(scene.geometry),
        .cell_viscosity = cell_viscosity.data(),
        .first_place = 0,
        .end_place = static_cast<std::uint32_t>(place_count),
        .face_inertia = nullptr,
        .solids = solids.data(),
        .solid_slip_length = solid_slip_length.data(),
        .solid_count = static_cast<int>(solids.size()),
        .records = {
            .material_faces = material_faces.data(),
            .material_face_count = static_cast<int>(material_faces.size()),
            .free_solids = free_solids.data(),
            .free_solid_count = static_cast<int>(free_solids.size()),
            .free_solid_motion_before_pressure = free_solid_motion.data(),
        },
    };
  }
};

// The two axes of the plane of an edge along `edge_axis`, in the order x, y, z.
std::pair<Axis, Axis> ToPlaneAxes(Axis edge_axis) {
  switch (edge_axis) {
    case Axis::kX:
      return {Axis::kY, Axis::kZ};
    case Axis::kY:
      return {Axis::kX, Axis::kZ};
    case Axis::kZ:
      return {Axis::kX, Axis::kY};
  }
  return {Axis::kX, Axis::kY};
}

// The result of the steps for one derivative of one edge, in the form of the reference.
std::expected<EdgeRuleResult, ViscosityFailure>
ComputeStepsResult(const StepsOfScene& steps, const EdgeRuleScene& scene, RateEdge edge, Axis derivative) {
  const grid::CellPlaceIndex cell = grid::FindCellPlace(steps.inputs.tables, edge.lowest_cell);
  const auto [first_axis, second_axis] = ToPlaneAxes(edge.edge_axis);
  const EdgeFrame frame = FindEdgeFrame(steps.inputs, cell, first_axis, second_axis, edge.corner_number);
  (void)scene;
  if (!frame.is_edge_point) {
    return std::unexpected(ViscosityFailure{.error = ViscosityError::kBadInput});
  }
  if (!ComputeIsEdgeConnected(steps.inputs, frame)) {
    return std::unexpected(ViscosityFailure{.error = ViscosityError::kLiquidAtEdgeNotConnected, .cell_index = cell});
  }
  const EdgeDerivativeResult derivative_result = ComputeEdgeDerivative(steps.inputs, frame, derivative);
  EdgeRuleResult result;
  result.face_class = {
      ToReferenceClass(derivative_result.face_class[0]),
      ToReferenceClass(derivative_result.face_class[1]),
  };
  result.solid_index = derivative_result.solid_index;
  result.stick_distance = derivative_result.stick_distance;
  result.coefficient = derivative_result.coefficient;
  result.velocity = derivative_result.velocity;
  result.replacement_faces = {derivative_result.replacement_faces[0], derivative_result.replacement_faces[1]};
  result.has_no_face_pair = ComputeHasNoFacePair(derivative_result);
  return result;
}

// Checks every edge of `scene` against the reference and fails the test with the first disagreement.
void CheckScene(const EdgeRuleScene& scene, std::span<const double> cell_viscosity, const std::string& label) {
  const StepsOfScene steps(scene, cell_viscosity);
  const auto follow = [&](RateEdge edge, Axis derivative) {
    return ComputeStepsResult(steps, scene, edge, derivative);
  };
  const std::expected<void, std::string> agreement = CheckEdgeRules(scene, follow);
  EXPECT_TRUE(agreement.has_value()) << label << ": " << (agreement.has_value() ? "" : agreement.error());
}

// The scene of the units: the liquid block with the free box, the layer's near faces and the box as a free solid.
TEST(RatePointsSolids, LayerAndFreeBox_EveryEdgeFollowsTheReference) {
  const contact::Box box = {
      .center = {.x = 0.4375, .y = 0.4375, .z = 0.5625},
      .axes = {.xx = 1.0, .xy = 0.0, .xz = 0.0, .yx = 0.0, .yy = 1.0, .yz = 0.0, .zx = 0.0, .zy = 0.0, .zz = 1.0},
      .half_size = {.x = 0.0625, .y = 0.0625, .z = 0.0625},
  };
  const testing::LiquidBlockInAirSettings settings = {.n = 8, .solids = {box}};
  auto built = testing::BuildViscousScene(settings);
  ASSERT_TRUE(built.has_value());
  std::unique_ptr<EdgeRuleSceneData> data = BuildEdgeRuleScene(**built);
  ASSERT_NE(data, nullptr);
  ASSERT_EQ(data->solids.size(), 2U);
  data->solids[1].is_free = true;
  const std::unique_ptr<EdgeRuleSceneData> layer_scene = BuildNamedEdgeRuleScene("near_layer_low");
  ASSERT_NE(layer_scene, nullptr);
  data->near_face_places = layer_scene->near_face_places;
  ASSERT_FALSE(data->near_face_places.empty());
  CheckScene(data->Scene(), (**built).cell_viscosity, "layer and free box");
}

// The point of a cell where the liquid touches a material: the fitted points of the cell read the unknown of the
// nearest near face of each axis at the centre of the covered surface (design 06 "Stick", fitted points). The cell is
// the first liquid cell above the springy layer; its bottom face is the covered surface, and a half-blocked face of its
// own makes it a crossed cell, so its quarters join its fitted points. A uniform velocity, the liquid's and every near
// face's, reads rate 0 at every point, which holds only when the material's entry is there.
TEST(RatePointsSolids, FittedPointAtAMaterial_TakesTheNearestNearFaceOfEachAxis) {
  std::unique_ptr<testing::RatePointFixture> fixture = testing::BuildRatePointFixture(
      testing::LiquidBlockInAirSettings{.layout = testing::SceneLayout::kSameSize, .n = 8, .solids = {}}
  );
  ASSERT_NE(fixture, nullptr);
  const std::unique_ptr<EdgeRuleSceneData> data = BuildEdgeRuleScene(*fixture->scene);
  ASSERT_NE(data, nullptr);
  const std::vector<grid::FacePlaceIndex> layer_faces = FindNearFacesInLayer(data->Scene(), 0.25, 0.375);
  ASSERT_FALSE(layer_faces.empty());
  for (const grid::FacePlaceIndex face : layer_faces) {
    fixture->scene->material_faces.push_back({.face_piece_index = face, .material_set = 0, .face_mass = 1.0});
  }
  const grid::GridTables tables = fixture->staggered_grid().tables(RunOn::kCpu);
  const Vec3 cell_centre = {.x = 0.4375, .y = 0.4375, .z = 0.4375};
  const Vec3 covered_centre = {.x = 0.4375, .y = 0.4375, .z = 0.375};
  grid::CellPlaceIndex cell{.value = grid::kNoIndex};
  const std::uint32_t cell_places = tables.block_count * static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
  for (std::uint32_t place = 0; place < cell_places; ++place) {
    const grid::CellPlaceIndex candidate{.value = place};
    if (grid::ComputeIsActiveCellPlace(tables, candidate)
        && math::Length(grid::ComputeCellCenter(tables, candidate) - cell_centre) < 1e-9) {
      cell = candidate;
    }
  }
  ASSERT_NE(cell.value, grid::kNoIndex);
  pressure::CellEighthGeometry& eighths =
      pressure::ToPressureArrays(fixture->pressure_buffers()).cell_eighths.data()[cell.value];
  eighths.liquid_covered_area = 0.125 * 0.125;
  eighths.liquid_covered_solid_centre = covered_centre;
  const grid::CellFacePieces pieces = grid::FindFacePieces(tables, cell);
  ASSERT_GT(pieces.count, 0);
  pressure::ToPressureArrays(fixture->pressure_buffers()).face_piece_geometry.data()[pieces.faces[0].value].open_area *=
      0.5;
  std::vector<double> cell_viscosity;
  const EdgeShearInputs inputs = fixture->ToStepInputs(cell_viscosity);
  CellFittedPoints points;
  const RatePointItemResult built = BuildFittedPointsOfCell(inputs, cell, points);
  ASSERT_EQ(built.error, ViscosityError::kNone);
  ASSERT_GT(points.point_count, 0);
  const std::vector<ViscousMaterialFace>& material_faces = fixture->scene->material_faces;
  const Vec3 uniform = {.x = 0.3, .y = -0.2, .z = 0.1};
  int material_entry_count = 0;
  for (int point_number = 0; point_number < points.point_count; ++point_number) {
    const FittedShearPoint& made = points.points[point_number];
    double rate = made.point.rate_from_solids;
    for (std::int32_t entry = 0; entry < made.point.coefficient_count; ++entry) {
      const FaceCoefficient& stored = made.coefficients[entry];
      grid::FacePlaceIndex face = stored.face_piece_index;
      if (stored.face_piece_index.value >= kFirstMaterialUnknown) {
        const std::size_t near_entry = stored.face_piece_index.value - kFirstMaterialUnknown;
        ASSERT_LT(near_entry, material_faces.size());
        face = material_faces[near_entry].face_piece_index;
        // The nearest near face of its axis to the covered centre, the lower entry on a tie.
        std::size_t expected_entry = material_faces.size();
        double expected_squared_distance = 0.0;
        for (std::size_t other = 0; other < material_faces.size(); ++other) {
          const grid::FacePlaceIndex other_face = material_faces[other].face_piece_index;
          if (grid::ToAxis(other_face) != grid::ToAxis(face)) {
            continue;
          }
          const Vec3 offset = grid::ComputeFacePosition(tables, other_face) - covered_centre;
          const double squared_distance = math::Dot(offset, offset);
          if (expected_entry == material_faces.size() || squared_distance < expected_squared_distance) {
            expected_entry = other;
            expected_squared_distance = squared_distance;
          }
        }
        EXPECT_EQ(near_entry, expected_entry);
        ++material_entry_count;
      }
      rate += stored.coefficient * math::ComputeAlongAxis(uniform, grid::ToAxis(face));
    }
    EXPECT_NEAR(rate, 0.0, 1e-12);
  }
  EXPECT_GT(material_entry_count, 0);
}

// The torque arm of a free solid's coefficient runs from its origin to the point Q of the stick, not to the centre of
// the face and not to the liquid face. The box is two cells wide, so Q is off the centre of its face and R has Omega
// parts. Every edge point that stores the box has R . xi equal to the sum, over its derivatives that stick to the box,
// of minus the stick coefficient times the box's velocity along the derivative's axis at Q (the contact solid's
// ComputeSolidVelocity at the result's Q); the box turns about its own origin, so the arm is the only thing that gives
// that velocity its turning part. At least one such point must have a nonzero Omega part.
TEST(RatePointsSolids, TorqueArmOfTheWideBox_RunsFromTheOriginToTheStickPoint) {
  const contact::Box box = {
      .center = {.x = 0.5, .y = 0.5, .z = 0.5},
      .axes = {.xx = 1.0, .xy = 0.0, .xz = 0.0, .yx = 0.0, .yy = 1.0, .yz = 0.0, .zx = 0.0, .zy = 0.0, .zz = 1.0},
      .half_size = {.x = 0.125, .y = 0.125, .z = 0.125},
  };
  constexpr int kBoxSolidIndex = 1;  // The domain box is solid 0.
  const Vec3 linear_velocity = {.x = 0.3, .y = -0.2, .z = 0.1};
  const Vec3 angular_velocity = {.x = 0.3, .y = 0.5, .z = 0.8};
  const std::array<double, 6> motion = {
      linear_velocity.x,
      linear_velocity.y,
      linear_velocity.z,
      angular_velocity.x,
      angular_velocity.y,
      angular_velocity.z,
  };
  std::unique_ptr<testing::RatePointFixture> fixture = testing::BuildRatePointFixture(
      testing::LiquidBlockInAirSettings{.layout = testing::SceneLayout::kSameSize, .n = 8, .solids = {box}}
  );
  ASSERT_NE(fixture, nullptr);
  ASSERT_EQ(fixture->scene->solids.size(), 2U);
  fixture->scene->free_solids = {
      {
          .mass = 1.0,
          .inertia_at_start =
              {.xx = 1.0, .xy = 0.0, .xz = 0.0, .yx = 0.0, .yy = 1.0, .yz = 0.0, .zx = 0.0, .zy = 0.0, .zz = 1.0},
          .origin_at_start = box.center,
          .solid_entry = static_cast<std::uint32_t>(kBoxSolidIndex),
      },
  };
  fixture->scene->free_solid_motion_before_pressure.assign(motion.begin(), motion.end());
  // The contact solid moves as the free solid does, so that ComputeSolidVelocity at Q is R . xi.
  fixture->scene->solids[kBoxSolidIndex].motion = {
      .linear_velocity = linear_velocity,
      .angular_velocity = angular_velocity,
  };
  std::vector<double> cell_viscosity;
  const EdgeShearInputs inputs = fixture->ToStepInputs(cell_viscosity);
  const grid::GridTables tables = fixture->staggered_grid().tables(RunOn::kCpu);
  const std::uint32_t cell_places = tables.block_count * static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
  int checked_point_count = 0;
  int turning_point_count = 0;
  for (std::uint32_t place = 0; place < cell_places; ++place) {
    const grid::CellPlaceIndex cell{.value = place};
    if (!grid::ComputeIsActiveCellPlace(tables, cell)
        || !(fixture->geometry.cells->data()[place].filled_volume > 0.0)) {
      continue;
    }
    for (int pair_number = 0; pair_number < 3; ++pair_number) {
      const Axis first_axis = pair_number == 2 ? Axis::kY : Axis::kX;
      const Axis second_axis = pair_number == 0 ? Axis::kY : Axis::kZ;
      for (int corner = 0; corner < 4; ++corner) {
        const EdgeShearPoint built = BuildEdgeShearPoint(inputs, cell, first_axis, second_axis, corner);
        if (!built.is_made || built.solid.solid_index != kBoxSolidIndex) {
          continue;
        }
        const EdgeFrame frame = FindEdgeFrame(inputs, cell, first_axis, second_axis, corner);
        double expected = 0.0;
        for (const Axis axis : {first_axis, second_axis}) {
          const EdgeDerivativeResult result = ComputeEdgeDerivative(inputs, frame, axis);
          if (result.solid_index == kBoxSolidIndex) {
            expected += -result.coefficient * math::ComputeAlongAxis(result.velocity, axis);
          }
        }
        double actual = 0.0;
        for (int value = 0; value < kSolidCoefficientCount; ++value) {
          actual += built.solid.coefficients[value] * motion[static_cast<std::size_t>(value)];
        }
        EXPECT_NEAR(actual, expected, 1e-12);
        ++checked_point_count;
        const double* stored = built.solid.coefficients;
        turning_point_count += (stored[3] != 0.0 || stored[4] != 0.0 || stored[5] != 0.0) ? 1 : 0;
      }
    }
  }
  EXPECT_GT(checked_point_count, 0);
  EXPECT_GT(turning_point_count, 0);
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::viscosity
