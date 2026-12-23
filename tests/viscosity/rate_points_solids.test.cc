// Functional test of the near material faces and the free solids in the edge shear points of BuildRatePoints: every
// edge of the scene of the units (rate_points.solids.test.cc) follows the exact reference of the edge rules, with the
// near faces of its springy bottom layer and its free box mapped from the records to the two lists of the reference
// (EdgeRuleScene::near_face_places and the is_free flag of its solids).
//
// The scene: LiquidBlockInAirSettings, kSameSize, n 8, w = 1/8 m, liquid [1/4, 3/4]^3, a springy layer z in [1/4, 3/8]
// whose faces within kFitReach of a liquid cell are near faces, and a free box 0.125 m wide at (0.4375, 0.4375,
// 0.5625), its planes on the 1/8 lattice.

#include <gtest/gtest.h>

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
#include "fluidity/pressure/geometry_snapshot.h"
#include "fluidity/viscosity/rate_point_steps.h"
#include "fluidity/viscosity/testing/edge_rules_reference.h"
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

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::viscosity
