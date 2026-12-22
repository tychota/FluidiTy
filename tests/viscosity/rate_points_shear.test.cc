// Functional test of the edge shear points of BuildRatePoints: the rules of one edge (the face classes of rule M, the
// solid of rule (a), the pair of rule (b), the connection check) follow the exact reference of the edge rules on every
// edge of the shared scenes, of the hand scenes and of the 100 random grids.
//
// The rules are the shared steps of viscosity/rate_point_steps.h, called for one edge at a time through
// CheckEdgeRules. The scenes with a free solid or a near material face (floating_cube, near_layer_low, near_layer_mid,
// cylinder_cap_free) are left out: the builder has no inputs that name those faces yet.

#include <gtest/gtest.h>

#include <chrono>
#include <cstddef>
#include <expected>
#include <iostream>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "fluidity/base/axis.h"
#include "fluidity/base/mat3.h"
#include "fluidity/base/run_on.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/pressure/geometry_snapshot.h"
#include "fluidity/viscosity/rate_point_steps.h"
#include "fluidity/viscosity/testing/edge_rules_reference.h"
#include "fluidity/viscosity/testing/viscosity_scenes.h"
#include "fluidity/viscosity/viscosity_error.h"

namespace fluidity::viscosity {
namespace {

constexpr std::size_t kCheckedGridCount = 100;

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
  }
  return FaceClass::kMissingNotRead;
}

// What the steps read of a scene, kept alive while they run.
struct StepsOfScene {
  std::vector<contact::Solid> solids;
  std::vector<double> solid_slip_length;
  std::vector<double> cell_viscosity;
  EdgeShearInputs inputs{};

  // Reads `scene`; `viscosity` (Pa s) is the one of every cell place when `cell_viscosity_by_place` is empty.
  StepsOfScene(const EdgeRuleScene& scene, std::span<const double> cell_viscosity_by_place) {
    const grid::GridTables tables = scene.staggered_grid.tables(RunOn::kCpu);
    for (const EdgeRuleSolid& solid : scene.solids) {
      solids.push_back(solid.shape);
      solid_slip_length.push_back(solid.slip_length);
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
        .face_inertia = nullptr,
        .solids = solids.data(),
        .solid_slip_length = solid_slip_length.data(),
        .solid_count = static_cast<int>(solids.size()),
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

// Checks every edge of the scene of `settings`.
template <typename Settings>
void CheckViscousScene(const Settings& settings, const std::string& label) {
  auto built = testing::BuildViscousScene(settings);
  ASSERT_TRUE(built.has_value()) << label;
  const std::unique_ptr<EdgeRuleSceneData> data = BuildEdgeRuleScene(**built);
  CheckScene(data->Scene(), (**built).cell_viscosity, label);
}

TEST(RatePointsShear, ChannelScenes_EveryEdgeFollowsTheReference) {
  for (const double base_slip_length : {0.0, 0.125, std::numeric_limits<double>::infinity()}) {
    for (const double plate_slip_length : {0.0, 0.0625}) {
      testing::ShearChannelSettings settings;
      settings.n = 8;
      settings.top_speed = 1.0;
      settings.profile = [](double height) {
        return height;
      };
      settings.base_slip_length = base_slip_length;
      settings.plate_slip_length = plate_slip_length;
      CheckViscousScene(settings, "channel n 8 base slip " + std::to_string(base_slip_length));
    }
  }
}

TEST(RatePointsShear, ClosedBoxScenes_EveryEdgeFollowsTheReference) {
  CheckViscousScene(testing::ClosedBoxSettings{.n = 2, .w = 0.1}, "closed box n 2");
  CheckViscousScene(testing::ClosedBoxSettings{.n = 4, .w = 0.1}, "closed box n 4");
}

TEST(RatePointsShear, LiquidBlockScenes_EveryEdgeFollowsTheReference) {
  testing::LiquidBlockInAirSettings settings;
  settings.n = 10;
  CheckViscousScene(settings, "liquid block n 10");
  settings.n = 8;
  CheckViscousScene(settings, "liquid block n 8");
}

TEST(RatePointsShear, HandScenes_EveryEdgeFollowsTheReference) {
  const std::vector<std::string_view> scene_names = {
      "channel_n4",
      "channel_n4_base_slip",
      "channel_n4_top_speed",
      "closed_box_n2",
      "boxes_seam",
      "boxes_overlap",
      "box_border",
      "cylinder_cap_fixed",
      "air_face",
      "air_face_tie",
      "air_face_on_box",
      "diagonal_liquid",
      "closed_side_layer",
      "fitted_box_off_plane",
      "air_film",
      "one_layer_open",
      "block_size_change",
  };
  for (const std::string_view scene_name : scene_names) {
    const std::unique_ptr<EdgeRuleSceneData> data = BuildNamedEdgeRuleScene(scene_name);
    ASSERT_NE(data, nullptr) << scene_name;
    if (!data->near_face_places.empty()) {
      // A near material face is a class the builder cannot name yet; the table cases of such a scene are run one by
      // one in the unit test.
      std::cout << scene_name << ": left out, it has near material faces\n";
      continue;
    }
    CheckScene(data->Scene(), {}, std::string(scene_name));
  }
}

// A fixed box [1, 2]^3 as a RandomGridBox.
RandomGridBox BuildLatticeBox() {
  return {
      .shape = {
          .center = {.x = 1.5, .y = 1.5, .z = 1.5},
          .axes = kIdentity,
          .half_size = {.x = 0.5, .y = 0.5, .z = 0.5},
      },
  };
}

TEST(RatePointsShear, RandomGrids_EveryEdgeFollowsTheReference) {
  const auto start = std::chrono::steady_clock::now();
  const grid::RandomGridsWithCheckers& built = grid::FindRandomGridsWithCheckers();
  ASSERT_GE(built.grids.size(), kCheckedGridCount);
  for (std::size_t grid_number = 0; grid_number < kCheckedGridCount; ++grid_number) {
    auto data = BuildRandomGridEdgeRuleScene(built, grid_number, BuildLatticeBox());
    ASSERT_TRUE(data.has_value()) << "grid " << grid_number;
    CheckScene((*data)->Scene(), {}, "grid " + std::to_string(grid_number));
  }
  const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
  std::cout << "random grids: " << elapsed.count() << " s\n";
}

}  // namespace
}  // namespace fluidity::viscosity
