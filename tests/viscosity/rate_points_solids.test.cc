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
#include <vector>

#include "fluidity/base/axis.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/touching_cells.h"
#include "fluidity/pressure/geometry_snapshot.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/viscosity/deformation_rate.h"
#include "fluidity/viscosity/rate_point_steps.h"
#include "fluidity/viscosity/testing/edge_rules_reference.h"
#include "fluidity/viscosity/testing/rate_point_fixture.h"
#include "fluidity/viscosity/testing/steps_of_scene.h"
#include "fluidity/viscosity/testing/viscosity_scenes.h"
#include "fluidity/viscosity/viscosity_error.h"
#include "fluidity/viscosity/viscous_solid_types.h"

namespace fluidity::viscosity {
namespace {

// NOLINTBEGIN(readability-function-cognitive-complexity): a test expands one branch for each EXPECT_ macro.

// Checks every edge of `scene` against the reference and fails the test with the first disagreement.
void CheckScene(const EdgeRuleScene& scene, std::span<const double> cell_viscosity, const std::string& label) {
  const testing::StepsOfScene steps(scene, cell_viscosity);
  const auto follow = [&](RateEdge edge, Axis derivative) {
    return testing::ComputeStepsResult(steps, edge, derivative);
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
  // The near faces are the layer's, found in this very scene; the named scene of the reference's cases has the same
  // grid today, and its list must agree, or the comparison would be of unrelated face places.
  data->near_face_places = FindNearFacesInLayer(data->Scene(), 0.25, 0.375);
  ASSERT_FALSE(data->near_face_places.empty());
  const std::unique_ptr<EdgeRuleSceneData> layer_scene = BuildNamedEdgeRuleScene("near_layer_low");
  ASSERT_NE(layer_scene, nullptr);
  EXPECT_EQ(data->near_face_places.size(), layer_scene->near_face_places.size());
  for (std::size_t entry = 0; entry < data->near_face_places.size() && entry < layer_scene->near_face_places.size();
       ++entry) {
    EXPECT_EQ(data->near_face_places[entry].value, layer_scene->near_face_places[entry].value);
  }
  CheckScene(data->Scene(), (**built).cell_viscosity, "layer and free box");
}

// The fitted points of every cell beside a material, on the geometry the pressure module builds: no covered surface is
// written by hand. A near face of a bottom-layer cell is half blocked (its open area halved and its entry behind a
// blocking material face), so the cells it joins are crossed and their quarters, and their neighbours' quarters at the
// shared edges, join fitted points. Every active cell builds its fitted points. Each material entry is the unknown of a
// near face of the point's own cell, the one of its axis with the lowest face place (design 06 "Stick", fitted
// points), and a uniform velocity, the liquid's and every near face's, reads rate 0 at every fitted point.
TEST(RatePointsSolids, FittedPointsBesideAMaterial_ReadTheLowestOwnNearFaceOfEachAxis) {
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
  bool is_blocked = false;
  for (std::size_t entry = 0; entry < layer_faces.size() && !is_blocked; ++entry) {
    pressure::FacePieceGeometry& piece =
        pressure::ToPressureArrays(fixture->pressure_buffers()).face_piece_geometry.data()[layer_faces[entry].value];
    if (piece.open_area > 0.0 && piece.ends == pressure::FacePieceEnds::kLiquidToLiquid) {
      piece.open_area = 0.5 * grid::ComputeFaceArea(tables, layer_faces[entry]);
      fixture->scene->material_faces[entry].blocking_face_index = 0;
      is_blocked = true;
    }
  }
  ASSERT_TRUE(is_blocked);
  std::vector<double> cell_viscosity;
  const EdgeShearInputs inputs = fixture->ToStepInputs(cell_viscosity);
  const std::vector<ViscousMaterialFace>& material_faces = fixture->scene->material_faces;
  const Vec3 uniform = {.x = 0.3, .y = -0.2, .z = 0.1};
  int material_entry_count = 0;
  int fitted_cell_count = 0;
  const std::uint32_t cell_places = tables.block_count * static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
  for (std::uint32_t place = 0; place < cell_places; ++place) {
    const grid::CellPlaceIndex cell{.value = place};
    if (!grid::ComputeIsActiveCellPlace(tables, cell)) {
      continue;
    }
    CellFittedPoints points;
    const RatePointItemResult built = BuildFittedPointsOfCell(inputs, cell, points);
    ASSERT_EQ(built.error, ViscosityError::kNone) << "cell place " << place;
    fitted_cell_count += points.point_count > 0 ? 1 : 0;
    const grid::CellFacePieces pieces = grid::FindFacePieces(tables, cell);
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
          // The lowest face place among the cell's own near faces of the face's axis.
          std::uint32_t lowest_place = grid::kNoIndex;
          for (int piece_number = 0; piece_number < pieces.count; ++piece_number) {
            const grid::FacePlaceIndex own_face = pieces.faces[piece_number];
            const bool is_near_face = FindMaterialFaceEntry(inputs.records, own_face) >= 0;
            if (is_near_face && grid::ToAxis(own_face) == grid::ToAxis(face) && own_face.value < lowest_place) {
              lowest_place = own_face.value;
            }
          }
          EXPECT_EQ(face.value, lowest_place) << "cell place " << place;
          ++material_entry_count;
        }
        rate += stored.coefficient * math::ComputeAlongAxis(uniform, grid::ToAxis(face));
      }
      EXPECT_NEAR(rate, 0.0, 1e-12) << "cell place " << place;
    }
  }
  EXPECT_GT(fitted_cell_count, 2);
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
