// Functional test of the near material faces and the free solids in the edge shear points of BuildRatePoints: every
// edge of the scene of the units (rate_points.solids.test.cc) follows the exact reference of the edge rules, with the
// near faces of its springy bottom layer and its free box mapped from the records to the two lists of the reference
// (EdgeRuleScene::near_face_places and the is_free flag of its solids).
//
// The scene: LiquidBlockInAirSettings, kSameSize, n 8, w = 1/8 m, liquid [1/4, 3/4]^3, a springy layer z in [1/4, 3/8]
// whose faces within kFitReach of a liquid cell are near faces, and a free box 0.125 m wide at (0.4375, 0.4375,
// 0.5625), its planes on the 1/8 lattice. The fitted points beside a material are also built for every cell of the
// same block cut by a size change at z 0.5 (kSizeChange), with a layer of near faces on either side of the change.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <iostream>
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

// What the fitted points of every active cell of a fixture give, for a scene with near material faces.
struct FittedPointsAtAMaterial {
  std::vector<std::uint32_t> failed_cell_places;  // Ascending.
  ViscosityError first_error = ViscosityError::kNone;  // The status of the first cell that failed, by cell place.
  int fitted_cell_count = 0;
  int material_entry_count = 0;
  int nonzero_material_entry_count = 0;
  // 1/s: the largest |rate| of a fitted point under a uniform velocity of the liquid and of every near face.
  double largest_translation_rate = 0.0;
};

// Builds the fitted points of every active cell of `fixture` (BuildFittedPointsOfCell) and gathers what they give.
// Each material entry must be the unknown of the cell's own near face of its axis with the lowest face place (design 06
// "Stick", fitted points); a test fails here for one that is not.
FittedPointsAtAMaterial BuildFittedPointsAtAMaterial(const testing::RatePointFixture& fixture) {
  FittedPointsAtAMaterial gathered;
  std::vector<double> cell_viscosity;
  const EdgeShearInputs inputs = fixture.ToStepInputs(cell_viscosity);
  const grid::GridTables tables = fixture.staggered_grid().tables(RunOn::kCpu);
  const std::vector<ViscousMaterialFace>& material_faces = fixture.scene->material_faces;
  const Vec3 uniform = {.x = 0.3, .y = -0.2, .z = 0.1};
  const std::uint32_t cell_places = tables.block_count * static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
  for (std::uint32_t place = 0; place < cell_places; ++place) {
    const grid::CellPlaceIndex cell{.value = place};
    if (!grid::ComputeIsActiveCellPlace(tables, cell)) {
      continue;
    }
    CellFittedPoints points;
    const RatePointItemResult built = BuildFittedPointsOfCell(inputs, cell, points);
    if (built.error != ViscosityError::kNone) {
      if (gathered.failed_cell_places.empty()) {
        gathered.first_error = built.error;
      }
      gathered.failed_cell_places.push_back(place);
      continue;
    }
    gathered.fitted_cell_count += points.point_count > 0 ? 1 : 0;
    const grid::CellFacePieces pieces = grid::FindFacePieces(tables, cell);
    for (int point_number = 0; point_number < points.point_count; ++point_number) {
      const FittedShearPoint& made = points.points[point_number];
      double rate = made.point.rate_from_solids;
      for (std::int32_t entry = 0; entry < made.point.coefficient_count; ++entry) {
        const FaceCoefficient& stored = made.coefficients[entry];
        grid::FacePlaceIndex face = stored.face_piece_index;
        if (stored.face_piece_index.value >= kFirstMaterialUnknown) {
          const std::size_t near_entry = stored.face_piece_index.value - kFirstMaterialUnknown;
          EXPECT_LT(near_entry, material_faces.size()) << "cell place " << place;
          if (near_entry >= material_faces.size()) {
            continue;
          }
          face = material_faces[near_entry].face_piece_index;
          std::uint32_t lowest_place = grid::kNoIndex;
          for (int piece_number = 0; piece_number < pieces.count; ++piece_number) {
            const grid::FacePlaceIndex own_face = pieces.faces[piece_number];
            const bool is_near_face = FindMaterialFaceEntry(inputs.records, own_face) >= 0;
            if (is_near_face && grid::ToAxis(own_face) == grid::ToAxis(face) && own_face.value < lowest_place) {
              lowest_place = own_face.value;
            }
          }
          EXPECT_EQ(face.value, lowest_place) << "cell place " << place;
          ++gathered.material_entry_count;
          gathered.nonzero_material_entry_count += stored.coefficient != 0.0 ? 1 : 0;
        }
        rate += stored.coefficient * math::ComputeAlongAxis(uniform, grid::ToAxis(face));
      }
      gathered.largest_translation_rate = std::max(gathered.largest_translation_rate, std::abs(rate));
    }
  }
  return gathered;
}

// The liquid block of LiquidBlockInAirSettings, kSizeChange, n 8 (cells of 1/8 m below z 0.5, of 1/4 m above), with
// the near faces of the layer in the range of z [low_z, high_z] (FindNearFacesInLayer) as material faces. The
// geometry is the pressure module's, with no hand edit. Null when the scene or its near faces could not be made.
std::unique_ptr<testing::RatePointFixture>
// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
BuildSizeChangeSceneWithLayer(double low_z, double high_z, int cells_across = 8) {
  std::unique_ptr<testing::RatePointFixture> fixture = testing::BuildRatePointFixture(
      testing::LiquidBlockInAirSettings{.layout = testing::SceneLayout::kSizeChange, .n = cells_across, .solids = {}}
  );
  if (fixture == nullptr) {
    return nullptr;
  }
  const std::unique_ptr<EdgeRuleSceneData> data = BuildEdgeRuleScene(*fixture->scene);
  if (data == nullptr) {
    return nullptr;
  }
  const std::vector<grid::FacePlaceIndex> layer_faces = FindNearFacesInLayer(data->Scene(), low_z, high_z);
  if (layer_faces.empty()) {
    return nullptr;
  }
  for (const grid::FacePlaceIndex face : layer_faces) {
    fixture->scene->material_faces.push_back({.face_piece_index = face, .material_set = 0, .face_mass = 1.0});
  }
  return fixture;
}

// The fitted points of every cell beside a material, on the geometry the pressure module builds: no covered surface is
// written by hand. A near face of a bottom-layer cell is half blocked (its open area halved and its entry behind a
// blocking material face), so the cells it joins are crossed and their quarters, and their neighbours' quarters at the
// shared edges, join fitted points. Every active cell builds its fitted points, each material entry is the unknown of
// the near face of its axis with the lowest face place among the point's own cell's, and a uniform velocity, the
// liquid's and every near face's, reads rate 0 at every fitted point.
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
      fixture->scene->material_faces[entry].blocked_area = 0.5 * grid::ComputeFaceArea(tables, layer_faces[entry]);
      is_blocked = true;
    }
  }
  ASSERT_TRUE(is_blocked);
  const FittedPointsAtAMaterial gathered = BuildFittedPointsAtAMaterial(*fixture);
  EXPECT_TRUE(gathered.failed_cell_places.empty()) << "first at cell place " << gathered.failed_cell_places.front();
  EXPECT_GT(gathered.fitted_cell_count, 2);
  EXPECT_GT(gathered.material_entry_count, 0);
  EXPECT_LT(gathered.largest_translation_rate, 1e-12);
}

// A material layer on the coarse side of a size change, z in [0.5, 0.625], on the geometry the pressure module builds
// with no hand edit: the fitted cells at the change own near faces and read them. Every active cell builds its fitted
// points, some material entry has a coefficient other than 0, and a uniform velocity reads rate 0 at every fitted
// point.
TEST(RatePointsSolids, MaterialLayerOnTheCoarseSideOfASizeChange_EveryCellBuildsAndReadsIt) {
  const std::unique_ptr<testing::RatePointFixture> fixture = BuildSizeChangeSceneWithLayer(0.5, 0.625);
  ASSERT_NE(fixture, nullptr);
  const FittedPointsAtAMaterial gathered = BuildFittedPointsAtAMaterial(*fixture);
  EXPECT_TRUE(gathered.failed_cell_places.empty()) << "first at cell place " << gathered.failed_cell_places.front();
  EXPECT_GT(gathered.nonzero_material_entry_count, 0);
  EXPECT_LT(gathered.largest_translation_rate, 1e-12);
}

// An unsupported layout, pinned as failing (see BuildRatePoints): a material layer in the fine cells just under a size
// change, z in [0.375, 0.5], its top on the change, on the geometry the pressure module builds with no hand edit. 20
// cells fail kTooFewNearbyFaces, and the fit is not loosened. Each owns a near face, so each is at the material.
// - The 4 coarse cells over the layer (centre z 0.625) own the z near faces on the change and no near face of x: the
//   fit of x reads faces of their own coarse layer only, one plane, since the fine x faces under them are near faces.
// - The 16 fine cells of the layer (centre z 0.4375) read both x and y, but their fit of z reads no face at all: both
//   of their z faces are near faces, the next fine z faces down are 1.5 widths away, out of the window, and the coarse
//   z faces up are 2.5. Their own near faces of z, the only positions, lie on one line.
TEST(RatePointsSolids, MaterialLayerOnTheFineSideOfASizeChange_FailsTooFewNearbyFaces) {
  const std::unique_ptr<testing::RatePointFixture> fixture = BuildSizeChangeSceneWithLayer(0.375, 0.5);
  ASSERT_NE(fixture, nullptr);
  const FittedPointsAtAMaterial gathered = BuildFittedPointsAtAMaterial(*fixture);
  const std::vector<std::uint32_t> expected_failed_cell_places = {
      37, 38, 41, 42, 122, 123, 126, 127, 184, 185, 188, 189, 242, 243, 246, 247, 304, 305, 308, 309,
  };
  EXPECT_EQ(gathered.first_error, ViscosityError::kTooFewNearbyFaces);
  EXPECT_EQ(gathered.failed_cell_places, expected_failed_cell_places);
  std::vector<double> cell_viscosity;
  const EdgeShearInputs inputs = fixture->ToStepInputs(cell_viscosity);
  const grid::GridTables tables = fixture->staggered_grid().tables(RunOn::kCpu);
  int coarse_cell_count = 0;
  int fine_cell_count = 0;
  for (const std::uint32_t place : gathered.failed_cell_places) {
    SCOPED_TRACE(place);
    const grid::CellPlaceIndex cell{.value = place};
    const FittedSolidPoint solid_point = FindFittedSolidPoint(inputs, cell);
    EXPECT_TRUE(solid_point.is_material);
    std::array<AxisFit, 3> fits{};
    std::array<ViscosityError, 3> fit_errors{};
    for (int axis_number = 0; axis_number < 3; ++axis_number) {
      const auto axis = static_cast<Axis>(axis_number);
      const auto fit_index = static_cast<std::size_t>(axis_number);
      fit_errors[fit_index] = FindAxisFit(inputs, cell, axis, solid_point, fits[fit_index]).error;
    }
    const double centre_z = grid::ComputeCellCenter(tables, cell).z;
    if (centre_z == 0.625) {
      ++coarse_cell_count;
      EXPECT_LT(solid_point.material_points[0].entry, 0);
      EXPECT_LT(solid_point.material_points[1].entry, 0);
      EXPECT_GE(solid_point.material_points[2].entry, 0);
      EXPECT_EQ(fit_errors[0], ViscosityError::kTooFewNearbyFaces);
      EXPECT_EQ(fit_errors[1], ViscosityError::kTooFewNearbyFaces);
    } else {
      ++fine_cell_count;
      EXPECT_EQ(centre_z, 0.4375);
      EXPECT_EQ(fit_errors[0], ViscosityError::kNone);
      EXPECT_EQ(fit_errors[1], ViscosityError::kNone);
      EXPECT_EQ(fit_errors[2], ViscosityError::kTooFewNearbyFaces);
      EXPECT_EQ(fits[2].faces.count, 0);
    }
  }
  EXPECT_EQ(coarse_cell_count, 4);
  EXPECT_EQ(fine_cell_count, 16);
}

// The cells that fail the fit on the pinned layout above, counted against all the cells that want a fitted point (the
// failing cells and the cells that built one), at n 8 and at n 32 (the layer is the one fine layer under the change, z
// in [0.5 - 1/n, 0.5], the liquid [2/n, 1 - 2/n] across). Every fine cell of the layer fails: (n - 4)^2 of them, 16 and
// 784. The coarse cells over it, ((n - 4) / 2)^2 = 4 and 196, all fail at n 8 and none at n 32, as measured: this test
// pins the counts and does not say why they differ. The share is 20 of 20 and 784 of 980. The fit is not loosened.
TEST(RatePointsSolids, MaterialLayerOnTheFineSideOfASizeChange_CountsTheFailingCells) {
  struct ExpectedCounts {
    int cells_across = 0;
    int failed_count = 0;
    int built_count = 0;
  };
  const std::array<ExpectedCounts, 2> expected_counts = {
      ExpectedCounts{.cells_across = 8, .failed_count = 20, .built_count = 0},
      ExpectedCounts{.cells_across = 32, .failed_count = 784, .built_count = 196},
  };
  for (const ExpectedCounts& expected : expected_counts) {
    SCOPED_TRACE(expected.cells_across);
    const double fine_width = 1.0 / expected.cells_across;
    const std::unique_ptr<testing::RatePointFixture> fixture =
        BuildSizeChangeSceneWithLayer(0.5 - fine_width, 0.5, expected.cells_across);
    ASSERT_NE(fixture, nullptr);
    const FittedPointsAtAMaterial gathered = BuildFittedPointsAtAMaterial(*fixture);
    const auto failed_count = static_cast<int>(gathered.failed_cell_places.size());
    const int fitted_count = failed_count + gathered.fitted_cell_count;
    std::cout << "  n " << expected.cells_across << ": " << failed_count << " of " << fitted_count
              << " fitted cells fail kTooFewNearbyFaces, share " << static_cast<double>(failed_count) / fitted_count
              << "\n";
    EXPECT_EQ(gathered.first_error, ViscosityError::kTooFewNearbyFaces);
    EXPECT_EQ(failed_count, expected.failed_count);
    EXPECT_EQ(gathered.fitted_cell_count, expected.built_count);
  }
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

// A stretch point stores at most two solids, so a point that reads three distinct free solids is a fault of the builder
// (kInternalFault): no grid of one size reads that, since a cell has two pieces on an axis, but a big cell beside a
// size change has four small-cell pieces on its low z side. The scene is the size-change liquid block (n 8, cells of
// 1/8 m below z 0.5 and of 1/4 m above) with the first big liquid cell that has four z pieces on one side; its first
// three z pieces are closed by hand (open area 0) and each has a tiny free box about its centre, solids 1 to 3. With
// two of them the point builds and stores the lower solid, the second folded; the third makes it fail.
TEST(RatePointsSolids, StretchPointReadingThreeFreeSolids_IsInternalFault) {
  std::unique_ptr<testing::RatePointFixture> fixture = testing::BuildRatePointFixture(
      testing::LiquidBlockInAirSettings{.layout = testing::SceneLayout::kSizeChange, .n = 8, .solids = {}}
  );
  ASSERT_NE(fixture, nullptr);
  const grid::GridTables tables = fixture->staggered_grid().tables(RunOn::kCpu);
  const std::uint32_t cell_places = tables.block_count * static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
  grid::CellPlaceIndex cell{.value = grid::kNoIndex};
  std::vector<grid::FacePlaceIndex> z_pieces;
  for (std::uint32_t place = 0; place < cell_places && cell.value == grid::kNoIndex; ++place) {
    const grid::CellPlaceIndex candidate{.value = place};
    if (!grid::ComputeIsActiveCellPlace(tables, candidate)
        || !(fixture->geometry.cells->data()[place].filled_volume > 0.0)) {
      continue;
    }
    const grid::CellFacePieces pieces = grid::FindFacePieces(tables, candidate);
    std::vector<grid::FacePlaceIndex> found;
    for (int piece = 0; piece < pieces.count; ++piece) {
      if (grid::ToAxis(pieces.faces[piece]) == Axis::kZ) {
        found.push_back(pieces.faces[piece]);
      }
    }
    if (found.size() >= 5) {
      cell = candidate;
      z_pieces = found;
    }
  }
  ASSERT_NE(cell.value, grid::kNoIndex);
  ASSERT_GE(z_pieces.size(), 5U);  // The big cell's side: one piece; the other side: four.
  constexpr std::size_t kClosedPieceCount = 3;
  constexpr contact::SolidMotion kNoMotion{};
  for (std::size_t closed = 0; closed < kClosedPieceCount; ++closed) {
    const grid::FacePlaceIndex face = z_pieces[closed];
    pressure::ToPressureArrays(fixture->pressure_buffers()).face_piece_geometry.data()[face.value].open_area = 0.0;
    const Vec3 centre = grid::ComputeFacePosition(tables, face);
    const contact::Box box = {
        .center = centre,
        .axes = {.xx = 1.0, .xy = 0.0, .xz = 0.0, .yx = 0.0, .yy = 1.0, .yz = 0.0, .zx = 0.0, .zy = 0.0, .zz = 1.0},
        .half_size = {.x = 1e-3, .y = 1e-3, .z = 1e-3},
    };
    const auto solid_entry = static_cast<std::uint32_t>(fixture->scene->solids.size());
    fixture->scene->solids.push_back(contact::ToSolid(box, kNoMotion, solid_entry + 1));
    fixture->scene->solid_slip_length.push_back(0.0);
    fixture->scene->free_solids.push_back({
        .mass = 1.0,
        .inertia_at_start =
            {.xx = 1.0, .xy = 0.0, .xz = 0.0, .yx = 0.0, .yy = 1.0, .yz = 0.0, .zx = 0.0, .zy = 0.0, .zz = 1.0},
        .origin_at_start = centre,
        .solid_entry = solid_entry,
    });
  }
  // Solids 1 and 2 move along +z, so the fold of the second shows in the point's rate_from_solids. Solid 3 stays at
  // rest.
  constexpr double kFirstBoxSpeedZ = 0.7;  // m/s; the stored solid's own motion stays out of rate_from_solids.
  constexpr double kSecondBoxSpeedZ = 0.3;  // m/s; the folded solid adds R . xi_before.
  constexpr std::size_t kMotionValuesPerSolid = 6;
  fixture->scene->free_solid_motion_before_pressure.assign(kMotionValuesPerSolid * kClosedPieceCount, 0.0);
  fixture->scene->free_solid_motion_before_pressure[2] = kFirstBoxSpeedZ;
  fixture->scene->free_solid_motion_before_pressure[kMotionValuesPerSolid + 2] = kSecondBoxSpeedZ;
  const auto build_cell = [&](std::size_t free_solid_count) {
    fixture->scene->free_solids.resize(free_solid_count);
    std::vector<double> cell_viscosity;
    const EdgeShearInputs inputs = fixture->ToStepInputs(cell_viscosity);
    std::array<DeformationRatePoint, 3> points{};
    std::array<PointSolid, 3> solids{};
    std::vector<FaceCoefficient> coefficients(static_cast<std::size_t>(ComputeStretchCoefficientCount(inputs, cell)));
    const RatePointItemResult item = BuildStretchPointsOfCell(
        inputs,
        cell,
        cell_viscosity[cell.value],
        {
            .points = points.data(),
            .coefficients = coefficients.data(),
            .first_coefficient = 0,
            .solids = solids.data(),
        }
    );
    return std::pair{item, std::pair{solids[2], points[2].rate_from_solids}};
  };
  const std::vector<FreeSolidForViscousSolve> all_free_solids = fixture->scene->free_solids;
  const auto [two_item, two_point] = build_cell(2);
  const auto& [two_solid, two_rate_from_solids] = two_point;
  EXPECT_EQ(two_item.error, ViscosityError::kNone);
  EXPECT_EQ(two_solid.solid_index, 1);
  // The second box's piece adds sign x area / open_volume to its V_z coefficient (its arm is 0: the piece centre is the
  // box's origin), so the folded term is that coefficient times its z speed. The stored box adds nothing.
  const grid::FacePlaceIndex second_box_piece = z_pieces[1];
  const double second_box_side_sign = grid::FindCellLow(tables, second_box_piece).value == cell.value ? 1.0 : -1.0;
  const double second_box_coefficient_on_vz = second_box_side_sign * grid::ComputeFaceArea(tables, second_box_piece)
      / fixture->geometry.cells->data()[cell.value].open_volume;
  const double expected_folded_rate = second_box_coefficient_on_vz * kSecondBoxSpeedZ;
  EXPECT_NE(expected_folded_rate, 0.0);
  EXPECT_NEAR(two_rate_from_solids, expected_folded_rate, 1e-12 * std::abs(expected_folded_rate));
  fixture->scene->free_solids = all_free_solids;
  const auto [three_item, three_point] = build_cell(3);
  EXPECT_EQ(three_item.error, ViscosityError::kInternalFault);
  EXPECT_EQ(three_point.first.solid_index, -1);
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::viscosity
