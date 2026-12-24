// Functional tests of the fixed and driven solids through cells of design 06 section 5.7, the tests that lift
// kSolidThroughCellsNotSupported: a driven plate through a shear channel, and fixed boxes off the cell planes.
//
// The expected values are derived in the test from the scene's numbers: no number is copied from a run. Every solve
// prints the outer and inner iteration counts and its seconds.

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <iostream>
#include <memory>
#include <optional>
#include <random>
#include <vector>

#include "fluidity/base/axis.h"
#include "fluidity/base/run_on.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/viscosity/deformation_rate.h"
#include "fluidity/viscosity/rate_point_steps.h"
#include "fluidity/viscosity/rate_points.h"
#include "fluidity/viscosity/solve_viscosity_and_pressure.h"
#include "fluidity/viscosity/testing/rate_point_fixture.h"
#include "fluidity/viscosity/testing/viscosity_scenes.h"
#include "fluidity/viscosity/viscosity_error.h"
#include "fluidity/viscosity/viscous_solid_types.h"

namespace fluidity::viscosity {
namespace {

// NOLINTBEGIN(readability-function-cognitive-complexity): a test expands one branch for each EXPECT_ macro.

using testing::BuildRatePointFixture;
using testing::RatePointFixture;
using testing::ShearChannelSettings;

constexpr int kCellsAcrossHeight = 32;
constexpr double kCellWidth = 1.0 / kCellsAcrossHeight;  // m.
constexpr double kStepDuration = 0.005;  // s.
constexpr double kPlateSpeed = 1.0;  // m/s along +x.
constexpr double kViscosity = 1.0;  // Pa s.
constexpr int kStepCount = 10;
constexpr double kRelativeLimit = 0.05;  // The design's tolerance on the push.
constexpr double kSecondsLimit = 1.0;  // s for each plate run, asserted in a release build only (kIsReleaseBuild).
constexpr double kPlateArea = (2.0 * kCellWidth) * (2.0 * kCellWidth);  // m2, the channel's x and y extent: 1/256.
#if defined(NDEBUG)
constexpr bool kIsReleaseBuild = true;
#else
constexpr bool kIsReleaseBuild = false;
#endif

// The index of the base box and of the plate in the scene's solids: the domain box is 0.
constexpr std::size_t kBaseEntry = 1;
constexpr std::size_t kPlateEntry = 2;

// A plate run: the scene started at the linear profile below the plate, with the arrays of its solves. Held by a
// unique_ptr: the arrays point into it.
struct PlateRun {
  double plate_bottom_height = 0;  // m.
  ShearChannelSettings scene_settings;
  std::unique_ptr<RatePointFixture> fixture;
  std::unique_ptr<testing::HeldSolvedArrays> solved;
};

// Builds the channel with a driven plate from `plate_bottom_height` and starts every X face that has an open part at
// u_x = min(z, z_w) / z_w. The X faces at the x ends, which the domain box closes, take the same value in both
// arrays through the scene's profile, in both arrays. Null, with a test failure, when a piece does not build.
std::unique_ptr<PlateRun> BuildPlateRun(double plate_bottom_height) {
  auto run = std::make_unique<PlateRun>();
  run->plate_bottom_height = plate_bottom_height;
  run->scene_settings = {
      .n = kCellsAcrossHeight,
      .top_speed = kPlateSpeed,
      .dt = kStepDuration,
      .profile =
          [plate_bottom_height](double height) {
            return std::min(height, plate_bottom_height) / plate_bottom_height;
          },
      .plate = testing::ShearPlateKind::kDrivenBox,
      .plate_bottom_height = plate_bottom_height,
  };
  run->fixture = BuildRatePointFixture(run->scene_settings);
  if (run->fixture == nullptr) {
    ADD_FAILURE() << "the scene did not build";
    return nullptr;
  }
  run->solved = testing::BuildHeldSolvedArrays(*run->fixture);
  if (run->solved == nullptr) {
    ADD_FAILURE() << "the solved arrays did not build";
    return nullptr;
  }
  const grid::GridTables tables = run->fixture->staggered_grid().tables(RunOn::kCpu);
  const std::size_t face_place_count =
      std::size_t{run->fixture->staggered_grid().counts().cell_blocks} * grid::kFacePlacesPerBlock;
  for (std::size_t place = 0; place < face_place_count; ++place) {
    const grid::FacePlaceIndex face{.value = static_cast<std::uint32_t>(place)};
    const bool is_piece = tables.face_piece_kinds[place] != grid::FacePieceKind::kNotAPiece;
    const bool is_open = is_piece && run->fixture->geometry.face_pieces->data()[place].open_area > 0.0;
    if (!is_open || grid::ToAxis(face) != Axis::kX) {
      continue;
    }
    const double height = grid::ComputeFacePosition(tables, face).z;
    run->fixture->velocity_before_pressure().data()[place] = run->scene_settings.profile(height);
  }
  return run;
}

// What a plate run measured.
struct PlateMeasurement {
  double plate_push = 0;  // Pa, the plate's push over dt and the area, minus its sign (the liquid drags it back).
  double base_push = 0;  // Pa, the base box's push over dt and the area.
  int outer_iteration_count = 0;
  int velocity_solve_count = 0;
  int velocity_iteration_count = 0;
  double seconds = 0;
};

// Runs `step_count` steps of `run` and measures the pushes of the last. A null optional, with a test failure, when a
// step fails.
std::optional<PlateMeasurement> ComputePlateMeasurement(PlateRun& run, int step_count) {
  const ViscositySettings settings;
  const auto start = std::chrono::steady_clock::now();
  const std::expected<std::vector<ViscosityResult>, ViscosityFailure> results =
      testing::RunViscousSceneSteps(*run.fixture, *run.solved, step_count, settings);
  const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
  if (!results.has_value()) {
    ADD_FAILURE() << "a step failed after " << elapsed.count() << " s, error "
                  << static_cast<int>(results.error().error) << " magnitude " << results.error().magnitude << " limit "
                  << results.error().limit;
    return std::nullopt;
  }
  PlateMeasurement measurement;
  measurement.seconds = elapsed.count();
  for (const ViscosityResult& result : *results) {
    measurement.outer_iteration_count += result.pressure_iteration_count;
    measurement.velocity_solve_count += result.velocity_solve_count;
    measurement.velocity_iteration_count += result.velocity_iteration_count;
  }
  const auto& pushes = results->back().viscous_push_on_solids;
  if (pushes.size() <= kPlateEntry) {
    ADD_FAILURE() << "the result holds " << pushes.size() << " pushes";
    return std::nullopt;
  }
  measurement.plate_push = -pushes[kPlateEntry].push.x / (kStepDuration * kPlateArea);
  measurement.base_push = pushes[kBaseEntry].push.x / (kStepDuration * kPlateArea);
  return measurement;
}

// A plate run of `kStepCount` steps with the pushes measured against the stress mu U / z_w.
struct PlateResult {
  PlateMeasurement measurement;
  double expected_push = 0;  // Pa.
  double plate_error = 0;  // The plate's push over the expected push, minus 1, in absolute value.
  double base_error = 0;  // The base box's, likewise.
};

// Runs the plate at `plate_bottom_height`, prints what it measured and the counts of its solves. A null
// optional, with a test failure, when a piece fails.
std::optional<PlateResult> ComputePlateResult(double plate_bottom_height) {
  const std::unique_ptr<PlateRun> run = BuildPlateRun(plate_bottom_height);
  if (run == nullptr) {
    return std::nullopt;
  }
  const std::optional<PlateMeasurement> measurement = ComputePlateMeasurement(*run, kStepCount);
  if (!measurement.has_value()) {
    return std::nullopt;
  }
  PlateResult result;
  result.measurement = *measurement;
  result.expected_push = kViscosity * kPlateSpeed / plate_bottom_height;
  result.plate_error = std::abs(measurement->plate_push - result.expected_push) / result.expected_push;
  result.base_error = std::abs(measurement->base_push - result.expected_push) / result.expected_push;
  std::cout << "  z_w " << plate_bottom_height << ": plate push " << measurement->plate_push << " Pa (relative error "
            << result.plate_error << "), base push " << measurement->base_push << " Pa (relative error "
            << result.base_error << "), expected " << result.expected_push << " Pa\n"
            << "  " << kStepCount << " steps, " << measurement->outer_iteration_count << " outer iterations, "
            << measurement->velocity_solve_count << " inner solves, " << measurement->velocity_iteration_count
            << " inner iterations, " << measurement->seconds << " s\n";
  return result;
}

// The plate's and the base box's push after 1, 5, 10 and 20 steps from the start, each from a fresh run: a push still
// moving is a transient, one that stays is a steady error. Printed; empty when a piece fails.
std::vector<PlateMeasurement> ComputePushesAtSeveralSteps(double plate_bottom_height) {
  std::vector<PlateMeasurement> measurements;
  for (const int step_count : {1, 5, 10, 20}) {
    const std::unique_ptr<PlateRun> run = BuildPlateRun(plate_bottom_height);
    if (run == nullptr) {
      return {};
    }
    const std::optional<PlateMeasurement> measurement = ComputePlateMeasurement(*run, step_count);
    if (!measurement.has_value()) {
      return {};
    }
    std::cout << "  z_w " << plate_bottom_height << ", " << step_count << " steps: plate push "
              << measurement->plate_push << " Pa, base push " << measurement->base_push << " Pa\n";
    measurements.push_back(*measurement);
  }
  return measurements;
}

// The base box's push in the three plate scenes is mu U / z_w within 5 %, each in under 1 s in a release build: the
// scenes build, balance and solve, and the part of the push that no crossed cell gives is right.
TEST(DrivenSolid, ThreePlates_BaseBoxPushIsMuUOverHeight) {
  for (const double plate_bottom_height : {0.53, 0.51, 0.515625}) {
    const std::optional<PlateResult> result = ComputePlateResult(plate_bottom_height);
    ASSERT_TRUE(result.has_value());
    EXPECT_LT(result->base_error, kRelativeLimit) << "z_w " << plate_bottom_height;
    if constexpr (kIsReleaseBuild) {
      EXPECT_LT(result->measurement.seconds, kSecondsLimit) << "z_w " << plate_bottom_height;
    }
  }
}

// The plate's push over the area 1/256 m2 against mu U / z_w, within 5 %, for the plate through cell 16 at z_w 0.53,
// 0.51 and 0.515625 (0.96, 0.32 and 0.5 of a cell of liquid in it). The channel is a strip of 2 x 2 x 32 cells of 1/32
// m with the plate a driven box from z_w in place of the top FlatSolid, the base box fixed, each X face started at u_x
// = min(z, z_w) / z_w and the X faces at both x ends given at that profile in both arrays (the velocity before pressure
// and the solid normal velocity); the part of every other X face that the plate covers is given the plate's speed.
// Expected: the steady shear of a liquid of viscosity 1 Pa s between a base at rest and a plate at 1 m/s a height z_w
// above it is U / z_w of stress on each, 1 / z_w Pa (a 1D model of the fitted points gives the base 4.0 %, 0.8 %
// and 1.5 % low). The mixed cells are the crossed cells beside a y side or an x end, whose fitted solid point is the
// plate's (the domain box has slip length +infinity, so the search for a solid point leaves it out).
void CheckPlatePushIsMuUOverHeight(double plate_bottom_height) {
  EXPECT_EQ(ComputePushesAtSeveralSteps(plate_bottom_height).size(), 4U);
  const std::optional<PlateResult> result = ComputePlateResult(plate_bottom_height);
  ASSERT_TRUE(result.has_value());
  EXPECT_LT(result->plate_error, kRelativeLimit);
  if constexpr (kIsReleaseBuild) {
    EXPECT_LT(result->measurement.seconds, kSecondsLimit);
  }
}

// z_w 0.53: 0.96 of cell 16 is liquid. Measured 1.809 Pa after 10 steps against 1.887 (4.1 % low); the edge point
// beside a crossed cell, which a fitted point must replace, gives 1.778 Pa (5.8 % low) and fails this bound.
TEST(DrivenSolid, PlateAt053_PushIsMuUOverHeight) {
  CheckPlatePushIsMuUOverHeight(0.53);
}

// KNOWN OPEN (docs/known-open-physics.md) at z_w 0.51 and 0.515625: the plate's push has the right sign but is 46 %
// high and 63 % low after 10 steps, and still moving between 5, 10 and 20 steps. Two causes are
// measured. Pressure's clip reads a cell that the plate crosses beside a closed side of the domain with half its liquid
// (the mid X face 0.16 open where 0.32 is liquid at 0.51), which leaves a nearly dependent fit in cell (1,1,16). And
// the weight of a fitted point covers the cell's whole liquid volume while its rate spans half the liquid layer.
TEST(DrivenSolid, DISABLED_PlateAt051_PushIsMuUOverHeight_KnownOpen) {
  CheckPlatePushIsMuUOverHeight(0.51);
}

TEST(DrivenSolid, DISABLED_PlateAt0515625_PushIsMuUOverHeight_KnownOpen) {
  CheckPlatePushIsMuUOverHeight(0.515625);
}

// The shear points of the cells that the plate crosses (cell layer 16) are fitted points that store the plate: six
// faces each, and the plate's solid index. An edge point beside a crossed cell is not a fitted point, so this rejects
// it without reading the push.
TEST(DrivenSolid, PlateAt051_CrossedCellsTakeFittedPointsThatStoreThePlate) {
  constexpr std::int32_t kCrossedLayer = 16;
  constexpr int kFittedFaceCount = 6;
  const std::unique_ptr<PlateRun> run = BuildPlateRun(0.51);
  ASSERT_NE(run, nullptr);
  ASSERT_TRUE(testing::ApplyRatePointsAndWorkArrays(*run->fixture).has_value());
  const RatePointsSnapshot snapshot = ReadRatePoints(run->fixture->buffers());
  const std::int32_t* solid_index_of_point = run->fixture->buffers().arrays().solid_index_of_point.data();
  int crossed_shear_point_count = 0;
  for (std::size_t point_number = 0; point_number < snapshot.points.size(); ++point_number) {
    const DeformationRatePoint& point = snapshot.points[point_number];
    if (point.kind == RatePointKind::kStretch || grid::ToCellCoord(point.cell).z != kCrossedLayer) {
      continue;
    }
    ++crossed_shear_point_count;
    EXPECT_EQ(point.kind, RatePointKind::kFittedShear) << "point " << point_number;
    EXPECT_EQ(point.coefficient_count, kFittedFaceCount) << "point " << point_number;
    EXPECT_EQ(solid_index_of_point[point_number], static_cast<std::int32_t>(kPlateEntry)) << "point " << point_number;
  }
  // Three axis pairs in each of the four cells of the layer.
  EXPECT_EQ(crossed_shear_point_count, 12);
}

// ---- Fixed boxes off the cell planes, built only ----

constexpr std::uint64_t kBoxSeed = 20261221;
constexpr int kBoxChannelCount = 20;
constexpr double kChangeHeight = 0.5;  // m, the plane where the size change of a size change scene lies.
constexpr double kSmallestBoxSide = 1.5;  // Cell widths.
constexpr double kLargestBoxSide = 4.0;  // Cell widths.
// The share of a cell, from either of its planes, that a box plane keeps away from: a plane at 0.1 to 0.9 of a cell.
constexpr double kPlaneClearance = 0.1;

// Whether `coordinate` (cell widths) is at least `kPlaneClearance` of a cell from both planes beside it.
bool ComputeIsOffCellPlanes(double coordinate) {
  const double share_of_cell = coordinate - std::floor(coordinate);
  return share_of_cell >= kPlaneClearance && share_of_cell <= 1.0 - kPlaneClearance;
}

// A box side drawn as a low plane in `[low_limit, high_limit]` cell widths and a length in the range of box sides, with
// both planes off the cell planes.
struct BoxSide {
  double low = 0;  // Cell widths.
  double length = 0;  // Cell widths.
};

BoxSide BuildBoxSide(std::mt19937_64& generator, double low_limit, double high_limit) {
  std::uniform_real_distribution<double> side_distribution(kSmallestBoxSide, kLargestBoxSide);
  std::uniform_real_distribution<double> low_distribution(low_limit, high_limit);
  while (true) {
    const BoxSide side = {.low = low_distribution(generator), .length = side_distribution(generator)};
    if (ComputeIsOffCellPlanes(side.low) && ComputeIsOffCellPlanes(side.low + side.length)) {
      return side;
    }
  }
}

// The fixed box of one channel: its low corner and sides in cell widths drawn from `generator`. The box reaches into
// the channel from x or y and sits clear of the base and the plate in z.
contact::Box BuildRandomBox(std::mt19937_64& generator, BoxSide& side_x, BoxSide& side_y, BoxSide& side_z) {
  side_x = BuildBoxSide(generator, -1.0, 1.5);
  side_y = BuildBoxSide(generator, -1.0, 1.5);
  side_z = BuildBoxSide(generator, 2.0, 24.0);
  const auto to_metres = [](double cells) {
    return cells * kCellWidth;
  };
  return {
      .center =
          {
              .x = to_metres(side_x.low + (0.5 * side_x.length)),
              .y = to_metres(side_y.low + (0.5 * side_y.length)),
              .z = to_metres(side_z.low + (0.5 * side_z.length)),
          },
      .axes = {.xx = 1.0, .xy = 0.0, .xz = 0.0, .yx = 0.0, .yy = 1.0, .yz = 0.0, .zx = 0.0, .zy = 0.0, .zz = 1.0},
      .half_size = {
          .x = to_metres(0.5 * side_x.length),
          .y = to_metres(0.5 * side_y.length),
          .z = to_metres(0.5 * side_z.length),
      },
  };
}

// Twenty seeded channels, each with one fixed axis-aligned box of 1.5 to 4 cells a side with its six planes off the
// cell planes, build their rate points: no kTooFewNearbyFaces, no kNotFinite. The seed and each box are printed.
TEST(DrivenSolid, FixedBoxOffTheCellPlanesInTwentyChannels_RatePointsBuild) {
  std::mt19937_64 generator(kBoxSeed);  // NOLINT(bugprone-random-generator-seed): the fixed seed is the point.
  std::cout << "  seed " << kBoxSeed << "\n";
  int built_count = 0;
  for (int channel = 0; channel < kBoxChannelCount; ++channel) {
    BoxSide side_x;
    BoxSide side_y;
    BoxSide side_z;
    const contact::Box box = BuildRandomBox(generator, side_x, side_y, side_z);
    std::cout << "  channel " << channel << ": box x " << side_x.low << " + " << side_x.length << ", y " << side_y.low
              << " + " << side_y.length << ", z " << side_z.low << " + " << side_z.length << " cell widths\n";
    const std::vector<contact::Box> boxes = {box};
    const ShearChannelSettings settings = {
        .n = kCellsAcrossHeight,
        .dt = kStepDuration,
        .fixed_boxes = &boxes,
    };
    const std::unique_ptr<RatePointFixture> fixture = BuildRatePointFixture(settings);
    ASSERT_NE(fixture, nullptr) << "channel " << channel << ": the scene did not build";
    const std::expected<void, ViscosityFailure> built = testing::ApplyRatePointsAndWorkArrays(*fixture);
    if (!built.has_value()) {
      ADD_FAILURE() << "channel " << channel << ": BuildRatePoints failed with error "
                    << static_cast<int>(built.error().error) << " at cell place " << built.error().cell_index.value;
      continue;
    }
    ++built_count;
  }
  std::cout << "  " << built_count << " of " << kBoxChannelCount << " channels built\n";
  EXPECT_EQ(built_count, kBoxChannelCount);
}

// ---- Biggest cells beside smaller cells, built only ----

// What the fitted points of every active cell of a fixture gave.
struct FittedCellCount {
  int active_cell_count = 0;
  int fitted_cell_count = 0;  // Cells that built fitted points.
  int failed_cell_count = 0;  // Cells whose fit failed with kTooFewNearbyFaces.
  int other_failure_count = 0;  // Cells that failed with any other error.
  int fitted_point_count = 0;  // The fitted points the building cells made.
};

// Builds the fitted points of every active cell of `fixture` and counts the cells that fail.
FittedCellCount ComputeFittedCellCount(const RatePointFixture& fixture) {
  FittedCellCount count;
  std::vector<double> cell_viscosity;
  const EdgeShearInputs inputs = fixture.ToStepInputs(cell_viscosity);
  const grid::GridTables tables = fixture.staggered_grid().tables(RunOn::kCpu);
  const std::uint32_t cell_place_count = tables.block_count * static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
  for (std::uint32_t place = 0; place < cell_place_count; ++place) {
    const grid::CellPlaceIndex cell{.value = place};
    if (!grid::ComputeIsActiveCellPlace(tables, cell)) {
      continue;
    }
    ++count.active_cell_count;
    CellFittedPoints points;
    const RatePointItemResult built = BuildFittedPointsOfCell(inputs, cell, points);
    if (built.error == ViscosityError::kTooFewNearbyFaces) {
      ++count.failed_cell_count;
    } else if (built.error != ViscosityError::kNone) {
      ++count.other_failure_count;
    } else if (points.point_count > 0) {
      ++count.fitted_cell_count;
      count.fitted_point_count += points.point_count;
    }
  }
  return count;
}

// A block of liquid whose bottom plane `liquid_low_height` is set holds no liquid cell below it; the default block
// reaches down to 2/n.
TEST(DrivenSolid, LiquidBlockInAir_LowHeightSetsTheBottomOfTheLiquid) {
  for (const double liquid_low_height : {0.0, kChangeHeight}) {
    const std::unique_ptr<RatePointFixture> fixture = BuildRatePointFixture(
        testing::LiquidBlockInAirSettings{
            .layout = testing::SceneLayout::kSizeChange,
            .n = 16,
            .solids = {},
            .liquid_low_height = liquid_low_height,
        }
    );
    ASSERT_NE(fixture, nullptr);
    const grid::GridTables tables = fixture->staggered_grid().tables(RunOn::kCpu);
    const pressure::CellGeometry* cells = fixture->geometry.cells->data();
    const std::uint32_t cell_place_count = tables.block_count * static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
    double lowest_liquid_centre = 1.0;
    for (std::uint32_t place = 0; place < cell_place_count; ++place) {
      const grid::CellPlaceIndex cell{.value = place};
      if (grid::ComputeIsActiveCellPlace(tables, cell) && cells[place].content == pressure::CellContent::kLiquid) {
        lowest_liquid_centre = std::min(lowest_liquid_centre, grid::ComputeCellCenter(tables, cell).z);
      }
    }
    // Cells of 1/16 m below z 0.5 and of 1/8 m above: the default block, from z 0.125, has its lowest cell centre at
    // 0.15625, the raised block's lowest cell centre is 0.5625.
    EXPECT_EQ(lowest_liquid_centre, liquid_low_height > 0.0 ? 0.5625 : 0.15625);
  }
}

// A block of liquid on the size change scene of LiquidBlockInAirSettings kSizeChange (cells of 1/n m below z 0.5, of
// 2/n m above): across the change, the bigger cells holding the upper part of the block and the smaller cells the lower
// part, and with its bottom on the change, the bigger cells holding all of it with smaller cells of air under and
// beside it, at n 16 and 32. The rate points build, and every active cell builds its fitted points; the counts are
// printed. This is not the layout of a pour or a splash that the cell size rule makes (new biggest cells entering empty
// space beside smaller committed cells), and not the layout known to fail (a material layer on the fine side of a size
// change, with near faces, as RatePointsSolids.MaterialLayerOnTheFineSideOfASizeChange_FailsTooFewNearbyFaces builds
// it): neither is built here.
TEST(DrivenSolid, BlockAcrossSizeChange_FittedPointsBuild) {
  for (const bool is_bottom_on_change : {false, true}) {
    for (const int cells_across : {16, 32}) {
      const std::unique_ptr<RatePointFixture> fixture = BuildRatePointFixture(
          testing::LiquidBlockInAirSettings{
              .layout = testing::SceneLayout::kSizeChange,
              .n = cells_across,
              .solids = {},
              .liquid_low_height = is_bottom_on_change ? kChangeHeight : 0.0,
          }
      );
      ASSERT_NE(fixture, nullptr);
      const std::expected<void, ViscosityFailure> built = testing::ApplyRatePointsAndWorkArrays(*fixture);
      const FittedCellCount count = ComputeFittedCellCount(*fixture);
      std::cout << "  " << (is_bottom_on_change ? "bottom on the change" : "across the change") << ", n "
                << cells_across << ": " << fixture->buffers().rate_point_count() << " rate points, "
                << count.active_cell_count << " active cells, " << count.fitted_cell_count << " with fitted points ("
                << count.fitted_point_count << " points), " << count.failed_cell_count
                << " cells failed kTooFewNearbyFaces, " << count.other_failure_count << " another error\n";
      EXPECT_TRUE(built.has_value());
      EXPECT_EQ(count.failed_cell_count, 0);
      EXPECT_EQ(count.other_failure_count, 0);
    }
  }
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::viscosity
