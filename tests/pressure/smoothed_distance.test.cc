// Functional test: the cell liquid moments and the smoothed particle distance of a call of ComputeDistanceToSurface.
//
// The smoothed distance at a point is read from the liquid of the cells within 4 widths of it (see
// pressure/smoothed_distance_math.h). Here it is checked where the answer is known: a flat surface of whole cells of
// liquid, a point with no liquid in reach, a record of a fine cell beside coarse cells, and the sums of the moments of
// a block, in a scene of particles of pressure/testing/distance_to_surface_scenes.h.
//
// Which wrong implementation each test rejects: a smoothed distance that reads the liquid of a ball of another radius
// or another weight, that adds a cell twice or leaves one out, gives other values on the flat surface (the numbers are
// from a separate model of the profile); a radius from the width of the coarse cell instead of the record's cell gives
// other values at a size step; moments that put a particle in another cell, or add a volume other than (w / 2)^3, give
// another sum for a block; a non-finite position that is not reported with the key of the moments pass gives another
// failure.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <memory>
#include <span>
#include <utility>
#include <vector>

#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/cell_corners.h"
#include "fluidity/grid/find_cell_at.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particles_try.h"
#include "fluidity/pressure/distance_to_surface_steps.h"
#include "fluidity/pressure/liquid_surface.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/smoothed_distance_math.h"
#include "fluidity/pressure/surface_tension.h"
#include "fluidity/pressure/testing/distance_to_surface_scenes.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

// clang-tidy: each ASSERT_ and EXPECT_ macro expands to a branch, and the tests check many places in loops.
// NOLINTBEGIN(readability-function-cognitive-complexity)

constexpr double kCellWidth = 0.05;  // m.
constexpr double kSurfaceTension = 0.0728;  // N/m.
constexpr double kValueTolerance = 1e-12;  // m: the model sums in another order.

// A scene and its call, with the moments pass run over every cell place of the grid.
struct MomentsScene {
  std::unique_ptr<DistanceScene> scene;
  std::unique_ptr<ReplayCall> replay;
};

// Builds the scene of `distance_case` on the CPU and runs the moments pass of its call. Null members when a build
// fails.
MomentsScene BuildMomentsScene(const DistanceCase& distance_case) {
  MomentsScene built;
  std::expected<std::unique_ptr<DistanceScene>, PressureFailure> scene = BuildDistanceScene(RunOn::kCpu, distance_case);
  EXPECT_TRUE(scene.has_value()) << distance_case.name;
  if (!scene.has_value()) {
    return built;
  }
  built.scene = std::move(*scene);
  std::expected<std::unique_ptr<ReplayCall>, PressureFailure> replay = BuildReplayCall(*built.scene);
  EXPECT_TRUE(replay.has_value()) << distance_case.name;
  if (!replay.has_value()) {
    return built;
  }
  built.replay = std::move(*replay);
  const std::uint64_t place_count = std::uint64_t{built.replay->call.tables.block_count} * grid::kCellPlacesPerBlock;
  for (std::uint64_t place = 0; place < place_count; ++place) {
    const CellMomentsResult moments = ComputeCellMomentsAt(built.replay->call, place);
    EXPECT_EQ(moments.error, PressureError::kNone) << distance_case.name << " place " << place;
    built.replay->call.cell_liquid_moments[place] = moments.moments;
  }
  return built;
}

// Sixteen cells of 0.05 m on each axis, 8 particles in each cell below 0.4 m: eight layers of liquid under a flat
// surface at z = 0.4 m, 0.4 m from every side wall, so the ball of 4 widths (0.2 m) around a point above the middle of
// the top reaches no wall and the liquid below it reaches down to 0.075 m at the deepest point read.
DistanceCase BuildFlatLiquidCase() {
  return {
      .name = "FlatLiquid",
      .grid_kind = DistanceGridKind::kBox,
      .box_cell_width = kCellWidth,
      .box_cell_counts = {.x = 16, .y = 16, .z = 16},
      .z_limit = 0.4,
      .material_is_counted = {1, 1},
      .material_index = kAllLiquidMaterials,
      .surface_tension_max = kSurfaceTension,
      .drops = {},
  };
}

// The smoothed distance of the flat liquid at the heights `height_in_widths` above its surface, over the middle of the
// box shifted by (`shift_x`, `shift_y`) widths, in m, from a model that sums the weight of the 16 x 16 x 8 cell
// centroids in the same formula (bisection of the flat profile with 60 steps), in Python doubles. Values copied here:
struct FlatValue {
  double shift_x_in_widths;
  double shift_y_in_widths;
  double height_in_widths;  // Above the surface, negative inside.
  double smoothed_distance;  // m.
};

const std::array<FlatValue, 16> kFlatValues = {
    FlatValue{
        .shift_x_in_widths = 0.0,
        .shift_y_in_widths = 0.0,
        .height_in_widths = -2.5,
        .smoothed_distance = -0.12875467723651898,
    },
    FlatValue{
        .shift_x_in_widths = 0.0,
        .shift_y_in_widths = 0.0,
        .height_in_widths = -1.5,
        .smoothed_distance = -0.07559221884257816,
    },
    FlatValue{
        .shift_x_in_widths = 0.0,
        .shift_y_in_widths = 0.0,
        .height_in_widths = -0.5,
        .smoothed_distance = -0.023671945919061688,
    },
    FlatValue{
        .shift_x_in_widths = 0.0,
        .shift_y_in_widths = 0.0,
        .height_in_widths = 0.0,
        .smoothed_distance = 0.002171952214491796,
    },
    FlatValue{
        .shift_x_in_widths = 0.0,
        .shift_y_in_widths = 0.0,
        .height_in_widths = 0.5,
        .smoothed_distance = 0.02833546345532876,
    },
    FlatValue{
        .shift_x_in_widths = 0.0,
        .shift_y_in_widths = 0.0,
        .height_in_widths = 1.5,
        .smoothed_distance = 0.08138206199089558,
    },
    FlatValue{
        .shift_x_in_widths = 0.0,
        .shift_y_in_widths = 0.0,
        .height_in_widths = 2.5,
        .smoothed_distance = 0.13893974442344473,
    },
    FlatValue{
        .shift_x_in_widths = 0.0,
        .shift_y_in_widths = 0.0,
        .height_in_widths = 2.96,
        .smoothed_distance = 0.16732126502361744,
    },
    FlatValue{
        .shift_x_in_widths = 0.3,
        .shift_y_in_widths = 0.2,
        .height_in_widths = -2.5,
        .smoothed_distance = -0.12880303964125278,
    },
    FlatValue{
        .shift_x_in_widths = 0.3,
        .shift_y_in_widths = 0.2,
        .height_in_widths = -1.5,
        .smoothed_distance = -0.07565512079436143,
    },
    FlatValue{
        .shift_x_in_widths = 0.3,
        .shift_y_in_widths = 0.2,
        .height_in_widths = -0.5,
        .smoothed_distance = -0.023719821689199058,
    },
    FlatValue{
        .shift_x_in_widths = 0.3,
        .shift_y_in_widths = 0.2,
        .height_in_widths = 0.0,
        .smoothed_distance = 0.002174473977326207,
    },
    FlatValue{
        .shift_x_in_widths = 0.3,
        .shift_y_in_widths = 0.2,
        .height_in_widths = 0.5,
        .smoothed_distance = 0.028302638702204466,
    },
    FlatValue{
        .shift_x_in_widths = 0.3,
        .shift_y_in_widths = 0.2,
        .height_in_widths = 1.5,
        .smoothed_distance = 0.08137165956130854,
    },
    FlatValue{
        .shift_x_in_widths = 0.3,
        .shift_y_in_widths = 0.2,
        .height_in_widths = 2.5,
        .smoothed_distance = 0.1389400470982276,
    },
    FlatValue{
        .shift_x_in_widths = 0.3,
        .shift_y_in_widths = 0.2,
        .height_in_widths = 2.96,
        .smoothed_distance = 0.1673214786654881,
    },
};

TEST(ComputeSmoothedDistance, FlatLiquid_IsTheDistanceWithTheFlatSurfaceError) {
  // The error against the exact height is +0.04 w at the surface, +0.13 w at 1.5 w out, +0.28 w at 2.5 w out and 0.39 w
  // at 2.96 w, the farthest point of an air cell, and -0.08 w at 2.5 w inside: smooth, so the gradient length of a
  // field of the 18 points stays within 0.95 to 1.06.
  const MomentsScene built = BuildMomentsScene(BuildFlatLiquidCase());
  ASSERT_NE(built.replay, nullptr);
  const DistanceToSurfaceCall& call = built.replay->call;
  constexpr double kSurfaceHeight = 0.4;  // m.
  constexpr double kMiddle = 0.4;  // m, the middle of the box on x and y.
  for (const FlatValue& value : kFlatValues) {
    const Vec3 point = {
        .x = kMiddle + (value.shift_x_in_widths * kCellWidth),
        .y = kMiddle + (value.shift_y_in_widths * kCellWidth),
        .z = kSurfaceHeight + (value.height_in_widths * kCellWidth),
    };
    const DistanceResult result =
        ComputeSmoothedDistanceAt(call, point, kSmoothingRadiusInWidths * kCellWidth, MirrorBox{});
    ASSERT_EQ(result.error, PressureError::kNone);
    EXPECT_NEAR(result.distance, value.smoothed_distance, kValueTolerance) << value.height_in_widths;
    const double error_in_widths = (result.distance / kCellWidth) - value.height_in_widths;
    EXPECT_GT(error_in_widths, -0.1) << value.height_in_widths;
    EXPECT_LT(error_in_widths, 0.4) << value.height_in_widths;
  }
}

TEST(ComputeSmoothedDistance, NoLiquidWithinRadius_IsPlusRadius) {
  const MomentsScene built = BuildMomentsScene(BuildFlatLiquidCase());
  ASSERT_NE(built.replay, nullptr);
  // 5 widths above the surface: the nearest liquid centroid, in the top layer, is 5.5 widths away, past the 4 of the
  // radius.
  const Vec3 point = {.x = 0.4, .y = 0.4, .z = 0.4 + (5.0 * kCellWidth)};
  const DistanceResult result =
      ComputeSmoothedDistanceAt(built.replay->call, point, kSmoothingRadiusInWidths * kCellWidth, MirrorBox{});
  ASSERT_EQ(result.error, PressureError::kNone);
  EXPECT_EQ(result.distance, kSmoothingRadiusInWidths * kCellWidth);
}

TEST(ComputeDistanceToSurface, RecordsAcrossASizeStep_UseTheRecordCellsWidthForTheRadius) {
  // The grid of two size levels (cells of 0.2 m, and 0.1 m for the 8 cells split around the middle) with every liquid
  // counted and a surface tension: each record is the smoothed distance with the radius of 4 widths of its own cell,
  // 0.8 m for a big cell and 0.4 m for a small one, over the cells of every size level in reach. A record of a small
  // cell read with the radius of a big cell differs, so the test would see a radius from the wrong cell.
  const DistanceCase distance_case = BuildDistanceCases()[3];
  ASSERT_EQ(distance_case.name, "TwoSizeLevelsAllLiquidsWithTension");
  std::expected<std::unique_ptr<DistanceScene>, PressureFailure> scene = BuildDistanceScene(RunOn::kCpu, distance_case);
  ASSERT_TRUE(scene.has_value());
  const grid::GridTables tables = (*scene)->grid->tables(RunOn::kCpu);
  const std::expected<SurfaceDistances, PressureFailure> distances =
      ComputeDistanceToSurface(BuildDistanceInputs(**scene), *(*scene)->held.buffers);
  ASSERT_TRUE(distances.has_value());
  std::expected<std::unique_ptr<ReplayCall>, PressureFailure> replay = BuildReplayCall(**scene);
  ASSERT_TRUE(replay.has_value());
  const std::vector<CellLiquidMoments> moments = BuildMomentsByScan((*replay)->fields, (*replay)->is_read, tables);
  std::size_t small_cell_record_count = 0;
  std::size_t big_cell_record_count = 0;
  std::size_t radius_matters_count = 0;
  for (const DistancesAtCurvaturePoints& record : distances->around_surface_cells) {
    const double cell_width =
        grid::ComputeCellWidth(tables.frame, grid::ToSizeLevel(tables, grid::ToCellBlockIndex(record.cell_index)));
    const Vec3 centre = grid::ComputeCellCenter(tables, record.cell_index);
    const double expected =
        ComputeSmoothedDistanceByScan(moments, tables, centre, kSmoothingRadiusInWidths * cell_width);
    EXPECT_NEAR(record.centre_distance, expected, kValueTolerance) << "cell place " << record.cell_index.value;
    const bool is_small_cell = cell_width < tables.frame.biggest_cell_width;
    small_cell_record_count += is_small_cell ? 1U : 0U;
    big_cell_record_count += is_small_cell ? 0U : 1U;
    const double with_big_radius = ComputeSmoothedDistanceByScan(
        moments,
        tables,
        centre,
        kSmoothingRadiusInWidths * tables.frame.biggest_cell_width
    );
    radius_matters_count += (is_small_cell && std::abs(with_big_radius - expected) > 1e-6) ? 1U : 0U;
  }
  EXPECT_GT(small_cell_record_count, 0U);
  EXPECT_GT(big_cell_record_count, 0U);
  EXPECT_GT(radius_matters_count, 0U);
}

TEST(ComputeCellMomentsAt, EightParticlesInEachCell_SumToTheVolumeOfTheParticlesOfTheBlock) {
  // Cells of 0.125 m: a particle has the volume (0.0625 m)^3 = 2^-12 m3, a power of two, so every sum of the 8
  // particles of a cell, and of the 64 cells of a block, is exact. A block of 4 x 4 x 4 cells below the liquid's top
  // holds 512 particles, 512 x 2^-12 = 0.125 m3, the volume of the cells; the moment of a lattice cell is 0 (the
  // particles stand at +-w / 4 on each axis, balanced about the centre).
  const DistanceCase distance_case = {
      .name = "ExactMoments",
      .grid_kind = DistanceGridKind::kBox,
      .box_cell_width = 0.125,
      .box_cell_counts = {.x = 8, .y = 8, .z = 8},
      .z_limit = 0.5,
      .material_is_counted = {1, 1},
      .material_index = kAllLiquidMaterials,
      .surface_tension_max = kSurfaceTension,
      .drops = {},
  };
  const MomentsScene built = BuildMomentsScene(distance_case);
  ASSERT_NE(built.replay, nullptr);
  const DistanceToSurfaceCall& call = built.replay->call;
  constexpr double kParticleVolume = 1.0 / 4096.0;  // m3.
  std::size_t liquid_block_count = 0;
  for (std::uint32_t block = 0; block < call.tables.block_count; ++block) {
    double block_volume = 0.0;
    double largest_moment = 0.0;
    for (int place = 0; place < grid::kCellPlacesPerBlock; ++place) {
      const CellLiquidMoments& moments =
          call.cell_liquid_moments[(std::uint64_t{block} * grid::kCellPlacesPerBlock) + place];
      block_volume += moments.liquid_volume;
      largest_moment = std::max({
          largest_moment,
          std::abs(moments.liquid_moment.x),
          std::abs(moments.liquid_moment.y),
          std::abs(moments.liquid_moment.z),
      });
    }
    const std::uint64_t particle_count = call.fields[0].group_begin[block + 1] - call.fields[0].group_begin[block];
    EXPECT_EQ(block_volume, static_cast<double>(particle_count) * kParticleVolume) << "block " << block;
    EXPECT_EQ(largest_moment, 0.0) << "block " << block;
    liquid_block_count += particle_count > 0 ? 1U : 0U;
  }
  EXPECT_GT(liquid_block_count, 0U);
}

TEST(ComputeDistanceToSurface, ParticleNotFinite_FailsWithTheKeyOfTheMomentsPass) {
  // One particle of the flat liquid has an x that is NaN: its cell's moments are not finite, the moments pass runs
  // before every other pass, and the failure names that cell place and is not finite. A call without curvature cells
  // reads no moments, so the same particle fails there in the corner pass (the step tests cover that).
  const DistanceCase distance_case = BuildFlatLiquidCase();
  std::expected<std::unique_ptr<DistanceScene>, PressureFailure> scene = BuildDistanceScene(RunOn::kCpu, distance_case);
  ASSERT_TRUE(scene.has_value());
  const auto fields = particles::BuildFieldsToRead((*scene)->eighths->particles_try, 0, (*scene)->grid->all_blocks());
  ASSERT_TRUE(fields.has_value());
  ASSERT_GT(fields->particle_count, std::size_t{100});
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast): the read form only promises not to change the arrays; the
  // test makes an input a call cannot be given otherwise.
  auto* positions = const_cast<Vec3*>(fields->position);
  positions[fields->particle_count / 2].x = std::numeric_limits<double>::quiet_NaN();
  std::expected<std::unique_ptr<ReplayCall>, PressureFailure> replay = BuildReplayCall(**scene);
  ASSERT_TRUE(replay.has_value());
  std::uint64_t first_failing_place = ~std::uint64_t{0};
  const std::uint64_t place_count = std::uint64_t{(*replay)->call.tables.block_count} * grid::kCellPlacesPerBlock;
  for (std::uint64_t place = 0; place < place_count && first_failing_place == ~std::uint64_t{0}; ++place) {
    if (ComputeCellMomentsAt((*replay)->call, place).error == PressureError::kNotFinite) {
      first_failing_place = place;
    }
  }
  ASSERT_NE(first_failing_place, ~std::uint64_t{0});
  EXPECT_EQ(
      ApplyCellMomentsPassAt((*replay)->call, first_failing_place),
      ComputeDistanceFailureKey(kPassCellMoments, first_failing_place, 0)
  );

  const std::expected<SurfaceDistances, PressureFailure> distances =
      ComputeDistanceToSurface(BuildDistanceInputs(**scene), *(*scene)->held.buffers);
  ASSERT_FALSE(distances.has_value());
  EXPECT_EQ(distances.error().error, PressureError::kNotFinite);
  EXPECT_EQ(distances.error().cell_index.value, first_failing_place);
}

// ---- The smoothing beside the walls of a closed box (Task 55b): the mirror across a wall ----

constexpr double kWallValueTolerance = 1e-12;  // m: a reflection across a grid plane maps the lattice onto itself.
constexpr double kBoxSide = 0.8;  // m, the 16 cells of the flat liquid case.

// The 19 distances of the record of the cell that holds `position`, in the order of a record: the centre, then the 18
// curvature points, from ComputeCurvatureValueAt (which finds the mirror box of the cell itself).
std::array<double, kCurvatureValueCount> ReadRecordValues(const DistanceToSurfaceCall& call, Vec3 position) {
  std::array<double, kCurvatureValueCount> values{};
  const grid::CellPlaceIndex cell = grid::FindCellAt(call.tables, position);
  EXPECT_NE(cell.value, grid::kNoIndex);
  if (cell.value == grid::kNoIndex) {
    return values;
  }
  for (int value = 0; value < kCurvatureValueCount; ++value) {
    const DistanceResult result = ComputeCurvatureValueAt(call, cell.value, value);
    EXPECT_EQ(result.error, PressureError::kNone) << "value " << value;
    values[static_cast<std::size_t>(value)] = result.distance;
  }
  return values;
}

// Writes the solid distance of the scene's call (m, at every corner place of the grid) from a function of the corner's
// position, replacing the absent solid the scene was built with.
template <typename SolidFunction>
void WriteSolidDistance(MomentsScene& built, SolidFunction distance_to_solid) {
  const grid::GridTables& tables = built.replay->call.tables;
  for (std::size_t place = 0; place < built.replay->corner_distance_to_solid.size(); ++place) {
    const Vec3 position = grid::ComputeCornerPosition(tables, {.value = static_cast<std::uint32_t>(place)});
    built.replay->corner_distance_to_solid[place] = distance_to_solid(position);
  }
}

// The flat liquid case in a box of `cell_counts` cells with a surface at `z_limit` m, with the walls of an open-top box
// on the four sides and the floor as the solid (sheets on the grid edge, the top edge open).
DistanceCase BuildFlatLiquidInClosedBox(const grid::CellCoord& cell_counts, double z_limit) {
  DistanceCase distance_case = BuildFlatLiquidCase();
  distance_case.name = "FlatLiquidInClosedBox";
  distance_case.box_cell_counts = cell_counts;
  distance_case.z_limit = z_limit;
  distance_case.has_closed_box = true;
  return distance_case;
}

// The largest |a - b| over the 19 values of two records, in m.
double ComputeLargestRecordDifference(
    const std::array<double, kCurvatureValueCount>& first,
    const std::array<double, kCurvatureValueCount>& second
) {
  double largest = 0.0;
  for (std::size_t value = 0; value < first.size(); ++value) {
    largest = std::max(largest, std::abs(first[value] - second[value]));
  }
  return largest;
}

// The curvature of a record in 1/m, from its 19 values, at cell width kCellWidth.
double ComputeCurvatureOfRecord(const std::array<double, kCurvatureValueCount>& values) {
  double curvature = 0.0;
  const PressureError error = ComputeSurfaceCurvature(values[0], values.data() + 1, kCellWidth, &curvature);
  EXPECT_EQ(error, PressureError::kNone);
  return curvature;
}

// The record of the top liquid cell of column (`column_x`, `column_y`) of cells of the box of 0.05 m cells whose
// liquid surface is at `z_limit`, and the air cell above it.
struct TopRecords {
  std::array<double, kCurvatureValueCount> liquid;
  std::array<double, kCurvatureValueCount> air;
};

// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: two column numbers and a height; the names say which is which.
TopRecords ReadTopRecords(const DistanceToSurfaceCall& call, int column_x, int column_y, double z_limit) {
  const double x = (static_cast<double>(column_x) + 0.5) * kCellWidth;
  const double y = (static_cast<double>(column_y) + 0.5) * kCellWidth;
  return {
      .liquid = ReadRecordValues(call, {.x = x, .y = y, .z = z_limit - (0.5 * kCellWidth)}),
      .air = ReadRecordValues(call, {.x = x, .y = y, .z = z_limit + (0.5 * kCellWidth)}),
  };
}

// NOLINTEND(bugprone-easily-swappable-parameters)

// A flat surface of whole cells at a closed wall reads as it does 8 widths from every wall, to round-off: the
// half-space of liquid under the surface beside each of the four side walls, in an edge (two walls) and at one and two
// columns in, and its curvature is 0. Without the mirror the wall column reads the free surface 0.4 widths lower and a
// curvature of 0.73 / w. The records are those of the liquid cell under the surface and of the air cell above it, 19
// values each.
TEST(ComputeSmoothedDistance, FlatLiquidBesideAClosedWall_ReadsAsFarFromIt) {
  const MomentsScene built = BuildMomentsScene(BuildFlatLiquidInClosedBox({.x = 16, .y = 16, .z = 16}, 0.4));
  ASSERT_NE(built.replay, nullptr);
  const DistanceToSurfaceCall& call = built.replay->call;
  const TopRecords reference = ReadTopRecords(call, 8, 8, 0.4);
  const std::array<std::array<int, 2>, 8> columns = {
      std::array<int, 2>{0, 8},
      std::array<int, 2>{1, 8},
      std::array<int, 2>{15, 8},
      std::array<int, 2>{8, 0},
      std::array<int, 2>{8, 15},
      std::array<int, 2>{0, 0},
      std::array<int, 2>{15, 15},
      std::array<int, 2>{2, 8},
  };
  for (const std::array<int, 2>& column : columns) {
    const TopRecords at_wall = ReadTopRecords(call, column[0], column[1], 0.4);
    EXPECT_LE(ComputeLargestRecordDifference(at_wall.liquid, reference.liquid), kWallValueTolerance)
        << column[0] << ", " << column[1];
    EXPECT_LE(ComputeLargestRecordDifference(at_wall.air, reference.air), kWallValueTolerance)
        << column[0] << ", " << column[1];
    EXPECT_LE(std::abs(ComputeCurvatureOfRecord(at_wall.liquid)), 1e-9 / kCellWidth);
    EXPECT_LE(std::abs(ComputeCurvatureOfRecord(at_wall.air)), 1e-9 / kCellWidth);
  }
}

// A layer 4 widths deep on a floor, far from the side walls (8 widths, past the reach of the search): only the floor,
// 3.5 widths under the centre of the top cell, is a wall. It reads the infinite layer: the values of the record of the
// 8-deep layer far from every wall, to round-off, and a curvature of 0.
TEST(ComputeSmoothedDistance, FlatLayerOnAFloor_ReadsTheInfiniteLayer) {
  const MomentsScene reference_scene = BuildMomentsScene(BuildFlatLiquidInClosedBox({.x = 16, .y = 16, .z = 16}, 0.4));
  ASSERT_NE(reference_scene.replay, nullptr);
  const TopRecords reference = ReadTopRecords(reference_scene.replay->call, 8, 8, 0.4);
  const MomentsScene floor_scene = BuildMomentsScene(BuildFlatLiquidInClosedBox({.x = 16, .y = 16, .z = 8}, 0.2));
  ASSERT_NE(floor_scene.replay, nullptr);
  const grid::CellPlaceIndex top_cell =
      grid::FindCellAt(floor_scene.replay->call.tables, {.x = 0.425, .y = 0.425, .z = 0.175});
  const MirrorBoxResult found = FindMirrorBox(floor_scene.replay->call, top_cell);
  ASSERT_EQ(found.error, PressureError::kNone);
  EXPECT_TRUE(found.box.z.has_low);
  EXPECT_FALSE(found.box.z.has_high);
  EXPECT_FALSE(found.box.x.has_low);
  EXPECT_FALSE(found.box.x.has_high);
  EXPECT_FALSE(found.box.y.has_low);
  EXPECT_FALSE(found.box.y.has_high);
  const TopRecords on_floor = ReadTopRecords(floor_scene.replay->call, 8, 8, 0.2);
  EXPECT_LE(ComputeLargestRecordDifference(on_floor.liquid, reference.liquid), kWallValueTolerance);
  EXPECT_LE(ComputeLargestRecordDifference(on_floor.air, reference.air), kWallValueTolerance);
  EXPECT_LE(std::abs(ComputeCurvatureOfRecord(on_floor.liquid)), 1e-9 / kCellWidth);
}

// A layer 4 widths deep on a floor, in the corner of two walls: three walls, the floor 3.5 widths under the centre of
// the top cell. It reads the infinite layer: the values of the record of the 8-deep layer far from every wall.
TEST(ComputeSmoothedDistance, FlatLiquidInABoxCorner_ReadsTheInfiniteLayer) {
  const MomentsScene reference_scene = BuildMomentsScene(BuildFlatLiquidInClosedBox({.x = 16, .y = 16, .z = 16}, 0.4));
  ASSERT_NE(reference_scene.replay, nullptr);
  const TopRecords reference = ReadTopRecords(reference_scene.replay->call, 8, 8, 0.4);
  const MomentsScene corner_scene = BuildMomentsScene(BuildFlatLiquidInClosedBox({.x = 16, .y = 16, .z = 8}, 0.2));
  ASSERT_NE(corner_scene.replay, nullptr);
  const std::array<std::array<int, 2>, 3> columns = {{{0, 0}, {15, 0}, {15, 15}}};
  for (const std::array<int, 2>& column : columns) {
    const TopRecords in_corner = ReadTopRecords(corner_scene.replay->call, column[0], column[1], 0.2);
    EXPECT_LE(ComputeLargestRecordDifference(in_corner.liquid, reference.liquid), kWallValueTolerance);
    EXPECT_LE(ComputeLargestRecordDifference(in_corner.air, reference.air), kWallValueTolerance);
    EXPECT_LE(std::abs(ComputeCurvatureOfRecord(in_corner.liquid)), 1e-9 / kCellWidth);
  }
}

// A box 4 widths wide on x and y, with walls on both sides of each axis (the images of the liquid repeat at twice the
// width): every column reads the infinite layer, to 1e-12 m.
TEST(ComputeSmoothedDistance, NarrowBox_ReadsTheInfiniteLayer) {
  const MomentsScene reference_scene = BuildMomentsScene(BuildFlatLiquidInClosedBox({.x = 16, .y = 16, .z = 16}, 0.4));
  ASSERT_NE(reference_scene.replay, nullptr);
  const TopRecords reference = ReadTopRecords(reference_scene.replay->call, 8, 8, 0.4);
  const MomentsScene narrow_scene = BuildMomentsScene(BuildFlatLiquidInClosedBox({.x = 4, .y = 4, .z = 16}, 0.4));
  ASSERT_NE(narrow_scene.replay, nullptr);
  for (int column_x = 0; column_x < 4; ++column_x) {
    for (int column_y = 0; column_y < 4; ++column_y) {
      const TopRecords in_box = ReadTopRecords(narrow_scene.replay->call, column_x, column_y, 0.4);
      EXPECT_LE(ComputeLargestRecordDifference(in_box.liquid, reference.liquid), kWallValueTolerance)
          << column_x << ", " << column_y;
      EXPECT_LE(ComputeLargestRecordDifference(in_box.air, reference.air), kWallValueTolerance)
          << column_x << ", " << column_y;
    }
  }
}

// A point past a wall reads the value of its mirror point, to the bit: the field is even across the wall.
TEST(ComputeSmoothedDistance, PointPastTheWall_ReadsItsMirrorPoint) {
  const MomentsScene built = BuildMomentsScene(BuildFlatLiquidCase());
  ASSERT_NE(built.replay, nullptr);
  MirrorBox box;
  box.x = {.has_low = true, .has_high = true, .low = 0.0, .high = kBoxSide};
  box.y = {.has_low = true, .has_high = false, .low = 0.0, .high = 0.0};
  constexpr double kRadius = kSmoothingRadiusInWidths * kCellWidth;
  const Vec3 inside = {.x = 0.0125, .y = 0.0375, .z = 0.4125};
  const Vec3 past_low_x = {.x = -0.0125, .y = 0.0375, .z = 0.4125};
  const Vec3 past_low_y = {.x = 0.0125, .y = -0.0375, .z = 0.4125};
  const Vec3 past_high_x = {.x = kBoxSide + 0.0125, .y = 0.0375, .z = 0.4125};
  const Vec3 mirror_of_high_x = {.x = kBoxSide - 0.0125, .y = 0.0375, .z = 0.4125};
  const DistanceToSurfaceCall& call = built.replay->call;
  const DistanceResult at_inside = ComputeSmoothedDistanceAt(call, inside, kRadius, box);
  ASSERT_EQ(at_inside.error, PressureError::kNone);
  EXPECT_EQ(ComputeSmoothedDistanceAt(call, past_low_x, kRadius, box).distance, at_inside.distance);
  EXPECT_EQ(ComputeSmoothedDistanceAt(call, past_low_y, kRadius, box).distance, at_inside.distance);
  EXPECT_EQ(
      ComputeSmoothedDistanceAt(call, past_high_x, kRadius, box).distance,
      ComputeSmoothedDistanceAt(call, mirror_of_high_x, kRadius, box).distance
  );
}

// An open grid edge, the sky or the frontier of a sparse grid, is not a wall: no plane is found at it and the values
// are the smoothing without a mirror, to the bit; a closed edge gives the plane at the edge. The top edge of the box is
// open whichever the walls are.
TEST(FindMirrorBox, OpenGridEdge_IsNotMirrored_ClosedGridEdge_IsAPlane) {
  const MomentsScene open_scene = BuildMomentsScene(BuildFlatLiquidCase());
  ASSERT_NE(open_scene.replay, nullptr);
  const grid::CellPlaceIndex open_cell =
      grid::FindCellAt(open_scene.replay->call.tables, {.x = 0.025, .y = 0.425, .z = 0.375});
  ASSERT_NE(open_cell.value, grid::kNoIndex);
  const MirrorBoxResult open_box = FindMirrorBox(open_scene.replay->call, open_cell);
  EXPECT_EQ(open_box.error, PressureError::kNone);
  EXPECT_FALSE(ComputeHasMirrorPlane(open_box.box));
  const std::array<double, kCurvatureValueCount> values =
      ReadRecordValues(open_scene.replay->call, {.x = 0.025, .y = 0.425, .z = 0.375});
  const grid::CellPlaceIndex cell = open_cell;
  EXPECT_EQ(
      values[0],
      ComputeSmoothedDistanceAt(
          open_scene.replay->call,
          grid::ComputeCellCenter(open_scene.replay->call.tables, cell),
          kSmoothingRadiusInWidths * kCellWidth,
          MirrorBox{}
      )
          .distance
  );

  // A closed box under a surface 2 widths from the open top: the walls of the sides are planes at the edge, the floor
  // and the open top are not within reach (the floor is 13.5 widths away, the top edge open).
  const MomentsScene closed_scene = BuildMomentsScene(BuildFlatLiquidInClosedBox({.x = 16, .y = 16, .z = 16}, 0.7));
  ASSERT_NE(closed_scene.replay, nullptr);
  const grid::CellPlaceIndex wall_cell =
      grid::FindCellAt(closed_scene.replay->call.tables, {.x = 0.025, .y = 0.425, .z = 0.675});
  ASSERT_NE(wall_cell.value, grid::kNoIndex);
  const MirrorBoxResult closed_box = FindMirrorBox(closed_scene.replay->call, wall_cell);
  EXPECT_EQ(closed_box.error, PressureError::kNone);
  EXPECT_TRUE(closed_box.box.x.has_low);
  EXPECT_FALSE(closed_box.box.x.has_high);
  EXPECT_NEAR(closed_box.box.x.low, 0.0, kWallValueTolerance);
  EXPECT_FALSE(closed_box.box.y.has_low);
  EXPECT_FALSE(closed_box.box.y.has_high);
  EXPECT_FALSE(closed_box.box.z.has_low);
  EXPECT_FALSE(closed_box.box.z.has_high) << "the top edge is open";
}

// A sheet on a grid plane at x = 0.4 m with liquid on both sides, 0.2 m deep on the low side and 0.4 m on the high
// side: the values of a cell beside the sheet do not depend on the liquid beyond it, to the bit.
TEST(ComputeSmoothedDistance, LiquidBeyondAThinWall_IsNotRead) {
  MomentsScene built = BuildMomentsScene(BuildFlatLiquidCase());
  ASSERT_NE(built.replay, nullptr);
  WriteSolidDistance(built, [](Vec3 position) {
    return std::abs(position.x - 0.4);
  });
  const Vec3 beside_sheet = {.x = 0.375, .y = 0.425, .z = 0.375};
  const MirrorBoxResult found =
      FindMirrorBox(built.replay->call, grid::FindCellAt(built.replay->call.tables, beside_sheet));
  EXPECT_TRUE(found.box.x.has_high);
  EXPECT_NEAR(found.box.x.high, 0.4, kWallValueTolerance);
  const std::array<double, kCurvatureValueCount> with_liquid_beyond =
      ReadRecordValues(built.replay->call, beside_sheet);
  // The high side holds liquid only up to 0.2 m now: every cell beyond the sheet and above that loses its liquid.
  const grid::GridTables& tables = built.replay->call.tables;
  const std::uint64_t place_count = std::uint64_t{tables.block_count} * grid::kCellPlacesPerBlock;
  for (std::uint64_t place = 0; place < place_count; ++place) {
    const Vec3 centre = grid::ComputeCellCenter(tables, {.value = static_cast<std::uint32_t>(place)});
    if (centre.x > 0.4 && centre.z > 0.2) {
      built.replay->call.cell_liquid_moments[place] = {};
    }
  }
  EXPECT_EQ(ReadRecordValues(built.replay->call, beside_sheet), with_liquid_beyond);
}

// A planar wall off the grid planes, at x = 0.38 m (0.03 m, 0.6 widths, inside the cell of column 7, [0.35, 0.4) m):
// the plane is the linear zero of the solid distance between the probes, to 1e-12 m, from a cell whose own face is not
// the wall, and from the cell beside it.
TEST(FindMirrorBox, WallOffTheGridPlanes_PlaneAtTheSolidZero) {
  MomentsScene built = BuildMomentsScene(BuildFlatLiquidCase());
  ASSERT_NE(built.replay, nullptr);
  constexpr double kWallX = 0.38;  // m: inside the cell of column 7, [0.35, 0.4).
  WriteSolidDistance(built, [](Vec3 position) {
    return kWallX - position.x;
  });
  for (const int column : {7, 5}) {
    const Vec3 centre = {.x = (static_cast<double>(column) + 0.5) * kCellWidth, .y = 0.425, .z = 0.375};
    const MirrorBoxResult found =
        FindMirrorBox(built.replay->call, grid::FindCellAt(built.replay->call.tables, centre));
    EXPECT_EQ(found.error, PressureError::kNone) << column;
    EXPECT_TRUE(found.box.x.has_high) << column;
    EXPECT_NEAR(found.box.x.high, kWallX, kWallValueTolerance) << column;
    EXPECT_FALSE(found.box.x.has_low) << column;
  }
}

// The search for a wall measures distance along the axis, not a count of faces: a coarse record (0.2 m) whose line
// enters finer cells (0.1 m) reaches 4.5 of its own widths, 0.9 m. In the grid of two size levels, the coarse cell
// centred at
// {-0.3, -0.1, -0.1} m has its line along x cross 4 fine cells between x = -0.2 and 0.2 m, so the face on the grid
// edge x = 0.4 m is the 6th face, 3.5 widths out, and a wall 3 widths out (x = 0.3 m) lies between the 5th and 6th
// faces. Both are found (a search of 5 faces misses them). A fine record (0.1 m, reach 0.45 m) at {-0.15, -0.05, -0.05}
// m reads the same sheet on x = 0.4 m, 0.55 m out, as no wall.
TEST(FindMirrorBox, WallAcrossASizeStep_IsFoundWithinFourAndAHalfWidths) {
  const DistanceCase distance_case = BuildDistanceCases()[3];
  ASSERT_EQ(distance_case.name, "TwoSizeLevelsAllLiquidsWithTension");
  MomentsScene built = BuildMomentsScene(distance_case);
  ASSERT_NE(built.replay, nullptr);
  const grid::GridTables& tables = built.replay->call.tables;
  const grid::CellPlaceIndex coarse_cell = grid::FindCellAt(tables, {.x = -0.3, .y = -0.1, .z = -0.1});
  const grid::CellPlaceIndex fine_cell = grid::FindCellAt(tables, {.x = -0.15, .y = -0.05, .z = -0.05});
  ASSERT_NE(coarse_cell.value, grid::kNoIndex);
  ASSERT_NE(fine_cell.value, grid::kNoIndex);
  ASSERT_EQ(
      grid::ComputeCellWidth(tables.frame, grid::ToSizeLevel(tables, grid::ToCellBlockIndex(coarse_cell))),
      tables.frame.biggest_cell_width
  );
  ASSERT_LT(
      grid::ComputeCellWidth(tables.frame, grid::ToSizeLevel(tables, grid::ToCellBlockIndex(fine_cell))),
      tables.frame.biggest_cell_width
  );

  // A planar wall at x = 0.3 m, 3 widths from the coarse record, in the coarse cell across the fine cells.
  WriteSolidDistance(built, [](Vec3 position) {
    return 0.3 - position.x;
  });
  const MirrorBoxResult plane_in_coarse_cell = FindMirrorBox(built.replay->call, coarse_cell);
  ASSERT_EQ(plane_in_coarse_cell.error, PressureError::kNone);
  EXPECT_TRUE(plane_in_coarse_cell.box.x.has_high);
  EXPECT_NEAR(plane_in_coarse_cell.box.x.high, 0.3, kWallValueTolerance);
  EXPECT_FALSE(plane_in_coarse_cell.box.x.has_low);

  // A sheet on the grid edge x = 0.4 m, 3.5 widths out: the face of the 6th cell crossed.
  WriteSolidDistance(built, [](Vec3 position) {
    return std::abs(position.x - 0.4);
  });
  const MirrorBoxResult sheet_on_the_edge = FindMirrorBox(built.replay->call, coarse_cell);
  ASSERT_EQ(sheet_on_the_edge.error, PressureError::kNone);
  EXPECT_TRUE(sheet_on_the_edge.box.x.has_high);
  EXPECT_NEAR(sheet_on_the_edge.box.x.high, 0.4, kWallValueTolerance);
  // The same sheet is 0.55 m, 5.5 widths, from the fine record: beyond the reach of 4.5 widths, so no wall.
  const MirrorBoxResult beyond_reach = FindMirrorBox(built.replay->call, fine_cell);
  ASSERT_EQ(beyond_reach.error, PressureError::kNone);
  EXPECT_FALSE(beyond_reach.box.x.has_high);
}

// A closed grid edge whose solid begins inside the last cell: the solid distance is 0.78 - x, so it is 0 at x = 0.78 m
// and the four corners of the edge face at x = 0.8 m read -0.02 m (open area 0). The plane is the zero of the solid
// distance, 0.78 m, not the edge. A null solid distance means no solid: no plane, and no failure.
TEST(FindMirrorBox, ClosedGridEdgeWithTheSolidInsideTheLastCell_PlaneAtTheSolidZero) {
  MomentsScene built = BuildMomentsScene(BuildFlatLiquidCase());
  ASSERT_NE(built.replay, nullptr);
  WriteSolidDistance(built, [](Vec3 position) {
    return 0.78 - position.x;
  });
  const grid::CellPlaceIndex last_column_cell =
      grid::FindCellAt(built.replay->call.tables, {.x = 0.775, .y = 0.425, .z = 0.375});
  ASSERT_NE(last_column_cell.value, grid::kNoIndex);
  const MirrorBoxResult found = FindMirrorBox(built.replay->call, last_column_cell);
  ASSERT_EQ(found.error, PressureError::kNone);
  EXPECT_TRUE(found.box.x.has_high);
  EXPECT_NEAR(found.box.x.high, 0.78, kWallValueTolerance);
  EXPECT_FALSE(found.box.x.has_low);
  EXPECT_FALSE(found.box.y.has_low);
  EXPECT_FALSE(found.box.y.has_high);

  DistanceToSurfaceCall without_solid = built.replay->call;
  without_solid.corner_distance_to_solid = nullptr;
  const MirrorBoxResult none = FindMirrorBox(without_solid, last_column_cell);
  EXPECT_EQ(none.error, PressureError::kNone);
  EXPECT_FALSE(ComputeHasMirrorPlane(none.box));
}

// The centre of a record's cell inside a solid (solid distance at or below 0): no planes, the record is read as before
// the mirror.
TEST(FindMirrorBox, RecordCentreInASolid_HasNoPlanes) {
  MomentsScene built = BuildMomentsScene(BuildFlatLiquidInClosedBox({.x = 16, .y = 16, .z = 16}, 0.4));
  ASSERT_NE(built.replay, nullptr);
  WriteSolidDistance(built, [](Vec3 /*position*/) {
    return -1.0;
  });
  const grid::CellPlaceIndex cell = grid::FindCellAt(built.replay->call.tables, {.x = 0.025, .y = 0.425, .z = 0.375});
  const MirrorBoxResult found = FindMirrorBox(built.replay->call, cell);
  EXPECT_EQ(found.error, PressureError::kNone);
  EXPECT_FALSE(ComputeHasMirrorPlane(found.box));
}

// A solid distance that is not finite at a corner of the record's cell fails every value of the record with kNotFinite,
// and the failure is keyed to the value (pass 3, the cell, the detail).
TEST(ComputeCurvatureValueAt, NanSolidDistance_FailsWithTheValueKey) {
  MomentsScene built = BuildMomentsScene(BuildFlatLiquidInClosedBox({.x = 16, .y = 16, .z = 16}, 0.4));
  ASSERT_NE(built.replay, nullptr);
  const grid::GridTables& tables = built.replay->call.tables;
  const grid::CellPlaceIndex cell = grid::FindCellAt(tables, {.x = 0.025, .y = 0.425, .z = 0.375});
  const grid::CellCorners corners = grid::FindCornerPlaces(tables, cell);
  built.replay->corner_distance_to_solid[corners.corners[3].value] = std::numeric_limits<double>::quiet_NaN();
  for (int value = 0; value < kCurvatureValueCount; ++value) {
    EXPECT_EQ(ComputeCurvatureValueAt(built.replay->call, cell.value, value).error, PressureError::kNotFinite) << value;
  }
  const std::array<std::uint32_t, 1> cell_in_range_of_record = {cell.value};
  std::array<DistancesAtCurvaturePoints, 1> records{};
  for (int value = 0; value < kCurvatureValueCount; ++value) {
    EXPECT_EQ(
        ApplyCurvatureValueAt(built.replay->call, cell_in_range_of_record.data(), records.data(), value),
        ComputeDistanceFailureKey(kPassCurvaturePoints, cell.value, static_cast<std::uint32_t>(value))
    ) << value;
  }
}

// A scene with no solid finds no wall, so every record is the smoothing as it was before the mirror, to the bit: the
// drops (8 and 16 widths, lattice and moved) and the other scenes of the distance have no solid. Checked here on all 19
// values of every record of the cases of the distance that have surface tension, including the jittered box and two
// size levels.
TEST(ComputeDistanceToSurface, SceneWithNoSolid_RecordsAreTheSmoothingWithoutAMirror_ToTheBit) {
  std::size_t checked_record_count = 0;
  for (const DistanceCase& distance_case : BuildDistanceCases()) {
    if (!(distance_case.surface_tension_max > 0) || distance_case.has_closed_box) {
      continue;
    }
    const MomentsScene built = BuildMomentsScene(distance_case);
    ASSERT_NE(built.replay, nullptr) << distance_case.name;
    const DistanceToSurfaceCall& call = built.replay->call;
    const std::expected<SurfaceDistances, PressureFailure> distances =
        ComputeDistanceToSurface(BuildDistanceInputs(*built.scene), *built.scene->held.buffers);
    ASSERT_TRUE(distances.has_value()) << distance_case.name;
    for (const DistancesAtCurvaturePoints& record : distances->around_surface_cells) {
      const grid::CellBlockIndex block = grid::ToCellBlockIndex(record.cell_index);
      const double cell_width = grid::ComputeCellWidth(call.tables.frame, grid::ToSizeLevel(call.tables, block));
      const Vec3 centre = grid::ComputeCellCenter(call.tables, record.cell_index);
      const MirrorBoxResult found = FindMirrorBox(call, record.cell_index);
      EXPECT_FALSE(ComputeHasMirrorPlane(found.box)) << distance_case.name << " cell " << record.cell_index.value;
      EXPECT_EQ(
          record.centre_distance,
          ComputeSmoothedDistanceAt(call, centre, kSmoothingRadiusInWidths * cell_width, MirrorBox{}).distance
      ) << distance_case.name
        << " cell " << record.cell_index.value;
      for (int point = 0; point < kCurvaturePointCount; ++point) {
        const grid::CellCoord offset = ToCurvaturePointOffset(point);
        const Vec3 position = {
            .x = centre.x + (static_cast<double>(offset.x) * cell_width),
            .y = centre.y + (static_cast<double>(offset.y) * cell_width),
            .z = centre.z + (static_cast<double>(offset.z) * cell_width),
        };
        EXPECT_EQ(
            record.distance[point],
            ComputeSmoothedDistanceAt(call, position, kSmoothingRadiusInWidths * cell_width, MirrorBox{}).distance
        ) << distance_case.name
          << " cell " << record.cell_index.value << " point " << point;
      }
      ++checked_record_count;
    }
  }
  EXPECT_GT(checked_record_count, std::size_t{100});
}

// A liquid cell at a closed edge is not a curvature cell (a wall, not air); at an open edge it is. The box of 16 x 16 x
// 16 cells with its surface at 0.4 m: with the walls of the box, the cell at the low x side whose centre is 4.5 widths
// under the surface (z = 0.175 m) has no record and the top cell of that column does (it touches the air above); with
// no solid the deep cell at the side has one too.
TEST(ComputeDistanceToSurface, LiquidCellAtAClosedEdge_IsNoCurvatureCell) {
  const std::array<bool, 2> has_closed_box = {true, false};
  for (const bool is_closed : has_closed_box) {
    DistanceCase distance_case = BuildFlatLiquidInClosedBox({.x = 16, .y = 16, .z = 16}, 0.4);
    distance_case.has_closed_box = is_closed;
    std::expected<std::unique_ptr<DistanceScene>, PressureFailure> scene =
        BuildDistanceScene(RunOn::kCpu, distance_case);
    ASSERT_TRUE(scene.has_value());
    const std::expected<SurfaceDistances, PressureFailure> distances =
        ComputeDistanceToSurface(BuildDistanceInputs(**scene), *(*scene)->held.buffers);
    ASSERT_TRUE(distances.has_value());
    const grid::GridTables tables = (*scene)->grid->tables(RunOn::kCpu);
    const auto has_record = [&](Vec3 position) {
      const grid::CellPlaceIndex cell = grid::FindCellAt(tables, position);
      return std::ranges::any_of(distances->around_surface_cells, [&](const DistancesAtCurvaturePoints& record) {
        return record.cell_index.value == cell.value;
      });
    };
    EXPECT_EQ(has_record({.x = 0.025, .y = 0.425, .z = 0.175}), !is_closed) << "deep cell at the wall";
    EXPECT_TRUE(has_record({.x = 0.025, .y = 0.425, .z = 0.375})) << "the top cell touches the air above";
    EXPECT_TRUE(has_record({.x = 0.025, .y = 0.425, .z = 0.425})) << "the air cell above it";
    EXPECT_FALSE(has_record({.x = 0.425, .y = 0.425, .z = 0.175})) << "a deep cell far from the walls";
  }
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::pressure
