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
    const DistanceResult result = ComputeSmoothedDistanceAt(call, point, kSmoothingRadiusInWidths * kCellWidth);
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
      ComputeSmoothedDistanceAt(built.replay->call, point, kSmoothingRadiusInWidths * kCellWidth);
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

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::pressure
