#include "fluidity/pressure/open_sea.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "fluidity/base/axis.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/testing/base_support.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/testing/open_sea_relaxation_scenes.h"

namespace fluidity::pressure {
namespace {

constexpr double kTolerance = 1e-13;  // m/s, the bound for a face of the relaxation.

// Builds the scene of the case called `name` on the CPU. The test asserts that it holds a value.
std::optional<RelaxationScene> BuildCpuScene(const std::string& name) {
  for (const RelaxationCase& relaxation_case : BuildRelaxationCases()) {
    if (relaxation_case.name == name) {
      std::expected<RelaxationScene, PressureFailure> scene = BuildRelaxationScene(RunOn::kCpu, relaxation_case);
      if (scene.has_value()) {
        return std::move(*scene);
      }
    }
  }
  return std::nullopt;
}

// Builds the scene of a case with `change` applied to it first.
template <typename Change>
std::optional<RelaxationScene> BuildChangedCpuScene(const std::string& name, Change change) {
  for (RelaxationCase relaxation_case : BuildRelaxationCases()) {
    if (relaxation_case.name == name) {
      change(relaxation_case);
      std::expected<RelaxationScene, PressureFailure> scene = BuildRelaxationScene(RunOn::kCpu, relaxation_case);
      if (scene.has_value()) {
        return std::move(*scene);
      }
    }
  }
  return std::nullopt;
}

std::expected<void, PressureFailure> ApplyRelaxationToScene(RelaxationScene& scene) {
  return ApplyOpenSeaRelaxation(
      scene.open_sea,
      scene.test_grid.grid,
      scene.blocks,
      scene.step_end_time,
      scene.step_duration,
      scene.velocity
  );
}

// The velocity of `scene` read to the CPU; empty when the read fails, which the callers' comparisons then show.
std::vector<double> ReadVelocity(const RelaxationScene& scene) {
  const std::expected<std::vector<double>, PressureFailure> read = ReadFaceVelocity(scene);
  return read.has_value() ? *read : std::vector<double>{};
}

// Finds the face place of `axis` whose centre is within 1e-12 m of `centre`; kNoIndex when there is none.
std::uint32_t FindFacePlaceAt(const RelaxationScene& scene, Axis axis, Vec3 centre) {
  const grid::GridTables tables = scene.test_grid.grid.tables(RunOn::kCpu);
  const std::uint32_t place_count = scene.blocks.block_count * static_cast<std::uint32_t>(grid::kFacePlacesPerBlock);
  for (std::uint32_t place = 0; place < place_count; ++place) {
    const grid::FacePlaceIndex face = {.value = place};
    if (tables.face_piece_kinds[place] == grid::FacePieceKind::kNotAPiece || grid::ToAxis(face) != axis) {
      continue;
    }
    const Vec3 face_centre = grid::ComputeFacePosition(tables, face);
    const bool is_there = std::abs(face_centre.x - centre.x) < 1e-12 && std::abs(face_centre.y - centre.y) < 1e-12
        && std::abs(face_centre.z - centre.z) < 1e-12;
    if (is_there) {
      return place;
    }
  }
  return grid::kNoIndex;
}

TEST(ApplyOpenSeaRelaxation, FaceAtZonePositionOne_IsLerpToWave) {
  // 8 x 1 x 1 cells of 0.1 m, open sea on the left with rate 3 1/s, step 0.01 s, zones 0.2 m wide.
  std::optional<RelaxationScene> built = BuildCpuScene("LeftRightOnEightCells");
  ASSERT_TRUE(built.has_value());
  RelaxationScene scene = std::move(*built);
  const Vec3 face_centre = {.x = 0.0, .y = 0.05, .z = 0.05};
  const std::uint32_t place = FindFacePlaceAt(scene, Axis::kX, face_centre);
  ASSERT_NE(place, grid::kNoIndex);
  const double start = scene.starting_velocity[place];
  const double target = ComputeOpenSeaWave(scene.open_sea, face_centre, scene.step_end_time).velocity.x;
  const double weight = 1 - std::exp(-3.0 * 0.01);
  const double expected = std::lerp(start, target, weight);
  // The face must move by far more than the tolerance, or the check would pass a face that was not relaxed.
  ASSERT_GT(std::abs(expected - start), 1e-4);

  ASSERT_TRUE(ApplyRelaxationToScene(scene).has_value());

  const std::vector<double> after = ReadVelocity(scene);
  ASSERT_EQ(after.size(), scene.starting_velocity.size());
  EXPECT_NEAR(after[place], expected, kTolerance);
}

TEST(ApplyOpenSeaRelaxation, OutletFace_PullsTowardRest) {
  std::optional<RelaxationScene> built = BuildCpuScene("LeftRightOnEightCells");
  ASSERT_TRUE(built.has_value());
  RelaxationScene scene = std::move(*built);
  // The face at the side (zone position 1) and the face half way into the 0.2 m zone (zone position 0.5, ramp 0.5).
  const std::uint32_t side_place = FindFacePlaceAt(scene, Axis::kX, {.x = 0.8, .y = 0.05, .z = 0.05});
  const std::uint32_t inner_place = FindFacePlaceAt(scene, Axis::kX, {.x = 0.7, .y = 0.05, .z = 0.05});
  ASSERT_NE(side_place, grid::kNoIndex);
  ASSERT_NE(inner_place, grid::kNoIndex);
  const double side_start = scene.starting_velocity[side_place];
  const double inner_start = scene.starting_velocity[inner_place];
  ASSERT_GT(std::abs(side_start), 0.1);
  ASSERT_GT(std::abs(inner_start), 0.1);

  ASSERT_TRUE(ApplyRelaxationToScene(scene).has_value());

  const std::vector<double> after = ReadVelocity(scene);
  ASSERT_EQ(after.size(), scene.starting_velocity.size());
  // The outlet rate is 5 1/s and the step 0.01 s: lerp(u, 0, w) = u (1 - w) = u exp(-ramp 5 0.01).
  EXPECT_NEAR(after[side_place], side_start * std::exp(-1.0 * 5.0 * 0.01), kTolerance);
  EXPECT_NEAR(after[inner_place], inner_start * std::exp(-0.5 * 5.0 * 0.01), kTolerance);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ApplyOpenSeaRelaxation, FaceOutsideZones_IsUnchanged) {
  std::optional<RelaxationScene> built = BuildCpuScene("LeftRightOnEightCells");
  ASSERT_TRUE(built.has_value());
  RelaxationScene scene = std::move(*built);
  const grid::GridTables tables = scene.test_grid.grid.tables(RunOn::kCpu);

  ASSERT_TRUE(ApplyRelaxationToScene(scene).has_value());

  const std::vector<double> after = ReadVelocity(scene);
  ASSERT_EQ(after.size(), scene.starting_velocity.size());
  // Every face piece with its centre between x = 0.25 and 0.55 m lies outside both 0.2 m zones, and every place that
  // holds no face piece lies in none: their velocities are the start's, to the bit.
  std::size_t unchanged_count = 0;
  for (std::size_t place = 0; place < after.size(); ++place) {
    bool is_outside = true;
    if (tables.face_piece_kinds[place] != grid::FacePieceKind::kNotAPiece) {
      const double face_x = grid::ComputeFacePosition(tables, {.value = static_cast<std::uint32_t>(place)}).x;
      is_outside = face_x >= 0.25 && face_x <= 0.55;
    }
    if (is_outside) {
      EXPECT_EQ(ToBits(after[place]), ToBits(scene.starting_velocity[place])) << "place " << place;
      ++unchanged_count;
    }
  }
  EXPECT_GT(unchanged_count, 100U);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ApplyOpenSeaRelaxation, ZeroRate_TurnsZoneOff) {
  std::optional<RelaxationScene> built =
      BuildChangedCpuScene("LeftRightOnEightCells", [](RelaxationCase& changed_case) {
        changed_case.open_sea_pull_rate = 0;
        // A time at which the wave is not finite: a zone that is off does not read the wave.
        changed_case.step_end_time = 1e308;
      });
  ASSERT_TRUE(built.has_value());
  RelaxationScene scene = std::move(*built);
  const std::uint32_t open_sea_place = FindFacePlaceAt(scene, Axis::kX, {.x = 0.0, .y = 0.05, .z = 0.05});
  const std::uint32_t outlet_place = FindFacePlaceAt(scene, Axis::kX, {.x = 0.8, .y = 0.05, .z = 0.05});
  ASSERT_NE(open_sea_place, grid::kNoIndex);
  ASSERT_NE(outlet_place, grid::kNoIndex);

  ASSERT_TRUE(ApplyRelaxationToScene(scene).has_value());

  const std::vector<double> after = ReadVelocity(scene);
  ASSERT_EQ(after.size(), scene.starting_velocity.size());
  EXPECT_EQ(ToBits(after[open_sea_place]), ToBits(scene.starting_velocity[open_sea_place]));
  EXPECT_NE(ToBits(after[outlet_place]), ToBits(scene.starting_velocity[outlet_place]));
}

TEST(ApplyOpenSeaRelaxation, BothZonesOff_LeavesEveryVelocity) {
  std::optional<RelaxationScene> built =
      BuildChangedCpuScene("LeftRightOnEightCells", [](RelaxationCase& changed_case) {
        changed_case.open_sea_pull_rate = 0;
        changed_case.outlet_pull_rate = 0;
      });
  ASSERT_TRUE(built.has_value());
  RelaxationScene scene = std::move(*built);

  ASSERT_TRUE(ApplyRelaxationToScene(scene).has_value());

  EXPECT_EQ(ToBits(ReadVelocity(scene)), ToBits(scene.starting_velocity));
}

TEST(ApplyOpenSeaRelaxation, ZoneOfFrontSide_RunsAlongY) {
  // 1 x 8 x 1 cells of 0.1 m: the box is 0.1 m wide on X and 0.8 m long on Y. The open sea is on the front side (-Y)
  // and the outlet on the back side (+Y), so a zone along X would pull every face, and none along Y.
  std::optional<RelaxationScene> built = BuildCpuScene("FrontBackOnEightCells");
  ASSERT_TRUE(built.has_value());
  RelaxationScene scene = std::move(*built);
  const std::uint32_t front_place = FindFacePlaceAt(scene, Axis::kY, {.x = 0.05, .y = 0.0, .z = 0.05});
  const std::uint32_t back_place = FindFacePlaceAt(scene, Axis::kY, {.x = 0.05, .y = 0.8, .z = 0.05});
  const std::uint32_t middle_y_place = FindFacePlaceAt(scene, Axis::kY, {.x = 0.05, .y = 0.4, .z = 0.05});
  const std::uint32_t middle_x_place = FindFacePlaceAt(scene, Axis::kX, {.x = 0.0, .y = 0.45, .z = 0.05});
  ASSERT_NE(front_place, grid::kNoIndex);
  ASSERT_NE(back_place, grid::kNoIndex);
  ASSERT_NE(middle_y_place, grid::kNoIndex);
  ASSERT_NE(middle_x_place, grid::kNoIndex);
  const double front_target =
      ComputeOpenSeaWave(scene.open_sea, {.x = 0.05, .y = 0.0, .z = 0.05}, scene.step_end_time).velocity.y;
  const double front_expected =
      std::lerp(scene.starting_velocity[front_place], front_target, 1 - std::exp(-3.0 * 0.01));
  ASSERT_GT(std::abs(front_expected - scene.starting_velocity[front_place]), 1e-4);

  ASSERT_TRUE(ApplyRelaxationToScene(scene).has_value());

  const std::vector<double> after = ReadVelocity(scene);
  ASSERT_EQ(after.size(), scene.starting_velocity.size());
  EXPECT_NEAR(after[front_place], front_expected, kTolerance);
  EXPECT_NEAR(after[back_place], scene.starting_velocity[back_place] * std::exp(-5.0 * 0.01), kTolerance);
  EXPECT_EQ(ToBits(after[middle_y_place]), ToBits(scene.starting_velocity[middle_y_place]));
  EXPECT_EQ(ToBits(after[middle_x_place]), ToBits(scene.starting_velocity[middle_x_place]));
}

// Compares the relaxed velocity of `scene` with the reference, within kTolerance.
void CheckMatchesReference(const std::string& label, RelaxationScene& scene) {
  const std::vector<double> reference = ComputeReferenceVelocity(scene);
  ASSERT_TRUE(ApplyRelaxationToScene(scene).has_value()) << label;
  const std::vector<double> after = ReadVelocity(scene);
  ASSERT_EQ(after.size(), reference.size()) << label;
  std::size_t moved_count = 0;
  for (std::size_t place = 0; place < after.size(); ++place) {
    EXPECT_NEAR(after[place], reference[place], kTolerance) << label << ": place " << place;
    if (reference[place] != scene.starting_velocity[place]) {
      ++moved_count;
    }
  }
  // A scene in which nothing moves would pass any implementation that relaxes nothing.
  EXPECT_GT(moved_count, 8U) << label;
}

TEST(ApplyOpenSeaRelaxation, EveryCase_MatchesTheReference) {
  for (const RelaxationCase& relaxation_case : BuildRelaxationCases()) {
    std::expected<RelaxationScene, PressureFailure> scene = BuildRelaxationScene(RunOn::kCpu, relaxation_case);
    ASSERT_TRUE(scene.has_value()) << relaxation_case.name;
    CheckMatchesReference(relaxation_case.name, *scene);
  }
}

TEST(ApplyOpenSeaRelaxation, ZonesThatOverlap_FollowTheOpenSeaZone) {
  // Zones of 0.6 m in a box 0.8 m long cover the middle faces twice; the open-sea zone has the first word.
  std::optional<RelaxationScene> scene =
      BuildChangedCpuScene("LeftRightOnEightCells", [](RelaxationCase& changed_case) {
        changed_case.zone_width = 0.6;
      });
  ASSERT_TRUE(scene.has_value());
  CheckMatchesReference("overlapping zones", *scene);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ApplyOpenSeaRelaxation, RangeOfOneBlock_RelaxesOnlyTheFacesOfThatBlock) {
  // 8 x 1 x 1 cells are 2 cell blocks of 4 x 1 x 1 cells; a face place belongs to the block of its index / 240.
  std::optional<RelaxationScene> built = BuildCpuScene("LeftRightOnEightCells");
  ASSERT_TRUE(built.has_value());
  const std::vector<double> reference = ComputeReferenceVelocity(*built);
  const std::size_t places_per_block = grid::kFacePlacesPerBlock;
  ASSERT_EQ(built->blocks.block_count, 2U);
  bool is_block_zero_moved = false;
  bool is_block_one_moved = false;
  for (std::size_t place = 0; place < reference.size(); ++place) {
    const bool is_moved = reference[place] != built->starting_velocity[place];
    is_block_zero_moved = is_block_zero_moved || (is_moved && place < places_per_block);
    is_block_one_moved = is_block_one_moved || (is_moved && place >= places_per_block);
  }
  ASSERT_TRUE(is_block_zero_moved);
  ASSERT_TRUE(is_block_one_moved);

  for (std::uint32_t block = 0; block < 2; ++block) {
    std::optional<RelaxationScene> scene = BuildCpuScene("LeftRightOnEightCells");
    ASSERT_TRUE(scene.has_value());
    scene->blocks = {.first_block = block, .block_count = 1};
    ASSERT_TRUE(ApplyRelaxationToScene(*scene).has_value());
    const std::vector<double> after = ReadVelocity(*scene);
    ASSERT_EQ(after.size(), reference.size());
    for (std::size_t place = 0; place < after.size(); ++place) {
      const bool is_in_range = place / places_per_block == block;
      const double expected = is_in_range ? reference[place] : scene->starting_velocity[place];
      EXPECT_NEAR(after[place], expected, kTolerance) << "block " << block << " place " << place;
      if (!is_in_range) {
        EXPECT_EQ(ToBits(after[place]), ToBits(expected)) << "block " << block << " place " << place;
      }
    }
  }
}

// Builds a grid of 4 x 1 x 1 cells of 0.1 m at grid version `version`: 1 cell block.
std::expected<grid::TestGrid, grid::GridFailure> BuildOneBlockGrid(std::uint64_t version) {
  std::vector<grid::CellId> cells;
  cells.reserve(4);
  for (int cell_x = 0; cell_x < 4; ++cell_x) {
    cells.push_back(grid::ToCellId(grid::SizeLevel{0}, {.x = cell_x, .y = 0, .z = 0}));
  }
  const grid::GridInputs inputs = {
      .frame = {.origin = {.x = 0, .y = 0, .z = 0}, .biggest_cell_width = 0.1, .size_level_count = 1},
      .active_cells = cells,
      .version = {.value = version},
  };
  return grid::BuildTestGrid(inputs);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ApplyOpenSeaRelaxation, VelocityOfOtherGridVersion_IsWrongGridVersion) {
  std::optional<RelaxationScene> scene = BuildCpuScene("LeftRightOnEightCells");
  ASSERT_TRUE(scene.has_value());
  // The same blocks, another version: grid version 2 with the cells of the scene's grid, on 2 blocks.
  std::vector<grid::CellId> cells;
  cells.reserve(8);
  for (int cell_x = 0; cell_x < 8; ++cell_x) {
    cells.push_back(grid::ToCellId(grid::SizeLevel{0}, {.x = cell_x, .y = 0, .z = 0}));
  }
  const grid::GridInputs other_inputs = {
      .frame = {.origin = {.x = 0, .y = 0, .z = 0}, .biggest_cell_width = 0.1, .size_level_count = 1},
      .active_cells = cells,
      .version = {.value = 2},
  };
  const std::expected<grid::TestGrid, grid::GridFailure> other_grid = grid::BuildTestGrid(other_inputs);
  ASSERT_TRUE(other_grid.has_value());
  ASSERT_TRUE(grid::ApplyGridVersion(scene->velocity, other_grid->grid).has_value());
  ASSERT_EQ(scene->velocity.block_count(), scene->blocks.block_count);

  const std::expected<void, PressureFailure> relaxed = ApplyRelaxationToScene(*scene);

  ASSERT_FALSE(relaxed.has_value());
  EXPECT_EQ(relaxed.error().error, PressureError::kWrongGridVersion);
  EXPECT_EQ(ToBits(ReadVelocity(*scene)), ToBits(scene->starting_velocity));
}

TEST(ApplyOpenSeaRelaxation, VelocityOfFewerBlocksWithTheSameVersion_IsWrongGridVersion) {
  std::optional<RelaxationScene> scene = BuildCpuScene("LeftRightOnEightCells");
  ASSERT_TRUE(scene.has_value());
  const std::expected<grid::TestGrid, grid::GridFailure> small_grid =
      BuildOneBlockGrid(scene->test_grid.grid.version().value);
  ASSERT_TRUE(small_grid.has_value());
  ASSERT_TRUE(grid::ApplyGridVersion(scene->velocity, small_grid->grid).has_value());
  ASSERT_EQ(scene->velocity.grid_version().value, scene->test_grid.grid.version().value);

  const std::expected<void, PressureFailure> relaxed = ApplyRelaxationToScene(*scene);

  ASSERT_FALSE(relaxed.has_value());
  EXPECT_EQ(relaxed.error().error, PressureError::kWrongGridVersion);
}

TEST(ApplyOpenSeaRelaxation, StepOrRangeOutOfRange_IsBadInput) {
  const double not_a_number = std::numeric_limits<double>::quiet_NaN();
  const double infinity = std::numeric_limits<double>::infinity();
  struct BadCall {
    double step_end_time;
    double step_duration;
    grid::CellBlockRange blocks;
  };
  const std::vector<BadCall> bad_calls = {
      {.step_end_time = 0.37, .step_duration = -0.01, .blocks = {.first_block = 0, .block_count = 2}},
      {.step_end_time = 0.37, .step_duration = not_a_number, .blocks = {.first_block = 0, .block_count = 2}},
      {.step_end_time = 0.37, .step_duration = infinity, .blocks = {.first_block = 0, .block_count = 2}},
      {.step_end_time = not_a_number, .step_duration = 0.01, .blocks = {.first_block = 0, .block_count = 2}},
      {.step_end_time = infinity, .step_duration = 0.01, .blocks = {.first_block = 0, .block_count = 2}},
      {.step_end_time = 0.37, .step_duration = 0.01, .blocks = {.first_block = 1, .block_count = 2}},
      {.step_end_time = 0.37, .step_duration = 0.01, .blocks = {.first_block = 3, .block_count = 0}},
  };
  for (const BadCall& bad_call : bad_calls) {
    std::optional<RelaxationScene> scene = BuildCpuScene("LeftRightOnEightCells");
    ASSERT_TRUE(scene.has_value());
    const std::expected<void, PressureFailure> relaxed = ApplyOpenSeaRelaxation(
        scene->open_sea,
        scene->test_grid.grid,
        bad_call.blocks,
        bad_call.step_end_time,
        bad_call.step_duration,
        scene->velocity
    );
    ASSERT_FALSE(relaxed.has_value());
    EXPECT_EQ(relaxed.error().error, PressureError::kBadInput);
    EXPECT_EQ(ToBits(ReadVelocity(*scene)), ToBits(scene->starting_velocity));
  }
}

TEST(ApplyOpenSeaRelaxation, ZeroStepDuration_LeavesEveryVelocity) {
  std::optional<RelaxationScene> scene = BuildCpuScene("LeftRightOnEightCells");
  ASSERT_TRUE(scene.has_value());
  scene->step_duration = 0;

  ASSERT_TRUE(ApplyRelaxationToScene(*scene).has_value());

  EXPECT_EQ(ToBits(ReadVelocity(*scene)), ToBits(scene->starting_velocity));
}

// Writes `velocity` to the face values of `scene`.
void WriteVelocity(RelaxationScene& scene, const std::vector<double>& velocity) {
  ASSERT_TRUE(grid::WriteValues<double>(velocity, &scene.velocity).has_value());
}

TEST(ApplyOpenSeaRelaxation, TwoFacesNotFinite_ReportsTheLowerPlace) {
  std::optional<RelaxationScene> scene = BuildCpuScene("LeftRightOnEightCells");
  ASSERT_TRUE(scene.has_value());
  const std::uint32_t open_sea_place = FindFacePlaceAt(*scene, Axis::kX, {.x = 0.0, .y = 0.05, .z = 0.05});
  const std::uint32_t outlet_place = FindFacePlaceAt(*scene, Axis::kX, {.x = 0.8, .y = 0.05, .z = 0.05});
  ASSERT_NE(open_sea_place, grid::kNoIndex);
  ASSERT_NE(outlet_place, grid::kNoIndex);
  std::vector<double> velocity = scene->starting_velocity;
  velocity[open_sea_place] = std::numeric_limits<double>::quiet_NaN();
  velocity[outlet_place] = std::numeric_limits<double>::infinity();
  WriteVelocity(*scene, velocity);

  const std::expected<void, PressureFailure> relaxed = ApplyRelaxationToScene(*scene);

  ASSERT_FALSE(relaxed.has_value());
  EXPECT_EQ(relaxed.error().error, PressureError::kNotFinite);
  EXPECT_EQ(relaxed.error().face_piece_index.value, std::min(open_sea_place, outlet_place));
  // Of the two, the one at the higher place is reported once the lower one is repaired.
  velocity[std::min(open_sea_place, outlet_place)] = 0.1;
  WriteVelocity(*scene, velocity);
  const std::expected<void, PressureFailure> again = ApplyRelaxationToScene(*scene);
  ASSERT_FALSE(again.has_value());
  EXPECT_EQ(again.error().face_piece_index.value, std::max(open_sea_place, outlet_place));
}

TEST(ApplyOpenSeaRelaxation, NotFiniteFaceOutsideZones_IsLeftAlone) {
  std::optional<RelaxationScene> scene = BuildCpuScene("LeftRightOnEightCells");
  ASSERT_TRUE(scene.has_value());
  const std::uint32_t middle_place = FindFacePlaceAt(*scene, Axis::kX, {.x = 0.4, .y = 0.05, .z = 0.05});
  ASSERT_NE(middle_place, grid::kNoIndex);
  std::vector<double> velocity = scene->starting_velocity;
  velocity[middle_place] = std::numeric_limits<double>::quiet_NaN();
  WriteVelocity(*scene, velocity);

  ASSERT_TRUE(ApplyRelaxationToScene(*scene).has_value());

  EXPECT_TRUE(std::isnan(ReadVelocity(*scene)[middle_place]));
}

TEST(ApplyOpenSeaRelaxation, WaveNotFiniteAtTheEndTime_IsNotFinite) {
  std::optional<RelaxationScene> scene = BuildCpuScene("LeftRightOnEightCells");
  ASSERT_TRUE(scene.has_value());
  scene->step_end_time = 1e308;  // The phase omega t overflows, so the wave's velocity is not finite.

  const std::expected<void, PressureFailure> relaxed = ApplyRelaxationToScene(*scene);

  ASSERT_FALSE(relaxed.has_value());
  EXPECT_EQ(relaxed.error().error, PressureError::kNotFinite);
  EXPECT_NE(relaxed.error().face_piece_index.value, grid::kNoIndex);
}

}  // namespace
}  // namespace fluidity::pressure
