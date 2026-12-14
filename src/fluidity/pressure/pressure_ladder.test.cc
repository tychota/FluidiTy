// The rungs of the pressure ladder: the merge by size level, the numbering, the sums, the blobs that end and the direct
// solves. Unit tests of BuildPressureLadder on liquid scenes written by rule.

#include "fluidity/pressure/pressure_ladder.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <memory>
#include <random>
#include <set>
#include <tuple>
#include <utility>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/memory_count.h"
#include "fluidity/base/run_memory.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_ladder_steps.h"
#include "fluidity/pressure/pressure_status_record.h"
#include "fluidity/pressure/testing/ladder_scenes.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

// clang-tidy: a test expands one branch for each EXPECT_ macro, so a loop of checks counts as complex.
// NOLINTBEGIN(readability-function-cognitive-complexity)

constexpr double kTolerance = 1e-12;  // Relative.
constexpr double kCellWidth = 0.1;  // m, the cells of the box scenes.

// A scene with its equations built.
struct Prepared {
  std::unique_ptr<LadderScene> scene;
  PressureEquations equations;

  [[nodiscard]] PressureBuffers& buffers() const {
    return *scene->held.buffers;
  }
  [[nodiscard]] const PressureArrays& arrays() const {
    return ToPressureArrays(*scene->held.buffers);
  }
  [[nodiscard]] const BuiltLadder& ladder() const {
    return arrays().built_ladder;
  }
};

// Builds the scene of `rule` on `staggered_grid` and its equations. False, with a failed expectation, when either
// fails.
bool BuildPrepared(
    const grid::StaggeredGrid& staggered_grid,
    std::uint32_t max_direct_solve_values,
    const LiquidRule& rule,
    Prepared& prepared
) {
  const BufferSizes sizes = BuildLadderBufferSizes(staggered_grid.counts().cell_blocks, max_direct_solve_values);
  prepared.scene = BuildLadderScene(staggered_grid, sizes, rule);
  EXPECT_NE(prepared.scene, nullptr);
  if (prepared.scene == nullptr) {
    return false;
  }
  auto equations = BuildPressureEquations(prepared.scene->inputs(), *prepared.scene->held.buffers);
  EXPECT_TRUE(equations.has_value());
  if (!equations.has_value()) {
    return false;
  }
  prepared.equations = *equations;
  return true;
}

// Builds the scene of `rule` on `staggered_grid` with buffers of `sizes`, and its equations. False, with a failed
// expectation, when either fails.
bool BuildPreparedWithSizes(
    const grid::StaggeredGrid& staggered_grid,
    const BufferSizes& sizes,
    const LiquidRule& rule,
    Prepared& prepared
) {
  prepared.scene = BuildLadderScene(staggered_grid, sizes, rule);
  EXPECT_NE(prepared.scene, nullptr);
  if (prepared.scene == nullptr) {
    return false;
  }
  auto equations = BuildPressureEquations(prepared.scene->inputs(), *prepared.scene->held.buffers);
  EXPECT_TRUE(equations.has_value());
  if (!equations.has_value()) {
    return false;
  }
  prepared.equations = *equations;
  return true;
}

bool ComputeIsAllLiquid(grid::CellId /*cell*/, Vec3 /*centre*/) {
  return true;
}

// The cells of size level 0 with coordinates from `low` to `high` on each axis, both included.
// clang-tidy: the lowest and the highest coordinate, in that order.
// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
std::vector<grid::CellId> BuildCellsOfBox(std::int32_t low, std::int32_t high) {
  std::vector<grid::CellId> cells;
  for (std::int32_t z = low; z <= high; ++z) {
    for (std::int32_t y = low; y <= high; ++y) {
      for (std::int32_t x = low; x <= high; ++x) {
        cells.push_back(grid::ToCellId(grid::SizeLevel{0}, {.x = x, .y = y, .z = z}));
      }
    }
  }
  return cells;
}

// The members of each coarse cell of rung `rung`: the cells of the rung below that name it, ascending.
std::vector<std::vector<std::uint32_t>> FindMembers(const PressureArrays& arrays, std::uint32_t rung) {
  const LadderRung& this_rung = arrays.built_ladder.rungs[rung];
  std::vector<std::vector<std::uint32_t>> members(this_rung.cell_count);
  for (std::uint32_t lower = 0; lower < this_rung.lower_cell_count; ++lower) {
    const std::uint32_t coarse = arrays.ladder_coarse_cell_of_cell.data()[this_rung.first_member + lower];
    if (coarse != kNoCoarseCell) {
      members[coarse].push_back(lower);
    }
  }
  return members;
}

// The equations of rung 0 applied to a vector: the own weight of each equation times its value, less the weight of each
// connection between two equations times the value at the other end.
std::vector<double> ApplyRungZero(const PressureArrays& arrays, const std::vector<double>& values) {
  std::vector<double> result(values.size());
  for (std::size_t equation = 0; equation < values.size(); ++equation) {
    result[equation] = arrays.cell_equations.data()[equation].own_weight * values[equation];
  }
  for (std::uint32_t index = 0; index < arrays.equation_arrays.connection_count; ++index) {
    const CellConnection& connection = arrays.connections.data()[index];
    if (connection.equation_low == kNoEquation || connection.equation_high == kNoEquation) {
      continue;
    }
    result[connection.equation_low] -= connection.flow_per_pressure * values[connection.equation_high];
    result[connection.equation_high] -= connection.flow_per_pressure * values[connection.equation_low];
  }
  return result;
}

// The equations of rung `rung` (1 and up) applied to a vector: the own weight of each coarse cell times its value, plus
// the weight of each connection times the difference of the two values.
std::vector<double> ApplyRung(const PressureArrays& arrays, std::uint32_t rung, const std::vector<double>& values) {
  const LadderRung& this_rung = arrays.built_ladder.rungs[rung];
  std::vector<double> result(values.size());
  for (std::uint32_t cell = 0; cell < this_rung.cell_count; ++cell) {
    result[cell] = arrays.ladder_own_weights.data()[this_rung.first_cell + cell] * values[cell];
  }
  for (std::uint32_t index = 0; index < this_rung.connection_count; ++index) {
    const std::uint64_t ends = arrays.ladder_connection_ends.data()[this_rung.first_connection + index];
    const double weight = arrays.ladder_connection_weights.data()[this_rung.first_connection + index];
    const std::uint32_t low = ToLowEnd(ends);
    const std::uint32_t high = ToHighEnd(ends);
    result[low] += weight * (values[low] - values[high]);
    result[high] += weight * (values[high] - values[low]);
  }
  return result;
}

double FindLargestMagnitude(const std::vector<double>& values) {
  double largest = 0.0;
  for (const double value : values) {
    largest = std::max(largest, std::abs(value));
  }
  return largest;
}

// ---- Merge: coarse equations are the merge of the fine equations ----

TEST(BuildPressureLadder, CoarseEqualsMergeOfFineOfSpread) {
  // Big cells of 0.1 m, 8 x 4 x 4 of them, the ones in [0.2, 0.6) x [0.1, 0.3) x [0.1, 0.3) split into small cells of
  // 0.05 m. Liquid where the centre has x below 0.3 m or above 0.5 m: two blobs, each of mixed size levels.
  const contact::DomainBox split_box = {
      .low_corner = {.x = 0.2, .y = 0.1, .z = 0.1},
      .high_corner = {.x = 0.6, .y = 0.3, .z = 0.3},
  };
  auto test_grid = BuildTwoLevelGrid(RunOn::kCpu, {}, 0.05, {.x = 8, .y = 4, .z = 4}, split_box);
  ASSERT_TRUE(test_grid.has_value());
  Prepared prepared;
  ASSERT_TRUE(BuildPrepared(
      test_grid->grid,
      0,
      [](grid::CellId /*cell*/, Vec3 centre) {
        return centre.x < 0.3 || centre.x > 0.5;
      },
      prepared
  ));
  ASSERT_EQ(prepared.equations.blobs.size(), 2U);
  const auto built = BuildPressureLadder(prepared.equations, nullptr, prepared.buffers());
  ASSERT_TRUE(built.has_value());
  EXPECT_GE(*built, 3);
  const PressureArrays& arrays = prepared.arrays();
  std::mt19937_64 generator(2024);  // NOLINT(bugprone-random-generator-seed): the fixed seed is the point.
  std::uniform_real_distribution<double> distribution(-1.0, 1.0);
  for (std::uint32_t rung = 1; rung < prepared.ladder().rung_count; ++rung) {
    const LadderRung& this_rung = prepared.ladder().rungs[rung];
    std::vector<double> values(this_rung.cell_count);
    for (double& value : values) {
      value = distribution(generator);
    }
    // The coarse equations applied to v.
    const std::vector<double> coarse = ApplyRung(arrays, rung, values);
    // The fine equations applied to spread(v), summed over each coarse cell's members.
    std::vector<double> spread(this_rung.lower_cell_count, 0.0);
    const std::vector<std::vector<std::uint32_t>> members = FindMembers(arrays, rung);
    for (std::uint32_t cell = 0; cell < this_rung.cell_count; ++cell) {
      for (const std::uint32_t member : members[cell]) {
        spread[member] = values[cell];
      }
    }
    const std::vector<double> fine = rung == 1 ? ApplyRungZero(arrays, spread) : ApplyRung(arrays, rung - 1, spread);
    std::vector<double> merged(this_rung.cell_count, 0.0);
    for (std::uint32_t cell = 0; cell < this_rung.cell_count; ++cell) {
      for (const std::uint32_t member : members[cell]) {
        merged[cell] += fine[member];
      }
    }
    const double scale = std::max(FindLargestMagnitude(coarse), FindLargestMagnitude(merged));
    ASSERT_GT(scale, 0.0) << "rung " << rung;
    for (std::uint32_t cell = 0; cell < this_rung.cell_count; ++cell) {
      EXPECT_NEAR(coarse[cell], merged[cell], kTolerance * scale) << "rung " << rung << " cell " << cell;
    }
  }
}

// ---- Merge: negative coordinates, the size level rule, the blobs ----

TEST(BuildPressureLadder, NegativeCoordinates_MergeWithAFloor) {
  // Cells of size level 0 at -3..2 on each axis, a frame whose origin is (-0.8, -0.8, -0.8): halved with a floor the
  // coordinates -3, -2, -1, 0, 1, 2 give -2, -1, -1, 0, 0, 1, so 4 coarse cells on each axis and 64 on rung 1; a divide
  // that truncates toward 0 gives -1, -1, 0, 0, 0, 1: 3 on each axis, 27 cells, and the group {-1, 0, 1} would have
  // members of two cell blocks.
  const std::vector<grid::CellId> cells = BuildCellsOfBox(-3, 2);
  const grid::GridInputs inputs = {
      .frame = {.origin = {.x = -0.8, .y = -0.8, .z = -0.8}, .biggest_cell_width = 0.4, .size_level_count = 1},
      .active_cells = cells,
      .version = {.value = 1},
  };
  auto test_grid = grid::BuildTestGrid(inputs);
  ASSERT_TRUE(test_grid.has_value());
  Prepared prepared;
  ASSERT_TRUE(BuildPrepared(test_grid->grid, 0, ComputeIsAllLiquid, prepared));
  const auto built = BuildPressureLadder(prepared.equations, nullptr, prepared.buffers());
  ASSERT_TRUE(built.has_value());
  EXPECT_EQ(*built, 3);
  const PressureArrays& arrays = prepared.arrays();
  const grid::GridTables tables = test_grid->grid.tables(RunOn::kCpu);
  EXPECT_EQ(prepared.ladder().rungs[1].cell_count, 64U);
  EXPECT_EQ(prepared.ladder().rungs[2].cell_count, 8U);
  const auto floor_half = [](std::int32_t coordinate) {
    return coordinate >= 0 ? coordinate / 2 : -((1 - coordinate) / 2);
  };
  const std::vector<std::vector<std::uint32_t>> members = FindMembers(arrays, 1);
  std::set<std::tuple<std::int32_t, std::int32_t, std::int32_t>> halved_coords;
  std::uint32_t cells_of_eight = 0;
  for (const std::vector<std::uint32_t>& cell_members : members) {
    std::set<std::tuple<std::int32_t, std::int32_t, std::int32_t>> member_halved;
    std::set<std::uint32_t> blocks;
    for (const std::uint32_t equation : cell_members) {
      const std::uint32_t place = arrays.cell_equations.data()[equation].cell_index.value;
      const grid::CellCoord coord = grid::ToCellCoord(grid::ToCellId(tables, grid::CellPlaceIndex{place}));
      member_halved.insert({floor_half(coord.x), floor_half(coord.y), floor_half(coord.z)});
      blocks.insert(place / 64);
    }
    EXPECT_EQ(member_halved.size(), 1U);
    EXPECT_EQ(blocks.size(), 1U);
    halved_coords.insert(*member_halved.begin());
    cells_of_eight += cell_members.size() == 8 ? 1U : 0U;
  }
  EXPECT_EQ(halved_coords.size(), 64U);
  EXPECT_EQ(cells_of_eight, 8U);
  // The closed box is one sealed blob of 8 coarse cells on rung 2: 7 unknowns once one cell is grounded.
  ASSERT_EQ(prepared.equations.blobs.size(), 1U);
  EXPECT_EQ(prepared.equations.blobs[0].blob_class, BlobClass::kSealed);
  EXPECT_EQ(arrays.ladder_blob_ends.data()[0].terminal_rung, 2U);
  EXPECT_EQ(arrays.ladder_blob_ends.data()[0].cell_count, 8U);
  EXPECT_EQ(prepared.ladder().direct_solve_values_used, 49U);
}

TEST(BuildPressureLadder, MergeNeverCrossesABlob) {
  // A box of 8 x 8 x 8 cells, all liquid, with the pieces between z = 2 and z = 3 closed: a blob below (z 0..2, 192
  // cells) and a blob above (z 3..7, 320 cells). A merge by halved coordinates would join z = 2 and z = 3 across the
  // two.
  auto test_grid = BuildBoxGrid(RunOn::kCpu, {}, kCellWidth, {.x = 8, .y = 8, .z = 8});
  ASSERT_TRUE(test_grid.has_value());
  const BufferSizes sizes = BuildLadderBufferSizes(test_grid->grid.counts().cell_blocks, 0);
  std::unique_ptr<LadderScene> scene = BuildLadderScene(test_grid->grid, sizes, ComputeIsAllLiquid);
  ASSERT_NE(scene, nullptr);
  const grid::GridTables tables = test_grid->grid.tables(RunOn::kCpu);
  for (std::uint32_t place = 0; place < test_grid->grid.counts().cell_blocks * 240U; ++place) {
    if (tables.face_piece_kinds[place] != grid::FacePieceKind::kBetweenCells) {
      continue;
    }
    const grid::FacePlaceIndex face{place};
    const auto low = grid::ToCellCoord(grid::ToCellId(tables, grid::FindCellLow(tables, face)));
    const auto high = grid::ToCellCoord(grid::ToCellId(tables, grid::FindCellHigh(tables, face)));
    if (low.z == 2 && high.z == 3) {
      scene->snapshot.stored->face_pieces.data()[place] = FacePieceGeometry{};
    }
  }
  auto equations = BuildPressureEquations(scene->inputs(), *scene->held.buffers);
  ASSERT_TRUE(equations.has_value());
  ASSERT_EQ(equations->blobs.size(), 2U);
  const auto built = BuildPressureLadder(*equations, nullptr, *scene->held.buffers);
  ASSERT_TRUE(built.has_value());
  const PressureArrays& arrays = ToPressureArrays(*scene->held.buffers);
  // The blob below has 8 x 8 x 2 groups of z (0, 1) and (2): 32 coarse cells; the blob above groups z (3), (4, 5), (6,
  // 7):
  // 48. Together 80, where merges across the two blobs would have given 64.
  EXPECT_EQ(arrays.built_ladder.rungs[1].cell_count, 80U);
  const std::vector<std::vector<std::uint32_t>> members = FindMembers(arrays, 1);
  for (const std::vector<std::uint32_t>& cell_members : members) {
    std::set<std::uint32_t> blobs;
    for (const std::uint32_t equation : cell_members) {
      blobs.insert(arrays.cell_equations.data()[equation].blob_index);
    }
    EXPECT_EQ(blobs.size(), 1U);
  }
  EXPECT_EQ(arrays.ladder_blob_ends.data()[0].terminal_rung, 1U);
  EXPECT_EQ(arrays.ladder_blob_ends.data()[0].cell_count, 32U);
  EXPECT_EQ(arrays.ladder_blob_ends.data()[1].terminal_rung, 2U);
  EXPECT_EQ(arrays.ladder_blob_ends.data()[1].cell_count, 8U);
}

TEST(BuildPressureLadder, SmallestSizeLevelMergesFirst) {
  // The mixed-size scene: 56 cells of size level 0 and 64 of size level 1 (the 8 big cells of [0.2, 0.4)^3 split), all
  // liquid in one blob. Rung 1 merges the 64 small cells into their 8 big cells and leaves the 56 big cells alone: 64
  // coarse cells. Rung 2 has only cells of size level 0 left and halves their coordinates: 2 x 2 x 2 coarse cells.
  const contact::DomainBox split_box = {
      .low_corner = {.x = 0.2, .y = 0.2, .z = 0.2},
      .high_corner = {.x = 0.4, .y = 0.4, .z = 0.4},
  };
  auto test_grid = BuildTwoLevelGrid(RunOn::kCpu, {}, 0.05, {.x = 4, .y = 4, .z = 4}, split_box);
  ASSERT_TRUE(test_grid.has_value());
  Prepared prepared;
  ASSERT_TRUE(BuildPrepared(test_grid->grid, 0, ComputeIsAllLiquid, prepared));
  ASSERT_EQ(prepared.equations.equation_count, 120U);
  const auto built = BuildPressureLadder(prepared.equations, nullptr, prepared.buffers());
  ASSERT_TRUE(built.has_value());
  EXPECT_EQ(*built, 3);
  const PressureArrays& arrays = prepared.arrays();
  const grid::GridTables tables = test_grid->grid.tables(RunOn::kCpu);
  EXPECT_EQ(prepared.ladder().rungs[1].cell_count, 64U);
  std::uint32_t cells_of_eight_small = 0;
  std::uint32_t cells_of_one_big = 0;
  for (const std::vector<std::uint32_t>& cell_members : FindMembers(arrays, 1)) {
    std::set<int> size_levels;
    for (const std::uint32_t equation : cell_members) {
      const std::uint32_t place = arrays.cell_equations.data()[equation].cell_index.value;
      size_levels.insert(static_cast<int>(grid::ToSizeLevel(grid::ToCellId(tables, grid::CellPlaceIndex{place}))));
    }
    ASSERT_EQ(size_levels.size(), 1U);
    if (cell_members.size() == 8 && *size_levels.begin() == 1) {
      ++cells_of_eight_small;
    }
    if (cell_members.size() == 1 && *size_levels.begin() == 0) {
      ++cells_of_one_big;
    }
  }
  EXPECT_EQ(cells_of_eight_small, 8U);
  EXPECT_EQ(cells_of_one_big, 56U);
  EXPECT_EQ(prepared.ladder().rungs[2].cell_count, 8U);
  for (const std::vector<std::uint32_t>& cell_members : FindMembers(arrays, 2)) {
    EXPECT_EQ(cell_members.size(), 8U);
  }
}

// ---- The order of the calls ----

TEST(BuildPressureLadder, StaleEquations_IsWrongStageOrder) {
  auto test_grid = BuildBoxGrid(RunOn::kCpu, {}, kCellWidth, {.x = 4, .y = 4, .z = 4});
  ASSERT_TRUE(test_grid.has_value());
  Prepared prepared;
  ASSERT_TRUE(BuildPrepared(test_grid->grid, 0, ComputeIsAllLiquid, prepared));
  const PressureEquations first_equations = prepared.equations;
  // A second build on the same buffers replaces the first one's arrays.
  auto second_equations = BuildPressureEquations(prepared.scene->inputs(), prepared.buffers());
  ASSERT_TRUE(second_equations.has_value());
  const auto stale = BuildPressureLadder(first_equations, nullptr, prepared.buffers());
  ASSERT_FALSE(stale.has_value());
  EXPECT_EQ(stale.error().error, PressureError::kWrongStageOrder);
  EXPECT_EQ(prepared.ladder().equations_build_number, 0U);
  const auto current = BuildPressureLadder(*second_equations, nullptr, prepared.buffers());
  ASSERT_TRUE(current.has_value());
  EXPECT_EQ(prepared.ladder().equations_build_number, second_equations->build_number);
}

TEST(BuildPressureLadder, StaleEquations_KeepsTheLadderOfTheCurrentBuild) {
  auto test_grid = BuildBoxGrid(RunOn::kCpu, {}, kCellWidth, {.x = 4, .y = 4, .z = 4});
  ASSERT_TRUE(test_grid.has_value());
  Prepared prepared;
  ASSERT_TRUE(BuildPrepared(test_grid->grid, 0, ComputeIsAllLiquid, prepared));
  const PressureEquations first_equations = prepared.equations;
  auto second_equations = BuildPressureEquations(prepared.scene->inputs(), prepared.buffers());
  ASSERT_TRUE(second_equations.has_value());
  ASSERT_TRUE(BuildPressureLadder(*second_equations, nullptr, prepared.buffers()).has_value());
  const std::uint32_t rung_count = prepared.ladder().rung_count;
  const auto stale = BuildPressureLadder(first_equations, nullptr, prepared.buffers());
  ASSERT_FALSE(stale.has_value());
  EXPECT_EQ(prepared.ladder().equations_build_number, second_equations->build_number);
  EXPECT_EQ(prepared.ladder().rung_count, rung_count);
}

// ---- Blobs that end: one to one, and the direct-solve room ----

// A box of 8 x 8 x 8 cells: a volume of water at x 0..4 (320 cells), air at x 5 and 6, and a drop of 20 cells at x 7, y
// 0..3, z 0..4.
TEST(BuildPressureLadder, BlobOfTwentyEquations_PassesOneToOneIntoRungOne) {
  auto test_grid = BuildBoxGrid(RunOn::kCpu, {}, kCellWidth, {.x = 8, .y = 8, .z = 8});
  ASSERT_TRUE(test_grid.has_value());
  Prepared prepared;
  const auto is_liquid = [](grid::CellId cell, Vec3 /*centre*/) {
    const grid::CellCoord coord = grid::ToCellCoord(cell);
    const bool is_water = coord.x <= 4;
    const bool is_drop = coord.x == 7 && coord.y <= 3 && coord.z <= 4;
    return is_water || is_drop;
  };
  ASSERT_TRUE(BuildPrepared(test_grid->grid, 0, is_liquid, prepared));
  ASSERT_EQ(prepared.equations.blobs.size(), 2U);
  const auto built = BuildPressureLadder(prepared.equations, nullptr, prepared.buffers());
  ASSERT_TRUE(built.has_value());
  const PressureArrays& arrays = prepared.arrays();
  // The water is blob 0 (its first cell is the lowest place), the drop blob 1.
  const LadderBlobEnd& drop = arrays.ladder_blob_ends.data()[1];
  EXPECT_EQ(drop.terminal_rung, 1U);
  EXPECT_EQ(drop.cell_count, 20U);
  const std::vector<std::vector<std::uint32_t>> members = FindMembers(arrays, 1);
  std::uint32_t drop_cells = 0;
  for (const std::vector<std::uint32_t>& cell_members : members) {
    const bool is_drop_cell = arrays.cell_equations.data()[cell_members.front()].blob_index == 1;
    if (is_drop_cell) {
      EXPECT_EQ(cell_members.size(), 1U);
      ++drop_cells;
    }
  }
  EXPECT_EQ(drop_cells, 20U);
  // The water of 320 cells merges by the groups x (0, 1), (2, 3), (4) and by halved y and z: 3 x 4 x 4 = 48 coarse
  // cells, more than 32, so it goes on to rung 2, where halving again leaves 2 x 2 x 2 = 8.
  EXPECT_EQ(arrays.ladder_blob_ends.data()[0].terminal_rung, 2U);
  EXPECT_EQ(prepared.ladder().rungs[1].cell_count, 48U + 20U);
}

// Three drops of 10 cells, each touching air: along x at y 0, 3 and 6 in z 0 of a box of 10 x 8 x 4 cells.
TEST(BuildPressureLadder, DirectSolveRoomFull_LaterBlobsWithoutDirectSolve) {
  auto test_grid = BuildBoxGrid(RunOn::kCpu, {}, kCellWidth, {.x = 10, .y = 8, .z = 4});
  ASSERT_TRUE(test_grid.has_value());
  Prepared prepared;
  const auto is_liquid = [](grid::CellId cell, Vec3 /*centre*/) {
    const grid::CellCoord coord = grid::ToCellCoord(cell);
    return coord.z == 0 && (coord.y == 0 || coord.y == 3 || coord.y == 6);
  };
  ASSERT_TRUE(BuildPrepared(test_grid->grid, 250, is_liquid, prepared));
  ASSERT_EQ(prepared.equations.blobs.size(), 3U);
  const auto built = BuildPressureLadder(prepared.equations, nullptr, prepared.buffers());
  ASSERT_TRUE(built.has_value());
  EXPECT_EQ(*built, 2);
  const PressureArrays& arrays = prepared.arrays();
  // A drop touches air, so it keeps its 10 unknowns and takes 10 * 10 = 100 values: 100 + 100 <= 250 < 300.
  const LadderBlobEnd* blob_ends = arrays.ladder_blob_ends.data();
  EXPECT_EQ(blob_ends[0].cell_count, 10U);
  EXPECT_EQ(blob_ends[0].factor_offset, 0U);
  EXPECT_EQ(blob_ends[1].factor_offset, 100U);
  EXPECT_EQ(blob_ends[2].factor_offset, grid::kNoIndex);
  EXPECT_EQ(prepared.ladder().blobs_without_direct_solve, 1U);
  EXPECT_EQ(prepared.ladder().direct_solve_values_used, 200U);
}

TEST(BuildPressureLadder, RoomForEveryBlob_EveryBlobHasAFactor) {
  auto test_grid = BuildBoxGrid(RunOn::kCpu, {}, kCellWidth, {.x = 10, .y = 8, .z = 4});
  ASSERT_TRUE(test_grid.has_value());
  Prepared prepared;
  const auto is_liquid = [](grid::CellId cell, Vec3 /*centre*/) {
    const grid::CellCoord coord = grid::ToCellCoord(cell);
    return coord.z == 0 && (coord.y == 0 || coord.y == 3 || coord.y == 6);
  };
  ASSERT_TRUE(BuildPrepared(test_grid->grid, 300, is_liquid, prepared));
  const auto built = BuildPressureLadder(prepared.equations, nullptr, prepared.buffers());
  ASSERT_TRUE(built.has_value());
  EXPECT_EQ(prepared.ladder().blobs_without_direct_solve, 0U);
  EXPECT_EQ(prepared.ladder().direct_solve_values_used, 300U);
  EXPECT_EQ(prepared.arrays().ladder_blob_ends.data()[2].factor_offset, 200U);
}

TEST(BuildPressureLadder, FactorOfAOneToOneBlob_TimesItsTransposeIsTheEquations) {
  auto test_grid = BuildBoxGrid(RunOn::kCpu, {}, kCellWidth, {.x = 10, .y = 8, .z = 4});
  ASSERT_TRUE(test_grid.has_value());
  Prepared prepared;
  const auto is_liquid = [](grid::CellId cell, Vec3 /*centre*/) {
    const grid::CellCoord coord = grid::ToCellCoord(cell);
    return coord.z == 0 && coord.y == 3;
  };
  ASSERT_TRUE(BuildPrepared(test_grid->grid, 0, is_liquid, prepared));
  const auto built = BuildPressureLadder(prepared.equations, nullptr, prepared.buffers());
  ASSERT_TRUE(built.has_value());
  const PressureArrays& arrays = prepared.arrays();
  const LadderBlobEnd& blob_end = arrays.ladder_blob_ends.data()[0];
  ASSERT_EQ(blob_end.cell_count, 10U);
  ASSERT_NE(blob_end.factor_offset, grid::kNoIndex);
  // The equations of the drop as a matrix: an unknown for each equation, the equation index being its place in the list
  // of cells, since each coarse cell has one member and the cells ascend with the equations.
  const std::size_t size = 10;
  std::vector<double> matrix(size * size, 0.0);
  for (std::uint32_t unknown = 0; unknown < size; ++unknown) {
    matrix[(unknown * size) + unknown] = arrays.cell_equations.data()[unknown].own_weight;
  }
  for (std::uint32_t index = 0; index < arrays.equation_arrays.connection_count; ++index) {
    const CellConnection& connection = arrays.connections.data()[index];
    if (connection.equation_low != kNoEquation && connection.equation_high != kNoEquation) {
      matrix[(connection.equation_high * size) + connection.equation_low] = -connection.flow_per_pressure;
      matrix[(connection.equation_low * size) + connection.equation_high] = -connection.flow_per_pressure;
    }
  }
  const double* factor = arrays.direct_solve_factors.data() + blob_end.factor_offset;
  double largest = 0.0;
  for (const double entry : matrix) {
    largest = std::max(largest, std::abs(entry));
  }
  for (std::size_t unknown = 0; unknown < size; ++unknown) {
    for (std::size_t other = 0; other < size; ++other) {
      double product = 0.0;
      for (std::size_t inner = 0; inner < size; ++inner) {
        product += factor[(unknown * size) + inner] * factor[(other * size) + inner];
      }
      EXPECT_NEAR(product, matrix[(unknown * size) + other], kTolerance * largest) << unknown << ", " << other;
    }
  }
}

// ---- The weights ----

// A scale of each face place, held with the memory it lives in.
struct ScaleHolder {
  std::unique_ptr<RunMemory> memory;
  grid::FaceValues<double> values;
};

bool BuildScale(const grid::StaggeredGrid& staggered_grid, double value, ScaleHolder& holder) {
  const std::size_t bytes =
      ComputeRunMemoryPieceBytes(std::size_t{staggered_grid.counts().cell_blocks} * 240U * sizeof(double));
  std::expected<RunMemory, BufferError> memory = BuildRunMemory(RunOn::kCpu, bytes);
  EXPECT_TRUE(memory.has_value());
  if (!memory.has_value()) {
    return false;
  }
  holder.memory = std::make_unique<RunMemory>(std::move(*memory));
  auto values = grid::BuildFaceValues<double>(staggered_grid, *holder.memory);
  EXPECT_TRUE(values.has_value());
  if (!values.has_value()) {
    return false;
  }
  holder.values = std::move(*values);
  for (std::size_t place = 0; place < std::size_t{staggered_grid.counts().cell_blocks} * 240U; ++place) {
    holder.values.data()[place] = value;
  }
  return true;
}

TEST(BuildPressureLadder, HalfScale_HalvesTheConnectionsAndTheAirEnds) {
  auto test_grid = BuildBoxGrid(RunOn::kCpu, {}, kCellWidth, {.x = 8, .y = 8, .z = 8});
  ASSERT_TRUE(test_grid.has_value());
  const auto is_liquid = [](grid::CellId cell, Vec3 /*centre*/) {
    return grid::ToCellCoord(cell).z <= 4;
  };
  Prepared plain;
  ASSERT_TRUE(BuildPrepared(test_grid->grid, 0, is_liquid, plain));
  ASSERT_TRUE(BuildPressureLadder(plain.equations, nullptr, plain.buffers()).has_value());
  Prepared halved;
  ASSERT_TRUE(BuildPrepared(test_grid->grid, 0, is_liquid, halved));
  ScaleHolder scale;
  ASSERT_TRUE(BuildScale(test_grid->grid, 0.5, scale));
  ASSERT_TRUE(BuildPressureLadder(halved.equations, &scale.values, halved.buffers()).has_value());
  const BuiltLadder& plain_ladder = plain.ladder();
  const BuiltLadder& halved_ladder = halved.ladder();
  ASSERT_EQ(plain_ladder.rung_count, halved_ladder.rung_count);
  EXPECT_EQ(halved_ladder.connection_scale, &scale.values);
  for (std::uint32_t rung = 1; rung < plain_ladder.rung_count; ++rung) {
    ASSERT_EQ(plain_ladder.rungs[rung].connection_count, halved_ladder.rungs[rung].connection_count);
    for (std::uint32_t index = 0; index < plain_ladder.rungs[rung].connection_count; ++index) {
      // Halving a double is exact, and the sums run in the same order: the halved weight is exactly half.
      EXPECT_EQ(
          halved.arrays().ladder_connection_weights.data()[halved_ladder.rungs[rung].first_connection + index],
          0.5 * plain.arrays().ladder_connection_weights.data()[plain_ladder.rungs[rung].first_connection + index]
      );
    }
    for (std::uint32_t cell = 0; cell < plain_ladder.rungs[rung].cell_count; ++cell) {
      EXPECT_EQ(
          halved.arrays().ladder_own_weights.data()[halved_ladder.rungs[rung].first_cell + cell],
          0.5 * plain.arrays().ladder_own_weights.data()[plain_ladder.rungs[rung].first_cell + cell]
      );
    }
  }
}

TEST(BuildPressureLadder, ScaleAboveOne_IsBadInputAtTheFirstConnection) {
  auto test_grid = BuildBoxGrid(RunOn::kCpu, {}, kCellWidth, {.x = 4, .y = 4, .z = 4});
  ASSERT_TRUE(test_grid.has_value());
  Prepared prepared;
  ASSERT_TRUE(BuildPrepared(test_grid->grid, 0, ComputeIsAllLiquid, prepared));
  ScaleHolder scale;
  ASSERT_TRUE(BuildScale(test_grid->grid, 1.0, scale));
  const CellConnection& first_connection = prepared.arrays().connections.data()[0];
  scale.values.data()[first_connection.face_piece_index.value] = 1.5;
  const auto built = BuildPressureLadder(prepared.equations, &scale.values, prepared.buffers());
  ASSERT_FALSE(built.has_value());
  EXPECT_EQ(built.error().error, PressureError::kBadInput);
  EXPECT_EQ(built.error().face_piece_index.value, first_connection.face_piece_index.value);
  EXPECT_EQ(built.error().magnitude, 1.5);
  EXPECT_EQ(prepared.ladder().equations_build_number, 0U);
}

TEST(BuildPressureLadder, ScaleZeroOnASolvedDirectlyBlob_IsEquationsNotPositive) {
  // Every connection weighs 0 and the cells cannot be squeezed: the one blob of 32 cells is solved directly and has a
  // matrix of zeros. It is not smoothed, so the diagonal check of the smoothed cells does not see it.
  auto test_grid = BuildBoxGrid(RunOn::kCpu, {}, kCellWidth, {.x = 4, .y = 4, .z = 4});
  ASSERT_TRUE(test_grid.has_value());
  Prepared prepared;
  const auto is_liquid = [](grid::CellId cell, Vec3 /*centre*/) {
    return grid::ToCellCoord(cell).z <= 1;
  };
  ASSERT_TRUE(BuildPrepared(test_grid->grid, 0, is_liquid, prepared));
  ASSERT_EQ(prepared.equations.equation_count, 32U);
  ScaleHolder scale;
  ASSERT_TRUE(BuildScale(test_grid->grid, 0.0, scale));
  const auto built = BuildPressureLadder(prepared.equations, &scale.values, prepared.buffers());
  ASSERT_FALSE(built.has_value());
  EXPECT_EQ(built.error().error, PressureError::kEquationsNotPositive);
  EXPECT_EQ(built.error().cell_index.value, prepared.equations.blobs[0].first_cell_index.value);
  EXPECT_EQ(prepared.ladder().equations_build_number, 0U);
}

TEST(BuildPressureLadder, ScaleZeroOnASmoothedCell_IsBadInputAtTheCell) {
  // The one blob of 48 cells is above 32, so its cells are smoothed; with every connection scaled to 0 and no squeeze
  // the Jacobi pass would divide by a diagonal of 0. The build fails at the first such cell, in ascending equation.
  auto test_grid = BuildBoxGrid(RunOn::kCpu, {}, kCellWidth, {.x = 4, .y = 4, .z = 4});
  ASSERT_TRUE(test_grid.has_value());
  Prepared prepared;
  const auto is_liquid = [](grid::CellId cell, Vec3 /*centre*/) {
    return grid::ToCellCoord(cell).z <= 2;
  };
  ASSERT_TRUE(BuildPrepared(test_grid->grid, 0, is_liquid, prepared));
  ASSERT_EQ(prepared.equations.equation_count, 48U);
  ScaleHolder scale;
  ASSERT_TRUE(BuildScale(test_grid->grid, 0.0, scale));
  const auto built = BuildPressureLadder(prepared.equations, &scale.values, prepared.buffers());
  ASSERT_FALSE(built.has_value());
  EXPECT_EQ(built.error().error, PressureError::kBadInput);
  EXPECT_EQ(built.error().cell_index.value, prepared.arrays().cell_equations.data()[0].cell_index.value);
  EXPECT_EQ(built.error().magnitude, 0.0);
  EXPECT_EQ(prepared.ladder().equations_build_number, 0U);
}

TEST(BuildPressureLadder, ScaleOfAnotherGrid_IsWrongGridVersion) {
  auto test_grid = BuildBoxGrid(RunOn::kCpu, {}, kCellWidth, {.x = 4, .y = 4, .z = 4});
  auto other_grid = BuildBoxGrid(RunOn::kCpu, {}, kCellWidth, {.x = 8, .y = 4, .z = 4});
  ASSERT_TRUE(test_grid.has_value());
  ASSERT_TRUE(other_grid.has_value());
  Prepared prepared;
  ASSERT_TRUE(BuildPrepared(test_grid->grid, 0, ComputeIsAllLiquid, prepared));
  ScaleHolder scale;
  ASSERT_TRUE(BuildScale(other_grid->grid, 1.0, scale));
  const auto built = BuildPressureLadder(prepared.equations, &scale.values, prepared.buffers());
  ASSERT_FALSE(built.has_value());
  EXPECT_EQ(built.error().error, PressureError::kWrongGridVersion);
}

TEST(BuildPressureLadder, NoLiquid_HasOnlyRungZero) {
  auto test_grid = BuildBoxGrid(RunOn::kCpu, {}, kCellWidth, {.x = 4, .y = 4, .z = 4});
  ASSERT_TRUE(test_grid.has_value());
  Prepared prepared;
  const auto has_no_liquid = [](grid::CellId /*cell*/, Vec3 /*centre*/) {
    return false;
  };
  ASSERT_TRUE(BuildPrepared(test_grid->grid, 0, has_no_liquid, prepared));
  const auto built = BuildPressureLadder(prepared.equations, nullptr, prepared.buffers());
  ASSERT_TRUE(built.has_value());
  EXPECT_EQ(*built, 1);
  EXPECT_EQ(prepared.ladder().rung_count, 1U);
}

TEST(BuildPressureLadder, MemberListsAreGroupedByCoarseCell) {
  const contact::DomainBox split_box = {
      .low_corner = {.x = 0.2, .y = 0.2, .z = 0.2},
      .high_corner = {.x = 0.4, .y = 0.4, .z = 0.4},
  };
  auto test_grid = BuildTwoLevelGrid(RunOn::kCpu, {}, 0.05, {.x = 4, .y = 4, .z = 4}, split_box);
  ASSERT_TRUE(test_grid.has_value());
  Prepared prepared;
  ASSERT_TRUE(BuildPrepared(test_grid->grid, 0, ComputeIsAllLiquid, prepared));
  ASSERT_TRUE(BuildPressureLadder(prepared.equations, nullptr, prepared.buffers()).has_value());
  const PressureArrays& arrays = prepared.arrays();
  for (std::uint32_t rung = 1; rung < prepared.ladder().rung_count; ++rung) {
    const LadderRung& this_rung = prepared.ladder().rungs[rung];
    const std::vector<std::vector<std::uint32_t>> members = FindMembers(arrays, rung);
    std::uint32_t entry = 0;
    for (const std::vector<std::uint32_t>& cell_members : members) {
      for (const std::uint32_t member : cell_members) {
        EXPECT_EQ(arrays.ladder_member_lists.data()[this_rung.first_member + entry], member);
        ++entry;
      }
    }
    EXPECT_EQ(entry, this_rung.member_count);
  }
}

// ---- Rung storage: the memory estimate bounds the rungs of a grid within its limits ----

// The cells of a grid of 4 size levels: 16 x 8 x 4 cells of size level 0 (8 cell blocks), the one at (0, 0, 0) split
// into 8 of size level 1, the one of those at (0, 0, 0) split into 8 of size level 2, and its (0, 0, 0) cell into 8 of
// size level 3.
// The three split blocks make 11 cell blocks, 704 cell places, of which 511 hold cells of size level 0.
std::vector<grid::CellId> BuildCellsOfFourSizeLevels() {
  std::vector<grid::CellId> cells;
  for (std::int32_t z = 0; z < 4; ++z) {
    for (std::int32_t y = 0; y < 8; ++y) {
      for (std::int32_t x = 0; x < 16; ++x) {
        if (x != 0 || y != 0 || z != 0) {
          cells.push_back(grid::ToCellId(grid::SizeLevel{0}, {.x = x, .y = y, .z = z}));
        }
      }
    }
  }
  grid::CellId split = grid::ToCellId(grid::SizeLevel{0}, {.x = 0, .y = 0, .z = 0});
  for (int size_level = 1; size_level <= 2; ++size_level) {
    for (int eighth = 1; eighth < 8; ++eighth) {
      cells.push_back(grid::ComputeSmallCell(split, eighth));
    }
    split = grid::ComputeSmallCell(split, 0);
  }
  for (int eighth = 0; eighth < 8; ++eighth) {
    cells.push_back(grid::ComputeSmallCell(split, eighth));
  }
  return cells;
}

std::expected<grid::TestGrid, grid::GridFailure> BuildFourSizeLevelGrid() {
  const std::vector<grid::CellId> cells = BuildCellsOfFourSizeLevels();
  const grid::GridInputs inputs = {
      .frame = {.origin = {.x = 0.0, .y = 0.0, .z = 0.0}, .biggest_cell_width = 0.4, .size_level_count = 4},
      .active_cells = cells,
      .version = {.value = 1},
  };
  return grid::BuildTestGrid(inputs);
}

TEST(BuildPressureLadder, FourSizeLevelsWithMostCellsOnSizeLevelZero_BuildWithinTheEstimate) {
  // One blob. Rung 1 merges size level 3, rung 2 size level 2, rung 3 size level 1, and each of them copies the 511
  // cells of size level 0, so the rungs together hold more than 2 x 704 cells: a cap of twice max_cells would fail
  // kOutOfMemory here. The estimate for 4 size levels holds them.
  auto test_grid = BuildFourSizeLevelGrid();
  ASSERT_TRUE(test_grid.has_value());
  BufferSizes sizes = BuildLadderBufferSizes(test_grid->grid.counts().cell_blocks, 0);
  sizes.size_level_count = 4;
  ASSERT_EQ(sizes.max_cells, 704U);
  Prepared prepared;
  ASSERT_TRUE(BuildPreparedWithSizes(test_grid->grid, sizes, ComputeIsAllLiquid, prepared));
  ASSERT_EQ(prepared.equations.blobs.size(), 1U);
  std::uint32_t equations_of_size_level_zero = 0;
  const grid::GridTables tables = test_grid->grid.tables(RunOn::kCpu);
  for (std::uint32_t equation = 0; equation < prepared.equations.equation_count; ++equation) {
    const std::uint32_t place = prepared.arrays().cell_equations.data()[equation].cell_index.value;
    const grid::CellId cell = grid::ToCellId(tables, grid::CellPlaceIndex{place});
    equations_of_size_level_zero += grid::ToSizeLevel(cell) == grid::SizeLevel{0} ? 1U : 0U;
  }
  ASSERT_GT(equations_of_size_level_zero * 3U, sizes.max_cells * 2U);
  const auto built = BuildPressureLadder(prepared.equations, nullptr, prepared.buffers());
  ASSERT_TRUE(built.has_value()) << static_cast<int>(built.error().error);
  EXPECT_GE(*built, 5);
  std::uint32_t rung_cells = 0;
  for (std::uint32_t rung = 1; rung < prepared.ladder().rung_count; ++rung) {
    rung_cells += prepared.ladder().rungs[rung].cell_count;
  }
  EXPECT_GT(rung_cells, 2U * sizes.max_cells);
  EXPECT_LE(rung_cells, prepared.arrays().ladder_own_weights.size());
}

TEST(BuildPressureLadder, RungsBeyondTheBuffers_AreOutOfMemory) {
  // The same grid with buffers of one size level only: the estimate holds 2 x max_cells rung cells, fewer than
  // the ladder needs (about 2,070), so the build stops with kOutOfMemory, reports the bytes it needed and the bytes it
  // had, and leaves no ladder.
  auto test_grid = BuildFourSizeLevelGrid();
  ASSERT_TRUE(test_grid.has_value());
  BufferSizes sizes = BuildLadderBufferSizes(test_grid->grid.counts().cell_blocks, 0);
  sizes.size_level_count = 1;
  Prepared prepared;
  ASSERT_TRUE(BuildPreparedWithSizes(test_grid->grid, sizes, ComputeIsAllLiquid, prepared));
  const auto built = BuildPressureLadder(prepared.equations, nullptr, prepared.buffers());
  ASSERT_FALSE(built.has_value());
  EXPECT_EQ(built.error().error, PressureError::kOutOfMemory);
  EXPECT_GT(built.error().limit, 0.0);
  EXPECT_GT(built.error().magnitude, built.error().limit);
  EXPECT_EQ(prepared.ladder().equations_build_number, 0U);
  EXPECT_EQ(prepared.ladder().rung_count, 0U);
}

// The cells of a bar of 64 cell blocks along x: 256 x 4 x 4 cells of size level 0, the one at (100, 1, 2) split into 8
// of size level 1. That is 65 cell blocks, 4,160 cell places, 4,103 cells.
std::vector<grid::CellId> BuildCellsOfSplitBar() {
  std::vector<grid::CellId> cells;
  for (std::int32_t z = 0; z < 4; ++z) {
    for (std::int32_t y = 0; y < 4; ++y) {
      for (std::int32_t x = 0; x < 256; ++x) {
        if (x != 100 || y != 1 || z != 2) {
          cells.push_back(grid::ToCellId(grid::SizeLevel{0}, {.x = x, .y = y, .z = z}));
        }
      }
    }
  }
  const grid::CellId split = grid::ToCellId(grid::SizeLevel{0}, {.x = 100, .y = 1, .z = 2});
  for (int eighth = 0; eighth < 8; ++eighth) {
    cells.push_back(grid::ComputeSmallCell(split, eighth));
  }
  return cells;
}

// The index of the line of 4 x 4 cells along x that the cell at `place` lies in: its coordinates y and z of size level
// 0. `width` is the width of the cells of size level 0.
std::uint32_t FindBarLine(const grid::GridTables& tables, grid::CellPlaceIndex place, double width) {
  const Vec3 centre = grid::ComputeCellCenter(tables, place);
  const auto line_y = static_cast<std::uint32_t>(std::floor(centre.y / width));
  const auto line_z = static_cast<std::uint32_t>(std::floor(centre.z / width));
  return (4U * line_z) + line_y;
}

TEST(BuildPressureLadder, BlobsSplitByClosedFacesInOneHalvingGroup_BuildWithinTwoSizeLevelsOfEstimate) {
  // The bar's 16 lines along x are 16 blobs of 256 cells, split from each other by pieces of open area 0 (the split
  // cell's children carry their parent's line). Size level count 2, so the ladder has one rung that merges size level
  // 1 (4,096 cells) and then halving rungs: 16 * 128, 16 * 64 and 16 * 32 cells, 7,680 cells in all. Several blobs
  // share each halving group, which the estimate's own bound (max_cells + 25 cell blocks, 5,785) does not cover; the
  // cap of 2 * max_cells (8,320) does, and the estimate keeps at least that.
  constexpr double kBiggestWidth = 0.4;
  const std::vector<grid::CellId> cells = BuildCellsOfSplitBar();
  const grid::GridInputs inputs = {
      .frame = {.origin = {.x = 0.0, .y = 0.0, .z = 0.0}, .biggest_cell_width = kBiggestWidth, .size_level_count = 2},
      .active_cells = cells,
      .version = {.value = 1},
  };
  auto test_grid = grid::BuildTestGrid(inputs);
  ASSERT_TRUE(test_grid.has_value());
  BufferSizes sizes = BuildLadderBufferSizes(test_grid->grid.counts().cell_blocks, 0);
  sizes.size_level_count = 2;
  ASSERT_EQ(sizes.max_cells, 4160U);

  Prepared prepared;
  prepared.scene = BuildLadderScene(test_grid->grid, sizes, ComputeIsAllLiquid);
  ASSERT_NE(prepared.scene, nullptr);
  const grid::GridTables tables = test_grid->grid.tables(RunOn::kCpu);
  FacePieceGeometry* face_pieces = prepared.scene->snapshot.stored->face_pieces.data();
  const std::uint32_t face_place_count = sizes.max_cells / 64U * 240U;
  for (std::uint32_t place = 0; place < face_place_count; ++place) {
    if (tables.face_piece_kinds[place] != grid::FacePieceKind::kBetweenCells) {
      continue;
    }
    const std::uint32_t low_line =
        FindBarLine(tables, grid::FindCellLow(tables, grid::FacePlaceIndex{place}), kBiggestWidth);
    const std::uint32_t high_line =
        FindBarLine(tables, grid::FindCellHigh(tables, grid::FacePlaceIndex{place}), kBiggestWidth);
    if (low_line != high_line) {
      face_pieces[place].open_area = 0.0;
    }
  }
  auto equations = BuildPressureEquations(prepared.scene->inputs(), *prepared.scene->held.buffers);
  ASSERT_TRUE(equations.has_value());
  prepared.equations = *equations;
  ASSERT_EQ(prepared.equations.blobs.size(), 16U);

  const auto built = BuildPressureLadder(prepared.equations, nullptr, prepared.buffers());
  ASSERT_TRUE(built.has_value()) << static_cast<int>(built.error().error);
  std::uint32_t rung_cells = 0;
  for (std::uint32_t rung = 1; rung < prepared.ladder().rung_count; ++rung) {
    rung_cells += prepared.ladder().rungs[rung].cell_count;
  }
  EXPECT_EQ(rung_cells, 7680U);
  EXPECT_LE(rung_cells, prepared.arrays().ladder_own_weights.size());
}

// ---- Failures that carry a place ----

TEST(BuildPressureLadder, OwnWeightNotFinite_IsNotFiniteAtTheBlobFirstCell) {
  auto test_grid = BuildBoxGrid(RunOn::kCpu, {}, kCellWidth, {.x = 4, .y = 4, .z = 4});
  ASSERT_TRUE(test_grid.has_value());
  Prepared prepared;
  ASSERT_TRUE(BuildPrepared(test_grid->grid, 0, ComputeIsAllLiquid, prepared));
  ToPressureArrays(prepared.buffers()).cell_equations.data()[0].squeeze_allowance =
      std::numeric_limits<double>::infinity();
  const auto built = BuildPressureLadder(prepared.equations, nullptr, prepared.buffers());
  ASSERT_FALSE(built.has_value());
  EXPECT_EQ(built.error().error, PressureError::kNotFinite);
  EXPECT_EQ(built.error().cell_index.value, prepared.equations.blobs[0].first_cell_index.value);
  EXPECT_FALSE(std::isfinite(built.error().magnitude));
  EXPECT_EQ(prepared.ladder().equations_build_number, 0U);
}

TEST(BuildPressureLadder, TwoOwnWeightsNotFinite_ReportTheSmallerKey) {
  // Two blobs of 48 cells (x below 0.3 m and above 0.5 m in a box of 8 x 4 x 4 cells), each with one equation whose
  // own weight is infinite. Both fail in the same pass; the CPU reports the one with the smaller key, that of the
  // first blob, whose first cell is the cell of the answer.
  auto test_grid = BuildBoxGrid(RunOn::kCpu, {}, kCellWidth, {.x = 8, .y = 4, .z = 4});
  ASSERT_TRUE(test_grid.has_value());
  Prepared prepared;
  const auto is_in_a_blob = [](grid::CellId /*cell*/, Vec3 centre) {
    return centre.x < 0.3 || centre.x > 0.5;
  };
  ASSERT_TRUE(BuildPrepared(test_grid->grid, 0, is_in_a_blob, prepared));
  ASSERT_EQ(prepared.equations.blobs.size(), 2U);
  const grid::GridTables tables = test_grid->grid.tables(RunOn::kCpu);
  CellEquation* cell_equations = ToPressureArrays(prepared.buffers()).cell_equations.data();
  bool has_poisoned_first_blob = false;
  bool has_poisoned_second_blob = false;
  for (std::uint32_t equation = prepared.equations.equation_count; equation > 0; --equation) {
    const std::uint32_t place = cell_equations[equation - 1].cell_index.value;
    const bool is_second_blob = grid::ComputeCellCenter(tables, grid::CellPlaceIndex{place}).x > 0.5;
    bool& has_poisoned = is_second_blob ? has_poisoned_second_blob : has_poisoned_first_blob;
    if (!has_poisoned) {
      cell_equations[equation - 1].squeeze_allowance = std::numeric_limits<double>::infinity();
      has_poisoned = true;
    }
  }
  ASSERT_TRUE(has_poisoned_first_blob && has_poisoned_second_blob);
  const auto built = BuildPressureLadder(prepared.equations, nullptr, prepared.buffers());
  ASSERT_FALSE(built.has_value());
  EXPECT_EQ(built.error().error, PressureError::kNotFinite);
  EXPECT_EQ(built.error().cell_index.value, prepared.equations.blobs[0].first_cell_index.value);
}

TEST(BuildPressureLadder, ConnectionWeightNotFinite_IsNotFiniteAtTheBlobFirstCell) {
  // Every connection between two equations weighs the largest double, so the sum of the four connections between two
  // coarse cells of rung 1 overflows; the own weights stay finite.
  auto test_grid = BuildBoxGrid(RunOn::kCpu, {}, kCellWidth, {.x = 4, .y = 4, .z = 4});
  ASSERT_TRUE(test_grid.has_value());
  Prepared prepared;
  ASSERT_TRUE(BuildPrepared(test_grid->grid, 0, ComputeIsAllLiquid, prepared));
  PressureArrays& arrays = ToPressureArrays(prepared.buffers());
  for (std::uint32_t index = 0; index < arrays.equation_arrays.connection_count; ++index) {
    CellConnection& connection = arrays.connections.data()[index];
    if (connection.equation_low != kNoEquation && connection.equation_high != kNoEquation) {
      connection.flow_per_pressure = std::numeric_limits<double>::max();
    }
  }
  const auto built = BuildPressureLadder(prepared.equations, nullptr, prepared.buffers());
  ASSERT_FALSE(built.has_value());
  EXPECT_EQ(built.error().error, PressureError::kNotFinite);
  EXPECT_EQ(built.error().cell_index.value, prepared.equations.blobs[0].first_cell_index.value);
  EXPECT_FALSE(std::isfinite(built.error().magnitude));
  EXPECT_EQ(prepared.ladder().equations_build_number, 0U);
}

// ---- Failure keys ----

TEST(LadderFailureKeys, PassesFollowTheCpuOrderAndKeepTheirPlace) {
  // The smallest key is the first failure of the CPU half: every key of a pass is below every key of the next pass,
  // and inside a pass the keys ascend with the place.
  constexpr std::uint64_t kLastPlace = (std::uint64_t{1} << 56U) - 1;
  EXPECT_LT(ToLadderScaleFailureKey(kLastPlace), ToLadderDiagonalFailureKey(0));
  EXPECT_LT(ToLadderDiagonalFailureKey(kLastPlace), ToLadderOwnWeightFailureKey(0));
  EXPECT_LT(ToLadderOwnWeightFailureKey(kLastPlace), ToLadderConnectionFailureKey(0));
  EXPECT_LT(ToLadderConnectionFailureKey(kLastPlace), ToLadderFactorFailureKey(0));
  EXPECT_LT(ToLadderFactorFailureKey(kLastPlace), kInternalFaultFailureKey);
  EXPECT_LT(ToLadderOwnWeightFailureKey(6), ToLadderOwnWeightFailureKey(7));
  EXPECT_EQ(ToLadderScaleFailureKey(41), ToPressureFailureKey(kPassLadderScales, 41, 0, 1));
  EXPECT_EQ(ToLadderDiagonalFailureKey(40), ToPressureFailureKey(kPassLadderDiagonals, 40, 0, 1));
  EXPECT_EQ(ToLadderOwnWeightFailureKey(42), ToPressureFailureKey(kPassLadderOwnWeights, 42, 0, 1));
  EXPECT_EQ(ToLadderConnectionFailureKey(43), ToPressureFailureKey(kPassLadderConnectionWeights, 43, 0, 1));
  EXPECT_EQ(ToLadderFactorFailureKey(44), ToPressureFailureKey(kPassLadderFactors, 44, 0, 1));
  EXPECT_EQ(ToLadderFactorFailureKey(44) >> 56U, kPassLadderFactors);
  EXPECT_EQ(ToLadderFactorFailureKey(44) & (kFailureKeyItemLimit - 1), 44U);
  // A place that does not fit the key is the internal fault key, never a small key.
  EXPECT_EQ(ToLadderOwnWeightFailureKey(kFailureKeyItemLimit), kInternalFaultFailureKey);
}

TEST(LadderFailureKeys, PassKindsOfOnePassFollowTheCpuOrderEachWithItsOwnKey) {
  // The kinds of a pass in the order the CPU half checks them: inputs, input totals, direct solves, results and means.
  // The fault of a direct solve has its own pass, so it shares no key with the factor of the build.
  constexpr std::uint64_t kLastPlace = (std::uint64_t{1} << 56U) - 1;
  EXPECT_LT(ToLadderFactorFailureKey(kLastPlace), ToLadderInputFailureKey(0));
  EXPECT_LT(ToLadderInputFailureKey(kLastPlace), ToLadderInputTotalFailureKey(0));
  EXPECT_LT(ToLadderInputTotalFailureKey(kLastPlace), ToLadderTerminalSolveFailureKey(0));
  EXPECT_LT(ToLadderTerminalSolveFailureKey(kLastPlace), ToLadderResultFailureKey(0));
  EXPECT_LT(ToLadderResultFailureKey(kLastPlace), ToLadderResultMeanFailureKey(0));
  EXPECT_EQ(ToLadderTerminalSolveFailureKey(45), ToPressureFailureKey(kPassLadderTerminalSolves, 45, 0, 1));
  EXPECT_EQ(ToLadderTerminalSolveFailureKey(45) >> 56U, kPassLadderTerminalSolves);
  EXPECT_NE(ToLadderTerminalSolveFailureKey(45), ToLadderFactorFailureKey(45));
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::pressure
