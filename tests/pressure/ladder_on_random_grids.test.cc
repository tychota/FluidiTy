// The first rung of the pressure ladder on the random grids: the members of each coarse cell lie in one cell block, and
// the coarse cells are numbered by (cell block, blob, merged cell id), checked against a sort made by the test.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <set>
#include <tuple>
#include <utility>
#include <vector>

#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_ladder.h"
#include "fluidity/pressure/pressure_ladder_steps.h"
#include "fluidity/pressure/testing/ladder_scenes.h"

namespace fluidity::pressure {
namespace {

// clang-tidy: a test expands one branch for each EXPECT_ macro, so a loop of checks counts as complex.
// NOLINTBEGIN(readability-function-cognitive-complexity)

constexpr std::size_t kGridCount = 100;  // The first of BuildShuffledRandomGrids().

// The key of one equation by the rule of the design, written out by the test: its cell block, its blob and the cell its
// cell merges into. A blob of at most 32 equations is not merged; for the others the size level whose cells merge is
// the smallest size level (the largest number) among them, and size level 0 halves its coordinates with a floor.
using Key = std::tuple<std::uint32_t, std::uint32_t, std::uint64_t>;

std::int32_t FindFloorOfHalf(std::int32_t coordinate) {
  return coordinate >= 0 ? coordinate / 2 : -((1 - coordinate) / 2);
}

std::vector<Key> BuildExpectedKeys(const PressureArrays& arrays, const grid::GridTables& tables, std::uint32_t count) {
  std::vector<std::uint32_t> equations_of_blob;
  for (std::uint32_t equation = 0; equation < count; ++equation) {
    const std::uint32_t blob = arrays.cell_equations.data()[equation].blob_index;
    if (blob >= equations_of_blob.size()) {
      equations_of_blob.resize(blob + 1, 0);
    }
    ++equations_of_blob[blob];
  }
  int merge_size_level = -1;
  for (std::uint32_t equation = 0; equation < count; ++equation) {
    const CellEquation& cell_equation = arrays.cell_equations.data()[equation];
    if (equations_of_blob[cell_equation.blob_index] > 32) {
      const grid::CellId cell = grid::ToCellId(tables, cell_equation.cell_index);
      merge_size_level = std::max(merge_size_level, static_cast<int>(grid::ToSizeLevel(cell)));
    }
  }
  std::vector<Key> keys;
  for (std::uint32_t equation = 0; equation < count; ++equation) {
    const CellEquation& cell_equation = arrays.cell_equations.data()[equation];
    grid::CellId cell = grid::ToCellId(tables, cell_equation.cell_index);
    if (equations_of_blob[cell_equation.blob_index] > 32) {
      if (merge_size_level >= 1 && static_cast<int>(grid::ToSizeLevel(cell)) == merge_size_level) {
        cell = grid::ComputeBigCell(cell);
      } else if (merge_size_level == 0) {
        const grid::CellCoord coord = grid::ToCellCoord(cell);
        cell = grid::ToCellId(
            grid::SizeLevel{0},
            {.x = FindFloorOfHalf(coord.x), .y = FindFloorOfHalf(coord.y), .z = FindFloorOfHalf(coord.z)}
        );
      }
    }
    keys.emplace_back(cell_equation.cell_index.value / 64U, cell_equation.blob_index, cell.value);
  }
  return keys;
}

TEST(BuildPressureLadder, FirstRungMembersShareOneBlock) {
  const grid::RandomGridsWithCheckers& random_grids = grid::FindRandomGridsWithCheckers();
  ASSERT_GE(random_grids.grids.size(), kGridCount);
  std::size_t merged_grid_count = 0;  // Grids where rung 1 has fewer cells than the equations: some blob was merged.
  std::size_t mixed_grid_count = 0;  // Grids with a rung 2 that merges after a rung 1 that merged small siblings.
  for (std::size_t grid_index = 0; grid_index < kGridCount; ++grid_index) {
    const grid::StaggeredGrid& staggered_grid = random_grids.grids[grid_index].grid;
    const BufferSizes sizes = BuildLadderBufferSizes(staggered_grid.counts().cell_blocks, 0);
    // Two volumes of liquid: liquid in the cells whose centre has x below 1 m or above 2 m, air between.
    const std::unique_ptr<LadderScene> scene =
        BuildLadderScene(staggered_grid, sizes, [](grid::CellId /*cell*/, Vec3 centre) {
          return centre.x < 1.0 || centre.x > 2.0;
        });
    ASSERT_NE(scene, nullptr) << "grid " << grid_index;
    auto equations = BuildPressureEquations(scene->inputs(), *scene->held.buffers);
    ASSERT_TRUE(equations.has_value()) << "grid " << grid_index;
    EXPECT_EQ(equations->blobs.size(), 2U) << "grid " << grid_index;
    const auto built = BuildPressureLadder(*equations, nullptr, *scene->held.buffers);
    ASSERT_TRUE(built.has_value()) << "grid " << grid_index;
    const PressureArrays& arrays = ToPressureArrays(*scene->held.buffers);
    const LadderRung& rung_one = arrays.built_ladder.rungs[1];
    ASSERT_EQ(rung_one.member_count, equations->equation_count) << "grid " << grid_index;
    const std::vector<Key> keys =
        BuildExpectedKeys(arrays, staggered_grid.tables(RunOn::kCpu), equations->equation_count);
    // The key of each coarse cell, from its members: all equal, since the members lie in one block, one blob and one
    // merged cell; and the keys ascend from one coarse cell to the next.
    std::vector<std::vector<std::uint32_t>> members(rung_one.cell_count);
    for (std::uint32_t equation = 0; equation < equations->equation_count; ++equation) {
      const std::uint32_t coarse = arrays.ladder_coarse_cell_of_cell.data()[rung_one.first_member + equation];
      ASSERT_LT(coarse, rung_one.cell_count) << "grid " << grid_index;
      members[coarse].push_back(equation);
    }
    std::set<Key> keys_seen;
    // Each (blob, merged cell id) must be in exactly one coarse cell: a group that fell in two cell blocks would give
    // two coarse cells with the same (blob, merged cell id) and one entry here.
    std::set<std::pair<std::uint32_t, std::uint64_t>> blob_and_merged_cells;
    for (std::uint32_t coarse = 0; coarse < rung_one.cell_count; ++coarse) {
      ASSERT_FALSE(members[coarse].empty()) << "grid " << grid_index << " coarse cell " << coarse;
      const Key first_key = keys[members[coarse].front()];
      for (const std::uint32_t equation : members[coarse]) {
        EXPECT_EQ(keys[equation], first_key) << "grid " << grid_index << " coarse cell " << coarse;
      }
      if (coarse > 0) {
        EXPECT_LT(*keys_seen.rbegin(), first_key) << "grid " << grid_index << " coarse cell " << coarse;
      }
      keys_seen.insert(first_key);
      blob_and_merged_cells.insert({std::get<1>(first_key), std::get<2>(first_key)});
    }
    EXPECT_EQ(keys_seen.size(), rung_one.cell_count) << "grid " << grid_index;
    EXPECT_EQ(blob_and_merged_cells.size(), rung_one.cell_count) << "grid " << grid_index;
    merged_grid_count += rung_one.cell_count < equations->equation_count ? 1U : 0U;
    mixed_grid_count += arrays.built_ladder.rung_count > 2 ? 1U : 0U;
  }
  // The check is not empty: most grids merge on rung 1, and some go on to rung 2 and more.
  EXPECT_GT(merged_grid_count, kGridCount / 2);
  EXPECT_GT(mixed_grid_count, 0U);
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::pressure
