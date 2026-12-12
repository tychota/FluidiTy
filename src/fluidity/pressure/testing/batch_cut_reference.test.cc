#include "fluidity/pressure/testing/batch_cut_reference.h"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "fluidity/base/run_on.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/cell_block_range_cases.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/grid/testing/staggered_grid_cases.h"

namespace fluidity::pressure {
namespace {

using grid::CellBlockIndex;
using grid::CellBlockRange;

constexpr std::uint32_t kColumnBlockCount = 5;
constexpr std::int32_t kColumnCellHeight = 20;  // 4 cells per block.

// The cells of size level 0 of a column of 5 blocks over each other: x and y 0..3, z 0..19.
std::vector<grid::CellId> BuildColumnCells() {
  std::vector<grid::CellId> cells;
  cells.reserve(std::size_t{16} * static_cast<std::size_t>(kColumnCellHeight));
  for (std::int32_t cell_z = 0; cell_z < kColumnCellHeight; ++cell_z) {
    for (std::int32_t cell_y = 0; cell_y < 4; ++cell_y) {
      for (std::int32_t cell_x = 0; cell_x < 4; ++cell_x) {
        cells.push_back(grid::ToCell(0, cell_x, cell_y, cell_z));
      }
    }
  }
  return cells;
}

// A grid and its tables for the reference.
struct CutFixture {
  grid::TestGrid test_grid;
  BatchCutGrid cut_grid;
};

std::vector<std::uint32_t> ToNumbers(const std::vector<CellBlockIndex>& blocks) {
  std::vector<std::uint32_t> numbers;
  numbers.reserve(blocks.size());
  for (const CellBlockIndex block : blocks) {
    numbers.push_back(block.value);
  }
  return numbers;
}

std::vector<CellBlockRange> ToRanges(const std::vector<std::vector<std::uint32_t>>& first_and_count) {
  std::vector<CellBlockRange> ranges;
  ranges.reserve(first_and_count.size());
  for (const std::vector<std::uint32_t>& entry : first_and_count) {
    ranges.push_back({.first_block = entry.at(0), .block_count = entry.at(1)});
  }
  return ranges;
}

// Builds the grid of `cells` in a frame of `size_level_count` size levels and the reference tables of it.
std::expected<CutFixture, grid::GridFailure>
BuildFixture(int size_level_count, const std::vector<grid::CellId>& cells) {
  const grid::GridFrame frame = grid::ToUnitFrame(size_level_count);
  std::expected<grid::TestGrid, grid::GridFailure> test_grid = grid::BuildTestGrid(grid::ToInputs(frame, cells));
  if (!test_grid.has_value()) {
    return std::unexpected(test_grid.error());
  }
  const grid::GridTables tables = test_grid->grid.tables(RunOn::kCpu);
  const BatchCutGrid cut_grid = BuildBatchCutGrid(grid::GeometricGrid(frame, cells), tables);
  return CutFixture{.test_grid = std::move(*test_grid), .cut_grid = cut_grid};
}

TEST(FindLoadedBlocks, ColumnMiddleBlock_LoadsBothNeighboursAtOneWidth) {
  const auto fixture = BuildFixture(1, BuildColumnCells());
  ASSERT_TRUE(fixture.has_value());
  EXPECT_EQ(
      ToNumbers(
          FindLoadedBlocks(fixture->cut_grid, BatchBorderRule::kReadBlocks, {.first_block = 2, .block_count = 1}, 1)
      ),
      (std::vector<std::uint32_t>{1, 2, 3})
  );
}

TEST(FindLoadedBlocks, ColumnEndBlock_LoadsOneMoreBlockPerWidth) {
  const auto fixture = BuildFixture(1, BuildColumnCells());
  ASSERT_TRUE(fixture.has_value());
  const CellBlockRange range = {.first_block = 0, .block_count = 1};
  EXPECT_EQ(
      ToNumbers(FindLoadedBlocks(fixture->cut_grid, BatchBorderRule::kReadBlocks, range, 1)),
      (std::vector<std::uint32_t>{0, 1})
  );
  EXPECT_EQ(
      ToNumbers(FindLoadedBlocks(fixture->cut_grid, BatchBorderRule::kReadBlocks, range, 2)),
      (std::vector<std::uint32_t>{0, 1, 2})
  );
  EXPECT_EQ(
      ToNumbers(FindLoadedBlocks(fixture->cut_grid, BatchBorderRule::kOneLayerForTwoWidths, range, 2)),
      (std::vector<std::uint32_t>{0, 1})
  );
}

TEST(FindBatchBorder, SmallBlockOfSplitCorner_HasTheBiggerBlock) {
  const auto fixture = BuildFixture(2, grid::BuildSplitCornerCells());
  ASSERT_TRUE(fixture.has_value());
  const std::vector<CellBlockIndex> blocks = {{.value = 1}};
  const std::vector<CellBlockIndex> border = FindBatchBorder(fixture->cut_grid, BatchBorderRule::kReadBlocks, blocks);
  ASSERT_FALSE(border.empty());
  EXPECT_EQ(border.front().value, 0U);
}

TEST(FindBatchCut, ColumnAtFourBlocksOneWidth_IsRangesOfThree) {
  const auto fixture = BuildFixture(1, BuildColumnCells());
  ASSERT_TRUE(fixture.has_value());
  EXPECT_EQ(
      FindLargestBlocksPerRange(fixture->test_grid.grid, fixture->cut_grid, BatchBorderRule::kReadBlocks, 4, 1),
      std::optional<std::uint32_t>(3)
  );
  const std::vector<CellBlockRange> cut =
      FindBatchCut(fixture->test_grid.grid, fixture->cut_grid, BatchBorderRule::kReadBlocks, 4, 1);
  const std::vector<CellBlockRange> expected = ToRanges({{0, 3}, {3, 2}});
  EXPECT_TRUE(ComputeIsSameCut(cut, expected));
}

TEST(FindBatchCut, ColumnAtFourBlocksTwoWidths_HasNoCut) {
  const auto fixture = BuildFixture(1, BuildColumnCells());
  ASSERT_TRUE(fixture.has_value());
  EXPECT_FALSE(FindLargestBlocksPerRange(fixture->test_grid.grid, fixture->cut_grid, BatchBorderRule::kReadBlocks, 4, 2)
                   .has_value());
  EXPECT_TRUE(FindBatchCut(fixture->test_grid.grid, fixture->cut_grid, BatchBorderRule::kReadBlocks, 4, 2).empty());
}

// One size level, 1 m cells: {3,3,0} in block 0, {4,3,0} in block 1, {6,6,0} in block 2 (the grid's own example of a
// border made of returned places alone falling short).
std::vector<grid::CellId> BuildFacePieceKeptElsewhereCells() {
  return {grid::ToCell(0, 3, 3, 0), grid::ToCell(0, 4, 3, 0), grid::ToCell(0, 6, 6, 0)};
}

std::vector<std::uint32_t> FindLoadedNumbers(const CutFixture& fixture, BatchBorderRule rule, CellBlockRange range) {
  return ToNumbers(FindLoadedBlocks(fixture.cut_grid, rule, range, 1));
}

TEST(FindLoadedBlocks, FacePieceKeptInAnotherBlock_IsLoadedWithItsCell) {
  const auto fixture = BuildFixture(1, BuildFacePieceKeptElsewhereCells());
  ASSERT_TRUE(fixture.has_value());
  // The +Y face piece of {4,3,0} is kept in block 2: the range {1, 1} reads it.
  EXPECT_EQ(
      FindLoadedNumbers(*fixture, BatchBorderRule::kReadBlocks, {.first_block = 1, .block_count = 1}),
      (std::vector<std::uint32_t>{0, 1, 2})
  );
  // A face piece kept in block 2 reads its cell {4,3,0} of block 1, and transfer's reader inside kTouchingCells adds
  // block 0 (grid/testing/grid_support.h): the range {2, 1} loads {0, 1, 2}.
  EXPECT_EQ(
      FindLoadedNumbers(*fixture, BatchBorderRule::kReadBlocks, {.first_block = 2, .block_count = 1}),
      (std::vector<std::uint32_t>{0, 1, 2})
  );
}

TEST(FindLoadedBlocks, FacePieceKeptInAnotherBlock_TouchingCellsOnlyMissesIt) {
  const auto fixture = BuildFixture(1, BuildFacePieceKeptElsewhereCells());
  ASSERT_TRUE(fixture.has_value());
  EXPECT_EQ(
      FindLoadedNumbers(*fixture, BatchBorderRule::kTouchingCellsOnly, {.first_block = 1, .block_count = 1}),
      (std::vector<std::uint32_t>{0, 1})
  );
  EXPECT_EQ(
      FindLoadedNumbers(*fixture, BatchBorderRule::kTouchingCellsOnly, {.first_block = 2, .block_count = 1}),
      (std::vector<std::uint32_t>{2})
  );
}

TEST(FindFirstBatchCutDifference, TouchingCellsOnly_IsNamed) {
  const auto fixture = BuildFixture(1, BuildFacePieceKeptElsewhereCells());
  ASSERT_TRUE(fixture.has_value());
  const std::vector<CellBlockRange> wrong_cut =
      FindBatchCut(fixture->test_grid.grid, fixture->cut_grid, BatchBorderRule::kTouchingCellsOnly, 2, 1);
  ASSERT_FALSE(wrong_cut.empty());
  const auto difference = FindFirstBatchCutDifference(fixture->test_grid.grid, fixture->cut_grid, 2, 1, wrong_cut);
  ASSERT_TRUE(difference.has_value());
  EXPECT_NE(difference->find("touching cells only"), std::string::npos) << *difference;
}

TEST(FindFirstBatchCutDifference, ReferenceCut_HasNoDifference) {
  const auto fixture = BuildFixture(1, BuildColumnCells());
  ASSERT_TRUE(fixture.has_value());
  const std::vector<CellBlockRange> cut =
      FindBatchCut(fixture->test_grid.grid, fixture->cut_grid, BatchBorderRule::kReadBlocks, 4, 1);
  EXPECT_FALSE(FindFirstBatchCutDifference(fixture->test_grid.grid, fixture->cut_grid, 4, 1, cut).has_value());
}

TEST(FindFirstBatchCutDifference, OneLayerForTwoWidths_IsNamed) {
  const auto fixture = BuildFixture(1, BuildColumnCells());
  ASSERT_TRUE(fixture.has_value());
  const std::vector<CellBlockRange> wrong_cut =
      FindBatchCut(fixture->test_grid.grid, fixture->cut_grid, BatchBorderRule::kOneLayerForTwoWidths, 4, 2);
  ASSERT_FALSE(wrong_cut.empty());
  const auto difference = FindFirstBatchCutDifference(fixture->test_grid.grid, fixture->cut_grid, 4, 2, wrong_cut);
  ASSERT_TRUE(difference.has_value());
  EXPECT_NE(difference->find("one layer for two widths"), std::string::npos) << *difference;
}

TEST(FindFirstBatchCutDifference, FewerRangesThanTheReference_SaysTheCounts) {
  const auto fixture = BuildFixture(1, BuildColumnCells());
  ASSERT_TRUE(fixture.has_value());
  const std::vector<CellBlockRange> one_range = {{.first_block = 0, .block_count = kColumnBlockCount}};
  const auto difference = FindFirstBatchCutDifference(fixture->test_grid.grid, fixture->cut_grid, 4, 1, one_range);
  ASSERT_TRUE(difference.has_value());
  EXPECT_NE(difference->find("2 ranges"), std::string::npos) << *difference;
}

}  // namespace
}  // namespace fluidity::pressure
