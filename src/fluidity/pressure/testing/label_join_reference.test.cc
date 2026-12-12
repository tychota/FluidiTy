#include "fluidity/pressure/testing/label_join_reference.h"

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
#include "fluidity/grid/cell_block_range.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/find_cell_at_cases.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/pressure/testing/batch_cut_reference.h"

namespace fluidity::pressure {
namespace {

constexpr std::int32_t kColumnCellHeight = 20;  // 5 blocks of 4 cells over each other.

// The cells of size level 0 of a column of 5 blocks over each other: x and y 0..3, z 0..19.
std::vector<grid::CellId> BuildColumnCells() {
  std::vector<grid::CellId> cells;
  for (std::int32_t cell_z = 0; cell_z < kColumnCellHeight; ++cell_z) {
    for (std::int32_t cell_y = 0; cell_y < 4; ++cell_y) {
      for (std::int32_t cell_x = 0; cell_x < 4; ++cell_x) {
        cells.push_back(grid::ToCell(0, cell_x, cell_y, cell_z));
      }
    }
  }
  return cells;
}

// The column as a grid, its reference tables and the cell places of its cells.
struct ColumnFixture {
  grid::TestGrid test_grid;
  BatchCutGrid cut_grid;
  std::vector<std::uint32_t> place_of_z;  // [z] for x = y = 0.
  std::uint32_t cell_place_count = 0;
};

std::expected<ColumnFixture, grid::GridFailure> BuildColumn() {
  const std::vector<grid::CellId> cells = BuildColumnCells();
  const grid::GridFrame frame = grid::ToUnitFrame(1);
  std::expected<grid::TestGrid, grid::GridFailure> test_grid = grid::BuildTestGrid(grid::ToInputs(frame, cells));
  if (!test_grid.has_value()) {
    return std::unexpected(test_grid.error());
  }
  const grid::GridTables tables = test_grid->grid.tables(RunOn::kCpu);
  BatchCutGrid cut_grid = BuildBatchCutGrid(
      grid::GeometricGrid(frame, cells),
      std::span<const grid::CellBlockId>(tables.block_ids, tables.block_count)
  );
  std::vector<std::uint32_t> place_of_z;
  place_of_z.reserve(static_cast<std::size_t>(kColumnCellHeight));
  for (std::int32_t cell_z = 0; cell_z < kColumnCellHeight; ++cell_z) {
    place_of_z.push_back(grid::FindCellPlace(tables, grid::ToCell(0, 0, 0, cell_z)).value);
  }
  const std::uint32_t cell_place_count = tables.block_count * static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
  return ColumnFixture{
      .test_grid = std::move(*test_grid),
      .cut_grid = std::move(cut_grid),
      .place_of_z = std::move(place_of_z),
      .cell_place_count = cell_place_count,
  };
}

// Joins the cells x = y = 0 at the heights in `heights` that are one apart, as members.
LabelGraph BuildColumnGraph(const ColumnFixture& fixture, const std::vector<std::int32_t>& heights) {
  LabelGraph graph;
  graph.cell_place_count = fixture.cell_place_count;
  graph.is_member.assign(fixture.cell_place_count, 0);
  for (const std::int32_t height : heights) {
    graph.is_member.at(fixture.place_of_z.at(static_cast<std::size_t>(height))) = 1;
  }
  for (const std::int32_t height : heights) {
    for (const std::int32_t other : heights) {
      if (other == height + 1) {
        graph.edges.push_back({
            .place = fixture.place_of_z.at(static_cast<std::size_t>(height)),
            .neighbour_place = fixture.place_of_z.at(static_cast<std::size_t>(other)),
        });
      }
    }
  }
  return graph;
}

std::vector<grid::CellBlockRange> BuildColumnRanges(const ColumnFixture& fixture, std::uint32_t blocks_per_range) {
  const auto ranges = grid::BuildRanges(fixture.test_grid.grid, blocks_per_range);
  return ranges.has_value() ? *ranges : std::vector<grid::CellBlockRange>{};
}

std::vector<std::int32_t> BuildHeights(std::int32_t first, std::int32_t last) {
  std::vector<std::int32_t> heights;
  for (std::int32_t height = first; height <= last; ++height) {
    heights.push_back(height);
  }
  return heights;
}

TEST(ComputeFinalLabels, ChainOfJoins_SmallestLabelWins) {
  const std::vector<BatchLabelJoin> joins = {
      {.first = 9, .second = 7},
      {.first = 7, .second = 5},
      {.first = 5, .second = 2},
  };
  const std::vector<std::uint32_t> final_label = ComputeFinalLabels(joins, 10);
  EXPECT_EQ(final_label[9], 2U);
  EXPECT_EQ(final_label[7], 2U);
  EXPECT_EQ(final_label[5], 2U);
  EXPECT_EQ(final_label[2], 2U);
  EXPECT_EQ(final_label[3], 3U);
}

TEST(ComputeFinalLabels, NoJoins_EveryLabelItsOwn) {
  const std::vector<std::uint32_t> final_label = ComputeFinalLabels({}, 4);
  EXPECT_EQ(final_label, (std::vector<std::uint32_t>{0, 1, 2, 3}));
}

TEST(FindWholeGridLabels, TwoSets_EachTakesItsSmallestPlace) {
  LabelGraph graph;
  graph.cell_place_count = 8;
  graph.is_member = {1, 1, 0, 1, 1, 1, 0, 1};
  graph.edges = {
      {.place = 5, .neighbour_place = 4},
      {.place = 4, .neighbour_place = 3},
      {.place = 0, .neighbour_place = 1},
  };
  const std::vector<std::uint32_t> labels = FindWholeGridLabels(graph);
  EXPECT_EQ(labels, (std::vector<std::uint32_t>{0, 0, kNoLabel, 3, 3, 3, kNoLabel, 7}));
}

TEST(LabelJoinReference, ChainThroughFiveBatches_JoinsGiveTheWholeGridLabels) {
  const auto fixture = BuildColumn();
  ASSERT_TRUE(fixture.has_value());
  const LabelGraph graph = BuildColumnGraph(*fixture, BuildHeights(0, 19));
  const std::vector<grid::CellBlockRange> ranges = BuildColumnRanges(*fixture, 1);
  ASSERT_EQ(ranges.size(), 5U);
  const std::vector<BatchLabelJoin> joins =
      FindBatchJoins(graph, fixture->cut_grid, ranges, 1, JoinSource::kBorderCells);
  EXPECT_FALSE(FindFirstLabelJoinDifference(graph, fixture->cut_grid, ranges, 1, joins).has_value());
  const std::vector<std::uint32_t> whole_labels = FindWholeGridLabels(graph);
  EXPECT_EQ(whole_labels[fixture->place_of_z[19]], fixture->place_of_z[0]);
  // The last batch alone labels its cells from the nearest block, not from the start of the chain.
  const BatchLabels last = FindBatchLabels(graph, fixture->cut_grid, ranges[4], 1);
  EXPECT_EQ(last.label_of_place[fixture->place_of_z[19]], fixture->place_of_z[12]);
}

TEST(LabelJoinReference, NoJoinsOnAChain_IsDifferent) {
  const auto fixture = BuildColumn();
  ASSERT_TRUE(fixture.has_value());
  const LabelGraph graph = BuildColumnGraph(*fixture, BuildHeights(0, 19));
  const std::vector<grid::CellBlockRange> ranges = BuildColumnRanges(*fixture, 1);
  const auto difference = FindFirstLabelJoinDifference(graph, fixture->cut_grid, ranges, 1, {});
  ASSERT_TRUE(difference.has_value());
  EXPECT_NE(difference->find("whole-grid label"), std::string::npos) << *difference;
  EXPECT_NE(difference->find("0 joins"), std::string::npos) << *difference;
}

TEST(LabelJoinReference, JoinsFromRangeCellsOnly_AreNamed) {
  const auto fixture = BuildColumn();
  ASSERT_TRUE(fixture.has_value());
  const LabelGraph graph = BuildColumnGraph(*fixture, BuildHeights(0, 19));
  const std::vector<grid::CellBlockRange> ranges = BuildColumnRanges(*fixture, 1);
  const std::vector<BatchLabelJoin> wrong_joins =
      FindBatchJoins(graph, fixture->cut_grid, ranges, 1, JoinSource::kRangeCellsOnly);
  ASSERT_FALSE(wrong_joins.empty());
  const auto difference = FindFirstLabelJoinDifference(graph, fixture->cut_grid, ranges, 1, wrong_joins);
  ASSERT_TRUE(difference.has_value());
  EXPECT_NE(difference->find("joins from range cells only"), std::string::npos) << *difference;
}

TEST(LabelJoinReference, TwoBubblesOneAcrossARangeEdge_EachHasItsSmallestPlace) {
  const auto fixture = BuildColumn();
  ASSERT_TRUE(fixture.has_value());
  // Heights 1..2 stay in block 0; heights 7..8 cross the edge between block 1 and block 2. Ranges are {0, 1}, {2, 3},
  // {4}.
  const LabelGraph graph = BuildColumnGraph(*fixture, {1, 2, 7, 8});
  const std::vector<grid::CellBlockRange> ranges = BuildColumnRanges(*fixture, 2);
  ASSERT_EQ(ranges.size(), 3U);
  const std::vector<BatchLabelJoin> joins =
      FindBatchJoins(graph, fixture->cut_grid, ranges, 1, JoinSource::kBorderCells);
  EXPECT_FALSE(FindFirstLabelJoinDifference(graph, fixture->cut_grid, ranges, 1, joins).has_value());
  const std::vector<std::uint32_t> whole_labels = FindWholeGridLabels(graph);
  EXPECT_EQ(whole_labels[fixture->place_of_z[2]], fixture->place_of_z[1]);
  EXPECT_EQ(whole_labels[fixture->place_of_z[8]], fixture->place_of_z[7]);
  // The batch of block 2 and 3 sees the part of the bubble in block 1 only as a border cell.
  const BatchLabels second = FindBatchLabels(graph, fixture->cut_grid, ranges[1], 1);
  EXPECT_EQ(second.label_of_place[fixture->place_of_z[8]], fixture->place_of_z[7]);
}

TEST(LabelJoinReference, SetReachedOnlyThroughAStackedBorderCell_GivesAJoinAtTwoWidths) {
  const auto fixture = BuildColumn();
  ASSERT_TRUE(fixture.has_value());
  // A chain from height 4 (block 1) to height 9 (block 2); block 0 holds none of it.
  const LabelGraph graph = BuildColumnGraph(*fixture, BuildHeights(4, 9));
  const std::vector<grid::CellBlockRange> ranges = BuildColumnRanges(*fixture, 1);
  // Batch 0 loads blocks 0 and 1 at one width, and block 2 as its stacked border at two widths. The chain reaches block
  // 2 from batch 0 only there, so batch 0 adds the joins of the two cells of block 2 (heights 8 and 9) at two widths.
  const std::vector<BatchLabelJoin> one_width =
      FindBatchJoins(graph, fixture->cut_grid, ranges, 1, JoinSource::kBorderCells);
  const std::vector<BatchLabelJoin> two_widths =
      FindBatchJoins(graph, fixture->cut_grid, ranges, 2, JoinSource::kBorderCells);
  EXPECT_GT(two_widths.size(), one_width.size());
  const std::uint32_t first_label = fixture->place_of_z[4];
  ASSERT_GE(two_widths.size(), std::size_t{2});
  EXPECT_EQ(two_widths[0].first, first_label);
  EXPECT_EQ(two_widths[0].second, first_label);
  EXPECT_FALSE(FindFirstLabelJoinDifference(graph, fixture->cut_grid, ranges, 2, two_widths).has_value());
  const BatchLabels first = FindBatchLabels(graph, fixture->cut_grid, ranges[0], 2);
  EXPECT_EQ(first.label_of_place[fixture->place_of_z[9]], fixture->place_of_z[4]);
}

TEST(FindFirstLabelJoinDifference, JoinWithALabelPastTheCellPlaces_IsNamed) {
  const auto fixture = BuildColumn();
  ASSERT_TRUE(fixture.has_value());
  const LabelGraph graph = BuildColumnGraph(*fixture, BuildHeights(0, 3));
  const std::vector<grid::CellBlockRange> ranges = BuildColumnRanges(*fixture, 1);
  const std::vector<BatchLabelJoin> joins = {{.first = 0, .second = fixture->cell_place_count}};
  const auto difference = FindFirstLabelJoinDifference(graph, fixture->cut_grid, ranges, 1, joins);
  ASSERT_TRUE(difference.has_value());
  EXPECT_NE(difference->find("past the"), std::string::npos) << *difference;
}

}  // namespace
}  // namespace fluidity::pressure
