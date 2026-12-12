#include "fluidity/pressure/testing/label_join_reference.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "fluidity/base/run_on.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/cell_block_range.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/find_cell_at_cases.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/pressure/testing/batch_cut_reference.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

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
  BatchCutGrid cut_grid = BuildBatchCutGrid(grid::GeometricGrid(frame, cells), tables);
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

std::vector<BatchLabelJoin> FindJoinsWithoutSelfPairs(const std::vector<BatchLabelJoin>& joins) {
  std::vector<BatchLabelJoin> kept;
  for (const BatchLabelJoin& join : joins) {
    if (join.first != join.second) {
      kept.push_back(join);
    }
  }
  return kept;
}

bool ComputeHasText(const std::string& text, const std::string& part) {
  return text.contains(part);
}

TEST(LabelJoinReference, NoJoinsOnAChain_NamesTheSplitSet) {
  const auto fixture = BuildColumn();
  ASSERT_TRUE(fixture.has_value());
  const LabelGraph graph = BuildColumnGraph(*fixture, BuildHeights(0, 19));
  const std::vector<grid::CellBlockRange> ranges = BuildColumnRanges(*fixture, 1);
  ASSERT_EQ(ranges.size(), 5U);
  const auto difference = FindFirstLabelJoinDifference(graph, fixture->cut_grid, ranges, 1, {});
  ASSERT_TRUE(difference.has_value());
  const std::string set_text = "set " + std::to_string(fixture->place_of_z[0]) + " split across batches";
  EXPECT_TRUE(ComputeHasText(*difference, set_text)) << *difference;
  EXPECT_TRUE(ComputeHasText(*difference, "0 joins, the reference has")) << *difference;
  EXPECT_TRUE(ComputeHasText(*difference, "joins from range cells only")) << *difference;
}

TEST(LabelJoinReference, JoinsFromRangeCellsOnly_AreNamed) {
  const auto fixture = BuildColumn();
  ASSERT_TRUE(fixture.has_value());
  const LabelGraph graph = BuildColumnGraph(*fixture, BuildHeights(0, 19));
  const std::vector<grid::CellBlockRange> ranges = BuildColumnRanges(*fixture, 1);
  ASSERT_EQ(ranges.size(), 5U);
  const std::vector<BatchLabelJoin> wrong_joins =
      FindBatchJoins(graph, fixture->cut_grid, ranges, 1, JoinSource::kRangeCellsOnly);
  ASSERT_FALSE(wrong_joins.empty());
  const auto difference = FindFirstLabelJoinDifference(graph, fixture->cut_grid, ranges, 1, wrong_joins);
  ASSERT_TRUE(difference.has_value());
  EXPECT_TRUE(ComputeHasText(*difference, "split across batches")) << *difference;
  EXPECT_TRUE(ComputeHasText(*difference, "joins from range cells only")) << *difference;
}

TEST(LabelJoinReference, SelfPairsRemovedFromRangeCellJoins_AreNamedLikeNoJoins) {
  const auto fixture = BuildColumn();
  ASSERT_TRUE(fixture.has_value());
  const LabelGraph graph = BuildColumnGraph(*fixture, BuildHeights(0, 19));
  const std::vector<grid::CellBlockRange> ranges = BuildColumnRanges(*fixture, 1);
  ASSERT_EQ(ranges.size(), 5U);
  const std::vector<BatchLabelJoin> without_self_pairs =
      FindJoinsWithoutSelfPairs(FindBatchJoins(graph, fixture->cut_grid, ranges, 1, JoinSource::kRangeCellsOnly));
  EXPECT_TRUE(without_self_pairs.empty());
  const auto difference = FindFirstLabelJoinDifference(graph, fixture->cut_grid, ranges, 1, without_self_pairs);
  ASSERT_TRUE(difference.has_value());
  EXPECT_TRUE(ComputeHasText(*difference, "split across batches")) << *difference;
  EXPECT_TRUE(ComputeHasText(*difference, "joins from range cells only")) << *difference;
}

TEST(LabelJoinReference, BorderJoinsWithTheirSelfPairsRemoved_StillPass) {
  const auto fixture = BuildColumn();
  ASSERT_TRUE(fixture.has_value());
  const LabelGraph graph = BuildColumnGraph(*fixture, BuildHeights(0, 19));
  const std::vector<grid::CellBlockRange> ranges = BuildColumnRanges(*fixture, 1);
  ASSERT_EQ(ranges.size(), 5U);
  const std::vector<BatchLabelJoin> without_self_pairs =
      FindJoinsWithoutSelfPairs(FindBatchJoins(graph, fixture->cut_grid, ranges, 1, JoinSource::kBorderCells));
  ASSERT_FALSE(without_self_pairs.empty());
  EXPECT_FALSE(FindFirstLabelJoinDifference(graph, fixture->cut_grid, ranges, 1, without_self_pairs).has_value());
}

TEST(LabelJoinReference, JoinsOfTwoDifferentSets_AreNamedAsMerged) {
  const auto fixture = BuildColumn();
  ASSERT_TRUE(fixture.has_value());
  // Two chains, heights 0..3 and 8..11, in blocks 0 and 2: two sets. One join between their labels merges them.
  std::vector<std::int32_t> heights = BuildHeights(0, 3);
  for (const std::int32_t height : BuildHeights(8, 11)) {
    heights.push_back(height);
  }
  const LabelGraph graph = BuildColumnGraph(*fixture, heights);
  const std::vector<grid::CellBlockRange> ranges = BuildColumnRanges(*fixture, 1);
  ASSERT_EQ(ranges.size(), 5U);
  std::vector<BatchLabelJoin> joins = FindBatchJoins(graph, fixture->cut_grid, ranges, 1, JoinSource::kBorderCells);
  joins.push_back({.first = fixture->place_of_z[0], .second = fixture->place_of_z[8]});
  const auto difference = FindFirstLabelJoinDifference(graph, fixture->cut_grid, ranges, 1, joins);
  ASSERT_TRUE(difference.has_value());
  EXPECT_TRUE(ComputeHasText(*difference, "sets merged")) << *difference;
}

TEST(LabelJoinReference, EdgeNoBatchSees_IsABadInputNotAJoinFailure) {
  const auto fixture = BuildColumn();
  ASSERT_TRUE(fixture.has_value());
  // An edge from height 0 (block 0) to height 12 (block 3) joins blocks that do not touch: no batch loads both.
  LabelGraph graph = BuildColumnGraph(*fixture, {0, 12});
  graph.edges.push_back({.place = fixture->place_of_z[0], .neighbour_place = fixture->place_of_z[12]});
  const std::vector<grid::CellBlockRange> ranges = BuildColumnRanges(*fixture, 1);
  ASSERT_EQ(ranges.size(), 5U);
  const std::vector<BatchLabelJoin> joins =
      FindBatchJoins(graph, fixture->cut_grid, ranges, 1, JoinSource::kBorderCells);
  const auto difference = FindFirstLabelJoinDifference(graph, fixture->cut_grid, ranges, 1, joins);
  ASSERT_TRUE(difference.has_value());
  EXPECT_TRUE(ComputeHasText(*difference, "bad input to the reference")) << *difference;
  EXPECT_TRUE(ComputeHasText(*difference, "seen by no batch")) << *difference;
  EXPECT_FALSE(ComputeHasText(*difference, "whole-grid label")) << *difference;
}

TEST(LabelJoinReference, GraphOfAnotherPlaceCount_IsABadInput) {
  const auto fixture = BuildColumn();
  ASSERT_TRUE(fixture.has_value());
  LabelGraph graph = BuildColumnGraph(*fixture, BuildHeights(0, 3));
  const std::vector<grid::CellBlockRange> ranges = BuildColumnRanges(*fixture, 1);
  ASSERT_EQ(ranges.size(), 5U);
  graph.cell_place_count += 1;
  graph.is_member.push_back(0);
  const auto difference = FindFirstLabelJoinDifference(graph, fixture->cut_grid, ranges, 1, {});
  ASSERT_TRUE(difference.has_value());
  EXPECT_TRUE(ComputeHasText(*difference, "bad input to the reference")) << *difference;
  EXPECT_TRUE(ComputeHasText(*difference, "cell places")) << *difference;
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

TEST(LabelJoinReference, JoinsOfEitherWidthCount_GiveTheWholeGridLabels) {
  const auto fixture = BuildColumn();
  ASSERT_TRUE(fixture.has_value());
  // A chain from height 4 (block 1) to height 9 (block 2); one block per range, so batch 0 loads block 2 only as the
  // stacked border of its second width.
  const LabelGraph graph = BuildColumnGraph(*fixture, BuildHeights(4, 9));
  const std::vector<grid::CellBlockRange> ranges = BuildColumnRanges(*fixture, 1);
  ASSERT_EQ(ranges.size(), 5U);
  const std::vector<BatchLabelJoin> first_width_joins =
      FindBatchJoins(graph, fixture->cut_grid, ranges, 1, JoinSource::kBorderCells);
  const std::vector<BatchLabelJoin> two_widths_joins =
      FindBatchJoins(graph, fixture->cut_grid, ranges, 2, JoinSource::kBorderCells);
  EXPECT_GT(two_widths_joins.size(), first_width_joins.size());
  // The joins of either width pass the check of either width: the first border alone joins every set.
  EXPECT_FALSE(FindFirstLabelJoinDifference(graph, fixture->cut_grid, ranges, 1, first_width_joins).has_value());
  EXPECT_FALSE(FindFirstLabelJoinDifference(graph, fixture->cut_grid, ranges, 2, two_widths_joins).has_value());
  EXPECT_FALSE(FindFirstLabelJoinDifference(graph, fixture->cut_grid, ranges, 2, first_width_joins).has_value());
  EXPECT_FALSE(FindFirstLabelJoinDifference(graph, fixture->cut_grid, ranges, 1, two_widths_joins).has_value());
  const std::vector<std::uint32_t> whole_labels = FindWholeGridLabels(graph);
  const std::vector<std::uint32_t> first_final_label = ComputeFinalLabels(first_width_joins, fixture->cell_place_count);
  const std::vector<std::uint32_t> two_widths_final_label =
      ComputeFinalLabels(two_widths_joins, fixture->cell_place_count);
  const BatchLabels last_batch = FindBatchLabels(graph, fixture->cut_grid, ranges[2], 1);
  const std::uint32_t last_place = fixture->place_of_z[9];
  EXPECT_EQ(first_final_label[last_batch.label_of_place[last_place]], whole_labels[last_place]);
  EXPECT_EQ(two_widths_final_label[last_batch.label_of_place[last_place]], whole_labels[last_place]);
}

// A grid of two size levels as a graph of its face pieces: the grid of BuildTwoLevelGrid with big cells of 0.1 m, 16 x
// 4 x 4 of them, the ones in [0.2, 0.6) x [0.1, 0.3) x [0.1, 0.3) m split into small cells of 0.05 m. Members are the
// active cells whose centre has x below 0.3 m or above 0.5 m (liquid, say): two sets, each of mixed size levels. Edges
// are the face pieces of kind kBetweenCells whose two cells are both members, so a big cell has an edge to each of the
// small cells across its split side, found from the grid's face places, not from hand-given pairs.
struct TwoLevelFixture {
  grid::TestGrid test_grid;
  BatchCutGrid cut_grid;
  LabelGraph graph;
};

std::expected<TwoLevelFixture, grid::GridFailure> BuildTwoLevelFixture() {
  const contact::DomainBox split_box = {
      .low_corner = {.x = 0.2, .y = 0.1, .z = 0.1},
      .high_corner = {.x = 0.6, .y = 0.3, .z = 0.3},
  };
  std::expected<grid::TestGrid, grid::GridFailure> test_grid =
      BuildTwoLevelGrid(RunOn::kCpu, {}, 0.05, {.x = 16, .y = 4, .z = 4}, split_box);
  if (!test_grid.has_value()) {
    return std::unexpected(test_grid.error());
  }
  const grid::GridTables tables = test_grid->grid.tables(RunOn::kCpu);
  const std::uint32_t cell_place_count = tables.block_count * static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
  std::vector<grid::CellId> active_cells;
  LabelGraph graph;
  graph.cell_place_count = cell_place_count;
  graph.is_member.assign(cell_place_count, 0);
  for (std::uint32_t place = 0; place < cell_place_count; ++place) {
    if (tables.cell_states[place] != grid::CellState::kActive) {
      continue;
    }
    const grid::CellId cell = grid::ToCellId(tables, grid::CellPlaceIndex{place});
    active_cells.push_back(cell);
    const double cell_width = grid::ComputeCellWidth(tables.frame, grid::ToSizeLevel(cell));
    const double centre_x = tables.frame.origin.x + ((grid::ToCellCoord(cell).x + 0.5) * cell_width);
    graph.is_member[place] = (centre_x < 0.3 || centre_x > 0.5) ? 1 : 0;
  }
  const std::uint32_t face_place_count = tables.block_count * 240U;
  for (std::uint32_t face_place = 0; face_place < face_place_count; ++face_place) {
    if (tables.face_piece_kinds[face_place] != grid::FacePieceKind::kBetweenCells) {
      continue;
    }
    const grid::FacePlaceIndex face{face_place};
    const std::uint32_t low_place = grid::FindCellLow(tables, face).value;
    const std::uint32_t high_place = grid::FindCellHigh(tables, face).value;
    if (graph.is_member.at(low_place) != 0 && graph.is_member.at(high_place) != 0) {
      graph.edges.push_back({.place = low_place, .neighbour_place = high_place});
    }
  }
  BatchCutGrid cut_grid = BuildBatchCutGrid(grid::GeometricGrid(tables.frame, active_cells), tables);
  return TwoLevelFixture{
      .test_grid = std::move(*test_grid),
      .cut_grid = std::move(cut_grid),
      .graph = std::move(graph),
  };
}

std::size_t ComputeDistinctLabelCount(const std::vector<std::uint32_t>& labels) {
  std::vector<std::uint32_t> distinct_labels;
  for (const std::uint32_t label : labels) {
    if (label != kNoLabel && std::ranges::find(distinct_labels, label) == distinct_labels.end()) {
      distinct_labels.push_back(label);
    }
  }
  return distinct_labels.size();
}

// A cut to check: the blocks of each range and the widths of the border.
struct CutChoice {
  std::uint32_t blocks_per_range = 1;
  std::uint32_t width_count = 1;
};

// Checks the border joins of the cut `choice`: the first difference from the whole-grid labels, "no joins" when the cut
// has several ranges and no join, or empty when the joins give the whole-grid labels.
std::optional<std::string> FindProblemAtCut(const TwoLevelFixture& fixture, CutChoice choice) {
  const auto ranges = grid::BuildRanges(fixture.test_grid.grid, choice.blocks_per_range);
  if (!ranges.has_value()) {
    return "no ranges";
  }
  const std::vector<BatchLabelJoin> joins =
      FindBatchJoins(fixture.graph, fixture.cut_grid, *ranges, choice.width_count, JoinSource::kBorderCells);
  if (joins.empty() && ranges->size() > 1) {
    return "no joins";
  }
  return FindFirstLabelJoinDifference(fixture.graph, fixture.cut_grid, *ranges, choice.width_count, joins);
}

TEST(LabelJoinReference, TwoLevelGridFromItsFacePieces_JoinsGiveTheWholeGridLabelsAtEveryCut) {
  const auto fixture = BuildTwoLevelFixture();
  ASSERT_TRUE(fixture.has_value());
  EXPECT_EQ(ComputeDistinctLabelCount(FindWholeGridLabels(fixture->graph)), 2U);
  ASSERT_FALSE(fixture->graph.edges.empty());
  ASSERT_GE(fixture->test_grid.grid.tables(RunOn::kCpu).block_count, 4U);
  for (const CutChoice choice : {
           CutChoice{.blocks_per_range = 1, .width_count = 1},
           CutChoice{.blocks_per_range = 1, .width_count = 2},
           CutChoice{.blocks_per_range = 2, .width_count = 1},
           CutChoice{.blocks_per_range = 2, .width_count = 2},
           CutChoice{.blocks_per_range = 3, .width_count = 1},
           CutChoice{.blocks_per_range = 3, .width_count = 2},
       }) {
    const std::optional<std::string> problem = FindProblemAtCut(*fixture, choice);
    EXPECT_FALSE(problem.has_value()) << choice.blocks_per_range << " blocks per range, " << choice.width_count
                                      << " widths: " << problem.value_or("");
  }
}

TEST(LabelJoinReference, TwoLevelGridFromItsFacePieces_NoJoinsAreNamedWhenTheCutSplitsASet) {
  const auto fixture = BuildTwoLevelFixture();
  ASSERT_TRUE(fixture.has_value());
  const auto ranges = grid::BuildRanges(fixture->test_grid.grid, 1);
  ASSERT_TRUE(ranges.has_value());
  const auto difference = FindFirstLabelJoinDifference(fixture->graph, fixture->cut_grid, *ranges, 1, {});
  ASSERT_TRUE(difference.has_value());
  EXPECT_TRUE(ComputeHasText(*difference, "split across batches")) << *difference;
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
