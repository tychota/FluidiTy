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

TEST(LabelJoinReference, MemberListOfAnotherSize_IsABadInput) {
  const auto fixture = BuildColumn();
  ASSERT_TRUE(fixture.has_value());
  LabelGraph graph = BuildColumnGraph(*fixture, BuildHeights(0, 3));
  const std::vector<grid::CellBlockRange> ranges = BuildColumnRanges(*fixture, 1);
  ASSERT_EQ(ranges.size(), 5U);
  graph.is_member.pop_back();
  const auto difference = FindFirstLabelJoinDifference(graph, fixture->cut_grid, ranges, 1, {});
  ASSERT_TRUE(difference.has_value());
  EXPECT_TRUE(ComputeHasText(*difference, "bad input to the reference")) << *difference;
  EXPECT_TRUE(ComputeHasText(*difference, "member list")) << *difference;
}

TEST(LabelJoinReference, EdgePastTheCellPlaces_IsABadInput) {
  const auto fixture = BuildColumn();
  ASSERT_TRUE(fixture.has_value());
  LabelGraph graph = BuildColumnGraph(*fixture, BuildHeights(0, 3));
  const std::vector<grid::CellBlockRange> ranges = BuildColumnRanges(*fixture, 1);
  ASSERT_EQ(ranges.size(), 5U);
  graph.edges.push_back({.place = fixture->place_of_z[3], .neighbour_place = fixture->cell_place_count});
  const auto difference = FindFirstLabelJoinDifference(graph, fixture->cut_grid, ranges, 1, {});
  ASSERT_TRUE(difference.has_value());
  EXPECT_TRUE(ComputeHasText(*difference, "bad input to the reference")) << *difference;
  EXPECT_TRUE(ComputeHasText(*difference, "has a place past the")) << *difference;
}

TEST(LabelJoinReference, EdgeBetweenCellsThatAreNotMembers_IsNotABadInput) {
  const auto fixture = BuildColumn();
  ASSERT_TRUE(fixture.has_value());
  // The edge from height 0 to height 12 joins blocks that no batch loads together, but height 12 is not a member, so
  // the labelling ignores the edge and the check does not name it.
  LabelGraph graph = BuildColumnGraph(*fixture, {0, 1});
  graph.edges.push_back({.place = fixture->place_of_z[0], .neighbour_place = fixture->place_of_z[12]});
  const std::vector<grid::CellBlockRange> ranges = BuildColumnRanges(*fixture, 1);
  ASSERT_EQ(ranges.size(), 5U);
  const std::vector<BatchLabelJoin> joins =
      FindBatchJoins(graph, fixture->cut_grid, ranges, 1, JoinSource::kBorderCells);
  EXPECT_FALSE(FindFirstLabelJoinDifference(graph, fixture->cut_grid, ranges, 1, joins).has_value());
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

// Expects the joins of `width_count` widths to give the last cell of the chain the whole-grid label, which its own
// batch does not find alone.
void CheckJoinsGiveTheChainEnd(
    const ColumnFixture& fixture,
    const LabelGraph& graph,
    std::span<const grid::CellBlockRange> ranges,
    std::uint32_t width_count,
    std::span<const BatchLabelJoin> joins
) {
  EXPECT_FALSE(FindFirstLabelJoinDifference(graph, fixture.cut_grid, ranges, width_count, joins).has_value())
      << width_count << " widths";
  const std::uint32_t last_place = fixture.place_of_z[19];
  const BatchLabels last_batch = FindBatchLabels(graph, fixture.cut_grid, ranges[4], width_count);
  const std::uint32_t whole_label = FindWholeGridLabels(graph)[last_place];
  EXPECT_NE(last_batch.label_of_place[last_place], whole_label) << width_count << " widths";
  const std::vector<std::uint32_t> final_label = ComputeFinalLabels(joins, fixture.cell_place_count);
  EXPECT_EQ(final_label[last_batch.label_of_place[last_place]], whole_label) << width_count << " widths";
}

// Expects that no join at all splits the chain at `width_count` widths.
void CheckNoJoinsSplitTheChain(
    const ColumnFixture& fixture,
    const LabelGraph& graph,
    std::span<const grid::CellBlockRange> ranges,
    std::uint32_t width_count
) {
  const auto difference = FindFirstLabelJoinDifference(graph, fixture.cut_grid, ranges, width_count, {});
  ASSERT_TRUE(difference.has_value()) << width_count << " widths";
  EXPECT_TRUE(ComputeHasText(*difference, "split across batches")) << *difference;
}

TEST(LabelJoinReference, ChainNeedingJoinsAtEachWidth_EachWidthChecksItsOwnJoins) {
  const auto fixture = BuildColumn();
  ASSERT_TRUE(fixture.has_value());
  // A chain over all 5 blocks, one block per range. At width 1 batch 4 loads blocks 3 and 4 and labels with the place
  // of height 12; at width 2 it loads blocks 2 to 4 and labels with the place of height 8. Neither sees the start.
  const LabelGraph graph = BuildColumnGraph(*fixture, BuildHeights(0, 19));
  const std::vector<grid::CellBlockRange> ranges = BuildColumnRanges(*fixture, 1);
  ASSERT_EQ(ranges.size(), 5U);
  std::vector<std::size_t> join_counts;
  for (const std::uint32_t width_count : {1U, 2U}) {
    const std::vector<BatchLabelJoin> joins =
        FindBatchJoins(graph, fixture->cut_grid, ranges, width_count, JoinSource::kBorderCells);
    join_counts.push_back(joins.size());
    // The joins of this width, against the batch labels of this width.
    CheckJoinsGiveTheChainEnd(*fixture, graph, ranges, width_count, joins);
    CheckNoJoinsSplitTheChain(*fixture, graph, ranges, width_count);
  }
  EXPECT_GT(join_counts[1], join_counts[0]);
}

// Which active cells of the grid of two size levels are members.
enum class MemberRule : std::uint8_t {
  kOutsideTheMiddleOfX,  // Cell centre x below 0.3 m or above 0.5 m: two sets, each of mixed size levels.
  kOutsideTheFirstBlock,  // Every cell outside cell block 0: one set, whose smallest place is in a small block.
};

// A grid of two size levels as a graph of its face pieces: the grid of BuildTwoLevelGrid with big cells of 0.1 m, 16 x
// 4 x 4 of them, the ones in [0.2, 0.6) x [0.1, 0.3) x [0.1, 0.3) m split into small cells of 0.05 m. Members are the
// active cells that `member_rule` picks. Edges are the face pieces of kind kBetweenCells whose two cells are both
// members, so a big cell has an edge to each of the small cells across its split side, found from the grid's face
// places, not from hand-given pairs.
struct TwoSizeLevelFixture {
  grid::TestGrid test_grid;
  BatchCutGrid cut_grid;
  LabelGraph graph;
};

std::expected<TwoSizeLevelFixture, grid::GridFailure> BuildTwoSizeLevelFixture(MemberRule member_rule) {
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
    if (member_rule == MemberRule::kOutsideTheFirstBlock) {
      graph.is_member[place] = place >= static_cast<std::uint32_t>(grid::kCellPlacesPerBlock) ? 1 : 0;
      continue;
    }
    const double cell_width = grid::ComputeCellWidth(tables.frame, grid::ToSizeLevel(cell));
    const double centre_x = tables.frame.origin.x + ((grid::ToCellCoord(cell).x + 0.5) * cell_width);
    graph.is_member[place] = (centre_x < 0.3 || centre_x > 0.5) ? 1 : 0;
  }
  const std::uint32_t face_place_count = tables.block_count * static_cast<std::uint32_t>(grid::kFacePlacesPerBlock);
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
  return TwoSizeLevelFixture{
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
std::optional<std::string> FindProblemAtCut(const TwoSizeLevelFixture& fixture, CutChoice choice) {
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

TEST(LabelJoinReference, TwoSizeLevelGridFromItsFacePieces_JoinsGiveTheWholeGridLabelsAtEveryCut) {
  const auto fixture = BuildTwoSizeLevelFixture(MemberRule::kOutsideTheMiddleOfX);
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

TEST(LabelJoinReference, TwoSizeLevelGridFromItsFacePieces_NoJoinsAreNamedWhenTheCutSplitsASet) {
  const auto fixture = BuildTwoSizeLevelFixture(MemberRule::kOutsideTheMiddleOfX);
  ASSERT_TRUE(fixture.has_value());
  const auto ranges = grid::BuildRanges(fixture->test_grid.grid, 1);
  ASSERT_TRUE(ranges.has_value());
  const auto difference = FindFirstLabelJoinDifference(fixture->graph, fixture->cut_grid, *ranges, 1, {});
  ASSERT_TRUE(difference.has_value());
  EXPECT_TRUE(ComputeHasText(*difference, "split across batches")) << *difference;
}

// Keeps the joins whose two labels lie in blocks of one size level: drops every join whose two labels lie in blocks of
// different size levels. It does not look at the size level of the border cell or of the batch's range.
std::vector<BatchLabelJoin>
FindJoinsBetweenLabelsOfOneSizeLevel(const TwoSizeLevelFixture& fixture, std::span<const BatchLabelJoin> joins) {
  const grid::GridTables tables = fixture.test_grid.grid.tables(RunOn::kCpu);
  const auto find_block_of_place = [](std::uint32_t place) {
    return grid::CellBlockIndex{place / static_cast<std::uint32_t>(grid::kCellPlacesPerBlock)};
  };
  std::vector<BatchLabelJoin> kept;
  for (const BatchLabelJoin& join : joins) {
    if (grid::ToSizeLevel(tables, find_block_of_place(join.first))
        == grid::ToSizeLevel(tables, find_block_of_place(join.second))) {
      kept.push_back(join);
    }
  }
  return kept;
}

// Expects the joins of the cut `choice` to give the whole-grid labels, and the joins that remain after dropping those
// whose two labels lie in blocks of different size levels not to.
void CheckCutNeedsJoinsBetweenLabelsOfDifferentSizeLevels(const TwoSizeLevelFixture& fixture, CutChoice choice) {
  const auto ranges = grid::BuildRanges(fixture.test_grid.grid, choice.blocks_per_range);
  ASSERT_TRUE(ranges.has_value());
  const std::vector<BatchLabelJoin> joins =
      FindBatchJoins(fixture.graph, fixture.cut_grid, *ranges, choice.width_count, JoinSource::kBorderCells);
  EXPECT_FALSE(
      FindFirstLabelJoinDifference(fixture.graph, fixture.cut_grid, *ranges, choice.width_count, joins).has_value()
  ) << choice.blocks_per_range
    << " blocks per range, " << choice.width_count << " widths";
  const std::vector<BatchLabelJoin> same_size_level_joins = FindJoinsBetweenLabelsOfOneSizeLevel(fixture, joins);
  EXPECT_LT(same_size_level_joins.size(), joins.size());
  const auto difference =
      FindFirstLabelJoinDifference(fixture.graph, fixture.cut_grid, *ranges, choice.width_count, same_size_level_joins);
  ASSERT_TRUE(difference.has_value()) << choice.blocks_per_range << " blocks per range, " << choice.width_count
                                      << " widths";
  EXPECT_TRUE(ComputeHasText(*difference, "split across batches")) << *difference;
}

TEST(LabelJoinReference, SetWithItsSmallestPlaceInASmallBlock_NeedsJoinsBetweenLabelsOfDifferentSizeLevels) {
  const auto fixture = BuildTwoSizeLevelFixture(MemberRule::kOutsideTheFirstBlock);
  ASSERT_TRUE(fixture.has_value());
  const grid::GridTables tables = fixture->test_grid.grid.tables(RunOn::kCpu);
  const std::vector<std::uint32_t> whole_labels = FindWholeGridLabels(fixture->graph);
  ASSERT_EQ(ComputeDistinctLabelCount(whole_labels), 1U);
  const std::uint32_t smallest_place = *std::ranges::min_element(whole_labels);
  const grid::CellBlockIndex smallest_block{smallest_place / static_cast<std::uint32_t>(grid::kCellPlacesPerBlock)};
  ASSERT_EQ(static_cast<int>(grid::ToSizeLevel(tables, smallest_block)), 1);
  // The batches of the big blocks 4 and 5 do not load the small blocks. At one block per range they join through
  // big-to-big joins with the batch of the big block around x 0.4-0.8 m, which loads both small blocks; those joins
  // pair labels of different size levels, and the helper drops them.
  CheckCutNeedsJoinsBetweenLabelsOfDifferentSizeLevels(*fixture, {.blocks_per_range = 1, .width_count = 1});
  CheckCutNeedsJoinsBetweenLabelsOfDifferentSizeLevels(*fixture, {.blocks_per_range = 1, .width_count = 2});
  CheckCutNeedsJoinsBetweenLabelsOfDifferentSizeLevels(*fixture, {.blocks_per_range = 2, .width_count = 1});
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
