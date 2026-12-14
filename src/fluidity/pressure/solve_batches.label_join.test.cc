// Unit tests of the production label join: hand-made joins, then the joins of the reference (testing/
// label_join_reference.h) on its column and grid of two size levels. The reference part measured 35 ms in the debug
// build (30 ms for the grid of two size levels, 4 ms for the column), under the 50 ms of a unit test.

#include "fluidity/pressure/solve_batches.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <random>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/run_on.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/cell_block_range.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/find_cell_at_cases.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/testing/batch_cut_reference.h"
#include "fluidity/pressure/testing/label_join_reference.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

// A CPU buffer of `label_count` labels, each its own group.
Buffer<std::uint32_t> BuildFinalLabels(std::size_t label_count) {
  std::expected<Buffer<std::uint32_t>, BufferError> built = BuildBuffer<std::uint32_t>(RunOn::kCpu, label_count);
  EXPECT_TRUE(built.has_value());
  Buffer<std::uint32_t> final_label = std::move(*built);
  EXPECT_TRUE(ResetFinalLabels(final_label).has_value());
  return final_label;
}

std::vector<std::uint32_t> ReadFinalLabels(const Buffer<std::uint32_t>& final_label) {
  std::vector<std::uint32_t> labels(final_label.size());
  std::ranges::copy(std::span<const std::uint32_t>(final_label.data(), final_label.size()), labels.begin());
  return labels;
}

// Joins `joins` in one call on fresh labels and returns the final labels.
std::vector<std::uint32_t> ComputeJoinedInOneCall(std::size_t label_count, std::span<const LabelJoin> joins) {
  Buffer<std::uint32_t> final_label = BuildFinalLabels(label_count);
  EXPECT_TRUE(JoinLabelsAcrossBatches(joins, final_label).has_value());
  return ReadFinalLabels(final_label);
}

// The rule the production join must not follow: one pass over the joins in list order, each lowering both ends to the
// smaller current label. A label that an earlier join moved is not followed back by a later join.
std::vector<std::uint32_t> ComputeOnePassInListOrder(std::size_t label_count, std::span<const LabelJoin> joins) {
  std::vector<std::uint32_t> final_label(label_count);
  for (std::size_t label = 0; label < label_count; ++label) {
    final_label[label] = static_cast<std::uint32_t>(label);
  }
  for (const LabelJoin& join : joins) {
    const std::uint32_t smaller_label = std::min(final_label[join.first], final_label[join.second]);
    final_label[join.first] = smaller_label;
    final_label[join.second] = smaller_label;
  }
  return final_label;
}

// Labels of the five batches of a chain: batch k gave its cells labels 10 k and 10 k + 5; the labels of the batches
// meet at the borders, the lowest label of batch k joined with the highest of batch k - 1 and so on up the chain.
// In list order the joins start at the last batch, so the first join lowers 40 to 35; later joins lower 35 and
// below, and a single pass never goes back to 40.
std::vector<LabelJoin> BuildChainJoinsFromTheLastBatch() {
  return {
      {.first = 40, .second = 35},
      {.first = 35, .second = 30},
      {.first = 30, .second = 25},
      {.first = 25, .second = 20},
      {.first = 20, .second = 15},
      {.first = 15, .second = 10},
      {.first = 10, .second = 5},
      {.first = 5, .second = 0},
  };
}

TEST(JoinLabelsAcrossBatches, ChainThroughFiveBatches_SmallestLabelWins) {
  const std::vector<LabelJoin> joins = BuildChainJoinsFromTheLastBatch();
  const std::vector<std::uint32_t> final_label = ComputeJoinedInOneCall(41, joins);
  for (const std::uint32_t label : {0U, 5U, 10U, 15U, 20U, 25U, 30U, 35U, 40U}) {
    EXPECT_EQ(final_label[label], 0U) << "label " << label;
  }
  // The labels that no join names keep their own value.
  EXPECT_EQ(final_label[1], 1U);
  EXPECT_EQ(final_label[39], 39U);
  // One pass in list order stops at 35 for label 40, which is the case this list is built to show.
  const std::vector<std::uint32_t> one_pass = ComputeOnePassInListOrder(41, joins);
  EXPECT_NE(one_pass, final_label);
  EXPECT_EQ(one_pass[40], 35U);
}

TEST(JoinLabelsAcrossBatches, NoJoins_EveryLabelItsOwn) {
  const std::vector<std::uint32_t> final_label = ComputeJoinedInOneCall(6, {});
  EXPECT_EQ(final_label, (std::vector<std::uint32_t>{0, 1, 2, 3, 4, 5}));
}

TEST(JoinLabelsAcrossBatches, JoinOfALabelWithItself_ChangesNothing) {
  const std::vector<LabelJoin> joins = {{.first = 3, .second = 3}, {.first = 0, .second = 0}};
  EXPECT_EQ(ComputeJoinedInOneCall(5, joins), (std::vector<std::uint32_t>{0, 1, 2, 3, 4}));
}

TEST(JoinLabelsAcrossBatches, TwoSeparateGroups_EachTakesItsSmallestLabel) {
  const std::vector<LabelJoin> joins = {
      {.first = 7, .second = 4},
      {.first = 9, .second = 2},
      {.first = 4, .second = 6},
      {.first = 8, .second = 9},
  };
  EXPECT_EQ(ComputeJoinedInOneCall(10, joins), (std::vector<std::uint32_t>{0, 1, 2, 3, 4, 5, 4, 4, 2, 2}));
}

TEST(JoinLabelsAcrossBatches, EmptyLabels_AcceptsNoJoins) {
  Buffer<std::uint32_t> final_label = BuildFinalLabels(0);
  EXPECT_TRUE(JoinLabelsAcrossBatches({}, final_label).has_value());
}

TEST(JoinLabelsAcrossBatches, JoinsInAnyOrder_GiveTheSameResult) {
  // A chain, a star and a loop over 64 labels, then shuffled with several seeds.
  std::vector<LabelJoin> joins;
  for (std::uint32_t label = 1; label < 20; ++label) {
    joins.push_back({.first = label, .second = label - 1});
  }
  for (std::uint32_t label = 30; label < 40; ++label) {
    joins.push_back({.first = label, .second = 41});
  }
  joins.push_back({.first = 50, .second = 51});
  joins.push_back({.first = 51, .second = 52});
  joins.push_back({.first = 52, .second = 50});
  joins.push_back({.first = 41, .second = 25});
  const std::vector<std::uint32_t> expected = ComputeJoinedInOneCall(64, joins);
  EXPECT_EQ(expected[19], 0U);
  EXPECT_EQ(expected[39], 25U);
  EXPECT_EQ(expected[52], 50U);
  for (const std::uint32_t seed : {1U, 2U, 3U, 7U, 42U, 1234U}) {
    std::mt19937 random_engine(seed);
    std::vector<LabelJoin> shuffled = joins;
    std::ranges::shuffle(shuffled, random_engine);
    EXPECT_EQ(ComputeJoinedInOneCall(64, shuffled), expected) << "seed " << seed;
  }
  std::vector<LabelJoin> reversed = joins;
  std::ranges::reverse(reversed);
  EXPECT_EQ(ComputeJoinedInOneCall(64, reversed), expected);
}

TEST(JoinLabelsAcrossBatches, JoinsInTwoCalls_GiveTheResultOfOneCall) {
  const std::vector<LabelJoin> joins = BuildChainJoinsFromTheLastBatch();
  const std::vector<std::uint32_t> one_call = ComputeJoinedInOneCall(41, joins);
  for (std::size_t split = 0; split <= joins.size(); ++split) {
    Buffer<std::uint32_t> final_label = BuildFinalLabels(41);
    const std::span<const LabelJoin> all_joins(joins);
    ASSERT_TRUE(JoinLabelsAcrossBatches(all_joins.first(split), final_label).has_value());
    ASSERT_TRUE(JoinLabelsAcrossBatches(all_joins.subspan(split), final_label).has_value());
    EXPECT_EQ(ReadFinalLabels(final_label), one_call) << "split after " << split << " joins";
  }
}

TEST(JoinLabelsAcrossBatches, GroupsFromEarlierCalls_JoinThroughTheirSmallestLabel) {
  // Call 1 groups {5, 8} and {2, 9}. Call 2 joins 8 with 9: the groups merge and 2 wins.
  Buffer<std::uint32_t> final_label = BuildFinalLabels(10);
  const std::vector<LabelJoin> first_joins = {{.first = 8, .second = 5}, {.first = 9, .second = 2}};
  ASSERT_TRUE(JoinLabelsAcrossBatches(first_joins, final_label).has_value());
  EXPECT_EQ(final_label.data()[8], 5U);
  EXPECT_EQ(final_label.data()[9], 2U);
  const std::vector<LabelJoin> second_joins = {{.first = 8, .second = 9}};
  ASSERT_TRUE(JoinLabelsAcrossBatches(second_joins, final_label).has_value());
  EXPECT_EQ(ReadFinalLabels(final_label), (std::vector<std::uint32_t>{0, 1, 2, 3, 4, 2, 6, 7, 2, 2}));
}

TEST(JoinLabelsAcrossBatches, LabelsInBlocksOfDifferentSizeLevels_AreAllJoined) {
  // The function does not know places or size levels: every pair is joined. Labels in blocks 0, 3, 9 and 20, as a big
  // block, small blocks and a big block again would give them, are all in one group.
  constexpr auto kPlacesPerBlock = static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
  const std::uint32_t label_in_block_0 = 5;
  const std::uint32_t label_in_block_3 = (3 * kPlacesPerBlock) + 7;
  const std::uint32_t label_in_block_9 = (9 * kPlacesPerBlock) + 1;
  const std::uint32_t label_in_block_20 = (20 * kPlacesPerBlock) + 63;
  const std::vector<LabelJoin> joins = {
      {.first = label_in_block_20, .second = label_in_block_9},
      {.first = label_in_block_3, .second = label_in_block_0},
      {.first = label_in_block_9, .second = label_in_block_3},
  };
  const std::vector<std::uint32_t> final_label =
      ComputeJoinedInOneCall(static_cast<std::size_t>(kPlacesPerBlock) * 21, joins);
  EXPECT_EQ(final_label[label_in_block_20], label_in_block_0);
  EXPECT_EQ(final_label[label_in_block_9], label_in_block_0);
  EXPECT_EQ(final_label[label_in_block_3], label_in_block_0);
  EXPECT_EQ(final_label[label_in_block_0], label_in_block_0);
}

TEST(JoinLabelsAcrossBatches, FirstLabelPastTheSize_IsBadInput) {
  Buffer<std::uint32_t> final_label = BuildFinalLabels(10);
  const std::vector<LabelJoin> joins = {{.first = 10, .second = 3}};
  const std::expected<void, PressureFailure> joined = JoinLabelsAcrossBatches(joins, final_label);
  ASSERT_FALSE(joined.has_value());
  EXPECT_EQ(joined.error().error, PressureError::kBadInput);
  EXPECT_EQ(joined.error().magnitude, 10.0);
  EXPECT_EQ(joined.error().limit, 10.0);
}

TEST(JoinLabelsAcrossBatches, SecondLabelPastTheSize_IsBadInput) {
  Buffer<std::uint32_t> final_label = BuildFinalLabels(10);
  const std::vector<LabelJoin> joins = {{.first = 2, .second = 4000000000U}};
  const std::expected<void, PressureFailure> joined = JoinLabelsAcrossBatches(joins, final_label);
  ASSERT_FALSE(joined.has_value());
  EXPECT_EQ(joined.error().error, PressureError::kBadInput);
  EXPECT_EQ(joined.error().magnitude, 4000000000.0);
  EXPECT_EQ(joined.error().limit, 10.0);
}

TEST(JoinLabelsAcrossBatches, EntryAboveItsIndex_IsBadInput) {
  Buffer<std::uint32_t> final_label = BuildFinalLabels(6);
  final_label.data()[2] = 5;
  const std::vector<LabelJoin> joins = {{.first = 1, .second = 0}};
  const std::expected<void, PressureFailure> joined = JoinLabelsAcrossBatches(joins, final_label);
  ASSERT_FALSE(joined.has_value());
  EXPECT_EQ(joined.error().error, PressureError::kBadInput);
  EXPECT_EQ(joined.error().magnitude, 5.0);
  EXPECT_EQ(joined.error().limit, 2.0);
}

TEST(JoinLabelsAcrossBatches, FinalLabelsOnTheGpu_AreBadInput) {
  std::expected<Buffer<std::uint32_t>, BufferError> built = BuildBuffer<std::uint32_t>(RunOn::kGpu, 4);
  if (!built.has_value()) {
    GTEST_SKIP() << "no GPU buffer in this build";
  }
  Buffer<std::uint32_t> final_label = std::move(*built);
  const std::expected<void, PressureFailure> reset = ResetFinalLabels(final_label);
  ASSERT_FALSE(reset.has_value());
  EXPECT_EQ(reset.error().error, PressureError::kBadInput);
  const std::expected<void, PressureFailure> joined = JoinLabelsAcrossBatches({}, final_label);
  ASSERT_FALSE(joined.has_value());
  EXPECT_EQ(joined.error().error, PressureError::kBadInput);
  EXPECT_EQ(joined.error().magnitude, 0.0);
  EXPECT_EQ(joined.error().limit, 0.0);
}

TEST(ResetFinalLabels, AnyContent_BecomesTheIndices) {
  Buffer<std::uint32_t> final_label = BuildFinalLabels(5);
  final_label.data()[4] = 1;
  ASSERT_TRUE(ResetFinalLabels(final_label).has_value());
  EXPECT_EQ(ReadFinalLabels(final_label), (std::vector<std::uint32_t>{0, 1, 2, 3, 4}));
}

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

// Converts the reference's joins to the production type, same order.
std::vector<LabelJoin> ToLabelJoins(std::span<const BatchLabelJoin> joins) {
  std::vector<LabelJoin> label_joins;
  label_joins.reserve(joins.size());
  for (const BatchLabelJoin& join : joins) {
    label_joins.push_back({.first = join.first, .second = join.second});
  }
  return label_joins;
}

// Joins `joins` with the production code on fresh labels, `cell_place_count` of them.
std::vector<std::uint32_t>
ComputeProductionFinalLabels(std::uint32_t cell_place_count, std::span<const BatchLabelJoin> joins) {
  std::expected<Buffer<std::uint32_t>, BufferError> built = BuildBuffer<std::uint32_t>(RunOn::kCpu, cell_place_count);
  EXPECT_TRUE(built.has_value());
  Buffer<std::uint32_t> final_label = std::move(*built);
  EXPECT_TRUE(ResetFinalLabels(final_label).has_value());
  const std::vector<LabelJoin> label_joins = ToLabelJoins(joins);
  EXPECT_TRUE(JoinLabelsAcrossBatches(label_joins, final_label).has_value());
  return ReadFinalLabels(final_label);
}

// Checks that every member of the blocks of `range` has, once joined, its whole-grid label.
void CheckMembersOfRange(
    const LabelGraph& graph,
    const BatchLabels& batch_labels,
    grid::CellBlockRange range,
    std::span<const std::uint32_t> final_label,
    std::span<const std::uint32_t> whole_labels
) {
  const auto places_per_block = static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
  for (std::uint32_t place = range.first_block * places_per_block;
       place < (range.first_block + range.block_count) * places_per_block;
       ++place) {
    if (graph.is_member[place] == 0) {
      continue;
    }
    ASSERT_NE(batch_labels.label_of_place[place], kNoLabel);
    EXPECT_EQ(final_label[batch_labels.label_of_place[place]], whole_labels[place]) << "place " << place;
  }
}

// Checks one cut: production's final labels equal the reference's, and the label that the batch holding a member's
// block gave it, once joined, is the member's whole-grid label.
void CheckCut(
    const LabelGraph& graph,
    const BatchCutGrid& cut_grid,
    std::span<const grid::CellBlockRange> ranges,
    std::uint32_t width_count
) {
  const std::vector<BatchLabelJoin> joins =
      FindBatchJoins(graph, cut_grid, ranges, width_count, JoinSource::kBorderCells);
  const std::vector<std::uint32_t> final_label = ComputeProductionFinalLabels(graph.cell_place_count, joins);
  EXPECT_EQ(final_label, ComputeFinalLabels(joins, graph.cell_place_count)) << width_count << " widths";
  const std::vector<std::uint32_t> whole_labels = FindWholeGridLabels(graph);
  for (const grid::CellBlockRange& range : ranges) {
    const BatchLabels batch_labels = FindBatchLabels(graph, cut_grid, range, width_count);
    CheckMembersOfRange(graph, batch_labels, range, final_label, whole_labels);
  }
}

TEST(JoinLabelsAcrossBatchesOnTheReference, ChainThroughFiveBatches_GivesTheWholeGridLabelsAtEachWidth) {
  const auto fixture = BuildColumn();
  ASSERT_TRUE(fixture.has_value());
  const LabelGraph graph = BuildColumnGraph(*fixture, BuildHeights(0, 19));
  for (const std::uint32_t blocks_per_range : {1U, 2U}) {
    const std::vector<grid::CellBlockRange> ranges = BuildColumnRanges(*fixture, blocks_per_range);
    ASSERT_FALSE(ranges.empty());
    for (const std::uint32_t width_count : {1U, 2U}) {
      CheckCut(graph, fixture->cut_grid, ranges, width_count);
    }
  }
}

TEST(JoinLabelsAcrossBatchesOnTheReference, TwoSizeLevelGrid_GivesTheWholeGridLabelsAtEveryCut) {
  for (const MemberRule member_rule : {MemberRule::kOutsideTheMiddleOfX, MemberRule::kOutsideTheFirstBlock}) {
    const auto fixture = BuildTwoSizeLevelFixture(member_rule);
    ASSERT_TRUE(fixture.has_value());
    for (const std::uint32_t blocks_per_range : {1U, 2U, 3U}) {
      const auto ranges = grid::BuildRanges(fixture->test_grid.grid, blocks_per_range);
      ASSERT_TRUE(ranges.has_value());
      for (const std::uint32_t width_count : {1U, 2U}) {
        CheckCut(fixture->graph, fixture->cut_grid, *ranges, width_count);
      }
    }
  }
}

}  // namespace
}  // namespace fluidity::pressure
