// Test-only: the reference for how labels join across solve batches, and the check of a list of joins against it.
//
// Purpose: state what the labels of connected cells are over the whole grid, what each solve batch labels inside the
//   piece it loads, which joins the border cells of every batch give, and find the first cell whose joined label is not
//   the whole-grid label.
//
// Idea: the cells that take part (the members) are joined by edges between cell places. The whole-grid labels come
//   from one union-find over all places: the label of a member is the smallest cell place of its set. A batch loads its
//   range of cell blocks with its stacked border (FindLoadedBlocks of testing/batch_cut_reference.h, rule
//   kReadBlocks) and sees only the edges whose two cells lie in loaded blocks. It gives each member of the loaded
//   piece the smallest cell place reachable by those edges. A cell of the piece outside the range is a border cell:
//   its own batch, the one whose range holds its block, gave it a label too, and the pair (label of this batch, label
//   of its own batch) is one join. Every border cell of every batch gives one. Joined, a label takes the smallest label
//   of its group of joins, and the joined label of a cell, from its own batch, must be the whole-grid label.
//   kRangeCellsOnly is the wrong source kept to name a mistake: it takes the joins from the cells of the range, where
//   the batch and the owner are the same batch and every pair is a label with itself, so no group forms.
//   The joins of a width are checked against the batch labels of that width. A batch whose range holds one block of an
//   edge between two ranges loads the other block, so the join of that border cell links the labels of both ends; the
//   rule needs every such edge to be seen by the batch of at least one end. FindFirstLabelJoinDifference checks that
//   every edge between members in two ranges is seen by the batch of at least one end, which is what the rule needs,
//   and names an edge that is not as a bad input. The reference lists every border cell of the width it is given.
//   What a drop of joins by size level shows: on the grid of two size levels of the tests, no set splits when the joins
//   are dropped by the size level of the border cell against the size level of the batch's range, because a big batch
//   beside the small blocks always loads the other big block. In the tests so far only a drop by the size levels of the
//   blocks of the two labels splits a set. So the join of the production code needs its own test that checks its join
//   list directly. Example: a chain of 3 members over 3 blocks, one block per range, one width: batch 0 labels its
//   block's member and the middle member with place 0, batch 1 labels the three with place 0, batch 2 labels its two
//   last with the place of the middle member; the border cell of batch 2 in block 1 joins (middle place, 0), so the
//   last member ends with label 0.
//
// Words:
//   member         a cell place that takes part in the labelling
//   label          the place of a member: the smallest place reachable from it, over the piece it is found in
//   whole-grid label  the label found over the whole grid
//   join           a pair of labels of one border cell, from this batch and from its own batch
//   border cell    a member in a loaded block outside the range of the batch
// Owns:    kNoLabel, LabelEdge, LabelGraph, BatchLabelJoin, JoinSource, BatchLabels, FindWholeGridLabels,
//          FindBatchLabels, FindBatchJoins, ComputeFinalLabels, FindFirstLabelJoinDifference
// Uses:    CPU-only guard (base/cpu_only.h), BatchCutGrid, FindLoadedBlocks (testing/batch_cut_reference.h),
//          CellBlockIndex, CellBlockRange, kNoIndex, kCellPlacesPerBlock (grid/grid_ids.h)
// Used by: the functional test of the batched pressure labels
// Read:    docs/method-paper/fluidity-method.typ <sec-cell-blocks>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "fluidity/grid/grid_ids.h"
#include "fluidity/pressure/testing/batch_cut_reference.h"

namespace fluidity::pressure {

// The label of a place that is not a member, or that a batch does not load.
inline constexpr std::uint32_t kNoLabel = grid::kNoIndex;

// An edge between two cell places: both are members that are joined.
struct LabelEdge {
  std::uint32_t place = 0;  // [cell place]
  std::uint32_t neighbour_place = 0;  // [cell place]
};

// The cells to label over the whole grid.
struct LabelGraph {
  std::uint32_t cell_place_count = 0;  // The places of the grid, whole blocks of grid::kCellPlacesPerBlock.
  std::vector<std::uint8_t> is_member;  // [place]: 1 when the cell place takes part; cell_place_count entries.
  // The edges between members that touch by a side. Two such cells are in one block or in blocks that touch, so a batch
  // whose range holds one block of an edge loads the other block.
  std::vector<LabelEdge> edges;
};

// One join of a border cell: the labels it got from two batches. The same names as the pair of the production join.
struct BatchLabelJoin {
  std::uint32_t first = 0;  // [label] given by the batch that loaded the cell as a border cell.
  std::uint32_t second = 0;  // [label] given by the batch whose range holds the cell.
};

// Which cells give the joins of a batch.
enum class JoinSource : std::uint8_t {
  kBorderCells,  // Every border cell of the batch: a member of a loaded block outside its range.
  kRangeCellsOnly,  // Wrong: the cells of the range, where the pair is a label with itself.
};

// What one batch labels.
struct BatchLabels {
  grid::CellBlockRange range = {};  // The blocks it writes.
  std::vector<grid::CellBlockIndex> loaded_blocks;  // Ascending: the range and its stacked border.
  // [place]: for a member in a loaded block, the smallest place reachable by the edges inside the loaded blocks;
  // kNoLabel for any other place. cell_place_count entries.
  std::vector<std::uint32_t> label_of_place;
};

// Finds the label of every place over the whole grid by one union-find over all edges: the smallest place of the set of
// each member, kNoLabel for a place that is not a member.
// Requires: `graph.is_member` has cell_place_count entries and every edge place is below cell_place_count. A place out
//   of range is skipped.
std::vector<std::uint32_t> FindWholeGridLabels(const LabelGraph& graph);

// Labels the members of the piece a range loads: the range and its stacked border of `width_count` widths (rule
// kReadBlocks), joined by the edges whose two places are in loaded blocks.
// Method: every member starts with its own place; each pass lowers the label of both ends of an edge to the smaller of
//   the two, until a pass changes nothing.
// Requires: `graph.cell_place_count` equals `cut_grid.read_blocks.bigger_block.size()` times
//   grid::kCellPlacesPerBlock, and `range` and the blocks it loads are blocks of the grid; otherwise the run stops.
//   FindFirstLabelJoinDifference checks the count.
BatchLabels FindBatchLabels(
    const LabelGraph& graph,
    const BatchCutGrid& cut_grid,
    grid::CellBlockRange range,
    std::uint32_t width_count
);

// Finds the joins of every batch of `ranges`, in batch order then place order: for each member of a loaded block that
// is not in the batch's range, the pair (label from this batch, label from the batch whose range holds the block). With
// kRangeCellsOnly, for each member of the range, the pair (its label, its label).
// Requires: `ranges` cover every block of the grid once.
std::vector<BatchLabelJoin> FindBatchJoins(
    const LabelGraph& graph,
    const BatchCutGrid& cut_grid,
    std::span<const grid::CellBlockRange> ranges,
    std::uint32_t width_count,
    JoinSource source
);

// Joins labels: final_label[l] is the smallest label of the group of l, the groups being those the joins connect.
// Method: starts from final_label[l] = l, then each pass lowers both ends of a join to the smaller final label, until a
//   pass changes nothing. A label with no join keeps its own value.
// Requires: every label of a join is below label_count; a join with a label past it is skipped.
std::vector<std::uint32_t> ComputeFinalLabels(std::span<const BatchLabelJoin> joins, std::uint32_t label_count);

// Finds the first member, in place order, whose joined label is not its whole-grid label; empty when every one is.
//
// Method: the joined label of a member is final_label[label its own batch gave it], final_label from ComputeFinalLabels
//   of `actual_joins`. The inputs are checked first, in this order, and the first bad one is returned.
// Message: a bad input starts with "bad input to the reference" and names the cause: the place count of the graph, the
//   size of its member list, an edge with a place past the cell places, or an edge (a, b) between members that no batch
//   sees (the batch of neither end loads the block of the other end, and the two are not one block). Then a label of a
//   join past the cell places. Otherwise a difference gives the place, the whole-grid label W and the joined label,
//   then the effect: "set W split across batches" with the label and batch of the set's smallest place and the label
//   and batch of the place, two labels of one whole-grid set that no join connects; or "sets merged" when the joined
//   label is below W. It then gives the number of joins of each list, and ends with "joins from range cells only" when
//   every join of `actual_joins` pairs a label with itself, as no list, or the list of kRangeCellsOnly, does.
// Requires: `ranges` cover every block of the grid once.
std::optional<std::string> FindFirstLabelJoinDifference(
    const LabelGraph& graph,
    const BatchCutGrid& cut_grid,
    std::span<const grid::CellBlockRange> ranges,
    std::uint32_t width_count,
    std::span<const BatchLabelJoin> actual_joins
);

}  // namespace fluidity::pressure
