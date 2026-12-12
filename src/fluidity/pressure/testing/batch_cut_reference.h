// Test-only: the reference for which blocks a solve batch loads, and the check of a cut of a grid against it.
//
// Purpose: state, from the boxes of the active cells and the tree of blocks, which blocks a range of cell blocks loads
//   with its stacked border, find the cut of a grid into ranges that follows from it, and find the first range where a
//   cut differs.
//
// Idea: a cell is a box in whole units. A range reads, from each cell of its blocks, every active cell whose closed
//   box shares a point with the cell's box (a side, an edge or a corner), whatever its size level. The blocks that hold
//   those cells are read, and so is every bigger block, up to size level 0, of each block of the range and of each
//   block read, because a lookup walks down through them. Those blocks outside the range are its border. A stacked
//   width applies the rule again: the border of the second stage is the border of the range plus the first border. A
//   batch loads the range, then its border, then the border around both. The cut takes the largest number n of blocks
//   per range such that every range of grid::BuildRanges(grid, n), with its stacked border, holds at most
//   max_loaded_blocks blocks. n is found by a linear scan from the whole grid down, not by bisection, so a loaded size
//   that does not grow with n is still caught. Two wrong rules are kept to name a mistake: kSameSizeLevelOnly reads
//   only the cells of a cell's own size level, and kOneLayerForTwoWidths applies the border once whatever the number of
//   widths. Example: a column of 3 blocks over each other, one width: the middle block loads 3 blocks, the end
//   blocks 2. With max_loaded_blocks 3 the cut is all in one range of 3 blocks, which loads 3.
//
// Words:
//   range          a run of consecutive cell blocks, in the fixed order, that a batch writes
//   border         the blocks outside a set that a batch of the set loads, for one width
//   stacked width  one more application of the border rule, around the range plus the border before
//   loaded blocks  the range plus its stacked border, in ascending block index
// Owns:    BatchBorderRule, BatchCutGrid, BuildBatchCutGrid, FindBatchBorder, FindLoadedBlocks,
//          FindLargestBlocksPerRange, FindBatchCut, FindFirstBatchCutDifference
// Uses:    CPU-only guard (base/cpu_only.h), GeometricGrid (grid/testing/grid_support.h), StaggeredGrid,
//          BuildRanges (grid/cell_block_range.h), CellBlockId, CellBlockIndex, CellBlockRange (grid/grid_ids.h)
// Used by: the functional test of the batch cut of the pressure module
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
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"

namespace fluidity::pressure {

// Which cells a range reads.
enum class BatchBorderRule : std::uint8_t {
  kTouchingBoxes,  // Every cell whose box shares a point with a cell of the range, and every bigger block.
  kSameSizeLevelOnly,  // Wrong: only the cells of the size level of the cell that reads.
  kOneLayerForTwoWidths,  // Wrong: as kTouchingBoxes, but a second width adds nothing.
};

// A grid as the cut reference sees it, found once from the geometry and the list of block ids.
struct BatchCutGrid {
  // [block]: ascending, the blocks that hold an active cell whose box shares a point with an active cell of the block.
  // The block itself is in it when one of its cells touches another cell of it.
  std::vector<std::vector<std::uint32_t>> touching_blocks;
  // [block]: the same, with only the cells of the size level of the cell that reads.
  std::vector<std::vector<std::uint32_t>> same_size_level_touching_blocks;
  // [block]: the block of size level one less holding its cells, found from the ids; grid::kNoIndex at size level 0.
  std::vector<std::uint32_t> bigger_block;
};

// Builds the tables of a grid from its geometry.
//
// Method: a block holds an active cell when its id is grid::ToCellBlockId of the cell; the touching cells of a cell
//   are GeometricGrid::TouchingCells. The bigger block of a block of size level l and block coordinate c has size level
//   l - 1 and block coordinate floor(c / 2). The tables hold no id of a grid's tables except the list of block ids,
//   which gives the fixed order.
// Requires: `geometry` is of the cells of the grid, `block_ids` are the grid's block ids in the fixed order.
BatchCutGrid BuildBatchCutGrid(const grid::GeometricGrid& geometry, std::span<const grid::CellBlockId> block_ids);

// Finds the border of `blocks` for one width: the blocks outside it that its cells read, with every bigger block of
// each block of `blocks` and of each block read, ascending, each once.
// Requires: `blocks` is ascending, each once, indexes of the grid. kOneLayerForTwoWidths acts as kTouchingBoxes.
std::vector<grid::CellBlockIndex>
FindBatchBorder(const BatchCutGrid& cut_grid, BatchBorderRule rule, std::span<const grid::CellBlockIndex> blocks);

// Finds the loaded blocks of `range`: the range and its stacked border of `width_count` widths, ascending. With
// kOneLayerForTwoWidths only one width is applied.
// Example: a column of 3 blocks, range {0, 1}: one width loads {0, 1}, two widths load {0, 1, 2}.
std::vector<grid::CellBlockIndex> FindLoadedBlocks(
    const BatchCutGrid& cut_grid,
    BatchBorderRule rule,
    grid::CellBlockRange range,
    std::uint32_t width_count
);

// Finds the largest n such that every range of grid::BuildRanges(grid, n) loads at most max_loaded_blocks blocks, by a
// linear scan from the grid's block count down to 1; none when not even n = 1 fits.
std::optional<std::uint32_t> FindLargestBlocksPerRange(
    const grid::StaggeredGrid& grid,
    const BatchCutGrid& cut_grid,
    BatchBorderRule rule,
    std::uint32_t max_loaded_blocks,
    std::uint32_t width_count
);

// Finds the cut of the grid: grid::BuildRanges at FindLargestBlocksPerRange; empty when there is none.
std::vector<grid::CellBlockRange> FindBatchCut(
    const grid::StaggeredGrid& grid,
    const BatchCutGrid& cut_grid,
    BatchBorderRule rule,
    std::uint32_t max_loaded_blocks,
    std::uint32_t width_count
);

// Finds the first range where `actual_ranges` differs from the reference cut of kTouchingBoxes; empty when equal.
//
// Message: gives the number of ranges of each, or the first range that differs with both its first block and its block
//   count. It ends with the name "same size level only" or "one layer for two widths" when `actual_ranges` equals the
//   cut of that wrong rule and not the reference's.
std::optional<std::string> FindFirstBatchCutDifference(
    const grid::StaggeredGrid& grid,
    const BatchCutGrid& cut_grid,
    std::uint32_t max_loaded_blocks,
    std::uint32_t width_count,
    std::span<const grid::CellBlockRange> actual_ranges
);

}  // namespace fluidity::pressure
