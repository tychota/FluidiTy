// Test-only: the reference for which blocks a solve batch loads, and the check of a cut of a grid against it.
//
// Purpose: state, from the boxes of the active cells and the tree of blocks, which blocks a range of cell blocks loads
//   with its stacked border, find the cut of a grid into ranges that follows from it, and find the first range where a
//   cut differs.
//
// Idea: a batch writes values kept in its range (cell places, face pieces, corner places) and its stages read across
//   the range: each range cell's touching cells, its face pieces and its corners, and, for a face piece kept in the
//   range, the two cells of the face piece. The grid keeps a face piece or a corner where no touching cell needs to
//   be, so the blocks read are those of grid::BuildGeometricReadBlocks at kTouchingCells (grid/testing/grid_support.h),
//   found from the geometry alone and independent of grid::FindBorderBlocks. kTouchingCells also holds transfer's
//   reader (the cells touching a face piece's cells), which pressure does not call, so the reference, like
//   production, loads slightly more than pressure needs; do not narrow it to what pressure reads. The blocks outside
//   the range that it reads, with every bigger block, up to size level 0, of each block of the range and of each block
//   read, are the border (grid::FindBorderGeometrically). A stacked width applies the rule again: the border of the
//   second stage is the border of the range plus the first border. A batch loads the range, then its border, then the
//   border around both. The cut takes the largest number n of blocks per range such that every range of
//   grid::BuildRanges(grid, n), with its stacked border, holds at most max_loaded_blocks blocks. n is found by a linear
//   scan from the whole grid down; FindLargestBlocksPerRangeByBisection finds it by bisection, which agrees only when
//   "the cut of n fits" does not change back from false to true as n grows. Three wrong rules are kept to name a
//   mistake: kTouchingCellsOnly reads only the blocks of the cells whose box shares a point with a range cell (the
//   grid's touching cells, no face piece or corner kept elsewhere), kSameSizeLevelOnly reads only the cells of a cell's
//   own size level, and kOneLayerForTwoWidths applies the border once whatever the number of widths. Example: one size
//   level, 1 m cells, active cells {3,3,0}, {4,3,0}, {6,6,0} in blocks 0, 1, 2: the range {1, 1} loads {0, 1, 2} at one
//   width (the +Y face piece of {4,3,0} is kept in block 2), and so does the range {2, 1} (the face piece kept in block
//   2 reads cell {4,3,0} of block 1, and transfer's reader adds block 0); kTouchingCellsOnly loads {0, 1} and {2}.
//
// Words:
//   range          a run of consecutive cell blocks, in the fixed order, that a batch writes
//   border         the blocks outside a set that a batch of the set loads, for one width: the union of the blocks
//                  each block of the set reads, less the set (grid/cell_block_range.h, FindBorderBlocks)
//   stacked width  one more application of the border rule, around the range plus the border before
//   loaded blocks  the range plus its stacked border, in ascending block index
// Owns:    BatchBorderRule, CutLimits, BatchCutGrid, BuildBatchCutGrid, FindBatchBorder, FindLoadedBlocks,
//          FindLargestBlocksPerRange, FindLargestBlocksPerRangeByBisection, FindBatchCut, ComputeIsSameCut,
//          FindFirstBatchCutDifference
// Uses:    CPU-only guard (base/cpu_only.h), GeometricGrid, GeometricReadBlocks, BuildGeometricReadBlocks,
//          FindBorderGeometrically (grid/testing/grid_support.h), GridTables, StaggeredGrid,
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
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"

namespace fluidity::pressure {

// Which places a range reads.
enum class BatchBorderRule : std::uint8_t {
  kReadBlocks,  // The blocks of grid::BuildGeometricReadBlocks at kTouchingCells, and every bigger block.
  kTouchingCellsOnly,  // Wrong: only the blocks of the cells whose box shares a point with a cell of the range.
  kSameSizeLevelOnly,  // Wrong: only the cells of the size level of the cell that reads.
  kOneLayerForTwoWidths,  // Wrong: as kReadBlocks, but a second width adds nothing.
};

// The limit of a cut: what a batch may load and how many widths its border stacks.
struct CutLimits {
  std::uint32_t max_loaded_blocks = 0;  // Blocks of the range plus its stacked border.
  std::uint32_t width_count = 0;  // Applications of the border rule, 1 or more.
};

// A grid as the cut reference sees it, found once from the geometry and the tables.
struct BatchCutGrid {
  // The blocks each block's places are read through, found from the geometry (kReadBlocks).
  grid::GeometricReadBlocks read_blocks;
  // [block]: ascending, the blocks that hold an active cell whose box shares a point with an active cell of the block.
  // The block itself is in it when one of its cells touches another cell of it (kTouchingCellsOnly).
  std::vector<std::vector<std::uint32_t>> touching_blocks;
  // [block]: the same, with only the cells of the size level of the cell that reads (kSameSizeLevelOnly).
  std::vector<std::vector<std::uint32_t>> same_size_level_touching_blocks;
};

// Builds the tables of a grid from its geometry.
//
// Method: grid::BuildGeometricReadBlocks gives the blocks read for the right rule. A block holds an active cell when
//   its id is grid::ToCellBlockId of the cell; the touching cells of a cell are GeometricGrid::TouchingCells, for the
//   wrong rules. The tables are asked for the list of block ids and, inside BuildGeometricReadBlocks, where a place is
//   kept.
// Requires: `geometry` is of the cells of the grid and `tables` are those of its CPU grid; otherwise the calling test
//   fails.
BatchCutGrid BuildBatchCutGrid(const grid::GeometricGrid& geometry, const grid::GridTables& tables);

// Finds the border of `blocks` for one width: the blocks outside it that its places read, with every bigger block of
// each block of `blocks` and of each block read, ascending, each once.
// Requires: `blocks` is ascending, each once, indexes of the grid. kOneLayerForTwoWidths acts as kReadBlocks.
std::vector<grid::CellBlockIndex>
FindBatchBorder(const BatchCutGrid& cut_grid, BatchBorderRule rule, std::span<const grid::CellBlockIndex> blocks);

// Finds the loaded blocks of `range`: the range and its stacked border of `width_count` widths, ascending. With
// kOneLayerForTwoWidths only one width is applied.
// Example: a column of 3 blocks, range {0, 1}: one width loads {0, 1}, two widths load {0, 1, 2}. In the grid of the
//   header example, range {1, 1} at one width loads {0, 1, 2} with kReadBlocks and {0, 1} with kTouchingCellsOnly.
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

// Finds the largest n as FindLargestBlocksPerRange does, by bisection over n from 1 to the grid's block count: it
// assumes that "every range of n blocks per range fits" holds for n up to a limit and fails above it. Equal to the
// linear scan when that holds; none when not even n = 1 fits.
std::optional<std::uint32_t> FindLargestBlocksPerRangeByBisection(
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

// Says whether two cuts have the same ranges, each with its first block and block count.
bool ComputeIsSameCut(std::span<const grid::CellBlockRange> first, std::span<const grid::CellBlockRange> second);

// Finds the first range where `actual_ranges` differs from the reference cut of kReadBlocks; empty when equal.
//
// Message: gives the number of ranges of each, or the first range that differs with both its first block and its block
//   count. It ends with the name "touching cells only", "same size level only" or "one layer for two widths" when
//   `actual_ranges` equals the cut of that wrong rule and not the reference's.
std::optional<std::string> FindFirstBatchCutDifference(
    const grid::StaggeredGrid& grid,
    const BatchCutGrid& cut_grid,
    std::uint32_t max_loaded_blocks,
    std::uint32_t width_count,
    std::span<const grid::CellBlockRange> actual_ranges
);

}  // namespace fluidity::pressure
