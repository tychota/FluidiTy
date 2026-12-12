// The cut of one grid into solve batches, and the memory a solve in batches keeps for them.
//
// Purpose: let a solve whose working buffers do not fit on the processor work on the grid one batch at a time. This
//   file builds the one allocation that every batch uses and cuts a grid into batches, each a range of blocks with
//   the stacked border its stages read, that fit the loaded piece.
//
// Idea: a batch loads its range and the blocks its stages read around it, and writes only values kept in its range
//   (grid/cell_block_range.h). The loaded piece has room for max_loaded_blocks blocks, so the cut takes the largest
//   number n of blocks per range such that every range of grid::BuildRanges(grid, n), with its stacked border, holds
//   at most that many blocks. "n fits" does not grow monotonically, because the ranges of n start at multiples of n,
//   so n is found by a linear scan from the grid's block count down, never by bisection. A pass that runs several
//   stages on one load stacks borders: one call of the buffer form of grid::FindBorderBlocks for each width, from the
//   last stage to the first, each around the range plus the border before. The calls use the buffers that
//   BuildSolveBatches made once, so nothing allocates after it.
//   Example: a column of 64 blocks, 4 in each layer, a loaded piece of 16 blocks and the width kTouchingCells: a
//   range of 4 blocks is one layer and its border holds the blocks of the layer below and the layer above, so it
//   loads up to 12 blocks; a range of 8 blocks, two layers, loads up to 16. The cut takes the largest n such that no
//   range of n blocks loads more than 16.
//   One allocation, in this order (BuildSolveBatchesMemoryEstimate lists the same entries): the loaded grid buffers
//   with the grid builder buffers lent to them, the border search buffers, two border buffers and a copy of the piece
//   map (4 bytes per loaded block each), the ranges of the cut (8 bytes per block of the grid, in CPU memory), the
//   copy buffer (CPU memory), and the order buffers of the loaded piece's build.
//
// Words:
//   solve batch    a range of consecutive cell blocks with the blocks around it that its stages read, loaded for
//                  one share of one sweep of the solve (docs/glossary.md)
//   range          the blocks a batch writes
//   stacked width  one more application of the border rule, around the range plus the border before
//   loaded blocks  the range plus its stacked border: at most max_loaded_blocks
//   loaded piece   the grid buffers that hold the loaded blocks, built once for max_loaded_blocks
//   copy buffer    the CPU buffer that gathers one array's values of the loaded blocks before one copy to the
//                  processor
// Owns:    SolveBatches, BuildSolveBatches, BuildSolveBatchesMemoryEstimate, ApplySolveBatches, ApplyCutIntoRanges
// Uses:    CPU-only guard (base/cpu_only.h), MemoryEstimateEntry (base/memory_count.h), RunMemory
//          (base/run_memory.h), RunOn (base/run_on.h), BorderWidth (grid/border_block_steps.h), CellBlockRange,
//          GridVersion (grid/grid_ids.h), StaggeredGrid (grid/staggered_grid.h), PressureFailure
//          (pressure/pressure_error.h)
// Implementation uses: GridBuilderBuffers, GridBuffers, BuildGridMemoryEstimate, BuildBorderSearchMemoryEstimate,
//          BorderSearchBuffers, FindBorderBlocks (grid/), OrderBuffers (base/stable_order.h), ToPressureFailure
//          (pressure/failure_mapping.h)
// Used by: the buffers of the pressure, viscosity and gas solves built with max_loaded_blocks above 0, and the step
//          that reserves their memory
// Read:    docs/method-paper/fluidity-method.typ <sec-solve-in-batches>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <cstdint>
#include <expected>
#include <memory>
#include <span>
#include <vector>

#include "fluidity/base/memory_count.h"
#include "fluidity/base/run_memory.h"
#include "fluidity/base/run_on.h"
#include "fluidity/grid/border_block_steps.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/pressure/pressure_error.h"

namespace fluidity::pressure {

// The cut of one grid into batches for a solve whose working buffers are in CPU memory, with the one loaded piece and
// the buffers that find the cut and fill the piece. Move-only; moving it keeps every buffer where it is, so a
// moved-from object holds nothing: max_loaded_blocks() and batch_count() are 0 and run_on() is RunOn::kCpu. The buffers
// are pieces of the RunMemory objects BuildSolveBatches took them from, which must outlive it.
class SolveBatches {
 public:
  SolveBatches(const SolveBatches&) = delete;
  SolveBatches& operator=(const SolveBatches&) = delete;
  SolveBatches(SolveBatches&& other) noexcept;
  SolveBatches& operator=(SolveBatches&& other) noexcept;
  ~SolveBatches();

  // The processor of the loaded piece and of the border search: the buffers' run_on.
  [[nodiscard]] RunOn run_on() const;

  // Blocks. The room of the border search and of the ranges: the most blocks of a grid ApplySolveBatches takes.
  [[nodiscard]] std::uint32_t max_cell_blocks() const;

  // Blocks. The room of the loaded piece: the range plus the stacked border of one batch.
  [[nodiscard]] std::uint32_t max_loaded_blocks() const;

  // The batches of the bound grid; 0 before ApplySolveBatches succeeds, after a failure, and for a grid of no block.
  [[nodiscard]] std::uint32_t batch_count() const;

  // Blocks. The n of the last cut: every range but the last holds this many blocks. 0 when batch_count() is 0.
  [[nodiscard]] std::uint32_t blocks_per_range() const;

  // The version of the grid the last cut was made for; {0} when the batches are bound to none.
  [[nodiscard]] grid::GridVersion bound_grid_version() const;

  // The whole-grid blocks this batch writes: its range.
  // Requires: batch < batch_count() (debug assertion).
  [[nodiscard]] grid::CellBlockRange range(std::uint32_t batch) const;

 private:
  friend std::expected<SolveBatches, PressureFailure> BuildSolveBatches(
      RunOn run_on,
      std::uint32_t max_cell_blocks,
      std::uint32_t max_loaded_blocks,
      std::span<const grid::BorderWidth> stacked_widths,
      RunMemory& run_memory,
      RunMemory& cpu_run_memory
  );
  friend std::expected<void, PressureFailure> ApplySolveBatches(const grid::StaggeredGrid& grid, SolveBatches& batches);

  // The buffers and the cut; defined in solve_batches_cpu.cc. Null only in a moved-from object. On the heap so that
  // the grid builder buffers, which the loaded piece holds a loan of, never move.
  struct State;
  explicit SolveBatches(std::unique_ptr<State> state);

  std::unique_ptr<State> state_;
};

// Builds the estimate entries of the one allocation of BuildSolveBatches. Every entry is KeptFor::kWholeRun and
// counted as a kGivenCount entry of exact bytes, so the sum does not depend on the counts of the scene.
//
// Method: entries, grouped as follows (the sum does not depend on the order, and the builder takes its pieces in the
//   order of its own steps: the loaded grid's builder buffers, its tables, the border search, then 3 to 7):
//   1 "pressure: solve batches loaded grid": one entry for each entry of
//     grid::BuildGridMemoryEstimate(run_on, 1, max_loaded_blocks), with its kind of memory and its exact bytes (the
//     builder buffers lent to the loaded grid are among them). No entry starts with "grid:", so that none reads as
//     one of the whole grid's;
//   2 "pressure: solve batches border search": one entry for each entry of
//     grid::BuildBorderSearchMemoryEstimate(run_on, max_cell_blocks), as in 1;
//   3 "pressure: solve batches first border buffer" and "... second border buffer", MemoryWhere::kRunOn: one block
//     index (4 bytes) per loaded block each;
//   4 "pressure: solve batches piece map copy", MemoryWhere::kRunOn: one block index (4 bytes) per loaded block;
//   5 "pressure: solve batches ranges", MemoryWhere::kCpu: one range (8 bytes) per block of the grid;
//   6 "pressure: solve batches copy buffer", MemoryWhere::kCpu: max_loaded_blocks * 240 * 64 bytes, the 240 face
//     places of a block of the largest streamed array, each value at most 64 bytes;
//   7 "pressure: solve batches order buffers", MemoryWhere::kRunOn: the exact bytes of ComputeOrderBuffersSize(run_on)
//     at max_loaded_blocks.
// Border lists: no list of a batch's border is stored. A batch's stacked border is found again at its load with the
//   two border buffers (3), because the search is deterministic and gives the set the cut used. The 8 bytes per block
//   of entry 5 hold the ranges only; they cannot bound the border entries in general (a column of one-block layers cut
//   at n = 1 with two widths has 4 border blocks per batch, 16 bytes per block, and a thick 3D grid up to 26 per
//   batch at one width), so the memory does not grow with the cut.
// Units: bytes, through ComputeRunMemoryBytes.
// Example: a CPU run of 64 blocks and a loaded piece of 16: the entries kept in CPU memory are the ranges (512 bytes
//   in a piece of 512), the copy buffer (245,760 bytes) and the loaded grid's own CPU entries (the builder cell ids,
//   8,192 bytes, and the piece map, 64 bytes), and a CPU run reserves the sum of both kinds.
// Not listed: the driver's stack of the GPU border search (grid::BuildBorderSearchStackEstimate), which the step adds.
// Requires: max_cell_blocks and max_loaded_blocks as BuildSolveBatches states them; otherwise the list is the one for
//   those numbers and the builder fails with kBadInput.
// Fails: never.
// Read: docs/method-paper/fluidity-method.typ <sec-solve-in-batches>, <sec-memory-estimate>
std::vector<MemoryEstimateEntry>
BuildSolveBatchesMemoryEstimate(RunOn run_on, std::uint32_t max_cell_blocks, std::uint32_t max_loaded_blocks);

// Builds the batches' one allocation on `run_on` as pieces of the two run memories, bound to no grid. Every kRunOn
// entry of BuildSolveBatchesMemoryEstimate is a piece of `run_memory` (the grid, border search and order buffers by
// their RunMemory forms) and every kCpu entry a piece of `cpu_run_memory`, which the step builds locked for copies in
// a batched GPU run. A RunMemory of ComputeRunMemoryBytes of the estimate on each processor holds them to the byte.
//
// Method: the checks below, then BuildGridBuilderBuffers and BuildGridBuffers at max_loaded_blocks, the border search
//   buffers at max_cell_blocks, the two border buffers, the piece map copy, the ranges, the copy buffer and the
//   order buffers, in the order of the estimate.
// Stacked widths: a width for each stage that a pass runs on one load, in the order of the stages, first stage first
//   (pressure and gas {kTouchingCells}, viscosity {kTouchingCells, kTouchingCells}); ApplySolveBatches finds the
//   border of the last stage first.
// Requires: run_on == run_memory.run_on() and cpu_run_memory.run_on() == RunOn::kCpu (debug assertions). In a CPU run
//   `run_memory` and `cpu_run_memory` are the same object, passed twice. The memories outlive the result.
// Fails: kBadInput          max_loaded_blocks is 0 or above max_cell_blocks, max_cell_blocks is above
//                           grid::kMaxCellBlocksLimit, or stacked_widths is empty; nothing is taken
//        kRunOnCallFailed   CheckCanRunOn(run_on) failed; nothing is taken
//        kOutOfMemory       a piece does not fit in its run memory; magnitude is the bytes of the array that did not
//                           fit. The pieces taken before stay in their blocks
//        kInternalFault     the grid's estimate and builders disagree: no input causes it
//        On failure no batches are returned.
// Read: docs/method-paper/fluidity-method.typ <sec-solve-in-batches>, <sec-run-memory>
std::expected<SolveBatches, PressureFailure> BuildSolveBatches(
    RunOn run_on,
    std::uint32_t max_cell_blocks,
    std::uint32_t max_loaded_blocks,
    std::span<const grid::BorderWidth> stacked_widths,
    RunMemory& run_memory,
    RunMemory& cpu_run_memory
);

// Cuts `grid` into batches: the ranges of grid::BuildRanges(grid, n) at the largest n such that every range plus its
// stacked border holds at most max_loaded_blocks blocks. Binds the batches to the grid's version.
//
// Method: a linear scan of n from the smaller of the grid's block count and max_loaded_blocks() (a range of n blocks
//   loads at least n) down to 1, since "n fits" is not monotone (ranges are aligned
//   at multiples of n). For each range of a candidate n, one call of the buffer form of grid::FindBorderBlocks for each
//   stacked width, the last stage's first, around the range plus the border found before, in the two border buffers
//   used in turn; the blocks needed are the range's blocks plus the last border's count. A candidate is dropped at the
//   first range over the limit. The ranges of the chosen n are written to the batches' ranges. Allocates nothing.
// Work: for each candidate range, the work of one border search for each width.
// Example: 10 blocks, no border and a loaded piece of 4: n is 4 and the ranges are {0, 4}, {4, 4} and {8, 2}.
// Requires: grid.run_on() == batches.run_on() (debug assertion); `batches` is not moved-from.
// Fails: kBadInput        the grid has more blocks than max_cell_blocks()
//        kRunOnCallFailed no n fits, so not even the smallest range does: magnitude is the blocks needed by the
//                        range of one block that needs the most, limit is max_loaded_blocks(). With several widths the
//                        magnitude is exact only while a border does not outgrow the two border buffers: a border
//                        beyond max_loaded_blocks() stops that range's count, so then the magnitude is a lower bound,
//                        still above the limit
//        kWrongGridVersion, kInternalFault, kOutOfMemory  as ToPressureFailure maps a failure of the border search
//        On failure the batches are bound to none: batch_count() is 0 and bound_grid_version() is {0}.
// Read: docs/method-paper/fluidity-method.typ <sec-solve-in-batches>
std::expected<void, PressureFailure> ApplySolveBatches(const grid::StaggeredGrid& grid, SolveBatches& batches);

// Cuts block_count blocks into consecutive ranges of at most max_blocks_per_range blocks, in the arrays of a caller
// that allocates nothing: the ranges of grid::BuildRanges for a grid of block_count blocks.
//
// Method: range k starts at k * max_blocks_per_range and holds max_blocks_per_range blocks, the last the rest.
// Example: 10 blocks and 4 per range give {0, 4}, {4, 4} and {8, 2} and the count 3.
// Returns: the number of ranges, ceil(block_count / max_blocks_per_range): 0 for no block, and 0 when
//   max_blocks_per_range is 0 (no range can hold a block). Writes the first min(ranges.size(), that count) ranges.
std::uint32_t ApplyCutIntoRanges(
    std::uint32_t block_count,
    std::uint32_t max_blocks_per_range,
    std::span<grid::CellBlockRange> ranges
);

}  // namespace fluidity::pressure
