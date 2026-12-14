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
// Owns:    SolveBatches, BuildSolveBatches, BuildSolveBatchesMemoryEstimate, ApplySolveBatches, ApplyCutIntoRanges,
//          LoadSolveBatch, WriteBatchValues, ReadBatchValues, WriteBatchGroups, ReadBatchGroups, SolveCopyReport,
//          ReadSolveCopyReport, ResetSolveCopyReport, LabelJoin, ResetFinalLabels, JoinLabelsAcrossBatches
// Test seam: ApplyOnBatchLoad (pressure/solve_batches_internal.h)
// Uses:    CPU-only guard (base/cpu_only.h), Buffer (base/buffer.h), MemoryEstimateEntry (base/memory_count.h),
//          RunMemory (base/run_memory.h), RunOn (base/run_on.h), BorderWidth (grid/border_block_steps.h),
//          CellBlockRange, GridVersion (grid/grid_ids.h), GridPiece (grid/grid_piece.h), StaggeredGrid
//          (grid/staggered_grid.h), PressureFailure (pressure/pressure_error.h)
// Implementation uses: GridBuilderBuffers, GridBuffers, BuildGridMemoryEstimate, BuildBorderSearchMemoryEstimate,
//          BorderSearchBuffers, FindBorderBlocks, BuildGridPiece (grid/), OrderBuffers (base/stable_order.h),
//          ToPressureFailure (pressure/failure_mapping.h), the gather loops of pressure/solve_batches_steps.h, the GPU
//          gather of pressure/solve_batches_gpu.h under FLUIDITY_HAS_GPU
// Used by: the buffers of the pressure, viscosity and gas solves built with max_loaded_blocks above 0, and the step
//          that reserves their memory
// Read:    docs/method-paper/fluidity-method.typ <sec-solve-in-batches>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <atomic>
#include <cstdint>
#include <expected>
#include <memory>
#include <span>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/memory_count.h"
#include "fluidity/base/run_memory.h"
#include "fluidity/base/run_on.h"
#include "fluidity/grid/border_block_steps.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_piece.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/pressure/pressure_error.h"

namespace fluidity::pressure {

// Copies counted for a solve in batches: what moved between the processors, by direction, since the last
// ResetSolveCopyReport. Bytes are bytes of values (and of begin offsets and border lists), not of padding.
struct SolveCopyReport {
  std::uint32_t batch_loads = 0;  // Successful LoadSolveBatch calls.
  std::uint32_t sweep_count = 0;  // One sweep = every batch loaded once, in order: it grows when batch 0 is loaded.
  std::uint64_t bytes_to_processor = 0;  // Bytes. Written to the loaded arrays (WriteBatch*), staged in CPU memory.
  // Bytes. Read back: the range's values, each load's border list in a GPU run, and what a pass reads back by a copy of
  // its own (ApplyBytesFromProcessor: the crossed piece entries of a batch in a GPU run).
  std::uint64_t bytes_from_processor = 0;
  // Bytes. Gathered on the processor itself: GPU runs only (the GPU form of the copies).
  std::uint64_t bytes_within_processor = 0;
  double copy_elapsed_seconds = 0;  // Seconds, std::chrono::steady_clock, around the copies only.
};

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

  // The buffers, the cut and the loaded piece; opaque here, defined in solve_batches_cpu.cc, named by that file only.
  // Null only in a moved-from object. On the heap so that the grid builder buffers, which the loaded piece holds a loan
  // of, never move.
  struct State;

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

  // The batch that LoadSolveBatch loaded last and that no later call has dropped; grid::kNoIndex when none is loaded:
  // before the first load, after a failed load, after ApplySolveBatches, and for a moved-from object.
  [[nodiscard]] std::uint32_t loaded_batch() const;

  // The loaded piece: the range and its stacked border as a grid of its own, with the piece map. It lives until the
  // next LoadSolveBatch or ApplySolveBatches, so a reference to it must not be kept across either.
  // Requires: loaded_batch() != grid::kNoIndex (debug assertion).
  [[nodiscard]] const grid::GridPiece& loaded_piece() const;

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
  friend std::expected<void, PressureFailure>
  LoadSolveBatch(const std::atomic<bool>* cancel_requested, std::uint32_t batch, SolveBatches& batches);
  friend const SolveCopyReport& ReadSolveCopyReport(const SolveBatches& batches);
  friend void ResetSolveCopyReport(SolveBatches& batches);
  friend struct SolveBatchesAccess;  // The copy templates below reach the state through it; defined in the .cc.

  explicit SolveBatches(std::unique_ptr<State> state);

  std::unique_ptr<State> state_;
};

// Builds the estimate entries of the one allocation of BuildSolveBatches. Every entry is KeptFor::kWholeRun and
// counted as a kGivenCount entry of exact bytes, so the sum does not depend on the counts of the scene.
//
// Method: entries, grouped as follows (the sum does not depend on the order, and the builder takes its pieces in the
//   order of its own steps: the loaded grid's builder buffers, its tables, the border search, then 3 to 8):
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
//   6 "pressure: solve batches copy buffer", MemoryWhere::kCpu: max_loaded_blocks * 240 * 80 bytes (19,200 bytes for
//     each loaded block), the 240 face places of a block of the largest streamed array, each value at most 80 bytes,
//     the 80 bytes of a CellConnection (the copy buffer is sized for the largest streamed struct, and
//     the connections stream whole, as a group of items for each block, through WriteBatchGroups and ReadBatchGroups);
//   7 "pressure: solve batches order buffers", MemoryWhere::kRunOn: the exact bytes of ComputeOrderBuffersSize(run_on)
//     at max_loaded_blocks;
//   8 only when run_on is RunOn::kGpu (a CPU run does not use them), MemoryWhere::kCpu, pieces of the CPU run memory
//     that the copies of a GPU run read and write: "pressure: solve batches CPU border list" and "... CPU piece map",
//     one block index (4 bytes) per loaded block each, and "... CPU begin offsets", max_loaded_blocks + 1 entries of
//     4 bytes.
// Border lists: no list of a batch's border is stored. A batch's stacked border is found again at its load with the
//   two border buffers (3), because the search is deterministic and gives the set the cut used. The 8 bytes per block
//   of entry 5 hold the ranges only; they cannot bound the border entries in general (a column of one-block layers cut
//   at n = 1 with two widths has 4 border blocks per batch, 16 bytes per block, and a thick 3D grid up to 26 per
//   batch at one width), so the memory does not grow with the cut.
// Units: bytes, through ComputeRunMemoryBytes.
// Example: a CPU run of 64 blocks and a loaded piece of 16: the entries kept in CPU memory are the ranges (512 bytes
//   in a piece of 512), the copy buffer (307,200 bytes) and the loaded grid's own CPU entries (the builder cell ids,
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
//   order buffers, in the order of the estimate. A GPU run also builds three arrays in CPU memory, of 4 bytes for each
//   loaded block (the border list read back at a load, the piece map and the loaded begin offsets of the group
//   copies, one more entry), as pieces of cpu_run_memory.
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
// Requires: grid.run_on() == batches.run_on() (debug assertion); `batches` is not moved-from. The grid outlives the
//   batches' use of it and is not changed: LoadSolveBatch and the copies below read it through a pointer that this
//   call keeps, and check its version against the bound one.
// Drops the loaded batch: loaded_batch() is grid::kNoIndex afterwards, whatever the result.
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

// Loads batch `batch` of the cut: builds the piece of its range and its stacked border into the loaded grid buffers
// (the buffer form of grid::BuildGridPiece), so that loaded_batch() is `batch` and loaded_piece() is the piece. The
// border is found again here with the two border buffers, as ApplySolveBatches found it (no list of a border is
// stored); its list is read back and counted on every load, 4 bytes per border block, as bytes_from_processor.
//
// Order: reads the cancel flag first (null means never cancelled); set gives kCancelled, loads nothing and leaves
//   loaded_batch() and the report as they were. Then it drops the batch loaded before, so after any other failure no
//   batch is loaded (loaded_batch() is grid::kNoIndex).
// Report: batch_loads grows by one on success, sweep_count too when `batch` is 0, bytes_from_processor by the border
//   list.
// Fails: kCancelled          the flag was set
//        kBadInput           batch >= batch_count(); no batch is loaded
//        kWrongGridVersion   the bound grid's version is no longer the one the cut was made for
//        kInternalFault      the border found again does not fit the loaded piece: the cut made it fit, so no input
//                            causes this; magnitude is the blocks needed, limit max_loaded_blocks()
//        others              as ToPressureFailure maps a failure of the border search or of BuildGridPiece
//        A failed Write or Read below leaves its destination array unspecified; a failed load leaves no loaded piece.
// Requires: `batches` is not moved-from (debug assertion).
// GPU runs: the load builds the piece with the buffer form of BuildGridPiece, which runs on either processor, and then
//   reads the border list back (the 4 bytes of each border block that bytes_from_processor counts) to make the CPU copy
//   of the piece map that a gather from CPU memory needs: the border blocks below the range, the range and the border
//   blocks above it, in the order of the piece. The piece's own map stays on the GPU.
// Read: docs/method-paper/fluidity-method.typ <sec-solve-in-batches>
std::expected<void, PressureFailure>
LoadSolveBatch(const std::atomic<bool>* cancel_requested, std::uint32_t batch, SolveBatches& batches);

// The copies below move the values of one array between the whole grid's array and the loaded array of the batch last
// loaded. Common rules:
//   values_per_block: 64 (cell places), 240 (face places), 125 (corner places) or 1 (cell blocks); any other value is
//     kBadInput. A whole array is valid when it holds at least grid.counts().cell_blocks * values_per_block values
//     (the bound grid's block count); a loaded array when it holds at least max_loaded_blocks() * values_per_block.
//     Otherwise kBadInput, with magnitude the values needed and limit the values the array holds.
//   The loaded array is on batches.run_on(); the whole array is on batches.run_on() or in CPU memory (else kBadInput),
//   and the two are different arrays (else kBadInput).
//   kBadInput also when no batch is loaded, whether none was loaded yet or a failed ApplySolveBatches dropped it.
//   GPU runs: a run on RunOn::kGpu works as follows. A whole array in CPU memory crosses as the loaded blocks only
//     (never the whole array): WriteBatchValues gathers them into the copy buffer and sends one slice of
//     loaded_block_count * values_per_block * sizeof(Value) bytes, counted as bytes_to_processor; ReadBatchValues
//     reads back the range's one slice of block_count * values_per_block * sizeof(Value) bytes, counted as
//     bytes_from_processor. A whole array on the GPU crosses nothing: WriteBatchValues gathers it by one GPU function
//     through the piece map and ReadBatchValues copies the range's slice on the GPU, both counted as
//     bytes_within_processor and neither as a crossing. The groups below stream from CPU memory only: their whole
//     items and whole begin offsets are in CPU memory and their loaded arrays on the GPU (a whole array on the GPU is
//     kBadInput for them). A CPU run has no other processor: its whole and loaded arrays are in CPU memory.
//   Counting: bytes_to_processor counts a write whatever the processor, a CPU run included: it says what a GPU run
//     would move, so a CPU run measures the traffic of the same solve. For every copy the CPU form and the GPU form
//     count the same bytes (batch_loads, sweep_count, border bytes, and the values and begin offsets of each copy).
//     Nothing allocates in these paths.
//   Streamed types: the copies are instantiated for double, std::uint8_t, std::uint32_t, CellEquation,
//     MaterialBoundary, BlockingMaterialFace, CellLiquidMoments, CellGeometry and CellConnection, each of at most 80
//     bytes (the size bound of the copy buffer, the bytes of a CellConnection). A CellConnection streams as a group
//     for each block, 240 items at most, so the copy buffer holds them whole. The 160 bytes of
//     DistancesAtCurvaturePoints are over the bound and are not instantiated: the records stay whole on the
//     processor and never stream (pressure_memory_estimate.cc, kWholeOnProcessorEntryNames). A later change that
//     streams another type adds its instantiation in solve_batches_cpu.cc. A copy whose values need more bytes than the
//     copy buffer holds is kBadInput, magnitude the bytes needed and limit the bytes the buffer holds; no instantiated
//     type reaches it, since each is at most 80 bytes and a block copies at most 240 values.

// Whole array -> the loaded array of the batch last loaded: every loaded block, in piece order. A whole array in CPU
// memory is gathered into the copy buffer block by block and sent with one slice WriteBuffer, counted as
// bytes_to_processor. A whole array on the run's processor (a GPU run) is gathered by one GPU function through the
// piece map, one thread for each loaded value, and counted as bytes_within_processor.
// Fails: kBadInput, kRunOnCallFailed as above; the failure of a buffer copy as ToPressureFailure maps it. On failure
//   `loaded` is unspecified and the report is unchanged.
template <BufferValue Value>
std::expected<void, PressureFailure> WriteBatchValues(
    const Buffer<Value>& whole,
    std::uint32_t values_per_block,
    SolveBatches& batches,
    Buffer<Value>& loaded
);

// Loaded -> whole for the range blocks only: one contiguous slice, counted as bytes_from_processor (a whole array on
// the run's processor: copied on the GPU and counted as bytes_within_processor). The range is one run of blocks in both
// grids: in the whole grid it starts at range_in_whole_grid().first_block, and in the piece, which lists its blocks in
// the whole grid's order with the border blocks below the range before it, at range().first_block. Border blocks are
// never written back: a value of a block outside the range belongs to another batch, and writing it would overwrite
// that batch's result.
// Fails: as WriteBatchValues. On failure `whole` is unspecified and the report is unchanged.
template <BufferValue Value>
std::expected<void, PressureFailure> ReadBatchValues(
    const Buffer<Value>& loaded,
    std::uint32_t values_per_block,
    SolveBatches& batches,
    Buffer<Value>& whole
);

// Arrays counted per item with a begin offset per cell block (connections, coefficients, term
// lists): the items of every loaded block in piece order, and the loaded begin offsets (block count + 1 entries, from
// 0, counting over the loaded blocks only). The whole items and whole begin offsets are in CPU memory. The loaded begin
// offsets are written whole as part of the write (in a GPU run they are made in a CPU copy and sent with the items) and
// counted with the items as bytes_to_processor. Returns the item count.
// Fails: kBadInput when the whole begin offsets hold fewer than grid.counts().cell_blocks + 1 entries, decrease over a
//   loaded block, or end above the whole array's size (magnitude the end, limit the size); when the loaded begin
//   offsets hold fewer than the loaded blocks + 1 entries; when the loaded array is too short for the items
//   (magnitude the items needed, limit the items it holds); when the items need more bytes than the copy buffer holds
//   (magnitude the bytes needed, limit its bytes); and as in the common rules. kRunOnCallFailed as above.
//   On failure the loaded arrays are unspecified and the report is unchanged.
template <BufferValue Value>
std::expected<std::uint32_t, PressureFailure> WriteBatchGroups(
    const Buffer<Value>& whole,
    const Buffer<std::uint32_t>& whole_begin_of_block,
    SolveBatches& batches,
    Buffer<Value>& loaded,
    Buffer<std::uint32_t>& loaded_begin_of_block
);

// Loaded -> whole for the range blocks' items only, as one slice of items, counted as bytes_from_processor (no begin
// offset is counted: a GPU run builds the loaded begin offsets from the whole ones through the piece map, as
// WriteBatchGroups does, so no offset crosses back). Items never move between blocks: the whole begin offsets must
// give each range block the same item count as the loaded ones (else kBadInput), so the whole begin offsets are read
// and never written.
// Requires: the whole begin offsets are the ones that the same load's WriteBatchGroups used, so the loaded items fit
//   the loaded array.
// Fails: as WriteBatchGroups for the whole begin offsets and the arrays, checked over every loaded block, on either
//   processor (an item count failure of the loaded array is therefore not given on the GPU), and kBadInput for a
//   range block whose item count differs between the two begin offsets. On failure `whole` is unspecified and the
//   report is unchanged.
template <BufferValue Value>
std::expected<void, PressureFailure> ReadBatchGroups(
    const Buffer<Value>& loaded,
    const Buffer<std::uint32_t>& loaded_begin_of_block,
    SolveBatches& batches,
    Buffer<Value>& whole,
    const Buffer<std::uint32_t>& whole_begin_of_block
);

// What the copies and loads counted since the last ResetSolveCopyReport (the step resets it per try).
// Requires: `batches` is not moved-from.
const SolveCopyReport& ReadSolveCopyReport(const SolveBatches& batches);

// Sets every field of the report to 0.
void ResetSolveCopyReport(SolveBatches& batches);

// Adds `bytes` to the report's bytes_from_processor and `seconds` to its copy_elapsed_seconds: for a pass that reads a
// result back from the loaded arrays by a copy of its own (the entries of the crossed pieces of a batch in a GPU run),
// so the report says what crossed and how long it took. The copies above count their own bytes and seconds.
// Requires: `batches` is not moved-from; seconds is the time of that copy, at least 0.
// NOLINTNEXTLINE(bugprone-easily-swappable-parameters): bytes and seconds of one copy.
void ApplyBytesFromProcessor(SolveBatches& batches, std::uint64_t bytes, double seconds);

// One join of a border cell: the two labels it got. A label is the whole cell place index, in [cell place], of the
// smallest cell place a batch reached inside its loaded piece.
struct LabelJoin {
  std::uint32_t first = 0;  // [label] given by the batch that loaded the cell as a border cell.
  std::uint32_t second = 0;  // [label] given by the batch whose range holds the cell.
};

// Sets final_label[l] = l for every label l: every label is its own group. Call it once before the first
// JoinLabelsAcrossBatches.
// Fails: kBadInput when `final_label` is not on the CPU. On failure `final_label` is unchanged.
std::expected<void, PressureFailure> ResetFinalLabels(Buffer<std::uint32_t>& final_label);

// Joins labels across solve batches: adds `joins` to the groups of labels already in `final_label`, and leaves
// final_label[l] equal to the smallest label of the group of l, for every l below final_label.size(). A label that no
// join reaches keeps its own value. Every pair of `joins` is joined, whatever the places or size levels of the blocks
// of its two labels. The result does not depend on the order of `joins`, nor on how they are split over calls: joining
// a list in two calls gives the result of one call.
// Method: a union-find kept in `final_label`. A root is a label l with final_label[l] == l; a step goes to
//   final_label[l], which is at most l, so a search ends. Each join finds the roots of its two labels and links the
//   larger root to the smaller, shortening the path as it climbs. One ascending pass then sets final_label[l] to
//   final_label of final_label[l], which is already the smallest label of its group.
// Cost: with n = final_label.size() and m = joins.size(), O(n + m times log2 n) operations in the worst case, and
//   close to n + m in practice. The smaller root is kept whatever the tree sizes, so the worst case is that of linking
//   without a size rule (Tarjan and van Leeuwen), not the inverse Ackermann bound. No allocation: all work is in
//   `final_label`.
// Requires: `final_label` on the CPU, built by the caller with max cell places entries, and set once by
//   ResetFinalLabels; every entry at most its index; `joins` does not alias `final_label` (it is a different type, so
//   it cannot).
// Fails: kBadInput when `final_label` is not on the CPU (magnitude 0, limit 0); when a join names a label at or past
//   final_label.size() (magnitude = the label, limit = final_label.size()); or when an entry of `final_label` is above
//   its index (magnitude = the entry, limit = the index). On failure `final_label` holds unspecified values; the
//   labels it holds are still below its size.
std::expected<void, PressureFailure>
JoinLabelsAcrossBatches(std::span<const LabelJoin> joins, Buffer<std::uint32_t>& final_label);

}  // namespace fluidity::pressure
