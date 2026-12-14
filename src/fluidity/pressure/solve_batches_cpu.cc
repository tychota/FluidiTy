#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/check_can_run_on.h"
#include "fluidity/base/memory_count.h"
#include "fluidity/base/run_memory.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/stable_order.h"
#include "fluidity/grid/border_block_steps.h"
#include "fluidity/grid/cell_block_range.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_memory_estimate.h"
#include "fluidity/grid/grid_piece.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/pressure/failure_mapping.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/smoothed_distance_math.h"
#include "fluidity/pressure/solve_batches.h"
#include "fluidity/pressure/solve_batches_internal.h"
#include "fluidity/pressure/solve_batches_steps.h"

#if defined(FLUIDITY_HAS_GPU)
#include "fluidity/base/run_on_call.h"
#include "fluidity/pressure/solve_batches_gpu.h"
#endif

namespace fluidity::pressure {
namespace {

// The name of each entry of BuildSolveBatchesMemoryEstimate that this file spells, one spelling for the estimate and
// the builder. The loaded grid's pieces and the border search's pieces each share one name, so that no entry of the
// estimate reads as one of the whole grid's.
inline constexpr std::string_view kLoadedGridEntryName = "pressure: solve batches loaded grid";
inline constexpr std::string_view kBorderSearchEntryName = "pressure: solve batches border search";
inline constexpr std::string_view kFirstBorderBufferEntryName = "pressure: solve batches first border buffer";
inline constexpr std::string_view kSecondBorderBufferEntryName = "pressure: solve batches second border buffer";
inline constexpr std::string_view kPieceMapCopyEntryName = "pressure: solve batches piece map copy";
inline constexpr std::string_view kRangesEntryName = "pressure: solve batches ranges";
inline constexpr std::string_view kCopyBufferEntryName = "pressure: solve batches copy buffer";
inline constexpr std::string_view kOrderBuffersEntryName = "pressure: solve batches order buffers";
inline constexpr std::string_view kHostBorderBlocksEntryName = "pressure: solve batches CPU border list";
inline constexpr std::string_view kHostPieceMapEntryName = "pressure: solve batches CPU piece map";
inline constexpr std::string_view kHostBeginOffsetsEntryName = "pressure: solve batches CPU begin offsets";

// Bytes of one item of each array: a block index, and a range (first block and block count).
inline constexpr std::uint32_t kBlockIndexBytes = sizeof(grid::CellBlockIndex);
inline constexpr std::uint32_t kRangeBytes = sizeof(grid::CellBlockRange);
static_assert(kBlockIndexBytes == 4, "a block index is 4 bytes, as the plan counts it");
static_assert(kRangeBytes == 8, "a range is 8 bytes, as the plan counts it");

// The most bytes of one value of a streamed array, and the face places of a block: the copy buffer gathers the
// values of every loaded block of the largest array, the face places, at the most bytes a value takes. The most is the
// 80 bytes of a CellConnection, the largest type that streams: a block has at most 240 connections, so 240
// values of 80 bytes (19,200 bytes) bound every array that streams. A cell array of 64 values per block fits up to 300
// bytes a value (kMostBytesOfCellArrayValue), though no streamed type is above 80; the curvature records (160 bytes)
// stay whole on the processor and never stream.
inline constexpr std::uint64_t kMostBytesOfStreamedValue = 80;
static_assert(sizeof(CellConnection) == kMostBytesOfStreamedValue, "the copy buffer is sized for the connections");
inline constexpr std::uint64_t kCopyBytesPerLoadedBlock =
    static_cast<std::uint64_t>(grid::kFacePlacesPerBlock) * kMostBytesOfStreamedValue;
inline constexpr std::uint64_t kMostBytesOfCellArrayValue =
    kCopyBytesPerLoadedBlock / static_cast<std::uint64_t>(grid::kCellPlacesPerBlock);
static_assert(kMostBytesOfCellArrayValue == 300, "19,200 bytes of a block over its 64 cell places");

// The bytes of the copy buffer for `max_loaded_blocks` loaded blocks.
std::uint64_t ComputeCopyBufferBytes(std::uint32_t max_loaded_blocks) {
  return std::uint64_t{max_loaded_blocks} * kCopyBytesPerLoadedBlock;
}

// The bytes of the order buffers of the loaded piece's build: one piece of exactly these bytes.
std::uint64_t ComputeOrderBufferBytes(RunOn run_on, std::uint32_t max_loaded_blocks) {
  const OrderBuffersSize size = ComputeOrderBuffersSize(run_on);
  return (std::uint64_t{size.bytes_per_item} * max_loaded_blocks) + size.fixed_bytes;
}

// The entry of one array of `item_count` items, kept for the whole run.
MemoryEstimateEntry
BuildEntry(std::string_view name, std::uint64_t item_count, std::uint32_t bytes_each, MemoryWhere where) {
  return {
      .name = name,
      .counted_per = CountedPer::kGivenCount,
      .given_count = item_count,
      .bytes_each = bytes_each,
      .copies = 1,
      .kept_for = KeptFor::kWholeRun,
      .where = where,
  };
}

// `entry` of the grid module as one entry of its exact bytes named `name`, so the sum does not depend on the counts of
// the scene. The grid's entries are all one copy of one array, so the bytes are those of the one piece that the
// builder takes.
MemoryEstimateEntry
ToExactBytesEntry(std::string_view name, const MemoryEstimateEntry& entry, const MemoryCounts& counts) {
  const std::uint64_t bytes = ComputeMemoryBytes(std::span<const MemoryEstimateEntry>(&entry, 1), counts);
  MemoryEstimateEntry exact = BuildEntry(name, bytes, 1, entry.where);
  exact.kept_for = entry.kept_for;
  return exact;
}

// Adds the entries of the grid module `entries` as entries of exact bytes, all named `name`.
void AddExactBytesEntries(
    std::string_view name,
    const std::vector<MemoryEstimateEntry>& entries,
    const MemoryCounts& counts,
    std::vector<MemoryEstimateEntry>& estimate
) {
  for (const MemoryEstimateEntry& entry : entries) {
    estimate.push_back(ToExactBytesEntry(name, entry, counts));
  }
}

// Builds one array of `item_count` values as the next piece of `run_memory`. kOutOfMemory has the bytes asked as its
// magnitude when the piece does not fit.
template <BufferValue Value>
std::expected<Buffer<Value>, PressureFailure>
BuildPiece(RunOn run_on, std::uint64_t item_count, RunMemory& run_memory) {
  std::expected<Buffer<Value>, BufferError> built = BuildBuffer<Value>(run_on, item_count, run_memory);
  if (!built.has_value()) {
    return std::unexpected(ToPressureFailure(built.error(), item_count * sizeof(Value)));
  }
  return std::move(*built);
}

// The blocks that a range needs loaded, or, when it need not be exact, how many it needs at least: the range's
// blocks plus the blocks of the last stacked border, found by one call of the buffer form of grid::FindBorderBlocks
// for each width, the last stage's width first, each around the range plus the border before it (the border before
// goes in as `border_so_far`, so the list of one call holds it too). The two border buffers are used in turn.
//
// With `stops_over_limit` the count stops as soon as a layer shows that the range needs more than max_loaded_blocks:
// later layers only add blocks. A border that does not fit a border buffer (more blocks than max_loaded_blocks) also
// stops it, since its list cannot be given to the next call; the count is then that of the layer that did not fit.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: the two border buffers are used in turn, so either order is right; the names say which is which.
std::expected<std::uint32_t, PressureFailure> CountLoadedBlocks(
    const grid::StaggeredGrid& staggered_grid,
    grid::CellBlockRange range,
    std::span<const grid::BorderWidth> stacked_widths,
    std::uint32_t max_loaded_blocks,
    bool stops_over_limit,
    grid::BorderSearchBuffers& search_buffers,
    Buffer<grid::CellBlockIndex>& first_buffer,
    Buffer<grid::CellBlockIndex>& second_buffer
) {
  Buffer<grid::CellBlockIndex>* border_so_far = &first_buffer;
  Buffer<grid::CellBlockIndex>* border_found = &second_buffer;
  std::uint32_t border_count = 0;
  for (std::size_t width_index = stacked_widths.size(); width_index > 0; --width_index) {
    const std::expected<std::uint32_t, grid::GridFailure> found = grid::FindBorderBlocks(
        staggered_grid,
        range,
        *border_so_far,
        border_count,
        stacked_widths[width_index - 1],
        search_buffers,
        *border_found
    );
    if (!found.has_value()) {
      return std::unexpected(ToPressureFailure(found.error()));
    }
    const std::uint32_t blocks_needed = range.block_count + *found;
    const bool is_border_too_big_for_buffer = *found > border_found->size();
    const bool is_over_limit = blocks_needed > max_loaded_blocks;
    if (is_border_too_big_for_buffer || (stops_over_limit && is_over_limit)) {
      return blocks_needed;
    }
    border_count = *found;
    std::swap(border_so_far, border_found);
  }
  return range.block_count + border_count;
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// What the ranges of one candidate n showed: whether each fits, and the most blocks any range needed.
struct CutMeasure {
  bool is_fitting = true;
  std::uint32_t most_blocks_needed = 0;
};

// Measures every range of `blocks_per_range` blocks per range over a grid of `block_count` blocks, as
// grid::BuildRanges cuts them. With `stops_over_limit` it stops at the first range that does not fit, and
// most_blocks_needed is then that range's count; without it every range is measured, and most_blocks_needed is the
// largest need (exact while no border outgrows its buffer, CountLoadedBlocks).
std::expected<CutMeasure, PressureFailure> MeasureCut(
    const grid::StaggeredGrid& staggered_grid,
    std::uint32_t blocks_per_range,
    std::span<const grid::BorderWidth> stacked_widths,
    std::uint32_t max_loaded_blocks,
    bool stops_over_limit,
    grid::BorderSearchBuffers& search_buffers,
    Buffer<grid::CellBlockIndex>& first_buffer,
    Buffer<grid::CellBlockIndex>& second_buffer
) {
  const std::uint32_t block_count = staggered_grid.counts().cell_blocks;
  CutMeasure measure;
  for (std::uint32_t first_block = 0; first_block < block_count; first_block += blocks_per_range) {
    const grid::CellBlockRange range = {
        .first_block = first_block,
        .block_count = std::min(blocks_per_range, block_count - first_block),
    };
    const std::expected<std::uint32_t, PressureFailure> blocks_needed = CountLoadedBlocks(
        staggered_grid,
        range,
        stacked_widths,
        max_loaded_blocks,
        stops_over_limit,
        search_buffers,
        first_buffer,
        second_buffer
    );
    if (!blocks_needed.has_value()) {
      return std::unexpected(blocks_needed.error());
    }
    measure.most_blocks_needed = std::max(measure.most_blocks_needed, *blocks_needed);
    if (*blocks_needed > max_loaded_blocks) {
      measure.is_fitting = false;
      if (stops_over_limit) {
        return measure;
      }
    }
  }
  return measure;
}

}  // namespace

// The buffers and the cut of one SolveBatches. The members are declared so that they are destroyed in the order that
// the loans need: the loaded grid buffers hold a loan of the grid builder buffers, which come first and go last.
struct SolveBatches::State {
  RunOn run_on = RunOn::kCpu;
  std::uint32_t max_cell_blocks = 0;
  std::uint32_t max_loaded_blocks = 0;
  std::vector<grid::BorderWidth> stacked_widths;  // In the order of the stages, first stage first.
  std::unique_ptr<grid::GridBuilderBuffers> builder_buffers;  // On the heap: lent to loaded_buffers, never moved.
  // Room for max_loaded_blocks blocks; moved-from while a piece lives.
  std::optional<grid::GridBuffers> loaded_buffers;
  // The piece of the batch loaded; it holds the loaded buffers until the next load takes them back. Declared after the
  // builder buffers, so it is destroyed before the loan it holds ends.
  std::optional<grid::GridPiece> loaded_piece;
  std::optional<OrderBuffers> order_buffers;  // For the build of the loaded piece, at max_loaded_blocks items.
  grid::BorderSearchBuffers search_buffers;  // For grids of up to max_cell_blocks blocks.
  Buffer<grid::CellBlockIndex> first_border_buffer;  // max_loaded_blocks entries on run_on, used in turn with the next.
  Buffer<grid::CellBlockIndex> second_border_buffer;
  Buffer<grid::CellBlockIndex> piece_map_copy;  // max_loaded_blocks entries on run_on.
  Buffer<grid::CellBlockRange> ranges;  // max_cell_blocks entries in CPU memory; the first batch_count are the cut.
  Buffer<std::uint8_t> copy_buffer;  // ComputeCopyBufferBytes(max_loaded_blocks) bytes in CPU memory.
  // GPU runs only (empty in a CPU run): CPU copies of what a CPU gather and the group copies need. Each is a piece of
  // the CPU run memory, so the copies from and into it run on locked memory, and each is an entry of the estimate.
  Buffer<grid::CellBlockIndex> host_border_blocks;  // max_loaded_blocks: the border list read back at a load.
  Buffer<grid::CellBlockIndex> host_piece_map;  // max_loaded_blocks: the piece map of the loaded batch, in CPU memory.
  Buffer<std::uint32_t> host_begin_offsets;  // max_loaded_blocks + 1: the loaded begin offsets of the group copies.
  std::uint32_t batch_count = 0;
  std::uint32_t blocks_per_range = 0;  // The n of the cut; 0 when bound to none.
  grid::GridVersion bound_grid_version{.value = 0};  // 0 when bound to none.
  const grid::StaggeredGrid* bound_grid = nullptr;  // The grid of the last cut; null when bound to none.
  std::uint32_t loaded_batch = grid::kNoIndex;  // The batch of loaded_piece, or kNoIndex.
  SolveCopyReport copy_report;
};

SolveBatches::SolveBatches(std::unique_ptr<State> state) : state_(std::move(state)) {
}

SolveBatches::SolveBatches(SolveBatches&& other) noexcept = default;

SolveBatches& SolveBatches::operator=(SolveBatches&& other) noexcept = default;

SolveBatches::~SolveBatches() = default;

RunOn SolveBatches::run_on() const {
  return state_ == nullptr ? RunOn::kCpu : state_->run_on;
}

std::uint32_t SolveBatches::max_cell_blocks() const {
  return state_ == nullptr ? 0 : state_->max_cell_blocks;
}

std::uint32_t SolveBatches::max_loaded_blocks() const {
  return state_ == nullptr ? 0 : state_->max_loaded_blocks;
}

std::uint32_t SolveBatches::batch_count() const {
  return state_ == nullptr ? 0 : state_->batch_count;
}

std::uint32_t SolveBatches::blocks_per_range() const {
  return state_ == nullptr ? 0 : state_->blocks_per_range;
}

grid::GridVersion SolveBatches::bound_grid_version() const {
  return state_ == nullptr ? grid::GridVersion{.value = 0} : state_->bound_grid_version;
}

grid::CellBlockRange SolveBatches::range(std::uint32_t batch) const {
  assert(batch < batch_count() && "the batch is one of the cut");
  return state_->ranges.data()[batch];
}

std::uint32_t SolveBatches::loaded_batch() const {
  return state_ == nullptr ? grid::kNoIndex : state_->loaded_batch;
}

const grid::GridPiece& SolveBatches::loaded_piece() const {
  assert(loaded_batch() != grid::kNoIndex && "a batch is loaded");
  // NOLINTNEXTLINE(bugprone-unchecked-optional-access): a loaded batch has its piece, asserted above.
  return *state_->loaded_piece;
}

namespace {

// Builds the CPU copies of a GPU run (State::host_border_blocks and the two after it) as the last pieces of
// `cpu_run_memory`. kOutOfMemory has the bytes asked as its magnitude when one does not fit.
std::expected<void, PressureFailure> BuildHostCopies(SolveBatches::State& state, RunMemory& cpu_run_memory) {
  const std::uint64_t block_item_count = state.max_loaded_blocks;
  std::expected<Buffer<grid::CellBlockIndex>, PressureFailure> border_blocks =
      BuildPiece<grid::CellBlockIndex>(RunOn::kCpu, block_item_count, cpu_run_memory);
  if (!border_blocks.has_value()) {
    return std::unexpected(border_blocks.error());
  }
  state.host_border_blocks = std::move(*border_blocks);
  std::expected<Buffer<grid::CellBlockIndex>, PressureFailure> piece_map =
      BuildPiece<grid::CellBlockIndex>(RunOn::kCpu, block_item_count, cpu_run_memory);
  if (!piece_map.has_value()) {
    return std::unexpected(piece_map.error());
  }
  state.host_piece_map = std::move(*piece_map);
  std::expected<Buffer<std::uint32_t>, PressureFailure> begin_offsets =
      BuildPiece<std::uint32_t>(RunOn::kCpu, block_item_count + 1, cpu_run_memory);
  if (!begin_offsets.has_value()) {
    return std::unexpected(begin_offsets.error());
  }
  state.host_begin_offsets = std::move(*begin_offsets);
  return {};
}

}  // namespace

std::vector<MemoryEstimateEntry>
BuildSolveBatchesMemoryEstimate(RunOn run_on, std::uint32_t max_cell_blocks, std::uint32_t max_loaded_blocks) {
  grid::GridCounts loaded_counts{};
  loaded_counts.cell_blocks = max_loaded_blocks;
  const MemoryCounts counts = grid::ToMemoryCounts(loaded_counts, 0);
  std::vector<MemoryEstimateEntry> estimate;
  const std::vector<MemoryEstimateEntry> loaded_grid_estimate =
      grid::BuildGridMemoryEstimate(run_on, 1, max_loaded_blocks);
  AddExactBytesEntries(kLoadedGridEntryName, loaded_grid_estimate, counts, estimate);
  const std::vector<MemoryEstimateEntry> border_search_estimate =
      grid::BuildBorderSearchMemoryEstimate(run_on, max_cell_blocks);
  AddExactBytesEntries(kBorderSearchEntryName, border_search_estimate, counts, estimate);
  estimate.push_back(BuildEntry(kFirstBorderBufferEntryName, max_loaded_blocks, kBlockIndexBytes, MemoryWhere::kRunOn));
  estimate.push_back(
      BuildEntry(kSecondBorderBufferEntryName, max_loaded_blocks, kBlockIndexBytes, MemoryWhere::kRunOn)
  );
  estimate.push_back(BuildEntry(kPieceMapCopyEntryName, max_loaded_blocks, kBlockIndexBytes, MemoryWhere::kRunOn));
  estimate.push_back(BuildEntry(kRangesEntryName, max_cell_blocks, kRangeBytes, MemoryWhere::kCpu));
  estimate.push_back(BuildEntry(kCopyBufferEntryName, ComputeCopyBufferBytes(max_loaded_blocks), 1, MemoryWhere::kCpu));
  estimate.push_back(
      BuildEntry(kOrderBuffersEntryName, ComputeOrderBufferBytes(run_on, max_loaded_blocks), 1, MemoryWhere::kRunOn)
  );
  if (run_on == RunOn::kGpu) {
    // The CPU copies of a GPU run, the last pieces of the CPU run memory (a CPU run does not use them).
    estimate.push_back(BuildEntry(kHostBorderBlocksEntryName, max_loaded_blocks, kBlockIndexBytes, MemoryWhere::kCpu));
    estimate.push_back(BuildEntry(kHostPieceMapEntryName, max_loaded_blocks, kBlockIndexBytes, MemoryWhere::kCpu));
    estimate.push_back(BuildEntry(
        kHostBeginOffsetsEntryName,
        std::uint64_t{max_loaded_blocks} + 1,
        sizeof(std::uint32_t),
        MemoryWhere::kCpu
    ));
  }
  return estimate;
}

// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: the run memory and the CPU run memory are two memories of two processors, named for which is which.
std::expected<SolveBatches, PressureFailure> BuildSolveBatches(
    RunOn run_on,
    std::uint32_t max_cell_blocks,
    std::uint32_t max_loaded_blocks,
    std::span<const grid::BorderWidth> stacked_widths,
    RunMemory& run_memory,
    RunMemory& cpu_run_memory
) {
  const bool has_loaded_room = max_loaded_blocks >= 1;
  const bool is_loaded_room_within_grid_room = max_loaded_blocks <= max_cell_blocks;
  const bool is_grid_room_allowed = max_cell_blocks <= grid::kMaxCellBlocksLimit;
  if (!has_loaded_room || !is_loaded_room_within_grid_room || !is_grid_room_allowed || stacked_widths.empty()) {
    return std::unexpected(PressureFailure{.error = PressureError::kBadInput});
  }
  const std::expected<void, RunOnError> can_run = CheckCanRunOn(run_on);
  if (!can_run.has_value()) {
    return std::unexpected(ToPressureFailure(can_run.error()));
  }
  // The check above comes first, so asking for a GPU that is not there fails with kRunOnCallFailed whatever the memory.
  assert(run_on == run_memory.run_on() && "the run memory is on the processor of the batches");
  assert(cpu_run_memory.run_on() == RunOn::kCpu && "the CPU run memory is on the CPU");
  assert((run_on != RunOn::kCpu || &run_memory == &cpu_run_memory) && "a CPU run passes one run memory twice");

  auto state = std::make_unique<SolveBatches::State>();
  state->run_on = run_on;
  state->max_cell_blocks = max_cell_blocks;
  state->max_loaded_blocks = max_loaded_blocks;
  state->stacked_widths.reserve(stacked_widths.size());
  for (const grid::BorderWidth width : stacked_widths) {
    state->stacked_widths.push_back(width);
  }

  // The loaded grid: the builder buffers first, on the heap because the loaded grid buffers hold a loan of them.
  std::expected<grid::GridBuilderBuffers, grid::GridFailure> builder_buffers =
      grid::BuildGridBuilderBuffers(run_on, max_loaded_blocks, run_memory);
  if (!builder_buffers.has_value()) {
    return std::unexpected(ToPressureFailure(builder_buffers.error()));
  }
  state->builder_buffers = std::make_unique<grid::GridBuilderBuffers>(std::move(*builder_buffers));
  const grid::GridSettings loaded_settings = {.max_cell_blocks = max_loaded_blocks, .run_on = run_on};
  std::expected<grid::GridBuffers, grid::GridFailure> loaded_buffers =
      grid::BuildGridBuffers(loaded_settings, *state->builder_buffers, run_memory);
  if (!loaded_buffers.has_value()) {
    return std::unexpected(ToPressureFailure(loaded_buffers.error()));
  }
  state->loaded_buffers.emplace(std::move(*loaded_buffers));

  std::expected<grid::BorderSearchBuffers, grid::GridFailure> search_buffers =
      grid::BuildBorderSearchBuffers(run_on, max_cell_blocks, run_memory);
  if (!search_buffers.has_value()) {
    return std::unexpected(ToPressureFailure(search_buffers.error()));
  }
  state->search_buffers = std::move(*search_buffers);

  std::expected<Buffer<grid::CellBlockIndex>, PressureFailure> first_border_buffer =
      BuildPiece<grid::CellBlockIndex>(run_on, max_loaded_blocks, run_memory);
  if (!first_border_buffer.has_value()) {
    return std::unexpected(first_border_buffer.error());
  }
  state->first_border_buffer = std::move(*first_border_buffer);
  std::expected<Buffer<grid::CellBlockIndex>, PressureFailure> second_border_buffer =
      BuildPiece<grid::CellBlockIndex>(run_on, max_loaded_blocks, run_memory);
  if (!second_border_buffer.has_value()) {
    return std::unexpected(second_border_buffer.error());
  }
  state->second_border_buffer = std::move(*second_border_buffer);
  std::expected<Buffer<grid::CellBlockIndex>, PressureFailure> piece_map_copy =
      BuildPiece<grid::CellBlockIndex>(run_on, max_loaded_blocks, run_memory);
  if (!piece_map_copy.has_value()) {
    return std::unexpected(piece_map_copy.error());
  }
  state->piece_map_copy = std::move(*piece_map_copy);

  std::expected<Buffer<grid::CellBlockRange>, PressureFailure> ranges =
      BuildPiece<grid::CellBlockRange>(RunOn::kCpu, max_cell_blocks, cpu_run_memory);
  if (!ranges.has_value()) {
    return std::unexpected(ranges.error());
  }
  state->ranges = std::move(*ranges);
  std::expected<Buffer<std::uint8_t>, PressureFailure> copy_buffer =
      BuildPiece<std::uint8_t>(RunOn::kCpu, ComputeCopyBufferBytes(max_loaded_blocks), cpu_run_memory);
  if (!copy_buffer.has_value()) {
    return std::unexpected(copy_buffer.error());
  }
  state->copy_buffer = std::move(*copy_buffer);

  std::expected<OrderBuffers, BufferError> order_buffers = BuildOrderBuffers(run_on, max_loaded_blocks, run_memory);
  if (!order_buffers.has_value()) {
    return std::unexpected(
        ToPressureFailure(order_buffers.error(), ComputeOrderBufferBytes(run_on, max_loaded_blocks))
    );
  }
  state->order_buffers.emplace(std::move(*order_buffers));
  if (run_on == RunOn::kGpu) {
    const std::expected<void, PressureFailure> host_copies = BuildHostCopies(*state, cpu_run_memory);
    if (!host_copies.has_value()) {
      return std::unexpected(host_copies.error());
    }
  }
  return SolveBatches(std::move(state));
}
// NOLINTEND(bugprone-easily-swappable-parameters)

std::expected<void, PressureFailure> ApplySolveBatches(const grid::StaggeredGrid& grid, SolveBatches& batches) {
  assert(batches.state_ != nullptr && "the batches are not moved-from");
  SolveBatches::State& state = *batches.state_;
  state.batch_count = 0;
  state.blocks_per_range = 0;
  state.bound_grid_version = {.value = 0};
  state.bound_grid = nullptr;
  state.loaded_batch = grid::kNoIndex;
  assert(grid.run_on() == state.run_on && "the grid is on the processor of the batches");

  const std::uint32_t block_count = grid.counts().cell_blocks;
  if (block_count > state.max_cell_blocks) {
    return std::unexpected(PressureFailure{.error = PressureError::kBadInput});
  }
  // The largest n by a linear scan from the block count down: ranges are aligned at multiples of n, so "n fits" does
  // not change only once from true to false as n grows. A first range of n blocks loads at least n, so no n above
  // max_loaded_blocks fits and the scan starts at the smaller of the two. n = 1 is measured in full: when it does not
  // fit, the failure reports the most blocks that a range of one block needs.
  std::uint32_t chosen_blocks_per_range = 0;
  const std::uint32_t largest_candidate = std::min(block_count, state.max_loaded_blocks);
  for (std::uint32_t blocks_per_range = largest_candidate; blocks_per_range >= 1; --blocks_per_range) {
    const bool is_smallest_range = blocks_per_range == 1;
    const std::expected<CutMeasure, PressureFailure> measure = MeasureCut(
        grid,
        blocks_per_range,
        state.stacked_widths,
        state.max_loaded_blocks,
        !is_smallest_range,
        state.search_buffers,
        state.first_border_buffer,
        state.second_border_buffer
    );
    if (!measure.has_value()) {
      return std::unexpected(measure.error());
    }
    if (measure->is_fitting) {
      chosen_blocks_per_range = blocks_per_range;
      break;
    }
    if (is_smallest_range) {
      return std::unexpected(
          PressureFailure{
              .error = PressureError::kRunOnCallFailed,
              .magnitude = static_cast<double>(measure->most_blocks_needed),
              .limit = static_cast<double>(state.max_loaded_blocks),
          }
      );
    }
  }
  if (block_count > 0) {
    state.batch_count = ApplyCutIntoRanges(
        block_count,
        chosen_blocks_per_range,
        std::span<grid::CellBlockRange>(state.ranges.data(), state.ranges.size())
    );
    state.blocks_per_range = chosen_blocks_per_range;
  }
  state.bound_grid_version = grid.version();
  state.bound_grid = &grid;
  return {};
}

std::uint32_t ApplyCutIntoRanges(
    std::uint32_t block_count,
    std::uint32_t max_blocks_per_range,
    std::span<grid::CellBlockRange> ranges
) {
  if (block_count == 0 || max_blocks_per_range == 0) {
    return 0;
  }
  const std::uint32_t range_count = ((block_count - 1) / max_blocks_per_range) + 1;
  const std::uint32_t written_count = std::min<std::uint32_t>(range_count, static_cast<std::uint32_t>(ranges.size()));
  for (std::uint32_t range_index = 0; range_index < written_count; ++range_index) {
    const std::uint32_t first_block = range_index * max_blocks_per_range;
    ranges[range_index] = {
        .first_block = first_block,
        .block_count = std::min(max_blocks_per_range, block_count - first_block),
    };
  }
  return range_count;
}

// What a copy and a load of the batch last loaded need, kept in one place so the four copies and the load agree.
struct SolveBatchesAccess {
  static SolveBatches::State& state(SolveBatches& batches) {
    assert(batches.state_ != nullptr && "the batches are not moved-from");
    return *batches.state_;
  }
};

namespace {

// The number of values per block of each kind of place: cell places, face places, corner places, and one per cell
// block. Any other count is bad input.
bool IsValuesPerBlockKnown(std::uint32_t values_per_block) {
  return values_per_block == static_cast<std::uint32_t>(grid::kCellPlacesPerBlock)
      || values_per_block == static_cast<std::uint32_t>(grid::kFacePlacesPerBlock)
      || values_per_block == static_cast<std::uint32_t>(grid::kCornerPlacesPerBlock) || values_per_block == 1;
}

// A bad-input failure that says what was needed (magnitude) and what the array held (limit), both in the unit the
// caller's comment states.
PressureFailure ToBadInput(std::uint64_t needed, std::uint64_t held) {
  return {
      .error = PressureError::kBadInput,
      .magnitude = static_cast<double>(needed),
      .limit = static_cast<double>(held),
  };
}

// Seconds since `start`, on the steady clock.
double ComputeSecondsSince(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

// The failure that every copy of values shares, or none: a loaded array that is not on the batches' own processor, or a
// whole array that is neither in CPU memory nor on that processor. In a CPU run both are the CPU's.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: processors, arrays and counts, each named for what it is.
std::optional<PressureFailure>
CheckCopyContext(const SolveBatches::State& state, RunOn whole_run_on, RunOn loaded_run_on) {
  const bool is_whole_in_cpu_memory = whole_run_on == RunOn::kCpu;
  const bool is_whole_on_batches_processor = whole_run_on == state.run_on;
  if (loaded_run_on != state.run_on || (!is_whole_in_cpu_memory && !is_whole_on_batches_processor)) {
    return PressureFailure{.error = PressureError::kBadInput};
  }
  return std::nullopt;
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// The failure that every copy of groups shares, or none. The whole items and their begin offsets stay in CPU memory (a
// GPU run streams them, as the CPU gather does), and the loaded items and their begin offsets are on the batches'
// processor.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: processors, arrays and counts, each named for what it is.
std::optional<PressureFailure> CheckGroupCopyContext(
    const SolveBatches::State& state,
    RunOn whole_items_run_on,
    RunOn whole_begins_run_on,
    RunOn loaded_items_run_on,
    RunOn loaded_begins_run_on
) {
  const bool is_whole_in_cpu_memory = whole_items_run_on == RunOn::kCpu && whole_begins_run_on == RunOn::kCpu;
  const bool is_loaded_on_batches_processor =
      loaded_items_run_on == state.run_on && loaded_begins_run_on == state.run_on;
  if (!is_whole_in_cpu_memory || !is_loaded_on_batches_processor) {
    return PressureFailure{.error = PressureError::kBadInput};
  }
  return std::nullopt;
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// The piece map of the loaded piece as the plain block indexes the gather loops take. A block index is one 32-bit
// value, so the array of indexes is an array of 32-bit values.
const std::uint32_t* ToBlockIndexValues(std::span<const grid::CellBlockIndex> piece_map) {
  static_assert(sizeof(grid::CellBlockIndex) == sizeof(std::uint32_t), "a block index is one 32-bit value");
  return reinterpret_cast<const std::uint32_t*>(piece_map.data());
}

// Whether the range is one run of consecutive blocks in both grids, as the piece map says: range block i of the piece
// is whole block range_in_whole_grid().first_block + i. It holds because the piece lists its blocks in ascending whole
// grid index and the range is a run of the whole grid's blocks that no loaded border block interrupts (a border block
// is outside the range, so none lies between two range blocks); the read back relies on it to copy one slice.
[[maybe_unused]] bool IsRangeOneRunInBothGrids(const grid::GridPiece& piece, const std::uint32_t* piece_map) {
  const grid::CellBlockRange range_in_piece = piece.range();
  const grid::CellBlockRange range_in_whole_grid = piece.range_in_whole_grid();
  for (std::uint32_t block_in_range = 0; block_in_range < range_in_piece.block_count; ++block_in_range) {
    const std::uint32_t whole_block = piece_map[range_in_piece.first_block + block_in_range];
    if (whole_block != range_in_whole_grid.first_block + block_in_range) {
      return false;
    }
  }
  return true;
}

// The piece map of the loaded batch in CPU memory, one whole block index for each loaded block, in piece order: the
// piece's own map in a CPU run, the CPU copy that LoadSolveBatch made in a GPU run (the piece's map stays on the GPU).
// Requires: a batch is loaded.
const std::uint32_t* FindHostPieceMap(const SolveBatches::State& state) {
  if (state.run_on == RunOn::kCpu) {
    // NOLINTNEXTLINE(bugprone-unchecked-optional-access): a loaded batch has its piece, the caller checked.
    return ToBlockIndexValues(state.loaded_piece->block_in_whole_grid());
  }
  return ToBlockIndexValues(
      std::span<const grid::CellBlockIndex>(state.host_piece_map.data(), state.host_piece_map.size())
  );
}

// The copy buffer as an array of `Value`. The copy buffer is 64-byte aligned
// and holds the bytes of the values of every loaded block of the largest array (240 values of at most 80 bytes).
template <typename Value>
Value* ToCopyBufferValues(SolveBatches::State& state) {
  static_assert(sizeof(Value) <= kMostBytesOfStreamedValue, "the copy buffer holds values of at most 80 bytes");
  return reinterpret_cast<Value*>(state.copy_buffer.data());
}

}  // namespace

namespace {

// The callback of the tests (ApplyOnBatchLoad) and its context; null in production.
struct BatchLoadCallback {
  OnBatchLoad on_load = nullptr;
  void* context = nullptr;
};

BatchLoadCallback& FindBatchLoadCallback() {
  static BatchLoadCallback callback;
  return callback;
}

}  // namespace

void ApplyOnBatchLoad(OnBatchLoad callback, void* context) {
  BatchLoadCallback& stored = FindBatchLoadCallback();
  stored.on_load = callback;
  stored.context = context;
}

namespace {

// Makes the CPU copy of the loaded batch's piece map in a GPU run: the border list is read back from the GPU (the bytes
// that LoadSolveBatch counts), and the piece lists its blocks in the whole grid's order, the border blocks below the
// range, the range, then the border blocks above it, so the map is that merge. The border list is ascending and holds
// no block of the range (grid::FindBorderBlocks).
// Fails: the failure of the read back as ToPressureFailure maps it
std::expected<void, PressureFailure> ReadHostPieceMap(
    SolveBatches::State& state,
    const Buffer<grid::CellBlockIndex>& border_blocks,
    std::uint32_t border_block_count,
    grid::CellBlockRange range
) {
  if (border_block_count > 0) {
    const std::expected<void, BufferError> received = ReadBuffer<grid::CellBlockIndex>(
        border_blocks,
        0,
        std::span<grid::CellBlockIndex>(state.host_border_blocks.data(), border_block_count)
    );
    if (!received.has_value()) {
      return std::unexpected(ToPressureFailure(received.error(), std::uint64_t{border_block_count} * kBlockIndexBytes));
    }
  }
  const grid::CellBlockIndex* const border = state.host_border_blocks.data();
  grid::CellBlockIndex* const piece_map = state.host_piece_map.data();
  std::uint32_t loaded_block = 0;
  std::uint32_t border_index = 0;
  while (border_index < border_block_count && border[border_index].value < range.first_block) {
    piece_map[loaded_block++] = border[border_index++];
  }
  for (std::uint32_t block_in_range = 0; block_in_range < range.block_count; ++block_in_range) {
    piece_map[loaded_block++] = {.value = range.first_block + block_in_range};
  }
  while (border_index < border_block_count) {
    piece_map[loaded_block++] = border[border_index++];
  }
  return {};
}

}  // namespace

std::expected<void, PressureFailure>
LoadSolveBatch(const std::atomic<bool>* cancel_requested, std::uint32_t batch, SolveBatches& batches) {
  SolveBatches::State& state = SolveBatchesAccess::state(batches);
  // The seam of the tests runs first, so a callback that sets the flag is seen by this very load.
  if (const BatchLoadCallback& callback = FindBatchLoadCallback(); callback.on_load != nullptr) {
    callback.on_load(callback.context, state.copy_report.batch_loads + 1);
  }
  if (cancel_requested != nullptr && cancel_requested->load(std::memory_order_relaxed)) {
    return std::unexpected(PressureFailure{.error = PressureError::kCancelled});
  }
  // Drop the batch loaded before: from here on, a failure leaves no batch loaded. The buffers go back for the build.
  state.loaded_batch = grid::kNoIndex;
  if (state.loaded_piece.has_value()) {
    state.loaded_buffers.emplace(grid::TakeBuffers(std::move(*state.loaded_piece)));
    state.loaded_piece.reset();
  }
  if (batch >= state.batch_count || state.bound_grid == nullptr) {
    return std::unexpected(PressureFailure{.error = PressureError::kBadInput});
  }
  const grid::StaggeredGrid& whole_grid = *state.bound_grid;
  if (whole_grid.version().value != state.bound_grid_version.value) {
    return std::unexpected(PressureFailure{.error = PressureError::kWrongGridVersion});
  }
  if (!state.loaded_buffers.has_value()) {
    return std::unexpected(PressureFailure{.error = PressureError::kInternalFault});
  }
  const grid::CellBlockRange range = state.ranges.data()[batch];
  // The stacked border again, as the cut found it; the last width's list is in the second buffer after an odd number
  // of widths and in the first after an even number (CountLoadedBlocks swaps the two after each width).
  const std::expected<std::uint32_t, PressureFailure> blocks_needed = CountLoadedBlocks(
      whole_grid,
      range,
      state.stacked_widths,
      state.max_loaded_blocks,
      false,
      state.search_buffers,
      state.first_border_buffer,
      state.second_border_buffer
  );
  if (!blocks_needed.has_value()) {
    return std::unexpected(blocks_needed.error());
  }
  if (*blocks_needed > state.max_loaded_blocks) {
    return std::unexpected(
        PressureFailure{
            .error = PressureError::kInternalFault,
            .magnitude = static_cast<double>(*blocks_needed),
            .limit = static_cast<double>(state.max_loaded_blocks),
        }
    );
  }
  const std::uint32_t border_block_count = *blocks_needed - range.block_count;
  const bool is_border_in_second_buffer = state.stacked_widths.size() % 2 == 1;
  const Buffer<grid::CellBlockIndex>& border_blocks =
      is_border_in_second_buffer ? state.second_border_buffer : state.first_border_buffer;
  std::expected<grid::GridPiece, grid::GridFailure> piece =
      grid::BuildGridPiece(whole_grid, range, border_blocks, border_block_count, *state.loaded_buffers);
  if (!piece.has_value()) {
    return std::unexpected(ToPressureFailure(piece.error()));
  }
  state.loaded_piece.emplace(std::move(*piece));
  if (state.run_on == RunOn::kGpu) {
    // The piece stays loaded here, so the next load takes its buffers back; the batch is not loaded until it succeeds.
    const std::expected<void, PressureFailure> mapped =
        ReadHostPieceMap(state, border_blocks, border_block_count, range);
    if (!mapped.has_value()) {
      return std::unexpected(mapped.error());
    }
  }
  state.loaded_batch = batch;
  ++state.copy_report.batch_loads;
  if (batch == 0) {
    ++state.copy_report.sweep_count;
  }
  // The border list is read back at every load: 4 bytes per border block.
  state.copy_report.bytes_from_processor += std::uint64_t{border_block_count} * kBlockIndexBytes;
  return {};
}

namespace {

// A whole array on the run's processor gathered into the loaded array by one GPU function through the piece map: no
// byte crosses, so the bytes are counted as within the processor. `value_count` is the loaded blocks' values.
// Requires: `whole` and `loaded` are on the batches' GPU and the checks of the copy are done.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: processors, arrays and counts, each named for what it is.
template <BufferValue Value>
std::expected<void, PressureFailure> GatherWholeOnProcessor(
    SolveBatches::State& state,
    const Buffer<Value>& whole,
    std::uint32_t values_per_block,
    std::size_t value_count,
    Buffer<Value>& loaded
) {
#if defined(FLUIDITY_HAS_GPU)
  // NOLINTNEXTLINE(bugprone-unchecked-optional-access): a loaded batch has its piece, the caller checked.
  const grid::GridPiece& piece = *state.loaded_piece;
  const std::uint32_t loaded_block_count = piece.grid().counts().cell_blocks;
  const Buffer<grid::CellBlockIndex>& piece_map = piece.block_in_whole_grid_buffer();
  const std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
  const RunOnCallStatus gathered = GatherBlocksIntoPieceOnGpu(
      reinterpret_cast<const std::uint8_t*>(whole.data()),
      ToBlockIndexValues(std::span<const grid::CellBlockIndex>(piece_map.data(), piece_map.size())),
      loaded_block_count,
      values_per_block,
      sizeof(Value),
      reinterpret_cast<std::uint8_t*>(loaded.data())
  );
  if (gathered != RunOnCallStatus::kDone) {
    return std::unexpected(ToPressureFailure(ToBufferError(gathered), value_count * sizeof(Value)));
  }
  state.copy_report.copy_elapsed_seconds += ComputeSecondsSince(start);
  state.copy_report.bytes_within_processor += std::uint64_t{value_count} * sizeof(Value);
  return {};
#else
  // Without GPU code CheckCanRunOn never accepts the GPU, so no batches of a GPU run exist.
  static_cast<void>(state);
  static_cast<void>(whole);
  static_cast<void>(values_per_block);
  static_cast<void>(value_count);
  static_cast<void>(loaded);
  return std::unexpected(PressureFailure{.error = PressureError::kRunOnCallFailed});
#endif
}
// NOLINTEND(bugprone-easily-swappable-parameters)

}  // namespace

template <BufferValue Value>
std::expected<void, PressureFailure> WriteBatchValues(
    const Buffer<Value>& whole,
    std::uint32_t values_per_block,
    SolveBatches& batches,
    Buffer<Value>& loaded
) {
  SolveBatches::State& state = SolveBatchesAccess::state(batches);
  if (const std::optional<PressureFailure> context = CheckCopyContext(state, whole.run_on(), loaded.run_on());
      context.has_value()) {
    return std::unexpected(*context);
  }
  // No batch loaded comes before any read of the bound grid, which is null before the first cut and after a failed
  // ApplySolveBatches (that also drops the loaded batch).
  if (!state.loaded_piece.has_value() || state.loaded_batch == grid::kNoIndex) {
    return std::unexpected(PressureFailure{.error = PressureError::kBadInput});
  }
  const bool is_aliased = whole.data() == loaded.data() && whole.size() > 0;
  if (!IsValuesPerBlockKnown(values_per_block) || is_aliased) {
    return std::unexpected(PressureFailure{.error = PressureError::kBadInput});
  }
  const std::uint64_t whole_values_needed = std::uint64_t{state.bound_grid->counts().cell_blocks} * values_per_block;
  if (whole.size() < whole_values_needed) {
    return std::unexpected(ToBadInput(whole_values_needed, whole.size()));
  }
  const std::uint64_t loaded_values_needed = std::uint64_t{state.max_loaded_blocks} * values_per_block;
  if (loaded.size() < loaded_values_needed) {
    return std::unexpected(ToBadInput(loaded_values_needed, loaded.size()));
  }
  const grid::GridPiece& piece = *state.loaded_piece;
  const std::uint32_t loaded_block_count = piece.grid().counts().cell_blocks;
  const std::size_t value_count = std::size_t{loaded_block_count} * values_per_block;
  if (whole.run_on() != RunOn::kCpu) {
    return GatherWholeOnProcessor(state, whole, values_per_block, value_count, loaded);
  }
  // 240 values of up to kMostBytesOfStreamedValue (80) bytes or 64 values of up to kMostBytesOfCellArrayValue (300)
  // bytes of a block fit; a value count that does not, such as 240 values of a type above 80 bytes, is turned down
  // before the copy.
  if (value_count * sizeof(Value) > state.copy_buffer.size()) {
    return std::unexpected(ToBadInput(value_count * sizeof(Value), state.copy_buffer.size()));
  }
  auto* copy_buffer_values = ToCopyBufferValues<Value>(state);

  // A whole array in CPU memory crosses as the loaded blocks only: gathered into the copy buffer through the CPU copy
  // of the piece map, then sent as one slice.
  const std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
  CopyLoadedValues(whole.data(), FindHostPieceMap(state), loaded_block_count, values_per_block, copy_buffer_values);
  // One slice from the first loaded value: the loaded blocks are the first loaded_block_count blocks of `loaded`.
  const std::expected<void, BufferError> sent =
      WriteBuffer<Value>(std::span<const Value>(copy_buffer_values, value_count), loaded, 0);
  if (!sent.has_value()) {
    return std::unexpected(ToPressureFailure(sent.error(), value_count * sizeof(Value)));
  }
  state.copy_report.copy_elapsed_seconds += ComputeSecondsSince(start);
  state.copy_report.bytes_to_processor += std::uint64_t{value_count} * sizeof(Value);
  return {};
}

template <BufferValue Value>
std::expected<void, PressureFailure> ReadBatchValues(
    const Buffer<Value>& loaded,
    std::uint32_t values_per_block,
    SolveBatches& batches,
    Buffer<Value>& whole
) {
  SolveBatches::State& state = SolveBatchesAccess::state(batches);
  if (const std::optional<PressureFailure> context = CheckCopyContext(state, whole.run_on(), loaded.run_on());
      context.has_value()) {
    return std::unexpected(*context);
  }
  if (!state.loaded_piece.has_value() || state.loaded_batch == grid::kNoIndex) {
    return std::unexpected(PressureFailure{.error = PressureError::kBadInput});
  }
  const bool is_aliased = whole.data() == loaded.data() && whole.size() > 0;
  if (!IsValuesPerBlockKnown(values_per_block) || is_aliased) {
    return std::unexpected(PressureFailure{.error = PressureError::kBadInput});
  }
  const std::uint64_t whole_values_needed = std::uint64_t{state.bound_grid->counts().cell_blocks} * values_per_block;
  if (whole.size() < whole_values_needed) {
    return std::unexpected(ToBadInput(whole_values_needed, whole.size()));
  }
  const std::uint64_t loaded_values_needed = std::uint64_t{state.max_loaded_blocks} * values_per_block;
  if (loaded.size() < loaded_values_needed) {
    return std::unexpected(ToBadInput(loaded_values_needed, loaded.size()));
  }
  const grid::GridPiece& piece = *state.loaded_piece;
  // In a GPU run the host piece map is built on this very assumption (ReadHostPieceMap), so this assert is then a
  // tautology; the GPU test that compares the piece map on the GPU with the CPU's covers the real risk.
  assert(IsRangeOneRunInBothGrids(piece, FindHostPieceMap(state)) && "the range is one run of both grids");
  const grid::CellBlockRange range_in_piece = piece.range();
  const grid::CellBlockRange range_in_whole_grid = piece.range_in_whole_grid();
  const std::size_t value_count = std::size_t{range_in_piece.block_count} * values_per_block;
  const std::size_t first_loaded_value = std::size_t{range_in_piece.first_block} * values_per_block;
  const std::size_t first_whole_value = std::size_t{range_in_whole_grid.first_block} * values_per_block;

  const std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
  if (whole.run_on() != RunOn::kCpu) {
    // A whole array on the run's processor takes the range's slice from the loaded array without leaving it.
    const std::expected<void, BufferError> copied =
        CopyBuffer<Value>(loaded, first_loaded_value, value_count, whole, first_whole_value);
    if (!copied.has_value()) {
      return std::unexpected(ToPressureFailure(copied.error(), value_count * sizeof(Value)));
    }
    state.copy_report.copy_elapsed_seconds += ComputeSecondsSince(start);
    state.copy_report.bytes_within_processor += std::uint64_t{value_count} * sizeof(Value);
    return {};
  }
  const std::expected<void, BufferError> received =
      ReadBuffer<Value>(loaded, first_loaded_value, std::span<Value>(whole.data() + first_whole_value, value_count));
  if (!received.has_value()) {
    return std::unexpected(ToPressureFailure(received.error(), value_count * sizeof(Value)));
  }
  state.copy_report.copy_elapsed_seconds += ComputeSecondsSince(start);
  state.copy_report.bytes_from_processor += std::uint64_t{value_count} * sizeof(Value);
  return {};
}

namespace {

// The check that WriteBatchGroups and ReadBatchGroups share: each loaded block's items lie inside the whole array
// (begin <= end <= whole_item_count over every loaded block), so a gather or a slice never leaves it. kBadInput with
// magnitude the end and limit the whole array's size.
// Requires: a batch is loaded; whole_begins holds an entry for each whole block and the one after.
std::optional<PressureFailure> CheckWholeBeginsOverLoadedBlocks(
    const SolveBatches::State& state,
    const std::uint32_t* whole_begins,
    std::size_t whole_item_count
) {
  // NOLINTNEXTLINE(bugprone-unchecked-optional-access): a loaded batch has its piece, the caller checked.
  const std::uint32_t loaded_block_count = state.loaded_piece->grid().counts().cell_blocks;
  const std::uint32_t* const block_in_whole_grid = FindHostPieceMap(state);
  for (std::uint32_t loaded_block = 0; loaded_block < loaded_block_count; ++loaded_block) {
    const std::uint32_t begin = whole_begins[block_in_whole_grid[loaded_block]];
    const std::uint32_t end = whole_begins[block_in_whole_grid[loaded_block] + 1];
    if (begin > end || end > whole_item_count) {
      return ToBadInput(end, whole_item_count);
    }
  }
  return std::nullopt;
}

}  // namespace

template <BufferValue Value>
std::expected<std::uint32_t, PressureFailure> WriteBatchGroups(
    const Buffer<Value>& whole,
    const Buffer<std::uint32_t>& whole_begin_of_block,
    SolveBatches& batches,
    Buffer<Value>& loaded,
    Buffer<std::uint32_t>& loaded_begin_of_block
) {
  SolveBatches::State& state = SolveBatchesAccess::state(batches);
  if (const std::optional<PressureFailure> context = CheckGroupCopyContext(
          state,
          whole.run_on(),
          whole_begin_of_block.run_on(),
          loaded.run_on(),
          loaded_begin_of_block.run_on()
      );
      context.has_value()) {
    return std::unexpected(*context);
  }
  if (!state.loaded_piece.has_value() || state.loaded_batch == grid::kNoIndex) {
    return std::unexpected(PressureFailure{.error = PressureError::kBadInput});
  }
  if (whole.data() == loaded.data() && whole.size() > 0) {
    return std::unexpected(PressureFailure{.error = PressureError::kBadInput});
  }
  const grid::GridPiece& piece = *state.loaded_piece;
  const std::uint32_t loaded_block_count = piece.grid().counts().cell_blocks;
  const std::uint64_t whole_offsets_needed = std::uint64_t{state.bound_grid->counts().cell_blocks} + 1;
  if (whole_begin_of_block.size() < whole_offsets_needed) {
    return std::unexpected(ToBadInput(whole_offsets_needed, whole_begin_of_block.size()));
  }
  const std::uint64_t loaded_offsets_needed = std::uint64_t{loaded_block_count} + 1;
  if (loaded_begin_of_block.size() < loaded_offsets_needed) {
    return std::unexpected(ToBadInput(loaded_offsets_needed, loaded_begin_of_block.size()));
  }
  // Each loaded block's items lie inside the whole array: begin <= end <= size, so a gather never reads beyond it.
  const std::uint32_t* const block_in_whole_grid = FindHostPieceMap(state);
  const std::uint32_t* const whole_begins = whole_begin_of_block.data();
  if (const std::optional<PressureFailure> inside = CheckWholeBeginsOverLoadedBlocks(state, whole_begins, whole.size());
      inside.has_value()) {
    return std::unexpected(*inside);
  }
  const std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
  // The loaded begin offsets are written where the CPU can reach them: in a CPU run in the loaded array itself, in a
  // GPU run in the CPU copy, which is sent with the items.
  const bool is_run_on_gpu = state.run_on == RunOn::kGpu;
  std::uint32_t* const loaded_begins = is_run_on_gpu ? state.host_begin_offsets.data() : loaded_begin_of_block.data();
  const std::uint64_t item_count =
      ApplyLoadedBeginOffsets(whole_begins, block_in_whole_grid, loaded_block_count, loaded_begins);
  if (item_count > loaded.size()) {
    return std::unexpected(ToBadInput(item_count, loaded.size()));
  }
  const std::uint64_t item_bytes = item_count * sizeof(Value);
  if (item_bytes > state.copy_buffer.size()) {
    return std::unexpected(ToBadInput(item_bytes, state.copy_buffer.size()));
  }
  auto* copy_buffer_values = ToCopyBufferValues<Value>(state);
  CopyLoadedItems(
      whole.data(),
      whole_begins,
      block_in_whole_grid,
      loaded_block_count,
      loaded_begins,
      copy_buffer_values
  );
  const std::expected<void, BufferError> sent =
      WriteBuffer<Value>(std::span<const Value>(copy_buffer_values, item_count), loaded, 0);
  if (!sent.has_value()) {
    return std::unexpected(ToPressureFailure(sent.error(), item_bytes));
  }
  if (is_run_on_gpu) {
    const std::expected<void, BufferError> sent_begins = WriteBuffer<std::uint32_t>(
        std::span<const std::uint32_t>(loaded_begins, loaded_offsets_needed),
        loaded_begin_of_block,
        0
    );
    if (!sent_begins.has_value()) {
      return std::unexpected(ToPressureFailure(sent_begins.error(), loaded_offsets_needed * sizeof(std::uint32_t)));
    }
  }
  state.copy_report.copy_elapsed_seconds += ComputeSecondsSince(start);
  state.copy_report.bytes_to_processor += item_bytes + (loaded_offsets_needed * sizeof(std::uint32_t));
  return static_cast<std::uint32_t>(item_count);
}

namespace {

// Fills State::host_begin_offsets with the loaded begin offsets of the loaded batch, from the whole begin offsets
// through the host piece map (ApplyLoadedBeginOffsets), for a GPU run. Fails nothing: the loaded items fit the loaded
// array because the same load's WriteBatchGroups wrote them from these whole begins.
// Requires: a batch is loaded; whole_begins hold an entry for each whole block and the one after and do not decrease
// over the loaded blocks (CheckWholeBeginsOverLoadedBlocks).
void FillHostLoadedBegins(SolveBatches::State& state, const std::uint32_t* whole_begins) {
  // NOLINTNEXTLINE(bugprone-unchecked-optional-access): a loaded batch has its piece, the caller checked.
  const std::uint32_t loaded_block_count = state.loaded_piece->grid().counts().cell_blocks;
  ApplyLoadedBeginOffsets(whole_begins, FindHostPieceMap(state), loaded_block_count, state.host_begin_offsets.data());
}

}  // namespace

template <BufferValue Value>
std::expected<void, PressureFailure> ReadBatchGroups(
    const Buffer<Value>& loaded,
    const Buffer<std::uint32_t>& loaded_begin_of_block,
    SolveBatches& batches,
    Buffer<Value>& whole,
    const Buffer<std::uint32_t>& whole_begin_of_block
) {
  SolveBatches::State& state = SolveBatchesAccess::state(batches);
  if (const std::optional<PressureFailure> context = CheckGroupCopyContext(
          state,
          whole.run_on(),
          whole_begin_of_block.run_on(),
          loaded.run_on(),
          loaded_begin_of_block.run_on()
      );
      context.has_value()) {
    return std::unexpected(*context);
  }
  if (!state.loaded_piece.has_value() || state.loaded_batch == grid::kNoIndex) {
    return std::unexpected(PressureFailure{.error = PressureError::kBadInput});
  }
  if (whole.data() == loaded.data() && whole.size() > 0) {
    return std::unexpected(PressureFailure{.error = PressureError::kBadInput});
  }
  const grid::GridPiece& piece = *state.loaded_piece;
  // In a GPU run the host piece map is built on this very assumption (ReadHostPieceMap), so this assert is then a
  // tautology; the GPU test that compares the piece map on the GPU with the CPU's covers the real risk.
  assert(IsRangeOneRunInBothGrids(piece, FindHostPieceMap(state)) && "the range is one run of both grids");
  const std::uint64_t whole_offsets_needed = std::uint64_t{state.bound_grid->counts().cell_blocks} + 1;
  if (whole_begin_of_block.size() < whole_offsets_needed) {
    return std::unexpected(ToBadInput(whole_offsets_needed, whole_begin_of_block.size()));
  }
  const std::uint64_t loaded_offsets_needed = std::uint64_t{piece.grid().counts().cell_blocks} + 1;
  if (loaded_begin_of_block.size() < loaded_offsets_needed) {
    return std::unexpected(ToBadInput(loaded_offsets_needed, loaded_begin_of_block.size()));
  }
  // Items never move between blocks: every range block has as many items in the whole array as in the loaded one,
  // and the offsets do not decrease, so the range's items are one slice of each array of the same length.
  const grid::CellBlockRange range_in_piece = piece.range();
  const grid::CellBlockRange range_in_whole_grid = piece.range_in_whole_grid();
  // The whole begins over every loaded block are checked as WriteBatchGroups does, before either form reads them, so
  // both forms fail alike with the same magnitude.
  const std::uint32_t* const whole_begins = whole_begin_of_block.data();
  if (const std::optional<PressureFailure> inside = CheckWholeBeginsOverLoadedBlocks(state, whole_begins, whole.size());
      inside.has_value()) {
    return std::unexpected(*inside);
  }
  // The loaded begin offsets, where the CPU can read them: in a CPU run the loaded array itself, in a GPU run the
  // CPU copy, built from the whole begins through the host piece map (so no begin offset crosses back, and both forms
  // count the same bytes). Precondition: the whole begins are the ones the same load's WriteBatchGroups used, so the
  // loaded items fit the loaded array and the GPU form has no item count failure of its own.
  const bool is_run_on_gpu = state.run_on == RunOn::kGpu;
  if (is_run_on_gpu) {
    FillHostLoadedBegins(state, whole_begins);
  }
  const std::uint32_t* const loaded_begins =
      is_run_on_gpu ? state.host_begin_offsets.data() : loaded_begin_of_block.data();
  for (std::uint32_t block_in_range = 0; block_in_range < range_in_piece.block_count; ++block_in_range) {
    const std::uint32_t loaded_block = range_in_piece.first_block + block_in_range;
    const std::uint32_t whole_block = range_in_whole_grid.first_block + block_in_range;
    const bool are_offsets_ascending = loaded_begins[loaded_block] <= loaded_begins[loaded_block + 1]
        && whole_begins[whole_block] <= whole_begins[whole_block + 1];
    const bool is_item_count_equal = loaded_begins[loaded_block + 1] - loaded_begins[loaded_block]
        == whole_begins[whole_block + 1] - whole_begins[whole_block];
    if (!are_offsets_ascending || !is_item_count_equal) {
      return std::unexpected(PressureFailure{.error = PressureError::kBadInput});
    }
  }
  const std::size_t first_loaded_item = loaded_begins[range_in_piece.first_block];
  const std::size_t first_whole_item = whole_begins[range_in_whole_grid.first_block];
  const std::size_t item_count =
      loaded_begins[range_in_piece.first_block + range_in_piece.block_count] - first_loaded_item;
  if (first_loaded_item + item_count > loaded.size()) {
    return std::unexpected(ToBadInput(first_loaded_item + item_count, loaded.size()));
  }
  if (first_whole_item + item_count > whole.size()) {
    return std::unexpected(ToBadInput(first_whole_item + item_count, whole.size()));
  }

  const std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
  const std::expected<void, BufferError> received =
      ReadBuffer<Value>(loaded, first_loaded_item, std::span<Value>(whole.data() + first_whole_item, item_count));
  if (!received.has_value()) {
    return std::unexpected(ToPressureFailure(received.error(), item_count * sizeof(Value)));
  }
  state.copy_report.copy_elapsed_seconds += ComputeSecondsSince(start);
  state.copy_report.bytes_from_processor += std::uint64_t{item_count} * sizeof(Value);
  return {};
}

const SolveCopyReport& ReadSolveCopyReport(const SolveBatches& batches) {
  assert(batches.state_ != nullptr && "the batches are not moved-from");
  return batches.state_->copy_report;
}

void ResetSolveCopyReport(SolveBatches& batches) {
  SolveBatchesAccess::state(batches).copy_report = SolveCopyReport{};
}

// NOLINTNEXTLINE(bugprone-easily-swappable-parameters): bytes and seconds of one copy.
void ApplyBytesFromProcessor(SolveBatches& batches, std::uint64_t bytes, double seconds) {
  SolveCopyReport& report = SolveBatchesAccess::state(batches).copy_report;
  report.bytes_from_processor += bytes;
  report.copy_elapsed_seconds += seconds;
}

// The instantiations of the four copies, each for a value that fits the copy buffer bound of 80 bytes. The header lists
// them; a later task that streams another type adds a line.
#define FLUIDITY_INSTANTIATE_BATCH_COPIES(Value) \
  static_assert(sizeof(Value) <= kMostBytesOfStreamedValue, "the copy buffer holds values of at most 80 bytes"); \
  template std::expected<void, PressureFailure> \
  WriteBatchValues<Value>(const Buffer<Value>&, std::uint32_t, SolveBatches&, Buffer<Value>&); \
  template std::expected<void, PressureFailure> \
  ReadBatchValues<Value>(const Buffer<Value>&, std::uint32_t, SolveBatches&, Buffer<Value>&); \
  template std::expected<std::uint32_t, PressureFailure> WriteBatchGroups<Value>( \
      const Buffer<Value>&, \
      const Buffer<std::uint32_t>&, \
      SolveBatches&, \
      Buffer<Value>&, \
      Buffer<std::uint32_t>& \
  ); \
  template std::expected<void, PressureFailure> ReadBatchGroups<Value>( \
      const Buffer<Value>&, \
      const Buffer<std::uint32_t>&, \
      SolveBatches&, \
      Buffer<Value>&, \
      const Buffer<std::uint32_t>& \
  )

FLUIDITY_INSTANTIATE_BATCH_COPIES(double);
FLUIDITY_INSTANTIATE_BATCH_COPIES(std::uint8_t);
FLUIDITY_INSTANTIATE_BATCH_COPIES(std::uint32_t);
FLUIDITY_INSTANTIATE_BATCH_COPIES(CellEquation);
FLUIDITY_INSTANTIATE_BATCH_COPIES(MaterialBoundary);
FLUIDITY_INSTANTIATE_BATCH_COPIES(BlockingMaterialFace);
FLUIDITY_INSTANTIATE_BATCH_COPIES(CellLiquidMoments);
FLUIDITY_INSTANTIATE_BATCH_COPIES(CellGeometry);
FLUIDITY_INSTANTIATE_BATCH_COPIES(CellConnection);

#undef FLUIDITY_INSTANTIATE_BATCH_COPIES

}  // namespace fluidity::pressure
