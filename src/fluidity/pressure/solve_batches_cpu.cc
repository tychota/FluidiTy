#include <algorithm>
#include <cassert>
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
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/pressure/failure_mapping.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/solve_batches.h"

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

// Bytes of one item of each array: a block index, and a range (first block and block count).
inline constexpr std::uint32_t kBlockIndexBytes = sizeof(grid::CellBlockIndex);
inline constexpr std::uint32_t kRangeBytes = sizeof(grid::CellBlockRange);
static_assert(kBlockIndexBytes == 4, "a block index is 4 bytes, as the plan counts it");
static_assert(kRangeBytes == 8, "a range is 8 bytes, as the plan counts it");

// The most bytes of one value of a streamed array, and the face places of a block: the copy buffer gathers the
// values of every loaded block of the largest array, the face places, at the most bytes a value takes.
inline constexpr std::uint64_t kMostBytesOfStreamedValue = 64;
inline constexpr std::uint64_t kCopyBytesPerLoadedBlock =
    static_cast<std::uint64_t>(grid::kFacePlacesPerBlock) * kMostBytesOfStreamedValue;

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
  std::optional<grid::GridBuffers> loaded_buffers;  // Room for max_loaded_blocks blocks.
  std::optional<OrderBuffers> order_buffers;  // For the build of the loaded piece, at max_loaded_blocks items.
  grid::BorderSearchBuffers search_buffers;  // For grids of up to max_cell_blocks blocks.
  Buffer<grid::CellBlockIndex> first_border_buffer;  // max_loaded_blocks entries on run_on, used in turn with the next.
  Buffer<grid::CellBlockIndex> second_border_buffer;
  Buffer<grid::CellBlockIndex> piece_map_copy;  // max_loaded_blocks entries on run_on.
  Buffer<grid::CellBlockRange> ranges;  // max_cell_blocks entries in CPU memory; the first batch_count are the cut.
  Buffer<std::uint8_t> copy_buffer;  // ComputeCopyBufferBytes(max_loaded_blocks) bytes in CPU memory.
  std::uint32_t batch_count = 0;
  std::uint32_t blocks_per_range = 0;  // The n of the cut; 0 when bound to none.
  grid::GridVersion bound_grid_version{.value = 0};  // 0 when bound to none.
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
  return estimate;
}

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
  return SolveBatches(std::move(state));
}

std::expected<void, PressureFailure> ApplySolveBatches(const grid::StaggeredGrid& grid, SolveBatches& batches) {
  assert(batches.state_ != nullptr && "the batches are not moved-from");
  SolveBatches::State& state = *batches.state_;
  state.batch_count = 0;
  state.blocks_per_range = 0;
  state.bound_grid_version = {.value = 0};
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

}  // namespace fluidity::pressure
