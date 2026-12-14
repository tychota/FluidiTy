#include "fluidity/pressure/solve_batches.h"

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include "fluidity/base/buffer.h"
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
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

// The estimate and the build: 64 blocks of room and a loaded piece of 16.
constexpr std::uint32_t kBlockCount = 64;
constexpr std::uint32_t kLoadedBlocks = 16;
// The cuts: a column of 5 blocks, one in each layer, so that a cut costs a few border searches (the debug build runs
// one place at a time). On this column a range of one block has a border of the block below and the block above, so
// it loads at most 3 blocks at one width and at most 5 at two (the border of those three is two more). These are
// stated by hand, and the fit of every range is checked against the reference on 100 random grids in
// tests/pressure/batch_cut_on_random_grids.test.cc.
constexpr std::uint32_t kColumnBlockCount = 5;
constexpr std::uint32_t kBlocksInLayer = 1;
constexpr std::uint32_t kColumnLoadedBlocks = 3;
constexpr std::uint32_t kMostLoadedByOneBlockAtOneWidth = 3;
constexpr std::uint32_t kMostLoadedByOneBlockAtTwoWidths = 5;

constexpr std::array kOneWidth = {grid::BorderWidth::kTouchingCells};
constexpr std::array kTwoWidths = {grid::BorderWidth::kTouchingCells, grid::BorderWidth::kTouchingCells};

// A column of `block_count` blocks, one in each layer.
grid::TestGrid BuildColumn(std::uint32_t block_count) {
  std::expected<grid::TestGrid, grid::GridFailure> column =
      BuildTallBoxGrid(RunOn::kCpu, 0.1, {.x = 4, .y = 4, .z = static_cast<std::int32_t>(4 * block_count)});
  EXPECT_TRUE(column.has_value());
  return std::move(*column);
}

// The bytes of one CPU run memory that holds the whole estimate: both kinds of memory, summed.
std::size_t ComputeBothKindsBytes(const std::vector<MemoryEstimateEntry>& estimate) {
  const MemoryCounts no_counts{};
  return ComputeRunMemoryBytes(estimate, no_counts, MemoryWhere::kRunOn)
      + ComputeRunMemoryBytes(estimate, no_counts, MemoryWhere::kCpu);
}

// A CPU run memory of exactly the estimate of batches of these rooms, less `short_bytes`.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: two room sizes and a byte count; the names say which is which.
RunMemory
BuildRunMemoryOfEstimate(std::uint32_t max_cell_blocks, std::uint32_t max_loaded_blocks, std::size_t short_bytes) {
  const std::vector<MemoryEstimateEntry> estimate =
      BuildSolveBatchesMemoryEstimate(RunOn::kCpu, max_cell_blocks, max_loaded_blocks);
  std::expected<RunMemory, BufferError> run_memory =
      BuildRunMemory(RunOn::kCpu, ComputeBothKindsBytes(estimate) - short_bytes);
  EXPECT_TRUE(run_memory.has_value());
  return std::move(*run_memory);
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// Batches built into a run memory of exactly their estimate, which they borrow.
struct HeldBatches {
  explicit HeldBatches(RunMemory moved_run_memory) : run_memory(std::move(moved_run_memory)) {
  }
  RunMemory run_memory;
  std::unique_ptr<SolveBatches> batches;
};

std::unique_ptr<HeldBatches> BuildHeldBatches(
    std::uint32_t max_cell_blocks,
    std::uint32_t max_loaded_blocks,
    std::span<const grid::BorderWidth> widths
) {
  auto held = std::make_unique<HeldBatches>(BuildRunMemoryOfEstimate(max_cell_blocks, max_loaded_blocks, 0));
  std::expected<SolveBatches, PressureFailure> built =
      BuildSolveBatches(RunOn::kCpu, max_cell_blocks, max_loaded_blocks, widths, held->run_memory, held->run_memory);
  EXPECT_TRUE(built.has_value());
  held->batches = std::make_unique<SolveBatches>(std::move(*built));
  return held;
}

// Checks that the ranges of `batches` are in order and cover each block of the grid once.
void CheckRangesCover(const grid::StaggeredGrid& staggered_grid, const SolveBatches& batches) {
  std::uint32_t next_block = 0;
  for (std::uint32_t batch = 0; batch < batches.batch_count(); ++batch) {
    const grid::CellBlockRange range = batches.range(batch);
    EXPECT_EQ(range.first_block, next_block);
    next_block += range.block_count;
  }
  EXPECT_EQ(next_block, staggered_grid.counts().cell_blocks);
}

// Checks that the ranges of `batches` are those of grid::BuildRanges at the n the batches report.
void CheckRangesAreBuildRanges(const grid::StaggeredGrid& staggered_grid, const SolveBatches& batches) {
  const auto expected = grid::BuildRanges(staggered_grid, batches.blocks_per_range());
  ASSERT_TRUE(expected.has_value());
  ASSERT_EQ(expected->size(), batches.batch_count());
  for (std::uint32_t batch = 0; batch < batches.batch_count(); ++batch) {
    EXPECT_EQ(batches.range(batch).first_block, (*expected)[batch].first_block);
    EXPECT_EQ(batches.range(batch).block_count, (*expected)[batch].block_count);
  }
}

// Cuts the column for `widths` into a loaded piece of `loaded_blocks`, the most that a range of one block loads, and
// checks the cut covers the column and is that of grid::BuildRanges at the n it reports. The fit of each range is
// left to the random grids' functional test.
void CheckColumnCut(std::span<const grid::BorderWidth> widths, std::uint32_t loaded_blocks) {
  const grid::TestGrid column = BuildColumn(kColumnBlockCount);
  const std::unique_ptr<HeldBatches> held = BuildHeldBatches(kColumnBlockCount, loaded_blocks, widths);
  ASSERT_TRUE(ApplySolveBatches(column.grid, *held->batches).has_value());
  CheckRangesCover(column.grid, *held->batches);
  EXPECT_EQ(held->batches->bound_grid_version().value, column.grid.version().value);
  CheckRangesAreBuildRanges(column.grid, *held->batches);
}

TEST(ApplySolveBatches, OneLayerDoesNotFit_IsRunOnCallFailed) {
  const grid::TestGrid column = BuildColumn(kColumnBlockCount);
  const std::unique_ptr<HeldBatches> held = BuildHeldBatches(kColumnBlockCount, kBlocksInLayer, kOneWidth);
  const std::expected<void, PressureFailure> applied = ApplySolveBatches(column.grid, *held->batches);
  ASSERT_FALSE(applied.has_value());
  EXPECT_EQ(applied.error().error, PressureError::kRunOnCallFailed);
  EXPECT_EQ(applied.error().magnitude, static_cast<double>(kMostLoadedByOneBlockAtOneWidth));
  EXPECT_EQ(applied.error().limit, static_cast<double>(kBlocksInLayer));
  EXPECT_GT(applied.error().magnitude, applied.error().limit);
  EXPECT_EQ(held->batches->batch_count(), 0U);
  EXPECT_EQ(held->batches->bound_grid_version().value, 0U);
}

TEST(ApplySolveBatches, FailureUnbindsBatchesThatWereBound) {
  // A column of 3 blocks: the whole column is one range that loads its 3 blocks (one width), so a loaded piece of 3
  // fits at once; a loaded piece of 1 does not, since one block loads 2.
  constexpr std::uint32_t kSmallColumnBlockCount = 3;
  const grid::TestGrid column = BuildColumn(kSmallColumnBlockCount);
  const std::unique_ptr<HeldBatches> held = BuildHeldBatches(kSmallColumnBlockCount, kSmallColumnBlockCount, kOneWidth);
  ASSERT_TRUE(ApplySolveBatches(column.grid, *held->batches).has_value());
  EXPECT_EQ(held->batches->batch_count(), 1U);
  EXPECT_EQ(held->batches->bound_grid_version().value, column.grid.version().value);
  const std::unique_ptr<HeldBatches> small = BuildHeldBatches(kSmallColumnBlockCount, kBlocksInLayer, kOneWidth);
  ASSERT_FALSE(ApplySolveBatches(column.grid, *small->batches).has_value());
  EXPECT_EQ(small->batches->batch_count(), 0U);
  EXPECT_EQ(small->batches->bound_grid_version().value, 0U);
}

TEST(ApplySolveBatches, OneWidth_RangesCoverEveryBlockOnceAndAreBuildRanges) {
  CheckColumnCut(kOneWidth, kMostLoadedByOneBlockAtOneWidth);
}

TEST(ApplySolveBatches, TwoWidths_RangesCoverEveryBlockOnceAndAreBuildRanges) {
  CheckColumnCut(kTwoWidths, kMostLoadedByOneBlockAtTwoWidths);
}

// The ranges of `batches` as first block and block count, in order.
std::vector<grid::CellBlockRange> FindRangesOf(const SolveBatches& batches) {
  std::vector<grid::CellBlockRange> ranges;
  ranges.reserve(batches.batch_count());
  for (std::uint32_t batch = 0; batch < batches.batch_count(); ++batch) {
    ranges.push_back(batches.range(batch));
  }
  return ranges;
}

// Says whether two cuts have the same ranges, each with its first block and block count.
bool ComputeIsSameCut(std::span<const grid::CellBlockRange> first, std::span<const grid::CellBlockRange> second) {
  if (first.size() != second.size()) {
    return false;
  }
  for (std::size_t index = 0; index < first.size(); ++index) {
    if (first[index].first_block != second[index].first_block
        || first[index].block_count != second[index].block_count) {
      return false;
    }
  }
  return true;
}

// A column of 8 blocks, one in each layer, with a loaded piece of 5 blocks. At one width a range loads its blocks and
// one block each way, at most 2 + blocks, so a range of 4 blocks fits: one layer applied once cuts {0, 4} and {4, 4},
// not the 8 ranges of one block that two widths give. The two-width cut of this column is checked in
// tests/pressure/batch_cut_on_random_grids.test.cc, since the debug build runs it too slowly for a unit test.
constexpr std::uint32_t kEightBlocks = 8;
constexpr std::uint32_t kFiveLoaded = 5;

TEST(ApplySolveBatches, EightBlockColumnInFiveLoaded_OneWidthCutByFourBlocks_NotTheCutOfTwoWidths) {
  const grid::TestGrid column = BuildColumn(kEightBlocks);
  const std::unique_ptr<HeldBatches> held = BuildHeldBatches(kEightBlocks, kFiveLoaded, kOneWidth);
  ASSERT_TRUE(ApplySolveBatches(column.grid, *held->batches).has_value());
  EXPECT_EQ(held->batches->blocks_per_range(), 4U);
  const std::vector<grid::CellBlockRange> cut = FindRangesOf(*held->batches);
  const std::vector<grid::CellBlockRange> expected_cut = {
      {.first_block = 0, .block_count = 4},
      {.first_block = 4, .block_count = 4},
  };
  EXPECT_TRUE(ComputeIsSameCut(cut, expected_cut));
  std::vector<grid::CellBlockRange> one_block_cut;
  one_block_cut.reserve(kEightBlocks);
  for (std::uint32_t block = 0; block < kEightBlocks; ++block) {
    one_block_cut.push_back({.first_block = block, .block_count = 1});
  }
  EXPECT_FALSE(ComputeIsSameCut(cut, one_block_cut));
}

TEST(ApplySolveBatches, GridBiggerThanTheRoomIsBadInput) {
  const grid::TestGrid column = BuildColumn(kColumnBlockCount);
  const std::unique_ptr<HeldBatches> held = BuildHeldBatches(kColumnBlockCount - 1, kColumnLoadedBlocks, kOneWidth);
  const std::expected<void, PressureFailure> applied = ApplySolveBatches(column.grid, *held->batches);
  ASSERT_FALSE(applied.has_value());
  EXPECT_EQ(applied.error().error, PressureError::kBadInput);
  EXPECT_EQ(held->batches->batch_count(), 0U);
}

// Checks that ApplyCutIntoRanges gives the ranges of grid::BuildRanges for one number of blocks per range.
void CheckCutEqualsBuildRanges(
    const grid::StaggeredGrid& staggered_grid,
    std::uint32_t blocks_per_range,
    std::span<grid::CellBlockRange> ranges
) {
  const auto expected = grid::BuildRanges(staggered_grid, blocks_per_range);
  ASSERT_TRUE(expected.has_value());
  const std::uint32_t count = ApplyCutIntoRanges(staggered_grid.counts().cell_blocks, blocks_per_range, ranges);
  ASSERT_EQ(count, expected->size()) << blocks_per_range;
  for (std::uint32_t index = 0; index < count; ++index) {
    EXPECT_EQ(ranges[index].first_block, (*expected)[index].first_block) << blocks_per_range;
    EXPECT_EQ(ranges[index].block_count, (*expected)[index].block_count) << blocks_per_range;
  }
}

TEST(ApplyCutIntoRanges, EqualsBuildRangesForEveryBlocksPerRange) {
  const grid::TestGrid column = BuildColumn(kBlockCount);
  std::vector<grid::CellBlockRange> ranges(kBlockCount);
  for (std::uint32_t blocks_per_range = 1; blocks_per_range <= kBlockCount + 2; ++blocks_per_range) {
    CheckCutEqualsBuildRanges(column.grid, blocks_per_range, ranges);
  }
  EXPECT_EQ(ApplyCutIntoRanges(0, 4, ranges), 0U);
  EXPECT_EQ(ApplyCutIntoRanges(10, 0, ranges), 0U);
}

TEST(ApplyCutIntoRanges, TenBlocksInFours_GiveFourFourAndTwo) {
  std::array<grid::CellBlockRange, 3> ranges{};
  EXPECT_EQ(ApplyCutIntoRanges(10, 4, ranges), 3U);
  EXPECT_EQ(ranges[0].first_block, 0U);
  EXPECT_EQ(ranges[0].block_count, 4U);
  EXPECT_EQ(ranges[1].first_block, 4U);
  EXPECT_EQ(ranges[1].block_count, 4U);
  EXPECT_EQ(ranges[2].first_block, 8U);
  EXPECT_EQ(ranges[2].block_count, 2U);
}

TEST(BuildSolveBatchesMemoryEstimate, MatchesAllocatedBytes) {
  // 64 blocks, a loaded piece of 16, on the CPU. Each kind of memory equals its pieces, each rounded up to 256 bytes.
  const std::vector<MemoryEstimateEntry> estimate =
      BuildSolveBatchesMemoryEstimate(RunOn::kCpu, kBlockCount, kLoadedBlocks);
  for (const MemoryEstimateEntry& entry : estimate) {
    EXPECT_FALSE(std::string_view(entry.name).starts_with("grid:")) << entry.name;
    EXPECT_TRUE(std::string_view(entry.name).starts_with("pressure: solve batches ")) << entry.name;
  }
  const MemoryCounts no_counts{};
  grid::GridCounts loaded_counts{};
  loaded_counts.cell_blocks = kLoadedBlocks;
  const MemoryCounts counts = grid::ToMemoryCounts(loaded_counts, 0);
  const std::vector<MemoryEstimateEntry> grid_estimate = grid::BuildGridMemoryEstimate(RunOn::kCpu, 1, kLoadedBlocks);
  const std::uint64_t grid_bytes = ComputeRunMemoryBytes(grid_estimate, counts, MemoryWhere::kRunOn);
  const std::uint64_t grid_cpu_bytes = ComputeRunMemoryBytes(grid_estimate, counts, MemoryWhere::kCpu);
  const std::uint64_t search_bytes = ComputeRunMemoryBytes(
      grid::BuildBorderSearchMemoryEstimate(RunOn::kCpu, kBlockCount),
      counts,
      MemoryWhere::kRunOn
  );
  const OrderBuffersSize order_size = ComputeOrderBuffersSize(RunOn::kCpu);
  const std::uint64_t order_bytes =
      ComputeRunMemoryPieceBytes((std::uint64_t{order_size.bytes_per_item} * kLoadedBlocks) + order_size.fixed_bytes);
  const std::uint64_t index_bytes =
      3 * ComputeRunMemoryPieceBytes(std::uint64_t{kLoadedBlocks} * sizeof(grid::CellBlockIndex));
  // The kRunOn entries: the loaded grid with its builder buffers, the border search, three arrays of 16 block indexes
  // and the order buffers.
  EXPECT_EQ(
      ComputeRunMemoryBytes(estimate, no_counts, MemoryWhere::kRunOn),
      grid_bytes + search_bytes + order_bytes + index_bytes
  );
  // The kCpu entries: the loaded grid's own kCpu entries (cell ids and piece map on the CPU), the ranges (64 x 8 bytes)
  // and the copy buffer (16 x 240 x 80 bytes).
  constexpr std::uint64_t kRangeBytes = std::uint64_t{kBlockCount} * sizeof(grid::CellBlockRange);
  constexpr std::uint64_t kCopyBufferBytes = std::uint64_t{kLoadedBlocks} * 240 * 80;
  EXPECT_EQ(
      ComputeRunMemoryBytes(estimate, no_counts, MemoryWhere::kCpu),
      grid_cpu_bytes + kRangeBytes + kCopyBufferBytes
  );
}

// The entry of `estimate` named `name`, or null.
const MemoryEstimateEntry* FindEntryNamed(const std::vector<MemoryEstimateEntry>& estimate, std::string_view name) {
  for (const MemoryEstimateEntry& entry : estimate) {
    if (std::string_view(entry.name) == name) {
      return &entry;
    }
  }
  return nullptr;
}

// Checks that a GPU estimate lists the CPU array `name` as kCpu bytes and a CPU estimate does not.
void CheckCpuArrayListedOnGpuOnly(std::string_view name, std::uint64_t expected_bytes) {
  const std::vector<MemoryEstimateEntry> cpu_estimate =
      BuildSolveBatchesMemoryEstimate(RunOn::kCpu, kBlockCount, kLoadedBlocks);
  const std::vector<MemoryEstimateEntry> gpu_estimate =
      BuildSolveBatchesMemoryEstimate(RunOn::kGpu, kBlockCount, kLoadedBlocks);
  EXPECT_EQ(FindEntryNamed(cpu_estimate, name), nullptr) << name;
  const MemoryEstimateEntry* const entry = FindEntryNamed(gpu_estimate, name);
  ASSERT_NE(entry, nullptr) << name;
  EXPECT_EQ(entry->where, MemoryWhere::kCpu) << name;
  EXPECT_EQ(entry->given_count * entry->bytes_each, expected_bytes) << name;
}

// The CPU arrays of a GPU run, pieces of the CPU run memory: the border list and the piece map (16 block indexes of 4
// bytes each) and the begin offsets (17 entries of 4 bytes).
TEST(BuildSolveBatchesMemoryEstimate, CpuArrays_AreListedOnGpuOnly) {
  constexpr std::uint64_t kBlockIndexArrayBytes = std::uint64_t{kLoadedBlocks} * sizeof(std::uint32_t);
  constexpr std::uint64_t kBeginOffsetArrayBytes = (std::uint64_t{kLoadedBlocks} + 1) * sizeof(std::uint32_t);
  CheckCpuArrayListedOnGpuOnly("pressure: solve batches CPU border list", kBlockIndexArrayBytes);
  CheckCpuArrayListedOnGpuOnly("pressure: solve batches CPU piece map", kBlockIndexArrayBytes);
  CheckCpuArrayListedOnGpuOnly("pressure: solve batches CPU begin offsets", kBeginOffsetArrayBytes);
}

TEST(BuildSolveBatches, IntoRunMemory_HandsOutExactlyTheEstimate) {
  RunMemory run_memory = BuildRunMemoryOfEstimate(kBlockCount, kLoadedBlocks, 0);
  const std::expected<SolveBatches, PressureFailure> batches =
      BuildSolveBatches(RunOn::kCpu, kBlockCount, kLoadedBlocks, kOneWidth, run_memory, run_memory);
  ASSERT_TRUE(batches.has_value());
  EXPECT_EQ(run_memory.handed_out_bytes(), run_memory.reserved_bytes());
  EXPECT_EQ(batches->run_on(), RunOn::kCpu);
  EXPECT_EQ(batches->max_cell_blocks(), kBlockCount);
  EXPECT_EQ(batches->max_loaded_blocks(), kLoadedBlocks);
  EXPECT_EQ(batches->batch_count(), 0U);
  EXPECT_EQ(batches->bound_grid_version().value, 0U);
}

TEST(BuildSolveBatches, OnePieceShortOfTheEstimate_IsOutOfMemoryWithTheBytesAsked) {
  // The last piece taken is the order buffers': 16 x 4 + 8,192 bytes on the CPU, which a block short by 256 bytes
  // cannot give.
  RunMemory run_memory = BuildRunMemoryOfEstimate(kBlockCount, kLoadedBlocks, 256);
  const std::expected<SolveBatches, PressureFailure> batches =
      BuildSolveBatches(RunOn::kCpu, kBlockCount, kLoadedBlocks, kOneWidth, run_memory, run_memory);
  ASSERT_FALSE(batches.has_value());
  EXPECT_EQ(batches.error().error, PressureError::kOutOfMemory);
  const OrderBuffersSize order_size = ComputeOrderBuffersSize(RunOn::kCpu);
  EXPECT_EQ(
      batches.error().magnitude,
      static_cast<double>((std::uint64_t{order_size.bytes_per_item} * kLoadedBlocks) + order_size.fixed_bytes)
  );
}

// Checks that the rooms are bad input and take nothing from the run memory.
void CheckRoomsAreBadInput(std::uint32_t max_cell_blocks, std::uint32_t max_loaded_blocks) {
  RunMemory run_memory = BuildRunMemoryOfEstimate(kBlockCount, kLoadedBlocks, 0);
  const auto batches =
      BuildSolveBatches(RunOn::kCpu, max_cell_blocks, max_loaded_blocks, kOneWidth, run_memory, run_memory);
  ASSERT_FALSE(batches.has_value());
  EXPECT_EQ(batches.error().error, PressureError::kBadInput);
  EXPECT_EQ(run_memory.handed_out_bytes(), 0U);
}

TEST(BuildSolveBatches, NoLoadedRoom_IsBadInput) {
  CheckRoomsAreBadInput(kBlockCount, 0);
}

TEST(BuildSolveBatches, LoadedRoomAboveGridRoom_IsBadInput) {
  CheckRoomsAreBadInput(kBlockCount, kBlockCount + 1);
}

TEST(BuildSolveBatches, GridRoomAboveTheLimit_IsBadInput) {
  CheckRoomsAreBadInput(grid::kMaxCellBlocksLimit + 1, kLoadedBlocks);
}

TEST(BuildSolveBatches, NoWidth_IsBadInput) {
  RunMemory run_memory = BuildRunMemoryOfEstimate(kBlockCount, kLoadedBlocks, 0);
  const auto no_width = BuildSolveBatches(RunOn::kCpu, kBlockCount, kLoadedBlocks, {}, run_memory, run_memory);
  ASSERT_FALSE(no_width.has_value());
  EXPECT_EQ(no_width.error().error, PressureError::kBadInput);
  EXPECT_EQ(run_memory.handed_out_bytes(), 0U);
}

TEST(SolveBatches, MovedFrom_HoldsNothing) {
  const std::unique_ptr<HeldBatches> held = BuildHeldBatches(kBlockCount, kLoadedBlocks, kOneWidth);
  const SolveBatches moved = std::move(*held->batches);
  EXPECT_EQ(moved.max_loaded_blocks(), kLoadedBlocks);
  // NOLINTBEGIN(bugprone-use-after-move): a moved-from object holds nothing, and these reads say so.
  EXPECT_EQ(held->batches->max_loaded_blocks(), 0U);
  EXPECT_EQ(held->batches->batch_count(), 0U);
  EXPECT_EQ(held->batches->run_on(), RunOn::kCpu);
  // NOLINTEND(bugprone-use-after-move)
}

}  // namespace
}  // namespace fluidity::pressure
