// Functional test of the batch loads and copies: one cut of the 64-block grid {8, 8, 64} into 4 batches is built once
// for the program, because one cut costs about 0.5 s in the debug build (the border search runs one place at a time)
// and a unit test may take 50 ms. Each test loads the batch it needs and resets the copy report first.

#include "fluidity/pressure/solve_batches.h"

#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <span>
#include <utility>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/memory_count.h"
#include "fluidity/base/run_memory.h"
#include "fluidity/base/run_on.h"
#include "fluidity/grid/border_block_steps.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_piece.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

// The grid: BuildTallBoxGrid(0.1, {8, 8, 64}) is 64 cell blocks, 4 in each of 16 layers. A loaded piece of 24 blocks
// holds a range of 16 blocks (4 layers) with the layer below and the layer above (4 blocks each) at the width
// kTouchingCells, so the cut takes n = 16 and has exactly 4 batches: {0, 16}, {16, 16}, {32, 16} and {48, 16}.
constexpr std::uint32_t kBlockCount = 64;
constexpr std::uint32_t kMaxLoadedBlocks = 24;
constexpr std::uint32_t kBatchCount = 4;
constexpr std::array kOneWidth = {grid::BorderWidth::kTouchingCells};

// The values per block of the four kinds of place the copies take: cell places, face places, corner places, blocks.
constexpr std::array<std::uint32_t, 4> kValuesPerBlockKinds = {64, 240, 125, 1};
constexpr std::uint32_t kCellPlacesPerBlock = 64;
constexpr double kUntouched = -1.0;  // A whole value that no copy may change.

// The bytes of one CPU run memory that holds the whole estimate: both kinds of memory, summed.
std::size_t ComputeBothKindsBytes(const std::vector<MemoryEstimateEntry>& estimate) {
  const MemoryCounts no_counts{};
  return ComputeRunMemoryBytes(estimate, no_counts, MemoryWhere::kRunOn)
      + ComputeRunMemoryBytes(estimate, no_counts, MemoryWhere::kCpu);
}

// The grid, the memory and the batches cut for it. The memory is the batches' to the byte.
struct CutScene {
  grid::TestGrid grid;
  RunMemory run_memory;
  std::unique_ptr<SolveBatches> batches;
};

std::unique_ptr<CutScene> BuildCutSceneOnce() {
  std::expected<grid::TestGrid, grid::GridFailure> tall_box =
      BuildTallBoxGrid(RunOn::kCpu, 0.1, {.x = 8, .y = 8, .z = 64});
  EXPECT_TRUE(tall_box.has_value());
  EXPECT_EQ(tall_box->grid.counts().cell_blocks, kBlockCount);
  const std::vector<MemoryEstimateEntry> estimate =
      BuildSolveBatchesMemoryEstimate(RunOn::kCpu, kBlockCount, kMaxLoadedBlocks);
  std::expected<RunMemory, BufferError> run_memory = BuildRunMemory(RunOn::kCpu, ComputeBothKindsBytes(estimate));
  EXPECT_TRUE(run_memory.has_value());
  auto scene = std::make_unique<CutScene>(
      CutScene{.grid = std::move(*tall_box), .run_memory = std::move(*run_memory), .batches = nullptr}
  );
  std::expected<SolveBatches, PressureFailure> built =
      BuildSolveBatches(RunOn::kCpu, kBlockCount, kMaxLoadedBlocks, kOneWidth, scene->run_memory, scene->run_memory);
  EXPECT_TRUE(built.has_value());
  scene->batches = std::make_unique<SolveBatches>(std::move(*built));
  EXPECT_TRUE(ApplySolveBatches(scene->grid.grid, *scene->batches).has_value());
  EXPECT_EQ(scene->batches->batch_count(), kBatchCount);
  return scene;
}

// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: a size and a value, each named for what it is.
// The cut, built the first time a test asks and kept for the program: one cut costs about 0.5 s in the debug build.
// A test loads the batch it needs and resets the copy report first, so none depends on what an earlier one left.
CutScene& BuildSharedCutScene() {
  static const std::unique_ptr<CutScene> scene = BuildCutSceneOnce();
  return *scene;
}

// An array of `size` doubles that count up from `first_value`, so no two places hold the same value.
Buffer<double> BuildCountingDoubles(std::size_t size, double first_value) {
  std::expected<Buffer<double>, BufferError> built = BuildBuffer<double>(RunOn::kCpu, size);
  EXPECT_TRUE(built.has_value());
  Buffer<double> values = std::move(*built);
  for (std::size_t index = 0; index < size; ++index) {
    values.data()[index] = first_value + static_cast<double>(index);
  }
  return values;
}

Buffer<double> BuildConstantDoubles(std::size_t size, double value) {
  std::expected<Buffer<double>, BufferError> built = BuildBuffer<double>(RunOn::kCpu, size);
  EXPECT_TRUE(built.has_value());
  Buffer<double> values = std::move(*built);
  for (std::size_t index = 0; index < size; ++index) {
    values.data()[index] = value;
  }
  return values;
}

// NOLINTEND(bugprone-easily-swappable-parameters)

Buffer<std::uint32_t> BuildZeroUint32s(std::size_t size) {
  std::expected<Buffer<std::uint32_t>, BufferError> built = BuildBuffer<std::uint32_t>(RunOn::kCpu, size);
  EXPECT_TRUE(built.has_value());
  return std::move(*built);
}

void ApplyLoadOfBatch(SolveBatches& batches, std::uint32_t batch) {
  const std::expected<void, PressureFailure> loaded = LoadSolveBatch(nullptr, batch, batches);
  ASSERT_TRUE(loaded.has_value());
  ASSERT_EQ(batches.loaded_batch(), batch);
}

// Whether whole block `block` is in the range of `piece`.
bool ComputeIsBlockInRange(const grid::GridPiece& piece, std::uint32_t block) {
  const grid::CellBlockRange range = piece.range_in_whole_grid();
  return block >= range.first_block && block < range.first_block + range.block_count;
}

// Checks that every loaded block of `loaded` holds the values of the whole block that the piece map names.
void CheckLoadedBlocksEqualWholeBlocks(
    const grid::GridPiece& piece,
    std::uint32_t values_per_block,
    const Buffer<double>& whole,
    const Buffer<double>& loaded
) {
  const std::span<const grid::CellBlockIndex> piece_map = piece.block_in_whole_grid();
  ASSERT_EQ(piece_map.size(), piece.grid().counts().cell_blocks);
  for (std::size_t loaded_block = 0; loaded_block < piece_map.size(); ++loaded_block) {
    const std::size_t first_whole_value = std::size_t{piece_map[loaded_block].value} * values_per_block;
    const std::size_t first_loaded_value = loaded_block * values_per_block;
    for (std::uint32_t place = 0; place < values_per_block; ++place) {
      EXPECT_EQ(loaded.data()[first_loaded_value + place], whole.data()[first_whole_value + place]);
    }
  }
}

TEST(WriteBatchValues, LoadedBlocksEqualWholeBlocksThroughTheMap) {
  CutScene* const scene = &BuildSharedCutScene();
  ResetSolveCopyReport(*scene->batches);
  for (std::uint32_t batch = 0; batch < kBatchCount; ++batch) {
    ApplyLoadOfBatch(*scene->batches, batch);
    for (const std::uint32_t values_per_block : kValuesPerBlockKinds) {
      const Buffer<double> whole = BuildCountingDoubles(std::size_t{kBlockCount} * values_per_block, 0.5);
      Buffer<double> loaded = BuildConstantDoubles(std::size_t{kMaxLoadedBlocks} * values_per_block, kUntouched);
      ASSERT_TRUE(WriteBatchValues(whole, values_per_block, *scene->batches, loaded).has_value());
      CheckLoadedBlocksEqualWholeBlocks(scene->batches->loaded_piece(), values_per_block, whole, loaded);
    }
  }
}

// Checks that the whole array holds the loaded values in the range's blocks and `kUntouched` everywhere else.
void CheckOnlyRangeBlocksWritten(
    const grid::GridPiece& piece,
    const Buffer<double>& loaded,
    const Buffer<double>& whole
) {
  const grid::CellBlockRange range_in_piece = piece.range();
  const grid::CellBlockRange range_in_whole_grid = piece.range_in_whole_grid();
  for (std::uint32_t block = 0; block < kBlockCount; ++block) {
    const std::uint32_t loaded_block = range_in_piece.first_block + block - range_in_whole_grid.first_block;
    const bool is_in_range = ComputeIsBlockInRange(piece, block);
    for (std::uint32_t place = 0; place < kCellPlacesPerBlock; ++place) {
      const double expected = is_in_range ? loaded.data()[(loaded_block * kCellPlacesPerBlock) + place] : kUntouched;
      EXPECT_EQ(whole.data()[(std::size_t{block} * kCellPlacesPerBlock) + place], expected);
    }
  }
}

// A whole array of -1 and a loaded array of distinct values: after the read back, the whole array holds the loaded
// values in the range's blocks and -1 everywhere else.
TEST(ReadBatchValues, WritesRangeBlocksOnly) {
  CutScene* const scene = &BuildSharedCutScene();
  ResetSolveCopyReport(*scene->batches);
  for (std::uint32_t batch = 0; batch < kBatchCount; ++batch) {
    ApplyLoadOfBatch(*scene->batches, batch);
    const Buffer<double> loaded = BuildCountingDoubles(std::size_t{kMaxLoadedBlocks} * kCellPlacesPerBlock, 1000.0);
    Buffer<double> whole = BuildConstantDoubles(std::size_t{kBlockCount} * kCellPlacesPerBlock, kUntouched);
    ASSERT_TRUE(ReadBatchValues(loaded, kCellPlacesPerBlock, *scene->batches, whole).has_value());
    CheckOnlyRangeBlocksWritten(scene->batches->loaded_piece(), loaded, whole);
  }
}

// The mutation that the test above must catch: writing the whole loaded piece back through the piece map, border
// blocks included, changes whole values outside the range, which is what WritesRangeBlocksOnly sees.
TEST(ReadBatchValues, WritingBackTheWholePieceChangesValuesOutsideTheRange) {
  CutScene* const scene = &BuildSharedCutScene();
  ResetSolveCopyReport(*scene->batches);
  ApplyLoadOfBatch(*scene->batches, 1);
  const grid::GridPiece& piece = scene->batches->loaded_piece();
  const Buffer<double> loaded = BuildCountingDoubles(std::size_t{kMaxLoadedBlocks} * kCellPlacesPerBlock, 1000.0);
  Buffer<double> whole = BuildConstantDoubles(std::size_t{kBlockCount} * kCellPlacesPerBlock, kUntouched);
  const std::span<const grid::CellBlockIndex> piece_map = piece.block_in_whole_grid();
  for (std::size_t loaded_block = 0; loaded_block < piece_map.size(); ++loaded_block) {
    for (std::uint32_t place = 0; place < kCellPlacesPerBlock; ++place) {
      const std::size_t whole_place = (std::size_t{piece_map[loaded_block].value} * kCellPlacesPerBlock) + place;
      whole.data()[whole_place] = loaded.data()[(loaded_block * kCellPlacesPerBlock) + place];
    }
  }
  std::size_t changed_outside_range = 0;
  for (std::size_t place = 0; place < whole.size(); ++place) {
    const bool is_in_range = ComputeIsBlockInRange(piece, static_cast<std::uint32_t>(place / kCellPlacesPerBlock));
    changed_outside_range += (!is_in_range && whole.data()[place] != kUntouched) ? 1 : 0;
  }
  EXPECT_GT(changed_outside_range, 0U);
}

// Items per whole block: 0 to 5, by the block's index.
std::uint32_t ComputeItemCountOfBlock(std::uint32_t block) {
  return block % 6;
}

// The begin offsets of the whole array, and its items: the item at whole index i holds i + 1.
struct WholeGroups {
  Buffer<std::uint32_t> begin_of_block;
  Buffer<std::uint32_t> items;
};

WholeGroups BuildWholeGroups() {
  Buffer<std::uint32_t> begin_of_block = BuildZeroUint32s(kBlockCount + 1);
  for (std::uint32_t block = 0; block < kBlockCount; ++block) {
    begin_of_block.data()[block + 1] = begin_of_block.data()[block] + ComputeItemCountOfBlock(block);
  }
  Buffer<std::uint32_t> items = BuildZeroUint32s(begin_of_block.data()[kBlockCount]);
  for (std::size_t item = 0; item < items.size(); ++item) {
    items.data()[item] = static_cast<std::uint32_t>(item) + 1;
  }
  return {.begin_of_block = std::move(begin_of_block), .items = std::move(items)};
}

// Checks the loaded begin offsets and items of `piece` against the whole groups, in piece order.
void CheckLoadedGroupsInPieceOrder(
    const grid::GridPiece& piece,
    const WholeGroups& whole,
    const Buffer<std::uint32_t>& loaded_items,
    const Buffer<std::uint32_t>& loaded_begin_of_block
) {
  const std::span<const grid::CellBlockIndex> piece_map = piece.block_in_whole_grid();
  std::uint32_t expected_begin = 0;
  for (std::size_t loaded_block = 0; loaded_block < piece_map.size(); ++loaded_block) {
    const std::uint32_t whole_block = piece_map[loaded_block].value;
    EXPECT_EQ(loaded_begin_of_block.data()[loaded_block], expected_begin);
    for (std::uint32_t item = 0; item < ComputeItemCountOfBlock(whole_block); ++item) {
      EXPECT_EQ(
          loaded_items.data()[expected_begin + item],
          whole.items.data()[whole.begin_of_block.data()[whole_block] + item]
      );
    }
    expected_begin += ComputeItemCountOfBlock(whole_block);
  }
  EXPECT_EQ(loaded_begin_of_block.data()[piece_map.size()], expected_begin);
}

// Whole blocks hold 0 to 5 items each. The loaded items are those of the loaded blocks in piece order, with begin
// offsets of their own.
TEST(WriteBatchGroups, ItemsOfLoadedBlocksInPieceOrder) {
  CutScene* const scene = &BuildSharedCutScene();
  ResetSolveCopyReport(*scene->batches);
  const WholeGroups whole = BuildWholeGroups();
  Buffer<std::uint32_t> loaded_items = BuildZeroUint32s(std::size_t{kMaxLoadedBlocks} * 5);
  Buffer<std::uint32_t> loaded_begin = BuildZeroUint32s(kMaxLoadedBlocks + 1);
  for (std::uint32_t batch = 0; batch < kBatchCount; ++batch) {
    ApplyLoadOfBatch(*scene->batches, batch);
    const std::expected<std::uint32_t, PressureFailure> item_count =
        WriteBatchGroups(whole.items, whole.begin_of_block, *scene->batches, loaded_items, loaded_begin);
    ASSERT_TRUE(item_count.has_value());
    const grid::GridPiece& piece = scene->batches->loaded_piece();
    CheckLoadedGroupsInPieceOrder(piece, whole, loaded_items, loaded_begin);
    EXPECT_EQ(*item_count, loaded_begin.data()[piece.grid().counts().cell_blocks]);
  }
}

// Checks that the whole items hold the loaded items (5000 + loaded index) in the range's blocks and 0 elsewhere.
void CheckOnlyRangeItemsWritten(
    const grid::GridPiece& piece,
    const WholeGroups& whole,
    const Buffer<std::uint32_t>& loaded_begin_of_block
) {
  const grid::CellBlockRange range_in_piece = piece.range();
  const grid::CellBlockRange range_in_whole_grid = piece.range_in_whole_grid();
  for (std::uint32_t block = 0; block < kBlockCount; ++block) {
    const std::uint32_t loaded_block = range_in_piece.first_block + block - range_in_whole_grid.first_block;
    for (std::uint32_t item = 0; item < ComputeItemCountOfBlock(block); ++item) {
      const std::uint32_t expected =
          ComputeIsBlockInRange(piece, block) ? 5000 + loaded_begin_of_block.data()[loaded_block] + item : 0;
      EXPECT_EQ(whole.items.data()[whole.begin_of_block.data()[block] + item], expected);
    }
  }
}

// The items of the range blocks go back to the whole array; those of the border blocks and of every other block stay.
TEST(ReadBatchGroups, WritesRangeItemsOnly) {
  CutScene* const scene = &BuildSharedCutScene();
  ResetSolveCopyReport(*scene->batches);
  WholeGroups whole = BuildWholeGroups();
  const WholeGroups original = BuildWholeGroups();
  Buffer<std::uint32_t> loaded_items = BuildZeroUint32s(std::size_t{kMaxLoadedBlocks} * 5);
  Buffer<std::uint32_t> loaded_begin = BuildZeroUint32s(kMaxLoadedBlocks + 1);
  ApplyLoadOfBatch(*scene->batches, 1);
  const grid::GridPiece& piece = scene->batches->loaded_piece();
  ASSERT_TRUE(
      WriteBatchGroups(original.items, original.begin_of_block, *scene->batches, loaded_items, loaded_begin).has_value()
  );
  const std::uint32_t loaded_item_count = loaded_begin.data()[piece.grid().counts().cell_blocks];
  for (std::uint32_t item = 0; item < loaded_item_count; ++item) {
    loaded_items.data()[item] = 5000 + item;
  }
  for (std::size_t item = 0; item < whole.items.size(); ++item) {
    whole.items.data()[item] = 0;
  }
  ASSERT_TRUE(
      ReadBatchGroups(loaded_items, loaded_begin, *scene->batches, whole.items, whole.begin_of_block).has_value()
  );
  CheckOnlyRangeItemsWritten(piece, whole, loaded_begin);
}

// A loaded block that gained an item no longer matches the whole begin offsets: the items would move between blocks.
TEST(ReadBatchGroups, ItemCountChangedInARangeBlock_IsBadInput) {
  CutScene* const scene = &BuildSharedCutScene();
  ResetSolveCopyReport(*scene->batches);
  WholeGroups whole = BuildWholeGroups();
  Buffer<std::uint32_t> loaded_items = BuildZeroUint32s(std::size_t{kMaxLoadedBlocks} * 5);
  Buffer<std::uint32_t> loaded_begin = BuildZeroUint32s(kMaxLoadedBlocks + 1);
  ApplyLoadOfBatch(*scene->batches, 1);
  ASSERT_TRUE(
      WriteBatchGroups(whole.items, whole.begin_of_block, *scene->batches, loaded_items, loaded_begin).has_value()
  );
  loaded_begin.data()[scene->batches->loaded_piece().range().first_block + 1] += 1;
  const std::expected<void, PressureFailure> moved =
      ReadBatchGroups(loaded_items, loaded_begin, *scene->batches, whole.items, whole.begin_of_block);
  ASSERT_FALSE(moved.has_value());
  EXPECT_EQ(moved.error().error, PressureError::kBadInput);
}

TEST(WriteBatchValues, WholeTooShort_IsBadInput) {
  CutScene* const scene = &BuildSharedCutScene();
  ResetSolveCopyReport(*scene->batches);
  ApplyLoadOfBatch(*scene->batches, 0);
  const std::size_t whole_size = std::size_t{kBlockCount} * kCellPlacesPerBlock;
  const Buffer<double> short_whole = BuildCountingDoubles(whole_size - 1, 0.5);
  Buffer<double> loaded = BuildConstantDoubles(std::size_t{kMaxLoadedBlocks} * kCellPlacesPerBlock, 0.0);
  const std::expected<void, PressureFailure> written =
      WriteBatchValues(short_whole, kCellPlacesPerBlock, *scene->batches, loaded);
  ASSERT_FALSE(written.has_value());
  EXPECT_EQ(written.error().error, PressureError::kBadInput);
  EXPECT_EQ(written.error().magnitude, static_cast<double>(whole_size));
  EXPECT_EQ(written.error().limit, static_cast<double>(whole_size - 1));
  // A loaded array one value short is bad input too, and so is a count of values per block that no place has.
  const Buffer<double> whole = BuildCountingDoubles(whole_size, 0.5);
  Buffer<double> short_loaded = BuildConstantDoubles((std::size_t{kMaxLoadedBlocks} * kCellPlacesPerBlock) - 1, 0.0);
  const std::expected<void, PressureFailure> short_loaded_written =
      WriteBatchValues(whole, kCellPlacesPerBlock, *scene->batches, short_loaded);
  ASSERT_FALSE(short_loaded_written.has_value());
  EXPECT_EQ(short_loaded_written.error().error, PressureError::kBadInput);
  const std::expected<void, PressureFailure> wrong_size = WriteBatchValues(whole, 63, *scene->batches, loaded);
  ASSERT_FALSE(wrong_size.has_value());
  EXPECT_EQ(wrong_size.error().error, PressureError::kBadInput);
  EXPECT_TRUE(WriteBatchValues(whole, kCellPlacesPerBlock, *scene->batches, loaded).has_value());
}

TEST(WriteBatchValues, NoBatchLoaded_IsBadInput) {
  CutScene* const scene = &BuildSharedCutScene();
  ResetSolveCopyReport(*scene->batches);
  // A load of a batch that is not there drops what an earlier test loaded.
  EXPECT_FALSE(LoadSolveBatch(nullptr, kBatchCount, *scene->batches).has_value());
  const Buffer<double> whole = BuildCountingDoubles(std::size_t{kBlockCount} * kCellPlacesPerBlock, 0.5);
  Buffer<double> loaded = BuildConstantDoubles(std::size_t{kMaxLoadedBlocks} * kCellPlacesPerBlock, 0.0);
  const std::expected<void, PressureFailure> written =
      WriteBatchValues(whole, kCellPlacesPerBlock, *scene->batches, loaded);
  ASSERT_FALSE(written.has_value());
  EXPECT_EQ(written.error().error, PressureError::kBadInput);
  EXPECT_EQ(scene->batches->loaded_batch(), grid::kNoIndex);
}

TEST(LoadSolveBatch, CancelSet_IsCancelledAndLoadsNothing) {
  CutScene* const scene = &BuildSharedCutScene();
  ResetSolveCopyReport(*scene->batches);
  ApplyLoadOfBatch(*scene->batches, 1);
  const std::uint32_t loads_before = ReadSolveCopyReport(*scene->batches).batch_loads;
  const std::atomic<bool> cancel_requested{true};
  const std::expected<void, PressureFailure> loaded = LoadSolveBatch(&cancel_requested, 2, *scene->batches);
  ASSERT_FALSE(loaded.has_value());
  EXPECT_EQ(loaded.error().error, PressureError::kCancelled);
  EXPECT_EQ(scene->batches->loaded_batch(), 1U);
  EXPECT_EQ(ReadSolveCopyReport(*scene->batches).batch_loads, loads_before);
  // A flag that is not set loads.
  const std::atomic<bool> not_requested{false};
  EXPECT_TRUE(LoadSolveBatch(&not_requested, 2, *scene->batches).has_value());
  EXPECT_EQ(scene->batches->loaded_batch(), 2U);
}

TEST(LoadSolveBatch, BatchOutOfRange_IsBadInputAndLoadsNothing) {
  CutScene* const scene = &BuildSharedCutScene();
  ResetSolveCopyReport(*scene->batches);
  ApplyLoadOfBatch(*scene->batches, 1);
  const std::expected<void, PressureFailure> loaded = LoadSolveBatch(nullptr, kBatchCount, *scene->batches);
  ASSERT_FALSE(loaded.has_value());
  EXPECT_EQ(loaded.error().error, PressureError::kBadInput);
  EXPECT_EQ(scene->batches->loaded_batch(), grid::kNoIndex);
}

// The bytes one load, one write of cell-place values and one read back of the batch last loaded count: a write moves
// every loaded block's 64 doubles to the processor, a read moves the range's, and a load reads back the 4-byte index
// of each border block.
struct ExpectedBytes {
  std::uint64_t to_processor = 0;
  std::uint64_t from_processor = 0;
};

ExpectedBytes ComputeBytesOfOneBatch(const SolveBatches& batches, std::uint32_t batch) {
  const std::uint32_t loaded_blocks = batches.loaded_piece().grid().counts().cell_blocks;
  const std::uint32_t range_blocks = batches.range(batch).block_count;
  return {
      .to_processor = std::uint64_t{loaded_blocks} * kCellPlacesPerBlock * sizeof(double),
      .from_processor = (std::uint64_t{range_blocks} * kCellPlacesPerBlock * sizeof(double))
          + (std::uint64_t{loaded_blocks - range_blocks} * sizeof(std::uint32_t)),
  };
}

// Runs two sweeps over the 4 batches, each load followed by one write of cell-place values and one read back, and
// returns the bytes computed from the piece sizes.
ExpectedBytes ApplyTwoSweeps(SolveBatches& batches) {
  const Buffer<double> whole_source = BuildCountingDoubles(std::size_t{kBlockCount} * kCellPlacesPerBlock, 0.5);
  Buffer<double> loaded = BuildConstantDoubles(std::size_t{kMaxLoadedBlocks} * kCellPlacesPerBlock, 0.0);
  Buffer<double> whole_target = BuildConstantDoubles(std::size_t{kBlockCount} * kCellPlacesPerBlock, 0.0);
  ExpectedBytes expected;
  for (std::uint32_t load = 0; load < 2 * kBatchCount; ++load) {
    const std::uint32_t batch = load % kBatchCount;
    ApplyLoadOfBatch(batches, batch);
    const bool is_written = WriteBatchValues(whole_source, kCellPlacesPerBlock, batches, loaded).has_value();
    const bool is_read = ReadBatchValues(loaded, kCellPlacesPerBlock, batches, whole_target).has_value();
    EXPECT_TRUE(is_written && is_read);
    const ExpectedBytes batch_bytes = ComputeBytesOfOneBatch(batches, batch);
    expected.to_processor += batch_bytes.to_processor;
    expected.from_processor += batch_bytes.from_processor;
  }
  return expected;
}

// Two sweeps of 4 batches: 8 loads, 2 sweeps, and the bytes of each direction as computed from the piece sizes.
TEST(ReadSolveCopyReport, CountsLoadsSweepsAndBytes) {
  CutScene* const scene = &BuildSharedCutScene();
  ResetSolveCopyReport(*scene->batches);
  EXPECT_EQ(ReadSolveCopyReport(*scene->batches).batch_loads, 0U);
  const ExpectedBytes expected = ApplyTwoSweeps(*scene->batches);
  const SolveCopyReport& report = ReadSolveCopyReport(*scene->batches);
  EXPECT_EQ(report.batch_loads, 2 * kBatchCount);
  EXPECT_EQ(report.sweep_count, 2U);
  EXPECT_EQ(report.bytes_to_processor, expected.to_processor);
  EXPECT_EQ(report.bytes_from_processor, expected.from_processor);
  EXPECT_EQ(report.bytes_within_processor, 0U);
  EXPECT_GE(report.copy_elapsed_seconds, 0.0);
}

TEST(ResetSolveCopyReport, AfterLoads_CountsNothing) {
  CutScene* const scene = &BuildSharedCutScene();
  ResetSolveCopyReport(*scene->batches);
  ApplyLoadOfBatch(*scene->batches, 0);
  ResetSolveCopyReport(*scene->batches);
  EXPECT_EQ(ReadSolveCopyReport(*scene->batches).batch_loads, 0U);
  EXPECT_EQ(ReadSolveCopyReport(*scene->batches).sweep_count, 0U);
  EXPECT_EQ(ReadSolveCopyReport(*scene->batches).bytes_from_processor, 0U);
}

}  // namespace
}  // namespace fluidity::pressure
