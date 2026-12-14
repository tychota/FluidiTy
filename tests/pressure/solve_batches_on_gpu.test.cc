// Needs a CUDA GPU: label gpu. Built in the CUDA container, run only on the owner's machine with a GPU.
//
// Runs the solve batches on the GPU (ApplySolveBatches, LoadSolveBatch, WriteBatchValues, ReadBatchValues,
// WriteBatchGroups and ReadBatchGroups on a batched GPU run) on BuildTallBoxGrid(run_on, 0.1, {8, 8, 64}), 64 cell
// blocks cut into 4 batches of 16 blocks by a loaded piece of 24, and compares each result with the CPU run of the same
// grid. The cut, the loaded piece's map and the copied values are integers or bytes, so each must equal the CPU's
// exactly. The group partials of the second GPU function are sums, and the GPU runs the same additions in the same
// order with no fused multiply-add, so they are compared bit for bit as well.
//
// What the copy report must say, by the formulas of the design: a whole array in CPU memory crosses as the loaded
// blocks only, loaded_block_count * values_per_block * sizeof(Value) bytes to the processor, never the whole array; a
// whole array on the GPU crosses nothing and counts the same bytes as within the processor; a read back of the range
// counts block_count * values_per_block * sizeof(Value) bytes, from the processor for a whole array in CPU memory and
// within the processor for one on the GPU. The test checks each against the formula. The loaded arrays of every GPU run
// go to WriteResultDigest, so a repeat run shows that the GPU wrote the same bytes twice.

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/memory_count.h"
#include "fluidity/base/run_memory.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/run_on_call.h"
#include "fluidity/base/testing/base_support.h"
#include "fluidity/grid/border_block_steps.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_piece.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/solve_batches.h"
#include "fluidity/pressure/solve_batches_gpu.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

// The grid: 64 blocks, 4 in each of 16 layers. A loaded piece of 24 blocks holds a range of 16 blocks (4 layers) with
// the layer below and the layer above, so the cut takes n = 16 and has 4 batches.
constexpr std::uint32_t kBlockCount = 64;
constexpr std::uint32_t kMaxLoadedBlocks = 24;
constexpr std::uint32_t kBatchCount = 4;
constexpr std::array kOneWidth = {grid::BorderWidth::kTouchingCells};

// The values per block of the four kinds of place the copies take: cell places, face places, corner places, blocks.
constexpr std::array<std::uint32_t, 4> kValuesPerBlockKinds = {64, 240, 125, 1};
constexpr double kUntouched = -1.0;  // A whole value that no copy may change.

// The grid, the memory and the batches cut for it, on one processor. A CPU run has one run memory (passed twice); a GPU
// run has the GPU's and a CPU one locked for copies.
struct CutScene {
  grid::TestGrid grid;
  RunMemory run_memory;
  RunMemory cpu_run_memory;
  std::unique_ptr<SolveBatches> batches;
};

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
std::unique_ptr<CutScene> BuildCutScene(RunOn run_on) {
  std::expected<grid::TestGrid, grid::GridFailure> tall_box = BuildTallBoxGrid(run_on, 0.1, {.x = 8, .y = 8, .z = 64});
  EXPECT_TRUE(tall_box.has_value());
  EXPECT_EQ(tall_box->grid.counts().cell_blocks, kBlockCount);
  const std::vector<MemoryEstimateEntry> estimate =
      BuildSolveBatchesMemoryEstimate(run_on, kBlockCount, kMaxLoadedBlocks);
  const MemoryCounts no_counts{};
  const std::size_t run_bytes = ComputeRunMemoryBytes(estimate, no_counts, MemoryWhere::kRunOn);
  const std::size_t cpu_bytes = ComputeRunMemoryBytes(estimate, no_counts, MemoryWhere::kCpu);
  std::expected<RunMemory, BufferError> run_memory =
      BuildRunMemory(run_on, run_on == RunOn::kCpu ? run_bytes + cpu_bytes : run_bytes);
  EXPECT_TRUE(run_memory.has_value());
  std::expected<RunMemory, BufferError> cpu_run_memory = BuildRunMemory(
      RunOn::kCpu,
      run_on == RunOn::kCpu ? 256 : cpu_bytes,
      run_on == RunOn::kCpu ? CpuMemory::kOrdinary : CpuMemory::kLockedForCopies
  );
  EXPECT_TRUE(cpu_run_memory.has_value());
  auto scene = std::make_unique<CutScene>(CutScene{
      .grid = std::move(*tall_box),
      .run_memory = std::move(*run_memory),
      .cpu_run_memory = std::move(*cpu_run_memory),
      .batches = nullptr,
  });
  RunMemory& cpu_memory = run_on == RunOn::kCpu ? scene->run_memory : scene->cpu_run_memory;
  std::expected<SolveBatches, PressureFailure> built =
      BuildSolveBatches(run_on, kBlockCount, kMaxLoadedBlocks, kOneWidth, scene->run_memory, cpu_memory);
  EXPECT_TRUE(built.has_value());
  scene->batches = std::make_unique<SolveBatches>(std::move(*built));
  const std::expected<void, PressureFailure> applied = ApplySolveBatches(scene->grid.grid, *scene->batches);
  EXPECT_TRUE(applied.has_value());
  return scene;
}

// The scenes of both processors, each cut once for the program: the cut costs about 0.5 s on the CPU in the debug
// build.
CutScene& BuildSharedScene(RunOn run_on) {
  static const std::unique_ptr<CutScene> cpu_scene = BuildCutScene(RunOn::kCpu);
  static const std::unique_ptr<CutScene> gpu_scene = BuildCutScene(RunOn::kGpu);
  return run_on == RunOn::kCpu ? *cpu_scene : *gpu_scene;
}

// The piece map of the batch loaded in the CPU scene, as plain block indexes.
std::vector<std::uint32_t> ReadCpuPieceMap(const CutScene& cpu_scene) {
  std::vector<std::uint32_t> piece_map;
  for (const grid::CellBlockIndex block : cpu_scene.batches->loaded_piece().block_in_whole_grid()) {
    piece_map.push_back(block.value);
  }
  return piece_map;
}

// The piece map of the batch loaded in the GPU scene, read back from the GPU.
std::vector<std::uint32_t> ReadGpuPieceMap(const CutScene& gpu_scene) {
  const grid::GridPiece& piece = gpu_scene.batches->loaded_piece();
  const std::vector<grid::CellBlockIndex> map_on_cpu = ReadAll(piece.block_in_whole_grid_buffer());
  std::vector<std::uint32_t> piece_map;
  piece_map.reserve(piece.grid().counts().cell_blocks);
  for (std::size_t loaded_block = 0; loaded_block < piece.grid().counts().cell_blocks; ++loaded_block) {
    piece_map.push_back(map_on_cpu[loaded_block].value);
  }
  return piece_map;
}

// Loads `batch` on both scenes, and says whether both loaded it.
[[nodiscard]] bool ApplyLoadOnBoth(CutScene& cpu_scene, CutScene& gpu_scene, std::uint32_t batch) {
  const std::expected<void, PressureFailure> cpu_loaded = LoadSolveBatch(nullptr, batch, *cpu_scene.batches);
  const std::expected<void, PressureFailure> gpu_loaded = LoadSolveBatch(nullptr, batch, *gpu_scene.batches);
  EXPECT_TRUE(cpu_loaded.has_value());
  EXPECT_TRUE(gpu_loaded.has_value());
  return cpu_loaded.has_value() && gpu_loaded.has_value() && cpu_scene.batches->loaded_batch() == batch
      && gpu_scene.batches->loaded_batch() == batch;
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ApplySolveBatches, OnGpu_SameCutAsCpu) {
  CutScene& cpu_scene = BuildSharedScene(RunOn::kCpu);
  CutScene& gpu_scene = BuildSharedScene(RunOn::kGpu);
  ASSERT_EQ(gpu_scene.batches->run_on(), RunOn::kGpu);
  ASSERT_EQ(cpu_scene.batches->batch_count(), kBatchCount);
  EXPECT_EQ(gpu_scene.batches->batch_count(), cpu_scene.batches->batch_count());
  EXPECT_EQ(gpu_scene.batches->blocks_per_range(), cpu_scene.batches->blocks_per_range());
  EXPECT_EQ(gpu_scene.batches->bound_grid_version().value, gpu_scene.grid.grid.version().value);
  std::vector<std::uint32_t> ranges;
  ResetSolveCopyReport(*cpu_scene.batches);
  ResetSolveCopyReport(*gpu_scene.batches);
  for (std::uint32_t batch = 0; batch < kBatchCount; ++batch) {
    EXPECT_EQ(gpu_scene.batches->range(batch).first_block, cpu_scene.batches->range(batch).first_block);
    EXPECT_EQ(gpu_scene.batches->range(batch).block_count, cpu_scene.batches->range(batch).block_count);
    ranges.push_back(gpu_scene.batches->range(batch).first_block);
    ranges.push_back(gpu_scene.batches->range(batch).block_count);
    // The load builds the same piece: the same blocks in the same order, the same range inside the piece.
    ASSERT_TRUE(ApplyLoadOnBoth(cpu_scene, gpu_scene, batch)) << "batch " << batch;
    const grid::GridPiece& cpu_piece = cpu_scene.batches->loaded_piece();
    const grid::GridPiece& gpu_piece = gpu_scene.batches->loaded_piece();
    EXPECT_EQ(gpu_piece.grid().counts().cell_blocks, cpu_piece.grid().counts().cell_blocks);
    EXPECT_EQ(gpu_piece.range().first_block, cpu_piece.range().first_block);
    EXPECT_EQ(gpu_piece.range().block_count, cpu_piece.range().block_count);
    EXPECT_EQ(gpu_piece.range_in_whole_grid().first_block, cpu_piece.range_in_whole_grid().first_block);
    EXPECT_EQ(ReadGpuPieceMap(gpu_scene), ReadCpuPieceMap(cpu_scene)) << "batch " << batch;
  }
  // The border list is read back at every load on the GPU, and counted as the CPU counts it.
  const SolveCopyReport& cpu_report = ReadSolveCopyReport(*cpu_scene.batches);
  const SolveCopyReport& gpu_report = ReadSolveCopyReport(*gpu_scene.batches);
  EXPECT_EQ(gpu_report.batch_loads, cpu_report.batch_loads);
  EXPECT_EQ(gpu_report.sweep_count, cpu_report.sweep_count);
  EXPECT_EQ(gpu_report.bytes_from_processor, cpu_report.bytes_from_processor);
  WriteResultDigest("ApplySolveBatches on the GPU, ranges", std::span<const std::uint32_t>(ranges));
}

// The loaded array of `Value` that the CPU's rule gives: loaded block b is whole block piece_map[b].
std::vector<double> BuildExpectedLoaded(
    const std::vector<double>& whole,
    const std::vector<std::uint32_t>& piece_map,
    std::uint32_t values_per_block
) {
  std::vector<double> loaded;
  for (const std::uint32_t whole_block : piece_map) {
    for (std::uint32_t place = 0; place < values_per_block; ++place) {
      loaded.push_back(whole[(std::size_t{whole_block} * values_per_block) + place]);
    }
  }
  return loaded;
}

// `count` doubles that count up from `first_value`, so no two places hold the same value.
// NOLINTNEXTLINE(bugprone-easily-swappable-parameters): a count and a value, each named for what it is.
std::vector<double> BuildCountingValues(std::size_t count, double first_value) {
  std::vector<double> values(count, 0.0);
  for (std::size_t index = 0; index < count; ++index) {
    values[index] = first_value + static_cast<double>(index);
  }
  return values;
}

// The first `count` values of a GPU array.
std::vector<double> ReadFirstValues(const Buffer<double>& values, std::size_t count) {
  std::vector<double> all = ReadAll(values);
  all.resize(count);
  return all;
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(WriteBatchValues, OnGpu_LoadedEqualsWholeThroughTheMap) {
  CutScene& cpu_scene = BuildSharedScene(RunOn::kCpu);
  CutScene& gpu_scene = BuildSharedScene(RunOn::kGpu);
  for (std::uint32_t batch = 0; batch < kBatchCount; ++batch) {
    ASSERT_TRUE(ApplyLoadOnBoth(cpu_scene, gpu_scene, batch));
    const std::vector<std::uint32_t> piece_map = ReadCpuPieceMap(cpu_scene);
    ASSERT_EQ(ReadGpuPieceMap(gpu_scene), piece_map);
    for (const std::uint32_t values_per_block : kValuesPerBlockKinds) {
      const std::vector<double> whole_values = BuildCountingValues(std::size_t{kBlockCount} * values_per_block, 0.5);
      const std::vector<double> expected_loaded = BuildExpectedLoaded(whole_values, piece_map, values_per_block);
      const std::uint64_t loaded_bytes = expected_loaded.size() * sizeof(double);
      const Buffer<double> whole_in_cpu_memory = BuildBufferHolding(RunOn::kCpu, whole_values);
      const Buffer<double> whole_on_gpu = BuildBufferHolding(RunOn::kGpu, whole_values);

      // A whole array in CPU memory: the loaded blocks cross as one slice, and no more bytes than the blocks'.
      Buffer<double> loaded_from_cpu = BuildBufferHolding(
          RunOn::kGpu,
          std::vector<double>(std::size_t{kMaxLoadedBlocks} * values_per_block, kUntouched)
      );
      ResetSolveCopyReport(*gpu_scene.batches);
      ASSERT_TRUE(
          WriteBatchValues(whole_in_cpu_memory, values_per_block, *gpu_scene.batches, loaded_from_cpu).has_value()
      );
      const SolveCopyReport after_cpu_whole = ReadSolveCopyReport(*gpu_scene.batches);
      EXPECT_EQ(after_cpu_whole.bytes_to_processor, loaded_bytes) << values_per_block << " values per block";
      EXPECT_LT(after_cpu_whole.bytes_to_processor, whole_values.size() * sizeof(double));
      EXPECT_EQ(after_cpu_whole.bytes_from_processor, 0U);
      EXPECT_EQ(after_cpu_whole.bytes_within_processor, 0U);
      const std::vector<double> loaded_values_from_cpu = ReadFirstValues(loaded_from_cpu, expected_loaded.size());
      EXPECT_EQ(ToBits(loaded_values_from_cpu), ToBits(expected_loaded)) << values_per_block << " values per block";

      // A whole array on the GPU: gathered by one GPU function, nothing crosses.
      Buffer<double> loaded_from_gpu = BuildBufferHolding(
          RunOn::kGpu,
          std::vector<double>(std::size_t{kMaxLoadedBlocks} * values_per_block, kUntouched)
      );
      ResetSolveCopyReport(*gpu_scene.batches);
      ASSERT_TRUE(WriteBatchValues(whole_on_gpu, values_per_block, *gpu_scene.batches, loaded_from_gpu).has_value());
      const SolveCopyReport after_gpu_whole = ReadSolveCopyReport(*gpu_scene.batches);
      EXPECT_EQ(after_gpu_whole.bytes_to_processor, 0U);
      EXPECT_EQ(after_gpu_whole.bytes_from_processor, 0U);
      EXPECT_EQ(after_gpu_whole.bytes_within_processor, loaded_bytes) << values_per_block << " values per block";
      const std::vector<double> loaded_values_from_gpu = ReadFirstValues(loaded_from_gpu, expected_loaded.size());
      EXPECT_EQ(ToBits(loaded_values_from_gpu), ToBits(expected_loaded)) << values_per_block << " values per block";

      // The values after the loaded blocks are not written by either form.
      const std::vector<double> all_from_gpu = ReadAll(loaded_from_gpu);
      for (std::size_t index = expected_loaded.size(); index < all_from_gpu.size(); ++index) {
        EXPECT_EQ(all_from_gpu[index], kUntouched);
      }
      WriteResultDigest(
          "WriteBatchValues on the GPU, batch " + std::to_string(batch) + ", " + std::to_string(values_per_block)
              + " values per block",
          std::span<const double>(loaded_values_from_gpu)
      );
    }
  }
}

// The same gather of one-byte values: the GPU function copies bytes, so every streamed type is one function.
TEST(WriteBatchValues, OnGpuOneByteValues_LoadedEqualsWholeThroughTheMap) {
  CutScene& cpu_scene = BuildSharedScene(RunOn::kCpu);
  CutScene& gpu_scene = BuildSharedScene(RunOn::kGpu);
  ASSERT_TRUE(ApplyLoadOnBoth(cpu_scene, gpu_scene, 2));
  const std::vector<std::uint32_t> piece_map = ReadCpuPieceMap(cpu_scene);
  std::vector<std::uint8_t> whole_values(std::size_t{kBlockCount} * 64, 0);
  for (std::size_t index = 0; index < whole_values.size(); ++index) {
    whole_values[index] = static_cast<std::uint8_t>((index * 7) + 3);
  }
  const Buffer<std::uint8_t> whole_on_gpu = BuildBufferHolding(RunOn::kGpu, whole_values);
  Buffer<std::uint8_t> loaded =
      BuildBufferHolding(RunOn::kGpu, std::vector<std::uint8_t>(std::size_t{kMaxLoadedBlocks} * 64, 0));
  ASSERT_TRUE(WriteBatchValues(whole_on_gpu, 64, *gpu_scene.batches, loaded).has_value());
  const std::vector<std::uint8_t> loaded_values = ReadAll(loaded);
  for (std::size_t loaded_block = 0; loaded_block < piece_map.size(); ++loaded_block) {
    for (std::size_t place = 0; place < 64; ++place) {
      EXPECT_EQ(
          loaded_values[(loaded_block * 64) + place],
          whole_values[(std::size_t{piece_map[loaded_block]} * 64) + place]
      );
    }
  }
}

// Counts of values of one array that a read back changed outside the range.
std::size_t ComputeChangedCountOutsideRange(
    const std::vector<double>& whole_after,
    const grid::CellBlockRange& range,
    std::uint32_t values_per_block
) {
  std::size_t changed = 0;
  for (std::size_t place = 0; place < whole_after.size(); ++place) {
    const std::size_t block = place / values_per_block;
    const bool is_in_range = block >= range.first_block && block < std::size_t{range.first_block} + range.block_count;
    changed += (!is_in_range && whole_after[place] != kUntouched) ? 1 : 0;
  }
  return changed;
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ReadBatchValues, OnGpu_WritesRangeBlocksOnly) {
  CutScene& cpu_scene = BuildSharedScene(RunOn::kCpu);
  CutScene& gpu_scene = BuildSharedScene(RunOn::kGpu);
  for (std::uint32_t batch = 0; batch < kBatchCount; ++batch) {
    ASSERT_TRUE(ApplyLoadOnBoth(cpu_scene, gpu_scene, batch));
    const grid::CellBlockRange range = gpu_scene.batches->range(batch);
    const std::vector<std::uint32_t> piece_map = ReadCpuPieceMap(cpu_scene);
    for (const std::uint32_t values_per_block : kValuesPerBlockKinds) {
      const std::vector<double> loaded_values =
          BuildCountingValues(std::size_t{kMaxLoadedBlocks} * values_per_block, 1000.0);
      const Buffer<double> loaded = BuildBufferHolding(RunOn::kGpu, loaded_values);
      const std::vector<double> untouched_values(std::size_t{kBlockCount} * values_per_block, kUntouched);
      const std::uint64_t range_bytes = std::uint64_t{range.block_count} * values_per_block * sizeof(double);

      // The whole array of the CPU scene's rule: the range's blocks hold the loaded values of the range's loaded
      // blocks.
      std::vector<double> expected_whole = untouched_values;
      const std::uint32_t first_loaded_block = gpu_scene.batches->loaded_piece().range().first_block;
      for (std::uint32_t block_in_range = 0; block_in_range < range.block_count; ++block_in_range) {
        ASSERT_EQ(piece_map[first_loaded_block + block_in_range], range.first_block + block_in_range);
        for (std::uint32_t place = 0; place < values_per_block; ++place) {
          expected_whole[(std::size_t{range.first_block + block_in_range} * values_per_block) + place] =
              loaded_values[(std::size_t{first_loaded_block + block_in_range} * values_per_block) + place];
        }
      }

      Buffer<double> whole_in_cpu_memory = BuildBufferHolding(RunOn::kCpu, untouched_values);
      ResetSolveCopyReport(*gpu_scene.batches);
      ASSERT_TRUE(ReadBatchValues(loaded, values_per_block, *gpu_scene.batches, whole_in_cpu_memory).has_value());
      const SolveCopyReport after_cpu_whole = ReadSolveCopyReport(*gpu_scene.batches);
      EXPECT_EQ(after_cpu_whole.bytes_from_processor, range_bytes);
      EXPECT_EQ(after_cpu_whole.bytes_to_processor, 0U);
      EXPECT_EQ(after_cpu_whole.bytes_within_processor, 0U);
      const std::vector<double> whole_values_from_cpu = ReadAll(whole_in_cpu_memory);
      EXPECT_EQ(ToBits(whole_values_from_cpu), ToBits(expected_whole)) << "batch " << batch;
      EXPECT_EQ(ComputeChangedCountOutsideRange(whole_values_from_cpu, range, values_per_block), 0U);

      Buffer<double> whole_on_gpu = BuildBufferHolding(RunOn::kGpu, untouched_values);
      ResetSolveCopyReport(*gpu_scene.batches);
      ASSERT_TRUE(ReadBatchValues(loaded, values_per_block, *gpu_scene.batches, whole_on_gpu).has_value());
      const SolveCopyReport after_gpu_whole = ReadSolveCopyReport(*gpu_scene.batches);
      EXPECT_EQ(after_gpu_whole.bytes_from_processor, 0U);
      EXPECT_EQ(after_gpu_whole.bytes_to_processor, 0U);
      EXPECT_EQ(after_gpu_whole.bytes_within_processor, range_bytes);
      const std::vector<double> whole_values_from_gpu = ReadAll(whole_on_gpu);
      EXPECT_EQ(ToBits(whole_values_from_gpu), ToBits(expected_whole)) << "batch " << batch;
      WriteResultDigest(
          "ReadBatchValues on the GPU, batch " + std::to_string(batch) + ", " + std::to_string(values_per_block)
              + " values per block",
          std::span<const double>(whole_values_from_gpu)
      );
    }
  }
}

// Items per whole block: 0 to 5, by the block's index.
std::uint32_t ComputeItemCountOfBlock(std::uint32_t block) {
  return block % 6;
}

// The begin offsets of the whole array, and its items: the item at whole index i holds i + 1.
struct WholeGroups {
  std::vector<std::uint32_t> begin_of_block;
  std::vector<std::uint32_t> items;
};

WholeGroups BuildWholeGroups() {
  WholeGroups groups;
  groups.begin_of_block.push_back(0);
  for (std::uint32_t block = 0; block < kBlockCount; ++block) {
    groups.begin_of_block.push_back(groups.begin_of_block.back() + ComputeItemCountOfBlock(block));
  }
  for (std::uint32_t item = 0; item < groups.begin_of_block.back(); ++item) {
    groups.items.push_back(item + 1);
  }
  return groups;
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(WriteBatchGroups, OnGpu_ItemsOfLoadedBlocksInPieceOrder) {
  CutScene& cpu_scene = BuildSharedScene(RunOn::kCpu);
  CutScene& gpu_scene = BuildSharedScene(RunOn::kGpu);
  const WholeGroups groups = BuildWholeGroups();
  const Buffer<std::uint32_t> whole_items = BuildBufferHolding(RunOn::kCpu, groups.items);
  const Buffer<std::uint32_t> whole_begin = BuildBufferHolding(RunOn::kCpu, groups.begin_of_block);
  for (std::uint32_t batch = 0; batch < kBatchCount; ++batch) {
    ASSERT_TRUE(ApplyLoadOnBoth(cpu_scene, gpu_scene, batch));
    Buffer<std::uint32_t> cpu_items =
        BuildBufferHolding(RunOn::kCpu, std::vector<std::uint32_t>(std::size_t{kMaxLoadedBlocks} * 5, 0));
    Buffer<std::uint32_t> cpu_begin =
        BuildBufferHolding(RunOn::kCpu, std::vector<std::uint32_t>(kMaxLoadedBlocks + 1, 0));
    Buffer<std::uint32_t> gpu_items =
        BuildBufferHolding(RunOn::kGpu, std::vector<std::uint32_t>(std::size_t{kMaxLoadedBlocks} * 5, 0));
    Buffer<std::uint32_t> gpu_begin =
        BuildBufferHolding(RunOn::kGpu, std::vector<std::uint32_t>(kMaxLoadedBlocks + 1, 0));
    const std::expected<std::uint32_t, PressureFailure> cpu_count =
        WriteBatchGroups(whole_items, whole_begin, *cpu_scene.batches, cpu_items, cpu_begin);
    ResetSolveCopyReport(*gpu_scene.batches);
    const std::expected<std::uint32_t, PressureFailure> gpu_count =
        WriteBatchGroups(whole_items, whole_begin, *gpu_scene.batches, gpu_items, gpu_begin);
    ASSERT_TRUE(cpu_count.has_value());
    ASSERT_TRUE(gpu_count.has_value());
    EXPECT_EQ(*gpu_count, *cpu_count);
    const std::uint32_t loaded_block_count = gpu_scene.batches->loaded_piece().grid().counts().cell_blocks;
    EXPECT_EQ(
        ReadSolveCopyReport(*gpu_scene.batches).bytes_to_processor,
        (std::uint64_t{*gpu_count} + loaded_block_count + 1) * sizeof(std::uint32_t)
    );
    // The loaded begin offsets and items are the first loaded_block_count + 1 and *count entries of each array.
    std::vector<std::uint32_t> gpu_begin_values = ReadAll(gpu_begin);
    std::vector<std::uint32_t> cpu_begin_values = ReadAll(cpu_begin);
    gpu_begin_values.resize(std::size_t{loaded_block_count} + 1);
    cpu_begin_values.resize(std::size_t{loaded_block_count} + 1);
    EXPECT_EQ(gpu_begin_values, cpu_begin_values) << "batch " << batch;
    std::vector<std::uint32_t> gpu_item_values = ReadAll(gpu_items);
    std::vector<std::uint32_t> cpu_item_values = ReadAll(cpu_items);
    gpu_item_values.resize(*gpu_count);
    cpu_item_values.resize(*cpu_count);
    EXPECT_EQ(gpu_item_values, cpu_item_values) << "batch " << batch;

    // The read back: the loaded items change to 5000 + loaded index, and only the range's blocks' items come back.
    std::vector<std::uint32_t> changed_items(std::size_t{kMaxLoadedBlocks} * 5, 0);
    for (std::size_t item = 0; item < changed_items.size(); ++item) {
      changed_items[item] = 5000 + static_cast<std::uint32_t>(item);
    }
    const Buffer<std::uint32_t> changed_gpu_items = BuildBufferHolding(RunOn::kGpu, changed_items);
    const Buffer<std::uint32_t> changed_cpu_items = BuildBufferHolding(RunOn::kCpu, changed_items);
    Buffer<std::uint32_t> cpu_whole =
        BuildBufferHolding(RunOn::kCpu, std::vector<std::uint32_t>(groups.items.size(), 0));
    Buffer<std::uint32_t> gpu_whole =
        BuildBufferHolding(RunOn::kCpu, std::vector<std::uint32_t>(groups.items.size(), 0));
    ResetSolveCopyReport(*cpu_scene.batches);
    ASSERT_TRUE(ReadBatchGroups(changed_cpu_items, cpu_begin, *cpu_scene.batches, cpu_whole, whole_begin).has_value());
    ResetSolveCopyReport(*gpu_scene.batches);
    ASSERT_TRUE(ReadBatchGroups(changed_gpu_items, gpu_begin, *gpu_scene.batches, gpu_whole, whole_begin).has_value());
    EXPECT_EQ(ReadAll(gpu_whole), ReadAll(cpu_whole)) << "batch " << batch;
    const grid::CellBlockRange range = gpu_scene.batches->range(batch);
    const std::uint64_t range_items =
        groups.begin_of_block[range.first_block + range.block_count] - groups.begin_of_block[range.first_block];
    // The loaded begin offsets are built on the CPU, so only the range's items come back, as on the CPU.
    EXPECT_EQ(ReadSolveCopyReport(*gpu_scene.batches).bytes_from_processor, range_items * sizeof(std::uint32_t));
    EXPECT_EQ(
        ReadSolveCopyReport(*gpu_scene.batches).bytes_from_processor,
        ReadSolveCopyReport(*cpu_scene.batches).bytes_from_processor
    );
    WriteResultDigest(
        "WriteBatchGroups on the GPU, batch " + std::to_string(batch),
        std::span<const std::uint32_t>(gpu_item_values.data(), *gpu_count)
    );
  }
}

// Groups whose whole arrays are on the GPU are not streamed: the CPU is where they live.
TEST(WriteBatchGroups, OnGpuWithWholeArraysOnTheGpu_IsBadInput) {
  CutScene& cpu_scene = BuildSharedScene(RunOn::kCpu);
  CutScene& gpu_scene = BuildSharedScene(RunOn::kGpu);
  ASSERT_TRUE(ApplyLoadOnBoth(cpu_scene, gpu_scene, 0));
  const WholeGroups groups = BuildWholeGroups();
  const Buffer<std::uint32_t> whole_items = BuildBufferHolding(RunOn::kGpu, groups.items);
  const Buffer<std::uint32_t> whole_begin = BuildBufferHolding(RunOn::kGpu, groups.begin_of_block);
  Buffer<std::uint32_t> loaded_items =
      BuildBufferHolding(RunOn::kGpu, std::vector<std::uint32_t>(std::size_t{kMaxLoadedBlocks} * 5, 0));
  Buffer<std::uint32_t> loaded_begin =
      BuildBufferHolding(RunOn::kGpu, std::vector<std::uint32_t>(kMaxLoadedBlocks + 1, 0));
  const std::expected<std::uint32_t, PressureFailure> written =
      WriteBatchGroups(whole_items, whole_begin, *gpu_scene.batches, loaded_items, loaded_begin);
  ASSERT_FALSE(written.has_value());
  EXPECT_EQ(written.error().error, PressureError::kBadInput);
}

// A whole array on the GPU in a CPU run, or a loaded array in CPU memory in a GPU run, is not one the batches'
// processor can copy between.
TEST(WriteBatchValues, OnGpuWithTheLoadedArrayInCpuMemory_IsBadInput) {
  CutScene& cpu_scene = BuildSharedScene(RunOn::kCpu);
  CutScene& gpu_scene = BuildSharedScene(RunOn::kGpu);
  ASSERT_TRUE(ApplyLoadOnBoth(cpu_scene, gpu_scene, 0));
  const Buffer<double> whole = BuildBufferHolding(RunOn::kCpu, std::vector<double>(std::size_t{kBlockCount} * 64, 1.0));
  Buffer<double> loaded_in_cpu_memory =
      BuildBufferHolding(RunOn::kCpu, std::vector<double>(std::size_t{kMaxLoadedBlocks} * 64, 0.0));
  const std::expected<void, PressureFailure> written =
      WriteBatchValues(whole, 64, *gpu_scene.batches, loaded_in_cpu_memory);
  ASSERT_FALSE(written.has_value());
  EXPECT_EQ(written.error().error, PressureError::kBadInput);
  const Buffer<double> whole_on_gpu =
      BuildBufferHolding(RunOn::kGpu, std::vector<double>(std::size_t{kBlockCount} * 64, 1.0));
  Buffer<double> loaded_on_gpu =
      BuildBufferHolding(RunOn::kGpu, std::vector<double>(std::size_t{kMaxLoadedBlocks} * 64, 0.0));
  const std::expected<void, PressureFailure> cpu_written =
      WriteBatchValues(whole_on_gpu, 64, *cpu_scene.batches, loaded_on_gpu);
  ASSERT_FALSE(cpu_written.has_value());
  EXPECT_EQ(cpu_written.error().error, PressureError::kBadInput);
}

// The partials of 64 groups-in-blocks of the second GPU function, against the left-to-right sum on the CPU, bit for
// bit. Partial p has 1 + (p * 5) % 9 members: the places of block p at stride 7 from place p % 11 (not ascending once
// the stride wraps the block), and the values alternate between 1e16 and magnitudes near 1, so the order of the
// additions shows in the bits.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(WriteGroupPartialsOnGpu, OnGpu_MatchesTheLeftToRightSum) {
  constexpr std::uint32_t kPartialCount = 64;
  constexpr std::uint32_t kPlacesInBlock = 64;
  std::vector<double> values(std::size_t{kPartialCount} * kPlacesInBlock, 0.0);
  for (std::size_t place = 0; place < values.size(); ++place) {
    const double sign = place % 2 == 0 ? 1.0 : -1.0;
    const double magnitude = place % 3 == 0 ? 1e16 : (1.0 + (static_cast<double>(place % 5) * 0.125));
    values[place] = sign * magnitude;
  }
  std::vector<std::uint32_t> member_place;
  std::vector<std::uint32_t> first_entry_of_partial = {0};
  for (std::uint32_t partial = 0; partial < kPartialCount; ++partial) {
    const std::uint32_t member_count = 1 + ((partial * 5) % 9);
    for (std::uint32_t member = 0; member < member_count; ++member) {
      member_place.push_back((partial * kPlacesInBlock) + (((partial % 11) + (member * 7)) % kPlacesInBlock));
    }
    first_entry_of_partial.push_back(static_cast<std::uint32_t>(member_place.size()));
  }
  std::vector<double> expected(kPartialCount, 0.0);
  for (std::uint32_t partial = 0; partial < kPartialCount; ++partial) {
    double sum = 0.0;
    for (std::uint32_t entry = first_entry_of_partial[partial]; entry < first_entry_of_partial[partial + 1]; ++entry) {
      sum += values[member_place[entry]];
    }
    expected[partial] = sum;
  }
  const Buffer<double> gpu_values = BuildBufferHolding(RunOn::kGpu, values);
  const Buffer<std::uint32_t> gpu_member_place = BuildBufferHolding(RunOn::kGpu, member_place);
  const Buffer<std::uint32_t> gpu_first_entry = BuildBufferHolding(RunOn::kGpu, first_entry_of_partial);
  Buffer<double> gpu_partials = BuildBufferHolding(RunOn::kGpu, std::vector<double>(kPartialCount, kUntouched));
  ASSERT_EQ(
      WriteGroupPartialsOnGpu(
          gpu_values.data(),
          gpu_member_place.data(),
          gpu_first_entry.data(),
          kPartialCount,
          gpu_partials.data()
      ),
      RunOnCallStatus::kDone
  );
  const std::vector<double> gpu_result = ReadAll(gpu_partials);
  EXPECT_EQ(ToBits(gpu_result), ToBits(expected));
  WriteResultDigest("WriteGroupPartialsOnGpu, 64 partials", std::span<const double>(gpu_result));
}

// A GPU run of the same loads and copies twice gives the same bytes: the cut again, the loaded array again.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(WriteBatchValues, OnGpuTwice_SameFields) {
  CutScene& gpu_scene = BuildSharedScene(RunOn::kGpu);
  const std::vector<double> whole_values = BuildCountingValues(std::size_t{kBlockCount} * 64, 0.5);
  const Buffer<double> whole_on_gpu = BuildBufferHolding(RunOn::kGpu, whole_values);
  std::vector<std::vector<double>> runs;
  for (int run = 0; run < 2; ++run) {
    ASSERT_TRUE(ApplySolveBatches(gpu_scene.grid.grid, *gpu_scene.batches).has_value());
    ASSERT_EQ(gpu_scene.batches->batch_count(), kBatchCount);
    ASSERT_TRUE(LoadSolveBatch(nullptr, 1, *gpu_scene.batches).has_value());
    Buffer<double> loaded =
        BuildBufferHolding(RunOn::kGpu, std::vector<double>(std::size_t{kMaxLoadedBlocks} * 64, kUntouched));
    ASSERT_TRUE(WriteBatchValues(whole_on_gpu, 64, *gpu_scene.batches, loaded).has_value());
    runs.push_back(ReadAll(loaded));
  }
  EXPECT_EQ(ToBits(runs[0]), ToBits(runs[1]));
  EXPECT_NE(runs[0], std::vector<double>(runs[0].size(), kUntouched));
  WriteResultDigest("WriteBatchValues on the GPU twice, batch 1", std::span<const double>(runs[1]));
}

}  // namespace
}  // namespace fluidity::pressure
