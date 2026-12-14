// Proves that the shared header pressure/solve_batches_steps.h compiles as GPU code: label no_gpu.
//
// The GPU function below is never launched. Compiling it in the CUDA container makes the CUDA compiler read the
// functions of the header in GPU code. A shared header that includes a CPU-only header fails to compile in the CUDA
// container. That compile is the proof; the test only takes the function's address, which needs no GPU.

#include <gtest/gtest.h>

#include <cstdint>

#include "fluidity/pressure/solve_batches_steps.h"

namespace fluidity::pressure {
namespace {

// One thread per loaded block: gathers the values of block block_in_whole_grid[block] of `whole_values` into loaded
// block `block`, then the items of the same blocks, and writes the begin offsets with the first thread.
__global__ void CopyLoadedBlocks(
    const double* whole_values,
    const std::uint32_t* whole_begin_of_block,
    const std::uint32_t* block_in_whole_grid,
    std::uint32_t loaded_block_count,
    double* loaded_values,
    std::uint32_t* loaded_begin_of_block,
    double* loaded_items
) {
  const std::uint32_t block = threadIdx.x;
  CopyBlockValues(whole_values, block_in_whole_grid[block], 64, block, loaded_values);
  if (block == 0) {
    ApplyLoadedBeginOffsets(whole_begin_of_block, block_in_whole_grid, loaded_block_count, loaded_begin_of_block);
    CopyLoadedItems(
        whole_values,
        whole_begin_of_block,
        block_in_whole_grid,
        loaded_block_count,
        loaded_begin_of_block,
        loaded_items
    );
    CopyLoadedValues(whole_values, block_in_whole_grid, loaded_block_count, 64, loaded_values);
  }
}

// One thread per loaded value: the bytes of the value from the whole block the piece map names.
__global__ void CopyLoadedValueBytes(
    const std::uint8_t* whole_bytes,
    const std::uint32_t* block_in_whole_grid,
    std::uint64_t loaded_value_count,
    std::uint8_t* loaded_bytes
) {
  const std::uint64_t loaded_value = threadIdx.x;
  if (loaded_value < loaded_value_count) {
    CopyLoadedValueBytesAt(whole_bytes, block_in_whole_grid, 64, sizeof(double), loaded_value, loaded_bytes);
  }
}

// One thread per partial: the sum of one group's members inside one block.
__global__ void WriteGroupPartials(
    const double* values,
    const std::uint32_t* member_place,
    const std::uint32_t* first_entry_of_partial,
    double* partials
) {
  const std::uint32_t partial = threadIdx.x;
  partials[partial] = ComputeGroupPartialAt(values, member_place, first_entry_of_partial, partial);
}

TEST(CopyLoadedBlocks, BuiltForTheGpu_HasAnAddress) {
  const auto function_address = &CopyLoadedBlocks;
  EXPECT_NE(function_address, nullptr);
}

TEST(CopyLoadedValueBytes, BuiltForTheGpu_HasAnAddress) {
  const auto function_address = &CopyLoadedValueBytes;
  EXPECT_NE(function_address, nullptr);
}

TEST(WriteGroupPartials, BuiltForTheGpu_HasAnAddress) {
  const auto function_address = &WriteGroupPartials;
  EXPECT_NE(function_address, nullptr);
}

}  // namespace
}  // namespace fluidity::pressure
