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

TEST(CopyLoadedBlocks, BuiltForTheGpu_HasAnAddress) {
  const auto function_address = &CopyLoadedBlocks;
  EXPECT_NE(function_address, nullptr);
}

}  // namespace
}  // namespace fluidity::pressure
