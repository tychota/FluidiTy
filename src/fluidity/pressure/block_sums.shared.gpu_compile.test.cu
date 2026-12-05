// Proves that the shared header pressure/block_sums_steps.h compiles as GPU code: label no_gpu.
//
// The GPU function below is never launched. Compiling it in the CUDA container makes the CUDA compiler read both
// functions of the header in GPU code. A shared header that includes a CPU-only header fails to compile in the CUDA
// container. That compile is the proof; the test only takes the function's address, which needs no GPU.

#include <gtest/gtest.h>

#include <cstdint>

#include "fluidity/pressure/block_sums_steps.h"

namespace fluidity::pressure {
namespace {

// One thread per block: writes the partial of block `block` of `values` to block_partials[block].
__global__ void WriteBlockPartials(
    const double* values,
    const std::uint32_t* member_place,
    std::uint32_t values_per_block,
    double* block_partials
) {
  const std::uint32_t block = threadIdx.x;
  block_partials[block] = ComputeBlockPartial(values, values_per_block, block)
      + ComputeGroupBlockPartial(values, member_place, 0, values_per_block);
}

TEST(WriteBlockPartials, BuiltForTheGpu_HasAnAddress) {
  const auto function_address = &WriteBlockPartials;
  EXPECT_NE(function_address, nullptr);
}

}  // namespace
}  // namespace fluidity::pressure
