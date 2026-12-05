// Proves that the shared header pressure/label_propagation.h compiles as GPU code: label no_gpu.
//
// The GPU function below is never launched. Compiling it in the CUDA container makes the CUDA compiler generate GPU
// code for the two label steps, which the GPU half of the air pocket search runs once per item. The CUDA compiler
// generates GPU code for a shared function only where GPU code uses it, so each is used here once. A shared header
// that includes a CPU-only header fails to compile in the CUDA container. That compile is the proof; the test only
// takes the function's address, which needs no GPU.

#include <gtest/gtest.h>

#include <cstdint>

#include "fluidity/pressure/label_propagation.h"

namespace fluidity::pressure {
namespace {

// Applies both steps to item `item` of `labels`, joined to the items in `joined_items`, and writes 1 to `changed` when
// either lowered the label.
__global__ void ApplyEveryLabelStep(
    std::uint32_t* labels,
    std::uint32_t item,
    const std::uint32_t* joined_items,
    std::uint32_t joined_count,
    std::uint32_t* changed
) {
  const bool is_smallest_applied = ApplySmallestLabel(labels, item, joined_items, joined_count);
  const bool is_jump_applied = ApplyPointerJump(labels, item);
  *changed = (is_smallest_applied || is_jump_applied) ? 1U : 0U;
}

TEST(ApplyEveryLabelStep, BuiltForTheGpu_HasAnAddress) {
  const auto function_address = &ApplyEveryLabelStep;
  EXPECT_NE(function_address, nullptr);
}

}  // namespace
}  // namespace fluidity::pressure
