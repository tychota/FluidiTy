// Proves that the shared header viscosity/viscous_push_steps.h compiles as GPU code: label no_gpu.
//
// The GPU function below is never launched. Compiling it in the CUDA container makes the CUDA compiler generate GPU
// code for the three steps of the viscous push: the point rate with its known part, the partials of one cell block and
// one solid's number from the partials. The CUDA compiler generates GPU code for a shared function only where GPU code
// uses it, so each function is used here once. A shared header that includes a CPU-only header fails to compile in the
// CUDA container. That compile is the proof; the test only takes the function's address, which needs no GPU.

#include <gtest/gtest.h>

#include <cstdint>

#include "fluidity/viscosity/viscous_push_steps.h"

namespace fluidity::viscosity {
namespace {

// Runs the three steps on the items of `call` and writes a number that depends on each result to `output`.
__global__ void ComputeWithEverySharedPushStep(const ViscosityPassCall call, double* partials, double* output) {
  output[0] = ComputePointRateWithKnownPart(call, 0);
  output[1] = static_cast<double>(ApplySolidPushPartialsOfBlock(call, 0, partials));
  output[2] = ComputeSolidPushValue(partials, call.block_count, 1, 0, 0);
  output[3] = static_cast<double>(ApplyPushBlockAt(call, 0, partials));
  output[4] = static_cast<double>(ApplyPushValueAt(call, partials, output, 0));
  output[5] = static_cast<double>(FindPushFailureOfKey(call, partials, 0).error);
}

TEST(ComputeWithEverySharedPushStep, BuiltForTheGpu_HasAnAddress) {
  const auto function_address = &ComputeWithEverySharedPushStep;
  EXPECT_NE(function_address, nullptr);
}

}  // namespace
}  // namespace fluidity::viscosity
