// Proves that the shared header viscosity/viscosity_error.h compiles as GPU code: label no_gpu.
//
// The GPU function below is never launched. Compiling it in the CUDA container makes the CUDA compiler generate GPU
// code for ViscosityFailure, which GPU code fills and the CPU reads back. The CUDA compiler generates GPU code for a
// shared function only where GPU code uses it, so the type is used here once. A shared header that includes a
// CPU-only header fails to compile in the CUDA container. That compile is the proof; the test only takes the
// function's address, which needs no GPU.

#include <gtest/gtest.h>

#include "fluidity/viscosity/viscosity_error.h"

namespace fluidity::viscosity {
namespace {

// Writes a failure to `failure`.
__global__ void ComputeWithEverySharedViscosityValue(ViscosityFailure* failure) {
  failure->error = ViscosityError::kOutOfMemory;
  failure->cell_index = {.value = 0};
  failure->face_piece_index = {.value = 1};
  failure->magnitude = 2.0;
  failure->limit = 1.0;
}

TEST(ComputeWithEverySharedViscosityValue, BuiltForTheGpu_HasAnAddress) {
  const auto function_address = &ComputeWithEverySharedViscosityValue;
  EXPECT_NE(function_address, nullptr);
}

}  // namespace
}  // namespace fluidity::viscosity
