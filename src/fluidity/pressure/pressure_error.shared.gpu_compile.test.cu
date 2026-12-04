// Proves that the shared header pressure/pressure_error.h compiles as GPU code: label no_gpu.
//
// The GPU function below is never launched. Compiling it in the CUDA container makes the CUDA compiler generate GPU
// code for PressureFailure, which GPU code fills and the CPU reads back. The CUDA compiler generates GPU code for a
// shared function only where GPU code uses it, so the type is used here once. A shared header that includes a
// CPU-only header fails to compile in the CUDA container. That compile is the proof; the test only takes the
// function's address, which needs no GPU.

#include <gtest/gtest.h>

#include "fluidity/pressure/pressure_error.h"

namespace fluidity::pressure {
namespace {

// Writes a failure to `failure`.
__global__ void ComputeWithEverySharedPressureValue(PressureFailure* failure) {
  failure->error = PressureError::kOutOfMemory;
  failure->cell_index = {.value = 0};
  failure->face_piece_index = {.value = 1};
  failure->magnitude = 2.0;
  failure->limit = 1.0;
}

TEST(ComputeWithEverySharedPressureValue, BuiltForTheGpu_HasAnAddress) {
  const auto function_address = &ComputeWithEverySharedPressureValue;
  EXPECT_NE(function_address, nullptr);
}

}  // namespace
}  // namespace fluidity::pressure
