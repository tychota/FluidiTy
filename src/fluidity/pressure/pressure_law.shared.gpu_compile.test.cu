// Proves that the shared header pressure/pressure_law.h compiles as GPU code: label no_gpu.
//
// The GPU function below is never launched. Compiling it in the CUDA container makes the CUDA compiler generate GPU
// code for the pressure law, which GPU code calls when it reads the pressure of a liquid cell. The CUDA compiler
// generates GPU code for a shared function only where GPU code uses it, so it is used here once. A shared header
// that includes a CPU-only header fails to compile in the CUDA container. That compile is the proof; the test only
// takes the function's address, which needs no GPU.

#include <gtest/gtest.h>

#include "fluidity/pressure/pressure_law.h"

namespace fluidity::pressure {
namespace {

// Writes the density, the stiffness and the error of the law at `pressure_above_atmosphere` (Pa) to `output`.
__global__ void ComputeWithEverySharedPressureLawFunction(const PressureLaw* law, double* output) {
  PressureLawState state;
  const PressureError error = ComputePressureLawState(law[0], output[0], &state);
  output[0] = state.volume_ratio + state.density + state.bulk_stiffness + static_cast<double>(error);
}

TEST(ComputeWithEverySharedPressureLawFunction, BuiltForTheGpu_HasAnAddress) {
  const auto function_address = &ComputeWithEverySharedPressureLawFunction;
  EXPECT_NE(function_address, nullptr);
}

}  // namespace
}  // namespace fluidity::pressure
