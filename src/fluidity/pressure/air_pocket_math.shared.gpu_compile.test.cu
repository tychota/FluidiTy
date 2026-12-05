// Proves that the shared header pressure/air_pocket_math.h compiles as GPU code: label no_gpu.
//
// The GPU function below is never launched. Compiling it in the CUDA container makes the CUDA compiler generate GPU
// code for the gas law of an air pocket, which GPU code calls when it reads the pressure of a pocket. The CUDA
// compiler generates GPU code for a shared function only where GPU code uses it, so each is used here once. A shared
// header that includes a CPU-only header fails to compile in the CUDA container. That compile is the proof; the test
// only takes the function's address, which needs no GPU.

#include <gtest/gtest.h>

#include "fluidity/pressure/air_pocket_math.h"

namespace fluidity::pressure {
namespace {

// Writes the pressure, the gas amount, the equivalent radius and the step limit of one pocket to `output`.
__global__ void ComputeWithEverySharedAirPocketFunction(double* output) {
  const double pressure = ComputeAirPocketPressure(output[0], output[1], output[2], output[3]);
  output[0] = pressure + ComputeGasAmount(output[2], pressure, output[3]) + ComputeEquivalentRadius(output[2])
      + ComputeAirPocketStepLimit(output[0], output[1], pressure, output[3]);
}

TEST(ComputeWithEverySharedAirPocketFunction, BuiltForTheGpu_HasAnAddress) {
  const auto function_address = &ComputeWithEverySharedAirPocketFunction;
  EXPECT_NE(function_address, nullptr);
}

}  // namespace
}  // namespace fluidity::pressure
