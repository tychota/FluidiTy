// Proves that the shared header pressure/cell_equation_math.h compiles as GPU code: label no_gpu.
//
// The GPU function below is never launched. Compiling it in the CUDA container makes the CUDA compiler generate GPU
// code for the per-element formulas of the pressure equations, which GPU code calls for each connection and each
// cell. The CUDA compiler generates GPU code for a shared function only where GPU code uses it, so each is used here
// once. A shared header that includes a CPU-only header fails to compile in the CUDA container. That compile is the
// proof; the test only takes the function's address, which needs no GPU.

#include <gtest/gtest.h>

#include "fluidity/pressure/cell_equation_math.h"

namespace fluidity::pressure {
namespace {

// Writes the sum of every shared formula's result, computed from the five numbers in `output`, to `output[0]`.
__global__ void ComputeWithEverySharedCellEquationFunction(double* output) {
  const double face_density = ComputeFaceDensity(output[0], output[1], output[2], output[3]);
  const ConnectionCoefficients coefficients =
      ComputeConnectionCoefficients(output[4], face_density, output[1], output[3]);
  const double squeeze_allowance = ComputeSqueezeAllowance(output[0], output[1], output[2]);
  const double velocity =
      ComputeVelocityAfterPressure(output[0], coefficients.velocity_per_pressure, output[1], output[2], output[3]);
  const ConnectionCoefficients material_coefficients = ComputeMaterialFaceCoefficients(output[4], output[0], output[3]);
  const double gas_squeeze_allowance = ComputeGasSqueezeAllowance(output[0], output[1], output[2], output[3]);
  const double material_velocity = ComputeMaterialVelocityAfterPressure(
      output[0],
      material_coefficients.velocity_per_pressure,
      output[1],
      output[2]
  );
  output[0] = coefficients.flow_per_pressure + velocity
      + ComputeVolumeErrorOfCell(output[0], output[1], squeeze_allowance, output[2], output[3])
      + material_coefficients.flow_per_pressure + gas_squeeze_allowance + material_velocity;
}

TEST(ComputeWithEverySharedCellEquationFunction, BuiltForTheGpu_HasAnAddress) {
  const auto function_address = &ComputeWithEverySharedCellEquationFunction;
  EXPECT_NE(function_address, nullptr);
}

}  // namespace
}  // namespace fluidity::pressure
