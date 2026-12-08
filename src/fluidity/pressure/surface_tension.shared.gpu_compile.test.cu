// Proves that the shared header pressure/surface_tension.h compiles as GPU code: label no_gpu.
//
// The GPU function below is never launched. Compiling it in the CUDA container makes the CUDA compiler generate GPU
// code for the curvature and the step limit, which GPU code calls when it builds the surface. The CUDA compiler
// generates GPU code for a shared function only where GPU code uses it, so each is used here once. A shared header
// that includes a CPU-only header fails to compile in the CUDA container. That compile is the proof; the test only
// takes the function's address, which needs no GPU.

#include <gtest/gtest.h>

#include "fluidity/pressure/surface_tension.h"

namespace fluidity::pressure {
namespace {

// Writes the curvature of one surface cell, the step limit and the first curvature point's x offset to `output`.
__global__ void
ComputeWithEverySharedSurfaceTensionFunction(const DistancesAtCurvaturePoints* records, double* output) {
  double surface_curvature = 0;
  const PressureError error = ComputeSurfaceCurvature(0.0, records[0].distance, 1.0, &surface_curvature);
  output[0] = surface_curvature + static_cast<double>(error) + ComputeSurfaceTensionStepLimit(0, 1000, 1.0, 0.0728)
      + static_cast<double>(ToCurvaturePointOffset(0).x)
      + ComputeCurvaturePointGradientLength(records[0].distance, 1.0);
}

TEST(ComputeWithEverySharedSurfaceTensionFunction, BuiltForTheGpu_HasAnAddress) {
  const auto function_address = &ComputeWithEverySharedSurfaceTensionFunction;
  EXPECT_NE(function_address, nullptr);
}

}  // namespace
}  // namespace fluidity::pressure
