// Proves that the shared header pressure/open_sea_math.h compiles as GPU code: label no_gpu.
//
// The GPU function below is never launched. Compiling it in the CUDA container makes the CUDA compiler generate GPU
// code for the wave number, the relaxation weight and the wave at a point, which GPU code calls when it drives the
// waves. The CUDA compiler generates GPU code for a shared function only where GPU code uses it, so each is used
// here once. A shared header that includes a CPU-only header fails to compile in the CUDA container. That compile
// is the proof; the test only takes the function's address, which needs no GPU.

#include <gtest/gtest.h>

#include "fluidity/pressure/open_sea_math.h"

namespace fluidity::pressure {
namespace {

// Writes the wave number, the second harmonic ratio, the relaxation weight and the wave's surface height and
// velocity at the first point of `waves` to `output`.
__global__ void ComputeWithEverySharedOpenSeaFunction(const StokesWave* waves, double* output) {
  const OpenSeaWaveAtPoint wave_at_point = ComputeStokesWave(waves[0], Vec3{.x = 0, .y = 0, .z = 0}, 0.0);
  output[0] = ComputeWaveNumber(1.2, 0.5, 9.81) + ComputeSecondHarmonicRatio(3.0, 0.5, 0.1)
      + ComputeRelaxationWeight(0.5, 2.0, 0.01) + wave_at_point.surface_height + wave_at_point.velocity.x;
}

TEST(ComputeWithEverySharedOpenSeaFunction, BuiltForTheGpu_HasAnAddress) {
  const auto function_address = &ComputeWithEverySharedOpenSeaFunction;
  EXPECT_NE(function_address, nullptr);
}

}  // namespace
}  // namespace fluidity::pressure
