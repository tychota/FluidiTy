// Proves that the shared header pressure/smoothed_distance_math.h compiles as GPU code: label no_gpu.
//
// The GPU function below is never launched. Compiling it in the CUDA container makes the CUDA compiler generate GPU
// code for the flat profile, its inverse, the smoothed distance and the mirror of a point and of a centroid across the
// walls of a box (ComputeFoldedPoint, ApplyAxisMirrorImages), which the curvature points of the GPU half call.
// The CUDA compiler generates GPU code for a shared function only where GPU code uses it, so each is used here once. A
// shared header that includes a CPU-only header fails to compile in the CUDA container. That compile is the proof; the
// test only takes the function's address, which needs no GPU.

#include <gtest/gtest.h>

#include "fluidity/base/vec3.h"
#include "fluidity/pressure/smoothed_distance_math.h"

namespace fluidity::pressure {
namespace {

// Writes the profile, its inverse, the weight and the smoothed distance of one made-up liquid to `output`.
__global__ void ComputeWithEverySharedSmoothedDistanceFunction(const CellLiquidMoments* moments, double* output) {
  const Vec3 point = {.x = 0.0, .y = 0.0, .z = 0.0};
  output[0] = ComputeFlatLiquidCentreOffset(0.25) + ComputeScaledDepthOfFlatLiquid(0.25)
      + ComputeSmoothingWeight(0.5, 1.0) + moments[0].liquid_volume
      + ComputeSmoothedDistanceFromSums(point, 1.0, moments[0].liquid_moment, kSmoothingRadiusInWidths);
  const MirrorBox box = {.x = {.has_low = true, .has_high = true, .low = 0.0, .high = 1.0}, .y = {}, .z = {}};
  const Vec3 folded = ComputeFoldedPoint({.x = 2.25, .y = 0.5, .z = 0.5}, box);
  output[1] = folded.x + (ComputeHasMirrorPlane(box) ? 1.0 : 0.0) + (ComputeIsInsideMirrorBox(folded, box) ? 1.0 : 0.0);
  ApplyAxisMirrorImages(0.25, box.x, 4.0, [&](double image) {
    output[1] += image;
  });
}

TEST(ComputeWithEverySharedSmoothedDistanceFunction, BuiltForTheGpu_HasAnAddress) {
  const auto function_address = &ComputeWithEverySharedSmoothedDistanceFunction;
  EXPECT_NE(function_address, nullptr);
}

}  // namespace
}  // namespace fluidity::pressure
