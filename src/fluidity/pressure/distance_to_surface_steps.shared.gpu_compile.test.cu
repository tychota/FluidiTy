// Proves that the shared header pressure/distance_to_surface_steps.h compiles as GPU code: label no_gpu.
//
// The GPU function below is never launched. Compiling it in the CUDA container makes the CUDA compiler read
// ComputeCornerDistanceAt, ComputeCentreDistanceAt, ComputeIsCurvatureCell, ComputeCurvaturePointDistanceAt and
// ComputeDistanceFailureKey (and the functions they use) in GPU code. A shared header that includes a CPU-only header
// fails to compile in the CUDA container. That compile is the proof; the test only takes the function's address, which
// needs no GPU.

#include <gtest/gtest.h>

#include <cstdint>

#include "fluidity/pressure/distance_to_surface_steps.h"

namespace fluidity::pressure {
namespace {

// One thread per item: writes the corner distance, the centre distance, the choice of curvature cell, the first
// curvature point's distance and the failure key of the item.
__global__ void WriteDistancesAndKey(
    const DistanceToSurfaceCall* call,
    double* corner_distances,
    double* centre_distances,
    bool* is_curvature_cell,
    double* point_distances,
    std::uint64_t* failure_keys
) {
  const std::uint32_t item = threadIdx.x;
  corner_distances[item] = ComputeCornerDistanceAt(*call, item).distance;
  centre_distances[item] = ComputeCentreDistanceAt(*call, item).distance;
  is_curvature_cell[item] = ComputeIsCurvatureCell(*call, item).is_curvature_cell;
  point_distances[item] = ComputeCurvaturePointDistanceAt(*call, item, 0).distance;
  failure_keys[item] = ComputeDistanceFailureKey(kPassCurvaturePoints, item, 0);
}

TEST(WriteDistancesAndKey, BuiltForTheGpu_HasAnAddress) {
  const auto function_address = &WriteDistancesAndKey;
  EXPECT_NE(function_address, nullptr);
}

}  // namespace
}  // namespace fluidity::pressure
