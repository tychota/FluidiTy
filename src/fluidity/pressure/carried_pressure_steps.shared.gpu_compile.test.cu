// Proves that the shared header pressure/carried_pressure_steps.h compiles as GPU code: label no_gpu.
//
// The GPU function below is never launched. Compiling it in the CUDA container makes the CUDA compiler read
// ComputeAxisBackPoint, ComputeCarriedPressureOfCell and ComputeCarriedFailureKey (and the functions they use) in GPU
// code. A shared header that includes a CPU-only header fails to compile in the CUDA container. That compile is the
// proof; the test only takes the function's address, which needs no GPU.

#include <gtest/gtest.h>

#include <cstdint>

#include "fluidity/pressure/carried_pressure_steps.h"

namespace fluidity::pressure {
namespace {

// One thread per item: writes the lower corner coordinate of a back point, the carried pressure of the cell place and
// the failure key of the item.
__global__ void WriteBackPointPressureAndKey(
    const CarriedPressureCall* call,
    double travel_distance,
    std::int32_t* lower_corner_coords,
    double* pressures,
    std::uint64_t* failure_keys
) {
  const std::uint32_t item = threadIdx.x;
  lower_corner_coords[item] =
      ComputeAxisBackPoint(static_cast<std::int32_t>(item), travel_distance, 0.1).lower_corner_coord;
  pressures[item] = ComputeCarriedPressureOfCell(*call, item).pressure;
  failure_keys[item] = ComputeCarriedFailureKey(*call, item);
}

TEST(WriteBackPointPressureAndKey, BuiltForTheGpu_HasAnAddress) {
  const auto function_address = &WriteBackPointPressureAndKey;
  EXPECT_NE(function_address, nullptr);
}

}  // namespace
}  // namespace fluidity::pressure
