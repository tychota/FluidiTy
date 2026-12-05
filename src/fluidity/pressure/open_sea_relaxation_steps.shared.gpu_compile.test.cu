// Proves that the shared header pressure/open_sea_relaxation_steps.h compiles as GPU code: label no_gpu.
//
// The GPU function below is never launched. Compiling it in the CUDA container makes the CUDA compiler read
// ComputeZonePosition and ComputeRelaxationFailureKey (and the functions they use) in GPU code. A shared header that
// includes a CPU-only header fails to compile in the CUDA container. That compile is the proof; the test only takes
// the function's address, which needs no GPU.

#include <gtest/gtest.h>

#include <cstdint>

#include "fluidity/pressure/open_sea_relaxation_steps.h"

namespace fluidity::pressure {
namespace {

// One thread per item: writes the zone position of a face centre and the failure key of the item.
__global__ void WriteZonePositionAndKey(
    const OpenSeaRelaxationCall* call,
    double face_coordinate,
    double* zone_positions,
    std::uint64_t* failure_keys
) {
  const std::uint32_t item = threadIdx.x;
  zone_positions[item] = ComputeZonePosition(call->open_sea_zone, face_coordinate);
  failure_keys[item] = ComputeRelaxationFailureKey(*call, item);
}

TEST(WriteZonePositionAndKey, BuiltForTheGpu_HasAnAddress) {
  const auto function_address = &WriteZonePositionAndKey;
  EXPECT_NE(function_address, nullptr);
}

}  // namespace
}  // namespace fluidity::pressure
