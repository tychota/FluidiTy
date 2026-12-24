// Proves that the shared header viscosity/rate_point_build_steps.h compiles as GPU code: label no_gpu.
//
// The GPU function below is never launched. Compiling it in the CUDA container makes the CUDA compiler read every
// per-item function of the rate point build, and the functions they use, in GPU code: the cell viscosity, the count of
// a cell's points, the write of its points, the first point of a block, the scale of a point, the face of a
// coefficient, the use of the list by face, the failure keys and the search of a failure by its key. A shared header
// that includes a CPU-only header fails to compile in the CUDA container. That compile is the proof; the test only
// takes the function's address, which needs no GPU.

#include <gtest/gtest.h>

#include <cstdint>

#include "fluidity/viscosity/rate_point_build_steps.h"
#include "fluidity/viscosity/viscosity_error.h"

namespace fluidity::viscosity {
namespace {

// One thread per item: runs every per-item function of the build for the item and writes the error codes and failure
// keys they give, so each is used once.
__global__ void ApplyEveryRatePointBuildStep(
    const RatePointBuildCall* call,
    std::uint32_t point_count,
    std::uint64_t* failure_keys,
    std::uint32_t* error_codes
) {
  const std::uint32_t item = threadIdx.x;
  error_codes[0] = static_cast<std::uint32_t>(ApplyCellViscosityAt(*call, item).error);
  const CellBuildFailures counted = ApplyPointCountsOfCellAt(*call, item);
  error_codes[1] = static_cast<std::uint32_t>(counted.shear.error);
  error_codes[2] = static_cast<std::uint32_t>(counted.fitted.error);
  const CellPointsResult written = WritePointsOfCellAt(*call, item);
  error_codes[3] = static_cast<std::uint32_t>(written.item.error);
  ApplyFirstPointOfBlockAt(*call, item);
  error_codes[4] = static_cast<std::uint32_t>(ApplyCoefficientScaleAt(*call, item).error);
  ApplyGroupingDestinationAt(*call, item);
  ApplyPointUseAt(*call, point_count, item);
  ApplyMaterialFaceRecordAt(*call, item);
  ApplyFreeSolidRecordAt(*call, item);
  failure_keys[0] = ComputeCellViscosityFailureKey(*call, item);
  failure_keys[1] = ComputeEdgeShearFailureKey(*call, item);
  failure_keys[2] = ComputeFittedShearFailureKey(*call, item);
  failure_keys[3] = ComputeCellPointsFailureKey(*call, item, written.detail);
  failure_keys[4] = ComputeCoefficientScaleFailureKey(item);
  error_codes[5] = static_cast<std::uint32_t>(FindRatePointFailureOfKey(*call, point_count, failure_keys[0]).error);
}

TEST(ApplyEveryRatePointBuildStep, BuiltForTheGpu_HasAnAddress) {
  const auto function_address = &ApplyEveryRatePointBuildStep;
  EXPECT_NE(function_address, nullptr);
}

}  // namespace
}  // namespace fluidity::viscosity
