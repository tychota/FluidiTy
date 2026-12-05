// Proves that the shared header pressure/material_boundary_steps.h compiles as GPU code: label no_gpu.
//
// The GPU function below is never launched. Compiling it in the CUDA container makes the CUDA compiler read
// ComputeBoundaryDistance, ComputeIsOnLowMaterialSide, ComputeIsPieceCrossed, ComputeHoldTheTwoMaterials,
// ComputeUnraisedLowShare, ComputeLowShare, ToLowCellSide, ComputeBoundaryCurvature, ComputeCrossedPieceAt,
// ComputeMaterialBoundaryFailureKey, ToMaterialBoundaryItemFailure, ApplyCrossedPieceChoiceAt,
// ApplyCrossedPieceEntryAt and FindMaterialBoundaryFailureIfKeyMatches, and the functions they use, in GPU code. A
// shared header that includes a CPU-only header fails to compile in the CUDA container. That compile is the proof; the
// test only takes the function's address, which needs no GPU.

#include <gtest/gtest.h>

#include <cstdint>

#include "fluidity/pressure/material_boundary_steps.h"

namespace fluidity::pressure {
namespace {

// One thread per face place: writes the entry of the piece, whether it is crossed and the failure key and failure of
// the item, then the pure formulas of the steps.
__global__ void WriteCrossedPieces(
    const MaterialBoundaryCall* call,
    MaterialBoundary* boundaries,
    bool* is_crossed,
    std::uint64_t* failure_keys,
    PressureFailure* failures,
    std::uint32_t* destinations,
    std::uint64_t* offered_keys,
    double* values
) {
  const std::uint32_t item = threadIdx.x;
  const CrossedPieceResult result = ComputeCrossedPieceAt(*call, item);
  boundaries[item] = result.boundary;
  is_crossed[item] = result.is_crossed;
  failure_keys[item] = ComputeMaterialBoundaryFailureKey(item);
  failures[item] = ToMaterialBoundaryItemFailure(result.error, item);
  offered_keys[item] = ApplyCrossedPieceChoiceAt(*call, item, &destinations[item]);
  offered_keys[item] = ApplyCrossedPieceEntryAt(*call, item, &boundaries[item]);
  failures[item] = FindMaterialBoundaryFailureIfKeyMatches(*call, item, failure_keys[item]);
  const double boundary_distance = ComputeBoundaryDistance(values[0], values[1]);
  values[2] = ComputeIsOnLowMaterialSide(boundary_distance) ? 1.0 : 0.0;
  values[3] = ComputeIsPieceCrossed(values[0], values[1]) ? 1.0 : 0.0;
  values[4] = ComputeLowShare(values[0], values[1]);
  values[5] = ComputeBoundaryCurvature(values[0], values + 6, values[1], ToLowCellSide(values[0]), &values[24])
          == PressureError::kNone
      ? 1.0
      : 0.0;
  values[25] = ComputeUnraisedLowShare(values[0], values[1]);
  values[26] = ComputeHoldTheTwoMaterials(
                   {.to_low_material = values[0], .to_high_material = values[1]},
                   {.to_low_material = values[2], .to_high_material = values[3]}
               )
      ? 1.0
      : 0.0;
}

TEST(WriteCrossedPieces, BuiltForTheGpu_HasAnAddress) {
  const auto function_address = &WriteCrossedPieces;
  EXPECT_NE(function_address, nullptr);
}

}  // namespace
}  // namespace fluidity::pressure
