// Proves that the shared header pressure/distance_to_surface_steps.h compiles as GPU code: label no_gpu.
//
// The GPU function below is never launched. Compiling it in the CUDA container makes the CUDA compiler read
// ComputeCellMomentsAt, ComputeSmoothedDistanceAt, ComputeCornerDistanceAt, ComputeCentreDistanceAt,
// ComputeIsCurvatureCell, ComputeIsNearSurface, ComputeCurvatureValueAt, FindMirrorBox, ComputeIsClosedFacePiece,
// ComputeIsWallAcrossFace, ComputeDistanceFailureKey, ComputeLargestParticleRadius, ToDistanceItemFailure, the per-item
// steps of the GPU passes (ApplyCellMomentsPassAt, ApplyCornerPassAt, ApplyCentrePassAt, ApplyCurvatureChoiceAt,
// ApplyCurvatureValueAt), the steps that read a failure (FindCellMomentsFailureIfKeyMatches,
// FindCornerFailureIfKeyMatches, FindCentreFailureIfKeyMatches, FindCurvatureFailureIfKeyMatches) and the steps of the
// check of size levels (ApplyParticleSizeLevelCheckAt, FindParticleSizeLevelFailureIfKeyMatches), and the functions
// they use, in GPU code. A shared header that includes a CPU-only header fails to compile in the CUDA container. That
// compile is the proof; the test only takes the function's address, which needs no GPU.

#include <gtest/gtest.h>

#include <cstdint>

#include "fluidity/pressure/distance_to_surface_steps.h"

namespace fluidity::pressure {
namespace {

// One thread per item: writes the corner distance, the centre distance, the choice of curvature cell, the moments and
// the smoothed distance of the item's cell and the failure key of the item, then runs the steps of the GPU passes.
__global__ void WriteDistancesAndKey(
    const DistanceToSurfaceCall* call,
    double* corner_distances,
    double* centre_distances,
    bool* is_curvature_cell,
    double* point_distances,
    std::uint64_t* failure_keys,
    std::uint32_t* destinations,
    DistancesAtCurvaturePoints* records,
    PressureFailure* failures
) {
  const std::uint32_t item = threadIdx.x;
  corner_distances[item] = ComputeCornerDistanceAt(*call, item).distance;
  centre_distances[item] = ComputeCentreDistanceAt(*call, item).distance;
  is_curvature_cell[item] = ComputeIsCurvatureCell(*call, item).is_curvature_cell;
  point_distances[item] = ComputeCurvatureValueAt(*call, item, 0).distance;
  point_distances[item] += ComputeCellMomentsAt(*call, item).moments.liquid_volume;
  point_distances[item] += ComputeSmoothedDistanceAt(*call, {.x = 0.0, .y = 0.0, .z = 0.0}, 1.0, MirrorBox{}).distance;
  point_distances[item] += FindMirrorBox(*call, {.value = static_cast<std::uint32_t>(item)}).box.x.low;
  point_distances[item] += ComputeIsClosedFacePiece(
                               call->tables,
                               {.value = static_cast<std::uint32_t>(item)},
                               call->corner_distance_to_solid
                           )
                               .is_closed
      ? 1.0
      : 0.0;
  point_distances[item] += ComputeIsWallAcrossFace(
                               call->tables,
                               {.value = static_cast<std::uint32_t>(item)},
                               {.value = static_cast<std::uint32_t>(item)},
                               call->corner_distance_to_solid
                           )
                               .is_wall
      ? 1.0
      : 0.0;
  is_curvature_cell[item] =
      ComputeIsNearSurface(*call, {.value = static_cast<std::uint32_t>(item)}, CellKind::kLiquid).is_curvature_cell;
  failure_keys[item] = ComputeDistanceFailureKey(kPassCurvaturePoints, item, 0);
  // The steps of the GPU passes, which write their own entries and return the key of a failed item.
  failure_keys[item] = ApplyCornerPassAt(*call, item);
  failure_keys[item] = ApplyCentrePassAt(*call, item);
  failure_keys[item] = ApplyCurvatureChoiceAt(*call, item, &destinations[item]);
  failure_keys[item] = ApplyCellMomentsPassAt(*call, item);
  failure_keys[item] = ApplyCurvatureValueAt(*call, destinations, records, item);
  failure_keys[item] = ApplyParticleSizeLevelCheckAt(call->fields, 0, item);
  // The steps that read a failure.
  failures[item] = FindCellMomentsFailureIfKeyMatches(*call, item, failure_keys[item]);
  failures[item] = FindCornerFailureIfKeyMatches(*call, item, failure_keys[item]);
  failures[item] = FindCentreFailureIfKeyMatches(*call, item, failure_keys[item]);
  failures[item] = FindCurvatureFailureIfKeyMatches(*call, item, failure_keys[item]);
  failures[item] = FindParticleSizeLevelFailureIfKeyMatches(call->fields, 0, item, failure_keys[item]);
  failures[item] = ToDistanceItemFailure(PressureError::kNotFinite, kPassCorners, item);
  point_distances[item] = ComputeLargestParticleRadius(call->particle_radius_in_cell_widths, call->tables.frame, item);
}

TEST(WriteDistancesAndKey, BuiltForTheGpu_HasAnAddress) {
  const auto function_address = &WriteDistancesAndKey;
  EXPECT_NE(function_address, nullptr);
}

}  // namespace
}  // namespace fluidity::pressure
