// Proves that the shared header pressure/geometry_clip_math.h compiles as GPU code: label no_gpu.
//
// The GPU function below is never launched. Compiling it in the CUDA container makes the CUDA compiler generate GPU
// code for the clipping functions, which GPU code calls in the equations. The CUDA compiler generates GPU code for a
// shared function only where GPU code uses it, so each is used here once. A shared header that includes a CPU-only
// header fails to compile in the CUDA container. That compile is the proof; the test only takes the function's
// address, which needs no GPU.

#include <gtest/gtest.h>

#include "fluidity/pressure/geometry_clip_math.h"
#include "fluidity/pressure/geometry_types.h"

namespace fluidity::pressure {
namespace {

// Writes one piece's areas and share to `output`.
__global__ void
ComputeWithEverySharedGeometryFunction(const CellGeometry* cells, const FacePieceGeometry* pieces, double* output) {
  const double distance_to_surface[4] = {-1.0, -1.0, 1.0, 1.0};
  const double distance_to_solid[4] = {1.0, 0.5, -0.5, 1.0};
  double corner_area[4];
  ComputeBlockedCornerAreas(distance_to_solid, 1.0, corner_area);
  const FaceAreas areas = ComputeFaceAreas(distance_to_surface, distance_to_solid, 1.0);
  const LiquidShare liquid_share = ComputeLiquidShare(cells[0].distance_to_surface, -distance_to_surface[0]);
  const double cell_distance_to_surface[8] = {-1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0};
  const double cell_distance_to_solid[8] = {1.0, 1.0, 1.0, 1.0, 1.0, -1.0, 1.0, 1.0};
  const CellVolumes volumes = ComputeCellVolumes(cell_distance_to_surface, cell_distance_to_solid, 1.0);
  const PressureError split_error = CheckCellSplitBySolid(cell_distance_to_surface, cell_distance_to_solid);
  double eighth_volume[8];
  ComputeCellEighthVolumes(cell_distance_to_surface, cell_distance_to_solid, 1.0, eighth_volume);
  const CoveredPart covered_solid = ComputeLiquidCoveredSolid(cell_distance_to_surface, cell_distance_to_solid, 1.0);
  const Vec3 open_centre = ComputeLiquidCoveredOpenCentre(distance_to_surface, distance_to_solid, 1.0, Axis::kZ);
  output[1] = eighth_volume[0] + covered_solid.area + covered_solid.centre_offset.x + open_centre.x
      + ComputeUnraisedLiquidShare(cells[0].distance_to_surface, -distance_to_surface[0]);
  output[0] = corner_area[0] + areas.open_area + areas.air_open_area + liquid_share.share
      + ComputeOpenFraction(pieces[0], 1.0) + volumes.filled_volume + volumes.air_volume + volumes.open_volume
      + static_cast<double>(split_error);
}

TEST(ComputeWithEverySharedGeometryFunction, BuiltForTheGpu_HasAnAddress) {
  const auto function_address = &ComputeWithEverySharedGeometryFunction;
  EXPECT_NE(function_address, nullptr);
}

}  // namespace
}  // namespace fluidity::pressure
