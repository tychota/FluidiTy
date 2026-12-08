// Proves that the shared header pressure/liquid_surface_steps.h compiles as GPU code: label no_gpu.
//
// The GPU function below is never launched. Compiling it in the CUDA container makes the CUDA compiler read
// ReadCellDistances, ComputeCellGeometryWithRule, ComputeCellContentAt, ComputeCellGeometryAt, ReadFaceSide,
// ComputeFacePieceGeometryAt, ComputeCellEighthsAt, ComputeFacePieceCentreAt, ComputeIsSurfaceCell,
// ComputeSurfaceCellAt, ToLiquidSurfaceItemFailure, FindRecordIn, FindRecordOfCell, ComputeReportedCentreDistance,
// ComputeCurvatureAt,
// ComputeLiquidSurfaceFailureKey, ApplyClipCellAt, ApplyClipFacePieceAt, ApplyCellEighthAt, ApplyFacePieceCentreAt,
// ApplyCurvatureAt and FindLiquidSurfaceFailureIfKeyMatches, and the functions they use, in GPU code. A shared header
// that includes a CPU-only header fails to compile in the CUDA container. That compile is the proof; the test only
// takes the function's address, which needs no GPU.

#include <gtest/gtest.h>

#include <cstdint>

#include "fluidity/pressure/liquid_surface_steps.h"

namespace fluidity::pressure {
namespace {

// One thread per item: writes the geometry of the cell place and of the face place of the thread, and the failure of
// each.
__global__ void WriteGeometryOfItem(
    const LiquidSurfaceCall* call,
    CellGeometry* cells,
    FacePieceGeometry* face_pieces,
    PressureFailure* failures,
    const DistancesAtCurvaturePoints* around,
    CellEighthGeometry* cell_eighths,
    FacePieceCentre* face_piece_centres
) {
  const std::uint32_t item = threadIdx.x;
  const CellGeometryResult cell = ComputeCellGeometryAt(*call, item);
  const CellGeometryResult cell_content = ComputeCellContentAt(*call, item);
  cells[item] = cell.error == PressureError::kNone ? cell.geometry : cell_content.geometry;
  const FacePieceResult face_piece = ComputeFacePieceGeometryAt(*call, item);
  face_pieces[item] = face_piece.geometry;
  const PressureError error = face_piece.was_share_raised ? PressureError::kNotFinite : face_piece.error;
  failures[item] = ToLiquidSurfaceItemFailure(error, kPassClipFacePieces, item);
  failures[item] = ToLiquidSurfaceItemFailure(cell.error, kPassClipCells, item);
  const CellEighthResult eighths = ComputeCellEighthsAt(*call, item);
  cell_eighths[item] = eighths.geometry;
  failures[item] = ToLiquidSurfaceItemFailure(eighths.error, kPassCellEighths, item);
  const FacePieceCentreResult centre = ComputeFacePieceCentreAt(*call, item);
  face_piece_centres[item] = centre.centre;
  failures[item] = ToLiquidSurfaceItemFailure(centre.error, kPassFacePieceCentres, item);
  const CurvatureCall curvature_call = {
      .records = around,
      .record_count = 1,
      .surface_tension = 0.0728,
      .lightest_density = 1000.0,
  };
  bool was_share_raised = false;
  double step_limit = 0.0;
  std::uint64_t failure_key = ApplyClipCellAt(*call, item) & ApplyClipFacePieceAt(*call, item, was_share_raised);
  failure_key &= ApplyCellEighthAt(*call, item) & ApplyFacePieceCentreAt(*call, item);
  failure_key &= ApplyCurvatureAt(*call, curvature_call, item, step_limit);
  failures[item] = FindLiquidSurfaceFailureIfKeyMatches(*call, curvature_call, kPassCurvature, item, failure_key);
  cells[item].surface_curvature += FindRecordOfCell(curvature_call, item) == nullptr ? step_limit : 0.0;
  cells[item].surface_curvature +=
      FindRecordIn(around, 1, item) == nullptr ? 0.0 : ComputeReportedCentreDistance(*call, item, 0.0);
  if (ComputeCurvatureAt(*call, curvature_call, item).is_surface_cell) {
    cells[item].distance_to_surface = static_cast<double>(ComputeLiquidSurfaceFailureKey(kPassCurvature, item));
  }
  if (ComputeIsSurfaceCell(*call, item)) {
    const SurfaceCellResult surface_cell = ComputeSurfaceCellAt(*call, item, around[item], 0.0728, 1000.0);
    cells[item].surface_curvature = surface_cell.surface_curvature + surface_cell.step_limit;
    failures[item] = ToLiquidSurfaceItemFailure(surface_cell.error, kPassCurvature, item);
  }
}

TEST(WriteGeometryOfItem, BuiltForTheGpu_HasAnAddress) {
  const auto function_address = &WriteGeometryOfItem;
  EXPECT_NE(function_address, nullptr);
}

}  // namespace
}  // namespace fluidity::pressure
