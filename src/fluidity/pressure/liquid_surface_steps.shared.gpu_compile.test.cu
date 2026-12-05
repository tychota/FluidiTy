// Proves that the shared header pressure/liquid_surface_steps.h compiles as GPU code: label no_gpu.
//
// The GPU function below is never launched. Compiling it in the CUDA container makes the CUDA compiler read
// ReadCellDistances, ComputeCellGeometryWithRule, ComputeCellContentAt, ComputeCellGeometryAt, ReadFaceSide,
// ComputeFacePieceGeometryAt, ComputeCellEighthsAt, ComputeFacePieceCentreAt, ComputeIsSurfaceCell,
// ComputeSurfaceCellAt and ToLiquidSurfaceItemFailure, and the
// functions they use, in GPU code. A shared header that includes a CPU-only header fails to compile in the CUDA
// container. That compile is the proof; the test only takes the function's address, which needs no GPU.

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
