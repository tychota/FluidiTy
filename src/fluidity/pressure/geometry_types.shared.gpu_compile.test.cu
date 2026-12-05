// Proves that the shared header pressure/geometry_types.h compiles as GPU code: label no_gpu.
//
// The GPU function below is never launched. Compiling it in the CUDA container makes the CUDA compiler read every type
// of the header in GPU code, and generate GPU code for ComputeOpenFraction, which GPU code calls in the equations. A
// shared header that includes a CPU-only header fails to compile in the CUDA container. That compile is the proof;
// the test only takes the function's address, which needs no GPU.

#include <gtest/gtest.h>

#include "fluidity/pressure/geometry_types.h"

namespace fluidity::pressure {
namespace {

// Builds one value of every type of the header from the numbers in `output` and writes their sum to `output[0]`.
__global__ void BuildEveryGeometryType(double* output) {
  CellGeometry cell;
  cell.filled_volume = output[0];
  cell.content = CellContent::kLiquid;
  FacePieceGeometry piece;
  piece.open_area = output[1];
  piece.ends = FacePieceEnds::kLiquidToLiquid;
  const GeometrySnapshotOnProcessor snapshot = {
      .cells = &cell,
      .face_pieces = &piece,
      .cell_eighths = nullptr,
      .face_piece_centres = nullptr,
  };
  output[0] = snapshot.cells[0].filled_volume + ComputeOpenFraction(snapshot.face_pieces[0], output[2])
      + static_cast<double>(cell.content) + static_cast<double>(piece.ends);
}

TEST(BuildEveryGeometryType, BuiltForTheGpu_HasAnAddress) {
  const auto function_address = &BuildEveryGeometryType;
  EXPECT_NE(function_address, nullptr);
}

}  // namespace
}  // namespace fluidity::pressure
