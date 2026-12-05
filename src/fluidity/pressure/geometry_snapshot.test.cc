#include "fluidity/pressure/geometry_snapshot.h"

#include <gtest/gtest.h>

#include <cstddef>
#include <expected>
#include <memory>

#include "fluidity/base/buffer.h"
#include "fluidity/base/memory_count.h"
#include "fluidity/base/run_memory.h"
#include "fluidity/base/run_on.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/testing/pressure_scenes.h"
#include "fluidity/pressure/viscosity_geometry.h"

namespace fluidity::pressure {
namespace {

TEST(ToGeometrySnapshotOnProcessor, PointsAtTheSnapshotArrays) {
  // A snapshot with no viscous arrays: the two cell and face pointers are the data of the grid values, the two viscous
  // pointers are null.
  auto test_grid = BuildBoxGrid(RunOn::kCpu, {}, 0.1, {.x = 4, .y = 4, .z = 4});
  ASSERT_TRUE(test_grid.has_value());
  const std::expected<SnapshotArrays, grid::GridFailure> arrays = BuildEmptySnapshot(test_grid->grid, 0.01, 1);
  ASSERT_TRUE(arrays.has_value());
  const GeometrySnapshot snapshot = arrays->snapshot();

  const GeometrySnapshotOnProcessor on_processor = ToGeometrySnapshotOnProcessor(snapshot);

  EXPECT_EQ(on_processor.cells, arrays->stored->cells.data());
  EXPECT_EQ(on_processor.face_pieces, arrays->stored->face_pieces.data());
  EXPECT_NE(on_processor.cells, nullptr);
  EXPECT_NE(on_processor.face_pieces, nullptr);
  EXPECT_EQ(on_processor.cell_eighths, nullptr);
  EXPECT_EQ(on_processor.face_piece_centres, nullptr);
}

TEST(ToGeometrySnapshotOnProcessor, ViscousArrays_AreGivenToo) {
  auto test_grid = BuildBoxGrid(RunOn::kCpu, {}, 0.1, {.x = 4, .y = 4, .z = 4});
  ASSERT_TRUE(test_grid.has_value());
  const std::expected<SnapshotArrays, grid::GridFailure> arrays = BuildEmptySnapshot(test_grid->grid, 0.01, 1);
  ASSERT_TRUE(arrays.has_value());
  const std::size_t byte_count = ComputeRunMemoryPieceBytes(grid::kCellPlacesPerBlock * sizeof(CellEighthGeometry))
      + ComputeRunMemoryPieceBytes(grid::kFacePlacesPerBlock * sizeof(FacePieceCentre));
  std::expected<RunMemory, BufferError> run_memory = BuildRunMemory(RunOn::kCpu, byte_count);
  ASSERT_TRUE(run_memory.has_value());
  const std::expected<grid::CellValues<CellEighthGeometry>, grid::GridFailure> eighths =
      grid::BuildCellValues<CellEighthGeometry>(test_grid->grid, *run_memory);
  const std::expected<grid::FaceValues<FacePieceCentre>, grid::GridFailure> centres =
      grid::BuildFaceValues<FacePieceCentre>(test_grid->grid, *run_memory);
  ASSERT_TRUE(eighths.has_value());
  ASSERT_TRUE(centres.has_value());
  GeometrySnapshot snapshot = arrays->snapshot();
  snapshot.cell_eighths = &*eighths;
  snapshot.face_piece_centres = &*centres;

  const GeometrySnapshotOnProcessor on_processor = ToGeometrySnapshotOnProcessor(snapshot);

  EXPECT_EQ(on_processor.cell_eighths, eighths->data());
  EXPECT_EQ(on_processor.face_piece_centres, centres->data());
  EXPECT_EQ(on_processor.cells, arrays->stored->cells.data());
}

TEST(ToGeometrySnapshotOnProcessor, EmptySnapshot_GivesNullPointers) {
  const GeometrySnapshot snapshot;

  const GeometrySnapshotOnProcessor on_processor = ToGeometrySnapshotOnProcessor(snapshot);

  EXPECT_EQ(on_processor.cells, nullptr);
  EXPECT_EQ(on_processor.face_pieces, nullptr);
  EXPECT_EQ(on_processor.cell_eighths, nullptr);
  EXPECT_EQ(on_processor.face_piece_centres, nullptr);
}

}  // namespace
}  // namespace fluidity::pressure
