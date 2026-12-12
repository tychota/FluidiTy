#include "fluidity/pressure/pressure_buffers.h"

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/run_on.h"
#include "fluidity/grid/cell_block_range.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_piece.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_piece_support.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/smoothed_distance_math.h"
#include "fluidity/pressure/surface_tension.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

// WriteSnapshotRange copies the blocks of a piece's range into the whole buffers. These tests fill the arrays of the
// piece buffers by hand, with a value that names the array and the place, and read the whole buffers back, so that the
// piece map, the records, the maxima and the mark are checked without running the first pass. The first pass itself
// is in tests/pressure/snapshot_range_pieces.test.cc.

namespace fluidity::pressure {
namespace {

// clang-tidy: the scene builders hold optional pieces that each check guards with an EXPECT_ and a return, the fillers
// pass places and tags as adjacent integers, and each EXPECT_ macro expands to a branch.
// NOLINTBEGIN(readability-function-cognitive-complexity, bugprone-unchecked-optional-access,
// bugprone-easily-swappable-parameters, bugprone-implicit-widening-of-multiplication-result, modernize-use-ranges)

constexpr std::uint64_t kPieceTry = 7;
constexpr std::uint32_t kBlocksInWholeGrid = 2;
constexpr std::uint32_t kCellPlaces = 64;
constexpr std::uint32_t kFacePlaces = 240;
constexpr std::uint32_t kCornerPlaces = 125;

BufferSizes BuildTwoBlockSizes(bool has_viscous_ingredient, std::uint32_t max_loaded_blocks = 0) {
  return {
      .max_cells = kBlocksInWholeGrid * kCellPlaces,
      .max_face_pieces = kBlocksInWholeGrid * kFacePlaces,
      .max_corners = kBlocksInWholeGrid * kCornerPlaces,
      .max_air_pockets = 8,
      .max_free_solids = 3,
      .max_free_solid_pushes = 64,
      .max_boundary_materials = 2,
      .has_viscous_ingredient = has_viscous_ingredient,
      .size_level_count = 1,
      .max_loaded_blocks = max_loaded_blocks,
  };
}

// A whole grid of two cell blocks (4 x 4 x 8 cells of 0.1 m, one above the other), one piece of one range of it, and
// the buffers of the piece and of the whole grid. The memory the piece lives in outlives the piece.
struct Scene {
  std::unique_ptr<grid::TestGrid> whole_grid;
  std::optional<grid::PieceBuffersRoom> room;
  std::optional<grid::GridPiece> piece;
  std::unique_ptr<PressureBuffersHeld> piece_held;
  std::unique_ptr<PressureBuffersHeld> whole_held;
};

// Builds the scene for the range of one block `range_block` of the two, with the other block as its border. Both
// buffers have the viscous arrays when `has_viscous_ingredient`.
std::unique_ptr<Scene> BuildScene(std::uint32_t range_block, bool has_viscous_ingredient) {
  auto scene = std::make_unique<Scene>();
  auto built_grid = BuildBoxGrid(RunOn::kCpu, {.x = 0.0, .y = 0.0, .z = 0.0}, 0.1, {.x = 4, .y = 4, .z = 8});
  EXPECT_TRUE(built_grid.has_value());
  if (!built_grid.has_value()) {
    return nullptr;
  }
  scene->whole_grid = std::make_unique<grid::TestGrid>(std::move(*built_grid));
  const grid::StaggeredGrid& whole = scene->whole_grid->grid;
  EXPECT_EQ(whole.counts().cell_blocks, kBlocksInWholeGrid);
  const grid::CellBlockRange range = {.first_block = range_block, .block_count = 1};
  const std::expected<grid::RangeWithBorder, grid::GridFailure> range_with_border =
      grid::BuildRangeWithBorder(whole, range);
  std::optional<grid::PieceBuffersRoom> room = grid::BuildPieceBuffersRoom(kBlocksInWholeGrid);
  EXPECT_TRUE(range_with_border.has_value());
  EXPECT_TRUE(room.has_value());
  if (!range_with_border.has_value() || !room.has_value()) {
    return nullptr;
  }
  scene->room.emplace(std::move(*room));
  auto built_piece = grid::BuildGridPiece(whole, range, range_with_border->border_blocks, scene->room->buffers);
  EXPECT_TRUE(built_piece.has_value());
  if (!built_piece.has_value()) {
    return nullptr;
  }
  scene->piece.emplace(std::move(*built_piece));
  auto piece_held = BuildHeldPressureBuffers(BuildTwoBlockSizes(has_viscous_ingredient), RunOn::kCpu);
  auto whole_held = BuildHeldPressureBuffers(BuildTwoBlockSizes(has_viscous_ingredient), RunOn::kCpu);
  EXPECT_TRUE(piece_held.has_value());
  EXPECT_TRUE(whole_held.has_value());
  if (!piece_held.has_value() || !whole_held.has_value()) {
    return nullptr;
  }
  scene->piece_held = std::make_unique<PressureBuffersHeld>(std::move(*piece_held));
  scene->whole_held = std::make_unique<PressureBuffersHeld>(std::move(*whole_held));
  return scene;
}

// Binds the geometry arrays of the piece buffers to the piece's grid and those of the whole buffers to `whole_grid`,
// as a pass does.
void ApplyBinds(Scene& scene, const grid::StaggeredGrid& whole_grid, bool has_viscous_ingredient) {
  PressureArrays& from = ToPressureArrays(*scene.piece_held->buffers);
  PressureArrays& to = ToPressureArrays(*scene.whole_held->buffers);
  const grid::StaggeredGrid& piece_grid = scene.piece->grid();
  EXPECT_TRUE(grid::ApplyGridVersion(from.cell_geometry, piece_grid).has_value());
  EXPECT_TRUE(grid::ApplyGridVersion(from.face_piece_geometry, piece_grid).has_value());
  EXPECT_TRUE(grid::ApplyGridVersion(to.cell_geometry, whole_grid).has_value());
  EXPECT_TRUE(grid::ApplyGridVersion(to.face_piece_geometry, whole_grid).has_value());
  if (has_viscous_ingredient) {
    EXPECT_TRUE(grid::ApplyGridVersion(from.cell_eighths, piece_grid).has_value());
    EXPECT_TRUE(grid::ApplyGridVersion(from.face_piece_centres, piece_grid).has_value());
    EXPECT_TRUE(grid::ApplyGridVersion(to.cell_eighths, whole_grid).has_value());
    EXPECT_TRUE(grid::ApplyGridVersion(to.face_piece_centres, whole_grid).has_value());
  }
}

// The value of the array `tag` at `place`: the tag in the thousands, so no two arrays share a value.
double ToValue(int tag, std::size_t place) {
  return (1000.0 * tag) + (0.25 * static_cast<double>(place));
}

// Fills the first `place_count` places of `array` with ToValue(tag, place).
void ApplyFillOfDoubles(Buffer<double>& array, std::size_t place_count, int tag) {
  for (std::size_t place = 0; place < place_count; ++place) {
    array.data()[place] = ToValue(tag, place);
  }
}

// Fills every array that WriteSnapshotRange copies, for the two blocks of the piece, and sets the piece's mark.
void ApplyFillOfPiece(PressureArrays& from, bool has_viscous_ingredient) {
  ApplyFillOfDoubles(from.corner_distance_to_liquid, kBlocksInWholeGrid * kCornerPlaces, 1);
  ApplyFillOfDoubles(from.centre_distance, kBlocksInWholeGrid * kCellPlaces, 2);
  for (std::size_t copy = 0; copy < from.one_material_corner_distances.size(); ++copy) {
    ApplyFillOfDoubles(
        from.one_material_corner_distances[copy],
        kBlocksInWholeGrid * kCornerPlaces,
        10 + static_cast<int>(copy)
    );
    ApplyFillOfDoubles(
        from.one_material_centre_distances[copy],
        kBlocksInWholeGrid * kCellPlaces,
        20 + static_cast<int>(copy)
    );
  }
  for (std::size_t place = 0; place < std::size_t{kBlocksInWholeGrid} * kCellPlaces; ++place) {
    from.cell_liquid_moments.data()[place].liquid_volume = ToValue(3, place);
    from.cell_geometry.data()[place].filled_volume = ToValue(4, place);
    for (std::size_t copy = 0; copy < from.one_material_cell_liquid_moments.size(); ++copy) {
      from.one_material_cell_liquid_moments[copy].data()[place].liquid_volume =
          ToValue(30 + static_cast<int>(copy), place);
    }
    if (has_viscous_ingredient) {
      from.cell_eighths.data()[place].liquid_covered_area = ToValue(5, place);
    }
  }
  for (std::size_t place = 0; place < std::size_t{kBlocksInWholeGrid} * kFacePlaces; ++place) {
    from.face_piece_geometry.data()[place].open_area = ToValue(6, place);
    if (has_viscous_ingredient) {
      from.face_piece_centres.data()[place].liquid_covered_open_centre.x = ToValue(7, place);
    }
  }
  from.geometry_step_try = kPieceTry;
}

// Whether the whole array holds, at block `whole_block`, what `piece_block` of the piece holds, place by place.
template <typename Value, typename Read>
bool ComputeIsBlockCopied(
    const Value* piece_values,
    const Value* whole_values,
    std::uint32_t places_per_block,
    std::uint32_t piece_block,
    std::uint32_t whole_block,
    Read read
) {
  for (std::uint32_t place = 0; place < places_per_block; ++place) {
    const double expected = read(piece_values[(piece_block * places_per_block) + place]);
    const double actual = read(whole_values[(whole_block * places_per_block) + place]);
    if (expected != actual) {
      return false;
    }
  }
  return true;
}

TEST(WriteSnapshotRange, RangeBlocksOnly_GoToTheWholeBuffersThroughThePieceMap) {
  // The range is block 1 of the whole grid; the piece is blocks 0 and 1, with block 1 as its block 1. Every array
  // of the piece block 1 reaches whole block 1; block 0, the border, reaches nothing. The one-material copies too.
  const std::unique_ptr<Scene> scene = BuildScene(1, true);
  ASSERT_NE(scene, nullptr);
  ApplyBinds(*scene, scene->whole_grid->grid, true);
  PressureArrays& from = ToPressureArrays(*scene->piece_held->buffers);
  const PressureArrays& to = ToPressureArrays(*scene->whole_held->buffers);
  ApplyFillOfPiece(from, true);
  ASSERT_EQ(scene->piece->range_in_whole_grid().first_block, 1U);
  ASSERT_EQ(scene->piece->range().first_block, 1U);

  const std::expected<void, PressureFailure> written =
      WriteSnapshotRange(*scene->piece_held->buffers, *scene->piece, *scene->whole_held->buffers);
  ASSERT_TRUE(written.has_value());

  const auto double_value = [](double value) {
    return value;
  };
  EXPECT_TRUE(ComputeIsBlockCopied(
      from.corner_distance_to_liquid.data(),
      to.corner_distance_to_liquid.data(),
      kCornerPlaces,
      1,
      1,
      double_value
  ));
  EXPECT_TRUE(
      ComputeIsBlockCopied(from.centre_distance.data(), to.centre_distance.data(), kCellPlaces, 1, 1, double_value)
  );
  EXPECT_TRUE(ComputeIsBlockCopied(
      from.cell_liquid_moments.data(),
      to.cell_liquid_moments.data(),
      kCellPlaces,
      1,
      1,
      [](const CellLiquidMoments& moments) {
        return moments.liquid_volume;
      }
  ));
  EXPECT_TRUE(ComputeIsBlockCopied(
      from.cell_geometry.data(),
      to.cell_geometry.data(),
      kCellPlaces,
      1,
      1,
      [](const CellGeometry& geometry) {
        return geometry.filled_volume;
      }
  ));
  EXPECT_TRUE(ComputeIsBlockCopied(
      from.face_piece_geometry.data(),
      to.face_piece_geometry.data(),
      kFacePlaces,
      1,
      1,
      [](const FacePieceGeometry& geometry) {
        return geometry.open_area;
      }
  ));
  EXPECT_TRUE(ComputeIsBlockCopied(
      from.cell_eighths.data(),
      to.cell_eighths.data(),
      kCellPlaces,
      1,
      1,
      [](const CellEighthGeometry& geometry) {
        return geometry.liquid_covered_area;
      }
  ));
  EXPECT_TRUE(ComputeIsBlockCopied(
      from.face_piece_centres.data(),
      to.face_piece_centres.data(),
      kFacePlaces,
      1,
      1,
      [](const FacePieceCentre& centre) {
        return centre.liquid_covered_open_centre.x;
      }
  ));
  ASSERT_EQ(to.one_material_corner_distances.size(), 2U);
  for (std::size_t copy = 0; copy < 2; ++copy) {
    EXPECT_TRUE(ComputeIsBlockCopied(
        from.one_material_corner_distances[copy].data(),
        to.one_material_corner_distances[copy].data(),
        kCornerPlaces,
        1,
        1,
        double_value
    ));
    EXPECT_TRUE(ComputeIsBlockCopied(
        from.one_material_centre_distances[copy].data(),
        to.one_material_centre_distances[copy].data(),
        kCellPlaces,
        1,
        1,
        double_value
    ));
    EXPECT_TRUE(ComputeIsBlockCopied(
        from.one_material_cell_liquid_moments[copy].data(),
        to.one_material_cell_liquid_moments[copy].data(),
        kCellPlaces,
        1,
        1,
        [](const CellLiquidMoments& moments) {
          return moments.liquid_volume;
        }
    ));
  }
  // Block 0 of the whole buffers is not the range: it stays 0, whatever the piece's border block holds.
  EXPECT_EQ(to.centre_distance.data()[0], 0.0);
  EXPECT_EQ(to.corner_distance_to_liquid.data()[0], 0.0);
  EXPECT_EQ(to.cell_geometry.data()[0].filled_volume, 0.0);
  EXPECT_EQ(to.face_piece_geometry.data()[0].open_area, 0.0);
  EXPECT_EQ(to.geometry_step_try, kPieceTry);
}

TEST(WriteSnapshotRange, RangeOfBlockZero_GoesToBlockZero) {
  const std::unique_ptr<Scene> scene = BuildScene(0, false);
  ASSERT_NE(scene, nullptr);
  ApplyBinds(*scene, scene->whole_grid->grid, false);
  PressureArrays& from = ToPressureArrays(*scene->piece_held->buffers);
  const PressureArrays& to = ToPressureArrays(*scene->whole_held->buffers);
  ApplyFillOfPiece(from, false);
  ASSERT_TRUE(WriteSnapshotRange(*scene->piece_held->buffers, *scene->piece, *scene->whole_held->buffers).has_value());
  EXPECT_EQ(to.centre_distance.data()[63], from.centre_distance.data()[63]);
  EXPECT_EQ(to.centre_distance.data()[64], 0.0);
  EXPECT_EQ(to.cell_eighths.buffer().size(), 0U);
}

TEST(WriteSnapshotRange, PieceOfAnotherGrid_IsWrongGridVersion) {
  const std::unique_ptr<Scene> scene = BuildScene(1, false);
  ASSERT_NE(scene, nullptr);
  ApplyBinds(*scene, scene->whole_grid->grid, false);
  PressureArrays& from = ToPressureArrays(*scene->piece_held->buffers);
  PressureArrays& to = ToPressureArrays(*scene->whole_held->buffers);
  ApplyFillOfPiece(from, false);
  // The whole buffers are bound to a grid of version 2: the piece is of a grid of version 1.
  const std::array<grid::CellId, 1> one_cell = {grid::ToCellId(grid::SizeLevel{0}, {.x = 0, .y = 0, .z = 0})};
  const grid::GridInputs other_inputs = {
      .frame = {.origin = {.x = 0.0, .y = 0.0, .z = 0.0}, .biggest_cell_width = 0.1, .size_level_count = 1},
      .active_cells = one_cell,
      .version = {.value = 2},
  };
  auto other_grid = grid::BuildTestGrid(other_inputs, {.max_cell_blocks = kBlocksInWholeGrid, .run_on = RunOn::kCpu});
  ASSERT_TRUE(other_grid.has_value());
  ASSERT_EQ(other_grid->grid.version().value, 2U);
  ASSERT_TRUE(grid::ApplyGridVersion(to.cell_geometry, other_grid->grid).has_value());
  ASSERT_TRUE(grid::ApplyGridVersion(to.face_piece_geometry, other_grid->grid).has_value());
  to.geometry_step_try = 5;

  const std::expected<void, PressureFailure> written =
      WriteSnapshotRange(*scene->piece_held->buffers, *scene->piece, *scene->whole_held->buffers);
  ASSERT_FALSE(written.has_value());
  EXPECT_EQ(written.error().error, PressureError::kWrongGridVersion);
  EXPECT_EQ(to.geometry_step_try, 0U);
}

TEST(WriteSnapshotRange, WholeBuffersBoundToNoGrid_IsWrongGridVersion) {
  const std::unique_ptr<Scene> scene = BuildScene(1, false);
  ASSERT_NE(scene, nullptr);
  PressureArrays& from = ToPressureArrays(*scene->piece_held->buffers);
  PressureArrays& to = ToPressureArrays(*scene->whole_held->buffers);
  EXPECT_TRUE(grid::ApplyGridVersion(from.cell_geometry, scene->piece->grid()).has_value());
  EXPECT_TRUE(grid::ApplyGridVersion(from.face_piece_geometry, scene->piece->grid()).has_value());
  ApplyFillOfPiece(from, false);
  to.geometry_step_try = 5;
  const std::expected<void, PressureFailure> written =
      WriteSnapshotRange(*scene->piece_held->buffers, *scene->piece, *scene->whole_held->buffers);
  ASSERT_FALSE(written.has_value());
  EXPECT_EQ(written.error().error, PressureError::kWrongGridVersion);
  EXPECT_EQ(to.geometry_step_try, 0U);
}

TEST(WriteSnapshotRange, PieceMarkZero_IsWrongStageOrder) {
  const std::unique_ptr<Scene> scene = BuildScene(1, false);
  ASSERT_NE(scene, nullptr);
  ApplyBinds(*scene, scene->whole_grid->grid, false);
  PressureArrays& from = ToPressureArrays(*scene->piece_held->buffers);
  PressureArrays& to = ToPressureArrays(*scene->whole_held->buffers);
  ApplyFillOfPiece(from, false);
  from.geometry_step_try = 0;
  to.geometry_step_try = 5;

  const std::expected<void, PressureFailure> written =
      WriteSnapshotRange(*scene->piece_held->buffers, *scene->piece, *scene->whole_held->buffers);
  ASSERT_FALSE(written.has_value());
  EXPECT_EQ(written.error().error, PressureError::kWrongStageOrder);
  EXPECT_EQ(to.geometry_step_try, 0U);
  EXPECT_EQ(to.centre_distance.data()[64], 0.0);
}

TEST(WriteSnapshotRange, BatchedPieceBuffers_IsBadInput) {
  const std::unique_ptr<Scene> scene = BuildScene(1, false);
  ASSERT_NE(scene, nullptr);
  ApplyBinds(*scene, scene->whole_grid->grid, false);
  PressureArrays& from = ToPressureArrays(*scene->piece_held->buffers);
  PressureArrays& to = ToPressureArrays(*scene->whole_held->buffers);
  ApplyFillOfPiece(from, false);
  auto batched = BuildHeldPressureBuffers(BuildTwoBlockSizes(false, 1), RunOn::kCpu);
  ASSERT_TRUE(batched.has_value());
  to.geometry_step_try = 5;

  const std::expected<void, PressureFailure> written =
      WriteSnapshotRange(*batched->buffers, *scene->piece, *scene->whole_held->buffers);
  ASSERT_FALSE(written.has_value());
  EXPECT_EQ(written.error().error, PressureError::kBadInput);
  EXPECT_EQ(to.geometry_step_try, 0U);
}

TEST(WriteSnapshotRange, SameBuffersForPieceAndWhole_IsBadInput) {
  const std::unique_ptr<Scene> scene = BuildScene(1, false);
  ASSERT_NE(scene, nullptr);
  ApplyBinds(*scene, scene->whole_grid->grid, false);
  PressureArrays& to = ToPressureArrays(*scene->whole_held->buffers);
  to.geometry_step_try = 5;

  const std::expected<void, PressureFailure> written =
      WriteSnapshotRange(*scene->whole_held->buffers, *scene->piece, *scene->whole_held->buffers);
  ASSERT_FALSE(written.has_value());
  EXPECT_EQ(written.error().error, PressureError::kBadInput);
  EXPECT_EQ(to.geometry_step_try, 0U);
}

TEST(WriteSnapshotRange, ViscousPieceIntoWholeWithoutBoundViscousArrays_IsWrongGridVersion) {
  const std::unique_ptr<Scene> scene = BuildScene(1, true);
  ASSERT_NE(scene, nullptr);
  ApplyBinds(*scene, scene->whole_grid->grid, true);
  PressureArrays& from = ToPressureArrays(*scene->piece_held->buffers);
  ApplyFillOfPiece(from, true);
  auto without_viscous = BuildHeldPressureBuffers(BuildTwoBlockSizes(false), RunOn::kCpu);
  ASSERT_TRUE(without_viscous.has_value());
  PressureArrays& to = ToPressureArrays(*without_viscous->buffers);
  EXPECT_TRUE(grid::ApplyGridVersion(to.cell_geometry, scene->whole_grid->grid).has_value());
  EXPECT_TRUE(grid::ApplyGridVersion(to.face_piece_geometry, scene->whole_grid->grid).has_value());
  // The whole buffers' viscous pair is bound to no grid, so the piece's bound pair finds no match.
  const std::expected<void, PressureFailure> written =
      WriteSnapshotRange(*scene->piece_held->buffers, *scene->piece, *without_viscous->buffers);
  ASSERT_FALSE(written.has_value());
  EXPECT_EQ(written.error().error, PressureError::kWrongGridVersion);
  EXPECT_EQ(to.geometry_step_try, 0U);
}

// ---- The records and the maxima, over the two ranges of a pass. ----

// A curvature record of the piece cell place `piece_place`, with distances that name the place.
DistancesAtCurvaturePoints BuildRecord(std::uint32_t piece_place) {
  DistancesAtCurvaturePoints record = {};
  record.cell_index.value = piece_place;
  record.centre_distance = 0.5 * piece_place;
  for (int point = 0; point < kCurvaturePointCount; ++point) {
    record.distance[point] = piece_place + (0.01 * point);
  }
  return record;
}

TEST(WriteSnapshotRange, CurvatureRecords_GoAfterThoseOfTheRangesBeforeWithTheWholeGridsCellPlace) {
  // Two passes' worth of one range each: the piece of block 0 (range at piece block 0) holds 2 records, at its cell
  // places 3 and 70 (the second in the border block 1: not the range's); the piece of block 1 (range at piece block 1,
  // piece map {0, 1}) holds records at places 5 (border) and 64 + 9 (range). The whole list after both is the record
  // of whole place 3, then the one of whole place 73, with cell places of the whole grid.
  const std::unique_ptr<Scene> first = BuildScene(0, false);
  const std::unique_ptr<Scene> second = BuildScene(1, false);
  ASSERT_NE(first, nullptr);
  ASSERT_NE(second, nullptr);
  ApplyBinds(*first, first->whole_grid->grid, false);
  PressureArrays& from_first = ToPressureArrays(*first->piece_held->buffers);
  ApplyFillOfPiece(from_first, false);
  from_first.curvature_point_distances.data()[0] = BuildRecord(3);
  from_first.curvature_point_distances.data()[1] = BuildRecord(70);
  from_first.curvature_record_counts[0] = 2;
  ASSERT_TRUE(WriteSnapshotRange(*first->piece_held->buffers, *first->piece, *first->whole_held->buffers).has_value());

  // The second range goes into the same whole buffers.
  ApplyBinds(*second, second->whole_grid->grid, false);
  PressureArrays& from_second = ToPressureArrays(*second->piece_held->buffers);
  ApplyFillOfPiece(from_second, false);
  from_second.curvature_point_distances.data()[0] = BuildRecord(5);
  from_second.curvature_point_distances.data()[1] = BuildRecord(64 + 9);
  from_second.curvature_record_counts[0] = 2;
  // The second scene's whole buffers are its own: bind the first's to the second's grid, which has the same version,
  // and copy into the first's.
  PressureArrays& to = ToPressureArrays(*first->whole_held->buffers);
  ASSERT_TRUE(
      WriteSnapshotRange(*second->piece_held->buffers, *second->piece, *first->whole_held->buffers).has_value()
  );

  EXPECT_EQ(to.curvature_record_counts[0], 2U);
  const DistancesAtCurvaturePoints& first_record = to.curvature_point_distances.data()[0];
  const DistancesAtCurvaturePoints& second_record = to.curvature_point_distances.data()[1];
  EXPECT_EQ(first_record.cell_index.value, 3U);
  EXPECT_EQ(first_record.centre_distance, 1.5);
  EXPECT_EQ(second_record.cell_index.value, 64U + 9U);
  EXPECT_EQ(second_record.centre_distance, 0.5 * (64 + 9));
  EXPECT_EQ(second_record.distance[17], (64 + 9) + (0.01 * 17));
}

// The scene of two ranges, block 0 then block 1, with their piece buffers filled and bound, for the maxima tests.
struct TwoRanges {
  std::unique_ptr<Scene> first;
  std::unique_ptr<Scene> second;
};

TwoRanges BuildTwoRanges() {
  TwoRanges ranges = {.first = BuildScene(0, false), .second = BuildScene(1, false)};
  EXPECT_NE(ranges.first, nullptr);
  EXPECT_NE(ranges.second, nullptr);
  if (ranges.first == nullptr || ranges.second == nullptr) {
    return {};
  }
  ApplyBinds(*ranges.first, ranges.first->whole_grid->grid, false);
  ApplyBinds(*ranges.second, ranges.second->whole_grid->grid, false);
  ApplyFillOfPiece(ToPressureArrays(*ranges.first->piece_held->buffers), false);
  ApplyFillOfPiece(ToPressureArrays(*ranges.second->piece_held->buffers), false);
  return ranges;
}

// Writes the first range and then the second into the first scene's whole buffers.
void ApplyBothRanges(const TwoRanges& ranges) {
  EXPECT_TRUE(
      WriteSnapshotRange(*ranges.first->piece_held->buffers, *ranges.first->piece, *ranges.first->whole_held->buffers)
          .has_value()
  );
  EXPECT_TRUE(
      WriteSnapshotRange(*ranges.second->piece_held->buffers, *ranges.second->piece, *ranges.first->whole_held->buffers)
          .has_value()
  );
}

TEST(WriteSnapshotRange, Maxima_CountsAddAndLimitIsTheLeast) {
  const TwoRanges ranges = BuildTwoRanges();
  ASSERT_NE(ranges.first, nullptr);
  PressureArrays& from_first = ToPressureArrays(*ranges.first->piece_held->buffers);
  PressureArrays& from_second = ToPressureArrays(*ranges.second->piece_held->buffers);
  const PressureArrays& to = ToPressureArrays(*ranges.first->whole_held->buffers);
  from_first.lengthened_distance_count = 3;
  from_first.surface_tension_step_limit = 0.02;
  from_second.lengthened_distance_count = 4;
  from_second.surface_tension_step_limit = 0.01;

  ApplyBothRanges(ranges);
  EXPECT_EQ(to.lengthened_distance_count, 7U);
  EXPECT_EQ(to.surface_tension_step_limit, 0.01);
}

TEST(WriteSnapshotRange, Maxima_RangeAtBlockZeroStartsTheNextPass) {
  // The whole buffers hold the count 100 of an earlier pass, and a limit of 0.001 s. A pass that starts at block 0
  // keeps none of it, and a limit that is +infinity in every range stays +infinity.
  const TwoRanges ranges = BuildTwoRanges();
  ASSERT_NE(ranges.first, nullptr);
  PressureArrays& from_first = ToPressureArrays(*ranges.first->piece_held->buffers);
  PressureArrays& from_second = ToPressureArrays(*ranges.second->piece_held->buffers);
  PressureArrays& to = ToPressureArrays(*ranges.first->whole_held->buffers);
  to.lengthened_distance_count = 100;
  to.surface_tension_step_limit = 0.001;
  from_first.lengthened_distance_count = 1;
  from_first.surface_tension_step_limit = std::numeric_limits<double>::infinity();
  from_second.lengthened_distance_count = 2;
  from_second.surface_tension_step_limit = std::numeric_limits<double>::infinity();

  ApplyBothRanges(ranges);
  EXPECT_EQ(to.lengthened_distance_count, 3U);
  EXPECT_EQ(to.surface_tension_step_limit, std::numeric_limits<double>::infinity());
}

// NOLINTEND(readability-function-cognitive-complexity, bugprone-unchecked-optional-access,
// bugprone-easily-swappable-parameters, bugprone-implicit-widening-of-multiplication-result, modernize-use-ranges)

}  // namespace
}  // namespace fluidity::pressure
