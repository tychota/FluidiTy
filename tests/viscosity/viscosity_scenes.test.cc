// Functional test of the viscosity scenes: the scenes that are too large for a unit, built at their stated size.
//
// Purpose: check the default syrup column (8 x 8 x 16 cells of 0.0125 m) and the floating cube (512 cells of 0.01 m),
//   each of which takes more than a unit's 50 ms to build and check in a debug build.
// Uses:    BuildViscousScene, CheckSolidFacesClosed (viscosity/testing/viscosity_scenes.h)

#include "fluidity/viscosity/testing/viscosity_scenes.h"

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <utility>

#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/testing/pressure_scenes.h"
#include "fluidity/pressure/viscosity_geometry.h"

namespace fluidity::viscosity::testing {
namespace {

// The scene of `settings`, or null with a failed check.
template <typename Settings>
std::unique_ptr<ViscousScene> BuildOrFail(const Settings& settings) {
  std::expected<std::unique_ptr<ViscousScene>, pressure::PressureFailure> built = BuildViscousScene(settings);
  if (!built.has_value()) {
    ADD_FAILURE() << "the scene did not build, error " << static_cast<int>(built.error().error);
    return nullptr;
  }
  return std::move(*built);
}

grid::GridTables FindTables(const ViscousScene& scene) {
  return scene.pressure_scene->test_grid.grid.tables(RunOn::kCpu);
}

// Whether the face piece at `place` is a piece of the grid (not an empty place).
bool IsPiece(const grid::GridTables& tables, std::uint32_t place) {
  return tables.face_piece_kinds[place] != grid::FacePieceKind::kNotAPiece;
}

std::uint32_t ComputeFacePlaceCount(const grid::GridTables& tables) {
  return tables.block_count * static_cast<std::uint32_t>(grid::kFacePlacesPerBlock);
}

std::uint32_t ComputeCellPlaceCount(const grid::GridTables& tables) {
  return tables.block_count * static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
}

// The default syrup column, 0.1 x 0.1 x 0.2 m in cells of 0.0125 m: 8 x 8 x 16 cells, syrup up to z 0.145, whose
// surface lies inside a cell layer (11.6 cells).
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ViscousScenesFunctional, SyrupColumn_DefaultSettingsGiveTheStatedScene) {
  const std::unique_ptr<ViscousScene> scene = BuildOrFail(SyrupColumnSettings{});
  ASSERT_NE(scene, nullptr);
  ASSERT_EQ(scene->solids.size(), 1U);
  EXPECT_EQ(scene->solid_slip_length[0], 0.0);
  const contact::ClosedSides closed = scene->solids[0].closed;
  EXPECT_TRUE(closed.left && closed.right && closed.front && closed.back && closed.bottom);
  EXPECT_FALSE(closed.top);
  EXPECT_EQ(scene->gravity, 9.81);
  const grid::GridTables tables = FindTables(*scene);
  const pressure::CellGeometry* cells = scene->pressure_scene->geometry.cells->data();
  double filled_total = 0.0;
  std::uint32_t cell_count = 0;
  for (std::uint32_t place = 0; place < ComputeCellPlaceCount(tables); ++place) {
    const grid::CellPlaceIndex cell{place};
    if (!grid::ComputeIsActiveCellPlace(tables, cell)) {
      continue;
    }
    ++cell_count;
    filled_total += cells[place].filled_volume;
    EXPECT_EQ(scene->pressure_scene->arrays.mixture_density.data()[place], 1400.0);
    EXPECT_EQ(scene->cell_viscosity[place], cells[place].content == pressure::CellContent::kLiquid ? 10.0 : 0.0);
  }
  EXPECT_EQ(cell_count, 1024U);
  EXPECT_NEAR(filled_total, 0.1 * 0.1 * 0.145, 1e-12);
}

// The floating cube scene: a cube 0.04 to 0.06 m in a box of 0.08 m, cells of 0.01 m (512 cells).
FloatingCubeSettings BuildFloatingCubeSettings() {
  return {
      .domain = {.x = 0.08, .y = 0.08, .z = 0.08},
      .w = 0.01,
      .cube = {.centre = {.x = 0.05, .y = 0.05, .z = 0.05}, .side = 0.02},
      .densities = {.liquid = 1400.0, .cube = 2800.0},
      .viscosity = 10.0,
  };
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ViscousScenesFunctional, FloatingCube_EighthsSumToFilledVolume) {
  const std::unique_ptr<ViscousScene> scene = BuildOrFail(BuildFloatingCubeSettings());
  ASSERT_NE(scene, nullptr);
  const grid::GridTables tables = FindTables(*scene);
  const pressure::GeometrySnapshot& geometry = scene->pressure_scene->geometry;
  ASSERT_NE(geometry.cell_eighths, nullptr);
  ASSERT_NE(geometry.face_piece_centres, nullptr);
  const double cell_volume = 0.01 * 0.01 * 0.01;
  double filled_total = 0.0;
  std::uint32_t solid_cell_count = 0;
  std::uint32_t cell_count = 0;
  for (std::uint32_t place = 0; place < ComputeCellPlaceCount(tables); ++place) {
    if (!grid::ComputeIsActiveCellPlace(tables, grid::CellPlaceIndex{place})) {
      continue;
    }
    ++cell_count;
    const pressure::CellGeometry& cell = geometry.cells->data()[place];
    const pressure::CellEighthGeometry& eighths = geometry.cell_eighths->data()[place];
    double eighths_sum = 0.0;
    for (const double eighth : eighths.filled_volume_in_cell_eighth) {
      eighths_sum += eighth;
    }
    EXPECT_NEAR(eighths_sum, cell.filled_volume, 1e-12 * cell_volume) << "cell place " << place;
    filled_total += cell.filled_volume;
    if (cell.content == pressure::CellContent::kSolid) {
      ++solid_cell_count;
    }
  }
  EXPECT_EQ(cell_count, 512U);
  // The cube is 2 x 2 x 2 cells, all solid, and the liquid fills the rest of the box.
  EXPECT_EQ(solid_cell_count, 8U);
  EXPECT_NEAR(filled_total, (0.08 * 0.08 * 0.08) - (0.02 * 0.02 * 0.02), 1e-12 * 0.08 * 0.08 * 0.08);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ViscousScenesFunctional, FloatingCube_FacesAtNonBinaryPlanesClosed) {
  const std::unique_ptr<ViscousScene> scene = BuildOrFail(BuildFloatingCubeSettings());
  ASSERT_NE(scene, nullptr);
  ASSERT_EQ(scene->solids.size(), 2U);
  EXPECT_EQ(scene->solids[1].shape, contact::SolidShape::kBox);
  EXPECT_EQ(scene->solid_slip_length[1], 0.0);
  const std::expected<void, SolidFacesFailure> closed = CheckSolidFacesClosed(*scene, 2);
  EXPECT_TRUE(closed.has_value());
  const std::expected<void, SolidFacesFailure> domain_closed = CheckSolidFacesClosed(*scene, 1);
  EXPECT_TRUE(domain_closed.has_value());

  // The planes 0.04 and 0.06 m are not binary fractions: without the snap, some lattice point on them has a distance
  // to the cube that is not 0.
  const grid::GridTables tables = FindTables(*scene);
  const contact::Solid& cube = scene->solids[1];
  std::uint32_t off_plane_count = 0;
  for (const double coordinate : {4 * 0.01, 6 * 0.01}) {
    const Vec3 point = {.x = coordinate, .y = 0.05, .z = 0.05};
    const double raw = contact::ComputeDistanceToSolid(cube, cube.pose_at_step_start, point).distance;
    if (raw != 0.0) {
      ++off_plane_count;
    }
  }
  EXPECT_GT(off_plane_count, 0U);

  // Each of the six cube planes holds 2 x 2 face pieces, all closed.
  const pressure::FacePieceGeometry* face_pieces = scene->pressure_scene->geometry.face_pieces->data();
  std::uint32_t closed_piece_count = 0;
  for (std::uint32_t place = 0; place < ComputeFacePlaceCount(tables); ++place) {
    const grid::FacePlaceIndex face{place};
    if (!IsPiece(tables, place)) {
      continue;
    }
    const Vec3 position = grid::ComputeFacePosition(tables, face);
    const std::array<double, 3> coordinates = {position.x, position.y, position.z};
    const auto axis = static_cast<std::size_t>(grid::ToAxis(face));
    const bool is_on_cube_plane =
        std::abs(coordinates[axis] - 0.04) < 1e-9 || std::abs(coordinates[axis] - 0.06) < 1e-9;
    bool is_across_inside = true;
    for (std::size_t other = 0; other < 3; ++other) {
      if (other != axis && (coordinates[other] <= 0.04 || coordinates[other] >= 0.06)) {
        is_across_inside = false;
      }
    }
    if (is_on_cube_plane && is_across_inside) {
      EXPECT_EQ(face_pieces[place].open_area, 0.0) << "face place " << place;
      ++closed_piece_count;
    }
  }
  EXPECT_EQ(closed_piece_count, 24U);
}

}  // namespace
}  // namespace fluidity::viscosity::testing
