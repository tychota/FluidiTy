#include "fluidity/viscosity/testing/viscosity_scenes.h"

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "fluidity/base/axis.h"
#include "fluidity/base/mat3.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/cell_corners.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/pressure/flow_imbalance.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/testing/held_values.h"
#include "fluidity/pressure/testing/pressure_scenes.h"
#include "fluidity/pressure/viscosity_geometry.h"

namespace fluidity::viscosity::testing {
namespace {

constexpr double kInfinity = std::numeric_limits<double>::infinity();

double ComputeShearOfHalf(double height) {
  return 0.5 * height;
}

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

// The x coordinate of the high x end of the shear channel of `layout` with `n`.
double ComputeShearEndX(SceneLayout layout, int n) {
  return (layout == SceneLayout::kSameSize ? 2.0 : 4.0) / n;
}

// The faces of axis X at the two x ends of a shear channel: their count, and each one's checks.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
void CheckGivenInletFaces(SceneLayout layout) {
  constexpr int kN = 8;
  const ShearChannelSettings settings = {.layout = layout, .n = kN, .profile = ComputeShearOfHalf};
  const std::unique_ptr<ViscousScene> scene = BuildOrFail(settings);
  ASSERT_NE(scene, nullptr);
  const grid::GridTables tables = FindTables(*scene);
  const pressure::EquationScene& pressure_scene = *scene->pressure_scene;
  const pressure::FacePieceGeometry* face_pieces = pressure_scene.geometry.face_pieces->data();
  const double* velocity_before_pressure = pressure_scene.arrays.velocity_before_pressure.data();
  const double* solid_normal_velocity = pressure_scene.solid.stored->solid_normal_velocity.data();
  std::optional<pressure::HeldFaceValues<double>> face_inertia =
      pressure::BuildHeldFaceValues<double>(pressure_scene.test_grid.grid, -1.0);
  ASSERT_TRUE(face_inertia.has_value());
  const std::expected<void, pressure::PressureFailure> inertia_found =
      pressure::ComputeFaceInertia(scene->equations, face_inertia->values);
  ASSERT_TRUE(inertia_found.has_value());

  const double high_end_x = ComputeShearEndX(layout, kN);
  std::uint32_t given_count = 0;
  for (std::uint32_t place = 0; place < ComputeFacePlaceCount(tables); ++place) {
    const grid::FacePlaceIndex face{place};
    if (!IsPiece(tables, place)) {
      continue;
    }
    const Vec3 position = grid::ComputeFacePosition(tables, face);
    const bool is_given =
        grid::ToAxis(face) == Axis::kX && (position.x == 0.0 || std::abs(position.x - high_end_x) < 1e-12);
    if (!is_given) {
      EXPECT_EQ(velocity_before_pressure[place], 0.0) << "face place " << place;
      continue;
    }
    ++given_count;
    const double profile = ComputeShearOfHalf(position.z);
    const double area = grid::ComputeFaceArea(tables, face);
    EXPECT_EQ(velocity_before_pressure[place], profile) << "face place " << place;
    EXPECT_EQ(solid_normal_velocity[place], profile) << "face place " << place;
    EXPECT_EQ(face_pieces[place].open_area, 0.0) << "face place " << place;
    EXPECT_NEAR(face_pieces[place].solid_volume_rate, area * profile, 1e-15) << "face place " << place;
    EXPECT_GT(face_pieces[place].solid_volume_rate, 0.0) << "face place " << place;
    EXPECT_EQ(face_inertia->values.data()[place], 0.0) << "face place " << place;
  }
  // Same size: 2 y cells x 8 z cells at each end. Size change: at each end 4 y cells x 4 z cells below z 0.5 and 2 x
  // 2 big cells above.
  const std::uint32_t expected_count = layout == SceneLayout::kSameSize ? 32U : 40U;
  EXPECT_EQ(given_count, expected_count);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(BuildViscousScene, ShearChannel_HasGivenInletFaces) {
  CheckGivenInletFaces(SceneLayout::kSameSize);
  CheckGivenInletFaces(SceneLayout::kSizeChange);
}

// The index of the nearest solid to `point`, the first on a tie, as the rate points find it.
std::uint32_t FindNearestSolidIndex(const ViscousScene& scene, Vec3 point) {
  const contact::SolidVelocitySample nearest = contact::ComputeSolidVelocitySample(
      scene.solids.data(),
      static_cast<std::uint32_t>(scene.solids.size()),
      0.0,
      point,
      kInfinity
  );
  EXPECT_TRUE(nearest.has_solid);
  return nearest.solid_index;
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(BuildViscousScene, ShearChannel_SolidsAndSlipLengthsInOrder) {
  for (const SceneLayout layout : {SceneLayout::kSameSize, SceneLayout::kSizeChange}) {
    const ShearChannelSettings settings = {
        .layout = layout,
        .n = 8,
        .top_speed = 0.3,
        .profile = nullptr,
        .base_slip_length = 0.5,
        .plate_slip_length = 0.25,
    };
    const std::unique_ptr<ViscousScene> scene = BuildOrFail(settings);
    ASSERT_NE(scene, nullptr);
    ASSERT_EQ(scene->solids.size(), 3U);
    ASSERT_EQ(scene->solid_slip_length.size(), 3U);
    EXPECT_EQ(scene->solids[0].solid_id, 1U);
    EXPECT_EQ(scene->solids[1].solid_id, 2U);
    EXPECT_EQ(scene->solids[2].solid_id, 3U);
    EXPECT_EQ(scene->solids[0].shape, contact::SolidShape::kDomainBox);
    EXPECT_EQ(scene->solids[1].shape, contact::SolidShape::kBox);
    EXPECT_EQ(scene->solids[2].shape, contact::SolidShape::kFlatSolid);
    EXPECT_EQ(scene->solid_slip_length[0], kInfinity);
    EXPECT_EQ(scene->solid_slip_length[1], 0.5);
    EXPECT_EQ(scene->solid_slip_length[2], 0.25);
    // The domain box closes the x and y sides only; the base and the plate close the bottom and the top.
    const contact::ClosedSides closed = scene->solids[0].closed;
    EXPECT_TRUE(closed.left && closed.right && closed.front && closed.back);
    EXPECT_FALSE(closed.bottom);
    EXPECT_FALSE(closed.top);
    // The plate moves +x at top_speed; the others are at rest.
    EXPECT_EQ(scene->solids[2].motion.linear_velocity.x, 0.3);
    EXPECT_EQ(scene->solids[1].motion.linear_velocity.x, 0.0);
    EXPECT_EQ(scene->solids[0].motion.linear_velocity.x, 0.0);

    // Rule (a) keeps the nearest solid and, on a tie, the lower index: at the centre of every Z face piece on the plane
    // z 0, the end cells included, that is the base (index 1), because the domain box's side is farther away; on the
    // plane z 1 it is the plate (index 2); at the centre of an X face at an x end it is the domain box (index 0).
    const grid::GridTables tables = FindTables(*scene);
    const double top_height = 1.0;
    const double high_end_x = ComputeShearEndX(layout, 8);
    std::uint32_t base_faces = 0;
    std::uint32_t plate_faces = 0;
    std::uint32_t end_faces = 0;
    for (std::uint32_t place = 0; place < ComputeFacePlaceCount(tables); ++place) {
      const grid::FacePlaceIndex face{place};
      if (!IsPiece(tables, place)) {
        continue;
      }
      const Vec3 position = grid::ComputeFacePosition(tables, face);
      if (grid::ToAxis(face) == Axis::kZ && position.z == 0.0) {
        EXPECT_EQ(FindNearestSolidIndex(*scene, position), 1U) << "face place " << place;
        ++base_faces;
      }
      if (grid::ToAxis(face) == Axis::kZ && std::abs(position.z - top_height) < 1e-12) {
        EXPECT_EQ(FindNearestSolidIndex(*scene, position), 2U) << "face place " << place;
        ++plate_faces;
      }
      if (grid::ToAxis(face) == Axis::kX && (position.x == 0.0 || std::abs(position.x - high_end_x) < 1e-12)) {
        EXPECT_EQ(FindNearestSolidIndex(*scene, position), 0U) << "face place " << place;
        ++end_faces;
      }
    }
    // Same size: 2 x 2 faces on each plane. Size change: 4 x 4 small cells at the base, 2 x 2 big cells at the plate.
    EXPECT_EQ(base_faces, layout == SceneLayout::kSameSize ? 4U : 16U);
    EXPECT_EQ(plate_faces, 4U);
    EXPECT_EQ(end_faces, layout == SceneLayout::kSameSize ? 32U : 40U);
  }
}

// The scene of the floating cube of the units: a cube 0.04 to 0.06 m in a box of 0.08 m, cells of 0.01 m (512 cells).
FloatingCubeSettings BuildSmallCubeSettings() {
  return {
      .domain = {.x = 0.08, .y = 0.08, .z = 0.08},
      .w = 0.01,
      .cube = {.centre = {.x = 0.05, .y = 0.05, .z = 0.05}, .side = 0.02},
      .densities = {.liquid = 1400.0, .cube = 2800.0},
      .viscosity = 10.0,
  };
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(BuildViscousScene, FloatingCube_EighthsSumToFilledVolume) {
  const std::unique_ptr<ViscousScene> scene = BuildOrFail(BuildSmallCubeSettings());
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
TEST(BuildViscousScene, FloatingCube_FacesAtNonBinaryPlanesClosed) {
  const std::unique_ptr<ViscousScene> scene = BuildOrFail(BuildSmallCubeSettings());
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

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
void CheckNoSolidTouchesLiquid(SceneLayout layout) {
  const std::unique_ptr<ViscousScene> scene =
      BuildOrFail(LiquidBlockInAirSettings{.layout = layout, .n = 8, .solids = {}});
  ASSERT_NE(scene, nullptr);
  ASSERT_EQ(scene->solids.size(), 1U);
  EXPECT_EQ(scene->solid_slip_length[0], kInfinity);
  const grid::GridTables tables = FindTables(*scene);
  const pressure::CellGeometry* cells = scene->pressure_scene->geometry.cells->data();
  std::uint32_t cell_count = 0;
  std::uint32_t liquid_count = 0;
  for (std::uint32_t place = 0; place < ComputeCellPlaceCount(tables); ++place) {
    const grid::CellPlaceIndex cell{place};
    if (!grid::ComputeIsActiveCellPlace(tables, cell)) {
      continue;
    }
    ++cell_count;
    if (cells[place].content != pressure::CellContent::kLiquid) {
      continue;
    }
    ++liquid_count;
    // Every corner of a liquid cell is 2 cells of the small size, 0.25 m, or more from every solid.
    const grid::CellCorners corners = grid::FindCornerPlaces(tables, cell);
    for (const grid::CornerPlaceIndex corner : corners.corners) {
      const Vec3 position = grid::ComputeCornerPosition(tables, corner);
      for (const contact::Solid& solid : scene->solids) {
        const double distance = contact::ComputeDistanceToSolid(solid, solid.pose_at_step_start, position).distance;
        EXPECT_GE(distance, 0.25 - 1e-12) << "cell place " << place;
      }
    }
  }
  EXPECT_EQ(cell_count, layout == SceneLayout::kSameSize ? 512U : 288U);
  // The cube [0.25, 0.75]^3: 4 x 4 x 4 cells of 0.125 m; with a size change 4 x 4 x 2 small cells below z 0.5 and
  // 2 x 2 x 1 big cells above.
  EXPECT_EQ(liquid_count, layout == SceneLayout::kSameSize ? 64U : 36U);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(BuildViscousScene, LiquidBlockInAir_NoSolidTouchesLiquid) {
  CheckNoSolidTouchesLiquid(SceneLayout::kSameSize);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(BuildViscousScene, LiquidBlockInAir_NoSolidTouchesLiquid_SizeChange) {
  CheckNoSolidTouchesLiquid(SceneLayout::kSizeChange);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
void CheckFreeBoxFacesClosed(SceneLayout layout) {
  // The cell [0.375, 0.5]^3: on the lattice, inside the liquid cube [0.25, 0.75]^3 with a cell of liquid around it.
  const contact::Box box = {
      .center = {.x = 0.4375, .y = 0.4375, .z = 0.4375},
      .axes = kIdentity,
      .half_size = {.x = 0.0625, .y = 0.0625, .z = 0.0625},
  };
  const LiquidBlockInAirSettings settings = {.layout = layout, .n = 8, .solids = {box}};
  const std::unique_ptr<ViscousScene> scene = BuildOrFail(settings);
  ASSERT_NE(scene, nullptr);
  ASSERT_EQ(scene->solids.size(), 2U);
  EXPECT_EQ(scene->solids[1].solid_id, 2U);
  EXPECT_EQ(scene->solids[1].shape, contact::SolidShape::kBox);
  EXPECT_EQ(scene->solid_slip_length[1], 0.0);
  EXPECT_TRUE(CheckSolidFacesClosed(*scene, 2).has_value());
  EXPECT_TRUE(CheckSolidFacesClosed(*scene, 1).has_value());
  const grid::GridTables tables = FindTables(*scene);
  const pressure::CellGeometry* cells = scene->pressure_scene->geometry.cells->data();
  const pressure::FacePieceGeometry* face_pieces = scene->pressure_scene->geometry.face_pieces->data();
  std::uint32_t solid_cell_count = 0;
  for (std::uint32_t place = 0; place < ComputeCellPlaceCount(tables); ++place) {
    if (grid::ComputeIsActiveCellPlace(tables, grid::CellPlaceIndex{place})
        && cells[place].content == pressure::CellContent::kSolid) {
      ++solid_cell_count;
    }
  }
  EXPECT_EQ(solid_cell_count, 1U);
  // The six faces of the box's cell are closed.
  std::uint32_t closed_piece_count = 0;
  for (std::uint32_t place = 0; place < ComputeFacePlaceCount(tables); ++place) {
    if (!IsPiece(tables, place)) {
      continue;
    }
    const grid::FacePlaceIndex face{place};
    const grid::CellPlaceIndex low = grid::FindCellLow(tables, face);
    const grid::CellPlaceIndex high = grid::FindCellHigh(tables, face);
    const bool is_beside_box =
        (low.value != grid::kNoIndex && cells[low.value].content == pressure::CellContent::kSolid)
        || (high.value != grid::kNoIndex && cells[high.value].content == pressure::CellContent::kSolid);
    if (is_beside_box) {
      EXPECT_EQ(face_pieces[place].open_area, 0.0) << "face place " << place;
      ++closed_piece_count;
    }
  }
  EXPECT_EQ(closed_piece_count, 6U);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(BuildViscousScene, LiquidBlockInAir_FreeBoxFacesClosed) {
  CheckFreeBoxFacesClosed(SceneLayout::kSameSize);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(BuildViscousScene, LiquidBlockInAir_FreeBoxFacesClosed_SizeChange) {
  CheckFreeBoxFacesClosed(SceneLayout::kSizeChange);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(BuildViscousScene, PlanarExtension_GivesEveryBoundaryFace) {
  const PlanarExtensionSettings settings = {.n = 8, .ratio = 10.0};
  const std::unique_ptr<ViscousScene> scene = BuildOrFail(settings);
  ASSERT_NE(scene, nullptr);
  ASSERT_EQ(scene->solids.size(), 1U);
  EXPECT_EQ(scene->solid_slip_length[0], kInfinity);
  const contact::ClosedSides closed = scene->solids[0].closed;
  EXPECT_TRUE(closed.left && closed.right && closed.front && closed.back && closed.bottom && closed.top);
  const grid::GridTables tables = FindTables(*scene);
  const pressure::EquationScene& pressure_scene = *scene->pressure_scene;
  const pressure::FacePieceGeometry* face_pieces = pressure_scene.geometry.face_pieces->data();
  const double* velocity_before_pressure = pressure_scene.arrays.velocity_before_pressure.data();
  const double* solid_normal_velocity = pressure_scene.solid.stored->solid_normal_velocity.data();
  std::uint32_t given_count = 0;
  for (std::uint32_t place = 0; place < ComputeFacePlaceCount(tables); ++place) {
    const grid::FacePlaceIndex face{place};
    if (!IsPiece(tables, place)) {
      continue;
    }
    const Vec3 position = grid::ComputeFacePosition(tables, face);
    const Axis axis = grid::ToAxis(face);
    const bool is_on_x_side = axis == Axis::kX && (position.x == 0.0 || std::abs(position.x - 1.0) < 1e-12);
    const bool is_on_y_side = axis == Axis::kY && (position.y == 0.0 || std::abs(position.y - 0.25) < 1e-12);
    const bool is_on_z_side = axis == Axis::kZ && (position.z == 0.0 || std::abs(position.z - 1.0) < 1e-12);
    if (!is_on_x_side && !is_on_y_side && !is_on_z_side) {
      EXPECT_EQ(velocity_before_pressure[place], 0.0);
      EXPECT_GT(face_pieces[place].open_area, 0.0);
      continue;
    }
    ++given_count;
    double expected = 0.0;
    if (is_on_x_side) {
      expected = position.x - 0.5;
    }
    if (is_on_z_side) {
      expected = 0.5 - position.z;
    }
    EXPECT_EQ(velocity_before_pressure[place], expected) << "face place " << place;
    EXPECT_EQ(solid_normal_velocity[place], expected) << "face place " << place;
    EXPECT_EQ(face_pieces[place].open_area, 0.0) << "face place " << place;
    EXPECT_NEAR(face_pieces[place].solid_volume_rate, grid::ComputeFaceArea(tables, face) * expected, 1e-15);
  }
  // Each y side has 8 x 8 faces, each x side 2 x 8 and each z side 8 x 2.
  EXPECT_EQ(given_count, 2U * (64U + 16U + 16U));
  // Viscosity 1 Pa s for x < 0.5 and the ratio above.
  const pressure::CellGeometry* cells = pressure_scene.geometry.cells->data();
  for (std::uint32_t place = 0; place < ComputeCellPlaceCount(tables); ++place) {
    const grid::CellPlaceIndex cell{place};
    if (!grid::ComputeIsActiveCellPlace(tables, cell) || cells[place].content != pressure::CellContent::kLiquid) {
      continue;
    }
    EXPECT_EQ(scene->cell_viscosity[place], grid::ComputeCellCenter(tables, cell).x < 0.5 ? 1.0 : 10.0);
  }
}

// Cells of 0.025 m: 4 x 4 x 8 cells, so the unit stays small; the stated size of 0.0125 m is built by the tests that
// run it.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(BuildViscousScene, SyrupColumn_HasSyrupToTheSurfaceUnderAnOpenTop) {
  const std::unique_ptr<ViscousScene> scene = BuildOrFail(SyrupColumnSettings{.cell_width = 0.025});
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
  EXPECT_EQ(cell_count, 128U);
  EXPECT_NEAR(filled_total, 0.1 * 0.1 * 0.145, 1e-12);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(BuildViscousScene, ClosedBox_IsFullOfLiquidWithOneSolid) {
  const std::unique_ptr<ViscousScene> scene =
      BuildOrFail(ClosedBoxSettings{.n = 4, .w = 0.01, .density = 1400.0, .viscosity = 10.0});
  ASSERT_NE(scene, nullptr);
  ASSERT_EQ(scene->solids.size(), 1U);
  EXPECT_EQ(scene->solid_slip_length[0], 0.0);
  const contact::ClosedSides closed = scene->solids[0].closed;
  EXPECT_TRUE(closed.left && closed.right && closed.front && closed.back && closed.bottom && closed.top);
  EXPECT_TRUE(CheckSolidFacesClosed(*scene, 1).has_value());
  const grid::GridTables tables = FindTables(*scene);
  const pressure::CellGeometry* cells = scene->pressure_scene->geometry.cells->data();
  std::uint32_t liquid_count = 0;
  for (std::uint32_t place = 0; place < ComputeCellPlaceCount(tables); ++place) {
    if (grid::ComputeIsActiveCellPlace(tables, grid::CellPlaceIndex{place})
        && cells[place].content == pressure::CellContent::kLiquid) {
      ++liquid_count;
      EXPECT_EQ(scene->cell_viscosity[place], 10.0);
    }
  }
  EXPECT_EQ(liquid_count, 64U);
  EXPECT_EQ(scene->equations.equation_count, 64U);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(CheckSolidFacesClosed, UnknownSolid_IsReported) {
  const std::unique_ptr<ViscousScene> scene = BuildOrFail(ClosedBoxSettings{});
  ASSERT_NE(scene, nullptr);
  const std::expected<void, SolidFacesFailure> checked = CheckSolidFacesClosed(*scene, 7);
  ASSERT_FALSE(checked.has_value());
  EXPECT_EQ(checked.error().problem, SolidFacesProblem::kUnknownSolid);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(SnapSolidDistance, WithinTheToleranceOfZero_IsZero) {
  EXPECT_EQ(SnapSolidDistance(1e-12, 0.01), 0.0);
  EXPECT_EQ(SnapSolidDistance(-1e-12, 0.01), 0.0);
  EXPECT_EQ(SnapSolidDistance(2e-11, 0.01), 2e-11);
  EXPECT_EQ(SnapSolidDistance(-2e-11, 0.01), -2e-11);
}

}  // namespace
}  // namespace fluidity::viscosity::testing
