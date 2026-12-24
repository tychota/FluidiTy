#include "fluidity/viscosity/testing/viscosity_scenes.h"

#include <gtest/gtest.h>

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
#include "fluidity/viscosity/deformation_rate.h"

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
        .ratio = 10.0,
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

    // The viscosity is 1 Pa s below z 0.5 and `ratio` above, in every liquid cell.
    const grid::GridTables cell_tables = FindTables(*scene);
    const pressure::CellGeometry* cells = scene->pressure_scene->geometry.cells->data();
    std::uint32_t liquid_count = 0;
    for (std::uint32_t place = 0; place < ComputeCellPlaceCount(cell_tables); ++place) {
      const grid::CellPlaceIndex cell{place};
      if (!grid::ComputeIsActiveCellPlace(cell_tables, cell)
          || cells[place].content != pressure::CellContent::kLiquid) {
        continue;
      }
      EXPECT_EQ(scene->cell_viscosity[place], grid::ComputeCellCenter(cell_tables, cell).z < 0.5 ? 1.0 : 10.0);
      ++liquid_count;
    }
    EXPECT_GT(liquid_count, 0U);
    // The faces on the planes z 0 and z 1 are closed by the base and by the plate.
    EXPECT_TRUE(CheckSolidFacesClosed(*scene, 2).has_value());
    EXPECT_TRUE(CheckSolidFacesClosed(*scene, 3).has_value());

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

// The driven plate box and the fixed boxes of the shear channel: the plate is a box that moves +x from its bottom
// plane, which is off the cell planes (0.53 m with cells of 0.125 m), past the domain top; each fixed box follows it in
// the solids with slip length 0; a bottom that is not below the domain top does not build.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(BuildViscousScene, ShearChannelWithDrivenBox_PlateIsABoxFromItsBottom) {
  const contact::Box fixed_box = {
      .center = {.x = 0.125, .y = 0.125, .z = 0.25},
      .axes = {.xx = 1.0, .xy = 0.0, .xz = 0.0, .yx = 0.0, .yy = 1.0, .yz = 0.0, .zx = 0.0, .zy = 0.0, .zz = 1.0},
      .half_size = {.x = 0.0625, .y = 0.0625, .z = 0.0625},
  };
  const std::vector<contact::Box> fixed_boxes = {fixed_box};
  const ShearChannelSettings settings = {
      .n = 8,
      .top_speed = 0.3,
      .plate = ShearPlateKind::kDrivenBox,
      .plate_bottom_height = 0.53,
      .fixed_boxes = &fixed_boxes,
  };
  const std::unique_ptr<ViscousScene> scene = BuildOrFail(settings);
  ASSERT_NE(scene, nullptr);
  ASSERT_EQ(scene->solids.size(), 4U);
  ASSERT_EQ(scene->solid_slip_length.size(), 4U);
  EXPECT_EQ(scene->solids[2].shape, contact::SolidShape::kBox);
  EXPECT_EQ(scene->solids[2].solid_id, 3U);
  EXPECT_EQ(scene->solids[2].motion.linear_velocity.x, 0.3);
  EXPECT_EQ(scene->solids[3].shape, contact::SolidShape::kBox);
  EXPECT_EQ(scene->solids[3].solid_id, 4U);
  EXPECT_EQ(scene->solids[3].motion.linear_velocity.x, 0.0);
  EXPECT_EQ(scene->solid_slip_length[3], 0.0);
  // The plate's bottom lies at z 0.53 over the whole channel and past its x ends, y sides and top.
  const auto compute_plate_distance = [&scene](Vec3 position) {
    return contact::ComputeDistanceToSolid(scene->solids[2], scene->solids[2].pose_at_step_start, position).distance;
  };
  EXPECT_NEAR(compute_plate_distance({.x = 0.125, .y = 0.125, .z = 0.5}), 0.03, 1e-12);
  EXPECT_NEAR(compute_plate_distance({.x = -0.1, .y = 0.3, .z = 0.5}), 0.03, 1e-12);
  EXPECT_NEAR(compute_plate_distance({.x = 0.125, .y = 0.125, .z = 0.6}), -0.07, 1e-12);
  EXPECT_LT(compute_plate_distance({.x = 0.125, .y = 0.125, .z = 1.2}), 0.0);
  // The solid normal velocity of an X face between the two x cells (x 0.125) is the plate's 0.3 where the plate covers
  // part of the face (cells of 0.125 m: the faces from z 0.5 up) and 0 below it.
  const grid::GridTables tables = FindTables(*scene);
  const double* solid_normal_velocity = scene->pressure_scene->solid.stored->solid_normal_velocity.data();
  int covered_face_count = 0;
  int uncovered_face_count = 0;
  for (std::uint32_t place = 0; place < ComputeFacePlaceCount(tables); ++place) {
    const grid::FacePlaceIndex face{place};
    if (!IsPiece(tables, place) || grid::ToAxis(face) != Axis::kX) {
      continue;
    }
    const Vec3 position = grid::ComputeFacePosition(tables, face);
    if (std::abs(position.x - 0.125) > 1e-12) {
      continue;
    }
    const bool is_covered = position.z + 0.0625 > 0.53;
    EXPECT_EQ(solid_normal_velocity[place], is_covered ? 0.3 : 0.0) << "face place " << place;
    ++(is_covered ? covered_face_count : uncovered_face_count);
  }
  // Two y cells in each of the z cells above and below the plate's bottom: 4 cells at z 0.5 and up, 4 below.
  EXPECT_EQ(covered_face_count, 2 * 4);
  EXPECT_EQ(uncovered_face_count, 2 * 4);
  // A bottom that is not below the domain top, or not above the base, has no scene.
  for (const double plate_bottom_height : {1.0, 1.5, 0.0, -0.5}) {
    EXPECT_FALSE(
        BuildViscousScene(
            ShearChannelSettings{
                .n = 8,
                .plate = ShearPlateKind::kDrivenBox,
                .plate_bottom_height = plate_bottom_height,
            }
        )
            .has_value()
    ) << "plate_bottom_height "
      << plate_bottom_height;
  }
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

// The stretched box with a size change at x 0.5: the viscosity splits there and the sides stay closed.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(BuildViscousScene, PlanarExtension_SizeChange) {
  const PlanarExtensionSettings settings = {.layout = SceneLayout::kSizeChange, .n = 8, .ratio = 10.0};
  const std::unique_ptr<ViscousScene> scene = BuildOrFail(settings);
  ASSERT_NE(scene, nullptr);
  ASSERT_EQ(scene->solids.size(), 1U);
  EXPECT_TRUE(CheckSolidFacesClosed(*scene, 1).has_value());
  const grid::GridTables tables = FindTables(*scene);
  EXPECT_EQ(tables.frame.size_level_count, 2U);
  const pressure::CellGeometry* cells = scene->pressure_scene->geometry.cells->data();
  std::uint32_t liquid_count = 0;
  for (std::uint32_t place = 0; place < ComputeCellPlaceCount(tables); ++place) {
    const grid::CellPlaceIndex cell{place};
    if (!grid::ComputeIsActiveCellPlace(tables, cell) || cells[place].content != pressure::CellContent::kLiquid) {
      continue;
    }
    EXPECT_EQ(scene->cell_viscosity[place], grid::ComputeCellCenter(tables, cell).x < 0.5 ? 1.0 : 10.0);
    ++liquid_count;
  }
  EXPECT_GT(liquid_count, 0U);
}

// Cells of 0.025 m: 4 x 4 x 8 cells, so the unit stays small; the functional test viscosity_scenes builds the stated
// size of 0.0125 m.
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
    EXPECT_EQ(scene->cell_viscosity[place], cells[place].filled_volume > 0 ? 10.0 : 0.0);
  }
  EXPECT_EQ(cell_count, 128U);
  EXPECT_NEAR(filled_total, 0.1 * 0.1 * 0.145, 1e-12);
}

// A surface at 0.13 m in cells of 0.025 m: the top cells of the column hold liquid (z 0.125 to 0.13) under a centre in
// air (0.1375 m). They are kAir with filled_volume > 0, and they have the viscosity of the syrup.
TEST(BuildViscousScene, SyrupColumn_SurfaceCellWithAirAtItsCentre_HasTheViscosity) {
  const std::unique_ptr<ViscousScene> scene =
      BuildOrFail(SyrupColumnSettings{.cell_width = 0.025, .surface_height = 0.13});
  ASSERT_NE(scene, nullptr);
  const grid::GridTables tables = FindTables(*scene);
  const pressure::CellGeometry* cells = scene->pressure_scene->geometry.cells->data();
  std::uint32_t air_cell_with_liquid_count = 0;
  for (std::uint32_t place = 0; place < ComputeCellPlaceCount(tables); ++place) {
    if (!grid::ComputeIsActiveCellPlace(tables, grid::CellPlaceIndex{place}) || cells[place].filled_volume <= 0) {
      continue;
    }
    EXPECT_EQ(scene->cell_viscosity[place], 10.0);
    air_cell_with_liquid_count += cells[place].content == pressure::CellContent::kAir ? 1 : 0;
  }
  EXPECT_EQ(air_cell_with_liquid_count, 16U);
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

// The free plate of the coupled terms scene closes the top piece of cells 4 to 7 (z = 0.2 m), and pressure's free solid
// term holds only the change of its motion over the step, so the geometry must carry the flow of the motion before
// pressure there: area x the plate's velocity along z at the piece's centre, V_z + Omega_x r_y - Omega_y r_x with r the
// centre minus the origin. Cell 4's piece at (0.05, 0.05, 0.2): r = (-0.07, -0.03, -0.04), V_z = 0.005 m/s, Omega =
// (0.1, -0.2, 0.3) rad/s: 0.005 - 0.003 - 0.014 = -0.012 m/s, so -1.2e-4 m3/s through 0.01 m2.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(BuildViscousScene, CoupledTermsPlate_ClosedPiecesCarryThePlateMotion) {
  const CoupledTermsSceneSettings settings;
  const std::unique_ptr<ViscousScene> scene = BuildOrFail(settings);
  ASSERT_NE(scene, nullptr);
  const grid::GridTables tables = FindTables(*scene);
  const pressure::FacePieceGeometry* face_pieces = scene->pressure_scene->geometry.face_pieces->data();
  int checked_count = 0;
  for (std::int32_t y = 0; y < 2; ++y) {
    for (std::int32_t x = 0; x < 2; ++x) {
      const grid::FacePlaceIndex face =
          grid::FindFacePlace(tables, grid::ToFacePieceId(Axis::kZ, grid::SizeLevel{0}, {.x = x, .y = y, .z = 2}));
      ASSERT_NE(face.value, grid::kNoIndex);
      const Vec3 centre = grid::ComputeFacePosition(tables, face);
      const Vec3 arm = centre - settings.solid_origin;
      const double velocity_along_z = settings.solid_velocity.z + (settings.solid_angular_velocity.x * arm.y)
          - (settings.solid_angular_velocity.y * arm.x);
      EXPECT_EQ(face_pieces[face.value].open_area, 0.0) << "x " << x << " y " << y;
      EXPECT_NEAR(face_pieces[face.value].solid_volume_rate, 0.01 * velocity_along_z, 1e-18) << "x " << x << " y " << y;
      ++checked_count;
    }
  }
  EXPECT_EQ(checked_count, 4);
  const grid::FacePlaceIndex cell_4_top =
      grid::FindFacePlace(tables, grid::ToFacePieceId(Axis::kZ, grid::SizeLevel{0}, {.x = 0, .y = 0, .z = 2}));
  EXPECT_NEAR(face_pieces[cell_4_top.value].solid_volume_rate, -1.2e-4, 1e-18);
}

// The cylinder's surface velocity omega x r along `axis` at `position`: -omega y on an X face, omega x on a Y face, 0
// on a Z face (m/s).
double ComputeSpeedAlongAxis(const RotatingCylinderSettings& settings, Vec3 position, Axis axis) {
  if (axis == Axis::kX) {
    return -settings.angular_speed * position.y;
  }
  if (axis == Axis::kY) {
    return settings.angular_speed * position.x;
  }
  return 0.0;
}

// The rotating cylinder scene on cells of 0.025 m (8 x 8 x 2 cells, the cylinder 2 cells in radius): the solids in
// order, and the solid normal velocity and the velocity before pressure of every face the cylinder blocks, on all three
// axes: the cylinder's surface velocity omega x r along the axis (-omega y on an X face, omega x on a Y face, 0 on a Z
// face), not 0. A face that reads 0 where the cylinder moves it pushes the liquid the wrong way. On a face the cylinder
// blocks in part, r is the centroid of the blocked part, (A c - A_open c_open) / A_blocked, not the face's centre, and
// the face's solid_volume_rate is A_blocked times that velocity: the flow of the turn through the blocked part. Some of
// those faces read a value other than the centre's, so a scene that reads the centre fails.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(BuildViscousScene, RotatingCylinder_BlockedFacesReadTheCylinderSpeed) {
  const RotatingCylinderSettings settings = {.cell_width = 0.025};
  const std::unique_ptr<ViscousScene> scene = BuildOrFail(settings);
  ASSERT_NE(scene, nullptr);
  ASSERT_EQ(scene->solids.size(), kRotatingCylinderEntry + 1);
  EXPECT_EQ(scene->solid_slip_length[0], kInfinity);
  for (std::size_t entry = 1; entry <= kRotatingCylinderEntry; ++entry) {
    EXPECT_EQ(scene->solid_slip_length[entry], 0.0) << "entry " << entry;
    EXPECT_EQ(scene->solids[entry].solid_id, entry + 1);
  }
  const contact::Solid& cylinder = scene->solids[kRotatingCylinderEntry];
  EXPECT_EQ(cylinder.shape, contact::SolidShape::kCylinder);
  EXPECT_EQ(cylinder.motion.angular_velocity.z, settings.angular_speed);
  EXPECT_EQ(cylinder.motion.linear_velocity.x, 0.0);
  EXPECT_FALSE(scene->solids[0].closed.left);
  EXPECT_TRUE(scene->solids[0].closed.bottom);
  EXPECT_TRUE(scene->solids[0].closed.top);
  const grid::GridTables tables = FindTables(*scene);
  const pressure::EquationScene& pressure_scene = *scene->pressure_scene;
  const double* solid_normal_velocity = pressure_scene.solid.stored->solid_normal_velocity.data();
  const double* velocity_before_pressure = pressure_scene.arrays.velocity_before_pressure.data();
  const pressure::FacePieceGeometry* face_pieces = pressure_scene.geometry.face_pieces->data();
  const pressure::FacePieceCentre* face_piece_centres = pressure_scene.geometry.face_piece_centres->data();
  int blocked_x_count = 0;
  int blocked_y_count = 0;
  int centroid_moved_count = 0;
  for (std::uint32_t place = 0; place < ComputeFacePlaceCount(tables); ++place) {
    if (!IsPiece(tables, place)) {
      continue;
    }
    const grid::FacePlaceIndex face{place};
    const Vec3 position = grid::ComputeFacePosition(tables, face);
    const double radius = std::sqrt((position.x * position.x) + (position.y * position.y));
    const Axis axis = grid::ToAxis(face);
    const double speed_along_axis = ComputeSpeedAlongAxis(settings, position, axis);
    const bool is_beside_cylinder = radius - settings.inner_radius <= settings.cell_width;
    const double piece_area = grid::ComputeFaceArea(tables, face);
    const double open_area = face_pieces[place].open_area;
    const double blocked_area = piece_area - open_area;
    const bool is_blocked_in_part = open_area > 0.0 && blocked_area > kSolidPlaneTolerance * piece_area;
    if (is_beside_cylinder && is_blocked_in_part) {
      const Vec3 open_centre = face_piece_centres[place].liquid_covered_open_centre;
      const Vec3 blocked_centroid = {
          .x = ((piece_area * position.x) - (open_area * open_centre.x)) / blocked_area,
          .y = ((piece_area * position.y) - (open_area * open_centre.y)) / blocked_area,
          .z = ((piece_area * position.z) - (open_area * open_centre.z)) / blocked_area,
      };
      const double centroid_speed = ComputeSpeedAlongAxis(settings, blocked_centroid, axis);
      const double tolerance = 1e-15 + (1e-13 * std::abs(centroid_speed));
      EXPECT_NEAR(solid_normal_velocity[place], centroid_speed, tolerance) << "face place " << place;
      EXPECT_NEAR(face_pieces[place].solid_volume_rate, blocked_area * centroid_speed, tolerance * blocked_area)
          << "face place " << place;
      centroid_moved_count += std::abs(centroid_speed - speed_along_axis) > 1e-6 ? 1 : 0;
      continue;
    }
    EXPECT_EQ(solid_normal_velocity[place], is_beside_cylinder ? speed_along_axis : 0.0) << "face place " << place;
    const bool is_blocked_inside = face_pieces[place].open_area == 0.0 && radius < settings.inner_radius;
    if (is_blocked_inside) {
      EXPECT_EQ(velocity_before_pressure[place], speed_along_axis) << "face place " << place;
      blocked_x_count += (axis == Axis::kX && speed_along_axis != 0.0) ? 1 : 0;
      blocked_y_count += (axis == Axis::kY && speed_along_axis != 0.0) ? 1 : 0;
    }
  }
  EXPECT_GT(blocked_x_count, 0);
  EXPECT_GT(blocked_y_count, 0);
  EXPECT_GT(centroid_moved_count, 0);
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
