// Functional test of the viscosity scenes: the scenes that are too large for a unit, built at their stated size.
//
// Purpose: check the default syrup column (8 x 8 x 16 cells of 0.0125 m) and the floating cube (512 cells of 0.01 m),
//   each of which takes more than a unit's 50 ms to build and check in a debug build, and that the floating cube's
//   liquid makes room for the cube over two steps of the joint solve.
// Uses:    BuildViscousScene, CheckSolidFacesClosed, ApplyFreeSolidFlows (viscosity/testing/viscosity_scenes.h),
//          BuildRatePointFixture, ApplyLiquidViscosity, BuildHeldSolvedArrays, RunViscousSceneSteps
//          (viscosity/testing/rate_point_fixture.h)

#include "fluidity/viscosity/testing/viscosity_scenes.h"

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <iostream>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include "fluidity/base/axis.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/testing/pressure_scenes.h"
#include "fluidity/pressure/viscosity_geometry.h"
#include "fluidity/viscosity/solve_viscosity_and_pressure.h"
#include "fluidity/viscosity/testing/rate_point_fixture.h"
#include "fluidity/viscosity/viscosity_error.h"
#include "fluidity/viscosity/viscous_solid_types.h"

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
    EXPECT_EQ(scene->cell_viscosity[place], cells[place].filled_volume > 0 ? 10.0 : 0.0);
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

// The two free boxes scene: two free solids with their own records, motions and pushes, solids 1 and 2 after the
// domain box, and the pushes by solid then by equation index.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ViscousScenesFunctional, TwoFreeBoxes_HoldTwoFreeSolidsWithTheirPushes) {
  const std::unique_ptr<ViscousScene> scene = BuildOrFail(BuildTwoFreeBoxesSettings());
  ASSERT_NE(scene, nullptr);
  ASSERT_EQ(scene->free_solids.size(), 2U);
  EXPECT_EQ(scene->free_solids[0].solid_entry, 1U);
  EXPECT_EQ(scene->free_solids[1].solid_entry, 2U);
  EXPECT_EQ(scene->solids.size(), 3U);
  EXPECT_EQ(scene->free_solid_motion_before_pressure.size(), 12U);
  EXPECT_EQ(scene->free_cubes.size(), 2U);
  const std::vector<pressure::FreeSolidPush>& pushes = scene->pressure_scene->arrays.free_solid_pushes;
  ASSERT_FALSE(pushes.empty());
  bool is_second_solid_pushed = false;
  for (std::size_t index = 1; index < pushes.size(); ++index) {
    const bool is_in_order = pushes[index - 1].solid_index < pushes[index].solid_index
        || (pushes[index - 1].solid_index == pushes[index].solid_index
            && pushes[index - 1].equation_index <= pushes[index].equation_index);
    EXPECT_TRUE(is_in_order) << "push " << index;
    is_second_solid_pushed = is_second_solid_pushed || pushes[index].solid_index == 1;
  }
  EXPECT_TRUE(is_second_solid_pushed);
}

// A second cube that touches the first, or lies one cell from a side, is not a scene.
TEST(ViscousScenesFunctional, SecondCubeTooCloseToTheFirstOrToASide_IsBadInput) {
  FloatingCubeSettings touching = BuildTwoFreeBoxesSettings();
  touching.second_cube = CubePlacement{.centre = {.x = 0.05, .y = 0.04, .z = 0.04}, .side = 0.02};
  const auto touching_scene = BuildViscousScene(touching);
  ASSERT_FALSE(touching_scene.has_value());
  EXPECT_EQ(touching_scene.error().error, pressure::PressureError::kBadInput);
  FloatingCubeSettings near_side = BuildTwoFreeBoxesSettings();
  near_side.second_cube = CubePlacement{.centre = {.x = 0.09, .y = 0.04, .z = 0.04}, .side = 0.02};
  const auto near_side_scene = BuildViscousScene(near_side);
  ASSERT_FALSE(near_side_scene.has_value());
  EXPECT_EQ(near_side_scene.error().error, pressure::PressureError::kBadInput);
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

// The pieces between a cube cell and a liquid cell: closed, one end in the cube (a kSolid cell) and the other a liquid
// cell, in ascending face place.
std::vector<std::uint32_t> FindCubePieces(const ViscousScene& scene) {
  const grid::GridTables tables = FindTables(scene);
  const pressure::GeometrySnapshot& geometry = scene.pressure_scene->geometry;
  std::vector<std::uint32_t> cube_pieces;
  for (std::uint32_t place = 0; place < ComputeFacePlaceCount(tables); ++place) {
    const grid::FacePlaceIndex face{place};
    if (tables.face_piece_kinds[place] != grid::FacePieceKind::kBetweenCells) {
      continue;
    }
    if (geometry.face_pieces->data()[place].open_area != 0.0) {
      continue;
    }
    const pressure::CellContent low_content = geometry.cells->data()[grid::FindCellLow(tables, face).value].content;
    const pressure::CellContent high_content = geometry.cells->data()[grid::FindCellHigh(tables, face).value].content;
    const bool is_low_in_cube = low_content == pressure::CellContent::kSolid;
    const bool is_high_in_cube = high_content == pressure::CellContent::kSolid;
    if (is_low_in_cube != is_high_in_cube) {
      cube_pieces.push_back(place);
    }
  }
  return cube_pieces;
}

// The flow of a rigid motion (V, Omega about `centre`) through a piece of area `area` at `position` along +axis (m3/s),
// written out by component.
double
ComputeRigidFlow(const std::array<double, 6>& motion, Vec3 centre, Vec3 position, std::size_t axis, double area) {
  const Vec3 arm = position - centre;
  const std::array<double, 3> turning_velocity = {
      (motion[4] * arm.z) - (motion[5] * arm.y),
      (motion[5] * arm.x) - (motion[3] * arm.z),
      (motion[3] * arm.y) - (motion[4] * arm.x),
  };
  return area * (motion[axis] + turning_velocity[axis]);
}

// The 24 pieces the cube closes carry the flow of its motion before pressure, which pressure's free solid term needs:
// that term holds only the change of the motion over the step. The scene's motion is -g dt on Vz; a motion that turns
// is then given and applied again.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ViscousScenesFunctional, FloatingCube_ClosedPiecesCarryTheCubeMotion) {
  const FloatingCubeSettings settings = BuildFloatingCubeSettings();
  const std::unique_ptr<ViscousScene> scene = BuildOrFail(settings);
  ASSERT_NE(scene, nullptr);
  const grid::GridTables tables = FindTables(*scene);
  const pressure::FacePieceGeometry* face_pieces = scene->pressure_scene->geometry.face_pieces->data();
  const std::vector<std::uint32_t> cube_pieces = FindCubePieces(*scene);
  ASSERT_EQ(cube_pieces.size(), 24U);
  const double face_area = settings.w * settings.w;
  const std::array<double, 6> sinking = {0.0, 0.0, -settings.gravity * settings.dt, 0.0, 0.0, 0.0};
  const std::array<double, 6> turning = {0.1, -0.2, 0.3, 1.0, 2.0, 3.0};  // m/s, then rad/s.
  for (const std::array<double, 6>& motion : {sinking, turning}) {
    for (std::size_t value = 0; value < motion.size(); ++value) {
      scene->free_solid_motion_before_pressure[value] = motion[value];
    }
    ApplyFreeSolidFlows(*scene);
    for (const std::uint32_t place : cube_pieces) {
      const grid::FacePlaceIndex face{place};
      const double expected = ComputeRigidFlow(
          motion,
          settings.cube.centre,
          grid::ComputeFacePosition(tables, face),
          static_cast<std::size_t>(grid::ToAxis(face)),
          face_area
      );
      // The two products of the turning flow round differently from the cross product of the builder.
      EXPECT_NEAR(face_pieces[place].solid_volume_rate, expected, 1e-15 * face_area) << "face place " << place;
    }
  }
}

// The flow up through the plane of the cube's middle, z = cube.centre.z, after the solve (m3/s): the liquid's through
// the open Z pieces whose centre lies on it, and the cube's, its cross-section times its solved Vz. The pieces inside
// the cube are closed. NaN when the solve wrote no velocity.
double ComputeFlowUpThroughPlane(const RatePointFixture& fixture, const HeldSolvedArrays& solved, CubePlacement cube) {
  if (!solved.velocity_after_pressure.has_value()) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  const double height = cube.centre.z;
  const double cube_area = cube.side * cube.side;
  const grid::GridTables tables = FindTables(*fixture.scene);
  const pressure::FacePieceGeometry* face_pieces = fixture.scene->pressure_scene->geometry.face_pieces->data();
  const double* velocity = solved.velocity_after_pressure->values.data();
  double liquid_flow = 0.0;
  for (std::uint32_t place = 0; place < ComputeFacePlaceCount(tables); ++place) {
    const grid::FacePlaceIndex face{place};
    if (!IsPiece(tables, place) || grid::ToAxis(face) != Axis::kZ) {
      continue;
    }
    if (std::abs(grid::ComputeFacePosition(tables, face).z - height) > 1e-9) {
      continue;
    }
    liquid_flow += face_pieces[place].open_area * velocity[place];
  }
  return liquid_flow + (cube_area * solved.free_solid_motion[2]);
}

// The liquid makes room for the sinking cube: in the closed box the flow up through the plane of the cube's middle,
// liquid and cube together, is the flow imbalance of the cells below it, which the solve accepts at the pressure
// module's limit. Two steps from rest at 10 Pa s, the pose held: the second step's flow comes from the step start, at
// the motion the first step solved plus -g dt. Without the cube's flow in the geometry the liquid only answers the
// change of the cube's motion, and the plane's flow is the cube's flow before pressure, -4e-4 m2 x 9.81e-3 m/s.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ViscousScenesFunctional, FloatingCube_LiquidMakesRoomForTheSinkingCube) {
  const FloatingCubeSettings settings = BuildFloatingCubeSettings();
  const std::unique_ptr<RatePointFixture> fixture = BuildRatePointFixture(settings);
  ASSERT_NE(fixture, nullptr);
  ApplyLiquidViscosity(*fixture, settings.viscosity);
  const std::unique_ptr<HeldSolvedArrays> solved = BuildHeldSolvedArrays(*fixture);
  ASSERT_NE(solved, nullptr);
  const double cube_area = settings.cube.side * settings.cube.side;
  const double plane_height = settings.cube.centre.z;
  std::vector<double> plane_flow;
  std::vector<double> cube_flow;
  const auto record_flows = [&](int /*step_index*/) {
    plane_flow.push_back(ComputeFlowUpThroughPlane(*fixture, *solved, settings.cube));
    cube_flow.push_back(cube_area * solved->free_solid_motion[2]);
  };
  const ViscositySettings solve_settings{};
  const std::expected<std::vector<ViscosityResult>, ViscosityFailure> results =
      RunViscousSceneSteps(*fixture, *solved, 2, solve_settings, record_flows);
  ASSERT_TRUE(results.has_value()) << "error " << static_cast<int>(results.error().error);
  for (const ViscosityResult& result : *results) {
    std::cout << "floating cube step: " << result.pressure_iteration_count << " outer iterations, "
              << result.velocity_solve_count << " inner solves, " << result.velocity_iteration_count
              << " inner iterations\n";
  }
  // The bound: the acceptance limit of every liquid cell below the plane, max_volume_error_rate x filled_volume.
  const grid::GridTables tables = FindTables(*fixture->scene);
  const pressure::CellGeometry* cells = fixture->scene->pressure_scene->geometry.cells->data();
  double liquid_volume_below = 0.0;
  for (std::uint32_t place = 0; place < ComputeCellPlaceCount(tables); ++place) {
    const grid::CellPlaceIndex cell{place};
    if (grid::ComputeIsActiveCellPlace(tables, cell) && grid::ComputeCellCenter(tables, cell).z < plane_height) {
      liquid_volume_below += cells[place].filled_volume;
    }
  }
  const double flow_bound = solve_settings.pressure_acceptance.max_volume_error_rate * liquid_volume_below;
  ASSERT_EQ(plane_flow.size(), 2U);
  for (std::size_t step = 0; step < plane_flow.size(); ++step) {
    std::cout << "step " << step + 1 << ": flow up through the plane " << plane_flow[step] << " m3/s, the cube's "
              << cube_flow[step] << " m3/s, bound " << flow_bound << " m3/s\n";
    EXPECT_LT(cube_flow[step], -10.0 * flow_bound) << "the cube sinks, step " << step + 1;
    EXPECT_LE(std::abs(plane_flow[step]), flow_bound) << "step " << step + 1;
  }
}

// The springy layer: 16 top faces, each blocking-material face with one near face that repeats its mass and velocity,
// at the spring's velocity before pressure.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ViscousScenesFunctional, SpringyLayer_HasSixteenTopFacesWithTheirNearFaces) {
  const std::unique_ptr<ViscousScene> scene = BuildOrFail(SpringyLayerSettings{});
  ASSERT_NE(scene, nullptr);
  const grid::GridTables tables = FindTables(*scene);
  ASSERT_EQ(scene->blocking_faces.size(), 16U);
  ASSERT_EQ(scene->material_faces.size(), 16U);
  EXPECT_EQ(scene->equations.blocking_material_face_count, 16U);
  EXPECT_TRUE(scene->free_solids.empty());
  EXPECT_EQ(scene->solids.size(), 1U);
  // x* = -(A p_1 + m g) / k = -(0.0025 x 1716.75 + 0.0375 x 9.81) / 475 m, then x = x* + 0.005 m, and the velocity
  // before pressure is dt (-k x - m g) / m.
  const double face_mass = 300.0 * 0.05 * 0.05 * 0.05;
  const double rest_extension = -((0.0025 * 1716.75) + (face_mass * 9.81)) / 475.0;
  const double extension = rest_extension + 0.005;
  const double expected_velocity = 0.01 * (((-475.0 * extension) - (face_mass * 9.81)) / face_mass);
  for (std::size_t index = 0; index < scene->blocking_faces.size(); ++index) {
    const pressure::BlockingMaterialFace& blocking_face = scene->blocking_faces[index];
    const ViscousMaterialFace& near_face = scene->material_faces[index];
    EXPECT_EQ(near_face.face_piece_index.value, blocking_face.face_piece_index.value);
    EXPECT_EQ(near_face.blocking_face_index, index);
    EXPECT_EQ(near_face.face_mass, blocking_face.face_mass);
    EXPECT_EQ(near_face.velocity_before_pressure, blocking_face.velocity_before_pressure);
    EXPECT_NEAR(blocking_face.face_mass, face_mass, 1e-15);
    EXPECT_NEAR(blocking_face.velocity_before_pressure, expected_velocity, 1e-12);
    EXPECT_NEAR(grid::ComputeFacePosition(tables, blocking_face.face_piece_index).z, 0.1, 1e-12);
    EXPECT_NEAR(blocking_face.blocked_area, 0.0025, 1e-15);
  }
}

// The layer with the free box, at 0.025 m (the box is two cells from each wall): the box's faces are closed and are not
// blocking faces, and the box holds one push for each liquid cell face beside it (6 sides of 4 x 4 faces).
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ViscousScenesFunctional, SpringyLayerWithBox_BoxFacesClosedAndPushedByNinetySixFaces) {
  const std::unique_ptr<ViscousScene> scene =
      BuildOrFail(SpringyLayerSettings{.cell_width = 0.025, .has_free_box = true});
  ASSERT_NE(scene, nullptr);
  EXPECT_EQ(scene->blocking_faces.size(), 64U);
  ASSERT_EQ(scene->free_solids.size(), 1U);
  EXPECT_EQ(scene->free_solids[0].solid_entry, 1U);
  EXPECT_DOUBLE_EQ(scene->free_solids[0].mass, 1.0);
  EXPECT_EQ(scene->equations.free_solid_pushes.size(), 96U);
  ASSERT_EQ(scene->free_solid_motion_before_pressure.size(), 6U);
  EXPECT_DOUBLE_EQ(scene->free_solid_motion_before_pressure[2], -9.81 * 0.01);
  const std::expected<void, SolidFacesFailure> closed = CheckSolidFacesClosed(*scene, 2);
  EXPECT_TRUE(closed.has_value()) << "problem " << static_cast<int>(closed.error().problem) << " at place "
                                  << closed.error().place;
  // The pushes along a pair of opposite directions cancel in a force sum.
  Vec3 net_force = {.x = 0.0, .y = 0.0, .z = 0.0};
  for (const pressure::FreeSolidPush& push : scene->equations.free_solid_pushes) {
    net_force = net_force + push.force_per_pressure;
  }
  EXPECT_NEAR(net_force.x, 0.0, 1e-15);
  EXPECT_NEAR(net_force.y, 0.0, 1e-15);
  EXPECT_NEAR(net_force.z, 0.0, 1e-15);
}

// The free box of the springy layer carries its motion before pressure, -g dt on Vz, through the 96 pieces it closes
// (4 x 4 on each of its 6 sides, cells of 0.025 m), as the floating cube does: the 16 under it and the 16 over it
// carry 0.025^2 x -9.81 x 0.01 m3/s, the 64 of its sides 0. Then a turning motion is given and applied again.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ViscousScenesFunctional, SpringyLayerWithBox_ClosedPiecesCarryTheBoxMotion) {
  const SpringyLayerSettings settings = {.cell_width = 0.025, .has_free_box = true};
  const std::unique_ptr<ViscousScene> scene = BuildOrFail(settings);
  ASSERT_NE(scene, nullptr);
  ASSERT_EQ(scene->free_cubes.size(), 1U);
  const grid::GridTables tables = FindTables(*scene);
  const pressure::FacePieceGeometry* face_pieces = scene->pressure_scene->geometry.face_pieces->data();
  const double half_side = 0.5 * settings.free_box.side;
  const auto is_inside_box = [&](Vec3 point) {
    const Vec3 offset = point - settings.free_box.centre;
    return std::abs(offset.x) < half_side && std::abs(offset.y) < half_side && std::abs(offset.z) < half_side;
  };
  std::vector<std::uint32_t> box_pieces;
  for (std::uint32_t place = 0; place < ComputeFacePlaceCount(tables); ++place) {
    const grid::FacePlaceIndex face{place};
    if (tables.face_piece_kinds[place] != grid::FacePieceKind::kBetweenCells) {
      continue;
    }
    const bool is_low_inside = is_inside_box(grid::ComputeCellCenter(tables, grid::FindCellLow(tables, face)));
    const bool is_high_inside = is_inside_box(grid::ComputeCellCenter(tables, grid::FindCellHigh(tables, face)));
    if (is_low_inside != is_high_inside) {
      EXPECT_EQ(face_pieces[place].open_area, 0.0) << "face place " << place;
      box_pieces.push_back(place);
    }
  }
  ASSERT_EQ(box_pieces.size(), 96U);
  const double face_area = settings.cell_width * settings.cell_width;
  const std::array<double, 6> sinking = {0.0, 0.0, -settings.gravity * settings.dt, 0.0, 0.0, 0.0};
  const std::array<double, 6> turning = {0.1, -0.2, 0.3, 1.0, 2.0, 3.0};  // m/s, then rad/s.
  int checked_count = 0;
  for (const std::array<double, 6>& motion : {sinking, turning}) {
    if (motion != sinking) {
      for (std::size_t value = 0; value < motion.size(); ++value) {
        scene->free_solid_motion_before_pressure[value] = motion[value];
      }
      ApplyFreeSolidFlows(*scene);
    }
    for (const std::uint32_t place : box_pieces) {
      const grid::FacePlaceIndex face{place};
      const double expected = ComputeRigidFlow(
          motion,
          settings.free_box.centre,
          grid::ComputeFacePosition(tables, face),
          static_cast<std::size_t>(grid::ToAxis(face)),
          face_area
      );
      EXPECT_NEAR(face_pieces[place].solid_volume_rate, expected, 1e-15 * face_area) << "face place " << place;
      ++checked_count;
    }
  }
  EXPECT_EQ(checked_count, 192);
}

TEST(ViscousScenesFunctional, BathLayer_HasSixteenBottomFaces) {
  const std::unique_ptr<ViscousScene> scene = BuildOrFail(BathLayerSettings{});
  ASSERT_NE(scene, nullptr);
  ASSERT_EQ(scene->blocking_faces.size(), 16U);
  ASSERT_EQ(scene->material_faces.size(), 16U);
  EXPECT_NEAR(scene->blocking_faces[0].face_mass, 0.0125, 1e-15);
  EXPECT_NEAR(scene->blocking_faces[0].velocity_before_pressure, -9.81 * 0.01, 1e-15);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ViscousScenesFunctional, GasColumn_HasOneBlobOfTwentyFourCells) {
  const std::unique_ptr<ViscousScene> scene = BuildOrFail(GasColumnSettings{});
  ASSERT_NE(scene, nullptr);
  ASSERT_EQ(scene->sealed_gas_blobs.size(), 1U);
  EXPECT_EQ(scene->equations.sealed_gas_blob_count, 1U);
  EXPECT_NEAR(scene->sealed_gas_blobs[0].gas_volume, 3.75e-4, 1e-18);
  ASSERT_TRUE(scene->sealed_gas_blob_of_cell.has_value());
  std::size_t gas_cell_count = 0;
  const std::uint32_t cell_places = ComputeCellPlaceCount(FindTables(*scene));
  for (std::uint32_t place = 0; place < cell_places; ++place) {
    if (scene->sealed_gas_blob_of_cell->values.data()[place] == 0) {
      ++gas_cell_count;
    }
  }
  EXPECT_EQ(gas_cell_count, 24U);
}

TEST(ViscousScenesFunctional, HeatedPocket_HasTheStatedGasAndHeat) {
  const std::unique_ptr<ViscousScene> scene = BuildOrFail(HeatedPocketSettings{});
  ASSERT_NE(scene, nullptr);
  ASSERT_EQ(scene->sealed_gas_blobs.size(), 1U);
  EXPECT_NEAR(scene->sealed_gas_blobs[0].gas_volume, 0.008, 1e-15);
  EXPECT_NEAR(scene->sealed_gas_blobs[0].heat_volume_rate, ((0.4 / 1.4) * 4.375) / 101325.0, 1e-18);
}

// The cells of `scene` whose content is `content`.
std::uint32_t FindCellCountOfContent(const ViscousScene& scene, pressure::CellContent content) {
  const grid::GridTables tables = FindTables(scene);
  std::uint32_t count = 0;
  for (std::uint32_t place = 0; place < ComputeCellPlaceCount(tables); ++place) {
    if (grid::ComputeIsActiveCellPlace(tables, grid::CellPlaceIndex{place})
        && scene.pressure_scene->geometry.cells->data()[place].content == content) {
      ++count;
    }
  }
  return count;
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ViscousScenesFunctional, FloatingCubeWithLiquidHeight_HasAnOpenTopAndTheLiquidToTheHeight) {
  FloatingCubeSettings settings = {
      .domain = {.x = 0.12, .y = 0.12, .z = 0.12},
      .w = 0.01,
      .cube = {.centre = {.x = 0.06, .y = 0.06, .z = 0.06}, .side = 0.04},
      .densities = {.liquid = 1000.0, .cube = 625.0},
      .viscosity = 10.0,
      .liquid_height = 0.06,
  };
  const std::unique_ptr<ViscousScene> scene = BuildOrFail(settings);
  ASSERT_NE(scene, nullptr);
  EXPECT_EQ(FindCellCountOfContent(*scene, pressure::CellContent::kSolid), 64U);  // The box: 4 x 4 x 4 cells.
  // Liquid below z 0.06 less the box's lower half: 12 x 12 x 6 cells less 4 x 4 x 2.
  EXPECT_EQ(FindCellCountOfContent(*scene, pressure::CellContent::kLiquid), (12U * 12U * 6U) - (4U * 4U * 2U));
  // Air above z 0.06 less the box's upper half: 12 x 12 x 6 cells less 4 x 4 x 2.
  EXPECT_EQ(FindCellCountOfContent(*scene, pressure::CellContent::kAir), (12U * 12U * 6U) - (4U * 4U * 2U));
  EXPECT_TRUE(CheckSolidFacesClosed(*scene, 2).has_value());
  // A liquid height off a cell plane is not a whole number of cells.
  settings.liquid_height = 0.065;
  const std::expected<std::unique_ptr<ViscousScene>, pressure::PressureFailure> bad = BuildViscousScene(settings);
  ASSERT_FALSE(bad.has_value());
  EXPECT_EQ(bad.error().error, pressure::PressureError::kBadInput);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ViscousScenesFunctional, BoxInLiquidBlock_FreeBoxClosesItsFacesAndMovesAtTheGivenMotion) {
  BoxInLiquidBlockSettings settings;
  settings.body_turn_rate = {.x = 0.0, .y = 0.0, .z = 0.5};
  const std::unique_ptr<ViscousScene> scene = BuildOrFail(settings);
  ASSERT_NE(scene, nullptr);
  ASSERT_EQ(scene->solids.size(), 2U);
  ASSERT_EQ(scene->free_solids.size(), 1U);
  EXPECT_TRUE(scene->material_faces.empty());
  EXPECT_TRUE(CheckSolidFacesClosed(*scene, 2).has_value());
  EXPECT_NEAR(scene->free_solids[0].mass, 1000.0 * 0.02 * 0.02 * 0.02, 1e-15);
  ASSERT_EQ(scene->free_solid_motion_before_pressure.size(), 6U);
  EXPECT_EQ(scene->free_solid_motion_before_pressure[0], 0.01);
  EXPECT_EQ(scene->free_solid_motion_before_pressure[5], 0.5);
  // 16^3 cells; the liquid is the 8^3 cells of 4 to 12 less the box's 2^3 cells.
  EXPECT_EQ(FindCellCountOfContent(*scene, pressure::CellContent::kLiquid), (8U * 8U * 8U) - 8U);
  EXPECT_EQ(FindCellCountOfContent(*scene, pressure::CellContent::kSolid), 8U);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ViscousScenesFunctional, BoxInLiquidBlock_SpringyCubeHasTwentyFourFacesAndNoSolid) {
  BoxInLiquidBlockSettings settings;
  settings.is_springy = true;
  const std::unique_ptr<ViscousScene> scene = BuildOrFail(settings);
  ASSERT_NE(scene, nullptr);
  EXPECT_EQ(scene->solids.size(), 1U);
  EXPECT_TRUE(scene->free_solids.empty());
  // A cube of 2 x 2 x 2 cells has 6 sides of 2 x 2 faces against the liquid.
  ASSERT_EQ(scene->material_faces.size(), 24U);
  ASSERT_EQ(scene->blocking_faces.size(), 24U);
  double total_mass = 0.0;
  for (const ViscousMaterialFace& face : scene->material_faces) {
    total_mass += face.face_mass;
    EXPECT_EQ(face.coverage_volume_rate, 0.0);
    EXPECT_GT(face.blocked_area, 0.0);
    EXPECT_NE(face.blocking_face_index, kNoBlockingFace);
  }
  EXPECT_NEAR(total_mass, 1000.0 * 0.02 * 0.02 * 0.02, 1e-15);
}

TEST(ViscousScenesFunctional, BoxInLiquidBlock_BodyOutsideTheLiquidIsBadInput) {
  BoxInLiquidBlockSettings settings;
  settings.body.centre = {.x = 0.08, .y = 0.08, .z = 0.045};  // A face on the liquid's own face plane.
  const std::expected<std::unique_ptr<ViscousScene>, pressure::PressureFailure> built = BuildViscousScene(settings);
  ASSERT_FALSE(built.has_value());
  EXPECT_EQ(built.error().error, pressure::PressureError::kBadInput);
}

// The stretched layer, 16 x 2 x 16 cells of 1/16 m with liquid up to z 0.53: 8 whole layers of liquid cells and a ninth
// layer filled to (0.53 - 0.5) / (1 / 16) = 0.48, whose cells are the surface. The X faces at x 0 and x 1 are given at
// u_x = 0.1 x, in both arrays, so the flow through a given piece is its area times 0 and times 0.1 m/s.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ViscousScenesFunctional, StretchedLayer_HasTheStatedCellsAndGivenEnds) {
  const std::unique_ptr<ViscousScene> scene = BuildOrFail(StretchedLayerSettings{});
  ASSERT_NE(scene, nullptr);
  ASSERT_EQ(scene->solids.size(), 1U);
  EXPECT_EQ(scene->solid_slip_length[0], std::numeric_limits<double>::infinity());
  const contact::ClosedSides closed = scene->solids[0].closed;
  EXPECT_TRUE(closed.left && closed.right && closed.front && closed.back && closed.bottom);
  EXPECT_FALSE(closed.top);
  EXPECT_EQ(scene->step_duration, pressure::kEquationStepDuration);
  EXPECT_EQ(scene->gravity, 0.0);
  EXPECT_EQ(FindCellCountOfContent(*scene, pressure::CellContent::kLiquid), 16U * 2U * 8U);
  const grid::GridTables tables = FindTables(*scene);
  const pressure::EquationScene& pressure_scene = *scene->pressure_scene;
  const pressure::CellGeometry* cells = pressure_scene.geometry.cells->data();
  const pressure::FacePieceGeometry* face_pieces = pressure_scene.geometry.face_pieces->data();
  double filled_total = 0.0;
  std::uint32_t surface_cell_count = 0;
  for (std::uint32_t place = 0; place < ComputeCellPlaceCount(tables); ++place) {
    if (!grid::ComputeIsActiveCellPlace(tables, grid::CellPlaceIndex{place})) {
      continue;
    }
    filled_total += cells[place].filled_volume;
    const double cell_volume = cells[place].open_volume;
    if (cells[place].filled_volume > 0.0 && cells[place].filled_volume < cell_volume) {
      ++surface_cell_count;
      EXPECT_NEAR(cells[place].filled_volume / cell_volume, 0.48, 1e-12) << "cell place " << place;
    }
    EXPECT_EQ(scene->cell_viscosity[place], cells[place].filled_volume > 0.0 ? 1.0 : 0.0);
  }
  EXPECT_EQ(surface_cell_count, 16U * 2U);
  EXPECT_NEAR(filled_total, 1.0 * (1.0 / 8.0) * 0.53, 1e-12);
  const double* velocity_before_pressure = pressure_scene.arrays.velocity_before_pressure.data();
  const double* solid_normal_velocity = pressure_scene.solid.stored->solid_normal_velocity.data();
  std::uint32_t given_count = 0;
  for (std::uint32_t place = 0; place < ComputeFacePlaceCount(tables); ++place) {
    const grid::FacePlaceIndex face{place};
    if (!IsPiece(tables, place)) {
      continue;
    }
    const Vec3 position = grid::ComputeFacePosition(tables, face);
    const bool is_given = grid::ToAxis(face) == Axis::kX && (position.x == 0.0 || position.x == 1.0);
    if (!is_given) {
      EXPECT_EQ(velocity_before_pressure[place], 0.0) << "face place " << place;
      continue;
    }
    ++given_count;
    const double given_velocity = 0.1 * position.x;
    EXPECT_EQ(velocity_before_pressure[place], given_velocity) << "face place " << place;
    EXPECT_EQ(solid_normal_velocity[place], given_velocity) << "face place " << place;
    EXPECT_NEAR(face_pieces[place].solid_volume_rate, grid::ComputeFaceArea(tables, face) * given_velocity, 1e-15)
        << "face place " << place;
  }
  EXPECT_EQ(given_count, 2U * 16U * 2U);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ViscousScenesFunctional, ShearedPlate_HasTheStatedCellsAndGivenEnds) {
  const std::unique_ptr<ViscousScene> scene = BuildOrFail(ShearedPlateSettings{});
  ASSERT_NE(scene, nullptr);
  ASSERT_EQ(scene->solids.size(), 2U);
  EXPECT_EQ(FindCellCountOfContent(*scene, pressure::CellContent::kLiquid), 16U * 16U * 8U);
  EXPECT_EQ(FindCellCountOfContent(*scene, pressure::CellContent::kAir), 16U * 2U * 8U);
  EXPECT_TRUE(CheckSolidFacesClosed(*scene, 1).has_value());
  EXPECT_TRUE(CheckSolidFacesClosed(*scene, 2).has_value());
  EXPECT_EQ(scene->solid_slip_length[0], 0.0);
  EXPECT_EQ(scene->solid_slip_length[1], 0.0);
  EXPECT_EQ(scene->step_duration, 0.01);
  EXPECT_EQ(scene->gravity, 0.0);
}

}  // namespace
}  // namespace fluidity::viscosity::testing
