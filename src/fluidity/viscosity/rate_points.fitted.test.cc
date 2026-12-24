// Units of the fitted shear points of BuildRatePoints, of the order of the rate points, of the list by face and of the
// scaled coefficients: the solid point of the fit on a sheared channel across a size change, the rate of rigid motion
// and of a linear shear at every point, the order of step 4, the buffers that are too small, the given faces of a
// stretch point, and the scaling of the stored coefficients.
//
// The scenes are small: the channel of 4 or 8 cells across the height with a size change at z 0.5, and a block of
// liquid in air of 8 x 8 x 8 cells. The units of the functional file (tests/viscosity/rate_points_fitted.test.cc) run
// the grids that are bigger.

#include "fluidity/viscosity/rate_points.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "fluidity/base/axis.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/nearby_face_weights.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/touching_cells.h"
#include "fluidity/pressure/geometry_snapshot.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/viscosity_geometry.h"
#include "fluidity/viscosity/deformation_rate.h"
#include "fluidity/viscosity/fitted_change.h"
#include "fluidity/viscosity/rate_point_steps.h"
#include "fluidity/viscosity/testing/edge_rules_reference.h"
#include "fluidity/viscosity/testing/rate_point_fixture.h"
#include "fluidity/viscosity/testing/viscosity_scenes.h"
#include "fluidity/viscosity/viscosity_buffers.h"
#include "fluidity/viscosity/viscosity_error.h"

namespace fluidity::viscosity {
namespace {

using testing::BuildRatePointFixture;
using testing::RatePointFixture;
using testing::SceneLayout;

// NOLINTBEGIN(readability-function-cognitive-complexity): a test expands one branch for each EXPECT_ macro.

// The value of a velocity function at the centre of every face piece place of the grid, along the face's own axis,
// written to the scene's velocity before pressure.
using VelocityFunction = Vec3 (*)(Vec3 position);

void ApplyVelocityOfFunction(const RatePointFixture& fixture, VelocityFunction velocity_function) {
  const grid::GridTables tables = fixture.staggered_grid().tables(RunOn::kCpu);
  const std::uint32_t face_places = tables.block_count * static_cast<std::uint32_t>(grid::kFacePlacesPerBlock);
  for (std::uint32_t place = 0; place < face_places; ++place) {
    if (tables.face_piece_kinds[place] == grid::FacePieceKind::kNotAPiece) {
      continue;
    }
    const grid::FacePlaceIndex face{.value = place};
    const Vec3 field = velocity_function(grid::ComputeFacePosition(tables, face));
    fixture.velocity_before_pressure().data()[place] = math::ComputeAlongAxis(field, grid::ToAxis(face));
  }
}

// Builds the rate points of `fixture` and gives their snapshot; fails the test when the build fails.
std::optional<RatePointsSnapshot> BuildSnapshot(const RatePointFixture& fixture) {
  const std::expected<void, ViscosityFailure> built = BuildRatePoints(fixture.inputs(), fixture.buffers());
  if (!built.has_value()) {
    ADD_FAILURE() << "BuildRatePoints failed, error " << static_cast<int>(built.error().error);
    return std::nullopt;
  }
  return ReadRatePoints(fixture.buffers());
}

// The rate of a point (1/s): the sum of coefficient x velocity over its face pieces, then rate_from_solids.
double ComputeRateOfPoint(
    const RatePointsSnapshot& snapshot,
    const DeformationRatePoint& point,
    const grid::FaceValues<double>& velocity
) {
  double rate = 0.0;
  for (std::int32_t entry = 0; entry < point.coefficient_count; ++entry) {
    const FaceCoefficient& coefficient =
        snapshot.coefficients[static_cast<std::size_t>(point.first_coefficient) + static_cast<std::size_t>(entry)];
    rate += coefficient.coefficient * velocity.data()[coefficient.face_piece_index.value];
  }
  return rate + point.rate_from_solids;
}

// The points of `snapshot` of `kind` between the axes `first_axis` and `second_axis`.
std::vector<DeformationRatePoint>
FindPoints(const RatePointsSnapshot& snapshot, RatePointKind kind, Axis first_axis, Axis second_axis) {
  std::vector<DeformationRatePoint> found;
  for (const DeformationRatePoint& point : snapshot.points) {
    if (point.kind == kind && point.first_axis == first_axis && point.second_axis == second_axis) {
      found.push_back(point);
    }
  }
  return found;
}

// The place of the active cell whose centre is within 1e-9 m of `centre`, or kNoIndex.
grid::CellPlaceIndex FindCellPlaceAt(const grid::GridTables& tables, Vec3 centre) {
  const std::uint32_t cell_places = tables.block_count * static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
  for (std::uint32_t place = 0; place < cell_places; ++place) {
    const grid::CellPlaceIndex cell{.value = place};
    if (!grid::ComputeIsActiveCellPlace(tables, cell)) {
      continue;
    }
    const Vec3 found = grid::ComputeCellCenter(tables, cell);
    if (std::abs(found.x - centre.x) < 1e-9 && std::abs(found.y - centre.y) < 1e-9
        && std::abs(found.z - centre.z) < 1e-9) {
      return cell;
    }
  }
  return {.value = grid::kNoIndex};
}

// The sheared channel of 4 cells across the height with a size change at z 0.5 (cells of 1/4 m below, 1/2 m above,
// in the domain [0, 1]^2 x [0, 1]): the plate moves at `top_speed` (m/s) along +x with slip length
// `plate_slip_length` (m), the ends are given at `profile` (empty: at rest), the base is fixed with slip length 0.
// NOLINTBEGIN(bugprone-easily-swappable-parameters): the speed and the slip length are named at every call.
std::unique_ptr<RatePointFixture>
BuildChannelFixture(double top_speed, double plate_slip_length, const std::function<double(double height)>& profile) {
  testing::ShearChannelSettings settings;
  settings.layout = SceneLayout::kSizeChange;
  settings.n = 4;
  settings.top_speed = top_speed;
  settings.profile = profile;
  settings.plate_slip_length = plate_slip_length;
  return BuildRatePointFixture(settings);
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// The velocity u_x = z of the channel, and its Navier form for a plate of slip length 1/2 m: the plate's speed 1 is
// reached at z = 1.5.
Vec3 ComputeShearOfOne(Vec3 position) {
  return {.x = position.z, .y = 0.0, .z = 0.0};
}

Vec3 ComputeNavierShear(Vec3 position) {
  return {.x = position.z / 1.5, .y = 0.0, .z = 0.0};
}

// The XZ fitted points of the big cells of the channel (the layer z in [1/2, 1], cells of 1/2 m), in the order of the
// snapshot.
std::vector<DeformationRatePoint>
FindBigCellFittedPoints(const RatePointFixture& fixture, const RatePointsSnapshot& snapshot) {
  const grid::GridTables tables = fixture.staggered_grid().tables(RunOn::kCpu);
  std::vector<DeformationRatePoint> found;
  for (const DeformationRatePoint& point : FindPoints(snapshot, RatePointKind::kFittedShear, Axis::kX, Axis::kZ)) {
    if (grid::ComputeCellWidth(tables.frame, grid::ToSizeLevel(point.cell)) > 0.4) {
      found.push_back(point);
    }
  }
  return found;
}

TEST(BuildRatePoints, FittedSolidPoint_OnNearestFiniteSlipSolid) {
  // The channel across a size change (n 4, base slip length 0, top speed 1): the four big cells, the layer z in
  // [1/2, 1] of cells 1/2 m wide, each touch the plate, an x side and a y side, so the covered centre of the cell
  // [0, 1/2]^2 x [1/2, 1] is (1/6, 1/6, 5/6), 1/6 m from all three. The domain box (slip length +infinity) gives no
  // solid point; the plate does, at the surface point of the plate (z 1) moved by its slip length into it.
  const std::unique_ptr<RatePointFixture> fixture = BuildChannelFixture(1.0, 0.0, [](double height) {
    return height;
  });
  ASSERT_NE(fixture, nullptr);
  std::vector<double> cell_viscosity;
  const EdgeShearInputs steps = fixture->ToStepInputs(cell_viscosity);
  const grid::CellPlaceIndex cell = FindCellPlaceAt(steps.tables, {.x = 0.25, .y = 0.25, .z = 0.75});
  ASSERT_NE(cell.value, grid::kNoIndex);
  const pressure::CellEighthGeometry& eighths = steps.geometry.cell_eighths[cell.value];
  EXPECT_NEAR(eighths.liquid_covered_solid_centre.x, 1.0 / 6.0, 1e-12);
  EXPECT_NEAR(eighths.liquid_covered_solid_centre.y, 1.0 / 6.0, 1e-12);
  EXPECT_NEAR(eighths.liquid_covered_solid_centre.z, 5.0 / 6.0, 1e-12);

  const FittedSolidPoint point = FindFittedSolidPoint(steps, cell);
  ASSERT_TRUE(point.is_found);
  // The solids are the domain box 0, the base 1 and the plate 2.
  EXPECT_EQ(point.solid_index, 2);
  EXPECT_NEAR(point.surface_point.x, 1.0 / 6.0, 1e-12);
  EXPECT_NEAR(point.surface_point.y, 1.0 / 6.0, 1e-12);
  EXPECT_NEAR(point.surface_point.z, 1.0, 1e-12);
  EXPECT_EQ(point.position.face_piece_index.value, grid::kNoIndex);
  // The fit reads the point where the plate's slip length (0) leaves it: the surface point itself, at z 1, which is
  // 0.25 m or 0.5 cell widths above the cell centre. The sort key is that of the surface point, here the same.
  EXPECT_NEAR(point.position.offset.z, 0.5, 1e-12);
  EXPECT_NEAR(
      point.position.sort_key,
      point.position.offset.x * point.position.offset.x + point.position.offset.y * point.position.offset.y
          + point.position.offset.z * point.position.offset.z,
      1e-12
  );
  EXPECT_NEAR(point.velocity.x, 1.0, 1e-12);
}

TEST(BuildRatePoints, FittedSolidPointWithSlipLength_IsMovedIntoTheSolidAndSortedBySurfacePoint) {
  // The plate with slip length 1/2 m: the point is the surface point (z 1) moved 1/2 m into the plate, z 1.5, which
  // is 1.5 cell widths above the cell centre (z 0.75 and h 1/2: offset (1.5 - 0.75) / 0.5). Its sort key is that of the
  // surface point, offset.z 0.5.
  const std::unique_ptr<RatePointFixture> fixture = BuildChannelFixture(1.0, 0.5, [](double height) {
    return height / 1.5;
  });
  ASSERT_NE(fixture, nullptr);
  std::vector<double> cell_viscosity;
  const EdgeShearInputs steps = fixture->ToStepInputs(cell_viscosity);
  const grid::CellPlaceIndex cell = FindCellPlaceAt(steps.tables, {.x = 0.25, .y = 0.25, .z = 0.75});
  ASSERT_NE(cell.value, grid::kNoIndex);
  const FittedSolidPoint point = FindFittedSolidPoint(steps, cell);
  ASSERT_TRUE(point.is_found);
  EXPECT_NEAR(point.surface_point.z, 1.0, 1e-12);
  EXPECT_NEAR(point.position.offset.z, 1.5, 1e-12);
  const double surface_offset_x = ((1.0 / 6.0) - 0.25) / 0.5;
  const double surface_offset_y = surface_offset_x;
  const double surface_offset_z = (1.0 - 0.75) / 0.5;
  EXPECT_NEAR(
      point.position.sort_key,
      (surface_offset_x * surface_offset_x) + (surface_offset_y * surface_offset_y)
          + (surface_offset_z * surface_offset_z),
      1e-12
  );
}

TEST(FindFittedSolidPoint, AtAPlaneTiltedBy30Degrees_LiesOnThePlaneAlongItsNormal) {
  // A closed grid of 4 x 2 x 4 cells of 1/8 m filled with liquid above a fixed plane tilted by 30 degrees about Y, as
  // the inclined shear's plates are: its liquid side is the plane through (1/4, 0, 1/8) with the normal out of the
  // solid n = (-sin 30, 0, cos 30). The domain box (slip length +infinity) gives no solid point. In each cell whose
  // liquid touches the plane, the surface point is the covered centre moved against n by its distance to the plane,
  // so it lies on the plane and the move is along n. The covered centre of a cell the plane crosses is off the plane,
  // so a normal taken from the nearest axis (+z) would leave the point off the plane by (1 - cos 30) times that
  // distance.
  const double cell_width = 0.125;
  const Vec3 normal = {.x = -testing::kInclinedTiltSine, .y = 0.0, .z = testing::kInclinedTiltCosine};
  const Vec3 point_on_plane = {.x = 2.0 * cell_width, .y = 0.0, .z = cell_width};
  const contact::FlatSolid plane = {.point_on_surface = point_on_plane, .normal_out_of_solid = normal};
  const contact::SolidMotion at_rest{};
  const EdgeRuleSolid fixed_plane = {
      .shape = contact::ToSolid(plane, at_rest, 1),
      .slip_length = 0.0,
      .is_free = false,
  };
  const HandSceneSettings settings = {
      .cell_counts = {4, 2, 4},
      .cell_width = cell_width,
      .closed_sides = {.left = true, .right = true, .front = true, .back = true, .bottom = true, .top = true},
      .domain_slip_length = std::numeric_limits<double>::infinity(),
      .solids = {fixed_plane},
  };
  std::expected<std::unique_ptr<EdgeRuleSceneData>, pressure::PressureFailure> built = BuildHandEdgeRuleScene(settings);
  ASSERT_TRUE(built.has_value());
  const EdgeRuleScene scene = (*built)->Scene();
  const grid::GridTables tables = scene.staggered_grid.tables(RunOn::kCpu);
  std::vector<contact::Solid> solids;
  std::vector<double> solid_slip_length;
  for (const EdgeRuleSolid& solid : scene.solids) {
    solids.push_back(solid.shape);
    solid_slip_length.push_back(solid.slip_length);
  }
  const std::size_t place_count = std::size_t{tables.block_count} * grid::kCellPlacesPerBlock;
  const std::vector<double> cell_viscosity(place_count, 1.0);
  const EdgeShearInputs inputs = {
      .tables = tables,
      .geometry = pressure::ToGeometrySnapshotOnProcessor(scene.geometry),
      .cell_viscosity = cell_viscosity.data(),
      .first_place = 0,
      .end_place = static_cast<std::uint32_t>(place_count),
      .face_inertia = nullptr,
      .solids = solids.data(),
      .solid_slip_length = solid_slip_length.data(),
      .solid_count = static_cast<int>(solids.size()),
  };
  int plane_point_count = 0;
  int off_plane_centre_count = 0;
  for (std::uint32_t place = 0; place < place_count; ++place) {
    const grid::CellPlaceIndex cell{.value = place};
    if (!grid::ComputeIsActiveCellPlace(tables, cell)) {
      continue;
    }
    const FittedSolidPoint point = FindFittedSolidPoint(inputs, cell);
    if (!point.is_found || point.solid_index != 1) {
      continue;
    }
    ++plane_point_count;
    const Vec3 covered_centre = inputs.geometry.cell_eighths[place].liquid_covered_solid_centre;
    const Vec3 move = covered_centre - point.surface_point;
    const double centre_height = math::Dot(covered_centre - point_on_plane, normal);
    off_plane_centre_count += std::abs(centre_height) > 1e-3 * cell_width ? 1 : 0;
    // On the plane, and moved from the covered centre along n only.
    EXPECT_NEAR(math::Dot(point.surface_point - point_on_plane, normal), 0.0, 1e-12) << "cell place " << place;
    const Vec3 move_across_normal = move - (math::Dot(move, normal) * normal);
    EXPECT_NEAR(math::Dot(move_across_normal, move_across_normal), 0.0, 1e-24) << "cell place " << place;
  }
  EXPECT_GT(plane_point_count, 0);
  // The test's precondition: some covered centres lie off the plane, where the normal matters.
  EXPECT_GT(off_plane_centre_count, 0);
}

TEST(FindFittedSolidPoint, AtAGivenFaceOnEachAxis_TakesTheGivenNormalVelocityAlongThatAxis) {
  // A closed box of 3 x 3 x 3 cells of 1/8 m full of liquid, the domain box (solid 0) of slip length 0. The cell in the
  // middle of the low side of each axis touches that side only, so its solid point is the centre of its own face piece
  // on the side, with the normal along the axis. Each of the three pieces is given a flow through it, as a face given
  // at a profile on a closed side is: its solid_volume_rate is the area times 0.3, 0.5 and 0.7 m/s along +x, +y and +z.
  // The solid point's velocity along the piece's axis is that flow; along the other two axes the box's, 0. A point off
  // the piece's plane, or a normal off its axis, finds no piece.
  const double cell_width = 0.125;
  const HandSceneSettings settings = {
      .cell_counts = {3, 3, 3},
      .cell_width = cell_width,
      .closed_sides = {.left = true, .right = true, .front = true, .back = true, .bottom = true, .top = true},
      .domain_slip_length = 0.0,
      .solids = {},
  };
  std::expected<std::unique_ptr<EdgeRuleSceneData>, pressure::PressureFailure> built = BuildHandEdgeRuleScene(settings);
  ASSERT_TRUE(built.has_value());
  const EdgeRuleScene scene = (*built)->Scene();
  const grid::GridTables tables = scene.staggered_grid.tables(RunOn::kCpu);
  std::vector<contact::Solid> solids;
  std::vector<double> solid_slip_length;
  for (const EdgeRuleSolid& solid : scene.solids) {
    solids.push_back(solid.shape);
    solid_slip_length.push_back(solid.slip_length);
  }
  const std::size_t cell_places = std::size_t{tables.block_count} * grid::kCellPlacesPerBlock;
  const std::size_t face_places = std::size_t{tables.block_count} * grid::kFacePlacesPerBlock;
  const std::vector<double> cell_viscosity(cell_places, 1.0);
  pressure::GeometrySnapshotOnProcessor geometry = pressure::ToGeometrySnapshotOnProcessor(scene.geometry);
  std::vector<pressure::FacePieceGeometry> face_pieces(geometry.face_pieces, geometry.face_pieces + face_places);
  constexpr std::array<double, 3> kGivenVelocity = {0.3, 0.5, 0.7};  // m/s along +axis, by axis.
  std::array<grid::CellPlaceIndex, 3> side_cells{};
  std::array<grid::FacePlaceIndex, 3> side_faces{};
  for (int axis_number = 0; axis_number < 3; ++axis_number) {
    const Axis axis = static_cast<Axis>(axis_number);
    Vec3 centre = {.x = 1.5 * cell_width, .y = 1.5 * cell_width, .z = 1.5 * cell_width};
    centre = centre - (math::ComputeAlongAxis(centre, axis) - (0.5 * cell_width)) * math::UnitVector(axis);
    side_cells[axis_number] = FindCellPlaceAt(tables, centre);
    ASSERT_NE(side_cells[axis_number].value, grid::kNoIndex);
    const grid::CellFacePieces pieces = grid::FindFacePieces(tables, side_cells[axis_number]);
    side_faces[axis_number] = grid::FacePlaceIndex{grid::kNoIndex};
    for (int piece_number = 0; piece_number < pieces.count; ++piece_number) {
      const grid::FacePlaceIndex face = pieces.faces[piece_number];
      const bool is_on_low_side = math::ComputeAlongAxis(grid::ComputeFacePosition(tables, face), axis) < 1e-12;
      if (grid::ToAxis(face) == axis && is_on_low_side) {
        side_faces[axis_number] = face;
      }
    }
    ASSERT_NE(side_faces[axis_number].value, grid::kNoIndex);
    pressure::FacePieceGeometry& piece = face_pieces[side_faces[axis_number].value];
    const double blocked_area = grid::ComputeFaceArea(tables, side_faces[axis_number]) - piece.open_area;
    ASSERT_GT(blocked_area, 0.0);
    piece.solid_volume_rate = blocked_area * kGivenVelocity[axis_number];
  }
  geometry.face_pieces = face_pieces.data();
  const EdgeShearInputs inputs = {
      .tables = tables,
      .geometry = geometry,
      .cell_viscosity = cell_viscosity.data(),
      .first_place = 0,
      .end_place = static_cast<std::uint32_t>(cell_places),
      .face_inertia = nullptr,
      .solids = solids.data(),
      .solid_slip_length = solid_slip_length.data(),
      .solid_count = static_cast<int>(solids.size()),
  };
  for (int axis_number = 0; axis_number < 3; ++axis_number) {
    SCOPED_TRACE("axis " + std::to_string(axis_number));
    const Axis axis = static_cast<Axis>(axis_number);
    const FittedSolidPoint point = FindFittedSolidPoint(inputs, side_cells[axis_number]);
    ASSERT_TRUE(point.is_found);
    EXPECT_EQ(point.solid_index, 0);
    EXPECT_NEAR(math::ComputeAlongAxis(point.surface_point, axis), 0.0, 1e-12);
    for (int other_number = 0; other_number < 3; ++other_number) {
      const double expected = other_number == axis_number ? kGivenVelocity[axis_number] : 0.0;
      EXPECT_NEAR(math::ComputeAlongAxis(point.velocity, static_cast<Axis>(other_number)), expected, 1e-15)
          << "component " << other_number;
    }
    const GivenNormalVelocity given = FindGivenNormalVelocity(
        inputs,
        side_cells[axis_number],
        point.surface_point,
        math::UnitVector(axis),
        cell_width
    );
    ASSERT_TRUE(given.is_found);
    EXPECT_EQ(given.axis, axis);
    EXPECT_NEAR(given.velocity, kGivenVelocity[axis_number], 1e-15);
    const Vec3 off_plane = point.surface_point + (1e-6 * cell_width * math::UnitVector(axis));
    EXPECT_FALSE(
        FindGivenNormalVelocity(inputs, side_cells[axis_number], off_plane, math::UnitVector(axis), cell_width).is_found
    );
    const Axis next_axis = static_cast<Axis>((axis_number + 1) % 3);
    const Vec3 tilted_normal =
        (std::sqrt(0.5) * math::UnitVector(axis)) + (std::sqrt(0.5) * math::UnitVector(next_axis));
    EXPECT_FALSE(
        FindGivenNormalVelocity(inputs, side_cells[axis_number], point.surface_point, tilted_normal, cell_width)
            .is_found
    );
  }
}

// Checks that the XZ fitted point of every big cell of the channel reads `expected_rate` for the velocity function.
void CheckBigCellRates(const RatePointFixture& fixture, VelocityFunction velocity_function, double expected_rate) {
  ApplyVelocityOfFunction(fixture, velocity_function);
  const std::optional<RatePointsSnapshot> snapshot = BuildSnapshot(fixture);
  ASSERT_TRUE(snapshot.has_value());
  const std::vector<DeformationRatePoint> fitted = FindBigCellFittedPoints(fixture, *snapshot);
  ASSERT_EQ(fitted.size(), 4U);
  for (const DeformationRatePoint& point : fitted) {
    for (std::int32_t entry = 0; entry < point.coefficient_count; ++entry) {
      const double coefficient = testing::FindCoefficientOfPoint(snapshot->coefficients, point, entry).coefficient;
      EXPECT_TRUE(std::isfinite(coefficient));
    }
    EXPECT_TRUE(std::isfinite(point.rate_from_solids));
    const double rate = ComputeRateOfPoint(*snapshot, point, fixture.velocity_before_pressure());
    EXPECT_NEAR(rate, expected_rate, 1e-12 * std::abs(expected_rate)) << "cell " << point.cell.value;
  }
}

TEST(BuildRatePoints, FittedPointsOfBigCellsWithAPlateOfSlipLength0_ReadTheRateOneHalf) {
  // u_x = z: the plate at z 1 moves at 1 m/s, so the profile through the solid point is exact and every big cell's XZ
  // fitted point reads half of du_x/dz, 1/2.
  const std::unique_ptr<RatePointFixture> fixture = BuildChannelFixture(1.0, 0.0, [](double height) {
    return height;
  });
  ASSERT_NE(fixture, nullptr);
  CheckBigCellRates(*fixture, ComputeShearOfOne, 0.5);
}

TEST(BuildRatePoints, FittedPointsOfBigCellsWithAPlateOfSlipLengthHalf_ReadTheNavierRateOneThird) {
  // Slip length 1/2 m: the Navier profile u_x = z / 1.5 reaches the plate's speed at z 1.5, where the solid point is
  // read, so every big cell's XZ fitted point reads 1/3. A point left at z 1 (the surface), or moved to z 0.5, would
  // give 1/2 or another value.
  const std::unique_ptr<RatePointFixture> fixture = BuildChannelFixture(1.0, 0.5, [](double height) {
    return height / 1.5;
  });
  ASSERT_NE(fixture, nullptr);
  CheckBigCellRates(*fixture, ComputeNavierShear, 1.0 / 3.0);
}

TEST(BuildRatePoints, FittedPointsOfBigCellsAtRestWithAMovingPlate_HoldTheSolidPointInRateFromSolids) {
  // Every face at rest and the plate at 1 m/s: each big cell's XZ fitted point has a nonzero rate_from_solids. The
  // solid point, sort key 0.31, is the third candidate after the cell's own two X faces (0.25 each) and so one of the
  // four picks; sorted by its moved point (key 2.31 at slip length 1/2) it would not be, and the value would be 0.
  for (const double plate_slip_length : {0.0, 0.5}) {
    const std::unique_ptr<RatePointFixture> fixture = BuildChannelFixture(1.0, plate_slip_length, nullptr);
    ASSERT_NE(fixture, nullptr);
    const std::optional<RatePointsSnapshot> snapshot = BuildSnapshot(*fixture);
    ASSERT_TRUE(snapshot.has_value());
    const std::vector<DeformationRatePoint> fitted = FindBigCellFittedPoints(*fixture, *snapshot);
    ASSERT_EQ(fitted.size(), 4U);
    for (const DeformationRatePoint& point : fitted) {
      EXPECT_NE(point.rate_from_solids, 0.0) << "slip length " << plate_slip_length << " cell " << point.cell.value;
    }
  }
}

TEST(BuildRatePoints, FittedPointsAtSolidFlowFaces_ReadTheSolidsFlowNotTheVelocityBeforePressure) {
  // The channel ends carry the profile u_x = z through the solid: those faces have a solid flow. Their velocity before
  // pressure is overwritten with 99 m/s, as a run does once transfer has written there. A fit that picks such a face
  // takes its velocity from the solid's flow (solid_volume_rate over the face area), stores coefficient 0 for the face
  // and reads the same rate 1/2 as before. A fit that read the velocity before pressure would read 99 m/s.
  const std::unique_ptr<RatePointFixture> fixture = BuildChannelFixture(1.0, 0.0, [](double height) {
    return height;
  });
  ASSERT_NE(fixture, nullptr);
  ApplyVelocityOfFunction(*fixture, ComputeShearOfOne);
  std::vector<double> cell_viscosity;
  const EdgeShearInputs steps = fixture->ToStepInputs(cell_viscosity);
  std::vector<std::uint32_t> solid_flow_places;
  const std::uint32_t face_places = steps.tables.block_count * static_cast<std::uint32_t>(grid::kFacePlacesPerBlock);
  for (std::uint32_t place = 0; place < face_places; ++place) {
    if (steps.tables.face_piece_kinds[place] != grid::FacePieceKind::kNotAPiece
        && steps.geometry.face_pieces[place].solid_volume_rate != 0.0) {
      solid_flow_places.push_back(place);
      fixture->velocity_before_pressure().data()[place] = 99.0;
    }
  }
  ASSERT_FALSE(solid_flow_places.empty());
  const std::optional<RatePointsSnapshot> snapshot = BuildSnapshot(*fixture);
  ASSERT_TRUE(snapshot.has_value());
  const std::vector<DeformationRatePoint> fitted = FindBigCellFittedPoints(*fixture, *snapshot);
  ASSERT_EQ(fitted.size(), 4U);
  int solid_flow_entry_count = 0;
  for (const DeformationRatePoint& point : fitted) {
    for (std::int32_t entry = 0; entry < point.coefficient_count; ++entry) {
      const FaceCoefficient& coefficient = testing::FindCoefficientOfPoint(snapshot->coefficients, point, entry);
      if (std::ranges::find(solid_flow_places, coefficient.face_piece_index.value) != solid_flow_places.end()) {
        EXPECT_EQ(coefficient.coefficient, 0.0) << "cell " << point.cell.value;
        ++solid_flow_entry_count;
      }
    }
    EXPECT_NEAR(ComputeRateOfPoint(*snapshot, point, fixture->velocity_before_pressure()), 0.5, 1e-12)
        << "cell " << point.cell.value;
  }
  EXPECT_GT(solid_flow_entry_count, 0);
}

TEST(BuildRatePoints, SmallCellBesideAYSideAndNoOtherSolid_HasNoSolidPoint) {
  // The small cell [0, 1/4]^2 x [1/4, 1/2] touches the x and y sides of the domain box (slip length +infinity) and no
  // other solid within a cell width: the base is 1/4 m below its bottom side and its covered centre is 3/8 m up. No
  // solid point, and no stick term.
  const std::unique_ptr<RatePointFixture> fixture = BuildChannelFixture(1.0, 0.0, nullptr);
  ASSERT_NE(fixture, nullptr);
  std::vector<double> cell_viscosity;
  const EdgeShearInputs steps = fixture->ToStepInputs(cell_viscosity);
  const grid::CellPlaceIndex cell = FindCellPlaceAt(steps.tables, {.x = 0.125, .y = 0.125, .z = 0.375});
  ASSERT_NE(cell.value, grid::kNoIndex);
  EXPECT_GT(steps.geometry.cell_eighths[cell.value].liquid_covered_area, 0.0);
  EXPECT_FALSE(FindFittedSolidPoint(steps, cell).is_found);
}

TEST(BuildRatePoints, CellWithNoLiquidCoveredSolidArea_HasNoSolidPoint) {
  // The big cell of the first test, whose liquid_covered_area is set to 0: it touches the plate within a cell width
  // but only a cell with liquid_covered_area above 0 looks for a solid (with none, the covered centre is the cell's own
  // centre, which says nothing).
  const std::unique_ptr<RatePointFixture> fixture = BuildChannelFixture(1.0, 0.0, nullptr);
  ASSERT_NE(fixture, nullptr);
  std::vector<double> cell_viscosity;
  EdgeShearInputs steps = fixture->ToStepInputs(cell_viscosity);
  const grid::CellPlaceIndex cell = FindCellPlaceAt(steps.tables, {.x = 0.25, .y = 0.25, .z = 0.75});
  ASSERT_NE(cell.value, grid::kNoIndex);
  ASSERT_TRUE(FindFittedSolidPoint(steps, cell).is_found);
  const std::size_t cell_places = std::size_t{steps.tables.block_count} * grid::kCellPlacesPerBlock;
  std::vector<pressure::CellEighthGeometry> eighths(cell_places);
  for (std::size_t place = 0; place < cell_places; ++place) {
    eighths[place] = steps.geometry.cell_eighths[place];
  }
  eighths[cell.value].liquid_covered_area = 0.0;
  steps.geometry.cell_eighths = eighths.data();
  EXPECT_FALSE(FindFittedSolidPoint(steps, cell).is_found);
}

Vec3 ComputeLinearShearOfTwo(Vec3 position) {
  return {.x = 2.0 * position.z, .y = 0.0, .z = 0.0};
}

TEST(BuildRatePoints, LinearShearAcrossASizeChange_GivesEveryXzPointTheRateOne) {
  // u_x = 2 z over the block across the size change: du_x/dz = 2, so every XZ shear point, edge or fitted, reads 1, and
  // every XY and YZ shear point, and every stretch point, 0.
  const std::unique_ptr<RatePointFixture> fixture = BuildRatePointFixture(
      testing::LiquidBlockInAirSettings{.layout = SceneLayout::kSizeChange, .n = 8, .solids = {}}
  );
  ASSERT_NE(fixture, nullptr);
  ApplyVelocityOfFunction(*fixture, ComputeLinearShearOfTwo);
  const std::optional<RatePointsSnapshot> snapshot = BuildSnapshot(*fixture);
  ASSERT_TRUE(snapshot.has_value());
  int fitted_xz_count = 0;
  for (const DeformationRatePoint& point : snapshot->points) {
    const double rate = ComputeRateOfPoint(*snapshot, point, fixture->velocity_before_pressure());
    const bool is_xz =
        point.kind != RatePointKind::kStretch && point.first_axis == Axis::kX && point.second_axis == Axis::kZ;
    EXPECT_NEAR(rate, is_xz ? 1.0 : 0.0, 1e-12) << "cell " << point.cell.value;
    fitted_xz_count += is_xz && point.kind == RatePointKind::kFittedShear ? 1 : 0;
  }
  EXPECT_GT(fitted_xz_count, 0);
}

// The block index of the cell of `point`.
std::uint32_t FindBlockOfPoint(const grid::GridTables& tables, const DeformationRatePoint& point) {
  return grid::FindCellPlace(tables, point.cell).value / static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
}

TEST(BuildRatePoints, RatePointsOrderedByBlockThenCellIdThenKindThenAxes) {
  // The channel across a size change with n 8 has stretch, edge and fitted points in every block of cells. The order of
  // step 4: block index, ascending CellId, kind (stretch, edge shear, fitted shear), axis pair (XY, XZ, YZ).
  testing::ShearChannelSettings settings;
  settings.layout = SceneLayout::kSizeChange;
  settings.n = 8;
  const std::unique_ptr<RatePointFixture> fixture = BuildRatePointFixture(settings);
  ASSERT_NE(fixture, nullptr);
  const std::optional<RatePointsSnapshot> snapshot = BuildSnapshot(*fixture);
  ASSERT_TRUE(snapshot.has_value());
  const grid::GridTables tables = fixture->staggered_grid().tables(RunOn::kCpu);
  std::array<int, 3> kind_counts = {0, 0, 0};
  ASSERT_GT(snapshot->points.size(), 1U);
  for (std::size_t index = 0; index < snapshot->points.size(); ++index) {
    const DeformationRatePoint& point = snapshot->points[index];
    kind_counts[static_cast<std::size_t>(point.kind)] += 1;
    if (index == 0) {
      continue;
    }
    const DeformationRatePoint& before = snapshot->points[index - 1];
    const auto key_of = [&](const DeformationRatePoint& entry) {
      return std::make_tuple(
          FindBlockOfPoint(tables, entry),
          entry.cell.value,
          static_cast<int>(entry.kind),
          static_cast<int>(entry.first_axis),
          static_cast<int>(entry.second_axis)
      );
    };
    EXPECT_LE(key_of(before), key_of(point)) << "point " << index;
  }
  EXPECT_GT(kind_counts[0], 0);
  EXPECT_GT(kind_counts[1], 0);
  EXPECT_GT(kind_counts[2], 0);
}

TEST(BuildRatePoints, ListByFace_HoldsTheUsesOfTheCoefficientsByRatePointIndex) {
  // The list by face lists each coefficient of each rate point once, under its face, with the rate point's index, and
  // in ascending rate point index inside a face: the same pairs as the points. The expected list is made here from the
  // points, scanning them in index order.
  testing::ShearChannelSettings settings;
  settings.layout = SceneLayout::kSizeChange;
  settings.n = 8;
  const std::unique_ptr<RatePointFixture> fixture = BuildRatePointFixture(settings);
  ASSERT_NE(fixture, nullptr);
  const std::optional<RatePointsSnapshot> snapshot = BuildSnapshot(*fixture);
  ASSERT_TRUE(snapshot.has_value());
  const std::size_t face_places =
      std::size_t{fixture->staggered_grid().counts().cell_blocks} * grid::kFacePlacesPerBlock;
  std::vector<std::vector<RatePointUse>> expected(face_places);
  for (std::size_t index = 0; index < snapshot->points.size(); ++index) {
    const DeformationRatePoint& point = snapshot->points[index];
    for (std::int32_t entry = 0; entry < point.coefficient_count; ++entry) {
      const FaceCoefficient& coefficient = testing::FindCoefficientOfPoint(snapshot->coefficients, point, entry);
      expected[coefficient.face_piece_index.value].push_back(
          {.point_index = static_cast<std::uint32_t>(index), .coefficient = coefficient.coefficient}
      );
    }
  }
  ASSERT_EQ(snapshot->first_use_of_face.size(), face_places + 1);
  EXPECT_EQ(snapshot->first_use_of_face[0], 0U);
  ASSERT_EQ(snapshot->first_use_of_face[face_places], snapshot->coefficients.size());
  ASSERT_EQ(snapshot->point_uses.size(), snapshot->coefficients.size());
  int face_with_two_points_count = 0;
  for (std::size_t face = 0; face < face_places; ++face) {
    const std::uint32_t first = snapshot->first_use_of_face[face];
    const std::uint32_t end = snapshot->first_use_of_face[face + 1];
    ASSERT_EQ(end - first, expected[face].size()) << "face place " << face;
    face_with_two_points_count += end - first >= 2 ? 1 : 0;
    for (std::uint32_t use = first; use < end; ++use) {
      EXPECT_EQ(snapshot->point_uses[use].point_index, expected[face][use - first].point_index) << "face " << face;
      EXPECT_EQ(snapshot->point_uses[use].coefficient, expected[face][use - first].coefficient) << "face " << face;
    }
  }
  EXPECT_GT(face_with_two_points_count, 0);
}

TEST(BuildRatePoints, TooManyRatePoints_IsBuffersTooSmall) {
  // Buffers with room for one rate point fewer than the channel needs: kBuffersTooSmall at the cell whose points do
  // not fit, magnitude the points needed up to and with that cell, limit the room.
  testing::ShearChannelSettings settings;
  settings.layout = SceneLayout::kSizeChange;
  settings.n = 4;
  const std::unique_ptr<RatePointFixture> whole = BuildRatePointFixture(settings);
  ASSERT_NE(whole, nullptr);
  const std::optional<RatePointsSnapshot> snapshot = BuildSnapshot(*whole);
  ASSERT_TRUE(snapshot.has_value());
  const auto point_count = static_cast<std::int64_t>(snapshot->points.size());
  const auto coefficient_count = static_cast<std::int64_t>(snapshot->coefficients.size());
  ASSERT_GT(point_count, 8);
  ASSERT_GT(coefficient_count, 8);

  const std::unique_ptr<RatePointFixture> fewer_points = BuildRatePointFixture(settings);
  ASSERT_NE(fewer_points, nullptr);
  fewer_points->held_buffers.buffers.reset();
  std::optional<testing::HeldBuffers> room_for_fewer_points = testing::BuildHeldBuffers(
      fewer_points->staggered_grid(),
      {.max_rate_point_count = point_count - 1, .max_coefficient_count = 0, .max_solids = 4, .max_ingredients = 1}
  );
  ASSERT_TRUE(room_for_fewer_points.has_value());
  fewer_points->held_buffers = std::move(*room_for_fewer_points);
  const std::expected<void, ViscosityFailure> too_few_points =
      BuildRatePoints(fewer_points->inputs(), fewer_points->buffers());
  ASSERT_FALSE(too_few_points.has_value());
  EXPECT_EQ(too_few_points.error().error, ViscosityError::kBuffersTooSmall);
  EXPECT_EQ(too_few_points.error().limit, static_cast<double>(point_count - 1));
  EXPECT_GE(too_few_points.error().magnitude, static_cast<double>(point_count));
  EXPECT_EQ(fewer_points->buffers().rate_point_step_try(), 0U);

  const std::unique_ptr<RatePointFixture> fewer_coefficients = BuildRatePointFixture(settings);
  ASSERT_NE(fewer_coefficients, nullptr);
  fewer_coefficients->held_buffers.buffers.reset();
  std::optional<testing::HeldBuffers> room_for_fewer_coefficients = testing::BuildHeldBuffers(
      fewer_coefficients->staggered_grid(),
      {.max_rate_point_count = 0, .max_coefficient_count = coefficient_count - 1, .max_solids = 4, .max_ingredients = 1}
  );
  ASSERT_TRUE(room_for_fewer_coefficients.has_value());
  fewer_coefficients->held_buffers = std::move(*room_for_fewer_coefficients);
  const std::expected<void, ViscosityFailure> too_few_coefficients =
      BuildRatePoints(fewer_coefficients->inputs(), fewer_coefficients->buffers());
  ASSERT_FALSE(too_few_coefficients.has_value());
  EXPECT_EQ(too_few_coefficients.error().error, ViscosityError::kBuffersTooSmall);
  EXPECT_EQ(too_few_coefficients.error().limit, static_cast<double>(coefficient_count - 1));
}

// The limits of the buffers' settings hold on the CPU as on the GPU: more solids or ingredient viscosities than
// max_solids or max_ingredients is kBuffersTooSmall (magnitude the number needed, limit the number held) before any
// array changes.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(BuildRatePoints, MoreSolidsOrIngredientsThanTheBuffersHold_IsBuffersTooSmall) {
  testing::LiquidBlockInAirSettings settings;
  settings.layout = SceneLayout::kSizeChange;
  settings.n = 8;
  const std::unique_ptr<RatePointFixture> few_solids = BuildRatePointFixture(settings);
  ASSERT_NE(few_solids, nullptr);
  const std::size_t solid_count = few_solids->scene->solids.size();
  ASSERT_EQ(solid_count, 1U);
  few_solids->held_buffers.buffers.reset();
  std::optional<testing::HeldBuffers> room_for_no_solid = testing::BuildHeldBuffers(
      few_solids->staggered_grid(),
      {.max_rate_point_count = 0, .max_coefficient_count = 0, .max_solids = 0, .max_ingredients = 1}
  );
  ASSERT_TRUE(room_for_no_solid.has_value());
  few_solids->held_buffers = std::move(*room_for_no_solid);
  const std::expected<void, ViscosityFailure> too_many_solids =
      BuildRatePoints(few_solids->inputs(), few_solids->buffers());
  ASSERT_FALSE(too_many_solids.has_value());
  EXPECT_EQ(too_many_solids.error().error, ViscosityError::kBuffersTooSmall);
  EXPECT_EQ(too_many_solids.error().magnitude, static_cast<double>(solid_count));
  EXPECT_EQ(too_many_solids.error().limit, 0.0);
  EXPECT_EQ(few_solids->buffers().rate_point_step_try(), 0U);

  const std::unique_ptr<RatePointFixture> no_ingredients = BuildRatePointFixture(settings);
  ASSERT_NE(no_ingredients, nullptr);
  no_ingredients->held_buffers.buffers.reset();
  std::optional<testing::HeldBuffers> room_for_no_ingredient = testing::BuildHeldBuffers(
      no_ingredients->staggered_grid(),
      {.max_rate_point_count = 0, .max_coefficient_count = 0, .max_solids = 4, .max_ingredients = 0}
  );
  ASSERT_TRUE(room_for_no_ingredient.has_value());
  no_ingredients->held_buffers = std::move(*room_for_no_ingredient);
  const std::expected<void, ViscosityFailure> too_many_ingredients =
      BuildRatePoints(no_ingredients->inputs(), no_ingredients->buffers());
  ASSERT_FALSE(too_many_ingredients.has_value());
  EXPECT_EQ(too_many_ingredients.error().error, ViscosityError::kBuffersTooSmall);
  EXPECT_EQ(too_many_ingredients.error().magnitude, 1.0);
  EXPECT_EQ(too_many_ingredients.error().limit, 0.0);
  EXPECT_EQ(no_ingredients->buffers().rate_point_step_try(), 0U);
}

TEST(BuildRatePoints, FittedCellWithNoReadFace_IsTooFewNearbyFaces) {
  // Face inertia 0 on every face: no face is solved, so no fit has a face to read. The first fitted point, of the cell
  // with the lowest place that has one, fails with kTooFewNearbyFaces; the mark stays 0.
  const std::unique_ptr<RatePointFixture> fixture = BuildChannelFixture(1.0, 0.0, nullptr);
  ASSERT_NE(fixture, nullptr);
  ASSERT_TRUE(fixture->face_inertia.has_value());
  const std::size_t face_places =
      std::size_t{fixture->staggered_grid().counts().cell_blocks} * grid::kFacePlacesPerBlock;
  for (std::size_t place = 0; place < face_places; ++place) {
    fixture->face_inertia->values.data()[place] = 0.0;
  }
  const std::expected<void, ViscosityFailure> built = BuildRatePoints(fixture->inputs(), fixture->buffers());
  ASSERT_FALSE(built.has_value());
  EXPECT_EQ(built.error().error, ViscosityError::kTooFewNearbyFaces);
  EXPECT_NE(built.error().cell_index.value, grid::kNoIndex);
  EXPECT_EQ(fixture->buffers().rate_point_step_try(), 0U);
}

TEST(BuildRatePoints, FitPositionOutsideTheGrid_IsInternalFault) {
  // FindNearbyFaces fails for a position outside the grid; the step reports that as kInternalFault and leaves the list
  // empty. The builder only asks about cell centres, so only a call of the step with another position reaches it.
  const std::unique_ptr<RatePointFixture> fixture = BuildChannelFixture(1.0, 0.0, nullptr);
  ASSERT_NE(fixture, nullptr);
  std::vector<double> cell_viscosity;
  const EdgeShearInputs steps = fixture->ToStepInputs(cell_viscosity);
  const grid::CellPlaceIndex cell = FindCellPlaceAt(steps.tables, {.x = 0.25, .y = 0.25, .z = 0.75});
  ASSERT_NE(cell.value, grid::kNoIndex);
  grid::NearbyFaceList faces{};
  const RatePointItemResult item = FindFittedFaces(steps, cell, {.x = -5.0, .y = 0.25, .z = 0.75}, Axis::kX, &faces);
  EXPECT_EQ(item.error, ViscosityError::kInternalFault);
  EXPECT_EQ(faces.count, 0);
  const RatePointItemResult inside = FindFittedFaces(steps, cell, {.x = 0.25, .y = 0.25, .z = 0.75}, Axis::kX, &faces);
  EXPECT_EQ(inside.error, ViscosityError::kNone);
  EXPECT_GE(faces.count, 4);
}

// A rate point with its coefficients.
struct PointWithCoefficients {
  DeformationRatePoint point;
  std::vector<FaceCoefficient> coefficients;
};

std::vector<PointWithCoefficients> BuildPointsWithCoefficients(const RatePointsSnapshot& snapshot) {
  std::vector<PointWithCoefficients> listed;
  for (const DeformationRatePoint& point : snapshot.points) {
    PointWithCoefficients entry{.point = point, .coefficients = {}};
    entry.coefficients.reserve(static_cast<std::size_t>(point.coefficient_count));
    for (std::int32_t index = 0; index < point.coefficient_count; ++index) {
      entry.coefficients.push_back(testing::FindCoefficientOfPoint(snapshot.coefficients, point, index));
    }
    listed.push_back(entry);
  }
  return listed;
}

TEST(BuildRatePoints, FittedPointsOfOneBlockRanges_ArePointsOfTheWholeBuild) {
  // The channel across a size change builds fitted points; a build over one block of cells, for each block, gives the
  // points of the cells of that block exactly as the build over every block does, edge points and fitted points
  // included (a border cell's viscosity is computed from the amounts, so the range's edge changes no weight).
  testing::ShearChannelSettings settings;
  settings.layout = SceneLayout::kSizeChange;
  settings.n = 4;
  settings.top_speed = 1.0;
  settings.profile = [](double height) {
    return height;
  };
  const std::unique_ptr<RatePointFixture> fixture = BuildRatePointFixture(settings);
  ASSERT_NE(fixture, nullptr);
  const std::optional<RatePointsSnapshot> whole = BuildSnapshot(*fixture);
  ASSERT_TRUE(whole.has_value());
  const std::vector<PointWithCoefficients> expected = BuildPointsWithCoefficients(*whole);
  const std::uint32_t block_count = fixture->staggered_grid().counts().cell_blocks;
  ASSERT_GT(block_count, 1U);
  std::vector<PointWithCoefficients> joined;
  for (std::uint32_t block = 0; block < block_count; ++block) {
    std::optional<testing::HeldBuffers> buffers = testing::BuildHeldBuffers(fixture->staggered_grid());
    ASSERT_TRUE(buffers.has_value());
    const std::expected<void, ViscosityFailure> built =
        BuildRatePoints(fixture->inputs({.first_block = block, .block_count = 1}), *buffers->buffers);
    ASSERT_TRUE(built.has_value()) << "block " << block;
    for (const PointWithCoefficients& entry : BuildPointsWithCoefficients(ReadRatePoints(*buffers->buffers))) {
      joined.push_back(entry);
    }
  }
  ASSERT_EQ(joined.size(), expected.size());
  int fitted_point_count = 0;
  for (std::size_t index = 0; index < expected.size(); ++index) {
    const DeformationRatePoint& left = joined[index].point;
    const DeformationRatePoint& right = expected[index].point;
    fitted_point_count += right.kind == RatePointKind::kFittedShear ? 1 : 0;
    EXPECT_EQ(left.kind, right.kind) << "point " << index;
    EXPECT_EQ(left.cell.value, right.cell.value) << "point " << index;
    EXPECT_EQ(left.first_axis, right.first_axis) << "point " << index;
    EXPECT_EQ(left.second_axis, right.second_axis) << "point " << index;
    EXPECT_EQ(left.point_weight, right.point_weight) << "point " << index;
    EXPECT_EQ(left.rate_from_solids, right.rate_from_solids) << "point " << index;
    ASSERT_EQ(joined[index].coefficients.size(), expected[index].coefficients.size()) << "point " << index;
    for (std::size_t entry = 0; entry < expected[index].coefficients.size(); ++entry) {
      const FaceCoefficient& left_entry = joined[index].coefficients[entry];
      const FaceCoefficient& right_entry = expected[index].coefficients[entry];
      EXPECT_EQ(left_entry.face_piece_index.value, right_entry.face_piece_index.value) << "point " << index;
      EXPECT_EQ(left_entry.coefficient, right_entry.coefficient) << "point " << index;
    }
  }
  EXPECT_GT(fitted_point_count, 0);
}

TEST(BuildRatePoints, StretchPointOfAnAirFace_IsGivenAtTheVelocityBeforePressure) {
  // A syrup column whose top layer of cells holds liquid with its centre in air: no equation, so its faces with the
  // layer above have face inertia 0. Every piece of a stretch point with face inertia 0 is given: its stored
  // coefficient is 0 and coefficient x velocity (0.3 m/s) is in rate_from_solids.
  const std::unique_ptr<RatePointFixture> fixture =
      BuildRatePointFixture(testing::SyrupColumnSettings{.cell_width = 0.025, .surface_height = 0.13});
  ASSERT_NE(fixture, nullptr);
  ASSERT_TRUE(fixture->face_inertia.has_value());
  const std::size_t face_places =
      std::size_t{fixture->staggered_grid().counts().cell_blocks} * grid::kFacePlacesPerBlock;
  for (std::size_t place = 0; place < face_places; ++place) {
    fixture->velocity_before_pressure().data()[place] = 0.3;
  }
  const std::optional<RatePointsSnapshot> snapshot = BuildSnapshot(*fixture);
  ASSERT_TRUE(snapshot.has_value());
  const grid::GridTables tables = fixture->staggered_grid().tables(RunOn::kCpu);
  int given_entry_count = 0;
  for (const DeformationRatePoint& point : snapshot->points) {
    if (point.kind != RatePointKind::kStretch) {
      continue;
    }
    const grid::CellPlaceIndex cell = grid::FindCellPlace(tables, point.cell);
    const pressure::CellGeometry& cell_geometry = fixture->geometry.cells->data()[cell.value];
    double expected_rate_from_solids = 0.0;
    for (std::int32_t entry = 0; entry < point.coefficient_count; ++entry) {
      const FaceCoefficient& coefficient = testing::FindCoefficientOfPoint(snapshot->coefficients, point, entry);
      const grid::FacePlaceIndex face = coefficient.face_piece_index;
      if (fixture->face_inertia->values.data()[face.value] > 0.0) {
        EXPECT_NE(coefficient.coefficient, 0.0);
        continue;
      }
      ++given_entry_count;
      EXPECT_EQ(coefficient.coefficient, 0.0);
      const double side_sign = grid::FindCellLow(tables, face).value == cell.value ? 1.0 : -1.0;
      expected_rate_from_solids +=
          side_sign * fixture->geometry.face_pieces->data()[face.value].open_area / cell_geometry.open_volume * 0.3;
    }
    EXPECT_NEAR(point.rate_from_solids, expected_rate_from_solids, 1e-12 * std::abs(expected_rate_from_solids));
  }
  EXPECT_GT(given_entry_count, 0);
}

TEST(BuildRatePoints, StoredCoefficients_AreScaledBySqrtOfStepDurationTimesWeight) {
  // A closed box of 2 x 2 x 2 cells of 0.1 m, full of liquid at 1 Pa s: the stretch points of a cell have the plain
  // coefficients +/- 1/w = 10 1/m, and the stored coefficient is sqrt(dt x weight) times it; ReadRatePoints divides
  // the scale out again.
  const std::unique_ptr<RatePointFixture> fixture = BuildRatePointFixture(testing::ClosedBoxSettings{.n = 2, .w = 0.1});
  ASSERT_NE(fixture, nullptr);
  const std::optional<RatePointsSnapshot> snapshot = BuildSnapshot(*fixture);
  ASSERT_TRUE(snapshot.has_value());
  const double step_duration = fixture->scene->step_duration;
  const ViscosityArrays& arrays = fixture->buffers().arrays();
  int checked_coefficient_count = 0;
  for (const DeformationRatePoint& point : snapshot->points) {
    const double scale = std::sqrt(step_duration * point.point_weight);
    for (std::int32_t entry = 0; entry < point.coefficient_count; ++entry) {
      const auto index = static_cast<std::size_t>(point.first_coefficient) + static_cast<std::size_t>(entry);
      const double stored = arrays.coefficients.data()[index].coefficient;
      const double plain = snapshot->coefficients[index].coefficient;
      EXPECT_NEAR(stored, scale * plain, 4e-16 * std::abs(stored)) << "coefficient " << index;
      if (point.kind == RatePointKind::kStretch) {
        EXPECT_NEAR(std::abs(plain), 10.0, 1e-9);
      }
      ++checked_coefficient_count;
    }
  }
  EXPECT_GT(checked_coefficient_count, 0);
}

TEST(ReadRatePoints, PointOfWeightZero_ReadsCoefficientsZeroNotNotANumber) {
  // A point of weight 0 holds stored coefficients that are scaled by sqrt(0) = 0; the plain value is read back as 0,
  // not 0 / 0.
  const std::unique_ptr<RatePointFixture> fixture = BuildRatePointFixture(testing::ClosedBoxSettings{.n = 2, .w = 0.1});
  ASSERT_NE(fixture, nullptr);
  ViscosityArrays& arrays = fixture->buffers().arrays();
  arrays.points.data()[0] = {
      .kind = RatePointKind::kStretch,
      .first_axis = Axis::kX,
      .second_axis = Axis::kX,
      .cell = grid::ToCellId(grid::SizeLevel{0}, {.x = 0, .y = 0, .z = 0}),
      .first_coefficient = 0,
      .coefficient_count = 1,
      .point_weight = 0.0,
      .rate_from_solids = 0.0,
  };
  arrays.coefficients.data()[0] = {.face_piece_index = {.value = 0}, .coefficient = 0.0};
  fixture->buffers().set_rate_point_counts(1, 1);
  fixture->buffers().set_rate_point_step_duration(0.01);
  fixture->buffers().set_rate_point_step_try(fixture->geometry.step_try);
  const RatePointsSnapshot snapshot = ReadRatePoints(fixture->buffers());
  ASSERT_EQ(snapshot.coefficients.size(), 1U);
  EXPECT_EQ(snapshot.coefficients[0].coefficient, 0.0);
}

// The block of the cell of every point of `snapshot`, in the order of the points.
std::vector<std::uint32_t> FindBlockOfEachPoint(const RatePointFixture& fixture, const RatePointsSnapshot& snapshot) {
  const grid::GridTables tables = fixture.staggered_grid().tables(RunOn::kCpu);
  std::vector<std::uint32_t> blocks;
  blocks.reserve(snapshot.points.size());
  for (const DeformationRatePoint& point : snapshot.points) {
    blocks.push_back(grid::ToCellBlockIndex(grid::FindCellPlace(tables, point.cell)).value);
  }
  return blocks;
}

TEST(BuildRatePoints, FirstPointOfBlock_BoundsTheRunOfEachBlock) {
  // A channel of 2 x 2 x 8 cells is 2 blocks, one of the lower and one of the upper four layers. The points come by
  // block, so the run of block b is [first[b], first[b + 1]) and the blocks of the points never go down.
  const std::unique_ptr<RatePointFixture> fixture =
      BuildRatePointFixture(testing::ShearChannelSettings{.n = 8, .profile = nullptr});
  ASSERT_NE(fixture, nullptr);
  const std::optional<RatePointsSnapshot> snapshot = BuildSnapshot(*fixture);
  ASSERT_TRUE(snapshot.has_value());
  ASSERT_EQ(snapshot->first_point_of_block.size(), 3U);
  EXPECT_EQ(snapshot->first_point_of_block[0], 0U);
  ASSERT_EQ(snapshot->first_point_of_block[2], snapshot->points.size());
  const std::vector<std::uint32_t> blocks = FindBlockOfEachPoint(*fixture, *snapshot);
  ASSERT_EQ(blocks.size(), snapshot->points.size());
  for (std::uint32_t block = 0; block < 2; ++block) {
    EXPECT_LT(snapshot->first_point_of_block[block], snapshot->first_point_of_block[block + 1]) << "block " << block;
    for (std::uint32_t point = snapshot->first_point_of_block[block]; point < snapshot->first_point_of_block[block + 1];
         ++point) {
      EXPECT_EQ(blocks[point], block) << "point " << point;
    }
  }
}

TEST(BuildRatePoints, FirstPointOfBlockOfARange_IsZeroBeforeAndTheTotalAfter) {
  // Block 1 alone: no point before it, its run, then the total. Block 0 alone: its run, then the total from block 1.
  const std::unique_ptr<RatePointFixture> fixture =
      BuildRatePointFixture(testing::ShearChannelSettings{.n = 8, .profile = nullptr});
  ASSERT_NE(fixture, nullptr);
  ASSERT_TRUE(BuildRatePoints(fixture->inputs({.first_block = 1, .block_count = 1}), fixture->buffers()).has_value());
  const RatePointsSnapshot upper = ReadRatePoints(fixture->buffers());
  ASSERT_EQ(upper.first_point_of_block.size(), 3U);
  EXPECT_EQ(upper.first_point_of_block[0], 0U);
  EXPECT_EQ(upper.first_point_of_block[1], 0U);
  EXPECT_EQ(upper.first_point_of_block[2], upper.points.size());
  EXPECT_GT(upper.points.size(), 0U);
  for (const std::uint32_t block : FindBlockOfEachPoint(*fixture, upper)) {
    EXPECT_EQ(block, 1U);
  }

  ASSERT_TRUE(BuildRatePoints(fixture->inputs({.first_block = 0, .block_count = 1}), fixture->buffers()).has_value());
  const RatePointsSnapshot lower = ReadRatePoints(fixture->buffers());
  ASSERT_EQ(lower.first_point_of_block.size(), 3U);
  EXPECT_EQ(lower.first_point_of_block[0], 0U);
  EXPECT_EQ(lower.first_point_of_block[1], lower.points.size());
  EXPECT_EQ(lower.first_point_of_block[2], lower.points.size());
  EXPECT_GT(lower.points.size(), 0U);
  for (const std::uint32_t block : FindBlockOfEachPoint(*fixture, lower)) {
    EXPECT_EQ(block, 0U);
  }
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::viscosity
