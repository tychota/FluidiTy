// Functional test of the fitted shear points of BuildRatePoints: the faces a fit may take are the faces rule M reads,
// the set of fitted points is the reference's, and a build over one block of cells gives the fitted points of the whole
// build.
//
// The fits are the shared steps of viscosity/rate_point_steps.h, called for one cell at a time on the sheared channels
// across a size change, on the hand scenes and on the 100 random grids of the edge rules (viscosity/testing/
// edge_rules_reference.h). The scenes with a free solid or a near material face are left out: the builder has no inputs
// that name those faces yet.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <iostream>
#include <map>
#include <memory>
#include <numbers>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#include "fluidity/base/axis.h"
#include "fluidity/base/mat3.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/nearby_face_weights.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/pressure/geometry_snapshot.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/viscosity/deformation_rate.h"
#include "fluidity/viscosity/fitted_change.h"
#include "fluidity/viscosity/rate_point_steps.h"
#include "fluidity/viscosity/rate_points.h"
#include "fluidity/viscosity/testing/edge_rules_reference.h"
#include "fluidity/viscosity/testing/rate_point_fixture.h"
#include "fluidity/viscosity/testing/rate_point_sets_reference.h"
#include "fluidity/viscosity/testing/viscosity_scenes.h"
#include "fluidity/viscosity/viscosity_error.h"

namespace fluidity::viscosity {
namespace {

constexpr std::size_t kCheckedGridCount = 100;

// NOLINTBEGIN(readability-function-cognitive-complexity): a test expands one branch for each EXPECT_ macro.

using testing::BuildRatePointFixture;
using testing::RatePointFixture;
using testing::SceneLayout;

using VelocityFunction = Vec3 (*)(Vec3 position);

// Writes the velocity function at the centre of every face piece, along the face's axis, as the velocity before
// pressure.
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

// Builds the rate points of `fixture`; fails the calling test when the build fails.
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

// A turn of 1 rad/s about the Z axis through the origin, and about the axis (1, 1, 1) / sqrt(3).
Vec3 ComputeTranslation(Vec3 /*position*/) {
  return {.x = 0.3, .y = -0.2, .z = 0.1};
}

Vec3 ComputeRotationAboutZ(Vec3 position) {
  return {.x = -position.y, .y = position.x, .z = 0.0};
}

Vec3 ComputeRotationAboutDiagonal(Vec3 position) {
  const double component = std::numbers::inv_sqrt3;
  return {
      .x = (component * position.z) - (component * position.y),
      .y = (component * position.x) - (component * position.z),
      .z = (component * position.y) - (component * position.x),
  };
}

// Builds the rate points of a block of liquid in air (8 x 8 x 8 cells) in a rigid motion and checks that every rate
// point, edge and fitted, reads rate 0. Counts the fitted points, which a size change must have.
void CheckRigidMotion(SceneLayout layout, VelocityFunction velocity_function) {
  const std::unique_ptr<RatePointFixture> fixture =
      BuildRatePointFixture(testing::LiquidBlockInAirSettings{.layout = layout, .n = 8, .solids = {}});
  ASSERT_NE(fixture, nullptr);
  ApplyVelocityOfFunction(*fixture, velocity_function);
  const std::optional<RatePointsSnapshot> snapshot = BuildSnapshot(*fixture);
  ASSERT_TRUE(snapshot.has_value());
  int fitted_point_count = 0;
  int shear_point_count = 0;
  double largest_rate = 0.0;
  for (const DeformationRatePoint& point : snapshot->points) {
    fitted_point_count += point.kind == RatePointKind::kFittedShear ? 1 : 0;
    shear_point_count += point.kind != RatePointKind::kStretch ? 1 : 0;
    largest_rate =
        std::max(largest_rate, std::abs(ComputeRateOfPoint(*snapshot, point, fixture->velocity_before_pressure())));
  }
  // The speed is at most about 1 m/s and the cells are at least 0.125 m across: a wrong coefficient gives 1 1/s or
  // more; round-off gives about 1e-15.
  EXPECT_LT(largest_rate, 1e-12);
  EXPECT_GT(shear_point_count, 0);
  EXPECT_EQ(fitted_point_count > 0, layout == SceneLayout::kSizeChange);
}

TEST(BuildRatePoints, RigidTranslation_EveryRatePointReadsRate0) {
  CheckRigidMotion(SceneLayout::kSameSize, ComputeTranslation);
  CheckRigidMotion(SceneLayout::kSizeChange, ComputeTranslation);
}

TEST(BuildRatePoints, RigidRotationAboutZ_EveryRatePointReadsRate0) {
  CheckRigidMotion(SceneLayout::kSameSize, ComputeRotationAboutZ);
  CheckRigidMotion(SceneLayout::kSizeChange, ComputeRotationAboutZ);
}

TEST(BuildRatePoints, RigidRotationAboutTheDiagonal_EveryRatePointReadsRate0) {
  CheckRigidMotion(SceneLayout::kSameSize, ComputeRotationAboutDiagonal);
  CheckRigidMotion(SceneLayout::kSizeChange, ComputeRotationAboutDiagonal);
}

// What the steps read of a scene, kept alive while they run.
struct StepsOfScene {
  std::vector<contact::Solid> solids;
  std::vector<double> solid_slip_length;
  std::vector<double> cell_viscosity;
  EdgeShearInputs inputs{};

  // Reads `scene`; every cell place has 1 Pa s.
  explicit StepsOfScene(const EdgeRuleScene& scene) {
    const grid::GridTables tables = scene.staggered_grid.tables(RunOn::kCpu);
    for (const EdgeRuleSolid& solid : scene.solids) {
      solids.push_back(solid.shape);
      solid_slip_length.push_back(solid.slip_length);
    }
    const std::size_t place_count = std::size_t{tables.block_count} * grid::kCellPlacesPerBlock;
    cell_viscosity.assign(place_count, 1.0);
    inputs = {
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
  }
};

// What a check of one scene counted.
struct FittedCount {
  int fitted_cell_count = 0;
  int fitted_point_count = 0;
  int fitted_face_count = 0;
  int failing_cell_count = 0;  // Cells whose fit has too few independent positions.
};

// Whether the fit of the velocity of `axis` over the faces `faces` (the read faces of the reference) and the solid
// point of the cell has no four independent positions: the same fit as the build's, over the reference's faces.
bool ComputeIsReferenceFitFailing(
    const EdgeShearInputs& inputs,
    grid::CellPlaceIndex cell,
    const std::vector<grid::FacePlaceIndex>& faces
) {
  const double cell_width =
      grid::ComputeCellWidth(inputs.tables.frame, grid::ToSizeLevel(inputs.tables, grid::ToCellBlockIndex(cell)));
  const Vec3 cell_centre = grid::ComputeCellCenter(inputs.tables, cell);
  std::vector<NearbyFacePosition> positions;
  for (const grid::FacePlaceIndex face : faces) {
    const Vec3 open_centre = inputs.geometry.face_piece_centres[face.value].liquid_covered_open_centre;
    const Vec3 offset = ComputeOffsetInWidths(open_centre, cell_centre, cell_width);
    positions.push_back({.face_piece_index = face, .offset = offset, .sort_key = math::Dot(offset, offset)});
  }
  const FittedSolidPoint solid_point = FindFittedSolidPoint(inputs, cell);
  if (solid_point.is_found) {
    positions.push_back(solid_point.position);
  }
  FittedChange change{};
  return ComputeFittedChange(positions.data(), static_cast<int>(positions.size()), cell_width, &change)
      != ViscosityError::kNone;
}

bool ComputeIsAnyReferenceFitFailing(
    const EdgeShearInputs& inputs,
    grid::CellPlaceIndex cell,
    const std::array<std::vector<grid::FacePlaceIndex>, 3>& read_faces
) {
  return std::ranges::any_of(read_faces, [&](const std::vector<grid::FacePlaceIndex>& faces) {
    return ComputeIsReferenceFitFailing(inputs, cell, faces);
  });
}

// Whether the fit of an axis that a built point of the cell uses fails over the reference faces.
bool ComputeIsAnyNeededReferenceFitFailing(
    const EdgeShearInputs& inputs,
    grid::CellPlaceIndex cell,
    const std::array<std::vector<grid::FacePlaceIndex>, 3>& read_faces,
    const CellFittedPoints& built
) {
  for (int point_number = 0; point_number < built.point_count; ++point_number) {
    const DeformationRatePoint& point = built.points[point_number].point;
    for (const Axis axis : {point.first_axis, point.second_axis}) {
      if (ComputeIsReferenceFitFailing(inputs, cell, read_faces[static_cast<std::size_t>(axis)])) {
        return true;
      }
    }
  }
  return false;
}

// The weight of a fitted point of the reference in a cell of 1 Pa s: 4 x the volumes of the quarters it joined, added
// in quarter order (Pa s m^3).
double ComputeReferenceFittedWeight(
    const EdgeShearInputs& inputs,
    grid::CellPlaceIndex cell,
    const RatePointReference& point
) {
  double joined_volume = 0.0;
  for (unsigned quarter = 0; quarter < 4U; ++quarter) {
    if (((static_cast<unsigned>(point.quarters) >> quarter) & 1U) != 0U) {
      joined_volume += ComputeQuarterVolume(
          inputs.geometry.cell_eighths[cell.value],
          point.first_axis,
          point.second_axis,
          quarter % 2U,
          quarter / 2U
      );
    }
  }
  return 4.0 * joined_volume;
}

// Checks that the fitted points built for a cell are those of the reference for the cell: the same axis pairs, each
// with the weight of the quarters the reference joined. A quarter beside a crossed cell joins the point, so a build
// that leaves it out has a smaller weight, or no point.
void CheckBuiltPointsAgainstReference(
    const EdgeShearInputs& inputs,
    grid::CellPlaceIndex cell,
    const std::vector<RatePointReference>& reference_points,
    const CellFittedPoints& built,
    const std::string& label
) {
  EXPECT_EQ(built.point_count, static_cast<int>(reference_points.size())) << label;
  for (const RatePointReference& reference : reference_points) {
    const double expected_weight = ComputeReferenceFittedWeight(inputs, cell, reference);
    bool is_found = false;
    for (int point_number = 0; point_number < built.point_count; ++point_number) {
      const DeformationRatePoint& point = built.points[point_number].point;
      if (point.first_axis == reference.first_axis && point.second_axis == reference.second_axis) {
        is_found = true;
        const int first_axis_number = static_cast<int>(point.first_axis);
        const int second_axis_number = static_cast<int>(point.second_axis);
        EXPECT_EQ(point.point_weight, expected_weight) << label << " axes " << first_axis_number << second_axis_number;
      }
    }
    EXPECT_TRUE(is_found) << label << ": no fitted point for axes " << static_cast<int>(reference.first_axis)
                          << static_cast<int>(reference.second_axis);
  }
}

// Checks the fits of `scene`. For every cell with a fitted point in the reference set, for each axis: the faces the
// fit may take, FindFittedFaces, are exactly the faces of ComputeReadFaces (every read face of the window is taken and
// no other face is), and every face a fitted point of the cell holds is one of them. Where the build succeeds, its
// points are the reference's fitted points of the cell, with their weights.
FittedCount CheckFittedFaces(const EdgeRuleScene& scene, const std::string& label) {
  FittedCount count;
  const StepsOfScene steps(scene);
  const grid::GridTables& tables = steps.inputs.tables;
  std::map<std::uint64_t, std::vector<RatePointReference>> reference_points_of_cell;
  for (const RatePointReference& point : BuildRatePointSetsReferenceOfScene(scene)) {
    if (point.kind == RatePointKind::kFittedShear) {
      reference_points_of_cell[point.cell.value].push_back(point);
    }
  }
  for (const auto& [cell_value, reference_points] : reference_points_of_cell) {
    const grid::CellId cell_id = {.value = cell_value};
    const grid::CellPlaceIndex cell = grid::FindCellPlace(tables, cell_id);
    std::array<std::vector<grid::FacePlaceIndex>, 3> read_faces;
    for (int axis_number = 0; axis_number < 3; ++axis_number) {
      const auto axis = static_cast<Axis>(axis_number);
      std::vector<grid::FacePlaceIndex> expected = ComputeReadFaces(scene, cell_id, axis);
      std::ranges::sort(expected, [](grid::FacePlaceIndex first, grid::FacePlaceIndex second) {
        return first.value < second.value;
      });
      grid::NearbyFaceList listed{};
      const RatePointItemResult item =
          FindFittedFaces(steps.inputs, cell, grid::ComputeCellCenter(tables, cell), axis, &listed);
      EXPECT_EQ(item.error, ViscosityError::kNone) << label << " cell " << cell_value;
      std::vector<std::uint32_t> listed_places;
      listed_places.reserve(static_cast<std::size_t>(listed.count));
      for (int index = 0; index < listed.count; ++index) {
        listed_places.push_back(listed.faces[index].value);
      }
      std::vector<std::uint32_t> expected_places;
      expected_places.reserve(expected.size());
      for (const grid::FacePlaceIndex face : expected) {
        expected_places.push_back(face.value);
      }
      EXPECT_EQ(listed_places, expected_places) << label << " cell " << cell_value << " axis " << axis_number;
      read_faces[static_cast<std::size_t>(axis_number)] = expected;
    }
    ++count.fitted_cell_count;
    CellFittedPoints built;
    const RatePointItemResult item = BuildFittedPointsOfCell(steps.inputs, cell, built);
    if (item.error != ViscosityError::kNone) {
      // The build fails only where the reference faces, with the solid point, have no four independent positions on
      // some axis (the fits of the pairs of the cell). The failure is a property of the scene, not of the build.
      EXPECT_EQ(item.error, ViscosityError::kTooFewNearbyFaces) << label << " cell " << cell_value;
      EXPECT_TRUE(ComputeIsAnyReferenceFitFailing(steps.inputs, cell, read_faces))
          << label << " cell " << cell_value << ": the build fails, the reference positions fit";
      ++count.failing_cell_count;
      continue;
    }
    EXPECT_FALSE(ComputeIsAnyNeededReferenceFitFailing(steps.inputs, cell, read_faces, built))
        << label << " cell " << cell_value << ": the reference positions do not fit, the build did";
    CheckBuiltPointsAgainstReference(
        steps.inputs,
        cell,
        reference_points,
        built,
        label + " cell " + std::to_string(cell_value)
    );
    for (int point_number = 0; point_number < built.point_count; ++point_number) {
      const FittedShearPoint& point = built.points[point_number];
      ++count.fitted_point_count;
      for (std::int32_t entry = 0; entry < point.point.coefficient_count; ++entry) {
        const grid::FacePlaceIndex face = point.coefficients[entry].face_piece_index;
        const std::vector<grid::FacePlaceIndex>& allowed = read_faces[static_cast<std::size_t>(grid::ToAxis(face))];
        const bool is_read = std::ranges::any_of(allowed, [&](grid::FacePlaceIndex read) {
          return read.value == face.value;
        });
        EXPECT_TRUE(is_read) << label << " cell " << cell_value << " takes face " << face.value;
        ++count.fitted_face_count;
      }
    }
  }
  return count;
}

// Checks the fits of the scene of `settings`.
template <typename Settings>
FittedCount CheckFittedFacesOfViscousScene(const Settings& settings, const std::string& label) {
  auto built = testing::BuildViscousScene(settings);
  if (!built.has_value()) {
    ADD_FAILURE() << label << ": the scene did not build";
    return {};
  }
  const std::unique_ptr<EdgeRuleSceneData> data = BuildEdgeRuleScene(**built);
  return CheckFittedFaces(data->Scene(), label);
}

TEST(BuildRatePoints, FittedPointsReadOnlyReadFaces_ChannelsAcrossASizeChange) {
  int fitted_cell_count = 0;
  for (const int n : {4, 8}) {
    for (const double plate_slip_length : {0.0, 0.5 / n}) {
      testing::ShearChannelSettings settings;
      settings.layout = testing::SceneLayout::kSizeChange;
      settings.n = n;
      settings.top_speed = 1.0;
      settings.profile = [](double height) {
        return height;
      };
      settings.plate_slip_length = plate_slip_length;
      fitted_cell_count += CheckFittedFacesOfViscousScene(settings, "channel n " + std::to_string(n)).fitted_cell_count;
    }
  }
  testing::LiquidBlockInAirSettings block;
  block.layout = testing::SceneLayout::kSizeChange;
  block.n = 8;
  fitted_cell_count += CheckFittedFacesOfViscousScene(block, "liquid block n 8").fitted_cell_count;
  std::cout << "channels and block: " << fitted_cell_count << " cells with a fitted point\n";
  EXPECT_GT(fitted_cell_count, 50);
}

TEST(BuildRatePoints, FittedPointsReadOnlyReadFaces_HandScenes) {
  const std::vector<std::string_view> scene_names = {
      "channel_n4",
      "channel_n4_base_slip",
      "channel_n4_top_speed",
      "closed_box_n2",
      "boxes_seam",
      "boxes_overlap",
      "box_border",
      "cylinder_cap_fixed",
      "air_face",
      "air_face_tie",
      "air_face_on_box",
      "diagonal_liquid",
      "closed_side_layer",
      "fitted_box_off_plane",
      "air_film",
      "one_layer_open",
      "block_size_change",
  };
  int fitted_cell_count = 0;
  for (const std::string_view scene_name : scene_names) {
    const std::unique_ptr<EdgeRuleSceneData> data = BuildNamedEdgeRuleScene(scene_name);
    ASSERT_NE(data, nullptr) << scene_name;
    if (!data->near_face_places.empty()) {
      std::cout << scene_name << ": left out, it has near material faces\n";
      continue;
    }
    fitted_cell_count += CheckFittedFaces(data->Scene(), std::string(scene_name)).fitted_cell_count;
  }
  std::cout << "hand scenes: " << fitted_cell_count << " cells with a fitted point\n";
  EXPECT_GT(fitted_cell_count, 0);
}

// A fixed box [1, 2]^3 shifted by `shift` m on every axis, as a RandomGridBox.
RandomGridBox BuildShiftedBox(double shift) {
  return {
      .shape = {
          .center = {.x = 1.5 + shift, .y = 1.5 + shift, .z = 1.5 + shift},
          .axes = kIdentity,
          .half_size = {.x = 0.5, .y = 0.5, .z = 0.5},
      },
  };
}

// Checks the fits on the 100 random grids with the box shifted by `shift` m, and prints what they counted.
FittedCount CheckFittedFacesOfRandomGrids(double shift, const std::string& label) {
  const auto start = std::chrono::steady_clock::now();
  const grid::RandomGridsWithCheckers& built = grid::FindRandomGridsWithCheckers();
  EXPECT_GE(built.grids.size(), kCheckedGridCount);
  FittedCount total;
  for (std::size_t grid_number = 0; grid_number < kCheckedGridCount; ++grid_number) {
    auto data = BuildRandomGridEdgeRuleScene(built, grid_number, BuildShiftedBox(shift));
    if (!data.has_value()) {
      ADD_FAILURE() << "grid " << grid_number;
      continue;
    }
    const FittedCount count = CheckFittedFaces((*data)->Scene(), "grid " + std::to_string(grid_number));
    total.fitted_cell_count += count.fitted_cell_count;
    total.fitted_point_count += count.fitted_point_count;
    total.fitted_face_count += count.fitted_face_count;
    total.failing_cell_count += count.failing_cell_count;
  }
  const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
  std::cout << label << ": " << total.fitted_cell_count << " cells with a fitted point, " << total.failing_cell_count
            << " of them with too few independent faces, " << total.fitted_point_count << " points, "
            << total.fitted_face_count << " faces, " << elapsed.count() << " s\n";
  return total;
}

TEST(BuildRatePoints, FittedPointsReadOnlyReadFaces_RandomGridsWithTheBoxOnTheLatticePlanes) {
  const FittedCount total = CheckFittedFacesOfRandomGrids(0.0, "random grids, box on the planes");
  EXPECT_GT(total.fitted_point_count, 0);
}

// 0.3 of the smallest cell width (0.125 m) moves the planes at 1 m and 2 m off the cell planes of every size level, so
// the box crosses cells.
TEST(BuildRatePoints, FittedPointsReadOnlyReadFaces_RandomGridsWithTheBoxOffTheLatticePlanes) {
  const FittedCount total = CheckFittedFacesOfRandomGrids(0.3 * 0.125, "random grids, box 0.3 w off the planes");
  EXPECT_GT(total.fitted_point_count, 0);
}

// The fitted points of a build as (cell, first axis, second axis) with their weight.
struct FittedKey {
  std::uint64_t cell = 0;
  int first_axis = 0;
  int second_axis = 0;
  bool operator<(const FittedKey& other) const {
    return std::tie(cell, first_axis, second_axis) < std::tie(other.cell, other.first_axis, other.second_axis);
  }
};

// Builds the rate points of `fixture` and compares its fitted points with the reference of the same scene: the same
// cells and axis pairs, and each weight 4 x the cell's viscosity x the volumes of the quarters the reference joined,
// added in quarter order. Gives the number of fitted points.
int CheckFittedPointsAgainstReference(const RatePointFixture& fixture, const std::string& label) {
  const std::optional<RatePointsSnapshot> snapshot = BuildSnapshot(fixture);
  if (!snapshot.has_value()) {
    return 0;
  }
  const std::unique_ptr<EdgeRuleSceneData> data = BuildEdgeRuleScene(*fixture.scene);
  const grid::GridTables tables = fixture.staggered_grid().tables(RunOn::kCpu);
  std::map<FittedKey, double> expected_weights;
  for (const RatePointReference& point : BuildRatePointSetsReferenceOfScene(data->Scene())) {
    if (point.kind != RatePointKind::kFittedShear) {
      continue;
    }
    const std::size_t place = grid::FindCellPlace(tables, point.cell).value;
    double joined_volume = 0.0;
    for (unsigned quarter = 0; quarter < 4U; ++quarter) {
      if (((static_cast<unsigned>(point.quarters) >> quarter) & 1U) != 0U) {
        joined_volume += ComputeQuarterVolume(
            fixture.geometry.cell_eighths->data()[place],
            point.first_axis,
            point.second_axis,
            quarter % 2U,
            quarter / 2U
        );
      }
    }
    const FittedKey key = {
        .cell = point.cell.value,
        .first_axis = static_cast<int>(point.first_axis),
        .second_axis = static_cast<int>(point.second_axis),
    };
    expected_weights[key] = 4.0 * snapshot->cell_viscosity[place] * joined_volume;
  }
  std::map<FittedKey, double> built_weights;
  for (const DeformationRatePoint& point : snapshot->points) {
    if (point.kind == RatePointKind::kFittedShear) {
      built_weights[{
          .cell = point.cell.value,
          .first_axis = static_cast<int>(point.first_axis),
          .second_axis = static_cast<int>(point.second_axis),
      }] = point.point_weight;
    }
  }
  EXPECT_EQ(built_weights.size(), expected_weights.size()) << label;
  for (const auto& [key, weight] : expected_weights) {
    const auto found = built_weights.find(key);
    if (found == built_weights.end()) {
      ADD_FAILURE() << label << ": no fitted point at cell " << key.cell << " axes " << key.first_axis
                    << key.second_axis;
      continue;
    }
    EXPECT_EQ(found->second, weight) << label << " cell " << key.cell;
  }
  return static_cast<int>(built_weights.size());
}

TEST(BuildRatePoints, FittedPointSets_EqualTheReferenceWithWeightsOfTheJoinedQuarters) {
  int fitted_point_count = 0;
  for (const int n : {4, 8}) {
    for (const double plate_slip_length : {0.0, 0.5 / n}) {
      testing::ShearChannelSettings settings;
      settings.layout = SceneLayout::kSizeChange;
      settings.n = n;
      settings.top_speed = 1.0;
      settings.profile = [](double height) {
        return height;
      };
      settings.plate_slip_length = plate_slip_length;
      const std::unique_ptr<RatePointFixture> fixture = BuildRatePointFixture(settings);
      ASSERT_NE(fixture, nullptr);
      fitted_point_count += CheckFittedPointsAgainstReference(*fixture, "channel n " + std::to_string(n));
    }
  }
  for (const SceneLayout layout : {SceneLayout::kSameSize, SceneLayout::kSizeChange}) {
    const std::unique_ptr<RatePointFixture> fixture =
        BuildRatePointFixture(testing::LiquidBlockInAirSettings{.layout = layout, .n = 8, .solids = {}});
    ASSERT_NE(fixture, nullptr);
    fitted_point_count += CheckFittedPointsAgainstReference(*fixture, "liquid block n 8");
  }
  std::cout << "fitted points compared with the reference: " << fitted_point_count << "\n";
  EXPECT_GT(fitted_point_count, 100);
}

TEST(BuildRatePoints, FittedPointsOfOneBlockRanges_ArePointsOfTheWholeBuildOnTheLiquidBlock) {
  const std::unique_ptr<RatePointFixture> fixture = BuildRatePointFixture(
      testing::LiquidBlockInAirSettings{.layout = SceneLayout::kSizeChange, .n = 8, .solids = {}}
  );
  ASSERT_NE(fixture, nullptr);
  ApplyVelocityOfFunction(*fixture, ComputeRotationAboutDiagonal);
  const std::optional<RatePointsSnapshot> whole = BuildSnapshot(*fixture);
  ASSERT_TRUE(whole.has_value());
  const std::uint32_t block_count = fixture->staggered_grid().counts().cell_blocks;
  ASSERT_GT(block_count, 1U);
  std::size_t joined_count = 0;
  std::size_t fitted_count = 0;
  for (std::uint32_t block = 0; block < block_count; ++block) {
    std::optional<testing::HeldBuffers> buffers = testing::BuildHeldBuffers(fixture->staggered_grid());
    ASSERT_TRUE(buffers.has_value());
    const std::expected<void, ViscosityFailure> built =
        BuildRatePoints(fixture->inputs({.first_block = block, .block_count = 1}), *buffers->buffers);
    ASSERT_TRUE(built.has_value()) << "block " << block;
    const RatePointsSnapshot part = ReadRatePoints(*buffers->buffers);
    for (const DeformationRatePoint& point : part.points) {
      ASSERT_LT(joined_count, whole->points.size());
      const DeformationRatePoint& expected = whole->points[joined_count];
      EXPECT_EQ(point.cell.value, expected.cell.value);
      EXPECT_EQ(point.kind, expected.kind);
      EXPECT_EQ(point.point_weight, expected.point_weight);
      EXPECT_EQ(point.rate_from_solids, expected.rate_from_solids);
      ASSERT_EQ(point.coefficient_count, expected.coefficient_count);
      for (std::int32_t entry = 0; entry < point.coefficient_count; ++entry) {
        const FaceCoefficient& left = testing::FindCoefficientOfPoint(part.coefficients, point, entry);
        const FaceCoefficient& right = testing::FindCoefficientOfPoint(whole->coefficients, expected, entry);
        EXPECT_EQ(left.face_piece_index.value, right.face_piece_index.value);
        EXPECT_EQ(left.coefficient, right.coefficient);
      }
      fitted_count += point.kind == RatePointKind::kFittedShear ? 1 : 0;
      ++joined_count;
    }
  }
  EXPECT_EQ(joined_count, whole->points.size());
  EXPECT_GT(fitted_count, 0U);
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::viscosity
