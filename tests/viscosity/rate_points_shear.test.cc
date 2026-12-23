// Functional test of the edge shear points of BuildRatePoints: the rules of one edge (the face classes of rule M, the
// solid of rule (a), the pair of rule (b), the connection check) follow the exact reference of the edge rules on every
// edge of the shared scenes, of the hand scenes and of the 100 random grids.
//
// The rules are the shared steps of viscosity/rate_point_steps.h, called for one edge at a time through
// CheckEdgeRules. The scenes with a free solid or a near material face (floating_cube, near_layer_low, near_layer_mid,
// cylinder_cap_free) are here too: the near faces and the free solids of the reference scene are mapped to the step
// inputs' records (SolidRecordInputs).
//
// The units on the liquid block n 10 (BuildRatePoints on the whole block and on each block alone) are here too: they
// take more than 50 ms in a debug build, the limit of a unit test.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <iostream>
#include <limits>
#include <memory>
#include <numbers>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "fluidity/base/axis.h"
#include "fluidity/base/buffer.h"
#include "fluidity/base/mat3.h"
#include "fluidity/base/memory_count.h"
#include "fluidity/base/run_memory.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/pressure/flow_imbalance.h"
#include "fluidity/pressure/geometry_snapshot.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/testing/held_values.h"
#include "fluidity/pressure/testing/pressure_scenes.h"
#include "fluidity/transfer/cells_from_particles.h"
#include "fluidity/transfer/transfer_arrays.h"
#include "fluidity/transfer/transfer_error.h"
#include "fluidity/viscosity/deformation_rate.h"
#include "fluidity/viscosity/rate_point_steps.h"
#include "fluidity/viscosity/rate_points.h"
#include "fluidity/viscosity/testing/edge_rules_reference.h"
#include "fluidity/viscosity/testing/rate_point_sets_reference.h"
#include "fluidity/viscosity/testing/viscosity_scenes.h"
#include "fluidity/viscosity/viscosity_buffers.h"
#include "fluidity/viscosity/viscosity_error.h"
#include "fluidity/viscosity/viscous_solid_types.h"

namespace fluidity::viscosity {
namespace {

constexpr std::size_t kCheckedGridCount = 100;

// NOLINTBEGIN(readability-function-cognitive-complexity): a test expands one branch for each EXPECT_ macro.

// The class of rule M of the reference for the class of the steps.
FaceClass ToReferenceClass(EdgeFaceClass face_class) {
  switch (face_class) {
    case EdgeFaceClass::kSolved:
      return FaceClass::kSolved;
    case EdgeFaceClass::kSolidFlowFace:
      return FaceClass::kSolidFlowFace;
    case EdgeFaceClass::kMissingNoPlace:
      return FaceClass::kMissingNoPlace;
    case EdgeFaceClass::kMissingNotRead:
      return FaceClass::kMissingNotRead;
    case EdgeFaceClass::kMissingNearMaterial:
      return FaceClass::kMissingNearMaterial;
    case EdgeFaceClass::kMissingInFreeSolid:
      return FaceClass::kMissingInFreeSolid;
  }
  return FaceClass::kMissingNotRead;
}

// What the steps read of a scene, kept alive while they run.
struct StepsOfScene {
  std::vector<contact::Solid> solids;
  std::vector<double> solid_slip_length;
  std::vector<double> cell_viscosity;
  std::vector<ViscousMaterialFace> material_faces;
  std::vector<FreeSolidForViscousSolve> free_solids;
  std::vector<double> free_solid_motion;
  EdgeShearInputs inputs{};

  // Reads `scene`; `viscosity` (Pa s) is the one of every cell place when `cell_viscosity_by_place` is empty.
  StepsOfScene(const EdgeRuleScene& scene, std::span<const double> cell_viscosity_by_place) {
    const grid::GridTables tables = scene.staggered_grid.tables(RunOn::kCpu);
    for (const EdgeRuleSolid& solid : scene.solids) {
      solids.push_back(solid.shape);
      solid_slip_length.push_back(solid.slip_length);
    }
    for (const grid::FacePlaceIndex near_face : scene.near_face_places) {
      material_faces.push_back({.face_piece_index = near_face, .material_set = 0, .face_mass = 1.0});
    }
    for (std::size_t index = 0; index < scene.solids.size(); ++index) {
      const EdgeRuleSolid& solid = scene.solids[index];
      if (!solid.is_free) {
        continue;
      }
      free_solids.push_back({
          .mass = 1.0,
          .inertia_at_start =
              {.xx = 1.0, .xy = 0.0, .xz = 0.0, .yx = 0.0, .yy = 1.0, .yz = 0.0, .zx = 0.0, .zy = 0.0, .zz = 1.0},
          .origin_at_start = solid.shape.pose_at_step_start.origin,
          .solid_entry = static_cast<std::uint32_t>(index),
      });
      const contact::SolidMotion& motion = solid.shape.motion;
      for (const double value : {
               motion.linear_velocity.x,
               motion.linear_velocity.y,
               motion.linear_velocity.z,
               motion.angular_velocity.x,
               motion.angular_velocity.y,
               motion.angular_velocity.z,
           }) {
        free_solid_motion.push_back(value);
      }
    }
    const std::size_t place_count = std::size_t{tables.block_count} * grid::kCellPlacesPerBlock;
    cell_viscosity.assign(place_count, 1.0);
    for (std::size_t place = 0; place < cell_viscosity_by_place.size() && place < place_count; ++place) {
      cell_viscosity[place] = cell_viscosity_by_place[place];
    }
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
        .records = {
            .material_faces = material_faces.data(),
            .material_face_count = static_cast<int>(material_faces.size()),
            .free_solids = free_solids.data(),
            .free_solid_count = static_cast<int>(free_solids.size()),
            .free_solid_motion_before_pressure = free_solid_motion.data(),
        },
    };
  }
};

// The two axes of the plane of an edge along `edge_axis`, in the order x, y, z.
std::pair<Axis, Axis> ToPlaneAxes(Axis edge_axis) {
  switch (edge_axis) {
    case Axis::kX:
      return {Axis::kY, Axis::kZ};
    case Axis::kY:
      return {Axis::kX, Axis::kZ};
    case Axis::kZ:
      return {Axis::kX, Axis::kY};
  }
  return {Axis::kX, Axis::kY};
}

// The result of the steps for one derivative of one edge, in the form of the reference.
std::expected<EdgeRuleResult, ViscosityFailure>
ComputeStepsResult(const StepsOfScene& steps, const EdgeRuleScene& scene, RateEdge edge, Axis derivative) {
  const grid::CellPlaceIndex cell = grid::FindCellPlace(steps.inputs.tables, edge.lowest_cell);
  const auto [first_axis, second_axis] = ToPlaneAxes(edge.edge_axis);
  const EdgeFrame frame = FindEdgeFrame(steps.inputs, cell, first_axis, second_axis, edge.corner_number);
  (void)scene;
  if (!frame.is_edge_point) {
    return std::unexpected(ViscosityFailure{.error = ViscosityError::kBadInput});
  }
  if (!ComputeIsEdgeConnected(steps.inputs, frame)) {
    return std::unexpected(ViscosityFailure{.error = ViscosityError::kLiquidAtEdgeNotConnected, .cell_index = cell});
  }
  const EdgeDerivativeResult derivative_result = ComputeEdgeDerivative(steps.inputs, frame, derivative);
  EdgeRuleResult result;
  result.face_class = {
      ToReferenceClass(derivative_result.face_class[0]),
      ToReferenceClass(derivative_result.face_class[1]),
  };
  result.solid_index = derivative_result.solid_index;
  result.stick_distance = derivative_result.stick_distance;
  result.coefficient = derivative_result.coefficient;
  result.velocity = derivative_result.velocity;
  result.replacement_faces = {derivative_result.replacement_faces[0], derivative_result.replacement_faces[1]};
  result.has_no_face_pair = ComputeHasNoFacePair(derivative_result);
  return result;
}

// Checks every edge of `scene` against the reference and fails the test with the first disagreement.
void CheckScene(const EdgeRuleScene& scene, std::span<const double> cell_viscosity, const std::string& label) {
  const StepsOfScene steps(scene, cell_viscosity);
  const auto follow = [&](RateEdge edge, Axis derivative) {
    return ComputeStepsResult(steps, scene, edge, derivative);
  };
  const std::expected<void, std::string> agreement = CheckEdgeRules(scene, follow);
  EXPECT_TRUE(agreement.has_value()) << label << ": " << (agreement.has_value() ? "" : agreement.error());
}

// Checks every edge of the scene of `settings`.
template <typename Settings>
void CheckViscousScene(const Settings& settings, const std::string& label) {
  auto built = testing::BuildViscousScene(settings);
  ASSERT_TRUE(built.has_value()) << label;
  const std::unique_ptr<EdgeRuleSceneData> data = BuildEdgeRuleScene(**built);
  CheckScene(data->Scene(), (**built).cell_viscosity, label);
}

// The cell amounts of the tests: arrays bound to the grid, with the memory they live in. Declared first, so the memory
// is destroyed after the arrays.
struct HeldAmounts {
  std::unique_ptr<RunMemory> run_memory;
  transfer::CellsFromParticles amounts;
};

// Builds cell amounts of one ingredient for `staggered_grid`, valid for `step_try`, every amount 0.
std::optional<HeldAmounts> BuildHeldAmounts(const grid::StaggeredGrid& staggered_grid, std::uint64_t step_try) {
  constexpr std::uint32_t kIngredientCount = 1;
  const std::uint32_t room = std::max<std::uint32_t>(staggered_grid.counts().cell_blocks, 1);
  const std::size_t cell_places = std::size_t{room} * static_cast<std::size_t>(grid::kCellPlacesPerBlock);
  const std::size_t byte_count = (3 * ComputeRunMemoryPieceBytes(cell_places * sizeof(double)))
      + ComputeRunMemoryPieceBytes(cell_places * kIngredientCount * sizeof(double));
  std::expected<RunMemory, BufferError> block = BuildRunMemory(RunOn::kCpu, byte_count);
  if (!block.has_value()) {
    return std::nullopt;
  }
  HeldAmounts held;
  held.run_memory = std::make_unique<RunMemory>(std::move(*block));
  std::expected<transfer::CellsFromParticles, transfer::TransferFailure> built =
      transfer::BuildCellsFromParticles(RunOn::kCpu, room, kIngredientCount, *held.run_memory);
  if (!built.has_value()) {
    return std::nullopt;
  }
  held.amounts = std::move(*built);
  const bool is_bound = grid::ApplyGridVersion(held.amounts.mass, staggered_grid).has_value()
      && grid::ApplyGridVersion(held.amounts.rest_volume, staggered_grid).has_value()
      && grid::ApplyGridVersion(held.amounts.current_volume, staggered_grid).has_value();
  if (!is_bound) {
    return std::nullopt;
  }
  held.amounts.grid_version = staggered_grid.version();
  held.amounts.step_try = step_try;
  return held;
}

// The viscosity buffers of the tests with the memory they live in.
struct HeldBuffers {
  std::unique_ptr<RunMemory> run_memory;
  std::unique_ptr<ViscosityBuffers> buffers;
};

// Builds buffers for `staggered_grid` with room for kMaxRatePointsPerCell rate points in every cell.
std::optional<HeldBuffers> BuildHeldBuffers(const grid::StaggeredGrid& staggered_grid) {
  const std::int64_t block_count = std::max<std::int64_t>(staggered_grid.counts().cell_blocks, 1);
  const std::int64_t cell_count = block_count * grid::kCellPlacesPerBlock;
  const std::int64_t point_count = kMaxRatePointsPerCell * cell_count;
  const ViscosityBufferSettings settings = {
      .run_on = RunOn::kCpu,
      .max_face_count = block_count * grid::kFacePlacesPerBlock,
      .max_cell_count = cell_count,
      .max_rate_point_count = point_count,
      .max_coefficient_count = point_count * kMaxFacesPerRatePoint,
      .max_solids = 4,
      .max_ingredients = 2,
  };
  std::expected<RunMemory, BufferError> block =
      BuildRunMemory(RunOn::kCpu, static_cast<std::size_t>(ComputeViscosityBufferBytes(settings)));
  if (!block.has_value()) {
    return std::nullopt;
  }
  HeldBuffers held;
  held.run_memory = std::make_unique<RunMemory>(std::move(*block));
  std::expected<ViscosityBuffers, ViscosityFailure> built =
      BuildViscosityBuffers(settings, *held.run_memory, *held.run_memory);
  if (!built.has_value()) {
    return std::nullopt;
  }
  held.buffers = std::make_unique<ViscosityBuffers>(std::move(*built));
  return held;
}

// A scene with the amounts, the buffers and the face inertia of its equations, to build its rate points. Held by a
// unique_ptr: the inputs point into it.
struct Fixture {
  std::unique_ptr<testing::ViscousScene> scene;
  HeldAmounts held_amounts;
  HeldBuffers held_buffers;
  std::optional<pressure::HeldFaceValues<double>> face_inertia;
  // The geometry the inputs read: the scene's, or a copy whose face pieces a test changed.
  pressure::GeometrySnapshot geometry;
  std::optional<pressure::HeldFaceValues<pressure::FacePieceGeometry>> changed_face_pieces;
  std::vector<double> ingredient_viscosity;
  const transfer::CellsFromParticles* amounts_pointer = nullptr;

  [[nodiscard]] const grid::StaggeredGrid& staggered_grid() const {
    return scene->pressure_scene->test_grid.grid;
  }
  [[nodiscard]] ViscosityBuffers& buffers() const {
    return *held_buffers.buffers;
  }

  // The inputs of a call over the blocks of `block_range`.
  [[nodiscard]] RatePointInputs inputs(grid::CellBlockRange block_range) const {
    return {
        .grid = &staggered_grid(),
        .block_range = block_range,
        .geometry = &geometry,
        .cells_from_particles = std::span<const transfer::CellsFromParticles* const>(&amounts_pointer, 1),
        .ingredient_viscosity = ingredient_viscosity,
        .solids = scene->solids,
        .solid_slip_length = scene->solid_slip_length,
        .face_inertia = face_inertia.has_value() ? &face_inertia->values : nullptr,
        .velocity_before_pressure = &scene->pressure_scene->arrays.velocity_before_pressure,
        .step_duration = scene->step_duration,
    };
  }

  // The inputs of a call over the whole grid.
  [[nodiscard]] RatePointInputs inputs() const {
    return inputs(staggered_grid().all_blocks());
  }
};

// Builds a fixture for `settings`: one ingredient of 1 Pa s, a particle volume equal to the filled volume in every
// cell, and the face inertia of the scene's equations.
template <typename Settings>
std::unique_ptr<Fixture> BuildFixture(const Settings& settings) {
  std::expected<std::unique_ptr<testing::ViscousScene>, pressure::PressureFailure> scene =
      testing::BuildViscousScene(settings);
  if (!scene.has_value()) {
    ADD_FAILURE() << "the scene did not build";
    return nullptr;
  }
  auto fixture = std::make_unique<Fixture>();
  fixture->scene = std::move(*scene);
  const grid::StaggeredGrid& staggered_grid = fixture->staggered_grid();
  fixture->geometry = fixture->scene->pressure_scene->geometry;
  std::optional<HeldAmounts> amounts = BuildHeldAmounts(staggered_grid, fixture->geometry.step_try);
  std::optional<HeldBuffers> buffers = BuildHeldBuffers(staggered_grid);
  fixture->face_inertia = pressure::BuildHeldFaceValues<double>(staggered_grid, 0.0);
  if (!amounts.has_value() || !buffers.has_value() || !fixture->face_inertia.has_value()) {
    ADD_FAILURE() << "the amounts, the buffers or the face inertia did not build";
    return nullptr;
  }
  if (!pressure::ComputeFaceInertia(fixture->scene->equations, fixture->face_inertia.value().values).has_value()) {
    ADD_FAILURE() << "ComputeFaceInertia failed";
    return nullptr;
  }
  fixture->held_amounts = std::move(*amounts);
  fixture->held_buffers = std::move(*buffers);
  fixture->ingredient_viscosity = {1.0};
  fixture->amounts_pointer = &fixture->held_amounts.amounts;
  const std::size_t cell_places = std::size_t{staggered_grid.counts().cell_blocks} * grid::kCellPlacesPerBlock;
  for (std::size_t place = 0; place < cell_places; ++place) {
    const double filled_volume = fixture->geometry.cells->data()[place].filled_volume;
    fixture->held_amounts.amounts.mass.data()[place] = 1000.0 * filled_volume;
    fixture->held_amounts.amounts.rest_volume.data()[place] = filled_volume;
    fixture->held_amounts.amounts.current_volume.data()[place] = filled_volume;
    fixture->held_amounts.amounts.ingredient_volume.data()[place] = filled_volume;
  }
  return fixture;
}

// Builds the fixture of the liquid block in air of 10 x 10 x 10 cells of 0.1 m.
std::unique_ptr<Fixture> BuildBlockFixture() {
  testing::LiquidBlockInAirSettings settings;
  settings.n = 10;
  return BuildFixture(settings);
}

// Builds the rate points of `fixture` and gives their snapshot; fails the test when the build fails.
std::optional<RatePointsSnapshot> BuildSnapshot(const Fixture& fixture) {
  const std::expected<void, ViscosityFailure> built = BuildRatePoints(fixture.inputs(), fixture.buffers());
  if (!built.has_value()) {
    ADD_FAILURE() << "BuildRatePoints failed, error " << static_cast<int>(built.error().error);
    return std::nullopt;
  }
  return ReadRatePoints(fixture.buffers());
}

// The values of a face array of a velocity function of the face's centre: `component` of the field along each face's
// own axis.
using VelocityFunction = Vec3 (*)(Vec3 position);

std::optional<pressure::HeldFaceValues<double>>
BuildVelocityOfFunction(const grid::StaggeredGrid& staggered_grid, VelocityFunction velocity_function) {
  std::optional<pressure::HeldFaceValues<double>> velocity = pressure::BuildHeldFaceValues<double>(staggered_grid, 0.0);
  if (!velocity.has_value()) {
    return std::nullopt;
  }
  const grid::GridTables tables = staggered_grid.tables(RunOn::kCpu);
  const std::uint32_t face_places = tables.block_count * static_cast<std::uint32_t>(grid::kFacePlacesPerBlock);
  for (std::uint32_t place = 0; place < face_places; ++place) {
    if (tables.face_piece_kinds[place] == grid::FacePieceKind::kNotAPiece) {
      continue;
    }
    const grid::FacePlaceIndex face{.value = place};
    const Vec3 field = velocity_function(grid::ComputeFacePosition(tables, face));
    velocity->values.data()[place] = math::ComputeAlongAxis(field, grid::ToAxis(face));
  }
  return velocity;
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

// The coefficient entries of a point.
std::vector<FaceCoefficient> ReadCoefficients(const RatePointsSnapshot& snapshot, const DeformationRatePoint& point) {
  std::vector<FaceCoefficient> coefficients;
  coefficients.reserve(static_cast<std::size_t>(point.coefficient_count));
  for (std::int32_t entry = 0; entry < point.coefficient_count; ++entry) {
    coefficients.push_back(
        snapshot.coefficients[static_cast<std::size_t>(point.first_coefficient) + static_cast<std::size_t>(entry)]
    );
  }
  return coefficients;
}

// Whether `point` holds a coefficient on the face piece of axis `axis` whose centre is within 1e-9 m of `centre`.
bool ComputeIsFaceHeld(
    const grid::GridTables& tables,
    const RatePointsSnapshot& snapshot,
    const DeformationRatePoint& point,
    Axis axis,
    Vec3 centre
) {
  return std::ranges::any_of(ReadCoefficients(snapshot, point), [&](const FaceCoefficient& coefficient) {
    const Vec3 position = grid::ComputeFacePosition(tables, coefficient.face_piece_index);
    return grid::ToAxis(coefficient.face_piece_index) == axis && std::abs(position.x - centre.x) < 1e-9
        && std::abs(position.y - centre.y) < 1e-9 && std::abs(position.z - centre.z) < 1e-9;
  });
}

// The linear shear u_x = 2 z of the first unit.
Vec3 ComputeLinearShear(Vec3 position) {
  return {.x = 2.0 * position.z, .y = 0.0, .z = 0.0};
}

TEST(RatePointsShear, LiquidBlockLinearShear_GivesEveryXzPointTheRateOne) {
  // A block of liquid in air, cells of 0.1 m, the liquid [0.2, 0.8]^3, in the linear shear u_x = 2 z: du_x/dz = 2, so
  // the shear point reads (du_x/dz + du_z/dx) / 2 = 1 1/s at every XZ edge, at the surface too (the pair one cell
  // lower, the next test).
  const std::unique_ptr<Fixture> fixture = BuildBlockFixture();
  ASSERT_NE(fixture, nullptr);
  const std::optional<RatePointsSnapshot> snapshot = BuildSnapshot(*fixture);
  ASSERT_TRUE(snapshot.has_value());
  const std::optional<pressure::HeldFaceValues<double>> velocity =
      BuildVelocityOfFunction(fixture->staggered_grid(), ComputeLinearShear);
  ASSERT_TRUE(velocity.has_value());
  int xz_point_count = 0;
  for (const DeformationRatePoint& point : snapshot->points) {
    if (point.kind != RatePointKind::kEdgeShear || point.first_axis != Axis::kX || point.second_axis != Axis::kZ) {
      continue;
    }
    ++xz_point_count;
    EXPECT_NEAR(ComputeRateOfPoint(*snapshot, point, velocity->values), 1.0, 1e-12) << "cell " << point.cell.value;
  }
  // The edges of the 7 x 7 x 7 lattice points of the liquid, in the y direction: 7 x 7 for each of the 6 y cells.
  EXPECT_EQ(xz_point_count, 294);
}

// A face piece named by its axis and centre.
struct FaceAt {
  Axis axis = Axis::kX;
  Vec3 centre{};
};

// The shear points of the axis pair (`first_axis`, `second_axis`) that hold a coefficient on every face of `faces`.
std::vector<DeformationRatePoint> FindPointsHolding(
    const Fixture& fixture,
    const RatePointsSnapshot& snapshot,
    std::pair<Axis, Axis> axis_pair,
    std::span<const FaceAt> faces
) {
  const grid::GridTables tables = fixture.staggered_grid().tables(RunOn::kCpu);
  std::vector<DeformationRatePoint> found;
  for (const DeformationRatePoint& point : snapshot.points) {
    if (point.kind != RatePointKind::kEdgeShear || point.first_axis != axis_pair.first
        || point.second_axis != axis_pair.second) {
      continue;
    }
    const bool is_every_face_held = std::ranges::all_of(faces, [&](const FaceAt& face) {
      return ComputeIsFaceHeld(tables, snapshot, point, face.axis, face.centre);
    });
    if (is_every_face_held) {
      found.push_back(point);
    }
  }
  return found;
}

TEST(RatePointsShear, LiquidBlockSurfaceEdge_TakesThePairOneCellLower) {
  // The liquid's top is at z 0.8 and the two cells above are air. The XZ edge along Y at x 0.5, z 0.8, in the column of
  // cells y 0.5 to 0.6: du_x/dz has the x faces at z 0.75 (liquid on both sides: read) and z 0.85 (air on both:
  // missing), no solid there, so rule (b) takes the pair of read faces one cell lower, z 0.65 and 0.75: coefficients
  // -/+ 0.5 / w = -/+ 5 1/m. du_z/dx reads the z faces at z 0.8 (liquid below, air above: read), x 0.45 and 0.55.
  const std::unique_ptr<Fixture> fixture = BuildBlockFixture();
  ASSERT_NE(fixture, nullptr);
  const std::optional<RatePointsSnapshot> snapshot = BuildSnapshot(*fixture);
  ASSERT_TRUE(snapshot.has_value());
  const grid::GridTables tables = fixture->staggered_grid().tables(RunOn::kCpu);
  const std::array<FaceAt, 4> surface_faces = {
      FaceAt{.axis = Axis::kX, .centre = {.x = 0.5, .y = 0.55, .z = 0.65}},
      FaceAt{.axis = Axis::kX, .centre = {.x = 0.5, .y = 0.55, .z = 0.75}},
      FaceAt{.axis = Axis::kZ, .centre = {.x = 0.45, .y = 0.55, .z = 0.8}},
      FaceAt{.axis = Axis::kZ, .centre = {.x = 0.55, .y = 0.55, .z = 0.8}},
  };
  const std::vector<DeformationRatePoint> points =
      FindPointsHolding(*fixture, *snapshot, {Axis::kX, Axis::kZ}, surface_faces);
  ASSERT_EQ(points.size(), 1U);
  const std::optional<pressure::HeldFaceValues<double>> velocity =
      BuildVelocityOfFunction(fixture->staggered_grid(), ComputeLinearShear);
  ASSERT_TRUE(velocity.has_value());
  EXPECT_NEAR(ComputeRateOfPoint(*snapshot, points[0], velocity->values), 1.0, 1e-12);
  EXPECT_EQ(points[0].rate_from_solids, 0.0);
  ASSERT_EQ(points[0].coefficient_count, 4);
  for (const FaceCoefficient& coefficient : ReadCoefficients(*snapshot, points[0])) {
    const double height = grid::ComputeFacePosition(tables, coefficient.face_piece_index).z;
    if (grid::ToAxis(coefficient.face_piece_index) == Axis::kX) {
      EXPECT_NEAR(coefficient.coefficient, height < 0.7 ? -5.0 : 5.0, 1e-12) << "z " << height;
    } else {
      const double x = grid::ComputeFacePosition(tables, coefficient.face_piece_index).x;
      EXPECT_NEAR(coefficient.coefficient, x < 0.5 ? -5.0 : 5.0, 1e-12) << "x " << x;
    }
  }
}

TEST(RatePointsShear, LiquidBlockTwoPairsAtTheSameOffset_TakeTheLowerFacePlace) {
  const std::unique_ptr<Fixture> fixture = BuildBlockFixture();
  ASSERT_NE(fixture, nullptr);
  const grid::GridTables tables = fixture->staggered_grid().tables(RunOn::kCpu);
  // The x face at x 0.5, z 0.65 has no inertia: the pair straight below the surface edge is not read, and the pairs a
  // cell to each side in x, at squared offset 2, are the nearest read ones.
  const auto find_x_face = [&](double x, double y, double z) {
    for (std::uint32_t place = 0; place < tables.block_count * static_cast<std::uint32_t>(grid::kFacePlacesPerBlock);
         ++place) {
      const grid::FacePlaceIndex face{.value = place};
      if (tables.face_piece_kinds[place] == grid::FacePieceKind::kNotAPiece || grid::ToAxis(face) != Axis::kX) {
        continue;
      }
      const Vec3 position = grid::ComputeFacePosition(tables, face);
      if (std::abs(position.x - x) < 1e-9 && std::abs(position.y - y) < 1e-9 && std::abs(position.z - z) < 1e-9) {
        return face;
      }
    }
    return grid::FacePlaceIndex{.value = grid::kNoIndex};
  };
  const grid::FacePlaceIndex straight_below = find_x_face(0.5, 0.55, 0.65);
  const grid::FacePlaceIndex left = find_x_face(0.4, 0.55, 0.65);
  const grid::FacePlaceIndex right = find_x_face(0.6, 0.55, 0.65);
  ASSERT_NE(straight_below.value, grid::kNoIndex);
  ASSERT_NE(left.value, grid::kNoIndex);
  ASSERT_NE(right.value, grid::kNoIndex);
  ASSERT_TRUE(fixture->face_inertia.has_value());
  fixture->face_inertia->values.data()[straight_below.value] = 0.0;
  const std::optional<RatePointsSnapshot> snapshot = BuildSnapshot(*fixture);
  ASSERT_TRUE(snapshot.has_value());
  const std::array<FaceAt, 2> surface_faces = {
      FaceAt{.axis = Axis::kZ, .centre = {.x = 0.45, .y = 0.55, .z = 0.8}},
      FaceAt{.axis = Axis::kZ, .centre = {.x = 0.55, .y = 0.55, .z = 0.8}},
  };
  const std::vector<DeformationRatePoint> points =
      FindPointsHolding(*fixture, *snapshot, {Axis::kX, Axis::kZ}, surface_faces);
  ASSERT_EQ(points.size(), 1U);
  const std::uint32_t expected_lower = std::min(left.value, right.value);
  bool is_lower_held = false;
  bool is_other_held = false;
  for (const FaceCoefficient& coefficient : ReadCoefficients(*snapshot, points[0])) {
    is_lower_held = is_lower_held || coefficient.face_piece_index.value == expected_lower;
    is_other_held = is_other_held || coefficient.face_piece_index.value == std::max(left.value, right.value);
  }
  EXPECT_TRUE(is_lower_held);
  EXPECT_FALSE(is_other_held);
}

// Sets cell_viscosity of the buffers of `fixture` to `value` in every place: what an earlier call may have left there.
void ApplyCellViscosityValue(const Fixture& fixture, double value) {
  ViscosityArrays& arrays = fixture.buffers().arrays();
  const std::size_t place_count =
      std::size_t{arrays.cell_viscosity.max_cell_blocks()} * static_cast<std::size_t>(grid::kCellPlacesPerBlock);
  for (std::size_t place = 0; place < place_count; ++place) {
    arrays.cell_viscosity.data()[place] = value;
  }
}

// An edge shear point with its coefficients.
struct EdgePointWithCoefficients {
  DeformationRatePoint point;
  std::vector<FaceCoefficient> coefficients;
};

// The edge shear points of `snapshot` whose cell has a place in [first_place, end_place), in the order of the snapshot.
std::vector<EdgePointWithCoefficients> FindEdgePointsOfPlaces(
    const grid::GridTables& tables,
    const RatePointsSnapshot& snapshot,
    std::uint32_t first_place,
    std::uint32_t end_place
) {
  std::vector<EdgePointWithCoefficients> found;
  for (const DeformationRatePoint& point : snapshot.points) {
    if (point.kind != RatePointKind::kEdgeShear) {
      continue;
    }
    const std::uint32_t place = grid::FindCellPlace(tables, point.cell).value;
    if (place >= first_place && place < end_place) {
      found.push_back({.point = point, .coefficients = ReadCoefficients(snapshot, point)});
    }
  }
  return found;
}

TEST(RatePointsShear, LiquidBlockOneBlockRange_TakesABorderCellViscosityFromItsAmounts) {
  // The liquid block n 10 in the range of block 0 only. The XZ edge along Y at x 0.4, z 0.2, in the cell column y 0.3
  // to 0.4, is built by the dry cell {3, 3, 1} of block 0. Its two wet quarters are in the cells {3, 3, 2} of block 0
  // and {4, 3, 2} of the next block along x, a border cell of the range, at 1 Pa s both. The weight is
  // 4 x 1 x (2 x 2.5e-4 m3) = 0.002 kg m2/s. cell_viscosity holds 2 Pa s in every place before the call, as a former
  // call may have left it: the border cell's viscosity must not be read from there.
  const std::unique_ptr<Fixture> fixture = BuildBlockFixture();
  ASSERT_NE(fixture, nullptr);
  ASSERT_TRUE(BuildSnapshot(*fixture).has_value());
  ApplyCellViscosityValue(*fixture, 2.0);
  const grid::CellBlockRange block_zero = {.first_block = 0, .block_count = 1};
  const std::expected<void, ViscosityFailure> built = BuildRatePoints(fixture->inputs(block_zero), fixture->buffers());
  ASSERT_TRUE(built.has_value());
  const RatePointsSnapshot snapshot = ReadRatePoints(fixture->buffers());
  const grid::CellId owner = grid::ToCellId(grid::SizeLevel{0}, {.x = 3, .y = 3, .z = 1});
  int point_count = 0;
  for (const DeformationRatePoint& point : snapshot.points) {
    const bool is_edge_of_owner = point.kind == RatePointKind::kEdgeShear && point.first_axis == Axis::kX
        && point.second_axis == Axis::kZ && point.cell.value == owner.value;
    if (!is_edge_of_owner) {
      continue;
    }
    ++point_count;
    EXPECT_NEAR(point.point_weight, 0.002, 1e-13);
  }
  EXPECT_EQ(point_count, 1);
}

TEST(RatePointsShear, LiquidBlockOneBlockRange_BlamesABorderCellWhoseIngredientVolumeIsNegative) {
  // The scene of the test above: the edge of the dry cell {3, 3, 1} of block 0 reads the viscosity of the border cell
  // {4, 3, 2} of the next block. That cell holds an ingredient volume of -1 m3. The range of block 0 fails with
  // kBadInput at the border cell, not at the owner of the edge. The build over every block fails at the same cell,
  // which its viscosity step (step 3) reaches first.
  const std::unique_ptr<Fixture> fixture = BuildBlockFixture();
  ASSERT_NE(fixture, nullptr);
  const grid::GridTables tables = fixture->staggered_grid().tables(RunOn::kCpu);
  const grid::CellPlaceIndex border_cell =
      grid::FindCellPlace(tables, grid::ToCellId(grid::SizeLevel{0}, {.x = 4, .y = 3, .z = 2}));
  ASSERT_NE(border_cell.value, grid::kNoIndex);
  ASSERT_GE(border_cell.value, static_cast<std::uint32_t>(grid::kCellPlacesPerBlock));
  fixture->held_amounts.amounts.ingredient_volume.data()[border_cell.value] = -1.0;
  const grid::CellBlockRange block_zero = {.first_block = 0, .block_count = 1};
  const std::expected<void, ViscosityFailure> in_range =
      BuildRatePoints(fixture->inputs(block_zero), fixture->buffers());
  ASSERT_FALSE(in_range.has_value());
  EXPECT_EQ(in_range.error().error, ViscosityError::kBadInput);
  EXPECT_EQ(in_range.error().cell_index.value, border_cell.value);
  EXPECT_EQ(in_range.error().magnitude, -1.0);
  const std::expected<void, ViscosityFailure> whole = BuildRatePoints(fixture->inputs(), fixture->buffers());
  ASSERT_FALSE(whole.has_value());
  EXPECT_EQ(whole.error().error, ViscosityError::kBadInput);
  EXPECT_EQ(whole.error().cell_index.value, border_cell.value);
}

// Takes the particles out of every third cell place that holds liquid by its geometry: such a cell has current_volume 0
// and takes the viscosity of a touching cell that has particles (the one-ring rule).
void ApplyNoParticlesToEveryThirdLiquidCell(Fixture& fixture) {
  const std::size_t place_count =
      std::size_t{fixture.staggered_grid().counts().cell_blocks} * static_cast<std::size_t>(grid::kCellPlacesPerBlock);
  for (std::size_t place = 0; place < place_count; place += 3) {
    if (fixture.geometry.cells->data()[place].filled_volume > 0.0) {
      fixture.held_amounts.amounts.current_volume.data()[place] = 0.0;
    }
  }
}

// Whether the two lists of edge points hold the same points: cell, axes, weight, rate_from_solids and every
// coefficient, bit for bit.
int ComputeDifferentPointCount(
    const std::vector<EdgePointWithCoefficients>& expected,
    const std::vector<EdgePointWithCoefficients>& actual
) {
  int different_point_count = 0;
  for (std::size_t point_number = 0; point_number < expected.size(); ++point_number) {
    const DeformationRatePoint& want = expected[point_number].point;
    const DeformationRatePoint& got = actual[point_number].point;
    bool is_same = got.cell.value == want.cell.value && got.first_axis == want.first_axis
        && got.second_axis == want.second_axis && got.coefficient_count == want.coefficient_count
        && got.point_weight == want.point_weight && got.rate_from_solids == want.rate_from_solids
        && actual[point_number].coefficients.size() == expected[point_number].coefficients.size();
    for (std::size_t entry = 0; is_same && entry < expected[point_number].coefficients.size(); ++entry) {
      const FaceCoefficient& want_entry = expected[point_number].coefficients[entry];
      const FaceCoefficient& got_entry = actual[point_number].coefficients[entry];
      is_same = got_entry.face_piece_index.value == want_entry.face_piece_index.value
          && got_entry.coefficient == want_entry.coefficient;
    }
    different_point_count += is_same ? 0 : 1;
  }
  return different_point_count;
}

TEST(RatePointsShear, LiquidBlockEveryOneBlockRange_GivesTheEdgePointsOfTheWholeBuild) {
  // Each block of the liquid block n 10 alone as the range, cell_viscosity filled with 2 Pa s before the call: the
  // edge shear points of the cells of the block equal those of the build over every block, weight, rate_from_solids
  // and coefficients bit for bit. Run twice: with particles in every cell, and with every third cell emptied of its
  // particles, so that border cells take their viscosity from a touching cell.
  const std::unique_ptr<Fixture> fixture = BuildBlockFixture();
  ASSERT_NE(fixture, nullptr);
  const grid::GridTables tables = fixture->staggered_grid().tables(RunOn::kCpu);
  const auto block_place_count = static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
  for (const bool has_empty_cells : {false, true}) {
    if (has_empty_cells) {
      ApplyNoParticlesToEveryThirdLiquidCell(*fixture);
    }
    const std::optional<RatePointsSnapshot> whole = BuildSnapshot(*fixture);
    ASSERT_TRUE(whole.has_value());
    std::size_t compared_point_count = 0;
    for (std::uint32_t block = 0; block < tables.block_count; ++block) {
      ApplyCellViscosityValue(*fixture, 2.0);
      const grid::CellBlockRange range = {.first_block = block, .block_count = 1};
      const std::expected<void, ViscosityFailure> built = BuildRatePoints(fixture->inputs(range), fixture->buffers());
      ASSERT_TRUE(built.has_value()) << "block " << block;
      const RatePointsSnapshot part = ReadRatePoints(fixture->buffers());
      const std::uint32_t first_place = block * block_place_count;
      const std::uint32_t end_place = first_place + block_place_count;
      const std::vector<EdgePointWithCoefficients> expected =
          FindEdgePointsOfPlaces(tables, *whole, first_place, end_place);
      const std::vector<EdgePointWithCoefficients> actual =
          FindEdgePointsOfPlaces(tables, part, first_place, end_place);
      ASSERT_EQ(actual.size(), expected.size()) << "block " << block << " empty cells " << has_empty_cells;
      EXPECT_EQ(ComputeDifferentPointCount(expected, actual), 0)
          << "block " << block << " empty cells " << has_empty_cells;
      compared_point_count += expected.size();
    }
    EXPECT_EQ(compared_point_count, 882U) << "empty cells " << has_empty_cells;
  }
}

// The velocity of a rigid rotation of 1 rad/s about the Z axis through the origin: omega x r.
Vec3 ComputeRotationAboutZ(Vec3 position) {
  return {.x = -position.y, .y = position.x, .z = 0.0};
}

// The velocity of a rigid rotation of 1 rad/s about the axis (1, 1, 1) / sqrt(3) through the origin: omega x r.
Vec3 ComputeRotationAboutDiagonal(Vec3 position) {
  constexpr double kInverseRootThree = std::numbers::inv_sqrt3;
  return {
      .x = kInverseRootThree * (position.z - position.y),
      .y = kInverseRootThree * (position.x - position.z),
      .z = kInverseRootThree * (position.y - position.x),
  };
}

// Builds the rate points of the liquid block in air n 8 of `layout`, gives its face velocity the rigid rotation
// `rotation`, and checks that every edge shear point reads rate 0 (1e-12 1/s). Returns the edge shear points checked.
int CheckEdgePointsOfRotation(testing::SceneLayout layout, VelocityFunction rotation, const std::string& label) {
  testing::LiquidBlockInAirSettings settings;
  settings.layout = layout;
  settings.n = 8;
  const std::unique_ptr<Fixture> fixture = BuildFixture(settings);
  if (fixture == nullptr) {
    return -1;
  }
  const std::optional<RatePointsSnapshot> snapshot = BuildSnapshot(*fixture);
  const std::optional<pressure::HeldFaceValues<double>> velocity =
      BuildVelocityOfFunction(fixture->staggered_grid(), rotation);
  if (!snapshot.has_value() || !velocity.has_value()) {
    ADD_FAILURE() << label << ": the points or the velocity did not build";
    return -1;
  }
  int edge_point_count = 0;
  for (const DeformationRatePoint& point : snapshot->points) {
    if (point.kind != RatePointKind::kEdgeShear) {
      continue;
    }
    ++edge_point_count;
    EXPECT_NEAR(ComputeRateOfPoint(*snapshot, point, velocity->values), 0.0, 1e-12)
        << label << ": cell " << point.cell.value << " axes " << static_cast<int>(point.first_axis) << " "
        << static_cast<int>(point.second_axis);
  }
  return edge_point_count;
}

TEST(RatePointsShear, LiquidBlockRigidRotation_GivesEveryEdgePointTheRateZero) {
  // A rigid rotation has no deformation: every edge shear point built reads 0, on the one-size block and on the block
  // with a size change, where an edge at the liquid surface across the change has a derivative with no face pair and
  // makes no point (a point that read only the other derivative would read half of du_z/dx).
  const std::array<std::pair<testing::SceneLayout, std::string>, 2> layouts = {
      std::pair{testing::SceneLayout::kSameSize, std::string("same size")},
      std::pair{testing::SceneLayout::kSizeChange, std::string("size change")},
  };
  for (const auto& [layout, layout_name] : layouts) {
    const int about_z = CheckEdgePointsOfRotation(layout, ComputeRotationAboutZ, layout_name + " about Z");
    const int about_diagonal =
        CheckEdgePointsOfRotation(layout, ComputeRotationAboutDiagonal, layout_name + " about (1,1,1)");
    EXPECT_GT(about_z, 0) << layout_name;
    EXPECT_EQ(about_diagonal, about_z) << layout_name;
  }
}

// The edge shear points of a list of rate points as sorted keys (cell id, first axis, second axis): an owner cell that
// builds several edges of one axis pair repeats its key.
std::vector<std::array<std::uint64_t, 3>> FindEdgePointKeys(const std::vector<DeformationRatePoint>& points) {
  std::vector<std::array<std::uint64_t, 3>> keys;
  for (const DeformationRatePoint& point : points) {
    if (point.kind == RatePointKind::kEdgeShear) {
      keys.push_back({
          point.cell.value,
          static_cast<std::uint64_t>(point.first_axis),
          static_cast<std::uint64_t>(point.second_axis),
      });
    }
  }
  std::ranges::sort(keys);
  return keys;
}

// The same keys for the points of the reference.
std::vector<std::array<std::uint64_t, 3>> FindEdgePointKeys(const std::vector<RatePointReference>& points) {
  std::vector<std::array<std::uint64_t, 3>> keys;
  for (const RatePointReference& point : points) {
    if (point.kind == RatePointKind::kEdgeShear) {
      keys.push_back({
          point.cell.value,
          static_cast<std::uint64_t>(point.first_axis),
          static_cast<std::uint64_t>(point.second_axis),
      });
    }
  }
  std::ranges::sort(keys);
  return keys;
}

TEST(RatePointsShear, LiquidBlockWithASizeChange_MakesTheEdgePointsOfTheReferenceThatDropsNoPairEdges) {
  // The edge points built are those of the reference that leaves out the edges with a derivative that has no face
  // pair (BuildRatePointSetsReferenceOfScene), and fewer than the reference from geometry alone lists.
  testing::LiquidBlockInAirSettings settings;
  settings.layout = testing::SceneLayout::kSizeChange;
  settings.n = 8;
  const std::unique_ptr<Fixture> fixture = BuildFixture(settings);
  ASSERT_NE(fixture, nullptr);
  const std::optional<RatePointsSnapshot> snapshot = BuildSnapshot(*fixture);
  ASSERT_TRUE(snapshot.has_value());
  const std::unique_ptr<EdgeRuleSceneData> data = BuildEdgeRuleScene(*fixture->scene);
  const std::vector<std::array<std::uint64_t, 3>> built = FindEdgePointKeys(snapshot->points);
  const std::vector<std::array<std::uint64_t, 3>> expected =
      FindEdgePointKeys(BuildRatePointSetsReferenceOfScene(data->Scene()));
  const std::vector<std::array<std::uint64_t, 3>> from_geometry =
      FindEdgePointKeys(BuildRatePointSetsReference(data->Scene().rate_point_geometry));
  EXPECT_EQ(built, expected);
  std::cout << "liquid block n 8 size change: " << built.size() << " edge points built, " << from_geometry.size()
            << " from geometry alone\n";
  EXPECT_LT(built.size(), from_geometry.size());
}

TEST(RatePointsShear, SpinningDrivenBox_EveryEdgeFollowsTheReference) {
  // A driven box [1/4, 3/4] x [1/8, 3/8] x [1/4, 1/2] that moves and spins, in a closed grid of 8 x 4 x 8 cells of 1/8
  // m filled with liquid, slip length 1/8 m. Rule (a) takes the solid's velocity at Q: the spin makes it differ from
  // the velocity at the owner's centre or at either face.
  const contact::Box box = {
      .center = {.x = 0.5, .y = 0.25, .z = 0.375},
      .axes = kIdentity,
      .half_size = {.x = 0.25, .y = 0.125, .z = 0.125},
  };
  const contact::SolidMotion motion = {
      .linear_velocity = {.x = 0.2, .y = -0.1, .z = 0.05},
      .angular_velocity = {.x = 0.7, .y = -1.3, .z = 0.9},
  };
  contact::Solid solid = contact::ToSolid(box, motion, 1);
  solid.reports_reaction = true;
  const HandSceneSettings settings = {
      .cell_counts = {8, 4, 8},
      .cell_width = 0.125,
      .closed_sides = {.left = true, .right = true, .front = true, .back = true, .bottom = true, .top = true},
      .solids = {{.shape = solid, .slip_length = 0.125, .is_free = false}},
  };
  const auto built = BuildHandEdgeRuleScene(settings);
  ASSERT_TRUE(built.has_value());
  CheckScene((*built)->Scene(), {}, "spinning driven box");
}

TEST(RatePointsShear, ChannelScenes_EveryEdgeFollowsTheReference) {
  for (const double base_slip_length : {0.0, 0.125, std::numeric_limits<double>::infinity()}) {
    for (const double plate_slip_length : {0.0, 0.0625}) {
      testing::ShearChannelSettings settings;
      settings.n = 8;
      settings.top_speed = 1.0;
      settings.profile = [](double height) {
        return height;
      };
      settings.base_slip_length = base_slip_length;
      settings.plate_slip_length = plate_slip_length;
      CheckViscousScene(settings, "channel n 8 base slip " + std::to_string(base_slip_length));
    }
  }
}

TEST(RatePointsShear, ClosedBoxScenes_EveryEdgeFollowsTheReference) {
  CheckViscousScene(testing::ClosedBoxSettings{.n = 2, .w = 0.1}, "closed box n 2");
  CheckViscousScene(testing::ClosedBoxSettings{.n = 4, .w = 0.1}, "closed box n 4");
}

TEST(RatePointsShear, LiquidBlockScenes_EveryEdgeFollowsTheReference) {
  testing::LiquidBlockInAirSettings settings;
  settings.n = 10;
  CheckViscousScene(settings, "liquid block n 10");
  settings.n = 8;
  CheckViscousScene(settings, "liquid block n 8");
}

TEST(RatePointsShear, HandScenes_EveryEdgeFollowsTheReference) {
  const std::vector<std::string_view> scene_names = {
      "channel_n4",        "channel_n4_base_slip", "channel_n4_top_speed",
      "closed_box_n2",     "boxes_seam",           "boxes_overlap",
      "box_border",        "cylinder_cap_fixed",   "air_face",
      "air_face_tie",      "air_face_on_box",      "diagonal_liquid",
      "closed_side_layer", "fitted_box_off_plane", "air_film",
      "one_layer_open",    "block_size_change",    "floating_cube",
      "near_layer_low",    "near_layer_mid",       "cylinder_cap_free",
  };
  for (const std::string_view scene_name : scene_names) {
    const std::unique_ptr<EdgeRuleSceneData> data = BuildNamedEdgeRuleScene(scene_name);
    ASSERT_NE(data, nullptr) << scene_name;
    CheckScene(data->Scene(), {}, std::string(scene_name));
  }
}

// A fixed box [1, 2]^3 as a RandomGridBox.
RandomGridBox BuildLatticeBox() {
  return {
      .shape = {
          .center = {.x = 1.5, .y = 1.5, .z = 1.5},
          .axes = kIdentity,
          .half_size = {.x = 0.5, .y = 0.5, .z = 0.5},
      },
  };
}

TEST(RatePointsShear, RandomGrids_EveryEdgeFollowsTheReference) {
  const auto start = std::chrono::steady_clock::now();
  const grid::RandomGridsWithCheckers& built = grid::FindRandomGridsWithCheckers();
  ASSERT_GE(built.grids.size(), kCheckedGridCount);
  for (std::size_t grid_number = 0; grid_number < kCheckedGridCount; ++grid_number) {
    auto data = BuildRandomGridEdgeRuleScene(built, grid_number, BuildLatticeBox());
    ASSERT_TRUE(data.has_value()) << "grid " << grid_number;
    CheckScene((*data)->Scene(), {}, "grid " + std::to_string(grid_number));
  }
  const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
  std::cout << "random grids: " << elapsed.count() << " s\n";
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::viscosity
