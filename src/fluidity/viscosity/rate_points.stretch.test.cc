#include "fluidity/viscosity/rate_points.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <utility>
#include <vector>

#include "fluidity/base/axis.h"
#include "fluidity/base/buffer.h"
#include "fluidity/base/check_can_run_on.h"
#include "fluidity/base/memory_count.h"
#include "fluidity/base/run_memory.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/grid/touching_cells.h"
#include "fluidity/pressure/flow_imbalance.h"
#include "fluidity/pressure/geometry_snapshot.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations_steps.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/testing/held_values.h"
#include "fluidity/pressure/testing/pressure_scenes.h"
#include "fluidity/pressure/viscosity_geometry.h"
#include "fluidity/transfer/cells_from_particles.h"
#include "fluidity/transfer/transfer_arrays.h"
#include "fluidity/transfer/transfer_error.h"
#include "fluidity/viscosity/deformation_rate.h"
#include "fluidity/viscosity/testing/viscosity_scenes.h"
#include "fluidity/viscosity/viscosity_buffers.h"
#include "fluidity/viscosity/viscosity_error.h"
#include "fluidity/viscosity/viscous_solid_types.h"

namespace fluidity::viscosity {
namespace {

// clang-tidy: a test expands one branch for each EXPECT_ macro, so a loop of checks counts as complex.
// NOLINTBEGIN(readability-function-cognitive-complexity)

constexpr std::uint64_t kSeed = 15;

// The cell amounts of the tests: arrays bound to the grid, with the memory they live in. Declared first, so the memory
// is destroyed after the arrays.
struct HeldAmounts {
  std::unique_ptr<RunMemory> run_memory;
  transfer::CellsFromParticles amounts;
};

// Builds cell amounts of `ingredient_count` ingredients for `staggered_grid`, valid for `step_try`, every amount 0.
std::optional<HeldAmounts>
// clang-tidy: the ingredient count and the step try are different quantities that the call sites name.
// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
BuildHeldAmounts(const grid::StaggeredGrid& staggered_grid, std::uint32_t ingredient_count, std::uint64_t step_try) {
  const std::uint32_t room = std::max<std::uint32_t>(staggered_grid.counts().cell_blocks, 1);
  const std::size_t cell_places = std::size_t{room} * static_cast<std::size_t>(grid::kCellPlacesPerBlock);
  const std::size_t byte_count = (3 * ComputeRunMemoryPieceBytes(cell_places * sizeof(double)))
      + ComputeRunMemoryPieceBytes(cell_places * ingredient_count * sizeof(double));
  std::expected<RunMemory, BufferError> block = BuildRunMemory(RunOn::kCpu, byte_count);
  if (!block.has_value()) {
    return std::nullopt;
  }
  HeldAmounts held;
  held.run_memory = std::make_unique<RunMemory>(std::move(*block));
  std::expected<transfer::CellsFromParticles, transfer::TransferFailure> built =
      transfer::BuildCellsFromParticles(RunOn::kCpu, room, ingredient_count, *held.run_memory);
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

// Builds buffers for `staggered_grid` with room for `max_rate_point_count` rate points (kMaxRatePointsPerCell for each
// cell when negative).
std::optional<HeldBuffers>
BuildHeldBuffers(const grid::StaggeredGrid& staggered_grid, std::int64_t max_rate_point_count = -1) {
  const std::int64_t block_count = std::max<std::int64_t>(staggered_grid.counts().cell_blocks, 1);
  const std::int64_t cell_count = block_count * grid::kCellPlacesPerBlock;
  const std::int64_t point_count =
      max_rate_point_count >= 0 ? max_rate_point_count : kMaxRatePointsPerCell * cell_count;
  const ViscosityBufferSettings settings = {
      .run_on = RunOn::kCpu,
      .max_face_count = block_count * grid::kFacePlacesPerBlock,
      .max_cell_count = cell_count,
      .max_rate_point_count = point_count,
      .max_coefficient_count = point_count * kMaxFacesPerRatePoint,
      .max_material_faces = 8,
      .max_free_solids = 4,
      .max_solids = 4,
      .max_ingredients = 64,  // The most any test here gives: one ingredient for each of 64 cells.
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

// A scene with the amounts and buffers to build its rate points. Held by a unique_ptr: the inputs point into it.
struct Fixture {
  std::unique_ptr<testing::ViscousScene> scene;
  HeldAmounts held_amounts;
  HeldBuffers held_buffers;
  std::vector<double> ingredient_viscosity;
  const transfer::CellsFromParticles* amounts_pointer = nullptr;

  [[nodiscard]] const grid::StaggeredGrid& staggered_grid() const {
    return scene->pressure_scene->test_grid.grid;
  }
  [[nodiscard]] const pressure::GeometrySnapshot& geometry() const {
    return scene->pressure_scene->geometry;
  }
  [[nodiscard]] ViscosityBuffers& buffers() const {
    return *held_buffers.buffers;
  }
  [[nodiscard]] transfer::CellsFromParticles& amounts() {
    return held_amounts.amounts;
  }

  // The inputs of a call over the whole grid.
  [[nodiscard]] RatePointInputs inputs() const {
    return {
        .grid = &staggered_grid(),
        .block_range = staggered_grid().all_blocks(),
        .geometry = &geometry(),
        .cells_from_particles = std::span<const transfer::CellsFromParticles* const>(&amounts_pointer, 1),
        .ingredient_viscosity = ingredient_viscosity,
        .solids = scene->solids,
        .solid_slip_length = scene->solid_slip_length,
        .velocity_before_pressure = &scene->pressure_scene->arrays.velocity_before_pressure,
        .step_duration = scene->step_duration,
    };
  }
};

// Builds a fixture for `settings`: one ingredient of 1 Pa s, and in every cell that holds liquid (filled_volume > 0)
// a particle volume equal to the filled volume.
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
  std::optional<HeldAmounts> amounts = BuildHeldAmounts(staggered_grid, 1, fixture->geometry().step_try);
  std::optional<HeldBuffers> buffers = BuildHeldBuffers(staggered_grid);
  if (!amounts.has_value() || !buffers.has_value()) {
    ADD_FAILURE() << "the amounts or the buffers did not build";
    return nullptr;
  }
  fixture->held_amounts = std::move(*amounts);
  fixture->held_buffers = std::move(*buffers);
  fixture->ingredient_viscosity = {1.0};
  fixture->amounts_pointer = &fixture->held_amounts.amounts;
  const std::size_t cell_places = std::size_t{staggered_grid.counts().cell_blocks} * grid::kCellPlacesPerBlock;
  const pressure::CellGeometry* cell_geometries = fixture->geometry().cells->data();
  for (std::size_t place = 0; place < cell_places; ++place) {
    const double filled_volume = cell_geometries[place].filled_volume;
    fixture->amounts().mass.data()[place] = 1000.0 * filled_volume;
    fixture->amounts().rest_volume.data()[place] = filled_volume;
    fixture->amounts().current_volume.data()[place] = filled_volume;
    fixture->amounts().ingredient_volume.data()[place] = filled_volume;
  }
  return fixture;
}

// The face value of a velocity function at every face piece place of the grid, bound to the grid.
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
    const Axis axis = grid::ToAxis(face);
    double face_velocity = field.z;
    if (axis == Axis::kX) {
      face_velocity = field.x;
    } else if (axis == Axis::kY) {
      face_velocity = field.y;
    }
    velocity->values.data()[place] = face_velocity;
  }
  return velocity;
}

// The stretch points of a snapshot, in order: a build also holds the edge shear points, which these tests leave to the
// shear tests (rate_points.shear.test.cc).
std::vector<DeformationRatePoint> FindStretchPoints(const RatePointsSnapshot& snapshot) {
  std::vector<DeformationRatePoint> stretch_points;
  for (const DeformationRatePoint& point : snapshot.points) {
    if (point.kind == RatePointKind::kStretch) {
      stretch_points.push_back(point);
    }
  }
  return stretch_points;
}

// The rate of a point (1/s): the sum of coefficient x velocity over its face pieces, then rate_from_solids.
double ComputeRateOfPoint(
    const RatePointsSnapshot& snapshot,
    const DeformationRatePoint& point,
    const grid::FaceValues<double>& velocity
) {
  double rate = 0.0;
  for (std::int32_t entry = 0; entry < point.coefficient_count; ++entry) {
    const std::int32_t coefficient_index = point.first_coefficient + entry;
    const FaceCoefficient& coefficient = snapshot.coefficients[static_cast<std::size_t>(coefficient_index)];
    rate += coefficient.coefficient * velocity.data()[coefficient.face_piece_index.value];
  }
  return rate + point.rate_from_solids;
}

Vec3 ComputeTranslation(Vec3 /*position*/) {
  return {.x = 0.3, .y = -0.2, .z = 0.1};
}

// A turn of 2 rad/s about the axis through (0.5, 0.5, 0.5) along (1, 2, 2) / 3: v = omega x (position - centre).
Vec3 ComputeRotation(Vec3 position) {
  const Vec3 omega = {.x = 2.0 / 3.0, .y = 4.0 / 3.0, .z = 4.0 / 3.0};
  const Vec3 arm = {.x = position.x - 0.5, .y = position.y - 0.5, .z = position.z - 0.5};
  return {
      .x = (omega.y * arm.z) - (omega.z * arm.y),
      .y = (omega.z * arm.x) - (omega.x * arm.z),
      .z = (omega.x * arm.y) - (omega.y * arm.x),
  };
}

// Builds the rate points of a block of liquid in air and checks that a rigid motion gives every stretch point rate 0.
void CheckRigidMotionHasNoStretch(testing::SceneLayout layout, VelocityFunction velocity_function) {
  const std::unique_ptr<Fixture> fixture =
      BuildFixture(testing::LiquidBlockInAirSettings{.layout = layout, .n = 8, .solids = {}});
  ASSERT_NE(fixture, nullptr);
  const std::expected<void, ViscosityFailure> built = BuildRatePoints(fixture->inputs(), fixture->buffers());
  ASSERT_TRUE(built.has_value());
  const std::optional<pressure::HeldFaceValues<double>> velocity =
      BuildVelocityOfFunction(fixture->staggered_grid(), velocity_function);
  ASSERT_TRUE(velocity.has_value());
  const RatePointsSnapshot snapshot = ReadRatePoints(fixture->buffers());

  // The liquid is the cube [0.25, 0.75]^3 on the cell planes: 4 x 4 x 4 small cells for kSameSize; for kSizeChange
  // 32 small and 4 big cells. No cell holds a part of liquid, so every liquid cell has three stretch points.
  std::size_t liquid_cell_count = 0;
  const std::size_t cell_places =
      std::size_t{fixture->staggered_grid().counts().cell_blocks} * grid::kCellPlacesPerBlock;
  for (std::size_t place = 0; place < cell_places; ++place) {
    liquid_cell_count += fixture->geometry().cells->data()[place].filled_volume > 0.0 ? 1 : 0;
  }
  ASSERT_GT(liquid_cell_count, 0U);
  EXPECT_EQ(FindStretchPoints(snapshot).size(), 3 * liquid_cell_count);
  double largest_rate = 0.0;
  for (const DeformationRatePoint& point : FindStretchPoints(snapshot)) {
    EXPECT_EQ(point.rate_from_solids, 0.0);
    // The speed is at most 1 m/s and the cells are 0.125 m or more across: a wrong coefficient would give 10 1/s or
    // more; round-off gives about 1e-15.
    largest_rate = std::max(largest_rate, std::abs(ComputeRateOfPoint(snapshot, point, velocity->values)));
  }
  EXPECT_LT(largest_rate, 1e-12);
}

TEST(BuildRatePoints, TranslatingLiquidBlock_HasNoStretch) {
  CheckRigidMotionHasNoStretch(testing::SceneLayout::kSameSize, ComputeTranslation);
}

TEST(BuildRatePoints, TranslatingLiquidBlockAcrossASizeChange_HasNoStretch) {
  CheckRigidMotionHasNoStretch(testing::SceneLayout::kSizeChange, ComputeTranslation);
}

TEST(BuildRatePoints, RotatingLiquidBlock_HasNoStretch) {
  CheckRigidMotionHasNoStretch(testing::SceneLayout::kSameSize, ComputeRotation);
}

TEST(BuildRatePoints, RotatingLiquidBlockAcrossASizeChange_HasNoStretch) {
  CheckRigidMotionHasNoStretch(testing::SceneLayout::kSizeChange, ComputeRotation);
}

// A reproducible number in [-1, 1).
double ComputeNextSigned(std::mt19937_64& generator) {
  constexpr double kUnit = 1.0 / 9007199254740992.0;  // 2^-53.
  return (2.0 * static_cast<double>(generator() >> 11U) * kUnit) - 1.0;
}

// Checks, in every cell with an equation, that pressure's flow imbalance is minus the open volume times the sum of the
// three stretch rates (rate_from_solids included), for a velocity that is random at the connections and the velocity
// before pressure elsewhere. Gives how many cells were compared and how many of them had a flow imbalance of at least
// 1e-3 of the scale of its terms (cells where the sign matters).
struct InvariantCount {
  int compared_cell_count = 0;
  int meaningful_cell_count = 0;
};

// clang-tidy: the scale (m/s) and the seed are different quantities that the call sites name.
// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
InvariantCount CheckStretchMatchesPressure(Fixture& fixture, double velocity_scale, std::uint64_t seed) {
  InvariantCount count;
  const grid::StaggeredGrid& staggered_grid = fixture.staggered_grid();
  const std::expected<void, ViscosityFailure> built = BuildRatePoints(fixture.inputs(), fixture.buffers());
  if (!built.has_value()) {
    ADD_FAILURE() << "BuildRatePoints failed, error " << static_cast<int>(built.error().error);
    return count;
  }
  const RatePointsSnapshot snapshot = ReadRatePoints(fixture.buffers());

  // The velocity: the velocity before pressure, and a random value at every connection.
  const grid::FaceValues<double>& before_pressure = fixture.scene->pressure_scene->arrays.velocity_before_pressure;
  std::optional<pressure::HeldFaceValues<double>> velocity = pressure::BuildHeldFaceValues<double>(staggered_grid, 0.0);
  std::optional<pressure::HeldCellValues<double>> flow_imbalance =
      pressure::BuildHeldCellValues<double>(staggered_grid, 0.0);
  if (!velocity.has_value() || !flow_imbalance.has_value()) {
    ADD_FAILURE() << "the arrays did not build";
    return count;
  }
  const std::size_t face_places = std::size_t{staggered_grid.counts().cell_blocks} * grid::kFacePlacesPerBlock;
  for (std::size_t place = 0; place < face_places; ++place) {
    velocity->values.data()[place] = before_pressure.data()[place];
  }
  const pressure::EquationArrays& equation_arrays = *fixture.scene->equations.arrays;
  std::mt19937_64 generator(seed);
  for (std::uint32_t connection = 0; connection < equation_arrays.connection_count; ++connection) {
    const std::uint32_t face_place = equation_arrays.connections[connection].face_piece_index.value;
    velocity->values.data()[face_place] = velocity_scale * ComputeNextSigned(generator);
  }
  const std::expected<void, pressure::PressureFailure> imbalance_found =
      pressure::ComputeFlowImbalance(fixture.scene->equations, velocity->values, flow_imbalance->values);
  if (!imbalance_found.has_value()) {
    ADD_FAILURE() << "ComputeFlowImbalance failed";
    return count;
  }

  // The sum of the three stretch rates of each cell, and the sum of the sizes of the terms that make it.
  const std::size_t cell_places = std::size_t{staggered_grid.counts().cell_blocks} * grid::kCellPlacesPerBlock;
  std::vector<double> rate_sum(cell_places, 0.0);
  std::vector<double> term_size_sum(cell_places, 0.0);
  const grid::GridTables tables = staggered_grid.tables(RunOn::kCpu);
  for (const DeformationRatePoint& point : FindStretchPoints(snapshot)) {
    const grid::CellPlaceIndex cell = grid::FindCellPlace(tables, point.cell);
    rate_sum[cell.value] += ComputeRateOfPoint(snapshot, point, velocity->values);
    term_size_sum[cell.value] += std::abs(point.rate_from_solids);
    for (std::int32_t entry = 0; entry < point.coefficient_count; ++entry) {
      const std::int32_t coefficient_index = point.first_coefficient + entry;
      const FaceCoefficient& coefficient = snapshot.coefficients[static_cast<std::size_t>(coefficient_index)];
      term_size_sum[cell.value] +=
          std::abs(coefficient.coefficient * velocity->values.data()[coefficient.face_piece_index.value]);
    }
  }
  for (std::size_t place = 0; place < cell_places; ++place) {
    const bool has_equation = equation_arrays.equation_of_cell[place] != pressure::kNoEquation;
    if (!has_equation) {
      EXPECT_EQ(flow_imbalance->values.data()[place], 0.0) << "cell place " << place;
      continue;
    }
    const double open_volume = fixture.geometry().cells->data()[place].open_volume;
    const double expected = -open_volume * rate_sum[place];
    const double actual = flow_imbalance->values.data()[place];
    const double scale = open_volume * term_size_sum[place];
    EXPECT_NEAR(actual, expected, 1e-12 * scale) << "cell place " << place;
    ++count.compared_cell_count;
    count.meaningful_cell_count += std::abs(actual) >= 1e-3 * scale ? 1 : 0;
  }
  return count;
}

TEST(BuildRatePoints, StretchMatchesPressureWithDrivenSolid) {
  // 1 A box of liquid stretched in X and Z, its sides given at the velocity u = (x - 0.5, 0, 0.5 - z) in both arrays:
  //   the solid volume rate at the sides is area x velocity, up to 0.5 m/s.
  // 2 A sheared channel whose ends are given at a profile of 0.1 m/s x z (both arrays), so the domain box's x ends
  //   have a flow other than 0 (the plate moves along +x, along its faces, and has none).
  const std::unique_ptr<Fixture> stretched = BuildFixture(testing::PlanarExtensionSettings{.n = 8});
  ASSERT_NE(stretched, nullptr);
  const InvariantCount stretched_count = CheckStretchMatchesPressure(*stretched, 0.1, kSeed);
  EXPECT_EQ(stretched_count.compared_cell_count, 128);
  EXPECT_GT(stretched_count.meaningful_cell_count, 100);

  const std::unique_ptr<Fixture> channel = BuildFixture(
      testing::ShearChannelSettings{
          .n = 8,
          .top_speed = 0.1,
          .profile = [](double height) {
            return 0.1 * height;
          },
      }
  );
  ASSERT_NE(channel, nullptr);
  const InvariantCount channel_count = CheckStretchMatchesPressure(*channel, 0.1, kSeed + 1);
  EXPECT_EQ(channel_count.compared_cell_count, 32);
  EXPECT_GT(channel_count.meaningful_cell_count, 25);
}

TEST(BuildRatePoints, StretchAtTheDrivenSides_HoldsTheSolidFlow) {
  // In the box of the planar extension the cells at the low x side have the given face on their low side: the solid
  // volume rate there is area x u_x = w^2 (0 - 0.5), and the point's rate_from_solids is -1 x that / open_volume
  // = +0.5 / w x 1 (the sign of the low side is -1): the x point of a cell at the low x side holds +0.5/w = 4 1/s.
  const std::unique_ptr<Fixture> fixture = BuildFixture(testing::PlanarExtensionSettings{.n = 8});
  ASSERT_NE(fixture, nullptr);
  const std::expected<void, ViscosityFailure> built = BuildRatePoints(fixture->inputs(), fixture->buffers());
  ASSERT_TRUE(built.has_value());
  const RatePointsSnapshot snapshot = ReadRatePoints(fixture->buffers());
  const grid::GridTables tables = fixture->staggered_grid().tables(RunOn::kCpu);
  int low_side_point_count = 0;
  for (const DeformationRatePoint& point : FindStretchPoints(snapshot)) {
    const grid::CellPlaceIndex cell = grid::FindCellPlace(tables, point.cell);
    const Vec3 centre = grid::ComputeCellCenter(tables, cell);
    if (point.first_axis != Axis::kX || centre.x > 0.07) {
      continue;
    }
    ++low_side_point_count;
    EXPECT_NEAR(point.rate_from_solids, 4.0, 1e-12) << "cell place " << cell.value;
  }
  EXPECT_EQ(low_side_point_count, 16);
}

// The push on a fixed or driven solid sums every rate point that stores it, so a stretch point whose piece the solid
// blocks stores its coefficients R, for the report only. In the channel of 2 x 2 x 4 cells of 0.25 m (the domain box
// index 0, the base 1 below z 0, the plate 2 at z 1, both on open sides of the domain box), the z point of each top
// cell has the plate's closed piece on its high side, of area w^2 over an open volume of w^3: R = +1 / w = 4 1/m on
// V_z, and on Omega 4 x (arm.y, -arm.x, 0), the arm from the plate's origin to the piece's centre. The z point of each
// bottom cell stores the base with -4 on V_z. No other point stores a solid: the x end pieces lie on the domain box's
// closed x sides and the y side pieces on its closed y sides, which the domain box itself blocks.
TEST(BuildRatePoints, StretchPointBesideAFixedOrDrivenSolid_StoresItsCoefficients) {
  const std::unique_ptr<Fixture> fixture = BuildFixture(
      testing::ShearChannelSettings{
          .n = 4,
          .top_speed = 1.0,
          .profile = [](double height) {
            return height;
          },
      }
  );
  ASSERT_NE(fixture, nullptr);
  ASSERT_EQ(fixture->scene->solids.size(), 3U);
  const std::expected<void, ViscosityFailure> built = BuildRatePoints(fixture->inputs(), fixture->buffers());
  ASSERT_TRUE(built.has_value());
  const RatePointsSnapshot snapshot = ReadRatePoints(fixture->buffers());
  const grid::GridTables tables = fixture->staggered_grid().tables(RunOn::kCpu);
  const ViscosityArrays& arrays = fixture->buffers().arrays();
  constexpr double kCellWidth = 0.25;  // m.
  constexpr std::int32_t kBaseIndex = 1;
  constexpr std::int32_t kPlateIndex = 2;
  int top_point_count = 0;
  int bottom_point_count = 0;
  for (std::size_t point_index = 0; point_index < snapshot.points.size(); ++point_index) {
    const DeformationRatePoint& point = snapshot.points[point_index];
    if (point.kind != RatePointKind::kStretch) {
      continue;
    }
    const Vec3 centre = grid::ComputeCellCenter(tables, grid::FindCellPlace(tables, point.cell));
    const bool is_top_z_point = point.first_axis == Axis::kZ && centre.z > 1.0 - kCellWidth;
    const bool is_bottom_z_point = point.first_axis == Axis::kZ && centre.z < kCellWidth;
    const std::int32_t stored_solid = arrays.solid_index_of_point.data()[point_index];
    if (!is_top_z_point && !is_bottom_z_point) {
      EXPECT_EQ(stored_solid, -1) << "rate point " << point_index;
      continue;
    }
    top_point_count += is_top_z_point ? 1 : 0;
    bottom_point_count += is_bottom_z_point ? 1 : 0;
    const std::int32_t expected_solid = is_top_z_point ? kPlateIndex : kBaseIndex;
    ASSERT_EQ(stored_solid, expected_solid) << "rate point " << point_index;
    // The stored coefficients carry the scale sqrt(step duration x weight); the plain R is the stored over it.
    const double scale = std::sqrt(fixture->scene->step_duration * point.point_weight);
    ASSERT_GT(scale, 0.0);
    const double coefficient_on_solid = is_top_z_point ? 1.0 / kCellWidth : -1.0 / kCellWidth;
    const Vec3 piece_centre = {
        .x = centre.x,
        .y = centre.y,
        .z = centre.z + (is_top_z_point ? 0.5 : -0.5) * kCellWidth,
    };
    const Vec3 arm =
        piece_centre - fixture->scene->solids[static_cast<std::size_t>(expected_solid)].pose_at_step_start.origin;
    const std::array<double, 6> expected_coefficients = {
        0.0,
        0.0,
        coefficient_on_solid,
        coefficient_on_solid * arm.y,
        -coefficient_on_solid * arm.x,
        0.0,
    };
    for (std::size_t value = 0; value < expected_coefficients.size(); ++value) {
      const double stored = arrays.solid_point_coefficients.data()[(point_index * 6) + value];
      EXPECT_NEAR(stored / scale, expected_coefficients[value], 1e-12)
          << "rate point " << point_index << " value " << value;
    }
  }
  EXPECT_EQ(top_point_count, 4);
  EXPECT_EQ(bottom_point_count, 4);
}

TEST(BuildRatePoints, SurfaceCellWithCentreInAir_KeepsStretchPoints) {
  // A column of syrup of 4 x 4 x 8 cells of 0.025 m with the surface at 0.13 m, in the cell layer of z 0.125 to 0.15 m
  // whose centre, 0.1375 m, lies in air: those 16 cells are kAir with 0.2 of their volume liquid and hold no equation.
  const std::unique_ptr<Fixture> fixture =
      BuildFixture(testing::SyrupColumnSettings{.cell_width = 0.025, .surface_height = 0.13});
  ASSERT_NE(fixture, nullptr);
  const std::expected<void, ViscosityFailure> built = BuildRatePoints(fixture->inputs(), fixture->buffers());
  ASSERT_TRUE(built.has_value());
  const RatePointsSnapshot snapshot = ReadRatePoints(fixture->buffers());
  const pressure::EquationArrays& equation_arrays = *fixture->scene->equations.arrays;
  const grid::GridTables tables = fixture->staggered_grid().tables(RunOn::kCpu);
  const double cell_width = 0.025;

  int surface_cell_count = 0;
  int given_entry_count = 0;
  const std::size_t cell_places = std::size_t{tables.block_count} * grid::kCellPlacesPerBlock;
  for (std::size_t place = 0; place < cell_places; ++place) {
    const pressure::CellGeometry& cell_geometry = fixture->geometry().cells->data()[place];
    if (cell_geometry.content != pressure::CellContent::kAir || !(cell_geometry.filled_volume > 0.0)) {
      continue;
    }
    ++surface_cell_count;
    EXPECT_EQ(equation_arrays.equation_of_cell[place], pressure::kNoEquation) << "cell place " << place;
    EXPECT_EQ(snapshot.cell_viscosity[place], 1.0);
    const grid::CellId cell_id =
        grid::ToCellId(tables, grid::CellPlaceIndex{.value = static_cast<std::uint32_t>(place)});
    int point_count = 0;
    for (const DeformationRatePoint& point : FindStretchPoints(snapshot)) {
      if (point.cell.value != cell_id.value) {
        continue;
      }
      ++point_count;
      EXPECT_NEAR(point.point_weight, 2.0 * 1.0 * cell_geometry.filled_volume, 1e-15);
      // A point on a closed side of the domain box has one coefficient, the others two.
      EXPECT_GE(point.coefficient_count, 1);
      EXPECT_LE(point.coefficient_count, 2);
      EXPECT_EQ(point.rate_from_solids, 0.0);
      for (std::int32_t entry = 0; entry < point.coefficient_count; ++entry) {
        const std::int32_t coefficient_index = point.first_coefficient + entry;
        const FaceCoefficient& coefficient = snapshot.coefficients[static_cast<std::size_t>(coefficient_index)];
        // The side's piece is open over the whole side: area w^2 over the open volume w^3 is 1/w. This fixture gives no
        // face inertia, so a piece whose ends are not liquid to liquid or to air (a side toward another cell with its
        // centre in air, which has no equation) has none: it is given, its stored coefficient 0 and its value goes to
        // rate_from_solids (velocity 0 here).
        const bool is_given = coefficient.coefficient == 0.0;
        if (!is_given) {
          EXPECT_NEAR(std::abs(coefficient.coefficient), 1.0 / cell_width, 1e-9);
        }
        given_entry_count += is_given ? 1 : 0;
      }
    }
    EXPECT_EQ(point_count, 3) << "cell place " << place;
  }
  // 4 x 4 cells of the layer z 0.125 to 0.15 m, and 3 points in each of the 6 layers of cells that hold liquid.
  EXPECT_EQ(surface_cell_count, 16);
  EXPECT_EQ(FindStretchPoints(snapshot).size(), 3U * 4 * 4 * 6);
  EXPECT_GT(given_entry_count, 0);
}

TEST(BuildRatePoints, SlipLengthWrongSize_IsBadInput) {
  const std::unique_ptr<Fixture> fixture = BuildFixture(testing::ClosedBoxSettings{});
  ASSERT_NE(fixture, nullptr);
  ASSERT_EQ(fixture->scene->solids.size(), 1U);
  const std::array<double, 2> two_lengths = {0.0, 0.0};
  RatePointInputs inputs = fixture->inputs();
  inputs.solid_slip_length = two_lengths;
  const std::expected<void, ViscosityFailure> built = BuildRatePoints(inputs, fixture->buffers());
  ASSERT_FALSE(built.has_value());
  EXPECT_EQ(built.error().error, ViscosityError::kBadInput);
  EXPECT_EQ(fixture->buffers().rate_point_step_try(), 0U);
  EXPECT_EQ(fixture->buffers().rate_point_count(), 0);
}

TEST(BuildRatePoints, SlipLengthNegative_IsBadInput) {
  const std::unique_ptr<Fixture> fixture = BuildFixture(testing::ClosedBoxSettings{});
  ASSERT_NE(fixture, nullptr);
  const std::array<double, 1> negative_length = {-1.0};
  RatePointInputs inputs = fixture->inputs();
  inputs.solid_slip_length = negative_length;
  const std::expected<void, ViscosityFailure> built = BuildRatePoints(inputs, fixture->buffers());
  ASSERT_FALSE(built.has_value());
  EXPECT_EQ(built.error().error, ViscosityError::kBadInput);
}

TEST(BuildRatePoints, SlipLengthNaN_IsBadInput) {
  const std::unique_ptr<Fixture> fixture = BuildFixture(testing::ClosedBoxSettings{});
  ASSERT_NE(fixture, nullptr);
  const std::array<double, 1> nan_length = {std::numeric_limits<double>::quiet_NaN()};
  RatePointInputs inputs = fixture->inputs();
  inputs.solid_slip_length = nan_length;
  const std::expected<void, ViscosityFailure> built = BuildRatePoints(inputs, fixture->buffers());
  ASSERT_FALSE(built.has_value());
  EXPECT_EQ(built.error().error, ViscosityError::kBadInput);
}

TEST(BuildRatePoints, SlipLengthFreeSlipOrEmpty_IsAccepted) {
  const std::unique_ptr<Fixture> fixture = BuildFixture(testing::ClosedBoxSettings{});
  ASSERT_NE(fixture, nullptr);
  const std::array<double, 1> free_slip = {std::numeric_limits<double>::infinity()};
  RatePointInputs inputs = fixture->inputs();
  inputs.solid_slip_length = free_slip;
  EXPECT_TRUE(BuildRatePoints(inputs, fixture->buffers()).has_value());
  inputs.solid_slip_length = {};
  EXPECT_TRUE(BuildRatePoints(inputs, fixture->buffers()).has_value());
}

// A near material face at `face_place` of blocking set `material_set`: 1 kg, 0.5 m/s, no blocking face.
ViscousMaterialFace BuildMaterialFace(std::uint32_t face_place, std::uint32_t material_set) {
  return {
      .face_piece_index = {.value = face_place},
      .material_set = material_set,
      .face_mass = 1.0,
      .velocity_before_pressure = 0.5,
      .blocking_face_index = kNoBlockingFace,
  };
}

// A free solid of 2 kg whose shape is the solid at `solid_entry`.
FreeSolidForViscousSolve BuildFreeSolid(std::uint32_t solid_entry) {
  return {
      .mass = 2.0,
      .inertia_at_start = {.xx = 0.1, .xy = 0, .xz = 0, .yx = 0, .yy = 0.1, .yz = 0, .zx = 0, .zy = 0, .zz = 0.1},
      .origin_at_start = {.x = 0.5, .y = 0.5, .z = 0.5},
      .solid_entry = solid_entry,
  };
}

// Builds the rate points of `fixture` for `inputs` and gives the failure of the call: kBadInput's magnitude is the
// offending number the failure carries. Expects the call to fail.
ViscosityFailure FindBuildFailure(const Fixture& fixture, const RatePointInputs& inputs) {
  const std::expected<void, ViscosityFailure> built = BuildRatePoints(inputs, fixture.buffers());
  EXPECT_FALSE(built.has_value());
  return built.has_value() ? ViscosityFailure{} : built.error();
}

// Builds the rate points of `fixture` for `inputs` and gives the error of the call, kNone when it succeeds.
ViscosityError FindBuildError(const Fixture& fixture, const RatePointInputs& inputs) {
  const std::expected<void, ViscosityFailure> built = BuildRatePoints(inputs, fixture.buffers());
  return built.has_value() ? ViscosityError::kNone : built.error().error;
}

TEST(BuildRatePoints, MaterialFacesOutOfOrder_IsBadInput) {
  const std::unique_ptr<Fixture> fixture = BuildFixture(testing::ClosedBoxSettings{});
  ASSERT_NE(fixture, nullptr);
  RatePointInputs inputs = fixture->inputs();
  // Ascending by face place, then by set: accepted.
  const std::array<ViscousMaterialFace, 3> ascending = {
      BuildMaterialFace(5, 0),
      BuildMaterialFace(5, 1),
      BuildMaterialFace(9, 0),
  };
  inputs.material_faces = ascending;
  EXPECT_EQ(FindBuildError(*fixture, inputs), ViscosityError::kNone);
  // A smaller face place after a larger one.
  const std::array<ViscousMaterialFace, 2> by_face_descending = {BuildMaterialFace(9, 0), BuildMaterialFace(5, 0)};
  inputs.material_faces = by_face_descending;
  std::expected<void, ViscosityFailure> built = BuildRatePoints(inputs, fixture->buffers());
  ASSERT_FALSE(built.has_value());
  EXPECT_EQ(built.error().error, ViscosityError::kBadInput);
  EXPECT_EQ(built.error().face_piece_index.value, 5U);
  EXPECT_EQ(built.error().magnitude, 5.0);
  EXPECT_EQ(fixture->buffers().rate_point_step_try(), 0U);
  EXPECT_EQ(fixture->buffers().rate_point_count(), 0);
  // The same face with a smaller set after a larger one.
  const std::array<ViscousMaterialFace, 2> by_set_descending = {BuildMaterialFace(5, 1), BuildMaterialFace(5, 0)};
  inputs.material_faces = by_set_descending;
  EXPECT_EQ(FindBuildError(*fixture, inputs), ViscosityError::kBadInput);
  // A repeated key.
  const std::array<ViscousMaterialFace, 2> repeated = {BuildMaterialFace(5, 1), BuildMaterialFace(5, 1)};
  inputs.material_faces = repeated;
  EXPECT_EQ(FindBuildError(*fixture, inputs), ViscosityError::kBadInput);
}

TEST(BuildRatePoints, MaterialFaceOfBadValue_IsBadInput) {
  const std::unique_ptr<Fixture> fixture = BuildFixture(testing::ClosedBoxSettings{});
  ASSERT_NE(fixture, nullptr);
  const std::uint32_t face_place_count =
      fixture->staggered_grid().counts().cell_blocks * static_cast<std::uint32_t>(grid::kFacePlacesPerBlock);
  const double not_a_number = std::numeric_limits<double>::quiet_NaN();
  std::array<ViscousMaterialFace, 1> one_face = {BuildMaterialFace(7, 0)};
  RatePointInputs inputs = fixture->inputs();
  inputs.material_faces = one_face;
  ASSERT_EQ(FindBuildError(*fixture, inputs), ViscosityError::kNone);

  one_face[0] = BuildMaterialFace(face_place_count, 0);  // A face place that the grid does not have.
  std::expected<void, ViscosityFailure> built = BuildRatePoints(inputs, fixture->buffers());
  ASSERT_FALSE(built.has_value());
  EXPECT_EQ(built.error().error, ViscosityError::kBadInput);
  EXPECT_EQ(built.error().magnitude, static_cast<double>(face_place_count));

  one_face[0] = BuildMaterialFace(7, 0);
  one_face[0].face_mass = 0.0;
  EXPECT_EQ(FindBuildError(*fixture, inputs), ViscosityError::kBadInput);
  one_face[0].face_mass = not_a_number;
  EXPECT_EQ(FindBuildError(*fixture, inputs), ViscosityError::kBadInput);
  one_face[0].face_mass = 1.0;
  one_face[0].velocity_before_pressure = std::numeric_limits<double>::infinity();
  EXPECT_EQ(FindBuildError(*fixture, inputs), ViscosityError::kBadInput);
  // A blocking near face needs a blocked area above 0 and a finite coverage, the values its stretch points read; a
  // near face with no blocking face reads neither.
  one_face[0] = BuildMaterialFace(7, 0);
  one_face[0].blocked_area = not_a_number;
  EXPECT_EQ(FindBuildError(*fixture, inputs), ViscosityError::kNone);
  one_face[0].blocking_face_index = 0;
  built = BuildRatePoints(inputs, fixture->buffers());
  ASSERT_FALSE(built.has_value());
  EXPECT_EQ(built.error().error, ViscosityError::kBadInput);
  EXPECT_TRUE(std::isnan(built.error().magnitude));
  one_face[0].blocked_area = 0.0;
  EXPECT_EQ(FindBuildError(*fixture, inputs), ViscosityError::kBadInput);
  one_face[0].blocked_area = 1e-4;
  EXPECT_EQ(FindBuildError(*fixture, inputs), ViscosityError::kNone);
  one_face[0].coverage_volume_rate = std::numeric_limits<double>::infinity();
  EXPECT_EQ(FindBuildError(*fixture, inputs), ViscosityError::kBadInput);
  one_face[0].coverage_volume_rate = 0.0;
  // A blocking face index that no list of one entry holds (the list has entry 0 only).
  one_face[0].blocking_face_index = 1;
  built = BuildRatePoints(inputs, fixture->buffers());
  ASSERT_FALSE(built.has_value());
  EXPECT_EQ(built.error().error, ViscosityError::kBadInput);
  EXPECT_EQ(built.error().magnitude, 1.0);
}

TEST(BuildRatePoints, FreeSolidMotionWrongSize_IsBadInput) {
  const std::unique_ptr<Fixture> fixture = BuildFixture(testing::ClosedBoxSettings{});
  ASSERT_NE(fixture, nullptr);
  ASSERT_EQ(fixture->scene->solids.size(), 1U);
  const std::array<FreeSolidForViscousSolve, 1> free_solids = {BuildFreeSolid(0)};
  std::array<double, 7> motion = {0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  RatePointInputs inputs = fixture->inputs();
  inputs.free_solids = free_solids;
  inputs.free_solid_motion_before_pressure = std::span<const double>(motion).first(6);
  EXPECT_EQ(FindBuildError(*fixture, inputs), ViscosityError::kNone);
  // The failure's magnitude is the size of the motion that was given.
  inputs.free_solid_motion_before_pressure = std::span<const double>(motion).first(5);
  ViscosityFailure failure = FindBuildFailure(*fixture, inputs);
  EXPECT_EQ(failure.error, ViscosityError::kBadInput);
  EXPECT_EQ(failure.magnitude, 5.0);
  inputs.free_solid_motion_before_pressure = motion;
  failure = FindBuildFailure(*fixture, inputs);
  EXPECT_EQ(failure.error, ViscosityError::kBadInput);
  EXPECT_EQ(failure.magnitude, 7.0);
  inputs.free_solid_motion_before_pressure = {};
  failure = FindBuildFailure(*fixture, inputs);
  EXPECT_EQ(failure.error, ViscosityError::kBadInput);
  EXPECT_EQ(failure.magnitude, 0.0);
  // Motion without a free solid.
  inputs.free_solids = {};
  inputs.free_solid_motion_before_pressure = std::span<const double>(motion).first(6);
  failure = FindBuildFailure(*fixture, inputs);
  EXPECT_EQ(failure.error, ViscosityError::kBadInput);
  EXPECT_EQ(failure.magnitude, 6.0);
  // A motion that is not finite: the magnitude is that value.
  inputs.free_solids = free_solids;
  motion[3] = std::numeric_limits<double>::infinity();
  failure = FindBuildFailure(*fixture, inputs);
  EXPECT_EQ(failure.error, ViscosityError::kBadInput);
  EXPECT_EQ(failure.magnitude, std::numeric_limits<double>::infinity());
  EXPECT_EQ(fixture->buffers().rate_point_step_try(), 0U);
}

// A second solid for the scene: a small box after the scene's domain box (entry 0), so a free solid at entry 1 has a
// position in `free_solids` (0) and a solid_entry (1) that differ.
contact::Solid BuildSmallBoxAfter(const contact::Solid& domain_box) {
  contact::Solid small_box = domain_box;
  small_box.shape = contact::SolidShape::kBox;
  small_box.solid_id = domain_box.solid_id + 1;
  small_box.half_size = {.x = 0.05, .y = 0.05, .z = 0.05};
  small_box.closed = {};
  return small_box;
}

// The slip length of each solid is read at its own entry: with the free solid at entry 1, a slip length at entry 0 is
// allowed and one at entry 1 is not.
TEST(BuildRatePoints, FreeSolidSlipLengthNonzero_IsBadInput) {
  const std::unique_ptr<Fixture> fixture = BuildFixture(testing::ClosedBoxSettings{});
  ASSERT_NE(fixture, nullptr);
  ASSERT_EQ(fixture->scene->solids.size(), 1U);
  const std::array<contact::Solid, 2> solids = {
      fixture->scene->solids[0],
      BuildSmallBoxAfter(fixture->scene->solids[0]),
  };
  const std::array<FreeSolidForViscousSolve, 1> free_solids = {BuildFreeSolid(1)};
  const std::array<double, 6> still = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  RatePointInputs inputs = fixture->inputs();
  inputs.solids = solids;
  inputs.free_solids = free_solids;
  inputs.free_solid_motion_before_pressure = still;
  // The domain box may slip; the free solid at entry 1 sticks: accepted. None given at all is accepted too.
  const std::array<double, 2> box_slips = {0.01, 0.0};
  inputs.solid_slip_length = box_slips;
  EXPECT_EQ(FindBuildError(*fixture, inputs), ViscosityError::kNone);
  inputs.solid_slip_length = {};
  EXPECT_EQ(FindBuildError(*fixture, inputs), ViscosityError::kNone);
  // The free solid at entry 1 slips, the domain box sticks.
  const std::array<double, 2> free_solid_slips = {0.0, 0.01};
  inputs.solid_slip_length = free_solid_slips;
  const std::expected<void, ViscosityFailure> built = BuildRatePoints(inputs, fixture->buffers());
  ASSERT_FALSE(built.has_value());
  EXPECT_EQ(built.error().error, ViscosityError::kBadInput);
  EXPECT_EQ(built.error().magnitude, 0.01);
  EXPECT_EQ(fixture->buffers().rate_point_step_try(), 0U);
  const std::array<double, 2> free_solid_slips_freely = {0.0, std::numeric_limits<double>::infinity()};
  inputs.solid_slip_length = free_solid_slips_freely;
  EXPECT_EQ(FindBuildError(*fixture, inputs), ViscosityError::kBadInput);
}

TEST(BuildRatePoints, FreeSolidOfBadValues_IsBadInput) {
  const std::unique_ptr<Fixture> fixture = BuildFixture(testing::ClosedBoxSettings{});
  ASSERT_NE(fixture, nullptr);
  ASSERT_EQ(fixture->scene->solids.size(), 1U);
  const std::array<double, 6> still = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  RatePointInputs inputs = fixture->inputs();
  inputs.free_solid_motion_before_pressure = still;
  // A solid_entry that is no solid.
  // The failure's magnitude is the solid_entry.
  const std::array<FreeSolidForViscousSolve, 1> beyond_solids = {BuildFreeSolid(5)};
  inputs.free_solids = beyond_solids;
  ViscosityFailure failure = FindBuildFailure(*fixture, inputs);
  EXPECT_EQ(failure.error, ViscosityError::kBadInput);
  EXPECT_EQ(failure.magnitude, 5.0);
  // A mass that is not above 0: the magnitude is the mass.
  std::array<FreeSolidForViscousSolve, 1> massless = {BuildFreeSolid(0)};
  massless[0].mass = -2.0;
  inputs.free_solids = massless;
  failure = FindBuildFailure(*fixture, inputs);
  EXPECT_EQ(failure.error, ViscosityError::kBadInput);
  EXPECT_EQ(failure.magnitude, -2.0);
  // The same solid with a valid mass is accepted.
  const std::array<FreeSolidForViscousSolve, 1> valid = {BuildFreeSolid(0)};
  inputs.free_solids = valid;
  EXPECT_EQ(FindBuildError(*fixture, inputs), ViscosityError::kNone);
}

TEST(BuildRatePoints, TwoFreeSolidsOfOneSolidEntry_IsBadInput) {
  const std::unique_ptr<Fixture> fixture = BuildFixture(testing::ClosedBoxSettings{});
  ASSERT_NE(fixture, nullptr);
  const std::array<contact::Solid, 2> solids = {
      fixture->scene->solids[0],
      BuildSmallBoxAfter(fixture->scene->solids[0]),
  };
  const std::array<double, 12> still{};
  RatePointInputs inputs = fixture->inputs();
  inputs.solids = solids;
  inputs.solid_slip_length = {};
  inputs.free_solid_motion_before_pressure = still;
  // Entries 0 and 1 are accepted; entries 1 and 1 are kBadInput.
  const std::array<FreeSolidForViscousSolve, 2> distinct = {BuildFreeSolid(0), BuildFreeSolid(1)};
  inputs.free_solids = distinct;
  EXPECT_EQ(FindBuildError(*fixture, inputs), ViscosityError::kNone);
  const std::array<FreeSolidForViscousSolve, 2> repeated = {BuildFreeSolid(1), BuildFreeSolid(1)};
  inputs.free_solids = repeated;
  const std::expected<void, ViscosityFailure> built = BuildRatePoints(inputs, fixture->buffers());
  ASSERT_FALSE(built.has_value());
  EXPECT_EQ(built.error().error, ViscosityError::kBadInput);
  EXPECT_EQ(built.error().magnitude, 1.0);
  EXPECT_EQ(fixture->buffers().rate_point_step_try(), 0U);
}

// The records are stored beside the rate points: the buffers count them, hold the words of each material face (face
// place and material set, then the bits of the face mass) and its velocity before pressure, and each free solid's 6 x 6
// mass block, motion before pressure and solid entry.
TEST(BuildRatePoints, ValidSolidRecords_AreStoredBesideTheRatePoints) {
  const std::unique_ptr<Fixture> fixture = BuildFixture(testing::ClosedBoxSettings{});
  ASSERT_NE(fixture, nullptr);
  ASSERT_EQ(fixture->scene->solids.size(), 1U);
  const std::array<contact::Solid, 2> solids = {
      fixture->scene->solids[0],
      BuildSmallBoxAfter(fixture->scene->solids[0]),
  };
  std::array<ViscousMaterialFace, 2> material_faces = {BuildMaterialFace(5, 0), BuildMaterialFace(9, 2)};
  material_faces[1].velocity_before_pressure = -0.25;
  const std::array<FreeSolidForViscousSolve, 1> free_solids = {BuildFreeSolid(1)};
  const std::array<double, 6> motion = {0.1, 0.2, 0.3, 0.4, 0.5, 0.6};
  RatePointInputs inputs = fixture->inputs();
  inputs.solids = solids;
  inputs.solid_slip_length = {};
  inputs.material_faces = material_faces;
  inputs.free_solids = free_solids;
  inputs.free_solid_motion_before_pressure = motion;
  ASSERT_TRUE(BuildRatePoints(inputs, fixture->buffers()).has_value());
  EXPECT_EQ(fixture->buffers().material_face_count(), 2);
  EXPECT_EQ(fixture->buffers().free_solid_count(), 1);
  const ViscosityArrays& arrays = fixture->buffers().arrays();
  EXPECT_EQ(arrays.material_face_words.data()[0].first_word, std::uint64_t{5});
  EXPECT_EQ(arrays.material_face_words.data()[1].first_word, std::uint64_t{9} | (std::uint64_t{2} << 32U));
  EXPECT_EQ(std::bit_cast<double>(arrays.material_face_words.data()[1].second_word), 1.0);
  // The mass block of the free solid: its mass of 2 kg on the first three diagonal places, its inertia 0.1 on the rest.
  const double* block = arrays.free_solid_blocks.data();
  EXPECT_EQ(block[0], 2.0);
  EXPECT_EQ(block[(6 * 2) + 2], 2.0);
  EXPECT_EQ(block[(6 * 3) + 3], 0.1);
  EXPECT_EQ(block[(6 * 5) + 5], 0.1);
  EXPECT_EQ(block[1], 0.0);
  // The values before pressure, and the free solid's entry (its index in the solids, not its position in the list).
  EXPECT_EQ(arrays.material_face_velocity_before_pressure.data()[0], 0.5);
  EXPECT_EQ(arrays.material_face_velocity_before_pressure.data()[1], -0.25);
  for (std::size_t value = 0; value < motion.size(); ++value) {
    EXPECT_EQ(arrays.free_solid_motion_before_pressure.data()[value], motion[value]);
  }
  EXPECT_EQ(arrays.free_solid_entries.data()[0], 1);
  // A call with none clears the counts.
  ASSERT_TRUE(BuildRatePoints(fixture->inputs(), fixture->buffers()).has_value());
  EXPECT_EQ(fixture->buffers().material_face_count(), 0);
  EXPECT_EQ(fixture->buffers().free_solid_count(), 0);
}

TEST(BuildRatePoints, StaleGeometry_IsWrongStageOrder) {
  const std::unique_ptr<Fixture> fixture = BuildFixture(testing::ClosedBoxSettings{});
  ASSERT_NE(fixture, nullptr);
  ASSERT_TRUE(BuildRatePoints(fixture->inputs(), fixture->buffers()).has_value());
  const std::uint64_t step_try = fixture->geometry().step_try;
  EXPECT_EQ(fixture->buffers().rate_point_step_try(), step_try);
  // 3 stretch points in each of the 64 cells and the edge shear points of the 3 x 4 x 5 x 5 edges of the box.
  EXPECT_EQ(fixture->buffers().rate_point_count(), (3 * 64) + (3 * 4 * 5 * 5));

  // Mark 0: the geometry was never written, or a writer failed.
  pressure::GeometrySnapshot unmarked = fixture->geometry();
  unmarked.step_try = 0;
  RatePointInputs inputs = fixture->inputs();
  inputs.geometry = &unmarked;
  std::expected<void, ViscosityFailure> built = BuildRatePoints(inputs, fixture->buffers());
  ASSERT_FALSE(built.has_value());
  EXPECT_EQ(built.error().error, ViscosityError::kWrongStageOrder);
  // An input that fails a check still clears the mark and the counts (the call before it had set them).
  EXPECT_EQ(fixture->buffers().rate_point_step_try(), 0U);
  EXPECT_EQ(fixture->buffers().rate_point_count(), 0);
  EXPECT_EQ(fixture->buffers().rate_coefficient_count(), 0);
  EXPECT_TRUE(ReadRatePoints(fixture->buffers()).points.empty());

  // Another try: the arrays carry the mark of the try that wrote them.
  pressure::GeometrySnapshot another_try = fixture->geometry();
  another_try.step_try = step_try + 1;
  inputs.geometry = &another_try;
  built = BuildRatePoints(inputs, fixture->buffers());
  ASSERT_FALSE(built.has_value());
  EXPECT_EQ(built.error().error, ViscosityError::kWrongStageOrder);

  // Cell amounts of another try, and of mark 0.
  fixture->amounts().step_try = step_try + 1;
  built = BuildRatePoints(fixture->inputs(), fixture->buffers());
  ASSERT_FALSE(built.has_value());
  EXPECT_EQ(built.error().error, ViscosityError::kWrongStageOrder);
  fixture->amounts().step_try = 0;
  built = BuildRatePoints(fixture->inputs(), fixture->buffers());
  ASSERT_FALSE(built.has_value());
  EXPECT_EQ(built.error().error, ViscosityError::kWrongStageOrder);
}

TEST(BuildRatePoints, InputsOfAnotherGridVersionOrNull_AreRejected) {
  const std::unique_ptr<Fixture> fixture = BuildFixture(testing::ClosedBoxSettings{});
  ASSERT_NE(fixture, nullptr);
  fixture->amounts().grid_version = {.value = fixture->staggered_grid().version().value + 1};
  std::expected<void, ViscosityFailure> built = BuildRatePoints(fixture->inputs(), fixture->buffers());
  ASSERT_FALSE(built.has_value());
  EXPECT_EQ(built.error().error, ViscosityError::kWrongGridVersion);
  fixture->amounts().grid_version = fixture->staggered_grid().version();

  pressure::GeometrySnapshot no_eighths = fixture->geometry();
  no_eighths.cell_eighths = nullptr;
  RatePointInputs inputs = fixture->inputs();
  inputs.geometry = &no_eighths;
  built = BuildRatePoints(inputs, fixture->buffers());
  ASSERT_FALSE(built.has_value());
  EXPECT_EQ(built.error().error, ViscosityError::kBadInput);

  // A list of two entries is the liquid set and another: only one set is passed.
  const std::array<const transfer::CellsFromParticles*, 2> two_sets = {
      fixture->amounts_pointer,
      fixture->amounts_pointer,
  };
  inputs = fixture->inputs();
  inputs.cells_from_particles = two_sets;
  built = BuildRatePoints(inputs, fixture->buffers());
  ASSERT_FALSE(built.has_value());
  EXPECT_EQ(built.error().error, ViscosityError::kBadInput);
}

TEST(BuildRatePoints, VelocityBeforePressureNull_IsBadInput) {
  const std::unique_ptr<Fixture> fixture = BuildFixture(testing::ClosedBoxSettings{});
  ASSERT_NE(fixture, nullptr);
  ASSERT_TRUE(BuildRatePoints(fixture->inputs(), fixture->buffers()).has_value());
  RatePointInputs inputs = fixture->inputs();
  inputs.velocity_before_pressure = nullptr;
  const std::expected<void, ViscosityFailure> built = BuildRatePoints(inputs, fixture->buffers());
  ASSERT_FALSE(built.has_value());
  EXPECT_EQ(built.error().error, ViscosityError::kBadInput);
  EXPECT_EQ(fixture->buffers().rate_point_step_try(), 0U);
  EXPECT_EQ(fixture->buffers().rate_point_count(), 0);
}

TEST(BuildRatePoints, VelocityBeforePressureOrFaceInertiaOfNoGrid_IsWrongGridVersion) {
  const std::unique_ptr<Fixture> fixture = BuildFixture(testing::ClosedBoxSettings{});
  ASSERT_NE(fixture, nullptr);
  // An empty face array is bound to no grid (version 0), on the CPU.
  const grid::FaceValues<double> unbound;
  RatePointInputs inputs = fixture->inputs();
  inputs.velocity_before_pressure = &unbound;
  std::expected<void, ViscosityFailure> built = BuildRatePoints(inputs, fixture->buffers());
  ASSERT_FALSE(built.has_value());
  EXPECT_EQ(built.error().error, ViscosityError::kWrongGridVersion);
  EXPECT_EQ(fixture->buffers().rate_point_step_try(), 0U);

  inputs = fixture->inputs();
  inputs.face_inertia = &unbound;
  built = BuildRatePoints(inputs, fixture->buffers());
  ASSERT_FALSE(built.has_value());
  EXPECT_EQ(built.error().error, ViscosityError::kWrongGridVersion);
}

TEST(BuildRatePoints, VelocityBeforePressureOnTheGpu_IsRunOnCallFailed) {
  if (!CheckCanRunOn(RunOn::kGpu).has_value()) {
    GTEST_SKIP() << "this machine has no usable GPU, so no GPU array can be built";
  }
  const std::unique_ptr<Fixture> fixture = BuildFixture(testing::ClosedBoxSettings{});
  ASSERT_NE(fixture, nullptr);
  const std::uint32_t block_count = fixture->staggered_grid().counts().cell_blocks;
  std::expected<RunMemory, BufferError> memory = BuildRunMemory(
      RunOn::kGpu,
      ComputeRunMemoryPieceBytes(std::size_t{block_count} * grid::kFacePlacesPerBlock * sizeof(double))
  );
  ASSERT_TRUE(memory.has_value());
  std::expected<grid::FaceValues<double>, grid::GridFailure> on_gpu =
      grid::BuildFaceValues<double>(RunOn::kGpu, block_count, *memory);
  ASSERT_TRUE(on_gpu.has_value());
  ASSERT_TRUE(grid::ApplyGridVersion(*on_gpu, fixture->staggered_grid()).has_value());
  RatePointInputs inputs = fixture->inputs();
  inputs.velocity_before_pressure = &*on_gpu;
  const std::expected<void, ViscosityFailure> built = BuildRatePoints(inputs, fixture->buffers());
  ASSERT_FALSE(built.has_value());
  EXPECT_EQ(built.error().error, ViscosityError::kRunOnCallFailed);
}

TEST(BuildRatePoints, FewerPointsThanCells_IsBuffersTooSmall) {
  const std::unique_ptr<Fixture> fixture = BuildFixture(testing::ClosedBoxSettings{});
  ASSERT_NE(fixture, nullptr);
  const std::optional<HeldBuffers> small = BuildHeldBuffers(fixture->staggered_grid(), 3 * 64 - 1);
  ASSERT_TRUE(small.has_value());
  ASSERT_NE(small->buffers, nullptr);
  const std::expected<void, ViscosityFailure> built = BuildRatePoints(fixture->inputs(), *small->buffers);
  ASSERT_FALSE(built.has_value());
  EXPECT_EQ(built.error().error, ViscosityError::kBuffersTooSmall);
  // The points needed at the first cell that does not fit: the points of the cells before it and its own, from a build
  // with room. A cell's points are one run of the snapshot (3 stretch points then its edge shear points).
  ASSERT_TRUE(BuildRatePoints(fixture->inputs(), fixture->buffers()).has_value());
  const RatePointsSnapshot full = ReadRatePoints(fixture->buffers());
  constexpr std::size_t kRoom = (3 * 64) - 1;
  std::size_t points_needed = 0;
  for (std::size_t point = 0; point < full.points.size() && points_needed <= kRoom;) {
    std::size_t run_end = point;
    while (run_end < full.points.size() && full.points[run_end].cell.value == full.points[point].cell.value) {
      ++run_end;
    }
    points_needed += run_end - point;
    point = run_end;
  }
  ASSERT_GT(points_needed, kRoom);
  EXPECT_EQ(built.error().magnitude, static_cast<double>(points_needed));
  EXPECT_EQ(built.error().limit, 3.0 * 64 - 1);
  EXPECT_EQ(small->buffers->rate_point_step_try(), 0U);
  EXPECT_EQ(small->buffers->rate_point_count(), 0);
}

TEST(BuildRatePoints, TwoLiquidsAndAGasSet_GiveTheVolumeMixture) {
  // Material sets: syrup (10 Pa s, 1400 kg/m3) and water (1e-3 Pa s, 1000 kg/m3) are the two ingredients of the one
  // liquid set; a gas marker set sits beside it and is not passed. In a closed box of 4 x 4 x 4 cells each cell holds a
  // syrup share of (place mod 5) / 4 of its current volume. The viscosity of a cell is the volume-weighted mean of the
  // two. A mean by mass, with the masses of the cells (which the arrays hold), would differ: this test gives each cell
  // a mass that is not its volume share.
  const std::unique_ptr<Fixture> fixture = BuildFixture(testing::ClosedBoxSettings{});
  ASSERT_NE(fixture, nullptr);
  const grid::StaggeredGrid& staggered_grid = fixture->staggered_grid();
  std::optional<HeldAmounts> liquid = BuildHeldAmounts(staggered_grid, 2, fixture->geometry().step_try);
  std::optional<HeldAmounts> gas = BuildHeldAmounts(staggered_grid, 2, fixture->geometry().step_try);
  ASSERT_TRUE(liquid.has_value());
  ASSERT_TRUE(gas.has_value());
  const std::array<double, 2> ingredient_viscosity = {10.0, 1e-3};
  constexpr double kCellVolume = 1e-6;  // m3, cells of 0.01 m.
  std::vector<double> expected_viscosity(64, 0.0);
  for (std::size_t place = 0; place < 64; ++place) {
    const double syrup_share = static_cast<double>(place % 5) / 4.0;
    const double syrup_volume = syrup_share * kCellVolume;
    const double water_volume = (1.0 - syrup_share) * kCellVolume;
    liquid->amounts.current_volume.data()[place] = kCellVolume;
    liquid->amounts.rest_volume.data()[place] = kCellVolume;
    liquid->amounts.ingredient_volume.data()[2 * place] = syrup_volume;
    liquid->amounts.ingredient_volume.data()[(2 * place) + 1] = water_volume;
    // The mass follows the densities, with a factor that changes the cell's weighting of the two by mass.
    liquid->amounts.mass.data()[place] = (1400.0 * syrup_volume) + (1000.0 * water_volume);
    expected_viscosity[place] = (syrup_share * 10.0) + ((1.0 - syrup_share) * 1e-3);
    // The gas set holds other amounts in the same cells.
    gas->amounts.current_volume.data()[place] = 3.0 * kCellVolume;
    gas->amounts.ingredient_volume.data()[2 * place] = 3.0 * kCellVolume;
  }
  const transfer::CellsFromParticles* liquid_pointer = &liquid->amounts;
  RatePointInputs inputs = fixture->inputs();
  inputs.cells_from_particles = std::span<const transfer::CellsFromParticles* const>(&liquid_pointer, 1);
  inputs.ingredient_viscosity = ingredient_viscosity;
  ASSERT_TRUE(BuildRatePoints(inputs, fixture->buffers()).has_value());
  const RatePointsSnapshot first = ReadRatePoints(fixture->buffers());
  ASSERT_EQ(first.cell_viscosity.size(), 64U);
  for (std::size_t place = 0; place < 64; ++place) {
    EXPECT_NEAR(first.cell_viscosity[place], expected_viscosity[place], 1e-15 * expected_viscosity[place] + 1e-300)
        << "cell place " << place;
  }
  // The stretch point weight is 2 x viscosity x filled volume (1e-6 m3).
  for (const DeformationRatePoint& point : FindStretchPoints(first)) {
    const std::size_t place = grid::FindCellPlace(staggered_grid.tables(RunOn::kCpu), point.cell).value;
    EXPECT_NEAR(point.point_weight, 2.0 * expected_viscosity[place] * kCellVolume, 1e-15 * point.point_weight);
  }

  // Passing the same liquid set again, with the gas set changed to other values and not passed, changes no value:
  // every field of every point and coefficient and every cell viscosity is the same (field by field; the records are
  // padded, so no memcmp).
  for (std::size_t place = 0; place < 64; ++place) {
    gas->amounts.ingredient_volume.data()[2 * place] = 7.0 * kCellVolume;
  }
  ASSERT_TRUE(BuildRatePoints(inputs, fixture->buffers()).has_value());
  const RatePointsSnapshot second = ReadRatePoints(fixture->buffers());
  ASSERT_EQ(second.points.size(), first.points.size());
  for (std::size_t point = 0; point < first.points.size(); ++point) {
    EXPECT_EQ(second.points[point].kind, first.points[point].kind);
    EXPECT_EQ(second.points[point].first_axis, first.points[point].first_axis);
    EXPECT_EQ(second.points[point].second_axis, first.points[point].second_axis);
    EXPECT_EQ(second.points[point].cell.value, first.points[point].cell.value);
    EXPECT_EQ(second.points[point].first_coefficient, first.points[point].first_coefficient);
    EXPECT_EQ(second.points[point].coefficient_count, first.points[point].coefficient_count);
    EXPECT_EQ(second.points[point].point_weight, first.points[point].point_weight);
    EXPECT_EQ(second.points[point].rate_from_solids, first.points[point].rate_from_solids);
  }
  ASSERT_EQ(second.coefficients.size(), first.coefficients.size());
  for (std::size_t coefficient = 0; coefficient < first.coefficients.size(); ++coefficient) {
    EXPECT_EQ(
        second.coefficients[coefficient].face_piece_index.value,
        first.coefficients[coefficient].face_piece_index.value
    );
    EXPECT_EQ(second.coefficients[coefficient].coefficient, first.coefficients[coefficient].coefficient);
  }
  ASSERT_EQ(second.cell_viscosity.size(), first.cell_viscosity.size());
  for (std::size_t place = 0; place < first.cell_viscosity.size(); ++place) {
    EXPECT_EQ(second.cell_viscosity[place], first.cell_viscosity[place]) << "cell place " << place;
  }
}

TEST(BuildRatePoints, CellWithLiquidAndNoParticle_TakesTheLowestTouchingCell) {
  // Closed box of 4 x 4 x 4 cells, viscosity of cell place p is 1 + p. Cell place 21 (x 1, y 1, z 1) has liquid and no
  // particle: of its 26 touching cells all have particles, and the lowest CellId is place 0 (z, then y, then x).
  // Cell place 63 (the far corner) and every cell touching it have none: it has viscosity 0. Cell place 62 touches 41,
  // 45, 57 and 61 with particles, and place 41 has none, so the lowest touching cell with particles is place 45.
  const std::unique_ptr<Fixture> fixture = BuildFixture(testing::ClosedBoxSettings{});
  ASSERT_NE(fixture, nullptr);
  const std::array<double, 64> viscosity_of_ingredient = [] {
    std::array<double, 64> values{};
    for (std::size_t ingredient = 0; ingredient < values.size(); ++ingredient) {
      values[ingredient] = 1.0 + static_cast<double>(ingredient);
    }
    return values;
  }();
  // Ingredient p is the only ingredient of cell p: 64 ingredients, a volume of 1e-6 m3 of ingredient p in cell p.
  std::optional<HeldAmounts> amounts = BuildHeldAmounts(fixture->staggered_grid(), 64, fixture->geometry().step_try);
  ASSERT_TRUE(amounts.has_value());
  const std::array<std::size_t, 8> corner_group = {63, 62, 59, 58, 47, 46, 43, 42};
  for (std::size_t place = 0; place < 64; ++place) {
    const bool is_empty = place == 21 || place == 41 || std::ranges::find(corner_group, place) != corner_group.end();
    if (is_empty) {
      continue;
    }
    amounts->amounts.current_volume.data()[place] = 1e-6;
    amounts->amounts.ingredient_volume.data()[(64 * place) + place] = 1e-6;
  }
  const transfer::CellsFromParticles* amounts_pointer = &amounts->amounts;
  RatePointInputs inputs = fixture->inputs();
  inputs.cells_from_particles = std::span<const transfer::CellsFromParticles* const>(&amounts_pointer, 1);
  inputs.ingredient_viscosity = viscosity_of_ingredient;
  ASSERT_TRUE(BuildRatePoints(inputs, fixture->buffers()).has_value());
  const RatePointsSnapshot snapshot = ReadRatePoints(fixture->buffers());
  EXPECT_EQ(snapshot.cell_viscosity[21], 1.0);
  EXPECT_EQ(snapshot.cell_viscosity[63], 0.0);
  // A cell with particles keeps its own value.
  EXPECT_EQ(snapshot.cell_viscosity[5], 6.0);
  EXPECT_EQ(snapshot.cell_viscosity[0], 1.0);
  // The cell 62 (x 2, y 3, z 3) touches 41, 45, 57 and 61. Place 41 has no particle, so it is passed over; of the
  // others the lowest CellId (z, then y, then x) is place 45, whose ingredient has 46 Pa s. Taking place 41 without the
  // particle test would give 0.
  EXPECT_EQ(snapshot.cell_viscosity[62], 46.0);
  // Place 41 is itself a cell with liquid and no particle: it takes place 20, the lowest of its touching cells.
  EXPECT_EQ(snapshot.cell_viscosity[41], 21.0);
}

// A grid of cells of 0.1 m, an empty geometry for it (no liquid, no open area), and the arrays that BuildRatePoints
// reads, to set by hand.
struct HandSetFixture {
  std::unique_ptr<grid::TestGrid> test_grid;
  std::unique_ptr<pressure::SnapshotArrays> snapshot_arrays;
  std::unique_ptr<pressure::HeldCellValues<pressure::CellEighthGeometry>> cell_eighths;
  std::unique_ptr<pressure::HeldFaceValues<pressure::FacePieceCentre>> face_piece_centres;
  std::unique_ptr<HeldAmounts> held_amounts;
  std::unique_ptr<HeldBuffers> held_buffers;
  pressure::GeometrySnapshot geometry;
  std::vector<double> ingredient_viscosity;
  const transfer::CellsFromParticles* amounts_pointer = nullptr;
  std::array<grid::FacePlaceIndex, 6> faces{};  // -x, +x, -y, +y, -z, +z.
  // Face inertia 1 kg on every face, so no face of a stretch point is given, and a velocity before pressure of 0.
  std::unique_ptr<pressure::HeldFaceValues<double>> face_inertia;
  std::unique_ptr<pressure::HeldFaceValues<double>> velocity_before_pressure;
};

constexpr double kOneCellWidth = 0.1;  // m.

// Builds the grid of `cell_count` cells of kOneCellWidth, its empty geometry (step try 5) and amounts of
// `ingredient_count` ingredients, all 0, in `fixture`. Gives false when something did not build.
bool BuildEmptyHandSetFixture(HandSetFixture& fixture, grid::CellCoord cell_count, std::uint32_t ingredient_count) {
  std::expected<grid::TestGrid, grid::GridFailure> test_grid =
      pressure::BuildBoxGrid(RunOn::kCpu, {}, kOneCellWidth, cell_count);
  if (!test_grid.has_value()) {
    return false;
  }
  fixture.test_grid = std::make_unique<grid::TestGrid>(std::move(*test_grid));
  const grid::StaggeredGrid& staggered_grid = fixture.test_grid->grid;
  std::expected<pressure::SnapshotArrays, grid::GridFailure> arrays =
      pressure::BuildEmptySnapshot(staggered_grid, 1e-3, 5);
  if (!arrays.has_value()) {
    return false;
  }
  fixture.snapshot_arrays = std::make_unique<pressure::SnapshotArrays>(std::move(*arrays));
  std::optional<pressure::HeldCellValues<pressure::CellEighthGeometry>> cell_eighths =
      pressure::BuildHeldCellValues<pressure::CellEighthGeometry>(staggered_grid, {});
  std::optional<pressure::HeldFaceValues<pressure::FacePieceCentre>> face_piece_centres =
      pressure::BuildHeldFaceValues<pressure::FacePieceCentre>(staggered_grid, {});
  std::optional<HeldAmounts> held_amounts = BuildHeldAmounts(staggered_grid, ingredient_count, 5);
  std::optional<HeldBuffers> held_buffers = BuildHeldBuffers(staggered_grid);
  std::optional<pressure::HeldFaceValues<double>> face_inertia =
      pressure::BuildHeldFaceValues<double>(staggered_grid, 1.0);
  std::optional<pressure::HeldFaceValues<double>> velocity_before_pressure =
      pressure::BuildHeldFaceValues<double>(staggered_grid, 0.0);
  if (!cell_eighths.has_value() || !face_piece_centres.has_value() || !held_amounts.has_value()
      || !held_buffers.has_value() || !face_inertia.has_value() || !velocity_before_pressure.has_value()) {
    return false;
  }
  fixture.face_inertia = std::make_unique<pressure::HeldFaceValues<double>>(std::move(*face_inertia));
  fixture.velocity_before_pressure =
      std::make_unique<pressure::HeldFaceValues<double>>(std::move(*velocity_before_pressure));
  fixture.cell_eighths =
      std::make_unique<pressure::HeldCellValues<pressure::CellEighthGeometry>>(std::move(*cell_eighths));
  fixture.face_piece_centres =
      std::make_unique<pressure::HeldFaceValues<pressure::FacePieceCentre>>(std::move(*face_piece_centres));
  fixture.held_amounts = std::make_unique<HeldAmounts>(std::move(*held_amounts));
  fixture.held_buffers = std::make_unique<HeldBuffers>(std::move(*held_buffers));
  fixture.geometry = fixture.snapshot_arrays->snapshot();
  fixture.geometry.cell_eighths = &fixture.cell_eighths->values;
  fixture.geometry.face_piece_centres = &fixture.face_piece_centres->values;
  fixture.amounts_pointer = &fixture.held_amounts->amounts;
  return true;
}

// Builds the one-cell fixture: filled_volume 0.5 w^3 and open_volume 0.75 w^3, a viscosity of 3 Pa s.
// The open areas, in w^2 (-x, +x, -y, +y, -z, +z): 0.6, 0.9, 0.75, 0.75, 0.5, 0.75. The solid volume rates, in m3/s:
// the -x piece 1.5e-3 and the +x piece 3e-3, the others 0. The particle volume of the cell is 0.4 w^3, not its filled
// volume, so a weight read from the particle volume shows.
bool BuildHandSetFixture(HandSetFixture& fixture) {
  if (!BuildEmptyHandSetFixture(fixture, {.x = 1, .y = 1, .z = 1}, 1)) {
    return false;
  }
  const grid::StaggeredGrid& staggered_grid = fixture.test_grid->grid;
  const double cell_volume = kOneCellWidth * kOneCellWidth * kOneCellWidth;
  const double side_area = kOneCellWidth * kOneCellWidth;
  fixture.snapshot_arrays->stored->cells.data()[0] = {
      .filled_volume = 0.5 * cell_volume,
      .open_volume = 0.75 * cell_volume,
      .content = pressure::CellContent::kLiquid,
  };
  const grid::GridTables tables = staggered_grid.tables(RunOn::kCpu);
  const grid::CellFacePieces pieces = grid::FindFacePieces(tables, grid::CellPlaceIndex{.value = 0});
  if (pieces.count != 6) {
    return false;
  }
  // FindFacePieces lists by ascending face place: the three x pieces' places come first (one low, one high), then y
  // and then z; within an axis the low piece has the lower place.
  for (int piece = 0; piece < 6; ++piece) {
    fixture.faces[static_cast<std::size_t>(piece)] = pieces.faces[piece];
  }
  const std::array<double, 6> open_area_share = {0.6, 0.9, 0.75, 0.75, 0.5, 0.75};
  const std::array<double, 6> solid_volume_rate = {1.5e-3, 3e-3, 0.0, 0.0, 0.0, 0.0};
  for (std::size_t piece = 0; piece < 6; ++piece) {
    fixture.snapshot_arrays->stored->face_pieces.data()[fixture.faces[piece].value] = {
        .open_area = open_area_share[piece] * side_area,
        .solid_volume_rate = solid_volume_rate[piece],
    };
  }
  fixture.held_amounts->amounts.current_volume.data()[0] = 0.4 * cell_volume;
  fixture.held_amounts->amounts.ingredient_volume.data()[0] = 0.4 * cell_volume;
  fixture.ingredient_viscosity = {3.0};
  return true;
}

TEST(BuildRatePoints, PartlyFilledCell_WeightsByFilledVolumeAndDividesByOpenVolume) {
  // w = 0.1 m: the cell is 1e-3 m3, filled 5e-4 m3 and open 7.5e-4 m3, viscosity 3 Pa s.
  //   The particle volume is 4e-4 m3, below the filled volume.
  //   weight = 2 x 3 x 5e-4 = 3e-3 kg m2/s (the open volume would give 4.5e-3, the particle volume 2.4e-3).
  //   x coefficients: -0.6e-2 / 7.5e-4 = -8 and +0.9e-2 / 7.5e-4 = +12 1/m (the filled volume would give -12, +18).
  //   x rate_from_solids: (3e-3 - 1.5e-3) / 7.5e-4 = +2 1/s: the high x piece adds +3e-3 and the low piece -1.5e-3.
  HandSetFixture fixture;
  ASSERT_TRUE(BuildHandSetFixture(fixture));
  const grid::StaggeredGrid& staggered_grid = fixture.test_grid->grid;
  const RatePointInputs inputs = {
      .grid = &staggered_grid,
      .block_range = staggered_grid.all_blocks(),
      .geometry = &fixture.geometry,
      .cells_from_particles = std::span<const transfer::CellsFromParticles* const>(&fixture.amounts_pointer, 1),
      .ingredient_viscosity = fixture.ingredient_viscosity,
      .solids = {},
      .solid_slip_length = {},
      .face_inertia = &fixture.face_inertia->values,
      .velocity_before_pressure = &fixture.velocity_before_pressure->values,
      .step_duration = 1e-3,
  };
  ASSERT_TRUE(BuildRatePoints(inputs, *fixture.held_buffers->buffers).has_value());
  const RatePointsSnapshot snapshot = ReadRatePoints(*fixture.held_buffers->buffers);
  ASSERT_EQ(snapshot.points.size(), 3U);
  ASSERT_EQ(snapshot.coefficients.size(), 6U);
  ASSERT_EQ(snapshot.cell_viscosity.size(), 64U);
  EXPECT_EQ(snapshot.cell_viscosity[0], 3.0);
  const std::array<double, 3> expected_rate_from_solids = {2.0, 0.0, 0.0};
  const std::array<std::array<double, 2>, 3> expected_coefficient = {
      {{-8.0, 12.0}, {-10.0, 10.0}, {-20.0 / 3.0, 10.0}},
  };
  for (std::size_t axis = 0; axis < 3; ++axis) {
    const DeformationRatePoint& point = snapshot.points[axis];
    EXPECT_EQ(point.kind, RatePointKind::kStretch);
    EXPECT_EQ(static_cast<std::size_t>(point.first_axis), axis);
    EXPECT_EQ(static_cast<std::size_t>(point.second_axis), axis);
    EXPECT_NEAR(point.point_weight, 3e-3, 1e-15);
    EXPECT_NEAR(point.rate_from_solids, expected_rate_from_solids[axis], 1e-12);
    ASSERT_EQ(point.coefficient_count, 2);
    const FaceCoefficient& low = snapshot.coefficients[static_cast<std::size_t>(point.first_coefficient)];
    const FaceCoefficient& high = snapshot.coefficients[static_cast<std::size_t>(point.first_coefficient) + 1];
    EXPECT_EQ(low.face_piece_index.value, fixture.faces[2 * axis].value);
    EXPECT_EQ(high.face_piece_index.value, fixture.faces[(2 * axis) + 1].value);
    EXPECT_NEAR(low.coefficient, expected_coefficient[axis][0], 1e-12);
    EXPECT_NEAR(high.coefficient, expected_coefficient[axis][1], 1e-12);
  }
}

TEST(BuildRatePoints, CellWithLiquidWithoutParticle_TakesTheLowestCellIdAcrossBlocks) {
  // Two blocks side by side along x: 8 x 4 x 4 cells, block 0 holds x 0..3 and block 1 holds x 4..7. The cell at
  // (3, 1, 1), place 23 of block 0, has liquid and no particle. Two of its touching cells have particles: A at
  // (2, 2, 2), place 42 of block 0, and B at (4, 0, 0), place 64, the first place of block 1. A has the lower place and
  // B the lower CellId (z comes first), so the cell takes B's 7 Pa s, not A's 5 Pa s.
  HandSetFixture fixture;
  ASSERT_TRUE(BuildEmptyHandSetFixture(fixture, {.x = 8, .y = 4, .z = 4}, 2));
  const grid::StaggeredGrid& staggered_grid = fixture.test_grid->grid;
  ASSERT_EQ(staggered_grid.counts().cell_blocks, 2U);
  constexpr std::size_t kCellPlace = 23;
  constexpr std::size_t kPlaceOfA = 42;
  constexpr std::size_t kPlaceOfB = 64;
  const double cell_volume = kOneCellWidth * kOneCellWidth * kOneCellWidth;
  fixture.snapshot_arrays->stored->cells.data()[kCellPlace] = {
      .filled_volume = cell_volume,
      .open_volume = cell_volume,
      .content = pressure::CellContent::kLiquid,
  };
  fixture.held_amounts->amounts.current_volume.data()[kPlaceOfA] = cell_volume;
  fixture.held_amounts->amounts.ingredient_volume.data()[(2 * kPlaceOfA) + 0] = cell_volume;
  fixture.held_amounts->amounts.current_volume.data()[kPlaceOfB] = cell_volume;
  fixture.held_amounts->amounts.ingredient_volume.data()[(2 * kPlaceOfB) + 1] = cell_volume;
  fixture.ingredient_viscosity = {5.0, 7.0};
  const RatePointInputs inputs = {
      .grid = &staggered_grid,
      .block_range = staggered_grid.all_blocks(),
      .geometry = &fixture.geometry,
      .cells_from_particles = std::span<const transfer::CellsFromParticles* const>(&fixture.amounts_pointer, 1),
      .ingredient_viscosity = fixture.ingredient_viscosity,
      .solids = {},
      .solid_slip_length = {},
      .face_inertia = &fixture.face_inertia->values,
      .velocity_before_pressure = &fixture.velocity_before_pressure->values,
      .step_duration = 1e-3,
  };
  ASSERT_TRUE(BuildRatePoints(inputs, *fixture.held_buffers->buffers).has_value());
  const RatePointsSnapshot snapshot = ReadRatePoints(*fixture.held_buffers->buffers);
  ASSERT_EQ(snapshot.cell_viscosity.size(), 128U);
  EXPECT_EQ(snapshot.cell_viscosity[kCellPlace], 7.0);
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::viscosity
