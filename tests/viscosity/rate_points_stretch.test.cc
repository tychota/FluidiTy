#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <iostream>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <utility>
#include <vector>

#include "fluidity/base/axis.h"
#include "fluidity/base/buffer.h"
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
#include "fluidity/pressure/flow_imbalance.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_equations_steps.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/testing/held_values.h"
#include "fluidity/pressure/testing/pressure_scenes.h"
#include "fluidity/pressure/viscosity_geometry.h"
#include "fluidity/transfer/cells_from_particles.h"
#include "fluidity/transfer/transfer_arrays.h"
#include "fluidity/transfer/transfer_error.h"
#include "fluidity/viscosity/deformation_rate.h"
#include "fluidity/viscosity/rate_points.h"
#include "fluidity/viscosity/viscosity_buffers.h"
#include "fluidity/viscosity/viscosity_error.h"

namespace fluidity::viscosity {
namespace {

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

// clang-tidy: a test expands one branch for each EXPECT_ macro, so a loop of checks counts as complex.
// NOLINTBEGIN(readability-function-cognitive-complexity)

constexpr int kFieldCount = 100;
constexpr double kCellWidth = 0.1;  // m. Eight cells of the small size across, 0.8 m.
constexpr int kCellsAcross = 8;
constexpr std::uint64_t kSeed = 20261221;

// One random field: a wavy liquid surface, a solid ball and the speed of the solid's face velocities.
struct RandomField {
  Vec3 surface_normal{};  // Unit.
  double surface_offset = 0;  // m.
  double surface_amplitude = 0;  // m.
  Vec3 surface_frequency{};  // 1/m.
  double surface_phase = 0;
  Vec3 ball_centre{};  // m.
  double ball_radius = 0;  // m.
  double solid_speed = 0;  // m/s, the scale of the solid's normal velocity at a face; 0 for a solid at rest.
};

double ComputeNextUnit(std::mt19937_64& generator) {
  constexpr double kUnit = 1.0 / 9007199254740992.0;  // 2^-53.
  return static_cast<double>(generator() >> 11U) * kUnit;
}

// A random number in [low, high).
double ComputeNextInRange(std::mt19937_64& generator, double low, double high) {
  return low + ((high - low) * ComputeNextUnit(generator));
}

RandomField BuildRandomField(std::mt19937_64& generator, double solid_speed) {
  // The normal is drawn on a cube and scaled, tilted by up to about 30 degrees from +z so the surface crosses cells.
  Vec3 normal = {
      .x = ComputeNextInRange(generator, -0.5, 0.5),
      .y = ComputeNextInRange(generator, -0.5, 0.5),
      .z = 1.0,
  };
  const double length = std::sqrt((normal.x * normal.x) + (normal.y * normal.y) + (normal.z * normal.z));
  normal = {.x = normal.x / length, .y = normal.y / length, .z = normal.z / length};
  const double box_middle = 0.5 * kCellWidth * kCellsAcross;
  return {
      .surface_normal = normal,
      .surface_offset = (normal.x + normal.y + normal.z) * box_middle + ComputeNextInRange(generator, -0.15, 0.15),
      .surface_amplitude = ComputeNextInRange(generator, 0.0, 0.05),
      .surface_frequency =
          {
              .x = ComputeNextInRange(generator, 3.0, 12.0),
              .y = ComputeNextInRange(generator, 3.0, 12.0),
              .z = ComputeNextInRange(generator, 3.0, 12.0),
          },
      .surface_phase = ComputeNextInRange(generator, 0.0, 6.0),
      .ball_centre =
          {
              .x = ComputeNextInRange(generator, 0.25, 0.55),
              .y = ComputeNextInRange(generator, 0.25, 0.55),
              .z = ComputeNextInRange(generator, 0.15, 0.4),
          },
      .ball_radius = ComputeNextInRange(generator, 0.08, 0.2),
      .solid_speed = solid_speed,
  };
}

// The distance to the liquid surface (m): negative inside the liquid, below the wavy plane.
double ComputeDistanceToSurface(Vec3 position, const void* context) {
  const RandomField& field = *static_cast<const RandomField*>(context);
  const double along_normal = (field.surface_normal.x * position.x) + (field.surface_normal.y * position.y)
      + (field.surface_normal.z * position.z);
  const double wave_argument = (field.surface_frequency.x * position.x) + (field.surface_frequency.y * position.y)
      + (field.surface_frequency.z * position.z) + field.surface_phase;
  return along_normal - field.surface_offset + (field.surface_amplitude * std::sin(wave_argument));
}

// The distance to the solid ball (m): negative inside it.
double ComputeDistanceToBall(Vec3 position, const void* context) {
  const RandomField& field = *static_cast<const RandomField*>(context);
  const Vec3 arm = {
      .x = position.x - field.ball_centre.x,
      .y = position.y - field.ball_centre.y,
      .z = position.z - field.ball_centre.z,
  };
  return std::sqrt((arm.x * arm.x) + (arm.y * arm.y) + (arm.z * arm.z)) - field.ball_radius;
}

// The solid's velocity along +axis at a face (m/s): a smooth function of the position, up to solid_speed.
double ComputeBallNormalVelocity(Vec3 face_position, Axis axis, const void* context) {
  const RandomField& field = *static_cast<const RandomField*>(context);
  const double phase = (37.0 * face_position.x) + (23.0 * face_position.y) + (11.0 * face_position.z)
      + (1.7 * static_cast<double>(axis));
  return field.solid_speed * std::sin(phase);
}

// Everything the check of one field holds: the scene, the dummy viscous arrays its geometry points at, the amounts
// and the buffers. Held by a unique_ptr: the geometry and the inputs point into it.
struct FieldScene {
  RandomField field;
  std::unique_ptr<pressure::EquationScene> scene;
  std::unique_ptr<pressure::HeldCellValues<pressure::CellEighthGeometry>> cell_eighths;
  std::unique_ptr<pressure::HeldFaceValues<pressure::FacePieceCentre>> face_piece_centres;
  std::unique_ptr<pressure::PressureEquations> equations;
  std::unique_ptr<RunMemory> amounts_memory;
  transfer::CellsFromParticles amounts;
  std::unique_ptr<RunMemory> buffers_memory;
  std::unique_ptr<ViscosityBuffers> buffers;
  std::vector<double> ingredient_viscosity;
  std::vector<double> expected_viscosity;  // Pa s, by cell place; 0 where there is no liquid.
  const transfer::CellsFromParticles* amounts_pointer = nullptr;
};

// Builds the grid of a field: cells of 0.1 m, 8 across, of one size (even index) or of two sizes (odd index: cells of
// 0.2 m, and the ones whose centre lies in [0.2, 0.6)^3 split into the small size).
std::expected<grid::TestGrid, grid::GridFailure> BuildFieldGrid(int field_index) {
  if (field_index % 2 == 0) {
    return pressure::BuildBoxGrid(
        RunOn::kCpu,
        {},
        kCellWidth,
        {.x = kCellsAcross, .y = kCellsAcross, .z = kCellsAcross}
    );
  }
  const contact::DomainBox split_box = {
      .low_corner = {.x = 0.2, .y = 0.2, .z = 0.2},
      .high_corner = {.x = 0.6, .y = 0.6, .z = 0.6},
  };
  return pressure::BuildTwoLevelGrid(
      RunOn::kCpu,
      {},
      kCellWidth,
      {.x = kCellsAcross / 2, .y = kCellsAcross / 2, .z = kCellsAcross / 2},
      split_box
  );
}

// Builds the scene of `field` on a grid of one size (even index) or of two sizes (odd index): the equations, two
// ingredients mixed at random in every cell that holds liquid, and the buffers.
std::unique_ptr<FieldScene> BuildFieldScene(const RandomField& field, int field_index, std::mt19937_64& generator) {
  auto held = std::make_unique<FieldScene>();
  held->field = field;
  std::expected<grid::TestGrid, grid::GridFailure> test_grid = BuildFieldGrid(field_index);
  if (!test_grid.has_value()) {
    ADD_FAILURE() << "the grid did not build";
    return nullptr;
  }
  const pressure::EquationSceneFunctions functions = {
      .distance_to_surface = ComputeDistanceToSurface,
      .surface_context = &held->field,
      .distance_to_solid = ComputeDistanceToBall,
      .solid_normal_velocity = ComputeBallNormalVelocity,
      .solid_context = &held->field,
  };
  std::expected<std::unique_ptr<pressure::EquationScene>, pressure::PressureFailure> scene =
      pressure::BuildEquationSceneFromFunctions(std::move(*test_grid), functions);
  if (!scene.has_value()) {
    ADD_FAILURE() << "the scene did not build, error " << static_cast<int>(scene.error().error);
    return nullptr;
  }
  held->scene = std::move(*scene);
  const grid::StaggeredGrid& staggered_grid = held->scene->test_grid.grid;

  // The geometry holds no cell eighths here (the scene has no viscous ingredient in its buffers); BuildRatePoints
  // needs the two arrays to be there, and reads neither.
  std::optional<pressure::HeldCellValues<pressure::CellEighthGeometry>> cell_eighths =
      pressure::BuildHeldCellValues<pressure::CellEighthGeometry>(staggered_grid, {});
  std::optional<pressure::HeldFaceValues<pressure::FacePieceCentre>> face_piece_centres =
      pressure::BuildHeldFaceValues<pressure::FacePieceCentre>(staggered_grid, {});
  if (!cell_eighths.has_value() || !face_piece_centres.has_value()) {
    ADD_FAILURE() << "the viscous geometry arrays did not build";
    return nullptr;
  }
  held->cell_eighths =
      std::make_unique<pressure::HeldCellValues<pressure::CellEighthGeometry>>(std::move(*cell_eighths));
  held->face_piece_centres =
      std::make_unique<pressure::HeldFaceValues<pressure::FacePieceCentre>>(std::move(*face_piece_centres));
  held->scene->geometry.cell_eighths = &held->cell_eighths->values;
  held->scene->geometry.face_piece_centres = &held->face_piece_centres->values;
  std::expected<pressure::PressureEquations, pressure::PressureFailure> equations =
      pressure::BuildPressureEquations(held->scene->inputs(), *held->scene->held.buffers);
  if (!equations.has_value()) {
    ADD_FAILURE() << "the equations did not build, error " << static_cast<int>(equations.error().error);
    return nullptr;
  }
  held->equations = std::make_unique<pressure::PressureEquations>(*equations);

  // The amounts: two ingredients, 2 Pa s and 0.5 Pa s, mixed at random in each cell with liquid, 0.5 to 1 of the filled
  // volume as particle volume.
  const std::uint32_t block_count = staggered_grid.counts().cell_blocks;
  const std::size_t cell_places = std::size_t{block_count} * grid::kCellPlacesPerBlock;
  const std::size_t amounts_bytes = (3 * ComputeRunMemoryPieceBytes(cell_places * sizeof(double)))
      + ComputeRunMemoryPieceBytes(2 * cell_places * sizeof(double));
  std::expected<RunMemory, BufferError> amounts_memory = BuildRunMemory(RunOn::kCpu, amounts_bytes);
  if (!amounts_memory.has_value()) {
    ADD_FAILURE() << "the memory of the amounts did not build";
    return nullptr;
  }
  held->amounts_memory = std::make_unique<RunMemory>(std::move(*amounts_memory));
  std::expected<transfer::CellsFromParticles, transfer::TransferFailure> amounts =
      transfer::BuildCellsFromParticles(RunOn::kCpu, block_count, 2, *held->amounts_memory);
  if (!amounts.has_value()) {
    ADD_FAILURE() << "the amounts did not build";
    return nullptr;
  }
  held->amounts = std::move(*amounts);
  const bool is_bound = grid::ApplyGridVersion(held->amounts.mass, staggered_grid).has_value()
      && grid::ApplyGridVersion(held->amounts.rest_volume, staggered_grid).has_value()
      && grid::ApplyGridVersion(held->amounts.current_volume, staggered_grid).has_value();
  if (!is_bound) {
    ADD_FAILURE() << "the amounts did not bind";
    return nullptr;
  }
  held->amounts.grid_version = staggered_grid.version();
  held->amounts.step_try = held->scene->geometry.step_try;
  held->ingredient_viscosity = {2.0, 0.5};
  held->expected_viscosity.assign(cell_places, 0.0);
  for (std::size_t place = 0; place < cell_places; ++place) {
    const double filled_volume = held->scene->geometry.cells->data()[place].filled_volume;
    if (!(filled_volume > 0.0)) {
      continue;
    }
    const double particle_volume = filled_volume * ComputeNextInRange(generator, 0.5, 1.0);
    const double first_share = ComputeNextUnit(generator);
    held->amounts.current_volume.data()[place] = particle_volume;
    held->amounts.ingredient_volume.data()[2 * place] = first_share * particle_volume;
    held->amounts.ingredient_volume.data()[(2 * place) + 1] = (1.0 - first_share) * particle_volume;
    held->expected_viscosity[place] = (first_share * 2.0) + ((1.0 - first_share) * 0.5);
  }
  held->amounts_pointer = &held->amounts;

  // The buffers: room for the 3 stretch points of every cell.
  const std::int64_t cell_count = std::int64_t{block_count} * grid::kCellPlacesPerBlock;
  const ViscosityBufferSettings settings = {
      .run_on = RunOn::kCpu,
      .max_face_count = std::int64_t{block_count} * grid::kFacePlacesPerBlock,
      .max_cell_count = cell_count,
      .max_rate_point_count = kMaxRatePointsPerCell * cell_count,
      .max_coefficient_count = kMaxRatePointsPerCell * cell_count * kMaxFacesPerRatePoint,
      .max_solids = 4,
      .max_ingredients = 2,
  };
  std::expected<RunMemory, BufferError> buffers_memory =
      BuildRunMemory(RunOn::kCpu, static_cast<std::size_t>(ComputeViscosityBufferBytes(settings)));
  if (!buffers_memory.has_value()) {
    ADD_FAILURE() << "the memory of the buffers did not build";
    return nullptr;
  }
  held->buffers_memory = std::make_unique<RunMemory>(std::move(*buffers_memory));
  std::expected<ViscosityBuffers, ViscosityFailure> buffers =
      BuildViscosityBuffers(settings, *held->buffers_memory, *held->buffers_memory);
  if (!buffers.has_value()) {
    ADD_FAILURE() << "the buffers did not build";
    return nullptr;
  }
  held->buffers = std::make_unique<ViscosityBuffers>(std::move(*buffers));
  return held;
}

// What one field gave.
struct FieldCounts {
  int equation_cell_count = 0;  // Cells with an equation, compared.
  int meaningful_cell_count = 0;  // Of them, cells whose imbalance is at least 1e-3 of the size of its terms.
  int air_cell_with_liquid_count = 0;  // kAir cells that hold liquid: no equation, but stretch points.
  int driven_cell_count = 0;  // Compared cells with a rate_from_solids that is not 0.
  int partly_filled_cell_count = 0;  // Compared cells whose open volume differs from the filled volume.
};

// Builds the rate points of `scene`, and checks the viscosity of every cell, the three stretch points of every cell
// with liquid (equation or not) and, in every cell with an equation, the invariant
//   flow_imbalance == -open_volume x (sum of the three stretch rates, rate_from_solids included)
// for a velocity that is random at the connections and the velocity before pressure at the other face pieces.
FieldCounts CheckField(FieldScene& held, std::mt19937_64& generator) {
  FieldCounts counts;
  pressure::EquationScene& scene = *held.scene;
  const grid::StaggeredGrid& staggered_grid = scene.test_grid.grid;
  const RatePointInputs inputs = {
      .grid = &staggered_grid,
      .block_range = staggered_grid.all_blocks(),
      .geometry = &scene.geometry,
      .cells_from_particles = std::span<const transfer::CellsFromParticles* const>(&held.amounts_pointer, 1),
      .ingredient_viscosity = held.ingredient_viscosity,
      .solids = {},
      .solid_slip_length = {},
      .velocity_before_pressure = &scene.arrays.velocity_before_pressure,
      .step_duration = pressure::kEquationStepDuration,
  };
  const std::expected<void, ViscosityFailure> built = BuildRatePoints(inputs, *held.buffers);
  if (!built.has_value()) {
    ADD_FAILURE() << "BuildRatePoints failed, error " << static_cast<int>(built.error().error);
    return counts;
  }
  EXPECT_EQ(held.buffers->rate_point_step_try(), scene.geometry.step_try);
  const RatePointsSnapshot snapshot = ReadRatePoints(*held.buffers);

  // The velocity: the velocity before pressure, and a random value at every connection.
  std::optional<pressure::HeldFaceValues<double>> velocity = pressure::BuildHeldFaceValues<double>(staggered_grid, 0.0);
  std::optional<pressure::HeldCellValues<double>> flow_imbalance =
      pressure::BuildHeldCellValues<double>(staggered_grid, 0.0);
  if (!velocity.has_value() || !flow_imbalance.has_value()) {
    ADD_FAILURE() << "the velocity arrays did not build";
    return counts;
  }
  const std::size_t face_places = std::size_t{staggered_grid.counts().cell_blocks} * grid::kFacePlacesPerBlock;
  for (std::size_t place = 0; place < face_places; ++place) {
    velocity->values.data()[place] = scene.arrays.velocity_before_pressure.data()[place];
  }
  const pressure::EquationArrays& equation_arrays = *held.equations->arrays;
  for (std::uint32_t connection = 0; connection < equation_arrays.connection_count; ++connection) {
    const std::uint32_t face_place = equation_arrays.connections[connection].face_piece_index.value;
    velocity->values.data()[face_place] = ComputeNextInRange(generator, -1.0, 1.0);
  }
  const std::expected<void, pressure::PressureFailure> imbalance_found =
      pressure::ComputeFlowImbalance(*held.equations, velocity->values, flow_imbalance->values);
  if (!imbalance_found.has_value()) {
    ADD_FAILURE() << "ComputeFlowImbalance failed";
    return counts;
  }

  // The rate points of each cell: three of them, in x, y, z order, for a cell that holds liquid.
  const grid::GridTables tables = staggered_grid.tables(RunOn::kCpu);
  const std::size_t cell_places = std::size_t{tables.block_count} * grid::kCellPlacesPerBlock;
  std::vector<double> rate_sum(cell_places, 0.0);
  std::vector<double> term_size_sum(cell_places, 0.0);
  std::vector<int> point_count(cell_places, 0);
  for (const DeformationRatePoint& point : FindStretchPoints(snapshot)) {
    const grid::CellPlaceIndex cell = grid::FindCellPlace(tables, point.cell);
    if (cell.value == grid::kNoIndex) {
      ADD_FAILURE() << "a rate point of a cell that is not in the grid";
      continue;
    }
    ++point_count[cell.value];
    EXPECT_EQ(point.kind, RatePointKind::kStretch);
    double rate = point.rate_from_solids;
    double term_size = std::abs(point.rate_from_solids);
    for (std::int32_t entry = 0; entry < point.coefficient_count; ++entry) {
      const std::int32_t coefficient_index = point.first_coefficient + entry;
      const FaceCoefficient& coefficient = snapshot.coefficients[static_cast<std::size_t>(coefficient_index)];
      const double term = coefficient.coefficient * velocity->values.data()[coefficient.face_piece_index.value];
      rate += term;
      term_size += std::abs(term);
    }
    rate_sum[cell.value] += rate;
    term_size_sum[cell.value] += term_size;
    const pressure::CellGeometry& cell_geometry = scene.geometry.cells->data()[cell.value];
    EXPECT_NEAR(point.point_weight, 2.0 * held.expected_viscosity[cell.value] * cell_geometry.filled_volume, 1e-15);
  }
  for (std::size_t place = 0; place < cell_places; ++place) {
    const pressure::CellGeometry& cell_geometry = scene.geometry.cells->data()[place];
    const bool is_active = tables.cell_states[place] == grid::CellState::kActive;
    const bool has_liquid = is_active && cell_geometry.filled_volume > 0.0;
    EXPECT_EQ(point_count[place], has_liquid ? 3 : 0) << "cell place " << place;
    const double expected_viscosity = has_liquid ? held.expected_viscosity[place] : 0.0;
    EXPECT_NEAR(snapshot.cell_viscosity[place], expected_viscosity, 1e-14 * expected_viscosity)
        << "cell place " << place;
    counts.air_cell_with_liquid_count += has_liquid && cell_geometry.content == pressure::CellContent::kAir ? 1 : 0;
    const bool has_equation = equation_arrays.equation_of_cell[place] != pressure::kNoEquation;
    if (!has_equation) {
      continue;
    }
    const double expected = -cell_geometry.open_volume * rate_sum[place];
    const double actual = flow_imbalance->values.data()[place];
    const double scale = cell_geometry.open_volume * term_size_sum[place];
    EXPECT_NEAR(actual, expected, 1e-12 * scale) << "cell place " << place;
    ++counts.equation_cell_count;
    counts.meaningful_cell_count += std::abs(actual) >= 1e-3 * scale ? 1 : 0;
    counts.partly_filled_cell_count += cell_geometry.open_volume != cell_geometry.filled_volume ? 1 : 0;
  }
  for (const DeformationRatePoint& point : FindStretchPoints(snapshot)) {
    counts.driven_cell_count += point.rate_from_solids != 0.0 ? 1 : 0;
  }
  return counts;
}

TEST(BuildRatePoints, RandomFields_StretchPointsMatchPressure) {
  // 100 random fields on a grid of 0.1 m cells, 8 across: an even index gives one size, an odd index two (the cells
  // of 0.1 m in [0.2, 0.6)^3, cells of 0.2 m elsewhere). A wavy liquid surface cuts cells; a solid ball cuts and blocks
  // more. Fields 0 to 49 have the ball at rest; fields 50 to 99 drive its faces at up to 0.1 m/s. The velocity is
  // random in [-1, 1) m/s at the connections.
  std::mt19937_64 generator(kSeed);  // NOLINT(bugprone-random-generator-seed): the fixed seed is the point.
  FieldCounts total;
  for (int field_index = 0; field_index < kFieldCount; ++field_index) {
    const double solid_speed = field_index < kFieldCount / 2 ? 0.0 : 0.1;
    const RandomField field = BuildRandomField(generator, solid_speed);
    const std::unique_ptr<FieldScene> held = BuildFieldScene(field, field_index, generator);
    ASSERT_NE(held, nullptr) << "field " << field_index;
    const FieldCounts counts = CheckField(*held, generator);
    total.equation_cell_count += counts.equation_cell_count;
    total.meaningful_cell_count += counts.meaningful_cell_count;
    total.air_cell_with_liquid_count += counts.air_cell_with_liquid_count;
    total.driven_cell_count += counts.driven_cell_count;
    total.partly_filled_cell_count += counts.partly_filled_cell_count;
  }
  std::cout << "cells compared " << total.equation_cell_count << ", with a flow imbalance that counts "
            << total.meaningful_cell_count << ", points with rate_from_solids " << total.driven_cell_count
            << ", partly filled " << total.partly_filled_cell_count << ", kAir cells with liquid "
            << total.air_cell_with_liquid_count << '\n';
  // The fields bite: most cells compared have a flow imbalance, some points are driven by the solid, some cells are cut
  // by the surface or the ball, and some surface cells have their centre in air.
  EXPECT_GT(total.meaningful_cell_count, total.equation_cell_count / 2);
  EXPECT_GT(total.driven_cell_count, 100);
  EXPECT_GT(total.partly_filled_cell_count, 500);
  EXPECT_GT(total.air_cell_with_liquid_count, 100);
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::viscosity
