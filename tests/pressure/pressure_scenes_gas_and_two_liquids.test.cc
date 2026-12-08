// The pressure module on scenes with gas beside the liquid and with two liquids at rest, on the CPU: FindLiquidSurface,
// then (for two liquids) FindMaterialBoundaries, then FindAirPockets, then BuildPressureEquations, then SolvePressure,
// each scene one piece (not batched).
//
// The scenes are a closed box of water whose air cells hold gas with a committed pressure, the same box solved on three
// steps with a rising gas pressure, a cell content of gas against a cell content of liquid, and oil over water in an
// open-top box on a grid of one size level and on a grid of two size levels.
//
// Fields: the gas tests and the two-liquid tests not named FromParticles build their distance fields from exact
// functions of position (BuildSurfaceFromFunction and BuildTwoLiquidSurfaces). The two-liquid tests named FromParticles
// build them from particles (BuildLayeredCellEighthParticles) through ComputeDistanceToSurface for all
// liquids and for each material. The boundary of the two liquids is a plane, so its curvature, and the jump that
// curvature gives, is 0 up to round-off on both kinds of field.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <numbers>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "fluidity/base/axis.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/particles/particles.h"
#include "fluidity/pressure/air_pockets.h"
#include "fluidity/pressure/geometry_snapshot.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/liquid_surface.h"
#include "fluidity/pressure/material_boundary.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_solve.h"
#include "fluidity/pressure/surface_tension.h"
#include "fluidity/pressure/testing/held_values.h"
#include "fluidity/pressure/testing/material_boundary_scenes.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

// clang-tidy: a test expands one branch for each EXPECT_ macro, so a loop of checks counts as complex.
// NOLINTBEGIN(readability-function-cognitive-complexity)

constexpr double kStepDuration = 0.01;  // s.
constexpr double kPressureSentinel = 7.0e7;  // Pa, in every cell of the caller's pressure array before the solve.
constexpr double kVelocitySentinel = 3.0e7;  // m/s, in every face place of the caller's velocity array before it.
const SolveSettings kDefaultSettings;

// ---- Scenes and the chain ----

// The distance fields and the geometry of one scene, built with a function of position for the solid.
struct SolidSpec {
  SurfaceDistanceFunction distance_to_solid = nullptr;
  const void* solid_context = nullptr;
};

// Builds the scene of `built_grid` without a distance field: the solid of `solid_spec`, the buffers (room for two
// one-material fields) and the arrays at their defaults. `size_level_count` is the grid's number of size levels. Null
// when a builder failed.
std::unique_ptr<EquationScene> BuildSceneShell(
    std::expected<grid::TestGrid, grid::GridFailure> built_grid,
    const SolidSpec& solid_spec,
    std::uint32_t size_level_count
) {
  if (!built_grid.has_value()) {
    return nullptr;
  }
  auto scene = std::make_unique<EquationScene>(std::move(*built_grid));
  const grid::StaggeredGrid& staggered_grid = scene->test_grid.grid;
  auto solid = BuildSolidFromFunction(staggered_grid, solid_spec.distance_to_solid, nullptr, solid_spec.solid_context);
  const std::uint32_t block_count = staggered_grid.counts().cell_blocks;
  const BufferSizes sizes = {
      .max_cells = block_count * 64,
      .max_face_pieces = block_count * 240,
      .max_corners = block_count * 125,
      .max_air_pockets = 8,
      .max_free_solids = 1,
      .max_free_solid_pushes = 64,
      .max_boundary_materials = 2,
      .size_level_count = size_level_count,
  };
  auto held = BuildHeldPressureBuffers(sizes, RunOn::kCpu);
  auto arrays = BuildEquationSceneArrays(staggered_grid);
  if (!solid.has_value() || !held.has_value() || !arrays.has_value()) {
    return nullptr;
  }
  scene->solid = std::move(*solid);
  scene->held = std::move(*held);
  scene->arrays = std::move(*arrays);
  return scene;
}

// Runs FindLiquidSurface on `scene` from `all_liquids_distances` (the all-liquids field), with kStepDuration as the
// step, and keeps the geometry in the scene. False when the stage failed.
bool FindSceneGeometry(EquationScene& scene, const SurfaceDistances& all_liquids_distances) {
  const grid::StaggeredGrid& staggered_grid = scene.test_grid.grid;
  const LiquidSurfaceInputs surface_inputs = {
      .grid = &staggered_grid,
      .blocks = staggered_grid.all_blocks(),
      .distance_to_surface = all_liquids_distances,
      .solids = scene.solid.coverage(),
      .step_start_time = 0.0,
      .step_duration = kStepDuration,
      .surface_tension_max = 0.0,
      .lightest_density = kEquationDensity,
      .step_try = kEquationStepTry,
  };
  const std::expected<GeometrySnapshot, PressureFailure> geometry =
      FindLiquidSurface(surface_inputs, *scene.held.buffers);
  if (!geometry.has_value()) {
    return false;
  }
  scene.geometry = *geometry;
  return true;
}

// Builds the scene of `built_grid`: the all-liquids field `surface` (moved in), the solid of `solid_spec`, the buffers,
// the arrays at their defaults and the liquid geometry of the try (FindLiquidSurface, the first stage of the chain),
// with kStepDuration as the step. `size_level_count` is the grid's number of size levels. Null when a builder or the
// stage failed.
std::unique_ptr<EquationScene> BuildLiquidScene(
    std::expected<grid::TestGrid, grid::GridFailure> built_grid,
    std::expected<SurfaceArrays, grid::GridFailure> surface,
    const SolidSpec& solid_spec,
    std::uint32_t size_level_count
) {
  if (!surface.has_value()) {
    return nullptr;
  }
  std::unique_ptr<EquationScene> scene = BuildSceneShell(std::move(built_grid), solid_spec, size_level_count);
  if (scene == nullptr) {
    return nullptr;
  }
  scene->surface = std::move(*surface);
  if (!FindSceneGeometry(*scene, scene->surface.distances())) {
    return nullptr;
  }
  return scene;
}

// The gas the caller hands to the pressure stages, one entry per cell place of the grid.
struct GasArrays {
  HeldCellValues<double> pressure_above_atmosphere;  // Pa; read only where holds_tracked_gas is 1.
  HeldCellValues<std::uint8_t> holds_tracked_gas;  // 1 in a cell that holds tracked gas.
};

// The caller's arrays and what the chain after FindLiquidSurface wrote: the air pockets, the equations and the solve.
struct ChainRun {
  HeldFaceValues<std::uint8_t> edge_is_open_to_sky;  // 1 on every face place: the grid's edges open to the sky.
  HeldCellValues<std::uint32_t> pocket_of_cell;  // The caller's array of FindAirPockets.
  std::vector<AirPocket> pocket_storage;  // The caller's list of FindAirPockets.
  AirPockets pockets;
  PressureEquations equations;
  HeldCellValues<double> pressure;  // The caller's array of SolvePressure, Pa.
  HeldFaceValues<double> velocity_after;  // The caller's array of SolvePressure, m/s along +axis.
  SolvedArrays outputs;
  std::expected<SolveResult, PressureFailure> result = std::unexpected(PressureFailure{});
};

// Runs FindAirPockets, BuildPressureEquations and SolvePressure on `scene` with the default settings, with caller
// arrays that start at kPressureSentinel and kVelocitySentinel. `gas`, when not null, goes to both the pockets and the
// equations. `committed_pockets`, when not null, is the last step's pockets handed to FindAirPockets. Null when a
// builder or a stage but the solve failed; a failed solve is left in `result`. The equations and the result live in the
// buffers of `scene` until the next run on it.
std::unique_ptr<ChainRun>
SolveChain(EquationScene& scene, const GasArrays* gas, const AirPockets* committed_pockets = nullptr) {
  auto run = std::make_unique<ChainRun>();
  const grid::StaggeredGrid& staggered_grid = scene.test_grid.grid;
  auto edge = BuildHeldFaceValues<std::uint8_t>(staggered_grid, std::uint8_t{1});
  auto pocket_of_cell = BuildHeldCellValues<std::uint32_t>(staggered_grid, kNoAirPocket);
  auto pressure = BuildHeldCellValues<double>(staggered_grid, kPressureSentinel);
  auto velocity_after = BuildHeldFaceValues<double>(staggered_grid, kVelocitySentinel);
  if (!edge.has_value() || !pocket_of_cell.has_value() || !pressure.has_value() || !velocity_after.has_value()) {
    return nullptr;
  }
  run->edge_is_open_to_sky = std::move(*edge);
  run->pocket_of_cell = std::move(*pocket_of_cell);
  run->pressure = std::move(*pressure);
  run->velocity_after = std::move(*velocity_after);
  run->pocket_storage.resize(8);

  const AirPocketSettings pocket_settings;
  const AirPocketInputs pocket_inputs = {
      .grid = &staggered_grid,
      .blocks = staggered_grid.all_blocks(),
      .geometry = scene.geometry,
      .committed = committed_pockets,
      .grid_edge_is_open_to_sky = &run->edge_is_open_to_sky.values,
      .holds_tracked_gas = gas != nullptr ? &gas->holds_tracked_gas.values : nullptr,
      .settings = pocket_settings,
      .lightest_density = kEquationDensity,
  };
  const AirPocketArrays pocket_outputs = {
      .pocket_of_cell = &run->pocket_of_cell.values,
      .pocket_storage = std::span<AirPocket>(run->pocket_storage),
  };
  const std::expected<AirPockets, PressureFailure> pockets =
      FindAirPockets(pocket_inputs, pocket_outputs, *scene.held.buffers);
  if (!pockets.has_value()) {
    return nullptr;
  }
  run->pockets = *pockets;

  EquationInputs equation_inputs = scene.inputs();
  equation_inputs.air_pockets = &run->pockets;
  if (gas != nullptr) {
    equation_inputs.gas_pressure_above_atmosphere = &gas->pressure_above_atmosphere.values;
    equation_inputs.holds_tracked_gas = &gas->holds_tracked_gas.values;
  }
  const std::expected<PressureEquations, PressureFailure> equations =
      BuildPressureEquations(equation_inputs, *scene.held.buffers);
  if (!equations.has_value()) {
    return nullptr;
  }
  run->equations = *equations;
  run->outputs = {.pressure = &run->pressure.values, .velocity_after_pressure = &run->velocity_after.values};
  run->result = SolvePressure(run->equations, kDefaultSettings, nullptr, run->outputs, *scene.held.buffers);
  return run;
}

// Writes `velocity` m/s on every face place of the axis `axis` of the scene's grid.
void WriteVelocityBeforePressure(EquationScene& scene, Axis axis, double velocity) {
  const std::size_t face_place_count =
      std::size_t{scene.test_grid.grid.counts().cell_blocks} * grid::kFacePlacesPerBlock;
  for (std::size_t place = 0; place < face_place_count; ++place) {
    if (grid::ToAxis(grid::FacePlaceIndex{static_cast<std::uint32_t>(place)}) == axis) {
      scene.arrays.velocity_before_pressure.data()[place] = velocity;
    }
  }
}

// The number of cell places of the scene's grid.
std::size_t ComputeCellPlaceCount(const EquationScene& scene) {
  return std::size_t{scene.test_grid.grid.counts().cell_blocks} * grid::kCellPlacesPerBlock;
}

// The pressure at the centre of an equation cell that the solve wrote, Pa, and the cell's centre height, m.
struct CellPressure {
  grid::CellPlaceIndex cell_index{.value = grid::kNoIndex};
  double centre_height = 0;  // m.
  double pressure = 0;  // Pa.
};

// Gives one entry per pressure equation of `run`, in equation order.
std::vector<CellPressure> ReadCellPressures(const EquationScene& scene, const ChainRun& run) {
  const grid::GridTables tables = scene.test_grid.grid.tables(RunOn::kCpu);
  const PressureArrays& arrays = ToPressureArrays(*scene.held.buffers);
  std::vector<CellPressure> cells;
  for (std::uint32_t equation = 0; equation < run.equations.equation_count; ++equation) {
    const grid::CellPlaceIndex cell_index = arrays.cell_equations.data()[equation].cell_index;
    cells.push_back({
        .cell_index = cell_index,
        .centre_height = grid::ComputeCellCenter(tables, cell_index).z,
        .pressure = run.pressure.values.data()[cell_index.value],
    });
  }
  return cells;
}

// The largest |velocity after pressure| over the connections of the equations, m/s.
double ComputeLargestConnectionSpeed(const EquationScene& scene, const ChainRun& run) {
  const PressureArrays& arrays = ToPressureArrays(*scene.held.buffers);
  double largest = 0.0;
  for (std::uint32_t index = 0; index < run.equations.connection_count; ++index) {
    const CellConnection& connection = arrays.connections.data()[index];
    largest = std::max(largest, std::abs(run.velocity_after.values.data()[connection.face_piece_index.value]));
  }
  return largest;
}

// ---- The closed box of water under gas ----

constexpr double kGasCellWidth = 0.1;  // m, every cell of the gas box.
constexpr double kGasBoxSide = 0.4;  // m, the box's extent along x and y.
constexpr double kGasBoxHeight = 0.6;  // m, the box's extent along z; the water fills it only up to the surface.
constexpr double kGasWaterSurfaceHeight = 0.43;  // m, the water's surface: inside the cell of centre z 0.45 m.
constexpr double kGasTopLiquidCentreHeight = 0.35;  // m, the centre of the water cells that touch the gas.

// The distance, m, from `position` to the rectangle with corners `low_corner` and `high_corner`, which has no
// thickness: one of its extents is 0.
double ComputeDistanceToRectangle(Vec3 position, Vec3 low_corner, Vec3 high_corner) {
  const double excess_x = std::max({low_corner.x - position.x, position.x - high_corner.x, 0.0});
  const double excess_y = std::max({low_corner.y - position.y, position.y - high_corner.y, 0.0});
  const double excess_z = std::max({low_corner.z - position.z, position.z - high_corner.z, 0.0});
  return std::sqrt((excess_x * excess_x) + (excess_y * excess_y) + (excess_z * excess_z));
}

// The distance, m, to the six sides of the box `context` (a `const contact::DomainBox*`): the smallest distance to its
// six rectangles.
double ComputeDistanceToClosedBox(Vec3 position, const void* context) {
  const contact::DomainBox& box = *static_cast<const contact::DomainBox*>(context);
  const Vec3 low = box.low_corner;
  const Vec3 high = box.high_corner;
  return std::min({
      ComputeDistanceToRectangle(position, low, {.x = low.x, .y = high.y, .z = high.z}),
      ComputeDistanceToRectangle(position, {.x = high.x, .y = low.y, .z = low.z}, high),
      ComputeDistanceToRectangle(position, low, {.x = high.x, .y = low.y, .z = high.z}),
      ComputeDistanceToRectangle(position, {.x = low.x, .y = high.y, .z = low.z}, high),
      ComputeDistanceToRectangle(position, low, {.x = high.x, .y = high.y, .z = low.z}),
      ComputeDistanceToRectangle(position, {.x = low.x, .y = low.y, .z = high.z}, high),
  });
}

// The distance to the water's surface, m: z minus the height `context` points at (a `const double*`).
double ComputeDistanceBelowHeight(Vec3 position, const void* context) {
  return position.z - *static_cast<const double*>(context);
}

// The scene of the closed box 0.4 x 0.4 x 0.6 m of cells of 0.1 m with water to kGasWaterSurfaceHeight, at rest but for
// gravity: every z face place has -g dt m/s before pressure. The cells above the water are air cells. Null when a
// builder failed.
std::unique_ptr<EquationScene> BuildGasBoxScene() {
  const contact::DomainBox box = {
      .low_corner = {.x = 0.0, .y = 0.0, .z = 0.0},
      .high_corner = {.x = kGasBoxSide, .y = kGasBoxSide, .z = kGasBoxHeight},
  };
  auto built_grid = BuildBoxGrid(RunOn::kCpu, box.low_corner, kGasCellWidth, {.x = 4, .y = 4, .z = 6});
  if (!built_grid.has_value()) {
    return nullptr;
  }
  double surface_height = kGasWaterSurfaceHeight;
  auto surface = BuildSurfaceFromFunction(built_grid->grid, ComputeDistanceBelowHeight, &surface_height, 0.0);
  const SolidSpec solid_spec = {.distance_to_solid = ComputeDistanceToClosedBox, .solid_context = &box};
  std::unique_ptr<EquationScene> scene = BuildLiquidScene(std::move(built_grid), std::move(surface), solid_spec, 1);
  if (scene == nullptr) {
    return nullptr;
  }
  WriteVelocityBeforePressure(*scene, Axis::kZ, -kEquationGravity * kStepDuration);
  return scene;
}

// Builds the gas arrays of the gas box: holds_tracked_gas is 1 in every active cell that holds air (air_volume above 0
// in the snapshot), and 0 in every other cell place. pressure_above_atmosphere is `pressure` Pa in those cells and
// kPressureSentinel in every other, which the pressure stages must not read. Empty when a builder failed.
std::optional<GasArrays> BuildGasArrays(const EquationScene& scene, double pressure) {
  const grid::StaggeredGrid& staggered_grid = scene.test_grid.grid;
  auto gas_pressure = BuildHeldCellValues<double>(staggered_grid, kPressureSentinel);
  auto holds_gas = BuildHeldCellValues<std::uint8_t>(staggered_grid, std::uint8_t{0});
  if (!gas_pressure.has_value() || !holds_gas.has_value()) {
    return std::nullopt;
  }
  const grid::GridTables tables = staggered_grid.tables(RunOn::kCpu);
  for (std::size_t place = 0; place < ComputeCellPlaceCount(scene); ++place) {
    const bool is_active = tables.cell_states[place] == grid::CellState::kActive;
    if (is_active && scene.geometry.cells->data()[place].air_volume > 0.0) {
      gas_pressure->values.data()[place] = pressure;
      holds_gas->values.data()[place] = 1;
    }
  }
  return GasArrays{.pressure_above_atmosphere = std::move(*gas_pressure), .holds_tracked_gas = std::move(*holds_gas)};
}

// Counts the cell places that hold tracked gas in `gas`.
std::size_t ComputeGasCellCount(const EquationScene& scene, const GasArrays& gas) {
  std::size_t count = 0;
  for (std::size_t place = 0; place < ComputeCellPlaceCount(scene); ++place) {
    count += gas.holds_tracked_gas.values.data()[place] != 0 ? 1U : 0U;
  }
  return count;
}

// The pressure of the water cell at `centre_height` m under a surface at kGasWaterSurfaceHeight with `gas_pressure` Pa
// above it: gas_pressure + rho g (surface - z), Pa.
double ComputeWaterPressure(double gas_pressure, double centre_height) {
  return gas_pressure + (kEquationDensity * kEquationGravity * (kGasWaterSurfaceHeight - centre_height));
}

// The bound, Pa, on the difference between a solved pressure of the gas box and ComputeWaterPressure. The solve leaves
// a velocity of at most max_volume_error_rate times the cell width (m/s) on each piece; over a depth of the surface
// height that is the pressure, summed over the pieces from the surface down to a cell centre: the velocity bound times
// the density times the depth over the step.
double ComputeGasBoxPressureBound() {
  const double velocity_bound = kDefaultSettings.max_volume_error_rate * kGasCellWidth;
  return velocity_bound * kEquationDensity * kGasWaterSurfaceHeight / kStepDuration;
}

// The largest |pressure - ComputeWaterPressure(gas_pressure, z)| over the equation cells of `run`, Pa.
double ComputeLargestWaterPressureError(const EquationScene& scene, const ChainRun& run, double gas_pressure) {
  double largest = 0.0;
  for (const CellPressure& cell : ReadCellPressures(scene, run)) {
    largest = std::max(largest, std::abs(cell.pressure - ComputeWaterPressure(gas_pressure, cell.centre_height)));
  }
  return largest;
}

// Counts the connections of `run` whose one end is air, and checks that each has exactly `gas_pressure` Pa as its
// reference pressure (the gas array's value, with no surface tension with air). Gives the number of air ends.
std::size_t CheckAirEndsReadGasPressure(const EquationScene& scene, const ChainRun& run, double gas_pressure) {
  const PressureArrays& arrays = ToPressureArrays(*scene.held.buffers);
  std::size_t air_end_count = 0;
  for (std::uint32_t index = 0; index < run.equations.connection_count; ++index) {
    const CellConnection& connection = arrays.connections.data()[index];
    const FacePieceGeometry& piece = scene.geometry.face_pieces->data()[connection.face_piece_index.value];
    if (piece.ends == FacePieceEnds::kLiquidToAir) {
      ++air_end_count;
      EXPECT_EQ(connection.reference_pressure, gas_pressure) << "face place " << connection.face_piece_index.value;
    }
  }
  return air_end_count;
}

// The design row "Gas pressure at the liquid surface": water under a sealed box of gas whose committed pressure is 200
// Pa gives p = P + rho g (H - z) in every water cell, within the solve's limit; the water is one blob referenced to the
// gas (kHasReferencePressure), and the gas cells are in no air pocket.
TEST(PressureScenesGasAndTwoLiquids, GasPressureAtLiquidSurface_PressureIsGasPlusHydrostatic_GasCellsInNoPocket) {
  constexpr double kGasPressure = 200.0;  // Pa above the atmosphere.
  const std::unique_ptr<EquationScene> scene = BuildGasBoxScene();
  ASSERT_NE(scene, nullptr);
  const std::optional<GasArrays> gas = BuildGasArrays(*scene, kGasPressure);
  ASSERT_TRUE(gas.has_value());
  EXPECT_GT(ComputeGasCellCount(*scene, *gas), std::size_t{0});

  const std::unique_ptr<ChainRun> run = SolveChain(*scene, &*gas);
  ASSERT_NE(run, nullptr);
  ASSERT_TRUE(run->result.has_value()) << static_cast<int>(run->result.error().error);

  // The gas cells belong to no air pocket, and so no pocket is listed: every air cell of the box holds gas.
  EXPECT_EQ(run->pockets.pockets.size(), std::size_t{0});
  const grid::GridTables tables = scene->test_grid.grid.tables(RunOn::kCpu);
  std::size_t gas_cell_count = 0;
  for (std::size_t place = 0; place < ComputeCellPlaceCount(*scene); ++place) {
    EXPECT_EQ(run->pocket_of_cell.values.data()[place], kNoAirPocket) << "cell place " << place;
    gas_cell_count += gas->holds_tracked_gas.values.data()[place] != 0 ? 1U : 0U;
    if (gas->holds_tracked_gas.values.data()[place] != 0) {
      EXPECT_TRUE(tables.cell_states[place] == grid::CellState::kActive) << "cell place " << place;
    }
  }
  EXPECT_EQ(gas_cell_count, std::size_t{4} * 4 * 2);

  // The water is one blob and the gas gives it its pressure.
  ASSERT_EQ(run->result->blobs.size(), std::size_t{1});
  EXPECT_EQ(run->result->blobs[0].blob_class, BlobClass::kHasReferencePressure);
  EXPECT_EQ(run->equations.equation_count, std::uint32_t{4 * 4 * 4});

  // 16 water columns each end in one air end, which reads the gas array and nothing else.
  EXPECT_EQ(CheckAirEndsReadGasPressure(*scene, *run, kGasPressure), std::size_t{16});
  EXPECT_LE(ComputeLargestWaterPressureError(*scene, *run, kGasPressure), ComputeGasBoxPressureBound());
  EXPECT_LE(ComputeLargestConnectionSpeed(*scene, *run), kDefaultSettings.max_volume_error_rate * kGasCellWidth);
}

// The pressure of the first water cell of each column (the cells under the gas) of `run`, Pa, in equation order.
std::vector<double> ReadSurfaceCellPressures(const EquationScene& scene, const ChainRun& run) {
  std::vector<double> surface_cell_pressures;
  for (const CellPressure& cell : ReadCellPressures(scene, run)) {
    if (std::abs(cell.centre_height - kGasTopLiquidCentreHeight) < 1e-9) {
      surface_cell_pressures.push_back(cell.pressure);
    }
  }
  return surface_cell_pressures;
}

// The bits of `count` doubles from `values`, for an exact comparison of two arrays.
std::vector<std::uint64_t> ToBits(const double* values, std::size_t count) {
  std::vector<std::uint64_t> bits;
  bits.reserve(count);
  for (std::size_t index = 0; index < count; ++index) {
    bits.push_back(std::bit_cast<std::uint64_t>(values[index]));
  }
  return bits;
}

// The bits of `velocity_after` on the face places whose piece has liquid at an end, in place order. The faces with no
// liquid at either end are no connection: the solve gives them back the velocity before pressure, so they are left out.
std::vector<std::uint64_t> ToConnectedFaceBits(const EquationScene& scene, const double* velocity_after) {
  const std::size_t face_place_count =
      std::size_t{scene.test_grid.grid.counts().cell_blocks} * grid::kFacePlacesPerBlock;
  std::vector<std::uint64_t> bits;
  for (std::size_t place = 0; place < face_place_count; ++place) {
    if (scene.geometry.face_pieces->data()[place].ends != FacePieceEnds::kNoLiquid) {
      bits.push_back(std::bit_cast<std::uint64_t>(velocity_after[place]));
    }
  }
  return bits;
}

// Writes to every cell that holds tracked gas the values that no gas array carries: a carried pressure, a density, a
// bulk stiffness and an added volume rate that have no meaning in a gas cell, and to every face place whose piece has
// no liquid at either end (so the faces between two gas cells) a velocity before pressure of 5 m/s. None of them may
// change a solve.
void WriteOtherInputsOfGasCells(EquationScene& scene, const GasArrays& gas) {
  const std::size_t face_place_count =
      std::size_t{scene.test_grid.grid.counts().cell_blocks} * grid::kFacePlacesPerBlock;
  for (std::size_t place = 0; place < face_place_count; ++place) {
    if (scene.geometry.face_pieces->data()[place].ends == FacePieceEnds::kNoLiquid) {
      scene.arrays.velocity_before_pressure.data()[place] = 5.0;  // m/s.
    }
  }
  for (std::size_t place = 0; place < ComputeCellPlaceCount(scene); ++place) {
    if (gas.holds_tracked_gas.values.data()[place] != 0) {
      scene.arrays.carried_pressure.data()[place] = 9.0e5;  // Pa.
      scene.arrays.mixture_density.data()[place] = 123.0;  // kg/m3.
      scene.arrays.bulk_stiffness.data()[place] = 5.0;  // Pa.
      scene.arrays.added_volume_rate.data()[place] = 1.0e3;  // m3/s.
    }
  }
}

// The design row "Rising gas pressure followed each solve": the hydrostatic box with no sealed gas blob given, solved
// three times with the committed gas pressure array at 100, 150 and 225 Pa. The pressure of each water cell under the
// gas in solve k follows the k-th array (the gas pressure of the step before is the caller's to hand in: the stages
// read the array they are given and keep no copy of it). A fourth solve that repeats 150 Pa with every other input of
// the gas cells changed (their carried pressure, density, stiffness and added volume rate, the velocity before pressure
// of the faces between them, and a committed air pocket history that covers them) gives the bits of the second: the
// gas path reads the committed array only.
TEST(PressureScenesGasAndTwoLiquids, RisingGasPressure_FollowedEachSolve_OnlyTheCommittedArrayIsRead) {
  const std::array<double, 3> gas_pressures = {100.0, 150.0, 225.0};  // Pa above the atmosphere, one per solve.
  const std::unique_ptr<EquationScene> scene = BuildGasBoxScene();
  ASSERT_NE(scene, nullptr);
  const std::size_t cell_place_count = ComputeCellPlaceCount(*scene);

  std::vector<std::uint64_t> second_pressure_bits;
  std::vector<std::uint64_t> second_velocity_bits;
  std::vector<double> previous_surface_pressures;
  for (std::size_t solve = 0; solve < gas_pressures.size(); ++solve) {
    const double gas_pressure = gas_pressures[solve];
    const std::optional<GasArrays> gas = BuildGasArrays(*scene, gas_pressure);
    ASSERT_TRUE(gas.has_value());
    const std::unique_ptr<ChainRun> run = SolveChain(*scene, &*gas);
    ASSERT_NE(run, nullptr) << "solve " << solve;
    ASSERT_TRUE(run->result.has_value()) << "solve " << solve << ": " << static_cast<int>(run->result.error().error);
    ASSERT_EQ(run->result->blobs.size(), std::size_t{1});
    EXPECT_EQ(run->result->blobs[0].blob_class, BlobClass::kHasReferencePressure);
    EXPECT_EQ(CheckAirEndsReadGasPressure(*scene, *run, gas_pressure), std::size_t{16}) << "solve " << solve;

    // Each water cell under the gas follows this solve's array: P_k + rho g (H - z), and the cells below it too.
    const std::vector<double> surface_pressures = ReadSurfaceCellPressures(*scene, *run);
    ASSERT_EQ(surface_pressures.size(), std::size_t{16});
    const double expected_surface_pressure = ComputeWaterPressure(gas_pressure, kGasTopLiquidCentreHeight);
    for (const double surface_pressure : surface_pressures) {
      EXPECT_NEAR(surface_pressure, expected_surface_pressure, ComputeGasBoxPressureBound()) << "solve " << solve;
    }
    EXPECT_LE(ComputeLargestWaterPressureError(*scene, *run, gas_pressure), ComputeGasBoxPressureBound());
    if (!previous_surface_pressures.empty()) {
      const double expected_rise = gas_pressure - gas_pressures[solve - 1];
      EXPECT_NEAR(
          surface_pressures[0] - previous_surface_pressures[0],
          expected_rise,
          2.0 * ComputeGasBoxPressureBound()
      ) << "solve "
        << solve;
    }
    previous_surface_pressures = surface_pressures;
    if (solve == 1) {
      second_pressure_bits = ToBits(run->pressure.values.data(), cell_place_count);
      second_velocity_bits = ToConnectedFaceBits(*scene, run->velocity_after.values.data());
    }
  }

  // The repeat of 150 Pa with the other inputs of the gas cells changed.
  const std::optional<GasArrays> repeated_gas = BuildGasArrays(*scene, gas_pressures[1]);
  ASSERT_TRUE(repeated_gas.has_value());
  WriteOtherInputsOfGasCells(*scene, *repeated_gas);
  // The history: the pockets that the same scene gives with no gas at all, where the air over the water is one enclosed
  // pocket that covers every gas cell.
  const std::unique_ptr<ChainRun> history_run = SolveChain(*scene, nullptr);
  ASSERT_NE(history_run, nullptr);
  ASSERT_GE(history_run->pockets.pockets.size(), std::size_t{1});
  const std::unique_ptr<ChainRun> repeated_run = SolveChain(*scene, &*repeated_gas, &history_run->pockets);
  ASSERT_NE(repeated_run, nullptr);
  ASSERT_TRUE(repeated_run->result.has_value());
  EXPECT_EQ(ToBits(repeated_run->pressure.values.data(), cell_place_count), second_pressure_bits);
  EXPECT_EQ(ToConnectedFaceBits(*scene, repeated_run->velocity_after.values.data()), second_velocity_bits);
}

// ---- Two liquids at rest ----

constexpr double kLayeredBoundaryHeight = 0.2375;  // m, the plane between the water below and the oil above.
constexpr double kLayeredTopHeight = 0.6;  // m, the oil's surface under the air.
constexpr double kLayeredBoxHeight = 0.8;  // m, the open-top box's height.
constexpr double kLayeredBoxSide = 0.4;  // m, the box's extent along x and y.
constexpr double kWaterDensity = 1000.0;  // kg/m3, the low material (material 0).
constexpr double kOilDensity = 800.0;  // kg/m3, the high material (material 1), lighter, above the water.
// No unit: low_share is 0.0125 / 0.05 from the plane and the cell centres, exact up to round-off.
constexpr double kLayeredShareTolerance = 1e-12;
// The boundary's jump is - sigma x curvature; the curvature of a plane is 0 up to 1e-9 1/m (the bound of the boundary
// tests), so the jump is below sigma x 1e-9 Pa.
constexpr double kLayeredJumpBound = kBoundarySurfaceTension * 1e-9;  // Pa.
// One for each of the 8 x 8 columns of 0.05 m cells, on both grids (the boundary lies in the 0.05 m part).
constexpr std::size_t kLayeredBoundaryPieceCount = 64;

// Where the two layers are, and the share the boundary pieces must have.
struct Layers {
  double boundary_height = 0;  // m, the plane between the water below and the oil above.
  double top_height = 0;  // m, the oil's surface under the air.
  double low_share = 0;  // No unit: the share of a boundary piece that the low material (water) holds.
};

// The layers of the formula fields: the plane at 0.2375 m, 0.0125 m above the centre of the water cell of a cell pair
// 0.05 m apart (share 0.25), and the oil's surface at 0.6 m.
constexpr Layers kFormulaLayers = {
    .boundary_height = kLayeredBoundaryHeight,
    .top_height = kLayeredTopHeight,
    .low_share = 0.25,
};

// The density of the liquid at `centre_height`, kg/m3: water below the boundary plane, oil above it.
double ComputeLayeredDensity(double centre_height, const Layers& layers) {
  return centre_height < layers.boundary_height ? kWaterDensity : kOilDensity;
}

// The pressure of the layered liquids at rest at `height` m, Pa: g times the oil above the height plus the water above
// it, from the top surface at layers.top_height (no air pressure).
double ComputeLayeredPressure(double height, const Layers& layers) {
  const double oil_depth = layers.top_height - std::max(height, layers.boundary_height);
  const double water_depth = std::max(layers.boundary_height - height, 0.0);
  return kEquationGravity * ((kOilDensity * oil_depth) + (kWaterDensity * water_depth));
}

// Builds the scene of oil over water in an open-top box 0.4 x 0.4 x 0.8 m on `built_grid` (the open top stands for the
// closed box of the design table: the air over the oil is at atmosphere either way): the three fields of
// BuildTwoLiquidSurfaces (the plane at kLayeredBoundaryHeight, the oil to kLayeredTopHeight), FindLiquidSurface from
// the all-liquids field, then FindMaterialBoundaries from the two material fields with kBoundarySurfaceTension. The
// list it found is copied to the arrays' material_boundaries (ascending face place); every cell has the density of its
// liquid by the height of its centre; every z face place has -g dt m/s before pressure. Null when a builder or a stage
// failed.
std::unique_ptr<EquationScene>
BuildTwoLiquidScene(std::expected<grid::TestGrid, grid::GridFailure> built_grid, std::uint32_t size_level_count) {
  if (!built_grid.has_value()) {
    return nullptr;
  }
  auto fields = BuildTwoLiquidSurfaces(built_grid->grid, kLayeredBoundaryHeight, kLayeredTopHeight);
  if (!fields.has_value()) {
    return nullptr;
  }
  const contact::DomainBox box = {
      .low_corner = {.x = 0.0, .y = 0.0, .z = 0.0},
      .high_corner = {.x = kLayeredBoxSide, .y = kLayeredBoxSide, .z = kLayeredBoxHeight},
  };
  const SolidSpec solid_spec = {.distance_to_solid = DistanceToOpenTopBox, .solid_context = &box};
  std::unique_ptr<EquationScene> scene = BuildLiquidScene(
      std::move(built_grid),
      std::expected<SurfaceArrays, grid::GridFailure>(std::move(fields->all_liquids)),
      solid_spec,
      size_level_count
  );
  if (scene == nullptr) {
    return nullptr;
  }
  const grid::StaggeredGrid& staggered_grid = scene->test_grid.grid;
  const MaterialBoundaryInputs boundary_inputs = {
      .grid = &staggered_grid,
      .blocks = staggered_grid.all_blocks(),
      .geometry = scene->geometry,
      .low_material = fields->low_material.distances(),
      .high_material = fields->high_material.distances(),
      .surface_tension = kBoundarySurfaceTension,
  };
  const std::expected<std::span<const MaterialBoundary>, PressureFailure> boundaries =
      FindMaterialBoundaries(boundary_inputs, *scene->held.buffers);
  if (!boundaries.has_value()) {
    return nullptr;
  }
  for (const MaterialBoundary& boundary : *boundaries) {
    scene->arrays.material_boundaries.push_back(boundary);
  }
  WriteVelocityBeforePressure(*scene, Axis::kZ, -kEquationGravity * kStepDuration);
  const grid::GridTables tables = staggered_grid.tables(RunOn::kCpu);
  for (std::size_t place = 0; place < ComputeCellPlaceCount(*scene); ++place) {
    const double centre_height =
        grid::ComputeCellCenter(tables, grid::CellPlaceIndex{static_cast<std::uint32_t>(place)}).z;
    scene->arrays.mixture_density.data()[place] = ComputeLayeredDensity(centre_height, kFormulaLayers);
  }
  return scene;
}

std::unique_ptr<EquationScene> BuildLayeredBoxScene() {
  return BuildTwoLiquidScene(BuildLayeredBoxGrid(RunOn::kCpu), 1);
}

std::unique_ptr<EquationScene> BuildLayeredTwoSizeLevelScene() {
  return BuildTwoLiquidScene(BuildLayeredTwoSizeLevelGrid(RunOn::kCpu), 2);
}

// ---- Two liquids from particles ----

// m, between the particle layers at z 0.2375 m and 0.2625 m of the 0.05 m cells: the water's particles are those below
// it.
constexpr double kParticleSplitHeight = 0.25;

// The layers that the particle field of the scenes below gives, from the field, not from the split height. Particles
// sit at a quarter width from the centre of their cell, with radius half a width, so the distance field at a cell
// centre is (distance to the nearest particle) - radius. Of the water's field and the oil's field, which mirror each
// other about z = kParticleSplitHeight, the boundary distance (water - oil) / 2 is 0 at the split, and the two cell
// centres 0.025 m below and above it have it equal and opposite: low_share 0.5. The top surface lies where the
// all-liquids field crosses 0 between the centre of the highest cell of particles (its value -(1/2 - sqrt(3)/4) w for
// a cell width w, the nearest particle being sqrt(3) w / 4 away) and the centre of the air cell above it (its value
// sqrt((3/4)^2 + 2 (1/4)^2) w - w/2, the nearest particle being 3/4 w up and 1/4 w to the side in x and y), one width
// apart: linear between the two, which is 0.169 of a width above the centre of the highest cell. `top_cell_width` is
// that cell's width, m: 0.05 m on the grid of one size level, 0.1 m on the grid of two (the oil's top cells are big).
Layers BuildParticleLayers(double top_cell_width) {
  const double value_in_cell = (0.5 - (std::numbers::sqrt3 / 4.0));  // In widths, the field's value is minus this.
  const double value_in_air_cell = std::sqrt((0.75 * 0.75) + (2.0 * 0.25 * 0.25)) - 0.5;  // In widths.
  const double crossing_in_widths = value_in_cell / (value_in_cell + value_in_air_cell);
  const double top_cell_centre = kLayeredTopHeight - (top_cell_width / 2.0);  // m.
  return {
      .boundary_height = kParticleSplitHeight,
      .top_height = top_cell_centre + (crossing_in_widths * top_cell_width),
      .low_share = 0.5,
  };
}

// Builds the scene of oil over water from particles in the open-top box on `built_grid`, through the public path:
// BuildLayeredCellEighthParticles with a split at kParticleSplitHeight (water below it, oil from there up, cells to
// kLayeredTopHeight), ComputeDistanceToSurface for all liquids and then for each material (surface_tension_max
// kBoundarySurfaceTension, so the curvature points exist), FindLiquidSurface from the all-liquids field, then
// FindMaterialBoundaries from the two material fields. The boundary list goes to the arrays as BuildTwoLiquidScene does
// it; every cell has the density of its liquid by the height of its centre; every z face place has -g dt m/s before
// pressure.
//
// The curvature records of every call are the one buffer curvature_point_distances, which the next call writes again
// (SurfaceDistances says its arrays stay valid until the buffers are written again). So the scene keeps the water's
// records in a copy of its own right after the water's call and hands that copy to FindMaterialBoundaries with the
// oil's field, whose records are the buffer's when the call is made. Null when a builder or a stage failed.
std::unique_ptr<EquationScene> BuildTwoLiquidParticleScene(
    std::expected<grid::TestGrid, grid::GridFailure> built_grid,
    std::uint32_t size_level_count
) {
  const contact::DomainBox box = {
      .low_corner = {.x = 0.0, .y = 0.0, .z = 0.0},
      .high_corner = {.x = kLayeredBoxSide, .y = kLayeredBoxSide, .z = kLayeredBoxHeight},
  };
  const SolidSpec solid_spec = {.distance_to_solid = DistanceToOpenTopBox, .solid_context = &box};
  std::unique_ptr<EquationScene> scene = BuildSceneShell(std::move(built_grid), solid_spec, size_level_count);
  if (scene == nullptr) {
    return nullptr;
  }
  const grid::StaggeredGrid& staggered_grid = scene->test_grid.grid;
  const std::vector<particles::MaterialParticlesSettings> materials = {
      {.material_id = 1, .ingredient_count = 1},
      {.material_id = 2, .ingredient_count = 1},
  };
  const MaterialSplit split = {.upper_from_height = kParticleSplitHeight, .upper_density = kOilDensity};
  auto eighths = BuildLayeredCellEighthParticles(staggered_grid, kLayeredTopHeight, materials, split);
  if (!eighths.has_value()) {
    return nullptr;
  }
  const std::array<std::uint8_t, 2> both_counted = {1, 1};
  const auto compute_field = [&](std::uint32_t material_index) {
    const SurfaceDistanceInputs inputs = {
        .grid = &staggered_grid,
        .blocks = staggered_grid.all_blocks(),
        .particles_try = &eighths->particles_try,
        .material_is_counted = both_counted,
        .material_index = material_index,
        .particle_radius_in_cell_widths = 0.5,
        .surface_tension_max = kBoundarySurfaceTension,
    };
    return ComputeDistanceToSurface(inputs, *scene->held.buffers);
  };
  const std::expected<SurfaceDistances, PressureFailure> all_liquids = compute_field(kAllLiquidMaterials);
  std::expected<SurfaceDistances, PressureFailure> water = compute_field(0);
  if (!all_liquids.has_value() || !water.has_value()) {
    return nullptr;
  }
  std::vector<DistancesAtCurvaturePoints> saved_water_points;
  for (const DistancesAtCurvaturePoints& points : water->around_surface_cells) {
    saved_water_points.push_back(points);
  }
  const std::expected<SurfaceDistances, PressureFailure> oil = compute_field(1);
  if (!oil.has_value()) {
    return nullptr;
  }
  water->around_surface_cells = std::span<const DistancesAtCurvaturePoints>(saved_water_points);
  if (!FindSceneGeometry(*scene, *all_liquids)) {
    return nullptr;
  }
  const MaterialBoundaryInputs boundary_inputs = {
      .grid = &staggered_grid,
      .blocks = staggered_grid.all_blocks(),
      .geometry = scene->geometry,
      .low_material = *water,
      .high_material = *oil,
      .surface_tension = kBoundarySurfaceTension,
  };
  const std::expected<std::span<const MaterialBoundary>, PressureFailure> boundaries =
      FindMaterialBoundaries(boundary_inputs, *scene->held.buffers);
  if (!boundaries.has_value()) {
    return nullptr;
  }
  for (const MaterialBoundary& boundary : *boundaries) {
    scene->arrays.material_boundaries.push_back(boundary);
  }
  WriteVelocityBeforePressure(*scene, Axis::kZ, -kEquationGravity * kStepDuration);
  const grid::GridTables tables = staggered_grid.tables(RunOn::kCpu);
  for (std::size_t place = 0; place < ComputeCellPlaceCount(*scene); ++place) {
    const double centre_height =
        grid::ComputeCellCenter(tables, grid::CellPlaceIndex{static_cast<std::uint32_t>(place)}).z;
    scene->arrays.mixture_density.data()[place] = centre_height < kParticleSplitHeight ? kWaterDensity : kOilDensity;
  }
  return scene;
}

// The pressure of each equation cell of two liquids at rest, the jump of the boundary and the velocity after. All
// checks are against the solve's limit (the velocity bound is max_volume_error_rate times `largest_cell_width`, m/s;
// the pressure bound that velocity times the density of the water times the depth of the oil's surface over the step,
// Pa).
//
// The boundary: FindMaterialBoundaries lists the 64 pieces of the plane, each with low_share of `layers` to 1e-12 and a
// jump of -sigma x curvature that is 0 up to the curvature bound. Each of them is a connection whose face density is
// low_share x 1000 + (1 - low_share) x 800 kg/m3 (850 kg/m3 for the share 0.25). The water pressure at the boundary
// (the cell below it less rho_water g times its distance) and the oil pressure at it (the cell above it plus rho_oil g
// times its distance) are both rho_oil g h, h the depth of the oil above the plane (0.3625 m for the formula fields):
// the pressure does not jump at the plane, and the oil's weight is what the water carries.
void CheckTwoLiquidsAtRest(std::unique_ptr<EquationScene> scene, double largest_cell_width, const Layers& layers) {
  ASSERT_NE(scene, nullptr);
  const std::vector<MaterialBoundary>& boundaries = scene->arrays.material_boundaries;
  ASSERT_EQ(boundaries.size(), kLayeredBoundaryPieceCount);
  for (const MaterialBoundary& boundary : boundaries) {
    EXPECT_NEAR(boundary.low_share, layers.low_share, kLayeredShareTolerance);
    EXPECT_EQ(boundary.surface_tension, kBoundarySurfaceTension);
    EXPECT_EQ(grid::ToAxis(boundary.face_piece_index), Axis::kZ);
  }

  const std::unique_ptr<ChainRun> run = SolveChain(*scene, nullptr);
  ASSERT_NE(run, nullptr);
  ASSERT_TRUE(run->result.has_value()) << static_cast<int>(run->result.error().error);
  ASSERT_EQ(run->result->blobs.size(), std::size_t{1});
  EXPECT_EQ(run->result->blobs[0].blob_class, BlobClass::kHasReferencePressure);

  const double velocity_bound = kDefaultSettings.max_volume_error_rate * largest_cell_width;
  const double pressure_bound = velocity_bound * kWaterDensity * layers.top_height / kStepDuration;

  // The pressure of every cell: oil's weight above the boundary, and the water's weight under it.
  double largest_pressure_error = 0.0;
  for (const CellPressure& cell : ReadCellPressures(*scene, *run)) {
    largest_pressure_error =
        std::max(largest_pressure_error, std::abs(cell.pressure - ComputeLayeredPressure(cell.centre_height, layers)));
  }
  EXPECT_LE(largest_pressure_error, pressure_bound);

  // The liquids stay at rest: no connection has more than the solve's limit of velocity after pressure.
  EXPECT_LE(ComputeLargestConnectionSpeed(*scene, *run), velocity_bound);

  // The boundary connections: the face density of the two shares, and the jump.
  const grid::GridTables tables = scene->test_grid.grid.tables(RunOn::kCpu);
  const PressureArrays& arrays = ToPressureArrays(*scene->held.buffers);
  const double oil_depth = layers.top_height - layers.boundary_height;  // m.
  const double expected_boundary_pressure = kOilDensity * kEquationGravity * oil_depth;  // Pa.
  std::size_t boundary_connection_count = 0;
  for (std::uint32_t index = 0; index < run->equations.connection_count; ++index) {
    const CellConnection& connection = arrays.connections.data()[index];
    const bool is_boundary_piece = std::ranges::any_of(boundaries, [&connection](const MaterialBoundary& boundary) {
      return boundary.face_piece_index.value == connection.face_piece_index.value;
    });
    if (!is_boundary_piece) {
      continue;
    }
    ++boundary_connection_count;
    EXPECT_NEAR(
        connection.face_density,
        (layers.low_share * kWaterDensity) + ((1.0 - layers.low_share) * kOilDensity),
        1e-9
    );
    EXPECT_LE(std::abs(connection.pressure_jump), kLayeredJumpBound)
        << "face place " << connection.face_piece_index.value;

    const grid::CellPlaceIndex water_cell = grid::FindCellLow(tables, connection.face_piece_index);
    const grid::CellPlaceIndex oil_cell = grid::FindCellHigh(tables, connection.face_piece_index);
    const double water_height = grid::ComputeCellCenter(tables, water_cell).z;
    const double oil_height = grid::ComputeCellCenter(tables, oil_cell).z;
    const double water_side_pressure = run->pressure.values.data()[water_cell.value]
        - (kWaterDensity * kEquationGravity * (layers.boundary_height - water_height));
    const double oil_side_pressure = run->pressure.values.data()[oil_cell.value]
        + (kOilDensity * kEquationGravity * (oil_height - layers.boundary_height));
    EXPECT_NEAR(water_side_pressure, expected_boundary_pressure, pressure_bound);
    EXPECT_NEAR(oil_side_pressure, expected_boundary_pressure, pressure_bound);
    EXPECT_NEAR(water_side_pressure - oil_side_pressure, -connection.pressure_jump, 2.0 * pressure_bound);
  }
  EXPECT_EQ(boundary_connection_count, kLayeredBoundaryPieceCount);
}

TEST(PressureScenesGasAndTwoLiquids, TwoLiquidsAtRest_OneSizeLevel_PressureJumpsByOilWeightAcrossLayers) {
  CheckTwoLiquidsAtRest(BuildLayeredBoxScene(), 0.05, kFormulaLayers);
}

TEST(PressureScenesGasAndTwoLiquids, TwoLiquidsAtRest_TwoSizeLevels_PressureJumpsByOilWeightAcrossLayers) {
  CheckTwoLiquidsAtRest(BuildLayeredTwoSizeLevelScene(), 0.1, kFormulaLayers);
}

// The two-liquid test on the public path of the stages, from particles. The check is that of the formula fields, with
// the layers the particle field gives (BuildParticleLayers): low_share 0.5, the layered pressure, the velocity after,
// and the boundary's jump, which is sigma x the curvature of a plane: measured below 1e-15 1/m of curvature, so below
// sigma x 1e-9 Pa here too.
TEST(PressureScenesGasAndTwoLiquids, TwoLiquidsFromParticles_OneSizeLevel_PressureJumpsByOilWeightAcrossLayers) {
  CheckTwoLiquidsAtRest(
      BuildTwoLiquidParticleScene(BuildLayeredBoxGrid(RunOn::kCpu), 1),
      0.05,
      BuildParticleLayers(0.05)
  );
}

TEST(PressureScenesGasAndTwoLiquids, TwoLiquidsFromParticles_TwoSizeLevels_PressureJumpsByOilWeightAcrossLayers) {
  CheckTwoLiquidsAtRest(
      BuildTwoLiquidParticleScene(BuildLayeredTwoSizeLevelGrid(RunOn::kCpu), 2),
      0.1,
      BuildParticleLayers(0.1)
  );
}

// ---- A cell content of gas beside a cell content of liquid ----

// The words that a run of the chain leaves: the equations, the connections, the blobs, the report of the check and the
// two arrays the solve writes, each as the bits of its fields (padding skipped), and the counts of the solve.
struct ChainWords {
  std::vector<std::uint64_t> cell_equations;
  std::vector<std::uint64_t> connections;
  std::vector<std::uint64_t> blobs;
  std::vector<std::uint64_t> report;
  std::vector<std::uint64_t> pressure;
  std::vector<std::uint64_t> velocity_after;
  std::vector<std::uint64_t> counts;
  std::uint32_t equation_count = 0;
  std::size_t changed_cell_count = 0;  // Cells whose content was changed from kLiquid to kGas before the run.
};

// The bits of the report's fields, in declaration order.
std::vector<std::uint64_t> ToReportWords(const FlowImbalanceReport& report) {
  return {
      std::bit_cast<std::uint64_t>(report.max_volume_error_rate),
      std::uint64_t{report.worst_cell_index.value},
      std::bit_cast<std::uint64_t>(report.net_volume_change),
      std::bit_cast<std::uint64_t>(report.total_volume_change),
      std::bit_cast<std::uint64_t>(report.equation_error_norm),
      std::bit_cast<std::uint64_t>(report.max_sealed_gas_volume_error_rate),
  };
}

// Runs the chain on `scene` after giving every cell of content kLiquid the content `content` in the snapshot, and gives
// the words of what it left. Empty when `scene` is null or a stage failed.
std::optional<ChainWords> SolveWithContentOfLiquidCells(std::unique_ptr<EquationScene> scene, CellContent content) {
  if (scene == nullptr) {
    return std::nullopt;
  }
  PressureArrays& arrays = ToPressureArrays(*scene->held.buffers);
  ChainWords words;
  for (std::size_t place = 0; place < ComputeCellPlaceCount(*scene); ++place) {
    CellGeometry& cell = arrays.cell_geometry.data()[place];
    if (cell.content == CellContent::kLiquid && content != CellContent::kLiquid) {
      cell.content = content;
      ++words.changed_cell_count;
    }
  }
  const std::unique_ptr<ChainRun> run = SolveChain(*scene, nullptr);
  if (run == nullptr || !run->result.has_value()) {
    return std::nullopt;
  }
  const std::uint32_t connection_count = run->equations.connection_count;
  words.equation_count = run->equations.equation_count;
  words.cell_equations =
      ToFieldWords(std::span<const CellEquation>(arrays.cell_equations.data(), run->equations.equation_count));
  words.connections = ToFieldWords(std::span<const CellConnection>(arrays.connections.data(), connection_count));
  words.blobs = ToFieldWords(std::span<const PressureBlob>(run->result->blobs));
  words.report = ToReportWords(run->result->report);
  words.pressure = ToBits(run->pressure.values.data(), ComputeCellPlaceCount(*scene));
  words.velocity_after = ToBits(
      run->velocity_after.values.data(),
      std::size_t{scene->test_grid.grid.counts().cell_blocks} * grid::kFacePlacesPerBlock
  );
  words.counts = {
      static_cast<std::uint64_t>(run->result->iteration_count),
      static_cast<std::uint64_t>(run->result->restart_count),
      static_cast<std::uint64_t>(run->result->ladder_rung_count),
      run->result->blobs_without_direct_solve,
      connection_count,
  };
  return words;
}

// Solves the scene that `build` makes twice, once with its liquid cells as they are and once with each of them given
// the content kGas in the snapshot, and expects the equations, the blobs, the report, the pressure and the velocity
// after to be the same to the bit. The same scene is rebuilt for the second run, so the two snapshots differ in that
// one field only.
void CheckGasContentIsLiquidContent(std::unique_ptr<EquationScene> (*build)()) {
  const std::optional<ChainWords> as_liquid = SolveWithContentOfLiquidCells(build(), CellContent::kLiquid);
  const std::optional<ChainWords> as_gas = SolveWithContentOfLiquidCells(build(), CellContent::kGas);
  ASSERT_TRUE(as_liquid.has_value());
  ASSERT_TRUE(as_gas.has_value());
  EXPECT_EQ(as_liquid->changed_cell_count, std::size_t{0});
  EXPECT_GT(as_gas->changed_cell_count, std::size_t{0});
  EXPECT_GT(as_liquid->equation_count, std::uint32_t{0});
  EXPECT_EQ(as_gas->equation_count, as_liquid->equation_count);
  EXPECT_EQ(as_gas->cell_equations, as_liquid->cell_equations);
  EXPECT_EQ(as_gas->connections, as_liquid->connections);
  EXPECT_EQ(as_gas->blobs, as_liquid->blobs);
  EXPECT_EQ(as_gas->report, as_liquid->report);
  EXPECT_EQ(as_gas->counts, as_liquid->counts);
  EXPECT_EQ(as_gas->pressure, as_liquid->pressure);
  EXPECT_EQ(as_gas->velocity_after, as_liquid->velocity_after);
}

TEST(PressureScenesGasAndTwoLiquids, CellContentGas_SameAsLiquid_WaterColumn) {
  CheckGasContentIsLiquidContent(BuildGasBoxScene);
}

TEST(PressureScenesGasAndTwoLiquids, CellContentGas_SameAsLiquid_TwoLiquidsOnTwoSizeLevels) {
  CheckGasContentIsLiquidContent(BuildLayeredTwoSizeLevelScene);
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::pressure
