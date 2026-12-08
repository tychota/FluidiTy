// Two liquids that do not mix, stepped by hand on the CPU: the boundary between them is moved after each solve and the
// fields are built again from the moved boundary before the next.
//
// The scene is a box 0.4 x 0.4 x 0.8 m of cells of 0.05 m (8 x 8 x 16 = 1,024 cells): a floor and four side walls, a
// top that is open to the air at atmosphere (the air over the upper liquid is at atmosphere either way, as in
// pressure_scenes_gas_and_two_liquids.test.cc), the lower liquid up to the boundary near z = 0.2375 m and the upper
// liquid from there to the surface at z = 0.6 m. The walls lie on grid planes, so the solid distance reads exactly 0 at
// the corners of every wall face and the solid cuts nothing from the cells beside it: each of those cells holds a full
// cell of liquid, and each wall face piece is closed (open area 0) with a solid at one end.
//
// One step, in this order (every step of every test below):
//   1. velocity before pressure: the velocity after pressure of the last step on every piece of the connections (x, y
//      and z), 0 on the other face places, and -g dt added on every z face place. No advection is applied: the
//      velocities are small and the test is about the pressure and the boundary.
//   2. the two material fields from the boundary as it stands (a formula of x and z), FindMaterialBoundaries, the list
//      copied to the arrays, and the density of each cell by the side of the boundary its centre is on
//      (BuildFieldsAndList). The liquid surface at the top does not move, so its all-liquids field and its geometry are
//      built once.
//   3. the chain: air pockets, equations, solve.
//   4. the boundary moved: in each of the 8 columns of cells along x, the boundary height rises by dt times the mean
//      velocity after pressure of the crossed pieces of the column (ApplyBoundaryMove).
// Every step asserts the boundary it was given: each crossed piece has the low share of the height that column had
// when the step began, so a step that left the fields at an older boundary fails (CheckListMatchesBoundary).
//
// The materials: material 0 is the low material (below the boundary), material 1 the high one. A scene gives each its
// density; the density of a cell is set by hand from its centre, never read from a field.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <iostream>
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
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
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
#include "fluidity/pressure/testing/held_values.h"
#include "fluidity/pressure/testing/material_boundary_scenes.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

// clang-tidy: a test expands one branch for each EXPECT_ macro, so a loop of checks counts as complex.
// NOLINTBEGIN(readability-function-cognitive-complexity)

constexpr double kStepDuration = 0.005;  // s.
constexpr double kPressureSentinel = 7.0e7;  // Pa, in every cell of the caller's pressure array before the solve.
constexpr double kVelocitySentinel = 3.0e7;  // m/s, in every face place of the caller's velocity array before it.
const SolveSettings kDefaultSettings;

constexpr double kCellWidth = 0.05;  // m, every cell of the layered box.
constexpr double kBoxSide = 0.4;  // m, the box's extent along x and y.
constexpr double kBoxHeight = 0.8;  // m, the box's extent along z.
constexpr double kTopHeight = 0.6;  // m, the surface of the upper liquid under the air.
constexpr double kRestHeight = 0.2375;  // m, the flat boundary: 0.0125 m above the centre of the cells below it.
constexpr std::size_t kColumnCount = 8;  // Columns of cells along x (and along y) in the box.
constexpr std::size_t kBoundaryPieceCount = kColumnCount * kColumnCount;  // One crossed piece per column of cells.
constexpr double kWaterDensity = 1000.0;  // kg/m3.
constexpr double kOilDensity = 800.0;  // kg/m3, lighter than water.
// A share is (boundary height - low centre) / 0.05 m, exact up to round-off.
constexpr double kShareTolerance = 1e-9;

// ---- The boundary between the liquids, as a formula ----

// Where the boundary is: its height in each column of cells along x. It does not depend on y.
struct BoundaryPlace {
  // m, world: the boundary's z in the column whose cell centres are at x = (k + 1/2) kCellWidth.
  std::array<double, kColumnCount> column_height{};
};

// The x of the cell centres of column `column`, m.
double ComputeColumnCentreX(std::size_t column) {
  return (static_cast<double>(column) + 0.5) * kCellWidth;
}

// The boundary's height at `position_x` m: linear between the column centres, the end columns' height beyond them. At a
// column centre it is that column's height.
double ComputeBoundaryHeight(const BoundaryPlace& place, double position_x) {
  const double position_in_columns = (position_x / kCellWidth) - 0.5;
  if (position_in_columns <= 0.0) {
    return place.column_height.front();
  }
  if (position_in_columns >= static_cast<double>(kColumnCount - 1)) {
    return place.column_height.back();
  }
  const auto low_column = static_cast<std::size_t>(std::floor(position_in_columns));
  const double fraction = position_in_columns - static_cast<double>(low_column);
  return place.column_height[low_column] * (1.0 - fraction) + place.column_height[low_column + 1] * fraction;
}

// A flat boundary at `height` m.
BoundaryPlace BuildFlatBoundary(double height) {
  BoundaryPlace place;
  place.column_height.fill(height);
  return place;
}

// The bump of the bump tests: kRestHeight + amplitude cos(2 pi x / 0.4) at each column centre, amplitude in m.
BoundaryPlace BuildBumpBoundary(double amplitude) {
  BoundaryPlace place;
  for (std::size_t column = 0; column < kColumnCount; ++column) {
    place.column_height[column] =
        kRestHeight + amplitude * std::cos(2.0 * std::numbers::pi * ComputeColumnCentreX(column) / kBoxSide);
  }
  return place;
}

// The mean height of the boundary over the columns, m.
double ComputeMeanHeight(const BoundaryPlace& place) {
  double sum = 0.0;
  for (const double height : place.column_height) {
    sum += height;
  }
  return sum / static_cast<double>(kColumnCount);
}

// The amplitude of the boundary's cos(2 pi x / 0.4) part, m: the cosine component of its height above the mean on the
// cosine at the column centres (the squares of the 8 cosines sum to 4). It is the amplitude that BuildBumpBoundary was
// given.
double ComputeBumpAmplitude(const BoundaryPlace& place) {
  const double mean_height = ComputeMeanHeight(place);
  double cosine_sum = 0.0;
  for (std::size_t column = 0; column < kColumnCount; ++column) {
    cosine_sum += (place.column_height[column] - mean_height)
        * std::cos(2.0 * std::numbers::pi * ComputeColumnCentreX(column) / kBoxSide);
  }
  return cosine_sum / 4.0;
}

// The distance to the lower liquid, m: z minus the boundary's height at x, negative below it. `context` is a `const
// BoundaryPlace*`.
double ComputeDistanceToLowLiquid(Vec3 position, const void* context) {
  return position.z - ComputeBoundaryHeight(*static_cast<const BoundaryPlace*>(context), position.x);
}

// The distance to the upper liquid, m, negative between the boundary and the top. `context` is a `const
// BoundaryPlace*`.
double ComputeDistanceToHighLiquid(Vec3 position, const void* context) {
  const double boundary_height = ComputeBoundaryHeight(*static_cast<const BoundaryPlace*>(context), position.x);
  return std::max(boundary_height - position.z, position.z - kTopHeight);
}

// The distance to the surface of both liquids together, m: z minus kTopHeight. `context` is not read.
double ComputeDistanceToAllLiquids(Vec3 position, const void* /*context*/) {
  return position.z - kTopHeight;
}

// ---- The scene and the chain ----

// The scene of the box, the boundary it is built from and the last solve.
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

// The scene the steps run on, with the boundary and the solve of the last step.
struct LayeredWorld {
  std::unique_ptr<EquationScene> scene;
  BoundaryPlace boundary;  // The boundary the next step builds its fields from.
  double low_density = 0;  // kg/m3, the material below the boundary.
  double high_density = 0;  // kg/m3, the material above it.
  std::unique_ptr<ChainRun> last_run;  // The solve of the last step; null before the first.
  std::uint32_t step_count = 0;  // Steps taken.
};

// Builds the scene of the box without a boundary: the all-liquids field of the surface at kTopHeight, the open-top box
// of solid, the buffers, the arrays at their defaults and the liquid geometry (FindLiquidSurface with kStepDuration as
// the step). Null when a builder or the stage failed.
std::unique_ptr<EquationScene> BuildBoxScene() {
  auto built_grid = BuildLayeredBoxGrid(RunOn::kCpu);
  if (!built_grid.has_value()) {
    return nullptr;
  }
  auto surface = BuildSurfaceFromFunction(built_grid->grid, ComputeDistanceToAllLiquids, nullptr, 0.0);
  if (!surface.has_value()) {
    return nullptr;
  }
  auto scene = std::make_unique<EquationScene>(std::move(*built_grid));
  const grid::StaggeredGrid& staggered_grid = scene->test_grid.grid;
  const contact::DomainBox box = {
      .low_corner = {.x = 0.0, .y = 0.0, .z = 0.0},
      .high_corner = {.x = kBoxSide, .y = kBoxSide, .z = kBoxHeight},
  };
  auto solid = BuildSolidFromFunction(staggered_grid, DistanceToOpenTopBox, nullptr, &box);
  const std::uint32_t block_count = staggered_grid.counts().cell_blocks;
  const BufferSizes sizes = {
      .max_cells = block_count * 64,
      .max_face_pieces = block_count * 240,
      .max_corners = block_count * 125,
      .max_air_pockets = 8,
      .max_free_solids = 1,
      .max_free_solid_pushes = 64,
      .max_boundary_materials = 2,
      .size_level_count = 1,
  };
  auto held = BuildHeldPressureBuffers(sizes, RunOn::kCpu);
  auto arrays = BuildEquationSceneArrays(staggered_grid);
  if (!solid.has_value() || !held.has_value() || !arrays.has_value()) {
    return nullptr;
  }
  scene->surface = std::move(*surface);
  scene->solid = std::move(*solid);
  scene->held = std::move(*held);
  scene->arrays = std::move(*arrays);
  const LiquidSurfaceInputs surface_inputs = {
      .grid = &staggered_grid,
      .blocks = staggered_grid.all_blocks(),
      .distance_to_surface = scene->surface.distances(),
      .solids = scene->solid.coverage(),
      .step_start_time = 0.0,
      .step_duration = kStepDuration,
      .surface_tension_max = 0.0,
      .lightest_density = kEquationDensity,
      .step_try = kEquationStepTry,
  };
  const std::expected<GeometrySnapshot, PressureFailure> geometry =
      FindLiquidSurface(surface_inputs, *scene->held.buffers);
  if (!geometry.has_value()) {
    return nullptr;
  }
  scene->geometry = *geometry;
  return scene;
}

// The densities of the two liquids, kg/m3.
struct LiquidDensities {
  double low = 0;  // The material below the boundary (material 0).
  double high = 0;  // The material above it (material 1).
};

// Builds the world of the box with `boundary` as its first boundary. Null when a builder failed.
std::unique_ptr<LayeredWorld> BuildWorld(const BoundaryPlace& boundary, const LiquidDensities& densities) {
  auto world = std::make_unique<LayeredWorld>();
  world->scene = BuildBoxScene();
  if (world->scene == nullptr) {
    return nullptr;
  }
  world->boundary = boundary;
  world->low_density = densities.low;
  world->high_density = densities.high;
  return world;
}

// The number of cell places of the scene's grid.
std::size_t ComputeCellPlaceCount(const EquationScene& scene) {
  return std::size_t{scene.test_grid.grid.counts().cell_blocks} * grid::kCellPlacesPerBlock;
}

// The number of face places of the scene's grid.
std::size_t ComputeFacePlaceCount(const EquationScene& scene) {
  return std::size_t{scene.test_grid.grid.counts().cell_blocks} * grid::kFacePlacesPerBlock;
}

// Writes the velocity before pressure of the next step: `previous_run`'s velocity after pressure on each piece of its
// connections, 0 on every other face place, then -g dt added on every z face place. The equations of `previous_run`
// are still in the buffers of `scene`. A null `previous_run` gives the first step's: 0 and -g dt.
void WriteVelocityBeforePressure(EquationScene& scene, const ChainRun* previous_run) {
  double* velocity_before = scene.arrays.velocity_before_pressure.data();
  const std::size_t face_place_count = ComputeFacePlaceCount(scene);
  for (std::size_t place = 0; place < face_place_count; ++place) {
    velocity_before[place] = 0.0;
  }
  if (previous_run != nullptr) {
    const PressureArrays& arrays = ToPressureArrays(*scene.held.buffers);
    for (std::uint32_t index = 0; index < previous_run->equations.connection_count; ++index) {
      const std::size_t place = arrays.connections.data()[index].face_piece_index.value;
      velocity_before[place] = previous_run->velocity_after.values.data()[place];
    }
  }
  for (std::size_t place = 0; place < face_place_count; ++place) {
    if (grid::ToAxis(grid::FacePlaceIndex{static_cast<std::uint32_t>(place)}) == Axis::kZ) {
      velocity_before[place] -= kEquationGravity * kStepDuration;
    }
  }
}

// The column along x (0 to 7) that the cell `cell_index` is in.
std::size_t FindColumnOfCell(const grid::GridTables& tables, grid::CellPlaceIndex cell_index) {
  return static_cast<std::size_t>(std::floor(grid::ComputeCellCenter(tables, cell_index).x / kCellWidth));
}

// Builds the two material fields from the world's boundary, runs FindMaterialBoundaries on them, copies the list it
// found to the scene's arrays (ascending face place, replacing the list of the step before) and gives every cell the
// density of the liquid its centre is in: the low density at or below the boundary's height at the cell's x, the high
// density above. False when a builder or the stage failed.
bool BuildFieldsAndList(LayeredWorld& world) {
  EquationScene& scene = *world.scene;
  const grid::StaggeredGrid& staggered_grid = scene.test_grid.grid;
  const auto low_field = BuildOneMaterialSurfaceFromFunction(
      staggered_grid,
      0,
      ComputeDistanceToLowLiquid,
      &world.boundary,
      kBoundarySurfaceTension
  );
  const auto high_field = BuildOneMaterialSurfaceFromFunction(
      staggered_grid,
      1,
      ComputeDistanceToHighLiquid,
      &world.boundary,
      kBoundarySurfaceTension
  );
  if (!low_field.has_value() || !high_field.has_value()) {
    return false;
  }
  const MaterialBoundaryInputs boundary_inputs = {
      .grid = &staggered_grid,
      .blocks = staggered_grid.all_blocks(),
      .geometry = scene.geometry,
      .low_material = low_field->distances(),
      .high_material = high_field->distances(),
      .surface_tension = kBoundarySurfaceTension,
  };
  const std::expected<std::span<const MaterialBoundary>, PressureFailure> boundaries =
      FindMaterialBoundaries(boundary_inputs, *scene.held.buffers);
  if (!boundaries.has_value()) {
    return false;
  }
  scene.arrays.material_boundaries.clear();
  for (const MaterialBoundary& boundary : *boundaries) {
    scene.arrays.material_boundaries.push_back(boundary);
  }
  const grid::GridTables tables = staggered_grid.tables(RunOn::kCpu);
  for (std::size_t place = 0; place < ComputeCellPlaceCount(scene); ++place) {
    const Vec3 centre = grid::ComputeCellCenter(tables, grid::CellPlaceIndex{static_cast<std::uint32_t>(place)});
    const bool is_low_liquid = centre.z <= ComputeBoundaryHeight(world.boundary, centre.x);
    scene.arrays.mixture_density.data()[place] = is_low_liquid ? world.low_density : world.high_density;
  }
  return true;
}

// Expects the list of the scene's arrays to be the 64 crossed pieces of the boundary the world holds now: on each,
// low_share is (the column's boundary height - the low cell's centre height) / (the two centres' distance), the
// surface tension is kBoundarySurfaceTension, and the piece is a z piece. This is what shows that the fields were
// built from the boundary as it stands: each column's height differs from the step before's by the move, and the
// share follows it.
void CheckListMatchesBoundary(const LayeredWorld& world) {
  const EquationScene& scene = *world.scene;
  const grid::GridTables tables = scene.test_grid.grid.tables(RunOn::kCpu);
  const std::vector<MaterialBoundary>& boundaries = scene.arrays.material_boundaries;
  ASSERT_EQ(boundaries.size(), kBoundaryPieceCount);
  for (const MaterialBoundary& boundary : boundaries) {
    EXPECT_EQ(grid::ToAxis(boundary.face_piece_index), Axis::kZ);
    EXPECT_EQ(boundary.surface_tension, kBoundarySurfaceTension);
    const grid::CellPlaceIndex low_cell = grid::FindCellLow(tables, boundary.face_piece_index);
    const grid::CellPlaceIndex high_cell = grid::FindCellHigh(tables, boundary.face_piece_index);
    const double low_height = grid::ComputeCellCenter(tables, low_cell).z;
    const double high_height = grid::ComputeCellCenter(tables, high_cell).z;
    const double column_height = world.boundary.column_height[FindColumnOfCell(tables, low_cell)];
    EXPECT_NEAR(boundary.low_share, (column_height - low_height) / (high_height - low_height), kShareTolerance);
  }
}

// Runs FindAirPockets, BuildPressureEquations and SolvePressure on `scene` with the default settings, with caller
// arrays that start at kPressureSentinel and kVelocitySentinel. Null when a builder or a stage but the solve failed; a
// failed solve is left in `result`. The equations and the result live in the buffers of `scene` until the next run on
// it.
std::unique_ptr<ChainRun> SolveChain(EquationScene& scene) {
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
      .committed = nullptr,
      .grid_edge_is_open_to_sky = &run->edge_is_open_to_sky.values,
      .holds_tracked_gas = nullptr,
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

// Moves the boundary of `world` by the solve `run` of the step that used it: in each column of cells along x, the
// height rises by kStepDuration times the mean velocity after pressure, m/s along +z, of the crossed pieces of the
// column. False when a column has no crossed piece.
bool ApplyBoundaryMove(LayeredWorld& world, const ChainRun& run) {
  const grid::GridTables tables = world.scene->test_grid.grid.tables(RunOn::kCpu);
  std::array<double, kColumnCount> velocity_sum{};
  std::array<std::size_t, kColumnCount> piece_count{};
  for (const MaterialBoundary& boundary : world.scene->arrays.material_boundaries) {
    const std::size_t column = FindColumnOfCell(tables, grid::FindCellLow(tables, boundary.face_piece_index));
    velocity_sum[column] += run.velocity_after.values.data()[boundary.face_piece_index.value];
    ++piece_count[column];
  }
  for (std::size_t column = 0; column < kColumnCount; ++column) {
    if (piece_count[column] == 0) {
      return false;
    }
    const double mean_velocity = velocity_sum[column] / static_cast<double>(piece_count[column]);
    world.boundary.column_height[column] += kStepDuration * mean_velocity;
  }
  return true;
}

// Takes one step of `world`: the velocity before pressure from the last step, the fields and the list from the
// boundary as it stands (checked against it), the chain, and the move of the boundary. False when a builder or a stage
// failed, or the solve did not succeed or a column lost its crossed piece. The solve of the step stays in
// world.last_run.
bool ApplyStep(LayeredWorld& world) {
  WriteVelocityBeforePressure(*world.scene, world.last_run.get());
  if (!BuildFieldsAndList(world)) {
    return false;
  }
  CheckListMatchesBoundary(world);
  world.last_run = SolveChain(*world.scene);
  if (world.last_run == nullptr || !world.last_run->result.has_value()) {
    return false;
  }
  ++world.step_count;
  return ApplyBoundaryMove(world, *world.last_run);
}

// ---- What the cells beside the walls hold ----

// Expects the walls of the box, on grid planes, to cut nothing: every liquid cell in the first layer (centre z 0.025 m)
// and in the first and last column along x and y holds a full cell of liquid, and every z face piece on the floor, and
// every x piece and y piece on the side walls, is closed with a solid at one end and open area 0.
void CheckCellsBesideWalls(const EquationScene& scene) {
  const grid::GridTables tables = scene.test_grid.grid.tables(RunOn::kCpu);
  const double full_volume = kCellWidth * kCellWidth * kCellWidth;
  std::size_t wall_cell_count = 0;
  for (std::size_t place = 0; place < ComputeCellPlaceCount(scene); ++place) {
    const grid::CellPlaceIndex cell_index{static_cast<std::uint32_t>(place)};
    if (tables.cell_states[place] != grid::CellState::kActive) {
      continue;
    }
    const Vec3 centre = grid::ComputeCellCenter(tables, cell_index);
    const bool is_beside_floor = centre.z < kCellWidth;
    const bool is_beside_side_wall = centre.x < kCellWidth || centre.x > kBoxSide - kCellWidth || centre.y < kCellWidth
        || centre.y > kBoxSide - kCellWidth;
    const bool is_liquid_layer = centre.z < kTopHeight - kCellWidth;
    if (!is_liquid_layer || !(is_beside_floor || is_beside_side_wall)) {
      continue;
    }
    ++wall_cell_count;
    const CellGeometry& cell = scene.geometry.cells->data()[place];
    EXPECT_EQ(cell.content, CellContent::kLiquid) << "cell place " << place;
    EXPECT_NEAR(cell.filled_volume, full_volume, 1e-15) << "cell place " << place;
    EXPECT_EQ(cell.air_volume, 0.0) << "cell place " << place;
  }
  EXPECT_GT(wall_cell_count, std::size_t{0});

  std::size_t closed_wall_piece_count = 0;
  for (std::size_t place = 0; place < ComputeFacePlaceCount(scene); ++place) {
    const grid::FacePlaceIndex face{static_cast<std::uint32_t>(place)};
    const Vec3 position = grid::ComputeFacePosition(tables, face);
    const Axis axis = grid::ToAxis(face);
    const bool is_on_wall = (axis == Axis::kX && (position.x == 0.0 || position.x == kBoxSide))
        || (axis == Axis::kY && (position.y == 0.0 || position.y == kBoxSide))
        || (axis == Axis::kZ && position.z == 0.0);
    const bool is_in_liquid_layer = position.z < kTopHeight - kCellWidth;
    if (!is_on_wall || !is_in_liquid_layer || position.x < 0.0 || position.x > kBoxSide || position.y < 0.0
        || position.y > kBoxSide) {
      continue;
    }
    const FacePieceGeometry& piece = scene.geometry.face_pieces->data()[place];
    if (piece.ends == FacePieceEnds::kNoLiquid) {
      continue;
    }
    ++closed_wall_piece_count;
    EXPECT_EQ(piece.ends, FacePieceEnds::kLiquidToSolid) << "face place " << place;
    EXPECT_EQ(piece.open_area, 0.0) << "face place " << place;
  }
  EXPECT_GT(closed_wall_piece_count, std::size_t{0});
}

// ---- Flat layers at rest ----

// The pressure difference across a boundary piece from the lower liquid's cell to the upper liquid's cell at rest, Pa:
// g (low_density x the low cell's distance from the boundary + high_density x the high cell's distance from it).
double
ComputeHydrostaticDifference(double low_density, double high_density, double low_distance, double high_distance) {
  return kEquationGravity * ((low_density * low_distance) + (high_density * high_distance));
}

// Expects every boundary piece of `world`, after its solve `run` of a step that was given `used_boundary`, to have the
// pressure difference of the layers at rest between its low cell and its high cell, within the bound the solve's limit
// gives. The bound: a connection gives velocity after = velocity before + velocity_per_pressure x (p_low - p_high +
// jump), with velocity_per_pressure = dt / (face_density x pressure_distance), so p_low - p_high - face_density g
// distance = (velocity after) x face_density x distance / dt, and |velocity after| is at most the largest connection
// speed of the solve, which the solve limits to max_volume_error_rate x cell width (the cell's volume error rate bounds
// the flow through its faces). The jump is below sigma x 1e-9 Pa for a flat boundary (the curvature of a plane is 0 up
// to 1e-9 1/m).
void CheckHydrostaticJumps(const LayeredWorld& world, const BoundaryPlace& used_boundary, const ChainRun& run) {
  const EquationScene& scene = *world.scene;
  const grid::GridTables tables = scene.test_grid.grid.tables(RunOn::kCpu);
  const PressureArrays& arrays = ToPressureArrays(*scene.held.buffers);
  const double velocity_bound = kDefaultSettings.max_volume_error_rate * kCellWidth;  // m/s.
  EXPECT_LE(ComputeLargestConnectionSpeed(scene, run), velocity_bound);
  std::size_t boundary_connection_count = 0;
  for (std::uint32_t index = 0; index < run.equations.connection_count; ++index) {
    const CellConnection& connection = arrays.connections.data()[index];
    const auto boundary = std::ranges::find_if(scene.arrays.material_boundaries, [&connection](const auto& entry) {
      return entry.face_piece_index.value == connection.face_piece_index.value;
    });
    if (boundary == scene.arrays.material_boundaries.end()) {
      continue;
    }
    ++boundary_connection_count;
    const grid::CellPlaceIndex low_cell = grid::FindCellLow(tables, connection.face_piece_index);
    const grid::CellPlaceIndex high_cell = grid::FindCellHigh(tables, connection.face_piece_index);
    const double low_distance = used_boundary.column_height[FindColumnOfCell(tables, low_cell)]
        - grid::ComputeCellCenter(tables, low_cell).z;  // m, the low cell below the boundary.
    const double high_distance = kCellWidth - low_distance;  // m, the high cell above it.
    const double expected_difference =
        ComputeHydrostaticDifference(world.low_density, world.high_density, low_distance, high_distance);
    const double solved_difference =
        run.pressure.values.data()[low_cell.value] - run.pressure.values.data()[high_cell.value];
    const double difference_bound =
        velocity_bound * connection.face_density * kCellWidth / kStepDuration + kBoundarySurfaceTension * 1e-9;
    EXPECT_NEAR(solved_difference, expected_difference, difference_bound)
        << "face place " << connection.face_piece_index.value;
  }
  EXPECT_EQ(boundary_connection_count, kBoundaryPieceCount);
}

// Water (1000 kg/m3) below the flat boundary at 0.2375 m, oil (800 kg/m3) above it to 0.6 m, one step of 0.005 s: the
// pressure drops by g (1000 x 0.0125 + 800 x 0.0375) = 416.925 Pa from the water cell at z = 0.225 m to the oil cell at
// z = 0.275 m (the face density of each piece is 850 kg/m3 for the share 0.25). Reversed (the oil below), the same
// check fails: its difference would be g (800 x 0.0125 + 1000 x 0.0375) = 466.0 Pa.
TEST(TwoLiquidsOverSteps, FlatLayersAtRest_HydrostaticWithJump) {
  const std::unique_ptr<LayeredWorld> world =
      BuildWorld(BuildFlatBoundary(kRestHeight), {.low = kWaterDensity, .high = kOilDensity});
  ASSERT_NE(world, nullptr);
  CheckCellsBesideWalls(*world->scene);
  const BoundaryPlace used_boundary = world->boundary;
  ASSERT_TRUE(ApplyStep(*world));
  ASSERT_TRUE(world->last_run->result.has_value());
  CheckHydrostaticJumps(*world, used_boundary, *world->last_run);

  const double expected_difference = kEquationGravity * ((kWaterDensity * 0.0125) + (kOilDensity * 0.0375));
  const double reversed_difference = kEquationGravity * ((kOilDensity * 0.0125) + (kWaterDensity * 0.0375));
  EXPECT_NEAR(expected_difference, 416.925, 1e-9);
  EXPECT_NEAR(reversed_difference, 466.0, 0.1);
  // The solve's limit on one connection of face density 850 kg/m3 (share 0.25) over 0.05 m, as CheckHydrostaticJumps
  // derives it, Pa.
  const double difference_bound =
      kDefaultSettings.max_volume_error_rate * kCellWidth * 850.0 * kCellWidth / kStepDuration;
  const EquationScene& scene = *world->scene;
  const grid::GridTables tables = scene.test_grid.grid.tables(RunOn::kCpu);
  for (const MaterialBoundary& boundary : scene.arrays.material_boundaries) {
    const grid::CellPlaceIndex low_cell = grid::FindCellLow(tables, boundary.face_piece_index);
    const grid::CellPlaceIndex high_cell = grid::FindCellHigh(tables, boundary.face_piece_index);
    const double solved_difference = world->last_run->pressure.values.data()[low_cell.value]
        - world->last_run->pressure.values.data()[high_cell.value];
    EXPECT_NEAR(solved_difference, expected_difference, difference_bound);
    EXPECT_GT(std::abs(solved_difference - reversed_difference), 40.0);
  }
}

// ---- Many steps ----

// Takes `step_count` steps of `world`, each checked by ApplyStep, and gives the largest connection speed over the
// steps, m/s. -1 when a step failed.
double ApplySteps(LayeredWorld& world, std::uint32_t step_count) {
  double largest_speed = 0.0;
  for (std::uint32_t step = 0; step < step_count; ++step) {
    if (!ApplyStep(world)) {
      return -1.0;
    }
    largest_speed = std::max(largest_speed, ComputeLargestConnectionSpeed(*world.scene, *world.last_run));
  }
  return largest_speed;
}

// Water below the flat boundary and oil above, 100 steps of 0.005 s: the boundary stays flat within 1e-3 of a cell
// width (5e-5 m) of where it began, and the velocity after pressure of every connection stays within the solve's limit,
// 2e-5 cell widths per second (1e-6 m/s) = max_volume_error_rate x width. The move in 100 steps at that speed would be
// 5e-7 m, so the first bound is not the one that holds the boundary; both are asserted.
TEST(TwoLiquidsOverSteps, LighterLayerStaysFlatForHundredSteps) {
  const std::unique_ptr<LayeredWorld> world =
      BuildWorld(BuildFlatBoundary(kRestHeight), {.low = kWaterDensity, .high = kOilDensity});
  ASSERT_NE(world, nullptr);
  const double largest_speed = ApplySteps(*world, 100);
  ASSERT_GE(largest_speed, 0.0);
  EXPECT_EQ(world->step_count, 100U);
  EXPECT_LE(largest_speed, kDefaultSettings.max_volume_error_rate * kCellWidth);
  for (const double height : world->boundary.column_height) {
    EXPECT_NEAR(height, kRestHeight, 1e-3 * kCellWidth);
  }
}

// The amplitude of the bump of `world` after `step_count` steps, in units of the first amplitude 0.1 cell widths, and
// the largest |height - mean height| of a column in the same units. Fails the test (and gives -1) when a step fails.
struct BumpAmplitudes {
  double amplitude = -1;  // In units of 0.1 cell widths.
  double largest_deviation = -1;  // In units of 0.1 cell widths.
};

BumpAmplitudes ApplyBumpSteps(LayeredWorld& world, std::uint32_t step_count) {
  const double first_amplitude = 0.1 * kCellWidth;  // m.
  EXPECT_NEAR(ComputeBumpAmplitude(world.boundary), first_amplitude, 1e-12);
  const double largest_speed = ApplySteps(world, step_count);
  EXPECT_GE(largest_speed, 0.0);
  BumpAmplitudes outcome;
  outcome.amplitude = ComputeBumpAmplitude(world.boundary) / first_amplitude;
  const double mean_height = ComputeMeanHeight(world.boundary);
  double largest_deviation = 0.0;
  for (const double height : world.boundary.column_height) {
    largest_deviation = std::max(largest_deviation, std::abs(height - mean_height));
  }
  outcome.largest_deviation = largest_deviation / first_amplitude;
  return outcome;
}

// The boundary 0.2375 + 0.1 w cos(2 pi x / 0.4) m with water below it and oil above, 100 steps: the lighter layer on
// top is stable, so the bump does not grow: at most 1.05 of its first amplitude 0.1 w = 0.005 m.
TEST(TwoLiquidsOverSteps, BumpUnderLighterLayer_DoesNotGrow) {
  const std::unique_ptr<LayeredWorld> world =
      BuildWorld(BuildBumpBoundary(0.1 * kCellWidth), {.low = kWaterDensity, .high = kOilDensity});
  ASSERT_NE(world, nullptr);
  const BumpAmplitudes outcome = ApplyBumpSteps(*world, 100);
  std::cout << "[ INFO ] bump under lighter layer: amplitude " << outcome.amplitude << " of 0.1 w, largest deviation "
            << outcome.largest_deviation << " of 0.1 w\n";
  EXPECT_LE(outcome.amplitude, 1.05);
  EXPECT_LE(outcome.largest_deviation, 1.05);
}

// The same boundary with oil below and water above (the densities swapped): the heavier layer on top is unstable, so
// the bump grows: more than its first amplitude 0.1 w. It runs 40 steps (0.2 s), not 100: at the growth rate sqrt(A g
// k) = 4.1 1/s (A = 0.11, k = 2 pi / 0.4 m) the bump is 3.3 times its first amplitude after 100 steps, which leaves the
// two cell centres either side of the boundary (z = 0.225 m and 0.275 m) that the 64-piece list of every step assumes.
// After 40 steps it is still inside them, and every step checks its list against the moved boundary.
TEST(TwoLiquidsOverSteps, BumpUnderHeavierLayer_Grows) {
  const std::unique_ptr<LayeredWorld> world =
      BuildWorld(BuildBumpBoundary(0.1 * kCellWidth), {.low = kOilDensity, .high = kWaterDensity});
  ASSERT_NE(world, nullptr);
  const BumpAmplitudes outcome = ApplyBumpSteps(*world, 40);
  std::cout << "[ INFO ] bump under heavier layer: amplitude " << outcome.amplitude << " of 0.1 w, largest deviation "
            << outcome.largest_deviation << " of 0.1 w\n";
  EXPECT_GT(outcome.amplitude, 1.0);
}

// ---- An oil drop without gravity ----

// The scene of the drop kDrop of oil (material 1, 800 kg/m3) in water (material 0, 1000 kg/m3) in the open-top box 0.3
// x 0.3 x 0.4 m of the drop grid (24 x 24 x 32 cells of 0.0125 m, 18,432 cells): the liquid fills the box up to the
// open top, which is air at atmosphere. No gravity: the velocity before pressure is 0 on every face place.
// FindMaterialBoundaries gives the pieces of the sphere with the curvature of the formula fields. Null when a builder
// or a stage failed.
struct DropWorld {
  std::unique_ptr<EquationScene> scene;
  std::unique_ptr<ChainRun> run;
};

std::unique_ptr<DropWorld> BuildDropWorld(double curvature_sign) {
  auto built_grid = BuildDropBoxGrid(RunOn::kCpu);
  if (!built_grid.has_value()) {
    return nullptr;
  }
  Sphere drop = kDrop;
  auto all_liquids = BuildSurfaceFromFunction(built_grid->grid, ComputeDistanceInsideLiquid, &drop, 0.0);
  auto water = BuildOneMaterialSurfaceFromFunction(
      built_grid->grid,
      0,
      ComputeDistanceToWaterAroundSphere,
      &drop,
      kBoundarySurfaceTension
  );
  auto oil = BuildOneMaterialSurfaceFromFunction(
      built_grid->grid,
      1,
      ComputeDistanceToOilSphere,
      &drop,
      kBoundarySurfaceTension
  );
  if (!all_liquids.has_value() || !water.has_value() || !oil.has_value()) {
    return nullptr;
  }
  auto drop_world = std::make_unique<DropWorld>();
  drop_world->scene = std::make_unique<EquationScene>(std::move(*built_grid));
  EquationScene& scene = *drop_world->scene;
  const grid::StaggeredGrid& staggered_grid = scene.test_grid.grid;
  const contact::DomainBox box = {
      .low_corner = {.x = 0.0, .y = 0.0, .z = 0.0},
      .high_corner = {.x = 0.3, .y = 0.3, .z = 0.4},
  };
  auto solid = BuildSolidFromFunction(staggered_grid, DistanceToOpenTopBox, nullptr, &box);
  const std::uint32_t block_count = staggered_grid.counts().cell_blocks;
  const BufferSizes sizes = {
      .max_cells = block_count * 64,
      .max_face_pieces = block_count * 240,
      .max_corners = block_count * 125,
      .max_air_pockets = 8,
      .max_free_solids = 1,
      .max_free_solid_pushes = 64,
      .max_boundary_materials = 2,
      .size_level_count = 1,
  };
  auto held = BuildHeldPressureBuffers(sizes, RunOn::kCpu);
  auto arrays = BuildEquationSceneArrays(staggered_grid);
  if (!solid.has_value() || !held.has_value() || !arrays.has_value()) {
    return nullptr;
  }
  scene.surface = std::move(*all_liquids);
  scene.solid = std::move(*solid);
  scene.held = std::move(*held);
  scene.arrays = std::move(*arrays);
  const LiquidSurfaceInputs surface_inputs = {
      .grid = &staggered_grid,
      .blocks = staggered_grid.all_blocks(),
      .distance_to_surface = scene.surface.distances(),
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
    return nullptr;
  }
  scene.geometry = *geometry;
  const MaterialBoundaryInputs boundary_inputs = {
      .grid = &staggered_grid,
      .blocks = staggered_grid.all_blocks(),
      .geometry = scene.geometry,
      .low_material = water->distances(),
      .high_material = oil->distances(),
      .surface_tension = kBoundarySurfaceTension,
  };
  const std::expected<std::span<const MaterialBoundary>, PressureFailure> boundaries =
      FindMaterialBoundaries(boundary_inputs, *scene.held.buffers);
  if (!boundaries.has_value()) {
    return nullptr;
  }
  for (const MaterialBoundary& boundary : *boundaries) {
    MaterialBoundary entry = boundary;
    entry.surface_curvature *= curvature_sign;
    scene.arrays.material_boundaries.push_back(entry);
  }
  const grid::GridTables tables = staggered_grid.tables(RunOn::kCpu);
  for (std::size_t place = 0; place < ComputeCellPlaceCount(scene); ++place) {
    const Vec3 centre = grid::ComputeCellCenter(tables, grid::CellPlaceIndex{static_cast<std::uint32_t>(place)});
    scene.arrays.mixture_density.data()[place] =
        ComputeRadiusAbout(drop, centre) < kDropRadius ? kOilDensity : kWaterDensity;
  }
  drop_world->run = SolveChain(scene);
  return drop_world;
}

// The mean over the crossed pieces of the pressure of the oil cell minus the pressure of the water cell at the piece,
// Pa. The oil cell is the low cell of a piece when its centre is inside the sphere, else the high cell.
double ComputeMeanOilMinusWaterPressure(const DropWorld& drop_world) {
  const EquationScene& scene = *drop_world.scene;
  const grid::GridTables tables = scene.test_grid.grid.tables(RunOn::kCpu);
  double sum = 0.0;
  for (const MaterialBoundary& boundary : scene.arrays.material_boundaries) {
    const grid::CellPlaceIndex low_cell = grid::FindCellLow(tables, boundary.face_piece_index);
    const grid::CellPlaceIndex high_cell = grid::FindCellHigh(tables, boundary.face_piece_index);
    const bool is_low_cell_oil = ComputeRadiusAbout(kDrop, grid::ComputeCellCenter(tables, low_cell)) < kDropRadius;
    const double low_pressure = drop_world.run->pressure.values.data()[low_cell.value];
    const double high_pressure = drop_world.run->pressure.values.data()[high_cell.value];
    sum += is_low_cell_oil ? low_pressure - high_pressure : high_pressure - low_pressure;
  }
  return sum / static_cast<double>(scene.arrays.material_boundaries.size());
}

// The oil drop kDrop of the boundary list tests (radius 0.1 m), sigma 0.03 N/m, no gravity, one solve: the oil is at 2
// sigma / R = 0.6 Pa above the water. The mean over the crossed pieces of (oil pressure - water pressure) is within 2 %
// of it, the 2 % of the curvature of the boundary's pieces (the shape test of the boundary list).
TEST(TwoLiquidsOverSteps, OilDropNoGravity_JumpIsTwoSigmaOverRadius) {
  const std::unique_ptr<DropWorld> drop_world = BuildDropWorld(1.0);
  ASSERT_NE(drop_world, nullptr);
  ASSERT_NE(drop_world->run, nullptr);
  ASSERT_TRUE(drop_world->run->result.has_value());
  ASSERT_FALSE(drop_world->scene->arrays.material_boundaries.empty());
  const double expected_jump = 2.0 * kBoundarySurfaceTension / kDropRadius;  // Pa.
  const double mean_difference = ComputeMeanOilMinusWaterPressure(*drop_world);
  std::cout << "[ INFO ] oil minus water pressure: " << mean_difference << " Pa, 2 sigma / R " << expected_jump
            << " Pa\n";
  EXPECT_NEAR(mean_difference, expected_jump, 0.02 * expected_jump);
}

// The jump reversed: the boundary list of the same drop with the sign of every curvature flipped (the oil bulges in)
// gives the oil 0.6 Pa below the water. The check of the test above reads the sign, so it fails for this scene.
TEST(TwoLiquidsOverSteps, OilDropWithJumpReversed_OilIsBelowWater) {
  const std::unique_ptr<DropWorld> drop_world = BuildDropWorld(-1.0);
  ASSERT_NE(drop_world, nullptr);
  ASSERT_NE(drop_world->run, nullptr);
  ASSERT_TRUE(drop_world->run->result.has_value());
  const double expected_jump = 2.0 * kBoundarySurfaceTension / kDropRadius;  // Pa.
  const double mean_difference = ComputeMeanOilMinusWaterPressure(*drop_world);
  EXPECT_NEAR(mean_difference, -expected_jump, 0.02 * expected_jump);
  EXPECT_GT(std::abs(mean_difference - expected_jump), 0.5 * expected_jump);
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::pressure
