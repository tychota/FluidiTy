#include "fluidity/pressure/pressure_equations.h"

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <limits>
#include <memory>
#include <span>
#include <utility>
#include <vector>

#include "fluidity/base/axis.h"
#include "fluidity/base/buffer.h"
#include "fluidity/base/memory_count.h"
#include "fluidity/base/run_memory.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/pressure/air_pockets.h"
#include "fluidity/pressure/free_solid_guide_math.h"
#include "fluidity/pressure/geometry_snapshot.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations_steps.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_status_record.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

// clang-tidy: a test expands one branch for each EXPECT_ macro, so a loop of checks counts as complex.
// NOLINTBEGIN(readability-function-cognitive-complexity)

constexpr double kCellWidth = 0.05;  // m, the cells of the hand scenes.
constexpr double kPieceArea = kCellWidth * kCellWidth;  // m2, an open face piece of the hand scenes.
constexpr double kCellVolume = kCellWidth * kCellWidth * kCellWidth;  // m3.
constexpr double kHandStepDuration = 1e-3;  // s.
constexpr double kTolerance = 1e-12;  // Relative, for the values that are products of a few exact numbers.

BufferSizes BuildSizesForBlocks(std::uint32_t block_count) {
  return {
      .max_cells = block_count * 64,
      .max_face_pieces = block_count * 240,
      .max_corners = block_count * 125,
      .max_air_pockets = 8,
      .max_free_solids = 3,
      .max_free_solid_pushes = 64,
      .size_level_count = 1,
  };
}

// A box of 4 x 4 x 4 cells of 0.05 m in one cell block, written by hand: every cell starts solid and every face piece
// closed, and a test makes the liquid, the air and the open pieces it needs. The arrays of the inputs have their
// defaults (density 1000 kg/m3 everywhere, no velocity, nothing carried).
struct HandScene {
  explicit HandScene(grid::TestGrid moved_test_grid) : test_grid(std::move(moved_test_grid)) {
  }

  grid::TestGrid test_grid;
  SnapshotArrays snapshot;
  EquationSceneArrays arrays;
  PressureBuffersHeld held;

  [[nodiscard]] EquationInputs inputs() const {
    return arrays.inputs(test_grid.grid, snapshot.snapshot());
  }
  [[nodiscard]] grid::GridTables tables() const {
    return test_grid.grid.tables(RunOn::kCpu);
  }
  [[nodiscard]] std::uint32_t PlaceOf(grid::CellCoord coord) const {
    return grid::FindCellPlace(tables(), grid::ToCellId(grid::SizeLevel{0}, coord)).value;
  }
  [[nodiscard]] CellGeometry& CellAt(grid::CellCoord coord) const {
    return snapshot.stored->cells.data()[PlaceOf(coord)];
  }
  [[nodiscard]] FacePieceGeometry& PieceAt(grid::FacePlaceIndex face) const {
    return snapshot.stored->face_pieces.data()[face.value];
  }

  // The face piece between two neighbouring cells, the first the low one.
  // clang-tidy: the two cells are a low and a high cell, in that order.
  // NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
  [[nodiscard]] grid::FacePlaceIndex FindFaceBetween(grid::CellCoord low_cell, grid::CellCoord high_cell) const {
    const grid::GridTables grid_tables = tables();
    const std::uint32_t low_place = PlaceOf(low_cell);
    const std::uint32_t high_place = PlaceOf(high_cell);
    for (std::uint32_t place = 0; place < grid_tables.block_count * grid::kFacePlacesPerBlock; ++place) {
      const grid::FacePlaceIndex face{place};
      if (grid_tables.face_piece_kinds[place] == grid::FacePieceKind::kBetweenCells
          && grid::FindCellLow(grid_tables, face).value == low_place
          && grid::FindCellHigh(grid_tables, face).value == high_place) {
        return face;
      }
    }
    return grid::FacePlaceIndex{grid::kNoIndex};
  }

  // The face piece on the high z side of the cell at `coord`, at the grid's edge.
  [[nodiscard]] grid::FacePlaceIndex FindGridEdgeAbove(grid::CellCoord coord) const {
    const grid::GridTables grid_tables = tables();
    const std::uint32_t place_of_cell = PlaceOf(coord);
    for (std::uint32_t place = 0; place < grid_tables.block_count * grid::kFacePlacesPerBlock; ++place) {
      const grid::FacePlaceIndex face{place};
      if (grid_tables.face_piece_kinds[place] == grid::FacePieceKind::kGridEdgeHigh && grid::ToAxis(face) == Axis::kZ
          && grid::FindCellLow(grid_tables, face).value == place_of_cell) {
        return face;
      }
    }
    return grid::FacePlaceIndex{grid::kNoIndex};
  }

  void MakeLiquid(grid::CellCoord coord, double surface_curvature = 0.0) const {
    CellAt(coord) = {
        .filled_volume = kCellVolume,
        .open_volume = kCellVolume,
        .surface_curvature = surface_curvature,
        .content = CellContent::kLiquid,
    };
  }
  void MakeAir(grid::CellCoord coord) const {
    CellAt(coord) = {.air_volume = kCellVolume, .open_volume = kCellVolume, .content = CellContent::kAir};
  }
  // Opens a face piece all over: its area, and a pressure distance of `pressure_distance` m.
  void OpenPiece(grid::FacePlaceIndex face, double pressure_distance = kCellWidth) const {
    PieceAt(face) = {.open_area = kPieceArea, .pressure_distance = pressure_distance};
  }
  void SetDensity(grid::CellCoord coord, double density) {
    arrays.mixture_density.data()[PlaceOf(coord)] = density;
  }
};

std::unique_ptr<HandScene> BuildHandScene() {
  auto built_grid = BuildBoxGrid(RunOn::kCpu, {.x = 0.0, .y = 0.0, .z = 0.0}, kCellWidth, {.x = 4, .y = 4, .z = 4});
  if (!built_grid.has_value()) {
    return nullptr;
  }
  auto scene = std::make_unique<HandScene>(std::move(*built_grid));
  auto snapshot = BuildEmptySnapshot(scene->test_grid.grid, kHandStepDuration, 5);
  auto arrays = BuildEquationSceneArrays(scene->test_grid.grid);
  auto held = BuildHeldPressureBuffers(BuildSizesForBlocks(1), RunOn::kCpu);
  if (!snapshot.has_value() || !arrays.has_value() || !held.has_value()) {
    return nullptr;
  }
  scene->snapshot = std::move(*snapshot);
  scene->arrays = std::move(*arrays);
  scene->held = std::move(*held);
  return scene;
}

// The connection of `face` among the first `connection_count` of the buffers, or null.
const CellConnection*
FindConnection(const PressureBuffers& buffers, std::uint32_t connection_count, grid::FacePlaceIndex face) {
  const PressureArrays& arrays = ToPressureArrays(buffers);
  for (std::uint32_t index = 0; index < connection_count; ++index) {
    if (arrays.connections.data()[index].face_piece_index.value == face.value) {
      return &arrays.connections.data()[index];
    }
  }
  return nullptr;
}

// The inputs' field words that a failed build must leave untouched are the buffers' own; this reads the build number.
std::uint64_t ReadBuildNumber(const PressureBuffers& buffers) {
  return ToPressureArrays(buffers).equations_build_number;
}

TEST(BuildPressureEquations, TwoLiquidCellsAndAir_GiveTwoEquationsAndTwoConnections) {
  std::unique_ptr<HandScene> scene = BuildHandScene();
  ASSERT_NE(scene, nullptr);
  scene->MakeLiquid({.x = 0, .y = 0, .z = 0});
  scene->MakeLiquid({.x = 0, .y = 0, .z = 1});
  scene->MakeAir({.x = 0, .y = 0, .z = 2});
  const grid::FacePlaceIndex between_liquids =
      scene->FindFaceBetween({.x = 0, .y = 0, .z = 0}, {.x = 0, .y = 0, .z = 1});
  const grid::FacePlaceIndex to_air = scene->FindFaceBetween({.x = 0, .y = 0, .z = 1}, {.x = 0, .y = 0, .z = 2});
  ASSERT_NE(between_liquids.value, grid::kNoIndex);
  ASSERT_NE(to_air.value, grid::kNoIndex);
  scene->OpenPiece(between_liquids);
  scene->OpenPiece(to_air, kCellWidth / 2);
  scene->PieceAt(between_liquids).solid_volume_rate = 3e-6;
  scene->arrays.velocity_before_pressure.data()[between_liquids.value] = -0.25;

  const std::expected<PressureEquations, PressureFailure> built =
      BuildPressureEquations(scene->inputs(), *scene->held.buffers);
  ASSERT_TRUE(built.has_value());
  EXPECT_EQ(built->equation_count, 2U);
  EXPECT_EQ(built->connection_count, 2U);
  EXPECT_EQ(built->step_duration, kHandStepDuration);
  EXPECT_EQ(built->grid_version.value, scene->test_grid.grid.version().value);
  EXPECT_EQ(built->velocity_before_pressure, &scene->arrays.velocity_before_pressure);
  EXPECT_EQ(built->step_try, 5U);
  EXPECT_EQ(built->build_number, ReadBuildNumber(*scene->held.buffers));
  EXPECT_NE(built->build_number, 0U);
  EXPECT_EQ(built->blobs.size(), 1U);  // The two liquid cells are one blob (with the air above it).
  EXPECT_EQ(built->blocking_material_face_count, 0U);
  EXPECT_EQ(built->sealed_gas_blob_count, 0U);

  const PressureArrays& arrays = ToPressureArrays(*scene->held.buffers);
  EXPECT_EQ(arrays.cell_equations.data()[0].cell_index.value, scene->PlaceOf({.x = 0, .y = 0, .z = 0}));
  EXPECT_EQ(arrays.cell_equations.data()[1].cell_index.value, scene->PlaceOf({.x = 0, .y = 0, .z = 1}));
  EXPECT_EQ(arrays.cell_equations.data()[0].filled_volume, kCellVolume);
  EXPECT_EQ(arrays.cell_equations.data()[0].squeeze_allowance, 0.0);
  EXPECT_EQ(arrays.equation_of_cell.data()[scene->PlaceOf({.x = 0, .y = 0, .z = 1})], 1U);
  EXPECT_EQ(arrays.equation_of_cell.data()[scene->PlaceOf({.x = 0, .y = 0, .z = 2})], kNoEquation);

  // The connection between the liquids: face density 1000, 1e-3 / (1000 x 0.05) = 2e-5 (m/s)/Pa, flow 5e-8.
  const CellConnection& inner = arrays.connections.data()[0];
  EXPECT_EQ(inner.face_piece_index.value, between_liquids.value);
  EXPECT_EQ(inner.equation_low, 0U);
  EXPECT_EQ(inner.equation_high, 1U);
  EXPECT_EQ(inner.open_area, kPieceArea);
  EXPECT_NEAR(inner.face_density, 1000.0, 1000.0 * kTolerance);
  EXPECT_NEAR(inner.velocity_per_pressure, 2e-5, 2e-5 * kTolerance);
  EXPECT_NEAR(inner.flow_per_pressure, kPieceArea * 2e-5, 5e-8 * kTolerance);
  EXPECT_EQ(inner.pressure_jump, 0.0);
  EXPECT_EQ(inner.reference_pressure, 0.0);
  EXPECT_EQ(inner.solid_volume_rate, 3e-6);
  EXPECT_EQ(inner.velocity_before_pressure, -0.25);

  // The connection to the air above: the liquid cell's density alone, over a pressure distance of 0.025 m.
  const CellConnection& outer = arrays.connections.data()[1];
  EXPECT_EQ(outer.face_piece_index.value, to_air.value);
  EXPECT_EQ(outer.equation_low, 1U);
  EXPECT_EQ(outer.equation_high, kNoEquation);
  EXPECT_NEAR(outer.velocity_per_pressure, 4e-5, 4e-5 * kTolerance);
}

TEST(BuildPressureEquations, AGasCell_HasAnEquationLikeALiquidCell) {
  std::unique_ptr<HandScene> scene = BuildHandScene();
  ASSERT_NE(scene, nullptr);
  scene->MakeLiquid({.x = 1, .y = 1, .z = 1});
  scene->MakeLiquid({.x = 2, .y = 1, .z = 1});
  scene->CellAt({.x = 2, .y = 1, .z = 1}).content = CellContent::kGas;
  scene->OpenPiece(scene->FindFaceBetween({.x = 1, .y = 1, .z = 1}, {.x = 2, .y = 1, .z = 1}));
  const auto built = BuildPressureEquations(scene->inputs(), *scene->held.buffers);
  ASSERT_TRUE(built.has_value());
  EXPECT_EQ(built->equation_count, 2U);
  EXPECT_EQ(built->connection_count, 1U);
}

TEST(BuildPressureEquations, EquationsFollowTheCellPlaces_AndConnectionsTheFacePlaces) {
  std::unique_ptr<HandScene> scene = BuildHandScene();
  ASSERT_NE(scene, nullptr);
  // Liquid in a 3 x 1 x 2 block; open the piece between each pair of neighbours.
  for (int z = 0; z < 2; ++z) {
    for (int x = 0; x < 3; ++x) {
      scene->MakeLiquid({.x = x, .y = 0, .z = z});
    }
  }
  for (int z = 0; z < 2; ++z) {
    for (int x = 0; x < 2; ++x) {
      scene->OpenPiece(scene->FindFaceBetween({.x = x, .y = 0, .z = z}, {.x = x + 1, .y = 0, .z = z}));
    }
  }
  for (int x = 0; x < 3; ++x) {
    scene->OpenPiece(scene->FindFaceBetween({.x = x, .y = 0, .z = 0}, {.x = x, .y = 0, .z = 1}));
  }
  const auto built = BuildPressureEquations(scene->inputs(), *scene->held.buffers);
  ASSERT_TRUE(built.has_value());
  EXPECT_EQ(built->equation_count, 6U);
  EXPECT_EQ(built->connection_count, 7U);
  const PressureArrays& arrays = ToPressureArrays(*scene->held.buffers);
  for (std::uint32_t index = 1; index < built->equation_count; ++index) {
    EXPECT_LT(
        arrays.cell_equations.data()[index - 1].cell_index.value,
        arrays.cell_equations.data()[index].cell_index.value
    );
  }
  for (std::uint32_t index = 1; index < built->connection_count; ++index) {
    EXPECT_LT(
        arrays.connections.data()[index - 1].face_piece_index.value,
        arrays.connections.data()[index].face_piece_index.value
    );
  }
}

TEST(BuildPressureEquations, AirEndPrecedence_GasThenPocketThenAtmosphere) {
  std::unique_ptr<HandScene> scene = BuildHandScene();
  ASSERT_NE(scene, nullptr);
  // Four liquid cells, each with one open piece to its air end. The surface curvature of each liquid cell is 1, 2, 3, 4
  // 1/m and sigma is 0.5 N/m, so surface tension adds 0.5, 1, 1.5 and 2 Pa.
  // Air above A holds gas at 300 Pa and is in a pocket of 200.
  const grid::CellCoord cell_a = {.x = 0, .y = 0, .z = 0};
  const grid::CellCoord cell_b = {.x = 2, .y = 0, .z = 0};  // Air above it is in an enclosed pocket of 200 Pa.
  const grid::CellCoord cell_c = {.x = 0, .y = 2, .z = 0};  // Air above it is in a vented pocket: 0 Pa.
  const grid::CellCoord cell_d = {.x = 2, .y = 2, .z = 3};  // The grid's edge above it.
  const grid::CellCoord air_a = {.x = 0, .y = 0, .z = 1};
  const grid::CellCoord air_b = {.x = 2, .y = 0, .z = 1};
  const grid::CellCoord air_c = {.x = 0, .y = 2, .z = 1};
  scene->MakeLiquid(cell_a, 1.0);
  scene->MakeLiquid(cell_b, 2.0);
  scene->MakeLiquid(cell_c, 3.0);
  scene->MakeLiquid(cell_d, 4.0);
  scene->MakeAir(air_a);
  scene->MakeAir(air_b);
  scene->MakeAir(air_c);
  const grid::FacePlaceIndex face_a = scene->FindFaceBetween(cell_a, air_a);
  const grid::FacePlaceIndex face_b = scene->FindFaceBetween(cell_b, air_b);
  const grid::FacePlaceIndex face_c = scene->FindFaceBetween(cell_c, air_c);
  const grid::FacePlaceIndex face_d = scene->FindGridEdgeAbove(cell_d);
  for (const grid::FacePlaceIndex face : {face_a, face_b, face_c, face_d}) {
    ASSERT_NE(face.value, grid::kNoIndex);
    scene->OpenPiece(face, kCellWidth / 2);
  }
  scene->arrays.surface_tension_with_air = 0.5;

  // The pockets: 0 is enclosed at 200 Pa, 1 is vented, 2 is a pocket of 777 Pa that the liquid cell of B also carries
  // (a liquid surface cell may hold a pocket index): it must not be read.
  std::vector<AirPocket> pockets(3);
  pockets[0].pocket_class = AirPocketClass::kEnclosed;
  pockets[0].pressure_above_atmosphere = 200.0;
  pockets[1].pocket_class = AirPocketClass::kVented;
  pockets[1].pressure_above_atmosphere = 0.0;
  pockets[2].pocket_class = AirPocketClass::kEnclosed;
  pockets[2].pressure_above_atmosphere = 777.0;
  const std::size_t bytes = 2 * ComputeRunMemoryPieceBytes(sizeof(std::uint32_t) * 64)
      + ComputeRunMemoryPieceBytes(sizeof(double) * 64) + ComputeRunMemoryPieceBytes(sizeof(std::uint8_t) * 64);
  std::expected<RunMemory, BufferError> memory = BuildRunMemory(RunOn::kCpu, bytes);
  ASSERT_TRUE(memory.has_value());
  auto pocket_of_cell = grid::BuildCellValues<std::uint32_t>(scene->test_grid.grid, *memory);
  auto gas_pressure = grid::BuildCellValues<double>(scene->test_grid.grid, *memory);
  auto holds_gas = grid::BuildCellValues<std::uint8_t>(scene->test_grid.grid, *memory);
  ASSERT_TRUE(pocket_of_cell.has_value() && gas_pressure.has_value() && holds_gas.has_value());
  for (std::size_t place = 0; place < 64; ++place) {
    pocket_of_cell->data()[place] = kNoAirPocket;
    gas_pressure->data()[place] = 0.0;
    holds_gas->data()[place] = 0;
  }
  pocket_of_cell->data()[scene->PlaceOf(air_a)] = 0;
  pocket_of_cell->data()[scene->PlaceOf(air_b)] = 0;
  pocket_of_cell->data()[scene->PlaceOf(air_c)] = 1;
  pocket_of_cell->data()[scene->PlaceOf(cell_b)] = 2;
  gas_pressure->data()[scene->PlaceOf(air_a)] = 300.0;
  holds_gas->data()[scene->PlaceOf(air_a)] = 1;
  AirPockets air_pockets;
  air_pockets.pockets = std::span<const AirPocket>(pockets);
  air_pockets.pocket_of_cell = &*pocket_of_cell;

  EquationInputs inputs = scene->inputs();
  inputs.air_pockets = &air_pockets;
  inputs.gas_pressure_above_atmosphere = &*gas_pressure;
  inputs.holds_tracked_gas = &*holds_gas;
  const auto built = BuildPressureEquations(inputs, *scene->held.buffers);
  ASSERT_TRUE(built.has_value());
  ASSERT_EQ(built->connection_count, 4U);
  const PressureBuffers& buffers = *scene->held.buffers;
  const CellConnection* const connection_a = FindConnection(buffers, 4, face_a);
  const CellConnection* const connection_b = FindConnection(buffers, 4, face_b);
  const CellConnection* const connection_c = FindConnection(buffers, 4, face_c);
  const CellConnection* const connection_d = FindConnection(buffers, 4, face_d);
  ASSERT_TRUE(connection_a != nullptr && connection_b != nullptr && connection_c != nullptr && connection_d != nullptr);
  EXPECT_EQ(connection_a->reference_pressure, 300.0 + 0.5);  // The gas wins over the pocket's 200 Pa.
  EXPECT_EQ(connection_b->reference_pressure, 200.0 + 1.0);  // The air cell's pocket, not the liquid cell's 777 Pa.
  EXPECT_EQ(connection_c->reference_pressure, 0.0 + 1.5);  // A vented pocket is at atmosphere.
  EXPECT_EQ(connection_d->reference_pressure, 0.0 + 2.0);  // Beyond the grid's edge: atmosphere.
  EXPECT_EQ(connection_a->pressure_jump, 0.0);

  // Without the gas arrays the pocket's 200 Pa is the first air end's pressure.
  inputs.gas_pressure_above_atmosphere = nullptr;
  inputs.holds_tracked_gas = nullptr;
  const auto without_gas = BuildPressureEquations(inputs, *scene->held.buffers);
  ASSERT_TRUE(without_gas.has_value());
  EXPECT_EQ(FindConnection(buffers, 4, face_a)->reference_pressure, 200.0 + 0.5);
  // Without the pockets it is atmosphere.
  inputs.air_pockets = nullptr;
  const auto without_pockets = BuildPressureEquations(inputs, *scene->held.buffers);
  ASSERT_TRUE(without_pockets.has_value());
  EXPECT_EQ(FindConnection(buffers, 4, face_b)->reference_pressure, 0.0 + 1.0);
}

// The build keeps the pressure of each air pocket in group_totals, one entry for each cell place, so it allocates
// nothing: a list with more pockets than cell places (which FindAirPockets never gives) fails kBadInput with the count.
TEST(BuildPressureEquations, MorePocketsThanCellPlaces_AreBadInputWithTheCount) {
  std::unique_ptr<HandScene> scene = BuildHandScene();
  ASSERT_NE(scene, nullptr);
  const std::vector<AirPocket> pockets(65);
  std::expected<RunMemory, BufferError> memory =
      BuildRunMemory(RunOn::kCpu, ComputeRunMemoryPieceBytes(sizeof(std::uint32_t) * 64));
  ASSERT_TRUE(memory.has_value());
  auto pocket_of_cell = grid::BuildCellValues<std::uint32_t>(scene->test_grid.grid, *memory);
  ASSERT_TRUE(pocket_of_cell.has_value());
  for (std::size_t place = 0; place < 64; ++place) {
    pocket_of_cell->data()[place] = kNoAirPocket;
  }
  AirPockets air_pockets;
  air_pockets.pockets = std::span<const AirPocket>(pockets);
  air_pockets.pocket_of_cell = &*pocket_of_cell;
  EquationInputs inputs = scene->inputs();
  inputs.air_pockets = &air_pockets;

  const auto built = BuildPressureEquations(inputs, *scene->held.buffers);

  ASSERT_FALSE(built.has_value());
  EXPECT_EQ(built.error().error, PressureError::kBadInput);
  EXPECT_EQ(built.error().magnitude, 65.0);
}

TEST(BuildPressureEquations, MaterialBoundaryEntry_SetsJumpAndSeriesDensity) {
  std::unique_ptr<HandScene> scene = BuildHandScene();
  ASSERT_NE(scene, nullptr);
  const grid::CellCoord low_cell = {.x = 1, .y = 1, .z = 1};
  const grid::CellCoord high_cell = {.x = 1, .y = 1, .z = 2};
  scene->MakeLiquid(low_cell);
  scene->MakeLiquid(high_cell);
  scene->SetDensity(low_cell, 1000.0);
  scene->SetDensity(high_cell, 800.0);
  const grid::FacePlaceIndex face = scene->FindFaceBetween(low_cell, high_cell);
  scene->OpenPiece(face);

  const auto without_boundary = BuildPressureEquations(scene->inputs(), *scene->held.buffers);
  ASSERT_TRUE(without_boundary.has_value());
  // Half widths: (1000 x 0.025 + 800 x 0.025) / 0.05 = 900 kg/m3, and no jump.
  EXPECT_NEAR(ToPressureArrays(*scene->held.buffers).connections.data()[0].face_density, 900.0, 900.0 * kTolerance);
  EXPECT_EQ(ToPressureArrays(*scene->held.buffers).connections.data()[0].pressure_jump, 0.0);

  scene->arrays.material_boundaries.push_back(
      {.face_piece_index = face, .low_share = 0.3, .surface_tension = 0.03, .surface_curvature = 2.0}
  );
  const auto with_boundary = BuildPressureEquations(scene->inputs(), *scene->held.buffers);
  ASSERT_TRUE(with_boundary.has_value());
  const CellConnection& connection = ToPressureArrays(*scene->held.buffers).connections.data()[0];
  EXPECT_NEAR(connection.pressure_jump, -0.06, 1e-15);
  // d_low = 0.3 x 0.05 = 0.015 m, d_high = 0.035 m: (1000 x 0.015 + 800 x 0.035) / 0.05 = 860 kg/m3.
  EXPECT_NEAR(connection.face_density, 860.0, 860.0 * kTolerance);
  EXPECT_NEAR(connection.velocity_per_pressure, kHandStepDuration / (860.0 * kCellWidth), 1e-5 * kTolerance);
  EXPECT_EQ(connection.reference_pressure, 0.0);
}

TEST(BuildPressureEquations, MaterialBoundaryOffAConnectionBetweenTwoCells_IsBadInput) {
  std::unique_ptr<HandScene> scene = BuildHandScene();
  ASSERT_NE(scene, nullptr);
  scene->MakeLiquid({.x = 1, .y = 1, .z = 1});
  scene->MakeAir({.x = 1, .y = 1, .z = 2});
  const grid::FacePlaceIndex to_air = scene->FindFaceBetween({.x = 1, .y = 1, .z = 1}, {.x = 1, .y = 1, .z = 2});
  scene->OpenPiece(to_air, kCellWidth / 2);
  scene->arrays.material_boundaries.push_back(
      {.face_piece_index = to_air, .low_share = 0.5, .surface_tension = 0.03, .surface_curvature = 2.0}
  );
  const auto at_air_end = BuildPressureEquations(scene->inputs(), *scene->held.buffers);
  ASSERT_FALSE(at_air_end.has_value());
  EXPECT_EQ(at_air_end.error().error, PressureError::kBadInput);
  EXPECT_EQ(ReadBuildNumber(*scene->held.buffers), 0U);

  // A boundary on a piece that is no connection at all (a closed piece between two liquid cells).
  scene->MakeLiquid({.x = 2, .y = 1, .z = 1});
  scene->arrays.material_boundaries.clear();
  const grid::FacePlaceIndex closed = scene->FindFaceBetween({.x = 1, .y = 1, .z = 1}, {.x = 2, .y = 1, .z = 1});
  scene->arrays.material_boundaries.push_back(
      {.face_piece_index = closed, .low_share = 0.5, .surface_tension = 0.03, .surface_curvature = 2.0}
  );
  const auto at_closed_piece = BuildPressureEquations(scene->inputs(), *scene->held.buffers);
  ASSERT_FALSE(at_closed_piece.has_value());
  EXPECT_EQ(at_closed_piece.error().error, PressureError::kBadInput);
  EXPECT_EQ(at_closed_piece.error().face_piece_index.value, closed.value);
}

TEST(BuildPressureEquations, MisplacedBoundaryAtAnEarlierPiece_WinsOverABadValueAtALaterPiece) {
  std::unique_ptr<HandScene> scene = BuildHandScene();
  ASSERT_NE(scene, nullptr);
  for (int column = 0; column < 3; ++column) {
    scene->MakeLiquid({.x = column, .y = 0, .z = 0});
  }
  const grid::FacePlaceIndex earlier_face = scene->FindFaceBetween({.x = 0, .y = 0, .z = 0}, {.x = 1, .y = 0, .z = 0});
  const grid::FacePlaceIndex later_face = scene->FindFaceBetween({.x = 1, .y = 0, .z = 0}, {.x = 2, .y = 0, .z = 0});
  ASSERT_LT(earlier_face.value, later_face.value);
  // The earlier piece is closed, so a boundary on it is misplaced; the later piece is open with a pressure distance
  // that is not finite.
  scene->arrays.material_boundaries.push_back(
      {.face_piece_index = earlier_face, .low_share = 0.5, .surface_tension = 0.03, .surface_curvature = 2.0}
  );
  scene->OpenPiece(later_face);
  scene->PieceAt(later_face).pressure_distance = std::numeric_limits<double>::quiet_NaN();
  const auto failed = BuildPressureEquations(scene->inputs(), *scene->held.buffers);
  ASSERT_FALSE(failed.has_value());
  EXPECT_EQ(failed.error().error, PressureError::kBadInput);
  EXPECT_EQ(failed.error().face_piece_index.value, earlier_face.value);
  EXPECT_EQ(ReadBuildNumber(*scene->held.buffers), 0U);
  // Without the boundary, the bad value is the failure.
  scene->arrays.material_boundaries.clear();
  const auto bad_value = BuildPressureEquations(scene->inputs(), *scene->held.buffers);
  ASSERT_FALSE(bad_value.has_value());
  EXPECT_EQ(bad_value.error().error, PressureError::kNotFinite);
  EXPECT_EQ(bad_value.error().face_piece_index.value, later_face.value);
}

TEST(BuildPressureEquations, MaterialBoundariesNotSorted_AreBadInput) {
  std::unique_ptr<HandScene> scene = BuildHandScene();
  ASSERT_NE(scene, nullptr);
  scene->MakeLiquid({.x = 0, .y = 0, .z = 0});
  scene->MakeLiquid({.x = 1, .y = 0, .z = 0});
  scene->MakeLiquid({.x = 2, .y = 0, .z = 0});
  const grid::FacePlaceIndex first = scene->FindFaceBetween({.x = 0, .y = 0, .z = 0}, {.x = 1, .y = 0, .z = 0});
  const grid::FacePlaceIndex second = scene->FindFaceBetween({.x = 1, .y = 0, .z = 0}, {.x = 2, .y = 0, .z = 0});
  scene->OpenPiece(first);
  scene->OpenPiece(second);
  ASSERT_LT(first.value, second.value);
  const MaterialBoundary boundary_of_first = {.face_piece_index = first, .low_share = 0.5, .surface_tension = 0.0};
  const MaterialBoundary boundary_of_second = {.face_piece_index = second, .low_share = 0.5, .surface_tension = 0.0};
  scene->arrays.material_boundaries = {boundary_of_second, boundary_of_first};
  const auto unsorted = BuildPressureEquations(scene->inputs(), *scene->held.buffers);
  ASSERT_FALSE(unsorted.has_value());
  EXPECT_EQ(unsorted.error().error, PressureError::kBadInput);
  scene->arrays.material_boundaries = {boundary_of_first, boundary_of_first};
  const auto repeated = BuildPressureEquations(scene->inputs(), *scene->held.buffers);
  ASSERT_FALSE(repeated.has_value());
  EXPECT_EQ(repeated.error().error, PressureError::kBadInput);
  scene->arrays.material_boundaries = {boundary_of_first, boundary_of_second};
  EXPECT_TRUE(BuildPressureEquations(scene->inputs(), *scene->held.buffers).has_value());
}

TEST(BuildPressureEquations, CellWithoutParticles_TakesNeighbourDensity) {
  std::unique_ptr<HandScene> scene = BuildHandScene();
  ASSERT_NE(scene, nullptr);
  // The cell without particles at {1,1,0} (place 5). Its neighbours: {1,0,0} (place 1, density 700) across a piece on
  // the y axis, {2,1,0} (place 6, density 900) across a piece on the x axis, which comes earlier in the face places,
  // and {0,1,0} (place 4, density 100) across a closed piece. The lowest cell place among the open neighbours is
  // {1,0,0}: 700 kg/m3. The first open piece found would give 900 and the densest neighbour 900.
  const grid::CellCoord empty_cell = {.x = 1, .y = 1, .z = 0};
  const grid::CellCoord lowest_neighbour = {.x = 1, .y = 0, .z = 0};
  const grid::CellCoord earlier_piece_neighbour = {.x = 2, .y = 1, .z = 0};
  const grid::CellCoord closed_neighbour = {.x = 0, .y = 1, .z = 0};
  for (const grid::CellCoord coord : {empty_cell, lowest_neighbour, earlier_piece_neighbour, closed_neighbour}) {
    scene->MakeLiquid(coord);
  }
  ASSERT_LT(scene->PlaceOf(closed_neighbour), scene->PlaceOf(empty_cell));
  ASSERT_LT(scene->PlaceOf(lowest_neighbour), scene->PlaceOf(empty_cell));
  ASSERT_LT(scene->PlaceOf(empty_cell), scene->PlaceOf(earlier_piece_neighbour));
  scene->SetDensity(empty_cell, 0.0);
  scene->SetDensity(lowest_neighbour, 700.0);
  scene->SetDensity(earlier_piece_neighbour, 900.0);
  scene->SetDensity(closed_neighbour, 100.0);
  const grid::FacePlaceIndex to_lowest = scene->FindFaceBetween(lowest_neighbour, empty_cell);
  const grid::FacePlaceIndex to_earlier = scene->FindFaceBetween(empty_cell, earlier_piece_neighbour);
  ASSERT_LT(to_earlier.value, to_lowest.value);
  scene->OpenPiece(to_lowest);
  scene->OpenPiece(to_earlier);
  const auto built = BuildPressureEquations(scene->inputs(), *scene->held.buffers);
  ASSERT_TRUE(built.has_value());
  ASSERT_EQ(built->connection_count, 2U);
  // The first connection joins 700 and 700; the second joins 700 (the empty cell) and 900: 800.
  EXPECT_NEAR(FindConnection(*scene->held.buffers, 2, to_lowest)->face_density, 700.0, 700.0 * kTolerance);
  EXPECT_NEAR(FindConnection(*scene->held.buffers, 2, to_earlier)->face_density, 800.0, 800.0 * kTolerance);
}

TEST(BuildPressureEquations, CellWithoutParticlesAndWithoutNeighbours_TakesTheLightestDensity) {
  std::unique_ptr<HandScene> scene = BuildHandScene();
  ASSERT_NE(scene, nullptr);
  const grid::CellCoord low_cell = {.x = 1, .y = 1, .z = 1};
  const grid::CellCoord high_cell = {.x = 1, .y = 1, .z = 2};
  scene->MakeLiquid(low_cell);
  scene->MakeLiquid(high_cell);
  scene->SetDensity(low_cell, 0.0);
  scene->SetDensity(high_cell, 0.0);
  const grid::FacePlaceIndex face = scene->FindFaceBetween(low_cell, high_cell);
  scene->OpenPiece(face);
  scene->arrays.lightest_density = 555.0;
  const auto built = BuildPressureEquations(scene->inputs(), *scene->held.buffers);
  ASSERT_TRUE(built.has_value());
  EXPECT_NEAR(ToPressureArrays(*scene->held.buffers).connections.data()[0].face_density, 555.0, 555.0 * kTolerance);

  // The lightest density is needed here, so a value that is not above 0 or not finite is bad input.
  for (const double lightest_density : {0.0, -1.0, std::numeric_limits<double>::infinity()}) {
    scene->arrays.lightest_density = lightest_density;
    const auto failed = BuildPressureEquations(scene->inputs(), *scene->held.buffers);
    ASSERT_FALSE(failed.has_value());
    EXPECT_EQ(failed.error().error, PressureError::kBadInput);
  }
  // When no cell needs it, any value is accepted.
  scene->SetDensity(low_cell, 1000.0);
  scene->SetDensity(high_cell, 1000.0);
  scene->arrays.lightest_density = 0.0;
  EXPECT_TRUE(BuildPressureEquations(scene->inputs(), *scene->held.buffers).has_value());
}

TEST(BuildPressureEquations, NonFiniteDensity_IsBadInput) {
  std::unique_ptr<HandScene> scene = BuildHandScene();
  ASSERT_NE(scene, nullptr);
  const grid::CellCoord cell = {.x = 2, .y = 2, .z = 2};
  scene->MakeLiquid(cell);
  scene->MakeLiquid({.x = 2, .y = 2, .z = 3});
  scene->OpenPiece(scene->FindFaceBetween(cell, {.x = 2, .y = 2, .z = 3}));
  const std::array<double, 4> bad_densities = {
      std::numeric_limits<double>::quiet_NaN(),
      std::numeric_limits<double>::infinity(),
      -std::numeric_limits<double>::infinity(),
      -1.0,
  };
  for (const double density : bad_densities) {
    scene->SetDensity(cell, density);
    const auto failed = BuildPressureEquations(scene->inputs(), *scene->held.buffers);
    ASSERT_FALSE(failed.has_value());
    EXPECT_EQ(failed.error().error, PressureError::kBadInput);
    EXPECT_EQ(failed.error().cell_index.value, scene->PlaceOf(cell));
    EXPECT_EQ(ReadBuildNumber(*scene->held.buffers), 0U);
  }
}

TEST(BuildPressureEquations, AirCellDensityIsNotRead) {
  std::unique_ptr<HandScene> scene = BuildHandScene();
  ASSERT_NE(scene, nullptr);
  scene->MakeLiquid({.x = 1, .y = 1, .z = 1});
  scene->MakeAir({.x = 1, .y = 1, .z = 2});
  scene->OpenPiece(scene->FindFaceBetween({.x = 1, .y = 1, .z = 1}, {.x = 1, .y = 1, .z = 2}), kCellWidth / 2);
  scene->SetDensity({.x = 1, .y = 1, .z = 2}, std::numeric_limits<double>::quiet_NaN());
  EXPECT_TRUE(BuildPressureEquations(scene->inputs(), *scene->held.buffers).has_value());
}

TEST(BuildPressureEquations, OpenPieceToASolidCell_AndClosedPieces_AreNoConnections) {
  std::unique_ptr<HandScene> scene = BuildHandScene();
  ASSERT_NE(scene, nullptr);
  scene->MakeLiquid({.x = 1, .y = 1, .z = 1});
  scene->MakeLiquid({.x = 2, .y = 1, .z = 1});
  // The solid cell above: a piece with open area but no pressure distance (the ends kLiquidToSolid).
  const grid::FacePlaceIndex to_solid = scene->FindFaceBetween({.x = 1, .y = 1, .z = 1}, {.x = 1, .y = 1, .z = 2});
  scene->PieceAt(to_solid) = {.open_area = kPieceArea, .pressure_distance = 0.0, .ends = FacePieceEnds::kLiquidToSolid};
  // A closed piece between the two liquid cells.
  const grid::FacePlaceIndex closed = scene->FindFaceBetween({.x = 1, .y = 1, .z = 1}, {.x = 2, .y = 1, .z = 1});
  scene->PieceAt(closed) = {.open_area = 0.0, .pressure_distance = kCellWidth};
  const auto built = BuildPressureEquations(scene->inputs(), *scene->held.buffers);
  ASSERT_TRUE(built.has_value());
  EXPECT_EQ(built->equation_count, 2U);
  EXPECT_EQ(built->connection_count, 0U);
}

TEST(BuildPressureEquations, ABadGeometryValueAtAConnection_IsReportedAtItsPiece) {
  std::unique_ptr<HandScene> scene = BuildHandScene();
  ASSERT_NE(scene, nullptr);
  scene->MakeLiquid({.x = 1, .y = 1, .z = 1});
  scene->MakeLiquid({.x = 1, .y = 1, .z = 2});
  const grid::FacePlaceIndex face = scene->FindFaceBetween({.x = 1, .y = 1, .z = 1}, {.x = 1, .y = 1, .z = 2});
  scene->OpenPiece(face);
  scene->PieceAt(face).pressure_distance = std::numeric_limits<double>::quiet_NaN();
  auto failed = BuildPressureEquations(scene->inputs(), *scene->held.buffers);
  ASSERT_FALSE(failed.has_value());
  EXPECT_EQ(failed.error().error, PressureError::kNotFinite);
  EXPECT_EQ(failed.error().face_piece_index.value, face.value);
  scene->PieceAt(face).pressure_distance = 0.0;
  failed = BuildPressureEquations(scene->inputs(), *scene->held.buffers);
  ASSERT_FALSE(failed.has_value());
  EXPECT_EQ(failed.error().error, PressureError::kBadInput);
  scene->PieceAt(face).pressure_distance = kCellWidth;
  scene->PieceAt(face).solid_volume_rate = std::numeric_limits<double>::infinity();
  failed = BuildPressureEquations(scene->inputs(), *scene->held.buffers);
  ASSERT_FALSE(failed.has_value());
  EXPECT_EQ(failed.error().error, PressureError::kNotFinite);
  scene->PieceAt(face).solid_volume_rate = 0.0;
  scene->arrays.velocity_before_pressure.data()[face.value] = std::numeric_limits<double>::quiet_NaN();
  failed = BuildPressureEquations(scene->inputs(), *scene->held.buffers);
  ASSERT_FALSE(failed.has_value());
  EXPECT_EQ(failed.error().error, PressureError::kBadInput);
  scene->arrays.velocity_before_pressure.data()[face.value] = 0.0;
  EXPECT_TRUE(BuildPressureEquations(scene->inputs(), *scene->held.buffers).has_value());
}

TEST(BuildPressureEquations, GasGroupAndFaceInputsBeyondTheBuffers_AreBadInput) {
  std::unique_ptr<HandScene> scene = BuildHandScene();
  ASSERT_NE(scene, nullptr);
  scene->MakeLiquid({.x = 1, .y = 1, .z = 1});
  const std::size_t bytes = ComputeRunMemoryPieceBytes(sizeof(std::uint32_t) * 64);
  std::expected<RunMemory, BufferError> memory = BuildRunMemory(RunOn::kCpu, bytes);
  ASSERT_TRUE(memory.has_value());
  auto blob_of_cell = grid::BuildCellValues<std::uint32_t>(scene->test_grid.grid, *memory);
  ASSERT_TRUE(blob_of_cell.has_value());
  const std::vector<BlockingMaterialFace> material_faces(1);
  const std::vector<SealedGasBlob> gas_blobs(1);

  EquationInputs inputs = scene->inputs();
  inputs.blocking_material_faces = std::span<const BlockingMaterialFace>(material_faces);
  EXPECT_EQ(BuildPressureEquations(inputs, *scene->held.buffers).error().error, PressureError::kBadInput);
  inputs = scene->inputs();
  inputs.sealed_gas_blobs = std::span<const SealedGasBlob>(gas_blobs);
  EXPECT_EQ(BuildPressureEquations(inputs, *scene->held.buffers).error().error, PressureError::kBadInput);
  inputs = scene->inputs();
  inputs.sealed_gas_blob_of_cell = &*blob_of_cell;
  EXPECT_EQ(BuildPressureEquations(inputs, *scene->held.buffers).error().error, PressureError::kBadInput);
  inputs = scene->inputs();
  inputs.gas_pressure_above_background = &scene->arrays.carried_pressure;
  EXPECT_EQ(BuildPressureEquations(inputs, *scene->held.buffers).error().error, PressureError::kBadInput);
  // One of the two gas arrays alone.
  inputs = scene->inputs();
  inputs.gas_pressure_above_atmosphere = &scene->arrays.carried_pressure;
  EXPECT_EQ(BuildPressureEquations(inputs, *scene->held.buffers).error().error, PressureError::kBadInput);
  EXPECT_EQ(ReadBuildNumber(*scene->held.buffers), 0U);
  EXPECT_TRUE(BuildPressureEquations(scene->inputs(), *scene->held.buffers).has_value());
}

TEST(BuildPressureEquations, BadInputsAndStaleArrays_FailBeforeTheFirstWrite) {
  std::unique_ptr<HandScene> scene = BuildHandScene();
  ASSERT_NE(scene, nullptr);
  scene->MakeLiquid({.x = 1, .y = 1, .z = 1});
  PressureBuffers& buffers = *scene->held.buffers;
  const auto first = BuildPressureEquations(scene->inputs(), buffers);
  ASSERT_TRUE(first.has_value());
  const std::uint64_t first_number = first->build_number;
  EXPECT_EQ(ReadBuildNumber(buffers), first_number);

  EquationInputs null_velocity = scene->inputs();
  null_velocity.velocity_before_pressure = nullptr;
  EXPECT_EQ(BuildPressureEquations(null_velocity, buffers).error().error, PressureError::kBadInput);
  EXPECT_EQ(ReadBuildNumber(buffers), 0U);  // A failed build leaves the earlier equations stale.

  EquationInputs null_grid = scene->inputs();
  null_grid.grid = nullptr;
  EXPECT_EQ(BuildPressureEquations(null_grid, buffers).error().error, PressureError::kBadInput);

  EquationInputs no_step = scene->inputs();
  no_step.geometry.step_duration = 0.0;
  EXPECT_EQ(BuildPressureEquations(no_step, buffers).error().error, PressureError::kBadInput);

  EquationInputs negative_tension = scene->inputs();
  negative_tension.surface_tension_with_air = -0.1;
  EXPECT_EQ(BuildPressureEquations(negative_tension, buffers).error().error, PressureError::kBadInput);

  EquationInputs partial_range = scene->inputs();
  partial_range.blocks.block_count = 0;
  EXPECT_EQ(BuildPressureEquations(partial_range, buffers).error().error, PressureError::kBadInput);

  EquationInputs other_version = scene->inputs();
  other_version.geometry.grid_version.value += 1;
  EXPECT_EQ(BuildPressureEquations(other_version, buffers).error().error, PressureError::kWrongGridVersion);

  EquationInputs no_mark = scene->inputs();
  no_mark.geometry.step_try = 0;
  EXPECT_EQ(BuildPressureEquations(no_mark, buffers).error().error, PressureError::kWrongStageOrder);
  EquationInputs other_try = scene->inputs();
  other_try.geometry.step_try = 6;
  EXPECT_EQ(BuildPressureEquations(other_try, buffers).error().error, PressureError::kWrongStageOrder);

  // A build after the failures gets a number that no earlier build had, so the first build's equations stay stale.
  const auto again = BuildPressureEquations(scene->inputs(), buffers);
  ASSERT_TRUE(again.has_value());
  EXPECT_NE(again->build_number, first_number);
  EXPECT_EQ(ReadBuildNumber(buffers), again->build_number);
}

TEST(BuildPressureEquations, ABadPocketIndex_IsBadInput) {
  std::unique_ptr<HandScene> scene = BuildHandScene();
  ASSERT_NE(scene, nullptr);
  scene->MakeLiquid({.x = 1, .y = 1, .z = 1});
  scene->MakeAir({.x = 1, .y = 1, .z = 2});
  scene->OpenPiece(scene->FindFaceBetween({.x = 1, .y = 1, .z = 1}, {.x = 1, .y = 1, .z = 2}), kCellWidth / 2);
  std::vector<AirPocket> pockets(1);
  std::expected<RunMemory, BufferError> memory =
      BuildRunMemory(RunOn::kCpu, ComputeRunMemoryPieceBytes(sizeof(std::uint32_t) * 64));
  ASSERT_TRUE(memory.has_value());
  auto pocket_of_cell = grid::BuildCellValues<std::uint32_t>(scene->test_grid.grid, *memory);
  ASSERT_TRUE(pocket_of_cell.has_value());
  for (std::size_t place = 0; place < 64; ++place) {
    pocket_of_cell->data()[place] = kNoAirPocket;
  }
  pocket_of_cell->data()[scene->PlaceOf({.x = 1, .y = 1, .z = 2})] = 1;  // Past the one pocket.
  AirPockets air_pockets;
  air_pockets.pockets = std::span<const AirPocket>(pockets);
  air_pockets.pocket_of_cell = &*pocket_of_cell;
  EquationInputs inputs = scene->inputs();
  inputs.air_pockets = &air_pockets;
  const auto failed = BuildPressureEquations(inputs, *scene->held.buffers);
  ASSERT_FALSE(failed.has_value());
  EXPECT_EQ(failed.error().error, PressureError::kBadInput);
}

TEST(BuildPressureEquations, HydrostaticColumn_ConnectsEveryCellToItsNeighbours) {
  auto scene = BuildHydrostaticColumn(RunOn::kCpu, 4);
  ASSERT_TRUE(scene.has_value());
  const auto built = BuildPressureEquations((*scene)->inputs(), *(*scene)->held.buffers);
  ASSERT_TRUE(built.has_value());
  // 4 x 4 x 4 liquid cells: 3 x 4 x 4 pieces between neighbours along each axis, and 16 open pieces at the top of the
  // grid. The side walls and the floor are closed.
  EXPECT_EQ(built->equation_count, 64U);
  EXPECT_EQ(built->connection_count, 3U * 48U + 16U);
  const PressureArrays& arrays = ToPressureArrays(*(*scene)->held.buffers);
  std::uint32_t air_ends = 0;
  for (std::uint32_t index = 0; index < built->connection_count; ++index) {
    const CellConnection& connection = arrays.connections.data()[index];
    EXPECT_NEAR(connection.face_density, 1000.0, 1000.0 * kTolerance);
    EXPECT_EQ(connection.reference_pressure, 0.0);
    if (connection.equation_high == kNoEquation) {
      ++air_ends;
    }
    const grid::FacePlaceIndex face = connection.face_piece_index;
    if (grid::ToAxis(face) == Axis::kZ) {
      EXPECT_DOUBLE_EQ(connection.velocity_before_pressure, -kEquationGravity * kEquationStepDuration);
    } else {
      EXPECT_EQ(connection.velocity_before_pressure, 0.0);
    }
  }
  EXPECT_EQ(air_ends, 16U);
}

TEST(BuildPressureEquations, MixedSizeScene_ConnectionsAreOrderedByFacePiece) {
  auto scene = BuildMixedSizeScene(RunOn::kCpu, {.x = 4, .y = 4, .z = 4}, 0.0);
  ASSERT_TRUE(scene.has_value());
  const auto built = BuildPressureEquations((*scene)->inputs(), *(*scene)->held.buffers);
  ASSERT_TRUE(built.has_value());
  EXPECT_EQ(built->equation_count, 92U);
  EXPECT_EQ(built->connection_count, 340U);
  ASSERT_GT(built->connection_count, 0U);
  const PressureArrays& arrays = ToPressureArrays(*(*scene)->held.buffers);
  const GeometrySnapshot& geometry = (*scene)->geometry;
  for (std::uint32_t index = 0; index < built->connection_count; ++index) {
    const CellConnection& connection = arrays.connections.data()[index];
    if (index > 0) {
      EXPECT_LT(arrays.connections.data()[index - 1].face_piece_index.value, connection.face_piece_index.value);
    }
    const FacePieceGeometry& piece = geometry.face_pieces->data()[connection.face_piece_index.value];
    EXPECT_EQ(connection.open_area, piece.open_area);
    EXPECT_GT(connection.open_area, 0.0);
    EXPECT_EQ(connection.solid_volume_rate, piece.solid_volume_rate);
    EXPECT_TRUE(connection.equation_low != kNoEquation || connection.equation_high != kNoEquation);
    EXPECT_LT(connection.equation_low == kNoEquation ? 0U : connection.equation_low, built->equation_count);
    EXPECT_NEAR(connection.face_density, 1000.0, 1000.0 * kTolerance);
    EXPECT_NEAR(
        connection.velocity_per_pressure,
        kEquationStepDuration / (connection.face_density * piece.pressure_distance),
        connection.velocity_per_pressure * kTolerance
    );
  }
  for (std::uint32_t index = 1; index < built->equation_count; ++index) {
    EXPECT_LT(
        arrays.cell_equations.data()[index - 1].cell_index.value,
        arrays.cell_equations.data()[index].cell_index.value
    );
  }
}

// Reads a scene's cell and face arrays through the call that the steps take.
EquationCall
BuildCallOfScene(const EquationScene& scene, const PressureBuffers& buffers, std::uint32_t equation_count) {
  const grid::GridTables tables = scene.test_grid.grid.tables(RunOn::kCpu);
  return {
      .tables = tables,
      .cell_place_count = tables.block_count * static_cast<std::uint32_t>(grid::kCellPlacesPerBlock),
      .equation_count = equation_count,
      .cells = scene.geometry.cells->data(),
      .face_pieces = scene.geometry.face_pieces->data(),
      .mixture_density = scene.arrays.mixture_density.data(),
      .carried_pressure = scene.arrays.carried_pressure.data(),
      .velocity_before_pressure = scene.arrays.velocity_before_pressure.data(),
      .equation_of_cell = ToPressureArrays(buffers).equation_of_cell.data(),
      .step_duration = kEquationStepDuration,
      .lightest_density = scene.arrays.lightest_density,
  };
}

TEST(PressureEquationsSteps, PrivateForm_ConnectionEndPastTheGrid_IsInternalFault) {
  auto scene = BuildMixedSizeScene(RunOn::kCpu, {.x = 4, .y = 4, .z = 4}, 0.0);
  ASSERT_TRUE(scene.has_value());
  const auto built = BuildPressureEquations((*scene)->inputs(), *(*scene)->held.buffers);
  ASSERT_TRUE(built.has_value());
  EquationCall call = BuildCallOfScene(**scene, *(*scene)->held.buffers, built->equation_count);
  const PressureArrays& arrays = ToPressureArrays(*(*scene)->held.buffers);
  const CellConnection& last = arrays.connections.data()[built->connection_count - 1];
  // With the real counts the connection is found again, bit for bit.
  const ConnectionResult whole = ComputeConnectionAt(call, last.face_piece_index.value);
  ASSERT_EQ(whole.error, PressureError::kNone);
  ASSERT_TRUE(whole.is_connection);
  EXPECT_EQ(ToFieldWords(whole.connection), ToFieldWords(last));
  // With a grid of 10 cell places, the cells of the piece lie past it.
  call.cell_place_count = 10;
  const ConnectionResult past_the_grid = ComputeConnectionAt(call, last.face_piece_index.value);
  EXPECT_EQ(past_the_grid.error, PressureError::kInternalFault);
  EXPECT_FALSE(past_the_grid.is_connection);
  // An equation index past the equation count is a fault too.
  call = BuildCallOfScene(**scene, *(*scene)->held.buffers, 1);
  EXPECT_EQ(ComputeConnectionAt(call, last.face_piece_index.value).error, PressureError::kInternalFault);
}

TEST(PressureEquationsSteps, SeriesDensityAtASizeStep_WeighsEachCellByItsOwnHalfWidth) {
  auto scene = BuildMixedSizeScene(RunOn::kCpu, {.x = 4, .y = 4, .z = 4}, 0.0);
  ASSERT_TRUE(scene.has_value());
  const auto first_build = BuildPressureEquations((*scene)->inputs(), *(*scene)->held.buffers);
  ASSERT_TRUE(first_build.has_value());
  const grid::GridTables tables = (*scene)->test_grid.grid.tables(RunOn::kCpu);
  const auto size_level_of = [&tables](std::uint32_t cell_place) {
    return grid::ToSizeLevel(tables, grid::ToCellBlockIndex(grid::CellPlaceIndex{.value = cell_place}));
  };
  // The first connection between two equation cells of different size levels.
  const PressureArrays& arrays = ToPressureArrays(*(*scene)->held.buffers);
  std::uint32_t big_cell = grid::kNoIndex;
  std::uint32_t small_cell = grid::kNoIndex;
  std::uint32_t face_place = grid::kNoIndex;
  for (std::uint32_t index = 0; index < first_build->connection_count && face_place == grid::kNoIndex; ++index) {
    const CellConnection& connection = arrays.connections.data()[index];
    if (connection.equation_low == kNoEquation || connection.equation_high == kNoEquation) {
      continue;
    }
    const std::uint32_t low_cell = arrays.cell_equations.data()[connection.equation_low].cell_index.value;
    const std::uint32_t high_cell = arrays.cell_equations.data()[connection.equation_high].cell_index.value;
    if (size_level_of(low_cell) != size_level_of(high_cell)) {
      const bool is_low_big = size_level_of(low_cell) < size_level_of(high_cell);
      big_cell = is_low_big ? low_cell : high_cell;
      small_cell = is_low_big ? high_cell : low_cell;
      face_place = connection.face_piece_index.value;
    }
  }
  ASSERT_NE(face_place, grid::kNoIndex);
  // The big cell is 0.1 m wide (half width 0.05 m) with 1000 kg/m3, the small one 0.05 m (half width 0.025 m) with
  // 700 kg/m3: (1000 x 0.05 + 700 x 0.025) / 0.075 = 900 kg/m3. Equal halves would give 850 and half the pressure
  // distance on each side too.
  (*scene)->arrays.mixture_density.data()[big_cell] = 1000.0;
  (*scene)->arrays.mixture_density.data()[small_cell] = 700.0;
  const auto built = BuildPressureEquations((*scene)->inputs(), *(*scene)->held.buffers);
  ASSERT_TRUE(built.has_value());
  const CellConnection* connection = nullptr;
  for (std::uint32_t index = 0; index < built->connection_count; ++index) {
    if (arrays.connections.data()[index].face_piece_index.value == face_place) {
      connection = &arrays.connections.data()[index];
    }
  }
  ASSERT_NE(connection, nullptr);
  EXPECT_NEAR(connection->face_density, 900.0, 900.0 * kTolerance);
  const double pressure_distance = (*scene)->geometry.face_pieces->data()[face_place].pressure_distance;
  EXPECT_NEAR(
      connection->velocity_per_pressure,
      kEquationStepDuration / (900.0 * pressure_distance),
      connection->velocity_per_pressure * kTolerance
  );
}

TEST(PressureEquationsSteps, PrivateForm_CellAtAnInactivePlace_IsInternalFault) {
  auto scene = BuildMixedSizeScene(RunOn::kCpu, {.x = 4, .y = 4, .z = 4}, 0.0);
  ASSERT_TRUE(scene.has_value());
  const auto built = BuildPressureEquations((*scene)->inputs(), *(*scene)->held.buffers);
  ASSERT_TRUE(built.has_value());
  EquationCall call = BuildCallOfScene(**scene, *(*scene)->held.buffers, built->equation_count);
  call.bulk_stiffness = (*scene)->arrays.bulk_stiffness.data();
  // A place of the first cell block that is not active (the cell is split), and an equation cell that is.
  std::uint32_t inactive_place = grid::kNoIndex;
  std::uint32_t active_equation_place = grid::kNoIndex;
  for (std::uint32_t place = 0; place < call.cell_place_count; ++place) {
    const bool is_active = grid::ComputeIsActiveCellPlace(call.tables, {.value = place});
    if (!is_active && inactive_place == grid::kNoIndex) {
      inactive_place = place;
    }
    if (is_active && ComputeHasEquation(call.cells[place].content) && active_equation_place == grid::kNoIndex) {
      active_equation_place = place;
    }
  }
  ASSERT_NE(inactive_place, grid::kNoIndex);
  ASSERT_NE(active_equation_place, grid::kNoIndex);
  EXPECT_EQ(ComputeCellEquationAt(call, active_equation_place).error, PressureError::kNone);
  // The snapshot says that the inactive place holds liquid, which no result of FindLiquidSurface does.
  std::vector<CellGeometry> cells(call.cell_place_count);
  for (std::uint32_t place = 0; place < call.cell_place_count; ++place) {
    cells[place] = call.cells[place];
  }
  cells[inactive_place] = cells[active_equation_place];
  call.cells = cells.data();
  const CellEquationResult result = ComputeCellEquationAt(call, inactive_place);
  EXPECT_EQ(result.error, PressureError::kInternalFault);
  EXPECT_EQ(result.magnitude, static_cast<double>(inactive_place));
}

TEST(PressureEquationsSteps, PrivateForm_OutsidePiece_IsBadInput) {
  auto scene = BuildMixedSizeScene(RunOn::kCpu, {.x = 4, .y = 4, .z = 4}, 0.0);
  ASSERT_TRUE(scene.has_value());
  const auto built = BuildPressureEquations((*scene)->inputs(), *(*scene)->held.buffers);
  ASSERT_TRUE(built.has_value());
  EquationCall call = BuildCallOfScene(**scene, *(*scene)->held.buffers, built->equation_count);
  const std::uint32_t face_place =
      ToPressureArrays(*(*scene)->held.buffers).connections.data()[0].face_piece_index.value;
  const std::size_t face_place_count = std::size_t{call.tables.block_count} * grid::kFacePlacesPerBlock;
  std::vector<grid::FacePieceKind> kinds(face_place_count);
  for (std::size_t place = 0; place < face_place_count; ++place) {
    kinds[place] = call.tables.face_piece_kinds[place];
  }
  kinds[face_place] = grid::FacePieceKind::kOutsidePiece;
  call.tables.face_piece_kinds = kinds.data();
  const PieceEnds ends = ComputePieceEnds(call, face_place);
  EXPECT_EQ(ends.error, PressureError::kBadInput);
  const ConnectionResult result = ComputeConnectionAt(call, face_place);
  EXPECT_EQ(result.error, PressureError::kBadInput);
  EXPECT_FALSE(result.is_connection);
}

TEST(PressureEquationsSteps, FailureKeys_NameThePassAndThePlace) {
  EXPECT_EQ(kPassEquations, 1U);
  EXPECT_EQ(kPassConnections, 2U);
  EXPECT_EQ(ComputeEquationFailureKey(7), ToPressureFailureKey(kPassEquations, 7, 0, 1));
  EXPECT_EQ(ComputeConnectionFailureKey(7), ToPressureFailureKey(kPassConnections, 7, 0, 1));
  EXPECT_LT(ComputeEquationFailureKey(1000), ComputeConnectionFailureKey(0));
  const PressureFailure equation_failure = ToEquationItemFailure(PressureError::kBadInput, -2.0, 11);
  EXPECT_EQ(equation_failure.cell_index.value, 11U);
  EXPECT_EQ(equation_failure.face_piece_index.value, grid::kNoIndex);
  EXPECT_EQ(equation_failure.magnitude, -2.0);
  const PressureFailure connection_failure = ToConnectionItemFailure(PressureError::kNotFinite, 3.0, 12);
  EXPECT_EQ(connection_failure.face_piece_index.value, 12U);
  EXPECT_EQ(connection_failure.cell_index.value, grid::kNoIndex);
}

TEST(ComputeEquationIndexes, MatchesBuild) {
  for (const bool is_gas : {false, true}) {
    auto scene = BuildMixedSizeScene(RunOn::kCpu, {.x = 4, .y = 4, .z = 4}, 0.0);
    ASSERT_TRUE(scene.has_value());
    PressureArrays& arrays = ToPressureArrays(*(*scene)->held.buffers);
    const std::size_t cell_place_count = std::size_t{(*scene)->test_grid.grid.counts().cell_blocks} * 64;
    if (is_gas) {
      for (std::size_t place = 0; place < cell_place_count; ++place) {
        CellGeometry& cell = arrays.cell_geometry.data()[place];
        cell.content = cell.content == CellContent::kLiquid ? CellContent::kGas : cell.content;
      }
    }
    const auto built = BuildPressureEquations((*scene)->inputs(), *(*scene)->held.buffers);
    ASSERT_TRUE(built.has_value());
    EXPECT_GT(built->equation_count, 0U);

    std::expected<RunMemory, BufferError> memory =
        BuildRunMemory(RunOn::kCpu, ComputeRunMemoryPieceBytes(sizeof(std::uint32_t) * cell_place_count));
    ASSERT_TRUE(memory.has_value());
    auto equation_of_cell = grid::BuildCellValues<std::uint32_t>((*scene)->test_grid.grid, *memory);
    ASSERT_TRUE(equation_of_cell.has_value());
    const auto count =
        ComputeEquationIndexes((*scene)->geometry, (*scene)->test_grid.grid.all_blocks(), *equation_of_cell);
    ASSERT_TRUE(count.has_value());
    EXPECT_EQ(*count, built->equation_count);
    for (std::size_t place = 0; place < cell_place_count; ++place) {
      EXPECT_EQ(equation_of_cell->data()[place], arrays.equation_of_cell.data()[place]) << "cell place " << place;
    }
  }
}

TEST(ComputeEquationIndexes, ChecksItsInputs) {
  std::unique_ptr<HandScene> scene = BuildHandScene();
  ASSERT_NE(scene, nullptr);
  scene->MakeLiquid({.x = 1, .y = 1, .z = 1});
  scene->MakeAir({.x = 1, .y = 1, .z = 2});
  std::expected<RunMemory, BufferError> memory =
      BuildRunMemory(RunOn::kCpu, ComputeRunMemoryPieceBytes(sizeof(std::uint32_t) * 64));
  ASSERT_TRUE(memory.has_value());
  auto equation_of_cell = grid::BuildCellValues<std::uint32_t>(scene->test_grid.grid, *memory);
  ASSERT_TRUE(equation_of_cell.has_value());
  const grid::CellBlockRange all_blocks = scene->test_grid.grid.all_blocks();

  const auto count = ComputeEquationIndexes(scene->snapshot.snapshot(), all_blocks, *equation_of_cell);
  ASSERT_TRUE(count.has_value());
  EXPECT_EQ(*count, 1U);
  EXPECT_EQ(equation_of_cell->data()[scene->PlaceOf({.x = 1, .y = 1, .z = 1})], 0U);
  EXPECT_EQ(equation_of_cell->data()[scene->PlaceOf({.x = 1, .y = 1, .z = 2})], kNoEquation);

  GeometrySnapshot stale = scene->snapshot.snapshot();
  stale.step_try = 0;
  EXPECT_EQ(
      ComputeEquationIndexes(stale, all_blocks, *equation_of_cell).error().error,
      PressureError::kWrongStageOrder
  );
  GeometrySnapshot other_version = scene->snapshot.snapshot();
  other_version.grid_version.value += 1;
  EXPECT_EQ(
      ComputeEquationIndexes(other_version, all_blocks, *equation_of_cell).error().error,
      PressureError::kWrongGridVersion
  );
  GeometrySnapshot no_cells = scene->snapshot.snapshot();
  no_cells.cells = nullptr;
  EXPECT_EQ(ComputeEquationIndexes(no_cells, all_blocks, *equation_of_cell).error().error, PressureError::kBadInput);
  grid::CellBlockRange no_blocks = all_blocks;
  no_blocks.block_count = 0;
  EXPECT_EQ(
      ComputeEquationIndexes(scene->snapshot.snapshot(), no_blocks, *equation_of_cell).error().error,
      PressureError::kBadInput
  );
}

// ---- Steps 14 and 15: the balances of each cell, the free solids and the product ----

// A hand scene of two liquid cells one above the other, with the piece between them open and the piece above the upper
// one open to the air: the cell at z = 0 is equation 0 and the one at z = 1 is equation 1.
struct TwoCellScene {
  std::unique_ptr<HandScene> scene;
  grid::FacePlaceIndex between_liquids{grid::kNoIndex};
  grid::FacePlaceIndex to_air{grid::kNoIndex};
  std::uint32_t lower_place = 0;
  std::uint32_t upper_place = 0;
};

TwoCellScene BuildTwoCellScene() {
  TwoCellScene result;
  result.scene = BuildHandScene();
  if (result.scene == nullptr) {
    return result;
  }
  const HandScene& scene = *result.scene;
  scene.MakeLiquid({.x = 0, .y = 0, .z = 0});
  scene.MakeLiquid({.x = 0, .y = 0, .z = 1});
  scene.MakeAir({.x = 0, .y = 0, .z = 2});
  result.between_liquids = scene.FindFaceBetween({.x = 0, .y = 0, .z = 0}, {.x = 0, .y = 0, .z = 1});
  result.to_air = scene.FindFaceBetween({.x = 0, .y = 0, .z = 1}, {.x = 0, .y = 0, .z = 2});
  result.lower_place = scene.PlaceOf({.x = 0, .y = 0, .z = 0});
  result.upper_place = scene.PlaceOf({.x = 0, .y = 0, .z = 1});
  scene.OpenPiece(result.between_liquids);
  scene.OpenPiece(result.to_air, kCellWidth / 2);
  return result;
}

// One free solid of mass 2 kg and inertia 0.5 kg m2 on every axis, so G = diag(0.5, 0.5, 0.5, 2, 2, 2).
FreeSolidInertia BuildPlainSolid() {
  return {
      .mass = 2.0,
      .inertia_at_start = {.xx = 0.5, .xy = 0, .xz = 0, .yx = 0, .yy = 0.5, .yz = 0, .zx = 0, .zy = 0, .zz = 0.5},
  };
}

TEST(BuildPressureEquations, BalancesOfTwoCells_AreTheClosedForms) {
  TwoCellScene two = BuildTwoCellScene();
  ASSERT_NE(two.scene, nullptr);
  HandScene& scene = *two.scene;
  scene.PieceAt(two.between_liquids).solid_volume_rate = 3e-6;
  scene.arrays.velocity_before_pressure.data()[two.between_liquids.value] = -0.25;
  scene.arrays.velocity_before_pressure.data()[two.to_air.value] = 0.5;
  scene.arrays.bulk_stiffness.data()[two.lower_place] = 1e6;  // Pa; the upper cell cannot be squeezed.
  scene.arrays.carried_pressure.data()[two.lower_place] = 40.0;
  scene.arrays.added_volume_rate.data()[two.upper_place] = 2e-7;

  const auto built = BuildPressureEquations(scene.inputs(), *scene.held.buffers);
  ASSERT_TRUE(built.has_value());
  const PressureArrays& arrays = ToPressureArrays(*scene.held.buffers);
  const CellEquation& lower = arrays.cell_equations.data()[0];
  const CellEquation& upper = arrays.cell_equations.data()[1];

  // squeeze_allowance = V / (K dt) = 1.25e-4 / (1e6 x 1e-3) = 1.25e-7 m3/(Pa s); the upper cell has none.
  EXPECT_NEAR(lower.squeeze_allowance, 1.25e-7, 1.25e-7 * kTolerance);
  EXPECT_EQ(upper.squeeze_allowance, 0.0);
  EXPECT_EQ(lower.added_volume_rate, 0.0);
  EXPECT_EQ(upper.added_volume_rate, 2e-7);
  // The piece between the cells: 0.0025 x (-0.25) + 3e-6 = -6.22e-4 m3/s along +z. The lower cell is its low end
  // (s = +1), the upper cell its high end (s = -1) and the low end of the piece to the air: 0.0025 x 0.5 = 1.25e-3.
  const double between_flow = -6.22e-4;
  const double air_flow = 1.25e-3;
  EXPECT_NEAR(lower.flow_imbalance_before_pressure, -between_flow, 6.22e-4 * kTolerance);
  EXPECT_NEAR(upper.flow_imbalance_before_pressure, between_flow - air_flow, 1.872e-3 * kTolerance);
  // own_weight = squeeze_allowance + flow_per_pressure of each connection: 5e-8 between the cells, 1e-7 to the air.
  EXPECT_NEAR(lower.own_weight, 1.25e-7 + 5e-8, 1.75e-7 * kTolerance);
  EXPECT_NEAR(upper.own_weight, 5e-8 + 1e-7, 1.5e-7 * kTolerance);
  EXPECT_EQ(lower.carried_pressure, 40.0);
  EXPECT_EQ(built->blobs.size(), 1U);
}

// ---- Every face piece of a cell counts in its flow imbalance, a connection or not ----

TEST(BuildPressureEquations, LiquidCellBesideASolidCell_CountsThePieceFlowAtItsEnd) {
  const std::array<bool, 2> liquid_is_low_end = {true, false};
  for (const bool is_low : liquid_is_low_end) {
    std::unique_ptr<HandScene> scene = BuildHandScene();
    ASSERT_NE(scene, nullptr);
    const grid::CellCoord lower = {.x = 1, .y = 1, .z = 1};
    const grid::CellCoord upper = {.x = 1, .y = 1, .z = 2};
    scene->MakeLiquid(is_low ? lower : upper);
    const grid::FacePlaceIndex face = scene->FindFaceBetween(lower, upper);
    // 0.001 m2 x 0.2 m/s + 1e-6 m3/s = 2.01e-4 m3/s along +z; the piece to the solid is no connection.
    scene->PieceAt(face) = {
        .open_area = 0.001,
        .solid_volume_rate = 1e-6,
        .pressure_distance = 0.0,
        .ends = FacePieceEnds::kLiquidToSolid,
    };
    scene->arrays.velocity_before_pressure.data()[face.value] = 0.2;
    // A lone cell with a flow cannot absorb it: the sealed check is left to ApplyAddedVolumeRate.
    EquationInputs inputs = scene->inputs();
    inputs.sealed_blob_check = SealedBlobCheck::kWhenRatesApplied;
    const auto built = BuildPressureEquations(inputs, *scene->held.buffers);
    ASSERT_TRUE(built.has_value());
    EXPECT_EQ(built->equation_count, 1U);
    EXPECT_EQ(built->connection_count, 0U);
    const CellEquation& cell = ToPressureArrays(*scene->held.buffers).cell_equations.data()[0];
    const double expected_imbalance = is_low ? -2.01e-4 : 2.01e-4;
    EXPECT_NEAR(cell.flow_imbalance_before_pressure, expected_imbalance, 2.01e-4 * kTolerance);
    EXPECT_EQ(cell.own_weight, cell.squeeze_allowance);
  }
}

TEST(BuildPressureEquations, PieceCoveredBetweenTwoLiquidCells_CountsItsSolidVolumeRateAtBothEnds) {
  std::unique_ptr<HandScene> scene = BuildHandScene();
  ASSERT_NE(scene, nullptr);
  scene->MakeLiquid({.x = 1, .y = 1, .z = 1});
  scene->MakeLiquid({.x = 1, .y = 1, .z = 2});
  const grid::FacePlaceIndex face = scene->FindFaceBetween({.x = 1, .y = 1, .z = 1}, {.x = 1, .y = 1, .z = 2});
  // Fully covered by a solid that moves toward -z: no open area, a volume rate of -2e-6 m3/s along +z.
  scene->PieceAt(face) = {.open_area = 0.0, .solid_volume_rate = -2e-6, .pressure_distance = kCellWidth};
  // A lone cell with a flow cannot absorb it: the sealed check is left to ApplyAddedVolumeRate.
  EquationInputs inputs = scene->inputs();
  inputs.sealed_blob_check = SealedBlobCheck::kWhenRatesApplied;
  const auto built = BuildPressureEquations(inputs, *scene->held.buffers);
  ASSERT_TRUE(built.has_value());
  EXPECT_EQ(built->connection_count, 0U);
  const PressureArrays& arrays = ToPressureArrays(*scene->held.buffers);
  EXPECT_EQ(arrays.cell_equations.data()[0].flow_imbalance_before_pressure, 2e-6);
  EXPECT_EQ(arrays.cell_equations.data()[1].flow_imbalance_before_pressure, -2e-6);
  EXPECT_EQ(arrays.cell_equations.data()[0].own_weight, arrays.cell_equations.data()[0].squeeze_allowance);
  EXPECT_EQ(arrays.cell_equations.data()[1].own_weight, arrays.cell_equations.data()[1].squeeze_allowance);
}

TEST(BuildPressureEquations, ClosedPieceAtTheGridEdge_CountsItsSolidVolumeRate) {
  std::unique_ptr<HandScene> scene = BuildHandScene();
  ASSERT_NE(scene, nullptr);
  const grid::CellCoord top = {.x = 0, .y = 0, .z = 3};
  scene->MakeLiquid(top);
  const grid::FacePlaceIndex edge = scene->FindGridEdgeAbove(top);
  ASSERT_NE(edge.value, grid::kNoIndex);
  scene->PieceAt(edge) = {.open_area = 0.0, .solid_volume_rate = 3e-6, .pressure_distance = kCellWidth / 2};
  // A lone cell with a flow cannot absorb it: the sealed check is left to ApplyAddedVolumeRate.
  EquationInputs inputs = scene->inputs();
  inputs.sealed_blob_check = SealedBlobCheck::kWhenRatesApplied;
  const auto built = BuildPressureEquations(inputs, *scene->held.buffers);
  ASSERT_TRUE(built.has_value());
  EXPECT_EQ(built->connection_count, 0U);
  // The liquid cell is the low end of the piece: the solid pushes 3e-6 m3/s out of it.
  EXPECT_EQ(ToPressureArrays(*scene->held.buffers).cell_equations.data()[0].flow_imbalance_before_pressure, -3e-6);
}

TEST(BuildPressureEquations, NotFiniteValueOfAPieceThatIsNoConnection_FailsAtThatPiece) {
  const double not_a_number = std::numeric_limits<double>::quiet_NaN();
  std::unique_ptr<HandScene> scene = BuildHandScene();
  ASSERT_NE(scene, nullptr);
  scene->MakeLiquid({.x = 1, .y = 1, .z = 1});
  const grid::FacePlaceIndex beside_solid = scene->FindFaceBetween({.x = 1, .y = 1, .z = 1}, {.x = 1, .y = 1, .z = 2});
  scene->PieceAt(beside_solid) = {.open_area = 0.0, .solid_volume_rate = not_a_number, .pressure_distance = 0.0};
  auto failed = BuildPressureEquations(scene->inputs(), *scene->held.buffers);
  ASSERT_FALSE(failed.has_value());
  EXPECT_EQ(failed.error().error, PressureError::kNotFinite);
  EXPECT_EQ(failed.error().face_piece_index.value, beside_solid.value);
  EXPECT_EQ(ReadBuildNumber(*scene->held.buffers), 0U);
  scene->PieceAt(beside_solid) = {.open_area = not_a_number, .pressure_distance = 0.0};
  failed = BuildPressureEquations(scene->inputs(), *scene->held.buffers);
  ASSERT_FALSE(failed.has_value());
  EXPECT_EQ(failed.error().error, PressureError::kNotFinite);
  EXPECT_EQ(failed.error().face_piece_index.value, beside_solid.value);
  scene->PieceAt(beside_solid) = {.open_area = 0.0, .pressure_distance = 0.0};
  scene->arrays.velocity_before_pressure.data()[beside_solid.value] = not_a_number;
  failed = BuildPressureEquations(scene->inputs(), *scene->held.buffers);
  ASSERT_FALSE(failed.has_value());
  // The velocity is an input, so it is kBadInput here as it is on a connection.
  EXPECT_EQ(failed.error().error, PressureError::kBadInput);
  EXPECT_EQ(failed.error().face_piece_index.value, beside_solid.value);
  // A piece between two solid cells has no equation end: its values are not read.
  scene->arrays.velocity_before_pressure.data()[beside_solid.value] = 0.0;
  const grid::FacePlaceIndex between_solids =
      scene->FindFaceBetween({.x = 2, .y = 2, .z = 2}, {.x = 2, .y = 2, .z = 3});
  scene->PieceAt(between_solids) = {.open_area = not_a_number, .pressure_distance = 0.0};
  EXPECT_TRUE(BuildPressureEquations(scene->inputs(), *scene->held.buffers).has_value());
}

TEST(BuildPressureEquations, NegativeOpenAreaOfAPieceThatIsNoConnection_IsBadInput) {
  std::unique_ptr<HandScene> scene = BuildHandScene();
  ASSERT_NE(scene, nullptr);
  scene->MakeLiquid({.x = 1, .y = 1, .z = 1});
  const grid::FacePlaceIndex beside_solid = scene->FindFaceBetween({.x = 1, .y = 1, .z = 1}, {.x = 1, .y = 1, .z = 2});
  scene->PieceAt(beside_solid) = {.open_area = -0.001, .pressure_distance = 0.0};
  const auto failed = BuildPressureEquations(scene->inputs(), *scene->held.buffers);
  ASSERT_FALSE(failed.has_value());
  EXPECT_EQ(failed.error().error, PressureError::kBadInput);
  EXPECT_EQ(failed.error().face_piece_index.value, beside_solid.value);
  EXPECT_EQ(ReadBuildNumber(*scene->held.buffers), 0U);
}

TEST(BuildPressureEquations, CellSumThatOverflows_FailsAtItsCellAndAPieceFailureComesFirst) {
  const double not_a_number = std::numeric_limits<double>::quiet_NaN();
  std::unique_ptr<HandScene> scene = BuildHandScene();
  ASSERT_NE(scene, nullptr);
  scene->MakeLiquid({.x = 1, .y = 1, .z = 1});
  scene->MakeLiquid({.x = 3, .y = 3, .z = 3});
  const grid::FacePlaceIndex overflowing = scene->FindFaceBetween({.x = 1, .y = 1, .z = 1}, {.x = 1, .y = 1, .z = 2});
  const grid::FacePlaceIndex not_finite = scene->FindFaceBetween({.x = 3, .y = 3, .z = 2}, {.x = 3, .y = 3, .z = 3});
  ASSERT_NE(overflowing.value, grid::kNoIndex);
  ASSERT_NE(not_finite.value, grid::kNoIndex);
  // Finite values whose flow overflows: the sum of the cell is not finite, and the piece check cannot see it.
  scene->PieceAt(overflowing) = {.open_area = 1e200, .pressure_distance = 0.0};
  scene->arrays.velocity_before_pressure.data()[overflowing.value] = 1e200;
  auto failed = BuildPressureEquations(scene->inputs(), *scene->held.buffers);
  ASSERT_FALSE(failed.has_value());
  EXPECT_EQ(failed.error().error, PressureError::kNotFinite);
  EXPECT_EQ(failed.error().cell_index.value, scene->PlaceOf({.x = 1, .y = 1, .z = 1}));
  EXPECT_EQ(failed.error().face_piece_index.value, grid::kNoIndex);
  EXPECT_EQ(ReadBuildNumber(*scene->held.buffers), 0U);
  // A piece that is not finite fails the build at that piece, whatever the places: the sums are checked after every
  // piece, and the keys say the same (every piece key is below every sum key).
  scene->PieceAt(not_finite) = {.open_area = 0.0, .solid_volume_rate = not_a_number, .pressure_distance = 0.0};
  failed = BuildPressureEquations(scene->inputs(), *scene->held.buffers);
  ASSERT_FALSE(failed.has_value());
  EXPECT_EQ(failed.error().error, PressureError::kNotFinite);
  EXPECT_EQ(failed.error().face_piece_index.value, not_finite.value);
  EXPECT_LT(
      ComputeBalanceFailureKey(not_finite.value),
      ComputeBalanceSumFailureKey(scene->PlaceOf({.x = 1, .y = 1, .z = 1}))
  );
  EXPECT_LT(ComputeBalanceFailureKey(1000000), ComputeBalanceSumFailureKey(0));
}

TEST(BuildPressureEquations, OwnWeight_AddsTheOwnTermThenTheConnectionsInOrder) {
  auto scene = BuildMixedSizeScene(RunOn::kCpu, {.x = 4, .y = 4, .z = 4}, 0.0);
  ASSERT_TRUE(scene.has_value());
  EquationScene& held = **scene;
  const grid::GridTables tables = held.test_grid.grid.tables(RunOn::kCpu);
  const std::uint32_t cell_place_count = tables.block_count * static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
  for (std::uint32_t place = 0; place < cell_place_count; ++place) {
    held.arrays.bulk_stiffness.data()[place] = 1e6 + static_cast<double>(place);  // Pa: every cell can be squeezed.
  }
  const auto built = BuildPressureEquations(held.inputs(), *held.held.buffers);
  ASSERT_TRUE(built.has_value());
  const PressureArrays& arrays = ToPressureArrays(*held.held.buffers);
  std::vector<double> expected_weight(built->equation_count, 0.0);
  std::vector<double> expected_imbalance(built->equation_count, 0.0);
  for (std::uint32_t equation = 0; equation < built->equation_count; ++equation) {
    const CellEquation& cell = arrays.cell_equations.data()[equation];
    expected_weight[equation] =
        cell.filled_volume / (held.arrays.bulk_stiffness.data()[cell.cell_index.value] * kEquationStepDuration);
    EXPECT_EQ(cell.squeeze_allowance, expected_weight[equation]);
  }
  // Every face piece, in ascending order, adds its flow to the equation at each end; only a connection adds its
  // flow_per_pressure to the own weight.
  const std::uint32_t face_place_count = tables.block_count * static_cast<std::uint32_t>(grid::kFacePlacesPerBlock);
  for (std::uint32_t face_place = 0; face_place < face_place_count; ++face_place) {
    if (tables.face_piece_kinds[face_place] == grid::FacePieceKind::kNotAPiece) {
      continue;
    }
    const grid::FacePlaceIndex face = {.value = face_place};
    const std::uint32_t cell_low = grid::FindCellLow(tables, face).value;
    const std::uint32_t cell_high = grid::FindCellHigh(tables, face).value;
    const std::uint32_t equation_low =
        cell_low == grid::kNoIndex ? kNoEquation : arrays.equation_of_cell.data()[cell_low];
    const std::uint32_t equation_high =
        cell_high == grid::kNoIndex ? kNoEquation : arrays.equation_of_cell.data()[cell_high];
    const FacePieceGeometry piece = held.geometry.face_pieces->data()[face_place];
    const double flow =
        (piece.open_area * held.arrays.velocity_before_pressure.data()[face_place]) + piece.solid_volume_rate;
    const CellConnection* connection = FindConnection(*held.held.buffers, built->connection_count, face);
    if (equation_low != kNoEquation) {
      expected_imbalance[equation_low] -= flow;
      if (connection != nullptr) {
        expected_weight[equation_low] += connection->flow_per_pressure;
      }
    }
    if (equation_high != kNoEquation) {
      expected_imbalance[equation_high] += flow;
      if (connection != nullptr) {
        expected_weight[equation_high] += connection->flow_per_pressure;
      }
    }
  }
  for (std::uint32_t equation = 0; equation < built->equation_count; ++equation) {
    EXPECT_EQ(arrays.cell_equations.data()[equation].own_weight, expected_weight[equation]);
    EXPECT_EQ(arrays.cell_equations.data()[equation].flow_imbalance_before_pressure, expected_imbalance[equation]);
  }
}

TEST(BuildPressureEquations, InfiniteStiffness_SameFieldsAsCannotBeSqueezed) {
  TwoCellScene two = BuildTwoCellScene();
  ASSERT_NE(two.scene, nullptr);
  HandScene& scene = *two.scene;
  scene.arrays.bulk_stiffness.data()[two.lower_place] = std::numeric_limits<double>::infinity();
  scene.arrays.bulk_stiffness.data()[two.upper_place] = std::numeric_limits<double>::infinity();
  const auto first = BuildPressureEquations(scene.inputs(), *scene.held.buffers);
  ASSERT_TRUE(first.has_value());
  const PressureArrays& arrays = ToPressureArrays(*scene.held.buffers);
  std::array<CellEquation, 2> first_equations = {arrays.cell_equations.data()[0], arrays.cell_equations.data()[1]};
  EXPECT_EQ(first_equations[0].squeeze_allowance, 0.0);
  EXPECT_EQ(first_equations[1].squeeze_allowance, 0.0);
  // Without squeeze the own weight is exactly the connections' flow_per_pressure, added in order.
  const CellConnection& inner = arrays.connections.data()[0];
  const CellConnection& outer = arrays.connections.data()[1];
  EXPECT_EQ(first_equations[0].own_weight, 0.0 + inner.flow_per_pressure);
  EXPECT_EQ(first_equations[1].own_weight, (0.0 + inner.flow_per_pressure) + outer.flow_per_pressure);
  // The same fields as an equation written by hand for a cell that cannot be squeezed: no velocity, nothing carried.
  const CellEquation hand_lower = {
      .cell_index = {.value = two.lower_place},
      .filled_volume = kCellVolume,
      .own_weight = 0.0 + inner.flow_per_pressure,
  };
  const CellEquation hand_upper = {
      .cell_index = {.value = two.upper_place},
      .filled_volume = kCellVolume,
      .own_weight = (0.0 + inner.flow_per_pressure) + outer.flow_per_pressure,
  };
  EXPECT_EQ(ToFieldWords(first_equations[0]), ToFieldWords(hand_lower));
  EXPECT_EQ(ToFieldWords(first_equations[1]), ToFieldWords(hand_upper));
  const std::array<CellConnection, 2> first_connections = {inner, outer};
  // A huge finite stiffness is a different input: it gives a squeeze allowance above 0.
  scene.arrays.bulk_stiffness.data()[two.lower_place] = 1e300;
  const auto squeezed = BuildPressureEquations(scene.inputs(), *scene.held.buffers);
  ASSERT_TRUE(squeezed.has_value());
  EXPECT_GT(arrays.cell_equations.data()[0].squeeze_allowance, 0.0);
  // Back to +infinity: the same bytes as the first build.
  scene.arrays.bulk_stiffness.data()[two.lower_place] = std::numeric_limits<double>::infinity();
  const auto again = BuildPressureEquations(scene.inputs(), *scene.held.buffers);
  ASSERT_TRUE(again.has_value());
  const std::array<CellEquation, 2> again_equations = {
      arrays.cell_equations.data()[0],
      arrays.cell_equations.data()[1],
  };
  EXPECT_EQ(ToFieldWords(first_equations[0]), ToFieldWords(again_equations[0]));
  EXPECT_EQ(ToFieldWords(first_equations[1]), ToFieldWords(again_equations[1]));
  EXPECT_EQ(ToFieldWords(first_connections[0]), ToFieldWords(arrays.connections.data()[0]));
  EXPECT_EQ(ToFieldWords(first_connections[1]), ToFieldWords(arrays.connections.data()[1]));
}

TEST(BuildPressureEquations, BulkStiffnessNotPositive_IsPressureLawOutOfRange) {
  for (const double bad_stiffness : {0.0, -1.0e6, std::numeric_limits<double>::quiet_NaN()}) {
    TwoCellScene two = BuildTwoCellScene();
    ASSERT_NE(two.scene, nullptr);
    HandScene& scene = *two.scene;
    // The air cell's value is never read.
    scene.arrays.bulk_stiffness.data()[scene.PlaceOf({.x = 0, .y = 0, .z = 2})] = bad_stiffness;
    ASSERT_TRUE(BuildPressureEquations(scene.inputs(), *scene.held.buffers).has_value());
    scene.arrays.bulk_stiffness.data()[two.upper_place] = bad_stiffness;
    const auto built = BuildPressureEquations(scene.inputs(), *scene.held.buffers);
    ASSERT_FALSE(built.has_value());
    EXPECT_EQ(built.error().error, PressureError::kPressureLawOutOfRange);
    EXPECT_EQ(built.error().cell_index.value, two.upper_place);
    if (bad_stiffness == bad_stiffness) {
      EXPECT_EQ(built.error().magnitude, bad_stiffness);
    }
    EXPECT_EQ(ReadBuildNumber(*scene.held.buffers), 0U);
  }
  TwoCellScene gas = BuildTwoCellScene();
  ASSERT_NE(gas.scene, nullptr);
  gas.scene->CellAt({.x = 0, .y = 0, .z = 1}).content = CellContent::kGas;
  gas.scene->arrays.bulk_stiffness.data()[gas.upper_place] = 0.0;
  const auto built = BuildPressureEquations(gas.scene->inputs(), *gas.scene->held.buffers);
  ASSERT_FALSE(built.has_value());
  EXPECT_EQ(built.error().error, PressureError::kPressureLawOutOfRange);
  EXPECT_EQ(built.error().cell_index.value, gas.upper_place);
  EXPECT_EQ(built.error().magnitude, 0.0);
  EXPECT_EQ(ReadBuildNumber(*gas.scene->held.buffers), 0U);
}

TEST(BuildPressureEquations, NullBulkStiffness_IsBadInput) {
  TwoCellScene two = BuildTwoCellScene();
  ASSERT_NE(two.scene, nullptr);
  EquationInputs inputs = two.scene->inputs();
  inputs.bulk_stiffness = nullptr;
  const auto built = BuildPressureEquations(inputs, *two.scene->held.buffers);
  ASSERT_FALSE(built.has_value());
  EXPECT_EQ(built.error().error, PressureError::kBadInput);
}

// A hand scene of two liquid cells with no connection between them, one free solid and two pushes.
struct SolidScene {
  std::unique_ptr<HandScene> scene;
  std::vector<std::uint32_t> places;  // The cell place of equation 0 and 1.
};

SolidScene BuildSolidScene() {
  SolidScene result;
  result.scene = BuildHandScene();
  if (result.scene == nullptr) {
    return result;
  }
  HandScene& scene = *result.scene;
  scene.MakeLiquid({.x = 0, .y = 0, .z = 0});
  scene.MakeLiquid({.x = 3, .y = 3, .z = 3});
  result.places = {scene.PlaceOf({.x = 0, .y = 0, .z = 0}), scene.PlaceOf({.x = 3, .y = 3, .z = 3})};
  scene.arrays.free_solids = {BuildPlainSolid()};
  const FreeSolidPush first_push = {
      .solid_index = 0,
      .equation_index = 0,
      .force_per_pressure = {.x = 1.0, .y = 0.0, .z = 0.0},
      .torque_per_pressure = {.x = 0.0, .y = 0.0, .z = 0.5},
  };
  const FreeSolidPush second_push = {
      .solid_index = 0,
      .equation_index = 1,
      .force_per_pressure = {.x = 2.0, .y = 0.0, .z = 0.0},
      .torque_per_pressure = {.x = 0.0, .y = 0.0, .z = 0.0},
  };
  scene.arrays.free_solid_pushes = {first_push, second_push};
  return result;
}

// The buffers' push limit (BufferSizes::max_free_solid_pushes) is the longest list of pushes a build takes, and 0 takes
// none. The scene lists two pushes; its buffers were built for 64, so the test lowers the limit the buffers keep.
TEST(BuildPressureEquations, MorePushesThanTheLimit_IsBadInputWithTheCount) {
  for (const std::uint32_t limit : {0U, 1U}) {
    SolidScene solid = BuildSolidScene();
    ASSERT_NE(solid.scene, nullptr);
    HandScene& scene = *solid.scene;
    ToPressureArrays(*scene.held.buffers).max_free_solid_pushes = limit;
    const auto built = BuildPressureEquations(scene.inputs(), *scene.held.buffers);
    ASSERT_FALSE(built.has_value()) << limit;
    EXPECT_EQ(built.error().error, PressureError::kBadInput) << limit;
    EXPECT_EQ(built.error().magnitude, 2.0) << limit;
    EXPECT_EQ(ReadBuildNumber(*scene.held.buffers), 0U) << limit;
  }
  SolidScene fits = BuildSolidScene();
  ASSERT_NE(fits.scene, nullptr);
  ToPressureArrays(*fits.scene->held.buffers).max_free_solid_pushes = 2;
  EXPECT_TRUE(BuildPressureEquations(fits.scene->inputs(), *fits.scene->held.buffers).has_value());
}

TEST(BuildPressureEquations, FreeSolid_StoresGOnceAndGivesTheProductTheInertiaTerm) {
  SolidScene solid = BuildSolidScene();
  ASSERT_NE(solid.scene, nullptr);
  HandScene& scene = *solid.scene;
  const auto built = BuildPressureEquations(scene.inputs(), *scene.held.buffers);
  ASSERT_TRUE(built.has_value());
  ASSERT_EQ(built->equation_count, 2U);
  const PressureArrays& arrays = ToPressureArrays(*scene.held.buffers);
  GuidedInverseMass expected{};
  ASSERT_EQ(ComputeGuidedInverseMass(scene.arrays.free_solids[0], expected), PressureError::kNone);
  for (std::size_t row = 0; row < 6; ++row) {
    for (std::size_t column = 0; column < 6; ++column) {
      EXPECT_EQ(arrays.guided_inverse_masses.data()[0].values[row][column], expected.values[row][column]);
    }
  }
  EXPECT_EQ(built->arrays->free_solid_count, 1U);
  EXPECT_EQ(built->arrays->guided_inverse_masses, arrays.guided_inverse_masses.data());

  // p = {10, 20} Pa: F = {1 x 10 + 2 x 20, 0, 0} = {50, 0, 0} N and T = {0, 0, 0.5 x 10} = {0, 0, 5} N m. G P gives the
  // velocity per second {25, 0, 0} m/s2 and {0, 0, 10} rad/s2. Row 0: dt (1 x 25 + 0.5 x 10) = 0.03 m3/s; row 1:
  // dt (2 x 25) = 0.05 m3/s.
  const std::array<double, 2> pressures = {10.0, 20.0};
  const auto pushes = std::span<const FreeSolidPush>(scene.arrays.free_solid_pushes);
  FreeSolidPushSum sums[1] = {};  // NOLINT(modernize-avoid-c-arrays): the steps take a pointer.
  ComputeFreeSolidPushSums(pushes.data(), 2, 1, pressures.data(), sums);
  EXPECT_EQ(sums[0].force.x, 50.0);
  EXPECT_EQ(sums[0].force.y, 0.0);
  EXPECT_EQ(sums[0].torque.z, 5.0);
  const double term_0 =
      ComputeFreeSolidTermOfRow(pushes.data(), 2, arrays.guided_inverse_masses.data(), sums, built->step_duration, 0);
  const double term_1 =
      ComputeFreeSolidTermOfRow(pushes.data(), 2, arrays.guided_inverse_masses.data(), sums, built->step_duration, 1);
  EXPECT_NEAR(term_0, 0.03, 0.03 * kTolerance);
  EXPECT_NEAR(term_1, 0.05, 0.05 * kTolerance);
  // The equations have no squeeze and no connection: the product is the solid's term alone.
  EXPECT_EQ(ComputeRowOfProduct(*built->arrays, 0, pressures.data(), term_0), term_0);
  EXPECT_EQ(ComputeRowOfProduct(*built->arrays, 1, pressures.data(), term_1), term_1);
}

TEST(BuildPressureEquations, ProductAndRightHandSide_FollowTheDesignTerms) {
  TwoCellScene two = BuildTwoCellScene();
  ASSERT_NE(two.scene, nullptr);
  HandScene& scene = *two.scene;
  // The piece between the cells is a boundary of two liquids (low_share 0.5): jump = - 0.03 x 2 = -0.06 Pa. The piece
  // to the air has a reference pressure sigma_with_air x curvature of the upper cell = 0.03 x 2 = 0.06 Pa.
  scene.CellAt({.x = 0, .y = 0, .z = 1}).surface_curvature = 2.0;
  scene.arrays.surface_tension_with_air = 0.03;
  const MaterialBoundary boundary = {
      .face_piece_index = two.between_liquids,
      .low_share = 0.5,
      .surface_tension = 0.03,
      .surface_curvature = 2.0,
  };
  scene.arrays.material_boundaries = {boundary};
  scene.arrays.bulk_stiffness.data()[two.lower_place] = 1e6;
  scene.arrays.carried_pressure.data()[two.lower_place] = 40.0;
  scene.arrays.added_volume_rate.data()[two.upper_place] = 2e-7;
  scene.arrays.velocity_before_pressure.data()[two.between_liquids.value] = -0.25;
  const auto built = BuildPressureEquations(scene.inputs(), *scene.held.buffers);
  ASSERT_TRUE(built.has_value());
  const PressureArrays& arrays = ToPressureArrays(*scene.held.buffers);
  const CellEquation& lower = arrays.cell_equations.data()[0];
  const CellEquation& upper = arrays.cell_equations.data()[1];
  const double between_weight = 5e-8;  // m3/(Pa s)
  const double air_weight = 1e-7;  // m3/(Pa s)
  const double jump = -0.06;  // Pa
  const double reference = 0.06;  // Pa

  // rhs = added + imbalance + squeeze carried - s weight jump + weight reference (air end).
  const double lower_rhs = 0.0 + lower.flow_imbalance_before_pressure + (1.25e-7 * 40.0) - (between_weight * jump);
  const double upper_rhs =
      2e-7 + upper.flow_imbalance_before_pressure + 0.0 + (between_weight * jump) + (air_weight * reference);
  EXPECT_NEAR(ComputeRightHandSideOfRow(*built->arrays, 0), lower_rhs, 1e-12 * std::abs(lower_rhs) + 1e-20);
  EXPECT_NEAR(ComputeRightHandSideOfRow(*built->arrays, 1), upper_rhs, 1e-12 * std::abs(upper_rhs) + 1e-20);

  // The product treats the air end as 0 Pa: its reference is in the right-hand side. p = {3, 5} Pa.
  const std::array<double, 2> pressures = {3.0, 5.0};
  const double lower_row = (1.25e-7 * 3.0) + (between_weight * (3.0 - 5.0));
  const double upper_row = (0.0 * 5.0) + (between_weight * (5.0 - 3.0)) + (air_weight * 5.0);
  EXPECT_NEAR(ComputeRowOfProduct(*built->arrays, 0, pressures.data(), 0.0), lower_row, 1e-12 * 1e-6);
  EXPECT_NEAR(ComputeRowOfProduct(*built->arrays, 1, pressures.data(), 0.0), upper_row, 1e-12 * 1e-6);
  // The free-solid term is added last.
  EXPECT_NEAR(ComputeRowOfProduct(*built->arrays, 0, pressures.data(), 0.5), lower_row + 0.5, 1e-12);
}

TEST(BuildPressureEquations, FreeSolidsMismatch_IsBadInput) {
  const auto expect_bad_input = [](auto change, PressureError expected_error, double expected_item) {
    SolidScene solid = BuildSolidScene();
    ASSERT_NE(solid.scene, nullptr);
    HandScene& scene = *solid.scene;
    EquationInputs inputs = scene.inputs();
    change(scene.arrays, inputs);
    inputs.free_solids = std::span<const FreeSolidInertia>(scene.arrays.free_solids);
    inputs.free_solid_pushes = std::span<const FreeSolidPush>(scene.arrays.free_solid_pushes);
    const auto built = BuildPressureEquations(inputs, *scene.held.buffers);
    ASSERT_FALSE(built.has_value());
    EXPECT_EQ(built.error().error, expected_error);
    EXPECT_EQ(built.error().magnitude, expected_item);
    EXPECT_EQ(ReadBuildNumber(*scene.held.buffers), 0U);
    // The same inputs, repaired, build again.
    SolidScene repaired = BuildSolidScene();
    ASSERT_NE(repaired.scene, nullptr);
    EXPECT_TRUE(BuildPressureEquations(repaired.scene->inputs(), *repaired.scene->held.buffers).has_value());
  };
  // An index past the list of free solids: the push 1.
  expect_bad_input(
      [](EquationSceneArrays& arrays, EquationInputs&) {
        arrays.free_solid_pushes[1].solid_index = 1;
      },
      PressureError::kBadInput,
      1.0
  );
  // An equation index past the equation count (2): the push 0.
  expect_bad_input(
      [](EquationSceneArrays& arrays, EquationInputs&) {
        arrays.free_solid_pushes[0].equation_index = 2;
      },
      PressureError::kBadInput,
      0.0
  );
  // Mass 0: the solid 0.
  expect_bad_input(
      [](EquationSceneArrays& arrays, EquationInputs&) {
        arrays.free_solids[0].mass = 0.0;
      },
      PressureError::kBadInput,
      0.0
  );
  // Pushes not sorted by equation index: the push 1.
  expect_bad_input(
      [](EquationSceneArrays& arrays, EquationInputs&) {
        std::swap(arrays.free_solid_pushes[0], arrays.free_solid_pushes[1]);
      },
      PressureError::kBadInput,
      1.0
  );
  // A force that is not finite: the push 1.
  expect_bad_input(
      [](EquationSceneArrays& arrays, EquationInputs&) {
        arrays.free_solid_pushes[1].force_per_pressure.y = std::numeric_limits<double>::infinity();
      },
      PressureError::kNotFinite,
      1.0
  );
  // A torque that is not finite: the push 0.
  expect_bad_input(
      [](EquationSceneArrays& arrays, EquationInputs&) {
        arrays.free_solid_pushes[0].torque_per_pressure.z = std::numeric_limits<double>::quiet_NaN();
      },
      PressureError::kNotFinite,
      0.0
  );
  // Motion before pressure of size 5, neither 0 nor 6 per solid.
  const std::array<double, 5> five_values = {0.0, 0.0, 0.0, 0.0, 0.0};
  expect_bad_input(
      [&five_values](EquationSceneArrays&, EquationInputs& inputs) {
        inputs.free_solid_motion_before_pressure = std::span<const double>(five_values);
      },
      PressureError::kBadInput,
      5.0
  );
  // More free solids than the buffers hold (3).
  expect_bad_input(
      [](EquationSceneArrays& arrays, EquationInputs&) {
        arrays.free_solids = {BuildPlainSolid(), BuildPlainSolid(), BuildPlainSolid(), BuildPlainSolid()};
      },
      PressureError::kBadInput,
      4.0
  );
}

TEST(BuildPressureEquations, MotionBeforePressure_OfSizeZeroOrSixPerSolid_IsAccepted) {
  SolidScene solid = BuildSolidScene();
  ASSERT_NE(solid.scene, nullptr);
  const std::array<double, 6> motion = {0.1, 0.0, 0.0, 0.0, 0.0, 0.2};
  EquationInputs inputs = solid.scene->inputs();
  EXPECT_TRUE(BuildPressureEquations(inputs, *solid.scene->held.buffers).has_value());
  inputs.free_solid_motion_before_pressure = std::span<const double>(motion);
  EXPECT_TRUE(BuildPressureEquations(inputs, *solid.scene->held.buffers).has_value());
}

TEST(BuildPressureEquations, SurfaceTensionTerms_CountTheConnectionsWithANonZeroTerm) {
  // One liquid cell over one air cell at sigma 0.5 N/m. A curved surface (curvature 1 1/m) gives the air end of the
  // one connection a term of 0.5 Pa; a flat surface (curvature 0) gives none, though sigma is above 0.
  const grid::CellCoord liquid_cell = {.x = 1, .y = 1, .z = 1};
  const grid::CellCoord air_cell = {.x = 1, .y = 1, .z = 0};
  for (const double curvature : {0.0, 1.0}) {
    std::unique_ptr<HandScene> scene = BuildHandScene();
    ASSERT_NE(scene, nullptr);
    scene->MakeLiquid(liquid_cell, curvature);
    scene->MakeAir(air_cell);
    const grid::FacePlaceIndex face = scene->FindFaceBetween(air_cell, liquid_cell);
    ASSERT_NE(face.value, grid::kNoIndex);
    scene->OpenPiece(face, kCellWidth / 2);
    scene->arrays.surface_tension_with_air = 0.5;
    const auto built = BuildPressureEquations(scene->inputs(), *scene->held.buffers);
    ASSERT_TRUE(built.has_value());
    ASSERT_EQ(built->connection_count, 1U);
    EXPECT_EQ(built->arrays->surface_tension_term_count, curvature > 0.0 ? 1U : 0U) << curvature;
  }
}

// One liquid cell {1, 1, 1} of curvature `liquid_curvature` under one air cell {1, 1, 2} of curvature `air_curvature`,
// one open piece between them of liquid share `liquid_share`, sigma_with_air 0.03 N/m. The built connection's reference
// pressure, Pa, or the failure.
struct CrossingScene {
  std::unique_ptr<HandScene> scene;
  grid::FacePlaceIndex face{grid::kNoIndex};
};

// The curvatures (1/m) of the two cells of a CrossingScene, whether the air cell has one, the liquid share (no unit) of
// its piece (the raised one the pressure distance uses), and the share before it is raised, which the two cells'
// distances to the surface give: the liquid centre at -unraised_share x w and the air centre at (1 - unraised_share) x
// w.
struct CrossingValues {
  double liquid_curvature = 0;
  double air_curvature = 0;
  double liquid_share = 0;
  double unraised_share = 0.5;
  bool has_air_curvature = true;
};

CrossingScene BuildCrossingScene(const CrossingValues& values) {
  CrossingScene crossing;
  crossing.scene = BuildHandScene();
  EXPECT_NE(crossing.scene, nullptr);
  if (crossing.scene == nullptr) {
    return crossing;
  }
  const grid::CellCoord liquid_cell = {.x = 1, .y = 1, .z = 1};
  const grid::CellCoord air_cell = {.x = 1, .y = 1, .z = 2};
  crossing.scene->MakeLiquid(liquid_cell, values.liquid_curvature);
  crossing.scene->MakeAir(air_cell);
  crossing.scene->CellAt(air_cell).surface_curvature = values.air_curvature;
  crossing.scene->CellAt(air_cell).has_surface_curvature = values.has_air_curvature;
  crossing.scene->CellAt(liquid_cell).distance_to_surface = -values.unraised_share * kCellWidth;
  crossing.scene->CellAt(air_cell).distance_to_surface = (1.0 - values.unraised_share) * kCellWidth;
  crossing.face = crossing.scene->FindFaceBetween(liquid_cell, air_cell);
  crossing.scene->OpenPiece(crossing.face, kCellWidth / 2);
  crossing.scene->PieceAt(crossing.face).liquid_share = values.liquid_share;
  crossing.scene->arrays.surface_tension_with_air = 0.03;
  return crossing;
}

TEST(BuildPressureEquations, AirEnd_ReferencePressureTakesTheCurvatureAtTheCrossing) {
  // The liquid cell's curvature is 2 1/m and the air cell's 4 1/m. At liquid share 0.25 the crossing lies a quarter of
  // the way from the liquid centre to the air centre: (1 - 0.25) x 2 + 0.25 x 4 = 2.5 1/m, so 0.03 x 2.5 = 0.075 Pa.
  struct Case {
    double liquid_share;
    double expected_curvature;
  };
  for (const Case& shares : {
           Case{.liquid_share = 0.25, .expected_curvature = 2.5},
           Case{.liquid_share = 0.05, .expected_curvature = 2.1},  // The floor of the share: 0.95 x 2 + 0.05 x 4.
           Case{.liquid_share = 1.0, .expected_curvature = 4.0},  // The crossing at the air centre.
           Case{.liquid_share = 0.0, .expected_curvature = 2.0},  // The crossing at the liquid centre.
       }) {
    CrossingScene crossing = BuildCrossingScene({
        .liquid_curvature = 2.0,
        .air_curvature = 4.0,
        .liquid_share = shares.liquid_share,
        .unraised_share = shares.liquid_share,
    });
    ASSERT_NE(crossing.scene, nullptr);
    const auto built = BuildPressureEquations(crossing.scene->inputs(), *crossing.scene->held.buffers);
    ASSERT_TRUE(built.has_value()) << shares.liquid_share;
    ASSERT_EQ(built->connection_count, 1U);
    EXPECT_NEAR(
        ToPressureArrays(*crossing.scene->held.buffers).connections.data()[0].reference_pressure,
        0.03 * shares.expected_curvature,
        1e-15
    ) << shares.liquid_share;
    EXPECT_EQ(ToPressureArrays(*crossing.scene->held.buffers).connections.data()[0].pressure_jump, 0.0);
  }
}

TEST(BuildPressureEquations, AirEnd_ReferencePressureUsesTheShareBeforeItIsRaised) {
  // The piece's liquid share is raised to 0.05 for the pressure distance, but the crossing lies at 0.02 of the way from
  // the liquid centre (-0.02 w and 0.98 w): (1 - 0.02) x 2 + 0.02 x 4 = 2.04 1/m, 0.03 x 2.04 = 0.0612 Pa; the raised
  // share would give 2.1 1/m and 0.063 Pa.
  CrossingScene crossing = BuildCrossingScene({
      .liquid_curvature = 2.0,
      .air_curvature = 4.0,
      .liquid_share = 0.05,
      .unraised_share = 0.02,
  });
  ASSERT_NE(crossing.scene, nullptr);
  const auto built = BuildPressureEquations(crossing.scene->inputs(), *crossing.scene->held.buffers);
  ASSERT_TRUE(built.has_value());
  ASSERT_EQ(built->connection_count, 1U);
  EXPECT_NEAR(ToPressureArrays(*crossing.scene->held.buffers).connections.data()[0].reference_pressure, 0.0612, 1e-15);
}

TEST(BuildPressureEquations, AirEndWithNoCurvature_TakesTheLiquidCellsCurvature) {
  // An air cell with no curvature (has_surface_curvature false) takes the liquid cell's 2 1/m at any share, 0.03 x 2
  // Pa, whatever its surface_curvature holds.
  for (const double liquid_share : {0.05, 0.5, 1.0}) {
    for (const double stale_air_curvature : {0.0, 4.0}) {
      CrossingScene crossing = BuildCrossingScene({
          .liquid_curvature = 2.0,
          .air_curvature = stale_air_curvature,
          .liquid_share = liquid_share,
          .unraised_share = liquid_share,
          .has_air_curvature = false,
      });
      ASSERT_NE(crossing.scene, nullptr);
      const auto built = BuildPressureEquations(crossing.scene->inputs(), *crossing.scene->held.buffers);
      ASSERT_TRUE(built.has_value()) << liquid_share;
      EXPECT_NEAR(ToPressureArrays(*crossing.scene->held.buffers).connections.data()[0].reference_pressure, 0.06, 1e-15)
          << liquid_share;
    }
  }
}

TEST(BuildPressureEquations, AirEndWithACurvatureOfExactlyZero_IsInterpolated) {
  // A flat surface at the air cell is a curvature, not "none": at share 0.25 the crossing has 0.75 x 2 + 0.25 x 0 =
  // 1.5 1/m, 0.03 x 1.5 = 0.045 Pa, not the liquid cell's 2 1/m.
  CrossingScene crossing = BuildCrossingScene({
      .liquid_curvature = 2.0,
      .air_curvature = 0.0,
      .liquid_share = 0.25,
      .unraised_share = 0.25,
  });
  ASSERT_NE(crossing.scene, nullptr);
  const auto built = BuildPressureEquations(crossing.scene->inputs(), *crossing.scene->held.buffers);
  ASSERT_TRUE(built.has_value());
  EXPECT_NEAR(ToPressureArrays(*crossing.scene->held.buffers).connections.data()[0].reference_pressure, 0.045, 1e-15);
}

TEST(BuildPressureEquations, AirEndAtTheGridEdge_TakesTheLiquidCellsCurvature) {
  // The air beyond the grid's edge has no cell, so no curvature: the liquid cell's 2 1/m, whatever the liquid share.
  std::unique_ptr<HandScene> scene = BuildHandScene();
  ASSERT_NE(scene, nullptr);
  const grid::CellCoord liquid_cell = {.x = 2, .y = 2, .z = 3};
  scene->MakeLiquid(liquid_cell, 2.0);
  const grid::FacePlaceIndex face = scene->FindGridEdgeAbove(liquid_cell);
  ASSERT_NE(face.value, grid::kNoIndex);
  scene->OpenPiece(face, kCellWidth / 2);
  scene->PieceAt(face).liquid_share = 0.25;
  scene->arrays.surface_tension_with_air = 0.03;
  const auto built = BuildPressureEquations(scene->inputs(), *scene->held.buffers);
  ASSERT_TRUE(built.has_value());
  ASSERT_EQ(built->connection_count, 1U);
  EXPECT_NEAR(ToPressureArrays(*scene->held.buffers).connections.data()[0].reference_pressure, 0.06, 1e-15);
}

TEST(BuildPressureEquations, AirEndCurvatureNotFiniteOrShareOutOfRange_Fails) {
  CrossingScene not_finite = BuildCrossingScene(
      {.liquid_curvature = 2.0, .air_curvature = std::numeric_limits<double>::quiet_NaN(), .liquid_share = 0.5}
  );
  ASSERT_NE(not_finite.scene, nullptr);
  const auto not_finite_built = BuildPressureEquations(not_finite.scene->inputs(), *not_finite.scene->held.buffers);
  ASSERT_FALSE(not_finite_built.has_value());
  EXPECT_EQ(not_finite_built.error().error, PressureError::kNotFinite);
  EXPECT_EQ(not_finite_built.error().face_piece_index.value, not_finite.face.value);

  for (const double liquid_share : {-0.1, 1.5, std::numeric_limits<double>::quiet_NaN()}) {
    CrossingScene out_of_range =
        BuildCrossingScene({.liquid_curvature = 2.0, .air_curvature = 4.0, .liquid_share = liquid_share});
    ASSERT_NE(out_of_range.scene, nullptr);
    const auto built = BuildPressureEquations(out_of_range.scene->inputs(), *out_of_range.scene->held.buffers);
    ASSERT_FALSE(built.has_value());
    EXPECT_EQ(built.error().error, PressureError::kBadInput);
    EXPECT_EQ(built.error().face_piece_index.value, out_of_range.face.value);
  }
}

TEST(BuildPressureEquations, AirEndWithFlatLiquidAndCurvedAir_CountsAsASurfaceTensionTerm) {
  // The liquid cell's curvature is 0 and the air cell's 4 1/m: at liquid share 0.5 the crossing has 2 1/m, a term of
  // 0.06 Pa. With a flat air cell too there is none.
  CrossingScene curved_air = BuildCrossingScene({.liquid_curvature = 0.0, .air_curvature = 4.0, .liquid_share = 0.5});
  ASSERT_NE(curved_air.scene, nullptr);
  const auto curved_built = BuildPressureEquations(curved_air.scene->inputs(), *curved_air.scene->held.buffers);
  ASSERT_TRUE(curved_built.has_value());
  EXPECT_EQ(curved_built->arrays->surface_tension_term_count, 1U);
  CrossingScene flat = BuildCrossingScene({.liquid_curvature = 0.0, .air_curvature = 0.0, .liquid_share = 0.5});
  ASSERT_NE(flat.scene, nullptr);
  const auto flat_built = BuildPressureEquations(flat.scene->inputs(), *flat.scene->held.buffers);
  ASSERT_TRUE(flat_built.has_value());
  EXPECT_EQ(flat_built->arrays->surface_tension_term_count, 0U);
}

TEST(BuildPressureEquations, MaterialBoundaryJump_CountsAsASurfaceTensionTerm) {
  std::unique_ptr<HandScene> scene = BuildHandScene();
  ASSERT_NE(scene, nullptr);
  const grid::CellCoord low_cell = {.x = 1, .y = 1, .z = 1};
  const grid::CellCoord high_cell = {.x = 1, .y = 1, .z = 2};
  scene->MakeLiquid(low_cell);
  scene->MakeLiquid(high_cell);
  const grid::FacePlaceIndex face = scene->FindFaceBetween(low_cell, high_cell);
  scene->OpenPiece(face);
  const auto without_boundary = BuildPressureEquations(scene->inputs(), *scene->held.buffers);
  ASSERT_TRUE(without_boundary.has_value());
  EXPECT_EQ(without_boundary->arrays->surface_tension_term_count, 0U);

  scene->arrays.material_boundaries.push_back(
      {.face_piece_index = face, .low_share = 0.3, .surface_tension = 0.03, .surface_curvature = 2.0}
  );
  const auto with_boundary = BuildPressureEquations(scene->inputs(), *scene->held.buffers);
  ASSERT_TRUE(with_boundary.has_value());
  EXPECT_EQ(with_boundary->arrays->surface_tension_term_count, 1U);

  // A boundary of curvature 0 has a jump of 0: no term.
  scene->arrays.material_boundaries.back().surface_curvature = 0.0;
  const auto flat_boundary = BuildPressureEquations(scene->inputs(), *scene->held.buffers);
  ASSERT_TRUE(flat_boundary.has_value());
  EXPECT_EQ(flat_boundary->arrays->surface_tension_term_count, 0U);
}

TEST(PressureEquationsSteps, FailureKeysOfTheLaterPasses_NameThePassAndTheItem) {
  EXPECT_EQ(kPassBalances, 3U);
  EXPECT_EQ(kPassMaterialFaces, 4U);
  EXPECT_EQ(kPassBalanceSums, 5U);
  EXPECT_EQ(kPassFreeSolids, 6U);
  EXPECT_EQ(kPassPushes, 7U);
  EXPECT_EQ(ComputeBalanceFailureKey(7), ToPressureFailureKey(kPassBalances, 7, 0, 1));
  EXPECT_EQ(ComputeBalanceSumFailureKey(7), ToPressureFailureKey(kPassBalanceSums, 7, 0, 1));
  EXPECT_EQ(ComputeFreeSolidFailureKey(1), ToPressureFailureKey(kPassFreeSolids, 1, 0, 1));
  EXPECT_EQ(ComputePushFailureKey(2), ToPressureFailureKey(kPassPushes, 2, 0, 1));
  EXPECT_LT(ComputeConnectionFailureKey(1000), ComputeBalanceFailureKey(0));
  EXPECT_LT(ComputeBalanceFailureKey(1000), ComputeBalanceSumFailureKey(0));
  EXPECT_LT(ComputeBalanceSumFailureKey(1000), ComputeFreeSolidFailureKey(0));
  EXPECT_LT(ComputeFreeSolidFailureKey(1000), ComputePushFailureKey(0));
  EXPECT_EQ(ToFreeSolidItemFailure(PressureError::kBadInput, 3).magnitude, 3.0);
  EXPECT_EQ(ToPushItemFailure(PressureError::kNotFinite, 4).magnitude, 4.0);
  EXPECT_EQ(ToPushItemFailure(PressureError::kNotFinite, 4).error, PressureError::kNotFinite);
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::pressure
