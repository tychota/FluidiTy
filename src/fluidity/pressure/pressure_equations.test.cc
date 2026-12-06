#include "fluidity/pressure/pressure_equations.h"

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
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
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/pressure/air_pockets.h"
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
  EXPECT_TRUE(built->blobs.empty());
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
  // The cell without particles at {1,0,0} (place 1). Its neighbours: {0,0,0} (place 0, density 100) across a closed
  // piece, {2,0,0} (place 2, density 900) and {1,1,0} (place 5, density 700) across open pieces. The closed piece
  // does not count, so the lowest open neighbour is {2,0,0}: 900 kg/m3.
  const grid::CellCoord empty_cell = {.x = 1, .y = 0, .z = 0};
  const grid::CellCoord closed_neighbour = {.x = 0, .y = 0, .z = 0};
  const grid::CellCoord lower_neighbour = {.x = 2, .y = 0, .z = 0};
  const grid::CellCoord upper_neighbour = {.x = 1, .y = 1, .z = 0};
  for (const grid::CellCoord coord : {empty_cell, closed_neighbour, lower_neighbour, upper_neighbour}) {
    scene->MakeLiquid(coord);
  }
  scene->SetDensity(empty_cell, 0.0);
  scene->SetDensity(closed_neighbour, 100.0);
  scene->SetDensity(lower_neighbour, 900.0);
  scene->SetDensity(upper_neighbour, 700.0);
  const grid::FacePlaceIndex to_lower = scene->FindFaceBetween(empty_cell, lower_neighbour);
  const grid::FacePlaceIndex to_upper = scene->FindFaceBetween(empty_cell, upper_neighbour);
  scene->OpenPiece(to_lower);
  scene->OpenPiece(to_upper);
  const auto built = BuildPressureEquations(scene->inputs(), *scene->held.buffers);
  ASSERT_TRUE(built.has_value());
  ASSERT_EQ(built->connection_count, 2U);
  // Both ends of the first connection have 900 kg/m3; the second joins 900 and 700: 800.
  EXPECT_NEAR(FindConnection(*scene->held.buffers, 2, to_lower)->face_density, 900.0, 900.0 * kTolerance);
  EXPECT_NEAR(FindConnection(*scene->held.buffers, 2, to_upper)->face_density, 800.0, 800.0 * kTolerance);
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

TEST(BuildPressureEquations, UnsupportedGasGroupInputs_AreBadInput) {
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

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::pressure
