// The sealed gas blobs of the pressure equations: the air-end precedence, the elimination of a blob into the operator
// and the right side of a cell, the classes of the liquid blobs it joins, the checks of the lists and the ladder's
// reading of a blob connection. Unit tests of BuildPressureEquations (sealed gas part); the box scenes are written by
// hand.

#include "fluidity/pressure/pressure_equations.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <vector>

#include "fluidity/base/axis.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/pressure/air_pockets.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations_steps.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_ladder.h"
#include "fluidity/pressure/pressure_ladder_steps.h"
#include "fluidity/pressure/testing/box_scenes.h"
#include "fluidity/pressure/testing/held_values.h"

namespace fluidity::pressure {
namespace {

// clang-tidy: a test expands one branch for each EXPECT_ macro, so a loop of checks counts as complex.
// NOLINTBEGIN(readability-function-cognitive-complexity)

constexpr std::uint32_t kMaxBlobs = 4;
constexpr double kGasVolume = 0.001;  // m3.
constexpr double kBackgroundPressure = 101325.0;  // Pa absolute.
constexpr double kHeatRatio = 1.4;
constexpr double kDensity = 1000.0;  // kg/m3, the density of every cell of the box scenes.

// A box scene with the arrays of the gas group beside it: the blob of each air cell, the gas pressure above the
// background of each cell, and the list of blobs.
struct GasScene {
  std::unique_ptr<BoxScene> scene;
  std::unique_ptr<HeldCellValues<std::uint32_t>> blob_of_cell;
  std::unique_ptr<HeldCellValues<double>> gas_background;
  std::vector<SealedGasBlob> blobs;

  [[nodiscard]] EquationInputs inputs() const {
    EquationInputs built = scene->inputs();
    built.sealed_gas_blobs = std::span<const SealedGasBlob>(blobs);
    built.sealed_gas_blob_of_cell = &blob_of_cell->values;
    built.gas_pressure_above_background = &gas_background->values;
    return built;
  }

  // Puts the air cell at `coord` in blob `blob`, with `background` Pa above the background pressure.
  // clang-tidy: the blob index and the pressure are two different quantities, in that order.
  // NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
  void PutAirCellInBlob(grid::CellCoord coord, std::uint32_t blob, double background = 0.0) const {
    const std::uint32_t place = scene->PlaceOf(coord);
    blob_of_cell->values.data()[place] = blob;
    gas_background->values.data()[place] = background;
  }
};

// Builds the scene of `cell_count` cells of `cell_width` m, with room for kMaxBlobs blobs and no blob listed yet.
std::unique_ptr<GasScene> BuildGasScene(grid::CellCoord cell_count, double cell_width = kBoxCellWidth) {
  auto gas_scene = std::make_unique<GasScene>();
  gas_scene->scene = BuildBoxScene(cell_count, BoxBuffers::kBuild, 0, kMaxBlobs, cell_width);
  if (gas_scene->scene == nullptr) {
    return nullptr;
  }
  gas_scene->blob_of_cell = BuildHeldCellValuesOnHeap<std::uint32_t>(gas_scene->scene->test_grid.grid, kNoBlob);
  gas_scene->gas_background = BuildHeldCellValuesOnHeap<double>(gas_scene->scene->test_grid.grid, 0.0);
  if (gas_scene->blob_of_cell == nullptr || gas_scene->gas_background == nullptr) {
    return nullptr;
  }
  return gas_scene;
}

SealedGasBlob BuildBlob(grid::CellCoord first_cell, const BoxScene& scene, double gas_volume = kGasVolume) {
  return {
      .first_cell_index = {.value = scene.PlaceOf(first_cell)},
      .gas_volume = gas_volume,
      .background_pressure = kBackgroundPressure,
      .heat_ratio = kHeatRatio,
      .pressure_above_atmosphere = 0.0,
      .heat_volume_rate = 0.0,
      .boundary_volume_rate = 0.0,
  };
}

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

std::uint64_t ReadBuildNumber(const PressureBuffers& buffers) {
  return ToPressureArrays(buffers).equations_build_number;
}

// The squeeze allowance of a blob of the scenes, in m3/(Pa s): gas_volume / (heat_ratio background_pressure step).
double ComputeAllowanceOfBlob(double gas_volume) {
  return gas_volume / (kHeatRatio * kBackgroundPressure * kBoxStepDuration);
}

// The flow per pressure of a piece between a liquid cell and an air cell of the box scenes, in m3/(Pa s): the liquid's
// density alone over the half width.
double ComputeWeightOfAirPiece(double cell_width) {
  return cell_width * cell_width * (kBoxStepDuration / (kDensity * (cell_width / 2)));
}

// ---- Which pressure an air end sees ----

TEST(BuildPressureEquations, AirEndPrecedence_SealedBlobFirst) {
  std::unique_ptr<GasScene> gas = BuildGasScene({.x = 4, .y = 4, .z = 4});
  ASSERT_NE(gas, nullptr);
  BoxScene& scene = *gas->scene;
  // Four liquid cells with surface curvature 1, 2, 3 and 4 1/m and sigma 0.5 N/m, so surface tension adds 0.5, 1, 1.5
  // and 2 Pa. The air above A is in sealed gas blob 0 (7 Pa above its background), holds tracked gas at 300 Pa and is
  // in a pocket of 200 Pa: the blob wins. The air above B holds gas at 300 Pa and is in the pocket; the air above C is
  // in the pocket only; D has the grid's edge above it.
  const grid::CellCoord cell_a = {.x = 0, .y = 0, .z = 0};
  const grid::CellCoord cell_b = {.x = 2, .y = 0, .z = 0};
  const grid::CellCoord cell_c = {.x = 0, .y = 2, .z = 0};
  const grid::CellCoord cell_d = {.x = 2, .y = 2, .z = 3};
  const grid::CellCoord air_a = {.x = 0, .y = 0, .z = 1};
  const grid::CellCoord air_b = {.x = 2, .y = 0, .z = 1};
  const grid::CellCoord air_c = {.x = 0, .y = 2, .z = 1};
  double curvature = 1.0;
  for (const grid::CellCoord cell : {cell_a, cell_b, cell_c, cell_d}) {
    scene.MakeLiquid(cell);
    scene.CellAt(cell).surface_curvature = curvature;
    curvature += 1.0;
  }
  for (const grid::CellCoord air : {air_a, air_b, air_c}) {
    scene.MakeAir(air);
  }
  scene.OpenPieces();
  scene.arrays.surface_tension_with_air = 0.5;
  const grid::FacePlaceIndex face_a = scene.FindFaceBetween(cell_a, air_a);
  const grid::FacePlaceIndex face_b = scene.FindFaceBetween(cell_b, air_b);
  const grid::FacePlaceIndex face_c = scene.FindFaceBetween(cell_c, air_c);
  // The piece on the high z side of D lies at the grid's edge: open it, half a cell of distance to the air beyond.
  const grid::GridTables tables = scene.tables();
  grid::FacePlaceIndex face_d{grid::kNoIndex};
  for (std::uint32_t place = 0; place < scene.block_count * grid::kFacePlacesPerBlock; ++place) {
    const grid::FacePlaceIndex face{place};
    if (tables.face_piece_kinds[place] == grid::FacePieceKind::kGridEdgeHigh && grid::ToAxis(face) == Axis::kZ
        && grid::FindCellLow(tables, face).value == scene.PlaceOf(cell_d)) {
      face_d = face;
    }
  }
  for (const grid::FacePlaceIndex face : {face_a, face_b, face_c, face_d}) {
    ASSERT_NE(face.value, grid::kNoIndex);
  }
  scene.snapshot.stored->face_pieces.data()[face_d.value] = {
      .open_area = scene.PieceArea(),
      .pressure_distance = scene.cell_width / 2,
  };
  gas->blobs.push_back(BuildBlob(air_a, scene));
  gas->PutAirCellInBlob(air_a, 0, 7.0);

  std::vector<AirPocket> pockets(1);
  pockets[0].pocket_class = AirPocketClass::kEnclosed;
  pockets[0].pressure_above_atmosphere = 200.0;
  auto pocket_of_cell = BuildHeldCellValues<std::uint32_t>(scene.test_grid.grid, kNoAirPocket);
  auto gas_pressure = BuildHeldCellValues<double>(scene.test_grid.grid, 0.0);
  auto holds_gas = BuildHeldCellValues<std::uint8_t>(scene.test_grid.grid, std::uint8_t{0});
  ASSERT_TRUE(pocket_of_cell.has_value() && gas_pressure.has_value() && holds_gas.has_value());
  for (const grid::CellCoord air : {air_a, air_b, air_c}) {
    pocket_of_cell->values.data()[scene.PlaceOf(air)] = 0;
  }
  for (const grid::CellCoord air : {air_a, air_b}) {
    gas_pressure->values.data()[scene.PlaceOf(air)] = 300.0;
    holds_gas->values.data()[scene.PlaceOf(air)] = 1;
  }
  AirPockets air_pockets;
  air_pockets.pockets = std::span<const AirPocket>(pockets);
  air_pockets.pocket_of_cell = &pocket_of_cell->values;

  EquationInputs inputs = gas->inputs();
  inputs.air_pockets = &air_pockets;
  inputs.gas_pressure_above_atmosphere = &gas_pressure->values;
  inputs.holds_tracked_gas = &holds_gas->values;
  const auto built = BuildPressureEquations(inputs, *scene.held.buffers);
  ASSERT_TRUE(built.has_value());
  ASSERT_EQ(built->connection_count, 4U);
  EXPECT_EQ(built->sealed_gas_blob_count, 1U);
  const PressureBuffers& buffers = *scene.held.buffers;
  const CellConnection* const connection_a = FindConnection(buffers, 4, face_a);
  const CellConnection* const connection_b = FindConnection(buffers, 4, face_b);
  const CellConnection* const connection_c = FindConnection(buffers, 4, face_c);
  ASSERT_TRUE(connection_a != nullptr && connection_b != nullptr && connection_c != nullptr);
  EXPECT_EQ(connection_a->reference_pressure, 7.0 + 0.5);  // The blob's 7 Pa, not the gas's 300 Pa or the pocket's 200.
  EXPECT_EQ(connection_b->reference_pressure, 300.0 + 1.0);  // The tracked gas, not the pocket.
  EXPECT_EQ(connection_c->reference_pressure, 200.0 + 1.5);  // The pocket.
  const CellConnection* const connection_d = FindConnection(buffers, 4, face_d);
  ASSERT_NE(connection_d, nullptr);
  EXPECT_EQ(connection_d->reference_pressure, 0.0 + 2.0);  // Beyond the grid's edge: atmosphere.
  const PressureArrays& arrays = ToPressureArrays(buffers);
  EXPECT_EQ(arrays.blob_of_connection.data()[face_a.value], 0U);
  EXPECT_EQ(arrays.blob_of_connection.data()[face_b.value], kNoBlob);
  EXPECT_EQ(arrays.blob_of_connection.data()[face_c.value], kNoBlob);
  EXPECT_EQ(arrays.blob_of_connection.data()[face_d.value], kNoBlob);
}

// ---- The elimination of one blob, with numbers worked by hand ----

// Which side of the liquid the gas of CheckOneCellHandNumbers lies on.
enum class GasSide : std::uint8_t {
  kAbove,  // The gas cell is the high end of the piece.
  kBelow,  // The gas cell is the low end of the piece.
};

// Traces the elimination of one blob into one cell, with the numbers worked by hand, for gas above or below the liquid.
void CheckOneCellHandNumbers(GasSide gas_side) {
  const bool is_gas_above = gas_side == GasSide::kAbove;
  std::unique_ptr<GasScene> gas = BuildGasScene({.x = 4, .y = 4, .z = 4});
  ASSERT_NE(gas, nullptr);
  BoxScene& scene = *gas->scene;
  // One liquid cell with one open piece, to the air cell above it, which is the whole of sealed gas blob 0: V = 0.001
  // m3 at 101325 Pa with ratio 1.4, so S = 0.001 / (1.4 x 101325 x 0.001) = 7.0494e-6 m3/(Pa s). The piece has area
  // 0.01 m2, density 1000 kg/m3 and distance 0.05 m, so g = 0.01 x 0.001 / (1000 x 0.05) = 2e-7 m3/(Pa s), D = S + g.
  const grid::CellCoord liquid = {.x = 1, .y = 1, .z = is_gas_above ? 1 : 2};
  const grid::CellCoord air = {.x = 1, .y = 1, .z = is_gas_above ? 2 : 1};
  scene.MakeLiquid(liquid);
  scene.CellAt(liquid).surface_curvature = 2.0;
  scene.MakeAir(air);
  scene.OpenPieces();
  scene.arrays.surface_tension_with_air = 0.5;
  const grid::FacePlaceIndex piece =
      is_gas_above ? scene.FindFaceBetween(liquid, air) : scene.FindFaceBetween(air, liquid);
  ASSERT_NE(piece.value, grid::kNoIndex);
  // The flow along +z is 0.01 x 0.5 + 1e-3 = 6e-3 m3/s from the low end to the high end: out of the liquid into the gas
  // when the gas is above, out of the gas into the liquid when it is below.
  scene.arrays.velocity_before_pressure.data()[piece.value] = 0.5;
  scene.snapshot.stored->face_pieces.data()[piece.value].solid_volume_rate = 1e-3;
  SealedGasBlob blob = BuildBlob(air, scene);
  blob.pressure_above_atmosphere = 20.0;
  blob.heat_volume_rate = 2e-6;
  blob.boundary_volume_rate = 3e-6;
  gas->blobs.push_back(blob);
  gas->PutAirCellInBlob(air, 0, 7.0);

  const auto built = BuildPressureEquations(gas->inputs(), *scene.held.buffers);
  ASSERT_TRUE(built.has_value());
  ASSERT_EQ(built->equation_count, 1U);
  ASSERT_EQ(built->connection_count, 1U);
  const double weight = ComputeWeightOfAirPiece(kBoxCellWidth);
  const double allowance = ComputeAllowanceOfBlob(kGasVolume);
  EXPECT_NEAR(weight, 2e-7, 1e-21);
  EXPECT_NEAR(allowance, 7.0494e-6, 1e-9);
  const double divisor = allowance + weight;
  const double reference = (0.5 * 2.0) + 7.0;  // sigma x curvature, plus the gas pressure above the background.
  const double inflow = is_gas_above ? 6e-3 : -6e-3;  // m3/s into the gas: the sign is -s of the piece.
  const double right_side = inflow + 2e-6 + 3e-6 + (allowance * 20.0) - (weight * reference);

  const PressureArrays& arrays = ToPressureArrays(*scene.held.buffers);
  const CellConnection& connection = arrays.connections.data()[0];
  EXPECT_NEAR(connection.flow_per_pressure, weight, 1e-20);
  EXPECT_EQ(connection.reference_pressure, reference);
  EXPECT_EQ(built->arrays->sealed_gas_blob_count, 1U);
  EXPECT_NEAR(built->arrays->sealed_gas_divisors[0], divisor, 1e-18);
  EXPECT_NEAR(built->arrays->sealed_gas_right_sides[0], right_side, 1e-15);
  EXPECT_EQ(built->arrays->blob_of_connection[piece.value], 0U);
  EXPECT_EQ(built->arrays->sealed_gas_blobs[0].pressure_above_atmosphere, 20.0);

  // The cell keeps g in its own weight once (no squeeze, no other piece).
  EXPECT_NEAR(arrays.cell_equations.data()[0].own_weight, weight, 1e-20);
  // The operator is g p - (g / D) (g p) = g S / D p. A blob's g counted twice in the own weight would give
  // 2 g p - (g / D) (g p) instead. The right side is the cell's flow before pressure, -inflow, plus g ref, plus
  // g r / D.
  const std::vector<double> pressures = {100.0};
  const double row = ComputeRowOfProduct(*built->arrays, 0, pressures.data(), 0.0)
      + ComputeSealedGasTermOfRow(*built->arrays, 0, pressures.data());
  EXPECT_NEAR(row, weight * (allowance / divisor) * 100.0, 1e-15);
  EXPECT_NEAR(row, (weight * 100.0) - ((weight / divisor) * (weight * 100.0)), 1e-18);
  const double cell_right_side = -inflow + (weight * reference) + (weight * right_side / divisor);
  EXPECT_NEAR(ComputeRightHandSideOfRow(*built->arrays, 0), cell_right_side, 1e-15);

  ASSERT_EQ(built->blobs.size(), 1U);
  EXPECT_EQ(built->blobs[0].blob_class, BlobClass::kCanBeSqueezed);
  EXPECT_EQ(built->blobs[0].incompatible_volume_rate, 0.0);
}

TEST(BuildPressureEquations, SealedBlobElimination_OneCellHandNumbers) {
  CheckOneCellHandNumbers(GasSide::kAbove);
}

TEST(BuildPressureEquations, SealedBlobElimination_GasBelowTheLiquid_HandNumbers) {
  CheckOneCellHandNumbers(GasSide::kBelow);
}

// One blob whose three connections lie in three different cell blocks: D and r are sums over the blocks' partial sums.
TEST(BuildPressureEquations, SealedBlobElimination_SumsOverSeveralBlocks) {
  std::unique_ptr<GasScene> gas = BuildGasScene({.x = 12, .y = 4, .z = 4});
  ASSERT_NE(gas, nullptr);
  BoxScene& scene = *gas->scene;
  ASSERT_GE(scene.block_count, 3U);
  // In each of three blocks, one liquid cell with the gas cell above it. The piece of block k has velocity 0.1 (k + 1)
  // m/s before pressure and area 0.01 m2, so 0.001 (k + 1) m3/s flows into the gas. All three air cells are blob 0,
  // with 5 Pa above the background; the liquid has no curvature and sigma is 0, so the reference is 5 Pa.
  std::vector<grid::CellCoord> air_cells;
  std::vector<double> inflows;  // m3/s into the gas, by piece.
  for (std::int32_t block_x = 0; block_x < 3; ++block_x) {
    const grid::CellCoord liquid = {.x = (4 * block_x) + 1, .y = 1, .z = 1};
    const grid::CellCoord air = {.x = (4 * block_x) + 1, .y = 1, .z = 2};
    scene.MakeLiquid(liquid);
    scene.MakeAir(air);
    air_cells.push_back(air);
  }
  scene.OpenPieces();
  scene.arrays.surface_tension_with_air = 0.0;
  for (std::size_t index = 0; index < air_cells.size(); ++index) {
    const grid::CellCoord air = air_cells[index];
    const grid::FacePlaceIndex piece = scene.FindFaceBetween({.x = air.x, .y = air.y, .z = air.z - 1}, air);
    ASSERT_NE(piece.value, grid::kNoIndex);
    const double velocity = 0.1 * static_cast<double>(index + 1);
    scene.arrays.velocity_before_pressure.data()[piece.value] = velocity;
    inflows.push_back(kBoxPieceArea * velocity);
  }
  const auto block_of = [&](grid::CellCoord coord) {
    return scene.PlaceOf(coord) / grid::kCellPlacesPerBlock;
  };
  ASSERT_NE(block_of(air_cells[0]), block_of(air_cells[1]));
  ASSERT_NE(block_of(air_cells[1]), block_of(air_cells[2]));
  ASSERT_NE(block_of(air_cells[0]), block_of(air_cells[2]));
  SealedGasBlob blob = BuildBlob(air_cells[0], scene);
  blob.pressure_above_atmosphere = 10.0;
  for (const grid::CellCoord air : air_cells) {
    gas->PutAirCellInBlob(air, 0, 5.0);
    blob.first_cell_index.value = std::min(blob.first_cell_index.value, scene.PlaceOf(air));
  }
  gas->blobs.push_back(blob);

  const auto built = BuildPressureEquations(gas->inputs(), *scene.held.buffers);
  ASSERT_TRUE(built.has_value());
  const double weight = ComputeWeightOfAirPiece(kBoxCellWidth);
  const double allowance = ComputeAllowanceOfBlob(kGasVolume);
  const double expected_divisor = allowance + (3 * weight);
  const double inflow_sum = inflows[0] + inflows[1] + inflows[2];
  const double expected_right_side = inflow_sum + (allowance * 10.0) - (3 * weight * 5.0);
  EXPECT_NEAR(built->arrays->sealed_gas_divisors[0], expected_divisor, 1e-15 * expected_divisor);
  EXPECT_NEAR(built->arrays->sealed_gas_right_sides[0], expected_right_side, 1e-15 * std::abs(expected_right_side));
  // Each liquid cell gets g r / D on its right side, with its own g ref and its own flow before pressure.
  for (std::uint32_t equation = 0; equation < built->equation_count; ++equation) {
    const CellEquation& cell = built->arrays->cell_equations[equation];
    const double expected =
        cell.flow_imbalance_before_pressure + (weight * 5.0) + (weight * expected_right_side / expected_divisor);
    EXPECT_NEAR(ComputeRightHandSideOfRow(*built->arrays, equation), expected, 1e-15 * std::abs(expected)) << equation;
  }
}

// ---- The classes of the liquid blobs ----

// Water in the layers z = 0 and 1 of a box of 4 x 4 x 4 cells, gas (air cells) above it in the layer z = 2 and solid
// above that, every other piece closed: a closed box with water under gas.
void BuildWaterUnderGas(const BoxScene& scene) {
  for (std::int32_t x = 0; x < 4; ++x) {
    for (std::int32_t y = 0; y < 4; ++y) {
      scene.MakeLiquid({.x = x, .y = y, .z = 0});
      scene.MakeLiquid({.x = x, .y = y, .z = 1});
      scene.MakeAir({.x = x, .y = y, .z = 2});
    }
  }
  scene.OpenPieces();
}

TEST(BuildPressureEquations, LiquidUnderSealedBlob_IsCanBeSqueezed) {
  std::unique_ptr<GasScene> gas = BuildGasScene({.x = 4, .y = 4, .z = 4});
  ASSERT_NE(gas, nullptr);
  BoxScene& scene = *gas->scene;
  BuildWaterUnderGas(scene);

  // Without a blob the gas is air at atmosphere: the water has a reference end.
  const auto without_blob = BuildPressureEquations(scene.inputs(), *scene.held.buffers);
  ASSERT_TRUE(without_blob.has_value());
  ASSERT_EQ(without_blob->blobs.size(), 1U);
  EXPECT_EQ(without_blob->blobs[0].blob_class, BlobClass::kHasReferencePressure);
  EXPECT_EQ(without_blob->sealed_gas_blob_count, 0U);

  // With the gas as one sealed blob the only air ends are blob connections: the water can be squeezed, though its own
  // stiffness is +infinity.
  gas->blobs.push_back(BuildBlob({.x = 0, .y = 0, .z = 2}, scene, 16 * scene.CellVolume()));
  for (std::int32_t x = 0; x < 4; ++x) {
    for (std::int32_t y = 0; y < 4; ++y) {
      gas->PutAirCellInBlob({.x = x, .y = y, .z = 2}, 0);
    }
  }
  const auto with_blob = BuildPressureEquations(gas->inputs(), *scene.held.buffers);
  ASSERT_TRUE(with_blob.has_value());
  EXPECT_EQ(with_blob->equation_count, 32U);
  // Pieces between liquid cells: 24 in each layer and 16 between the layers; 16 to the gas.
  EXPECT_EQ(with_blob->connection_count, 24U + 24U + 16U + 16U);
  EXPECT_EQ(with_blob->sealed_gas_blob_count, 1U);
  ASSERT_EQ(with_blob->blobs.size(), 1U);
  EXPECT_EQ(with_blob->blobs[0].blob_class, BlobClass::kCanBeSqueezed);
  EXPECT_EQ(with_blob->blobs[0].incompatible_volume_rate, 0.0);
  const PressureArrays& arrays = ToPressureArrays(*scene.held.buffers);
  std::uint32_t blob_connections = 0;
  for (std::uint32_t index = 0; index < with_blob->connection_count; ++index) {
    const std::uint32_t face = arrays.connections.data()[index].face_piece_index.value;
    blob_connections += arrays.blob_of_connection.data()[face] == 0U ? 1U : 0U;
  }
  EXPECT_EQ(blob_connections, 16U);
}

TEST(BuildPressureEquations, TwoBodiesOfWaterUnderOneBlob_AreOneLiquidBlob) {
  std::unique_ptr<GasScene> gas = BuildGasScene({.x = 4, .y = 4, .z = 4});
  ASSERT_NE(gas, nullptr);
  BoxScene& scene = *gas->scene;
  const grid::CellCoord air_first = {.x = 0, .y = 0, .z = 2};
  const grid::CellCoord air_second = {.x = 3, .y = 3, .z = 2};
  for (const grid::CellCoord corner :
       {grid::CellCoord{.x = 0, .y = 0, .z = 0}, grid::CellCoord{.x = 3, .y = 3, .z = 0}}) {
    scene.MakeLiquid(corner);
    scene.MakeLiquid({.x = corner.x, .y = corner.y, .z = 1});
    scene.MakeAir({.x = corner.x, .y = corner.y, .z = 2});
  }
  scene.OpenPieces();

  // Without blobs: two bodies, each with a reference end.
  const auto without_blob = BuildPressureEquations(scene.inputs(), *scene.held.buffers);
  ASSERT_TRUE(without_blob.has_value());
  ASSERT_EQ(without_blob->blobs.size(), 2U);
  EXPECT_EQ(without_blob->blobs[0].blob_class, BlobClass::kHasReferencePressure);
  EXPECT_EQ(without_blob->blobs[1].blob_class, BlobClass::kHasReferencePressure);

  // Both gas cells in one blob: the water under both is one liquid blob.
  gas->blobs.push_back(BuildBlob(air_first, scene, 2 * scene.CellVolume()));
  gas->PutAirCellInBlob(air_first, 0);
  gas->PutAirCellInBlob(air_second, 0);
  const auto one_blob = BuildPressureEquations(gas->inputs(), *scene.held.buffers);
  ASSERT_TRUE(one_blob.has_value());
  EXPECT_EQ(one_blob->equation_count, 4U);
  EXPECT_EQ(one_blob->connection_count, 4U);  // One piece between the cells of each body, one to its gas.
  ASSERT_EQ(one_blob->blobs.size(), 1U);
  EXPECT_EQ(one_blob->blobs[0].blob_class, BlobClass::kCanBeSqueezed);
  EXPECT_EQ(one_blob->blobs[0].first_cell_index.value, scene.PlaceOf({.x = 0, .y = 0, .z = 0}));
  EXPECT_NEAR(one_blob->blobs[0].filled_volume, 4 * scene.CellVolume(), 1e-18);

  // One blob for each body: two liquid blobs, each of them squeezable.
  gas->blobs.push_back(BuildBlob(air_second, scene));
  gas->PutAirCellInBlob(air_second, 1);
  const auto two_blobs = BuildPressureEquations(gas->inputs(), *scene.held.buffers);
  ASSERT_TRUE(two_blobs.has_value());
  EXPECT_EQ(two_blobs->sealed_gas_blob_count, 2U);
  ASSERT_EQ(two_blobs->blobs.size(), 2U);
  EXPECT_EQ(two_blobs->blobs[0].blob_class, BlobClass::kCanBeSqueezed);
  EXPECT_EQ(two_blobs->blobs[1].blob_class, BlobClass::kCanBeSqueezed);
}

// ---- Bad lists ----

TEST(BuildPressureEquations, SealedBlobErrors_AreBadInput) {
  std::unique_ptr<GasScene> gas = BuildGasScene({.x = 4, .y = 4, .z = 4});
  ASSERT_NE(gas, nullptr);
  BoxScene& scene = *gas->scene;
  const grid::CellCoord liquid = {.x = 1, .y = 1, .z = 1};
  const grid::CellCoord air = {.x = 1, .y = 1, .z = 2};
  scene.MakeLiquid(liquid);
  scene.MakeAir(air);
  scene.OpenPieces();
  gas->blobs.push_back(BuildBlob(air, scene));
  gas->PutAirCellInBlob(air, 0, 3.0);
  PressureBuffers& buffers = *scene.held.buffers;
  ASSERT_TRUE(BuildPressureEquations(gas->inputs(), buffers).has_value());

  const auto expect_bad_input = [&](const EquationInputs& inputs, const char* what) {
    const auto failed = BuildPressureEquations(inputs, buffers);
    ASSERT_FALSE(failed.has_value()) << what;
    EXPECT_EQ(failed.error().error, PressureError::kBadInput) << what;
    EXPECT_EQ(ReadBuildNumber(buffers), 0U) << what;
  };

  // A blob index past the list.
  gas->PutAirCellInBlob(air, 1, 3.0);
  expect_bad_input(gas->inputs(), "blob index past the list");
  gas->PutAirCellInBlob(air, 0, 3.0);
  // A gas volume, a pressure and a heat ratio that are not above 0; a rate that is not finite.
  const SealedGasBlob good = gas->blobs[0];
  gas->blobs[0].gas_volume = 0.0;
  expect_bad_input(gas->inputs(), "gas_volume 0");
  gas->blobs[0] = good;
  gas->blobs[0].background_pressure = 0.0;
  expect_bad_input(gas->inputs(), "background_pressure 0");
  gas->blobs[0] = good;
  gas->blobs[0].heat_ratio = 0.0;
  expect_bad_input(gas->inputs(), "heat_ratio 0");
  gas->blobs[0] = good;
  gas->blobs[0].heat_volume_rate = std::numeric_limits<double>::quiet_NaN();
  expect_bad_input(gas->inputs(), "heat_volume_rate not finite");
  gas->blobs[0] = good;
  // More blobs than the buffers hold.
  gas->blobs.clear();
  for (std::uint32_t blob = 0; blob < kMaxBlobs + 1; ++blob) {
    gas->blobs.push_back(good);
  }
  expect_bad_input(gas->inputs(), "too many blobs");
  gas->blobs.resize(1);
  // The gas pressure above the background of the air cell is not finite.
  gas->gas_background->values.data()[scene.PlaceOf(air)] = std::numeric_limits<double>::infinity();
  expect_bad_input(gas->inputs(), "gas pressure not finite");
  gas->gas_background->values.data()[scene.PlaceOf(air)] = 3.0;
  // The first cell of a blob is a cell place of that blob.
  gas->blobs[0].first_cell_index = {.value = scene.PlaceOf(liquid)};
  expect_bad_input(gas->inputs(), "first_cell_index of a cell that is in no blob");
  gas->blobs[0].first_cell_index = {.value = scene.CellPlaceCount()};
  expect_bad_input(gas->inputs(), "first_cell_index past the cell places");
  gas->blobs[0] = good;
  // The two arrays come together; a list needs them.
  EquationInputs without_background = gas->inputs();
  without_background.gas_pressure_above_background = nullptr;
  expect_bad_input(without_background, "one array of the pair");
  EquationInputs without_arrays = gas->inputs();
  without_arrays.gas_pressure_above_background = nullptr;
  without_arrays.sealed_gas_blob_of_cell = nullptr;
  expect_bad_input(without_arrays, "a list without the arrays");
  EXPECT_TRUE(BuildPressureEquations(gas->inputs(), buffers).has_value());
}

// ---- The ladder reads a blob connection as a reference end ----

TEST(ApplyPressureLadder, SealedBlobConnectionsAreReferenceEnds) {
  std::unique_ptr<GasScene> gas = BuildGasScene({.x = 4, .y = 4, .z = 4});
  ASSERT_NE(gas, nullptr);
  BoxScene& scene = *gas->scene;
  // 48 liquid cells (more than the 32 of a direct solve, so rung 1 merges them) under the layer of gas z = 3.
  for (std::int32_t x = 0; x < 4; ++x) {
    for (std::int32_t y = 0; y < 4; ++y) {
      for (std::int32_t z = 0; z < 3; ++z) {
        scene.MakeLiquid({.x = x, .y = y, .z = z});
      }
      scene.MakeAir({.x = x, .y = y, .z = 3});
    }
  }
  scene.OpenPieces();
  PressureBuffers& buffers = *scene.held.buffers;
  auto input = BuildHeldCellValues<double>(scene.test_grid.grid, 0.0);
  auto output = BuildHeldCellValues<double>(scene.test_grid.grid, 0.0);
  ASSERT_TRUE(input.has_value() && output.has_value());

  // Builds the equations of `inputs` and the ladder, and applies one pass to `error` (by equation).
  struct Pass {
    std::vector<double> own_weights;
    std::vector<double> change;
    BlobClass blob_class = BlobClass::kSealed;
    PressureEquations equations;
  };
  const auto run_pass = [&](const EquationInputs& inputs, const std::vector<double>& error, Pass& pass) {
    const auto built = BuildPressureEquations(inputs, buffers);
    ASSERT_TRUE(built.has_value());
    pass.equations = *built;
    ASSERT_EQ(built->blobs.size(), 1U);
    pass.blob_class = built->blobs[0].blob_class;
    const auto rungs = BuildPressureLadder(*built, nullptr, buffers);
    ASSERT_TRUE(rungs.has_value());
    const PressureArrays& arrays = ToPressureArrays(buffers);
    for (std::size_t place = 0; place < scene.CellPlaceCount(); ++place) {
      input->values.data()[place] = 0.0;
    }
    for (std::size_t equation = 0; equation < error.size(); ++equation) {
      input->values.data()[arrays.cell_equations.data()[equation].cell_index.value] = error[equation];
    }
    ASSERT_TRUE(ApplyPressureLadder(*built, input->values, output->values, buffers).has_value());
    pass.own_weights.clear();
    pass.change.clear();
    for (std::uint32_t equation = 0; equation < built->equation_count; ++equation) {
      pass.own_weights.push_back(arrays.cell_equations.data()[equation].own_weight);
      pass.change.push_back(output->values.data()[arrays.cell_equations.data()[equation].cell_index.value]);
    }
  };

  std::mt19937_64 generator(61);  // NOLINT(bugprone-random-generator-seed): the fixed seed is the point.
  std::uniform_real_distribution<double> distribution(-1.0, 1.0);
  std::vector<double> first(48);
  std::vector<double> second(48);
  for (std::size_t equation = 0; equation < 48; ++equation) {
    first[equation] = distribution(generator);
    second[equation] = distribution(generator);
  }

  Pass atmosphere;
  run_pass(scene.inputs(), first, atmosphere);
  EXPECT_EQ(atmosphere.blob_class, BlobClass::kHasReferencePressure);
  gas->blobs.push_back(BuildBlob({.x = 0, .y = 0, .z = 3}, scene, 16 * scene.CellVolume()));
  for (std::int32_t x = 0; x < 4; ++x) {
    for (std::int32_t y = 0; y < 4; ++y) {
      gas->PutAirCellInBlob({.x = x, .y = y, .z = 3}, 0, 11.0);
    }
  }
  Pass blob_first;
  run_pass(gas->inputs(), first, blob_first);
  EXPECT_EQ(blob_first.blob_class, BlobClass::kCanBeSqueezed);
  // Each blob connection weighs as an air end does: the same own weights and the same pass, to the bit.
  ASSERT_EQ(blob_first.own_weights.size(), atmosphere.own_weights.size());
  for (std::size_t equation = 0; equation < 48; ++equation) {
    EXPECT_EQ(blob_first.own_weights[equation], atmosphere.own_weights[equation]) << "equation " << equation;
    EXPECT_EQ(blob_first.change[equation], atmosphere.change[equation]) << "equation " << equation;
  }

  // The pass is symmetric and positive on the blob's liquid.
  Pass blob_second;
  run_pass(gas->inputs(), second, blob_second);
  double first_with_second = 0.0;
  double second_with_first = 0.0;
  double first_with_first = 0.0;
  double scale = 0.0;
  for (std::size_t equation = 0; equation < 48; ++equation) {
    first_with_second += first[equation] * blob_second.change[equation];
    second_with_first += second[equation] * blob_first.change[equation];
    first_with_first += first[equation] * blob_first.change[equation];
    scale += std::abs(first[equation] * blob_second.change[equation]);
  }
  EXPECT_NEAR(first_with_second, second_with_first, 1e-12 * scale);
  EXPECT_GT(first_with_first, 0.0);

  // Rung 1 is the merge of rung 0 applied to the spread: the weights of the blob connections are in the own weights of
  // the coarse cells, and no rank-one term is in rung 0.
  const PressureArrays& arrays = ToPressureArrays(buffers);
  ASSERT_GE(arrays.built_ladder.rung_count, 2U);
  const LadderRung& rung = arrays.built_ladder.rungs[1];
  std::vector<double> coarse_values(rung.cell_count);
  for (double& value : coarse_values) {
    value = distribution(generator);
  }
  std::vector<std::uint32_t> coarse_of(rung.lower_cell_count);
  std::vector<double> spread(rung.lower_cell_count);
  for (std::uint32_t lower = 0; lower < rung.lower_cell_count; ++lower) {
    coarse_of[lower] = arrays.ladder_coarse_cell_of_cell.data()[rung.first_member + lower];
    ASSERT_NE(coarse_of[lower], kNoCoarseCell);
    spread[lower] = coarse_values[coarse_of[lower]];
  }
  std::vector<double> fine(rung.lower_cell_count);
  for (std::uint32_t equation = 0; equation < rung.lower_cell_count; ++equation) {
    fine[equation] = arrays.cell_equations.data()[equation].own_weight * spread[equation];
  }
  for (std::uint32_t index = 0; index < arrays.equation_arrays.connection_count; ++index) {
    const CellConnection& connection = arrays.connections.data()[index];
    if (connection.equation_low == kNoEquation || connection.equation_high == kNoEquation) {
      continue;
    }
    fine[connection.equation_low] -= connection.flow_per_pressure * spread[connection.equation_high];
    fine[connection.equation_high] -= connection.flow_per_pressure * spread[connection.equation_low];
  }
  std::vector<double> merged(rung.cell_count, 0.0);
  for (std::uint32_t lower = 0; lower < rung.lower_cell_count; ++lower) {
    merged[coarse_of[lower]] += fine[lower];
  }
  std::vector<double> coarse(rung.cell_count);
  for (std::uint32_t cell = 0; cell < rung.cell_count; ++cell) {
    coarse[cell] = arrays.ladder_own_weights.data()[rung.first_cell + cell] * coarse_values[cell];
  }
  for (std::uint32_t index = 0; index < rung.connection_count; ++index) {
    const std::uint64_t ends = arrays.ladder_connection_ends.data()[rung.first_connection + index];
    const double weight = arrays.ladder_connection_weights.data()[rung.first_connection + index];
    const std::uint32_t low = ToLowEnd(ends);
    const std::uint32_t high = ToHighEnd(ends);
    coarse[low] += weight * (coarse_values[low] - coarse_values[high]);
    coarse[high] += weight * (coarse_values[high] - coarse_values[low]);
  }
  double largest = 0.0;
  for (const double value : coarse) {
    largest = std::max(largest, std::abs(value));
  }
  ASSERT_GT(largest, 0.0);
  for (std::uint32_t cell = 0; cell < rung.cell_count; ++cell) {
    EXPECT_NEAR(coarse[cell], merged[cell], 1e-12 * largest) << "coarse cell " << cell;
  }
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::pressure
