// SolvePressure with blocking-material faces and sealed gas blobs: the hand cases of the momentum shared with a
// material and of the spring step of a gas pocket, the check that recovers each material velocity and each blob
// pressure from the pressure alone, the sizes of the two output spans, and the bytes of a solve with neither. Unit
// tests of pressure/pressure_solve.h (coupled part).

#include "fluidity/pressure/pressure_solve.h"

#include <gtest/gtest.h>

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <utility>
#include <vector>

#include "fluidity/base/run_on.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/pressure/cell_equation_math.h"
#include "fluidity/pressure/flow_imbalance.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_equations_steps.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_solve_internal.h"
#include "fluidity/pressure/testing/box_scenes.h"
#include "fluidity/pressure/testing/held_values.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

// clang-tidy: a test expands one branch for each EXPECT_ macro, so a loop of checks counts as complex.
// NOLINTBEGIN(readability-function-cognitive-complexity)

constexpr double kSentinel = 7777.0;  // Written before a call, so a place the call forgets to write shows.
constexpr std::uint64_t kStaleMark = 77;  // A step_try that a failed call must reset to 0.
constexpr double kRelativeTolerance = 1e-9;
const SolveSettings kDefaultSettings;

void CheckNearRelative(double actual, double expected, double relative_tolerance) {
  EXPECT_NEAR(actual, expected, relative_tolerance * std::abs(expected));
}

// The try copies of one solve of a box scene, with the two output spans of the coupling and the memory they live in.
// Held by a unique_ptr, so the pointers in `arrays` stay valid.
struct CoupledOutputs {
  HeldCellValues<double> pressure;
  HeldFaceValues<double> velocity;
  std::vector<double> material_velocity;
  std::vector<double> gas_pressure;
  SolvedArrays arrays;
};

std::unique_ptr<CoupledOutputs> BuildCoupledOutputs(
    const grid::StaggeredGrid& staggered_grid,
    std::size_t material_face_count,
    std::size_t sealed_gas_blob_count
) {
  auto pressure = BuildHeldCellValues<double>(staggered_grid, kSentinel);
  auto velocity = BuildHeldFaceValues<double>(staggered_grid, kSentinel);
  if (!pressure.has_value() || !velocity.has_value()) {
    return nullptr;
  }
  auto outputs = std::make_unique<CoupledOutputs>();
  outputs->pressure = std::move(*pressure);
  outputs->velocity = std::move(*velocity);
  outputs->material_velocity.resize(material_face_count, kSentinel);
  outputs->gas_pressure.resize(sealed_gas_blob_count, kSentinel);
  outputs->arrays = {
      .pressure = &outputs->pressure.values,
      .velocity_after_pressure = &outputs->velocity.values,
      .blocking_material_velocity_after_pressure = std::span<double>(outputs->material_velocity),
      .sealed_gas_pressure = std::span<double>(outputs->gas_pressure),
      .step_try = kStaleMark,
  };
  return outputs;
}

// ---- One liquid cell under a blocking material ----

// One liquid cell of 0.1 m and 1000 kg/m3 at (1,1,1) with air below it and a blocking material on its top piece,
// which borders the solid cell above: the material face has one solved end. The piece to the air is open over 0.01 m2
// with a pressure distance of 0.1 m and the liquid moves up through it at 1 m/s before pressure. The material has
// A 0.01 m2, m 0.5 kg and u* 0 m/s. A step of 0.01 s.
struct LiquidUnderMaterial {
  std::unique_ptr<BoxScene> scene;
  std::vector<BlockingMaterialFace> faces;
  PressureEquations equations;
  std::unique_ptr<CoupledOutputs> outputs;
  grid::FacePlaceIndex air_piece{.value = grid::kNoIndex};
  std::uint32_t liquid_place = 0;
};

bool BuildLiquidUnderMaterial(LiquidUnderMaterial& built) {
  built.scene = BuildBoxScene({.x = 4, .y = 4, .z = 4}, BoxBuffers::kBuild, 1);
  EXPECT_NE(built.scene, nullptr);
  if (built.scene == nullptr) {
    return false;
  }
  BoxScene& scene = *built.scene;
  scene.MakeAir({.x = 1, .y = 1, .z = 0});
  scene.MakeLiquid({.x = 1, .y = 1, .z = 1});
  scene.OpenPieces();
  built.air_piece = scene.FindFaceBetween({.x = 1, .y = 1, .z = 0}, {.x = 1, .y = 1, .z = 1});
  const grid::FacePlaceIndex lid = scene.FindFaceBetween({.x = 1, .y = 1, .z = 1}, {.x = 1, .y = 1, .z = 2});
  EXPECT_NE(built.air_piece.value, grid::kNoIndex);
  EXPECT_NE(lid.value, grid::kNoIndex);
  scene.snapshot.stored->face_pieces.data()[built.air_piece.value] = {.open_area = 0.01, .pressure_distance = 0.1};
  scene.arrays.velocity_before_pressure.data()[built.air_piece.value] = 1.0;
  built.faces.push_back({
      .face_piece_index = lid,
      .material_set = 0,
      .blocked_area = 0.01,
      .face_mass = 0.5,
      .velocity_before_pressure = 0.0,
      .coverage_volume_rate = 0.0,
  });
  EquationInputs inputs = scene.inputs();
  inputs.geometry.step_duration = 0.01;
  inputs.blocking_material_faces = std::span<const BlockingMaterialFace>(built.faces);
  const auto equations = BuildPressureEquations(inputs, *scene.held.buffers);
  EXPECT_TRUE(equations.has_value());
  if (!equations.has_value()) {
    return false;
  }
  built.equations = *equations;
  built.liquid_place = scene.PlaceOf({.x = 1, .y = 1, .z = 1});
  built.outputs = BuildCoupledOutputs(scene.test_grid.grid, 1, 0);
  return built.outputs != nullptr;
}

TEST(SolvePressure, LiquidCellUnderMaterialFace_ShareMomentum) {
  // The liquid of the piece to the air has the mass M = rho A d = 1000 x 0.01 x 0.1 = 1 kg and moves at U = 1 m/s; the
  // material has m = 0.5 kg at rest. The pressure p of the cell pushes both in one step: the liquid through the open
  // piece with the momentum p A dt downwards, the material through the blocked area with p A dt upwards. The cell holds
  // a liquid that cannot be squeezed, so the volume leaving through the lid must equal the volume entering below:
  // both end at one velocity V. The material's momentum is m V = p A dt, the liquid's is M V = M U - p A dt. Adding the
  // two: (M + m) V = M U, so V = M U / (M + m) = 1 / 1.5 = 2/3 m/s, and p = m V / (A dt) = 0.5 x (2/3) / (0.01 x
  // 0.01) = 3333.33 Pa.
  LiquidUnderMaterial solve;
  ASSERT_TRUE(BuildLiquidUnderMaterial(solve));
  PressureBuffers& buffers = *solve.scene->held.buffers;
  const auto result = SolvePressure(solve.equations, kDefaultSettings, nullptr, solve.outputs->arrays, buffers);
  ASSERT_TRUE(result.has_value());
  CheckNearRelative(solve.outputs->pressure.values.data()[solve.liquid_place], 10000.0 / 3.0, kRelativeTolerance);
  CheckNearRelative(solve.outputs->velocity.values.data()[solve.air_piece.value], 2.0 / 3.0, kRelativeTolerance);
  ASSERT_EQ(solve.outputs->material_velocity.size(), 1U);
  CheckNearRelative(solve.outputs->material_velocity[0], 2.0 / 3.0, kRelativeTolerance);
  EXPECT_EQ(solve.outputs->arrays.step_try, solve.equations.step_try);
  EXPECT_NEAR(result->report.max_sealed_gas_volume_error_rate, 0.0, 0.0);
}

TEST(CheckFlowImbalance, MaterialFlowFromPressure) {
  // The cell of the case above with a pressure of 3000 Pa and the liquid velocity that pressure gives: u = 1 - (dt /
  // (rho d)) p = 1 - 1e-4 x 3000 = 0.7 m/s through the piece to the air. The cell takes in A u = 0.007 m3/s there and
  // gives the material g p = (dt A^2 / m) p = 2e-6 x 3000 = 0.006 m3/s through the blocked area (the material's
  // velocity after the pressure is 0.6 m/s, whatever solver found the pressure): the volume error is 0.007 - 0.006 =
  // 0.001 m3/s, a rate of 0.001 / 0.001 m3 = 1 1/s. Ignoring the material would give 7 1/s.
  LiquidUnderMaterial solve;
  ASSERT_TRUE(BuildLiquidUnderMaterial(solve));
  PressureBuffers& buffers = *solve.scene->held.buffers;
  const grid::StaggeredGrid& staggered_grid = solve.scene->test_grid.grid;
  auto pressure = BuildHeldCellValues<double>(staggered_grid, 0.0);
  auto velocity = BuildHeldFaceValues<double>(staggered_grid, 0.0);
  ASSERT_TRUE(pressure.has_value() && velocity.has_value());
  pressure->values.data()[solve.liquid_place] = 3000.0;
  velocity->values.data()[solve.air_piece.value] = 0.7;
  const SolveSettings loose = {.max_volume_error_rate = 2.0};
  const auto report = CheckFlowImbalance(solve.equations, pressure->values, velocity->values, loose, buffers);
  ASSERT_TRUE(report.has_value());
  CheckNearRelative(report->max_volume_error_rate, 1.0, 1e-12);
  EXPECT_EQ(report->worst_cell_index.value, solve.liquid_place);
  CheckNearRelative(report->net_volume_change, 0.001 * 0.01, 1e-12);
  const auto failed =
      CheckFlowImbalance(solve.equations, pressure->values, velocity->values, kDefaultSettings, buffers);
  ASSERT_FALSE(failed.has_value());
  EXPECT_EQ(failed.error().error, PressureError::kNotConverged);
  EXPECT_EQ(failed.error().cell_index.value, solve.liquid_place);
  CheckNearRelative(failed.error().magnitude, 1.0, 1e-12);
}

// ---- One liquid cell under a sealed gas pocket ----

// One liquid cell of 1 m width and density 1 kg/m3 at (1,1,1), air below it that is open to the atmosphere, and above
// it one air cell that is the whole of sealed gas blob 0: V 1.4 m3, p0 1 Pa absolute, ratio 1.4, so S = V / (ratio p0
// dt) = 1 m3/(Pa s), carried 0. Both Z pieces have area 1 m2 and pressure distance 0.5 m and move up at 1 m/s
// before pressure; the step lasts 1 s.
struct LiquidUnderGas {
  std::unique_ptr<BoxScene> scene;
  std::unique_ptr<HeldCellValues<std::uint32_t>> blob_of_cell;
  std::unique_ptr<HeldCellValues<double>> gas_background;
  std::vector<SealedGasBlob> blobs;
  PressureEquations equations;
  std::unique_ptr<CoupledOutputs> outputs;
  grid::FacePlaceIndex lower_piece{.value = grid::kNoIndex};
  grid::FacePlaceIndex upper_piece{.value = grid::kNoIndex};
  std::uint32_t liquid_place = 0;
  std::uint32_t gas_place = 0;

  [[nodiscard]] EquationInputs inputs() const {
    EquationInputs built = scene->inputs();
    built.geometry.step_duration = 1.0;
    built.sealed_gas_blobs = std::span<const SealedGasBlob>(blobs);
    built.sealed_gas_blob_of_cell = &blob_of_cell->values;
    built.gas_pressure_above_background = &gas_background->values;
    return built;
  }
};

bool BuildLiquidUnderGas(LiquidUnderGas& built) {
  built.scene = BuildBoxScene({.x = 4, .y = 4, .z = 4}, BoxBuffers::kBuild, 0, 1, 1.0);
  EXPECT_NE(built.scene, nullptr);
  if (built.scene == nullptr) {
    return false;
  }
  BoxScene& scene = *built.scene;
  const std::size_t cell_place_count = scene.CellPlaceCount();
  for (std::size_t place = 0; place < cell_place_count; ++place) {
    scene.arrays.mixture_density.data()[place] = 1.0;
  }
  scene.MakeAir({.x = 1, .y = 1, .z = 0});
  scene.MakeLiquid({.x = 1, .y = 1, .z = 1});
  scene.MakeAir({.x = 1, .y = 1, .z = 2});
  scene.OpenPieces();
  built.lower_piece = scene.FindFaceBetween({.x = 1, .y = 1, .z = 0}, {.x = 1, .y = 1, .z = 1});
  built.upper_piece = scene.FindFaceBetween({.x = 1, .y = 1, .z = 1}, {.x = 1, .y = 1, .z = 2});
  EXPECT_NE(built.lower_piece.value, grid::kNoIndex);
  EXPECT_NE(built.upper_piece.value, grid::kNoIndex);
  scene.arrays.velocity_before_pressure.data()[built.lower_piece.value] = 1.0;
  scene.arrays.velocity_before_pressure.data()[built.upper_piece.value] = 1.0;
  built.blob_of_cell = BuildHeldCellValuesOnHeap<std::uint32_t>(scene.test_grid.grid, kNoBlob);
  built.gas_background = BuildHeldCellValuesOnHeap<double>(scene.test_grid.grid, 0.0);
  EXPECT_NE(built.blob_of_cell, nullptr);
  EXPECT_NE(built.gas_background, nullptr);
  if (built.blob_of_cell == nullptr || built.gas_background == nullptr) {
    return false;
  }
  built.gas_place = scene.PlaceOf({.x = 1, .y = 1, .z = 2});
  built.liquid_place = scene.PlaceOf({.x = 1, .y = 1, .z = 1});
  built.blob_of_cell->values.data()[built.gas_place] = 0;
  built.blobs.push_back({
      .first_cell_index = {.value = built.gas_place},
      .gas_volume = 1.4,
      .background_pressure = 1.0,
      .heat_ratio = 1.4,
      .pressure_above_atmosphere = 0.0,
      .heat_volume_rate = 0.0,
      .boundary_volume_rate = 0.0,
  });
  const auto equations = BuildPressureEquations(built.inputs(), *scene.held.buffers);
  EXPECT_TRUE(equations.has_value());
  if (!equations.has_value()) {
    return false;
  }
  built.equations = *equations;
  built.outputs = BuildCoupledOutputs(scene.test_grid.grid, 0, 1);
  return built.outputs != nullptr;
}

TEST(SolvePressure, LiquidCellUnderSealedGas_SpringStep) {
  // The weights are g = A (dt / (rho d)) = 1 x (1 / 0.5) = 2 m3/(Pa s) on each piece, S = 1 and D = S + g = 3 for the
  // blob. The gas takes in the flow of the upper piece, r = 1 x 1 = 1 m3/s. The blob's pressure follows the cell's:
  // p_gas = (r + g p) / D = (1 + 2 p) / 3. The cell takes in 1 m3/s below and gives 1 m3/s above, so its right side
  // is only the gas's share g r / D = 2/3; its equation is (g + g) p - (g / D) g p = (4 - 4/3) p = 8/3 p. So p = (2/3)
  // / (8/3) = 0.25 Pa, p_gas = (1 + 0.5) / 3 = 0.5 Pa, and both pieces move at 1 - 2 x 0.25 = 1 + 2 (0.25 - 0.5) = 0.5
  // m/s.
  LiquidUnderGas solve;
  ASSERT_TRUE(BuildLiquidUnderGas(solve));
  PressureBuffers& buffers = *solve.scene->held.buffers;
  const auto result = SolvePressure(solve.equations, kDefaultSettings, nullptr, solve.outputs->arrays, buffers);
  ASSERT_TRUE(result.has_value());
  CheckNearRelative(solve.outputs->pressure.values.data()[solve.liquid_place], 0.25, kRelativeTolerance);
  ASSERT_EQ(solve.outputs->gas_pressure.size(), 1U);
  CheckNearRelative(solve.outputs->gas_pressure[0], 0.5, kRelativeTolerance);
  CheckNearRelative(solve.outputs->velocity.values.data()[solve.lower_piece.value], 0.5, kRelativeTolerance);
  CheckNearRelative(solve.outputs->velocity.values.data()[solve.upper_piece.value], 0.5, kRelativeTolerance);
  EXPECT_EQ(solve.outputs->arrays.step_try, solve.equations.step_try);
  EXPECT_LE(result->report.max_sealed_gas_volume_error_rate, kDefaultSettings.max_volume_error_rate);
}

TEST(CheckFlowImbalance, SealedBlobEquationChecked) {
  // The cell holds 0.3 Pa and the pieces keep the velocities of the solved case, 0.5 m/s. The blob's pressure is
  // recovered from the cell's: p_gas = (1 + 2 x 0.3) / 3 = 0.53333 Pa. The cell's balance holds (0.5 m3/s in, 0.5 out)
  // but the blob's equation does not: 0.5 + 0 + 0 - S (p_gas - 0) = -0.033333 m3/s, a rate of 0.033333 / 1.4 m3 =
  // 0.0238095 1/s. The cell's own rate is 0 and the report is not counted in the net volume change.
  LiquidUnderGas solve;
  ASSERT_TRUE(BuildLiquidUnderGas(solve));
  PressureBuffers& buffers = *solve.scene->held.buffers;
  const grid::StaggeredGrid& staggered_grid = solve.scene->test_grid.grid;
  auto pressure = BuildHeldCellValues<double>(staggered_grid, 0.0);
  auto velocity = BuildHeldFaceValues<double>(staggered_grid, 0.0);
  ASSERT_TRUE(pressure.has_value() && velocity.has_value());
  pressure->values.data()[solve.liquid_place] = 0.3;
  velocity->values.data()[solve.lower_piece.value] = 0.5;
  velocity->values.data()[solve.upper_piece.value] = 0.5;
  const double expected_rate = (0.5 - (1.0 + (2.0 * 0.3)) / 3.0) / 1.4;
  const SolveSettings loose = {.max_volume_error_rate = 0.1};
  const auto report = CheckFlowImbalance(solve.equations, pressure->values, velocity->values, loose, buffers);
  ASSERT_TRUE(report.has_value());
  CheckNearRelative(report->max_sealed_gas_volume_error_rate, std::abs(expected_rate), 1e-12);
  EXPECT_NEAR(report->max_volume_error_rate, 0.0, 1e-15);
  EXPECT_NEAR(report->net_volume_change, 0.0, 1e-15);
  const auto failed =
      CheckFlowImbalance(solve.equations, pressure->values, velocity->values, kDefaultSettings, buffers);
  ASSERT_FALSE(failed.has_value());
  EXPECT_EQ(failed.error().error, PressureError::kNotConverged);
  EXPECT_EQ(failed.error().cell_index.value, solve.gas_place);
  CheckNearRelative(failed.error().magnitude, std::abs(expected_rate), 1e-12);
  EXPECT_EQ(failed.error().limit, kDefaultSettings.max_volume_error_rate);
}

// ---- The operator of the iteration ----

TEST(ApplyOperatorToDirection, CoupledTerms_AreInTheProduct) {
  // A direction of 1 Pa in the one cell. Material case: the connection to the air g = A (dt / (rho d)) = 0.01 x 1e-4 =
  // 1e-6 and the face g = 2e-6 give q = 3e-6 m3/s and d . q = 3e-6. Gas case (G = g d = 2, h = G / D = 2/3): q_local =
  // 4, q = 4 - g h = 4 - 4/3 = 8/3 and d . q = d . q_local - G h = 4 - 4/3.
  LiquidUnderMaterial material;
  ASSERT_TRUE(BuildLiquidUnderMaterial(material));
  {
    PressureBuffers& buffers = *material.scene->held.buffers;
    const std::size_t place_count = material.scene->CellPlaceCount();
    std::vector<double> direction(place_count, 0.0);
    std::vector<double> product(place_count, kSentinel);
    direction[material.liquid_place] = 1.0;
    const auto dot = ApplyOperatorToDirection(material.equations, direction.data(), product.data(), buffers);
    ASSERT_TRUE(dot.has_value());
    CheckNearRelative(*dot, 3e-6, 1e-12);
    CheckNearRelative(product[material.liquid_place], 3e-6, 1e-12);
  }
  LiquidUnderGas gas;
  ASSERT_TRUE(BuildLiquidUnderGas(gas));
  {
    PressureBuffers& buffers = *gas.scene->held.buffers;
    const std::size_t place_count = gas.scene->CellPlaceCount();
    std::vector<double> direction(place_count, 0.0);
    std::vector<double> product(place_count, kSentinel);
    direction[gas.liquid_place] = 1.0;
    const auto dot = ApplyOperatorToDirection(gas.equations, direction.data(), product.data(), buffers);
    ASSERT_TRUE(dot.has_value());
    CheckNearRelative(*dot, 8.0 / 3.0, 1e-12);
    CheckNearRelative(product[gas.liquid_place], 8.0 / 3.0, 1e-12);
  }
}

// ---- The column of the sealed gas tests ----

// The column of 20 liquid cells under a gas blob with a surface tension term, a heat rate, a boundary rate and solid
// volume rates, solved. Its blob is joined to the liquid through four connections.
struct SolvedColumn {
  std::unique_ptr<SealedGasColumn> column;
  PressureEquations equations;
  std::unique_ptr<CoupledOutputs> outputs;
  std::optional<SolveResult> result;
};

bool SolveColumn(SolvedColumn& solved, std::uint32_t face_count = 0) {
  solved.column = BuildSealedGasColumn(face_count);
  EXPECT_NE(solved.column, nullptr);
  if (solved.column == nullptr) {
    return false;
  }
  const auto equations = BuildPressureEquations(solved.column->inputs(), *solved.column->scene->held.buffers);
  EXPECT_TRUE(equations.has_value());
  if (!equations.has_value()) {
    return false;
  }
  solved.equations = *equations;
  solved.outputs = BuildCoupledOutputs(solved.column->scene->test_grid.grid, 0, 1);
  if (solved.outputs == nullptr) {
    return false;
  }
  const auto result = SolvePressure(
      solved.equations,
      kDefaultSettings,
      nullptr,
      solved.outputs->arrays,
      *solved.column->scene->held.buffers
  );
  EXPECT_TRUE(result.has_value());
  if (!result.has_value()) {
    return false;
  }
  solved.result = *result;
  return true;
}

TEST(SolvePressure, SealedGasColumn_BlobBalanceMatchesThePressure) {
  SolvedColumn solved;
  ASSERT_TRUE(SolveColumn(solved));
  const EquationArrays& record = *solved.equations.arrays;
  const double* pressure = solved.outputs->pressure.values.data();
  const double* velocity = solved.outputs->velocity.values.data();
  const double gas_pressure = solved.outputs->gas_pressure[0];
  // The blob's pressure from the elimination, by the equations' own divisor and right side.
  double weighted_sum = 0.0;
  for (std::uint32_t index = 0; index < record.connection_count; ++index) {
    const CellConnection& connection = record.connections[index];
    if (record.blob_of_connection[connection.face_piece_index.value] == kNoBlob) {
      continue;
    }
    weighted_sum += connection.flow_per_pressure
        * pressure[record.cell_equations[ComputeLiquidEquationOfConnection(connection)].cell_index.value];
  }
  CheckNearRelative(
      gas_pressure,
      (record.sealed_gas_right_sides[0] + weighted_sum) / record.sealed_gas_divisors[0],
      1e-12
  );
  // Each velocity at a blob connection is the correction with the far end at p_gas + the reference pressure; the blob
  // equation holds within the limit of the check, over the gas volume.
  double inflow_after = 0.0;
  std::uint32_t blob_connection_count = 0;
  for (std::uint32_t index = 0; index < record.connection_count; ++index) {
    const CellConnection& connection = record.connections[index];
    if (record.blob_of_connection[connection.face_piece_index.value] == kNoBlob) {
      continue;
    }
    ++blob_connection_count;
    const double liquid_pressure =
        pressure[record.cell_equations[ComputeLiquidEquationOfConnection(connection)].cell_index.value];
    const double far_end_pressure = gas_pressure + connection.reference_pressure;
    const double expected_velocity =
        connection.velocity_before_pressure + (connection.velocity_per_pressure * (liquid_pressure - far_end_pressure));
    CheckNearRelative(velocity[connection.face_piece_index.value], expected_velocity, 1e-12);
    inflow_after += (connection.open_area * velocity[connection.face_piece_index.value]) + connection.solid_volume_rate;
  }
  EXPECT_EQ(blob_connection_count, 4U);
  const SealedGasBlob& blob = solved.column->blobs[0];
  const double allowance =
      ComputeGasSqueezeAllowance(blob.gas_volume, blob.background_pressure, blob.heat_ratio, kBoxStepDuration);
  // The blob is above the liquid (its air end is the high end, s = -1), so the inflow of the blob is + inflow_after.
  const double equation_error = std::abs(
      inflow_after + blob.heat_volume_rate + blob.boundary_volume_rate
      - (allowance * (gas_pressure - blob.pressure_above_atmosphere))
  );
  EXPECT_LE(equation_error, kDefaultSettings.max_volume_error_rate * blob.gas_volume);
  ASSERT_TRUE(solved.result.has_value());
  EXPECT_LE(solved.result->report.max_sealed_gas_volume_error_rate, kDefaultSettings.max_volume_error_rate);
}

TEST(ApplyOperatorToDirection, SealedGasColumn_MatchesTheReferenceProductOfTheBuild) {
  // The reference form of a matrix row (ComputeRowOfProduct plus the rank-one term of the blob, over the equation
  // index) against the gathered form of the solve, for a direction that differs from cell to cell.
  std::unique_ptr<SealedGasColumn> column = BuildSealedGasColumn(0);
  ASSERT_NE(column, nullptr);
  const auto equations = BuildPressureEquations(column->inputs(), *column->scene->held.buffers);
  ASSERT_TRUE(equations.has_value());
  const EquationArrays& record = *equations->arrays;
  const std::size_t place_count = column->scene->CellPlaceCount();
  std::vector<double> direction(place_count, 0.0);
  std::vector<double> by_equation(record.equation_count, 0.0);
  std::vector<double> product(place_count, kSentinel);
  std::mt19937 generator(7);  // NOLINT(bugprone-random-generator-seed): the fixed seed is the point.
  std::uniform_real_distribution<double> spread(-5.0, 5.0);
  for (std::uint32_t equation = 0; equation < record.equation_count; ++equation) {
    by_equation[equation] = spread(generator);
    direction[record.cell_equations[equation].cell_index.value] = by_equation[equation];
  }
  const auto dot = ApplyOperatorToDirection(*equations, direction.data(), product.data(), *column->scene->held.buffers);
  ASSERT_TRUE(dot.has_value());
  double reference_dot = 0.0;
  for (std::uint32_t equation = 0; equation < record.equation_count; ++equation) {
    const double matrix_row = ComputeRowOfProduct(record, equation, by_equation.data(), 0.0)
        + ComputeSealedGasTermOfRow(record, equation, by_equation.data());
    const std::uint32_t place = record.cell_equations[equation].cell_index.value;
    EXPECT_NEAR(product[place], matrix_row, 1e-12 * std::abs(matrix_row) + 1e-18) << "equation " << equation;
    reference_dot += by_equation[equation] * matrix_row;
  }
  EXPECT_NEAR(*dot, reference_dot, 1e-12 * std::abs(reference_dot));
}

// ---- Outputs written after the check ----

TEST(SolvePressure, FailingCheck_LeavesTheCouplingSpansUnwritten) {
  // The velocity per pressure of the piece to the air is doubled after the build, so the velocity the solve gives it
  // no longer balances the flow the equations were solved for: the kept error passes after one iteration, the check
  // fails, and with max_iterations 1 the solve ends with kNotConverged. The two spans, never written before the check
  // passed, still hold the sentinel, and the mark is 0.
  LiquidUnderMaterial material;
  ASSERT_TRUE(BuildLiquidUnderMaterial(material));
  {
    PressureArrays& arrays = ToPressureArrays(*material.scene->held.buffers);
    for (std::uint32_t index = 0; index < material.equations.connection_count; ++index) {
      arrays.connections.data()[index].velocity_per_pressure *= 2.0;
    }
    const SolveSettings one_iteration = {.max_iterations = 1};
    const auto failed = SolvePressure(
        material.equations,
        one_iteration,
        nullptr,
        material.outputs->arrays,
        *material.scene->held.buffers
    );
    ASSERT_FALSE(failed.has_value());
    EXPECT_EQ(failed.error().error, PressureError::kNotConverged);
    EXPECT_EQ(material.outputs->arrays.step_try, 0U);
    EXPECT_EQ(material.outputs->material_velocity[0], kSentinel);
  }
  LiquidUnderGas gas;
  ASSERT_TRUE(BuildLiquidUnderGas(gas));
  {
    PressureArrays& arrays = ToPressureArrays(*gas.scene->held.buffers);
    for (std::uint32_t index = 0; index < gas.equations.connection_count; ++index) {
      arrays.connections.data()[index].velocity_per_pressure *= 2.0;
    }
    const SolveSettings one_iteration = {.max_iterations = 1};
    const auto failed =
        SolvePressure(gas.equations, one_iteration, nullptr, gas.outputs->arrays, *gas.scene->held.buffers);
    ASSERT_FALSE(failed.has_value());
    EXPECT_EQ(failed.error().error, PressureError::kNotConverged);
    EXPECT_EQ(gas.outputs->arrays.step_try, 0U);
    EXPECT_EQ(gas.outputs->gas_pressure[0], kSentinel);
  }
}

TEST(SolvePressure, CouplingSpans_ComeFromTheAcceptedPressure) {
  // Two liquid cells joined by a blocking material, a connection to the air under the first, a stiffness that lets
  // the second be squeezed, a sealed gas blob of one air cell above the second (the ladder leaves the blob's
  // rank-one term out, so its preconditioner is not exact) and a carried pressure of 300 Pa and 100 Pa in the two
  // cells. The solve starts away from the answer and takes more than one iteration (asserted), so the vectors it
  // iterates are not the answer. The material's
  // velocity is the formula applied to the pressure the solve returns, bit for bit.
  std::unique_ptr<BoxScene> scene = BuildBoxScene({.x = 4, .y = 4, .z = 4}, BoxBuffers::kBuild, 1, 1);
  ASSERT_NE(scene, nullptr);
  scene->MakeAir({.x = 1, .y = 1, .z = 0});
  scene->MakeLiquid({.x = 1, .y = 1, .z = 1});
  scene->MakeLiquid({.x = 2, .y = 1, .z = 1});
  scene->MakeAir({.x = 2, .y = 1, .z = 2});
  scene->OpenPieces();
  const grid::FacePlaceIndex piece = scene->FindFaceBetween({.x = 1, .y = 1, .z = 1}, {.x = 2, .y = 1, .z = 1});
  ASSERT_NE(piece.value, grid::kNoIndex);
  scene->arrays.bulk_stiffness.data()[scene->PlaceOf({.x = 2, .y = 1, .z = 1})] = 1e6;
  scene->arrays.carried_pressure.data()[scene->PlaceOf({.x = 1, .y = 1, .z = 1})] = 300.0;
  scene->arrays.carried_pressure.data()[scene->PlaceOf({.x = 2, .y = 1, .z = 1})] = 100.0;
  scene->arrays.velocity_before_pressure
      .data()[scene->FindFaceBetween({.x = 1, .y = 1, .z = 0}, {.x = 1, .y = 1, .z = 1}).value] = 0.5;
  BlockingMaterialFace material_face;
  material_face.face_piece_index = piece;
  material_face.blocked_area = 0.01;
  material_face.face_mass = 0.5;
  material_face.velocity_before_pressure = 0.1;
  const std::vector<BlockingMaterialFace> faces = {material_face};
  auto blob_of_cell = BuildHeldCellValuesOnHeap<std::uint32_t>(scene->test_grid.grid, kNoBlob);
  auto gas_background = BuildHeldCellValuesOnHeap<double>(scene->test_grid.grid, 0.0);
  ASSERT_NE(blob_of_cell, nullptr);
  ASSERT_NE(gas_background, nullptr);
  const std::uint32_t gas_place = scene->PlaceOf({.x = 2, .y = 1, .z = 2});
  blob_of_cell->values.data()[gas_place] = 0;
  std::vector<SealedGasBlob> blobs;
  blobs.push_back({
      .first_cell_index = {.value = gas_place},
      .gas_volume = 1e-3,
      .background_pressure = 101325.0,
      .heat_ratio = 1.4,
      .pressure_above_atmosphere = 50.0,
  });
  EquationInputs inputs = scene->inputs();
  inputs.geometry.step_duration = 0.01;
  inputs.blocking_material_faces = std::span<const BlockingMaterialFace>(faces);
  inputs.sealed_gas_blobs = std::span<const SealedGasBlob>(blobs);
  inputs.sealed_gas_blob_of_cell = &blob_of_cell->values;
  inputs.gas_pressure_above_background = &gas_background->values;
  const auto equations = BuildPressureEquations(inputs, *scene->held.buffers);
  ASSERT_TRUE(equations.has_value());
  std::unique_ptr<CoupledOutputs> outputs = BuildCoupledOutputs(scene->test_grid.grid, 1, 1);
  ASSERT_NE(outputs, nullptr);
  const auto result = SolvePressure(*equations, kDefaultSettings, nullptr, outputs->arrays, *scene->held.buffers);
  ASSERT_TRUE(result.has_value());
  EXPECT_GE(result->iteration_count, 2);
  const double pressure_low = outputs->pressure.values.data()[scene->PlaceOf({.x = 1, .y = 1, .z = 1})];
  const double pressure_high = outputs->pressure.values.data()[scene->PlaceOf({.x = 2, .y = 1, .z = 1})];
  EXPECT_NE(pressure_low, pressure_high);
  const double velocity_per_pressure = ComputeMaterialFaceCoefficients(0.01, 0.5, 0.01).velocity_per_pressure;
  const double expected = ComputeMaterialVelocityAfterPressure(0.1, velocity_per_pressure, pressure_low, pressure_high);
  EXPECT_EQ(std::bit_cast<std::uint64_t>(outputs->material_velocity[0]), std::bit_cast<std::uint64_t>(expected));
  EXPECT_NE(outputs->material_velocity[0], 0.1);
  EXPECT_NE(outputs->gas_pressure[0], kSentinel);
}

// ---- The spans of the coupling ----

TEST(SolvePressure, CouplingSpansWrongSize_IsBadInput) {
  LiquidUnderMaterial material;
  ASSERT_TRUE(BuildLiquidUnderMaterial(material));
  PressureBuffers& buffers = *material.scene->held.buffers;
  std::vector<double> two(2, kSentinel);
  const std::vector<std::span<double>> wrong_material_spans = {std::span<double>{}, std::span<double>(two)};
  for (const std::span<double>& wrong : wrong_material_spans) {
    material.outputs->arrays.blocking_material_velocity_after_pressure = wrong;
    material.outputs->arrays.step_try = kStaleMark;
    const auto failed = SolvePressure(material.equations, kDefaultSettings, nullptr, material.outputs->arrays, buffers);
    ASSERT_FALSE(failed.has_value());
    EXPECT_EQ(failed.error().error, PressureError::kBadInput);
    EXPECT_EQ(material.outputs->arrays.step_try, 0U);
    EXPECT_EQ(material.outputs->pressure.values.data()[material.liquid_place], kSentinel);
    EXPECT_EQ(material.outputs->velocity.values.data()[material.air_piece.value], kSentinel);
  }
  // A span for a gas blob the equations do not hold.
  material.outputs->arrays.blocking_material_velocity_after_pressure =
      std::span<double>(material.outputs->material_velocity);
  material.outputs->arrays.sealed_gas_pressure = std::span<double>(two);
  const auto extra = SolvePressure(material.equations, kDefaultSettings, nullptr, material.outputs->arrays, buffers);
  ASSERT_FALSE(extra.has_value());
  EXPECT_EQ(extra.error().error, PressureError::kBadInput);
  for (const double value : two) {
    EXPECT_EQ(value, kSentinel);
  }
  LiquidUnderGas gas;
  ASSERT_TRUE(BuildLiquidUnderGas(gas));
  PressureBuffers& gas_buffers = *gas.scene->held.buffers;
  for (const std::span<double>& wrong : wrong_material_spans) {
    gas.outputs->arrays.sealed_gas_pressure = wrong;
    gas.outputs->arrays.step_try = kStaleMark;
    const auto failed = SolvePressure(gas.equations, kDefaultSettings, nullptr, gas.outputs->arrays, gas_buffers);
    ASSERT_FALSE(failed.has_value());
    EXPECT_EQ(failed.error().error, PressureError::kBadInput);
    EXPECT_EQ(gas.outputs->arrays.step_try, 0U);
    EXPECT_EQ(gas.outputs->pressure.values.data()[gas.liquid_place], kSentinel);
  }
  // A span for a material face the equations do not hold.
  gas.outputs->arrays.sealed_gas_pressure = std::span<double>(gas.outputs->gas_pressure);
  gas.outputs->arrays.blocking_material_velocity_after_pressure = std::span<double>(two);
  const auto surplus = SolvePressure(gas.equations, kDefaultSettings, nullptr, gas.outputs->arrays, gas_buffers);
  ASSERT_FALSE(surplus.has_value());
  EXPECT_EQ(surplus.error().error, PressureError::kBadInput);
}

// ---- A solve with neither term ----

// The FNV-1a hash of the bit patterns of every pressure and every velocity of the outputs of a solve of `scene`.
std::uint64_t ComputeBitsHash(const grid::StaggeredGrid& staggered_grid, const SolvedArrays& outputs) {
  std::uint64_t hash = 14695981039346656037ULL;
  const auto add_word = [&hash](double value) {
    const auto word = std::bit_cast<std::uint64_t>(value);
    for (std::uint32_t byte = 0; byte < 8U; ++byte) {
      hash = (hash ^ ((word >> (8U * byte)) & 0xFFU)) * 1099511628211ULL;
    }
  };
  const std::size_t cell_places = std::size_t{staggered_grid.counts().cell_blocks} * grid::kCellPlacesPerBlock;
  const std::size_t face_places = std::size_t{staggered_grid.counts().cell_blocks} * grid::kFacePlacesPerBlock;
  for (std::size_t place = 0; place < cell_places; ++place) {
    add_word(outputs.pressure->data()[place]);
  }
  for (std::size_t place = 0; place < face_places; ++place) {
    add_word(outputs.velocity_after_pressure->data()[place]);
  }
  return hash;
}

// The hashes of the solves below on the code before the coupling terms were added: the same arithmetic when the
// equations hold no blocking-material face and no sealed gas blob.
constexpr std::uint64_t kHashTwoCellFixture1 = 7318048089804797954ULL;
constexpr std::uint64_t kHashTwoCellFixture2 = 14381290353149182784ULL;
constexpr std::uint64_t kHashHydrostaticColumn = 910876286177864484ULL;

TEST(SolvePressure, CouplingAbsent_SameBytesAsBefore) {
  for (const int fixture_number : {1, 2}) {
    std::expected<TwoCellFixture, PressureFailure> built = BuildTwoCellFixture(fixture_number);
    ASSERT_TRUE(built.has_value());
    EquationScene& fixture_scene = *built->scene;
    const auto fixture_equations = BuildPressureEquations(fixture_scene.inputs(), *fixture_scene.held.buffers);
    ASSERT_TRUE(fixture_equations.has_value());
    std::unique_ptr<CoupledOutputs> fixture_outputs = BuildCoupledOutputs(fixture_scene.test_grid.grid, 0, 0);
    ASSERT_NE(fixture_outputs, nullptr);
    ASSERT_TRUE(SolvePressure(
                    *fixture_equations,
                    kDefaultSettings,
                    nullptr,
                    fixture_outputs->arrays,
                    *fixture_scene.held.buffers
    )
                    .has_value());
    const std::uint64_t expected_hash = fixture_number == 1 ? kHashTwoCellFixture1 : kHashTwoCellFixture2;
    EXPECT_EQ(ComputeBitsHash(fixture_scene.test_grid.grid, fixture_outputs->arrays), expected_hash)
        << "fixture " << fixture_number;
    EXPECT_EQ(fixture_outputs->arrays.step_try, fixture_equations->step_try);
  }
  auto column = BuildHydrostaticColumn(RunOn::kCpu, 4);
  ASSERT_TRUE(column.has_value());
  EquationScene& column_scene = **column;
  const auto column_equations = BuildPressureEquations(column_scene.inputs(), *column_scene.held.buffers);
  ASSERT_TRUE(column_equations.has_value());
  std::unique_ptr<CoupledOutputs> column_outputs = BuildCoupledOutputs(column_scene.test_grid.grid, 0, 0);
  ASSERT_NE(column_outputs, nullptr);
  ASSERT_TRUE(
      SolvePressure(*column_equations, kDefaultSettings, nullptr, column_outputs->arrays, *column_scene.held.buffers)
          .has_value()
  );
  EXPECT_EQ(ComputeBitsHash(column_scene.test_grid.grid, column_outputs->arrays), kHashHydrostaticColumn);
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::pressure
