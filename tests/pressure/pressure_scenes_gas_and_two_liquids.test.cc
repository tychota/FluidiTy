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
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "fluidity/base/axis.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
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
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_solve.h"
#include "fluidity/pressure/testing/gas_and_layer_scenes.h"
#include "fluidity/pressure/testing/held_values.h"
#include "fluidity/pressure/testing/material_boundary_scenes.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

// clang-tidy: a test expands one branch for each EXPECT_ macro, so a loop of checks counts as complex.
// NOLINTBEGIN(readability-function-cognitive-complexity)

constexpr double kStepDuration = kGasScenesStepDuration;  // s.
constexpr double kPressureSentinel = 7.0e7;  // Pa, in every cell of the caller's pressure array before the solve.
constexpr double kVelocitySentinel = 3.0e7;  // m/s, in every face place of the caller's velocity array before it.
const SolveSettings kDefaultSettings;

// ---- Scenes and the chain ----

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
//
// `is_at_rest_checked` false skips the checks of the pressure, the velocity after and the pressure at the boundary,
// which hold only where the surfaces are read exactly (the formula fields): the entries of the boundary, the face
// density and the jump of its connections are checked either way.
void CheckTwoLiquids(
    std::unique_ptr<EquationScene> scene,
    double largest_cell_width,
    const Layers& layers,
    bool is_at_rest_checked
) {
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
  const double pressure_bound = velocity_bound * kLayeredWaterDensity * layers.top_height / kStepDuration;

  // The pressure of every cell: oil's weight above the boundary, and the water's weight under it.
  if (is_at_rest_checked) {
    double largest_pressure_error = 0.0;
    for (const CellPressure& cell : ReadCellPressures(*scene, *run)) {
      largest_pressure_error = std::max(
          largest_pressure_error,
          std::abs(cell.pressure - ComputeLayeredPressure(cell.centre_height, layers))
      );
    }
    EXPECT_LE(largest_pressure_error, pressure_bound);

    // The liquids stay at rest: no connection has more than the solve's limit of velocity after pressure.
    EXPECT_LE(ComputeLargestConnectionSpeed(*scene, *run), velocity_bound);
  }

  // The boundary connections: the face density of the two shares, and the jump.
  const grid::GridTables tables = scene->test_grid.grid.tables(RunOn::kCpu);
  const PressureArrays& arrays = ToPressureArrays(*scene->held.buffers);
  const double oil_depth = layers.top_height - layers.boundary_height;  // m.
  const double expected_boundary_pressure = kLayeredOilDensity * kEquationGravity * oil_depth;  // Pa.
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
        (layers.low_share * kLayeredWaterDensity) + ((1.0 - layers.low_share) * kLayeredOilDensity),
        1e-9
    );
    EXPECT_LE(std::abs(connection.pressure_jump), kLayeredJumpBound)
        << "face place " << connection.face_piece_index.value;

    const grid::CellPlaceIndex water_cell = grid::FindCellLow(tables, connection.face_piece_index);
    const grid::CellPlaceIndex oil_cell = grid::FindCellHigh(tables, connection.face_piece_index);
    const double water_height = grid::ComputeCellCenter(tables, water_cell).z;
    const double oil_height = grid::ComputeCellCenter(tables, oil_cell).z;
    const double water_side_pressure = run->pressure.values.data()[water_cell.value]
        - (kLayeredWaterDensity * kEquationGravity * (layers.boundary_height - water_height));
    const double oil_side_pressure = run->pressure.values.data()[oil_cell.value]
        + (kLayeredOilDensity * kEquationGravity * (oil_height - layers.boundary_height));
    if (is_at_rest_checked) {
      EXPECT_NEAR(water_side_pressure, expected_boundary_pressure, pressure_bound);
      EXPECT_NEAR(oil_side_pressure, expected_boundary_pressure, pressure_bound);
      EXPECT_NEAR(water_side_pressure - oil_side_pressure, -connection.pressure_jump, 2.0 * pressure_bound);
    }
  }
  EXPECT_EQ(boundary_connection_count, kLayeredBoundaryPieceCount);
}

void CheckTwoLiquidsAtRest(std::unique_ptr<EquationScene> scene, double largest_cell_width, const Layers& layers) {
  CheckTwoLiquids(std::move(scene), largest_cell_width, layers, true);
}

TEST(PressureScenesGasAndTwoLiquids, TwoLiquidsAtRest_OneSizeLevel_PressureJumpsByOilWeightAcrossLayers) {
  CheckTwoLiquidsAtRest(BuildLayeredBoxScene(), 0.05, kFormulaLayers);
}

TEST(PressureScenesGasAndTwoLiquids, TwoLiquidsAtRest_TwoSizeLevels_PressureJumpsByOilWeightAcrossLayers) {
  CheckTwoLiquidsAtRest(BuildLayeredTwoSizeLevelScene(), 0.1, kFormulaLayers);
}

// The liquid share of the pieces between the highest cell of liquid and the air above it, the same in every column of a
// flat free surface (the mirror of the smoothing across the closed walls). Checks that there are `piece_count` of them
// (the columns under the top), that every one has the share of the first to 1e-12, and returns that share.
double ReadTopShare(const EquationScene& scene, std::size_t piece_count) {
  const std::size_t face_place_count =
      std::size_t{scene.test_grid.grid.counts().cell_blocks} * grid::kFacePlacesPerBlock;
  std::vector<double> shares;
  for (std::size_t place = 0; place < face_place_count; ++place) {
    const FacePieceGeometry& piece = scene.geometry.face_pieces->data()[place];
    const grid::FacePlaceIndex face = {.value = static_cast<std::uint32_t>(place)};
    const bool is_top_piece = piece.ends == FacePieceEnds::kLiquidToAir && grid::ToAxis(face) == Axis::kZ;
    if (is_top_piece) {
      shares.push_back(piece.liquid_share);
    }
  }
  EXPECT_EQ(shares.size(), piece_count);
  if (shares.empty()) {
    return 0.0;
  }
  for (const double share : shares) {
    EXPECT_NEAR(share, shares[0], 1e-12);
  }
  return shares[0];
}

// The two-liquid test on the public path of the stages, from particles, with the layers of the liquid the particles
// fill (BuildParticleLayers): the boundary entries have low_share 0.5, the connections of the boundary the face density
// of the two shares and the jump of a plane, which is sigma x its curvature: measured below 1e-15 1/m of curvature, so
// below sigma x 1e-9 Pa here too. The pressure and the velocity after are checked by the at-rest tests below.
TEST(PressureScenesGasAndTwoLiquids, TwoLiquidsFromParticles_OneSizeLevel_BoundaryShareIsHalf_JumpIsZero) {
  CheckTwoLiquids(BuildTwoLiquidParticleScene(BuildLayeredBoxGrid(RunOn::kCpu), 1), 0.05, BuildParticleLayers(), false);
}

TEST(PressureScenesGasAndTwoLiquids, TwoLiquidsFromParticles_TwoSizeLevels_BoundaryShareIsHalf_JumpIsZero) {
  CheckTwoLiquids(
      BuildTwoLiquidParticleScene(BuildLayeredTwoSizeLevelGrid(RunOn::kCpu), 2),
      0.1,
      BuildParticleLayers(),
      false
  );
}

// Oil over water at rest in the box of particles, the test of the formula fields on the public path: the pressure of
// every cell and the velocity after, at the bounds of the formula fields (0.06 Pa and 1e-6 m/s on one size level, 0.12
// Pa and 2e-6 m/s on two).
//
// The layers' top height is the field's flat height, not the top face of the highest cell: the smoothed distance of a
// flat free surface crosses 0 not at the face but at the centre of the highest cell of liquid plus `share` widths (the
// flat-surface error of design 55a: the liquid of the cells is a lattice, not a continuous liquid). That is a property
// of the field, the same in every column once the smoothing is mirrored across the closed walls, so the test reads it
// from the top pieces (every one has it to 1e-12) and checks it against the model's value (the model of the box of Task
// 55b: 0.456628 on one size level, 0.454890 on two with the coarse top cells) to 1e-6. Against 0.6 m the pressure of
// the layers would be off by 17 Pa on one size level, the flat error of the method (0.043 widths x 800 kg/m3 x g x w).
// Model, one size level: 7.3e-12 Pa and 1.1e-15 m/s.
TEST(PressureScenesGasAndTwoLiquids, TwoLiquidsFromParticles_OneSizeLevel_AtRest) {
  std::unique_ptr<EquationScene> scene = BuildTwoLiquidParticleScene(BuildLayeredBoxGrid(RunOn::kCpu), 1);
  ASSERT_NE(scene, nullptr);
  const double top_share = ReadTopShare(*scene, 64);
  EXPECT_NEAR(top_share, 0.456628, 1e-6);
  CheckTwoLiquidsAtRest(std::move(scene), 0.05, BuildParticleLayers(0.05, top_share));
}

TEST(PressureScenesGasAndTwoLiquids, TwoLiquidsFromParticles_TwoSizeLevels_AtRest) {
  std::unique_ptr<EquationScene> scene = BuildTwoLiquidParticleScene(BuildLayeredTwoSizeLevelGrid(RunOn::kCpu), 2);
  ASSERT_NE(scene, nullptr);
  const double top_share = ReadTopShare(*scene, 16);
  EXPECT_NEAR(top_share, 0.454890, 1e-6);
  CheckTwoLiquidsAtRest(std::move(scene), 0.1, BuildParticleLayers(0.1, top_share));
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
