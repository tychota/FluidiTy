// Compares the pressure formulas, coefficients and solves with the values the old tests state.
//
// Purpose: show that this module's pressure law, gas of a pocket, curvature, equations and solve agree with the code it
//   replaces on every case for which an old test of branch main writes a value down.
// Idea: each case of testing/pressure_main_comparison_cases.h is built with this module's own functions. A formula is
//   compared at 1e-12 relative to the old value (plus 1e-12 absolute where the old value is 0). A coefficient is
//   compared through the equations that BuildPressureEquations writes, and through the check of CheckFlowImbalance at
//   the old pressures, which must leave every cell within 1e-12 of balance. A solve is compared at twice the stopping
//   limit of the old test. The graphs of the old explicit cases are built on a mixed-size grid of this module with one
//   2 x 2 x 2 block of fine cells and up to three coarse cells beside it. The old values are supporting evidence only:
//   the old code was not built or run, and the header lists what its tests do not state.
// Used by: ctest, label cpu, tier functional

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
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
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/grid/touching_cells.h"
#include "fluidity/pressure/air_pocket_math.h"
#include "fluidity/pressure/flow_imbalance.h"
#include "fluidity/pressure/geometry_snapshot.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/liquid_surface.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_law.h"
#include "fluidity/pressure/pressure_solve.h"
#include "fluidity/pressure/surface_tension.h"
#include "fluidity/pressure/testing/held_values.h"
#include "fluidity/pressure/testing/pressure_main_comparison_cases.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

namespace old = main_comparison;

// clang-tidy: a test expands one branch for each EXPECT_ macro, so a loop of checks counts as complex.
// NOLINTBEGIN(readability-function-cognitive-complexity)

constexpr double kHeatRatio = 1.4;  // No unit. The old code's gas.

bool ComputeIsStated(double value) {
  return !std::isnan(value);
}

// Fails the calling test unless `actual` is within `tolerance` of `expected` plus `tolerance` times its size.
void CheckNearRelative(double actual, double expected, double tolerance, const std::string& quantity) {
  EXPECT_NEAR(actual, expected, tolerance * std::abs(expected) + tolerance) << quantity;
}

std::string ToName(std::string_view old_test, int source_line) {
  return std::string(old_test) + " (line " + std::to_string(source_line) + ")";
}

// ---- The pressure law ----

void CheckLawCase(const old::PressureLawCase& law_case) {
  SCOPED_TRACE(ToName(law_case.old_test, law_case.source_line));
  const PressureLaw law = {
      .kind = law_case.kind,
      .rest_density = law_case.rest_density,
      .rest_sound_speed = law_case.rest_sound_speed,
  };
  PressureLawState state;
  const PressureError error = ComputePressureLawState(law, law_case.pressure_above_atmosphere, &state);
  if (law_case.outcome == old::LawExpectation::kOutOfRange) {
    EXPECT_EQ(error, PressureError::kPressureLawOutOfRange);
    return;
  }
  ASSERT_EQ(error, PressureError::kNone);
  if (law_case.outcome == old::LawExpectation::kVolumeRatioAboveOne) {
    EXPECT_GT(state.volume_ratio, 1.0);
    return;
  }
  if (ComputeIsStated(law_case.expected_volume_ratio)) {
    CheckNearRelative(state.volume_ratio, law_case.expected_volume_ratio, old::kFormulaTolerance, "volume ratio");
  }
  if (ComputeIsStated(law_case.expected_density)) {
    CheckNearRelative(state.density, law_case.expected_density, old::kFormulaTolerance, "density");
  }
  if (ComputeIsStated(law_case.expected_bulk_stiffness)) {
    if (std::isinf(law_case.expected_bulk_stiffness)) {
      EXPECT_TRUE(std::isinf(state.bulk_stiffness));
    } else {
      CheckNearRelative(
          state.bulk_stiffness,
          law_case.expected_bulk_stiffness,
          old::kFormulaTolerance,
          "bulk stiffness"
      );
    }
  }
}

// ---- The gas of a pocket ----

void CheckGasCase(const old::GasPressureCase& gas_case) {
  SCOPED_TRACE(ToName(gas_case.old_test, gas_case.source_line));
  const double absolute_pressure =
      ComputeAirPocketPressure(gas_case.rest_volume, gas_case.rest_pressure, gas_case.volume, kHeatRatio);
  if (ComputeIsStated(gas_case.expected_absolute_pressure)) {
    CheckNearRelative(
        absolute_pressure,
        gas_case.expected_absolute_pressure,
        old::kFormulaTolerance,
        "absolute pressure"
    );
  }
  // The air end of a liquid cell holds the pocket's pressure above the atmosphere plus sigma times the curvature.
  const double boundary_pressure_above_atmosphere =
      absolute_pressure - gas_case.atmosphere_pressure + gas_case.surface_tension * gas_case.outward_curvature;
  if (ComputeIsStated(gas_case.expected_boundary_pressure_above_atmosphere)) {
    CheckNearRelative(
        boundary_pressure_above_atmosphere,
        gas_case.expected_boundary_pressure_above_atmosphere,
        old::kFormulaTolerance,
        "boundary gauge pressure"
    );
  }
  const double equivalent_radius = ComputeEquivalentRadius(gas_case.volume);
  if (ComputeIsStated(gas_case.expected_equivalent_radius)) {
    CheckNearRelative(
        equivalent_radius,
        gas_case.expected_equivalent_radius,
        old::kFormulaTolerance,
        "equivalent radius"
    );
  }
  if (ComputeIsStated(gas_case.expected_step_limit)) {
    CheckNearRelative(
        ComputeAirPocketStepLimit(equivalent_radius, gas_case.liquid_density, absolute_pressure, kHeatRatio),
        gas_case.expected_step_limit,
        old::kFormulaTolerance,
        "step limit"
    );
  }
}

void CheckGasMerge(const old::GasMergeCase& merge) {
  SCOPED_TRACE(ToName("SplitAndMergePreserveAdditivePolytropicInventory", merge.source_line));
  const double gas_amount = ComputeGasAmount(merge.first_volume, merge.first_pressure, kHeatRatio)
      + ComputeGasAmount(merge.second_volume, merge.second_pressure, kHeatRatio);
  // The merged pocket is the pocket whose rest volume is the two rest volumes together and whose rest pressure holds
  // the summed amount: amount = V p^(1 / heat_ratio).
  const double rest_volume = merge.first_volume + merge.second_volume;  // m3
  const double rest_pressure = std::pow(gas_amount / rest_volume, kHeatRatio);  // Pa
  const double merged_pressure = ComputeAirPocketPressure(rest_volume, rest_pressure, merge.merged_volume, kHeatRatio);
  CheckNearRelative(
      merged_pressure,
      old::ComputeMergedPressureOfMainTest(merge),
      old::kFormulaTolerance,
      "merged pressure"
  );
}

void CheckCapillaryStepLimit(const old::CapillaryStepLimitCase& limit_case) {
  SCOPED_TRACE(ToName("SharedLiquidInterfaceUsesSeriesResistanceAndOneJump", limit_case.source_line));
  const double cell_width = limit_case.cell_width;
  const double expected = std::sqrt(1800.0 * cell_width * cell_width * cell_width / (2.0 * std::numbers::pi));
  CheckNearRelative(
      ComputeSurfaceTensionStepLimit(
          limit_case.density_low,
          limit_case.density_high,
          limit_case.cell_width,
          limit_case.surface_tension
      ),
      expected,
      old::kFormulaTolerance,
      "capillary step limit"
  );
}

// ---- The curvature ----

void CheckCurvatureCase(const old::CurvatureCase& curvature_case) {
  SCOPED_TRACE(ToName(curvature_case.old_test, curvature_case.source_line));
  const old::CurvatureDistances distances = old::BuildCurvatureDistances(curvature_case);
  double curvature = 0;
  const PressureError error = ComputeSurfaceCurvature(
      distances.centre_distance,
      distances.distance.data(),
      curvature_case.cell_width,
      &curvature
  );
  ASSERT_EQ(error, PressureError::kNone);
  switch (curvature_case.field) {
    case old::CurvatureField::kPlane:
      EXPECT_NEAR(curvature, curvature_case.expected_curvature, curvature_case.allowed_error);
      break;
    case old::CurvatureField::kSphere:
      EXPECT_LT(std::abs(curvature / curvature_case.expected_curvature - 1.0), curvature_case.allowed_error)
          << "curvature " << curvature << " for radius " << curvature_case.radius_in_widths << " widths";
      break;
    case old::CurvatureField::kCapillaryLift:
      CheckNearRelative(curvature, curvature_case.expected_curvature, old::kFormulaTolerance, "curvature");
      break;
  }
  if (ComputeIsStated(curvature_case.expected_link_pressure)) {
    CheckNearRelative(
        curvature_case.ambient_pressure + curvature_case.surface_tension * curvature,
        curvature_case.expected_link_pressure,
        old::kFormulaTolerance,
        "pressure of the air end"
    );
  }
}

// ---- The scene of a graph ----

// A cell of a graph: its size level and coordinate on the grid, the liquid it holds and its law of squeeze.
struct Place {
  grid::SizeLevel size_level{};
  grid::CellCoord coord{};
};

struct GraphCell {
  Place at;
  double filled_volume = 0;  // m3.
  double mixture_density = 1;  // kg/m3.
  double bulk_stiffness = std::numeric_limits<double>::infinity();  // Pa.
  double carried_pressure = 0;  // Pa.
  double added_volume_rate = 0;  // m3/s.
};

// A face piece between two cells, with the flows written from `first` to `second`, whichever is the low end.
struct GraphPiece {
  Axis axis = Axis::kX;
  Place first;
  Place second;
  double open_area = 0;  // m2.
  double pressure_distance = 0;  // m.
  double liquid_flow_first_to_second = 0;  // m3/s before pressure through the open area.
  double solid_flow_first_to_second = 0;  // m3/s of solid through the piece.
};

struct GraphMaterialFace {
  std::size_t piece = 0;  // Index into the graph's pieces.
  double blocked_area = 0;  // m2.
  double face_mass = 0;  // kg.
  double velocity_first_to_second = 0;  // m/s before pressure.
};

struct GraphSpec {
  grid::CellCoord big_cell_count{};
  Vec3 split_low_corner{};
  Vec3 split_high_corner{};
  double step_duration = 0;  // s.
  std::vector<GraphCell> cells;
  std::vector<GraphPiece> pieces;
  std::vector<GraphMaterialFace> material_faces;
};

// The distance to the liquid surface, in m: z - 100, so every cell of the scene holds liquid before the graph's own
// values replace the geometry.
double ComputeDistanceBelowHundred(Vec3 position, const void* /*context*/) {
  return position.z - 100.0;
}

// The distance to the solids, in m: 1 everywhere, so no solid blocks any piece.
double ComputeDistanceToNoSolid(Vec3 /*position*/, const void* /*context*/) {
  return 1.0;
}

// The scene of a graph, with the places of its cells and pieces. Held by a unique_ptr, so the pointers inside stay
// valid.
struct GraphScene {
  std::unique_ptr<EquationScene> scene;
  std::vector<std::uint32_t> cell_places;  // By graph cell.
  std::vector<std::uint32_t> piece_places;  // By graph piece.
  std::vector<double> piece_signs;  // 1 when `first` is the low end of the piece along +axis, else -1.
  std::vector<BlockingMaterialFace> material_faces;  // Sorted by face_piece_index.
  std::vector<std::size_t> graph_face_of_input;  // The graph's material face of each entry of material_faces.
  std::vector<double> material_signs;  // By entry of material_faces.
};

// Finds the face piece of `axis` whose low cell is the place `low_cell` and whose high cell is `high_cell`; kNoIndex
// when the grid has none.
std::uint32_t
FindPieceOfCells(const grid::GridTables& tables, Axis axis, std::uint32_t low_cell, std::uint32_t high_cell) {
  const grid::CellFacePieces pieces = grid::FindFacePieces(tables, grid::CellPlaceIndex{.value = low_cell});
  for (int index = 0; index < pieces.count; ++index) {
    const grid::FacePlaceIndex face = pieces.faces[index];
    const bool is_match = grid::ToAxis(face) == axis && grid::FindCellLow(tables, face).value == low_cell
        && grid::FindCellHigh(tables, face).value == high_cell;
    if (is_match) {
      return face.value;
    }
  }
  return grid::kNoIndex;
}

std::uint32_t FindCellPlaceOf(const grid::GridTables& tables, const Place& place) {
  return grid::FindCellPlace(tables, grid::ToCellId(place.size_level, place.coord)).value;
}

// Finds the cell and piece places of the graph in the grid. False, with the failure reported, when one is missing.
bool FindPlacesOfGraph(const GraphSpec& spec, GraphScene& built) {
  const grid::GridTables tables = built.scene->test_grid.grid.tables(RunOn::kCpu);
  for (const GraphCell& cell : spec.cells) {
    const std::uint32_t place = FindCellPlaceOf(tables, cell.at);
    if (place == grid::kNoIndex) {
      ADD_FAILURE() << "a cell of the graph is not a cell of the grid";
      return false;
    }
    built.cell_places.push_back(place);
  }
  for (const GraphPiece& piece : spec.pieces) {
    const std::uint32_t first = FindCellPlaceOf(tables, piece.first);
    const std::uint32_t second = FindCellPlaceOf(tables, piece.second);
    if (first == grid::kNoIndex || second == grid::kNoIndex) {
      ADD_FAILURE() << "an end of a piece of the graph is not a cell of the grid";
      return false;
    }
    std::uint32_t place = FindPieceOfCells(tables, piece.axis, first, second);
    double sign = 1.0;
    if (place == grid::kNoIndex) {
      place = FindPieceOfCells(tables, piece.axis, second, first);
      sign = -1.0;
    }
    if (place == grid::kNoIndex) {
      ADD_FAILURE() << "a face piece of the graph is not a face piece of the grid";
      return false;
    }
    built.piece_places.push_back(place);
    built.piece_signs.push_back(sign);
  }
  return true;
}

// Writes the graph into the geometry arrays and the arrays of EquationSceneArrays: every active cell is air with no
// open piece but the listed cells and pieces.
void WriteGraphIntoScene(const GraphSpec& spec, GraphScene& built) {
  EquationScene& scene = *built.scene;
  const grid::GridTables tables = scene.test_grid.grid.tables(RunOn::kCpu);
  PressureArrays& arrays = ToPressureArrays(*scene.held.buffers);
  const std::size_t cell_place_count = std::size_t{tables.block_count} * grid::kCellPlacesPerBlock;
  for (std::size_t place = 0; place < cell_place_count; ++place) {
    if (tables.cell_states[place] != grid::CellState::kActive) {
      continue;
    }
    const double width = grid::ComputeCellWidth(
        tables.frame,
        grid::ToSizeLevel(tables, grid::ToCellBlockIndex(grid::CellPlaceIndex{static_cast<std::uint32_t>(place)}))
    );
    const double volume = width * width * width;
    arrays.cell_geometry.data()[place] = CellGeometry{
        .distance_to_surface = 1.0,
        .filled_volume = 0.0,
        .air_volume = volume,
        .open_volume = volume,
        .content = CellContent::kAir,
    };
    scene.arrays.mixture_density.data()[place] = 1.0;
  }
  const std::size_t face_place_count = std::size_t{tables.block_count} * grid::kFacePlacesPerBlock;
  for (std::size_t place = 0; place < face_place_count; ++place) {
    arrays.face_piece_geometry.data()[place] = FacePieceGeometry{};
  }
  for (std::size_t index = 0; index < spec.cells.size(); ++index) {
    const GraphCell& cell = spec.cells[index];
    const std::uint32_t place = built.cell_places[index];
    const double width = grid::ComputeCellWidth(
        tables.frame,
        grid::ToSizeLevel(tables, grid::ToCellBlockIndex(grid::CellPlaceIndex{place}))
    );
    const double volume = width * width * width;
    arrays.cell_geometry.data()[place] = CellGeometry{
        .distance_to_surface = -0.5 * width,
        .filled_volume = cell.filled_volume,
        .air_volume = volume - cell.filled_volume,
        .open_volume = volume,
        .content = CellContent::kLiquid,
    };
    scene.arrays.mixture_density.data()[place] = cell.mixture_density;
    scene.arrays.bulk_stiffness.data()[place] = cell.bulk_stiffness;
    scene.arrays.carried_pressure.data()[place] = cell.carried_pressure;
    scene.arrays.added_volume_rate.data()[place] = cell.added_volume_rate;
  }
  for (std::size_t index = 0; index < spec.pieces.size(); ++index) {
    const GraphPiece& piece = spec.pieces[index];
    const std::uint32_t place = built.piece_places[index];
    const double sign = built.piece_signs[index];
    arrays.face_piece_geometry.data()[place] = FacePieceGeometry{
        .open_area = piece.open_area,
        .solid_volume_rate = sign * piece.solid_flow_first_to_second,
        .pressure_distance = piece.pressure_distance,
    };
    if (piece.open_area > 0.0) {
      scene.arrays.velocity_before_pressure.data()[place] = sign * piece.liquid_flow_first_to_second / piece.open_area;
    }
  }
  scene.arrays.surface_tension_with_air = 0.0;
  scene.arrays.lightest_density = 1.0;
}

// Fills the list of blocking-material faces, sorted by face piece.
void WriteMaterialFacesOfGraph(const GraphSpec& spec, GraphScene& built) {
  std::vector<std::size_t> graph_faces(spec.material_faces.size());
  for (std::size_t face = 0; face < graph_faces.size(); ++face) {
    graph_faces[face] = face;
  }
  const auto place_of_face = [&](std::size_t face) {
    return built.piece_places[spec.material_faces[face].piece];
  };
  std::ranges::sort(graph_faces, [&](std::size_t first, std::size_t second) {
    return place_of_face(first) < place_of_face(second);
  });
  for (const std::size_t graph_face : graph_faces) {
    const GraphMaterialFace& face = spec.material_faces[graph_face];
    const double sign = built.piece_signs[face.piece];
    built.graph_face_of_input.push_back(graph_face);
    built.material_signs.push_back(sign);
    built.material_faces.push_back({
        .face_piece_index = {.value = place_of_face(graph_face)},
        .material_set = 0,
        .blocked_area = face.blocked_area,
        .face_mass = face.face_mass,
        .velocity_before_pressure = sign * face.velocity_first_to_second,
        .coverage_volume_rate = 0.0,
    });
  }
}

std::unique_ptr<GraphScene> BuildGraphScene(const GraphSpec& spec) {
  const contact::DomainBox split_box = {.low_corner = spec.split_low_corner, .high_corner = spec.split_high_corner};
  auto built_grid = BuildTwoLevelGrid(RunOn::kCpu, {.x = 0.0, .y = 0.0, .z = 0.0}, 0.5, spec.big_cell_count, split_box);
  if (!built_grid.has_value()) {
    ADD_FAILURE() << "the grid of the graph did not build";
    return nullptr;
  }
  auto built = std::make_unique<GraphScene>();
  built->scene = std::make_unique<EquationScene>(std::move(*built_grid));
  EquationScene& scene = *built->scene;
  const grid::StaggeredGrid& staggered_grid = scene.test_grid.grid;
  auto surface = BuildSurfaceFromFunction(staggered_grid, ComputeDistanceBelowHundred, nullptr, 0.0);
  auto solid = BuildSolidFromFunction(staggered_grid, ComputeDistanceToNoSolid, nullptr, nullptr);
  const std::uint32_t block_count = staggered_grid.counts().cell_blocks;
  const BufferSizes sizes = {
      .max_cells = block_count * 64,
      .max_face_pieces = block_count * 240,
      .max_corners = block_count * 125,
      .max_air_pockets = 1,
      .max_free_solids = 1,
      .max_free_solid_pushes = 64,
      .size_level_count = 2,
      .max_blocking_material_faces = static_cast<std::uint32_t>(spec.material_faces.size()),
      .max_sealed_gas_blobs = 0,
  };
  auto held = BuildHeldPressureBuffers(sizes, RunOn::kCpu);
  auto arrays = BuildEquationSceneArrays(staggered_grid);
  if (!surface.has_value() || !solid.has_value() || !held.has_value() || !arrays.has_value()) {
    ADD_FAILURE() << "an array of the graph did not build";
    return nullptr;
  }
  scene.surface = std::move(*surface);
  scene.solid = std::move(*solid);
  scene.held = std::move(*held);
  scene.arrays = std::move(*arrays);
  const LiquidSurfaceInputs surface_inputs = {
      .grid = &staggered_grid,
      .blocks = staggered_grid.all_blocks(),
      .distance_to_surface = scene.surface.distances(),
      .solids = scene.solid.coverage(),
      .step_start_time = 0.0,
      .step_duration = spec.step_duration,
      .step_try = kEquationStepTry,
  };
  const std::expected<GeometrySnapshot, PressureFailure> geometry =
      FindLiquidSurface(surface_inputs, *scene.held.buffers);
  if (!geometry.has_value()) {
    ADD_FAILURE() << "the liquid geometry did not build";
    return nullptr;
  }
  scene.geometry = *geometry;
  if (!FindPlacesOfGraph(spec, *built)) {
    return nullptr;
  }
  WriteGraphIntoScene(spec, *built);
  WriteMaterialFacesOfGraph(spec, *built);
  return built;
}

// What one solve of a graph wrote, by graph cell, piece and material face, and the equations it came from.
struct GraphSolution {
  std::vector<double> pressure;  // Pa, by graph cell.
  std::vector<double> flow_first_to_second;  // m3/s after pressure through the open area, by graph piece.
  std::vector<double> velocity_first_to_second;  // m/s after pressure, by graph piece.
  std::vector<double> material_velocity_first_to_second;  // m/s after pressure, by graph material face.
};

std::optional<GraphSolution> SolveGraph(const GraphSpec& spec, GraphScene& built) {
  EquationScene& scene = *built.scene;
  EquationInputs inputs = scene.inputs();
  inputs.geometry.step_duration = spec.step_duration;
  inputs.blocking_material_faces = std::span<const BlockingMaterialFace>(built.material_faces);
  const std::expected<PressureEquations, PressureFailure> equations =
      BuildPressureEquations(inputs, *scene.held.buffers);
  if (!equations.has_value()) {
    ADD_FAILURE() << "the equations did not build, error " << static_cast<int>(equations.error().error);
    return std::nullopt;
  }
  auto pressure = BuildHeldCellValues<double>(scene.test_grid.grid, 0.0);
  auto velocity = BuildHeldFaceValues<double>(scene.test_grid.grid, 0.0);
  if (!pressure.has_value() || !velocity.has_value()) {
    ADD_FAILURE() << "an output array did not build";
    return std::nullopt;
  }
  std::vector<double> material_velocity(spec.material_faces.size(), 0.0);
  SolvedArrays outputs = {
      .pressure = &pressure->values,
      .velocity_after_pressure = &velocity->values,
      .blocking_material_velocity_after_pressure = std::span<double>(material_velocity),
  };
  const SolveSettings settings;
  const std::expected<SolveResult, PressureFailure> result =
      SolvePressure(*equations, settings, nullptr, outputs, *scene.held.buffers);
  if (!result.has_value()) {
    ADD_FAILURE() << "the solve failed, error " << static_cast<int>(result.error().error) << ", magnitude "
                  << result.error().magnitude << ", limit " << result.error().limit;
    return std::nullopt;
  }
  GraphSolution solution;
  for (const std::uint32_t place : built.cell_places) {
    solution.pressure.push_back(pressure->values.data()[place]);
  }
  for (std::size_t index = 0; index < spec.pieces.size(); ++index) {
    const double along_axis = velocity->values.data()[built.piece_places[index]];
    const double first_to_second = built.piece_signs[index] * along_axis;
    solution.velocity_first_to_second.push_back(first_to_second);
    solution.flow_first_to_second.push_back(spec.pieces[index].open_area * first_to_second);
  }
  solution.material_velocity_first_to_second.resize(spec.material_faces.size(), 0.0);
  for (std::size_t input = 0; input < built.graph_face_of_input.size(); ++input) {
    solution.material_velocity_first_to_second[built.graph_face_of_input[input]] =
        built.material_signs[input] * material_velocity[input];
  }
  return solution;
}

// The equation of the cell at `cell_place`, null when it has none.
const CellEquation*
FindEquationOfCell(const GraphScene& built, const PressureEquations& equations, std::uint32_t cell_place) {
  PressureArrays& arrays = ToPressureArrays(*built.scene->held.buffers);
  for (std::uint32_t index = 0; index < equations.equation_count; ++index) {
    if (arrays.cell_equations.data()[index].cell_index.value == cell_place) {
      return &arrays.cell_equations.data()[index];
    }
  }
  return nullptr;
}

// ---- The two-cell graphs ----

struct TwoCellRun {
  TwoCellFixture fixture;
  PressureEquations equations;
};

std::optional<TwoCellRun> BuildTwoCellRun(int fixture_number) {
  std::expected<TwoCellFixture, PressureFailure> built = BuildTwoCellFixture(fixture_number);
  if (!built.has_value()) {
    ADD_FAILURE() << "the fixture did not build";
    return std::nullopt;
  }
  TwoCellRun run;
  run.fixture = std::move(*built);
  EquationScene& scene = *run.fixture.scene;
  const std::expected<PressureEquations, PressureFailure> equations =
      BuildPressureEquations(scene.inputs(), *scene.held.buffers);
  if (!equations.has_value()) {
    ADD_FAILURE() << "the equations did not build";
    return std::nullopt;
  }
  run.equations = *equations;
  return run;
}

void CheckTwoCellCoefficients(const old::TwoCellCase& two_cell_case) {
  SCOPED_TRACE(ToName(two_cell_case.old_test, two_cell_case.source_line));
  std::optional<TwoCellRun> run = BuildTwoCellRun(two_cell_case.fixture);
  ASSERT_TRUE(run.has_value());
  PressureArrays& arrays = ToPressureArrays(*run->fixture.scene->held.buffers);
  if (ComputeIsStated(two_cell_case.expected_solid_flow_into_cells_total)) {
    double flow_before_pressure_total = 0;
    for (std::uint32_t index = 0; index < run->equations.equation_count; ++index) {
      flow_before_pressure_total += arrays.cell_equations.data()[index].flow_imbalance_before_pressure;
    }
    CheckNearRelative(
        flow_before_pressure_total,
        two_cell_case.expected_solid_flow_into_cells_total,
        old::kFormulaTolerance,
        "inward wall flux"
    );
  }
  if (ComputeIsStated(two_cell_case.expected_added_volume_rate_of_large)) {
    const CellEquation* large = nullptr;
    for (std::uint32_t index = 0; index < run->equations.equation_count; ++index) {
      if (arrays.cell_equations.data()[index].cell_index.value == run->fixture.large_cell.value) {
        large = &arrays.cell_equations.data()[index];
      }
    }
    ASSERT_NE(large, nullptr);
    CheckNearRelative(
        large->added_volume_rate,
        two_cell_case.expected_added_volume_rate_of_large,
        old::kFormulaTolerance,
        "added volume rate of the large cell"
    );
  }
  for (std::uint32_t index = 0; index < run->equations.connection_count; ++index) {
    const CellConnection& connection = arrays.connections.data()[index];
    if (connection.face_piece_index.value != run->fixture.large_small_face.value) {
      continue;
    }
    if (ComputeIsStated(two_cell_case.expected_solid_flow_through_large_small)) {
      CheckNearRelative(
          connection.solid_volume_rate,
          two_cell_case.expected_solid_flow_through_large_small,
          old::kFormulaTolerance,
          "solid flow through the large-small piece"
      );
    }
    if (ComputeIsStated(two_cell_case.expected_open_area_of_large_small)) {
      CheckNearRelative(
          connection.open_area,
          two_cell_case.expected_open_area_of_large_small,
          old::kFormulaTolerance,
          "open area of the large-small piece"
      );
    }
  }
}

// The pressures of the old test, put into the cells of the fixture, give its velocities and no volume error.
void CheckTwoCellAtOldPressures(const old::TwoCellCase& two_cell_case) {
  SCOPED_TRACE(ToName(two_cell_case.old_test, two_cell_case.source_line));
  std::optional<TwoCellRun> run = BuildTwoCellRun(two_cell_case.fixture);
  ASSERT_TRUE(run.has_value());
  EquationScene& scene = *run->fixture.scene;
  std::optional<HeldCellValues<double>> pressure = BuildHeldCellValues<double>(scene.test_grid.grid, 0.0);
  std::optional<HeldFaceValues<double>> velocity = BuildHeldFaceValues<double>(scene.test_grid.grid, 0.0);
  ASSERT_TRUE(pressure.has_value() && velocity.has_value());
  pressure->values.data()[run->fixture.large_cell.value] = two_cell_case.pressure_in_large;
  pressure->values.data()[run->fixture.small_cell.value] = two_cell_case.pressure_in_small;
  ASSERT_TRUE(ApplyPressure(run->equations, pressure->values, velocity->values).has_value());
  CheckNearRelative(
      velocity->values.data()[run->fixture.large_small_face.value],
      two_cell_case.large_small_velocity,
      old::kFormulaTolerance,
      "velocity through the large-small piece"
  );
  // The outlet lies on the low Y side of the small cell here; the old outlet lay on its high side. The speed out of the
  // cell is the same: -velocity along +y here.
  CheckNearRelative(
      -velocity->values.data()[run->fixture.outlet_face.value],
      two_cell_case.outlet_outward_speed,
      old::kFormulaTolerance,
      "speed out of the outlet"
  );
  const SolveSettings strict = {.max_volume_error_rate = old::kFormulaTolerance};
  const std::expected<FlowImbalanceReport, PressureFailure> report =
      CheckFlowImbalance(run->equations, pressure->values, velocity->values, strict, *scene.held.buffers);
  EXPECT_TRUE(report.has_value()) << "a cell is not balanced at the old pressures";
}

void CheckTwoCellSolve(const old::TwoCellCase& two_cell_case) {
  SCOPED_TRACE(ToName(two_cell_case.old_test, two_cell_case.source_line));
  std::optional<TwoCellRun> run = BuildTwoCellRun(two_cell_case.fixture);
  ASSERT_TRUE(run.has_value());
  EquationScene& scene = *run->fixture.scene;
  std::optional<HeldCellValues<double>> pressure = BuildHeldCellValues<double>(scene.test_grid.grid, 7777.0);
  std::optional<HeldFaceValues<double>> velocity = BuildHeldFaceValues<double>(scene.test_grid.grid, 7777.0);
  ASSERT_TRUE(pressure.has_value() && velocity.has_value());
  SolvedArrays outputs = {.pressure = &pressure->values, .velocity_after_pressure = &velocity->values};
  const SolveSettings settings;
  const auto result = SolvePressure(run->equations, settings, nullptr, outputs, *scene.held.buffers);
  ASSERT_TRUE(result.has_value());
  const double limit = 2.0 * old::kOldTwoCellPressureLimit;  // Pa and m/s
  EXPECT_NEAR(pressure->values.data()[run->fixture.large_cell.value], two_cell_case.pressure_in_large, limit);
  EXPECT_NEAR(pressure->values.data()[run->fixture.small_cell.value], two_cell_case.pressure_in_small, limit);
  EXPECT_NEAR(velocity->values.data()[run->fixture.large_small_face.value], two_cell_case.large_small_velocity, limit);
  EXPECT_NEAR(-velocity->values.data()[run->fixture.outlet_face.value], two_cell_case.outlet_outward_speed, limit);
}

// ---- The explicit graphs ----

// The graph of one old explicit case on a grid of 3 x 3 x 3 big cells of 1 m whose middle cell is split into the block
// of 8 fine cells of 0.5 m. Graph cell k below plane_count is a coarse cell on the face of the block normal to axes[k];
// graph cell plane_count + f is the fine cell f.
GraphSpec BuildExplicitGraph(const old::ExplicitGraphCase& graph_case) {
  GraphSpec spec;
  spec.big_cell_count = {.x = 3, .y = 3, .z = 3};
  spec.split_low_corner = {.x = 1.0, .y = 1.0, .z = 1.0};
  spec.split_high_corner = {.x = 2.0, .y = 2.0, .z = 2.0};
  spec.step_duration = 1.0;
  const auto fine_place = [](std::size_t fine) {
    return Place{
        .size_level = grid::SizeLevel{1},
        .coord = {
            .x = static_cast<std::int32_t>(2 + (fine / 4)),
            .y = static_cast<std::int32_t>(2 + ((fine / 2) % 2)),
            .z = static_cast<std::int32_t>(2 + (fine % 2)),
        },
    };
  };
  std::vector<Place> coarse_places;
  for (std::size_t coarse = 0; coarse < graph_case.plane_count; ++coarse) {
    std::array<std::int32_t, 3> coord = {1, 1, 1};
    coord[graph_case.axes[coarse]] = graph_case.reversed ? 2 : 0;
    coarse_places.push_back({.size_level = grid::SizeLevel{0}, .coord = {.x = coord[0], .y = coord[1], .z = coord[2]}});
    spec.cells.push_back({.at = coarse_places.back(), .filled_volume = old::kExplicitGraphCoarseVolume});
  }
  for (std::size_t fine = 0; fine < 8; ++fine) {
    spec.cells.push_back({.at = fine_place(fine), .filled_volume = old::kExplicitGraphFineVolume});
  }
  const std::array<Axis, 3> axis_of_index = {Axis::kX, Axis::kY, Axis::kZ};
  for (std::size_t coarse = 0; coarse < graph_case.plane_count; ++coarse) {
    const std::size_t normal_bit = std::size_t{1} << (2 - graph_case.axes[coarse]);
    std::size_t face_piece_number = 0;
    for (std::size_t fine = 0; fine < 8; ++fine) {
      if (((fine & normal_bit) != 0) == graph_case.reversed) {
        spec.pieces.push_back({
            .axis = axis_of_index[graph_case.axes[coarse]],
            .first = coarse_places[coarse],
            .second = fine_place(fine),
            .open_area = old::kExplicitGraphFaceArea,
            .pressure_distance = old::kExplicitGraphCoarseFineDistance,
            .liquid_flow_first_to_second = old::kExplicitGraphFluxes[face_piece_number++],
        });
      }
    }
  }
  for (std::size_t tail = 0; tail < 8; ++tail) {
    for (std::size_t head = tail + 1; head < 8; ++head) {
      const std::size_t differing_bits = tail ^ head;
      if (differing_bits != 1 && differing_bits != 2 && differing_bits != 4) {
        continue;
      }
      Axis axis = Axis::kZ;
      if (differing_bits == 4) {
        axis = Axis::kX;
      } else if (differing_bits == 2) {
        axis = Axis::kY;
      }
      spec.pieces.push_back({
          .axis = axis,
          .first = fine_place(tail),
          .second = fine_place(head),
          .open_area = old::kExplicitGraphFaceArea,
          .pressure_distance = old::kExplicitGraphFineFineDistance,
      });
    }
  }
  return spec;
}

void CheckExplicitGraph(const old::ExplicitGraphCase& graph_case) {
  SCOPED_TRACE(
      "explicit graph with " + std::to_string(graph_case.plane_count) + " coarse cells, reversed "
      + std::to_string(graph_case.reversed) + ", axes " + std::to_string(graph_case.axes[0])
      + std::to_string(graph_case.axes[1]) + std::to_string(graph_case.axes[2])
  );
  const GraphSpec spec = BuildExplicitGraph(graph_case);
  const std::size_t cell_count = spec.cells.size();
  // The right sides: the flow before pressure of each cell. At the constant pressure of the old test the old graph has
  // a loss of 0.25 m3/s for each m3 of a coarse cell and -0.25 m3/s of loss in the fine cells together for each
  // coarse cell.
  {
    std::unique_ptr<GraphScene> built = BuildGraphScene(spec);
    ASSERT_NE(built, nullptr);
    EquationScene& scene = *built->scene;
    EquationInputs inputs = scene.inputs();
    inputs.geometry.step_duration = spec.step_duration;
    const std::expected<PressureEquations, PressureFailure> equations =
        BuildPressureEquations(inputs, *scene.held.buffers);
    ASSERT_TRUE(equations.has_value());
    ASSERT_EQ(equations->equation_count, cell_count);
    double fine_inflow = 0;
    for (std::size_t cell = 0; cell < cell_count; ++cell) {
      const CellEquation* equation = FindEquationOfCell(*built, *equations, built->cell_places[cell]);
      ASSERT_NE(equation, nullptr);
      if (cell < graph_case.plane_count) {
        CheckNearRelative(
            equation->flow_imbalance_before_pressure / old::kExplicitGraphCoarseVolume,
            -old::kExplicitGraphCoarseOutflowPerVolume,
            old::kFormulaTolerance,
            "outflow per volume of a coarse cell"
        );
      } else {
        fine_inflow += equation->flow_imbalance_before_pressure;
      }
    }
    CheckNearRelative(
        fine_inflow,
        -old::kExplicitGraphFineOutflowPerPlane * static_cast<double>(graph_case.plane_count),
        old::kFormulaTolerance,
        "flow into the fine cells together"
    );
  }
  // The coefficients: at the reference pressures of the old test every cell balances within 1e-12.
  std::vector<double> oracle_flows(spec.pieces.size(), 0.0);
  {
    std::unique_ptr<GraphScene> built = BuildGraphScene(spec);
    ASSERT_NE(built, nullptr);
    EquationScene& scene = *built->scene;
    EquationInputs inputs = scene.inputs();
    inputs.geometry.step_duration = spec.step_duration;
    const std::expected<PressureEquations, PressureFailure> equations =
        BuildPressureEquations(inputs, *scene.held.buffers);
    ASSERT_TRUE(equations.has_value());
    auto pressure = BuildHeldCellValues<double>(scene.test_grid.grid, 0.0);
    auto velocity = BuildHeldFaceValues<double>(scene.test_grid.grid, 0.0);
    ASSERT_TRUE(pressure.has_value() && velocity.has_value());
    // ApplyPressure adds the change of the pressure to the velocity it is given: start from the velocity before
    // pressure.
    const std::size_t face_place_count =
        std::size_t{scene.test_grid.grid.counts().cell_blocks} * grid::kFacePlacesPerBlock;
    for (std::size_t place = 0; place < face_place_count; ++place) {
      velocity->values.data()[place] = scene.arrays.velocity_before_pressure.data()[place];
    }
    for (std::size_t cell = 0; cell < cell_count; ++cell) {
      pressure->values.data()[built->cell_places[cell]] = graph_case.reference_pressure[cell];
    }
    ASSERT_TRUE(ApplyPressure(*equations, pressure->values, velocity->values).has_value());
    const SolveSettings strict = {.max_volume_error_rate = old::kExplicitGraphBalanceLimit};
    const std::expected<FlowImbalanceReport, PressureFailure> report =
        CheckFlowImbalance(*equations, pressure->values, velocity->values, strict, *scene.held.buffers);
    EXPECT_TRUE(report.has_value()) << "a cell is not balanced at the old reference pressures";
    for (std::size_t piece = 0; piece < spec.pieces.size(); ++piece) {
      oracle_flows[piece] = spec.pieces[piece].open_area * built->piece_signs[piece]
          * velocity->values.data()[built->piece_places[piece]];
    }
  }
  // The solve: pressures after removing the blob's offset within twice the old limit, and every flow within twice the
  // old flow limit of the flow the old pressures give.
  std::unique_ptr<GraphScene> built = BuildGraphScene(spec);
  ASSERT_NE(built, nullptr);
  const std::optional<GraphSolution> solution = SolveGraph(spec, *built);
  ASSERT_TRUE(solution.has_value());
  double largest_pressure_difference = 0;
  for (std::size_t cell = 0; cell < cell_count; ++cell) {
    const double solved = solution->pressure[cell] - solution->pressure[0];
    const double expected = graph_case.reference_pressure[cell] - graph_case.reference_pressure[0];
    largest_pressure_difference = std::max(largest_pressure_difference, std::abs(solved - expected));
  }
  double largest_flow_difference = 0;
  for (std::size_t piece = 0; piece < spec.pieces.size(); ++piece) {
    largest_flow_difference =
        std::max(largest_flow_difference, std::abs(solution->flow_first_to_second[piece] - oracle_flows[piece]));
  }
  std::cout << "explicit graph, " << graph_case.plane_count << " coarse cells, reversed " << graph_case.reversed
            << ": largest pressure difference " << largest_pressure_difference << " Pa, largest flow difference "
            << largest_flow_difference << " m3/s\n";
  EXPECT_LE(largest_pressure_difference, 2.0 * old::kOldExplicitPressureLimit);
  EXPECT_LE(largest_flow_difference, 2.0 * old::kOldExplicitFlowLimit);
}

// ---- The single compressible cell ----

void CheckSingleCell(const old::SingleCellCase& single_case) {
  SCOPED_TRACE(ToName(single_case.old_test, single_case.source_line));
  GraphSpec spec;
  spec.big_cell_count = {.x = 3, .y = 3, .z = 3};
  spec.split_low_corner = {.x = 100.0, .y = 100.0, .z = 100.0};
  spec.split_high_corner = {.x = 100.0, .y = 100.0, .z = 100.0};
  spec.step_duration = 1.0;
  const Place cell = {.size_level = grid::SizeLevel{0}, .coord = {.x = 1, .y = 1, .z = 1}};
  GraphCell liquid = {.at = cell, .filled_volume = 1.0, .bulk_stiffness = 2.0, .carried_pressure = 4.0};
  if (single_case.added_as_solid_flow) {
    spec.pieces.push_back({
        .axis = Axis::kX,
        .first = {.size_level = grid::SizeLevel{0}, .coord = {.x = 0, .y = 1, .z = 1}},
        .second = cell,
        .open_area = 0.0,
        .pressure_distance = 1.0,
        .solid_flow_first_to_second = 0.5,
    });
  } else {
    liquid.added_volume_rate = 0.5;
  }
  spec.cells.push_back(liquid);
  std::unique_ptr<GraphScene> built = BuildGraphScene(spec);
  ASSERT_NE(built, nullptr);
  const std::optional<GraphSolution> solution = SolveGraph(spec, *built);
  ASSERT_TRUE(solution.has_value());
  EXPECT_NEAR(solution->pressure[0], single_case.expected_pressure, 2.0 * old::kOldTwoCellPressureLimit);
}

// ---- The planar snow solve ----

// The chain of the old snow test as a graph: `cell_count` liquid cells of 1 m along +x from the cell {1, 1, 1}, the
// snow as one blocking-material face on the piece at the chain's end, and an outlet to air at the other end.
GraphSpec BuildSnowGraph(const old::SnowSolveCase& snow_case) {
  constexpr double kCellWidth = 1.0;  // m
  GraphSpec spec;
  spec.big_cell_count = {.x = 5, .y = 3, .z = 3};
  spec.split_low_corner = {.x = 100.0, .y = 100.0, .z = 100.0};
  spec.split_high_corner = {.x = 100.0, .y = 100.0, .z = 100.0};
  spec.step_duration = 0.125;
  const auto place_at = [](int x) {
    return Place{.size_level = grid::SizeLevel{0}, .coord = {.x = x, .y = 1, .z = 1}};
  };
  for (int x = 1; x <= snow_case.cell_count; ++x) {
    spec.cells.push_back({.at = place_at(x), .filled_volume = kCellWidth * kCellWidth * kCellWidth});
  }
  const auto open_piece = [&](int low_x) {
    return GraphPiece{
        .axis = Axis::kX,
        .first = place_at(low_x),
        .second = place_at(low_x + 1),
        .open_area = kCellWidth * kCellWidth,
        .pressure_distance = kCellWidth,
    };
  };
  for (int x = 1; x < snow_case.cell_count; ++x) {
    spec.pieces.push_back(open_piece(x));
  }
  const int snow_low_x = snow_case.snow_at_low_end ? 0 : snow_case.cell_count;
  const int outlet_low_x = snow_case.snow_at_low_end ? snow_case.cell_count : 0;
  spec.pieces.push_back(open_piece(outlet_low_x));
  GraphPiece snow_piece = open_piece(snow_low_x);
  snow_piece.open_area = 0.0;
  spec.pieces.push_back(snow_piece);
  spec.material_faces.push_back({
      .piece = spec.pieces.size() - 1,
      .blocked_area = kCellWidth * kCellWidth,
      .face_mass = snow_case.snow_mass,
      .velocity_first_to_second = snow_case.incoming_velocity,
  });
  return spec;
}

void CheckSnowSolve(const old::SnowSolveCase& snow_case) {
  SCOPED_TRACE(ToName(snow_case.old_test, snow_case.source_line));
  const GraphSpec spec = BuildSnowGraph(snow_case);
  std::unique_ptr<GraphScene> built = BuildGraphScene(spec);
  ASSERT_NE(built, nullptr);
  const std::optional<GraphSolution> solution = SolveGraph(spec, *built);
  ASSERT_TRUE(solution.has_value());
  const double limit = 2.0 * snow_case.tolerance;
  // The material's velocity after pressure along +x, and the impulse the pressure gives it: face_mass (u - u*).
  const double material_velocity = solution->material_velocity_first_to_second[0];
  EXPECT_NEAR(material_velocity, snow_case.expected_material_velocity, limit);
  EXPECT_NEAR(
      snow_case.snow_mass * (material_velocity - snow_case.incoming_velocity),
      snow_case.expected_impulse_on_snow,
      limit
  );
  const std::size_t snow_end_cell = snow_case.snow_at_low_end ? 0 : spec.cells.size() - 1;
  const std::size_t outlet_end_cell = snow_case.snow_at_low_end ? spec.cells.size() - 1 : 0;
  EXPECT_NEAR(solution->pressure[snow_end_cell], snow_case.expected_pressure_at_snow_end, limit);
  EXPECT_NEAR(solution->pressure[outlet_end_cell], snow_case.expected_pressure_at_outlet_end, limit);
  // The outlet piece is the second last piece of the list. A piece listed with its lower cell first has the velocity
  // along +x; the speed out of the chain is that velocity at the high end and its negative at the low end.
  const double outlet_velocity_along_x = solution->velocity_first_to_second[spec.pieces.size() - 2];
  EXPECT_NEAR(
      snow_case.snow_at_low_end ? outlet_velocity_along_x : -outlet_velocity_along_x,
      snow_case.expected_outlet_speed,
      limit
  );
}

// ---- The tests ----

TEST(MainComparison, CoefficientsAndSolves_MatchTheValuesMainExpects) {
  for (const old::PressureLawCase& law_case : old::BuildPressureLawCases()) {
    CheckLawCase(law_case);
  }
  for (const old::GasPressureCase& gas_case : old::BuildGasPressureCases()) {
    CheckGasCase(gas_case);
  }
  CheckGasMerge(old::kGasMergeCase);
  CheckCapillaryStepLimit(old::kCapillaryStepLimitCase);
  for (const old::CurvatureCase& curvature_case : old::BuildCurvatureCases()) {
    CheckCurvatureCase(curvature_case);
  }
  for (const old::TwoCellCase& two_cell_case : old::kTwoCellCases) {
    CheckTwoCellCoefficients(two_cell_case);
    CheckTwoCellAtOldPressures(two_cell_case);
    CheckTwoCellSolve(two_cell_case);
  }
  for (const old::ExplicitGraphCase& graph_case : old::kExplicitGraphCases) {
    CheckExplicitGraph(graph_case);
  }
  for (const old::SingleCellCase& single_case : old::kSingleCellCases) {
    CheckSingleCell(single_case);
  }
}

TEST(MainComparison, PlanarSnowSolve_EqualsOneMaterialFace) {
  for (const old::SnowSolveCase& snow_case : old::kSnowSolveCases) {
    CheckSnowSolve(snow_case);
  }
}

TEST(MainComparison, LeftOutCases_NameTheirReasonAndCover) {
  EXPECT_FALSE(old::kLeftOutCases.empty());
  for (const old::LeftOutCase& left_out : old::kLeftOutCases) {
    EXPECT_FALSE(left_out.old_test.empty());
    EXPECT_FALSE(left_out.reason.empty()) << left_out.old_test;
    EXPECT_FALSE(left_out.covered_by.empty()) << left_out.old_test;
  }
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::pressure
