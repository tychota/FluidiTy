// The pressure solve against an exact dense reference: four generated cases of tens of cells, each with a size step,
// partly filled cells, a jump between two liquids, squeeze allowance, a driven solid and a sealed liquid blob; the
// fourth also holds blocking-material faces and a sealed gas blob. The cases and their answers come from
// reference/pressure/dense_cell_equations.py (tests/pressure/data/dense_cell_equations_cases.txt), which builds the
// equations from the plain lists of cells and face pieces below and solves them exactly. This test writes the same
// lists into the arrays of the liquid geometry, builds the equations and solves them through the production path, and
// compares the pressures, the velocities after pressure, the material velocities and the gas pressures.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <expected>
#include <fstream>
#include <iostream>
#include <memory>
#include <span>
#include <sstream>
#include <string>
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
#include "fluidity/pressure/geometry_snapshot.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/liquid_surface.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_solve.h"
#include "fluidity/pressure/testing/held_values.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

// clang-tidy: a test expands one branch for each EXPECT_ macro, so a loop of checks counts as complex.
// NOLINTBEGIN(readability-function-cognitive-complexity)

// The path of tests/pressure/data/dense_cell_equations_cases.txt, set by tests/pressure/CMakeLists.txt.
constexpr const char* kCasesPath = FLUIDITY_DENSE_CELL_EQUATIONS_CASES_PATH;

// The agreement asked of every compared quantity: this share of the case's largest |expected| of that quantity.
constexpr double kRelativeTolerance = 1e-8;

constexpr int kGasCellKind = 1;  // The kind of a cell in the cases file: 0 liquid, 1 air of a sealed gas blob.
constexpr int kNoCaseEnd = -1;  // The end of a piece at the grid's edge.

struct CaseCell {
  grid::SizeLevel size_level{};
  grid::CellCoord coord{};
  int kind = 0;
  double filled_volume = 0.0;  // m3.
  double mixture_density = 0.0;  // kg/m3.
  double bulk_stiffness = 0.0;  // Pa, +infinity: none.
  double carried_pressure = 0.0;  // Pa.
  double added_volume_rate = 0.0;  // m3/s.
  double surface_curvature = 0.0;  // 1/m.
  double gas_pressure_above_background = 0.0;  // Pa, gas cells only.
  std::uint32_t gas_blob = kNoBlob;
};

struct CasePiece {
  Axis axis = Axis::kX;
  int low = kNoCaseEnd;  // Index into the case's cells, or kNoCaseEnd.
  int high = kNoCaseEnd;
  double open_area = 0.0;  // m2.
  double solid_volume_rate = 0.0;  // m3/s along +axis.
  double pressure_distance = 0.0;  // m.
  double velocity_before_pressure = 0.0;  // m/s along +axis.
};

struct CaseBoundary {
  int piece = 0;
  double low_share = 0.0;
  double surface_tension = 0.0;  // N/m.
  double surface_curvature = 0.0;  // 1/m.
};

struct CaseMaterialFace {
  int piece = 0;
  double blocked_area = 0.0;  // m2.
  double face_mass = 0.0;  // kg.
  double velocity_before_pressure = 0.0;  // m/s along +axis.
  double coverage_volume_rate = 0.0;  // m3/s along +axis.
};

// One line of the cases file: the lists the reference built its equations from, and what it answers.
struct DenseCase {
  double small_cell_width = 0.0;  // m.
  grid::CellCoord big_cell_count{};
  Vec3 split_low_corner{};
  Vec3 split_high_corner{};
  double step_duration = 0.0;  // s.
  double surface_tension_with_air = 0.0;  // N/m.
  std::vector<CaseCell> cells;
  std::vector<CasePiece> pieces;
  std::vector<CaseBoundary> boundaries;
  std::vector<CaseMaterialFace> material_faces;
  std::vector<SealedGasBlob> gas_blobs;
  std::vector<double> expected_pressures;  // Pa, by case cell; NaN for a gas cell.
  std::vector<double> expected_piece_velocities;  // m/s, by case piece, after pressure.
  std::vector<double> expected_material_velocities;  // m/s, by case material face.
  std::vector<double> expected_gas_pressures;  // Pa above the atmosphere, by gas blob.
};

// Reads the next number of a line. Hexadecimal floats, `inf` and `nan` are all read by strtod.
double ReadNumber(std::istringstream& line) {
  std::string word;
  line >> word;
  return std::strtod(word.c_str(), nullptr);
}

int ReadInteger(std::istringstream& line) {
  int value = 0;
  line >> value;
  return value;
}

std::vector<double> ReadNumbers(std::istringstream& line, int count) {
  std::vector<double> numbers;
  numbers.reserve(static_cast<std::size_t>(count));
  for (int index = 0; index < count; ++index) {
    numbers.push_back(ReadNumber(line));
  }
  return numbers;
}

CaseCell ReadCell(std::istringstream& line) {
  CaseCell cell;
  cell.size_level = static_cast<grid::SizeLevel>(ReadInteger(line));
  cell.coord.x = ReadInteger(line);
  cell.coord.y = ReadInteger(line);
  cell.coord.z = ReadInteger(line);
  cell.kind = ReadInteger(line);
  cell.filled_volume = ReadNumber(line);
  cell.mixture_density = ReadNumber(line);
  cell.bulk_stiffness = ReadNumber(line);
  cell.carried_pressure = ReadNumber(line);
  cell.added_volume_rate = ReadNumber(line);
  cell.surface_curvature = ReadNumber(line);
  cell.gas_pressure_above_background = ReadNumber(line);
  const int blob = ReadInteger(line);
  cell.gas_blob = blob < 0 ? kNoBlob : static_cast<std::uint32_t>(blob);
  return cell;
}

CasePiece ReadPiece(std::istringstream& line) {
  CasePiece piece;
  piece.axis = static_cast<Axis>(ReadInteger(line));
  piece.low = ReadInteger(line);
  piece.high = ReadInteger(line);
  piece.open_area = ReadNumber(line);
  piece.solid_volume_rate = ReadNumber(line);
  piece.pressure_distance = ReadNumber(line);
  piece.velocity_before_pressure = ReadNumber(line);
  return piece;
}

SealedGasBlob ReadGasBlob(std::istringstream& line) {
  SealedGasBlob blob;
  blob.gas_volume = ReadNumber(line);
  blob.background_pressure = ReadNumber(line);
  blob.heat_ratio = ReadNumber(line);
  blob.pressure_above_atmosphere = ReadNumber(line);
  blob.heat_volume_rate = ReadNumber(line);
  blob.boundary_volume_rate = ReadNumber(line);
  return blob;
}

DenseCase ReadCase(const std::string& text_line) {
  std::istringstream line(text_line);
  std::string word;
  line >> word;
  DenseCase read_case;
  read_case.small_cell_width = ReadNumber(line);
  read_case.big_cell_count = {.x = ReadInteger(line), .y = ReadInteger(line), .z = ReadInteger(line)};
  read_case.split_low_corner.x = ReadNumber(line);
  read_case.split_low_corner.y = ReadNumber(line);
  read_case.split_low_corner.z = ReadNumber(line);
  read_case.split_high_corner.x = ReadNumber(line);
  read_case.split_high_corner.y = ReadNumber(line);
  read_case.split_high_corner.z = ReadNumber(line);
  read_case.step_duration = ReadNumber(line);
  read_case.surface_tension_with_air = ReadNumber(line);
  const int cell_count = ReadInteger(line);
  const int piece_count = ReadInteger(line);
  const int boundary_count = ReadInteger(line);
  const int face_count = ReadInteger(line);
  const int blob_count = ReadInteger(line);
  for (int index = 0; index < cell_count; ++index) {
    read_case.cells.push_back(ReadCell(line));
  }
  for (int index = 0; index < piece_count; ++index) {
    read_case.pieces.push_back(ReadPiece(line));
  }
  for (int index = 0; index < boundary_count; ++index) {
    CaseBoundary boundary;
    boundary.piece = ReadInteger(line);
    boundary.low_share = ReadNumber(line);
    boundary.surface_tension = ReadNumber(line);
    boundary.surface_curvature = ReadNumber(line);
    read_case.boundaries.push_back(boundary);
  }
  for (int index = 0; index < face_count; ++index) {
    CaseMaterialFace face;
    face.piece = ReadInteger(line);
    face.blocked_area = ReadNumber(line);
    face.face_mass = ReadNumber(line);
    face.velocity_before_pressure = ReadNumber(line);
    face.coverage_volume_rate = ReadNumber(line);
    read_case.material_faces.push_back(face);
  }
  for (int index = 0; index < blob_count; ++index) {
    read_case.gas_blobs.push_back(ReadGasBlob(line));
  }
  read_case.expected_pressures = ReadNumbers(line, cell_count);
  read_case.expected_piece_velocities = ReadNumbers(line, piece_count);
  read_case.expected_material_velocities = ReadNumbers(line, face_count);
  read_case.expected_gas_pressures = ReadNumbers(line, blob_count);
  return read_case;
}

std::vector<DenseCase> ReadCases() {
  std::vector<DenseCase> cases;
  std::ifstream file(kCasesPath);
  std::string text_line;
  while (std::getline(file, text_line)) {
    cases.push_back(ReadCase(text_line));
  }
  return cases;
}

// ---- The scene of one case ----

// The distance to the liquid surface, in m: z - 100, so every cell of the scene holds liquid before the case's own
// values replace the geometry.
double ComputeDistanceBelowHundred(Vec3 position, const void* /*context*/) {
  return position.z - 100.0;
}

// The distance to the solids, in m: 1 everywhere, so no solid blocks any piece.
double ComputeDistanceToNoSolid(Vec3 /*position*/, const void* /*context*/) {
  return 1.0;
}

// The scene of one case with the arrays that EquationInputs points at beside it. Held by a unique_ptr, so the pointers
// inside stay valid.
struct CaseScene {
  std::unique_ptr<EquationScene> scene;
  std::unique_ptr<HeldCellValues<std::uint32_t>> blob_of_cell;
  std::unique_ptr<HeldCellValues<double>> gas_background;
  std::vector<SealedGasBlob> gas_blobs;
  std::vector<BlockingMaterialFace> material_faces;  // Sorted by face_piece_index.
  std::vector<int> case_face_of_input;  // The case's material face of each entry of material_faces.
  std::vector<std::uint32_t> cell_places;  // By case cell.
  std::vector<std::uint32_t> piece_places;  // By case piece.
};

// Finds the face piece of `axis` whose low cell is the place `low_cell` and whose high cell is `high_cell`; either one
// may be kNoIndex at the grid's edge, not both. kNoIndex when the grid has none.
std::uint32_t
FindPieceOfCells(const grid::GridTables& tables, Axis axis, std::uint32_t low_cell, std::uint32_t high_cell) {
  const std::uint32_t listing_cell = low_cell != grid::kNoIndex ? low_cell : high_cell;
  const grid::CellFacePieces pieces = grid::FindFacePieces(tables, grid::CellPlaceIndex{.value = listing_cell});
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

std::uint32_t ToCellPlaceOfEnd(const CaseScene& built, int end) {
  return end == kNoCaseEnd ? grid::kNoIndex : built.cell_places[static_cast<std::size_t>(end)];
}

// Finds the cell and piece places of the case in the grid. False, with the failure reported, when one is missing.
bool FindPlacesOfCase(const DenseCase& read_case, CaseScene& built) {
  const grid::GridTables tables = built.scene->test_grid.grid.tables(RunOn::kCpu);
  for (const CaseCell& cell : read_case.cells) {
    const grid::CellPlaceIndex place = grid::FindCellPlace(tables, grid::ToCellId(cell.size_level, cell.coord));
    if (place.value == grid::kNoIndex) {
      ADD_FAILURE() << "a cell of the case is not a cell of the grid";
      return false;
    }
    built.cell_places.push_back(place.value);
  }
  for (const CasePiece& piece : read_case.pieces) {
    const std::uint32_t place =
        FindPieceOfCells(tables, piece.axis, ToCellPlaceOfEnd(built, piece.low), ToCellPlaceOfEnd(built, piece.high));
    if (place == grid::kNoIndex) {
      ADD_FAILURE() << "a face piece of the case is not a face piece of the grid";
      return false;
    }
    built.piece_places.push_back(place);
  }
  return true;
}

// Writes the plain lists of the case into the geometry arrays, the arrays of EquationSceneArrays and the lists of the
// inputs: every active cell is air with no open piece but the listed cells and pieces.
void WriteCaseIntoScene(const DenseCase& read_case, CaseScene& built) {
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
  }
  const std::size_t face_place_count = std::size_t{tables.block_count} * grid::kFacePlacesPerBlock;
  for (std::size_t place = 0; place < face_place_count; ++place) {
    arrays.face_piece_geometry.data()[place] = FacePieceGeometry{};
  }
  for (std::size_t index = 0; index < read_case.cells.size(); ++index) {
    const CaseCell& cell = read_case.cells[index];
    const std::uint32_t place = built.cell_places[index];
    const double width = grid::ComputeCellWidth(
        tables.frame,
        grid::ToSizeLevel(tables, grid::ToCellBlockIndex(grid::CellPlaceIndex{place}))
    );
    const double volume = width * width * width;
    if (cell.kind == kGasCellKind) {
      built.blob_of_cell->values.data()[place] = cell.gas_blob;
      built.gas_background->values.data()[place] = cell.gas_pressure_above_background;
      continue;
    }
    arrays.cell_geometry.data()[place] = CellGeometry{
        .distance_to_surface = -0.5 * width,
        .filled_volume = cell.filled_volume,
        .air_volume = volume - cell.filled_volume,
        .open_volume = volume,
        .surface_curvature = cell.surface_curvature,
        .content = CellContent::kLiquid,
    };
    scene.arrays.mixture_density.data()[place] = cell.mixture_density;
    scene.arrays.bulk_stiffness.data()[place] = cell.bulk_stiffness;
    scene.arrays.carried_pressure.data()[place] = cell.carried_pressure;
    scene.arrays.added_volume_rate.data()[place] = cell.added_volume_rate;
  }
  for (std::size_t index = 0; index < read_case.pieces.size(); ++index) {
    const CasePiece& piece = read_case.pieces[index];
    const std::uint32_t place = built.piece_places[index];
    arrays.face_piece_geometry.data()[place] = FacePieceGeometry{
        .open_area = piece.open_area,
        .solid_volume_rate = piece.solid_volume_rate,
        .pressure_distance = piece.pressure_distance,
    };
    scene.arrays.velocity_before_pressure.data()[place] = piece.velocity_before_pressure;
  }
  scene.arrays.surface_tension_with_air = read_case.surface_tension_with_air;
}

// Fills the lists of the case that the inputs read by span: the material boundaries, the blocking-material faces and
// the sealed gas blobs, with the first cell of each blob.
void WriteListsOfCase(const DenseCase& read_case, CaseScene& built) {
  for (const CaseBoundary& boundary : read_case.boundaries) {
    built.scene->arrays.material_boundaries.push_back({
        .face_piece_index = {.value = built.piece_places[static_cast<std::size_t>(boundary.piece)]},
        .low_share = boundary.low_share,
        .surface_tension = boundary.surface_tension,
        .surface_curvature = boundary.surface_curvature,
    });
  }
  std::ranges::sort(built.scene->arrays.material_boundaries, {}, [](const MaterialBoundary& boundary) {
    return boundary.face_piece_index.value;
  });
  std::vector<int> case_faces;
  case_faces.reserve(read_case.material_faces.size());
  for (std::size_t face = 0; face < read_case.material_faces.size(); ++face) {
    case_faces.push_back(static_cast<int>(face));
  }
  const auto place_of_face = [&](int face) {
    return built.piece_places[static_cast<std::size_t>(read_case.material_faces[static_cast<std::size_t>(face)].piece)];
  };
  std::ranges::sort(case_faces, [&](int first, int second) {
    return place_of_face(first) < place_of_face(second);
  });
  for (const int case_face : case_faces) {
    const CaseMaterialFace& face = read_case.material_faces[static_cast<std::size_t>(case_face)];
    built.case_face_of_input.push_back(case_face);
    built.material_faces.push_back({
        .face_piece_index = {.value = place_of_face(case_face)},
        .material_set = 0,
        .blocked_area = face.blocked_area,
        .face_mass = face.face_mass,
        .velocity_before_pressure = face.velocity_before_pressure,
        .coverage_volume_rate = face.coverage_volume_rate,
    });
  }
  built.gas_blobs = read_case.gas_blobs;
  for (std::size_t blob = 0; blob < built.gas_blobs.size(); ++blob) {
    std::uint32_t first_cell = grid::kNoIndex;
    for (std::size_t index = 0; index < read_case.cells.size(); ++index) {
      const CaseCell& cell = read_case.cells[index];
      if (cell.kind == kGasCellKind && cell.gas_blob == blob) {
        first_cell = std::min(first_cell, built.cell_places[index]);
      }
    }
    built.gas_blobs[blob].first_cell_index = {.value = first_cell};
  }
}

std::unique_ptr<CaseScene> BuildCaseScene(const DenseCase& read_case) {
  const contact::DomainBox split_box = {
      .low_corner = read_case.split_low_corner,
      .high_corner = read_case.split_high_corner,
  };
  auto built_grid = BuildTwoLevelGrid(
      RunOn::kCpu,
      {.x = 0.0, .y = 0.0, .z = 0.0},
      read_case.small_cell_width,
      read_case.big_cell_count,
      split_box
  );
  if (!built_grid.has_value()) {
    ADD_FAILURE() << "the grid of the case did not build";
    return nullptr;
  }
  auto built = std::make_unique<CaseScene>();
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
      .max_blocking_material_faces = static_cast<std::uint32_t>(read_case.material_faces.size()),
      .max_sealed_gas_blobs = static_cast<std::uint32_t>(read_case.gas_blobs.size()),
  };
  auto held = BuildHeldPressureBuffers(sizes, RunOn::kCpu);
  auto arrays = BuildEquationSceneArrays(staggered_grid);
  built->blob_of_cell = BuildHeldCellValuesOnHeap<std::uint32_t>(staggered_grid, kNoBlob);
  built->gas_background = BuildHeldCellValuesOnHeap<double>(staggered_grid, 0.0);
  if (!surface.has_value() || !solid.has_value() || !held.has_value() || !arrays.has_value()
      || built->blob_of_cell == nullptr || built->gas_background == nullptr) {
    ADD_FAILURE() << "an array of the case did not build";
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
      .step_duration = read_case.step_duration,
      .step_try = kEquationStepTry,
  };
  const std::expected<GeometrySnapshot, PressureFailure> geometry =
      FindLiquidSurface(surface_inputs, *scene.held.buffers);
  if (!geometry.has_value()) {
    ADD_FAILURE() << "the liquid geometry did not build";
    return nullptr;
  }
  scene.geometry = *geometry;
  if (!FindPlacesOfCase(read_case, *built)) {
    return nullptr;
  }
  WriteCaseIntoScene(read_case, *built);
  WriteListsOfCase(read_case, *built);
  return built;
}

// ---- The comparison ----

// The largest |actual - expected| over the pairs that have an expected number, divided by the largest |expected| (0
// when no pair has one). A pair whose expected number is NaN is not compared.
double ComputeRelativeDifference(std::span<const double> actual, std::span<const double> expected) {
  double largest_difference = 0.0;
  double largest_expected = 0.0;
  for (std::size_t index = 0; index < expected.size(); ++index) {
    if (std::isnan(expected[index])) {
      continue;
    }
    largest_difference = std::max(largest_difference, std::abs(actual[index] - expected[index]));
    largest_expected = std::max(largest_expected, std::abs(expected[index]));
  }
  return largest_expected > 0.0 ? largest_difference / largest_expected : largest_difference;
}

struct CaseDifferences {
  double pressure = 0.0;
  double piece_velocity = 0.0;
  double material_velocity = 0.0;
  double gas_pressure = 0.0;
};

// Builds the equations of `built`, solves them and compares what the solve wrote with the case's answers. Fails the
// test, with the reason, when a build or the solve does not succeed.
CaseDifferences SolveAndCompare(const DenseCase& read_case, CaseScene& built) {
  CaseDifferences differences;
  EquationScene& scene = *built.scene;
  EquationInputs inputs = scene.inputs();
  inputs.geometry.step_duration = read_case.step_duration;
  inputs.blocking_material_faces = std::span<const BlockingMaterialFace>(built.material_faces);
  inputs.sealed_gas_blobs = std::span<const SealedGasBlob>(built.gas_blobs);
  inputs.sealed_gas_blob_of_cell = &built.blob_of_cell->values;
  inputs.gas_pressure_above_background = &built.gas_background->values;
  const std::expected<PressureEquations, PressureFailure> equations =
      BuildPressureEquations(inputs, *scene.held.buffers);
  if (!equations.has_value()) {
    ADD_FAILURE() << "the equations did not build, error " << static_cast<int>(equations.error().error);
    return differences;
  }
  auto pressure = BuildHeldCellValues<double>(scene.test_grid.grid, 0.0);
  auto velocity = BuildHeldFaceValues<double>(scene.test_grid.grid, 0.0);
  if (!pressure.has_value() || !velocity.has_value()) {
    ADD_FAILURE() << "an output array did not build";
    return differences;
  }
  std::vector<double> material_velocity(read_case.material_faces.size(), 0.0);
  std::vector<double> gas_pressure(read_case.gas_blobs.size(), 0.0);
  SolvedArrays outputs = {
      .pressure = &pressure->values,
      .velocity_after_pressure = &velocity->values,
      .blocking_material_velocity_after_pressure = std::span<double>(material_velocity),
      .sealed_gas_pressure = std::span<double>(gas_pressure),
  };
  const SolveSettings settings;
  const std::expected<SolveResult, PressureFailure> result =
      SolvePressure(*equations, settings, nullptr, outputs, *scene.held.buffers);
  if (!result.has_value()) {
    ADD_FAILURE() << "the solve failed, error " << static_cast<int>(result.error().error) << ", magnitude "
                  << result.error().magnitude << ", limit " << result.error().limit;
    return differences;
  }
  std::vector<double> solved_pressures;
  solved_pressures.reserve(built.cell_places.size());
  for (const std::uint32_t place : built.cell_places) {
    solved_pressures.push_back(pressure->values.data()[place]);
  }
  std::vector<double> solved_piece_velocities;
  solved_piece_velocities.reserve(built.piece_places.size());
  for (const std::uint32_t place : built.piece_places) {
    solved_piece_velocities.push_back(velocity->values.data()[place]);
  }
  std::vector<double> solved_material_velocities(read_case.material_faces.size(), 0.0);
  for (std::size_t input = 0; input < built.case_face_of_input.size(); ++input) {
    solved_material_velocities[static_cast<std::size_t>(built.case_face_of_input[input])] = material_velocity[input];
  }
  differences.pressure = ComputeRelativeDifference(solved_pressures, read_case.expected_pressures);
  differences.piece_velocity = ComputeRelativeDifference(solved_piece_velocities, read_case.expected_piece_velocities);
  differences.material_velocity =
      ComputeRelativeDifference(solved_material_velocities, read_case.expected_material_velocities);
  differences.gas_pressure = ComputeRelativeDifference(gas_pressure, read_case.expected_gas_pressures);
  return differences;
}

TEST(DenseReference, FourCases_MatchStoredAnswers) {
  const std::vector<DenseCase> cases = ReadCases();
  ASSERT_EQ(cases.size(), 4U);
  for (std::size_t index = 0; index < cases.size(); ++index) {
    const DenseCase& read_case = cases[index];
    std::unique_ptr<CaseScene> built = BuildCaseScene(read_case);
    ASSERT_NE(built, nullptr) << "case " << index;
    const CaseDifferences differences = SolveAndCompare(read_case, *built);
    std::cout << "case " << index << ": " << read_case.cells.size() << " cells, largest relative difference: pressure "
              << differences.pressure << ", velocity after pressure " << differences.piece_velocity
              << ", material velocity " << differences.material_velocity << ", gas pressure "
              << differences.gas_pressure << '\n';
    EXPECT_LE(differences.pressure, kRelativeTolerance) << "case " << index;
    EXPECT_LE(differences.piece_velocity, kRelativeTolerance) << "case " << index;
    EXPECT_LE(differences.material_velocity, kRelativeTolerance) << "case " << index;
    EXPECT_LE(differences.gas_pressure, kRelativeTolerance) << "case " << index;
  }
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::pressure
