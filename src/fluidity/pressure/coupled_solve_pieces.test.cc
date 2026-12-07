#include "fluidity/pressure/coupled_solve_pieces.h"

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "fluidity/base/run_on.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/pressure/flow_imbalance.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_equations_steps.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_status_record.h"
#include "fluidity/pressure/solve_pieces_steps.h"
#include "fluidity/pressure/testing/held_values.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

// clang-tidy: a test expands one branch for each EXPECT_ macro, so a loop of checks counts as complex.
// NOLINTBEGIN(readability-function-cognitive-complexity)

constexpr double kSentinel = 7777.0;  // Written before a call, so a place the call forgets to write shows.
constexpr double kStiffness = 1e6;  // Pa, a bulk stiffness that gives every cell a squeeze allowance above 0.

// A scene and the equations built from it.
struct SceneEquations {
  std::unique_ptr<EquationScene> scene;
  PressureEquations equations;
};

// Builds the equations of `scene` after `change` has set the scene's input arrays.
template <typename Change>
std::optional<SceneEquations>
BuildEquationsOfScene(std::expected<std::unique_ptr<EquationScene>, PressureFailure> scene, Change change) {
  if (!scene.has_value()) {
    return std::nullopt;
  }
  SceneEquations built;
  built.scene = std::move(*scene);
  change(*built.scene);
  const std::expected<PressureEquations, PressureFailure> equations =
      BuildPressureEquations(built.scene->inputs(), *built.scene->held.buffers);
  if (!equations.has_value()) {
    return std::nullopt;
  }
  built.equations = *equations;
  return built;
}

void ApplyNothing(EquationScene& /*scene*/) {
}

// Gives every cell the bulk stiffness kStiffness, so squeeze_allowance is above 0.
void ApplyStiffness(EquationScene& scene) {
  const std::size_t place_count = std::size_t{scene.test_grid.grid.counts().cell_blocks} * grid::kCellPlacesPerBlock;
  for (std::size_t place = 0; place < place_count; ++place) {
    scene.arrays.bulk_stiffness.data()[place] = kStiffness;
  }
}

// Gives every cell place a carried pressure of 1 + place Pa, in the cells with no equation too.
void ApplyCarriedPattern(EquationScene& scene) {
  const std::size_t place_count = std::size_t{scene.test_grid.grid.counts().cell_blocks} * grid::kCellPlacesPerBlock;
  for (std::size_t place = 0; place < place_count; ++place) {
    scene.arrays.carried_pressure.data()[place] = 1.0 + static_cast<double>(place);
  }
}

std::span<const CellConnection> ReadConnections(const SceneEquations& built) {
  const PressureArrays& arrays = ToPressureArrays(*built.scene->held.buffers);
  return {arrays.connections.data(), built.equations.connection_count};
}

std::span<CellConnection> ReadConnectionsToEdit(const SceneEquations& built) {
  PressureArrays& arrays = ToPressureArrays(*built.scene->held.buffers);
  return {arrays.connections.data(), built.equations.connection_count};
}

std::span<const CellEquation> ReadCellEquations(const SceneEquations& built) {
  const PressureArrays& arrays = ToPressureArrays(*built.scene->held.buffers);
  return {arrays.cell_equations.data(), built.equations.equation_count};
}

std::size_t ComputeCellPlaceCount(const grid::StaggeredGrid& staggered_grid) {
  return std::size_t{staggered_grid.counts().cell_blocks} * grid::kCellPlacesPerBlock;
}

std::size_t ComputeFacePlaceCount(const grid::StaggeredGrid& staggered_grid) {
  return std::size_t{staggered_grid.counts().cell_blocks} * grid::kFacePlacesPerBlock;
}

// A pressure that differs from cell to cell, in Pa.
double ToPatternPressure(std::size_t place) {
  return 100.0 + (7.0 * static_cast<double>(place % 5));
}

// A velocity that differs from face to face, in m/s.
double ToPatternVelocity(std::size_t place) {
  return 0.1 * std::sin(static_cast<double>(place) + 1.0);
}

TEST(ComputePressurePush, LeftOut_IgnoresReferenceAndJump) {
  std::optional<SceneEquations> built = BuildEquationsOfScene(BuildOneCellScene(RunOn::kCpu), ApplyNothing);
  ASSERT_TRUE(built.has_value());
  // Hand-set terms the build gave 0: a reference pressure of 20 Pa at every air end, a jump of 5 Pa.
  for (CellConnection& connection : ReadConnectionsToEdit(*built)) {
    connection.reference_pressure = 20.0;
    connection.pressure_jump = 5.0;
  }
  const grid::StaggeredGrid& staggered_grid = built->scene->test_grid.grid;
  auto pressure = BuildHeldCellValues<double>(staggered_grid, 100.0);
  auto included = BuildHeldFaceValues<double>(staggered_grid, kSentinel);
  auto left_out = BuildHeldFaceValues<double>(staggered_grid, kSentinel);
  ASSERT_TRUE(pressure.has_value() && included.has_value() && left_out.has_value());
  ASSERT_TRUE(
      ComputePressurePush(built->equations, pressure->values, GivenTerms::kIncluded, included->values).has_value()
  );
  ASSERT_TRUE(
      ComputePressurePush(built->equations, pressure->values, GivenTerms::kLeftOut, left_out->values).has_value()
  );

  // The cell has 100 Pa, the air 20 Pa. The cell is the low end of its high faces: p_low - p_high + jump.
  const double step_area = kEquationStepDuration * 1.0;
  for (const CellConnection& connection : ReadConnections(*built)) {
    const std::uint32_t place = connection.face_piece_index.value;
    const bool is_cell_low = connection.equation_low != kNoEquation;
    const double included_difference = is_cell_low ? (100.0 - 20.0 + 5.0) : (20.0 - 100.0 + 5.0);
    const double left_out_difference = is_cell_low ? 100.0 : -100.0;
    EXPECT_NEAR(included->values.data()[place], step_area * included_difference, 1e-15);
    EXPECT_NEAR(left_out->values.data()[place], step_area * left_out_difference, 1e-15);
  }
}

TEST(ComputePressurePush, WithoutGivenTerms_IsTheIncludedForm) {
  const std::optional<SceneEquations> built =
      BuildEquationsOfScene(BuildMixedSizeScene(RunOn::kCpu, {.x = 4, .y = 4, .z = 4}, 0.0), ApplyNothing);
  ASSERT_TRUE(built.has_value());
  const grid::StaggeredGrid& staggered_grid = built->scene->test_grid.grid;
  auto pressure = BuildHeldCellValues<double>(staggered_grid, 0.0);
  auto plain = BuildHeldFaceValues<double>(staggered_grid, kSentinel);
  auto included = BuildHeldFaceValues<double>(staggered_grid, kSentinel);
  ASSERT_TRUE(pressure.has_value() && plain.has_value() && included.has_value());
  for (std::size_t place = 0; place < ComputeCellPlaceCount(staggered_grid); ++place) {
    pressure->values.data()[place] = ToPatternPressure(place);
  }
  ASSERT_TRUE(ComputePressurePush(built->equations, pressure->values, plain->values).has_value());
  ASSERT_TRUE(
      ComputePressurePush(built->equations, pressure->values, GivenTerms::kIncluded, included->values).has_value()
  );
  for (std::size_t place = 0; place < ComputeFacePlaceCount(staggered_grid); ++place) {
    EXPECT_EQ(plain->values.data()[place], included->values.data()[place]) << "face place " << place;
  }
}

TEST(ComputeVolumeError, LeftOut_IsOpenFlowMinusSqueeze) {
  const std::optional<SceneEquations> built =
      BuildEquationsOfScene(BuildMixedSizeScene(RunOn::kCpu, {.x = 4, .y = 4, .z = 4}, 0.0), ApplyStiffness);
  ASSERT_TRUE(built.has_value());
  const grid::StaggeredGrid& staggered_grid = built->scene->test_grid.grid;
  auto pressure = BuildHeldCellValues<double>(staggered_grid, 0.0);
  auto velocity = BuildHeldFaceValues<double>(staggered_grid, 0.0);
  auto volume_error = BuildHeldCellValues<double>(staggered_grid, kSentinel);
  auto flow_imbalance = BuildHeldCellValues<double>(staggered_grid, kSentinel);
  ASSERT_TRUE(pressure.has_value() && velocity.has_value() && volume_error.has_value() && flow_imbalance.has_value());
  for (std::size_t place = 0; place < ComputeCellPlaceCount(staggered_grid); ++place) {
    pressure->values.data()[place] = ToPatternPressure(place);
  }
  for (std::size_t place = 0; place < ComputeFacePlaceCount(staggered_grid); ++place) {
    velocity->values.data()[place] = ToPatternVelocity(place);
  }
  ASSERT_TRUE(ComputeVolumeError(
                  built->equations,
                  pressure->values,
                  velocity->values,
                  GivenTerms::kLeftOut,
                  volume_error->values
  )
                  .has_value());
  ASSERT_TRUE(ComputeFlowImbalance(built->equations, velocity->values, flow_imbalance->values).has_value());

  std::vector<bool> has_equation(ComputeCellPlaceCount(staggered_grid), false);
  for (const CellEquation& equation : ReadCellEquations(*built)) {
    const std::uint32_t place = equation.cell_index.value;
    has_equation[place] = true;
    EXPECT_GT(equation.squeeze_allowance, 0.0);
    const double expected =
        flow_imbalance->values.data()[place] - (equation.squeeze_allowance * pressure->values.data()[place]);
    EXPECT_NEAR(volume_error->values.data()[place], expected, 1e-15) << "cell place " << place;
  }
  for (std::size_t place = 0; place < has_equation.size(); ++place) {
    if (!has_equation[place]) {
      EXPECT_EQ(volume_error->values.data()[place], 0.0) << "cell place " << place;
    }
  }
}

TEST(ComputeVolumeError, IncludedAtTheVelocityBeforePressure_IsTheStartOfTheRightSide) {
  const std::optional<SceneEquations> built =
      BuildEquationsOfScene(BuildMixedSizeScene(RunOn::kCpu, {.x = 4, .y = 4, .z = 4}, 0.0), ApplyStiffness);
  ASSERT_TRUE(built.has_value());
  const grid::StaggeredGrid& staggered_grid = built->scene->test_grid.grid;
  auto pressure = BuildHeldCellValues<double>(staggered_grid, 0.0);
  auto volume_error = BuildHeldCellValues<double>(staggered_grid, kSentinel);
  ASSERT_TRUE(pressure.has_value() && volume_error.has_value());
  // The pressure is the carried pressure (0) and the velocity is the one before pressure: nothing has changed, so the
  // volume error is flow_imbalance_before_pressure + added_volume_rate.
  ASSERT_TRUE(ComputeVolumeError(
                  built->equations,
                  pressure->values,
                  built->scene->arrays.velocity_before_pressure,
                  GivenTerms::kIncluded,
                  volume_error->values
  )
                  .has_value());
  for (const CellEquation& equation : ReadCellEquations(*built)) {
    const double expected = equation.flow_imbalance_before_pressure + equation.added_volume_rate;
    EXPECT_EQ(volume_error->values.data()[equation.cell_index.value], expected);
  }
}

TEST(ComputeVolumeError, IncludedWithOneFaceInflow_CountsTheChangedFlow) {
  const std::optional<SceneEquations> built = BuildEquationsOfScene(BuildOneCellScene(RunOn::kCpu), ApplyNothing);
  ASSERT_TRUE(built.has_value());
  const grid::StaggeredGrid& staggered_grid = built->scene->test_grid.grid;
  auto pressure = BuildHeldCellValues<double>(staggered_grid, 0.0);
  auto velocity = BuildHeldFaceValues<double>(staggered_grid, 0.0);
  auto volume_error = BuildHeldCellValues<double>(staggered_grid, kSentinel);
  ASSERT_TRUE(pressure.has_value() && velocity.has_value() && volume_error.has_value());
  // The velocity before pressure is 0 everywhere; 1 m/s on one connection of 1 m2 changes the flow by 1 m3/s.
  const CellConnection& connection = ReadConnections(*built)[0];
  velocity->values.data()[connection.face_piece_index.value] = 1.0;
  ASSERT_TRUE(ComputeVolumeError(
                  built->equations,
                  pressure->values,
                  velocity->values,
                  GivenTerms::kIncluded,
                  volume_error->values
  )
                  .has_value());
  const double sign = connection.equation_low == kNoEquation ? 1.0 : -1.0;
  EXPECT_NEAR(volume_error->values.data()[ReadCellEquations(*built)[0].cell_index.value], sign, 1e-15);
}

TEST(ComputeVolumeError, OutputIsThePressureArray_IsBadInput) {
  const std::optional<SceneEquations> built = BuildEquationsOfScene(BuildOneCellScene(RunOn::kCpu), ApplyNothing);
  ASSERT_TRUE(built.has_value());
  const grid::StaggeredGrid& staggered_grid = built->scene->test_grid.grid;
  auto cells = BuildHeldCellValues<double>(staggered_grid, 0.0);
  auto velocity = BuildHeldFaceValues<double>(staggered_grid, 0.0);
  ASSERT_TRUE(cells.has_value() && velocity.has_value());
  const std::expected<void, PressureFailure> done =
      ComputeVolumeError(built->equations, cells->values, velocity->values, GivenTerms::kIncluded, cells->values);
  ASSERT_FALSE(done.has_value());
  EXPECT_EQ(done.error().error, PressureError::kBadInput);
}

TEST(ComputeOwnWeight, NullScale_EqualsCellEquationOwnWeight) {
  const std::optional<SceneEquations> built =
      BuildEquationsOfScene(BuildMixedSizeScene(RunOn::kCpu, {.x = 4, .y = 4, .z = 4}, 0.0), ApplyStiffness);
  ASSERT_TRUE(built.has_value());
  const grid::StaggeredGrid& staggered_grid = built->scene->test_grid.grid;
  auto own_weight = BuildHeldCellValues<double>(staggered_grid, kSentinel);
  ASSERT_TRUE(own_weight.has_value());
  ASSERT_TRUE(ComputeOwnWeight(built->equations, nullptr, own_weight->values).has_value());
  std::vector<bool> has_equation(ComputeCellPlaceCount(staggered_grid), false);
  for (const CellEquation& equation : ReadCellEquations(*built)) {
    has_equation[equation.cell_index.value] = true;
    EXPECT_EQ(own_weight->values.data()[equation.cell_index.value], equation.own_weight);
  }
  for (std::size_t place = 0; place < has_equation.size(); ++place) {
    if (!has_equation[place]) {
      EXPECT_EQ(own_weight->values.data()[place], 0.0) << "cell place " << place;
    }
  }
}

TEST(ComputeOwnWeight, HalfScale_HalvesTheConnectionTerms) {
  const std::optional<SceneEquations> built = BuildEquationsOfScene(BuildOneCellScene(RunOn::kCpu), ApplyStiffness);
  ASSERT_TRUE(built.has_value());
  const grid::StaggeredGrid& staggered_grid = built->scene->test_grid.grid;
  auto scale = BuildHeldFaceValues<double>(staggered_grid, 0.5);
  auto own_weight = BuildHeldCellValues<double>(staggered_grid, kSentinel);
  ASSERT_TRUE(scale.has_value() && own_weight.has_value());
  ASSERT_TRUE(ComputeOwnWeight(built->equations, &scale->values, own_weight->values).has_value());
  // One cell: its squeeze allowance plus 6 connections of 0.5 flow_per_pressure each.
  const CellEquation& equation = ReadCellEquations(*built)[0];
  double connection_sum = 0.0;
  for (const CellConnection& connection : ReadConnections(*built)) {
    connection_sum += connection.flow_per_pressure;
  }
  const double expected = equation.squeeze_allowance + (0.5 * connection_sum);
  EXPECT_NEAR(own_weight->values.data()[equation.cell_index.value], expected, 1e-12 * expected);
}

TEST(ComputeOwnWeight, ScaleNotFinite_IsBadInputAtTheFacePiece) {
  const std::optional<SceneEquations> built = BuildEquationsOfScene(BuildOneCellScene(RunOn::kCpu), ApplyNothing);
  ASSERT_TRUE(built.has_value());
  const grid::StaggeredGrid& staggered_grid = built->scene->test_grid.grid;
  auto scale = BuildHeldFaceValues<double>(staggered_grid, 1.0);
  auto own_weight = BuildHeldCellValues<double>(staggered_grid, 0.0);
  ASSERT_TRUE(scale.has_value() && own_weight.has_value());
  const std::uint32_t face = ReadConnections(*built)[1].face_piece_index.value;
  scale->values.data()[face] = std::numeric_limits<double>::infinity();
  const std::expected<void, PressureFailure> done =
      ComputeOwnWeight(built->equations, &scale->values, own_weight->values);
  ASSERT_FALSE(done.has_value());
  EXPECT_EQ(done.error().error, PressureError::kBadInput);
  EXPECT_EQ(done.error().face_piece_index.value, face);
}

TEST(ComputeStartPressure, CarriedInEquationCellsZeroElsewhere) {
  const std::optional<SceneEquations> built =
      BuildEquationsOfScene(BuildMixedSizeScene(RunOn::kCpu, {.x = 4, .y = 4, .z = 4}, 0.0), ApplyCarriedPattern);
  ASSERT_TRUE(built.has_value());
  const grid::StaggeredGrid& staggered_grid = built->scene->test_grid.grid;
  auto pressure = BuildHeldCellValues<double>(staggered_grid, kSentinel);
  ASSERT_TRUE(pressure.has_value());
  ASSERT_TRUE(ComputeStartPressure(built->equations, pressure->values).has_value());
  std::vector<bool> has_equation(ComputeCellPlaceCount(staggered_grid), false);
  for (const CellEquation& equation : ReadCellEquations(*built)) {
    const std::uint32_t place = equation.cell_index.value;
    has_equation[place] = true;
    EXPECT_EQ(pressure->values.data()[place], 1.0 + static_cast<double>(place));
  }
  for (std::size_t place = 0; place < has_equation.size(); ++place) {
    if (!has_equation[place]) {
      EXPECT_EQ(pressure->values.data()[place], 0.0) << "cell place " << place;
    }
  }
}

TEST(ComputeWasSolved, MarksConnectedPiecesAndEquationCells) {
  const std::optional<SceneEquations> built =
      BuildEquationsOfScene(BuildMixedSizeScene(RunOn::kCpu, {.x = 4, .y = 4, .z = 4}, 0.0), ApplyNothing);
  ASSERT_TRUE(built.has_value());
  const grid::StaggeredGrid& staggered_grid = built->scene->test_grid.grid;
  auto was_solved = BuildHeldFaceValues<std::uint8_t>(staggered_grid, std::uint8_t{7});
  auto cell_was_solved = BuildHeldCellValues<std::uint8_t>(staggered_grid, std::uint8_t{7});
  ASSERT_TRUE(was_solved.has_value() && cell_was_solved.has_value());
  ASSERT_TRUE(ComputeWasSolved(built->equations, was_solved->values, cell_was_solved->values).has_value());

  // The reference finds the sets from the geometry: a cell is solved when it holds liquid or gas; a face piece when it
  // is open and touches such a cell and no solid cell lies at its other end.
  const grid::GridTables tables = staggered_grid.tables(RunOn::kCpu);
  const CellGeometry* cells = built->scene->geometry.cells->data();
  const FacePieceGeometry* pieces = built->scene->geometry.face_pieces->data();
  std::size_t solved_cell_count = 0;
  for (std::size_t place = 0; place < ComputeCellPlaceCount(staggered_grid); ++place) {
    const bool is_solved = ComputeHasEquation(cells[place].content);
    solved_cell_count += is_solved ? 1 : 0;
    EXPECT_EQ(cell_was_solved->values.data()[place], is_solved ? 1 : 0) << "cell place " << place;
  }
  EXPECT_EQ(solved_cell_count, 92U);
  std::size_t solved_piece_count = 0;
  for (std::uint32_t place = 0; place < ComputeFacePlaceCount(staggered_grid); ++place) {
    bool is_solved = false;
    if (tables.face_piece_kinds[place] != grid::FacePieceKind::kNotAPiece && pieces[place].open_area > 0.0) {
      const grid::FacePlaceIndex face{place};
      const std::uint32_t cell_low = grid::FindCellLow(tables, face).value;
      const std::uint32_t cell_high = grid::FindCellHigh(tables, face).value;
      const bool has_low_equation = cell_low != grid::kNoIndex && ComputeHasEquation(cells[cell_low].content);
      const bool has_high_equation = cell_high != grid::kNoIndex && ComputeHasEquation(cells[cell_high].content);
      const bool is_low_solid = cell_low != grid::kNoIndex && cells[cell_low].content == CellContent::kSolid;
      const bool is_high_solid = cell_high != grid::kNoIndex && cells[cell_high].content == CellContent::kSolid;
      is_solved = (has_low_equation || has_high_equation) && !is_low_solid && !is_high_solid;
    }
    solved_piece_count += is_solved ? 1 : 0;
    EXPECT_EQ(was_solved->values.data()[place], is_solved ? 1 : 0) << "face place " << place;
  }
  EXPECT_EQ(solved_piece_count, 340U);
}

TEST(CoupledSolvePieces, StaleEquations_IsWrongStageOrder) {
  std::optional<SceneEquations> built = BuildEquationsOfScene(BuildOneCellScene(RunOn::kCpu), ApplyNothing);
  ASSERT_TRUE(built.has_value());
  // A second build on the same buffers makes the first equations stale.
  ASSERT_TRUE(BuildPressureEquations(built->scene->inputs(), *built->scene->held.buffers).has_value());
  const grid::StaggeredGrid& staggered_grid = built->scene->test_grid.grid;
  auto cells = BuildHeldCellValues<double>(staggered_grid, 0.0);
  auto faces = BuildHeldFaceValues<double>(staggered_grid, 0.0);
  auto cell_marks = BuildHeldCellValues<std::uint8_t>(staggered_grid, std::uint8_t{0});
  auto face_marks = BuildHeldFaceValues<std::uint8_t>(staggered_grid, std::uint8_t{0});
  auto other_cells = BuildHeldCellValues<double>(staggered_grid, 0.0);
  ASSERT_TRUE(cells.has_value() && faces.has_value() && cell_marks.has_value() && face_marks.has_value());
  ASSERT_TRUE(other_cells.has_value());
  EXPECT_EQ(
      ComputePressurePush(built->equations, cells->values, GivenTerms::kLeftOut, faces->values).error().error,
      PressureError::kWrongStageOrder
  );
  EXPECT_EQ(
      ComputeVolumeError(built->equations, cells->values, faces->values, GivenTerms::kIncluded, other_cells->values)
          .error()
          .error,
      PressureError::kWrongStageOrder
  );
  EXPECT_EQ(ComputeOwnWeight(built->equations, nullptr, cells->values).error().error, PressureError::kWrongStageOrder);
  EXPECT_EQ(ComputeStartPressure(built->equations, cells->values).error().error, PressureError::kWrongStageOrder);
  EXPECT_EQ(
      ComputeWasSolved(built->equations, face_marks->values, cell_marks->values).error().error,
      PressureError::kWrongStageOrder
  );
}

TEST(CoupledSolvePieces, SealedGasBlobsInTheEquations_AreBadInput) {
  const std::optional<SceneEquations> built = BuildEquationsOfScene(BuildOneCellScene(RunOn::kCpu), ApplyNothing);
  ASSERT_TRUE(built.has_value());
  PressureEquations with_blob = built->equations;
  with_blob.sealed_gas_blob_count = 1;  // Set by hand: no build gives one yet.
  const grid::StaggeredGrid& staggered_grid = built->scene->test_grid.grid;
  auto cells = BuildHeldCellValues<double>(staggered_grid, kSentinel);
  auto other_cells = BuildHeldCellValues<double>(staggered_grid, kSentinel);
  auto faces = BuildHeldFaceValues<double>(staggered_grid, kSentinel);
  ASSERT_TRUE(cells.has_value() && other_cells.has_value() && faces.has_value());
  const auto expect_nothing_written = [&] {
    for (std::size_t place = 0; place < ComputeCellPlaceCount(staggered_grid); ++place) {
      EXPECT_EQ(cells->values.data()[place], kSentinel);
      EXPECT_EQ(other_cells->values.data()[place], kSentinel);
    }
    for (std::size_t place = 0; place < ComputeFacePlaceCount(staggered_grid); ++place) {
      EXPECT_EQ(faces->values.data()[place], kSentinel);
    }
  };
  EXPECT_EQ(ComputePressurePush(with_blob, cells->values, faces->values).error().error, PressureError::kBadInput);
  EXPECT_EQ(
      ComputePressurePush(with_blob, cells->values, GivenTerms::kLeftOut, faces->values).error().error,
      PressureError::kBadInput
  );
  EXPECT_EQ(
      ComputeVolumeError(with_blob, cells->values, faces->values, GivenTerms::kIncluded, other_cells->values)
          .error()
          .error,
      PressureError::kBadInput
  );
  EXPECT_EQ(ComputeOwnWeight(with_blob, nullptr, cells->values).error().error, PressureError::kBadInput);
  EXPECT_EQ(ComputeStartPressure(with_blob, other_cells->values).error().error, PressureError::kBadInput);
  expect_nothing_written();
}

TEST(CoupledSolvePieces, FailureKeys_OrderFacePiecesBeforeCells) {
  EXPECT_EQ(ComputeSolveFacePieceFailureKey(5), ToPressureFailureKey(kPassSolveFacePieces, 5, 0, 1));
  EXPECT_EQ(ComputeSolveCellFailureKey(5), ToPressureFailureKey(kPassSolveCells, 5, 0, 1));
  EXPECT_LT(ComputeSolveFacePieceFailureKey(1000000), ComputeSolveCellFailureKey(0));
  EXPECT_EQ(ComputeCheckCellFailureKey(5), ToPressureFailureKey(kPassCheckCells, 5, 0, 1));
  EXPECT_LT(ComputeSolveCellFailureKey(1000000), ComputeCheckCellFailureKey(0));
}

// A two-cell fixture, closed at its outlet and with no added volume rate, so L and S are one kSealed blob of 1.125 m3
// whose rates add up to 0 (the L-S piece carries +0.0625 m3/s out of L into S). L carries 100 Pa and S 102 Pa.
struct SealedFixture {
  TwoCellFixture fixture;
  PressureEquations equations;
};

std::optional<SealedFixture> BuildSealedFixture() {
  std::expected<TwoCellFixture, PressureFailure> built = BuildTwoCellFixture(2);
  if (!built.has_value()) {
    return std::nullopt;
  }
  SealedFixture sealed;
  sealed.fixture = std::move(*built);
  EquationScene& scene = *sealed.fixture.scene;
  PressureArrays& arrays = ToPressureArrays(*scene.held.buffers);
  arrays.face_piece_geometry.data()[sealed.fixture.outlet_face.value].open_area = 0.0;
  scene.arrays.added_volume_rate.data()[sealed.fixture.large_cell.value] = 0.0;
  scene.arrays.carried_pressure.data()[sealed.fixture.large_cell.value] = 100.0;
  scene.arrays.carried_pressure.data()[sealed.fixture.small_cell.value] = 102.0;
  const std::expected<PressureEquations, PressureFailure> equations =
      BuildPressureEquations(scene.inputs(), *scene.held.buffers);
  if (!equations.has_value()) {
    return std::nullopt;
  }
  sealed.equations = *equations;
  return sealed;
}

TEST(ApplyZeroMeanToSealedBlobs, VolumeWeightedMeanIsZero) {
  const std::optional<SealedFixture> sealed = BuildSealedFixture();
  ASSERT_TRUE(sealed.has_value());
  ASSERT_EQ(sealed->equations.blobs.size(), 1U);
  ASSERT_EQ(sealed->equations.blobs[0].blob_class, BlobClass::kSealed);
  const EquationScene& scene = *sealed->fixture.scene;
  auto values = BuildHeldCellValues<double>(scene.test_grid.grid, kSentinel);
  ASSERT_TRUE(values.has_value());
  const std::uint32_t large = sealed->fixture.large_cell.value;
  const std::uint32_t small = sealed->fixture.small_cell.value;
  values->values.data()[large] = 10.0;
  values->values.data()[small] = 20.0;
  ASSERT_TRUE(ApplyZeroMeanToSealedBlobs(sealed->equations, values->values, *scene.held.buffers).has_value());
  // The mean is (1 x 10 + 0.125 x 20) / 1.125 = 100 / 9 Pa: L has 10 - 100/9 = -10/9 and S 20 - 100/9 = 80/9.
  EXPECT_NEAR(values->values.data()[large], -10.0 / 9.0, 1e-12);
  EXPECT_NEAR(values->values.data()[small], 80.0 / 9.0, 1e-12);
  const double weighted_sum = (1.0 * values->values.data()[large]) + (0.125 * values->values.data()[small]);
  EXPECT_NEAR(weighted_sum, 0.0, 1e-12);
  // A place with no equation keeps its value.
  for (std::size_t place = 0; place < ComputeCellPlaceCount(scene.test_grid.grid); ++place) {
    if (place != large && place != small) {
      EXPECT_EQ(values->values.data()[place], kSentinel) << place;
    }
  }
}

TEST(ApplyZeroMeanToSealedBlobs, BlobThatIsNotSealed_KeepsItsValues) {
  const std::optional<SceneEquations> built = BuildEquationsOfScene(BuildOneCellScene(RunOn::kCpu), ApplyNothing);
  ASSERT_TRUE(built.has_value());
  ASSERT_EQ(built->equations.blobs.size(), 1U);
  ASSERT_EQ(built->equations.blobs[0].blob_class, BlobClass::kHasReferencePressure);
  auto values = BuildHeldCellValues<double>(built->scene->test_grid.grid, 5.0);
  ASSERT_TRUE(values.has_value());
  ASSERT_TRUE(ApplyZeroMeanToSealedBlobs(built->equations, values->values, *built->scene->held.buffers).has_value());
  for (std::size_t place = 0; place < ComputeCellPlaceCount(built->scene->test_grid.grid); ++place) {
    EXPECT_EQ(values->values.data()[place], 5.0) << place;
  }
}

TEST(ApplyPressureOffset, SealedMeanEqualsCarriedMean) {
  const std::optional<SealedFixture> sealed = BuildSealedFixture();
  ASSERT_TRUE(sealed.has_value());
  const EquationScene& scene = *sealed->fixture.scene;
  auto pressure = BuildHeldCellValues<double>(scene.test_grid.grid, kSentinel);
  ASSERT_TRUE(pressure.has_value());
  const std::uint32_t large = sealed->fixture.large_cell.value;
  const std::uint32_t small = sealed->fixture.small_cell.value;
  pressure->values.data()[large] = 10.0;
  pressure->values.data()[small] = 20.0;
  ASSERT_TRUE(ApplyPressureOffset(sealed->equations, pressure->values, *scene.held.buffers).has_value());
  // The mean of the pressure is 100/9 Pa and of the carried pressure (100 + 0.125 x 102) / 1.125 = 100.2222 Pa, so
  // the shift is 100.2222 - 11.1111 = 89.1111 Pa = 802 / 9.
  const double expected_shift = ((100.0 + (0.125 * 102.0)) / 1.125) - (100.0 / 9.0);
  EXPECT_NEAR(pressure->values.data()[large], 10.0 + expected_shift, 1e-12 * 100.0);
  EXPECT_NEAR(pressure->values.data()[small], 20.0 + expected_shift, 1e-12 * 100.0);
  const double carried_mean = (100.0 + (0.125 * 102.0)) / 1.125;
  const double mean = ((1.0 * pressure->values.data()[large]) + (0.125 * pressure->values.data()[small])) / 1.125;
  EXPECT_NEAR(mean, carried_mean, 1e-12 * carried_mean);
  // The difference between the cells is not changed, and the shift is the blob's pressure_offset.
  EXPECT_NEAR(pressure->values.data()[small] - pressure->values.data()[large], 10.0, 1e-12 * 100.0);
  const PressureArrays& arrays = ToPressureArrays(*scene.held.buffers);
  EXPECT_NEAR(arrays.blobs.data()[0].pressure_offset, expected_shift, 1e-12 * 100.0);
  for (std::size_t place = 0; place < ComputeCellPlaceCount(scene.test_grid.grid); ++place) {
    if (place != large && place != small) {
      EXPECT_EQ(pressure->values.data()[place], kSentinel) << place;
    }
  }
}

TEST(ApplyPressureOffset, BlobThatIsNotSealed_KeepsItsPressures) {
  const std::optional<SceneEquations> built = BuildEquationsOfScene(BuildOneCellScene(RunOn::kCpu), ApplyNothing);
  ASSERT_TRUE(built.has_value());
  auto pressure = BuildHeldCellValues<double>(built->scene->test_grid.grid, 5.0);
  ASSERT_TRUE(pressure.has_value());
  ASSERT_TRUE(ApplyPressureOffset(built->equations, pressure->values, *built->scene->held.buffers).has_value());
  for (std::size_t place = 0; place < ComputeCellPlaceCount(built->scene->test_grid.grid); ++place) {
    EXPECT_EQ(pressure->values.data()[place], 5.0) << place;
  }
  EXPECT_EQ(ToPressureArrays(*built->scene->held.buffers).blobs.data()[0].pressure_offset, 0.0);
}

TEST(ApplyPressureOffset, StaleEquations_IsWrongStageOrder) {
  std::optional<SealedFixture> sealed = BuildSealedFixture();
  ASSERT_TRUE(sealed.has_value());
  const EquationScene& scene = *sealed->fixture.scene;
  auto pressure = BuildHeldCellValues<double>(scene.test_grid.grid, 1.0);
  ASSERT_TRUE(pressure.has_value());
  sealed->equations.build_number += 1;
  const std::expected<void, PressureFailure> done =
      ApplyPressureOffset(sealed->equations, pressure->values, *scene.held.buffers);
  ASSERT_FALSE(done.has_value());
  EXPECT_EQ(done.error().error, PressureError::kWrongStageOrder);
  const std::expected<void, PressureFailure> zero_mean =
      ApplyZeroMeanToSealedBlobs(sealed->equations, pressure->values, *scene.held.buffers);
  ASSERT_FALSE(zero_mean.has_value());
  EXPECT_EQ(zero_mean.error().error, PressureError::kWrongStageOrder);
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::pressure
