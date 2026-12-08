#include "fluidity/pressure/coupled_solve_pieces.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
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
#include "fluidity/pressure/pressure_solve.h"
#include "fluidity/pressure/pressure_solve_internal.h"
#include "fluidity/pressure/pressure_status_record.h"
#include "fluidity/pressure/solve_pieces_steps.h"
#include "fluidity/pressure/testing/box_scenes.h"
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

// Sets the mixed-size scene's inputs for the tests of the given terms: a bulk stiffness, a carried pressure, a velocity
// before pressure and an added volume rate at every place, a cell made solid beside liquid, and a solid volume rate of
// 0.02 m3/s on the piece between them (an open piece that holds no connection).
void ApplyEveryGivenTerm(EquationScene& scene) {
  ApplyStiffness(scene);
  ApplyCarriedPattern(scene);
  for (std::size_t place = 0; place < ComputeFacePlaceCount(scene.test_grid.grid); ++place) {
    scene.arrays.velocity_before_pressure.data()[place] = 0.05 * std::cos(static_cast<double>(place) + 2.0);
  }
  for (std::size_t place = 0; place < ComputeCellPlaceCount(scene.test_grid.grid); ++place) {
    scene.arrays.added_volume_rate.data()[place] = 1e-4 * static_cast<double>(1 + (place % 3));
  }
  const grid::GridTables tables = scene.test_grid.grid.tables(RunOn::kCpu);
  PressureArrays& arrays = ToPressureArrays(*scene.held.buffers);
  for (std::uint32_t place = 0; place < ComputeFacePlaceCount(scene.test_grid.grid); ++place) {
    if (tables.face_piece_kinds[place] != grid::FacePieceKind::kBetweenCells) {
      continue;
    }
    const std::uint32_t cell_low = grid::FindCellLow(tables, grid::FacePlaceIndex{place}).value;
    const std::uint32_t cell_high = grid::FindCellHigh(tables, grid::FacePlaceIndex{place}).value;
    if (arrays.cell_geometry.data()[cell_low].content == CellContent::kLiquid
        && arrays.cell_geometry.data()[cell_high].content == CellContent::kLiquid) {
      arrays.cell_geometry.data()[cell_high].content = CellContent::kSolid;
      arrays.face_piece_geometry.data()[place].solid_volume_rate = 0.02;
      return;
    }
  }
}

// The flow imbalance of every cell place from the geometry alone (m3/s, as ComputeFlowImbalance defines it): every face
// piece with an equation end adds open_area x velocity + solid_volume_rate, with `velocity` at a connection and the
// velocity before pressure at every other piece; the low cell loses it, the high cell gains it. `scale` gets the sum
// of the absolute values of the terms of each cell.
std::vector<double> ComputeFlowImbalanceFromGeometry(
    const SceneEquations& built,
    const grid::FaceValues<double>& velocity,
    std::vector<double>& scale
) {
  const grid::StaggeredGrid& staggered_grid = built.scene->test_grid.grid;
  const grid::GridTables tables = staggered_grid.tables(RunOn::kCpu);
  const CellGeometry* cells = built.scene->geometry.cells->data();
  const FacePieceGeometry* pieces = built.scene->geometry.face_pieces->data();
  std::vector<bool> is_connection(ComputeFacePlaceCount(staggered_grid), false);
  for (const CellConnection& connection : ReadConnections(built)) {
    is_connection[connection.face_piece_index.value] = true;
  }
  std::vector<double> expected(ComputeCellPlaceCount(staggered_grid), 0.0);
  scale.assign(expected.size(), 0.0);
  for (std::uint32_t place = 0; place < ComputeFacePlaceCount(staggered_grid); ++place) {
    if (tables.face_piece_kinds[place] == grid::FacePieceKind::kNotAPiece) {
      continue;
    }
    const std::uint32_t cell_low = grid::FindCellLow(tables, grid::FacePlaceIndex{place}).value;
    const std::uint32_t cell_high = grid::FindCellHigh(tables, grid::FacePlaceIndex{place}).value;
    const double velocity_of_piece =
        is_connection[place] ? velocity.data()[place] : built.scene->arrays.velocity_before_pressure.data()[place];
    const double flow = (pieces[place].open_area * velocity_of_piece) + pieces[place].solid_volume_rate;
    if (cell_low != grid::kNoIndex && ComputeHasEquation(cells[cell_low].content)) {
      expected[cell_low] -= flow;
      scale[cell_low] += std::abs(flow);
    }
    if (cell_high != grid::kNoIndex && ComputeHasEquation(cells[cell_high].content)) {
      expected[cell_high] += flow;
      scale[cell_high] += std::abs(flow);
    }
  }
  return expected;
}

TEST(ComputeVolumeError, GivenTerms_MatchADirectSumFromTheGeometry) {
  const std::optional<SceneEquations> built =
      BuildEquationsOfScene(BuildMixedSizeScene(RunOn::kCpu, {.x = 4, .y = 4, .z = 4}, 0.0), ApplyEveryGivenTerm);
  ASSERT_TRUE(built.has_value());
  const grid::StaggeredGrid& staggered_grid = built->scene->test_grid.grid;
  const std::size_t cell_place_count = ComputeCellPlaceCount(staggered_grid);
  const std::size_t face_place_count = ComputeFacePlaceCount(staggered_grid);
  auto pressure = BuildHeldCellValues<double>(staggered_grid, 0.0);
  auto velocity = BuildHeldFaceValues<double>(staggered_grid, 0.0);
  auto velocity_change = BuildHeldFaceValues<double>(staggered_grid, 0.0);
  auto pressure_change = BuildHeldCellValues<double>(staggered_grid, 0.0);
  auto included = BuildHeldCellValues<double>(staggered_grid, kSentinel);
  auto included_before = BuildHeldCellValues<double>(staggered_grid, kSentinel);
  auto left_out = BuildHeldCellValues<double>(staggered_grid, kSentinel);
  auto left_out_change = BuildHeldCellValues<double>(staggered_grid, kSentinel);
  ASSERT_TRUE(pressure.has_value() && velocity.has_value() && velocity_change.has_value());
  ASSERT_TRUE(pressure_change.has_value() && included.has_value() && included_before.has_value());
  ASSERT_TRUE(left_out.has_value() && left_out_change.has_value());
  const grid::FaceValues<double>& velocity_before = built->scene->arrays.velocity_before_pressure;
  const grid::CellValues<double>& carried = built->scene->arrays.carried_pressure;
  // The velocity is the one before pressure with a change at the connections only: SolvePressure leaves the other
  // face places as they are.
  for (std::size_t place = 0; place < face_place_count; ++place) {
    velocity->values.data()[place] = velocity_before.data()[place];
  }
  for (const CellConnection& connection : ReadConnections(*built)) {
    const std::size_t place = connection.face_piece_index.value;
    velocity->values.data()[place] = velocity_before.data()[place] + ToPatternVelocity(place);
  }
  for (std::size_t place = 0; place < face_place_count; ++place) {
    velocity_change->values.data()[place] = velocity->values.data()[place] - velocity_before.data()[place];
  }
  for (std::size_t place = 0; place < cell_place_count; ++place) {
    pressure->values.data()[place] = ToPatternPressure(place);
    pressure_change->values.data()[place] = pressure->values.data()[place] - carried.data()[place];
  }
  ASSERT_TRUE(
      ComputeVolumeError(built->equations, pressure->values, velocity->values, GivenTerms::kIncluded, included->values)
          .has_value()
  );
  ASSERT_TRUE(
      ComputeVolumeError(built->equations, carried, velocity_before, GivenTerms::kIncluded, included_before->values)
          .has_value()
  );
  ASSERT_TRUE(
      ComputeVolumeError(built->equations, pressure->values, velocity->values, GivenTerms::kLeftOut, left_out->values)
          .has_value()
  );
  ASSERT_TRUE(ComputeVolumeError(
                  built->equations,
                  pressure_change->values,
                  velocity_change->values,
                  GivenTerms::kLeftOut,
                  left_out_change->values
  )
                  .has_value());

  // The direct sums: the flow of the geometry, and the flow of the connections' open areas alone.
  std::vector<double> flow_scale;
  const std::vector<double> flow = ComputeFlowImbalanceFromGeometry(*built, velocity->values, flow_scale);
  std::vector<double> open_flow(cell_place_count, 0.0);
  std::vector<double> open_flow_scale(cell_place_count, 0.0);
  for (const CellConnection& connection : ReadConnections(*built)) {
    const double term = connection.open_area * velocity->values.data()[connection.face_piece_index.value];
    if (connection.equation_low != kNoEquation) {
      const std::uint32_t place = ReadCellEquations(*built)[connection.equation_low].cell_index.value;
      open_flow[place] -= term;
      open_flow_scale[place] += std::abs(term);
    }
    if (connection.equation_high != kNoEquation) {
      const std::uint32_t place = ReadCellEquations(*built)[connection.equation_high].cell_index.value;
      open_flow[place] += term;
      open_flow_scale[place] += std::abs(term);
    }
  }
  // The solid volume rate of each cell place, from the geometry: the part of the flow that no velocity makes.
  const grid::GridTables tables = staggered_grid.tables(RunOn::kCpu);
  std::vector<double> solid_rate_of_cell(cell_place_count, 0.0);
  bool is_solid_piece_present = false;
  for (std::size_t place = 0; place < face_place_count; ++place) {
    const double solid_rate = built->scene->geometry.face_pieces->data()[place].solid_volume_rate;
    if (solid_rate == 0.0 || tables.face_piece_kinds[place] == grid::FacePieceKind::kNotAPiece) {
      continue;
    }
    is_solid_piece_present = true;
    const std::uint32_t cell_low =
        grid::FindCellLow(tables, grid::FacePlaceIndex{static_cast<std::uint32_t>(place)}).value;
    const std::uint32_t cell_high =
        grid::FindCellHigh(tables, grid::FacePlaceIndex{static_cast<std::uint32_t>(place)}).value;
    if (cell_low != grid::kNoIndex) {
      solid_rate_of_cell[cell_low] -= solid_rate;
    }
    if (cell_high != grid::kNoIndex) {
      solid_rate_of_cell[cell_high] += solid_rate;
    }
  }
  ASSERT_TRUE(is_solid_piece_present);
  bool is_any_solid_rate_counted = false;
  for (const CellEquation& equation : ReadCellEquations(*built)) {
    const std::uint32_t place = equation.cell_index.value;
    const double added = built->scene->arrays.added_volume_rate.data()[place];
    const double squeeze = equation.squeeze_allowance * pressure->values.data()[place];
    const double squeeze_carried = equation.squeeze_allowance * carried.data()[place];
    const double included_expected = flow[place] + added - (squeeze - squeeze_carried);
    const double included_scale = flow_scale[place] + std::abs(added) + squeeze + squeeze_carried;
    EXPECT_GT(added, 0.0);
    EXPECT_NEAR(included->values.data()[place], included_expected, 1e-14 * included_scale) << "cell place " << place;
    const double left_out_expected = open_flow[place] - squeeze;
    EXPECT_NEAR(left_out->values.data()[place], left_out_expected, 1e-14 * (open_flow_scale[place] + squeeze))
        << "cell place " << place;
    // The form is linear: the change of kIncluded from (velocity before pressure, carried pressure) to
    // (velocity, pressure) is kLeftOut of the changes.
    const double change = included->values.data()[place] - included_before->values.data()[place];
    EXPECT_NEAR(change, left_out_change->values.data()[place], 1e-14 * (included_scale + flow_scale[place]))
        << "cell place " << place;
    is_any_solid_rate_counted = is_any_solid_rate_counted || solid_rate_of_cell[place] != 0.0;
  }
  EXPECT_TRUE(is_any_solid_rate_counted);
}

TEST(ComputeVolumeError, LeftOut_IsTheSameWhateverTheGivenTermsAre) {
  // Two scenes with the same geometry and different carried pressure, added volume rate and velocity before pressure
  // give the same kLeftOut volume error for the same pressure and velocity.
  const std::optional<SceneEquations> plain =
      BuildEquationsOfScene(BuildMixedSizeScene(RunOn::kCpu, {.x = 4, .y = 4, .z = 4}, 0.0), ApplyStiffness);
  const std::optional<SceneEquations> given =
      BuildEquationsOfScene(BuildMixedSizeScene(RunOn::kCpu, {.x = 4, .y = 4, .z = 4}, 0.0), [](EquationScene& scene) {
        ApplyStiffness(scene);
        ApplyCarriedPattern(scene);
        for (std::size_t place = 0; place < ComputeFacePlaceCount(scene.test_grid.grid); ++place) {
          scene.arrays.velocity_before_pressure.data()[place] = 0.05 * std::cos(static_cast<double>(place) + 2.0);
        }
        for (std::size_t place = 0; place < ComputeCellPlaceCount(scene.test_grid.grid); ++place) {
          scene.arrays.added_volume_rate.data()[place] = 1e-4;
        }
      });
  ASSERT_TRUE(plain.has_value() && given.has_value());
  const grid::StaggeredGrid& plain_grid = plain->scene->test_grid.grid;
  const grid::StaggeredGrid& given_grid = given->scene->test_grid.grid;
  auto pressure = BuildHeldCellValues<double>(given_grid, 0.0);
  auto velocity = BuildHeldFaceValues<double>(given_grid, 0.0);
  auto plain_error = BuildHeldCellValues<double>(plain_grid, kSentinel);
  auto given_error = BuildHeldCellValues<double>(given_grid, kSentinel);
  ASSERT_TRUE(pressure.has_value() && velocity.has_value() && plain_error.has_value() && given_error.has_value());
  for (std::size_t place = 0; place < ComputeCellPlaceCount(given_grid); ++place) {
    pressure->values.data()[place] = ToPatternPressure(place);
  }
  for (std::size_t place = 0; place < ComputeFacePlaceCount(given_grid); ++place) {
    velocity->values.data()[place] = ToPatternVelocity(place);
  }
  // The grids of the two scenes are the same grid built twice, with the same version, so the arrays bind to both.
  ASSERT_TRUE(ComputeVolumeError(
                  plain->equations,
                  pressure->values,
                  velocity->values,
                  GivenTerms::kLeftOut,
                  plain_error->values
  )
                  .has_value());
  ASSERT_TRUE(ComputeVolumeError(
                  given->equations,
                  pressure->values,
                  velocity->values,
                  GivenTerms::kLeftOut,
                  given_error->values
  )
                  .has_value());
  for (const CellEquation& equation : ReadCellEquations(*given)) {
    const std::uint32_t place = equation.cell_index.value;
    EXPECT_EQ(plain_error->values.data()[place], given_error->values.data()[place]) << "cell place " << place;
  }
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

TEST(CoupledSolvePieces, BlobFormsWithoutBlobBuffer_IsBadInput) {
  // The column of the sealed gas tests: one sealed gas blob over twenty liquid cells.
  std::unique_ptr<SealedGasColumn> column = BuildSealedGasColumn(4);
  ASSERT_NE(column, nullptr);
  const auto with_blob = BuildPressureEquations(column->inputs(), *column->scene->held.buffers);
  ASSERT_TRUE(with_blob.has_value());
  ASSERT_EQ(with_blob->sealed_gas_blob_count, 1U);
  const grid::StaggeredGrid& staggered_grid = column->scene->test_grid.grid;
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
  EXPECT_EQ(ComputePressurePush(*with_blob, cells->values, faces->values).error().error, PressureError::kBadInput);
  EXPECT_EQ(
      ComputePressurePush(*with_blob, cells->values, GivenTerms::kLeftOut, faces->values).error().error,
      PressureError::kBadInput
  );
  EXPECT_EQ(
      ComputeVolumeError(*with_blob, cells->values, faces->values, GivenTerms::kIncluded, other_cells->values)
          .error()
          .error,
      PressureError::kBadInput
  );
  EXPECT_EQ(ComputeOwnWeight(*with_blob, nullptr, cells->values).error().error, PressureError::kBadInput);
  EXPECT_EQ(ComputeStartPressure(*with_blob, other_cells->values).error().error, PressureError::kBadInput);
  expect_nothing_written();

  // The same column with material faces only (two lids on the top layer's pieces to the gas) and no blob: every form
  // succeeds.
  BoxScene& scene = *column->scene;
  std::vector<BlockingMaterialFace> lids;
  for (const std::int32_t x : {0, 1}) {
    const grid::FacePlaceIndex piece = scene.FindFaceBetween({.x = x, .y = 0, .z = 4}, {.x = x, .y = 0, .z = 5});
    ASSERT_NE(piece.value, grid::kNoIndex);
    lids.push_back({
        .face_piece_index = piece,
        .material_set = 0,
        .blocked_area = 1e-3,
        .face_mass = 0.5,
        .velocity_before_pressure = 0.0,
        .coverage_volume_rate = 0.0,
    });
  }
  std::ranges::sort(lids, [](const BlockingMaterialFace& first, const BlockingMaterialFace& second) {
    return first.face_piece_index.value < second.face_piece_index.value;
  });
  EquationInputs face_inputs = scene.inputs();
  face_inputs.blocking_material_faces = std::span<const BlockingMaterialFace>(lids);
  const auto with_faces = BuildPressureEquations(face_inputs, *scene.held.buffers);
  ASSERT_TRUE(with_faces.has_value());
  ASSERT_EQ(with_faces->sealed_gas_blob_count, 0U);
  ASSERT_EQ(with_faces->blocking_material_face_count, 2U);
  EXPECT_TRUE(ComputePressurePush(*with_faces, cells->values, faces->values).has_value());
  EXPECT_TRUE(ComputePressurePush(*with_faces, cells->values, GivenTerms::kLeftOut, faces->values).has_value());
  EXPECT_TRUE(ComputeVolumeError(*with_faces, cells->values, faces->values, GivenTerms::kIncluded, other_cells->values)
                  .has_value());
  EXPECT_TRUE(ComputeOwnWeight(*with_faces, nullptr, cells->values).has_value());
  EXPECT_TRUE(ComputeStartPressure(*with_faces, other_cells->values).has_value());
}

TEST(CoupledSolvePieces, ArraysOfAnotherBlockCount_AreWrongGridVersion) {
  const std::optional<SceneEquations> built =
      BuildEquationsOfScene(BuildMixedSizeScene(RunOn::kCpu, {.x = 4, .y = 4, .z = 4}, 0.0), ApplyNothing);
  const std::optional<SceneEquations> other = BuildEquationsOfScene(BuildOneCellScene(RunOn::kCpu), ApplyNothing);
  ASSERT_TRUE(built.has_value() && other.has_value());
  // The one-cell grid has 1 block, the mixed-size grid 2.
  const grid::StaggeredGrid& other_grid = other->scene->test_grid.grid;
  auto cells = BuildHeldCellValues<double>(other_grid, 0.0);
  auto other_cells = BuildHeldCellValues<double>(other_grid, 0.0);
  auto faces = BuildHeldFaceValues<double>(other_grid, 0.0);
  auto cell_marks = BuildHeldCellValues<std::uint8_t>(other_grid, std::uint8_t{0});
  auto face_marks = BuildHeldFaceValues<std::uint8_t>(other_grid, std::uint8_t{0});
  ASSERT_TRUE(cells.has_value() && other_cells.has_value() && faces.has_value());
  ASSERT_TRUE(cell_marks.has_value() && face_marks.has_value());
  EXPECT_EQ(
      ComputePressurePush(built->equations, cells->values, GivenTerms::kLeftOut, faces->values).error().error,
      PressureError::kWrongGridVersion
  );
  EXPECT_EQ(
      ComputeVolumeError(built->equations, cells->values, faces->values, GivenTerms::kIncluded, other_cells->values)
          .error()
          .error,
      PressureError::kWrongGridVersion
  );
  EXPECT_EQ(ComputeOwnWeight(built->equations, nullptr, cells->values).error().error, PressureError::kWrongGridVersion);
  EXPECT_EQ(ComputeStartPressure(built->equations, cells->values).error().error, PressureError::kWrongGridVersion);
  EXPECT_EQ(
      ComputeWasSolved(built->equations, face_marks->values, cell_marks->values).error().error,
      PressureError::kWrongGridVersion
  );
}

TEST(CoupledSolvePieces, ArraysOfAnotherVersionWithTheSameBlockCount_AreWrongGridVersion) {
  const std::optional<SceneEquations> built = BuildEquationsOfScene(BuildOneCellScene(RunOn::kCpu), ApplyNothing);
  ASSERT_TRUE(built.has_value());
  // The arrays are bound to the grid's version; the equations claim the next version, with the same block count.
  PressureEquations next_version = built->equations;
  ++next_version.grid_version.value;
  const grid::StaggeredGrid& staggered_grid = built->scene->test_grid.grid;
  auto cells = BuildHeldCellValues<double>(staggered_grid, 0.0);
  auto other_cells = BuildHeldCellValues<double>(staggered_grid, 0.0);
  auto faces = BuildHeldFaceValues<double>(staggered_grid, 0.0);
  auto cell_marks = BuildHeldCellValues<std::uint8_t>(staggered_grid, std::uint8_t{0});
  auto face_marks = BuildHeldFaceValues<std::uint8_t>(staggered_grid, std::uint8_t{0});
  ASSERT_TRUE(cells.has_value() && other_cells.has_value() && faces.has_value());
  ASSERT_TRUE(cell_marks.has_value() && face_marks.has_value());
  EXPECT_EQ(
      ComputePressurePush(next_version, cells->values, GivenTerms::kLeftOut, faces->values).error().error,
      PressureError::kWrongGridVersion
  );
  EXPECT_EQ(
      ComputeVolumeError(next_version, cells->values, faces->values, GivenTerms::kIncluded, other_cells->values)
          .error()
          .error,
      PressureError::kWrongGridVersion
  );
  EXPECT_EQ(ComputeOwnWeight(next_version, nullptr, cells->values).error().error, PressureError::kWrongGridVersion);
  EXPECT_EQ(ComputeStartPressure(next_version, cells->values).error().error, PressureError::kWrongGridVersion);
  EXPECT_EQ(
      ComputeWasSolved(next_version, face_marks->values, cell_marks->values).error().error,
      PressureError::kWrongGridVersion
  );
}

TEST(ComputePressurePush, PressureNotFinite_IsBadInputAtTheFirstConnection) {
  const std::optional<SceneEquations> built = BuildEquationsOfScene(BuildOneCellScene(RunOn::kCpu), ApplyNothing);
  ASSERT_TRUE(built.has_value());
  const grid::StaggeredGrid& staggered_grid = built->scene->test_grid.grid;
  auto pressure = BuildHeldCellValues<double>(staggered_grid, std::numeric_limits<double>::quiet_NaN());
  auto push = BuildHeldFaceValues<double>(staggered_grid, kSentinel);
  ASSERT_TRUE(pressure.has_value() && push.has_value());
  for (const GivenTerms given_terms : {GivenTerms::kIncluded, GivenTerms::kLeftOut}) {
    const std::expected<void, PressureFailure> done =
        ComputePressurePush(built->equations, pressure->values, given_terms, push->values);
    ASSERT_FALSE(done.has_value());
    EXPECT_EQ(done.error().error, PressureError::kBadInput);
    EXPECT_EQ(done.error().face_piece_index.value, ReadConnections(*built)[0].face_piece_index.value);
  }
}

TEST(ComputePressurePush, PushThatOverflows_IsNotFiniteAtTheFacePiece) {
  const std::optional<SceneEquations> built = BuildEquationsOfScene(BuildOneCellScene(RunOn::kCpu), ApplyNothing);
  ASSERT_TRUE(built.has_value());
  const grid::StaggeredGrid& staggered_grid = built->scene->test_grid.grid;
  auto pressure = BuildHeldCellValues<double>(staggered_grid, 1e10);
  auto push = BuildHeldFaceValues<double>(staggered_grid, kSentinel);
  ASSERT_TRUE(pressure.has_value() && push.has_value());
  ReadConnectionsToEdit(*built)[0].open_area = 1e308;
  const std::expected<void, PressureFailure> done =
      ComputePressurePush(built->equations, pressure->values, GivenTerms::kLeftOut, push->values);
  ASSERT_FALSE(done.has_value());
  EXPECT_EQ(done.error().error, PressureError::kNotFinite);
  EXPECT_EQ(done.error().face_piece_index.value, ReadConnections(*built)[0].face_piece_index.value);
}

TEST(ComputeVolumeError, PressureNotFinite_IsBadInputAtTheCell) {
  const std::optional<SceneEquations> built = BuildEquationsOfScene(BuildOneCellScene(RunOn::kCpu), ApplyNothing);
  ASSERT_TRUE(built.has_value());
  const grid::StaggeredGrid& staggered_grid = built->scene->test_grid.grid;
  auto pressure = BuildHeldCellValues<double>(staggered_grid, 0.0);
  auto velocity = BuildHeldFaceValues<double>(staggered_grid, 0.0);
  auto volume_error = BuildHeldCellValues<double>(staggered_grid, kSentinel);
  ASSERT_TRUE(pressure.has_value() && velocity.has_value() && volume_error.has_value());
  const std::uint32_t cell = ReadCellEquations(*built)[0].cell_index.value;
  pressure->values.data()[cell] = std::numeric_limits<double>::infinity();
  for (const GivenTerms given_terms : {GivenTerms::kIncluded, GivenTerms::kLeftOut}) {
    const std::expected<void, PressureFailure> done =
        ComputeVolumeError(built->equations, pressure->values, velocity->values, given_terms, volume_error->values);
    ASSERT_FALSE(done.has_value());
    EXPECT_EQ(done.error().error, PressureError::kBadInput);
    EXPECT_EQ(done.error().cell_index.value, cell);
  }
}

TEST(ComputeVolumeError, ErrorThatOverflows_IsNotFiniteAtTheCell) {
  const std::optional<SceneEquations> built = BuildEquationsOfScene(BuildOneCellScene(RunOn::kCpu), ApplyNothing);
  ASSERT_TRUE(built.has_value());
  const grid::StaggeredGrid& staggered_grid = built->scene->test_grid.grid;
  auto pressure = BuildHeldCellValues<double>(staggered_grid, 1e10);
  auto velocity = BuildHeldFaceValues<double>(staggered_grid, 0.0);
  auto volume_error = BuildHeldCellValues<double>(staggered_grid, kSentinel);
  ASSERT_TRUE(pressure.has_value() && velocity.has_value() && volume_error.has_value());
  // A squeeze allowance of 1e308 m3/(Pa s) times 1e10 Pa does not fit a double.
  PressureArrays& arrays = ToPressureArrays(*built->scene->held.buffers);
  arrays.cell_equations.data()[0].squeeze_allowance = 1e308;
  const std::expected<void, PressureFailure> done = ComputeVolumeError(
      built->equations,
      pressure->values,
      velocity->values,
      GivenTerms::kIncluded,
      volume_error->values
  );
  ASSERT_FALSE(done.has_value());
  EXPECT_EQ(done.error().error, PressureError::kNotFinite);
  EXPECT_EQ(done.error().cell_index.value, ReadCellEquations(*built)[0].cell_index.value);
}

TEST(ComputeWasSolved, SealedGasBlobsInTheEquations_AreAccepted) {
  const std::optional<SceneEquations> built = BuildEquationsOfScene(BuildOneCellScene(RunOn::kCpu), ApplyNothing);
  ASSERT_TRUE(built.has_value());
  PressureEquations with_blob = built->equations;
  with_blob.sealed_gas_blob_count = 1;  // Set by hand: the test needs only the count, not a built blob.
  const grid::StaggeredGrid& staggered_grid = built->scene->test_grid.grid;
  auto cell_marks = BuildHeldCellValues<std::uint8_t>(staggered_grid, std::uint8_t{9});
  auto face_marks = BuildHeldFaceValues<std::uint8_t>(staggered_grid, std::uint8_t{9});
  ASSERT_TRUE(cell_marks.has_value() && face_marks.has_value());
  ASSERT_TRUE(ComputeWasSolved(with_blob, face_marks->values, cell_marks->values).has_value());
  EXPECT_EQ(cell_marks->values.data()[ReadCellEquations(*built)[0].cell_index.value], 1);
  EXPECT_EQ(face_marks->values.data()[ReadConnections(*built)[0].face_piece_index.value], 1);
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

TEST(ApplyZeroMeanToSealedBlobs, OpenAndSealedBlobsTogether_ChangeOnlyTheSealedOne) {
  ThreeBodies bodies = BuildThreeBodies();
  ASSERT_NE(bodies.scene, nullptr);
  BoxScene& scene = *bodies.scene;
  const auto built = BuildPressureEquations(scene.inputs(), *scene.held.buffers);
  ASSERT_TRUE(built.has_value());
  ASSERT_EQ(built->blobs.size(), 3U);
  auto values = BuildHeldCellValues<double>(scene.test_grid.grid, kSentinel);
  ASSERT_TRUE(values.has_value());
  for (const grid::CellCoord coord : bodies.open) {
    values->values.data()[scene.PlaceOf(coord)] = 5.0;
  }
  for (const grid::CellCoord coord : bodies.squeezable) {
    values->values.data()[scene.PlaceOf(coord)] = 6.0;
  }
  const std::array<double, 3> sealed_values = {10.0, 20.0, 30.0};
  for (std::size_t index = 0; index < 3; ++index) {
    values->values.data()[scene.PlaceOf(bodies.sealed[index])] = sealed_values[index];
  }
  ASSERT_TRUE(ApplyZeroMeanToSealedBlobs(*built, values->values, *scene.held.buffers).has_value());
  // The three sealed cells have one volume each, so their mean 20 Pa is taken off.
  for (std::size_t index = 0; index < 3; ++index) {
    EXPECT_NEAR(values->values.data()[scene.PlaceOf(bodies.sealed[index])], sealed_values[index] - 20.0, 1e-12);
  }
  for (const grid::CellCoord coord : bodies.open) {
    EXPECT_EQ(values->values.data()[scene.PlaceOf(coord)], 5.0);
  }
  for (const grid::CellCoord coord : bodies.squeezable) {
    EXPECT_EQ(values->values.data()[scene.PlaceOf(coord)], 6.0);
  }
}

TEST(ApplyPressureOffset, OpenAndSealedBlobsTogether_ChangeOnlyTheSealedOne) {
  ThreeBodies bodies = BuildThreeBodies();
  ASSERT_NE(bodies.scene, nullptr);
  BoxScene& scene = *bodies.scene;
  for (const grid::CellCoord coord : bodies.sealed) {
    scene.arrays.carried_pressure.data()[scene.PlaceOf(coord)] = 100.0;
  }
  const auto built = BuildPressureEquations(scene.inputs(), *scene.held.buffers);
  ASSERT_TRUE(built.has_value());
  ASSERT_EQ(built->blobs.size(), 3U);
  auto pressure = BuildHeldCellValues<double>(scene.test_grid.grid, kSentinel);
  ASSERT_TRUE(pressure.has_value());
  for (const grid::CellCoord coord : bodies.open) {
    pressure->values.data()[scene.PlaceOf(coord)] = 5.0;
  }
  for (const grid::CellCoord coord : bodies.squeezable) {
    pressure->values.data()[scene.PlaceOf(coord)] = 6.0;
  }
  const std::array<double, 3> sealed_values = {10.0, 20.0, 30.0};
  for (std::size_t index = 0; index < 3; ++index) {
    pressure->values.data()[scene.PlaceOf(bodies.sealed[index])] = sealed_values[index];
  }
  ASSERT_TRUE(ApplyPressureOffset(*built, pressure->values, *scene.held.buffers).has_value());
  // The sealed mean 20 Pa moves to the carried mean 100 Pa: a shift of 80 Pa.
  for (std::size_t index = 0; index < 3; ++index) {
    EXPECT_NEAR(
        pressure->values.data()[scene.PlaceOf(bodies.sealed[index])],
        sealed_values[index] + 80.0,
        1e-12 * 100.0
    );
  }
  for (const grid::CellCoord coord : bodies.open) {
    EXPECT_EQ(pressure->values.data()[scene.PlaceOf(coord)], 5.0);
  }
  for (const grid::CellCoord coord : bodies.squeezable) {
    EXPECT_EQ(pressure->values.data()[scene.PlaceOf(coord)], 6.0);
  }
  const PressureArrays& arrays = ToPressureArrays(*scene.held.buffers);
  std::size_t sealed_count = 0;
  for (std::size_t blob = 0; blob < built->blobs.size(); ++blob) {
    const double offset = arrays.blobs.data()[blob].pressure_offset;
    if (arrays.blobs.data()[blob].blob_class == BlobClass::kSealed) {
      EXPECT_NEAR(offset, 80.0, 1e-12 * 100.0);
      ++sealed_count;
    } else {
      EXPECT_EQ(offset, 0.0);
    }
  }
  EXPECT_EQ(sealed_count, 1U);
}

TEST(ApplyPressureOffset, ArraysOfAnotherVersion_AreWrongGridVersion) {
  const std::optional<SceneEquations> built = BuildEquationsOfScene(BuildOneCellScene(RunOn::kCpu), ApplyNothing);
  ASSERT_TRUE(built.has_value());
  PressureEquations next_version = built->equations;
  ++next_version.grid_version.value;
  auto pressure = BuildHeldCellValues<double>(built->scene->test_grid.grid, 1.0);
  ASSERT_TRUE(pressure.has_value());
  const std::expected<void, PressureFailure> offset =
      ApplyPressureOffset(next_version, pressure->values, *built->scene->held.buffers);
  ASSERT_FALSE(offset.has_value());
  EXPECT_EQ(offset.error().error, PressureError::kWrongGridVersion);
  const std::expected<void, PressureFailure> zero_mean =
      ApplyZeroMeanToSealedBlobs(next_version, pressure->values, *built->scene->held.buffers);
  ASSERT_FALSE(zero_mean.has_value());
  EXPECT_EQ(zero_mean.error().error, PressureError::kWrongGridVersion);
}

TEST(ComputeVolumeErrorRate, MinusZeroVolumeError_GivesPlusZero) {
  // Both halves report the worst rate, and the GPU's largest rate starts at +0.0, so the shared step must not hand on
  // the sign of a negative zero: |-0.0| is +0.0.
  const CellEquation equation = {.filled_volume = 2.0};
  const PieceValue rate = ComputeVolumeErrorRate(equation, -0.0);
  ASSERT_EQ(rate.error, PressureError::kNone);
  EXPECT_EQ(std::bit_cast<std::uint64_t>(rate.value), std::bit_cast<std::uint64_t>(0.0));
  const CellErrorTerms terms = ComputeErrorTermsOfEquation(equation, -0.0, 1e-5);
  ASSERT_EQ(terms.error, PressureError::kNone);
  EXPECT_EQ(std::bit_cast<std::uint64_t>(terms.rate), std::bit_cast<std::uint64_t>(0.0));
  EXPECT_EQ(std::bit_cast<std::uint64_t>(terms.absolute_error), std::bit_cast<std::uint64_t>(0.0));
  const PieceValue negative = ComputeVolumeErrorRate(equation, -3.0);
  ASSERT_EQ(negative.error, PressureError::kNone);
  EXPECT_EQ(negative.value, 1.5);
}

// ---- Blocking-material faces ----

// Two liquid cells of 0.1 m side by side, (1,1,1) and (2,1,1), with the piece between them blocked by a material of A
// 0.01 m2 and m 0.5 kg in a step of 0.01 s: g = dt A^2 / m = 2e-6 m3/(Pa s). The cells have no connection and no
// squeeze allowance, so every value of the pieces is the face's.
struct MaterialCells {
  std::unique_ptr<BoxScene> scene;
  std::vector<BlockingMaterialFace> faces;
  PressureEquations equations;
  std::uint32_t low_equation = 0;
  std::uint32_t high_equation = 0;
  std::uint32_t low_place = 0;
  std::uint32_t high_place = 0;
};

bool BuildMaterialCells(double velocity_before_pressure, MaterialCells& cells) {
  cells.scene = BuildBoxScene({.x = 4, .y = 4, .z = 4}, BoxBuffers::kBuild, 4);
  EXPECT_NE(cells.scene, nullptr);
  if (cells.scene == nullptr) {
    return false;
  }
  BoxScene& scene = *cells.scene;
  scene.MakeLiquid({.x = 1, .y = 1, .z = 1});
  scene.MakeLiquid({.x = 2, .y = 1, .z = 1});
  const grid::FacePlaceIndex piece = scene.FindFaceBetween({.x = 1, .y = 1, .z = 1}, {.x = 2, .y = 1, .z = 1});
  EXPECT_NE(piece.value, grid::kNoIndex);
  cells.faces.push_back({
      .face_piece_index = piece,
      .material_set = 0,
      .blocked_area = 0.01,
      .face_mass = 0.5,
      .velocity_before_pressure = velocity_before_pressure,
      .coverage_volume_rate = 0.0,
  });
  EquationInputs inputs = scene.inputs();
  inputs.geometry.step_duration = 0.01;
  inputs.blocking_material_faces = std::span<const BlockingMaterialFace>(cells.faces);
  const auto built = BuildPressureEquations(inputs, *scene.held.buffers);
  EXPECT_TRUE(built.has_value());
  if (!built.has_value()) {
    return false;
  }
  cells.equations = *built;
  cells.low_place = scene.PlaceOf({.x = 1, .y = 1, .z = 1});
  cells.high_place = scene.PlaceOf({.x = 2, .y = 1, .z = 1});
  cells.low_equation = scene.EquationIndexOf(cells.low_place);
  cells.high_equation = scene.EquationIndexOf(cells.high_place);
  return true;
}

TEST(MaterialFacesAccepted, MatchHandValues_OwnWeightIsNotScaled) {
  MaterialCells cells;
  ASSERT_TRUE(BuildMaterialCells(0.0, cells));
  const grid::StaggeredGrid& staggered_grid = cells.scene->test_grid.grid;
  auto own_weight = BuildHeldCellValues<double>(staggered_grid, kSentinel);
  auto scale = BuildHeldFaceValues<double>(staggered_grid, 0.25);
  ASSERT_TRUE(own_weight.has_value() && scale.has_value());
  // +2e-6 in each cell whatever the scale: g is never multiplied by a connection scale.
  ASSERT_TRUE(ComputeOwnWeight(cells.equations, nullptr, own_weight->values).has_value());
  EXPECT_NEAR(own_weight->values.data()[cells.low_place], 2e-6, 1e-15);
  EXPECT_NEAR(own_weight->values.data()[cells.high_place], 2e-6, 1e-15);
  for (const double factor : {0.0, 0.25, 1.0}) {
    for (std::size_t place = 0; place < ComputeFacePlaceCount(staggered_grid); ++place) {
      scale->values.data()[place] = factor;
    }
    ASSERT_TRUE(ComputeOwnWeight(cells.equations, &scale->values, own_weight->values).has_value());
    EXPECT_NEAR(own_weight->values.data()[cells.low_place], 2e-6, 1e-15) << "scale " << factor;
    EXPECT_NEAR(own_weight->values.data()[cells.high_place], 2e-6, 1e-15) << "scale " << factor;
  }
  // The cell equations hold the same weight.
  const PressureArrays& arrays = ToPressureArrays(*cells.scene->held.buffers);
  EXPECT_EQ(own_weight->values.data()[cells.low_place], arrays.cell_equations.data()[cells.low_equation].own_weight);
}

TEST(MaterialFacesAccepted, MatchHandValues_LeftOutVolumeErrorCarriesTheFaceFlow) {
  MaterialCells cells;
  ASSERT_TRUE(BuildMaterialCells(0.0, cells));
  const grid::StaggeredGrid& staggered_grid = cells.scene->test_grid.grid;
  auto pressure = BuildHeldCellValues<double>(staggered_grid, 0.0);
  auto velocity = BuildHeldFaceValues<double>(staggered_grid, 0.0);
  auto volume_error = BuildHeldCellValues<double>(staggered_grid, kSentinel);
  ASSERT_TRUE(pressure.has_value() && velocity.has_value() && volume_error.has_value());
  pressure->values.data()[cells.low_place] = 1.0;
  pressure->values.data()[cells.high_place] = 0.0;
  ASSERT_TRUE(ComputeVolumeError(
                  cells.equations,
                  pressure->values,
                  velocity->values,
                  GivenTerms::kLeftOut,
                  volume_error->values
  )
                  .has_value());
  // The face moves A dt A / m (p_low - p_high) = 2e-6 m3/s from the low cell to the high cell.
  EXPECT_NEAR(volume_error->values.data()[cells.low_place], -2e-6, 1e-15);
  EXPECT_NEAR(volume_error->values.data()[cells.high_place], 2e-6, 1e-15);
  // The pressures swapped, the flow reverses.
  pressure->values.data()[cells.low_place] = 0.0;
  pressure->values.data()[cells.high_place] = 1.0;
  ASSERT_TRUE(ComputeVolumeError(
                  cells.equations,
                  pressure->values,
                  velocity->values,
                  GivenTerms::kLeftOut,
                  volume_error->values
  )
                  .has_value());
  EXPECT_NEAR(volume_error->values.data()[cells.low_place], 2e-6, 1e-15);
  EXPECT_NEAR(volume_error->values.data()[cells.high_place], -2e-6, 1e-15);
}

TEST(MaterialFacesAccepted, MatchHandValues_IncludedVolumeErrorAddsTheFlowBeforePressure) {
  MaterialCells cells;
  ASSERT_TRUE(BuildMaterialCells(0.2, cells));  // A u = 0.01 x 0.2 = 2e-3 m3/s from the low to the high cell.
  const grid::StaggeredGrid& staggered_grid = cells.scene->test_grid.grid;
  auto pressure = BuildHeldCellValues<double>(staggered_grid, 0.0);
  auto velocity = BuildHeldFaceValues<double>(staggered_grid, 0.0);
  auto volume_error = BuildHeldCellValues<double>(staggered_grid, kSentinel);
  ASSERT_TRUE(pressure.has_value() && velocity.has_value() && volume_error.has_value());
  ASSERT_TRUE(ComputeVolumeError(
                  cells.equations,
                  pressure->values,
                  velocity->values,
                  GivenTerms::kIncluded,
                  volume_error->values
  )
                  .has_value());
  EXPECT_NEAR(volume_error->values.data()[cells.low_place], -2e-3, 1e-15);
  EXPECT_NEAR(volume_error->values.data()[cells.high_place], 2e-3, 1e-15);
  pressure->values.data()[cells.low_place] = 1.0;
  ASSERT_TRUE(ComputeVolumeError(
                  cells.equations,
                  pressure->values,
                  velocity->values,
                  GivenTerms::kIncluded,
                  volume_error->values
  )
                  .has_value());
  EXPECT_NEAR(volume_error->values.data()[cells.low_place], -2e-3 - 2e-6, 1e-15);
  EXPECT_NEAR(volume_error->values.data()[cells.high_place], 2e-3 + 2e-6, 1e-15);
}

TEST(MaterialFacesAccepted, MatchHandValues_FaceWithOneSolvedEndPushesOnlyItsCell) {
  // A lid: the face of the piece between the liquid cell (1,1,1) and the solid cell above it. Its pressure at the solid
  // end is 0, so the face carries g p from the cell for a pressure p, and the cell loses 2e-6 m3/s per Pa.
  std::unique_ptr<BoxScene> scene = BuildBoxScene({.x = 4, .y = 4, .z = 4}, BoxBuffers::kBuild, 4);
  ASSERT_NE(scene, nullptr);
  scene->MakeLiquid({.x = 1, .y = 1, .z = 1});
  const grid::FacePlaceIndex piece = scene->FindFaceBetween({.x = 1, .y = 1, .z = 1}, {.x = 1, .y = 1, .z = 2});
  ASSERT_NE(piece.value, grid::kNoIndex);
  const std::vector<BlockingMaterialFace> faces = {
      {.face_piece_index = piece, .material_set = 0, .blocked_area = 0.01, .face_mass = 0.5},
  };
  EquationInputs inputs = scene->inputs();
  inputs.geometry.step_duration = 0.01;
  inputs.blocking_material_faces = std::span<const BlockingMaterialFace>(faces);
  const auto equations = BuildPressureEquations(inputs, *scene->held.buffers);
  ASSERT_TRUE(equations.has_value());
  const grid::StaggeredGrid& staggered_grid = scene->test_grid.grid;
  auto pressure = BuildHeldCellValues<double>(staggered_grid, 0.0);
  auto velocity = BuildHeldFaceValues<double>(staggered_grid, 0.0);
  auto volume_error = BuildHeldCellValues<double>(staggered_grid, kSentinel);
  auto own_weight = BuildHeldCellValues<double>(staggered_grid, kSentinel);
  ASSERT_TRUE(pressure.has_value() && velocity.has_value() && volume_error.has_value() && own_weight.has_value());
  const std::uint32_t place = scene->PlaceOf({.x = 1, .y = 1, .z = 1});
  pressure->values.data()[place] = 3.0;
  ASSERT_TRUE(
      ComputeVolumeError(*equations, pressure->values, velocity->values, GivenTerms::kLeftOut, volume_error->values)
          .has_value()
  );
  EXPECT_NEAR(volume_error->values.data()[place], -6e-6, 1e-15);
  ASSERT_TRUE(ComputeOwnWeight(*equations, nullptr, own_weight->values).has_value());
  EXPECT_NEAR(own_weight->values.data()[place], 2e-6, 1e-15);
}

TEST(MaterialFacesAccepted, CheckFlowImbalance_CountsTheFaceFlowFromThePressure) {
  // The two cells of the hand case with a velocity before pressure of 0.2 m/s hold -2e-3 and +2e-3 m3/s before any
  // pressure. The face moves g (p_low - p_high) from the low cell to the high cell, so a pressure difference of -1000
  // Pa (2e-6 x -1000 = -2e-3, so the face carries 2e-3 back) cancels both; the opposite difference doubles them.
  MaterialCells cells;
  ASSERT_TRUE(BuildMaterialCells(0.2, cells));
  const grid::StaggeredGrid& staggered_grid = cells.scene->test_grid.grid;
  auto pressure = BuildHeldCellValues<double>(staggered_grid, 0.0);
  auto velocity = BuildHeldFaceValues<double>(staggered_grid, 0.0);
  ASSERT_TRUE(pressure.has_value() && velocity.has_value());
  const SolveSettings settings = {.max_volume_error_rate = 1e-9};
  pressure->values.data()[cells.high_place] = 1000.0;
  const auto report =
      CheckFlowImbalance(cells.equations, pressure->values, velocity->values, settings, *cells.scene->held.buffers);
  ASSERT_TRUE(report.has_value());
  EXPECT_NEAR(report->max_volume_error_rate, 0.0, 1e-9);
  pressure->values.data()[cells.high_place] = -1000.0;
  const auto failed =
      CheckFlowImbalance(cells.equations, pressure->values, velocity->values, settings, *cells.scene->held.buffers);
  ASSERT_FALSE(failed.has_value());
  EXPECT_EQ(failed.error().error, PressureError::kNotConverged);
}

// The two cells of the hand case with one free solid that pushes on the low cell, and, when `has_face`, the blocking-
// material face between the cells.
struct FaceAndFreeSolid {
  std::unique_ptr<BoxScene> scene;
  std::vector<BlockingMaterialFace> faces;
  PressureEquations equations;
  std::uint32_t low_place = 0;
  std::uint32_t high_place = 0;
};

bool BuildFaceAndFreeSolid(bool has_face, FaceAndFreeSolid& built) {
  built.scene = BuildBoxScene({.x = 4, .y = 4, .z = 4}, BoxBuffers::kBuild, 4);
  EXPECT_NE(built.scene, nullptr);
  if (built.scene == nullptr) {
    return false;
  }
  BoxScene& scene = *built.scene;
  scene.MakeLiquid({.x = 1, .y = 1, .z = 1});
  scene.MakeLiquid({.x = 2, .y = 1, .z = 1});
  built.low_place = scene.PlaceOf({.x = 1, .y = 1, .z = 1});
  built.high_place = scene.PlaceOf({.x = 2, .y = 1, .z = 1});
  const grid::FacePlaceIndex piece = scene.FindFaceBetween({.x = 1, .y = 1, .z = 1}, {.x = 2, .y = 1, .z = 1});
  EXPECT_NE(piece.value, grid::kNoIndex);
  if (has_face) {
    built.faces.push_back({
        .face_piece_index = piece,
        .material_set = 0,
        .blocked_area = 0.01,
        .face_mass = 0.5,
        .velocity_before_pressure = 0.2,
        .coverage_volume_rate = 0.0,
    });
  }
  const FreeSolidInertia solid = {
      .mass = 2.0,
      .inertia_at_start = {.xx = 0.5, .xy = 0, .xz = 0, .yx = 0, .yy = 0.5, .yz = 0, .zx = 0, .zy = 0, .zz = 0.5},
  };
  const FreeSolidPush push = {
      .solid_index = 0,
      .equation_index = scene.EquationIndexOf(built.low_place),
      .force_per_pressure = {.x = 0.01, .y = 0.0, .z = 0.02},
      .torque_per_pressure = {.x = 0.0, .y = 0.001, .z = 0.0},
  };
  scene.arrays.free_solids = {solid};
  scene.arrays.free_solid_pushes = {push};
  EquationInputs inputs = scene.inputs();
  inputs.geometry.step_duration = 0.01;
  inputs.blocking_material_faces = std::span<const BlockingMaterialFace>(built.faces);
  const auto equations = BuildPressureEquations(inputs, *scene.held.buffers);
  EXPECT_TRUE(equations.has_value());
  if (!equations.has_value()) {
    return false;
  }
  built.equations = *equations;
  return true;
}

TEST(MaterialFacesAccepted, FreeSolidOutflowRates_AreTheSameWhetherOrNotTheFaceIsThere) {
  // The free-solid term reads the pushes and the pressure only, so a material face changes nothing in it: the outflow
  // rate of the equations with the face is the one of the equations without it, and is not 0 for a pressure in the
  // pushed cell.
  FaceAndFreeSolid with_face;
  FaceAndFreeSolid without_face;
  ASSERT_TRUE(BuildFaceAndFreeSolid(true, with_face));
  ASSERT_TRUE(BuildFaceAndFreeSolid(false, without_face));
  const std::size_t place_count = 64;  // One block of cell places.
  std::vector<double> outflow_with(place_count, 0.0);
  std::vector<double> outflow_without(place_count, 0.0);
  std::vector<double> pressure(place_count, 0.0);
  pressure[with_face.low_place] = 10.0;
  ASSERT_TRUE(ApplyFreeSolidOutflowRates(
                  with_face.equations,
                  pressure.data(),
                  outflow_with.data(),
                  *with_face.scene->held.buffers
  )
                  .has_value());
  ASSERT_TRUE(ApplyFreeSolidOutflowRates(
                  without_face.equations,
                  pressure.data(),
                  outflow_without.data(),
                  *without_face.scene->held.buffers
  )
                  .has_value());
  EXPECT_NE(outflow_with[with_face.low_place], 0.0);
  EXPECT_EQ(outflow_with[with_face.low_place], outflow_without[without_face.low_place]);
  EXPECT_EQ(outflow_with[with_face.high_place], outflow_without[without_face.high_place]);
}

TEST(MaterialFacesAccepted, CheckFlowImbalance_WithFaceBesideFreeSolid_CountsTheFaceFlow) {
  // The face of the hand case (u = 0.2 m/s) holds -2e-3 and +2e-3 m3/s before any pressure. The free solid pushes on
  // the low cell, whose pressure is 0, so it takes no volume (its push sum is 0); a pressure of +1000 Pa in the high
  // cell makes the face carry -2e-6 x 1000 = -2e-3 m3/s back (p_low - p_high = -1000), and both cells balance.
  FaceAndFreeSolid built;
  ASSERT_TRUE(BuildFaceAndFreeSolid(true, built));
  const grid::StaggeredGrid& staggered_grid = built.scene->test_grid.grid;
  auto pressure = BuildHeldCellValues<double>(staggered_grid, 0.0);
  auto velocity = BuildHeldFaceValues<double>(staggered_grid, 0.0);
  ASSERT_TRUE(pressure.has_value() && velocity.has_value());
  pressure->values.data()[built.high_place] = 1000.0;
  const SolveSettings settings = {.max_volume_error_rate = 1e-9};
  const auto report =
      CheckFlowImbalance(built.equations, pressure->values, velocity->values, settings, *built.scene->held.buffers);
  ASSERT_TRUE(report.has_value());
  EXPECT_NEAR(report->max_volume_error_rate, 0.0, 1e-9);
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::pressure
