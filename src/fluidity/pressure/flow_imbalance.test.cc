#include "fluidity/pressure/flow_imbalance.h"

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

#include "fluidity/base/axis.h"
#include "fluidity/base/run_on.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/pressure/cell_equation_math.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_equations_steps.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/testing/held_values.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

// clang-tidy: a test expands one branch for each EXPECT_ macro, so a loop of checks counts as complex.
// NOLINTBEGIN(readability-function-cognitive-complexity)

constexpr double kSentinel = 7777.0;  // Written before a call, so a place the call forgets to write shows.

// A scene and the equations built from it.
struct SceneEquations {
  std::unique_ptr<EquationScene> scene;
  PressureEquations equations;
};

void ApplyNothing(EquationScene& /*scene*/) {
}

// Builds the equations of `scene` after `change` has set the scene's input arrays and geometry.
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

std::optional<SceneEquations> BuildOneCellEquations() {
  return BuildEquationsOfScene(BuildOneCellScene(RunOn::kCpu), ApplyNothing);
}

std::optional<SceneEquations> BuildMixedSizeEquations() {
  return BuildEquationsOfScene(BuildMixedSizeScene(RunOn::kCpu, {.x = 4, .y = 4, .z = 4}, 0.0), ApplyNothing);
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

// A velocity before pressure that differs from face to face, in m/s.
double ToPatternVelocityBeforePressure(std::size_t place) {
  return 0.05 * std::cos(static_cast<double>(place) + 2.0);
}

// Gives every face place the velocity before pressure ToPatternVelocityBeforePressure.
void ApplyBeforePressurePattern(EquationScene& scene) {
  const std::size_t face_place_count =
      std::size_t{scene.test_grid.grid.counts().cell_blocks} * grid::kFacePlacesPerBlock;
  for (std::size_t place = 0; place < face_place_count; ++place) {
    scene.arrays.velocity_before_pressure.data()[place] = ToPatternVelocityBeforePressure(place);
  }
}

// Finds the lowest face place between a cell that holds liquid and a solid cell, or grid::kNoIndex.
std::uint32_t FindPieceToSolidCell(const EquationScene& scene) {
  const grid::StaggeredGrid& staggered_grid = scene.test_grid.grid;
  const grid::GridTables tables = staggered_grid.tables(RunOn::kCpu);
  const CellGeometry* cells = scene.geometry.cells->data();
  for (std::uint32_t place = 0; place < ComputeFacePlaceCount(staggered_grid); ++place) {
    if (tables.face_piece_kinds[place] != grid::FacePieceKind::kBetweenCells) {
      continue;
    }
    const std::uint32_t cell_low = grid::FindCellLow(tables, grid::FacePlaceIndex{place}).value;
    const std::uint32_t cell_high = grid::FindCellHigh(tables, grid::FacePlaceIndex{place}).value;
    const bool is_low_liquid = cells[cell_low].content == CellContent::kLiquid;
    const bool is_high_liquid = cells[cell_high].content == CellContent::kLiquid;
    const bool is_low_solid = cells[cell_low].content == CellContent::kSolid;
    const bool is_high_solid = cells[cell_high].content == CellContent::kSolid;
    if ((is_low_liquid && is_high_solid) || (is_low_solid && is_high_liquid)) {
      return place;
    }
  }
  return grid::kNoIndex;
}

// Gives every face place a velocity before pressure, makes the high cell of the lowest face piece between two liquid
// cells a solid cell, and gives that piece a solid volume rate of 0.02 m3/s: an open piece to a solid cell, which holds
// no connection but has a flow before pressure.
void ApplyOpenPieceToSolidAndRate(EquationScene& scene) {
  ApplyBeforePressurePattern(scene);
  const grid::StaggeredGrid& staggered_grid = scene.test_grid.grid;
  const grid::GridTables tables = staggered_grid.tables(RunOn::kCpu);
  PressureArrays& arrays = ToPressureArrays(*scene.held.buffers);
  for (std::uint32_t place = 0; place < ComputeFacePlaceCount(staggered_grid); ++place) {
    if (tables.face_piece_kinds[place] != grid::FacePieceKind::kBetweenCells) {
      continue;
    }
    const std::uint32_t cell_low = grid::FindCellLow(tables, grid::FacePlaceIndex{place}).value;
    const std::uint32_t cell_high = grid::FindCellHigh(tables, grid::FacePlaceIndex{place}).value;
    const bool is_between_liquid = arrays.cell_geometry.data()[cell_low].content == CellContent::kLiquid
        && arrays.cell_geometry.data()[cell_high].content == CellContent::kLiquid;
    if (is_between_liquid) {
      arrays.cell_geometry.data()[cell_high].content = CellContent::kSolid;
      arrays.face_piece_geometry.data()[place].solid_volume_rate = 0.02;
      return;
    }
  }
}

// The flow imbalance of every cell place from the geometry alone, m3/s: every face piece with an equation end adds
// open_area x velocity + solid_volume_rate, with `velocity` at a connection and the velocity before pressure at every
// other piece, in ascending face place; the low cell loses it, the high cell gains it. `scale` gets the sum of the
// absolute values of the terms of each cell.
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

TEST(ComputeFlowImbalance, OneFaceInflow_IsPositive) {
  const std::optional<SceneEquations> built = BuildOneCellEquations();
  ASSERT_TRUE(built.has_value());
  const grid::StaggeredGrid& staggered_grid = built->scene->test_grid.grid;
  auto velocity = BuildHeldFaceValues<double>(staggered_grid, 0.0);
  auto flow_imbalance = BuildHeldCellValues<double>(staggered_grid, kSentinel);
  ASSERT_TRUE(velocity.has_value() && flow_imbalance.has_value());
  // 1 m/s along +x through the low x face piece of 1 m2: 1 m3/s enters the cell.
  const std::span<const CellConnection> connections = ReadConnections(*built);
  ASSERT_EQ(connections.size(), 6U);
  std::size_t low_x_places = 0;
  for (const CellConnection& connection : connections) {
    const bool is_low_x =
        connection.equation_low == kNoEquation && grid::ToAxis(connection.face_piece_index) == Axis::kX;
    if (is_low_x) {
      velocity->values.data()[connection.face_piece_index.value] = 1.0;
      ++low_x_places;
    }
  }
  ASSERT_EQ(low_x_places, 1U);

  const std::expected<void, PressureFailure> done =
      ComputeFlowImbalance(built->equations, velocity->values, flow_imbalance->values);
  ASSERT_TRUE(done.has_value());
  const std::span<const CellEquation> cell_equations = ReadCellEquations(*built);
  ASSERT_EQ(cell_equations.size(), 1U);
  EXPECT_NEAR(flow_imbalance->values.data()[cell_equations[0].cell_index.value], 1.0, 1e-15);
}

TEST(ComputeFlowImbalance, MixedSizeScene_MatchesAnIndependentSumOverFacePieces) {
  const std::optional<SceneEquations> built = BuildMixedSizeEquations();
  ASSERT_TRUE(built.has_value());
  const grid::StaggeredGrid& staggered_grid = built->scene->test_grid.grid;
  auto velocity = BuildHeldFaceValues<double>(staggered_grid, 0.0);
  auto flow_imbalance = BuildHeldCellValues<double>(staggered_grid, kSentinel);
  ASSERT_TRUE(velocity.has_value() && flow_imbalance.has_value());
  const std::size_t face_place_count = ComputeFacePlaceCount(staggered_grid);
  for (std::size_t place = 0; place < face_place_count; ++place) {
    velocity->values.data()[place] = ToPatternVelocity(place);
  }
  ASSERT_TRUE(ComputeFlowImbalance(built->equations, velocity->values, flow_imbalance->values).has_value());

  // The reference walks the face pieces of the geometry: an open piece takes its flow out of its low cell and puts it
  // into its high cell, when that cell holds liquid or gas.
  const grid::GridTables tables = staggered_grid.tables(RunOn::kCpu);
  const CellGeometry* cells = built->scene->geometry.cells->data();
  const FacePieceGeometry* pieces = built->scene->geometry.face_pieces->data();
  std::vector<double> expected(ComputeCellPlaceCount(staggered_grid), 0.0);
  for (std::uint32_t place = 0; place < face_place_count; ++place) {
    if (tables.face_piece_kinds[place] == grid::FacePieceKind::kNotAPiece || !(pieces[place].open_area > 0.0)) {
      continue;
    }
    const grid::FacePlaceIndex face{place};
    const std::uint32_t cell_low = grid::FindCellLow(tables, face).value;
    const std::uint32_t cell_high = grid::FindCellHigh(tables, face).value;
    const double flow = pieces[place].open_area * velocity->values.data()[place];
    if (cell_low != grid::kNoIndex && ComputeHasEquation(cells[cell_low].content)) {
      expected[cell_low] -= flow;
    }
    if (cell_high != grid::kNoIndex && ComputeHasEquation(cells[cell_high].content)) {
      expected[cell_high] += flow;
    }
  }
  for (std::size_t place = 0; place < expected.size(); ++place) {
    EXPECT_NEAR(flow_imbalance->values.data()[place], expected[place], 1e-15) << "cell place " << place;
  }
}

// The flow imbalance of the velocity before pressure is the build's flow_imbalance_before_pressure, bit for bit: the
// same face pieces, signs and order.
void CheckFlowImbalanceEqualsTheBuilds(const SceneEquations& built) {
  const grid::StaggeredGrid& staggered_grid = built.scene->test_grid.grid;
  auto flow_imbalance = BuildHeldCellValues<double>(staggered_grid, kSentinel);
  ASSERT_TRUE(flow_imbalance.has_value());
  ASSERT_TRUE(
      ComputeFlowImbalance(built.equations, built.scene->arrays.velocity_before_pressure, flow_imbalance->values)
          .has_value()
  );
  bool is_any_nonzero = false;
  for (const CellEquation& equation : ReadCellEquations(built)) {
    EXPECT_EQ(flow_imbalance->values.data()[equation.cell_index.value], equation.flow_imbalance_before_pressure)
        << "cell place " << equation.cell_index.value;
    is_any_nonzero = is_any_nonzero || equation.flow_imbalance_before_pressure != 0.0;
  }
  EXPECT_TRUE(is_any_nonzero);
}

TEST(ComputeFlowImbalance, AtTheVelocityBeforePressure_EqualsTheBuildOnTheMixedSizeScene) {
  const std::optional<SceneEquations> built = BuildEquationsOfScene(
      BuildMixedSizeScene(RunOn::kCpu, {.x = 4, .y = 4, .z = 4}, 0.0),
      ApplyBeforePressurePattern
  );
  ASSERT_TRUE(built.has_value());
  CheckFlowImbalanceEqualsTheBuilds(*built);
}

TEST(ComputeFlowImbalance, AtTheVelocityBeforePressure_EqualsTheBuildWithOpenPieceToSolid) {
  const std::optional<SceneEquations> built = BuildEquationsOfScene(
      BuildMixedSizeScene(RunOn::kCpu, {.x = 4, .y = 4, .z = 4}, 0.0),
      ApplyOpenPieceToSolidAndRate
  );
  ASSERT_TRUE(built.has_value());
  // The piece is open, has a solid volume rate and is no connection.
  const std::uint32_t place = FindPieceToSolidCell(*built->scene);
  ASSERT_NE(place, grid::kNoIndex);
  EXPECT_GT(built->scene->geometry.face_pieces->data()[place].open_area, 0.0);
  EXPECT_EQ(built->scene->geometry.face_pieces->data()[place].solid_volume_rate, 0.02);
  for (const CellConnection& connection : ReadConnections(*built)) {
    EXPECT_NE(connection.face_piece_index.value, place);
  }
  CheckFlowImbalanceEqualsTheBuilds(*built);
}

TEST(ComputeFlowImbalance, AtAnotherVelocity_AddsTheChangeAtTheConnectionsToEveryPiece) {
  const std::optional<SceneEquations> built = BuildEquationsOfScene(
      BuildMixedSizeScene(RunOn::kCpu, {.x = 4, .y = 4, .z = 4}, 0.0),
      ApplyOpenPieceToSolidAndRate
  );
  ASSERT_TRUE(built.has_value());
  const grid::StaggeredGrid& staggered_grid = built->scene->test_grid.grid;
  auto velocity = BuildHeldFaceValues<double>(staggered_grid, 0.0);
  auto flow_imbalance = BuildHeldCellValues<double>(staggered_grid, kSentinel);
  ASSERT_TRUE(velocity.has_value() && flow_imbalance.has_value());
  // The velocity before pressure everywhere, and another velocity at the connections.
  for (std::size_t place = 0; place < ComputeFacePlaceCount(staggered_grid); ++place) {
    velocity->values.data()[place] = built->scene->arrays.velocity_before_pressure.data()[place];
  }
  for (const CellConnection& connection : ReadConnections(*built)) {
    velocity->values.data()[connection.face_piece_index.value] = ToPatternVelocity(connection.face_piece_index.value);
  }
  ASSERT_TRUE(ComputeFlowImbalance(built->equations, velocity->values, flow_imbalance->values).has_value());
  std::vector<double> scale;
  const std::vector<double> expected = ComputeFlowImbalanceFromGeometry(*built, velocity->values, scale);
  for (const CellEquation& equation : ReadCellEquations(*built)) {
    const std::uint32_t place = equation.cell_index.value;
    EXPECT_NEAR(flow_imbalance->values.data()[place], expected[place], 1e-14 * scale[place]) << "cell place " << place;
  }
}

TEST(ComputeFaceInertia, IsAreaDistanceDensity) {
  const std::optional<SceneEquations> built = BuildMixedSizeEquations();
  ASSERT_TRUE(built.has_value());
  const grid::StaggeredGrid& staggered_grid = built->scene->test_grid.grid;
  auto face_inertia = BuildHeldFaceValues<double>(staggered_grid, kSentinel);
  ASSERT_TRUE(face_inertia.has_value());
  ASSERT_TRUE(ComputeFaceInertia(built->equations, face_inertia->values).has_value());

  const FacePieceGeometry* pieces = built->scene->geometry.face_pieces->data();
  std::vector<bool> is_connection(ComputeFacePlaceCount(staggered_grid), false);
  for (const CellConnection& connection : ReadConnections(*built)) {
    const std::uint32_t place = connection.face_piece_index.value;
    is_connection[place] = true;
    const double expected = pieces[place].open_area * pieces[place].pressure_distance * connection.face_density;
    EXPECT_NEAR(face_inertia->values.data()[place], expected, 1e-12 * expected) << "face place " << place;
  }
  for (std::size_t place = 0; place < is_connection.size(); ++place) {
    if (!is_connection[place]) {
      EXPECT_EQ(face_inertia->values.data()[place], 0.0) << "face place " << place;
    }
  }
}

TEST(ComputePressurePush, OneCellInAir_IsStepTimesAreaTimesTheDifference) {
  const std::optional<SceneEquations> built = BuildOneCellEquations();
  ASSERT_TRUE(built.has_value());
  const grid::StaggeredGrid& staggered_grid = built->scene->test_grid.grid;
  auto pressure = BuildHeldCellValues<double>(staggered_grid, 100.0);
  auto push = BuildHeldFaceValues<double>(staggered_grid, kSentinel);
  ASSERT_TRUE(pressure.has_value() && push.has_value());
  ASSERT_TRUE(ComputePressurePush(built->equations, pressure->values, push->values).has_value());

  // 100 Pa in the cell, 0 Pa in the air on every side, 1 m2 pieces: the cell is the low end of its high faces
  // (+dt x 100) and the high end of its low faces (-dt x 100).
  const double expected = kEquationStepDuration * 1.0 * 100.0;
  for (const CellConnection& connection : ReadConnections(*built)) {
    const bool is_cell_low = connection.equation_low != kNoEquation;
    EXPECT_NEAR(
        push->values.data()[connection.face_piece_index.value],
        is_cell_low ? expected : -expected,
        1e-12 * expected
    );
  }
}

TEST(ApplyPressure, EqualsPushOverInertia) {
  const std::optional<SceneEquations> built = BuildMixedSizeEquations();
  ASSERT_TRUE(built.has_value());
  const grid::StaggeredGrid& staggered_grid = built->scene->test_grid.grid;
  auto pressure = BuildHeldCellValues<double>(staggered_grid, 0.0);
  auto push = BuildHeldFaceValues<double>(staggered_grid, kSentinel);
  auto face_inertia = BuildHeldFaceValues<double>(staggered_grid, kSentinel);
  auto velocity = BuildHeldFaceValues<double>(staggered_grid, 0.25);
  ASSERT_TRUE(pressure.has_value() && push.has_value() && face_inertia.has_value() && velocity.has_value());
  for (std::size_t place = 0; place < ComputeCellPlaceCount(staggered_grid); ++place) {
    pressure->values.data()[place] = ToPatternPressure(place);
  }
  ASSERT_TRUE(ComputePressurePush(built->equations, pressure->values, push->values).has_value());
  ASSERT_TRUE(ComputeFaceInertia(built->equations, face_inertia->values).has_value());
  ASSERT_TRUE(ApplyPressure(built->equations, pressure->values, velocity->values).has_value());

  const PressureArrays& arrays = ToPressureArrays(*built->scene->held.buffers);
  std::vector<bool> is_connection(ComputeFacePlaceCount(staggered_grid), false);
  for (const CellConnection& connection : ReadConnections(*built)) {
    const std::uint32_t place = connection.face_piece_index.value;
    is_connection[place] = true;
    const double change = push->values.data()[place] / face_inertia->values.data()[place];
    EXPECT_NEAR(velocity->values.data()[place], 0.25 + change, 1e-15) << "face place " << place;
    // The closed form of cell_equation_math.h, the pressure at an air end being the reference pressure.
    const double pressure_low = connection.equation_low == kNoEquation
        ? connection.reference_pressure
        : pressure->values.data()[arrays.cell_equations.data()[connection.equation_low].cell_index.value];
    const double pressure_high = connection.equation_high == kNoEquation
        ? connection.reference_pressure
        : pressure->values.data()[arrays.cell_equations.data()[connection.equation_high].cell_index.value];
    const double closed_form = ComputeVelocityAfterPressure(
        0.25,
        connection.velocity_per_pressure,
        pressure_low,
        pressure_high,
        connection.pressure_jump
    );
    EXPECT_NEAR(velocity->values.data()[place], closed_form, 1e-12) << "face place " << place;
  }
  for (std::size_t place = 0; place < is_connection.size(); ++place) {
    if (!is_connection[place]) {
      EXPECT_EQ(velocity->values.data()[place], 0.25) << "face place " << place;
    }
  }
}

TEST(ApplyPressure, VelocityBeforePressureArray_IsBadInput) {
  std::optional<SceneEquations> built = BuildOneCellEquations();
  ASSERT_TRUE(built.has_value());
  auto pressure = BuildHeldCellValues<double>(built->scene->test_grid.grid, 1.0);
  ASSERT_TRUE(pressure.has_value());
  const std::expected<void, PressureFailure> done =
      ApplyPressure(built->equations, pressure->values, built->scene->arrays.velocity_before_pressure);
  ASSERT_FALSE(done.has_value());
  EXPECT_EQ(done.error().error, PressureError::kBadInput);
}

TEST(ComputeFlowImbalance, VelocityNotFinite_IsBadInputAtTheFacePiece) {
  const std::optional<SceneEquations> built = BuildOneCellEquations();
  ASSERT_TRUE(built.has_value());
  const grid::StaggeredGrid& staggered_grid = built->scene->test_grid.grid;
  auto velocity = BuildHeldFaceValues<double>(staggered_grid, 0.0);
  auto flow_imbalance = BuildHeldCellValues<double>(staggered_grid, 0.0);
  ASSERT_TRUE(velocity.has_value() && flow_imbalance.has_value());
  const std::uint32_t face = ReadConnections(*built)[2].face_piece_index.value;
  velocity->values.data()[face] = std::numeric_limits<double>::quiet_NaN();
  const std::expected<void, PressureFailure> done =
      ComputeFlowImbalance(built->equations, velocity->values, flow_imbalance->values);
  ASSERT_FALSE(done.has_value());
  EXPECT_EQ(done.error().error, PressureError::kBadInput);
  EXPECT_EQ(done.error().face_piece_index.value, face);
}

TEST(ComputeFlowImbalance, SumThatOverflows_IsNotFiniteAtTheCell) {
  const std::optional<SceneEquations> built = BuildOneCellEquations();
  ASSERT_TRUE(built.has_value());
  const grid::StaggeredGrid& staggered_grid = built->scene->test_grid.grid;
  auto velocity = BuildHeldFaceValues<double>(staggered_grid, 0.0);
  auto flow_imbalance = BuildHeldCellValues<double>(staggered_grid, 0.0);
  ASSERT_TRUE(velocity.has_value() && flow_imbalance.has_value());
  // 1e308 m/s enters through both x faces of 1 m2: each flow is finite, their sum is not.
  for (const CellConnection& connection : ReadConnections(*built)) {
    if (grid::ToAxis(connection.face_piece_index) == Axis::kX) {
      const bool is_cell_low = connection.equation_low != kNoEquation;
      velocity->values.data()[connection.face_piece_index.value] = is_cell_low ? -1e308 : 1e308;
    }
  }
  const std::expected<void, PressureFailure> done =
      ComputeFlowImbalance(built->equations, velocity->values, flow_imbalance->values);
  ASSERT_FALSE(done.has_value());
  EXPECT_EQ(done.error().error, PressureError::kNotFinite);
  EXPECT_EQ(done.error().cell_index.value, ReadCellEquations(*built)[0].cell_index.value);
}

TEST(ComputePressurePush, PressureNotFinite_IsBadInputAtTheFirstConnection) {
  const std::optional<SceneEquations> built = BuildOneCellEquations();
  ASSERT_TRUE(built.has_value());
  const grid::StaggeredGrid& staggered_grid = built->scene->test_grid.grid;
  auto pressure = BuildHeldCellValues<double>(staggered_grid, std::numeric_limits<double>::quiet_NaN());
  auto push = BuildHeldFaceValues<double>(staggered_grid, kSentinel);
  ASSERT_TRUE(pressure.has_value() && push.has_value());
  const std::expected<void, PressureFailure> done =
      ComputePressurePush(built->equations, pressure->values, push->values);
  ASSERT_FALSE(done.has_value());
  EXPECT_EQ(done.error().error, PressureError::kBadInput);
  EXPECT_EQ(done.error().face_piece_index.value, ReadConnections(*built)[0].face_piece_index.value);
}

TEST(ComputePressurePush, PushThatOverflows_IsNotFiniteAtTheFacePiece) {
  const std::optional<SceneEquations> built = BuildOneCellEquations();
  ASSERT_TRUE(built.has_value());
  const grid::StaggeredGrid& staggered_grid = built->scene->test_grid.grid;
  auto pressure = BuildHeldCellValues<double>(staggered_grid, 1e10);
  auto push = BuildHeldFaceValues<double>(staggered_grid, kSentinel);
  ASSERT_TRUE(pressure.has_value() && push.has_value());
  // An open area of 1e308 m2 times 1e10 Pa times the step duration does not fit a double.
  ReadConnectionsToEdit(*built)[0].open_area = 1e308;
  const std::expected<void, PressureFailure> done =
      ComputePressurePush(built->equations, pressure->values, push->values);
  ASSERT_FALSE(done.has_value());
  EXPECT_EQ(done.error().error, PressureError::kNotFinite);
  EXPECT_EQ(done.error().face_piece_index.value, ReadConnections(*built)[0].face_piece_index.value);
}

TEST(ComputeFaceInertia, InertiaThatOverflows_IsNotFiniteAtTheFacePiece) {
  const std::optional<SceneEquations> built = BuildOneCellEquations();
  ASSERT_TRUE(built.has_value());
  auto face_inertia = BuildHeldFaceValues<double>(built->scene->test_grid.grid, kSentinel);
  ASSERT_TRUE(face_inertia.has_value());
  // A velocity_per_pressure of 1e-320 (m/s)/Pa makes step_duration x open_area / velocity_per_pressure about 1e317 kg.
  ReadConnectionsToEdit(*built)[0].velocity_per_pressure = 1e-320;
  const std::expected<void, PressureFailure> done = ComputeFaceInertia(built->equations, face_inertia->values);
  ASSERT_FALSE(done.has_value());
  EXPECT_EQ(done.error().error, PressureError::kNotFinite);
  EXPECT_EQ(done.error().face_piece_index.value, ReadConnections(*built)[0].face_piece_index.value);
}

TEST(ApplyPressure, VelocityChangeThatOverflows_IsNotFiniteAtTheFacePiece) {
  const std::optional<SceneEquations> built = BuildOneCellEquations();
  ASSERT_TRUE(built.has_value());
  const grid::StaggeredGrid& staggered_grid = built->scene->test_grid.grid;
  auto pressure = BuildHeldCellValues<double>(staggered_grid, 100.0);
  auto velocity = BuildHeldFaceValues<double>(staggered_grid, 0.0);
  ASSERT_TRUE(pressure.has_value() && velocity.has_value());
  // A velocity_per_pressure of 1e308 gives a face inertia of about 1e-311 kg, so push / face inertia is not finite.
  ReadConnectionsToEdit(*built)[0].velocity_per_pressure = 1e308;
  const std::expected<void, PressureFailure> done = ApplyPressure(built->equations, pressure->values, velocity->values);
  ASSERT_FALSE(done.has_value());
  EXPECT_EQ(done.error().error, PressureError::kNotFinite);
  EXPECT_EQ(done.error().face_piece_index.value, ReadConnections(*built)[0].face_piece_index.value);
}

TEST(ApplyPressure, PressureNotFinite_IsBadInputAtTheFirstConnection) {
  const std::optional<SceneEquations> built = BuildOneCellEquations();
  ASSERT_TRUE(built.has_value());
  const grid::StaggeredGrid& staggered_grid = built->scene->test_grid.grid;
  auto pressure = BuildHeldCellValues<double>(staggered_grid, std::numeric_limits<double>::infinity());
  auto velocity = BuildHeldFaceValues<double>(staggered_grid, 0.0);
  ASSERT_TRUE(pressure.has_value() && velocity.has_value());
  const std::expected<void, PressureFailure> done = ApplyPressure(built->equations, pressure->values, velocity->values);
  ASSERT_FALSE(done.has_value());
  EXPECT_EQ(done.error().error, PressureError::kBadInput);
  EXPECT_EQ(done.error().face_piece_index.value, ReadConnections(*built)[0].face_piece_index.value);
}

TEST(ApplyPressure, VelocityNotFinite_IsBadInputAtTheFacePiece) {
  const std::optional<SceneEquations> built = BuildOneCellEquations();
  ASSERT_TRUE(built.has_value());
  const grid::StaggeredGrid& staggered_grid = built->scene->test_grid.grid;
  auto pressure = BuildHeldCellValues<double>(staggered_grid, 100.0);
  auto velocity = BuildHeldFaceValues<double>(staggered_grid, 0.0);
  ASSERT_TRUE(pressure.has_value() && velocity.has_value());
  const std::uint32_t face = ReadConnections(*built)[3].face_piece_index.value;
  velocity->values.data()[face] = std::numeric_limits<double>::quiet_NaN();
  const std::expected<void, PressureFailure> done = ApplyPressure(built->equations, pressure->values, velocity->values);
  ASSERT_FALSE(done.has_value());
  EXPECT_EQ(done.error().error, PressureError::kBadInput);
  EXPECT_EQ(done.error().face_piece_index.value, face);
}

TEST(FlowImbalancePieces, SealedGasBlobsInTheEquations_AreAcceptedByTheFourPiecesThatSaySo) {
  const std::optional<SceneEquations> built = BuildOneCellEquations();
  ASSERT_TRUE(built.has_value());
  PressureEquations with_blob = built->equations;
  with_blob.sealed_gas_blob_count = 1;  // Set by hand: no build gives one yet.
  const grid::StaggeredGrid& staggered_grid = built->scene->test_grid.grid;
  auto pressure = BuildHeldCellValues<double>(staggered_grid, 100.0);
  auto flow_imbalance = BuildHeldCellValues<double>(staggered_grid, kSentinel);
  auto velocity = BuildHeldFaceValues<double>(staggered_grid, 0.0);
  auto face_inertia = BuildHeldFaceValues<double>(staggered_grid, kSentinel);
  ASSERT_TRUE(pressure.has_value() && flow_imbalance.has_value() && velocity.has_value() && face_inertia.has_value());
  EXPECT_TRUE(ComputeFaceInertia(with_blob, face_inertia->values).has_value());
  EXPECT_TRUE(ApplyPressure(with_blob, pressure->values, velocity->values).has_value());
  EXPECT_TRUE(ComputeFlowImbalance(with_blob, velocity->values, flow_imbalance->values).has_value());
  EXPECT_NE(face_inertia->values.data()[ReadConnections(*built)[0].face_piece_index.value], kSentinel);
  EXPECT_NE(flow_imbalance->values.data()[ReadCellEquations(*built)[0].cell_index.value], kSentinel);
}

TEST(FlowImbalancePieces, StaleEquations_IsWrongStageOrder) {
  std::optional<SceneEquations> built = BuildOneCellEquations();
  ASSERT_TRUE(built.has_value());
  // A second build on the same buffers makes the first equations stale.
  ASSERT_TRUE(BuildPressureEquations(built->scene->inputs(), *built->scene->held.buffers).has_value());
  const grid::StaggeredGrid& staggered_grid = built->scene->test_grid.grid;
  auto cells = BuildHeldCellValues<double>(staggered_grid, 0.0);
  auto faces = BuildHeldFaceValues<double>(staggered_grid, 0.0);
  ASSERT_TRUE(cells.has_value() && faces.has_value());
  EXPECT_EQ(ComputeFaceInertia(built->equations, faces->values).error().error, PressureError::kWrongStageOrder);
  EXPECT_EQ(
      ComputePressurePush(built->equations, cells->values, faces->values).error().error,
      PressureError::kWrongStageOrder
  );
  EXPECT_EQ(
      ApplyPressure(built->equations, cells->values, faces->values).error().error,
      PressureError::kWrongStageOrder
  );
  EXPECT_EQ(
      ComputeFlowImbalance(built->equations, faces->values, cells->values).error().error,
      PressureError::kWrongStageOrder
  );
}

TEST(FlowImbalancePieces, ArraysOfAnotherBlockCount_AreWrongGridVersion) {
  const std::optional<SceneEquations> built = BuildMixedSizeEquations();
  const std::optional<SceneEquations> other = BuildOneCellEquations();
  ASSERT_TRUE(built.has_value() && other.has_value());
  // The one-cell grid has 1 block, the mixed-size grid 2.
  const grid::StaggeredGrid& other_grid = other->scene->test_grid.grid;
  auto cells = BuildHeldCellValues<double>(other_grid, 0.0);
  auto faces = BuildHeldFaceValues<double>(other_grid, 0.0);
  ASSERT_TRUE(cells.has_value() && faces.has_value());
  EXPECT_EQ(ComputeFaceInertia(built->equations, faces->values).error().error, PressureError::kWrongGridVersion);
  EXPECT_EQ(
      ComputePressurePush(built->equations, cells->values, faces->values).error().error,
      PressureError::kWrongGridVersion
  );
  EXPECT_EQ(
      ApplyPressure(built->equations, cells->values, faces->values).error().error,
      PressureError::kWrongGridVersion
  );
  EXPECT_EQ(
      ComputeFlowImbalance(built->equations, faces->values, cells->values).error().error,
      PressureError::kWrongGridVersion
  );
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::pressure
