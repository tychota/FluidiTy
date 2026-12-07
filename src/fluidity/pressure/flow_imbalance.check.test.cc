#include "fluidity/pressure/flow_imbalance.h"

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <utility>

#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_equations_steps.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_solve.h"
#include "fluidity/pressure/testing/held_values.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

// clang-tidy: a test expands one branch for each EXPECT_ macro, so a loop of checks counts as complex.
// NOLINTBEGIN(readability-function-cognitive-complexity)

// A two-cell fixture, its equations, and the arrays a check reads.
struct CheckedFixture {
  TwoCellFixture fixture;
  PressureEquations equations;
  HeldCellValues<double> pressure;
  HeldFaceValues<double> velocity;
};

// The pressures of a check, in Pa.
struct CellPressures {
  double in_large_cell;
  double in_small_cell;
};

// Builds fixture `fixture_number`, its equations, a pressure of `pressure_in_large` and `pressure_in_small` Pa in L and
// S (0 Pa elsewhere) and the velocity that ApplyPressure gives from the fixture's velocity before pressure (0).
std::optional<CheckedFixture> BuildCheckedFixture(int fixture_number, const CellPressures& cell_pressures) {
  std::expected<TwoCellFixture, PressureFailure> built = BuildTwoCellFixture(fixture_number);
  if (!built.has_value()) {
    return std::nullopt;
  }
  CheckedFixture checked;
  checked.fixture = std::move(*built);
  EquationScene& scene = *checked.fixture.scene;
  const std::expected<PressureEquations, PressureFailure> equations =
      BuildPressureEquations(scene.inputs(), *scene.held.buffers);
  if (!equations.has_value()) {
    return std::nullopt;
  }
  checked.equations = *equations;
  std::optional<HeldCellValues<double>> held_pressure = BuildHeldCellValues<double>(scene.test_grid.grid, 0.0);
  std::optional<HeldFaceValues<double>> held_velocity = BuildHeldFaceValues<double>(scene.test_grid.grid, 0.0);
  if (!held_pressure.has_value() || !held_velocity.has_value()) {
    return std::nullopt;
  }
  checked.pressure = std::move(*held_pressure);
  checked.velocity = std::move(*held_velocity);
  checked.pressure.values.data()[checked.fixture.large_cell.value] = cell_pressures.in_large_cell;
  checked.pressure.values.data()[checked.fixture.small_cell.value] = cell_pressures.in_small_cell;
  if (!ApplyPressure(checked.equations, checked.pressure.values, checked.velocity.values).has_value()) {
    return std::nullopt;
  }
  return checked;
}

// Loose enough that no cell of the tests is above the limit.
constexpr SolveSettings kLooseSettings = {
    .max_iterations = 256,
    .max_volume_error_rate = 1.0,
    .jump_error_fraction = 1.0,
    .iterations_per_progress_read = 8,
};

TEST(CheckFlowImbalance, WrongPressure_ReportsHandComputedError) {
  // Fixture 1 at 1.7 Pa in L and 1.4 Pa in S, 0.05 Pa and 0.025 Pa away from the exact 1.75 and 1.375 Pa.
  // Velocity: the L-S piece (distance 0.75 m) (1.7 - 1.4) / 0.75 = +0.4 m/s, the outlet (distance 0.25 m, 1 Pa in the
  // air) (1 - 1.4) / 0.25 = -1.6 m/s. Flows: L-S 0.25 m2 x 0.4 = 0.1 m3/s from L to S; the outlet 0.125 m2 x -1.6 =
  // -0.2 m3/s along +Y, so 0.2 m3/s leaves S.
  // Volume errors, with the solid rate +0.125 m3/s into L and the rate +0.0625 m3/s into S:
  //   L: 0.125 - 0.1 = +0.025 m3/s, rate 0.025 / 1 = 0.025 1/s
  //   S: 0.1 + 0.0625 - 0.2 = -0.0375 m3/s, rate 0.0375 / 0.125 = 0.3 1/s
  std::optional<CheckedFixture> checked = BuildCheckedFixture(1, {.in_large_cell = 1.7, .in_small_cell = 1.4});
  ASSERT_TRUE(checked.has_value());
  EXPECT_NEAR(checked->velocity.values.data()[checked->fixture.large_small_face.value], 0.4, 1e-12);
  EXPECT_NEAR(checked->velocity.values.data()[checked->fixture.outlet_face.value], -1.6, 1e-12);
  ASSERT_EQ(checked->equations.connection_count, 2U);

  const std::expected<FlowImbalanceReport, PressureFailure> report = CheckFlowImbalance(
      checked->equations,
      checked->pressure.values,
      checked->velocity.values,
      kLooseSettings,
      *checked->fixture.scene->held.buffers
  );
  ASSERT_TRUE(report.has_value());
  EXPECT_NEAR(report->max_volume_error_rate, 0.3, 1e-12 * 0.3);
  EXPECT_EQ(report->worst_cell_index.value, checked->fixture.small_cell.value);
  // The step is 1 s: net 0.025 - 0.0375 m3, total 0.025 + 0.0375 m3, norm sqrt(0.025^2 + 0.0375^2) m3/s.
  EXPECT_NEAR(report->net_volume_change, -0.0125, 1e-12 * 0.0125);
  EXPECT_NEAR(report->total_volume_change, 0.0625, 1e-12 * 0.0625);
  EXPECT_NEAR(report->equation_error_norm, std::sqrt(0.00203125), 1e-12 * std::sqrt(0.00203125));
  EXPECT_EQ(report->max_sealed_gas_volume_error_rate, 0.0);
}

TEST(CheckFlowImbalance, WrongPressureAboveTheLimit_IsNotConvergedAtTheWorstCell) {
  std::optional<CheckedFixture> checked = BuildCheckedFixture(1, {.in_large_cell = 1.7, .in_small_cell = 1.4});
  ASSERT_TRUE(checked.has_value());
  const SolveSettings settings = {.max_volume_error_rate = 0.2};
  const std::expected<FlowImbalanceReport, PressureFailure> report = CheckFlowImbalance(
      checked->equations,
      checked->pressure.values,
      checked->velocity.values,
      settings,
      *checked->fixture.scene->held.buffers
  );
  ASSERT_FALSE(report.has_value());
  EXPECT_EQ(report.error().error, PressureError::kNotConverged);
  EXPECT_EQ(report.error().cell_index.value, checked->fixture.small_cell.value);
  EXPECT_NEAR(report.error().magnitude, 0.3, 1e-12);
  EXPECT_EQ(report.error().limit, 0.2);
}

TEST(CheckFlowImbalance, RateBelowTheLimitInEveryCell_IsAccepted) {
  // The limit is on the rate of each cell: 0.025 1/s in L and 0.3 1/s in S, so 0.3 passes (not above).
  std::optional<CheckedFixture> checked = BuildCheckedFixture(1, {.in_large_cell = 1.7, .in_small_cell = 1.4});
  ASSERT_TRUE(checked.has_value());
  // Fixture 1 has a surface tension term, so the norm rule applies too; a fraction of 1 lets it pass.
  const SolveSettings settings = {.max_volume_error_rate = 0.3000001, .jump_error_fraction = 1.0};
  EXPECT_TRUE(CheckFlowImbalance(
                  checked->equations,
                  checked->pressure.values,
                  checked->velocity.values,
                  settings,
                  *checked->fixture.scene->held.buffers
  )
                  .has_value());
}

// The exact pressures and the velocities of one fixture, from the analytic solution.
struct ExactCase {
  int fixture;
  double pressure_in_large;
  double pressure_in_small;
  double large_small_velocity;
  double outlet_velocity;
};

// Checks that the exact pressures of `exact` give the stated velocities and a report of no error, at a limit of 1e-12.
void CheckExactCase(const ExactCase& exact) {
  std::optional<CheckedFixture> checked = BuildCheckedFixture(
      exact.fixture,
      {.in_large_cell = exact.pressure_in_large, .in_small_cell = exact.pressure_in_small}
  );
  ASSERT_TRUE(checked.has_value()) << exact.fixture;
  EXPECT_NEAR(
      checked->velocity.values.data()[checked->fixture.large_small_face.value],
      exact.large_small_velocity,
      1e-9 * exact.large_small_velocity
  );
  EXPECT_NEAR(
      checked->velocity.values.data()[checked->fixture.outlet_face.value],
      exact.outlet_velocity,
      1e-9 * std::abs(exact.outlet_velocity)
  );
  const SolveSettings strict = {.max_volume_error_rate = 1e-12};
  const std::expected<FlowImbalanceReport, PressureFailure> report = CheckFlowImbalance(
      checked->equations,
      checked->pressure.values,
      checked->velocity.values,
      strict,
      *checked->fixture.scene->held.buffers
  );
  ASSERT_TRUE(report.has_value()) << exact.fixture;
  EXPECT_NEAR(report->max_volume_error_rate, 0.0, 1e-12) << exact.fixture;
  EXPECT_NEAR(report->equation_error_norm, 0.0, 1e-12) << exact.fixture;
  EXPECT_NEAR(report->net_volume_change, 0.0, 1e-12) << exact.fixture;
  EXPECT_NEAR(report->total_volume_change, 0.0, 1e-12) << exact.fixture;
}

TEST(CheckFlowImbalance, ExactPressuresOfFixture1_ReportNoError) {
  CheckExactCase({
      .fixture = 1,
      .pressure_in_large = 1.75,
      .pressure_in_small = 1.375,
      .large_small_velocity = 0.5,
      .outlet_velocity = -1.5,
  });
}

TEST(CheckFlowImbalance, ExactPressuresOfFixture2_ReportNoError) {
  CheckExactCase({
      .fixture = 2,
      .pressure_in_large = 1.28125,
      .pressure_in_small = 1.09375,
      .large_small_velocity = 0.25,
      .outlet_velocity = -0.375,
  });
}

TEST(CheckFlowImbalance, SurfaceTensionTermAtTheOutlet_IsCountedByTheBuild) {
  // Fixture 1: the outlet reference pressure of 1 Pa is sigma 0.5 N/m x curvature 2 1/m, and no connection has a jump.
  std::optional<CheckedFixture> checked = BuildCheckedFixture(1, {.in_large_cell = 1.7, .in_small_cell = 1.4});
  ASSERT_TRUE(checked.has_value());
  ASSERT_NE(checked->equations.arrays, nullptr);
  EXPECT_EQ(checked->equations.arrays->surface_tension_term_count, 1U);
  PressureArrays& arrays = ToPressureArrays(*checked->fixture.scene->held.buffers);
  for (std::uint32_t index = 0; index < checked->equations.connection_count; ++index) {
    EXPECT_EQ(arrays.connections.data()[index].pressure_jump, 0.0) << index;
  }
}

TEST(CheckFlowImbalance, SurfaceTensionTermWithNoJump_AddsNormLimit) {
  // Volume errors +0.025 and -0.0375 m3/s (norm 0.0450694 m3/s), every cell rate below the loose limit. With no jump
  // the right sides are those of J = 0: 0.125 m3/s for L and 0.5625 m3/s for S (the 1 Pa of the outlet is in S's).
  std::optional<CheckedFixture> checked = BuildCheckedFixture(1, {.in_large_cell = 1.7, .in_small_cell = 1.4});
  ASSERT_TRUE(checked.has_value());
  PressureBuffers& buffers = *checked->fixture.scene->held.buffers;
  const SolveSettings tiny_fraction = {
      .max_volume_error_rate = 1.0,
      .jump_error_fraction = 1e-6,
  };
  const double right_side_norm = std::sqrt((0.125 * 0.125) + (0.5625 * 0.5625));
  const std::expected<FlowImbalanceReport, PressureFailure> failed = CheckFlowImbalance(
      checked->equations,
      checked->pressure.values,
      checked->velocity.values,
      tiny_fraction,
      buffers
  );
  ASSERT_FALSE(failed.has_value());
  EXPECT_EQ(failed.error().error, PressureError::kNotConverged);
  EXPECT_EQ(failed.error().cell_index.value, checked->fixture.small_cell.value);
  EXPECT_NEAR(failed.error().magnitude, std::sqrt(0.00203125), 1e-12);
  EXPECT_NEAR(failed.error().limit, 1e-6 * right_side_norm, 1e-12 * 1e-6 * right_side_norm);

  // A fraction of 0.1 allows 0.0577 m3/s, above the norm 0.045 m3/s.
  const SolveSettings loose_fraction = {
      .max_volume_error_rate = 1.0,
      .jump_error_fraction = 0.1,
  };
  EXPECT_TRUE(CheckFlowImbalance(
                  checked->equations,
                  checked->pressure.values,
                  checked->velocity.values,
                  loose_fraction,
                  buffers
  )
                  .has_value());

  // With no term counted, the norm rule does not apply, so the tiny fraction changes nothing.
  ToPressureArrays(buffers).equation_arrays.surface_tension_term_count = 0;
  EXPECT_TRUE(
      CheckFlowImbalance(checked->equations, checked->pressure.values, checked->velocity.values, tiny_fraction, buffers)
          .has_value()
  );
}

TEST(CheckFlowImbalance, JumpPresent_AddsNormLimit) {
  // The right side of L is 0.125 - J/3 and that of S 0.5625 + J/3 m3/s, J the jump on the L-S connection (flow per
  // pressure 1/3).
  std::optional<CheckedFixture> checked = BuildCheckedFixture(1, {.in_large_cell = 1.7, .in_small_cell = 1.4});
  ASSERT_TRUE(checked.has_value());
  PressureBuffers& buffers = *checked->fixture.scene->held.buffers;
  const SolveSettings strict_norm = {
      .max_volume_error_rate = 1.0,
      .jump_error_fraction = 1e-6,
  };
  PressureArrays& arrays = ToPressureArrays(buffers);
  constexpr double kJump = 0.5;  // Pa
  bool is_jump_set = false;
  for (std::uint32_t index = 0; index < checked->equations.connection_count; ++index) {
    if (arrays.connections.data()[index].face_piece_index.value == checked->fixture.large_small_face.value) {
      arrays.connections.data()[index].pressure_jump = kJump;
      is_jump_set = true;
    }
  }
  ASSERT_TRUE(is_jump_set);
  const double right_side_in_large = 0.125 - (kJump / 3.0);
  const double right_side_in_small = 0.5625 + (kJump / 3.0);
  const double right_side_norm =
      std::sqrt((right_side_in_large * right_side_in_large) + (right_side_in_small * right_side_in_small));
  const std::expected<FlowImbalanceReport, PressureFailure> failed =
      CheckFlowImbalance(checked->equations, checked->pressure.values, checked->velocity.values, strict_norm, buffers);
  ASSERT_FALSE(failed.has_value());
  EXPECT_EQ(failed.error().error, PressureError::kNotConverged);
  EXPECT_EQ(failed.error().cell_index.value, checked->fixture.small_cell.value);
  EXPECT_NEAR(failed.error().magnitude, std::sqrt(0.00203125), 1e-12);
  EXPECT_NEAR(failed.error().limit, 1e-6 * right_side_norm, 1e-12 * 1e-6 * right_side_norm);

  // A fraction of 0.1 allows 0.073 m3/s, above the norm 0.045 m3/s.
  const SolveSettings loose_norm = {
      .max_volume_error_rate = 1.0,
      .jump_error_fraction = 0.1,
  };
  EXPECT_TRUE(
      CheckFlowImbalance(checked->equations, checked->pressure.values, checked->velocity.values, loose_norm, buffers)
          .has_value()
  );
}

TEST(CheckFlowImbalance, TwoCellsWithTheSameRate_ReportTheLowerPlace) {
  // The exact velocities of fixture 1 (+0.5 and -1.5 m/s, all sums of powers of two) give every volume error exactly 0,
  // so both rates are 0 and the worst cell is the first equation: L, which has the lower place.
  std::optional<CheckedFixture> checked = BuildCheckedFixture(1, {.in_large_cell = 1.75, .in_small_cell = 1.375});
  ASSERT_TRUE(checked.has_value());
  ASSERT_LT(checked->fixture.large_cell.value, checked->fixture.small_cell.value);
  checked->velocity.values.data()[checked->fixture.large_small_face.value] = 0.5;
  checked->velocity.values.data()[checked->fixture.outlet_face.value] = -1.5;
  const std::expected<FlowImbalanceReport, PressureFailure> report = CheckFlowImbalance(
      checked->equations,
      checked->pressure.values,
      checked->velocity.values,
      kLooseSettings,
      *checked->fixture.scene->held.buffers
  );
  ASSERT_TRUE(report.has_value());
  EXPECT_EQ(report->max_volume_error_rate, 0.0);
  EXPECT_EQ(report->worst_cell_index.value, checked->fixture.large_cell.value);
}

TEST(CheckFlowImbalance, SolveVectorsHoldingOtherValues_DoNotChangeTheReport) {
  // The Reject: a report taken from a solver's running error. Every solve vector holds a sentinel before the check;
  // the report is the one of WrongPressure_ReportsHandComputedError, and the check leaves vectors 0 and 1 alone.
  constexpr double kSentinel = 7777.0;
  std::optional<CheckedFixture> checked = BuildCheckedFixture(1, {.in_large_cell = 1.7, .in_small_cell = 1.4});
  ASSERT_TRUE(checked.has_value());
  PressureBuffers& buffers = *checked->fixture.scene->held.buffers;
  PressureArrays& arrays = ToPressureArrays(buffers);
  ASSERT_GE(arrays.solve_vectors.size(), 7U);
  for (std::size_t vector_index = 0; vector_index < 7; ++vector_index) {
    for (std::size_t place = 0; place < arrays.solve_vectors[vector_index].size(); ++place) {
      arrays.solve_vectors[vector_index].data()[place] = kSentinel;
    }
  }
  const std::expected<FlowImbalanceReport, PressureFailure> report = CheckFlowImbalance(
      checked->equations,
      checked->pressure.values,
      checked->velocity.values,
      kLooseSettings,
      buffers
  );
  ASSERT_TRUE(report.has_value());
  EXPECT_NEAR(report->max_volume_error_rate, 0.3, 1e-12 * 0.3);
  EXPECT_EQ(report->worst_cell_index.value, checked->fixture.small_cell.value);
  EXPECT_NEAR(report->equation_error_norm, std::sqrt(0.00203125), 1e-12 * std::sqrt(0.00203125));
  for (std::size_t vector_index = 0; vector_index < 2; ++vector_index) {
    for (std::size_t place = 0; place < arrays.solve_vectors[vector_index].size(); ++place) {
      ASSERT_EQ(arrays.solve_vectors[vector_index].data()[place], kSentinel) << vector_index << " " << place;
    }
  }
}

TEST(CheckFlowImbalance, ArraysOfAnotherGridVersion_AreWrongGridVersion) {
  std::optional<CheckedFixture> checked = BuildCheckedFixture(1, {.in_large_cell = 1.75, .in_small_cell = 1.375});
  ASSERT_TRUE(checked.has_value());
  // The arrays are bound to the grid's version; the equations claim the next version.
  ++checked->equations.grid_version.value;
  const std::expected<FlowImbalanceReport, PressureFailure> report = CheckFlowImbalance(
      checked->equations,
      checked->pressure.values,
      checked->velocity.values,
      kLooseSettings,
      *checked->fixture.scene->held.buffers
  );
  ASSERT_FALSE(report.has_value());
  EXPECT_EQ(report.error().error, PressureError::kWrongGridVersion);
}

TEST(CheckFlowImbalance, ReadsTheVelocityGiven_NotThePressure) {
  // The exact pressures with a velocity that is 10 % too high on the outlet: the check follows the velocity.
  std::optional<CheckedFixture> checked = BuildCheckedFixture(1, {.in_large_cell = 1.75, .in_small_cell = 1.375});
  ASSERT_TRUE(checked.has_value());
  checked->velocity.values.data()[checked->fixture.outlet_face.value] *= 1.1;
  const std::expected<FlowImbalanceReport, PressureFailure> report = CheckFlowImbalance(
      checked->equations,
      checked->pressure.values,
      checked->velocity.values,
      kLooseSettings,
      *checked->fixture.scene->held.buffers
  );
  ASSERT_TRUE(report.has_value());
  // The outlet flow is 0.125 x -1.65 = -0.20625 m3/s instead of -0.1875: S has -0.01875 m3/s, rate 0.15 1/s.
  EXPECT_NEAR(report->max_volume_error_rate, 0.15, 1e-12);
  EXPECT_EQ(report->worst_cell_index.value, checked->fixture.small_cell.value);
}

TEST(CheckFlowImbalance, SealedGasBlobInTheEquations_IsBadInput) {
  std::optional<CheckedFixture> checked = BuildCheckedFixture(1, {.in_large_cell = 1.75, .in_small_cell = 1.375});
  ASSERT_TRUE(checked.has_value());
  checked->equations.sealed_gas_blob_count = 1;
  const std::expected<FlowImbalanceReport, PressureFailure> report = CheckFlowImbalance(
      checked->equations,
      checked->pressure.values,
      checked->velocity.values,
      kLooseSettings,
      *checked->fixture.scene->held.buffers
  );
  ASSERT_FALSE(report.has_value());
  EXPECT_EQ(report.error().error, PressureError::kBadInput);
}

TEST(CheckFlowImbalance, BadSettings_AreBadInput) {
  std::optional<CheckedFixture> checked = BuildCheckedFixture(1, {.in_large_cell = 1.75, .in_small_cell = 1.375});
  ASSERT_TRUE(checked.has_value());
  const SolveSettings negative_rate = {.max_volume_error_rate = -1.0};
  const std::expected<FlowImbalanceReport, PressureFailure> report = CheckFlowImbalance(
      checked->equations,
      checked->pressure.values,
      checked->velocity.values,
      negative_rate,
      *checked->fixture.scene->held.buffers
  );
  ASSERT_FALSE(report.has_value());
  EXPECT_EQ(report.error().error, PressureError::kBadInput);
}

TEST(CheckFlowImbalance, StaleEquations_AreWrongStageOrder) {
  std::optional<CheckedFixture> checked = BuildCheckedFixture(1, {.in_large_cell = 1.75, .in_small_cell = 1.375});
  ASSERT_TRUE(checked.has_value());
  checked->equations.build_number += 1;
  const std::expected<FlowImbalanceReport, PressureFailure> report = CheckFlowImbalance(
      checked->equations,
      checked->pressure.values,
      checked->velocity.values,
      kLooseSettings,
      *checked->fixture.scene->held.buffers
  );
  ASSERT_FALSE(report.has_value());
  EXPECT_EQ(report.error().error, PressureError::kWrongStageOrder);
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::pressure
