#include "fluidity/pressure/pressure_solve.h"

#include <gtest/gtest.h>

#include <atomic>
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

#include "fluidity/base/run_on.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_solve_internal.h"
#include "fluidity/pressure/pressure_solve_loop.h"
#include "fluidity/pressure/pressure_solve_steps.h"
#include "fluidity/pressure/pressure_status_record.h"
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

// The try copies of one solve, bound to a grid, with the memory they live in. Held by a unique_ptr, so the pointers in
// `arrays` stay valid.
struct SolvedOutputs {
  HeldCellValues<double> pressure;
  HeldFaceValues<double> velocity;
  SolvedArrays arrays;
};

std::unique_ptr<SolvedOutputs> BuildOutputs(const grid::StaggeredGrid& staggered_grid) {
  auto pressure = BuildHeldCellValues<double>(staggered_grid, kSentinel);
  auto velocity = BuildHeldFaceValues<double>(staggered_grid, kSentinel);
  if (!pressure.has_value() || !velocity.has_value()) {
    return nullptr;
  }
  auto outputs = std::make_unique<SolvedOutputs>();
  outputs->pressure = std::move(*pressure);
  outputs->velocity = std::move(*velocity);
  outputs->arrays = {
      .pressure = &outputs->pressure.values,
      .velocity_after_pressure = &outputs->velocity.values,
      .step_try = kStaleMark,
  };
  return outputs;
}

// A two-cell fixture, its equations and the outputs of a solve.
struct FixtureSolve {
  TwoCellFixture fixture;
  PressureEquations equations;
  std::unique_ptr<SolvedOutputs> outputs;

  [[nodiscard]] PressureBuffers& buffers() const {
    return *fixture.scene->held.buffers;
  }
};

std::optional<FixtureSolve> BuildFixtureSolve(int fixture_number) {
  std::expected<TwoCellFixture, PressureFailure> built = BuildTwoCellFixture(fixture_number);
  if (!built.has_value()) {
    return std::nullopt;
  }
  FixtureSolve solve;
  solve.fixture = std::move(*built);
  EquationScene& scene = *solve.fixture.scene;
  const std::expected<PressureEquations, PressureFailure> equations =
      BuildPressureEquations(scene.inputs(), *scene.held.buffers);
  if (!equations.has_value()) {
    return std::nullopt;
  }
  solve.equations = *equations;
  solve.outputs = BuildOutputs(scene.test_grid.grid);
  if (solve.outputs == nullptr) {
    return std::nullopt;
  }
  return solve;
}

// The equations of the hydrostatic column of 4 layers (64 liquid cells open to the air at the top) and the outputs.
struct ColumnSolve {
  std::unique_ptr<EquationScene> scene;
  PressureEquations equations;
  std::unique_ptr<SolvedOutputs> outputs;
};

std::optional<ColumnSolve> BuildColumnSolve() {
  auto scene = BuildHydrostaticColumn(RunOn::kCpu, 4);
  if (!scene.has_value()) {
    return std::nullopt;
  }
  ColumnSolve solve;
  solve.scene = std::move(*scene);
  const std::expected<PressureEquations, PressureFailure> equations =
      BuildPressureEquations(solve.scene->inputs(), *solve.scene->held.buffers);
  if (!equations.has_value()) {
    return std::nullopt;
  }
  solve.equations = *equations;
  solve.outputs = BuildOutputs(solve.scene->test_grid.grid);
  if (solve.outputs == nullptr) {
    return std::nullopt;
  }
  return solve;
}

void CheckNearRelative(double actual, double expected, double relative_tolerance) {
  EXPECT_NEAR(actual, expected, relative_tolerance * std::abs(expected));
}

TEST(SolvePressure, TwoCellsReferencePressureAndSolidFlow) {
  // Fixture 1: the exact pressures 1.75 Pa in L and 1.375 Pa in S, +0.5 m/s on the L-S piece and -1.5 m/s on the outlet
  // piece of S.
  std::optional<FixtureSolve> solve = BuildFixtureSolve(1);
  ASSERT_TRUE(solve.has_value());
  const std::expected<SolveResult, PressureFailure> result =
      SolvePressure(solve->equations, kDefaultSettings, nullptr, solve->outputs->arrays, solve->buffers());
  ASSERT_TRUE(result.has_value());
  const grid::CellValues<double>& pressure = solve->outputs->pressure.values;
  const grid::FaceValues<double>& velocity = solve->outputs->velocity.values;
  CheckNearRelative(pressure.data()[solve->fixture.large_cell.value], 1.75, kRelativeTolerance);
  CheckNearRelative(pressure.data()[solve->fixture.small_cell.value], 1.375, kRelativeTolerance);
  CheckNearRelative(velocity.data()[solve->fixture.large_small_face.value], 0.5, kRelativeTolerance);
  CheckNearRelative(velocity.data()[solve->fixture.outlet_face.value], -1.5, kRelativeTolerance);
  EXPECT_EQ(solve->outputs->arrays.step_try, solve->equations.step_try);
  EXPECT_EQ(result->iteration_count, 1);
  EXPECT_GE(result->ladder_rung_count, 1);
  EXPECT_EQ(result->blobs.size(), 1U);
  EXPECT_EQ(result->blobs_without_direct_solve, 0U);
}

TEST(SolvePressure, TwoCellsAddedRateAndBlockedInteriorPiece) {
  // Fixture 2: the added volume rate and the half-open L-S piece give 1.28125 Pa in L and 1.09375 Pa in S, +0.25 m/s on
  // the L-S piece and -0.375 m/s on the outlet piece.
  std::optional<FixtureSolve> solve = BuildFixtureSolve(2);
  ASSERT_TRUE(solve.has_value());
  const std::expected<SolveResult, PressureFailure> result =
      SolvePressure(solve->equations, kDefaultSettings, nullptr, solve->outputs->arrays, solve->buffers());
  ASSERT_TRUE(result.has_value());
  const grid::CellValues<double>& pressure = solve->outputs->pressure.values;
  const grid::FaceValues<double>& velocity = solve->outputs->velocity.values;
  CheckNearRelative(pressure.data()[solve->fixture.large_cell.value], 1.28125, kRelativeTolerance);
  CheckNearRelative(pressure.data()[solve->fixture.small_cell.value], 1.09375, kRelativeTolerance);
  CheckNearRelative(velocity.data()[solve->fixture.large_small_face.value], 0.25, kRelativeTolerance);
  CheckNearRelative(velocity.data()[solve->fixture.outlet_face.value], -0.375, kRelativeTolerance);
}

TEST(SolvePressure, PieceWithNoConnection_KeepsVelocityBeforePressure) {
  // The low X piece of L in fixture 1 is closed (no connection): its velocity after pressure is its velocity before
  // pressure, which is 0 there, whatever the sentinel held.
  std::optional<FixtureSolve> solve = BuildFixtureSolve(1);
  ASSERT_TRUE(solve.has_value());
  ASSERT_TRUE(
      SolvePressure(solve->equations, kDefaultSettings, nullptr, solve->outputs->arrays, solve->buffers()).has_value()
  );
  const grid::FaceValues<double>& velocity = solve->outputs->velocity.values;
  const grid::FaceValues<double>& before = *solve->equations.velocity_before_pressure;
  const std::size_t face_place_count =
      std::size_t{solve->fixture.scene->test_grid.grid.counts().cell_blocks} * grid::kFacePlacesPerBlock;
  ASSERT_EQ(solve->equations.connection_count, 2U);
  for (std::size_t place = 0; place < face_place_count; ++place) {
    const bool is_connection =
        place == solve->fixture.large_small_face.value || place == solve->fixture.outlet_face.value;
    if (!is_connection) {
      EXPECT_EQ(velocity.data()[place], before.data()[place]) << "face place " << place;
    }
  }
}

TEST(SolvePressure, CancelSet_ReturnsCancelled) {
  std::optional<ColumnSolve> solve = BuildColumnSolve();
  ASSERT_TRUE(solve.has_value());
  const std::atomic<bool> cancel_requested{true};
  const std::expected<SolveResult, PressureFailure> cancelled = SolvePressure(
      solve->equations,
      kDefaultSettings,
      &cancel_requested,
      solve->outputs->arrays,
      *solve->scene->held.buffers
  );
  ASSERT_FALSE(cancelled.has_value());
  EXPECT_EQ(cancelled.error().error, PressureError::kCancelled);
  EXPECT_EQ(solve->outputs->arrays.step_try, 0U);
}

TEST(SolvePressure, CancelNotSetOrNull_GivesTheSameResult) {
  std::optional<ColumnSolve> solve = BuildColumnSolve();
  ASSERT_TRUE(solve.has_value());
  PressureBuffers& buffers = *solve->scene->held.buffers;
  const std::atomic<bool> cancel_requested{false};
  const auto with_flag =
      SolvePressure(solve->equations, kDefaultSettings, &cancel_requested, solve->outputs->arrays, buffers);
  ASSERT_TRUE(with_flag.has_value());
  const std::size_t place_count = std::size_t{solve->scene->test_grid.grid.counts().cell_blocks} * 64U;
  std::vector<std::uint64_t> flagged_bits(place_count);
  for (std::size_t place = 0; place < place_count; ++place) {
    flagged_bits[place] = std::bit_cast<std::uint64_t>(solve->outputs->pressure.values.data()[place]);
  }
  solve->outputs->arrays.step_try = kStaleMark;
  const auto with_null = SolvePressure(solve->equations, kDefaultSettings, nullptr, solve->outputs->arrays, buffers);
  ASSERT_TRUE(with_null.has_value());
  EXPECT_EQ(with_null->iteration_count, with_flag->iteration_count);
  for (std::size_t place = 0; place < place_count; ++place) {
    EXPECT_EQ(std::bit_cast<std::uint64_t>(solve->outputs->pressure.values.data()[place]), flagged_bits[place])
        << "cell place " << place;
  }
  EXPECT_EQ(solve->outputs->arrays.step_try, solve->equations.step_try);
}

// Clears the iteration callback when a test ends, whatever the test did.
class ScopedIterationCallback {
 public:
  ScopedIterationCallback(OnIterationDone callback, void* context) {
    ApplyOnIterationDone(callback, context);
  }
  ScopedIterationCallback(const ScopedIterationCallback&) = delete;
  ScopedIterationCallback& operator=(const ScopedIterationCallback&) = delete;
  ~ScopedIterationCallback() {
    ApplyOnIterationDone(nullptr, nullptr);
  }
};

// What the cancel test's callback does: counts the iterations it sees and sets the flag after the second.
struct CancelAfterSecondIteration {
  std::atomic<bool>* cancel_requested = nullptr;
  int call_count = 0;
};

void ApplyCancelAfterSecondIteration(void* context, int iteration_count, double* /*kept_error*/) {
  auto* state = static_cast<CancelAfterSecondIteration*>(context);
  ++state->call_count;
  if (iteration_count == 2) {
    state->cancel_requested->store(true);
  }
}

TEST(SolvePressure, CancelSetBetweenReads_StopsAtThePeriodicRead) {
  // A limit no cell reaches keeps the solve iterating. With a read every 3 iterations the reads come at 0, 3, 6, ...
  // iterations. The flag is set after iteration 2 (the read at 0 saw it clear), so the read at 3 iterations stops the
  // solve: exactly 3 iterations ran, and the callback, called after each, was called 3 times.
  std::optional<ColumnSolve> solve = BuildColumnSolve();
  ASSERT_TRUE(solve.has_value());
  std::atomic<bool> cancel_requested{false};
  CancelAfterSecondIteration state = {.cancel_requested = &cancel_requested};
  const ScopedIterationCallback scoped(ApplyCancelAfterSecondIteration, &state);
  const SolveSettings settings = {.max_volume_error_rate = 1e-300, .iterations_per_progress_read = 3};
  const auto cancelled =
      SolvePressure(solve->equations, settings, &cancel_requested, solve->outputs->arrays, *solve->scene->held.buffers);
  ASSERT_FALSE(cancelled.has_value());
  EXPECT_EQ(cancelled.error().error, PressureError::kCancelled);
  EXPECT_EQ(state.call_count, 3);
  EXPECT_EQ(solve->outputs->arrays.step_try, 0U);
}

TEST(SolvePressure, ZeroIterationsAllowed_IsNotConverged) {
  std::optional<ColumnSolve> solve = BuildColumnSolve();
  ASSERT_TRUE(solve.has_value());
  const SolveSettings settings = {.max_iterations = 0};
  const auto result =
      SolvePressure(solve->equations, settings, nullptr, solve->outputs->arrays, *solve->scene->held.buffers);
  ASSERT_FALSE(result.has_value());
  EXPECT_EQ(result.error().error, PressureError::kNotConverged);
  EXPECT_NE(result.error().cell_index.value, grid::kNoIndex);
  EXPECT_GT(result.error().magnitude, settings.max_volume_error_rate);
  EXPECT_EQ(result.error().limit, settings.max_volume_error_rate);
  EXPECT_EQ(solve->outputs->arrays.step_try, 0U);
}

TEST(SolvePressure, OutputsOfOtherGridVersion_IsWrongGridVersion) {
  std::optional<FixtureSolve> solve = BuildFixtureSolve(1);
  ASSERT_TRUE(solve.has_value());
  // The one-cell grid has 1 cell block, the two-cell fixture's grid more.
  auto one_cell = BuildOneCellScene(RunOn::kCpu);
  ASSERT_TRUE(one_cell.has_value());
  const grid::StaggeredGrid& other_grid = (*one_cell)->test_grid.grid;
  ASSERT_NE(other_grid.counts().cell_blocks, solve->fixture.scene->test_grid.grid.counts().cell_blocks);
  std::unique_ptr<SolvedOutputs> other_outputs = BuildOutputs(other_grid);
  ASSERT_NE(other_outputs, nullptr);
  const auto result =
      SolvePressure(solve->equations, kDefaultSettings, nullptr, other_outputs->arrays, solve->buffers());
  ASSERT_FALSE(result.has_value());
  EXPECT_EQ(result.error().error, PressureError::kWrongGridVersion);
  EXPECT_EQ(other_outputs->arrays.step_try, 0U);
}

TEST(SolvePressure, EquationsRebuiltSince_AreWrongStageOrder) {
  std::optional<FixtureSolve> solve = BuildFixtureSolve(1);
  ASSERT_TRUE(solve.has_value());
  EquationScene& scene = *solve->fixture.scene;
  ASSERT_TRUE(BuildPressureEquations(scene.inputs(), *scene.held.buffers).has_value());
  const auto result =
      SolvePressure(solve->equations, kDefaultSettings, nullptr, solve->outputs->arrays, solve->buffers());
  ASSERT_FALSE(result.has_value());
  EXPECT_EQ(result.error().error, PressureError::kWrongStageOrder);
  EXPECT_EQ(solve->outputs->arrays.step_try, 0U);
}

TEST(SolvePressure, VelocityOutputIsVelocityBeforePressure_IsBadInput) {
  std::optional<FixtureSolve> solve = BuildFixtureSolve(1);
  ASSERT_TRUE(solve.has_value());
  ASSERT_EQ(solve->equations.velocity_before_pressure, &solve->fixture.scene->arrays.velocity_before_pressure);
  // The equations keep the input as a view, so an output that is the same array is turned down before anything is
  // written.
  SolvedArrays aliased = solve->outputs->arrays;
  aliased.velocity_after_pressure = &solve->fixture.scene->arrays.velocity_before_pressure;
  const auto result = SolvePressure(solve->equations, kDefaultSettings, nullptr, aliased, solve->buffers());
  ASSERT_FALSE(result.has_value());
  EXPECT_EQ(result.error().error, PressureError::kBadInput);
}

TEST(SolvePressure, SettingsOutOfRange_AreBadInput) {
  std::optional<FixtureSolve> solve = BuildFixtureSolve(1);
  ASSERT_TRUE(solve.has_value());
  const SolveSettings negative_count = {.max_iterations = -1};
  const SolveSettings no_progress_read = {.iterations_per_progress_read = 0};
  const SolveSettings negative_rate = {.max_volume_error_rate = -1.0};
  for (const SolveSettings& settings : {negative_count, no_progress_read, negative_rate}) {
    const auto result = SolvePressure(solve->equations, settings, nullptr, solve->outputs->arrays, solve->buffers());
    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(result.error().error, PressureError::kBadInput);
    EXPECT_EQ(solve->outputs->arrays.step_try, 0U);
  }
}

TEST(SolvePressure, SuccessAfterAFailure_SetsTheMarkAgain) {
  std::optional<FixtureSolve> solve = BuildFixtureSolve(1);
  ASSERT_TRUE(solve.has_value());
  ASSERT_FALSE(SolvePressure(
                   solve->equations,
                   SolveSettings{.max_iterations = 0},
                   nullptr,
                   solve->outputs->arrays,
                   solve->buffers()
  )
                   .has_value());
  EXPECT_EQ(solve->outputs->arrays.step_try, 0U);
  ASSERT_TRUE(
      SolvePressure(solve->equations, kDefaultSettings, nullptr, solve->outputs->arrays, solve->buffers()).has_value()
  );
  EXPECT_EQ(solve->outputs->arrays.step_try, solve->equations.step_try);
  EXPECT_NE(solve->equations.step_try, 0U);
}

// What the restart test's callback does: after the iteration `after_iteration`, once, it scales the error the iteration
// keeps by `factor`, so that error no longer equals b - A p.
struct ScaleKeptErrorOnce {
  int after_iteration = 0;
  double factor = 1.0;
  std::size_t place_count = 0;
  int scale_count = 0;
};

void ApplyScaleKeptErrorOnce(void* context, int iteration_count, double* kept_error) {
  auto* state = static_cast<ScaleKeptErrorOnce*>(context);
  if (iteration_count != state->after_iteration) {
    return;
  }
  ++state->scale_count;
  for (std::size_t place = 0; place < state->place_count; ++place) {
    kept_error[place] = state->factor * kept_error[place];
  }
}

// After iteration 1 the kept error is cut to a billionth of itself, so it passes the stop rule while the pressure is
// still far from the solution: the first check fails. The solve must then rebuild the error from p (b - A p) and go on
// to an accepted result. A solver that keeps iterating on the kept error, with its old rz, never moves p enough to pass
// the check, which reads the true error: it fails with kNotConverged, or with kEquationsNotPositive once the kept error
// reaches exactly 0 and rz with it.
TEST(SolvePressure, KeptErrorFarBelowTheTrueError_IsRebuiltFromThePressure) {
  std::optional<ColumnSolve> solve = BuildColumnSolve();
  ASSERT_TRUE(solve.has_value());
  const std::size_t place_count = std::size_t{solve->scene->test_grid.grid.counts().cell_blocks} * 64U;
  // Without the callback the column needs more than one iteration, so the cut comes before the end.
  const auto plain =
      SolvePressure(solve->equations, kDefaultSettings, nullptr, solve->outputs->arrays, *solve->scene->held.buffers);
  ASSERT_TRUE(plain.has_value());
  ASSERT_GT(plain->iteration_count, 1);
  ScaleKeptErrorOnce state = {.after_iteration = 1, .factor = 1e-9, .place_count = place_count};
  const ScopedIterationCallback scoped(ApplyScaleKeptErrorOnce, &state);
  const auto result =
      SolvePressure(solve->equations, kDefaultSettings, nullptr, solve->outputs->arrays, *solve->scene->held.buffers);
  ASSERT_TRUE(result.has_value()) << static_cast<int>(result.error().error) << " " << result.error().magnitude;
  EXPECT_EQ(state.scale_count, 1);
  EXPECT_GT(result->iteration_count, 1);
  EXPECT_LE(result->report.max_volume_error_rate, kDefaultSettings.max_volume_error_rate);
  EXPECT_EQ(solve->outputs->arrays.step_try, solve->equations.step_try);
}

// With one iteration allowed, the kept error that no check has passed is the failure (the first solve below: its
// worst cell and its rate). After iteration 1 the second solve cuts the kept error to a billionth of itself, so the
// stop rule passes, a check runs and fails on the true error, and the iteration limit ends the solve: the failure is
// that check's. Its worst cell and its rate are those of the true error after the iteration, which the first solve's
// kept error equals up to rounding, and not those of the cut error, a billion times smaller.
TEST(SolvePressure, FailingCheckAtTheIterationLimit_IsNotConvergedWithThatChecksWorstCell) {
  std::optional<ColumnSolve> solve = BuildColumnSolve();
  ASSERT_TRUE(solve.has_value());
  const std::size_t place_count = std::size_t{solve->scene->test_grid.grid.counts().cell_blocks} * 64U;
  const SolveSettings one_iteration = {.max_iterations = 1};
  const auto kept_error_result =
      SolvePressure(solve->equations, one_iteration, nullptr, solve->outputs->arrays, *solve->scene->held.buffers);
  ASSERT_FALSE(kept_error_result.has_value());
  ASSERT_EQ(kept_error_result.error().error, PressureError::kNotConverged);
  ASSERT_GT(kept_error_result.error().magnitude, one_iteration.max_volume_error_rate);

  ScaleKeptErrorOnce state = {.after_iteration = 1, .factor = 1e-9, .place_count = place_count};
  const ScopedIterationCallback scoped(ApplyScaleKeptErrorOnce, &state);
  const auto checked_result =
      SolvePressure(solve->equations, one_iteration, nullptr, solve->outputs->arrays, *solve->scene->held.buffers);

  ASSERT_FALSE(checked_result.has_value());
  EXPECT_EQ(state.scale_count, 1);
  EXPECT_EQ(checked_result.error().error, PressureError::kNotConverged);
  EXPECT_EQ(checked_result.error().cell_index.value, kept_error_result.error().cell_index.value);
  EXPECT_NEAR(
      checked_result.error().magnitude,
      kept_error_result.error().magnitude,
      1e-6 * kept_error_result.error().magnitude
  );
  EXPECT_EQ(checked_result.error().limit, one_iteration.max_volume_error_rate);
  EXPECT_EQ(solve->outputs->arrays.step_try, 0U);
}

// A sealed box that cannot absorb 95 percent of the rate the build accepts: the kept error has its share taken out and
// the check counts it back, so the cells near the limit decide whether the share is counted right. This shows what the
// test above does not, a sealed blob's share at the edge of the limit; it does not show the restart.
TEST(SolvePressure, SealedBoxWhoseShareIsNearTheLimit_IsAcceptedWithTheShareCounted) {
  std::unique_ptr<BoxScene> box = BuildFullBox();
  ASSERT_NE(box, nullptr);
  const double accepted_rate = 2e-5 * 64.0 * kBoxCellVolume;  // The limit of the whole box of 64 cells, m3/s.
  box->DriveLowSideOfX(0.95 * accepted_rate / 16.0);
  const std::expected<PressureEquations, PressureFailure> equations =
      BuildPressureEquations(box->inputs(), *box->held.buffers);
  ASSERT_TRUE(equations.has_value());
  ASSERT_EQ(equations->blobs.size(), 1U);
  ASSERT_EQ(equations->blobs[0].blob_class, BlobClass::kSealed);
  std::unique_ptr<SolvedOutputs> outputs = BuildOutputs(box->test_grid.grid);
  ASSERT_NE(outputs, nullptr);
  const auto result = SolvePressure(*equations, kDefaultSettings, nullptr, outputs->arrays, *box->held.buffers);
  ASSERT_TRUE(result.has_value()) << static_cast<int>(result.error().error) << " " << result.error().magnitude;
  EXPECT_LE(result->report.max_volume_error_rate, SolveSettings{}.max_volume_error_rate);
  EXPECT_EQ(outputs->arrays.step_try, equations->step_try);
}

// A push of `solid` on `equation`, with the entries that the lists never read left at 0.
FreeSolidPush BuildPush(std::uint32_t solid, std::uint32_t equation) {
  return {.solid_index = solid, .equation_index = equation};
}

// Solid 0 pushes equations 3 and 70 and solid 1 pushes equation 3, with two cell blocks that start at equations 0 and
// 64: three groups (a solid's run in one block), solid 0 has the first two and solid 1 the third, and equation 3 lists
// pushes 0 then 2.
TEST(BuildFreeSolidLists, TwoSolidsAndTwoBlocks_GroupByBlockAndListByEquation) {
  const std::vector<FreeSolidPush> pushes = {BuildPush(0, 3), BuildPush(0, 70), BuildPush(1, 3)};
  const std::vector<std::uint32_t> first_of_block = {0, 64};
  const FreeSolidLists lists = BuildFreeSolidLists(pushes, 2, 100, first_of_block);
  EXPECT_EQ(lists.group_first_push, (std::vector<std::uint32_t>{0, 1, 2, 3}));
  EXPECT_EQ(lists.solid_first_group, (std::vector<std::uint32_t>{0, 2, 3}));
  EXPECT_EQ(lists.push_order, (std::vector<std::uint32_t>{0, 2, 1}));
  ASSERT_EQ(lists.push_starts.size(), 101U);
  EXPECT_EQ(lists.push_starts[3], 0U);
  EXPECT_EQ(lists.push_starts[4], 2U);
  EXPECT_EQ(lists.push_starts[70], 2U);
  EXPECT_EQ(lists.push_starts[71], 3U);
  EXPECT_EQ(lists.push_starts[100], 3U);
}

// Several pushes of one solid in one block are one group, in push order; a solid with no push has an empty run of
// groups; and a block with no equation (its first equation equals the next block's) never owns an equation.
TEST(BuildFreeSolidLists, SeveralPushesInOneBlockAndASolidWithNoPush_AreOneGroupAndAnEmptyRun) {
  const std::vector<FreeSolidPush> pushes = {
      BuildPush(0, 1),
      BuildPush(0, 1),
      BuildPush(0, 2),
      BuildPush(2, 5),
  };
  const std::vector<std::uint32_t> first_of_block = {0, 0, 4};
  const FreeSolidLists lists = BuildFreeSolidLists(pushes, 3, 8, first_of_block);
  // Equations 1 and 2 lie in block 1 (the empty block 0 has the same first equation), equation 5 in block 2.
  EXPECT_EQ(lists.group_first_push, (std::vector<std::uint32_t>{0, 3, 4}));
  EXPECT_EQ(lists.solid_first_group, (std::vector<std::uint32_t>{0, 1, 1, 2}));
  EXPECT_EQ(lists.push_order, (std::vector<std::uint32_t>{0, 1, 2, 3}));
  EXPECT_EQ(lists.push_starts[1], 0U);
  EXPECT_EQ(lists.push_starts[2], 2U);
  EXPECT_EQ(lists.push_starts[3], 3U);
}

TEST(BuildFreeSolidLists, NoPush_GivesEmptyRuns) {
  const FreeSolidLists lists = BuildFreeSolidLists({}, 2, 4, {});
  EXPECT_EQ(lists.group_first_push, (std::vector<std::uint32_t>{0}));
  EXPECT_EQ(lists.solid_first_group, (std::vector<std::uint32_t>{0, 0, 0}));
  EXPECT_TRUE(lists.push_order.empty());
  EXPECT_EQ(lists.push_starts, (std::vector<std::uint32_t>{0, 0, 0, 0, 0}));
}

// The passes the loop starts before its next read of the progress record.
TEST(ComputePassCountToStart, UpToTheNextMultipleOfThePeriod) {
  EXPECT_EQ(ComputePassCountToStart(0, 8, 100), 8U);
  EXPECT_EQ(ComputePassCountToStart(5, 8, 100), 3U);
  EXPECT_EQ(ComputePassCountToStart(7, 8, 100), 1U);
  EXPECT_EQ(ComputePassCountToStart(8, 8, 100), 8U);
  EXPECT_EQ(ComputePassCountToStart(13, 1, 100), 1U);
}

// No more passes than the limit lets the solve use: max_iterations - iteration iterations, then one test that ends the
// solve. At the limit, and with no iteration allowed, the one test.
TEST(ComputePassCountToStart, CappedByTheIterationLimit) {
  EXPECT_EQ(ComputePassCountToStart(0, 8, 3), 4U);
  EXPECT_EQ(ComputePassCountToStart(2, 8, 3), 2U);
  EXPECT_EQ(ComputePassCountToStart(3, 8, 3), 1U);
  EXPECT_EQ(ComputePassCountToStart(0, 8, 0), 1U);
  EXPECT_EQ(ComputePassCountToStart(98, 8, 100), 3U);
  EXPECT_EQ(ComputePassCountToStart(0, 1000, 5), 6U);
}

// The CPU solve reads the cancel flag at a count that is a multiple of the period and was not the count of the last
// read; a restart spends no iteration, so the count never repeats, but the rule says it.
TEST(ComputeIsProgressReadDue, MultipleOfThePeriodNotYetRead) {
  EXPECT_TRUE(ComputeIsProgressReadDue(0, -1, 8));
  EXPECT_FALSE(ComputeIsProgressReadDue(0, 0, 8));
  EXPECT_FALSE(ComputeIsProgressReadDue(7, 0, 8));
  EXPECT_TRUE(ComputeIsProgressReadDue(8, 0, 8));
  EXPECT_FALSE(ComputeIsProgressReadDue(8, 8, 8));
  EXPECT_TRUE(ComputeIsProgressReadDue(5, 4, 1));
  EXPECT_FALSE(ComputeIsProgressReadDue(6, 3, 4));
}

// The ladder's own key (its pass number, then the item) is packed under pass kPassLadder and comes back whole.
TEST(ToSettledLadderFailureKey, LadderKey_RoundTripsUnderThePassOfTheLadder) {
  const std::uint64_t ladder_key = ToPressureFailureKey(9, 123456, 0, 1);
  const std::uint64_t settled = ToSettledLadderFailureKey(ladder_key);
  EXPECT_EQ(settled >> 56U, std::uint64_t{kPassLadder});
  EXPECT_EQ(ToLadderFailureKeyOfSettled(settled), ladder_key);
  for (const std::uint32_t ladder_pass : {1U, 6U, 8U, 10U, 254U}) {
    for (const std::uint64_t item :
         {std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{70001}, (std::uint64_t{1} << 40U)}) {
      const std::uint64_t key = ToPressureFailureKey(ladder_pass, item, 0, 1);
      EXPECT_EQ(ToLadderFailureKeyOfSettled(ToSettledLadderFailureKey(key)), key) << ladder_pass << " " << item;
    }
  }
}

// The keys of the ladder's items order as the keys of the settled form, so the smallest ladder key is the smallest
// settled one: no other stage's key is in the record when a ladder key is.
TEST(ToSettledLadderFailureKey, SmallerLadderKey_GivesSmallerSettledKey) {
  const std::uint64_t first = ToSettledLadderFailureKey(ToPressureFailureKey(6, 900, 0, 1));
  const std::uint64_t same_pass_later = ToSettledLadderFailureKey(ToPressureFailureKey(6, 901, 0, 1));
  const std::uint64_t later_pass = ToSettledLadderFailureKey(ToPressureFailureKey(7, 3, 0, 1));
  EXPECT_LT(first, same_pass_later);
  EXPECT_LT(same_pass_later, later_pass);
}

// An item that does not fit under the pass number, and the ladder's internal fault key, give the internal fault key.
TEST(ToSettledLadderFailureKey, ItemTooLargeOrInternalFault_GiveTheInternalFaultKey) {
  EXPECT_EQ(ToSettledLadderFailureKey(kInternalFaultFailureKey), kInternalFaultFailureKey);
  EXPECT_EQ(
      ToSettledLadderFailureKey(ToPressureFailureKey(6, std::uint64_t{1} << 48U, 0, 1)),
      kInternalFaultFailureKey
  );
  EXPECT_EQ(
      ToSettledLadderFailureKey(ToPressureFailureKey(6, (std::uint64_t{1} << 48U) - 1, 0, 1)) >> 56U,
      kPassLadder
  );
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::pressure
