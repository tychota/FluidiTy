// Functional test: the per-item steps of the GPU half of the pressure solve, run as the GPU runs them, give what the
// CPU solve gives.
//
// The GPU half of SolvePressure (pressure/pressure_solve_gpu.h) is the loop of the CPU solve as launches over the steps
// of pressure/pressure_solve_steps.h: one thread for each equation, push group, solid or connection, with the scalars
// of the loop (rz, dq, the step sizes) in a progress record and a scalar record, a dot product as the products, one
// partial for each cell block and the layers of the tree, a launch that settles a failing stage, and launches that
// return at once once the solve has ended. This test replays that loop on the CPU, launch by launch, thread by thread,
// in launch order and in reverse, with the GPU's own number of threads and with fewer threads that each take several
// items, and compares to the bit the pressure and the velocity after the pressure that it writes, the number of
// iterations and the report with those of SolvePressure on the same scene. The replay is the set of launches of
// SolveByPasses (pressure/pressure_solve_loop.h), the loop that the GPU half runs: the windows of passes, the reads of
// the progress record, the reads of the cancel flag and the restart after a failed check are the GPU half's own code,
// and the replay supplies only what the launches do. The ladder pass is the CPU's (Task 43's test replays it) and so is
// the check of the velocity; its free solid term is also run as the GPU half runs it, on a record of its own. The
// replay checks the steps, the order of the launches, the scalars and the schedule of the reads; the GPU test checks
// the launches. A failing solve must end with the failure the CPU gives: the failure of a scalar step, the
// kNotConverged of a limit that is too small, and the failure of a push whose response is not finite, with two solids
// and the push of the smallest key.
//
// Which wrong GPU half each test rejects: a free solid whose pushes of one cell are added in another order than the
// sorted pushes, or whose push sums are added in another order than one partial for each cell block and the tree, gives
// other bits in the scenes with a free solid, the box with two solids (several pushes in one cell, two solids on one
// cell, a solid across two cell blocks) among them; a thread that writes the entry of another equation gives other bits
// in the reverse order; a loop that tests the running error after the iteration instead of before it, or that keeps rz
// before across a restart, gives another number of iterations; a dot product that adds the products in one running sum
// gives other bits where the products differ in size; a check whose free solid term resets the loop's record gives 0
// iterations after an accepted check; a loop that reads the cancel flag at other counts than the CPU, or after a
// restart's iteration not at all, or that starts more passes than the iteration limit lets the solve use, gives another
// outcome or another window.

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "fluidity/base/run_on.h"
#include "fluidity/base/tree_sum_layers.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/thread_replay.h"
#include "fluidity/pressure/block_sums_steps.h"
#include "fluidity/pressure/coupled_solve_pieces.h"
#include "fluidity/pressure/flow_imbalance.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_equations_steps.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_ladder.h"
#include "fluidity/pressure/pressure_solve.h"
#include "fluidity/pressure/pressure_solve_internal.h"
#include "fluidity/pressure/pressure_solve_loop.h"
#include "fluidity/pressure/pressure_solve_steps.h"
#include "fluidity/pressure/pressure_status_record.h"
#include "fluidity/pressure/solve_pieces_steps.h"
#include "fluidity/pressure/testing/box_scenes.h"
#include "fluidity/pressure/testing/held_values.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

// clang-tidy: a test expands one branch for each EXPECT_ macro, so a loop of checks counts as complex.
// NOLINTBEGIN(readability-function-cognitive-complexity)

// The threads of a replay: the GPU's own number (0), and 7, so that each thread takes several items.
constexpr std::size_t kSmallThreadCount = 7;
constexpr std::uint32_t kCellsPerBlock = 64;
const SolveSettings kDefaultSettings;

std::vector<grid::ReplayLaunch> BuildLaunches() {
  std::vector<grid::ReplayLaunch> launches;
  for (const grid::LaunchOrder order : grid::kLaunchOrders) {
    launches.push_back({.order = order, .thread_count = 0});
    launches.push_back({.order = order, .thread_count = kSmallThreadCount});
  }
  return launches;
}

std::string ToLaunchName(grid::ReplayLaunch launch) {
  const std::string order = launch.order == grid::LaunchOrder::kForward ? "forward" : "reverse";
  return order + ", " + std::to_string(launch.thread_count) + " threads";
}

// One scene to solve: the equations, the buffers and the outputs of a solve of it.
struct SolveScene {
  std::string name;
  std::unique_ptr<EquationScene> scene;
  std::unique_ptr<BoxScene> box;
  std::optional<TwoCellFixture> fixture;
  PressureEquations equations;
  std::unique_ptr<HeldCellValues<double>> pressure;
  std::unique_ptr<HeldFaceValues<double>> velocity;
  SolvedArrays outputs;

  [[nodiscard]] PressureBuffers& buffers() const {
    if (box != nullptr) {
      return *box->held.buffers;
    }
    return fixture.has_value() ? *fixture->scene->held.buffers : *scene->held.buffers;
  }
  [[nodiscard]] const grid::StaggeredGrid& staggered_grid() const {
    if (box != nullptr) {
      return box->test_grid.grid;
    }
    return fixture.has_value() ? fixture->scene->test_grid.grid : scene->test_grid.grid;
  }
};

// Builds the equations of the scene `scene` (an EquationScene or a BoxScene) and the arrays of a solve; false, with a
// failed expectation, when a build failed.
template <typename Scene>
bool BuildSolveScene(SolveScene& solve, Scene& scene) {
  const std::expected<PressureEquations, PressureFailure> equations =
      BuildPressureEquations(scene.inputs(), *scene.held.buffers);
  EXPECT_TRUE(equations.has_value()) << solve.name;
  auto pressure = BuildHeldCellValues<double>(scene.test_grid.grid, 0.0);
  auto velocity = BuildHeldFaceValues<double>(scene.test_grid.grid, 0.0);
  EXPECT_TRUE(pressure.has_value() && velocity.has_value()) << solve.name;
  if (!equations.has_value() || !pressure.has_value() || !velocity.has_value()) {
    return false;
  }
  solve.equations = *equations;
  solve.pressure = std::make_unique<HeldCellValues<double>>(std::move(*pressure));
  solve.velocity = std::make_unique<HeldFaceValues<double>>(std::move(*velocity));
  solve.outputs = {.pressure = &solve.pressure->values, .velocity_after_pressure = &solve.velocity->values};
  return true;
}

// The mixed-size scene with its free solid and a velocity before pressure of 0.05 cos(face place) m/s, so the solve
// has work to do and its rank-one term runs.
std::unique_ptr<SolveScene> BuildMixedScene() {
  auto mixed = BuildMixedSizeScene(RunOn::kCpu, {.x = 4, .y = 4, .z = 4}, 0.0);
  EXPECT_TRUE(mixed.has_value());
  if (!mixed.has_value()) {
    return nullptr;
  }
  auto solve = std::make_unique<SolveScene>();
  solve->name = "mixed-size with a free solid";
  solve->scene = std::move(*mixed);
  const std::size_t face_place_count =
      std::size_t{solve->scene->test_grid.grid.counts().cell_blocks} * grid::kFacePlacesPerBlock;
  for (std::size_t place = 0; place < face_place_count; ++place) {
    solve->scene->arrays.velocity_before_pressure.data()[place] = 0.05 * std::cos(static_cast<double>(place));
  }
  return BuildSolveScene(*solve, *solve->scene) ? std::move(solve) : nullptr;
}

std::unique_ptr<SolveScene> BuildColumnScene() {
  auto column = BuildHydrostaticColumn(RunOn::kCpu, 4);
  EXPECT_TRUE(column.has_value());
  if (!column.has_value()) {
    return nullptr;
  }
  auto solve = std::make_unique<SolveScene>();
  solve->name = "hydrostatic column";
  solve->scene = std::move(*column);
  return BuildSolveScene(*solve, *solve->scene) ? std::move(solve) : nullptr;
}

// Fixture 1 as built: its outlet carries a surface tension term, so the norm of the right side is part of the stop
// rule.
std::unique_ptr<SolveScene> BuildFixtureScene() {
  auto fixture = BuildTwoCellFixture(1);
  EXPECT_TRUE(fixture.has_value());
  if (!fixture.has_value()) {
    return nullptr;
  }
  auto solve = std::make_unique<SolveScene>();
  solve->name = "open two-cell fixture";
  solve->fixture = std::move(*fixture);
  return BuildSolveScene(*solve, *solve->fixture->scene) ? std::move(solve) : nullptr;
}

// The box of two cell blocks with two free solids (BuildBoxWithTwoFreeSolids): several pushes in one cell, two solids
// on one cell, and a solid across two cell blocks, so the groups of the push sums and the gather of the pushes show.
std::unique_ptr<SolveScene> BuildPushScene() {
  std::unique_ptr<BoxScene> box = BuildBoxWithTwoFreeSolids();
  EXPECT_NE(box, nullptr);
  if (box == nullptr) {
    return nullptr;
  }
  auto solve = std::make_unique<SolveScene>();
  solve->name = "box of two blocks with two free solids";
  solve->box = std::move(box);
  return BuildSolveScene(*solve, *solve->box) ? std::move(solve) : nullptr;
}

std::vector<std::unique_ptr<SolveScene>> BuildScenes() {
  std::vector<std::unique_ptr<SolveScene>> scenes;
  scenes.push_back(BuildMixedScene());
  scenes.push_back(BuildColumnScene());
  scenes.push_back(BuildFixtureScene());
  scenes.push_back(BuildPushScene());
  for (const std::unique_ptr<SolveScene>& scene : scenes) {
    EXPECT_NE(scene, nullptr);
  }
  return scenes;
}

// What the replay of one solve gives.
struct ReplayResult {
  int iteration_count = 0;
  int final_record_iteration = 0;  // The iteration count the loop's record holds when the solve is done.
  int restart_count = 0;
  FlowImbalanceReport report;
};

// What the test changes in a replay, as the CPU test's callback changes the CPU solve (ApplyOnIterationDone).
struct ReplayChanges {
  // The cancel flag the loop reads; the replay sets it after iteration `set_cancel_after_iteration` (0: never).
  std::atomic<bool>* cancel_flag = nullptr;
  int set_cancel_after_iteration = 0;
  // After iteration `scale_error_after_iteration` (0: never) the kept error is multiplied by `scale_error_factor`, so
  // it no longer equals b - A p: the first check fails.
  int scale_error_after_iteration = 0;
  double scale_error_factor = 1.0;
  // The check's free solid term resets the loop's record and scalars before it runs, as it did when it shared them.
  bool is_term_on_the_loop_record = false;
};

// One window of passes the loop started: the iteration count it started at and the passes.
struct StartedWindow {
  std::uint32_t iteration = 0;
  std::uint32_t pass_count = 0;
};

// The launches of the GPU half on the CPU: its records, its vectors and its free solids' arrays, and the launches, run
// thread by thread. SolveByPasses (pressure/pressure_solve_loop.h) is the loop it runs, the one the GPU half runs.
class ReplayedSolve {
 public:
  ReplayedSolve(SolveScene& scene, const SolveSettings& settings, grid::ReplayLaunch launch, ReplayChanges changes = {})
      : scene_(scene),
        settings_(settings),
        launch_(launch),
        changes_(changes),
        record_(*scene.equations.arrays),
        block_count_(record_.cell_block_count),
        cell_place_count_(std::size_t{block_count_} * kCellsPerBlock),
        pressure_(cell_place_count_, 0.0),
        error_(cell_place_count_, 0.0),
        correction_(cell_place_count_, 0.0),
        direction_(cell_place_count_, 0.0),
        product_(cell_place_count_, 0.0),
        products_(cell_place_count_, 0.0),
        right_sides_(cell_place_count_, 0.0),
        block_partials_(cell_place_count_, 0.0),
        layer_values_(cell_place_count_, 0.0),
        term_outflow_(cell_place_count_, 0.0),
        cpu_outflow_(cell_place_count_, 0.0) {
  }

  std::expected<ReplayResult, PressureFailure> Run();

  // What the loop did with the launches, for the tests of the schedule.
  [[nodiscard]] const std::vector<StartedWindow>& windows() const {
    return windows_;
  }
  [[nodiscard]] int read_count() const {
    return read_count_;
  }
  [[nodiscard]] int term_check_count() const {
    return term_check_count_;
  }

  // The launches of SolveByPasses.
  std::expected<ProgressRecord, PressureFailure> ReadProgress();
  std::expected<void, PressureFailure> ApplyPasses(std::uint32_t pass_count);
  std::expected<void, PressureFailure> ApplyOneIteration();
  PressureFailure FindFailure(const ProgressRecord& record, FailureStage stage);
  PressureFailure BuildNotConvergedFailure();
  std::expected<CheckAndRestartResult, PressureFailure> ApplyCheckAndRestart(
      const ProgressRecord& ended,
      SolveResult& result,
      std::optional<PressureFailure>& last_check_failure
  );

 private:
  // Runs step(item) for every item below `count`, as one launch of the loop: it returns at once when the solve ended.
  template <typename Step>
  void ApplyLaunch(std::size_t count, Step step) {
    if (active_->end != SolveEnd::kRunning) {
      return;
    }
    grid::ApplyEveryThreadOfLaunch(count, launch_, [&step](std::size_t item) {
      step(static_cast<std::uint32_t>(item));
      return true;
    });
  }

  // As ApplyLaunch for a step that offers a failure: the smallest key stays in the record, as the atomic minimum leaves
  // it, and `write_key` (the second launch) copies the failure of the item whose key it is.
  template <typename Step>
  void ApplyOfferingLaunch(std::size_t count, Step step) {
    if (active_->end != SolveEnd::kRunning && write_key_ == kNoFailureKey) {
      return;
    }
    grid::ApplyEveryThreadOfLaunch(count, launch_, [&](std::size_t item) {
      const OfferedFailure outcome = step(static_cast<std::uint32_t>(item));
      if (outcome.failure_key == kNoFailureKey) {
        return true;
      }
      if (write_key_ == kNoFailureKey) {
        active_->failure_key = std::min(active_->failure_key, outcome.failure_key);
      } else if (outcome.failure_key == write_key_ && outcome.is_failure_writer) {
        active_->failure = outcome.failure;
      }
      return true;
    });
  }

  void Settle() {
    if (active_->end == SolveEnd::kRunning && active_->failure_key != kNoFailureKey) {
      active_->end = SolveEnd::kFailed;
    }
  }

  void EndWithFailure(const ScalarStep& step) {
    progress_.failure = PressureFailure{.error = step.error, .magnitude = step.magnitude};
    progress_.failure_key = kNoFailureKey;
    progress_.end = SolveEnd::kFailed;
  }

  void BuildFreeSolids();
  double ComputeDot(const double* left, const double* right);
  void ApplyOperator(const double* input);
  void ApplyTrueErrorStages();
  std::expected<void, PressureFailure> ApplyStart();
  void ApplyTest();
  std::expected<void, PressureFailure> ApplyIteration();
  std::expected<void, PressureFailure> ResolveFailure(bool is_start);
  void ApplyChangesAfterIteration();
  std::expected<void, PressureFailure> CheckFreeSolidTermAsOnTheGpu(const double* pressure);

  SolveScene& scene_;
  SolveSettings settings_;
  grid::ReplayLaunch launch_;
  ReplayChanges changes_;
  const EquationArrays& record_;
  std::uint32_t block_count_;
  std::size_t cell_place_count_;
  std::vector<double> pressure_;
  std::vector<double> error_;
  std::vector<double> correction_;
  std::vector<double> direction_;
  std::vector<double> product_;
  std::vector<double> products_;
  std::vector<double> right_sides_;
  std::vector<double> block_partials_;
  std::vector<double> layer_values_;
  std::vector<double> term_outflow_;
  std::vector<double> cpu_outflow_;
  ProgressRecord progress_;
  ProgressRecord term_progress_;
  ProgressRecord* active_ = &progress_;  // The record the launches stop on and settle: the loop's, or the term's.
  SolveScalars scalars_;
  std::uint64_t write_key_ = kNoFailureKey;
  const double* operator_input_ = nullptr;
  FreeSolidArrays solids_;
  std::vector<std::uint32_t> push_starts_;
  std::vector<std::uint32_t> push_order_;
  std::vector<std::uint32_t> group_first_push_;
  std::vector<std::uint32_t> solid_first_group_;
  std::vector<double> group_partials_;
  std::vector<FreeSolidPushSum> velocity_changes_;
  std::vector<StartedWindow> windows_;
  int read_count_ = 0;
  int term_check_count_ = 0;
  bool is_error_scaled_ = false;
};

// The free solids' arrays as the build of the equations fills them on the GPU from the sorted pushes
// (BuildFreeSolidLists): the pushes of each equation, the groups (a solid's run of pushes in one cell block) and each
// solid's groups.
void ReplayedSolve::BuildFreeSolids() {
  const std::span<const FreeSolidPush> pushes = scene_.equations.free_solid_pushes;
  const std::uint32_t solid_count = record_.free_solid_count;
  const FreeSolidLists lists = BuildFreeSolidLists(
      pushes,
      solid_count,
      record_.equation_count,
      std::span<const std::uint32_t>(record_.first_equation_of_block, record_.cell_block_count)
  );
  push_starts_ = lists.push_starts;
  push_order_ = lists.push_order;
  group_first_push_ = lists.group_first_push;
  solid_first_group_ = lists.solid_first_group;
  const auto group_count = static_cast<std::uint32_t>(group_first_push_.size() - 1);
  group_partials_.assign(std::size_t{6} * group_count, 0.0);
  velocity_changes_.assign(solid_count, FreeSolidPushSum{});
  solids_ = {
      .pushes = pushes.data(),
      .push_starts = push_starts_.data(),
      .push_order = push_order_.data(),
      .group_first_push = group_first_push_.data(),
      .solid_first_group = solid_first_group_.data(),
      .group_partials = group_partials_.data(),
      .velocity_changes = velocity_changes_.data(),
      .push_count = static_cast<std::uint32_t>(pushes.size()),
      .group_count = group_count,
  };
}

// The dot product as the GPU half takes it: the products (0 at the places without an equation), one partial for each
// cell block, the layers of the tree one launch each, and the top. Returns the total.
double ReplayedSolve::ComputeDot(const double* left, const double* right) {
  std::ranges::fill(products_, 0.0);
  ApplyLaunch(record_.equation_count, [&](std::uint32_t item) {
    const std::uint32_t cell_place = record_.cell_equations[item].cell_index.value;
    products_[cell_place] = left[cell_place] * right[cell_place];
  });
  ApplyLaunch(block_count_, [&](std::uint32_t block) {
    block_partials_[block] = ComputeBlockPartial(products_.data(), kCellsPerBlock, block);
  });
  const double* sides = block_partials_.data();
  std::size_t side_count = block_count_;
  std::size_t layer = 1;
  while (side_count > 1) {
    const std::size_t pair_count = ComputePairCount(side_count);
    double* pair_sums = layer_values_.data() + ComputeLayerArrayOffset(block_count_, layer);
    ApplyLaunch(pair_count, [&](std::uint32_t pair) {
      pair_sums[pair] = ComputeLayerPairSum(LayerSides{.values = sides, .count = side_count}, pair);
    });
    sides = pair_sums;
    side_count = pair_count;
    ++layer;
  }
  return sides[0];
}

// q = A d of `input` into product_: the push sums of the free solids, the product of each cell without their term,
// d . q_local, the responses of the pushes, and the solids' part of d . A d.
void ReplayedSolve::ApplyOperator(const double* input) {
  std::ranges::fill(product_, 0.0);
  ApplyLaunch(solids_.group_count, [&](std::uint32_t group) {
    ApplyPushGroupPartialAt(record_, solids_, input, group);
  });
  ApplyLaunch(record_.free_solid_count, [&](std::uint32_t solid) {
    ApplyPushSumOfSolidAt(record_, solids_, solid);
  });
  ApplyLaunch(record_.free_solid_count, [&](std::uint32_t solid) {
    ApplySolidChangeAt(record_, solids_, scene_.equations.step_duration, solid);
  });
  ApplyOfferingLaunch(record_.equation_count, [&](std::uint32_t item) {
    return ApplyLocalProductAt(record_, input, item, product_.data());
  });
  Settle();
  const double local_dot = ComputeDot(input, product_.data());
  if (progress_.end == SolveEnd::kRunning) {
    scalars_.local_dot = local_dot;
  }
  if (solids_.push_count > 0) {
    ApplyOfferingLaunch(record_.equation_count, [&](std::uint32_t item) {
      return ApplyPushResponsesAt(record_, solids_, item, product_.data());
    });
  }
  Settle();
  if (progress_.end == SolveEnd::kRunning) {
    scalars_.solid_dot = ComputeDotOfFreeSolids(record_, scene_.equations.step_duration);
  }
}

// The stages of the true error of the pressure p: the operator on p, its dot (finite), the error less the shares.
void ReplayedSolve::ApplyTrueErrorStages() {
  operator_input_ = pressure_.data();
  ApplyOperator(pressure_.data());
  if (progress_.end == SolveEnd::kRunning) {
    const ScalarStep step = ComputeOperatorDot(scalars_.local_dot, scalars_.solid_dot);
    if (step.error != PressureError::kNone) {
      EndWithFailure(step);
    }
  }
  if (progress_.end == SolveEnd::kRunning) {
    std::ranges::fill(error_, 0.0);
  }
  ApplyOfferingLaunch(record_.equation_count, [&](std::uint32_t item) {
    return ApplyTrueErrorAt(record_, scene_.equations.blobs.data(), product_.data(), item, error_.data());
  });
  Settle();
}

// Reads the failure of an ended solve: a scalar step wrote it, or the stage of the smallest key runs again with the
// key.
std::expected<void, PressureFailure> ReplayedSolve::ResolveFailure(bool is_start) {
  if (progress_.failure_key == kNoFailureKey) {
    return std::unexpected(progress_.failure);
  }
  write_key_ = progress_.failure_key;
  const auto pass = static_cast<std::uint32_t>(write_key_ >> 56U);
  const double* input = is_start ? pressure_.data() : direction_.data();
  switch (pass) {
    case kPassOperatorCells:
    case kPassPushResponses:
      ApplyOperator(input);
      break;
    case kPassTrueError:
      ApplyTrueErrorStages();
      break;
    case kPassRightSides:
      ApplyOfferingLaunch(record_.equation_count, [&](std::uint32_t item) {
        return ApplyRightSideAt(record_, item, right_sides_.data());
      });
      break;
    case kPassRunningError:
      ApplyOfferingLaunch(record_.equation_count, [&](std::uint32_t item) {
        return CheckRunningErrorAt(
            record_,
            error_.data(),
            settings_.max_volume_error_rate,
            item,
            &scalars_.is_any_above_limit
        );
      });
      break;
    default:
      break;
  }
  write_key_ = kNoFailureKey;
  return std::unexpected(progress_.failure);
}

// The start: the start pressure, the true error and, with a surface tension term, the norm of the right side.
std::expected<void, PressureFailure> ReplayedSolve::ApplyStart() {
  progress_ = ProgressRecord{};
  scalars_ = SolveScalars{};
  std::ranges::fill(pressure_, 0.0);
  ApplyLaunch(record_.equation_count, [&](std::uint32_t item) {
    ApplyStartPressureAt(record_, item, pressure_.data());
  });
  ApplyTrueErrorStages();
  if (record_.surface_tension_term_count > 0 && progress_.end == SolveEnd::kRunning) {
    std::ranges::fill(right_sides_, 0.0);
    ApplyOfferingLaunch(record_.equation_count, [&](std::uint32_t item) {
      return ApplyRightSideAt(record_, item, right_sides_.data());
    });
    Settle();
    const double square_sum = ComputeDot(right_sides_.data(), right_sides_.data());
    if (progress_.end == SolveEnd::kRunning) {
      scalars_.right_side_norm = std::sqrt(square_sum);
    }
  }
  if (progress_.end == SolveEnd::kFailed) {
    return ResolveFailure(true);
  }
  return {};
}

// The test of the running error and its verdict.
void ReplayedSolve::ApplyTest() {
  ApplyOfferingLaunch(record_.equation_count, [&](std::uint32_t item) {
    return CheckRunningErrorAt(
        record_,
        error_.data(),
        settings_.max_volume_error_rate,
        item,
        &scalars_.is_any_above_limit
    );
  });
  Settle();
  double square_sum = 0.0;
  if (record_.surface_tension_term_count > 0) {
    square_sum = ComputeDot(error_.data(), error_.data());
  }
  if (progress_.end != SolveEnd::kRunning) {
    return;
  }
  progress_.end = ComputeEndOfRunningError(
      progress_.iteration,
      static_cast<std::uint32_t>(settings_.max_iterations),
      scalars_.is_any_above_limit,
      record_.surface_tension_term_count > 0 ? 1U : 0U,
      square_sum,
      settings_.jump_error_fraction,
      scalars_.right_side_norm
  );
  scalars_.is_any_above_limit = 0;
}

// What the CPU test's callback does after an iteration: scales the kept error once, and sets the cancel flag.
void ReplayedSolve::ApplyChangesAfterIteration() {
  const int count = static_cast<int>(progress_.iteration);
  if (changes_.scale_error_after_iteration == count && !is_error_scaled_) {
    is_error_scaled_ = true;
    for (std::size_t place = 0; place < cell_place_count_; ++place) {
      error_[place] = changes_.scale_error_factor * error_[place];
    }
  }
  if (changes_.set_cancel_after_iteration == count && changes_.cancel_flag != nullptr) {
    changes_.cancel_flag->store(true);
  }
}

// One iteration: z from the CPU's ladder pass, rz, the direction, q and dq, the step. The ladder's pass is the GPU's
// launches in the GPU half, which return at once when the solve has ended and settle a failure into the record; here a
// pass after the end does not run, and a failure ends the solve with that failure.
std::expected<void, PressureFailure> ReplayedSolve::ApplyIteration() {
  if (progress_.end == SolveEnd::kRunning) {
    const std::expected<void, PressureFailure> ladder =
        ApplyPressureLadderToArrays(scene_.equations, error_.data(), correction_.data(), scene_.buffers());
    if (!ladder.has_value()) {
      progress_.failure = ladder.error();
      progress_.failure_key = kNoFailureKey;
      progress_.end = SolveEnd::kFailed;
    }
  }
  const double rz = ComputeDot(error_.data(), correction_.data());
  if (progress_.end == SolveEnd::kRunning) {
    const ScalarStep step = ComputeCarryRatioOfRz(rz, scalars_.has_rz_before, scalars_.rz_before);
    if (step.error != PressureError::kNone) {
      EndWithFailure(step);
    } else {
      progress_.rz = rz;
      scalars_.carry_ratio = step.value;
    }
  }
  ApplyLaunch(record_.equation_count, [&](std::uint32_t item) {
    ApplyDirectionAt(
        record_,
        correction_.data(),
        scalars_.carry_ratio,
        scalars_.has_rz_before,
        item,
        direction_.data()
    );
  });
  ApplyOperator(direction_.data());
  if (progress_.end == SolveEnd::kRunning) {
    const ScalarStep step = ComputeStepLengthOfDq(scalars_.local_dot, scalars_.solid_dot, progress_.rz);
    if (step.error != PressureError::kNone) {
      EndWithFailure(step);
    } else {
      progress_.dq = step.dot;
      scalars_.step_length = step.value;
    }
  }
  ApplyLaunch(record_.equation_count, [&](std::uint32_t item) {
    ApplyStepAt(
        record_,
        scalars_.step_length,
        direction_.data(),
        product_.data(),
        item,
        pressure_.data(),
        error_.data()
    );
  });
  if (progress_.end == SolveEnd::kRunning) {
    scalars_.rz_before = progress_.rz;
    scalars_.has_rz_before = 1;
    ++progress_.iteration;
    ApplyChangesAfterIteration();
  }
  return {};
}

std::expected<ProgressRecord, PressureFailure> ReplayedSolve::ReadProgress() {
  ++read_count_;
  return progress_;
}

// Starts `pass_count` passes: the test of the running error, then one iteration, each launch returning at once once the
// solve has ended.
std::expected<void, PressureFailure> ReplayedSolve::ApplyPasses(std::uint32_t pass_count) {
  windows_.push_back({.iteration = progress_.iteration, .pass_count = pass_count});
  for (std::uint32_t pass = 0; pass < pass_count; ++pass) {
    ApplyTest();
    if (const std::expected<void, PressureFailure> iterated = ApplyIteration(); !iterated.has_value()) {
      return iterated;
    }
  }
  return {};
}

std::expected<void, PressureFailure> ReplayedSolve::ApplyOneIteration() {
  return ApplyIteration();
}

PressureFailure ReplayedSolve::FindFailure(const ProgressRecord& /*record*/, FailureStage stage) {
  return ResolveFailure(stage == FailureStage::kStart).error();
}

// The failure of an iteration limit: kNotConverged at the lowest cell place of the largest rate of the kept error.
PressureFailure ReplayedSolve::BuildNotConvergedFailure() {
  PressureFailure failure = {
      .error = PressureError::kNotConverged,
      .limit = settings_.max_volume_error_rate,
  };
  for (std::uint32_t equation = 0; equation < record_.equation_count; ++equation) {
    const CellEquation& cell = record_.cell_equations[equation];
    const double rate = ComputeAbsoluteVolumeError(error_[cell.cell_index.value]) / cell.filled_volume;
    if (failure.cell_index.value == grid::kNoIndex || rate > failure.magnitude) {
      failure.magnitude = rate;
      failure.cell_index = cell.cell_index;
    }
  }
  return failure;
}

// The free solid term of the check as the GPU half runs it: on a record of its own, the term's, with the launches that
// stop on that record (the loop's record and scalars stay as they were). The outflow it gives must be the CPU's term
// to the bit. With is_term_on_the_loop_record the term resets the loop's record and scalars first, as it did when it
// shared them.
std::expected<void, PressureFailure> ReplayedSolve::CheckFreeSolidTermAsOnTheGpu(const double* pressure) {
  if (record_.free_solid_count == 0) {
    return {};
  }
  ++term_check_count_;
  if (changes_.is_term_on_the_loop_record) {
    progress_ = ProgressRecord{};
    scalars_ = SolveScalars{};
    active_ = &progress_;
  } else {
    term_progress_ = ProgressRecord{};
    active_ = &term_progress_;
  }
  std::ranges::fill(term_outflow_, 0.0);
  ApplyOfferingLaunch(record_.equation_count, [&](std::uint32_t item) {
    return CheckInputPressureAt(record_, pressure, item);
  });
  Settle();
  ApplyLaunch(solids_.group_count, [&](std::uint32_t group) {
    ApplyPushGroupPartialAt(record_, solids_, pressure, group);
  });
  ApplyLaunch(record_.free_solid_count, [&](std::uint32_t solid) {
    ApplyPushSumOfSolidAt(record_, solids_, solid);
  });
  ApplyLaunch(record_.free_solid_count, [&](std::uint32_t solid) {
    ApplySolidChangeAt(record_, solids_, scene_.equations.step_duration, solid);
  });
  if (solids_.push_count > 0) {
    ApplyOfferingLaunch(record_.equation_count, [&](std::uint32_t item) {
      return ApplyPushResponsesAt(record_, solids_, item, term_outflow_.data());
    });
  }
  Settle();
  const bool did_fail = active_->end == SolveEnd::kFailed;
  const PressureFailure failure = active_->failure;
  active_ = &progress_;
  if (did_fail) {
    return std::unexpected(failure);
  }
  const std::expected<void, PressureFailure> expected_term =
      ApplyFreeSolidOutflowRates(scene_.equations, pressure, cpu_outflow_.data(), scene_.buffers());
  EXPECT_TRUE(expected_term.has_value());
  for (std::uint32_t equation = 0; equation < record_.equation_count; ++equation) {
    const std::uint32_t cell_place = record_.cell_equations[equation].cell_index.value;
    EXPECT_EQ(
        std::bit_cast<std::uint64_t>(term_outflow_[cell_place]),
        std::bit_cast<std::uint64_t>(cpu_outflow_[cell_place])
    ) << "free solid outflow at cell place "
      << cell_place;
  }
  return {};
}

// The kept error is within the limits: the velocity is corrected and checked, a failed check restarts from the true
// error with no rz before.
std::expected<CheckAndRestartResult, PressureFailure> ReplayedSolve::ApplyCheckAndRestart(
    const ProgressRecord& /*ended*/,
    SolveResult& result,
    std::optional<PressureFailure>& last_check_failure
) {
  progress_.end = SolveEnd::kRunning;
  double* pressure_output = scene_.outputs.pressure->data();
  double* velocity_after = scene_.outputs.velocity_after_pressure->data();
  const double* velocity_before = scene_.equations.velocity_before_pressure->data();
  std::ranges::copy(pressure_, pressure_output);
  const std::size_t face_place_count = std::size_t{block_count_} * grid::kFacePlacesPerBlock;
  for (std::size_t place = 0; place < face_place_count; ++place) {
    velocity_after[place] = velocity_before[place];
  }
  ApplyOfferingLaunch(record_.connection_count, [&](std::uint32_t item) {
    return ApplyCorrectionAt(record_, pressure_.data(), velocity_before, item, velocity_after);
  });
  Settle();
  if (progress_.end == SolveEnd::kFailed) {
    return std::unexpected(ResolveFailure(true).error());
  }
  const std::uint32_t iteration_before_term = progress_.iteration;
  const double right_side_norm_before_term = scalars_.right_side_norm;
  if (const std::expected<void, PressureFailure> term = CheckFreeSolidTermAsOnTheGpu(pressure_output);
      !term.has_value()) {
    return std::unexpected(term.error());
  }
  // The loop's record and scalars come out of the term as they went in.
  if (!changes_.is_term_on_the_loop_record) {
    EXPECT_EQ(progress_.iteration, iteration_before_term);
    EXPECT_EQ(
        std::bit_cast<std::uint64_t>(scalars_.right_side_norm),
        std::bit_cast<std::uint64_t>(right_side_norm_before_term)
    );
  }
  const std::expected<FlowImbalanceReport, PressureFailure> report = CheckFlowImbalance(
      scene_.equations,
      *scene_.outputs.pressure,
      *scene_.outputs.velocity_after_pressure,
      settings_,
      scene_.buffers()
  );
  if (report.has_value()) {
    result.report = *report;
    return CheckAndRestartResult{.is_accepted = true, .restarted_record = progress_};
  }
  if (report.error().error != PressureError::kNotConverged) {
    return std::unexpected(report.error());
  }
  last_check_failure = report.error();
  scalars_.has_rz_before = 0;
  ApplyTrueErrorStages();
  if (progress_.end == SolveEnd::kFailed) {
    return std::unexpected(ResolveFailure(true).error());
  }
  return CheckAndRestartResult{.is_accepted = false, .restarted_record = progress_};
}

std::expected<ReplayResult, PressureFailure> ReplayedSolve::Run() {
  BuildFreeSolids();
  if (const std::expected<int, PressureFailure> rungs =
          BuildPressureLadder(scene_.equations, nullptr, scene_.buffers());
      !rungs.has_value()) {
    return std::unexpected(rungs.error());
  }
  if (const std::expected<void, PressureFailure> started = ApplyStart(); !started.has_value()) {
    return std::unexpected(started.error());
  }
  SolveResult result;
  if (const std::expected<void, PressureFailure> ran = SolveByPasses(*this, settings_, changes_.cancel_flag, result);
      !ran.has_value()) {
    return std::unexpected(ran.error());
  }
  if (const std::expected<void, PressureFailure> offset =
          ApplyPressureOffset(scene_.equations, *scene_.outputs.pressure, scene_.buffers());
      !offset.has_value()) {
    return std::unexpected(offset.error());
  }
  return ReplayResult{
      .iteration_count = result.iteration_count,
      .final_record_iteration = static_cast<int>(progress_.iteration),
      .restart_count = result.restart_count,
      .report = result.report,
  };
}

void CheckSameBits(const double* actual, const double* expected, std::size_t count, const std::string& what) {
  for (std::size_t place = 0; place < count; ++place) {
    ASSERT_EQ(std::bit_cast<std::uint64_t>(actual[place]), std::bit_cast<std::uint64_t>(expected[place]))
        << what << " at " << place;
  }
}

TEST(PressureSolveStepsInEveryThreadOrder, Solve_IsTheCpuSolve) {
  for (const std::unique_ptr<SolveScene>& scene : BuildScenes()) {
    ASSERT_NE(scene, nullptr);
    const SolveSettings settings;
    const std::expected<SolveResult, PressureFailure> cpu =
        SolvePressure(scene->equations, settings, nullptr, scene->outputs, scene->buffers());
    ASSERT_TRUE(cpu.has_value()) << scene->name << " " << static_cast<int>(cpu.error().error);
    const std::size_t cell_place_count = std::size_t{scene->staggered_grid().counts().cell_blocks} * 64U;
    const std::size_t face_place_count = std::size_t{scene->staggered_grid().counts().cell_blocks} * 240U;
    std::vector<double> expected_pressure(cell_place_count, 0.0);
    std::vector<double> expected_velocity(face_place_count, 0.0);
    for (std::size_t place = 0; place < cell_place_count; ++place) {
      expected_pressure[place] = scene->pressure->values.data()[place];
    }
    for (std::size_t place = 0; place < face_place_count; ++place) {
      expected_velocity[place] = scene->velocity->values.data()[place];
    }
    for (const grid::ReplayLaunch launch : BuildLaunches()) {
      SCOPED_TRACE(scene->name + ": " + ToLaunchName(launch));
      ReplayedSolve replay(*scene, settings, launch);
      const std::expected<ReplayResult, PressureFailure> replayed = replay.Run();
      ASSERT_TRUE(replayed.has_value()) << static_cast<int>(replayed.error().error);
      EXPECT_EQ(replayed->iteration_count, cpu->iteration_count);
      EXPECT_EQ(replayed->final_record_iteration, cpu->iteration_count);
      EXPECT_EQ(replayed->restart_count, cpu->restart_count);
      CheckSameBits(scene->pressure->values.data(), expected_pressure.data(), cell_place_count, "pressure");
      CheckSameBits(scene->velocity->values.data(), expected_velocity.data(), face_place_count, "velocity");
      EXPECT_EQ(replayed->report.max_volume_error_rate, cpu->report.max_volume_error_rate);
      EXPECT_EQ(replayed->report.equation_error_norm, cpu->report.equation_error_norm);
      EXPECT_EQ(replayed->report.net_volume_change, cpu->report.net_volume_change);
      EXPECT_EQ(replayed->report.total_volume_change, cpu->report.total_volume_change);
      EXPECT_EQ(replayed->report.worst_cell_index.value, cpu->report.worst_cell_index.value);
    }
  }
}

TEST(PressureSolveStepsInEveryThreadOrder, MixedSceneNeedsAnIteration_SoTheRankOneTermRuns) {
  std::unique_ptr<SolveScene> scene = BuildMixedScene();
  ASSERT_NE(scene, nullptr);
  const std::expected<SolveResult, PressureFailure> cpu =
      SolvePressure(scene->equations, kDefaultSettings, nullptr, scene->outputs, scene->buffers());
  ASSERT_TRUE(cpu.has_value());
  EXPECT_GE(cpu->iteration_count, 1);
  EXPECT_GT(scene->equations.free_solid_pushes.size(), 0U);
}

// The scene of two solids has several pushes in one cell, two solids on one cell and a solid across two cell blocks
// (the groups of the push sums), and a solve that needs iterations, so the sums of the pushes run in the loop and the
// check counts the solids' motion.
TEST(PressureSolveStepsInEveryThreadOrder, BoxWithTwoSolids_HasPushGroupsInTwoBlocksAndNeedsIterations) {
  std::unique_ptr<SolveScene> scene = BuildPushScene();
  ASSERT_NE(scene, nullptr);
  const std::span<const FreeSolidPush> pushes = scene->equations.free_solid_pushes;
  ASSERT_EQ(pushes.size(), 8U);
  const FreeSolidLists lists = BuildFreeSolidLists(
      pushes,
      scene->equations.arrays->free_solid_count,
      scene->equations.arrays->equation_count,
      std::span<const std::uint32_t>(
          scene->equations.arrays->first_equation_of_block,
          scene->equations.arrays->cell_block_count
      )
  );
  // Solid 0: the cells (1,1,1) and (2,0,3) in block 0 (one group) and (5,2,1), (6,3,3) in block 1 (a second group);
  // solid 1 the same two blocks.
  ASSERT_EQ(lists.solid_first_group.size(), 3U);
  EXPECT_EQ(lists.solid_first_group[1] - lists.solid_first_group[0], 2U);
  EXPECT_EQ(lists.solid_first_group[2] - lists.solid_first_group[1], 2U);
  // The cell (1,1,1) is pushed three times: twice by solid 0 and once by solid 1.
  std::uint32_t most_pushes_on_a_cell = 0;
  for (std::size_t equation = 0; equation + 1 < lists.push_starts.size(); ++equation) {
    most_pushes_on_a_cell =
        std::max(most_pushes_on_a_cell, lists.push_starts[equation + 1] - lists.push_starts[equation]);
  }
  EXPECT_EQ(most_pushes_on_a_cell, 3U);
  const std::expected<SolveResult, PressureFailure> cpu =
      SolvePressure(scene->equations, kDefaultSettings, nullptr, scene->outputs, scene->buffers());
  ASSERT_TRUE(cpu.has_value());
  EXPECT_GE(cpu->iteration_count, 1);
}

// Two solids, the second with an infinite inverse mass: its responses are not finite. The CPU's first failing push is
// the first push of solid 1 in the order of the sorted pushes; the replay's per-cell gather offers the push index as
// its key, so the smallest key is that push, whatever cell it lies in and whatever the thread order.
TEST(PressureSolveStepsInEveryThreadOrder, SecondSolidWithInfiniteInverseMass_FailsAtTheCpuPush) {
  std::unique_ptr<SolveScene> scene = BuildPushScene();
  ASSERT_NE(scene, nullptr);
  PressureArrays& arrays = ToPressureArrays(scene->buffers());
  for (std::size_t axis = 0; axis < 6; ++axis) {
    arrays.guided_inverse_masses.data()[1].values[axis][axis] = std::numeric_limits<double>::infinity();
  }
  const std::expected<SolveResult, PressureFailure> cpu =
      SolvePressure(scene->equations, kDefaultSettings, nullptr, scene->outputs, scene->buffers());
  ASSERT_FALSE(cpu.has_value());
  ASSERT_EQ(cpu.error().error, PressureError::kNotFinite);
  for (const grid::ReplayLaunch launch : BuildLaunches()) {
    SCOPED_TRACE(ToLaunchName(launch));
    ReplayedSolve replay(*scene, kDefaultSettings, launch);
    const std::expected<ReplayResult, PressureFailure> replayed = replay.Run();
    ASSERT_FALSE(replayed.has_value());
    EXPECT_EQ(replayed.error().error, PressureError::kNotFinite);
    EXPECT_EQ(replayed.error().cell_index.value, cpu.error().cell_index.value);
    EXPECT_EQ(
        std::bit_cast<std::uint64_t>(replayed.error().magnitude),
        std::bit_cast<std::uint64_t>(cpu.error().magnitude)
    );
  }
}

TEST(PressureSolveStepsInEveryThreadOrder, IterationLimit_IsTheCpuFailure) {
  // max_iterations 1: the first test finds the kept error above its limit, one iteration is made, the second test ends
  // the solve at the limit with kNotConverged at the worst cell of the kept error.
  for (const std::unique_ptr<SolveScene>& scene : BuildScenes()) {
    ASSERT_NE(scene, nullptr);
    const SolveSettings settings = {.max_iterations = 1};
    const std::expected<SolveResult, PressureFailure> cpu =
        SolvePressure(scene->equations, settings, nullptr, scene->outputs, scene->buffers());
    if (cpu.has_value()) {
      continue;
    }
    ASSERT_EQ(cpu.error().error, PressureError::kNotConverged) << scene->name;
    for (const grid::ReplayLaunch launch : BuildLaunches()) {
      SCOPED_TRACE(scene->name + ": " + ToLaunchName(launch));
      ReplayedSolve replay(*scene, settings, launch);
      const std::expected<ReplayResult, PressureFailure> replayed = replay.Run();
      ASSERT_FALSE(replayed.has_value());
      EXPECT_EQ(replayed.error().error, cpu.error().error);
      EXPECT_EQ(replayed.error().cell_index.value, cpu.error().cell_index.value);
      EXPECT_EQ(
          std::bit_cast<std::uint64_t>(replayed.error().magnitude),
          std::bit_cast<std::uint64_t>(cpu.error().magnitude)
      );
    }
  }
}

TEST(PressureSolveStepsInEveryThreadOrder, FreeSolidWithNegativeInverseMass_EndsAtDqWhateverTheOrder) {
  std::unique_ptr<SolveScene> scene = BuildMixedScene();
  ASSERT_NE(scene, nullptr);
  PressureArrays& arrays = ToPressureArrays(scene->buffers());
  for (std::uint32_t solid = 0; solid < scene->equations.arrays->free_solid_count; ++solid) {
    for (std::size_t axis = 0; axis < 6; ++axis) {
      arrays.guided_inverse_masses.data()[solid].values[axis][axis] = -1e12;
    }
  }
  const std::expected<SolveResult, PressureFailure> cpu =
      SolvePressure(scene->equations, kDefaultSettings, nullptr, scene->outputs, scene->buffers());
  ASSERT_FALSE(cpu.has_value());
  ASSERT_EQ(cpu.error().error, PressureError::kEquationsNotPositive);
  for (const grid::ReplayLaunch launch : BuildLaunches()) {
    SCOPED_TRACE(ToLaunchName(launch));
    ReplayedSolve replay(*scene, kDefaultSettings, launch);
    const std::expected<ReplayResult, PressureFailure> replayed = replay.Run();
    ASSERT_FALSE(replayed.has_value());
    EXPECT_EQ(replayed.error().error, PressureError::kEquationsNotPositive);
    EXPECT_EQ(
        std::bit_cast<std::uint64_t>(replayed.error().magnitude),
        std::bit_cast<std::uint64_t>(cpu.error().magnitude)
    );
  }
}

// What the CPU test's callback does after an iteration: scales the kept error once and sets the cancel flag.
struct CpuChanges {
  int scale_after_iteration = 0;
  double scale_factor = 1.0;
  int cancel_after_iteration = 0;
  std::atomic<bool>* cancel_flag = nullptr;
  std::size_t place_count = 0;
  bool is_scaled = false;
};

void ApplyCpuChanges(void* context, int iteration_count, double* kept_error) {
  auto* changes = static_cast<CpuChanges*>(context);
  if (changes->scale_after_iteration == iteration_count && !changes->is_scaled) {
    changes->is_scaled = true;
    for (std::size_t place = 0; place < changes->place_count; ++place) {
      kept_error[place] = changes->scale_factor * kept_error[place];
    }
  }
  if (changes->cancel_after_iteration == iteration_count && changes->cancel_flag != nullptr) {
    changes->cancel_flag->store(true);
  }
}

// Sets the callback of the CPU solve for its lifetime.
class ScopedCpuChanges {
 public:
  explicit ScopedCpuChanges(CpuChanges& changes) {
    ApplyOnIterationDone(ApplyCpuChanges, &changes);
  }
  ScopedCpuChanges(const ScopedCpuChanges&) = delete;
  ScopedCpuChanges& operator=(const ScopedCpuChanges&) = delete;
  ~ScopedCpuChanges() {
    ApplyOnIterationDone(nullptr, nullptr);
  }
};

// The CPU solve with the changes: the outcome the replay must give.
std::expected<SolveResult, PressureFailure>
SolveOnCpuWithChanges(SolveScene& scene, const SolveSettings& settings, CpuChanges& cpu_changes) {
  const ScopedCpuChanges scoped(cpu_changes);
  return SolvePressure(scene.equations, settings, cpu_changes.cancel_flag, scene.outputs, scene.buffers());
}

// The hydrostatic column needs more than one iteration. A cut of its kept error to a billionth after iteration 1 passes
// the stop rule while the pressure is far from the solution, so the first check fails and the solve restarts from the
// true error: the replay of the loop must restart, count it, and end with the CPU's iterations and bits.
TEST(PressureSolveStepsInEveryThreadOrder, KeptErrorCutAfterAnIteration_RestartsAsTheCpuDoes) {
  std::unique_ptr<SolveScene> scene = BuildColumnScene();
  ASSERT_NE(scene, nullptr);
  const std::size_t place_count = std::size_t{scene->staggered_grid().counts().cell_blocks} * kCellsPerBlock;
  CpuChanges cpu_changes = {.scale_after_iteration = 1, .scale_factor = 1e-9, .place_count = place_count};
  const std::expected<SolveResult, PressureFailure> cpu = SolveOnCpuWithChanges(*scene, kDefaultSettings, cpu_changes);
  ASSERT_TRUE(cpu.has_value());
  ASSERT_GE(cpu->restart_count, 1);
  const std::vector<double> expected_pressure(
      scene->pressure->values.data(),
      scene->pressure->values.data() + place_count
  );
  for (const grid::ReplayLaunch launch : BuildLaunches()) {
    SCOPED_TRACE(ToLaunchName(launch));
    ReplayedSolve
        replay(*scene, kDefaultSettings, launch, {.scale_error_after_iteration = 1, .scale_error_factor = 1e-9});
    const std::expected<ReplayResult, PressureFailure> replayed = replay.Run();
    ASSERT_TRUE(replayed.has_value());
    EXPECT_EQ(replayed->restart_count, cpu->restart_count);
    EXPECT_EQ(replayed->iteration_count, cpu->iteration_count);
    EXPECT_EQ(replayed->final_record_iteration, cpu->iteration_count);
    CheckSameBits(scene->pressure->values.data(), expected_pressure.data(), place_count, "pressure");
  }
}

// The limit of the stop rule, halved from the default until the CPU solve of `scene` needs a restart and is accepted:
// the kept error then meets a limit that the true error, in the last bits, does not, so the first check fails with no
// help from a test seam. Returns 0 when no limit of the halvings gives one.
double FindLimitWithARestart(SolveScene& scene) {
  double limit = SolveSettings{}.max_volume_error_rate;
  for (int halving = 0; halving < 40; ++halving) {
    const SolveSettings settings = {.max_volume_error_rate = limit};
    const std::expected<SolveResult, PressureFailure> cpu =
        SolvePressure(scene.equations, settings, nullptr, scene.outputs, scene.buffers());
    if (cpu.has_value() && cpu->restart_count >= 1) {
      return limit;
    }
    limit = 0.5 * limit;
  }
  return 0.0;
}

// The scenes with a free solid, at a limit so small that the first check fails: the loop restarts from the true error
// as the CPU does, and the check's free solid term, run on its record of its own, runs again after the restart.
TEST(PressureSolveStepsInEveryThreadOrder, FirstCheckFailsOnATinyLimit_ReplayRestartsAsTheCpuDoes) {
  std::vector<std::unique_ptr<SolveScene>> scenes;
  scenes.push_back(BuildMixedScene());
  scenes.push_back(BuildPushScene());
  for (const std::unique_ptr<SolveScene>& scene : scenes) {
    ASSERT_NE(scene, nullptr);
    const double limit = FindLimitWithARestart(*scene);
    ASSERT_GT(limit, 0.0) << scene->name;
    const SolveSettings settings = {.max_volume_error_rate = limit};
    const std::expected<SolveResult, PressureFailure> cpu =
        SolvePressure(scene->equations, settings, nullptr, scene->outputs, scene->buffers());
    ASSERT_TRUE(cpu.has_value());
    const std::size_t place_count = std::size_t{scene->staggered_grid().counts().cell_blocks} * kCellsPerBlock;
    const std::vector<double> expected_pressure(
        scene->pressure->values.data(),
        scene->pressure->values.data() + place_count
    );
    for (const grid::ReplayLaunch launch : BuildLaunches()) {
      SCOPED_TRACE(scene->name + ": " + ToLaunchName(launch));
      ReplayedSolve replay(*scene, settings, launch);
      const std::expected<ReplayResult, PressureFailure> replayed = replay.Run();
      ASSERT_TRUE(replayed.has_value());
      EXPECT_EQ(replayed->restart_count, cpu->restart_count);
      EXPECT_EQ(replayed->iteration_count, cpu->iteration_count);
      EXPECT_EQ(replayed->final_record_iteration, cpu->iteration_count);
      EXPECT_EQ(replay.term_check_count(), cpu->restart_count + 1);
      CheckSameBits(scene->pressure->values.data(), expected_pressure.data(), place_count, "pressure");
    }
  }
}

// The check's free solid term must leave the loop's record alone. On a record of its own (the GPU half) the term gives
// the CPU's outflow to the bit and the record keeps its iteration count and the norm of the right side; run on the
// loop's record, as it was, it resets them: the record then holds 0 iterations after an accepted check.
TEST(PressureSolveStepsInEveryThreadOrder, FreeSolidTerm_LeavesTheLoopRecordAsItWas) {
  std::unique_ptr<SolveScene> scene = BuildMixedScene();
  ASSERT_NE(scene, nullptr);
  const std::expected<SolveResult, PressureFailure> cpu =
      SolvePressure(scene->equations, kDefaultSettings, nullptr, scene->outputs, scene->buffers());
  ASSERT_TRUE(cpu.has_value());
  ASSERT_GE(cpu->iteration_count, 1);
  const grid::ReplayLaunch launch = {.order = grid::LaunchOrder::kForward, .thread_count = 0};
  ReplayedSolve on_its_own_record(*scene, kDefaultSettings, launch);
  const std::expected<ReplayResult, PressureFailure> own = on_its_own_record.Run();
  ASSERT_TRUE(own.has_value());
  EXPECT_GE(on_its_own_record.term_check_count(), 1);
  EXPECT_EQ(own->final_record_iteration, cpu->iteration_count);
  ReplayedSolve on_the_loop_record(*scene, kDefaultSettings, launch, {.is_term_on_the_loop_record = true});
  const std::expected<ReplayResult, PressureFailure> shared = on_the_loop_record.Run();
  ASSERT_TRUE(shared.has_value());
  EXPECT_EQ(shared->final_record_iteration, 0);
  EXPECT_NE(shared->final_record_iteration, cpu->iteration_count);
}

// Windows of passes: every window the loop started ends at a multiple of the period or at the most passes that the
// limit lets the solve use, and the loop reads the record once for each window and once for each restart.
TEST(PressureSolveStepsInEveryThreadOrder, WindowsOfPasses_EndAtAMultipleOrAtTheLimit) {
  const grid::ReplayLaunch launch = {.order = grid::LaunchOrder::kForward, .thread_count = 0};
  for (const std::unique_ptr<SolveScene>& scene : BuildScenes()) {
    ASSERT_NE(scene, nullptr);
    for (const int period : {1, 2, 3, 5, 8}) {
      for (const int max_iterations : {256, 4, 1, 0}) {
        SCOPED_TRACE(scene->name + ", period " + std::to_string(period) + ", limit " + std::to_string(max_iterations));
        const SolveSettings settings = {.max_iterations = max_iterations, .iterations_per_progress_read = period};
        ReplayedSolve replay(*scene, settings, launch);
        const std::expected<ReplayResult, PressureFailure> replayed = replay.Run();
        const int restart_count = replayed.has_value() ? replayed->restart_count : 0;
        ASSERT_FALSE(replay.windows().empty());
        for (const StartedWindow& window : replay.windows()) {
          const auto limit = static_cast<std::uint32_t>(max_iterations);
          const std::uint32_t most_passes_that_matter = window.iteration >= limit ? 1U : limit - window.iteration + 1U;
          EXPECT_GE(window.pass_count, 1U);
          EXPECT_LE(window.pass_count, static_cast<std::uint32_t>(period));
          EXPECT_LE(window.pass_count, most_passes_that_matter);
          const bool is_at_multiple = (window.iteration + window.pass_count) % static_cast<std::uint32_t>(period) == 0;
          const bool is_at_limit = window.pass_count == most_passes_that_matter;
          EXPECT_TRUE(is_at_multiple || is_at_limit);
        }
        if (replayed.has_value() || replayed.error().error == PressureError::kNotConverged) {
          // The loop read the record once after each window and once after the iteration of each restart.
          EXPECT_EQ(replay.read_count(), static_cast<int>(replay.windows().size()) + restart_count);
        }
      }
    }
  }
}

// A cancel flag set after iteration n is read where the CPU solve reads it: at a count that is a multiple of the
// period, before the first iteration, and also right after the iteration that follows a restart. The replay must be
// cancelled exactly when the CPU solve is, for every n and period, with and without a restart. The restarts come from a
// cut of the kept error after iteration 1 (the hydrostatic column), or from a limit so small that the first check fails
// (the open two-cell fixture and the mixed-size scene): the fixture then ends two iterations after its start, the
// second one after the restart, so only a read right after that iteration, at the count 2 of the periods 1 and 2, sees
// the flag before the solve is accepted.
TEST(PressureSolveStepsInEveryThreadOrder, CancelAfterAnIteration_IsReadWhereTheCpuReads) {
  const grid::ReplayLaunch launch = {.order = grid::LaunchOrder::kForward, .thread_count = 0};
  enum class Kind : std::uint8_t {
    kColumn,
    kMixed,
    kFixture,
  };
  struct Variant {
    Kind kind;
    bool is_cut;
    bool is_tiny_limit;
  };
  const std::vector<Variant> variants = {
      {.kind = Kind::kColumn, .is_cut = false, .is_tiny_limit = false},
      {.kind = Kind::kColumn, .is_cut = true, .is_tiny_limit = false},
      {.kind = Kind::kMixed, .is_cut = false, .is_tiny_limit = false},
      {.kind = Kind::kMixed, .is_cut = false, .is_tiny_limit = true},
      {.kind = Kind::kFixture, .is_cut = false, .is_tiny_limit = true},
  };
  for (const Variant variant : variants) {
    std::unique_ptr<SolveScene> scene;
    switch (variant.kind) {
      case Kind::kColumn:
        scene = BuildColumnScene();
        break;
      case Kind::kMixed:
        scene = BuildMixedScene();
        break;
      case Kind::kFixture:
        scene = BuildFixtureScene();
        break;
    }
    ASSERT_NE(scene, nullptr);
    const std::size_t place_count = std::size_t{scene->staggered_grid().counts().cell_blocks} * kCellsPerBlock;
    const double limit = variant.is_tiny_limit ? FindLimitWithARestart(*scene) : SolveSettings{}.max_volume_error_rate;
    ASSERT_GT(limit, 0.0);
    for (const int period : {1, 2, 3, 8}) {
      const SolveSettings settings = {.max_volume_error_rate = limit, .iterations_per_progress_read = period};
      CpuChanges plain_changes = {
          .scale_after_iteration = variant.is_cut ? 1 : 0,
          .scale_factor = 1e-9,
          .place_count = place_count,
      };
      const std::expected<SolveResult, PressureFailure> plain = SolveOnCpuWithChanges(*scene, settings, plain_changes);
      ASSERT_TRUE(plain.has_value());
      ASSERT_GE(plain->iteration_count, 1);
      if (variant.is_cut || variant.is_tiny_limit) {
        ASSERT_GE(plain->restart_count, 1);
      }
      for (int cancel_after = 1; cancel_after <= plain->iteration_count + 2; ++cancel_after) {
        SCOPED_TRACE(
            "scene " + scene->name + (variant.is_cut ? ", cut" : "") + (variant.is_tiny_limit ? ", tiny limit" : "")
            + ", period " + std::to_string(period) + ", cancel after " + std::to_string(cancel_after)
        );
        std::atomic<bool> cpu_flag{false};
        CpuChanges cpu_changes = {
            .scale_after_iteration = variant.is_cut ? 1 : 0,
            .scale_factor = 1e-9,
            .cancel_after_iteration = cancel_after,
            .cancel_flag = &cpu_flag,
            .place_count = place_count,
        };
        const std::expected<SolveResult, PressureFailure> cpu = SolveOnCpuWithChanges(*scene, settings, cpu_changes);
        std::atomic<bool> replay_flag{false};
        ReplayedSolve replay(
            *scene,
            settings,
            launch,
            {
                .cancel_flag = &replay_flag,
                .set_cancel_after_iteration = cancel_after,
                .scale_error_after_iteration = variant.is_cut ? 1 : 0,
                .scale_error_factor = 1e-9,
            }
        );
        const std::expected<ReplayResult, PressureFailure> replayed = replay.Run();
        ASSERT_EQ(cpu.has_value(), replayed.has_value());
        if (cpu.has_value()) {
          EXPECT_EQ(replayed->iteration_count, cpu->iteration_count);
          EXPECT_EQ(replayed->restart_count, cpu->restart_count);
        } else {
          EXPECT_EQ(replayed.error().error, cpu.error().error);
          EXPECT_EQ(cpu.error().error, PressureError::kCancelled);
        }
      }
    }
  }
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::pressure
