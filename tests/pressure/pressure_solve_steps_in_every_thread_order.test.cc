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
// iterations and the report with those of SolvePressure on the same scene. The ladder pass is the CPU's (Task 43's test
// replays it), and so is the check of the velocity; the replay checks the steps, the order of the launches and the
// scalars, and the GPU test checks the launches. A failing solve must end with the failure the CPU gives: the failure
// of a scalar step, and the kNotConverged of a limit that is too small.
//
// Which wrong GPU half each test rejects: a free solid whose pushes of one cell are added in another order than the
// sorted pushes, or whose push sums are added in another order than one partial for each cell block and the tree, gives
// other bits in the scene with a free solid; a thread that writes the entry of another equation gives other bits in
// the reverse order; a loop that tests the running error after the iteration instead of before it, or that keeps rz
// before across a restart, gives another number of iterations; a dot product that adds the products in one running sum
// gives other bits where the products differ in size.

#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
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
#include "fluidity/pressure/pressure_solve_steps.h"
#include "fluidity/pressure/pressure_status_record.h"
#include "fluidity/pressure/solve_pieces_steps.h"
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
  std::optional<TwoCellFixture> fixture;
  PressureEquations equations;
  std::unique_ptr<HeldCellValues<double>> pressure;
  std::unique_ptr<HeldFaceValues<double>> velocity;
  SolvedArrays outputs;

  [[nodiscard]] PressureBuffers& buffers() const {
    return fixture.has_value() ? *fixture->scene->held.buffers : *scene->held.buffers;
  }
  [[nodiscard]] const grid::StaggeredGrid& staggered_grid() const {
    return fixture.has_value() ? fixture->scene->test_grid.grid : scene->test_grid.grid;
  }
};

// Builds the equations of the scene `scene` and the arrays of a solve; false, with a failed expectation, when a build
// failed.
bool BuildSolveScene(SolveScene& solve, EquationScene& scene) {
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

std::vector<std::unique_ptr<SolveScene>> BuildScenes() {
  std::vector<std::unique_ptr<SolveScene>> scenes;
  scenes.push_back(BuildMixedScene());
  scenes.push_back(BuildColumnScene());
  scenes.push_back(BuildFixtureScene());
  for (const std::unique_ptr<SolveScene>& scene : scenes) {
    EXPECT_NE(scene, nullptr);
  }
  return scenes;
}

// What the replay of one solve gives.
struct ReplayResult {
  int iteration_count = 0;
  FlowImbalanceReport report;
};

// The loop of the GPU half on the CPU: its records, its vectors and its free solids' arrays, and the launches.
class ReplayedSolve {
 public:
  ReplayedSolve(SolveScene& scene, const SolveSettings& settings, grid::ReplayLaunch launch)
      : scene_(scene),
        settings_(settings),
        launch_(launch),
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
        layer_values_(cell_place_count_, 0.0) {
  }

  std::expected<ReplayResult, PressureFailure> Run();

 private:
  // Runs step(item) for every item below `count`, as one launch of the loop: it returns at once when the solve ended.
  template <typename Step>
  void ApplyLaunch(std::size_t count, Step step) {
    if (progress_.end != SolveEnd::kRunning) {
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
    if (progress_.end != SolveEnd::kRunning && write_key_ == kNoFailureKey) {
      return;
    }
    grid::ApplyEveryThreadOfLaunch(count, launch_, [&](std::size_t item) {
      const OfferedFailure outcome = step(static_cast<std::uint32_t>(item));
      if (outcome.failure_key == kNoFailureKey) {
        return true;
      }
      if (write_key_ == kNoFailureKey) {
        progress_.failure_key = std::min(progress_.failure_key, outcome.failure_key);
      } else if (outcome.failure_key == write_key_ && outcome.is_failure_writer) {
        progress_.failure = outcome.failure;
      }
      return true;
    });
  }

  void Settle() {
    if (progress_.end == SolveEnd::kRunning && progress_.failure_key != kNoFailureKey) {
      progress_.end = SolveEnd::kFailed;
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
  std::expected<PressureFailure, PressureFailure> BuildNotConvergedFailure();
  std::expected<void, PressureFailure> ResolveFailure(bool is_start);

  SolveScene& scene_;
  SolveSettings settings_;
  grid::ReplayLaunch launch_;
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
  ProgressRecord progress_;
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
};

// The free solids' arrays as the GPU half builds them from the sorted pushes: the pushes of each equation, the groups
// (a solid's run of pushes in one cell block) and each solid's groups.
void ReplayedSolve::BuildFreeSolids() {
  const std::span<const FreeSolidPush> pushes = scene_.equations.free_solid_pushes;
  const std::uint32_t solid_count = record_.free_solid_count;
  push_starts_.assign(std::size_t{record_.equation_count} + 1, 0);
  for (const FreeSolidPush& push : pushes) {
    ++push_starts_[std::size_t{push.equation_index} + 1];
  }
  for (std::uint32_t equation = 0; equation < record_.equation_count; ++equation) {
    push_starts_[equation + 1] += push_starts_[equation];
  }
  std::vector<std::uint32_t> cursors(push_starts_.size(), 0);
  for (std::size_t equation = 0; equation < cursors.size(); ++equation) {
    cursors[equation] = push_starts_[equation];
  }
  push_order_.assign(pushes.size(), 0);
  for (std::uint32_t push_index = 0; push_index < pushes.size(); ++push_index) {
    push_order_[cursors[pushes[push_index].equation_index]++] = push_index;
  }
  solid_first_group_.assign(std::size_t{solid_count} + 1, 0);
  std::uint32_t next_push = 0;
  for (std::uint32_t solid = 0; solid < solid_count; ++solid) {
    solid_first_group_[solid] = static_cast<std::uint32_t>(group_first_push_.size());
    std::uint32_t last_block = grid::kNoIndex;
    while (next_push < pushes.size() && pushes[next_push].solid_index == solid) {
      const std::uint32_t block =
          record_.cell_equations[pushes[next_push].equation_index].cell_index.value / kCellsPerBlock;
      if (block != last_block) {
        group_first_push_.push_back(next_push);
        last_block = block;
      }
      ++next_push;
    }
  }
  const auto group_count = static_cast<std::uint32_t>(group_first_push_.size());
  solid_first_group_[solid_count] = group_count;
  group_first_push_.push_back(static_cast<std::uint32_t>(pushes.size()));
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

// One iteration: z from the CPU's ladder pass, rz, the direction, q and dq, the step.
std::expected<void, PressureFailure> ReplayedSolve::ApplyIteration() {
  if (const std::expected<void, PressureFailure> ladder =
          ApplyPressureLadderToArrays(scene_.equations, error_.data(), correction_.data(), scene_.buffers());
      !ladder.has_value()) {
    return progress_.end == SolveEnd::kRunning ? ladder : std::expected<void, PressureFailure>{};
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
  }
  return {};
}

// The failure of an iteration limit: kNotConverged at the lowest cell place of the largest rate of the kept error.
std::expected<PressureFailure, PressureFailure> ReplayedSolve::BuildNotConvergedFailure() {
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
  std::optional<PressureFailure> last_check_failure;
  ReplayResult result;
  while (true) {
    ApplyTest();
    if (progress_.end == SolveEnd::kFailed) {
      return std::unexpected(ResolveFailure(false).error());
    }
    if (progress_.end == SolveEnd::kIterationLimit) {
      if (last_check_failure.has_value()) {
        return std::unexpected(*last_check_failure);
      }
      return std::unexpected(*BuildNotConvergedFailure());
    }
    if (progress_.end == SolveEnd::kWithinLimits) {
      // The velocity is corrected and checked; a failed check restarts from the true error.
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
      const std::expected<FlowImbalanceReport, PressureFailure> report = CheckFlowImbalance(
          scene_.equations,
          *scene_.outputs.pressure,
          *scene_.outputs.velocity_after_pressure,
          settings_,
          scene_.buffers()
      );
      if (report.has_value()) {
        result.report = *report;
        break;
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
      const auto iteration_limit = static_cast<std::uint32_t>(settings_.max_iterations);
      if (progress_.iteration >= iteration_limit) {
        return std::unexpected(*last_check_failure);
      }
      if (const std::expected<void, PressureFailure> iterated = ApplyIteration(); !iterated.has_value()) {
        return std::unexpected(iterated.error());
      }
      continue;
    }
    if (const std::expected<void, PressureFailure> iterated = ApplyIteration(); !iterated.has_value()) {
      return std::unexpected(iterated.error());
    }
  }
  result.iteration_count = static_cast<int>(progress_.iteration);
  if (const std::expected<void, PressureFailure> offset =
          ApplyPressureOffset(scene_.equations, *scene_.outputs.pressure, scene_.buffers());
      !offset.has_value()) {
    return std::unexpected(offset.error());
  }
  return result;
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

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::pressure
