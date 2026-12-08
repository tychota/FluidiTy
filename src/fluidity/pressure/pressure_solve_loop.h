// The loop of the pressure solve on the GPU, as the CPU half runs it over the launches of the GPU half.
//
// Purpose: keep in one place what the CPU half decides between launches: when it reads the progress record, how many
//   passes it starts before the next read, when it reads the caller's cancel flag, and what it does with each state
//   the record shows. The GPU half and the replay of the GPU half on the CPU (a test) both run SolveByPasses, so the
//   schedule that the test checks is the one the GPU half keeps.
//
// Idea: the CPU makes no read of the GPU between two reads of the progress record. A pass is the test of the running
//   error and one iteration; the launches start `count` passes at once. Every launch of a pass returns at once when the
//   solve has ended, so passes started after the end cost the launches only, and the count is capped so that no more
//   are started than the iteration limit lets the solve use. After the passes the loop reads the record once and acts
//   on what it shows: a failure, the iteration limit, the stop rule met (the launches correct the velocity, check it
//   and restart from the true error when the check fails), or a solve that still runs. The caller's cancel flag is
//   read where the CPU solve reads it: before the first iteration and whenever the iteration count is a multiple of
//   iterations_per_progress_read, also right after a restart's iteration lands on a multiple.
//   Example: iterations_per_progress_read 8, iteration 5: 3 passes are started and then the record is read; iteration 8
//   is a multiple of 8, so the cancel flag is read; if the stop rule was met in the second pass, the record shows it at
//   that read, no cancel flag is read, and the CPU solve, which reads its flag only at a multiple, does not read it
//   either.
//
// Words:
//   pass            the test of the running error followed by one iteration of the conjugate gradient
//   progress read   one read of the progress record, the only wait of the loop on the GPU
//   restart         the solve starts again from the true error after a check found a cell above its limit
// Owns:    ComputePassCountToStart, ComputeIsProgressReadDue, FailureStage, CheckAndRestartResult, SolveLoopLaunches,
//          SolveByPasses
// Uses:    CPU-only guard (base/cpu_only.h), SolveSettings, SolveResult (pressure/pressure_solve.h), ProgressRecord,
//          SolveEnd (pressure/pressure_solve_steps.h), PressureFailure (pressure/pressure_error.h)
// Used by: pressure/pressure_solve_cpu.cc and the replay test of the GPU half on the CPU
// Read:    docs/method-paper/fluidity-method.typ <sec-pressure-solve>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <algorithm>
#include <atomic>
#include <concepts>
#include <cstdint>
#include <expected>
#include <optional>

#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_solve.h"
#include "fluidity/pressure/pressure_solve_steps.h"

namespace fluidity::pressure {

// Computes how many passes to start before the next read of the progress record: up to the next multiple of
// `iterations_per_progress_read` (a whole period when `iteration` is a multiple), and no more than
// max_iterations - iteration + 1, which is the most passes that can matter: that many iterations reach the limit, and
// the test of the next pass ends the solve. Never 0.
// Example: iteration 5, period 8, limit 100: 3. Iteration 8: 8. Iteration 98: 3 (two iterations and the last test).
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: the iteration, the period and the limit are three counts in the order of the sentence above.
constexpr std::uint32_t ComputePassCountToStart(
    std::uint32_t iteration,
    std::uint32_t iterations_per_progress_read,
    std::uint32_t max_iterations
) noexcept {
  const std::uint32_t passes_to_multiple = iterations_per_progress_read - (iteration % iterations_per_progress_read);
  const std::uint32_t passes_to_limit = iteration >= max_iterations ? 1U : max_iterations - iteration + 1U;
  return std::min(passes_to_multiple, passes_to_limit);
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// Computes whether the CPU solve reads the cancel flag at `iteration` iterations: when the count is a multiple of
// `iterations_per_progress_read` and was not the count of the last read (-1 before the first). A restart spends no
// iteration, so the count of a read is never offered twice.
constexpr bool
ComputeIsProgressReadDue(int iteration, int last_read_iteration, int iterations_per_progress_read) noexcept {
  return iteration != last_read_iteration && iteration % iterations_per_progress_read == 0;
}

// The stage whose launches resolve a failure of the record: the start of the solve and a restart apply the operator to
// the pressure, the loop applies it to the search direction.
enum class FailureStage : std::uint8_t {
  kStart,
  kLoop,
};

// What a check with its restart gave: whether the velocity was accepted, and otherwise the progress record after the
// restart's true error (the iteration count is unchanged).
struct CheckAndRestartResult {
  bool is_accepted = false;
  ProgressRecord restarted_record{};
};

// What the loop needs of the launches: the launches and reads of one solve. Every function that can fail returns the
// failure the solve returns.
//   ReadProgress           the one read of the loop
//   ApplyPasses(count)     starts `count` passes (test, then iteration); no read
//   ApplyOneIteration()       starts one iteration, the one after a restart; no read
//   FindFailure(record, stage)   the failure of a record that ended in kFailed (it may launch again and read)
//   BuildNotConvergedFailure()   the failure of the iteration limit when no check ran: the worst cell of the kept error
//   ApplyCheckAndRestart(record, result, last_check_failure)  corrects the velocity and checks it, sets result.report
//                          when accepted; else restarts from the true error and sets last_check_failure
template <typename Launches>
concept SolveLoopLaunches = requires(
    Launches& launches,
    const ProgressRecord& record,
    SolveResult& result,
    std::optional<PressureFailure>& last_check_failure,
    std::uint32_t count
) {
  { launches.ReadProgress() } -> std::same_as<std::expected<ProgressRecord, PressureFailure>>;
  { launches.ApplyPasses(count) } -> std::same_as<std::expected<void, PressureFailure>>;
  { launches.ApplyOneIteration() } -> std::same_as<std::expected<void, PressureFailure>>;
  { launches.FindFailure(record, FailureStage::kLoop) } -> std::same_as<PressureFailure>;
  { launches.BuildNotConvergedFailure() } -> std::same_as<PressureFailure>;
  {
    launches.ApplyCheckAndRestart(record, result, last_check_failure)
  } -> std::same_as<std::expected<CheckAndRestartResult, PressureFailure>>;
};

// Runs the loop of design steps 19 and 21 on `launches`, after their start. Returns once the check accepted the
// velocity (result.report, result.iteration_count and result.restart_count are set), or with the failure of the solve.
//
// Method: read the cancel flag at iteration 0; then repeat: start ComputePassCountToStart passes, read the record once,
//   set result.iteration_count from it, and act on its state. kFailed: the failure the launches find. kIterationLimit:
//   the last check's failure when a check ran, else the one the launches find. kWithinLimits: the check of the
//   launches; accepted ends the loop; else count the restart, return the last check's failure when the iteration limit
//   is reached, start the one iteration that follows a restart, read the record once, and test it as the CPU does (a
//   failure, then the cancel flag when the count is a multiple). kRunning: the cancel flag when the count is a
//   multiple.
// Fails: kCancelled  the flag was set at a read; every failure of the launches.
// NOLINTBEGIN(readability-function-cognitive-complexity)
// clang-tidy: a chain of launches and reads, each checked; a function for each state would pass the same values.
template <SolveLoopLaunches Launches>
std::expected<void, PressureFailure> SolveByPasses(
    Launches& launches,
    const SolveSettings& settings,
    const std::atomic<bool>* cancel_requested,
    SolveResult& result
) {
  const auto is_cancel_requested = [cancel_requested] {
    return cancel_requested != nullptr && cancel_requested->load();
  };
  const auto max_iterations = static_cast<std::uint32_t>(settings.max_iterations);
  const auto period = static_cast<std::uint32_t>(settings.iterations_per_progress_read);
  int last_read_iteration = -1;
  // Reads the flag when the CPU solve would at `iteration` iterations.
  const auto read_cancel_at = [&](std::uint32_t iteration) {
    const auto iteration_count = static_cast<int>(iteration);
    if (!ComputeIsProgressReadDue(iteration_count, last_read_iteration, settings.iterations_per_progress_read)) {
      return false;
    }
    last_read_iteration = iteration_count;
    return is_cancel_requested();
  };
  if (read_cancel_at(0)) {
    return std::unexpected(PressureFailure{.error = PressureError::kCancelled});
  }
  std::optional<PressureFailure> last_check_failure;
  std::uint32_t pass_count = ComputePassCountToStart(0, period, max_iterations);
  while (true) {
    if (const std::expected<void, PressureFailure> started = launches.ApplyPasses(pass_count); !started.has_value()) {
      return started;
    }
    std::expected<ProgressRecord, PressureFailure> record = launches.ReadProgress();
    if (!record.has_value()) {
      return std::unexpected(record.error());
    }
    result.iteration_count = static_cast<int>(record->iteration);
    if (record->end == SolveEnd::kFailed) {
      return std::unexpected(launches.FindFailure(*record, FailureStage::kLoop));
    }
    if (record->end == SolveEnd::kIterationLimit) {
      return std::unexpected(
          last_check_failure.has_value() ? *last_check_failure : launches.BuildNotConvergedFailure()
      );
    }
    if (record->end == SolveEnd::kWithinLimits) {
      const std::expected<CheckAndRestartResult, PressureFailure> checked =
          launches.ApplyCheckAndRestart(*record, result, last_check_failure);
      if (!checked.has_value()) {
        return std::unexpected(checked.error());
      }
      if (checked->is_accepted) {
        return {};
      }
      ++result.restart_count;
      // A restart spends no iteration, and one is made before the kept error is tested again.
      if (checked->restarted_record.iteration >= max_iterations) {
        // The check that restarted set last_check_failure just above, so the fallback is never taken.
        return std::unexpected(last_check_failure.value_or(PressureFailure{.error = PressureError::kInternalFault}));
      }
      if (const std::expected<void, PressureFailure> started = launches.ApplyOneIteration(); !started.has_value()) {
        return started;
      }
      record = launches.ReadProgress();
      if (!record.has_value()) {
        return std::unexpected(record.error());
      }
      result.iteration_count = static_cast<int>(record->iteration);
      if (record->end == SolveEnd::kFailed) {
        return std::unexpected(launches.FindFailure(*record, FailureStage::kLoop));
      }
    }
    if (read_cancel_at(record->iteration)) {
      return std::unexpected(PressureFailure{.error = PressureError::kCancelled});
    }
    pass_count = ComputePassCountToStart(record->iteration, period, max_iterations);
  }
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace fluidity::pressure
