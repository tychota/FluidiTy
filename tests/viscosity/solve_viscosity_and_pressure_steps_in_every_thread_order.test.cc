// Functional test: the joint solve of the GPU, run as the GPU runs it, gives what the CPU joint solve gives.
//
// The GPU joint solve is the loop of viscosity/solve_viscosity_and_pressure_loop.h (ApplyJointSolveLoop) over a
// launcher: the inner solve's stages (viscosity/velocity_solve_device_steps.h) and the joint stages
// (viscosity/solve_viscosity_and_pressure_steps.h), each a thin loop over a per-thread step. This test runs that loop
// on the CPU with a launcher that runs every thread of each launch in launch order and in reverse, with the GPU's own
// number of threads and with 7 threads that each take several items, through
// SolveViscosityAndPressureThroughLoop, and compares the pressure and velocity words, the report and the counts
// bit for bit with the CPU joint solve, and the order of the callbacks and the cancel (the flag is read before each
// inner solve) with the CPU's.
//
// The replay shares the steps with the GPU, so a GPU half that drops or wrongly indexes its own copy of a pointer does
// not show here: only the GPU test checks that. What shows here: a joint step that reads a value another thread of its
// launch writes, a dot product that is not block partials then the fixed tree, a different order of the launches of an
// outer iteration, a gate that lets a launch after the accepted solve or the failure change a value, and a host loop
// that reads the control record at another time than the CPU reads its flags.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <iostream>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/run_on_call.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/testing/thread_replay.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_solve.h"
#include "fluidity/viscosity/solve_viscosity_and_pressure.h"
#include "fluidity/viscosity/solve_viscosity_and_pressure_loop.h"
#include "fluidity/viscosity/solve_viscosity_and_pressure_steps.h"
#include "fluidity/viscosity/testing/rate_point_fixture.h"
#include "fluidity/viscosity/testing/viscosity_scenes.h"
#include "fluidity/viscosity/velocity_solve_device_steps.h"
#include "fluidity/viscosity/viscosity_buffers.h"
#include "fluidity/viscosity/viscosity_error.h"
#include "fluidity/viscosity/viscosity_status_record.h"
#include "fluidity/viscosity/viscous_solid_types.h"

namespace fluidity::viscosity {
namespace {

// NOLINTBEGIN(readability-function-cognitive-complexity): a test expands one branch for each EXPECT_ macro.

using testing::BuildRatePointFixture;
using testing::HeldSolvedArrays;
using testing::RatePointFixture;

// The threads of a replay: the GPU's own number (0), and 7, so that each thread takes several items.
constexpr std::size_t kSmallThreadCount = 7;

// The launcher of ApplyJointSolveLoop that runs every thread of a launch on the CPU, in the order of `launch`, over a
// control record in CPU memory.
class ReplayJointLaunches {
 public:
  ReplayJointLaunches(const JointState& state, grid::ReplayLaunch launch, int* read_count)
      : device_(state), launch_(launch), read_count_(read_count) {
  }

  [[nodiscard]] RunOnCallStatus
  Launch(InnerSolveStage stage, const InnerStageArgs& args, std::uint32_t thread_count) const {
    grid::ApplyEveryThreadOfLaunch(thread_count, launch_, [&](std::size_t item) {
      OfferKey(ApplyInnerStageAt(device_.inner, stage, args, static_cast<std::uint32_t>(item)));
      return true;
    });
    return RunOnCallStatus::kDone;
  }

  [[nodiscard]] RunOnCallStatus
  LaunchJoint(JointStage stage, const JointStageArgs& args, std::uint32_t thread_count) const {
    grid::ApplyEveryThreadOfLaunch(thread_count, launch_, [&](std::size_t item) {
      OfferKey(ApplyJointStageAt(device_, stage, args, static_cast<std::uint32_t>(item)));
      return true;
    });
    return RunOnCallStatus::kDone;
  }

  [[nodiscard]] std::expected<void, ViscosityFailure> WriteControl(const InnerSolveControl& start_control) const {
    *device_.inner.control = start_control;
    return {};
  }

  [[nodiscard]] std::expected<void, ViscosityFailure> ReadControl(InnerSolveControl& control) const {
    ++*read_count_;
    control = *device_.inner.control;
    return {};
  }

 private:
  void OfferKey(std::uint64_t failure_key) const {
    if (failure_key != kNoFailureKey) {
      InnerSolveControl* control = device_.inner.control;
      control->status.failure_key = std::min(control->status.failure_key, failure_key);
    }
  }

  const JointState& device_;
  grid::ReplayLaunch launch_;
  int* read_count_;  // The reads of the control record: the loop's only look at the processor.
};

struct JointRun {
  std::unique_ptr<RatePointFixture> fixture;
  std::unique_ptr<HeldSolvedArrays> solved;
};

// The channel of 2 x 2 x 4 cells between the fixed base and the plate that moves at 1 m/s.
std::unique_ptr<JointRun> BuildChannelRun() {
  auto run = std::make_unique<JointRun>();
  run->fixture = BuildRatePointFixture(
      testing::ShearChannelSettings{
          .n = 4,
          .top_speed = 1.0,
          .profile = [](double height) {
            return height;
          },
      }
  );
  if (run->fixture == nullptr) {
    ADD_FAILURE() << "the scene did not build";
    return nullptr;
  }
  run->solved = testing::BuildHeldSolvedArrays(run->fixture->staggered_grid());
  if (run->solved == nullptr) {
    ADD_FAILURE() << "the solved arrays did not build";
    return nullptr;
  }
  return run;
}

// What a call gave: its result or failure, the output arrays' words, the mark and the callbacks it made.
struct CallResult {
  std::expected<ViscosityResult, ViscosityFailure> result = std::unexpected(ViscosityFailure{});
  std::vector<std::uint64_t> pressure_words;
  std::vector<std::uint64_t> velocity_words;
  // The coupling outputs: the blob pressures, the blocking faces' velocities, the near faces' w, the free solids'
  // motion, and the viscous push on each solid.
  std::vector<std::uint64_t> coupling_words;
  std::uint64_t step_try = 0;
  std::vector<std::string> callbacks;
};

// When a call ends: the number of finished inner solves after which the cancel flag is set (0 never).
struct Cancel {
  int after_finished_solve = 0;
};
constexpr Cancel kNoCancel = {.after_finished_solve = 0};
constexpr Cancel kCancelAfterFirstSolve = {.after_finished_solve = 1};

CallResult BuildCallResult(JointRun& run, std::expected<ViscosityResult, ViscosityFailure> result) {
  CallResult call;
  call.result = std::move(result);
  const pressure::SolvedArrays& outputs = run.solved->arrays;
  const std::size_t cell_places = std::size_t{outputs.pressure->block_count()} * grid::kCellPlacesPerBlock;
  const std::size_t face_places =
      std::size_t{outputs.velocity_after_pressure->block_count()} * grid::kFacePlacesPerBlock;
  for (std::size_t place = 0; place < cell_places; ++place) {
    call.pressure_words.push_back(std::bit_cast<std::uint64_t>(outputs.pressure->data()[place]));
  }
  for (std::size_t place = 0; place < face_places; ++place) {
    call.velocity_words.push_back(std::bit_cast<std::uint64_t>(outputs.velocity_after_pressure->data()[place]));
  }
  call.step_try = outputs.step_try;
  const auto add_words = [&call](std::span<const double> values) {
    for (const double value : values) {
      call.coupling_words.push_back(std::bit_cast<std::uint64_t>(value));
    }
  };
  add_words(outputs.sealed_gas_pressure);
  add_words(outputs.blocking_material_velocity_after_pressure);
  add_words(run.solved->extra.material_face_velocity_after_solve);
  add_words(run.solved->extra.free_solid_motion);
  if (call.result.has_value()) {
    for (const ViscousPushOnSolid& push : call.result->viscous_push_on_solids) {
      add_words(
          std::array<double, 6>{
              push.push.x,
              push.push.y,
              push.push.z,
              push.turning_push.x,
              push.turning_push.y,
              push.turning_push.z,
          }
      );
    }
  }
  return call;
}

// The callbacks of a call: they log each start and finish, and set the flag after the finish `cancel` names.
struct Callbacks {
  std::atomic<bool> cancel_requested = false;
  std::vector<std::string> log;
  OnInnerSolveStarting starting;
  OnInnerSolveFinished finished;

  explicit Callbacks(Cancel cancel) {
    starting = [this](int number) {
      log.push_back("start " + std::to_string(number));
    };
    finished = [this, cancel](int count) {
      log.push_back("finish " + std::to_string(count));
      if (count == cancel.after_finished_solve) {
        cancel_requested = true;
      }
    };
  }
};

CallResult SolveOnCpu(JointRun& run, const ViscositySettings& settings, Cancel cancel) {
  const Callbacks callbacks(cancel);
  CallResult call = BuildCallResult(
      run,
      SolveViscosityAndPressureReportingSolves(
          run.fixture->ToViscosityInputs(),
          settings,
          &callbacks.cancel_requested,
          run.fixture->buffers(),
          run.solved->arrays,
          run.solved->extra,
          callbacks.starting,
          callbacks.finished
      )
  );
  call.callbacks = callbacks.log;
  return call;
}

// Whether a replay is told the inner solves: the callbacks read the control record at each finished solve, so the
// production cadence of the loop (no callbacks) is the one the read count is checked on.
enum class CallbackMode : std::uint8_t {
  kLogged,
  kNone,
};

// The replay of one call: its result and the reads of the control record the loop made.
struct ReplayCall {
  CallResult call;
  int read_count = 0;
};

// The value a poisoned double array holds: a NaN, so a replay that reads a value it never wrote fails its comparison.
constexpr double kPoisonValue = std::numeric_limits<double>::quiet_NaN();
// The byte of a poisoned integer array: every entry reads as 0xA5A5..., which no index, mark or count takes.
constexpr int kPoisonByte = 0xA5;

void ApplyPoisonToValues(double* values, std::size_t count) {
  if (values != nullptr) {
    std::fill_n(values, count, kPoisonValue);
  }
}

void ApplyPoisonToBuffer(Buffer<double>& buffer) {
  ApplyPoisonToValues(buffer.data(), buffer.size());
}

void ApplyPoisonToCellValues(grid::CellValues<double>& values) {
  ApplyPoisonToBuffer(values.buffer());
}

void ApplyPoisonToFaceValues(grid::FaceValues<double>& values) {
  ApplyPoisonToBuffer(values.buffer());
}

// Fills every working array of the buffers and every output of the call with poison, before a replay. A replay runs
// on the buffers that the CPU call before it left with the CPU's own values, so a launch that reads an array it never
// wrote would read the CPU's bits and pass; with the arrays poisoned it reads poison and the replay fails. Not
// poisoned: what the build of the rate points and the caller write before the solve (the rate points, their lists,
// the near faces' and free solids' inputs and the face inertia).
void ApplyPoisonToWorkingArrays(JointRun& run) {
  ViscosityArrays& arrays = run.fixture->buffers().arrays();
  ApplyPoisonToCellValues(arrays.pressure_candidate);
  ApplyPoisonToCellValues(arrays.imbalance);
  ApplyPoisonToCellValues(arrays.pressure_diagonal);
  for (grid::CellValues<double>& direction : arrays.kept_directions) {
    ApplyPoisonToCellValues(direction);
  }
  for (grid::CellValues<double>& response : arrays.kept_responses) {
    ApplyPoisonToCellValues(response);
  }
  ApplyPoisonToBuffer(arrays.point_rate);
  ApplyPoisonToBuffer(arrays.power_partials);
  ApplyPoisonToFaceValues(arrays.velocity_diagonal);
  ApplyPoisonToFaceValues(arrays.base_momentum);
  ApplyPoisonToFaceValues(arrays.momentum);
  ApplyPoisonToFaceValues(arrays.candidate_velocity);
  ApplyPoisonToFaceValues(arrays.error);
  ApplyPoisonToFaceValues(arrays.scaled_error);
  ApplyPoisonToFaceValues(arrays.direction);
  ApplyPoisonToFaceValues(arrays.operator_output);
  for (Buffer<double>& blob_vector : arrays.sealed_gas_blob_vectors) {
    ApplyPoisonToBuffer(blob_vector);
  }
  ApplyPoisonToBuffer(arrays.material_face_vectors);
  ApplyPoisonToBuffer(arrays.free_solid_vectors);
  ApplyPoisonToBuffer(arrays.material_face_momentum);
  ApplyPoisonToBuffer(arrays.material_face_velocity);
  ApplyPoisonToBuffer(arrays.blocking_material_velocity);
  ApplyPoisonToBuffer(arrays.blocking_material_push);
  ApplyPoisonToBuffer(arrays.free_solid_momentum);
  ApplyPoisonToBuffer(arrays.free_solid_motion);
  ApplyPoisonToBuffer(arrays.free_solid_push);
  ApplyPoisonToBuffer(arrays.free_solid_blocks);
  ApplyPoisonToBuffer(arrays.free_solid_factors);
  ApplyPoisonToBuffer(arrays.solid_push_partials);
  ApplyPoisonToBuffer(arrays.push_on_solids);
  const Vec3 poison_vector = {.x = kPoisonValue, .y = kPoisonValue, .z = kPoisonValue};
  for (std::size_t solid = 0; solid < arrays.push_on_solids_cpu.size(); ++solid) {
    arrays.push_on_solids_cpu.data()[solid] = {.push = poison_vector, .turning_push = poison_vector};
  }
  if (arrays.blocking_face_marks_cpu.data() != nullptr) {
    std::fill_n(
        arrays.blocking_face_marks_cpu.data(),
        arrays.blocking_face_marks_cpu.size(),
        std::uint8_t{kPoisonByte}
    );
  }
  HeldSolvedArrays& solved = *run.solved;
  ApplyPoisonToCellValues(*solved.arrays.pressure);
  ApplyPoisonToFaceValues(*solved.arrays.velocity_after_pressure);
  ApplyPoisonToValues(solved.arrays.sealed_gas_pressure.data(), solved.arrays.sealed_gas_pressure.size());
  ApplyPoisonToValues(
      solved.arrays.blocking_material_velocity_after_pressure.data(),
      solved.arrays.blocking_material_velocity_after_pressure.size()
  );
  ApplyPoisonToValues(
      solved.extra.material_face_velocity_after_solve.data(),
      solved.extra.material_face_velocity_after_solve.size()
  );
  ApplyPoisonToValues(solved.extra.free_solid_motion.data(), solved.extra.free_solid_motion.size());
}

ReplayCall SolveOnReplay(
    JointRun& run,
    const ViscositySettings& settings,
    Cancel cancel,
    grid::ReplayLaunch launch,
    CallbackMode mode
) {
  ApplyPoisonToWorkingArrays(run);
  const Callbacks callbacks(cancel);
  const OnInnerSolveStarting no_starting;
  const OnInnerSolveFinished no_finished;
  ReplayCall replayed;
  int* read_count = &replayed.read_count;
  InnerSolveControl control;
  const JointLoopReplay replay = {
      .control = &control,
      .run_steps = [launch, read_count](const JointSolveRun& joint_run) {
        ReplayJointLaunches launches(joint_run.state, launch, read_count);
        return ApplyJointSolveLoop(launches, joint_run);
      },
  };
  replayed.call = BuildCallResult(
      run,
      SolveViscosityAndPressureThroughLoop(
          run.fixture->ToViscosityInputs(),
          settings,
          &callbacks.cancel_requested,
          run.fixture->buffers(),
          run.solved->arrays,
          run.solved->extra,
          mode == CallbackMode::kLogged ? callbacks.starting : no_starting,
          mode == CallbackMode::kLogged ? callbacks.finished : no_finished,
          replay
      )
  );
  replayed.call.callbacks = callbacks.log;
  return replayed;
}

std::array<grid::ReplayLaunch, 4> BuildLaunches() {
  const grid::ReplayLaunch forward_full = {.order = grid::LaunchOrder::kForward, .thread_count = 0};
  const grid::ReplayLaunch reverse_full = {.order = grid::LaunchOrder::kReverse, .thread_count = 0};
  const grid::ReplayLaunch forward_small = {.order = grid::LaunchOrder::kForward, .thread_count = kSmallThreadCount};
  const grid::ReplayLaunch reverse_small = {.order = grid::LaunchOrder::kReverse, .thread_count = kSmallThreadCount};
  return {forward_full, reverse_full, forward_small, reverse_small};
}

void CheckSameCall(const CallResult& replay, const CallResult& cpu, const std::string& what) {
  ASSERT_EQ(replay.result.has_value(), cpu.result.has_value()) << what;
  EXPECT_EQ(replay.callbacks, cpu.callbacks) << what;
  EXPECT_EQ(replay.step_try, cpu.step_try) << what;
  if (!cpu.result.has_value()) {
    EXPECT_EQ(replay.result.error().error, cpu.result.error().error) << what;
    EXPECT_EQ(replay.result.error().face_piece_index.value, cpu.result.error().face_piece_index.value) << what;
    EXPECT_EQ(replay.result.error().cell_index.value, cpu.result.error().cell_index.value) << what;
    EXPECT_EQ(
        std::bit_cast<std::uint64_t>(replay.result.error().magnitude),
        std::bit_cast<std::uint64_t>(cpu.result.error().magnitude)
    ) << what;
    EXPECT_EQ(
        std::bit_cast<std::uint64_t>(replay.result.error().limit),
        std::bit_cast<std::uint64_t>(cpu.result.error().limit)
    ) << what;
    return;
  }
  EXPECT_EQ(replay.pressure_words, cpu.pressure_words) << what;
  EXPECT_EQ(replay.velocity_words, cpu.velocity_words) << what;
  EXPECT_EQ(replay.coupling_words, cpu.coupling_words) << what;
  const ViscosityResult& replay_result = *replay.result;
  const ViscosityResult& cpu_result = *cpu.result;
  EXPECT_EQ(replay_result.pressure_iteration_count, cpu_result.pressure_iteration_count) << what;
  EXPECT_EQ(replay_result.velocity_solve_count, cpu_result.velocity_solve_count) << what;
  EXPECT_EQ(replay_result.velocity_iteration_count, cpu_result.velocity_iteration_count) << what;
  EXPECT_EQ(
      std::bit_cast<std::uint64_t>(replay_result.largest_momentum_error),
      std::bit_cast<std::uint64_t>(cpu_result.largest_momentum_error)
  ) << what;
  EXPECT_EQ(
      std::bit_cast<std::uint64_t>(replay_result.power_lost_to_viscosity),
      std::bit_cast<std::uint64_t>(cpu_result.power_lost_to_viscosity)
  ) << what;
  EXPECT_EQ(
      std::bit_cast<std::uint64_t>(replay_result.flow_imbalance.max_volume_error_rate),
      std::bit_cast<std::uint64_t>(cpu_result.flow_imbalance.max_volume_error_rate)
  ) << what;
}

std::string ToLaunchMessage(grid::ReplayLaunch launch) {
  return "order " + std::to_string(static_cast<int>(launch.order)) + ", threads " + std::to_string(launch.thread_count);
}

TEST(SolveViscosityAndPressureStepsInEveryThreadOrder, Accepted_MatchesTheCpuCall) {
  const std::unique_ptr<JointRun> run = BuildChannelRun();
  ASSERT_NE(run, nullptr);
  const ViscositySettings settings;
  const CallResult cpu = SolveOnCpu(*run, settings, kNoCancel);
  ASSERT_TRUE(cpu.result.has_value());
  EXPECT_GE(cpu.result->velocity_solve_count, 1);
  for (const grid::ReplayLaunch launch : BuildLaunches()) {
    CheckSameCall(
        SolveOnReplay(*run, settings, kNoCancel, launch, CallbackMode::kLogged).call,
        cpu,
        ToLaunchMessage(launch)
    );
  }
}

TEST(SolveViscosityAndPressureStepsInEveryThreadOrder, CancelAfterTheFirstInnerSolve_IsCancelledBeforeTheNext) {
  const std::unique_ptr<JointRun> run = BuildChannelRun();
  ASSERT_NE(run, nullptr);
  const ViscositySettings settings;
  const CallResult cpu = SolveOnCpu(*run, settings, kCancelAfterFirstSolve);
  ASSERT_FALSE(cpu.result.has_value());
  EXPECT_EQ(cpu.result.error().error, ViscosityError::kCancelled);
  for (const grid::ReplayLaunch launch : BuildLaunches()) {
    CheckSameCall(
        SolveOnReplay(*run, settings, kCancelAfterFirstSolve, launch, CallbackMode::kLogged).call,
        cpu,
        ToLaunchMessage(launch)
    );
  }
}

TEST(SolveViscosityAndPressureStepsInEveryThreadOrder, InnerSolveWithOneIteration_FailsAsOnTheCpu) {
  const std::unique_ptr<JointRun> run = BuildChannelRun();
  ASSERT_NE(run, nullptr);
  ViscositySettings settings;
  settings.velocity_solve.max_iterations = 1;
  const CallResult cpu = SolveOnCpu(*run, settings, kNoCancel);
  ASSERT_FALSE(cpu.result.has_value());
  EXPECT_EQ(cpu.result.error().error, ViscosityError::kVelocitySolveDidNotConverge);
  for (const grid::ReplayLaunch launch : BuildLaunches()) {
    CheckSameCall(
        SolveOnReplay(*run, settings, kNoCancel, launch, CallbackMode::kLogged).call,
        cpu,
        ToLaunchMessage(launch)
    );
  }
}

// A scene with coupling terms, as the coupled joint tests build it.
template <typename Settings>
std::unique_ptr<JointRun> BuildCoupledRun(const Settings& settings) {
  auto run = std::make_unique<JointRun>();
  run->fixture = BuildRatePointFixture(settings);
  if (run->fixture == nullptr) {
    ADD_FAILURE() << "the scene did not build";
    return nullptr;
  }
  run->solved = testing::BuildHeldSolvedArrays(*run->fixture);
  if (run->solved == nullptr) {
    ADD_FAILURE() << "the solved arrays did not build";
    return nullptr;
  }
  return run;
}

// The replay of the accepted solve of `run` in every launch order is the CPU call to the bit, with the callbacks and
// the outputs of every coupling term.
void CheckCoupledSceneMatchesTheCpu(JointRun& run, const ViscositySettings& settings) {
  const CallResult cpu = SolveOnCpu(run, settings, kNoCancel);
  ASSERT_TRUE(cpu.result.has_value());
  EXPECT_FALSE(cpu.coupling_words.empty());
  std::cout << "outer " << cpu.result->pressure_iteration_count << ", inner solves " << cpu.result->velocity_solve_count
            << ", inner iterations " << cpu.result->velocity_iteration_count << "\n";
  for (const grid::ReplayLaunch launch : BuildLaunches()) {
    CheckSameCall(
        SolveOnReplay(run, settings, kNoCancel, launch, CallbackMode::kLogged).call,
        cpu,
        ToLaunchMessage(launch)
    );
  }
  // The production cadence on a coupled scene: one read of the record for each outer iteration.
  for (const grid::ReplayLaunch launch : BuildLaunches()) {
    const ReplayCall replayed = SolveOnReplay(run, settings, kNoCancel, launch, CallbackMode::kNone);
    ASSERT_TRUE(replayed.call.result.has_value()) << ToLaunchMessage(launch);
    EXPECT_EQ(replayed.call.coupling_words, cpu.coupling_words) << ToLaunchMessage(launch);
    EXPECT_EQ(replayed.read_count, replayed.call.result->pressure_iteration_count + 1) << ToLaunchMessage(launch);
  }
}

// A closed box of 4 x 4 x 4 cells whose corner cell holds half a cell of liquid and gains an added volume rate of 0.9
// of the sealed blob's limit: the blob's leftover rate, whose share the joint loop takes out of each cell's volume
// error (kErrorLessSealedShare on the replay).
TEST(SolveViscosityAndPressureStepsInEveryThreadOrder, SealedBlobWithALeftoverRate_MatchesTheCpuCall) {
  const std::unique_ptr<JointRun> run = BuildCoupledRun(testing::ClosedBoxSettings{.n = 4});
  ASSERT_NE(run, nullptr);
  const std::uint32_t corner_place = run->fixture->scene->equations.blobs[0].first_cell_index.value;
  pressure::ToPressureArrays(run->fixture->pressure_buffers()).cell_geometry.data()[corner_place].filled_volume *= 0.5;
  ASSERT_TRUE(testing::ApplyStepStart(*run->fixture, nullptr).has_value());
  const pressure::SolveSettings pressure_settings;
  const double blob_volume = run->fixture->scene->equations.blobs[0].filled_volume;
  run->fixture->scene->pressure_scene->arrays.added_volume_rate.data()[corner_place] =
      0.9 * pressure_settings.max_volume_error_rate * blob_volume;
  ASSERT_TRUE(testing::ApplyStepStart(*run->fixture, nullptr).has_value());
  ASSERT_NE(run->fixture->scene->equations.blobs[0].incompatible_volume_rate, 0.0);
  const ViscositySettings settings;
  const CallResult cpu = SolveOnCpu(*run, settings, kNoCancel);
  ASSERT_TRUE(cpu.result.has_value());
  EXPECT_GT(cpu.result->pressure_iteration_count, 0);
  for (const grid::ReplayLaunch launch : BuildLaunches()) {
    CheckSameCall(
        SolveOnReplay(*run, settings, kNoCancel, launch, CallbackMode::kLogged).call,
        cpu,
        ToLaunchMessage(launch)
    );
  }
}

// The blob, the near face with its blocking face, and the free plate with its solid point coefficients.
TEST(SolveViscosityAndPressureStepsInEveryThreadOrder, CoupledTermsScene_MatchesTheCpuCall) {
  const std::unique_ptr<JointRun> run = BuildCoupledRun(testing::CoupledTermsSceneSettings{});
  ASSERT_NE(run, nullptr);
  CheckCoupledSceneMatchesTheCpu(*run, ViscositySettings{});
}

// A sealed gas column, carried and heated: the blob entries of the dots, the direction and the move.
TEST(SolveViscosityAndPressureStepsInEveryThreadOrder, GasColumn_MatchesTheCpuCall) {
  const std::unique_ptr<JointRun> run = BuildCoupledRun(
      testing::GasColumnSettings{.viscosity = 0.1, .blob_pressure_above_atmosphere = 3.0, .heat_volume_rate = 2e-6}
  );
  ASSERT_NE(run, nullptr);
  CheckCoupledSceneMatchesTheCpu(*run, ViscositySettings{});
}

// Near faces over blocking faces, a layer of springs under water.
TEST(SolveViscosityAndPressureStepsInEveryThreadOrder, SpringyLayer_MatchesTheCpuCall) {
  const std::unique_ptr<JointRun> run = BuildCoupledRun(testing::SpringyLayerSettings{.viscosity = 1.0});
  ASSERT_NE(run, nullptr);
  CheckCoupledSceneMatchesTheCpu(*run, ViscositySettings{});
}

// A free box in the water over the layer: near faces, a free solid and its solid point coefficients.
TEST(SolveViscosityAndPressureStepsInEveryThreadOrder, SpringyLayerWithFreeBox_MatchesTheCpuCall) {
  const std::unique_ptr<JointRun> run =
      BuildCoupledRun(testing::SpringyLayerSettings{.cell_width = 0.025, .viscosity = 1.0, .has_free_box = true});
  ASSERT_NE(run, nullptr);
  CheckCoupledSceneMatchesTheCpu(*run, ViscositySettings{});
}

// Two free boxes in a closed box of liquid: two 6 x 6 blocks, two solids' partials in each cell block and the sums over
// the blocks, in block order, and the solid point coefficients of both, each launch order against the CPU call.
TEST(SolveViscosityAndPressureStepsInEveryThreadOrder, TwoFreeBoxes_MatchTheCpuCall) {
  const std::unique_ptr<JointRun> run = BuildCoupledRun(testing::BuildTwoFreeBoxesSettings());
  ASSERT_NE(run, nullptr);
  ASSERT_EQ(run->fixture->scene->free_solids.size(), 2U);
  CheckCoupledSceneMatchesTheCpu(*run, ViscositySettings{});
  // Both boxes are the stored solid of some rate points, so both sums of the push and of the base momentum are used.
  const ViscosityArrays& arrays = run->fixture->buffers().arrays();
  std::array<int, 2> points_of_box = {0, 0};
  for (std::int32_t point = 0; point < run->fixture->buffers().rate_point_count(); ++point) {
    const std::int32_t stored_solid = arrays.solid_index_of_point.data()[point];
    if (stored_solid == 1 || stored_solid == 2) {
      ++points_of_box[static_cast<std::size_t>(stored_solid - 1)];
    }
  }
  EXPECT_GT(points_of_box[0], 0);
  EXPECT_GT(points_of_box[1], 0);
}

// The production cadence: no callbacks, so the loop's own reads are the only ones. An accepted solve reads the control
// record once for each outer iteration (pressure_iteration_count counts the corrections, so one more pass than that),
// and a launch never reads it.
TEST(
    SolveViscosityAndPressureStepsInEveryThreadOrder,
    AcceptedWithoutCallbacks_ReadsTheRecordOnceForEachOuterIteration
) {
  const std::unique_ptr<JointRun> run = BuildChannelRun();
  ASSERT_NE(run, nullptr);
  const ViscositySettings settings;
  const CallResult cpu = SolveOnCpu(*run, settings, kNoCancel);
  ASSERT_TRUE(cpu.result.has_value());
  for (const grid::ReplayLaunch launch : BuildLaunches()) {
    const ReplayCall replayed = SolveOnReplay(*run, settings, kNoCancel, launch, CallbackMode::kNone);
    ASSERT_TRUE(replayed.call.result.has_value()) << ToLaunchMessage(launch);
    EXPECT_EQ(replayed.call.pressure_words, cpu.pressure_words) << ToLaunchMessage(launch);
    EXPECT_EQ(replayed.call.velocity_words, cpu.velocity_words) << ToLaunchMessage(launch);
    EXPECT_EQ(replayed.read_count, replayed.call.result->pressure_iteration_count + 1) << ToLaunchMessage(launch);
  }
}

// A failure inside an inner solve, without callbacks: the failure is the control record's, found by the one read of the
// outer iteration, and equals the CPU's in every field.
TEST(SolveViscosityAndPressureStepsInEveryThreadOrder, InnerSolveThatFailsWithoutCallbacks_IsTheCpuFailure) {
  const std::unique_ptr<JointRun> run = BuildChannelRun();
  ASSERT_NE(run, nullptr);
  ViscositySettings settings;
  settings.velocity_solve.max_iterations = 1;
  const CallResult cpu = SolveOnCpu(*run, settings, kNoCancel);
  ASSERT_FALSE(cpu.result.has_value());
  for (const grid::ReplayLaunch launch : BuildLaunches()) {
    const ReplayCall replayed = SolveOnReplay(*run, settings, kNoCancel, launch, CallbackMode::kNone);
    ASSERT_FALSE(replayed.call.result.has_value()) << ToLaunchMessage(launch);
    EXPECT_EQ(replayed.call.result.error().error, cpu.result.error().error) << ToLaunchMessage(launch);
    EXPECT_EQ(replayed.read_count, 1) << ToLaunchMessage(launch);
  }
}

// The two failures of the direction step, with the keys the step offers and the failure FindJointFailureOfKey finds
// again from the smallest key: a cell whose diagonal is 0 with a volume error that is not 0 is
// kPressureSolveDidNotConverge with its volume error, and a volume error that is NaN is kNotFinite with the direction
// it gave, as the CPU's loop reports them. The smaller cell wins whichever thread ran first. The NaN case's key is the
// key that cell 2's thread offered, not a number written by hand.
TEST(SolveViscosityAndPressureStepsInEveryThreadOrder, DirectionStepFailures_AreFoundAgainFromTheSmallestKey) {
  constexpr std::size_t kCells = 6;
  std::array<double, kCells> imbalance = {0.5, 0.25, std::numeric_limits<double>::quiet_NaN(), 0.0, 0.5, 0.0};
  std::array<double, kCells> diagonal = {2.0, 0.0, 4.0, 0.0, 0.0, 3.0};
  std::array<double, kCells> direction = {};
  InnerSolveControl control;
  JointState state;
  state.inner.control = &control;
  state.imbalance = imbalance.data();
  state.pressure_diagonal = diagonal.data();
  state.cell_place_count = kCells;
  JointStageArgs args;
  args.output = direction.data();
  for (const grid::LaunchOrder order : grid::kLaunchOrders) {
    control = InnerSolveControl{};
    std::array<std::uint64_t, kCells> offered_keys = {};
    const grid::ReplayLaunch launch = {.order = order, .thread_count = 0};
    grid::ApplyEveryThreadOfLaunch(kCells, launch, [&](std::size_t item) {
      const std::uint64_t key =
          ApplyJointStageAt(state, JointStage::kDirection, args, static_cast<std::uint32_t>(item));
      offered_keys[item] = key;
      control.status.failure_key = std::min(control.status.failure_key, key);
      return true;
    });
    ASSERT_NE(control.status.failure_key, kNoFailureKey);
    const ViscosityFailure first = FindJointFailureOfKey(state, direction.data(), control.status.failure_key);
    EXPECT_EQ(first.error, ViscosityError::kPressureSolveDidNotConverge);
    EXPECT_EQ(first.cell_index.value, 1U);
    EXPECT_EQ(first.magnitude, 0.25);
    EXPECT_EQ(first.face_piece_index.value, grid::kNoIndex);
    // Cell 2: the NaN volume error divided by a diagonal above 0 is not finite.
    ASSERT_NE(offered_keys[2], kNoFailureKey);
    const ViscosityFailure not_finite = FindJointFailureOfKey(state, direction.data(), offered_keys[2]);
    EXPECT_EQ(not_finite.error, ViscosityError::kNotFinite);
    EXPECT_EQ(not_finite.cell_index.value, 2U);
    EXPECT_TRUE(std::isnan(not_finite.magnitude));
  }
}

// The failure of the move step: the pressure of a cell minus the step times its direction that is not finite is
// kNotFinite at that cell with the moved value, as the CPU's ApplyPressureCorrection reports it (the first cell by
// place). Cells 1 and 3 overflow; the smaller cell wins in every launch order, and the key it offered is the one that
// FindJointFailureOfKey finds again, with the moved pressure as its magnitude. A cell that does not overflow is moved.
TEST(SolveViscosityAndPressureStepsInEveryThreadOrder, MoveStepFailure_IsTheFirstCellWhoseMovedPressureIsNotFinite) {
  constexpr std::size_t kCells = 5;
  constexpr double kHuge = 1.0e308;
  const std::array<double, kCells> start_pressure = {1.0, 2.0, 3.0, 4.0, 5.0};
  const std::array<double, kCells> direction = {1.0, kHuge, 1.0, kHuge, 1.0};
  for (const grid::LaunchOrder order : grid::kLaunchOrders) {
    std::array<double, kCells> pressure = start_pressure;
    InnerSolveControl control;
    control.pressure_step = 10.0;  // 10 x 1e308 overflows to infinity.
    JointState state;
    state.inner.control = &control;
    state.pressure_candidate = pressure.data();
    state.cell_place_count = kCells;
    JointStageArgs args;
    args.output = const_cast<double*>(direction.data());  // NOLINT(cppcoreguidelines-pro-type-const-cast)
    std::array<std::uint64_t, kCells> offered_keys = {};
    const grid::ReplayLaunch launch = {.order = order, .thread_count = 0};
    grid::ApplyEveryThreadOfLaunch(kCells, launch, [&](std::size_t item) {
      const std::uint64_t key =
          ApplyJointStageAt(state, JointStage::kMovePressure, args, static_cast<std::uint32_t>(item));
      offered_keys[item] = key;
      control.status.failure_key = std::min(control.status.failure_key, key);
      return true;
    });
    ASSERT_NE(control.status.failure_key, kNoFailureKey);
    EXPECT_EQ(control.status.failure_key, offered_keys[1]);
    EXPECT_NE(offered_keys[3], kNoFailureKey);
    EXPECT_EQ(offered_keys[0], kNoFailureKey);
    const ViscosityFailure found = FindJointFailureOfKey(state, direction.data(), control.status.failure_key);
    EXPECT_EQ(found.error, ViscosityError::kNotFinite);
    EXPECT_EQ(found.cell_index.value, 1U);
    EXPECT_EQ(found.face_piece_index.value, grid::kNoIndex);
    // The CPU's ApplyPressureCorrection reports the moved value it computed: 2 - 10 x 1e308 = -infinity.
    const double cpu_moved_pressure = start_pressure[1] - (control.pressure_step * direction[1]);
    EXPECT_EQ(std::bit_cast<std::uint64_t>(found.magnitude), std::bit_cast<std::uint64_t>(cpu_moved_pressure));
    // The cells that did not overflow were moved by the step; the others keep their pressure.
    EXPECT_EQ(pressure[0], 1.0 - 10.0);
    EXPECT_EQ(pressure[1], start_pressure[1]);
  }
}

// The joint steps' passes come after every pass of the operator and of the inner solve, so a key of an inner step is
// never read as a joint step's.
static_assert(kPassJointDirection > kPassSolveTrueErrorSolid, "the joint passes follow the inner solve's");
static_assert(kPassJointBlobMove > kPassJointMove && kPassJointBlobDirection > kPassJointMove, "blobs follow cells");

// The failures of the blob steps, with the keys the steps offer and the failure FindJointFailureOfKey finds again, as
// the CPU's ApplyDirection and ApplyPressureCorrection report a blob: no cell place, no face piece. Blob 1 has a
// diagonal of 0 over a volume error that is not 0, blob 2 a volume error that is NaN; and a move that overflows at
// blob 1.
TEST(SolveViscosityAndPressureStepsInEveryThreadOrder, BlobStepFailures_AreFoundAgainFromTheSmallestKey) {
  constexpr std::size_t kBlobs = 4;
  constexpr double kHuge = 1.0e308;
  const std::array<double, kBlobs> volume_error = {0.5, 0.25, std::numeric_limits<double>::quiet_NaN(), 0.0};
  const std::array<double, kBlobs> diagonal = {2.0, 0.0, 4.0, 0.0};
  for (const grid::LaunchOrder order : grid::kLaunchOrders) {
    std::array<double, kBlobs> direction = {};
    std::array<double, kBlobs> state_direction = {};
    std::array<double, kBlobs> pressure = {1.0, 2.0, 3.0, 4.0};
    const std::array<double, kBlobs> move_direction = {1.0, kHuge, 1.0, kHuge};
    InnerSolveControl control;
    control.pressure_step = 10.0;
    JointState state;
    state.inner.control = &control;
    state.blob_count = kBlobs;
    state.blob_volume_error = volume_error.data();
    state.blob_diagonal = diagonal.data();
    state.blob_direction = state_direction.data();
    state.blob_pressure = pressure.data();
    JointStageArgs args;
    args.output = direction.data();
    std::array<std::uint64_t, kBlobs> offered_keys = {};
    const grid::ReplayLaunch launch = {.order = order, .thread_count = 0};
    grid::ApplyEveryThreadOfLaunch(kBlobs, launch, [&](std::size_t item) {
      offered_keys[item] = ApplyJointStageAt(state, JointStage::kBlobDirection, args, static_cast<std::uint32_t>(item));
      control.status.failure_key = std::min(control.status.failure_key, offered_keys[item]);
      return true;
    });
    ASSERT_NE(control.status.failure_key, kNoFailureKey);
    const ViscosityFailure first =
        FindJointFailureOfKey(state, direction.data(), control.status.failure_key, direction.data());
    EXPECT_EQ(first.error, ViscosityError::kPressureSolveDidNotConverge);
    EXPECT_EQ(first.cell_index.value, grid::kNoIndex);
    EXPECT_EQ(first.face_piece_index.value, grid::kNoIndex);
    EXPECT_EQ(first.magnitude, 0.25);
    ASSERT_NE(offered_keys[2], kNoFailureKey);
    const ViscosityFailure not_finite =
        FindJointFailureOfKey(state, direction.data(), offered_keys[2], direction.data());
    EXPECT_EQ(not_finite.error, ViscosityError::kNotFinite);
    EXPECT_EQ(not_finite.cell_index.value, grid::kNoIndex);
    EXPECT_TRUE(std::isnan(not_finite.magnitude));
    EXPECT_EQ(direction[0], 0.25);
    // The move: blobs 1 and 3 overflow, blob 1 is the failure, and a blob that does not overflow is moved.
    control = InnerSolveControl{};
    control.pressure_step = 10.0;
    args.output = const_cast<double*>(move_direction.data());  // NOLINT(cppcoreguidelines-pro-type-const-cast)
    std::array<std::uint64_t, kBlobs> move_keys = {};
    grid::ApplyEveryThreadOfLaunch(kBlobs, launch, [&](std::size_t item) {
      move_keys[item] = ApplyJointStageAt(state, JointStage::kMoveBlobPressure, args, static_cast<std::uint32_t>(item));
      control.status.failure_key = std::min(control.status.failure_key, move_keys[item]);
      return true;
    });
    EXPECT_EQ(control.status.failure_key, move_keys[1]);
    const ViscosityFailure moved =
        FindJointFailureOfKey(state, direction.data(), control.status.failure_key, move_direction.data());
    EXPECT_EQ(moved.error, ViscosityError::kNotFinite);
    EXPECT_EQ(moved.cell_index.value, grid::kNoIndex);
    EXPECT_EQ(moved.magnitude, 2.0 - (10.0 * kHuge));
    EXPECT_EQ(pressure[0], 1.0 - 10.0);
    EXPECT_EQ(pressure[1], 2.0);
  }
}

// The failure of the norm step: a response of norm 0 or a norm that is not finite is kPressureSolveDidNotConverge with
// the norm as its magnitude, written by the step itself (the CPU's ApplyOrthonormalPair gives the same error and
// magnitude, with no cell). The partials of the dot are those of kCellDotBlocks over a response of zeros, and over a
// response that holds a NaN; the step reads them in every launch order the same. The kept norm stays unset.
TEST(SolveViscosityAndPressureStepsInEveryThreadOrder, NormStepFailure_IsTheCpuFailureOfAZeroOrNotFiniteNorm) {
  constexpr std::uint32_t kBlocks = 2;
  constexpr std::size_t kCells = kBlocks * static_cast<std::size_t>(grid::kCellPlacesPerBlock);
  for (const grid::LaunchOrder order : grid::kLaunchOrders) {
    for (const double bad_entry : {0.0, std::numeric_limits<double>::quiet_NaN()}) {
      std::array<double, kBlocks> partials = {};
      std::vector<double> response(kCells, 0.0);
      response[kCells - 1] = bad_entry;
      InnerSolveControl control;
      JointState state;
      state.inner.control = &control;
      state.inner.partials = partials.data();
      state.inner.block_count = kBlocks;
      state.cell_place_count = kCells;
      JointStageArgs dot_args;
      dot_args.first = response.data();
      dot_args.second = response.data();
      const grid::ReplayLaunch launch = {.order = order, .thread_count = 0};
      grid::ApplyEveryThreadOfLaunch(kBlocks, launch, [&](std::size_t item) {
        static_cast<void>(
            ApplyJointStageAt(state, JointStage::kCellDotBlocks, dot_args, static_cast<std::uint32_t>(item))
        );
        return true;
      });
      const JointStageArgs no_args;
      static_cast<void>(ApplyJointStageAt(state, JointStage::kNormOfResponse, no_args, 0));
      EXPECT_EQ(control.is_failed, 1U);
      EXPECT_EQ(control.status.failure.error, ViscosityError::kPressureSolveDidNotConverge);
      EXPECT_EQ(control.status.failure.cell_index.value, grid::kNoIndex);
      EXPECT_EQ(control.status.failure.face_piece_index.value, grid::kNoIndex);
      const double cpu_norm = std::sqrt(
          ComputeCellDotOfBlock(response.data(), response.data(), 0)
          + ComputeCellDotOfBlock(response.data(), response.data(), 1)
      );
      if (std::isnan(bad_entry)) {
        EXPECT_TRUE(std::isnan(control.status.failure.magnitude));
      } else {
        EXPECT_EQ(
            std::bit_cast<std::uint64_t>(control.status.failure.magnitude),
            std::bit_cast<std::uint64_t>(cpu_norm)
        );
      }
      EXPECT_EQ(control.norm, 0.0);
    }
  }
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::viscosity
