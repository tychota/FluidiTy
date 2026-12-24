#include "fluidity/viscosity/solve_viscosity_and_pressure.h"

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
#include <memory>
#include <span>
#include <utility>
#include <vector>

#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/pressure/flow_imbalance.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_solve.h"
#include "fluidity/viscosity/rate_points.h"
#include "fluidity/viscosity/testing/rate_point_fixture.h"
#include "fluidity/viscosity/testing/viscosity_scenes.h"
#include "fluidity/viscosity/velocity_solve.h"
#include "fluidity/viscosity/viscosity_buffers.h"
#include "fluidity/viscosity/viscosity_error.h"

namespace fluidity::viscosity {
namespace {

// NOLINTBEGIN(readability-function-cognitive-complexity): a test expands one branch for each EXPECT_ macro.

using testing::BuildRatePointFixture;
using testing::HeldSolvedArrays;
using testing::RatePointFixture;

constexpr double kSentinel = 7.0;  // What the arrays hold before a call: no solve writes it.
constexpr std::uint64_t kStaleMark = 99;  // A mark left by an earlier call.
const ViscositySettings kDefaultSettings;

// A scene and the arrays of a joint solve on it. Held by a unique_ptr: the arrays point into it.
struct JointRun {
  std::unique_ptr<RatePointFixture> fixture;
  std::unique_ptr<HeldSolvedArrays> solved;
};

// Builds the run of a fixture. Null (with a test failure) when a piece does not build.
std::unique_ptr<JointRun> BuildRunOfFixture(std::unique_ptr<RatePointFixture> fixture) {
  if (fixture == nullptr) {
    ADD_FAILURE() << "the scene did not build";
    return nullptr;
  }
  auto run = std::make_unique<JointRun>();
  run->fixture = std::move(fixture);
  run->solved = testing::BuildHeldSolvedArrays(run->fixture->staggered_grid());
  if (run->solved == nullptr) {
    ADD_FAILURE() << "the solved arrays did not build";
    return nullptr;
  }
  return run;
}

// The channel of 2 x 2 x 4 cells between the fixed base and the plate that moves at 1 m/s, its two x ends given at
// u = z.
std::unique_ptr<JointRun> BuildChannelRun() {
  return BuildRunOfFixture(BuildRatePointFixture(
      testing::ShearChannelSettings{
          .n = 4,
          .top_speed = 1.0,
          .profile = [](double height) {
            return height;
          },
      }
  ));
}

// A closed box of 4 x 4 x 4 cells of liquid at rest.
std::unique_ptr<JointRun> BuildClosedBoxRun() {
  return BuildRunOfFixture(BuildRatePointFixture(testing::ClosedBoxSettings{.n = 4}));
}

// Gives every value of the output arrays the sentinel and the mark a stale value, so a call that writes, or does not
// write, shows.
void ApplySentinels(JointRun& run) {
  grid::CellValues<double>& pressure = *run.solved->arrays.pressure;
  grid::FaceValues<double>& velocity = *run.solved->arrays.velocity_after_pressure;
  for (std::size_t place = 0; place < std::size_t{pressure.block_count()} * grid::kCellPlacesPerBlock; ++place) {
    pressure.data()[place] = kSentinel;
  }
  for (std::size_t place = 0; place < std::size_t{velocity.block_count()} * grid::kFacePlacesPerBlock; ++place) {
    velocity.data()[place] = kSentinel;
  }
  run.solved->arrays.step_try = kStaleMark;
}

// Whether every value of the output arrays is still the sentinel.
bool IsEveryOutputTheSentinel(const JointRun& run) {
  const grid::CellValues<double>& pressure = *run.solved->arrays.pressure;
  const grid::FaceValues<double>& velocity = *run.solved->arrays.velocity_after_pressure;
  for (std::size_t place = 0; place < std::size_t{pressure.block_count()} * grid::kCellPlacesPerBlock; ++place) {
    if (pressure.data()[place] != kSentinel) {
      return false;
    }
  }
  for (std::size_t place = 0; place < std::size_t{velocity.block_count()} * grid::kFacePlacesPerBlock; ++place) {
    if (velocity.data()[place] != kSentinel) {
      return false;
    }
  }
  return true;
}

// One joint solve of the run's scene with `settings`.
std::expected<ViscosityResult, ViscosityFailure> SolveRun(JointRun& run, const ViscositySettings& settings) {
  return SolveViscosityAndPressure(
      run.fixture->ToViscosityInputs(),
      settings,
      nullptr,
      run.fixture->buffers(),
      run.solved->arrays
  );
}

// The number of face places of the grid of `fixture`.
std::size_t ComputeFacePlaceCount(const RatePointFixture& fixture) {
  return std::size_t{fixture.staggered_grid().counts().cell_blocks} * grid::kFacePlacesPerBlock;
}

// Sets the velocity before pressure of every solved face of the run's scene to a fixed pseudo-random value of at most
// 0.005 m/s in magnitude, and rebuilds the equations: a velocity that has flow imbalance in most cells.
bool ApplyDivergentVelocity(JointRun& run) {
  RatePointFixture& fixture = *run.fixture;
  for (std::size_t place = 0; place < ComputeFacePlaceCount(fixture); ++place) {
    if (fixture.face_inertia_data()[place] > 0.0) {
      const auto hash = static_cast<std::uint32_t>((place + 1) * 2654435761U);
      fixture.velocity_before_pressure().data()[place] = ((static_cast<double>(hash % 1000U) / 1000.0) - 0.5) * 0.01;
    }
  }
  return testing::ApplyStepStart(fixture, nullptr).has_value();
}

TEST(SolveViscosityAndPressure, WritesSolvedArraysAndMark) {
  const std::unique_ptr<JointRun> run = BuildChannelRun();
  ASSERT_NE(run, nullptr);
  ApplySentinels(*run);
  const std::expected<ViscosityResult, ViscosityFailure> result = SolveRun(*run, kDefaultSettings);
  ASSERT_TRUE(result.has_value()) << "error " << static_cast<int>(result.error().error);
  const pressure::SolvedArrays& outputs = run->solved->arrays;
  const pressure::PressureEquations& equations = run->fixture->scene->equations;
  EXPECT_NE(equations.step_try, 0U);
  EXPECT_EQ(outputs.step_try, equations.step_try);
  // Every place of both arrays was written, and the velocity after pressure is the velocity before pressure at every
  // face that is no connection (the given faces among them).
  const std::size_t cell_place_count = std::size_t{outputs.pressure->block_count()} * grid::kCellPlacesPerBlock;
  for (std::size_t place = 0; place < cell_place_count; ++place) {
    EXPECT_NE(outputs.pressure->data()[place], kSentinel) << "cell place " << place;
    EXPECT_TRUE(std::isfinite(outputs.pressure->data()[place])) << "cell place " << place;
  }
  std::size_t given_count = 0;
  for (std::size_t place = 0; place < ComputeFacePlaceCount(*run->fixture); ++place) {
    const double velocity = outputs.velocity_after_pressure->data()[place];
    ASSERT_NE(velocity, kSentinel) << "face place " << place;
    if (run->fixture->face_inertia_data()[place] == 0.0) {
      EXPECT_EQ(
          std::bit_cast<std::uint64_t>(velocity),
          std::bit_cast<std::uint64_t>(run->fixture->velocity_before_pressure().data()[place])
      ) << "face place "
        << place;
      ++given_count;
    }
  }
  EXPECT_GT(given_count, 0U);
  // The result is what pressure's own check accepts, on the outputs themselves.
  const std::expected<pressure::FlowImbalanceReport, pressure::PressureFailure> checked = pressure::CheckFlowImbalance(
      equations,
      *outputs.pressure,
      *outputs.velocity_after_pressure,
      kDefaultSettings.pressure_acceptance,
      run->fixture->pressure_buffers()
  );
  EXPECT_TRUE(checked.has_value());
  EXPECT_EQ(result->flow_imbalance.max_volume_error_rate, checked.has_value() ? checked->max_volume_error_rate : -1.0);
  EXPECT_GE(result->velocity_solve_count, 1);
  EXPECT_GE(result->velocity_iteration_count, 1);
  EXPECT_GT(result->power_lost_to_viscosity, 0.0);
  EXPECT_LE(result->largest_momentum_error, 1.0);
  std::cout << "channel n 4, one step: " << result->pressure_iteration_count << " outer, "
            << result->velocity_solve_count << " inner solves, " << result->velocity_iteration_count
            << " inner iterations\n";
}

TEST(SolveViscosityAndPressure, EquationsOfARebuiltPressureBuffers_AreWrongStageOrder) {
  const std::unique_ptr<JointRun> run = BuildChannelRun();
  ASSERT_NE(run, nullptr);
  // The equations as they were built; the buffers then build again, so these are the build of an earlier call.
  const pressure::PressureEquations stale_equations = run->fixture->scene->equations;
  ASSERT_TRUE(testing::ApplyStepStart(*run->fixture, nullptr).has_value());
  ViscosityInputs inputs = run->fixture->ToViscosityInputs();
  inputs.pressure_equations = &stale_equations;
  ApplySentinels(*run);
  const std::expected<ViscosityResult, ViscosityFailure> result =
      SolveViscosityAndPressure(inputs, kDefaultSettings, nullptr, run->fixture->buffers(), run->solved->arrays);
  ASSERT_FALSE(result.has_value());
  EXPECT_EQ(result.error().error, ViscosityError::kWrongStageOrder);
  EXPECT_EQ(run->solved->arrays.step_try, 0U);
  EXPECT_TRUE(IsEveryOutputTheSentinel(*run));
}

TEST(SolveViscosityAndPressure, BlockingFacesSpanWrongSize_IsBadInput) {
  const std::unique_ptr<JointRun> run = BuildChannelRun();
  ASSERT_NE(run, nullptr);
  ASSERT_EQ(run->fixture->scene->equations.blocking_material_face_count, 0U);
  const std::array<pressure::BlockingMaterialFace, 1> one_face{};
  ViscosityInputs inputs = run->fixture->ToViscosityInputs();
  inputs.blocking_material_faces = std::span<const pressure::BlockingMaterialFace>(one_face);
  ApplySentinels(*run);
  const std::expected<ViscosityResult, ViscosityFailure> result =
      SolveViscosityAndPressure(inputs, kDefaultSettings, nullptr, run->fixture->buffers(), run->solved->arrays);
  ASSERT_FALSE(result.has_value());
  EXPECT_EQ(result.error().error, ViscosityError::kBadInput);
  EXPECT_EQ(run->solved->arrays.step_try, 0U);
  EXPECT_TRUE(IsEveryOutputTheSentinel(*run));
}

TEST(SolveViscosityAndPressure, EquationsThatDisagreeWithTheRecords_AreBadInput) {
  const std::unique_ptr<JointRun> run = BuildChannelRun();
  ASSERT_NE(run, nullptr);
  // Copies of the channel's equations that hold one coupled term the channel's inputs do not hold: a blocking-material
  // face with no entry in the blocking faces' span, a free solid push for a solid the rate points do not have, the
  // motion of a free solid before pressure that is not six numbers for each of their free solids. (The scenes with
  // such terms in the inputs are in solve_viscosity_and_pressure.solids.test.cc.)
  const std::array<pressure::FreeSolidPush, 1> one_push{};
  const std::array<double, 1> one_motion{};
  pressure::PressureEquations with_blocking_face = run->fixture->scene->equations;
  with_blocking_face.blocking_material_face_count = 1;
  pressure::PressureEquations with_push = run->fixture->scene->equations;
  with_push.free_solid_pushes = std::span<const pressure::FreeSolidPush>(one_push);
  pressure::PressureEquations with_motion = run->fixture->scene->equations;
  with_motion.free_solid_motion_before_pressure = std::span<const double>(one_motion);
  for (const pressure::PressureEquations* equations : {&with_blocking_face, &with_push, &with_motion}) {
    ViscosityInputs inputs = run->fixture->ToViscosityInputs();
    inputs.pressure_equations = equations;
    ApplySentinels(*run);
    const std::expected<ViscosityResult, ViscosityFailure> result =
        SolveViscosityAndPressure(inputs, kDefaultSettings, nullptr, run->fixture->buffers(), run->solved->arrays);
    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(result.error().error, ViscosityError::kBadInput);
    EXPECT_EQ(run->solved->arrays.step_try, 0U);
    EXPECT_TRUE(IsEveryOutputTheSentinel(*run));
  }
}

TEST(SolveViscosityAndPressure, FaceInertiaInTheInputs_IsBadInput) {
  const std::unique_ptr<JointRun> run = BuildChannelRun();
  ASSERT_NE(run, nullptr);
  ViscosityInputs inputs = run->fixture->ToViscosityInputs();
  inputs.rate_point_inputs.face_inertia = run->fixture->face_inertia_values();
  const std::expected<ViscosityResult, ViscosityFailure> result =
      SolveViscosityAndPressure(inputs, kDefaultSettings, nullptr, run->fixture->buffers(), run->solved->arrays);
  ASSERT_FALSE(result.has_value());
  EXPECT_EQ(result.error().error, ViscosityError::kBadInput);
}

TEST(SolveViscosityAndPressure, BuffersFaceInertia_IsTheOneTheRatePointsAreBuiltWith) {
  const std::unique_ptr<JointRun> run = BuildChannelRun();
  ASSERT_NE(run, nullptr);
  ASSERT_TRUE(SolveRun(*run, kDefaultSettings).has_value());
  // The buffers' face inertia is pressure's, bit for bit, ...
  const std::size_t face_place_count = ComputeFacePlaceCount(*run->fixture);
  const ViscosityArrays& arrays = run->fixture->buffers().arrays();
  for (std::size_t place = 0; place < face_place_count; ++place) {
    ASSERT_EQ(
        std::bit_cast<std::uint64_t>(arrays.face_inertia.data()[place]),
        std::bit_cast<std::uint64_t>(run->fixture->face_inertia_data()[place])
    ) << "face place "
      << place;
  }
  // ... and the rate points the call built are the ones that BuildRatePoints builds from that array: the same
  // coefficients on the same faces. A call that built them with another inertia would have another set of given
  // faces, so other zero coefficients.
  const std::unique_ptr<RatePointFixture> twin = BuildRatePointFixture(
      testing::ShearChannelSettings{
          .n = 4,
          .top_speed = 1.0,
          .profile = [](double height) {
            return height;
          },
      }
  );
  ASSERT_NE(twin, nullptr);
  ASSERT_TRUE(BuildRatePoints(twin->inputs(), twin->buffers()).has_value());
  const RatePointsSnapshot built_by_the_solve = ReadRatePoints(run->fixture->buffers());
  const RatePointsSnapshot built_alone = ReadRatePoints(twin->buffers());
  ASSERT_EQ(built_by_the_solve.coefficients.size(), built_alone.coefficients.size());
  ASSERT_EQ(built_by_the_solve.point_uses.size(), built_alone.point_uses.size());
  std::size_t zero_count = 0;
  for (std::size_t entry = 0; entry < built_alone.coefficients.size(); ++entry) {
    EXPECT_EQ(
        built_by_the_solve.coefficients[entry].face_piece_index.value,
        built_alone.coefficients[entry].face_piece_index.value
    );
    EXPECT_EQ(
        std::bit_cast<std::uint64_t>(built_by_the_solve.coefficients[entry].coefficient),
        std::bit_cast<std::uint64_t>(built_alone.coefficients[entry].coefficient)
    ) << "coefficient "
      << entry;
    zero_count += built_alone.coefficients[entry].coefficient == 0.0 ? 1 : 0;
  }
  // The scene has given faces in stretch points, so the comparison above includes zero coefficients.
  EXPECT_GT(zero_count, 0U);
}

TEST(SolveViscosityAndPressure, SettingsOutOfRange_AreBadInput) {
  const std::unique_ptr<JointRun> run = BuildChannelRun();
  ASSERT_NE(run, nullptr);
  ViscositySettings no_outer_iteration;
  no_outer_iteration.max_pressure_iterations = 0;
  ViscositySettings no_kept_response;
  no_kept_response.kept_response_count = 0;
  ViscositySettings too_many_kept_responses;
  too_many_kept_responses.kept_response_count = kKeptDirectionCount + 1;
  for (const ViscositySettings& settings : {no_outer_iteration, no_kept_response, too_many_kept_responses}) {
    const std::expected<ViscosityResult, ViscosityFailure> result = SolveRun(*run, settings);
    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(result.error().error, ViscosityError::kBadInput);
  }
}

TEST(SolveViscosityAndPressure, OutputsOfAnotherGrid_AreWrongGridVersion) {
  const std::unique_ptr<JointRun> run = BuildChannelRun();
  ASSERT_NE(run, nullptr);
  const std::unique_ptr<JointRun> other =
      BuildRunOfFixture(BuildRatePointFixture(testing::ShearChannelSettings{.n = 8, .profile = nullptr}));
  ASSERT_NE(other, nullptr);
  const std::expected<ViscosityResult, ViscosityFailure> result = SolveViscosityAndPressure(
      run->fixture->ToViscosityInputs(),
      kDefaultSettings,
      nullptr,
      run->fixture->buffers(),
      other->solved->arrays
  );
  ASSERT_FALSE(result.has_value());
  EXPECT_EQ(result.error().error, ViscosityError::kWrongGridVersion);
}

TEST(SolveViscosityAndPressure, OutputThatIsAnInput_IsBadInput) {
  const std::unique_ptr<JointRun> run = BuildChannelRun();
  ASSERT_NE(run, nullptr);
  pressure::SolvedArrays outputs = run->solved->arrays;
  outputs.velocity_after_pressure = &run->fixture->velocity_before_pressure();
  const std::expected<ViscosityResult, ViscosityFailure> aliased_input = SolveViscosityAndPressure(
      run->fixture->ToViscosityInputs(),
      kDefaultSettings,
      nullptr,
      run->fixture->buffers(),
      outputs
  );
  ASSERT_FALSE(aliased_input.has_value());
  EXPECT_EQ(aliased_input.error().error, ViscosityError::kBadInput);
  outputs = run->solved->arrays;
  outputs.velocity_after_pressure = &run->fixture->buffers().arrays().candidate_velocity;
  const std::expected<ViscosityResult, ViscosityFailure> aliased_work_array = SolveViscosityAndPressure(
      run->fixture->ToViscosityInputs(),
      kDefaultSettings,
      nullptr,
      run->fixture->buffers(),
      outputs
  );
  ASSERT_FALSE(aliased_work_array.has_value());
  EXPECT_EQ(aliased_work_array.error().error, ViscosityError::kBadInput);
}

TEST(SolveViscosityAndPressure, EveryFailure_KeepsTheOutputBytesAndLeavesTheMarkAtZero) {
  const std::unique_ptr<JointRun> run = BuildClosedBoxRun();
  ASSERT_NE(run, nullptr);
  ASSERT_TRUE(ApplyDivergentVelocity(*run));
  // The cancel flag, read before the first inner solve.
  ApplySentinels(*run);
  const std::atomic<bool> cancel{true};
  const std::expected<ViscosityResult, ViscosityFailure> cancelled = SolveViscosityAndPressure(
      run->fixture->ToViscosityInputs(),
      kDefaultSettings,
      &cancel,
      run->fixture->buffers(),
      run->solved->arrays
  );
  ASSERT_FALSE(cancelled.has_value());
  EXPECT_EQ(cancelled.error().error, ViscosityError::kCancelled);
  EXPECT_EQ(run->solved->arrays.step_try, 0U);
  EXPECT_TRUE(IsEveryOutputTheSentinel(*run));
  // An inner solve that uses its iterations.
  ApplySentinels(*run);
  ViscositySettings one_inner_iteration;
  one_inner_iteration.velocity_solve.max_iterations = 1;
  const std::expected<ViscosityResult, ViscosityFailure> inner = SolveRun(*run, one_inner_iteration);
  ASSERT_FALSE(inner.has_value());
  EXPECT_EQ(inner.error().error, ViscosityError::kVelocitySolveDidNotConverge);
  EXPECT_EQ(run->solved->arrays.step_try, 0U);
  EXPECT_TRUE(IsEveryOutputTheSentinel(*run));
  // An outer loop that is not accepted after one iteration.
  ApplySentinels(*run);
  ViscositySettings one_outer_iteration;
  one_outer_iteration.max_pressure_iterations = 1;
  const std::expected<ViscosityResult, ViscosityFailure> outer = SolveRun(*run, one_outer_iteration);
  ASSERT_FALSE(outer.has_value());
  EXPECT_EQ(outer.error().error, ViscosityError::kPressureSolveDidNotConverge);
  EXPECT_GT(outer.error().magnitude, outer.error().limit);
  EXPECT_EQ(run->solved->arrays.step_try, 0U);
  EXPECT_TRUE(IsEveryOutputTheSentinel(*run));
}

TEST(SolveViscosityAndPressure, LiquidAtRest_AcceptsTheStartPressureInZeroOuterIterations) {
  const std::unique_ptr<JointRun> run = BuildClosedBoxRun();
  ASSERT_NE(run, nullptr);
  ApplySentinels(*run);
  const std::expected<ViscosityResult, ViscosityFailure> result = SolveRun(*run, kDefaultSettings);
  ASSERT_TRUE(result.has_value());
  EXPECT_EQ(result->pressure_iteration_count, 0);
  EXPECT_EQ(result->velocity_solve_count, 1);
  EXPECT_EQ(result->velocity_iteration_count, 0);
  EXPECT_EQ(result->power_lost_to_viscosity, 0.0);
  EXPECT_EQ(result->flow_imbalance.max_volume_error_rate, 0.0);
  for (std::size_t place = 0; place < ComputeFacePlaceCount(*run->fixture); ++place) {
    EXPECT_EQ(run->solved->arrays.velocity_after_pressure->data()[place], 0.0) << "face place " << place;
  }
  for (std::size_t place = 0;
       place < std::size_t{run->solved->arrays.pressure->block_count()} * grid::kCellPlacesPerBlock;
       ++place) {
    EXPECT_EQ(run->solved->arrays.pressure->data()[place], 0.0) << "cell place " << place;
  }
}

TEST(SolveViscosityAndPressure, DivergentVelocityBeforePressure_NeedsOuterIterationsAndIsAccepted) {
  const std::unique_ptr<JointRun> run = BuildClosedBoxRun();
  ASSERT_NE(run, nullptr);
  ASSERT_TRUE(ApplyDivergentVelocity(*run));
  const std::expected<ViscosityResult, ViscosityFailure> result = SolveRun(*run, kDefaultSettings);
  ASSERT_TRUE(result.has_value()) << "error " << static_cast<int>(result.error().error);
  std::cout << "closed box n 4, divergent velocity: " << result->pressure_iteration_count << " outer, "
            << result->velocity_solve_count << " inner solves, " << result->velocity_iteration_count
            << " inner iterations\n";
  EXPECT_GT(result->pressure_iteration_count, 0);
  EXPECT_LT(result->pressure_iteration_count, kDefaultSettings.max_pressure_iterations);
  // One inner solve for each candidate and one for each direction.
  EXPECT_EQ(result->velocity_solve_count, 1 + (2 * result->pressure_iteration_count));
  const pressure::SolvedArrays& outputs = run->solved->arrays;
  const std::expected<pressure::FlowImbalanceReport, pressure::PressureFailure> checked = pressure::CheckFlowImbalance(
      run->fixture->scene->equations,
      *outputs.pressure,
      *outputs.velocity_after_pressure,
      kDefaultSettings.pressure_acceptance,
      run->fixture->pressure_buffers()
  );
  EXPECT_TRUE(checked.has_value());
  // The pressure of a sealed liquid has the mean of the carried pressure, 0 (ApplyPressureOffset).
  double weighted_sum = 0.0;
  double volume_sum = 0.0;
  double largest_pressure = 0.0;
  for (std::size_t place = 0; place < std::size_t{outputs.pressure->block_count()} * grid::kCellPlacesPerBlock;
       ++place) {
    const double filled_volume = run->fixture->geometry.cells->data()[place].filled_volume;
    weighted_sum += filled_volume * outputs.pressure->data()[place];
    volume_sum += filled_volume;
    largest_pressure = std::max(largest_pressure, std::abs(outputs.pressure->data()[place]));
  }
  EXPECT_GT(largest_pressure, 0.0);
  EXPECT_LE(std::abs(weighted_sum / volume_sum), 1e-9 * largest_pressure);
}

TEST(SolveViscosityAndPressure, MarkIsZeroUntilTheLastArrayIsWritten) {
  const std::unique_ptr<JointRun> run = BuildChannelRun();
  ASSERT_NE(run, nullptr);
  ApplySentinels(*run);
  std::vector<int> written_arrays;
  std::vector<std::uint64_t> marks_seen;
  const OnOutputArrayWritten on_output_array_written = [&](int array_number) {
    written_arrays.push_back(array_number);
    marks_seen.push_back(run->solved->arrays.step_try);
  };
  const ViscousCouplingArrays no_coupled_terms;
  const std::expected<ViscosityResult, ViscosityFailure> result = SolveViscosityAndPressureReportingWrites(
      run->fixture->ToViscosityInputs(),
      kDefaultSettings,
      nullptr,
      run->fixture->buffers(),
      run->solved->arrays,
      no_coupled_terms,
      on_output_array_written
  );
  ASSERT_TRUE(result.has_value());
  // The pressure, then the velocity after pressure; the mark is 0 after each of them, set only after the last.
  ASSERT_EQ(written_arrays.size(), 2U);
  EXPECT_EQ(written_arrays[0], 1);
  EXPECT_EQ(written_arrays[1], 2);
  EXPECT_EQ(marks_seen[0], 0U);
  EXPECT_EQ(marks_seen[1], 0U);
  EXPECT_EQ(run->solved->arrays.step_try, run->fixture->scene->equations.step_try);
}

TEST(SolveViscosityAndPressure, TwoCallsOnEqualInputs_GiveEqualBits) {
  const std::unique_ptr<JointRun> first = BuildChannelRun();
  const std::unique_ptr<JointRun> second = BuildChannelRun();
  ASSERT_NE(first, nullptr);
  ASSERT_NE(second, nullptr);
  const std::expected<ViscosityResult, ViscosityFailure> first_result = SolveRun(*first, kDefaultSettings);
  const std::expected<ViscosityResult, ViscosityFailure> again_result = SolveRun(*first, kDefaultSettings);
  const std::expected<ViscosityResult, ViscosityFailure> second_result = SolveRun(*second, kDefaultSettings);
  ASSERT_TRUE(first_result.has_value() && again_result.has_value() && second_result.has_value());
  EXPECT_EQ(first_result->velocity_iteration_count, again_result->velocity_iteration_count);
  EXPECT_EQ(first_result->velocity_iteration_count, second_result->velocity_iteration_count);
  for (std::size_t place = 0; place < ComputeFacePlaceCount(*first->fixture); ++place) {
    const auto bits = std::bit_cast<std::uint64_t>(first->solved->arrays.velocity_after_pressure->data()[place]);
    ASSERT_EQ(bits, std::bit_cast<std::uint64_t>(second->solved->arrays.velocity_after_pressure->data()[place]));
  }
  for (std::size_t place = 0;
       place < std::size_t{first->solved->arrays.pressure->block_count()} * grid::kCellPlacesPerBlock;
       ++place) {
    const auto bits = std::bit_cast<std::uint64_t>(first->solved->arrays.pressure->data()[place]);
    ASSERT_EQ(bits, std::bit_cast<std::uint64_t>(second->solved->arrays.pressure->data()[place]));
  }
}

// A sealed liquid has a leftover rate when its given flows do not add up to 0. Here the closed box's corner cell holds
// half a cell of liquid and gains an added volume rate of 0.9 of the blob's limit (max_volume_error_rate x the blob's
// filled volume), which the build accepts. No pressure changes the sum of a sealed blob's volume errors, which is that
// rate. SolvePressure takes each cell's share of it by filled volume out of the error it works on, so each cell ends
// at 0.9 of its limit, and so does the joint loop: both are accepted. A joint loop that worked on the raw error would
// spread the rate evenly over the 64 cells: 0.9 x 63.5 / 64 of a full cell's limit in each, 1.79 times the half
// cell's.
TEST(SolveViscosityAndPressure, SealedBlobWithALeftoverRate_IsAcceptedAsBySolvePressure) {
  const std::unique_ptr<JointRun> run = BuildClosedBoxRun();
  ASSERT_NE(run, nullptr);
  // The blob's first cell, the smallest cell place: the corner cell of the box.
  const std::uint32_t corner_place = run->fixture->scene->equations.blobs[0].first_cell_index.value;
  pressure::ToPressureArrays(run->fixture->pressure_buffers()).cell_geometry.data()[corner_place].filled_volume *= 0.5;
  ASSERT_TRUE(testing::ApplyStepStart(*run->fixture, nullptr).has_value());
  const pressure::SolveSettings pressure_settings;
  constexpr double kLeftoverOfTheLimit = 0.9;
  const double blob_volume = run->fixture->scene->equations.blobs[0].filled_volume;
  const double leftover_rate = kLeftoverOfTheLimit * pressure_settings.max_volume_error_rate * blob_volume;
  run->fixture->scene->pressure_scene->arrays.added_volume_rate.data()[corner_place] = leftover_rate;
  ASSERT_TRUE(testing::ApplyStepStart(*run->fixture, nullptr).has_value());
  const pressure::PressureEquations& equations = run->fixture->scene->equations;
  ASSERT_EQ(equations.blobs.size(), 1U);
  ASSERT_EQ(equations.blobs[0].blob_class, pressure::BlobClass::kSealed);
  EXPECT_NEAR(equations.blobs[0].incompatible_volume_rate, leftover_rate, 1e-9 * leftover_rate);

  const std::expected<pressure::SolveResult, pressure::PressureFailure> solved_pressure = pressure::SolvePressure(
      equations,
      pressure_settings,
      nullptr,
      run->solved->arrays,
      run->fixture->pressure_buffers()
  );
  ASSERT_TRUE(solved_pressure.has_value()) << "pressure error " << static_cast<int>(solved_pressure.error().error);
  const std::expected<ViscosityResult, ViscosityFailure> result = SolveRun(*run, kDefaultSettings);
  ASSERT_TRUE(result.has_value()) << "error " << static_cast<int>(result.error().error) << " magnitude "
                                  << result.error().magnitude << " limit " << result.error().limit;
  std::cout << "closed box n 4, leftover rate " << leftover_rate << " m3/s: SolvePressure "
            << solved_pressure->iteration_count << " iterations; joint " << result->pressure_iteration_count
            << " outer, " << result->velocity_solve_count << " inner solves\n";
  EXPECT_LE(result->flow_imbalance.max_volume_error_rate, pressure_settings.max_volume_error_rate);
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::viscosity
