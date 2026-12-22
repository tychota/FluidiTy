#include "fluidity/viscosity/velocity_solve.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <numbers>
#include <random>
#include <vector>

#include "fluidity/base/axis.h"
#include "fluidity/base/buffer.h"
#include "fluidity/base/run_on.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/pressure/testing/held_values.h"
#include "fluidity/pressure/testing/pressure_scenes.h"
#include "fluidity/viscosity/deformation_rate.h"
#include "fluidity/viscosity/testing/rate_point_fixture.h"
#include "fluidity/viscosity/testing/viscosity_scenes.h"
#include "fluidity/viscosity/velocity_solve_steps.h"
#include "fluidity/viscosity/viscosity_buffers.h"
#include "fluidity/viscosity/viscosity_error.h"
#include "fluidity/viscosity/viscosity_passes.h"

namespace fluidity::viscosity {
namespace {

// NOLINTBEGIN(readability-function-cognitive-complexity): a test expands one branch for each EXPECT_ macro.

using testing::BuildRatePointFixture;
using testing::RatePointFixture;

constexpr double kPi = std::numbers::pi;
constexpr double kDensity = 1000.0;  // kg/m3, the liquid of the scenes.
constexpr double kViscosity = 1.0;  // Pa s, the liquid of the scenes.
constexpr int kCellsAcrossHeight = 16;  // The shear wave's channel: 16 cells of 1/16 m across the height.
const VelocitySolveSettings kDefaultSettings;  // 256 iterations, tolerance 1e-10.

// The number of face places of the grid of `fixture`.
std::size_t ComputeFacePlaceCount(const RatePointFixture& fixture) {
  return std::size_t{fixture.staggered_grid().counts().cell_blocks} * grid::kFacePlacesPerBlock;
}

// Builds the rate points of `fixture` and its work arrays (testing::ApplyRatePointsAndWorkArrays), as the joint solve
// will. Fails the test when a piece fails.
bool ApplyRatePointsOrFailTheTest(RatePointFixture& fixture) {
  const std::expected<void, ViscosityFailure> applied = testing::ApplyRatePointsAndWorkArrays(fixture);
  if (!applied.has_value()) {
    ADD_FAILURE() << "the rate points or the work arrays did not build, error "
                  << static_cast<int>(applied.error().error);
    return false;
  }
  return true;
}

// A face array bound to the grid of `fixture`, every place `fill`.
std::unique_ptr<pressure::HeldFaceValues<double>> BuildFaceArray(const RatePointFixture& fixture, double fill) {
  return pressure::BuildHeldFaceValuesOnHeap<double>(fixture.staggered_grid(), fill);
}

// The height (m) of the centre of face place `place`, and the axis of the face.
struct FaceHeight {
  double height = 0.0;
  Axis axis = Axis::kX;
};
FaceHeight FindFaceHeight(const grid::GridTables& tables, std::size_t place) {
  const grid::FacePlaceIndex face{.value = static_cast<std::uint32_t>(place)};
  return {.height = grid::ComputeFacePosition(tables, face).z, .axis = grid::ToAxis(face)};
}

// A shear wave in the channel of 16 cells across the height, as one joint solve step sees it: the rate points, the
// face inertia, the momentum of the wave u0 = sin(pi z) (at the x faces at the cell centres' heights), and the
// velocity the solve must find. Held by a unique_ptr: the arrays point into the fixture.
struct ShearWave {
  std::unique_ptr<RatePointFixture> fixture;
  std::unique_ptr<pressure::HeldFaceValues<double>> momentum;
  std::unique_ptr<pressure::HeldFaceValues<double>> velocity;
  std::vector<double> expected_velocity;  // m/s: sin(pi z) / (1 + dt nu k_h^2) at a solved x face, 0 at the others.
  std::vector<bool> is_solved;  // By face place: a face piece with face inertia above 0.
  double decay_factor = 0.0;  // 1 / (1 + dt nu k_h^2).
};

// The decay factor of the wave sin(pi z) over a step `dt`: 1 / (1 + dt nu k_h^2), with k_h^2 = (2 - 2 cos(pi h)) / h^2
// the second difference of the wave on cells of height h = 1 / `cells_across_height`. The wave is odd about both walls
// at the cell centres, so rule (a) of the rate points at w/2 acts as the odd mirror and the factor is exact.
// NOLINTNEXTLINE(bugprone-easily-swappable-parameters): the cell count and the step duration are named at the calls.
double ComputeDecayFactor(int cells_across_height, double dt) {
  const double cell_height = 1.0 / cells_across_height;
  const double second_difference_factor = (2.0 - (2.0 * std::cos(kPi * cell_height))) / (cell_height * cell_height);
  return 1.0 / (1.0 + (dt * (kViscosity / kDensity) * second_difference_factor));
}

// The momentum of the wave at every solved face: face inertia x u0 at an x face, less the stored coefficient x the
// scaled rate_from_solids of every rate point that reads the face (base momentum, step 7 of the joint solve).
void ApplyShearWaveMomentum(ShearWave& wave) {
  RatePointFixture& fixture = *wave.fixture;
  ViscosityBuffers& buffers = fixture.buffers();
  ViscosityArrays& arrays = buffers.arrays();
  const grid::GridTables tables = fixture.staggered_grid().tables(RunOn::kCpu);
  const double step_duration = buffers.rate_point_step_duration();
  for (std::size_t place = 0; place < ComputeFacePlaceCount(fixture); ++place) {
    wave.is_solved[place] = arrays.face_inertia.data()[place] > 0.0;
    if (!wave.is_solved[place]) {
      continue;
    }
    const FaceHeight face = FindFaceHeight(tables, place);
    const double wave_velocity = face.axis == Axis::kX ? std::sin(kPi * face.height) : 0.0;
    double momentum = arrays.face_inertia.data()[place] * wave_velocity;
    const std::uint32_t first_use = arrays.first_use_of_face.data()[place];
    const std::uint32_t end_use = arrays.first_use_of_face.data()[place + 1];
    for (std::uint32_t use = first_use; use < end_use; ++use) {
      const RatePointUse& point_use = arrays.point_uses.data()[use];
      const DeformationRatePoint& point = arrays.points.data()[point_use.point_index];
      const double scale = std::sqrt(step_duration * point.point_weight);
      momentum -= point_use.coefficient * (scale * point.rate_from_solids);
    }
    wave.momentum->values.data()[place] = momentum;
    wave.expected_velocity[place] = wave.decay_factor * wave_velocity;
  }
}

// Sets the momentum of every solved face that is not an x face to what the exact velocity (the decayed wave at the x
// faces, 0 at the others) gives through the operator. At the x faces the wave's momentum above is exact: the decayed
// wave satisfies the x equations to round-off (measured 3e-17 kg m/s). The free-slip end walls of the channel shear
// the liquid beside them (the edge points there weigh half those inside), so the equations of the z faces beside the
// end walls ask for a velocity of up to 5e-5 m/s, which moves u_x by up to 2.6e-7 of itself. Giving those faces
// the momentum of the exact velocity removes that coupling, and the exact answer is the decayed wave alone, with no
// velocity at the other faces.
bool ApplyOtherFaceMomentumOfTheWave(ShearWave& wave) {
  ViscosityBuffers& buffers = wave.fixture->buffers();
  grid::FaceValues<double>& exact_velocity = wave.velocity->values;
  for (std::size_t place = 0; place < wave.is_solved.size(); ++place) {
    exact_velocity.data()[place] = wave.expected_velocity[place];
  }
  const std::expected<void, ViscosityFailure> applied = ComputeMomentumFromVelocity(
      buffers,
      exact_velocity,
      nullptr,
      nullptr,
      buffers.arrays().operator_output,
      nullptr,
      nullptr
  );
  if (!applied.has_value()) {
    ADD_FAILURE() << "the operator failed on the exact velocity";
    return false;
  }
  const grid::GridTables tables = wave.fixture->staggered_grid().tables(RunOn::kCpu);
  for (std::size_t place = 0; place < wave.is_solved.size(); ++place) {
    exact_velocity.data()[place] = 0.0;
    if (wave.is_solved[place] && FindFaceHeight(tables, place).axis != Axis::kX) {
      wave.momentum->values.data()[place] = buffers.arrays().operator_output.data()[place];
    }
  }
  return true;
}

// Builds the shear wave: the channel at rest (base and plate slip length 0) whose x-end faces are given at the decayed
// profile, so the exact answer has no stretch. Null (with a test failure) when a piece does not build.
std::unique_ptr<ShearWave> BuildShearWave() {
  auto wave = std::make_unique<ShearWave>();
  wave->decay_factor = ComputeDecayFactor(kCellsAcrossHeight, pressure::kEquationStepDuration);
  const double decay_factor = wave->decay_factor;
  wave->fixture = BuildRatePointFixture(
      testing::ShearChannelSettings{
          .layout = testing::SceneLayout::kSameSize,
          .n = kCellsAcrossHeight,
          .top_speed = 0.0,
          .profile =
              [decay_factor](double height) {
                return decay_factor * std::sin(kPi * height);
              },
          .base_slip_length = 0.0,
          .plate_slip_length = 0.0,
      }
  );
  if (wave->fixture == nullptr || !ApplyRatePointsOrFailTheTest(*wave->fixture)) {
    ADD_FAILURE() << "the shear wave scene did not build";
    return nullptr;
  }
  wave->momentum = BuildFaceArray(*wave->fixture, 0.0);
  wave->velocity = BuildFaceArray(*wave->fixture, 0.0);
  if (wave->momentum == nullptr || wave->velocity == nullptr) {
    ADD_FAILURE() << "the momentum and velocity arrays did not build";
    return nullptr;
  }
  wave->expected_velocity.assign(ComputeFacePlaceCount(*wave->fixture), 0.0);
  wave->is_solved.assign(ComputeFacePlaceCount(*wave->fixture), false);
  ApplyShearWaveMomentum(*wave);
  if (!ApplyOtherFaceMomentumOfTheWave(*wave)) {
    return nullptr;
  }
  return wave;
}

std::expected<VelocitySolveReport, ViscosityFailure> SolveWave(ShearWave& wave, const VelocitySolveSettings& settings) {
  return SolveVelocity(
      wave.fixture->buffers(),
      settings,
      wave.momentum->values,
      nullptr,
      nullptr,
      wave.velocity->values,
      nullptr,
      nullptr
  );
}

// The largest magnitude of the true error momentum - K velocity over the solved faces, from the operator alone.
double ComputeTrueError(ShearWave& wave) {
  ViscosityBuffers& buffers = wave.fixture->buffers();
  const std::expected<void, ViscosityFailure> applied = ComputeMomentumFromVelocity(
      buffers,
      wave.velocity->values,
      nullptr,
      nullptr,
      buffers.arrays().operator_output,
      nullptr,
      nullptr
  );
  EXPECT_TRUE(applied.has_value());
  double largest_error = 0.0;
  for (std::size_t place = 0; place < wave.is_solved.size(); ++place) {
    if (wave.is_solved[place]) {
      largest_error = std::max(
          largest_error,
          std::abs(wave.momentum->values.data()[place] - buffers.arrays().operator_output.data()[place])
      );
    }
  }
  return largest_error;
}

double ComputeLargestMomentumEntry(const ShearWave& wave) {
  double largest_entry = 0.0;
  for (std::size_t place = 0; place < wave.is_solved.size(); ++place) {
    if (wave.is_solved[place]) {
      largest_entry = std::max(largest_entry, std::abs(wave.momentum->values.data()[place]));
    }
  }
  return largest_entry;
}

TEST(SolveVelocity, ShearWaveWithoutPressure_DecaysByOneOverOnePlusStepViscosityWaveNumberSquared) {
  const std::unique_ptr<ShearWave> wave = BuildShearWave();
  ASSERT_NE(wave, nullptr);
  const std::expected<VelocitySolveReport, ViscosityFailure> report = SolveWave(*wave, kDefaultSettings);
  ASSERT_TRUE(report.has_value());
  std::cout << "shear wave: " << report->iteration_count << " iterations, error " << report->largest_momentum_error
            << " kg m/s\n";
  std::size_t checked_face_count = 0;
  for (std::size_t place = 0; place < wave->is_solved.size(); ++place) {
    if (!wave->is_solved[place]) {
      continue;
    }
    ++checked_face_count;
    const double expected = wave->expected_velocity[place];
    EXPECT_NEAR(wave->velocity->values.data()[place], expected, 1e-9 * std::max(std::abs(expected), 0.1))
        << "face place " << place;
  }
  EXPECT_GT(checked_face_count, 100U);
  EXPECT_LT(wave->decay_factor, 1.0);
  EXPECT_GT(wave->decay_factor, 0.9);
}

TEST(SolveVelocity, Accepted_ReportsTheTrueErrorOfTheVelocityItWrote) {
  const std::unique_ptr<ShearWave> wave = BuildShearWave();
  ASSERT_NE(wave, nullptr);
  const std::expected<VelocitySolveReport, ViscosityFailure> report = SolveWave(*wave, kDefaultSettings);
  ASSERT_TRUE(report.has_value());
  EXPECT_EQ(report->largest_momentum_error, ComputeTrueError(*wave));
  EXPECT_LE(report->largest_momentum_error, 1e-10 * ComputeLargestMomentumEntry(*wave));
}

// The operator of the solve, with the use on a direction scaled by `scale_of_direction_use(k)` for the k-th use on a
// direction (k from 1); a scale of 1 leaves it alone. A use on any other array, the velocity of the true error, is
// the operator itself. `direction_use_count` counts the uses on a direction.
VelocityOperator BuildScaledDirectionOperator(
    ViscosityBuffers& buffers,
    const std::function<double(int)>& scale_of_direction_use,
    int& direction_use_count
) {
  return [&buffers, scale_of_direction_use, &direction_use_count](
             const grid::FaceValues<double>& input,
             grid::FaceValues<double>& output
         ) -> std::expected<void, ViscosityFailure> {
    std::expected<void, ViscosityFailure> applied =
        ComputeMomentumFromVelocity(buffers, input, nullptr, nullptr, output, nullptr, nullptr);
    if (!applied.has_value() || &input != &buffers.arrays().direction) {
      return applied;
    }
    ++direction_use_count;
    const double scale = scale_of_direction_use(direction_use_count);
    for (std::size_t place = 0; place < static_cast<std::size_t>(output.block_count()) * grid::kFacePlacesPerBlock;
         ++place) {
      output.data()[place] *= scale;
    }
    return applied;
  };
}

std::expected<VelocitySolveReport, ViscosityFailure>
SolveWaveWithOperator(ShearWave& wave, const VelocitySolveSettings& settings, const VelocityOperator& apply_operator) {
  return SolveVelocityWithOperator(
      wave.fixture->buffers(),
      settings,
      wave.momentum->values,
      wave.velocity->values,
      apply_operator
  );
}

TEST(SolveVelocity, TrueErrorAboveTheLimitWhenTheRunningErrorPasses_GoesOnFromTheTrueError) {
  // The clean solve takes m iterations. A use of the operator on the direction of iteration m that is 1000 times too
  // large gives the step 1/1000 of the right one and the running error the right value (error - step K direction is
  // unchanged), so the running error passes while the velocity has hardly moved: the true error is above the limit and
  // the solve must go on, from the true error, to an accepted velocity with a true error that passes.
  const std::unique_ptr<ShearWave> wave = BuildShearWave();
  ASSERT_NE(wave, nullptr);
  int clean_use_count = 0;
  const VelocityOperator clean_operator = BuildScaledDirectionOperator(
      wave->fixture->buffers(),
      [](int) {
        return 1.0;
      },
      clean_use_count
  );
  const std::expected<VelocitySolveReport, ViscosityFailure> clean =
      SolveWaveWithOperator(*wave, kDefaultSettings, clean_operator);
  ASSERT_TRUE(clean.has_value());
  const int clean_iteration_count = clean->iteration_count;
  ASSERT_GE(clean_iteration_count, 1);

  int glitched_use_count = 0;
  const VelocityOperator glitched_operator = BuildScaledDirectionOperator(
      wave->fixture->buffers(),
      [clean_iteration_count](int use) {
        return use == clean_iteration_count ? 1000.0 : 1.0;
      },
      glitched_use_count
  );
  const std::expected<VelocitySolveReport, ViscosityFailure> glitched =
      SolveWaveWithOperator(*wave, kDefaultSettings, glitched_operator);
  ASSERT_TRUE(glitched.has_value());
  std::cout << "true error check: " << clean_iteration_count << " iterations clean, " << glitched->iteration_count
            << " with the 1000 times operator use\n";
  EXPECT_GT(glitched->iteration_count, clean_iteration_count);
  // The fresh direction after the true error gives one more iteration (measured 4 after 3); keeping the old direction,
  // which no longer fits the error, takes 12.
  EXPECT_LE(glitched->iteration_count, clean_iteration_count + 2);
  const double limit = 1e-10 * ComputeLargestMomentumEntry(*wave);
  EXPECT_LE(glitched->largest_momentum_error, limit);
  EXPECT_EQ(glitched->largest_momentum_error, ComputeTrueError(*wave));
  for (std::size_t place = 0; place < wave->is_solved.size(); ++place) {
    if (wave->is_solved[place]) {
      EXPECT_NEAR(wave->velocity->values.data()[place], wave->expected_velocity[place], 1e-9) << "face place " << place;
    }
  }
}

TEST(SolveVelocity, TrueErrorNeverPasses_UsesAll256IterationsAndIsDidNotConverge) {
  // Every use on a direction is 1e6 times too large, so each step is 1e-6 of the right one: the running error passes
  // after a few iterations, the true error does not, and the solve starts again from the true error, 256 iterations
  // in all.
  const std::unique_ptr<ShearWave> wave = BuildShearWave();
  ASSERT_NE(wave, nullptr);
  int use_count = 0;
  const VelocityOperator operator_with_small_steps = BuildScaledDirectionOperator(
      wave->fixture->buffers(),
      [](int) {
        return 1.0e6;
      },
      use_count
  );
  const std::expected<VelocitySolveReport, ViscosityFailure> report =
      SolveWaveWithOperator(*wave, kDefaultSettings, operator_with_small_steps);
  ASSERT_FALSE(report.has_value());
  EXPECT_EQ(report.error().error, ViscosityError::kVelocitySolveDidNotConverge);
  EXPECT_EQ(use_count, 256);
  const double limit = 1e-10 * ComputeLargestMomentumEntry(*wave);
  EXPECT_EQ(report.error().limit, limit);
  EXPECT_GT(report.error().magnitude, 100.0 * limit);
  EXPECT_EQ(report.error().magnitude, ComputeTrueError(*wave));
}

TEST(SolveVelocity, TwoIterationsOfAWaveThatNeedsThree_IsDidNotConverge) {
  const std::unique_ptr<ShearWave> wave = BuildShearWave();
  ASSERT_NE(wave, nullptr);
  const std::expected<VelocitySolveReport, ViscosityFailure> report =
      SolveWave(*wave, VelocitySolveSettings{.max_iterations = 2, .tolerance = 1e-10});
  ASSERT_FALSE(report.has_value());
  EXPECT_EQ(report.error().error, ViscosityError::kVelocitySolveDidNotConverge);
  EXPECT_GT(report.error().magnitude, report.error().limit);
  EXPECT_EQ(report.error().limit, 1e-10 * ComputeLargestMomentumEntry(*wave));
}

TEST(SolveVelocity, NegativeCurvature_IsNotFiniteWithTheCurvature) {
  const std::unique_ptr<ShearWave> wave = BuildShearWave();
  ASSERT_NE(wave, nullptr);
  int use_count = 0;
  const VelocityOperator negated_operator = BuildScaledDirectionOperator(
      wave->fixture->buffers(),
      [](int) {
        return -1.0;
      },
      use_count
  );
  const std::expected<VelocitySolveReport, ViscosityFailure> report =
      SolveWaveWithOperator(*wave, kDefaultSettings, negated_operator);
  ASSERT_FALSE(report.has_value());
  EXPECT_EQ(report.error().error, ViscosityError::kNotFinite);
  EXPECT_LT(report.error().magnitude, 0.0);
  EXPECT_EQ(use_count, 1);
}

TEST(SolveVelocity, OperatorThatGivesNaN_IsNotFinite) {
  const std::unique_ptr<ShearWave> wave = BuildShearWave();
  ASSERT_NE(wave, nullptr);
  int use_count = 0;
  const VelocityOperator nan_operator = BuildScaledDirectionOperator(
      wave->fixture->buffers(),
      [](int) {
        return std::numeric_limits<double>::quiet_NaN();
      },
      use_count
  );
  const std::expected<VelocitySolveReport, ViscosityFailure> report =
      SolveWaveWithOperator(*wave, kDefaultSettings, nan_operator);
  ASSERT_FALSE(report.has_value());
  EXPECT_EQ(report.error().error, ViscosityError::kNotFinite);
}

TEST(SolveVelocity, FailureOfTheOperator_IsThatFailure) {
  const std::unique_ptr<ShearWave> wave = BuildShearWave();
  ASSERT_NE(wave, nullptr);
  const VelocityOperator failing_operator = [](const grid::FaceValues<double>&, grid::FaceValues<double>&) {
    return std::expected<void, ViscosityFailure>(
        std::unexpected(ViscosityFailure{.error = ViscosityError::kRunOnCallFailed})
    );
  };
  const std::expected<VelocitySolveReport, ViscosityFailure> report =
      SolveWaveWithOperator(*wave, kDefaultSettings, failing_operator);
  ASSERT_FALSE(report.has_value());
  EXPECT_EQ(report.error().error, ViscosityError::kRunOnCallFailed);
}

TEST(SolveVelocity, MomentumOfZeroAtEverySolvedFace_IsVelocityZeroInZeroIterationsAndNoUseOfTheOperator) {
  const std::unique_ptr<ShearWave> wave = BuildShearWave();
  ASSERT_NE(wave, nullptr);
  for (std::size_t place = 0; place < wave->is_solved.size(); ++place) {
    wave->momentum->values.data()[place] = 0.0;
    wave->velocity->values.data()[place] = 5.0;
  }
  int use_count = 0;
  const VelocityOperator counting_operator = BuildScaledDirectionOperator(
      wave->fixture->buffers(),
      [](int) {
        return 1.0;
      },
      use_count
  );
  const std::expected<VelocitySolveReport, ViscosityFailure> report =
      SolveWaveWithOperator(*wave, kDefaultSettings, counting_operator);
  ASSERT_TRUE(report.has_value());
  EXPECT_EQ(report->iteration_count, 0);
  EXPECT_EQ(report->largest_momentum_error, 0.0);
  EXPECT_EQ(use_count, 0);
  for (std::size_t place = 0; place < wave->is_solved.size(); ++place) {
    EXPECT_EQ(wave->velocity->values.data()[place], wave->is_solved[place] ? 0.0 : 5.0) << "face place " << place;
  }
}

TEST(SolveVelocity, GivenFaces_KeepTheirBytesAndTheirMomentumIsNotRead) {
  const std::unique_ptr<ShearWave> wave = BuildShearWave();
  ASSERT_NE(wave, nullptr);
  constexpr double kGivenVelocity = 123.456;
  std::size_t given_count = 0;
  for (std::size_t place = 0; place < wave->is_solved.size(); ++place) {
    if (!wave->is_solved[place]) {
      wave->velocity->values.data()[place] = kGivenVelocity;
      wave->momentum->values.data()[place] = 1.0e9;
      ++given_count;
    }
  }
  EXPECT_GT(given_count, 0U);
  const std::expected<VelocitySolveReport, ViscosityFailure> report = SolveWave(*wave, kDefaultSettings);
  ASSERT_TRUE(report.has_value());
  for (std::size_t place = 0; place < wave->is_solved.size(); ++place) {
    if (wave->is_solved[place]) {
      EXPECT_NEAR(wave->velocity->values.data()[place], wave->expected_velocity[place], 1e-9) << "face place " << place;
    } else {
      EXPECT_EQ(
          std::bit_cast<std::uint64_t>(wave->velocity->values.data()[place]),
          std::bit_cast<std::uint64_t>(kGivenVelocity)
      ) << "face place "
        << place;
    }
  }
}

TEST(SolveVelocity, TwoCallsOnEqualInputs_GiveEqualBits) {
  const std::unique_ptr<ShearWave> wave = BuildShearWave();
  ASSERT_NE(wave, nullptr);
  ASSERT_TRUE(SolveWave(*wave, kDefaultSettings).has_value());
  std::vector<std::uint64_t> first_words;
  first_words.reserve(wave->is_solved.size());
  for (std::size_t place = 0; place < wave->is_solved.size(); ++place) {
    first_words.push_back(std::bit_cast<std::uint64_t>(wave->velocity->values.data()[place]));
  }
  ASSERT_TRUE(SolveWave(*wave, kDefaultSettings).has_value());
  for (std::size_t place = 0; place < wave->is_solved.size(); ++place) {
    EXPECT_EQ(std::bit_cast<std::uint64_t>(wave->velocity->values.data()[place]), first_words[place])
        << "face place " << place;
  }
}

TEST(SolveVelocity, WorkArraysThatHoldNaNAndInfinity_GiveTheBitsOfASolveFromZeroFilledArrays) {
  // The six arrays keep what an earlier call left (unspecified after a failure), so a solve must not read them before
  // it writes them: the first direction is the scaled error itself, not the scaled error plus 0 x the old direction,
  // which is NaN for an old value of NaN or infinity.
  const std::unique_ptr<ShearWave> wave = BuildShearWave();
  ASSERT_NE(wave, nullptr);
  const std::expected<VelocitySolveReport, ViscosityFailure> clean = SolveWave(*wave, kDefaultSettings);
  ASSERT_TRUE(clean.has_value());
  std::vector<std::uint64_t> clean_words;
  clean_words.reserve(wave->is_solved.size());
  for (std::size_t place = 0; place < wave->is_solved.size(); ++place) {
    clean_words.push_back(std::bit_cast<std::uint64_t>(wave->velocity->values.data()[place]));
  }

  ViscosityArrays& arrays = wave->fixture->buffers().arrays();
  const std::array<grid::FaceValues<double>*, 5> work_arrays = {
      &arrays.velocity_diagonal,
      &arrays.error,
      &arrays.scaled_error,
      &arrays.direction,
      &arrays.operator_output,
  };
  for (grid::FaceValues<double>* work_array : work_arrays) {
    for (std::size_t place = 0; place < wave->is_solved.size(); ++place) {
      work_array->data()[place] =
          wave->is_solved[place] ? std::numeric_limits<double>::quiet_NaN() : std::numeric_limits<double>::infinity();
    }
  }
  for (std::size_t place = 0; place < wave->is_solved.size(); ++place) {
    if (wave->is_solved[place]) {
      wave->velocity->values.data()[place] = std::numeric_limits<double>::quiet_NaN();
    }
  }
  const std::expected<VelocitySolveReport, ViscosityFailure> stale = SolveWave(*wave, kDefaultSettings);
  ASSERT_TRUE(stale.has_value());
  EXPECT_EQ(stale->iteration_count, clean->iteration_count);
  for (std::size_t place = 0; place < wave->is_solved.size(); ++place) {
    EXPECT_EQ(std::bit_cast<std::uint64_t>(wave->velocity->values.data()[place]), clean_words[place])
        << "face place " << place;
  }
}

// The first solved face place of cell block `block` of the grid of `wave`, or the face place count when it has none.
std::size_t FindFirstSolvedPlaceOfBlock(const ShearWave& wave, std::size_t block) {
  const std::size_t first_place = block * grid::kFacePlacesPerBlock;
  for (std::size_t place = first_place; place < first_place + grid::kFacePlacesPerBlock; ++place) {
    if (wave.is_solved[place]) {
      return place;
    }
  }
  return wave.is_solved.size();
}

TEST(SolveVelocity, CurvatureOfProductsInThreeBlocks_IsPartialsPerBlockThenTheTree) {
  // The momentum is the diagonal at three solved faces a, b and c, in blocks 0, 2 and 3 of the four blocks, and 0
  // elsewhere, so the scaled error and the first direction are exactly 1 at those faces and 0 elsewhere. A hand
  // operator gives the products 1e16, 1 and 1 there, so the curvature is the tree's (1e16 + 0) + (1 + 1) = 1e16 + 2,
  // while a running sum over the places in place order, as std::inner_product adds, gives 1e16. With one iteration the
  // true error is asked at once, and the operator reads the velocity there: the velocity at face a is the step, the
  // error product over the curvature, so its bits say which order the solve summed in.
  const std::unique_ptr<ShearWave> wave = BuildShearWave();
  ASSERT_NE(wave, nullptr);
  ASSERT_EQ(wave->fixture->staggered_grid().counts().cell_blocks, 4U);
  const std::array<std::size_t, 3> places = {
      FindFirstSolvedPlaceOfBlock(*wave, 0),
      FindFirstSolvedPlaceOfBlock(*wave, 2),
      FindFirstSolvedPlaceOfBlock(*wave, 3),
  };
  for (const std::size_t place : places) {
    ASSERT_LT(place, wave->is_solved.size());
  }
  ViscosityArrays& arrays = wave->fixture->buffers().arrays();
  std::array<double, 3> diagonals = {};
  for (std::size_t place = 0; place < wave->is_solved.size(); ++place) {
    wave->momentum->values.data()[place] = 0.0;
  }
  for (std::size_t index = 0; index < places.size(); ++index) {
    const std::size_t place = places[index];
    const std::uint32_t first_use = arrays.first_use_of_face.data()[place];
    const std::uint32_t use_count = arrays.first_use_of_face.data()[place + 1] - first_use;
    diagonals[index] =
        ComputeDiagonalOfFace(arrays.face_inertia.data()[place], arrays.point_uses.data() + first_use, use_count);
    wave->momentum->values.data()[place] = diagonals[index];
  }
  const double error_product = (diagonals[0] + 0.0) + (diagonals[1] + diagonals[2]);
  const double expected_step = error_product / 10000000000000002.0;
  const double step_of_a_running_sum = ((diagonals[0] + diagonals[1]) + diagonals[2]) / 1.0e16;
  ASSERT_NE(expected_step, step_of_a_running_sum);

  int use_count = 0;
  double velocity_at_a = std::numeric_limits<double>::quiet_NaN();
  const std::size_t face_place_count = wave->is_solved.size();
  const VelocityOperator hand_operator =
      [&](const grid::FaceValues<double>& input,
          grid::FaceValues<double>& output) -> std::expected<void, ViscosityFailure> {
    ++use_count;
    for (std::size_t place = 0; place < face_place_count; ++place) {
      output.data()[place] = 0.0;
    }
    if (use_count == 1) {
      output.data()[places[0]] = 1.0e16;
      output.data()[places[1]] = 1.0;
      output.data()[places[2]] = 1.0;
    } else {
      velocity_at_a = input.data()[places[0]];
    }
    return {};
  };
  const std::expected<VelocitySolveReport, ViscosityFailure> report =
      SolveWaveWithOperator(*wave, VelocitySolveSettings{.max_iterations = 1, .tolerance = 1e-10}, hand_operator);
  ASSERT_FALSE(report.has_value());
  EXPECT_EQ(report.error().error, ViscosityError::kVelocitySolveDidNotConverge);
  ASSERT_EQ(use_count, 2);
  EXPECT_EQ(std::bit_cast<std::uint64_t>(velocity_at_a), std::bit_cast<std::uint64_t>(expected_step));
}

// A momentum in [-1, 1) kg m/s at every solved face, from a generator whose draws are the same on every platform.
void ApplyRandomMomentum(ShearWave& wave, std::uint64_t seed) {
  std::mt19937_64 generator(seed);
  for (std::size_t place = 0; place < wave.is_solved.size(); ++place) {
    // The 53 high bits of a draw over 2^53, in [0, 1): the same on every platform, unlike a standard distribution.
    const double unit = static_cast<double>(generator() >> 11U) * 0x1.0p-53;
    wave.momentum->values.data()[place] = wave.is_solved[place] ? (2.0 * unit) - 1.0 : 0.0;
  }
}

TEST(SolveVelocity, MomentumOfNaNAtASolvedFace_IsNotFiniteAtThatFace) {
  const std::unique_ptr<ShearWave> wave = BuildShearWave();
  ASSERT_NE(wave, nullptr);
  const std::size_t solved_place = 21;  // An x face of the wave.
  ASSERT_TRUE(wave->is_solved[solved_place]);
  wave->momentum->values.data()[solved_place] = std::numeric_limits<double>::quiet_NaN();
  const std::expected<VelocitySolveReport, ViscosityFailure> report = SolveWave(*wave, kDefaultSettings);
  ASSERT_FALSE(report.has_value());
  EXPECT_EQ(report.error().error, ViscosityError::kNotFinite);
  EXPECT_EQ(report.error().face_piece_index.value, solved_place);
  EXPECT_TRUE(std::isnan(report.error().magnitude));
}

TEST(SolveVelocity, NegativeFaceInertia_IsBadInputAtThatFace) {
  const std::unique_ptr<ShearWave> wave = BuildShearWave();
  ASSERT_NE(wave, nullptr);
  const std::size_t solved_place = 21;
  wave->fixture->buffers().arrays().face_inertia.data()[solved_place] = -1.0;
  const std::expected<VelocitySolveReport, ViscosityFailure> report = SolveWave(*wave, kDefaultSettings);
  ASSERT_FALSE(report.has_value());
  EXPECT_EQ(report.error().error, ViscosityError::kBadInput);
  EXPECT_EQ(report.error().face_piece_index.value, solved_place);
}

TEST(SolveVelocity, SettingsOutOfRange_AreBadInput) {
  const std::unique_ptr<ShearWave> wave = BuildShearWave();
  ASSERT_NE(wave, nullptr);
  const std::array<VelocitySolveSettings, 6> bad_settings = {
      VelocitySolveSettings{.max_iterations = 0, .tolerance = 1e-10},
      VelocitySolveSettings{.max_iterations = -1, .tolerance = 1e-10},
      VelocitySolveSettings{.max_iterations = 256, .tolerance = 0.0},
      VelocitySolveSettings{.max_iterations = 256, .tolerance = 1.0},
      VelocitySolveSettings{.max_iterations = 256, .tolerance = -1e-10},
      VelocitySolveSettings{.max_iterations = 256, .tolerance = std::numeric_limits<double>::quiet_NaN()},
  };
  for (const VelocitySolveSettings& settings : bad_settings) {
    const std::expected<VelocitySolveReport, ViscosityFailure> report = SolveWave(*wave, settings);
    ASSERT_FALSE(report.has_value());
    EXPECT_EQ(report.error().error, ViscosityError::kBadInput);
  }
}

// Checks that `result` is a failure of kind `expected_error`. The failure is checked to exist before it is read, so a
// call that succeeds fails the test instead of reading an error that is not there.
void CheckIsError(const std::expected<VelocitySolveReport, ViscosityFailure>& result, ViscosityError expected_error) {
  ASSERT_FALSE(result.has_value());
  EXPECT_EQ(result.error().error, expected_error);
}

TEST(SolveVelocity, MaterialFaceOrFreeSolidArray_IsBadInputUntilTheRatePointsHoldThem) {
  const std::unique_ptr<ShearWave> wave = BuildShearWave();
  ASSERT_NE(wave, nullptr);
  Buffer<double> material_or_solid;
  ViscosityBuffers& buffers = wave->fixture->buffers();
  const VelocitySolveSettings settings;
  grid::FaceValues<double>& velocity = wave->velocity->values;
  const grid::FaceValues<double>& momentum = wave->momentum->values;
  CheckIsError(
      SolveVelocity(buffers, settings, momentum, &material_or_solid, nullptr, velocity, nullptr, nullptr),
      ViscosityError::kBadInput
  );
  CheckIsError(
      SolveVelocity(buffers, settings, momentum, nullptr, &material_or_solid, velocity, nullptr, nullptr),
      ViscosityError::kBadInput
  );
  CheckIsError(
      SolveVelocity(buffers, settings, momentum, nullptr, nullptr, velocity, &material_or_solid, nullptr),
      ViscosityError::kBadInput
  );
  CheckIsError(
      SolveVelocity(buffers, settings, momentum, nullptr, nullptr, velocity, nullptr, &material_or_solid),
      ViscosityError::kBadInput
  );
}

TEST(SolveVelocity, VelocityOrMomentumThatIsAnotherArrayOfTheSolve_IsBadInput) {
  const std::unique_ptr<ShearWave> wave = BuildShearWave();
  ASSERT_NE(wave, nullptr);
  ViscosityBuffers& buffers = wave->fixture->buffers();
  ViscosityArrays& arrays = buffers.arrays();
  const VelocitySolveSettings settings;
  // The velocity is the momentum.
  CheckIsError(
      SolveVelocity(
          buffers,
          settings,
          wave->velocity->values,
          nullptr,
          nullptr,
          wave->velocity->values,
          nullptr,
          nullptr
      ),
      ViscosityError::kBadInput
  );
  // The velocity is one of the six work arrays, and the momentum is one of them.
  const std::array<grid::FaceValues<double>*, 6> work_arrays = {
      &arrays.face_inertia,
      &arrays.velocity_diagonal,
      &arrays.error,
      &arrays.scaled_error,
      &arrays.direction,
      &arrays.operator_output,
  };
  for (grid::FaceValues<double>* work_array : work_arrays) {
    CheckIsError(
        SolveVelocity(buffers, settings, wave->momentum->values, nullptr, nullptr, *work_array, nullptr, nullptr),
        ViscosityError::kBadInput
    );
    CheckIsError(
        SolveVelocity(buffers, settings, *work_array, nullptr, nullptr, wave->velocity->values, nullptr, nullptr),
        ViscosityError::kBadInput
    );
  }
}

TEST(SolveVelocity, RatePointsNotBuilt_IsWrongStageOrder) {
  const std::unique_ptr<ShearWave> wave = BuildShearWave();
  ASSERT_NE(wave, nullptr);
  wave->fixture->buffers().set_rate_point_step_try(0);
  const std::expected<VelocitySolveReport, ViscosityFailure> report = SolveWave(*wave, kDefaultSettings);
  ASSERT_FALSE(report.has_value());
  EXPECT_EQ(report.error().error, ViscosityError::kWrongStageOrder);
}

TEST(SolveVelocity, ArrayOfAnotherGrid_IsWrongGridVersion) {
  const std::unique_ptr<ShearWave> wave = BuildShearWave();
  ASSERT_NE(wave, nullptr);
  const std::unique_ptr<RatePointFixture> other = BuildRatePointFixture(
      testing::ShearChannelSettings{
          .layout = testing::SceneLayout::kSizeChange,
          .n = 8,
          .top_speed = 0.0,
          .profile = [](double) {
            return 0.0;
          },
      }
  );
  ASSERT_NE(other, nullptr);
  const std::unique_ptr<pressure::HeldFaceValues<double>> other_velocity = BuildFaceArray(*other, 0.0);
  ASSERT_NE(other_velocity, nullptr);
  ViscosityBuffers& buffers = wave->fixture->buffers();
  const VelocitySolveSettings settings;
  const std::expected<VelocitySolveReport, ViscosityFailure> wrong_velocity = SolveVelocity(
      buffers,
      settings,
      wave->momentum->values,
      nullptr,
      nullptr,
      other_velocity->values,
      nullptr,
      nullptr
  );
  ASSERT_FALSE(wrong_velocity.has_value());
  EXPECT_EQ(wrong_velocity.error().error, ViscosityError::kWrongGridVersion);
  const std::expected<VelocitySolveReport, ViscosityFailure> wrong_momentum = SolveVelocity(
      buffers,
      settings,
      other_velocity->values,
      nullptr,
      nullptr,
      wave->velocity->values,
      nullptr,
      nullptr
  );
  ASSERT_FALSE(wrong_momentum.has_value());
  EXPECT_EQ(wrong_momentum.error().error, ViscosityError::kWrongGridVersion);
  // A work array that is not bound to the grid: bound to the other scene's grid.
  ASSERT_TRUE(grid::ApplyGridVersion(buffers.arrays().scaled_error, other->staggered_grid()).has_value());
  const std::expected<VelocitySolveReport, ViscosityFailure> wrong_work_array = SolveWave(*wave, settings);
  ASSERT_FALSE(wrong_work_array.has_value());
  EXPECT_EQ(wrong_work_array.error().error, ViscosityError::kWrongGridVersion);
}

// The channel of two size levels (cells of 1/8 m below z 0.5 and of 1/4 m above) at rest with a linear profile given at
// the x ends, as one joint solve step sees it, for the diagonal and the scaling.
std::unique_ptr<ShearWave> BuildTwoSizeLevelChannel(double step_duration = pressure::kEquationStepDuration) {
  auto wave = std::make_unique<ShearWave>();
  wave->fixture = BuildRatePointFixture(
      testing::ShearChannelSettings{
          .layout = testing::SceneLayout::kSizeChange,
          .n = 8,
          .top_speed = 1.0,
          .dt = step_duration,
          .profile = [](double height) {
            return height;
          },
      }
  );
  if (wave->fixture == nullptr || !ApplyRatePointsOrFailTheTest(*wave->fixture)) {
    ADD_FAILURE() << "the channel of two size levels did not build";
    return nullptr;
  }
  wave->momentum = BuildFaceArray(*wave->fixture, 0.0);
  wave->velocity = BuildFaceArray(*wave->fixture, 0.0);
  if (wave->momentum == nullptr || wave->velocity == nullptr) {
    ADD_FAILURE() << "the momentum and velocity arrays did not build";
    return nullptr;
  }
  wave->is_solved.assign(ComputeFacePlaceCount(*wave->fixture), false);
  for (std::size_t place = 0; place < wave->is_solved.size(); ++place) {
    wave->is_solved[place] = wave->fixture->buffers().arrays().face_inertia.data()[place] > 0.0;
  }
  return wave;
}

TEST(SolveVelocity, DiagonalOfTwoSizeLevels_IsFaceInertiaPlusSquaredStoredCoefficients) {
  const std::unique_ptr<ShearWave> wave = BuildTwoSizeLevelChannel();
  ASSERT_NE(wave, nullptr);
  ViscosityBuffers& buffers = wave->fixture->buffers();
  ViscosityArrays& arrays = buffers.arrays();
  // A momentum of 0 ends the call after step 2, which has written the diagonal.
  const std::expected<VelocitySolveReport, ViscosityFailure> report = SolveWave(*wave, kDefaultSettings);
  ASSERT_TRUE(report.has_value());
  // The diagonal from the coefficient array, by point and entry, not from the list by face.
  std::vector<double> expected_diagonal(wave->is_solved.size(), 0.0);
  for (std::size_t place = 0; place < wave->is_solved.size(); ++place) {
    expected_diagonal[place] = arrays.face_inertia.data()[place];
  }
  for (std::int32_t point_index = 0; point_index < buffers.rate_point_count(); ++point_index) {
    const DeformationRatePoint& point = arrays.points.data()[point_index];
    for (std::int32_t entry = 0; entry < point.coefficient_count; ++entry) {
      const FaceCoefficient& stored = arrays.coefficients.data()[point.first_coefficient + entry];
      if (wave->is_solved[stored.face_piece_index.value]) {
        expected_diagonal[stored.face_piece_index.value] += stored.coefficient * stored.coefficient;
      }
    }
  }
  std::size_t faces_with_viscous_part = 0;
  double smallest_inertia = std::numeric_limits<double>::infinity();
  double largest_inertia = 0.0;
  for (std::size_t place = 0; place < wave->is_solved.size(); ++place) {
    if (!wave->is_solved[place]) {
      EXPECT_EQ(arrays.velocity_diagonal.data()[place], 0.0) << "face place " << place;
      continue;
    }
    EXPECT_DOUBLE_EQ(arrays.velocity_diagonal.data()[place], expected_diagonal[place]) << "face place " << place;
    if (arrays.velocity_diagonal.data()[place] > arrays.face_inertia.data()[place] * (1.0 + 1e-6)) {
      ++faces_with_viscous_part;
    }
    smallest_inertia = std::min(smallest_inertia, arrays.face_inertia.data()[place]);
    largest_inertia = std::max(largest_inertia, arrays.face_inertia.data()[place]);
  }
  // Two size levels: face inertias of both sizes, and the stored coefficients add to the diagonal of many faces.
  EXPECT_GT(largest_inertia, 4.0 * smallest_inertia);
  EXPECT_GT(faces_with_viscous_part, 50U);
}

TEST(ComputeVelocityDiagonal, BeforeAnySolve_IsTheDiagonalThatSolveVelocityWrites) {
  const std::unique_ptr<ShearWave> wave = BuildTwoSizeLevelChannel();
  ASSERT_NE(wave, nullptr);
  ViscosityBuffers& buffers = wave->fixture->buffers();
  ViscosityArrays& arrays = buffers.arrays();
  const std::size_t place_count = ComputeFacePlaceCount(*wave->fixture);
  // No solve has written the diagonal yet: it holds the 0 the set-up gave it.
  for (std::size_t place = 0; place < place_count; ++place) {
    ASSERT_EQ(arrays.velocity_diagonal.data()[place], 0.0);
  }
  ASSERT_TRUE(ComputeVelocityDiagonal(buffers).has_value());
  std::vector<double> before_solve(place_count, 0.0);
  std::size_t solved_count = 0;
  for (std::size_t place = 0; place < place_count; ++place) {
    before_solve[place] = arrays.velocity_diagonal.data()[place];
    solved_count += arrays.face_inertia.data()[place] > 0.0 ? 1 : 0;
    if (arrays.face_inertia.data()[place] > 0.0) {
      EXPECT_GE(before_solve[place], arrays.face_inertia.data()[place]) << "face place " << place;
    } else {
      EXPECT_EQ(before_solve[place], 0.0) << "face place " << place;
    }
  }
  EXPECT_GT(solved_count, 50U);
  // The solve writes the same bits in its step 2.
  ASSERT_TRUE(SolveWave(*wave, kDefaultSettings).has_value());
  for (std::size_t place = 0; place < place_count; ++place) {
    EXPECT_EQ(
        std::bit_cast<std::uint64_t>(arrays.velocity_diagonal.data()[place]),
        std::bit_cast<std::uint64_t>(before_solve[place])
    ) << "face place "
      << place;
  }
}

TEST(ComputeVelocityDiagonal, Failures_AreInTheOrderOfTheChecks) {
  const std::unique_ptr<ShearWave> wave = BuildTwoSizeLevelChannel();
  ASSERT_NE(wave, nullptr);
  ViscosityBuffers& buffers = wave->fixture->buffers();
  ViscosityArrays& arrays = buffers.arrays();
  std::size_t solved_place = 0;
  while (arrays.face_inertia.data()[solved_place] == 0.0) {
    ++solved_place;
  }
  // A negative inertia is kBadInput at its place, with the inertia.
  const double kept_inertia = arrays.face_inertia.data()[solved_place];
  arrays.face_inertia.data()[solved_place] = -2.0;
  const std::expected<void, ViscosityFailure> negative = ComputeVelocityDiagonal(buffers);
  ASSERT_FALSE(negative.has_value());
  EXPECT_EQ(negative.error().error, ViscosityError::kBadInput);
  EXPECT_EQ(negative.error().face_piece_index.value, solved_place);
  EXPECT_EQ(negative.error().magnitude, -2.0);
  // An infinite inertia gives an infinite diagonal.
  arrays.face_inertia.data()[solved_place] = std::numeric_limits<double>::infinity();
  const std::expected<void, ViscosityFailure> infinite = ComputeVelocityDiagonal(buffers);
  ASSERT_FALSE(infinite.has_value());
  EXPECT_EQ(infinite.error().error, ViscosityError::kNotFinite);
  EXPECT_EQ(infinite.error().face_piece_index.value, solved_place);
  arrays.face_inertia.data()[solved_place] = kept_inertia;
  ASSERT_TRUE(ComputeVelocityDiagonal(buffers).has_value());
  // An array bound to another grid is kWrongGridVersion.
  const std::unique_ptr<RatePointFixture> other = BuildRatePointFixture(testing::ClosedBoxSettings{.n = 4});
  ASSERT_NE(other, nullptr);
  ASSERT_TRUE(grid::ApplyGridVersion(arrays.velocity_diagonal, other->staggered_grid()).has_value());
  const std::expected<void, ViscosityFailure> other_grid = ComputeVelocityDiagonal(buffers);
  ASSERT_FALSE(other_grid.has_value());
  EXPECT_EQ(other_grid.error().error, ViscosityError::kWrongGridVersion);
  ASSERT_TRUE(grid::ApplyGridVersion(arrays.velocity_diagonal, wave->fixture->staggered_grid()).has_value());
  // A mark of 0 comes before the grid check.
  buffers.set_rate_point_step_try(0);
  const std::expected<void, ViscosityFailure> not_built = ComputeVelocityDiagonal(buffers);
  ASSERT_FALSE(not_built.has_value());
  EXPECT_EQ(not_built.error().error, ViscosityError::kWrongStageOrder);
}

// Solves a random momentum on the channel of two size levels and gives the iteration count.
int ComputeIterationCountOfRandomMomentum(ShearWave& wave) {
  ApplyRandomMomentum(wave, 20261221);
  const std::expected<VelocitySolveReport, ViscosityFailure> report = SolveWave(wave, kDefaultSettings);
  EXPECT_TRUE(report.has_value());
  return report.has_value() ? report->iteration_count : -1;
}

TEST(SolveVelocity, RandomMomentumOnTwoSizeLevels_NeedsNoMoreThanSixIterationsWithTheDiagonal) {
  const std::unique_ptr<ShearWave> wave = BuildTwoSizeLevelChannel();
  ASSERT_NE(wave, nullptr);
  const int iteration_count = ComputeIterationCountOfRandomMomentum(*wave);
  std::cout << "two size levels, random momentum: " << iteration_count << " iterations\n";
  // Measured 4 with the diagonal and 10 with the scaled error left as the error (no scaling), the faces of the two
  // sizes having inertias 8 times apart.
  EXPECT_GE(iteration_count, 1);
  EXPECT_LE(iteration_count, 6);
}

TEST(SolveVelocity, RandomMomentumOnTwoSizeLevels_SolvesTheSystem) {
  const std::unique_ptr<ShearWave> wave = BuildTwoSizeLevelChannel();
  ASSERT_NE(wave, nullptr);
  ApplyRandomMomentum(*wave, 20261221);
  const std::expected<VelocitySolveReport, ViscosityFailure> report = SolveWave(*wave, kDefaultSettings);
  ASSERT_TRUE(report.has_value());
  EXPECT_LE(report->largest_momentum_error, 1e-10 * ComputeLargestMomentumEntry(*wave));
  EXPECT_EQ(report->largest_momentum_error, ComputeTrueError(*wave));
}

TEST(SolveVelocity, RandomMomentumAtAStepOfAboutOneDiffusionNumber_StaysWithinTheBoundOfTheDesign) {
  // Design section 6 bounds the iterations by 12 sqrt(1 + 24 N), N = nu dt / w^2 for the finest cells (w = 1/8 m),
  // N = 1.02 at dt = 16 s: 60.7. The viscous part of the diagonal is of the size of the inertia there. Measured 36 with
  // the diagonal, 43 with the face inertia alone as the diagonal, so 39 separates them.
  constexpr double kLongStepDuration = 16.0;  // s
  constexpr double kFinestCellWidth = 0.125;  // m
  constexpr double kDiffusionNumber =
      (kViscosity / kDensity) * kLongStepDuration / (kFinestCellWidth * kFinestCellWidth);
  const double bound = 12.0 * std::sqrt(1.0 + (24.0 * kDiffusionNumber));
  const std::unique_ptr<ShearWave> wave = BuildTwoSizeLevelChannel(kLongStepDuration);
  ASSERT_NE(wave, nullptr);
  const int iteration_count = ComputeIterationCountOfRandomMomentum(*wave);
  std::cout << "two size levels, random momentum, dt " << kLongStepDuration << " s: " << iteration_count
            << " iterations, bound " << bound << "\n";
  EXPECT_GE(iteration_count, 1);
  EXPECT_LE(iteration_count, bound);
  EXPECT_LE(iteration_count, 39);
}

TEST(ComputeDiagonalOfFace, InertiaWithTwoUses_IsInertiaPlusSquaresInOrder) {
  const std::array<RatePointUse, 2> uses = {
      RatePointUse{.point_index = 0, .coefficient = 3.0},
      RatePointUse{.point_index = 1, .coefficient = -4.0},
  };
  EXPECT_EQ(ComputeDiagonalOfFace(2.0, uses.data(), 2), 27.0);
  EXPECT_EQ(ComputeDiagonalOfFace(2.0, uses.data(), 0), 2.0);
}

TEST(ComputeDiagonalOfFace, GivenFace_IsZeroWhateverItsUses) {
  const std::array<RatePointUse, 1> uses = {RatePointUse{.point_index = 0, .coefficient = 3.0}};
  EXPECT_EQ(ComputeDiagonalOfFace(0.0, uses.data(), 1), 0.0);
}

TEST(ComputeScaledErrorOfFace, SolvedAndGivenFace_AreTheErrorOverTheDiagonalAndZero) {
  EXPECT_EQ(ComputeScaledErrorOfFace(2.0, 54.0, 27.0), 2.0);
  EXPECT_EQ(ComputeScaledErrorOfFace(0.0, 54.0, 0.0), 0.0);
}

TEST(ComputeDotOfBlock, RunningSumInPlaceOrderOverTheBlocksPlaces_NotTheTree) {
  // Block 1 holds places 240 to 479: 1e16, 1 and 1, then zeros, times 1. A running sum gives (1e16 + 1) + 1 = 1e16 (a
  // tie goes to the even double, twice); the exact sum 1e16 + 2 is a double that this order never reaches. Block 0
  // holds zeros only.
  constexpr std::size_t kPlacesPerBlock = grid::kFacePlacesPerBlock;
  std::vector<double> first(2 * kPlacesPerBlock, 0.0);
  const std::vector<double> second(2 * kPlacesPerBlock, 1.0);
  first[kPlacesPerBlock] = 1.0e16;
  first[kPlacesPerBlock + 1] = 1.0;
  first[kPlacesPerBlock + 2] = 1.0;
  EXPECT_EQ(ComputeDotOfBlock(first.data(), second.data(), 1), 1.0e16);
  EXPECT_EQ(ComputeDotOfBlock(first.data(), second.data(), 0), 0.0);
}

TEST(ComputeDot, PartialsPerBlockThenTree_NotOneSumInPlaceOrder) {
  // The four blocks of the 16 cell channel hold the products 1e16, 0, 1 and 1 at their first places. The tree adds
  // (1e16 + 0) + (1 + 1) = 1e16 + 2, a double; a running sum over the products in place order gives 1e16 (a tie goes
  // to the even double, twice).
  constexpr std::size_t kPlacesPerBlock = grid::kFacePlacesPerBlock;
  std::vector<double> first(4 * kPlacesPerBlock, 0.0);
  const std::vector<double> second(4 * kPlacesPerBlock, 1.0);
  first[0] = 1.0e16;
  first[2 * kPlacesPerBlock] = 1.0;
  first[3 * kPlacesPerBlock] = 1.0;
  EXPECT_EQ(ComputeDot(first.data(), second.data(), 4), 10000000000000002.0);
  EXPECT_EQ(ComputeDot(first.data(), second.data(), 0), 0.0);
}

TEST(ComputeNextDirectionOfFace, ZeroCoefficientWithAFiniteDirection_IsTheScaledError) {
  EXPECT_EQ(ComputeNextDirectionOfFace(2.0, 0.5, 4.0), 4.0);
  EXPECT_EQ(ComputeNextDirectionOfFace(2.0, 0.0, 4.0), 2.0);
}

// NOLINTEND(readability-function-cognitive-complexity)
}  // namespace
}  // namespace fluidity::viscosity
