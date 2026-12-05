#include "fluidity/pressure/pressure_law.h"

#include <gtest/gtest.h>

#include <cmath>
#include <limits>

#include "fluidity/pressure/pressure_error.h"

namespace fluidity::pressure {
namespace {

constexpr double kRestDensity = 1000;  // kg/m3
constexpr double kRestSoundSpeed = 1500;  // m/s
constexpr double kRestStiffness = kRestDensity * kRestSoundSpeed * kRestSoundSpeed;  // Pa, 2.25e9
constexpr double kRoundTripTolerance = 1e-13;  // relative

PressureLaw BuildLaw(PressureLawKind kind) {
  return {.kind = kind, .rest_density = kRestDensity, .rest_sound_speed = kRestSoundSpeed};
}

TEST(ComputePressureLawState, SteadyStiffness_RoundTrip) {
  const PressureLaw law = BuildLaw(PressureLawKind::kSteadyStiffness);
  for (const double pressure_above_atmosphere : {-1e5, 0.0, 1e4, 1e7}) {
    PressureLawState state;
    ASSERT_EQ(ComputePressureLawState(law, pressure_above_atmosphere, &state), PressureError::kNone);
    const double expected_volume_ratio = std::exp(-pressure_above_atmosphere / kRestStiffness);
    EXPECT_NEAR(state.volume_ratio, expected_volume_ratio, kRoundTripTolerance * expected_volume_ratio);
    EXPECT_NEAR(state.density, kRestDensity / expected_volume_ratio, kRoundTripTolerance * kRestDensity);
    EXPECT_NEAR(state.bulk_stiffness, kRestStiffness, kRoundTripTolerance * kRestStiffness);
  }
}

TEST(ComputePressureLawState, StiffensUnderPressure_RoundTrip) {
  const PressureLaw law = BuildLaw(PressureLawKind::kStiffensUnderPressure);
  for (const double pressure_above_atmosphere : {-1e5, 0.0, 1e4, 1e7}) {
    PressureLawState state;
    ASSERT_EQ(ComputePressureLawState(law, pressure_above_atmosphere, &state), PressureError::kNone);
    const double expected_volume_ratio = std::pow(1 + 7 * pressure_above_atmosphere / kRestStiffness, -1.0 / 7);
    const double expected_stiffness = kRestStiffness + 7 * pressure_above_atmosphere;
    EXPECT_NEAR(state.volume_ratio, expected_volume_ratio, kRoundTripTolerance * expected_volume_ratio);
    EXPECT_NEAR(state.density, kRestDensity / expected_volume_ratio, kRoundTripTolerance * kRestDensity);
    // Not K0: at 1e7 Pa the stiffness is 7e7 Pa above it.
    EXPECT_NEAR(state.bulk_stiffness, expected_stiffness, kRoundTripTolerance * expected_stiffness);
  }
}

TEST(ComputePressureLawState, InfiniteSoundSpeed_IsCannotBeSqueezed) {
  PressureLaw law = BuildLaw(PressureLawKind::kStiffensUnderPressure);
  law.rest_sound_speed = std::numeric_limits<double>::infinity();
  PressureLawState state;
  ASSERT_EQ(ComputePressureLawState(law, 1e7, &state), PressureError::kNone);
  EXPECT_EQ(state.volume_ratio, 1);
  EXPECT_EQ(state.density, kRestDensity);
  EXPECT_TRUE(std::isinf(state.bulk_stiffness));
}

TEST(ComputePressureLawState, CannotBeSqueezed_HasInfiniteStiffness) {
  const PressureLaw law = BuildLaw(PressureLawKind::kCannotBeSqueezed);
  PressureLawState state;
  ASSERT_EQ(ComputePressureLawState(law, -1e5, &state), PressureError::kNone);
  EXPECT_EQ(state.volume_ratio, 1);
  EXPECT_EQ(state.density, kRestDensity);
  EXPECT_TRUE(std::isinf(state.bulk_stiffness));
  EXPECT_GT(state.bulk_stiffness, 0);
}

TEST(ComputePressureLawState, CannotBeSqueezed_AcceptsNoSoundSpeed) {
  PressureLaw law;
  law.kind = PressureLawKind::kCannotBeSqueezed;
  law.rest_density = 1000;
  law.rest_sound_speed = 0;
  PressureLawState state;
  ASSERT_EQ(ComputePressureLawState(law, 0, &state), PressureError::kNone);
  EXPECT_EQ(state.volume_ratio, 1);
  EXPECT_EQ(state.density, 1000);
  EXPECT_TRUE(std::isinf(state.bulk_stiffness));
}

TEST(ComputePressureLawState, CannotBeSqueezed_IgnoresANaNSoundSpeed) {
  PressureLaw law;
  law.kind = PressureLawKind::kCannotBeSqueezed;
  law.rest_density = 1000;
  law.rest_sound_speed = std::numeric_limits<double>::quiet_NaN();
  PressureLawState state;
  ASSERT_EQ(ComputePressureLawState(law, 0, &state), PressureError::kNone);
  EXPECT_EQ(state.volume_ratio, 1);
  EXPECT_EQ(state.density, 1000);
  EXPECT_TRUE(std::isinf(state.bulk_stiffness));
}

TEST(ComputePressureLawState, TaitBelowLowestPressure_IsOutOfRange) {
  const PressureLaw law = BuildLaw(PressureLawKind::kStiffensUnderPressure);
  const double lowest_pressure = -kRestStiffness / 7;
  PressureLawState state;
  EXPECT_EQ(ComputePressureLawState(law, lowest_pressure, &state), PressureError::kPressureLawOutOfRange);
  EXPECT_EQ(ComputePressureLawState(law, lowest_pressure * 2, &state), PressureError::kPressureLawOutOfRange);
}

TEST(ComputePressureLawState, OutOfRangeError_LeavesStateUntouched) {
  const PressureLaw law = BuildLaw(PressureLawKind::kStiffensUnderPressure);
  PressureLawState state{.volume_ratio = 2, .density = 3, .bulk_stiffness = 4};
  ASSERT_EQ(ComputePressureLawState(law, -kRestStiffness, &state), PressureError::kPressureLawOutOfRange);
  EXPECT_EQ(state.volume_ratio, 2);
  EXPECT_EQ(state.density, 3);
  EXPECT_EQ(state.bulk_stiffness, 4);
}

TEST(ComputePressureLawState, SteadyStiffnessBelowTaitLimit_IsInRange) {
  PressureLawState state;
  const PressureLaw law = BuildLaw(PressureLawKind::kSteadyStiffness);
  EXPECT_EQ(ComputePressureLawState(law, -kRestStiffness / 3.5, &state), PressureError::kNone);
}

TEST(ComputePressureLawState, NonFiniteInput_IsBadInput) {
  const double not_a_number = std::numeric_limits<double>::quiet_NaN();
  const double infinity = std::numeric_limits<double>::infinity();
  PressureLawState state;
  const PressureLaw law = BuildLaw(PressureLawKind::kSteadyStiffness);
  EXPECT_EQ(ComputePressureLawState(law, not_a_number, &state), PressureError::kBadInput);
  EXPECT_EQ(ComputePressureLawState(law, infinity, &state), PressureError::kBadInput);
  PressureLaw bad_density = law;
  bad_density.rest_density = not_a_number;
  EXPECT_EQ(ComputePressureLawState(bad_density, 0, &state), PressureError::kBadInput);
  bad_density.rest_density = 0;
  EXPECT_EQ(ComputePressureLawState(bad_density, 0, &state), PressureError::kBadInput);
  PressureLaw bad_speed = law;
  bad_speed.rest_sound_speed = not_a_number;
  EXPECT_EQ(ComputePressureLawState(bad_speed, 0, &state), PressureError::kBadInput);
  bad_speed.rest_sound_speed = -1;
  EXPECT_EQ(ComputePressureLawState(bad_speed, 0, &state), PressureError::kBadInput);
}

}  // namespace
}  // namespace fluidity::pressure
