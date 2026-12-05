#include "fluidity/pressure/open_sea.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <expected>
#include <limits>
#include <numbers>

#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/pressure/open_sea_math.h"
#include "fluidity/pressure/pressure_error.h"

namespace fluidity::pressure {
namespace {

constexpr double kGravity = 9.81;  // m/s2
constexpr double kFullTurn = 2 * std::numbers::pi;  // rad

// The root of x tanh x = q by plain bisection in [0, 1e3], with the library tanh: no bracket of the code under test.
double FindDispersionRoot(double dispersion_target) {
  double lower_phase = 0;
  double upper_phase = 1e3;
  for (int bisection = 0; bisection < 200; ++bisection) {
    const double middle_phase = 0.5 * (lower_phase + upper_phase);
    if (middle_phase * std::tanh(middle_phase) < dispersion_target) {
      lower_phase = middle_phase;
    } else {
      upper_phase = middle_phase;
    }
  }
  return 0.5 * (lower_phase + upper_phase);
}

OpenSeaSettings BuildSettings(double wave_height) {
  return {
      .wave =
          {
              .still_water_height = 0.5,
              .water_depth = 0.5,
              .wave_height = wave_height,
              .wave_period = 1.2,
              .travel_direction = {.x = 1, .y = 0, .z = 0},
              .phase_at_origin = 0.2,
          },
      .domain_box = {.low_corner = {.x = 0, .y = 0, .z = 0}, .high_corner = {.x = 4, .y = 1, .z = 1}},
      .open_sea_side = contact::DomainSide::kLeft,
      .outlet_side = contact::DomainSide::kRight,
      .open_sea_zone_width = 1,
      .outlet_zone_width = 1,
      .open_sea_pull_rate = 2,
      .outlet_pull_rate = 2,
  };
}

ReadyOpenSea BuildReadyOrFail(const OpenSeaSettings& settings) {
  const std::expected<ReadyOpenSea, PressureFailure> built = BuildOpenSea(settings, kGravity);
  EXPECT_TRUE(built.has_value());
  if (!built.has_value()) {
    // A ReadyOpenSea needs a valid build: fall back to a known good one so the caller does not read garbage.
    return *BuildOpenSea(BuildSettings(0), kGravity);
  }
  return *built;
}

PressureError BuildErrorOf(const OpenSeaSettings& settings, double gravity = kGravity) {
  const std::expected<ReadyOpenSea, PressureFailure> built = BuildOpenSea(settings, gravity);
  return built.has_value() ? PressureError::kNone : built.error().error;
}

TEST(ComputeOpenSeaWave, ZeroHeight_IsStillWaterAtRest) {
  const ReadyOpenSea open_sea = BuildReadyOrFail(BuildSettings(0));
  for (const Vec3 position : {Vec3{.x = 0, .y = 0, .z = 0.5}, Vec3{.x = 1.3, .y = 0.4, .z = 0.1}}) {
    const OpenSeaWaveAtPoint at_point = ComputeOpenSeaWave(open_sea, position, 0.7);
    EXPECT_EQ(at_point.surface_height, 0.5);
    EXPECT_EQ(at_point.velocity.x, 0.0);
    EXPECT_EQ(at_point.velocity.y, 0.0);
    EXPECT_EQ(at_point.velocity.z, 0.0);
  }
}

// The first-order wave at one point, from the test's own wave number: surface height and the world velocity.
OpenSeaWaveAtPoint ComputeFirstOrderWave(double wave_number, Vec3 position, double time) {
  const double wave_height = 1e-6;  // m
  const double water_depth = 0.5;  // m
  const double still_water_height = 0.5;  // m
  const double angular_frequency = kFullTurn / 1.2;  // rad/s
  const double amplitude = wave_height / 2;  // m
  const double travel_distance = 0.6 * position.x + 0.8 * position.y;  // m
  const double phase = wave_number * travel_distance - angular_frequency * time + 0.2;  // rad
  const double height_above_bed = position.z - (still_water_height - water_depth);  // m
  const double horizontal_velocity = amplitude * angular_frequency * std::cosh(wave_number * height_above_bed)
      / std::sinh(wave_number * water_depth) * std::cos(phase);
  const double vertical_velocity = amplitude * angular_frequency * std::sinh(wave_number * height_above_bed)
      / std::sinh(wave_number * water_depth) * std::sin(phase);
  return {
      .surface_height = still_water_height + amplitude * std::cos(phase),
      .velocity = {.x = 0.6 * horizontal_velocity, .y = 0.8 * horizontal_velocity, .z = vertical_velocity},
  };
}

// Computes the largest absolute difference over the surface height (m) and the three velocity axes (m/s).
double ComputeLargestWaveDifference(const OpenSeaWaveAtPoint& actual, const OpenSeaWaveAtPoint& expected) {
  const double height_difference = std::abs(actual.surface_height - expected.surface_height);
  const double x_difference = std::abs(actual.velocity.x - expected.velocity.x);
  const double y_difference = std::abs(actual.velocity.y - expected.velocity.y);
  const double z_difference = std::abs(actual.velocity.z - expected.velocity.z);
  return std::max({height_difference, x_difference, y_difference, z_difference});
}

TEST(ComputeOpenSeaWave, SmallHeight_IsFirstOrderWave) {
  OpenSeaSettings settings = BuildSettings(1e-6);
  settings.wave.travel_direction = {.x = 0.6, .y = 0.8, .z = 0};
  const ReadyOpenSea open_sea = BuildReadyOrFail(settings);
  // k from the test's own bisection of x tanh x = q: the deep-water k = omega^2 / g would shift the phase by
  // about 0.14 rad at x = 0.5 m, a change of 7e-8 m in the surface height.
  const double angular_frequency = kFullTurn / 1.2;  // rad/s
  const double wave_number = FindDispersionRoot(angular_frequency * angular_frequency * 0.5 / kGravity) / 0.5;  // 1/m
  // The second harmonic and the return current are about 5.5e-13 m and 1.4e-12 m/s here, far above 1e-9 of the
  // amplitude (5e-16), so a tolerance of that size would fail the correct wave. The tolerance is 1e-11 absolute: 7
  // times the larger second order term, yet 7e3 times below the shift of the deep-water k.
  const double tolerance = 1e-11;
  const std::array<Vec3, 4> positions = {
      Vec3{.x = 0, .y = 0, .z = 0.5},
      Vec3{.x = 0.5, .y = 0.2, .z = 0.4},
      Vec3{.x = -0.3, .y = 0.7, .z = 0.25},
      Vec3{.x = 1.1, .y = -0.4, .z = 0.0},
  };
  const std::array<double, 3> times = {0, 0.37, 1.9};
  for (const Vec3 position : positions) {
    for (const double time : times) {
      const OpenSeaWaveAtPoint expected = ComputeFirstOrderWave(wave_number, position, time);
      const OpenSeaWaveAtPoint at_point = ComputeOpenSeaWave(open_sea, position, time);
      EXPECT_LT(ComputeLargestWaveDifference(at_point, expected), tolerance);
    }
  }
}

TEST(ComputeOpenSeaWave, CopyOfReadyOpenSea_GivesTheSameWave) {
  const ReadyOpenSea open_sea = BuildReadyOrFail(BuildSettings(0.1));
  const ReadyOpenSea copy = open_sea;
  const OpenSeaWaveAtPoint original_wave = ComputeOpenSeaWave(open_sea, {.x = 0.4, .y = 0.1, .z = 0.3}, 0.8);
  const OpenSeaWaveAtPoint copied_wave = ComputeOpenSeaWave(copy, {.x = 0.4, .y = 0.1, .z = 0.3}, 0.8);
  EXPECT_EQ(original_wave.surface_height, copied_wave.surface_height);
  EXPECT_EQ(original_wave.velocity.x, copied_wave.velocity.x);
  EXPECT_NE(original_wave.surface_height, 0.5);
}

TEST(BuildOpenSea, ValidSettings_KeepSolvedWaveNumberWithUnitDirection) {
  OpenSeaSettings settings = BuildSettings(0.1);
  settings.wave.travel_direction = {.x = 3, .y = 4, .z = 0};
  const ReadyOpenSea open_sea = BuildReadyOrFail(settings);
  EXPECT_DOUBLE_EQ(open_sea.settings().wave.travel_direction.x, 0.6);
  EXPECT_DOUBLE_EQ(open_sea.settings().wave.travel_direction.y, 0.8);
  EXPECT_DOUBLE_EQ(open_sea.stokes_wave().travel_direction.x, 0.6);
  const double angular_frequency = kFullTurn / 1.2;
  const double wave_number = FindDispersionRoot(angular_frequency * angular_frequency * 0.5 / kGravity) / 0.5;
  EXPECT_NEAR(open_sea.stokes_wave().wave_number, wave_number, 1e-12);
  EXPECT_NEAR(open_sea.stokes_wave().angular_frequency, angular_frequency, 1e-14);
  EXPECT_EQ(open_sea.settings().open_sea_pull_rate, 2.0);
}

TEST(BuildOpenSea, SecondHarmonicTooLarge_IsBadInput) {
  // At depth 0.5 m and period 1.2 s, k = 3.07 1/m: height 0.2 m gives a ratio near 0.22, height 0.3 m near 0.33.
  EXPECT_EQ(BuildErrorOf(BuildSettings(0.2)), PressureError::kNone);
  const std::expected<ReadyOpenSea, PressureFailure> too_steep = BuildOpenSea(BuildSettings(0.3), kGravity);
  ASSERT_FALSE(too_steep.has_value());
  EXPECT_EQ(too_steep.error().error, PressureError::kBadInput);
  EXPECT_GT(too_steep.error().magnitude, 0.25);
  EXPECT_EQ(too_steep.error().limit, 0.25);
  // The ratio follows the solved k, not the deep-water k = omega^2 / g.
  const double angular_frequency = kFullTurn / 1.2;
  const double solved_ratio = ComputeSecondHarmonicRatio(
      FindDispersionRoot(angular_frequency * angular_frequency * 0.5 / kGravity) / 0.5,
      0.5,
      0.3
  );
  EXPECT_NEAR(too_steep.error().magnitude, solved_ratio, 1e-12);
  const double deep_water_ratio =
      ComputeSecondHarmonicRatio(angular_frequency * angular_frequency / kGravity, 0.5, 0.3);
  EXPECT_GT(std::abs(deep_water_ratio - solved_ratio), 0.005);
}

TEST(BuildOpenSea, DirectionNotHorizontal_IsBadInput) {
  OpenSeaSettings settings = BuildSettings(0.1);
  settings.wave.travel_direction = {.x = 1, .y = 0, .z = 0.1};
  EXPECT_EQ(BuildErrorOf(settings), PressureError::kBadInput);
  settings.wave.travel_direction = {.x = 0, .y = 0, .z = 0};
  EXPECT_EQ(BuildErrorOf(settings), PressureError::kBadInput);
}

TEST(BuildOpenSea, OutOfRangeOrNonFiniteSettings_AreBadInput) {
  const double not_a_number = std::numeric_limits<double>::quiet_NaN();
  const double infinity = std::numeric_limits<double>::infinity();
  OpenSeaSettings settings = BuildSettings(0.1);
  settings.wave.water_depth = 0;
  EXPECT_EQ(BuildErrorOf(settings), PressureError::kBadInput);
  settings = BuildSettings(0.1);
  settings.wave.wave_height = -0.1;
  EXPECT_EQ(BuildErrorOf(settings), PressureError::kBadInput);
  settings = BuildSettings(0.1);
  settings.wave.wave_period = not_a_number;
  EXPECT_EQ(BuildErrorOf(settings), PressureError::kBadInput);
  settings = BuildSettings(0.1);
  settings.wave.phase_at_origin = infinity;
  EXPECT_EQ(BuildErrorOf(settings), PressureError::kBadInput);
  settings = BuildSettings(0.1);
  settings.open_sea_zone_width = 0;
  EXPECT_EQ(BuildErrorOf(settings), PressureError::kBadInput);
  settings = BuildSettings(0.1);
  settings.outlet_pull_rate = -1;
  EXPECT_EQ(BuildErrorOf(settings), PressureError::kBadInput);
  settings = BuildSettings(0.1);
  settings.outlet_side = settings.open_sea_side;
  EXPECT_EQ(BuildErrorOf(settings), PressureError::kBadInput);
  settings = BuildSettings(0.1);
  settings.domain_box.high_corner.x = settings.domain_box.low_corner.x;
  EXPECT_EQ(BuildErrorOf(settings), PressureError::kBadInput);
  EXPECT_EQ(BuildErrorOf(BuildSettings(0.1), 0), PressureError::kBadInput);
  EXPECT_EQ(BuildErrorOf(BuildSettings(0.1), -9.81), PressureError::kBadInput);
}

TEST(BuildOpenSea, PeriodBeyondTheFormulas_IsNotFinite) {
  OpenSeaSettings settings = BuildSettings(0);
  settings.wave.wave_period = 1e-200;
  EXPECT_EQ(BuildErrorOf(settings), PressureError::kNotFinite);
}

}  // namespace
}  // namespace fluidity::pressure
