#include "fluidity/pressure/open_sea_math.h"

#include <gtest/gtest.h>

#include <cmath>
#include <numbers>

#include "fluidity/base/vec3.h"

namespace fluidity::pressure {
namespace {

constexpr double kGravity = 9.81;  // m/s2
constexpr double kFullTurn = 2 * std::numbers::pi;  // rad

// The root of x tanh x = q by plain bisection in [0, 1e4], with the library tanh: no bracket of the code under test.
double FindDispersionRoot(double dispersion_target) {
  double lower_phase = 0;
  double upper_phase = 1e4;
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

TEST(ComputeWaveNumber, SatisfiesDispersion) {
  const double wave_period = 1.2;  // s
  const double water_depth = 0.5;  // m
  const double wave_number = ComputeWaveNumber(wave_period, water_depth, kGravity);
  const double angular_frequency = kFullTurn / wave_period;
  const double dispersion_residual =
      angular_frequency * angular_frequency / (kGravity * wave_number * std::tanh(wave_number * water_depth));
  EXPECT_NEAR(dispersion_residual, 1.0, 1e-10);
  // The deep-water k = omega^2 / g is 2.79 1/m here; the finite-depth root is more than 9 percent larger.
  const double deep_water_wave_number = angular_frequency * angular_frequency / kGravity;
  EXPECT_GT(wave_number, 1.09 * deep_water_wave_number);
}

TEST(ComputeWaveNumber, ExtremeDepths_MatchTheirLimits) {
  // Shallow: x tanh x = q gives x = sqrt(q), so k = omega / sqrt(g depth).
  const double shallow_depth = 1e-3;  // m
  const double shallow_period = 10;  // s
  const double shallow_angular_frequency = kFullTurn / shallow_period;
  EXPECT_NEAR(
      ComputeWaveNumber(shallow_period, shallow_depth, kGravity),
      shallow_angular_frequency / std::sqrt(kGravity * shallow_depth),
      1e-4 * shallow_angular_frequency / std::sqrt(kGravity * shallow_depth)
  );
  // Deep: x = q, so k = omega^2 / g.
  const double deep_depth = 100;  // m
  const double deep_period = 1;  // s
  const double deep_angular_frequency = kFullTurn / deep_period;
  EXPECT_NEAR(
      ComputeWaveNumber(deep_period, deep_depth, kGravity),
      deep_angular_frequency * deep_angular_frequency / kGravity,
      1e-12 * deep_angular_frequency * deep_angular_frequency / kGravity
  );
}

TEST(ComputeWaveNumber, ManyDispersionTargets_MatchAWiderBisection) {
  // q from 1e-6 to 1e3 in 36 steps of a factor 10^0.25: the result matches a bisection that starts from the wider
  // interval [0, 1e4]. A root outside [0, q + 2 sqrt(q)] would show as a difference.
  for (int step = 0; step <= 36; ++step) {
    const double dispersion_target = 1e-6 * std::pow(10.0, 0.25 * step);
    // omega = 2 pi / period with period 1 s and the depth chosen so that q = omega^2 depth / g.
    const double water_depth = dispersion_target * kGravity / (kFullTurn * kFullTurn);
    const double wave_number = ComputeWaveNumber(1.0, water_depth, kGravity);
    EXPECT_NEAR(wave_number * water_depth, FindDispersionRoot(dispersion_target), 1e-12 * (1 + dispersion_target));
  }
}

TEST(ComputeWaveNumber, UpperEndOfTheBracket_IsAboveTheRootFor12DecadesOfTarget) {
  // The left side of the relation, x tanh x, grows with x, so it is at least q at the upper end exactly when the
  // upper end is at or above the root.
  for (int step = 0; step <= 100; ++step) {
    const double dispersion_target = 1e-6 * std::pow(10.0, 0.12 * step);
    const double upper_phase = dispersion_target + 2 * std::sqrt(dispersion_target);
    EXPECT_GE(upper_phase * std::tanh(upper_phase), dispersion_target);
  }
}

TEST(ComputeRelaxationWeight, ZoneEdges) {
  EXPECT_EQ(ComputeRelaxationWeight(0, 2, 0.01), 0.0);
  EXPECT_NEAR(ComputeRelaxationWeight(1, 2, 0.01), 0.019801326693244747, 1e-15);
  EXPECT_NEAR(ComputeRelaxationWeight(1, 2, 0.01), 1 - std::exp(-0.02), 1e-15);
  // Mid zone: ramp = 0.25 * 2 = 0.5.
  EXPECT_NEAR(ComputeRelaxationWeight(0.5, 2, 0.01), 1 - std::exp(-0.5 * 0.02), 1e-15);
  // A rate of 0 turns the zone off.
  EXPECT_EQ(ComputeRelaxationWeight(1, 0, 0.01), 0.0);
}

StokesWave BuildTestWave(double wave_height, Vec3 travel_direction) {
  const double wave_period = 1.2;  // s
  const double water_depth = 0.5;  // m
  return {
      .still_water_height = 0.5,
      .water_depth = water_depth,
      .wave_height = wave_height,
      .wave_number = ComputeWaveNumber(wave_period, water_depth, kGravity),
      .angular_frequency = kFullTurn / wave_period,
      .phase_at_origin = 0.3,
      .travel_direction = travel_direction,
  };
}

TEST(ComputeStokesWave, ZeroHeight_IsStillWaterAtRest) {
  const StokesWave wave = BuildTestWave(0, {.x = 1, .y = 0, .z = 0});
  const OpenSeaWaveAtPoint at_point = ComputeStokesWave(wave, {.x = 0.3, .y = -0.2, .z = 0.4}, 1.7);
  EXPECT_EQ(at_point.surface_height, 0.5);
  EXPECT_EQ(at_point.velocity.x, 0.0);
  EXPECT_EQ(at_point.velocity.y, 0.0);
  EXPECT_EQ(at_point.velocity.z, 0.0);
}

TEST(ComputeStokesWave, SteepWave_FollowsSecondOrderTheory) {
  const StokesWave wave = BuildTestWave(0.1, {.x = 1, .y = 0, .z = 0});
  const double amplitude = 0.05;  // m
  const double depth_tanh = std::tanh(wave.wave_number * wave.water_depth);
  const double second_harmonic_ratio =
      wave.wave_number * amplitude * (3 - depth_tanh * depth_tanh) / (4 * depth_tanh * depth_tanh * depth_tanh);
  // At phase 0 both harmonics peak: x = -0.3 / k puts k x + phase_at_origin at 0 at time 0.
  const OpenSeaWaveAtPoint crest = ComputeStokesWave(wave, {.x = -0.3 / wave.wave_number, .y = 0, .z = 0.5}, 0);
  EXPECT_NEAR(crest.surface_height, 0.5 + amplitude * (1 + second_harmonic_ratio), 1e-14);
  // Half a period later the first harmonic flips and the second does not.
  const OpenSeaWaveAtPoint trough = ComputeStokesWave(wave, {.x = -0.3 / wave.wave_number, .y = 0, .z = 0.5}, 0.6);
  EXPECT_NEAR(trough.surface_height, 0.5 - amplitude * (1 - second_harmonic_ratio), 1e-14);
  // Over 16 equal phase steps the first and second harmonics average out of the horizontal velocity at the bed;
  // what remains is the return current -(A^2 omega / (2 depth tanh(k depth))): no net water flows with the wave.
  double mean_bed_velocity = 0;
  for (int step = 0; step < 16; ++step) {
    const double time = 1.2 * step / 16;  // s
    mean_bed_velocity += ComputeStokesWave(wave, {.x = 0, .y = 0, .z = 0}, time).velocity.x / 16;
  }
  const double expected_return_current =
      -amplitude * amplitude * wave.angular_frequency / (2 * wave.water_depth * depth_tanh);
  EXPECT_NEAR(mean_bed_velocity, expected_return_current, 1e-12);
  EXPECT_LT(expected_return_current, -1e-3);
}

// The second-order velocity (m/s) along x and z of the test wave at x = -0.3 / k, written with cosh and sinh. The
// phase there is -omega time, because phase_at_origin is 0.3. The bed is at height 0.
struct SecondOrderVelocity {
  double horizontal;
  double vertical;
};

// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: the height (m) and the time (s) have different units, and the names say which is which.
SecondOrderVelocity ComputeSecondOrderVelocity(const StokesWave& wave, double height_above_bed, double time) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  const double amplitude = 0.5 * wave.wave_height;  // m
  const double wave_number = wave.wave_number;  // 1/m
  const double angular_frequency = wave.angular_frequency;  // rad/s
  const double depth_sinh = std::sinh(wave_number * wave.water_depth);
  const double depth_tanh = std::tanh(wave_number * wave.water_depth);
  const double return_current = -amplitude * amplitude * angular_frequency / (2 * wave.water_depth * depth_tanh);
  const double second_order_scale = 0.75 * amplitude * amplitude * angular_frequency * wave_number
      / (depth_sinh * depth_sinh * depth_sinh * depth_sinh);
  const double phase = -angular_frequency * time;  // rad
  const double bed_phase = wave_number * height_above_bed;  // rad
  return {
      .horizontal = return_current + amplitude * angular_frequency * std::cosh(bed_phase) / depth_sinh * std::cos(phase)
          + second_order_scale * std::cosh(2 * bed_phase) * std::cos(2 * phase),
      .vertical = amplitude * angular_frequency * std::sinh(bed_phase) / depth_sinh * std::sin(phase)
          + second_order_scale * std::sinh(2 * bed_phase) * std::sin(2 * phase),
  };
}

TEST(ComputeStokesWave, SteepWave_VelocityFollowsSecondOrderTheory) {
  const StokesWave wave = BuildTestWave(0.1, {.x = 1, .y = 0, .z = 0});
  // Two phases (time 0 and 0.2 s) and three heights above the bed: the second harmonic is 5 percent of the first
  // there, so a wrong factor, power or sign shows far above 1e-12 m/s.
  for (const double time : {0.0, 0.2}) {
    for (const double height_above_bed : {0.0, 0.25, 0.5}) {  // m
      const SecondOrderVelocity expected = ComputeSecondOrderVelocity(wave, height_above_bed, time);
      const OpenSeaWaveAtPoint at_point =
          ComputeStokesWave(wave, {.x = -0.3 / wave.wave_number, .y = 0, .z = height_above_bed}, time);
      EXPECT_NEAR(at_point.velocity.x, expected.horizontal, 1e-12);
      EXPECT_NEAR(at_point.velocity.z, expected.vertical, 1e-12);
    }
  }
}

TEST(ComputeStokesWave, PointsOutsideTheWater_TakeTheEdgeVelocity) {
  const StokesWave wave = BuildTestWave(0.1, {.x = 0.6, .y = 0.8, .z = 0});
  const OpenSeaWaveAtPoint at_surface = ComputeStokesWave(wave, {.x = 0.2, .y = 0.1, .z = 0.5}, 0.4);
  const OpenSeaWaveAtPoint above_surface = ComputeStokesWave(wave, {.x = 0.2, .y = 0.1, .z = 0.9}, 0.4);
  EXPECT_EQ(above_surface.velocity.x, at_surface.velocity.x);
  EXPECT_EQ(above_surface.velocity.z, at_surface.velocity.z);
  const OpenSeaWaveAtPoint at_bed = ComputeStokesWave(wave, {.x = 0.2, .y = 0.1, .z = 0.0}, 0.4);
  const OpenSeaWaveAtPoint below_bed = ComputeStokesWave(wave, {.x = 0.2, .y = 0.1, .z = -0.7}, 0.4);
  EXPECT_EQ(below_bed.velocity.x, at_bed.velocity.x);
  EXPECT_EQ(below_bed.velocity.z, at_bed.velocity.z);
  // The bed has no vertical velocity.
  EXPECT_NEAR(at_bed.velocity.z, 0.0, 1e-15);
}

}  // namespace
}  // namespace fluidity::pressure
