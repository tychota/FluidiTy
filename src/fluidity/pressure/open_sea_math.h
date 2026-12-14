// The open-sea wave at a point, and the two numbers that drive it: the wave number and the relaxation weight.
//
// Purpose: give the one place that turns the settings of a wave into its surface height and water velocity at a
//   point and a time, the one solver of the dispersion relation, and the one weight that pulls the water of a zone
//   toward a target.
//
// Idea: a regular wave in water of finite depth travels at a speed that depends on its period and the depth. Its
//   angular frequency omega obeys omega^2 = g k tanh(k depth), which fixes the wave number k. With x = k depth and
//   q = omega^2 depth / g this reads x tanh x = q. The left side starts at 0 and only grows, and it stays below x and
//   below x^2, so the root is at least q and at least sqrt(q). The upper end u = q + 2 sqrt(q) of the interval is
//   above the root for every q: tanh x >= x / (1 + x) for x >= 0, so u tanh u >= u^2 / (1 + u), and
//   u^2 - q (1 + u) = 2 q sqrt(q) + 3 q > 0 gives u tanh u > q. For small q the root is near sqrt(q) (shallow
//   water) and for large q it is near q (deep water). 64 bisections of [0, u] give the root. The deep-water
//   k = omega^2 / g is wrong at the depth of a scene: use the root of this relation.
//   The wave is a second-order Stokes wave. Its first harmonic has the surface height (H / 2) cos(phase) and the
//   horizontal velocity (H / 2) omega cosh(k (z + depth)) / sinh(k depth) cos(phase), with z the height above the
//   still water. The second harmonic and a return current are added so that no net water flows with the wave.
//   phase = k (travel_direction . position) - omega time + phase_at_origin.
//   A zone near a side of the domain pulls the water toward a target by the weight
//   1 - exp(-ramp pull_rate dt), where ramp = x^2 (3 - 2x) rises smoothly from 0 at the inner edge of the zone
//   (x = 0) to 1 at the side (x = 1).
//
// Words:
//   wave number  k, the angle the phase advances per metre along the travel direction, in 1/m
//   still water height  the world Z of the surface when no wave runs, in m
//   zone position  x, 0 at the inner edge of a relaxation zone and 1 at the domain side
// Owns:    OpenSeaWaveAtPoint, StokesWave, kMaxSecondHarmonicRatio, ComputeWaveNumber, ComputeSecondHarmonicRatio,
//          ComputeRelaxationWeight, ComputeStokesWave
// Uses:    Vec3 (base/vec3.h), math::Tanh, math::Sinh, math::Cosh, math::Exp, math::Expm1, math::Cos, math::Sin,
//          math::Sqrt, math::IsFinite (base/scalar_math.h), FLUIDITY_CPU_AND_GPU (base/cpu_and_gpu.h)
// Used by: BuildOpenSea, ComputeOpenSeaWave and ApplyOpenSeaRelaxation (pressure/open_sea.h)
// Read:    docs/method-paper/fluidity-method.typ <sec-pressure>

#pragma once

#include <cassert>

#include "fluidity/base/cpu_and_gpu.h"
#include "fluidity/base/scalar_math.h"
#include "fluidity/base/vec3.h"

namespace fluidity::pressure {

// No unit. The largest ratio of the second harmonic's height to the first's that the weakly nonlinear model keeps
// to. A steeper wave is outside the model.
inline constexpr double kMaxSecondHarmonicRatio = 0.25;

// The surface height and the water velocity of a wave at one point and time.
struct OpenSeaWaveAtPoint {
  double surface_height = 0;  // m, world Z.
  Vec3 velocity{};  // m/s, world, the water's velocity at the point.
};

// The plain coefficients of a wave that ReadyOpenSea holds and ComputeStokesWave reads.
struct StokesWave {
  double still_water_height;  // m, world Z of the surface when no wave runs.
  double water_depth;  // m, positive. The bed is at still_water_height - water_depth.
  double wave_height;  // m, crest to trough of the first harmonic, not negative.
  double wave_number;  // 1/m, positive. The root of the dispersion relation for the period and depth.
  double angular_frequency;  // rad/s, positive, 2 pi / wave_period.
  double phase_at_origin;  // rad, the phase at the world origin at time 0. BuildOpenSea reduces it to [-pi, pi].
  Vec3 travel_direction;  // No unit, a horizontal unit vector (z = 0), world.
};

// Finds the wave number k of a wave of one period in water of one depth: the root of omega^2 = g k tanh(k depth),
// omega = 2 pi / wave_period. It solves x tanh x = q for x = k depth, q = omega^2 depth / g, by 64 bisections in
// [0, q + 2 sqrt(q)], and divides by the depth.
// Requires: wave_period (s), water_depth (m) and gravity (m/s2) are finite and positive, and q is finite and
//   positive.
// Returns: k in 1/m. In doubles the bracket stops shrinking at one ulp of x, so x is off by about one ulp of x plus
//   the effect of the rounding of Tanh.
// Example: wave_period 1.2 s, water_depth 0.5 m, gravity 9.81 m/s2 gives q = 1.397, x = 1.534, k = 3.07 1/m. Deep
//   water would give k = omega^2 / g = 2.79 1/m instead, which is wrong at this depth.
// clang-tidy: the period, the depth and the gravity are three quantities of different units, and the names say which is
// which.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
FLUIDITY_CPU_AND_GPU inline double ComputeWaveNumber(double wave_period, double water_depth, double gravity) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  assert(math::IsFinite(wave_period) && wave_period > 0);
  assert(math::IsFinite(water_depth) && water_depth > 0);
  assert(math::IsFinite(gravity) && gravity > 0);
  constexpr double kFullTurn = 6.283185307179586;  // 2 pi, rad
  const double angular_frequency = kFullTurn / wave_period;
  const double dispersion_target = angular_frequency * (angular_frequency / gravity) * water_depth;
  double lower_phase = 0;
  double upper_phase = dispersion_target + 2 * math::Sqrt(dispersion_target);
  for (int bisection = 0; bisection < 64; ++bisection) {
    const double middle_phase = 0.5 * (lower_phase + upper_phase);
    if (middle_phase * math::Tanh(middle_phase) < dispersion_target) {
      lower_phase = middle_phase;
    } else {
      upper_phase = middle_phase;
    }
  }
  return 0.5 * (lower_phase + upper_phase) / water_depth;
}

// Computes the ratio of the second harmonic's height to the first's: (k A / s) / s / s * (3 - s^2) / 4, with
// A = wave_height / 2 and s = tanh(wave_number water_depth). It is 0 for a wave of height 0.
// Requires: wave_number (1/m), water_depth (m) positive and finite, wave_height (m) finite and not negative.
// Returns: no unit. BuildOpenSea fails a wave whose ratio is above kMaxSecondHarmonicRatio.
// Example: wave_height 0 gives 0.
// clang-tidy: the wave number, the depth and the height are three quantities of different units, and the names say
// which is which.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
FLUIDITY_CPU_AND_GPU inline double
ComputeSecondHarmonicRatio(double wave_number, double water_depth, double wave_height) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  assert(math::IsFinite(wave_number) && wave_number > 0);
  assert(math::IsFinite(water_depth) && water_depth > 0);
  assert(math::IsFinite(wave_height) && wave_height >= 0);
  const double amplitude = 0.5 * wave_height;
  if (amplitude == 0) {
    return 0;
  }
  const double depth_tanh = math::Tanh(wave_number * water_depth);
  return (wave_number * amplitude / depth_tanh) / depth_tanh / depth_tanh * (3 - depth_tanh * depth_tanh) / 4;
}

// Computes the weight that pulls a velocity toward its target in one step: 1 - exp(-ramp pull_rate step_duration),
// with ramp = x^2 (3 - 2x) for the zone position x. The new velocity is velocity + weight (target - velocity).
// Requires: zone_position in [0, 1] (no unit), pull_rate (1/s) and step_duration (s) finite and not negative.
// Returns: the weight in [0, 1), no unit. 0 at the inner edge of the zone and when pull_rate is 0.
// Example: zone_position 1, pull_rate 2 1/s, step_duration 0.01 s gives 1 - exp(-0.02) = 0.019801326693244747.
// clang-tidy: the zone position, the pull rate and the step duration are three quantities of different units, and the
// names say which is which.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
FLUIDITY_CPU_AND_GPU inline double
ComputeRelaxationWeight(double zone_position, double pull_rate, double step_duration) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  assert(math::IsFinite(zone_position) && zone_position >= 0 && zone_position <= 1);
  assert(math::IsFinite(pull_rate) && pull_rate >= 0);
  assert(math::IsFinite(step_duration) && step_duration >= 0);
  const double ramp = zone_position * zone_position * (3 - 2 * zone_position);
  return -math::Expm1(-ramp * pull_rate * step_duration);
}

// Computes the surface height and the water velocity of a second-order wave in finite depth, with its return
// current, at a point and a time. The height is still_water_height + A cos(phase) + A r cos(2 phase), with
// A = wave_height / 2 and r the ratio of ComputeSecondHarmonicRatio. The velocity points along travel_direction,
// plus a vertical part. Points above the still water height or below the bed take the velocity at the still water
// height or the bed. A wave of height 0 gives the still water height and zero velocity.
// Requires: every field of `wave` finite, depth, wave number and angular frequency positive, wave_height not
//   negative, travel_direction a horizontal unit vector. position (m, world) and time (s) are finite.
// Returns: the height in m, world Z, and the velocity in m/s, world. A huge position or time can overflow the
//   phase to a non-finite result; the caller checks.
// Precision: the plain phase k (d . position) - omega time + phase_at_origin is not reduced to one turn; its
//   rounding grows with the size of the position and the time (BuildOpenSea reduces phase_at_origin once, exactly),
//   and Cos and Sin differ in the last bits between the CPU and the GPU.
// Example: wave_height 1e-6 m, depth 0.5 m, still_water_height 0.5 m at phase 0 gives a surface height of
//   0.5 + 0.5e-6 m.
FLUIDITY_CPU_AND_GPU inline OpenSeaWaveAtPoint ComputeStokesWave(const StokesWave& wave, Vec3 position, double time) {
  assert(math::IsFinite(wave.wave_number) && wave.wave_number > 0);
  assert(math::IsFinite(wave.water_depth) && wave.water_depth > 0);
  assert(math::IsFinite(wave.wave_height) && wave.wave_height >= 0);
  const double amplitude = 0.5 * wave.wave_height;
  if (amplitude == 0) {
    return {.surface_height = wave.still_water_height, .velocity = Vec3{}};
  }
  const double travel_distance = math::Dot(wave.travel_direction, position);
  const double phase = wave.wave_number * travel_distance - wave.angular_frequency * time + wave.phase_at_origin;
  const double phase_cosine = math::Cos(phase);
  const double phase_sine = math::Sin(phase);
  const double double_phase_cosine = phase_cosine * phase_cosine - phase_sine * phase_sine;
  const double double_phase_sine = 2 * phase_sine * phase_cosine;

  // Depths as dimensionless phases: 'below' counts from the surface down, 'above' from the bed up. The velocity
  // factors cosh(k z_bed) / sinh(k d) are written with the large exponential e^(-k d) factored out, so a deep
  // wave does not overflow.
  const double height_above_bed = position.z - (wave.still_water_height - wave.water_depth);
  const double clamped_height_above_bed = math::Min(math::Max(height_above_bed, 0.0), wave.water_depth);
  const double depth_phase = wave.wave_number * wave.water_depth;
  const double phase_above_bed = wave.wave_number * clamped_height_above_bed;
  const double phase_below_surface = depth_phase - phase_above_bed;
  const double depth_tanh = math::Tanh(depth_phase);
  const double scaled_depth_sinh = -math::Expm1(-2 * depth_phase);  // 2 sinh(k d) e^(-k d)
  const double amplitude_speed = amplitude * wave.angular_frequency;  // m/s
  const double first_scale = math::Exp(-phase_below_surface);
  const double reflected_first = math::Exp(-2 * phase_above_bed);
  const double reflected_second = reflected_first * reflected_first;
  const double first_velocity = amplitude_speed / scaled_depth_sinh * first_scale;  // m/s
  const double second_velocity = 6 * amplitude_speed * (amplitude * wave.wave_number) * math::Exp(-2 * depth_phase)
      / (scaled_depth_sinh * scaled_depth_sinh * scaled_depth_sinh * scaled_depth_sinh) * first_scale
      * first_scale;  // m/s
  const double return_current = -0.5 * amplitude_speed * (amplitude / wave.water_depth) / depth_tanh;  // m/s
  const double horizontal_velocity = return_current + first_velocity * (1 + reflected_first) * phase_cosine
      + second_velocity * (1 + reflected_second) * double_phase_cosine;
  const double vertical_velocity = first_velocity * -math::Expm1(-2 * phase_above_bed) * phase_sine
      + second_velocity * -math::Expm1(-4 * phase_above_bed) * double_phase_sine;
  const double second_harmonic_height =
      amplitude * ComputeSecondHarmonicRatio(wave.wave_number, wave.water_depth, wave.wave_height);
  return {
      .surface_height =
          wave.still_water_height + amplitude * phase_cosine + second_harmonic_height * double_phase_cosine,
      .velocity = {
          .x = wave.travel_direction.x * horizontal_velocity,
          .y = wave.travel_direction.y * horizontal_velocity,
          .z = vertical_velocity,
      },
  };
}

}  // namespace fluidity::pressure
