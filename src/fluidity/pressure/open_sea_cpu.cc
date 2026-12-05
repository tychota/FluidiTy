#include <cmath>
#include <expected>
#include <numbers>

#include "fluidity/base/scalar_math.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/pressure/open_sea.h"
#include "fluidity/pressure/open_sea_math.h"
#include "fluidity/pressure/pressure_error.h"

namespace fluidity::pressure {
namespace {

PressureFailure MakeFailure(PressureError error, double magnitude = 0, double limit = 0) {
  return {.error = error, .magnitude = magnitude, .limit = limit};
}

bool IsFiniteVec3(Vec3 vector) {
  return math::IsFinite(vector.x) && math::IsFinite(vector.y) && math::IsFinite(vector.z);
}

bool AreAllNumbersFinite(const OpenSeaSettings& settings, double gravity) {
  const OpenSeaWave& wave = settings.wave;
  return math::IsFinite(gravity) && math::IsFinite(wave.still_water_height) && math::IsFinite(wave.water_depth)
      && math::IsFinite(wave.wave_height) && math::IsFinite(wave.wave_period) && math::IsFinite(wave.phase_at_origin)
      && IsFiniteVec3(wave.travel_direction) && IsFiniteVec3(settings.domain_box.low_corner)
      && IsFiniteVec3(settings.domain_box.high_corner) && math::IsFinite(settings.open_sea_zone_width)
      && math::IsFinite(settings.outlet_zone_width) && math::IsFinite(settings.open_sea_pull_rate)
      && math::IsFinite(settings.outlet_pull_rate);
}

bool AreRangesValid(const OpenSeaSettings& settings, double gravity) {
  const OpenSeaWave& wave = settings.wave;
  const Vec3 low_corner = settings.domain_box.low_corner;
  const Vec3 high_corner = settings.domain_box.high_corner;
  const bool is_wave_in_range = wave.water_depth > 0 && wave.wave_height >= 0 && wave.wave_period > 0 && gravity > 0;
  const bool is_box_in_order =
      low_corner.x < high_corner.x && low_corner.y < high_corner.y && low_corner.z < high_corner.z;
  const bool are_zones_in_range = settings.open_sea_zone_width > 0 && settings.outlet_zone_width > 0
      && settings.open_sea_pull_rate >= 0 && settings.outlet_pull_rate >= 0
      && settings.open_sea_side != settings.outlet_side;
  return is_wave_in_range && is_box_in_order && are_zones_in_range;
}

}  // namespace

std::expected<ReadyOpenSea, PressureFailure> BuildOpenSea(const OpenSeaSettings& settings, double gravity) {
  if (!AreAllNumbersFinite(settings, gravity) || !AreRangesValid(settings, gravity)) {
    return std::unexpected(MakeFailure(PressureError::kBadInput));
  }
  const OpenSeaWave& wave = settings.wave;
  const bool is_direction_horizontal = wave.travel_direction.z == 0;
  const double direction_length = std::hypot(wave.travel_direction.x, wave.travel_direction.y);
  if (!is_direction_horizontal || !(direction_length > 0) || !math::IsFinite(direction_length)) {
    return std::unexpected(MakeFailure(PressureError::kBadInput));
  }

  constexpr double kFullTurn = 2 * std::numbers::pi;  // rad
  const double angular_frequency = kFullTurn / wave.wave_period;  // rad/s
  const double dispersion_target = angular_frequency * (angular_frequency / gravity) * wave.water_depth;
  if (!std::isnormal(dispersion_target)) {
    return std::unexpected(MakeFailure(PressureError::kNotFinite));
  }
  const double wave_number = ComputeWaveNumber(wave.wave_period, wave.water_depth, gravity);
  if (!std::isnormal(wave_number)) {
    return std::unexpected(MakeFailure(PressureError::kNotFinite));
  }
  const double harmonic_ratio = ComputeSecondHarmonicRatio(wave_number, wave.water_depth, wave.wave_height);
  // The ratio is not finite when the wave number or the depth is far outside the formulas.
  if (!math::IsFinite(harmonic_ratio)) {
    return std::unexpected(MakeFailure(PressureError::kNotFinite));
  }
  if (harmonic_ratio > kMaxSecondHarmonicRatio) {
    return std::unexpected(MakeFailure(PressureError::kBadInput, harmonic_ratio, kMaxSecondHarmonicRatio));
  }

  OpenSeaSettings ready_settings = settings;
  ready_settings.wave.travel_direction = {
      .x = wave.travel_direction.x / direction_length,
      .y = wave.travel_direction.y / direction_length,
      .z = 0,
  };
  const StokesWave stokes_wave = {
      .still_water_height = wave.still_water_height,
      .water_depth = wave.water_depth,
      .wave_height = wave.wave_height,
      .wave_number = wave_number,
      .angular_frequency = angular_frequency,
      .phase_at_origin = std::remainder(wave.phase_at_origin, kFullTurn),
      .travel_direction = ready_settings.wave.travel_direction,
  };
  return ReadyOpenSea(ready_settings, stokes_wave);
}

OpenSeaWaveAtPoint ComputeOpenSeaWave(const ReadyOpenSea& open_sea, Vec3 position, double time) {
  return ComputeStokesWave(open_sea.stokes_wave(), position, time);
}

}  // namespace fluidity::pressure
