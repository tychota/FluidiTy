// The pressure law of a liquid: how its volume and density answer a pressure.
//
// Purpose: give the one place that turns the pressure a liquid carries, above the atmosphere, into its volume ratio,
//   its density and its bulk stiffness.
//
// Idea: a liquid shrinks a little under pressure. Three laws say how much. kCannotBeSqueezed keeps the volume fixed.
//   kSteadyStiffness has p = -K0 ln(volume_ratio), so its stiffness stays K0 at every pressure (textbook: Hencky).
//   kStiffensUnderPressure has p = (K0 / 7) (volume_ratio^-7 - 1), so its stiffness K0 + 7 p grows with the pressure
//   (textbook: Tait, exponent 7). K0 = rest_density rest_sound_speed^2 is the stiffness at zero pressure above the
//   atmosphere. A liquid with an infinite rest sound speed cannot be squeezed whatever its kind says. A
//   kCannotBeSqueezed law ignores its rest sound speed, so materials may leave it at 0.
//   Precision: the plain formulas are used. The log1p and expm1 paths that keep digits near zero pressure are not
//   ported, because the lost digits are far below what the pressure equations resolve.
//
// Owns:    PressureLawKind, PressureLaw, PressureLawState, ComputePressureLawState
// Uses:    PressureError (pressure/pressure_error.h), math::Exp, math::Pow, math::IsFinite (base/scalar_math.h),
//          FLUIDITY_CPU_AND_GPU (base/cpu_and_gpu.h)
// Used by: the pressure equations, which read the density and the bulk stiffness of each liquid cell
// Read:    docs/method-paper/fluidity-method.typ <sec-pressure>

#pragma once

#include <cstdint>

#include "fluidity/base/cpu_and_gpu.h"
#include "fluidity/base/scalar_math.h"
#include "fluidity/pressure/pressure_error.h"

namespace fluidity::pressure {

// How a liquid's volume answers a pressure.
enum class PressureLawKind : std::uint8_t {
  kCannotBeSqueezed,  // Incompressible.
  kSteadyStiffness,  // p = -K0 ln(volume_ratio). Textbook: Hencky.
  kStiffensUnderPressure,  // p = (K0 / 7) (volume_ratio^-7 - 1). Textbook: Tait, exponent 7.
};

// A liquid's pressure law.
struct PressureLaw {
  PressureLawKind kind = PressureLawKind::kCannotBeSqueezed;
  double rest_density = 0;  // kg/m3 at zero pressure above the atmosphere.
  // m/s. K0 = rest_density * rest_sound_speed^2. Infinity: cannot be squeezed.
  // kCannotBeSqueezed ignores it.
  double rest_sound_speed = 0;
};

// What a pressure law gives at one pressure.
struct PressureLawState {
  double volume_ratio = 1;  // No unit. Current volume over rest volume. Textbook: J.
  double density = 0;  // kg/m3.
  double bulk_stiffness = 0;  // Pa, pressure per unit of relative volume loss at this pressure. Textbook: K.
};

// Computes the volume ratio, the density and the bulk stiffness of a liquid at a pressure.
//
// Method: with K0 = rest_density rest_sound_speed^2 (Pa),
//   kSteadyStiffness: volume_ratio = exp(-p / K0); bulk_stiffness = K0.
//   kStiffensUnderPressure: bulk_stiffness = K0 + 7 p; volume_ratio = (bulk_stiffness / K0)^(-1/7). The stiffness
//     is not K0 except at p = 0.
//   kCannotBeSqueezed, or an infinite rest_sound_speed: volume_ratio = 1; bulk_stiffness = infinity.
//   density = rest_density / volume_ratio. The Tait stiffness is formed as K0 + 7 p, with no division by 7, so a
//   pressure of exactly -K0 / 7 gives a stiffness of exactly 0 and is out of range.
// Requires: state is not null. pressure_above_atmosphere is in Pa.
// Returns: kNone and writes *state; kBadInput when pressure_above_atmosphere is not finite, rest_density is not
//   finite and positive, rest_sound_speed of a squeezable kind is NaN or not positive, or K0 is not finite and
//   positive; kPressureLawOutOfRange when kStiffensUnderPressure gets a pressure at or below -K0 / 7; kNotFinite
//   when a result is not finite and positive. On an error *state is not written.
// Example: rest_density 1000 kg/m3 and rest_sound_speed 1500 m/s give K0 = 2.25e9 Pa. kSteadyStiffness at 1e7 Pa
//   gives volume_ratio = exp(-1e7 / 2.25e9) and bulk_stiffness 2.25e9 Pa.
// Read: docs/method-paper/fluidity-method.typ <sec-pressure>
FLUIDITY_CPU_AND_GPU inline PressureError
ComputePressureLawState(const PressureLaw& law, double pressure_above_atmosphere, PressureLawState* state) {
  // No tables: GPU code cannot read a namespace-scope array, and this function needs none.
  if (state == nullptr) {
    return PressureError::kBadInput;
  }
  const bool kind_is_known = law.kind == PressureLawKind::kCannotBeSqueezed
      || law.kind == PressureLawKind::kSteadyStiffness || law.kind == PressureLawKind::kStiffensUnderPressure;
  const bool density_is_usable = math::IsFinite(law.rest_density) && law.rest_density > 0;
  // Infinity is allowed: it names a liquid that cannot be squeezed. NaN fails the comparison. A law that cannot be
  // squeezed ignores the sound speed.
  const bool sound_speed_is_usable = law.kind == PressureLawKind::kCannotBeSqueezed || law.rest_sound_speed > 0;
  if (!kind_is_known || !density_is_usable || !sound_speed_is_usable || !math::IsFinite(pressure_above_atmosphere)) {
    return PressureError::kBadInput;
  }
  constexpr double kTaitExponent = 7;  // no unit
  const bool cannot_be_squeezed =
      law.kind == PressureLawKind::kCannotBeSqueezed || law.rest_sound_speed == math::kPositiveInfinity;
  double volume_ratio = 1;
  double bulk_stiffness = math::kPositiveInfinity;
  if (!cannot_be_squeezed) {
    const double rest_stiffness = law.rest_density * law.rest_sound_speed * law.rest_sound_speed;  // Pa, K0
    if (!math::IsFinite(rest_stiffness) || !(rest_stiffness > 0)) {
      return PressureError::kBadInput;
    }
    if (law.kind == PressureLawKind::kSteadyStiffness) {
      volume_ratio = math::Exp(-pressure_above_atmosphere / rest_stiffness);
      bulk_stiffness = rest_stiffness;
    } else {
      bulk_stiffness = rest_stiffness + kTaitExponent * pressure_above_atmosphere;
      if (!(bulk_stiffness > 0)) {
        return PressureError::kPressureLawOutOfRange;
      }
      volume_ratio = math::Pow(bulk_stiffness / rest_stiffness, -1 / kTaitExponent);
    }
  }
  const double density = law.rest_density / volume_ratio;
  const bool volume_ratio_is_usable = math::IsFinite(volume_ratio) && volume_ratio > 0;
  const bool density_result_is_usable = math::IsFinite(density) && density > 0;
  if (!volume_ratio_is_usable || !density_result_is_usable || !(bulk_stiffness > 0)) {
    return PressureError::kNotFinite;
  }
  state->volume_ratio = volume_ratio;
  state->density = density;
  state->bulk_stiffness = bulk_stiffness;
  return PressureError::kNone;
}

}  // namespace fluidity::pressure
