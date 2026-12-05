// The open-sea wave of a scene: its checked settings and its wave at a point.
//
// Purpose: check the settings of the open sea once, solve its wave number once, and then give the wave's surface
//   height and water velocity at any point and time.
//
// Idea: a scene can send a regular wave in at one side of the domain box and calm the water at another side. The
//   settings name the wave, the two sides, the width of each zone measured into the domain from its side, and how
//   fast each zone pulls the water toward its target. BuildOpenSea checks them, solves the dispersion relation for
//   the wave number and keeps the plain wave coefficients in a ReadyOpenSea. A ReadyOpenSea is a value: copy it to
//   hand the wave to another stage. The relaxation of the faces inside the zones is applied by a later stage
//   that reads the settings kept here.
//
// Words:
//   open-sea zone  the strip of the domain beside open_sea_side where the water is pulled toward the wave
//   outlet zone    the strip beside outlet_side where the water is pulled toward rest
// Owns:    OpenSeaWave, OpenSeaSettings, ReadyOpenSea, BuildOpenSea, ComputeOpenSeaWave
// Uses:    CPU-only guard (base/cpu_only.h), DomainBox, DomainSide (contact/solid_shapes.h), Vec3 (base/vec3.h),
//          PressureFailure (pressure/pressure_error.h), StokesWave, OpenSeaWaveAtPoint, ComputeStokesWave
//          (pressure/open_sea_math.h)
// Used by: the step's wave driving stage, and the scene builder that reads the settings
// Read:    docs/method-paper/fluidity-method.typ <sec-pressure>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <expected>

#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/pressure/open_sea_math.h"
#include "fluidity/pressure/pressure_error.h"

namespace fluidity::pressure {

// The wave a scene asks for.
struct OpenSeaWave {
  double still_water_height = 0;  // m, world Z of the surface when no wave runs.
  double water_depth = 1;  // m, positive. The bed is at still_water_height - water_depth.
  double wave_height = 0;  // m, crest to trough of the first harmonic, not negative. 0 means still water.
  double wave_period = 1;  // s, positive.
  Vec3 travel_direction{.x = 1, .y = 0, .z = 0};  // Horizontal (z = 0), nonzero length, world. BuildOpenSea normalizes.
  double phase_at_origin = 0;  // rad, the phase at the world origin at time 0.
};

// The wave and its two zones.
struct OpenSeaSettings {
  OpenSeaWave wave;
  // The box whose sides the zones are measured from. low_corner below high_corner on every axis.
  contact::DomainBox domain_box;
  contact::DomainSide open_sea_side = contact::DomainSide::kLeft;  // Waves enter here.
  contact::DomainSide outlet_side = contact::DomainSide::kRight;  // Waves are calmed here. Not open_sea_side.
  double open_sea_zone_width = 1;  // m, positive, measured into the domain from open_sea_side.
  double outlet_zone_width = 1;  // m, positive, measured into the domain from outlet_side.
  double open_sea_pull_rate = 0;  // 1/s, not negative. 0 turns the open-sea zone off.
  double outlet_pull_rate = 0;  // 1/s, not negative. 0 turns the outlet zone off.
};

// Settings that BuildOpenSea has checked, and the wave number it solved. Copyable. Only BuildOpenSea makes one.
class ReadyOpenSea {
 public:
  // The settings as given, with the travel direction normalized.
  [[nodiscard]] const OpenSeaSettings& settings() const {
    return settings_;
  }

  // The plain wave coefficients: ComputeStokesWave reads them.
  [[nodiscard]] const StokesWave& stokes_wave() const {
    return stokes_wave_;
  }

 private:
  friend std::expected<ReadyOpenSea, PressureFailure> BuildOpenSea(const OpenSeaSettings& settings, double gravity);

  ReadyOpenSea(const OpenSeaSettings& settings, const StokesWave& stokes_wave)
      : settings_(settings), stokes_wave_(stokes_wave) {
  }

  OpenSeaSettings settings_;
  StokesWave stokes_wave_;
};

// Checks the settings, solves the wave number and keeps both.
// Requires: every number finite; wave_height not negative; water_depth, wave_period, gravity (m/s2), the zone
//   widths positive; the pull rates not negative; the travel direction horizontal and not zero; the domain box with
//   low_corner below high_corner on every axis; open_sea_side and outlet_side different.
// Returns: the ReadyOpenSea.
// Fails: kBadInput when a number is not finite or out of range, a side is repeated, or the wave's second harmonic
//   is above kMaxSecondHarmonicRatio (magnitude = the ratio, limit = kMaxSecondHarmonicRatio). kNotFinite when the
//   wave number or a coefficient is not finite (a period or depth beyond the range of the formulas).
// Example: a wave of height 0.1 m and period 1.2 s in water 0.5 m deep gives wave number 3.07 1/m.
std::expected<ReadyOpenSea, PressureFailure> BuildOpenSea(const OpenSeaSettings& settings, double gravity);

// Computes the wave's surface height (m, world Z) and water velocity (m/s, world) at a point and a time, from the
// wave of ReadyOpenSea. It calls ComputeStokesWave.
// Requires: position (m, world) and time (s) finite.
// Returns: see ComputeStokesWave. A huge position or time can give a non-finite result; the caller checks.
OpenSeaWaveAtPoint ComputeOpenSeaWave(const ReadyOpenSea& open_sea, Vec3 position, double time);

}  // namespace fluidity::pressure
