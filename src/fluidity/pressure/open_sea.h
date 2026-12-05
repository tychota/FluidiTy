// The open-sea wave of a scene: its checked settings and its wave at a point.
//
// Purpose: check the settings of the open sea once, solve its wave number once, give the wave's surface height and
//   water velocity at any point and time, and pull the face velocities inside the two zones toward the wave or toward
//   rest.
//
// Idea: a scene can send a regular wave in at one side of the domain box and calm the water at another side. The
//   settings name the wave, the two sides, the width of each zone measured into the domain from its side, and how
//   fast each zone pulls the water toward its target. BuildOpenSea checks them, solves the dispersion relation for
//   the wave number and keeps the plain wave coefficients in a ReadyOpenSea. A ReadyOpenSea is a value: copy it to
//   hand the wave to another stage. ApplyOpenSeaRelaxation then moves each face piece inside a zone toward its
//   target: the wave's velocity at the face, or zero at the outlet. The zone position of a face runs along the axis of
//   the zone's side (X for the left and right sides, Y for the front and back, Z for the bottom and top), from 0 at
//   the zone's inner edge to 1 at the side. The target is the wave's velocity at the face's centre, taken along the
//   face's own axis, so a face of any axis is relaxed. The relaxation runs on the processor of the grid; its per-face
//   step is shared by both processors (pressure/open_sea_relaxation_steps.h) and its GPU half is private to the module.
//
// Words:
//   open-sea zone  the strip of the domain beside open_sea_side where the water is pulled toward the wave
//   outlet zone    the strip beside outlet_side where the water is pulled toward rest
// Owns:    OpenSeaWave, OpenSeaSettings, ReadyOpenSea, BuildOpenSea, ComputeOpenSeaWave, ApplyOpenSeaRelaxation
// Uses:    CPU-only guard (base/cpu_only.h), DomainBox, DomainSide (contact/solid_shapes.h), Vec3 (base/vec3.h),
//          StaggeredGrid (grid/staggered_grid.h), CellBlockRange (grid/grid_ids.h), FaceValues (grid/grid_values.h),
//          PressureFailure (pressure/pressure_error.h), StokesWave, OpenSeaWaveAtPoint, ComputeStokesWave
//          (pressure/open_sea_math.h)
// Implementation uses: OpenSeaRelaxationCall, ApplyRelaxationAt (pressure/open_sea_relaxation_steps.h), the GPU half
//          (pressure/open_sea_relaxation_gpu.h), CheckCanRunOn (base/check_can_run_on.h), CheckGridVersion
//          (grid/grid_values.h), ToPressureFailure (pressure/failure_mapping.h)
// Used by: the step's wave driving stage, and the scene builder that reads the settings
// Read:    docs/method-paper/fluidity-method.typ <sec-pressure>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <expected>

#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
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
//   is above kMaxSecondHarmonicRatio (magnitude = the ratio, limit = kMaxSecondHarmonicRatio). kNotFinite when q
//   is outside the normal range of doubles, or the wave number or the harmonic ratio is not finite (a period or
//   depth beyond the range of the formulas).
// Example: a wave of height 0.1 m and period 1.2 s in water 0.5 m deep gives wave number 3.07 1/m.
std::expected<ReadyOpenSea, PressureFailure> BuildOpenSea(const OpenSeaSettings& settings, double gravity);

// Computes the wave's surface height (m, world Z) and water velocity (m/s, world) at a point and a time, from the
// wave of ReadyOpenSea. It calls ComputeStokesWave.
// Requires: position (m, world) and time (s) finite.
// Returns: see ComputeStokesWave. A huge position or time can give a non-finite result; the caller checks.
OpenSeaWaveAtPoint ComputeOpenSeaWave(const ReadyOpenSea& open_sea, Vec3 position, double time);

// Pulls the face velocities of the faces of `blocks` that lie inside the two zones toward the wave (open-sea zone) or
// toward rest (outlet zone), on the processor of `grid`.
//
// Method: for each face place of the blocks that holds a face piece, in ascending place, the zone position x of its
//   centre is found along the axis of each zone's side: 0 at the zone's inner edge, 1 at the domain side, and the
//   place is in the zone when x is above 0 and the zone's pull rate is above 0 (the open-sea zone is tried first). With
//   ramp = x^2 (3 - 2x) and w = 1 - exp(-ramp pull_rate step_duration), the velocity becomes velocity + w (target -
//   velocity). The target is the part, along the face's own axis, of the wave's velocity at the face centre and at
//   step_end_time (open-sea zone), or 0 (outlet zone). A place that holds no face piece, and a face outside both zones,
//   keeps its velocity. A zone with pull rate 0 is off: the wave is not read for it. Each face is written once, from
//   its own velocity, so the result does not depend on the order of the faces or the threads.
// Units: step_end_time and step_duration in s; velocity in m/s, the liquid set's face velocity.
// Example: a face centre 0.05 m inside the inner edge of a zone 0.2 m wide, pull rate 3 1/s and step 0.01 s has x =
//   0.25, ramp 0.15625 and w = 1 - exp(-0.0046875) = 0.0046765. A face at the side has x = 1 and w = 1 - exp(-0.03).
// Requires: `velocity` and `grid` are on one processor, and `velocity` is bound to `grid`.
// Fails: kRunOnCallFailed   `velocity` is not on the processor of `grid`, that processor cannot run, or a GPU call
//                           failed
//        kBadInput          step_end_time is not finite, step_duration is not finite or is negative, or `blocks` is
//                           not inside the grid's blocks
//        kWrongGridVersion  `velocity` is bound to another grid version, or to another number of blocks than `grid`
//        kNotFinite         the new velocity of a face is not finite: the wave at it is not (a huge end time), or its
//                           own velocity is not. face_piece_index is the lowest such place, on either processor
//        kInternalFault     the GPU half read a state that names no failing face, or a lower-level call failed in a way
//                           no input causes
//        kOutOfMemory       the GPU half could not allocate its 48-byte GPU state (magnitude 48)
//        On failure `velocity` holds unspecified values in the faces of `blocks`.
std::expected<void, PressureFailure> ApplyOpenSeaRelaxation(
    const ReadyOpenSea& open_sea,
    const grid::StaggeredGrid& grid,
    grid::CellBlockRange blocks,
    double step_end_time,
    double step_duration,
    grid::FaceValues<double>& velocity
);

}  // namespace fluidity::pressure
