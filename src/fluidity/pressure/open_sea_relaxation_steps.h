// The per-face step of the open-sea relaxation: the same function runs in the CPU loop and in the GPU threads.
//
// Purpose: give each thread of the GPU half of ApplyOpenSeaRelaxation one function for its item (one face place of the
//   range), and give the CPU loop and a CPU test of every thread order the very same function, so both processors write
//   the same velocities and find the same first failure.
//
// Idea: a zone lies along one side of the domain box. Its zone position runs along the axis of that side (X for the
//   left and right sides, Y for the front and back, Z for the bottom and top): the coordinate of the face piece's
//   centre on that axis, measured from the zone's inner edge (position 0) to the domain side (position 1). A face piece
//   of any axis inside the zone moves the share w = 1 - exp(-ramp pull_rate step_duration) of the way to its target:
//   the part of the wave's velocity along the face's own axis, at the face centre and the end of the step, for the
//   open-sea zone, and 0 for the outlet zone (ComputeRelaxationWeight). A face place that holds no face piece, and a
//   face outside both zones, keeps its velocity. A face in both zones, which a scene with overlapping zones can have,
//   follows the open-sea zone when that zone is on. Each item writes only its own face place, and only when its new
//   velocity is finite, so the result does not depend on the order of the threads. The first failure is the smallest
//   failure key: the pass in the top 8 bits and, in the low 56 bits, the face place index, which is the order in which
//   the CPU loop meets them. Example: in a zone 0.2 m wide, a face centre 0.05 m inside its inner edge has zone
//   position 0.25 and ramp 0.15625.
//
// Words:
//   zone position   x, 0 at the inner edge of a zone and 1 at the domain side, along the axis of that side
//   inner edge      the coordinate along the side's axis where the zone ends inside the domain
//   relaxation item one face place of the range: item i is the face place first_block x 240 + i
// Owns:    kPassRelaxedFaces, OpenSeaZone, OpenSeaRelaxationCall, RelaxedFace, ComputeZonePosition,
//          ComputeRelaxedFace, ApplyRelaxationAt, ComputeRelaxationFailureKey, FindRelaxationFailureIfKeyMatches
// Uses:    FLUIDITY_CPU_AND_GPU (base/cpu_and_gpu.h), Axis, math::ComputeAlongAxis (base/axis.h), math::IsFinite,
//          math::Min (base/scalar_math.h), GridTables, FacePieceKind, ToAxis, ComputeFacePosition (grid/grid_tables.h),
//          CellBlockRange, FacePlaceIndex, kFacePlacesPerBlock (grid/grid_ids.h), StokesWave, OpenSeaWaveAtPoint,
//          ComputeStokesWave, ComputeRelaxationWeight (pressure/open_sea_math.h), PressureError, PressureFailure
//          (pressure/pressure_error.h), ToPressureFailureKey (pressure/pressure_status_record.h)
// Used by: the CPU half of the relaxation (pressure/open_sea_relaxation_cpu.cc), its GPU half
//          (pressure/open_sea_relaxation_gpu.cu) and the tests of the step in every thread order
// Read:    docs/method-paper/fluidity-method.typ <sec-open-sea>

#pragma once

#include <cstdint>

#include "fluidity/base/axis.h"
#include "fluidity/base/cpu_and_gpu.h"
#include "fluidity/base/scalar_math.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/pressure/open_sea_math.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_status_record.h"

namespace fluidity::pressure {

// The pass of the relaxation items, as the failure key names it.
inline constexpr std::uint32_t kPassRelaxedFaces = 1;

// One relaxation zone, in world coordinates along one axis.
struct OpenSeaZone {
  Axis axis = Axis::kX;  // The axis of the domain side the zone lies along. The zone position runs along it.
  double side_coordinate = 0;  // m, world. Where the domain side is on `axis`: zone position 1.
  double inner_coordinate = 0;  // m, world. Where the zone ends inside the domain: zone position 0.
  double pull_rate = 0;  // 1/s, not negative. 0 turns the zone off.
};

// Everything the per-item functions read and write, valid on the processor the functions run on.
struct OpenSeaRelaxationCall {
  grid::GridTables tables{};
  grid::CellBlockRange blocks{};  // The range: the faces of these blocks are relaxed.
  StokesWave wave{};  // The wave the open-sea zone pulls toward.
  OpenSeaZone open_sea_zone{};
  OpenSeaZone outlet_zone{};
  double step_end_time = 0;  // s. The time the wave's velocity is read at.
  double step_duration = 0;  // s, not negative.
  double* face_velocity = nullptr;  // m/s, by face place index of the whole grid. Read and written.
};

// The velocity of one face place after the relaxation, and whether it can be kept.
struct RelaxedFace {
  double velocity = 0;  // m/s. The velocity to write: the place's own when it lies in no zone.
  PressureError error = PressureError::kNone;  // kNone, or kNotFinite when `velocity` is not finite.
};

// Computes the zone position, in [0, 1], of a face centre at `face_coordinate` (m, world, along zone.axis): 0 at and
// inside the inner edge, 1 at the side and beyond it.
//
// Method: the signed share (face_coordinate - inner) / (side - inner) is positive exactly inside the zone, whichever
//   side of the domain the zone lies on. A zone whose width is lost in the rounding of its two coordinates (side equal
//   to inner) holds no face and gives 0.
// Example: side 0, inner 0.2, a face centre at 0.05 gives 0.75; a centre at 0.2 or above gives 0. Side 0.8, inner 0.6,
//   a centre at 0.7 gives 0.5.
FLUIDITY_CPU_AND_GPU inline double ComputeZonePosition(const OpenSeaZone& zone, double face_coordinate) noexcept {
  const double zone_extent = zone.side_coordinate - zone.inner_coordinate;
  if (zone_extent == 0) {
    return 0;
  }
  const double position = (face_coordinate - zone.inner_coordinate) / zone_extent;
  return position > 0 ? math::Min(position, 1.0) : 0;
}

// Computes the velocity of the face place `place` (below call.tables.block_count x kFacePlacesPerBlock) after the
// relaxation, reading call.face_velocity and writing nothing.
//
// Method: a place that holds no face piece keeps its velocity. Else the zone position of the face centre along the
//   axis of each zone is found; the open-sea zone is tried first, and a zone applies when its pull_rate is above 0 and
//   its zone position is above 0. The target is the part of the wave's velocity along the face's own axis
//   (open-sea zone) or 0 (outlet zone). The new velocity is velocity + w (target - velocity) with w from
//   ComputeRelaxationWeight, so a face at zone position 1 and pull_rate r moves the share 1 - exp(-r step_duration) of
//   the way. A face that lies in no zone keeps its velocity, finite or not.
// Returns the velocity, with error kNotFinite when it is not finite: the wave at the face is not finite (a huge
//   position or time), or the face's own velocity is not.
FLUIDITY_CPU_AND_GPU inline RelaxedFace
ComputeRelaxedFace(const OpenSeaRelaxationCall& call, std::uint64_t place) noexcept {
  const double own_velocity = call.face_velocity[place];
  if (call.tables.face_piece_kinds[place] == grid::FacePieceKind::kNotAPiece) {
    return {.velocity = own_velocity};
  }
  const grid::FacePlaceIndex face = {.value = static_cast<std::uint32_t>(place)};
  const Vec3 face_position = grid::ComputeFacePosition(call.tables, face);
  const double open_sea_position =
      ComputeZonePosition(call.open_sea_zone, math::ComputeAlongAxis(face_position, call.open_sea_zone.axis));
  const double outlet_position =
      ComputeZonePosition(call.outlet_zone, math::ComputeAlongAxis(face_position, call.outlet_zone.axis));
  const bool is_in_open_sea_zone = call.open_sea_zone.pull_rate > 0 && open_sea_position > 0;
  const bool is_in_outlet_zone = call.outlet_zone.pull_rate > 0 && outlet_position > 0;
  if (!is_in_open_sea_zone && !is_in_outlet_zone) {
    return {.velocity = own_velocity};
  }
  double target_velocity = 0;  // m/s
  double zone_position = outlet_position;
  double pull_rate = call.outlet_zone.pull_rate;
  if (is_in_open_sea_zone) {
    const OpenSeaWaveAtPoint wave_at_face = ComputeStokesWave(call.wave, face_position, call.step_end_time);
    target_velocity = math::ComputeAlongAxis(wave_at_face.velocity, grid::ToAxis(face));
    zone_position = open_sea_position;
    pull_rate = call.open_sea_zone.pull_rate;
  }
  const double weight = ComputeRelaxationWeight(zone_position, pull_rate, call.step_duration);
  const double relaxed_velocity = own_velocity + (weight * (target_velocity - own_velocity));
  if (!math::IsFinite(relaxed_velocity)) {
    return {.velocity = relaxed_velocity, .error = PressureError::kNotFinite};
  }
  return {.velocity = relaxed_velocity};
}

// The failure key of the relaxation item `item_in_range`: the pass kPassRelaxedFaces and the face place index of the
// whole grid, so the keys of two ranges of one grid order alike. A place index that does not fit the 56 bits gives
// kInternalFaultFailureKey.
FLUIDITY_CPU_AND_GPU inline std::uint64_t
ComputeRelaxationFailureKey(const OpenSeaRelaxationCall& call, std::uint64_t item_in_range) noexcept {
  const std::uint64_t first_place =
      std::uint64_t{call.blocks.first_block} * static_cast<std::uint64_t>(grid::kFacePlacesPerBlock);
  return ToPressureFailureKey(kPassRelaxedFaces, first_place + item_in_range, 0, 1);
}

// The relaxation for one item: relaxes the face place that `item_in_range` names (item 0 is the first place of the
// first block of call.blocks) and writes its velocity to call.face_velocity. On a failure nothing is written.
// Returns the failure of the item (error kNotFinite, face_piece_index the place), or an empty failure (error kNone).
FLUIDITY_CPU_AND_GPU inline PressureFailure
ApplyRelaxationAt(const OpenSeaRelaxationCall& call, std::uint64_t item_in_range) noexcept {
  const std::uint64_t place =
      (std::uint64_t{call.blocks.first_block} * static_cast<std::uint64_t>(grid::kFacePlacesPerBlock)) + item_in_range;
  const RelaxedFace relaxed = ComputeRelaxedFace(call, place);
  if (relaxed.error != PressureError::kNone) {
    return {.error = relaxed.error, .face_piece_index = {.value = static_cast<std::uint32_t>(place)}};
  }
  call.face_velocity[place] = relaxed.velocity;
  return {};
}

// The failure of the item `item_in_range` when its failure key is `failure_key`, else an empty failure. It writes
// nothing, so a launch that reads the failure after the relaxation pass does not relax a face twice: a failing face
// was not written, and recomputing it fails the same way.
FLUIDITY_CPU_AND_GPU inline PressureFailure FindRelaxationFailureIfKeyMatches(
    const OpenSeaRelaxationCall& call,
    std::uint64_t item_in_range,
    std::uint64_t failure_key
) noexcept {
  if (ComputeRelaxationFailureKey(call, item_in_range) != failure_key) {
    return {};
  }
  const std::uint64_t place =
      (std::uint64_t{call.blocks.first_block} * static_cast<std::uint64_t>(grid::kFacePlacesPerBlock)) + item_in_range;
  const RelaxedFace relaxed = ComputeRelaxedFace(call, place);
  if (relaxed.error == PressureError::kNone) {
    return {};
  }
  return {.error = relaxed.error, .face_piece_index = {.value = static_cast<std::uint32_t>(place)}};
}

}  // namespace fluidity::pressure
