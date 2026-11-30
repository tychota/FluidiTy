// A copy of the face velocities at one time of a step, with the values that fill the faces no particle reached.
//
// Purpose: declare the snapshot that the grid-to-particle stage reads, so a particle can tell what the grid did to it
//   between the forces and the end of the step.
//
// Idea: a step saves the face velocities twice, before the forces and after the pressure solve. Each save also records,
//   for every face and every plate side that reaches it, the velocity a particle on that side reads. A snapshot is
//   read-only once saved. One snapshot exists per material set and time.
//
// Words:
//   source face  a face whose own value other faces may be filled from
// Owns:    GridTime, GridSnapshot
// Uses:    CPU-only guard (base/cpu_only.h), FaceValues, GridVersion (grid/grid_values.h, grid/grid_ids.h),
//          MaterialSetKey (transfer/material_set.h), FaceValueKind, FilledVelocity (transfer/face_value_types.h),
//          PlateSide (contact/solid_shapes.h), kMaxSidesAtFace (transfer/transfer_settings.h)
// Used by: the snapshot stages and the grid-to-particle stage
// Read:    docs/method-paper/fluidity-method.typ <sec-transfer>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <array>
#include <cstdint>

#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/transfer/face_value_types.h"
#include "fluidity/transfer/material_set.h"
#include "fluidity/transfer/transfer_settings.h"

namespace fluidity::transfer {

// When in a step a snapshot was saved.
enum class GridTime : std::uint8_t {
  kBeforeForces,
  kAfterPressure,
};

// The arrays of one snapshot. Built by BuildGridSnapshot (transfer/transfer_arrays.h) with unspecified contents and
// step_try 0.
struct GridSnapshot {
  GridTime time = GridTime::kBeforeForces;
  grid::FaceValues<double> velocity;  // m/s.
  grid::FaceValues<FaceValueKind> value_kind;
  grid::FaceValues<std::uint8_t> is_source;  // 1 when other faces may be filled from this one.
  grid::FaceValues<contact::PlateSide> side;  // The face's own side at `time`.
  grid::FaceValues<std::uint8_t> outside_solid;  // From SolidsAtFaces at `time`.
  // One entry per side in sides_reaching.
  grid::FaceValues<std::array<FilledVelocity, kMaxSidesAtFace>> filled;
  // After pressure only: the same, filled from solved source faces only, for every face and every side in
  // sides_reaching. An empty grid value (room 0, always on the CPU, null data) before the forces, and after pressure
  // when no solve wrote this set's faces.
  grid::FaceValues<std::array<FilledVelocity, kMaxSidesAtFace>> filled_from_solved;
  MaterialSetKey material_set{};
  grid::GridVersion grid_version{.value = 0};
  std::uint64_t step_try = 0;  // Which try of which step wrote this. Zero means not valid.
};

}  // namespace fluidity::transfer
