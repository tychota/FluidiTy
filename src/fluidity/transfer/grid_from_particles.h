// The sums that the particles give each face, for one material set.
//
// Purpose: declare the arrays the particle-to-grid stage writes and the later stages change in place: mass, momentum,
//   force and weight at each face, the velocity found from them, and how each face's value came about.
//
// Idea: each face adds up what the nearby particles of one material set bring it. Where the weight is large enough,
//   the face velocity is momentum divided by mass. The forces, the viscosity and the pressure solve then change that
//   velocity in place. One record exists per material set, and it is valid for one step try only.
//
// Words:
//   step try  one try of a step, which may be rejected and redone shorter
// Owns:    GridFromParticles
// Uses:    CPU-only guard (base/cpu_only.h), FaceValues, GridVersion (grid/grid_values.h, grid/grid_ids.h),
//          MaterialSetKey (transfer/material_set.h), FaceValueKind, SidesAtFace (transfer/face_value_types.h)
// Used by: the particle-to-grid stage, the grid snapshots, and the stages that change the face velocity
// Read:    docs/method-paper/fluidity-method.typ <sec-transfer>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <cstdint>

#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/transfer/face_value_types.h"
#include "fluidity/transfer/material_set.h"

namespace fluidity::transfer {

// Arrays per face for one material set, valid for one step try. Built by BuildGridFromParticles
// (transfer/transfer_arrays.h) with unspecified contents and step_try 0.
struct GridFromParticles {
  grid::FaceValues<double> mass;  // kg. For the gas set: a sum of marker weights, not kg.
  grid::FaceValues<double> momentum;  // kg m/s, along the face's axis (marker weight m/s for the gas set).
  grid::FaceValues<double> force;  // N, along the face's axis. Zero where no solid particle reaches.
  grid::FaceValues<double> weight_sum;  // No unit. Sum of the normalised weights the face received.
  // m/s. Zero unless value_kind is kFromParticles. Later stages change it in place.
  grid::FaceValues<double> velocity;
  grid::FaceValues<FaceValueKind> value_kind;
  grid::FaceValues<SidesAtFace> sides_reaching;  // Sides of this set's particles only.
  MaterialSetKey material_set{};
  grid::GridVersion grid_version{.value = 0};
  std::uint64_t step_try = 0;  // Which try of which step wrote this. Zero means not valid.
};

}  // namespace fluidity::transfer
