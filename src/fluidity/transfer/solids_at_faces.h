// Where the solids are at the faces of the grid, at one time.
//
// Purpose: declare the record that tells the transfer stages, for each face, whether its centre is outside every
//   solid, which plate side it is on, and how fast the nearest solid surface moves.
//
// Idea: particles and faces exchange velocity only on the same side of a plate, and a face with no particle may take
// the
//   velocity of the solid beside it. The solids module fills one record per time (the start and the end pose of a
//   step), and the record serves every material set. This module only declares it and builds its arrays, so transfer
//   compiles before the solids module exists.
//
// Owns:    SolidsAtFaces
// Uses:    CPU-only guard (base/cpu_only.h), FaceValues, GridVersion (grid/grid_values.h, grid/grid_ids.h), PlateSide,
//          SolidVelocitySample (contact/solid_shapes.h)
// Used by: the transfer stages, and the solids module, which fills it
// Read:    docs/method-paper/fluidity-method.typ <sec-transfer>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <cstdint>

#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"

namespace fluidity::transfer {

// Per face at one time. Built empty by BuildSolidsAtFaces (transfer/transfer_arrays.h); contents are unspecified until
// the solids module fills them.
struct SolidsAtFaces {
  grid::FaceValues<std::uint8_t> outside_solid;  // 0 when the face centre is inside a solid.
  // The side of the face centre: {0, kNoPlate} away from plates.
  grid::FaceValues<contact::PlateSide> side;
  grid::FaceValues<contact::SolidVelocitySample> solid_velocity;
  double time = 0;  // s.
  grid::GridVersion grid_version{.value = 0};  // The version the arrays are bound to; 0 for none.
};

}  // namespace fluidity::transfer
