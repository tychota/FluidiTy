// Plain pointers to the arrays of a solids-at-faces record and of a grid snapshot.
//
// Purpose: give shared formulas the arrays they read without the grid value types, which only the CPU may include.
//
// Idea: SolidsAtFaces and GridSnapshot own their arrays as grid values. A formula that runs on the GPU cannot include
//   those types, so the CPU side hands it these records: one pointer per array, valid on the processor the arrays
//   were built for, indexed by the face place index of the grid version the arrays are bound to. A pointer is null
//   when the array is empty.
//
// Owns:    SolidsAtFacesOnProcessor, GridSnapshotOnProcessor
// Uses:    PlateSide, SolidVelocitySample (contact/solid_shapes.h), FaceValueKind, FilledVelocity
//          (transfer/face_value_types.h), kMaxSidesAtFace (transfer/transfer_settings.h)
// Used by: ToSolidsAtFacesOnProcessor and ToGridSnapshotOnProcessor (transfer/transfer_arrays.h), and the shared
//          formulas of the stages
// Read:    docs/method-paper/fluidity-method.typ <sec-transfer>

#pragma once

#include <array>
#include <cstdint>

#include "fluidity/contact/solid_shapes.h"
#include "fluidity/transfer/face_value_types.h"
#include "fluidity/transfer/transfer_settings.h"

namespace fluidity::transfer {

// The arrays of a SolidsAtFaces, one entry per face place.
struct SolidsAtFacesOnProcessor {
  const std::uint8_t* outside_solid;
  const contact::PlateSide* side;
  const contact::SolidVelocitySample* solid_velocity;
  double time;  // s.
};

// The arrays of a GridSnapshot, one entry per face place.
struct GridSnapshotOnProcessor {
  const double* velocity;  // m/s.
  const FaceValueKind* value_kind;
  const std::uint8_t* is_source;
  const contact::PlateSide* side;
  const std::uint8_t* outside_solid;
  const std::array<FilledVelocity, kMaxSidesAtFace>* filled;
  // Null when the snapshot keeps no values filled from solved source faces.
  const std::array<FilledVelocity, kMaxSidesAtFace>* filled_from_solved;
};

}  // namespace fluidity::transfer
