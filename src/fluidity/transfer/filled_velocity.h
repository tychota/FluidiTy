// The velocity a particle of one plate side reads at any face of a saved snapshot.
//
// Purpose: give code that needs a face velocity where no particle of the snapshot's material set gave one,
//   such as the pressure solve, the same value a particle would read.
//
// Idea: a snapshot keeps, for each face, the velocity the particles gave it and a flag for whether other faces may be
//   filled from it. A particle on one plate side reads the face's own velocity when the face is a source face for that
//   side, and a filled velocity (transfer/fill_face.h) otherwise. This header does both in one call, on the faces of
//   the snapshot as it was saved.
//
// Owns:    FilledVelocityInputs, ComputeFilledVelocity
// Uses:    FLUIDITY_CPU_AND_GPU (base/cpu_and_gpu.h), PlateSide (contact/solid_shapes.h), FacePlaceIndex
//          (grid/grid_ids.h), GridTables (grid/grid_tables.h), FillKind, FilledVelocity
//          (transfer/face_value_types.h), ComputeFill, ComputeIsSourceOnSide, detail::ComputeIsFacePlaceUsable
//          (transfer/fill_face.h), GridSnapshotOnProcessor, SolidsAtFacesOnProcessor
//          (transfer/on_processor_views.h), TransferError (transfer/transfer_error.h)
// Used by: the before-forces snapshot stage, and the pressure solve
// Read:    docs/method-paper/fluidity-method.typ <sec-transfer>

#pragma once

#include "fluidity/base/cpu_and_gpu.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/transfer/face_value_types.h"
#include "fluidity/transfer/fill_face.h"
#include "fluidity/transfer/on_processor_views.h"
#include "fluidity/transfer/transfer_error.h"

namespace fluidity::transfer {

// The face and the plate side a velocity is wanted for.
struct FilledVelocityInputs {
  grid::FacePlaceIndex face = {.value = grid::kNoIndex};
  contact::PlateSide side = {};
};

// Finds the velocity that a particle on `inputs.side` reads at `inputs.face` of a snapshot saved before the forces.
//
// Method: when the face is a source face for the side (ComputeIsSourceOnSide with no solved-face array), the particle
//   reads the face's own velocity, and the kind is kNotNeeded. Otherwise ComputeFill finds it from the source faces
//   within 2, 3 and 4 cell widths, the nearest one, or the solid's velocity.
// Units: m/s, along the face's axis.
// Example: a face with velocity 2 m/s on the side {7, kAgainstNormal} gives {{7, kAgainstNormal}, 2, kNotNeeded} for
//   that side. For the other side of the plate it gives the fit of the faces of that other side.
// Requires: `snapshot` was saved before the forces (its filled_from_solved array is not read); `tables`, `snapshot`
//   and `solids` belong to one grid version; `error` is not null.
// Fails: *error is kNone on success.
//        kFaceCannotBeFilled  no source face and no solid of the side at the face
//        kInternalFault       `inputs.face` is not a face piece of the grid
//        kNotFinite           the corrected value is not finite
//        On failure the returned value holds the side, velocity 0 and kind kNotNeeded.
// Read: docs/method-paper/fluidity-method.typ <sec-transfer>
FLUIDITY_CPU_AND_GPU inline FilledVelocity ComputeFilledVelocity(
    const grid::GridTables& tables,
    const GridSnapshotOnProcessor& snapshot,
    const SolidsAtFacesOnProcessor& solids,
    const FilledVelocityInputs& inputs,
    TransferError* error
) {
  *error = TransferError::kNone;
  if (!detail::ComputeIsFacePlaceUsable(tables, inputs.face)) {
    *error = TransferError::kInternalFault;
    return {.side = inputs.side, .velocity = 0.0, .kind = FillKind::kNotNeeded};
  }
  if (ComputeIsSourceOnSide(snapshot, nullptr, inputs.side, inputs.face.value)) {
    return {.side = inputs.side, .velocity = snapshot.velocity[inputs.face.value], .kind = FillKind::kNotNeeded};
  }
  return ComputeFill(tables, snapshot, solids, inputs.face, inputs.side, nullptr, error);
}

}  // namespace fluidity::transfer
