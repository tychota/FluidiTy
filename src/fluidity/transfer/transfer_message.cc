#include "fluidity/transfer/transfer_message.h"

#include <string_view>

#include "fluidity/transfer/transfer_error.h"

namespace fluidity::transfer {

std::string_view ToMessage(TransferError error) {
  switch (error) {
    case TransferError::kNone:
      return "There is no transfer error.";
    case TransferError::kBadInput:
      return "A value given to the transfer between particles and grid is not finite or is out of range, or a list of "
             "materials is wrong. Check the particle values and the material sets of the scene.";
    case TransferError::kWrongGridVersion:
      return "An array was built for another grid version or another step try than the one this call works on. Build "
             "the arrays again after the grid changes.";
    case TransferError::kParticlesNotGrouped:
      return "The particles of this try are not grouped for the grid: a particle waits, is marked, moved too far, or "
             "was grouped for another grid version. Group the particles again before this call.";
    case TransferError::kNoFaceOnSameSide:
      return "On one axis, no face near a particle is on the particle's side of a plate. Active cells are missing "
             "there; check that the grid covers the particles.";
    case TransferError::kTooManySidesAtFace:
      return "Particles on more than two sides of plates reach one face. Keep the plates farther apart or make the "
             "cells smaller.";
    case TransferError::kFaceCannotBeFilled:
      return "A face needs a velocity but has no source face and no solid to take it from. Check that liquid or a "
             "solid reaches this place.";
    case TransferError::kWrongStageOrder:
      return "A saved grid of this step try is missing, or it was saved at the wrong time. Run the stages in their "
             "order for each try.";
    case TransferError::kWrongMaterialSet:
      return "An array was written for another material set than the one this call was given. Use the arrays of the "
             "same set for every stage.";
    case TransferError::kNotFinite:
      return "A sum or a result of the transfer overflowed. Check for very large masses or velocities.";
    case TransferError::kRunOnCallFailed:
      return "The chosen processor cannot run here, or a call to it failed. Check the GPU and its driver, or choose "
             "the CPU.";
    case TransferError::kInternalFault:
      return "The transfer code reached a state it should never reach. This is a fault in FluidiTy, not in the "
             "scene. Please report it and send the scene.";
    case TransferError::kOutOfMemory:
      return "There is not enough memory for the transfer's arrays. Use fewer particles or free memory; the other "
             "processor may have more.";
  }
  return "An unknown transfer error happened.";
}

std::string_view ToName(TransferError error) {
  switch (error) {
    case TransferError::kNone:
      return "none";
    case TransferError::kBadInput:
      return "bad_input";
    case TransferError::kWrongGridVersion:
      return "wrong_grid_version";
    case TransferError::kParticlesNotGrouped:
      return "particles_not_grouped";
    case TransferError::kNoFaceOnSameSide:
      return "no_face_on_same_side";
    case TransferError::kTooManySidesAtFace:
      return "too_many_sides_at_face";
    case TransferError::kFaceCannotBeFilled:
      return "face_cannot_be_filled";
    case TransferError::kWrongStageOrder:
      return "wrong_stage_order";
    case TransferError::kWrongMaterialSet:
      return "wrong_material_set";
    case TransferError::kNotFinite:
      return "not_finite";
    case TransferError::kRunOnCallFailed:
      return "run_on_call_failed";
    case TransferError::kInternalFault:
      return "internal_fault";
    case TransferError::kOutOfMemory:
      return "out_of_memory";
  }
  return "unknown";
}

}  // namespace fluidity::transfer
