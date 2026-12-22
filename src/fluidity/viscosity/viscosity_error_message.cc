#include "fluidity/viscosity/viscosity_error_message.h"

#include <string_view>

#include "fluidity/viscosity/viscosity_error.h"

namespace fluidity::viscosity {

std::string_view ToMessage(ViscosityError error) {
  switch (error) {
    case ViscosityError::kNone:
      return "There is no viscosity error.";
    case ViscosityError::kBadInput:
      return "A value given to the viscosity solve is not finite or is out of range, or an input is missing or has "
             "the wrong size. Check the settings and the arrays of the scene.";
    case ViscosityError::kWrongGridVersion:
      return "An input was built for another grid version or another number of cell blocks than the one this call "
             "works on. Build it again after the grid changes.";
    case ViscosityError::kWrongStageOrder:
      return "An input is not valid or was written by another step try. Run the stages in their order for each try.";
    case ViscosityError::kTooFewNearbyFaces:
      return "A shear point found fewer than four independent faces around it. Use smaller cells or a thicker "
             "liquid.";
    case ViscosityError::kLiquidAtEdgeNotConnected:
      return "The liquid around an edge is not connected through an open face. Check for liquid that touches only at "
             "an edge.";
    case ViscosityError::kNoFacePairForShear:
      return "A shear point has no usable pair of faces. Check for liquid that is thinner than a cell.";
    case ViscosityError::kNotFinite:
      return "A value computed by the viscosity solve is not finite. Check for very large velocities or very large "
             "viscosities.";
    case ViscosityError::kVelocitySolveDidNotConverge:
      return "The velocity solve reached its largest number of iterations before it was close enough. Shorten the "
             "step and try again.";
    case ViscosityError::kPressureSolveDidNotConverge:
      return "The pressure loop of the viscous solve reached its largest number of iterations, or found no usable "
             "direction. Shorten the step and try again.";
    case ViscosityError::kBuffersTooSmall:
      return "The scene needs more shear points or coefficients than the buffers were built for. Build the buffers "
             "again for the scene.";
    case ViscosityError::kRunOnCallFailed:
      return "The chosen processor cannot run here, or a call to it failed. Check the GPU and its driver, or choose "
             "the CPU.";
    case ViscosityError::kCancelled:
      return "The solve was cancelled; its outputs are not valid.";
    case ViscosityError::kSolidThroughCellsNotSupported:
      return "A solid surface cuts through cells of viscous liquid away from the cell faces, or a moving solid leaves "
             "them. Place the solid on cell faces.";
    case ViscosityError::kInclinedSolidNotSupported:
      return "A solid surface that is not aligned with the axes touches viscous liquid. Viscous liquid does not "
             "support it yet.";
    case ViscosityError::kSizeChangeNotSupported:
      return "The liquid surface, a solid or a change of viscosity touches a change of cell size. Viscous liquid "
             "does not support it yet.";
    case ViscosityError::kThinSolidNotSupported:
      return "A plate or box thinner than a cell has viscous liquid on both sides. Use a thicker solid or smaller "
             "cells.";
    case ViscosityError::kSolveInBatchesNotSupported:
      return "A viscous scene must fit in one piece, so the solve cannot be split in batches. Set the largest number "
             "of loaded blocks to 0.";
    case ViscosityError::kInternalFault:
      return "The viscosity code reached a state it should never reach. This is a fault in FluidiTy, not in the "
             "scene. Please report it and send the scene.";
    case ViscosityError::kOutOfMemory:
      return "There is not enough memory for the viscosity arrays. Use fewer cells or free memory; the other "
             "processor may have more.";
  }
  return "An unknown viscosity error happened.";
}

std::string_view ToName(ViscosityError error) {
  switch (error) {
    case ViscosityError::kNone:
      return "none";
    case ViscosityError::kBadInput:
      return "bad_input";
    case ViscosityError::kWrongGridVersion:
      return "wrong_grid_version";
    case ViscosityError::kWrongStageOrder:
      return "wrong_stage_order";
    case ViscosityError::kTooFewNearbyFaces:
      return "too_few_nearby_faces";
    case ViscosityError::kLiquidAtEdgeNotConnected:
      return "liquid_at_edge_not_connected";
    case ViscosityError::kNoFacePairForShear:
      return "no_face_pair_for_shear";
    case ViscosityError::kNotFinite:
      return "not_finite";
    case ViscosityError::kVelocitySolveDidNotConverge:
      return "velocity_solve_did_not_converge";
    case ViscosityError::kPressureSolveDidNotConverge:
      return "pressure_solve_did_not_converge";
    case ViscosityError::kBuffersTooSmall:
      return "buffers_too_small";
    case ViscosityError::kRunOnCallFailed:
      return "run_on_call_failed";
    case ViscosityError::kCancelled:
      return "cancelled";
    case ViscosityError::kSolidThroughCellsNotSupported:
      return "solid_through_cells_not_supported";
    case ViscosityError::kInclinedSolidNotSupported:
      return "inclined_solid_not_supported";
    case ViscosityError::kSizeChangeNotSupported:
      return "size_change_not_supported";
    case ViscosityError::kThinSolidNotSupported:
      return "thin_solid_not_supported";
    case ViscosityError::kSolveInBatchesNotSupported:
      return "solve_in_batches_not_supported";
    case ViscosityError::kInternalFault:
      return "internal_fault";
    case ViscosityError::kOutOfMemory:
      return "out_of_memory";
  }
  return "unknown";
}

}  // namespace fluidity::viscosity
