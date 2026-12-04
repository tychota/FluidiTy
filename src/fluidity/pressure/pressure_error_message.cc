#include "fluidity/pressure/pressure_error_message.h"

#include <string_view>

#include "fluidity/pressure/pressure_error.h"

namespace fluidity::pressure {

std::string_view ToMessage(PressureError error) {
  switch (error) {
    case PressureError::kNone:
      return "There is no pressure error.";
    case PressureError::kBadInput:
      return "A value given to the pressure solve is not finite or is out of range, or an array has the wrong size. "
             "Check the settings and the arrays of the scene.";
    case PressureError::kWrongGridVersion:
      return "An input was built for another grid version or another number of cell blocks than the one this call "
             "works on. Build it again after the grid changes.";
    case PressureError::kWrongStageOrder:
      return "A snapshot or an array of solved values is not valid or was written by another step try. Run the "
             "stages in their order for each try.";
    case PressureError::kParticlesNotGrouped:
      return "The particles moved since they were grouped. Group the particles again before this call.";
    case PressureError::kSurfaceDirectionUnclear:
      return "The liquid surface is flat at a cell, so its curvature has no direction. Use smaller cells or a smoother "
             "surface.";
    case PressureError::kCellSplitBySolid:
      return "A thin solid leaves liquid on both of its sides inside one cell. Use smaller cells or a thicker solid.";
    case PressureError::kStepTooLongForSurfaceTension:
      return "The step is longer than surface tension allows. Shorten the step.";
    case PressureError::kStepTooLongForAirPocket:
      return "The step is longer than an enclosed air pocket allows. Shorten the step.";
    case PressureError::kAirPocketFateUnknown:
      return "The gas of a tracked air pocket now touches a place that is not known. Check that the grid covers the "
             "scene.";
    case PressureError::kPressureLawOutOfRange:
      return "The carried pressure of a gas is below what its pressure law allows. Shorten the step or check the gas "
             "settings.";
    case PressureError::kSealedBlobVolumeMismatch:
      return "A sealed blob is asked to gain or lose a volume that it cannot. Check that sources and solids do not "
             "change a sealed blob.";
    case PressureError::kEquationsNotPositive:
      return "The solver found a direction that gained no energy, so the equations are not positive. Check the "
             "densities and the stiffness of the scene.";
    case PressureError::kNotConverged:
      return "The solve reached its largest number of iterations before it was close enough. Shorten the step and try "
             "again.";
    case PressureError::kNotFinite:
      return "A value computed by the pressure solve is not finite. Check for very large velocities or very small "
             "densities.";
    case PressureError::kCancelled:
      return "The solve was cancelled; its outputs are not valid.";
    case PressureError::kRunOnCallFailed:
      return "The chosen processor cannot run here, or a call to it failed, or a batch cannot hold one range. Check "
             "the GPU and its driver, choose the CPU, or allow bigger batches.";
    case PressureError::kInternalFault:
      return "The pressure code reached a state it should never reach. This is a fault in FluidiTy, not in the "
             "scene. Please report it and send the scene.";
    case PressureError::kOutOfMemory:
      return "There is not enough memory for the pressure arrays. Use fewer cells or free memory; the other processor "
             "may have more.";
  }
  return "An unknown pressure error happened.";
}

std::string_view ToName(PressureError error) {
  switch (error) {
    case PressureError::kNone:
      return "none";
    case PressureError::kBadInput:
      return "bad_input";
    case PressureError::kWrongGridVersion:
      return "wrong_grid_version";
    case PressureError::kWrongStageOrder:
      return "wrong_stage_order";
    case PressureError::kParticlesNotGrouped:
      return "particles_not_grouped";
    case PressureError::kSurfaceDirectionUnclear:
      return "surface_direction_unclear";
    case PressureError::kCellSplitBySolid:
      return "cell_split_by_solid";
    case PressureError::kStepTooLongForSurfaceTension:
      return "step_too_long_for_surface_tension";
    case PressureError::kStepTooLongForAirPocket:
      return "step_too_long_for_air_pocket";
    case PressureError::kAirPocketFateUnknown:
      return "air_pocket_fate_unknown";
    case PressureError::kPressureLawOutOfRange:
      return "pressure_law_out_of_range";
    case PressureError::kSealedBlobVolumeMismatch:
      return "sealed_blob_volume_mismatch";
    case PressureError::kEquationsNotPositive:
      return "equations_not_positive";
    case PressureError::kNotConverged:
      return "not_converged";
    case PressureError::kNotFinite:
      return "not_finite";
    case PressureError::kCancelled:
      return "cancelled";
    case PressureError::kRunOnCallFailed:
      return "run_on_call_failed";
    case PressureError::kInternalFault:
      return "internal_fault";
    case PressureError::kOutOfMemory:
      return "out_of_memory";
  }
  return "unknown";
}

}  // namespace fluidity::pressure
