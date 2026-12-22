// The one place where a failure of the pressure module becomes a ViscosityFailure, for the joint part.
//
// Purpose: map every PressureError that a piece the joint solve calls can return to a ViscosityError, so no joint
//   solve function maps one by itself, and no value is left out.
//
// Idea: the joint solve of viscosity and pressure calls pressure pieces, and each reports a PressureFailure. The map
//   is total, so a failure never falls through unmapped. Eight values keep their name, one fault with one stable name
//   across the modules: kBadInput, kWrongGridVersion, kWrongStageOrder, kNotFinite, kCancelled, kRunOnCallFailed,
//   kInternalFault and kOutOfMemory. kNotConverged becomes kPressureSolveDidNotConverge: it is the "not yet" of
//   pressure::CheckFlowImbalance, and the joint solve maps it only when its outer loop stops. Nine values are listed
//   under Fails by no piece that the joint solve calls, so a failure with one of them is a fault of FluidiTy:
//   kParticlesNotGrouped, kSurfaceDirectionUnclear, kCellSplitBySolid, kStepTooLongForSurfaceTension,
//   kStepTooLongForAirPocket, kAirPocketFateUnknown, kPressureLawOutOfRange, kSealedBlobVolumeMismatch and
//   kEquationsNotPositive become kInternalFault. The five fields are laid out alike in both failures (32 bytes), and
//   the cell index, the face piece index, the magnitude and the limit carry over unchanged for every value, so a
//   value that a legal scene can reach never loses its place or its numbers. kNone is no error, so passing it is a
//   fault in the caller: it is checked by assert, and in a build without asserts it becomes kInternalFault.
//   Example: {kNotConverged, cell 7, magnitude 3.5e-4, limit 2e-5} becomes {kPressureSolveDidNotConverge, cell 7,
//   magnitude 3.5e-4, limit 2e-5}.
//
// Owns:    ToViscosityFailure (the pressure overload)
// Uses:    CPU-only guard (base/cpu_only.h), PressureFailure (pressure/pressure_error.h), ViscosityFailure
//          (viscosity/viscosity_error.h)
// Used by: the joint solve of viscosity and pressure; private to the module
// Read:    docs/method-paper/fluidity-method.typ <sec-viscosity>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <cassert>

#include "fluidity/pressure/pressure_error.h"
#include "fluidity/viscosity/viscosity_error.h"

namespace fluidity::viscosity {

// Maps a pressure failure to a viscosity failure.
//
// Mapping: kBadInput, kWrongGridVersion, kWrongStageOrder, kNotFinite, kCancelled, kRunOnCallFailed, kInternalFault
//   and kOutOfMemory keep their name. kNotConverged becomes kPressureSolveDidNotConverge. kParticlesNotGrouped,
//   kSurfaceDirectionUnclear, kCellSplitBySolid, kStepTooLongForSurfaceTension, kStepTooLongForAirPocket,
//   kAirPocketFateUnknown, kPressureLawOutOfRange, kSealedBlobVolumeMismatch, kEquationsNotPositive and a value
//   outside every enumerator become kInternalFault.
// Outputs: cell_index, face_piece_index, magnitude and limit are those of `failure`, for every value.
// Requires: failure.error is not kNone (assert; in a build without asserts, kNone becomes kInternalFault).
inline ViscosityFailure ToViscosityFailure(const pressure::PressureFailure& failure) {
  assert(failure.error != pressure::PressureError::kNone && "a pressure failure is never kNone");
  ViscosityError error = ViscosityError::kInternalFault;
  switch (failure.error) {
    case pressure::PressureError::kBadInput:
      error = ViscosityError::kBadInput;
      break;
    case pressure::PressureError::kWrongGridVersion:
      error = ViscosityError::kWrongGridVersion;
      break;
    case pressure::PressureError::kWrongStageOrder:
      error = ViscosityError::kWrongStageOrder;
      break;
    case pressure::PressureError::kNotConverged:
      error = ViscosityError::kPressureSolveDidNotConverge;
      break;
    case pressure::PressureError::kNotFinite:
      error = ViscosityError::kNotFinite;
      break;
    case pressure::PressureError::kCancelled:
      error = ViscosityError::kCancelled;
      break;
    case pressure::PressureError::kRunOnCallFailed:
      error = ViscosityError::kRunOnCallFailed;
      break;
    case pressure::PressureError::kOutOfMemory:
      error = ViscosityError::kOutOfMemory;
      break;
    default:
      // kInternalFault, the nine values no piece of the joint solve lists, kNone and values outside every enumerator.
      break;
  }
  return {
      .error = error,
      .cell_index = failure.cell_index,
      .face_piece_index = failure.face_piece_index,
      .magnitude = failure.magnitude,
      .limit = failure.limit,
  };
}

}  // namespace fluidity::viscosity
