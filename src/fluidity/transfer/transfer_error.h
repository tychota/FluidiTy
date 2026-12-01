// Why a transfer call failed, and the record that carries it.
//
// Purpose: give the transfer module its one error enum and a small record for a failure that GPU code can fill.
//
// Idea: transfer moves velocity between particles and the grid. Spreading particles onto faces, saving the faces,
//   and reading them back can fail in a dozen ways: a bad value, an array built for another grid version or another
//   material set, particles that are not grouped, a face with no particle of the particle's side nearby, a face that
//   cannot be filled, a snapshot saved at the wrong time, a sum that overflowed, no room for a buffer, or a fault in
//   FluidiTy itself. Each way is a TransferError. TransferFailure holds the error, the failing particle or face and
//   one number. It is a plain struct that never allocates. Code shared with the GPU reports through a TransferError,
//   so this header includes no host-only header. The text of each value is in transfer/transfer_message.h, which only
//   the CPU may include.
//
// Owns:    TransferError, TransferFailure
// Uses:    FacePlaceIndex, kNoIndex (grid/grid_ids.h), Axis (base/axis.h)
// Used by: every transfer function that can fail, and the step, which maps a failure to a rejected try
// Read:    docs/method-paper/fluidity-method.typ <sec-transfer>

#pragma once

#include <cstddef>
#include <cstdint>

#include "fluidity/base/axis.h"
#include "fluidity/grid/grid_ids.h"

namespace fluidity::transfer {

// Why a transfer call failed. The first value is no error. Values keep their numbers: a new value is added last,
// except that kInternalFault and kOutOfMemory stay the last two.
enum class TransferError : std::uint8_t {
  kNone,  // No error. For shared formulas that report through a TransferError*.
  // A value is not finite or out of range, such as a mass at or below 0 or a share outside 0 to 1. Particles never
  // hands a mass at or below 0 to this module, so the mass check guards that promise.
  kBadInput,
  kWrongGridVersion,  // An array was built for another grid version or another step try.
  // The grouping of the try does not fit: a particle waits, is marked, has moved too far, or was grouped for another
  // grid version.
  kParticlesNotGrouped,
  kNoFaceOnSameSide,  // On one axis, no nearby face is on the particle's side. Active cells are missing.
  kTooManySidesAtFace,  // Particles on more than kMaxSidesAtFace different sides reach one face.
  // A face needs a filled value but has no source face and no solid velocity, before forces or in the plain entries
  // after pressure, or a particle in a solved cell reads a face with no solved source.
  kFaceCannotBeFilled,
  kWrongStageOrder,  // A snapshot of this step try is missing, or it was saved at the wrong time.
  kWrongMaterialSet,  // An input array was written for another material set than material_is_counted.
  kNotFinite,  // A sum or a result overflowed.
  kRunOnCallFailed,  // CheckCanRunOn failed for the chosen processor, or a call to it failed.
  // A state no input produces: a fault in FluidiTy, not in the scene. It comes from a fault reported by particles or
  // grid, or from a particles error that these calls cannot cause. Report it with the scene.
  kInternalFault,
  // The run's memory or the processor could not hold a buffer. Only the building functions return it; magnitude = the
  // bytes asked. Last value.
  kOutOfMemory,
};

// A failure with its context. Fields that do not apply keep their default.
struct TransferFailure {
  TransferError error = TransferError::kNone;
  std::uint64_t particle_id = 0;  // The stable id of the failing particle, or 0: no particle has id 0.
  // The failing face. Valid for one grid version only. kNoIndex when no face is involved.
  grid::FacePlaceIndex face = {.value = grid::kNoIndex};
  Axis axis = Axis::kX;  // The axis of face. Meaningless when face is kNoIndex.
  // The offending value in its own unit, or 0 when none applies. For a bad material_is_counted: the material_index at
  // fault, or the length of the list when the length is wrong. For kOutOfMemory: the bytes asked.
  double magnitude = 0;
};
// The GPU writes a failure and the CPU reads it back byte for byte, so both compilers must lay it out alike: error at
// 0, particle_id at 8, face at 16, axis at 20, magnitude at 24. Bytes 1 to 7 and 21 to 23 are padding.
static_assert(sizeof(TransferFailure) == 32, "the CPU and the GPU read one layout of TransferFailure");
static_assert(offsetof(TransferFailure, particle_id) == 8, "the CPU and the GPU read one layout of TransferFailure");
static_assert(offsetof(TransferFailure, face) == 16, "the CPU and the GPU read one layout of TransferFailure");
static_assert(offsetof(TransferFailure, axis) == 20, "the CPU and the GPU read one layout of TransferFailure");
static_assert(offsetof(TransferFailure, magnitude) == 24, "the CPU and the GPU read one layout of TransferFailure");

}  // namespace fluidity::transfer
