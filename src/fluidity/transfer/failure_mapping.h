// The one place where a failure of another module becomes a TransferFailure.
//
// Purpose: map the errors that particles, grid, buffers and the choice of processor report to a TransferError, so no
//   transfer function maps one by itself.
//
// Idea: transfer calls particles and grid and builds buffers, and each reports in its own enum. The table of
//   design section 3 says which TransferError each value becomes. A ParticlesFailure keeps its particle id and its
//   magnitude and loses its material_index, because TransferFailure has no such field. A GridFailure loses its cells
//   and keeps its magnitude only for kOutOfMemory, the bytes asked. A value that no input produces, or one outside
//   every enumerator, becomes kInternalFault. kNone is no error, so passing it is a fault in the caller: it is
//   checked by assert, and in a build without asserts it becomes kInternalFault too.
//
// Owns:    ToTransferFailure (four overloads)
// Uses:    CPU-only guard (base/cpu_only.h), ParticlesFailure (particles/particles_error.h), GridFailure
//          (grid/grid_error.h), BufferError (base/buffer.h), RunOnError (base/run_on.h), TransferFailure
//          (transfer/transfer_error.h)
// Used by: every transfer function that calls another module; private to the module
// Read:    docs/method-paper/fluidity-method.typ <sec-transfer>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <cassert>
#include <cstdint>

#include "fluidity/base/buffer.h"
#include "fluidity/base/run_on.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/particles/particles_error.h"
#include "fluidity/transfer/transfer_error.h"

namespace fluidity::transfer {

// Maps a particles failure. kBadInput stays kBadInput; kGroupingStale and kMovedTooFarSinceGrouped become
// kParticlesNotGrouped; kRunOnCallFailed stays; every other value, kInternalFault included, becomes kInternalFault.
// The result keeps particle_id and magnitude. Requires: failure.error is not kNone (assert).
inline TransferFailure ToTransferFailure(const particles::ParticlesFailure& failure) {
  assert(failure.error != particles::ParticlesError::kNone && "a particles failure is never kNone");
  TransferError error = TransferError::kInternalFault;
  switch (failure.error) {
    case particles::ParticlesError::kBadInput:
      error = TransferError::kBadInput;
      break;
    case particles::ParticlesError::kGroupingStale:
    case particles::ParticlesError::kMovedTooFarSinceGrouped:
      error = TransferError::kParticlesNotGrouped;
      break;
    case particles::ParticlesError::kRunOnCallFailed:
      error = TransferError::kRunOnCallFailed;
      break;
    default:
      break;
  }
  return {.error = error, .particle_id = failure.particle_id, .magnitude = failure.magnitude};
}

// Maps a grid failure. kBadInput and kTooManyCellBlocks become kBadInput; kWrongGridVersion stays; kRunOnCallFailed
// stays; kOutOfMemory stays and keeps its bytes asked as magnitude; kPositionOutsideGrid, which a call that checks
// positions first cannot cause, and every other value become kInternalFault. The cells are dropped. Requires:
// failure.error is not kNone (assert).
inline TransferFailure ToTransferFailure(const grid::GridFailure& failure) {
  assert(failure.error != grid::GridError::kNone && "a grid failure is never kNone");
  switch (failure.error) {
    case grid::GridError::kBadInput:
    case grid::GridError::kTooManyCellBlocks:
      return {.error = TransferError::kBadInput};
    case grid::GridError::kWrongGridVersion:
      return {.error = TransferError::kWrongGridVersion};
    case grid::GridError::kRunOnCallFailed:
      return {.error = TransferError::kRunOnCallFailed};
    case grid::GridError::kOutOfMemory:
      return {.error = TransferError::kOutOfMemory, .magnitude = static_cast<double>(failure.magnitude)};
    default:
      return {.error = TransferError::kInternalFault};
  }
}

// Maps the error of a buffer function. kOutOfMemory and kRunMemoryTooSmall become kOutOfMemory with magnitude =
// bytes_asked; kRunOnCallFailed stays; kSizeMismatch, which transfer's builders cannot cause because they size every
// buffer from the same limits, and every other value become kInternalFault with magnitude 0. Requires: error is not
// kNone (assert).
inline TransferFailure ToTransferFailure(BufferError error, std::uint64_t bytes_asked) {
  assert(error != BufferError::kNone && "a buffer error is never kNone");
  switch (error) {
    case BufferError::kOutOfMemory:
    case BufferError::kRunMemoryTooSmall:
      return {.error = TransferError::kOutOfMemory, .magnitude = static_cast<double>(bytes_asked)};
    case BufferError::kRunOnCallFailed:
      return {.error = TransferError::kRunOnCallFailed};
    default:
      return {.error = TransferError::kInternalFault};
  }
}

// Maps the reason CheckCanRunOn gave for a processor that cannot run. Every reason becomes kRunOnCallFailed; a value
// outside every enumerator becomes kInternalFault. Requires: error is not kNone (assert).
inline TransferFailure ToTransferFailure(RunOnError error) {
  assert(error != RunOnError::kNone && "a RunOnError is never kNone");
  switch (error) {
    case RunOnError::kGpuNotBuilt:
    case RunOnError::kNoGpuFound:
    case RunOnError::kGpuCallFailed:
    case RunOnError::kGpuMathDiffers:
      return {.error = TransferError::kRunOnCallFailed};
    default:
      return {.error = TransferError::kInternalFault};
  }
}

}  // namespace fluidity::transfer
