// The one place where a failure of another module becomes a ViscosityFailure, for the operator part.
//
// Purpose: map the errors that grid, buffers and the choice of processor report to a ViscosityError, so no operator
//   function maps one by itself.
//
// Idea: viscosity builds buffers, calls grid and chooses a processor, and each reports in its own enum. A GridFailure
//   loses its cells and keeps its magnitude only for kOutOfMemory, the bytes asked. The failure of
//   grid::CheckGridVersion is a GridFailure, so it maps here too. A value that no input produces, or one outside
//   every enumerator, becomes kInternalFault. kNone is no error, so passing it is a fault in the caller: it is
//   checked by assert, and in a build without asserts it becomes kInternalFault too. The map of a
//   pressure::PressureFailure belongs to the joint part, in pressure_failure_mapping.h.
//
// Owns:    ToViscosityFailure (three overloads)
// Uses:    CPU-only guard (base/cpu_only.h), GridFailure (grid/grid_error.h), BufferError (base/buffer.h),
//          RunOnError (base/run_on.h), ViscosityFailure (viscosity/viscosity_error.h)
// Used by: every operator function that calls another module; private to the module
// Read:    docs/method-paper/fluidity-method.typ <sec-viscosity>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <cassert>
#include <cstdint>

#include "fluidity/base/buffer.h"
#include "fluidity/base/run_on.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/viscosity/viscosity_error.h"

namespace fluidity::viscosity {

// Maps a grid failure, the failure of grid::CheckGridVersion included. kBadInput and kTooManyCellBlocks become
// kBadInput; kWrongGridVersion stays; kRunOnCallFailed stays; kOutOfMemory stays and keeps its bytes asked as
// magnitude; every other value becomes kInternalFault. The cells are dropped. Requires: failure.error is not kNone
// (assert).
inline ViscosityFailure ToViscosityFailure(const grid::GridFailure& failure) {
  assert(failure.error != grid::GridError::kNone && "a grid failure is never kNone");
  switch (failure.error) {
    case grid::GridError::kBadInput:
    case grid::GridError::kTooManyCellBlocks:
      return {.error = ViscosityError::kBadInput};
    case grid::GridError::kWrongGridVersion:
      return {.error = ViscosityError::kWrongGridVersion};
    case grid::GridError::kRunOnCallFailed:
      return {.error = ViscosityError::kRunOnCallFailed};
    case grid::GridError::kOutOfMemory:
      return {.error = ViscosityError::kOutOfMemory, .magnitude = static_cast<double>(failure.magnitude)};
    default:
      return {.error = ViscosityError::kInternalFault};
  }
}

// Maps the error of a buffer function. kOutOfMemory and kRunMemoryTooSmall become kOutOfMemory with magnitude =
// bytes_asked; kRunOnCallFailed stays; every other value, kSizeMismatch included, becomes kInternalFault with
// magnitude 0. Requires: error is not kNone (assert).
inline ViscosityFailure ToViscosityFailure(BufferError error, std::uint64_t bytes_asked) {
  assert(error != BufferError::kNone && "a buffer error is never kNone");
  switch (error) {
    case BufferError::kOutOfMemory:
    case BufferError::kRunMemoryTooSmall:
      return {.error = ViscosityError::kOutOfMemory, .magnitude = static_cast<double>(bytes_asked)};
    case BufferError::kRunOnCallFailed:
      return {.error = ViscosityError::kRunOnCallFailed};
    default:
      return {.error = ViscosityError::kInternalFault};
  }
}

// Maps the reason CheckCanRunOn gave for a processor that cannot run. Every reason becomes kRunOnCallFailed; a value
// outside every enumerator becomes kInternalFault. Requires: error is not kNone (assert).
inline ViscosityFailure ToViscosityFailure(RunOnError error) {
  assert(error != RunOnError::kNone && "a RunOnError is never kNone");
  switch (error) {
    case RunOnError::kGpuNotBuilt:
    case RunOnError::kNoGpuFound:
    case RunOnError::kGpuCallFailed:
    case RunOnError::kGpuMathDiffers:
      return {.error = ViscosityError::kRunOnCallFailed};
    default:
      return {.error = ViscosityError::kInternalFault};
  }
}

}  // namespace fluidity::viscosity
