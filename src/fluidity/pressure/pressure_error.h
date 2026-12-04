// Why a pressure call failed, and the record that carries it.
//
// Purpose: give the pressure module its one error enum and a small record for a failure that GPU code can fill.
//
// Idea: pressure finds the liquid surface and the air pockets, builds the equations of the pressure and solves them.
//   Each of these can fail: a bad value, an input built for another grid version, a stage run out of order, particles
//   that are not grouped, a step that is too long, a solve that does not converge, a cancel, no room for a buffer, or
//   a fault in FluidiTy itself. Each way is a PressureError. PressureFailure holds the error, the first failing cell
//   or face piece, and two numbers: what was measured and what was allowed. It is a plain struct that never
//   allocates. Code shared with the GPU reports through a PressureError, so this header includes no host-only
//   header. The text of each value is in pressure/pressure_error_message.h, which only the CPU may include.
//
// Owns:    PressureError, PressureFailure
// Uses:    CellPlaceIndex, FacePlaceIndex, kNoIndex (grid/grid_ids.h)
// Used by: every pressure function that can fail, and the step, which maps a failure to a rejected try
// Read:    docs/method-paper/fluidity-method.typ <sec-pressure>

#pragma once

#include <cstddef>
#include <cstdint>

#include "fluidity/grid/grid_ids.h"

namespace fluidity::pressure {

// Why a pressure call failed. The first value is no error. Values keep their numbers: a new value is added last,
// except that kInternalFault and kOutOfMemory stay the last two. 19 values.
enum class PressureError : std::uint8_t {
  kNone,  // No error. For shared formulas that report through a PressureError*.
  kBadInput,  // A value is not finite or out of range, or an array has the wrong size.
  kWrongGridVersion,  // An input was built for another grid version or block count.
  // A snapshot or solved arrays with validity mark 0, or written by another try or build.
  kWrongStageOrder,
  kParticlesNotGrouped,  // Particles moved since they were grouped. Group them again.
  kSurfaceDirectionUnclear,  // The distance field is flat at a surface cell, so curvature has no direction.
  kCellSplitBySolid,  // A thin solid leaves liquid on both of its sides inside one cell. Use smaller cells.
  kStepTooLongForSurfaceTension,  // step_duration exceeds the surface tension limit. Shorten the step.
  kStepTooLongForAirPocket,  // step_duration exceeds an enclosed pocket's limit. Shorten the step.
  kAirPocketFateUnknown,  // Gas of a tracked pocket now touches an unknown frontier.
  kPressureLawOutOfRange,  // The carried pressure is below what the pressure law allows.
  kSealedBlobVolumeMismatch,  // A sealed blob is asked to gain or lose volume it cannot. magnitude = m3/s.
  kEquationsNotPositive,  // A search direction gained no energy: the equations are not positive.
  kNotConverged,  // max_iterations reached above the limit. The caller may shorten the step.
  kNotFinite,  // A computed value is not finite.
  kCancelled,  // cancel_requested was set; the outputs of the call are not valid.
  // CheckCanRunOn failed for the chosen processor, or a call to it failed. Also a solve batch that cannot hold one
  // range with its border.
  kRunOnCallFailed,
  // A state no input produces: a fault in FluidiTy, not in the scene. Report it with the scene.
  kInternalFault,
  // A building function could not take its buffers (BufferError::kRunMemoryTooSmall, or a plain allocation failed),
  // or a GPU half could not allocate its one-entry failure record; magnitude = bytes asked. Last value.
  kOutOfMemory,
};

// A failure with its context. Fields that do not apply keep their default. The error value of every std::expected of
// the module.
struct PressureFailure {
  PressureError error = PressureError::kNone;
  // The first failing cell. Valid for one grid version only. kNoIndex when no cell is involved.
  grid::CellPlaceIndex cell_index{.value = grid::kNoIndex};
  // The first failing face piece. Valid for one grid version only. kNoIndex when no face piece is involved.
  grid::FacePlaceIndex face_piece_index{.value = grid::kNoIndex};
  double magnitude = 0;  // What was measured, in the unit named beside the error value. For kOutOfMemory: bytes.
  double limit = 0;  // What was allowed, in the same unit, or 0 when none applies.
};
// The GPU writes a failure and the CPU reads it back byte for byte, so both compilers must lay it out alike: error at
// 0, cell_index at 4, face_piece_index at 8, magnitude at 16, limit at 24. Bytes 1 to 3 and 12 to 15 are padding.
static_assert(sizeof(PressureFailure) == 32, "the CPU and the GPU read one layout of PressureFailure");
static_assert(offsetof(PressureFailure, error) == 0, "the CPU and the GPU read one layout of PressureFailure");
static_assert(offsetof(PressureFailure, cell_index) == 4, "the CPU and the GPU read one layout of PressureFailure");
static_assert(
    offsetof(PressureFailure, face_piece_index) == 8,
    "the CPU and the GPU read one layout of PressureFailure"
);
static_assert(offsetof(PressureFailure, magnitude) == 16, "the CPU and the GPU read one layout of PressureFailure");
static_assert(offsetof(PressureFailure, limit) == 24, "the CPU and the GPU read one layout of PressureFailure");

}  // namespace fluidity::pressure
