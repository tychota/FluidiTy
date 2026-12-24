// Why a viscosity call failed, and the record that carries it.
//
// Purpose: give the viscosity module its one error enum and a small record for a failure that GPU code can fill.
//
// Idea: viscosity builds rate points from the liquid geometry, applies the viscous operator, solves for the velocity
//   and finds the power lost and the push on every solid. Each of these can fail: a bad value, an input built for
//   another grid version or stage, a fit with too few faces, liquid that is not connected, a solve that does not
//   converge, a buffer that is too small, a scene that the module does not support yet, or a fault in FluidiTy
//   itself. Each way is a ViscosityError. ViscosityFailure holds the error, the first failing cell or face piece, and
//   two numbers: what was measured and what was allowed. It has the five fields and the 32-byte layout of
//   pressure::PressureFailure, so a pressure failure carries over field by field and the GPU status record has one
//   form. It is a plain struct that never allocates. Code shared with the GPU reports through a ViscosityError, so
//   this header includes no host-only header. The text of each value is in viscosity/viscosity_error_message.h,
//   which only the CPU may include.
//
// Owns:    ViscosityError, ViscosityFailure
// Uses:    CellPlaceIndex, FacePlaceIndex, kNoIndex (grid/grid_ids.h)
// Used by: every viscosity function that can fail, and the joint solve, which maps a failure to a rejected try
// Read:    docs/method-paper/fluidity-method.typ <sec-viscosity>

#pragma once

#include <cstddef>
#include <cstdint>

#include "fluidity/grid/grid_ids.h"

namespace fluidity::viscosity {

// Why a viscosity call failed. The first value is no error. Values keep their numbers: a new value is added last,
// except that kInternalFault and kOutOfMemory stay the last two. 20 values.
enum class ViscosityError : std::uint8_t {
  kNone,  // No error. For shared formulas that report through a ViscosityError*.
  // A count or value is out of range or not finite; a needed input is null or has the wrong size (the geometry's
  // cell_eighths or face_piece_centres, the pressure buffers, a span of ViscousCouplingArrays or of
  // pressure::SolvedArrays); the solve's block_range is not every block of the grid; ViscosityInputs carries
  // face_inertia or the free solids' motion before pressure, which the solve takes from the equations; a
  // ViscousMaterialFace disagrees with its BlockingMaterialFace; the blocking_material_faces span is not the size of
  // the equations' blocking_material_face_count; a free solid has a nonzero solid_slip_length.
  kBadInput,
  kWrongGridVersion,  // An input was built for another grid version or block count.
  // An input's validity mark is 0 or names another try or build: the geometry, the cell amounts, the equations'
  // step_try, the rate points the buffers hold. Equations of another build are found by the first pressure piece the
  // joint solve calls, which returns pressure's kWrongStageOrder, mapped one to one.
  kWrongStageOrder,
  kTooFewNearbyFaces,  // A fitted shear point found fewer than four independent face positions.
  kLiquidAtEdgeNotConnected,  // Liquid quarters around an edge do not touch through an open face.
  kNoFacePairForShear,  // Not returned: a derivative with no usable pair of faces contributes nothing.
  kNotFinite,  // A weight, coefficient or solver value became infinite or NaN.
  kVelocitySolveDidNotConverge,  // The inner solve used all its iterations. Shorten the step.
  kPressureSolveDidNotConverge,  // The outer loop used all its iterations or found no usable direction.
  // More cells, face places, rate points, coefficients, solids, ingredients, material faces, free solids or sealed gas
  // blobs than the buffers were built for (magnitude the count needed, limit the buffers').
  kBuffersTooSmall,
  kRunOnCallFailed,  // CheckCanRunOn failed for the chosen processor, or a call to it failed.
  kCancelled,  // cancel_requested was set; no output was written.
  // The next five are not built yet, but for kInclinedSolidNotSupported. kSolidThroughCellsNotSupported and
  // kSizeChangeNotSupported stay until their force test meets its target.
  kSolidThroughCellsNotSupported,  // A fixed or driven solid's surface crosses cells of viscous liquid away from their
                                   // face planes, or a driven solid leaves them.
  // A solid surface that is not axis-aligned touches viscous liquid. Lifted: no call returns it; the value is kept so
  // the values after it do not move.
  kInclinedSolidNotSupported,
  kSizeChangeNotSupported,  // The liquid surface, a solid or a viscosity change touches a size change.
  kThinSolidNotSupported,  // A plate or box thinner than a cell has viscous liquid on both sides.
  kSolveInBatchesNotSupported,  // BuildViscosityBuffers: max_loaded_blocks > 0. A viscous scene must fit in one piece.
  // A state no input produces: a fault in FluidiTy, not in the scene. Report it with the scene.
  kInternalFault,
  // BuildViscosityBuffers could not take a piece of its RunMemory (BufferError::kRunMemoryTooSmall) or, on the GPU,
  // could not reserve the stack of the viscosity GPU functions; or, on the GPU, a pressure piece the joint solve calls
  // could not allocate its one-entry failure record. magnitude = bytes asked.
  // Last value.
  kOutOfMemory,
};

// A failure with its context. Fields that do not apply keep their default. The error value of every std::expected of
// the module.
struct ViscosityFailure {
  ViscosityError error = ViscosityError::kNone;
  // The first failing cell. Valid for one grid version only. kNoIndex when no cell is involved.
  grid::CellPlaceIndex cell_index{.value = grid::kNoIndex};
  // The first failing face piece. Valid for one grid version only. kNoIndex when no face piece is involved.
  grid::FacePlaceIndex face_piece_index{.value = grid::kNoIndex};
  double magnitude = 0;  // What was measured, in the unit named beside the error value. For kOutOfMemory: bytes.
  double limit = 0;  // What was allowed, in the same unit, or 0 when none applies.
};
// The GPU writes a failure and the CPU reads it back byte for byte, so both compilers must lay it out alike, and like
// pressure::PressureFailure: error at 0, cell_index at 4, face_piece_index at 8, magnitude at 16, limit at 24. Bytes 1
// to 3 and 12 to 15 are padding.
static_assert(sizeof(ViscosityFailure) == 32, "the CPU and the GPU read one layout of ViscosityFailure");
static_assert(offsetof(ViscosityFailure, error) == 0, "the CPU and the GPU read one layout of ViscosityFailure");
static_assert(offsetof(ViscosityFailure, cell_index) == 4, "the CPU and the GPU read one layout of ViscosityFailure");
static_assert(
    offsetof(ViscosityFailure, face_piece_index) == 8,
    "the CPU and the GPU read one layout of ViscosityFailure"
);
static_assert(offsetof(ViscosityFailure, magnitude) == 16, "the CPU and the GPU read one layout of ViscosityFailure");
static_assert(offsetof(ViscosityFailure, limit) == 24, "the CPU and the GPU read one layout of ViscosityFailure");

}  // namespace fluidity::viscosity
