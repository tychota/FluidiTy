// The GPU half of FindLiquidSurface, private to pressure/: the declarations of what pressure/liquid_surface_gpu.cu
// defines.
//
// Purpose: let pressure/liquid_surface_cpu.cc run FindLiquidSurface on the GPU without including a CUDA header.
//
// Idea: the CPU half has checked the call and built the arrays and the one-entry state. The functions here are the
//   launches, one GPU function for each pass: clip the cells (pass 1), clip the face pieces (pass 2), the cell eighths
//   (pass 3), the face piece centres (pass 4) and the curvature of the surface cells (pass 5). Each is a thin loop over
//   the per-item steps of pressure/liquid_surface_steps.h, with one thread for each cell place of the range or each
//   face place of its blocks. Each thread writes only the entries of its own item, so no value depends on the order of
//   the threads. A failing item offers its failure key to a status record with an integer atomic minimum, so the
//   failure reported is the CPU half's first, whatever the order of the threads; no floating-point atomic is used.
//   The status record and the failure live in a LiquidSurfaceGpuState, one GPU buffer that the CPU half builds for the
//   call. A second launch lets the thread that holds the smallest key write its failure to the state. Two totals are
//   kept in the state, each as a block reduction followed by one atomic of the block's value: pass 2 adds the number of
//   face pieces whose liquid share was raised (an integer sum, exact in any order, to the count of the status record),
//   and pass 5 takes the smallest step limit (an exact minimum, kept as the bits of the double: the limit is not
//   negative, so the order of the bits is the order of the values). This header is used only when GPU code is compiled
//   in, so the CPU file names it only under `#if defined(FLUIDITY_HAS_GPU)`. It uses the C++20 subset and includes no
//   CPU-only header.
//
// Same bits: the CPU half and the GPU half run one function for each item, so every value is the same bits on both
//   processors unless it is NaN, and the GPU functions are compiled without fused multiply-add. A step limit that is
//   NaN, which no finite input gives, is never the minimum, as on the CPU.
//
// Stack: ptxas (-Xptxas=-v, release build, the build log of the CUDA container, CUDA 13.4.1) gave the GPU functions of
//   pressure/liquid_surface_gpu.cu these stack frames, in bytes for each thread. sm_86 and sm_89 alike: ClipCells
//   1,920; ClipFacePieces 1,968; CellEighths 2,960; FacePieceCentres 592; Curvature 224; WriteCellFailure and
//   WriteFacePieceFailure 4,128 (they hold every pass's item in one function); ResetGpuState 0. sm_120: ClipCells 448;
//   ClipFacePieces 832; CellEighths 1,168; FacePieceCentres 464; Curvature 224; WriteCellFailure and
//   WriteFacePieceFailure 1,424; ResetGpuState 0. No function spills. kLiquidSurfaceStackBytes is the largest over the
//   three, 4,128 bytes per thread, above the driver's default stack of 1,024 bytes. No launch sets the stack limit:
//   the functions have no recursion and no indirect call, and the driver raises the per-thread stack by itself for each
//   launch as the GPU function needs (CUDA programming guide, cudaLimitStackSize).
//
// Owns:    LiquidSurfaceGpuState, kLiquidSurfaceGpuStateBytes, ResetLiquidSurfaceStateOnGpu, ApplyClipCellsOnGpu,
//          ApplyClipFacePiecesOnGpu, ApplyCellEighthsOnGpu, ApplyFacePieceCentresOnGpu, ApplyCurvatureOnGpu,
//          WriteLiquidSurfaceFailureOnGpu, kLiquidSurfaceStackBytes, ReadLiquidSurfaceStackOnGpu
// Uses:    RunOnCallStatus (base/run_on_call.h), LiquidSurfaceCall, CurvatureCall
//          (pressure/liquid_surface_steps.h), PressureStatusRecord (pressure/pressure_status_record.h),
//          PressureFailure (pressure/pressure_error.h)
// Used by: pressure/liquid_surface_cpu.cc, the GPU test of FindLiquidSurface, and pressure/liquid_surface_gpu.cu,
//          which defines them
// Read:    docs/method-paper/fluidity-method.typ <sec-liquid-surface>

#pragma once

#include <cstdint>

#include "fluidity/base/run_on_call.h"
#include "fluidity/pressure/liquid_surface_steps.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_status_record.h"

namespace fluidity::pressure {

// What a call keeps on the GPU: the status record (the smallest failure key, and the count of lengthened distances),
// the failure that the failure launch writes, and the smallest step limit. The failure starts as kInternalFault
// (ResetLiquidSurfaceStateOnGpu), so a key that no thread holds, which no input gives, reports a fault.
struct LiquidSurfaceGpuState {
  PressureStatusRecord status;
  PressureFailure failure;
  // The bits (std::bit_cast of a double) of the smallest step limit, s, over the surface cells offered so far; the bits
  // of +infinity before any. A step limit is not negative, so the smaller bits are the smaller limit.
  std::uint64_t smallest_step_limit_bits = 0;
};

// Bytes. The state of a call: the 16-byte status record, the 32-byte failure and the 8-byte limit. Checked below.
inline constexpr std::uint64_t kLiquidSurfaceGpuStateBytes = 56;
static_assert(sizeof(LiquidSurfaceGpuState) == kLiquidSurfaceGpuStateBytes, "the header states the state's size");

// Sets *state (GPU memory) to no failure, a zero count, the fault failure and a step limit of +infinity. One thread.
// The status of the launch.
RunOnCallStatus ResetLiquidSurfaceStateOnGpu(LiquidSurfaceGpuState* state);

// Runs pass 1 over every cell place of call.blocks, writing call.cells and offering the key of each failing item to
// state->status. A range with no block launches nothing.
// Requires: call holds GPU pointers (tables, the distance arrays, cells); state is GPU memory that
//   ResetLiquidSurfaceStateOnGpu set.
RunOnCallStatus ApplyClipCellsOnGpu(const LiquidSurfaceCall& call, LiquidSurfaceGpuState* state);

// Runs pass 2 over every face place of the blocks of call.blocks, writing call.face_pieces, offering the key of each
// failing item to state->status, and adding the number of pieces whose share was raised to state->status.count (a block
// sum of integers, then one atomic add for the block). Requires: as ApplyClipCellsOnGpu, with face_pieces and the solid
// velocity.
RunOnCallStatus ApplyClipFacePiecesOnGpu(const LiquidSurfaceCall& call, LiquidSurfaceGpuState* state);

// Runs pass 3 over every cell place of call.blocks, writing call.cell_eighths. Requires: as ApplyClipCellsOnGpu, with
// cell_eighths not null.
RunOnCallStatus ApplyCellEighthsOnGpu(const LiquidSurfaceCall& call, LiquidSurfaceGpuState* state);

// Runs pass 4 over every face place of the blocks of call.blocks, writing call.face_piece_centres. Requires: as
// ApplyClipFacePiecesOnGpu, with face_piece_centres not null.
RunOnCallStatus ApplyFacePieceCentresOnGpu(const LiquidSurfaceCall& call, LiquidSurfaceGpuState* state);

// Runs pass 5 over every cell place of call.blocks, writing surface_curvature of call.cells for the surface cells,
// offering the key of each failing item, and lowering state->smallest_step_limit_bits to the smallest step limit (a
// block minimum of the bits, then one atomic minimum for the block). Requires: as ApplyClipCellsOnGpu, after pass 1
// (the cells' content), with curvature.records in GPU memory holding curvature.record_count entries in ascending cell
// place.
RunOnCallStatus
ApplyCurvatureOnGpu(const LiquidSurfaceCall& call, const CurvatureCall& curvature, LiquidSurfaceGpuState* state);

// Lets the thread whose item has the key `failure_key` write its failure to state->failure: the launch over the places
// that match the pass of the key (cell places for passes 1, 3 and 5, face places for passes 2 and 4). A key of another
// pass launches nothing and leaves the fault. Requires: call and curvature as for the passes; failure_key is the
// smallest key offered by the passes and is not kInternalFaultFailureKey.
RunOnCallStatus WriteLiquidSurfaceFailureOnGpu(
    const LiquidSurfaceCall& call,
    const CurvatureCall& curvature,
    std::uint64_t failure_key,
    LiquidSurfaceGpuState* state
);

// The local bytes per thread that the stack paragraph of this file's header states, and that the GPU test pins: the
// largest local memory any GPU function of this half may keep. Bytes.
inline constexpr std::uint64_t kLiquidSurfaceStackBytes = 4128;

// Raises *largest_bytes to the most local memory per thread that any GPU function of this half keeps, as the compiler
// sized it (cudaFuncGetAttributes, localSizeBytes), among all its GPU functions. Requires: largest_bytes is not null.
// Fails: kCallFailed  a query failed; every read runs before any error is checked, so *largest_bytes is then raised by
// every read that succeeded
RunOnCallStatus ReadLiquidSurfaceStackOnGpu(std::uint64_t* largest_bytes);

}  // namespace fluidity::pressure
