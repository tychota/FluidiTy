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
//   1,920; ClipFacePieces 1,984; CellEighths 2,960; FacePieceCentres 592; Curvature 488; the failure writers of passes
//   1 to 5 (WriteFailureOfPass) 1,920, 1,984, 2,960, 592 and 488; the two reduction checks and ResetGpuState 0. sm_120:
//   ClipCells 448; ClipFacePieces 848; CellEighths 1,232; FacePieceCentres 464; Curvature 360; the writers 448, 704,
//   976, 464 and 360; the others 0. No function spills on sm_86 and sm_89. On sm_120 three functions spill:
//   ClipFacePieces (12 bytes of spill stores, 12 of spill loads), and, at 255 registers, CellEighths (1,452 and 1,164)
//   and the writer of pass 3 (1,508 and 1,168).
//   kLiquidSurfaceStackBytes is the largest, 2,960 bytes per thread, above the driver's default stack of 1,024
//   bytes. The functions have no recursion and no indirect call. The raised stack is reserved for every thread that
//   can be resident at once, so it is memory of the GPU that no buffer of the module holds: 2,960 bytes x 1,536
//   resident threads for each of the 128 multiprocessors of a GeForce RTX 4090 (sm_89) is about 0.58 GB, and about
//   0.31 GB on the 68 multiprocessors of an RTX 3080 (sm_86), reserved until the context ends. The pressure buffers
//   reserve it at setup, at the size of the largest frame of every pressure GPU function (pressure_stack_gpu.h), and
//   the memory estimate counts it (BuildPressureStackEstimate), so a launch needs no raise and cannot fail on it.
//
// Owns:    LiquidSurfaceGpuState, kLiquidSurfaceGpuStateBytes, ResetLiquidSurfaceStateOnGpu, ApplyClipCellsOnGpu,
//          ApplyClipFacePiecesOnGpu, ApplyCellEighthsOnGpu, ApplyFacePieceCentresOnGpu, ApplyCurvatureOnGpu,
//          WriteLiquidSurfaceFailureOnGpu, kLiquidSurfaceStackBytes, ReadLiquidSurfaceStackOnGpu,
//          ApplyBlockSumToThreadIndicesOnGpu, ApplyBlockMinimumOfLoneValueOnGpu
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

// Runs pass 5 over every cell place of call.blocks, writing surface_curvature of call.cells and setting
// has_surface_curvature for the surface cells and for the air cells with curvature points, through the shared step
// ApplyCurvatureAt, as the CPU form does. An air cell whose distance field has no clean direction (a gradient shorter
// than kMinAirGradientLength) keeps curvature 0 and no flag, and its connections take the liquid cell's curvature. It
// offers the key of each failing item, and lowers state->smallest_step_limit_bits to the smallest step limit (a block
// minimum of the bits, then one atomic minimum for the block). The GPU test compares the cells, flag included, to the
// bit on a drop and on two drops a cell width apart.
// Requires: as ApplyClipCellsOnGpu, after pass 1 (the cells' content), with curvature.records in GPU memory holding
// curvature.record_count entries in ascending cell place.
RunOnCallStatus
ApplyCurvatureOnGpu(const LiquidSurfaceCall& call, const CurvatureCall& curvature, LiquidSurfaceGpuState* state);

// Lets the thread whose item has the key `failure_key` write its failure to state->failure: the launch of the writer of
// the key's pass (one GPU function for each pass) over the places
// that match the pass of the key (cell places for passes 1, 3 and 5, face places for passes 2 and 4). A key of another
// pass launches nothing and leaves the fault. Requires: call and curvature as for the passes; failure_key is the
// smallest key offered by the passes and is not kInternalFaultFailureKey.
RunOnCallStatus WriteLiquidSurfaceFailureOnGpu(
    const LiquidSurfaceCall& call,
    const CurvatureCall& curvature,
    std::uint64_t failure_key,
    LiquidSurfaceGpuState* state
);

// For the GPU test of the block sum that pass 2 uses: launches thread_block_count thread blocks of kThreadBlockSize
// threads (256), in which every thread sums its thread index over its thread block and adds the block's sum to *total
// once. Adds thread_block_count x 32,640 (0 + 1 + ... + 255) to *total, which is 8-byte GPU memory the caller set.
// Requires: total is GPU memory of one std::uint64_t, aligned to 8 bytes.
// Fails: kCallFailed  the launch or the wait failed
RunOnCallStatus ApplyBlockSumToThreadIndicesOnGpu(std::uint32_t thread_block_count, std::uint64_t* total);

// For the GPU test of the block minimum that pass 5 uses: launches thread_block_count thread blocks of 256 threads, in
// which thread `lone_thread` of thread block `lone_block` offers lone_value and every other thread offers the largest
// std::uint64_t, which is no value. Lowers *smallest to lone_value when that is smaller, through the block minimum and
// one atomic minimum for the block.
// Requires: smallest is GPU memory of one std::uint64_t, aligned to 8 bytes; lone_block < thread_block_count and
//   lone_thread < 256; lone_value is below the largest std::uint64_t.
// Fails: kCallFailed  the launch or the wait failed
RunOnCallStatus ApplyBlockMinimumOfLoneValueOnGpu(
    std::uint32_t thread_block_count,
    std::uint32_t lone_block,
    std::uint32_t lone_thread,
    std::uint64_t lone_value,
    std::uint64_t* smallest
);

// The local bytes per thread that the stack paragraph of this file's header states, and that the GPU test pins: the
// largest local memory any GPU function of this half may keep. Bytes.
inline constexpr std::uint64_t kLiquidSurfaceStackBytes = 2960;

// Raises *largest_bytes to the most local memory per thread that any GPU function of this half keeps, as the compiler
// sized it (cudaFuncGetAttributes, localSizeBytes), among all its GPU functions. Requires: largest_bytes is not null.
// Fails: kCallFailed  a query failed; every read runs before any error is checked, so *largest_bytes is then raised by
// every read that succeeded
RunOnCallStatus ReadLiquidSurfaceStackOnGpu(std::uint64_t* largest_bytes);

}  // namespace fluidity::pressure
