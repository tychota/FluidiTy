// The GPU half of FindMaterialBoundaries, private to pressure/: the declarations of what
// pressure/material_boundary_gpu.cu defines.
//
// Purpose: let pressure/material_boundary_cpu.cc run FindMaterialBoundaries on the GPU without including a CUDA header.
//
// Idea: the CPU half has checked the call and built the arrays. The functions here are the launches. One GPU function
//   decides every face place of the range, one thread for each, and writes where its piece goes (destination 0 for a
//   crossed piece, 1 for any other place); the CPU half then lists the face places by destination with
//   BuildGroupsByDestination, which puts the crossed pieces first, each group in ascending face place; a second GPU
//   function, one thread for each crossed piece, writes its entry at the position the listing gives it. So the list
//   of entries is in ascending face place, the same list and the same bytes as the CPU half's, whatever the order of
//   the threads. A thread writes only the destination or the entry of its own item. A failing item offers its failure
//   key to a status record with an integer atomic minimum, so the failure reported is the CPU half's first, whatever
//   the order of the threads; no floating-point atomic is used. A third launch lets the thread that holds the smallest
//   key write its failure to the state. The status record and the failure live in a MaterialBoundaryGpuState, one GPU
//   buffer that the CPU half builds for the call. This header is used only when GPU code is compiled in, so the CPU
//   file names it only under `#if defined(FLUIDITY_HAS_GPU)`. It uses the C++20 subset and includes no CPU-only
//   header.
//
// Same bits: the CPU half and the GPU half run one function for each item, so every value is the same bits on both
//   processors unless it is NaN, and the GPU functions are compiled without fused multiply-add.
//
// Stack: ptxas (-Xptxas=-v, release build, the build log of the CUDA container, CUDA 13.4.1) gave the GPU functions of
//   pressure/material_boundary_gpu.cu these stack frames, in bytes for each thread, the same on sm_86, sm_89 and
//   sm_120: ChooseCrossedPieces 256, WriteCrossedPieceEntries 256, WriteFailure 256, ResetGpuState 0. No function
//   spills. kMaterialBoundaryStackBytes is the largest, 256 bytes per thread, under the driver's default stack of 1,024
//   bytes, so no launch raises the stack limit and the call reserves no GPU memory beyond its buffers.
//
// Owns:    MaterialBoundaryGpuState, kMaterialBoundaryGpuStateBytes, ResetMaterialBoundaryStateOnGpu,
//          ApplyCrossedPieceChoiceOnGpu, ApplyCrossedPieceEntriesOnGpu, WriteMaterialBoundaryFailureOnGpu,
//          kMaterialBoundaryStackBytes, ReadMaterialBoundaryStackOnGpu
// Uses:    RunOnCallStatus (base/run_on_call.h), MaterialBoundaryCall (pressure/material_boundary_steps.h),
//          MaterialBoundary (pressure/pressure_equation_types.h), PressureStatusRecord
//          (pressure/pressure_status_record.h), PressureFailure (pressure/pressure_error.h)
// Used by: pressure/material_boundary_cpu.cc, the GPU test of FindMaterialBoundaries, and
//          pressure/material_boundary_gpu.cu, which defines them
// Read:    docs/method-paper/fluidity-method.typ <sec-liquid-surface>

#pragma once

#include <cstdint>

#include "fluidity/base/run_on_call.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/pressure/material_boundary_steps.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_status_record.h"

namespace fluidity::pressure {

// What a call keeps on the GPU: the status record (the smallest failure key; its count is not used) and the failure
// that the failure launch writes. The failure starts as kInternalFault (ResetMaterialBoundaryStateOnGpu), so a key that
// no thread holds, which no input gives, reports a fault.
struct MaterialBoundaryGpuState {
  PressureStatusRecord status;
  PressureFailure failure;
};

// Bytes. The state of a call: the 16-byte status record and the 32-byte failure. Checked below.
inline constexpr std::uint64_t kMaterialBoundaryGpuStateBytes = 48;
static_assert(sizeof(MaterialBoundaryGpuState) == kMaterialBoundaryGpuStateBytes, "the header states the state's size");

// Sets *state (GPU memory) to no failure, a zero count and the fault failure. One thread. The status of the launch.
RunOnCallStatus ResetMaterialBoundaryStateOnGpu(MaterialBoundaryGpuState* state);

// Runs the choice over every face place of the blocks of `item_blocks`: item i is the face place first_place + i, where
// first_place is 240 x item_blocks.first_block, and thread i writes destination[i], 0 (kCrossedPieceDestination) when
// the piece is crossed and 1 otherwise, and offers the key of a failing item to state->status. A range with no block
// launches nothing. `item_blocks` is the range of the items; call.blocks stays the blocks whose cells have records
// (the one-piece call gives the same range for both, a batch of the batched layout gives its own blocks for the items
// and the whole grid for the records, so a piece beside a range's edge finds the records of both its cells).
// Requires: call holds GPU pointers (tables, face_pieces, the two centre arrays, the curvature records); destination
//   is GPU memory of at least 240 x item_blocks.block_count values; state is GPU memory that
//   ResetMaterialBoundaryStateOnGpu set; item_blocks lies inside the blocks of the grid.
RunOnCallStatus ApplyCrossedPieceChoiceOnGpu(
    const MaterialBoundaryCall& call,
    grid::CellBlockRange item_blocks,
    std::uint32_t* destination,
    MaterialBoundaryGpuState* state
);

// Writes the entries of the crossed pieces: thread j runs the piece at face place first_place + order[j] and writes
// entries[j], for j below crossed_count, where first_place is 240 x item_blocks.first_block. `order` lists the face
// places of item_blocks by destination, as
// BuildGroupsByDestination wrote it, so its first crossed_count values are the crossed pieces in ascending face
// place, and so are the entries. Offers kInternalFaultFailureKey to state->status for a piece that is not crossed,
// which no call gives. crossed_count 0 launches nothing.
// Requires: as ApplyCrossedPieceChoiceOnGpu, after it, with order GPU memory of at least crossed_count values and
//   entries GPU memory of at least crossed_count entries.
RunOnCallStatus ApplyCrossedPieceEntriesOnGpu(
    const MaterialBoundaryCall& call,
    grid::CellBlockRange item_blocks,
    const std::uint32_t* order,
    std::uint32_t crossed_count,
    MaterialBoundary* entries,
    MaterialBoundaryGpuState* state
);

// Lets the thread whose item has the key `failure_key` write its failure to state->failure: one launch over the face
// places of item_blocks, in which each thread compares its own key first and the one that holds the key writes.
// Requires: call and item_blocks as for the choice; failure_key is the smallest key offered and is not
// kInternalFaultFailureKey.
RunOnCallStatus WriteMaterialBoundaryFailureOnGpu(
    const MaterialBoundaryCall& call,
    grid::CellBlockRange item_blocks,
    std::uint64_t failure_key,
    MaterialBoundaryGpuState* state
);

// The local bytes per thread that the stack paragraph of this file's header states, and that the GPU test pins: the
// largest local memory any GPU function of this half may keep. Bytes.
inline constexpr std::uint64_t kMaterialBoundaryStackBytes = 256;

// Raises *largest_bytes to the most local memory per thread that any GPU function of this half keeps, as the compiler
// sized it (cudaFuncGetAttributes, localSizeBytes), among all its GPU functions. Requires: largest_bytes is not null.
// Fails: kCallFailed  a query failed; every read runs before any error is checked, so *largest_bytes is then raised by
// every read that succeeded
RunOnCallStatus ReadMaterialBoundaryStackOnGpu(std::uint64_t* largest_bytes);

}  // namespace fluidity::pressure
