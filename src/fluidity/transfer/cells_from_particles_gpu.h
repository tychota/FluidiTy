// The GPU half of ComputeCellsFromParticles, private to transfer/: the declarations of what
// transfer/cells_from_particles_gpu.cu defines.
//
// Purpose: let transfer/cells_from_particles_cpu.cc run the two passes of ComputeCellsFromParticles on the GPU without
//   including a CUDA header.
//
// Idea: the CPU half has checked the call, built the arrays of the particles on the GPU and written the offsets of the
//   materials. The function here is the launches: one thread for each counted particle of the range in pass 1, one
//   thread for each cell place of the range in pass 2, each a thin loop over a per-item function of
//   transfer/cells_from_particles_steps.h. Each thread writes only its own cell's amounts. The first failure is kept
//   with an integer atomic minimum of its failure key in the status record, so it does not depend on the order of the
//   threads; no floating-point atomic is used, and no floating-point value is summed between threads. Only the status
//   record comes back, with one failure when a pass failed: the thread that holds the failing item writes it to a
//   one-entry buffer that is read once, on that path only. This header is used only when GPU code is compiled in, so
//   the CPU file names it only under `#if defined(FLUIDITY_HAS_GPU)`. It uses the C++20 subset and includes no CPU-only
//   header.
//
// Stack: ptxas (-Xptxas=-v, release build, the build log of the CUDA container) gave every GPU function of
//   transfer/cells_from_particles_gpu.cu a stack frame of 0 bytes for each thread, on sm_86, sm_89 and sm_120:
//   ResetStatusRecord, CheckValuesOfParticles (pass 1), SumParticlesOfCells (pass 2), WriteFailureOfParticle and
//   WriteFailureOfCell, with no spill. A cell thread keeps a few numbers in registers, and the search for the cell of a
//   particle (grid/find_cell_at.h) needs no local array. kCellsFromParticlesStackBytes is therefore 0, below the
//   driver's default stack of 1,024 bytes and below the other transfer stages, so the stack that BuildTransferBuffers
//   reserves and the entry of BuildTransferStackEstimate (transfer/transfer_memory_estimate.h) take the largest frame
//   of all the transfer stages, read from the compiled functions, and this file adds nothing to it. The GPU test pins
//   the number against the compiler's figure on the hardware.
//
// Owns:    CellsFromParticlesGpuLists, CellsFromParticlesOnGpu, kCellsFromParticlesStackBytes,
//          ReadCellsFromParticlesStackOnGpu
// Uses:    RunOnCallStatus (base/run_on_call.h), ParticleFields (particles/particle_fields.h), CellsFromParticlesCall
//          (transfer/cells_from_particles_steps.h), TransferFailure (transfer/transfer_error.h), TransferStatusRecord
//          (transfer/transfer_status_record.h)
// Used by: transfer/cells_from_particles_cpu.cc, transfer/transfer_buffers_cpu.cc,
//          transfer/transfer_memory_estimate.cc, the GPU test of ComputeCellsFromParticles, and
//          transfer/cells_from_particles_gpu.cu, which defines them
// Read:    docs/method-paper/fluidity-method.typ <sec-transfer>

#pragma once

#include <cstdint>
#include <span>

#include "fluidity/base/run_on_call.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/transfer/cells_from_particles_steps.h"
#include "fluidity/transfer/transfer_error.h"
#include "fluidity/transfer/transfer_status_record.h"

namespace fluidity::transfer {

// The lists of a call that live in CPU memory and that the GPU half copies to the GPU for the call.
struct CellsFromParticlesGpuLists {
  // One entry for each material index of the try, its pointers GPU memory; the entry of a material that is not counted
  // is never read.
  std::span<const particles::ParticleFields> fields;
  // The counted material indexes, ascending, at least one.
  std::span<const std::uint32_t> counted_material_index;
  // One entry for each material index: the scene ingredient index of the material's first ingredient.
  std::span<const std::uint32_t> first_ingredient_of_material;
};

// Runs the two passes of ComputeCellsFromParticles on the GPU and tells what they found.
//
// Method: 1 copies the three lists of `lists` to the GPU and points the call at the copies (the members fields,
//   counted_material_index and first_ingredient_of_material of `call` are not read; its other pointers are GPU memory).
//   2 One thread sets *status_record to no failure. 3 Pass 1: one thread for each counted particle of the range runs
//   CheckRangeParticleAt and offers a failure to the status record with an integer atomic minimum of its key. 4 The GPU
//   half waits for the GPU and reads the record; a failure of pass 1 ends the call. 5 Pass 2: one thread for each cell
//   place of the range runs ApplyCellSumsAt and offers a failure with its key. 6 The record is read and, when a pass
//   failed, one more launch lets the thread that holds the smallest key write its failure to a one-entry buffer, which
//   is read. A pass with no item is skipped. Integer minima give the same values in every order of the threads.
// Requires: call.blocks lies inside the grid's blocks; call.range_particle_count is the sum of the particles of the
//   counted materials that stand in the range; lists.counted_material_index has call.counted_count entries; the
//   pointers of `call`, other than the three above, are GPU memory; call.material_offset holds the offsets of the
//   materials (written by the caller); status_record is GPU memory of one entry.
// Returns kDone when *failure holds the outcome (a failure of a pass is an outcome, not a failed call; error kNone when
// there is none), kOutOfMemory when a copy of a list or the failure buffer could not be allocated, kCallFailed when a
// launch or a copy failed. *failure is unspecified unless the status is kDone.
RunOnCallStatus CellsFromParticlesOnGpu(
    const CellsFromParticlesCall& call,
    const CellsFromParticlesGpuLists& lists,
    TransferStatusRecord* status_record,
    TransferFailure* failure
);

// The local bytes per thread that the stack paragraph of this file's header states, and that the GPU test pins: the
// largest local memory any GPU function of CellsFromParticlesOnGpu may keep. Bytes.
inline constexpr std::uint64_t kCellsFromParticlesStackBytes = 0;

// Raises *largest_bytes to the most local memory per thread that any GPU function of CellsFromParticlesOnGpu keeps, as
// the compiler sized it (cudaFuncGetAttributes, localSizeBytes): the status reset, the two passes and the two failure
// writes.
// Requires: largest_bytes is not null.
// Fails: kCallFailed  a query failed; all five reads run before any error is checked, so *largest_bytes is then raised
//        by every read that succeeded, including those after the failing one
RunOnCallStatus ReadCellsFromParticlesStackOnGpu(std::uint64_t* largest_bytes);

}  // namespace fluidity::transfer
