// The GPU half of GridToParticles, private to transfer/: the declarations of what transfer/grid_to_particles_gpu.cu
// defines.
//
// Purpose: let transfer/grid_to_particles_cpu.cc run the two passes of GridToParticles on the GPU without including a
//   CUDA header.
//
// Idea: the CPU half has checked the call and found that every array lives on the GPU. The function here is the
//   launches: one thread for each counted particle of the range in each of the two passes, each a thin loop over a
//   per-item function of transfer/grid_to_particles_steps.h. Each thread writes only its own particle's record. The
//   first failure is kept with an integer atomic minimum of its failure key in the status record, and the particles
//   that took the grid velocity only are counted with integer atomic additions in the same record, so neither depends
//   on the order of the threads; no floating-point atomic is used. Only the status record comes back, with one failure
//   when a pass failed: the thread that holds the failing particle writes it to a one-entry buffer that is read once,
//   on that path only. This header is used only when GPU code is compiled in, so the CPU file names it only under `#if
//   defined(FLUIDITY_HAS_GPU)`. It uses the C++20 subset and includes no CPU-only header.
//
// Stack: ptxas (-Xptxas=-v, release build, the build log of the CUDA container, CUDA 13.4.1) gave the GPU functions of
//   transfer/grid_to_particles_gpu.cu these stack frames, in bytes for each thread (sm_86 and sm_89, then sm_120 when
//   it differs): MoveGridToParticles (pass 2) 4,256 (4,336 on sm_120), WriteFailureOfRecord (the failure write of pass
//   2) 4,256 (4,336 on sm_120), CheckValuesOfParticles (pass 1) 0, WriteFailureOfCheck (the failure write of pass 1) 0
//   and ResetStatusRecord 0. The two pass-2 functions keep the most, equal to each other: the lists of the faces near
//   the particle and the fits of the three axes are the locals of ComputeGridAtParticle. The failure write of each
//   pass is its own function, so the write of pass 1 keeps none and no function keeps the sum of both passes.
//   kGridToParticlesStackBytes is the largest, 4,336 bytes per thread, more than the driver's default stack of 1,024
//   bytes, so BuildTransferStackEstimate (transfer/transfer_memory_estimate.h) takes it into the run's memory estimate.
//
// Owns:    GridToParticlesGpuLists, GridToParticlesGpuAnswer, GridToParticlesOnGpu, kGridToParticlesStackBytes,
//          ReadGridToParticlesStackOnGpu
// Uses:    RunOnCallStatus (base/run_on_call.h), ParticleFields (particles/particle_fields.h), GridAtParticle,
//          kGridOnlyReasonCount (transfer/grid_at_particle.h), GridToParticlesCall
//          (transfer/grid_to_particles_steps.h), TransferFailure (transfer/transfer_error.h), TransferStatusRecord
//          (transfer/transfer_status_record.h)
// Used by: transfer/grid_to_particles_cpu.cc, the GPU test of GridToParticles, and transfer/grid_to_particles_gpu.cu,
//          which defines them
// Read:    docs/method-paper/fluidity-method.typ <sec-grid-to-particles>

#pragma once

#include <array>
#include <cstdint>
#include <span>

#include "fluidity/base/run_on_call.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/transfer/grid_at_particle.h"
#include "fluidity/transfer/grid_to_particles_steps.h"
#include "fluidity/transfer/transfer_error.h"
#include "fluidity/transfer/transfer_status_record.h"

namespace fluidity::transfer {

// The two lists of a call that live in CPU memory, one entry for each counted material in ascending material index.
struct GridToParticlesGpuLists {
  // The arrays of each counted material's particles, its pointers GPU memory. cell_blocks is the call's range, so
  // group_begin holds block_count + 1 entries.
  std::span<const particles::ParticleFields> fields;
  // The records of each counted material in GPU memory, as long as its particle arrays.
  std::span<GridAtParticle* const> grid_at_particle;
};

// What GridToParticlesOnGpu found.
struct GridToParticlesGpuAnswer {
  TransferFailure failure;  // The first failure, in the order of the passes, or error kNone.
  // Particles of the range by grid_only_reason, as the status record counted them; valid when failure.error is kNone.
  std::array<std::uint64_t, kGridOnlyReasonCount> particle_count_by_reason{};
};

// Runs the two passes of GridToParticles on the GPU and tells what they found.
//
// Method: 1 reads, for each counted material, the first and the end of its range from group_begin, copies the ranges to
//   the GPU and points `call.materials` at the copy (the members materials, material_count and item_count of `call` are
//   not read). 2 One thread sets *status_record to no failure and zero counts. 3 Pass 1: one thread for each particle
//   of the range runs CheckValuesAt and offers a failure to the status record with an integer atomic minimum of its
//   key. 4 The GPU half waits for the GPU and reads the record; a failure of pass 1 ends the call. 5 Pass 2: one thread
//   for each particle runs ApplyGridAtParticleAt, offers a failure with its key, or adds one to the count of its
//   reason. 6 The record is read and, when pass 2 failed, one more launch lets the thread that holds the smallest key
//   write its failure to a one-entry buffer, which is read. A pass with no item is skipped. Integer minima and sums
//   give the same values in every order of the threads.
// Requires: the pointers of `call`, other than the three above, and of `lists` are GPU memory; each entry of
//   lists.fields has cell_blocks as the range and group_begin of block_count + 1 entries; status_record is GPU memory
//   of one entry.
// Returns kDone when *answer holds the outcome (a failure of a pass is an outcome, not a failed call), kOutOfMemory
// when a copy of the ranges or the failure buffer could not be allocated, kCallFailed when a launch or a copy failed.
// *answer is unspecified unless the status is kDone.
RunOnCallStatus GridToParticlesOnGpu(
    const GridToParticlesCall& call,
    const GridToParticlesGpuLists& lists,
    TransferStatusRecord* status_record,
    GridToParticlesGpuAnswer* answer
);

// The local bytes per thread that the stack paragraph of this file's header states, and that the GPU test pins: the
// largest local memory any GPU function of GridToParticlesOnGpu may keep, on the architecture where it keeps the most
// (sm_120). Bytes.
inline constexpr std::uint64_t kGridToParticlesStackBytes = 4336;

// Raises *largest_bytes to the most local memory per thread that any GPU function of GridToParticlesOnGpu keeps, as the
// compiler sized it (cudaFuncGetAttributes, localSizeBytes): the status reset, the two passes and the failure write of
// each pass. Requires: largest_bytes is not null. Fails: kCallFailed  a query failed; all five reads run before any
// error is checked, so *largest_bytes is then raised
//        by every read that succeeded, including those after the failing one
RunOnCallStatus ReadGridToParticlesStackOnGpu(std::uint64_t* largest_bytes);

}  // namespace fluidity::transfer
