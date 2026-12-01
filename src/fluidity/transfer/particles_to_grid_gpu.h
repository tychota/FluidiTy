// The GPU half of ParticlesToGrid, private to transfer/: the declarations of what
// transfer/particles_to_grid_gpu.cu defines.
//
// Purpose: let transfer/particles_to_grid_cpu.cc start the three passes of ParticlesToGrid on the GPU without including
//   a CUDA header.
//
// Idea: the CPU half has checked the call, built the arrays of the particles on the GPU and written the offsets of the
//   materials. The functions here are the launches: one thread for each counted particle in passes 1 and 2, one thread
//   for each face place of the range in pass 3, each a thin loop over a per-item function of
//   transfer/particles_to_grid_steps.h. Each thread writes only its own particle's sums or its own face. The first
//   failure is kept with an integer atomic minimum of its failure key in the status record, so it does not depend on
//   the order of the threads; no floating-point atomic is used. Only the status record comes back, with one failure
//   when a pass failed: the thread that holds the failing item writes it to a one-entry buffer that is read once, on
//   that path only. This header is used only when GPU code is compiled in, so the CPU file names it only under
//   `#if defined(FLUIDITY_HAS_GPU)`. It uses the C++20 subset and includes no CPU-only header.
//
// Stack: ptxas (-Xptxas=-v, release build, the build log of the CUDA container, CUDA 13.4.1) gave the GPU functions of
//   transfer/particles_to_grid_gpu.cu these stack frames, in bytes for each thread (sm_86 and sm_89, then sm_120 when
//   it differs): SumWeightsOfParticles (pass 2) 3,448 (2,768 on sm_120), WriteFailureOfParticle 3,440 (2,768 on
//   sm_120), SumFacesOfRange (pass 3) 1,656, WriteFailureOfFace 1,656, CheckValuesOfParticles (pass 1) 0 and
//   ResetStatusRecord 0. The pass-2 thread keeps the largest frame: the list of the faces near its particle, its
//   weights and the grid's search for them (grid/nearby_face_weights.h). kParticlesToGridStackBytes is the largest,
//   3,448 bytes per thread, more than the driver's default stack of 1,024 bytes, so BuildTransferStackEstimate
//   (transfer/transfer_memory_estimate.h) gives the run's memory estimate the entry for it, and BuildTransferBuffers on
//   the GPU reserves the largest need of the four stages at setup (today the grid-to-particles stage, 4,336 bytes;
//   this stage's own read is ReserveParticlesToGridStackOnGpu), so a GPU too full for it fails there. The GPU test
//   reads the frames the compiler gave on the hardware, writes the largest to the notes and fails when it is above this
//   number.
//
// Owns:    ParticlesToGridGpuLists, ParticlesToGridGpuAnswer, ParticlesToGridOnGpu, kParticlesToGridStackBytes,
//          ReadParticlesToGridStackOnGpu, ReserveParticlesToGridStackOnGpu, ComputeParticlesToGridResidentThreadsOnGpu
// Uses:    RunOnCallStatus (base/run_on_call.h), Mat3 (base/mat3.h), ParticleFields (particles/particle_fields.h),
//          ParticlesToGridCall (transfer/particles_to_grid_steps.h), TransferFailure (transfer/transfer_error.h),
//          TransferStatusRecord (transfer/transfer_status_record.h)
// Used by: transfer/particles_to_grid_cpu.cc, the GPU test of ParticlesToGrid, and
//          transfer/particles_to_grid_gpu.cu, which defines them
// Read:    docs/method-paper/fluidity-method.typ <sec-transfer>

#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

#include "fluidity/base/mat3.h"
#include "fluidity/base/run_on_call.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/transfer/particles_to_grid_steps.h"
#include "fluidity/transfer/transfer_error.h"
#include "fluidity/transfer/transfer_status_record.h"

namespace fluidity::transfer {

// The three lists of a call that live in CPU memory and that the GPU half copies to the GPU for the call.
struct ParticlesToGridGpuLists {
  // One entry for each material index of the try, its pointers GPU memory; the entry of a material that is not counted
  // is never read.
  std::span<const particles::ParticleFields> fields;
  // The counted material indexes, ascending, at least one.
  std::span<const std::uint32_t> counted_material_index;
  // One pointer for each material index to that material's matrices in GPU memory (null for a material with none), or
  // empty when no material has an internal force.
  std::span<const Mat3* const> internal_force_per_area;
};

// What ParticlesToGridOnGpu found.
struct ParticlesToGridGpuAnswer {
  TransferFailure failure;  // The first failure, in the order of the passes, or error kNone.
  std::uint64_t face_count_from_particles = 0;  // Faces of the range written with kind kFromParticles.
  std::uint64_t face_count_too_few_particles = 0;  // Faces of the range written with kind kTooFewParticles.
};

// Runs the three passes of ParticlesToGrid on the GPU and tells what they found.
//
// Method: 1 copies the three lists of `lists` to the GPU and points `call.face_sums` at the copies (the members
//   fields, counted_material_index and internal_force_per_area of `call` are not read; its other pointers are GPU
//   memory). 2 One thread sets *status_record to no failure and zero counts. 3 Pass 1: one thread for each counted
//   particle runs CheckParticleAt and offers a failure to the status record with an integer atomic minimum of its key.
//   4 The GPU half waits for the GPU and reads the record; a failure of pass 1 ends the call. 5 Pass 2:
//   ApplyParticleSumsAt in the same way, with the same read and the same end. 6 Pass 3: one thread for each face place
//   of the range runs ApplyFaceSumsAt, offers a failure with its key and adds the face's kind to the integer counts of
//   the record. 7 The record is read and, when a pass failed, one more launch lets the thread that holds the smallest
//   key write its failure to a one-entry buffer, which is read. A pass with no item is skipped. Integer minima and sums
//   give the same values in every order of the threads.
// Requires: call.blocks lies inside the grid's blocks; call.counted_particle_count is the sum of the particle counts of
//   the counted materials; lists.counted_material_index has call.face_sums.counted_count entries; the pointers of
//   `call`, other than the three above, and of `lists` are GPU memory; call.face_sums.material_offset holds the
//   offsets of the materials (written by the caller); status_record is GPU memory of one entry.
// Returns kDone when *answer holds the outcome (a failure of a pass is an outcome, not a failed call), kOutOfMemory
// when a copy of a list or the failure buffer could not be allocated, kCallFailed when a launch or a copy failed.
// *answer is unspecified unless the status is kDone.
RunOnCallStatus ParticlesToGridOnGpu(
    const ParticlesToGridCall& call,
    const ParticlesToGridGpuLists& lists,
    TransferStatusRecord* status_record,
    ParticlesToGridGpuAnswer* answer
);

// The local bytes per thread that the stack paragraph of this file's header states, and that the GPU test pins: the
// largest local memory any GPU function of ParticlesToGridOnGpu may keep. Bytes.
inline constexpr std::uint64_t kParticlesToGridStackBytes = 3448;

// Raises *largest_bytes to the most local memory per thread that any GPU function of ParticlesToGridOnGpu keeps, as the
// compiler sized it (cudaFuncGetAttributes, localSizeBytes): the status reset, the three passes, and the two failure
// writes.
// Requires: largest_bytes is not null.
// Fails: kCallFailed  a query failed; all six reads run before any error is checked, so *largest_bytes is then raised
//        by every read that succeeded, including those after the failing one
RunOnCallStatus ReadParticlesToGridStackOnGpu(std::uint64_t* largest_bytes);

// Raises the per-thread stack of the current GPU to at least bytes_per_thread (cudaDeviceSetLimit with
// cudaLimitStackSize), so the first launch never has to grow it. A stack already large enough is left as it is. The
// limit belongs to the GPU's context and the driver keeps it until the process ends.
// Fails: kOutOfMemory  the GPU could not provide the stack; the error is cleared, so the next GPU call does not see it
//        kCallFailed   another query or the setting failed, or the GPU gave a smaller stack than asked
RunOnCallStatus ReserveParticlesToGridStackOnGpu(std::uint64_t bytes_per_thread);

// Reads the threads the current GPU can hold at once: maxThreadsPerMultiProcessor x multiProcessorCount, the number of
// threads the driver keeps a stack for.
// Fails: kCallFailed  a query failed; *resident_threads is then unchanged
RunOnCallStatus ComputeParticlesToGridResidentThreadsOnGpu(std::uint64_t* resident_threads);

}  // namespace fluidity::transfer
