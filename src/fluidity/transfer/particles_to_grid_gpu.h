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
// Owns:    ParticlesToGridGpuLists, ParticlesToGridGpuAnswer, ParticlesToGridOnGpu, ReadParticlesToGridStackOnGpu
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

// Raises *largest_bytes to the most local memory per thread that any GPU function of ParticlesToGridOnGpu keeps, as the
// compiler sized it: the check of a particle, the sums of a particle and the sums of a face. The face thread keeps the
// most (the cells near the face, the face's partial sums and its sides). A function above the driver's default stack of
// 1,024 bytes is a function the hardware run must report.
// Requires: largest_bytes is not null.
// Fails: kCallFailed  a query failed; *largest_bytes is then unchanged or raised by the functions read before it
RunOnCallStatus ReadParticlesToGridStackOnGpu(std::uint64_t* largest_bytes);

}  // namespace fluidity::transfer
