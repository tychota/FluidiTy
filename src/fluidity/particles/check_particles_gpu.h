// The GPU half of CheckParticles, private to particles/: the declarations of what particles/check_particles_gpu.cu
// defines.
//
// Purpose: let particles/check_particles_cpu.cc find the lowest failing id of one material on the GPU and read its
//   failure, without including a CUDA header.
//
// Idea: the CPU half has built the ParticleFields of one material and one range, whose pointers are GPU memory. The two
//   functions here start thin grid-stride loops over ComputeCellPlaceFailureAt (particles/particle_checks_steps.h),
//   one thread for each cell place of the range. The first offers the failing id of each cell place to a one-entry
//   buffer with an integer minimum, so the entry holds the lowest failing id whatever the order of the threads; no
//   floating-point atomic is used. The second runs the same rule again and the one thread whose cell place holds
//   that id writes its failure into a one-entry record. Ids are different, so only one thread writes. The CPU half
//   reads the id after the first function and the record after the second; each read waits for the GPU. This header is
//   used only when GPU code is compiled in, so the CPU file names it only under `#if defined(FLUIDITY_HAS_GPU)`. It
//   uses the C++20 subset and includes no CPU-only header.
//
// Owns:    FindLowestFailingIdOnGpu, WriteLowestFailureOnGpu
// Uses:    RunOnCallStatus (base/run_on_call.h), ParticleFields (particles/particle_fields.h), ParticlesFailure
//          (particles/particles_error.h)
// Used by: particles/check_particles_cpu.cc, and particles/check_particles_gpu.cu, which defines them
// Read:    docs/method-paper/fluidity-method.typ <sec-particle-checks>

#pragma once

#include <cstdint>

#include "fluidity/base/run_on_call.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particles_error.h"

namespace fluidity::particles {

// Step 1: one thread sets *lowest_failing_id to kNoFailingParticleId, then one thread for each cell place of
// fields.cell_blocks (64 for each block) offers the id of its failing particle, if any, to it with an integer atomic
// minimum. A range of no block launches only the reset. The function does not wait: the CPU half's read of the entry
// does, so an error while it runs is reported there.
// Requires: `fields` is the read form of one material and a range of blocks of a grouping, with GPU pointers;
//   lowest_failing_id is GPU memory of one entry.
// Fails: kCallFailed  a GPU function did not start
RunOnCallStatus FindLowestFailingIdOnGpu(const ParticleFields& fields, std::uint64_t* lowest_failing_id);

// Step 2, after step 1 and a read of its entry that found a failing id: one thread for each cell place runs the same
// rule, and the thread whose failure has particle_id equal to *lowest_failing_id writes that failure to *failure
// (material_index 0). Nothing is written when no failure has that id. The function does not wait.
// Requires: as step 1; failure is GPU memory of one ParticlesFailure; *lowest_failing_id is the entry step 1 wrote.
// Fails: kCallFailed  a GPU function did not start
RunOnCallStatus WriteLowestFailureOnGpu(
    const ParticleFields& fields,
    const std::uint64_t* lowest_failing_id,
    ParticlesFailure* failure
);

}  // namespace fluidity::particles
