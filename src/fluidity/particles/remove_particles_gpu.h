// The GPU half of RemoveParticles, private to particles/: the declarations of what
// particles/remove_particles_gpu.cu defines.
//
// Purpose: let particles/remove_particles_cpu.cc reach the GPU functions without including a CUDA header.
//
// Idea: the CPU half has checked the indexes, written them to the material's working array and filled a
//   RemoveParticlesCall whose pointers are GPU memory. The GPU half sums the amounts of each run of the list into
//   CPU memory, which the CPU half then reads, and, once the CPU half has found that no listed particle is marked,
//   sets the marks. It exists only in a build with GPU code, so particles/remove_particles_cpu.cc names it only under
//   `#if defined(FLUIDITY_HAS_GPU)`. This file uses the C++20 subset and includes no CPU-only header.
//
// Owns:    ComputeRemovalSumsOnGpu, ApplyRemovalMarksOnGpu
// Uses:    RunOnCallStatus (base/run_on_call.h), RemoveParticlesCall, RemovalSum
//          (particles/remove_particles_steps.h)
// Used by: particles/remove_particles_cpu.cc, tests/particles/remove_particles_on_gpu.test.cc, and
//          particles/remove_particles_gpu.cu, which defines them
// Read:    docs/method-paper/fluidity-method.typ <sec-particles>

#pragma once

#include "fluidity/base/run_on_call.h"
#include "fluidity/particles/remove_particles_steps.h"

namespace fluidity::particles {

// Sums the amounts of every run of the list on the GPU, one thread for each run, and copies the run sums to
// `run_sums`, which is CPU memory of ComputeRemovalThreadBlockCount(call.index_count) entries.
//
// Method: takes GPU memory for the run sums, starts one GPU function that gives each thread its runs with a grid
//   stride and stores ComputeRemovalThreadBlockSum of each, waits for the GPU, copies the sums to the CPU and frees the
//   GPU memory. Writes no mark.
// Example: 600 listed particles give 3 run sums, of the entries 0 to 255, 256 to 511 and 512 to 599.
// Requires: call.index_count is 1 or more; every pointer of `call` is GPU memory; run_sums holds the entries above.
// Fails: kOutOfMemory  the GPU memory for the run sums could not be taken; nothing was written
//        kCallFailed   a GPU function, a wait, a copy or a free failed; *run_sums is then unspecified
RunOnCallStatus ComputeRemovalSumsOnGpu(const RemoveParticlesCall& call, RemovalSum* run_sums);

// Sets the removal mark of every listed particle on the GPU, one GPU function for all, and waits for it.
// Example: the list {1, 4} and removal_mark 3 leaves removal_marks[1] and removal_marks[4] at 3.
// Requires: call.index_count is 1 or more; every pointer of `call` is GPU memory.
// Fails: kCallFailed  a GPU function or the wait failed; the marks are then unspecified
RunOnCallStatus ApplyRemovalMarksOnGpu(const RemoveParticlesCall& call);

}  // namespace fluidity::particles
