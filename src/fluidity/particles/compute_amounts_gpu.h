// The GPU half of ComputeAmounts, private to particles/: the declaration of what particles/compute_amounts_gpu.cu
// defines.
//
// Purpose: let particles/compute_amounts_cpu.cc get the block partials of particles on the GPU, without including a
// CUDA
//   header.
//
// Idea: the CPU half has built the ParticleFields of a range, whose pointers are GPU memory. The function here starts a
//   thin grid-stride loop over ComputeBlockAmountsAt (particles/particle_checks_steps.h), one thread for each block,
//   into one GpuArray of one ParticleAmounts for each block that lives for the call, and copies it to CPU memory. The
//   tree sum over the blocks is not here: the CPU half runs it for both processors, so the sum has the same bits on
//   both. This header is used only when GPU code is compiled in, so the CPU file names it only under `#if
//   defined(FLUIDITY_HAS_GPU)`. It uses the C++20 subset and includes no CPU-only header.
//
// Owns:    ComputeAmountsPerBlockOnGpu
// Uses:    RunOnCallStatus (base/run_on_call.h), ParticleFields and ParticleAmounts (particles/particle_fields.h)
// Used by: particles/compute_amounts_cpu.cc, and particles/compute_amounts_gpu.cu, which defines it
// Read:    docs/method-paper/fluidity-method.typ <sec-particle-checks>

#pragma once

#include "fluidity/base/run_on_call.h"
#include "fluidity/particles/particle_fields.h"

namespace fluidity::particles {

// Writes ComputeBlockAmountsAt of block b to per_block_on_cpu[b] for every block b of fields.cell_blocks, one thread
// for each, then waits for the GPU. A range of no block does nothing. *per_block_on_cpu is written by the final copy
// only, after the GPU function has ended.
// Requires: `fields` has GPU pointers for the arrays mass, rest_volume, volume_ratio, velocity.for_next_step and
//   group_begin; per_block_on_cpu is CPU memory of fields.cell_blocks.block_count entries.
// Fails: kOutOfMemory  the GpuArray of one ParticleAmounts for each block could not be built
//        kCallFailed   the GPU function did not start or failed, or the copy or the free failed
RunOnCallStatus ComputeAmountsPerBlockOnGpu(const ParticleFields& fields, ParticleAmounts* per_block_on_cpu);

}  // namespace fluidity::particles
