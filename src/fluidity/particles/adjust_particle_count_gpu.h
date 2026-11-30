// The GPU half of AdjustParticleCount, private to particles/: the declarations of what
// particles/adjust_particle_count_gpu.cu defines.
//
// Purpose: let particles/adjust_particle_count_cpu.cc start the launches of a count pass without including a CUDA
//   header.
//
// Idea: the CPU half owns the order of work: it reads the tally after the counting launches, checks the room and the
//   ids, turns the counts into places with ComputeExclusivePrefixSum, and reads the energies. The functions here are
//   the launches in between, each a thin loop over a step of particles/adjust_particle_count_steps.h with one thread
//   for each item: the particles, the cell places or the blocks of a range. Every pointer is GPU memory. No function
//   waits for the GPU except where it says so: the CPU half's reads of GPU memory wait. The CPU half runs the same
//   chain with CPU functions of the same signatures (a loop over the items of the same steps). This header is used only
//   when GPU code is compiled in, so the CPU file names it only under `#if defined(FLUIDITY_HAS_GPU)`. It uses the
//   C++20 subset and includes no CPU-only header.
//
// Stack: a thread that decides a chunk keeps the eight particles of the chunk and the merge made from them as locals,
//   and the thread that writes a merged particle also keeps the fractions of its members. ptxas (-Xptxas=-v, release
//   build, the build log of the CUDA container) gave the GPU functions of this file these stack frames: WriteCells
//   2,112 bytes on sm_86 (1,808 on sm_89 and sm_120), AddBlockEnergies 1,888 bytes on sm_86 and sm_89 (1,808 on
//   sm_120), CountCells 1,248 to 1,264 bytes, CountParticles 200 bytes (its tally with the counters of the
//   generations), and none for the others. kCountRuleStackBytes is the largest, 2,112 bytes per thread, more than the
//   driver's default stack of 1,024 bytes, so BuildCountRuleStackEstimate (particles/adjust_particle_count.h) gives the
//   run's memory plan the entry for it, and BuildParticles reserves it at setup (ReserveCountRuleStackOnGpu through
//   ApplyCountRuleStack), so a GPU too full for it fails there. A test pins the number.
//
// Owns:    CountParticlesOnGpu, CountCellsOnGpu, WriteBlockItemCountsOnGpu, ScanBlockItemCountsOnGpu,
//          AddBlockEnergiesOnGpu, WriteParticlesOnGpu, WriteCellsOnGpu, WaitForCountRuleOnGpu, kCountRuleStackBytes,
//          ComputeLargestCountRuleStackOnGpu, ReserveCountRuleStackOnGpu, ComputeCountRuleResidentThreadsOnGpu
// Uses:    RunOnCallStatus (base/run_on_call.h), CountRuleInputs, CountRulePlaces, CountRuleOutputs, CountRuleStatus
//          (particles/adjust_particle_count_steps.h)
// Used by: particles/adjust_particle_count_cpu.cc, and particles/adjust_particle_count_gpu.cu, which defines them
// Read:    docs/method-paper/fluidity-method.typ <proc-adjust-particle-count>

#pragma once

#include <cstddef>
#include <cstdint>

#include "fluidity/base/run_on_call.h"
#include "fluidity/particles/adjust_particle_count_steps.h"

namespace fluidity::particles {

// Counting launch, one thread for each particle of the range: ComputeParticleCountAt, and the tally of each thread
// added to *status with integer atomic additions, so the totals do not depend on the order of the threads.
// Requires: fields.particle_count is 1 or more; particle_counts has fields.particle_count entries; status is GPU memory
//   of one record; the pointers of `input` are GPU memory.
// Fails: kCallFailed  a launch did not start
RunOnCallStatus
CountParticlesOnGpu(const CountRuleInputs& input, std::uint32_t* particle_counts, CountRuleStatus* status);

// Counting launch, one thread for each cell place of the range (64 for each block): ComputeCellCountAt, the tallies
// added to *status as above. A range of no block does nothing.
// Requires: cell_counts has 64 entries for each block of the range; the rest as CountParticlesOnGpu.
// Fails: kCallFailed  a launch did not start
RunOnCallStatus CountCellsOnGpu(const CountRuleInputs& input, std::uint32_t* cell_counts, CountRuleStatus* status);

// One thread for each block of the range: writes ComputeNewParticlesOfBlock to block_items[block * places.id_stride +
// places.material_rank]. A range of no block does nothing.
// Requires: places hold the prefix sums of the counts and their totals; block_items has the entry of every block.
// Fails: kCallFailed  a launch did not start
RunOnCallStatus
WriteBlockItemCountsOnGpu(const CountRuleInputs& input, const CountRulePlaces& places, std::uint64_t* block_items);

// One thread does an exclusive prefix sum, in order, of block_items[0 .. entry_count - 1] in place: block by block and,
// inside a block, material by material, so entry [block * stride + material_rank] becomes the number of new particles
// of every material in the earlier blocks and of the earlier materials in its own block: the ids given before it.
// Requires: block_items is GPU memory of entry_count entries; entry_count is 1 or more.
// Fails: kCallFailed  the launch did not start
RunOnCallStatus ScanBlockItemCountsOnGpu(std::uint64_t* block_items, std::size_t entry_count);

// One thread for each block of the range: ApplyBlockEnergiesAt. Continues the partials of the materials before this
// one, so the materials must be launched in order. A range of no block does nothing.
// Requires: energy_change and energy_lost are GPU memory of one entry for each block; the arrays the steps read have
//   not been written since the counting launches.
// Fails: kCallFailed  a launch did not start
RunOnCallStatus AddBlockEnergiesOnGpu(const CountRuleInputs& input, double* energy_change, double* energy_lost);

// Writing launch, one thread for each particle of the range: ApplyParticleWriteAt.
// Requires: fields.particle_count is 1 or more; the counts were summed into `places`; the removal marks and the new
//   merge_wait_passes of the range are free to write.
// Fails: kCallFailed  a launch did not start
RunOnCallStatus
WriteParticlesOnGpu(const CountRuleInputs& input, const CountRulePlaces& places, const CountRuleOutputs& outputs);

// Writing launch, one thread for each cell place of the range: ApplyCellWriteAt. A range of no block does nothing.
// Requires: as WriteParticlesOnGpu.
// Fails: kCallFailed  a launch did not start
RunOnCallStatus
WriteCellsOnGpu(const CountRuleInputs& input, const CountRulePlaces& places, const CountRuleOutputs& outputs);

// Waits for every GPU call made so far and checks how they ended.
// Fails: kCallFailed  a launch or copy failed while the GPU ran it
RunOnCallStatus WaitForCountRuleOnGpu();

// The local bytes per thread that the stack sentence of this file's header states, and that a test pins: the largest
// local memory any GPU function of this file may keep. Bytes.
inline constexpr std::uint64_t kCountRuleStackBytes = 2112;

// Reads the largest local memory per thread, in bytes, that the compiler gave any GPU function of this file
// (cudaFuncGetAttributes, localSizeBytes).
// Fails: kCallFailed  a query failed; *bytes_per_thread is then unchanged
RunOnCallStatus ComputeLargestCountRuleStackOnGpu(std::uint64_t* bytes_per_thread);

// Raises the per-thread stack of the current GPU to at least bytes_per_thread (cudaDeviceSetLimit with
// cudaLimitStackSize); a stack already large enough is left as it is. The limit belongs to the GPU's context and the
// driver keeps it until the process ends.
// Fails: kOutOfMemory  the GPU could not provide the stack; the error is cleared, so the next GPU call does not see it
//        kCallFailed   another query or the setting failed, or the GPU gave a smaller stack than asked
RunOnCallStatus ReserveCountRuleStackOnGpu(std::uint64_t bytes_per_thread);

// Reads the threads the current GPU can hold at once: maxThreadsPerMultiProcessor x multiProcessorCount, the number of
// threads the driver keeps a stack for.
// Fails: kCallFailed  a query failed; *resident_threads is then unchanged
RunOnCallStatus ComputeCountRuleResidentThreadsOnGpu(std::uint64_t* resident_threads);

}  // namespace fluidity::particles
