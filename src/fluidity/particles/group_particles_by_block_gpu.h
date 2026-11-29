// The GPU half of GroupParticlesByBlock, private to particles/: the declarations of what
// particles/group_particles_by_block_gpu.cu defines.
//
// Purpose: let particles/group_particles_by_block_cpu.cc start the launches of a grouping without including a CUDA
//   header.
//
// Idea: the CPU half owns the order of work: it builds the keys, sorts with BuildStableOrder, checks the result and
//   moves the arrays. The functions here are the launches in between, each a thin loop over a per-item function of
//   particles/group_particles_by_block_steps.h, with one thread for each item. The check of how far particles moved
//   (CheckGrouping) takes two launches, as CheckParticles does: the lowest id that moved too far by an integer
//   minimum, then the failure of that id written by the one thread that holds it. Every pointer is GPU memory. No
//   function waits for the GPU except where it says so: the CPU half's reads of GPU memory wait. This header is used
//   only when GPU code is compiled in, so the CPU file names it only under `#if defined(FLUIDITY_HAS_GPU)`. It uses
//   the C++20 subset and includes no CPU-only header.
//
// Owns:    FillIdKeysOnGpu, FindLowestOutsideIdOnGpu, CountKeptOnGpu, WriteGroupTablesOnGpu, GatherArrayOnGpu,
//          GatherArrayInPlaceOnGpu, ClearBytesOnGpu, WaitForGroupingOnGpu, FindLowestMovedTooFarIdOnGpu,
//          WriteMovedTooFarFailureOnGpu
// Uses:    RunOnCallStatus (base/run_on_call.h), GroupingInputs, GroupTablesCall, GatherCall, MovedTooFarInputs
//          (particles/group_particles_by_block_steps.h), ParticlesFailure (particles/particles_error.h)
// Used by: particles/group_particles_by_block_cpu.cc, and particles/group_particles_by_block_gpu.cu, which defines them
// Read:    docs/method-paper/fluidity-method.typ <proc-group-particles>

#pragma once

#include <cstddef>
#include <cstdint>

#include "fluidity/base/run_on_call.h"
#include "fluidity/particles/group_particles_by_block_steps.h"
#include "fluidity/particles/particles_error.h"

namespace fluidity::particles {

// Sets the key of every item to its id, one thread for each item.
// Requires: input.item_count is 1 or more; the pointers of `input` are GPU memory.
// Fails: kCallFailed  a launch did not start
RunOnCallStatus FillIdKeysOnGpu(const GroupingInputs& input);

// Sets the key of every item to its grouping key, and sets *lowest_outside_id to the lowest id of a kept item that lies
// in no active cell, or to kNoFailingParticleId when none does.
//
// Method: one thread resets the entry, then one thread for each item writes its key and offers the id of an outside
//   item to the entry with an integer atomic minimum, so the entry holds the lowest id whatever the order of the
//   threads. No floating-point atomic is used. The CPU half's read of the entry waits for the GPU.
// Requires: input.item_count is 1 or more; input.tables are the GPU tables of a built grid; lowest_outside_id is GPU
//   memory of one entry.
// Fails: kCallFailed  a launch did not start
RunOnCallStatus FindLowestOutsideIdOnGpu(const GroupingInputs& input, std::uint64_t* lowest_outside_id);

// Sets *kept_count to the number of kept items: the places of the sorted order whose key is below
// kDroppedGroupingKey. One thread does the search.
// Requires: the keys in `order` ascend; item_count is 1 or more; kept_count is GPU memory of one entry.
// Fails: kCallFailed  the launch did not start
RunOnCallStatus CountKeptOnGpu(
    const std::uint64_t* keys,
    const std::uint32_t* order,
    std::size_t item_count,
    std::uint64_t* kept_count
);

// Writes group_begin (block_count + 1 entries) and cell_begin (64 for each block) with one thread for each entry.
// Requires: the requirements of ApplyGroupBeginAt and ApplyCellBeginAt; the pointers of `call` are GPU memory.
// Fails: kCallFailed  a launch did not start
RunOnCallStatus WriteGroupTablesOnGpu(const GroupTablesCall& call);

// Moves one array into the new order: place j takes the element of item order[j], for the places 0 to
// call.place_count - 1. One launch with one thread for each place copies whole elements.
// Requires: call.place_count is 1 or more; the pointers of `call` are GPU memory; call.destination does not overlap
//   call.newest or call.waiting.
// Fails: kCallFailed  a launch did not start
RunOnCallStatus GatherArrayOnGpu(const GatherCall& call);

// As GatherArrayOnGpu for an array whose newest values are in the buffer being written (call.newest is
// call.destination).
//
// Method: for each 8-byte part of the element (the last may be shorter) one launch gathers the part of every place into
//   the working array and a second launch writes the parts back. The second starts after the first has ended, since
//   the launches run in order on the default stream, so no place is written before every place has been read.
// Requires: as GatherArrayOnGpu; call.working holds 8 bytes for each place; call.part_offset and call.part_bytes are
//   set here.
// Fails: kCallFailed  a launch did not start
RunOnCallStatus GatherArrayInPlaceOnGpu(GatherCall call);

// Sets `count` bytes to 0, one thread for each byte.
// Requires: count is 1 or more; `bytes` is GPU memory.
// Fails: kCallFailed  the launch did not start
RunOnCallStatus ClearBytesOnGpu(std::uint8_t* bytes, std::size_t count);

// Waits for every GPU call made so far and checks how they ended.
// Fails: kCallFailed  a launch or copy failed while the GPU ran it
RunOnCallStatus WaitForGroupingOnGpu();

// Step 1 of the move check: one thread sets *lowest_moved_id to kNoFailingParticleId, then one thread for each particle
// offers the id of a particle that moved too far to it with an integer atomic minimum, so the entry holds the lowest
// such id whatever the order of the threads. The function does not wait: the CPU half's read of the entry does.
// Requires: input.particle_count is 1 or more; the pointers of `input` are GPU memory; lowest_moved_id is GPU memory of
//   one entry.
// Fails: kCallFailed  a launch did not start
RunOnCallStatus FindLowestMovedTooFarIdOnGpu(const MovedTooFarInputs& input, std::uint64_t* lowest_moved_id);

// Step 2, after step 1 and a read of its entry that found an id: the one thread whose particle has the id
// *lowest_moved_id writes its failure to *failure (material_index 0). Does not wait.
// Requires: as step 1; failure is GPU memory of one ParticlesFailure; *lowest_moved_id is the entry step 1 wrote.
// Fails: kCallFailed  a launch did not start
RunOnCallStatus WriteMovedTooFarFailureOnGpu(
    const MovedTooFarInputs& input,
    const std::uint64_t* lowest_moved_id,
    ParticlesFailure* failure
);

}  // namespace fluidity::particles
