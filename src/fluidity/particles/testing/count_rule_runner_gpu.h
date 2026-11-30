// The GPU runner of count_rule_on_gpu.test.cc, private to particles/: the cut of one cell's run into chunks, made by
// the GPU function that makes it in a pass.
//
// Purpose: let a test run the visit of one active cell's particles (ApplyToEachChunkOfRun of
//   particles/adjust_particle_count_steps.h) on the GPU for a run of any length and compare the chunk of every particle
//   with ComputeCellChunks on the CPU, byte for byte.
//
// Idea: in a pass one thread cuts a whole cell's run, so the chunks do not depend on how the particles of the cell
//   fall into thread blocks of the particle launch. The runner copies a run to the GPU, runs one thread over it, and
//   copies the chunk number of each particle back.
//   Example: a run of 600 particles with ids in ascending order, all of one class and too small: the chunks 0 to 74
//   hold eight each and the particle at position 599 is in chunk 74.
//
// Owns:    ComputeChunkNumbersOnGpu
// Uses:    RunOnCallStatus (base/run_on_call.h), CellRun (particles/adjust_particle_count_steps.h),
//          ParticleSizeLevel (particles/particle_fields.h), SizeLevel (grid/grid_ids.h), PlateSide
//          (contact/solid_shapes.h)
// Used by: tests/particles/count_rule_on_gpu.test.cc, and testing/count_rule_runner_gpu.cu, which defines it
// Read:    docs/method-paper/fluidity-method.typ <proc-adjust-particle-count>

#pragma once

#include <cstdint>
#include <span>

#include "fluidity/base/run_on_call.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/particles/particle_fields.h"

namespace fluidity::particles {

// Writes to chunk_numbers[p] the chunk of the particle at run position p, or kNoChunk when it is not too small for a
// cell of size level `cell_size_level`, by one GPU thread running ApplyToEachChunkOfRun, and sets *chunk_count to the
// number of chunks. The arrays are CPU memory of one entry for each run position; plate_side may be empty (the run then
// holds one side).
// Requires: the three arrays have the same length, which is 1 or more, and chunk_numbers has that length.
// Fails: kOutOfMemory  the GPU memory of the call could not be had
//        kCallFailed   a GPU function did not start or failed, or a copy failed
RunOnCallStatus ComputeChunkNumbersOnGpu(
    std::span<const ParticleSizeLevel> size_level,
    std::span<const std::uint8_t> flags,
    std::span<const contact::PlateSide> plate_side,
    grid::SizeLevel cell_size_level,
    std::span<std::uint32_t> chunk_numbers,
    std::uint32_t* chunk_count
);

}  // namespace fluidity::particles
