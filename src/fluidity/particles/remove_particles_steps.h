// The work RemoveParticles does for one listed particle, written once so the CPU loop and a GPU thread run the same
// code.
//
// Purpose: give both halves of RemoveParticles (particles/remove_particles.h) one description of a call, one way to add
//   the amounts of the listed particles, and one way to set a removal mark.
//
// Idea: a call lists the indexes of the particles to remove, in ascending order. Each listed particle is visited once.
//   Visiting it adds its amounts and sets its removal mark; the mark is set after every particle has been looked at,
//   because a call that finds one particle already marked must change nothing. The CPU adds the amounts of all
//   listed particles in list order. The GPU cuts the list into runs of kEntriesPerThreadBlock entries, one run for
//   each thread block of the launch that gives each thread one entry. One thread adds a run in list order, and the CPU
//   then adds the run sums in thread block order, so the sum does not depend on how many threads run.
//   Example: 600 listed particles make 3 runs of 256, 256 and 88 entries; run 1 adds the entries 256 to 511.
//
// Words:
//   run  the entries of the list that one thread block of the launch covers when each thread takes one entry
// Owns:    RemoveParticlesCall, kEntriesPerThreadBlock, ComputeRemovalThreadBlockCount, kNoMarkedPosition,
//          RemovalSum, ComputeRemovalSum, ComputeRemovalThreadBlockSum, ApplyRemovalMarkAt
// Uses:    FLUIDITY_CPU_AND_GPU (base/cpu_and_gpu.h), kThreadBlockSize (base/run_on_call.h), Vec3 (base/vec3.h),
//          ParticleAmounts (particles/particle_fields.h)
// Used by: RemoveParticles on the CPU, its GPU half, and the tests of removing
// Read:    docs/method-paper/fluidity-method.typ <sec-particles>

#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "fluidity/base/cpu_and_gpu.h"
#include "fluidity/base/run_on_call.h"
#include "fluidity/base/vec3.h"
#include "fluidity/particles/particle_fields.h"

namespace fluidity::particles {

// Everything one RemoveParticles call reads and writes, as plain pointers and values on the processor that runs it:
// the CPU half fills it after its checks and passes it whole to the functions below, or to the GPU half by value.
struct RemoveParticlesCall {
  std::size_t index_count = 0;  // Entries of particle_indexes, 1 or more.
  // Ascending, each below the try's particle count for the material. Whole-material indexes.
  const std::uint64_t* particle_indexes = nullptr;
  std::uint8_t* removal_marks = nullptr;  // One byte per particle of the try.
  // The newest values of the arrays the amounts read, each at particle 0 of the material.
  const double* mass = nullptr;  // kg.
  const double* rest_volume = nullptr;  // m3.
  const double* volume_ratio = nullptr;  // No unit.
  const Vec3* velocity_for_next_step = nullptr;  // m/s, world.
  std::uint8_t removal_mark = 0;  // What to write: 1 plus the RemoveReason.
};

// The entries of one run: the threads of one thread block, one entry each.
inline constexpr std::size_t kEntriesPerThreadBlock = kThreadBlockSize;

// The runs of a list of `index_count` entries: the last one may be short. 0 for an empty list.
// Example: 600 entries give 3 runs; 256 give 1; 257 give 2.
FLUIDITY_CPU_AND_GPU constexpr std::size_t ComputeRemovalThreadBlockCount(std::size_t index_count) noexcept {
  const std::size_t whole_runs = index_count / kEntriesPerThreadBlock;
  return whole_runs + (index_count % kEntriesPerThreadBlock != 0 ? 1 : 0);
}

// The answer of "no listed particle is marked yet".
inline constexpr std::uint64_t kNoMarkedPosition = ~std::uint64_t{0};

// What one pass over some entries of the list found.
struct RemovalSum {
  ParticleAmounts removed{};  // Summed in list order from 0.
  // The first list position, below the end of the pass, whose particle already has a removal mark; kNoMarkedPosition
  // when none has.
  std::uint64_t first_marked_position = kNoMarkedPosition;
};
// The GPU writes one RemovalSum for each run and the CPU reads it back byte for byte.
static_assert(std::is_trivially_copyable_v<RemovalSum>, "the GPU half copies RemovalSum between processors");
static_assert(sizeof(RemovalSum) == 56, "the CPU and the GPU read one layout of RemovalSum");

// Adds the amounts of the particles at list positions [first_position, end_position) in list order, and finds the
// first of them that already has a removal mark.
//
// Method: for each position in turn, adds the particle's mass, rest volume, volume_ratio * rest_volume and
//   mass * velocity (each axis) to the running sums that start at 0, and notes the position when the particle's
//   removal mark is not 0 and no earlier position was noted. The amounts of a marked particle are added too: the
//   caller rejects the call, so its amounts are never reported.
// Units: kg, m3, kg m/s.
// Example: positions 0 and 1 list particles of mass 2 kg and 3 kg at velocity {1, 0, 0} m/s: removed.mass 5,
//   removed.momentum.x 5, first_marked_position kNoMarkedPosition.
// Requires: call.particle_indexes and every array of `call` hold a value for every listed index; first_position is at
//   most end_position and end_position at most call.index_count.
// NOLINTBEGIN(bugprone-easily-swappable-parameters): a first and an end position, as the callers name them.
FLUIDITY_CPU_AND_GPU inline RemovalSum
ComputeRemovalSum(const RemoveParticlesCall& call, std::size_t first_position, std::size_t end_position) noexcept {
  RemovalSum sum;
  for (std::size_t position = first_position; position < end_position; ++position) {
    const std::uint64_t particle_index = call.particle_indexes[position];
    const double mass = call.mass[particle_index];
    const double rest_volume = call.rest_volume[particle_index];
    const double current_volume = call.volume_ratio[particle_index] * rest_volume;
    const Vec3 velocity = call.velocity_for_next_step[particle_index];
    sum.removed.mass += mass;
    sum.removed.rest_volume += rest_volume;
    sum.removed.current_volume += current_volume;
    sum.removed.momentum.x += mass * velocity.x;
    sum.removed.momentum.y += mass * velocity.y;
    sum.removed.momentum.z += mass * velocity.z;
    if (call.removal_marks[particle_index] != 0 && sum.first_marked_position == kNoMarkedPosition) {
      sum.first_marked_position = position;
    }
  }
  return sum;
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// Adds the amounts of one run, the entries [run * kEntriesPerThreadBlock, (run + 1) * kEntriesPerThreadBlock) of the
// list, or fewer for the last run, and finds the first marked particle among them.
//
// Method: ComputeRemovalSum over the run, so a thread sums its run in list order whatever the launch.
// Example: see the file header.
// Requires: run is below ComputeRemovalThreadBlockCount(call.index_count); the requirements of ComputeRemovalSum.
FLUIDITY_CPU_AND_GPU inline RemovalSum
ComputeRemovalThreadBlockSum(const RemoveParticlesCall& call, std::size_t run) noexcept {
  const std::size_t first_position = run * kEntriesPerThreadBlock;
  const std::size_t after_run = first_position + kEntriesPerThreadBlock;
  const std::size_t end_position = after_run < call.index_count ? after_run : call.index_count;
  return ComputeRemovalSum(call, first_position, end_position);
}

// Sets the removal mark of the particle at one list position to call.removal_mark.
// Requires: position is below call.index_count. Two positions never name one particle, since the indexes ascend.
FLUIDITY_CPU_AND_GPU inline void ApplyRemovalMarkAt(const RemoveParticlesCall& call, std::size_t position) noexcept {
  call.removal_marks[call.particle_indexes[position]] = call.removal_mark;
}

}  // namespace fluidity::particles
