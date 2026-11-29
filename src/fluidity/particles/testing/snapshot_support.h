// Test-only: a state of particles to take a snapshot of, and the comparison of two snapshots.
//
// Purpose: give the tests of snapshots one way to fill every material of a Particles with grouped, committed values
//   that no array repeats, and one function that names the first way two snapshots differ.
//
// Idea: ApplyAddOfEveryMaterial adds particles to every material in one try, so each carried array of each
//   material gets values drawn with SplitMix64 of kTestSeed, then groups them on the grid and commits the try.
//   FindFirstSnapshotDifference compares the numbers of two snapshots and then every array, value by value: a double
//   by its bits, so a NaN or a negative zero counts, and a struct by its fields, never by its bytes, because a struct
//   may hold padding.
//   Example: two snapshots that differ in the third mass of the second material give the sentence
//   "material 1: mass[2] differs".
//
// Words:
//   snapshot  a ParticlesSnapshot (particles/particles_snapshot.h)
// Owns:    ApplyAddOfEveryMaterial, RestoredParticles, BuildRestoredParticles, FindFirstSnapshotDifference
// Uses:    CPU-only guard (base/cpu_only.h), Particles (particles/particles.h), ParticlesSnapshot
//          (particles/particles_snapshot.h), StaggeredGrid (grid/staggered_grid.h), ParticlesFailure
//          (particles/particles_error.h)
// Implementation uses: AddParticles (particles/add_particles.h), GroupParticlesByBlock
//          (particles/group_particles_by_block.h), BuildTry, CommitTry (particles/particles_try.h), SplitMix64
//          (particles/testing/particles_support.h)
// Used by: the tests of snapshots in the particles module, never the library itself
// Read:    docs/method-paper/fluidity-method.typ <sec-particles>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <span>
#include <string>

#include "fluidity/base/run_memory.h"
#include "fluidity/base/run_on.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/particles/particles.h"
#include "fluidity/particles/particles_error.h"
#include "fluidity/particles/particles_snapshot.h"

namespace fluidity::particles {

// Adds `count_each` particles to every material of `particles` in one try, groups them on `grid` and commits the try
// at time 0.25 s, so state_version is 1 and every array holds drawn values. Positions lie in [1,4)^3 m, so `grid` must
// hold that cube (the grid of three blocks and the centre-split grid do). Velocity, mass, rest volume, volume ratio,
// fitted velocity change, size level (0 to 2), springy deformation, permanent volume change and plate side are drawn
// for every material that carries them; ingredient fractions are ingredient_count drawn numbers over their sum.
// Requires: `particles` are on the CPU, freshly built, with room for `count_each` particles and `count_each` waiting
//   particles in every material; `grid` is on the CPU.
// Fails: the failure of the first call that fails: BuildTry, AddParticles, GroupParticlesByBlock, CommitTry.
std::expected<void, ParticlesFailure>
ApplyAddOfEveryMaterial(Particles& particles, const grid::StaggeredGrid& grid, std::size_t count_each);

// Particles built from a snapshot, with the run memory they live in. The memory is declared first, so it is destroyed
// after the particles.
struct RestoredParticles {
  std::unique_ptr<RunMemory> run_memory;
  std::expected<Particles, ParticlesFailure> particles;
};

// Builds particles for `materials` on `run_on` in a run memory of exactly the bytes of the memory estimate, then calls
// BuildParticlesFromSnapshot with `snapshot` and `grid`. `particles` holds its failure, or kOutOfMemory (magnitude 0)
// when the run memory could not be built.
// Requires: `grid` is on the CPU, as BuildParticlesFromSnapshot asks.
RestoredParticles BuildRestoredParticles(
    std::span<const MaterialParticlesSettings> materials,
    std::size_t max_added_per_try,
    std::uint32_t max_cell_blocks,
    RunOn run_on,
    const ParticlesSnapshot& snapshot,
    const grid::StaggeredGrid& grid
);

// Compares two snapshots. Returns the empty string when they are equal in time, state_version, next_particle_id,
// is_full, every material's id, ingredient_count and particle_count, and every array, and otherwise one sentence that
// names the first difference, in that order.
std::string FindFirstSnapshotDifference(const ParticlesSnapshot& expected, const ParticlesSnapshot& actual);

}  // namespace fluidity::particles
