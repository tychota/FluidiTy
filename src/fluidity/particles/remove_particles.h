// Removing particles from a try: marks the particles to drop and returns what they amounted to.
//
// Purpose: let a stage take particles out of a material, because they left the domain, passed an outlet or are no
//   longer needed, and tell the caller's ledger how much mass, volume and momentum went with them.
//
// Idea: a particle has an index, its place in the grouped order of the try. RemoveParticles checks a list of indexes,
//   sets the removal mark of each listed particle to 1 plus the reason, and adds up the amounts of those particles. The
//   marked particles stay in the arrays and stay readable. The next GroupParticlesByBlock of the same try drops them,
//   and until then CheckGrouping and CommitTry say kGroupingStale. The indexes are checked on the CPU before anything
//   is written. For particles on the GPU the CPU writes the indexes to the material's working array with one slice
//   write, a GPU function adds the amounts of every 256 entries, the CPU adds those sums in order, and one more GPU
//   function sets the marks.
//   Example: in a material of 6 grouped particles, removing the indexes {1, 4} with kLeftDomain sets the marks of those
//   two to 1 and returns the sum of their two masses; the next grouping leaves 4 particles.
//
// Words:
//   removal mark  one byte per grouped particle, in the try only: 0 kept, 1 plus the RemoveReason removed, 255
//                 replaced by a split or a merge
//   removed amounts  the mass, volumes and momentum of the particles one call marked
// Owns:    RemoveReason, RemoveParticlesResult, RemoveParticles
// Uses:    CPU-only guard (base/cpu_only.h), ParticleAmounts (particles/particle_fields.h), ParticlesTry
//          (particles/particles_try.h), ParticlesFailure (particles/particles_error.h)
// Implementation uses: RemoveParticlesCall and its functions (particles/remove_particles_steps.h), ParticlesStorage
//          (particles/particles_storage.h), BuildFieldsToRead (particles/particles_try.h)
// Used by: the AddNewParticles stage, the split and merge of a resize, the gas marker upkeep, and the tests of the
//          particles module
// Read:    docs/method-paper/fluidity-method.typ <sec-particles>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>

#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particles_error.h"
#include "fluidity/particles/particles_try.h"

namespace fluidity::particles {

// Why particles were removed. The reason changes nothing but the label the caller reports; the removal mark holds
// 1 plus its value.
enum class RemoveReason : std::uint8_t {
  kLeftDomain,
  kThroughOutlet,
  // Not used in the first version: no caller yet. Kept so that the value after it keeps its number.
  kIntoGridOnlyRegion,
  kMarkerNotNeeded,  // A gas marker that gas::FindMarkerChanges no longer wants.
};

struct RemoveParticlesResult {
  ParticleAmounts removed{};  // Summed in index order on the CPU.
};

// Marks the listed particles of a material in the try as removed and returns their amounts. They stay readable until
// the grouping of the same try drops them.
//
// Method: checks, in this order, the material index and the reason, that the try is not a loaded try (one that
//   WriteParticleGroups was called on, which never removes), then the indexes (each below the material's
//   particle count in the try, strictly ascending, none already marked), and then marks. The amounts are those of
//   the newest values of mass, rest_volume, volume_ratio and velocity.for_next_step: the current volume of a particle
//   is volume_ratio * rest_volume and its momentum mass * velocity.for_next_step. On the CPU they are summed in index
//   order. On the GPU the list is cut into runs of 256 entries, each run is summed in list order by one thread, and the
//   CPU adds the run sums in run order, so the GPU sum differs from the CPU one only by rounding. An empty list marks
//   nothing and returns zero amounts. The index of a particle is its place in the grouped order of the try's current
//   grouping. A particle that waits has none, and an index stays valid only until the next grouping.
// Units: kg, m3, kg m/s.
// Order: amounts follow the order of `particle_indexes`, which ascends.
// Example: see the file header.
// Fails: kBadInput          the material index is not below the material count (magnitude the index); the reason is not
//                           a RemoveReason (magnitude its number); the try is a loaded try (magnitude the material
//                           index); an index is not below the material's particle count,
//                           is not above the one before it, or names a particle that already has a removal mark
//                           (magnitude that index). particle_id is 0 and material_index is set.
//        kRunOnCallFailed, kOutOfMemory  a GPU write, GPU function or read failed (magnitude the bytes asked for an
//                           out-of-memory failure)
//        kInternalFault     the removal marks, or the working array of the GPU, hold fewer entries than the indexes
//                           need, or the read of the newest arrays failed in a way no call produces: the limits rule
//                           these out, so no call produces them
//        On failure the try holds the same newest values and nothing is marked, except for a failure of the marking
//        itself on the GPU: then the marks of the listed particles are unspecified and only RejectTry applies.
// Read: docs/method-paper/fluidity-method.typ <sec-particles>
std::expected<RemoveParticlesResult, ParticlesFailure> RemoveParticles(
    ParticlesTry& particles_try,
    std::size_t material_index,
    std::span<const std::size_t> particle_indexes,
    RemoveReason reason
);

}  // namespace fluidity::particles
