// The try of the particles: the changes of one step or one resize, kept apart until they are committed.
//
// Purpose: let a step add particles, group them and read the newest values of every array without touching the
//   committed values, and then either commit the try or drop it.
//
// Idea: every array has two buffers, and one of them holds the committed values. A ParticlesTry never writes the
//   committed buffer. An array that the try changes is written in its other buffer, and from then on a read of the
//   try sees that buffer. CommitTry makes the other buffers the committed ones without copying an array; RejectTry,
//   or dropping the ParticlesTry, forgets which buffers were written, so the committed values, the ids and the
//   versions are as before BuildTry. Particles added in a try wait in a list until GroupParticlesByBlock gives them a
//   place, and a try adds and removes only before it groups, so a committed state never holds a waiting particle or
//   a removal mark.
//   Example: a try that adds 2 particles to a material of 5 and groups holds 7 particles, ids 6 and 7 for the new
//   ones, and CommitTry then adds one to state_version and sets time.
//
// Words:
//   newest value  the value a read of the try sees: the try buffer of an array the try changed, else the committed one
// Owns:    ParticlesTry, BuildTry, BuildFieldsToRead (of a try), CommitTry, RejectTry
// Uses:    CPU-only guard (base/cpu_only.h), Particles (particles/particles.h), ParticleFields
//          (particles/particle_fields.h), ParticlesFailure (particles/particles_error.h), CellBlockRange
//          (grid/grid_ids.h)
// Implementation uses: ParticlesStorage (particles/particles_storage.h), BuildFieldsFromBuffers
//          (particles/particles_storage.h)
// Used by: AddParticles, GroupParticlesByBlock, the stages of a step, and the tests of the particles module
// Read:    docs/method-paper/fluidity-method.typ <sec-particle-try>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <cstddef>
#include <expected>
#include <memory>

#include "fluidity/grid/grid_ids.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particles.h"
#include "fluidity/particles/particles_error.h"

namespace fluidity::particles {

struct ParticlesTryState;
struct ParticlesTryAccess;

// The values of one try of a step or of a resize. Reads see the newest value of each array. Dropping it changes
// nothing: it acts as RejectTry. Move-only. A moved-from ParticlesTry holds no try: call none of its functions but the
// destructor and assignment. It must be destroyed before the Particles it was built from.
class ParticlesTry {
 public:
  ParticlesTry(const ParticlesTry&) = delete;
  ParticlesTry& operator=(const ParticlesTry&) = delete;
  ParticlesTry(ParticlesTry&& other) noexcept;
  ParticlesTry& operator=(ParticlesTry&& other) noexcept;
  ~ParticlesTry();

  // The particles of the material after the last grouping of this try, or the committed particles before any. Added
  // particles that still wait are not counted. Requires: material_index < the particles' material_count(), checked by
  // assert in debug builds.
  [[nodiscard]] std::size_t particle_count(std::size_t material_index) const;

  // Added to any material and not yet grouped in.
  [[nodiscard]] std::size_t waiting_count() const;

 private:
  friend struct ParticlesTryAccess;

  ParticlesTry(Particles& particles, std::unique_ptr<ParticlesTryState> state);

  // Ends the try this object holds, if any: the committed values stay as they were.
  void Drop();

  Particles* particles_ = nullptr;  // Null when the try ended or was moved from.
  std::unique_ptr<ParticlesTryState> state_;
};

// Starts a try on the particles. Copies nothing: the try reads the committed buffers.
//
// Method: marks the particles as having a try alive, and records the committed counts, the next id and the committed
//   grouping as the try's starting point.
// Example: particles with 5 particles of one material give a try whose particle_count(0) is 5 and waiting_count() 0.
// Requires: `particles` outlives the returned try and is not moved while it lives.
// Fails: kTryInProgress  another try of the same particles is alive. The particles are unchanged.
// Read: docs/method-paper/fluidity-method.typ <sec-particle-try>
std::expected<ParticlesTry, ParticlesFailure> BuildTry(Particles& particles);

// Gives the newest arrays of one material for a run of cell blocks of the try's grouping: the pointers of
// ParticleFields (particles/particle_fields.h) for particle 0 of the material, and the particles of the range as
// [group_begin[0], group_begin[block_count]).
//
// Method: as BuildFieldsToRead of the committed particles, except that each array points at the buffer that holds its
//   newest values, and the blocks are those of the last grouping of this try (the committed grouping before any).
//   velocity.for_this_step is null while the try has made none. Particles that wait have no index, so no field covers
//   them.
// Example: after a try groups the six on three blocks, the range {0, 3} gives particle_count 6 and group_begin
//   {0, 3, 4, 6}.
// Fails: kBadInput          material_index is not below the material count, or the range is not inside the blocks of
//                           the try's grouping, or it is empty while the grouping has a block
//        kRunOnCallFailed   the read of group_begin from the GPU failed
//        kInternalFault     the read of group_begin failed in a way no call produces
// Read: docs/method-paper/fluidity-method.typ <sec-particle-try>
std::expected<ParticleFields, ParticlesFailure>
BuildFieldsToRead(const ParticlesTry& particles_try, std::size_t material_index, grid::CellBlockRange cell_blocks);

// The try's values become the committed values. Sets time, adds one to state_version, and, when the try grouped, adds
// one to grouping_version and takes the try's counts, grid version and block count. Copies no array: for each array the
// try changed, the buffer that holds the try becomes the committed one.
//
// Method: checks that no particle waits and no removal mark is set, then swaps the two buffers of every array the try
//   changed. The try is used up, whatever the result.
// Example: a try that added 2 particles to 5 and grouped commits 7 particles and time 0.25, and adds one to
//   state_version.
// Requires: `particles_try` was built from `particles`, of which no other try is alive.
// Fails: kGroupingStale  a particle waits or carries a removal mark: a try adds and removes only before it groups.
//        kInternalFault   `particles_try` was moved from and holds no try (no call produces it)
//        On failure the try is dropped and the committed values, ids and versions are unchanged.
// Read: docs/method-paper/fluidity-method.typ <sec-particle-try>
std::expected<void, ParticlesFailure>
CommitTry(Particles& particles, ParticlesTry&& particles_try, double committed_time);

// Drops the try. The committed values, the ids and the versions are as before BuildTry, and a new try may start.
// Requires: `particles_try` was built from `particles`.
void RejectTry(Particles& particles, ParticlesTry&& particles_try);

}  // namespace fluidity::particles
