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
//   A stage may change an array for a range of cell blocks only. Each material keeps one written mark for each cell
//   block and array: set when this try wrote that array for that block. A grouping writes every array in full, so it
//   sets every mark of every block (and clears them for the blocks it does not have). A read, a grouping and the
//   grouping check meet an array written for some blocks only by first copying the committed values of the unwritten
//   blocks into the try buffer, without a mark, so they see the newest value of each block. Only CommitTry asks that
//   every changed array be written for every block.
//   Example: six blocks, and a stage changes position for blocks [0, 3) and then for blocks [2, 6). The first call
//   writes the try buffer and marks blocks 0 to 2. The second copies the committed positions of blocks 3 to 5 into
//   the try buffer, reads the try buffer for all of blocks 2 to 5 (block 2 shows the first write), and marks them. All
//   six blocks are marked, so CommitTry succeeds. Had the calls been [0, 2) and [3, 6), block 2 would lack its mark
//   and CommitTry would give kArrayPartlyWritten with magnitude 2.
//
// Words:
//   newest value  the value a read of the try sees: for each cell block, the try buffer's value of an array the try
//                 wrote for that block, else the committed one
// Owns:    ParticlesTry, BuildTry, BuildFieldsToRead (of a try), BuildFieldsToChange, CommitTry, RejectTry,
//          CheckParticles (of a try)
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

  // The materials of the particles this try was built on: the same number before and after any commit, whether or not
  // a material holds particles. Requires: this try is not moved from, checked by assert in debug builds.
  [[nodiscard]] std::size_t material_count() const;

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
//   An array a stage wrote for some blocks of the range and not for the others has its newest values in two buffers.
//   The call first copies the committed values of the particles of each unwritten block (one slice copy for each run
//   of blocks) into the try buffer, without marking them written, and then points at the try buffer. No newest value
//   changes, so the read leaves the try as it was. velocity.for_this_step is null unless every block of the range was
//   written for it.
// Fails: kBadInput          material_index is not below the material count, or the range is not inside the blocks of
//                           the try's grouping, or it is empty while the grouping has a block
//        kRunOnCallFailed   a read of group_begin or of the written marks, or a copy, on the GPU failed
//        kInternalFault     a read or copy failed in a way no call produces
// Read: docs/method-paper/fluidity-method.typ <sec-particle-try>
std::expected<ParticleFields, ParticlesFailure>
BuildFieldsToRead(const ParticlesTry& particles_try, std::size_t material_index, grid::CellBlockRange cell_blocks);

// Gives the arrays of `fields` for one material and a range of cell blocks of the try's grouping, to be changed: for
// each, the newest values to read and the place to write. Pointers are for particle 0 of the material, as in
// ParticleFields; the particles of the range are [group_begin[0], group_begin[block_count]) of the read form of the
// same range. Marks the range as written for every array of `fields`.
//
// Method: <proc-commit-try> with the written marks. For each array of `fields`, over the blocks of the range:
//   no block written: read is the committed buffer and write the try buffer.
//   every block written: both are the try buffer, so a second change reads what the first wrote.
//   some blocks written: first the committed values of the particles of each run of unwritten blocks are copied into
//   the try buffer, then both are the try buffer. A particle of an unwritten block thus reads its committed value
//   and a particle of a written one its newest value.
//   velocity.for_this_step has one buffer and no committed values: its read is null unless every block of the range
//   was written for it, and its write is that buffer.
//   An array that `fields` does not name is {nullptr, nullptr}. No committed buffer is ever a write pointer.
// Example: committed velocities {1, 2, 3, 4} in blocks {0, 1} of two particles each. A first change of block 0
//   gives read = the committed buffer and write = the try buffer. A second change of blocks 0 and 1 copies particles 2
//   and 3 (block 1) from the committed buffer into the try buffer, and read == write == the try buffer.
// Requires: the try's arrays are not unspecified after a failed stage; after one, only RejectTry applies.
// Fails: kBadInput          material_index is not below the material count, or the range is not inside the blocks of
//                           the try's grouping, or it is empty while the grouping has a block
//        kWrongFields       `fields` names kMass, kMergeWaitPasses, a bit that is no Field, or an array the material
//                           does not carry (the magnitude is the value of the first such Field in bit order)
//        kRunOnCallFailed   a read or copy on the GPU failed
//        kInternalFault     a read or copy failed in a way no call produces
//        On failure no mark is set; after a failed copy the try's values are as before, since a copy only fills
//        unwritten blocks of the try buffer.
// Read: docs/method-paper/fluidity-method.typ <sec-particle-try>
std::expected<ParticleFieldsToChange, ParticlesFailure> BuildFieldsToChange(
    ParticlesTry& particles_try,
    std::size_t material_index,
    grid::CellBlockRange cell_blocks,
    FieldList fields
);

// CheckParticles of particles.h, on the newest values of the try (stage CheckStep): the same rules, over the try's
// grouping, and for an array a stage wrote for some blocks only, the newest value of each block.
//
// Method: BuildFieldsToRead of the try for each material and the range, then the items of CheckParticles of the
//   particles. Nothing in the try or the committed values changes.
//   The GPU path uses the storage's one-entry records, so two checks of one Particles or of its try must not run at
//   once.
// Example: a stage that wrote a NaN into one velocity of the try gives kBadInput with that particle's id, while
//   CheckParticles of the committed particles still passes.
// Fails: as CheckParticles of the particles, with the range checked against the try's grouping, and the failures of
//   BuildFieldsToRead of the try.
// Read: docs/method-paper/fluidity-method.typ <sec-particle-checks>
std::expected<void, ParticlesFailure>
CheckParticles(const ParticlesTry& particles_try, grid::CellBlockRange cell_blocks);

// The try's values become the committed values. Sets time, adds one to state_version, and, when the try grouped, adds
// one to grouping_version and takes the try's counts, grid version and block count. Copies no array: for each array the
// try changed, the buffer that holds the try becomes the committed one.
//
// Method: checks that no particle waits and no removal mark is set (kGroupingStale), then that every array the try
//   changed is written for every cell block of the try's grouping (kArrayPartlyWritten), then swaps the two buffers
//   of every array the try changed and forgets the written marks. The try is used up, whatever the result.
// Example: a try that added 2 particles to 5 and grouped commits 7 particles and time 0.25, and adds one to
//   state_version.
// Requires: `particles_try` was built from `particles`, of which no other try is alive, and was not moved from.
// Fails: kGroupingStale  a particle waits or carries a removal mark: a try adds and removes only before it groups
//                        (material_index; magnitude the particles that wait plus the marks set)
//        kArrayPartlyWritten  a changed array is written for some cell blocks and not for all (material_index;
//                        magnitude: the first cell block that lacks a mark of a changed array). Checked after
//                        kGroupingStale.
//        kRunOnCallFailed  the read of the written marks from the GPU failed
//        kInternalFault  `particles_try` was moved from, which the Requires forbids and which holds nothing to
//                        commit, or the read of the marks failed in a way no call produces
//        On failure the try is dropped and the committed values, ids and versions are unchanged.
// Read: docs/method-paper/fluidity-method.typ <sec-particle-try>
std::expected<void, ParticlesFailure>
CommitTry(Particles& particles, ParticlesTry&& particles_try, double committed_time);

// Drops the try. The committed values, the ids and the versions are as before BuildTry, and a new try may start.
// Requires: `particles_try` was built from `particles`.
void RejectTry(Particles& particles, ParticlesTry&& particles_try);

}  // namespace fluidity::particles
