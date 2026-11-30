// Copying particle groups between a whole try and a loaded try, for a run in batches.
//
// Purpose: let the stages of a batched run work on one grid piece at a time, on the run's processor, while the whole
//   state stays in CPU memory.
//
// Idea: the whole try holds every particle, grouped by cell block. A grid piece is a range of blocks and its border
//   blocks, listed in the grid's fixed order, and the piece map says which whole-grid block each of them is. A loaded
//   try is a try of its own set of particles, with room for one piece. WriteParticleGroups fills it: for each block of
//   the piece, in piece order, it copies the whole try's particles of the matching whole-grid block, every carried
//   array, newest values. Inside a block the order is the whole try's, so cell_begin, which counts from the start of
//   its block's group, is copied as it is, and group_begin is the running sum of the block counts. The stages then
//   change the loaded try as they change any try. ReadParticleGroups copies the named arrays of the range's blocks
//   back into the whole try and marks those blocks written. The border blocks are not copied back: the batch that owns
//   them computes the same bytes from the same inputs.
//   Example: the six particles of the grid of three blocks stand, in the whole try, as the ids 2, 4, 6 | 1 | 3, 5. A
//   piece of the range {1, 1} and the border {0, 2} has the piece map {0, 1, 2}, so the loaded try holds the same
//   six, group_begin {0, 3, 4, 6}. Particle 3 of the loaded try, the first of loaded block 1, is particle
//   group_begin_whole[1] + (3 - group_begin_loaded[1]) = 3 + (3 - 3) = 3 of the whole try: the particle of id 1. A
//   piece of the range {1, 1} and the border {2} has the piece map {1, 2}: the loaded try holds the ids 1 | 3, 5 and
//   group_begin {0, 1, 3}.
//
// Words:
//   whole try      the try that holds every particle, in CPU memory
//   loaded try     a try built over a grid piece (docs/glossary.md); WriteParticleGroups fills it, it is never
//                  committed
//   piece map      the whole-grid block index of every block of a piece, in the piece's block order
// Owns:    WriteParticleGroupsResult, WriteParticleGroups, ReadParticleGroups
// Uses:    CPU-only guard (base/cpu_only.h), GridPiece (grid/grid_piece.h), CellBlockRange (grid/grid_ids.h),
//          FieldList (particles/particle_fields.h), ParticlesTry (particles/particles_try.h), ParticlesFailure
//          (particles/particles_error.h)
// Implementation uses: ParticlesStorage, LoadedGridPiece (particles/particles_storage.h), ReadBuffer, WriteBuffer
//          (base/buffer.h)
// Used by: the batched run of the cell resize and of the steps, and the tests of the particles module
// Read:    docs/method-paper/fluidity-method.typ <sec-particle-copies>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <cstdint>
#include <expected>

#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_piece.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particles_error.h"
#include "fluidity/particles/particles_try.h"

namespace fluidity::particles {

// What the read of the piece map cost: the counted copies from the GPU. Both are 0 for a piece on the CPU.
struct WriteParticleGroupsResult {
  std::uint32_t copy_count = 0;
  std::uint64_t bytes_copied = 0;  // Bytes: 4 for each loaded block when the piece is on the GPU.
};

// Replaces every value of `loaded` by the groups of the blocks of `piece`, in the piece's block order: for piece block
// b, the particles of whole-grid block piece.block_in_whole_grid()[b], in their grouped order, with the newest values
// of `whole` of every carried array (id, mass, rest_volume, size_level, position_when_grouped, merge_wait_passes and
// the ingredient fractions included; velocity.for_this_step for the blocks where `whole` wrote it).
//
// Method: 1 checks the two tries. 2 reads the piece map: from the span for a piece on the CPU, with one ReadBuffer of
//   block_in_whole_grid_buffer() for a piece on the GPU (one counted copy, 4 bytes for each loaded block, none when
//   the piece has no block). 3 adds up, for each material, the block counts of the whole try along the piece map, which
//   gives group_begin of the loaded try, and checks them against the limit of `loaded`. 4 for each material and array,
//   copies each run of piece blocks whose whole-grid blocks are consecutive with one WriteBuffer: a range of the
//   whole grid is one run, so it costs one copy for each array. An array that `whole` wrote for some blocks only is
//   read, block by block, from the buffer that holds the newest value of that block, and `whole` is not changed.
//   group_begin and cell_begin of the loaded try are rebuilt for piece.grid(), and its grouping is marked as made for
//   piece.grid().version(). Every earlier write and removal mark of the loaded try is forgotten, and every array it
//   carries counts as written for every loaded block, but velocity.for_this_step, which counts as written for the
//   blocks it was copied for. `loaded` remembers the piece map and the ranges for ReadParticleGroups. After the call it
//   is a loaded try: it never removes particles (RemoveParticles gives kBadInput). The count pass is not run on a
//   loaded try: the stages that add particles, choose the active cells and resize the cells run on the whole try.
// Order: blocks in the piece's order, particles inside a block in the whole try's grouped order. Particle i of loaded
//   block b is particle group_begin_whole[map[b]] + (i - group_begin_loaded[b]) of the whole try, with map the piece
//   map.
// Example: see the file header.
// Requires: `loaded` and `whole` are different tries of different Particles with the same materials, the same
//   ingredient counts and the same carried arrays; `whole` is on the CPU. `loaded` may be on either processor, and so
//   may the piece. `loaded` was built with max_cell_blocks for at least the piece's blocks and a particle limit for
//   at least the piece's particles.
// Fails: kBadInput          the two tries are the same, belong to the same Particles, or `whole` is on the GPU
//        kGroupingStale     `whole` has waiting particles or removal marks (material_index, magnitude their number),
//                           its grouping was made for another grid version than piece.grid().version(), or the piece
//                           map names a block that its grouping does not have (magnitude the block index)
//        kTooManyParticles  the piece holds more particles of a material than `loaded` can (material_index, magnitude
//                           the count), or it has more blocks than `loaded` has room for (magnitude the block count)
//        kWrongFields       the two tries do not carry the same arrays, or hold another number of materials or another
//                           ingredient count (material_index)
//        kRunOnCallFailed   a read of the piece map or a write into `loaded` failed
//        kInternalFault     a read or write failed in a way no call produces, or the piece map holds fewer entries than
//                           the piece has blocks
//        On failure `whole` is unchanged and `loaded` holds no usable grouping: ReadParticleGroups gives
//        kGroupingStale until the next successful call, and the values of `loaded` are unspecified. After
//        kRunOnCallFailed the copy may have stopped half way, so no other function applies to `loaded` but RejectTry
//        (and WriteParticleGroups, which starts the copy again).
// Read: docs/method-paper/fluidity-method.typ <sec-particle-copies>
std::expected<WriteParticleGroupsResult, ParticlesFailure>
WriteParticleGroups(ParticlesTry& loaded, const grid::GridPiece& piece, const ParticlesTry& whole);

// Copies back, for the blocks of `range` only, the arrays named in `fields` from `loaded` into the try buffers of
// `whole`, and marks them written for those blocks (CommitTry counts the marks). `range` is in whole-grid block
// indexes and must be the range of the piece last written into `loaded`. Values of border blocks are not copied. A
// loaded try holds no removal mark, so none is carried.
//
// Method: 1 checks the two tries. 2 checks that `loaded` still holds the groups WriteParticleGroups made. 3 checks
//   `range`, then the fields, for every material. 4 checks that the blocks of the range hold the same number of
//   particles in `loaded` and in `whole`, block by block. 5 copies each named array of each material with one
//   ReadBuffer of the range's particles into the try buffer of `whole`: particle i of loaded block b of the range
//   goes to particle group_begin_whole[range.first_block + b - range_in_piece.first_block]
//   + (i - group_begin_loaded[b]) of the whole try.
//   6 sets the written marks of the range's blocks and the arrays' bits in the try's record, so the first copy of an
//   array points the whole try at its try buffer, and the newest value of every other block stays where it was.
//   Nothing in the loaded try changes.
// Order: the arrays of each material in the order of Field, the materials in index order.
// Example: three whole-grid blocks, the range {1, 1} of the piece with the border {0, 2}, fields position: the
//   positions of the one particle of loaded block 1 go to particle 3 of the whole try, the written mark of block 1
//   gets the position bit, and blocks 0 and 2 stay unwritten.
// Requires: as WriteParticleGroups for the two tries; each named array was written by a stage for the range's blocks
//   of `loaded` (an array it did not write holds the copied values, which come back unchanged).
// Fails: kBadInput          the two tries are the same, belong to the same Particles, or `whole` is on the GPU; or
//                           `range` is not the range of the piece last written (magnitude range.first_block)
//        kGroupingStale     `loaded` was not written by a successful WriteParticleGroups, was regrouped since, or has
//                           waiting particles or removal marks (material_index, magnitude their number); or `whole` has
//                           waiting particles, removal marks or another grid version than the piece, or it is not the
//                           try, in the grouping, that was loaded from, or its blocks of the range hold another
//                           particle count
//        kWrongFields       `fields` names kMass, kMergeWaitPasses, a bit that is no Field, or an array that a
//                           material does not carry (material_index, magnitude the value of the first such Field in bit
//                           order); or the two tries do not carry the same arrays
//        kRunOnCallFailed   a read from `loaded` or a write of the marks failed
//        kInternalFault     a read or write failed in a way no call produces
//        On failure no written mark of `whole` is set. After kRunOnCallFailed the values of the range in the try
//        buffers of `whole` are unspecified, and only RejectTry applies.
// Read: docs/method-paper/fluidity-method.typ <sec-particle-copies>
std::expected<void, ParticlesFailure>
ReadParticleGroups(const ParticlesTry& loaded, grid::CellBlockRange range, FieldList fields, ParticlesTry& whole);

}  // namespace fluidity::particles
