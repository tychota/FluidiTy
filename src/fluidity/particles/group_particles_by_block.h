// Grouping particles by cell block: every array of every material in the order the transfer reads it.
//
// Purpose: put the particles of one cell block next to each other, and inside a block the particles of one cell place,
//   so a stage that works block by block reads a run of memory, and bring added particles in and drop removed ones.
//
// Idea: a particle has no place in the arrays until it is grouped. GroupParticlesByBlock finds the active cell of every
//   particle (the kept ones and the waiting ones), orders each material by the cell place index of that cell and then
//   by id, and writes every array in that order into the try's buffers. The order key is unique, so the result does
//   not depend on the sort. On the GPU each per-item step (particles/group_particles_by_block_steps.h) is a launch with
//   one thread for each particle, each place of the result, or each table entry, and the lowest id outside the grid,
//   and the lowest id that moved too far, are integer minimums. Afterwards group_begin says where each block starts and
//   cell_begin where each of its 64 cell places starts. CheckGrouping says whether a grouping can still be used:
//   nothing waits or is marked, the grid layout is the one it was made for, and nobody moved too far from where it
//   stood when it was grouped. Example: the six particles of the grid of three blocks, with ids 1 to 6, stand grouped
//   as the ids 2, 4, 6 | 1 | 3, 5 and group_begin is {0, 3, 4, 6}.
//
// Words:
//   cell place     the position of a cell in the grid's tables, block * 64 + place in block
// Owns:    GroupingSettings, GroupParticlesByBlock, CheckGrouping
// Uses:    CPU-only guard (base/cpu_only.h), StaggeredGrid (grid/staggered_grid.h), ParticlesTry
//          (particles/particles_try.h), ParticlesFailure (particles/particles_error.h)
// Implementation uses: ComputeGroupingKey and the other steps (particles/group_particles_by_block_steps.h), the GPU
//          launches (particles/group_particles_by_block_gpu.h), BuildStableOrder (base/stable_order.h),
//          ParticlesStorage (particles/particles_storage.h)
// Used by: the AddNewParticles stage, the resize of cells and particles, and the tests of the particles module
// Read:    docs/method-paper/fluidity-method.typ <sec-grouping>, <proc-group-particles>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <expected>

#include "fluidity/grid/staggered_grid.h"
#include "fluidity/particles/particles_error.h"
#include "fluidity/particles/particles_try.h"

namespace fluidity::particles {

struct GroupingSettings {
  // m. Given by the step from the transfer module's rule. Zero: regroup whenever any particle moved at all, since one
  // that did not move cannot have changed cell.
  double max_move_since_grouped = 0;
};

// Reorders every array of every material so that particles of one cell block are contiguous, blocks in the grid's
// block order, particles inside a block by the cell place of their active cell, then by ascending id. Brings in added
// particles, drops removed ones, and sets position_when_grouped = position.
//
// Method: Procedure <proc-group-particles>. For each material the input is the particles of the try's arrays, then the
//   waiting ones. A particle with a removal mark gets the key kDroppedGroupingKey and is never looked up. The others
//   get the cell place index of FindCellAt at their exact position. Two BuildStableOrder passes with the order buffers
//   of the particles sort by id and then by key. An array whose newest values are committed is gathered into its try
//   buffer. An array the try already changed (by an earlier stage or an earlier grouping of the try) is gathered in
//   place through the material's working array, 8 bytes of each element at a time. If a stage wrote such an array for
//   some cell blocks only, the committed values of the unwritten blocks are first copied into the try buffer, so the
//   move reads the newest value of every block and no newest value changes. No committed buffer is written. Every check
//   is made for every material before any array is moved, so a failure leaves the grouping of the try as it was. Clears
//   the waiting list and the removal marks of the try. Every array of every material is then written in full: the
//   written marks of every block of the new grouping are set for every carried array, and the values of
//   velocity.for_this_step, made for the old order, are dropped. A grouping of a loaded try forgets the piece
//   WriteParticleGroups copied, so ReadParticleGroups then says kGroupingStale.
// Order: blocks in the grid's block order, then cell places inside a block, then ids ascending.
// Example: see the file header.
// Requires: `grid` is on the processor of the particles and is the grid the particles live in.
// Fails: kBadInput          the grid is not on the processor of the particles
//        kTooManyParticles  the grid has more cell blocks than max_cell_blocks (magnitude the block count)
//        kOutsideGrid       a kept particle is in no active cell (the lowest id over all materials, ids being
//                           unique across them; material_index is the material that holds it; magnitude 0)
//        kRunOnCallFailed   a GPU call failed (particles on the GPU only)
//        kInternalFault     the order buffers are missing, a sort pass failed, or the written marks could not be
//                           written (kSizeMismatch), in a way no call produces
//        On failure the try's grouping, its waiting list and its removal marks are unchanged, except after
//        kRunOnCallFailed from the move of the arrays on the GPU. Then the materials before the failing one are
//        already regrouped, with their waiting lists consumed and their removal marks cleared, and the tables and
//        arrays of the failing one are unspecified, while the try still records the old grid: the grouping, the
//        waiting lists and the removal marks of every material are unspecified, and the try must be rejected.
// Read: docs/method-paper/fluidity-method.typ <proc-group-particles>
std::expected<void, ParticlesFailure>
GroupParticlesByBlock(ParticlesTry& particles_try, const grid::StaggeredGrid& grid);

// Ok when the try's grouping can still be used: nothing waiting, same grid layout, nobody moved too far.
//
// Method: stale when any particle waits, any removal mark is set, or the grid version differs from the one the try's
//   grouping was made for. Then, for each material in order, finds the particles with an axis of
//   position - position_when_grouped strictly above settings.max_move_since_grouped and keeps the one with the lowest
//   id; the lowest id over all materials is reported. On the GPU each material takes two passes: the lowest id by an
//   integer minimum, then the failure written by the thread that holds it. The position read is the newest of each cell
//   block: if a stage wrote it for some blocks only, the committed positions of the unwritten blocks are first copied
//   into the try buffer, which changes no newest value.
// Units: m, for the limit and the magnitude.
// Example: limit 0.25 m, a particle that moved 0.3 m on x and 0.1 m on y: kMovedTooFarSinceGrouped, magnitude 0.05.
// Fails: kGroupingStale            a particle waits, a removal mark is set, or the grid version differs (no particle)
//        kMovedTooFarSinceGrouped  an axis of the move is above the limit; particle_id is the lowest such id over all
//                                  materials (ids being unique across them), material_index the material that holds
//                                  it, magnitude the largest excess of that particle's axes
//        kRunOnCallFailed          a GPU call failed (particles on the GPU only)
//        kInternalFault            the copy of the committed positions of unwritten blocks into the try buffer
//                                  failed in a way no call produces (kSizeMismatch)
// Read: docs/method-paper/fluidity-method.typ <sec-grouping>
std::expected<void, ParticlesFailure>
CheckGrouping(const ParticlesTry& particles_try, const grid::StaggeredGrid& grid, const GroupingSettings& settings);

}  // namespace fluidity::particles
