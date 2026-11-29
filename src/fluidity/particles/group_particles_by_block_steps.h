// The per-particle step of grouping: the key that says where a particle goes.
//
// Purpose: give the CPU loop and the GPU thread of GroupParticlesByBlock one function that turns a particle's position
//   and removal mark into its grouping key, so both processors sort by the same number.
//
// Idea: particles are kept block by block, and inside a block cell place by cell place. The cell place index of the
//   active cell that holds a particle counts blocks first (block * 64 + place in block), so sorting by it alone gives
//   that order. A particle that is removed or replaced gets the largest key, so it sorts last and is dropped. A
//   particle that lies in no active cell gets the key kNoIndex, which no cell place has; the caller reports it. Ties
//   between particles in one cell place are broken by the id, in the first of the two sort passes.
//   Example: a particle in the cell place 66 gets the key 66; the same particle with removal mark 1 gets
//   kDroppedGroupingKey whatever its position.
//
// Words:
//   grouping key  the number a particle is sorted by when particles are grouped
// Owns:    kDroppedGroupingKey, kOutsideGridGroupingKey, ComputeGroupingKey
// Uses:    FLUIDITY_CPU_AND_GPU (base/cpu_and_gpu.h), Vec3 (base/vec3.h), FindCellAt (grid/find_cell_at.h), kNoIndex
//          (grid/grid_ids.h), GridTables (grid/grid_tables.h)
// Used by: GroupParticlesByBlock on the CPU, its GPU thread, and the tests of grouping
// Read:    docs/method-paper/fluidity-method.typ <proc-group-particles>

#pragma once

#include <cstdint>

#include "fluidity/base/cpu_and_gpu.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/find_cell_at.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"

namespace fluidity::particles {

// The key of a particle that grouping drops: the largest 64-bit number, so it sorts after every cell place.
inline constexpr std::uint64_t kDroppedGroupingKey = ~std::uint64_t{0};

// The key of a kept particle that lies in no active cell. It is the value FindCellAt gives for no cell, and no cell
// place has it: a grid holds fewer than 2^32 - 1 cell places.
inline constexpr std::uint64_t kOutsideGridGroupingKey = grid::kNoIndex;

// Gives the grouping key of one particle: kDroppedGroupingKey when its removal mark is not 0, otherwise the cell place
// index of the active cell that holds `position` (kOutsideGridGroupingKey when none does).
//
// Method: a removed or replaced particle is never looked up, so one that lies outside the grid is not an error. For
//   the others the key is grid::FindCellAt at the exact position, the form without `near`.
// Units: m, world, for `position`.
// Example: see the file header.
// Requires: the tables of a built grid on the processor that runs the call.
// Read: docs/method-paper/fluidity-method.typ <proc-group-particles>
FLUIDITY_CPU_AND_GPU inline std::uint64_t
ComputeGroupingKey(const grid::GridTables& tables, Vec3 position, std::uint8_t removal_mark) noexcept {
  if (removal_mark != 0) {
    return kDroppedGroupingKey;
  }
  return std::uint64_t{grid::FindCellAt(tables, position).value};
}

}  // namespace fluidity::particles
