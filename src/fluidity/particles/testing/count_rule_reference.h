// Test-only: which particles the count rule splits and which chunks it merges, stated per particle, and a checker.
//
// Purpose: give the tests of the count rule one reference that does not share its rule with the code it checks, and
//   one function that names the first way an answer differs from it.
//
// Idea: a particle of a material that may be split and merged is too large when its size level is below the size
//   level of the cell it lies in, and too small when it is above. A too large particle is split; the reference lists
//   its id and the number of generations of its split. The too small particles are cut into chunks: one flat list is
//   sorted by (cell, class, id), a class being the particles of one cell with the same plate side, flags and size
//   level, ordered by the id of its first member; each class is cut into runs of eight, the remainder last. Eight
//   merge now. Two to seven merge now when the first member's merge_wait_passes, after this pass's increase of one,
//   reaches kMaxMergeWaitPasses, else they wait. One is lone. The reference uses FindCellAt at the exact position
//   (the form without `near`) and the size levels only: no cell_begin, no grouped order. The test of the `gap` of a
//   merge is not part of it: that is a formula, tested by value.
//   FindFirstCountRuleDifference compares an answer with the reference, list by list.
//   Example: eleven too small particles of one class in one cell, ids 1 to 11, give the chunks {1..8}, which merges
//   now, and {9,10,11}, which waits when its first member has waited less than 15 passes.
//
// Words:
//   too large    a particle whose size level is below that of its cell: it is wider than the cell
//   too small    a particle whose size level is above that of its cell
//   class        the too small particles of one cell with equal plate side, flags and size level
//   chunk        up to eight particles of one class that the rule merges into one, keeps waiting, or, when
//                alone, leaves lone
// Owns:    CountRuleParticle, ChunkFate, CountRuleExpectation, BuildCountRuleReference,
//          FindFirstCountRuleDifference
// Uses:    CPU-only guard (base/cpu_only.h), Vec3, GridTables (grid/grid_tables.h), ParticleSizeLevel
//          (particles/particle_fields.h), CountRule (particles/particles_error.h), PlateSide
//          (contact/solid_shapes.h)
// Implementation uses: FindCellAt (grid/find_cell_at.h), ToSizeLevel, ToCellBlockIndex (grid/grid_ids.h,
//          grid/grid_tables.h)
// Used by: the tests of the count rule in the particles module, never the library itself
// Read:    docs/method-paper/fluidity-method.typ <sec-particles>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particles_error.h"

namespace fluidity::particles {

// One particle of a material, with the values the count rule reads.
struct CountRuleParticle {
  std::uint64_t id = 0;  // Different for every particle of the material.
  Vec3 position{};  // m, world.
  ParticleSizeLevel size_level{};  // The particle's own size, which may differ from that of its cell.
  contact::PlateSide plate_side{};  // Particles of different plate sides are never in one chunk.
  std::uint8_t flags = 0;  // kCarriesFittedChange | kHasOwnMotion. Particles of different flags are never in one chunk.
  std::uint8_t merge_wait_passes = 0;  // Passes the particle has waited for company, before this pass.
};

// What happens to one chunk of too small particles.
enum class ChunkFate : std::uint8_t {
  kMergesNow,  // Eight members, or two to seven that have waited long enough.
  kWaits,  // Two to seven members that have not waited long enough.
  kLone,  // One member, which stays.
};

// What the count rule does, listed per particle.
struct CountRuleExpectation {
  // Ids of the too large particles, by cell place and then ascending id.
  std::vector<std::uint64_t> split_ids;
  // Generations of the split of each of split_ids: size level of the cell minus size level of the particle in a cell of
  // the smallest size level, else 1. One entry per split id.
  std::vector<int> generations;
  // The chunks in the order the rule visits them: by cell place, then class (by the id of its first member), then run
  // of eight. Each chunk lists its ids in ascending order.
  std::vector<std::vector<std::uint64_t>> chunks;
  std::vector<ChunkFate> fates;  // One entry per chunk.
};

// Builds the answer the count rule must give for the particles of one material on `tables`.
//
// Method: per particle, FindCellAt at the exact position gives its cell and the size level of the cell. A too large
//   particle is split, with k = cell size level - particle size level generations when the cell has the smallest size
//   level of the frame, else one. The too small particles are sorted once by (cell place, class, id) and cut into
//   runs of eight in each class. A chunk of eight merges now; a chunk of two to seven merges now exactly when the
//   first member's merge_wait_passes + 1 is at least 16, else it waits; a chunk of one is lone. A material with
//   CountRule::kKeepsItsCount gives empty lists. A particle whose size level equals that of its cell is in no list.
// Requires: ids are different; every particle lies in a cell of the grid; the particles are in any order.
// Aliasing: the result owns its arrays.
CountRuleExpectation BuildCountRuleReference(
    const grid::GridTables& tables,
    std::span<const CountRuleParticle> particles,
    CountRule count_rule
);

// Compares `actual` with `expected`, list by list.
//
// Method: first checks that each answer has one generation entry per split id and one fate per chunk. Then looks at,
//   in this order, the split ids (a split that is missing, then one that is not expected, then each entry in order,
//   then the count), the generations, the chunks (each chunk over the shared length, then the count) and the fates,
//   and reports the first difference found. Both answers are taken as they are: a chunk that lists the same ids in
//   another order, or a smaller or larger set of chunks, is a difference.
// Returns: the empty string when every list is equal, otherwise one sentence that names the list, the entry and the
//   value found and expected. An answer whose lists do not match in length is reported as such.
std::string FindFirstCountRuleDifference(const CountRuleExpectation& expected, const CountRuleExpectation& actual);

}  // namespace fluidity::particles
