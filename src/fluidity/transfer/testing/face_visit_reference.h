// Test-only: which particles reach a face, and the order in which the face adds them up, stated per particle.
//
// Purpose: give the tests of the particles-to-grid stage an answer for the question "which particles feed this face,
//   and in what order do their contributions add" that does not use the stage's own way of finding them.
//
// Idea: the stage visits a face from the face's side: it names the cells near the face and walks their particles.
//   This reference goes the other way. It takes every particle on its own, asks the grid which faces that particle
//   can give weight to (the list of FindNearbyFaces at the particle's exact position), and keeps the particle when the
//   face is in the list with a weight above 0. It never looks at cells near the face and never counts particles
//   in a cell, so a mistake in the stage's search shows as a different set. The order is then written out from the
//   stated rule: one running sum for each cell block that holds a reaching particle, started at zero and fed material
//   by material (ascending material index), inside a material by cell place and then id; the block sums are added in
//   block order, starting at zero.
//   Example: two blocks, block 0 holds particle 4 of material 0 in a later cell place and particle 9 of material 1 in
//   an earlier one, block 1 holds particle 2 of material 0. The visit is 4, 9, 2.
//
// Sides: every particle that reaches the face is visited, whatever its side. Only a same-side particle adds to the
//   face: one whose plate side equals the side of the face and whose face is outside every solid. Its weight is
//   normalised over its same-side faces, the faces of its list that are outside every solid and carry its plate side.
//   A visited particle on the other side adds 0. The reference builds that mask from the two arrays of
//   FaceSidesAtPlaces; it does not call the stage's FindSameSideFaces.
//
// Grouping: a contribution is computed in the order design 04 writes the momentum term, `m_p n_f (v_p,a + ...)`, left
//   to right: `(mass * weight) * velocity_term`. The particles-to-grid stage must group its product the same way, so
//   that its momentum and this reference agree to the bit and not only to rounding.
//
// Words:
//   counted particle  a particle of a material that the call counts; the caller passes only those
//   `source_block`    the cell block that holds the cell the particle is in (the cell FindCellAt gives)
//   cell place        the place of that cell in the grid's cell arrays: block * 64 + place in the block
//   contribution      what the particle adds to the face: (mass * its same-side weight at the face) * its velocity
//                     term, or 0 for a particle on the other side
//   same side         a particle and a face are on the same side when the face is outside every solid and its side
//                     equals the particle's plate side
// Owns:    ReferenceParticle, FaceSidesAtPlaces, FaceVisit, BuildFaceVisitReference, ComputeOrderedSumReference,
//          FindFirstFaceVisitDifference, SumOrder, ComputeSumInOrder, kTwoCountedMaterialsVelocityX,
//          kTwoCountedMaterialsParticles, kTwoCountedMaterialsFace
// Uses:    CPU-only guard (base/cpu_only.h), Vec3, PlateSide, GridTables, FacePlaceIndex
// Implementation uses: FindNearbyFaces, ComputeNearbyFaceWeights, ComputeFaceWeight, ToMaskOfAll
//          (grid/nearby_face_weights.h), ToCellBlockIndex, ToAxis
// Used by: the tests of the transfer module (the library fluidity_transfer_test_support), never the library itself
// Read:    docs/method-paper/fluidity-method.typ <sec-transfer>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"

namespace fluidity::transfer {

// One particle as the reference reads it.
struct ReferenceParticle {
  std::uint64_t id = 0;  // The particle's stable id.
  std::size_t material_index = 0;  // The position of the particle's material in the scene's materials.
  Vec3 position{};  // m, world. The exact position the grid is asked about.
  // The side the particle is committed to, or {0, kNoPlate}. A particle reaches a face whatever its side; only a
  // particle on the face's side adds to it.
  contact::PlateSide plate_side{};
  double mass = 1.0;  // kg. The particle's mass.
  // The velocity term of the face's axis, before the weight: v_p,a plus the carried change term, in m/s.
  double velocity_term = 0;
};

// What a face is, as the stage reads it, for every face place of the grid. Both arrays are indexed by face place.
struct FaceSidesAtPlaces {
  // 0 for a face inside a solid, else not 0. Empty: every face is outside every solid.
  std::span<const std::uint8_t> outside_solid;
  // The plate side a face carries. Empty: every face carries {0, kNoPlate}.
  std::span<const contact::PlateSide> side;
};

// The particles that reach one face, in the order the face visits them, one entry in each array per particle. The
// arrays have equal length.
struct FaceVisit {
  std::vector<std::uint64_t> id;  // Particle ids, in visit order.
  // (mass * same-side weight) * velocity term of the particle; 0 when it is not same side, whatever its value.
  std::vector<double> contribution;
  std::vector<std::uint8_t> is_same_side;  // 1 when the particle is on the face's side and adds, 0 when it adds 0.
  std::vector<std::uint32_t> source_block;  // Index of the cell block of the particle's cell.
  std::vector<std::size_t> material_index;  // The particle's material index.
  std::vector<std::uint32_t> cell_place;  // Cell place of the particle's cell: block * 64 + place in the block.
};

// Finds the particles that reach `face` and puts them in the order the face adds them.
//
// Method: for each particle, FindNearbyFaces at its exact position and the axis of `face`, then the weights with every
//   listed face kept (ToMaskOfAll). The particle reaches the face when the face is listed and its weight is above 0.
//   A face exactly one and a half cell widths away is listed and has weight 0, so it is not reached. Each reaching
//   particle is then tested for its side: when the face is on the particle's side, the weight is made again with only
//   the particle's same-side faces kept (outside every solid and carrying the particle's plate side), and the
//   contribution is (mass * that weight) * the particle's velocity term; otherwise the contribution is 0. The reaching
//   particles are put in one flat std::sort by (block of the particle's cell, material index, cell place, id).
// Units: m, world, for the positions; the contribution is in kg m/s.
// Requires: `tables` is a grid on the CPU; `face` is a place of one of its blocks; every particle in
//   `counted_particles` belongs to a counted material (the caller leaves out the others) and has a finite position;
//   each non-empty array of `face_sides` covers every face place of the grid.
// Fails: a particle outside every cell fails the running test (gtest ADD_FAILURE, naming the particle) and the call
//   gives an empty visit. Call it where a running test can record a failure.
FaceVisit BuildFaceVisitReference(
    const grid::GridTables& tables,
    std::span<const ReferenceParticle> counted_particles,
    grid::FacePlaceIndex face,
    const FaceSidesAtPlaces& face_sides
);

// Adds the contributions of `visit` as the stated rule orders them, with no tree sum. A particle that is not same side
// has contribution 0 and adds nothing.
//
// Method: a running double sum for each source block, started at zero and fed in the order of `visit` (it must be
//   sorted by block first, as BuildFaceVisitReference leaves it); then the block sums added in block order, starting
//   at zero.
// Requires: `visit` is sorted by source block, and its arrays have equal length.
double ComputeOrderedSumReference(const FaceVisit& visit);

// Compares the ids a stage visited with the ids of `expected`, in words.
//
// Method: looks, in this order, for an id of `expected` that `actual_ids` lacks, an id that `actual_ids` has but
//   `expected` lacks, an id that `actual_ids` repeats, and the first position where the two orders differ. The first
//   one found is described, with the ids and, for an order difference, the source block, material index and cell
//   place that put the expected id there.
// Returns: the empty string when the two sequences are equal; otherwise one sentence that starts with "missing id ",
//   "extra id ", "repeated id " or "order differs at position ".
std::string FindFirstFaceVisitDifference(const FaceVisit& expected, std::span<const std::uint64_t> actual_ids);

// The orders in which a face's contributions could be added. Which orders a test must tell apart is a question of the
// face's particles, so the numbers are searched (kTwoCountedMaterialsParticles). A partial is a running double sum
// that starts at zero. The block partials are always added in block order, starting at zero.
enum class SumOrder : std::uint8_t {
  // The contract. Per block, one partial fed material ascending, inside a material by (cell place, id).
  kMaterialThenGrouped,
  // Per block, one partial fed by (cell place, material, id): the two materials of a place alternate.
  kCellMajorInBlock,
  // Across the face, one partial for each material over all blocks, fed by (block, cell place, id); the material
  // partials are then added.
  kMaterialMajorAcrossFace,
  // Per block, one partial fed material ascending, inside a material by id alone.
  kMergedIdInsideOneMaterial,
  // Per block, one partial for each material fed by (cell place, id); the material partials are added, then the
  // block's total joins the face.
  kOnePartialPerBlockAndMaterial,
  // One running sum for the whole face, fed by (block, material, cell place, id): no partial per block.
  kOneRunningSumAcrossBlocks,
};

// Adds the contributions of `visit` in `sum_order`, whatever the order of the arrays of `visit`.
// Requires: the arrays of `visit` have equal length.
double ComputeSumInOrder(const FaceVisit& visit, SumOrder sum_order);

// The scene of the "two counted materials" test. 12 particles on BuildUniformGrid, ids 1 to 12 in add order: ids 1 to
// 6 of material 0 and 7 to 12 of material 1, so every material-0 id is below every material-1 id. Two source blocks
// (cells x = 3 and x = 4, the two sides of the plane x = 0.4 m) hold six particles each. In each block two cell places
// hold particles of both materials: the earlier place holds the lowest and the highest id of a material and the later
// place the middle one, so the ids of one material interleave across its places.
//
// The mass of a particle is 1 kg and its velocity term is kTwoCountedMaterialsVelocityX, by id: the values 1e16, 1 and
// -1e16 make each addition round, so the six orders of SumOrder add up to six different doubles.
inline constexpr std::array<double, 12> kTwoCountedMaterialsVelocityX = {
    1e16,
    1,
    -1e16,
    1,
    1e16,
    -1e16,
    1,
    1,
    1,
    1e16,
    1,
    -1e16,
};

// The particles, in add order (ids 1 to 12), at positions found by a seeded search: SplitMix64{kTestSeed} drew x, y
// and z in turn for each particle inside its cell, until the six sums differed. The test Visit_SixOrdersAreDifferent
// checks that they do. Cells: ids 1, 3, 7, 9 in (3,5,5); 2, 8 in (3,5,6); 4, 6, 10, 12 in (4,5,5); 5, 11 in (4,5,6).
inline constexpr std::array<ReferenceParticle, 12> kTwoCountedMaterialsParticles = {
    {
        {
            .id = 1,
            .material_index = 0,
            .position = {.x = 0.32104163304356625, .y = 0.5393277624672435, .z = 0.5884854199193602},
            .velocity_term = 1e+16,
        },
        {
            .id = 2,
            .material_index = 0,
            .position = {.x = 0.35636123570112677, .y = 0.560252725590717, .z = 0.6616189186023951},
            .velocity_term = 1,
        },
        {
            .id = 3,
            .material_index = 0,
            .position = {.x = 0.3160980239851813, .y = 0.5429544672007108, .z = 0.5851839021835278},
            .velocity_term = -1e+16,
        },
        {
            .id = 4,
            .material_index = 0,
            .position = {.x = 0.48562968921754096, .y = 0.591579752064635, .z = 0.574465776827978},
            .velocity_term = 1,
        },
        {
            .id = 5,
            .material_index = 0,
            .position = {.x = 0.43237588376504577, .y = 0.527215642162509, .z = 0.6038435613538335},
            .velocity_term = 1e+16,
        },
        {
            .id = 6,
            .material_index = 0,
            .position = {.x = 0.450492014092407, .y = 0.5065112704063576, .z = 0.5877245066027265},
            .velocity_term = -1e+16,
        },
        {
            .id = 7,
            .material_index = 1,
            .position = {.x = 0.385112415315485, .y = 0.5150389259925804, .z = 0.5125755268554271},
            .velocity_term = 1,
        },
        {
            .id = 8,
            .material_index = 1,
            .position = {.x = 0.30072776092787884, .y = 0.5560289810041255, .z = 0.6443854002306616},
            .velocity_term = 1,
        },
        {
            .id = 9,
            .material_index = 1,
            .position = {.x = 0.3316139078717453, .y = 0.5395413500626001, .z = 0.5603204335925049},
            .velocity_term = 1,
        },
        {
            .id = 10,
            .material_index = 1,
            .position = {.x = 0.46437758705983995, .y = 0.5505225992510999, .z = 0.5738512705668056},
            .velocity_term = 1e+16,
        },
        {
            .id = 11,
            .material_index = 1,
            // NOLINTNEXTLINE(modernize-use-std-numbers): a drawn coordinate, not the constant it is near.
            .position = {.x = 0.49482423951703125, .y = 0.5644358493432372, .z = 0.603420149719287},
            .velocity_term = 1,
        },
        {
            .id = 12,
            .material_index = 1,
            .position = {.x = 0.45285979066295906, .y = 0.5334467564973422, .z = 0.5567665087004933},
            .velocity_term = -1e+16,
        },
    },
};

// The X face of BuildUniformGrid that all 12 particles reach: the face piece at {0.4, 0.55, 0.55} m (face place 3145).
inline constexpr grid::FacePlaceIndex kTwoCountedMaterialsFace = {.value = 3145};

}  // namespace fluidity::transfer
