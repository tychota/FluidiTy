// Adding particles to a try: new particles get ids and wait in the try until grouping gives them a place.
//
// Purpose: let a source, a refill or a split bring new particles into a material, checked and numbered, without moving
//   any particle that is already grouped.
//
// Idea: a new particle has no index yet, because the index is its place in the grouped order. AddParticles checks the
//   values, gives each particle the next id, and writes the particle at the end of the material's waiting list in the
//   try. The next GroupParticlesByBlock puts the waiting particles in their places. A new particle starts without
//   motion of its own (kHasOwnMotion off) and with merge_wait_passes 0. The checks are made on the CPU spans and the
//   amounts are summed on the CPU in input order, for particles on either processor; only the writes of the waiting
//   list go to the GPU, one slice write for each array.
//   Example: adding 5 particles when the next id is 11 gives the ids 11 to 15 and waiting_count 5; one
//   array of 5 positions on the GPU is one copy of 5 x 24 bytes.
//
// Words:
//   waiting list  particles that were given an id and have no index yet
//   added amounts  the mass, volumes and momentum of the particles one call added
// Owns:    AddReason, NewParticles, AddParticlesResult, AddParticles
// Uses:    CPU-only guard (base/cpu_only.h), Vec3, Mat3, PlateSide (contact/solid_shapes.h), ParticleSizeLevel and
//          ParticleAmounts (particles/particle_fields.h), ParticlesTry (particles/particles_try.h), ParticlesFailure
//          (particles/particles_error.h)
// Implementation uses: ParticlesStorage (particles/particles_storage.h), WriteBuffer (base/buffer.h),
//          kFractionSumTolerance (particles/particle_fields.h)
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

#include "fluidity/base/mat3.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particles_error.h"
#include "fluidity/particles/particles_try.h"

namespace fluidity::particles {

// Why particles were added. The reason only labels the returned amounts.
// kRefillRegion (kept): material already counted on the grid, not new: gas markers added by gas::FindMarkerChanges and,
// later, liquid handed over by a grid-only region.
enum class AddReason : std::uint8_t {
  kFromSource,
  kRefillRegion,
};

// One entry per new particle, all spans the same length (fractions: length * ingredient count).
struct NewParticles {
  std::span<const Vec3> position;  // m, world.
  std::span<const Vec3> velocity;  // m/s, world. Becomes velocity.for_next_step.
  std::span<const Mat3> fitted_velocity_change;  // 1/s. Empty: zero, and kCarriesFittedChange off.
  std::span<const double> mass;  // kg.
  std::span<const double> rest_volume;  // m3.
  std::span<const double> volume_ratio;  // No unit. Empty: 1.
  std::span<const ParticleSizeLevel> size_level;
  std::span<const double> ingredient_fractions;  // Required when the material has several ingredients.
  std::span<const Mat3> springy_deformation;  // Required when carried. Same for the two below.
  std::span<const double> permanent_volume_change;
  std::span<const contact::PlateSide> plate_side;
};

struct AddParticlesResult {
  std::uint64_t first_id = 0;  // Ids are first_id, first_id + 1, ... in input order.
  ParticleAmounts added{};  // Summed in input order.
  // One per slice write into a buffer outside CPU memory, and their bytes; both 0 when the particles are in CPU memory
  // (a CPU run, or a batched run whose particles are in locked CPU memory). The step adds them to StepReport::copies.
  std::uint32_t copy_count = 0;
  std::uint64_t bytes_copied = 0;
};

// Adds particles to the waiting list of a material in the try. They get the next ids and wait there until
// GroupParticlesByBlock. They start with kHasOwnMotion off, and with merge_wait_passes 0 when the material carries it.
//
// Method: checks, in this order, the material index, the spans, the values and the room, and then the ids. The spans
//   must be as long as `position`; fitted_velocity_change and volume_ratio may be empty, and the arrays the material
//   carries beyond the common ones must be given, the others left empty. Values must be finite; mass, rest_volume and
//   volume_ratio positive; size_level below grid::kMaxSizeLevels; ingredient fractions at least 0 and summing to 1
//   within kFractionSumTolerance for each particle. The room is max_added_per_try for the waiting list of the try and
//   max_particle_count for the particles of the material together with the waiting ones. kFlags gets
//   kCarriesFittedChange when fitted_velocity_change is given. The amounts are summed in input order.
//   No _gpu half exists: for particles on the GPU only the slice writes of the waiting list differ.
// Units: as NewParticles.
// Order: ids follow input order, so the same call on the same try gives the same ids.
// Example: next id 11, 5 particles of mass 2 kg and volume ratio 1 and rest volume 0.5 m3: first_id 11,
//   added.mass 10, added.rest_volume 2.5, added.current_volume 2.5, waiting_count 5.
// Fails: kBadInput          the material index is not below the material count (magnitude the index); a span has the
//                           wrong length (magnitude the length it has); a value is not finite, not positive, out of
//                           range, or the fractions of a particle do not sum to 1 (magnitude the value or the sum).
//                           particle_id is 0 because no id exists yet; material_index is set.
//        kWrongFields       an array the material carries is missing, or one it does not carry is given
//        kTooManyParticles  the waiting list or the material would exceed its limit (magnitude the excess)
//        kIdsExhausted      the next id would pass the largest 64-bit number
//        kRunOnCallFailed, kOutOfMemory  a slice write to the GPU failed
//        kInternalFault     a slice write does not fit its waiting list buffer: the room check rules it out, so no
//                           call produces it
//        On failure the try is unchanged: no id was given and nothing waits that did not before.
// Read: docs/method-paper/fluidity-method.typ <sec-particles>
std::expected<AddParticlesResult, ParticlesFailure> AddParticles(
    ParticlesTry& particles_try,
    std::size_t material_index,
    const NewParticles& new_particles,
    AddReason reason
);

}  // namespace fluidity::particles
