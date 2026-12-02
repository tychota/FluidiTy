// The per-item steps of GridToParticles: the same functions run in the CPU loops and in the GPU threads.
//
// Purpose: give each thread of the GPU half of GridToParticles one function for its particle, and give the CPU loops
//   and a CPU test of every thread order the very same functions, so both processors write the same records, count the
//   same reasons and find the same first failure.
//
// Idea: GridToParticles has two passes over the counted particles of the range. Pass 1 checks the
//   values of each particle (CheckValuesAt). Pass 2 gives each particle its record (ApplyGridAtParticleAt) and says
//   which reason, if any, it took the grid velocity only for. Each item writes only its own particle's record, so the
//   records do not depend on how the particles are shared among threads. The reasons are counted by integer sums, which
//   give the same totals in every order. The first failure is the smallest failure key. A key is the pass in the top 8
//   bits and the stable particle id in the low 56 bits, so the smallest key is the failure of the earlier pass and,
//   inside the pass, of the lowest particle id, whatever order the particles are grouped in or the threads run in.
//   Items are numbered over the counted materials in ascending material index and, inside a material, in grouped
//   order, from the first particle of the range to its last: item i is found by FindItemParticle.
//   Example: a failure of pass 2 for particle 5 has the key (2 << 56) | 5 and loses against any failure of pass 1.
//
// Words:
//   item         one counted particle of the range, numbered as above
//   range        the cell blocks whose particles a call writes: for each counted material, the particles from
//                group_begin[0] to group_begin[block_count] of its arrays
// Owns:    kPassGridAtParticle, CountedMaterialParticles, GridToParticlesCall, ItemParticle,
//          BuildCountedMaterialParticles, FindItemParticle, CheckValuesAt, ApplyGridAtParticleAt,
//          ApplyFailureOfCheckIfKeyMatches, ApplyFailureOfRecordIfKeyMatches, ApplyFailureOfItemIfKeyMatches
// Uses:    FLUIDITY_CPU_AND_GPU (base/cpu_and_gpu.h), PlateSide (contact/solid_shapes.h), kNoIndex, FacePlaceIndex
//          (grid/grid_ids.h), GridTables, ToAxis (grid/grid_tables.h), ParticleFields (particles/particle_fields.h),
//          GridAtParticle, GridOnlyReason, ComputeGridAtParticle (transfer/grid_at_particle.h),
//          SidesAtFace (transfer/face_value_types.h), GridSnapshotOnProcessor (transfer/on_processor_views.h),
//          CheckParticleInput (transfer/particle_input_check.h), kPassCheckInput, ToTransferFailureKey
//          (transfer/particles_to_grid_steps.h), TransferError, TransferFailure (transfer/transfer_error.h)
// Used by: the CPU half of GridToParticles (transfer/grid_to_particles_cpu.cc), its GPU half
//          (transfer/grid_to_particles_gpu.cu) and the tests of the steps in every thread order
// Read:    docs/method-paper/fluidity-method.typ <sec-grid-to-particles>

#pragma once

#include <cassert>
#include <cstdint>

#include "fluidity/base/cpu_and_gpu.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/transfer/face_value_types.h"
#include "fluidity/transfer/grid_at_particle.h"
#include "fluidity/transfer/on_processor_views.h"
#include "fluidity/transfer/particle_input_check.h"
#include "fluidity/transfer/particles_to_grid_steps.h"
#include "fluidity/transfer/transfer_error.h"

namespace fluidity::transfer {

// The pass of the particle items, as the key names it; pass 1 is kPassCheckInput.
inline constexpr std::uint32_t kPassGridAtParticle = 2;

// The range of one counted material, with the arrays of its particles and the records it writes, on the processor the
// steps run on.
struct CountedMaterialParticles {
  particles::ParticleFields fields{};
  GridAtParticle* grid_at_particle = nullptr;  // The records, indexed as the arrays of `fields`.
  std::uint64_t first_particle = 0;  // The index in the arrays of `fields` of the first particle of the range.
  std::uint64_t particle_count = 0;  // The particles of the range.
  std::uint64_t first_item = 0;  // The item number of the first particle of the range.
};

// Everything the per-item functions read and write, valid on the processor the functions run on.
struct GridToParticlesCall {
  grid::GridTables tables{};
  GridSnapshotOnProcessor before_forces{};
  GridSnapshotOnProcessor after_pressure{};
  const std::uint8_t* cell_was_solved = nullptr;  // Null when no solve wrote the set's faces.
  // The sides reaching each face place, from the try both snapshots were saved from.
  const SidesAtFace* sides_reaching = nullptr;
  const CountedMaterialParticles* materials = nullptr;  // One entry for each counted material, ascending.
  std::uint32_t material_count = 0;
  std::uint64_t item_count = 0;  // The particles of the range of all counted materials.
};

// Gives the range [first_particle, end_particle) of `fields`, written to `grid_at_particle`, whose first item is
// `first_item`. A range that ends before it begins is empty.
FLUIDITY_CPU_AND_GPU inline CountedMaterialParticles BuildCountedMaterialParticles(
    const particles::ParticleFields& fields,
    GridAtParticle* grid_at_particle,
    std::uint64_t first_particle,
    std::uint64_t end_particle,
    std::uint64_t first_item
) noexcept {
  return {
      .fields = fields,
      .grid_at_particle = grid_at_particle,
      .first_particle = first_particle,
      .particle_count = end_particle > first_particle ? end_particle - first_particle : 0,
      .first_item = first_item,
  };
}

// A particle found by its item number.
struct ItemParticle {
  const CountedMaterialParticles* material;
  std::uint64_t particle;  // The index in the arrays of material->fields.
};

// Finds the particle of item `item` (below call.item_count): the first counted material whose range ends after it.
FLUIDITY_CPU_AND_GPU inline ItemParticle
FindItemParticle(const GridToParticlesCall& call, std::uint64_t item) noexcept {
  assert(item < call.item_count);
  std::uint32_t found = 0;
  for (std::uint32_t index = 0; index < call.material_count; ++index) {
    found = index;
    const CountedMaterialParticles& candidate = call.materials[index];
    if (item < candidate.first_item + candidate.particle_count) {
      break;
    }
  }
  const CountedMaterialParticles& material = call.materials[found];
  return {.material = &material, .particle = material.first_particle + (item - material.first_item)};
}

// Pass 1 for one particle: checks the values of the particle of item `item` as CheckParticleInput does.
// Returns kBadInput with the particle's id and the offending value, or an empty failure (error kNone).
FLUIDITY_CPU_AND_GPU inline TransferFailure
CheckValuesAt(const GridToParticlesCall& call, std::uint64_t item) noexcept {
  const ItemParticle at = FindItemParticle(call, item);
  TransferFailure failure;
  CheckParticleInput(at.material->fields, at.particle, at.particle + 1, &failure);
  return failure;
}

// Pass 2 for one particle: ComputeGridAtParticle for the particle of item `item`, and its record to
// call.materials[...].grid_at_particle. *reason is the reason the record holds (kNone when it has none, and for a
// failure). On a failure the record is not written.
// Returns the failure of the particle (kInternalFault, kFaceCannotBeFilled or kNotFinite, with its id and, when a face
// is at fault, the face and its axis), or an empty failure (error kNone).
FLUIDITY_CPU_AND_GPU inline TransferFailure
ApplyGridAtParticleAt(const GridToParticlesCall& call, std::uint64_t item, GridOnlyReason* reason) noexcept {
  *reason = GridOnlyReason::kNone;
  const ItemParticle at = FindItemParticle(call, item);
  const particles::ParticleFields& fields = at.material->fields;
  const std::uint64_t particle = at.particle;
  const contact::PlateSide particle_side =
      fields.plate_side == nullptr ? contact::PlateSide{} : fields.plate_side[particle];
  TransferError error = TransferError::kNone;
  grid::FacePlaceIndex failing_face = {.value = grid::kNoIndex};
  const GridAtParticle grid_at_particle = ComputeGridAtParticle(
      call.tables,
      call.before_forces,
      call.after_pressure,
      call.cell_was_solved,
      call.sides_reaching,
      fields.position[particle],
      particle_side,
      fields.velocity.for_next_step[particle],
      fields.flags[particle],
      &error,
      &failing_face
  );
  if (error != TransferError::kNone) {
    TransferFailure failure = {.error = error, .particle_id = fields.id[particle], .face = failing_face};
    if (failing_face.value != grid::kNoIndex) {
      failure.axis = grid::ToAxis(failing_face);
    }
    return failure;
  }
  at.material->grid_at_particle[particle] = grid_at_particle;
  *reason = grid_at_particle.grid_only_reason;
  return TransferFailure{};
}

// The write launch of a failed pass 1 for one particle: the failure of the particle of item `item` when its key in
// pass 1 is `failure_key`, else an empty failure (error kNone). It runs CheckValuesAt again and nothing of pass 2, so
// its GPU function keeps only the frame of pass 1.
FLUIDITY_CPU_AND_GPU inline TransferFailure ApplyFailureOfCheckIfKeyMatches(
    const GridToParticlesCall& call,
    // NOLINTNEXTLINE(bugprone-easily-swappable-parameters): an item number and a failure key, in the order of the call.
    std::uint64_t item,
    std::uint64_t failure_key
) noexcept {
  const TransferFailure failure = CheckValuesAt(call, item);
  if (failure.error != TransferError::kNone
      && ToTransferFailureKey(kPassCheckInput, failure.particle_id) == failure_key) {
    return failure;
  }
  return TransferFailure{};
}

// The write launch of a failed pass 2 for one particle: the failure of the particle of item `item` when its key in
// pass 2 is `failure_key`, else an empty failure (error kNone). It runs ApplyGridAtParticleAt again, so the record of
// the particle is written with the same value again.
FLUIDITY_CPU_AND_GPU inline TransferFailure ApplyFailureOfRecordIfKeyMatches(
    const GridToParticlesCall& call,
    // NOLINTNEXTLINE(bugprone-easily-swappable-parameters): an item number and a failure key, in the order of the call.
    std::uint64_t item,
    std::uint64_t failure_key
) noexcept {
  GridOnlyReason reason = GridOnlyReason::kNone;
  const TransferFailure failure = ApplyGridAtParticleAt(call, item, &reason);
  if (failure.error != TransferError::kNone
      && ToTransferFailureKey(kPassGridAtParticle, failure.particle_id) == failure_key) {
    return failure;
  }
  return TransferFailure{};
}

// The write launch of a failed pass for one particle: the failure of the particle of item `item` in `pass`
// (kPassCheckInput or kPassGridAtParticle) when its key is `failure_key`, else an empty failure (error kNone). The
// CPU replay of the launch calls this; the GPU launches call the function of their pass.
FLUIDITY_CPU_AND_GPU inline TransferFailure ApplyFailureOfItemIfKeyMatches(
    const GridToParticlesCall& call,
    std::uint32_t pass,
    // NOLINTNEXTLINE(bugprone-easily-swappable-parameters): an item number and a failure key, in the order of the call.
    std::uint64_t item,
    std::uint64_t failure_key
) noexcept {
  assert(pass == kPassCheckInput || pass == kPassGridAtParticle);
  return pass == kPassCheckInput ? ApplyFailureOfCheckIfKeyMatches(call, item, failure_key)
                                 : ApplyFailureOfRecordIfKeyMatches(call, item, failure_key);
}

}  // namespace fluidity::transfer
