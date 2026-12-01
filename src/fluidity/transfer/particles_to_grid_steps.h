// The per-item steps of ParticlesToGrid: the same functions run in the CPU loops and in the GPU threads.
//
// Purpose: give each thread of the GPU half of ParticlesToGrid one function for its item (a counted particle, or a face
//   place), and give the CPU loops and a CPU test of every thread order the very same functions, so both processors
//   write the same arrays and find the same first failure.
//
// Idea: ParticlesToGrid has three passes over items (design 04, 5.2). Pass 1 checks the values of each counted
//   particle, pass 2 computes the sums of each counted particle (ComputeParticleSums), and pass 3 gives each face place
//   of the range its sums, its velocity and its kind (ComputeFaceSums). Each item writes only its own entries: its
//   three sums, or its face's seven values. The first failure is the smallest failure key. A key is the pass in the
//   top 8 bits and the stable particle id (passes 1 and 2) or the face place index (pass 3) in the low 56 bits, so
//   the smallest key is the failure of the earliest pass and, inside the pass, of the lowest id or face, whatever
//   order the threads run in. An integer minimum can only lower a value, so "no failure" is the largest number
//   (kNoFailureKey).
//   Example: a failure of pass 2 for particle 5 has the key (2 << 56) | 5 and loses against any failure of pass 1.
//   Counted particles are numbered 0, 1, 2, ... over the counted materials in ascending material index and, inside a
//   material, in grouped order: item i is the particle whose sums are at 3 i. That is the order of the offsets
//   (material_offset) too, so the numbering needs no table beyond them.
//
// Words:
//   counted index  the number of a counted particle among all counted particles, in the order above
//   failure key    the number (pass, id or face) whose smallest value names the first failure of a call
//   pass           1 check of the values, 2 sums of the particles, 3 sums of the faces and their kinds
// Owns:    kPassCheckInput, kPassParticleSums, kPassFaceSums, kInternalFaultFailureKey, kFailureKeyPlaceLimit,
//          ToTransferFailureKey, FirstFailure, ApplyFailureOffer, ToReportedFailure, FaceOutputs, ParticlesToGridCall,
//          CountedParticle, FindCountedParticle, ComputeIsCellInRange, CheckParticleAt, ApplyParticleSumsAt,
//          ApplyFaceSumsAt
// Uses:    FLUIDITY_CPU_AND_GPU (base/cpu_and_gpu.h), Axis (base/axis.h), Vec3 (base/vec3.h), PlateSide
//          (contact/solid_shapes.h), FindCellAt (grid/find_cell_at.h), the id types and kFacePlacesPerBlock
//          (grid/grid_ids.h), GridTables, FacePieceKind (grid/grid_tables.h), NearbyFaceSums
//          (grid/nearby_face_weights.h), ParticleFields (particles/particle_fields.h), CheckParticleInput
//          (transfer/particle_input_check.h), FaceSumsInputs, ComputeFaceSums (transfer/face_sums.h), FaceValueKind,
//          SidesAtFace (transfer/face_value_types.h), ComputeParticleSums (transfer/same_side_weights.h),
//          kNoFailureKey (transfer/transfer_status_record.h), TransferFailure (transfer/transfer_error.h)
// Used by: the CPU half of ParticlesToGrid, its GPU half (transfer/particles_to_grid_gpu.cu) and the tests of the
//          steps in every thread order
// Read:    docs/method-paper/fluidity-method.typ <sec-transfer>

#pragma once

#include <cassert>
#include <cstdint>

#include "fluidity/base/axis.h"
#include "fluidity/base/cpu_and_gpu.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/find_cell_at.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/nearby_face_weights.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/transfer/face_sums.h"
#include "fluidity/transfer/face_value_types.h"
#include "fluidity/transfer/particle_input_check.h"
#include "fluidity/transfer/same_side_weights.h"
#include "fluidity/transfer/transfer_error.h"
#include "fluidity/transfer/transfer_status_record.h"

namespace fluidity::transfer {

// The passes, as the key names them.
inline constexpr std::uint32_t kPassCheckInput = 1;
inline constexpr std::uint32_t kPassParticleSums = 2;
inline constexpr std::uint32_t kPassFaceSums = 3;

// An id or a face place index below this number fits the 56 low bits of a failure key.
inline constexpr std::uint64_t kFailureKeyPlaceLimit = std::uint64_t{1} << 56U;

// The key of an id or a face place index that does not fit: the largest key but one, so it loses against every real
// key and wins only against "no failure". A call that finds it reports kInternalFault.
inline constexpr std::uint64_t kInternalFaultFailureKey = kNoFailureKey - 1;

// Gives the failure key of `id_or_face` in `pass`: (pass << 56) | id_or_face, or kInternalFaultFailureKey when
// `id_or_face` is at or above 2^56.
// Example: ToTransferFailureKey(3, 17) is 3 * 2^56 + 17.
FLUIDITY_CPU_AND_GPU constexpr std::uint64_t
ToTransferFailureKey(std::uint32_t pass, std::uint64_t id_or_face) noexcept {
  if (id_or_face >= kFailureKeyPlaceLimit) {
    return kInternalFaultFailureKey;
  }
  return (std::uint64_t{pass} << 56U) | id_or_face;
}

// The first failure of a call so far: the smallest key offered, and the failure that offered it.
struct FirstFailure {
  std::uint64_t key = kNoFailureKey;
  TransferFailure failure{};
};

// Offers `failure`, which belongs to `id_or_face` of `pass`, to `first`. It is kept when its key is smaller than the
// key held, so the result is the same whatever order the offers come in (two offers of the same key are both
// kInternalFaultFailureKey, and the first one stays).
FLUIDITY_CPU_AND_GPU inline void ApplyFailureOffer(
    FirstFailure& first,
    std::uint32_t pass,
    std::uint64_t id_or_face,
    const TransferFailure& failure
) noexcept {
  const std::uint64_t key = ToTransferFailureKey(pass, id_or_face);
  if (key < first.key) {
    first.key = key;
    first.failure = failure;
  }
}

// The failure a call reports for `first`: its failure, or kInternalFault for the key of an id or a face that does not
// fit. Call it only when first.key is not kNoFailureKey.
FLUIDITY_CPU_AND_GPU inline TransferFailure ToReportedFailure(const FirstFailure& first) noexcept {
  if (first.key == kInternalFaultFailureKey) {
    return {.error = TransferError::kInternalFault};
  }
  return first.failure;
}

// The pointers of the arrays one face is written to, indexed by face place index.
struct FaceOutputs {
  double* mass;
  double* momentum;
  double* force;
  double* weight_sum;
  double* velocity;
  FaceValueKind* value_kind;
  SidesAtFace* sides_reaching;
};

// Everything the per-item functions read and write, valid on the processor the functions run on.
struct ParticlesToGridCall {
  grid::GridTables tables{};
  grid::CellBlockRange
      blocks{};  // The range: pass 3 writes the faces of these blocks; pass 2 reports failures in them.
  // The arrays the sums read. fields, counted_material_index and internal_force_per_area are valid on that processor
  // too; particle_sums and material_offset are the call's working buffers.
  FaceSumsInputs face_sums{};
  // The memory face_sums.particle_sums points at, written by pass 2: three sums for each counted particle, particle i,
  // axis a at 3 i + a.
  grid::NearbyFaceSums* particle_sums_to_write = nullptr;
  std::uint64_t counted_particle_count = 0;  // The particles of all counted materials.
  FaceOutputs outputs{};
};

// A counted particle found by its counted index.
struct CountedParticle {
  std::uint32_t material;  // The material index.
  std::uint64_t particle;  // The index in the arrays of fields[material].
};

// Finds the particle with counted index `counted_index` (below call.counted_particle_count): the first counted material
// whose particles end after it. The counted index of a material's first particle is material_offset[material].
FLUIDITY_CPU_AND_GPU inline CountedParticle
FindCountedParticle(const ParticlesToGridCall& call, std::uint64_t counted_index) noexcept {
  assert(counted_index < call.counted_particle_count);
  const FaceSumsInputs& face_sums = call.face_sums;
  std::uint32_t material = face_sums.counted_material_index[0];
  for (std::uint32_t counted = 0; counted < face_sums.counted_count; ++counted) {
    material = face_sums.counted_material_index[counted];
    const std::uint64_t end_of_material =
        face_sums.material_offset[material] + face_sums.fields[material].particle_count;
    if (counted_index < end_of_material) {
      break;
    }
  }
  return {.material = material, .particle = counted_index - face_sums.material_offset[material]};
}

// True when the cell that holds `position` is in a block of `blocks`, or when no cell holds it (a position of no cell
// is not a border particle). A particle outside the range is a loaded border particle.
FLUIDITY_CPU_AND_GPU inline bool
ComputeIsCellInRange(const grid::GridTables& tables, grid::CellBlockRange blocks, Vec3 position) noexcept {
  const grid::CellPlaceIndex cell = grid::FindCellAt(tables, position);
  if (cell.value == grid::kNoIndex) {
    return true;
  }
  const std::uint32_t cell_block = grid::ToCellBlockIndex(cell).value;
  const bool is_at_or_after_first = cell_block >= blocks.first_block;
  return is_at_or_after_first && cell_block - blocks.first_block < blocks.block_count;
}

// Pass 1 for one particle: checks the values of the counted particle `counted_index` as CheckParticleInput does.
// Returns kBadInput with the particle's id and the offending value, or an empty failure (error kNone).
FLUIDITY_CPU_AND_GPU inline TransferFailure
CheckParticleAt(const ParticlesToGridCall& call, std::uint64_t counted_index) noexcept {
  const CountedParticle counted = FindCountedParticle(call, counted_index);
  TransferFailure failure;
  CheckParticleInput(call.face_sums.fields[counted.material], counted.particle, counted.particle + 1, &failure);
  return failure;
}

// Pass 2 for one particle: writes the three sums of the counted particle `counted_index` to
// call.particle_sums_to_write at 3 counted_index + axis. They are written even when a sum fails, as the CPU loop wrote
// them, since the sums of a failed particle are never read.
// Returns the failure of the particle (kNoFaceOnSameSide or kInternalFault, its id and the axis), or an empty failure
// when it has none or when its cell is not in a block of call.blocks: a loaded border particle that fails is not
// reported here, since the call that owns its block reports it and no face of the range reads its sums (design 04,
// 5.2 step 2).
FLUIDITY_CPU_AND_GPU inline TransferFailure
ApplyParticleSumsAt(const ParticlesToGridCall& call, std::uint64_t counted_index) noexcept {
  const CountedParticle counted = FindCountedParticle(call, counted_index);
  const particles::ParticleFields& fields = call.face_sums.fields[counted.material];
  const std::uint64_t particle = counted.particle;
  const Vec3 position = fields.position[particle];
  const contact::PlateSide particle_side =
      fields.plate_side == nullptr ? contact::PlateSide{} : fields.plate_side[particle];
  TransferError error = TransferError::kNone;
  Axis failing_axis = Axis::kX;
  const ParticleSums sums =
      ComputeParticleSums(call.tables, position, particle_side, call.face_sums.solids, &error, &failing_axis);
  for (std::uint64_t axis = 0; axis < 3; ++axis) {
    call.particle_sums_to_write[(counted_index * 3) + axis] = sums.axis[axis];
  }
  if (error == TransferError::kNone || !ComputeIsCellInRange(call.tables, call.blocks, position)) {
    return TransferFailure{};
  }
  return {.error = error, .particle_id = fields.id[particle], .axis = failing_axis};
}

// The write launch of a failed pass 1 or 2 for one particle: the failure of the counted particle `counted_index` of
// `pass` (kPassCheckInput or kPassParticleSums) when its key is `failure_key`, else an empty failure (error kNone). It
// runs the pass's own item function again, so pass 2 writes the same three sums again.
FLUIDITY_CPU_AND_GPU inline TransferFailure ApplyParticleFailureIfKeyMatches(
    const ParticlesToGridCall& call,
    std::uint32_t pass,
    // NOLINTNEXTLINE(bugprone-easily-swappable-parameters): an item index and a failure key, in the order of the call.
    std::uint64_t counted_index,
    std::uint64_t failure_key
) noexcept {
  assert(pass == kPassCheckInput || pass == kPassParticleSums);
  const TransferFailure failure =
      pass == kPassCheckInput ? CheckParticleAt(call, counted_index) : ApplyParticleSumsAt(call, counted_index);
  if (failure.error != TransferError::kNone && ToTransferFailureKey(pass, failure.particle_id) == failure_key) {
    return failure;
  }
  return TransferFailure{};
}

// Pass 3 and the kind of one face place: for the place `place_in_range` of the range (0 is the first place of the first
// block of call.blocks), ComputeFaceSums, then the seven values of the face to call.outputs. A place that holds no face
// piece is left as it is. *kind is the kind written, or kNoValue for a place with no piece and for a failure.
// Returns the failure of the face (kTooManySidesAtFace, with the face and the particle that brought the third side), or
// an empty failure; on a failure the face's entries are not written.
FLUIDITY_CPU_AND_GPU inline TransferFailure
ApplyFaceSumsAt(const ParticlesToGridCall& call, std::uint64_t place_in_range, FaceValueKind* kind) noexcept {
  *kind = FaceValueKind::kNoValue;
  const std::uint64_t place =
      (std::uint64_t{call.blocks.first_block} * static_cast<std::uint64_t>(grid::kFacePlacesPerBlock)) + place_in_range;
  if (call.tables.face_piece_kinds[place] == grid::FacePieceKind::kNotAPiece) {
    return TransferFailure{};
  }
  const grid::FacePlaceIndex face = {.value = static_cast<std::uint32_t>(place)};
  TransferFailure failure;
  const FaceSums face_sums = ComputeFaceSums(call.tables, face, call.face_sums, &failure);
  if (failure.error != TransferError::kNone) {
    return failure;
  }
  call.outputs.mass[place] = face_sums.mass;
  call.outputs.momentum[place] = face_sums.momentum;
  call.outputs.force[place] = face_sums.force;
  call.outputs.weight_sum[place] = face_sums.weight_sum;
  call.outputs.velocity[place] = face_sums.velocity;
  call.outputs.value_kind[place] = face_sums.kind;
  call.outputs.sides_reaching[place] = face_sums.sides_reaching;
  *kind = face_sums.kind;
  return failure;
}

// The write launch of a failed pass 3 for one face place: the failure of the place `place_in_range` when its key is
// `failure_key` (pass 3, the absolute face place index), else an empty failure (error kNone). It runs
// ApplyFaceSumsAt again, so a face that does not fail writes the same values again.
FLUIDITY_CPU_AND_GPU inline TransferFailure ApplyFaceFailureIfKeyMatches(
    const ParticlesToGridCall& call,
    // NOLINTNEXTLINE(bugprone-easily-swappable-parameters): an item index and a failure key, in the order of the call.
    std::uint64_t place_in_range,
    std::uint64_t failure_key
) noexcept {
  FaceValueKind kind = FaceValueKind::kNoValue;
  const TransferFailure failure = ApplyFaceSumsAt(call, place_in_range, &kind);
  if (failure.error != TransferError::kNone && ToTransferFailureKey(kPassFaceSums, failure.face.value) == failure_key) {
    return failure;
  }
  return TransferFailure{};
}

}  // namespace fluidity::transfer
