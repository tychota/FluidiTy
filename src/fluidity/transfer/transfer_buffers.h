// The working buffers that the transfer stages reuse, and the builder that makes them.
//
// Purpose: give the stages their per-particle sums, per-material offsets and status record once, at the limits of the
//   run, so no stage allocates.
//
// Idea: ParticlesToGrid computes, for each particle and each axis, the sums that its faces need (grid::NearbyFaceSums).
//   Those sums live in one buffer of three per particle, which every material set and stage reuses in turn. Beside it
//   sit one offset per material and one status record that a GPU stage fills and the CPU reads back. All three are
//   pieces of the run's memory (RunMemory), taken in the order the members are declared; a piece that was handed out
//   is never given back, even when a later piece does not fit.
//
// Words:
//   nearby face sums  the three grid::NearbyFaceSums of one particle, one for each axis
//   status record     the counts and the first failure key that a stage writes for the CPU to read
// Owns:    TransferStatusRecord, TransferBuffers, BuildTransferBuffers
// Uses:    CPU-only guard (base/cpu_only.h), Buffer (base/buffer.h), RunMemory (base/run_memory.h), RunOn
//          (base/run_on.h), NearbyFaceSums (grid/nearby_face_weights.h), kGridOnlyReasonCount
//          (transfer/grid_at_particle.h), TransferFailure (transfer/transfer_error.h)
// Implementation uses: CheckCanRunOn (base/check_can_run_on.h), ToTransferFailure (transfer/failure_mapping.h)
// Used by: every stage of transfer, which takes a TransferBuffers last; the step, which builds one per run
// Read:    docs/method-paper/fluidity-method.typ <sec-transfer>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <cstddef>
#include <cstdint>
#include <expected>

#include "fluidity/base/buffer.h"
#include "fluidity/base/run_memory.h"
#include "fluidity/base/run_on.h"
#include "fluidity/grid/nearby_face_weights.h"
#include "fluidity/transfer/grid_at_particle.h"
#include "fluidity/transfer/transfer_error.h"

namespace fluidity::transfer {

// What a stage tells the CPU after it ran. The GPU writes it and the CPU reads it back byte for byte, so both compilers
// must lay it out alike: failure_key at 0, particle_count_by_reason at 8, face_count_from_particles at 56,
// face_count_too_few_particles at 64. The fixed-size member is a C array: GPU code cannot call std::array's member
// functions (see face_value_types.h).
struct TransferStatusRecord {
  std::uint64_t failure_key = 0;  // The smallest (pass, id) key of a failure, or 0 when none.
  // Particles that took the grid velocity only, one count for each GridOnlyReason, indexed by the reason's value.
  // NOLINTNEXTLINE(modernize-avoid-c-arrays): a C array, as in contact::CorrectionTargets (see the comment above).
  std::uint64_t particle_count_by_reason[kGridOnlyReasonCount]{};
  std::uint64_t face_count_from_particles = 0;  // Faces whose value_kind is kFromParticles.
  std::uint64_t face_count_too_few_particles = 0;  // Faces whose value_kind is kTooFewParticles.
};
static_assert(sizeof(TransferStatusRecord) == 72, "the CPU and the GPU read one layout of TransferStatusRecord");
static_assert(offsetof(TransferStatusRecord, particle_count_by_reason) == 8, "one layout of TransferStatusRecord");
static_assert(offsetof(TransferStatusRecord, face_count_from_particles) == 56, "one layout of TransferStatusRecord");
static_assert(offsetof(TransferStatusRecord, face_count_too_few_particles) == 64, "one layout of TransferStatusRecord");

// The number of grid::NearbyFaceSums that one particle needs: one for each axis.
inline constexpr std::size_t kNearbyFaceSumsPerParticle = 3;

// The working buffers of the transfer stages. Move-only. Built by BuildTransferBuffers with zero bytes in every
// piece (a RunMemory block starts zeroed and a piece is never handed out twice); the stages write them before they
// read them. A stage takes one as its last parameter and requires it to be on the same processor as the stage's arrays
// (assert in debug builds). A particle count above max_particle_count(), or more materials than material_count(), is
// kBadInput.
class TransferBuffers {
 public:
  // The processor the buffers live on.
  [[nodiscard]] RunOn run_on() const {
    return nearby_face_sums_.run_on();
  }

  // The most particles the buffers hold, all materials together.
  [[nodiscard]] std::size_t max_particle_count() const {
    return nearby_face_sums_.size() / kNearbyFaceSumsPerParticle;
  }

  // The most materials the buffers hold.
  [[nodiscard]] std::size_t material_count() const {
    return particle_offset_by_material_.size();
  }

  // Three per particle: particle p, axis a is at 3 p + a.
  [[nodiscard]] Buffer<grid::NearbyFaceSums>& nearby_face_sums() {
    return nearby_face_sums_;
  }
  [[nodiscard]] const Buffer<grid::NearbyFaceSums>& nearby_face_sums() const {
    return nearby_face_sums_;
  }

  // One per material: the index of the material's first particle in the order the stage visits them.
  [[nodiscard]] Buffer<std::uint64_t>& particle_offset_by_material() {
    return particle_offset_by_material_;
  }
  [[nodiscard]] const Buffer<std::uint64_t>& particle_offset_by_material() const {
    return particle_offset_by_material_;
  }

  // One record.
  [[nodiscard]] Buffer<TransferStatusRecord>& status_record() {
    return status_record_;
  }
  [[nodiscard]] const Buffer<TransferStatusRecord>& status_record() const {
    return status_record_;
  }

 private:
  friend std::expected<TransferBuffers, TransferFailure>
  BuildTransferBuffers(RunOn run_on, std::size_t max_particle_count, std::size_t material_count, RunMemory& run_memory);

  TransferBuffers() = default;

  Buffer<grid::NearbyFaceSums> nearby_face_sums_;
  Buffer<std::uint64_t> particle_offset_by_material_;
  Buffer<TransferStatusRecord> status_record_;
};

// Builds the working buffers for at most `max_particle_count` particles and `material_count` materials on `run_on`,
// each array as one piece of `run_memory`, in the order nearby face sums (3 x max_particle_count entries of 56 bytes:
// 168 bytes per particle), offsets (material_count entries of 8 bytes), status record (72 bytes).
//
// Requires: run_on == run_memory.run_on() when run_on can run (assert in debug builds).
// Fails: kRunOnCallFailed  CheckCanRunOn(run_on) failed (a GPU asked for on a machine or build without one); nothing is
//                          taken from run_memory
//        kBadInput         max_particle_count or material_count is 0; nothing is taken from run_memory
//        kOutOfMemory      run_memory could not hold a piece, or the bytes of the sums do not fit in 64 bits;
//                          magnitude = the bytes asked for that piece, the largest 64-bit number when they wrap.
//                          Pieces taken before it stay counted in run_memory.handed_out_bytes().
//        On failure nothing is returned.
// Read: docs/method-paper/fluidity-method.typ <sec-transfer>
std::expected<TransferBuffers, TransferFailure>
BuildTransferBuffers(RunOn run_on, std::size_t max_particle_count, std::size_t material_count, RunMemory& run_memory);

}  // namespace fluidity::transfer
