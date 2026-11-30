// The record that a transfer stage on the GPU reports its status in.
//
// Purpose: declare the one record that GPU code writes during a transfer stage and the CPU reads back, so a stage on
//   the GPU returns to the CPU only this record and no table.
//
// Idea: many threads of a stage may find a failure. Each offers one integer, its failure key, and the GPU keeps the
//   smallest, so the reported failure does not depend on the order the threads run in. A minimum can only lower a
//   value, so "no failure" is the largest number, as in grid/grid_build_status.h: a record that holds
//   kNoFailureKey records the first failure at once. The record also carries the counts that a stage collects.
//   The CPU reads the whole record back with one copy, so the layout is checked here, and by a GPU compile test.
//
// Words:
//   failure key    the number (pass, id) whose smallest value names the first failure of a stage
//   status record  the counts and the first failure key that a stage writes for the CPU to read
// Owns:    kNoFailureKey, TransferStatusRecord
// Uses:    kGridOnlyReasonCount (transfer/grid_at_particle.h)
// Used by: the transfer stages on the GPU, and TransferBuffers (transfer/transfer_buffers.h)
// Read:    docs/method-paper/fluidity-method.typ <sec-transfer>

#pragma once

#include <cstddef>
#include <cstdint>

#include "fluidity/transfer/grid_at_particle.h"

namespace fluidity::transfer {

// The failure key of a stage that has not failed: the largest 64-bit number, so every real key is smaller.
inline constexpr std::uint64_t kNoFailureKey = ~std::uint64_t{0};

// What a stage tells the CPU after it ran. The GPU writes it and the CPU reads it back byte for byte, so both compilers
// must lay it out alike: failure_key at 0, particle_count_by_reason at 8, face_count_from_particles at 56,
// face_count_too_few_particles at 64. The fixed-size member is a C array: GPU code cannot call std::array's member
// functions (see face_value_types.h). BuildTransferBuffers stores kNoFailureKey in failure_key (the other members
// stay zero), so a stage may keep the first failure with a minimum.
struct TransferStatusRecord {
  std::uint64_t failure_key = kNoFailureKey;  // The smallest (pass, id) key of a failure, or kNoFailureKey when none.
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

}  // namespace fluidity::transfer
