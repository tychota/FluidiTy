#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <span>
#include <utility>

#include "fluidity/base/buffer.h"
#include "fluidity/base/check_can_run_on.h"
#include "fluidity/base/run_memory.h"
#include "fluidity/base/run_on.h"
#include "fluidity/grid/nearby_face_weights.h"
#include "fluidity/transfer/failure_mapping.h"
#include "fluidity/transfer/transfer_buffers.h"
#include "fluidity/transfer/transfer_error.h"
#include "fluidity/transfer/transfer_status_record.h"

#if defined(FLUIDITY_HAS_GPU)
#include "fluidity/base/run_on_call.h"
#include "fluidity/transfer/cells_from_particles_gpu.h"
#include "fluidity/transfer/grid_snapshot_gpu.h"
#include "fluidity/transfer/grid_to_particles_gpu.h"
#include "fluidity/transfer/particles_to_grid_gpu.h"
#endif

namespace fluidity::transfer {
namespace {

#if defined(FLUIDITY_HAS_GPU)
// Reserves the per-thread stack that the GPU functions of ParticlesToGrid, of the snapshot stages, of
// GridToParticles and of ComputeCellsFromParticles need (particles_to_grid_gpu.h, grid_snapshot_gpu.h,
// grid_to_particles_gpu.h, cells_from_particles_gpu.h), taken from the driver now so that a GPU too full for it fails
// at setup. kOutOfMemory reports the bytes the driver would hold: the stack of every thread the GPU can run at once.
std::expected<void, TransferFailure> ReserveGpuStack() {
  std::uint64_t bytes_per_thread = 0;
  std::uint64_t resident_threads = 0;
  if (ReadParticlesToGridStackOnGpu(&bytes_per_thread) != RunOnCallStatus::kDone
      || ReadGridSnapshotStackOnGpu(&bytes_per_thread) != RunOnCallStatus::kDone
      || ReadCellsFromParticlesStackOnGpu(&bytes_per_thread) != RunOnCallStatus::kDone
      || ReadGridToParticlesStackOnGpu(&bytes_per_thread) != RunOnCallStatus::kDone
      || ComputeParticlesToGridResidentThreadsOnGpu(&resident_threads) != RunOnCallStatus::kDone) {
    return std::unexpected(TransferFailure{.error = TransferError::kRunOnCallFailed});
  }
  const RunOnCallStatus reserved = ReserveParticlesToGridStackOnGpu(bytes_per_thread);
  if (reserved == RunOnCallStatus::kOutOfMemory) {
    const double stack_bytes = static_cast<double>(bytes_per_thread) * static_cast<double>(resident_threads);
    return std::unexpected(TransferFailure{.error = TransferError::kOutOfMemory, .magnitude = stack_bytes});
  }
  if (reserved != RunOnCallStatus::kDone) {
    return std::unexpected(TransferFailure{.error = TransferError::kRunOnCallFailed});
  }
  return {};
}
#endif

// Takes one piece of `run_memory` for `buffer` and moves the built values into it. `item_count` items of Value make
// the piece, and a failure reports their bytes as the bytes asked. On failure `buffer` is unchanged.
// Requires: item_count x sizeof(Value) fits in 64 bits.
template <BufferValue Value>
std::expected<void, TransferFailure>
BuildPiece(RunOn run_on, std::size_t item_count, RunMemory& run_memory, Buffer<Value>& buffer) {
  std::expected<Buffer<Value>, BufferError> built = BuildBuffer<Value>(run_on, item_count, run_memory);
  if (!built.has_value()) {
    return std::unexpected(ToTransferFailure(built.error(), std::uint64_t{item_count} * sizeof(Value)));
  }
  buffer = std::move(*built);
  return {};
}

}  // namespace

std::expected<TransferBuffers, TransferFailure>
BuildTransferBuffers(RunOn run_on, std::size_t max_particle_count, std::size_t material_count, RunMemory& run_memory) {
  // Step 1: the processor, then the two counts that give the pieces a size.
  const std::expected<void, RunOnError> can_run = CheckCanRunOn(run_on);
  if (!can_run.has_value()) {
    return std::unexpected(ToTransferFailure(can_run.error()));
  }
  // Requires: one processor for the buffers and the block.
  assert(run_on == run_memory.run_on());
  if (max_particle_count == 0 || material_count == 0) {
    return std::unexpected(TransferFailure{.error = TransferError::kBadInput});
  }

  // Step 2: the bytes of the sums and of the offsets. A count whose bytes do not fit in 64 bits cannot be held by any
  // block, so it fails as out of memory with the largest 64-bit number asked.
  constexpr std::uint64_t kLargestByteCount = std::numeric_limits<std::uint64_t>::max();
  constexpr std::uint64_t kSumBytesPerParticle = kNearbyFaceSumsPerParticle * sizeof(grid::NearbyFaceSums);
  constexpr std::uint64_t kOffsetBytesPerMaterial = sizeof(std::uint64_t);
  const bool sum_bytes_wrap = std::uint64_t{max_particle_count} > kLargestByteCount / kSumBytesPerParticle;
  const bool offset_bytes_wrap = std::uint64_t{material_count} > kLargestByteCount / kOffsetBytesPerMaterial;
  if (sum_bytes_wrap || offset_bytes_wrap) {
    return std::unexpected(
        TransferFailure{.error = TransferError::kOutOfMemory, .magnitude = static_cast<double>(kLargestByteCount)}
    );
  }
  const std::size_t sum_count = max_particle_count * kNearbyFaceSumsPerParticle;

  // Step 3: the three pieces in the order the members are declared.
  TransferBuffers transfer_buffers;
  std::expected<void, TransferFailure> built =
      BuildPiece(run_on, sum_count, run_memory, transfer_buffers.nearby_face_sums_);
  if (built.has_value()) {
    built = BuildPiece(run_on, material_count, run_memory, transfer_buffers.particle_offset_by_material_);
  }
  if (built.has_value()) {
    built = BuildPiece(run_on, 1, run_memory, transfer_buffers.status_record_);
  }
  if (!built.has_value()) {
    return std::unexpected(built.error());
  }

  // Step 4: the piece is zero-filled, which reads as a failure with key 0. Store "no failure" so that a stage can keep
  // the first failure with a minimum. The write goes through WriteBuffer, which also reaches a GPU piece.
  const std::array<TransferStatusRecord, 1> no_failure_record = {TransferStatusRecord{}};
  const std::expected<void, BufferError> written = WriteBuffer<TransferStatusRecord>(
      std::span<const TransferStatusRecord>(no_failure_record),
      transfer_buffers.status_record_
  );
  if (!written.has_value()) {
    return std::unexpected(ToTransferFailure(written.error(), sizeof(TransferStatusRecord)));
  }

#if defined(FLUIDITY_HAS_GPU)
  // Step 5: the stage's stack, taken now so that a GPU too full for it fails here rather than at the first launch.
  if (run_on == RunOn::kGpu) {
    if (const std::expected<void, TransferFailure> reserved = ReserveGpuStack(); !reserved.has_value()) {
      return std::unexpected(reserved.error());
    }
  }
#endif
  return transfer_buffers;
}

}  // namespace fluidity::transfer
