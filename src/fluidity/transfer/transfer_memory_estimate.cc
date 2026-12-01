#include "fluidity/transfer/transfer_memory_estimate.h"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <string_view>
#include <vector>

#include "fluidity/base/check_can_run_on.h"
#include "fluidity/base/memory_count.h"
#include "fluidity/base/run_on.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/nearby_face_weights.h"
#include "fluidity/transfer/face_value_types.h"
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

// Holds a count of copies in the 32 bits an entry has.
std::uint32_t ToCopies(std::size_t count) {
  assert(count <= std::numeric_limits<std::uint32_t>::max());
  return static_cast<std::uint32_t>(std::min<std::size_t>(count, std::numeric_limits<std::uint32_t>::max()));
}

// The entry of an array counted per face place, cell place or particle, in the run's memory for the whole run.
MemoryEstimateEntry
BuildCountedEntry(std::string_view name, CountedPer counted_per, std::uint32_t bytes_each, std::uint32_t copies) {
  return {
      .name = name,
      .counted_per = counted_per,
      .given_count = 0,
      .bytes_each = bytes_each,
      .copies = copies,
      .kept_for = KeptFor::kWholeRun,
      .where = MemoryWhere::kRunOn,
  };
}

// The entry of an array with its own item count.
MemoryEstimateEntry BuildGivenEntry(std::string_view name, std::uint64_t given_count, std::uint32_t bytes_each) {
  return {
      .name = name,
      .counted_per = CountedPer::kGivenCount,
      .given_count = given_count,
      .bytes_each = bytes_each,
      .copies = 1,
      .kept_for = KeptFor::kWholeRun,
      .where = MemoryWhere::kRunOn,
  };
}

// The most ingredients that BuildTransferMemoryEstimate accepts: 2^28. Eight bytes each, at most 2^31, fit the 32-bit
// bytes_each of an entry with room to spare (2^29 - 1 is the most that fits).
[[maybe_unused]] constexpr std::uint32_t kMaxIngredientCount = 268435456;

// The bytes of one stored element, as the entry's bytes_each.
template <typename Element>
constexpr std::uint32_t kElementBytes = static_cast<std::uint32_t>(sizeof(Element));

}  // namespace

// NOLINTBEGIN(bugprone-easily-swappable-parameters): a count of materials and a count of sets, as the declaration.
std::vector<MemoryEstimateEntry> BuildTransferMemoryEstimate(
    std::uint32_t ingredient_count,
    std::size_t material_count,
    std::size_t material_set_count,
    std::size_t sets_without_solve
) {
  assert(sets_without_solve <= material_set_count);
  assert(ingredient_count >= 1 && ingredient_count <= kMaxIngredientCount);
  const std::uint32_t sets = ToCopies(material_set_count);
  const std::uint32_t sets_with_solve = ToCopies(material_set_count - std::min(sets_without_solve, material_set_count));
  constexpr CountedPer kFace = CountedPer::kFacePlace;
  constexpr CountedPer kCell = CountedPer::kCellPlace;

  // The three working buffers, in the order BuildTransferBuffers takes them.
  std::vector<MemoryEstimateEntry> estimate = {
      BuildCountedEntry(
          "transfer: working buffers: nearby face sums",
          CountedPer::kParticle,
          kNearbyFaceSumsPerParticle * kElementBytes<grid::NearbyFaceSums>,
          1
      ),
      BuildGivenEntry("transfer: working buffers: material offsets", material_count, kElementBytes<std::uint64_t>),
      BuildGivenEntry("transfer: working buffers: status record", 1, kElementBytes<TransferStatusRecord>),

      // GridFromParticles, in the order BuildGridFromParticles takes its arrays.
      BuildCountedEntry("transfer: grid from particles: mass", kFace, kElementBytes<double>, sets),
      BuildCountedEntry("transfer: grid from particles: momentum", kFace, kElementBytes<double>, sets),
      BuildCountedEntry("transfer: grid from particles: force", kFace, kElementBytes<double>, sets),
      BuildCountedEntry("transfer: grid from particles: weight sum", kFace, kElementBytes<double>, sets),
      BuildCountedEntry("transfer: grid from particles: velocity", kFace, kElementBytes<double>, sets),
      BuildCountedEntry("transfer: grid from particles: value kind", kFace, kElementBytes<FaceValueKind>, sets),
      BuildCountedEntry("transfer: grid from particles: sides reaching", kFace, kElementBytes<SidesAtFace>, sets),

      // The snapshot before forces: no filled_from_solved.
      BuildCountedEntry("transfer: snapshot before forces: velocity", kFace, kElementBytes<double>, sets),
      BuildCountedEntry("transfer: snapshot before forces: value kind", kFace, kElementBytes<FaceValueKind>, sets),
      BuildCountedEntry("transfer: snapshot before forces: is source", kFace, kElementBytes<std::uint8_t>, sets),
      BuildCountedEntry("transfer: snapshot before forces: side", kFace, kElementBytes<contact::PlateSide>, sets),
      BuildCountedEntry("transfer: snapshot before forces: outside solid", kFace, kElementBytes<std::uint8_t>, sets),
      BuildCountedEntry("transfer: snapshot before forces: filled", kFace, kElementBytes<FilledVelocitiesAtFace>, sets),

      // The snapshot after pressure; filled_from_solved only for the sets a solve writes.
      BuildCountedEntry("transfer: snapshot after pressure: velocity", kFace, kElementBytes<double>, sets),
      BuildCountedEntry("transfer: snapshot after pressure: value kind", kFace, kElementBytes<FaceValueKind>, sets),
      BuildCountedEntry("transfer: snapshot after pressure: is source", kFace, kElementBytes<std::uint8_t>, sets),
      BuildCountedEntry("transfer: snapshot after pressure: side", kFace, kElementBytes<contact::PlateSide>, sets),
      BuildCountedEntry("transfer: snapshot after pressure: outside solid", kFace, kElementBytes<std::uint8_t>, sets),
      BuildCountedEntry(
          "transfer: snapshot after pressure: filled",
          kFace,
          kElementBytes<FilledVelocitiesAtFace>,
          sets
      ),
      BuildCountedEntry(
          "transfer: snapshot after pressure: filled from solved",
          kFace,
          kElementBytes<FilledVelocitiesAtFace>,
          sets_with_solve
      ),

      // CellsFromParticles; the last array holds ingredient_count values per cell place.
      BuildCountedEntry("transfer: cells from particles: mass", kCell, kElementBytes<double>, sets),
      BuildCountedEntry("transfer: cells from particles: rest volume", kCell, kElementBytes<double>, sets),
      BuildCountedEntry("transfer: cells from particles: current volume", kCell, kElementBytes<double>, sets),
      BuildCountedEntry(
          "transfer: cells from particles: ingredient volume",
          kCell,
          kElementBytes<double> * ingredient_count,
          sets
      ),
  };
  return estimate;
}
// NOLINTEND(bugprone-easily-swappable-parameters)

std::expected<MemoryEstimateEntry, TransferFailure> BuildTransferStackEstimate(RunOn run_on) {
  MemoryEstimateEntry entry = {
      .name = "transfer: GPU stack of the transfer stages",
      .counted_per = CountedPer::kGivenCount,
      .given_count = 0,
      .bytes_each = 0,
      .copies = 1,
      .kept_for = KeptFor::kWholeRun,
      .where = MemoryWhere::kDriverStack,
  };
  if (run_on == RunOn::kCpu) {
    return entry;
  }
  if (!CheckCanRunOn(run_on).has_value()) {
    return std::unexpected(TransferFailure{.error = TransferError::kRunOnCallFailed});
  }
#if defined(FLUIDITY_HAS_GPU)
  std::uint64_t bytes_per_thread = 0;
  std::uint64_t resident_threads = 0;
  if (ReadParticlesToGridStackOnGpu(&bytes_per_thread) != RunOnCallStatus::kDone
      || ReadGridSnapshotStackOnGpu(&bytes_per_thread) != RunOnCallStatus::kDone
      || ReadCellsFromParticlesStackOnGpu(&bytes_per_thread) != RunOnCallStatus::kDone
      || ReadGridToParticlesStackOnGpu(&bytes_per_thread) != RunOnCallStatus::kDone
      || ComputeParticlesToGridResidentThreadsOnGpu(&resident_threads) != RunOnCallStatus::kDone) {
    return std::unexpected(TransferFailure{.error = TransferError::kRunOnCallFailed});
  }
  entry.given_count = resident_threads;
  entry.bytes_each = static_cast<std::uint32_t>(bytes_per_thread);
  return entry;
#else
  // Without GPU code CheckCanRunOn never accepts the GPU, so no caller reaches this.
  return std::unexpected(TransferFailure{.error = TransferError::kRunOnCallFailed});
#endif
}

}  // namespace fluidity::transfer
