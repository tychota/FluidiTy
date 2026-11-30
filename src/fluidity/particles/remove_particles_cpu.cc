#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/run_on.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particles_error.h"
#include "fluidity/particles/particles_storage.h"
#include "fluidity/particles/particles_try.h"
#include "fluidity/particles/remove_particles.h"
#include "fluidity/particles/remove_particles_steps.h"

#if defined(FLUIDITY_HAS_GPU)
#include "fluidity/base/run_on_call.h"
#include "fluidity/particles/particles_error_message.h"
#include "fluidity/particles/remove_particles_gpu.h"
#endif

namespace fluidity::particles {
namespace {

ParticlesFailure ToBadInput(std::size_t material_index, double magnitude) {
  return {
      .error = ParticlesError::kBadInput,
      .material_index = static_cast<std::uint32_t>(material_index),
      .magnitude = magnitude,
  };
}

// The failure for the first entry of `indexes` that is not below `particle_count`, or no failure.
// NOLINTBEGIN(bugprone-easily-swappable-parameters): a particle count and a material index, as the callers name them.
std::expected<void, ParticlesFailure>
CheckIndexesAreBelow(std::span<const std::size_t> indexes, std::size_t particle_count, std::size_t material_index) {
  for (const std::size_t index : indexes) {
    if (index >= particle_count) {
      return std::unexpected(ToBadInput(material_index, static_cast<double>(index)));
    }
  }
  return {};
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// The failure for the first entry of `indexes` that is not above the one before it, or no failure. A repeated index
// is not above its predecessor either, so a particle cannot be listed twice.
std::expected<void, ParticlesFailure>
CheckIndexesAscend(std::span<const std::size_t> indexes, std::size_t material_index) {
  for (std::size_t position = 1; position < indexes.size(); ++position) {
    if (indexes[position] <= indexes[position - 1]) {
      return std::unexpected(ToBadInput(material_index, static_cast<double>(indexes[position])));
    }
  }
  return {};
}

// What the amounts step gives back to RemoveParticles.
struct SumsOfCall {
  ParticleAmounts removed{};
  std::uint64_t first_marked_position = kNoMarkedPosition;
};

#if defined(FLUIDITY_HAS_GPU)
// Adds `run_sum` to `total`, one value at a time.
void AddAmounts(ParticleAmounts& total, const ParticleAmounts& run_sum) {
  total.mass += run_sum.mass;
  total.rest_volume += run_sum.rest_volume;
  total.current_volume += run_sum.current_volume;
  total.momentum.x += run_sum.momentum.x;
  total.momentum.y += run_sum.momentum.y;
  total.momentum.z += run_sum.momentum.z;
}

// NOLINTNEXTLINE(bugprone-easily-swappable-parameters): a material index and a byte count, as the callers name them.
ParticlesFailure ToGpuFailure(RunOnCallStatus status, std::size_t material_index, std::uint64_t bytes_asked) {
  ParticlesFailure failure = ToParticlesFailure(ToBufferError(status), bytes_asked);
  failure.material_index = static_cast<std::uint32_t>(material_index);
  return failure;
}
#endif

// Gives the place the amounts step reads the indexes from. On the CPU that is the caller's own copy. On the GPU the
// indexes go to the material's working array with one slice write, which grouping does not use while this call runs.
std::expected<const std::uint64_t*, ParticlesFailure> PlaceIndexes(
    RunOn run_on,
    const std::vector<std::uint64_t>& indexes,
    // NOLINTNEXTLINE(misc-const-correctness): the GPU build writes the working array; the CPU build only ignores it.
    Buffer<std::uint64_t>& working_array,
    std::size_t material_index
) {
  if (run_on == RunOn::kCpu) {
    return indexes.data();
  }
#if defined(FLUIDITY_HAS_GPU)
  if (const std::expected<void, BufferError> written =
          WriteBuffer(std::span<const std::uint64_t>(indexes), working_array, 0);
      !written.has_value()) {
    ParticlesFailure failure = ToParticlesFailure(written.error(), indexes.size() * sizeof(std::uint64_t));
    failure.material_index = static_cast<std::uint32_t>(material_index);
    return std::unexpected(failure);
  }
  return working_array.data();
#else
  // Without GPU code no particles are built for the GPU, so no caller reaches this.
  static_cast<void>(working_array);
  return std::unexpected(
      ParticlesFailure{
          .error = ParticlesError::kRunOnCallFailed,
          .material_index = static_cast<std::uint32_t>(material_index),
      }
  );
#endif
}

// Adds the amounts of the listed particles and finds the first one that already has a removal mark. The CPU adds in
// list order. The GPU adds each run of the list, and the run sums are added here in run order. The first marked
// position is that of the first run that has one, the lowest, since the runs cover the list in order.
std::expected<SumsOfCall, ParticlesFailure>
ComputeSums(RunOn run_on, const RemoveParticlesCall& call, std::size_t material_index) {
  if (run_on == RunOn::kCpu) {
    const RemovalSum cpu_sum = ComputeRemovalSum(call, 0, call.index_count);
    return SumsOfCall{.removed = cpu_sum.removed, .first_marked_position = cpu_sum.first_marked_position};
  }
#if defined(FLUIDITY_HAS_GPU)
  const std::size_t run_count = ComputeRemovalRunCount(call.index_count);
  std::vector<RemovalSum> run_sums(run_count);
  if (const RunOnCallStatus status = ComputeRemovalSumsOnGpu(call, run_sums.data()); status != RunOnCallStatus::kDone) {
    return std::unexpected(ToGpuFailure(status, material_index, run_count * sizeof(RemovalSum)));
  }
  SumsOfCall sums;
  for (const RemovalSum& run_sum : run_sums) {
    AddAmounts(sums.removed, run_sum.removed);
    if (sums.first_marked_position == kNoMarkedPosition) {
      sums.first_marked_position = run_sum.first_marked_position;
    }
  }
  return sums;
#else
  static_cast<void>(material_index);
  return std::unexpected(ParticlesFailure{.error = ParticlesError::kRunOnCallFailed});
#endif
}

// Sets the removal mark of every listed particle.
std::expected<void, ParticlesFailure>
ApplyMarks(RunOn run_on, const RemoveParticlesCall& call, std::size_t material_index) {
  if (run_on == RunOn::kCpu) {
    for (std::size_t position = 0; position < call.index_count; ++position) {
      ApplyRemovalMarkAt(call, position);
    }
    return {};
  }
#if defined(FLUIDITY_HAS_GPU)
  if (const RunOnCallStatus status = ApplyRemovalMarksOnGpu(call); status != RunOnCallStatus::kDone) {
    // One byte for each mark, so the count of marks is the number of bytes asked for.
    return std::unexpected(ToGpuFailure(status, material_index, call.index_count * sizeof(std::uint8_t)));
  }
  return {};
#else
  static_cast<void>(material_index);
  return std::unexpected(ParticlesFailure{.error = ParticlesError::kRunOnCallFailed});
#endif
}

}  // namespace

std::expected<RemoveParticlesResult, ParticlesFailure> RemoveParticles(
    ParticlesTry& particles_try,
    std::size_t material_index,
    std::span<const std::size_t> particle_indexes,
    RemoveReason reason
) {
  // Steps: 1 the material, the reason and the kind of try  2 the indexes  3 the arrays  4 the amounts and the marked
  // check  5 the marks
  ParticlesTryState& state = ParticlesTryAccess::State(particles_try);
  ParticlesStorage& storage = ToStorage(ParticlesTryAccess::Owner(particles_try));

  // Step 1: a material index that names no material, or a reason that names no reason, is the caller's mistake. The
  // largest reason keeps its mark below 255, which a split or a merge uses.
  if (material_index >= storage.materials.size()) {
    return std::unexpected(ToBadInput(material_index, static_cast<double>(material_index)));
  }
  if (reason > RemoveReason::kMarkerNotNeeded) {
    return std::unexpected(ToBadInput(material_index, static_cast<double>(static_cast<std::uint8_t>(reason))));
  }
  // A loaded try holds the groups of a grid piece, and the whole try keeps the particles of the other pieces: a removal
  // there would leave the two apart, and ReadParticleGroups carries no removal mark. Removals go to the whole try.
  if (state.is_loaded_try) {
    return std::unexpected(ToBadInput(material_index, static_cast<double>(material_index)));
  }
  MaterialTryState& material_state = state.materials[material_index];
  MaterialStorage& arrays = storage.arrays[material_index];

  // Step 2: every index is checked on the CPU span before anything is written. An index at or above the particle count
  // names no particle of the grouping, and a list that does not ascend might name one twice.
  if (const std::expected<void, ParticlesFailure> checked =
          CheckIndexesAreBelow(particle_indexes, material_state.particle_count, material_index);
      !checked.has_value()) {
    return std::unexpected(checked.error());
  }
  if (const std::expected<void, ParticlesFailure> checked = CheckIndexesAscend(particle_indexes, material_index);
      !checked.has_value()) {
    return std::unexpected(checked.error());
  }
  if (particle_indexes.empty()) {
    return RemoveParticlesResult{};
  }
  // The marks are kept for every particle of the try, so a buffer with fewer entries is a fault of FluidiTy.
  if (arrays.removal_marks.size() < material_state.particle_count) {
    return std::unexpected(
        ParticlesFailure{
            .error = ParticlesError::kInternalFault,
            .material_index = static_cast<std::uint32_t>(material_index),
        }
    );
  }

  // Step 3: the newest arrays the amounts read. The read copies the committed values of cell blocks that a stage left
  // unwritten into the try buffer, which changes no newest value.
  const grid::CellBlockRange all_blocks = {.first_block = 0, .block_count = state.block_count};
  const std::expected<ParticleFields, ParticlesFailure> fields =
      BuildFieldsToRead(particles_try, material_index, all_blocks);
  if (!fields.has_value()) {
    return std::unexpected(fields.error());
  }
  // The indexes are copied to 64-bit values: std::size_t is not 64 bits on every platform, and the GPU function reads
  // fixed-width values from the working array that the copy is written to.
  std::vector<std::uint64_t> indexes(particle_indexes.size());
  for (std::size_t offset = 0; offset < particle_indexes.size(); ++offset) {
    indexes[offset] = particle_indexes[offset];
  }
  const std::expected<const std::uint64_t*, ParticlesFailure> placed_indexes =
      PlaceIndexes(storage.run_on, indexes, arrays.regroup_working_array, material_index);
  if (!placed_indexes.has_value()) {
    return std::unexpected(placed_indexes.error());
  }
  const RemoveParticlesCall call = {
      .index_count = indexes.size(),
      .particle_indexes = *placed_indexes,
      .removal_marks = arrays.removal_marks.data(),
      .mass = fields->mass,
      .rest_volume = fields->rest_volume,
      .volume_ratio = fields->volume_ratio,
      .velocity_for_next_step = fields->velocity.for_next_step,
      .removal_mark = static_cast<std::uint8_t>(1 + static_cast<std::uint8_t>(reason)),
  };

  // Step 4: add the amounts and look for a particle that is already marked. Nothing is marked yet, and the read of
  // step 3 changed no newest value, so the try holds the same values as before when this fails.
  const std::expected<SumsOfCall, ParticlesFailure> sums = ComputeSums(storage.run_on, call, material_index);
  if (!sums.has_value()) {
    return std::unexpected(sums.error());
  }
  if (sums->first_marked_position != kNoMarkedPosition) {
    return std::unexpected(
        ToBadInput(material_index, static_cast<double>(particle_indexes[sums->first_marked_position]))
    );
  }

  // Step 5: set the marks. The count rises first, so that a failed GPU function, which may have set some marks, still
  // leaves the end of the try to clear the buffer.
  material_state.removal_mark_count += call.index_count;
  if (const std::expected<void, ParticlesFailure> marked = ApplyMarks(storage.run_on, call, material_index);
      !marked.has_value()) {
    return std::unexpected(marked.error());
  }
  return RemoveParticlesResult{.removed = sums->removed};
}

}  // namespace fluidity::particles
