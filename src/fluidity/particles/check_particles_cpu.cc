#include <cstddef>
#include <cstdint>
#include <expected>

#include "fluidity/base/run_on.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/particles/particle_checks_steps.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particles.h"
#include "fluidity/particles/particles_error.h"
#include "fluidity/particles/particles_storage.h"
#include "fluidity/particles/particles_try.h"

#if defined(FLUIDITY_HAS_GPU)
#include <span>

#include "fluidity/base/buffer.h"
#include "fluidity/base/run_on_call.h"
#include "fluidity/particles/check_particles_gpu.h"
#include "fluidity/particles/particles_error_message.h"
#endif

namespace fluidity::particles {
namespace {

// Replaces `lowest_failure` by `failure` when `failure` is a failure and `lowest_failure` is none or has a higher
// particle id. Ids are unique across all materials of one Particles, so folding every failure in gives the lowest id.
void KeepLowestFailure(const ParticlesFailure& failure, ParticlesFailure& lowest_failure) {
  if (failure.error == ParticlesError::kNone) {
    return;
  }
  const bool is_first_failure = lowest_failure.error == ParticlesError::kNone;
  if (is_first_failure || failure.particle_id < lowest_failure.particle_id) {
    lowest_failure = failure;
  }
}

// The failure of the particle with the lowest id among those that fail in `fields`, or ParticlesFailure{} when none
// fails. The loop visits every cell place, so the order of the visits does not matter.
ParticlesFailure FindLowestFailureOnCpu(const ParticleFields& fields) {
  const std::size_t cell_place_count = std::size_t{fields.cell_blocks.block_count} * grid::kCellPlacesPerBlock;
  ParticlesFailure lowest_failure{};
  for (std::size_t cell_place = 0; cell_place < cell_place_count; ++cell_place) {
    const ParticlesFailure failure = ComputeCellPlaceFailureAt(fields, cell_place);
    KeepLowestFailure(failure, lowest_failure);
  }
  return lowest_failure;
}

#if defined(FLUIDITY_HAS_GPU)

// As FindLowestFailureOnCpu, on the GPU: the lowest failing id by an integer minimum, then the failure of that id, each
// read back by the CPU. The expected value is the failure of the check (kNone when no particle fails); the unexpected
// one is a call that failed.
std::expected<ParticlesFailure, ParticlesFailure>
FindLowestFailureOnGpu(const ParticlesStorage& storage, const ParticleFields& fields) {
  const RunOnCallStatus found = FindLowestFailingIdOnGpu(fields, storage.lowest_failing_id.data());
  if (found != RunOnCallStatus::kDone) {
    return std::unexpected(ToParticlesFailure(ToBufferError(found), sizeof(std::uint64_t)));
  }
  std::uint64_t lowest_failing_id = kNoFailingParticleId;
  if (const std::expected<void, BufferError> read =
          ReadBuffer(storage.lowest_failing_id, std::span<std::uint64_t>(&lowest_failing_id, 1));
      !read.has_value()) {
    return std::unexpected(ToParticlesFailure(read.error(), sizeof(std::uint64_t)));
  }
  if (lowest_failing_id == kNoFailingParticleId) {
    return ParticlesFailure{};
  }
  // The record is cleared first, so a record left by an earlier check, even one of the same id, cannot pass the id
  // test below.
  const ParticlesFailure cleared_failure{};
  if (const std::expected<void, BufferError> cleared =
          WriteBuffer(std::span<const ParticlesFailure>(&cleared_failure, 1), storage.run_on_failure, 0);
      !cleared.has_value()) {
    return std::unexpected(ToParticlesFailure(cleared.error(), sizeof(ParticlesFailure)));
  }
  const RunOnCallStatus written =
      WriteLowestFailureOnGpu(fields, storage.lowest_failing_id.data(), storage.run_on_failure.data());
  if (written != RunOnCallStatus::kDone) {
    return std::unexpected(ToParticlesFailure(ToBufferError(written), sizeof(ParticlesFailure)));
  }
  ParticlesFailure failure;
  if (const std::expected<void, BufferError> read =
          ReadBuffer(storage.run_on_failure, std::span<ParticlesFailure>(&failure, 1));
      !read.has_value()) {
    return std::unexpected(ToParticlesFailure(read.error(), sizeof(ParticlesFailure)));
  }
  // The record must be that of the lowest id found. The record was cleared before the call and real ids start at 1,
  // so a record without that id means no thread wrote it.
  if (failure.particle_id != lowest_failing_id) {
    return std::unexpected(ParticlesFailure{.error = ParticlesError::kInternalFault, .particle_id = lowest_failing_id});
  }
  return failure;
}

#endif

// Checks the arrays of one material for a range. The expected value is the failure of the check with material_index
// set, or ParticlesFailure{} when no particle fails; the unexpected one is a call that failed.
std::expected<ParticlesFailure, ParticlesFailure>
CheckMaterialFields(const ParticlesStorage& storage, const ParticleFields& fields, std::size_t material_index) {
  ParticlesFailure failure{};
  if (fields.run_on == RunOn::kGpu) {
#if defined(FLUIDITY_HAS_GPU)
    const std::expected<ParticlesFailure, ParticlesFailure> found = FindLowestFailureOnGpu(storage, fields);
    if (!found.has_value()) {
      ParticlesFailure call_failure = found.error();
      call_failure.material_index = static_cast<std::uint32_t>(material_index);
      return std::unexpected(call_failure);
    }
    failure = *found;
#else
    // Without GPU code BuildParticles never makes GPU particles, so no caller reaches this.
    static_cast<void>(storage);
    return std::unexpected(
        ParticlesFailure{
            .error = ParticlesError::kRunOnCallFailed,
            .material_index = static_cast<std::uint32_t>(material_index),
        }
    );
#endif
  } else {
    failure = FindLowestFailureOnCpu(fields);
  }
  if (failure.error != ParticlesError::kNone) {
    failure.material_index = static_cast<std::uint32_t>(material_index);
  }
  return failure;
}

// Checks every material for the range, built by `build_fields(material_index)`, and returns the failure of the particle
// with the lowest id over all materials. Every material is checked, because the lowest id may be in the last one. A
// failed call (fields that cannot be built, or a GPU call) is returned at once.
template <typename BuildFields>
std::expected<void, ParticlesFailure>
CheckAllMaterials(const ParticlesStorage& storage, const BuildFields& build_fields) {
  ParticlesFailure lowest_failure{};
  for (std::size_t material_index = 0; material_index < storage.materials.size(); ++material_index) {
    const std::expected<ParticleFields, ParticlesFailure> fields = build_fields(material_index);
    if (!fields.has_value()) {
      return std::unexpected(fields.error());
    }
    const std::expected<ParticlesFailure, ParticlesFailure> checked =
        CheckMaterialFields(storage, *fields, material_index);
    if (!checked.has_value()) {
      return std::unexpected(checked.error());
    }
    KeepLowestFailure(*checked, lowest_failure);
  }
  if (lowest_failure.error != ParticlesError::kNone) {
    return std::unexpected(lowest_failure);
  }
  return {};
}

}  // namespace

std::expected<void, ParticlesFailure> CheckParticles(const Particles& particles, grid::CellBlockRange cell_blocks) {
  return CheckAllMaterials(ToStorage(particles), [&](std::size_t material_index) {
    return BuildFieldsToRead(particles, material_index, cell_blocks);
  });
}

std::expected<void, ParticlesFailure>
CheckParticles(const ParticlesTry& particles_try, grid::CellBlockRange cell_blocks) {
  return CheckAllMaterials(ToStorage(ParticlesTryAccess::Owner(particles_try)), [&](std::size_t material_index) {
    return BuildFieldsToRead(particles_try, material_index, cell_blocks);
  });
}

}  // namespace fluidity::particles
