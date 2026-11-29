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

// The failure of the particle with the lowest id among those that fail in `fields`, or ParticlesFailure{} when none
// fails. The loop visits every cell place, so the order of the visits does not matter.
ParticlesFailure FindLowestFailureOnCpu(const ParticleFields& fields) {
  const std::size_t cell_place_count = std::size_t{fields.cell_blocks.block_count} * grid::kCellPlacesPerBlock;
  ParticlesFailure lowest_failure{};
  for (std::size_t cell_place = 0; cell_place < cell_place_count; ++cell_place) {
    const ParticlesFailure failure = ComputeCellPlaceFailureAt(fields, cell_place);
    if (failure.error == ParticlesError::kNone) {
      continue;
    }
    const bool is_first_failure = lowest_failure.error == ParticlesError::kNone;
    if (is_first_failure || failure.particle_id < lowest_failure.particle_id) {
      lowest_failure = failure;
    }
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
  return failure;
}

#endif

// Checks the arrays of one material for a range. A failing particle gives its failure with material_index set.
std::expected<void, ParticlesFailure>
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
  if (failure.error == ParticlesError::kNone) {
    return {};
  }
  failure.material_index = static_cast<std::uint32_t>(material_index);
  return std::unexpected(failure);
}

}  // namespace

std::expected<void, ParticlesFailure> CheckParticles(const Particles& particles, grid::CellBlockRange cell_blocks) {
  const ParticlesStorage& storage = ToStorage(particles);
  for (std::size_t material_index = 0; material_index < storage.materials.size(); ++material_index) {
    const std::expected<ParticleFields, ParticlesFailure> fields =
        BuildFieldsToRead(particles, material_index, cell_blocks);
    if (!fields.has_value()) {
      return std::unexpected(fields.error());
    }
    if (const std::expected<void, ParticlesFailure> checked = CheckMaterialFields(storage, *fields, material_index);
        !checked.has_value()) {
      return checked;
    }
  }
  return {};
}

std::expected<void, ParticlesFailure>
CheckParticles(const ParticlesTry& particles_try, grid::CellBlockRange cell_blocks) {
  const ParticlesStorage& storage = ToStorage(ParticlesTryAccess::Owner(particles_try));
  for (std::size_t material_index = 0; material_index < storage.materials.size(); ++material_index) {
    const std::expected<ParticleFields, ParticlesFailure> fields =
        BuildFieldsToRead(particles_try, material_index, cell_blocks);
    if (!fields.has_value()) {
      return std::unexpected(fields.error());
    }
    if (const std::expected<void, ParticlesFailure> checked = CheckMaterialFields(storage, *fields, material_index);
        !checked.has_value()) {
      return checked;
    }
  }
  return {};
}

}  // namespace fluidity::particles
