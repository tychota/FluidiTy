#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/check_can_run_on.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/scalar_math.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/particles/group_particles_by_block.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particles_error.h"
#include "fluidity/particles/particles_try.h"
#include "fluidity/transfer/face_value_types.h"
#include "fluidity/transfer/failure_mapping.h"
#include "fluidity/transfer/grid_from_particles.h"
#include "fluidity/transfer/material_set.h"
#include "fluidity/transfer/particles_to_grid.h"
#include "fluidity/transfer/particles_to_grid_steps.h"
#include "fluidity/transfer/transfer_arrays.h"
#include "fluidity/transfer/transfer_buffers.h"
#include "fluidity/transfer/transfer_error.h"
#include "fluidity/transfer/transfer_settings.h"
#include "fluidity/transfer/transfer_status_record.h"

#if defined(FLUIDITY_HAS_GPU)
#include "fluidity/base/run_on_call.h"
#include "fluidity/transfer/particles_to_grid_gpu.h"
#endif

namespace fluidity::transfer {
namespace {

// The counted materials and the arrays of their particles, as step 1 found them. `fields` has one entry for each
// material of the try; an entry of a material that is not counted is empty and never read.
struct CountedParticles {
  std::vector<particles::ParticleFields> fields;
  std::vector<std::uint32_t> counted_material_index;  // Ascending.
  // One entry for each material of the try: the counted index of the material's first particle, that is, the particles
  // of the counted materials before it. A material that is not counted holds the offset of the next counted one.
  std::vector<std::uint64_t> material_offset;
  std::uint64_t particle_count = 0;  // The particles of all counted materials.
};

// For this file only: a bad-input failure with `magnitude` and no particle or face.
TransferFailure BuildBadInput(double magnitude) {
  return {.error = TransferError::kBadInput, .magnitude = magnitude};
}

// For this file only: checks the numbers and the range of the call that are not arrays: step_try, the minimum weight
// sum and the range of blocks.
std::expected<void, TransferFailure>
CheckCallNumbers(const ParticlesToGridInputs& inputs, const TransferSettings& settings) {
  const bool is_minimum_usable =
      math::IsFinite(settings.min_weight_sum_at_face) && settings.min_weight_sum_at_face >= 0;
  if (!is_minimum_usable) {
    return std::unexpected(BuildBadInput(settings.min_weight_sum_at_face));
  }
  if (inputs.step_try == 0) {
    return std::unexpected(BuildBadInput(0));
  }
  const std::uint64_t range_end = std::uint64_t{inputs.blocks.first_block} + inputs.blocks.block_count;
  if (range_end > inputs.grid.counts().cell_blocks) {
    return std::unexpected(BuildBadInput(static_cast<double>(range_end)));
  }
  return {};
}

// For this file only: checks that `values` is bound to the grid of the call, by version and by block count.
template <typename Values>
std::expected<void, TransferFailure> CheckBoundToGrid(const grid::StaggeredGrid& staggered_grid, const Values& values) {
  const std::expected<void, grid::GridFailure> version_checked =
      grid::CheckGridVersion(staggered_grid, values.grid_version());
  if (!version_checked.has_value()) {
    return std::unexpected(ToTransferFailure(version_checked.error()));
  }
  if (values.block_count() != staggered_grid.counts().cell_blocks) {
    return std::unexpected(TransferFailure{.error = TransferError::kWrongGridVersion});
  }
  return {};
}

// For this file only: checks the grid version of every array the call reads or writes, in the order the arrays are
// declared.
std::expected<void, TransferFailure>
CheckArrayVersions(const ParticlesToGridInputs& inputs, const GridFromParticles& grid_from_particles) {
  const grid::StaggeredGrid& staggered_grid = inputs.grid;
  const std::expected<void, grid::GridFailure> solids_version_checked =
      grid::CheckGridVersion(staggered_grid, inputs.solids_at_start.grid_version);
  if (!solids_version_checked.has_value()) {
    return std::unexpected(ToTransferFailure(solids_version_checked.error()));
  }
  const std::array<std::expected<void, TransferFailure>, 9> checks = {
      CheckBoundToGrid(staggered_grid, inputs.solids_at_start.outside_solid),
      CheckBoundToGrid(staggered_grid, inputs.solids_at_start.side),
      CheckBoundToGrid(staggered_grid, grid_from_particles.mass),
      CheckBoundToGrid(staggered_grid, grid_from_particles.momentum),
      CheckBoundToGrid(staggered_grid, grid_from_particles.force),
      CheckBoundToGrid(staggered_grid, grid_from_particles.weight_sum),
      CheckBoundToGrid(staggered_grid, grid_from_particles.velocity),
      CheckBoundToGrid(staggered_grid, grid_from_particles.value_kind),
      CheckBoundToGrid(staggered_grid, grid_from_particles.sides_reaching),
  };
  for (const std::expected<void, TransferFailure>& check : checks) {
    if (!check.has_value()) {
      return check;
    }
  }
  return {};
}

// For this file only: step 1 up to the arrays of the particles. Checks the numbers, the mask, the sizes against the
// buffers and the versions of the arrays. Returns the set's key.
std::expected<MaterialSetKey, TransferFailure> CheckCallInputs(
    const ParticlesToGridInputs& inputs,
    const TransferSettings& settings,
    const GridFromParticles& grid_from_particles,
    const TransferBuffers& transfer_buffers
) {
  const std::size_t material_count = inputs.particles_try.material_count();
  const std::expected<MaterialSetKey, TransferFailure> set_key =
      ToMaterialSetKey(inputs.material_is_counted, material_count);
  if (!set_key.has_value()) {
    return set_key;
  }
  const std::expected<void, TransferFailure> numbers_checked = CheckCallNumbers(inputs, settings);
  if (!numbers_checked.has_value()) {
    return std::unexpected(numbers_checked.error());
  }
  const bool is_force_list_usable =
      inputs.internal_force_per_area.empty() || inputs.internal_force_per_area.size() == material_count;
  if (!is_force_list_usable) {
    return std::unexpected(BuildBadInput(static_cast<double>(inputs.internal_force_per_area.size())));
  }
  if (material_count > transfer_buffers.material_count()) {
    return std::unexpected(BuildBadInput(static_cast<double>(material_count)));
  }
  std::uint64_t counted_particle_count = 0;
  for (std::size_t material = 0; material < material_count; ++material) {
    if (inputs.material_is_counted[material] != 0) {
      counted_particle_count += inputs.particles_try.particle_count(material);
    }
  }
  if (counted_particle_count > transfer_buffers.max_particle_count()) {
    return std::unexpected(BuildBadInput(static_cast<double>(counted_particle_count)));
  }
  const std::expected<void, TransferFailure> versions_checked = CheckArrayVersions(inputs, grid_from_particles);
  if (!versions_checked.has_value()) {
    return std::unexpected(versions_checked.error());
  }
  return *set_key;
}

// For this file only: checks that every array of the call is on the processor of the grid, and that the processor can
// run. Returns the processor.
std::expected<RunOn, TransferFailure> CheckProcessors(
    const ParticlesToGridInputs& inputs,
    const GridFromParticles& grid_from_particles,
    const TransferBuffers& transfer_buffers
) {
  const RunOn run_on = inputs.grid.run_on();
  const std::array<RunOn, 11> array_processors = {
      transfer_buffers.run_on(),
      inputs.solids_at_start.outside_solid.run_on(),
      inputs.solids_at_start.side.run_on(),
      inputs.solids_at_start.solid_velocity.run_on(),
      grid_from_particles.mass.run_on(),
      grid_from_particles.momentum.run_on(),
      grid_from_particles.force.run_on(),
      grid_from_particles.weight_sum.run_on(),
      grid_from_particles.velocity.run_on(),
      grid_from_particles.value_kind.run_on(),
      grid_from_particles.sides_reaching.run_on(),
  };
  for (const RunOn array_processor : array_processors) {
    if (array_processor != run_on) {
      return std::unexpected(TransferFailure{.error = TransferError::kRunOnCallFailed});
    }
  }
  if (!CheckCanRunOn(run_on).has_value()) {
    return std::unexpected(TransferFailure{.error = TransferError::kRunOnCallFailed});
  }
  return run_on;
}

// For this file only: step 1 from the arrays of the particles on: reads the arrays of each counted material on the
// processor `run_on`, checks the grouping, and numbers the counted particles: the offset of every material. The values
// of the particles are checked later, by the pass 1 of the processor.
std::expected<CountedParticles, TransferFailure>
ReadCountedParticles(const ParticlesToGridInputs& inputs, RunOn run_on) {
  const std::size_t material_count = inputs.particles_try.material_count();
  CountedParticles counted;
  counted.fields.resize(material_count);
  counted.material_offset.resize(material_count);
  for (std::size_t material = 0; material < material_count; ++material) {
    counted.material_offset[material] = counted.particle_count;
    if (inputs.material_is_counted[material] == 0) {
      continue;
    }
    const std::expected<particles::ParticleFields, particles::ParticlesFailure> fields =
        particles::BuildFieldsToRead(inputs.particles_try, material, inputs.grid.all_blocks());
    if (!fields.has_value()) {
      return std::unexpected(ToTransferFailure(fields.error()));
    }
    if (fields->run_on != run_on) {
      return std::unexpected(TransferFailure{.error = TransferError::kRunOnCallFailed});
    }
    counted.fields[material] = *fields;
    counted.counted_material_index.push_back(static_cast<std::uint32_t>(material));
    counted.particle_count += fields->particle_count;
  }
  const std::expected<void, particles::ParticlesFailure> grouping_checked =
      particles::CheckGrouping(inputs.particles_try, inputs.grid, particles::GroupingSettings{});
  if (!grouping_checked.has_value()) {
    return std::unexpected(ToTransferFailure(grouping_checked.error()));
  }
  return counted;
}

// For this file only: the call of the per-item steps, on the processor of `inputs.grid`: the arrays are those of the
// grid, the buffers and the particles, and the lists are the CPU's own (the GPU half copies them).
ParticlesToGridCall BuildStepsCall(
    const ParticlesToGridInputs& inputs,
    const TransferSettings& settings,
    const CountedParticles& counted,
    GridFromParticles& grid_from_particles,
    TransferBuffers& transfer_buffers
) {
  return {
      .tables = inputs.grid.tables(inputs.grid.run_on()),
      .blocks = inputs.blocks,
      .face_sums =
          {
              .fields = counted.fields.data(),
              .counted_count = static_cast<std::uint32_t>(counted.counted_material_index.size()),
              .counted_material_index = counted.counted_material_index.data(),
              .particle_sums = transfer_buffers.nearby_face_sums().data(),
              .material_offset = transfer_buffers.particle_offset_by_material().data(),
              .solids = ToSolidsAtFacesOnProcessor(inputs.solids_at_start),
              .internal_force_per_area =
                  inputs.internal_force_per_area.empty() ? nullptr : inputs.internal_force_per_area.data(),
              .min_weight_sum_at_face = settings.min_weight_sum_at_face,
          },
      .particle_sums_to_write = transfer_buffers.nearby_face_sums().data(),
      .counted_particle_count = counted.particle_count,
      .outputs = {
          .mass = grid_from_particles.mass.data(),
          .momentum = grid_from_particles.momentum.data(),
          .force = grid_from_particles.force.data(),
          .weight_sum = grid_from_particles.weight_sum.data(),
          .velocity = grid_from_particles.velocity.data(),
          .value_kind = grid_from_particles.value_kind.data(),
          .sides_reaching = grid_from_particles.sides_reaching.data(),
      },
  };
}

// For this file only: passes 1 and 2 on the CPU (the first part of step 1 and step 2 of the header). Pass 1 checks the
// values of each counted particle and reports the lowest id that fails. Pass 2 computes the sums of each counted
// particle and reports the failing particle with the lowest id among those whose cell is in a block of the range
// (ApplyParticleSumsAt says why a border particle is not reported). Each pass reports through the failure key, as the
// GPU does, so an id that fits no key is kInternalFault on both processors.
std::expected<void, TransferFailure> ApplyParticlePassesOnCpu(const ParticlesToGridCall& call) {
  FirstFailure first_check_failure;
  for (std::uint64_t counted_index = 0; counted_index < call.counted_particle_count; ++counted_index) {
    const TransferFailure failure = CheckParticleAt(call, counted_index);
    if (failure.error != TransferError::kNone) {
      ApplyFailureOffer(first_check_failure, kPassCheckInput, failure.particle_id, failure);
    }
  }
  if (first_check_failure.key != kNoFailureKey) {
    return std::unexpected(ToReportedFailure(first_check_failure));
  }
  FirstFailure first_sums_failure;
  for (std::uint64_t counted_index = 0; counted_index < call.counted_particle_count; ++counted_index) {
    const TransferFailure failure = ApplyParticleSumsAt(call, counted_index);
    if (failure.error != TransferError::kNone) {
      ApplyFailureOffer(first_sums_failure, kPassParticleSums, failure.particle_id, failure);
    }
  }
  if (first_sums_failure.key != kNoFailureKey) {
    return std::unexpected(ToReportedFailure(first_sums_failure));
  }
  return {};
}

// For this file only: pass 3 on the CPU, which is steps 3 and 4 of the header. Gives each face place of the range its
// sums, in ascending face place index, and returns the counts of the faces by kind, or the failure of the lowest
// face.
std::expected<ParticlesToGridResult, TransferFailure> ApplyFacePassOnCpu(const ParticlesToGridCall& call) {
  ParticlesToGridResult result = {.face_count_from_particles = 0, .face_count_too_few_particles = 0};
  const std::uint64_t place_count =
      std::uint64_t{call.blocks.block_count} * static_cast<std::uint64_t>(grid::kFacePlacesPerBlock);
  for (std::uint64_t place_in_range = 0; place_in_range < place_count; ++place_in_range) {
    FaceValueKind kind = FaceValueKind::kNoValue;
    const TransferFailure failure = ApplyFaceSumsAt(call, place_in_range, &kind);
    if (failure.error != TransferError::kNone) {
      return std::unexpected(failure);
    }
    result.face_count_from_particles += kind == FaceValueKind::kFromParticles ? 1 : 0;
    result.face_count_too_few_particles += kind == FaceValueKind::kTooFewParticles ? 1 : 0;
  }
  return result;
}

#if defined(FLUIDITY_HAS_GPU)
// For this file only: the three passes on the GPU. The call's lists are copied by the GPU half.
std::expected<ParticlesToGridResult, TransferFailure> ApplyPassesOnGpu(
    const ParticlesToGridInputs& inputs,
    const CountedParticles& counted,
    const ParticlesToGridCall& call,
    TransferBuffers& transfer_buffers
) {
  const ParticlesToGridGpuLists lists = {
      .fields = counted.fields,
      .counted_material_index = counted.counted_material_index,
      .internal_force_per_area = inputs.internal_force_per_area,
  };
  ParticlesToGridGpuAnswer answer;
  const RunOnCallStatus status = ParticlesToGridOnGpu(call, lists, transfer_buffers.status_record().data(), &answer);
  if (status != RunOnCallStatus::kDone) {
    return std::unexpected(ToTransferFailure(ToBufferError(status), 0));
  }
  if (answer.failure.error != TransferError::kNone) {
    return std::unexpected(answer.failure);
  }
  return ParticlesToGridResult{
      .face_count_from_particles = answer.face_count_from_particles,
      .face_count_too_few_particles = answer.face_count_too_few_particles,
  };
}
#endif

}  // namespace

std::expected<ParticlesToGridResult, TransferFailure> ParticlesToGrid(
    const ParticlesToGridInputs& inputs,
    const TransferSettings& settings,
    GridFromParticles& grid_from_particles,
    TransferBuffers& transfer_buffers
) {
  // A failed call leaves the output invalid, so a later stage reports kWrongStageOrder.
  grid_from_particles.step_try = 0;
  const std::expected<RunOn, TransferFailure> run_on = CheckProcessors(inputs, grid_from_particles, transfer_buffers);
  if (!run_on.has_value()) {
    return std::unexpected(run_on.error());
  }

  // Step 1: check the inputs, in the order of the failures the header lists. The values of the particles are checked
  // by the first pass of the processor.
  const std::expected<MaterialSetKey, TransferFailure> set_key =
      CheckCallInputs(inputs, settings, grid_from_particles, transfer_buffers);
  if (!set_key.has_value()) {
    return std::unexpected(set_key.error());
  }
  const std::expected<CountedParticles, TransferFailure> counted = ReadCountedParticles(inputs, *run_on);
  if (!counted.has_value()) {
    return std::unexpected(counted.error());
  }
  const std::expected<void, BufferError> offsets_written = WriteBuffer(
      std::span<const std::uint64_t>(counted->material_offset),
      transfer_buffers.particle_offset_by_material(),
      0
  );
  if (!offsets_written.has_value()) {
    return std::unexpected(ToTransferFailure(offsets_written.error(), 0));
  }
  const ParticlesToGridCall call = BuildStepsCall(inputs, settings, *counted, grid_from_particles, transfer_buffers);

  // The rest of step 1 (the check of the values), then steps 2 to 4 on the processor: the sums of each particle, then
  // the sums, the velocity and the kind of each face of the range.
  std::expected<ParticlesToGridResult, TransferFailure> result =
      ParticlesToGridResult{.face_count_from_particles = 0, .face_count_too_few_particles = 0};
  if (*run_on == RunOn::kGpu) {
#if defined(FLUIDITY_HAS_GPU)
    result = ApplyPassesOnGpu(inputs, *counted, call, transfer_buffers);
#else
    // Without GPU code CheckCanRunOn never accepts the GPU, so no caller reaches this.
    return std::unexpected(TransferFailure{.error = TransferError::kRunOnCallFailed});
#endif
  } else {
    const std::expected<void, TransferFailure> particles_passed = ApplyParticlePassesOnCpu(call);
    if (!particles_passed.has_value()) {
      return std::unexpected(particles_passed.error());
    }
    result = ApplyFacePassOnCpu(call);
  }
  if (!result.has_value()) {
    return result;
  }

  // The output becomes valid only now: its key, its version and its try make it valid.
  grid_from_particles.material_set = *set_key;
  grid_from_particles.grid_version = inputs.grid.version();
  grid_from_particles.step_try = inputs.step_try;
  return result;
}

}  // namespace fluidity::transfer
