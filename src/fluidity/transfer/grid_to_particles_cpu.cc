#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/check_can_run_on.h"
#include "fluidity/base/run_on.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/particles/group_particles_by_block.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particles_error.h"
#include "fluidity/particles/particles_try.h"
#include "fluidity/transfer/failure_mapping.h"
#include "fluidity/transfer/grid_at_particle.h"
#include "fluidity/transfer/grid_from_particles.h"
#include "fluidity/transfer/grid_snapshot.h"
#include "fluidity/transfer/grid_to_particles.h"
#include "fluidity/transfer/grid_to_particles_steps.h"
#include "fluidity/transfer/material_set.h"
#include "fluidity/transfer/particles_to_grid_steps.h"
#include "fluidity/transfer/transfer_arrays.h"
#include "fluidity/transfer/transfer_buffers.h"
#include "fluidity/transfer/transfer_error.h"
#include "fluidity/transfer/transfer_status_record.h"

#if defined(FLUIDITY_HAS_GPU)
#include "fluidity/base/run_on_call.h"
#include "fluidity/transfer/grid_to_particles_gpu.h"
#endif

namespace fluidity::transfer {
namespace {

// For this file only: a bad-input failure with `magnitude` and no particle or face.
TransferFailure BuildBadInput(double magnitude) {
  return {.error = TransferError::kBadInput, .magnitude = magnitude};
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

// For this file only: checks the grid version of one snapshot and of each of its arrays. `filled_from_solved` is
// checked only when `is_solved_kept` says the call reads it.
std::expected<void, TransferFailure>
CheckSnapshotVersions(const grid::StaggeredGrid& staggered_grid, const GridSnapshot& snapshot, bool is_solved_kept) {
  const std::expected<void, grid::GridFailure> version_checked =
      grid::CheckGridVersion(staggered_grid, snapshot.grid_version);
  if (!version_checked.has_value()) {
    return std::unexpected(ToTransferFailure(version_checked.error()));
  }
  const std::array<std::expected<void, TransferFailure>, 6> checks = {
      CheckBoundToGrid(staggered_grid, snapshot.velocity),
      CheckBoundToGrid(staggered_grid, snapshot.value_kind),
      CheckBoundToGrid(staggered_grid, snapshot.is_source),
      CheckBoundToGrid(staggered_grid, snapshot.side),
      CheckBoundToGrid(staggered_grid, snapshot.outside_solid),
      CheckBoundToGrid(staggered_grid, snapshot.filled),
  };
  for (const std::expected<void, TransferFailure>& check : checks) {
    if (!check.has_value()) {
      return check;
    }
  }
  if (is_solved_kept) {
    return CheckBoundToGrid(staggered_grid, snapshot.filled_from_solved);
  }
  return {};
}

// For this file only: checks that every array of the call is on the processor of the grid, and that the processor can
// run. The empty filled_from_solved of a snapshot built without one is on the CPU whatever the processor, so it counts
// only when it has room; a call that has none for its solved flags fails later, with its own bad-input magnitude.
// Returns the processor.
std::expected<RunOn, TransferFailure> CheckProcessors(
    const GridToParticlesInputs& inputs,
    std::span<Buffer<GridAtParticle>> grid_at_particles,
    const TransferBuffers& transfer_buffers
) {
  const RunOn run_on = inputs.grid.run_on();
  std::vector<RunOn> array_processors = {transfer_buffers.run_on()};
  for (const GridSnapshot* snapshot : {&inputs.before_forces, &inputs.after_pressure}) {
    array_processors.push_back(snapshot->velocity.run_on());
    array_processors.push_back(snapshot->value_kind.run_on());
    array_processors.push_back(snapshot->is_source.run_on());
    array_processors.push_back(snapshot->side.run_on());
    array_processors.push_back(snapshot->outside_solid.run_on());
    array_processors.push_back(snapshot->filled.run_on());
    if (snapshot->filled_from_solved.max_cell_blocks() != 0) {
      array_processors.push_back(snapshot->filled_from_solved.run_on());
    }
  }
  array_processors.push_back(inputs.grid_from_particles.sides_reaching.run_on());
  if (inputs.cell_was_solved != nullptr) {
    array_processors.push_back(inputs.cell_was_solved->run_on());
  }
  for (const RunOn array_processor : array_processors) {
    if (array_processor != run_on) {
      return std::unexpected(TransferFailure{.error = TransferError::kRunOnCallFailed});
    }
  }
  for (const Buffer<GridAtParticle>& buffer : grid_at_particles) {
    if (buffer.size() != 0 && buffer.run_on() != run_on) {
      return std::unexpected(TransferFailure{.error = TransferError::kRunOnCallFailed});
    }
  }
  if (!CheckCanRunOn(run_on).has_value()) {
    return std::unexpected(TransferFailure{.error = TransferError::kRunOnCallFailed});
  }
  return run_on;
}

// For this file only: the part of step 1 that needs no particle: the mask, the range, the buffers, the two snapshots
// (time, try, set) and the versions. Returns the set's key.
std::expected<MaterialSetKey, TransferFailure>
CheckCallInputs(const GridToParticlesInputs& inputs, std::span<Buffer<GridAtParticle>> grid_at_particles) {
  const std::size_t material_count = inputs.particles_try.material_count();
  const std::expected<MaterialSetKey, TransferFailure> set_key =
      ToMaterialSetKey(inputs.material_is_counted, material_count);
  if (!set_key.has_value()) {
    return set_key;
  }
  const std::uint64_t range_end = std::uint64_t{inputs.blocks.first_block} + inputs.blocks.block_count;
  if (range_end > inputs.grid.counts().cell_blocks) {
    return std::unexpected(BuildBadInput(static_cast<double>(range_end)));
  }
  if (grid_at_particles.size() < material_count) {
    return std::unexpected(BuildBadInput(static_cast<double>(grid_at_particles.size())));
  }
  for (std::size_t material = 0; material < material_count; ++material) {
    const bool is_too_short = inputs.material_is_counted[material] != 0
        && grid_at_particles[material].size() < inputs.particles_try.particle_count(material);
    if (is_too_short) {
      return std::unexpected(BuildBadInput(static_cast<double>(material)));
    }
  }
  const GridSnapshot& before_forces = inputs.before_forces;
  const GridSnapshot& after_pressure = inputs.after_pressure;
  const bool is_time_right =
      before_forces.time == GridTime::kBeforeForces && after_pressure.time == GridTime::kAfterPressure;
  const bool is_try_valid = before_forces.step_try != 0 && before_forces.step_try == after_pressure.step_try
      && inputs.grid_from_particles.step_try == before_forces.step_try;
  if (!is_time_right || !is_try_valid) {
    return std::unexpected(TransferFailure{.error = TransferError::kWrongStageOrder});
  }
  for (const GridSnapshot* snapshot : {&before_forces, &after_pressure}) {
    if (snapshot->material_set != *set_key) {
      return std::unexpected(
          TransferFailure{
              .error = TransferError::kWrongMaterialSet,
              .magnitude = static_cast<double>(snapshot->material_set.lowest_material_index),
          }
      );
    }
  }
  if (inputs.grid_from_particles.material_set != *set_key) {
    return std::unexpected(
        TransferFailure{
            .error = TransferError::kWrongMaterialSet,
            .magnitude = static_cast<double>(inputs.grid_from_particles.material_set.lowest_material_index),
        }
    );
  }
  const bool is_solved_read = inputs.cell_was_solved != nullptr;
  if (is_solved_read && after_pressure.filled_from_solved.max_cell_blocks() == 0) {
    return std::unexpected(BuildBadInput(-1.0));
  }
  const std::expected<void, grid::GridFailure> sides_version_checked =
      grid::CheckGridVersion(inputs.grid, inputs.grid_from_particles.grid_version);
  if (!sides_version_checked.has_value()) {
    return std::unexpected(ToTransferFailure(sides_version_checked.error()));
  }
  const std::expected<void, TransferFailure> sides_checked =
      CheckBoundToGrid(inputs.grid, inputs.grid_from_particles.sides_reaching);
  if (!sides_checked.has_value()) {
    return std::unexpected(sides_checked.error());
  }
  const std::expected<void, TransferFailure> before_checked = CheckSnapshotVersions(inputs.grid, before_forces, false);
  if (!before_checked.has_value()) {
    return std::unexpected(before_checked.error());
  }
  const std::expected<void, TransferFailure> after_checked =
      CheckSnapshotVersions(inputs.grid, after_pressure, is_solved_read);
  if (!after_checked.has_value()) {
    return std::unexpected(after_checked.error());
  }
  if (is_solved_read) {
    const std::expected<void, TransferFailure> solved_checked = CheckBoundToGrid(inputs.grid, *inputs.cell_was_solved);
    if (!solved_checked.has_value()) {
      return std::unexpected(solved_checked.error());
    }
  }
  return *set_key;
}

// For this file only: step 1 from the arrays of the particles on: reads the arrays of each counted material for the
// range on the processor `run_on`, and checks the grouping. The values of the counted particles are checked later, by
// pass 1 of the processor. Returns the arrays of every material; an entry of an uncounted material is empty.
std::expected<std::vector<particles::ParticleFields>, TransferFailure>
ReadCountedParticles(const GridToParticlesInputs& inputs, RunOn run_on) {
  const std::size_t material_count = inputs.particles_try.material_count();
  std::vector<particles::ParticleFields> all_fields(material_count);
  for (std::size_t material = 0; material < material_count; ++material) {
    if (inputs.material_is_counted[material] == 0) {
      continue;
    }
    const std::expected<particles::ParticleFields, particles::ParticlesFailure> fields =
        particles::BuildFieldsToRead(inputs.particles_try, material, inputs.blocks);
    if (!fields.has_value()) {
      return std::unexpected(ToTransferFailure(fields.error()));
    }
    if (fields->run_on != run_on) {
      return std::unexpected(TransferFailure{.error = TransferError::kRunOnCallFailed});
    }
    all_fields[material] = *fields;
  }
  const std::expected<void, particles::ParticlesFailure> grouping_checked =
      particles::CheckGrouping(inputs.particles_try, inputs.grid, particles::GroupingSettings{});
  if (!grouping_checked.has_value()) {
    return std::unexpected(ToTransferFailure(grouping_checked.error()));
  }
  return all_fields;
}

// For this file only: the counted materials of the call, in ascending material index: the arrays of the particles and
// the buffer of the records.
struct CountedMaterials {
  std::vector<particles::ParticleFields> fields;
  std::vector<GridAtParticle*> grid_at_particle;
};

// For this file only: gathers the counted entries of `all_fields` and of the buffers, in ascending material index.
CountedMaterials GatherCountedMaterials(
    const GridToParticlesInputs& inputs,
    const std::vector<particles::ParticleFields>& all_fields,
    std::span<Buffer<GridAtParticle>> grid_at_particles
) {
  CountedMaterials counted;
  for (std::size_t material = 0; material < all_fields.size(); ++material) {
    if (inputs.material_is_counted[material] != 0) {
      counted.fields.push_back(all_fields[material]);
      counted.grid_at_particle.push_back(grid_at_particles[material].data());
    }
  }
  return counted;
}

// For this file only: the call of the per-item steps, on the processor of `inputs.grid`: the arrays are those of the
// grid, the snapshots and `cell_was_solved`; the particles and the records are given by `materials`.
GridToParticlesCall BuildStepsCall(
    const GridToParticlesInputs& inputs,
    RunOn run_on,
    const std::vector<CountedMaterialParticles>& materials,
    std::uint64_t item_count
) {
  return {
      .tables = inputs.grid.tables(run_on),
      .before_forces = ToGridSnapshotOnProcessor(inputs.before_forces),
      .after_pressure = ToGridSnapshotOnProcessor(inputs.after_pressure),
      .cell_was_solved = inputs.cell_was_solved == nullptr ? nullptr : inputs.cell_was_solved->data(),
      .sides_reaching = inputs.grid_from_particles.sides_reaching.data(),
      .materials = materials.data(),
      .material_count = static_cast<std::uint32_t>(materials.size()),
      .item_count = item_count,
  };
}

// For this file only: the two passes on the CPU, over the particles of the range in each material's grouped order.
// Pass 1 checks the values of each particle and reports the lowest id that fails; pass 2 gives each particle its record
// and counts its reason, and reports the failing particle with the lowest id. Each pass reports through the failure
// key, as the GPU does, so an id that fits no key is kInternalFault on both processors. A particle that fails is not
// written.
std::expected<GridToParticlesResult, TransferFailure> ApplyPassesOnCpu(const GridToParticlesCall& call) {
  FirstFailure first_check_failure;
  for (std::uint64_t item = 0; item < call.item_count; ++item) {
    const TransferFailure failure = CheckValuesAt(call, item);
    if (failure.error != TransferError::kNone) {
      ApplyFailureOffer(first_check_failure, kPassCheckInput, failure.particle_id, failure);
    }
  }
  if (first_check_failure.key != kNoFailureKey) {
    return std::unexpected(ToReportedFailure(first_check_failure));
  }
  GridToParticlesResult result = {.particle_count_by_reason = {}};
  FirstFailure first_record_failure;
  for (std::uint64_t item = 0; item < call.item_count; ++item) {
    GridOnlyReason reason = GridOnlyReason::kNone;
    const TransferFailure failure = ApplyGridAtParticleAt(call, item, &reason);
    if (failure.error != TransferError::kNone) {
      ApplyFailureOffer(first_record_failure, kPassGridAtParticle, failure.particle_id, failure);
      continue;
    }
    ++result.particle_count_by_reason[static_cast<std::size_t>(reason)];
  }
  if (first_record_failure.key != kNoFailureKey) {
    return std::unexpected(ToReportedFailure(first_record_failure));
  }
  return result;
}

// For this file only: the two passes on the CPU, with the range of each counted material read from its group_begin.
std::expected<GridToParticlesResult, TransferFailure>
ApplyStepsOnCpu(const GridToParticlesInputs& inputs, const CountedMaterials& counted) {
  std::vector<CountedMaterialParticles> materials;
  std::uint64_t item_count = 0;
  for (std::size_t index = 0; index < counted.fields.size(); ++index) {
    const particles::ParticleFields& fields = counted.fields[index];
    const std::uint64_t first_particle = fields.group_begin[0];
    const std::uint64_t end_particle = fields.group_begin[fields.cell_blocks.block_count];
    const CountedMaterialParticles material = BuildCountedMaterialParticles(
        fields,
        counted.grid_at_particle[index],
        first_particle,
        end_particle,
        item_count
    );
    materials.push_back(material);
    item_count += material.particle_count;
  }
  return ApplyPassesOnCpu(BuildStepsCall(inputs, RunOn::kCpu, materials, item_count));
}

#if defined(FLUIDITY_HAS_GPU)
// For this file only: the two passes on the GPU. The GPU half reads the ranges and copies them to the GPU.
std::expected<GridToParticlesResult, TransferFailure> ApplyStepsOnGpu(
    const GridToParticlesInputs& inputs,
    const CountedMaterials& counted,
    TransferBuffers& transfer_buffers
) {
  const GridToParticlesCall call = BuildStepsCall(inputs, RunOn::kGpu, {}, 0);
  const GridToParticlesGpuLists lists = {.fields = counted.fields, .grid_at_particle = counted.grid_at_particle};
  GridToParticlesGpuAnswer answer;
  const RunOnCallStatus status = GridToParticlesOnGpu(call, lists, transfer_buffers.status_record().data(), &answer);
  if (status != RunOnCallStatus::kDone) {
    return std::unexpected(ToTransferFailure(ToBufferError(status), 0));
  }
  if (answer.failure.error != TransferError::kNone) {
    return std::unexpected(answer.failure);
  }
  GridToParticlesResult result = {.particle_count_by_reason = answer.particle_count_by_reason};
  return result;
}
#endif

}  // namespace

std::expected<GridToParticlesResult, TransferFailure> GridToParticles(
    const GridToParticlesInputs& inputs,
    std::span<Buffer<GridAtParticle>> grid_at_particles,
    TransferBuffers& transfer_buffers  // NOLINT(misc-const-correctness): the GPU half writes its status record.
) {
  // Steps: 1 check the inputs  2 to 7 ComputeGridAtParticle for each particle  8 count the reasons
  const std::expected<RunOn, TransferFailure> run_on = CheckProcessors(inputs, grid_at_particles, transfer_buffers);
  if (!run_on.has_value()) {
    return std::unexpected(run_on.error());
  }

  // Step 1: check the inputs, in the order of the failures the header lists. The values of the particles are checked
  // by pass 1 below.
  const std::expected<MaterialSetKey, TransferFailure> set_key = CheckCallInputs(inputs, grid_at_particles);
  if (!set_key.has_value()) {
    return std::unexpected(set_key.error());
  }
  const std::expected<std::vector<particles::ParticleFields>, TransferFailure> all_fields =
      ReadCountedParticles(inputs, *run_on);
  if (!all_fields.has_value()) {
    return std::unexpected(all_fields.error());
  }
  const CountedMaterials counted = GatherCountedMaterials(inputs, *all_fields, grid_at_particles);

  // Steps 2 to 7: each particle, in its material's grouped order. A particle that fails is not written; the failure
  // with the lowest id is kept, so the report does not depend on the grouped order.
  if (*run_on == RunOn::kGpu) {
#if defined(FLUIDITY_HAS_GPU)
    return ApplyStepsOnGpu(inputs, counted, transfer_buffers);
#else
    // Without GPU code CheckCanRunOn never accepts the GPU, so no caller reaches this.
    return std::unexpected(TransferFailure{.error = TransferError::kRunOnCallFailed});
#endif
  }
  return ApplyStepsOnCpu(inputs, counted);
}

}  // namespace fluidity::transfer
