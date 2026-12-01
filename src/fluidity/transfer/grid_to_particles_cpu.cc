#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/check_can_run_on.h"
#include "fluidity/base/run_on.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/particles/group_particles_by_block.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particles_error.h"
#include "fluidity/particles/particles_try.h"
#include "fluidity/transfer/failure_mapping.h"
#include "fluidity/transfer/grid_at_particle.h"
#include "fluidity/transfer/grid_snapshot.h"
#include "fluidity/transfer/grid_to_particles.h"
#include "fluidity/transfer/material_set.h"
#include "fluidity/transfer/on_processor_views.h"
#include "fluidity/transfer/particle_input_check.h"
#include "fluidity/transfer/transfer_arrays.h"
#include "fluidity/transfer/transfer_buffers.h"
#include "fluidity/transfer/transfer_error.h"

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

// For this file only: checks that every array of the call is on the CPU, and that the CPU can run.
std::expected<void, TransferFailure> CheckProcessors(
    const GridToParticlesInputs& inputs,
    std::span<Buffer<GridAtParticle>> grid_at_particles,
    const TransferBuffers& transfer_buffers
) {
  // The GPU half of this stage is not written yet: every array must be on the CPU.
  const std::array<RunOn, 4> array_processors = {
      inputs.grid.run_on(),
      transfer_buffers.run_on(),
      inputs.before_forces.velocity.run_on(),
      inputs.after_pressure.velocity.run_on(),
  };
  for (const RunOn array_processor : array_processors) {
    if (array_processor != RunOn::kCpu) {
      return std::unexpected(TransferFailure{.error = TransferError::kRunOnCallFailed});
    }
  }
  for (const Buffer<GridAtParticle>& buffer : grid_at_particles) {
    if (buffer.size() != 0 && buffer.run_on() != RunOn::kCpu) {
      return std::unexpected(TransferFailure{.error = TransferError::kRunOnCallFailed});
    }
  }
  if (!CheckCanRunOn(RunOn::kCpu).has_value()) {
    return std::unexpected(TransferFailure{.error = TransferError::kRunOnCallFailed});
  }
  return {};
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
  const bool is_try_valid = before_forces.step_try != 0 && before_forces.step_try == after_pressure.step_try;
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
  const bool is_solved_read = inputs.cell_was_solved != nullptr;
  if (is_solved_read && after_pressure.filled_from_solved.max_cell_blocks() == 0) {
    return std::unexpected(BuildBadInput(-1.0));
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
// range, checks the grouping, then checks the values of the counted particles of the range and reports the lowest id
// that fails. Returns the arrays of every material; an entry of an uncounted material is empty.
std::expected<std::vector<particles::ParticleFields>, TransferFailure> ReadCountedParticles(
    const GridToParticlesInputs& inputs
) {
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
    if (fields->run_on != RunOn::kCpu) {
      return std::unexpected(TransferFailure{.error = TransferError::kRunOnCallFailed});
    }
    all_fields[material] = *fields;
  }
  const std::expected<void, particles::ParticlesFailure> grouping_checked =
      particles::CheckGrouping(inputs.particles_try, inputs.grid, particles::GroupingSettings{});
  if (!grouping_checked.has_value()) {
    return std::unexpected(ToTransferFailure(grouping_checked.error()));
  }
  TransferFailure first_failure;
  for (std::size_t material = 0; material < material_count; ++material) {
    if (inputs.material_is_counted[material] == 0) {
      continue;
    }
    const particles::ParticleFields& fields = all_fields[material];
    TransferFailure failure;
    CheckParticleInput(fields, fields.group_begin[0], fields.group_begin[fields.cell_blocks.block_count], &failure);
    const bool is_lower = failure.error != TransferError::kNone
        && (first_failure.error == TransferError::kNone || failure.particle_id < first_failure.particle_id);
    if (is_lower) {
      first_failure = failure;
    }
  }
  if (first_failure.error != TransferError::kNone) {
    return std::unexpected(first_failure);
  }
  return all_fields;
}

// For this file only: keeps `candidate` in `first_failure` when its particle has a lower id, so the report does not
// depend on the grouped order.
void ApplyLowestIdFailure(TransferFailure& first_failure, const TransferFailure& candidate) {
  if (first_failure.error == TransferError::kNone || candidate.particle_id < first_failure.particle_id) {
    first_failure = candidate;
  }
}

}  // namespace

std::expected<GridToParticlesResult, TransferFailure> GridToParticles(
    const GridToParticlesInputs& inputs,
    std::span<Buffer<GridAtParticle>> grid_at_particles,
    TransferBuffers& transfer_buffers  // NOLINT(misc-const-correctness): non-const as in the other stages.
) {
  // Steps: 1 check the inputs  2 to 7 ComputeGridAtParticle for each particle  8 count the reasons
  const std::expected<void, TransferFailure> processors_checked =
      CheckProcessors(inputs, grid_at_particles, transfer_buffers);
  if (!processors_checked.has_value()) {
    return std::unexpected(processors_checked.error());
  }

  // Step 1: check the inputs, in the order of the failures the header lists.
  const std::expected<MaterialSetKey, TransferFailure> set_key = CheckCallInputs(inputs, grid_at_particles);
  if (!set_key.has_value()) {
    return std::unexpected(set_key.error());
  }
  const std::expected<std::vector<particles::ParticleFields>, TransferFailure> all_fields =
      ReadCountedParticles(inputs);
  if (!all_fields.has_value()) {
    return std::unexpected(all_fields.error());
  }

  // Steps 2 to 7: each particle, in its material's grouped order. A particle that fails is not written; the failure
  // with the lowest id is kept, so the report does not depend on the grouped order.
  const grid::GridTables tables = inputs.grid.tables(RunOn::kCpu);
  const GridSnapshotOnProcessor before_arrays = ToGridSnapshotOnProcessor(inputs.before_forces);
  const GridSnapshotOnProcessor after_arrays = ToGridSnapshotOnProcessor(inputs.after_pressure);
  const std::uint8_t* const solved_flags = inputs.cell_was_solved == nullptr ? nullptr : inputs.cell_was_solved->data();
  GridToParticlesResult result = {.particle_count_by_reason = {}};
  TransferFailure first_failure;
  for (std::size_t material = 0; material < all_fields->size(); ++material) {
    if (inputs.material_is_counted[material] == 0) {
      continue;
    }
    const particles::ParticleFields& fields = (*all_fields)[material];
    GridAtParticle* const written = grid_at_particles[material].data();
    const std::uint64_t range_end = fields.group_begin[fields.cell_blocks.block_count];
    for (std::uint64_t particle = fields.group_begin[0]; particle < range_end; ++particle) {
      const contact::PlateSide particle_side =
          fields.plate_side == nullptr ? contact::PlateSide{} : fields.plate_side[particle];
      TransferError error = TransferError::kNone;
      grid::FacePlaceIndex failing_face = {.value = grid::kNoIndex};
      const GridAtParticle grid_at_particle = ComputeGridAtParticle(
          tables,
          before_arrays,
          after_arrays,
          solved_flags,
          fields.position[particle],
          particle_side,
          fields.velocity.for_next_step[particle],
          fields.flags[particle],
          &error,
          &failing_face
      );
      if (error != TransferError::kNone) {
        TransferFailure failure = {.error = error, .particle_id = fields.id[particle], .face = failing_face};
        if (failing_face.value != grid::kNoIndex) {
          failure.axis = grid::ToAxis(failing_face);
        }
        ApplyLowestIdFailure(first_failure, failure);
        continue;
      }
      written[particle] = grid_at_particle;
      ++result.particle_count_by_reason[static_cast<std::size_t>(grid_at_particle.grid_only_reason)];
    }
  }
  if (first_failure.error != TransferError::kNone) {
    return std::unexpected(first_failure);
  }
  return result;
}

}  // namespace fluidity::transfer
