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
#include "fluidity/transfer/cells_from_particles.h"
#include "fluidity/transfer/cells_from_particles_steps.h"
#include "fluidity/transfer/failure_mapping.h"
#include "fluidity/transfer/material_set.h"
#include "fluidity/transfer/particles_to_grid_steps.h"
#include "fluidity/transfer/transfer_buffers.h"
#include "fluidity/transfer/transfer_error.h"
#include "fluidity/transfer/transfer_status_record.h"

#if defined(FLUIDITY_HAS_GPU)
#include "fluidity/base/run_on_call.h"
#include "fluidity/transfer/cells_from_particles_gpu.h"
#endif

namespace fluidity::transfer {
namespace {

// The counted materials and the arrays of their particles, as step 1 found them. `fields` has one entry for each
// material of the try; an entry of a material that is not counted is empty and never read.
struct CountedParticles {
  std::vector<particles::ParticleFields> fields;
  std::vector<std::uint32_t> counted_material_index;  // Ascending.
  // One entry for each material of the try: the counted index of the material's first particle of the range, that is,
  // the range's particles of the counted materials before it. A material that is not counted holds the offset of the
  // next counted one.
  std::vector<std::uint64_t> material_offset;
  std::uint64_t range_particle_count = 0;  // The particles of all counted materials that stand in the range.
};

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

// For this file only: checks the numbers of the call that are not arrays: step_try, the range, the ingredient count and
// the list of first ingredients.
std::expected<void, TransferFailure>
CheckCallNumbers(const CellsFromParticlesInputs& inputs, const CellsFromParticles& cells_from_particles) {
  if (inputs.step_try == 0) {
    return std::unexpected(BuildBadInput(0));
  }
  const std::uint64_t range_end = std::uint64_t{inputs.blocks.first_block} + inputs.blocks.block_count;
  if (range_end > inputs.grid.counts().cell_blocks) {
    return std::unexpected(BuildBadInput(static_cast<double>(range_end)));
  }
  if (cells_from_particles.ingredient_count == 0) {
    return std::unexpected(BuildBadInput(0));
  }
  if (inputs.first_ingredient_of_material.size() != inputs.particles_try.material_count()) {
    return std::unexpected(BuildBadInput(static_cast<double>(inputs.first_ingredient_of_material.size())));
  }
  return {};
}

// For this file only: checks the grid version of every output array and the size of ingredient_volume, in the order the
// arrays are declared.
std::expected<void, TransferFailure>
CheckArrays(const CellsFromParticlesInputs& inputs, const CellsFromParticles& cells_from_particles) {
  const std::array<std::expected<void, TransferFailure>, 3> checks = {
      CheckBoundToGrid(inputs.grid, cells_from_particles.mass),
      CheckBoundToGrid(inputs.grid, cells_from_particles.rest_volume),
      CheckBoundToGrid(inputs.grid, cells_from_particles.current_volume),
  };
  for (const std::expected<void, TransferFailure>& check : checks) {
    if (!check.has_value()) {
      return check;
    }
  }
  const std::uint64_t volume_count = std::uint64_t{inputs.grid.counts().cell_blocks}
      * static_cast<std::uint64_t>(grid::kCellPlacesPerBlock) * cells_from_particles.ingredient_count;
  if (cells_from_particles.ingredient_volume.size() < volume_count) {
    return std::unexpected(BuildBadInput(static_cast<double>(cells_from_particles.ingredient_volume.size())));
  }
  return {};
}

// For this file only: step 1 up to the arrays of the particles. Checks the mask, the numbers, the sizes against the
// buffers and the versions of the arrays. Returns the set's key.
std::expected<MaterialSetKey, TransferFailure> CheckCallInputs(
    const CellsFromParticlesInputs& inputs,
    const CellsFromParticles& cells_from_particles,
    const TransferBuffers& transfer_buffers
) {
  const std::size_t material_count = inputs.particles_try.material_count();
  const std::expected<MaterialSetKey, TransferFailure> set_key =
      ToMaterialSetKey(inputs.material_is_counted, material_count);
  if (!set_key.has_value()) {
    return set_key;
  }
  const std::expected<void, TransferFailure> numbers_checked = CheckCallNumbers(inputs, cells_from_particles);
  if (!numbers_checked.has_value()) {
    return std::unexpected(numbers_checked.error());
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
  const std::expected<void, TransferFailure> arrays_checked = CheckArrays(inputs, cells_from_particles);
  if (!arrays_checked.has_value()) {
    return std::unexpected(arrays_checked.error());
  }
  return *set_key;
}

// For this file only: checks that every array of the call is on the processor of the grid, and that the processor can
// run. Returns the processor.
std::expected<RunOn, TransferFailure> CheckProcessors(
    const CellsFromParticlesInputs& inputs,
    const CellsFromParticles& cells_from_particles,
    const TransferBuffers& transfer_buffers
) {
  const RunOn run_on = inputs.grid.run_on();
  const std::array<RunOn, 5> array_processors = {
      transfer_buffers.run_on(),
      cells_from_particles.mass.run_on(),
      cells_from_particles.rest_volume.run_on(),
      cells_from_particles.current_volume.run_on(),
      cells_from_particles.ingredient_volume.run_on(),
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
// processor `run_on`, checks that its ingredients fit below the scene's ingredient count, checks the grouping, and
// numbers the counted particles of the range: the offset of every material. The values of the particles are checked
// later, by the pass 1 of the processor.
std::expected<CountedParticles, TransferFailure> ReadCountedParticles(
    const CellsFromParticlesInputs& inputs,
    const CellsFromParticles& cells_from_particles,
    RunOn run_on
) {
  const std::size_t material_count = inputs.particles_try.material_count();
  CountedParticles counted;
  counted.fields.resize(material_count);
  counted.material_offset.resize(material_count);
  for (std::size_t material = 0; material < material_count; ++material) {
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
    const std::uint64_t ingredient_end =
        std::uint64_t{inputs.first_ingredient_of_material[material]} + fields->ingredient_count;
    if (ingredient_end > cells_from_particles.ingredient_count) {
      return std::unexpected(BuildBadInput(static_cast<double>(material)));
    }
    counted.fields[material] = *fields;
    counted.counted_material_index.push_back(static_cast<std::uint32_t>(material));
  }
  const std::expected<void, particles::ParticlesFailure> grouping_checked =
      particles::CheckGrouping(inputs.particles_try, inputs.grid, particles::GroupingSettings{});
  if (!grouping_checked.has_value()) {
    return std::unexpected(ToTransferFailure(grouping_checked.error()));
  }
  // The grouping is valid now, so group_begin says where the range's particles are.
  for (std::size_t material = 0; material < material_count; ++material) {
    counted.material_offset[material] = counted.range_particle_count;
    if (inputs.material_is_counted[material] == 0) {
      continue;
    }
    const RangeParticles range = FindRangeParticles(counted.fields[material], inputs.blocks);
    counted.range_particle_count += range.end - range.begin;
  }
  return counted;
}

// For this file only: the call of the per-item steps, on the processor of `inputs.grid`: the arrays are those of the
// grid, the buffers and the particles, and the lists are the CPU's own (the GPU half copies them).
CellsFromParticlesCall BuildStepsCall(
    const CellsFromParticlesInputs& inputs,
    const CountedParticles& counted,
    CellsFromParticles& cells_from_particles,
    TransferBuffers& transfer_buffers
) {
  return {
      .tables = inputs.grid.tables(inputs.grid.run_on()),
      .blocks = inputs.blocks,
      .fields = counted.fields.data(),
      .counted_count = static_cast<std::uint32_t>(counted.counted_material_index.size()),
      .counted_material_index = counted.counted_material_index.data(),
      .material_offset = transfer_buffers.particle_offset_by_material().data(),
      .first_ingredient_of_material = inputs.first_ingredient_of_material.data(),
      .ingredient_count = cells_from_particles.ingredient_count,
      .range_particle_count = counted.range_particle_count,
      .outputs = {
          .mass = cells_from_particles.mass.data(),
          .rest_volume = cells_from_particles.rest_volume.data(),
          .current_volume = cells_from_particles.current_volume.data(),
          .ingredient_volume = cells_from_particles.ingredient_volume.data(),
      },
  };
}

// For this file only: pass 1 on the CPU. Checks the values of each counted particle of the range and reports the lowest
// id that fails, through the failure key as the GPU does, so an id that fits no key is kInternalFault on both
// processors.
std::expected<void, TransferFailure> ApplyCheckPassOnCpu(const CellsFromParticlesCall& call) {
  FirstFailure first_check_failure;
  for (std::uint64_t counted_index = 0; counted_index < call.range_particle_count; ++counted_index) {
    const TransferFailure failure = CheckRangeParticleAt(call, counted_index);
    if (failure.error != TransferError::kNone) {
      ApplyFailureOffer(first_check_failure, kPassCheckInput, failure.particle_id, failure);
    }
  }
  if (first_check_failure.key != kNoFailureKey) {
    return std::unexpected(ToReportedFailure(first_check_failure));
  }
  return {};
}

// For this file only: pass 2 on the CPU. Gives each cell place of the range its amounts, in ascending cell place
// index, and reports the failure of the lowest particle id, through the failure key as the GPU does.
std::expected<void, TransferFailure> ApplyCellPassOnCpu(const CellsFromParticlesCall& call) {
  FirstFailure first_cell_failure;
  const std::uint64_t place_count =
      std::uint64_t{call.blocks.block_count} * static_cast<std::uint64_t>(grid::kCellPlacesPerBlock);
  for (std::uint64_t cell_in_range = 0; cell_in_range < place_count; ++cell_in_range) {
    const TransferFailure failure = ApplyCellSumsAt(call, cell_in_range);
    if (failure.error != TransferError::kNone) {
      ApplyFailureOffer(first_cell_failure, kPassCellSums, failure.particle_id, failure);
    }
  }
  if (first_cell_failure.key != kNoFailureKey) {
    return std::unexpected(ToReportedFailure(first_cell_failure));
  }
  return {};
}

#if defined(FLUIDITY_HAS_GPU)
// For this file only: the two passes on the GPU. The call's lists are copied by the GPU half.
std::expected<void, TransferFailure> ApplyPassesOnGpu(
    const std::span<const std::uint32_t> first_ingredient_of_material,
    const CountedParticles& counted,
    const CellsFromParticlesCall& call,
    TransferBuffers& transfer_buffers
) {
  const CellsFromParticlesGpuLists lists = {
      .fields = counted.fields,
      .counted_material_index = counted.counted_material_index,
      .first_ingredient_of_material = first_ingredient_of_material,
  };
  TransferFailure failure;
  const RunOnCallStatus status =
      CellsFromParticlesOnGpu(call, lists, transfer_buffers.status_record().data(), &failure);
  if (status != RunOnCallStatus::kDone) {
    return std::unexpected(ToTransferFailure(ToBufferError(status), 0));
  }
  if (failure.error != TransferError::kNone) {
    return std::unexpected(failure);
  }
  return {};
}
#endif

}  // namespace

std::expected<void, TransferFailure> ComputeCellsFromParticles(
    const CellsFromParticlesInputs& inputs,
    CellsFromParticles& cells_from_particles,
    TransferBuffers& transfer_buffers
) {
  // A failed call leaves the output invalid, so a later stage reports it.
  cells_from_particles.step_try = 0;
  const std::expected<RunOn, TransferFailure> run_on = CheckProcessors(inputs, cells_from_particles, transfer_buffers);
  if (!run_on.has_value()) {
    return std::unexpected(run_on.error());
  }

  // Step 1: check the inputs, in the order of the failures the header lists. The values of the particles are checked
  // by the first pass of the processor.
  const std::expected<MaterialSetKey, TransferFailure> set_key =
      CheckCallInputs(inputs, cells_from_particles, transfer_buffers);
  if (!set_key.has_value()) {
    return std::unexpected(set_key.error());
  }
  const std::expected<CountedParticles, TransferFailure> counted =
      ReadCountedParticles(inputs, cells_from_particles, *run_on);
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
  const CellsFromParticlesCall call = BuildStepsCall(inputs, *counted, cells_from_particles, transfer_buffers);

  // Steps 2 and 3 on the processor: the check of the values, the amounts of each cell of the range.
  std::expected<void, TransferFailure> passed;
  if (*run_on == RunOn::kGpu) {
#if defined(FLUIDITY_HAS_GPU)
    passed = ApplyPassesOnGpu(inputs.first_ingredient_of_material, *counted, call, transfer_buffers);
#else
    // Without GPU code CheckCanRunOn never accepts the GPU, so no caller reaches this.
    return std::unexpected(TransferFailure{.error = TransferError::kRunOnCallFailed});
#endif
  } else {
    passed = ApplyCheckPassOnCpu(call);
    if (passed.has_value()) {
      passed = ApplyCellPassOnCpu(call);
    }
  }
  if (!passed.has_value()) {
    return passed;
  }

  // The output becomes valid only now: its key, its version and its try make it valid.
  cells_from_particles.material_set = *set_key;
  cells_from_particles.grid_version = inputs.grid.version();
  cells_from_particles.step_try = inputs.step_try;
  return {};
}

}  // namespace fluidity::transfer
