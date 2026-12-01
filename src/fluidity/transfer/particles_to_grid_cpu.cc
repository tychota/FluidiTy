#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <vector>

#include "fluidity/base/axis.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/scalar_math.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/find_cell_at.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/nearby_face_weights.h"
#include "fluidity/particles/group_particles_by_block.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particles_error.h"
#include "fluidity/particles/particles_try.h"
#include "fluidity/transfer/face_sums.h"
#include "fluidity/transfer/face_value_types.h"
#include "fluidity/transfer/failure_mapping.h"
#include "fluidity/transfer/grid_from_particles.h"
#include "fluidity/transfer/material_set.h"
#include "fluidity/transfer/on_processor_views.h"
#include "fluidity/transfer/particle_input_check.h"
#include "fluidity/transfer/particles_to_grid.h"
#include "fluidity/transfer/same_side_weights.h"
#include "fluidity/transfer/transfer_arrays.h"
#include "fluidity/transfer/transfer_buffers.h"
#include "fluidity/transfer/transfer_error.h"
#include "fluidity/transfer/transfer_settings.h"

namespace fluidity::transfer {
namespace {

// The counted materials and the arrays of their particles, as step 1 found them. `fields` has one entry for each
// material of the try; an entry of a material that is not counted is empty and never read.
struct CountedParticles {
  std::vector<particles::ParticleFields> fields;
  std::vector<std::uint32_t> counted_material_index;  // Ascending.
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

// For this file only: step 1 from the arrays of the particles on: reads the arrays of each counted material, checks
// the grouping, then checks the values of the counted particles and reports the failing one with the lowest id over all
// counted materials.
std::expected<CountedParticles, TransferFailure> ReadCountedParticles(const ParticlesToGridInputs& inputs) {
  const std::size_t material_count = inputs.particles_try.material_count();
  CountedParticles counted;
  counted.fields.resize(material_count);
  for (std::size_t material = 0; material < material_count; ++material) {
    if (inputs.material_is_counted[material] == 0) {
      continue;
    }
    const std::expected<particles::ParticleFields, particles::ParticlesFailure> fields =
        particles::BuildFieldsToRead(inputs.particles_try, material, inputs.grid.all_blocks());
    if (!fields.has_value()) {
      return std::unexpected(ToTransferFailure(fields.error()));
    }
    counted.fields[material] = *fields;
    counted.counted_material_index.push_back(static_cast<std::uint32_t>(material));
  }
  const std::expected<void, particles::ParticlesFailure> grouping_checked =
      particles::CheckGrouping(inputs.particles_try, inputs.grid, particles::GroupingSettings{});
  if (!grouping_checked.has_value()) {
    return std::unexpected(ToTransferFailure(grouping_checked.error()));
  }
  bool has_bad_particle = false;
  TransferFailure lowest_failure;
  for (const std::uint32_t material : counted.counted_material_index) {
    const particles::ParticleFields& fields = counted.fields[material];
    TransferFailure failure;
    if (CheckParticleInput(fields, 0, fields.particle_count, &failure) == TransferError::kNone) {
      continue;
    }
    if (!has_bad_particle || failure.particle_id < lowest_failure.particle_id) {
      has_bad_particle = true;
      lowest_failure = failure;
    }
  }
  if (has_bad_particle) {
    return std::unexpected(lowest_failure);
  }
  return counted;
}

// For this file only: true when the cell that holds `position` is in a block of `inputs.blocks`, or when no cell holds
// it (a position of no block is not a border particle).
bool ComputeIsCellInRange(const ParticlesToGridInputs& inputs, const grid::GridTables& tables, Vec3 position) {
  const grid::CellPlaceIndex cell = grid::FindCellAt(tables, position);
  if (cell.value == grid::kNoIndex) {
    return true;
  }
  const std::uint32_t cell_block = grid::ToCellBlockIndex(cell).value;
  const bool is_at_or_after_first = cell_block >= inputs.blocks.first_block;
  return is_at_or_after_first && cell_block - inputs.blocks.first_block < inputs.blocks.block_count;
}

// For this file only: step 2. For each counted particle and each axis, the sums of its same-side weights, written to
// the buffers of `transfer_buffers` at (offset of the material + index of the particle) x 3 + axis; and the offset of
// every material. Reports the failing particle with the lowest id over the counted particles whose cell is in a block
// of `inputs.blocks`. A loaded particle of a border block that fails is not reported here. A particle of the first
// touching layer has the whole grid's sums, so the batch whose range holds it reports it. A particle further out may
// have wrong sums, because the piece lacks faces it reads, and no face of the range reads them.
std::expected<void, TransferFailure> ComputeAllParticleSums(
    const ParticlesToGridInputs& inputs,
    const CountedParticles& counted,
    const grid::GridTables& tables,
    TransferBuffers& transfer_buffers
) {
  const SolidsAtFacesOnProcessor solids = ToSolidsAtFacesOnProcessor(inputs.solids_at_start);
  grid::NearbyFaceSums* const particle_sums = transfer_buffers.nearby_face_sums().data();
  std::uint64_t* const material_offset = transfer_buffers.particle_offset_by_material().data();
  bool has_failure = false;
  TransferFailure lowest_failure;
  std::uint64_t particle_offset = 0;
  for (std::size_t material = 0; material < counted.fields.size(); ++material) {
    material_offset[material] = particle_offset;
    if (inputs.material_is_counted[material] == 0) {
      continue;
    }
    const particles::ParticleFields& fields = counted.fields[material];
    for (std::size_t particle = 0; particle < fields.particle_count; ++particle) {
      const contact::PlateSide particle_side =
          fields.plate_side == nullptr ? contact::PlateSide{} : fields.plate_side[particle];
      TransferError error = TransferError::kNone;
      Axis failing_axis = Axis::kX;
      const ParticleSums sums =
          ComputeParticleSums(tables, fields.position[particle], particle_side, solids, &error, &failing_axis);
      const std::uint64_t first_sums_index = (particle_offset + particle) * kNearbyFaceSumsPerParticle;
      for (std::size_t axis = 0; axis < kNearbyFaceSumsPerParticle; ++axis) {
        particle_sums[first_sums_index + axis] = sums.axis[axis];
      }
      const std::uint64_t particle_id = fields.id[particle];
      const bool is_lowest_failure = !has_failure || particle_id < lowest_failure.particle_id;
      const bool is_reported_failure = error != TransferError::kNone && is_lowest_failure
          && ComputeIsCellInRange(inputs, tables, fields.position[particle]);
      if (is_reported_failure) {
        has_failure = true;
        lowest_failure = {.error = error, .particle_id = particle_id, .axis = failing_axis};
      }
    }
    particle_offset += fields.particle_count;
  }
  if (has_failure) {
    return std::unexpected(lowest_failure);
  }
  return {};
}

// For this file only: the CPU pointers of the arrays a face is written to.
struct FaceArrays {
  double* mass;
  double* momentum;
  double* force;
  double* weight_sum;
  double* velocity;
  FaceValueKind* value_kind;
  SidesAtFace* sides_reaching;
};

// For this file only: steps 3 and 4. Gives each face piece of the range its sums, in ascending face place index.
// Returns the counts of the faces by kind, or the failure of the lowest face.
std::expected<ParticlesToGridResult, TransferFailure> ComputeAllFaceSums(
    const ParticlesToGridInputs& inputs,
    const TransferSettings& settings,
    const CountedParticles& counted,
    const grid::GridTables& tables,
    const TransferBuffers& transfer_buffers,
    const FaceArrays& face_arrays
) {
  const FaceSumsInputs face_sums_inputs = {
      .fields = counted.fields.data(),
      .counted_count = static_cast<std::uint32_t>(counted.counted_material_index.size()),
      .counted_material_index = counted.counted_material_index.data(),
      .particle_sums = transfer_buffers.nearby_face_sums().data(),
      .material_offset = transfer_buffers.particle_offset_by_material().data(),
      .solids = ToSolidsAtFacesOnProcessor(inputs.solids_at_start),
      .internal_force_per_area = inputs.internal_force_per_area.data(),
      .min_weight_sum_at_face = settings.min_weight_sum_at_face,
  };
  ParticlesToGridResult result = {.face_count_from_particles = 0, .face_count_too_few_particles = 0};
  const auto places_per_block = static_cast<std::uint64_t>(grid::kFacePlacesPerBlock);
  const std::uint64_t first_place = std::uint64_t{inputs.blocks.first_block} * places_per_block;
  const std::uint64_t end_place = first_place + std::uint64_t{inputs.blocks.block_count} * places_per_block;
  for (std::uint64_t place = first_place; place < end_place; ++place) {
    if (tables.face_piece_kinds[place] == grid::FacePieceKind::kNotAPiece) {
      continue;
    }
    const grid::FacePlaceIndex face = {.value = static_cast<std::uint32_t>(place)};
    TransferFailure failure;
    const FaceSums face_sums = ComputeFaceSums(tables, face, face_sums_inputs, &failure);
    if (failure.error != TransferError::kNone) {
      return std::unexpected(failure);
    }
    face_arrays.mass[place] = face_sums.mass;
    face_arrays.momentum[place] = face_sums.momentum;
    face_arrays.force[place] = face_sums.force;
    face_arrays.weight_sum[place] = face_sums.weight_sum;
    face_arrays.velocity[place] = face_sums.velocity;
    face_arrays.value_kind[place] = face_sums.kind;
    face_arrays.sides_reaching[place] = face_sums.sides_reaching;
    result.face_count_from_particles += face_sums.kind == FaceValueKind::kFromParticles ? 1 : 0;
    result.face_count_too_few_particles += face_sums.kind == FaceValueKind::kTooFewParticles ? 1 : 0;
  }
  return result;
}

}  // namespace

std::expected<ParticlesToGridResult, TransferFailure> ParticlesToGrid(
    const ParticlesToGridInputs& inputs,
    const TransferSettings& settings,
    GridFromParticles& grid_from_particles,
    TransferBuffers& transfer_buffers
) {
  // A failed call leaves the output invalid, so a later stage reports kWrongStageOrder.
  grid_from_particles.step_try = 0;
  if (inputs.grid.run_on() != RunOn::kCpu || transfer_buffers.run_on() != RunOn::kCpu) {
    return std::unexpected(TransferFailure{.error = TransferError::kRunOnCallFailed});
  }

  // Step 1: check the inputs, in the order of the failures the header lists.
  const std::expected<MaterialSetKey, TransferFailure> set_key =
      CheckCallInputs(inputs, settings, grid_from_particles, transfer_buffers);
  if (!set_key.has_value()) {
    return std::unexpected(set_key.error());
  }
  const std::expected<CountedParticles, TransferFailure> counted = ReadCountedParticles(inputs);
  if (!counted.has_value()) {
    return std::unexpected(counted.error());
  }
  const grid::GridTables tables = inputs.grid.tables(RunOn::kCpu);

  // Step 2: the sums of each counted particle.
  const std::expected<void, TransferFailure> sums_computed =
      ComputeAllParticleSums(inputs, *counted, tables, transfer_buffers);
  if (!sums_computed.has_value()) {
    return std::unexpected(sums_computed.error());
  }

  // Steps 3 and 4: the sums, the velocity and the kind of each face of the range.
  const FaceArrays face_arrays = {
      .mass = grid_from_particles.mass.data(),
      .momentum = grid_from_particles.momentum.data(),
      .force = grid_from_particles.force.data(),
      .weight_sum = grid_from_particles.weight_sum.data(),
      .velocity = grid_from_particles.velocity.data(),
      .value_kind = grid_from_particles.value_kind.data(),
      .sides_reaching = grid_from_particles.sides_reaching.data(),
  };
  const std::expected<ParticlesToGridResult, TransferFailure> result =
      ComputeAllFaceSums(inputs, settings, *counted, tables, transfer_buffers, face_arrays);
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
