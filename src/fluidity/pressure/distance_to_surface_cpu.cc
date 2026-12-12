#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/check_can_run_on.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/scalar_math.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/particles/group_particles_by_block.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particles_error.h"
#include "fluidity/particles/particles_try.h"
#include "fluidity/pressure/distance_to_surface_steps.h"
#include "fluidity/pressure/failure_mapping.h"
#include "fluidity/pressure/liquid_surface.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/smoothed_distance_math.h"
#include "fluidity/pressure/surface_tension.h"

#if defined(FLUIDITY_HAS_GPU)
#include "fluidity/base/run_on_call.h"
#include "fluidity/base/stable_order.h"
#include "fluidity/pressure/distance_to_surface_gpu.h"
#include "fluidity/pressure/pressure_status_record.h"
#endif

namespace fluidity::pressure {
namespace {

// For this file only: a failure of a kind without a place, with the number that caused it as magnitude.
std::unexpected<PressureFailure> BuildFailure(PressureError error, double magnitude = 0) {
  return std::unexpected(PressureFailure{.error = error, .magnitude = magnitude});
}

// For this file only: the failure of a failing item, as ToDistanceItemFailure gives it: a corner place has no field of
// its own in PressureFailure, so pass 1 reports it as magnitude; passes 2 and 3 report the cell place as cell_index.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: a pass number and a place index; the names say which is which, and both are integers by design.
std::unexpected<PressureFailure> BuildItemFailure(PressureError error, std::uint32_t pass, std::uint64_t place) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  return std::unexpected(ToDistanceItemFailure(error, pass, place));
}

// For this file only: step 1. Checks the mask: one entry for each material, each 0 or 1. Returns the counted materials.
std::expected<std::uint32_t, PressureFailure>
CheckMask(std::span<const std::uint8_t> material_is_counted, std::size_t material_count) {
  if (material_is_counted.size() != material_count) {
    return BuildFailure(PressureError::kBadInput, static_cast<double>(material_is_counted.size()));
  }
  std::uint32_t counted_count = 0;
  for (std::size_t material = 0; material < material_count; ++material) {
    if (material_is_counted[material] > 1) {
      return BuildFailure(PressureError::kBadInput, static_cast<double>(material));
    }
    counted_count += material_is_counted[material];
  }
  return counted_count;
}

// For this file only: step 2. Checks the material index. For a material index it must be a counted material, and the
// buffers must hold one one-material field and one buffer of curvature records for each counted material. Returns the
// rank of the material among the counted ones, which numbers its one-material buffers; 0 for kAllLiquidMaterials,
// which has none.
std::expected<std::uint32_t, PressureFailure>
CheckMaterialIndex(const SurfaceDistanceInputs& inputs, std::uint32_t counted_count, const PressureArrays& arrays) {
  if (inputs.material_index == kAllLiquidMaterials) {
    return 0U;
  }
  const bool is_counted = inputs.material_index < inputs.material_is_counted.size()
      && inputs.material_is_counted[inputs.material_index] == 1;
  if (!is_counted) {
    return BuildFailure(PressureError::kBadInput, static_cast<double>(inputs.material_index));
  }
  const std::size_t distance_field_count =
      std::min(arrays.one_material_corner_distances.size(), arrays.one_material_centre_distances.size());
  const std::size_t record_field_count =
      std::min(arrays.one_material_curvature_point_distances.size(), arrays.one_material_cell_liquid_moments.size());
  const std::size_t one_material_field_count = std::min(distance_field_count, record_field_count);
  if (counted_count > one_material_field_count) {
    return BuildFailure(PressureError::kBadInput, static_cast<double>(counted_count));
  }
  std::uint32_t rank = 0;
  for (std::uint32_t material = 0; material < inputs.material_index; ++material) {
    rank += inputs.material_is_counted[material];
  }
  return rank;
}

// For this file only: step 3. Checks the range, the radius and the surface tension.
std::expected<void, PressureFailure> CheckRangeAndNumbers(const SurfaceDistanceInputs& inputs) {
  const std::uint32_t block_count = inputs.grid->counts().cell_blocks;
  const std::uint64_t range_end = std::uint64_t{inputs.blocks.first_block} + inputs.blocks.block_count;
  if (range_end > block_count) {
    return BuildFailure(PressureError::kBadInput, static_cast<double>(range_end));
  }
  if (inputs.blocks.block_count == 0 && block_count > 0) {
    return BuildFailure(PressureError::kBadInput);
  }
  const bool is_radius_valid =
      math::IsFinite(inputs.particle_radius_in_cell_widths) && inputs.particle_radius_in_cell_widths > 0;
  if (!is_radius_valid) {
    return BuildFailure(PressureError::kBadInput, inputs.particle_radius_in_cell_widths);
  }
  const bool is_tension_valid = math::IsFinite(inputs.surface_tension_max) && inputs.surface_tension_max >= 0;
  if (!is_tension_valid) {
    return BuildFailure(PressureError::kBadInput, inputs.surface_tension_max);
  }
  return {};
}

// For this file only: step 4. Checks that the buffers were built for at least as many blocks as the grid has.
std::expected<void, PressureFailure>
CheckBuffersHoldTheGrid(const grid::StaggeredGrid& staggered_grid, const PressureBuffers& buffers) {
  const std::uint32_t buffer_block_count = buffers.max_cells() / static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
  if (staggered_grid.counts().cell_blocks > buffer_block_count) {
    return BuildFailure(PressureError::kWrongGridVersion, static_cast<double>(staggered_grid.counts().cell_blocks));
  }
  return {};
}

// For this file only: step 4b. When a solid distance is given, checks that it is bound to the grid's version and block
// count and on the processor of the grid. With a surface tension it must be given; without one it is optional, and
// when it is given the particle field closes its holes beside the solids all the same.
std::expected<void, PressureFailure> CheckSolids(const SurfaceDistanceInputs& inputs) {
  const grid::CornerValues<double>* solid_distances = inputs.solids.distance_to_solid;
  if (solid_distances == nullptr) {
    if (inputs.surface_tension_max > 0) {
      return BuildFailure(PressureError::kBadInput, inputs.surface_tension_max);
    }
    return {};
  }
  const std::uint32_t block_count = inputs.grid->counts().cell_blocks;
  const bool is_bound_to_grid = solid_distances->grid_version().value == inputs.grid->version().value
      && solid_distances->block_count() == block_count;
  if (!is_bound_to_grid) {
    return BuildFailure(PressureError::kWrongGridVersion, static_cast<double>(block_count));
  }
  if (solid_distances->run_on() != inputs.grid->run_on()) {
    return BuildFailure(PressureError::kRunOnCallFailed);
  }
  return {};
}

// The materials a call reads and the arrays of their particles, as step 5 found them.
struct ReadParticles {
  std::vector<std::uint8_t> is_read;  // One byte for each material of the particles: 1 for a material that is read.
  std::vector<particles::ParticleFields> fields;  // One entry for each material; an entry of an unread one is empty.
};

// For this file only: the mask of the materials a call reads: the counted ones, or only the material of a one-material
// field.
std::vector<std::uint8_t> BuildReadMask(const SurfaceDistanceInputs& inputs) {
  std::vector<std::uint8_t> is_read;
  is_read.resize(inputs.material_is_counted.size());
  for (std::size_t material = 0; material < is_read.size(); ++material) {
    const bool is_the_material = inputs.material_index == kAllLiquidMaterials || material == inputs.material_index;
    is_read[material] = is_the_material ? inputs.material_is_counted[material] : std::uint8_t{0};
  }
  return is_read;
}

// For this file only: step 5, the arrays of each read material over every block of the grid, on the processor of the
// grid and the buffers.
std::expected<ReadParticles, PressureFailure> ReadMaterialArrays(
    const SurfaceDistanceInputs& inputs,
    const PressureBuffers& buffers,
    std::vector<std::uint8_t> is_read
) {
  const std::size_t material_count = inputs.particles_try->material_count();
  ReadParticles read;
  read.is_read = std::move(is_read);
  read.fields.resize(material_count);
  for (std::size_t material = 0; material < material_count; ++material) {
    if (read.is_read[material] == 0) {
      continue;
    }
    const std::expected<particles::ParticleFields, particles::ParticlesFailure> fields =
        particles::BuildFieldsToRead(*inputs.particles_try, material, inputs.grid->all_blocks());
    if (!fields.has_value()) {
      return std::unexpected(ToPressureFailure(fields.error()));
    }
    if (const std::expected<void, PressureFailure> on_one_processor =
            CheckCallIsOnOneProcessor(inputs.grid->run_on(), buffers.run_on(), fields->run_on);
        !on_one_processor.has_value()) {
      return std::unexpected(on_one_processor.error());
    }
    read.fields[material] = *fields;
  }
  return read;
}

// For this file only: step 5, the last check. Checks that every read particle has a size level below
// grid::kMaxSizeLevels, before any pass runs, so the answer does not depend on which blocks the walk reads. Fails with
// kBadInput and the size level value as magnitude.
std::expected<void, PressureFailure> CheckParticleSizeLevels(const ReadParticles& read) {
  for (std::size_t material = 0; material < read.fields.size(); ++material) {
    if (read.is_read[material] == 0) {
      continue;
    }
    const particles::ParticleFields& fields = read.fields[material];
    for (std::size_t particle = 0; particle < fields.particle_count; ++particle) {
      const int size_level_value = static_cast<int>(static_cast<std::uint8_t>(fields.size_level[particle]));
      if (size_level_value >= grid::kMaxSizeLevels) {
        return BuildFailure(PressureError::kBadInput, static_cast<double>(size_level_value));
      }
    }
  }
  return {};
}

// For this file only: the particles of every read material.
std::uint64_t ComputeReadParticleCount(const ReadParticles& read) {
  std::uint64_t read_particle_count = 0;
  for (std::size_t material = 0; material < read.fields.size(); ++material) {
    if (read.is_read[material] != 0) {
      read_particle_count += read.fields[material].particle_count;
    }
  }
  return read_particle_count;
}

// For this file only: the rule that chooses the curvature cells: none without surface tension, else the liquid cells
// that touch air and the air cells that touch liquid for the all-liquids field, and the cells near the zero of the
// field for one material.
CurvatureRule ChooseCurvatureRule(const SurfaceDistanceInputs& inputs) {
  if (inputs.surface_tension_max <= 0) {
    return CurvatureRule::kNone;
  }
  if (inputs.material_index == kAllLiquidMaterials) {
    return CurvatureRule::kLiquidBesideAir;
  }
  return CurvatureRule::kNearSurface;
}

// For this file only: the buffers a call writes, by name.
struct OutputArrays {
  double* corner_distance;
  double* centre_distance;
  CellLiquidMoments* cell_liquid_moments;
};

// For this file only: the corner and centre arrays, and the cell liquid moments, of the all-liquids field or of the
// one-material field of rank `rank`.
OutputArrays FindOutputArrays(const SurfaceDistanceInputs& inputs, PressureArrays& arrays, std::uint32_t rank) {
  if (inputs.material_index == kAllLiquidMaterials) {
    return {
        .corner_distance = arrays.corner_distance_to_liquid.data(),
        .centre_distance = arrays.centre_distance.data(),
        .cell_liquid_moments = arrays.cell_liquid_moments.data(),
    };
  }
  return {
      .corner_distance = arrays.one_material_corner_distances[rank].data(),
      .centre_distance = arrays.one_material_centre_distances[rank].data(),
      .cell_liquid_moments = arrays.one_material_cell_liquid_moments[rank].data(),
  };
}

// For this file only: the buffer of the curvature records of the call: the all-liquids buffer, or the buffer of the
// counted material of rank `rank`. No other field's call writes it, so the records outlive later calls.
Buffer<DistancesAtCurvaturePoints>&
FindCurvatureRecordBuffer(const SurfaceDistanceInputs& inputs, PressureArrays& arrays, std::uint32_t rank) {
  if (inputs.material_index == kAllLiquidMaterials) {
    return arrays.curvature_point_distances;
  }
  return arrays.one_material_curvature_point_distances[rank];
}

// For this file only: the moments pass. Writes the cell liquid moments of every cell place of every block of the grid
// and stops at the first failure.
std::expected<void, PressureFailure> ApplyCellMomentsPass(const DistanceToSurfaceCall& call) {
  const std::uint64_t place_count =
      std::uint64_t{call.tables.block_count} * static_cast<std::uint64_t>(grid::kCellPlacesPerBlock);
  for (std::uint64_t place = 0; place < place_count; ++place) {
    const CellMomentsResult result = ComputeCellMomentsAt(call, place);
    if (result.error != PressureError::kNone) {
      return BuildItemFailure(result.error, kPassCellMoments, place);
    }
    call.cell_liquid_moments[place] = result.moments;
  }
  return {};
}

// For this file only: pass 1. Writes every lattice place of every block of the grid and stops at the first failure.
std::expected<void, PressureFailure> ApplyCornerPass(const DistanceToSurfaceCall& call) {
  const std::uint64_t place_count =
      std::uint64_t{call.tables.block_count} * static_cast<std::uint64_t>(grid::kCornerPlacesPerBlock);
  for (std::uint64_t place = 0; place < place_count; ++place) {
    const DistanceResult result = ComputeCornerDistanceAt(call, place);
    if (result.error != PressureError::kNone) {
      return BuildItemFailure(result.error, kPassCorners, place);
    }
    call.corner_distance[place] = result.distance;
  }
  return {};
}

// For this file only: pass 2. Writes every cell place of the range and stops at the first failure.
std::expected<void, PressureFailure> ApplyCentrePass(const DistanceToSurfaceCall& call) {
  const std::uint64_t first_place =
      std::uint64_t{call.blocks.first_block} * static_cast<std::uint64_t>(grid::kCellPlacesPerBlock);
  const std::uint64_t place_count =
      std::uint64_t{call.blocks.block_count} * static_cast<std::uint64_t>(grid::kCellPlacesPerBlock);
  for (std::uint64_t place = first_place; place < first_place + place_count; ++place) {
    const DistanceResult result = ComputeCentreDistanceAt(call, place);
    if (result.error != PressureError::kNone) {
      return BuildItemFailure(result.error, kPassCentres, place);
    }
    call.centre_distance[place] = result.distance;
  }
  return {};
}

// For this file only: pass 3. Finds the curvature cells of the range in ascending cell place and writes the record of
// each, with its centre and its 18 points in order, to `records`. Returns how many records it wrote.
std::expected<std::size_t, PressureFailure>
ApplyCurvaturePass(const DistanceToSurfaceCall& call, Buffer<DistancesAtCurvaturePoints>& records) {
  const std::uint64_t first_place =
      std::uint64_t{call.blocks.first_block} * static_cast<std::uint64_t>(grid::kCellPlacesPerBlock);
  const std::uint64_t place_count =
      std::uint64_t{call.blocks.block_count} * static_cast<std::uint64_t>(grid::kCellPlacesPerBlock);
  std::size_t record_count = 0;
  for (std::uint64_t place = first_place; place < first_place + place_count; ++place) {
    const CurvatureCellResult chosen = ComputeIsCurvatureCell(call, place);
    if (chosen.error != PressureError::kNone) {
      return BuildItemFailure(chosen.error, kPassCurvaturePoints, place);
    }
    if (!chosen.is_curvature_cell) {
      continue;
    }
    if (record_count >= records.size()) {
      return BuildItemFailure(PressureError::kInternalFault, kPassCurvaturePoints, place);
    }
    DistancesAtCurvaturePoints& record = records.data()[record_count];
    record.cell_index = {.value = static_cast<std::uint32_t>(place)};
    for (int value = 0; value < kCurvatureValueCount; ++value) {
      const DistanceResult result = ComputeCurvatureValueAt(call, place, value);
      if (result.error != PressureError::kNone) {
        return BuildItemFailure(result.error, kPassCurvaturePoints, place);
      }
      if (value == 0) {
        record.centre_distance = result.distance;
      } else {
        record.distance[value - 1] = result.distance;
      }
    }
    ++record_count;
  }
  return record_count;
}

// For this file only: steps 6 to 9 on the CPU. Returns how many curvature records were written.
std::expected<std::size_t, PressureFailure> ApplyPassesOnCpu(
    const DistanceToSurfaceCall& call,
    CurvatureRule curvature_rule,
    Buffer<DistancesAtCurvaturePoints>& records
) {
  // Step 6: the moments, which only the curvature records read.
  if (curvature_rule != CurvatureRule::kNone) {
    if (const std::expected<void, PressureFailure> moments = ApplyCellMomentsPass(call); !moments.has_value()) {
      return std::unexpected(moments.error());
    }
  }
  // Step 7.
  if (const std::expected<void, PressureFailure> corners = ApplyCornerPass(call); !corners.has_value()) {
    return std::unexpected(corners.error());
  }
  // Step 8.
  if (const std::expected<void, PressureFailure> centres = ApplyCentrePass(call); !centres.has_value()) {
    return std::unexpected(centres.error());
  }
  // Step 9.
  if (curvature_rule == CurvatureRule::kNone) {
    return std::size_t{0};
  }
  return ApplyCurvaturePass(call, records);
}

#if defined(FLUIDITY_HAS_GPU)
// What a call keeps on the GPU besides the grid, the particles and the buffers: its own copies of the arrays of the
// read materials, which the passes index by material, and the state.
struct GpuCallMemory {
  Buffer<particles::ParticleFields> fields;  // One entry for each material, as ReadParticles::fields.
  Buffer<std::uint8_t> is_read;  // One byte for each material, as ReadParticles::is_read.
  Buffer<DistanceGpuState> state;  // One entry: the status record and the failure.
  std::vector<std::uint64_t> particle_count_of_material;  // On the CPU: the particles of each read material, else 0.
};

// For this file only: the failure of a GPU call that did not end as kDone.
PressureFailure ToGpuFailure(RunOnCallStatus status) {
  return ToPressureFailure(ToBufferError(status), kDistanceToSurfaceGpuStateBytes);
}

// For this file only: the failure of a buffer call, with `bytes` the bytes asked.
std::unexpected<PressureFailure> BuildBufferFailure(BufferError error, std::uint64_t bytes) {
  return std::unexpected(ToPressureFailure(error, bytes));
}

// For this file only: builds the GPU memory of a call: copies the arrays of the read materials to the GPU. The count of
// materials is at least 1 for the buffers, which hold no memory when empty.
std::expected<GpuCallMemory, PressureFailure> BuildGpuCallMemory(const ReadParticles& read) {
  const std::size_t material_count = read.fields.size();
  const std::size_t entry_count = material_count == 0 ? 1 : material_count;
  GpuCallMemory memory;
  auto fields = BuildBuffer<particles::ParticleFields>(RunOn::kGpu, entry_count);
  if (!fields.has_value()) {
    return BuildBufferFailure(fields.error(), entry_count * sizeof(particles::ParticleFields));
  }
  auto is_read = BuildBuffer<std::uint8_t>(RunOn::kGpu, entry_count);
  if (!is_read.has_value()) {
    return BuildBufferFailure(is_read.error(), entry_count);
  }
  auto state = BuildBuffer<DistanceGpuState>(RunOn::kGpu, 1);
  if (!state.has_value()) {
    return BuildBufferFailure(state.error(), kDistanceToSurfaceGpuStateBytes);
  }
  memory.fields = std::move(*fields);
  memory.is_read = std::move(*is_read);
  memory.state = std::move(*state);
  if (material_count != 0) {
    const std::expected<void, BufferError> fields_written =
        WriteBuffer<particles::ParticleFields>(read.fields, memory.fields, 0);
    const std::expected<void, BufferError> flags_written = WriteBuffer<std::uint8_t>(read.is_read, memory.is_read, 0);
    if (!fields_written.has_value()) {
      return BuildBufferFailure(fields_written.error(), entry_count * sizeof(particles::ParticleFields));
    }
    if (!flags_written.has_value()) {
      return BuildBufferFailure(flags_written.error(), entry_count);
    }
  }
  memory.particle_count_of_material.resize(material_count);
  for (std::size_t material = 0; material < material_count; ++material) {
    const bool is_read_material = read.is_read[material] != 0;
    memory.particle_count_of_material[material] = is_read_material ? read.fields[material].particle_count : 0;
  }
  return memory;
}

// For this file only: reads the state of the call from the GPU. The copy waits for the GPU, so it also reports an error
// of the work before it.
std::expected<DistanceGpuState, PressureFailure> ReadGpuState(const Buffer<DistanceGpuState>& state) {
  DistanceGpuState on_cpu;
  const std::expected<void, BufferError> read = ReadBuffer<DistanceGpuState>(state, std::span(&on_cpu, 1));
  if (!read.has_value()) {
    return BuildBufferFailure(read.error(), kDistanceToSurfaceGpuStateBytes);
  }
  return on_cpu;
}

// For this file only: the failure the state holds, or success when the status record holds none. `write_failure` is
// called with the smallest key and starts the launch that lets the thread of that key write its failure to the state.
// A key that no thread holds leaves the fault the state started with; the key kInternalFaultFailureKey is the fault.
template <typename WriteFailure>
std::expected<void, PressureFailure>
ReportFailureOfState(const Buffer<DistanceGpuState>& state, WriteFailure write_failure) {
  const std::expected<DistanceGpuState, PressureFailure> found = ReadGpuState(state);
  if (!found.has_value()) {
    return std::unexpected(found.error());
  }
  const std::uint64_t failure_key = found->status.failure_key;
  if (failure_key == kNoFailureKey) {
    return {};
  }
  if (failure_key == kInternalFaultFailureKey) {
    return BuildFailure(PressureError::kInternalFault);
  }
  if (const RunOnCallStatus started = write_failure(failure_key); started != RunOnCallStatus::kDone) {
    return std::unexpected(ToGpuFailure(started));
  }
  const std::expected<DistanceGpuState, PressureFailure> written = ReadGpuState(state);
  if (!written.has_value()) {
    return std::unexpected(written.error());
  }
  return std::unexpected(written->failure);
}

// For this file only: step 5 on the GPU, the last check: the key of the first read particle (material, then particle)
// whose size level is not below grid::kMaxSizeLevels, found by an atomic minimum, and its size level value as
// magnitude.
std::expected<void, PressureFailure> CheckParticleSizeLevelsOnGpu(GpuCallMemory& memory) {
  if (const RunOnCallStatus reset = ResetDistanceStateOnGpu(memory.state.data()); reset != RunOnCallStatus::kDone) {
    return std::unexpected(ToGpuFailure(reset));
  }
  if (const RunOnCallStatus offered =
          OfferBadParticleSizeLevelsOnGpu(memory.fields.data(), memory.particle_count_of_material, memory.state.data());
      offered != RunOnCallStatus::kDone) {
    return std::unexpected(ToGpuFailure(offered));
  }
  return ReportFailureOfState(memory.state, [&](std::uint64_t failure_key) {
    return WriteBadParticleSizeLevelFailureOnGpu(
        memory.fields.data(),
        memory.particle_count_of_material,
        failure_key,
        memory.state.data()
    );
  });
}

// For this file only: reads item `index` of a GPU buffer of 32-bit values.
std::expected<std::uint32_t, PressureFailure> ReadGpuValue(const Buffer<std::uint32_t>& values, std::size_t index) {
  std::uint32_t on_cpu = 0;
  const std::expected<void, BufferError> read = ReadBuffer<std::uint32_t>(values, index, std::span(&on_cpu, 1));
  if (!read.has_value()) {
    return BuildBufferFailure(read.error(), sizeof(std::uint32_t));
  }
  return on_cpu;
}

// For this file only: the curvature cells of pass 3 on the GPU. The choice writes the destination of each cell of the
// range, the grouping by destination lists the curvature cells first in ascending place, and one thread for each
// point of each curvature cell writes the record. Returns how many records it wrote. A cell whose choice failed is not
// a curvature cell here, so its points are not computed, as on the CPU, which stops at the choice; its key is in the
// status record, and so is the key of any failing point. The lists of the grouping and the order buffers are
// arrays' own; kInternalFault when they are too small or missing.
std::expected<std::size_t, PressureFailure> ApplyCurvaturePassOnGpu(
    const DistanceToSurfaceCall& call,
    GpuCallMemory& memory,
    PressureArrays& arrays,
    Buffer<DistancesAtCurvaturePoints>& records
) {
  const std::size_t cell_count =
      std::size_t{call.blocks.block_count} * static_cast<std::size_t>(grid::kCellPlacesPerBlock);
  if (cell_count == 0) {
    return std::size_t{0};
  }
  // The lists are the pressure buffers' own; the range uses their first cell_count entries.
  if (!arrays.order_buffers.has_value()) {
    return BuildFailure(PressureError::kInternalFault);
  }
  const bool lists_hold_the_range = arrays.curvature_cell_destinations.size() >= cell_count
      && arrays.curvature_cell_order.size() >= cell_count
      && arrays.curvature_group_starts.size() >= kCurvatureDestinationCount + 1;
  if (!lists_hold_the_range) {
    return BuildFailure(PressureError::kInternalFault);
  }
  Buffer<std::uint32_t>& destination = arrays.curvature_cell_destinations;
  Buffer<std::uint32_t>& cell_in_range_of_record = arrays.curvature_cell_order;
  Buffer<std::uint32_t>& first_of_group = arrays.curvature_group_starts;
  const std::uint64_t asked_bytes = cell_count * sizeof(std::uint32_t);
  if (const RunOnCallStatus chosen = ChooseCurvatureCellsOnGpu(call, destination.data(), memory.state.data());
      chosen != RunOnCallStatus::kDone) {
    return std::unexpected(ToGpuFailure(chosen));
  }
  if (const std::expected<void, BufferError> grouped = BuildGroupsByDestination(
          destination,
          cell_count,
          kCurvatureDestinationCount,
          first_of_group,
          cell_in_range_of_record,
          *arrays.order_buffers
      );
      !grouped.has_value()) {
    return BuildBufferFailure(grouped.error(), asked_bytes);
  }
  // The curvature cells are destination 0, so the start of group 1 is their number.
  const std::expected<std::uint32_t, PressureFailure> record_count = ReadGpuValue(first_of_group, 1);
  if (!record_count.has_value()) {
    return std::unexpected(record_count.error());
  }
  if (*record_count > records.size()) {
    // No call gives this: the records hold one entry for each cell place of the grid. The cell is the first that
    // finds no room. The failure is returned before the state's key is read, so if this could happen, a failed choice
    // or point of an earlier cell, which the CPU reports first, would not be reported here.
    const std::expected<std::uint32_t, PressureFailure> cell_without_room =
        ReadGpuValue(cell_in_range_of_record, records.size());
    if (!cell_without_room.has_value()) {
      return std::unexpected(cell_without_room.error());
    }
    const std::uint64_t first_place =
        std::uint64_t{call.blocks.first_block} * static_cast<std::uint64_t>(grid::kCellPlacesPerBlock);
    return BuildItemFailure(PressureError::kInternalFault, kPassCurvaturePoints, first_place + *cell_without_room);
  }
  if (const RunOnCallStatus computed = ComputeCurvaturePointsOnGpu(
          call,
          cell_in_range_of_record.data(),
          *record_count,
          records.data(),
          memory.state.data()
      );
      computed != RunOnCallStatus::kDone) {
    return std::unexpected(ToGpuFailure(computed));
  }
  return std::size_t{*record_count};
}

// For this file only: steps 6 to 9 on the GPU: the moments pass, the corner and centre passes, then the curvature
// cells, then the one failure of each launch group, which is the smallest failure key offered by the passes of the
// group, the CPU half's first failure. A failure of the moments pass ends the call before pass 1, one of pass 1 or 2
// before pass 3, as on the CPU.
std::expected<std::size_t, PressureFailure> ApplyPassesOnGpu(
    const DistanceToSurfaceCall& call,
    GpuCallMemory& memory,
    PressureArrays& arrays,
    Buffer<DistancesAtCurvaturePoints>& records
) {
  const auto write_failure = [&](std::uint64_t failure_key) {
    return WriteDistanceFailureOnGpu(call, failure_key, memory.state.data());
  };
  if (const RunOnCallStatus reset = ResetDistanceStateOnGpu(memory.state.data()); reset != RunOnCallStatus::kDone) {
    return std::unexpected(ToGpuFailure(reset));
  }
  if (call.curvature_rule != CurvatureRule::kNone) {
    if (const RunOnCallStatus moments = ApplyCellMomentsPassOnGpu(call, memory.state.data());
        moments != RunOnCallStatus::kDone) {
      return std::unexpected(ToGpuFailure(moments));
    }
    if (const std::expected<void, PressureFailure> reported = ReportFailureOfState(memory.state, write_failure);
        !reported.has_value()) {
      return std::unexpected(reported.error());
    }
  }
  if (const RunOnCallStatus passed = ApplyCornerAndCentrePassesOnGpu(call, memory.state.data());
      passed != RunOnCallStatus::kDone) {
    return std::unexpected(ToGpuFailure(passed));
  }
  if (const std::expected<void, PressureFailure> reported = ReportFailureOfState(memory.state, write_failure);
      !reported.has_value()) {
    return std::unexpected(reported.error());
  }
  if (call.curvature_rule == CurvatureRule::kNone) {
    return std::size_t{0};
  }
  const std::expected<std::size_t, PressureFailure> written = ApplyCurvaturePassOnGpu(call, memory, arrays, records);
  if (!written.has_value()) {
    return std::unexpected(written.error());
  }
  if (const std::expected<void, PressureFailure> reported = ReportFailureOfState(memory.state, write_failure);
      !reported.has_value()) {
    return std::unexpected(reported.error());
  }
  return *written;
}
#else
// A GPU call is never accepted without GPU code (CheckCanRunOn), so this holds nothing.
struct GpuCallMemory {};
#endif

// For this file only: the arrays of the read materials in GPU memory, for the call; null when there is no GPU memory.
const particles::ParticleFields* ToGpuFields([[maybe_unused]] const std::optional<GpuCallMemory>& gpu_memory) {
#if defined(FLUIDITY_HAS_GPU)
  return gpu_memory.has_value() ? gpu_memory->fields.data() : nullptr;
#else
  return nullptr;
#endif
}

const std::uint8_t* ToGpuIsRead([[maybe_unused]] const std::optional<GpuCallMemory>& gpu_memory) {
#if defined(FLUIDITY_HAS_GPU)
  return gpu_memory.has_value() ? gpu_memory->is_read.data() : nullptr;
#else
  return nullptr;
#endif
}

// For this file only: the GPU memory of a call on `run_on`: none for the CPU.
std::expected<std::optional<GpuCallMemory>, PressureFailure>
BuildGpuCallMemoryIfOnGpu([[maybe_unused]] const ReadParticles& read, RunOn run_on) {
  if (run_on == RunOn::kCpu) {
    return std::optional<GpuCallMemory>{};
  }
#if defined(FLUIDITY_HAS_GPU)
  std::expected<GpuCallMemory, PressureFailure> memory = BuildGpuCallMemory(read);
  if (!memory.has_value()) {
    return std::unexpected(memory.error());
  }
  return std::optional<GpuCallMemory>(std::move(*memory));
#else
  return BuildFailure(PressureError::kRunOnCallFailed);
#endif
}

#if defined(FLUIDITY_HAS_GPU)
// For this file only: step 5, the last check, on the processor of the call.
std::expected<void, PressureFailure>
CheckSizeLevelsOnProcessor(const ReadParticles& read, std::optional<GpuCallMemory>& gpu_memory) {
  if (gpu_memory.has_value()) {
    return CheckParticleSizeLevelsOnGpu(*gpu_memory);
  }
  return CheckParticleSizeLevels(read);
}

// For this file only: steps 6 to 9 on the processor of the call.
std::expected<std::size_t, PressureFailure> ApplyPassesOnProcessor(
    const DistanceToSurfaceCall& call,
    std::optional<GpuCallMemory>& gpu_memory,
    PressureArrays& arrays,
    Buffer<DistancesAtCurvaturePoints>& records
) {
  if (gpu_memory.has_value()) {
    if (!arrays.order_buffers.has_value()) {
      return BuildFailure(PressureError::kInternalFault);
    }
    return ApplyPassesOnGpu(call, *gpu_memory, arrays, records);
  }
  return ApplyPassesOnCpu(call, call.curvature_rule, records);
}
#else
// For this file only: step 5, the last check. Without GPU code every call is on the CPU.
std::expected<void, PressureFailure>
CheckSizeLevelsOnProcessor(const ReadParticles& read, const std::optional<GpuCallMemory>& /*gpu_memory*/) {
  return CheckParticleSizeLevels(read);
}

// For this file only: steps 6 to 9. Without GPU code every call is on the CPU.
std::expected<std::size_t, PressureFailure> ApplyPassesOnProcessor(
    const DistanceToSurfaceCall& call,
    const std::optional<GpuCallMemory>& /*gpu_memory*/,
    PressureArrays& /*arrays*/,
    Buffer<DistancesAtCurvaturePoints>& records
) {
  return ApplyPassesOnCpu(call, call.curvature_rule, records);
}
#endif

}  // namespace

std::expected<void, PressureFailure>
CheckCallIsOnOneProcessor(RunOn grid_run_on, RunOn buffers_run_on, RunOn particle_arrays_run_on) {
  const bool is_everything_on_one_processor = grid_run_on == buffers_run_on && grid_run_on == particle_arrays_run_on;
  if (!is_everything_on_one_processor) {
    return BuildFailure(PressureError::kRunOnCallFailed);
  }
  if (const std::expected<void, RunOnError> can_run = CheckCanRunOn(grid_run_on); !can_run.has_value()) {
    return std::unexpected(ToPressureFailure(can_run.error()));
  }
  return {};
}

std::expected<SurfaceDistances, PressureFailure>
ComputeDistanceToSurface(const SurfaceDistanceInputs& inputs, PressureBuffers& buffers) {
  // Steps: 1 check the mask  2 check the material index  3 check the range and the numbers  4 check the buffers
  //   5 read the arrays of the particles, check the grouping and the size levels  6 cell liquid moments  7 corners
  //   8 centres  9 curvature cells
  assert(inputs.grid != nullptr && inputs.particles_try != nullptr);
  PressureArrays& arrays = ToPressureArrays(buffers);

  // Step 1.
  const std::expected<std::uint32_t, PressureFailure> counted_count =
      CheckMask(inputs.material_is_counted, inputs.particles_try->material_count());
  if (!counted_count.has_value()) {
    return std::unexpected(counted_count.error());
  }
  // Step 2.
  const std::expected<std::uint32_t, PressureFailure> rank = CheckMaterialIndex(inputs, *counted_count, arrays);
  if (!rank.has_value()) {
    return std::unexpected(rank.error());
  }
  // Step 3.
  if (const std::expected<void, PressureFailure> checked = CheckRangeAndNumbers(inputs); !checked.has_value()) {
    return std::unexpected(checked.error());
  }
  // Step 4.
  if (const std::expected<void, PressureFailure> checked = CheckBuffersHoldTheGrid(*inputs.grid, buffers);
      !checked.has_value()) {
    return std::unexpected(checked.error());
  }
  // Step 5: the processor, the solids, the arrays of each read material, then the grouping and the size levels.
  const RunOn run_on = inputs.grid->run_on();
  if (const std::expected<void, PressureFailure> on_one_processor =
          CheckCallIsOnOneProcessor(run_on, buffers.run_on(), run_on);
      !on_one_processor.has_value()) {
    return std::unexpected(on_one_processor.error());
  }
  if (const std::expected<void, PressureFailure> checked = CheckSolids(inputs); !checked.has_value()) {
    return std::unexpected(checked.error());
  }
  const std::expected<ReadParticles, PressureFailure> read = ReadMaterialArrays(inputs, buffers, BuildReadMask(inputs));
  if (!read.has_value()) {
    return std::unexpected(read.error());
  }
  if (const std::expected<void, particles::ParticlesFailure> grouped =
          particles::CheckGrouping(*inputs.particles_try, *inputs.grid, particles::GroupingSettings{});
      !grouped.has_value()) {
    return std::unexpected(ToPressureFailure(grouped.error()));
  }
  std::expected<std::optional<GpuCallMemory>, PressureFailure> gpu_memory = BuildGpuCallMemoryIfOnGpu(*read, run_on);
  if (!gpu_memory.has_value()) {
    return std::unexpected(gpu_memory.error());
  }
  if (const std::expected<void, PressureFailure> sized = CheckSizeLevelsOnProcessor(*read, *gpu_memory);
      !sized.has_value()) {
    return std::unexpected(sized.error());
  }

  // The geometry mark goes to 0 before the first write of the all-liquids field and of the curvature cells, which a
  // snapshot of these buffers also holds. A one-material call with curvature keeps zeroing it as before, although its
  // records are in a buffer no snapshot holds: the rule is conservative, and the callers run the material calls before
  // FindLiquidSurface.
  const CurvatureRule curvature_rule = ChooseCurvatureRule(inputs);
  if (inputs.material_index == kAllLiquidMaterials || curvature_rule != CurvatureRule::kNone) {
    arrays.geometry_step_try = 0;
  }
  const OutputArrays outputs = FindOutputArrays(inputs, arrays, *rank);
  const grid::GridTables tables = inputs.grid->tables(run_on);
  const bool is_on_gpu = gpu_memory->has_value();
  const DistanceToSurfaceCall call = {
      .tables = tables,
      .blocks = inputs.blocks,
      .fields = is_on_gpu ? ToGpuFields(*gpu_memory) : read->fields.data(),
      .is_read = is_on_gpu ? ToGpuIsRead(*gpu_memory) : read->is_read.data(),
      .material_count = static_cast<std::uint32_t>(read->fields.size()),
      .particle_radius_in_cell_widths = inputs.particle_radius_in_cell_widths,
      .largest_particle_radius = ComputeLargestParticleRadius(
          inputs.particle_radius_in_cell_widths,
          tables.frame,
          ComputeReadParticleCount(*read)
      ),
      .curvature_rule = curvature_rule,
      .corner_distance = outputs.corner_distance,
      .centre_distance = outputs.centre_distance,
      .cell_liquid_moments = curvature_rule == CurvatureRule::kNone ? nullptr : outputs.cell_liquid_moments,
      .corner_distance_to_solid =
          inputs.solids.distance_to_solid == nullptr ? nullptr : inputs.solids.distance_to_solid->data(),
  };

  // Steps 6 to 9.
  Buffer<DistancesAtCurvaturePoints>& records = FindCurvatureRecordBuffer(inputs, arrays, *rank);
  const std::expected<std::size_t, PressureFailure> written =
      ApplyPassesOnProcessor(call, *gpu_memory, arrays, records);
  if (!written.has_value()) {
    return std::unexpected(written.error());
  }
  const std::size_t record_count = *written;
  // The count of records the buffer holds now, for a copy of the range (WriteSnapshotRange). A one-material call that
  // writes no curvature cell leaves its buffer as it was, so it leaves the count.
  if (inputs.material_index == kAllLiquidMaterials) {
    arrays.curvature_record_counts[0] = static_cast<std::uint32_t>(record_count);
  } else if (curvature_rule != CurvatureRule::kNone) {
    arrays.curvature_record_counts[std::size_t{1} + *rank] = static_cast<std::uint32_t>(record_count);
  }

  const Buffer<double>& corner_buffer = inputs.material_index == kAllLiquidMaterials
      ? arrays.corner_distance_to_liquid
      : arrays.one_material_corner_distances[*rank];
  const Buffer<double>& centre_buffer = inputs.material_index == kAllLiquidMaterials
      ? arrays.centre_distance
      : arrays.one_material_centre_distances[*rank];
  return SurfaceDistances{
      .at_corners = &corner_buffer,
      .at_centers = &centre_buffer,
      .around_surface_cells = std::span<const DistancesAtCurvaturePoints>(records.data(), record_count),
      .grid_version = inputs.grid->version(),
      .block_count = inputs.grid->counts().cell_blocks,
      .material_index = inputs.material_index,
      .has_curvature_points = inputs.surface_tension_max > 0,
  };
}

}  // namespace fluidity::pressure
