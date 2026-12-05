#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <utility>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/scalar_math.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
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
#include "fluidity/pressure/surface_tension.h"

namespace fluidity::pressure {
namespace {

// For this file only: a failure of a kind without a place, with the number that caused it as magnitude.
std::unexpected<PressureFailure> BuildFailure(PressureError error, double magnitude = 0) {
  return std::unexpected(PressureFailure{.error = error, .magnitude = magnitude});
}

// For this file only: the failure of a failing item. A corner place has no field of its own in PressureFailure, so pass
// 1 reports it as magnitude; passes 2 and 3 report the cell place as cell_index.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: a pass number and a place index; the names say which is which, and both are integers by design.
std::unexpected<PressureFailure> BuildItemFailure(PressureError error, std::uint32_t pass, std::uint64_t place) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  if (pass == kPassCorners) {
    return BuildFailure(error, static_cast<double>(place));
  }
  return std::unexpected(PressureFailure{.error = error, .cell_index = {.value = static_cast<std::uint32_t>(place)}});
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
// buffers must hold one one-material field for each counted material. Returns the rank of the material among the
// counted ones, which numbers its one-material buffers; 0 for kAllLiquidMaterials, which has none.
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
  const std::size_t one_material_field_count =
      std::min(arrays.one_material_corner_distances.size(), arrays.one_material_centre_distances.size());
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

// For this file only: step 5, the arrays of each read material over every block of the grid, on the CPU.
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
    if (const std::expected<void, PressureFailure> on_cpu =
            CheckCallIsOnCpu(inputs.grid->run_on(), buffers.run_on(), fields->run_on);
        !on_cpu.has_value()) {
      return std::unexpected(on_cpu.error());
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

// For this file only: the largest radius of any read particle, in m: the radius of a particle of size level 0, the
// widest cell, so it needs no scan and is the same bound on every processor. 0 when no particle is read, so a call
// with no liquid gives the cap whatever the radius. The walk stays exact; it prunes less only when no particle of size
// level 0 exists.
double ComputeLargestParticleRadius(
    const SurfaceDistanceInputs& inputs,
    const ReadParticles& read,
    const grid::GridFrame& frame
) {
  std::size_t read_particle_count = 0;
  for (std::size_t material = 0; material < read.fields.size(); ++material) {
    if (read.is_read[material] != 0) {
      read_particle_count += read.fields[material].particle_count;
    }
  }
  if (read_particle_count == 0) {
    return 0;
  }
  return inputs.particle_radius_in_cell_widths * grid::ComputeCellWidth(frame, grid::SizeLevel{0});
}

// For this file only: the rule that chooses the curvature cells: none without surface tension, else the liquid cells
// that touch air for the all-liquids field and the cells near the zero of the field for one material.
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
};

// For this file only: the corner and centre arrays of the all-liquids field or of the one-material field of rank
// `rank`.
OutputArrays FindOutputArrays(const SurfaceDistanceInputs& inputs, PressureArrays& arrays, std::uint32_t rank) {
  if (inputs.material_index == kAllLiquidMaterials) {
    return {
        .corner_distance = arrays.corner_distance_to_liquid.data(),
        .centre_distance = arrays.centre_distance.data(),
    };
  }
  return {
      .corner_distance = arrays.one_material_corner_distances[rank].data(),
      .centre_distance = arrays.one_material_centre_distances[rank].data(),
  };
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
// each, with its 18 points in order, to `records`. Returns how many records it wrote.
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
    for (int point = 0; point < kCurvaturePointCount; ++point) {
      const DistanceResult result = ComputeCurvaturePointDistanceAt(call, place, point);
      if (result.error != PressureError::kNone) {
        return BuildItemFailure(result.error, kPassCurvaturePoints, place);
      }
      record.distance[point] = result.distance;
    }
    ++record_count;
  }
  return record_count;
}

}  // namespace

std::expected<void, PressureFailure>
CheckCallIsOnCpu(RunOn grid_run_on, RunOn buffers_run_on, RunOn particle_arrays_run_on) {
  const bool is_everything_on_cpu =
      grid_run_on == RunOn::kCpu && buffers_run_on == RunOn::kCpu && particle_arrays_run_on == RunOn::kCpu;
  if (!is_everything_on_cpu) {
    return BuildFailure(PressureError::kRunOnCallFailed);
  }
  return {};
}

std::expected<SurfaceDistances, PressureFailure>
ComputeDistanceToSurface(const SurfaceDistanceInputs& inputs, PressureBuffers& buffers) {
  // Steps: 1 check the mask  2 check the material index  3 check the range and the numbers  4 check the buffers
  //   5 read the arrays of the particles, check the grouping and the size levels  6 corners  7 centres
  //   8 curvature cells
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
  // Step 5: the processors, the arrays of each read material, then the grouping and the size levels.
  if (const std::expected<void, PressureFailure> on_cpu =
          CheckCallIsOnCpu(inputs.grid->run_on(), buffers.run_on(), RunOn::kCpu);
      !on_cpu.has_value()) {
    return std::unexpected(on_cpu.error());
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
  if (const std::expected<void, PressureFailure> sized = CheckParticleSizeLevels(*read); !sized.has_value()) {
    return std::unexpected(sized.error());
  }

  // The geometry mark goes to 0 before the first write of the all-liquids field and of the curvature cells, which a
  // snapshot of these buffers also holds.
  const CurvatureRule curvature_rule = ChooseCurvatureRule(inputs);
  if (inputs.material_index == kAllLiquidMaterials || curvature_rule != CurvatureRule::kNone) {
    arrays.geometry_step_try = 0;
  }
  const OutputArrays outputs = FindOutputArrays(inputs, arrays, *rank);
  const DistanceToSurfaceCall call = {
      .tables = inputs.grid->tables(RunOn::kCpu),
      .blocks = inputs.blocks,
      .fields = read->fields.data(),
      .is_read = read->is_read.data(),
      .material_count = static_cast<std::uint32_t>(read->fields.size()),
      .particle_radius_in_cell_widths = inputs.particle_radius_in_cell_widths,
      .largest_particle_radius = ComputeLargestParticleRadius(inputs, *read, inputs.grid->tables(RunOn::kCpu).frame),
      .curvature_rule = curvature_rule,
      .corner_distance = outputs.corner_distance,
      .centre_distance = outputs.centre_distance,
  };

  // Step 6.
  if (const std::expected<void, PressureFailure> corners = ApplyCornerPass(call); !corners.has_value()) {
    return std::unexpected(corners.error());
  }
  // Step 7.
  if (const std::expected<void, PressureFailure> centres = ApplyCentrePass(call); !centres.has_value()) {
    return std::unexpected(centres.error());
  }
  // Step 8.
  std::size_t record_count = 0;
  if (curvature_rule != CurvatureRule::kNone) {
    const std::expected<std::size_t, PressureFailure> written =
        ApplyCurvaturePass(call, arrays.curvature_point_distances);
    if (!written.has_value()) {
      return std::unexpected(written.error());
    }
    record_count = *written;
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
      .around_surface_cells =
          std::span<const DistancesAtCurvaturePoints>(arrays.curvature_point_distances.data(), record_count),
      .grid_version = inputs.grid->version(),
      .block_count = inputs.grid->counts().cell_blocks,
  };
}

}  // namespace fluidity::pressure
