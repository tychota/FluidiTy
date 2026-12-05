#include "fluidity/pressure/testing/pressure_scenes.h"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <map>
#include <memory>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/check_can_run_on.h"
#include "fluidity/base/mat3.h"
#include "fluidity/base/memory_count.h"
#include "fluidity/base/run_memory.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/particles/add_particles.h"
#include "fluidity/particles/group_particles_by_block.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particle_memory_estimate.h"
#include "fluidity/particles/particles.h"
#include "fluidity/particles/particles_error.h"
#include "fluidity/particles/particles_try.h"
#include "fluidity/particles/testing/particles_support.h"
#include "fluidity/pressure/failure_mapping.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_memory_estimate.h"

namespace fluidity::pressure {
namespace {

constexpr grid::GridVersion kSceneGridVersion{.value = 1};

// kg/m3. The density of the particles of BuildCellEighthParticles: water.
constexpr double kEighthParticleDensity = 1000.0;

bool ComputeIsEveryCountPositive(grid::CellCoord cell_count) {
  return cell_count.x >= 1 && cell_count.y >= 1 && cell_count.z >= 1;
}

grid::GridFailure BuildBadInputGridFailure() {
  return {.error = grid::GridError::kBadInput};
}

// Builds a version 1 grid of `frame` from `cells`, with the room the cells need.
std::expected<grid::TestGrid, grid::GridFailure>
BuildSceneGrid(const grid::GridFrame& frame, const std::vector<grid::CellId>& cells, RunOn run_on) {
  const grid::GridInputs inputs{.frame = frame, .active_cells = cells, .version = kSceneGridVersion};
  return grid::BuildTestGrid(inputs, {.run_on = run_on});
}

std::vector<grid::CellId> BuildCellsOfBox(grid::SizeLevel size_level, grid::CellCoord cell_count) {
  std::vector<grid::CellId> cells;
  for (int z = 0; z < cell_count.z; ++z) {
    for (int y = 0; y < cell_count.y; ++y) {
      for (int x = 0; x < cell_count.x; ++x) {
        cells.push_back(grid::ToCellId(size_level, {.x = x, .y = y, .z = z}));
      }
    }
  }
  return cells;
}

// Whether `value` is in [low, high).
bool ComputeIsInHalfOpenRange(double value, double low, double high) {
  return value >= low && value < high;
}

// The word of a double: its bit pattern.
std::uint64_t ToWord(double value) {
  return std::bit_cast<std::uint64_t>(value);
}

// The word of an integer or an enum: its value widened to 64 bits.
template <typename Value>
std::uint64_t ToWord(Value value) {
  if constexpr (std::is_enum_v<Value>) {
    return static_cast<std::uint64_t>(static_cast<std::underlying_type_t<Value>>(value));
  } else {
    return static_cast<std::uint64_t>(value);
  }
}

void ApplyVec3ToWords(std::vector<std::uint64_t>& words, const Vec3& value) {
  words.push_back(ToWord(value.x));
  words.push_back(ToWord(value.y));
  words.push_back(ToWord(value.z));
}

void ApplyMat3ToWords(std::vector<std::uint64_t>& words, const Mat3& value) {
  for (const double entry :
       {value.xx, value.xy, value.xz, value.yx, value.yy, value.yz, value.zx, value.zy, value.zz}) {
    words.push_back(ToWord(entry));
  }
}

// Builds particles on `run_on` for `materials`: on the CPU as BuildTestParticles does, on the GPU as the GPU tests of
// the particles do, with one run memory of the estimate's bytes for the processor.
std::expected<particles::TestParticles, particles::ParticlesFailure> BuildParticlesOn(
    RunOn run_on,
    std::span<const particles::MaterialParticlesSettings> materials,
    std::size_t max_added_per_try,
    std::uint32_t max_cell_blocks
) {
  if (run_on == RunOn::kCpu) {
    return particles::BuildTestParticles(materials, max_added_per_try, max_cell_blocks);
  }
  if (!CheckCanRunOn(run_on).has_value()) {
    return std::unexpected(particles::ParticlesFailure{.error = particles::ParticlesError::kRunOnCallFailed});
  }
  const particles::ParticlesSettings settings = {
      .materials = materials,
      .max_added_per_try = max_added_per_try,
      .max_cell_blocks = max_cell_blocks,
      .run_on = run_on,
  };
  const std::vector<MemoryEstimateEntry> estimate = particles::BuildParticlesMemoryEstimate(settings);
  const MemoryCounts no_counts;
  const std::uint64_t bytes = ComputeRunMemoryBytes(estimate, no_counts, MemoryWhere::kRunOn);
  std::expected<RunMemory, BufferError> run_memory = BuildRunMemory(run_on, bytes);
  if (!run_memory.has_value()) {
    return std::unexpected(particles::ParticlesFailure{.error = particles::ParticlesError::kOutOfMemory});
  }
  auto owned_memory = std::make_unique<RunMemory>(std::move(*run_memory));
  std::expected<particles::Particles, particles::ParticlesFailure> built_particles =
      particles::BuildParticles(settings, *owned_memory);
  if (!built_particles.has_value()) {
    return std::unexpected(built_particles.error());
  }
  return particles::TestParticles{.run_memory = std::move(owned_memory), .particles = std::move(*built_particles)};
}

// The arrays AddParticles takes for the cell eighth particles, one entry per particle.
struct EighthArrays {
  std::vector<Vec3> position;
  std::vector<Vec3> velocity;
  std::vector<double> mass;
  std::vector<double> rest_volume;
  std::vector<double> volume_ratio;
  std::vector<particles::ParticleSizeLevel> size_level;
};

// Appends the 8 particles of the active cell `cell`, e = 0..7, as BuildCellEighthParticles states.
void ApplyEighthsOfCellToArrays(const grid::GridTables& tables, grid::CellPlaceIndex cell, EighthArrays& arrays) {
  const Vec3 centre = grid::ComputeCellCenter(tables, cell);
  const grid::SizeLevel cell_size_level = grid::ToSizeLevel(tables, grid::ToCellBlockIndex(cell));
  const double cell_width = grid::ComputeCellWidth(tables.frame, cell_size_level);
  const double quarter_width = cell_width / 4;
  const double particle_volume = cell_width * cell_width * cell_width / 8;
  for (std::uint32_t eighth = 0; eighth < 8; ++eighth) {
    const double sign_x = (eighth & 1U) != 0 ? 1.0 : -1.0;
    const double sign_y = (eighth & 2U) != 0 ? 1.0 : -1.0;
    const double sign_z = (eighth & 4U) != 0 ? 1.0 : -1.0;
    arrays.position.push_back({
        .x = centre.x + (sign_x * quarter_width),
        .y = centre.y + (sign_y * quarter_width),
        .z = centre.z + (sign_z * quarter_width),
    });
    arrays.velocity.push_back({});
    arrays.mass.push_back(kEighthParticleDensity * particle_volume);
    arrays.rest_volume.push_back(particle_volume);
    arrays.volume_ratio.push_back(1.0);
    arrays.size_level.push_back(particles::ToParticleSizeLevel(cell_size_level));
  }
}

// Collects the particles of every active cell whose centre is below `z_limit`, in the order of the cell places.
EighthArrays BuildEighthArrays(const grid::GridTables& tables, double z_limit) {
  EighthArrays arrays;
  const std::uint32_t place_count = tables.block_count * static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
  for (std::uint32_t place = 0; place < place_count; ++place) {
    const grid::CellPlaceIndex cell{.value = place};
    if (!grid::ComputeIsActiveCellPlace(tables, cell)) {
      continue;
    }
    if (grid::ComputeCellCenter(tables, cell).z < z_limit) {
      ApplyEighthsOfCellToArrays(tables, cell, arrays);
    }
  }
  return arrays;
}

bool ComputeCarriesOnlyCommonArrays(const particles::MaterialParticlesSettings& material) {
  return material.ingredient_count == 1 && !material.extra_fields.has_springy_deformation
      && !material.extra_fields.has_permanent_volume_change && !material.extra_fields.has_plate_side;
}

particles::ParticlesFailure BuildBadInputParticlesFailure() {
  return {.error = particles::ParticlesError::kBadInput};
}

MemoryCounts BuildCountsOfSizes(const BufferSizes& sizes) {
  const std::uint64_t blocks = sizes.max_cells / static_cast<std::uint64_t>(grid::kCellPlacesPerBlock);
  return {
      .cell_blocks = blocks,
      .cell_places = blocks * static_cast<std::uint64_t>(grid::kCellPlacesPerBlock),
      .face_places = blocks * static_cast<std::uint64_t>(grid::kFacePlacesPerBlock),
      .corner_places = blocks * static_cast<std::uint64_t>(grid::kCornerPlacesPerBlock),
      .particles = 0,
  };
}

}  // namespace

std::expected<grid::TestGrid, grid::GridFailure>
BuildBoxGrid(RunOn run_on, Vec3 origin, double cell_width, grid::CellCoord cell_count) {
  if (!ComputeIsEveryCountPositive(cell_count)) {
    return std::unexpected(BuildBadInputGridFailure());
  }
  const grid::GridFrame frame = {.origin = origin, .biggest_cell_width = cell_width, .size_level_count = 1};
  return BuildSceneGrid(frame, BuildCellsOfBox(grid::SizeLevel{0}, cell_count), run_on);
}

std::expected<grid::TestGrid, grid::GridFailure> BuildTwoLevelGrid(
    RunOn run_on,
    Vec3 origin,
    double small_cell_width,
    grid::CellCoord big_cell_count,
    contact::DomainBox split_box
) {
  if (!ComputeIsEveryCountPositive(big_cell_count)) {
    return std::unexpected(BuildBadInputGridFailure());
  }
  const double big_cell_width = 2 * small_cell_width;
  const grid::GridFrame frame = {.origin = origin, .biggest_cell_width = big_cell_width, .size_level_count = 2};
  std::vector<grid::CellId> cells;
  for (const grid::CellId big_cell : BuildCellsOfBox(grid::SizeLevel{0}, big_cell_count)) {
    const grid::CellCoord coord = grid::ToCellCoord(big_cell);
    const Vec3 centre = {
        .x = origin.x + ((coord.x + 0.5) * big_cell_width),
        .y = origin.y + ((coord.y + 0.5) * big_cell_width),
        .z = origin.z + ((coord.z + 0.5) * big_cell_width),
    };
    const bool is_in_split_box = ComputeIsInHalfOpenRange(centre.x, split_box.low_corner.x, split_box.high_corner.x)
        && ComputeIsInHalfOpenRange(centre.y, split_box.low_corner.y, split_box.high_corner.y)
        && ComputeIsInHalfOpenRange(centre.z, split_box.low_corner.z, split_box.high_corner.z);
    if (!is_in_split_box) {
      cells.push_back(big_cell);
      continue;
    }
    for (int eighth = 0; eighth < 8; ++eighth) {
      cells.push_back(grid::ComputeSmallCell(big_cell, eighth));
    }
  }
  return BuildSceneGrid(frame, cells, run_on);
}

std::expected<grid::TestGrid, grid::GridFailure>
BuildTallBoxGrid(RunOn run_on, double cell_width, grid::CellCoord cell_count) {
  return BuildBoxGrid(run_on, {.x = 0.0, .y = 0.0, .z = 0.0}, cell_width, cell_count);
}

std::uint32_t CountBlocksInLargestLayer(const grid::StaggeredGrid& staggered_grid) {
  const grid::GridTables tables = staggered_grid.tables(RunOn::kCpu);
  std::map<std::int32_t, std::uint32_t> blocks_in_layer;
  for (std::uint32_t block = 0; block < tables.block_count; ++block) {
    const grid::CellCoord block_coord = grid::ToCellCoord(grid::CellId{.value = tables.block_ids[block].value});
    ++blocks_in_layer[block_coord.z];
  }
  std::uint32_t largest_layer = 0;
  for (const std::pair<const std::int32_t, std::uint32_t>& layer : blocks_in_layer) {
    largest_layer = std::max(largest_layer, layer.second);
  }
  return largest_layer;
}

std::expected<CellEighthParticles, particles::ParticlesFailure> BuildCellEighthParticles(
    RunOn run_on,
    const grid::StaggeredGrid& staggered_grid,
    double z_limit,
    std::span<const particles::MaterialParticlesSettings> materials,
    const grid::StaggeredGrid* grid_on_cpu
) {
  // Steps: 1 check the request  2 collect the particles  3 build the particles and a try  4 add  5 group
  // Step 1: a GPU grid has no CPU tables, so the cells must come from a CPU grid.
  const bool has_cell_tables = grid_on_cpu != nullptr || staggered_grid.run_on() == RunOn::kCpu;
  if (!has_cell_tables) {
    return std::unexpected(BuildBadInputParticlesFailure());
  }
  if (materials.empty() || !ComputeCarriesOnlyCommonArrays(materials[0])) {
    return std::unexpected(BuildBadInputParticlesFailure());
  }

  // Step 2.
  const grid::GridTables tables = (grid_on_cpu != nullptr ? *grid_on_cpu : staggered_grid).tables(RunOn::kCpu);
  const EighthArrays arrays = BuildEighthArrays(tables, z_limit);
  const std::size_t particle_count = arrays.position.size();

  // Step 3: material 0 holds up to kTestMaxParticleCount particles, or all of these when there are more.
  std::vector<particles::MaterialParticlesSettings> limited;
  limited.resize(materials.size());
  for (std::size_t material_index = 0; material_index < materials.size(); ++material_index) {
    limited[material_index] = materials[material_index];
  }
  limited[0].max_particle_count = std::max(particles::kTestMaxParticleCount, particle_count);
  auto built =
      BuildParticlesOn(run_on, limited, std::max<std::size_t>(particle_count, 1), staggered_grid.max_cell_blocks());
  if (!built.has_value()) {
    return std::unexpected(built.error());
  }
  auto owner = std::make_unique<particles::TestParticles>(std::move(*built));
  std::expected<particles::ParticlesTry, particles::ParticlesFailure> particles_try =
      particles::BuildTry(owner->particles);
  if (!particles_try.has_value()) {
    return std::unexpected(particles_try.error());
  }

  // Step 4: one AddParticles, so the ids are 1, 2, 3, ... in the order of the arrays.
  const particles::NewParticles new_particles = {
      .position = arrays.position,
      .velocity = arrays.velocity,
      .fitted_velocity_change = {},
      .mass = arrays.mass,
      .rest_volume = arrays.rest_volume,
      .volume_ratio = arrays.volume_ratio,
      .size_level = arrays.size_level,
      .ingredient_fractions = {},
      .springy_deformation = {},
      .permanent_volume_change = {},
      .plate_side = {},
  };
  if (particle_count > 0) {
    const std::expected<particles::AddParticlesResult, particles::ParticlesFailure> added =
        particles::AddParticles(*particles_try, 0, new_particles, particles::AddReason::kFromSource);
    if (!added.has_value()) {
      return std::unexpected(added.error());
    }
  }

  // Step 5.
  if (const std::expected<void, particles::ParticlesFailure> grouped =
          particles::GroupParticlesByBlock(*particles_try, staggered_grid);
      !grouped.has_value()) {
    return std::unexpected(grouped.error());
  }
  return CellEighthParticles{
      .owner = std::move(owner),
      .particles_try = std::move(*particles_try),
      .particle_count = particle_count,
  };
}

std::expected<PressureBuffersHeld, PressureFailure> BuildHeldPressureBuffers(const BufferSizes& sizes, RunOn run_on) {
  const std::vector<MemoryEstimateEntry> estimate = BuildPressureMemoryEstimate(sizes, run_on);
  const MemoryCounts counts = BuildCountsOfSizes(sizes);
  const std::uint64_t run_on_bytes = ComputeRunMemoryBytes(estimate, counts, MemoryWhere::kRunOn);
  const std::uint64_t cpu_bytes = ComputeRunMemoryBytes(estimate, counts, MemoryWhere::kCpu);
  PressureBuffersHeld held;

  // A CPU run has one block, which holds every piece and is passed as both memories.
  const std::uint64_t first_block_bytes = run_on == RunOn::kCpu ? run_on_bytes + cpu_bytes : run_on_bytes;
  std::expected<RunMemory, BufferError> first_block = BuildRunMemory(run_on, first_block_bytes);
  if (!first_block.has_value()) {
    return std::unexpected(ToPressureFailure(first_block.error(), first_block_bytes));
  }
  held.run_memory = std::make_unique<RunMemory>(std::move(*first_block));
  if (run_on != RunOn::kCpu) {
    std::expected<RunMemory, BufferError> cpu_block = BuildRunMemory(RunOn::kCpu, cpu_bytes);
    if (!cpu_block.has_value()) {
      return std::unexpected(ToPressureFailure(cpu_block.error(), cpu_bytes));
    }
    held.cpu_run_memory = std::make_unique<RunMemory>(std::move(*cpu_block));
  }
  RunMemory& cpu_run_memory = held.cpu_run_memory != nullptr ? *held.cpu_run_memory : *held.run_memory;
  std::expected<std::unique_ptr<PressureBuffers>, PressureFailure> built =
      BuildPressureBuffers(sizes, run_on, *held.run_memory, cpu_run_memory);
  if (!built.has_value()) {
    return std::unexpected(built.error());
  }
  held.buffers = std::move(*built);
  return held;
}

std::vector<std::uint64_t> ToFieldWords(const PressureFailure& failure) {
  return {
      ToWord(failure.error),
      ToWord(failure.cell_index.value),
      ToWord(failure.face_piece_index.value),
      ToWord(failure.magnitude),
      ToWord(failure.limit),
  };
}

std::vector<std::uint64_t> ToFieldWords(const CellGeometry& value) {
  return {
      ToWord(value.distance_to_surface),
      ToWord(value.filled_volume),
      ToWord(value.air_volume),
      ToWord(value.open_volume),
      ToWord(value.surface_curvature),
      ToWord(value.content),
  };
}

std::vector<std::uint64_t> ToFieldWords(const FacePieceGeometry& value) {
  return {
      ToWord(value.open_area),
      ToWord(value.air_open_area),
      ToWord(value.solid_volume_rate),
      ToWord(value.pressure_distance),
      ToWord(value.liquid_share),
      ToWord(value.ends),
  };
}

std::vector<std::uint64_t> ToFieldWords(const CellEquation& value) {
  return {
      ToWord(value.cell_index.value),
      ToWord(value.blob_index),
      ToWord(value.filled_volume),
      ToWord(value.added_volume_rate),
      ToWord(value.squeeze_allowance),
      ToWord(value.carried_pressure),
      ToWord(value.flow_imbalance_before_pressure),
      ToWord(value.own_weight),
  };
}

std::vector<std::uint64_t> ToFieldWords(const CellConnection& value) {
  return {
      ToWord(value.face_piece_index.value),
      ToWord(value.equation_low),
      ToWord(value.equation_high),
      ToWord(value.open_area),
      ToWord(value.face_density),
      ToWord(value.velocity_per_pressure),
      ToWord(value.flow_per_pressure),
      ToWord(value.pressure_jump),
      ToWord(value.reference_pressure),
      ToWord(value.solid_volume_rate),
      ToWord(value.velocity_before_pressure),
  };
}

std::vector<std::uint64_t> ToFieldWords(const PressureBlob& value) {
  return {
      ToWord(value.first_cell_index.value),
      ToWord(value.blob_class),
      ToWord(value.filled_volume),
      ToWord(value.incompatible_volume_rate),
      ToWord(value.pressure_offset),
  };
}

std::vector<std::uint64_t> ToFieldWords(const FreeSolidPush& value) {
  std::vector<std::uint64_t> words = {ToWord(value.solid_index), ToWord(value.equation_index)};
  ApplyVec3ToWords(words, value.force_per_pressure);
  ApplyVec3ToWords(words, value.torque_per_pressure);
  return words;
}

std::vector<std::uint64_t> ToFieldWords(const FreeSolidInertia& value) {
  std::vector<std::uint64_t> words = {ToWord(value.mass)};
  ApplyMat3ToWords(words, value.inertia_at_start);
  return words;
}

std::vector<std::uint64_t> ToFieldWords(const MaterialBoundary& value) {
  return {
      ToWord(value.face_piece_index.value),
      ToWord(value.low_share),
      ToWord(value.surface_tension),
      ToWord(value.surface_curvature),
  };
}

std::vector<std::uint64_t> ToFieldWords(const BlockingMaterialFace& value) {
  return {
      ToWord(value.face_piece_index.value),
      ToWord(value.material_set),
      ToWord(value.blocked_area),
      ToWord(value.face_mass),
      ToWord(value.velocity_before_pressure),
      ToWord(value.coverage_volume_rate),
  };
}

std::vector<std::uint64_t> ToFieldWords(const SealedGasBlob& value) {
  return {
      ToWord(value.first_cell_index.value),
      ToWord(value.gas_volume),
      ToWord(value.background_pressure),
      ToWord(value.heat_ratio),
      ToWord(value.pressure_above_atmosphere),
      ToWord(value.heat_volume_rate),
      ToWord(value.boundary_volume_rate),
  };
}

}  // namespace fluidity::pressure
