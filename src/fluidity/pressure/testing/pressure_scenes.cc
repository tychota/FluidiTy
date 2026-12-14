#include "fluidity/pressure/testing/pressure_scenes.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <map>
#include <memory>
#include <numbers>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#include "fluidity/base/axis.h"
#include "fluidity/base/buffer.h"
#include "fluidity/base/check_can_run_on.h"
#include "fluidity/base/mat3.h"
#include "fluidity/base/memory_count.h"
#include "fluidity/base/run_memory.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/cell_corners.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/grid/touching_cells.h"
#include "fluidity/particles/add_particles.h"
#include "fluidity/particles/group_particles_by_block.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particle_memory_estimate.h"
#include "fluidity/particles/particles.h"
#include "fluidity/particles/particles_error.h"
#include "fluidity/particles/particles_try.h"
#include "fluidity/particles/testing/particles_support.h"
#include "fluidity/pressure/distance_to_surface_steps.h"
#include "fluidity/pressure/failure_mapping.h"
#include "fluidity/pressure/geometry_snapshot.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/liquid_surface.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_memory_estimate.h"
#include "fluidity/pressure/solve_batches.h"
#include "fluidity/pressure/surface_tension.h"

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

// Copies the particle `index` of `source` to the end of `target`.
void CopyEighthParticle(const EighthArrays& source, std::size_t index, EighthArrays& target) {
  target.position.push_back(source.position[index]);
  target.velocity.push_back(source.velocity[index]);
  target.mass.push_back(source.mass[index]);
  target.rest_volume.push_back(source.rest_volume[index]);
  target.volume_ratio.push_back(source.volume_ratio[index]);
  target.size_level.push_back(source.size_level[index]);
}

// Divides the particles of `all` into material 0 (z below the split height) and material 1 (the rest), each in the
// order of `all`. Without a split, material 0 gets every particle unchanged.
std::array<EighthArrays, 2>
BuildEighthArraysByMaterial(const EighthArrays& all, const std::optional<MaterialSplit>& split) {
  std::array<EighthArrays, 2> by_material;
  for (std::size_t index = 0; index < all.position.size(); ++index) {
    const bool is_upper = split.has_value() && all.position[index].z >= split->upper_from_height;
    EighthArrays& target = by_material[is_upper ? 1 : 0];
    CopyEighthParticle(all, index, target);
    if (is_upper) {
      target.mass.back() = split->upper_density * all.rest_volume[index];
    }
  }
  return by_material;
}

// The generator of the jitter: SplitMix64, whose output is the same on every platform. Draws a value in [-1, 1).
class JitterDraws {
 public:
  explicit JitterDraws(std::uint64_t seed) : state_(seed) {
  }

  double DrawSigned() {
    state_ += 0x9E3779B97F4A7C15ULL;
    std::uint64_t mixed = state_;
    mixed = (mixed ^ (mixed >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    mixed = (mixed ^ (mixed >> 27U)) * 0x94D049BB133111EBULL;
    mixed = mixed ^ (mixed >> 31U);
    // The top 53 bits as a fraction of 2^53, in [0, 1), then spread over [-1, 1).
    const double unit = static_cast<double>(mixed >> 11U) * (1.0 / 9007199254740992.0);
    return (2.0 * unit) - 1.0;
  }

 private:
  std::uint64_t state_;
};

// Appends the 8 particles of the active cell `cell`, e = 0..7, as BuildCellEighthParticles states. Each coordinate
// moves by `jitter_amplitude` (m) times a draw of `draws`; an amplitude of 0 draws nothing.
void ApplyEighthsOfCellToArrays(
    const grid::GridTables& tables,
    grid::CellPlaceIndex cell,
    double jitter_amplitude,
    JitterDraws& draws,
    EighthArrays& arrays
) {
  const Vec3 centre = grid::ComputeCellCenter(tables, cell);
  const grid::SizeLevel cell_size_level = grid::ToSizeLevel(tables, grid::ToCellBlockIndex(cell));
  const double cell_width = grid::ComputeCellWidth(tables.frame, cell_size_level);
  const double quarter_width = cell_width / 4;
  const double particle_volume = cell_width * cell_width * cell_width / 8;
  for (std::uint32_t eighth = 0; eighth < 8; ++eighth) {
    const double sign_x = (eighth & 1U) != 0 ? 1.0 : -1.0;
    const double sign_y = (eighth & 2U) != 0 ? 1.0 : -1.0;
    const double sign_z = (eighth & 4U) != 0 ? 1.0 : -1.0;
    const double move_x = jitter_amplitude > 0 ? jitter_amplitude * draws.DrawSigned() : 0.0;
    const double move_y = jitter_amplitude > 0 ? jitter_amplitude * draws.DrawSigned() : 0.0;
    const double move_z = jitter_amplitude > 0 ? jitter_amplitude * draws.DrawSigned() : 0.0;
    arrays.position.push_back({
        .x = centre.x + (sign_x * quarter_width) + move_x,
        .y = centre.y + (sign_y * quarter_width) + move_y,
        .z = centre.z + (sign_z * quarter_width) + move_z,
    });
    arrays.velocity.push_back({});
    arrays.mass.push_back(kEighthParticleDensity * particle_volume);
    arrays.rest_volume.push_back(particle_volume);
    arrays.volume_ratio.push_back(1.0);
    arrays.size_level.push_back(particles::ToParticleSizeLevel(cell_size_level));
  }
}

// Says whether the point `centre` lies inside one of `drops`: closer to a drop's centre than its radius.
bool ComputeIsInsideADrop(Vec3 centre, std::span<const DropShape> drops) {
  return std::ranges::any_of(drops, [&centre](const DropShape& drop) {
    const double dx = centre.x - drop.centre.x;
    const double dy = centre.y - drop.centre.y;
    const double dz = centre.z - drop.centre.z;
    return std::sqrt((dx * dx) + (dy * dy) + (dz * dz)) < drop.radius;
  });
}

// Collects the particles of every active cell whose centre is below `z_limit`, or inside a drop when there is one, in
// the order of the cell places.
EighthArrays BuildEighthArrays(
    const grid::GridTables& tables,
    double z_limit,
    std::span<const DropShape> drops,
    const EighthJitter& jitter
) {
  EighthArrays arrays;
  JitterDraws draws(jitter.seed);
  const std::uint32_t place_count = tables.block_count * static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
  for (std::uint32_t place = 0; place < place_count; ++place) {
    const grid::CellPlaceIndex cell{.value = place};
    if (!grid::ComputeIsActiveCellPlace(tables, cell)) {
      continue;
    }
    const Vec3 centre = grid::ComputeCellCenter(tables, cell);
    const bool holds_particles = drops.empty() ? centre.z < z_limit : ComputeIsInsideADrop(centre, drops);
    if (holds_particles) {
      const double cell_width =
          grid::ComputeCellWidth(tables.frame, grid::ToSizeLevel(tables, grid::ToCellBlockIndex(cell)));
      ApplyEighthsOfCellToArrays(tables, cell, jitter.amplitude_in_cell_widths * cell_width, draws, arrays);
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

namespace {

// The body of BuildCellEighthParticles and BuildLayeredCellEighthParticles: `split` empty puts every particle in
// material 0; otherwise the particles at or above its height go to material 1.
std::expected<CellEighthParticles, particles::ParticlesFailure> BuildEighthParticles(
    RunOn run_on,
    const grid::StaggeredGrid& staggered_grid,
    double z_limit,
    std::span<const particles::MaterialParticlesSettings> materials,
    const grid::StaggeredGrid* grid_on_cpu,
    std::span<const DropShape> drops,
    const EighthJitter& jitter,
    const std::optional<MaterialSplit>& split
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
  if (split.has_value()) {
    const bool has_upper_material = materials.size() >= 2 && ComputeCarriesOnlyCommonArrays(materials[1]);
    if (!has_upper_material || !(split->upper_density > 0.0)) {
      return std::unexpected(BuildBadInputParticlesFailure());
    }
  }
  const bool is_jitter_valid = jitter.amplitude_in_cell_widths >= 0.0 && jitter.amplitude_in_cell_widths <= 0.25;
  if (!is_jitter_valid) {
    return std::unexpected(BuildBadInputParticlesFailure());
  }

  // Step 2.
  const grid::GridTables tables = (grid_on_cpu != nullptr ? *grid_on_cpu : staggered_grid).tables(RunOn::kCpu);
  const EighthArrays arrays = BuildEighthArrays(tables, z_limit, drops, jitter);
  const std::size_t particle_count = arrays.position.size();

  // Step 3: material 0 (and material 1 with a split) holds up to kTestMaxParticleCount particles, or all of these
  // when there are more.
  std::vector<particles::MaterialParticlesSettings> limited;
  limited.resize(materials.size());
  for (std::size_t material_index = 0; material_index < materials.size(); ++material_index) {
    limited[material_index] = materials[material_index];
  }
  limited[0].max_particle_count = std::max(particles::kTestMaxParticleCount, particle_count);
  if (split.has_value()) {
    limited[1].max_particle_count = std::max(particles::kTestMaxParticleCount, particle_count);
  }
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

  // Step 4: one AddParticles for each material that has particles, material 0 first, so the ids are 1, 2, 3, ... in
  // the order of the particles of material 0, then those of material 1.
  const std::array<EighthArrays, 2> by_material = BuildEighthArraysByMaterial(arrays, split);
  for (std::uint32_t material_index = 0; material_index < 2; ++material_index) {
    const EighthArrays& material_arrays = by_material[material_index];
    if (material_arrays.position.empty()) {
      continue;
    }
    const particles::NewParticles new_particles = {
        .position = material_arrays.position,
        .velocity = material_arrays.velocity,
        .fitted_velocity_change = {},
        .mass = material_arrays.mass,
        .rest_volume = material_arrays.rest_volume,
        .volume_ratio = material_arrays.volume_ratio,
        .size_level = material_arrays.size_level,
        .ingredient_fractions = {},
        .springy_deformation = {},
        .permanent_volume_change = {},
        .plate_side = {},
    };
    const std::expected<particles::AddParticlesResult, particles::ParticlesFailure> added =
        particles::AddParticles(*particles_try, material_index, new_particles, particles::AddReason::kFromSource);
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

}  // namespace

std::expected<CellEighthParticles, particles::ParticlesFailure> BuildCellEighthParticles(
    RunOn run_on,
    const grid::StaggeredGrid& staggered_grid,
    double z_limit,
    std::span<const particles::MaterialParticlesSettings> materials,
    const grid::StaggeredGrid* grid_on_cpu,
    std::span<const DropShape> drops,
    const EighthJitter& jitter,
    const std::optional<MaterialSplit>& material_split
) {
  return BuildEighthParticles(run_on, staggered_grid, z_limit, materials, grid_on_cpu, drops, jitter, material_split);
}

std::expected<CellEighthParticles, particles::ParticlesFailure> BuildLayeredCellEighthParticles(
    const grid::StaggeredGrid& staggered_grid,
    double z_limit,
    std::span<const particles::MaterialParticlesSettings> materials,
    const MaterialSplit& split
) {
  const std::span<const DropShape> no_drops;
  const EighthJitter no_jitter;
  const std::optional<MaterialSplit> layered_split = split;
  return BuildEighthParticles(
      RunOn::kCpu,
      staggered_grid,
      z_limit,
      materials,
      nullptr,
      no_drops,
      no_jitter,
      layered_split
  );
}

std::uint64_t ComputeRunOnBytesOfSizes(const BufferSizes& sizes) {
  return ComputeRunMemoryBytes(
      BuildPressureMemoryEstimate(sizes, RunOn::kCpu),
      BuildCountsOfSizes(sizes),
      MemoryWhere::kRunOn
  );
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
      ToWord(value.has_surface_curvature),
      ToWord(value.smoothed_centre_shift),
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

namespace {

// The bytes one array takes in a block of run memory: `room` blocks of `places_per_block` values of `value_bytes`
// bytes, rounded up to a piece.
std::size_t ComputePieceBytes(std::uint32_t room, std::size_t places_per_block, std::size_t value_bytes) {
  return ComputeRunMemoryPieceBytes(std::size_t{room} * places_per_block * value_bytes);
}

// The room in blocks that grid values built for `staggered_grid` have: its blocks, and at least 1.
std::uint32_t ComputeRoomOfGrid(const grid::StaggeredGrid& staggered_grid) {
  return std::max<std::uint32_t>(staggered_grid.counts().cell_blocks, 1);
}

// Reserves one CPU block of `byte_count` bytes, as a failure of the grid's kind when it cannot.
std::expected<std::unique_ptr<RunMemory>, grid::GridFailure> BuildCpuRunMemory(std::size_t byte_count) {
  std::expected<RunMemory, BufferError> block = BuildRunMemory(RunOn::kCpu, byte_count);
  if (!block.has_value()) {
    return std::unexpected(grid::GridFailure{.error = grid::GridError::kOutOfMemory, .magnitude = byte_count});
  }
  return std::make_unique<RunMemory>(std::move(*block));
}

// Checks what every builder of this section needs of its grid: it is on the CPU, where the arrays are written.
std::expected<void, grid::GridFailure> CheckGridIsOnCpu(const grid::StaggeredGrid& staggered_grid) {
  if (staggered_grid.run_on() != RunOn::kCpu) {
    return std::unexpected(grid::GridFailure{.error = grid::GridError::kBadInput});
  }
  return {};
}

// Distance in m from `position` to the box [low_corner, high_corner]; the box may have no extent on one axis.
double ComputeDistanceToBox(Vec3 position, Vec3 low_corner, Vec3 high_corner) {
  const Vec3 nearest = {
      .x = std::clamp(position.x, low_corner.x, high_corner.x),
      .y = std::clamp(position.y, low_corner.y, high_corner.y),
      .z = std::clamp(position.z, low_corner.z, high_corner.z),
  };
  return math::Length(position - nearest);
}

}  // namespace

SurfaceDistances SurfaceArrays::distances() const {
  return {
      .at_corners = &stored->at_corners.buffer(),
      .at_centers = &stored->at_centers.buffer(),
      .around_surface_cells = std::span<const DistancesAtCurvaturePoints>(stored->around_surface_cells),
      .grid_version = stored->at_corners.grid_version(),
      .block_count = stored->at_corners.block_count(),
      .material_index = stored->material_index,
      .has_curvature_points = stored->has_curvature_points,
  };
}

namespace {

// For this file only: the one body of BuildSurfaceFromFunction and BuildOneMaterialSurfaceFromFunction.
// `material_index` and `curvature_rule` are what the two public forms differ in.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: a surface tension, a material index and a rule that the two callers pass in this order; the names say
// which is which.
std::expected<SurfaceArrays, grid::GridFailure> BuildSurfaceArrays(
    const grid::StaggeredGrid& staggered_grid,
    SurfaceDistanceFunction distance_to_surface,
    const void* context,
    double surface_tension_max,
    std::uint32_t material_index,
    CurvatureRule curvature_rule
) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  const bool is_tension_valid = std::isfinite(surface_tension_max) && surface_tension_max >= 0.0;
  if (distance_to_surface == nullptr || !is_tension_valid) {
    return std::unexpected(grid::GridFailure{.error = grid::GridError::kBadInput});
  }
  if (const std::expected<void, grid::GridFailure> on_cpu = CheckGridIsOnCpu(staggered_grid); !on_cpu.has_value()) {
    return std::unexpected(on_cpu.error());
  }

  // Step 1: the arrays, in one block of memory that holds both pieces.
  const std::uint32_t room = ComputeRoomOfGrid(staggered_grid);
  const std::size_t byte_count = ComputePieceBytes(room, grid::kCornerPlacesPerBlock, sizeof(double))
      + ComputePieceBytes(room, grid::kCellPlacesPerBlock, sizeof(double));
  std::expected<std::unique_ptr<RunMemory>, grid::GridFailure> run_memory = BuildCpuRunMemory(byte_count);
  if (!run_memory.has_value()) {
    return std::unexpected(run_memory.error());
  }
  std::expected<grid::CornerValues<double>, grid::GridFailure> at_corners =
      grid::BuildCornerValues<double>(staggered_grid, **run_memory);
  if (!at_corners.has_value()) {
    return std::unexpected(at_corners.error());
  }
  std::expected<grid::CellValues<double>, grid::GridFailure> at_centers =
      grid::BuildCellValues<double>(staggered_grid, **run_memory);
  if (!at_centers.has_value()) {
    return std::unexpected(at_centers.error());
  }

  // Step 2: every lattice place and every cell place, from the grid's own position rules.
  const grid::GridTables tables = staggered_grid.tables(RunOn::kCpu);
  const std::size_t corner_place_count = std::size_t{tables.block_count} * grid::kCornerPlacesPerBlock;
  for (std::size_t place = 0; place < corner_place_count; ++place) {
    const Vec3 position =
        grid::ComputeCornerPosition(tables, grid::CornerPlaceIndex{static_cast<std::uint32_t>(place)});
    at_corners->data()[place] = distance_to_surface(position, context);
  }
  const std::size_t cell_place_count = std::size_t{tables.block_count} * grid::kCellPlacesPerBlock;
  for (std::size_t place = 0; place < cell_place_count; ++place) {
    const Vec3 centre = grid::ComputeCellCenter(tables, grid::CellPlaceIndex{static_cast<std::uint32_t>(place)});
    at_centers->data()[place] = distance_to_surface(centre, context);
  }

  SurfaceArrays arrays{
      .run_memory = std::move(*run_memory),
      .stored = std::make_unique<SurfaceArrays::Stored>(SurfaceArrays::Stored{
          .at_corners = std::move(*at_corners),
          .at_centers = std::move(*at_centers),
          .around_surface_cells = {},
          .has_curvature_points = false,
          .material_index = material_index,
      }),
  };
  if (!(surface_tension_max > 0.0)) {
    return arrays;
  }
  arrays.stored->has_curvature_points = true;

  // Step 3: the curvature cells, by the rule of distance_to_surface_steps.h that the caller chose, over the whole grid
  // as the range, and the 18 points of each. The range is the whole grid, so the rule reads only centre distances
  // written in step 2.
  DistanceToSurfaceCall call;
  call.tables = tables;
  call.blocks = staggered_grid.all_blocks();
  call.curvature_rule = curvature_rule;
  call.centre_distance = arrays.stored->at_centers.data();
  for (std::size_t place = 0; place < cell_place_count; ++place) {
    const CurvatureCellResult is_curvature = ComputeIsCurvatureCell(call, place);
    if (is_curvature.error != PressureError::kNone) {
      return std::unexpected(grid::GridFailure{.error = grid::GridError::kInternalFault});
    }
    if (!is_curvature.is_curvature_cell) {
      continue;
    }
    const grid::CellPlaceIndex cell{static_cast<std::uint32_t>(place)};
    const Vec3 centre = grid::ComputeCellCenter(tables, cell);
    const double cell_width =
        grid::ComputeCellWidth(tables.frame, grid::ToSizeLevel(tables, grid::ToCellBlockIndex(cell)));
    // A formula field is capped at 3 widths at the curvature points, as the particle path capped them before it
    // read the smoothed distance, so every curvature test of a formula field keeps its numbers; the centre value is the
    // very double of at_centers, which the crossing's liquid share and the second differences of the curvature read.
    constexpr double kFormulaPointCapInWidths = 3.0;
    const double point_cap = kFormulaPointCapInWidths * cell_width;
    DistancesAtCurvaturePoints entry{
        .cell_index = cell,
        .centre_distance = arrays.stored->at_centers.data()[place],
        .distance = {},
    };
    for (int point = 0; point < kCurvaturePointCount; ++point) {
      const grid::CellCoord offset = ToCurvaturePointOffset(point);
      const Vec3 point_position = {
          .x = centre.x + (static_cast<double>(offset.x) * cell_width),
          .y = centre.y + (static_cast<double>(offset.y) * cell_width),
          .z = centre.z + (static_cast<double>(offset.z) * cell_width),
      };
      entry.distance[point] = std::min(distance_to_surface(point_position, context), point_cap);
    }
    arrays.stored->around_surface_cells.push_back(entry);
  }
  return arrays;
}

}  // namespace

std::expected<SurfaceArrays, grid::GridFailure> BuildSurfaceFromFunction(
    const grid::StaggeredGrid& staggered_grid,
    SurfaceDistanceFunction distance_to_surface,
    const void* context,
    double surface_tension_max
) {
  return BuildSurfaceArrays(
      staggered_grid,
      distance_to_surface,
      context,
      surface_tension_max,
      kAllLiquidMaterials,
      CurvatureRule::kLiquidBesideAir
  );
}

std::expected<SurfaceArrays, grid::GridFailure> BuildOneMaterialSurfaceFromFunction(
    const grid::StaggeredGrid& staggered_grid,
    std::uint32_t material_index,
    SurfaceDistanceFunction distance_to_surface,
    const void* context,
    double surface_tension_max
) {
  if (material_index == kAllLiquidMaterials) {
    return std::unexpected(grid::GridFailure{.error = grid::GridError::kBadInput});
  }
  return BuildSurfaceArrays(
      staggered_grid,
      distance_to_surface,
      context,
      surface_tension_max,
      material_index,
      CurvatureRule::kNearSurface
  );
}

namespace {

// The distance to the oil-over-water scenes' fields, as a SurfaceDistanceFunction. `context` is a `const
// TwoLiquidHeights*`.
struct TwoLiquidHeights {
  double boundary_height = 0;  // m.
  double top_height = 0;  // m.
};

// Water below the boundary: the plane z = boundary_height, negative below it.
double ComputeDistanceToWater(Vec3 position, const void* context) {
  return position.z - static_cast<const TwoLiquidHeights*>(context)->boundary_height;
}

// Oil between the boundary and the top: negative in the layer, positive below it and above it.
double ComputeDistanceToOil(Vec3 position, const void* context) {
  const auto& heights = *static_cast<const TwoLiquidHeights*>(context);
  return std::max(heights.boundary_height - position.z, position.z - heights.top_height);
}

// Both liquids together: the plane z = top_height. The inner boundary is not a surface of the liquid.
double ComputeDistanceToBothLiquids(Vec3 position, const void* context) {
  return position.z - static_cast<const TwoLiquidHeights*>(context)->top_height;
}

}  // namespace

std::expected<TwoLiquidSurfaces, grid::GridFailure>
BuildTwoLiquidSurfaces(const grid::StaggeredGrid& staggered_grid, double boundary_height, double top_height) {
  const bool are_heights_valid =
      std::isfinite(boundary_height) && std::isfinite(top_height) && boundary_height < top_height;
  if (!are_heights_valid) {
    return std::unexpected(grid::GridFailure{.error = grid::GridError::kBadInput});
  }
  constexpr double kSurfaceTensionMax = 1.0;  // N/m: any value above 0 writes the curvature cells.
  const TwoLiquidHeights heights = {.boundary_height = boundary_height, .top_height = top_height};
  std::expected<SurfaceArrays, grid::GridFailure> both =
      BuildSurfaceFromFunction(staggered_grid, ComputeDistanceToBothLiquids, &heights, 0.0);
  if (!both.has_value()) {
    return std::unexpected(both.error());
  }
  std::expected<SurfaceArrays, grid::GridFailure> water =
      BuildOneMaterialSurfaceFromFunction(staggered_grid, 0, ComputeDistanceToWater, &heights, kSurfaceTensionMax);
  if (!water.has_value()) {
    return std::unexpected(water.error());
  }
  std::expected<SurfaceArrays, grid::GridFailure> oil =
      BuildOneMaterialSurfaceFromFunction(staggered_grid, 1, ComputeDistanceToOil, &heights, kSurfaceTensionMax);
  if (!oil.has_value()) {
    return std::unexpected(oil.error());
  }
  return TwoLiquidSurfaces{
      .all_liquids = std::move(*both),
      .low_material = std::move(*water),
      .high_material = std::move(*oil),
  };
}

SolidCoverage SolidArrays::coverage() const {
  return {.distance_to_solid = &stored->distance_to_solid, .solid_normal_velocity = &stored->solid_normal_velocity};
}

std::expected<SolidArrays, grid::GridFailure> BuildSolidFromFunction(
    const grid::StaggeredGrid& staggered_grid,
    SurfaceDistanceFunction distance_to_solid,
    SolidNormalVelocityFunction normal_velocity,
    const void* context
) {
  if (distance_to_solid == nullptr) {
    return std::unexpected(grid::GridFailure{.error = grid::GridError::kBadInput});
  }
  if (const std::expected<void, grid::GridFailure> on_cpu = CheckGridIsOnCpu(staggered_grid); !on_cpu.has_value()) {
    return std::unexpected(on_cpu.error());
  }
  const std::uint32_t room = ComputeRoomOfGrid(staggered_grid);
  const std::size_t byte_count = ComputePieceBytes(room, grid::kCornerPlacesPerBlock, sizeof(double))
      + ComputePieceBytes(room, grid::kFacePlacesPerBlock, sizeof(double));
  std::expected<std::unique_ptr<RunMemory>, grid::GridFailure> run_memory = BuildCpuRunMemory(byte_count);
  if (!run_memory.has_value()) {
    return std::unexpected(run_memory.error());
  }
  std::expected<grid::CornerValues<double>, grid::GridFailure> at_corners =
      grid::BuildCornerValues<double>(staggered_grid, **run_memory);
  if (!at_corners.has_value()) {
    return std::unexpected(at_corners.error());
  }
  std::expected<grid::FaceValues<double>, grid::GridFailure> at_faces =
      grid::BuildFaceValues<double>(staggered_grid, **run_memory);
  if (!at_faces.has_value()) {
    return std::unexpected(at_faces.error());
  }
  const grid::GridTables tables = staggered_grid.tables(RunOn::kCpu);
  const std::size_t corner_place_count = std::size_t{tables.block_count} * grid::kCornerPlacesPerBlock;
  for (std::size_t place = 0; place < corner_place_count; ++place) {
    const Vec3 position =
        grid::ComputeCornerPosition(tables, grid::CornerPlaceIndex{static_cast<std::uint32_t>(place)});
    at_corners->data()[place] = distance_to_solid(position, context);
  }
  const std::size_t face_place_count = std::size_t{tables.block_count} * grid::kFacePlacesPerBlock;
  for (std::size_t place = 0; place < face_place_count; ++place) {
    if (normal_velocity == nullptr) {
      at_faces->data()[place] = 0.0;
      continue;
    }
    const grid::FacePlaceIndex face{static_cast<std::uint32_t>(place)};
    at_faces->data()[place] = normal_velocity(grid::ComputeFacePosition(tables, face), grid::ToAxis(face), context);
  }
  return SolidArrays{
      .run_memory = std::move(*run_memory),
      .stored = std::make_unique<SolidArrays::Stored>(SolidArrays::Stored{
          .distance_to_solid = std::move(*at_corners),
          .solid_normal_velocity = std::move(*at_faces),
      }),
  };
}

double DistanceToOpenTopBox(Vec3 position, const void* context) {
  const contact::DomainBox& box = *static_cast<const contact::DomainBox*>(context);
  const Vec3 low = box.low_corner;
  const Vec3 high = box.high_corner;
  const double to_floor = ComputeDistanceToBox(position, low, {.x = high.x, .y = high.y, .z = low.z});
  const double to_low_x_side = ComputeDistanceToBox(position, low, {.x = low.x, .y = high.y, .z = high.z});
  const double to_high_x_side = ComputeDistanceToBox(position, {.x = high.x, .y = low.y, .z = low.z}, high);
  const double to_low_y_side = ComputeDistanceToBox(position, low, {.x = high.x, .y = low.y, .z = high.z});
  const double to_high_y_side = ComputeDistanceToBox(position, {.x = low.x, .y = high.y, .z = low.z}, high);
  return std::min({to_floor, to_low_x_side, to_high_x_side, to_low_y_side, to_high_y_side});
}

GeometrySnapshot SnapshotArrays::snapshot() const {
  return {
      .cells = &stored->cells,
      .face_pieces = &stored->face_pieces,
      .step_start_time = 0.0,
      .step_duration = step_duration,
      .grid_version = grid_version,
      .lengthened_distance_count = 0,
      .surface_tension_step_limit = std::numeric_limits<double>::infinity(),
      .cell_eighths = nullptr,
      .face_piece_centres = nullptr,
      .step_try = step_try,
      .arrays_step_try = &stored->arrays_step_try,
  };
}

std::expected<SnapshotArrays, grid::GridFailure>
BuildEmptySnapshot(const grid::StaggeredGrid& staggered_grid, double step_duration, std::uint64_t step_try) {
  if (step_try == 0) {
    return std::unexpected(grid::GridFailure{.error = grid::GridError::kBadInput});
  }
  if (const std::expected<void, grid::GridFailure> on_cpu = CheckGridIsOnCpu(staggered_grid); !on_cpu.has_value()) {
    return std::unexpected(on_cpu.error());
  }
  const std::uint32_t room = ComputeRoomOfGrid(staggered_grid);
  const std::size_t byte_count = ComputePieceBytes(room, grid::kCellPlacesPerBlock, sizeof(CellGeometry))
      + ComputePieceBytes(room, grid::kFacePlacesPerBlock, sizeof(FacePieceGeometry));
  std::expected<std::unique_ptr<RunMemory>, grid::GridFailure> run_memory = BuildCpuRunMemory(byte_count);
  if (!run_memory.has_value()) {
    return std::unexpected(run_memory.error());
  }
  std::expected<grid::CellValues<CellGeometry>, grid::GridFailure> cells =
      grid::BuildCellValues<CellGeometry>(staggered_grid, **run_memory);
  if (!cells.has_value()) {
    return std::unexpected(cells.error());
  }
  std::expected<grid::FaceValues<FacePieceGeometry>, grid::GridFailure> face_pieces =
      grid::BuildFaceValues<FacePieceGeometry>(staggered_grid, **run_memory);
  if (!face_pieces.has_value()) {
    return std::unexpected(face_pieces.error());
  }
  const std::size_t cell_place_count = std::size_t{staggered_grid.counts().cell_blocks} * grid::kCellPlacesPerBlock;
  for (std::size_t place = 0; place < cell_place_count; ++place) {
    cells->data()[place] = CellGeometry{.content = CellContent::kSolid};
  }
  const std::size_t face_place_count = std::size_t{staggered_grid.counts().cell_blocks} * grid::kFacePlacesPerBlock;
  for (std::size_t place = 0; place < face_place_count; ++place) {
    face_pieces->data()[place] = FacePieceGeometry{.open_area = 0.0};
  }
  return SnapshotArrays{
      .run_memory = std::move(*run_memory),
      .stored = std::make_unique<SnapshotArrays::Stored>(SnapshotArrays::Stored{
          .cells = std::move(*cells),
          .face_pieces = std::move(*face_pieces),
          .arrays_step_try = step_try,
      }),
      .step_duration = step_duration,
      .step_try = step_try,
      .grid_version = staggered_grid.version(),
  };
}

EquationInputs
EquationSceneArrays::inputs(const grid::StaggeredGrid& staggered_grid, const GeometrySnapshot& geometry) const {
  EquationInputs inputs;
  inputs.grid = &staggered_grid;
  inputs.blocks = staggered_grid.all_blocks();
  inputs.geometry = geometry;
  inputs.velocity_before_pressure = &velocity_before_pressure;
  inputs.mixture_density = &mixture_density;
  inputs.bulk_stiffness = &bulk_stiffness;
  inputs.carried_pressure = &carried_pressure;
  inputs.added_volume_rate = &added_volume_rate;
  inputs.surface_tension_with_air = surface_tension_with_air;
  inputs.material_boundaries = std::span<const MaterialBoundary>(material_boundaries);
  inputs.free_solid_pushes = std::span<const FreeSolidPush>(free_solid_pushes);
  inputs.free_solids = std::span<const FreeSolidInertia>(free_solids);
  inputs.lightest_density = lightest_density;
  return inputs;
}

std::expected<EquationSceneArrays, grid::GridFailure> BuildEquationSceneArrays(
    const grid::StaggeredGrid& staggered_grid
) {
  if (const std::expected<void, grid::GridFailure> on_cpu = CheckGridIsOnCpu(staggered_grid); !on_cpu.has_value()) {
    return std::unexpected(on_cpu.error());
  }
  const std::uint32_t room = ComputeRoomOfGrid(staggered_grid);
  const std::size_t byte_count = ComputePieceBytes(room, grid::kFacePlacesPerBlock, sizeof(double))
      + (4 * ComputePieceBytes(room, grid::kCellPlacesPerBlock, sizeof(double)));
  std::expected<std::unique_ptr<RunMemory>, grid::GridFailure> run_memory = BuildCpuRunMemory(byte_count);
  if (!run_memory.has_value()) {
    return std::unexpected(run_memory.error());
  }
  EquationSceneArrays arrays;
  arrays.run_memory = std::move(*run_memory);
  std::expected<grid::FaceValues<double>, grid::GridFailure> velocity =
      grid::BuildFaceValues<double>(staggered_grid, *arrays.run_memory);
  if (!velocity.has_value()) {
    return std::unexpected(velocity.error());
  }
  arrays.velocity_before_pressure = std::move(*velocity);
  // One loop builds the four cell arrays, in the order of the members after the velocity.
  const std::array<grid::CellValues<double>*, 4> cell_arrays = {
      &arrays.mixture_density,
      &arrays.bulk_stiffness,
      &arrays.carried_pressure,
      &arrays.added_volume_rate,
  };
  const std::array<double, 4> cell_values = {kEquationDensity, std::numeric_limits<double>::infinity(), 0.0, 0.0};
  const std::size_t cell_place_count = std::size_t{staggered_grid.counts().cell_blocks} * grid::kCellPlacesPerBlock;
  for (std::size_t array = 0; array < 4; ++array) {
    std::expected<grid::CellValues<double>, grid::GridFailure> built =
        grid::BuildCellValues<double>(staggered_grid, *arrays.run_memory);
    if (!built.has_value()) {
      return std::unexpected(built.error());
    }
    *cell_arrays[array] = std::move(*built);
    for (std::size_t place = 0; place < cell_place_count; ++place) {
      cell_arrays[array]->data()[place] = cell_values[array];
    }
  }
  const std::size_t face_place_count = std::size_t{staggered_grid.counts().cell_blocks} * grid::kFacePlacesPerBlock;
  for (std::size_t place = 0; place < face_place_count; ++place) {
    arrays.velocity_before_pressure.data()[place] = 0.0;
  }
  return arrays;
}

FreeSolidInertia BuildTurnedBoxInertia() {
  const double cosine = std::numbers::sqrt3 / 2.0;
  const double sine = 0.5;
  const Mat3 turn = {.xx = cosine, .xy = -sine, .xz = 0, .yx = sine, .yy = cosine, .yz = 0, .zx = 0, .zy = 0, .zz = 1};
  const Mat3 principal = {
      .xx = 8.3333e-4,
      .xy = 0,
      .xz = 0,
      .yx = 0,
      .yy = 1.0e-3,
      .yz = 0,
      .zx = 0,
      .zy = 0,
      .zz = 1.2e-3,
  };
  return {.mass = 0.5, .inertia_at_start = turn * principal * math::Transpose(turn)};
}

namespace {

// The cell width of the hydrostatic column and the cells of its two horizontal axes.
constexpr double kColumnCellWidth = 0.05;  // m.
constexpr std::int32_t kColumnCellsPerSide = 4;

// The distance to the surface of the liquid that fills the column, in m: z - H, with H (m) the double behind `context`.
double ComputeDistanceBelowHeight(Vec3 position, const void* context) {
  return position.z - *static_cast<const double*>(context);
}

// The distance, in m, from `position` to the plane x + z = 0.12 + h that bounds the solid of the mixed-size
// scene: (x + z - 0.12 - h) / sqrt(2), negative inside the solid, h (m) the double behind `context`.
double ComputeDistanceToSlantedSolid(Vec3 position, const void* context) {
  const double height_offset = *static_cast<const double*>(context);
  return (position.x + position.z - 0.12 - height_offset) / std::numbers::sqrt2;
}

// The distance to the surface of the mixed-size scene's liquid, in m: z - 0.33 - h, h (m) the double behind `context`.
double ComputeDistanceBelowMixedSurface(Vec3 position, const void* context) {
  return position.z - 0.33 - *static_cast<const double*>(context);
}

BufferSizes BuildSizesOfBlocks(std::uint32_t block_count, CouplingRoom room) {
  return {
      .max_cells = block_count * 64,
      .max_face_pieces = block_count * 240,
      .max_corners = block_count * 125,
      .max_air_pockets = 8,
      .max_free_solids = 3,
      .max_free_solid_pushes = 64,
      .max_direct_solve_values = room.max_direct_solve_values,
      .size_level_count = 1,
      .max_blocking_material_faces = room.max_blocking_material_faces,
      .max_sealed_gas_blobs = room.max_sealed_gas_blobs,
      .max_loaded_blocks = room.max_loaded_blocks,
  };
}

std::unexpected<PressureFailure> BuildFailureOf(PressureError error) {
  return std::unexpected(PressureFailure{.error = error});
}

}  // namespace

std::expected<std::unique_ptr<EquationScene>, PressureFailure>
BuildEquationSceneFromFunctions(grid::TestGrid test_grid, const EquationSceneFunctions& functions, CouplingRoom room) {
  auto scene = std::make_unique<EquationScene>(std::move(test_grid));
  const grid::StaggeredGrid& staggered_grid = scene->test_grid.grid;
  auto surface =
      BuildSurfaceFromFunction(staggered_grid, functions.distance_to_surface, functions.surface_context, 0.0);
  if (!surface.has_value()) {
    return std::unexpected(ToPressureFailure(surface.error()));
  }
  scene->surface = std::move(*surface);
  auto solid = BuildSolidFromFunction(
      staggered_grid,
      functions.distance_to_solid,
      functions.solid_normal_velocity,
      functions.solid_context
  );
  if (!solid.has_value()) {
    return std::unexpected(ToPressureFailure(solid.error()));
  }
  scene->solid = std::move(*solid);
  auto held = BuildHeldPressureBuffers(BuildSizesOfBlocks(staggered_grid.counts().cell_blocks, room), RunOn::kCpu);
  if (!held.has_value()) {
    return std::unexpected(held.error());
  }
  scene->held = std::move(*held);
  const LiquidSurfaceInputs surface_inputs = {
      .grid = &staggered_grid,
      .blocks = staggered_grid.all_blocks(),
      .distance_to_surface = scene->surface.distances(),
      .solids = scene->solid.coverage(),
      .step_start_time = 0.0,
      .step_duration = kEquationStepDuration,
      .step_try = kEquationStepTry,
  };
  const std::expected<GeometrySnapshot, PressureFailure> geometry =
      FindLiquidSurface(surface_inputs, *scene->held.buffers);
  if (!geometry.has_value()) {
    return std::unexpected(geometry.error());
  }
  scene->geometry = *geometry;
  if (room.max_loaded_blocks > 0) {
    // The geometry is whole in the batched layout too; the batches are cut for the grid once, here.
    const std::expected<void, PressureFailure> cut =
        ApplySolveBatches(staggered_grid, *FindMutableSolveBatches(*scene->held.buffers));
    if (!cut.has_value()) {
      return std::unexpected(cut.error());
    }
  }
  auto arrays = BuildEquationSceneArrays(staggered_grid);
  if (!arrays.has_value()) {
    return std::unexpected(ToPressureFailure(arrays.error()));
  }
  scene->arrays = std::move(*arrays);
  return scene;
}

namespace {

// BuildEquationSceneFromFunctions with a solid that has no velocity.
std::expected<std::unique_ptr<EquationScene>, PressureFailure> BuildEquationScene(
    grid::TestGrid test_grid,
    SurfaceDistanceFunction distance_to_surface,
    const void* surface_context,
    SurfaceDistanceFunction distance_to_solid,
    const void* solid_context,
    CouplingRoom room = {}
) {
  return BuildEquationSceneFromFunctions(
      std::move(test_grid),
      {
          .distance_to_surface = distance_to_surface,
          .surface_context = surface_context,
          .distance_to_solid = distance_to_solid,
          .solid_normal_velocity = nullptr,
          .solid_context = solid_context,
      },
      room
  );
}

}  // namespace

std::expected<std::unique_ptr<EquationScene>, PressureFailure>
BuildHydrostaticColumn(RunOn run_on, std::int32_t layer_count, CouplingRoom room) {
  if (layer_count < 1) {
    return BuildFailureOf(PressureError::kBadInput);
  }
  auto built_grid = BuildBoxGrid(
      run_on,
      {.x = 0.0, .y = 0.0, .z = 0.0},
      kColumnCellWidth,
      {.x = kColumnCellsPerSide, .y = kColumnCellsPerSide, .z = layer_count}
  );
  if (!built_grid.has_value()) {
    return std::unexpected(ToPressureFailure(built_grid.error()));
  }
  if (run_on != RunOn::kCpu) {
    return BuildFailureOf(PressureError::kRunOnCallFailed);
  }
  // The planes of the grid: k widths from the origin, the same product the grid's corners use.
  const double width_of_box = kColumnCellsPerSide * kColumnCellWidth;
  const double height_of_box = static_cast<double>(layer_count) * kColumnCellWidth;
  const contact::DomainBox box = {
      .low_corner = {.x = 0.0, .y = 0.0, .z = 0.0},
      .high_corner = {.x = width_of_box, .y = width_of_box, .z = height_of_box},
  };
  auto scene = BuildEquationScene(
      std::move(*built_grid),
      ComputeDistanceBelowHeight,
      &height_of_box,
      DistanceToOpenTopBox,
      &box,
      room
  );
  if (!scene.has_value()) {
    return scene;
  }
  const grid::StaggeredGrid& staggered_grid = (*scene)->test_grid.grid;
  const std::size_t face_place_count = std::size_t{staggered_grid.counts().cell_blocks} * grid::kFacePlacesPerBlock;
  for (std::size_t place = 0; place < face_place_count; ++place) {
    const grid::FacePlaceIndex face{static_cast<std::uint32_t>(place)};
    if (grid::ToAxis(face) == Axis::kZ) {
      (*scene)->arrays.velocity_before_pressure.data()[place] = -kEquationGravity * kEquationStepDuration;
    }
  }
  return scene;
}

namespace {

// The distance to the solids of the one-cell scene, in m: 1 everywhere, so no solid blocks any face piece.
double ComputeDistanceToNoSolid(Vec3 /*position*/, const void* /*context*/) {
  return 1.0;
}

}  // namespace

std::expected<std::unique_ptr<EquationScene>, PressureFailure> BuildOneCellScene(RunOn run_on) {
  auto built_grid = BuildBoxGrid(run_on, {.x = 0.0, .y = 0.0, .z = 0.0}, 1.0, {.x = 1, .y = 1, .z = 1});
  if (!built_grid.has_value()) {
    return std::unexpected(ToPressureFailure(built_grid.error()));
  }
  if (run_on != RunOn::kCpu) {
    return BuildFailureOf(PressureError::kRunOnCallFailed);
  }
  // The liquid surface is the plane z = 2 m, above the cell: the cell is full of liquid.
  const double surface_height = 2.0;
  return BuildEquationScene(
      std::move(*built_grid),
      ComputeDistanceBelowHeight,
      &surface_height,
      ComputeDistanceToNoSolid,
      nullptr
  );
}

std::expected<std::unique_ptr<EquationScene>, PressureFailure>
BuildMixedSizeScene(RunOn run_on, grid::CellCoord big_cell_count, double height_offset, CouplingRoom room) {
  const bool is_count_valid = big_cell_count.x >= 1 && big_cell_count.y >= 1 && big_cell_count.z >= 1;
  if (!is_count_valid || !std::isfinite(height_offset)) {
    return BuildFailureOf(PressureError::kBadInput);
  }
  const contact::DomainBox split_box = {
      .low_corner = {.x = 0.2, .y = 0.2, .z = 0.2},
      .high_corner = {.x = 0.4, .y = 0.4, .z = 0.4 + height_offset},
  };
  auto built_grid = BuildTwoLevelGrid(run_on, {.x = 0.0, .y = 0.0, .z = 0.0}, 0.05, big_cell_count, split_box);
  if (!built_grid.has_value()) {
    return std::unexpected(ToPressureFailure(built_grid.error()));
  }
  if (run_on != RunOn::kCpu) {
    return BuildFailureOf(PressureError::kRunOnCallFailed);
  }
  auto scene = BuildEquationScene(
      std::move(*built_grid),
      ComputeDistanceBelowMixedSurface,
      &height_offset,
      ComputeDistanceToSlantedSolid,
      &height_offset,
      room
  );
  if (!scene.has_value()) {
    return scene;
  }
  EquationScene& built = **scene;
  built.arrays.free_solids.push_back(BuildTurnedBoxInertia());
  // The 3 hand pushes: the equation index of a cell is the count of liquid cells before it. The cells the solid cuts
  // come first; when fewer than 3 are cut, the first liquid cells fill the rest.
  const grid::StaggeredGrid& staggered_grid = built.test_grid.grid;
  const grid::GridTables tables = staggered_grid.tables(RunOn::kCpu);
  const CellGeometry* cells = built.geometry.cells->data();
  const std::size_t cell_place_count = std::size_t{tables.block_count} * grid::kCellPlacesPerBlock;
  std::vector<std::uint32_t> cut_equations;
  std::vector<std::uint32_t> other_equations;
  std::uint32_t equation_index = 0;
  for (std::size_t place = 0; place < cell_place_count; ++place) {
    if (cells[place].content != CellContent::kLiquid) {
      continue;
    }
    const grid::CellPlaceIndex cell{static_cast<std::uint32_t>(place)};
    const double cell_width =
        grid::ComputeCellWidth(tables.frame, grid::ToSizeLevel(tables, grid::ToCellBlockIndex(cell)));
    const double cell_volume = cell_width * cell_width * cell_width;
    // The volumes are sums over tetrahedra, so a cell the solid does not touch can differ from w^3 in the last bits.
    const bool is_cut = cells[place].open_volume < cell_volume * (1.0 - 1e-9);
    (is_cut ? cut_equations : other_equations).push_back(equation_index);
    ++equation_index;
  }
  // At most 3 pushes: the cells the solid crosses first, then the other liquid cells, each list in ascending equation
  // index.
  constexpr std::size_t kPushCount = 3;
  std::vector<std::uint32_t> pushed_equations;
  pushed_equations.reserve(kPushCount);
  for (const std::uint32_t equation : cut_equations) {
    if (pushed_equations.size() < kPushCount) {
      pushed_equations.push_back(equation);
    }
  }
  for (const std::uint32_t equation : other_equations) {
    if (pushed_equations.size() < kPushCount) {
      pushed_equations.push_back(equation);
    }
  }
  std::ranges::sort(pushed_equations);
  const std::size_t push_count = pushed_equations.size();
  for (std::size_t push = 0; push < push_count; ++push) {
    const auto scale = static_cast<double>(push + 1);
    built.arrays.free_solid_pushes.push_back({
        .solid_index = 0,
        .equation_index = pushed_equations[push],
        .force_per_pressure = {.x = 0.01 * scale, .y = 0.0, .z = 0.02},
        .torque_per_pressure = {.x = 0.0, .y = 0.001 * scale, .z = 0.0},
    });
  }
  return scene;
}

namespace {

// For this file only: the face piece of the cell at `cell_place` on `axis` whose high cell is `high_cell` (kNoIndex
// when the piece reaches the grid's edge on the low side, and so has no low cell). kNoIndex when the cell has none.
grid::FacePlaceIndex FindPieceOfCellByHighCell(
    const grid::GridTables& tables,
    grid::CellPlaceIndex cell_place,
    Axis axis,
    grid::CellPlaceIndex high_cell
) {
  const grid::CellFacePieces pieces = grid::FindFacePieces(tables, cell_place);
  for (int piece = 0; piece < pieces.count; ++piece) {
    const grid::FacePlaceIndex face = pieces.faces[piece];
    if (grid::ToAxis(face) == axis && grid::FindCellHigh(tables, face).value == high_cell.value) {
      return face;
    }
  }
  return grid::FacePlaceIndex{grid::kNoIndex};
}

// The values of the hand-written face pieces of the two-cell fixtures (see BuildTwoCellFixture).
constexpr double kTwoCellInterfaceDistance = 0.75;  // m: half of L (0.5) plus half of S (0.25).
constexpr double kTwoCellOutletDistance = 0.25;  // m: half of S.
constexpr double kTwoCellSurfaceTension = 0.5;  // N/m.
constexpr double kTwoCellOutletCurvature = 2.0;  // 1/m: sigma x curvature = 1 Pa, the reference pressure of the outlet.

}  // namespace

namespace {

// For this file only: writes the hand-written geometry of a two-cell fixture into the arrays of `built`: every active
// cell is `other_content` with no open face piece, L and S hold liquid, and the three face pieces and the rates are the
// values of the fixture. `result` holds the places of L and S; the places of the pieces are written to it. The L-S
// piece is the one of L on `large_small_axis` whose high cell is S.
std::expected<void, PressureFailure> ApplyTwoCellGeometry(
    EquationScene& built,
    TwoCellFixture& result,
    int fixture,
    Axis large_small_axis,
    CellContent other_content
) {
  const grid::GridTables tables = built.test_grid.grid.tables(RunOn::kCpu);
  PressureArrays& arrays = ToPressureArrays(*built.held.buffers);
  // Every active cell has no open face piece; L and S are written below.
  const std::size_t cell_place_count = std::size_t{tables.block_count} * grid::kCellPlacesPerBlock;
  const bool is_other_air = other_content == CellContent::kAir;
  for (std::size_t place = 0; place < cell_place_count; ++place) {
    if (tables.cell_states[place] != grid::CellState::kActive) {
      continue;
    }
    const grid::CellPlaceIndex cell{static_cast<std::uint32_t>(place)};
    const double width = grid::ComputeCellWidth(tables.frame, grid::ToSizeLevel(tables, grid::ToCellBlockIndex(cell)));
    const double volume = width * width * width;
    arrays.cell_geometry.data()[place] = CellGeometry{
        .distance_to_surface = 1.0,
        .filled_volume = 0.0,
        .air_volume = is_other_air ? volume : 0.0,
        .open_volume = is_other_air ? volume : 0.0,
        .surface_curvature = 0.0,
        .content = other_content,
    };
  }
  arrays.cell_geometry.data()[result.large_cell.value] = CellGeometry{
      .distance_to_surface = -0.5,
      .filled_volume = 1.0,
      .air_volume = 0.0,
      .open_volume = 1.0,
      .surface_curvature = 0.0,
      .content = CellContent::kLiquid,
  };
  arrays.cell_geometry.data()[result.small_cell.value] = CellGeometry{
      .distance_to_surface = -0.25,
      .filled_volume = 0.125,
      .air_volume = 0.0,
      .open_volume = 0.125,
      .surface_curvature = kTwoCellOutletCurvature,
      .content = CellContent::kLiquid,
  };
  const std::size_t face_place_count = std::size_t{tables.block_count} * grid::kFacePlacesPerBlock;
  for (std::size_t place = 0; place < face_place_count; ++place) {
    arrays.face_piece_geometry.data()[place] = FacePieceGeometry{};
  }
  const bool is_first = fixture == 1;
  result.large_small_face = FindPieceOfCellByHighCell(tables, result.large_cell, large_small_axis, result.small_cell);
  result.outlet_face = FindPieceOfCellByHighCell(tables, result.small_cell, Axis::kY, result.small_cell);
  if (result.large_small_face.value == grid::kNoIndex || result.outlet_face.value == grid::kNoIndex) {
    return BuildFailureOf(PressureError::kInternalFault);
  }
  arrays.face_piece_geometry.data()[result.large_small_face.value] = FacePieceGeometry{
      .open_area = is_first ? 0.25 : 0.125,
      .air_open_area = 0.0,
      .solid_volume_rate = is_first ? 0.0 : 0.0625,
      .pressure_distance = kTwoCellInterfaceDistance,
      .liquid_share = 1.0,
      .ends = FacePieceEnds::kLiquidToLiquid,
  };
  arrays.face_piece_geometry.data()[result.outlet_face.value] = FacePieceGeometry{
      .open_area = is_first ? 0.125 : 0.25,
      .air_open_area = is_first ? 0.125 : 0.25,
      .solid_volume_rate = is_first ? 0.0625 : 0.0,
      .pressure_distance = kTwoCellOutletDistance,
      .liquid_share = 1.0,
      .ends = FacePieceEnds::kLiquidToAir,
  };
  if (is_first) {
    // The low X piece of L reaches the grid's edge: its high cell is L.
    result.closed_low_x_face = FindPieceOfCellByHighCell(tables, result.large_cell, Axis::kX, result.large_cell);
    if (result.closed_low_x_face.value == grid::kNoIndex) {
      return BuildFailureOf(PressureError::kInternalFault);
    }
    arrays.face_piece_geometry.data()[result.closed_low_x_face.value] = FacePieceGeometry{
        .open_area = 0.0,
        .air_open_area = 0.0,
        .solid_volume_rate = 0.125,
        .pressure_distance = 0.5,
        .liquid_share = 1.0,
        .ends = FacePieceEnds::kLiquidToSolid,
    };
  } else {
    built.arrays.added_volume_rate.data()[result.large_cell.value] = 0.09375;
  }
  built.geometry.step_duration = 1.0;
  built.arrays.surface_tension_with_air = kTwoCellSurfaceTension;
  built.arrays.lightest_density = 1.0;
  for (std::size_t place = 0; place < cell_place_count; ++place) {
    built.arrays.mixture_density.data()[place] = 1.0;
  }
  return {};
}

}  // namespace

std::expected<TwoCellFixture, PressureFailure> BuildTwoCellFixture(int fixture) {
  if (fixture != 1 && fixture != 2) {
    return BuildFailureOf(PressureError::kBadInput);
  }
  const contact::DomainBox split_box = {
      .low_corner = {.x = 1.0, .y = 0.0, .z = 0.0},
      .high_corner = {.x = 2.0, .y = 1.0, .z = 1.0},
  };
  auto built_grid =
      BuildTwoLevelGrid(RunOn::kCpu, {.x = 0.0, .y = 0.0, .z = 0.0}, 0.5, {.x = 2, .y = 1, .z = 1}, split_box);
  if (!built_grid.has_value()) {
    return std::unexpected(ToPressureFailure(built_grid.error()));
  }
  const double surface_height = 2.0;
  auto scene = BuildEquationScene(
      std::move(*built_grid),
      ComputeDistanceBelowHeight,
      &surface_height,
      ComputeDistanceToNoSolid,
      nullptr
  );
  if (!scene.has_value()) {
    return std::unexpected(scene.error());
  }
  EquationScene& built = **scene;
  const grid::GridTables tables = built.test_grid.grid.tables(RunOn::kCpu);
  TwoCellFixture result;
  result.large_cell = grid::FindCellPlace(tables, grid::ToCellId(grid::SizeLevel{0}, {.x = 0, .y = 0, .z = 0}));
  result.small_cell = grid::FindCellPlace(tables, grid::ToCellId(grid::SizeLevel{1}, {.x = 2, .y = 0, .z = 0}));
  if (result.large_cell.value == grid::kNoIndex || result.small_cell.value == grid::kNoIndex) {
    return BuildFailureOf(PressureError::kInternalFault);
  }
  if (const std::expected<void, PressureFailure> applied =
          ApplyTwoCellGeometry(built, result, fixture, Axis::kX, CellContent::kAir);
      !applied.has_value()) {
    return std::unexpected(applied.error());
  }
  result.scene = std::move(*scene);
  return result;
}

std::expected<TwoCellFixture, PressureFailure> BuildTwoCellFixtureInTallGrid(int fixture, CouplingRoom room) {
  if (fixture != 1 && fixture != 2) {
    return BuildFailureOf(PressureError::kBadInput);
  }
  auto built_grid = BuildTallBoxGrid(RunOn::kCpu, 1.0, {.x = 4, .y = 4, .z = 32});
  if (!built_grid.has_value()) {
    return std::unexpected(ToPressureFailure(built_grid.error()));
  }
  const double surface_height = 2.0;
  auto scene = BuildEquationScene(
      std::move(*built_grid),
      ComputeDistanceBelowHeight,
      &surface_height,
      ComputeDistanceToNoSolid,
      nullptr,
      room
  );
  if (!scene.has_value()) {
    return std::unexpected(scene.error());
  }
  EquationScene& built = **scene;
  const grid::GridTables tables = built.test_grid.grid.tables(RunOn::kCpu);
  // L is the cell at z 3 and S the cell on top of it, at z 4: they lie in two cell blocks, so a cut into batches of one
  // block puts them in two batches. Both touch the grid's edge at x 0 and y 0, where the closed piece of L and the
  // outlet piece of S are.
  TwoCellFixture result;
  result.large_cell = grid::FindCellPlace(tables, grid::ToCellId(grid::SizeLevel{0}, {.x = 0, .y = 0, .z = 3}));
  result.small_cell = grid::FindCellPlace(tables, grid::ToCellId(grid::SizeLevel{0}, {.x = 0, .y = 0, .z = 4}));
  if (result.large_cell.value == grid::kNoIndex || result.small_cell.value == grid::kNoIndex) {
    return BuildFailureOf(PressureError::kInternalFault);
  }
  if (const std::expected<void, PressureFailure> applied =
          ApplyTwoCellGeometry(built, result, fixture, Axis::kZ, CellContent::kSolid);
      !applied.has_value()) {
    return std::unexpected(applied.error());
  }
  result.scene = std::move(*scene);
  return result;
}

std::vector<BlockingMaterialFace> BuildBlockingMaterialFacesForTest(
    const grid::StaggeredGrid& staggered_grid,
    const GeometrySnapshot& snapshot,
    double face_mass,
    double velocity
) {
  std::vector<BlockingMaterialFace> faces;
  if (snapshot.cells == nullptr || snapshot.face_pieces == nullptr || !CheckGridIsOnCpu(staggered_grid).has_value()) {
    return faces;
  }
  const grid::GridTables tables = staggered_grid.tables(RunOn::kCpu);
  const std::size_t face_place_count = std::size_t{staggered_grid.counts().cell_blocks} * grid::kFacePlacesPerBlock;
  for (std::size_t place = 0; place < face_place_count; ++place) {
    const grid::FacePlaceIndex face{static_cast<std::uint32_t>(place)};
    const bool is_z_piece_between_cells =
        tables.face_piece_kinds[place] == grid::FacePieceKind::kBetweenCells && grid::ToAxis(face) == Axis::kZ;
    if (!is_z_piece_between_cells || snapshot.face_pieces->data()[place].open_area > 0.0) {
      continue;
    }
    const CellContent low_content = snapshot.cells->data()[grid::FindCellLow(tables, face).value].content;
    const CellContent high_content = snapshot.cells->data()[grid::FindCellHigh(tables, face).value].content;
    const bool is_liquid_beside_solid = (low_content == CellContent::kLiquid && high_content == CellContent::kSolid)
        || (low_content == CellContent::kSolid && high_content == CellContent::kLiquid);
    if (!is_liquid_beside_solid) {
      continue;
    }
    faces.push_back({
        .face_piece_index = face,
        .material_set = 0,
        .blocked_area = grid::ComputeFaceArea(tables, face),
        .face_mass = face_mass,
        .velocity_before_pressure = velocity,
        .coverage_volume_rate = 0.0,
    });
  }
  return faces;
}

namespace {

// For this file only: the largest absolute value of `values`, or 0 for none.
double FindLargestMagnitude(const std::vector<double>& values) {
  double largest = 0.0;
  for (const double value : values) {
    largest = std::max(largest, std::abs(value));
  }
  return largest;
}

// For this file only: checks that each value of `actual` is within `bound` of the value of `expected` at its place,
// with the same size, and names the largest difference when one is not.
void CheckWithinBound(
    const std::vector<double>& actual,
    const std::vector<double>& expected,
    double bound,
    const char* name
) {
  ASSERT_EQ(actual.size(), expected.size()) << name;
  double largest_difference = 0.0;
  std::size_t place_of_largest = 0;
  for (std::size_t place = 0; place < actual.size(); ++place) {
    const double difference = std::abs(actual[place] - expected[place]);
    if (!(difference <= largest_difference)) {
      largest_difference = difference;
      place_of_largest = place;
    }
  }
  EXPECT_LE(largest_difference, bound) << name << " place " << place_of_largest << ": " << actual[place_of_largest]
                                       << " against " << expected[place_of_largest];
}

// For this file only: whether two lists of doubles hold the same bits.
bool ComputeAreSameBits(const std::vector<double>& left, const std::vector<double>& right) {
  if (left.size() != right.size()) {
    return false;
  }
  for (std::size_t place = 0; place < left.size(); ++place) {
    if (std::bit_cast<std::uint64_t>(left[place]) != std::bit_cast<std::uint64_t>(right[place])) {
      return false;
    }
  }
  return true;
}

// For this file only: how many times the largest layer the loaded pieces of the batched runs hold.
constexpr std::array<std::uint32_t, 3> kLoadedBlocksInLayers = {3, 5, 7};

}  // namespace

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
void CheckSameBatchedRun(const SolvedScene& actual, const SolvedScene& expected) {
  EXPECT_EQ(actual.discrete_words, expected.discrete_words);
  EXPECT_TRUE(ComputeAreSameBits(actual.pressure, expected.pressure));
  EXPECT_TRUE(ComputeAreSameBits(actual.velocity_after_pressure, expected.velocity_after_pressure));
  EXPECT_TRUE(ComputeAreSameBits(actual.material_velocity_after_pressure, expected.material_velocity_after_pressure));
  EXPECT_TRUE(ComputeAreSameBits(actual.sealed_gas_pressure, expected.sealed_gas_pressure));
  EXPECT_TRUE(ComputeAreSameBits(actual.blob_pressure_offsets, expected.blob_pressure_offsets));
  EXPECT_EQ(
      std::bit_cast<std::uint64_t>(actual.max_volume_error_rate),
      std::bit_cast<std::uint64_t>(expected.max_volume_error_rate)
  );
  EXPECT_EQ(actual.iteration_count, expected.iteration_count);
}

void CheckWithinBatchedTolerance(
    const SolvedScene& batched,
    const SolvedScene& one_piece,
    const BatchedTolerance& tolerance
) {
  const double largest_velocity = std::max(
      FindLargestMagnitude(one_piece.velocity_after_pressure),
      FindLargestMagnitude(one_piece.material_velocity_after_pressure)
  );
  const double velocity_bound =
      (2.0 * tolerance.max_volume_error_rate * tolerance.cell_width) + (1e-9 * largest_velocity);
  const double pressure_bound =
      velocity_bound * tolerance.face_density * tolerance.pressure_distance / tolerance.step_duration;
  EXPECT_EQ(batched.discrete_words, one_piece.discrete_words);
  CheckWithinBound(batched.velocity_after_pressure, one_piece.velocity_after_pressure, velocity_bound, "velocity");
  CheckWithinBound(
      batched.material_velocity_after_pressure,
      one_piece.material_velocity_after_pressure,
      velocity_bound,
      "material velocity"
  );
  CheckWithinBound(batched.pressure, one_piece.pressure, pressure_bound, "pressure");
  CheckWithinBound(batched.sealed_gas_pressure, one_piece.sealed_gas_pressure, pressure_bound, "sealed gas pressure");
}

void CompareBatchedWithOnePiece(
    const SceneSolver& solve_scene,
    std::uint32_t blocks_in_largest_layer,
    const BatchedTolerance& tolerance
) {
  const std::optional<SolvedScene> one_piece = solve_scene(0);
  ASSERT_TRUE(one_piece.has_value()) << "the run in one piece failed";
  std::vector<SolvedScene> batched_runs;
  for (const std::uint32_t layers : kLoadedBlocksInLayers) {
    const std::uint32_t loaded_blocks = layers * blocks_in_largest_layer;
    SCOPED_TRACE(loaded_blocks);
    const std::optional<SolvedScene> batched = solve_scene(loaded_blocks);
    ASSERT_TRUE(batched.has_value()) << "the run in batches failed with a loaded piece of " << loaded_blocks;
    CheckWithinBatchedTolerance(*batched, *one_piece, tolerance);
    batched_runs.push_back(*batched);
  }
  for (std::size_t run = 1; run < batched_runs.size(); ++run) {
    SCOPED_TRACE(run);
    CheckSameBatchedRun(batched_runs[run], batched_runs[0]);
  }
}

}  // namespace fluidity::pressure
