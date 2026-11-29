#include "fluidity/particles/testing/particles_support.h"

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <memory>
#include <span>
#include <utility>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/mat3.h"
#include "fluidity/base/memory_count.h"
#include "fluidity/base/run_memory.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/find_cell_at.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/particles/add_particles.h"
#include "fluidity/particles/adjust_particle_count.h"
#include "fluidity/particles/group_particles_by_block.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particle_memory_estimate.h"
#include "fluidity/particles/particles.h"
#include "fluidity/particles/particles_error.h"
#include "fluidity/particles/particles_try.h"

namespace fluidity::particles {
namespace {

// The cells of a box of size-level-0 cells, one range per axis, inclusive on both ends.
struct BigCellBox {
  int x_first;
  int x_last;
  int y_first;
  int y_last;
  int z_first;
  int z_last;
};

grid::CellId ToBigCell(int x, int y, int z) {
  return grid::ToCellId(grid::SizeLevel{0}, {.x = x, .y = y, .z = z});
}

// Whether the big cell {x, y, z} lies in the box.
bool ComputeIsInBox(const BigCellBox& box, const grid::CellCoord& coord) {
  return coord.x >= box.x_first && coord.x <= box.x_last && coord.y >= box.y_first && coord.y <= box.y_last
      && coord.z >= box.z_first && coord.z <= box.z_last;
}

// Adds the 8 small cells of a cell to the list.
void ApplySplitCell(grid::CellId cell, std::vector<grid::CellId>& cells) {
  for (int cell_eighth = 0; cell_eighth < 8; ++cell_eighth) {
    cells.push_back(grid::ComputeSmallCell(cell, cell_eighth));
  }
}

// The size-level-0 cells of the domain 0..x_last, 0..y_last, 0..z_last in the fixed loops z, y, x, with the cells
// of `split_box` replaced by their 8 small cells and, for `second_split_box`, the small cells of those cells whose
// big cell lies in it replaced again by their own 8 small cells. The list is in no particular order for the grid.
std::vector<grid::CellId>
BuildCells(const grid::CellCoord& domain_last, const BigCellBox& split_box, const BigCellBox& second_split_box) {
  std::vector<grid::CellId> cells;
  for (int z = 0; z <= domain_last.z; ++z) {
    for (int y = 0; y <= domain_last.y; ++y) {
      for (int x = 0; x <= domain_last.x; ++x) {
        const grid::CellId big_cell = ToBigCell(x, y, z);
        const grid::CellCoord coord{.x = x, .y = y, .z = z};
        if (!ComputeIsInBox(split_box, coord)) {
          cells.push_back(big_cell);
          continue;
        }
        if (!ComputeIsInBox(second_split_box, coord)) {
          ApplySplitCell(big_cell, cells);
          continue;
        }
        for (int cell_eighth = 0; cell_eighth < 8; ++cell_eighth) {
          ApplySplitCell(grid::ComputeSmallCell(big_cell, cell_eighth), cells);
        }
      }
    }
  }
  return cells;
}

constexpr BigCellBox kNoBox{.x_first = 1, .x_last = 0, .y_first = 1, .y_last = 0, .z_first = 1, .z_last = 0};
constexpr grid::CellCoord kDomainLast{.x = 15, .y = 7, .z = 7};

std::expected<grid::TestGrid, grid::GridFailure>
BuildGridOfCells(const std::vector<grid::CellId>& cells, grid::GridVersion version, RunOn run_on) {
  const grid::GridInputs inputs{.frame = BuildTestFrame(), .active_cells = cells, .version = version};
  return grid::BuildTestGrid(inputs, {.max_cell_blocks = kTestGridCellBlocks, .run_on = run_on});
}

// A liquid-like particle of one cell: size level of the cell, mass and rest volume of the cell at density 1.
TestParticle BuildParticleOfCell(Vec3 position, int cell_size_level) {
  const double cell_width = 1.0 / std::ldexp(1.0, cell_size_level);
  const double cell_volume = cell_width * cell_width * cell_width;
  return {
      .position = position,
      .size_level = static_cast<ParticleSizeLevel>(cell_size_level),
      .mass = cell_volume,
      .rest_volume = cell_volume,
  };
}

// One of the chosen cells of BuildSideAndStepPositions, with the size level and coordinate that name it.
struct ChosenCell {
  int cell_size_level;
  grid::CellCoord cell_coord;
};

constexpr std::array<ChosenCell, 8> kChosenCells{
    {
        {.cell_size_level = 1, .cell_coord = {.x = 8, .y = 6, .z = 6}},
        {.cell_size_level = 1, .cell_coord = {.x = 4, .y = 6, .z = 6}},
        {.cell_size_level = 1, .cell_coord = {.x = 24, .y = 6, .z = 6}},
        {.cell_size_level = 1, .cell_coord = {.x = 20, .y = 6, .z = 6}},
        {.cell_size_level = 2, .cell_coord = {.x = 16, .y = 12, .z = 12}},
        {.cell_size_level = 2, .cell_coord = {.x = 8, .y = 12, .z = 12}},
        {.cell_size_level = 0, .cell_coord = {.x = 4, .y = 1, .z = 1}},
        {.cell_size_level = 1, .cell_coord = {.x = 8, .y = 1, .z = 1}},
    },
};

// The point one std::nextafter step below `point` on the axis (0 x, 1 y, 2 z).
Vec3 ComputeStepBelow(Vec3 point, std::size_t axis) {
  constexpr double kLowest = -std::numeric_limits<double>::infinity();
  if (axis == 0) {
    point.x = std::nextafter(point.x, kLowest);
  } else if (axis == 1) {
    point.y = std::nextafter(point.y, kLowest);
  } else {
    point.z = std::nextafter(point.z, kLowest);
  }
  return point;
}

bool ComputeIsActive(const grid::GridTables& tables, grid::CellId cell) {
  const grid::CellPlaceIndex place = grid::FindCellPlace(tables, cell);
  return place.value != grid::kNoIndex && tables.cell_states[place.value] == grid::CellState::kActive;
}

void WriteWords(const Vec3& value, std::vector<std::uint64_t>& words) {
  words.push_back(std::bit_cast<std::uint64_t>(value.x));
  words.push_back(std::bit_cast<std::uint64_t>(value.y));
  words.push_back(std::bit_cast<std::uint64_t>(value.z));
}

void WriteWords(const Mat3& value, std::vector<std::uint64_t>& words) {
  for (const double entry :
       {value.xx, value.xy, value.xz, value.yx, value.yy, value.yz, value.zx, value.zy, value.zz}) {
    words.push_back(std::bit_cast<std::uint64_t>(entry));
  }
}

}  // namespace

std::uint64_t ComputeNext(SplitMix64& generator) {
  generator.state += 0x9e3779b97f4a7c15ULL;
  std::uint64_t mixed = generator.state;
  mixed = (mixed ^ (mixed >> 30U)) * 0xbf58476d1ce4e5b9ULL;
  mixed = (mixed ^ (mixed >> 27U)) * 0x94d049bb133111ebULL;
  return mixed ^ (mixed >> 31U);
}

double ComputeNextUnitDouble(SplitMix64& generator) {
  return grid::ToUnitDouble(ComputeNext(generator));
}

grid::GridFrame BuildTestFrame() {
  return {
      .origin = {.x = 0, .y = 0, .z = 0},
      .biggest_cell_width = 1.0,
      .size_level_count = kTestSizeLevelCount,
  };
}

std::expected<grid::TestGrid, grid::GridFailure> BuildBigCellsGrid(grid::GridVersion version, RunOn run_on) {
  return BuildGridOfCells(BuildCells(kDomainLast, kNoBox, kNoBox), version, run_on);
}

std::expected<grid::TestGrid, grid::GridFailure> BuildCentreSplitGrid(grid::GridVersion version, RunOn run_on) {
  const BigCellBox split_box{.x_first = 2, .x_last = 5, .y_first = 2, .y_last = 5, .z_first = 2, .z_last = 5};
  return BuildGridOfCells(BuildCells(kDomainLast, split_box, kNoBox), version, run_on);
}

std::expected<grid::TestGrid, grid::GridFailure> BuildFarSplitGrid(grid::GridVersion version, RunOn run_on) {
  const BigCellBox split_box{.x_first = 10, .x_last = 13, .y_first = 2, .y_last = 5, .z_first = 2, .z_last = 5};
  return BuildGridOfCells(BuildCells(kDomainLast, split_box, kNoBox), version, run_on);
}

std::expected<grid::TestGrid, grid::GridFailure> BuildCascadeGrid(int step, grid::GridVersion version, RunOn run_on) {
  if (step < 0 || step > 2) {
    return std::unexpected(grid::GridFailure{.error = grid::GridError::kBadInput});
  }
  const BigCellBox first_box{.x_first = 1, .x_last = 6, .y_first = 1, .y_last = 6, .z_first = 1, .z_last = 6};
  const BigCellBox second_box{.x_first = 2, .x_last = 5, .y_first = 2, .y_last = 5, .z_first = 2, .z_last = 5};
  const BigCellBox& split_box = step == 2 ? kNoBox : first_box;
  const BigCellBox& second_split_box = step == 0 ? second_box : kNoBox;
  return BuildGridOfCells(BuildCells(kDomainLast, split_box, second_split_box), version, run_on);
}

std::expected<grid::TestGrid, grid::GridFailure> BuildThreeBlockGrid(grid::GridVersion version, RunOn run_on) {
  const BigCellBox split_box{.x_first = 4, .x_last = 4, .y_first = 0, .y_last = 0, .z_first = 0, .z_last = 0};
  return BuildGridOfCells(BuildCells({.x = 7, .y = 3, .z = 3}, split_box, kNoBox), version, run_on);
}

std::array<MaterialParticlesSettings, 6> BuildSixMaterials() {
  const MaterialParticlesSettings liquid{
      .material_id = 1,
      .max_particle_count = kTestMaxParticleCount,
  };
  const MaterialParticlesSettings mixture{
      .material_id = 2,
      .ingredient_count = 3,
      .max_particle_count = kTestMaxParticleCount,
  };
  const MaterialParticlesSettings snow{
      .material_id = 3,
      .extra_fields = {.has_springy_deformation = true, .has_permanent_volume_change = true},
      .count_rule = CountRule::kKeepsItsCount,
      .max_particle_count = kTestMaxParticleCount,
  };
  const MaterialParticlesSettings springy_solid{
      .material_id = 4,
      .extra_fields = {.has_springy_deformation = true, .has_plate_side = true},
      .count_rule = CountRule::kKeepsItsCount,
      .max_particle_count = kTestMaxParticleCount,
  };
  const MaterialParticlesSettings gas_markers{
      .material_id = 5,
      .max_particle_count = kTestMaxParticleCount,
  };
  const MaterialParticlesSettings liquid_with_plate_side{
      .material_id = 6,
      .extra_fields = {.has_plate_side = true},
      .max_particle_count = kTestMaxParticleCount,
  };
  return {liquid, mixture, snow, springy_solid, gas_markers, liquid_with_plate_side};
}

std::vector<TestParticle> BuildSplitParent() {
  const TestParticle parent{
      .position = kPointP,
      .size_level = ParticleSizeLevel{0},
      .mass = 8,
      .rest_volume = 2,
      .volume_ratio = 0.5,
      .velocity = {.x = 1, .y = 2, .z = 3},
      .fitted_velocity_change = {.xx = 1, .xy = 2, .xz = 3, .yx = 4, .yy = 5, .yz = 6, .zx = 7, .zy = 8, .zz = 9},
      .flags = kCarriesFittedChange,
  };
  return {parent};
}

std::vector<TestParticle> BuildEightClose() {
  constexpr double kOffset = 0.125;  // m, from kPointP on every axis.
  std::vector<TestParticle> particles;
  for (unsigned particle = 0; particle < 8U; ++particle) {
    const double x_offset = (particle & 1U) != 0 ? kOffset : -kOffset;
    const double y_offset = (particle & 2U) != 0 ? kOffset : -kOffset;
    const double z_offset = (particle & 4U) != 0 ? kOffset : -kOffset;
    particles.push_back({
        .position = {.x = kPointP.x + x_offset, .y = kPointP.y + y_offset, .z = kPointP.z + z_offset},
        .size_level = ParticleSizeLevel{1},
        .mass = 1,
        .rest_volume = 0.125,
    });
  }
  return particles;
}

NewParticles NewParticlesArrays::ToNewParticles() const {
  return {
      .position = position,
      .velocity = velocity,
      .fitted_velocity_change = fitted_velocity_change,
      .mass = mass,
      .rest_volume = rest_volume,
      .volume_ratio = volume_ratio,
      .size_level = size_level,
      .ingredient_fractions = {},
      .springy_deformation = {},
      .permanent_volume_change = {},
      .plate_side = {},
  };
}

NewParticlesArrays BuildNewParticlesArrays(std::span<const TestParticle> particles) {
  NewParticlesArrays arrays;
  for (const TestParticle& particle : particles) {
    arrays.position.push_back(particle.position);
    arrays.velocity.push_back(particle.velocity);
    arrays.fitted_velocity_change.push_back(particle.fitted_velocity_change);
    arrays.mass.push_back(particle.mass);
    arrays.rest_volume.push_back(particle.rest_volume);
    arrays.volume_ratio.push_back(particle.volume_ratio);
    arrays.size_level.push_back(particle.size_level);
  }
  return arrays;
}

std::expected<TestParticles, ParticlesFailure> BuildTestParticles(
    std::span<const MaterialParticlesSettings> materials,
    std::size_t max_added_per_try,
    std::uint32_t max_cell_blocks
) {
  const ParticlesSettings settings = {
      .materials = materials,
      .max_added_per_try = max_added_per_try,
      .max_cell_blocks = max_cell_blocks,
      .run_on = RunOn::kCpu,
  };
  const std::vector<MemoryEstimateEntry> estimate = BuildParticlesMemoryEstimate(settings);
  const MemoryCounts no_counts;
  const std::uint64_t run_on_bytes = ComputeRunMemoryBytes(estimate, no_counts, MemoryWhere::kRunOn);
  const std::uint64_t cpu_bytes = ComputeRunMemoryBytes(estimate, no_counts, MemoryWhere::kCpu);
  std::expected<RunMemory, BufferError> run_memory = BuildRunMemory(RunOn::kCpu, run_on_bytes + cpu_bytes);
  if (!run_memory.has_value()) {
    return std::unexpected(ParticlesFailure{.error = ParticlesError::kOutOfMemory});
  }
  auto owned_memory = std::make_unique<RunMemory>(std::move(*run_memory));
  std::expected<Particles, ParticlesFailure> particles = BuildParticles(settings, *owned_memory);
  if (!particles.has_value()) {
    return std::unexpected(particles.error());
  }
  return TestParticles{.run_memory = std::move(owned_memory), .particles = std::move(*particles)};
}

std::vector<TestParticle> BuildSixOnThreeBlocks() {
  return {
      BuildParticleOfCell({.x = 5.5, .y = 0.5, .z = 0.5}, 0),
      BuildParticleOfCell({.x = 0.5, .y = 0.5, .z = 0.5}, 0),
      BuildParticleOfCell({.x = 4.25, .y = 0.25, .z = 0.25}, 1),
      BuildParticleOfCell({.x = 0.6, .y = 0.4, .z = 0.5}, 0),
      BuildParticleOfCell({.x = 4.75, .y = 0.25, .z = 0.25}, 1),
      BuildParticleOfCell({.x = 1.5, .y = 0.5, .z = 0.5}, 0),
  };
}

SixOnThreeBlocksGrouping BuildSixOnThreeBlocksGrouping() {
  SixOnThreeBlocksGrouping grouping{
      .grouped_ids = {2, 4, 6, 1, 3, 5},
      .group_begin = {0, 3, 4, 6},
      .cell_begin = {},
  };
  // Block b, the first particle of each occupied place counted from the block's group, written from the cells above.
  // Places of a block run in the order z, y, x, so the cells {0,0,0} and {1,0,0} are places 0 and 1.
  const std::array<std::array<std::uint32_t, 2>, 3> first_two_places{{{0, 2}, {0, 0}, {0, 1}}};
  const std::array<std::uint32_t, 3> later_places{3, 1, 2};
  constexpr std::size_t kPlacesInBlock = grid::kCellPlacesPerBlock;
  for (std::size_t block = 0; block < 3; ++block) {
    for (std::size_t place = 0; place < kPlacesInBlock; ++place) {
      grouping.cell_begin[(block * kPlacesInBlock) + place] =
          place < 2 ? first_two_places[block][place] : later_places[block];
    }
  }
  return grouping;
}

std::vector<std::uint64_t> ToFieldWords(const ParticleFields& fields) {
  std::vector<std::uint64_t> words;
  for (std::size_t index = 0; index < fields.particle_count; ++index) {
    words.push_back(fields.id[index]);
    WriteWords(fields.position[index], words);
    WriteWords(fields.position_when_grouped[index], words);
    WriteWords(fields.velocity.for_next_step[index], words);
    WriteWords(fields.fitted_velocity_change[index], words);
    words.push_back(std::bit_cast<std::uint64_t>(fields.mass[index]));
    words.push_back(std::bit_cast<std::uint64_t>(fields.rest_volume[index]));
    words.push_back(std::bit_cast<std::uint64_t>(fields.volume_ratio[index]));
    words.push_back(fields.flags[index]);
    words.push_back(static_cast<std::uint8_t>(fields.size_level[index]));
    if (fields.merge_wait_passes != nullptr) {
      words.push_back(fields.merge_wait_passes[index]);
    }
    if (fields.ingredient_fractions != nullptr) {
      for (std::uint32_t ingredient = 0; ingredient < fields.ingredient_count; ++ingredient) {
        words.push_back(
            std::bit_cast<std::uint64_t>(fields.ingredient_fractions[(index * fields.ingredient_count) + ingredient])
        );
      }
    }
    if (fields.springy_deformation != nullptr) {
      WriteWords(fields.springy_deformation[index], words);
    }
    if (fields.permanent_volume_change != nullptr) {
      words.push_back(std::bit_cast<std::uint64_t>(fields.permanent_volume_change[index]));
    }
    if (fields.plate_side != nullptr) {
      words.push_back(fields.plate_side[index].plate_id);
      words.push_back(static_cast<std::uint64_t>(static_cast<std::int64_t>(fields.plate_side[index].side)));
    }
  }
  return words;
}

std::vector<TestParticle> BuildCloud(const grid::GridTables& centre_split_tables) {
  SplitMix64 generator{.state = kTestSeed};
  std::vector<TestParticle> particles;
  for (std::size_t particle = 0; particle < kCloudParticleCount; ++particle) {
    TestParticle drawn{.mass = 0.001, .rest_volume = 0.001};
    drawn.position.x = 1.0 + (6.0 * ComputeNextUnitDouble(generator));
    drawn.position.y = 1.0 + (6.0 * ComputeNextUnitDouble(generator));
    drawn.position.z = 1.0 + (6.0 * ComputeNextUnitDouble(generator));
    drawn.velocity.x = (2.0 * ComputeNextUnitDouble(generator)) - 1.0;
    drawn.velocity.y = (2.0 * ComputeNextUnitDouble(generator)) - 1.0;
    drawn.velocity.z = (2.0 * ComputeNextUnitDouble(generator)) - 1.0;
    const grid::CellPlaceIndex place = grid::FindCellAt(centre_split_tables, drawn.position);
    if (place.value != grid::kNoIndex) {
      const grid::CellBlockIndex block = grid::ToCellBlockIndex(place);
      drawn.size_level = ToParticleSizeLevel(grid::ToSizeLevel(centre_split_tables, block));
    }
    particles.push_back(drawn);
  }
  return particles;
}

std::vector<Vec3> BuildSideAndStepPositions(const grid::TestGrid& grid) {
  const grid::GridTables tables = grid.grid.tables(RunOn::kCpu);
  std::vector<Vec3> positions;
  for (const ChosenCell& chosen : kChosenCells) {
    const grid::CellId cell = grid::ToCellId(static_cast<grid::SizeLevel>(chosen.cell_size_level), chosen.cell_coord);
    if (!ComputeIsActive(tables, cell)) {
      continue;
    }
    const double cell_width =
        grid::ComputeCellWidth(tables.frame, static_cast<grid::SizeLevel>(chosen.cell_size_level));
    const Vec3 low_corner{
        .x = tables.frame.origin.x + (static_cast<double>(chosen.cell_coord.x) * cell_width),
        .y = tables.frame.origin.y + (static_cast<double>(chosen.cell_coord.y) * cell_width),
        .z = tables.frame.origin.z + (static_cast<double>(chosen.cell_coord.z) * cell_width),
    };
    const double half_width = cell_width / 2;
    positions.push_back(low_corner);
    const Vec3 x_side_centre{.x = low_corner.x, .y = low_corner.y + half_width, .z = low_corner.z + half_width};
    const Vec3 y_side_centre{.x = low_corner.x + half_width, .y = low_corner.y, .z = low_corner.z + half_width};
    const Vec3 z_side_centre{.x = low_corner.x + half_width, .y = low_corner.y + half_width, .z = low_corner.z};
    const std::array<Vec3, 3> side_centres{x_side_centre, y_side_centre, z_side_centre};
    for (std::size_t axis = 0; axis < 3; ++axis) {
      positions.push_back(side_centres[axis]);
      positions.push_back(ComputeStepBelow(low_corner, axis));
      positions.push_back(ComputeStepBelow(side_centres[axis], axis));
    }
  }
  return positions;
}

std::expected<void, ParticlesFailure> RunTestStep(
    Particles& particles,
    const grid::StaggeredGrid& grid,
    const GroupingSettings& grouping_settings,
    double step_duration
) {
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(particles);
  if (!particles_try.has_value()) {
    return std::unexpected(particles_try.error());
  }
  if (!CheckGrouping(*particles_try, grid, grouping_settings).has_value()) {
    if (const std::expected<void, ParticlesFailure> grouped = GroupParticlesByBlock(*particles_try, grid);
        !grouped.has_value()) {
      return grouped;
    }
  }
  const Vec3 velocity_change{.x = 0, .y = 0, .z = kTestGravity * step_duration};
  const FieldList changed_fields = ToFieldList({Field::kPosition, Field::kVelocityForNextStep});
  for (std::size_t material_index = 0; material_index < particles.material_count(); ++material_index) {
    const std::expected<ParticleFieldsToChange, ParticlesFailure> fields =
        BuildFieldsToChange(*particles_try, material_index, grid.all_blocks(), changed_fields);
    if (!fields.has_value()) {
      return std::unexpected(fields.error());
    }
    for (std::size_t particle = 0; particle < fields->particle_count; ++particle) {
      const Vec3 velocity = fields->velocity.for_next_step.read[particle] + velocity_change;
      fields->velocity.for_next_step.write[particle] = velocity;
      fields->position.write[particle] = fields->position.read[particle] + (velocity * step_duration);
    }
  }
  return CommitTry(particles, std::move(*particles_try), particles.time() + step_duration);
}

void ApplyCountPassResults(AdjustParticleCountResult& total, const AdjustParticleCountResult& call) {
  total.split_count += call.split_count;
  total.merged_group_count += call.merged_group_count;
  total.skipped_too_spread_count += call.skipped_too_spread_count;
  total.kinetic_energy_lost += call.kinetic_energy_lost;
  total.mismatched_particle_count += call.mismatched_particle_count;
  total.waiting_particle_count += call.waiting_particle_count;
  total.lone_particle_count += call.lone_particle_count;
  total.kinetic_energy_change += call.kinetic_energy_change;
}

std::expected<AdjustParticleCountResult, ParticlesFailure> ApplyCommittedCountPass(
    Particles& particles,
    const grid::StaggeredGrid& grid,
    std::span<const grid::CellBlockRange> ranges,
    double time
) {
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(particles);
  if (!particles_try.has_value()) {
    return std::unexpected(particles_try.error());
  }
  if (const std::expected<void, ParticlesFailure> grouped = GroupParticlesByBlock(*particles_try, grid);
      !grouped.has_value()) {
    return std::unexpected(grouped.error());
  }
  AdjustParticleCountResult total;
  for (const grid::CellBlockRange range : ranges) {
    const std::expected<AdjustParticleCountResult, ParticlesFailure> call =
        AdjustParticleCount(*particles_try, grid, range);
    if (!call.has_value()) {
      return call;
    }
    ApplyCountPassResults(total, *call);
  }
  if (const std::expected<void, ParticlesFailure> regrouped = GroupParticlesByBlock(*particles_try, grid);
      !regrouped.has_value()) {
    return std::unexpected(regrouped.error());
  }
  if (const std::expected<void, ParticlesFailure> committed = CommitTry(particles, std::move(*particles_try), time);
      !committed.has_value()) {
    return std::unexpected(committed.error());
  }
  return total;
}

}  // namespace fluidity::particles
