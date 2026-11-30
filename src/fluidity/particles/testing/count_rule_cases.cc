#include "fluidity/particles/testing/count_rule_cases.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/mat3.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/particles/add_particles.h"
#include "fluidity/particles/group_particles_by_block.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particles.h"
#include "fluidity/particles/particles_error.h"
#include "fluidity/particles/particles_error_message.h"
#include "fluidity/particles/particles_storage.h"
#include "fluidity/particles/particles_try.h"
#include "fluidity/particles/testing/particles_support.h"

namespace fluidity::particles {
namespace {

constexpr std::size_t kCrowdMatchingCount = 250;
constexpr std::size_t kCascadeRoom = 512;  // One surface split makes 64 descendants; the crowd makes a few more.
constexpr std::size_t kMaterialLimit = 1024;
constexpr std::uint8_t kFlagsWithoutFittedChange = 0xFE;  // Every bit of the flags byte but kCarriesFittedChange.
constexpr std::size_t kCascadeParticleLimitJustMet = 68;  // 12 particles, minus 9 replaced, plus 64 + 1 new.

std::vector<TestParticle> BuildShifted(std::vector<TestParticle> particles, double shift) {
  for (TestParticle& particle : particles) {
    particle.position.x += shift;
  }
  return particles;
}

// The surface-split parent (id 1, in a cell of the smallest size level of cascade step 0), the three waiting (ids 2 to
// 4, in a cell of size level 0) and the eight close (ids 5 to 12, in another cell of size level 0).
std::vector<TestParticle> BuildCascadeParticles() {
  std::vector<TestParticle> particles = BuildSplitParent();
  std::vector<TestParticle> waiting = BuildShifted(BuildEightClose(), 10.0);
  waiting.resize(3);
  particles.insert(particles.end(), waiting.begin(), waiting.end());
  const std::vector<TestParticle> close = BuildShifted(BuildEightClose(), 6.0);
  particles.insert(particles.end(), close.begin(), close.end());
  return particles;
}

// 250 particles of size level 0 in the big cell {0,0,0}, then 20 of size level 1 in the big cell {1,0,0} of the same
// block: grouped, the 20 are the particles 250 to 269 of the block, so the cell's run starts in the first thread block
// of 256 threads and ends in the second. Eight close particles twice (two chunks of eight, which merge) and four more
// (a chunk of four, which waits).
std::vector<TestParticle> BuildCrowdParticles() {
  std::vector<TestParticle> particles;
  particles.reserve(kCrowdMatchingCount + 20);
  for (std::size_t index = 0; index < kCrowdMatchingCount; ++index) {
    particles.push_back({
        .position = {.x = 0.1 + (0.003 * static_cast<double>(index)), .y = 0.5, .z = 0.5},
        .size_level = ParticleSizeLevel{0},
        .mass = 1.0,
        .rest_volume = 1.0,
        .volume_ratio = 1,
        .velocity = {.x = 0.0, .y = 0.0, .z = 0.0},
        .fitted_velocity_change = Mat3{},
        .flags = kCarriesFittedChange,
    });
  }
  // The eight close of BuildEightClose stand at kPointP; this moves them to the centre of the big cell {1,0,0}.
  const std::vector<TestParticle> close = BuildEightClose();
  for (const std::size_t count : {std::size_t{8}, std::size_t{8}, std::size_t{4}}) {
    for (std::size_t index = 0; index < count; ++index) {
      TestParticle particle = close[index];
      particle.position = {
          .x = particle.position.x - kPointP.x + 1.5,
          .y = particle.position.y - kPointP.y + 0.5,
          .z = particle.position.z - kPointP.z + 0.5,
      };
      particle.velocity = {.x = 0.25 * static_cast<double>(index), .y = -0.5, .z = 0.125};
      particle.flags = kCarriesFittedChange;
      particles.push_back(particle);
    }
  }
  return particles;
}

// `count` particles of drawn positions, velocities, fitted velocity changes and size levels 0 to 2. Snow is drawn the
// same way and the rule must leave it alone.
std::vector<TestParticle> BuildDrawnParticles(SplitMix64& generator, std::size_t count, bool is_snow) {
  std::vector<TestParticle> particles;
  for (std::size_t index = 0; index < count; ++index) {
    TestParticle particle;
    particle.position = {
        .x = 1 + (6 * ComputeNextUnitDouble(generator)),
        .y = 1 + (6 * ComputeNextUnitDouble(generator)),
        .z = 1 + (6 * ComputeNextUnitDouble(generator)),
    };
    particle.velocity = {
        .x = (2 * ComputeNextUnitDouble(generator)) - 1,
        .y = (2 * ComputeNextUnitDouble(generator)) - 1,
        .z = (2 * ComputeNextUnitDouble(generator)) - 1,
    };
    const auto draw_change_entry = [&generator] {
      return (4 * ComputeNextUnitDouble(generator)) - 2;
    };
    particle.fitted_velocity_change = {
        .xx = draw_change_entry(),
        .xy = draw_change_entry(),
        .xz = draw_change_entry(),
        .yx = draw_change_entry(),
        .yy = draw_change_entry(),
        .yz = draw_change_entry(),
        .zx = draw_change_entry(),
        .zy = draw_change_entry(),
        .zz = draw_change_entry(),
    };
    particle.size_level =
        ParticleSizeLevel{static_cast<std::uint8_t>(ComputeNextUnitDouble(generator) * kTestSizeLevelCount)};
    particle.mass = is_snow ? 0.01 : 0.001;
    particle.rest_volume = particle.mass;
    particles.push_back(particle);
  }
  return particles;
}

// 64 particles of size level 2 at the centres of the size-level-2 cells of the big cell {3,3,3}: mass and rest volume
// 1/64, velocity {1,2,3}, fitted velocity change zero.
std::vector<TestParticle> BuildLevelTwoCloud() {
  std::vector<TestParticle> particles;
  for (int cell_z = 0; cell_z < 4; ++cell_z) {
    for (int cell_y = 0; cell_y < 4; ++cell_y) {
      for (int cell_x = 0; cell_x < 4; ++cell_x) {
        particles.push_back({
            .position =
                {
                    .x = 3.0 + (0.25 * cell_x) + 0.125,
                    .y = 3.0 + (0.25 * cell_y) + 0.125,
                    .z = 3.0 + (0.25 * cell_z) + 0.125,
                },
            .size_level = ParticleSizeLevel{2},
            .mass = 1.0 / 64.0,
            .rest_volume = 1.0 / 64.0,
            .volume_ratio = 1,
            .velocity = {.x = 1, .y = 2, .z = 3},
            .fitted_velocity_change = Mat3{},
            .flags = kCarriesFittedChange,
        });
      }
    }
  }
  return particles;
}

// The cascade particles with a velocity that differs from one particle to the next and a stored matrix that is not
// zero, so that a merge loses energy and the matrix of a class without kCarriesFittedChange matters.
std::vector<TestParticle> BuildCascadeParticlesWithMatrices() {
  std::vector<TestParticle> particles = BuildCascadeParticles();
  for (std::size_t index = 1; index < particles.size(); ++index) {
    const auto step = static_cast<double>(index);
    particles[index].velocity = {.x = 0.25 * step, .y = -0.5, .z = 0.125 * step};
    particles[index].fitted_velocity_change = {
        .xx = 0.5 + (0.1 * step),
        .xy = 0.25,
        .xz = -0.125,
        .yx = 0.0,
        .yy = 0.75,
        .yz = 0.3 * step,
        .zx = -0.5,
        .zy = 0.0625,
        .zz = 1.0,
    };
  }
  return particles;
}

CountCaseMaterial BuildMaterial(const MaterialParticlesSettings& settings, std::vector<TestParticle> particles) {
  CountCaseMaterial material;
  material.settings = settings;
  material.settings.max_particle_count = kMaterialLimit;
  material.particles = std::move(particles);
  return material;
}

// The cascade particles, with flags off for the liquid and on for the gas markers that hold the same particles.
CountCase BuildFlagsOffCase() {
  const std::array<MaterialParticlesSettings, 6> six_materials = BuildSixMaterials();
  CountCase count_case;
  count_case.name = "flags off and on";
  count_case.pass_count = 3;
  count_case.max_added_per_try = kCascadeRoom;
  count_case.materials.push_back(BuildMaterial(six_materials[0], BuildCascadeParticlesWithMatrices()));
  count_case.materials[0].is_fitted_change_off = true;
  count_case.materials.push_back(BuildMaterial(six_materials[4], BuildCascadeParticlesWithMatrices()));
  return count_case;
}

// Eight particles spread over 0.9 m in a cell of size level 0, whose `gap` is negative: the chunk of eight is not
// merged, pass after pass. Eight close ones in another cell merge in pass 1, so a cell that skips and a cell that
// merges share a pass.
CountCase BuildGapCase() {
  CountCase count_case;
  count_case.name = "chunk too spread to merge";
  count_case.grid = CaseGrid::kBigCells;
  count_case.pass_count = 3;
  count_case.max_added_per_try = kCascadeRoom;
  std::vector<TestParticle> particles = BuildEightClose();
  for (TestParticle& particle : particles) {
    particle.position = particle.position - kPointP;
    particle.position = kPointP + (particle.position * (0.45 / 0.125));
    particle.velocity = {.x = particle.position.x > kPointP.x ? 1.0 : -1.0, .y = 0.5, .z = 0.0};
  }
  std::vector<TestParticle> close = BuildShifted(BuildEightClose(), 4.0);
  for (TestParticle& particle : close) {
    particle.velocity = {.x = particle.position.x > kPointP.x + 4.0 ? 1.0 : -1.0, .y = 0.0, .z = 0.5};
  }
  particles.insert(particles.end(), close.begin(), close.end());
  count_case.materials.push_back(BuildMaterial(BuildSixMaterials()[0], std::move(particles)));
  return count_case;
}

// The cascade particles in a mixture of three liquids: each particle has fractions that sum to 1, and the volume ratios
// differ, so the merged fractions are volume-weighted means that differ from the plain means.
CountCase BuildMixtureCase() {
  CountCase count_case;
  count_case.name = "mixture of three liquids";
  count_case.pass_count = 17;
  count_case.max_added_per_try = kCascadeRoom;
  std::vector<TestParticle> particles = BuildCascadeParticlesWithMatrices();
  CountCaseMaterial material = BuildMaterial(BuildSixMaterials()[1], std::vector<TestParticle>{});
  for (std::size_t index = 0; index < particles.size(); ++index) {
    const auto step = static_cast<double>(index);
    particles[index].volume_ratio = index == 0 ? 0.5 : 0.8 + (0.0125 * step);
    const double first = 0.1 + (0.0625 * step);
    const double second = 0.3 - (0.01 * step);
    material.ingredient_fractions.push_back(first);
    material.ingredient_fractions.push_back(second);
    material.ingredient_fractions.push_back(1.0 - first - second);
  }
  material.particles = std::move(particles);
  count_case.materials.push_back(std::move(material));
  return count_case;
}

// The cascade particles in a liquid that carries a plate side: the parent and the three waiting on one side, and the
// close ones on two sides that alternate in id order inside one cell, so the cell holds two classes of eight that merge
// at once, the three that wait are in another cell, and the descendants of the parent keep its side.
CountCase BuildPlateSidesCase() {
  CountCase count_case;
  count_case.name = "two plate sides";
  count_case.pass_count = 17;
  count_case.max_added_per_try = kCascadeRoom;
  constexpr contact::PlateSide kSideA = {.plate_id = 7, .side = contact::SolidSide::kAlongNormal};
  constexpr contact::PlateSide kSideB = {.plate_id = 7, .side = contact::SolidSide::kAgainstNormal};
  CountCaseMaterial material = BuildMaterial(BuildSixMaterials()[5], std::vector<TestParticle>{});
  const std::vector<TestParticle> parent = BuildSplitParent();
  material.particles.push_back(parent[0]);
  material.plate_side.push_back(kSideA);
  std::vector<TestParticle> waiting = BuildShifted(BuildEightClose(), 10.0);
  waiting.resize(3);
  for (const TestParticle& particle : waiting) {
    material.particles.push_back(particle);
    material.plate_side.push_back(kSideB);
  }
  const std::vector<TestParticle> close = BuildShifted(BuildEightClose(), 6.0);
  for (const TestParticle& particle : close) {
    TestParticle other_side = particle;
    other_side.velocity = {.x = 0.5, .y = 0.0, .z = -0.25};
    material.particles.push_back(particle);
    material.plate_side.push_back(kSideA);
    material.particles.push_back(other_side);
    material.plate_side.push_back(kSideB);
  }
  count_case.materials.push_back(std::move(material));
  return count_case;
}

// The cascade case with a limit of 68 particles: the first pass leaves exactly 12 - 9 + 65 = 68, so the room is just
// met, and no later pass has more.
CountCase BuildLimitJustMetCase() {
  CountCase count_case = BuildCascadeCountCase(1);
  count_case.name = "particle limit just met";
  count_case.materials[0].settings.max_particle_count = kCascadeParticleLimitJustMet;
  return count_case;
}

// 64 particles of size level 2 in one big cell of cascade step 0 merge into eight on step 1 (eight chunks of eight),
// into one of size level 0 on step 2, and split again on steps 1 and 0.
CountCase BuildThreeLevelCase() {
  CountCase count_case;
  count_case.name = "three levels";
  count_case.cascade_step_of_pass = {1, 2, 1, 0};
  count_case.pass_count = 4;
  count_case.max_added_per_try = kCascadeRoom;
  count_case.materials.push_back(BuildMaterial(BuildSixMaterials()[0], BuildLevelTwoCloud()));
  return count_case;
}

CountCase BuildCrowdCountCase() {
  CountCase count_case;
  count_case.name = "crowd";
  count_case.grid = CaseGrid::kBigCells;
  count_case.pass_count = 2;
  count_case.max_added_per_try = kCascadeRoom;
  count_case.materials.push_back(BuildMaterial(BuildSixMaterials()[0], BuildCrowdParticles()));
  return count_case;
}

CountCase BuildCloudCountCase() {
  CountCase count_case;
  count_case.name = "drawn cloud with snow";
  count_case.pass_count = 3;
  count_case.max_added_per_try = 16384;
  const std::array<MaterialParticlesSettings, 6> six_materials = BuildSixMaterials();
  SplitMix64 generator{.state = kTestSeed};
  count_case.materials.push_back(BuildMaterial(six_materials[0], BuildDrawnParticles(generator, 200, false)));
  count_case.materials.push_back(BuildMaterial(six_materials[2], BuildDrawnParticles(generator, 50, true)));
  for (CountCaseMaterial& material : count_case.materials) {
    material.settings.max_particle_count = 16384;
  }
  return count_case;
}

}  // namespace

CountCase BuildCascadeCountCase(std::size_t material_count) {
  CountCase count_case;
  count_case.name = "cascade, " + std::to_string(material_count) + " materials";
  count_case.pass_count = 17;
  count_case.max_added_per_try = kCascadeRoom;
  const std::array<MaterialParticlesSettings, 6> six_materials = BuildSixMaterials();
  count_case.materials.push_back(BuildMaterial(six_materials[0], BuildCascadeParticles()));
  if (material_count == 2) {
    count_case.materials.push_back(BuildMaterial(six_materials[4], BuildCascadeParticles()));
  }
  return count_case;
}

std::vector<CountCase> BuildCountCases() {
  std::vector<CountCase> cases;
  cases.push_back(BuildCascadeCountCase(1));
  cases.push_back(BuildCascadeCountCase(2));
  cases.push_back(BuildCrowdCountCase());
  cases.push_back(BuildCloudCountCase());
  cases.push_back(BuildFlagsOffCase());
  cases.push_back(BuildGapCase());
  cases.push_back(BuildMixtureCase());
  cases.push_back(BuildPlateSidesCase());
  cases.push_back(BuildLimitJustMetCase());
  cases.push_back(BuildThreeLevelCase());
  return cases;
}

int ComputePassCount(const CountCase& count_case) {
  return count_case.cascade_step_of_pass.empty() ? count_case.pass_count
                                                 : static_cast<int>(count_case.cascade_step_of_pass.size());
}

std::expected<CaseGrids, grid::GridFailure> BuildCaseGrids(const CountCase& count_case, RunOn run_on) {
  CaseGrids case_grids;
  if (count_case.grid == CaseGrid::kBigCells) {
    std::expected<grid::TestGrid, grid::GridFailure> built = BuildBigCellsGrid({.value = 1}, run_on);
    if (!built.has_value()) {
      return std::unexpected(built.error());
    }
    case_grids.grids.push_back(std::move(*built));
    return case_grids;
  }
  int largest_step = 0;
  for (const int step : count_case.cascade_step_of_pass) {
    largest_step = std::max(largest_step, step);
  }
  for (int step = 0; step <= largest_step; ++step) {
    std::expected<grid::TestGrid, grid::GridFailure> built =
        BuildCascadeGrid(step, {.value = static_cast<std::uint64_t>(step) + 1U}, run_on);
    if (!built.has_value()) {
      return std::unexpected(built.error());
    }
    case_grids.grids.push_back(std::move(*built));
  }
  return case_grids;
}

const grid::StaggeredGrid& FindGridOfPass(const CaseGrids& case_grids, const CountCase& count_case, int pass) {
  if (count_case.grid == CaseGrid::kBigCells || count_case.cascade_step_of_pass.empty()) {
    return case_grids.grids[0].grid;
  }
  const int step = count_case.cascade_step_of_pass[static_cast<std::size_t>(pass - 1)];
  return case_grids.grids[static_cast<std::size_t>(step)].grid;
}

std::expected<void, ParticlesFailure> ApplyFittedChangeOffForTest(Particles& particles, std::size_t material_index) {
  ParticlesStorage& storage = ToStorage(particles);
  if (material_index >= storage.materials.size()) {
    return std::unexpected(ParticlesFailure{.error = ParticlesError::kBadInput});
  }
  Buffer<std::uint8_t>& flags = storage.arrays[material_index].flags.committed;
  std::vector<std::uint8_t> values(storage.particle_counts[material_index]);
  if (values.empty()) {
    return {};
  }
  if (const std::expected<void, BufferError> read = ReadBuffer(flags, 0, std::span<std::uint8_t>(values));
      !read.has_value()) {
    return std::unexpected(ToParticlesFailure(read.error(), values.size()));
  }
  for (std::uint8_t& value : values) {
    value = static_cast<std::uint8_t>(value & kFlagsWithoutFittedChange);
  }
  if (const std::expected<void, BufferError> written = WriteBuffer(std::span<const std::uint8_t>(values), flags, 0);
      !written.has_value()) {
    return std::unexpected(ToParticlesFailure(written.error(), values.size()));
  }
  return {};
}

std::expected<void, ParticlesFailure>
ApplyFirstCommit(Particles& particles, const grid::StaggeredGrid& grid, const CountCase& count_case) {
  std::expected<ParticlesTry, ParticlesFailure> first = BuildTry(particles);
  if (!first.has_value()) {
    return std::unexpected(first.error());
  }
  for (std::size_t material = 0; material < count_case.materials.size(); ++material) {
    const CountCaseMaterial& case_material = count_case.materials[material];
    const NewParticlesArrays arrays = BuildNewParticlesArrays(case_material.particles);
    NewParticles new_particles = arrays.ToNewParticles();
    const std::vector<Mat3> springy_deformation(
        case_material.particles.size(),
        Mat3{.xx = 1, .xy = 0, .xz = 0, .yx = 0, .yy = 1, .yz = 0, .zx = 0, .zy = 0, .zz = 1}
    );
    const std::vector<double> permanent_volume_change(case_material.particles.size(), 0.0);
    if (case_material.settings.extra_fields.has_springy_deformation) {
      new_particles.springy_deformation = springy_deformation;
      new_particles.permanent_volume_change = permanent_volume_change;
    }
    new_particles.ingredient_fractions = case_material.ingredient_fractions;
    new_particles.plate_side = case_material.plate_side;
    if (const auto added = AddParticles(*first, material, new_particles, AddReason::kFromSource); !added.has_value()) {
      return std::unexpected(added.error());
    }
  }
  if (const auto grouped = GroupParticlesByBlock(*first, grid); !grouped.has_value()) {
    return std::unexpected(grouped.error());
  }
  if (const auto committed = CommitTry(particles, std::move(*first), 0.5); !committed.has_value()) {
    return committed;
  }
  for (std::size_t material = 0; material < count_case.materials.size(); ++material) {
    if (count_case.materials[material].is_fitted_change_off) {
      if (const auto cleared = ApplyFittedChangeOffForTest(particles, material); !cleared.has_value()) {
        return cleared;
      }
    }
  }
  return {};
}

}  // namespace fluidity::particles
