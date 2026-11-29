#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "fluidity/base/mat3.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/particles/add_particles.h"
#include "fluidity/particles/group_particles_by_block.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particles.h"
#include "fluidity/particles/particles_error.h"
#include "fluidity/particles/particles_storage.h"
#include "fluidity/particles/particles_try.h"
#include "fluidity/particles/testing/grouping_reference.h"
#include "fluidity/particles/testing/particles_support.h"

// Grouping is compared with a reference that finds the cell of every particle on its own: the 5 grids of the support
// library, each with the cloud of 200 particles, the positions on and just below cell sides, and both together. The
// cascade grid of step 0 takes longer to build than a unit test may run, so these are functional tests.

namespace fluidity::particles {
namespace {

constexpr grid::GridVersion kVersion{.value = 1};
constexpr std::size_t kMaxAddedPerTry = 512;

struct NamedGrid {
  std::string name;
  grid::TestGrid test_grid;
};

std::vector<NamedGrid> BuildFixtureGrids() {
  std::vector<NamedGrid> grids;
  const auto add = [&grids](const char* name, std::expected<grid::TestGrid, grid::GridFailure> built) {
    EXPECT_TRUE(built.has_value()) << name;
    if (built.has_value()) {
      grids.push_back({.name = name, .test_grid = std::move(*built)});
    }
  };
  add("big cells", BuildBigCellsGrid(kVersion, RunOn::kCpu));
  add("centre split", BuildCentreSplitGrid(kVersion, RunOn::kCpu));
  add("far split", BuildFarSplitGrid(kVersion, RunOn::kCpu));
  add("cascade step 0", BuildCascadeGrid(0, kVersion, RunOn::kCpu));
  add("three blocks", BuildThreeBlockGrid(kVersion, RunOn::kCpu));
  return grids;
}

std::vector<TestParticle> ToTestParticles(std::span<const Vec3> positions) {
  std::vector<TestParticle> particles;
  for (const Vec3 position : positions) {
    particles.push_back({.position = position, .mass = 0.001, .rest_volume = 0.001});
  }
  return particles;
}

std::vector<std::uint64_t> BuildIds(std::size_t count) {
  std::vector<std::uint64_t> ids;
  ids.reserve(count);
  for (std::size_t particle = 0; particle < count; ++particle) {
    ids.push_back(particle + 1);
  }
  return ids;
}

TestParticles BuildLiquidParticles() {
  const std::array<MaterialParticlesSettings, 1> materials = {{{.material_id = 1, .max_particle_count = 1024}}};
  std::expected<TestParticles, ParticlesFailure> built =
      BuildTestParticles(materials, kMaxAddedPerTry, kTestGridCellBlocks);
  EXPECT_TRUE(built.has_value());
  return std::move(*built);
}

// Adds `particles` to the try, with the speed along x equal to the id so that a moved array can be checked by id.
void ApplyAddWithIdAsSpeed(ParticlesTry& particles_try, std::span<const TestParticle> particles) {
  NewParticlesArrays arrays = BuildNewParticlesArrays(particles);
  for (std::size_t particle = 0; particle < particles.size(); ++particle) {
    arrays.velocity[particle] = {.x = static_cast<double>(particle + 1), .y = 0, .z = 0};
  }
  const std::expected<AddParticlesResult, ParticlesFailure> added =
      AddParticles(particles_try, 0, arrays.ToNewParticles(), AddReason::kFromSource);
  ASSERT_TRUE(added.has_value());
}

// Groups `positions` on the grid and compares with the reference: the groups and cell runs, or the failure naming the
// lowest id outside the grid.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
void CheckGroupsMatchReference(const NamedGrid& named, std::span<const Vec3> positions, const std::string& what) {
  const std::string label = named.name + ", " + what;
  const grid::GridTables tables = named.test_grid.grid.tables(RunOn::kCpu);
  const std::vector<std::uint64_t> ids = BuildIds(positions.size());
  const std::vector<std::uint8_t> removal_marks(positions.size(), 0);
  const GroupedParticles reference = BuildGroupingReference(tables, positions, ids, removal_marks);

  TestParticles test_particles = BuildLiquidParticles();
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(test_particles.particles);
  ASSERT_TRUE(particles_try.has_value()) << label;
  const std::vector<TestParticle> particles = ToTestParticles(positions);
  ApplyAddWithIdAsSpeed(*particles_try, particles);
  const std::expected<void, ParticlesFailure> grouped = GroupParticlesByBlock(*particles_try, named.test_grid.grid);
  if (reference.lowest_outside_grid_id != 0) {
    ASSERT_FALSE(grouped.has_value()) << label;
    EXPECT_EQ(grouped.error().error, ParticlesError::kOutsideGrid) << label;
    EXPECT_EQ(grouped.error().particle_id, reference.lowest_outside_grid_id) << label;
    return;
  }
  ASSERT_TRUE(grouped.has_value()) << label;
  const std::expected<ParticleFields, ParticlesFailure> fields =
      BuildFieldsToRead(*particles_try, 0, named.test_grid.grid.all_blocks());
  ASSERT_TRUE(fields.has_value()) << label;
  EXPECT_EQ(FindFirstGroupingDifference(reference, *fields), "") << label;
  // Every array followed its particle: the speed along x is the id, and the position is the one the id was given.
  for (std::size_t index = 0; index < fields->particle_count; ++index) {
    const std::uint64_t id = fields->id[index];
    ASSERT_GE(id, 1U) << label;
    ASSERT_LE(id, positions.size()) << label;
    EXPECT_EQ(fields->velocity.for_next_step[index].x, static_cast<double>(id)) << label << " index " << index;
    EXPECT_EQ(fields->position[index].x, positions[id - 1].x) << label << " index " << index;
    EXPECT_EQ(fields->position[index].y, positions[id - 1].y) << label << " index " << index;
    EXPECT_EQ(fields->position[index].z, positions[id - 1].z) << label << " index " << index;
    EXPECT_EQ(fields->position_when_grouped[index].z, positions[id - 1].z) << label << " index " << index;
  }
}

TEST(GroupParticlesByBlock, Groups_MatchPerParticleReference) {
  const std::vector<NamedGrid> grids = BuildFixtureGrids();
  ASSERT_EQ(grids.size(), 5U);
  const grid::GridTables centre_split_tables = grids[1].test_grid.grid.tables(RunOn::kCpu);
  const std::vector<TestParticle> cloud = BuildCloud(centre_split_tables);
  ASSERT_EQ(cloud.size(), kCloudParticleCount);
  std::vector<Vec3> cloud_positions;
  cloud_positions.reserve(cloud.size());
  for (const TestParticle& particle : cloud) {
    cloud_positions.push_back(particle.position);
  }
  for (const NamedGrid& named : grids) {
    const std::vector<Vec3> side_positions = BuildSideAndStepPositions(named.test_grid);
    std::vector<Vec3> both = cloud_positions;
    both.insert(both.end(), side_positions.begin(), side_positions.end());
    CheckGroupsMatchReference(named, cloud_positions, "the cloud");
    CheckGroupsMatchReference(named, side_positions, "positions on and below cell sides");
    CheckGroupsMatchReference(named, both, "the cloud and the side positions");
  }
}

// The six on the three-block grid, stored in the committed arrays in the given order (a permutation of 0..5, particle i
// having the id i + 1) with the speed along x equal to the id.
void ApplySixInOrder(Particles& particles, std::span<const std::size_t> order) {
  const std::vector<TestParticle> six = BuildSixOnThreeBlocks();
  MaterialStorage& arrays = ToStorage(particles).arrays[0];
  std::vector<std::uint64_t> ids;
  for (std::size_t index = 0; index < order.size(); ++index) {
    const std::size_t particle = order[index];
    ids.push_back(particle + 1);
    arrays.position.committed.data()[index] = six[particle].position;
    arrays.velocity_for_next_step.committed.data()[index] = {.x = static_cast<double>(particle + 1), .y = 0, .z = 0};
    arrays.fitted_velocity_change.committed.data()[index] = Mat3{};
    arrays.mass.committed.data()[index] = six[particle].mass;
    arrays.rest_volume.committed.data()[index] = six[particle].rest_volume;
    arrays.volume_ratio.committed.data()[index] = 1.0;
    arrays.flags.committed.data()[index] = 0;
    arrays.size_level.committed.data()[index] = six[particle].size_level;
    arrays.merge_wait_passes.committed.data()[index] = 0;
  }
  ASSERT_TRUE(ApplyCommittedIdForTest(particles, 0, ids).has_value());
}

// The bytes of the try's grouped arrays of the six, one string for all arrays.
std::string ComputeGroupedBytes(const ParticleFields& fields) {
  std::string bytes;
  const auto append = [&bytes](const void* values, std::size_t size) {
    bytes.append(static_cast<const char*>(values), size);
  };
  const std::size_t count = fields.particle_count;
  append(fields.id, count * sizeof(std::uint64_t));
  append(fields.position, count * sizeof(Vec3));
  append(fields.position_when_grouped, count * sizeof(Vec3));
  append(fields.velocity.for_next_step, count * sizeof(Vec3));
  append(fields.fitted_velocity_change, count * sizeof(Mat3));
  append(fields.mass, count * sizeof(double));
  append(fields.rest_volume, count * sizeof(double));
  append(fields.volume_ratio, count * sizeof(double));
  append(fields.flags, count * sizeof(std::uint8_t));
  append(fields.size_level, count * sizeof(ParticleSizeLevel));
  append(fields.merge_wait_passes, count * sizeof(std::uint8_t));
  append(fields.group_begin, (fields.cell_blocks.block_count + 1U) * sizeof(std::uint64_t));
  append(
      fields.cell_begin,
      std::size_t{fields.cell_blocks.block_count} * grid::kCellPlacesPerBlock * sizeof(std::uint32_t)
  );
  return bytes;
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(GroupParticlesByBlock, AnyInputOrder_SameResult) {
  const auto built = BuildThreeBlockGrid(kVersion, RunOn::kCpu);
  ASSERT_TRUE(built.has_value());
  const std::array<std::array<std::size_t, 6>, 3> orders = {
      std::array<std::size_t, 6>{0, 1, 2, 3, 4, 5},
      std::array<std::size_t, 6>{5, 4, 3, 2, 1, 0},
      std::array<std::size_t, 6>{3, 0, 5, 2, 4, 1},
  };
  std::vector<std::string> results;
  for (const std::array<std::size_t, 6>& order : orders) {
    TestParticles test_particles = BuildLiquidParticles();
    ApplySixInOrder(test_particles.particles, order);
    std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(test_particles.particles);
    ASSERT_TRUE(particles_try.has_value());
    ASSERT_TRUE(GroupParticlesByBlock(*particles_try, built->grid).has_value());
    const std::expected<ParticleFields, ParticlesFailure> fields =
        BuildFieldsToRead(*particles_try, 0, built->grid.all_blocks());
    ASSERT_TRUE(fields.has_value());
    ASSERT_EQ(fields->particle_count, 6U);
    results.push_back(ComputeGroupedBytes(*fields));
  }
  ASSERT_EQ(results.size(), 3U);
  EXPECT_EQ(results[0], results[1]);
  EXPECT_EQ(results[0], results[2]);
  // The bytes start with the ids in grouped order, so the three equal strings are not three strings of zeros.
  std::array<std::uint64_t, 6> grouped_ids{};
  ASSERT_GE(results[0].size(), sizeof(grouped_ids));
  std::memcpy(grouped_ids.data(), results[0].data(), sizeof(grouped_ids));
  EXPECT_EQ(grouped_ids, (std::array<std::uint64_t, 6>{2, 4, 6, 1, 3, 5}));
}

}  // namespace
}  // namespace fluidity::particles
