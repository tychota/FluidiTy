#include "fluidity/particles/group_particles_by_block.h"

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <map>
#include <span>
#include <utility>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/mat3.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/particles/add_particles.h"
#include "fluidity/particles/group_particles_by_block_steps.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particles.h"
#include "fluidity/particles/particles_error.h"
#include "fluidity/particles/particles_storage.h"
#include "fluidity/particles/particles_try.h"
#include "fluidity/particles/remove_particles.h"
#include "fluidity/particles/testing/grouping_reference.h"
#include "fluidity/particles/testing/particles_support.h"

namespace fluidity::particles {
namespace {

constexpr grid::GridVersion kVersion{.value = 1};
constexpr std::size_t kMaxParticleCount = 100;
constexpr std::size_t kMaxAddedPerTry = 10;
constexpr Vec3 kOutsideGrid{.x = -3, .y = 0.5, .z = 0.5};

TestParticles BuildLiquidParticles(std::uint32_t max_cell_blocks) {
  const std::array<MaterialParticlesSettings, 1> materials = {
      MaterialParticlesSettings{.material_id = 1, .max_particle_count = kMaxParticleCount},
  };
  std::expected<TestParticles, ParticlesFailure> built =
      BuildTestParticles(materials, kMaxAddedPerTry, max_cell_blocks);
  EXPECT_TRUE(built.has_value());
  return std::move(*built);
}

// A matrix whose nine entries say which id it belongs to: 10 id + 0 ... 10 id + 8.
Mat3 ToMatrixOfId(std::uint64_t id) {
  const double base = static_cast<double>(id) * 10;
  return {
      .xx = base,
      .xy = base + 1,
      .xz = base + 2,
      .yx = base + 3,
      .yy = base + 4,
      .yz = base + 5,
      .zx = base + 6,
      .zy = base + 7,
      .zz = base + 8,
  };
}

bool ComputeIsMatrixOfId(const Mat3& matrix, std::uint64_t id) {
  const Mat3 expected = ToMatrixOfId(id);
  return matrix.xx == expected.xx && matrix.xy == expected.xy && matrix.xz == expected.xz && matrix.yx == expected.yx
      && matrix.yy == expected.yy && matrix.yz == expected.yz && matrix.zx == expected.zx && matrix.zy == expected.zy
      && matrix.zz == expected.zz;
}

// Adds the particles to material 0. The velocity of particle i along x is its id, which the first call gives as i + 1.
void ApplyAddedParticlesWithIdAsSpeed(
    ParticlesTry& particles_try,
    std::span<const TestParticle> particles,
    std::uint64_t first_id
) {
  NewParticlesArrays arrays = BuildNewParticlesArrays(particles);
  for (std::size_t particle = 0; particle < particles.size(); ++particle) {
    arrays.velocity[particle] = {.x = static_cast<double>(first_id + particle), .y = 0, .z = 0};
    arrays.fitted_velocity_change[particle] = ToMatrixOfId(first_id + particle);
  }
  const std::expected<AddParticlesResult, ParticlesFailure> added =
      AddParticles(particles_try, 0, arrays.ToNewParticles(), AddReason::kFromSource);
  ASSERT_TRUE(added.has_value());
  ASSERT_EQ(added->first_id, first_id);
}

template <typename Value>
std::vector<Value> CopyOf(const Value* values, std::size_t count) {
  return std::vector<Value>(values, values + count);
}

std::vector<std::uint64_t> CopyIdsOf(const ParticleFields& fields) {
  return CopyOf(fields.id, fields.particle_count);
}

// The bytes of every committed buffer of one material, in a fixed order: the carried arrays, position_when_grouped and
// the two tables. Compared as bytes before and after a try, to show that no committed byte was written.
std::vector<std::vector<std::byte>> CopyCommittedBytes(const MaterialStorage& arrays) {
  std::vector<std::vector<std::byte>> copies;
  const auto copy_pair = [&copies]<BufferValue Value>(const ArrayPair<Value>& pair) {
    const std::span<const std::byte> bytes =
        std::as_bytes(std::span<const Value>(pair.committed.data(), pair.committed.size()));
    copies.emplace_back(bytes.begin(), bytes.end());
  };
  copy_pair(arrays.id);
  copy_pair(arrays.position);
  copy_pair(arrays.position_when_grouped);
  copy_pair(arrays.velocity_for_next_step);
  copy_pair(arrays.fitted_velocity_change);
  copy_pair(arrays.mass);
  copy_pair(arrays.rest_volume);
  copy_pair(arrays.volume_ratio);
  copy_pair(arrays.flags);
  copy_pair(arrays.size_level);
  copy_pair(arrays.merge_wait_passes);
  copy_pair(arrays.ingredient_fractions);
  copy_pair(arrays.springy_deformation);
  copy_pair(arrays.permanent_volume_change);
  copy_pair(arrays.plate_side);
  copy_pair(arrays.group_begin);
  copy_pair(arrays.cell_begin);
  return copies;
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(GroupParticlesByBlock, InsideCell_IdsAscend) {
  TestParticles test_particles = BuildLiquidParticles(kTestGridCellBlocks);
  const auto built = BuildThreeBlockGrid(kVersion, RunOn::kCpu);
  ASSERT_TRUE(built.has_value());
  const std::vector<TestParticle> six = BuildSixOnThreeBlocks();
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(test_particles.particles);
  ASSERT_TRUE(particles_try.has_value());
  ApplyAddedParticlesWithIdAsSpeed(*particles_try, six, 1);

  ASSERT_TRUE(GroupParticlesByBlock(*particles_try, built->grid).has_value());
  EXPECT_EQ(particles_try->particle_count(0), kSixOnThreeBlocksCount);
  EXPECT_EQ(particles_try->waiting_count(), 0U);
  const std::expected<ParticleFields, ParticlesFailure> fields =
      BuildFieldsToRead(*particles_try, 0, built->grid.all_blocks());
  ASSERT_TRUE(fields.has_value());
  const SixOnThreeBlocksGrouping hand = BuildSixOnThreeBlocksGrouping();
  ASSERT_EQ(fields->particle_count, kSixOnThreeBlocksCount);
  // Blocks 0, 1 and 2 hold the ids 2, 4, 6 | 1 | 3, 5: the two particles of the cell {0,0,0} first, in id order, then
  // the one of {1,0,0}.
  EXPECT_EQ(CopyIdsOf(*fields), std::vector<std::uint64_t>(hand.grouped_ids.begin(), hand.grouped_ids.end()));
  EXPECT_EQ(
      CopyOf(fields->group_begin, 4),
      std::vector<std::uint64_t>(hand.group_begin.begin(), hand.group_begin.end())
  );
  EXPECT_EQ(
      CopyOf(fields->cell_begin, hand.cell_begin.size()),
      std::vector<std::uint32_t>(hand.cell_begin.begin(), hand.cell_begin.end())
  );
  // Every array follows its particle: the speed along x is the id, the position and the size level are the particle's.
  for (std::size_t index = 0; index < kSixOnThreeBlocksCount; ++index) {
    const std::uint64_t id = fields->id[index];
    EXPECT_EQ(fields->velocity.for_next_step[index].x, static_cast<double>(id)) << index;
    EXPECT_EQ(fields->position[index].x, six[id - 1].position.x) << index;
    EXPECT_EQ(fields->position_when_grouped[index].x, six[id - 1].position.x) << index;
    EXPECT_EQ(fields->mass[index], six[id - 1].mass) << index;
    EXPECT_EQ(fields->size_level[index], six[id - 1].size_level) << index;
    EXPECT_TRUE(ComputeIsMatrixOfId(fields->fitted_velocity_change[index], id)) << index;
  }
}

TEST(GroupParticlesByBlock, NoParticles_GivesEmptyGroups) {
  TestParticles test_particles = BuildLiquidParticles(kTestGridCellBlocks);
  const auto built = BuildThreeBlockGrid(kVersion, RunOn::kCpu);
  ASSERT_TRUE(built.has_value());
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(test_particles.particles);
  ASSERT_TRUE(particles_try.has_value());
  ASSERT_TRUE(GroupParticlesByBlock(*particles_try, built->grid).has_value());
  const std::expected<ParticleFields, ParticlesFailure> fields =
      BuildFieldsToRead(*particles_try, 0, built->grid.all_blocks());
  ASSERT_TRUE(fields.has_value());
  EXPECT_EQ(fields->particle_count, 0U);
  EXPECT_EQ(CopyOf(fields->group_begin, 4), (std::vector<std::uint64_t>{0, 0, 0, 0}));
  EXPECT_EQ(CopyOf(fields->cell_begin, std::size_t{3} * grid::kCellPlacesPerBlock), std::vector<std::uint32_t>(192, 0));
}

TEST(GroupParticlesByBlock, ParticleOutsideGrid_ReportsLowestId) {
  TestParticles test_particles = BuildLiquidParticles(kTestGridCellBlocks);
  const auto built = BuildThreeBlockGrid(kVersion, RunOn::kCpu);
  ASSERT_TRUE(built.has_value());
  std::vector<TestParticle> six = BuildSixOnThreeBlocks();
  six[1].position = kOutsideGrid;  // Id 2.
  six[4].position = kOutsideGrid;  // Id 5.
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(test_particles.particles);
  ASSERT_TRUE(particles_try.has_value());
  ApplyAddedParticlesWithIdAsSpeed(*particles_try, six, 1);

  const std::expected<void, ParticlesFailure> grouped = GroupParticlesByBlock(*particles_try, built->grid);
  ASSERT_FALSE(grouped.has_value());
  EXPECT_EQ(grouped.error().error, ParticlesError::kOutsideGrid);
  EXPECT_EQ(grouped.error().particle_id, 2U);
  EXPECT_EQ(grouped.error().material_index, 0U);
  // The try is as it was: the six still wait and none is grouped.
  EXPECT_EQ(particles_try->waiting_count(), 6U);
  EXPECT_EQ(particles_try->particle_count(0), 0U);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(GroupParticlesByBlock, TwiceInOneTry_KeepsCommittedValues) {
  TestParticles test_particles = BuildLiquidParticles(kTestGridCellBlocks);
  const auto built = BuildThreeBlockGrid(kVersion, RunOn::kCpu);
  ASSERT_TRUE(built.has_value());
  std::vector<TestParticle> six = BuildSixOnThreeBlocks();
  {
    std::expected<ParticlesTry, ParticlesFailure> first = BuildTry(test_particles.particles);
    ASSERT_TRUE(first.has_value());
    ApplyAddedParticlesWithIdAsSpeed(*first, six, 1);
    ASSERT_TRUE(GroupParticlesByBlock(*first, built->grid).has_value());
    ASSERT_TRUE(CommitTry(test_particles.particles, std::move(*first), 0.5).has_value());
  }
  const std::expected<ParticleFields, ParticlesFailure> before =
      BuildFieldsToRead(test_particles.particles, 0, built->grid.all_blocks());
  ASSERT_TRUE(before.has_value());
  const std::vector<std::uint64_t> committed_ids = CopyIdsOf(*before);
  const std::vector<Vec3> committed_positions = CopyOf(before->position, 6);
  ASSERT_EQ(committed_ids, (std::vector<std::uint64_t>{2, 4, 6, 1, 3, 5}));
  const std::vector<std::vector<std::byte>> committed_bytes =
      CopyCommittedBytes(ToStorage(test_particles.particles).arrays[0]);
  ASSERT_FALSE(committed_bytes[0].empty());

  std::expected<ParticlesTry, ParticlesFailure> second = BuildTry(test_particles.particles);
  ASSERT_TRUE(second.has_value());
  ASSERT_TRUE(GroupParticlesByBlock(*second, built->grid).has_value());

  // Between the two groupings: id 1 moves into block 2 and id 3 into block 0, and two particles are added (ids 7, 8).
  Vec3* position = ToStorage(test_particles.particles).arrays[0].position.for_try.data();
  position[3] = {.x = 4.75, .y = 0.25, .z = 0.25};  // Id 1, the fourth of the grouped order.
  position[4] = {.x = 1.5, .y = 0.5, .z = 0.5};  // Id 3.
  const std::array<TestParticle, 2> added_particles = {
      BuildSixOnThreeBlocks()[1],  // At {0.5,0.5,0.5}, in the cell {0,0,0}.
      BuildSixOnThreeBlocks()[0],  // At {5.5,0.5,0.5}, in the cell {5,0,0}.
  };
  ApplyAddedParticlesWithIdAsSpeed(*second, added_particles, 7);
  ASSERT_TRUE(GroupParticlesByBlock(*second, built->grid).has_value());

  const std::expected<ParticleFields, ParticlesFailure> after = BuildFieldsToRead(*second, 0, built->grid.all_blocks());
  ASSERT_TRUE(after.has_value());
  ASSERT_EQ(after->particle_count, 8U);
  // The new order from the cells: block 0 has {0,0,0} with ids 2, 4, 7 and {1,0,0} with ids 3, 6; block 1 has {5,0,0}
  // with id 8; block 2 has {9,0,0} with ids 1 and 5, since both are at 4.75 on x.
  EXPECT_EQ(CopyIdsOf(*after), (std::vector<std::uint64_t>{2, 4, 7, 3, 6, 8, 1, 5}));
  EXPECT_EQ(CopyOf(after->group_begin, 4), (std::vector<std::uint64_t>{0, 5, 6, 8}));
  // Every array followed its particle through both groupings.
  std::map<std::uint64_t, Vec3> expected_position;
  for (std::size_t index = 0; index < 6; ++index) {
    expected_position[committed_ids[index]] = committed_positions[index];
  }
  expected_position[1] = {.x = 4.75, .y = 0.25, .z = 0.25};
  expected_position[3] = {.x = 1.5, .y = 0.5, .z = 0.5};
  expected_position[7] = {.x = 0.5, .y = 0.5, .z = 0.5};
  expected_position[8] = {.x = 5.5, .y = 0.5, .z = 0.5};
  for (std::size_t index = 0; index < 8; ++index) {
    const std::uint64_t id = after->id[index];
    EXPECT_EQ(after->velocity.for_next_step[index].x, static_cast<double>(id)) << index;
    EXPECT_EQ(after->position[index].x, expected_position[id].x) << index;
    EXPECT_EQ(after->position_when_grouped[index].x, expected_position[id].x) << index;
    EXPECT_TRUE(ComputeIsMatrixOfId(after->fitted_velocity_change[index], id)) << index;
  }

  // The committed buffers were never written.
  const std::expected<ParticleFields, ParticlesFailure> still =
      BuildFieldsToRead(test_particles.particles, 0, built->grid.all_blocks());
  ASSERT_TRUE(still.has_value());
  EXPECT_EQ(CopyIdsOf(*still), committed_ids);
  EXPECT_EQ(CopyOf(still->position, 6).size(), committed_positions.size());
  for (std::size_t index = 0; index < 6; ++index) {
    EXPECT_EQ(still->position[index].x, committed_positions[index].x) << index;
  }
  EXPECT_EQ(test_particles.particles.particle_count(0), 6U);
  // Not one byte of any committed buffer changed, whatever its type.
  EXPECT_EQ(CopyCommittedBytes(ToStorage(test_particles.particles).arrays[0]), committed_bytes);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(GroupParticlesByBlock, ExtraArrays_FollowTheirParticleThroughTwoGroupings) {
  // A mixture of 3 liquids (fractions), snow (springy deformation and permanent volume change) and a springy solid
  // (springy deformation and plate side), each of 6 particles, grouped together.
  const std::array<MaterialParticlesSettings, 6> six_materials = BuildSixMaterials();
  std::array<MaterialParticlesSettings, 3> materials = {six_materials[1], six_materials[2], six_materials[3]};
  for (MaterialParticlesSettings& material : materials) {
    material.max_particle_count = kMaxParticleCount;
  }
  std::expected<TestParticles, ParticlesFailure> built_particles =
      BuildTestParticles(materials, kMaxAddedPerTry, kTestGridCellBlocks);
  ASSERT_TRUE(built_particles.has_value());
  TestParticles& test_particles = *built_particles;
  const auto built_grid = BuildThreeBlockGrid(kVersion, RunOn::kCpu);
  ASSERT_TRUE(built_grid.has_value());
  const std::vector<TestParticle> six = BuildSixOnThreeBlocks();
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(test_particles.particles);
  ASSERT_TRUE(particles_try.has_value());

  std::array<std::uint64_t, 3> first_ids{};
  for (std::size_t material = 0; material < 3; ++material) {
    NewParticlesArrays arrays = BuildNewParticlesArrays(six);
    std::vector<double> fractions;
    std::vector<Mat3> springy;
    std::vector<double> volume_change;
    std::vector<contact::PlateSide> plate_side;
    const std::uint64_t first_id = (material * 6) + 1;
    for (std::size_t particle = 0; particle < 6; ++particle) {
      const std::uint64_t id = first_id + particle;
      arrays.velocity[particle] = {.x = static_cast<double>(id), .y = 0, .z = 0};
      arrays.fitted_velocity_change[particle] = ToMatrixOfId(id);
      const double shift = 0.01 * static_cast<double>(id);
      fractions.insert(fractions.end(), {0.5, 0.25 - shift, 0.25 + shift});
      springy.push_back(ToMatrixOfId(id + 100));
      volume_change.push_back(static_cast<double>(id) * 0.5);
      plate_side.push_back({.plate_id = static_cast<std::uint32_t>(id), .side = contact::SolidSide::kAlongNormal});
    }
    NewParticles new_particles = arrays.ToNewParticles();
    if (material == 0) {
      new_particles.ingredient_fractions = fractions;
    } else {
      new_particles.springy_deformation = springy;
      if (material == 1) {
        new_particles.permanent_volume_change = volume_change;
      } else {
        new_particles.plate_side = plate_side;
      }
    }
    const std::expected<AddParticlesResult, ParticlesFailure> added =
        AddParticles(*particles_try, material, new_particles, AddReason::kFromSource);
    ASSERT_TRUE(added.has_value()) << material;
    ASSERT_EQ(added->first_id, first_id);
    first_ids[material] = added->first_id;
  }
  ASSERT_TRUE(GroupParticlesByBlock(*particles_try, built_grid->grid).has_value());

  // Exchange the positions of the first and the last particle of each material's grouped order, so the second grouping
  // moves them in a cycle that an in-place move that reads a place it already wrote would get wrong.
  for (std::size_t material = 0; material < 3; ++material) {
    Vec3* position = ToStorage(test_particles.particles).arrays[material].position.for_try.data();
    std::swap(position[0], position[5]);
  }
  ASSERT_TRUE(GroupParticlesByBlock(*particles_try, built_grid->grid).has_value());

  for (std::size_t material = 0; material < 3; ++material) {
    const std::expected<ParticleFields, ParticlesFailure> fields =
        BuildFieldsToRead(*particles_try, material, built_grid->grid.all_blocks());
    ASSERT_TRUE(fields.has_value()) << material;
    ASSERT_EQ(fields->particle_count, 6U) << material;
    // The reference: the first grouped order holds the particles 1, 3, 5, 0, 2, 4 of the six (the ids 2, 4, 6, 1, 3, 5
    // of a material with first id 1), so the exchange of its first and last position swapped the particles 1 and 4.
    std::array<Vec3, 6> positions{};
    for (std::size_t particle = 0; particle < 6; ++particle) {
      positions[particle] = six[particle].position;
    }
    std::swap(positions[1], positions[4]);
    std::vector<std::uint64_t> ids;
    ids.reserve(6);
    for (std::size_t particle = 0; particle < 6; ++particle) {
      ids.push_back(first_ids[material] + particle);
    }
    const GroupedParticles reference =
        BuildGroupingReference(built_grid->grid.tables(RunOn::kCpu), positions, ids, std::vector<std::uint8_t>(6, 0));
    EXPECT_EQ(FindFirstGroupingDifference(reference, *fields), "") << material;
    for (std::size_t index = 0; index < 6; ++index) {
      const std::uint64_t id = fields->id[index];
      EXPECT_EQ(fields->velocity.for_next_step[index].x, static_cast<double>(id)) << material << " " << index;
      EXPECT_TRUE(ComputeIsMatrixOfId(fields->fitted_velocity_change[index], id)) << material << " " << index;
      if (material == 0) {
        const double shift = 0.01 * static_cast<double>(id);
        EXPECT_EQ(fields->ingredient_fractions[(index * 3) + 0], 0.5) << index;
        EXPECT_EQ(fields->ingredient_fractions[(index * 3) + 1], 0.25 - shift) << index;
        EXPECT_EQ(fields->ingredient_fractions[(index * 3) + 2], 0.25 + shift) << index;
      } else {
        EXPECT_TRUE(ComputeIsMatrixOfId(fields->springy_deformation[index], id + 100)) << material << " " << index;
      }
      if (material == 1) {
        EXPECT_EQ(fields->permanent_volume_change[index], static_cast<double>(id) * 0.5) << index;
      }
      if (material == 2) {
        EXPECT_EQ(fields->plate_side[index].plate_id, id) << index;
        EXPECT_EQ(fields->plate_side[index].side, contact::SolidSide::kAlongNormal) << index;
      }
    }
  }
}

TEST(GroupParticlesByBlock, MoreBlocksThanLimit_IsTooManyParticles) {
  TestParticles test_particles = BuildLiquidParticles(2);
  const auto built = BuildThreeBlockGrid(kVersion, RunOn::kCpu);
  ASSERT_TRUE(built.has_value());
  const std::vector<TestParticle> six = BuildSixOnThreeBlocks();
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(test_particles.particles);
  ASSERT_TRUE(particles_try.has_value());
  ApplyAddedParticlesWithIdAsSpeed(*particles_try, six, 1);
  const std::expected<void, ParticlesFailure> grouped = GroupParticlesByBlock(*particles_try, built->grid);
  ASSERT_FALSE(grouped.has_value());
  EXPECT_EQ(grouped.error().error, ParticlesError::kTooManyParticles);
  EXPECT_EQ(grouped.error().magnitude, 3.0);
  EXPECT_EQ(particles_try->waiting_count(), 6U);
}

TEST(GroupParticlesByBlock, MarkedParticles_AreDroppedEvenOutsideTheGrid) {
  TestParticles test_particles = BuildLiquidParticles(kTestGridCellBlocks);
  const auto built = BuildThreeBlockGrid(kVersion, RunOn::kCpu);
  ASSERT_TRUE(built.has_value());
  const std::vector<TestParticle> six = BuildSixOnThreeBlocks();
  {
    std::expected<ParticlesTry, ParticlesFailure> first = BuildTry(test_particles.particles);
    ASSERT_TRUE(first.has_value());
    ApplyAddedParticlesWithIdAsSpeed(*first, six, 1);
    ASSERT_TRUE(GroupParticlesByBlock(*first, built->grid).has_value());
    ASSERT_TRUE(CommitTry(test_particles.particles, std::move(*first), 0.5).has_value());
  }
  // Grouped order is 2, 4, 6, 1, 3, 5. Index 1 (id 4) is removed, index 4 (id 3) is replaced by a split, and id 3 lies
  // outside the grid, where only a particle that is kept is an error.
  ToStorage(test_particles.particles).arrays[0].position.committed.data()[4] = kOutsideGrid;
  std::expected<ParticlesTry, ParticlesFailure> second = BuildTry(test_particles.particles);
  ASSERT_TRUE(second.has_value());
  const std::array<std::size_t, 1> removed_index = {1};
  ASSERT_TRUE(RemoveParticles(*second, 0, removed_index, RemoveReason::kLeftDomain).has_value());
  ASSERT_TRUE(ApplyRemovalMarkForTest(*second, 0, 4, 255).has_value());
  ASSERT_TRUE(GroupParticlesByBlock(*second, built->grid).has_value());
  const std::expected<ParticleFields, ParticlesFailure> fields =
      BuildFieldsToRead(*second, 0, built->grid.all_blocks());
  ASSERT_TRUE(fields.has_value());
  EXPECT_EQ(CopyIdsOf(*fields), (std::vector<std::uint64_t>{2, 6, 1, 5}));
  EXPECT_EQ(CopyOf(fields->group_begin, 4), (std::vector<std::uint64_t>{0, 2, 3, 4}));
  // The grouping cleared the marks, so the try commits.
  ASSERT_TRUE(CommitTry(test_particles.particles, std::move(*second), 1.0).has_value());
  EXPECT_EQ(test_particles.particles.particle_count(0), 4U);
}

TEST(ComputeGroupingKey, RemovedOrOutsideOrInside_GivesTheStatedKey) {
  const auto built = BuildThreeBlockGrid(kVersion, RunOn::kCpu);
  ASSERT_TRUE(built.has_value());
  const grid::GridTables tables = built->grid.tables(RunOn::kCpu);
  const Vec3 in_cell_one_zero_zero{.x = 1.5, .y = 0.5, .z = 0.5};  // Block 0, place 1.
  const Vec3 in_small_cell{.x = 4.75, .y = 0.25, .z = 0.25};  // Block 2, place 1.
  EXPECT_EQ(ComputeGroupingKey(tables, in_cell_one_zero_zero, 0), 1U);
  EXPECT_EQ(ComputeGroupingKey(tables, in_small_cell, 0), (2U * 64U) + 1U);
  EXPECT_EQ(ComputeGroupingKey(tables, kOutsideGrid, 0), kOutsideGridGroupingKey);
  EXPECT_EQ(ComputeGroupingKey(tables, in_small_cell, 1), kDroppedGroupingKey);
  EXPECT_EQ(ComputeGroupingKey(tables, in_small_cell, 255), kDroppedGroupingKey);
  EXPECT_EQ(ComputeGroupingKey(tables, kOutsideGrid, 3), kDroppedGroupingKey);
}

// Commits the six on the three-block grid and starts another try on them.
struct GroupedSix {
  TestParticles test_particles;
  grid::TestGrid grid;
};

GroupedSix BuildGroupedSix(grid::GridVersion version) {
  TestParticles test_particles = BuildLiquidParticles(kTestGridCellBlocks);
  auto built = BuildThreeBlockGrid(version, RunOn::kCpu);
  EXPECT_TRUE(built.has_value());
  const std::vector<TestParticle> six = BuildSixOnThreeBlocks();
  std::expected<ParticlesTry, ParticlesFailure> first = BuildTry(test_particles.particles);
  EXPECT_TRUE(first.has_value());
  ApplyAddedParticlesWithIdAsSpeed(*first, six, 1);
  EXPECT_TRUE(GroupParticlesByBlock(*first, built->grid).has_value());
  EXPECT_TRUE(CommitTry(test_particles.particles, std::move(*first), 0.5).has_value());
  return {.test_particles = std::move(test_particles), .grid = std::move(*built)};
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(GroupParticlesByBlock, RemovedParticleOutsideGrid_IsDropped) {
  GroupedSix grouped = BuildGroupedSix(kVersion);
  // Grouped order is 2, 4, 6, 1, 3, 5. Id 3 (index 4) left the domain: it lies outside the grid, as a particle does
  // that passed an open side in the step before.
  MaterialStorage& arrays = ToStorage(grouped.test_particles.particles).arrays[0];
  arrays.position.committed.data()[4] = kOutsideGrid;
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(grouped.test_particles.particles);
  ASSERT_TRUE(particles_try.has_value());
  const std::array<std::size_t, 1> outside_index = {4};
  ASSERT_TRUE(RemoveParticles(*particles_try, 0, outside_index, RemoveReason::kLeftDomain).has_value());
  // Kept, the particle would be kOutsideGrid; removed, the grouping drops it without looking where it is.
  const std::expected<void, ParticlesFailure> regrouped = GroupParticlesByBlock(*particles_try, grouped.grid.grid);
  ASSERT_TRUE(regrouped.has_value());
  const std::expected<ParticleFields, ParticlesFailure> fields =
      BuildFieldsToRead(*particles_try, 0, grouped.grid.grid.all_blocks());
  ASSERT_TRUE(fields.has_value());
  EXPECT_EQ(CopyIdsOf(*fields), (std::vector<std::uint64_t>{2, 4, 6, 1, 5}));
  EXPECT_EQ(CopyOf(fields->group_begin, 4), (std::vector<std::uint64_t>{0, 3, 4, 5}));
  EXPECT_TRUE(CommitTry(grouped.test_particles.particles, std::move(*particles_try), 1.0).has_value());
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(GroupParticlesByBlock, ArrayWrittenForSomeBlocks_GroupsTheNewestValueOfEachBlock) {
  GroupedSix grouped = BuildGroupedSix(kVersion);
  Particles& particles = grouped.test_particles.particles;
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(particles);
  ASSERT_TRUE(particles_try.has_value());
  const std::expected<ParticleFieldsToChange, ParticlesFailure> fields = BuildFieldsToChange(
      *particles_try,
      0,
      {.first_block = 0, .block_count = 1},
      ToFieldList({Field::kVelocityForNextStep})
  );
  ASSERT_TRUE(fields.has_value());
  ASSERT_EQ(fields->particle_count, 3U);
  // The speeds of the grouped order are 2, 4, 6, 1, 3, 5. Block 0 holds the first three: its velocities are written,
  // and the velocities of the other blocks are still in the committed buffer.
  for (std::size_t particle = 0; particle < 3; ++particle) {
    fields->velocity.for_next_step.write[particle] = {.x = 100.0 + static_cast<double>(particle), .y = 0, .z = 0};
  }
  ASSERT_TRUE(GroupParticlesByBlock(*particles_try, grouped.grid.grid).has_value());
  const std::expected<ParticleFields, ParticlesFailure> read =
      BuildFieldsToRead(*particles_try, 0, grouped.grid.grid.all_blocks());
  ASSERT_TRUE(read.has_value());
  EXPECT_EQ(CopyIdsOf(*read), (std::vector<std::uint64_t>{2, 4, 6, 1, 3, 5}));
  const std::vector<Vec3> velocities = CopyOf(read->velocity.for_next_step, 6);
  const std::array<double, 6> expected_speeds = {100, 101, 102, 1, 3, 5};
  for (std::size_t particle = 0; particle < 6; ++particle) {
    EXPECT_EQ(velocities[particle].x, expected_speeds[particle]) << particle;
  }
  // The grouping wrote every block of every array, so the commit finds nothing partly written.
  EXPECT_TRUE(CommitTry(particles, std::move(*particles_try), 1.0).has_value());
}

TEST(GroupParticlesByBlock, KeptParticlesOutsideGrid_ReportLowestIdNotFirstItem) {
  GroupedSix grouped = BuildGroupedSix(kVersion);
  // Grouped order is 2, 4, 6, 1, 3, 5. Index 2 (id 6) comes before index 3 (id 1), and both lie outside the grid.
  MaterialStorage& arrays = ToStorage(grouped.test_particles.particles).arrays[0];
  arrays.position.committed.data()[2] = kOutsideGrid;
  arrays.position.committed.data()[3] = kOutsideGrid;
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(grouped.test_particles.particles);
  ASSERT_TRUE(particles_try.has_value());
  const std::expected<void, ParticlesFailure> regrouped = GroupParticlesByBlock(*particles_try, grouped.grid.grid);
  ASSERT_FALSE(regrouped.has_value());
  EXPECT_EQ(regrouped.error().error, ParticlesError::kOutsideGrid);
  EXPECT_EQ(regrouped.error().particle_id, 1U);
  EXPECT_EQ(regrouped.error().material_index, 0U);
  EXPECT_EQ(particles_try->particle_count(0), 6U);
  EXPECT_EQ(particles_try->waiting_count(), 0U);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(GroupParticlesByBlock, OutsideInTwoMaterials_NamesTheLowestIdOfAllMaterials) {
  // Two liquids. Material 1 receives the ids 1 to 6 and material 0 the ids 7 to 12, so the higher-index material holds
  // the lower failing id: id 2 of material 1 is outside the grid, and so is id 8 of material 0.
  const std::array<MaterialParticlesSettings, 2> materials = {
      MaterialParticlesSettings{.material_id = 1, .max_particle_count = kMaxParticleCount},
      MaterialParticlesSettings{.material_id = 2, .max_particle_count = kMaxParticleCount},
  };
  std::expected<TestParticles, ParticlesFailure> built_particles =
      BuildTestParticles(materials, kMaxAddedPerTry, kTestGridCellBlocks);
  ASSERT_TRUE(built_particles.has_value());
  const auto built_grid = BuildThreeBlockGrid(kVersion, RunOn::kCpu);
  ASSERT_TRUE(built_grid.has_value());
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(built_particles->particles);
  ASSERT_TRUE(particles_try.has_value());
  const std::array<std::size_t, 2> material_order = {1, 0};
  for (std::size_t step = 0; step < material_order.size(); ++step) {
    std::vector<TestParticle> six = BuildSixOnThreeBlocks();
    six[1].position = kOutsideGrid;
    const NewParticlesArrays arrays = BuildNewParticlesArrays(six);
    const std::expected<AddParticlesResult, ParticlesFailure> added =
        AddParticles(*particles_try, material_order[step], arrays.ToNewParticles(), AddReason::kFromSource);
    ASSERT_TRUE(added.has_value()) << step;
    ASSERT_EQ(added->first_id, (step * 6) + 1);
  }

  const std::expected<void, ParticlesFailure> grouped = GroupParticlesByBlock(*particles_try, built_grid->grid);
  ASSERT_FALSE(grouped.has_value());
  EXPECT_EQ(grouped.error().error, ParticlesError::kOutsideGrid);
  EXPECT_EQ(grouped.error().particle_id, 2U);
  EXPECT_EQ(grouped.error().material_index, 1U);
}

TEST(GroupParticlesByBlock, MissingOrderBuffers_IsInternalFault) {
  TestParticles test_particles = BuildLiquidParticles(kTestGridCellBlocks);
  const auto built = BuildThreeBlockGrid(kVersion, RunOn::kCpu);
  ASSERT_TRUE(built.has_value());
  const std::vector<TestParticle> six = BuildSixOnThreeBlocks();
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(test_particles.particles);
  ASSERT_TRUE(particles_try.has_value());
  ApplyAddedParticlesWithIdAsSpeed(*particles_try, six, 1);
  // BuildParticles always makes the order buffers, so a missing set is made by hand.
  ToStorage(test_particles.particles).order_buffers.reset();
  const std::expected<void, ParticlesFailure> grouped = GroupParticlesByBlock(*particles_try, built->grid);
  ASSERT_FALSE(grouped.has_value());
  EXPECT_EQ(grouped.error().error, ParticlesError::kInternalFault);
  EXPECT_EQ(grouped.error().material_index, 0U);
  // The try is as it was: the six still wait and none is grouped.
  EXPECT_EQ(particles_try->waiting_count(), 6U);
  EXPECT_EQ(particles_try->particle_count(0), 0U);
}

TEST(CheckGrouping, AfterAdd_IsStale) {
  GroupedSix grouped = BuildGroupedSix(kVersion);
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(grouped.test_particles.particles);
  ASSERT_TRUE(particles_try.has_value());
  EXPECT_TRUE(CheckGrouping(*particles_try, grouped.grid.grid, {.max_move_since_grouped = 1.0}).has_value());
  const std::vector<TestParticle> one = {BuildSixOnThreeBlocks()[0]};
  ApplyAddedParticlesWithIdAsSpeed(*particles_try, one, 7);
  const std::expected<void, ParticlesFailure> stale =
      CheckGrouping(*particles_try, grouped.grid.grid, {.max_move_since_grouped = 1.0});
  ASSERT_FALSE(stale.has_value());
  EXPECT_EQ(stale.error().error, ParticlesError::kGroupingStale);
  ASSERT_TRUE(GroupParticlesByBlock(*particles_try, grouped.grid.grid).has_value());
  EXPECT_TRUE(CheckGrouping(*particles_try, grouped.grid.grid, {.max_move_since_grouped = 1.0}).has_value());
}

TEST(CheckGrouping, AfterRemove_IsStale) {
  GroupedSix grouped = BuildGroupedSix(kVersion);
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(grouped.test_particles.particles);
  ASSERT_TRUE(particles_try.has_value());
  EXPECT_TRUE(CheckGrouping(*particles_try, grouped.grid.grid, {.max_move_since_grouped = 1.0}).has_value());
  const std::array<std::size_t, 1> removed_index = {2};
  ASSERT_TRUE(RemoveParticles(*particles_try, 0, removed_index, RemoveReason::kThroughOutlet).has_value());
  const std::expected<void, ParticlesFailure> stale =
      CheckGrouping(*particles_try, grouped.grid.grid, {.max_move_since_grouped = 1.0});
  ASSERT_FALSE(stale.has_value());
  EXPECT_EQ(stale.error().error, ParticlesError::kGroupingStale);
  ASSERT_TRUE(GroupParticlesByBlock(*particles_try, grouped.grid.grid).has_value());
  EXPECT_TRUE(CheckGrouping(*particles_try, grouped.grid.grid, {.max_move_since_grouped = 1.0}).has_value());
}

TEST(CheckGrouping, GridOfAnotherVersion_IsStale) {
  GroupedSix grouped = BuildGroupedSix(kVersion);
  const auto newer = BuildThreeBlockGrid({.value = 2}, RunOn::kCpu);
  ASSERT_TRUE(newer.has_value());
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(grouped.test_particles.particles);
  ASSERT_TRUE(particles_try.has_value());
  const std::expected<void, ParticlesFailure> stale =
      CheckGrouping(*particles_try, newer->grid, {.max_move_since_grouped = 1.0});
  ASSERT_FALSE(stale.has_value());
  EXPECT_EQ(stale.error().error, ParticlesError::kGroupingStale);
}

TEST(CheckGrouping, MovedTooFar_FailsForLowestId) {
  GroupedSix grouped = BuildGroupedSix(kVersion);
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(grouped.test_particles.particles);
  ASSERT_TRUE(particles_try.has_value());
  // Group again so that the try's position_when_grouped holds the positions; the grouped order is 2, 4, 6, 1, 3, 5.
  ASSERT_TRUE(GroupParticlesByBlock(*particles_try, grouped.grid.grid).has_value());
  Vec3* position = ToStorage(grouped.test_particles.particles).arrays[0].position.for_try.data();
  // Limit 0.25 m. Id 1 (index 3) moves exactly the limit on x: not above it. Id 5 (index 5) moves 0.5 m on x. Id 4
  // (index 1) moves 0.5 m on y and 0.375 m on x: above on both, the largest excess 0.25 m. Id 4 is the lowest.
  position[3].x += 0.25;
  position[5].x += 0.5;
  position[1].y += 0.5;
  position[1].x += 0.375;
  const std::expected<void, ParticlesFailure> moved =
      CheckGrouping(*particles_try, grouped.grid.grid, {.max_move_since_grouped = 0.25});
  ASSERT_FALSE(moved.has_value());
  EXPECT_EQ(moved.error().error, ParticlesError::kMovedTooFarSinceGrouped);
  EXPECT_EQ(moved.error().particle_id, 4U);
  EXPECT_EQ(moved.error().magnitude, 0.25);
  EXPECT_EQ(moved.error().material_index, 0U);
  // With the limit at the largest move, nothing is above it.
  EXPECT_TRUE(CheckGrouping(*particles_try, grouped.grid.grid, {.max_move_since_grouped = 0.5}).has_value());
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(CheckGrouping, PositionWrittenForSomeBlocks_MeasuresTheNewestPositionOfEachBlock) {
  GroupedSix grouped = BuildGroupedSix(kVersion);
  Particles& particles = grouped.test_particles.particles;
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(particles);
  ASSERT_TRUE(particles_try.has_value());
  const std::expected<ParticleFieldsToChange, ParticlesFailure> fields =
      BuildFieldsToChange(*particles_try, 0, {.first_block = 0, .block_count = 1}, ToFieldList({Field::kPosition}));
  ASSERT_TRUE(fields.has_value());
  ASSERT_EQ(fields->particle_count, 3U);
  // Block 0 holds the ids 2, 4 and 6. Each moves 0.3 m on y. The other blocks did not move, and their newest positions
  // are still in the committed buffer.
  for (std::size_t particle = 0; particle < 3; ++particle) {
    Vec3 position = fields->position.read[particle];
    position.y += 0.3;
    fields->position.write[particle] = position;
  }
  EXPECT_TRUE(CheckGrouping(*particles_try, grouped.grid.grid, {.max_move_since_grouped = 0.5}).has_value());
  const std::expected<void, ParticlesFailure> moved =
      CheckGrouping(*particles_try, grouped.grid.grid, {.max_move_since_grouped = 0.2});
  ASSERT_FALSE(moved.has_value());
  EXPECT_EQ(moved.error().error, ParticlesError::kMovedTooFarSinceGrouped);
  EXPECT_EQ(moved.error().particle_id, 2U);
  EXPECT_NEAR(moved.error().magnitude, 0.1, 1e-15);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(CheckGrouping, WrittenMarksOfNoSize_IsInternalFault) {
  GroupedSix grouped = BuildGroupedSix(kVersion);
  Particles& particles = grouped.test_particles.particles;
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(particles);
  ASSERT_TRUE(particles_try.has_value());
  ASSERT_TRUE(
      BuildFieldsToChange(*particles_try, 0, {.first_block = 0, .block_count = 1}, ToFieldList({Field::kPosition}))
          .has_value()
  );
  // The marks have one entry for each block, so a buffer of no size is made by hand. The fill reads them and fails.
  ToStorage(particles).arrays[0].written_marks = Buffer<FieldList>();
  const std::expected<void, ParticlesFailure> checked =
      CheckGrouping(*particles_try, grouped.grid.grid, {.max_move_since_grouped = 0.5});
  ASSERT_FALSE(checked.has_value());
  EXPECT_EQ(checked.error().error, ParticlesError::kInternalFault);
  EXPECT_EQ(checked.error().material_index, 0U);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(CheckGrouping, MovedTooFar_NamesLowestId) {
  GroupedSix grouped = BuildGroupedSix(kVersion);
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(grouped.test_particles.particles);
  ASSERT_TRUE(particles_try.has_value());
  const std::expected<ParticleFieldsToChange, ParticlesFailure> fields =
      BuildFieldsToChange(*particles_try, 0, grouped.grid.grid.all_blocks(), ToFieldList({Field::kPosition}));
  ASSERT_TRUE(fields.has_value());
  ASSERT_EQ(fields->particle_count, 6U);
  // The grouped order is the ids 2, 4, 6, 1, 3, 5. With the limit 0.1 m, the ids 4, 6 and 5 move 0.2 m on y, which is
  // above it, and the id 3 moves 0.05 m, which is not. The lowest of the three is 4.
  constexpr std::array<double, 6> kMovesOnY = {0, 0.2, 0.2, 0, 0.05, 0.2};
  for (std::size_t particle = 0; particle < 6; ++particle) {
    Vec3 position = fields->position.read[particle];
    position.y += kMovesOnY[particle];
    fields->position.write[particle] = position;
  }
  const std::expected<void, ParticlesFailure> moved =
      CheckGrouping(*particles_try, grouped.grid.grid, {.max_move_since_grouped = 0.1});
  ASSERT_FALSE(moved.has_value());
  EXPECT_EQ(moved.error().error, ParticlesError::kMovedTooFarSinceGrouped);
  EXPECT_EQ(moved.error().particle_id, 4U);
  EXPECT_EQ(moved.error().material_index, 0U);
  EXPECT_NEAR(moved.error().magnitude, 0.1, 1e-15);
}

TEST(CheckGrouping, MoveIsMeasuredFromTheTrysGrouping) {
  GroupedSix grouped = BuildGroupedSix(kVersion);
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(grouped.test_particles.particles);
  ASSERT_TRUE(particles_try.has_value());
  ASSERT_TRUE(GroupParticlesByBlock(*particles_try, grouped.grid.grid).has_value());
  // Index 0 is id 2, in the cell {0,0,0}. It moves 0.25 m on x, still in that cell, and the try groups again: its own
  // position_when_grouped now differs from the committed one by 0.25 m.
  Vec3* position = ToStorage(grouped.test_particles.particles).arrays[0].position.for_try.data();
  position[0].x += 0.25;
  ASSERT_TRUE(GroupParticlesByBlock(*particles_try, grouped.grid.grid).has_value());
  ASSERT_EQ(position[0].x, 0.75);
  const GroupingSettings settings{.max_move_since_grouped = 0.125};
  // Measured from the committed value the move would be 0.25 m, above the limit; from the try's grouping it is 0.
  EXPECT_TRUE(CheckGrouping(*particles_try, grouped.grid.grid, settings).has_value());
  position[0].x += 0.125;
  EXPECT_TRUE(CheckGrouping(*particles_try, grouped.grid.grid, settings).has_value());
  position[0].x += 0.0625;
  const std::expected<void, ParticlesFailure> moved = CheckGrouping(*particles_try, grouped.grid.grid, settings);
  ASSERT_FALSE(moved.has_value());
  EXPECT_EQ(moved.error().error, ParticlesError::kMovedTooFarSinceGrouped);
  EXPECT_EQ(moved.error().particle_id, 2U);
  EXPECT_EQ(moved.error().magnitude, 0.0625);
}

// The index of the particle with `id` among `ids`, the try buffer of the ids of a material after a grouping.
std::size_t FindIndexOfId(std::span<const std::uint64_t> ids, std::uint64_t id) {
  for (std::size_t index = 0; index < ids.size(); ++index) {
    if (ids[index] == id) {
      return index;
    }
  }
  ADD_FAILURE() << "id " << id << " is not in the try buffer";
  return 0;
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(CheckGrouping, MovedInTwoMaterials_NamesTheLowestIdOfAllMaterials) {
  // Two liquids. Material 1 receives the ids 1 to 6 and material 0 the ids 7 to 12, so the higher-index material holds
  // the lower failing id: id 3 of material 1 moves 0.2 m, and id 8 of material 0 moves 0.5 m.
  const std::array<MaterialParticlesSettings, 2> materials = {
      MaterialParticlesSettings{.material_id = 1, .max_particle_count = kMaxParticleCount},
      MaterialParticlesSettings{.material_id = 2, .max_particle_count = kMaxParticleCount},
  };
  std::expected<TestParticles, ParticlesFailure> built_particles =
      BuildTestParticles(materials, kMaxAddedPerTry, kTestGridCellBlocks);
  ASSERT_TRUE(built_particles.has_value());
  const auto built_grid = BuildThreeBlockGrid(kVersion, RunOn::kCpu);
  ASSERT_TRUE(built_grid.has_value());
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(built_particles->particles);
  ASSERT_TRUE(particles_try.has_value());
  const std::array<std::size_t, 2> material_order = {1, 0};
  for (const std::size_t material_index : material_order) {
    const std::vector<TestParticle> six = BuildSixOnThreeBlocks();
    const NewParticlesArrays arrays = BuildNewParticlesArrays(six);
    ASSERT_TRUE(
        AddParticles(*particles_try, material_index, arrays.ToNewParticles(), AddReason::kFromSource).has_value()
    );
  }
  ASSERT_TRUE(GroupParticlesByBlock(*particles_try, built_grid->grid).has_value());
  ParticlesStorage& storage = ToStorage(built_particles->particles);
  const std::size_t index_in_material_one =
      FindIndexOfId(std::span<const std::uint64_t>(storage.arrays[1].id.for_try.data(), 6), 3);
  const std::size_t index_in_material_zero =
      FindIndexOfId(std::span<const std::uint64_t>(storage.arrays[0].id.for_try.data(), 6), 8);
  storage.arrays[1].position.for_try.data()[index_in_material_one].y += 0.2;
  storage.arrays[0].position.for_try.data()[index_in_material_zero].x += 0.5;

  const std::expected<void, ParticlesFailure> moved =
      CheckGrouping(*particles_try, built_grid->grid, {.max_move_since_grouped = 0.125});
  ASSERT_FALSE(moved.has_value());
  EXPECT_EQ(moved.error().error, ParticlesError::kMovedTooFarSinceGrouped);
  EXPECT_EQ(moved.error().particle_id, 3U);
  EXPECT_EQ(moved.error().material_index, 1U);
  EXPECT_NEAR(moved.error().magnitude, 0.2 - 0.125, 1e-15);
  // With the limit above the move of id 3 only id 8 is left, in material 0.
  const std::expected<void, ParticlesFailure> only_eight =
      CheckGrouping(*particles_try, built_grid->grid, {.max_move_since_grouped = 0.25});
  ASSERT_FALSE(only_eight.has_value());
  EXPECT_EQ(only_eight.error().particle_id, 8U);
  EXPECT_EQ(only_eight.error().material_index, 0U);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(GroupParticlesByBlock, RemovalMarks_AreClearAfterGrouping_ALaterRemovalDropsOnlyItsOwn) {
  GroupedSix grouped = BuildGroupedSix(kVersion);
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(grouped.test_particles.particles);
  ASSERT_TRUE(particles_try.has_value());
  const MaterialStorage& arrays = ToStorage(grouped.test_particles.particles).arrays[0];
  // The grouped order is 2, 4, 6, 1, 3, 5. The indices 1, 2 and 3 (ids 4, 6 and 1) are removed.
  const std::array<std::size_t, 3> removed_indices = {1, 2, 3};
  ASSERT_TRUE(RemoveParticles(*particles_try, 0, removed_indices, RemoveReason::kLeftDomain).has_value());
  ASSERT_TRUE(GroupParticlesByBlock(*particles_try, grouped.grid.grid).has_value());
  ASSERT_EQ(particles_try->particle_count(0), 3U);
  for (std::size_t index = 0; index < kSixOnThreeBlocksCount; ++index) {
    EXPECT_EQ(arrays.removal_marks.data()[index], 0U) << index;
  }
  // The regrouped particles stand 2, 3, 5. One new removal at index 0 must drop id 2 and nothing else: a mark left
  // behind by the first removal would drop more.
  const std::array<std::size_t, 1> removed_again = {0};
  ASSERT_TRUE(RemoveParticles(*particles_try, 0, removed_again, RemoveReason::kLeftDomain).has_value());
  ASSERT_TRUE(GroupParticlesByBlock(*particles_try, grouped.grid.grid).has_value());
  EXPECT_EQ(particles_try->particle_count(0), 2U);
  EXPECT_EQ(arrays.id.for_try.data()[0], 3U);
  EXPECT_EQ(arrays.id.for_try.data()[1], 5U);
}

TEST(CheckGrouping, ZeroLimit_FailsForAnyMove) {
  GroupedSix grouped = BuildGroupedSix(kVersion);
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(grouped.test_particles.particles);
  ASSERT_TRUE(particles_try.has_value());
  ASSERT_TRUE(GroupParticlesByBlock(*particles_try, grouped.grid.grid).has_value());
  EXPECT_TRUE(CheckGrouping(*particles_try, grouped.grid.grid, {.max_move_since_grouped = 0}).has_value());
  ToStorage(grouped.test_particles.particles).arrays[0].position.for_try.data()[0].z += 0.125;
  const std::expected<void, ParticlesFailure> moved =
      CheckGrouping(*particles_try, grouped.grid.grid, {.max_move_since_grouped = 0});
  ASSERT_FALSE(moved.has_value());
  EXPECT_EQ(moved.error().particle_id, 2U);
  EXPECT_EQ(moved.error().magnitude, 0.125);
}

}  // namespace
}  // namespace fluidity::particles
