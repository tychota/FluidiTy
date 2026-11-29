#include "fluidity/particles/particles_snapshot.h"

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "fluidity/base/run_on.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/particles/add_particles.h"
#include "fluidity/particles/group_particles_by_block.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particles.h"
#include "fluidity/particles/particles_error.h"
#include "fluidity/particles/particles_storage.h"
#include "fluidity/particles/particles_try.h"
#include "fluidity/particles/testing/particles_support.h"
#include "fluidity/particles/testing/snapshot_support.h"

namespace fluidity::particles {
namespace {

constexpr grid::GridVersion kVersion{.value = 1};
constexpr std::size_t kMaxAddedPerTry = 8;
constexpr std::size_t kParticlesEach = 4;

std::array<MaterialParticlesSettings, 1> BuildOneLiquid() {
  return {{{.material_id = 1, .max_particle_count = 100}}};
}

// The mixture of 3 liquids and the snow of the six materials.
std::array<MaterialParticlesSettings, 2> BuildMixtureAndSnow() {
  const std::array<MaterialParticlesSettings, 6> six = BuildSixMaterials();
  return {six[1], six[2]};
}

// One liquid with the six on three blocks, grouped on `grid` and committed: the ids stand 2, 4, 6 | 1 | 3, 5.
TestParticles BuildSixLiquid(const grid::TestGrid& grid) {
  const std::array<MaterialParticlesSettings, 1> materials = BuildOneLiquid();
  std::expected<TestParticles, ParticlesFailure> built =
      BuildTestParticles(materials, kMaxAddedPerTry, kTestGridCellBlocks);
  EXPECT_TRUE(built.has_value());
  const std::vector<TestParticle> six = BuildSixOnThreeBlocks();
  const NewParticlesArrays arrays = BuildNewParticlesArrays(six);
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(built->particles);
  EXPECT_TRUE(particles_try.has_value());
  EXPECT_TRUE(AddParticles(*particles_try, 0, arrays.ToNewParticles(), AddReason::kFromSource).has_value());
  EXPECT_TRUE(GroupParticlesByBlock(*particles_try, grid.grid).has_value());
  EXPECT_TRUE(CommitTry(built->particles, std::move(*particles_try), 0.5).has_value());
  return std::move(*built);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ReadSnapshot, OutputFields_CarryConstantArrays) {
  const auto grid = BuildThreeBlockGrid(kVersion, RunOn::kCpu);
  ASSERT_TRUE(grid.has_value());
  const std::array<MaterialParticlesSettings, 2> materials = BuildMixtureAndSnow();
  std::expected<TestParticles, ParticlesFailure> built =
      BuildTestParticles(materials, kMaxAddedPerTry, kTestGridCellBlocks);
  ASSERT_TRUE(built.has_value());
  ASSERT_TRUE(ApplyAddOfEveryMaterial(built->particles, grid->grid, kParticlesEach).has_value());

  const std::expected<ParticlesSnapshot, ParticlesFailure> output =
      ReadSnapshot(built->particles, kOutputSnapshotFields);
  const std::expected<ParticlesSnapshot, ParticlesFailure> full = ReadSnapshot(built->particles, SnapshotFields{});
  ASSERT_TRUE(output.has_value());
  ASSERT_TRUE(full.has_value());
  EXPECT_FALSE(output->is_full);
  EXPECT_TRUE(full->is_full);
  EXPECT_EQ(output->time, 0.25);
  EXPECT_EQ(output->state_version, 1U);
  EXPECT_EQ(output->next_particle_id, 1 + (2 * kParticlesEach));
  ASSERT_EQ(output->materials.size(), 2U);

  const ParticlesSnapshot::Material& mixture = output->materials[0];
  const ParticlesSnapshot::Material& snow = output->materials[1];
  for (const ParticlesSnapshot::Material& material : output->materials) {
    EXPECT_EQ(material.particle_count, kParticlesEach);
    EXPECT_EQ(material.id.size(), kParticlesEach);
    EXPECT_EQ(material.rest_volume.size(), kParticlesEach);
    EXPECT_EQ(material.size_level.size(), kParticlesEach);
    EXPECT_EQ(material.position.size(), kParticlesEach);
    EXPECT_EQ(material.velocity_for_next_step.size(), kParticlesEach);
    EXPECT_EQ(material.volume_ratio.size(), kParticlesEach);
    EXPECT_TRUE(material.mass.empty());
    EXPECT_TRUE(material.fitted_velocity_change.empty());
    EXPECT_TRUE(material.flags.empty());
    EXPECT_TRUE(material.springy_deformation.empty());
    EXPECT_TRUE(material.permanent_volume_change.empty());
    EXPECT_TRUE(material.plate_side.empty());
    EXPECT_TRUE(material.merge_wait_passes.empty());
    EXPECT_TRUE(material.position_when_grouped.empty());
  }
  EXPECT_EQ(mixture.ingredient_fractions.size(), 3 * kParticlesEach);
  EXPECT_TRUE(snow.ingredient_fractions.empty());
  // The arrays it carries are the committed ones of the full snapshot.
  for (std::size_t material_index = 0; material_index < 2; ++material_index) {
    const ParticlesSnapshot::Material& from_output = output->materials[material_index];
    const ParticlesSnapshot::Material& from_full = full->materials[material_index];
    EXPECT_EQ(from_output.id, from_full.id);
    EXPECT_EQ(from_output.size_level, from_full.size_level);
    EXPECT_EQ(from_output.ingredient_fractions, from_full.ingredient_fractions);
    ASSERT_EQ(from_output.position.size(), from_full.position.size());
    for (std::size_t index = 0; index < from_full.position.size(); ++index) {
      EXPECT_EQ(from_output.position[index].x, from_full.position[index].x);
      EXPECT_EQ(from_output.velocity_for_next_step[index].z, from_full.velocity_for_next_step[index].z);
    }
  }
}

TEST(ReadSnapshot, ThisStepVelocity_IsWrongFields) {
  const std::array<MaterialParticlesSettings, 1> materials = BuildOneLiquid();
  std::expected<TestParticles, ParticlesFailure> built =
      BuildTestParticles(materials, kMaxAddedPerTry, kTestGridCellBlocks);
  ASSERT_TRUE(built.has_value());
  const SnapshotFields fields{
      .all = false,
      .fields = ToFieldList({Field::kPosition, Field::kVelocityForThisStep}),
  };
  const std::expected<ParticlesSnapshot, ParticlesFailure> snapshot = ReadSnapshot(built->particles, fields);
  ASSERT_FALSE(snapshot.has_value());
  EXPECT_EQ(snapshot.error().error, ParticlesError::kWrongFields);
}

TEST(ReadSnapshot, InsideATry_IsTryInProgress) {
  const std::array<MaterialParticlesSettings, 1> materials = BuildOneLiquid();
  std::expected<TestParticles, ParticlesFailure> built =
      BuildTestParticles(materials, kMaxAddedPerTry, kTestGridCellBlocks);
  ASSERT_TRUE(built.has_value());
  const std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(built->particles);
  ASSERT_TRUE(particles_try.has_value());
  const std::expected<ParticlesSnapshot, ParticlesFailure> snapshot = ReadSnapshot(built->particles, SnapshotFields{});
  ASSERT_FALSE(snapshot.has_value());
  EXPECT_EQ(snapshot.error().error, ParticlesError::kTryInProgress);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(BuildParticlesFromSnapshot, SixOnThreeBlocks_RestoresGroupingTables) {
  const auto grid = BuildThreeBlockGrid(kVersion, RunOn::kCpu);
  ASSERT_TRUE(grid.has_value());
  const TestParticles original = BuildSixLiquid(*grid);
  const std::expected<ParticlesSnapshot, ParticlesFailure> snapshot =
      ReadSnapshot(original.particles, SnapshotFields{});
  ASSERT_TRUE(snapshot.has_value());
  const std::array<MaterialParticlesSettings, 1> materials = BuildOneLiquid();
  const RestoredParticles restored =
      BuildRestoredParticles(materials, kMaxAddedPerTry, kTestGridCellBlocks, RunOn::kCpu, *snapshot, grid->grid);
  ASSERT_TRUE(restored.particles.has_value());

  EXPECT_EQ(restored.particles->grouping_version(), 1U);
  EXPECT_EQ(restored.particles->grid_version().value, kVersion.value);
  EXPECT_EQ(restored.particles->state_version(), 1U);
  EXPECT_EQ(restored.particles->time(), 0.5);
  EXPECT_EQ(restored.particles->next_particle_id(), 7U);
  // The tables are sized by the grid, not by max_cell_blocks (144): the grid has 3 blocks.
  EXPECT_EQ(ToStorage(*restored.particles).grouped_block_count, 3U);
  const SixOnThreeBlocksGrouping expected = BuildSixOnThreeBlocksGrouping();
  const std::expected<ParticleFields, ParticlesFailure> fields =
      BuildFieldsToRead(*restored.particles, 0, grid->grid.all_blocks());
  ASSERT_TRUE(fields.has_value());
  ASSERT_EQ(fields->particle_count, kSixOnThreeBlocksCount);
  for (std::size_t index = 0; index < kSixOnThreeBlocksCount; ++index) {
    EXPECT_EQ(fields->id[index], expected.grouped_ids[index]);
  }
  for (std::size_t block = 0; block < expected.group_begin.size(); ++block) {
    EXPECT_EQ(fields->group_begin[block], expected.group_begin[block]);
  }
  for (std::size_t place = 0; place < expected.cell_begin.size(); ++place) {
    EXPECT_EQ(fields->cell_begin[place], expected.cell_begin[place]);
  }
}

TEST(BuildParticlesFromSnapshot, OutputSnapshot_IsBadInput) {
  const auto grid = BuildThreeBlockGrid(kVersion, RunOn::kCpu);
  ASSERT_TRUE(grid.has_value());
  const TestParticles original = BuildSixLiquid(*grid);
  const std::expected<ParticlesSnapshot, ParticlesFailure> snapshot =
      ReadSnapshot(original.particles, kOutputSnapshotFields);
  ASSERT_TRUE(snapshot.has_value());
  const std::array<MaterialParticlesSettings, 1> materials = BuildOneLiquid();
  const RestoredParticles restored =
      BuildRestoredParticles(materials, kMaxAddedPerTry, kTestGridCellBlocks, RunOn::kCpu, *snapshot, grid->grid);
  ASSERT_FALSE(restored.particles.has_value());
  EXPECT_EQ(restored.particles.error().error, ParticlesError::kBadInput);
}

TEST(BuildParticlesFromSnapshot, OrderNotTheGrouping_IsGroupingStale) {
  const auto grid = BuildThreeBlockGrid(kVersion, RunOn::kCpu);
  ASSERT_TRUE(grid.has_value());
  const TestParticles original = BuildSixLiquid(*grid);
  const std::expected<ParticlesSnapshot, ParticlesFailure> snapshot =
      ReadSnapshot(original.particles, SnapshotFields{});
  ASSERT_TRUE(snapshot.has_value());
  const std::array<MaterialParticlesSettings, 1> materials = BuildOneLiquid();

  // The first and the fourth particle (ids 2 and 1) swap their grouping positions: the cell places then fall.
  ParticlesSnapshot swapped_places = *snapshot;
  std::swap(swapped_places.materials[0].position_when_grouped[0], swapped_places.materials[0].position_when_grouped[3]);
  const RestoredParticles by_place =
      BuildRestoredParticles(materials, kMaxAddedPerTry, kTestGridCellBlocks, RunOn::kCpu, swapped_places, grid->grid);
  ASSERT_FALSE(by_place.particles.has_value());
  EXPECT_EQ(by_place.particles.error().error, ParticlesError::kGroupingStale);
  EXPECT_EQ(by_place.particles.error().material_index, 0U);
  EXPECT_EQ(by_place.particles.error().particle_id, 4U);

  // The first two particles share a cell place; their ids swap, so the ids fall inside it.
  ParticlesSnapshot swapped_ids = *snapshot;
  std::swap(swapped_ids.materials[0].id[0], swapped_ids.materials[0].id[1]);
  const RestoredParticles by_id =
      BuildRestoredParticles(materials, kMaxAddedPerTry, kTestGridCellBlocks, RunOn::kCpu, swapped_ids, grid->grid);
  ASSERT_FALSE(by_id.particles.has_value());
  EXPECT_EQ(by_id.particles.error().error, ParticlesError::kGroupingStale);
  EXPECT_EQ(by_id.particles.error().particle_id, 2U);
}

TEST(BuildParticlesFromSnapshot, MaterialsDiffer_IsWrongFields) {
  const auto grid = BuildThreeBlockGrid(kVersion, RunOn::kCpu);
  ASSERT_TRUE(grid.has_value());
  const TestParticles original = BuildSixLiquid(*grid);
  const std::expected<ParticlesSnapshot, ParticlesFailure> snapshot =
      ReadSnapshot(original.particles, SnapshotFields{});
  ASSERT_TRUE(snapshot.has_value());

  const std::array<MaterialParticlesSettings, 1> other_id = {{{.material_id = 9, .max_particle_count = 100}}};
  const RestoredParticles with_other_id =
      BuildRestoredParticles(other_id, kMaxAddedPerTry, kTestGridCellBlocks, RunOn::kCpu, *snapshot, grid->grid);
  ASSERT_FALSE(with_other_id.particles.has_value());
  EXPECT_EQ(with_other_id.particles.error().error, ParticlesError::kWrongFields);

  const std::array<MaterialParticlesSettings, 1> mixture = {
      {{.material_id = 1, .ingredient_count = 3, .max_particle_count = 100}},
  };
  const RestoredParticles with_mixture =
      BuildRestoredParticles(mixture, kMaxAddedPerTry, kTestGridCellBlocks, RunOn::kCpu, *snapshot, grid->grid);
  ASSERT_FALSE(with_mixture.particles.has_value());
  EXPECT_EQ(with_mixture.particles.error().error, ParticlesError::kWrongFields);

  const MaterialParticlesSettings snow_material{
      .material_id = 1,
      .extra_fields = {.has_springy_deformation = true},
      .count_rule = CountRule::kKeepsItsCount,
      .max_particle_count = 100,
  };
  const std::array<MaterialParticlesSettings, 1> snow = {snow_material};
  const RestoredParticles with_snow =
      BuildRestoredParticles(snow, kMaxAddedPerTry, kTestGridCellBlocks, RunOn::kCpu, *snapshot, grid->grid);
  ASSERT_FALSE(with_snow.particles.has_value());
  EXPECT_EQ(with_snow.particles.error().error, ParticlesError::kWrongFields);
}

// What one call of BuildParticlesFromSnapshot is given, so a case of a table can change one thing.
struct RestoreInputs {
  ParticlesSnapshot snapshot;
  std::array<MaterialParticlesSettings, 1> materials;
  std::uint32_t max_cell_blocks = 0;
};

// One way to make the restore fail, and the failure it must give.
struct FailureCase {
  std::string name;
  std::function<void(RestoreInputs&)> change;
  ParticlesError expected_error = ParticlesError::kNone;
  std::uint64_t expected_particle_id = 0;
  double expected_magnitude = 0;
};

// Each case changes one thing of a good restore of the six on three blocks. The material index is 0 in every case.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(BuildParticlesFromSnapshot, OneThingWrong_FailsWithTheStatedError) {
  const auto grid = BuildThreeBlockGrid(kVersion, RunOn::kCpu);
  ASSERT_TRUE(grid.has_value());
  const TestParticles original = BuildSixLiquid(*grid);
  const std::expected<ParticlesSnapshot, ParticlesFailure> snapshot =
      ReadSnapshot(original.particles, SnapshotFields{});
  ASSERT_TRUE(snapshot.has_value());
  const std::vector<FailureCase> cases = {
      {
          .name = "another material count",
          .change =
              [](RestoreInputs& inputs) {
                inputs.snapshot.materials.clear();
              },
          .expected_error = ParticlesError::kBadInput,
          .expected_magnitude = 0,
      },
      {
          .name = "an array of the wrong size",
          .change =
              [](RestoreInputs& inputs) {
                inputs.snapshot.materials[0].mass.resize(5);
              },
          .expected_error = ParticlesError::kBadInput,
          .expected_magnitude = 5,
      },
      {
          .name = "more particles than the limit",
          .change =
              [](RestoreInputs& inputs) {
                inputs.materials[0].max_particle_count = 5;
              },
          .expected_error = ParticlesError::kTooManyParticles,
          .expected_magnitude = 6,
      },
      {
          .name = "more blocks than the limit",
          .change =
              [](RestoreInputs& inputs) {
                inputs.max_cell_blocks = 2;
              },
          .expected_error = ParticlesError::kTooManyParticles,
          .expected_magnitude = 3,
      },
      {
          .name = "a grouping position in no active cell",
          .change =
              [](RestoreInputs& inputs) {
                inputs.snapshot.materials[0].position_when_grouped[0] = {.x = -3, .y = 0.5, .z = 0.5};
              },
          .expected_error = ParticlesError::kGroupingStale,
          .expected_particle_id = 2,
          .expected_magnitude = 0,
      },
      {
          .name = "a limit of 0 blocks",
          .change =
              [](RestoreInputs& inputs) {
                inputs.max_cell_blocks = 0;
              },
          .expected_error = ParticlesError::kBadInput,
          .expected_magnitude = 0,
      },
      {
          .name = "a limit of 0 particles in a material holding particles",
          .change =
              [](RestoreInputs& inputs) {
                inputs.materials[0].max_particle_count = 0;
              },
          .expected_error = ParticlesError::kBadInput,
          .expected_magnitude = 0,
      },
  };
  for (const FailureCase& failure_case : cases) {
    RestoreInputs inputs = {
        .snapshot = *snapshot,
        .materials = BuildOneLiquid(),
        .max_cell_blocks = kTestGridCellBlocks,
    };
    failure_case.change(inputs);
    const RestoredParticles restored = BuildRestoredParticles(
        inputs.materials,
        kMaxAddedPerTry,
        inputs.max_cell_blocks,
        RunOn::kCpu,
        inputs.snapshot,
        grid->grid
    );
    ASSERT_FALSE(restored.particles.has_value()) << failure_case.name;
    // Every case fails before BuildParticles, so no piece of the run memory is taken and a retry can still build.
    ASSERT_NE(restored.run_memory, nullptr) << failure_case.name;
    EXPECT_EQ(restored.run_memory->handed_out_bytes(), 0U) << failure_case.name;
    EXPECT_EQ(restored.particles.error().error, failure_case.expected_error) << failure_case.name;
    EXPECT_EQ(restored.particles.error().material_index, 0U) << failure_case.name;
    EXPECT_EQ(restored.particles.error().particle_id, failure_case.expected_particle_id) << failure_case.name;
    EXPECT_EQ(restored.particles.error().magnitude, failure_case.expected_magnitude) << failure_case.name;
  }
}

}  // namespace
}  // namespace fluidity::particles
