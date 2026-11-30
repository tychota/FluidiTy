#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "fluidity/base/mat3.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/cell_block_range.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_piece.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_piece_support.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/particles/add_particles.h"
#include "fluidity/particles/adjust_particle_count.h"
#include "fluidity/particles/group_particles_by_block.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particle_groups.h"
#include "fluidity/particles/particles.h"
#include "fluidity/particles/particles_error.h"
#include "fluidity/particles/particles_snapshot.h"
#include "fluidity/particles/particles_try.h"
#include "fluidity/particles/testing/particles_support.h"
#include "fluidity/particles/testing/snapshot_support.h"

// Whole scenes of the particles module on the CPU, each over many steps and many calls:
//   1. A cloud of 200 liquid particles falls for 100 steps of 0.002 s: its mass and rest volume stay the same to the
//      bit, its momentum along z changes by mass x gravity x 0.2 s, every step passes CheckParticles, and the cloud is
//      grouped again at least once and fewer than 100 times.
//   2. The three-level cascade runs one pass on each of its grids, with the particles written to a snapshot and built
//      from it again between the passes; the amounts before and after every pass agree to 1e-13.
//   3. 50 particles of each of the six materials fall for 20 steps with one count pass after each step; snow and the
//      springy solid keep their 50 particles, and a try rejected in step 10 leaves the committed snapshot unchanged.
//   4. Scene 1 for 10 steps changes the same bytes on the whole try and in batches of 3 blocks.

namespace fluidity::particles {
namespace {

using Grid = std::expected<grid::TestGrid, grid::GridFailure>;

constexpr grid::GridVersion kVersion{.value = 1};
constexpr grid::GridVersion kSecondVersion{.value = 2};
constexpr grid::GridVersion kThirdVersion{.value = 3};
constexpr double kStartTime = 0.25;  // s.
constexpr double kAmountRelativeTolerance = 1e-13;
constexpr double kMomentumRelativeTolerance = 1e-12;

// Scene 1 and scene 4.
constexpr std::size_t kFallStepCount = 100;
constexpr double kFallStepDuration = 0.002;  // s.
constexpr double kFallMaxMoveSinceGrouped = 0.25;  // m.
constexpr double kDyadicMass = 1.0 / 1024.0;  // kg, 2^-10.
constexpr double kDyadicRestVolume = 1.0 / 1024.0;  // m3, 2^-10.
constexpr std::size_t kBatchedStepCount = 10;
constexpr std::uint32_t kBlocksPerBatch = 3;

// Scene 2.
constexpr std::size_t kCascadeRoom = 128;  // Waiting particles. One split makes 8, and a merge makes one more.
constexpr double kCascadeFirstTime = 1.0;  // s.

// Scene 3.
constexpr std::size_t kParticlesEach = 50;
constexpr std::size_t kSixMaterialsRoom = 1024;
constexpr std::size_t kSixMaterialsStepCount = 20;
constexpr std::size_t kRejectedTryStep = 10;
constexpr double kSixMaterialsStepDuration = 0.01;  // s.
constexpr double kSixMaterialsMaxMoveSinceGrouped = 0.25;  // m.
constexpr std::size_t kSnowIndex = 2;
constexpr std::size_t kSpringySolidIndex = 3;

// The amounts of material 0, committed, over every block of `grid`.
ParticleAmounts ReadAmounts(const Particles& particles, const grid::StaggeredGrid& grid) {
  const std::expected<ParticleFields, ParticlesFailure> fields = BuildFieldsToRead(particles, 0, grid.all_blocks());
  EXPECT_TRUE(fields.has_value());
  if (!fields.has_value()) {
    return {};
  }
  const std::expected<ParticleAmounts, ParticlesFailure> amounts = ComputeAmounts(*fields);
  EXPECT_TRUE(amounts.has_value());
  return amounts.has_value() ? *amounts : ParticleAmounts{};
}

// Says whether `actual` and `expected` differ by at most `relative_tolerance` of the larger of the two.
bool ComputeIsNearRelative(double actual, double expected, double relative_tolerance) {
  return std::abs(actual - expected) <= relative_tolerance * std::max(std::abs(actual), std::abs(expected));
}

// Checks that every amount of `actual` is `expected` to kAmountRelativeTolerance.
void CheckNearAmounts(const ParticleAmounts& actual, const ParticleAmounts& expected) {
  EXPECT_TRUE(ComputeIsNearRelative(actual.mass, expected.mass, kAmountRelativeTolerance))
      << actual.mass << " against " << expected.mass;
  EXPECT_TRUE(ComputeIsNearRelative(actual.rest_volume, expected.rest_volume, kAmountRelativeTolerance))
      << actual.rest_volume << " against " << expected.rest_volume;
  EXPECT_TRUE(ComputeIsNearRelative(actual.current_volume, expected.current_volume, kAmountRelativeTolerance))
      << actual.current_volume << " against " << expected.current_volume;
  EXPECT_TRUE(ComputeIsNearRelative(actual.momentum.x, expected.momentum.x, kAmountRelativeTolerance))
      << actual.momentum.x << " against " << expected.momentum.x;
  EXPECT_TRUE(ComputeIsNearRelative(actual.momentum.y, expected.momentum.y, kAmountRelativeTolerance))
      << actual.momentum.y << " against " << expected.momentum.y;
  EXPECT_TRUE(ComputeIsNearRelative(actual.momentum.z, expected.momentum.z, kAmountRelativeTolerance))
      << actual.momentum.z << " against " << expected.momentum.z;
}

// The centre-split grid and the particles committed on it: the cloud of 200 liquid particles, grouped.
struct CommittedCloud {
  grid::TestGrid built_grid;
  TestParticles particles;
};

// The cloud of BuildCloud with the mass and the rest volume of every particle set to a power of two. A regroup moves
// particles between blocks, so the per-block partial sums of mass and rest volume change; with dyadic values every
// order of the sum is exact, so the totals stay the same to the bit across regroups.
std::vector<TestParticle> BuildDyadicCloud(const grid::GridTables& centre_split_tables) {
  std::vector<TestParticle> cloud = BuildCloud(centre_split_tables);
  for (TestParticle& particle : cloud) {
    particle.mass = kDyadicMass;
    particle.rest_volume = kDyadicRestVolume;
  }
  return cloud;
}

// Adds the cloud to `particles`, groups it on `grid` and commits it at kStartTime.
bool ApplyCommitOfCloud(Particles& particles, const grid::StaggeredGrid& grid) {
  const std::vector<TestParticle> cloud = BuildDyadicCloud(grid.tables(RunOn::kCpu));
  const NewParticlesArrays arrays = BuildNewParticlesArrays(cloud);
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(particles);
  if (!particles_try.has_value()
      || !AddParticles(*particles_try, 0, arrays.ToNewParticles(), AddReason::kFromSource).has_value()
      || !GroupParticlesByBlock(*particles_try, grid).has_value()) {
    return false;
  }
  return CommitTry(particles, std::move(*particles_try), kStartTime).has_value();
}

std::optional<CommittedCloud> BuildCommittedCloud() {
  Grid built_grid = BuildCentreSplitGrid(kVersion, RunOn::kCpu);
  const std::array<MaterialParticlesSettings, 1> materials = {
      MaterialParticlesSettings{.material_id = 1, .max_particle_count = kTestMaxParticleCount},
  };
  std::expected<TestParticles, ParticlesFailure> particles =
      BuildTestParticles(materials, kCloudParticleCount, kTestGridCellBlocks);
  EXPECT_TRUE(built_grid.has_value());
  EXPECT_TRUE(particles.has_value());
  if (!built_grid.has_value() || !particles.has_value()) {
    return std::nullopt;
  }
  EXPECT_TRUE(ApplyCommitOfCloud(particles->particles, built_grid->grid));
  return CommittedCloud{.built_grid = std::move(*built_grid), .particles = std::move(*particles)};
}

// Scene 1.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ParticlesScenes, FallingCloud_KeepsAmountsAndRegroupsSometimes) {
  std::optional<CommittedCloud> cloud = BuildCommittedCloud();
  ASSERT_TRUE(cloud.has_value());
  Particles& particles = cloud->particles.particles;
  const grid::StaggeredGrid& grid = cloud->built_grid.grid;
  const GroupingSettings grouping_settings = {.max_move_since_grouped = kFallMaxMoveSinceGrouped};
  const ParticleAmounts amounts_at_start = ReadAmounts(particles, grid);
  const std::uint64_t grouping_version_at_start = particles.grouping_version();

  for (std::size_t step = 0; step < kFallStepCount; ++step) {
    ASSERT_TRUE(RunTestStep(particles, grid, grouping_settings, kFallStepDuration).has_value()) << "step " << step;
    ASSERT_TRUE(CheckParticles(particles, grid.all_blocks()).has_value()) << "step " << step;
  }

  const ParticleAmounts amounts_at_end = ReadAmounts(particles, grid);
  EXPECT_EQ(std::bit_cast<std::uint64_t>(amounts_at_end.mass), std::bit_cast<std::uint64_t>(amounts_at_start.mass));
  EXPECT_EQ(
      std::bit_cast<std::uint64_t>(amounts_at_end.rest_volume),
      std::bit_cast<std::uint64_t>(amounts_at_start.rest_volume)
  );
  const double fall_duration = static_cast<double>(kFallStepCount) * kFallStepDuration;
  const double expected_momentum_z =
      amounts_at_start.momentum.z + (amounts_at_start.mass * kTestGravity * fall_duration);
  EXPECT_TRUE(ComputeIsNearRelative(amounts_at_end.momentum.z, expected_momentum_z, kMomentumRelativeTolerance))
      << amounts_at_end.momentum.z << " against " << expected_momentum_z;
  EXPECT_EQ(particles.particle_count(0), kCloudParticleCount);
  EXPECT_EQ(particles.state_version(), 1 + kFallStepCount);

  const std::uint64_t regroup_count = particles.grouping_version() - grouping_version_at_start;
  EXPECT_GE(regroup_count, 1U);
  EXPECT_LT(regroup_count, kFallStepCount);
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

std::array<MaterialParticlesSettings, 1> BuildCascadeMaterials() {
  MaterialParticlesSettings liquid = BuildSixMaterials()[0];
  liquid.max_particle_count = 1024;
  return {liquid};
}

// A liquid with the level-two cloud added, grouped on `grid_a` and committed at kCascadeFirstTime.
std::expected<TestParticles, ParticlesFailure> BuildCommittedLevelTwoCloud(const grid::StaggeredGrid& grid_a) {
  const std::array<MaterialParticlesSettings, 1> materials = BuildCascadeMaterials();
  std::expected<TestParticles, ParticlesFailure> built =
      BuildTestParticles(materials, kCascadeRoom, kTestGridCellBlocks);
  if (!built.has_value()) {
    return built;
  }
  std::expected<ParticlesTry, ParticlesFailure> first = BuildTry(built->particles);
  if (!first.has_value()) {
    return std::unexpected(first.error());
  }
  const NewParticlesArrays arrays = BuildNewParticlesArrays(BuildLevelTwoCloud());
  if (const auto added = AddParticles(*first, 0, arrays.ToNewParticles(), AddReason::kFromSource); !added.has_value()) {
    return std::unexpected(added.error());
  }
  if (const auto grouped = GroupParticlesByBlock(*first, grid_a); !grouped.has_value()) {
    return std::unexpected(grouped.error());
  }
  if (const auto committed = CommitTry(built->particles, std::move(*first), kCascadeFirstTime);
      !committed.has_value()) {
    return std::unexpected(committed.error());
  }
  return built;
}

// Scene 2.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ParticlesScenes, CascadeWithSnapshotRoundTrips_KeepsAmounts) {
  const Grid grid_a = BuildCascadeGrid(0, kVersion, RunOn::kCpu);
  const Grid grid_b = BuildCascadeGrid(1, kSecondVersion, RunOn::kCpu);
  const Grid grid_c = BuildCascadeGrid(2, kThirdVersion, RunOn::kCpu);
  ASSERT_TRUE(grid_a.has_value());
  ASSERT_TRUE(grid_b.has_value());
  ASSERT_TRUE(grid_c.has_value());
  std::expected<TestParticles, ParticlesFailure> built = BuildCommittedLevelTwoCloud(grid_a->grid);
  ASSERT_TRUE(built.has_value());
  const std::array<MaterialParticlesSettings, 1> materials = BuildCascadeMaterials();
  const ParticleAmounts amounts_at_start = ReadAmounts(built->particles, grid_a->grid);

  struct Pass {
    const grid::StaggeredGrid* grid;
    std::size_t split_count;
    std::size_t merged_group_count;
    std::size_t particle_count;
  };
  // A to B, B to C, then C to B and B to A.
  const std::array<Pass, 4> passes = {
      Pass{.grid = &grid_b->grid, .split_count = 0, .merged_group_count = 8, .particle_count = 8},
      Pass{.grid = &grid_c->grid, .split_count = 0, .merged_group_count = 1, .particle_count = 1},
      Pass{.grid = &grid_b->grid, .split_count = 1, .merged_group_count = 0, .particle_count = 8},
      Pass{.grid = &grid_a->grid, .split_count = 8, .merged_group_count = 0, .particle_count = 64},
  };
  Particles* current = &built->particles;
  std::unique_ptr<RestoredParticles> restored;
  const grid::StaggeredGrid* grouped_grid = &grid_a->grid;  // The grid the committed grouping was made for.
  double time = kCascadeFirstTime;
  for (std::size_t pass_index = 0; pass_index < passes.size(); ++pass_index) {
    const Pass& pass = passes[pass_index];
    const grid::StaggeredGrid& pass_grid = *pass.grid;
    SCOPED_TRACE(testing::Message() << "pass " << pass_index);
    time += 1.0;
    const ParticleAmounts amounts_before_pass = ReadAmounts(*current, *grouped_grid);
    const std::array<grid::CellBlockRange, 1> all_blocks = {pass_grid.all_blocks()};
    const std::expected<AdjustParticleCountResult, ParticlesFailure> result =
        ApplyCommittedCountPass(*current, pass_grid, all_blocks, time);
    ASSERT_TRUE(result.has_value());
    EXPECT_EQ(result->split_count, pass.split_count);
    EXPECT_EQ(result->merged_group_count, pass.merged_group_count);
    EXPECT_EQ(current->particle_count(0), pass.particle_count);
    ASSERT_TRUE(CheckParticles(*current, pass_grid.all_blocks()).has_value());
    const ParticleAmounts amounts_after_pass = ReadAmounts(*current, pass_grid);
    CheckNearAmounts(amounts_after_pass, amounts_before_pass);
    CheckNearAmounts(amounts_after_pass, amounts_at_start);

    // The particles are written to a snapshot and built again on the grid of the pass; the next pass runs on those.
    const std::expected<ParticlesSnapshot, ParticlesFailure> snapshot = ReadSnapshot(*current, SnapshotFields{});
    ASSERT_TRUE(snapshot.has_value());
    RestoredParticles next_restored =
        BuildRestoredParticles(materials, kCascadeRoom, kTestGridCellBlocks, RunOn::kCpu, *snapshot, pass_grid);
    ASSERT_TRUE(next_restored.particles.has_value());
    const std::expected<ParticlesSnapshot, ParticlesFailure> again =
        ReadSnapshot(*next_restored.particles, SnapshotFields{});
    ASSERT_TRUE(again.has_value());
    EXPECT_EQ(FindFirstSnapshotDifference(*snapshot, *again), "");
    CheckNearAmounts(ReadAmounts(*next_restored.particles, pass_grid), amounts_after_pass);
    restored.reset();
    restored = std::make_unique<RestoredParticles>(std::move(next_restored));
    current = &*restored->particles;
    grouped_grid = &pass_grid;
  }
}

// The six materials of scene 3, `kParticlesEach` of each, committed on `grid`.
std::expected<TestParticles, ParticlesFailure> BuildCommittedSixMaterials(const grid::StaggeredGrid& grid) {
  const std::array<MaterialParticlesSettings, 6> materials = BuildSixMaterials();
  std::expected<TestParticles, ParticlesFailure> built =
      BuildTestParticles(materials, kSixMaterialsRoom, kTestGridCellBlocks);
  if (!built.has_value()) {
    return built;
  }
  if (const auto added = ApplyAddOfEveryMaterial(built->particles, grid, kParticlesEach); !added.has_value()) {
    return std::unexpected(added.error());
  }
  return built;
}

// Scene 3.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ParticlesScenes, SixMaterialsWithCountPasses_KeepSnowAndSpringySolid) {
  const Grid built_grid = BuildCentreSplitGrid(kVersion, RunOn::kCpu);
  ASSERT_TRUE(built_grid.has_value());
  const grid::StaggeredGrid& grid = built_grid->grid;
  std::expected<TestParticles, ParticlesFailure> built = BuildCommittedSixMaterials(grid);
  ASSERT_TRUE(built.has_value());
  Particles& particles = built->particles;
  const GroupingSettings grouping_settings = {.max_move_since_grouped = kSixMaterialsMaxMoveSinceGrouped};
  const std::array<grid::CellBlockRange, 1> all_blocks = {grid.all_blocks()};

  std::size_t changed_pass_count = 0;
  for (std::size_t step = 1; step <= kSixMaterialsStepCount; ++step) {
    SCOPED_TRACE(testing::Message() << "step " << step);
    ASSERT_TRUE(RunTestStep(particles, grid, grouping_settings, kSixMaterialsStepDuration).has_value());
    if (step == kRejectedTryStep) {
      const std::expected<ParticlesSnapshot, ParticlesFailure> before = ReadSnapshot(particles, SnapshotFields{});
      ASSERT_TRUE(before.has_value());
      {
        std::expected<ParticlesTry, ParticlesFailure> rejected_try = BuildTry(particles);
        ASSERT_TRUE(rejected_try.has_value());
        ASSERT_TRUE(GroupParticlesByBlock(*rejected_try, grid).has_value());
        ASSERT_TRUE(AdjustParticleCount(*rejected_try, grid, grid.all_blocks()).has_value());
        RejectTry(particles, std::move(*rejected_try));
      }
      const std::expected<ParticlesSnapshot, ParticlesFailure> after = ReadSnapshot(particles, SnapshotFields{});
      ASSERT_TRUE(after.has_value());
      EXPECT_EQ(FindFirstSnapshotDifference(*before, *after), "");
    }
    const std::expected<AdjustParticleCountResult, ParticlesFailure> result =
        ApplyCommittedCountPass(particles, grid, all_blocks, particles.time());
    ASSERT_TRUE(result.has_value());
    if (result->split_count + result->merged_group_count > 0) {
      ++changed_pass_count;
    }
    ASSERT_TRUE(CheckParticles(particles, grid.all_blocks()).has_value());
    EXPECT_EQ(particles.particle_count(kSnowIndex), kParticlesEach);
    EXPECT_EQ(particles.particle_count(kSpringySolidIndex), kParticlesEach);
  }
  // The scene is not idle: the count rule split or merged in at least one pass.
  EXPECT_GE(changed_pass_count, 1U);
}

// The loaded particles of one liquid on the CPU that a loaded try is built from, with room for
// the largest piece.
TestParticles BuildLoadedParticles() {
  const std::array<MaterialParticlesSettings, 1> materials = {
      MaterialParticlesSettings{.material_id = 1, .max_particle_count = kTestMaxParticleCount},
  };
  std::expected<TestParticles, ParticlesFailure> built =
      BuildTestParticles(materials, kCloudParticleCount, kTestGridCellBlocks);
  EXPECT_TRUE(built.has_value());
  return std::move(*built);
}

// A grid piece and the memory it lives in, which outlives it.
struct PieceHolder {
  std::unique_ptr<grid::PieceBuffersRoom> room;
  std::unique_ptr<grid::GridPiece> piece;
};

// Builds the piece of `range` with the border its stage reads into `holder`.
bool ApplyPieceWithBorder(PieceHolder& holder, const grid::StaggeredGrid& whole, grid::CellBlockRange range) {
  const std::expected<grid::RangeWithBorder, grid::GridFailure> found = grid::BuildRangeWithBorder(whole, range);
  if (!found.has_value()) {
    return false;
  }
  std::optional<grid::PieceBuffersRoom> room = grid::BuildPieceBuffersRoom(kTestGridCellBlocks);
  if (!room.has_value()) {
    return false;
  }
  holder.room = std::make_unique<grid::PieceBuffersRoom>(std::move(*room));
  std::expected<grid::GridPiece, grid::GridFailure> built =
      grid::BuildGridPiece(whole, range, found->border_blocks, holder.room->buffers);
  if (!built.has_value()) {
    return false;
  }
  holder.piece = std::make_unique<grid::GridPiece>(std::move(*built));
  return true;
}

// Runs the changes of RunTestStep on `whole_particles` with the loops over the particles run in batches of
// `blocks_per_batch` blocks: BuildTry; the grouping when CheckGrouping fails; then, for each batch, the piece is loaded
// into a loaded try, the changes are made there and the batch is read back; then CommitTry.
bool ApplyBatchedStep(
    Particles& whole_particles,
    Particles& loaded_particles,
    const grid::StaggeredGrid& grid,
    std::uint32_t blocks_per_batch
) {
  const GroupingSettings grouping_settings = {.max_move_since_grouped = kFallMaxMoveSinceGrouped};
  std::expected<ParticlesTry, ParticlesFailure> whole_try = BuildTry(whole_particles);
  if (!whole_try.has_value()) {
    return false;
  }
  if (!CheckGrouping(*whole_try, grid, grouping_settings).has_value()
      && !GroupParticlesByBlock(*whole_try, grid).has_value()) {
    return false;
  }
  const std::expected<std::vector<grid::CellBlockRange>, grid::GridFailure> ranges =
      grid::BuildRanges(grid, blocks_per_batch);
  std::expected<ParticlesTry, ParticlesFailure> loaded_try = BuildTry(loaded_particles);
  if (!ranges.has_value() || !loaded_try.has_value()) {
    return false;
  }
  const Vec3 velocity_change{.x = 0, .y = 0, .z = kTestGravity * kFallStepDuration};
  const FieldList changed_fields = ToFieldList({Field::kPosition, Field::kVelocityForNextStep});
  for (const grid::CellBlockRange range : *ranges) {
    PieceHolder holder;
    if (!ApplyPieceWithBorder(holder, grid, range)
        || !WriteParticleGroups(*loaded_try, *holder.piece, *whole_try).has_value()) {
      return false;
    }
    const grid::CellBlockRange loaded_range = holder.piece->range();
    const std::expected<ParticleFields, ParticlesFailure> fields = BuildFieldsToRead(*loaded_try, 0, loaded_range);
    const std::expected<ParticleFieldsToChange, ParticlesFailure> change =
        BuildFieldsToChange(*loaded_try, 0, loaded_range, changed_fields);
    if (!fields.has_value() || !change.has_value()) {
      return false;
    }
    for (std::uint64_t particle = fields->group_begin[0]; particle < fields->group_begin[loaded_range.block_count];
         ++particle) {
      const Vec3 velocity = change->velocity.for_next_step.read[particle] + velocity_change;
      change->velocity.for_next_step.write[particle] = velocity;
      change->position.write[particle] = change->position.read[particle] + (velocity * kFallStepDuration);
    }
    if (!ReadParticleGroups(*loaded_try, holder.piece->range_in_whole_grid(), changed_fields, *whole_try).has_value()) {
      return false;
    }
  }
  return CommitTry(whole_particles, std::move(*whole_try), whole_particles.time() + kFallStepDuration).has_value();
}

// Compares the committed particles of two runs: group_begin, ids and every carried array, to the bit.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
void CheckSameBytes(const Particles& expected, const Particles& actual, const grid::StaggeredGrid& grid) {
  const std::expected<ParticleFields, ParticlesFailure> from_expected =
      BuildFieldsToRead(expected, 0, grid.all_blocks());
  const std::expected<ParticleFields, ParticlesFailure> from_actual = BuildFieldsToRead(actual, 0, grid.all_blocks());
  ASSERT_TRUE(from_expected.has_value());
  ASSERT_TRUE(from_actual.has_value());
  ASSERT_EQ(from_actual->particle_count, from_expected->particle_count);
  EXPECT_EQ(actual.grouping_version(), expected.grouping_version());
  for (std::uint32_t block = 0; block <= grid.all_blocks().block_count; ++block) {
    ASSERT_EQ(from_actual->group_begin[block], from_expected->group_begin[block]) << "group_begin " << block;
  }
  EXPECT_EQ(ToFieldWords(*from_actual), ToFieldWords(*from_expected));
}

// Scene 4.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ParticlesScenes, BatchedAndWhole_CommitSameBytes) {
  std::optional<CommittedCloud> whole = BuildCommittedCloud();
  std::optional<CommittedCloud> batched = BuildCommittedCloud();
  ASSERT_TRUE(whole.has_value());
  ASSERT_TRUE(batched.has_value());
  const grid::StaggeredGrid& whole_grid = whole->built_grid.grid;
  const grid::StaggeredGrid& batched_grid = batched->built_grid.grid;
  TestParticles loaded = BuildLoadedParticles();
  const GroupingSettings grouping_settings = {.max_move_since_grouped = kFallMaxMoveSinceGrouped};
  for (std::size_t step = 0; step < kBatchedStepCount; ++step) {
    SCOPED_TRACE(testing::Message() << "step " << step);
    ASSERT_TRUE(RunTestStep(whole->particles.particles, whole_grid, grouping_settings, kFallStepDuration).has_value());
    ASSERT_TRUE(ApplyBatchedStep(batched->particles.particles, loaded.particles, batched_grid, kBlocksPerBatch));
    ASSERT_NO_FATAL_FAILURE(CheckSameBytes(whole->particles.particles, batched->particles.particles, whole_grid));
  }
  EXPECT_EQ(whole->particles.particles.state_version(), batched->particles.particles.state_version());
}

}  // namespace
}  // namespace fluidity::particles
