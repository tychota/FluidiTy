#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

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
#include "fluidity/particles/group_particles_by_block.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particle_groups.h"
#include "fluidity/particles/particles.h"
#include "fluidity/particles/particles_error.h"
#include "fluidity/particles/particles_snapshot.h"
#include "fluidity/particles/particles_try.h"
#include "fluidity/particles/testing/loaded_groups_reference.h"
#include "fluidity/particles/testing/particles_support.h"

// Particle groups are copied between a whole try and a loaded try over the cloud of 200 particles on the centre-split
// grid. Every range of BuildRanges(grid, 3), with its border, is loaded: the loaded ids equal those of a filter by the
// block of FindCellAt, and after every loaded position changes and the range is read back, the whole try changes
// exactly the particles of the range's blocks. Five steps of RunTestStep's changes end in the same bytes on the whole
// try and in batches of 1, 2 and 5 blocks.

namespace fluidity::particles {
namespace {

constexpr grid::GridVersion kVersion{.value = 1};
constexpr std::uint32_t kBlocksPerRange = 3;
constexpr double kStartTime = 0.25;  // s.
constexpr double kStepDuration = 0.01;  // s.
constexpr double kMaxMoveSinceGrouped = 0.015;  // m. Below the move of two steps, so the groups are made again.
constexpr std::size_t kStepCount = 5;
constexpr Vec3 kMove{.x = 0.125, .y = 0, .z = 0};  // m, exact in binary.

// The centre-split grid and the particles committed on it: the cloud of 200 liquid particles, grouped.
struct CommittedCloud {
  grid::TestGrid built_grid;
  TestParticles particles;
};

// Adds the cloud to `particles`, groups it on `grid` and commits it.
bool ApplyCommitOfCloud(Particles& particles, const grid::StaggeredGrid& grid) {
  const std::vector<TestParticle> cloud = BuildCloud(grid.tables(RunOn::kCpu));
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
  std::expected<grid::TestGrid, grid::GridFailure> built_grid = BuildCentreSplitGrid(kVersion, RunOn::kCpu);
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

// The particles of one liquid on the CPU that a loaded try is built from, with room for the largest piece.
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

// Adds kMove to the position of every particle of `range` of material 0, through BuildFieldsToChange.
bool ApplyMoveOfRange(ParticlesTry& particles_try, grid::CellBlockRange range) {
  const std::expected<ParticleFields, ParticlesFailure> fields = BuildFieldsToRead(particles_try, 0, range);
  if (!fields.has_value()) {
    return false;
  }
  const std::expected<ParticleFieldsToChange, ParticlesFailure> change =
      BuildFieldsToChange(particles_try, 0, range, ToFieldList({Field::kPosition}));
  if (!change.has_value()) {
    return false;
  }
  for (std::uint64_t particle = fields->group_begin[0]; particle < fields->group_begin[range.block_count]; ++particle) {
    change->position.write[particle] = change->position.read[particle] + kMove;
  }
  return true;
}

// The ids of the particles whose newest position in `whole_try` differs from the snapshot's, in grouped order. The
// snapshot is that of the committed particles `whole_try` was built from.
std::vector<std::uint64_t> FindIdsOfMovedParticles(
    const ParticlesTry& whole_try,
    grid::CellBlockRange all_blocks,
    const ParticlesSnapshot& snapshot
) {
  std::vector<std::uint64_t> moved_ids;
  const std::expected<ParticleFields, ParticlesFailure> fields = BuildFieldsToRead(whole_try, 0, all_blocks);
  EXPECT_TRUE(fields.has_value());
  if (!fields.has_value()) {
    return moved_ids;
  }
  const ParticlesSnapshot::Material& before = snapshot.materials[0];
  EXPECT_EQ(fields->particle_count, before.particle_count);
  for (std::size_t particle = 0; particle < fields->particle_count; ++particle) {
    EXPECT_EQ(fields->id[particle], before.id[particle]);
    const Vec3 position = fields->position[particle];
    const Vec3 committed_position = before.position[particle];
    const bool is_same =
        position.x == committed_position.x && position.y == committed_position.y && position.z == committed_position.z;
    if (!is_same) {
      moved_ids.push_back(fields->id[particle]);
    }
  }
  return moved_ids;
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(WriteParticleGroups, LoadedSet_MatchesFilterReference) {
  std::optional<CommittedCloud> cloud = BuildCommittedCloud();
  ASSERT_TRUE(cloud.has_value());
  const grid::StaggeredGrid& grid = cloud->built_grid.grid;
  TestParticles loaded = BuildLoadedParticles();
  const std::expected<ParticlesSnapshot, ParticlesFailure> snapshot = ReadSnapshot(cloud->particles.particles, {});
  ASSERT_TRUE(snapshot.has_value());
  const grid::GridTables tables = grid.tables(RunOn::kCpu);
  const std::expected<std::vector<grid::CellBlockRange>, grid::GridFailure> ranges =
      grid::BuildRanges(grid, kBlocksPerRange);
  ASSERT_TRUE(ranges.has_value());
  ASSERT_GT(ranges->size(), 1U);

  std::size_t written_back_count = 0;
  for (const grid::CellBlockRange range : *ranges) {
    SCOPED_TRACE(testing::Message() << "range from block " << range.first_block);
    std::expected<ParticlesTry, ParticlesFailure> whole_try = BuildTry(cloud->particles.particles);
    std::expected<ParticlesTry, ParticlesFailure> loaded_try = BuildTry(loaded.particles);
    ASSERT_TRUE(whole_try.has_value());
    ASSERT_TRUE(loaded_try.has_value());
    PieceHolder holder;
    ASSERT_TRUE(ApplyPieceWithBorder(holder, grid, range));
    ASSERT_TRUE(WriteParticleGroups(*loaded_try, *holder.piece, *whole_try).has_value());

    // The loaded set is the filter of the committed particles by the block of the cell they lie in.
    const std::vector<std::vector<std::uint64_t>> expected =
        BuildLoadedIdsReference(tables, holder.piece->block_in_whole_grid(), *snapshot, 0);
    const std::expected<ParticleFields, ParticlesFailure> fields =
        BuildFieldsToRead(*loaded_try, 0, holder.piece->grid().all_blocks());
    ASSERT_TRUE(fields.has_value());
    EXPECT_EQ(FindFirstLoadedDifference(expected, *fields), "");

    // Every loaded position changes; reading the range back changes the particles of the range's blocks and no other.
    ASSERT_TRUE(ApplyMoveOfRange(*loaded_try, holder.piece->grid().all_blocks()));
    ASSERT_TRUE(ReadParticleGroups(
                    *loaded_try,
                    holder.piece->range_in_whole_grid(),
                    ToFieldList({Field::kPosition}),
                    *whole_try
    )
                    .has_value());
    const std::vector<std::uint64_t> moved_ids = FindIdsOfMovedParticles(*whole_try, grid.all_blocks(), *snapshot);
    EXPECT_EQ(moved_ids, BuildWrittenBackIdsReference(tables, holder.piece->range_in_whole_grid(), *snapshot, 0));
    written_back_count += moved_ids.size();
  }
  // Every particle lies in one range, so the ranges write back each particle once.
  EXPECT_EQ(written_back_count, kCloudParticleCount);
}

// Runs the changes of RunTestStep on `whole_particles`, with the loops over the particles run in batches: BuildTry;
// the grouping when CheckGrouping fails; then, for each range of `blocks_per_batch` blocks, the piece is loaded into a
// loaded try, the changes are made there and the range is read back; then CommitTry.
bool ApplyBatchedStep(
    Particles& whole_particles,
    Particles& loaded_particles,
    const grid::StaggeredGrid& grid,
    std::uint32_t blocks_per_batch
) {
  const GroupingSettings grouping_settings = {.max_move_since_grouped = kMaxMoveSinceGrouped};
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
  const Vec3 velocity_change{.x = 0, .y = 0, .z = kTestGravity * kStepDuration};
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
      change->position.write[particle] = change->position.read[particle] + (velocity * kStepDuration);
    }
    if (!ReadParticleGroups(*loaded_try, holder.piece->range_in_whole_grid(), changed_fields, *whole_try).has_value()) {
      return false;
    }
  }
  return CommitTry(whole_particles, std::move(*whole_try), whole_particles.time() + kStepDuration).has_value();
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

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ParticleGroups, BatchedAndWhole_SameBytes) {
  for (const std::uint32_t blocks_per_batch : {1U, 2U, 5U}) {
    SCOPED_TRACE(testing::Message() << blocks_per_batch << " blocks in a batch");
    std::optional<CommittedCloud> whole = BuildCommittedCloud();
    std::optional<CommittedCloud> batched = BuildCommittedCloud();
    ASSERT_TRUE(whole.has_value());
    ASSERT_TRUE(batched.has_value());
    const grid::StaggeredGrid& whole_grid = whole->built_grid.grid;
    const grid::StaggeredGrid& batched_grid = batched->built_grid.grid;
    TestParticles loaded = BuildLoadedParticles();
    const GroupingSettings grouping_settings = {.max_move_since_grouped = kMaxMoveSinceGrouped};
    for (std::size_t step = 0; step < kStepCount; ++step) {
      SCOPED_TRACE(testing::Message() << "step " << step);
      ASSERT_TRUE(RunTestStep(whole->particles.particles, whole_grid, grouping_settings, kStepDuration).has_value());
      ASSERT_TRUE(ApplyBatchedStep(batched->particles.particles, loaded.particles, batched_grid, blocks_per_batch));
      CheckSameBytes(whole->particles.particles, batched->particles.particles, whole_grid);
    }
    EXPECT_EQ(whole->particles.particles.state_version(), batched->particles.particles.state_version());
  }
}

}  // namespace
}  // namespace fluidity::particles
