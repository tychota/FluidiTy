#include "fluidity/particles/particle_groups.h"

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
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_piece_support.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/particles/add_particles.h"
#include "fluidity/particles/group_particles_by_block.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particles.h"
#include "fluidity/particles/particles_error.h"
#include "fluidity/particles/particles_try.h"
#include "fluidity/particles/remove_particles.h"
#include "fluidity/particles/testing/particles_support.h"
#include "fluidity/particles/testing/snapshot_support.h"

namespace fluidity::particles {
namespace {

constexpr grid::GridVersion kVersion{.value = 1};
constexpr std::size_t kMaxAddedPerTry = 20;
constexpr std::size_t kMaxParticleCount = 100;
constexpr std::uint32_t kThreeBlocks = 3;
constexpr double kCommitTime = 0.25;  // s.
constexpr Vec3 kMove{.x = 0.125, .y = 0, .z = 0};  // m, exact in binary.
constexpr grid::CellBlockRange kAllBlocks{.first_block = 0, .block_count = kThreeBlocks};
constexpr grid::CellBlockRange kMiddleBlock{.first_block = 1, .block_count = 1};

// Particles of one liquid, on the CPU, with room for the six on three blocks.
TestParticles BuildLiquidParticles(std::size_t max_particle_count) {
  const std::array<MaterialParticlesSettings, 1> materials = {
      MaterialParticlesSettings{.material_id = 1, .max_particle_count = max_particle_count},
  };
  std::expected<TestParticles, ParticlesFailure> built =
      BuildTestParticles(materials, kMaxAddedPerTry, kTestGridCellBlocks);
  EXPECT_TRUE(built.has_value());
  return std::move(*built);
}

// Adds the six on three blocks to material 0. The velocity of particle i along x is its id, i + 1.
bool ApplyAddOfSixWithIdAsSpeed(ParticlesTry& particles_try) {
  const std::vector<TestParticle> six = BuildSixOnThreeBlocks();
  NewParticlesArrays arrays = BuildNewParticlesArrays(six);
  for (std::size_t particle = 0; particle < six.size(); ++particle) {
    arrays.velocity[particle] = {.x = static_cast<double>(particle + 1), .y = 0, .z = 0};
  }
  return AddParticles(particles_try, 0, arrays.ToNewParticles(), AddReason::kFromSource).has_value();
}

// Groups the six on three blocks and commits them, so that a try of the particles holds them grouped.
bool ApplyCommitOfSixOnThreeBlocks(Particles& particles, const grid::StaggeredGrid& grid) {
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(particles);
  if (!particles_try.has_value() || !ApplyAddOfSixWithIdAsSpeed(*particles_try)) {
    return false;
  }
  if (!GroupParticlesByBlock(*particles_try, grid).has_value()) {
    return false;
  }
  return CommitTry(particles, std::move(*particles_try), kCommitTime).has_value();
}

// A grid piece and the memory it lives in, which outlives it.
struct PieceHolder {
  std::unique_ptr<grid::PieceBuffersRoom> room;
  std::unique_ptr<grid::GridPiece> piece;
};

// Builds the piece of `range` with the given border blocks into `holder`.
bool ApplyPiece(
    PieceHolder& holder,
    const grid::StaggeredGrid& whole,
    grid::CellBlockRange range,
    std::span<const grid::CellBlockIndex> border_blocks
) {
  std::optional<grid::PieceBuffersRoom> room = grid::BuildPieceBuffersRoom(kThreeBlocks);
  if (!room.has_value()) {
    return false;
  }
  holder.room = std::make_unique<grid::PieceBuffersRoom>(std::move(*room));
  std::expected<grid::GridPiece, grid::GridFailure> built =
      grid::BuildGridPiece(whole, range, border_blocks, holder.room->buffers);
  if (!built.has_value()) {
    return false;
  }
  holder.piece = std::make_unique<grid::GridPiece>(std::move(*built));
  return true;
}

// Builds the piece of `range` with the border that a stage of the transfer's width reads.
bool ApplyPieceWithBorder(PieceHolder& holder, const grid::StaggeredGrid& whole, grid::CellBlockRange range) {
  const std::expected<grid::RangeWithBorder, grid::GridFailure> found = grid::BuildRangeWithBorder(whole, range);
  return found.has_value() && ApplyPiece(holder, whole, range, found->border_blocks);
}

// The whole try, a loaded try and the grid, built for the tests that start from the six on three blocks.
struct SixOnThreeBlocks {
  grid::TestGrid built_grid;
  TestParticles whole;
  TestParticles loaded;
};

std::optional<SixOnThreeBlocks> BuildSix(std::size_t loaded_max_particle_count) {
  std::expected<grid::TestGrid, grid::GridFailure> built_grid = BuildThreeBlockGrid(kVersion, RunOn::kCpu);
  EXPECT_TRUE(built_grid.has_value());
  if (!built_grid.has_value()) {
    return std::nullopt;
  }
  SixOnThreeBlocks six{
      .built_grid = std::move(*built_grid),
      .whole = BuildLiquidParticles(kMaxParticleCount),
      .loaded = BuildLiquidParticles(loaded_max_particle_count),
  };
  EXPECT_TRUE(ApplyCommitOfSixOnThreeBlocks(six.whole.particles, six.built_grid.grid));
  return six;
}

// The ids of material 0 of `particles_try` over `range`, in grouped order.
std::vector<std::uint64_t> CopyIdsOf(const ParticlesTry& particles_try, grid::CellBlockRange range) {
  const std::expected<ParticleFields, ParticlesFailure> fields = BuildFieldsToRead(particles_try, 0, range);
  EXPECT_TRUE(fields.has_value());
  if (!fields.has_value()) {
    return {};
  }
  std::vector<std::uint64_t> ids;
  for (std::uint64_t particle = fields->group_begin[0]; particle < fields->group_begin[range.block_count]; ++particle) {
    ids.push_back(fields->id[particle]);
  }
  return ids;
}

// The position of the particle with `id` in material 0 of `particles_try`, found among the three blocks.
std::optional<Vec3> FindPositionOf(const ParticlesTry& particles_try, std::uint64_t id) {
  const std::expected<ParticleFields, ParticlesFailure> fields = BuildFieldsToRead(particles_try, 0, kAllBlocks);
  EXPECT_TRUE(fields.has_value());
  if (!fields.has_value()) {
    return std::nullopt;
  }
  for (std::size_t particle = 0; particle < fields->particle_count; ++particle) {
    if (fields->id[particle] == id) {
      return fields->position[particle];
    }
  }
  return std::nullopt;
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

bool ComputeIsSame(const Vec3& left, const Vec3& right) {
  return left.x == right.x && left.y == right.y && left.z == right.z;
}

// Adds {0, 0, 1} to the velocity for the next step of every particle of `range` of material 0.
bool ApplyLiftOfRange(ParticlesTry& particles_try, grid::CellBlockRange range) {
  const std::expected<ParticleFields, ParticlesFailure> fields = BuildFieldsToRead(particles_try, 0, range);
  if (!fields.has_value()) {
    return false;
  }
  const std::expected<ParticleFieldsToChange, ParticlesFailure> change =
      BuildFieldsToChange(particles_try, 0, range, ToFieldList({Field::kVelocityForNextStep}));
  if (!change.has_value()) {
    return false;
  }
  for (std::uint64_t particle = fields->group_begin[0]; particle < fields->group_begin[range.block_count]; ++particle) {
    change->velocity.for_next_step.write[particle] =
        change->velocity.for_next_step.read[particle] + Vec3{.x = 0, .y = 0, .z = 1};
  }
  return true;
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(WriteParticleGroups, MiddleBlockWithBorder_HoldsHandGroupsWithNoCopy) {
  std::optional<SixOnThreeBlocks> six = BuildSix(kMaxParticleCount);
  ASSERT_TRUE(six.has_value());
  std::expected<ParticlesTry, ParticlesFailure> whole_try = BuildTry(six->whole.particles);
  std::expected<ParticlesTry, ParticlesFailure> loaded_try = BuildTry(six->loaded.particles);
  ASSERT_TRUE(whole_try.has_value());
  ASSERT_TRUE(loaded_try.has_value());
  PieceHolder holder;
  ASSERT_TRUE(ApplyPieceWithBorder(holder, six->built_grid.grid, kMiddleBlock));
  ASSERT_EQ(holder.piece->grid().counts().cell_blocks, kThreeBlocks);

  const std::expected<WriteParticleGroupsResult, ParticlesFailure> written =
      WriteParticleGroups(*loaded_try, *holder.piece, *whole_try);

  ASSERT_TRUE(written.has_value());
  EXPECT_EQ(written->copy_count, 0U);
  EXPECT_EQ(written->bytes_copied, 0U);
  const SixOnThreeBlocksGrouping hand = BuildSixOnThreeBlocksGrouping();
  const std::expected<ParticleFields, ParticlesFailure> fields = BuildFieldsToRead(*loaded_try, 0, kAllBlocks);
  ASSERT_TRUE(fields.has_value());
  ASSERT_EQ(fields->particle_count, kSixOnThreeBlocksCount);
  for (std::size_t block = 0; block < hand.group_begin.size(); ++block) {
    EXPECT_EQ(fields->group_begin[block], hand.group_begin[block]) << "group_begin " << block;
  }
  for (std::size_t particle = 0; particle < kSixOnThreeBlocksCount; ++particle) {
    EXPECT_EQ(fields->id[particle], hand.grouped_ids[particle]) << "id " << particle;
    EXPECT_EQ(fields->velocity.for_next_step[particle].x, static_cast<double>(hand.grouped_ids[particle]));
  }
  for (std::size_t place = 0; place < hand.cell_begin.size(); ++place) {
    EXPECT_EQ(fields->cell_begin[place], hand.cell_begin[place]) << "cell_begin " << place;
  }
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(WriteParticleGroups, TwoSeparateRunsOfBlocks_LoadsThemInPieceOrder) {
  std::optional<SixOnThreeBlocks> six = BuildSix(kMaxParticleCount);
  ASSERT_TRUE(six.has_value());
  std::expected<ParticlesTry, ParticlesFailure> whole_try = BuildTry(six->whole.particles);
  std::expected<ParticlesTry, ParticlesFailure> loaded_try = BuildTry(six->loaded.particles);
  ASSERT_TRUE(whole_try.has_value());
  ASSERT_TRUE(loaded_try.has_value());
  // The range is block 0 and the border is block 2: the piece map {0, 2} skips block 1.
  PieceHolder holder;
  const std::array<grid::CellBlockIndex, 1> border = {grid::CellBlockIndex{.value = 2}};
  ASSERT_TRUE(ApplyPiece(holder, six->built_grid.grid, {.first_block = 0, .block_count = 1}, border));

  ASSERT_TRUE(WriteParticleGroups(*loaded_try, *holder.piece, *whole_try).has_value());

  const grid::CellBlockRange piece_blocks = {.first_block = 0, .block_count = 2};
  EXPECT_EQ(CopyIdsOf(*loaded_try, piece_blocks), (std::vector<std::uint64_t>{2, 4, 6, 3, 5}));
  const std::expected<ParticleFields, ParticlesFailure> fields = BuildFieldsToRead(*loaded_try, 0, piece_blocks);
  ASSERT_TRUE(fields.has_value());
  EXPECT_EQ(fields->group_begin[0], 0U);
  EXPECT_EQ(fields->group_begin[1], 3U);
  EXPECT_EQ(fields->group_begin[2], 5U);
  // Block 2 of the whole grid is block 1 of the piece, and its cell_begin entries are those of the whole try's block 2.
  const SixOnThreeBlocksGrouping hand = BuildSixOnThreeBlocksGrouping();
  constexpr std::size_t kPlaces = grid::kCellPlacesPerBlock;
  for (std::size_t place = 0; place < kPlaces; ++place) {
    EXPECT_EQ(fields->cell_begin[kPlaces + place], hand.cell_begin[(2 * kPlaces) + place]) << "place " << place;
  }
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(WriteParticleGroups, EveryMaterialOnAllBlocks_CopiesEveryCarriedArray) {
  std::expected<grid::TestGrid, grid::GridFailure> built_grid = BuildThreeBlockGrid(kVersion, RunOn::kCpu);
  ASSERT_TRUE(built_grid.has_value());
  const std::array<MaterialParticlesSettings, 6> materials = BuildSixMaterials();
  constexpr std::size_t kCountEach = 12;
  std::expected<TestParticles, ParticlesFailure> whole = BuildTestParticles(materials, kCountEach, kTestGridCellBlocks);
  std::expected<TestParticles, ParticlesFailure> loaded =
      BuildTestParticles(materials, kCountEach, kTestGridCellBlocks);
  ASSERT_TRUE(whole.has_value());
  ASSERT_TRUE(loaded.has_value());
  ASSERT_TRUE(ApplyAddOfEveryMaterial(whole->particles, built_grid->grid, kCountEach).has_value());
  std::expected<ParticlesTry, ParticlesFailure> whole_try = BuildTry(whole->particles);
  std::expected<ParticlesTry, ParticlesFailure> loaded_try = BuildTry(loaded->particles);
  ASSERT_TRUE(whole_try.has_value());
  ASSERT_TRUE(loaded_try.has_value());
  PieceHolder holder;
  ASSERT_TRUE(ApplyPieceWithBorder(holder, built_grid->grid, kMiddleBlock));

  ASSERT_TRUE(WriteParticleGroups(*loaded_try, *holder.piece, *whole_try).has_value());

  // The piece holds all three blocks, so the loaded values are the whole try's, array by array: ingredient fractions,
  // springy deformation, permanent volume change, plate side and merge wait passes included.
  for (std::size_t material = 0; material < materials.size(); ++material) {
    const std::expected<ParticleFields, ParticlesFailure> whole_fields =
        BuildFieldsToRead(*whole_try, material, kAllBlocks);
    const std::expected<ParticleFields, ParticlesFailure> loaded_fields =
        BuildFieldsToRead(*loaded_try, material, kAllBlocks);
    ASSERT_TRUE(whole_fields.has_value());
    ASSERT_TRUE(loaded_fields.has_value());
    EXPECT_EQ(whole_fields->particle_count, kCountEach) << "material " << material;
    EXPECT_EQ(ToFieldWords(*loaded_fields), ToFieldWords(*whole_fields)) << "material " << material;
    EXPECT_EQ(loaded_try->particle_count(material), kCountEach);
  }
}

TEST(WriteParticleGroups, PieceTooFull_IsTooManyParticles) {
  std::optional<SixOnThreeBlocks> six = BuildSix(5);
  ASSERT_TRUE(six.has_value());
  std::expected<ParticlesTry, ParticlesFailure> whole_try = BuildTry(six->whole.particles);
  std::expected<ParticlesTry, ParticlesFailure> loaded_try = BuildTry(six->loaded.particles);
  ASSERT_TRUE(whole_try.has_value());
  ASSERT_TRUE(loaded_try.has_value());
  PieceHolder holder;
  ASSERT_TRUE(ApplyPieceWithBorder(holder, six->built_grid.grid, kMiddleBlock));
  const std::vector<std::uint64_t> whole_ids_before = CopyIdsOf(*whole_try, kAllBlocks);

  const std::expected<WriteParticleGroupsResult, ParticlesFailure> written =
      WriteParticleGroups(*loaded_try, *holder.piece, *whole_try);

  ASSERT_FALSE(written.has_value());
  EXPECT_EQ(written.error().error, ParticlesError::kTooManyParticles);
  EXPECT_EQ(written.error().material_index, 0U);
  EXPECT_EQ(written.error().magnitude, 6.0);
  EXPECT_EQ(CopyIdsOf(*whole_try, kAllBlocks), whole_ids_before);
  EXPECT_EQ(whole_try->particle_count(0), kSixOnThreeBlocksCount);
}

TEST(ReadParticleGroups, AfterAFailedWrite_IsGroupingStale) {
  std::optional<SixOnThreeBlocks> six = BuildSix(5);
  ASSERT_TRUE(six.has_value());
  std::expected<ParticlesTry, ParticlesFailure> whole_try = BuildTry(six->whole.particles);
  std::expected<ParticlesTry, ParticlesFailure> loaded_try = BuildTry(six->loaded.particles);
  ASSERT_TRUE(whole_try.has_value());
  ASSERT_TRUE(loaded_try.has_value());
  PieceHolder holder;
  ASSERT_TRUE(ApplyPieceWithBorder(holder, six->built_grid.grid, kMiddleBlock));
  ASSERT_FALSE(WriteParticleGroups(*loaded_try, *holder.piece, *whole_try).has_value());

  const std::expected<void, ParticlesFailure> read =
      ReadParticleGroups(*loaded_try, holder.piece->range_in_whole_grid(), ToFieldList({Field::kPosition}), *whole_try);

  ASSERT_FALSE(read.has_value());
  EXPECT_EQ(read.error().error, ParticlesError::kGroupingStale);
}

TEST(WriteParticleGroups, WholeHasWaitingParticles_IsGroupingStale) {
  std::optional<SixOnThreeBlocks> six = BuildSix(kMaxParticleCount);
  ASSERT_TRUE(six.has_value());
  std::expected<ParticlesTry, ParticlesFailure> whole_try = BuildTry(six->whole.particles);
  std::expected<ParticlesTry, ParticlesFailure> loaded_try = BuildTry(six->loaded.particles);
  ASSERT_TRUE(whole_try.has_value());
  ASSERT_TRUE(loaded_try.has_value());
  const std::vector<TestParticle> one_more = {BuildSixOnThreeBlocks().front()};
  const NewParticlesArrays arrays = BuildNewParticlesArrays(one_more);
  ASSERT_TRUE(AddParticles(*whole_try, 0, arrays.ToNewParticles(), AddReason::kFromSource).has_value());
  PieceHolder holder;
  ASSERT_TRUE(ApplyPieceWithBorder(holder, six->built_grid.grid, kMiddleBlock));

  const std::expected<WriteParticleGroupsResult, ParticlesFailure> written =
      WriteParticleGroups(*loaded_try, *holder.piece, *whole_try);

  ASSERT_FALSE(written.has_value());
  EXPECT_EQ(written.error().error, ParticlesError::kGroupingStale);
  EXPECT_EQ(written.error().material_index, 0U);
  EXPECT_EQ(written.error().magnitude, 1.0);
  EXPECT_EQ(whole_try->waiting_count(), 1U);
}

TEST(WriteParticleGroups, WholeGroupedForAnotherGridVersion_IsGroupingStale) {
  std::optional<SixOnThreeBlocks> six = BuildSix(kMaxParticleCount);
  ASSERT_TRUE(six.has_value());
  std::expected<grid::TestGrid, grid::GridFailure> newer_grid = BuildThreeBlockGrid({.value = 2}, RunOn::kCpu);
  ASSERT_TRUE(newer_grid.has_value());
  std::expected<ParticlesTry, ParticlesFailure> whole_try = BuildTry(six->whole.particles);
  std::expected<ParticlesTry, ParticlesFailure> loaded_try = BuildTry(six->loaded.particles);
  ASSERT_TRUE(whole_try.has_value());
  ASSERT_TRUE(loaded_try.has_value());
  PieceHolder holder;
  ASSERT_TRUE(ApplyPieceWithBorder(holder, newer_grid->grid, kMiddleBlock));

  const std::expected<WriteParticleGroupsResult, ParticlesFailure> written =
      WriteParticleGroups(*loaded_try, *holder.piece, *whole_try);

  ASSERT_FALSE(written.has_value());
  EXPECT_EQ(written.error().error, ParticlesError::kGroupingStale);
}

TEST(WriteParticleGroups, WholeWrittenForSomeBlocks_CopiesNewestValues) {
  std::optional<SixOnThreeBlocks> six = BuildSix(kMaxParticleCount);
  ASSERT_TRUE(six.has_value());
  std::expected<ParticlesTry, ParticlesFailure> whole_try = BuildTry(six->whole.particles);
  std::expected<ParticlesTry, ParticlesFailure> loaded_try = BuildTry(six->loaded.particles);
  ASSERT_TRUE(whole_try.has_value());
  ASSERT_TRUE(loaded_try.has_value());
  const std::optional<Vec3> committed_position_of_one = FindPositionOf(*whole_try, 1);
  const std::optional<Vec3> committed_position_of_three = FindPositionOf(*whole_try, 3);
  ASSERT_TRUE(committed_position_of_one.has_value());
  ASSERT_TRUE(committed_position_of_three.has_value());
  // A stage wrote position for block 1 only, which holds the particle of id 1; block 2 keeps its committed value.
  ASSERT_TRUE(ApplyMoveOfRange(*whole_try, kMiddleBlock));
  PieceHolder holder;
  ASSERT_TRUE(ApplyPieceWithBorder(holder, six->built_grid.grid, kMiddleBlock));

  ASSERT_TRUE(WriteParticleGroups(*loaded_try, *holder.piece, *whole_try).has_value());

  const std::optional<Vec3> loaded_position_of_one = FindPositionOf(*loaded_try, 1);
  const std::optional<Vec3> loaded_position_of_three = FindPositionOf(*loaded_try, 3);
  ASSERT_TRUE(loaded_position_of_one.has_value());
  ASSERT_TRUE(loaded_position_of_three.has_value());
  EXPECT_TRUE(ComputeIsSame(*loaded_position_of_one, *committed_position_of_one + kMove));
  EXPECT_TRUE(ComputeIsSame(*loaded_position_of_three, *committed_position_of_three));
  // The whole try still holds both values, written for block 1 only.
  const std::optional<Vec3> whole_position_of_one = FindPositionOf(*whole_try, 1);
  ASSERT_TRUE(whole_position_of_one.has_value());
  EXPECT_TRUE(ComputeIsSame(*whole_position_of_one, *committed_position_of_one + kMove));
}

TEST(WriteParticleGroups, WholeWroteThisStepVelocityForOneBlock_LoadsItForThatBlockOnly) {
  std::optional<SixOnThreeBlocks> six = BuildSix(kMaxParticleCount);
  ASSERT_TRUE(six.has_value());
  std::expected<ParticlesTry, ParticlesFailure> whole_try = BuildTry(six->whole.particles);
  std::expected<ParticlesTry, ParticlesFailure> loaded_try = BuildTry(six->loaded.particles);
  ASSERT_TRUE(whole_try.has_value());
  ASSERT_TRUE(loaded_try.has_value());
  const std::expected<ParticleFields, ParticlesFailure> whole_fields = BuildFieldsToRead(*whole_try, 0, kMiddleBlock);
  const std::expected<ParticleFieldsToChange, ParticlesFailure> change =
      BuildFieldsToChange(*whole_try, 0, kMiddleBlock, ToFieldList({Field::kVelocityForThisStep}));
  ASSERT_TRUE(whole_fields.has_value());
  ASSERT_TRUE(change.has_value());
  change->velocity.for_this_step.write[whole_fields->group_begin[0]] = {.x = 7, .y = 8, .z = 9};
  PieceHolder holder;
  ASSERT_TRUE(ApplyPieceWithBorder(holder, six->built_grid.grid, kMiddleBlock));

  ASSERT_TRUE(WriteParticleGroups(*loaded_try, *holder.piece, *whole_try).has_value());

  const std::expected<ParticleFields, ParticlesFailure> middle = BuildFieldsToRead(*loaded_try, 0, kMiddleBlock);
  const std::expected<ParticleFields, ParticlesFailure> all = BuildFieldsToRead(*loaded_try, 0, kAllBlocks);
  ASSERT_TRUE(middle.has_value());
  ASSERT_TRUE(all.has_value());
  ASSERT_NE(middle->velocity.for_this_step, nullptr);
  EXPECT_TRUE(ComputeIsSame(middle->velocity.for_this_step[middle->group_begin[0]], {.x = 7, .y = 8, .z = 9}));
  EXPECT_EQ(all->velocity.for_this_step, nullptr);
}

TEST(WriteParticleGroups, LoadedTryAlreadyHeldAPiece_ForgetsItsEarlierWrites) {
  std::optional<SixOnThreeBlocks> six = BuildSix(kMaxParticleCount);
  ASSERT_TRUE(six.has_value());
  std::expected<ParticlesTry, ParticlesFailure> whole_try = BuildTry(six->whole.particles);
  std::expected<ParticlesTry, ParticlesFailure> loaded_try = BuildTry(six->loaded.particles);
  ASSERT_TRUE(whole_try.has_value());
  ASSERT_TRUE(loaded_try.has_value());
  PieceHolder holder;
  ASSERT_TRUE(ApplyPieceWithBorder(holder, six->built_grid.grid, kMiddleBlock));
  ASSERT_TRUE(WriteParticleGroups(*loaded_try, *holder.piece, *whole_try).has_value());
  ASSERT_TRUE(ApplyMoveOfRange(*loaded_try, kAllBlocks));
  const std::optional<Vec3> committed_position_of_one = FindPositionOf(*whole_try, 1);
  ASSERT_TRUE(committed_position_of_one.has_value());

  ASSERT_TRUE(WriteParticleGroups(*loaded_try, *holder.piece, *whole_try).has_value());

  const std::optional<Vec3> loaded_position_of_one = FindPositionOf(*loaded_try, 1);
  ASSERT_TRUE(loaded_position_of_one.has_value());
  EXPECT_TRUE(ComputeIsSame(*loaded_position_of_one, *committed_position_of_one));
}

TEST(WriteParticleGroups, SameTryForBoth_IsBadInput) {
  std::optional<SixOnThreeBlocks> six = BuildSix(kMaxParticleCount);
  ASSERT_TRUE(six.has_value());
  std::expected<ParticlesTry, ParticlesFailure> whole_try = BuildTry(six->whole.particles);
  ASSERT_TRUE(whole_try.has_value());
  PieceHolder holder;
  ASSERT_TRUE(ApplyPieceWithBorder(holder, six->built_grid.grid, kMiddleBlock));

  const std::expected<WriteParticleGroupsResult, ParticlesFailure> written =
      WriteParticleGroups(*whole_try, *holder.piece, *whole_try);

  ASSERT_FALSE(written.has_value());
  EXPECT_EQ(written.error().error, ParticlesError::kBadInput);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ReadParticleGroups, MiddleRangeChanged_CopiesOnlyItsParticles) {
  std::optional<SixOnThreeBlocks> six = BuildSix(kMaxParticleCount);
  ASSERT_TRUE(six.has_value());
  std::expected<ParticlesTry, ParticlesFailure> whole_try = BuildTry(six->whole.particles);
  std::expected<ParticlesTry, ParticlesFailure> loaded_try = BuildTry(six->loaded.particles);
  ASSERT_TRUE(whole_try.has_value());
  ASSERT_TRUE(loaded_try.has_value());
  PieceHolder holder;
  ASSERT_TRUE(ApplyPieceWithBorder(holder, six->built_grid.grid, kMiddleBlock));
  ASSERT_TRUE(WriteParticleGroups(*loaded_try, *holder.piece, *whole_try).has_value());
  const std::vector<TestParticle> particles = BuildSixOnThreeBlocks();
  // Every loaded position changes, the range's and the border's.
  ASSERT_TRUE(ApplyMoveOfRange(*loaded_try, kAllBlocks));

  const std::expected<void, ParticlesFailure> read =
      ReadParticleGroups(*loaded_try, holder.piece->range_in_whole_grid(), ToFieldList({Field::kPosition}), *whole_try);

  ASSERT_TRUE(read.has_value());
  for (std::uint64_t id = 1; id <= kSixOnThreeBlocksCount; ++id) {
    const std::optional<Vec3> position = FindPositionOf(*whole_try, id);
    ASSERT_TRUE(position.has_value());
    const Vec3 committed_position = particles[id - 1].position;
    const Vec3 expected = id == 1 ? committed_position + kMove : committed_position;
    EXPECT_TRUE(ComputeIsSame(*position, expected)) << "id " << id;
  }
  // The arrays that were not named are untouched, and so is the loaded try.
  const std::expected<ParticleFields, ParticlesFailure> fields = BuildFieldsToRead(*whole_try, 0, kAllBlocks);
  ASSERT_TRUE(fields.has_value());
  for (std::size_t particle = 0; particle < kSixOnThreeBlocksCount; ++particle) {
    EXPECT_EQ(fields->velocity.for_next_step[particle].x, static_cast<double>(fields->id[particle]));
  }
}

TEST(ReadParticleGroups, RangeNotTheLoadedOne_IsBadInput) {
  std::optional<SixOnThreeBlocks> six = BuildSix(kMaxParticleCount);
  ASSERT_TRUE(six.has_value());
  std::expected<ParticlesTry, ParticlesFailure> whole_try = BuildTry(six->whole.particles);
  std::expected<ParticlesTry, ParticlesFailure> loaded_try = BuildTry(six->loaded.particles);
  ASSERT_TRUE(whole_try.has_value());
  ASSERT_TRUE(loaded_try.has_value());
  PieceHolder holder;
  ASSERT_TRUE(ApplyPieceWithBorder(holder, six->built_grid.grid, kMiddleBlock));
  ASSERT_TRUE(WriteParticleGroups(*loaded_try, *holder.piece, *whole_try).has_value());

  const std::expected<void, ParticlesFailure> read = ReadParticleGroups(
      *loaded_try,
      {.first_block = 0, .block_count = 1},
      ToFieldList({Field::kPosition}),
      *whole_try
  );

  ASSERT_FALSE(read.has_value());
  EXPECT_EQ(read.error().error, ParticlesError::kBadInput);
}

TEST(ReadParticleGroups, MassField_IsWrongFields) {
  std::optional<SixOnThreeBlocks> six = BuildSix(kMaxParticleCount);
  ASSERT_TRUE(six.has_value());
  std::expected<ParticlesTry, ParticlesFailure> whole_try = BuildTry(six->whole.particles);
  std::expected<ParticlesTry, ParticlesFailure> loaded_try = BuildTry(six->loaded.particles);
  ASSERT_TRUE(whole_try.has_value());
  ASSERT_TRUE(loaded_try.has_value());
  PieceHolder holder;
  ASSERT_TRUE(ApplyPieceWithBorder(holder, six->built_grid.grid, kMiddleBlock));
  ASSERT_TRUE(WriteParticleGroups(*loaded_try, *holder.piece, *whole_try).has_value());

  const std::expected<void, ParticlesFailure> read = ReadParticleGroups(
      *loaded_try,
      holder.piece->range_in_whole_grid(),
      ToFieldList({Field::kPosition, Field::kMass}),
      *whole_try
  );

  ASSERT_FALSE(read.has_value());
  EXPECT_EQ(read.error().error, ParticlesError::kWrongFields);
  EXPECT_EQ(read.error().magnitude, static_cast<double>(Field::kMass));
  // Nothing was copied: the position of the particle of id 1 is still the committed one.
  const std::optional<Vec3> position = FindPositionOf(*whole_try, 1);
  ASSERT_TRUE(position.has_value());
  EXPECT_TRUE(ComputeIsSame(*position, BuildSixOnThreeBlocks()[0].position));
}

TEST(ReadParticleGroups, ArrayTheMaterialDoesNotCarry_IsWrongFields) {
  std::optional<SixOnThreeBlocks> six = BuildSix(kMaxParticleCount);
  ASSERT_TRUE(six.has_value());
  std::expected<ParticlesTry, ParticlesFailure> whole_try = BuildTry(six->whole.particles);
  std::expected<ParticlesTry, ParticlesFailure> loaded_try = BuildTry(six->loaded.particles);
  ASSERT_TRUE(whole_try.has_value());
  ASSERT_TRUE(loaded_try.has_value());
  PieceHolder holder;
  ASSERT_TRUE(ApplyPieceWithBorder(holder, six->built_grid.grid, kMiddleBlock));
  ASSERT_TRUE(WriteParticleGroups(*loaded_try, *holder.piece, *whole_try).has_value());

  const std::expected<void, ParticlesFailure> read = ReadParticleGroups(
      *loaded_try,
      holder.piece->range_in_whole_grid(),
      ToFieldList({Field::kPlateSide}),
      *whole_try
  );

  ASSERT_FALSE(read.has_value());
  EXPECT_EQ(read.error().error, ParticlesError::kWrongFields);
  EXPECT_EQ(read.error().magnitude, static_cast<double>(Field::kPlateSide));
}

TEST(ReadParticleGroups, LoadedTryNeverWritten_IsGroupingStale) {
  std::optional<SixOnThreeBlocks> six = BuildSix(kMaxParticleCount);
  ASSERT_TRUE(six.has_value());
  std::expected<ParticlesTry, ParticlesFailure> whole_try = BuildTry(six->whole.particles);
  std::expected<ParticlesTry, ParticlesFailure> loaded_try = BuildTry(six->loaded.particles);
  ASSERT_TRUE(whole_try.has_value());
  ASSERT_TRUE(loaded_try.has_value());

  const std::expected<void, ParticlesFailure> read =
      ReadParticleGroups(*loaded_try, kMiddleBlock, ToFieldList({Field::kPosition}), *whole_try);

  ASSERT_FALSE(read.has_value());
  EXPECT_EQ(read.error().error, ParticlesError::kGroupingStale);
}

TEST(ReadParticleGroups, LoadedTryAddedTo_IsGroupingStale) {
  std::optional<SixOnThreeBlocks> six = BuildSix(kMaxParticleCount);
  ASSERT_TRUE(six.has_value());
  std::expected<ParticlesTry, ParticlesFailure> whole_try = BuildTry(six->whole.particles);
  std::expected<ParticlesTry, ParticlesFailure> loaded_try = BuildTry(six->loaded.particles);
  ASSERT_TRUE(whole_try.has_value());
  ASSERT_TRUE(loaded_try.has_value());
  PieceHolder holder;
  ASSERT_TRUE(ApplyPieceWithBorder(holder, six->built_grid.grid, kMiddleBlock));
  ASSERT_TRUE(WriteParticleGroups(*loaded_try, *holder.piece, *whole_try).has_value());
  ASSERT_TRUE(ApplyAddOfSixWithIdAsSpeed(*loaded_try));

  const std::expected<void, ParticlesFailure> read =
      ReadParticleGroups(*loaded_try, holder.piece->range_in_whole_grid(), ToFieldList({Field::kPosition}), *whole_try);

  ASSERT_FALSE(read.has_value());
  EXPECT_EQ(read.error().error, ParticlesError::kGroupingStale);
}

TEST(ReadParticleGroups, LoadedTryRegrouped_IsGroupingStale) {
  std::optional<SixOnThreeBlocks> six = BuildSix(kMaxParticleCount);
  ASSERT_TRUE(six.has_value());
  std::expected<ParticlesTry, ParticlesFailure> whole_try = BuildTry(six->whole.particles);
  std::expected<ParticlesTry, ParticlesFailure> loaded_try = BuildTry(six->loaded.particles);
  ASSERT_TRUE(whole_try.has_value());
  ASSERT_TRUE(loaded_try.has_value());
  PieceHolder holder;
  ASSERT_TRUE(ApplyPieceWithBorder(holder, six->built_grid.grid, kMiddleBlock));
  ASSERT_TRUE(WriteParticleGroups(*loaded_try, *holder.piece, *whole_try).has_value());
  ASSERT_TRUE(GroupParticlesByBlock(*loaded_try, holder.piece->grid()).has_value());

  const std::expected<void, ParticlesFailure> read =
      ReadParticleGroups(*loaded_try, holder.piece->range_in_whole_grid(), ToFieldList({Field::kPosition}), *whole_try);

  ASSERT_FALSE(read.has_value());
  EXPECT_EQ(read.error().error, ParticlesError::kGroupingStale);
}

TEST(RemoveParticles, OnLoadedTry_IsBadInput) {
  std::optional<SixOnThreeBlocks> six = BuildSix(kMaxParticleCount);
  ASSERT_TRUE(six.has_value());
  std::expected<ParticlesTry, ParticlesFailure> whole_try = BuildTry(six->whole.particles);
  std::expected<ParticlesTry, ParticlesFailure> loaded_try = BuildTry(six->loaded.particles);
  ASSERT_TRUE(whole_try.has_value());
  ASSERT_TRUE(loaded_try.has_value());
  PieceHolder holder;
  ASSERT_TRUE(ApplyPieceWithBorder(holder, six->built_grid.grid, kMiddleBlock));
  ASSERT_TRUE(WriteParticleGroups(*loaded_try, *holder.piece, *whole_try).has_value());
  const std::array<std::size_t, 1> first_particle = {0};

  const std::expected<RemoveParticlesResult, ParticlesFailure> removed =
      RemoveParticles(*loaded_try, 0, first_particle, RemoveReason::kLeftDomain);

  ASSERT_FALSE(removed.has_value());
  EXPECT_EQ(removed.error().error, ParticlesError::kBadInput);
  // The loaded try is as it was: it still holds the six, none marked, and its groups still read back.
  EXPECT_EQ(loaded_try->particle_count(0), kSixOnThreeBlocksCount);
  EXPECT_TRUE(
      ReadParticleGroups(*loaded_try, holder.piece->range_in_whole_grid(), ToFieldList({Field::kPosition}), *whole_try)
          .has_value()
  );
}

// Loads each of the three ranges in turn into one loaded try, adds {0, 0, 1} to the velocity of the range and reads the
// range back, for the first `range_count` ranges.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
void ApplyLiftThroughRanges(SixOnThreeBlocks& six, ParticlesTry& whole_try, std::uint32_t range_count) {
  std::expected<ParticlesTry, ParticlesFailure> loaded_try = BuildTry(six.loaded.particles);
  ASSERT_TRUE(loaded_try.has_value());
  for (std::uint32_t first_block = 0; first_block < range_count; ++first_block) {
    const grid::CellBlockRange range = {.first_block = first_block, .block_count = 1};
    PieceHolder holder;
    ASSERT_TRUE(ApplyPieceWithBorder(holder, six.built_grid.grid, range));
    ASSERT_TRUE(WriteParticleGroups(*loaded_try, *holder.piece, whole_try).has_value());
    ASSERT_TRUE(ApplyLiftOfRange(*loaded_try, holder.piece->range()));
    ASSERT_TRUE(ReadParticleGroups(
                    *loaded_try,
                    holder.piece->range_in_whole_grid(),
                    ToFieldList({Field::kVelocityForNextStep}),
                    whole_try
    )
                    .has_value());
  }
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ReadParticleGroups, EveryRangeRead_CommitSucceeds) {
  std::optional<SixOnThreeBlocks> six = BuildSix(kMaxParticleCount);
  ASSERT_TRUE(six.has_value());
  std::expected<ParticlesTry, ParticlesFailure> whole_try = BuildTry(six->whole.particles);
  ASSERT_TRUE(whole_try.has_value());
  ApplyLiftThroughRanges(*six, *whole_try, kThreeBlocks);

  const std::expected<void, ParticlesFailure> committed =
      CommitTry(six->whole.particles, std::move(*whole_try), 2 * kCommitTime);

  ASSERT_TRUE(committed.has_value());
  std::expected<ParticlesTry, ParticlesFailure> check_try = BuildTry(six->whole.particles);
  ASSERT_TRUE(check_try.has_value());
  const std::expected<ParticleFields, ParticlesFailure> fields = BuildFieldsToRead(*check_try, 0, kAllBlocks);
  ASSERT_TRUE(fields.has_value());
  ASSERT_EQ(fields->particle_count, kSixOnThreeBlocksCount);
  for (std::size_t particle = 0; particle < kSixOnThreeBlocksCount; ++particle) {
    EXPECT_EQ(fields->velocity.for_next_step[particle].x, static_cast<double>(fields->id[particle]));
    EXPECT_EQ(fields->velocity.for_next_step[particle].z, 1.0) << "particle " << particle;
  }
}

TEST(ReadParticleGroups, OneRangeMissing_IsPartlyWritten) {
  std::optional<SixOnThreeBlocks> six = BuildSix(kMaxParticleCount);
  ASSERT_TRUE(six.has_value());
  std::expected<ParticlesTry, ParticlesFailure> whole_try = BuildTry(six->whole.particles);
  ASSERT_TRUE(whole_try.has_value());
  ApplyLiftThroughRanges(*six, *whole_try, kThreeBlocks - 1);

  const std::expected<void, ParticlesFailure> committed =
      CommitTry(six->whole.particles, std::move(*whole_try), 2 * kCommitTime);

  ASSERT_FALSE(committed.has_value());
  EXPECT_EQ(committed.error().error, ParticlesError::kArrayPartlyWritten);
  EXPECT_EQ(committed.error().magnitude, 2.0);
}

}  // namespace
}  // namespace fluidity::particles
