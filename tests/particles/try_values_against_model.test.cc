#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/particles/add_particles.h"
#include "fluidity/particles/group_particles_by_block.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particles.h"
#include "fluidity/particles/particles_error.h"
#include "fluidity/particles/particles_try.h"
#include "fluidity/particles/testing/newest_values_model.h"
#include "fluidity/particles/testing/particles_support.h"

// A try changes the position of the cloud of 200 particles over seeded ranges of 1 to 5 cell blocks of the centre-split
// grid. After each change every value a read of the try shows is compared with the newest value of a model that keeps
// one flag for each particle, and the commit is compared with the model's answer.

namespace fluidity::particles {
namespace {

constexpr grid::GridVersion kVersion{.value = 1};
constexpr std::size_t kMaxAddedPerTry = 512;
constexpr std::size_t kTryCount = 5;
constexpr std::size_t kChangesPerTry = 8;  // 40 seeded changes in all.
constexpr std::uint64_t kLongestRange = 5;  // Cell blocks.

bool ComputeIsSameVector(const Vec3& left, const Vec3& right) {
  return left.x == right.x && left.y == right.y && left.z == right.z;
}

// A position in the cell blocks' region, drawn from the generator.
Vec3 BuildDrawnPosition(SplitMix64& generator) {
  const double along_x = 1 + (6 * ComputeNextUnitDouble(generator));
  const double along_y = 1 + (6 * ComputeNextUnitDouble(generator));
  const double along_z = 1 + (6 * ComputeNextUnitDouble(generator));
  return {.x = along_x, .y = along_y, .z = along_z};
}

// The committed positions of all particles of material 0, in grouped order.
std::vector<Vec3> ReadCommittedPositions(const Particles& particles, grid::CellBlockRange all_blocks) {
  const std::expected<ParticleFields, ParticlesFailure> fields = BuildFieldsToRead(particles, 0, all_blocks);
  EXPECT_TRUE(fields.has_value());
  if (!fields.has_value()) {
    return {};
  }
  const std::span<const Vec3> positions(fields->position, fields->particle_count);
  return {positions.begin(), positions.end()};
}

// The model of the positions: the committed ones, nothing written.
NewestValuesModel<Vec3> BuildModel(std::span<const Vec3> committed_positions) {
  return {
      .committed = std::vector<Vec3>(committed_positions.begin(), committed_positions.end()),
      .in_try = std::vector<Vec3>(committed_positions.size()),
      .is_written = std::vector<std::uint8_t>(committed_positions.size(), 0),
  };
}

// A block may hold no particle for the model to flag, so the commit is also compared with a second model that has one
// entry for each cell block: written by a change that includes the block.
NewestValuesModel<std::uint8_t> BuildBlockModel(std::size_t block_count) {
  return {
      .committed = std::vector<std::uint8_t>(block_count, 0),
      .in_try = std::vector<std::uint8_t>(block_count, 0),
      .is_written = std::vector<std::uint8_t>(block_count, 0),
  };
}

struct TryModels {
  NewestValuesModel<Vec3> positions;
  NewestValuesModel<std::uint8_t> blocks;
};

// Compares the newest position of every particle with the model, reading each cell block by itself: a block is always
// all written or none written, so the read has one pointer for it.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
void CheckNewestPositions(
    const ParticlesTry& particles_try,
    const NewestValuesModel<Vec3>& model,
    std::span<const std::uint64_t> block_first_particles,
    const std::string& what
) {
  for (std::size_t block = 0; block + 1 < block_first_particles.size(); ++block) {
    const std::expected<ParticleFields, ParticlesFailure> fields =
        BuildFieldsToRead(particles_try, 0, {.first_block = static_cast<std::uint32_t>(block), .block_count = 1});
    ASSERT_TRUE(fields.has_value()) << what << " block " << block;
    for (std::uint64_t particle = block_first_particles[block]; particle < block_first_particles[block + 1];
         ++particle) {
      EXPECT_TRUE(ComputeIsSameVector(fields->position[particle], ComputeNewest(model, particle)))
          << what << " block " << block << " particle " << particle;
    }
  }
}

// One seeded change: the range, its particles read against the model, then new positions written to both.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
void ApplySeededChange(
    ParticlesTry& particles_try,
    TryModels& models,
    grid::CellBlockRange range,
    std::span<const std::uint64_t> block_first_particles,
    SplitMix64& generator
) {
  const std::expected<ParticleFieldsToChange, ParticlesFailure> fields =
      BuildFieldsToChange(particles_try, 0, range, ToFieldList({Field::kPosition}));
  ASSERT_TRUE(fields.has_value());
  const std::uint64_t first_particle = block_first_particles[range.first_block];
  const std::uint64_t end_particle = block_first_particles[range.first_block + range.block_count];
  ASSERT_EQ(fields->particle_count, end_particle - first_particle);
  std::vector<Vec3> written;
  for (std::uint64_t particle = first_particle; particle < end_particle; ++particle) {
    EXPECT_TRUE(ComputeIsSameVector(fields->position.read[particle], ComputeNewest(models.positions, particle)))
        << "read of particle " << particle;
    written.push_back(BuildDrawnPosition(generator));
    fields->position.write[particle] = written.back();
  }
  ApplyWrite(models.positions, first_particle, std::span<const Vec3>(written));
  const std::vector<std::uint8_t> block_flags(range.block_count, 1);
  ApplyWrite(models.blocks, range.first_block, std::span<const std::uint8_t>(block_flags));
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(CommitTry, SeededChangesOfPosition_ReadAndCommitAsTheModelSays) {
  const auto built = BuildCentreSplitGrid(kVersion, RunOn::kCpu);
  ASSERT_TRUE(built.has_value());
  const grid::StaggeredGrid& grid = built->grid;
  const grid::GridTables tables = grid.tables(RunOn::kCpu);
  const std::vector<TestParticle> cloud = BuildCloud(tables);
  ASSERT_EQ(cloud.size(), kCloudParticleCount);

  const std::array<MaterialParticlesSettings, 1> materials = {{{.material_id = 1, .max_particle_count = 1024}}};
  std::expected<TestParticles, ParticlesFailure> test_particles =
      BuildTestParticles(materials, kMaxAddedPerTry, kTestGridCellBlocks);
  ASSERT_TRUE(test_particles.has_value());
  Particles& particles = test_particles->particles;
  {
    std::expected<ParticlesTry, ParticlesFailure> first = BuildTry(particles);
    ASSERT_TRUE(first.has_value());
    const NewParticlesArrays arrays = BuildNewParticlesArrays(cloud);
    ASSERT_TRUE(AddParticles(*first, 0, arrays.ToNewParticles(), AddReason::kFromSource).has_value());
    ASSERT_TRUE(GroupParticlesByBlock(*first, grid).has_value());
    ASSERT_TRUE(CommitTry(particles, std::move(*first), 0.5).has_value());
  }

  const grid::CellBlockRange all_blocks = grid.all_blocks();
  const std::size_t block_count = all_blocks.block_count;
  const std::expected<ParticleFields, ParticlesFailure> committed_fields = BuildFieldsToRead(particles, 0, all_blocks);
  ASSERT_TRUE(committed_fields.has_value());
  const std::vector<std::uint64_t> block_first_particles(
      committed_fields->group_begin,
      committed_fields->group_begin + block_count + 1
  );
  ASSERT_EQ(block_first_particles.back(), kCloudParticleCount);

  SplitMix64 generator{.state = kTestSeed};
  std::size_t commit_count = 0;
  std::size_t partly_written_count = 0;
  for (std::size_t try_index = 0; try_index < kTryCount; ++try_index) {
    const std::string what = "try " + std::to_string(try_index);
    TryModels models{
        .positions = BuildModel(ReadCommittedPositions(particles, all_blocks)),
        .blocks = BuildBlockModel(block_count),
    };
    std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(particles);
    ASSERT_TRUE(particles_try.has_value());
    for (std::size_t change = 0; change < kChangesPerTry; ++change) {
      const auto first_block = static_cast<std::uint32_t>(ComputeNext(generator) % block_count);
      const std::uint64_t wanted_count = 1 + (ComputeNext(generator) % kLongestRange);
      const auto range_count =
          static_cast<std::uint32_t>(std::min<std::uint64_t>(wanted_count, block_count - first_block));
      ApplySeededChange(
          *particles_try,
          models,
          {.first_block = first_block, .block_count = range_count},
          block_first_particles,
          generator
      );
      CheckNewestPositions(*particles_try, models.positions, block_first_particles, what);
    }
    if (try_index % 2 == 1) {
      // Write the blocks no change reached, so that this try can be committed.
      for (std::uint32_t block = 0; block < block_count; ++block) {
        if (models.blocks.is_written[block] == 0) {
          ApplySeededChange(
              *particles_try,
              models,
              {.first_block = block, .block_count = 1},
              block_first_particles,
              generator
          );
        }
      }
      CheckNewestPositions(*particles_try, models.positions, block_first_particles, what);
    }

    // The commit succeeds exactly when every block was written (or none): the cell-block model says so, and it can say
    // so only if the particle model has every flag.
    const bool can_commit = ComputeCanCommit(models.blocks);
    if (can_commit) {
      EXPECT_TRUE(ComputeCanCommit(models.positions)) << what;
    }
    const std::expected<void, ParticlesFailure> committed =
        CommitTry(particles, std::move(*particles_try), 1.0 + static_cast<double>(try_index));
    EXPECT_EQ(committed.has_value(), can_commit) << what;
    if (committed.has_value()) {
      commit_count += 1;
      ApplyCommit(models.positions);
    } else {
      partly_written_count += 1;
      EXPECT_EQ(committed.error().error, ParticlesError::kArrayPartlyWritten) << what;
    }
    // Committed or dropped, the committed positions are the model's committed values.
    const std::vector<Vec3> committed_positions = ReadCommittedPositions(particles, all_blocks);
    ASSERT_EQ(committed_positions.size(), models.positions.committed.size());
    for (std::size_t particle = 0; particle < committed_positions.size(); ++particle) {
      EXPECT_TRUE(ComputeIsSameVector(committed_positions[particle], models.positions.committed[particle]))
          << what << " particle " << particle;
    }
  }
  // Both outcomes were reached: odd tries cover every block, even ones leave some uncovered.
  EXPECT_GT(commit_count, 0U);
  EXPECT_GT(partly_written_count, 0U);
}

}  // namespace
}  // namespace fluidity::particles
