#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <utility>
#include <vector>

#include "fluidity/base/run_on.h"
#include "fluidity/base/tree_sum.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/particles/add_particles.h"
#include "fluidity/particles/group_particles_by_block.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particles.h"
#include "fluidity/particles/particles_error.h"
#include "fluidity/particles/particles_try.h"
#include "fluidity/particles/testing/particles_support.h"

// The amounts of the cloud of 200 particles on the centre-split grid are summed per block and then by the tree sum over
// the blocks, for ranges of 1 block, of 3 blocks and of all blocks. Every cut gives the same bytes as ComputeAmounts
// over all the blocks, and the same block partials.

namespace fluidity::particles {
namespace {

constexpr grid::GridVersion kVersion{.value = 1};
constexpr std::size_t kMaxAddedPerTry = 512;

bool ComputeIsSameBits(double left, double right) {
  return std::bit_cast<std::uint64_t>(left) == std::bit_cast<std::uint64_t>(right);
}

bool ComputeIsSameAmounts(const ParticleAmounts& left, const ParticleAmounts& right) {
  return ComputeIsSameBits(left.mass, right.mass) && ComputeIsSameBits(left.rest_volume, right.rest_volume)
      && ComputeIsSameBits(left.current_volume, right.current_volume)
      && ComputeIsSameBits(left.momentum.x, right.momentum.x) && ComputeIsSameBits(left.momentum.y, right.momentum.y)
      && ComputeIsSameBits(left.momentum.z, right.momentum.z);
}

// The tree sum of the block partials of every amount, in block order.
ParticleAmounts ComputeSumOverBlocks(std::span<const ParticleAmounts> per_block) {
  const auto tree_sum = [per_block](auto amount_of) {
    return math::TreeSumOf(per_block.size(), [per_block, amount_of](std::size_t block) {
      return amount_of(per_block[block]);
    });
  };
  return {
      .mass = tree_sum([](const ParticleAmounts& amounts) {
        return amounts.mass;
      }),
      .rest_volume = tree_sum([](const ParticleAmounts& amounts) {
        return amounts.rest_volume;
      }),
      .current_volume = tree_sum([](const ParticleAmounts& amounts) {
        return amounts.current_volume;
      }),
      .momentum = {
          .x = tree_sum([](const ParticleAmounts& amounts) {
            return amounts.momentum.x;
          }),
          .y = tree_sum([](const ParticleAmounts& amounts) {
            return amounts.momentum.y;
          }),
          .z = tree_sum([](const ParticleAmounts& amounts) {
            return amounts.momentum.z;
          }),
      },
  };
}

// The block partials of the whole grid, got by calling ComputeAmountsPerBlock for each range of `range_length` blocks
// in turn (the last may be shorter).
std::vector<ParticleAmounts>
ComputePartialsInRanges(const Particles& particles, std::uint32_t block_count, std::uint32_t range_length) {
  std::vector<ParticleAmounts> per_block(block_count);
  for (std::uint32_t first_block = 0; first_block < block_count; first_block += range_length) {
    const std::uint32_t blocks_in_range = std::min(range_length, block_count - first_block);
    const std::expected<ParticleFields, ParticlesFailure> fields =
        BuildFieldsToRead(particles, 0, {.first_block = first_block, .block_count = blocks_in_range});
    EXPECT_TRUE(fields.has_value());
    if (!fields.has_value()) {
      return per_block;
    }
    const std::span<ParticleAmounts> range_partials = std::span(per_block).subspan(first_block, blocks_in_range);
    EXPECT_TRUE(ComputeAmountsPerBlock(*fields, range_partials).has_value());
  }
  return per_block;
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ComputeAmounts, AnyRangeCut_SameBytes) {
  const auto built = BuildCentreSplitGrid(kVersion, RunOn::kCpu);
  ASSERT_TRUE(built.has_value());
  const grid::StaggeredGrid& grid = built->grid;
  const std::vector<TestParticle> cloud = BuildCloud(grid.tables(RunOn::kCpu));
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
  const std::expected<ParticleFields, ParticlesFailure> all_fields = BuildFieldsToRead(particles, 0, all_blocks);
  ASSERT_TRUE(all_fields.has_value());
  ASSERT_EQ(all_fields->particle_count, kCloudParticleCount);
  const std::expected<ParticleAmounts, ParticlesFailure> whole = ComputeAmounts(*all_fields);
  ASSERT_TRUE(whole.has_value());
  EXPECT_GT(whole->mass, 0.0);
  EXPECT_NE(whole->momentum.x, 0.0);

  std::vector<ParticleAmounts> whole_partials(all_blocks.block_count);
  ASSERT_TRUE(ComputeAmountsPerBlock(*all_fields, whole_partials).has_value());
  EXPECT_TRUE(ComputeIsSameAmounts(ComputeSumOverBlocks(whole_partials), *whole));
  for (const std::uint32_t range_length : {std::uint32_t{1}, std::uint32_t{3}, all_blocks.block_count}) {
    const std::vector<ParticleAmounts> partials =
        ComputePartialsInRanges(particles, all_blocks.block_count, range_length);
    ASSERT_EQ(partials.size(), whole_partials.size());
    for (std::size_t block = 0; block < partials.size(); ++block) {
      EXPECT_TRUE(ComputeIsSameAmounts(partials[block], whole_partials[block]))
          << "range length " << range_length << " block " << block;
    }
    EXPECT_TRUE(ComputeIsSameAmounts(ComputeSumOverBlocks(partials), *whole)) << "range length " << range_length;
  }
}

}  // namespace
}  // namespace fluidity::particles
