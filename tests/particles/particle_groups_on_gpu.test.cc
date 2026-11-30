// Needs a CUDA GPU: label gpu. Built in the CUDA container, run only on a machine with a GPU.
//
// The six particles of the grid of three blocks are the whole try, in CPU memory. A loaded try on the GPU is built over
// the grid piece of the middle block with its border, a piece on the GPU, so that WriteParticleGroups reads the piece
// map back with one counted copy of 12 bytes. The loaded groups, read back, are the hand lists; every loaded position
// changes; and reading the range back changes the one particle of the middle block in the whole try. The values read
// back go to WriteResultDigest.

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/memory_count.h"
#include "fluidity/base/run_memory.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/testing/base_support.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_piece.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_piece_support.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/particles/add_particles.h"
#include "fluidity/particles/group_particles_by_block.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particle_groups.h"
#include "fluidity/particles/particle_memory_estimate.h"
#include "fluidity/particles/particles.h"
#include "fluidity/particles/particles_error.h"
#include "fluidity/particles/particles_storage.h"
#include "fluidity/particles/particles_try.h"
#include "fluidity/particles/testing/particles_support.h"

namespace fluidity::particles {
namespace {

constexpr grid::GridVersion kVersion{.value = 1};
constexpr std::size_t kMaxAddedPerTry = 20;
constexpr std::size_t kMaxParticleCount = 100;
constexpr std::uint32_t kMaxCellBlocks = 64;
constexpr std::uint32_t kThreeBlocks = 3;
constexpr double kCommitTime = 0.25;  // s.
constexpr Vec3 kMove{.x = 0.125, .y = 0, .z = 0};  // m, exact in binary.
constexpr grid::CellBlockRange kMiddleBlock{.first_block = 1, .block_count = 1};

std::array<MaterialParticlesSettings, 1> BuildLiquid() {
  return {{{.material_id = 1, .max_particle_count = kMaxParticleCount}}};
}

// Builds the liquid on the GPU in a run memory of exactly the estimate's bytes. The memory comes first so it outlives
// the particles.
struct GpuParticles {
  RunMemory run_memory;
  Particles particles;
};

std::expected<GpuParticles, ParticlesFailure> BuildGpuParticles() {
  const std::array<MaterialParticlesSettings, 1> materials = BuildLiquid();
  const ParticlesSettings settings = {
      .materials = materials,
      .max_added_per_try = kMaxAddedPerTry,
      .max_cell_blocks = kMaxCellBlocks,
      .run_on = RunOn::kGpu,
  };
  const std::vector<MemoryEstimateEntry> estimate = BuildParticlesMemoryEstimate(settings);
  const MemoryCounts no_counts;
  const std::size_t bytes = ComputeRunMemoryBytes(estimate, no_counts, MemoryWhere::kRunOn);
  std::expected<RunMemory, BufferError> run_memory = BuildRunMemory(RunOn::kGpu, bytes);
  if (!run_memory.has_value()) {
    return std::unexpected(ParticlesFailure{.error = ParticlesError::kOutOfMemory});
  }
  std::expected<Particles, ParticlesFailure> particles = BuildParticles(settings, *run_memory);
  if (!particles.has_value()) {
    return std::unexpected(particles.error());
  }
  return GpuParticles{.run_memory = std::move(*run_memory), .particles = std::move(*particles)};
}

// Groups the six on three blocks of the CPU grid and commits them. The velocity of particle i along x is i + 1.
bool ApplyCommitOfSixOnThreeBlocks(Particles& particles, const grid::StaggeredGrid& cpu_grid) {
  const std::vector<TestParticle> six = BuildSixOnThreeBlocks();
  NewParticlesArrays arrays = BuildNewParticlesArrays(six);
  for (std::size_t particle = 0; particle < six.size(); ++particle) {
    arrays.velocity[particle] = {.x = static_cast<double>(particle + 1), .y = 0, .z = 0};
  }
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(particles);
  if (!particles_try.has_value()
      || !AddParticles(*particles_try, 0, arrays.ToNewParticles(), AddReason::kFromSource).has_value()
      || !GroupParticlesByBlock(*particles_try, cpu_grid).has_value()) {
    return false;
  }
  return CommitTry(particles, std::move(*particles_try), kCommitTime).has_value();
}

// Reads `count` values of an array of the loaded try, which is on the GPU, from index `first`.
template <BufferValue Value>
std::vector<Value> ReadValues(const Buffer<Value>& buffer, std::size_t first, std::size_t count) {
  std::vector<Value> values(count);
  const std::expected<void, BufferError> read = ReadBuffer(buffer, first, std::span<Value>(values));
  EXPECT_TRUE(read.has_value());
  return values;
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(WriteParticleGroups, OnGpuPiece_RoundTripsWithOnePieceMapCopy) {
  std::expected<grid::TestGrid, grid::GridFailure> cpu_grid = BuildThreeBlockGrid(kVersion, RunOn::kCpu);
  ASSERT_TRUE(cpu_grid.has_value());
  const std::array<MaterialParticlesSettings, 1> materials = BuildLiquid();
  std::expected<TestParticles, ParticlesFailure> whole = BuildTestParticles(materials, kMaxAddedPerTry, kMaxCellBlocks);
  std::expected<GpuParticles, ParticlesFailure> loaded = BuildGpuParticles();
  ASSERT_TRUE(whole.has_value());
  ASSERT_TRUE(loaded.has_value());
  ASSERT_TRUE(ApplyCommitOfSixOnThreeBlocks(whole->particles, cpu_grid->grid));
  // The piece of the GPU: the middle block with the border {0, 2}, built on the GPU from a border list that was written
  // there. The memory the piece lives in is declared first, so that it outlives the piece.
  std::expected<grid::TestGrid, grid::GridFailure> gpu_grid = BuildThreeBlockGrid(kVersion, RunOn::kGpu);
  std::optional<grid::PieceBuffersRoom> room = grid::BuildPieceBuffersRoom(RunOn::kGpu, kThreeBlocks);
  std::expected<Buffer<grid::CellBlockIndex>, BufferError> border = BuildBuffer<grid::CellBlockIndex>(RunOn::kGpu, 2);
  ASSERT_TRUE(gpu_grid.has_value());
  ASSERT_TRUE(room.has_value());
  ASSERT_TRUE(border.has_value());
  const std::array<grid::CellBlockIndex, 2> border_blocks = {
      grid::CellBlockIndex{.value = 0},
      grid::CellBlockIndex{.value = 2},
  };
  ASSERT_TRUE(WriteBuffer(std::span<const grid::CellBlockIndex>(border_blocks), *border).has_value());
  const std::expected<grid::GridPiece, grid::GridFailure> gpu_piece =
      grid::BuildGridPiece(gpu_grid->grid, kMiddleBlock, *border, 2, room->buffers);
  ASSERT_TRUE(gpu_piece.has_value());
  ASSERT_EQ(gpu_piece->grid().run_on(), RunOn::kGpu);
  std::expected<ParticlesTry, ParticlesFailure> whole_try = BuildTry(whole->particles);
  std::expected<ParticlesTry, ParticlesFailure> loaded_try = BuildTry(loaded->particles);
  ASSERT_TRUE(whole_try.has_value());
  ASSERT_TRUE(loaded_try.has_value());

  const std::expected<WriteParticleGroupsResult, ParticlesFailure> written =
      WriteParticleGroups(*loaded_try, *gpu_piece, *whole_try);

  ASSERT_TRUE(written.has_value());
  EXPECT_EQ(written->copy_count, 1U);
  EXPECT_EQ(written->bytes_copied, 4U * kThreeBlocks);
  const MaterialStorage& loaded_arrays = ToStorage(loaded->particles).arrays[0];
  const std::vector<std::uint64_t> loaded_ids = ReadValues(loaded_arrays.id.for_try, 0, kSixOnThreeBlocksCount);
  const std::vector<std::uint64_t> loaded_group_begin = ReadValues(loaded_arrays.group_begin.for_try, 0, 4);
  const SixOnThreeBlocksGrouping hand = BuildSixOnThreeBlocksGrouping();
  for (std::size_t particle = 0; particle < kSixOnThreeBlocksCount; ++particle) {
    EXPECT_EQ(loaded_ids[particle], hand.grouped_ids[particle]) << "id " << particle;
  }
  for (std::size_t block = 0; block < hand.group_begin.size(); ++block) {
    EXPECT_EQ(loaded_group_begin[block], hand.group_begin[block]) << "group_begin " << block;
  }
  const std::vector<std::uint32_t> loaded_cell_begin =
      ReadValues(loaded_arrays.cell_begin.for_try, 0, hand.cell_begin.size());
  for (std::size_t place = 0; place < hand.cell_begin.size(); ++place) {
    EXPECT_EQ(loaded_cell_begin[place], hand.cell_begin[place]) << "cell_begin " << place;
  }

  // Every loaded position changes on the GPU; the range read back changes the one particle of the middle block.
  Buffer<Vec3>& loaded_position = ToStorage(loaded->particles).arrays[0].position.for_try;
  std::vector<Vec3> positions = ReadValues(loaded_position, 0, kSixOnThreeBlocksCount);
  const std::vector<Vec3> positions_before = positions;
  for (Vec3& position : positions) {
    position = position + kMove;
  }
  ASSERT_TRUE(WriteBuffer(std::span<const Vec3>(positions), loaded_position, 0).has_value());
  ASSERT_TRUE(
      ReadParticleGroups(*loaded_try, gpu_piece->range_in_whole_grid(), ToFieldList({Field::kPosition}), *whole_try)
          .has_value()
  );
  const std::expected<ParticleFields, ParticlesFailure> after =
      BuildFieldsToRead(*whole_try, 0, {.first_block = 0, .block_count = kThreeBlocks});
  ASSERT_TRUE(after.has_value());
  std::vector<double> result_positions;
  for (std::size_t particle = 0; particle < kSixOnThreeBlocksCount; ++particle) {
    const bool is_in_range = after->id[particle] == 1;
    const Vec3 expected = is_in_range ? positions[particle] : positions_before[particle];
    EXPECT_EQ(after->position[particle].x, expected.x) << "particle " << particle;
    EXPECT_EQ(after->position[particle].y, expected.y) << "particle " << particle;
    EXPECT_EQ(after->position[particle].z, expected.z) << "particle " << particle;
    result_positions.push_back(after->position[particle].x);
  }
  WriteResultDigest("WriteParticleGroups on a GPU piece, loaded ids", std::span<const std::uint64_t>(loaded_ids));
  WriteResultDigest(
      "WriteParticleGroups on a GPU piece, whole x positions after the round trip",
      std::span<const double>(result_positions)
  );
  const std::array<std::uint64_t, 2> copies = {written->copy_count, written->bytes_copied};
  WriteResultDigest("WriteParticleGroups on a GPU piece, piece map copy", std::span<const std::uint64_t>(copies));
}

}  // namespace
}  // namespace fluidity::particles
