// Needs a CUDA GPU: label gpu. Built in the CUDA container, run only on a machine with a GPU.

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <vector>

#include "fluidity/base/run_on.h"
#include "fluidity/base/testing/base_support.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/particles/particles.h"
#include "fluidity/particles/particles_error.h"
#include "fluidity/particles/particles_snapshot.h"
#include "fluidity/particles/particles_storage.h"
#include "fluidity/particles/testing/particles_support.h"
#include "fluidity/particles/testing/snapshot_support.h"

// The six materials, 50 particles each, are built on the CPU, read to a snapshot, rebuilt as GPU particles, and read
// back from the GPU: the two snapshots hold the same bytes. The slice writes and reads cross the processors once for
// each array of each material.

namespace fluidity::particles {
namespace {

constexpr grid::GridVersion kVersion{.value = 1};
constexpr std::size_t kParticlesEach = 50;
constexpr std::size_t kMaxAddedPerTry = 256;
constexpr std::uint8_t kWaitedPasses = 7;

// Writes a digest of the ids, masses and positions that came back from the GPU, one line for each material.
void WriteDigestsOf(const ParticlesSnapshot& snapshot) {
  for (std::size_t material_index = 0; material_index < snapshot.materials.size(); ++material_index) {
    const ParticlesSnapshot::Material& material = snapshot.materials[material_index];
    const std::string name = "Snapshot on the GPU, material " + std::to_string(material_index);
    WriteResultDigest(name + " ids", std::span<const std::uint64_t>(material.id));
    WriteResultDigest(name + " mass", std::span<const double>(material.mass));
    WriteResultDigest(name + " position", std::span<const Vec3>(material.position));
  }
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(BuildParticlesFromSnapshot, OnGpu_RoundTripSameBytes) {
  const auto grid = BuildCentreSplitGrid(kVersion, RunOn::kCpu);
  ASSERT_TRUE(grid.has_value());
  const std::array<MaterialParticlesSettings, 6> materials = BuildSixMaterials();
  std::expected<TestParticles, ParticlesFailure> cpu =
      BuildTestParticles(materials, kMaxAddedPerTry, kTestGridCellBlocks);
  ASSERT_TRUE(cpu.has_value());
  ASSERT_TRUE(ApplyAddOfEveryMaterial(cpu->particles, grid->grid, kParticlesEach).has_value());
  const std::vector<std::uint8_t> passes(kParticlesEach, kWaitedPasses);
  for (const std::size_t material_index : {std::size_t{0}, std::size_t{1}, std::size_t{4}}) {
    ASSERT_TRUE(ApplyMergeWaitPassesForTest(cpu->particles, material_index, passes).has_value());
  }
  const std::expected<ParticlesSnapshot, ParticlesFailure> from_cpu = ReadSnapshot(cpu->particles, SnapshotFields{});
  ASSERT_TRUE(from_cpu.has_value());

  const RestoredParticles gpu =
      BuildRestoredParticles(materials, kMaxAddedPerTry, kTestGridCellBlocks, RunOn::kGpu, *from_cpu, grid->grid);
  ASSERT_TRUE(gpu.particles.has_value());
  EXPECT_EQ(gpu.particles->run_on(), RunOn::kGpu);
  const std::expected<ParticlesSnapshot, ParticlesFailure> from_gpu = ReadSnapshot(*gpu.particles, SnapshotFields{});
  ASSERT_TRUE(from_gpu.has_value());
  EXPECT_EQ(FindFirstSnapshotDifference(*from_cpu, *from_gpu), "");
  WriteDigestsOf(*from_gpu);
}

}  // namespace
}  // namespace fluidity::particles
