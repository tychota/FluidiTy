// Needs a CUDA GPU: label gpu. Built in the CUDA container, run only on the owner's machine with a GPU.
//
// Runs ComputeCellsFromParticles on the GPU for the scenes of the stage (transfer/testing/transfer_scenes.h) and
// compares each result with the CPU's on the same scene. The stage promises the same bits on both processors unless a
// value is NaN (cells_from_particles.h): each cell is one thread's own products and sums in one order, both sides
// without contraction. So the test demands every value of every array equal to the bit (CheckSameBitsOrBothNaN), the
// kind of failure and the failing particle equal as field words, and the output left invalid (step_try 0) on a failure.
// The field words of every result go to WriteResultDigest, so a repeat run shows that the GPU wrote the same bytes
// twice. The results are also run twice on one scene, and in two ranges of cell blocks, and must come out as the same
// words.

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <expected>
#include <iostream>
#include <span>
#include <string>
#include <vector>

#include "fluidity/base/run_on.h"
#include "fluidity/base/run_on_call.h"
#include "fluidity/base/testing/base_support.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/transfer/cells_from_particles.h"
#include "fluidity/transfer/cells_from_particles_gpu.h"
#include "fluidity/transfer/testing/transfer_scenes.h"
#include "fluidity/transfer/transfer_error.h"

namespace fluidity::transfer {
namespace {

// Every place of a cell array, read to the CPU.
std::vector<double> ReadCellPlaces(const grid::CellValues<double>& values) {
  std::vector<double> everything(std::size_t{values.block_count()} * grid::kCellPlacesPerBlock);
  const std::expected<void, grid::GridFailure> read = grid::ReadValues(values, everything);
  EXPECT_TRUE(read.has_value());
  return everything;
}

// Checks every value of `found` against `expected`: the same bits, or both NaN. Reports the first place that fails.
void CheckSameValues(const std::string& label, const std::vector<double>& expected, const std::vector<double>& found) {
  ASSERT_EQ(expected.size(), found.size()) << label;
  bool is_reported = false;
  for (std::size_t place = 0; place < expected.size(); ++place) {
    const ::testing::AssertionResult same = CheckSameBitsOrBothNaN(expected[place], found[place]);
    if (!same && !is_reported) {
      ADD_FAILURE() << label << " place " << place << ": " << same.message();
      is_reported = true;
    }
  }
}

// Checks that the cells of the GPU scene equal those of the CPU scene, value by value.
void CheckSameCells(const std::string& label, const CellsFromParticlesScene& cpu, const CellsFromParticlesScene& gpu) {
  const CellsFromParticles& expected = cpu.scene.scene_arrays.cells_from_particles;
  const CellsFromParticles& found = gpu.scene.scene_arrays.cells_from_particles;
  EXPECT_EQ(found.step_try, expected.step_try) << label;
  EXPECT_EQ(found.grid_version.value, expected.grid_version.value) << label;
  EXPECT_EQ(found.material_set, expected.material_set) << label;
  CheckSameValues(label + ": mass", ReadCellPlaces(expected.mass), ReadCellPlaces(found.mass));
  CheckSameValues(label + ": rest_volume", ReadCellPlaces(expected.rest_volume), ReadCellPlaces(found.rest_volume));
  CheckSameValues(
      label + ": current_volume",
      ReadCellPlaces(expected.current_volume),
      ReadCellPlaces(found.current_volume)
  );
  const std::size_t volume_count =
      std::size_t{expected.mass.block_count()} * grid::kCellPlacesPerBlock * cpu.ingredient_count;
  std::vector<double> expected_volumes = ReadAll(expected.ingredient_volume);
  std::vector<double> found_volumes = ReadAll(found.ingredient_volume);
  ASSERT_GE(expected_volumes.size(), volume_count) << label;
  ASSERT_GE(found_volumes.size(), volume_count) << label;
  expected_volumes.resize(volume_count);
  found_volumes.resize(volume_count);
  CheckSameValues(label + ": ingredient_volume", expected_volumes, found_volumes);
}

// The words of the cells of the whole grid of `scene`.
std::vector<std::uint64_t> ReadOutputWords(const CellsFromParticlesScene& scene) {
  return ToFieldWords(
      scene.scene.grid_on_cpu(),
      scene.scene.grid_on_cpu().all_blocks(),
      scene.scene.scene_arrays.cells_from_particles
  );
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ComputeCellsFromParticles, OnGpu_EqualsCpuBitForBit) {
  const std::vector<ParticlesToGridCase> cases = BuildCellsFromParticlesCases();
  ASSERT_GE(cases.size(), 7U);
  for (const ParticlesToGridCase& scene_case : cases) {
    auto cpu_scene = BuildCellsFromParticlesScene(RunOn::kCpu, scene_case);
    auto gpu_scene = BuildCellsFromParticlesScene(RunOn::kGpu, scene_case);
    ASSERT_TRUE(cpu_scene.has_value()) << scene_case.name;
    ASSERT_TRUE(gpu_scene.has_value()) << scene_case.name;
    const auto cpu_result = ApplyCellsFromParticlesToScene(*cpu_scene, cpu_scene->scene.grid_on_cpu().all_blocks());
    const auto gpu_result = ApplyCellsFromParticlesToScene(*gpu_scene, gpu_scene->scene.test_grid->grid.all_blocks());
    ASSERT_EQ(cpu_result.has_value(), gpu_result.has_value()) << scene_case.name;
    if (!cpu_result.has_value()) {
      EXPECT_EQ(ToFieldWords(gpu_result.error()), ToFieldWords(cpu_result.error())) << scene_case.name;
      EXPECT_EQ(gpu_scene->scene.scene_arrays.cells_from_particles.step_try, 0U) << scene_case.name;
      WriteResultDigest(
          "ComputeCellsFromParticles on the GPU, " + scene_case.name + " failure",
          std::span<const std::uint64_t>(ToFieldWords(gpu_result.error()))
      );
      continue;
    }
    CheckSameCells(scene_case.name, *cpu_scene, *gpu_scene);
    const std::vector<std::uint64_t> gpu_words = ReadOutputWords(*gpu_scene);
    if (gpu_words != ReadOutputWords(*cpu_scene)) {
      WriteResultNote(
          "ComputeCellsFromParticles on the GPU, " + scene_case.name + ": the fields differ from the CPU's in bits"
      );
    }
    WriteResultDigest(
        "ComputeCellsFromParticles on the GPU, " + scene_case.name + " fields",
        std::span<const std::uint64_t>(gpu_words)
    );
  }
}

TEST(ComputeCellsFromParticles, OnGpuRunTwice_SameFields) {
  const std::vector<ParticlesToGridCase> cases = BuildCellsFromParticlesCases();
  auto scene = BuildCellsFromParticlesScene(RunOn::kGpu, cases[1]);
  ASSERT_TRUE(scene.has_value());
  const grid::CellBlockRange all_blocks = scene->scene.test_grid->grid.all_blocks();
  // Every output place holds 1e300 before each call, so a cell left unwritten or added to gives other words.
  WriteLargeValuesToCells(*scene);
  ASSERT_TRUE(ApplyCellsFromParticlesToScene(*scene, all_blocks).has_value());
  const std::vector<std::uint64_t> first_words = ReadOutputWords(*scene);
  WriteLargeValuesToCells(*scene);
  ASSERT_TRUE(ApplyCellsFromParticlesToScene(*scene, all_blocks).has_value());
  EXPECT_GT(first_words.size(), 1000U);
  EXPECT_EQ(first_words, ReadOutputWords(*scene));
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ComputeCellsFromParticles, OnGpuSplitIntoTwoRanges_SameFields) {
  const std::vector<ParticlesToGridCase> cases = BuildCellsFromParticlesCases();
  for (const std::size_t case_index : {std::size_t{1}, std::size_t{4}}) {
    const ParticlesToGridCase& scene_case = cases[case_index];
    auto whole_scene = BuildCellsFromParticlesScene(RunOn::kGpu, scene_case);
    auto split_scene = BuildCellsFromParticlesScene(RunOn::kGpu, scene_case);
    ASSERT_TRUE(whole_scene.has_value()) << scene_case.name;
    ASSERT_TRUE(split_scene.has_value()) << scene_case.name;
    const grid::CellBlockRange all_blocks = whole_scene->scene.test_grid->grid.all_blocks();
    const std::uint32_t half = all_blocks.block_count / 2;
    ASSERT_TRUE(ApplyCellsFromParticlesToScene(*whole_scene, all_blocks).has_value()) << scene_case.name;
    ASSERT_TRUE(ApplyCellsFromParticlesToScene(*split_scene, {.first_block = 0, .block_count = half}).has_value())
        << scene_case.name;
    ASSERT_TRUE(
        ApplyCellsFromParticlesToScene(
            *split_scene,
            {.first_block = half, .block_count = all_blocks.block_count - half}
        )
            .has_value()
    ) << scene_case.name;
    EXPECT_EQ(ReadOutputWords(*split_scene), ReadOutputWords(*whole_scene)) << scene_case.name;
  }
}

TEST(ComputeCellsFromParticles, OnGpuNonFiniteVelocity_ReportsTheCpuFailure) {
  const std::vector<ParticlesToGridCase> cases = BuildCellsFromParticlesCases();
  const ParticlesToGridCase& scene_case = cases.back();
  ASSERT_EQ(scene_case.name, "NonFiniteVelocityLowestIdIsFive");
  auto cpu_scene = BuildCellsFromParticlesScene(RunOn::kCpu, scene_case);
  auto gpu_scene = BuildCellsFromParticlesScene(RunOn::kGpu, scene_case);
  ASSERT_TRUE(cpu_scene.has_value());
  ASSERT_TRUE(gpu_scene.has_value());
  const auto cpu_result = ApplyCellsFromParticlesToScene(*cpu_scene, cpu_scene->scene.grid_on_cpu().all_blocks());
  const auto gpu_result = ApplyCellsFromParticlesToScene(*gpu_scene, gpu_scene->scene.test_grid->grid.all_blocks());
  ASSERT_FALSE(cpu_result.has_value());
  ASSERT_FALSE(gpu_result.has_value());
  EXPECT_EQ(cpu_result.error().error, TransferError::kBadInput);
  EXPECT_EQ(cpu_result.error().particle_id, 5U);
  EXPECT_EQ(gpu_result.error().error, TransferError::kBadInput);
  EXPECT_EQ(gpu_result.error().particle_id, 5U);
  EXPECT_EQ(ToFieldWords(gpu_result.error()), ToFieldWords(cpu_result.error()));
  EXPECT_EQ(gpu_scene->scene.scene_arrays.cells_from_particles.step_try, 0U);
}

TEST(ComputeCellsFromParticles, StackOfTheGpuFunctions_IsWrittenToTheNotes) {
  std::uint64_t largest_bytes = 0;
  ASSERT_EQ(ReadCellsFromParticlesStackOnGpu(&largest_bytes), RunOnCallStatus::kDone);
  std::cout << "ComputeCellsFromParticles: the GPU function that keeps the most local memory keeps " << largest_bytes
            << " bytes per thread\n";
  WriteResultNote(
      "ComputeCellsFromParticles on the GPU: the most local memory per thread of its GPU functions is "
      + std::to_string(largest_bytes) + " bytes; the driver's default stack is 1024"
  );
  EXPECT_LE(largest_bytes, kCellsFromParticlesStackBytes);
}

}  // namespace
}  // namespace fluidity::transfer
