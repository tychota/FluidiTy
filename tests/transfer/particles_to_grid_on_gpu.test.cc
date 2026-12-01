// Needs a CUDA GPU: label gpu. Built in the CUDA container, run only on the owner's machine with a GPU.
//
// Runs ParticlesToGrid on the GPU for the scenes of the stage (transfer/testing/transfer_scenes.h) and compares each
// result with the CPU's on the same scene, within the GPU bounds of design 04, section 7: the sums of a face within
// 1e-13 of the largest value of the array, the velocity within 1e-12 U + 1e-12 |value|, and the kinds, the sides, the
// counts and the failure exactly (as field words). Since both processors run the same formulas in the same order with
// contraction off, the expected difference is zero: a difference that is not zero is written to the notes file, so the
// hardware run shows it, and only a difference past the bounds fails. The results are also run twice, with the
// particles stored in another order, and in two ranges of cell blocks, and must come out as the same field words. The
// field words of every result go to WriteResultDigest, so a repeat run shows that the GPU wrote the same bytes twice.
//
// The scene of the internal force runs here too: its force matrices are GPU buffers built with WriteBuffer, and the
// stage takes the CPU list of their pointers, which the GPU half copies to the GPU. The sums of the force are compared
// like the other sums.
//
// Deviation from design 04, section 7: the bound of the sums is scaled by the largest absolute value of the whole
// array, not by each face's own largest term M, which the test cannot see. This is looser than the design for a small
// face in the scene of wide-range velocities (values of 1e16 give a floor near 1e3) and stricter where the terms of a
// face cancel. Since the expected difference is zero, and any bit difference is written to the notes file, the looser
// floor hides nothing.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <iostream>
#include <map>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "fluidity/base/run_on.h"
#include "fluidity/base/run_on_call.h"
#include "fluidity/base/testing/base_support.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/particles/testing/particles_support.h"
#include "fluidity/transfer/face_value_types.h"
#include "fluidity/transfer/grid_from_particles.h"
#include "fluidity/transfer/particles_to_grid.h"
#include "fluidity/transfer/particles_to_grid_gpu.h"
#include "fluidity/transfer/testing/transfer_scenes.h"
#include "fluidity/transfer/transfer_error.h"

namespace fluidity::transfer {
namespace {

// Every place of a face array, read to the CPU.
template <typename Value>
std::vector<Value> ReadFaces(const grid::FaceValues<Value>& values) {
  std::vector<Value> everything(std::size_t{values.block_count()} * grid::kFacePlacesPerBlock);
  const std::expected<void, grid::GridFailure> read = grid::ReadValues(values, everything);
  EXPECT_TRUE(read.has_value());
  return everything;
}

// The largest absolute value of `values`.
double FindLargestAbsolute(const std::vector<double>& values) {
  double largest = 0.0;
  for (const double value : values) {
    largest = std::max(largest, std::abs(value));
  }
  return largest;
}

// Checks every place of `found` against `expected`: |difference| at most `floor_scale` times the largest absolute value
// of `expected` plus `relative` times the value. Reports the first place that fails, and writes the largest difference
// to the notes file when it is not 0.
void CheckArrayWithinBounds(
    const std::string& label,
    const std::vector<double>& expected,
    const std::vector<double>& found,
    Tolerance bounds_per_scale
) {
  ASSERT_EQ(expected.size(), found.size()) << label;
  const double scale = FindLargestAbsolute(expected);
  const Tolerance tolerance = {
      .absolute_floor = bounds_per_scale.absolute_floor * scale,
      .relative_term = bounds_per_scale.relative_term,
  };
  double largest_difference = 0.0;
  bool is_reported = false;
  for (std::size_t place = 0; place < expected.size(); ++place) {
    largest_difference = std::max(largest_difference, std::abs(expected[place] - found[place]));
    const ::testing::AssertionResult within = CheckWithinTolerance(expected[place], found[place], tolerance);
    if (!within && !is_reported) {
      ADD_FAILURE() << label << " place " << place << ": " << within.message();
      is_reported = true;
    }
  }
  if (largest_difference != 0.0) {
    WriteResultNote(
        "ParticlesToGrid on the GPU, " + label + ": largest difference " + std::to_string(largest_difference)
    );
  }
}

// The sides at every place of `values`, as field words.
std::vector<std::uint64_t> ToSideWords(const grid::FaceValues<SidesAtFace>& values) {
  std::vector<std::uint64_t> words;
  for (const SidesAtFace& sides : ReadFaces(values)) {
    const std::vector<std::uint64_t> place_words = ToFieldWords(sides);
    words.insert(words.end(), place_words.begin(), place_words.end());
  }
  return words;
}

// Checks that the faces of the GPU scene equal those of the CPU scene within the bounds above.
void CheckSameFaces(const std::string& label, const ParticlesToGridScene& cpu, const ParticlesToGridScene& gpu) {
  const GridFromParticles& expected = cpu.scene_arrays.grid_from_particles;
  const GridFromParticles& found = gpu.scene_arrays.grid_from_particles;
  EXPECT_EQ(found.step_try, expected.step_try) << label;
  EXPECT_EQ(found.grid_version.value, expected.grid_version.value) << label;
  EXPECT_TRUE(ReadFaces(found.value_kind) == ReadFaces(expected.value_kind)) << label << ": value_kind";
  EXPECT_EQ(ToSideWords(found.sides_reaching), ToSideWords(expected.sides_reaching)) << label << ": sides_reaching";
  const Tolerance sum_bounds = {.absolute_floor = 1e-13, .relative_term = 0.0};
  CheckArrayWithinBounds(label + ": mass", ReadFaces(expected.mass), ReadFaces(found.mass), sum_bounds);
  CheckArrayWithinBounds(label + ": momentum", ReadFaces(expected.momentum), ReadFaces(found.momentum), sum_bounds);
  CheckArrayWithinBounds(label + ": force", ReadFaces(expected.force), ReadFaces(found.force), sum_bounds);
  CheckArrayWithinBounds(
      label + ": weight_sum",
      ReadFaces(expected.weight_sum),
      ReadFaces(found.weight_sum),
      sum_bounds
  );
  const Tolerance velocity_bounds = {.absolute_floor = 1e-12, .relative_term = 1e-12};
  CheckArrayWithinBounds(
      label + ": velocity",
      ReadFaces(expected.velocity),
      ReadFaces(found.velocity),
      velocity_bounds
  );
}

// The words of the faces of the whole grid of `scene`.
std::vector<std::uint64_t> ReadOutputWords(const ParticlesToGridScene& scene) {
  return ToFieldWords(scene.grid_on_cpu(), scene.grid_on_cpu().all_blocks(), scene.scene_arrays.grid_from_particles);
}

// Finds the case with `name` among `cases`.
const ParticlesToGridCase* FindCase(const std::vector<ParticlesToGridCase>& cases, const std::string& name) {
  const auto found = std::ranges::find_if(cases, [&name](const ParticlesToGridCase& scene_case) {
    return scene_case.name == name;
  });
  return found == cases.end() ? nullptr : &*found;
}

// The specs in another storage order: the cells in a seeded shuffle (a Fisher-Yates draw from SplitMix64), the
// particles of one cell in their old order. A cell is the 0.1 m cell of the uniform grid that holds the position.
std::vector<ParticleSpec> BuildShuffledSpecs(const std::vector<ParticleSpec>& specs) {
  std::map<std::array<int, 3>, std::vector<std::size_t>> specs_of_cell;
  for (std::size_t index = 0; index < specs.size(); ++index) {
    const Vec3 position = specs[index].position;
    const std::array<int, 3> cell = {
        static_cast<int>(std::floor(position.x / 0.1)),
        static_cast<int>(std::floor(position.y / 0.1)),
        static_cast<int>(std::floor(position.z / 0.1)),
    };
    specs_of_cell[cell].push_back(index);
  }
  std::vector<const std::vector<std::size_t>*> cells;
  cells.reserve(specs_of_cell.size());
  for (const auto& entry : specs_of_cell) {
    cells.push_back(&entry.second);
  }
  particles::SplitMix64 generator{.state = particles::kTestSeed + 11};
  for (std::size_t last = cells.size() - 1; last > 0; --last) {
    const auto chosen =
        static_cast<std::size_t>(particles::ComputeNextUnitDouble(generator) * static_cast<double>(last + 1));
    std::swap(cells[last], cells[std::min(chosen, last)]);
  }
  std::vector<ParticleSpec> shuffled;
  for (const std::vector<std::size_t>* cell : cells) {
    for (const std::size_t index : *cell) {
      shuffled.push_back(specs[index]);
    }
  }
  return shuffled;
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ParticlesToGrid, EverySceneOnGpu_MatchesCpu) {
  const std::vector<ParticlesToGridCase> cases = BuildParticlesToGridCases();
  ASSERT_GE(cases.size(), 9U);
  for (const ParticlesToGridCase& scene_case : cases) {
    auto cpu_scene = BuildParticlesToGridScene(RunOn::kCpu, scene_case);
    auto gpu_scene = BuildParticlesToGridScene(RunOn::kGpu, scene_case);
    ASSERT_TRUE(cpu_scene.has_value()) << scene_case.name;
    ASSERT_TRUE(gpu_scene.has_value()) << scene_case.name;
    const auto cpu_result = ApplyParticlesToGridToScene(*cpu_scene, cpu_scene->grid_on_cpu().all_blocks());
    const auto gpu_result = ApplyParticlesToGridToScene(*gpu_scene, gpu_scene->test_grid->grid.all_blocks());
    ASSERT_EQ(cpu_result.has_value(), gpu_result.has_value()) << scene_case.name;
    if (!cpu_result.has_value()) {
      EXPECT_EQ(ToFieldWords(gpu_result.error()), ToFieldWords(cpu_result.error())) << scene_case.name;
      EXPECT_EQ(gpu_scene->scene_arrays.grid_from_particles.step_try, 0U) << scene_case.name;
      WriteResultDigest(
          "ParticlesToGrid on the GPU, " + scene_case.name + " failure",
          std::span<const std::uint64_t>(ToFieldWords(gpu_result.error()))
      );
      continue;
    }
    EXPECT_EQ(ToFieldWords(*gpu_result), ToFieldWords(*cpu_result)) << scene_case.name;
    CheckSameFaces(scene_case.name, *cpu_scene, *gpu_scene);
    const std::vector<std::uint64_t> gpu_words = ReadOutputWords(*gpu_scene);
    if (gpu_words != ReadOutputWords(*cpu_scene)) {
      WriteResultNote("ParticlesToGrid on the GPU, " + scene_case.name + ": the fields differ from the CPU's in bits");
    }
    WriteResultDigest(
        "ParticlesToGrid on the GPU, " + scene_case.name + " fields",
        std::span<const std::uint64_t>(gpu_words)
    );
  }
}

TEST(ParticlesToGrid, OnGpuRunTwice_SameFields) {
  const std::vector<ParticlesToGridCase> cases = BuildParticlesToGridCases();
  const ParticlesToGridCase* const scene_case = FindCase(cases, "TwoCountedMaterialsOfWideRangeVelocities");
  ASSERT_NE(scene_case, nullptr);
  auto scene = BuildParticlesToGridScene(RunOn::kGpu, *scene_case);
  ASSERT_TRUE(scene.has_value());
  const auto first_result = ApplyParticlesToGridToScene(*scene, scene->test_grid->grid.all_blocks());
  ASSERT_TRUE(first_result.has_value());
  const std::vector<std::uint64_t> first_words = ReadOutputWords(*scene);
  const auto second_result = ApplyParticlesToGridToScene(*scene, scene->test_grid->grid.all_blocks());
  ASSERT_TRUE(second_result.has_value());
  EXPECT_EQ(ToFieldWords(*first_result), ToFieldWords(*second_result));
  EXPECT_GT(first_words.size(), 1000U);
  EXPECT_EQ(first_words, ReadOutputWords(*scene));
}

TEST(ParticlesToGrid, OnGpuStorageOrderChanged_SameFields) {
  const std::vector<ParticlesToGridCase> cases = BuildParticlesToGridCases();
  const ParticlesToGridCase* const original_case = FindCase(cases, "TwoCountedMaterialsOfWideRangeVelocities");
  ASSERT_NE(original_case, nullptr);
  ParticlesToGridCase shuffled_case = *original_case;
  shuffled_case.specs = BuildShuffledSpecs(original_case->specs);
  ASSERT_EQ(shuffled_case.specs.size(), original_case->specs.size());
  auto original_scene = BuildParticlesToGridScene(RunOn::kGpu, *original_case);
  auto shuffled_scene = BuildParticlesToGridScene(RunOn::kGpu, shuffled_case);
  ASSERT_TRUE(original_scene.has_value());
  ASSERT_TRUE(shuffled_scene.has_value());
  const auto original_result =
      ApplyParticlesToGridToScene(*original_scene, original_scene->test_grid->grid.all_blocks());
  const auto shuffled_result =
      ApplyParticlesToGridToScene(*shuffled_scene, shuffled_scene->test_grid->grid.all_blocks());
  ASSERT_TRUE(original_result.has_value());
  ASSERT_TRUE(shuffled_result.has_value());
  EXPECT_EQ(ToFieldWords(*original_result), ToFieldWords(*shuffled_result));
  const std::vector<std::uint64_t> original_words = ReadOutputWords(*original_scene);
  EXPECT_GT(original_words.size(), 1000U);
  EXPECT_EQ(original_words, ReadOutputWords(*shuffled_scene));
}

// Runs `scene_case` on the GPU in one call and in two calls over the halves of its blocks, and checks that the counts
// add up and the fields are the same words.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
void CheckSplitIntoTwoRanges(const ParticlesToGridCase& scene_case) {
  auto whole_scene = BuildParticlesToGridScene(RunOn::kGpu, scene_case);
  auto split_scene = BuildParticlesToGridScene(RunOn::kGpu, scene_case);
  ASSERT_TRUE(whole_scene.has_value()) << scene_case.name;
  ASSERT_TRUE(split_scene.has_value()) << scene_case.name;
  const grid::CellBlockRange all_blocks = whole_scene->test_grid->grid.all_blocks();
  const std::uint32_t half = all_blocks.block_count / 2;
  const auto whole_result = ApplyParticlesToGridToScene(*whole_scene, all_blocks);
  const auto first_half = ApplyParticlesToGridToScene(*split_scene, {.first_block = 0, .block_count = half});
  const auto second_half =
      ApplyParticlesToGridToScene(*split_scene, {.first_block = half, .block_count = all_blocks.block_count - half});
  ASSERT_TRUE(whole_result.has_value()) << scene_case.name;
  ASSERT_TRUE(first_half.has_value()) << scene_case.name;
  ASSERT_TRUE(second_half.has_value()) << scene_case.name;
  EXPECT_EQ(
      first_half->face_count_from_particles + second_half->face_count_from_particles,
      whole_result->face_count_from_particles
  ) << scene_case.name;
  EXPECT_EQ(
      first_half->face_count_too_few_particles + second_half->face_count_too_few_particles,
      whole_result->face_count_too_few_particles
  ) << scene_case.name;
  EXPECT_EQ(ReadOutputWords(*split_scene), ReadOutputWords(*whole_scene)) << scene_case.name;
}

TEST(ParticlesToGrid, OnGpuSplitIntoTwoRanges_SameFields) {
  const std::vector<ParticlesToGridCase> cases = BuildParticlesToGridCases();
  const ParticlesToGridCase* const size_step_case = FindCase(cases, "SizeStepCloudWithPlate");
  const ParticlesToGridCase* const two_materials_case = FindCase(cases, "TwoCountedMaterialsOfWideRangeVelocities");
  ASSERT_NE(size_step_case, nullptr);
  ASSERT_NE(two_materials_case, nullptr);
  CheckSplitIntoTwoRanges(*size_step_case);
  CheckSplitIntoTwoRanges(*two_materials_case);
}

TEST(ParticlesToGrid, OnGpuNonFiniteVelocity_ReportsTheCpuFailure) {
  const std::vector<ParticlesToGridCase> cases = BuildParticlesToGridCases();
  const ParticlesToGridCase* const scene_case = FindCase(cases, "NonFiniteVelocityLowestIdIsFive");
  ASSERT_NE(scene_case, nullptr);
  auto cpu_scene = BuildParticlesToGridScene(RunOn::kCpu, *scene_case);
  auto gpu_scene = BuildParticlesToGridScene(RunOn::kGpu, *scene_case);
  ASSERT_TRUE(cpu_scene.has_value());
  ASSERT_TRUE(gpu_scene.has_value());
  const auto cpu_result = ApplyParticlesToGridToScene(*cpu_scene, cpu_scene->grid_on_cpu().all_blocks());
  const auto gpu_result = ApplyParticlesToGridToScene(*gpu_scene, gpu_scene->test_grid->grid.all_blocks());
  ASSERT_FALSE(cpu_result.has_value());
  ASSERT_FALSE(gpu_result.has_value());
  EXPECT_EQ(cpu_result.error().error, TransferError::kBadInput);
  EXPECT_EQ(cpu_result.error().particle_id, 5U);
  EXPECT_EQ(gpu_result.error().error, TransferError::kBadInput);
  EXPECT_EQ(gpu_result.error().particle_id, 5U);
  EXPECT_EQ(ToFieldWords(gpu_result.error()), ToFieldWords(cpu_result.error()));
  EXPECT_EQ(gpu_scene->scene_arrays.grid_from_particles.step_try, 0U);
}

TEST(ParticlesToGrid, StackOfTheGpuFunctions_IsWrittenToTheNotes) {
  std::uint64_t largest_bytes = 0;
  ASSERT_EQ(ReadParticlesToGridStackOnGpu(&largest_bytes), RunOnCallStatus::kDone);
  std::cout << "ParticlesToGrid: the GPU function that keeps the most local memory keeps " << largest_bytes
            << " bytes per thread\n";
  WriteResultNote(
      "ParticlesToGrid on the GPU: the most local memory per thread of its GPU functions is "
      + std::to_string(largest_bytes) + " bytes; the driver's default stack is 1024"
  );
  EXPECT_GT(largest_bytes, 0U);
  EXPECT_LE(largest_bytes, kParticlesToGridStackBytes);
}

}  // namespace
}  // namespace fluidity::transfer
