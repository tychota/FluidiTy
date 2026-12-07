// Needs a CUDA GPU: label gpu. Built in the CUDA container, run only on the owner's machine with a GPU.
//
// Runs ComputeCarriedPressure on the GPU for the scenes of pressure/testing/carried_pressure_scenes.h and compares each
// result with the CPU's on the same scene, within 1e-12 scale + 1e-300, scale the largest |cpu pressure| of the scene
// (design 6: geometry and equations 1e-12 scale). The GPU runs the same step as the CPU with contraction off, and the
// step uses only +, -, x, / and floor, which are correctly rounded on both processors, so the two are expected to be
// the same bytes; a difference that is not zero is written to the notes file, so the hardware run shows it, and only a
// difference past the bound fails. The result is also run twice, and in two ranges of cell blocks, and must come out as
// the same words. The carried pressure of every GPU run goes to WriteResultDigest, so a repeat run shows that the GPU
// wrote the same bytes twice. Failing cells must give the CPU's failure, whichever thread finds its cell last.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <iostream>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "fluidity/base/run_on.h"
#include "fluidity/base/run_on_call.h"
#include "fluidity/base/testing/base_support.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/pressure/carried_pressure_gpu.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/testing/carried_pressure_scenes.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

std::unique_ptr<CarriedScene> BuildSceneOn(RunOn run_on, const CarriedCase& carried_case) {
  std::expected<std::unique_ptr<CarriedScene>, PressureFailure> scene = BuildCarriedScene(run_on, carried_case);
  EXPECT_TRUE(scene.has_value()) << carried_case.name;
  return scene.has_value() ? std::move(*scene) : nullptr;
}

std::vector<double> ReadPressure(const CarriedScene& scene) {
  const std::expected<std::vector<double>, PressureFailure> read = ReadCarriedPressure(scene);
  EXPECT_TRUE(read.has_value());
  return read.has_value() ? *read : std::vector<double>{};
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ComputeCarriedPressure, OnGpu_MatchesCpu) {
  const std::vector<CarriedCase> cases = BuildCarriedCases();
  ASSERT_EQ(cases.size(), 6U);
  for (const CarriedCase& carried_case : cases) {
    std::unique_ptr<CarriedScene> cpu_scene = BuildSceneOn(RunOn::kCpu, carried_case);
    std::unique_ptr<CarriedScene> gpu_scene = BuildSceneOn(RunOn::kGpu, carried_case);
    ASSERT_NE(cpu_scene, nullptr) << carried_case.name;
    ASSERT_NE(gpu_scene, nullptr) << carried_case.name;
    ASSERT_TRUE(ComputeCarriedInScene(*cpu_scene, cpu_scene->blocks).has_value()) << carried_case.name;
    ASSERT_TRUE(ComputeCarriedInScene(*gpu_scene, gpu_scene->blocks).has_value()) << carried_case.name;
    const std::vector<double> cpu_pressure = ReadPressure(*cpu_scene);
    const std::vector<double> gpu_pressure = ReadPressure(*gpu_scene);
    ASSERT_EQ(cpu_pressure.size(), gpu_pressure.size()) << carried_case.name;
    double scale = 0.0;
    for (const double value : cpu_pressure) {
      // The starting pressure is a placeholder in the places nothing is written to, not a pressure.
      if (value != kCarriedStartingPressure) {
        scale = std::max(scale, std::abs(value));
      }
    }
    double largest_difference = 0.0;
    std::size_t carried_count = 0;
    for (std::size_t place = 0; place < cpu_pressure.size(); ++place) {
      const ::testing::AssertionResult within = CheckWithinTolerance(
          cpu_pressure[place],
          gpu_pressure[place],
          {.absolute_floor = (1e-12 * scale) + 1e-300, .relative_term = 0}
      );
      EXPECT_TRUE(within) << carried_case.name << ": place " << place << ": " << within.message();
      largest_difference = std::max(largest_difference, std::abs(cpu_pressure[place] - gpu_pressure[place]));
      if (cpu_pressure[place] != kCarriedStartingPressure) {
        ++carried_count;
      }
    }
    // A scene in which nothing is carried would match any GPU half that writes nothing.
    EXPECT_GT(carried_count, 64U) << carried_case.name;
    if (largest_difference != 0.0) {
      WriteResultNote(
          "ComputeCarriedPressure on the GPU, " + carried_case.name + ": largest difference "
          + std::to_string(largest_difference)
      );
    }
    WriteResultDigest(
        "ComputeCarriedPressure on the GPU, " + carried_case.name + " pressure",
        std::span<const double>(gpu_pressure)
    );
  }
}

TEST(ComputeCarriedPressure, OnGpuTwice_SameFields) {
  const std::vector<CarriedCase> cases = BuildCarriedCases();
  ASSERT_FALSE(cases.empty());
  std::unique_ptr<CarriedScene> scene = BuildSceneOn(RunOn::kGpu, cases.front());
  ASSERT_NE(scene, nullptr);
  ASSERT_TRUE(ComputeCarriedInScene(*scene, scene->blocks).has_value());
  const std::vector<double> first_pressure = ReadPressure(*scene);
  ASSERT_TRUE(WriteCarriedFields(*scene).has_value());
  ASSERT_TRUE(ComputeCarriedInScene(*scene, scene->blocks).has_value());
  EXPECT_NE(first_pressure, std::vector<double>(first_pressure.size(), kCarriedStartingPressure));
  EXPECT_EQ(ToBits(ReadPressure(*scene)), ToBits(first_pressure));
}

// Runs the case of four cell blocks in one call and in two calls over the halves of its blocks, and checks that the
// pressures are the same words.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ComputeCarriedPressure, OnGpuSplitIntoTwoRanges_SameFields) {
  CarriedCase four_blocks;
  for (const CarriedCase& carried_case : BuildCarriedCases()) {
    if (carried_case.name == "UnstructuredFieldsOnFourBlocks") {
      four_blocks = carried_case;
    }
  }
  ASSERT_EQ(four_blocks.name, "UnstructuredFieldsOnFourBlocks");
  std::unique_ptr<CarriedScene> whole_scene = BuildSceneOn(RunOn::kGpu, four_blocks);
  std::unique_ptr<CarriedScene> split_scene = BuildSceneOn(RunOn::kGpu, four_blocks);
  ASSERT_NE(whole_scene, nullptr);
  ASSERT_NE(split_scene, nullptr);
  ASSERT_EQ(whole_scene->blocks.block_count, 4U);
  ASSERT_TRUE(ComputeCarriedInScene(*whole_scene, whole_scene->blocks).has_value());
  for (const grid::CellBlockRange range : {
           grid::CellBlockRange{.first_block = 0, .block_count = 1},
           grid::CellBlockRange{.first_block = 1, .block_count = 3},
       }) {
    ASSERT_TRUE(ComputeCarriedInScene(*split_scene, range).has_value());
  }
  EXPECT_EQ(ToBits(ReadPressure(*split_scene)), ToBits(ReadPressure(*whole_scene)));
}

// Cells that fail (a pressure that is not finite where marked, and a mark of 2): the GPU reports the CPU's failure, the
// one of the lower cell place, whichever thread finishes last. Run several times: with a key that does not order the
// cells, which thread wins would vary.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ComputeCarriedPressure, OnGpuTwoCellsFail_ReportsTheCpuFailure) {
  const std::vector<CarriedCase> cases = BuildCarriedCases();
  ASSERT_FALSE(cases.empty());
  std::unique_ptr<CarriedScene> cpu_scene = BuildSceneOn(RunOn::kCpu, cases.front());
  std::unique_ptr<CarriedScene> gpu_scene = BuildSceneOn(RunOn::kGpu, cases.front());
  ASSERT_NE(cpu_scene, nullptr);
  ASSERT_NE(gpu_scene, nullptr);
  for (CarriedScene* scene : {cpu_scene.get(), gpu_scene.get()}) {
    const std::uint32_t low_place = FindCarriedCellPlace(*cpu_scene, grid::SizeLevel{0}, {.x = 2, .y = 1, .z = 1});
    const std::uint32_t high_place = FindCarriedCellPlace(*cpu_scene, grid::SizeLevel{0}, {.x = 4, .y = 3, .z = 3});
    scene->committed_pressure_values[low_place] = std::numeric_limits<double>::quiet_NaN();
    scene->has_committed_pressure_values[high_place] = 2;
    ASSERT_TRUE(WriteCarriedFields(*scene).has_value());
  }
  const std::expected<void, PressureFailure> cpu_result = ComputeCarriedInScene(*cpu_scene, cpu_scene->blocks);
  ASSERT_FALSE(cpu_result.has_value());
  EXPECT_EQ(cpu_result.error().error, PressureError::kBadInput);
  for (int run = 0; run < 5; ++run) {
    ASSERT_TRUE(WriteCarriedFields(*gpu_scene).has_value());
    const std::expected<void, PressureFailure> gpu_result = ComputeCarriedInScene(*gpu_scene, gpu_scene->blocks);
    ASSERT_FALSE(gpu_result.has_value());
    EXPECT_EQ(ToFieldWords(gpu_result.error()), ToFieldWords(cpu_result.error()));
  }
}

TEST(ComputeCarriedPressure, StackOfTheGpuFunctions_IsWrittenToTheNotes) {
  std::uint64_t largest_bytes = 0;
  ASSERT_EQ(ReadCarriedPressureStackOnGpu(&largest_bytes), RunOnCallStatus::kDone);
  std::cout << "ComputeCarriedPressure: the GPU function that keeps the most local memory keeps " << largest_bytes
            << " bytes per thread\n";
  WriteResultNote(
      "ComputeCarriedPressure on the GPU: the most local memory per thread of its GPU functions is "
      + std::to_string(largest_bytes) + " bytes; the driver's default stack is 1024"
  );
  EXPECT_LE(largest_bytes, kCarriedPressureStackBytes);
}

}  // namespace
}  // namespace fluidity::pressure
