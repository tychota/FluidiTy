// Needs a CUDA GPU: label gpu. Built in the CUDA container, run only on the owner's machine with a GPU.
//
// Runs ApplyOpenSeaRelaxation on the GPU for the scenes of pressure/testing/open_sea_relaxation_scenes.h and compares
// each result with the CPU's on the same scene, within 1e-12 scale + 1e-300, scale the largest |cpu velocity| of the
// scene (design 6: geometry and equations 1e-12 scale). The GPU runs the same step as the CPU with contraction off,
// but its Cos, Sin, Exp and Tanh are its own, so the zone that follows the wave may differ from the CPU's in the last
// bits: a difference that is not zero is written to the notes file, so the hardware run shows it, and only a difference
// past the bound fails. The result is also run twice, and in two ranges of cell blocks, and must come out as the same
// words. The velocity of every GPU run goes to WriteResultDigest, so a repeat run shows that the GPU wrote the same
// bytes twice.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <iostream>
#include <limits>
#include <span>
#include <string>
#include <vector>

#include "fluidity/base/run_on.h"
#include "fluidity/base/run_on_call.h"
#include "fluidity/base/testing/base_support.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/pressure/open_sea.h"
#include "fluidity/pressure/open_sea_relaxation_gpu.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/testing/open_sea_relaxation_scenes.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

std::expected<void, PressureFailure> ApplyRelaxationToScene(RelaxationScene& scene, grid::CellBlockRange blocks) {
  return ApplyOpenSeaRelaxation(
      scene.open_sea,
      scene.test_grid.grid,
      blocks,
      scene.step_end_time,
      scene.step_duration,
      scene.velocity
  );
}

void WriteVelocity(RelaxationScene& scene, const std::vector<double>& velocity) {
  ASSERT_TRUE(grid::WriteValues<double>(velocity, &scene.velocity).has_value());
}

std::vector<double> ReadVelocity(const RelaxationScene& scene) {
  const std::expected<std::vector<double>, PressureFailure> read = ReadFaceVelocity(scene);
  EXPECT_TRUE(read.has_value());
  return read.has_value() ? *read : std::vector<double>{};
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(OpenSeaRelaxation, OnGpu_MatchesCpu) {
  const std::vector<RelaxationCase> cases = BuildRelaxationCases();
  ASSERT_EQ(cases.size(), 6U);
  for (const RelaxationCase& relaxation_case : cases) {
    std::expected<RelaxationScene, PressureFailure> cpu_scene = BuildRelaxationScene(RunOn::kCpu, relaxation_case);
    std::expected<RelaxationScene, PressureFailure> gpu_scene = BuildRelaxationScene(RunOn::kGpu, relaxation_case);
    ASSERT_TRUE(cpu_scene.has_value()) << relaxation_case.name;
    ASSERT_TRUE(gpu_scene.has_value()) << relaxation_case.name;
    ASSERT_TRUE(ApplyRelaxationToScene(*cpu_scene, cpu_scene->blocks).has_value()) << relaxation_case.name;
    ASSERT_TRUE(ApplyRelaxationToScene(*gpu_scene, gpu_scene->blocks).has_value()) << relaxation_case.name;
    const std::vector<double> cpu_velocity = ReadVelocity(*cpu_scene);
    const std::vector<double> gpu_velocity = ReadVelocity(*gpu_scene);
    ASSERT_EQ(cpu_velocity.size(), gpu_velocity.size()) << relaxation_case.name;
    double scale = 0.0;
    for (const double value : cpu_velocity) {
      scale = std::max(scale, std::abs(value));
    }
    double largest_difference = 0.0;
    std::size_t moved_count = 0;
    for (std::size_t place = 0; place < cpu_velocity.size(); ++place) {
      const ::testing::AssertionResult within = CheckWithinTolerance(
          cpu_velocity[place],
          gpu_velocity[place],
          {.absolute_floor = (1e-12 * scale) + 1e-300, .relative_term = 0}
      );
      EXPECT_TRUE(within) << relaxation_case.name << ": place " << place << ": " << within.message();
      largest_difference = std::max(largest_difference, std::abs(cpu_velocity[place] - gpu_velocity[place]));
      if (cpu_velocity[place] != cpu_scene->starting_velocity[place]) {
        ++moved_count;
      }
    }
    // A scene in which nothing moves would match any GPU half that relaxes nothing.
    EXPECT_GT(moved_count, 8U) << relaxation_case.name;
    if (largest_difference != 0.0) {
      WriteResultNote(
          "ApplyOpenSeaRelaxation on the GPU, " + relaxation_case.name + ": largest difference "
          + std::to_string(largest_difference)
      );
    }
    WriteResultDigest(
        "ApplyOpenSeaRelaxation on the GPU, " + relaxation_case.name + " velocity",
        std::span<const double>(gpu_velocity)
    );
  }
}

TEST(OpenSeaRelaxation, OnGpuTwice_SameFields) {
  const std::vector<RelaxationCase> cases = BuildRelaxationCases();
  ASSERT_FALSE(cases.empty());
  std::expected<RelaxationScene, PressureFailure> scene = BuildRelaxationScene(RunOn::kGpu, cases.front());
  ASSERT_TRUE(scene.has_value());
  ASSERT_TRUE(ApplyRelaxationToScene(*scene, scene->blocks).has_value());
  const std::vector<double> first_velocity = ReadVelocity(*scene);
  WriteVelocity(*scene, scene->starting_velocity);
  ASSERT_TRUE(ApplyRelaxationToScene(*scene, scene->blocks).has_value());
  EXPECT_NE(first_velocity, scene->starting_velocity);
  EXPECT_EQ(ToBits(ReadVelocity(*scene)), ToBits(first_velocity));
}

// Runs the case of the twelve cell blocks in one call and in two calls over the halves of its blocks, and checks that
// the velocities are the same words.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(OpenSeaRelaxation, OnGpuSplitIntoTwoRanges_SameFields) {
  RelaxationCase twelve_blocks;
  for (const RelaxationCase& relaxation_case : BuildRelaxationCases()) {
    if (relaxation_case.name == "LeftRightOnTwelveCellBlocks") {
      twelve_blocks = relaxation_case;
    }
  }
  ASSERT_EQ(twelve_blocks.name, "LeftRightOnTwelveCellBlocks");
  std::expected<RelaxationScene, PressureFailure> whole_scene = BuildRelaxationScene(RunOn::kGpu, twelve_blocks);
  std::expected<RelaxationScene, PressureFailure> split_scene = BuildRelaxationScene(RunOn::kGpu, twelve_blocks);
  ASSERT_TRUE(whole_scene.has_value());
  ASSERT_TRUE(split_scene.has_value());
  ASSERT_EQ(whole_scene->blocks.block_count, 12U);
  ASSERT_TRUE(ApplyRelaxationToScene(*whole_scene, whole_scene->blocks).has_value());
  for (const grid::CellBlockRange range : {
           grid::CellBlockRange{.first_block = 0, .block_count = 5},
           grid::CellBlockRange{.first_block = 5, .block_count = 7},
       }) {
    ASSERT_TRUE(ApplyRelaxationToScene(*split_scene, range).has_value());
  }
  EXPECT_EQ(ToBits(ReadVelocity(*split_scene)), ToBits(ReadVelocity(*whole_scene)));
}

// A face that is not finite in each zone: the GPU reports the CPU's failure, the one of the lower face place, whichever
// thread finishes last. Run several times: with a key that does not order the faces, which thread wins would vary.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(OpenSeaRelaxation, OnGpuTwoFacesNotFinite_ReportsTheCpuFailure) {
  const std::vector<RelaxationCase> cases = BuildRelaxationCases();
  ASSERT_FALSE(cases.empty());
  std::expected<RelaxationScene, PressureFailure> cpu_scene = BuildRelaxationScene(RunOn::kCpu, cases.front());
  std::expected<RelaxationScene, PressureFailure> gpu_scene = BuildRelaxationScene(RunOn::kGpu, cases.front());
  ASSERT_TRUE(cpu_scene.has_value());
  ASSERT_TRUE(gpu_scene.has_value());
  const std::vector<double> reference = ComputeReferenceVelocity(*cpu_scene);
  std::vector<std::size_t> moved;
  for (std::size_t place = 0; place < reference.size(); ++place) {
    if (reference[place] != cpu_scene->starting_velocity[place]) {
      moved.push_back(place);
    }
  }
  ASSERT_GT(moved.size(), 2U);
  std::vector<double> start = cpu_scene->starting_velocity;
  start[moved.front()] = std::numeric_limits<double>::quiet_NaN();
  start[moved.back()] = std::numeric_limits<double>::infinity();
  WriteVelocity(*cpu_scene, start);
  const std::expected<void, PressureFailure> cpu_result = ApplyRelaxationToScene(*cpu_scene, cpu_scene->blocks);
  ASSERT_FALSE(cpu_result.has_value());
  EXPECT_EQ(cpu_result.error().error, PressureError::kNotFinite);
  for (int run = 0; run < 5; ++run) {
    WriteVelocity(*gpu_scene, start);
    const std::expected<void, PressureFailure> gpu_result = ApplyRelaxationToScene(*gpu_scene, gpu_scene->blocks);
    ASSERT_FALSE(gpu_result.has_value());
    EXPECT_EQ(ToFieldWords(gpu_result.error()), ToFieldWords(cpu_result.error()));
  }
}

TEST(OpenSeaRelaxation, StackOfTheGpuFunctions_IsWrittenToTheNotes) {
  std::uint64_t largest_bytes = 0;
  ASSERT_EQ(ReadOpenSeaRelaxationStackOnGpu(&largest_bytes), RunOnCallStatus::kDone);
  std::cout << "ApplyOpenSeaRelaxation: the GPU function that keeps the most local memory keeps " << largest_bytes
            << " bytes per thread\n";
  WriteResultNote(
      "ApplyOpenSeaRelaxation on the GPU: the most local memory per thread of its GPU functions is "
      + std::to_string(largest_bytes) + " bytes; the driver's default stack is 1024"
  );
  EXPECT_LE(largest_bytes, kOpenSeaRelaxationStackBytes);
}

}  // namespace
}  // namespace fluidity::pressure
