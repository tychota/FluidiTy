// Needs a CUDA GPU: label gpu. Built in the CUDA container, run only on the owner's machine with a GPU.
//
// Runs GridToParticles on the GPU for the scenes of the stage (transfer/testing/grid_to_particles_cases.h: every scene
// of the unit tests and of the functional tests of the stage, and the clouds of ParticlesToGrid read back through both
// snapshots) and compares each result with the CPU's on the same scene, within the GPU bounds of design 04, section 7:
// the grid velocity and the own motion of a particle within 1e-12 U + 1e-12 |value|, the fitted and the exact change
// within 1e-10 U / h + 1e-10 |value|, and the reasons, the flags, the counts and the failure exactly (as field words),
// with U the largest speed of the scene and h the cell width, 0.1 m. Since both processors run the same formulas in the
// same order with contraction off, the expected difference is zero: a difference that is not zero is written to the
// notes file, so the hardware run shows it, and only a difference past the bounds fails. The results are also run
// twice, and must come out as the same field words. The field words of every result go to WriteResultDigest, so a
// repeat run shows that the GPU wrote the same bytes twice.
//
// The GPU scene is the twin of the CPU scene: the same specs added in the same order, and both snapshots and the solved
// cells copied from the CPU scene, so the snapshot stages (which have their own GPU test) are not part of this one. A
// record buffer starts as the byte 0xA5 on both processors, so a write to the buffer of an uncounted material, or a
// record no thread wrote, shows as a difference.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <iostream>
#include <limits>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "fluidity/base/mat3.h"
#include "fluidity/base/run_on_call.h"
#include "fluidity/base/testing/base_support.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/transfer/grid_at_particle.h"
#include "fluidity/transfer/grid_to_particles.h"
#include "fluidity/transfer/grid_to_particles_gpu.h"
#include "fluidity/transfer/testing/grid_to_particles_cases.h"
#include "fluidity/transfer/testing/transfer_scenes.h"
#include "fluidity/transfer/transfer_error.h"

namespace fluidity::transfer {
namespace {

constexpr double kCellWidth = 0.1;  // m. The smallest cell width of the scenes.

// The largest absolute value of a component of a vector.
double FindLargestAbsolute(Vec3 vector) {
  return std::max({std::abs(vector.x), std::abs(vector.y), std::abs(vector.z)});
}

// The largest speed U of the records of the scene: at least 1 m/s, so a scene of small speeds has the bound of a unit
// one.
double FindLargestSpeed(const std::vector<std::vector<GridAtParticle>>& records) {
  double largest = 1.0;
  for (const std::vector<GridAtParticle>& material_records : records) {
    for (const GridAtParticle& record : material_records) {
      largest = std::max(largest, FindLargestAbsolute(record.grid_velocity_at_particle));
      largest = std::max(largest, FindLargestAbsolute(record.own_motion));
    }
  }
  return largest;
}

// Checks the three components of `found` against `expected` within `tolerance`. Returns the largest difference.
double CheckVectorWithinBounds(const std::string& label, Vec3 expected, Vec3 found, Tolerance tolerance) {
  const std::array<double, 3> expected_components = {expected.x, expected.y, expected.z};
  const std::array<double, 3> found_components = {found.x, found.y, found.z};
  double largest_difference = 0.0;
  for (std::size_t component = 0; component < 3; ++component) {
    const ::testing::AssertionResult within =
        CheckWithinTolerance(expected_components[component], found_components[component], tolerance);
    EXPECT_TRUE(within) << label << " component " << component << ": " << within.message();
    largest_difference =
        std::max(largest_difference, std::abs(expected_components[component] - found_components[component]));
  }
  return largest_difference;
}

// Checks the nine entries of `found` against `expected`, a line at a time. Returns the largest difference.
double CheckMatrixWithinBounds(const std::string& label, const Mat3& expected, const Mat3& found, Tolerance tolerance) {
  double largest_difference = 0.0;
  const std::array<std::pair<Vec3, Vec3>, 3> lines = {
      std::pair{
          Vec3{.x = expected.xx, .y = expected.xy, .z = expected.xz},
          Vec3{.x = found.xx, .y = found.xy, .z = found.xz}
      },
      std::pair{
          Vec3{.x = expected.yx, .y = expected.yy, .z = expected.yz},
          Vec3{.x = found.yx, .y = found.yy, .z = found.yz}
      },
      std::pair{
          Vec3{.x = expected.zx, .y = expected.zy, .z = expected.zz},
          Vec3{.x = found.zx, .y = found.zy, .z = found.zz}
      },
  };
  for (std::size_t line = 0; line < lines.size(); ++line) {
    largest_difference = std::max(
        largest_difference,
        CheckVectorWithinBounds(
            label + " line " + std::to_string(line),
            lines[line].first,
            lines[line].second,
            tolerance
        )
    );
  }
  return largest_difference;
}

// Checks every record of `found` against `expected` within the bounds above: the reason and the flag exactly. Reports
// the largest difference to the notes file when it is not 0.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
void CheckSameRecords(
    const std::string& label,
    const std::vector<std::vector<GridAtParticle>>& expected,
    const std::vector<std::vector<GridAtParticle>>& found
) {
  ASSERT_EQ(expected.size(), found.size()) << label;
  const double largest_speed = FindLargestSpeed(expected);
  const Tolerance velocity_bounds = {.absolute_floor = 1e-12 * largest_speed, .relative_term = 1e-12};
  const Tolerance change_bounds = {.absolute_floor = 1e-10 * largest_speed / kCellWidth, .relative_term = 1e-10};
  double largest_difference = 0.0;
  for (std::size_t material = 0; material < expected.size(); ++material) {
    ASSERT_EQ(expected[material].size(), found[material].size()) << label;
    for (std::size_t particle = 0; particle < expected[material].size(); ++particle) {
      const std::string entry_label =
          label + " material " + std::to_string(material) + " particle " + std::to_string(particle);
      const GridAtParticle& expected_record = expected[material][particle];
      const GridAtParticle& found_record = found[material][particle];
      EXPECT_EQ(found_record.grid_only_reason, expected_record.grid_only_reason) << entry_label;
      EXPECT_EQ(found_record.carries_fitted_change, expected_record.carries_fitted_change) << entry_label;
      const std::array<double, 4> differences = {
          CheckVectorWithinBounds(
              entry_label + " grid velocity",
              expected_record.grid_velocity_at_particle,
              found_record.grid_velocity_at_particle,
              velocity_bounds
          ),
          CheckVectorWithinBounds(
              entry_label + " own motion",
              expected_record.own_motion,
              found_record.own_motion,
              velocity_bounds
          ),
          CheckMatrixWithinBounds(
              entry_label + " fitted change",
              expected_record.fitted_velocity_change,
              found_record.fitted_velocity_change,
              change_bounds
          ),
          CheckMatrixWithinBounds(
              entry_label + " exact change",
              expected_record.exact_velocity_change,
              found_record.exact_velocity_change,
              change_bounds
          ),
      };
      largest_difference = std::max(largest_difference, *std::ranges::max_element(differences));
    }
  }
  if (largest_difference != 0.0) {
    WriteResultNote(
        "GridToParticles on the GPU, " + label + ": largest difference " + std::to_string(largest_difference)
    );
  }
}

// The words of the records and the counts of a successful call, for the digest and for the comparison in bits.
std::vector<std::uint64_t>
ToCallWords(const GridToParticlesResult& result, const std::vector<std::vector<GridAtParticle>>& records) {
  std::vector<std::uint64_t> words = ToFieldWords(result);
  for (const std::vector<GridAtParticle>& material_records : records) {
    for (const GridAtParticle& record : material_records) {
      const std::vector<std::uint64_t> record_words = ToFieldWords(record);
      words.insert(words.end(), record_words.begin(), record_words.end());
    }
  }
  return words;
}

// Runs one case on both processors and checks that they agree: the counts and the failure exactly, the records within
// the bounds.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
void CheckCaseOnGpu(const StageCase& stage_case) {
  auto cpu_scene = BuildStageSceneOnCpu(stage_case);
  ASSERT_TRUE(cpu_scene.has_value()) << stage_case.name;
  auto gpu_scene = BuildStageSceneOnGpu(*cpu_scene);
  ASSERT_TRUE(gpu_scene.has_value()) << stage_case.name;
  const auto cpu_result = ApplyGridToParticlesToStageScene(*cpu_scene, cpu_scene->test_grid->grid.all_blocks());
  const auto gpu_result = ApplyGridToParticlesToStageScene(*gpu_scene, gpu_scene->test_grid->grid.all_blocks());
  ASSERT_EQ(cpu_result.has_value(), gpu_result.has_value()) << stage_case.name;
  if (!cpu_result.has_value()) {
    EXPECT_EQ(ToFieldWords(gpu_result.error()), ToFieldWords(cpu_result.error())) << stage_case.name;
    WriteResultDigest(
        "GridToParticles on the GPU, " + stage_case.name + " failure",
        std::span<const std::uint64_t>(ToFieldWords(gpu_result.error()))
    );
    return;
  }
  EXPECT_EQ(ToFieldWords(*gpu_result), ToFieldWords(*cpu_result)) << stage_case.name << ": counts of the reasons";
  const auto cpu_records = ReadGridAtParticles(*cpu_scene);
  const auto gpu_records = ReadGridAtParticles(*gpu_scene);
  ASSERT_TRUE(cpu_records.has_value()) << stage_case.name;
  ASSERT_TRUE(gpu_records.has_value()) << stage_case.name;
  CheckSameRecords(stage_case.name, *cpu_records, *gpu_records);
  const std::vector<std::uint64_t> gpu_words = ToCallWords(*gpu_result, *gpu_records);
  if (gpu_words != ToCallWords(*cpu_result, *cpu_records)) {
    WriteResultNote("GridToParticles on the GPU, " + stage_case.name + ": the records differ from the CPU's in bits");
  }
  WriteResultDigest(
      "GridToParticles on the GPU, " + stage_case.name + " records",
      std::span<const std::uint64_t>(gpu_words)
  );
}

TEST(GridToParticles, OnGpu_MatchesCpu) {
  const std::vector<StageCase> cases = BuildStageCases();
  ASSERT_EQ(cases.size(), 28U);
  for (const StageCase& stage_case : cases) {
    CheckCaseOnGpu(stage_case);
  }
}

// Finds the case with `name`.
const StageCase* FindCase(const std::vector<StageCase>& cases, const std::string& name) {
  const auto found = std::ranges::find_if(cases, [&name](const StageCase& stage_case) {
    return stage_case.name == name;
  });
  return found == cases.end() ? nullptr : &*found;
}

// Runs the two cases that hold many particles on the GPU twice and checks that the second run writes the same words.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(GridToParticles, OnGpuRunTwice_SameFields) {
  const std::vector<StageCase> cases = BuildStageCases();
  for (const std::string& name :
       {std::string("SameSnapshotsParticleVelocityComesBack"), std::string("ThreeMaterialsTwoCounted")}) {
    const StageCase* const stage_case = FindCase(cases, name);
    ASSERT_NE(stage_case, nullptr) << name;
    auto cpu_scene = BuildStageSceneOnCpu(*stage_case);
    ASSERT_TRUE(cpu_scene.has_value()) << name;
    auto gpu_scene = BuildStageSceneOnGpu(*cpu_scene);
    ASSERT_TRUE(gpu_scene.has_value()) << name;
    const grid::CellBlockRange all_blocks = gpu_scene->test_grid->grid.all_blocks();
    const auto first_result = ApplyGridToParticlesToStageScene(*gpu_scene, all_blocks);
    ASSERT_TRUE(first_result.has_value()) << name;
    const auto first_records = ReadGridAtParticles(*gpu_scene);
    ASSERT_TRUE(first_records.has_value()) << name;
    const auto second_result = ApplyGridToParticlesToStageScene(*gpu_scene, all_blocks);
    ASSERT_TRUE(second_result.has_value()) << name;
    const auto second_records = ReadGridAtParticles(*gpu_scene);
    ASSERT_TRUE(second_records.has_value()) << name;
    const std::vector<std::uint64_t> first_words = ToCallWords(*first_result, *first_records);
    EXPECT_GT(first_words.size(), 1000U) << name;
    EXPECT_EQ(first_words, ToCallWords(*second_result, *second_records)) << name;
  }
}

// Three particles of the scene of 200 have a velocity that is not finite, written after the grouping: both processors
// report kBadInput for the lowest id, 5, with the same field words, on every run (a failure that is the first to finish
// would vary from run to run).
// Runs the stage on each cell block alone, on both processors, in the order of the blocks. A block after the first
// starts at a nonzero group_begin[0], so the GPU half must read the first particle of its range, not assume 0. Each
// call must count what the CPU counts, and the records, written block by block, must match the CPU's.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(GridToParticles, OnGpuOneBlockAtATime_MatchesCpu) {
  const std::vector<StageCase> cases = BuildStageCases();
  const StageCase* const stage_case = FindCase(cases, "SameSnapshotsParticleVelocityComesBack");
  ASSERT_NE(stage_case, nullptr);
  auto cpu_scene = BuildStageSceneOnCpu(*stage_case);
  ASSERT_TRUE(cpu_scene.has_value());
  auto gpu_scene = BuildStageSceneOnGpu(*cpu_scene);
  ASSERT_TRUE(gpu_scene.has_value());
  const grid::CellBlockRange all_blocks = gpu_scene->test_grid->grid.all_blocks();
  ASSERT_GT(all_blocks.block_count, 1U);
  std::uint64_t particles_counted = 0;
  for (std::uint32_t block = all_blocks.first_block; block < all_blocks.first_block + all_blocks.block_count; ++block) {
    const grid::CellBlockRange one_block = {.first_block = block, .block_count = 1};
    const auto cpu_result = ApplyGridToParticlesToStageScene(*cpu_scene, one_block);
    const auto gpu_result = ApplyGridToParticlesToStageScene(*gpu_scene, one_block);
    ASSERT_TRUE(cpu_result.has_value()) << "block " << block;
    ASSERT_TRUE(gpu_result.has_value()) << "block " << block;
    EXPECT_EQ(ToFieldWords(*gpu_result), ToFieldWords(*cpu_result)) << "block " << block;
    for (const std::uint64_t count : cpu_result->particle_count_by_reason) {
      particles_counted += count;
    }
  }
  EXPECT_GT(particles_counted, 1U);
  const auto cpu_records = ReadGridAtParticles(*cpu_scene);
  const auto gpu_records = ReadGridAtParticles(*gpu_scene);
  ASSERT_TRUE(cpu_records.has_value());
  ASSERT_TRUE(gpu_records.has_value());
  CheckSameRecords("one block at a time", *cpu_records, *gpu_records);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(GridToParticles, OnGpuNonFiniteVelocity_ReportsTheCpuFailure) {
  const std::vector<StageCase> cases = BuildStageCases();
  const StageCase* const stage_case = FindCase(cases, "SameSnapshotsParticleVelocityComesBack");
  ASSERT_NE(stage_case, nullptr);
  auto cpu_scene = BuildStageSceneOnCpu(*stage_case);
  ASSERT_TRUE(cpu_scene.has_value());
  auto gpu_scene = BuildStageSceneOnGpu(*cpu_scene);
  ASSERT_TRUE(gpu_scene.has_value());
  const Vec3 infinite = {.x = std::numeric_limits<double>::infinity(), .y = 0.0, .z = 0.0};
  for (const std::uint64_t particle_id : {std::uint64_t{150}, std::uint64_t{5}, std::uint64_t{33}}) {
    ASSERT_TRUE(ApplyVelocityToParticle(*cpu_scene->scene_particles, cpu_scene->test_grid->grid, particle_id, infinite)
                    .has_value());
    ASSERT_TRUE(ApplyVelocityToParticle(*gpu_scene->scene_particles, gpu_scene->test_grid->grid, particle_id, infinite)
                    .has_value());
  }
  const auto cpu_result = ApplyGridToParticlesToStageScene(*cpu_scene, cpu_scene->test_grid->grid.all_blocks());
  ASSERT_FALSE(cpu_result.has_value());
  EXPECT_EQ(cpu_result.error().error, TransferError::kBadInput);
  EXPECT_EQ(cpu_result.error().particle_id, 5U);
  for (int run = 0; run < 5; ++run) {
    const auto gpu_result = ApplyGridToParticlesToStageScene(*gpu_scene, gpu_scene->test_grid->grid.all_blocks());
    ASSERT_FALSE(gpu_result.has_value());
    EXPECT_EQ(ToFieldWords(gpu_result.error()), ToFieldWords(cpu_result.error()));
  }
}

// Both particles of the scene fail with kFaceCannotBeFilled and the report names the lower id, 1, whichever thread
// finishes last: a key of the grouped position leaves the answer to the order of the threads.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(GridToParticles, OnGpuTwoParticlesFail_ReportTheLowestId) {
  const std::vector<StageCase> cases = BuildStageCases();
  const StageCase* const stage_case = FindCase(cases, "SolvedParticlesReadNoSolvedSourceFaceLowestIdOne");
  ASSERT_NE(stage_case, nullptr);
  auto cpu_scene = BuildStageSceneOnCpu(*stage_case);
  ASSERT_TRUE(cpu_scene.has_value());
  auto gpu_scene = BuildStageSceneOnGpu(*cpu_scene);
  ASSERT_TRUE(gpu_scene.has_value());
  const auto cpu_result = ApplyGridToParticlesToStageScene(*cpu_scene, cpu_scene->test_grid->grid.all_blocks());
  ASSERT_FALSE(cpu_result.has_value());
  EXPECT_EQ(cpu_result.error().error, TransferError::kFaceCannotBeFilled);
  EXPECT_EQ(cpu_result.error().particle_id, 1U);
  for (int run = 0; run < 5; ++run) {
    const auto gpu_result = ApplyGridToParticlesToStageScene(*gpu_scene, gpu_scene->test_grid->grid.all_blocks());
    ASSERT_FALSE(gpu_result.has_value());
    EXPECT_EQ(ToFieldWords(gpu_result.error()), ToFieldWords(cpu_result.error()));
  }
}

// The input checks are host code shared by both processors, but they read arrays that live on the GPU: a snapshot with
// step try 0 is kWrongStageOrder, and a mask of no material is kBadInput.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(GridToParticles, OnGpuInputChecks_GiveTheCpuFailures) {
  const std::vector<StageCase> cases = BuildStageCases();
  const StageCase* const stage_case = FindCase(cases, "LinearFieldUniformInterior");
  ASSERT_NE(stage_case, nullptr);
  auto cpu_scene = BuildStageSceneOnCpu(*stage_case);
  ASSERT_TRUE(cpu_scene.has_value());
  auto gpu_scene = BuildStageSceneOnGpu(*cpu_scene);
  ASSERT_TRUE(gpu_scene.has_value());
  const grid::CellBlockRange all_blocks = gpu_scene->test_grid->grid.all_blocks();
  gpu_scene->material_is_counted = {0};
  const auto no_material = ApplyGridToParticlesToStageScene(*gpu_scene, all_blocks);
  ASSERT_FALSE(no_material.has_value());
  EXPECT_EQ(no_material.error().error, TransferError::kBadInput);
  gpu_scene->material_is_counted = {1};
  gpu_scene->scene_arrays->after_pressure.step_try = 0;
  const auto no_snapshot = ApplyGridToParticlesToStageScene(*gpu_scene, all_blocks);
  ASSERT_FALSE(no_snapshot.has_value());
  EXPECT_EQ(no_snapshot.error().error, TransferError::kWrongStageOrder);
}

TEST(GridToParticles, StackOfTheGpuFunctions_IsWrittenToTheNotes) {
  std::uint64_t largest_bytes = 0;
  ASSERT_EQ(ReadGridToParticlesStackOnGpu(&largest_bytes), RunOnCallStatus::kDone);
  std::cout << "GridToParticles: the GPU function that keeps the most local memory keeps " << largest_bytes
            << " bytes per thread\n";
  WriteResultNote(
      "GridToParticles on the GPU: the most local memory per thread of its GPU functions is "
      + std::to_string(largest_bytes) + " bytes; the driver's default stack is 1024"
  );
  EXPECT_GT(largest_bytes, 0U);
  EXPECT_LE(largest_bytes, kGridToParticlesStackBytes);
}

}  // namespace
}  // namespace fluidity::transfer
