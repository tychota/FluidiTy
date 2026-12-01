// Needs a build with GPU code on a machine without a usable GPU: label no_gpu. Runs in the CUDA container only.

#include <gtest/gtest.h>

#include <algorithm>
#include <vector>

#include "fluidity/base/run_on.h"
#include "fluidity/transfer/testing/grid_snapshot_cases.h"
#include "fluidity/transfer/transfer_error.h"

namespace fluidity::transfer {
namespace {

// A machine without a GPU holds no GPU array, so a snapshot stage is never handed one: the scene of a GPU fails to
// build with kRunOnCallFailed, before the stage is reached, and the same scene on the CPU runs the stage without the
// GPU. The processor check of the stage itself (every array on the processor of the grid, and the processor able to
// run) cannot be reached with a GPU array here, so the GPU half is compiled, not run.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(SaveGridBeforeForces, GpuWithoutAGpu_IsRunOnCallFailed) {
  const std::vector<SnapshotCase> cases = BuildSnapshotCases();
  ASSERT_FALSE(cases.empty());
  const auto inputs = BuildSnapshotInputs(cases.front());
  ASSERT_TRUE(inputs.has_value());
  const auto gpu_scene = BuildSnapshotScene(RunOn::kGpu, cases.front(), *inputs);
  ASSERT_FALSE(gpu_scene.has_value());
  EXPECT_EQ(gpu_scene.error().error, TransferError::kRunOnCallFailed);

  auto cpu_scene = BuildSnapshotScene(RunOn::kCpu, cases.front(), *inputs);
  ASSERT_TRUE(cpu_scene.has_value());
  EXPECT_TRUE(ApplySaveGridBeforeForcesToScene(*cpu_scene).has_value());
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(SaveGridAfterPressure, GpuWithoutAGpu_IsRunOnCallFailed) {
  const std::vector<SnapshotCase> cases = BuildSnapshotCases();
  ASSERT_FALSE(cases.empty());
  const auto found = std::ranges::find_if(cases, [](const SnapshotCase& snapshot_case) {
    return snapshot_case.has_solve;
  });
  ASSERT_NE(found, cases.end());
  const SnapshotCase& solved_case = *found;
  const auto inputs = BuildSnapshotInputs(solved_case);
  ASSERT_TRUE(inputs.has_value());
  const auto gpu_scene = BuildSnapshotScene(RunOn::kGpu, solved_case, *inputs);
  ASSERT_FALSE(gpu_scene.has_value());
  EXPECT_EQ(gpu_scene.error().error, TransferError::kRunOnCallFailed);

  auto cpu_scene = BuildSnapshotScene(RunOn::kCpu, solved_case, *inputs);
  ASSERT_TRUE(cpu_scene.has_value());
  EXPECT_TRUE(ApplySaveGridAfterPressureToScene(*cpu_scene).has_value());
}

}  // namespace
}  // namespace fluidity::transfer
