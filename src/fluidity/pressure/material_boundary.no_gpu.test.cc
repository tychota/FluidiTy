// Needs a build with GPU code on a machine without a usable GPU: label no_gpu. Runs in the CUDA container only.

#include "fluidity/pressure/material_boundary.h"

#include <gtest/gtest.h>

#include <expected>
#include <memory>
#include <span>
#include <vector>

#include "fluidity/base/run_on.h"
#include "fluidity/pressure/liquid_surface.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/testing/material_boundary_scenes.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

// A machine without a GPU holds no GPU array, so FindMaterialBoundaries is never handed one: the scene of a GPU fails
// to build with kRunOnCallFailed, before the call is reached, and the same scene on the CPU runs the call without the
// GPU. The processor check of the call itself (the grid, the buffers and the arrays on one processor, and that
// processor able to run) cannot be reached with a GPU array here, so the GPU half is compiled, not run; the check on
// its own is tested with the processors named (CheckCallIsOnOneProcessor).
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(FindMaterialBoundaries, GpuWithoutAGpu_IsRunOnCallFailed) {
  const std::vector<BoundaryCase> cases = BuildBoundaryCases();
  ASSERT_FALSE(cases.empty());
  const std::expected<std::unique_ptr<BoundaryScene>, PressureFailure> gpu_scene =
      BuildBoundaryScene(RunOn::kGpu, cases.front());
  ASSERT_FALSE(gpu_scene.has_value());
  EXPECT_EQ(gpu_scene.error().error, PressureError::kRunOnCallFailed);

  const std::expected<void, PressureFailure> gpu_check =
      CheckCallIsOnOneProcessor(RunOn::kGpu, RunOn::kGpu, RunOn::kGpu);
  ASSERT_FALSE(gpu_check.has_value());
  EXPECT_EQ(gpu_check.error().error, PressureError::kRunOnCallFailed);

  std::expected<std::unique_ptr<BoundaryScene>, PressureFailure> cpu_scene =
      BuildBoundaryScene(RunOn::kCpu, cases.front());
  ASSERT_TRUE(cpu_scene.has_value());
  const std::expected<std::span<const MaterialBoundary>, PressureFailure> boundaries =
      FindMaterialBoundaries((*cpu_scene)->inputs(cases.front().surface_tension), *(*cpu_scene)->held.buffers);
  ASSERT_TRUE(boundaries.has_value());
  EXPECT_FALSE(boundaries->empty());
}

// The batched layout on a GPU run needs a GPU for its loaded piece and its copies, so the buffers of a machine without
// one are not built: the call that builds them fails with kRunOnCallFailed, before FindMaterialBoundaries is reached.
// So this test pins only the buffer build: any GPU buffers fail the same way without a GPU, batched or not, and the
// batched path of the call itself is compiled, not run.
TEST(FindMaterialBoundaries, BatchedLayoutOnGpuWithoutAGpu_IsRunOnCallFailed) {
  const BufferSizes sizes = {
      .max_cells = 64 * 8,
      .max_face_pieces = 240 * 8,
      .max_corners = 125 * 8,
      .max_air_pockets = 1,
      .max_free_solids = 1,
      .max_free_solid_pushes = 1,
      .size_level_count = 1,
      .max_loaded_blocks = 4,
  };
  const std::expected<PressureBuffersHeld, PressureFailure> held = BuildHeldPressureBuffers(sizes, RunOn::kGpu);
  ASSERT_FALSE(held.has_value());
  EXPECT_EQ(held.error().error, PressureError::kRunOnCallFailed);
}

}  // namespace
}  // namespace fluidity::pressure
