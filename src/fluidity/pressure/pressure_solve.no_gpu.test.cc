// Needs a build with GPU code on a machine without a usable GPU: label no_gpu. Runs in the CUDA container only.

#include "fluidity/pressure/pressure_solve.h"

#include <gtest/gtest.h>

#include <expected>
#include <memory>

#include "fluidity/base/run_on.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/testing/held_values.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

// A machine without a GPU holds no GPU array, so SolvePressure is never handed GPU buffers: the buffers on the GPU fail
// to build with kRunOnCallFailed before the call is reached, and the same scene on the CPU solves in a build with GPU
// code (the GPU branch of the solve is compiled, not run). The processor check of the call itself (kRunOnCallFailed for
// buffers or arrays that are not on one processor) cannot be reached with GPU buffers here.
TEST(PressureSolve, GpuWithoutAGpu_IsRunOnCallFailed) {
  const BufferSizes sizes = {
      .max_cells = 64,
      .max_face_pieces = 240,
      .max_corners = 125,
      .max_air_pockets = 1,
      .max_free_solids = 1,
      .max_free_solid_pushes = 64,
  };
  const std::expected<PressureBuffersHeld, PressureFailure> gpu_buffers = BuildHeldPressureBuffers(sizes, RunOn::kGpu);
  ASSERT_FALSE(gpu_buffers.has_value());
  EXPECT_EQ(gpu_buffers.error().error, PressureError::kRunOnCallFailed);

  auto scene = BuildHydrostaticColumn(RunOn::kCpu, 4);
  ASSERT_TRUE(scene.has_value());
  const std::expected<PressureEquations, PressureFailure> equations =
      BuildPressureEquations((*scene)->inputs(), *(*scene)->held.buffers);
  ASSERT_TRUE(equations.has_value());
  auto pressure = BuildHeldCellValues<double>((*scene)->test_grid.grid, 0.0);
  auto velocity = BuildHeldFaceValues<double>((*scene)->test_grid.grid, 0.0);
  ASSERT_TRUE(pressure.has_value() && velocity.has_value());
  const SolveSettings settings;
  SolvedArrays outputs = {.pressure = &pressure->values, .velocity_after_pressure = &velocity->values};
  const std::expected<SolveResult, PressureFailure> solved =
      SolvePressure(*equations, settings, nullptr, outputs, *(*scene)->held.buffers);
  EXPECT_TRUE(solved.has_value());
}

// The batched layout on a GPU run: SolvePressure and every other pressure pass return kRunOnCallFailed before they
// touch an output (the GPU form streams and comes in a later module), except FindMaterialBoundaries, which runs on the
// loaded piece. A machine without a GPU cannot hold the buffers of that layout: the loaded piece and the copies need
// GPU memory, so the build of the buffers fails with kRunOnCallFailed before any pass is reached. This test therefore
// pins only the buffer build, and fakes nothing: any GPU buffers fail the same way here, batched or not, and the check
// of each pass for the batched layout on a GPU run is compiled, not run (the same reason as for the batched copies in
// solve_batches.no_gpu.test.cc). The same sizes on the CPU build and give a batched solve.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(PressureSolve, BatchedLayoutOnGpuWithoutAGpu_BuffersAreRunOnCallFailed) {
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
  const std::expected<PressureBuffersHeld, PressureFailure> gpu_held = BuildHeldPressureBuffers(sizes, RunOn::kGpu);
  ASSERT_FALSE(gpu_held.has_value());
  EXPECT_EQ(gpu_held.error().error, PressureError::kRunOnCallFailed);

  const std::expected<PressureBuffersHeld, PressureFailure> cpu_held = BuildHeldPressureBuffers(sizes, RunOn::kCpu);
  ASSERT_TRUE(cpu_held.has_value());
  EXPECT_NE(FindSolveBatches(*cpu_held->buffers), nullptr);
}

}  // namespace
}  // namespace fluidity::pressure
