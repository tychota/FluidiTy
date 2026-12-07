// Needs a build with GPU code on a machine without a usable GPU: label no_gpu. Runs in the CUDA container only.

#include "fluidity/pressure/coupled_solve_pieces.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <expected>
#include <memory>

#include "fluidity/base/run_on.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/pressure/flow_imbalance.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_equations_steps.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_solve.h"
#include "fluidity/pressure/solve_pieces_steps.h"
#include "fluidity/pressure/testing/held_values.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

// clang-tidy: a test expands one branch for each EXPECT_ macro, so a loop of checks counts as complex.
// NOLINTBEGIN(readability-function-cognitive-complexity)

// A machine without a GPU holds no GPU array, so the pieces are never handed one: the scenes of a GPU fail to build
// with kRunOnCallFailed before a piece is reached, and the same scene on the CPU runs every piece in a build with GPU
// code. The GPU half of the pieces is compiled, not run (the GPU test copies a scene to the GPU:
// tests/pressure/solve_pieces_on_gpu.test.cc). What can be reached here is the check that comes before the GPU half:
// equations whose record says GPU, beside arrays on the CPU, are not on one processor, so every piece returns
// kRunOnCallFailed before it touches an array. The record is a copy of a CPU build's record with its processor changed,
// so no GPU memory is read.
TEST(SolvePieces, GpuWithoutAGpu_IsRunOnCallFailed) {
  const std::expected<std::unique_ptr<EquationScene>, PressureFailure> gpu_scene =
      BuildMixedSizeScene(RunOn::kGpu, {.x = 4, .y = 4, .z = 4}, 0.0);
  ASSERT_FALSE(gpu_scene.has_value());
  EXPECT_EQ(gpu_scene.error().error, PressureError::kRunOnCallFailed);

  std::expected<std::unique_ptr<EquationScene>, PressureFailure> cpu_scene =
      BuildMixedSizeScene(RunOn::kCpu, {.x = 4, .y = 4, .z = 4}, 0.0);
  ASSERT_TRUE(cpu_scene.has_value());
  EquationScene& scene = **cpu_scene;
  const std::expected<PressureEquations, PressureFailure> built =
      BuildPressureEquations(scene.inputs(), *scene.held.buffers);
  ASSERT_TRUE(built.has_value());
  const grid::StaggeredGrid& staggered_grid = scene.test_grid.grid;

  auto pressure = BuildHeldCellValues<double>(staggered_grid, 1.0);
  auto cell_values = BuildHeldCellValues<double>(staggered_grid, 0.0);
  auto velocity = BuildHeldFaceValues<double>(staggered_grid, 0.0);
  auto face_values = BuildHeldFaceValues<double>(staggered_grid, 0.0);
  auto was_solved = BuildHeldFaceValues<std::uint8_t>(staggered_grid, std::uint8_t{0});
  auto cell_was_solved = BuildHeldCellValues<std::uint8_t>(staggered_grid, std::uint8_t{0});
  ASSERT_TRUE(pressure.has_value() && cell_values.has_value() && velocity.has_value() && face_values.has_value());
  ASSERT_TRUE(was_solved.has_value() && cell_was_solved.has_value());

  // The pieces run on the CPU in a build with GPU code.
  EXPECT_TRUE(ComputeFaceInertia(*built, face_values->values).has_value());
  EXPECT_TRUE(ComputeFlowImbalance(*built, velocity->values, cell_values->values).has_value());

  // The same equations with a record that says GPU, beside CPU arrays.
  EquationArrays gpu_record = *built->arrays;
  gpu_record.run_on = RunOn::kGpu;
  PressureEquations gpu_equations = *built;
  gpu_equations.arrays = &gpu_record;
  PressureBuffers& buffers = *scene.held.buffers;
  const SolveSettings settings;
  const auto expect_run_on_call_failed = [](const std::expected<void, PressureFailure>& done) {
    ASSERT_FALSE(done.has_value());
    EXPECT_EQ(done.error().error, PressureError::kRunOnCallFailed);
  };
  expect_run_on_call_failed(ComputeFaceInertia(gpu_equations, face_values->values));
  expect_run_on_call_failed(ComputePressurePush(gpu_equations, pressure->values, face_values->values));
  expect_run_on_call_failed(
      ComputePressurePush(gpu_equations, pressure->values, GivenTerms::kLeftOut, face_values->values)
  );
  expect_run_on_call_failed(ApplyPressure(gpu_equations, pressure->values, face_values->values));
  expect_run_on_call_failed(ComputeFlowImbalance(gpu_equations, velocity->values, cell_values->values));
  expect_run_on_call_failed(
      ComputeVolumeError(gpu_equations, pressure->values, velocity->values, GivenTerms::kIncluded, cell_values->values)
  );
  expect_run_on_call_failed(ComputeOwnWeight(gpu_equations, nullptr, cell_values->values));
  expect_run_on_call_failed(ComputeStartPressure(gpu_equations, cell_values->values));
  expect_run_on_call_failed(ComputeWasSolved(gpu_equations, was_solved->values, cell_was_solved->values));
  expect_run_on_call_failed(ApplyZeroMeanToSealedBlobs(gpu_equations, cell_values->values, buffers));
  expect_run_on_call_failed(ApplyPressureOffset(gpu_equations, cell_values->values, buffers));
  const std::expected<FlowImbalanceReport, PressureFailure> report =
      CheckFlowImbalance(gpu_equations, pressure->values, velocity->values, settings, buffers);
  ASSERT_FALSE(report.has_value());
  EXPECT_EQ(report.error().error, PressureError::kRunOnCallFailed);
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::pressure
