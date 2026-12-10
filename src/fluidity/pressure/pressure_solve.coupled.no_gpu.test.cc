// Needs a build with GPU code on a machine without a usable GPU: label no_gpu. Runs in the CUDA container only.

#include "fluidity/pressure/pressure_solve.h"

#include <gtest/gtest.h>

#include <expected>
#include <memory>
#include <span>
#include <vector>

#include "fluidity/base/run_on.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_ladder.h"
#include "fluidity/pressure/testing/coupled_scenes.h"
#include "fluidity/pressure/testing/held_values.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

// clang-tidy: a test expands one branch for each EXPECT_ macro, so a loop of checks counts as complex.
// NOLINTBEGIN(readability-function-cognitive-complexity)

// A machine without a GPU holds no GPU array, so the build, the ladder and the solve of equations that hold blocking
// material faces and sealed gas blobs are never handed one: the grid of a coupled scene and the buffers with room for
// its faces and blobs fail to build on the GPU with kRunOnCallFailed before a call is reached, and the same scenes on
// the CPU build, build the ladder and solve in a build with GPU code (the GPU branches of the three calls are compiled,
// not run). The coupled GPU forms run in tests/pressure/coupled_solve_on_gpu.test.cc on the owner's machine.
TEST(PressureSolve, CoupledOnGpuWithoutAGpu_IsRunOnCallFailed) {
  BufferSizes sizes = {
      .max_cells = 64,
      .max_face_pieces = 240,
      .max_corners = 125,
      .max_air_pockets = 1,
      .max_free_solids = 1,
      .max_free_solid_pushes = 64,
  };
  sizes.max_blocking_material_faces = 5;
  sizes.max_sealed_gas_blobs = 2;
  const std::expected<PressureBuffersHeld, PressureFailure> gpu_buffers = BuildHeldPressureBuffers(sizes, RunOn::kGpu);
  ASSERT_FALSE(gpu_buffers.has_value());
  EXPECT_EQ(gpu_buffers.error().error, PressureError::kRunOnCallFailed);

  const std::vector<std::unique_ptr<CoupledScene>> scenes = BuildCoupledScenes();
  ASSERT_EQ(scenes.size(), 6U);
  const SolveSettings settings;
  for (const std::unique_ptr<CoupledScene>& coupled : scenes) {
    const std::expected<grid::TestGrid, grid::GridFailure> gpu_grid =
        BuildBoxGrid(RunOn::kGpu, {.x = 0.0, .y = 0.0, .z = 0.0}, coupled->scene().cell_width, coupled->cell_count);
    ASSERT_FALSE(gpu_grid.has_value()) << coupled->name;
    EXPECT_EQ(gpu_grid.error().error, grid::GridError::kRunOnCallFailed) << coupled->name;

    PressureBuffers& buffers = *coupled->scene().held.buffers;
    const std::expected<PressureEquations, PressureFailure> equations =
        BuildPressureEquations(coupled->inputs(), buffers);
    ASSERT_TRUE(equations.has_value()) << coupled->name;
    EXPECT_TRUE(BuildPressureLadder(*equations, nullptr, buffers).has_value()) << coupled->name;
    const grid::StaggeredGrid& staggered_grid = coupled->scene().test_grid.grid;
    auto pressure = BuildHeldCellValues<double>(staggered_grid, 0.0);
    auto velocity = BuildHeldFaceValues<double>(staggered_grid, 0.0);
    ASSERT_TRUE(pressure.has_value() && velocity.has_value()) << coupled->name;
    std::vector<double> material_velocity(equations->blocking_material_face_count, 0.0);
    std::vector<double> gas_pressure(equations->sealed_gas_blob_count, 0.0);
    SolvedArrays outputs = {
        .pressure = &pressure->values,
        .velocity_after_pressure = &velocity->values,
        .blocking_material_velocity_after_pressure = std::span<double>(material_velocity),
        .sealed_gas_pressure = std::span<double>(gas_pressure),
    };
    EXPECT_TRUE(SolvePressure(*equations, settings, nullptr, outputs, buffers).has_value()) << coupled->name;
  }
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::pressure
