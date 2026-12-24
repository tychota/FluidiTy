// Needs a CUDA GPU: label gpu. Built in the CUDA container, run only on the owner's machine with a GPU.
//
// Runs SolveViscosityAndPressure on the GPU (the equations, the buffers and the solved arrays on the GPU) for a sheared
// channel whose velocity before pressure has flow imbalance in most cells, and compares it with the CPU's solve of the
// same scene (design 06 section 6): each solved velocity within 1e-9 m/s + 1e-7 x the largest speed, each pressure
// within 1e-6 Pa + 1e-6 x the largest pressure, one value at a time; the counts of outer iterations, inner solves and
// inner iterations exactly. The GPU solve is also run twice and must write the same words. A scene with a free solid
// (a term the GPU solve does not have until the coupling task) gives kRunOnCallFailed before any launch, with every
// output untouched and the mark 0. The stack of the joint steps' GPU function is pinned: kJointSolveStackBytes is at
// least what the compiler sized.
//
// The GPU solve gives the push on the solids as the CPU solve does: the same count of entries, each number within the
// velocity bound.

#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <iostream>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/run_on_call.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_solve.h"
#include "fluidity/pressure/testing/gpu_equation_mirror.h"
#include "fluidity/pressure/testing/pressure_scenes.h"
#include "fluidity/viscosity/rate_points.h"
#include "fluidity/viscosity/solve_viscosity_and_pressure.h"
#include "fluidity/viscosity/solve_viscosity_and_pressure_gpu.h"
#include "fluidity/viscosity/testing/gpu_rate_point_mirror.h"
#include "fluidity/viscosity/testing/rate_point_fixture.h"
#include "fluidity/viscosity/testing/viscosity_scenes.h"
#include "fluidity/viscosity/viscosity_error.h"
#include "fluidity/viscosity/viscous_solid_types.h"

namespace fluidity::viscosity {
namespace {

// NOLINTBEGIN(readability-function-cognitive-complexity): a test expands one branch for each EXPECT_ macro.

using testing::GpuRatePointMirror;
using testing::HeldSolvedArrays;
using testing::RatePointFixture;

constexpr double kSentinel = 7.0;  // What the output arrays hold before a call.
constexpr std::uint64_t kStaleMark = 99;  // A mark left by an earlier call.

// One scene on both processors. The rate points' mirror and the equations' mirror are two GPU grids of the same
// version and blocks; the solved arrays of the GPU are bound to the first.
struct TwoProcessors {
  std::unique_ptr<RatePointFixture> fixture;
  std::unique_ptr<HeldSolvedArrays> cpu_solved;
  std::unique_ptr<GpuRatePointMirror> rate_mirror;
  std::unique_ptr<pressure::GpuEquationMirror> equation_mirror;
  std::expected<pressure::PressureEquations, pressure::PressureFailure> gpu_equations =
      std::unexpected(pressure::PressureFailure{});
  std::optional<grid::CellValues<double>> gpu_pressure;
  std::optional<grid::FaceValues<double>> gpu_velocity;
  pressure::SolvedArrays gpu_arrays;
  std::size_t cell_place_count = 0;
  std::size_t face_place_count = 0;
};

// The active cells of a grid on the CPU by cell place: the list that builds the same grid again on the GPU.
std::vector<grid::CellId> FindActiveCells(const grid::StaggeredGrid& cpu_grid) {
  const grid::GridTables tables = cpu_grid.tables(RunOn::kCpu);
  const std::uint32_t cell_places = tables.block_count * static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
  std::vector<grid::CellId> cells;
  for (std::uint32_t place = 0; place < cell_places; ++place) {
    const grid::CellPlaceIndex cell{.value = place};
    if (grid::ComputeIsActiveCellPlace(tables, cell)) {
      cells.push_back(grid::ToCellId(tables, cell));
    }
  }
  return cells;
}

// Sets the velocity before pressure of every solved face to a fixed pseudo-random value of at most 0.005 m/s, and
// rebuilds the equations: a velocity that has flow imbalance in most cells.
bool ApplyDivergentVelocity(RatePointFixture& fixture, std::size_t face_place_count) {
  for (std::size_t place = 0; place < face_place_count; ++place) {
    if (fixture.face_inertia_data()[place] > 0.0) {
      const auto hash = static_cast<std::uint32_t>((place + 1) * 2654435761U);
      fixture.velocity_before_pressure().data()[place] = ((static_cast<double>(hash % 1000U) / 1000.0) - 0.5) * 0.01;
    }
  }
  return testing::ApplyStepStart(fixture, nullptr).has_value();
}

std::unique_ptr<TwoProcessors> BuildTwoProcessors(std::unique_ptr<RatePointFixture> fixture, bool is_divergent) {
  EXPECT_NE(fixture, nullptr);
  if (fixture == nullptr) {
    return nullptr;
  }
  auto both = std::make_unique<TwoProcessors>();
  both->fixture = std::move(fixture);
  RatePointFixture& cpu = *both->fixture;
  const grid::StaggeredGrid& cpu_grid = cpu.staggered_grid();
  both->cell_place_count = std::size_t{cpu_grid.counts().cell_blocks} * grid::kCellPlacesPerBlock;
  both->face_place_count = std::size_t{cpu_grid.counts().cell_blocks} * grid::kFacePlacesPerBlock;
  if (is_divergent && !ApplyDivergentVelocity(cpu, both->face_place_count)) {
    ADD_FAILURE() << "the equations did not rebuild";
    return nullptr;
  }
  both->cpu_solved = testing::BuildHeldSolvedArrays(cpu_grid);
  both->rate_mirror = testing::BuildGpuRatePointMirror(cpu);
  const std::vector<grid::CellId> active_cells = FindActiveCells(cpu_grid);
  const grid::GridInputs grid_inputs = {
      .frame = cpu_grid.tables(RunOn::kCpu).frame,
      .active_cells = active_cells,
      .version = cpu_grid.version(),
  };
  const grid::GridSettings grid_settings = {.max_cell_blocks = cpu_grid.counts().cell_blocks, .run_on = RunOn::kGpu};
  std::expected<grid::TestGrid, grid::GridFailure> equation_grid = grid::BuildTestGrid(grid_inputs, grid_settings);
  EXPECT_TRUE(equation_grid.has_value());
  if (both->cpu_solved == nullptr || both->rate_mirror == nullptr || !equation_grid.has_value()) {
    return nullptr;
  }
  both->equation_mirror =
      pressure::BuildGpuEquationMirror(std::move(*equation_grid), cpu.scene->pressure_scene->inputs());
  EXPECT_NE(both->equation_mirror, nullptr);
  if (both->equation_mirror == nullptr) {
    return nullptr;
  }
  both->gpu_equations =
      pressure::BuildPressureEquations(both->equation_mirror->inputs, *both->equation_mirror->held.buffers);
  EXPECT_TRUE(both->gpu_equations.has_value());
  const std::vector<double> cell_sentinels(both->cell_place_count, kSentinel);
  const std::vector<double> face_sentinels(both->face_place_count, kSentinel);
  both->gpu_pressure = pressure::BuildGpuCellValues<double>(*both->equation_mirror, cell_sentinels);
  both->gpu_velocity = pressure::BuildGpuFaceValues<double>(*both->equation_mirror, face_sentinels);
  EXPECT_TRUE(both->gpu_pressure.has_value() && both->gpu_velocity.has_value());
  if (!both->gpu_equations.has_value() || !both->gpu_pressure.has_value() || !both->gpu_velocity.has_value()) {
    return nullptr;
  }
  both->gpu_arrays = {.pressure = &*both->gpu_pressure, .velocity_after_pressure = &*both->gpu_velocity};
  return both;
}

// The inputs of the call on the GPU: the rate points' mirror, the GPU equations and their buffers, the scene's near
// faces and free solids and blocking faces (CPU memory).
ViscosityInputs BuildGpuInputs(TwoProcessors& both) {
  ViscosityInputs inputs;
  inputs.rate_point_inputs = both.rate_mirror->inputs();
  inputs.rate_point_inputs.face_inertia = nullptr;
  inputs.rate_point_inputs.free_solid_motion_before_pressure = {};
  inputs.rate_point_inputs.velocity_before_pressure = &both.equation_mirror->velocity_before_pressure;
  inputs.rate_point_inputs.material_faces = both.fixture->scene->material_faces;
  inputs.rate_point_inputs.free_solids = both.fixture->scene->free_solids;
  inputs.pressure_equations = &*both.gpu_equations;
  inputs.pressure_buffers = both.equation_mirror->held.buffers.get();
  inputs.blocking_material_faces = both.fixture->scene->blocking_faces;
  return inputs;
}

// What a solve gave and left: the result or failure, the pressure, the velocity and the mark read back.
struct Solved {
  std::expected<ViscosityResult, ViscosityFailure> result = std::unexpected(ViscosityFailure{});
  std::vector<double> pressure;
  std::vector<double> velocity;
  std::uint64_t step_try = 0;
};

Solved SolveOnCpu(TwoProcessors& both, const ViscositySettings& settings) {
  Solved solved;
  pressure::SolvedArrays& outputs = both.cpu_solved->arrays;
  outputs.step_try = kStaleMark;
  solved.result =
      SolveViscosityAndPressure(both.fixture->ToViscosityInputs(), settings, nullptr, both.fixture->buffers(), outputs);
  solved.step_try = outputs.step_try;
  solved.pressure.assign(outputs.pressure->data(), outputs.pressure->data() + both.cell_place_count);
  solved.velocity.assign(
      outputs.velocity_after_pressure->data(),
      outputs.velocity_after_pressure->data() + both.face_place_count
  );
  return solved;
}

void ApplyGpuSentinels(TwoProcessors& both) {
  const std::vector<double> cell_sentinels(both.cell_place_count, kSentinel);
  const std::vector<double> face_sentinels(both.face_place_count, kSentinel);
  if (!both.gpu_pressure.has_value() || !both.gpu_velocity.has_value()) {
    ADD_FAILURE() << "the GPU output arrays are missing";
    return;
  }
  EXPECT_TRUE(WriteBuffer<double>(std::span<const double>(cell_sentinels), both.gpu_pressure->buffer()).has_value());
  EXPECT_TRUE(WriteBuffer<double>(std::span<const double>(face_sentinels), both.gpu_velocity->buffer()).has_value());
  both.gpu_arrays.step_try = kStaleMark;
}

Solved SolveOnGpu(TwoProcessors& both, const ViscositySettings& settings) {
  Solved solved;
  ApplyGpuSentinels(both);
  // The viscosity buffers of the GPU: the rate points' mirror's.
  solved.result =
      SolveViscosityAndPressure(BuildGpuInputs(both), settings, nullptr, *both.rate_mirror->buffers, both.gpu_arrays);
  solved.step_try = both.gpu_arrays.step_try;
  solved.pressure.resize(both.cell_place_count);
  solved.velocity.resize(both.face_place_count);
  if (!both.gpu_pressure.has_value() || !both.gpu_velocity.has_value()) {
    ADD_FAILURE() << "the GPU output arrays are missing";
    return solved;
  }
  EXPECT_TRUE(ReadBuffer<double>(both.gpu_pressure->buffer(), std::span<double>(solved.pressure)).has_value());
  EXPECT_TRUE(ReadBuffer<double>(both.gpu_velocity->buffer(), std::span<double>(solved.velocity)).has_value());
  return solved;
}

std::unique_ptr<RatePointFixture> BuildChannel() {
  testing::ShearChannelSettings settings;
  settings.n = 4;
  settings.top_speed = 1.0;
  settings.profile = [](double height) {
    return height;
  };
  return testing::BuildRatePointFixture(settings);
}

double FindLargestMagnitude(const std::vector<double>& values) {
  double largest = 0.0;
  for (const double value : values) {
    largest = std::max(largest, std::abs(value));
  }
  return largest;
}

TEST(SolveViscosityAndPressure, OnGpu_MatchesCpu) {
  const std::unique_ptr<TwoProcessors> both = BuildTwoProcessors(BuildChannel(), true);
  ASSERT_NE(both, nullptr);
  const ViscositySettings settings;
  const Solved cpu = SolveOnCpu(*both, settings);
  const Solved gpu = SolveOnGpu(*both, settings);
  ASSERT_TRUE(cpu.result.has_value());
  ASSERT_TRUE(gpu.result.has_value()) << "error " << static_cast<int>(gpu.result.error().error);
  EXPECT_GE(cpu.result->velocity_solve_count, 1);
  EXPECT_EQ(gpu.result->pressure_iteration_count, cpu.result->pressure_iteration_count);
  EXPECT_EQ(gpu.result->velocity_solve_count, cpu.result->velocity_solve_count);
  EXPECT_EQ(gpu.result->velocity_iteration_count, cpu.result->velocity_iteration_count);
  ASSERT_EQ(gpu.result->viscous_push_on_solids.size(), cpu.result->viscous_push_on_solids.size());
  for (std::size_t solid = 0; solid < cpu.result->viscous_push_on_solids.size(); ++solid) {
    const ViscousPushOnSolid& cpu_push = cpu.result->viscous_push_on_solids[solid];
    const ViscousPushOnSolid& gpu_push = gpu.result->viscous_push_on_solids[solid];
    EXPECT_NEAR(gpu_push.push.x, cpu_push.push.x, 1.0e-9 + (1.0e-7 * std::abs(cpu_push.push.x)));
    EXPECT_NEAR(gpu_push.push.y, cpu_push.push.y, 1.0e-9 + (1.0e-7 * std::abs(cpu_push.push.y)));
    EXPECT_NEAR(gpu_push.push.z, cpu_push.push.z, 1.0e-9 + (1.0e-7 * std::abs(cpu_push.push.z)));
    EXPECT_NEAR(
        gpu_push.turning_push.x,
        cpu_push.turning_push.x,
        1.0e-9 + (1.0e-7 * std::abs(cpu_push.turning_push.x))
    );
    EXPECT_NEAR(
        gpu_push.turning_push.y,
        cpu_push.turning_push.y,
        1.0e-9 + (1.0e-7 * std::abs(cpu_push.turning_push.y))
    );
    EXPECT_NEAR(
        gpu_push.turning_push.z,
        cpu_push.turning_push.z,
        1.0e-9 + (1.0e-7 * std::abs(cpu_push.turning_push.z))
    );
  }
  EXPECT_EQ(gpu.step_try, cpu.step_try);
  const double velocity_bound = 1.0e-9 + (1.0e-7 * FindLargestMagnitude(cpu.velocity));
  const double pressure_bound = 1.0e-6 + (1.0e-6 * FindLargestMagnitude(cpu.pressure));
  double largest_velocity_difference = 0.0;
  double largest_pressure_difference = 0.0;
  for (std::size_t place = 0; place < cpu.velocity.size(); ++place) {
    const double difference = std::abs(gpu.velocity[place] - cpu.velocity[place]);
    largest_velocity_difference = std::max(largest_velocity_difference, difference);
    EXPECT_LE(difference, velocity_bound) << "face place " << place;
  }
  for (std::size_t place = 0; place < cpu.pressure.size(); ++place) {
    const double difference = std::abs(gpu.pressure[place] - cpu.pressure[place]);
    largest_pressure_difference = std::max(largest_pressure_difference, difference);
    EXPECT_LE(difference, pressure_bound) << "cell place " << place;
  }
  // A difference that is not zero is written, so the hardware run shows it; only one past the bound fails.
  std::cout << "joint solve: largest GPU difference " << largest_velocity_difference << " m/s, "
            << largest_pressure_difference << " Pa\n";
}

TEST(SolveViscosityAndPressure, OnGpuTwice_SameFields) {
  const std::unique_ptr<TwoProcessors> both = BuildTwoProcessors(BuildChannel(), true);
  ASSERT_NE(both, nullptr);
  const ViscositySettings settings;
  const Solved first = SolveOnGpu(*both, settings);
  const Solved second = SolveOnGpu(*both, settings);
  ASSERT_TRUE(first.result.has_value());
  ASSERT_TRUE(second.result.has_value());
  const auto to_words = [](const std::vector<double>& values) {
    std::vector<std::uint64_t> words;
    words.reserve(values.size());
    for (const double value : values) {
      words.push_back(std::bit_cast<std::uint64_t>(value));
    }
    return words;
  };
  EXPECT_EQ(to_words(first.pressure), to_words(second.pressure));
  EXPECT_EQ(to_words(first.velocity), to_words(second.velocity));
  EXPECT_EQ(first.result->velocity_iteration_count, second.result->velocity_iteration_count);
}

// A scene with a free solid: the GPU solve has no free solid term until the coupling task, so the call stops before any
// launch, with every output as the caller left it and the mark 0 (the call sets the mark to 0 first).
TEST(SolveViscosityAndPressure, OnGpuWithAFreeSolid_IsRunOnCallFailedWithOutputsUntouched) {
  const testing::FloatingCubeSettings settings = {
      .domain = {.x = 0.08, .y = 0.08, .z = 0.08},
      .w = 0.01,
      .cube = {.centre = {.x = 0.05, .y = 0.05, .z = 0.05}, .side = 0.02},
      .densities = {.liquid = 1400.0, .cube = 2800.0},
      .viscosity = 1.0,
      .gravity = 0.0,
  };
  const std::unique_ptr<TwoProcessors> both = BuildTwoProcessors(testing::BuildRatePointFixture(settings), false);
  ASSERT_NE(both, nullptr);
  ASSERT_FALSE(both->fixture->scene->free_solids.empty());
  const Solved gpu = SolveOnGpu(*both, ViscositySettings{});
  ASSERT_FALSE(gpu.result.has_value());
  EXPECT_EQ(gpu.result.error().error, ViscosityError::kRunOnCallFailed);
  EXPECT_EQ(gpu.step_try, 0U);
  EXPECT_TRUE(std::ranges::all_of(gpu.pressure, [](double value) {
    return value == kSentinel;
  }));
  EXPECT_TRUE(std::ranges::all_of(gpu.velocity, [](double value) {
    return value == kSentinel;
  }));
}

// kJointSolveStackBytes is 512, measured with ptxas for sm_86, sm_89 and sm_120; the function keeps at most the
// constant.
TEST(ReadJointSolveStackOnGpu, StackOfTheJointSteps_IsWithinTheConstant) {
  std::uint64_t largest_bytes = 0;
  ASSERT_EQ(ReadJointSolveStackOnGpu(&largest_bytes), RunOnCallStatus::kDone);
  std::cout << "Joint solve: the GPU function keeps " << largest_bytes << " bytes per thread\n";
  EXPECT_LE(largest_bytes, kJointSolveStackBytes);
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::viscosity
