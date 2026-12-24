// Needs a CUDA GPU: label gpu. Built in the CUDA container, run only on the owner's machine with a GPU.
//
// Runs SolveViscosityAndPressure on the GPU (the equations, the buffers and the solved arrays on the GPU) for a sheared
// channel whose velocity before pressure has flow imbalance in most cells, and compares it with the CPU's solve of the
// same scene (design 06 section 6): each solved velocity within 1e-9 m/s + 1e-7 x the largest speed, each pressure
// within 1e-6 Pa + 1e-6 x the largest pressure, one value at a time; the counts of outer iterations, inner solves and
// inner iterations exactly. The GPU solve is also run twice and must write the same words.
//
// The coupling terms are run on the GPU too, each scene against the CPU: a free cube, two free cubes (the 6 x 6 blocks
// and the sums of two solids), the coupled terms scene (a sealed blob, a near face over a blocking face, a free plate
// with its solid point coefficients), a layer of springs (near faces over blocking faces) and a gas column (blobs).
// Each value of the coupling outputs is compared on its own: the blobs' pressure within the pressure bound, the
// blocking faces' and near faces' velocities, the free solids' motion and the viscous push on each solid within 1e-9 +
// 1e-7 x the largest magnitude of its array (the push: of its own value). The solve counts are equal exactly.
//
// The stack of the joint steps' GPU function is pinned: kJointSolveStackBytes is at least what the compiler sized.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <iostream>
#include <memory>
#include <optional>
#include <span>
#include <string>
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
  // The coupling spans of the GPU's solve: CPU memory that the call writes by copies at its end (the blobs' pressure,
  // the blocking faces' velocity, the near faces' w and the free solids' motion), over the vectors of `gpu_held`.
  std::unique_ptr<testing::HeldSolvedArrays> gpu_held;
  pressure::SolvedArrays gpu_arrays;
  ViscousCouplingArrays gpu_extra;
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
  both->cpu_solved = testing::BuildHeldSolvedArrays(cpu);
  both->gpu_held = testing::BuildHeldSolvedArrays(cpu);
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
  if (both->cpu_solved == nullptr || both->gpu_held == nullptr || both->rate_mirror == nullptr
      || !equation_grid.has_value()) {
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
  both->gpu_arrays = both->gpu_held->arrays;
  both->gpu_arrays.pressure = &*both->gpu_pressure;
  both->gpu_arrays.velocity_after_pressure = &*both->gpu_velocity;
  both->gpu_extra = both->gpu_held->extra;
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
  // What the call wrote to the coupling spans: the blobs' q, the blocking faces' velocity, the near faces' w and the
  // free solids' motion.
  std::vector<double> sealed_gas_pressure;
  std::vector<double> blocking_velocity;
  std::vector<double> near_face_velocity;
  std::vector<double> free_solid_motion;
  std::vector<ViscousPushOnSolid> push;
};

// Copies what a call wrote to its coupling spans, and its push, into `solved`.
void ReadCouplingOutputs(const pressure::SolvedArrays& outputs, const ViscousCouplingArrays& extra, Solved& solved) {
  solved.sealed_gas_pressure.assign(outputs.sealed_gas_pressure.begin(), outputs.sealed_gas_pressure.end());
  solved.blocking_velocity.assign(
      outputs.blocking_material_velocity_after_pressure.begin(),
      outputs.blocking_material_velocity_after_pressure.end()
  );
  solved.near_face_velocity.assign(
      extra.material_face_velocity_after_solve.begin(),
      extra.material_face_velocity_after_solve.end()
  );
  solved.free_solid_motion.assign(extra.free_solid_motion.begin(), extra.free_solid_motion.end());
  if (solved.result.has_value()) {
    solved.push.assign(solved.result->viscous_push_on_solids.begin(), solved.result->viscous_push_on_solids.end());
  }
}

Solved SolveOnCpu(TwoProcessors& both, const ViscositySettings& settings) {
  Solved solved;
  pressure::SolvedArrays& outputs = both.cpu_solved->arrays;
  outputs.step_try = kStaleMark;
  solved.result = SolveViscosityAndPressure(
      both.fixture->ToViscosityInputs(),
      settings,
      nullptr,
      both.fixture->buffers(),
      outputs,
      both.cpu_solved->extra
  );
  solved.step_try = outputs.step_try;
  ReadCouplingOutputs(outputs, both.cpu_solved->extra, solved);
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
  // The coupling spans start at the sentinel too, so a value the call does not write shows.
  std::ranges::fill(both.gpu_held->sealed_gas_pressure, kSentinel);
  std::ranges::fill(both.gpu_held->blocking_material_velocity, kSentinel);
  std::ranges::fill(both.gpu_held->material_face_velocity, kSentinel);
  std::ranges::fill(both.gpu_held->free_solid_motion, kSentinel);
}

Solved SolveOnGpu(TwoProcessors& both, const ViscositySettings& settings) {
  Solved solved;
  ApplyGpuSentinels(both);
  // The viscosity buffers of the GPU: the rate points' mirror's.
  solved.result = SolveViscosityAndPressure(
      BuildGpuInputs(both),
      settings,
      nullptr,
      *both.rate_mirror->buffers,
      both.gpu_arrays,
      both.gpu_extra
  );
  solved.step_try = both.gpu_arrays.step_try;
  ReadCouplingOutputs(both.gpu_arrays, both.gpu_extra, solved);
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

// Checks each value of `gpu` against `cpu` within 1e-9 + 1e-7 x the largest magnitude of the CPU's array `name`
// (`relative_scale` 1e-7 for velocities and 1e-6 for pressures, `absolute` 1e-9 and 1e-6), one value at a time, and
// gives the largest difference.
double CheckValuesWithinBound(
    const std::vector<double>& cpu_values,
    const std::vector<double>& gpu_values,
    const char* name,
    double absolute,
    double relative
) {
  EXPECT_EQ(gpu_values.size(), cpu_values.size()) << name;
  if (gpu_values.size() != cpu_values.size()) {
    return 0.0;
  }
  const double bound = absolute + (relative * FindLargestMagnitude(cpu_values));
  double largest_difference = 0.0;
  for (std::size_t index = 0; index < cpu_values.size(); ++index) {
    const double difference = std::abs(gpu_values[index] - cpu_values[index]);
    largest_difference = std::max(largest_difference, difference);
    EXPECT_LE(difference, bound) << name << " " << index;
  }
  return largest_difference;
}

// Checks the push on each solid: the same count of entries, each of the six numbers within 1e-9 + 1e-7 x its own CPU
// value.
void CheckPushMatches(
    const std::vector<ViscousPushOnSolid>& cpu_push,
    const std::vector<ViscousPushOnSolid>& gpu_push
) {
  ASSERT_EQ(gpu_push.size(), cpu_push.size());
  for (std::size_t solid = 0; solid < cpu_push.size(); ++solid) {
    const std::array<double, 6> cpu_numbers = {
        cpu_push[solid].push.x,
        cpu_push[solid].push.y,
        cpu_push[solid].push.z,
        cpu_push[solid].turning_push.x,
        cpu_push[solid].turning_push.y,
        cpu_push[solid].turning_push.z,
    };
    const std::array<double, 6> gpu_numbers = {
        gpu_push[solid].push.x,
        gpu_push[solid].push.y,
        gpu_push[solid].push.z,
        gpu_push[solid].turning_push.x,
        gpu_push[solid].turning_push.y,
        gpu_push[solid].turning_push.z,
    };
    for (std::size_t number = 0; number < cpu_numbers.size(); ++number) {
      EXPECT_NEAR(gpu_numbers[number], cpu_numbers[number], 1.0e-9 + (1.0e-7 * std::abs(cpu_numbers[number])))
          << "solid " << solid << " number " << number;
    }
  }
}

// Solves the scene on both processors and compares the counts exactly and every value at the section 6 bound; the
// largest differences are written, so the hardware run shows a difference that is not zero.
void CheckSceneOnGpuMatchesCpu(TwoProcessors& both, const std::string& name) {
  const ViscositySettings settings;
  const Solved cpu = SolveOnCpu(both, settings);
  const Solved gpu = SolveOnGpu(both, settings);
  ASSERT_TRUE(cpu.result.has_value()) << name << " CPU error " << static_cast<int>(cpu.result.error().error);
  ASSERT_TRUE(gpu.result.has_value()) << name << " GPU error " << static_cast<int>(gpu.result.error().error);
  EXPECT_GE(cpu.result->velocity_solve_count, 1);
  EXPECT_EQ(gpu.result->pressure_iteration_count, cpu.result->pressure_iteration_count) << name;
  EXPECT_EQ(gpu.result->velocity_solve_count, cpu.result->velocity_solve_count) << name;
  EXPECT_EQ(gpu.result->velocity_iteration_count, cpu.result->velocity_iteration_count) << name;
  EXPECT_EQ(gpu.step_try, cpu.step_try) << name;
  CheckPushMatches(cpu.push, gpu.push);
  const double largest_velocity_difference = CheckValuesWithinBound(cpu.velocity, gpu.velocity, "velocity", 1e-9, 1e-7);
  const double largest_pressure_difference = CheckValuesWithinBound(cpu.pressure, gpu.pressure, "pressure", 1e-6, 1e-6);
  const double largest_blob_difference =
      CheckValuesWithinBound(cpu.sealed_gas_pressure, gpu.sealed_gas_pressure, "blob pressure", 1e-6, 1e-6);
  const double largest_blocking_difference =
      CheckValuesWithinBound(cpu.blocking_velocity, gpu.blocking_velocity, "blocking face velocity", 1e-9, 1e-7);
  const double largest_near_face_difference =
      CheckValuesWithinBound(cpu.near_face_velocity, gpu.near_face_velocity, "near face velocity", 1e-9, 1e-7);
  const double largest_motion_difference =
      CheckValuesWithinBound(cpu.free_solid_motion, gpu.free_solid_motion, "free solid motion", 1e-9, 1e-7);
  // A difference that is not zero is written, so the hardware run shows it; only one past the bound fails.
  std::cout << name << ": outer " << cpu.result->pressure_iteration_count << ", inner solves "
            << cpu.result->velocity_solve_count << ", inner iterations " << cpu.result->velocity_iteration_count
            << "; largest GPU difference " << largest_velocity_difference << " m/s, " << largest_pressure_difference
            << " Pa, blobs " << largest_blob_difference << " Pa, blocking faces " << largest_blocking_difference
            << " m/s, near faces " << largest_near_face_difference << " m/s, free solids " << largest_motion_difference
            << "\n";
}

// The words of every value a call wrote, for the comparison of two calls.
std::vector<std::uint64_t> ToWords(const Solved& solved) {
  std::vector<std::uint64_t> words;
  for (const std::vector<double>* values : {
           &solved.pressure,
           &solved.velocity,
           &solved.sealed_gas_pressure,
           &solved.blocking_velocity,
           &solved.near_face_velocity,
           &solved.free_solid_motion,
       }) {
    for (const double value : *values) {
      words.push_back(std::bit_cast<std::uint64_t>(value));
    }
  }
  for (const ViscousPushOnSolid& push : solved.push) {
    for (const double value :
         {push.push.x, push.push.y, push.push.z, push.turning_push.x, push.turning_push.y, push.turning_push.z}) {
      words.push_back(std::bit_cast<std::uint64_t>(value));
    }
  }
  return words;
}

// The same scene solved twice on the GPU gives the same words, coupling outputs and push included.
void CheckSceneOnGpuTwiceGivesTheSameWords(TwoProcessors& both) {
  const ViscositySettings settings;
  const Solved first = SolveOnGpu(both, settings);
  const Solved second = SolveOnGpu(both, settings);
  ASSERT_TRUE(first.result.has_value());
  ASSERT_TRUE(second.result.has_value());
  EXPECT_EQ(ToWords(first), ToWords(second));
  EXPECT_EQ(first.result->velocity_iteration_count, second.result->velocity_iteration_count);
}

TEST(SolveViscosityAndPressure, OnGpu_MatchesCpu) {
  const std::unique_ptr<TwoProcessors> both = BuildTwoProcessors(BuildChannel(), true);
  ASSERT_NE(both, nullptr);
  CheckSceneOnGpuMatchesCpu(*both, "channel");
}

TEST(SolveViscosityAndPressure, OnGpuTwice_SameFields) {
  const std::unique_ptr<TwoProcessors> both = BuildTwoProcessors(BuildChannel(), true);
  ASSERT_NE(both, nullptr);
  CheckSceneOnGpuTwiceGivesTheSameWords(*both);
}

// A free cube in a closed box of liquid: a free solid with its 6 x 6 block, its solid point coefficients, its push and
// the motion it is solved to.
testing::FloatingCubeSettings BuildFreeCubeSettings() {
  return {
      .domain = {.x = 0.08, .y = 0.08, .z = 0.08},
      .w = 0.01,
      .cube = {.centre = {.x = 0.05, .y = 0.05, .z = 0.05}, .side = 0.02},
      .densities = {.liquid = 1400.0, .cube = 2800.0},
      .viscosity = 1.0,
      .gravity = 0.0,
  };
}

TEST(SolveViscosityAndPressure, OnGpuWithAFreeSolid_MatchesCpu) {
  const std::unique_ptr<TwoProcessors> both =
      BuildTwoProcessors(testing::BuildRatePointFixture(BuildFreeCubeSettings()), false);
  ASSERT_NE(both, nullptr);
  ASSERT_FALSE(both->fixture->scene->free_solids.empty());
  CheckSceneOnGpuMatchesCpu(*both, "free cube");
}

// Two free cubes: two 6 x 6 blocks, and each solid's partials summed over the cell blocks in block order.
TEST(SolveViscosityAndPressure, OnGpuWithTwoFreeSolids_MatchesCpu) {
  const std::unique_ptr<TwoProcessors> both =
      BuildTwoProcessors(testing::BuildRatePointFixture(testing::BuildTwoFreeBoxesSettings()), false);
  ASSERT_NE(both, nullptr);
  ASSERT_EQ(both->fixture->scene->free_solids.size(), 2U);
  CheckSceneOnGpuMatchesCpu(*both, "two free cubes");
}

TEST(SolveViscosityAndPressure, OnGpuWithTwoFreeSolidsTwice_SameFields) {
  const std::unique_ptr<TwoProcessors> both =
      BuildTwoProcessors(testing::BuildRatePointFixture(testing::BuildTwoFreeBoxesSettings()), false);
  ASSERT_NE(both, nullptr);
  CheckSceneOnGpuTwiceGivesTheSameWords(*both);
}

// A sealed blob, a near face with its blocking face and a free plate with its solid point coefficients.
TEST(SolveViscosityAndPressure, OnGpuWithTheCoupledTerms_MatchesCpu) {
  const std::unique_ptr<TwoProcessors> both =
      BuildTwoProcessors(testing::BuildRatePointFixture(testing::CoupledTermsSceneSettings{}), false);
  ASSERT_NE(both, nullptr);
  ASSERT_FALSE(both->fixture->scene->blocking_faces.empty());
  ASSERT_FALSE(both->fixture->scene->sealed_gas_blobs.empty());
  CheckSceneOnGpuMatchesCpu(*both, "coupled terms");
}

TEST(SolveViscosityAndPressure, OnGpuWithTheCoupledTermsTwice_SameFields) {
  const std::unique_ptr<TwoProcessors> both =
      BuildTwoProcessors(testing::BuildRatePointFixture(testing::CoupledTermsSceneSettings{}), false);
  ASSERT_NE(both, nullptr);
  CheckSceneOnGpuTwiceGivesTheSameWords(*both);
}

// Near faces over blocking faces: a layer of springs under water.
TEST(SolveViscosityAndPressure, OnGpuWithNearFaces_MatchesCpu) {
  const std::unique_ptr<TwoProcessors> both =
      BuildTwoProcessors(testing::BuildRatePointFixture(testing::SpringyLayerSettings{.viscosity = 1.0}), false);
  ASSERT_NE(both, nullptr);
  ASSERT_FALSE(both->fixture->scene->material_faces.empty());
  CheckSceneOnGpuMatchesCpu(*both, "springy layer");
}

// Sealed gas blobs: the blob entries of the dots, the direction and the move.
TEST(SolveViscosityAndPressure, OnGpuWithABlob_MatchesCpu) {
  const std::unique_ptr<TwoProcessors> both = BuildTwoProcessors(
      testing::BuildRatePointFixture(
          testing::GasColumnSettings{.viscosity = 0.1, .blob_pressure_above_atmosphere = 3.0, .heat_volume_rate = 2e-6}
      ),
      false
  );
  ASSERT_NE(both, nullptr);
  ASSERT_FALSE(both->fixture->scene->sealed_gas_blobs.empty());
  CheckSceneOnGpuMatchesCpu(*both, "gas column");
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
