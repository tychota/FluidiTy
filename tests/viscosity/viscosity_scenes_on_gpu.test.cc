// Needs a CUDA GPU: label gpu. Built in the CUDA container, run only on the owner's machine with a GPU.
//
// The viscosity scenes, run for many steps on the GPU (testing/gpu_scene_run.h: each step starts the held scene on the
// CPU, builds the equations on the GPU and calls SolveViscosityAndPressure there). Two kinds of test:
//
// 1. The scenes at the size of the CPU tests, each run on both processors: the two-viscosity shear channel, the
//    settling cube and the settling sphere. Each step's solved velocity must be within 1e-9 m/s + 1e-7 x the largest
//    speed of the CPU's, its pressure within 1e-6 Pa + 1e-6 x the largest pressure, and the free solids' motion within
//    the velocity bound, one value at a time; the counts of the first step are equal exactly, and the counts of every
//    step are printed with the largest differences, since the two runs may part by the solve tolerance after the first
//    step. The viscous push on each solid is compared too, the force and the turning push each against its own largest
//    value, at the velocity's relative bound times kPushToleranceFactor (a push is more sensitive to the velocity). The
//    sphere's drag target uses the force, so this backs it. None of the three scenes turns, so the turning push is
//    compared where it is about zero: the cylinder's torque target has no CPU comparison.
//
// 2. The design sizes that the CPU tests do not reach, on the GPU alone, each against the bound of its design test:
//    - CubeSettlingInSyrup_StokesLinearity and NearWallCorrectedStokes at cells of 2.5 mm in the box
//      0.12 x 0.12 x 0.2 m (48 x 48 x 80 cells, the cube 8 cells across, 184,320 cells), steps of 5 ms, 80 steps
//      (0.4 s), the speed the mean over steps 71 to 80: the speed ratio is 1 / 2 for a doubled viscosity (2 %) and,
//      for the cube of the design's 4200 kg/m3, the ratio of the net weights with the discrete buoyancy, 2625 / 1225 =
//      2.143 (3 %); the speed of the first run lies in [0.7, 1.2] x 0.02405 m/s (Stokes with the shape factor 1.08 and
//      Faxen's correction 0.5529; a bound). The step of 5 ms keeps the inner bound 12 sqrt(1 + 24 N) at 141
//      for 10 Pa s and at 199 for 20 Pa s, under the limit of 256.
//    - SettlingSphere at the box of 0.2 m and cells of 4 mm (50^3 cells), steps of 2 ms, 40 steps: the drag, the mean
//      over steps 20 to 40 of the pressure push less the push of the hydrostatic field plus the viscous push, equals
//      the net weight 4.1092e-3 N within 2 %, and the speed, the same mean, lies in [U_Stokes / 1.4, U_Stokes] with
//      U_Stokes = 2.180e-3 m/s.
//    - RotatingCylinder at the height of 0.1 m (40 x 40 x 20 cells of 5 mm), steps of 10 ms, 10 steps from the
//      Taylor-Couette flow: the turning push over the step is -4.18879e-3 N m within 10 %.
//    Every run prints its outer and inner iteration counts and its seconds.
//
// The CPU forms of the sphere and of the cylinder are known open (docs/known-open-physics.md). The sphere's drag misses
// by the discrete buoyancy: each cell pushes the sphere with the pressure of its centre over its piece of the surface,
// an error of the first order in the cell width over the radius, so the hydrostatic push H is 3.3 % low at 4 mm, and
// the target of 2 % on the drag is 0.2 % on that push. The drag the test forms is m g less H, so an H 3.3 % low makes
// it about 33 % high, and the sphere, pushed by that larger net force, may pass U_Stokes. The cylinder's solve does not
// converge: the fit accepts four positions within 0.006 cell widths of one plane, where the cut faces' open centres sit
// just off the lattice, their coefficients reach 825 / w, and the inner solve does not finish in 256 iterations. These
// two tests keep the design's bounds, so the GPU run shows whether the design size and the GPU's iteration counts
// change the CPU's finding; a failure of either is the CPU's known-open finding, not a fault of the GPU, unless the
// GPU's numbers (the push on the solids among them) part from the CPU's at the size of the first kind of test.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <iostream>
#include <memory>
#include <numbers>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "fluidity/base/axis.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/testing/base_support.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/viscosity/solve_viscosity_and_pressure.h"
#include "fluidity/viscosity/testing/gpu_scene_run.h"
#include "fluidity/viscosity/testing/rate_point_fixture.h"
#include "fluidity/viscosity/testing/viscosity_scenes.h"
#include "fluidity/viscosity/viscosity_buffers.h"
#include "fluidity/viscosity/viscosity_error.h"
#include "fluidity/viscosity/viscous_solid_types.h"

namespace fluidity::viscosity {
namespace {

// NOLINTBEGIN(readability-function-cognitive-complexity): a test expands one branch for each EXPECT_ macro.

using testing::GpuSceneRun;
using testing::HeldSolvedArrays;
using testing::RatePointFixture;
using testing::RotatingCylinderSettings;
using testing::SettlingSphereSettings;

constexpr double kGravity = 9.81;  // m/s2, along -z.
constexpr double kVelocityRelativeBound = 1e-7;  // Of the largest speed of the CPU's step.
// A wall's push comes from a one-cell velocity difference (about mu A dt (v_wall - v_next) / w), so a velocity error
// that the velocity bound admits is a larger share of it. In the shear channel (n 16, ratio 10) the upper liquid drops
// about 1 / 11 m/s over 8 cells, 0.011 m/s per cell, against a largest speed of 1 m/s: about 90 times. The push bound
// is the velocity's relative bound times 100, so a GPU and a CPU that agree to the velocity bound pass.
constexpr double kPushToleranceFactor = 100.0;
// The motion values of the one free solid of the design-size cube and sphere: V then Omega.
constexpr auto kOneSolidMotionCount = static_cast<std::size_t>(kFreeSolidMotionValues);

// The line is printed and written to the notes file.
void WriteLineToNotes(const std::string& line) {
  std::cout << line << "\n";
  WriteResultNote(line);
}

// The iteration counts and the seconds of a run of steps.
struct RunCounts {
  int outer_iteration_count = 0;
  int largest_outer_iteration_count = 0;  // Of one step.
  int velocity_solve_count = 0;
  int velocity_iteration_count = 0;
  double seconds = 0;  // The calls of the solve alone, summed.
};

void ApplyStepCounts(const ViscosityResult& result, double solve_seconds, RunCounts& counts) {
  counts.outer_iteration_count += result.pressure_iteration_count;
  counts.largest_outer_iteration_count =
      std::max(counts.largest_outer_iteration_count, result.pressure_iteration_count);
  counts.velocity_solve_count += result.velocity_solve_count;
  counts.velocity_iteration_count += result.velocity_iteration_count;
  counts.seconds += solve_seconds;
}

void PrintCounts(const std::string& name, const RunCounts& counts, int step_count) {
  std::ostringstream line;
  line << name << ": " << step_count << " steps, " << counts.outer_iteration_count << " outer iterations (largest "
       << counts.largest_outer_iteration_count << " in a step), " << counts.velocity_solve_count << " inner solves, "
       << counts.velocity_iteration_count << " inner iterations, " << counts.seconds << " s on the GPU";
  WriteLineToNotes(line.str());
}

// A description of a failed step for a test message.
std::string ToFailureMessage(const ViscosityFailure& failure) {
  std::ostringstream text;
  text << "error " << static_cast<int>(failure.error) << " magnitude " << failure.magnitude << " limit "
       << failure.limit;
  return text.str();
}

double FindLargestMagnitude(std::span<const double> values) {
  double largest = 0.0;
  for (const double value : values) {
    largest = std::max(largest, std::abs(value));
  }
  return largest;
}

// The mean of `values` at the step numbers first_step to last_step, counted from 1.
double ComputeMeanOverSteps(const std::vector<double>& values, std::size_t first_step, std::size_t last_step) {
  double sum = 0;
  for (std::size_t step = first_step; step <= last_step; ++step) {
    sum += values[step - 1];
  }
  return sum / static_cast<double>(last_step - first_step + 1);
}

// ---- The scenes at the size of the CPU tests, on both processors ----

// The viscous push on each solid as plain values, three for each solid: the force (N s) and the turning push (N m s).
struct PushValues {
  std::vector<double> force;
  std::vector<double> turning_push;
};

// What one step solved, copied: the pressure, the velocity, the free solids' motion, the viscous push on each solid and
// the counts.
struct StepValues {
  std::vector<double> pressure;
  std::vector<double> velocity;
  std::vector<double> free_solid_motion;
  PushValues viscous_push;
  int outer_iteration_count = 0;
  int velocity_solve_count = 0;
  int velocity_iteration_count = 0;
};

std::vector<double> CopyValues(std::span<const double> values) {
  std::vector<double> copy(values.size());
  std::ranges::copy(values, copy.begin());
  return copy;
}

// The push on each solid as plain values, each solid in turn.
PushValues CopyPushValues(std::span<const ViscousPushOnSolid> pushes) {
  PushValues values;
  for (const ViscousPushOnSolid& push : pushes) {
    values.force.push_back(push.push.x);
    values.force.push_back(push.push.y);
    values.force.push_back(push.push.z);
    values.turning_push.push_back(push.turning_push.x);
    values.turning_push.push_back(push.turning_push.y);
    values.turning_push.push_back(push.turning_push.z);
  }
  return values;
}

// Runs `step_count` steps of `fixture`'s scene on the CPU, as the CPU tests do.
std::optional<std::vector<StepValues>> SolveStepsOnCpu(RatePointFixture& fixture, int step_count) {
  const std::unique_ptr<HeldSolvedArrays> solved = testing::BuildHeldSolvedArrays(fixture);
  EXPECT_NE(solved, nullptr);
  if (solved == nullptr) {
    return std::nullopt;
  }
  const std::size_t cell_place_count =
      std::size_t{fixture.staggered_grid().counts().cell_blocks} * grid::kCellPlacesPerBlock;
  const std::size_t face_place_count =
      std::size_t{fixture.staggered_grid().counts().cell_blocks} * grid::kFacePlacesPerBlock;
  std::vector<StepValues> steps;
  const ViscositySettings settings;
  const std::expected<std::vector<ViscosityResult>, ViscosityFailure> results =
      testing::RunViscousSceneSteps(fixture, *solved, step_count, settings, [&](int /*step_index*/) {
        StepValues values;
        values.pressure = CopyValues(std::span<const double>(solved->arrays.pressure->data(), cell_place_count));
        values.velocity =
            CopyValues(std::span<const double>(solved->arrays.velocity_after_pressure->data(), face_place_count));
        values.free_solid_motion = CopyValues(solved->extra.free_solid_motion);
        // The results of the steps all view the buffers' push array, which the next step overwrites: read it now.
        values.viscous_push = CopyPushValues(
            std::span<const ViscousPushOnSolid>(
                fixture.buffers().arrays().push_on_solids_cpu.data(),
                fixture.scene->solids.size()
            )
        );
        steps.push_back(std::move(values));
      });
  EXPECT_TRUE(results.has_value()) << (results.has_value() ? "" : ToFailureMessage(results.error()));
  if (!results.has_value() || results->size() != steps.size()) {
    return std::nullopt;
  }
  for (std::size_t step = 0; step < steps.size(); ++step) {
    steps[step].outer_iteration_count = (*results)[step].pressure_iteration_count;
    steps[step].velocity_solve_count = (*results)[step].velocity_solve_count;
    steps[step].velocity_iteration_count = (*results)[step].velocity_iteration_count;
  }
  return steps;
}

// Runs `step_count` steps of `fixture`'s scene on the GPU.
std::optional<std::vector<StepValues>> SolveStepsOnGpu(RatePointFixture& fixture, int step_count) {
  const std::unique_ptr<GpuSceneRun> run = GpuSceneRun::Build(fixture);
  EXPECT_NE(run, nullptr);
  if (run == nullptr) {
    return std::nullopt;
  }
  std::vector<StepValues> steps;
  const ViscositySettings settings;
  for (int step = 0; step < step_count; ++step) {
    const std::expected<ViscosityResult, ViscosityFailure> result = run->SolveNextStep(settings);
    EXPECT_TRUE(result.has_value()) << "GPU step " << step << ": "
                                    << (result.has_value() ? "" : ToFailureMessage(result.error()));
    if (!result.has_value()) {
      return std::nullopt;
    }
    StepValues values;
    values.pressure = CopyValues(run->pressure());
    values.velocity = CopyValues(run->velocity_after_pressure());
    values.free_solid_motion = CopyValues(run->free_solid_motion());
    values.viscous_push = CopyPushValues(result->viscous_push_on_solids);
    values.outer_iteration_count = result->pressure_iteration_count;
    values.velocity_solve_count = result->velocity_solve_count;
    values.velocity_iteration_count = result->velocity_iteration_count;
    steps.push_back(std::move(values));
  }
  return steps;
}

// Checks each value of `gpu_values` against `cpu_values` within `absolute` + `relative` x the largest magnitude of the
// CPU's array, one value at a time, and gives the largest difference.
double CheckValuesWithinBound(
    const std::vector<double>& cpu_values,
    const std::vector<double>& gpu_values,
    const std::string& name,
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

// Runs the scenes `build_fixture` makes twice, on the CPU and on the GPU, for `step_count` steps and compares every
// step at the bounds of the file header.
template <typename BuildFixture>
void CheckSceneOnGpuMatchesCpu(const BuildFixture& build_fixture, int step_count, const std::string& name) {
  const std::unique_ptr<RatePointFixture> cpu_fixture = build_fixture();
  const std::unique_ptr<RatePointFixture> gpu_fixture = build_fixture();
  ASSERT_NE(cpu_fixture, nullptr) << name;
  ASSERT_NE(gpu_fixture, nullptr) << name;
  const std::optional<std::vector<StepValues>> cpu = SolveStepsOnCpu(*cpu_fixture, step_count);
  const std::optional<std::vector<StepValues>> gpu = SolveStepsOnGpu(*gpu_fixture, step_count);
  ASSERT_TRUE(cpu.has_value()) << name;
  ASSERT_TRUE(gpu.has_value()) << name;
  ASSERT_EQ(cpu->size(), gpu->size()) << name;
  for (std::size_t step = 0; step < cpu->size(); ++step) {
    const StepValues& cpu_step = (*cpu)[step];
    const StepValues& gpu_step = (*gpu)[step];
    const std::string step_name = name + " step " + std::to_string(step + 1);
    // The first step's counts must be equal, on purpose: the GPU runs the CPU's steps with the same order of sums, so a
    // count that differs by one, with every value within its bound, is reported here to be read and noted, not hidden.
    if (step == 0) {
      EXPECT_EQ(gpu_step.outer_iteration_count, cpu_step.outer_iteration_count) << step_name;
      EXPECT_EQ(gpu_step.velocity_solve_count, cpu_step.velocity_solve_count) << step_name;
      EXPECT_EQ(gpu_step.velocity_iteration_count, cpu_step.velocity_iteration_count) << step_name;
    }
    const double velocity_difference = CheckValuesWithinBound(
        cpu_step.velocity,
        gpu_step.velocity,
        step_name + " velocity",
        1e-9,
        kVelocityRelativeBound
    );
    const double pressure_difference =
        CheckValuesWithinBound(cpu_step.pressure, gpu_step.pressure, step_name + " pressure", 1e-6, 1e-6);
    const double motion_difference = CheckValuesWithinBound(
        cpu_step.free_solid_motion,
        gpu_step.free_solid_motion,
        step_name + " free solid motion",
        1e-9,
        kVelocityRelativeBound
    );
    constexpr double kPushRelativeBound = kPushToleranceFactor * kVelocityRelativeBound;
    const double force_difference = CheckValuesWithinBound(
        cpu_step.viscous_push.force,
        gpu_step.viscous_push.force,
        step_name + " viscous force",
        1e-9,
        kPushRelativeBound
    );
    const double turning_difference = CheckValuesWithinBound(
        cpu_step.viscous_push.turning_push,
        gpu_step.viscous_push.turning_push,
        step_name + " viscous turning push",
        1e-9,
        kPushRelativeBound
    );
    std::ostringstream line;
    line << step_name << ": outer " << cpu_step.outer_iteration_count << " (GPU " << gpu_step.outer_iteration_count
         << "), inner solves " << cpu_step.velocity_solve_count << " (GPU " << gpu_step.velocity_solve_count
         << "), inner iterations " << cpu_step.velocity_iteration_count << " (GPU " << gpu_step.velocity_iteration_count
         << "); largest GPU difference " << velocity_difference << " m/s, " << pressure_difference
         << " Pa, free solids " << motion_difference << " m/s, viscous force " << force_difference
         << " N s, turning push " << turning_difference << " N m s";
    WriteLineToNotes(line.str());
  }
}

// The channel of two viscosities across a size change: n 16, the lower half 1 Pa s and the upper 10 Pa s (two
// ingredients, ApplyTwoLiquids, as the CPU tests give it), the plate at 1 m/s, steps of 0.005 s, the profile of the
// height given at the x ends. Null when a piece does not build.
std::unique_ptr<RatePointFixture> BuildTwoViscosityShear() {
  testing::ShearChannelSettings settings;
  settings.layout = testing::SceneLayout::kSizeChange;
  settings.n = 16;
  settings.ratio = 10.0;
  settings.top_speed = 1.0;
  settings.dt = 0.005;
  settings.profile = [](double height) {
    return height;
  };
  std::unique_ptr<RatePointFixture> fixture = testing::BuildRatePointFixture(settings);
  if (fixture == nullptr || !testing::ApplyTwoLiquids(*fixture, settings.ratio)) {
    return nullptr;
  }
  return fixture;
}

TEST(ViscosityScenesOnGpu, TwoViscosityShear_MatchesCpu) {
  CheckSceneOnGpuMatchesCpu(BuildTwoViscosityShear, 5, "two-viscosity shear n 16");
}

// The settling cube of the CPU tests: the closed box of 0.1 m with cells of 0.01 m (the cube 2 cells across), syrup 10
// Pa s and 1400 kg/m3, the cube 2800 kg/m3, steps of 0.02 s from rest.
testing::FloatingCubeSettings BuildSmallSettlingCubeSettings() {
  return {
      .domain = {.x = 0.1, .y = 0.1, .z = 0.1},
      .w = 0.01,
      .cube = {.centre = {.x = 0.05, .y = 0.05, .z = 0.05}, .side = 0.02},
      .densities = {.liquid = 1400.0, .cube = 2800.0},
      .viscosity = 10.0,
      .gravity = kGravity,
      .dt = 0.02,
  };
}

std::unique_ptr<RatePointFixture> BuildSmallSettlingCube() {
  std::unique_ptr<RatePointFixture> fixture = testing::BuildRatePointFixture(BuildSmallSettlingCubeSettings());
  if (fixture != nullptr) {
    testing::ApplyLiquidViscosity(*fixture, 10.0);
  }
  return fixture;
}

TEST(ViscosityScenesOnGpu, SettlingCube_MatchesCpu) {
  CheckSceneOnGpuMatchesCpu(BuildSmallSettlingCube, 5, "settling cube, 0.1 m box");
}

// The settling sphere at the CPU's size: the box of 0.08 m with cells of 5 mm, steps of 4 ms.
std::unique_ptr<RatePointFixture> BuildSmallSettlingSphere() {
  const SettlingSphereSettings settings;
  std::unique_ptr<RatePointFixture> fixture = testing::BuildRatePointFixture(settings);
  if (fixture != nullptr) {
    testing::ApplyLiquidViscosity(*fixture, settings.viscosity);
  }
  return fixture;
}

TEST(ViscosityScenesOnGpu, SettlingSphere_MatchesCpu) {
  CheckSceneOnGpuMatchesCpu(BuildSmallSettlingSphere, 5, "settling sphere, 0.08 m box");
}

// ---- The settling cube at the design size ----

constexpr int kDesignCubeStepCount = 80;  // 0.4 s.
constexpr std::size_t kFirstCubeSpeedStep = 71;  // The speed is the mean of -V_z over steps 71 to 80.

// What a settling run found: the speed, and the cost of its steps.
struct SettlingRun {
  bool is_ok = false;
  double speed = 0;  // m/s, the mean of -V_z over steps 71 to 80.
  RunCounts counts;
};

// Runs the settling cube of `viscosity` and `cube_density` at the design size for 80 steps of 5 ms from rest on the
// GPU, the pose held, under `name`.
SettlingRun SolveDesignSettlingCube(double viscosity, double cube_density, const std::string& name) {
  SettlingRun settling;
  const testing::FloatingCubeSettings settings = testing::BuildDesignSettlingCubeSettings(viscosity, cube_density);
  const std::unique_ptr<RatePointFixture> fixture = testing::BuildRatePointFixture(settings);
  EXPECT_NE(fixture, nullptr) << name;
  if (fixture == nullptr) {
    return settling;
  }
  testing::ApplyLiquidViscosity(*fixture, viscosity);
  const std::expected<void, testing::SolidFacesFailure> closed = testing::CheckSolidFacesClosed(*fixture->scene, 2);
  EXPECT_TRUE(closed.has_value()) << name << ": the cube's faces are not on cell planes";
  const std::unique_ptr<GpuSceneRun> run = GpuSceneRun::Build(*fixture);
  EXPECT_NE(run, nullptr) << name;
  if (run == nullptr) {
    return settling;
  }
  std::vector<double> downward_speed;
  const ViscositySettings viscosity_settings;
  for (int step = 0; step < kDesignCubeStepCount; ++step) {
    const std::expected<ViscosityResult, ViscosityFailure> result = run->SolveNextStep(viscosity_settings);
    EXPECT_TRUE(result.has_value()) << name << " step " << step + 1 << ": "
                                    << (result.has_value() ? "" : ToFailureMessage(result.error()));
    if (!result.has_value()) {
      return settling;
    }
    ApplyStepCounts(*result, run->solve_seconds(), settling.counts);
    EXPECT_EQ(run->free_solid_motion().size(), kOneSolidMotionCount) << name;
    if (run->free_solid_motion().size() != kOneSolidMotionCount) {
      return settling;
    }
    downward_speed.push_back(-run->free_solid_motion()[2]);
  }
  PrintCounts(name, settling.counts, kDesignCubeStepCount);
  EXPECT_LT(settling.counts.largest_outer_iteration_count, ViscositySettings{}.max_pressure_iterations) << name;
  settling.speed = ComputeMeanOverSteps(downward_speed, kFirstCubeSpeedStep, kDesignCubeStepCount);
  settling.is_ok = true;
  return settling;
}

// The first run of the design's tests, solved once for both of them: 10 Pa s and a cube of 2800 kg/m3.
const SettlingRun& FindBaseSettlingRun() {
  static const SettlingRun base = SolveDesignSettlingCube(10.0, 2800.0, "design settling cube, mu 10, 2800 kg/m3");
  return base;
}

// A cube of side s = n w settling in a closed box of syrup: the speed is the net weight over the drag, and the drag is
// proportional to the viscosity (Stokes linearity). The pressure under the cube is read at the centres of the cells
// beside its faces, half a cell outside, so the buoyancy is (n + 1) / n x rho_liquid g s^3 (n = 8 here: 9 / 8, an
// effective liquid density of 1575 kg/m3), and the speed is proportional to the density of the cube less that
// effective density. The ratios of the speeds are then, with the design's cubes (as the CPU form of the test):
//   speed(mu 20) / speed(mu 10)            = 1 / 2
//   speed(4200 kg/m3) / speed(2800 kg/m3)  = (4200 - 1575) / (2800 - 1575) = 2625 / 1225 = 2.143,
// within 2 % and 3 %. The design's ratio of 2 for the density excess doubled holds for the continuum buoyancy only. The
// steps of 5 ms keep the inner bound 12 sqrt(1 + 24 N), N = nu dt / w^2, at 141 for the 10 Pa s of the base run and at
// 199 for the 20 Pa s run (nu = 20 / 1400 m2/s), under the limit of 256.
TEST(ViscosityScenesOnGpu, CubeSettlingInSyrup_StokesLinearityAtDesignSize) {
  const SettlingRun& base = FindBaseSettlingRun();
  const SettlingRun twice_viscous = SolveDesignSettlingCube(20.0, 2800.0, "design settling cube, mu 20, 2800 kg/m3");
  constexpr double kHeavierDensity = 4200.0;  // kg/m3: the design's cube of the density excess doubled.
  const SettlingRun heavier = SolveDesignSettlingCube(10.0, kHeavierDensity, "design settling cube, mu 10, 4200 kg/m3");
  const testing::FloatingCubeSettings design_cube = testing::BuildDesignSettlingCubeSettings(10.0, 2800.0);
  const double cells_across = design_cube.cube.side / design_cube.w;
  const double effective_liquid_density = 1400.0 * (cells_across + 1.0) / cells_across;
  const double expected_density_ratio =
      (kHeavierDensity - effective_liquid_density) / (2800.0 - effective_liquid_density);
  ASSERT_TRUE(base.is_ok);
  ASSERT_TRUE(twice_viscous.is_ok);
  ASSERT_TRUE(heavier.is_ok);
  const double viscosity_ratio = twice_viscous.speed / base.speed;
  const double density_ratio = heavier.speed / base.speed;
  std::ostringstream line;
  line << "design cube speeds " << base.speed << " " << twice_viscous.speed << " " << heavier.speed << " m/s; ratios "
       << viscosity_ratio << " (expected 0.5) and " << density_ratio << " (expected " << expected_density_ratio
       << ") with the heavier cube at " << kHeavierDensity << " kg/m3";
  WriteLineToNotes(line.str());
  EXPECT_NEAR(expected_density_ratio, 2625.0 / 1225.0, 1e-12);
  EXPECT_NEAR(viscosity_ratio, 0.5, 0.02 * 0.5);
  EXPECT_NEAR(density_ratio, expected_density_ratio, 0.03 * expected_density_ratio);
}

// The terminal speed of the cube at the design size lies in [0.7, 1.2] x 0.02405 m/s: 0.02405 m/s is Stokes' speed with
// the shape factor 1.08 and the Faxen correction 0.5529 of the box sides; the bound is the design's.
TEST(ViscosityScenesOnGpu, NearWallCorrectedStokesAtDesignSize) {
  const SettlingRun& base = FindBaseSettlingRun();
  ASSERT_TRUE(base.is_ok);
  constexpr double kWallCorrectedStokesSpeed = 0.02405;  // m/s.
  const double lower_bound = 0.7 * kWallCorrectedStokesSpeed;
  const double upper_bound = 1.2 * kWallCorrectedStokesSpeed;
  std::ostringstream line;
  line << "design cube terminal speed " << base.speed << " m/s, bound [" << lower_bound << ", " << upper_bound << "]";
  WriteLineToNotes(line.str());
  EXPECT_GE(base.speed, lower_bound);
  EXPECT_LE(base.speed, upper_bound);
}

// ---- The settling sphere at the design size ----

constexpr int kDesignSphereStepCount = 40;
constexpr int kFirstSphereAveragedStep = 20;  // The means run over steps 20 to 40 (counting from 1).

// What one step of the sphere's run measured, in N and m/s along z.
struct SphereStep {
  double pressure_force = 0;  // N, the solved pressure's push on the sphere, summed over its FreeSolidPush entries.
  double hydrostatic_force = 0;  // N, the push of the hydrostatic field rho g (z_top - z) at the same cells.
  double viscous_force = 0;  // N, the viscous push on the sphere over dt.
  double speed = 0;  // m/s, the sphere's velocity after the step.
};

// The sums, over the sphere's FreeSolidPush entries, of the force per pressure times the solved pressure of the entry's
// cell and times the hydrostatic pressure rho g (z_top - z) at that cell's centre, along z; the sphere's viscous push
// over dt; and its speed. `cell_pressure` is the pressure of the step just solved, by cell place. The equations and
// their buffers are the CPU scene's, which the step's start rebuilt: they list the same equations as the GPU's.
SphereStep ComputeSphereStep(
    const RatePointFixture& fixture,
    std::span<const double> cell_pressure,
    const ViscosityResult& result,
    std::span<const double> free_solid_motion,
    const SettlingSphereSettings& settings
) {
  const pressure::PressureEquations& equations = fixture.scene->equations;
  const pressure::PressureArrays& pressure_arrays = pressure::ToPressureArrays(fixture.pressure_buffers());
  const grid::GridTables tables = fixture.staggered_grid().tables(RunOn::kCpu);
  SphereStep step;
  for (const pressure::FreeSolidPush& cell_push : equations.free_solid_pushes) {
    const std::uint32_t cell_place = pressure_arrays.cell_equations.data()[cell_push.equation_index].cell_index.value;
    const double pressure_of_cell = cell_pressure[cell_place];
    const double cell_height = grid::ComputeCellCenter(tables, grid::CellPlaceIndex{.value = cell_place}).z;
    const double hydrostatic_pressure = settings.liquid_density * settings.gravity * (settings.box_side - cell_height);
    step.pressure_force += cell_push.force_per_pressure.z * pressure_of_cell;
    step.hydrostatic_force += cell_push.force_per_pressure.z * hydrostatic_pressure;
  }
  // The caller checked both sizes before the call.
  step.viscous_force = result.viscous_push_on_solids[testing::kSettlingSphereEntry].push.z / settings.dt;
  step.speed = free_solid_motion[2];
  return step;
}

// The sphere's drag after 40 steps of 2 ms from rest, the mean over steps 20 to 40 of the pressure push less the
// hydrostatic push plus the viscous push, along z, is the net weight (rho_sphere - rho_liquid) g V = 4.1092e-3 N within
// 2 %, and the sphere's speed there, the same mean, lies in [U_Stokes / 1.4, U_Stokes] with U_Stokes = 2 r^2
// (rho_sphere - rho_liquid) g / (9 mu) = 2.180e-3 m/s (the box sides only slow it).
//
// With gravity in the velocity before pressure the solved pressure holds the hydrostatic field, so the pressure plus
// viscous push alone is the weight m g once the sphere's velocity is steady, and the drag is that less the push of
// rho_liquid g (z_top - z) at the equation cells; the test sums both over the sphere's FreeSolidPush entries.
//
// The CPU form of this test, at the box of 0.08 m and cells of 5 mm, is known open (see the top of this file): its
// drag misses by the discrete buoyancy. The drag formed here is m g less H, the hydrostatic push through the cells'
// pushes, and H was measured 3.3 % low at 4 mm cells (3.97304e-2 N against rho g V = 4.10920e-2 N, in the 0.08 m box):
// m g - H = 4.5202e-2 - 3.97304e-2 = 5.4716e-3 N against the net weight 4.1092e-3 N, a drag about 33 % high. The
// sphere is pushed by that larger net force, so its speed is likely to pass the upper bound U_Stokes. The box sides'
// slowing of 0.797 was measured in the 0.08 m box (radius over half side 0.25); in this 0.2 m box (0.1) the sides slow
// it less, and a first-order wall correction 1 - k r / (half side) fitted to the 0.797 (k = 0.81) gives about 0.92
// here, so expect about 1.33 x 0.92 = 1.2 U_Stokes. That factor is unmeasured at 0.2 m. At 4 mm the CPU's first step
// failed kVelocitySolveDidNotConverge (the fit's limit of the known-open entry). A miss of about +33 % on the drag, a
// speed of about 1.2 U_Stokes or that failure in the first step is the CPU's finding, not a fault of the GPU.
TEST(ViscosityScenesOnGpu, SettlingSphereAtDesignSize_BalancesNetWeightWithinStokesSpeed) {
  const SettlingSphereSettings settings = testing::BuildDesignSettlingSphereSettings();
  const std::unique_ptr<RatePointFixture> fixture = testing::BuildRatePointFixture(settings);
  ASSERT_NE(fixture, nullptr);
  testing::ApplyLiquidViscosity(*fixture, settings.viscosity);
  ASSERT_EQ(fixture->scene->free_solids.size(), 1U);
  const std::unique_ptr<GpuSceneRun> run = GpuSceneRun::Build(*fixture);
  ASSERT_NE(run, nullptr);
  std::vector<SphereStep> steps;
  RunCounts counts;
  const ViscositySettings viscosity_settings;
  for (int step = 0; step < kDesignSphereStepCount; ++step) {
    const std::expected<ViscosityResult, ViscosityFailure> result = run->SolveNextStep(viscosity_settings);
    ASSERT_TRUE(result.has_value()) << "step " << step + 1 << ": " << ToFailureMessage(result.error());
    ApplyStepCounts(*result, run->solve_seconds(), counts);
    ASSERT_GT(result->viscous_push_on_solids.size(), testing::kSettlingSphereEntry);
    ASSERT_EQ(run->free_solid_motion().size(), kOneSolidMotionCount);
    steps.push_back(ComputeSphereStep(*fixture, run->pressure(), *result, run->free_solid_motion(), settings));
  }
  PrintCounts("design settling sphere", counts, kDesignSphereStepCount);
  EXPECT_LT(counts.largest_outer_iteration_count, viscosity_settings.max_pressure_iterations);
  const double volume = 4.0 * std::numbers::pi * settings.radius * settings.radius * settings.radius / 3.0;
  const double density_excess = settings.sphere_density - settings.liquid_density;
  const double expected_net_weight = density_excess * settings.gravity * volume;
  const double stokes_speed =
      2.0 * settings.radius * settings.radius * density_excess * settings.gravity / (9.0 * settings.viscosity);
  double mean_drag = 0;
  double mean_speed = 0;
  int averaged_step_count = 0;
  for (int step_number = kFirstSphereAveragedStep; step_number <= kDesignSphereStepCount; ++step_number) {
    const SphereStep& step = steps[static_cast<std::size_t>(step_number - 1)];
    mean_drag += step.pressure_force - step.hydrostatic_force + step.viscous_force;
    mean_speed += -step.speed;
    ++averaged_step_count;
  }
  mean_drag /= averaged_step_count;
  mean_speed /= averaged_step_count;
  const double relative_error = std::abs(mean_drag - expected_net_weight) / expected_net_weight;
  std::ostringstream line;
  line << "design settling sphere: drag " << mean_drag << " N (mean over steps " << kFirstSphereAveragedStep << " to "
       << kDesignSphereStepCount << "), net weight " << expected_net_weight << " N, relative error " << relative_error
       << " (limit 0.02); speed " << mean_speed << " m/s, bound [" << stokes_speed / 1.4 << ", " << stokes_speed << "]";
  WriteLineToNotes(line.str());
  EXPECT_LT(relative_error, 0.02);
  EXPECT_GE(mean_speed, stokes_speed / 1.4);
  EXPECT_LE(mean_speed, stokes_speed);
}

// ---- The rotating cylinder at the design height ----

constexpr int kDesignCylinderStepCount = 10;

// The scene at the design's height of 0.1 m: the domain [-0.1, 0.1]^2 x [0, 0.1] m with cells of 5 mm (40 x 40 x 20
// cells), the cylinder of radius 0.05 m turning at 1 rad/s through both ends, four fixed boxes beyond the sides, the
// liquid 1 Pa s and 1000 kg/m3, steps of 10 ms.
RotatingCylinderSettings BuildDesignCylinderSettings() {
  RotatingCylinderSettings settings;
  settings.height = 0.1;
  return settings;
}

// The azimuthal speed (m/s) of the steady flow of a liquid between a cylinder of radius R1 that turns at omega and a
// fixed circle of radius R2 at distance `radius` from the axis: omega R1^2 (R2^2 / r - r) / (R2^2 - R1^2) from R1 to
// R2, omega r inside R1 and 0 beyond R2 (the corners of the square, at rest).
double ComputeTaylorCouetteSpeed(const RotatingCylinderSettings& settings, double radius) {
  const double inner = settings.inner_radius;
  const double outer = settings.outer_half_width;
  if (radius < inner) {
    return settings.angular_speed * radius;
  }
  if (radius > outer) {
    return 0.0;
  }
  return settings.angular_speed * inner * inner * ((outer * outer / radius) - radius)
      / ((outer * outer) - (inner * inner));
}

// Starts every face that has an open part at the Taylor-Couette flow at its centre: u_x = -v y / r and u_y = v x / r
// with v the speed above, 0 on a Z face. A face the cylinder or a fixed box closes keeps the value the scene gave it.
void ApplyTaylorCouetteStart(RatePointFixture& fixture, const RotatingCylinderSettings& settings) {
  const grid::GridTables tables = fixture.staggered_grid().tables(RunOn::kCpu);
  const std::size_t face_place_count =
      std::size_t{fixture.staggered_grid().counts().cell_blocks} * grid::kFacePlacesPerBlock;
  for (std::size_t place = 0; place < face_place_count; ++place) {
    const grid::FacePlaceIndex face{.value = static_cast<std::uint32_t>(place)};
    const bool is_piece = tables.face_piece_kinds[place] != grid::FacePieceKind::kNotAPiece;
    const bool is_open = is_piece && fixture.geometry.face_pieces->data()[place].open_area > 0.0;
    if (!is_open) {
      continue;
    }
    const Vec3 position = grid::ComputeFacePosition(tables, face);
    const double radius = std::sqrt((position.x * position.x) + (position.y * position.y));
    const double speed = ComputeTaylorCouetteSpeed(settings, radius);
    const Axis axis = grid::ToAxis(face);
    double velocity = 0.0;
    if (radius > 0.0 && axis == Axis::kX) {
      velocity = -speed * position.y / radius;
    } else if (radius > 0.0 && axis == Axis::kY) {
      velocity = speed * position.x / radius;
    }
    fixture.velocity_before_pressure().data()[place] = velocity;
  }
}

// The turning push of the liquid on the cylinder about its axis, over dt, after 10 steps from the Taylor-Couette flow,
// is -4 pi mu omega R1^2 R2^2 / (R2^2 - R1^2) x the height 0.1 m = -4.18879e-3 N m within 10 % (a bound, per Uhlmann's
// 5 to 10 %). The liquid turns the cylinder back, so the push is minus.
//
// The CPU form of this test, at half the height (0.05 m), is known open (see the top of this file): its first solve
// fails with kVelocitySolveDidNotConverge. A failure of the step here, with its error, its magnitude and its limit, is
// that finding at the design height.
TEST(ViscosityScenesOnGpu, RotatingCylinderAtDesignHeight_TorquePerLength) {
  const RotatingCylinderSettings settings = BuildDesignCylinderSettings();
  const std::unique_ptr<RatePointFixture> fixture = testing::BuildRatePointFixture(settings);
  ASSERT_NE(fixture, nullptr);
  ASSERT_EQ(fixture->scene->solids.size(), testing::kRotatingCylinderEntry + 1);
  ApplyTaylorCouetteStart(*fixture, settings);
  const std::unique_ptr<GpuSceneRun> run = GpuSceneRun::Build(*fixture);
  ASSERT_NE(run, nullptr);
  RunCounts counts;
  double measured_turning_push = 0;
  const ViscositySettings viscosity_settings;
  for (int step = 0; step < kDesignCylinderStepCount; ++step) {
    const std::expected<ViscosityResult, ViscosityFailure> result = run->SolveNextStep(viscosity_settings);
    ASSERT_TRUE(result.has_value()) << "step " << step + 1 << " after " << run->solve_seconds()
                                    << " s: " << ToFailureMessage(result.error());
    ApplyStepCounts(*result, run->solve_seconds(), counts);
    ASSERT_GT(result->viscous_push_on_solids.size(), testing::kRotatingCylinderEntry);
    measured_turning_push =
        result->viscous_push_on_solids[testing::kRotatingCylinderEntry].turning_push.z / settings.dt;
  }
  PrintCounts("design rotating cylinder", counts, kDesignCylinderStepCount);
  const double inner_squared = settings.inner_radius * settings.inner_radius;
  const double outer_squared = settings.outer_half_width * settings.outer_half_width;
  const double viscosity = 1.0;  // Pa s, the scene's.
  const double expected_turning_push = -4.0 * std::numbers::pi * viscosity * settings.angular_speed * inner_squared
      * outer_squared / (outer_squared - inner_squared) * settings.height;
  const double relative_error =
      std::abs(measured_turning_push - expected_turning_push) / std::abs(expected_turning_push);
  std::ostringstream line;
  line << "design rotating cylinder: turning push / dt, z " << measured_turning_push << " N m, expected "
       << expected_turning_push << " N m, relative error " << relative_error << " (limit 0.10)";
  WriteLineToNotes(line.str());
  EXPECT_LT(relative_error, 0.10);
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::viscosity
