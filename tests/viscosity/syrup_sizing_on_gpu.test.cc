// Needs a CUDA GPU: label gpu. Built in the CUDA container, run only on the owner's machine with a GPU.
//
// The syrup sizing, measured on the GPU: a column of syrup (10 Pa s, 1400 kg/m3,
// 0.1 x 0.1 x 0.2 m, liquid to z 0.145 m, the domain box closed on its sides and bottom) under gravity, in cells of 2.5
// mm and of 1.25 mm, stepped three times with a step of 5 ms from rest. Each size prints, for the owner's reading:
//   - the cells and faces of the scene and the bytes of the viscosity buffers (the exact figure of
//     ComputeViscosityBufferBytes) in all and for each cell place, against the design's estimate of about 2,180 bytes
//     for each cell, before the first step, and beside them the bytes the same scene takes in host memory: the CPU
//     scene's own viscosity buffers and the CPU reserve of the GPU mirror, which is the whole estimate again (the
//     scene's other arrays and the twin's inputs are not counted, so the host total is a lower bound);
//   - for each step the outer iterations, the inner solves and the inner iterations, the inner iterations for each
//     solve against the bound 12 sqrt(1 + 24 N) with N = nu dt / w^2 (nu = 10 / 1400 m2/s: 141 at 2.5 mm, which the
//     design rounds to 140, and 281 at 1.25 mm, above the limit of 256), the seconds of the solve and the seconds for
//     each outer iteration, and the largest speed of the solved velocity (a column of syrup at rest keeps 0);
//   - the rate points and coefficients the last step built, after the steps, whether or not a step failed;
// and writes the same lines to the notes file. A step that does not converge fails the test with its error, after the
// counts are written; the decision on the inner limit of 256 and on the outer direction is taken on these numbers, so
// a run that needs more is a finding to send back, not a number to hide. A solve that reaches the limit does not
// return: it fails with kVelocitySolveDidNotConverge, so the test checks the failure, and the printed counts are the
// only reading of how near a solve came. At 1.25 mm the bound is 281, above the limit, so At1p25mmWith5ms_PrintsSizing
// is expected to fail with that error: it is a planned failure that gives the numbers, not a regression.
//
// The scene is not the design's pour. The design's syrup scene is a stream of 2 cm poured into a box of 0.4 x 0.4 x 0.3
// m and settling for 10 s, which needs the particles and the steps of a whole run; no builder of that scene exists in
// the viscosity tests. This column holds the pour's liquid and cell sizes at rest, so the counts it prints are a lower
// estimate of a moving scene's: its only shear is the wall layers of one step of gravity.
//
// Memory: the rate point buffers, on the GPU and in the CPU copy of the scene, keep room for 6 rate points for each
// cell place and 5 coefficients for each rate point: the design's pour has about 3 million rate points on 0.5 million
// cells (6) and 13 million coefficients (4.3 for each rate point, rounded up), and columns of cells of 12.5 mm, 6.25 mm
// and 5 mm measured at most 5.03 and 2.93. That is not the module's maximum of 15 and 8, which takes about 7 kB for
// each cell place and would not fit a scene of a million cells. A scene that needs more fails with kBuffersTooSmall at
// once. At 1.25 mm the scene has 80 x 80 x 160 cells; the CPU copy of the scene takes host memory too, of which
// the test prints the viscosity buffers (the header line above).

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <expected>
#include <iostream>
#include <memory>
#include <span>
#include <sstream>
#include <string>

#include "fluidity/base/testing/base_support.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/viscosity/solve_viscosity_and_pressure.h"
#include "fluidity/viscosity/testing/gpu_scene_run.h"
#include "fluidity/viscosity/testing/rate_point_fixture.h"
#include "fluidity/viscosity/testing/viscosity_scenes.h"
#include "fluidity/viscosity/viscosity_buffers.h"
#include "fluidity/viscosity/viscosity_error.h"

namespace fluidity::viscosity {
namespace {

// NOLINTBEGIN(readability-function-cognitive-complexity): a test expands one branch for each EXPECT_ macro.

using testing::GpuSceneRun;
using testing::RatePointFixture;

constexpr double kSizingStepDuration = 0.005;  // s.
constexpr int kSizingStepCount = 3;
constexpr double kDesignBytesPerCell = 2180.0;  // The design's estimate for each cell.
// The room of the rate point buffers: the design pour's 6 rate points for each cell and its 4.3 coefficients for each
// rate point rounded up, above the 5.03 and 2.93 that the syrup column measured.
constexpr testing::RatePointRoom kSyrupRoom = {.rate_points_per_cell = 6, .coefficients_per_rate_point = 5};

// The line is printed and written to the notes file.
void WriteLineToNotes(const std::string& line) {
  std::cout << line << "\n";
  WriteResultNote(line);
}

// The bound on the inner iterations of one solve: 12 sqrt(1 + 24 N), N = nu dt / w^2.
double ComputeInnerIterationBound(const testing::SyrupColumnSettings& settings) {
  const double kinematic_viscosity = settings.viscosity / settings.density;
  const double step_ratio = kinematic_viscosity * settings.dt / (settings.cell_width * settings.cell_width);
  return 12.0 * std::sqrt(1.0 + (24.0 * step_ratio));
}

double FindLargestMagnitude(std::span<const double> values) {
  double largest = 0.0;
  for (const double value : values) {
    largest = std::max(largest, std::abs(value));
  }
  return largest;
}

void CheckSyrupSizing(double cell_width, const std::string& name) {
  testing::SyrupColumnSettings settings;
  settings.cell_width = cell_width;
  settings.dt = kSizingStepDuration;
  const std::unique_ptr<RatePointFixture> fixture = testing::BuildRatePointFixture(settings, kSyrupRoom);
  ASSERT_NE(fixture, nullptr) << name << ": the scene did not build";
  // The syrup's viscosity: a fixture holds one ingredient of 1 Pa s until it is given the scene's.
  testing::ApplyLiquidViscosity(*fixture, settings.viscosity);
  ASSERT_EQ(fixture->ingredient_viscosity.size(), 1U);
  ASSERT_EQ(fixture->ingredient_viscosity[0], settings.viscosity);
  const std::unique_ptr<GpuSceneRun> run = GpuSceneRun::Build(*fixture, kSyrupRoom);
  ASSERT_NE(run, nullptr) << name << ": the copies to the GPU did not build";
  const std::size_t block_count = fixture->staggered_grid().counts().cell_blocks;
  const std::size_t cell_place_count = block_count * grid::kCellPlacesPerBlock;
  const std::size_t face_place_count = block_count * grid::kFacePlacesPerBlock;
  const auto buffer_bytes = static_cast<double>(ComputeViscosityBufferBytes(run->buffers().settings()));
  // Host memory: the CPU scene's own buffers, and the mirror's CPU reserve of the whole estimate of the GPU buffers.
  const auto scene_buffer_bytes = static_cast<double>(ComputeViscosityBufferBytes(fixture->buffers().settings()));
  const double host_bytes = scene_buffer_bytes + buffer_bytes;
  const double inner_bound = ComputeInnerIterationBound(settings);
  std::ostringstream header;
  header << name << ": " << cell_place_count << " cell places in " << block_count << " blocks, " << face_place_count
         << " face places, step " << settings.dt << " s, inner bound " << inner_bound << " (limit "
         << ViscositySettings{}.velocity_solve.max_iterations << "), viscosity buffers " << buffer_bytes
         << " bytes in all, " << buffer_bytes / static_cast<double>(cell_place_count)
         << " bytes for each cell place (design: about " << kDesignBytesPerCell
         << " with the module's own room of rate points); host memory at least " << host_bytes << " bytes ("
         << scene_buffer_bytes << " for the CPU scene's viscosity buffers and " << buffer_bytes
         << " reserved by the GPU mirror)";
  WriteLineToNotes(header.str());
  EXPECT_GT(buffer_bytes, 0.0);
  const ViscositySettings viscosity_settings;
  std::string failure;
  for (int step = 1; step <= kSizingStepCount; ++step) {
    const std::expected<ViscosityResult, ViscosityFailure> result = run->SolveNextStep(viscosity_settings);
    if (!result.has_value()) {
      std::ostringstream text;
      text << name << " step " << step << ": error " << static_cast<int>(result.error().error) << " magnitude "
           << result.error().magnitude << " limit " << result.error().limit << " after " << run->solve_seconds()
           << " s";
      failure = text.str();
      WriteLineToNotes(failure);
      break;
    }
    const int outer_count = result->pressure_iteration_count;
    const int solve_count = result->velocity_solve_count;
    const int iteration_count = result->velocity_iteration_count;
    const double iterations_per_solve = solve_count > 0 ? static_cast<double>(iteration_count) / solve_count : 0.0;
    const double seconds_per_outer = outer_count > 0 ? run->solve_seconds() / outer_count : run->solve_seconds();
    std::ostringstream line;
    line << name << " step " << step << ": outer " << outer_count << ", inner solves " << solve_count
         << ", inner iterations " << iteration_count << " (" << iterations_per_solve << " for each solve), solve "
         << run->solve_seconds() << " s (" << seconds_per_outer << " s for each outer iteration), copies of the step "
         << run->start_seconds() << " s, largest speed " << FindLargestMagnitude(run->velocity_after_pressure())
         << " m/s";
    WriteLineToNotes(line.str());
    EXPECT_LT(outer_count, viscosity_settings.max_pressure_iterations) << name << " step " << step;
  }
  // The rate points of the last step's build: the joint solve builds them before its loop, so a step that failed in
  // the loop (kVelocitySolveDidNotConverge) leaves its counts; 0 when the build itself failed.
  const ViscosityBuffers& buffers = run->buffers();
  const auto point_count = static_cast<double>(buffers.rate_point_count());
  const auto coefficient_count = static_cast<double>(buffers.rate_coefficient_count());
  const double coefficients_per_point = point_count > 0.0 ? coefficient_count / point_count : 0.0;
  std::ostringstream sizes;
  sizes << name << ": " << buffers.rate_point_count() << " rate points ("
        << point_count / static_cast<double>(cell_place_count) << " for each cell place), "
        << buffers.rate_coefficient_count() << " coefficients (" << coefficients_per_point << " for each rate point)";
  WriteLineToNotes(sizes.str());
  EXPECT_TRUE(failure.empty()) << failure;
}

TEST(SyrupSizing, At2p5mmWith5ms_PrintsSizing) {
  CheckSyrupSizing(0.0025, "syrup 2.5 mm");
}

TEST(SyrupSizing, At1p25mmWith5ms_PrintsSizing) {
  CheckSyrupSizing(0.00125, "syrup 1.25 mm");
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::viscosity
