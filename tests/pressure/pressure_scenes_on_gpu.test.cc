// Needs a CUDA GPU: label gpu. Built in the CUDA container, run only on the owner's machine with a GPU.
//
// Runs BuildPressureEquations and SolvePressure on the GPU for every scene of pressure/testing/scene_runs.h (the whole
// liquid scenes of Tasks 48 to 51: the hydrostatic columns, the driven solid, the drops, the sealed box and the blobs,
// the gas box, the layers of two liquids from formulas and from particles, the same gas box and layers of two size
// levels with the content gas in their liquid cells, and the oil drops) and compares each run with the CPU's on the
// same scene: the number of iterations and of restarts, the report, the pressure and the velocity after the pressure at
// every place, and the offset of every blob, all to the bit. The scenes are built on the CPU up to FindLiquidSurface,
// FindAirPockets and, for two liquids, FindMaterialBoundaries, then copied to a GPU grid with their air pockets, their
// gas and their list of material boundaries (pressure/testing/gpu_equation_mirror.h), so the equations and the solve
// are what runs on the GPU; the stages before them have GPU tests of their own. The GPU runs the same steps as the CPU
// with contraction off and every sum in the same order, so the two are the same bytes unless a value is NaN: that is
// stricter than the tolerance of design 6 for a solve, and it is what pressure_solve_on_gpu asks too. The stages before
// the equations are tested on the GPU for these scenes by liquid_surface_on_gpu, distance_to_surface_on_gpu (the
// all-liquids, material 0 and material 1 calls in the step's order), material_boundary_on_gpu and air_pockets_on_gpu,
// which do not run every scene of this list (the particle drops and the two-liquid particle scenes are among the ones
// they do not); pressure_equations_on_gpu tests the equations. The results of every GPU run go to WriteResultDigest,
// one line for each scene of the list, so a repeat run shows that the GPU wrote the same bytes twice. A scene that
// failed to build, or whose solve was not accepted, would match any GPU half that fails at once, so every scene must be
// accepted on the CPU, with equations to solve.
//
// OnGpuRepeatRun_SameFields runs each scene on the GPU twice, once more on the same mirror and once on a mirror built
// again, and expects the same words.
//
// TwoMillionEquations_Converges solves a sealed box of 128 x 128 x 128 cells of 0.1 m, 2,097,152 equations, on the GPU:
// the plane x = 0 is driven into the box at 0.1 m/s and a sink of the same volume rate leaves through the cells of the
// last layer in x (12.7 m to 12.8 m), so the blob is sealed and has nothing left over. The solve must be accepted
// within the default 256 iterations. It prints the iterations and the milliseconds for each iteration to the notes
// file. Memory: the pressure buffers of the box take 3,647,941,632 bytes on the GPU (BuildPressureMemoryEstimate for
// 32,768 cell blocks, the one-piece layout of a grid with one size level), the copied inputs 635,000,000 bytes
// (2,097,152 cells of 48 bytes, 7,864,320 face pieces of 48 bytes, and the arrays of velocity, density, stiffness,
// carried pressure, added volume rate, pockets and the two gas arrays), and the two arrays of the solve 126,000,000
// bytes: 4.4 GB, and the grid's own tables, so a card of 8 GB is enough. The box is built without CPU buffers
// (BoxBuffers::kLeaveOut), whose 3.5 GB the CPU's solve of it would need.

#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <iostream>
#include <memory>
#include <optional>
#include <ratio>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/memory_count.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/testing/base_support.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_memory_estimate.h"
#include "fluidity/pressure/pressure_solve.h"
#include "fluidity/pressure/testing/box_scenes.h"
#include "fluidity/pressure/testing/gpu_equation_mirror.h"
#include "fluidity/pressure/testing/pressure_scenes.h"
#include "fluidity/pressure/testing/scene_runs.h"

namespace fluidity::pressure {
namespace {

using Clock = std::chrono::steady_clock;

// One scene on both processors: the CPU run (the scene and its inputs) and the mirror on the GPU.
struct SceneOnBothProcessors {
  std::unique_ptr<SceneRun> run;
  std::unique_ptr<GpuEquationMirror> mirror;
};

// Builds the run of `spec` on the CPU and its mirror over the grid of `spec` on the GPU. Null members when a builder
// failed (a gtest failure is recorded).
SceneOnBothProcessors BuildSceneOnBothProcessors(const SceneRunSpec& spec) {
  SceneOnBothProcessors both;
  both.run = BuildSceneRun(spec);
  EXPECT_NE(both.run, nullptr) << spec.name;
  if (both.run == nullptr) {
    return both;
  }
  std::expected<grid::TestGrid, grid::GridFailure> gpu_grid = spec.build_grid(RunOn::kGpu);
  EXPECT_TRUE(gpu_grid.has_value()) << spec.name;
  if (!gpu_grid.has_value()) {
    return both;
  }
  both.mirror = BuildGpuEquationMirror(std::move(*gpu_grid), both.run->inputs);
  EXPECT_NE(both.mirror, nullptr) << spec.name;
  return both;
}

// Runs BuildPressureEquations and SolvePressure with the default settings on the GPU for `mirror`, into arrays that
// start at kUnwrittenPressure and kUnwrittenVelocity, and reads the outcome back to the CPU.
SolvedFields SolveMirrorOnGpu(GpuEquationMirror& mirror) {
  SolvedFields outcome;
  PressureBuffers& buffers = *mirror.held.buffers;
  const std::size_t cell_place_count = std::size_t{mirror.block_count} * grid::kCellPlacesPerBlock;
  const std::size_t face_place_count = std::size_t{mirror.block_count} * grid::kFacePlacesPerBlock;
  const std::vector<double> cell_sentinels(cell_place_count, kUnwrittenPressure);
  const std::vector<double> face_sentinels(face_place_count, kUnwrittenVelocity);
  std::optional<grid::CellValues<double>> pressure = BuildGpuCellValues<double>(mirror, cell_sentinels);
  std::optional<grid::FaceValues<double>> velocity = BuildGpuFaceValues<double>(mirror, face_sentinels);
  EXPECT_TRUE(pressure.has_value() && velocity.has_value());
  if (!pressure.has_value() || !velocity.has_value()) {
    outcome.failure = PressureFailure{.error = PressureError::kOutOfMemory};
    return outcome;
  }
  const std::expected<PressureEquations, PressureFailure> equations = BuildPressureEquations(mirror.inputs, buffers);
  if (!equations.has_value()) {
    outcome.failure = equations.error();
    return outcome;
  }
  const SolveSettings settings;
  SolvedArrays outputs = {.pressure = &*pressure, .velocity_after_pressure = &*velocity};
  const std::expected<SolveResult, PressureFailure> solved =
      SolvePressure(*equations, settings, nullptr, outputs, buffers);
  if (!solved.has_value()) {
    outcome.failure = solved.error();
    return outcome;
  }
  outcome.result = *solved;
  outcome.equation_count = equations->equation_count;
  outcome.pressure = ReadGpuValues(*pressure, cell_place_count);
  outcome.velocity_after_pressure = ReadGpuValues(*velocity, face_place_count);
  std::vector<PressureBlob> blobs(equations->blobs.size());
  if (!blobs.empty()) {
    const std::expected<void, BufferError> read =
        ReadBuffer<PressureBlob>(ToPressureArrays(buffers).blobs, 0, std::span<PressureBlob>(blobs));
    EXPECT_TRUE(read.has_value());
  }
  for (const PressureBlob& blob : blobs) {
    outcome.blob_pressure_offsets.push_back(blob.pressure_offset);
  }
  EXPECT_EQ(outcome.pressure.size(), cell_place_count);
  EXPECT_EQ(outcome.velocity_after_pressure.size(), face_place_count);
  return outcome;
}

// Checks that two lists of words are the same, and names the first word that differs.
void CheckSameWords(
    const std::string& where,
    const std::vector<std::uint64_t>& expected,
    const std::vector<std::uint64_t>& actual
) {
  ASSERT_EQ(expected.size(), actual.size()) << where;
  for (std::size_t word = 0; word < expected.size(); ++word) {
    ASSERT_EQ(expected[word], actual[word]) << where << ": word " << word;
  }
}

// A failure of one scene does not stop the later scenes: the GPU's words of every scene reach the digest, the words of
// a failure included, before the scene is compared.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(PressureScenes, OnGpu_MatchesCpu) {
  const std::vector<SceneRunSpec> specs = BuildSceneRunSpecs();
  ASSERT_FALSE(specs.empty());
  for (const SceneRunSpec& spec : specs) {
    SceneOnBothProcessors both = BuildSceneOnBothProcessors(spec);
    if (both.run == nullptr || both.mirror == nullptr) {
      ADD_FAILURE() << spec.name << ": the scene or its mirror was not built";
      continue;
    }
    const SolvedFields cpu = SolveSceneRunOnCpu(*both.run);
    const SolvedFields gpu = SolveMirrorOnGpu(*both.mirror);
    const std::vector<std::uint64_t> gpu_words = ToSolveWords(gpu);
    WriteResultDigest("A whole liquid scene on the GPU, " + spec.name, std::span<const std::uint64_t>(gpu_words));
    // A scene that is not accepted on the CPU, or without equations, would match a GPU half that fails at once.
    EXPECT_TRUE(cpu.result.has_value()) << spec.name;
    EXPECT_GT(cpu.equation_count, std::uint32_t{0}) << spec.name;
    EXPECT_TRUE(gpu.result.has_value()) << spec.name << ": the GPU gave failure "
                                        << static_cast<int>(gpu.failure.value_or(PressureFailure{}).error);
    if (!cpu.result.has_value() || !gpu.result.has_value()) {
      continue;
    }
    EXPECT_EQ(gpu.result->iteration_count, cpu.result->iteration_count) << spec.name;
    EXPECT_EQ(gpu.result->restart_count, cpu.result->restart_count) << spec.name;
    CheckSameWords(spec.name, ToSolveWords(cpu), gpu_words);
  }
}

// The gas box of committed gas pressure 150 Pa, with no list of air pockets in the inputs: the mirror must copy the
// gas arrays whenever they are given, so the GPU solve reads the gas pressure and gives the CPU's words. A mirror that
// copied them only with pockets would leave the arrays unfilled and the GPU's pressure would differ.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(PressureScenes, OnGpuGasWithoutAirPockets_MatchesCpu) {
  const std::vector<SceneRunSpec> specs = BuildSceneRunSpecs();
  const std::string gas_box_name = "gas box, committed gas pressure 150 Pa";
  const auto found = std::ranges::find_if(specs, [&gas_box_name](const SceneRunSpec& spec) {
    return spec.name == gas_box_name;
  });
  ASSERT_NE(found, specs.end());
  const std::unique_ptr<SceneRun> run = BuildSceneRun(*found);
  ASSERT_NE(run, nullptr);
  run->inputs.air_pockets = nullptr;
  ASSERT_NE(run->inputs.gas_pressure_above_atmosphere, nullptr);
  ASSERT_NE(run->inputs.holds_tracked_gas, nullptr);
  std::expected<grid::TestGrid, grid::GridFailure> gpu_grid = found->build_grid(RunOn::kGpu);
  ASSERT_TRUE(gpu_grid.has_value());
  const std::unique_ptr<GpuEquationMirror> mirror = BuildGpuEquationMirror(std::move(*gpu_grid), run->inputs);
  ASSERT_NE(mirror, nullptr);
  EXPECT_EQ(mirror->inputs.air_pockets, nullptr);
  EXPECT_EQ(mirror->inputs.gas_pressure_above_atmosphere, &mirror->gas_pressure_above_atmosphere);
  EXPECT_EQ(mirror->inputs.holds_tracked_gas, &mirror->holds_tracked_gas);
  const SolvedFields cpu = SolveSceneRunOnCpu(*run);
  const SolvedFields gpu = SolveMirrorOnGpu(*mirror);
  ASSERT_TRUE(cpu.result.has_value());
  ASSERT_TRUE(gpu.result.has_value()) << static_cast<int>(gpu.failure.value_or(PressureFailure{}).error);
  EXPECT_GT(cpu.equation_count, std::uint32_t{0});
  const std::vector<std::uint64_t> gpu_words = ToSolveWords(gpu);
  CheckSameWords(gas_box_name + ", no air pockets", ToSolveWords(cpu), gpu_words);
  WriteResultDigest("The gas box without air pockets on the GPU", std::span<const std::uint64_t>(gpu_words));
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(PressureScenes, OnGpuRepeatRun_SameFields) {
  const std::vector<SceneRunSpec> specs = BuildSceneRunSpecs();
  ASSERT_FALSE(specs.empty());
  for (const SceneRunSpec& spec : specs) {
    SceneOnBothProcessors first_scene = BuildSceneOnBothProcessors(spec);
    ASSERT_NE(first_scene.mirror, nullptr) << spec.name;
    const SolvedFields first = SolveMirrorOnGpu(*first_scene.mirror);
    ASSERT_TRUE(first.result.has_value()) << spec.name;
    const std::vector<std::uint64_t> first_words = ToSolveWords(first);

    const SolvedFields same_mirror_again = SolveMirrorOnGpu(*first_scene.mirror);
    ASSERT_TRUE(same_mirror_again.result.has_value()) << spec.name;
    CheckSameWords(spec.name + ", the same mirror again", first_words, ToSolveWords(same_mirror_again));

    SceneOnBothProcessors second_scene = BuildSceneOnBothProcessors(spec);
    ASSERT_NE(second_scene.mirror, nullptr) << spec.name;
    const SolvedFields built_again = SolveMirrorOnGpu(*second_scene.mirror);
    ASSERT_TRUE(built_again.result.has_value()) << spec.name;
    CheckSameWords(spec.name + ", a mirror built again", first_words, ToSolveWords(built_again));
  }
}

constexpr std::int32_t kBigCellsPerAxis = 128;  // Cells on each axis of the big box: 2,097,152 cells.
constexpr double kBigPushSpeed = 0.1;  // m/s along +x of the driven plane x = 0.

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(PressureScenes, TwoMillionEquations_Converges) {
  const grid::CellCoord cell_counts = {.x = kBigCellsPerAxis, .y = kBigCellsPerAxis, .z = kBigCellsPerAxis};
  std::unique_ptr<BoxScene> box = BuildBoxScene(cell_counts, BoxBuffers::kLeaveOut);
  ASSERT_NE(box, nullptr);
  box->MakeAllLiquid();
  box->OpenPieces();
  // The plane x = 0 pushes kBigPushSpeed into every piece of its side; the cells of the opposite layer take the same
  // volume rate out, so the sealed blob has nothing left over.
  const double push_rate = kBigPushSpeed * kBoxPieceArea;  // m3/s through each piece.
  box->DriveLowSideOfX(push_rate);
  for (std::int32_t y_index = 0; y_index < kBigCellsPerAxis; ++y_index) {
    for (std::int32_t z_index = 0; z_index < kBigCellsPerAxis; ++z_index) {
      box->arrays.added_volume_rate.data()[box->PlaceOf({.x = kBigCellsPerAxis - 1, .y = y_index, .z = z_index})] =
          -push_rate;
    }
  }
  const std::uint32_t block_count = box->block_count;
  ASSERT_EQ(std::size_t{block_count} * grid::kCellPlacesPerBlock, std::size_t{2097152});

  const std::vector<MemoryEstimateEntry> estimate =
      BuildPressureMemoryEstimate(BuildSizesForBlocks(block_count), RunOn::kGpu);
  const MemoryCounts counts = {
      .cell_blocks = block_count,
      .cell_places = std::uint64_t{block_count} * grid::kCellPlacesPerBlock,
      .face_places = std::uint64_t{block_count} * grid::kFacePlacesPerBlock,
      .corner_places = std::uint64_t{block_count} * grid::kCornerPlacesPerBlock,
  };
  const std::uint64_t buffer_bytes = ComputeRunMemoryBytes(estimate, counts, MemoryWhere::kRunOn);
  std::cout << "[ INFO ] pressure buffers of 2,097,152 equations on the GPU: " << buffer_bytes << " bytes\n";

  std::expected<grid::TestGrid, grid::GridFailure> gpu_grid =
      BuildBoxGrid(RunOn::kGpu, {.x = 0.0, .y = 0.0, .z = 0.0}, kBoxCellWidth, cell_counts);
  ASSERT_TRUE(gpu_grid.has_value());
  // The mirror keeps room for the two arrays of the solve only: the default 48 arrays of a face place each would take
  // 3 GB of this box.
  constexpr std::size_t kSolveArrayCount = 2;
  std::unique_ptr<GpuEquationMirror> mirror =
      BuildGpuEquationMirror(std::move(*gpu_grid), box->inputs(), kSolveArrayCount);
  ASSERT_NE(mirror, nullptr);

  const Clock::time_point start = Clock::now();
  const SolvedFields outcome = SolveMirrorOnGpu(*mirror);
  const double elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
  ASSERT_TRUE(outcome.result.has_value()) << static_cast<int>(outcome.failure.value_or(PressureFailure{}).error);
  EXPECT_EQ(outcome.equation_count, std::uint32_t{2097152});
  const SolveSettings default_settings;
  const SolveResult& result = *outcome.result;
  EXPECT_GE(result.iteration_count, 1);
  EXPECT_LE(result.iteration_count, default_settings.max_iterations);
  EXPECT_LE(result.report.max_volume_error_rate, default_settings.max_volume_error_rate);
  const double milliseconds_per_iteration = elapsed_ms / static_cast<double>(std::max(result.iteration_count, 1));
  std::cout << "[ INFO ] 2,097,152 equations: " << result.iteration_count << " iterations, " << result.restart_count
            << " restarts, " << milliseconds_per_iteration << " ms per iteration (the build and the solve took "
            << elapsed_ms << " ms)\n";
  WriteResultNote(
      "SolvePressure on the GPU, 128^3 sealed box, 2,097,152 equations: " + std::to_string(result.iteration_count)
      + " iterations, " + std::to_string(milliseconds_per_iteration) + " ms per iteration"
  );
  std::vector<std::uint64_t> words;
  words.push_back(static_cast<std::uint64_t>(result.iteration_count));
  words.push_back(static_cast<std::uint64_t>(result.restart_count));
  for (const double value : outcome.pressure) {
    words.push_back(std::bit_cast<std::uint64_t>(value));
  }
  WriteResultDigest("The 128^3 sealed box on the GPU", std::span<const std::uint64_t>(words));
}

}  // namespace
}  // namespace fluidity::pressure
