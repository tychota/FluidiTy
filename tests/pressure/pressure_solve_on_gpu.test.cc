// Needs a CUDA GPU: label gpu. Built in the CUDA container, run only on the owner's machine with a GPU.
//
// Runs SolvePressure on the GPU (equations, buffers and the arrays of the solve on the GPU) for the mixed-size scene
// with its free solid and a velocity before pressure that gives the solve work to do, the sealed and the open two-cell
// fixtures (the open one has a surface tension term, so the norm of the right side is part of the stop rule), a closed
// box of two cell blocks and a box of two cell blocks with two free solids (several pushes in one cell, two solids on
// one cell, a solid across two cell blocks), and compares each call with the CPU's on the same scene: the pressure and
// the velocity after the pressure at every place, the number of iterations and of restarts, the report, the offset of
// every blob, or the failure. The scenes are built on the CPU and copied to a GPU grid
// (pressure/testing/gpu_equation_mirror.h); the equations and the ladder are built on each processor. The GPU runs the
// same steps as the CPU with contraction off, every sum is one partial for each cell block and the tree, each cell
// gathers its pushes in the order of the sorted pushes, and the scalars of the loop stay on the GPU, so the two are the
// same bytes unless a value is NaN: every comparison is bit for bit. The results of every GPU run go to
// WriteResultDigest, so a repeat run shows that the GPU wrote the same bytes twice. A solve with a limit of one
// iteration must give the CPU's kNotConverged, and a stop requested by the caller is kCancelled on both. A restart is
// compared on the scenes with a free solid at the first limit, halved from the default, at which the CPU solve needs
// one: the first check fails, the loop restarts from the true error, and the check's free solid term runs again on its
// record of its own. Some scene must be accepted, or every comparison would hold for a GPU half that fails at once.
//
// What no case here covers. The sealed cube of the CPU cases (pressure_solve_cases.test.cc) cannot be built on the
// mirror, so it has no GPU case. A stop requested in the middle of a solve has none either: no deterministic moment
// exists to set the flag from outside the launches, so only a flag set before the call is compared (the schedule of the
// reads of the flag, which the CPU solve and the GPU half share, is tested on the CPU:
// pressure_solve_steps_in_every_thread_order.test.cc). A failure of the ladder's pass in the middle of a solve (settled
// on the GPU, the whole pass launched again with the key) has none: no scene gives one, since the build of the ladder
// and the test of the running error turn the inputs that could cause it down first; the packing of its key is tested on
// the CPU, and the pass inside a solve has cases of its own in ladder_on_gpu.test.cc: a failure of its first stage is
// settled into the record and written with the key.

#include <gtest/gtest.h>

#include <atomic>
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
#include "fluidity/base/testing/base_support.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_solve.h"
#include "fluidity/pressure/pressure_solve_gpu.h"
#include "fluidity/pressure/testing/box_scenes.h"
#include "fluidity/pressure/testing/gpu_equation_mirror.h"
#include "fluidity/pressure/testing/held_values.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

// clang-tidy: a test expands one branch for each EXPECT_ macro, so a loop of checks counts as complex.
// NOLINTBEGIN(readability-function-cognitive-complexity)

constexpr double kSentinel = 7777.0;  // Written before a call, so a place the call forgets to write shows.
const SolveSettings kDefaultSettings;

// One scene on both processors: the CPU scene's inputs and buffers, the mirror on the GPU, and the equations built on
// each.
struct Case {
  std::string name;
  EquationInputs cpu_inputs;
  PressureBuffers* cpu_buffers = nullptr;
  std::unique_ptr<GpuEquationMirror> mirror;
  PressureEquations cpu_equations;
  PressureEquations gpu_equations;
};

// The scenes of the cases stay alive here.
struct CaseSet {
  std::vector<std::unique_ptr<EquationScene>> equation_scenes;
  std::vector<std::unique_ptr<BoxScene>> box_scenes;
  std::vector<TwoCellFixture> fixtures;
  std::vector<std::unique_ptr<Case>> cases;
};

std::size_t ComputeCellPlaceCount(const grid::StaggeredGrid& staggered_grid) {
  return std::size_t{staggered_grid.counts().cell_blocks} * grid::kCellPlacesPerBlock;
}

std::size_t ComputeFacePlaceCount(const grid::StaggeredGrid& staggered_grid) {
  return std::size_t{staggered_grid.counts().cell_blocks} * grid::kFacePlacesPerBlock;
}

void ApplyCaseToSet(
    CaseSet& set,
    const std::string& name,
    const EquationInputs& inputs,
    PressureBuffers* buffers,
    std::expected<grid::TestGrid, grid::GridFailure> gpu_grid
) {
  ASSERT_TRUE(gpu_grid.has_value()) << name;
  auto scene_case = std::make_unique<Case>();
  scene_case->name = name;
  scene_case->cpu_inputs = inputs;
  scene_case->cpu_buffers = buffers;
  scene_case->mirror = BuildGpuEquationMirror(std::move(*gpu_grid), inputs);
  ASSERT_NE(scene_case->mirror, nullptr) << name;
  const std::expected<PressureEquations, PressureFailure> cpu = BuildPressureEquations(inputs, *buffers);
  const std::expected<PressureEquations, PressureFailure> gpu =
      BuildPressureEquations(scene_case->mirror->inputs, *scene_case->mirror->held.buffers);
  ASSERT_TRUE(cpu.has_value() && gpu.has_value()) << name;
  scene_case->cpu_equations = *cpu;
  scene_case->gpu_equations = *gpu;
  set.cases.push_back(std::move(scene_case));
}

// The cases that build on the CPU: the mixed-size scene with a velocity before pressure that differs from face to face,
// the sealed two-cell fixture, the open two-cell fixture, a closed box of two cell blocks and a box of two cell blocks
// with two free solids.
CaseSet BuildCases() {
  CaseSet set;
  auto mixed = BuildMixedSizeScene(RunOn::kCpu, {.x = 4, .y = 4, .z = 4}, 0.0);
  EXPECT_TRUE(mixed.has_value());
  if (mixed.has_value()) {
    set.equation_scenes.push_back(std::move(*mixed));
    EquationScene& scene = *set.equation_scenes.back();
    for (std::size_t place = 0; place < ComputeFacePlaceCount(scene.test_grid.grid); ++place) {
      scene.arrays.velocity_before_pressure.data()[place] = 0.05 * std::cos(static_cast<double>(place));
    }
    const contact::DomainBox split_box = {
        .low_corner = {.x = 0.2, .y = 0.2, .z = 0.2},
        .high_corner = {.x = 0.4, .y = 0.4, .z = 0.4},
    };
    ApplyCaseToSet(
        set,
        "mixed-size scene with a free solid",
        scene.inputs(),
        scene.held.buffers.get(),
        BuildTwoLevelGrid(RunOn::kGpu, {.x = 0.0, .y = 0.0, .z = 0.0}, 0.05, {.x = 4, .y = 4, .z = 4}, split_box)
    );
  }
  std::expected<TwoCellFixture, PressureFailure> sealed = BuildTwoCellFixture(2);
  EXPECT_TRUE(sealed.has_value());
  if (sealed.has_value()) {
    set.fixtures.push_back(std::move(*sealed));
    TwoCellFixture& two_cells = set.fixtures.back();
    EquationScene& scene = *two_cells.scene;
    PressureArrays& arrays = ToPressureArrays(*scene.held.buffers);
    arrays.face_piece_geometry.data()[two_cells.outlet_face.value].open_area = 0.0;
    scene.arrays.added_volume_rate.data()[two_cells.large_cell.value] = 0.0;
    scene.arrays.carried_pressure.data()[two_cells.large_cell.value] = 100.0;
    scene.arrays.carried_pressure.data()[two_cells.small_cell.value] = 102.0;
    const contact::DomainBox split_box = {
        .low_corner = {.x = 1.0, .y = 0.0, .z = 0.0},
        .high_corner = {.x = 2.0, .y = 1.0, .z = 1.0},
    };
    ApplyCaseToSet(
        set,
        "sealed two-cell fixture",
        scene.inputs(),
        scene.held.buffers.get(),
        BuildTwoLevelGrid(RunOn::kGpu, {.x = 0.0, .y = 0.0, .z = 0.0}, 0.5, {.x = 2, .y = 1, .z = 1}, split_box)
    );
  }
  std::expected<TwoCellFixture, PressureFailure> open_fixture = BuildTwoCellFixture(1);
  EXPECT_TRUE(open_fixture.has_value());
  if (open_fixture.has_value()) {
    set.fixtures.push_back(std::move(*open_fixture));
    const EquationScene& scene = *set.fixtures.back().scene;
    const contact::DomainBox split_box = {
        .low_corner = {.x = 1.0, .y = 0.0, .z = 0.0},
        .high_corner = {.x = 2.0, .y = 1.0, .z = 1.0},
    };
    ApplyCaseToSet(
        set,
        "open two-cell fixture",
        scene.inputs(),
        scene.held.buffers.get(),
        BuildTwoLevelGrid(RunOn::kGpu, {.x = 0.0, .y = 0.0, .z = 0.0}, 0.5, {.x = 2, .y = 1, .z = 1}, split_box)
    );
  }
  std::unique_ptr<BoxScene> long_box = BuildBoxScene({.x = 8, .y = 4, .z = 4});
  EXPECT_NE(long_box, nullptr);
  if (long_box != nullptr) {
    long_box->MakeAllLiquid();
    long_box->OpenPieces();
    for (std::uint32_t place = 0; place < long_box->CellPlaceCount(); ++place) {
      long_box->arrays.carried_pressure.data()[place] = 50.0 + (0.25 * static_cast<double>(place % 13));
    }
    set.box_scenes.push_back(std::move(long_box));
    const BoxScene& scene = *set.box_scenes.back();
    ApplyCaseToSet(
        set,
        "closed box of two cell blocks",
        scene.inputs(),
        scene.held.buffers.get(),
        BuildBoxGrid(RunOn::kGpu, {.x = 0.0, .y = 0.0, .z = 0.0}, kBoxCellWidth, {.x = 8, .y = 4, .z = 4})
    );
  }
  std::unique_ptr<BoxScene> solids_box = BuildBoxWithTwoFreeSolids();
  EXPECT_NE(solids_box, nullptr);
  if (solids_box != nullptr) {
    set.box_scenes.push_back(std::move(solids_box));
    const BoxScene& scene = *set.box_scenes.back();
    ApplyCaseToSet(
        set,
        "box of two blocks with two free solids",
        scene.inputs(),
        scene.held.buffers.get(),
        BuildBoxGrid(RunOn::kGpu, {.x = 0.0, .y = 0.0, .z = 0.0}, kBoxCellWidth, {.x = 8, .y = 4, .z = 4})
    );
  }
  return set;
}

// The arrays of one solve on one processor and what it gave.
struct SolvedOnProcessor {
  std::optional<SolveResult> result;
  std::optional<PressureFailure> failure;
  std::vector<double> pressure;  // Pa, by cell place; empty after a failure.
  std::vector<double> velocity;  // m/s, by face place; empty after a failure.
  std::vector<double> blob_offsets;  // Pa, one for each blob.
  std::uint64_t step_try = 0;
};

// Runs SolvePressure on the CPU (is_gpu false) or the GPU side of `scene_case` with `settings` and reads back what it
// wrote.
SolvedOnProcessor
ApplySolve(Case& scene_case, bool is_gpu, const SolveSettings& settings, const std::atomic<bool>* cancel) {
  SolvedOnProcessor outcome;
  const grid::StaggeredGrid& staggered_grid = is_gpu ? scene_case.mirror->test_grid.grid : *scene_case.cpu_inputs.grid;
  const std::size_t cell_count = ComputeCellPlaceCount(staggered_grid);
  const std::size_t face_count = ComputeFacePlaceCount(staggered_grid);
  PressureBuffers& buffers = is_gpu ? *scene_case.mirror->held.buffers : *scene_case.cpu_buffers;
  const PressureEquations& equations = is_gpu ? scene_case.gpu_equations : scene_case.cpu_equations;
  const std::vector<double> cell_sentinels(cell_count, kSentinel);
  const std::vector<double> face_sentinels(face_count, kSentinel);
  std::optional<HeldCellValues<double>> cpu_pressure;
  std::optional<HeldFaceValues<double>> cpu_velocity;
  std::optional<grid::CellValues<double>> gpu_pressure;
  std::optional<grid::FaceValues<double>> gpu_velocity;
  SolvedArrays outputs;
  if (is_gpu) {
    gpu_pressure = BuildGpuCellValues<double>(*scene_case.mirror, cell_sentinels);
    gpu_velocity = BuildGpuFaceValues<double>(*scene_case.mirror, face_sentinels);
    EXPECT_TRUE(gpu_pressure.has_value() && gpu_velocity.has_value());
    if (!gpu_pressure.has_value() || !gpu_velocity.has_value()) {
      return outcome;
    }
    outputs = {.pressure = &*gpu_pressure, .velocity_after_pressure = &*gpu_velocity};
  } else {
    cpu_pressure = BuildHeldCellValues<double>(staggered_grid, kSentinel);
    cpu_velocity = BuildHeldFaceValues<double>(staggered_grid, kSentinel);
    EXPECT_TRUE(cpu_pressure.has_value() && cpu_velocity.has_value());
    if (!cpu_pressure.has_value() || !cpu_velocity.has_value()) {
      return outcome;
    }
    outputs = {.pressure = &cpu_pressure->values, .velocity_after_pressure = &cpu_velocity->values};
  }
  const std::expected<SolveResult, PressureFailure> solved =
      SolvePressure(equations, settings, cancel, outputs, buffers);
  outcome.step_try = outputs.step_try;
  if (!solved.has_value()) {
    outcome.failure = solved.error();
    return outcome;
  }
  outcome.result = *solved;
  outcome.pressure.resize(cell_count);
  outcome.velocity.resize(face_count);
  if (is_gpu) {
    EXPECT_TRUE(ReadBuffer<double>(gpu_pressure->buffer(), std::span<double>(outcome.pressure)).has_value());
    EXPECT_TRUE(ReadBuffer<double>(gpu_velocity->buffer(), std::span<double>(outcome.velocity)).has_value());
  } else {
    for (std::size_t place = 0; place < cell_count; ++place) {
      outcome.pressure[place] = cpu_pressure->values.data()[place];
    }
    for (std::size_t place = 0; place < face_count; ++place) {
      outcome.velocity[place] = cpu_velocity->values.data()[place];
    }
  }
  const PressureArrays& arrays = ToPressureArrays(buffers);
  outcome.blob_offsets.resize(equations.blobs.size());
  std::vector<PressureBlob> blobs(equations.blobs.size());
  if (is_gpu) {
    if (!blobs.empty()) {
      EXPECT_TRUE(ReadBuffer<PressureBlob>(arrays.blobs, 0, std::span<PressureBlob>(blobs)).has_value());
    }
  } else {
    for (std::size_t blob = 0; blob < blobs.size(); ++blob) {
      blobs[blob] = arrays.blobs.data()[blob];
    }
  }
  for (std::size_t blob = 0; blob < blobs.size(); ++blob) {
    outcome.blob_offsets[blob] = blobs[blob].pressure_offset;
  }
  return outcome;
}

void CheckSameDoubles(const std::vector<double>& cpu, const std::vector<double>& gpu, const std::string& what) {
  ASSERT_EQ(cpu.size(), gpu.size()) << what;
  for (std::size_t place = 0; place < cpu.size(); ++place) {
    ASSERT_EQ(std::bit_cast<std::uint64_t>(cpu[place]), std::bit_cast<std::uint64_t>(gpu[place]))
        << what << " at " << place;
  }
}

// Compares what the two processors gave: the same success, bit for bit, or the same failure.
void CheckSameOutcome(const SolvedOnProcessor& cpu, const SolvedOnProcessor& gpu, const std::string& name) {
  ASSERT_EQ(cpu.result.has_value(), gpu.result.has_value()) << name;
  EXPECT_EQ(cpu.step_try, gpu.step_try) << name;
  if (!cpu.result.has_value()) {
    ASSERT_TRUE(cpu.failure.has_value() && gpu.failure.has_value()) << name;
    const PressureFailure cpu_failure = cpu.failure.value_or(PressureFailure{});
    const PressureFailure gpu_failure = gpu.failure.value_or(PressureFailure{});
    EXPECT_EQ(gpu_failure.error, cpu_failure.error) << name;
    EXPECT_EQ(gpu_failure.cell_index.value, cpu_failure.cell_index.value) << name;
    EXPECT_EQ(gpu_failure.face_piece_index.value, cpu_failure.face_piece_index.value) << name;
    EXPECT_EQ(std::bit_cast<std::uint64_t>(gpu_failure.magnitude), std::bit_cast<std::uint64_t>(cpu_failure.magnitude))
        << name;
    EXPECT_EQ(std::bit_cast<std::uint64_t>(gpu_failure.limit), std::bit_cast<std::uint64_t>(cpu_failure.limit)) << name;
    return;
  }
  const SolveResult cpu_result = cpu.result.value_or(SolveResult{});
  const SolveResult gpu_result = gpu.result.value_or(SolveResult{});
  EXPECT_EQ(gpu_result.iteration_count, cpu_result.iteration_count) << name;
  EXPECT_EQ(gpu_result.restart_count, cpu_result.restart_count) << name;
  EXPECT_EQ(gpu_result.ladder_rung_count, cpu_result.ladder_rung_count) << name;
  EXPECT_EQ(gpu_result.blobs_without_direct_solve, cpu_result.blobs_without_direct_solve) << name;
  const FlowImbalanceReport& cpu_report = cpu_result.report;
  const FlowImbalanceReport& gpu_report = gpu_result.report;
  EXPECT_EQ(
      std::bit_cast<std::uint64_t>(gpu_report.max_volume_error_rate),
      std::bit_cast<std::uint64_t>(cpu_report.max_volume_error_rate)
  ) << name;
  EXPECT_EQ(gpu_report.worst_cell_index.value, cpu_report.worst_cell_index.value) << name;
  EXPECT_EQ(
      std::bit_cast<std::uint64_t>(gpu_report.net_volume_change),
      std::bit_cast<std::uint64_t>(cpu_report.net_volume_change)
  ) << name;
  EXPECT_EQ(
      std::bit_cast<std::uint64_t>(gpu_report.total_volume_change),
      std::bit_cast<std::uint64_t>(cpu_report.total_volume_change)
  ) << name;
  EXPECT_EQ(
      std::bit_cast<std::uint64_t>(gpu_report.equation_error_norm),
      std::bit_cast<std::uint64_t>(cpu_report.equation_error_norm)
  ) << name;
  CheckSameDoubles(cpu.pressure, gpu.pressure, name + " pressure");
  CheckSameDoubles(cpu.velocity, gpu.velocity, name + " velocity");
  CheckSameDoubles(cpu.blob_offsets, gpu.blob_offsets, name + " blob offsets");
}

std::vector<std::uint64_t> ToDigestWords(const SolvedOnProcessor& outcome) {
  std::vector<std::uint64_t> words;
  words.push_back(
      outcome.result.has_value() ? static_cast<std::uint64_t>(outcome.result.value_or(SolveResult{}).iteration_count)
                                 : ~0ULL
  );
  for (const double value : outcome.pressure) {
    words.push_back(std::bit_cast<std::uint64_t>(value));
  }
  for (const double value : outcome.velocity) {
    words.push_back(std::bit_cast<std::uint64_t>(value));
  }
  return words;
}

TEST(PressureSolve, OnGpu_MatchesCpu) {
  const CaseSet set = BuildCases();
  ASSERT_EQ(set.cases.size(), 5U);
  bool is_any_accepted = false;
  for (const std::unique_ptr<Case>& scene_case : set.cases) {
    const SolvedOnProcessor cpu = ApplySolve(*scene_case, false, kDefaultSettings, nullptr);
    const SolvedOnProcessor gpu = ApplySolve(*scene_case, true, kDefaultSettings, nullptr);
    CheckSameOutcome(cpu, gpu, scene_case->name);
    is_any_accepted = is_any_accepted || gpu.result.has_value();
    const std::vector<std::uint64_t> words = ToDigestWords(gpu);
    WriteResultDigest("The pressure solve on the GPU, " + scene_case->name, std::span<const std::uint64_t>(words));
  }
  EXPECT_TRUE(is_any_accepted);
}

TEST(PressureSolve, OnGpuTwice_SameFields) {
  const CaseSet set = BuildCases();
  ASSERT_FALSE(set.cases.empty());
  for (const std::unique_ptr<Case>& scene_case : set.cases) {
    const SolvedOnProcessor first = ApplySolve(*scene_case, true, kDefaultSettings, nullptr);
    const SolvedOnProcessor second = ApplySolve(*scene_case, true, kDefaultSettings, nullptr);
    EXPECT_EQ(ToDigestWords(first), ToDigestWords(second)) << scene_case->name;
  }
}

TEST(PressureSolve, OnGpuRestart_MatchesCpu) {
  // A limit so small that the kept error meets it and the true error, in the last bits, does not: the first check
  // fails, the solve restarts from the true error and goes on. The scenes with a free solid are tried at the default
  // limit halved up to 40 times until the CPU solve restarts and is accepted; the GPU must then give the same
  // iterations, the same restarts and the same bits. The check's free solid term runs once more for each restart.
  const CaseSet set = BuildCases();
  ASSERT_FALSE(set.cases.empty());
  int restarted_scene_count = 0;
  for (const std::unique_ptr<Case>& scene_case : set.cases) {
    if (scene_case->cpu_inputs.free_solid_pushes.empty()) {
      continue;
    }
    SolveSettings settings;
    SolvedOnProcessor cpu;
    for (int halving = 0; halving < 40; ++halving) {
      cpu = ApplySolve(*scene_case, false, settings, nullptr);
      if (cpu.result.has_value() && cpu.result.value_or(SolveResult{}).restart_count >= 1) {
        break;
      }
      settings.max_volume_error_rate = 0.5 * settings.max_volume_error_rate;
    }
    ASSERT_TRUE(cpu.result.has_value()) << scene_case->name;
    ASSERT_GE(cpu.result.value_or(SolveResult{}).restart_count, 1) << scene_case->name;
    const SolvedOnProcessor gpu = ApplySolve(*scene_case, true, settings, nullptr);
    CheckSameOutcome(cpu, gpu, scene_case->name + ", restart");
    ASSERT_TRUE(gpu.result.has_value()) << scene_case->name;
    ++restarted_scene_count;
    const std::vector<std::uint64_t> words = ToDigestWords(gpu);
    WriteResultDigest(
        "The pressure solve on the GPU after a restart, " + scene_case->name,
        std::span<const std::uint64_t>(words)
    );
  }
  EXPECT_GE(restarted_scene_count, 1);
}

TEST(PressureSolve, OnGpuIterationLimit_ReportsTheCpuFailure) {
  // One iteration is not enough for the scenes that need more: the failure is kNotConverged at the worst cell of the
  // kept error, the same cell and rate on both.
  const CaseSet set = BuildCases();
  ASSERT_FALSE(set.cases.empty());
  const SolveSettings settings = {.max_iterations = 1};
  bool is_any_failed = false;
  for (const std::unique_ptr<Case>& scene_case : set.cases) {
    const SolvedOnProcessor cpu = ApplySolve(*scene_case, false, settings, nullptr);
    const SolvedOnProcessor gpu = ApplySolve(*scene_case, true, settings, nullptr);
    CheckSameOutcome(cpu, gpu, scene_case->name + ", one iteration");
    is_any_failed = is_any_failed || !cpu.result.has_value();
  }
  EXPECT_TRUE(is_any_failed);
}

TEST(PressureSolve, OnGpuCancel_ReturnsCancelled) {
  // A stop requested before the call is read before the first iteration: kCancelled on both processors, and no valid
  // arrays.
  const CaseSet set = BuildCases();
  ASSERT_FALSE(set.cases.empty());
  const std::atomic<bool> cancel_requested{true};
  for (const std::unique_ptr<Case>& scene_case : set.cases) {
    const SolvedOnProcessor cpu = ApplySolve(*scene_case, false, kDefaultSettings, &cancel_requested);
    const SolvedOnProcessor gpu = ApplySolve(*scene_case, true, kDefaultSettings, &cancel_requested);
    ASSERT_FALSE(gpu.result.has_value()) << scene_case->name;
    ASSERT_TRUE(gpu.failure.has_value()) << scene_case->name;
    EXPECT_EQ(gpu.failure.value_or(PressureFailure{}).error, PressureError::kCancelled) << scene_case->name;
    EXPECT_EQ(gpu.step_try, 0U) << scene_case->name;
    CheckSameOutcome(cpu, gpu, scene_case->name + ", cancelled");
  }
}

TEST(PressureSolve, OnGpuPushesOverTheLimit_AreBadInputAtTheBuild) {
  // The mixed-size scene lists pushes of its free solid. The GPU buffers keep arrays for the limit they were built
  // for, so a list over it is turned down before anything is written, and the equations build again under the limit.
  const CaseSet set = BuildCases();
  ASSERT_FALSE(set.cases.empty());
  Case& scene_case = *set.cases.front();
  ASSERT_GT(scene_case.mirror->inputs.free_solid_pushes.size(), 0U);
  PressureArrays& arrays = ToPressureArrays(*scene_case.mirror->held.buffers);
  const std::uint32_t built_limit = arrays.max_free_solid_pushes;
  arrays.max_free_solid_pushes = 0;
  const std::expected<PressureEquations, PressureFailure> over_limit =
      BuildPressureEquations(scene_case.mirror->inputs, *scene_case.mirror->held.buffers);
  ASSERT_FALSE(over_limit.has_value());
  EXPECT_EQ(over_limit.error().error, PressureError::kBadInput);
  arrays.max_free_solid_pushes = built_limit;
  EXPECT_TRUE(BuildPressureEquations(scene_case.mirror->inputs, *scene_case.mirror->held.buffers).has_value());
}

TEST(PressureSolve, ArrayOnTheCpuBesideBuffersOnTheGpu_IsRunOnCallFailed) {
  const CaseSet set = BuildCases();
  ASSERT_FALSE(set.cases.empty());
  Case& scene_case = *set.cases.front();
  auto pressure = BuildHeldCellValues<double>(*scene_case.cpu_inputs.grid, kSentinel);
  auto velocity = BuildHeldFaceValues<double>(*scene_case.cpu_inputs.grid, kSentinel);
  ASSERT_TRUE(pressure.has_value() && velocity.has_value());
  SolvedArrays outputs = {.pressure = &pressure->values, .velocity_after_pressure = &velocity->values};
  const std::expected<SolveResult, PressureFailure> solved =
      SolvePressure(scene_case.gpu_equations, kDefaultSettings, nullptr, outputs, *scene_case.mirror->held.buffers);
  ASSERT_FALSE(solved.has_value());
  EXPECT_EQ(solved.error().error, PressureError::kRunOnCallFailed);
}

TEST(PressureSolve, StackOfTheGpuFunctions_IsWrittenToTheNotes) {
  std::uint64_t largest_bytes = 0;
  ASSERT_EQ(ReadPressureSolveStackOnGpu(&largest_bytes), RunOnCallStatus::kDone);
  std::cout << "The pressure solve: the GPU function that keeps the most local memory keeps " << largest_bytes
            << " bytes per thread\n";
  WriteResultNote(
      "The pressure solve on the GPU: the most local memory per thread of its GPU functions is "
      + std::to_string(largest_bytes) + " bytes; the driver's default stack is 1024"
  );
  EXPECT_LE(largest_bytes, kPressureSolveStackBytes);
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::pressure
