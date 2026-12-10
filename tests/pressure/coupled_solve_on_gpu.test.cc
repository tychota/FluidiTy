// Needs a CUDA GPU: label gpu. Built in the CUDA container, run only on the owner's machine with a GPU.
//
// Builds the equations, the ladder and the pressure solve on the GPU for the scenes of blocking-material faces and
// sealed gas blobs of Tasks 54 to 56 (pressure/testing/coupled_scenes.h) and compares each call with the CPU's on the
// same scene, bit for bit: the equations, the connections and the blobs, the arrays of the faces (coefficients,
// equations of the two ends, flows) and of the gas (divisor, right side and blob of each connection), the number of
// rungs and the result of one pass down and up the ladder, and the solve (the pressure and the velocity after the
// pressure at every place, the velocity of each material face, the pressure of each sealed gas blob, the iterations,
// the restarts and the report). The scenes are built on the CPU and copied to a GPU grid
// (pressure/testing/gpu_equation_mirror.h, which copies the arrays of the blob of each cell and of the gas pressure and
// gives the buffers room for the lists). The GPU runs the same steps as the CPU with contraction off, each cell gathers
// the faces of its own pieces in the order of the list, each blob sums the connections listed by blob with the partials
// of the per-group rule, and the scalars of the loop stay on the GPU, so the two are the same bytes unless a value is
// NaN. The results of every GPU run go to WriteResultDigest, so a repeat run shows that the GPU wrote the same bytes
// twice.
//
// The solve bounds: a limit of one iteration must give the CPU's kNotConverged, and a limit of zero iterations the
// CPU's failure too, on the same cell with the same magnitude; the tight limit is tried on each scene, and a limit
// that makes the CPU restart from the true error (the kept error meets it, the check does not) is searched for each
// scene, and asserted to restart on the GPU as often, with the same iterations and bytes.

#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/testing/base_support.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/pressure/cell_equation_math.h"
#include "fluidity/pressure/coupled_solve_pieces.h"
#include "fluidity/pressure/flow_imbalance.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_ladder.h"
#include "fluidity/pressure/pressure_solve.h"
#include "fluidity/pressure/solve_pieces_steps.h"
#include "fluidity/pressure/testing/coupled_scenes.h"
#include "fluidity/pressure/testing/gpu_equation_mirror.h"
#include "fluidity/pressure/testing/held_values.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

// clang-tidy: a test expands one branch for each EXPECT_ macro, so a loop of checks counts as complex.
// NOLINTBEGIN(readability-function-cognitive-complexity)

constexpr double kSentinel = 7777.0;  // Written before a call, so a place the call forgets to write shows.
const SolveSettings kDefaultSettings;

// One scene on both processors: the CPU scene, the mirror on the GPU and the equations built on each.
struct Case {
  std::unique_ptr<CoupledScene> scene;
  EquationInputs cpu_inputs;
  std::unique_ptr<GpuEquationMirror> mirror;
  std::expected<PressureEquations, PressureFailure> cpu_equations = std::unexpected(PressureFailure{});
  std::expected<PressureEquations, PressureFailure> gpu_equations = std::unexpected(PressureFailure{});
  [[nodiscard]] const std::string& name() const {
    return scene->name;
  }
  [[nodiscard]] PressureBuffers& cpu_buffers() const {
    return *scene->scene().held.buffers;
  }
  [[nodiscard]] PressureBuffers& gpu_buffers() const {
    return *mirror->held.buffers;
  }
};

std::vector<std::unique_ptr<Case>> BuildCases() {
  std::vector<std::unique_ptr<Case>> cases;
  for (std::unique_ptr<CoupledScene>& scene : BuildCoupledScenes()) {
    auto scene_case = std::make_unique<Case>();
    scene_case->scene = std::move(scene);
    const CoupledScene& coupled = *scene_case->scene;
    scene_case->cpu_inputs = coupled.inputs();
    std::expected<grid::TestGrid, grid::GridFailure> gpu_grid =
        BuildBoxGrid(RunOn::kGpu, {.x = 0.0, .y = 0.0, .z = 0.0}, coupled.scene().cell_width, coupled.cell_count);
    EXPECT_TRUE(gpu_grid.has_value()) << coupled.name;
    if (!gpu_grid.has_value()) {
      return {};
    }
    scene_case->mirror = BuildGpuEquationMirror(std::move(*gpu_grid), scene_case->cpu_inputs);
    EXPECT_NE(scene_case->mirror, nullptr) << coupled.name;
    if (scene_case->mirror == nullptr) {
      return {};
    }
    scene_case->cpu_equations = BuildPressureEquations(scene_case->cpu_inputs, scene_case->cpu_buffers());
    scene_case->gpu_equations = BuildPressureEquations(scene_case->mirror->inputs, scene_case->gpu_buffers());
    EXPECT_TRUE(scene_case->cpu_equations.has_value()) << coupled.name;
    EXPECT_TRUE(scene_case->gpu_equations.has_value()) << coupled.name;
    if (!scene_case->cpu_equations.has_value() || !scene_case->gpu_equations.has_value()) {
      return {};
    }
    cases.push_back(std::move(scene_case));
  }
  return cases;
}

// Reads `count` values of a buffer on its processor.
template <typename Value>
std::vector<Value> ReadValues(const Buffer<Value>& buffer, std::size_t count) {
  std::vector<Value> values(count);
  if (count > 0) {
    EXPECT_TRUE(ReadBuffer<Value>(buffer, 0, std::span<Value>(values)).has_value());
  }
  return values;
}

std::vector<std::uint64_t> ToWords(const std::vector<double>& values) {
  std::vector<std::uint64_t> words;
  words.reserve(values.size());
  for (const double value : values) {
    words.push_back(std::bit_cast<std::uint64_t>(value));
  }
  return words;
}

// Everything the build wrote that the faces and the gas add, read from the buffers of one processor.
struct BuildWords {
  std::vector<std::uint64_t> equations;
  std::vector<std::uint64_t> connections;
  std::vector<std::uint64_t> blobs;
  std::vector<std::uint64_t> faces;
  std::vector<std::uint64_t> gas;
  std::vector<std::uint32_t> equation_of_cell;
};

BuildWords
ReadBuildWords(const PressureEquations& equations, const PressureBuffers& buffers, std::uint32_t block_count) {
  const PressureArrays& arrays = ToPressureArrays(buffers);
  BuildWords words;
  words.equations =
      ToFieldWords(std::span<const CellEquation>(ReadValues(arrays.cell_equations, equations.equation_count)));
  words.connections =
      ToFieldWords(std::span<const CellConnection>(ReadValues(arrays.connections, equations.connection_count)));
  words.blobs = ToFieldWords(std::span<const PressureBlob>(ReadValues(arrays.blobs, equations.blobs.size())));
  words.equation_of_cell = ReadValues(arrays.equation_of_cell, std::size_t{block_count} * 64);
  const std::uint32_t face_count = equations.blocking_material_face_count;
  if (face_count > 0) {
    for (const ConnectionCoefficients& coefficients :
         ReadValues(arrays.blocking_material_face_coefficients, face_count)) {
      words.faces.push_back(std::bit_cast<std::uint64_t>(coefficients.velocity_per_pressure));
      words.faces.push_back(std::bit_cast<std::uint64_t>(coefficients.flow_per_pressure));
    }
    for (const std::size_t end : {std::size_t{0}, std::size_t{1}}) {
      for (const std::uint32_t equation : ReadValues(arrays.blocking_material_list_end_equations[end], face_count)) {
        words.faces.push_back(equation);
      }
      for (const double flow : ReadValues(arrays.blocking_material_list_end_flows[end], face_count)) {
        words.faces.push_back(std::bit_cast<std::uint64_t>(flow));
      }
    }
  }
  const std::uint32_t blob_count = equations.sealed_gas_blob_count;
  if (blob_count > 0) {
    for (const double value : ReadValues(arrays.sealed_gas_divisors, blob_count)) {
      words.gas.push_back(std::bit_cast<std::uint64_t>(value));
    }
    for (const double value : ReadValues(arrays.sealed_gas_right_sides, blob_count)) {
      words.gas.push_back(std::bit_cast<std::uint64_t>(value));
    }
    for (const std::uint32_t blob : ReadValues(arrays.blob_of_connection, std::size_t{block_count} * 240)) {
      words.gas.push_back(blob);
    }
  }
  return words;
}

TEST(CoupledBuild, OnGpu_MatchesCpu) {
  const std::vector<std::unique_ptr<Case>> cases = BuildCases();
  ASSERT_EQ(cases.size(), 6U);
  for (const std::unique_ptr<Case>& scene_case : cases) {
    const std::uint32_t block_count = scene_case->scene->scene().block_count;
    const BuildWords cpu = ReadBuildWords(*scene_case->cpu_equations, scene_case->cpu_buffers(), block_count);
    const BuildWords gpu = ReadBuildWords(*scene_case->gpu_equations, scene_case->gpu_buffers(), block_count);
    EXPECT_EQ(scene_case->gpu_equations->equation_count, scene_case->cpu_equations->equation_count)
        << scene_case->name();
    EXPECT_EQ(scene_case->gpu_equations->connection_count, scene_case->cpu_equations->connection_count)
        << scene_case->name();
    EXPECT_EQ(gpu.equations, cpu.equations) << scene_case->name();
    EXPECT_EQ(gpu.connections, cpu.connections) << scene_case->name();
    EXPECT_EQ(gpu.blobs, cpu.blobs) << scene_case->name();
    EXPECT_EQ(gpu.faces, cpu.faces) << scene_case->name();
    EXPECT_EQ(gpu.gas, cpu.gas) << scene_case->name();
    EXPECT_EQ(gpu.equation_of_cell, cpu.equation_of_cell) << scene_case->name();
    std::vector<std::uint64_t> words = gpu.equations;
    for (const std::uint64_t word : gpu.connections) {
      words.push_back(word);
    }
    for (const std::uint64_t word : gpu.blobs) {
      words.push_back(word);
    }
    for (const std::uint64_t word : gpu.faces) {
      words.push_back(word);
    }
    for (const std::uint64_t word : gpu.gas) {
      words.push_back(word);
    }
    WriteResultDigest("The coupled equations on the GPU, " + scene_case->name(), std::span<const std::uint64_t>(words));
  }
}

// A build that fails must give the CPU's failure: a face with no mass, and a blob whose first cell is no cell of it.
TEST(CoupledBuild, OnGpuWithABadInput_FailsAsTheCpuDoes) {
  std::vector<std::unique_ptr<Case>> cases = BuildCases();
  ASSERT_EQ(cases.size(), 6U);
  Case& faces_case = *cases[1];
  faces_case.scene->faces[2].face_mass = -1.0;
  faces_case.mirror->material_faces[2].face_mass = -1.0;
  const auto cpu_failed = BuildPressureEquations(faces_case.cpu_inputs, faces_case.cpu_buffers());
  const auto gpu_failed = BuildPressureEquations(faces_case.mirror->inputs, faces_case.gpu_buffers());
  ASSERT_FALSE(cpu_failed.has_value());
  ASSERT_FALSE(gpu_failed.has_value());
  EXPECT_EQ(ToFieldWords(gpu_failed.error()), ToFieldWords(cpu_failed.error()));
  Case& gas_case = *cases[2];
  gas_case.scene->column->blobs[0].first_cell_index.value = 0;
  gas_case.mirror->sealed_gas_blobs[0].first_cell_index.value = 0;
  const auto cpu_gas_failed = BuildPressureEquations(gas_case.cpu_inputs, gas_case.cpu_buffers());
  const auto gpu_gas_failed = BuildPressureEquations(gas_case.mirror->inputs, gas_case.gpu_buffers());
  ASSERT_FALSE(cpu_gas_failed.has_value());
  ASSERT_FALSE(gpu_gas_failed.has_value());
  EXPECT_EQ(ToFieldWords(gpu_gas_failed.error()), ToFieldWords(cpu_gas_failed.error()));
}

// ---- The ladder ----

// The pass of the ladder on one processor for a volume error that differs from cell to cell: the rung count and the
// pressure change at every cell place.
struct LadderOnProcessor {
  int rung_count = 0;
  std::vector<double> pressure_change;
};

LadderOnProcessor ApplyLadder(Case& scene_case, bool is_gpu) {
  LadderOnProcessor outcome;
  const PressureEquations& equations = is_gpu ? *scene_case.gpu_equations : *scene_case.cpu_equations;
  PressureBuffers& buffers = is_gpu ? scene_case.gpu_buffers() : scene_case.cpu_buffers();
  const grid::StaggeredGrid& staggered_grid = is_gpu ? scene_case.mirror->test_grid.grid : *scene_case.cpu_inputs.grid;
  const std::size_t cell_count = std::size_t{staggered_grid.counts().cell_blocks} * grid::kCellPlacesPerBlock;
  const std::expected<int, PressureFailure> built = BuildPressureLadder(equations, nullptr, buffers);
  EXPECT_TRUE(built.has_value()) << scene_case.name();
  if (!built.has_value()) {
    return outcome;
  }
  outcome.rung_count = *built;
  std::vector<double> volume_error(cell_count, 0.0);
  for (std::size_t place = 0; place < cell_count; ++place) {
    volume_error[place] = 1e-6 * std::sin(0.37 * static_cast<double>(place)) + 2e-7;
  }
  outcome.pressure_change.assign(cell_count, kSentinel);
  if (is_gpu) {
    auto input = BuildGpuCellValues<double>(*scene_case.mirror, volume_error);
    auto output = BuildGpuCellValues<double>(*scene_case.mirror, outcome.pressure_change);
    EXPECT_TRUE(input.has_value() && output.has_value());
    if (!input.has_value() || !output.has_value()) {
      return outcome;
    }
    EXPECT_TRUE(ApplyPressureLadder(equations, *input, *output, buffers).has_value()) << scene_case.name();
    outcome.pressure_change = ReadValues(output->buffer(), cell_count);
  } else {
    auto input = BuildHeldCellValues<double>(staggered_grid, 0.0);
    auto output = BuildHeldCellValues<double>(staggered_grid, kSentinel);
    EXPECT_TRUE(input.has_value() && output.has_value());
    if (!input.has_value() || !output.has_value()) {
      return outcome;
    }
    for (std::size_t place = 0; place < cell_count; ++place) {
      input->values.data()[place] = volume_error[place];
    }
    EXPECT_TRUE(ApplyPressureLadder(equations, input->values, output->values, buffers).has_value())
        << scene_case.name();
    for (std::size_t place = 0; place < cell_count; ++place) {
      outcome.pressure_change[place] = output->values.data()[place];
    }
  }
  return outcome;
}

TEST(CoupledLadder, OnGpu_MatchesCpu) {
  const std::vector<std::unique_ptr<Case>> cases = BuildCases();
  ASSERT_EQ(cases.size(), 6U);
  for (const std::unique_ptr<Case>& scene_case : cases) {
    const LadderOnProcessor cpu = ApplyLadder(*scene_case, false);
    const LadderOnProcessor gpu = ApplyLadder(*scene_case, true);
    EXPECT_GE(gpu.rung_count, 1) << scene_case->name();
    EXPECT_EQ(gpu.rung_count, cpu.rung_count) << scene_case->name();
    EXPECT_EQ(ToWords(gpu.pressure_change), ToWords(cpu.pressure_change)) << scene_case->name();
    std::vector<std::uint64_t> words = ToWords(gpu.pressure_change);
    WriteResultDigest("The coupled ladder on the GPU, " + scene_case->name(), std::span<const std::uint64_t>(words));
  }
}

// ---- The solve ----

struct SolvedOnProcessor {
  std::optional<SolveResult> result;
  std::optional<PressureFailure> failure;
  std::vector<double> pressure;
  std::vector<double> velocity;
  std::vector<double> material_velocity;
  std::vector<double> gas_pressure;
  std::vector<double> blob_offsets;
  std::uint64_t step_try = 0;
};

SolvedOnProcessor ApplySolve(Case& scene_case, bool is_gpu, const SolveSettings& settings) {
  SolvedOnProcessor outcome;
  const grid::StaggeredGrid& staggered_grid = is_gpu ? scene_case.mirror->test_grid.grid : *scene_case.cpu_inputs.grid;
  const std::size_t cell_count = std::size_t{staggered_grid.counts().cell_blocks} * grid::kCellPlacesPerBlock;
  const std::size_t face_count = std::size_t{staggered_grid.counts().cell_blocks} * grid::kFacePlacesPerBlock;
  PressureBuffers& buffers = is_gpu ? scene_case.gpu_buffers() : scene_case.cpu_buffers();
  const PressureEquations& equations = is_gpu ? *scene_case.gpu_equations : *scene_case.cpu_equations;
  std::vector<double> material_velocity(equations.blocking_material_face_count, kSentinel);
  std::vector<double> gas_pressure(equations.sealed_gas_blob_count, kSentinel);
  std::optional<HeldCellValues<double>> cpu_pressure;
  std::optional<HeldFaceValues<double>> cpu_velocity;
  std::optional<grid::CellValues<double>> gpu_pressure;
  std::optional<grid::FaceValues<double>> gpu_velocity;
  SolvedArrays outputs;
  if (is_gpu) {
    gpu_pressure = BuildGpuCellValues<double>(*scene_case.mirror, std::vector<double>(cell_count, kSentinel));
    gpu_velocity = BuildGpuFaceValues<double>(*scene_case.mirror, std::vector<double>(face_count, kSentinel));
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
  outputs.blocking_material_velocity_after_pressure = std::span<double>(material_velocity);
  outputs.sealed_gas_pressure = std::span<double>(gas_pressure);
  const std::expected<SolveResult, PressureFailure> solved =
      SolvePressure(equations, settings, nullptr, outputs, buffers);
  outcome.step_try = outputs.step_try;
  if (!solved.has_value()) {
    outcome.failure = solved.error();
    return outcome;
  }
  outcome.result = *solved;
  outcome.material_velocity = material_velocity;
  outcome.gas_pressure = gas_pressure;
  if (is_gpu) {
    outcome.pressure = ReadValues(gpu_pressure->buffer(), cell_count);
    outcome.velocity = ReadValues(gpu_velocity->buffer(), face_count);
  } else {
    outcome.pressure.resize(cell_count);
    outcome.velocity.resize(face_count);
    for (std::size_t place = 0; place < cell_count; ++place) {
      outcome.pressure[place] = cpu_pressure->values.data()[place];
    }
    for (std::size_t place = 0; place < face_count; ++place) {
      outcome.velocity[place] = cpu_velocity->values.data()[place];
    }
  }
  const PressureArrays& arrays = ToPressureArrays(buffers);
  const std::vector<PressureBlob> blobs = ReadValues(arrays.blobs, equations.blobs.size());
  for (const PressureBlob& blob : blobs) {
    outcome.blob_offsets.push_back(blob.pressure_offset);
  }
  return outcome;
}

// Compares what the two processors gave: the same success, bit for bit, or the same failure.
void CheckSameOutcome(const SolvedOnProcessor& cpu, const SolvedOnProcessor& gpu, const std::string& name) {
  ASSERT_EQ(cpu.result.has_value(), gpu.result.has_value()) << name;
  EXPECT_EQ(cpu.step_try, gpu.step_try) << name;
  if (!cpu.result.has_value()) {
    ASSERT_TRUE(cpu.failure.has_value() && gpu.failure.has_value()) << name;
    EXPECT_EQ(ToFieldWords(*gpu.failure), ToFieldWords(*cpu.failure)) << name;
    return;
  }
  const SolveResult cpu_result = cpu.result.value_or(SolveResult{});
  const SolveResult gpu_result = gpu.result.value_or(SolveResult{});
  EXPECT_EQ(gpu_result.iteration_count, cpu_result.iteration_count) << name;
  EXPECT_EQ(gpu_result.restart_count, cpu_result.restart_count) << name;
  EXPECT_EQ(gpu_result.ladder_rung_count, cpu_result.ladder_rung_count) << name;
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
  EXPECT_EQ(
      std::bit_cast<std::uint64_t>(gpu_report.max_sealed_gas_volume_error_rate),
      std::bit_cast<std::uint64_t>(cpu_report.max_sealed_gas_volume_error_rate)
  ) << name;
  EXPECT_EQ(ToWords(gpu.pressure), ToWords(cpu.pressure)) << name << " pressure";
  EXPECT_EQ(ToWords(gpu.velocity), ToWords(cpu.velocity)) << name << " velocity";
  EXPECT_EQ(ToWords(gpu.material_velocity), ToWords(cpu.material_velocity)) << name << " material velocity";
  EXPECT_EQ(ToWords(gpu.gas_pressure), ToWords(cpu.gas_pressure)) << name << " gas pressure";
  EXPECT_EQ(ToWords(gpu.blob_offsets), ToWords(cpu.blob_offsets)) << name << " blob offsets";
}

std::vector<std::uint64_t> ToDigestWords(const SolvedOnProcessor& outcome) {
  std::vector<std::uint64_t> words;
  words.push_back(outcome.result.has_value() ? static_cast<std::uint64_t>(outcome.result->iteration_count) : ~0ULL);
  for (const std::vector<double>* values :
       {&outcome.pressure, &outcome.velocity, &outcome.material_velocity, &outcome.gas_pressure}) {
    for (const std::uint64_t word : ToWords(*values)) {
      words.push_back(word);
    }
  }
  return words;
}

TEST(CoupledSolve, OnGpu_MatchesCpu) {
  const std::vector<std::unique_ptr<Case>> cases = BuildCases();
  ASSERT_EQ(cases.size(), 6U);
  bool is_any_accepted = false;
  for (const std::unique_ptr<Case>& scene_case : cases) {
    const SolvedOnProcessor cpu = ApplySolve(*scene_case, false, kDefaultSettings);
    const SolvedOnProcessor gpu = ApplySolve(*scene_case, true, kDefaultSettings);
    CheckSameOutcome(cpu, gpu, scene_case->name());
    is_any_accepted = is_any_accepted || gpu.result.has_value();
    const std::vector<std::uint64_t> words = ToDigestWords(gpu);
    WriteResultDigest(
        "The coupled pressure solve on the GPU, " + scene_case->name(),
        std::span<const std::uint64_t>(words)
    );
  }
  EXPECT_TRUE(is_any_accepted);
}

TEST(CoupledSolve, OnGpuTwice_SameFields) {
  const std::vector<std::unique_ptr<Case>> cases = BuildCases();
  ASSERT_FALSE(cases.empty());
  for (const std::unique_ptr<Case>& scene_case : cases) {
    const SolvedOnProcessor first = ApplySolve(*scene_case, true, kDefaultSettings);
    const SolvedOnProcessor second = ApplySolve(*scene_case, true, kDefaultSettings);
    EXPECT_EQ(ToDigestWords(first), ToDigestWords(second)) << scene_case->name();
  }
}

TEST(CoupledSolve, OnGpuWithTheSolveBounds_MatchesCpu) {
  const std::vector<std::unique_ptr<Case>> cases = BuildCases();
  ASSERT_EQ(cases.size(), 6U);
  for (const std::unique_ptr<Case>& scene_case : cases) {
    for (const int max_iterations : {0, 1}) {
      SolveSettings settings;
      settings.max_iterations = max_iterations;
      const SolvedOnProcessor cpu = ApplySolve(*scene_case, false, settings);
      const SolvedOnProcessor gpu = ApplySolve(*scene_case, true, settings);
      CheckSameOutcome(cpu, gpu, scene_case->name() + ", max_iterations " + std::to_string(max_iterations));
    }
    // The tight limit: the CPU restarts from the true error where it can; the GPU must give the same restarts.
    SolveSettings tight;
    tight.max_volume_error_rate = kDefaultSettings.max_volume_error_rate / 1024.0;
    const SolvedOnProcessor cpu_tight = ApplySolve(*scene_case, false, tight);
    const SolvedOnProcessor gpu_tight = ApplySolve(*scene_case, true, tight);
    CheckSameOutcome(cpu_tight, gpu_tight, scene_case->name() + ", tight limit");
  }
}

// The kept error meets a limit that the check does not only at a limit so tight that the scenes' own tolerance is far
// above it, so the first limit, from the default one divided by 2, 8, 32 and so on, at which the CPU restarts from the
// true error is found for each scene; the GPU must restart as often and end in the same bytes. At least one scene must
// restart, so that the restart of the GPU loop (the true error, the one iteration that follows, the lists of the blobs
// again for the ladder) runs in this test; the restart count is read from the solve's own result.
TEST(CoupledSolve, OnGpuWithALimitThatMakesTheCpuRestart_RestartsAsOftenAndMatchesCpu) {
  const std::vector<std::unique_ptr<Case>> cases = BuildCases();
  ASSERT_EQ(cases.size(), 6U);
  std::size_t restarted_scene_count = 0;
  for (const std::unique_ptr<Case>& scene_case : cases) {
    for (int power_of_two = 1; power_of_two < 44; power_of_two += 2) {
      const double divisor = std::ldexp(1.0, power_of_two);
      SolveSettings tight;
      tight.max_volume_error_rate = kDefaultSettings.max_volume_error_rate / divisor;
      const SolvedOnProcessor cpu = ApplySolve(*scene_case, false, tight);
      if (!cpu.result.has_value() || cpu.result->restart_count == 0) {
        continue;
      }
      const SolvedOnProcessor gpu = ApplySolve(*scene_case, true, tight);
      CheckSameOutcome(cpu, gpu, scene_case->name() + ", limit divided by " + std::to_string(divisor));
      ASSERT_TRUE(gpu.result.has_value()) << scene_case->name();
      EXPECT_GT(gpu.result->restart_count, 0) << scene_case->name();
      EXPECT_EQ(gpu.result->restart_count, cpu.result->restart_count) << scene_case->name();
      ++restarted_scene_count;
      break;
    }
  }
  EXPECT_GE(restarted_scene_count, 1U);
}

// ---- The Task 57-58 forms on GPU equations that hold faces or blobs ----

// What each of these forms must do: fail kRunOnCallFailed at once, before any given buffer or any face is read on the
// host (the buffers and the faces are GPU memory), and write nothing.
void CheckRunOnCallFailed(
    const std::expected<void, PressureFailure>& result,
    const std::string& scene,
    const std::string& form
) {
  ASSERT_FALSE(result.has_value()) << scene << ": " << form;
  EXPECT_EQ(result.error().error, PressureError::kRunOnCallFailed) << scene << ": " << form;
}

TEST(CoupledPieces, OnGpuEquationsWithFacesOrBlobs_TheGivenValueFormsFailBeforeAnyReadAndWriteNothing) {
  const std::vector<std::unique_ptr<Case>> cases = BuildCases();
  ASSERT_EQ(cases.size(), 6U);
  for (const std::unique_ptr<Case>& scene_case : cases) {
    const std::string name = scene_case->name();
    GpuEquationMirror& mirror = *scene_case->mirror;
    const PressureEquations& equations = *scene_case->gpu_equations;
    const std::size_t cell_count = std::size_t{mirror.block_count} * grid::kCellPlacesPerBlock;
    const std::size_t face_place_count = std::size_t{mirror.block_count} * grid::kFacePlacesPerBlock;
    const std::size_t blob_count = std::max<std::size_t>(equations.sealed_gas_blob_count, 1);
    const std::size_t face_count = std::max<std::size_t>(equations.blocking_material_face_count, 1);
    const double not_a_number = std::numeric_limits<double>::quiet_NaN();
    // The values the forms read are not finite or are the sentinel: a read on the host of any of them would crash, and
    // on a later launch would fail kNotFinite or kBadInput instead of kRunOnCallFailed.
    auto pressure = BuildGpuCellValues<double>(mirror, std::vector<double>(cell_count, not_a_number));
    auto velocity = BuildGpuFaceValues<double>(mirror, std::vector<double>(face_place_count, not_a_number));
    auto cell_output = BuildGpuCellValues<double>(mirror, std::vector<double>(cell_count, kSentinel));
    auto face_output = BuildGpuFaceValues<double>(mirror, std::vector<double>(face_place_count, kSentinel));
    ASSERT_TRUE(pressure.has_value() && velocity.has_value() && cell_output.has_value() && face_output.has_value())
        << name;
    std::expected<Buffer<double>, BufferError> gas_input = BuildBuffer<double>(RunOn::kGpu, blob_count);
    std::expected<Buffer<double>, BufferError> gas_output = BuildBuffer<double>(RunOn::kGpu, blob_count);
    std::expected<Buffer<double>, BufferError> material_input = BuildBuffer<double>(RunOn::kGpu, face_count);
    std::expected<Buffer<double>, BufferError> material_output = BuildBuffer<double>(RunOn::kGpu, face_count);
    std::expected<Buffer<double>, BufferError> motion_output = BuildBuffer<double>(RunOn::kGpu, 6);
    ASSERT_TRUE(
        gas_input.has_value() && gas_output.has_value() && material_input.has_value() && material_output.has_value()
        && motion_output.has_value()
    ) << name;
    const std::vector<double> not_a_number_values(face_count, not_a_number);
    const std::vector<double> sentinel_values(std::max(face_count, blob_count), kSentinel);
    ASSERT_TRUE(WriteBuffer<double>(std::span<const double>(not_a_number_values), *material_input).has_value());
    ASSERT_TRUE(
        WriteBuffer<double>(std::span<const double>(sentinel_values.data(), blob_count), *gas_output).has_value()
    );
    ASSERT_TRUE(
        WriteBuffer<double>(std::span<const double>(sentinel_values.data(), face_count), *material_output).has_value()
    );
    const CoupledVelocities coupled = {.blocking_material_velocity = &*material_input, .free_solid_motion = nullptr};
    std::vector<double> host_material_velocity(face_count, kSentinel);
    PressureBuffers& buffers = scene_case->gpu_buffers();
    std::size_t checked_form_count = 0;
    const auto expect_failed = [&](const std::expected<void, PressureFailure>& result, const std::string& form) {
      CheckRunOnCallFailed(result, name, form);
      ++checked_form_count;
    };
    expect_failed(
        ComputePressurePush(equations, *pressure, *gas_input, GivenTerms::kIncluded, *face_output),
        "ComputePressurePush with a blob buffer"
    );
    expect_failed(
        ComputeVolumeError(
            equations,
            *pressure,
            *gas_input,
            *velocity,
            GivenTerms::kIncluded,
            *cell_output,
            *gas_output
        ),
        "ComputeVolumeError with a blob buffer"
    );
    expect_failed(
        ComputeVolumeError(
            equations,
            *pressure,
            *gas_input,
            *velocity,
            coupled,
            GivenTerms::kLeftOut,
            *cell_output,
            *gas_output
        ),
        "ComputeVolumeError with the given velocities"
    );
    expect_failed(
        ComputeOwnWeight(equations, nullptr, *cell_output, *gas_output),
        "ComputeOwnWeight with a blob buffer"
    );
    expect_failed(
        ComputeOwnWeight(equations, nullptr, &*material_input, *cell_output, *gas_output),
        "ComputeOwnWeight with a scale of the faces"
    );
    expect_failed(
        ComputeStartPressure(equations, *cell_output, *gas_output),
        "ComputeStartPressure with a blob buffer"
    );
    expect_failed(
        ComputeBlockingMaterialVelocities(equations, *pressure, std::span<double>(host_material_velocity)),
        "ComputeBlockingMaterialVelocities"
    );
    expect_failed(ComputeCoupledPush(equations, *pressure, *material_output, *motion_output), "ComputeCoupledPush");
    for (const bool is_given : {false, true}) {
      const std::expected<FlowImbalanceReport, PressureFailure> checked = is_given
          ? CheckFlowImbalance(equations, *pressure, *gas_input, *velocity, coupled, kDefaultSettings, buffers)
          : CheckFlowImbalance(equations, *pressure, *gas_input, *velocity, kDefaultSettings, buffers);
      ASSERT_FALSE(checked.has_value()) << name;
      EXPECT_EQ(checked.error().error, PressureError::kRunOnCallFailed) << name;
      ++checked_form_count;
    }
    EXPECT_EQ(checked_form_count, 10U) << name;
    // Nothing was written: every output still holds the sentinel.
    for (const double value : ReadValues(cell_output->buffer(), cell_count)) {
      EXPECT_EQ(value, kSentinel) << name;
    }
    for (const double value : ReadValues(face_output->buffer(), face_place_count)) {
      EXPECT_EQ(value, kSentinel) << name;
    }
    for (const double value : ReadValues(*gas_output, blob_count)) {
      EXPECT_EQ(value, kSentinel) << name;
    }
    for (const double value : ReadValues(*material_output, face_count)) {
      EXPECT_EQ(value, kSentinel) << name;
    }
    for (const double value : host_material_velocity) {
      EXPECT_EQ(value, kSentinel) << name;
    }
    // The forms without a blob buffer on a scene with faces and no blob: kRunOnCallFailed from the launch's own guard,
    // and on a scene with a blob kBadInput (the far-end pressure of a blob is an input they lack).
    const bool has_blob = equations.sealed_gas_blob_count > 0;
    const std::expected<void, PressureFailure> plain =
        ComputePressurePush(equations, *pressure, GivenTerms::kIncluded, *face_output);
    ASSERT_FALSE(plain.has_value()) << name;
    EXPECT_EQ(plain.error().error, has_blob ? PressureError::kBadInput : PressureError::kRunOnCallFailed) << name;
  }
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::pressure
