// Needs a CUDA GPU: label gpu. Built in the CUDA container, run only on the owner's machine with a GPU.
//
// Runs the coupled solve pieces of pressure/coupled_solve_pieces.h on equations built on the GPU and on the CPU, for
// the scenes of blocking-material faces and sealed gas blobs (pressure/testing/coupled_scenes.h) and
// for the scene of two free solids with three faces added, and compares every result bit for bit: the cell,
// face and blob values that each form writes, the report of the checks, and the failure of a form that fails. The
// scenes are built on the CPU and copied to a GPU grid (pressure/testing/gpu_equation_mirror.h).
//   CoupledSolvePieces   the forms of the elimination of the faces: the push, the volume error, the own weight and the
//   start
//                        pressure with a blob buffer, the velocities of the faces after a pressure, and the check of a
//                        solve with its sealed gas pressures given, on the pressure that SolvePressure found.
//   CoupledVelocityPieces the forms of the joint solve: the volume error with given material velocities,
//                        free-solid motions and motion before pressure, the push on each face and on each free solid
//                        (each solid's sums per group of pushes, then a tree), the own weight with the scale of the
//                        faces, and the check with the velocities given.
// The GPU runs the same steps as the CPU with contraction off, each cell gathers the faces and the pushes of its own
// pieces in the CPU's order, each blob sums its connections by the per-group rule, and each free solid sums its groups'
// partials in ascending cell block, so the two are the same bytes unless a value is NaN; the design asks 1e-12 of its
// scale, this test asks for the same bits. The results of every GPU run go to WriteResultDigest, so a repeat run shows
// that the GPU wrote the same bytes twice.
//
// The forms fail the way the CPU's do: a material velocity or a motion that is not finite (the lowest face or entry), a
// scale of the faces that is negative, and a motion before pressure that is not finite in the equations' own array (a
// CPU array on both processors) give the same status and failure on the GPU as on the CPU, and write nothing.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <initializer_list>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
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
#include "fluidity/pressure/coupled_solve_pieces.h"
#include "fluidity/pressure/flow_imbalance.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_solve.h"
#include "fluidity/pressure/solve_pieces_steps.h"
#include "fluidity/pressure/testing/box_scenes.h"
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
struct Twin {
  std::string name;
  std::unique_ptr<CoupledScene> coupled;  // Null for the scene of the free solids.
  std::unique_ptr<BoxScene> box;  // Null for a coupled scene.
  std::vector<BlockingMaterialFace> faces;  // Of the box.
  std::vector<double> motion_before_pressure;  // Of the box.
  EquationInputs cpu_inputs;
  std::unique_ptr<GpuEquationMirror> mirror;
  std::expected<PressureEquations, PressureFailure> cpu_equations = std::unexpected(PressureFailure{});
  std::expected<PressureEquations, PressureFailure> gpu_equations = std::unexpected(PressureFailure{});
  PressureBuffers* cpu_buffers = nullptr;
  const grid::StaggeredGrid* cpu_grid = nullptr;
  grid::CellCoord cell_count{.x = 4, .y = 4, .z = 4};
  double cell_width = kBoxCellWidth;
  [[nodiscard]] PressureBuffers& gpu_buffers() const {
    return *mirror->held.buffers;
  }
};

// Builds the mirror and the equations of a twin whose CPU inputs and buffers are set.
bool BuildMirrorAndEquationsOfTwin(Twin& twin) {
  std::expected<grid::TestGrid, grid::GridFailure> gpu_grid =
      BuildBoxGrid(RunOn::kGpu, {.x = 0.0, .y = 0.0, .z = 0.0}, twin.cell_width, twin.cell_count);
  EXPECT_TRUE(gpu_grid.has_value()) << twin.name;
  if (!gpu_grid.has_value()) {
    return false;
  }
  twin.mirror = BuildGpuEquationMirror(std::move(*gpu_grid), twin.cpu_inputs);
  EXPECT_NE(twin.mirror, nullptr) << twin.name;
  if (twin.mirror == nullptr) {
    return false;
  }
  twin.cpu_equations = BuildPressureEquations(twin.cpu_inputs, *twin.cpu_buffers);
  twin.gpu_equations = BuildPressureEquations(twin.mirror->inputs, twin.gpu_buffers());
  EXPECT_TRUE(twin.cpu_equations.has_value()) << twin.name;
  EXPECT_TRUE(twin.gpu_equations.has_value()) << twin.name;
  return twin.cpu_equations.has_value() && twin.gpu_equations.has_value();
}

// The two cells at the ends of a face that is added to the scene of the free solids.
struct FaceEnds {
  grid::CellCoord low;
  grid::CellCoord high;
};

std::vector<std::unique_ptr<Twin>> BuildTwins() {
  std::vector<std::unique_ptr<Twin>> twins;
  for (std::unique_ptr<CoupledScene>& scene : BuildCoupledScenes()) {
    auto twin = std::make_unique<Twin>();
    twin->name = scene->name;
    twin->coupled = std::move(scene);
    twin->cpu_inputs = twin->coupled->inputs();
    twin->cpu_buffers = twin->coupled->scene().held.buffers.get();
    twin->cpu_grid = &twin->coupled->scene().test_grid.grid;
    twin->cell_count = twin->coupled->cell_count;
    twin->cell_width = twin->coupled->scene().cell_width;
    if (!BuildMirrorAndEquationsOfTwin(*twin)) {
      return {};
    }
    twins.push_back(std::move(twin));
  }
  // The scene of the two free solids with three faces: one with an air cell at its low end, one between two
  // liquid cells that a solid pushes, one between two liquid cells of the second cell block.
  auto solids = std::make_unique<Twin>();
  solids->name = "two free solids and three faces";
  solids->box = BuildBoxWithTwoFreeSolids(4);
  if (solids->box == nullptr) {
    ADD_FAILURE() << "the scene of two free solids did not build";
    return {};
  }
  const BoxScene& box = *solids->box;
  const std::array<FaceEnds, 3> face_cells = {
      FaceEnds{.low = {.x = 0, .y = 0, .z = 0}, .high = {.x = 0, .y = 0, .z = 1}},
      FaceEnds{.low = {.x = 1, .y = 1, .z = 1}, .high = {.x = 2, .y = 1, .z = 1}},
      FaceEnds{.low = {.x = 5, .y = 2, .z = 1}, .high = {.x = 6, .y = 2, .z = 1}},
  };
  for (const FaceEnds& ends : face_cells) {
    solids->faces.push_back({
        .face_piece_index = box.FindFaceBetween(ends.low, ends.high),
        .material_set = 0,
        .blocked_area = 0.01,
        .face_mass = 0.5,
        .velocity_before_pressure = 0.03,
        .coverage_volume_rate = 1e-5,
    });
  }
  std::ranges::sort(solids->faces, [](const BlockingMaterialFace& left, const BlockingMaterialFace& right) {
    return left.face_piece_index.value < right.face_piece_index.value;
  });
  for (std::size_t entry = 0; entry < 12; ++entry) {
    solids->motion_before_pressure.push_back(0.004 * std::sin(static_cast<double>(entry) + 2.0));
  }
  solids->cpu_inputs = box.inputs();
  solids->cpu_inputs.blocking_material_faces = std::span<const BlockingMaterialFace>(solids->faces);
  solids->cpu_inputs.free_solid_motion_before_pressure = std::span<const double>(solids->motion_before_pressure);
  solids->cpu_buffers = box.held.buffers.get();
  solids->cpu_grid = &box.test_grid.grid;
  solids->cell_count = {.x = 8, .y = 4, .z = 4};
  solids->cell_width = box.cell_width;
  if (!BuildMirrorAndEquationsOfTwin(*solids)) {
    return {};
  }
  twins.push_back(std::move(solids));
  return twins;
}

// ---- Arrays on one processor ----

struct CellArray {
  std::unique_ptr<HeldCellValues<double>> on_cpu;
  std::optional<grid::CellValues<double>> on_gpu;
  [[nodiscard]] grid::CellValues<double>& values() {
    return on_gpu.has_value() ? *on_gpu : on_cpu->values;
  }
  [[nodiscard]] std::vector<double> Read(std::size_t count) const {
    if (on_gpu.has_value()) {
      return ReadGpuValues(*on_gpu, count);
    }
    std::vector<double> values(count);
    for (std::size_t place = 0; place < count; ++place) {
      values[place] = on_cpu->values.data()[place];
    }
    return values;
  }
};

struct FaceArray {
  std::unique_ptr<HeldFaceValues<double>> on_cpu;
  std::optional<grid::FaceValues<double>> on_gpu;
  [[nodiscard]] grid::FaceValues<double>& values() {
    return on_gpu.has_value() ? *on_gpu : on_cpu->values;
  }
  [[nodiscard]] std::vector<double> Read(std::size_t count) const {
    if (on_gpu.has_value()) {
      return ReadGpuValues(*on_gpu, count);
    }
    std::vector<double> values(count);
    for (std::size_t place = 0; place < count; ++place) {
      values[place] = on_cpu->values.data()[place];
    }
    return values;
  }
};

// One processor's side of a twin: its equations, buffers and the arrays it builds.
struct Side {
  Twin* twin = nullptr;
  bool is_gpu = false;
  const PressureEquations* equations = nullptr;
  PressureBuffers* buffers = nullptr;
  std::size_t cell_count = 0;
  std::size_t face_count = 0;

  [[nodiscard]] RunOn run_on() const {
    return is_gpu ? RunOn::kGpu : RunOn::kCpu;
  }
  [[nodiscard]] CellArray BuildCells(const std::vector<double>& values) const {
    CellArray array;
    if (is_gpu) {
      array.on_gpu = BuildGpuCellValues<double>(*twin->mirror, values);
      EXPECT_TRUE(array.on_gpu.has_value());
    } else {
      array.on_cpu = BuildHeldCellValuesOnHeap<double>(*twin->cpu_grid, 0.0);
      EXPECT_NE(array.on_cpu, nullptr);
      if (array.on_cpu != nullptr) {
        for (std::size_t place = 0; place < values.size(); ++place) {
          array.on_cpu->values.data()[place] = values[place];
        }
      }
    }
    return array;
  }
  [[nodiscard]] FaceArray BuildFaces(const std::vector<double>& values) const {
    FaceArray array;
    if (is_gpu) {
      array.on_gpu = BuildGpuFaceValues<double>(*twin->mirror, values);
      EXPECT_TRUE(array.on_gpu.has_value());
    } else {
      array.on_cpu = BuildHeldFaceValuesOnHeap<double>(*twin->cpu_grid, 0.0);
      EXPECT_NE(array.on_cpu, nullptr);
      if (array.on_cpu != nullptr) {
        for (std::size_t place = 0; place < values.size(); ++place) {
          array.on_cpu->values.data()[place] = values[place];
        }
      }
    }
    return array;
  }
  // A buffer of `values` on this processor; at least one entry, so a scene with no face or blob still has a buffer.
  [[nodiscard]] Buffer<double> BuildBufferOf(std::vector<double> values) const {
    if (values.empty()) {
      values.push_back(0.0);
    }
    return BuildBufferHolding(run_on(), values);
  }
};

std::vector<Side> BuildSides(Twin& twin) {
  const std::size_t cell_count = std::size_t{twin.mirror->block_count} * grid::kCellPlacesPerBlock;
  const std::size_t face_count = std::size_t{twin.mirror->block_count} * grid::kFacePlacesPerBlock;
  Side on_cpu;
  on_cpu.twin = &twin;
  on_cpu.is_gpu = false;
  on_cpu.equations = &*twin.cpu_equations;
  on_cpu.buffers = twin.cpu_buffers;
  on_cpu.cell_count = cell_count;
  on_cpu.face_count = face_count;
  Side on_gpu = on_cpu;
  on_gpu.is_gpu = true;
  on_gpu.equations = &*twin.gpu_equations;
  on_gpu.buffers = &twin.gpu_buffers();
  std::vector<Side> sides;
  sides.push_back(on_cpu);
  sides.push_back(on_gpu);
  return sides;
}

// ---- The patterns the pieces are given ----

struct Patterns {
  std::vector<double> pressure;
  std::vector<double> velocity;
  std::vector<double> connection_scale;
  std::vector<double> gas_pressure;
  std::vector<double> material_velocity;
  std::vector<double> material_face_scale;
  std::vector<double> motion;
};

Patterns BuildPatterns(const Twin& twin) {
  const EquationArrays& record = *twin.cpu_equations->arrays;
  const std::size_t cell_count = std::size_t{record.cell_block_count} * grid::kCellPlacesPerBlock;
  const std::size_t face_count = std::size_t{record.cell_block_count} * grid::kFacePlacesPerBlock;
  Patterns patterns;
  for (std::size_t place = 0; place < cell_count; ++place) {
    patterns.pressure.push_back(100.0 + (7.0 * static_cast<double>(place % 5)) + (0.001 * static_cast<double>(place)));
  }
  for (std::size_t place = 0; place < face_count; ++place) {
    patterns.velocity.push_back(twin.cpu_inputs.velocity_before_pressure->data()[place]);
    patterns.connection_scale.push_back(0.25 + (0.75 * static_cast<double>(place % 4) / 3.0));
  }
  for (std::uint32_t index = 0; index < record.connection_count; ++index) {
    const std::size_t place = record.connections[index].face_piece_index.value;
    patterns.velocity[place] += 0.1 * std::sin(static_cast<double>(place) + 1.0);
  }
  for (std::uint32_t blob = 0; blob < record.sealed_gas_blob_count; ++blob) {
    patterns.gas_pressure.push_back(3.0 + (0.5 * static_cast<double>(blob)));
  }
  for (std::uint32_t face = 0; face < record.material_face_count; ++face) {
    const auto index = static_cast<double>(face);
    patterns.material_velocity.push_back(0.01 * (index + 1.0) * std::cos(index + 0.5));
    patterns.material_face_scale.push_back(0.25 + (0.25 * static_cast<double>(face % 3)));
  }
  for (std::uint32_t entry = 0; entry < 6 * record.free_solid_count; ++entry) {
    patterns.motion.push_back(0.02 * std::sin(static_cast<double>(entry) + 1.0));
  }
  return patterns;
}

// ---- What a processor gave: one record for each call ----

// A label of one call: the parts one after the other.
std::string BuildLabel(std::initializer_list<std::string_view> parts) {
  std::string label;
  for (const std::string_view part : parts) {
    label += part;
  }
  return label;
}

struct Record {
  std::string label;
  std::vector<std::uint64_t> words;
};

std::vector<std::uint64_t> ToWords(const std::vector<double>& values) {
  std::vector<std::uint64_t> words;
  words.reserve(values.size());
  for (const double value : values) {
    words.push_back(std::bit_cast<std::uint64_t>(value));
  }
  return words;
}

void ApplyWordsOfValues(std::vector<std::uint64_t>& words, const std::vector<double>& values) {
  for (const std::uint64_t word : ToWords(values)) {
    words.push_back(word);
  }
}

// Records a call that gave nothing back: its failure words, or the output vectors' words (read only after a success).
template <typename Outputs>
void ApplyResultToRecords(
    std::vector<Record>& records,
    const std::string& label,
    const std::expected<void, PressureFailure>& result,
    Outputs read_outputs
) {
  Record record = {.label = label, .words = {}};
  if (result.has_value()) {
    record.words.push_back(0);
    read_outputs(record.words);
  } else {
    record.words.push_back(1);
    for (const std::uint64_t word : ToFieldWords(result.error())) {
      record.words.push_back(word);
    }
  }
  records.push_back(std::move(record));
}

void ApplyReportToRecords(
    std::vector<Record>& records,
    const std::string& label,
    const std::expected<FlowImbalanceReport, PressureFailure>& result
) {
  Record record = {.label = label, .words = {}};
  if (result.has_value()) {
    record.words.push_back(0);
    const std::array<double, 5> values = {
        result->max_volume_error_rate,
        result->net_volume_change,
        result->total_volume_change,
        result->equation_error_norm,
        result->max_sealed_gas_volume_error_rate,
    };
    for (const double value : values) {
      record.words.push_back(std::bit_cast<std::uint64_t>(value));
    }
    record.words.push_back(result->worst_cell_index.value);
  } else {
    record.words.push_back(1);
    for (const std::uint64_t word : ToFieldWords(result.error())) {
      record.words.push_back(word);
    }
  }
  records.push_back(std::move(record));
}

// The solve of a side, kept for the forms that read its pressure, velocity and blob pressures.
struct Solved {
  bool is_accepted = false;
  CellArray pressure;
  FaceArray velocity;
  std::vector<double> material_velocity;
  std::vector<double> gas_pressure;
};

Solved ApplySolve(const Side& side) {
  Solved solved;
  solved.pressure = side.BuildCells(std::vector<double>(side.cell_count, kSentinel));
  solved.velocity = side.BuildFaces(std::vector<double>(side.face_count, kSentinel));
  solved.material_velocity.assign(side.equations->blocking_material_face_count, kSentinel);
  solved.gas_pressure.assign(side.equations->sealed_gas_blob_count, kSentinel);
  SolvedArrays outputs = {
      .pressure = &solved.pressure.values(),
      .velocity_after_pressure = &solved.velocity.values(),
      .blocking_material_velocity_after_pressure = std::span<double>(solved.material_velocity),
      .sealed_gas_pressure = std::span<double>(solved.gas_pressure),
  };
  const std::expected<SolveResult, PressureFailure> result =
      SolvePressure(*side.equations, kDefaultSettings, nullptr, outputs, *side.buffers);
  solved.is_accepted = result.has_value();
  return solved;
}

// ---- The forms that eliminate the faces and the solids ----

std::vector<Record> ComputeRecordsOfSolvePieces(const Side& side, const Patterns& patterns) {
  std::vector<Record> records;
  const PressureEquations& equations = *side.equations;
  CellArray pressure = side.BuildCells(patterns.pressure);
  FaceArray velocity = side.BuildFaces(patterns.velocity);
  FaceArray connection_scale = side.BuildFaces(patterns.connection_scale);
  const Buffer<double> gas_pressure = side.BuildBufferOf(patterns.gas_pressure);
  const Buffer<double> face_scale = side.BuildBufferOf(patterns.material_face_scale);
  const std::size_t blob_count = patterns.gas_pressure.size();
  const std::size_t face_count = patterns.material_face_scale.size();
  const std::string where = side.twin->name;
  for (const GivenTerms given_terms : {GivenTerms::kIncluded, GivenTerms::kLeftOut}) {
    const std::string terms = given_terms == GivenTerms::kIncluded ? " kIncluded" : " kLeftOut";
    FaceArray push = side.BuildFaces(std::vector<double>(side.face_count, kSentinel));
    ApplyResultToRecords(
        records,
        BuildLabel({where, ": ComputePressurePush with a blob buffer", terms}),
        ComputePressurePush(equations, pressure.values(), gas_pressure, given_terms, push.values()),
        [&](std::vector<std::uint64_t>& words) {
          ApplyWordsOfValues(words, push.Read(side.face_count));
        }
    );
    CellArray volume_error = side.BuildCells(std::vector<double>(side.cell_count, kSentinel));
    Buffer<double> blob_error = side.BuildBufferOf(std::vector<double>(blob_count, kSentinel));
    ApplyResultToRecords(
        records,
        BuildLabel({where, ": ComputeVolumeError with a blob buffer", terms}),
        ComputeVolumeError(
            equations,
            pressure.values(),
            gas_pressure,
            velocity.values(),
            given_terms,
            volume_error.values(),
            blob_error
        ),
        [&](std::vector<std::uint64_t>& words) {
          ApplyWordsOfValues(words, volume_error.Read(side.cell_count));
          ApplyWordsOfValues(words, ReadAll(blob_error));
        }
    );
  }
  for (const bool is_scaled : {false, true}) {
    CellArray own_weight = side.BuildCells(std::vector<double>(side.cell_count, kSentinel));
    Buffer<double> blob_weight = side.BuildBufferOf(std::vector<double>(blob_count, kSentinel));
    ApplyResultToRecords(
        records,
        BuildLabel({where, ": ComputeOwnWeight with a blob buffer", is_scaled ? ", connection scale" : ""}),
        ComputeOwnWeight(equations, is_scaled ? &connection_scale.values() : nullptr, own_weight.values(), blob_weight),
        [&](std::vector<std::uint64_t>& words) {
          ApplyWordsOfValues(words, own_weight.Read(side.cell_count));
          ApplyWordsOfValues(words, ReadAll(blob_weight));
        }
    );
  }
  {
    CellArray start = side.BuildCells(std::vector<double>(side.cell_count, kSentinel));
    Buffer<double> blob_start = side.BuildBufferOf(std::vector<double>(blob_count, kSentinel));
    ApplyResultToRecords(
        records,
        BuildLabel({where, ": ComputeStartPressure with a blob buffer"}),
        ComputeStartPressure(equations, start.values(), blob_start),
        [&](std::vector<std::uint64_t>& words) {
          ApplyWordsOfValues(words, start.Read(side.cell_count));
          ApplyWordsOfValues(words, ReadAll(blob_start));
        }
    );
  }
  {
    std::vector<double> material(face_count, kSentinel);
    ApplyResultToRecords(
        records,
        BuildLabel({where, ": ComputeBlockingMaterialVelocities"}),
        ComputeBlockingMaterialVelocities(equations, pressure.values(), std::span<double>(material)),
        [&](std::vector<std::uint64_t>& words) {
          ApplyWordsOfValues(words, material);
        }
    );
  }
  // The check with the blob pressures given, on the pressure that SolvePressure found.
  Solved held = ApplySolve(side);
  if (held.is_accepted) {
    const Buffer<double> solved_gas = side.BuildBufferOf(held.gas_pressure);
    ApplyReportToRecords(
        records,
        BuildLabel({where, ": CheckFlowImbalance with the blob pressures given"}),
        CheckFlowImbalance(
            equations,
            held.pressure.values(),
            solved_gas,
            held.velocity.values(),
            kDefaultSettings,
            *side.buffers
        )
    );
  } else {
    Record record = {.label = BuildLabel({where, ": SolvePressure was not accepted"}), .words = {1}};
    records.push_back(std::move(record));
  }
  return records;
}

// ---- The forms of the joint solve ----

std::vector<Record> ComputeRecordsOfVelocityPieces(const Side& side, const Patterns& patterns) {
  std::vector<Record> records;
  const PressureEquations& equations = *side.equations;
  CellArray pressure = side.BuildCells(patterns.pressure);
  FaceArray velocity = side.BuildFaces(patterns.velocity);
  const Buffer<double> gas_pressure = side.BuildBufferOf(patterns.gas_pressure);
  const Buffer<double> material_velocity = side.BuildBufferOf(patterns.material_velocity);
  const Buffer<double> motion = side.BuildBufferOf(patterns.motion);
  const Buffer<double> face_scale = side.BuildBufferOf(patterns.material_face_scale);
  FaceArray connection_scale = side.BuildFaces(patterns.connection_scale);
  const std::size_t blob_count = patterns.gas_pressure.size();
  const std::string where = side.twin->name;
  const CoupledVelocities coupled = {
      .blocking_material_velocity = patterns.material_velocity.empty() ? nullptr : &material_velocity,
      .free_solid_motion = patterns.motion.empty() ? nullptr : &motion,
  };
  for (const GivenTerms given_terms : {GivenTerms::kIncluded, GivenTerms::kLeftOut}) {
    const std::string terms = given_terms == GivenTerms::kIncluded ? " kIncluded" : " kLeftOut";
    CellArray volume_error = side.BuildCells(std::vector<double>(side.cell_count, kSentinel));
    Buffer<double> blob_error = side.BuildBufferOf(std::vector<double>(blob_count, kSentinel));
    ApplyResultToRecords(
        records,
        BuildLabel({where, ": ComputeVolumeError with the given velocities", terms}),
        ComputeVolumeError(
            equations,
            pressure.values(),
            gas_pressure,
            velocity.values(),
            coupled,
            given_terms,
            volume_error.values(),
            blob_error
        ),
        [&](std::vector<std::uint64_t>& words) {
          ApplyWordsOfValues(words, volume_error.Read(side.cell_count));
          ApplyWordsOfValues(words, ReadAll(blob_error));
        }
    );
  }
  {
    Buffer<double> face_push = side.BuildBufferOf(std::vector<double>(patterns.material_velocity.size(), kSentinel));
    Buffer<double> solid_push = side.BuildBufferOf(std::vector<double>(patterns.motion.size(), kSentinel));
    ApplyResultToRecords(
        records,
        BuildLabel({where, ": ComputeCoupledPush"}),
        ComputeCoupledPush(equations, pressure.values(), face_push, solid_push),
        [&](std::vector<std::uint64_t>& words) {
          if (!patterns.material_velocity.empty()) {
            ApplyWordsOfValues(words, ReadAll(face_push));
          }
          if (!patterns.motion.empty()) {
            ApplyWordsOfValues(words, ReadAll(solid_push));
          }
        }
    );
  }
  for (const bool is_connection_scaled : {false, true}) {
    for (const bool is_face_scaled : {false, true}) {
      CellArray own_weight = side.BuildCells(std::vector<double>(side.cell_count, kSentinel));
      Buffer<double> blob_weight = side.BuildBufferOf(std::vector<double>(blob_count, kSentinel));
      ApplyResultToRecords(
          records,
          BuildLabel({
              where,
              ": ComputeOwnWeight with the scale of the faces",
              is_connection_scaled ? ", connection scale" : "",
              is_face_scaled ? ", face scale" : "",
          }),
          ComputeOwnWeight(
              equations,
              is_connection_scaled ? &connection_scale.values() : nullptr,
              is_face_scaled ? &face_scale : nullptr,
              own_weight.values(),
              blob_weight
          ),
          [&](std::vector<std::uint64_t>& words) {
            ApplyWordsOfValues(words, own_weight.Read(side.cell_count));
            ApplyWordsOfValues(words, ReadAll(blob_weight));
          }
      );
    }
  }
  // The check with the velocities given: the material velocities and the gas pressures that the solve recovered, and
  // the motion pattern (the check fails or passes the same on both processors).
  Solved solved = ApplySolve(side);
  if (solved.is_accepted) {
    const Buffer<double> solved_material = side.BuildBufferOf(solved.material_velocity);
    const Buffer<double> solved_gas = side.BuildBufferOf(solved.gas_pressure);
    const CoupledVelocities recovered = {
        .blocking_material_velocity = solved.material_velocity.empty() ? nullptr : &solved_material,
        .free_solid_motion = patterns.motion.empty() ? nullptr : &motion,
    };
    ApplyReportToRecords(
        records,
        BuildLabel({where, ": CheckFlowImbalance with the velocities given"}),
        CheckFlowImbalance(
            equations,
            solved.pressure.values(),
            solved_gas,
            solved.velocity.values(),
            recovered,
            kDefaultSettings,
            *side.buffers
        )
    );
  } else {
    records.push_back({.label = BuildLabel({where, ": SolvePressure was not accepted"}), .words = {1}});
  }
  return records;
}

// Compares what the two processors gave, record for record, and returns the words of the GPU's records.
std::vector<std::uint64_t>
CheckSameRecords(const std::vector<Record>& cpu, const std::vector<Record>& gpu, const std::string& where) {
  std::vector<std::uint64_t> words;
  EXPECT_EQ(gpu.size(), cpu.size()) << where;
  for (std::size_t index = 0; index < std::min(gpu.size(), cpu.size()); ++index) {
    EXPECT_EQ(gpu[index].label, cpu[index].label) << where;
    EXPECT_EQ(gpu[index].words, cpu[index].words) << gpu[index].label;
    for (const std::uint64_t word : gpu[index].words) {
      words.push_back(word);
    }
  }
  return words;
}

TEST(CoupledSolvePieces, OnGpu_EqualsCpu) {
  const std::vector<std::unique_ptr<Twin>> twins = BuildTwins();
  ASSERT_EQ(twins.size(), 7U);
  for (const std::unique_ptr<Twin>& twin : twins) {
    const Patterns patterns = BuildPatterns(*twin);
    const std::vector<Side> sides = BuildSides(*twin);
    const std::vector<Record> cpu = ComputeRecordsOfSolvePieces(sides[0], patterns);
    const std::vector<Record> gpu = ComputeRecordsOfSolvePieces(sides[1], patterns);
    const std::vector<std::uint64_t> words = CheckSameRecords(cpu, gpu, twin->name);
    ASSERT_FALSE(words.empty());
    WriteResultDigest(
        BuildLabel({"The coupled solve pieces on the GPU, ", twin->name}),
        std::span<const std::uint64_t>(words)
    );
  }
}

TEST(CoupledSolvePieces, OnGpuTwice_SameFields) {
  const std::vector<std::unique_ptr<Twin>> twins = BuildTwins();
  ASSERT_FALSE(twins.empty());
  for (const std::unique_ptr<Twin>& twin : twins) {
    const Patterns patterns = BuildPatterns(*twin);
    const std::vector<Side> sides = BuildSides(*twin);
    const std::vector<Record> first = ComputeRecordsOfSolvePieces(sides[1], patterns);
    const std::vector<Record> second = ComputeRecordsOfSolvePieces(sides[1], patterns);
    EXPECT_EQ(CheckSameRecords(first, second, twin->name), CheckSameRecords(second, first, twin->name));
  }
}

TEST(CoupledVelocityPieces, OnGpu_EqualsCpu) {
  const std::vector<std::unique_ptr<Twin>> twins = BuildTwins();
  ASSERT_EQ(twins.size(), 7U);
  std::size_t solid_scene_count = 0;
  for (const std::unique_ptr<Twin>& twin : twins) {
    const Patterns patterns = BuildPatterns(*twin);
    solid_scene_count += patterns.motion.empty() ? 0U : 1U;
    const std::vector<Side> sides = BuildSides(*twin);
    const std::vector<Record> cpu = ComputeRecordsOfVelocityPieces(sides[0], patterns);
    const std::vector<Record> gpu = ComputeRecordsOfVelocityPieces(sides[1], patterns);
    const std::vector<std::uint64_t> words = CheckSameRecords(cpu, gpu, twin->name);
    ASSERT_FALSE(words.empty());
    WriteResultDigest(
        BuildLabel({"The coupled velocity pieces on the GPU, ", twin->name}),
        std::span<const std::uint64_t>(words)
    );
  }
  EXPECT_GE(solid_scene_count, 1U);
}

TEST(CoupledVelocityPieces, OnGpuTwice_SameFields) {
  const std::vector<std::unique_ptr<Twin>> twins = BuildTwins();
  ASSERT_FALSE(twins.empty());
  for (const std::unique_ptr<Twin>& twin : twins) {
    const Patterns patterns = BuildPatterns(*twin);
    const std::vector<Side> sides = BuildSides(*twin);
    const std::vector<Record> first = ComputeRecordsOfVelocityPieces(sides[1], patterns);
    const std::vector<Record> second = ComputeRecordsOfVelocityPieces(sides[1], patterns);
    EXPECT_EQ(CheckSameRecords(first, second, twin->name), CheckSameRecords(second, first, twin->name));
  }
}

// ---- The failures ----

// A value that is not finite in a given buffer fails the form with the CPU's failure: the lowest face or entry, and the
// outputs are not written. A motion before pressure that is not finite sits in the equations' own array (CPU memory on
// both processors, which the checks read), so it fails as it does on the CPU. The check of the solve reports the same
// failure.
TEST(CoupledVelocityPieces, ValuesNotFinite_FailAsTheCpuDoesAndWriteNothing) {
  const std::vector<std::unique_ptr<Twin>> twins = BuildTwins();
  ASSERT_EQ(twins.size(), 7U);
  const double not_a_number = std::numeric_limits<double>::quiet_NaN();
  const double infinity = std::numeric_limits<double>::infinity();
  std::size_t checked_material_count = 0;
  std::size_t checked_motion_count = 0;
  std::size_t checked_scale_count = 0;
  for (const std::unique_ptr<Twin>& twin : twins) {
    const Patterns patterns = BuildPatterns(*twin);
    const std::vector<Side> sides = BuildSides(*twin);
    const std::size_t face_count = patterns.material_velocity.size();
    const std::size_t motion_count = patterns.motion.size();
    std::array<std::vector<Record>, 2> outcomes;
    for (const Side& side : sides) {
      std::vector<Record>& records = outcomes[side.is_gpu ? 1 : 0];
      const PressureEquations& equations = *side.equations;
      CellArray pressure = side.BuildCells(patterns.pressure);
      FaceArray velocity = side.BuildFaces(patterns.velocity);
      const Buffer<double> gas_pressure = side.BuildBufferOf(patterns.gas_pressure);
      const std::size_t blob_count = patterns.gas_pressure.size();
      const std::string where = twin->name;
      const auto call_form = [&](const std::string& label, const CoupledVelocities& coupled) {
        CellArray volume_error = side.BuildCells(std::vector<double>(side.cell_count, kSentinel));
        Buffer<double> blob_error = side.BuildBufferOf(std::vector<double>(blob_count, kSentinel));
        const std::expected<void, PressureFailure> result = ComputeVolumeError(
            equations,
            pressure.values(),
            gas_pressure,
            velocity.values(),
            coupled,
            GivenTerms::kIncluded,
            volume_error.values(),
            blob_error
        );
        ApplyResultToRecords(records, BuildLabel({where, ": ", label}), result, [&](std::vector<std::uint64_t>& words) {
          ApplyWordsOfValues(words, volume_error.Read(side.cell_count));
        });
        // Nothing was written: every cell and every blob still holds the sentinel.
        if (!result.has_value()) {
          for (const double value : volume_error.Read(side.cell_count)) {
            EXPECT_EQ(value, kSentinel) << where << ": " << label;
          }
        }
      };
      if (face_count >= 2) {
        std::vector<double> bad = patterns.material_velocity;
        bad[face_count - 1] = not_a_number;
        bad[1] = infinity;
        const Buffer<double> material = side.BuildBufferOf(bad);
        const Buffer<double> motion = side.BuildBufferOf(patterns.motion);
        const CoupledVelocities coupled = {
            .blocking_material_velocity = &material,
            .free_solid_motion = motion_count > 0 ? &motion : nullptr,
        };
        call_form("a material velocity that is not finite", coupled);
        if (!side.is_gpu) {
          ++checked_material_count;
        }
      }
      if (motion_count > 6) {
        std::vector<double> bad = patterns.motion;
        bad[9] = not_a_number;
        bad[3] = infinity;
        const Buffer<double> material = side.BuildBufferOf(patterns.material_velocity);
        const Buffer<double> motion = side.BuildBufferOf(bad);
        const CoupledVelocities coupled = {
            .blocking_material_velocity = face_count > 0 ? &material : nullptr,
            .free_solid_motion = &motion,
        };
        call_form("a free-solid motion that is not finite", coupled);
        if (!side.is_gpu) {
          ++checked_motion_count;
        }
      }
      if (face_count >= 2) {
        std::vector<double> bad = patterns.material_face_scale;
        bad[face_count - 1] = not_a_number;
        bad[1] = -0.5;
        const Buffer<double> scale = side.BuildBufferOf(bad);
        CellArray own_weight = side.BuildCells(std::vector<double>(side.cell_count, kSentinel));
        Buffer<double> blob_weight = side.BuildBufferOf(std::vector<double>(blob_count, kSentinel));
        const std::expected<void, PressureFailure> result =
            ComputeOwnWeight(equations, nullptr, &scale, own_weight.values(), blob_weight);
        ApplyResultToRecords(
            records,
            BuildLabel({where, ": a scale of the faces that is not valid"}),
            result,
            [](std::vector<std::uint64_t>&) {
            }
        );
        if (!result.has_value()) {
          for (const double value : own_weight.Read(side.cell_count)) {
            EXPECT_EQ(value, kSentinel) << where;
          }
        }
        if (!side.is_gpu) {
          ++checked_scale_count;
        }
      }
    }
    std::vector<std::uint64_t> words = CheckSameRecords(outcomes[0], outcomes[1], twin->name);
    for (const Record& record : outcomes[1]) {
      if (record.words.empty() || record.words[0] == 0) {
        ADD_FAILURE() << record.label << " must fail";
      }
    }
    WriteResultDigest(
        BuildLabel({"The coupled pieces on the GPU with values that fail, ", twin->name}),
        std::span<const std::uint64_t>(words)
    );
  }
  EXPECT_GE(checked_material_count, 2U);
  EXPECT_GE(checked_motion_count, 1U);
  EXPECT_GE(checked_scale_count, 2U);
}

// A NaN entry in the equations' motion before pressure (the caller's array, CPU memory on either processor): the forms
// that read it, the volume error and the check of the solve with given motions, give the CPU's status and failure on
// the GPU equations, before any launch writes.
TEST(CoupledVelocityPieces, MotionBeforePressureNotFinite_FailsAsTheCpuDoes) {
  const std::vector<std::unique_ptr<Twin>> twins = BuildTwins();
  ASSERT_EQ(twins.size(), 7U);
  Twin& twin = *twins.back();
  ASSERT_FALSE(twin.motion_before_pressure.empty());
  const Patterns patterns = BuildPatterns(twin);
  twin.motion_before_pressure[4] = std::numeric_limits<double>::quiet_NaN();
  const std::vector<Side> sides = BuildSides(twin);
  std::array<std::vector<std::uint64_t>, 2> volume_failures;
  std::array<std::vector<std::uint64_t>, 2> check_failures;
  for (const Side& side : sides) {
    const std::size_t side_index = side.is_gpu ? 1 : 0;
    CellArray pressure = side.BuildCells(patterns.pressure);
    FaceArray velocity = side.BuildFaces(patterns.velocity);
    const Buffer<double> gas_pressure = side.BuildBufferOf(patterns.gas_pressure);
    const Buffer<double> material_velocity = side.BuildBufferOf(patterns.material_velocity);
    const Buffer<double> motion = side.BuildBufferOf(patterns.motion);
    const CoupledVelocities coupled = {
        .blocking_material_velocity = &material_velocity,
        .free_solid_motion = &motion,
    };
    CellArray volume_error = side.BuildCells(std::vector<double>(side.cell_count, kSentinel));
    Buffer<double> blob_error = side.BuildBufferOf(std::vector<double>(1, kSentinel));
    const std::expected<void, PressureFailure> volume_result = ComputeVolumeError(
        *side.equations,
        pressure.values(),
        gas_pressure,
        velocity.values(),
        coupled,
        GivenTerms::kIncluded,
        volume_error.values(),
        blob_error
    );
    ASSERT_FALSE(volume_result.has_value()) << side.is_gpu;
    EXPECT_EQ(volume_result.error().error, PressureError::kBadInput) << side.is_gpu;
    volume_failures[side_index] = ToFieldWords(volume_result.error());
    for (const double value : volume_error.Read(side.cell_count)) {
      EXPECT_EQ(value, kSentinel) << side.is_gpu;
    }
    const std::expected<FlowImbalanceReport, PressureFailure> checked = CheckFlowImbalance(
        *side.equations,
        pressure.values(),
        gas_pressure,
        velocity.values(),
        coupled,
        kDefaultSettings,
        *side.buffers
    );
    ASSERT_FALSE(checked.has_value()) << side.is_gpu;
    EXPECT_EQ(checked.error().error, PressureError::kBadInput) << side.is_gpu;
    check_failures[side_index] = ToFieldWords(checked.error());
  }
  EXPECT_EQ(volume_failures[1], volume_failures[0]);
  EXPECT_EQ(check_failures[1], check_failures[0]);
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::pressure
