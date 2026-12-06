// Needs a CUDA GPU: label gpu. Built in the CUDA container, run only on the owner's machine with a GPU.
//
// Runs BuildPressureEquations, ApplyAddedVolumeRate and ComputeBlobOfCell on the GPU for the scenes of the CPU tests
// (the hydrostatic column, the mixed-size scene with its free-solid pushes, and the box scenes of the blobs, one of
// them of 8 x 8 x 8 cells, so that its face places and cells span several thread blocks of each launch) and compares
// each call with the CPU's on the same scene, to the bit: every equation, every connection, the equation of each cell
// place, the first equation of each block and every blob, in order; then the equations and blobs after new added volume
// rates, and the blob of each cell. The GPU runs the same steps as the CPU with contraction off and adds every sum in
// the order of the steps, so the two are the same bytes unless a value is NaN. A scene in which nothing is built would
// match any GPU half that writes nothing, so every scene that builds must hold equations, connections and blobs. The
// results of every GPU run go to WriteResultDigest, so a repeat run shows that the GPU wrote the same bytes twice. A
// failing call must give the CPU's failure, whichever thread finds its item last.
//
// A scene on the GPU is its scene on the CPU copied: the same grid builder with the GPU as processor, and every array
// of the inputs copied to GPU arrays. The scenes of the CPU tests are built on the CPU, so their arrays are copied, not
// rebuilt.

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <expected>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/memory_count.h"
#include "fluidity/base/run_memory.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/run_on_call.h"
#include "fluidity/base/testing/base_support.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/pressure/geometry_snapshot.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_equations_gpu.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/testing/box_scenes.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

constexpr std::uint32_t kCellsPerBlock = 64;
constexpr std::uint32_t kFacesPerBlock = 240;

// What one build gave on one processor: the failure, or everything the build wrote, read back to the CPU.
struct BuildResult {
  std::optional<PressureFailure> failure;
  std::vector<CellEquation> cell_equations;
  std::vector<CellConnection> connections;
  std::vector<std::uint32_t> equation_of_cell;
  std::vector<std::uint32_t> first_equation_of_block;
  std::vector<PressureBlob> blobs;
};

// A scene copied to the GPU: the grid, the arrays of the inputs and the buffers, on the GPU.
struct GpuMirror {
  explicit GpuMirror(grid::TestGrid moved_test_grid) : test_grid(std::move(moved_test_grid)) {
  }

  grid::TestGrid test_grid;
  std::unique_ptr<RunMemory> run_memory;
  grid::CellValues<CellGeometry> cells;
  grid::FaceValues<FacePieceGeometry> face_pieces;
  grid::FaceValues<double> velocity_before_pressure;
  grid::CellValues<double> mixture_density;
  grid::CellValues<double> bulk_stiffness;
  grid::CellValues<double> carried_pressure;
  grid::CellValues<double> added_volume_rate;
  grid::CellValues<std::uint32_t> blob_of_cell;
  std::uint64_t arrays_step_try = 0;  // The kept mark, a CPU value.
  PressureBuffersHeld held;
  EquationInputs inputs;
  std::uint32_t block_count = 0;
};

template <typename Values>
std::expected<void, PressureFailure> CopyToGpu(const Values& on_cpu, Values& on_gpu, std::size_t place_count) {
  using Value = std::remove_cvref_t<decltype(*on_cpu.data())>;
  const std::expected<void, BufferError> written =
      WriteBuffer<Value>(std::span<const Value>(on_cpu.data(), place_count), on_gpu.buffer());
  if (!written.has_value()) {
    return std::unexpected(PressureFailure{.error = PressureError::kRunOnCallFailed});
  }
  return {};
}

// Copies the arrays of `cpu_inputs` (the scene's inputs on the CPU) to a mirror over `gpu_grid`, which the same grid
// builder made with the GPU as processor, and builds the inputs of the mirror: the spans of the scene stay CPU memory.
std::unique_ptr<GpuMirror> BuildMirror(grid::TestGrid gpu_grid, const EquationInputs& cpu_inputs) {
  auto mirror = std::make_unique<GpuMirror>(std::move(gpu_grid));
  const grid::StaggeredGrid& staggered_grid = mirror->test_grid.grid;
  mirror->block_count = staggered_grid.counts().cell_blocks;
  const std::size_t cell_places = std::size_t{mirror->block_count} * kCellsPerBlock;
  const std::size_t face_places = std::size_t{mirror->block_count} * kFacesPerBlock;
  const std::size_t byte_count = ComputeRunMemoryPieceBytes(cell_places * sizeof(CellGeometry))
      + ComputeRunMemoryPieceBytes(face_places * sizeof(FacePieceGeometry))
      + ComputeRunMemoryPieceBytes(face_places * sizeof(double))
      + (5 * ComputeRunMemoryPieceBytes(cell_places * sizeof(double)));
  std::expected<RunMemory, BufferError> run_memory = BuildRunMemory(RunOn::kGpu, byte_count);
  EXPECT_TRUE(run_memory.has_value());
  if (!run_memory.has_value()) {
    return nullptr;
  }
  mirror->run_memory = std::make_unique<RunMemory>(std::move(*run_memory));
  auto cells = grid::BuildCellValues<CellGeometry>(staggered_grid, *mirror->run_memory);
  auto face_pieces = grid::BuildFaceValues<FacePieceGeometry>(staggered_grid, *mirror->run_memory);
  auto velocity = grid::BuildFaceValues<double>(staggered_grid, *mirror->run_memory);
  auto density = grid::BuildCellValues<double>(staggered_grid, *mirror->run_memory);
  auto stiffness = grid::BuildCellValues<double>(staggered_grid, *mirror->run_memory);
  auto carried = grid::BuildCellValues<double>(staggered_grid, *mirror->run_memory);
  auto added = grid::BuildCellValues<double>(staggered_grid, *mirror->run_memory);
  EXPECT_TRUE(
      cells.has_value() && face_pieces.has_value() && velocity.has_value() && density.has_value()
      && stiffness.has_value() && carried.has_value() && added.has_value()
  );
  if (!cells.has_value() || !face_pieces.has_value() || !velocity.has_value() || !density.has_value()
      || !stiffness.has_value() || !carried.has_value() || !added.has_value()) {
    return nullptr;
  }
  mirror->cells = std::move(*cells);
  mirror->face_pieces = std::move(*face_pieces);
  mirror->velocity_before_pressure = std::move(*velocity);
  mirror->mixture_density = std::move(*density);
  mirror->bulk_stiffness = std::move(*stiffness);
  mirror->carried_pressure = std::move(*carried);
  mirror->added_volume_rate = std::move(*added);
  const bool is_copied = CopyToGpu(*cpu_inputs.geometry.cells, mirror->cells, cell_places).has_value()
      && CopyToGpu(*cpu_inputs.geometry.face_pieces, mirror->face_pieces, face_places).has_value()
      && CopyToGpu(*cpu_inputs.velocity_before_pressure, mirror->velocity_before_pressure, face_places).has_value()
      && CopyToGpu(*cpu_inputs.mixture_density, mirror->mixture_density, cell_places).has_value()
      && CopyToGpu(*cpu_inputs.bulk_stiffness, mirror->bulk_stiffness, cell_places).has_value()
      && CopyToGpu(*cpu_inputs.carried_pressure, mirror->carried_pressure, cell_places).has_value();
  EXPECT_TRUE(is_copied);
  if (!is_copied) {
    return nullptr;
  }
  mirror->arrays_step_try = cpu_inputs.geometry.step_try;
  std::expected<PressureBuffersHeld, PressureFailure> held =
      BuildHeldPressureBuffers(BuildSizesForBlocks(mirror->block_count), RunOn::kGpu);
  EXPECT_TRUE(held.has_value());
  if (!held.has_value()) {
    return nullptr;
  }
  mirror->held = std::move(*held);
  mirror->inputs = cpu_inputs;
  mirror->inputs.grid = &staggered_grid;
  mirror->inputs.blocks = staggered_grid.all_blocks();
  mirror->inputs.geometry.cells = &mirror->cells;
  mirror->inputs.geometry.face_pieces = &mirror->face_pieces;
  mirror->inputs.geometry.grid_version = staggered_grid.version();
  mirror->inputs.geometry.arrays_step_try = &mirror->arrays_step_try;
  mirror->inputs.velocity_before_pressure = &mirror->velocity_before_pressure;
  mirror->inputs.mixture_density = &mirror->mixture_density;
  mirror->inputs.bulk_stiffness = &mirror->bulk_stiffness;
  mirror->inputs.carried_pressure = &mirror->carried_pressure;
  mirror->inputs.added_volume_rate = nullptr;
  return mirror;
}

// Reads `count` values of a buffer on its processor.
template <typename Value>
std::vector<Value> ReadValues(const Buffer<Value>& buffer, std::size_t count) {
  std::vector<Value> values(count);
  if (count > 0) {
    const std::expected<void, BufferError> read = ReadBuffer<Value>(buffer, std::span<Value>(values));
    EXPECT_TRUE(read.has_value());
  }
  return values;
}

// The result of a build, read from the buffers of its processor.
BuildResult ReadBuildResult(
    const std::expected<PressureEquations, PressureFailure>& built,
    const PressureBuffers& buffers,
    std::uint32_t block_count
) {
  BuildResult result;
  if (!built.has_value()) {
    result.failure = built.error();
    return result;
  }
  const PressureArrays& arrays = ToPressureArrays(buffers);
  result.cell_equations = ReadValues(arrays.cell_equations, built->equation_count);
  result.connections = ReadValues(arrays.connections, built->connection_count);
  result.equation_of_cell = ReadValues(arrays.equation_of_cell, std::size_t{block_count} * kCellsPerBlock);
  result.first_equation_of_block = ReadValues(arrays.first_equation_of_block, block_count);
  result.blobs = ReadValues(arrays.blobs, built->blobs.size());
  return result;
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
void CheckSameResult(const std::string& where, const BuildResult& cpu, const BuildResult& gpu) {
  ASSERT_EQ(cpu.failure.has_value(), gpu.failure.has_value()) << where;
  if (cpu.failure.has_value() && gpu.failure.has_value()) {
    EXPECT_EQ(ToFieldWords(*gpu.failure), ToFieldWords(*cpu.failure)) << where;
    return;
  }
  EXPECT_EQ(gpu.equation_of_cell, cpu.equation_of_cell) << where;
  EXPECT_EQ(gpu.first_equation_of_block, cpu.first_equation_of_block) << where;
  ASSERT_EQ(gpu.cell_equations.size(), cpu.cell_equations.size()) << where;
  for (std::size_t equation = 0; equation < cpu.cell_equations.size(); ++equation) {
    ASSERT_EQ(ToFieldWords(gpu.cell_equations[equation]), ToFieldWords(cpu.cell_equations[equation]))
        << where << ": equation " << equation;
  }
  ASSERT_EQ(gpu.connections.size(), cpu.connections.size()) << where;
  for (std::size_t index = 0; index < cpu.connections.size(); ++index) {
    ASSERT_EQ(ToFieldWords(gpu.connections[index]), ToFieldWords(cpu.connections[index]))
        << where << ": connection " << index;
  }
  ASSERT_EQ(gpu.blobs.size(), cpu.blobs.size()) << where;
  for (std::size_t blob = 0; blob < cpu.blobs.size(); ++blob) {
    ASSERT_EQ(ToFieldWords(gpu.blobs[blob]), ToFieldWords(cpu.blobs[blob])) << where << ": blob " << blob;
  }
}

// The words of a result, for the digest: the equations, the connections and the blobs.
std::vector<std::uint64_t> ToResultWords(const BuildResult& result) {
  std::vector<std::uint64_t> words = ToFieldWords(std::span<const CellEquation>(result.cell_equations));
  for (const std::uint64_t word : ToFieldWords(std::span<const CellConnection>(result.connections))) {
    words.push_back(word);
  }
  for (const std::uint64_t word : ToFieldWords(std::span<const PressureBlob>(result.blobs))) {
    words.push_back(word);
  }
  return words;
}

// One scene on both processors: the CPU scene's inputs and buffers and the mirror on the GPU.
struct SceneOnBothProcessors {
  std::string name;
  EquationInputs cpu_inputs;
  PressureBuffers* cpu_buffers = nullptr;
  std::uint32_t block_count = 0;
  grid::CellValues<double>* cpu_added_volume_rate = nullptr;  // The scene's own array of added volume rates.
  std::unique_ptr<GpuMirror> gpu = nullptr;
};

// The cases: the hydrostatic column, the mixed-size scene, the sealed box and the bodies of the blobs. Each holds its
// CPU scene alive in `keep`.
struct SceneSet {
  std::vector<std::unique_ptr<EquationScene>> equation_scenes;
  std::vector<std::unique_ptr<BoxScene>> box_scenes;
  std::vector<SceneOnBothProcessors> scenes;
};

std::expected<grid::TestGrid, grid::GridFailure> BuildGpuBoxGrid(grid::CellCoord cell_count, double cell_width) {
  return BuildBoxGrid(RunOn::kGpu, {.x = 0.0, .y = 0.0, .z = 0.0}, cell_width, cell_count);
}

void ApplySceneToSet(
    SceneSet& set,
    const std::string& name,
    const EquationInputs& inputs,
    PressureBuffers* buffers,
    std::expected<grid::TestGrid, grid::GridFailure> gpu_grid
) {
  ASSERT_TRUE(gpu_grid.has_value()) << name;
  SceneOnBothProcessors scene = {.name = name, .cpu_inputs = inputs, .cpu_buffers = buffers};
  scene.block_count = inputs.grid->counts().cell_blocks;
  scene.gpu = BuildMirror(std::move(*gpu_grid), inputs);
  ASSERT_NE(scene.gpu, nullptr) << name;
  set.scenes.push_back(std::move(scene));
}

// A box of 8 x 8 x 8 cells of 0.1 m, 8 cell blocks: an open body of liquid under a layer of air, and a sealed body
// beside it of which one part can be squeezed.
std::unique_ptr<BoxScene> BuildLargeBodies() {
  std::unique_ptr<BoxScene> scene = BuildBoxScene({.x = 8, .y = 8, .z = 8});
  if (scene == nullptr) {
    return nullptr;
  }
  for (std::int32_t x = 0; x < 4; ++x) {
    for (std::int32_t y = 0; y < 8; ++y) {
      for (std::int32_t z = 0; z < 4; ++z) {
        scene->MakeLiquid({.x = x, .y = y, .z = z});
      }
      scene->MakeAir({.x = x, .y = y, .z = 4});
    }
  }
  for (std::int32_t x = 5; x < 8; ++x) {
    for (std::int32_t y = 0; y < 4; ++y) {
      for (std::int32_t z = 0; z < 3; ++z) {
        scene->MakeLiquid({.x = x, .y = y, .z = z});
        if (x == 7) {
          scene->arrays.bulk_stiffness.data()[scene->PlaceOf({.x = x, .y = y, .z = z})] = 1e6;
        }
      }
    }
  }
  scene->OpenPieces();
  return scene;
}

// Builds the scene `box` on the CPU, copies it to the GPU and adds both to the set.
void ApplyBoxSceneToSet(
    SceneSet& set,
    const std::string& name,
    std::unique_ptr<BoxScene> box,
    grid::CellCoord cell_count
) {
  ASSERT_NE(box, nullptr) << name;
  set.box_scenes.push_back(std::move(box));
  BoxScene& scene = *set.box_scenes.back();
  ApplySceneToSet(set, name, scene.inputs(), scene.held.buffers.get(), BuildGpuBoxGrid(cell_count, kBoxCellWidth));
  set.scenes.back().cpu_added_volume_rate = &scene.arrays.added_volume_rate;
}

// The scenes that build on the CPU.
SceneSet BuildScenes() {
  SceneSet set;
  auto column = BuildHydrostaticColumn(RunOn::kCpu, 4);
  EXPECT_TRUE(column.has_value());
  if (column.has_value()) {
    set.equation_scenes.push_back(std::move(*column));
    EquationScene& scene = *set.equation_scenes.back();
    ApplySceneToSet(
        set,
        "hydrostatic column",
        scene.inputs(),
        scene.held.buffers.get(),
        BuildGpuBoxGrid({.x = 4, .y = 4, .z = 4}, 0.05)
    );
    set.scenes.back().cpu_added_volume_rate = &scene.arrays.added_volume_rate;
  }
  auto mixed = BuildMixedSizeScene(RunOn::kCpu, {.x = 4, .y = 4, .z = 4}, 0.0);
  EXPECT_TRUE(mixed.has_value());
  if (mixed.has_value()) {
    set.equation_scenes.push_back(std::move(*mixed));
    EquationScene& scene = *set.equation_scenes.back();
    const contact::DomainBox split_box = {
        .low_corner = {.x = 0.2, .y = 0.2, .z = 0.2},
        .high_corner = {.x = 0.4, .y = 0.4, .z = 0.4},
    };
    ApplySceneToSet(
        set,
        "mixed-size scene",
        scene.inputs(),
        scene.held.buffers.get(),
        BuildTwoLevelGrid(RunOn::kGpu, {.x = 0.0, .y = 0.0, .z = 0.0}, 0.05, {.x = 4, .y = 4, .z = 4}, split_box)
    );
    set.scenes.back().cpu_added_volume_rate = &scene.arrays.added_volume_rate;
  }
  ThreeBodies bodies = BuildThreeBodies();
  ApplyBoxSceneToSet(set, "three bodies", std::move(bodies.scene), {.x = 4, .y = 4, .z = 4});
  ApplyBoxSceneToSet(set, "sealed box", BuildFullBox(), {.x = 4, .y = 4, .z = 4});
  ApplyBoxSceneToSet(set, "large bodies", BuildLargeBodies(), {.x = 8, .y = 8, .z = 8});
  return set;
}

// The scenes whose build fails on the CPU, each with its own failure.
SceneSet BuildFailingScenes() {
  SceneSet set;
  std::unique_ptr<BoxScene> pushed = BuildFullBox();
  if (pushed != nullptr) {
    pushed->DriveLowSideOfX(0.1 * kBoxPieceArea);
  }
  ApplyBoxSceneToSet(set, "sealed box pushed in", std::move(pushed), {.x = 4, .y = 4, .z = 4});
  std::unique_ptr<BoxScene> bad_density = BuildFullBox();
  if (bad_density != nullptr) {
    bad_density->arrays.mixture_density.data()[40] = std::numeric_limits<double>::quiet_NaN();
    bad_density->arrays.mixture_density.data()[9] = -1.0;
  }
  ApplyBoxSceneToSet(set, "bad density", std::move(bad_density), {.x = 4, .y = 4, .z = 4});
  std::unique_ptr<BoxScene> overflowing = BuildFullBox();
  if (overflowing != nullptr) {
    overflowing->DriveLowSideOfX(std::numeric_limits<double>::max() / 8.0);
  }
  ApplyBoxSceneToSet(set, "sealed box with an overflowing rate", std::move(overflowing), {.x = 4, .y = 4, .z = 4});
  return set;
}

BuildResult BuildOnCpu(const SceneOnBothProcessors& scene) {
  const std::expected<PressureEquations, PressureFailure> built =
      BuildPressureEquations(scene.cpu_inputs, *scene.cpu_buffers);
  return ReadBuildResult(built, *scene.cpu_buffers, scene.block_count);
}

BuildResult BuildOnGpu(const SceneOnBothProcessors& scene) {
  const std::expected<PressureEquations, PressureFailure> built =
      BuildPressureEquations(scene.gpu->inputs, *scene.gpu->held.buffers);
  return ReadBuildResult(built, *scene.gpu->held.buffers, scene.block_count);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(BuildPressureEquations, OnGpu_MatchesCpu) {
  const SceneSet set = BuildScenes();
  ASSERT_EQ(set.scenes.size(), 5U);
  for (const SceneOnBothProcessors& scene : set.scenes) {
    const BuildResult cpu = BuildOnCpu(scene);
    const BuildResult gpu = BuildOnGpu(scene);
    ASSERT_FALSE(cpu.failure.has_value()) << scene.name;
    ASSERT_FALSE(gpu.failure.has_value()) << scene.name;
    CheckSameResult(scene.name, cpu, gpu);
    // A scene in which nothing is built would match any GPU half that writes nothing.
    EXPECT_FALSE(cpu.cell_equations.empty()) << scene.name;
    EXPECT_FALSE(cpu.connections.empty()) << scene.name;
    EXPECT_FALSE(cpu.blobs.empty()) << scene.name;
    const std::vector<std::uint64_t> words = ToResultWords(gpu);
    WriteResultDigest("BuildPressureEquations on the GPU, " + scene.name, std::span<const std::uint64_t>(words));
  }
}

TEST(BuildPressureEquations, OnGpuTwice_SameFields) {
  const SceneSet set = BuildScenes();
  ASSERT_FALSE(set.scenes.empty());
  const SceneOnBothProcessors& scene = set.scenes.back();
  const BuildResult first = BuildOnGpu(scene);
  const BuildResult second = BuildOnGpu(scene);
  ASSERT_FALSE(first.failure.has_value());
  ASSERT_FALSE(second.failure.has_value());
  EXPECT_FALSE(first.cell_equations.empty());
  EXPECT_EQ(ToResultWords(first), ToResultWords(second));
}

// The cases that fail: many items fail in each case, so the GPU reports the CPU's failure, the smallest key, whichever
// thread finishes last. Run several times: with a key that does not order the items, which thread wins would vary.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(BuildPressureEquations, OnGpuFailure_ReportsTheCpuFailure) {
  const SceneSet set = BuildFailingScenes();
  ASSERT_EQ(set.scenes.size(), 3U);
  for (const SceneOnBothProcessors& scene : set.scenes) {
    const BuildResult cpu = BuildOnCpu(scene);
    ASSERT_TRUE(cpu.failure.has_value()) << scene.name;
    for (int run = 0; run < 5; ++run) {
      const BuildResult gpu = BuildOnGpu(scene);
      ASSERT_TRUE(gpu.failure.has_value()) << scene.name;
      EXPECT_EQ(ToFieldWords(*gpu.failure), ToFieldWords(*cpu.failure)) << scene.name;
    }
  }
}

// The added volume rates of ApplyAddedVolumeRate: 1e-7 m3/s in every third cell, -0.5e-7 in the others.
std::vector<double> BuildRates(std::size_t cell_place_count) {
  std::vector<double> rates(cell_place_count, 0.0);
  for (std::size_t place = 0; place < cell_place_count; ++place) {
    rates[place] = (place % 3 == 0 ? 1.0 : -0.5) * 1e-7;
  }
  return rates;
}

// What ApplyAddedVolumeRate gave: the failure, or the equations and blobs after it.
struct ApplyResult {
  std::optional<PressureFailure> failure;
  BuildResult after;
};

// Builds on one processor with `check`, then applies `rates` (CPU values; copied to the GPU for the GPU) and reads the
// equations and blobs.
ApplyResult ApplyRatesOnProcessor(
    SceneOnBothProcessors& scene,
    bool is_on_gpu,
    SealedBlobCheck check,
    const std::vector<double>& rates
) {
  EquationInputs inputs = is_on_gpu ? scene.gpu->inputs : scene.cpu_inputs;
  inputs.sealed_blob_check = check;
  PressureBuffers& buffers = is_on_gpu ? *scene.gpu->held.buffers : *scene.cpu_buffers;
  std::expected<PressureEquations, PressureFailure> built = BuildPressureEquations(inputs, buffers);
  ApplyResult result;
  if (!built.has_value()) {
    result.failure = built.error();
    return result;
  }
  grid::CellValues<double>& rate_values = is_on_gpu ? scene.gpu->added_volume_rate : *scene.cpu_added_volume_rate;
  const std::expected<void, BufferError> written =
      WriteBuffer<double>(std::span<const double>(rates), rate_values.buffer());
  EXPECT_TRUE(written.has_value());
  const std::expected<void, PressureFailure> applied = ApplyAddedVolumeRate(rate_values, *built, buffers);
  if (!applied.has_value()) {
    result.failure = applied.error();
    return result;
  }
  result.after = ReadBuildResult(built, buffers, scene.block_count);
  return result;
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ApplyAddedVolumeRate, OnGpu_MatchesCpu) {
  SceneSet set = BuildScenes();
  for (SceneOnBothProcessors& scene : set.scenes) {
    const std::size_t cell_place_count = std::size_t{scene.block_count} * kCellsPerBlock;
    std::vector<double> rates = BuildRates(cell_place_count);
    std::vector<double> bad_rates = rates;
    bad_rates[cell_place_count / 2] = std::numeric_limits<double>::quiet_NaN();
    bad_rates[cell_place_count / 3] = std::numeric_limits<double>::infinity();
    for (const SealedBlobCheck check : {SealedBlobCheck::kWhenBuilt, SealedBlobCheck::kWhenRatesApplied}) {
      for (const std::vector<double>* applied : {&rates, &bad_rates}) {
        const std::string where = scene.name
            + (check == SealedBlobCheck::kWhenBuilt ? ", checked when built" : ", checked when rates applied")
            + (applied == &rates ? ", good rates" : ", bad rates");
        const ApplyResult cpu = ApplyRatesOnProcessor(scene, false, check, *applied);
        const ApplyResult gpu = ApplyRatesOnProcessor(scene, true, check, *applied);
        ASSERT_EQ(cpu.failure.has_value(), gpu.failure.has_value()) << where;
        if (cpu.failure.has_value() && gpu.failure.has_value()) {
          EXPECT_EQ(ToFieldWords(*gpu.failure), ToFieldWords(*cpu.failure)) << where;
          continue;
        }
        CheckSameResult(where, cpu.after, gpu.after);
        const std::vector<std::uint64_t> words = ToResultWords(gpu.after);
        WriteResultDigest("ApplyAddedVolumeRate on the GPU, " + where, std::span<const std::uint64_t>(words));
      }
    }
  }
}

// The blob of every cell place of `scene` on one processor, or the failure.
struct BlobOfCellResult {
  std::optional<PressureFailure> failure;
  std::vector<std::uint32_t> blob_of_cell;
};

BlobOfCellResult FindBlobOfCellOnProcessor(SceneOnBothProcessors& scene, bool is_on_gpu) {
  const EquationInputs& inputs = is_on_gpu ? scene.gpu->inputs : scene.cpu_inputs;
  PressureBuffers& buffers = is_on_gpu ? *scene.gpu->held.buffers : *scene.cpu_buffers;
  const std::expected<PressureEquations, PressureFailure> built = BuildPressureEquations(inputs, buffers);
  BlobOfCellResult result;
  EXPECT_TRUE(built.has_value());
  if (!built.has_value()) {
    return result;
  }
  const RunOn run_on = is_on_gpu ? RunOn::kGpu : RunOn::kCpu;
  const std::size_t cell_places = std::size_t{scene.block_count} * kCellsPerBlock;
  std::expected<RunMemory, BufferError> memory =
      BuildRunMemory(run_on, ComputeRunMemoryPieceBytes(cell_places * sizeof(std::uint32_t)));
  EXPECT_TRUE(memory.has_value());
  if (!memory.has_value()) {
    return result;
  }
  const grid::StaggeredGrid& staggered_grid = *inputs.grid;
  std::expected<grid::CellValues<std::uint32_t>, grid::GridFailure> blob_of_cell =
      grid::BuildCellValues<std::uint32_t>(staggered_grid, *memory);
  EXPECT_TRUE(blob_of_cell.has_value());
  if (!blob_of_cell.has_value()) {
    return result;
  }
  const std::expected<void, PressureFailure> found = ComputeBlobOfCell(*built, *blob_of_cell);
  if (!found.has_value()) {
    result.failure = found.error();
    return result;
  }
  result.blob_of_cell = ReadValues(blob_of_cell->buffer(), cell_places);
  return result;
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ComputeBlobOfCell, OnGpu_MatchesCpu) {
  SceneSet set = BuildScenes();
  for (SceneOnBothProcessors& scene : set.scenes) {
    const BlobOfCellResult cpu = FindBlobOfCellOnProcessor(scene, false);
    const BlobOfCellResult gpu = FindBlobOfCellOnProcessor(scene, true);
    ASSERT_FALSE(cpu.failure.has_value()) << scene.name;
    ASSERT_FALSE(gpu.failure.has_value()) << scene.name;
    EXPECT_EQ(gpu.blob_of_cell, cpu.blob_of_cell) << scene.name;
    const std::vector<std::uint64_t> words(gpu.blob_of_cell.begin(), gpu.blob_of_cell.end());
    WriteResultDigest("ComputeBlobOfCell on the GPU, " + scene.name, std::span<const std::uint64_t>(words));
  }
}

// The CPU's check that a call is on one processor now has a GPU case: a CPU array beside GPU buffers fails
// kRunOnCallFailed.
TEST(BuildPressureEquations, CpuArrayBesideGpuBuffers_IsRunOnCallFailed) {
  SceneSet set = BuildScenes();
  ASSERT_FALSE(set.scenes.empty());
  SceneOnBothProcessors& scene = set.scenes.front();
  const std::expected<PressureEquations, PressureFailure> built =
      BuildPressureEquations(scene.cpu_inputs, *scene.gpu->held.buffers);
  ASSERT_FALSE(built.has_value());
  EXPECT_EQ(built.error().error, PressureError::kRunOnCallFailed);
  const std::expected<PressureEquations, PressureFailure> built_on_cpu =
      BuildPressureEquations(scene.gpu->inputs, *scene.cpu_buffers);
  ASSERT_FALSE(built_on_cpu.has_value());
  EXPECT_EQ(built_on_cpu.error().error, PressureError::kRunOnCallFailed);
}

TEST(BuildPressureEquations, StackOfTheGpuFunctions_IsWrittenToTheNotes) {
  std::uint64_t largest_bytes = 0;
  ASSERT_EQ(ReadEquationStackOnGpu(&largest_bytes), RunOnCallStatus::kDone);
  std::cout << "BuildPressureEquations: the GPU function that keeps the most local memory keeps " << largest_bytes
            << " bytes per thread\n";
  WriteResultNote(
      "BuildPressureEquations on the GPU: the most local memory per thread of its GPU functions is "
      + std::to_string(largest_bytes) + " bytes; the driver's default stack is 1024"
  );
  EXPECT_LE(largest_bytes, kEquationStackBytes);
}

}  // namespace
}  // namespace fluidity::pressure
