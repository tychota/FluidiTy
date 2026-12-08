// Needs a CUDA GPU: label gpu. Built in the CUDA container, run only on the owner's machine with a GPU.
//
// Runs every piece of the pressure solve of Tasks 38 and 39 (face inertia, pressure push, the velocity after the
// pressure, flow imbalance, volume error, own weight, start pressure, was-solved marks, the stop rule, the zero mean of
// the sealed blobs and the pressure offset) on the GPU for the mixed-size scene, the two-cell fixtures (fixture 1 as
// built, whose outlet carries a surface tension term, and fixture 2 closed at its outlet so that it is a sealed blob),
// the three bodies of the blob scenes and a closed box of two cell blocks whose one sealed blob has two run partials,
// and compares each call with the CPU's on the same scene. The scenes are built on the CPU and copied to a GPU grid
// (pressure/testing/gpu_equation_mirror.h); the equations are built on each processor, and every piece gets the same
// pattern of pressures, velocities and scales. The GPU runs the same steps as the CPU with contraction off, each cell
// gathers its connections in ascending face place, and every total goes through the blocks and the tree, so the two are
// the same bytes unless a value is NaN or comes from a transcendental function: no piece here calls one except the
// square root of the report's norm, which IEEE 754 rounds exactly, so every comparison is bit for bit. A scene in which
// nothing is built or every result is 0 would match any GPU half that writes nothing, so every scene must hold
// equations and connections and a push, a volume error and a blob offset that are not 0, and some scene must count a
// surface tension term, or the right-side norm of the stop rule never runs. The results of every GPU run go to
// WriteResultDigest, so a repeat run shows that the GPU wrote the same bytes twice. A failing piece must give the CPU's
// failure, whichever thread finds its item last, and an array on the CPU beside equations on the GPU is
// kRunOnCallFailed. The means of the sealed blobs must leave every solve vector of the buffers as it was, so that a
// solver keeps its search direction across them.

#include <gtest/gtest.h>

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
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
#include "fluidity/base/run_on.h"
#include "fluidity/base/run_on_call.h"
#include "fluidity/base/testing/base_support.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/pressure/coupled_solve_pieces.h"
#include "fluidity/pressure/flow_imbalance.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_solve.h"
#include "fluidity/pressure/solve_pieces_gpu.h"
#include "fluidity/pressure/solve_pieces_steps.h"
#include "fluidity/pressure/testing/box_scenes.h"
#include "fluidity/pressure/testing/gpu_equation_mirror.h"
#include "fluidity/pressure/testing/held_values.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

// clang-tidy: a test expands one branch for each EXPECT_ macro, so a loop of checks counts as complex.
// NOLINTBEGIN(readability-function-cognitive-complexity)

constexpr double kSentinel = 7777.0;  // Written before a call, so a place the call forgets to write shows.
constexpr double kStiffness = 1e6;  // Pa, a bulk stiffness that gives every cell a squeeze allowance above 0.

// One scene on both processors: the CPU scene's inputs and buffers, the mirror on the GPU, and the equations built on
// each.
struct Case {
  std::string name;
  EquationInputs cpu_inputs;
  PressureBuffers* cpu_buffers = nullptr;
  std::unique_ptr<GpuEquationMirror> mirror;
  PressureEquations cpu_equations;
  PressureEquations gpu_equations;
  std::vector<double> patterned_pressure;  // Pa, one for each cell place.
  std::vector<double> patterned_velocity;  // m/s, one for each face place; v_b except at the connections.
  std::vector<double> patterned_scale;  // No unit, one for each face place.
};

// The scenes of the cases stay alive here.
struct CaseSet {
  std::vector<std::unique_ptr<EquationScene>> equation_scenes;
  std::vector<std::unique_ptr<BoxScene>> box_scenes;
  std::vector<TwoCellFixture> fixtures;
  std::vector<Case> cases;
};

std::size_t ComputeCellPlaceCount(const grid::StaggeredGrid& staggered_grid) {
  return std::size_t{staggered_grid.counts().cell_blocks} * grid::kCellPlacesPerBlock;
}

std::size_t ComputeFacePlaceCount(const grid::StaggeredGrid& staggered_grid) {
  return std::size_t{staggered_grid.counts().cell_blocks} * grid::kFacePlacesPerBlock;
}

// Builds the equations of the case on both processors and its patterns. False when a build failed.
bool ApplyEquationsToCase(Case& scene_case) {
  const std::expected<PressureEquations, PressureFailure> cpu =
      BuildPressureEquations(scene_case.cpu_inputs, *scene_case.cpu_buffers);
  const std::expected<PressureEquations, PressureFailure> gpu =
      BuildPressureEquations(scene_case.mirror->inputs, *scene_case.mirror->held.buffers);
  EXPECT_TRUE(cpu.has_value() && gpu.has_value()) << scene_case.name;
  if (!cpu.has_value() || !gpu.has_value()) {
    return false;
  }
  scene_case.cpu_equations = *cpu;
  scene_case.gpu_equations = *gpu;
  const grid::StaggeredGrid& staggered_grid = *scene_case.cpu_inputs.grid;
  for (std::size_t place = 0; place < ComputeCellPlaceCount(staggered_grid); ++place) {
    scene_case.patterned_pressure.push_back(
        100.0 + (7.0 * static_cast<double>(place % 5)) + (0.001 * static_cast<double>(place))
    );
  }
  for (std::size_t place = 0; place < ComputeFacePlaceCount(staggered_grid); ++place) {
    scene_case.patterned_velocity.push_back(scene_case.cpu_inputs.velocity_before_pressure->data()[place]);
    scene_case.patterned_scale.push_back(0.25 + (0.75 * static_cast<double>(place % 4) / 3.0));
  }
  const EquationArrays& record = *scene_case.cpu_equations.arrays;
  for (std::uint32_t index = 0; index < record.connection_count; ++index) {
    const std::size_t place = record.connections[index].face_piece_index.value;
    scene_case.patterned_velocity[place] += 0.1 * std::sin(static_cast<double>(place) + 1.0);
  }
  return true;
}

void ApplyCaseToSet(
    CaseSet& set,
    const std::string& name,
    const EquationInputs& inputs,
    PressureBuffers* buffers,
    std::expected<grid::TestGrid, grid::GridFailure> gpu_grid
) {
  ASSERT_TRUE(gpu_grid.has_value()) << name;
  Case scene_case;
  scene_case.name = name;
  scene_case.cpu_inputs = inputs;
  scene_case.cpu_buffers = buffers;
  scene_case.mirror = BuildGpuEquationMirror(std::move(*gpu_grid), inputs);
  ASSERT_NE(scene_case.mirror, nullptr) << name;
  ASSERT_TRUE(ApplyEquationsToCase(scene_case)) << name;
  set.cases.push_back(std::move(scene_case));
}

// The mixed-size scene with a stiffness, a carried pressure and a velocity before pressure that differ from cell to
// cell, so every sum has terms of unequal size.
void ApplyPatternsToScene(EquationScene& scene) {
  const std::size_t place_count = ComputeCellPlaceCount(scene.test_grid.grid);
  for (std::size_t place = 0; place < place_count; ++place) {
    scene.arrays.bulk_stiffness.data()[place] = kStiffness;
    scene.arrays.carried_pressure.data()[place] = 1.0 + static_cast<double>(place);
  }
  const std::size_t face_count = ComputeFacePlaceCount(scene.test_grid.grid);
  for (std::size_t place = 0; place < face_count; ++place) {
    scene.arrays.velocity_before_pressure.data()[place] = 0.05 * std::cos(static_cast<double>(place));
  }
}

constexpr std::size_t kCaseCount = 5;
constexpr std::array<std::size_t, 3> kSealedCaseIndexes = {1, 3, 4};

// The cases that build on the CPU, in this order: the mixed-size scene, the sealed two-cell fixture, the open two-cell
// fixture, the three bodies and the closed box of two cell blocks (kCaseCount of them; the sealed blobs are in the
// cases of kSealedCaseIndexes).
CaseSet BuildCases() {
  CaseSet set;
  auto mixed = BuildMixedSizeScene(RunOn::kCpu, {.x = 4, .y = 4, .z = 4}, 0.0);
  EXPECT_TRUE(mixed.has_value());
  if (mixed.has_value()) {
    set.equation_scenes.push_back(std::move(*mixed));
    EquationScene& scene = *set.equation_scenes.back();
    ApplyPatternsToScene(scene);
    const contact::DomainBox split_box = {
        .low_corner = {.x = 0.2, .y = 0.2, .z = 0.2},
        .high_corner = {.x = 0.4, .y = 0.4, .z = 0.4},
    };
    ApplyCaseToSet(
        set,
        "mixed-size scene",
        scene.inputs(),
        scene.held.buffers.get(),
        BuildTwoLevelGrid(RunOn::kGpu, {.x = 0.0, .y = 0.0, .z = 0.0}, 0.05, {.x = 4, .y = 4, .z = 4}, split_box)
    );
  }
  std::expected<TwoCellFixture, PressureFailure> fixture = BuildTwoCellFixture(2);
  EXPECT_TRUE(fixture.has_value());
  if (fixture.has_value()) {
    // Closed at the outlet and with no added volume rate, so L and S are one kSealed blob (the sealed fixture of the
    // CPU test of the pieces).
    set.fixtures.push_back(std::move(*fixture));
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
    // As built: the outlet is open to the air and carries the surface tension term of 1 Pa, so the stop rule's
    // right-side norm runs.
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
  ThreeBodies bodies = BuildThreeBodies();
  EXPECT_NE(bodies.scene, nullptr);
  if (bodies.scene != nullptr) {
    set.box_scenes.push_back(std::move(bodies.scene));
    BoxScene& scene = *set.box_scenes.back();
    for (const grid::CellCoord coord : bodies.sealed) {
      scene.arrays.carried_pressure.data()[scene.PlaceOf(coord)] = 100.0 + static_cast<double>(coord.x);
    }
    ApplyCaseToSet(
        set,
        "three bodies",
        scene.inputs(),
        scene.held.buffers.get(),
        BuildBoxGrid(RunOn::kGpu, {.x = 0.0, .y = 0.0, .z = 0.0}, kBoxCellWidth, {.x = 4, .y = 4, .z = 4})
    );
  }
  // A closed box of 8 x 4 x 4 cells of liquid: one sealed blob across two cell blocks, so each blob total is a tree
  // over two run partials, one for each block.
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
    EXPECT_EQ(scene.block_count, 2U);
    ApplyCaseToSet(
        set,
        "closed box of two cell blocks",
        scene.inputs(),
        scene.held.buffers.get(),
        BuildBoxGrid(RunOn::kGpu, {.x = 0.0, .y = 0.0, .z = 0.0}, kBoxCellWidth, {.x = 8, .y = 4, .z = 4})
    );
  }
  return set;
}

// Takes the value out of `built`; a test that cannot build its arrays has nothing to compare, so it stops.
template <typename Held>
Held TakeBuilt(std::optional<Held> built) {
  if (!built.has_value()) {
    ADD_FAILURE() << "an array of the test could not be built";
    std::abort();
  }
  return std::move(*built);
}

// The arrays of the pieces on one processor: held values for the CPU, GPU arrays of the mirror for the GPU.
struct Side {
  const grid::StaggeredGrid* staggered_grid = nullptr;
  PressureBuffers* buffers = nullptr;
  PressureEquations equations;
  GpuEquationMirror* mirror = nullptr;  // Null for the CPU.
  std::vector<std::unique_ptr<HeldCellValues<double>>> held_cells;
  std::vector<std::unique_ptr<HeldFaceValues<double>>> held_faces;
  std::vector<std::unique_ptr<grid::CellValues<double>>> gpu_cells;
  std::vector<std::unique_ptr<grid::FaceValues<double>>> gpu_faces;
  std::vector<std::unique_ptr<HeldCellValues<std::uint8_t>>> held_cell_marks;
  std::vector<std::unique_ptr<HeldFaceValues<std::uint8_t>>> held_face_marks;
  std::vector<std::unique_ptr<grid::CellValues<std::uint8_t>>> gpu_cell_marks;
  std::vector<std::unique_ptr<grid::FaceValues<std::uint8_t>>> gpu_face_marks;

  // An array of one double for each cell place, holding `values`.
  grid::CellValues<double>& MakeCells(const std::vector<double>& values) {
    if (mirror == nullptr) {
      held_cells.push_back(
          std::make_unique<HeldCellValues<double>>(TakeBuilt(BuildHeldCellValues<double>(*staggered_grid, 0.0)))
      );
      for (std::size_t place = 0; place < values.size(); ++place) {
        held_cells.back()->values.data()[place] = values[place];
      }
      return held_cells.back()->values;
    }
    gpu_cells.push_back(
        std::make_unique<grid::CellValues<double>>(TakeBuilt(BuildGpuCellValues<double>(*mirror, values)))
    );
    return *gpu_cells.back();
  }

  grid::FaceValues<double>& MakeFaces(const std::vector<double>& values) {
    if (mirror == nullptr) {
      held_faces.push_back(
          std::make_unique<HeldFaceValues<double>>(TakeBuilt(BuildHeldFaceValues<double>(*staggered_grid, 0.0)))
      );
      for (std::size_t place = 0; place < values.size(); ++place) {
        held_faces.back()->values.data()[place] = values[place];
      }
      return held_faces.back()->values;
    }
    gpu_faces.push_back(
        std::make_unique<grid::FaceValues<double>>(TakeBuilt(BuildGpuFaceValues<double>(*mirror, values)))
    );
    return *gpu_faces.back();
  }

  grid::CellValues<std::uint8_t>& MakeCellMarks(std::uint8_t fill) {
    const std::vector<std::uint8_t> values(ComputeCellPlaceCount(*staggered_grid), fill);
    if (mirror == nullptr) {
      held_cell_marks.push_back(
          std::make_unique<HeldCellValues<std::uint8_t>>(
              TakeBuilt(BuildHeldCellValues<std::uint8_t>(*staggered_grid, fill))
          )
      );
      return held_cell_marks.back()->values;
    }
    gpu_cell_marks.push_back(
        std::make_unique<grid::CellValues<std::uint8_t>>(TakeBuilt(BuildGpuCellValues<std::uint8_t>(*mirror, values)))
    );
    return *gpu_cell_marks.back();
  }

  grid::FaceValues<std::uint8_t>& MakeFaceMarks(std::uint8_t fill) {
    const std::vector<std::uint8_t> values(ComputeFacePlaceCount(*staggered_grid), fill);
    if (mirror == nullptr) {
      held_face_marks.push_back(
          std::make_unique<HeldFaceValues<std::uint8_t>>(
              TakeBuilt(BuildHeldFaceValues<std::uint8_t>(*staggered_grid, fill))
          )
      );
      return held_face_marks.back()->values;
    }
    gpu_face_marks.push_back(
        std::make_unique<grid::FaceValues<std::uint8_t>>(TakeBuilt(BuildGpuFaceValues<std::uint8_t>(*mirror, values)))
    );
    return *gpu_face_marks.back();
  }

  // The blobs of the equations' buffers, read to the CPU.
  [[nodiscard]] std::vector<PressureBlob> ReadBlobs() const {
    const PressureArrays& arrays = ToPressureArrays(*buffers);
    std::vector<PressureBlob> blobs(equations.blobs.size());
    if (mirror == nullptr) {
      for (std::size_t blob = 0; blob < blobs.size(); ++blob) {
        blobs[blob] = arrays.blobs.data()[blob];
      }
    } else if (!blobs.empty()) {
      EXPECT_TRUE(ReadBuffer<PressureBlob>(arrays.blobs, 0, std::span<PressureBlob>(blobs)).has_value());
    }
    return blobs;
  }

  template <typename Values>
  auto Read(const Values& values, std::size_t count) {
    using Value = std::remove_cvref_t<decltype(*values.data())>;
    if (mirror == nullptr) {
      std::vector<Value> on_cpu(count);
      for (std::size_t place = 0; place < count; ++place) {
        on_cpu[place] = values.data()[place];
      }
      return on_cpu;
    }
    return ReadGpuValues(values, count);
  }
};

// What the pieces gave on one processor: named words, in the order the pieces ran.
struct PieceFields {
  std::vector<std::pair<std::string, std::vector<std::uint64_t>>> fields;
};

void ApplyWords(PieceFields& results, const std::string& name, const std::vector<double>& values) {
  std::vector<std::uint64_t> words;
  words.reserve(values.size());
  for (const double value : values) {
    words.push_back(std::bit_cast<std::uint64_t>(value));
  }
  results.fields.emplace_back(name, std::move(words));
}

void ApplyMarkWords(PieceFields& results, const std::string& name, const std::vector<std::uint8_t>& values) {
  std::vector<std::uint64_t> words;
  words.reserve(values.size());
  for (const std::uint8_t value : values) {
    words.push_back(value);
  }
  results.fields.emplace_back(name, std::move(words));
}

// Records a piece: its failure when it failed (its outputs are then unspecified and not compared), else the result that
// `read` gives.
template <typename Read>
void ApplyPiece(
    PieceFields& results,
    const std::string& name,
    const std::expected<void, PressureFailure>& done,
    Read read
) {
  if (!done.has_value()) {
    results.fields.emplace_back(name + " failure", ToFieldWords(done.error()));
    return;
  }
  read();
}

// The values of the blob pieces: a different value in every equation cell, kSentinel elsewhere.
std::vector<double> BuildBlobValues(const Case& scene_case, std::size_t cell_count) {
  std::vector<double> blob_values(cell_count, kSentinel);
  const EquationArrays& record = *scene_case.cpu_equations.arrays;
  for (std::uint32_t index = 0; index < record.equation_count; ++index) {
    blob_values[record.cell_equations[index].cell_index.value] = 10.0 + (3.0 * static_cast<double>(index % 5));
  }
  return blob_values;
}

// Runs every piece on `side` for the case's patterns: the results of the pieces that succeed, and the failures of the
// pieces given a bad value.
PieceFields ComputePiecesOnSide(Side& side, const Case& scene_case) {
  PieceFields results;
  const std::size_t cell_count = ComputeCellPlaceCount(*side.staggered_grid);
  const std::size_t face_count = ComputeFacePlaceCount(*side.staggered_grid);
  const std::vector<double> cell_sentinels(cell_count, kSentinel);
  const std::vector<double> face_sentinels(face_count, kSentinel);
  const grid::CellValues<double>& pressure = side.MakeCells(scene_case.patterned_pressure);
  const grid::FaceValues<double>& velocity = side.MakeFaces(scene_case.patterned_velocity);
  grid::FaceValues<double>& scale = side.MakeFaces(scene_case.patterned_scale);

  grid::FaceValues<double>& inertia = side.MakeFaces(face_sentinels);
  ApplyPiece(results, "face inertia", ComputeFaceInertia(side.equations, inertia), [&] {
    ApplyWords(results, "face inertia", side.Read(inertia, face_count));
  });
  for (const GivenTerms given_terms : {GivenTerms::kIncluded, GivenTerms::kLeftOut}) {
    const std::string suffix = given_terms == GivenTerms::kIncluded ? " included" : " left out";
    grid::FaceValues<double>& push = side.MakeFaces(face_sentinels);
    ApplyPiece(results, "push" + suffix, ComputePressurePush(side.equations, pressure, given_terms, push), [&] {
      ApplyWords(results, "push" + suffix, side.Read(push, face_count));
    });
    grid::CellValues<double>& volume_error = side.MakeCells(cell_sentinels);
    ApplyPiece(
        results,
        "volume error" + suffix,
        ComputeVolumeError(side.equations, pressure, velocity, given_terms, volume_error),
        [&] {
          ApplyWords(results, "volume error" + suffix, side.Read(volume_error, cell_count));
        }
    );
  }
  grid::FaceValues<double>& velocity_after = side.MakeFaces(scene_case.patterned_velocity);
  ApplyPiece(results, "velocity after pressure", ApplyPressure(side.equations, pressure, velocity_after), [&] {
    ApplyWords(results, "velocity after pressure", side.Read(velocity_after, face_count));
  });
  grid::CellValues<double>& flow_imbalance = side.MakeCells(cell_sentinels);
  ApplyPiece(results, "flow imbalance", ComputeFlowImbalance(side.equations, velocity, flow_imbalance), [&] {
    ApplyWords(results, "flow imbalance", side.Read(flow_imbalance, cell_count));
  });
  for (const bool is_scale_given : {false, true}) {
    const std::string name = is_scale_given ? "own weight with scale" : "own weight";
    grid::CellValues<double>& own_weight = side.MakeCells(cell_sentinels);
    ApplyPiece(results, name, ComputeOwnWeight(side.equations, is_scale_given ? &scale : nullptr, own_weight), [&] {
      ApplyWords(results, name, side.Read(own_weight, cell_count));
    });
  }
  grid::CellValues<double>& start_pressure = side.MakeCells(cell_sentinels);
  ApplyPiece(results, "start pressure", ComputeStartPressure(side.equations, start_pressure), [&] {
    ApplyWords(results, "start pressure", side.Read(start_pressure, cell_count));
  });
  grid::FaceValues<std::uint8_t>& was_solved = side.MakeFaceMarks(9);
  grid::CellValues<std::uint8_t>& cell_was_solved = side.MakeCellMarks(9);
  ApplyPiece(results, "was solved", ComputeWasSolved(side.equations, was_solved, cell_was_solved), [&] {
    ApplyMarkWords(results, "was solved", side.Read(was_solved, face_count));
    ApplyMarkWords(results, "cell was solved", side.Read(cell_was_solved, cell_count));
  });

  // The stop rule: a limit no cell is above gives the report, the default limit gives the failure of the worst cell.
  // The equations that hold a free solid count its motion on either processor.
  {
    const SolveSettings loose = {.max_iterations = 256, .max_volume_error_rate = 1e30};
    const std::expected<FlowImbalanceReport, PressureFailure> report =
        CheckFlowImbalance(side.equations, pressure, velocity, loose, *side.buffers);
    if (report.has_value()) {
      ApplyWords(
          results,
          "report",
          {
              report->max_volume_error_rate,
              static_cast<double>(report->worst_cell_index.value),
              report->net_volume_change,
              report->total_volume_change,
              report->equation_error_norm,
          }
      );
    } else {
      results.fields.emplace_back("report failure", ToFieldWords(report.error()));
    }
    const std::expected<FlowImbalanceReport, PressureFailure> strict =
        CheckFlowImbalance(side.equations, pressure, velocity, SolveSettings(), *side.buffers);
    results.fields.emplace_back(
        "strict check failure",
        strict.has_value() ? std::vector<std::uint64_t>{} : ToFieldWords(strict.error())
    );
  }

  // The sealed blobs: the zero mean and the pressure offset of a different value in every cell.
  const std::vector<double> blob_values = BuildBlobValues(scene_case, cell_count);
  grid::CellValues<double>& zero_mean = side.MakeCells(blob_values);
  ApplyPiece(results, "zero mean", ApplyZeroMeanToSealedBlobs(side.equations, zero_mean, *side.buffers), [&] {
    ApplyWords(results, "zero mean", side.Read(zero_mean, cell_count));
  });
  grid::CellValues<double>& offset_pressure = side.MakeCells(blob_values);
  ApplyPiece(results, "offset", ApplyPressureOffset(side.equations, offset_pressure, *side.buffers), [&] {
    ApplyWords(results, "offset", side.Read(offset_pressure, cell_count));
    std::vector<double> offsets;
    for (const PressureBlob& blob : side.ReadBlobs()) {
      offsets.push_back(blob.pressure_offset);
    }
    ApplyWords(results, "blob offsets", offsets);
  });
  return results;
}

Side BuildCpuSide(const Case& scene_case) {
  Side side;
  side.staggered_grid = scene_case.cpu_inputs.grid;
  side.buffers = scene_case.cpu_buffers;
  side.equations = scene_case.cpu_equations;
  return side;
}

Side BuildGpuSide(const Case& scene_case) {
  Side side;
  side.staggered_grid = &scene_case.mirror->test_grid.grid;
  side.buffers = scene_case.mirror->held.buffers.get();
  side.equations = scene_case.gpu_equations;
  side.mirror = scene_case.mirror.get();
  return side;
}

void CheckSameResults(const std::string& where, const PieceFields& cpu, const PieceFields& gpu) {
  ASSERT_EQ(cpu.fields.size(), gpu.fields.size()) << where;
  for (std::size_t index = 0; index < cpu.fields.size(); ++index) {
    ASSERT_EQ(cpu.fields[index].first, gpu.fields[index].first) << where;
    EXPECT_EQ(cpu.fields[index].second, gpu.fields[index].second) << where << ": " << cpu.fields[index].first;
  }
}

std::vector<std::uint64_t> ToDigestWords(const PieceFields& results) {
  std::vector<std::uint64_t> words;
  for (const auto& field : results.fields) {
    for (const std::uint64_t word : field.second) {
      words.push_back(word);
    }
  }
  return words;
}

// Whether the field `name` of `results` holds a word that is not the bits of 0.0 (so it is not a result that a GPU half
// that writes nothing would match).
bool ComputeIsAnyNonZero(const PieceFields& results, const std::string& name) {
  for (const auto& field : results.fields) {
    if (field.first != name) {
      continue;
    }
    for (const std::uint64_t word : field.second) {
      if (word != 0 && word != std::bit_cast<std::uint64_t>(kSentinel)) {
        return true;
      }
    }
  }
  return false;
}

TEST(SolvePieces, OnGpu_MatchesCpu) {
  const CaseSet set = BuildCases();
  ASSERT_EQ(set.cases.size(), kCaseCount);
  bool is_any_surface_tension_term = false;
  for (const Case& scene_case : set.cases) {
    is_any_surface_tension_term =
        is_any_surface_tension_term || scene_case.cpu_equations.arrays->surface_tension_term_count > 0;
    ASSERT_GT(scene_case.cpu_equations.equation_count, 0U) << scene_case.name;
    ASSERT_GT(scene_case.cpu_equations.connection_count, 0U) << scene_case.name;
    Side cpu_side = BuildCpuSide(scene_case);
    Side gpu_side = BuildGpuSide(scene_case);
    const PieceFields cpu = ComputePiecesOnSide(cpu_side, scene_case);
    const PieceFields gpu = ComputePiecesOnSide(gpu_side, scene_case);
    CheckSameResults(scene_case.name, cpu, gpu);
    EXPECT_TRUE(ComputeIsAnyNonZero(gpu, "push included")) << scene_case.name;
    EXPECT_TRUE(ComputeIsAnyNonZero(gpu, "volume error included")) << scene_case.name;
    EXPECT_TRUE(ComputeIsAnyNonZero(gpu, "own weight")) << scene_case.name;
    const std::vector<std::uint64_t> words = ToDigestWords(gpu);
    WriteResultDigest("The solve pieces on the GPU, " + scene_case.name, std::span<const std::uint64_t>(words));
  }
  // Without a term, the right-side norm of the stop rule (its launch and pointers) is never run on the GPU.
  EXPECT_TRUE(is_any_surface_tension_term);
}

TEST(SolvePieces, SealedBlobs_GiveANonZeroOffsetOnTheGpu) {
  CaseSet set = BuildCases();
  ASSERT_EQ(set.cases.size(), kCaseCount);
  for (const std::size_t index : kSealedCaseIndexes) {
    const Case& scene_case = set.cases[index];
    Side gpu_side = BuildGpuSide(scene_case);
    const PieceFields gpu = ComputePiecesOnSide(gpu_side, scene_case);
    EXPECT_TRUE(ComputeIsAnyNonZero(gpu, "blob offsets")) << scene_case.name;
  }
}

// One pattern for each solve vector of the buffers, different in every vector and every place.
// clang-tidy: the vector number and the count of places are two sizes, named for what they are.
// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
std::vector<double> BuildSolveVectorPattern(std::size_t vector, std::size_t count) {
  std::vector<double> pattern(count, 0.0);
  for (std::size_t place = 0; place < count; ++place) {
    pattern[place] = (1000.0 * static_cast<double>(vector + 1)) + (0.5 * static_cast<double>(place));
  }
  return pattern;
}

void ApplySolveVectorPatterns(const Side& side, std::size_t cell_count) {
  PressureArrays& arrays = ToPressureArrays(*side.buffers);
  for (std::size_t vector = 0; vector < kSolveVectorCount; ++vector) {
    const std::vector<double> pattern = BuildSolveVectorPattern(vector, cell_count);
    EXPECT_TRUE(WriteBuffer<double>(std::span<const double>(pattern), arrays.solve_vectors[vector]).has_value());
  }
}

// Whether solve vector `vector` of the side still holds its pattern, bit for bit, in its first `cell_count` places.
bool ComputeIsSolveVectorPattern(const Side& side, std::size_t vector, std::size_t cell_count) {
  const PressureArrays& arrays = ToPressureArrays(*side.buffers);
  std::vector<double> held(cell_count, 0.0);
  EXPECT_TRUE(ReadBuffer<double>(arrays.solve_vectors[vector], 0, std::span<double>(held)).has_value());
  const std::vector<double> pattern = BuildSolveVectorPattern(vector, cell_count);
  for (std::size_t place = 0; place < cell_count; ++place) {
    if (std::bit_cast<std::uint64_t>(held[place]) != std::bit_cast<std::uint64_t>(pattern[place])) {
      return false;
    }
  }
  return true;
}

TEST(SolvePieces, MeansOfSealedBlobs_LeaveTheSolveVectorsAlone) {
  // The zero mean is applied to a search direction while the other solve vectors hold the solver's state (design step
  // 19: z is vector 2 and d, vector 3, must survive), so on either processor the zero mean touches no solve vector and
  // the offset only vector 6, which holds its shifts. A GPU half that borrows a solve vector as room for the weighted
  // values of the means changes one of vectors 2 to 5.
  CaseSet set = BuildCases();
  ASSERT_EQ(set.cases.size(), kCaseCount);
  for (const std::size_t index : kSealedCaseIndexes) {
    const Case& scene_case = set.cases[index];
    Side cpu_side = BuildCpuSide(scene_case);
    Side gpu_side = BuildGpuSide(scene_case);
    for (Side* side : {&cpu_side, &gpu_side}) {
      const std::string where = scene_case.name + (side->mirror == nullptr ? " on the CPU" : " on the GPU");
      const std::size_t cell_count = ComputeCellPlaceCount(*side->staggered_grid);
      const std::vector<double> blob_values = BuildBlobValues(scene_case, cell_count);
      ApplySolveVectorPatterns(*side, cell_count);
      grid::CellValues<double>& zero_mean = side->MakeCells(blob_values);
      ASSERT_TRUE(ApplyZeroMeanToSealedBlobs(side->equations, zero_mean, *side->buffers).has_value()) << where;
      for (std::size_t vector = 0; vector < kSolveVectorCount; ++vector) {
        EXPECT_TRUE(ComputeIsSolveVectorPattern(*side, vector, cell_count))
            << where << ": zero mean, vector " << vector;
      }
      grid::CellValues<double>& offset_pressure = side->MakeCells(blob_values);
      ASSERT_TRUE(ApplyPressureOffset(side->equations, offset_pressure, *side->buffers).has_value()) << where;
      for (std::size_t vector = 0; vector + 1 < kSolveVectorCount; ++vector) {
        EXPECT_TRUE(ComputeIsSolveVectorPattern(*side, vector, cell_count)) << where << ": offset, vector " << vector;
      }
    }
  }
}

TEST(SolvePieces, OnGpuTwice_SameFields) {
  const CaseSet set = BuildCases();
  ASSERT_FALSE(set.cases.empty());
  for (const Case& scene_case : set.cases) {
    Side first_side = BuildGpuSide(scene_case);
    Side second_side = BuildGpuSide(scene_case);
    const PieceFields first = ComputePiecesOnSide(first_side, scene_case);
    const PieceFields second = ComputePiecesOnSide(second_side, scene_case);
    EXPECT_EQ(ToDigestWords(first), ToDigestWords(second)) << scene_case.name;
  }
}

TEST(SolvePieces, OnGpuFailure_ReportsTheCpuFailure) {
  CaseSet set = BuildCases();
  ASSERT_FALSE(set.cases.empty());
  for (Case& scene_case : set.cases) {
    const EquationArrays& record = *scene_case.cpu_equations.arrays;
    ASSERT_GT(record.connection_count, 0U) << scene_case.name;
    // Two velocities that are not finite at connections (one connection takes the infinity alone, as in the sealed
    // fixture): the lowest face place fails first, whichever thread finds its item last.
    const std::size_t early_place = record.connections[0].face_piece_index.value;
    const std::size_t late_place = record.connections[record.connection_count - 1].face_piece_index.value;
    scene_case.patterned_velocity[late_place] = std::numeric_limits<double>::quiet_NaN();
    scene_case.patterned_velocity[early_place] = std::numeric_limits<double>::infinity();
    scene_case.patterned_pressure[record.cell_equations[record.equation_count - 1].cell_index.value] =
        std::numeric_limits<double>::infinity();
    scene_case.patterned_scale[late_place] = -1.0;
    Side cpu_side = BuildCpuSide(scene_case);
    const PieceFields cpu = ComputePiecesOnSide(cpu_side, scene_case);
    for (int run = 0; run < 5; ++run) {
      Side gpu_side = BuildGpuSide(scene_case);
      const PieceFields gpu = ComputePiecesOnSide(gpu_side, scene_case);
      CheckSameResults(scene_case.name + ", run " + std::to_string(run), cpu, gpu);
    }
    // A scene whose pieces all succeed would match any GPU half that never reports a failure.
    std::size_t failure_count = 0;
    for (const auto& field : cpu.fields) {
      failure_count += field.first.ends_with("failure") && !field.second.empty() ? 1U : 0U;
    }
    EXPECT_GT(failure_count, 3U) << scene_case.name;
  }
}

TEST(SolvePieces, ArrayOnTheCpuBesideEquationsOnTheGpu_IsRunOnCallFailed) {
  CaseSet set = BuildCases();
  ASSERT_FALSE(set.cases.empty());
  const Case& scene_case = set.cases.front();
  Side cpu_side = BuildCpuSide(scene_case);
  const Side gpu_side = BuildGpuSide(scene_case);
  const std::vector<double> face_values(ComputeFacePlaceCount(*cpu_side.staggered_grid), 0.0);
  grid::FaceValues<double>& cpu_faces = cpu_side.MakeFaces(face_values);
  const std::expected<void, PressureFailure> mixed = ComputeFaceInertia(gpu_side.equations, cpu_faces);
  ASSERT_FALSE(mixed.has_value());
  EXPECT_EQ(mixed.error().error, PressureError::kRunOnCallFailed);
}

TEST(SolvePieces, CheckWithFreeSolids_OnGpuMatchesCpu) {
  // The first case is the mixed-size scene, which holds a free solid. The check counts the solid's motion from the
  // pressure it is given, on either processor: the report is the CPU's to the bit, and a pressure that is not finite in
  // an equation cell is the CPU's kBadInput before the velocity is read.
  const CaseSet set = BuildCases();
  ASSERT_EQ(set.cases.size(), kCaseCount);
  const Case& scene_case = set.cases.front();
  ASSERT_GT(scene_case.cpu_equations.arrays->free_solid_count, 0U);
  Side cpu_side = BuildCpuSide(scene_case);
  Side gpu_side = BuildGpuSide(scene_case);
  const SolveSettings loose = {.max_iterations = 256, .max_volume_error_rate = 1e30};
  const grid::CellValues<double>& cpu_pressure = cpu_side.MakeCells(scene_case.patterned_pressure);
  const grid::FaceValues<double>& cpu_velocity = cpu_side.MakeFaces(scene_case.patterned_velocity);
  const std::expected<FlowImbalanceReport, PressureFailure> cpu_report =
      CheckFlowImbalance(cpu_side.equations, cpu_pressure, cpu_velocity, loose, *cpu_side.buffers);
  ASSERT_TRUE(cpu_report.has_value());
  const grid::CellValues<double>& gpu_pressure = gpu_side.MakeCells(scene_case.patterned_pressure);
  const grid::FaceValues<double>& gpu_velocity = gpu_side.MakeFaces(scene_case.patterned_velocity);
  const std::expected<FlowImbalanceReport, PressureFailure> gpu_report =
      CheckFlowImbalance(gpu_side.equations, gpu_pressure, gpu_velocity, loose, *gpu_side.buffers);
  ASSERT_TRUE(gpu_report.has_value());
  EXPECT_EQ(
      std::bit_cast<std::uint64_t>(gpu_report->max_volume_error_rate),
      std::bit_cast<std::uint64_t>(cpu_report->max_volume_error_rate)
  );
  EXPECT_EQ(
      std::bit_cast<std::uint64_t>(gpu_report->equation_error_norm),
      std::bit_cast<std::uint64_t>(cpu_report->equation_error_norm)
  );
  EXPECT_EQ(
      std::bit_cast<std::uint64_t>(gpu_report->net_volume_change),
      std::bit_cast<std::uint64_t>(cpu_report->net_volume_change)
  );
  EXPECT_EQ(gpu_report->worst_cell_index.value, cpu_report->worst_cell_index.value);
  // A pressure that is not finite in the cell of the first equation: kBadInput there, on both.
  std::vector<double> bad_pressure = scene_case.patterned_pressure;
  const std::uint32_t first_place = cpu_side.equations.arrays->cell_equations[0].cell_index.value;
  bad_pressure[first_place] = std::numeric_limits<double>::quiet_NaN();
  const grid::CellValues<double>& cpu_bad = cpu_side.MakeCells(bad_pressure);
  const grid::CellValues<double>& gpu_bad = gpu_side.MakeCells(bad_pressure);
  const std::expected<FlowImbalanceReport, PressureFailure> cpu_failed =
      CheckFlowImbalance(cpu_side.equations, cpu_bad, cpu_velocity, loose, *cpu_side.buffers);
  const std::expected<FlowImbalanceReport, PressureFailure> gpu_failed =
      CheckFlowImbalance(gpu_side.equations, gpu_bad, gpu_velocity, loose, *gpu_side.buffers);
  ASSERT_FALSE(cpu_failed.has_value());
  ASSERT_FALSE(gpu_failed.has_value());
  EXPECT_EQ(gpu_failed.error().error, cpu_failed.error().error);
  EXPECT_EQ(gpu_failed.error().cell_index.value, cpu_failed.error().cell_index.value);
}

TEST(SolvePieces, StackOfTheGpuFunctions_IsWrittenToTheNotes) {
  std::uint64_t largest_bytes = 0;
  ASSERT_EQ(ReadSolveStackOnGpu(&largest_bytes), RunOnCallStatus::kDone);
  std::cout << "The solve pieces: the GPU function that keeps the most local memory keeps " << largest_bytes
            << " bytes per thread\n";
  WriteResultNote(
      "The solve pieces on the GPU: the most local memory per thread of their GPU functions is "
      + std::to_string(largest_bytes) + " bytes; the driver's default stack is 1024"
  );
  EXPECT_LE(largest_bytes, kSolveStackBytes);
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::pressure
