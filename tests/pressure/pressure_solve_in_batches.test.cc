#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "fluidity/base/axis.h"
#include "fluidity/base/run_on.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_solve.h"
#include "fluidity/pressure/pressure_solve_internal.h"
#include "fluidity/pressure/solve_batches.h"
#include "fluidity/pressure/solve_batches_internal.h"
#include "fluidity/pressure/testing/held_values.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

// SolvePressure on buffers in the batched layout, against the same call on buffers in one piece.
//
// The scenes are columns of 8 cell blocks in a line (one block in each layer of blocks, so CountBlocksInLargestLayer is
// 1): the two-cell fixtures of the analytic tests on L at z 3 and S at z 4 of a column of 1 m cells, and the
// hydrostatic column of 32 layers of 0.05 m, open at the top and with the top closed. A loaded piece of 3 blocks gives
// 8 batches of 1 block, 5 blocks give 3 batches, 7 blocks give 2.
//
// How a one-piece run is given the room of the batched layout: the factors of the direct solves have 4 * max_cells
// doubles in the batched layout and 32 * max_cells by default in one piece, so a test that compares the two byte for
// byte gives both CouplingRoom::max_direct_solve_values = 4 * max_cells. The tests of the tolerance of design 6 give
// each layout its default room (max_direct_solve_values 0), as the batched layout is meant to run. The small-blob
// scene, 8 blobs of 32 cells in the same grid, needs more direct-solve room than the batched layout has by default, so
// the two layouts solve differently there.

namespace fluidity::pressure {
namespace {

// clang-tidy: a test expands one branch for each EXPECT_ macro, so a loop of checks counts as complex; the scene
// builders hold optional pieces that each check guards with an ASSERT_ and a return.
// NOLINTBEGIN(readability-function-cognitive-complexity, bugprone-unchecked-optional-access,
// bugprone-easily-swappable-parameters)

constexpr double kSentinel = 7777.0;  // Written to the outputs before a call: a place the call writes shows.
constexpr std::uint64_t kStaleMark = 77;  // A step_try that a failed call must reset to 0.
constexpr double kRelativeTolerance = 1e-9;
constexpr std::uint32_t kColumnBlocks = 8;
constexpr std::uint32_t kColumnMaxCells = kColumnBlocks * 64;
constexpr std::uint32_t kBatchedRoom = 4 * kColumnMaxCells;  // Doubles of direct-solve factors in the batched layout.
constexpr std::int32_t kColumnLayers = 32;
constexpr double kLayerHeight = 0.05;  // m: a cell of the hydrostatic column.
constexpr std::array<std::uint32_t, 3> kLoadedBlockCounts = {3, 5, 7};  // Times CountBlocksInLargestLayer, which is 1.

// The words of a double: its bit pattern.
std::uint64_t ToWord(double value) {
  return std::bit_cast<std::uint64_t>(value);
}

// The try copies of one solve, bound to a grid, with the memory they live in. Held through a pointer, so the pointers
// in `arrays` stay valid.
struct SolvedOutputs {
  HeldCellValues<double> pressure;
  HeldFaceValues<double> velocity;
  SolvedArrays arrays;
};

std::unique_ptr<SolvedOutputs> BuildOutputs(const grid::StaggeredGrid& staggered_grid) {
  auto pressure = BuildHeldCellValues<double>(staggered_grid, kSentinel);
  auto velocity = BuildHeldFaceValues<double>(staggered_grid, kSentinel);
  if (!pressure.has_value() || !velocity.has_value()) {
    return nullptr;
  }
  auto outputs = std::make_unique<SolvedOutputs>();
  outputs->pressure = std::move(*pressure);
  outputs->velocity = std::move(*velocity);
  outputs->arrays = {
      .pressure = &outputs->pressure.values,
      .velocity_after_pressure = &outputs->velocity.values,
      .step_try = kStaleMark,
  };
  return outputs;
}

// Whether every place of the outputs still holds the sentinel and the mark the outputs started with.
bool ComputeAreOutputsUntouched(const SolvedOutputs& outputs, const grid::StaggeredGrid& staggered_grid) {
  const std::size_t cell_place_count = std::size_t{staggered_grid.counts().cell_blocks} * grid::kCellPlacesPerBlock;
  const std::size_t face_place_count = std::size_t{staggered_grid.counts().cell_blocks} * grid::kFacePlacesPerBlock;
  for (std::size_t place = 0; place < cell_place_count; ++place) {
    if (ToWord(outputs.pressure.values.data()[place]) != ToWord(kSentinel)) {
      return false;
    }
  }
  for (std::size_t place = 0; place < face_place_count; ++place) {
    if (ToWord(outputs.velocity.values.data()[place]) != ToWord(kSentinel)) {
      return false;
    }
  }
  return true;
}

// A scene, its equations and the outputs of a solve.
struct Prepared {
  std::unique_ptr<EquationScene> scene;
  PressureEquations equations;
  std::unique_ptr<SolvedOutputs> outputs;

  [[nodiscard]] PressureBuffers& buffers() const {
    return *scene->held.buffers;
  }
  [[nodiscard]] const SolveBatches& batches() const {
    return *FindSolveBatches(*scene->held.buffers);
  }
};

// Builds the equations of `scene` and the outputs of a solve on its grid.
std::optional<Prepared> BuildPreparedScene(std::unique_ptr<EquationScene> scene) {
  Prepared prepared;
  prepared.scene = std::move(scene);
  const std::expected<PressureEquations, PressureFailure> equations =
      BuildPressureEquations(prepared.scene->inputs(), *prepared.scene->held.buffers);
  if (!equations.has_value()) {
    return std::nullopt;
  }
  prepared.equations = *equations;
  prepared.outputs = BuildOutputs(prepared.scene->test_grid.grid);
  if (prepared.outputs == nullptr) {
    return std::nullopt;
  }
  return prepared;
}

// The two-cell fixture of the tall grid with a loaded piece of `loaded_blocks` blocks (0: one piece), both layouts with
// the room of the batched layout.
std::optional<Prepared> BuildFixture(int fixture, std::uint32_t loaded_blocks, TwoCellFixture& fixture_out) {
  std::expected<TwoCellFixture, PressureFailure> built = BuildTwoCellFixtureInTallGrid(
      fixture,
      {.max_loaded_blocks = loaded_blocks, .max_direct_solve_values = kBatchedRoom}
  );
  if (!built.has_value()) {
    return std::nullopt;
  }
  fixture_out.large_cell = built->large_cell;
  fixture_out.small_cell = built->small_cell;
  fixture_out.large_small_face = built->large_small_face;
  fixture_out.outlet_face = built->outlet_face;
  fixture_out.closed_low_x_face = built->closed_low_x_face;
  return BuildPreparedScene(std::move(built->scene));
}

// The hydrostatic column of 32 layers with a loaded piece of `loaded_blocks` blocks (0: one piece), both layouts with
// `direct_solve_values` doubles of direct-solve factors (0: the default room of each layout). With `is_top_closed` the
// pieces across the top of the grid are closed too: the whole column is one sealed blob.
std::optional<Prepared>
BuildColumn(std::uint32_t loaded_blocks, bool is_top_closed, std::uint32_t direct_solve_values = kBatchedRoom) {
  auto scene = BuildHydrostaticColumn(
      RunOn::kCpu,
      kColumnLayers,
      {.max_loaded_blocks = loaded_blocks, .max_direct_solve_values = direct_solve_values}
  );
  if (!scene.has_value()) {
    return std::nullopt;
  }
  if (is_top_closed) {
    const grid::StaggeredGrid& staggered_grid = (*scene)->test_grid.grid;
    const grid::GridTables tables = staggered_grid.tables(RunOn::kCpu);
    PressureArrays& arrays = ToPressureArrays(*(*scene)->held.buffers);
    const std::size_t face_place_count = std::size_t{staggered_grid.counts().cell_blocks} * grid::kFacePlacesPerBlock;
    for (std::size_t place = 0; place < face_place_count; ++place) {
      if (tables.face_piece_kinds[place] == grid::FacePieceKind::kGridEdgeHigh
          && grid::ToAxis(grid::FacePlaceIndex{static_cast<std::uint32_t>(place)}) == Axis::kZ) {
        arrays.face_piece_geometry.data()[place] = FacePieceGeometry{};
      }
    }
  }
  return BuildPreparedScene(std::move(*scene));
}

// What one solve of a prepared scene gave: its result or failure, and the outputs.
struct Solved {
  std::expected<SolveResult, PressureFailure> result;
  SolveCopyReport report;
};

Solved Solve(Prepared& prepared, const SolveSettings& settings, const std::atomic<bool>* cancel_requested) {
  if (FindSolveBatches(prepared.buffers()) != nullptr) {
    ResetSolveCopyReport(prepared.buffers());
  }
  Solved solved = {
      .result =
          SolvePressure(prepared.equations, settings, cancel_requested, prepared.outputs->arrays, prepared.buffers()),
      .report = {},
  };
  if (const SolveCopyReport* report = ReadSolveCopyReport(prepared.buffers()); report != nullptr) {
    solved.report = *report;
  }
  return solved;
}

// The results of a prepared scene as a SolvedScene: the discrete words, the pressure and the velocity after pressure.
SolvedScene ToSolvedScene(const Prepared& prepared, const SolveResult& result) {
  SolvedScene scene;
  scene.discrete_words.push_back(prepared.equations.equation_count);
  scene.discrete_words.push_back(prepared.equations.connection_count);
  scene.discrete_words.push_back(prepared.equations.blobs.size());
  for (const PressureBlob& blob : prepared.equations.blobs) {
    scene.discrete_words.push_back(static_cast<std::uint64_t>(blob.blob_class));
  }
  const PressureArrays& arrays = ToPressureArrays(*prepared.scene->held.buffers);
  for (std::uint32_t equation = 0; equation < prepared.equations.equation_count; ++equation) {
    scene.discrete_words.push_back(arrays.cell_equations.data()[equation].blob_index);
  }
  const std::uint32_t block_count = prepared.scene->test_grid.grid.counts().cell_blocks;
  for (std::size_t place = 0; place < std::size_t{block_count} * grid::kCellPlacesPerBlock; ++place) {
    scene.pressure.push_back(prepared.outputs->pressure.values.data()[place]);
  }
  for (std::size_t place = 0; place < std::size_t{block_count} * grid::kFacePlacesPerBlock; ++place) {
    scene.velocity_after_pressure.push_back(prepared.outputs->velocity.values.data()[place]);
  }
  scene.iteration_count = result.iteration_count;
  return scene;
}

// ---- TwoCellFixturesInATallGrid_SameAsOnePiece ----

// The pressures (Pa) in L and in S of the fixtures: 1 (1.75, 1.375), 2 (1.28125, 1.09375).
struct ExpectedPressures {
  double large = 0;
  double small = 0;
};

ExpectedPressures FindExpectedPressures(int fixture) {
  return fixture == 1 ? ExpectedPressures{.large = 1.75, .small = 1.375}
                      : ExpectedPressures{.large = 1.28125, .small = 1.09375};
}

void CheckNearRelative(double actual, double expected) {
  EXPECT_NEAR(actual, expected, kRelativeTolerance * std::abs(expected));
}

// Solves the fixture with a loaded piece of `loaded_blocks` blocks and checks the analytic pressures and velocities.
// Returns the solved scene of the run, or nothing when the run failed.
std::optional<SolvedScene> SolveFixtureAndCheck(int fixture, std::uint32_t loaded_blocks) {
  TwoCellFixture places;
  std::optional<Prepared> prepared = BuildFixture(fixture, loaded_blocks, places);
  EXPECT_TRUE(prepared.has_value());
  if (!prepared.has_value()) {
    return std::nullopt;
  }
  Solved solved = Solve(*prepared, SolveSettings{}, nullptr);
  EXPECT_TRUE(solved.result.has_value());
  if (!solved.result.has_value()) {
    return std::nullopt;
  }
  const ExpectedPressures expected = FindExpectedPressures(fixture);
  const grid::CellValues<double>& pressure = prepared->outputs->pressure.values;
  const grid::FaceValues<double>& velocity = prepared->outputs->velocity.values;
  CheckNearRelative(pressure.data()[places.large_cell.value], expected.large);
  CheckNearRelative(pressure.data()[places.small_cell.value], expected.small);
  CheckNearRelative(velocity.data()[places.large_small_face.value], fixture == 1 ? 0.5 : 0.25);
  CheckNearRelative(velocity.data()[places.outlet_face.value], fixture == 1 ? -1.5 : -0.375);
  EXPECT_EQ(prepared->outputs->arrays.step_try, prepared->equations.step_try);
  return ToSolvedScene(*prepared, *solved.result);
}

// The fixtures are solved in one piece and in batches of 3, 5 and 7 blocks: the L-S piece crosses a border of the
// batches of 1 block, and L and S lie in one batch of 3 blocks. Each gives the analytic pressures of the fixture, and
// every batched run gives the one-piece bytes (the room of the factors is the same).
TEST(SolvePressureInBatches, TwoCellFixturesInATallGrid_SameAsOnePiece) {
  for (const int fixture : {1, 2}) {
    SCOPED_TRACE(fixture);
    const std::optional<SolvedScene> one_piece = SolveFixtureAndCheck(fixture, 0);
    ASSERT_TRUE(one_piece.has_value());
    for (const std::uint32_t loaded_blocks : kLoadedBlockCounts) {
      SCOPED_TRACE(loaded_blocks);
      const std::optional<SolvedScene> batched = SolveFixtureAndCheck(fixture, loaded_blocks);
      ASSERT_TRUE(batched.has_value());
      EXPECT_EQ(batched->discrete_words, one_piece->discrete_words);
      EXPECT_EQ(batched->iteration_count, one_piece->iteration_count);
      ASSERT_EQ(batched->pressure.size(), one_piece->pressure.size());
      for (std::size_t place = 0; place < batched->pressure.size(); ++place) {
        EXPECT_EQ(ToWord(batched->pressure[place]), ToWord(one_piece->pressure[place])) << "cell place " << place;
      }
      ASSERT_EQ(batched->velocity_after_pressure.size(), one_piece->velocity_after_pressure.size());
      for (std::size_t place = 0; place < batched->velocity_after_pressure.size(); ++place) {
        EXPECT_EQ(ToWord(batched->velocity_after_pressure[place]), ToWord(one_piece->velocity_after_pressure[place]))
            << "face place " << place;
      }
    }
  }
}

// The two cells lie in two batches when a batch is a range of one block: the loaded piece of 3 blocks has 8 batches.
TEST(SolvePressureInBatches, TwoCellFixturesInATallGrid_TheCellsLieInTwoBatches) {
  TwoCellFixture places;
  std::optional<Prepared> prepared = BuildFixture(1, kLoadedBlockCounts[0], places);
  ASSERT_TRUE(prepared.has_value());
  const SolveBatches& batches = prepared->batches();
  ASSERT_EQ(batches.batch_count(), kColumnBlocks);
  EXPECT_EQ(places.large_cell.value / 64U, 0U);
  EXPECT_EQ(places.small_cell.value / 64U, 1U);
  EXPECT_NE(batches.range(0).first_block, batches.range(1).first_block);
}

// ---- The tolerance of design 6 on scenes ----

// The scene of the hydrostatic column, solved in the layout of `loaded_blocks` (0: one piece), with the room
// `direct_solve_values` (0: the default room of the layout).
std::optional<SolvedScene>
SolveColumnScene(std::uint32_t loaded_blocks, bool is_top_closed, std::uint32_t direct_solve_values = kBatchedRoom) {
  std::optional<Prepared> prepared = BuildColumn(loaded_blocks, is_top_closed, direct_solve_values);
  EXPECT_TRUE(prepared.has_value());
  if (!prepared.has_value()) {
    return std::nullopt;
  }
  Solved solved = Solve(*prepared, SolveSettings{}, nullptr);
  EXPECT_TRUE(solved.result.has_value());
  if (!solved.result.has_value()) {
    return std::nullopt;
  }
  return ToSolvedScene(*prepared, *solved.result);
}

// CountBlocksInLargestLayer of the grid of the column scenes.
std::uint32_t ComputeColumnBlocksInLargestLayer() {
  const std::optional<Prepared> prepared = BuildColumn(0, false);
  EXPECT_TRUE(prepared.has_value());
  if (!prepared.has_value()) {
    return 1;
  }
  return CountBlocksInLargestLayer(prepared->scene->test_grid.grid);
}

BatchedTolerance BuildColumnTolerance() {
  return {
      .max_volume_error_rate = SolveSettings{}.max_volume_error_rate,
      .cell_width = kLayerHeight,
      .face_density = kEquationDensity,
      .pressure_distance = kLayerHeight,
      .step_duration = kEquationStepDuration,
  };
}

// The open column, in one piece and in batches of 3, 5 and 7 blocks, each layout at its default room: within the
// tolerance of design 6, the three cuts the same bytes, and the one-piece run holds the hydrostatic pressure
// rho g (H - z) at a cell centre within the pressure bound (the bound of design 6, which is the same as for the
// difference between the layouts). The column is one blob, and a blob ends at a rung of at most 32 cells, so its
// direct solve takes at most 32 x 32 = 1024 doubles and fits the room of both layouts (2048 doubles in the batched
// layout, 16384 in one piece). The two layouts then solve alike (their bytes are equal), and this test does not reach
// the difference of the rooms: SmallBlobsBeyondTheBatchedRoom_WithinTolerance does.
TEST(SolvePressureInBatches, HydrostaticColumn_WithinTolerance) {
  CompareBatchedWithOnePiece(
      [](std::uint32_t loaded_blocks) {
        return SolveColumnScene(loaded_blocks, false, 0);
      },
      ComputeColumnBlocksInLargestLayer(),
      BuildColumnTolerance()
  );
  const std::optional<SolvedScene> one_piece = SolveColumnScene(0, false, 0);
  ASSERT_TRUE(one_piece.has_value());
  std::optional<Prepared> prepared = BuildColumn(0, false, 0);
  ASSERT_TRUE(prepared.has_value());
  const grid::GridTables tables = prepared->scene->test_grid.grid.tables(RunOn::kCpu);
  const BatchedTolerance tolerance = BuildColumnTolerance();
  const double velocity_bound = 2.0 * tolerance.max_volume_error_rate * tolerance.cell_width;
  const double pressure_bound =
      velocity_bound * tolerance.face_density * tolerance.pressure_distance / tolerance.step_duration;
  const double depth = kColumnLayers * kLayerHeight;
  for (std::size_t place = 0; place < one_piece->pressure.size(); ++place) {
    const grid::CellPlaceIndex cell{static_cast<std::uint32_t>(place)};
    if (tables.cell_states[place] != grid::CellState::kActive) {
      continue;
    }
    const double height = grid::ComputeCellCenter(tables, cell).z;
    EXPECT_NEAR(one_piece->pressure[place], kEquationDensity * kEquationGravity * (depth - height), pressure_bound)
        << "cell place " << place;
  }
}

// The column with its top closed is one sealed blob: the same tolerance, and the same bytes for the three cuts, each
// layout at its default room. Its direct solve takes at most 31 x 31 doubles (one cell is grounded), so the rooms make
// no difference here either.
TEST(SolvePressureInBatches, SealedColumn_WithinTolerance) {
  const std::optional<SolvedScene> one_piece = SolveColumnScene(0, true, 0);
  ASSERT_TRUE(one_piece.has_value());
  // The discrete words: the counts of equations, connections and blobs, then the class of the one blob.
  ASSERT_GT(one_piece->discrete_words.size(), 3U);
  EXPECT_EQ(one_piece->discrete_words[2], 1U);
  EXPECT_EQ(one_piece->discrete_words[3], static_cast<std::uint64_t>(BlobClass::kSealed));
  CompareBatchedWithOnePiece(
      [](std::uint32_t loaded_blocks) {
        return SolveColumnScene(loaded_blocks, true, 0);
      },
      ComputeColumnBlocksInLargestLayer(),
      BuildColumnTolerance()
  );
}

// With the same room for the factors the arithmetic of the two layouts is one arithmetic, so a batched solve gives the
// bytes of the solve in one piece, whatever the cut: the pressure, the velocity after pressure and the iteration count,
// for the open column and the sealed one.
TEST(SolvePressureInBatches, Columns_WithTheSameRoom_SameBytesAsOnePiece) {
  for (const bool is_top_closed : {false, true}) {
    SCOPED_TRACE(is_top_closed);
    const std::optional<SolvedScene> one_piece = SolveColumnScene(0, is_top_closed);
    ASSERT_TRUE(one_piece.has_value());
    for (const std::uint32_t loaded_blocks : kLoadedBlockCounts) {
      SCOPED_TRACE(loaded_blocks);
      const std::optional<SolvedScene> batched = SolveColumnScene(loaded_blocks, is_top_closed);
      ASSERT_TRUE(batched.has_value());
      EXPECT_EQ(batched->iteration_count, one_piece->iteration_count);
      EXPECT_EQ(batched->discrete_words, one_piece->discrete_words);
      ASSERT_EQ(batched->pressure.size(), one_piece->pressure.size());
      for (std::size_t place = 0; place < batched->pressure.size(); ++place) {
        EXPECT_EQ(ToWord(batched->pressure[place]), ToWord(one_piece->pressure[place])) << "cell place " << place;
      }
      ASSERT_EQ(batched->velocity_after_pressure.size(), one_piece->velocity_after_pressure.size());
      for (std::size_t place = 0; place < batched->velocity_after_pressure.size(); ++place) {
        EXPECT_EQ(ToWord(batched->velocity_after_pressure[place]), ToWord(one_piece->velocity_after_pressure[place]))
            << "face place " << place;
      }
    }
  }
}

// ---- Blocking-material faces and a free solid ----

constexpr grid::CellCoord kMixedBigCells = {.x = 4, .y = 4, .z = 32};  // 14 cell blocks in layers of 2.
constexpr double kMixedHeightOffset = 1.0;  // m.
constexpr std::uint32_t kMixedFaceRoom = 64;  // Blocking-material faces the buffers hold.
constexpr double kMixedFaceMass = 0.0375;  // kg.
// A layer of the mixed-size column is 2 blocks, so a loaded piece of 3 times a layer (6 blocks) cannot hold one big
// block and its 6 border blocks: the pieces here are 7 and 10 blocks.
constexpr std::array<std::uint32_t, 2> kMixedLoadedBlockCounts = {7, 10};

// Every air cell of the scene is one sealed gas blob (the air cells are those that hold neither liquid nor a solid),
// whose arrays are bound to the grid.
struct GasBlob {
  std::optional<HeldCellValues<std::uint32_t>> blob_of_cell;  // 0 in every air cell, else kNoBlob.
  std::optional<HeldCellValues<double>> pressure_above_background;  // 0 Pa in every cell.
  SealedGasBlob blob;
};

GasBlob BuildGasBlob(const EquationScene& scene) {
  GasBlob gas;
  const grid::StaggeredGrid& staggered_grid = scene.test_grid.grid;
  gas.blob_of_cell = BuildHeldCellValues<std::uint32_t>(staggered_grid, kNoBlob);
  gas.pressure_above_background = BuildHeldCellValues<double>(staggered_grid, 0.0);
  EXPECT_TRUE(gas.blob_of_cell.has_value() && gas.pressure_above_background.has_value());
  if (!gas.blob_of_cell.has_value() || !gas.pressure_above_background.has_value()) {
    return gas;
  }
  const std::uint32_t cell_place_count = staggered_grid.counts().cell_blocks * 64U;
  std::uint32_t first_air_place = grid::kNoIndex;
  for (std::uint32_t cell_place = 0; cell_place < cell_place_count; ++cell_place) {
    if (scene.geometry.cells->data()[cell_place].content == CellContent::kAir) {
      gas.blob_of_cell->values.data()[cell_place] = 0;
      first_air_place = std::min(first_air_place, cell_place);
    }
  }
  gas.blob = {
      .first_cell_index = {.value = first_air_place},
      .gas_volume = 0.5,
      .background_pressure = 101325.0,
      .heat_ratio = 1.4,
  };
  return gas;
}

// The mixed-size column (28 blocking-material faces on the solid, and a free solid pushing 3 cells), its equations and
// the outputs of a solve, with a loaded piece of `loaded_blocks` blocks (0: one piece), the room of the batched layout,
// and the air of the scene as one sealed gas blob when `has_gas`.
struct MixedSetup {
  std::unique_ptr<EquationScene> scene;
  std::vector<BlockingMaterialFace> faces;
  GasBlob gas;
  PressureEquations equations;
  std::unique_ptr<SolvedOutputs> outputs;
  std::vector<double> material_velocity;
  std::vector<double> gas_pressure;
};

std::unique_ptr<MixedSetup> BuildMixedSetup(std::uint32_t loaded_blocks, bool has_gas) {
  std::expected<std::unique_ptr<EquationScene>, PressureFailure> built = BuildMixedSizeScene(
      RunOn::kCpu,
      kMixedBigCells,
      kMixedHeightOffset,
      {.max_blocking_material_faces = kMixedFaceRoom,
       .max_sealed_gas_blobs = has_gas ? 1U : 0U,
       .max_loaded_blocks = loaded_blocks,
       .max_direct_solve_values = 14 * 64 * 4}
  );
  EXPECT_TRUE(built.has_value());
  if (!built.has_value()) {
    return nullptr;
  }
  auto setup = std::make_unique<MixedSetup>();
  setup->scene = std::move(*built);
  EquationScene& scene = *setup->scene;
  // The liquid has fallen for one step: the equations have a right side, so the solve iterates.
  const std::size_t face_place_count =
      std::size_t{scene.test_grid.grid.counts().cell_blocks} * static_cast<std::size_t>(grid::kFacePlacesPerBlock);
  for (std::size_t place = 0; place < face_place_count; ++place) {
    if (grid::ToAxis(grid::FacePlaceIndex{static_cast<std::uint32_t>(place)}) == Axis::kZ) {
      scene.arrays.velocity_before_pressure.data()[place] = -kEquationGravity * kEquationStepDuration;
    }
  }
  setup->faces = BuildBlockingMaterialFacesForTest(scene.test_grid.grid, scene.geometry, kMixedFaceMass, 0.0);
  if (has_gas) {
    setup->gas = BuildGasBlob(scene);
  }
  EquationInputs inputs = scene.inputs();
  inputs.blocking_material_faces = std::span<const BlockingMaterialFace>(setup->faces);
  if (has_gas) {
    inputs.sealed_gas_blobs = std::span<const SealedGasBlob>(&setup->gas.blob, 1);
    inputs.sealed_gas_blob_of_cell = &setup->gas.blob_of_cell->values;
    inputs.gas_pressure_above_background = &setup->gas.pressure_above_background->values;
  }
  const std::expected<PressureEquations, PressureFailure> equations =
      BuildPressureEquations(inputs, *scene.held.buffers);
  EXPECT_TRUE(equations.has_value());
  if (!equations.has_value()) {
    return nullptr;
  }
  setup->equations = *equations;
  setup->outputs = BuildOutputs(scene.test_grid.grid);
  EXPECT_NE(setup->outputs, nullptr);
  if (setup->outputs == nullptr) {
    return nullptr;
  }
  setup->material_velocity.assign(equations->blocking_material_face_count, kSentinel);
  setup->gas_pressure.assign(equations->sealed_gas_blob_count, kSentinel);
  setup->outputs->arrays.blocking_material_velocity_after_pressure = std::span<double>(setup->material_velocity);
  setup->outputs->arrays.sealed_gas_pressure = std::span<double>(setup->gas_pressure);
  return setup;
}

// What a solve of the mixed-size scene gave: the pressure, the velocity after pressure, the velocity of each
// blocking-material face and the pressure of each sealed gas blob as words, with the iteration count.
struct MixedSolve {
  std::vector<std::uint64_t> words;
  int iteration_count = 0;
  std::size_t face_count = 0;
};

std::optional<MixedSolve> SolveMixedScene(std::uint32_t loaded_blocks, bool has_gas) {
  std::unique_ptr<MixedSetup> setup = BuildMixedSetup(loaded_blocks, has_gas);
  if (setup == nullptr) {
    return std::nullopt;
  }
  const std::expected<SolveResult, PressureFailure> solved =
      SolvePressure(setup->equations, SolveSettings{}, nullptr, setup->outputs->arrays, *setup->scene->held.buffers);
  EXPECT_TRUE(solved.has_value());
  if (!solved.has_value()) {
    return std::nullopt;
  }
  MixedSolve result;
  result.iteration_count = solved->iteration_count;
  result.face_count = setup->material_velocity.size();
  const std::uint32_t block_count = setup->scene->test_grid.grid.counts().cell_blocks;
  for (std::size_t place = 0; place < std::size_t{block_count} * grid::kCellPlacesPerBlock; ++place) {
    result.words.push_back(ToWord(setup->outputs->pressure.values.data()[place]));
  }
  for (std::size_t place = 0; place < std::size_t{block_count} * grid::kFacePlacesPerBlock; ++place) {
    result.words.push_back(ToWord(setup->outputs->velocity.values.data()[place]));
  }
  for (const double velocity : setup->material_velocity) {
    result.words.push_back(ToWord(velocity));
  }
  for (const double pressure : setup->gas_pressure) {
    result.words.push_back(ToWord(pressure));
  }
  return result;
}

// Blocking-material faces and the pushes of a free solid in the equations: the solve in batches (the step of each
// iteration fused with the first sweep of the next, as the scene has no kSealed blob; the push sums and the responses
// on the processor) gives the bytes of the solve in one piece with the same room.
TEST(SolvePressureInBatches, MaterialFacesAndFreeSolid_SameBytesAsOnePiece) {
  const std::optional<MixedSolve> one_piece = SolveMixedScene(0, false);
  ASSERT_TRUE(one_piece.has_value());
  EXPECT_EQ(one_piece->face_count, 28U);
  for (const std::uint32_t loaded_blocks : kMixedLoadedBlockCounts) {
    SCOPED_TRACE(loaded_blocks);
    const std::optional<MixedSolve> batched = SolveMixedScene(loaded_blocks, false);
    ASSERT_TRUE(batched.has_value());
    EXPECT_EQ(batched->iteration_count, one_piece->iteration_count);
    EXPECT_TRUE(batched->words == one_piece->words);
  }
}

// The same with the air of the scene one sealed gas blob: the rank-one term of the blob, the pressure of the blob in
// the candidate and in the outputs.
TEST(SolvePressureInBatches, MaterialFacesFreeSolidAndSealedGas_SameBytesAsOnePiece) {
  const std::optional<MixedSolve> one_piece = SolveMixedScene(0, true);
  ASSERT_TRUE(one_piece.has_value());
  // The last word is the pressure of the blob, written by the solve.
  EXPECT_NE(one_piece->words.back(), ToWord(kSentinel));
  for (const std::uint32_t loaded_blocks : kMixedLoadedBlockCounts) {
    SCOPED_TRACE(loaded_blocks);
    const std::optional<MixedSolve> batched = SolveMixedScene(loaded_blocks, true);
    ASSERT_TRUE(batched.has_value());
    EXPECT_EQ(batched->iteration_count, one_piece->iteration_count);
    EXPECT_TRUE(batched->words == one_piece->words);
  }
}

// A free solid, blocking-material faces and a sealed gas blob do not add a sweep: with no sealed blob an iteration
// takes 3 sweeps (the totals of the solids and of the blob come from the sweep before, on the processor).
TEST(SolvePressureInBatches, SweepsPerIteration_WithMaterialFacesFreeSolidAndSealedGas) {
  std::array<std::uint32_t, 3> sweeps = {};
  for (std::size_t index = 0; index < sweeps.size(); ++index) {
    std::unique_ptr<MixedSetup> setup = BuildMixedSetup(kMixedLoadedBlockCounts[0], true);
    ASSERT_NE(setup, nullptr);
    PressureBuffers& buffers = *setup->scene->held.buffers;
    ResetSolveCopyReport(buffers);
    // A limit no cell reaches keeps the solve iterating until max_iterations.
    const SolveSettings settings = {.max_iterations = static_cast<int>(index) + 2, .max_volume_error_rate = 1e-300};
    const std::expected<SolveResult, PressureFailure> solved =
        SolvePressure(setup->equations, settings, nullptr, setup->outputs->arrays, buffers);
    ASSERT_FALSE(solved.has_value());
    EXPECT_EQ(solved.error().error, PressureError::kNotConverged);
    const SolveCopyReport& report = *ReadSolveCopyReport(buffers);
    EXPECT_EQ(report.batch_loads, report.sweep_count * FindSolveBatches(buffers)->batch_count());
    sweeps[index] = report.sweep_count;
  }
  EXPECT_EQ(sweeps[1] - sweeps[0], 3U);
  EXPECT_EQ(sweeps[2] - sweeps[1], 3U);
}

// What the restart test's callback does: after the iteration `after_iteration`, once, it scales the error the iteration
// keeps by `factor`, so that error no longer equals b - A p.
struct ScaleKeptErrorOnce {
  int after_iteration = 0;
  double factor = 1.0;
  std::size_t place_count = 0;
  int scale_count = 0;
};

void ApplyScaleKeptErrorOnce(void* context, int iteration_count, double* kept_error) {
  auto* state = static_cast<ScaleKeptErrorOnce*>(context);
  if (iteration_count != state->after_iteration) {
    return;
  }
  ++state->scale_count;
  for (std::size_t place = 0; place < state->place_count; ++place) {
    kept_error[place] = state->factor * kept_error[place];
  }
}

// After iteration 1 the kept error is cut to a billionth of itself, so it passes the stop rule while the pressure is
// still far from the solution: the first check fails and the solve restarts from the true error (b - A p), as the solve
// in one piece does. The failed check costs 3 sweeps in batches: the candidate, the check, and the true error of the
// restart. The batched solve gives the pressure, the iteration count and the restart count of the solve in one piece,
// to the bit.
TEST(SolvePressureInBatches, KeptErrorFarBelowTheTrueError_IsRebuiltFromThePressure) {
  std::array<std::optional<SolvedScene>, 2> solved;
  std::array<int, 2> restart_counts = {};
  for (std::size_t layout = 0; layout < solved.size(); ++layout) {
    std::optional<Prepared> prepared = BuildColumn(layout == 0 ? 0 : kLoadedBlockCounts[0], false);
    ASSERT_TRUE(prepared.has_value());
    const std::size_t place_count = std::size_t{prepared->scene->test_grid.grid.counts().cell_blocks} * 64U;
    ScaleKeptErrorOnce state = {.after_iteration = 1, .factor = 1e-9, .place_count = place_count};
    ApplyOnIterationDone(ApplyScaleKeptErrorOnce, &state);
    Solved run = Solve(*prepared, SolveSettings{}, nullptr);
    ApplyOnIterationDone(nullptr, nullptr);
    ASSERT_TRUE(run.result.has_value());
    EXPECT_EQ(state.scale_count, 1);
    EXPECT_GT(run.result->iteration_count, 1);
    EXPECT_GE(run.result->restart_count, 1);
    restart_counts[layout] = run.result->restart_count;
    solved[layout] = ToSolvedScene(*prepared, *run.result);
  }
  EXPECT_EQ(restart_counts[1], restart_counts[0]);
  ASSERT_TRUE(solved[0].has_value() && solved[1].has_value());
  EXPECT_EQ(solved[1]->iteration_count, solved[0]->iteration_count);
  ASSERT_EQ(solved[1]->pressure.size(), solved[0]->pressure.size());
  for (std::size_t place = 0; place < solved[0]->pressure.size(); ++place) {
    EXPECT_EQ(ToWord(solved[1]->pressure[place]), ToWord(solved[0]->pressure[place])) << "cell place " << place;
  }
}

// A repeat of a batched solve and a solve in batches with another cut give the same bytes.
TEST(SolvePressureInBatches, RepeatedSolve_GivesTheSameBytes) {
  std::optional<Prepared> prepared = BuildColumn(kLoadedBlockCounts[0], false);
  ASSERT_TRUE(prepared.has_value());
  Solved first = Solve(*prepared, SolveSettings{}, nullptr);
  ASSERT_TRUE(first.result.has_value());
  const SolvedScene first_scene = ToSolvedScene(*prepared, *first.result);
  prepared->outputs->arrays.step_try = kStaleMark;
  Solved second = Solve(*prepared, SolveSettings{}, nullptr);
  ASSERT_TRUE(second.result.has_value());
  const SolvedScene second_scene = ToSolvedScene(*prepared, *second.result);
  EXPECT_EQ(first_scene.iteration_count, second_scene.iteration_count);
  ASSERT_EQ(first_scene.pressure.size(), second_scene.pressure.size());
  for (std::size_t place = 0; place < first_scene.pressure.size(); ++place) {
    EXPECT_EQ(ToWord(first_scene.pressure[place]), ToWord(second_scene.pressure[place])) << "cell place " << place;
  }
  EXPECT_EQ(first.report.batch_loads, second.report.batch_loads);
}

// ---- Batches that do not fit the grid of the call ----

// Batches that were never cut for the grid (a cut that failed, here for a grid of 16 blocks above the 8 the buffers
// hold, drops the cut) give kWrongStageOrder, and the outputs keep their bytes and the mark is 0.
TEST(SolvePressureInBatches, BatchesNeverCut_WrongStageOrderKeepsOutputs) {
  std::optional<Prepared> prepared = BuildColumn(kLoadedBlockCounts[0], false);
  ASSERT_TRUE(prepared.has_value());
  auto larger_grid = BuildTallBoxGrid(RunOn::kCpu, 1.0, {.x = 4, .y = 4, .z = 64});
  ASSERT_TRUE(larger_grid.has_value());
  const std::expected<void, PressureFailure> cut =
      ApplySolveBatches(larger_grid->grid, *FindMutableSolveBatches(prepared->buffers()));
  ASSERT_FALSE(cut.has_value());
  EXPECT_EQ(cut.error().error, PressureError::kBadInput);
  prepared->outputs->arrays.step_try = kStaleMark;
  const Solved solved = Solve(*prepared, SolveSettings{}, nullptr);
  ASSERT_FALSE(solved.result.has_value());
  EXPECT_EQ(solved.result.error().error, PressureError::kWrongStageOrder);
  EXPECT_EQ(prepared->outputs->arrays.step_try, 0U);
  EXPECT_TRUE(ComputeAreOutputsUntouched(*prepared->outputs, prepared->scene->test_grid.grid));
}

// ---- Cancel between batches ----

// The callback of the cancel test: sets the flag (the context) at the load whose number is the number the test chose.
struct CancelAtLoad {
  std::atomic<bool>* cancel_requested = nullptr;
  std::uint32_t load_number = 0;
};

void ApplyCancelAtLoad(void* context, std::uint32_t load_number) {
  const auto* cancel = static_cast<const CancelAtLoad*>(context);
  if (load_number == cancel->load_number) {
    cancel->cancel_requested->store(true);
  }
}

constexpr std::uint32_t kSweepsOfTheLadderBuild = 5;  // The ladder is built, in 5 sweeps, before the solve's own.

// The flag is read before every load of the solve's own sweeps. Set at the 7th load of the first of them (the ladder's
// 5 sweeps load first and read no flag), the solve loads 6 batches, is cancelled at the 7th, and writes nothing: the
// outputs keep their bytes and the mark is 0. With the flag cleared the same buffers solve.
TEST(SolvePressureInBatches, CancelBetweenBatches_ReturnsCancelledOutputsUntouched) {
  std::optional<Prepared> prepared = BuildColumn(kLoadedBlockCounts[0], false);
  ASSERT_TRUE(prepared.has_value());
  const std::uint32_t batch_count = prepared->batches().batch_count();
  ASSERT_GE(batch_count, 7U);
  std::atomic<bool> cancel_requested{false};
  const CancelAtLoad cancel = {
      .cancel_requested = &cancel_requested,
      .load_number = (kSweepsOfTheLadderBuild * batch_count) + 7,
  };
  ApplyOnBatchLoad(&ApplyCancelAtLoad, const_cast<CancelAtLoad*>(&cancel));
  const Solved cancelled = Solve(*prepared, SolveSettings{}, &cancel_requested);
  ApplyOnBatchLoad(nullptr, nullptr);
  ASSERT_FALSE(cancelled.result.has_value());
  EXPECT_EQ(cancelled.result.error().error, PressureError::kCancelled);
  EXPECT_EQ(cancelled.report.batch_loads, (kSweepsOfTheLadderBuild * batch_count) + 6);
  EXPECT_EQ(prepared->outputs->arrays.step_try, 0U);
  EXPECT_TRUE(ComputeAreOutputsUntouched(*prepared->outputs, prepared->scene->test_grid.grid));
  cancel_requested.store(false);
  prepared->outputs->arrays.step_try = kStaleMark;
  const Solved solved = Solve(*prepared, SolveSettings{}, &cancel_requested);
  EXPECT_TRUE(solved.result.has_value());
}

// A flag that is set before the call cancels at the first load of the solve's own sweeps, which comes after the
// ladder's.
TEST(SolvePressureInBatches, CancelSetBeforeTheCall_ReturnsCancelledOutputsUntouched) {
  std::optional<Prepared> prepared = BuildColumn(kLoadedBlockCounts[0], false);
  ASSERT_TRUE(prepared.has_value());
  const std::atomic<bool> cancel_requested{true};
  const Solved cancelled = Solve(*prepared, SolveSettings{}, &cancel_requested);
  ASSERT_FALSE(cancelled.result.has_value());
  EXPECT_EQ(cancelled.result.error().error, PressureError::kCancelled);
  EXPECT_EQ(prepared->outputs->arrays.step_try, 0U);
  EXPECT_TRUE(ComputeAreOutputsUntouched(*prepared->outputs, prepared->scene->test_grid.grid));
}

// ---- A failure in one batch ----

// The failure as words, to compare two failures to the bit.
std::vector<std::uint64_t> ToFailureWords(const PressureFailure& failure) {
  return ToFieldWords(failure);
}

// A right side that is not finite in the last equation of the grid, which lies in the last batch: kNotFinite at that
// cell, as in one piece, and no output changed.
TEST(SolvePressureInBatches, FailureInOneBatch_WritesNothing) {
  std::optional<Prepared> one_piece = BuildColumn(0, false);
  std::optional<Prepared> batched = BuildColumn(kLoadedBlockCounts[0], false);
  ASSERT_TRUE(one_piece.has_value());
  ASSERT_TRUE(batched.has_value());
  const std::uint32_t last_equation = batched->equations.equation_count - 1;
  const double not_finite = std::numeric_limits<double>::quiet_NaN();
  ToPressureArrays(one_piece->buffers()).cell_equations.data()[last_equation].added_volume_rate = not_finite;
  ToPressureArrays(batched->buffers()).cell_equations.data()[last_equation].added_volume_rate = not_finite;
  const std::uint32_t last_cell_place =
      ToPressureArrays(batched->buffers()).cell_equations.data()[last_equation].cell_index.value;
  ASSERT_GE(last_cell_place / 64U, batched->batches().range(batched->batches().batch_count() - 1).first_block);
  const Solved expected = Solve(*one_piece, SolveSettings{}, nullptr);
  const Solved actual = Solve(*batched, SolveSettings{}, nullptr);
  ASSERT_FALSE(expected.result.has_value());
  ASSERT_FALSE(actual.result.has_value());
  EXPECT_EQ(actual.result.error().error, PressureError::kNotFinite);
  EXPECT_EQ(actual.result.error().cell_index.value, last_cell_place);
  EXPECT_EQ(ToFailureWords(actual.result.error()), ToFailureWords(expected.result.error()));
  EXPECT_EQ(batched->outputs->arrays.step_try, 0U);
  EXPECT_TRUE(ComputeAreOutputsUntouched(*batched->outputs, batched->scene->test_grid.grid));
}

// A velocity before pressure that is not finite at the last connection of the grid, in the last batch, is found when
// the candidate velocity is formed, after the iterations: the failure is the one of the solve in one piece, and no
// batch before the last has written its outputs.
TEST(SolvePressureInBatches, FailureInTheLastBatchOfTheCandidate_WritesNothing) {
  std::optional<Prepared> one_piece = BuildColumn(0, false);
  std::optional<Prepared> batched = BuildColumn(kLoadedBlockCounts[0], false);
  ASSERT_TRUE(one_piece.has_value());
  ASSERT_TRUE(batched.has_value());
  const PressureArrays& arrays = ToPressureArrays(batched->buffers());
  const std::uint32_t last_face_place =
      arrays.connections.data()[batched->equations.connection_count - 1].face_piece_index.value;
  ASSERT_GE(last_face_place / 240U, batched->batches().range(batched->batches().batch_count() - 1).first_block);
  const double not_finite = std::numeric_limits<double>::quiet_NaN();
  one_piece->scene->arrays.velocity_before_pressure.data()[last_face_place] = not_finite;
  batched->scene->arrays.velocity_before_pressure.data()[last_face_place] = not_finite;
  const Solved expected = Solve(*one_piece, SolveSettings{}, nullptr);
  const Solved actual = Solve(*batched, SolveSettings{}, nullptr);
  ASSERT_FALSE(expected.result.has_value());
  ASSERT_FALSE(actual.result.has_value());
  EXPECT_EQ(actual.result.error().face_piece_index.value, last_face_place);
  EXPECT_EQ(ToFailureWords(actual.result.error()), ToFailureWords(expected.result.error()));
  EXPECT_EQ(batched->outputs->arrays.step_try, 0U);
  EXPECT_TRUE(ComputeAreOutputsUntouched(*batched->outputs, batched->scene->test_grid.grid));
}

// ---- Sweeps per iteration ----

// The sweeps of a solve that makes `iteration_count` iterations and does not converge, and its loads.
struct SweepCount {
  std::uint32_t sweeps = 0;
  std::uint32_t loads = 0;
};

SweepCount SolveAndCountSweeps(bool is_top_closed, int iteration_count) {
  std::optional<Prepared> prepared = BuildColumn(kLoadedBlockCounts[0], is_top_closed);
  EXPECT_TRUE(prepared.has_value());
  if (!prepared.has_value()) {
    return {};
  }
  // A limit no cell reaches keeps the solve iterating until max_iterations.
  const SolveSettings settings = {.max_iterations = iteration_count, .max_volume_error_rate = 1e-300};
  const Solved solved = Solve(*prepared, settings, nullptr);
  EXPECT_FALSE(solved.result.has_value());
  if (!solved.result.has_value()) {
    EXPECT_EQ(solved.result.error().error, PressureError::kNotConverged);
  }
  EXPECT_EQ(solved.report.batch_loads, solved.report.sweep_count * prepared->batches().batch_count());
  return {.sweeps = solved.report.sweep_count, .loads = solved.report.batch_loads};
}

// One more iteration costs 3 sweeps when the equations hold no sealed blob (the step of the iteration before and the
// pass down in one sweep, the pass up, the product), and 4 with a sealed blob (the step in a sweep of its own). Every
// load is one batch of a sweep: batch_loads = sweeps * batch_count.
TEST(SolvePressureInBatches, SweepsPerIteration) {
  const SweepCount two = SolveAndCountSweeps(false, 2);
  const SweepCount three = SolveAndCountSweeps(false, 3);
  const SweepCount four = SolveAndCountSweeps(false, 4);
  EXPECT_EQ(three.sweeps - two.sweeps, 3U);
  EXPECT_EQ(four.sweeps - three.sweeps, 3U);
  const SweepCount sealed_two = SolveAndCountSweeps(true, 2);
  const SweepCount sealed_three = SolveAndCountSweeps(true, 3);
  const SweepCount sealed_four = SolveAndCountSweeps(true, 4);
  EXPECT_EQ(sealed_three.sweeps - sealed_two.sweeps, 4U);
  EXPECT_EQ(sealed_four.sweeps - sealed_three.sweeps, 4U);
}

// A solve that converges reads the loads it counts: the build of the ladder, the start, the iterations, the candidate
// and the check, and the last sweep that writes the outputs; every load of the report belongs to a sweep.
TEST(SolvePressureInBatches, ConvergedSolve_LoadsEveryBatchOnceInEachSweep) {
  std::optional<Prepared> prepared = BuildColumn(kLoadedBlockCounts[0], false);
  ASSERT_TRUE(prepared.has_value());
  const Solved solved = Solve(*prepared, SolveSettings{}, nullptr);
  ASSERT_TRUE(solved.result.has_value());
  const std::uint32_t batch_count = prepared->batches().batch_count();
  EXPECT_EQ(solved.report.batch_loads, solved.report.sweep_count * batch_count);
  EXPECT_GT(solved.report.sweep_count, kSweepsOfTheLadderBuild + 3U);
}

// The sweeps of a converged solve are counted exactly: the build of the ladder (5), the start (1), 3 for each
// iteration, the sweep that takes the step of the last iteration (1), the candidate velocity (1), the check (1) and the
// write of the outputs (1). The check's own sweep is the second from the last.
TEST(SolvePressureInBatches, ConvergedSolve_SweepsAreCountedExactly) {
  std::optional<Prepared> prepared = BuildColumn(kLoadedBlockCounts[0], false);
  ASSERT_TRUE(prepared.has_value());
  const Solved solved = Solve(*prepared, SolveSettings{}, nullptr);
  ASSERT_TRUE(solved.result.has_value());
  const auto iterations = static_cast<std::uint32_t>(solved.result->iteration_count);
  EXPECT_EQ(solved.result->restart_count, 0);
  EXPECT_EQ(solved.report.sweep_count, kSweepsOfTheLadderBuild + 1 + (3 * iterations) + 4);
}

// The first check of a run whose kept error is cut after iteration 1 comes after 11 sweeps: the ladder's 5, the start,
// the 3 of iteration 1, the sweep that takes its step and the candidate velocity. A flag set at the first load of the
// 12th sweep cancels the check there, before any batch of it is read, so the failed check's first sweep is where the
// counts say, and the batch loads of the run are exactly 11 sweeps.
TEST(SolvePressureInBatches, FirstCheckAfterIterationOne_IsTheTwelfthSweep) {
  std::optional<Prepared> prepared = BuildColumn(kLoadedBlockCounts[0], false);
  ASSERT_TRUE(prepared.has_value());
  const std::uint32_t batch_count = prepared->batches().batch_count();
  const std::size_t place_count = std::size_t{prepared->scene->test_grid.grid.counts().cell_blocks} * 64U;
  ScaleKeptErrorOnce scale = {.after_iteration = 1, .factor = 1e-9, .place_count = place_count};
  std::atomic<bool> cancel_requested{false};
  const CancelAtLoad cancel = {
      .cancel_requested = &cancel_requested,
      .load_number = (11 * batch_count) + 1,
  };
  ApplyOnIterationDone(ApplyScaleKeptErrorOnce, &scale);
  ApplyOnBatchLoad(&ApplyCancelAtLoad, const_cast<CancelAtLoad*>(&cancel));
  const Solved cancelled = Solve(*prepared, SolveSettings{}, &cancel_requested);
  ApplyOnBatchLoad(nullptr, nullptr);
  ApplyOnIterationDone(nullptr, nullptr);
  ASSERT_FALSE(cancelled.result.has_value());
  EXPECT_EQ(cancelled.result.error().error, PressureError::kCancelled);
  EXPECT_EQ(cancelled.report.batch_loads, 11 * batch_count);
  EXPECT_EQ(cancelled.report.sweep_count, 11U);
}

// The flag is read before every load of the check's sweep: set at its first load, the solve is cancelled there, with
// the loads of every sweep before it counted and none of the check, and the outputs keep their bytes. The check's sweep
// is the second from the last of a converged solve. Cleared, the same buffers solve.
TEST(SolvePressureInBatches, CancelAtTheFirstLoadOfTheChecksSweep_ReturnsCancelledOutputsUntouched) {
  std::optional<Prepared> counted = BuildColumn(kLoadedBlockCounts[0], false);
  ASSERT_TRUE(counted.has_value());
  const Solved whole = Solve(*counted, SolveSettings{}, nullptr);
  ASSERT_TRUE(whole.result.has_value());
  std::optional<Prepared> prepared = BuildColumn(kLoadedBlockCounts[0], false);
  ASSERT_TRUE(prepared.has_value());
  const std::uint32_t batch_count = prepared->batches().batch_count();
  const std::uint32_t sweeps_before_check = whole.report.sweep_count - 2;
  std::atomic<bool> cancel_requested{false};
  const CancelAtLoad cancel = {
      .cancel_requested = &cancel_requested,
      .load_number = (sweeps_before_check * batch_count) + 1,
  };
  ApplyOnBatchLoad(&ApplyCancelAtLoad, const_cast<CancelAtLoad*>(&cancel));
  const Solved cancelled = Solve(*prepared, SolveSettings{}, &cancel_requested);
  ApplyOnBatchLoad(nullptr, nullptr);
  ASSERT_FALSE(cancelled.result.has_value());
  EXPECT_EQ(cancelled.result.error().error, PressureError::kCancelled);
  EXPECT_EQ(cancelled.report.batch_loads, sweeps_before_check * batch_count);
  EXPECT_EQ(prepared->outputs->arrays.step_try, 0U);
  EXPECT_TRUE(ComputeAreOutputsUntouched(*prepared->outputs, prepared->scene->test_grid.grid));
  cancel_requested.store(false);
  const Solved solved = Solve(*prepared, SolveSettings{}, &cancel_requested);
  EXPECT_TRUE(solved.result.has_value());
}

// ---- Many small blobs: the rooms of the two layouts differ ----

// The distance to the liquid surface of the small-blob scene, in m: negative in the layers 0 and 1 of every group of 4
// layers of 1 m (the small blobs), positive in the layers 2 and 3. `context` is not read.
double ComputeDistanceToSmallBlobSurface(Vec3 position, const void* /*context*/) {
  return std::abs(std::fmod(position.z, 4.0) - 1.0) - 1.0;
}

// The distance to the solid of the small-blob scene, in m: negative in the layers 2 and 3 of every group of 4 layers of
// 1 m (the floors between the small blobs), zero on their faces, positive in the small blobs. `context` is not read.
double ComputeDistanceToSmallBlobFloor(Vec3 position, const void* /*context*/) {
  return std::abs(std::fmod(position.z, 4.0) - 3.0) - 1.0;
}

// The scene of 8 small blobs of liquid, each 4 x 4 x 2 cells of 1 m (32 cells) between two solid layers of 2 cells, in
// the grid of the two-cell fixtures (8 cell blocks in a line, max_cells 512). A small blob touches the edge of the grid
// on its four sides, so it is an open blob of 32 cells that passes one to one into rung 1 and ends there with a direct
// solve of 32 unknowns: a factor of 32 x 32 = 1024 doubles. The 8 blobs need 8192 doubles: they fit the default room of
// one piece (32 * 512 = 16384) and not the default room of the batched layout (4 * 512 = 2048, two factors).
std::optional<Prepared> BuildSmallBlobScene(std::uint32_t loaded_blocks, std::uint32_t direct_solve_values) {
  auto built_grid = BuildTallBoxGrid(RunOn::kCpu, 1.0, {.x = 4, .y = 4, .z = 32});
  EXPECT_TRUE(built_grid.has_value());
  if (!built_grid.has_value()) {
    return std::nullopt;
  }
  auto scene = BuildEquationSceneFromFunctions(
      std::move(*built_grid),
      {
          .distance_to_surface = ComputeDistanceToSmallBlobSurface,
          .distance_to_solid = ComputeDistanceToSmallBlobFloor,
      },
      {.max_loaded_blocks = loaded_blocks, .max_direct_solve_values = direct_solve_values}
  );
  EXPECT_TRUE(scene.has_value());
  if (!scene.has_value()) {
    return std::nullopt;
  }
  // Gravity acts on every Z face: the blobs press on the floors under them.
  const grid::StaggeredGrid& staggered_grid = (*scene)->test_grid.grid;
  const std::size_t face_place_count = std::size_t{staggered_grid.counts().cell_blocks} * grid::kFacePlacesPerBlock;
  for (std::size_t place = 0; place < face_place_count; ++place) {
    if (grid::ToAxis(grid::FacePlaceIndex{static_cast<std::uint32_t>(place)}) == Axis::kZ) {
      (*scene)->arrays.velocity_before_pressure.data()[place] = -kEquationGravity * kEquationStepDuration;
    }
  }
  return BuildPreparedScene(std::move(*scene));
}

// The small-blob scene solved in the layout of `loaded_blocks` (0: one piece), with the room `direct_solve_values` (0:
// the default room of the layout).
std::optional<SolvedScene> SolveSmallBlobScene(std::uint32_t loaded_blocks, std::uint32_t direct_solve_values) {
  std::optional<Prepared> prepared = BuildSmallBlobScene(loaded_blocks, direct_solve_values);
  EXPECT_TRUE(prepared.has_value());
  if (!prepared.has_value()) {
    return std::nullopt;
  }
  Solved solved = Solve(*prepared, SolveSettings{}, nullptr);
  EXPECT_TRUE(solved.result.has_value());
  if (!solved.result.has_value()) {
    return std::nullopt;
  }
  return ToSolvedScene(*prepared, *solved.result);
}

// The small blobs need 8 factors of 1024 doubles. The solve in one piece at its default room has all 8 direct solves;
// with the room of the batched layout it has 2 and the other 6 small blobs get Jacobi passes alone, so the two runs
// differ. The batched solves, at their default room, stay within the tolerance of design 6 of the one-piece run at its
// default room, and the three cuts give the same bytes.
TEST(SolvePressureInBatches, SmallBlobsBeyondTheBatchedRoom_WithinTolerance) {
  const std::optional<SolvedScene> one_piece = SolveSmallBlobScene(0, 0);
  const std::optional<SolvedScene> one_piece_small_room = SolveSmallBlobScene(0, kBatchedRoom);
  ASSERT_TRUE(one_piece.has_value());
  ASSERT_TRUE(one_piece_small_room.has_value());
  ASSERT_EQ(one_piece->pressure.size(), one_piece_small_room->pressure.size());
  std::size_t different_pressure_count = 0;
  for (std::size_t place = 0; place < one_piece->pressure.size(); ++place) {
    if (ToWord(one_piece->pressure[place]) != ToWord(one_piece_small_room->pressure[place])) {
      ++different_pressure_count;
    }
  }
  EXPECT_GT(different_pressure_count, 0U) << "the rooms of the two layouts must give different runs on this scene";
  std::optional<Prepared> prepared = BuildSmallBlobScene(0, 0);
  ASSERT_TRUE(prepared.has_value());
  CompareBatchedWithOnePiece(
      [](std::uint32_t loaded_blocks) {
        return SolveSmallBlobScene(loaded_blocks, 0);
      },
      CountBlocksInLargestLayer(prepared->scene->test_grid.grid),
      {
          .max_volume_error_rate = SolveSettings{}.max_volume_error_rate,
          .cell_width = 1.0,
          .face_density = kEquationDensity,
          .pressure_distance = 1.0,
          .step_duration = kEquationStepDuration,
      }
  );
}

// NOLINTEND(readability-function-cognitive-complexity, bugprone-unchecked-optional-access,
// bugprone-easily-swappable-parameters)

}  // namespace
}  // namespace fluidity::pressure
