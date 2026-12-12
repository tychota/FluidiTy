#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <utility>
#include <vector>

#include "fluidity/base/run_on.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_piece.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/pressure/air_pockets.h"
#include "fluidity/pressure/air_pockets_internal.h"
#include "fluidity/pressure/material_boundary.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/solve_batches.h"
#include "fluidity/pressure/testing/air_pockets_scenes.h"
#include "fluidity/pressure/testing/material_boundary_scenes.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

// FindAirPockets and FindMaterialBoundaries on buffers in the batched layout, loaded 3 and 5 times the blocks of the
// largest layer of the grid, against the same calls on buffers in one piece: the results are the same bytes.
//
// The air scene is the domain box of 0.8 x 0.8 x 1.6 m of cells of 0.05 m (4 x 4 x 8 cell blocks, 8 layers of 16): a
// bubble inside one layer, a bubble that crosses a cut of each load, a U of air whose two legs and bridge lie in
// several batches, and a column of air that reaches the open top (vented). A second step splits the bubble that
// crosses the cut, with the pockets of the first step as the history. The boundary scene is the oil drop of the drop
// box grid (24 x 24 x 32 cells of 0.0125 m, 6 x 6 x 8 blocks, 8 layers of 36), which lies in the block layers 2 to 5.

namespace fluidity::pressure {
namespace {

// clang-tidy: a test expands one branch for each EXPECT_ macro, so a loop of checks counts as complex; the scene
// builders hold optional pieces that each check guards with an ASSERT_ and a return.
// NOLINTBEGIN(readability-function-cognitive-complexity, bugprone-unchecked-optional-access,
// bugprone-easily-swappable-parameters)

constexpr grid::CellCoord kDomainCells = {.x = 16, .y = 16, .z = 32};  // 0.8 x 0.8 x 1.6 m.
constexpr std::uint32_t kLayerBlocks = 16;  // 4 x 4 cell blocks in each of the 8 layers.
constexpr std::uint32_t kPocketStorage = 8;
constexpr std::uint32_t kSentinelBlobId = 987654;  // A pocket of the storage that a call that fails must leave alone.
constexpr std::uint32_t kSentinelPocket = 0xABCDU;  // A pocket_of_cell value that a call that fails must leave alone.

// The bubble inside the first layer of cell blocks: z 1 and 2.
const CellBox kLowBubble = {.x_low = 2, .x_high = 5, .y_low = 2, .y_high = 5, .z_low = 1, .z_high = 2};
// The bubble over layers 2 to 5 (z 10 to 22): every cut of the batches between them crosses it.
const CellBox kTallBubble = {.x_low = 8, .x_high = 11, .y_low = 8, .y_high = 11, .z_low = 10, .z_high = 22};
// The two halves of the tall bubble of the second step, with liquid at z 15 to 17 between them.
const CellBox kLowerHalf = {.x_low = 8, .x_high = 11, .y_low = 8, .y_high = 11, .z_low = 10, .z_high = 14};
const CellBox kUpperHalf = {.x_low = 8, .x_high = 11, .y_low = 8, .y_high = 11, .z_low = 18, .z_high = 22};
// The column of air from z 12 up to the open top of the domain, one cell wide: vented.
const CellBox kColumn = {.x_low = 13, .x_high = 13, .y_low = 13, .y_high = 13, .z_low = 12, .z_high = 31};
// A U: two legs one cell wide, z 6 to 26, joined by a bridge at z 26. The smallest cell place of the pocket is at the
// foot of the leg of smaller x, so the label has to travel up that leg, over the bridge and down the other leg.
const CellBox kFirstLeg = {.x_low = 2, .x_high = 2, .y_low = 12, .y_high = 12, .z_low = 6, .z_high = 26};
const CellBox kSecondLeg = {.x_low = 6, .x_high = 6, .y_low = 12, .y_high = 12, .z_low = 6, .z_high = 26};
const CellBox kBridge = {.x_low = 2, .x_high = 6, .y_low = 12, .y_high = 12, .z_low = 26, .z_high = 26};

AirStepSpec BuildFirstStep() {
  AirStepSpec step;
  step.air_cells = {kLowBubble, kTallBubble, kColumn, kFirstLeg, kSecondLeg, kBridge};
  step.has_sky_on_top = true;
  return step;
}

AirStepSpec BuildSecondStep() {
  AirStepSpec step;
  step.air_cells = {kLowBubble, kLowerHalf, kUpperHalf, kColumn, kFirstLeg, kSecondLeg, kBridge};
  step.has_sky_on_top = true;
  return step;
}

std::vector<AirStepSpec> BuildSteps() {
  return {BuildFirstStep(), BuildSecondStep()};
}

BufferSizes BuildSizes(std::uint32_t block_count, std::uint32_t loaded_blocks) {
  return {
      .max_cells = block_count * 64,
      .max_face_pieces = block_count * 240,
      .max_corners = block_count * 125,
      .max_air_pockets = kPocketStorage,
      .max_free_solids = 1,
      .max_free_solid_pushes = 64,
      .size_level_count = 1,
      .max_loaded_blocks = loaded_blocks,
  };
}

// Gives `scene` buffers in the batched layout with a loaded piece of `loaded_blocks` blocks, cut for the scene's grid
// when `is_cut` is true. False when a builder failed (the test fails).
bool ApplyBatchedBuffers(AirScene& scene, std::uint32_t loaded_blocks, bool is_cut) {
  const std::uint32_t block_count = scene.test_grid.grid.counts().cell_blocks;
  std::expected<PressureBuffersHeld, PressureFailure> held =
      BuildHeldPressureBuffers(BuildSizes(block_count, loaded_blocks), RunOn::kCpu);
  EXPECT_TRUE(held.has_value());
  if (!held.has_value()) {
    return false;
  }
  // The buffers of the scene are pieces of the memory they were built in: they go before that memory does.
  scene.held.buffers.reset();
  scene.held.cpu_run_memory.reset();
  scene.held.run_memory.reset();
  scene.held = std::move(*held);
  if (is_cut) {
    SolveBatches* batches = FindMutableSolveBatches(*scene.held.buffers);
    const std::expected<void, PressureFailure> applied = ApplySolveBatches(scene.test_grid.grid, *batches);
    EXPECT_TRUE(applied.has_value());
    return applied.has_value();
  }
  return true;
}

// An air scene on the domain box. With `loaded_blocks` above 0 its buffers are in the batched layout with a loaded
// piece of that many blocks, and the batches are cut for the scene's grid when `is_cut` is true. Null when a builder
// failed (the test fails).
std::unique_ptr<AirScene> BuildPocketScene(std::uint32_t loaded_blocks, bool is_cut = true) {
  std::unique_ptr<AirScene> scene = BuildAirScene(kDomainCells, kPocketStorage);
  EXPECT_NE(scene, nullptr);
  if (scene == nullptr || loaded_blocks == 0) {
    return scene;
  }
  if (!ApplyBatchedBuffers(*scene, loaded_blocks, is_cut)) {
    return nullptr;
  }
  return scene;
}

// What one call of FindAirPockets gave, as words and numbers that compare by bits.
struct StepResult {
  bool has_value = false;
  std::vector<std::vector<std::uint64_t>> pockets;  // The field words of each pocket (ToFieldWords).
  std::vector<std::uint32_t> pocket_of_cell;
  std::vector<std::uint64_t> history_and_limit;  // vented, too_small, unmatched, next_blob_id, step_limit.
  std::vector<std::uint64_t> failure;  // The words of the failure: empty on success.

  bool operator==(const StepResult& other) const = default;
};

StepResult
ToStepResult(const std::expected<AirPockets, PressureFailure>& result, const AirScene& scene, const TryCopies& copies) {
  StepResult step_result;
  step_result.has_value = result.has_value();
  if (!result.has_value()) {
    step_result.failure = ToFieldWords(result.error());
    return step_result;
  }
  for (const AirPocket& pocket : result->pockets) {
    step_result.pockets.push_back(ToFieldWords(pocket));
  }
  const std::size_t cell_place_count =
      std::size_t{scene.test_grid.grid.counts().cell_blocks} * grid::kCellPlacesPerBlock;
  const std::expected<std::vector<std::uint32_t>, PressureFailure> cells =
      ReadPocketOfCells(copies.pocket_of_cell, cell_place_count);
  EXPECT_TRUE(cells.has_value());
  if (cells.has_value()) {
    step_result.pocket_of_cell = *cells;
  }
  step_result.history_and_limit = {
      std::bit_cast<std::uint64_t>(result->history.vented),
      std::bit_cast<std::uint64_t>(result->history.too_small),
      std::bit_cast<std::uint64_t>(result->history.unmatched),
      result->history.next_blob_id,
      std::bit_cast<std::uint64_t>(result->step_limit),
  };
  return step_result;
}

// Runs the steps on the scene, each after the one before as its history, and returns what each call gave. Stops after
// the first call that fails.
std::vector<StepResult> BuildStepResults(AirScene& scene, const std::vector<AirStepSpec>& steps) {
  std::vector<StepResult> results;
  std::optional<AirPockets> previous;
  for (std::size_t step = 0; step < steps.size(); ++step) {
    ApplyStep(scene, steps[step]);
    TryCopies& copies = ToCopiesOfStep(scene, step);
    const std::expected<AirPockets, PressureFailure> result =
        FindInScene(scene, copies, previous.has_value() ? &*previous : nullptr);
    results.push_back(ToStepResult(result, scene, copies));
    if (!result.has_value()) {
      break;
    }
    previous = *result;
  }
  return results;
}

// The batches that hold a cell of `box`, by their index.
std::set<std::uint32_t> FindBatchesOfBox(const AirScene& scene, const SolveBatches& batches, const CellBox& box) {
  std::set<std::uint32_t> found;
  for (int cell_z = box.z_low; cell_z <= box.z_high; ++cell_z) {
    for (int cell_y = box.y_low; cell_y <= box.y_high; ++cell_y) {
      for (int cell_x = box.x_low; cell_x <= box.x_high; ++cell_x) {
        const std::uint32_t block =
            ToCellPlace(scene, {.x = cell_x, .y = cell_y, .z = cell_z}) / grid::kCellPlacesPerBlock;
        for (std::uint32_t batch = 0; batch < batches.batch_count(); ++batch) {
          const grid::CellBlockRange range = batches.range(batch);
          if (block >= range.first_block && block - range.first_block < range.block_count) {
            found.insert(batch);
          }
        }
      }
    }
  }
  return found;
}

// Checks that the cut of the buffers' batches has more than one batch, keeps the low bubble in one, and crosses the
// tall bubble, the U and the column with at least one cut, which is what the scene is built for.
void CheckCutCrossesTheScene(const AirScene& scene) {
  const SolveBatches* batches = FindSolveBatches(*scene.held.buffers);
  ASSERT_NE(batches, nullptr);
  ASSERT_GE(batches->batch_count(), 2U);
  EXPECT_EQ(FindBatchesOfBox(scene, *batches, kLowBubble).size(), 1U);
  EXPECT_GE(FindBatchesOfBox(scene, *batches, kTallBubble).size(), 2U);
  EXPECT_GE(FindBatchesOfBox(scene, *batches, kFirstLeg).size(), 2U);
  EXPECT_GE(FindBatchesOfBox(scene, *batches, kSecondLeg).size(), 2U);
  EXPECT_GE(FindBatchesOfBox(scene, *batches, kColumn).size(), 2U);
}

TEST(FindAirPockets, InBatches_SameAsOnePiece) {
  const std::vector<AirStepSpec> steps = BuildSteps();
  const std::unique_ptr<AirScene> one_piece = BuildPocketScene(0);
  ASSERT_NE(one_piece, nullptr);
  ASSERT_EQ(CountBlocksInLargestLayer(one_piece->test_grid.grid), kLayerBlocks);
  const std::vector<StepResult> expected = BuildStepResults(*one_piece, steps);
  ASSERT_EQ(expected.size(), steps.size());
  ASSERT_TRUE(expected[0].has_value);
  ASSERT_TRUE(expected[1].has_value);
  // The first step: the low bubble, the tall bubble, the column and the U are four pockets; the second splits the tall
  // bubble, so it has five.
  EXPECT_EQ(expected[0].pockets.size(), 4U);
  EXPECT_EQ(expected[1].pockets.size(), 5U);

  for (const std::uint32_t load_count : {3U, 5U}) {
    const std::uint32_t loaded_blocks = load_count * kLayerBlocks;
    const std::unique_ptr<AirScene> batched = BuildPocketScene(loaded_blocks);
    ASSERT_NE(batched, nullptr) << "load " << load_count;
    CheckCutCrossesTheScene(*batched);
    ResetSolveCopyReport(*batched->held.buffers);

    const std::vector<StepResult> actual = BuildStepResults(*batched, steps);

    ASSERT_EQ(actual.size(), steps.size()) << "load " << load_count;
    for (std::size_t step = 0; step < steps.size(); ++step) {
      EXPECT_EQ(actual[step], expected[step]) << "load " << load_count << ", step " << step;
    }
    // The batched path ran: three sweeps of every batch for each of the two calls.
    const SolveCopyReport* report = ReadSolveCopyReport(*batched->held.buffers);
    ASSERT_NE(report, nullptr);
    const std::uint32_t batch_count = FindSolveBatches(*batched->held.buffers)->batch_count();
    EXPECT_EQ(report->sweep_count, 3U * steps.size()) << "load " << load_count;
    EXPECT_EQ(report->batch_loads, 3U * steps.size() * batch_count) << "load " << load_count;
  }
}

// The labels that the buffers hold after ApplyAirLabelsInBatches: one for each cell place.
std::vector<std::uint32_t> ReadBatchedLabels(AirScene& scene, std::size_t cell_place_count) {
  const PressureArrays& arrays = ToPressureArrays(*scene.held.buffers);
  std::vector<std::uint32_t> labels(cell_place_count);
  for (std::size_t cell = 0; cell < cell_place_count; ++cell) {
    labels[cell] = arrays.blob_labels.data()[cell];
  }
  return labels;
}

TEST(FindAirPockets, InBatchesWithoutTheJoins_GivesOtherLabelsOnTheBubbleAcrossACut) {
  const std::vector<AirStepSpec> steps = {BuildFirstStep()};
  const std::unique_ptr<AirScene> one_piece = BuildPocketScene(0);
  ASSERT_NE(one_piece, nullptr);
  const std::vector<StepResult> expected = BuildStepResults(*one_piece, steps);
  ASSERT_EQ(expected.size(), 1U);
  ASSERT_TRUE(expected[0].has_value);
  const std::size_t cell_place_count =
      std::size_t{one_piece->test_grid.grid.counts().cell_blocks} * grid::kCellPlacesPerBlock;
  // The label of a cell in one piece is the smallest cell place of its pocket, which is the first cell of the pocket.
  std::vector<std::uint32_t> expected_labels(cell_place_count, kNoAirPocket);
  for (std::size_t cell = 0; cell < cell_place_count; ++cell) {
    const std::uint32_t pocket = expected[0].pocket_of_cell[cell];
    if (pocket != kNoAirPocket) {
      expected_labels[cell] = static_cast<std::uint32_t>(expected[0].pockets[pocket][1]);
    }
  }

  for (const std::uint32_t load_count : {3U, 5U}) {
    const std::uint32_t loaded_blocks = load_count * kLayerBlocks;
    std::unique_ptr<AirScene> batched = BuildPocketScene(loaded_blocks);
    ASSERT_NE(batched, nullptr) << "load " << load_count;
    CheckCutCrossesTheScene(*batched);
    ApplyStep(*batched, steps[0]);
    TryCopies& copies = ToCopiesOfStep(*batched, 0);

    const std::expected<void, PressureFailure> joined = ApplyAirLabelsInBatches(
        BuildInputs(*batched, nullptr),
        BuildOutputs(copies),
        *batched->held.buffers,
        BatchLabelJoins::kJoined
    );
    ASSERT_TRUE(joined.has_value()) << "load " << load_count;
    EXPECT_EQ(ReadBatchedLabels(*batched, cell_place_count), expected_labels) << "load " << load_count;

    const std::expected<void, PressureFailure> skipped = ApplyAirLabelsInBatches(
        BuildInputs(*batched, nullptr),
        BuildOutputs(copies),
        *batched->held.buffers,
        BatchLabelJoins::kSkipped
    );
    ASSERT_TRUE(skipped.has_value()) << "load " << load_count;
    const std::vector<std::uint32_t> without_joins = ReadBatchedLabels(*batched, cell_place_count);
    EXPECT_NE(without_joins, expected_labels) << "load " << load_count;
    // The cells of the bubble that crosses a cut are where the labels differ: some cell of it keeps the label of its
    // own batch, which is not the smallest place of the pocket.
    std::size_t different_in_tall_bubble = 0;
    for (int cell_z = kTallBubble.z_low; cell_z <= kTallBubble.z_high; ++cell_z) {
      for (int cell_y = kTallBubble.y_low; cell_y <= kTallBubble.y_high; ++cell_y) {
        for (int cell_x = kTallBubble.x_low; cell_x <= kTallBubble.x_high; ++cell_x) {
          const std::uint32_t cell = ToCellPlace(*batched, {.x = cell_x, .y = cell_y, .z = cell_z});
          if (without_joins[cell] != expected_labels[cell]) {
            ++different_in_tall_bubble;
          }
        }
      }
    }
    EXPECT_GT(different_in_tall_bubble, 0U) << "load " << load_count;
    // The bubble inside one batch keeps its labels: the joins are only for pockets that cross a border.
    for (int cell_z = kLowBubble.z_low; cell_z <= kLowBubble.z_high; ++cell_z) {
      for (int cell_y = kLowBubble.y_low; cell_y <= kLowBubble.y_high; ++cell_y) {
        for (int cell_x = kLowBubble.x_low; cell_x <= kLowBubble.x_high; ++cell_x) {
          const std::uint32_t cell = ToCellPlace(*batched, {.x = cell_x, .y = cell_y, .z = cell_z});
          EXPECT_EQ(without_joins[cell], expected_labels[cell]) << "load " << load_count;
        }
      }
    }
  }
}

// ---- A grid of two size levels ----

// A grid of two size levels: big cells of 0.1 m in 8 x 8 x 16, and the big cells whose centre lies in the box below
// split into small cells of 0.05 m. The domain is 0.8 x 0.8 x 1.6 m.
std::unique_ptr<AirScene> BuildMixedScene() {
  const contact::DomainBox split_box = {
      .low_corner = {.x = 0.1, .y = 0.1, .z = 0.3},
      .high_corner = {.x = 0.5, .y = 0.5, .z = 1.1},
  };
  auto built_grid =
      BuildTwoLevelGrid(RunOn::kCpu, {.x = 0.0, .y = 0.0, .z = 0.0}, 0.05, {.x = 8, .y = 8, .z = 16}, split_box);
  EXPECT_TRUE(built_grid.has_value());
  if (!built_grid.has_value()) {
    return nullptr;
  }
  std::unique_ptr<AirScene> scene =
      BuildAirSceneOnGrid(std::move(*built_grid), {.x = 8, .y = 8, .z = 16}, kPocketStorage);
  EXPECT_NE(scene, nullptr);
  return scene;
}

// Writes the geometry of the mixed scene: every active cell holds air, except the cells whose centre has x in
// [0.3, 0.4) m, a wall that holds liquid from the floor to the top and splits the air into two pockets. A face
// piece between two cells is open to air when both hold air. Every cell gets the same volume and every face piece the
// same area (m^3 and m^2), whatever its size level: the numbers are not physical on the small cells. That is harmless
// here, since the labels read only which cells hold air and which face pieces join two of them, and the batched and
// one-piece runs read the same numbers, so their bytes compare equal.
void WriteAirWithAWall(AirScene& scene) {
  const grid::GridTables tables = scene.test_grid.grid.tables(RunOn::kCpu);
  auto& cells = scene.snapshot_arrays.stored->cells;
  auto& face_pieces = scene.snapshot_arrays.stored->face_pieces;
  const std::uint32_t cell_place_count = tables.block_count * static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
  std::vector<std::uint8_t> holds_air(cell_place_count, 0);
  for (std::uint32_t place = 0; place < cell_place_count; ++place) {
    if (tables.cell_states[place] != grid::CellState::kActive) {
      cells.data()[place] = CellGeometry{.content = CellContent::kSolid};
      continue;
    }
    const double center_x = grid::ComputeCellCenter(tables, {.value = place}).x;
    const bool is_wall = center_x >= 0.3 && center_x < 0.4;
    if (is_wall) {
      cells.data()[place] = {
          .filled_volume = kAirCellVolume,
          .open_volume = kAirCellVolume,
          .content = CellContent::kLiquid,
      };
    } else {
      holds_air[place] = 1;
      cells.data()[place] = {
          .air_volume = kAirCellVolume,
          .open_volume = kAirCellVolume,
          .content = CellContent::kAir,
      };
    }
  }
  const std::uint32_t face_place_count = tables.block_count * static_cast<std::uint32_t>(grid::kFacePlacesPerBlock);
  for (std::uint32_t place = 0; place < face_place_count; ++place) {
    face_pieces.data()[place] = FacePieceGeometry{};
    if (tables.face_piece_kinds[place] != grid::FacePieceKind::kBetweenCells) {
      continue;
    }
    const std::uint32_t cell_low = grid::FindCellLow(tables, {.value = place}).value;
    const std::uint32_t cell_high = grid::FindCellHigh(tables, {.value = place}).value;
    const bool is_air_on_both_sides = cell_low != grid::kNoIndex && cell_high != grid::kNoIndex
        && holds_air[cell_low] != 0 && holds_air[cell_high] != 0;
    const double area = kAirCellWidth * kAirCellWidth;
    face_pieces.data()[place] = {.open_area = area, .air_open_area = is_air_on_both_sides ? area : 0.0};
  }
  scene.snapshot_arrays.stored->arrays_step_try = kAirStepTry;
}

// The number of kBetweenCells face pieces, over every batch of the buffers, that are kept in a border block of the
// loaded piece, join two air cells (air_open_area above 0) and have cells in blocks of different size levels: the
// border face pieces of a grid of mixed size levels, whose cells the labels of a piece read through a bigger block.
// Loads every batch.
std::uint32_t FindCountOfMixedBorderFacePieces(SolveBatches& batches, const AirScene& scene) {
  const auto& whole_face_pieces = scene.snapshot_arrays.stored->face_pieces;
  std::uint32_t count = 0;
  for (std::uint32_t batch = 0; batch < batches.batch_count(); ++batch) {
    const std::expected<void, PressureFailure> loaded = LoadSolveBatch(nullptr, batch, batches);
    EXPECT_TRUE(loaded.has_value());
    if (!loaded.has_value()) {
      return count;
    }
    const grid::GridPiece& piece = batches.loaded_piece();
    const grid::GridTables tables = piece.grid().tables(RunOn::kCpu);
    const grid::CellBlockRange range = piece.range();
    const std::uint32_t face_place_count = tables.block_count * static_cast<std::uint32_t>(grid::kFacePlacesPerBlock);
    for (std::uint32_t face_place = 0; face_place < face_place_count; ++face_place) {
      const std::uint32_t block = face_place / static_cast<std::uint32_t>(grid::kFacePlacesPerBlock);
      const bool is_in_range = block >= range.first_block && block - range.first_block < range.block_count;
      if (is_in_range || tables.face_piece_kinds[face_place] != grid::FacePieceKind::kBetweenCells) {
        continue;
      }
      const grid::CellPlaceIndex cell_low = grid::FindCellLow(tables, {.value = face_place});
      const grid::CellPlaceIndex cell_high = grid::FindCellHigh(tables, {.value = face_place});
      if (cell_low.value == grid::kNoIndex || cell_high.value == grid::kNoIndex) {
        continue;
      }
      const grid::SizeLevel level_low = grid::ToSizeLevel(tables, grid::ToCellBlockIndex(cell_low));
      const grid::SizeLevel level_high = grid::ToSizeLevel(tables, grid::ToCellBlockIndex(cell_high));
      const std::uint32_t whole_face_place =
          (piece.block_in_whole_grid()[block].value * static_cast<std::uint32_t>(grid::kFacePlacesPerBlock))
          + (face_place % static_cast<std::uint32_t>(grid::kFacePlacesPerBlock));
      const bool is_air_join = whole_face_pieces.data()[whole_face_place].air_open_area > 0.0;
      if (level_low != level_high && is_air_join) {
        ++count;
      }
    }
  }
  return count;
}

TEST(FindAirPockets, InBatchesOnTwoSizeLevels_SameAsOnePiece) {
  const std::unique_ptr<AirScene> one_piece = BuildMixedScene();
  ASSERT_NE(one_piece, nullptr);
  WriteAirWithAWall(*one_piece);
  const std::size_t cell_place_count =
      std::size_t{one_piece->test_grid.grid.counts().cell_blocks} * grid::kCellPlacesPerBlock;
  const std::expected<AirPockets, PressureFailure> found = FindInScene(*one_piece, one_piece->first_copies);
  ASSERT_TRUE(found.has_value());
  ASSERT_EQ(found->pockets.size(), 2U);
  const StepResult expected = ToStepResult(found, *one_piece, one_piece->first_copies);
  // The label of a cell is the first cell of its pocket.
  std::vector<std::uint32_t> expected_labels(cell_place_count, kNoAirPocket);
  for (std::size_t cell = 0; cell < cell_place_count; ++cell) {
    const std::uint32_t pocket = expected.pocket_of_cell[cell];
    if (pocket != kNoAirPocket) {
      expected_labels[cell] = static_cast<std::uint32_t>(expected.pockets[pocket][1]);
    }
  }
  const std::uint32_t layer_blocks = CountBlocksInLargestLayer(one_piece->test_grid.grid);
  ASSERT_GE(one_piece->test_grid.grid.counts().cell_blocks, 4 * layer_blocks);
  for (const std::uint32_t load_count : {3U, 4U}) {
    std::unique_ptr<AirScene> batched = BuildMixedScene();
    ASSERT_NE(batched, nullptr) << "load " << load_count;
    WriteAirWithAWall(*batched);
    ASSERT_TRUE(ApplyBatchedBuffers(*batched, load_count * layer_blocks, true)) << "load " << load_count;
    SolveBatches* batches = FindMutableSolveBatches(*batched->held.buffers);
    ASSERT_GE(batches->batch_count(), 2U) << "load " << load_count;
    // The count shows that the cut has border face pieces between a big and a small cell that join two air cells; the
    // piece answers them as the whole grid does, which grid_piece.h promises for every kBetweenCells face piece.
    EXPECT_GT(FindCountOfMixedBorderFacePieces(*batches, *batched), 0U)
        << "load " << load_count << ", layer " << layer_blocks;
    TryCopies& copies = batched->first_copies;

    const std::expected<void, PressureFailure> labelled = ApplyAirLabelsInBatches(
        BuildInputs(*batched, nullptr),
        BuildOutputs(copies),
        *batched->held.buffers,
        BatchLabelJoins::kJoined
    );

    ASSERT_TRUE(labelled.has_value()) << "load " << load_count;
    EXPECT_EQ(ReadBatchedLabels(*batched, cell_place_count), expected_labels) << "load " << load_count;
    const std::expected<AirPockets, PressureFailure> result = FindInScene(*batched, copies);
    ASSERT_TRUE(result.has_value()) << "load " << load_count;
    EXPECT_EQ(ToStepResult(result, *batched, copies), expected) << "load " << load_count;
  }
}

// The first step with the volume of a cell of the tall bubble not a number, so that the volume of its pocket is not
// finite (kNotFinite at the first cell of the pocket): the call fails after the labels and the numbering, at the last
// stages where it can.
AirStepSpec BuildStepWithNotFiniteVolume() {
  AirStepSpec step = BuildFirstStep();
  step.not_finite_volume_cells = {{.x = 9, .y = 9, .z = 19}};
  return step;
}

TEST(FindAirPockets, InBatches_FailureIsTheOnePieceFailure) {
  const AirStepSpec step = BuildStepWithNotFiniteVolume();
  const std::unique_ptr<AirScene> one_piece = BuildPocketScene(0);
  ASSERT_NE(one_piece, nullptr);
  const std::vector<StepResult> expected = BuildStepResults(*one_piece, {step});
  ASSERT_EQ(expected.size(), 1U);
  ASSERT_FALSE(expected[0].has_value);
  ASSERT_FALSE(expected[0].failure.empty());

  for (const std::uint32_t load_count : {3U, 5U}) {
    std::unique_ptr<AirScene> batched = BuildPocketScene(load_count * kLayerBlocks);
    ASSERT_NE(batched, nullptr) << "load " << load_count;

    const std::vector<StepResult> actual = BuildStepResults(*batched, {step});

    ASSERT_EQ(actual.size(), 1U) << "load " << load_count;
    EXPECT_FALSE(actual[0].has_value) << "load " << load_count;
    EXPECT_EQ(actual[0].failure, expected[0].failure) << "load " << load_count;
  }
}

TEST(FindAirPockets, InBatches_FailureKeepsTheOutputs) {
  const AirStepSpec step = BuildStepWithNotFiniteVolume();

  for (const std::uint32_t load_count : {3U, 5U}) {
    std::unique_ptr<AirScene> batched = BuildPocketScene(load_count * kLayerBlocks);
    ASSERT_NE(batched, nullptr) << "load " << load_count;
    ApplyStep(*batched, step);
    TryCopies& copies = ToCopiesOfStep(*batched, 0);
    const std::size_t cell_place_count =
        std::size_t{batched->test_grid.grid.counts().cell_blocks} * grid::kCellPlacesPerBlock;
    for (std::size_t cell = 0; cell < cell_place_count; ++cell) {
      copies.pocket_of_cell.data()[cell] = kSentinelPocket;
    }
    for (AirPocket& pocket : copies.pocket_storage) {
      pocket.blob_id = kSentinelBlobId;
    }

    const std::expected<AirPockets, PressureFailure> result = FindInScene(*batched, copies);

    ASSERT_FALSE(result.has_value()) << "load " << load_count;
    for (std::size_t cell = 0; cell < cell_place_count; ++cell) {
      ASSERT_EQ(copies.pocket_of_cell.data()[cell], kSentinelPocket) << "load " << load_count << ", cell " << cell;
    }
    for (const AirPocket& pocket : copies.pocket_storage) {
      EXPECT_EQ(pocket.blob_id, kSentinelBlobId) << "load " << load_count;
    }
  }
}

TEST(FindAirPockets, InBatches_BatchesNeverCutAreWrongStageOrder) {
  std::unique_ptr<AirScene> batched = BuildPocketScene(3 * kLayerBlocks, false);
  ASSERT_NE(batched, nullptr);
  ApplyStep(*batched, BuildFirstStep());

  const std::expected<AirPockets, PressureFailure> result = FindInScene(*batched, batched->first_copies);

  ASSERT_FALSE(result.has_value());
  EXPECT_EQ(result.error().error, PressureError::kWrongStageOrder);
}

// A grid of one cell with the grid version 2, for batches that were cut for another version than the scene's.
std::optional<grid::TestGrid> BuildOneCellGridOfVersionTwo() {
  const grid::GridFrame frame = {.origin = {}, .biggest_cell_width = 0.05, .size_level_count = 1};
  const std::array<grid::CellId, 1> cells = {grid::ToCellId(grid::SizeLevel{0}, {.x = 0, .y = 0, .z = 0})};
  std::expected<grid::TestGrid, grid::GridFailure> built =
      grid::BuildTestGrid({.frame = frame, .active_cells = cells, .version = {2}});
  EXPECT_TRUE(built.has_value());
  if (!built.has_value()) {
    return std::nullopt;
  }
  return std::move(*built);
}

TEST(FindAirPockets, InBatches_BatchesOfAnotherGridVersionAreWrongGridVersion) {
  std::unique_ptr<AirScene> batched = BuildPocketScene(3 * kLayerBlocks);
  ASSERT_NE(batched, nullptr);
  std::optional<grid::TestGrid> other_version = BuildOneCellGridOfVersionTwo();
  ASSERT_TRUE(other_version.has_value());
  SolveBatches* batches = FindMutableSolveBatches(*batched->held.buffers);
  ASSERT_TRUE(ApplySolveBatches(other_version->grid, *batches).has_value());
  ASSERT_EQ(batches->bound_grid_version().value, 2U);
  ApplyStep(*batched, BuildFirstStep());

  const std::expected<AirPockets, PressureFailure> result = FindInScene(*batched, batched->first_copies);

  ASSERT_FALSE(result.has_value());
  EXPECT_EQ(result.error().error, PressureError::kWrongGridVersion);
}

// ---- FindMaterialBoundaries ----

constexpr double kDropSurfaceTension = 0.05;  // N/m.

std::unique_ptr<BoundaryScene> BuildDrop() {
  std::expected<grid::TestGrid, grid::GridFailure> test_grid = BuildDropBoxGrid(RunOn::kCpu);
  EXPECT_TRUE(test_grid.has_value());
  if (!test_grid.has_value()) {
    return nullptr;
  }
  return BuildDropScene(std::move(*test_grid));
}

// The buffers of the drop scene's grid in the batched layout with a loaded piece of `loaded_blocks` blocks, cut for the
// grid when `is_cut` is true. They hold no geometry: the geometry the call reads is the scene's own.
std::optional<PressureBuffersHeld>
BuildBatchedBuffers(const grid::StaggeredGrid& staggered_grid, std::uint32_t loaded_blocks, bool is_cut) {
  const std::uint32_t block_count = staggered_grid.counts().cell_blocks;
  std::expected<PressureBuffersHeld, PressureFailure> held =
      BuildHeldPressureBuffers(BuildSizes(block_count, loaded_blocks), RunOn::kCpu);
  EXPECT_TRUE(held.has_value());
  if (!held.has_value()) {
    return std::nullopt;
  }
  if (is_cut) {
    SolveBatches* batches = FindMutableSolveBatches(*held->buffers);
    EXPECT_TRUE(ApplySolveBatches(staggered_grid, *batches).has_value());
  }
  return std::move(*held);
}

std::vector<std::vector<std::uint64_t>> ToWordsOfBoundaries(std::span<const MaterialBoundary> boundaries) {
  std::vector<std::vector<std::uint64_t>> words;
  for (const MaterialBoundary& boundary : boundaries) {
    words.push_back(ToFieldWords(boundary));
  }
  return words;
}

// The batches that hold the block of a face place, by their index.
std::uint32_t FindBatchOfFacePlace(const SolveBatches& batches, std::uint32_t face_place) {
  const std::uint32_t block = face_place / static_cast<std::uint32_t>(grid::kFacePlacesPerBlock);
  for (std::uint32_t batch = 0; batch < batches.batch_count(); ++batch) {
    const grid::CellBlockRange range = batches.range(batch);
    if (block >= range.first_block && block - range.first_block < range.block_count) {
      return batch;
    }
  }
  return batches.batch_count();
}

TEST(FindMaterialBoundaries, InBatches_SameEntries) {
  const std::unique_ptr<BoundaryScene> scene = BuildDrop();
  ASSERT_NE(scene, nullptr);
  const grid::StaggeredGrid& staggered_grid = scene->grid();
  ASSERT_EQ(staggered_grid.counts().cell_blocks, 288U);
  const std::uint32_t layer_blocks = CountBlocksInLargestLayer(staggered_grid);
  ASSERT_EQ(layer_blocks, 36U);
  const std::expected<std::span<const MaterialBoundary>, PressureFailure> one_piece =
      FindMaterialBoundaries(scene->inputs(kDropSurfaceTension), *scene->held.buffers);
  ASSERT_TRUE(one_piece.has_value());
  ASSERT_FALSE(one_piece->empty());
  const std::vector<std::vector<std::uint64_t>> expected = ToWordsOfBoundaries(*one_piece);

  for (const std::uint32_t load_count : {3U, 5U}) {
    std::optional<PressureBuffersHeld> held = BuildBatchedBuffers(staggered_grid, load_count * layer_blocks, true);
    ASSERT_TRUE(held.has_value()) << "load " << load_count;
    const SolveBatches* batches = FindSolveBatches(*held->buffers);
    ASSERT_NE(batches, nullptr);
    ASSERT_GE(batches->batch_count(), 2U) << "load " << load_count;

    const std::expected<std::span<const MaterialBoundary>, PressureFailure> batched =
        FindMaterialBoundaries(scene->inputs(kDropSurfaceTension), *held->buffers);

    ASSERT_TRUE(batched.has_value()) << "load " << load_count;
    EXPECT_EQ(batched->size(), one_piece->size()) << "load " << load_count;
    EXPECT_EQ(ToWordsOfBoundaries(*batched), expected) << "load " << load_count;
    // The crossed pieces of the drop lie in the batches on both sides of a cut, so the list is written by several
    // batches; each piece is in the list once, in ascending face place.
    std::set<std::uint32_t> writing_batches;
    for (std::size_t entry = 0; entry < batched->size(); ++entry) {
      writing_batches.insert(FindBatchOfFacePlace(*batches, (*batched)[entry].face_piece_index.value));
      if (entry > 0) {
        EXPECT_LT((*batched)[entry - 1].face_piece_index.value, (*batched)[entry].face_piece_index.value)
            << "load " << load_count << ", entry " << entry;
      }
    }
    EXPECT_GE(writing_batches.size(), 2U) << "load " << load_count;
    // The oil cells of the crossed pieces (the cells whose centre is inside the drop) lie in the block layers 2 to 5 of
    // the 8 layers, and the entries come from several batches (above), so a cut of each load crosses the drop.
    std::int32_t lowest_layer = 8;
    std::int32_t highest_layer = -1;
    const grid::GridTables tables = staggered_grid.tables(RunOn::kCpu);
    for (const MaterialBoundary& boundary : *batched) {
      for (const grid::CellPlaceIndex cell : {
               grid::FindCellLow(tables, boundary.face_piece_index),
               grid::FindCellHigh(tables, boundary.face_piece_index),
           }) {
        if (!(ComputeRadiusAbout(kDrop, grid::ComputeCellCenter(tables, cell)) < kDrop.radius)) {
          continue;
        }
        const grid::CellBlockIndex block = grid::ToCellBlockIndex(cell);
        const std::int32_t layer = grid::ToCellCoord(grid::CellId{.value = tables.block_ids[block.value].value}).z;
        lowest_layer = std::min(lowest_layer, layer);
        highest_layer = std::max(highest_layer, layer);
      }
    }
    EXPECT_EQ(lowest_layer, 2) << "load " << load_count;
    EXPECT_EQ(highest_layer, 5) << "load " << load_count;
  }
}

TEST(FindMaterialBoundaries, InBatches_AFailureIsTheOnePieceFailure) {
  // The low material's centre distance is not a number at the cells whose place is 5 modulo 211, in every batch.
  std::unique_ptr<BoundaryScene> scene;
  for (const BoundaryCase& boundary_case : BuildFailingBoundaryCases()) {
    if (boundary_case.name == "DropBoxNotFiniteCentres") {
      std::expected<std::unique_ptr<BoundaryScene>, PressureFailure> built =
          BuildBoundaryScene(RunOn::kCpu, boundary_case);
      ASSERT_TRUE(built.has_value());
      scene = std::move(*built);
    }
  }
  ASSERT_NE(scene, nullptr);
  const grid::StaggeredGrid& staggered_grid = scene->grid();
  const std::uint32_t layer_blocks = CountBlocksInLargestLayer(staggered_grid);
  const std::expected<std::span<const MaterialBoundary>, PressureFailure> one_piece =
      FindMaterialBoundaries(scene->inputs(kBoundarySurfaceTension), *scene->held.buffers);
  ASSERT_FALSE(one_piece.has_value());

  for (const std::uint32_t load_count : {3U, 5U}) {
    std::optional<PressureBuffersHeld> held = BuildBatchedBuffers(staggered_grid, load_count * layer_blocks, true);
    ASSERT_TRUE(held.has_value()) << "load " << load_count;

    const std::expected<std::span<const MaterialBoundary>, PressureFailure> batched =
        FindMaterialBoundaries(scene->inputs(kBoundarySurfaceTension), *held->buffers);

    ASSERT_FALSE(batched.has_value()) << "load " << load_count;
    EXPECT_EQ(ToFieldWords(batched.error()), ToFieldWords(one_piece.error())) << "load " << load_count;
  }
}

TEST(FindMaterialBoundaries, InBatches_BatchesNeverCutAreWrongStageOrder) {
  const std::unique_ptr<BoundaryScene> scene = BuildDrop();
  ASSERT_NE(scene, nullptr);
  std::optional<PressureBuffersHeld> held = BuildBatchedBuffers(scene->grid(), 3 * 36, false);
  ASSERT_TRUE(held.has_value());

  const std::expected<std::span<const MaterialBoundary>, PressureFailure> result =
      FindMaterialBoundaries(scene->inputs(kDropSurfaceTension), *held->buffers);

  ASSERT_FALSE(result.has_value());
  EXPECT_EQ(result.error().error, PressureError::kWrongStageOrder);
}

TEST(FindMaterialBoundaries, InBatches_BatchesOfAnotherGridVersionAreWrongGridVersion) {
  const std::unique_ptr<BoundaryScene> scene = BuildDrop();
  ASSERT_NE(scene, nullptr);
  std::optional<PressureBuffersHeld> held = BuildBatchedBuffers(scene->grid(), 3 * 36, false);
  ASSERT_TRUE(held.has_value());
  std::optional<grid::TestGrid> other_version = BuildOneCellGridOfVersionTwo();
  ASSERT_TRUE(other_version.has_value());
  ASSERT_TRUE(ApplySolveBatches(other_version->grid, *FindMutableSolveBatches(*held->buffers)).has_value());

  const std::expected<std::span<const MaterialBoundary>, PressureFailure> result =
      FindMaterialBoundaries(scene->inputs(kDropSurfaceTension), *held->buffers);

  ASSERT_FALSE(result.has_value());
  EXPECT_EQ(result.error().error, PressureError::kWrongGridVersion);
}

TEST(FindMaterialBoundaries, InBatches_ARangeThatIsNotTheWholeGridIsBadInput) {
  const std::unique_ptr<BoundaryScene> scene = BuildDrop();
  ASSERT_NE(scene, nullptr);
  std::optional<PressureBuffersHeld> held = BuildBatchedBuffers(scene->grid(), 3 * 36, true);
  ASSERT_TRUE(held.has_value());
  MaterialBoundaryInputs inputs = scene->inputs(kDropSurfaceTension);
  ASSERT_GE(inputs.blocks.block_count, 2U);
  inputs.blocks.block_count -= 1;

  const std::expected<std::span<const MaterialBoundary>, PressureFailure> result =
      FindMaterialBoundaries(inputs, *held->buffers);

  ASSERT_FALSE(result.has_value());
  EXPECT_EQ(result.error().error, PressureError::kBadInput);
}

TEST(FindMaterialBoundaries, InBatches_LeavesTheCopyReportUnchanged) {
  const std::unique_ptr<BoundaryScene> scene = BuildDrop();
  ASSERT_NE(scene, nullptr);
  std::optional<PressureBuffersHeld> held = BuildBatchedBuffers(scene->grid(), 3 * 36, true);
  ASSERT_TRUE(held.has_value());
  ResetSolveCopyReport(*held->buffers);
  const SolveCopyReport before = *ReadSolveCopyReport(*held->buffers);  // A copy of the report.

  const std::expected<std::span<const MaterialBoundary>, PressureFailure> result =
      FindMaterialBoundaries(scene->inputs(kDropSurfaceTension), *held->buffers);

  ASSERT_TRUE(result.has_value());
  const SolveCopyReport after = *ReadSolveCopyReport(*held->buffers);
  EXPECT_EQ(after.batch_loads, before.batch_loads);
  EXPECT_EQ(after.sweep_count, before.sweep_count);
  EXPECT_EQ(after.bytes_to_processor, before.bytes_to_processor);
  EXPECT_EQ(after.bytes_from_processor, before.bytes_from_processor);
  EXPECT_EQ(after.bytes_within_processor, before.bytes_within_processor);
  EXPECT_EQ(after.copy_elapsed_seconds, before.copy_elapsed_seconds);
}

// NOLINTEND(readability-function-cognitive-complexity, bugprone-unchecked-optional-access,
// bugprone-easily-swappable-parameters)

}  // namespace
}  // namespace fluidity::pressure
