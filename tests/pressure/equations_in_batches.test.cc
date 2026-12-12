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
#include <string>
#include <utility>
#include <vector>

#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/pressure/cell_equation_math.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/solve_batches.h"
#include "fluidity/pressure/solve_batches_internal.h"
#include "fluidity/pressure/testing/air_pockets_scenes.h"
#include "fluidity/pressure/testing/held_values.h"
#include "fluidity/pressure/testing/pressure_scenes.h"
#include "fluidity/pressure/testing/volume_correction_scenes.h"

// BuildPressureEquations and ComputeVolumeCorrectionRate on buffers in the batched layout, against the same calls on
// buffers in one piece: the results are the same bytes.
//
// The equation scene is the mixed-size scene of BuildMixedSizeScene on a column of 4 x 4 x 32 big cells of 0.1 m with
// the height offset 1 (14 cell blocks in layers of 2: the small cells of the split box lie in the middle of the
// column), with the 28 blocking-material faces of BuildBlockingMaterialFacesForTest and the 3 pushes of its free solid.
// One cell block layer is 2 blocks, so a loaded piece of 3 times a layer is 6 blocks, which cannot hold one big block
// and its 6 border blocks at kTouchingCells: the pieces here are 7 and 10 blocks. The volume correction scene is
// the sealed column of 8 cell blocks, loaded 4 blocks at a time (4 batches of 2 blocks).

namespace fluidity::pressure {
namespace {

// clang-tidy: a test expands one branch for each EXPECT_ macro, so a loop of checks counts as complex; the scene
// builders hold optional pieces that each check guards with an ASSERT_ and a return.
// NOLINTBEGIN(readability-function-cognitive-complexity, bugprone-unchecked-optional-access,
// bugprone-easily-swappable-parameters)

constexpr grid::CellCoord kBigCells = {.x = 4, .y = 4, .z = 32};
constexpr double kHeightOffset = 1.0;  // m.
constexpr std::uint32_t kFaceRoom = 64;  // Blocking-material faces the buffers hold.
constexpr double kFaceMass = 0.0375;  // kg.
constexpr std::array<std::uint32_t, 2> kLoadedBlockCounts = {7, 10};
constexpr std::uint32_t kCellPlacesInBlock = 64;
constexpr std::uint32_t kFacePlacesInBlock = 240;
constexpr std::uint32_t kWordsPerConnection = 11;  // The words that ToFieldWords gives a CellConnection.
constexpr std::uint32_t kSweepsOfTheEquations = 10;  // Sweeps 1 to 10 of the batched build.

// The words of a double: its bit pattern.
std::uint64_t ToWord(double value) {
  return std::bit_cast<std::uint64_t>(value);
}

// One part of an output of a call, with the words that compare by bits.
struct Section {
  std::string name;
  std::vector<std::uint64_t> words;
};

// What a build gave: its failure or its arrays, as sections.
struct BuildOutput {
  bool has_value = false;
  std::vector<std::uint64_t> failure;  // The words of the failure: empty on success.
  std::vector<Section> sections;
};

template <typename Value>
void ApplySection(BuildOutput& output, const std::string& name, const Buffer<Value>& values, std::size_t count) {
  Section section = {.name = name, .words = {}};
  for (std::size_t index = 0; index < count; ++index) {
    for (const std::uint64_t word : ToFieldWords(values.data()[index])) {
      section.words.push_back(word);
    }
  }
  output.sections.push_back(std::move(section));
}

void ApplySection(
    BuildOutput& output,
    const std::string& name,
    const Buffer<std::uint32_t>& values,
    std::size_t count
) {
  Section section = {.name = name, .words = {}};
  for (std::size_t index = 0; index < count; ++index) {
    section.words.push_back(values.data()[index]);
  }
  output.sections.push_back(std::move(section));
}

// The output of a build: the numbers, the equations, the equation of each cell place, the first equation of each block,
// the connections, the blobs, the blob of each connection place and the arrays of the blocking-material faces.
BuildOutput ToBuildOutput(
    const std::expected<PressureEquations, PressureFailure>& built,
    const PressureBuffers& buffers,
    std::uint32_t block_count
) {
  BuildOutput output;
  output.has_value = built.has_value();
  if (!built.has_value()) {
    output.failure = ToFieldWords(built.error());
    return output;
  }
  const PressureArrays& arrays = ToPressureArrays(buffers);
  const PressureEquations& equations = *built;
  output.sections.push_back({
      .name = "numbers",
      .words = {
          equations.equation_count,
          equations.connection_count,
          ToWord(equations.step_duration),
          equations.blobs.size(),
          equations.blocking_material_face_count,
          equations.sealed_gas_blob_count,
          equations.arrays->surface_tension_term_count,
          equations.build_number,
      },
  });
  ApplySection(output, "cell equations", arrays.cell_equations, equations.equation_count);
  ApplySection(output, "equation of cell", arrays.equation_of_cell, std::size_t{block_count} * kCellPlacesInBlock);
  ApplySection(output, "first equation of block", arrays.first_equation_of_block, block_count);
  ApplySection(output, "connections", arrays.connections, equations.connection_count);
  Section blobs = {.name = "blobs", .words = {}};
  for (const PressureBlob& blob : equations.blobs) {
    for (const std::uint64_t word : ToFieldWords(blob)) {
      blobs.words.push_back(word);
    }
  }
  output.sections.push_back(std::move(blobs));
  Section faces = {.name = "material faces", .words = {}};
  for (std::uint32_t face = 0; face < equations.blocking_material_face_count; ++face) {
    faces.words.push_back(ToWord(arrays.blocking_material_face_coefficients.data()[face].flow_per_pressure));
    faces.words.push_back(ToWord(arrays.blocking_material_face_coefficients.data()[face].velocity_per_pressure));
    for (std::size_t end = 0; end < 2; ++end) {
      faces.words.push_back(arrays.blocking_material_list_end_equations[end].data()[face]);
      faces.words.push_back(ToWord(arrays.blocking_material_list_end_flows[end].data()[face]));
    }
  }
  output.sections.push_back(std::move(faces));
  if (equations.sealed_gas_blob_count > 0) {
    Section gas = {.name = "sealed gas", .words = {}};
    for (std::uint32_t blob = 0; blob < equations.sealed_gas_blob_count; ++blob) {
      gas.words.push_back(ToWord(arrays.sealed_gas_divisors.data()[blob]));
      gas.words.push_back(ToWord(arrays.sealed_gas_right_sides.data()[blob]));
    }
    output.sections.push_back(std::move(gas));
    ApplySection(
        output,
        "blob of connection",
        arrays.blob_of_connection,
        std::size_t{block_count} * kFacePlacesInBlock
    );
  }
  return output;
}

// Checks that two outputs hold the same words, section by section.
void CheckSameOutput(const BuildOutput& expected, const BuildOutput& actual) {
  EXPECT_EQ(actual.has_value, expected.has_value);
  EXPECT_EQ(actual.failure, expected.failure);
  ASSERT_EQ(actual.sections.size(), expected.sections.size());
  for (std::size_t section = 0; section < expected.sections.size(); ++section) {
    EXPECT_EQ(actual.sections[section].name, expected.sections[section].name);
    EXPECT_TRUE(actual.sections[section].words == expected.sections[section].words)
        << "section " << expected.sections[section].name << " differs";
  }
}

// The equation scene with `loaded_blocks` blocks in the loaded piece (0: in one piece) and the faces of its geometry.
struct EquationSetup {
  std::unique_ptr<EquationScene> scene;
  std::vector<BlockingMaterialFace> faces;
};

EquationSetup BuildSetup(std::uint32_t loaded_blocks, std::uint32_t sealed_gas_blobs = 0) {
  std::expected<std::unique_ptr<EquationScene>, PressureFailure> built = BuildMixedSizeScene(
      RunOn::kCpu,
      kBigCells,
      kHeightOffset,
      {.max_blocking_material_faces = kFaceRoom,
       .max_sealed_gas_blobs = sealed_gas_blobs,
       .max_loaded_blocks = loaded_blocks}
  );
  EXPECT_TRUE(built.has_value());
  if (!built.has_value()) {
    return {};
  }
  EquationSetup setup;
  setup.scene = std::move(*built);
  setup.faces = BuildBlockingMaterialFacesForTest(setup.scene->test_grid.grid, setup.scene->geometry, kFaceMass, 0.0);
  return setup;
}

// The one sealed gas blob of the gas test: every air cell of the scene, with its arrays.
struct GasBlob {
  std::optional<HeldCellValues<std::uint32_t>> blob_of_cell;  // 0 in every air cell, else kNoBlob.
  std::optional<HeldCellValues<double>> pressure_above_background;  // 0 Pa in every cell.
  SealedGasBlob blob;
};

// BuildPressureEquations on the scene with its faces, the sealed gas blob when `gas` is not null, and the cancel flag
// (null: none); the output of the call.
BuildOutput BuildOutputOfSetup(
    EquationSetup& setup,
    const std::atomic<bool>* cancel_requested = nullptr,
    const GasBlob* gas = nullptr
) {
  EquationInputs inputs = setup.scene->inputs();
  inputs.blocking_material_faces = std::span<const BlockingMaterialFace>(setup.faces);
  inputs.cancel_requested = cancel_requested;
  if (gas != nullptr) {
    inputs.sealed_gas_blobs = std::span<const SealedGasBlob>(&gas->blob, 1);
    inputs.sealed_gas_blob_of_cell = &gas->blob_of_cell->values;
    inputs.gas_pressure_above_background = &gas->pressure_above_background->values;
  }
  PressureBuffers& buffers = *setup.scene->held.buffers;
  const std::expected<PressureEquations, PressureFailure> built = BuildPressureEquations(inputs, buffers);
  return ToBuildOutput(built, buffers, setup.scene->test_grid.grid.counts().cell_blocks);
}

// The number of batches whose range holds a block that `has_cell` (a test of one block) accepts.
template <typename BlockHasCell>
std::uint32_t ComputeBatchesHolding(const SolveBatches& batches, BlockHasCell has_cell) {
  std::uint32_t count = 0;
  for (std::uint32_t batch = 0; batch < batches.batch_count(); ++batch) {
    const grid::CellBlockRange range = batches.range(batch);
    bool is_held = false;
    for (std::uint32_t block = range.first_block; block < range.first_block + range.block_count; ++block) {
      is_held = is_held || has_cell(block);
    }
    count += is_held ? 1U : 0U;
  }
  return count;
}

// The batches of the scene's buffers, for the checks of its map.
const SolveBatches& ReadBatches(const EquationSetup& setup) {
  return *FindSolveBatches(*setup.scene->held.buffers);
}

// The batch map as words for a failure message: the first block and the block count of each range.
std::string ToBatchMapText(const SolveBatches& batches) {
  std::string description;
  for (std::uint32_t batch = 0; batch < batches.batch_count(); ++batch) {
    description += "{" + std::to_string(batches.range(batch).first_block) + ", "
        + std::to_string(batches.range(batch).block_count) + "} ";
  }
  return description;
}

// Whether the block holds a liquid cell, and whether it holds a liquid cell that the slanted solid crosses (the open
// volume is below the cell's own volume).
bool ComputeHasLiquid(const EquationScene& scene, std::uint32_t block) {
  for (std::uint32_t place = 0; place < kCellPlacesInBlock; ++place) {
    if (scene.geometry.cells->data()[(block * kCellPlacesInBlock) + place].content == CellContent::kLiquid) {
      return true;
    }
  }
  return false;
}

bool ComputeHasCrossedCell(const EquationScene& scene, std::uint32_t block) {
  const grid::GridTables tables = scene.test_grid.grid.tables(RunOn::kCpu);
  const double width = grid::ComputeCellWidth(tables.frame, grid::ToSizeLevel(tables, {.value = block}));
  const double volume = width * width * width;
  for (std::uint32_t place = 0; place < kCellPlacesInBlock; ++place) {
    const CellGeometry& cell = scene.geometry.cells->data()[(block * kCellPlacesInBlock) + place];
    if (cell.content == CellContent::kLiquid && cell.open_volume < volume * (1.0 - 1e-9)) {
      return true;
    }
  }
  return false;
}

// The mixed-size scene in the batched layout, loaded 7 blocks at a time: the liquid lies in 3 or more batches, so the
// labels of its blob join across cuts.
TEST(BuildPressureEquations, InBatches_LiquidLiesInSeveralBatches) {
  EquationSetup setup = BuildSetup(kLoadedBlockCounts[0]);
  ASSERT_NE(setup.scene, nullptr);
  const EquationScene& scene = *setup.scene;
  const std::uint32_t liquid_batches = ComputeBatchesHolding(ReadBatches(setup), [&](std::uint32_t block) {
    return ComputeHasLiquid(scene, block);
  });
  EXPECT_GE(liquid_batches, 3U) << "batch map " << ToBatchMapText(ReadBatches(setup));
}

// The cells that the slanted solid crosses lie in 2 or more batches, and the scene lists blocking-material faces.
TEST(BuildPressureEquations, InBatches_CrossedCellsLieInSeveralBatches) {
  EquationSetup setup = BuildSetup(kLoadedBlockCounts[0]);
  ASSERT_NE(setup.scene, nullptr);
  const EquationScene& scene = *setup.scene;
  const std::uint32_t crossed_batches = ComputeBatchesHolding(ReadBatches(setup), [&](std::uint32_t block) {
    return ComputeHasCrossedCell(scene, block);
  });
  EXPECT_GE(crossed_batches, 2U) << "batch map " << ToBatchMapText(ReadBatches(setup));
  EXPECT_GE(setup.faces.size(), 1U);
}

// The bytes: equations, connections, equation indexes, blobs, material faces and the counts, at both loads.
TEST(BuildPressureEquations, InBatches_SameAsOnePiece) {
  EquationSetup one_piece = BuildSetup(0);
  ASSERT_NE(one_piece.scene, nullptr);
  const BuildOutput expected = BuildOutputOfSetup(one_piece);
  ASSERT_TRUE(expected.has_value);
  for (const std::uint32_t loaded_blocks : kLoadedBlockCounts) {
    SCOPED_TRACE(loaded_blocks);
    EquationSetup batched = BuildSetup(loaded_blocks);
    ASSERT_NE(batched.scene, nullptr);
    EXPECT_EQ(batched.faces.size(), one_piece.faces.size());
    ResetSolveCopyReport(*FindMutableSolveBatches(*batched.scene->held.buffers));
    const BuildOutput actual = BuildOutputOfSetup(batched);
    CheckSameOutput(expected, actual);
    // The connections streamed through the copy buffer: every connection was copied at least once.
    const SolveCopyReport& report = ReadSolveCopyReport(ReadBatches(batched));
    EXPECT_GE(
        report.bytes_to_processor,
        std::uint64_t{expected.sections[3].words.size() / kWordsPerConnection} * sizeof(CellConnection)
    );
    EXPECT_EQ(report.sweep_count, kSweepsOfTheEquations);
  }
}

// The equation indexes of the batched build are the prefix sum of the counts of the blocks, so they do not depend on
// the cut; the indexes of a count made in each batch from 0 are others on the 7-block cut, and the byte comparison
// above would have rejected them.
TEST(BuildPressureEquations, InBatches_EquationIndexesAreAPrefixSumOverBlocks) {
  EquationSetup batched = BuildSetup(kLoadedBlockCounts[0]);
  ASSERT_NE(batched.scene, nullptr);
  const BuildOutput built = BuildOutputOfSetup(batched);
  ASSERT_TRUE(built.has_value);
  const EquationScene& scene = *batched.scene;
  const SolveBatches& batches = ReadBatches(batched);
  const std::uint32_t block_count = scene.test_grid.grid.counts().cell_blocks;
  const PressureArrays& arrays = ToPressureArrays(*scene.held.buffers);
  // The first equation of each block is the count of the equation cells of the blocks before it.
  std::uint32_t equations_before = 0;
  for (std::uint32_t block = 0; block < block_count; ++block) {
    EXPECT_EQ(arrays.first_equation_of_block.data()[block], equations_before) << "block " << block;
    for (std::uint32_t place = 0; place < kCellPlacesInBlock; ++place) {
      const std::uint32_t cell_place = (block * kCellPlacesInBlock) + place;
      if (ComputeHasEquation(scene.geometry.cells->data()[cell_place].content)) {
        EXPECT_EQ(arrays.equation_of_cell.data()[cell_place], equations_before);
        ++equations_before;
      }
    }
  }
  // A count that starts again at 0 in each batch numbers the cells of every batch after the first differently.
  std::uint32_t cells_with_other_index = 0;
  for (std::uint32_t batch = 0; batch < batches.batch_count(); ++batch) {
    const grid::CellBlockRange range = batches.range(batch);
    std::uint32_t equations_in_batch = 0;
    for (std::uint32_t cell_place = range.first_block * kCellPlacesInBlock;
         cell_place < (range.first_block + range.block_count) * kCellPlacesInBlock;
         ++cell_place) {
      if (!ComputeHasEquation(scene.geometry.cells->data()[cell_place].content)) {
        continue;
      }
      cells_with_other_index += equations_in_batch != arrays.equation_of_cell.data()[cell_place] ? 1U : 0U;
      ++equations_in_batch;
    }
  }
  EXPECT_GT(batches.batch_count(), 1U) << "batch map " << ToBatchMapText(batches);
  EXPECT_GT(cells_with_other_index, 0U);
}

// Every air cell of the scene is one sealed gas blob (the air cells are those that hold neither liquid nor a solid),
// whose arrays are bound to the grid; both scenes of a test read the same arrays, since they have the same grid.
GasBlob BuildGasBlob(const EquationScene& scene) {
  GasBlob gas;
  const grid::StaggeredGrid& staggered_grid = scene.test_grid.grid;
  gas.blob_of_cell = BuildHeldCellValues<std::uint32_t>(staggered_grid, kNoBlob);
  gas.pressure_above_background = BuildHeldCellValues<double>(staggered_grid, 0.0);
  EXPECT_TRUE(gas.blob_of_cell.has_value() && gas.pressure_above_background.has_value());
  if (!gas.blob_of_cell.has_value() || !gas.pressure_above_background.has_value()) {
    return gas;
  }
  const std::uint32_t cell_place_count = staggered_grid.counts().cell_blocks * kCellPlacesInBlock;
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

// The sealed gas blob and the material faces: the divisor and the right side of the blob, the blob of each connection
// and every entry are the bytes of the build in one piece.
TEST(BuildPressureEquations, InBatches_SealedGasBlobSameAsOnePiece) {
  EquationSetup one_piece = BuildSetup(0, 1);
  ASSERT_NE(one_piece.scene, nullptr);
  const GasBlob gas = BuildGasBlob(*one_piece.scene);
  ASSERT_NE(gas.blob.first_cell_index.value, grid::kNoIndex);
  const BuildOutput expected = BuildOutputOfSetup(one_piece, nullptr, &gas);
  ASSERT_TRUE(expected.has_value);
  EXPECT_EQ(expected.sections.back().name, "blob of connection");
  const std::vector<std::uint64_t>& blob_of_connection = expected.sections.back().words;
  EXPECT_GT(
      std::ranges::count_if(
          blob_of_connection,
          [](std::uint64_t blob) {
            return blob != kNoBlob;
          }
      ),
      0
  );
  for (const std::uint32_t loaded_blocks : kLoadedBlockCounts) {
    SCOPED_TRACE(loaded_blocks);
    EquationSetup batched = BuildSetup(loaded_blocks, 1);
    ASSERT_NE(batched.scene, nullptr);
    CheckSameOutput(expected, BuildOutputOfSetup(batched, nullptr, &gas));
  }
}

// The callback of the cancel test: sets the flag (the context) at the load whose number is 3.
void ApplyCancelAtThirdLoad(void* context, std::uint32_t load_number) {
  if (load_number == 3) {
    static_cast<std::atomic<bool>*>(context)->store(true);
  }
}

// The flag is read before every load: set at the third load, the build loads two batches and is cancelled, and the
// buffers hold no valid equations.
TEST(BuildPressureEquations, CancelBetweenBatches_IsCancelled) {
  EquationSetup batched = BuildSetup(kLoadedBlockCounts[0]);
  ASSERT_NE(batched.scene, nullptr);
  PressureBuffers& buffers = *batched.scene->held.buffers;
  ASSERT_GE(ReadBatches(batched).batch_count(), 3U);
  ResetSolveCopyReport(*FindMutableSolveBatches(buffers));
  std::atomic<bool> cancel_requested{false};
  ApplyOnBatchLoad(&ApplyCancelAtThirdLoad, &cancel_requested);
  const BuildOutput cancelled = BuildOutputOfSetup(batched, &cancel_requested);
  ApplyOnBatchLoad(nullptr, nullptr);
  EXPECT_FALSE(cancelled.has_value);
  ASSERT_FALSE(cancelled.failure.empty());
  EXPECT_EQ(cancelled.failure[0], static_cast<std::uint64_t>(PressureError::kCancelled));
  EXPECT_EQ(ReadSolveCopyReport(ReadBatches(batched)).batch_loads, 2U);
  EXPECT_EQ(ToPressureArrays(buffers).equations_build_number, 0U);
  // With the flag cleared the same buffers build.
  cancel_requested.store(false);
  EXPECT_TRUE(BuildOutputOfSetup(batched, &cancel_requested).has_value);
}

// A density that is not finite in the last liquid cell of the grid, which lies in the last batch that holds liquid,
// fails with the failure of the build in one piece: the same error at the same cell.
TEST(BuildPressureEquations, InBatches_FailureInALaterBatchIsTheOnePieceFailure) {
  EquationSetup one_piece = BuildSetup(0);
  EquationSetup batched = BuildSetup(kLoadedBlockCounts[0]);
  ASSERT_NE(one_piece.scene, nullptr);
  ASSERT_NE(batched.scene, nullptr);
  const std::uint32_t cell_place_count = batched.scene->test_grid.grid.counts().cell_blocks * kCellPlacesInBlock;
  std::uint32_t last_liquid_place = grid::kNoIndex;
  for (std::uint32_t cell_place = 0; cell_place < cell_place_count; ++cell_place) {
    if (batched.scene->geometry.cells->data()[cell_place].content == CellContent::kLiquid) {
      last_liquid_place = cell_place;
    }
  }
  ASSERT_NE(last_liquid_place, grid::kNoIndex);
  const SolveBatches& batches = ReadBatches(batched);
  const std::uint32_t last_liquid_block = last_liquid_place / kCellPlacesInBlock;
  EXPECT_GE(last_liquid_block, batches.range(1).first_block) << "batch map " << ToBatchMapText(batches);
  const double not_finite = std::numeric_limits<double>::quiet_NaN();
  one_piece.scene->arrays.mixture_density.data()[last_liquid_place] = not_finite;
  batched.scene->arrays.mixture_density.data()[last_liquid_place] = not_finite;
  const BuildOutput expected = BuildOutputOfSetup(one_piece);
  const BuildOutput actual = BuildOutputOfSetup(batched);
  ASSERT_FALSE(expected.has_value);
  CheckSameOutput(expected, actual);
  EXPECT_EQ(ToPressureArrays(*batched.scene->held.buffers).equations_build_number, 0U);
}

// Batches that were never cut (the last cut failed) give kWrongStageOrder, as the air pockets do.
TEST(BuildPressureEquations, InBatches_BatchesNeverCut_IsWrongStageOrder) {
  EquationSetup batched = BuildSetup(kLoadedBlockCounts[0]);
  ASSERT_NE(batched.scene, nullptr);
  // A grid of more blocks than the buffers were built for fails the cut and leaves the batches bound to none.
  std::expected<grid::TestGrid, grid::GridFailure> tall = BuildTallBoxGrid(RunOn::kCpu, 0.1, {.x = 8, .y = 8, .z = 64});
  ASSERT_TRUE(tall.has_value());
  const std::expected<void, PressureFailure> cut =
      ApplySolveBatches(tall->grid, *FindMutableSolveBatches(*batched.scene->held.buffers));
  ASSERT_FALSE(cut.has_value());
  const BuildOutput built = BuildOutputOfSetup(batched);
  EXPECT_FALSE(built.has_value);
  ASSERT_FALSE(built.failure.empty());
  EXPECT_EQ(built.failure[0], static_cast<std::uint64_t>(PressureError::kWrongStageOrder));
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

// Batches cut for a grid of version 2 give kWrongGridVersion for the scene's grid, which has version 1.
TEST(BuildPressureEquations, InBatches_BatchesOfAnotherGridVersionAreWrongGridVersion) {
  EquationSetup batched = BuildSetup(kLoadedBlockCounts[0]);
  ASSERT_NE(batched.scene, nullptr);
  std::optional<grid::TestGrid> other_version = BuildOneCellGridOfVersionTwo();
  ASSERT_TRUE(other_version.has_value());
  SolveBatches* batches = FindMutableSolveBatches(*batched.scene->held.buffers);
  ASSERT_TRUE(ApplySolveBatches(other_version->grid, *batches).has_value());
  ASSERT_EQ(batches->bound_grid_version().value, 2U);
  const BuildOutput built = BuildOutputOfSetup(batched);
  EXPECT_FALSE(built.has_value);
  ASSERT_FALSE(built.failure.empty());
  EXPECT_EQ(built.failure[0], static_cast<std::uint64_t>(PressureError::kWrongGridVersion));
}

// ---- Two liquid bodies joined only by one sealed gas blob ----

// A column of 4 x 4 x 64 cells of 0.1 m (16 cell blocks, one for each 4 cells of height). Heights in m:
//   0 to 1.2    liquid body A (blocks 0 to 2)
//   1.2 to 4.4  air
//   4.4 to 4.8  the solid shelf (block 11)
//   4.8 to 6.0  liquid body B (blocks 12 to 14)
//   6.0 to 6.4  air
// No liquid path joins A to B: the shelf and the air lie between them. Only one sealed gas blob that holds every air
// cell does.
constexpr double kBodyAHeight = 1.2;
constexpr double kShelfBottomHeight = 4.4;
constexpr double kShelfTopHeight = 4.8;
constexpr double kBodyBTopHeight = 6.0;

double ComputeDistanceBelowTheTwoBodies(Vec3 position, const void* /*context*/) {
  const double distance_to_body_a = position.z - kBodyAHeight;
  const double distance_to_body_b = std::max(kShelfTopHeight - position.z, position.z - kBodyBTopHeight);
  return std::min(distance_to_body_a, distance_to_body_b);
}

double ComputeDistanceToTheShelf(Vec3 position, const void* /*context*/) {
  return std::max(kShelfBottomHeight - position.z, position.z - kShelfTopHeight);
}

EquationSetup BuildShelfSetup(std::uint32_t loaded_blocks, std::uint32_t sealed_gas_blobs) {
  std::expected<grid::TestGrid, grid::GridFailure> test_grid =
      BuildTallBoxGrid(RunOn::kCpu, 0.1, {.x = 4, .y = 4, .z = 64});
  EXPECT_TRUE(test_grid.has_value());
  if (!test_grid.has_value()) {
    return {};
  }
  std::expected<std::unique_ptr<EquationScene>, PressureFailure> built = BuildEquationSceneFromFunctions(
      std::move(*test_grid),
      {
          .distance_to_surface = ComputeDistanceBelowTheTwoBodies,
          .surface_context = nullptr,
          .distance_to_solid = ComputeDistanceToTheShelf,
          .solid_normal_velocity = nullptr,
          .solid_context = nullptr,
      },
      {.max_sealed_gas_blobs = sealed_gas_blobs, .max_loaded_blocks = loaded_blocks}
  );
  EXPECT_TRUE(built.has_value());
  if (!built.has_value()) {
    return {};
  }
  EquationSetup setup;
  setup.scene = std::move(*built);
  return setup;
}

// Whether the block holds a cell of `content`.
bool ComputeHasContent(const EquationScene& scene, std::uint32_t block, CellContent content) {
  for (std::uint32_t place = 0; place < kCellPlacesInBlock; ++place) {
    if (scene.geometry.cells->data()[(block * kCellPlacesInBlock) + place].content == content) {
      return true;
    }
  }
  return false;
}

// The number of liquid blobs of a build: the fourth number of its first section.
std::uint64_t ReadBlobCount(const BuildOutput& output) {
  return output.sections.at(0).words.at(3);
}

// The two bodies lie in different batches at both loads, the gas cells lie in 3 or more, and the blobs are 2 without
// the sealed gas blob and 1 with it, each the bytes of the build in one piece: the hub joins of the sealed gas blob
// join the labels of the two bodies across the cuts, and a build that drops them keeps 2 blobs.
TEST(BuildPressureEquations, InBatches_TwoBodiesJoinedOnlyBySealedGasBlobAcrossBatches) {
  EquationSetup one_piece = BuildShelfSetup(0, 1);
  ASSERT_NE(one_piece.scene, nullptr);
  const GasBlob gas = BuildGasBlob(*one_piece.scene);
  ASSERT_NE(gas.blob.first_cell_index.value, grid::kNoIndex);
  const BuildOutput expected_without_gas = BuildOutputOfSetup(one_piece);
  const BuildOutput expected_with_gas = BuildOutputOfSetup(one_piece, nullptr, &gas);
  ASSERT_TRUE(expected_without_gas.has_value);
  ASSERT_TRUE(expected_with_gas.has_value);
  EXPECT_EQ(ReadBlobCount(expected_without_gas), 2U);
  EXPECT_EQ(ReadBlobCount(expected_with_gas), 1U);
  for (const std::uint32_t loaded_blocks : kLoadedBlockCounts) {
    SCOPED_TRACE(loaded_blocks);
    EquationSetup batched = BuildShelfSetup(loaded_blocks, 1);
    ASSERT_NE(batched.scene, nullptr);
    const EquationScene& scene = *batched.scene;
    const SolveBatches& batches = ReadBatches(batched);
    // The liquid lies in the blocks of the two bodies; no batch holds a block of both bodies.
    std::uint32_t batches_with_body_a = 0;
    std::uint32_t batches_with_body_b = 0;
    for (std::uint32_t batch = 0; batch < batches.batch_count(); ++batch) {
      const grid::CellBlockRange range = batches.range(batch);
      bool has_body_a = false;
      bool has_body_b = false;
      for (std::uint32_t block = range.first_block; block < range.first_block + range.block_count; ++block) {
        const bool has_liquid = ComputeHasContent(scene, block, CellContent::kLiquid);
        has_body_a = has_body_a || (has_liquid && block < 8);
        has_body_b = has_body_b || (has_liquid && block >= 8);
      }
      EXPECT_FALSE(has_body_a && has_body_b) << "batch " << batch << ", batch map " << ToBatchMapText(batches);
      batches_with_body_a += has_body_a ? 1U : 0U;
      batches_with_body_b += has_body_b ? 1U : 0U;
    }
    EXPECT_GE(batches_with_body_a, 1U);
    EXPECT_GE(batches_with_body_b, 1U);
    const std::uint32_t gas_batches = ComputeBatchesHolding(batches, [&](std::uint32_t block) {
      return ComputeHasContent(scene, block, CellContent::kAir);
    });
    // The gas lies in 3 or more batches on the shorter cut (7 blocks) and in both batches of the longer cut (10
    // blocks).
    const std::uint32_t least_gas_batches = loaded_blocks == kLoadedBlockCounts[0] ? 3U : 2U;
    EXPECT_GE(gas_batches, least_gas_batches) << "batch map " << ToBatchMapText(batches);
    CheckSameOutput(expected_without_gas, BuildOutputOfSetup(batched));
    const BuildOutput actual_with_gas = BuildOutputOfSetup(batched, nullptr, &gas);
    EXPECT_EQ(ReadBlobCount(actual_with_gas), 1U);
    CheckSameOutput(expected_with_gas, actual_with_gas);
  }
}

// ---- ComputeVolumeCorrectionRate ----

// The loaded piece of the volume scene: 4 blocks, so the column of 8 blocks is cut into 4 batches of 2.
constexpr std::uint32_t kVolumeLoadedBlocks = 4;
constexpr std::uint32_t kVolumeBatchCount = 4;

BufferSizes BuildVolumeSizes(std::uint32_t block_count, std::uint32_t loaded_blocks) {
  return {
      .max_cells = block_count * 64,
      .max_face_pieces = block_count * 240,
      .max_corners = block_count * 125,
      .max_air_pockets = 1,
      .max_free_solids = 1,
      .max_free_solid_pushes = 64,
      .size_level_count = 1,
      .max_loaded_blocks = loaded_blocks,
  };
}

// Gives `scene` buffers in the batched layout with a loaded piece of `loaded_blocks` blocks, cut for the scene's grid.
bool ApplyBatchedBuffers(VolumeScene& scene, std::uint32_t loaded_blocks) {
  const std::uint32_t block_count = scene.test_grid.grid.counts().cell_blocks;
  std::expected<PressureBuffersHeld, PressureFailure> held =
      BuildHeldPressureBuffers(BuildVolumeSizes(block_count, loaded_blocks), RunOn::kCpu);
  EXPECT_TRUE(held.has_value());
  if (!held.has_value()) {
    return false;
  }
  // The buffers of the scene are pieces of the memory they were built in: they go before that memory does.
  scene.held.buffers.reset();
  scene.held.cpu_run_memory.reset();
  scene.held.run_memory.reset();
  scene.held = std::move(*held);
  const std::expected<void, PressureFailure> applied =
      ApplySolveBatches(scene.test_grid.grid, *FindMutableSolveBatches(*scene.held.buffers));
  EXPECT_TRUE(applied.has_value());
  return applied.has_value();
}

// The case "SealedColumnOfEightBlocks" of BuildVolumeCases, or the same column with open edges (an air end: no sealed
// blob).
VolumeCase BuildColumnCase(bool is_sealed) {
  for (VolumeCase volume_case : BuildVolumeCases()) {
    if (volume_case.name == "SealedColumnOfEightBlocks") {
      volume_case.has_open_edges = !is_sealed;
      return volume_case;
    }
  }
  ADD_FAILURE() << "the case of the column is missing";
  return {};
}

// What a volume call gave: the added volume rate of every cell place as words, or the failure.
struct VolumeOutput {
  bool has_value = false;
  std::vector<std::uint64_t> words;
  SolveCopyReport report;
};

VolumeOutput BuildVolumeOutput(const VolumeCase& volume_case, std::uint32_t loaded_blocks) {
  VolumeOutput output;
  std::unique_ptr<VolumeScene> scene = BuildVolumeScene(volume_case);
  EXPECT_NE(scene, nullptr);
  if (scene == nullptr) {
    return output;
  }
  if (loaded_blocks > 0 && !ApplyBatchedBuffers(*scene, loaded_blocks)) {
    return output;
  }
  ApplyStartingRates(*scene);
  if (loaded_blocks > 0) {
    ResetSolveCopyReport(*FindMutableSolveBatches(*scene->held.buffers));
  }
  const std::expected<void, PressureFailure> computed = ComputeVolumeRatesInScene(*scene);
  output.has_value = computed.has_value();
  if (!computed.has_value()) {
    output.words = ToFieldWords(computed.error());
    return output;
  }
  if (loaded_blocks > 0) {
    output.report = ReadSolveCopyReport(*FindSolveBatches(*scene->held.buffers));
  }
  const std::expected<std::vector<double>, PressureFailure> rates = ReadAddedRates(*scene);
  EXPECT_TRUE(rates.has_value());
  if (rates.has_value()) {
    for (std::size_t cell = 0; cell < rates->size(); ++cell) {
      output.words.push_back(ToWord((*rates)[cell]));
    }
  }
  return output;
}

// A sealed blob over four batches: the correction is the bytes of the call in one piece, and sums to zero over the
// blob. Each of the 64 bisections is one sweep: 70 sweeps in all, 64 more than the 6 of a column with an air end.
TEST(ComputeVolumeCorrectionRate, InBatches_SameAsOnePiece) {
  const VolumeCase sealed = BuildColumnCase(true);
  const VolumeOutput one_piece = BuildVolumeOutput(sealed, 0);
  const VolumeOutput batched = BuildVolumeOutput(sealed, kVolumeLoadedBlocks);
  ASSERT_TRUE(one_piece.has_value);
  ASSERT_TRUE(batched.has_value);
  EXPECT_TRUE(batched.words == one_piece.words);
  // The sealed blob's correction (the rates after minus the starting rates) adds up to 0.
  std::unique_ptr<VolumeScene> scene = BuildVolumeScene(sealed);
  ASSERT_NE(scene, nullptr);
  double sum = 0.0;
  double sum_of_sizes = 0.0;
  for (std::size_t cell = 0; cell < batched.words.size(); ++cell) {
    const double correction = std::bit_cast<double>(batched.words[cell]) - scene->starting_added_volume_rate[cell];
    sum += correction;
    sum_of_sizes += std::abs(correction);
  }
  EXPECT_GT(sum_of_sizes, 0.0);
  EXPECT_LE(std::abs(sum), 1e-12 * sum_of_sizes);
  // 4 batches, 70 sweeps, every batch loaded in every sweep.
  EXPECT_EQ(batched.report.sweep_count, 70U);
  EXPECT_EQ(batched.report.batch_loads, 70U * kVolumeBatchCount);
}

// The sweeps of the bisections exist only with a sealed blob: with an air end the same column takes 6 sweeps.
TEST(ComputeVolumeCorrectionRate, InBatches_NoSealedBlobHasNoBisectionSweeps) {
  const VolumeCase vented = BuildColumnCase(false);
  const VolumeOutput one_piece = BuildVolumeOutput(vented, 0);
  const VolumeOutput batched = BuildVolumeOutput(vented, kVolumeLoadedBlocks);
  ASSERT_TRUE(one_piece.has_value);
  ASSERT_TRUE(batched.has_value);
  EXPECT_TRUE(batched.words == one_piece.words);
  EXPECT_EQ(batched.report.sweep_count, 6U);
  EXPECT_EQ(batched.report.batch_loads, 6U * kVolumeBatchCount);
  const VolumeOutput sealed = BuildVolumeOutput(BuildColumnCase(true), kVolumeLoadedBlocks);
  EXPECT_EQ(sealed.report.sweep_count - batched.report.sweep_count, 64U);
}

// A sensed ratio that is not finite in a cell of the last batch gives the failure of the call in one piece.
TEST(ComputeVolumeCorrectionRate, InBatches_FailureInTheLastBatchIsTheOnePieceFailure) {
  VolumeCase failing = BuildColumnCase(true);
  failing.not_finite_sensed_cells = {{.x = 2, .y = 1, .z = 30}};
  const VolumeOutput one_piece = BuildVolumeOutput(failing, 0);
  const VolumeOutput batched = BuildVolumeOutput(failing, kVolumeLoadedBlocks);
  EXPECT_FALSE(one_piece.has_value);
  EXPECT_FALSE(batched.has_value);
  EXPECT_EQ(batched.words, one_piece.words);
}

// Batches cut for a grid of version 2 give kWrongGridVersion for the scene's grid, which has version 1.
TEST(ComputeVolumeCorrectionRate, InBatches_BatchesOfAnotherGridVersionAreWrongGridVersion) {
  std::unique_ptr<VolumeScene> scene = BuildVolumeScene(BuildColumnCase(true));
  ASSERT_NE(scene, nullptr);
  ASSERT_TRUE(ApplyBatchedBuffers(*scene, kVolumeLoadedBlocks));
  std::optional<grid::TestGrid> other_version = BuildOneCellGridOfVersionTwo();
  ASSERT_TRUE(other_version.has_value());
  SolveBatches* batches = FindMutableSolveBatches(*scene->held.buffers);
  ASSERT_TRUE(ApplySolveBatches(other_version->grid, *batches).has_value());
  ASSERT_EQ(batches->bound_grid_version().value, 2U);
  ApplyStartingRates(*scene);

  const std::expected<void, PressureFailure> computed = ComputeVolumeRatesInScene(*scene);

  ASSERT_FALSE(computed.has_value());
  EXPECT_EQ(computed.error().error, PressureError::kWrongGridVersion);
}

// Buffers built for a grid of one cell block and cut for it, and a grid of two blocks of the same version: the loaded
// piece and the label arrays are too small for the second grid, so the check of the batched layout fails kBadInput
// with the cell places of the second grid as magnitude.
TEST(CheckBatchesAreCutForGrid, BuffersBuiltForFewerBlocksThanTheGrid_AreBadInput) {
  std::expected<grid::TestGrid, grid::GridFailure> small = BuildTallBoxGrid(RunOn::kCpu, 0.1, {.x = 4, .y = 4, .z = 4});
  std::expected<grid::TestGrid, grid::GridFailure> big = BuildTallBoxGrid(RunOn::kCpu, 0.1, {.x = 4, .y = 4, .z = 8});
  ASSERT_TRUE(small.has_value());
  ASSERT_TRUE(big.has_value());
  ASSERT_EQ(small->grid.version().value, big->grid.version().value);
  std::expected<PressureBuffersHeld, PressureFailure> held =
      BuildHeldPressureBuffers(BuildVolumeSizes(small->grid.counts().cell_blocks, 1), RunOn::kCpu);
  ASSERT_TRUE(held.has_value());
  ASSERT_TRUE(ApplySolveBatches(small->grid, *FindMutableSolveBatches(*held->buffers)).has_value());

  const std::expected<void, PressureFailure> checked = CheckBatchesAreCutForGrid(big->grid, *held->buffers);

  ASSERT_FALSE(checked.has_value());
  EXPECT_EQ(checked.error().error, PressureError::kBadInput);
  EXPECT_EQ(checked.error().magnitude, static_cast<double>(big->grid.counts().cell_blocks * kCellPlacesInBlock));
  EXPECT_TRUE(CheckBatchesAreCutForGrid(small->grid, *held->buffers).has_value());
}

// NOLINTEND(readability-function-cognitive-complexity, bugprone-unchecked-optional-access,
// bugprone-easily-swappable-parameters)

}  // namespace
}  // namespace fluidity::pressure
