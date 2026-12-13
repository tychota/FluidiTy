#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <utility>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_ladder.h"
#include "fluidity/pressure/pressure_ladder_steps.h"
#include "fluidity/pressure/solve_batches.h"
#include "fluidity/pressure/testing/held_values.h"
#include "fluidity/pressure/testing/ladder_scenes.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

// BuildPressureLadder and ApplyPressureLadder on buffers in the batched layout, against the same calls on buffers in
// one piece.
//
// The grid is BuildTallBoxGrid(0.1, {4, 4, 32}): 8 layers of one cell block each (512 cells). Its largest layer holds 1
// block, so a loaded piece of 3 times that is 3 blocks (a range of 1 block and the block below and above it: 8
// batches) and one of 5 times is 5 blocks (ranges of 3 blocks: 3 batches), two different cuts of the same grid.
//
// How a one-piece run is given the room of the batched layout: the factors of the direct solves have 4 * max_cells
// doubles in the batched layout and 32 * max_cells by default in one piece, so the one-piece buffers are built with
// BufferSizes::max_direct_solve_values set to 4 * max_cells = 2048, which is that room.

namespace fluidity::pressure {
namespace {

// clang-tidy: a test expands one branch for each EXPECT_ macro, so a loop of checks counts as complex; the scene
// builders hold optional pieces that each check guards with an ASSERT_ and a return.
// NOLINTBEGIN(readability-function-cognitive-complexity, bugprone-unchecked-optional-access,
// bugprone-easily-swappable-parameters)

constexpr grid::CellCoord kColumnCells = {.x = 4, .y = 4, .z = 32};
constexpr double kCellWidth = 0.1;  // m.
constexpr std::uint32_t kBlocks = 8;
constexpr std::uint32_t kMaxCells = kBlocks * 64;
constexpr std::uint32_t kBatchedRoom = 4 * kMaxCells;  // Doubles of direct-solve factors in the batched layout.
constexpr std::uint32_t kAmpleRoom = 32 * kMaxCells;  // The one-piece default.
constexpr std::array<std::uint32_t, 2> kLoadCounts = {3, 5};  // Times CountBlocksInLargestLayer.
constexpr double kTolerance = 1e-12;  // Relative.
constexpr std::uint32_t kSweepsOfTheBuild = 5;
constexpr std::uint32_t kSweepsOfThePass = 4;

// The words of a double: its bit pattern.
std::uint64_t ToWord(double value) {
  return std::bit_cast<std::uint64_t>(value);
}

// One scene: the liquid cells by rule, its buffers (batched when `loaded_blocks` is above 0, cut for the grid) and the
// equations of its build.
struct Prepared {
  std::unique_ptr<LadderScene> scene;
  PressureEquations equations;

  [[nodiscard]] PressureBuffers& buffers() const {
    return *scene->held.buffers;
  }
  [[nodiscard]] const PressureArrays& arrays() const {
    return ToPressureArrays(*scene->held.buffers);
  }
};

// Builds the scene of `is_liquid` on `staggered_grid` with `room` doubles of direct-solve factors (0: the default of
// the layout) and a loaded piece of `loaded_blocks` blocks (0: one piece), `close_pieces` applied to the scene before
// the equations are built, and its equations.
bool BuildPrepared(
    const grid::StaggeredGrid& staggered_grid,
    std::uint32_t room,
    std::uint32_t loaded_blocks,
    const LiquidRule& is_liquid,
    const std::function<void(LadderScene&)>& close_pieces,
    Prepared& prepared
) {
  BufferSizes sizes = BuildLadderBufferSizes(staggered_grid.counts().cell_blocks, room);
  sizes.max_loaded_blocks = loaded_blocks;
  prepared.scene = BuildLadderScene(staggered_grid, sizes, is_liquid);
  EXPECT_NE(prepared.scene, nullptr);
  if (prepared.scene == nullptr) {
    return false;
  }
  if (close_pieces) {
    close_pieces(*prepared.scene);
  }
  if (loaded_blocks > 0) {
    const std::expected<void, PressureFailure> cut =
        ApplySolveBatches(staggered_grid, *FindMutableSolveBatches(prepared.buffers()));
    EXPECT_TRUE(cut.has_value());
    if (!cut.has_value()) {
      return false;
    }
  }
  const std::expected<PressureEquations, PressureFailure> equations =
      BuildPressureEquations(prepared.scene->inputs(), prepared.buffers());
  EXPECT_TRUE(equations.has_value());
  if (!equations.has_value()) {
    return false;
  }
  prepared.equations = *equations;
  return true;
}

// The cells of z below 2.0 m (20 layers) and of 2.4 m or more (8 layers) in the 4 x 4 column: two blobs, each touching
// air, of 320 and 128 cells. The first has 40 coarse cells on rung 1, so the ladder has a rung 2.
bool ComputeIsInTwoBlobs(grid::CellId /*cell*/, Vec3 centre) {
  return centre.z < 2.0 || centre.z > 2.4;
}

// The pieces of the plane z = 1.2 m closed: the solid lid of the sealed blob below it.
void ApplyClosedPiecesAcrossLid(LadderScene& scene) {
  const grid::GridTables tables = scene.grid->tables(RunOn::kCpu);
  for (std::uint32_t place = 0; place < scene.grid->counts().cell_blocks * 240U; ++place) {
    if (tables.face_piece_kinds[place] != grid::FacePieceKind::kBetweenCells) {
      continue;
    }
    const grid::FacePlaceIndex face{place};
    const Vec3 low_centre = grid::ComputeCellCenter(tables, grid::FindCellLow(tables, face));
    const Vec3 high_centre = grid::ComputeCellCenter(tables, grid::FindCellHigh(tables, face));
    if (low_centre.z < 1.2 && high_centre.z > 1.2) {
      scene.snapshot.stored->face_pieces.data()[place] = FacePieceGeometry{};
    }
  }
}

// The sealed blob and three drops: the cells of z below 1.2 m (12 layers: 3 block layers; the lid above it closed, so
// no air touches it), and the cubes of 3 x 3 x 3 cells at z from 1.4, 1.8 and 2.2 m, each touching air. The sealed blob
// has 192 cells, 24 on rung 1 and 23 unknowns (529 doubles of factor); a drop has 27 cells, so it passes one to one
// into rung 1 and has 27 unknowns (729 doubles of factor). With 2048 doubles of room the factors of 529 + 729 + 729
// doubles fit and the third drop's, 729 more, does not.
bool ComputeIsInSealedBlobAndDrops(grid::CellId cell, Vec3 centre) {
  if (centre.z < 1.2) {
    return true;
  }
  const grid::CellCoord coord = grid::ToCellCoord(cell);
  const bool is_in_footprint = coord.x < 3 && coord.y < 3;
  const bool is_in_drop =
      (centre.z > 1.4 && centre.z < 1.7) || (centre.z > 1.8 && centre.z < 2.1) || (centre.z > 2.2 && centre.z < 2.5);
  return is_in_footprint && is_in_drop;
}

// The built ladder as words, section by section, to compare by bits.
struct LadderWords {
  std::vector<std::uint64_t> numbers;
  std::vector<std::uint64_t> rungs;
  std::vector<std::uint64_t> own_weights;
  std::vector<std::uint64_t> connection_ends;
  std::vector<std::uint64_t> connection_weights;
  std::vector<std::uint64_t> coarse_cell_of_cell;
  std::vector<std::uint64_t> member_lists;
  std::vector<std::uint64_t> blob_ends;
  std::vector<std::uint64_t> terminal_cells;
  std::vector<std::uint64_t> factors;
};

LadderWords ToLadderWords(const PressureArrays& arrays) {
  const BuiltLadder& ladder = arrays.built_ladder;
  LadderWords words;
  words.numbers.reserve(5);
  words.numbers.push_back(ladder.equations_build_number);
  words.numbers.push_back(ladder.rung_count);
  words.numbers.push_back(ladder.blobs_without_direct_solve);
  words.numbers.push_back(ladder.direct_solve_values_used);
  words.numbers.push_back(ladder.blob_count);
  std::uint32_t cell_count = 0;
  std::uint32_t connection_count = 0;
  std::uint32_t coarse_count = 0;
  std::uint32_t member_count = 0;
  for (std::uint32_t rung = 0; rung < ladder.rung_count; ++rung) {
    const LadderRung& entry = ladder.rungs[rung];
    for (const std::uint32_t field : {
             entry.first_cell,
             entry.cell_count,
             entry.first_connection,
             entry.connection_count,
             entry.first_member,
             entry.lower_cell_count,
             entry.member_count,
         }) {
      words.rungs.push_back(field);
    }
    if (rung > 0) {
      cell_count = entry.first_cell + entry.cell_count;
      connection_count = entry.first_connection + entry.connection_count;
      coarse_count = entry.first_member + entry.lower_cell_count;
      member_count = entry.first_member + entry.member_count;
    }
  }
  for (std::uint32_t cell = 0; cell < cell_count; ++cell) {
    words.own_weights.push_back(ToWord(arrays.ladder_own_weights.data()[cell]));
  }
  for (std::uint32_t connection = 0; connection < connection_count; ++connection) {
    words.connection_ends.push_back(arrays.ladder_connection_ends.data()[connection]);
    words.connection_weights.push_back(ToWord(arrays.ladder_connection_weights.data()[connection]));
  }
  for (std::uint32_t member = 0; member < coarse_count; ++member) {
    words.coarse_cell_of_cell.push_back(arrays.ladder_coarse_cell_of_cell.data()[member]);
  }
  for (std::uint32_t member = 0; member < member_count; ++member) {
    words.member_lists.push_back(arrays.ladder_member_lists.data()[member]);
  }
  std::uint32_t terminal_count = 0;
  for (std::uint32_t blob = 0; blob < ladder.blob_count; ++blob) {
    const LadderBlobEnd& end = arrays.ladder_blob_ends.data()[blob];
    for (const std::uint32_t field : {end.terminal_rung, end.first_terminal_cell, end.cell_count, end.factor_offset}) {
      words.blob_ends.push_back(field);
    }
    terminal_count = std::max(terminal_count, end.first_terminal_cell + end.cell_count);
  }
  for (std::uint32_t place = 0; place < terminal_count; ++place) {
    words.terminal_cells.push_back(arrays.ladder_terminal_cells.data()[place]);
  }
  for (std::uint32_t place = 0; place < ladder.direct_solve_values_used; ++place) {
    words.factors.push_back(ToWord(arrays.direct_solve_factors.data()[place]));
  }
  return words;
}

// Checks that two ladders hold the same words, section by section.
void CheckSameLadder(const LadderWords& expected, const LadderWords& actual, std::uint32_t load_count) {
  EXPECT_EQ(actual.numbers, expected.numbers) << "load " << load_count;
  EXPECT_EQ(actual.rungs, expected.rungs) << "load " << load_count;
  EXPECT_TRUE(actual.own_weights == expected.own_weights) << "own weights, load " << load_count;
  EXPECT_EQ(actual.connection_ends, expected.connection_ends) << "load " << load_count;
  EXPECT_TRUE(actual.connection_weights == expected.connection_weights) << "connection weights, load " << load_count;
  EXPECT_EQ(actual.coarse_cell_of_cell, expected.coarse_cell_of_cell) << "load " << load_count;
  EXPECT_EQ(actual.member_lists, expected.member_lists) << "load " << load_count;
  EXPECT_EQ(actual.blob_ends, expected.blob_ends) << "load " << load_count;
  EXPECT_EQ(actual.terminal_cells, expected.terminal_cells) << "load " << load_count;
  EXPECT_TRUE(actual.factors == expected.factors) << "factors, load " << load_count;
}

// The first equation of the first block of `batch` that has an equation, or the equation count when none.
std::uint32_t FindFirstEquationOfBatch(const Prepared& prepared, std::uint32_t batch) {
  const SolveBatches* batches = FindSolveBatches(prepared.buffers());
  const grid::CellBlockRange range = batches->range(batch);
  const std::uint32_t equation_count = prepared.equations.equation_count;
  const std::uint32_t first = prepared.arrays().first_equation_of_block.data()[range.first_block];
  const std::uint32_t end = range.first_block + range.block_count < kBlocks
      ? prepared.arrays().first_equation_of_block.data()[range.first_block + range.block_count]
      : equation_count;
  return first < end ? first : equation_count;
}

TEST(BuildPressureLadder, InBatches_SameRungsAsOnePiece) {
  auto test_grid = BuildTallBoxGrid(RunOn::kCpu, kCellWidth, kColumnCells);
  ASSERT_TRUE(test_grid.has_value());
  const grid::StaggeredGrid& staggered_grid = test_grid->grid;
  ASSERT_EQ(staggered_grid.counts().cell_blocks, kBlocks);
  const std::uint32_t layer_blocks = CountBlocksInLargestLayer(staggered_grid);
  ASSERT_EQ(layer_blocks, 1U);
  Prepared one_piece;
  ASSERT_TRUE(BuildPrepared(staggered_grid, kBatchedRoom, 0, ComputeIsInTwoBlobs, {}, one_piece));
  ASSERT_EQ(one_piece.equations.blobs.size(), 2U);
  ASSERT_EQ(one_piece.equations.equation_count, 448U);
  const std::expected<int, PressureFailure> expected_rungs =
      BuildPressureLadder(one_piece.equations, nullptr, one_piece.buffers());
  ASSERT_TRUE(expected_rungs.has_value());
  ASSERT_GE(*expected_rungs, 3);  // Rung 0, rung 1 and rung 2 for the large blob.
  const LadderWords expected = ToLadderWords(one_piece.arrays());

  std::array<std::uint32_t, 2> batch_counts = {0, 0};
  for (std::size_t load = 0; load < kLoadCounts.size(); ++load) {
    const std::uint32_t load_count = kLoadCounts[load];
    Prepared batched;
    ASSERT_TRUE(
        BuildPrepared(staggered_grid, kBatchedRoom, load_count * layer_blocks, ComputeIsInTwoBlobs, {}, batched)
    ) << "load "
      << load_count;
    SolveBatches* batches = FindMutableSolveBatches(batched.buffers());
    ASSERT_NE(batches, nullptr);
    batch_counts[load] = batches->batch_count();
    ASSERT_GE(batches->batch_count(), 2U) << "load " << load_count;
    ResetSolveCopyReport(*batches);

    const std::expected<int, PressureFailure> rungs =
        BuildPressureLadder(batched.equations, nullptr, batched.buffers());

    ASSERT_TRUE(rungs.has_value()) << "load " << load_count;
    EXPECT_EQ(*rungs, *expected_rungs) << "load " << load_count;
    CheckSameLadder(expected, ToLadderWords(batched.arrays()), load_count);
    // The build visits every batch once in each of its 5 sweeps.
    EXPECT_EQ(ReadSolveCopyReport(*batches).sweep_count, kSweepsOfTheBuild) << "load " << load_count;
    EXPECT_EQ(ReadSolveCopyReport(*batches).batch_loads, kSweepsOfTheBuild * batches->batch_count())
        << "load " << load_count;

    // Rung 1 is numbered by cell block, so it does not restart at each batch: the first coarse cell of the first block
    // with equations of every batch after the first that holds equations is not 0. A numbering from 0 in each batch
    // would put 0 there, and give another rung 1 on each cut (the coarse cells of the blocks before it are not
    // counted).
    std::uint32_t batches_with_equations = 0;
    for (std::uint32_t batch = 0; batch < batches->batch_count(); ++batch) {
      const std::uint32_t equation = FindFirstEquationOfBatch(batched, batch);
      if (equation >= batched.equations.equation_count) {
        continue;
      }
      ++batches_with_equations;
      if (batches_with_equations > 1) {
        EXPECT_GT(batched.arrays().ladder_coarse_cell_of_cell.data()[equation], 0U)
            << "load " << load_count << ", batch " << batch;
      }
    }
    EXPECT_GE(batches_with_equations, 2U) << "load " << load_count;
  }
  EXPECT_NE(batch_counts[0], batch_counts[1]);
}

// The input of a pass: a random volume error at the cell of each equation, from `seed`.
std::vector<double> BuildRandomVector(std::size_t count, std::uint64_t seed) {
  std::mt19937_64 generator(seed);
  std::uniform_real_distribution<double> distribution(-1.0, 1.0);
  std::vector<double> values(count);
  for (double& value : values) {
    value = distribution(generator);
  }
  return values;
}

// What a test needs to call the pass: the two cell arrays, held with their memory, and the equations and buffers of the
// scene they are used with.
struct Pass {
  const PressureEquations* equations = nullptr;
  PressureBuffers* buffers = nullptr;
  std::optional<HeldCellValues<double>> input;
  std::optional<HeldCellValues<double>> output;

  // Applies the ladder to `error` (by equation); the result by equation, empty when the pass failed.
  [[nodiscard]] std::vector<double> Apply(const std::vector<double>& error) {
    const PressureArrays& arrays = ToPressureArrays(*buffers);
    for (std::size_t equation = 0; equation < error.size(); ++equation) {
      input->values.data()[arrays.cell_equations.data()[equation].cell_index.value] = error[equation];
    }
    const std::expected<void, PressureFailure> applied =
        ApplyPressureLadder(*equations, input->values, output->values, *buffers);
    EXPECT_TRUE(applied.has_value());
    if (!applied.has_value()) {
      return {};
    }
    std::vector<double> result(error.size());
    for (std::size_t equation = 0; equation < error.size(); ++equation) {
      result[equation] = output->values.data()[arrays.cell_equations.data()[equation].cell_index.value];
    }
    return result;
  }
};

bool BuildPassOfEquations(
    const grid::StaggeredGrid& staggered_grid,
    const PressureEquations& equations,
    PressureBuffers& buffers,
    Pass& pass
) {
  pass.equations = &equations;
  pass.buffers = &buffers;
  pass.input = BuildHeldCellValues<double>(staggered_grid, 0.0);
  pass.output = BuildHeldCellValues<double>(staggered_grid, 0.0);
  EXPECT_TRUE(pass.input.has_value() && pass.output.has_value());
  return pass.input.has_value() && pass.output.has_value();
}

bool BuildPass(const grid::StaggeredGrid& staggered_grid, Prepared& prepared, Pass& pass) {
  return BuildPassOfEquations(staggered_grid, prepared.equations, prepared.buffers(), pass);
}

// The bit patterns of `values`, to compare two results by bytes.
std::vector<std::uint64_t> ToWordsOfValues(const std::vector<double>& values) {
  std::vector<std::uint64_t> words;
  words.reserve(values.size());
  for (const double value : values) {
    words.push_back(ToWord(value));
  }
  return words;
}

double FindLargestMagnitude(const std::vector<double>& values) {
  double largest = 0.0;
  for (const double value : values) {
    largest = std::max(largest, std::abs(value));
  }
  return largest;
}

double ComputeDot(const std::vector<double>& left, const std::vector<double>& right) {
  double sum = 0.0;
  for (std::size_t index = 0; index < left.size(); ++index) {
    sum += left[index] * right[index];
  }
  return sum;
}

// Applies the ladder of one scene in one piece and of the same scene in batches, with `room` doubles of direct-solve
// factors in both, and checks that the results agree within the tolerance and by bytes for each load, that the pass
// takes 4 sweeps, and that the room is the one the test says. Returns the blobs of the batched ladder that got no
// factor.
std::vector<std::uint32_t> CheckSameOutput(std::uint32_t room, std::uint32_t expected_values_used_at_most) {
  std::vector<std::uint32_t> without_factor;
  auto test_grid = BuildTallBoxGrid(RunOn::kCpu, kCellWidth, kColumnCells);
  EXPECT_TRUE(test_grid.has_value());
  if (!test_grid.has_value()) {
    return without_factor;
  }
  const grid::StaggeredGrid& staggered_grid = test_grid->grid;
  const std::uint32_t layer_blocks = CountBlocksInLargestLayer(staggered_grid);
  Prepared one_piece;
  const bool is_one_piece_built = BuildPrepared(
      staggered_grid,
      room == 0 ? kBatchedRoom : room,
      0,
      ComputeIsInSealedBlobAndDrops,
      ApplyClosedPiecesAcrossLid,
      one_piece
  );
  EXPECT_TRUE(is_one_piece_built);
  if (!is_one_piece_built) {
    return without_factor;
  }
  EXPECT_EQ(one_piece.equations.blobs.size(), 4U);
  std::uint32_t sealed_blob = 0;
  std::uint32_t sealed_count = 0;
  for (std::uint32_t blob = 0; blob < one_piece.equations.blobs.size(); ++blob) {
    if (one_piece.equations.blobs[blob].blob_class == BlobClass::kSealed) {
      sealed_blob = blob;
      ++sealed_count;
    }
  }
  EXPECT_EQ(sealed_count, 1U);
  EXPECT_TRUE(BuildPressureLadder(one_piece.equations, nullptr, one_piece.buffers()).has_value());
  Pass one_piece_pass;
  EXPECT_TRUE(BuildPass(staggered_grid, one_piece, one_piece_pass));
  const std::size_t count = one_piece.equations.equation_count;
  const std::vector<double> error = BuildRandomVector(count, 41);
  const std::vector<double> expected = one_piece_pass.Apply(error);
  EXPECT_EQ(expected.size(), count);
  const std::uint32_t expected_without_factor = one_piece.arrays().built_ladder.blobs_without_direct_solve;
  const double largest = FindLargestMagnitude(expected);

  std::vector<double> result_of_previous_cut;
  for (const std::uint32_t load_count : kLoadCounts) {
    Prepared batched;
    const bool is_built = BuildPrepared(
        staggered_grid,
        room,
        load_count * layer_blocks,
        ComputeIsInSealedBlobAndDrops,
        ApplyClosedPiecesAcrossLid,
        batched
    );
    EXPECT_TRUE(is_built) << "load " << load_count;
    if (!is_built) {
      continue;
    }
    EXPECT_EQ(batched.arrays().direct_solve_factors.size(), std::size_t{room == 0 ? kBatchedRoom : room});
    EXPECT_TRUE(BuildPressureLadder(batched.equations, nullptr, batched.buffers()).has_value()) << load_count;
    EXPECT_EQ(batched.arrays().built_ladder.blobs_without_direct_solve, expected_without_factor);
    EXPECT_LE(batched.arrays().built_ladder.direct_solve_values_used, expected_values_used_at_most);
    without_factor.push_back(batched.arrays().built_ladder.blobs_without_direct_solve);
    Pass pass;
    EXPECT_TRUE(BuildPass(staggered_grid, batched, pass));
    SolveBatches* batches = FindMutableSolveBatches(batched.buffers());
    ResetSolveCopyReport(*batches);

    const std::vector<double> result = pass.Apply(error);

    EXPECT_EQ(result.size(), count) << "load " << load_count;
    if (result.size() != count) {
      continue;
    }
    for (std::size_t equation = 0; equation < count; ++equation) {
      EXPECT_NEAR(result[equation], expected[equation], kTolerance * largest)
          << "load " << load_count << ", equation " << equation;
    }
    // Alone the pass takes 4 sweeps: the checks, rung 0 down, rung 0 up and the means.
    EXPECT_EQ(ReadSolveCopyReport(*batches).sweep_count, kSweepsOfThePass) << "load " << load_count;
    EXPECT_EQ(ReadSolveCopyReport(*batches).batch_loads, kSweepsOfThePass * batches->batch_count())
        << "load " << load_count;
    // Both layouts have the same room, so the arithmetic is the same: the bytes are the same, against the one piece,
    // against the other cut, and in a repeat of the call on the same buffers.
    EXPECT_TRUE(ToWordsOfValues(result) == ToWordsOfValues(expected)) << "against one piece, load " << load_count;
    if (!result_of_previous_cut.empty()) {
      EXPECT_TRUE(ToWordsOfValues(result) == ToWordsOfValues(result_of_previous_cut))
          << "against the previous cut, load " << load_count;
    }
    EXPECT_TRUE(ToWordsOfValues(pass.Apply(error)) == ToWordsOfValues(result)) << "repeat, load " << load_count;
    result_of_previous_cut = result;
    // The sealed blob's mean is removed in the batches too.
    double weighted = 0.0;
    for (std::size_t equation = 0; equation < count; ++equation) {
      const CellEquation& cell_equation = batched.arrays().cell_equations.data()[equation];
      if (cell_equation.blob_index == sealed_blob) {
        weighted += cell_equation.filled_volume * result[equation];
      }
    }
    EXPECT_NEAR(weighted / batched.equations.blobs[sealed_blob].filled_volume, 0.0, kTolerance * largest)
        << "load " << load_count;
  }
  return without_factor;
}

TEST(ApplyPressureLadder, InBatches_SameOutputAsOnePiece) {
  // Ample room: every blob has its factor, in one piece and in batches (the one-piece default room).
  const std::vector<std::uint32_t> ample = CheckSameOutput(kAmpleRoom, kAmpleRoom);
  ASSERT_EQ(ample.size(), kLoadCounts.size());
  for (const std::uint32_t without_factor : ample) {
    EXPECT_EQ(without_factor, 0U);
  }
  // The batched room, 2048 doubles, and the same room given to the one piece: the sealed blob (529 doubles) and the
  // drops (729 each) need 2716, so a blob beyond the room is solved by the weighted Jacobi pass alone, in both.
  const std::vector<std::uint32_t> limited = CheckSameOutput(0, kBatchedRoom);
  ASSERT_EQ(limited.size(), kLoadCounts.size());
  for (const std::uint32_t without_factor : limited) {
    EXPECT_GE(without_factor, 1U);
  }
}

TEST(ApplyPressureLadder, InBatches_SymmetricAndPositive) {
  auto test_grid = BuildTallBoxGrid(RunOn::kCpu, kCellWidth, kColumnCells);
  ASSERT_TRUE(test_grid.has_value());
  const grid::StaggeredGrid& staggered_grid = test_grid->grid;
  const std::uint32_t layer_blocks = CountBlocksInLargestLayer(staggered_grid);
  for (const std::uint32_t load_count : kLoadCounts) {
    Prepared batched;
    ASSERT_TRUE(BuildPrepared(
        staggered_grid,
        0,
        load_count * layer_blocks,
        ComputeIsInSealedBlobAndDrops,
        ApplyClosedPiecesAcrossLid,
        batched
    ));
    ASSERT_TRUE(BuildPressureLadder(batched.equations, nullptr, batched.buffers()).has_value());
    ASSERT_GE(batched.arrays().built_ladder.blobs_without_direct_solve, 1U);
    Pass pass;
    ASSERT_TRUE(BuildPass(staggered_grid, batched, pass));
    const std::size_t count = batched.equations.equation_count;
    for (std::uint64_t seed = 1; seed <= 5; ++seed) {
      const std::vector<double> first = BuildRandomVector(count, 10 * seed);
      const std::vector<double> second = BuildRandomVector(count, (10 * seed) + 1);
      const std::vector<double> of_first = pass.Apply(first);
      const std::vector<double> of_second = pass.Apply(second);
      ASSERT_EQ(of_first.size(), count);
      ASSERT_EQ(of_second.size(), count);
      const double first_dot_of_second = ComputeDot(first, of_second);
      const double second_dot_of_first = ComputeDot(second, of_first);
      const double largest = std::sqrt(ComputeDot(first, first) * ComputeDot(of_second, of_second));
      EXPECT_NEAR(first_dot_of_second, second_dot_of_first, kTolerance * largest)
          << "load " << load_count << ", seed " << seed;
      EXPECT_GT(ComputeDot(first, of_first), 0.0) << "load " << load_count << ", seed " << seed;
      EXPECT_GT(ComputeDot(second, of_second), 0.0) << "load " << load_count << ", seed " << seed;
    }
  }
}

// ---- Failures of the batched layout ----

constexpr double kSentinel = 7.0;  // Pa. What the output of a failed pass must still hold.
constexpr std::uint32_t kCellPlacesInBlock = 64;
constexpr std::uint32_t kFacePlacesInBlock = 240;

// The load count of the failure tests: 8 batches.
constexpr std::uint32_t kLaterBatchLoad = kLoadCounts[0];

// Builds the scene of the two blobs in the batched layout (`kLaterBatchLoad` times the largest layer) and its
// equations.
bool BuildBatchedTwoBlobs(const grid::StaggeredGrid& staggered_grid, Prepared& batched) {
  const bool is_built = BuildPrepared(
      staggered_grid,
      kBatchedRoom,
      kLaterBatchLoad * CountBlocksInLargestLayer(staggered_grid),
      ComputeIsInTwoBlobs,
      {},
      batched
  );
  EXPECT_TRUE(is_built);
  return is_built;
}

// The one-piece form of the same scene and its equations.
bool BuildOnePieceTwoBlobs(const grid::StaggeredGrid& staggered_grid, Prepared& one_piece) {
  const bool is_built = BuildPrepared(staggered_grid, kBatchedRoom, 0, ComputeIsInTwoBlobs, {}, one_piece);
  EXPECT_TRUE(is_built);
  return is_built;
}

// Whether the block of `place` (a cell place or a face place, with `places_in_block` places for each block) lies in a
// batch after the first one.
bool ComputeIsInLaterBatch(const Prepared& batched, std::uint32_t place, std::uint32_t places_in_block) {
  const SolveBatches* batches = FindSolveBatches(batched.buffers());
  return place / places_in_block >= batches->range(1).first_block;
}

// What a failed Apply leaves: its result and whether every cell place of the output still holds the sentinel bytes.
struct FailedApply {
  std::expected<void, PressureFailure> result;
  bool is_output_unchanged = false;
};

// Applies the ladder of `pass` to a volume error of 0 everywhere, but `error_at_cell` at `bad_cell` (when it is not
// the empty cell place), over an output that holds the sentinel.
FailedApply ApplyWithOneErrorOverSentinel(Pass& pass, grid::CellPlaceIndex bad_cell, double error_at_cell) {
  for (std::uint32_t place = 0; place < kMaxCells; ++place) {
    pass.input->values.data()[place] = 0.0;
    pass.output->values.data()[place] = kSentinel;
  }
  if (bad_cell.value != grid::kNoIndex) {
    pass.input->values.data()[bad_cell.value] = error_at_cell;
  }
  FailedApply failed;
  failed.result = ApplyPressureLadder(*pass.equations, pass.input->values, pass.output->values, *pass.buffers);
  failed.is_output_unchanged = true;
  for (std::uint32_t place = 0; place < kMaxCells; ++place) {
    failed.is_output_unchanged =
        failed.is_output_unchanged && ToWord(pass.output->values.data()[place]) == ToWord(kSentinel);
  }
  return failed;
}

// A volume error that is not finite in the cell of the last equation, which lies in a later batch, fails with the
// failure of the pass in one piece: the same error, cell and value. The output keeps the sentinel bytes in both.
TEST(ApplyPressureLadder, InBatches_FailureInALaterBatchIsTheOnePieceFailure) {
  auto test_grid = BuildTallBoxGrid(RunOn::kCpu, kCellWidth, kColumnCells);
  ASSERT_TRUE(test_grid.has_value());
  const grid::StaggeredGrid& staggered_grid = test_grid->grid;
  Prepared one_piece;
  Prepared batched;
  ASSERT_TRUE(BuildOnePieceTwoBlobs(staggered_grid, one_piece));
  ASSERT_TRUE(BuildBatchedTwoBlobs(staggered_grid, batched));
  ASSERT_TRUE(BuildPressureLadder(one_piece.equations, nullptr, one_piece.buffers()).has_value());
  ASSERT_TRUE(BuildPressureLadder(batched.equations, nullptr, batched.buffers()).has_value());
  const grid::CellPlaceIndex bad_cell =
      batched.arrays().cell_equations.data()[batched.equations.equation_count - 1].cell_index;
  ASSERT_TRUE(ComputeIsInLaterBatch(batched, bad_cell.value, kCellPlacesInBlock));
  Pass one_piece_pass;
  Pass batched_pass;
  ASSERT_TRUE(BuildPass(staggered_grid, one_piece, one_piece_pass));
  ASSERT_TRUE(BuildPass(staggered_grid, batched, batched_pass));
  const double not_finite = std::numeric_limits<double>::quiet_NaN();

  const FailedApply expected = ApplyWithOneErrorOverSentinel(one_piece_pass, bad_cell, not_finite);
  const FailedApply actual = ApplyWithOneErrorOverSentinel(batched_pass, bad_cell, not_finite);

  ASSERT_FALSE(expected.result.has_value());
  ASSERT_FALSE(actual.result.has_value());
  EXPECT_EQ(expected.result.error().error, PressureError::kBadInput);
  EXPECT_EQ(actual.result.error().error, expected.result.error().error);
  EXPECT_EQ(actual.result.error().cell_index.value, bad_cell.value);
  EXPECT_EQ(actual.result.error().cell_index.value, expected.result.error().cell_index.value);
  EXPECT_TRUE(std::isnan(expected.result.error().magnitude));
  EXPECT_TRUE(std::isnan(actual.result.error().magnitude));
  EXPECT_TRUE(expected.is_output_unchanged);
  EXPECT_TRUE(actual.is_output_unchanged);
  // The same buffers pass once the error is finite again.
  EXPECT_TRUE(ApplyWithOneErrorOverSentinel(batched_pass, bad_cell, 1.0).result.has_value());
}

// A scale of 2 (outside 0..1) on the last connection, which lies in a later batch, fails with the failure of the build
// in one piece: kBadInput at the same face piece with the same value. The batched buffers hold no ladder after it.
TEST(BuildPressureLadder, InBatches_FailureInALaterBatchIsTheOnePieceFailure) {
  auto test_grid = BuildTallBoxGrid(RunOn::kCpu, kCellWidth, kColumnCells);
  ASSERT_TRUE(test_grid.has_value());
  const grid::StaggeredGrid& staggered_grid = test_grid->grid;
  Prepared one_piece;
  Prepared batched;
  ASSERT_TRUE(BuildOnePieceTwoBlobs(staggered_grid, one_piece));
  ASSERT_TRUE(BuildBatchedTwoBlobs(staggered_grid, batched));
  ASSERT_GT(batched.equations.connection_count, 0U);
  const grid::FacePlaceIndex bad_face =
      batched.arrays().connections.data()[batched.equations.connection_count - 1].face_piece_index;
  ASSERT_TRUE(ComputeIsInLaterBatch(batched, bad_face.value, kFacePlacesInBlock));
  constexpr double kScaleOutOfRange = 2.0;
  auto scale = BuildHeldFaceValues<double>(staggered_grid, 1.0);
  ASSERT_TRUE(scale.has_value());
  scale->values.data()[bad_face.value] = kScaleOutOfRange;

  const std::expected<int, PressureFailure> expected =
      BuildPressureLadder(one_piece.equations, &scale->values, one_piece.buffers());
  const std::expected<int, PressureFailure> actual =
      BuildPressureLadder(batched.equations, &scale->values, batched.buffers());

  ASSERT_FALSE(expected.has_value());
  ASSERT_FALSE(actual.has_value());
  EXPECT_EQ(expected.error().error, PressureError::kBadInput);
  EXPECT_EQ(actual.error().error, expected.error().error);
  EXPECT_EQ(actual.error().face_piece_index.value, bad_face.value);
  EXPECT_EQ(actual.error().face_piece_index.value, expected.error().face_piece_index.value);
  EXPECT_EQ(actual.error().magnitude, kScaleOutOfRange);
  EXPECT_EQ(actual.error().magnitude, expected.error().magnitude);
  EXPECT_EQ(batched.arrays().built_ladder.equations_build_number, 0U);
  // The same buffers build once the scale is in range again.
  scale->values.data()[bad_face.value] = 1.0;
  EXPECT_TRUE(BuildPressureLadder(batched.equations, &scale->values, batched.buffers()).has_value());
}

// How the batches of a scene are spoiled for the checks of the batched calls.
enum class Spoil : std::uint8_t {
  kNeverCut,
  kAnotherGridVersion,
  kShortAirPocketKeys,
};

// The grid a spoil needs besides the scene's: a grid of more blocks than the buffers hold for kNeverCut, a grid of one
// cell with the grid version 2 for kAnotherGridVersion. Empty when the failed expectation says the grid did not build.
std::optional<grid::TestGrid> BuildGridOfSpoil(Spoil spoil) {
  if (spoil == Spoil::kShortAirPocketKeys) {
    return std::nullopt;
  }
  std::expected<grid::TestGrid, grid::GridFailure> built = [&]() -> std::expected<grid::TestGrid, grid::GridFailure> {
    if (spoil == Spoil::kNeverCut) {
      return BuildTallBoxGrid(RunOn::kCpu, kCellWidth, {.x = 8, .y = 8, .z = 64});
    }
    const grid::GridFrame frame = {.origin = {}, .biggest_cell_width = 0.05, .size_level_count = 1};
    const std::array<grid::CellId, 1> cells = {grid::ToCellId(grid::SizeLevel{0}, {.x = 0, .y = 0, .z = 0})};
    return grid::BuildTestGrid({.frame = frame, .active_cells = cells, .version = {2}});
  }();
  EXPECT_TRUE(built.has_value());
  if (!built.has_value()) {
    return std::nullopt;
  }
  return std::move(*built);
}

// Spoils the batches of `batched` as `spoil` says, with `other_grid` from BuildGridOfSpoil. False when a step failed
// that the test needs to succeed (or, for kNeverCut, did not fail).
bool ApplySpoil(Spoil spoil, const std::optional<grid::TestGrid>& other_grid, Prepared& batched) {
  if (spoil == Spoil::kShortAirPocketKeys) {
    std::expected<Buffer<std::uint64_t>, BufferError> keys = BuildBuffer<std::uint64_t>(RunOn::kCpu, kMaxCells - 1);
    EXPECT_TRUE(keys.has_value());
    if (!keys.has_value()) {
      return false;
    }
    ToPressureArrays(batched.buffers()).air_pocket_keys = std::move(*keys);
    return true;
  }
  if (!other_grid.has_value()) {
    return false;
  }
  const std::expected<void, PressureFailure> cut =
      ApplySolveBatches(other_grid->grid, *FindMutableSolveBatches(batched.buffers()));
  if (spoil == Spoil::kNeverCut) {
    // More blocks than the buffers were built for: the cut fails and leaves the batches bound to no grid.
    EXPECT_FALSE(cut.has_value());
    return !cut.has_value();
  }
  EXPECT_TRUE(cut.has_value());
  EXPECT_EQ(FindSolveBatches(batched.buffers())->bound_grid_version().value, 2U);
  return cut.has_value();
}

// Both calls on batched buffers whose batches were spoiled as `spoil` says give `expected_error`, with
// `expected_magnitude` when it is given, and change nothing: BuildPressureLadder leaves no ladder and
// ApplyPressureLadder leaves its output as it was.
void CheckBothCallsFailWith(Spoil spoil, PressureError expected_error, std::optional<double> expected_magnitude) {
  auto test_grid = BuildTallBoxGrid(RunOn::kCpu, kCellWidth, kColumnCells);
  ASSERT_TRUE(test_grid.has_value());
  const grid::StaggeredGrid& staggered_grid = test_grid->grid;
  const std::optional<grid::TestGrid> other_grid = BuildGridOfSpoil(spoil);
  {
    Prepared batched;
    ASSERT_TRUE(BuildBatchedTwoBlobs(staggered_grid, batched));
    ASSERT_TRUE(ApplySpoil(spoil, other_grid, batched));
    const std::expected<int, PressureFailure> built =
        BuildPressureLadder(batched.equations, nullptr, batched.buffers());
    ASSERT_FALSE(built.has_value());
    EXPECT_EQ(built.error().error, expected_error) << "build";
    if (expected_magnitude.has_value()) {
      EXPECT_EQ(built.error().magnitude, *expected_magnitude) << "build";
    }
    EXPECT_EQ(batched.arrays().built_ladder.equations_build_number, 0U);
  }
  {
    Prepared batched;
    ASSERT_TRUE(BuildBatchedTwoBlobs(staggered_grid, batched));
    ASSERT_TRUE(BuildPressureLadder(batched.equations, nullptr, batched.buffers()).has_value());
    Pass pass;
    ASSERT_TRUE(BuildPass(staggered_grid, batched, pass));
    ASSERT_TRUE(ApplySpoil(spoil, other_grid, batched));
    const FailedApply applied = ApplyWithOneErrorOverSentinel(pass, {.value = grid::kNoIndex}, 0.0);
    ASSERT_FALSE(applied.result.has_value());
    EXPECT_EQ(applied.result.error().error, expected_error) << "apply";
    if (expected_magnitude.has_value()) {
      EXPECT_EQ(applied.result.error().magnitude, *expected_magnitude) << "apply";
    }
    EXPECT_TRUE(applied.is_output_unchanged);
  }
}

// Batches that were never cut (the last cut failed) give kWrongStageOrder, as the equations do.
TEST(BuildPressureLadder, InBatches_BatchesNeverCut_IsWrongStageOrder) {
  CheckBothCallsFailWith(Spoil::kNeverCut, PressureError::kWrongStageOrder, std::nullopt);
}

// Batches cut for a grid of version 2 give kWrongGridVersion for the scene's grid of version 1; the magnitude is the
// cell blocks of the buffers' grid.
TEST(BuildPressureLadder, InBatches_BatchesOfAnotherGridVersionAreWrongGridVersion) {
  CheckBothCallsFailWith(Spoil::kAnotherGridVersion, PressureError::kWrongGridVersion, static_cast<double>(kBlocks));
}

// An air_pocket_keys shorter than the grid's cell places gives kBadInput, with the cell places as magnitude.
TEST(BuildPressureLadder, InBatches_ShortAirPocketKeys_IsBadInput) {
  CheckBothCallsFailWith(Spoil::kShortAirPocketKeys, PressureError::kBadInput, static_cast<double>(kMaxCells));
}

// ---- A grid of two size levels ----

constexpr grid::CellCoord kMixedBigCells = {.x = 4, .y = 4, .z = 32};
constexpr double kMixedHeightOffset = 1.0;  // m.
constexpr std::uint32_t kMixedFaceRoom = 64;  // Blocking-material faces the buffers hold.
constexpr double kMixedFaceMass = 0.0375;  // kg.
constexpr std::uint32_t kMixedBlocks = 14;
constexpr std::uint32_t kMixedBatchedRoom = 4 * kMixedBlocks * kCellPlacesInBlock;  // Doubles of factors, both layouts.
constexpr std::array<std::uint32_t, 2> kMixedLoadedBlocks = {7, 10};

// The mixed-size scene of the equation tests (a column of 4 x 4 x 32 big cells of 0.1 m with the height offset 1: 14
// cell blocks in layers of 2, the small cells of 0.05 m of the split box in the middle) with its blocking-material
// faces, in one piece (`loaded_blocks` 0) or batched, and its equations.
struct MixedLadder {
  std::unique_ptr<EquationScene> scene;
  std::vector<BlockingMaterialFace> faces;
  PressureEquations equations;

  [[nodiscard]] PressureBuffers& buffers() const {
    return *scene->held.buffers;
  }
  [[nodiscard]] const PressureArrays& arrays() const {
    return ToPressureArrays(*scene->held.buffers);
  }
};

bool BuildMixedLadder(std::uint32_t loaded_blocks, MixedLadder& mixed) {
  std::expected<std::unique_ptr<EquationScene>, PressureFailure> built = BuildMixedSizeScene(
      RunOn::kCpu,
      kMixedBigCells,
      kMixedHeightOffset,
      {.max_blocking_material_faces = kMixedFaceRoom,
       .max_loaded_blocks = loaded_blocks,
       .max_direct_solve_values = kMixedBatchedRoom}
  );
  EXPECT_TRUE(built.has_value());
  if (!built.has_value()) {
    return false;
  }
  mixed.scene = std::move(*built);
  mixed.faces =
      BuildBlockingMaterialFacesForTest(mixed.scene->test_grid.grid, mixed.scene->geometry, kMixedFaceMass, 0.0);
  EquationInputs inputs = mixed.scene->inputs();
  inputs.blocking_material_faces = std::span<const BlockingMaterialFace>(mixed.faces);
  const std::expected<PressureEquations, PressureFailure> equations = BuildPressureEquations(inputs, mixed.buffers());
  EXPECT_TRUE(equations.has_value());
  if (!equations.has_value()) {
    return false;
  }
  mixed.equations = *equations;
  return true;
}

// The connections with equations at both ends whose two cells lie in blocks of different size levels: a size step. How
// many lie inside one batch's range and how many join two batches (across a batch border).
struct SizeStepConnections {
  std::uint32_t within_a_batch = 0;
  std::uint32_t across_a_batch_border = 0;
};

SizeStepConnections ComputeSizeStepConnections(const MixedLadder& mixed) {
  const grid::GridTables tables = mixed.scene->test_grid.grid.tables(RunOn::kCpu);
  const SolveBatches* batches = FindSolveBatches(mixed.buffers());
  const auto batch_of_block = [&](std::uint32_t block) {
    for (std::uint32_t batch = 0; batch < batches->batch_count(); ++batch) {
      const grid::CellBlockRange range = batches->range(batch);
      if (block >= range.first_block && block < range.first_block + range.block_count) {
        return batch;
      }
    }
    return batches->batch_count();
  };
  const PressureArrays& arrays = mixed.arrays();
  SizeStepConnections count;
  for (std::uint32_t connection = 0; connection < mixed.equations.connection_count; ++connection) {
    const CellConnection& entry = arrays.connections.data()[connection];
    if (entry.equation_low == kNoEquation || entry.equation_high == kNoEquation) {
      continue;
    }
    const std::uint32_t low_block =
        arrays.cell_equations.data()[entry.equation_low].cell_index.value / kCellPlacesInBlock;
    const std::uint32_t high_block =
        arrays.cell_equations.data()[entry.equation_high].cell_index.value / kCellPlacesInBlock;
    const bool is_size_step = grid::ToSizeLevel(tables, grid::CellBlockIndex{low_block})
        != grid::ToSizeLevel(tables, grid::CellBlockIndex{high_block});
    if (!is_size_step) {
      continue;
    }
    if (batch_of_block(low_block) != batch_of_block(high_block)) {
      ++count.across_a_batch_border;
    } else {
      ++count.within_a_batch;
    }
  }
  return count;
}

// The ladder and the pass on the mixed-size scene in the batched layout, cut at 7 and at 10 blocks, are the bytes of
// the ones in one piece. The grid has two size levels and blocking-material faces. The cut of 7 loaded blocks (batches
// of 1 block) has size steps across its batch borders and the cut of 10 (batches of 8 and 6 blocks) has them inside
// its batches, which the test checks.
TEST(BuildPressureLadder, InBatches_SameRungsOnTwoSizeLevels) {
  MixedLadder one_piece;
  ASSERT_TRUE(BuildMixedLadder(0, one_piece));
  ASSERT_EQ(one_piece.scene->test_grid.grid.counts().cell_blocks, kMixedBlocks);
  ASSERT_GT(one_piece.equations.blocking_material_face_count, 0U);
  const std::expected<int, PressureFailure> expected_rungs =
      BuildPressureLadder(one_piece.equations, nullptr, one_piece.buffers());
  ASSERT_TRUE(expected_rungs.has_value());
  ASSERT_GE(*expected_rungs, 2);
  const LadderWords expected = ToLadderWords(one_piece.arrays());
  const std::vector<double> error = BuildRandomVector(one_piece.equations.equation_count, 43);
  Pass one_piece_pass;
  ASSERT_TRUE(
      BuildPassOfEquations(one_piece.scene->test_grid.grid, one_piece.equations, one_piece.buffers(), one_piece_pass)
  );
  const std::vector<double> expected_result = one_piece_pass.Apply(error);
  ASSERT_EQ(expected_result.size(), error.size());

  for (const std::uint32_t loaded_blocks : kMixedLoadedBlocks) {
    MixedLadder batched;
    ASSERT_TRUE(BuildMixedLadder(loaded_blocks, batched)) << "loaded blocks " << loaded_blocks;
    ASSERT_GE(FindSolveBatches(batched.buffers())->batch_count(), 2U) << "loaded blocks " << loaded_blocks;
    // Both cuts hold size steps; the cut of 1 block for each batch (7 loaded blocks) has them across its borders.
    const SizeStepConnections steps = ComputeSizeStepConnections(batched);
    EXPECT_GT(steps.within_a_batch + steps.across_a_batch_border, 0U) << "loaded blocks " << loaded_blocks;
    if (loaded_blocks == kMixedLoadedBlocks[0]) {
      EXPECT_GT(steps.across_a_batch_border, 0U) << "loaded blocks " << loaded_blocks;
    }

    const std::expected<int, PressureFailure> rungs =
        BuildPressureLadder(batched.equations, nullptr, batched.buffers());

    ASSERT_TRUE(rungs.has_value()) << "loaded blocks " << loaded_blocks;
    EXPECT_EQ(*rungs, *expected_rungs) << "loaded blocks " << loaded_blocks;
    CheckSameLadder(expected, ToLadderWords(batched.arrays()), loaded_blocks);
    Pass pass;
    ASSERT_TRUE(BuildPassOfEquations(batched.scene->test_grid.grid, batched.equations, batched.buffers(), pass));
    const std::vector<double> result = pass.Apply(error);
    EXPECT_TRUE(ToWordsOfValues(result) == ToWordsOfValues(expected_result)) << "pass, loaded blocks " << loaded_blocks;
  }
}

// NOLINTEND(readability-function-cognitive-complexity, bugprone-unchecked-optional-access,
// bugprone-easily-swappable-parameters)

}  // namespace
}  // namespace fluidity::pressure
