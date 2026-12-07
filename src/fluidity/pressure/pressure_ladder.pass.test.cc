// One pass down and up the pressure ladder: the exact solve of a small blob, the removal of a sealed blob's input
// total and mean, symmetry, positivity, the order of the calls and the failures. Unit tests of ApplyPressureLadder on
// liquid scenes written by rule.

#include "fluidity/pressure/pressure_ladder.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <memory>
#include <random>
#include <utility>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/memory_count.h"
#include "fluidity/base/run_memory.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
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
#include "fluidity/pressure/pressure_ladder_steps.h"
#include "fluidity/pressure/testing/held_values.h"
#include "fluidity/pressure/testing/ladder_scenes.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

// clang-tidy: a test expands one branch for each EXPECT_ macro, so a loop of checks counts as complex.
// NOLINTBEGIN(readability-function-cognitive-complexity)

constexpr double kTolerance = 1e-12;  // Relative.
constexpr double kCellWidth = 0.1;  // m, the cells of the box scenes.

// A scene with its equations built.
struct Prepared {
  std::unique_ptr<LadderScene> scene;
  PressureEquations equations;

  [[nodiscard]] PressureBuffers& buffers() const {
    return *scene->held.buffers;
  }
  [[nodiscard]] const PressureArrays& arrays() const {
    return ToPressureArrays(*scene->held.buffers);
  }
  [[nodiscard]] const BuiltLadder& ladder() const {
    return arrays().built_ladder;
  }
};

// Builds the scene of `rule` on `staggered_grid` and its equations. False, with a failed expectation, when either
// fails.
bool BuildPrepared(
    const grid::StaggeredGrid& staggered_grid,
    std::uint32_t max_direct_solve_values,
    const LiquidRule& rule,
    Prepared& prepared
) {
  const BufferSizes sizes = BuildLadderBufferSizes(staggered_grid.counts().cell_blocks, max_direct_solve_values);
  prepared.scene = BuildLadderScene(staggered_grid, sizes, rule);
  EXPECT_NE(prepared.scene, nullptr);
  if (prepared.scene == nullptr) {
    return false;
  }
  auto equations = BuildPressureEquations(prepared.scene->inputs(), *prepared.scene->held.buffers);
  EXPECT_TRUE(equations.has_value());
  if (!equations.has_value()) {
    return false;
  }
  prepared.equations = *equations;
  return true;
}

bool ComputeIsAllLiquid(grid::CellId /*cell*/, Vec3 /*centre*/) {
  return true;
}

// The seed of a random generator, a type of its own so that it is not mixed up with a count.
struct Seed {
  std::uint64_t value = 0;
};

// A scale of each face place, held with the memory it lives in.
struct ScaleHolder {
  std::unique_ptr<RunMemory> memory;
  grid::FaceValues<double> values;
};

// Builds a scale of `lowest` to 1 at every face place, from a generator seeded with `seed`; `lowest` 1 gives all 1.
bool BuildScale(const grid::StaggeredGrid& staggered_grid, double lowest, Seed seed, ScaleHolder& holder) {
  const std::size_t face_place_count = std::size_t{staggered_grid.counts().cell_blocks} * 240U;
  const std::size_t bytes = ComputeRunMemoryPieceBytes(face_place_count * sizeof(double));
  std::expected<RunMemory, BufferError> memory = BuildRunMemory(RunOn::kCpu, bytes);
  EXPECT_TRUE(memory.has_value());
  if (!memory.has_value()) {
    return false;
  }
  holder.memory = std::make_unique<RunMemory>(std::move(*memory));
  auto values = grid::BuildFaceValues<double>(staggered_grid, *holder.memory);
  EXPECT_TRUE(values.has_value());
  if (!values.has_value()) {
    return false;
  }
  holder.values = std::move(*values);
  std::mt19937_64 generator(seed.value);
  std::uniform_real_distribution<double> distribution(lowest, 1.0);
  for (std::size_t place = 0; place < face_place_count; ++place) {
    holder.values.data()[place] = lowest >= 1.0 ? 1.0 : distribution(generator);
  }
  return true;
}

// The equations of rung 0 applied to a vector by equation (the scale of the ladder in the weights): the squeeze
// allowance and the weight of every connection times the value, less the weight of each connection between two
// equations times the value at the other end.
std::vector<double>
ApplyRungZero(const PressureArrays& arrays, const double* scale, const std::vector<double>& values) {
  std::vector<double> result(values.size());
  for (std::size_t equation = 0; equation < values.size(); ++equation) {
    result[equation] = arrays.cell_equations.data()[equation].squeeze_allowance * values[equation];
  }
  for (std::uint32_t index = 0; index < arrays.equation_arrays.connection_count; ++index) {
    const CellConnection& connection = arrays.connections.data()[index];
    const double weight =
        connection.flow_per_pressure * (scale == nullptr ? 1.0 : scale[connection.face_piece_index.value]);
    if (connection.equation_low != kNoEquation) {
      result[connection.equation_low] += weight * values[connection.equation_low];
    }
    if (connection.equation_high != kNoEquation) {
      result[connection.equation_high] += weight * values[connection.equation_high];
    }
    if (connection.equation_low != kNoEquation && connection.equation_high != kNoEquation) {
      result[connection.equation_low] -= weight * values[connection.equation_high];
      result[connection.equation_high] -= weight * values[connection.equation_low];
    }
  }
  return result;
}

// The values of a cell array at the cells of the equations, by equation.
std::vector<double> ReadByEquation(const PressureArrays& arrays, const grid::CellValues<double>& values) {
  std::vector<double> by_equation(arrays.equation_arrays.equation_count);
  for (std::size_t equation = 0; equation < by_equation.size(); ++equation) {
    by_equation[equation] = values.data()[arrays.cell_equations.data()[equation].cell_index.value];
  }
  return by_equation;
}

// Writes `by_equation` to the cells of the equations of a cell array, and `rest` to every other cell place.
void WriteByEquation(
    const PressureArrays& arrays,
    const std::vector<double>& by_equation,
    double rest,
    grid::CellValues<double>& values
) {
  const std::size_t place_count = std::size_t{arrays.equation_arrays.cell_block_count} * 64U;
  for (std::size_t place = 0; place < place_count; ++place) {
    values.data()[place] = rest;
  }
  for (std::size_t equation = 0; equation < by_equation.size(); ++equation) {
    values.data()[arrays.cell_equations.data()[equation].cell_index.value] = by_equation[equation];
  }
}

std::vector<double> BuildRandomVector(std::size_t count, Seed seed) {
  std::mt19937_64 generator(seed.value);
  std::uniform_real_distribution<double> distribution(-1.0, 1.0);
  std::vector<double> values(count);
  for (double& value : values) {
    value = distribution(generator);
  }
  return values;
}

double ComputeDot(const std::vector<double>& left, const std::vector<double>& right) {
  double sum = 0.0;
  for (std::size_t index = 0; index < left.size(); ++index) {
    sum += left[index] * right[index];
  }
  return sum;
}

double ComputeNorm(const std::vector<double>& values) {
  return std::sqrt(ComputeDot(values, values));
}

double FindLargestMagnitude(const std::vector<double>& values) {
  double largest = 0.0;
  for (const double value : values) {
    largest = std::max(largest, std::abs(value));
  }
  return largest;
}

// What a test needs to call the pass: the two cell arrays, held with their memory, and a function that applies the pass
// to a vector by equation.
struct Pass {
  const Prepared* prepared = nullptr;
  std::unique_ptr<HeldCellValues<double>> input;
  std::unique_ptr<HeldCellValues<double>> output;

  // Applies the ladder to `error` (by equation); the result by equation, empty when the pass failed.
  [[nodiscard]] std::vector<double> Apply(const std::vector<double>& error) const {
    WriteByEquation(prepared->arrays(), error, 0.0, input->values);
    const auto applied = ApplyPressureLadder(prepared->equations, input->values, output->values, prepared->buffers());
    EXPECT_TRUE(applied.has_value());
    if (!applied.has_value()) {
      return {};
    }
    return ReadByEquation(prepared->arrays(), output->values);
  }
};

bool BuildPass(const grid::StaggeredGrid& staggered_grid, const Prepared& prepared, Pass& pass) {
  pass.prepared = &prepared;
  auto input = BuildHeldCellValues<double>(staggered_grid, 0.0);
  auto output = BuildHeldCellValues<double>(staggered_grid, 0.0);
  EXPECT_TRUE(input.has_value() && output.has_value());
  if (!input.has_value() || !output.has_value()) {
    return false;
  }
  pass.input = std::make_unique<HeldCellValues<double>>(std::move(*input));
  pass.output = std::make_unique<HeldCellValues<double>>(std::move(*output));
  return true;
}

// Closes the pieces between the cells whose centres are below `plane` and the cells above it, on the x axis.
void ApplyClosedPiecesAcrossPlane(const grid::StaggeredGrid& staggered_grid, double plane, LadderScene& scene) {
  const grid::GridTables tables = staggered_grid.tables(RunOn::kCpu);
  for (std::uint32_t place = 0; place < staggered_grid.counts().cell_blocks * 240U; ++place) {
    if (tables.face_piece_kinds[place] != grid::FacePieceKind::kBetweenCells) {
      continue;
    }
    const grid::FacePlaceIndex face{place};
    const Vec3 low_centre = grid::ComputeCellCenter(tables, grid::FindCellLow(tables, face));
    const Vec3 high_centre = grid::ComputeCellCenter(tables, grid::FindCellHigh(tables, face));
    if (low_centre.x < plane && high_centre.x > plane) {
      scene.snapshot.stored->face_pieces.data()[place] = FacePieceGeometry{};
    }
  }
}

// The scene with two sizes of cell, a sealed blob and an open blob, both of more than 32 cells: big cells of 0.1 m, 8 x
// 4 x 4 of them, the ones in [0.2, 0.6) x [0.1, 0.3) x [0.1, 0.3) split into small cells of 0.05 m. Liquid where the
// centre has x below 0.3 m (76 cells, the pieces across x = 0.3 m closed, so no air touches it: sealed) or above 0.5 m
// (76 cells, touching air at x = 0.5 m: open).
struct MixedScene {
  std::unique_ptr<grid::TestGrid> test_grid;
  Prepared prepared;
  std::uint32_t sealed_blob = 0;  // The blob index of the sealed blob.
  std::uint32_t open_blob = 0;  // The blob index of the open blob.
};

bool BuildMixedScene(MixedScene& mixed) {
  const contact::DomainBox split_box = {
      .low_corner = {.x = 0.2, .y = 0.1, .z = 0.1},
      .high_corner = {.x = 0.6, .y = 0.3, .z = 0.3},
  };
  auto test_grid = BuildTwoLevelGrid(RunOn::kCpu, {}, 0.05, {.x = 8, .y = 4, .z = 4}, split_box);
  EXPECT_TRUE(test_grid.has_value());
  if (!test_grid.has_value()) {
    return false;
  }
  mixed.test_grid = std::make_unique<grid::TestGrid>(std::move(*test_grid));
  const grid::StaggeredGrid& staggered_grid = mixed.test_grid->grid;
  const BufferSizes sizes = BuildLadderBufferSizes(staggered_grid.counts().cell_blocks, 0);
  mixed.prepared.scene = BuildLadderScene(staggered_grid, sizes, [](grid::CellId /*cell*/, Vec3 centre) {
    return centre.x < 0.3 || centre.x > 0.5;
  });
  EXPECT_NE(mixed.prepared.scene, nullptr);
  if (mixed.prepared.scene == nullptr) {
    return false;
  }
  ApplyClosedPiecesAcrossPlane(staggered_grid, 0.3, *mixed.prepared.scene);
  auto equations = BuildPressureEquations(mixed.prepared.scene->inputs(), *mixed.prepared.scene->held.buffers);
  EXPECT_TRUE(equations.has_value());
  if (!equations.has_value()) {
    return false;
  }
  mixed.prepared.equations = *equations;
  EXPECT_EQ(equations->blobs.size(), 2U);
  if (equations->blobs.size() != 2U) {
    return false;
  }
  const bool is_first_sealed = equations->blobs[0].blob_class == BlobClass::kSealed;
  mixed.sealed_blob = is_first_sealed ? 0U : 1U;
  mixed.open_blob = is_first_sealed ? 1U : 0U;
  EXPECT_EQ(equations->blobs[mixed.sealed_blob].blob_class, BlobClass::kSealed);
  EXPECT_EQ(equations->blobs[mixed.open_blob].blob_class, BlobClass::kHasReferencePressure);
  return equations->blobs[mixed.sealed_blob].blob_class == BlobClass::kSealed
      && equations->blobs[mixed.open_blob].blob_class == BlobClass::kHasReferencePressure;
}

// The volume-weighted mean of the values (by equation) of blob `blob_index`.
double ComputeMeanOfBlobValues(const Prepared& prepared, const std::vector<double>& values, std::uint32_t blob_index) {
  double weighted = 0.0;
  for (std::size_t equation = 0; equation < values.size(); ++equation) {
    const CellEquation& cell_equation = prepared.arrays().cell_equations.data()[equation];
    if (cell_equation.blob_index == blob_index) {
      weighted += cell_equation.filled_volume * values[equation];
    }
  }
  return weighted / prepared.equations.blobs[blob_index].filled_volume;
}

// `values` by equation with every equation not in blob `blob_index` set to 0.
std::vector<double>
BuildVectorOfBlob(const Prepared& prepared, const std::vector<double>& values, std::uint32_t blob_index) {
  std::vector<double> kept = values;
  for (std::size_t equation = 0; equation < kept.size(); ++equation) {
    if (prepared.arrays().cell_equations.data()[equation].blob_index != blob_index) {
      kept[equation] = 0.0;
    }
  }
  return kept;
}

// ---- The steps of one cell and one blob ----

TEST(ApplyCholeskySolveInPlace, FactorOfTwoByTwo_GivesTheHandSolution) {
  // A = {{4, 2}, {2, 5}} has the factor {{2, 0}, {1, 2}}; A x = {4, 7} gives x = {0.375, 1.25}.
  const std::array<double, 4> factor = {2.0, 0.0, 1.0, 2.0};
  std::array<double, 2> values = {4.0, 7.0};
  ApplyCholeskySolveInPlace(factor.data(), 2, values.data());
  EXPECT_DOUBLE_EQ(values[0], 0.375);
  EXPECT_DOUBLE_EQ(values[1], 1.25);
}

TEST(ComputeJacobiDownCorrection, ErrorOverDiagonal_IsTwoThirdsOfTheStep) {
  EXPECT_NEAR(ComputeJacobiDownCorrection(3e-6, 2e-8), 100.0, 1e-12);
}

TEST(ComputeJacobiUpCorrection, RemainingErrorOverDiagonal_IsAddedWithTwoThirds) {
  EXPECT_NEAR(ComputeJacobiUpCorrection(100.0, 3e-6, 2.7e-6, 2e-8), 110.0, 1e-9);
}

TEST(ComputeErrorLessTotalShare, ErrorsOfASealedBlob_AddToZero) {
  // Errors 1, 2 and 6 m3/s in cells of 1, 1 and 2 m3: the total is 9 and 2.25 per m3.
  const double first = ComputeErrorLessTotalShare(1.0, 1.0, 2.25);
  const double second = ComputeErrorLessTotalShare(2.0, 1.0, 2.25);
  const double third = ComputeErrorLessTotalShare(6.0, 2.0, 2.25);
  EXPECT_DOUBLE_EQ(first, -1.25);
  EXPECT_DOUBLE_EQ(second, -0.25);
  EXPECT_DOUBLE_EQ(third, 1.5);
  EXPECT_DOUBLE_EQ(first + second + third, 0.0);
}

TEST(ToLadderInputFailureKey, FourPasses_AreInTheOrderTheCpuChecksThem) {
  const std::uint64_t input = ToLadderInputFailureKey(63);
  const std::uint64_t total = ToLadderInputTotalFailureKey(0);
  const std::uint64_t result = ToLadderResultFailureKey(0);
  const std::uint64_t mean = ToLadderResultMeanFailureKey(0);
  EXPECT_LT(ToLadderFactorFailureKey(1000), input);
  EXPECT_LT(input, total);
  EXPECT_LT(total, result);
  EXPECT_LT(result, mean);
  EXPECT_LT(ToLadderInputFailureKey(3), ToLadderInputFailureKey(4));
}

// ---- Exact on a small blob ----

TEST(ApplyPressureLadder, ThirtyTwoCellBlob_IsSolvedExactly) {
  // 4 x 4 x 2 liquid cells under air: one blob of 32 cells touching air, so it passes one to one into rung 1 and is
  // solved there by its Cholesky factor.
  auto test_grid = BuildBoxGrid(RunOn::kCpu, {}, kCellWidth, {.x = 4, .y = 4, .z = 4});
  ASSERT_TRUE(test_grid.has_value());
  Prepared prepared;
  ASSERT_TRUE(BuildPrepared(
      test_grid->grid,
      0,
      [](grid::CellId cell, Vec3 /*centre*/) {
        return grid::ToCellCoord(cell).z <= 1;
      },
      prepared
  ));
  ASSERT_EQ(prepared.equations.equation_count, 32U);
  ASSERT_EQ(prepared.equations.blobs[0].blob_class, BlobClass::kHasReferencePressure);
  ASSERT_TRUE(BuildPressureLadder(prepared.equations, nullptr, prepared.buffers()).has_value());
  Pass pass;
  ASSERT_TRUE(BuildPass(test_grid->grid, prepared, pass));
  const std::vector<double> error = BuildRandomVector(32, Seed{11});
  const std::vector<double> change = pass.Apply(error);
  ASSERT_EQ(change.size(), 32U);
  const std::vector<double> applied = ApplyRungZero(prepared.arrays(), nullptr, change);
  const double largest = FindLargestMagnitude(error);
  for (std::size_t equation = 0; equation < 32; ++equation) {
    EXPECT_NEAR(applied[equation], error[equation], kTolerance * largest) << "equation " << equation;
  }
}

TEST(ApplyPressureLadder, SealedBlobWithAnInputTotal_IsSolvedWithTheTotalRemoved) {
  // A closed box of 4 x 4 x 2 cells, all liquid: one sealed blob of 32 cells, solved directly with its first cell
  // grounded. Random errors do not add to 0, so a solve that kept the input total would not give the equations the
  // errors back, whichever mean it removed after. With the total removed (shared out by filled_volume) the equations
  // applied to the result equal error - filled_volume x total / blob filled_volume, and the result has mean 0.
  auto test_grid = BuildBoxGrid(RunOn::kCpu, {}, kCellWidth, {.x = 4, .y = 4, .z = 2});
  ASSERT_TRUE(test_grid.has_value());
  Prepared prepared;
  ASSERT_TRUE(BuildPrepared(test_grid->grid, 0, ComputeIsAllLiquid, prepared));
  ASSERT_EQ(prepared.equations.equation_count, 32U);
  ASSERT_EQ(prepared.equations.blobs[0].blob_class, BlobClass::kSealed);
  ASSERT_TRUE(BuildPressureLadder(prepared.equations, nullptr, prepared.buffers()).has_value());
  Pass pass;
  ASSERT_TRUE(BuildPass(test_grid->grid, prepared, pass));
  const std::vector<double> error = BuildRandomVector(32, Seed{12});
  double total = 0.0;
  for (const double value : error) {
    total += value;
  }
  ASSERT_GT(std::abs(total), 0.3);
  const std::vector<double> change = pass.Apply(error);
  ASSERT_EQ(change.size(), 32U);
  const double filled_volume_of_blob = prepared.equations.blobs[0].filled_volume;
  std::vector<double> consistent = error;
  for (std::size_t equation = 0; equation < 32; ++equation) {
    consistent[equation] -=
        prepared.arrays().cell_equations.data()[equation].filled_volume * total / filled_volume_of_blob;
  }
  const std::vector<double> applied = ApplyRungZero(prepared.arrays(), nullptr, change);
  const double largest = FindLargestMagnitude(error);
  for (std::size_t equation = 0; equation < 32; ++equation) {
    EXPECT_NEAR(applied[equation], consistent[equation], kTolerance * largest) << "equation " << equation;
  }
  EXPECT_NEAR(ComputeMeanOfBlobValues(prepared, change, 0), 0.0, kTolerance * FindLargestMagnitude(change));
}

// ---- The scale ----

TEST(ApplyPressureLadder, ScaleOne_EqualsLadderSolvePressureBuilds) {
  MixedScene mixed;
  ASSERT_TRUE(BuildMixedScene(mixed));
  const grid::StaggeredGrid& staggered_grid = mixed.test_grid->grid;
  Pass pass;
  ASSERT_TRUE(BuildPass(staggered_grid, mixed.prepared, pass));
  const std::vector<double> error = BuildRandomVector(mixed.prepared.equations.equation_count, Seed{13});
  ASSERT_TRUE(BuildPressureLadder(mixed.prepared.equations, nullptr, mixed.prepared.buffers()).has_value());
  const std::vector<double> plain = pass.Apply(error);
  ScaleHolder ones;
  ASSERT_TRUE(BuildScale(staggered_grid, 1.0, Seed{0}, ones));
  ASSERT_TRUE(BuildPressureLadder(mixed.prepared.equations, &ones.values, mixed.prepared.buffers()).has_value());
  const std::vector<double> scaled = pass.Apply(error);
  ASSERT_EQ(plain.size(), scaled.size());
  ASSERT_FALSE(plain.empty());
  for (std::size_t equation = 0; equation < plain.size(); ++equation) {
    EXPECT_EQ(plain[equation], scaled[equation]) << "equation " << equation;
  }
}

// ---- Linear, symmetric and positive ----

TEST(ApplyPressureLadder, MixedSizeScene_IsLinear) {
  MixedScene mixed;
  ASSERT_TRUE(BuildMixedScene(mixed));
  Pass pass;
  ASSERT_TRUE(BuildPass(mixed.test_grid->grid, mixed.prepared, pass));
  ASSERT_TRUE(BuildPressureLadder(mixed.prepared.equations, nullptr, mixed.prepared.buffers()).has_value());
  const std::size_t count = mixed.prepared.equations.equation_count;
  const std::vector<double> first = BuildRandomVector(count, Seed{14});
  const std::vector<double> second = BuildRandomVector(count, Seed{15});
  std::vector<double> combined(count);
  for (std::size_t equation = 0; equation < count; ++equation) {
    combined[equation] = (2.0 * first[equation]) + (3.0 * second[equation]);
  }
  const std::vector<double> of_first = pass.Apply(first);
  const std::vector<double> of_second = pass.Apply(second);
  const std::vector<double> of_combined = pass.Apply(combined);
  const double largest = FindLargestMagnitude(of_combined);
  for (std::size_t equation = 0; equation < count; ++equation) {
    EXPECT_NEAR(of_combined[equation], (2.0 * of_first[equation]) + (3.0 * of_second[equation]), kTolerance * largest)
        << "equation " << equation;
  }
}

// Runs `check` once with no scale and once with a random scale of 0.1 to 1, each on a ladder built for it, on the mixed
// scene.
template <typename Check>
void CheckEachScaleOfMixedScene(Check check) {
  MixedScene mixed;
  ASSERT_TRUE(BuildMixedScene(mixed));
  const grid::StaggeredGrid& staggered_grid = mixed.test_grid->grid;
  Pass pass;
  ASSERT_TRUE(BuildPass(staggered_grid, mixed.prepared, pass));
  ScaleHolder scale;
  ASSERT_TRUE(BuildScale(staggered_grid, 0.1, Seed{5}, scale));
  const grid::FaceValues<double>* const no_scale = nullptr;
  const grid::FaceValues<double>* const random_scale = &scale.values;
  for (const grid::FaceValues<double>* connection_scale : {no_scale, random_scale}) {
    ASSERT_TRUE(BuildPressureLadder(mixed.prepared.equations, connection_scale, mixed.prepared.buffers()).has_value());
    EXPECT_GE(mixed.prepared.ladder().rung_count, 3U);
    check(mixed, pass);
  }
}

TEST(ApplyPressureLadder, MixedSizeScene_IsSymmetric) {
  CheckEachScaleOfMixedScene([](const MixedScene& mixed, Pass& pass) {
    const std::size_t count = mixed.prepared.equations.equation_count;
    const std::vector<double> first = BuildRandomVector(count, Seed{16});
    const std::vector<double> second = BuildRandomVector(count, Seed{17});
    const std::vector<double> of_first = pass.Apply(first);
    const std::vector<double> of_second = pass.Apply(second);
    const double largest = ComputeNorm(first) * ComputeNorm(of_second);
    EXPECT_NEAR(ComputeDot(first, of_second), ComputeDot(second, of_first), kTolerance * largest);
  });
}

TEST(ApplyPressureLadder, MixedSizeScene_IsPositiveOnEachBlob) {
  CheckEachScaleOfMixedScene([](const MixedScene& mixed, Pass& pass) {
    const std::vector<double> first = BuildRandomVector(mixed.prepared.equations.equation_count, Seed{16});
    for (const std::uint32_t blob : {mixed.sealed_blob, mixed.open_blob}) {
      const std::vector<double> only = BuildVectorOfBlob(mixed.prepared, first, blob);
      EXPECT_GT(ComputeDot(only, pass.Apply(only)), 0.0) << "blob " << blob;
    }
  });
}

TEST(ApplyPressureLadder, SealedBlobResult_HasMeanZero) {
  MixedScene mixed;
  ASSERT_TRUE(BuildMixedScene(mixed));
  Pass pass;
  ASSERT_TRUE(BuildPass(mixed.test_grid->grid, mixed.prepared, pass));
  ASSERT_TRUE(BuildPressureLadder(mixed.prepared.equations, nullptr, mixed.prepared.buffers()).has_value());
  const std::vector<double> change = pass.Apply(BuildRandomVector(mixed.prepared.equations.equation_count, Seed{18}));
  ASSERT_FALSE(change.empty());
  EXPECT_NEAR(
      ComputeMeanOfBlobValues(mixed.prepared, change, mixed.sealed_blob),
      0.0,
      kTolerance * FindLargestMagnitude(change)
  );
  // The open blob has no mean removed: its mean is not 0.
  EXPECT_GT(
      std::abs(ComputeMeanOfBlobValues(mixed.prepared, change, mixed.open_blob)),
      kTolerance * FindLargestMagnitude(change)
  );
}

// Three drops of 10 cells, each touching air, with room for two factors: the third drop gets one weighted Jacobi pass
// down and one up at its terminal rung. The ladder is built with a random scale of 0.1 to 1.
struct DropScene {
  std::unique_ptr<grid::TestGrid> test_grid;
  Prepared prepared;
  ScaleHolder scale;
};

bool BuildDropScene(DropScene& drops) {
  auto test_grid = BuildBoxGrid(RunOn::kCpu, {}, kCellWidth, {.x = 10, .y = 8, .z = 4});
  EXPECT_TRUE(test_grid.has_value());
  if (!test_grid.has_value()) {
    return false;
  }
  drops.test_grid = std::make_unique<grid::TestGrid>(std::move(*test_grid));
  const bool is_built = BuildPrepared(
      drops.test_grid->grid,
      250,
      [](grid::CellId cell, Vec3 /*centre*/) {
        const grid::CellCoord coord = grid::ToCellCoord(cell);
        return coord.z == 0 && (coord.y == 0 || coord.y == 3 || coord.y == 6);
      },
      drops.prepared
  );
  if (!is_built || !BuildScale(drops.test_grid->grid, 0.1, Seed{6}, drops.scale)) {
    return false;
  }
  const auto built = BuildPressureLadder(drops.prepared.equations, &drops.scale.values, drops.prepared.buffers());
  EXPECT_TRUE(built.has_value());
  EXPECT_EQ(drops.prepared.ladder().blobs_without_direct_solve, 1U);
  return built.has_value() && drops.prepared.ladder().blobs_without_direct_solve == 1U;
}

TEST(ApplyPressureLadder, DirectSolveRoomFull_IsSymmetric) {
  DropScene drops;
  ASSERT_TRUE(BuildDropScene(drops));
  Pass pass;
  ASSERT_TRUE(BuildPass(drops.test_grid->grid, drops.prepared, pass));
  const std::size_t count = drops.prepared.equations.equation_count;
  const std::vector<double> first = BuildRandomVector(count, Seed{19});
  const std::vector<double> second = BuildRandomVector(count, Seed{20});
  const std::vector<double> of_first = pass.Apply(first);
  const std::vector<double> of_second = pass.Apply(second);
  ASSERT_EQ(of_first.size(), count);
  const double largest = ComputeNorm(first) * ComputeNorm(of_second);
  EXPECT_NEAR(ComputeDot(first, of_second), ComputeDot(second, of_first), kTolerance * largest);
}

TEST(ApplyPressureLadder, DirectSolveRoomFull_OnlyTheBlobsWithAFactorAreSolvedExactly) {
  DropScene drops;
  ASSERT_TRUE(BuildDropScene(drops));
  Pass pass;
  ASSERT_TRUE(BuildPass(drops.test_grid->grid, drops.prepared, pass));
  const std::size_t count = drops.prepared.equations.equation_count;
  const std::vector<double> error = BuildRandomVector(count, Seed{19});
  const std::vector<double> change = pass.Apply(error);
  ASSERT_EQ(change.size(), count);
  const std::vector<double> applied = ApplyRungZero(drops.prepared.arrays(), drops.scale.values.data(), change);
  double worst_with_factor = 0.0;
  double worst_without_factor = 0.0;
  for (std::size_t equation = 0; equation < count; ++equation) {
    const double difference = std::abs(applied[equation] - error[equation]);
    if (drops.prepared.arrays().cell_equations.data()[equation].blob_index == 2) {
      worst_without_factor = std::max(worst_without_factor, difference);
    } else {
      worst_with_factor = std::max(worst_with_factor, difference);
    }
  }
  EXPECT_LT(worst_with_factor, kTolerance * FindLargestMagnitude(error));
  EXPECT_GT(worst_without_factor, 1e-3 * FindLargestMagnitude(error));
}

// ---- A preconditioner for conjugate gradient ----

TEST(ApplyPressureLadder, ConjugateGradient_ConvergesInFewIterations) {
  // 8 x 8 x 8 cells, liquid at z 0..4 (320 cells) under air: the ladder has rungs 0, 1 and 2 and the blob touches air.
  auto test_grid = BuildBoxGrid(RunOn::kCpu, {}, kCellWidth, {.x = 8, .y = 8, .z = 8});
  ASSERT_TRUE(test_grid.has_value());
  Prepared prepared;
  ASSERT_TRUE(BuildPrepared(
      test_grid->grid,
      0,
      [](grid::CellId cell, Vec3 /*centre*/) {
        return grid::ToCellCoord(cell).z <= 4;
      },
      prepared
  ));
  ASSERT_TRUE(BuildPressureLadder(prepared.equations, nullptr, prepared.buffers()).has_value());
  ASSERT_GE(prepared.ladder().rung_count, 3U);
  Pass pass;
  ASSERT_TRUE(BuildPass(test_grid->grid, prepared, pass));
  const std::size_t count = prepared.equations.equation_count;
  const std::vector<double> right_side = BuildRandomVector(count, Seed{21});
  std::vector<double> solution(count, 0.0);
  std::vector<double> error = right_side;
  std::vector<double> search = pass.Apply(error);
  std::vector<double> preconditioned = search;
  double error_with_preconditioned = ComputeDot(error, preconditioned);
  const double start_size = std::sqrt(ComputeDot(error, error));
  int iteration = 0;
  for (; iteration < 40; ++iteration) {
    const std::vector<double> product = ApplyRungZero(prepared.arrays(), nullptr, search);
    const double step = error_with_preconditioned / ComputeDot(search, product);
    for (std::size_t equation = 0; equation < count; ++equation) {
      solution[equation] += step * search[equation];
      error[equation] -= step * product[equation];
    }
    if (std::sqrt(ComputeDot(error, error)) < 1e-10 * start_size) {
      break;
    }
    preconditioned = pass.Apply(error);
    const double next = ComputeDot(error, preconditioned);
    const double ratio = next / error_with_preconditioned;
    error_with_preconditioned = next;
    for (std::size_t equation = 0; equation < count; ++equation) {
      search[equation] = preconditioned[equation] + (ratio * search[equation]);
    }
  }
  EXPECT_LT(iteration, 25);
}

// ---- The grids and the places ----

TEST(ApplyPressureLadder, InputIsOutput_GivesTheSameResult) {
  MixedScene mixed;
  ASSERT_TRUE(BuildMixedScene(mixed));
  const grid::StaggeredGrid& staggered_grid = mixed.test_grid->grid;
  Pass pass;
  ASSERT_TRUE(BuildPass(staggered_grid, mixed.prepared, pass));
  ASSERT_TRUE(BuildPressureLadder(mixed.prepared.equations, nullptr, mixed.prepared.buffers()).has_value());
  const std::vector<double> error = BuildRandomVector(mixed.prepared.equations.equation_count, Seed{22});
  const std::vector<double> separate = pass.Apply(error);
  WriteByEquation(mixed.prepared.arrays(), error, 0.0, pass.input->values);
  const auto applied =
      ApplyPressureLadder(mixed.prepared.equations, pass.input->values, pass.input->values, mixed.prepared.buffers());
  ASSERT_TRUE(applied.has_value());
  const std::vector<double> together = ReadByEquation(mixed.prepared.arrays(), pass.input->values);
  ASSERT_EQ(separate.size(), together.size());
  for (std::size_t equation = 0; equation < separate.size(); ++equation) {
    EXPECT_EQ(separate[equation], together[equation]) << "equation " << equation;
  }
}

TEST(ApplyPressureLadder, CellsWithNoEquation_AreWrittenZero) {
  auto test_grid = BuildBoxGrid(RunOn::kCpu, {}, kCellWidth, {.x = 4, .y = 4, .z = 4});
  ASSERT_TRUE(test_grid.has_value());
  Prepared prepared;
  ASSERT_TRUE(BuildPrepared(
      test_grid->grid,
      0,
      [](grid::CellId cell, Vec3 /*centre*/) {
        return grid::ToCellCoord(cell).z <= 1;
      },
      prepared
  ));
  ASSERT_TRUE(BuildPressureLadder(prepared.equations, nullptr, prepared.buffers()).has_value());
  Pass pass;
  ASSERT_TRUE(BuildPass(test_grid->grid, prepared, pass));
  WriteByEquation(prepared.arrays(), BuildRandomVector(32, Seed{23}), 4.0, pass.input->values);
  WriteByEquation(prepared.arrays(), std::vector<double>(32, 9.0), 7.0, pass.output->values);
  ASSERT_TRUE(
      ApplyPressureLadder(prepared.equations, pass.input->values, pass.output->values, prepared.buffers()).has_value()
  );
  std::size_t zero_count = 0;
  for (std::size_t place = 0; place < 64; ++place) {
    zero_count += pass.output->values.data()[place] == 0.0 ? 1U : 0U;
  }
  EXPECT_EQ(zero_count, 32U);
}

// ---- Failures ----

TEST(ApplyPressureLadder, LadderNotBuilt_IsWrongStageOrder) {
  auto test_grid = BuildBoxGrid(RunOn::kCpu, {}, kCellWidth, {.x = 4, .y = 4, .z = 4});
  ASSERT_TRUE(test_grid.has_value());
  Prepared prepared;
  ASSERT_TRUE(BuildPrepared(test_grid->grid, 0, ComputeIsAllLiquid, prepared));
  Pass pass;
  ASSERT_TRUE(BuildPass(test_grid->grid, prepared, pass));
  WriteByEquation(prepared.arrays(), BuildRandomVector(64, Seed{24}), 0.0, pass.output->values);
  const std::vector<double> before = ReadByEquation(prepared.arrays(), pass.output->values);
  const auto applied =
      ApplyPressureLadder(prepared.equations, pass.input->values, pass.output->values, prepared.buffers());
  ASSERT_FALSE(applied.has_value());
  EXPECT_EQ(applied.error().error, PressureError::kWrongStageOrder);
  EXPECT_EQ(applied.error().magnitude, static_cast<double>(prepared.equations.build_number));
  EXPECT_EQ(ReadByEquation(prepared.arrays(), pass.output->values), before);
}

TEST(ApplyPressureLadder, LadderBuiltForEarlierEquations_IsWrongStageOrder) {
  auto test_grid = BuildBoxGrid(RunOn::kCpu, {}, kCellWidth, {.x = 4, .y = 4, .z = 4});
  ASSERT_TRUE(test_grid.has_value());
  Prepared prepared;
  ASSERT_TRUE(BuildPrepared(test_grid->grid, 0, ComputeIsAllLiquid, prepared));
  ASSERT_TRUE(BuildPressureLadder(prepared.equations, nullptr, prepared.buffers()).has_value());
  const PressureEquations first_equations = prepared.equations;
  // A second build of the equations on the same buffers: the first equations are stale and the ladder belongs to them.
  auto second_equations = BuildPressureEquations(prepared.scene->inputs(), prepared.buffers());
  ASSERT_TRUE(second_equations.has_value());
  Pass pass;
  ASSERT_TRUE(BuildPass(test_grid->grid, prepared, pass));
  const auto stale = ApplyPressureLadder(first_equations, pass.input->values, pass.output->values, prepared.buffers());
  ASSERT_FALSE(stale.has_value());
  EXPECT_EQ(stale.error().error, PressureError::kWrongStageOrder);
  const auto unbuilt =
      ApplyPressureLadder(*second_equations, pass.input->values, pass.output->values, prepared.buffers());
  ASSERT_FALSE(unbuilt.has_value());
  EXPECT_EQ(unbuilt.error().error, PressureError::kWrongStageOrder);
  EXPECT_EQ(unbuilt.error().magnitude, static_cast<double>(second_equations->build_number));
  ASSERT_TRUE(BuildPressureLadder(*second_equations, nullptr, prepared.buffers()).has_value());
  EXPECT_TRUE(
      ApplyPressureLadder(*second_equations, pass.input->values, pass.output->values, prepared.buffers()).has_value()
  );
}

TEST(ApplyPressureLadder, ArrayOfAnotherGrid_IsWrongGridVersion) {
  auto test_grid = BuildBoxGrid(RunOn::kCpu, {}, kCellWidth, {.x = 4, .y = 4, .z = 4});
  auto other_grid = BuildBoxGrid(RunOn::kCpu, {}, kCellWidth, {.x = 8, .y = 8, .z = 8});
  ASSERT_TRUE(test_grid.has_value());
  ASSERT_TRUE(other_grid.has_value());
  Prepared prepared;
  ASSERT_TRUE(BuildPrepared(test_grid->grid, 0, ComputeIsAllLiquid, prepared));
  ASSERT_TRUE(BuildPressureLadder(prepared.equations, nullptr, prepared.buffers()).has_value());
  Pass pass;
  ASSERT_TRUE(BuildPass(test_grid->grid, prepared, pass));
  auto built_other = BuildHeldCellValues<double>(other_grid->grid, 0.0);
  ASSERT_TRUE(built_other.has_value());
  const auto of_other_grid = std::make_unique<HeldCellValues<double>>(std::move(*built_other));
  const auto wrong_input =
      ApplyPressureLadder(prepared.equations, of_other_grid->values, pass.output->values, prepared.buffers());
  ASSERT_FALSE(wrong_input.has_value());
  EXPECT_EQ(wrong_input.error().error, PressureError::kWrongGridVersion);
  const auto wrong_output =
      ApplyPressureLadder(prepared.equations, pass.input->values, of_other_grid->values, prepared.buffers());
  ASSERT_FALSE(wrong_output.has_value());
  EXPECT_EQ(wrong_output.error().error, PressureError::kWrongGridVersion);
}

// The scene of the not-finite tests: a closed box of 4 x 4 x 4 cells with an infinite volume error at equation 17.
struct InfiniteErrorScene {
  std::unique_ptr<grid::TestGrid> test_grid;
  Prepared prepared;
  Pass pass;
};

bool BuildInfiniteErrorScene(InfiniteErrorScene& scene) {
  auto test_grid = BuildBoxGrid(RunOn::kCpu, {}, kCellWidth, {.x = 4, .y = 4, .z = 4});
  EXPECT_TRUE(test_grid.has_value());
  if (!test_grid.has_value()) {
    return false;
  }
  scene.test_grid = std::make_unique<grid::TestGrid>(std::move(*test_grid));
  if (!BuildPrepared(scene.test_grid->grid, 0, ComputeIsAllLiquid, scene.prepared)
      || !BuildPressureLadder(scene.prepared.equations, nullptr, scene.prepared.buffers()).has_value()
      || !BuildPass(scene.test_grid->grid, scene.prepared, scene.pass)) {
    return false;
  }
  std::vector<double> error = BuildRandomVector(64, Seed{25});
  error[17] = std::numeric_limits<double>::infinity();
  WriteByEquation(scene.prepared.arrays(), error, 0.0, scene.pass.input->values);
  WriteByEquation(scene.prepared.arrays(), std::vector<double>(64, 3.0), 3.0, scene.pass.output->values);
  return true;
}

TEST(ApplyPressureLadder, NotFiniteVolumeError_IsBadInputAtItsCell) {
  InfiniteErrorScene scene;
  ASSERT_TRUE(BuildInfiniteErrorScene(scene));
  const auto applied = ApplyPressureLadder(
      scene.prepared.equations,
      scene.pass.input->values,
      scene.pass.output->values,
      scene.prepared.buffers()
  );
  ASSERT_FALSE(applied.has_value());
  EXPECT_EQ(applied.error().error, PressureError::kBadInput);
  EXPECT_EQ(applied.error().cell_index.value, scene.prepared.arrays().cell_equations.data()[17].cell_index.value);
  EXPECT_TRUE(std::isinf(applied.error().magnitude));
}

TEST(ApplyPressureLadder, NotFiniteVolumeError_LeavesTheOutputAlone) {
  InfiniteErrorScene scene;
  ASSERT_TRUE(BuildInfiniteErrorScene(scene));
  const auto applied = ApplyPressureLadder(
      scene.prepared.equations,
      scene.pass.input->values,
      scene.pass.output->values,
      scene.prepared.buffers()
  );
  ASSERT_FALSE(applied.has_value());
  for (std::size_t place = 0; place < 64; ++place) {
    EXPECT_EQ(scene.pass.output->values.data()[place], 3.0) << "place " << place;
  }
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::pressure
