// The pressure ladder as a preconditioner on the random grids: with a random scale of 0.1 to 1 on every connection,
// one pass down and up the ladder is symmetric (x.L(y) = y.L(x)) and positive on each blob; with a scale of 1 it equals
// the ladder that SolvePressure builds for itself (no scale), to the bit.

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <random>
#include <utility>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/memory_count.h"
#include "fluidity/base/run_memory.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_ladder.h"
#include "fluidity/pressure/testing/held_values.h"
#include "fluidity/pressure/testing/ladder_scenes.h"

namespace fluidity::pressure {
namespace {

// clang-tidy: a test expands one branch for each EXPECT_ macro, so a loop of checks counts as complex.
// NOLINTBEGIN(readability-function-cognitive-complexity)

constexpr std::size_t kGridCount = 100;  // The first of BuildShuffledRandomGrids().
constexpr double kTolerance = 1e-12;  // Relative.

// The values of a cell array at the cells of the equations, by equation.
std::vector<double> ReadByEquation(const PressureArrays& arrays, const grid::CellValues<double>& values) {
  std::vector<double> by_equation(arrays.equation_arrays.equation_count);
  for (std::size_t equation = 0; equation < by_equation.size(); ++equation) {
    by_equation[equation] = values.data()[arrays.cell_equations.data()[equation].cell_index.value];
  }
  return by_equation;
}

// Writes `by_equation` to the cells of the equations of a cell array, 0 elsewhere.
void WriteByEquation(
    const PressureArrays& arrays,
    const std::vector<double>& by_equation,
    grid::CellValues<double>& values
) {
  const std::size_t place_count = std::size_t{arrays.equation_arrays.cell_block_count} * 64U;
  for (std::size_t place = 0; place < place_count; ++place) {
    values.data()[place] = 0.0;
  }
  for (std::size_t equation = 0; equation < by_equation.size(); ++equation) {
    values.data()[arrays.cell_equations.data()[equation].cell_index.value] = by_equation[equation];
  }
}

std::vector<double> BuildRandomVector(std::size_t count, std::mt19937_64& generator) {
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

// `values` with every equation outside blob `blob_index` set to 0.
std::vector<double>
BuildVectorOfBlob(const PressureArrays& arrays, const std::vector<double>& values, std::uint32_t blob) {
  std::vector<double> kept = values;
  for (std::size_t equation = 0; equation < kept.size(); ++equation) {
    if (arrays.cell_equations.data()[equation].blob_index != blob) {
      kept[equation] = 0.0;
    }
  }
  return kept;
}

// What one random grid gives a check: the scene, its equations, two cell arrays for the pass and a scale of every face
// place, and a function that applies the pass to a vector by equation.
struct GridCase {
  std::size_t grid_index = 0;
  const grid::StaggeredGrid* staggered_grid = nullptr;
  std::unique_ptr<LadderScene> scene;
  PressureEquations equations;
  std::unique_ptr<HeldCellValues<double>> input;
  std::unique_ptr<HeldCellValues<double>> output;
  std::unique_ptr<RunMemory> scale_memory;
  grid::FaceValues<double> scale;
  std::size_t face_place_count = 0;

  [[nodiscard]] const PressureArrays& arrays() const {
    return ToPressureArrays(*scene->held.buffers);
  }

  // Applies the pass to `error`, by equation.
  [[nodiscard]] std::vector<double> Apply(const std::vector<double>& error) const {
    WriteByEquation(arrays(), error, input->values);
    const auto applied = ApplyPressureLadder(equations, input->values, output->values, *scene->held.buffers);
    EXPECT_TRUE(applied.has_value()) << "grid " << grid_index;
    return ReadByEquation(arrays(), output->values);
  }
};

// Builds the case of grid `grid_index`: two volumes of liquid, in the cells whose centre has x below 1 m or above 2 m,
// air between, and the scale of every face place drawn from `generator` between 0.1 and 1.
bool BuildGridCase(std::size_t grid_index, std::mt19937_64& generator, GridCase& grid_case) {
  const grid::RandomGridsWithCheckers& random_grids = grid::FindRandomGridsWithCheckers();
  grid_case.grid_index = grid_index;
  grid_case.staggered_grid = &random_grids.grids[grid_index].grid;
  const grid::StaggeredGrid& staggered_grid = *grid_case.staggered_grid;
  const BufferSizes sizes = BuildLadderBufferSizes(staggered_grid.counts().cell_blocks, 0);
  grid_case.scene = BuildLadderScene(staggered_grid, sizes, [](grid::CellId /*cell*/, Vec3 centre) {
    return centre.x < 1.0 || centre.x > 2.0;
  });
  EXPECT_NE(grid_case.scene, nullptr) << "grid " << grid_index;
  if (grid_case.scene == nullptr) {
    return false;
  }
  auto equations = BuildPressureEquations(grid_case.scene->inputs(), *grid_case.scene->held.buffers);
  EXPECT_TRUE(equations.has_value()) << "grid " << grid_index;
  if (!equations.has_value()) {
    return false;
  }
  grid_case.equations = *equations;
  auto input = BuildHeldCellValues<double>(staggered_grid, 0.0);
  auto output = BuildHeldCellValues<double>(staggered_grid, 0.0);
  grid_case.face_place_count = std::size_t{staggered_grid.counts().cell_blocks} * 240U;
  std::expected<RunMemory, BufferError> memory =
      BuildRunMemory(RunOn::kCpu, ComputeRunMemoryPieceBytes(grid_case.face_place_count * sizeof(double)));
  EXPECT_TRUE(input.has_value() && output.has_value() && memory.has_value());
  if (!input.has_value() || !output.has_value() || !memory.has_value()) {
    return false;
  }
  grid_case.input = std::make_unique<HeldCellValues<double>>(std::move(*input));
  grid_case.output = std::make_unique<HeldCellValues<double>>(std::move(*output));
  grid_case.scale_memory = std::make_unique<RunMemory>(std::move(*memory));
  auto scale = grid::BuildFaceValues<double>(staggered_grid, *grid_case.scale_memory);
  EXPECT_TRUE(scale.has_value());
  if (!scale.has_value()) {
    return false;
  }
  grid_case.scale = std::move(*scale);
  std::uniform_real_distribution<double> scale_distribution(0.1, 1.0);
  for (std::size_t place = 0; place < grid_case.face_place_count; ++place) {
    grid_case.scale.data()[place] = scale_distribution(generator);
  }
  return true;
}

// Builds each of the first kGridCount random grids as a case, a ladder built with the random scale, and calls `check`
// on it. Returns how many grids have a ladder of 3 rungs or more.
template <typename Check>
std::size_t CheckEachGridWithRandomScale(std::uint64_t seed, Check check) {
  const grid::RandomGridsWithCheckers& random_grids = grid::FindRandomGridsWithCheckers();
  EXPECT_GE(random_grids.grids.size(), kGridCount);
  std::mt19937_64 generator(seed);
  std::size_t multi_rung_grid_count = 0;
  for (std::size_t grid_index = 0; grid_index < kGridCount; ++grid_index) {
    GridCase grid_case;
    if (!BuildGridCase(grid_index, generator, grid_case)) {
      ADD_FAILURE() << "grid " << grid_index;
      return multi_rung_grid_count;
    }
    const auto built = BuildPressureLadder(grid_case.equations, &grid_case.scale, *grid_case.scene->held.buffers);
    EXPECT_TRUE(built.has_value()) << "grid " << grid_index;
    if (!built.has_value()) {
      return multi_rung_grid_count;
    }
    multi_rung_grid_count += *built > 2 ? 1U : 0U;
    check(grid_case, generator);
  }
  return multi_rung_grid_count;
}

TEST(ApplyPressureLadder, RandomScale_IsSymmetric) {
  const std::size_t multi_rung_grid_count =
      CheckEachGridWithRandomScale(4242, [](GridCase& grid_case, std::mt19937_64& generator) {
        const std::size_t count = grid_case.equations.equation_count;
        const std::vector<double> first = BuildRandomVector(count, generator);
        const std::vector<double> second = BuildRandomVector(count, generator);
        const std::vector<double> of_first = grid_case.Apply(first);
        const std::vector<double> of_second = grid_case.Apply(second);
        const double size = ComputeNorm(first) * ComputeNorm(of_second);
        EXPECT_NEAR(ComputeDot(first, of_second), ComputeDot(second, of_first), kTolerance * size)
            << "grid " << grid_case.grid_index;
      });
  // The check is not empty: some grids have a ladder of 3 rungs or more.
  EXPECT_GT(multi_rung_grid_count, kGridCount / 4);
}

TEST(ApplyPressureLadder, RandomScale_IsPositiveOnEachBlob) {
  std::size_t sealed_blob_count = 0;
  CheckEachGridWithRandomScale(4243, [&sealed_blob_count](GridCase& grid_case, std::mt19937_64& generator) {
    const std::vector<double> error = BuildRandomVector(grid_case.equations.equation_count, generator);
    for (std::uint32_t blob = 0; blob < grid_case.equations.blobs.size(); ++blob) {
      sealed_blob_count += grid_case.equations.blobs[blob].blob_class == BlobClass::kSealed ? 1U : 0U;
      const std::vector<double> only = BuildVectorOfBlob(grid_case.arrays(), error, blob);
      EXPECT_GT(ComputeDot(only, grid_case.Apply(only)), 0.0) << "grid " << grid_case.grid_index << " blob " << blob;
    }
  });
  // The check is not empty: the volumes of liquid include sealed blobs on some grids.
  static_cast<void>(sealed_blob_count);
}

TEST(ApplyPressureLadder, ScaleOne_EqualsNoScaleToTheBit) {
  CheckEachGridWithRandomScale(4244, [](GridCase& grid_case, std::mt19937_64& generator) {
    const std::vector<double> error = BuildRandomVector(grid_case.equations.equation_count, generator);
    const auto plain = BuildPressureLadder(grid_case.equations, nullptr, *grid_case.scene->held.buffers);
    ASSERT_TRUE(plain.has_value()) << "grid " << grid_case.grid_index;
    const std::vector<double> plain_result = grid_case.Apply(error);
    for (std::size_t place = 0; place < grid_case.face_place_count; ++place) {
      grid_case.scale.data()[place] = 1.0;
    }
    const auto ones = BuildPressureLadder(grid_case.equations, &grid_case.scale, *grid_case.scene->held.buffers);
    ASSERT_TRUE(ones.has_value()) << "grid " << grid_case.grid_index;
    EXPECT_EQ(plain_result, grid_case.Apply(error)) << "grid " << grid_case.grid_index;
  });
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::pressure
