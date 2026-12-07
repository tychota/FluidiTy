// SolvePressure on whole scenes: the manufactured linear pressure in a sealed cube on a uniform and on a two-level
// grid, a sealed cube that carries 1e5 Pa, and the product of the equations with a free solid's rank-one term against
// the dense matrix of the same equations.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <random>
#include <utility>
#include <vector>

#include "fluidity/base/axis.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/pressure/free_solid_guide_math.h"
#include "fluidity/pressure/geometry_snapshot.h"
#include "fluidity/pressure/liquid_surface.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_solve.h"
#include "fluidity/pressure/pressure_solve_internal.h"
#include "fluidity/pressure/testing/held_values.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

// clang-tidy: a test expands one branch for each EXPECT_ macro, so a loop of checks counts as complex.
// NOLINTBEGIN(readability-function-cognitive-complexity)

constexpr double kCubeWidth = 0.25;  // m, the finest cells of the sealed cube [-1, 1]^3.
constexpr double kCubeStepDuration = 0.5;  // s.
constexpr double kCubeDensity = 2.0;  // kg/m3.
constexpr double kCubePieceVelocity = 0.1875;  // m/s along +x on every interior x piece before pressure.
constexpr double kPressureTolerance = 1e-4;  // Pa.
constexpr double kRateLimit = 2e-5;  // 1/s.
const SolveSettings kDefaultSettings;

// The distance to the liquid surface of the cube's liquid, in m: z - 2, so the whole cube holds liquid.
double ComputeDistanceBelowTwo(Vec3 position, const void* /*context*/) {
  return position.z - 2.0;
}

// The distance to the solid outside the cube, in m: 1 - max(|x|, |y|, |z|), 0 exactly on the six walls, negative
// outside and positive inside, so every piece on the grid's sides is closed.
double ComputeDistanceOutsideCube(Vec3 position, const void* /*context*/) {
  const double largest = std::max({std::abs(position.x), std::abs(position.y), std::abs(position.z)});
  return 1.0 - largest;
}

enum class CubeLayout : std::uint8_t {
  kUniform,  // 8 x 8 x 8 cells of 0.25 m.
  kTwoLevel,  // Cells of 0.5 m for x below 0.5 m, cells of 0.25 m for x from 0.5 m to 1 m.
};

// Builds the sealed cube of `layout`: liquid everywhere, closed on every side, nothing to squeeze, density
// kCubeDensity, the step kCubeStepDuration, `carried_pressure` Pa in every cell, and kCubePieceVelocity m/s on every
// interior x piece (the coarse-fine pieces included) before pressure. Null when a builder failed.
std::unique_ptr<EquationScene> BuildSealedCube(CubeLayout layout, double carried_pressure) {
  const Vec3 origin = {.x = -1.0, .y = -1.0, .z = -1.0};
  const contact::DomainBox split_box = {
      .low_corner = {.x = 0.5, .y = -1.0, .z = -1.0},
      .high_corner = {.x = 1.0, .y = 1.0, .z = 1.0},
  };
  auto built_grid = layout == CubeLayout::kUniform
      ? BuildBoxGrid(RunOn::kCpu, origin, kCubeWidth, {.x = 8, .y = 8, .z = 8})
      : BuildTwoLevelGrid(RunOn::kCpu, origin, kCubeWidth, {.x = 4, .y = 4, .z = 4}, split_box);
  if (!built_grid.has_value()) {
    return nullptr;
  }
  auto scene = std::make_unique<EquationScene>(std::move(*built_grid));
  const grid::StaggeredGrid& staggered_grid = scene->test_grid.grid;
  auto surface = BuildSurfaceFromFunction(staggered_grid, ComputeDistanceBelowTwo, nullptr, 0.0);
  auto solid = BuildSolidFromFunction(staggered_grid, ComputeDistanceOutsideCube, nullptr, nullptr);
  const std::uint32_t block_count = staggered_grid.counts().cell_blocks;
  const BufferSizes sizes = {
      .max_cells = block_count * 64,
      .max_face_pieces = block_count * 240,
      .max_corners = block_count * 125,
      .max_air_pockets = 1,
      .max_free_solids = 1,
      .size_level_count = layout == CubeLayout::kUniform ? 1U : 2U,
  };
  auto held = BuildHeldPressureBuffers(sizes, RunOn::kCpu);
  auto arrays = BuildEquationSceneArrays(staggered_grid);
  if (!surface.has_value() || !solid.has_value() || !held.has_value() || !arrays.has_value()) {
    return nullptr;
  }
  scene->surface = std::move(*surface);
  scene->solid = std::move(*solid);
  scene->held = std::move(*held);
  scene->arrays = std::move(*arrays);
  const LiquidSurfaceInputs surface_inputs = {
      .grid = &staggered_grid,
      .blocks = staggered_grid.all_blocks(),
      .distance_to_surface = scene->surface.distances(),
      .solids = scene->solid.coverage(),
      .step_start_time = 0.0,
      .step_duration = kCubeStepDuration,
      .step_try = kEquationStepTry,
  };
  const std::expected<GeometrySnapshot, PressureFailure> geometry =
      FindLiquidSurface(surface_inputs, *scene->held.buffers);
  if (!geometry.has_value()) {
    return nullptr;
  }
  scene->geometry = *geometry;
  const std::size_t cell_place_count = std::size_t{block_count} * grid::kCellPlacesPerBlock;
  for (std::size_t place = 0; place < cell_place_count; ++place) {
    scene->arrays.mixture_density.data()[place] = kCubeDensity;
    scene->arrays.carried_pressure.data()[place] = carried_pressure;
  }
  const grid::GridTables tables = staggered_grid.tables(RunOn::kCpu);
  const std::size_t face_place_count = std::size_t{block_count} * grid::kFacePlacesPerBlock;
  for (std::size_t place = 0; place < face_place_count; ++place) {
    const grid::FacePlaceIndex face{static_cast<std::uint32_t>(place)};
    const bool is_interior_x_piece =
        tables.face_piece_kinds[place] == grid::FacePieceKind::kBetweenCells && grid::ToAxis(face) == Axis::kX;
    if (is_interior_x_piece) {
      scene->arrays.velocity_before_pressure.data()[place] = kCubePieceVelocity;
    }
  }
  return scene;
}

// The scene, its equations and the outputs of a solve of the sealed cube.
struct CubeSolve {
  std::unique_ptr<EquationScene> scene;
  PressureEquations equations;
  HeldCellValues<double> pressure;
  HeldFaceValues<double> velocity;
  SolvedArrays outputs;
  std::expected<SolveResult, PressureFailure> result = std::unexpected(PressureFailure{});
};

std::unique_ptr<CubeSolve> SolveSealedCube(CubeLayout layout, double carried_pressure) {
  auto solve = std::make_unique<CubeSolve>();
  solve->scene = BuildSealedCube(layout, carried_pressure);
  if (solve->scene == nullptr) {
    return nullptr;
  }
  EquationScene& scene = *solve->scene;
  const std::expected<PressureEquations, PressureFailure> equations =
      BuildPressureEquations(scene.inputs(), *scene.held.buffers);
  auto pressure = BuildHeldCellValues<double>(scene.test_grid.grid, 0.0);
  auto velocity = BuildHeldFaceValues<double>(scene.test_grid.grid, 0.0);
  if (!equations.has_value() || !pressure.has_value() || !velocity.has_value()) {
    return nullptr;
  }
  solve->equations = *equations;
  solve->pressure = std::move(*pressure);
  solve->velocity = std::move(*velocity);
  solve->outputs = {.pressure = &solve->pressure.values, .velocity_after_pressure = &solve->velocity.values};
  solve->result = SolvePressure(solve->equations, kDefaultSettings, nullptr, solve->outputs, *scene.held.buffers);
  return solve;
}

// The volume-weighted mean of `values` over the equation cells of `solve` (the unit of the values).
double ComputeMeanOverCells(const CubeSolve& solve, const std::vector<double>& values) {
  const PressureArrays& arrays = ToPressureArrays(*solve.scene->held.buffers);
  double weighted_sum = 0.0;
  double volume = 0.0;
  for (std::uint32_t equation = 0; equation < solve.equations.equation_count; ++equation) {
    const CellEquation& cell = arrays.cell_equations.data()[equation];
    weighted_sum += cell.filled_volume * values[cell.cell_index.value];
    volume += cell.filled_volume;
  }
  return weighted_sum / volume;
}

// The solved pressure and the analytic pressure 0.125 + 0.75 x Pa, each less its own volume-weighted mean, and the
// largest difference of the two (Pa).
double ComputeLargestErrorOfShape(const CubeSolve& solve) {
  const std::size_t place_count = std::size_t{solve.scene->test_grid.grid.counts().cell_blocks} * 64U;
  const grid::GridTables tables = solve.scene->test_grid.grid.tables(RunOn::kCpu);
  std::vector<double> solved(place_count, 0.0);
  std::vector<double> exact(place_count, 0.0);
  const PressureArrays& arrays = ToPressureArrays(*solve.scene->held.buffers);
  for (std::uint32_t equation = 0; equation < solve.equations.equation_count; ++equation) {
    const std::uint32_t place = arrays.cell_equations.data()[equation].cell_index.value;
    solved[place] = solve.pressure.values.data()[place];
    exact[place] = 0.125 + (0.75 * grid::ComputeCellCenter(tables, grid::CellPlaceIndex{place}).x);
  }
  const double solved_mean = ComputeMeanOverCells(solve, solved);
  const double exact_mean = ComputeMeanOverCells(solve, exact);
  double largest = 0.0;
  for (std::uint32_t equation = 0; equation < solve.equations.equation_count; ++equation) {
    const std::uint32_t place = arrays.cell_equations.data()[equation].cell_index.value;
    largest = std::max(largest, std::abs((solved[place] - solved_mean) - (exact[place] - exact_mean)));
  }
  return largest;
}

double ComputeLargestSpeed(const CubeSolve& solve) {
  const std::size_t face_place_count = std::size_t{solve.scene->test_grid.grid.counts().cell_blocks} * 240U;
  double largest = 0.0;
  for (std::size_t place = 0; place < face_place_count; ++place) {
    largest = std::max(largest, std::abs(solve.velocity.values.data()[place]));
  }
  return largest;
}

void CheckLinearPressureOfLayout(CubeLayout layout) {
  const std::unique_ptr<CubeSolve> solve = SolveSealedCube(layout, 0.0);
  ASSERT_NE(solve, nullptr);
  ASSERT_TRUE(solve->result.has_value()) << static_cast<int>(solve->result.error().error);
  EXPECT_LE(solve->result->report.max_volume_error_rate, kRateLimit);
  EXPECT_LE(ComputeLargestErrorOfShape(*solve), kPressureTolerance);
  // The analytic correction gives zero velocity on every face; the solved one is within what the rate limit allows.
  EXPECT_LE(ComputeLargestSpeed(*solve), 1e-5);
  EXPECT_EQ(solve->outputs.step_try, solve->equations.step_try);
  ASSERT_EQ(solve->result->blobs.size(), 1U);
  EXPECT_EQ(solve->result->blobs[0].blob_class, BlobClass::kSealed);
}

TEST(SolvePressure, LinearPressureInSealedCube_UniformCells_MatchesTheAnalyticPressure) {
  CheckLinearPressureOfLayout(CubeLayout::kUniform);
}

TEST(SolvePressure, LinearPressureInSealedCube_TwoLevelCells_MatchesTheAnalyticPressure) {
  CheckLinearPressureOfLayout(CubeLayout::kTwoLevel);
}

TEST(SolvePressure, SealedCubeWithLargeCarriedPressure_KeepsMean) {
  // The cube carries 1e5 Pa: the equations are compatible only to rounding at that size. The solve must not drift along
  // the constant of the sealed blob, and the blob's offset must put the mean back at the carried 1e5 Pa.
  constexpr double kCarried = 1e5;
  const std::unique_ptr<CubeSolve> solve = SolveSealedCube(CubeLayout::kTwoLevel, kCarried);
  ASSERT_NE(solve, nullptr);
  ASSERT_TRUE(solve->result.has_value()) << static_cast<int>(solve->result.error().error);
  const std::size_t place_count = std::size_t{solve->scene->test_grid.grid.counts().cell_blocks} * 64U;
  const std::vector<double> pressure(solve->pressure.values.data(), solve->pressure.values.data() + place_count);
  EXPECT_NEAR(ComputeMeanOverCells(*solve, pressure), kCarried, kPressureTolerance);
  EXPECT_LE(ComputeLargestErrorOfShape(*solve), kPressureTolerance);
  ASSERT_EQ(solve->result->blobs.size(), 1U);
  EXPECT_NEAR(solve->result->blobs[0].pressure_offset, 0.0, kPressureTolerance);
}

// ---- The product of the equations with a free solid ----

// The dense matrix of the equations of `built` over the equation indexes, row by row: the squeeze allowance and the
// connections' weights, and for each free solid the rank-one block dt push_a^T G push_b over its pushes a and b.
std::vector<double> BuildDenseMatrix(const PressureEquations& equations, const PressureArrays& arrays) {
  const std::uint32_t count = equations.equation_count;
  std::vector<double> matrix(std::size_t{count} * count, 0.0);
  for (std::uint32_t equation = 0; equation < count; ++equation) {
    matrix[(std::size_t{equation} * count) + equation] += arrays.cell_equations.data()[equation].squeeze_allowance;
  }
  for (std::uint32_t index = 0; index < equations.connection_count; ++index) {
    const CellConnection& connection = arrays.connections.data()[index];
    const std::uint32_t low = connection.equation_low;
    const std::uint32_t high = connection.equation_high;
    const double weight = connection.flow_per_pressure;
    if (low != kNoEquation) {
      matrix[(std::size_t{low} * count) + low] += weight;
    }
    if (high != kNoEquation) {
      matrix[(std::size_t{high} * count) + high] += weight;
    }
    if (low != kNoEquation && high != kNoEquation) {
      matrix[(std::size_t{low} * count) + high] -= weight;
      matrix[(std::size_t{high} * count) + low] -= weight;
    }
  }
  for (const FreeSolidPush& first : equations.free_solid_pushes) {
    for (const FreeSolidPush& second : equations.free_solid_pushes) {
      if (first.solid_index != second.solid_index) {
        continue;
      }
      const GuidedInverseMass& inverse_mass = arrays.guided_inverse_masses.data()[first.solid_index];
      const std::array<double, 6> left = {
          first.force_per_pressure.x,
          first.force_per_pressure.y,
          first.force_per_pressure.z,
          first.torque_per_pressure.x,
          first.torque_per_pressure.y,
          first.torque_per_pressure.z,
      };
      const std::array<double, 6> right = {
          second.force_per_pressure.x,
          second.force_per_pressure.y,
          second.force_per_pressure.z,
          second.torque_per_pressure.x,
          second.torque_per_pressure.y,
          second.torque_per_pressure.z,
      };
      double bilinear = 0.0;
      for (std::size_t row = 0; row < 6; ++row) {
        for (std::size_t column = 0; column < 6; ++column) {
          bilinear += left[row] * inverse_mass.values[row][column] * right[column];
        }
      }
      matrix[(std::size_t{first.equation_index} * count) + second.equation_index] += equations.step_duration * bilinear;
    }
  }
  return matrix;
}

TEST(SolvePressure, FreeSolidRankOne_DqEqualsDirectProduct) {
  // The mixed-size scene with its free solid (3 pushes): for 10 random directions d, the product q and the number d . q
  // that one iteration computes equal A d and d . (A d) of the dense matrix, to 1e-12 of their scale.
  auto scene = BuildMixedSizeScene(RunOn::kCpu, {.x = 4, .y = 4, .z = 4}, 0.0);
  ASSERT_TRUE(scene.has_value());
  EquationScene& mixed = **scene;
  const std::expected<PressureEquations, PressureFailure> equations =
      BuildPressureEquations(mixed.inputs(), *mixed.held.buffers);
  ASSERT_TRUE(equations.has_value());
  ASSERT_EQ(equations->free_solid_pushes.size(), 3U);
  const PressureArrays& arrays = ToPressureArrays(*mixed.held.buffers);
  const std::uint32_t count = equations->equation_count;
  const std::vector<double> matrix = BuildDenseMatrix(*equations, arrays);
  const std::size_t place_count = std::size_t{mixed.test_grid.grid.counts().cell_blocks} * 64U;
  std::mt19937_64 generator(20260612);  // NOLINT(bugprone-random-generator-seed): the fixed seed is the point.
  std::uniform_real_distribution<double> distribution(-100.0, 100.0);
  std::vector<double> direction(place_count);
  std::vector<double> product(place_count);
  for (int direction_number = 0; direction_number < 10; ++direction_number) {
    std::ranges::fill(direction, 0.0);
    std::vector<double> by_equation(count);
    for (std::uint32_t equation = 0; equation < count; ++equation) {
      by_equation[equation] = distribution(generator);
      direction[arrays.cell_equations.data()[equation].cell_index.value] = by_equation[equation];
    }
    const std::expected<double, PressureFailure> dq =
        ApplyOperatorToDirection(*equations, direction.data(), product.data(), *mixed.held.buffers);
    ASSERT_TRUE(dq.has_value());
    double direct_dot = 0.0;
    double scale = 0.0;
    for (std::uint32_t row = 0; row < count; ++row) {
      double direct_product = 0.0;
      double row_scale = 0.0;
      for (std::uint32_t column = 0; column < count; ++column) {
        const double term = matrix[(std::size_t{row} * count) + column] * by_equation[column];
        direct_product += term;
        row_scale += std::abs(term);
      }
      const double solved_product = product[arrays.cell_equations.data()[row].cell_index.value];
      EXPECT_NEAR(solved_product, direct_product, 1e-12 * row_scale)
          << "direction " << direction_number << " equation " << row;
      direct_dot += by_equation[row] * direct_product;
      scale += std::abs(by_equation[row]) * row_scale;
    }
    EXPECT_NEAR(*dq, direct_dot, 1e-12 * scale) << "direction " << direction_number;
  }
}

TEST(SolvePressure, MixedSizeSceneWithFreeSolid_IsAccepted) {
  // The check counts the flow that the free solid's motion causes, so the rank-one term of the iteration and of the
  // check agree: the solve of the scene that has a free solid is accepted.
  auto scene = BuildMixedSizeScene(RunOn::kCpu, {.x = 4, .y = 4, .z = 4}, 0.0);
  ASSERT_TRUE(scene.has_value());
  EquationScene& mixed = **scene;
  const std::expected<PressureEquations, PressureFailure> equations =
      BuildPressureEquations(mixed.inputs(), *mixed.held.buffers);
  ASSERT_TRUE(equations.has_value());
  auto pressure = BuildHeldCellValues<double>(mixed.test_grid.grid, 0.0);
  auto velocity = BuildHeldFaceValues<double>(mixed.test_grid.grid, 0.0);
  ASSERT_TRUE(pressure.has_value() && velocity.has_value());
  SolvedArrays outputs = {.pressure = &pressure->values, .velocity_after_pressure = &velocity->values};
  const std::expected<SolveResult, PressureFailure> result =
      SolvePressure(*equations, kDefaultSettings, nullptr, outputs, *mixed.held.buffers);
  ASSERT_TRUE(result.has_value()) << static_cast<int>(result.error().error) << " " << result.error().magnitude;
  EXPECT_LE(result->report.max_volume_error_rate, kRateLimit);
  EXPECT_EQ(outputs.step_try, equations->step_try);
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::pressure
