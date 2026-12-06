#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <random>
#include <span>
#include <utility>
#include <vector>

#include "fluidity/base/mat3.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_equations_steps.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

// clang-tidy: a test expands one branch for each EXPECT_ macro, so a loop of checks counts as complex.
// NOLINTBEGIN(readability-function-cognitive-complexity)

constexpr double kSymmetryTolerance = 1e-12;  // Relative to the larger of |x.A y| and the sum of the |terms|.
// Pa, of the cells of 0.05 m: a full cell of 0.05 m has a squeeze allowance of 1.25e-7 m3/(Pa s); a cut or surface
// cell has less, in proportion to its filled volume.
constexpr double kSqueezableStiffness = 1e6;
constexpr double kPressureRange = 1000.0;  // Pa, the random pressures lie in [-1000, 1000].
constexpr std::size_t kPairCount = 20;
constexpr std::uint64_t kSeed = 33;

// The inverse of a symmetric 3 x 3 matrix by its adjugate: an independent route from the Cholesky factor of G.
Mat3 ComputeInverseByAdjugate(Mat3 matrix) {
  const double determinant = math::Determinant(matrix);
  const Mat3 cofactors = {
      .xx = (matrix.yy * matrix.zz) - (matrix.yz * matrix.zy),
      .xy = (matrix.xz * matrix.zy) - (matrix.xy * matrix.zz),
      .xz = (matrix.xy * matrix.yz) - (matrix.xz * matrix.yy),
      .yx = (matrix.yz * matrix.zx) - (matrix.yx * matrix.zz),
      .yy = (matrix.xx * matrix.zz) - (matrix.xz * matrix.zx),
      .yz = (matrix.xz * matrix.yx) - (matrix.xx * matrix.yz),
      .zx = (matrix.yx * matrix.zy) - (matrix.yy * matrix.zx),
      .zy = (matrix.xy * matrix.zx) - (matrix.xx * matrix.zy),
      .zz = (matrix.xx * matrix.yy) - (matrix.xy * matrix.yx),
  };
  return cofactors * (1.0 / determinant);
}

double ComputeDotProduct(Vec3 left, Vec3 right) {
  return (left.x * right.x) + (left.y * right.y) + (left.z * right.z);
}

// The push sums of `vector`, summed in the sorted order of the pushes.
struct Sums {
  Vec3 force{};
  Vec3 torque{};
};

Sums ComputeSumsByHand(std::span<const FreeSolidPush> pushes, const std::vector<double>& vector) {
  Sums sums;
  for (const FreeSolidPush& push : pushes) {
    const double pressure = vector[push.equation_index];
    sums.force = sums.force + (push.force_per_pressure * pressure);
    sums.torque = sums.torque + (push.torque_per_pressure * pressure);
  }
  return sums;
}

// The fixture: the mixed-size scene with the cells of 0.05 m given a finite bulk stiffness (kSqueezableStiffness) and
// the cells of 0.1 m left at +infinity, so some equations have a squeeze term and some have none, beside the 3 pushes
// of its one free solid.
class EquationsSymmetricAndPositive : public testing::Test {
 protected:
  void SetUp() override {
    auto builtscene = BuildMixedSizeScene(RunOn::kCpu, {.x = 4, .y = 4, .z = 4}, 0.0);
    ASSERT_TRUE(builtscene.has_value());
    scene = std::move(*builtscene);
    const grid::GridTables tables = scene->test_grid.grid.tables(RunOn::kCpu);
    const std::uint32_t cell_place_count = tables.block_count * static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
    std::uint32_t squeezable_cells = 0;
    for (std::uint32_t place = 0; place < cell_place_count; ++place) {
      const grid::CellBlockIndex block = grid::ToCellBlockIndex(grid::CellPlaceIndex{.value = place});
      const double width = grid::ComputeCellWidth(tables.frame, grid::ToSizeLevel(tables, block));
      if (width < 0.07) {
        scene->arrays.bulk_stiffness.data()[place] = kSqueezableStiffness;
        ++squeezable_cells;
      }
    }
    ASSERT_GT(squeezable_cells, 0U);
    built = BuildPressureEquations(scene->inputs(), *scene->held.buffers);
    ASSERT_TRUE(built.has_value());
    ASSERT_EQ(built->equation_count, 92U);
    ASSERT_EQ(built->connection_count, 340U);
    ASSERT_EQ(scene->arrays.free_solid_pushes.size(), 3U);
  }

  // The product A y of the equations with `vector` (indexed by equation index), row by row in the design's order.
  [[nodiscard]] std::vector<double> ComputeProduct(const std::vector<double>& vector) const {
    const EquationArrays& arrays = *built->arrays;
    const auto pushes = std::span<const FreeSolidPush>(scene->arrays.free_solid_pushes);
    ComputeFreeSolidPushSums(
        pushes.data(),
        static_cast<std::uint32_t>(pushes.size()),
        arrays.free_solid_count,
        vector.data(),
        arrays.free_solid_push_sums
    );
    std::vector<double> product(built->equation_count, 0.0);
    for (std::uint32_t equation = 0; equation < built->equation_count; ++equation) {
      const double solid_term = ComputeFreeSolidTermOfRow(
          pushes.data(),
          static_cast<std::uint32_t>(pushes.size()),
          arrays.guided_inverse_masses,
          arrays.free_solid_push_sums,
          built->step_duration,
          equation
      );
      product[equation] = ComputeRowOfProduct(arrays, equation, vector.data(), solid_term);
    }
    return product;
  }

  // The sum of |x_e| times the absolute value of each term of row e of A y: the scale of the rounding of x.A y.
  // clang-tidy: the two vectors are x and y of x.A y, in that order.
  // NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
  [[nodiscard]] double ComputeTermScale(const std::vector<double>& x, const std::vector<double>& y) const {
    const EquationArrays& arrays = *built->arrays;
    const auto pushes = std::span<const FreeSolidPush>(scene->arrays.free_solid_pushes);
    ComputeFreeSolidPushSums(
        pushes.data(),
        static_cast<std::uint32_t>(pushes.size()),
        arrays.free_solid_count,
        y.data(),
        arrays.free_solid_push_sums
    );
    double scale = 0.0;
    for (std::uint32_t equation = 0; equation < built->equation_count; ++equation) {
      double row_scale = std::abs(arrays.cell_equations[equation].squeeze_allowance * y[equation]);
      for (std::uint32_t index = 0; index < built->connection_count; ++index) {
        const CellConnection& connection = arrays.connections[index];
        const bool is_low = connection.equation_low == equation;
        const bool is_high = connection.equation_high == equation;
        if (!is_low && !is_high) {
          continue;
        }
        const std::uint32_t other = is_low ? connection.equation_high : connection.equation_low;
        const double other_pressure = other == kNoEquation ? 0.0 : y[other];
        row_scale += std::abs(connection.flow_per_pressure * (y[equation] - other_pressure));
      }
      row_scale += std::abs(ComputeFreeSolidTermOfRow(
          pushes.data(),
          static_cast<std::uint32_t>(pushes.size()),
          arrays.guided_inverse_masses,
          arrays.free_solid_push_sums,
          built->step_duration,
          equation
      ));
      scale += std::abs(x[equation]) * row_scale;
    }
    return scale;
  }

  static double ComputeInnerProduct(const std::vector<double>& left, const std::vector<double>& right) {
    double sum = 0.0;
    for (std::size_t index = 0; index < left.size(); ++index) {
      sum += left[index] * right[index];
    }
    return sum;
  }

  [[nodiscard]] std::vector<double> DrawPressures(std::mt19937_64& generator) const {
    std::uniform_real_distribution<double> distribution(-kPressureRange, kPressureRange);
    std::vector<double> pressures(built->equation_count, 0.0);
    for (double& pressure : pressures) {
      pressure = distribution(generator);
    }
    return pressures;
  }

  std::unique_ptr<EquationScene> scene;
  std::expected<PressureEquations, PressureFailure> built = std::unexpected(PressureFailure{});
};

TEST_F(EquationsSymmetricAndPositive, RandomPairs_GiveASymmetricPositiveForm) {
  std::mt19937_64 generator(kSeed);  // NOLINT(bugprone-random-generator-seed): the fixed seed is the point.
  for (std::size_t pair = 0; pair < kPairCount; ++pair) {
    const std::vector<double> x = DrawPressures(generator);
    const std::vector<double> y = DrawPressures(generator);
    const double x_a_y = ComputeInnerProduct(x, ComputeProduct(y));
    const double y_a_x = ComputeInnerProduct(y, ComputeProduct(x));
    const double scale = std::max(std::abs(x_a_y), ComputeTermScale(x, y));
    EXPECT_NEAR(x_a_y, y_a_x, kSymmetryTolerance * scale) << "pair " << pair;
    EXPECT_GE(ComputeInnerProduct(x, ComputeProduct(x)), 0.0) << "pair " << pair;
    EXPECT_GE(ComputeInnerProduct(y, ComputeProduct(y)), 0.0) << "pair " << pair;
  }
}

// The free solid's part of x.A y, from the inputs alone: dt (F_x . F_y / mass + T_x . inertia^-1 T_y), with the inertia
// inverted by an adjugate and the pushes summed in their sorted order.
double ComputeSolidPartFromInputs(
    const EquationScene& scene,
    double step_duration,
    const std::vector<double>& x,
    const std::vector<double>& y,
    bool has_inertia
) {
  const std::span<const FreeSolidPush> pushes(scene.arrays.free_solid_pushes);
  const FreeSolidInertia& solid = scene.arrays.free_solids[0];
  const Sums sums_x = ComputeSumsByHand(pushes, x);
  const Sums sums_y = ComputeSumsByHand(pushes, y);
  const Mat3 inertia_inverse = has_inertia ? ComputeInverseByAdjugate(solid.inertia_at_start) : kIdentity;
  const double mass = has_inertia ? solid.mass : 1.0;
  return step_duration
      * ((ComputeDotProduct(sums_x.force, sums_y.force) / mass)
         + ComputeDotProduct(sums_x.torque, inertia_inverse * sums_y.torque));
}

TEST_F(EquationsSymmetricAndPositive, SolidTerm_MatchesMassAndInertiaOfTheInputs) {
  std::mt19937_64 generator(kSeed);  // NOLINT(bugprone-random-generator-seed): the fixed seed is the point.
  const EquationArrays& arrays = *built->arrays;
  const auto pushes = std::span<const FreeSolidPush>(scene->arrays.free_solid_pushes);
  for (std::size_t pair = 0; pair < kPairCount; ++pair) {
    const std::vector<double> x = DrawPressures(generator);
    const std::vector<double> y = DrawPressures(generator);
    // The solid's part of x.A y from the build: the sum over the equations of x_e times the equation's solid term.
    ComputeFreeSolidPushSums(
        pushes.data(),
        static_cast<std::uint32_t>(pushes.size()),
        arrays.free_solid_count,
        y.data(),
        arrays.free_solid_push_sums
    );
    double from_equations = 0.0;
    for (std::uint32_t equation = 0; equation < built->equation_count; ++equation) {
      from_equations += x[equation]
          * ComputeFreeSolidTermOfRow(
                            pushes.data(),
                            static_cast<std::uint32_t>(pushes.size()),
                            arrays.guided_inverse_masses,
                            arrays.free_solid_push_sums,
                            built->step_duration,
                            equation
          );
    }
    const double reference = ComputeSolidPartFromInputs(*scene, built->step_duration, x, y, true);
    const double without_inertia = ComputeSolidPartFromInputs(*scene, built->step_duration, x, y, false);
    EXPECT_NEAR(from_equations, reference, kSymmetryTolerance * std::abs(reference)) << "pair " << pair;
    // The check has teeth: a term with G = identity (no mass, no inertia) is far from the reference.
    EXPECT_GT(std::abs(without_inertia - reference), 1e-3 * std::abs(reference)) << "pair " << pair;
  }
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::pressure
