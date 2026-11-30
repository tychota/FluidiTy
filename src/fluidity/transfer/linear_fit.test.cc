#include "fluidity/transfer/linear_fit.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

#include "fluidity/base/vec3.h"
#include "fluidity/transfer/transfer_settings.h"

namespace fluidity::transfer {
namespace {

// The 12 offsets of the exact-data test: the 6 axis offsets at 1 cell width, then 6 mixed ones.
std::vector<Vec3> BuildTwelveOffsets() {
  return {
      {.x = 1, .y = 0, .z = 0},
      {.x = -1, .y = 0, .z = 0},
      {.x = 0, .y = 1, .z = 0},
      {.x = 0, .y = -1, .z = 0},
      {.x = 0, .y = 0, .z = 1},
      {.x = 0, .y = 0, .z = -1},
      {.x = 2, .y = 1, .z = 0},
      {.x = -2, .y = 0, .z = 1},
      {.x = 0, .y = 2, .z = -1},
      {.x = 1, .y = -2, .z = 2},
      {.x = -1, .y = 1, .z = -2},
      {.x = 2, .y = 2, .z = 2},
  };
}

constexpr double ComputeExactLinearValue(Vec3 offset) {
  return 0.5 + 2.0 * offset.x - 1.0 * offset.y + 0.5 * offset.z;
}

LinearFit SolveFromVectors(const std::vector<Vec3>& offsets, const std::vector<double>& values) {
  return SolveLinearFit(offsets.data(), values.data(), static_cast<int>(offsets.size()));
}

// The offsets strictly inside `radius` cell widths of a uniform grid, one per integer offset on each axis, with Z
// the slowest axis and X the fastest.
std::vector<Vec3> BuildGridOffsets(int radius) {
  std::vector<Vec3> offsets;
  const auto side = static_cast<std::size_t>(2 * radius - 1);
  offsets.reserve(side * side * side);
  for (int offset_z = 1 - radius; offset_z < radius; ++offset_z) {
    for (int offset_y = 1 - radius; offset_y < radius; ++offset_y) {
      for (int offset_x = 1 - radius; offset_x < radius; ++offset_x) {
        offsets.push_back({
            .x = static_cast<double>(offset_x),
            .y = static_cast<double>(offset_y),
            .z = static_cast<double>(offset_z),
        });
      }
    }
  }
  return offsets;
}

double ComputeNonLinearValue(Vec3 offset) {
  return std::sin(3.0 * offset.x) + offset.y * offset.y - offset.z;
}

std::vector<double> BuildNonLinearValues(const std::vector<Vec3>& offsets) {
  std::vector<double> values;
  values.reserve(offsets.size());
  for (const Vec3 offset : offsets) {
    values.push_back(ComputeNonLinearValue(offset));
  }
  return values;
}

std::vector<double> BuildExactLinearValues(const std::vector<Vec3>& offsets) {
  std::vector<double> values;
  values.reserve(offsets.size());
  for (const Vec3 offset : offsets) {
    values.push_back(ComputeExactLinearValue(offset));
  }
  return values;
}

// The dense system of the reference solve: one line [1, offset | value] for every source.
using DenseSystem = std::vector<std::array<double, 5>>;

DenseSystem BuildDenseSystem(const std::vector<Vec3>& offsets, const std::vector<double>& values) {
  DenseSystem system(offsets.size());
  for (std::size_t source = 0; source < offsets.size(); ++source) {
    system[source] = {1.0, offsets[source].x, offsets[source].y, offsets[source].z, values[source]};
  }
  return system;
}

// The squared length of a column over the lines `step` to the last.
// NOLINTNEXTLINE(bugprone-easily-swappable-parameters): the step and the column are both small indices.
double ComputeDenseColumnSquaredLength(const DenseSystem& system, std::size_t step, std::size_t column) {
  double squared_length = 0.0;
  for (std::size_t line = step; line < system.size(); ++line) {
    squared_length += system[line][column] * system[line][column];
  }
  return squared_length;
}

std::size_t FindLongestDenseColumn(const DenseSystem& system, std::size_t step) {
  std::size_t longest_column = step;
  double longest_squared_length = -1.0;
  for (std::size_t column = step; column < 4; ++column) {
    const double squared_length = ComputeDenseColumnSquaredLength(system, step, column);
    if (squared_length > longest_squared_length) {
      longest_squared_length = squared_length;
      longest_column = column;
    }
  }
  return longest_column;
}

// Zeroes column `step` below its diagonal with one Householder reflection of the lines `step` to the last, applied to
// the later columns and the right side.
void ApplyDenseReflection(DenseSystem& system, std::size_t step) {
  const double column_length = std::sqrt(ComputeDenseColumnSquaredLength(system, step, step));
  std::vector<double> reflector(system.size(), 0.0);
  for (std::size_t line = step; line < system.size(); ++line) {
    reflector[line] = system[line][step];
  }
  reflector[step] -= system[step][step] > 0.0 ? -column_length : column_length;
  double reflector_squared_length = 0.0;
  for (const double entry : reflector) {
    reflector_squared_length += entry * entry;
  }
  for (std::size_t column = step; column < 5; ++column) {
    double dot_with_reflector = 0.0;
    for (std::size_t line = step; line < system.size(); ++line) {
      dot_with_reflector += reflector[line] * system[line][column];
    }
    for (std::size_t line = step; line < system.size(); ++line) {
      system[line][column] -= 2.0 * dot_with_reflector / reflector_squared_length * reflector[line];
    }
  }
}

// A dense column-pivoted Householder QR of every source's line, independent of the streamed triangle. Returns the
// four unknowns (constant, X, Y, Z), or nothing when a pivot is at most the tolerance times the first one.
std::optional<std::array<double, 4>>
SolveDenselyWithPivoting(const std::vector<Vec3>& offsets, const std::vector<double>& values) {
  DenseSystem system = BuildDenseSystem(offsets, values);
  std::array<std::size_t, 4> unknown_of_column = {0, 1, 2, 3};
  std::array<double, 4> pivots = {};
  for (std::size_t step = 0; step < 4; ++step) {
    const std::size_t longest_column = FindLongestDenseColumn(system, step);
    for (auto& line : system) {
      std::swap(line[step], line[longest_column]);
    }
    std::swap(unknown_of_column[step], unknown_of_column[longest_column]);
    if (ComputeDenseColumnSquaredLength(system, step, step) == 0.0) {
      return std::nullopt;
    }
    ApplyDenseReflection(system, step);
    pivots[step] = std::abs(system[step][step]);
  }
  for (const double pivot : pivots) {
    if (!(pivot > kFillPivotTolerance * pivots[0])) {
      return std::nullopt;
    }
  }
  std::array<double, 4> unknowns = {};
  for (std::size_t line = 4; line-- > 0;) {
    double remaining = system[line][4];
    for (std::size_t column = line + 1; column < 4; ++column) {
      remaining -= system[line][column] * unknowns[unknown_of_column[column]];
    }
    unknowns[unknown_of_column[line]] = remaining / system[line][line];
  }
  return unknowns;
}

TEST(SolveLinearFit, ExactLinearData_IsReproduced) {
  const std::vector<Vec3> offsets = BuildTwelveOffsets();
  const std::vector<double> values = BuildExactLinearValues(offsets);
  const LinearFit fit = SolveFromVectors(offsets, values);
  ASSERT_TRUE(fit.has_full_rank);
  EXPECT_NEAR(fit.value, 0.5, 1e-13);
  EXPECT_NEAR(fit.change.x, 2.0, 1e-13);
  EXPECT_NEAR(fit.change.y, -1.0, 1e-13);
  EXPECT_NEAR(fit.change.z, 0.5, 1e-13);
}

// The 25 offsets of a plane through the origin: -2 to 2 along each of two directions.
std::vector<Vec3> BuildPlaneOffsets(Vec3 first_direction, Vec3 second_direction) {
  std::vector<Vec3> offsets;
  offsets.reserve(25);
  for (int first = -2; first <= 2; ++first) {
    for (int second = -2; second <= 2; ++second) {
      offsets.push_back(first * first_direction + second * second_direction);
    }
  }
  return offsets;
}

// Fits values that are linear in the plane's two coordinates, so only the rank can fail.
LinearFit SolveOnPlane(Vec3 first_direction, Vec3 second_direction) {
  const std::vector<Vec3> offsets = BuildPlaneOffsets(first_direction, second_direction);
  std::vector<double> values;
  values.reserve(offsets.size());
  for (const Vec3 offset : offsets) {
    values.push_back(1.0 + offset.x - 2.0 * offset.y + 0.25 * offset.z);
  }
  return SolveFromVectors(offsets, values);
}

::testing::AssertionResult CheckRankLoss(const LinearFit& fit) {
  if (fit.has_full_rank) {
    return ::testing::AssertionFailure() << "the fit has full rank";
  }
  if (fit.value != 0.0 || fit.change.x != 0.0 || fit.change.y != 0.0 || fit.change.z != 0.0) {
    return ::testing::AssertionFailure() << "the fit is not zero";
  }
  return ::testing::AssertionSuccess();
}

TEST(SolveLinearFit, CoplanarOffsets_LosesRank) {
  // Each plane leaves one column of [1, x, y, z] a combination of the others. The planes x = 0, y = 0 and x = y leave
  // a zero or an equal column in the middle, which a solve that checks only its last diagonal entry, without moving
  // columns, accepts.
  const Vec3 axis_x = {.x = 1, .y = 0, .z = 0};
  const Vec3 axis_y = {.x = 0, .y = 1, .z = 0};
  const Vec3 axis_z = {.x = 0, .y = 0, .z = 1};
  const Vec3 diagonal_xy = {.x = 1, .y = 1, .z = 0};
  EXPECT_TRUE(CheckRankLoss(SolveOnPlane(axis_x, axis_y)));
  EXPECT_TRUE(CheckRankLoss(SolveOnPlane(axis_y, axis_z)));
  EXPECT_TRUE(CheckRankLoss(SolveOnPlane(axis_x, axis_z)));
  EXPECT_TRUE(CheckRankLoss(SolveOnPlane(diagonal_xy, axis_z)));
}

TEST(SolveLinearFit, NoSources_LosesRank) {
  const LinearFit fit = SolveLinearFit(LinearFitAccumulator{});
  EXPECT_FALSE(fit.has_full_rank);
}

TEST(SolveLinearFit, FlatnessSmallerThanTheRatioToTheLargestPivot_LosesRank) {
  // X and Y reach 1000 cell widths and Z is +-1e-8 around zero. The Z pivot is near 1e-8 times the square root of
  // the source count: far above 1e-10, so an absolute tolerance accepts this fit, but about 1e-11 of the largest
  // pivot, so the ratio to the largest pivot rejects it.
  const std::vector<Vec3> offsets = {
      {.x = 1000, .y = 1000, .z = 1e-8},
      {.x = -1000, .y = 1000, .z = -1e-8},
      {.x = 1000, .y = -1000, .z = -1e-8},
      {.x = -1000, .y = -1000, .z = 1e-8},
      {.x = 1000, .y = 0, .z = 1e-8},
      {.x = -1000, .y = 0, .z = -1e-8},
      {.x = 0, .y = 1000, .z = 1e-8},
      {.x = 0, .y = -1000, .z = -1e-8},
  };
  const std::vector<double> values = {1, 2, 3, 4, 5, 6, 7, 8};
  EXPECT_FALSE(SolveFromVectors(offsets, values).has_full_rank);
}

TEST(SolveLinearFit, ThinButAboveTheRatio_KeepsFullRank) {
  // The same sources with Z = +-1e-4: the Z pivot is 1e-7 of the largest, above the ratio, and the fit is exact.
  const std::vector<Vec3> offsets = {
      {.x = 1000, .y = 1000, .z = 1e-4},
      {.x = -1000, .y = 1000, .z = -1e-4},
      {.x = 1000, .y = -1000, .z = -1e-4},
      {.x = -1000, .y = -1000, .z = 1e-4},
      {.x = 1000, .y = 0, .z = 1e-4},
      {.x = -1000, .y = 0, .z = -1e-4},
      {.x = 0, .y = 1000, .z = 1e-4},
      {.x = 0, .y = -1000, .z = -1e-4},
  };
  std::vector<double> values;
  values.reserve(offsets.size());
  for (const Vec3 offset : offsets) {
    values.push_back(3.0 + 0.001 * offset.x - 0.002 * offset.y + 5000.0 * offset.z);
  }
  const LinearFit fit = SolveFromVectors(offsets, values);
  ASSERT_TRUE(fit.has_full_rank);
  EXPECT_NEAR(fit.value, 3.0, 1e-9);
  EXPECT_NEAR(fit.change.x, 0.001, 1e-12);
  EXPECT_NEAR(fit.change.y, -0.002, 1e-12);
  EXPECT_NEAR(fit.change.z, 5000.0, 1e-5);
}

TEST(SolveLinearFit, OneSidedNearlyConstantX_LosesRankOnlyWithPivoting) {
  // 49 sources with Y and Z from -3 to 3 and X = 3.5 plus or minus 3e-10 (plus when Y + Z is odd), all inside radius
  // 4. The X column is almost parallel to the constant column. The pivoted last-to-first ratio is 2.5e-11, below the
  // 1e-10 tolerance, so the fit is lost. A solve without column moves that compares every diagonal entry with the
  // largest one has the ratio 1.5e-10 and accepts it.
  std::vector<Vec3> offsets;
  std::vector<double> values;
  for (int offset_z = -3; offset_z <= 3; ++offset_z) {
    for (int offset_y = -3; offset_y <= 3; ++offset_y) {
      const bool is_odd = ((offset_y + offset_z) % 2) != 0;
      offsets.push_back({
          .x = is_odd ? 3.5 + 3e-10 : 3.5 - 3e-10,
          .y = static_cast<double>(offset_y),
          .z = static_cast<double>(offset_z),
      });
      values.push_back(1.0 + static_cast<double>(offset_y));
    }
  }
  EXPECT_TRUE(CheckRankLoss(SolveFromVectors(offsets, values)));
}

TEST(SolveLinearFit, NaNValue_GivesNaNValueWithFullRank) {
  // The rank depends on the offsets only. A NaN value is neither hidden as rank loss nor replaced.
  const std::vector<Vec3> offsets = {
      {.x = 0, .y = 0, .z = 0},
      {.x = 1, .y = 0, .z = 0},
      {.x = 0, .y = 1, .z = 0},
      {.x = 0, .y = 0, .z = 1},
  };
  const std::vector<double> values = {std::numeric_limits<double>::quiet_NaN(), 1.0, 2.0, 3.0};
  const LinearFit fit = SolveFromVectors(offsets, values);
  EXPECT_TRUE(fit.has_full_rank);
  EXPECT_TRUE(std::isnan(fit.value));
}

TEST(SolveLinearFit, FourPointsInGeneralPosition_HasFullRank) {
  const std::vector<Vec3> offsets = {
      {.x = 0, .y = 0, .z = 0},
      {.x = 1, .y = 0, .z = 0},
      {.x = 0, .y = 1, .z = 0},
      {.x = 0, .y = 0, .z = 1},
  };
  const std::vector<double> values = {1.0, 3.0, -1.0, 4.0};
  const LinearFit fit = SolveFromVectors(offsets, values);
  ASSERT_TRUE(fit.has_full_rank);
  EXPECT_NEAR(fit.value, 1.0, 1e-14);
  EXPECT_NEAR(fit.change.x, 2.0, 1e-14);
  EXPECT_NEAR(fit.change.y, -2.0, 1e-14);
  EXPECT_NEAR(fit.change.z, 3.0, 1e-14);
}

TEST(SolveLinearFit, RowOrderPermuted_SameValueWithin1e_15) {
  std::vector<Vec3> offsets = BuildTwelveOffsets();
  std::vector<double> values = BuildExactLinearValues(offsets);
  const LinearFit forward = SolveFromVectors(offsets, values);
  std::ranges::reverse(offsets);
  std::ranges::reverse(values);
  const LinearFit reversed = SolveFromVectors(offsets, values);
  std::ranges::rotate(offsets, offsets.begin() + 5);
  std::ranges::rotate(values, values.begin() + 5);
  const LinearFit rotated = SolveFromVectors(offsets, values);
  ASSERT_TRUE(forward.has_full_rank);
  ASSERT_TRUE(reversed.has_full_rank);
  ASSERT_TRUE(rotated.has_full_rank);
  EXPECT_NEAR(reversed.value, forward.value, 1e-15);
  EXPECT_NEAR(rotated.value, forward.value, 1e-15);
}

TEST(SolveLinearFit, HandValue_TwoOffsetsPerAxis) {
  // Plus and minus 1 on each axis with values 1, 3 (X), 2, 4 (Y), 0, 6 (Z): the value is the mean 16 / 6 = 8 / 3, and
  // the change along each axis is half the difference: -1, -1, -3.
  const std::vector<Vec3> offsets = {
      {.x = 1, .y = 0, .z = 0},
      {.x = -1, .y = 0, .z = 0},
      {.x = 0, .y = 1, .z = 0},
      {.x = 0, .y = -1, .z = 0},
      {.x = 0, .y = 0, .z = 1},
      {.x = 0, .y = 0, .z = -1},
  };
  const std::vector<double> values = {1, 3, 2, 4, 0, 6};
  const LinearFit fit = SolveFromVectors(offsets, values);
  ASSERT_TRUE(fit.has_full_rank);
  EXPECT_NEAR(fit.value, 8.0 / 3.0, 1e-14);
  EXPECT_NEAR(fit.change.x, -1.0, 1e-14);
  EXPECT_NEAR(fit.change.y, -1.0, 1e-14);
  EXPECT_NEAR(fit.change.z, -3.0, 1e-14);
}

TEST(SolveLinearFit, StreamedAccumulator_SameAsTheArrayForm) {
  const std::vector<Vec3> offsets = BuildTwelveOffsets();
  const std::vector<double> values = BuildNonLinearValues(offsets);
  LinearFitAccumulator accumulator;
  for (std::size_t source = 0; source < offsets.size(); ++source) {
    ApplyFitSource(accumulator, offsets[source], values[source]);
  }
  const LinearFit streamed = SolveLinearFit(accumulator);
  const LinearFit from_arrays = SolveFromVectors(offsets, values);
  ASSERT_TRUE(streamed.has_full_rank);
  EXPECT_EQ(streamed.value, from_arrays.value);
  EXPECT_EQ(streamed.change.x, from_arrays.change.x);
  EXPECT_EQ(streamed.change.y, from_arrays.change.y);
  EXPECT_EQ(streamed.change.z, from_arrays.change.z);
}

double ComputeLargestMagnitude(const std::vector<double>& values) {
  return std::abs(*std::ranges::max_element(values, {}, [](double value) {
    return std::abs(value);
  }));
}

// The largest difference between the streamed fit and the dense column-pivoted QR of the same sources, over the
// constant and the three changes. Infinity when either solve reports rank loss.
double ComputeLargestDifferenceFromDenseSolve(const std::vector<Vec3>& offsets, const std::vector<double>& values) {
  const std::optional<std::array<double, 4>> dense_unknowns = SolveDenselyWithPivoting(offsets, values);
  const LinearFit fit = SolveFromVectors(offsets, values);
  if (!dense_unknowns.has_value() || !fit.has_full_rank) {
    return std::numeric_limits<double>::infinity();
  }
  const std::array<double, 4> streamed_unknowns = {fit.value, fit.change.x, fit.change.y, fit.change.z};
  double largest_difference = 0.0;
  for (std::size_t unknown = 0; unknown < 4; ++unknown) {
    largest_difference =
        std::max(largest_difference, std::abs(streamed_unknowns[unknown] - (*dense_unknowns)[unknown]));
  }
  return largest_difference;
}

TEST(SolveLinearFit, ManySources_SameAsAllSources) {
  for (const int radius : {3, 4}) {
    const std::vector<Vec3> offsets = BuildGridOffsets(radius);
    const std::vector<double> values = BuildNonLinearValues(offsets);
    ASSERT_EQ(offsets.size(), radius == 3 ? 125U : 343U);
    EXPECT_LE(ComputeLargestDifferenceFromDenseSolve(offsets, values), 1e-13 * ComputeLargestMagnitude(values));
  }
}

TEST(SolveLinearFit, ManySources_FirstSixtyFourAloneGiveAnotherFit) {
  // Keeping only the first 64 sources changes the fitted change by far more than the tolerance of the test above, so
  // that test would notice a cap on the sources.
  for (const int radius : {3, 4}) {
    const std::vector<Vec3> offsets = BuildGridOffsets(radius);
    const std::vector<double> values = BuildNonLinearValues(offsets);
    const LinearFit fit = SolveFromVectors(offsets, values);
    const std::vector<Vec3> first_offsets(offsets.begin(), offsets.begin() + 64);
    const std::vector<double> first_values(values.begin(), values.begin() + 64);
    const LinearFit capped_fit = SolveFromVectors(first_offsets, first_values);
    ASSERT_TRUE(fit.has_full_rank);
    ASSERT_TRUE(capped_fit.has_full_rank);
    const double change_difference = std::abs(capped_fit.change.x - fit.change.x)
        + std::abs(capped_fit.change.y - fit.change.y) + std::abs(capped_fit.change.z - fit.change.z);
    EXPECT_GT(change_difference, 1e-3);
  }
}

}  // namespace
}  // namespace fluidity::transfer
