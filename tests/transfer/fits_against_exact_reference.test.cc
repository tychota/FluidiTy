#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "fluidity/base/mat3.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/nearby_face_weights.h"
#include "fluidity/transfer/linear_fit.h"
#include "fluidity/transfer/velocity_fit.h"

namespace fluidity::transfer {
namespace {

// The path of tests/transfer/data/least_squares_cases.txt, set by tests/transfer/CMakeLists.txt.
constexpr const char* kCasesPath = FLUIDITY_LEAST_SQUARES_CASES_PATH;

// The agreement asked of both fits: this share of the case's largest |value|.
constexpr double kShareOfLargestValue = 1e-9;

// One line of the cases file: the sources of a fit and what the exact reference answers for them.
struct ExactReferenceCase {
  std::string kind;
  std::vector<Vec3> offsets_in_cell_widths;
  std::vector<double> weights;
  std::vector<double> values;
  double expected_fill_value = 0.0;
  Vec3 expected_fill_change = {.x = 0.0, .y = 0.0, .z = 0.0};
  Vec3 expected_fitted_change = {.x = 0.0, .y = 0.0, .z = 0.0};
  double largest_abs_value = 0.0;
};

// Reads the next number of a line. Hexadecimal floats and `nan` are both read by strtod.
double ReadNumber(std::istringstream& line) {
  std::string word;
  line >> word;
  return std::strtod(word.c_str(), nullptr);
}

Vec3 ReadVec3(std::istringstream& line) {
  const double x = ReadNumber(line);
  const double y = ReadNumber(line);
  const double z = ReadNumber(line);
  return {.x = x, .y = y, .z = z};
}

std::vector<ExactReferenceCase> ReadCases() {
  std::vector<ExactReferenceCase> cases;
  std::ifstream file(kCasesPath);
  std::string text_line;
  while (std::getline(file, text_line)) {
    std::istringstream line(text_line);
    ExactReferenceCase read_case;
    std::size_t source_count = 0;
    line >> read_case.kind >> source_count;
    for (std::size_t source = 0; source < source_count; ++source) {
      read_case.offsets_in_cell_widths.push_back(ReadVec3(line));
    }
    for (std::size_t source = 0; source < source_count; ++source) {
      read_case.weights.push_back(ReadNumber(line));
    }
    read_case.largest_abs_value = 0.0;
    for (std::size_t source = 0; source < source_count; ++source) {
      read_case.values.push_back(ReadNumber(line));
      read_case.largest_abs_value = std::max(read_case.largest_abs_value, std::abs(read_case.values.back()));
    }
    read_case.expected_fill_value = ReadNumber(line);
    read_case.expected_fill_change = ReadVec3(line);
    read_case.expected_fitted_change = ReadVec3(line);
    cases.push_back(std::move(read_case));
  }
  return cases;
}

// Checks each axis of a fitted change against the reference within `bound`.
void CheckChangeNear(Vec3 actual_change, Vec3 expected_change, double bound) {
  EXPECT_NEAR(actual_change.x, expected_change.x, bound);
  EXPECT_NEAR(actual_change.y, expected_change.y, bound);
  EXPECT_NEAR(actual_change.z, expected_change.z, bound);
}

// The fill fit of one case, against the reference's exact fill; a flat set must lose rank.
void CheckFillAgainstReference(const ExactReferenceCase& read_case) {
  const int source_count = static_cast<int>(read_case.values.size());
  const LinearFit fit = SolveLinearFit(read_case.offsets_in_cell_widths.data(), read_case.values.data(), source_count);
  if (std::isnan(read_case.expected_fill_value)) {
    EXPECT_FALSE(fit.has_full_rank);
    return;
  }
  ASSERT_TRUE(fit.has_full_rank);
  const double bound = kShareOfLargestValue * read_case.largest_abs_value;
  EXPECT_NEAR(fit.value, read_case.expected_fill_value, bound);
  CheckChangeNear(fit.change, read_case.expected_fill_change, bound);
}

// The weighted means a spread is centred on.
struct WeightedMeans {
  Vec3 mean_offset_in_cell_widths;
  double mean_value;
};

// Computes the weighted mean offset and value, each sum in source order, then one multiplication by 1 / weight sum.
WeightedMeans ComputeWeightedMeans(const ExactReferenceCase& read_case) {
  double weight_sum = 0.0;
  Vec3 weighted_offset_sum = {.x = 0.0, .y = 0.0, .z = 0.0};
  double weighted_value_sum = 0.0;
  for (std::size_t source = 0; source < read_case.values.size(); ++source) {
    weight_sum += read_case.weights[source];
    weighted_offset_sum = weighted_offset_sum + read_case.weights[source] * read_case.offsets_in_cell_widths[source];
    weighted_value_sum += read_case.weights[source] * read_case.values[source];
  }
  const double weight_sum_inverse = 1.0 / weight_sum;
  return {
      .mean_offset_in_cell_widths = weighted_offset_sum * weight_sum_inverse,
      .mean_value = weighted_value_sum * weight_sum_inverse,
  };
}

// The matrix and the right side of the fitted change.
struct SpreadSums {
  Mat3 weighted_spread;
  Vec3 weighted_offset_value_sum;
};

// Computes the weighted spread of the offsets from their mean and the weighted sum of offset times centred value.
SpreadSums ComputeSpreadSums(const ExactReferenceCase& read_case, const WeightedMeans& means) {
  SpreadSums sums = {.weighted_spread = {}, .weighted_offset_value_sum = {.x = 0.0, .y = 0.0, .z = 0.0}};
  Mat3& spread = sums.weighted_spread;
  for (std::size_t source = 0; source < read_case.values.size(); ++source) {
    const Vec3 offset_from_mean = read_case.offsets_in_cell_widths[source] - means.mean_offset_in_cell_widths;
    const double weight = read_case.weights[source];
    const double centred_value = read_case.values[source] - means.mean_value;
    spread.xx += weight * offset_from_mean.x * offset_from_mean.x;
    spread.xy += weight * offset_from_mean.x * offset_from_mean.y;
    spread.xz += weight * offset_from_mean.x * offset_from_mean.z;
    spread.yx += weight * offset_from_mean.y * offset_from_mean.x;
    spread.yy += weight * offset_from_mean.y * offset_from_mean.y;
    spread.yz += weight * offset_from_mean.y * offset_from_mean.z;
    spread.zx += weight * offset_from_mean.z * offset_from_mean.x;
    spread.zy += weight * offset_from_mean.z * offset_from_mean.y;
    spread.zz += weight * offset_from_mean.z * offset_from_mean.z;
    sums.weighted_offset_value_sum = sums.weighted_offset_value_sum + (weight * centred_value) * offset_from_mean;
  }
  return sums;
}

// The fitted change of one case through the grid's inverse and ApplySpreadInverse, against the exact answer.
// Returns true when the reference expects the spread to be not invertible (and checks that the grid agrees).
bool CheckSpreadAgainstReference(const ExactReferenceCase& read_case) {
  const SpreadSums sums = ComputeSpreadSums(read_case, ComputeWeightedMeans(read_case));
  const grid::CholeskyInverse inverse = grid::ComputeCholeskyInverse(sums.weighted_spread);
  if (std::isnan(read_case.expected_fitted_change.x)) {
    EXPECT_FALSE(inverse.is_invertible);
    return true;
  }
  if (!inverse.is_invertible) {
    ADD_FAILURE() << "not invertible";
    return false;
  }
  const Vec3 change = ApplySpreadInverse(inverse.inverse, sums.weighted_offset_value_sum);
  const double bound = kShareOfLargestValue * read_case.largest_abs_value;
  CheckChangeNear(change, read_case.expected_fitted_change, bound);
  return false;
}

TEST(SolveLinearFit, MatchesExactReference) {
  const std::vector<ExactReferenceCase> cases = ReadCases();
  ASSERT_EQ(cases.size(), 40U);
  int many_source_case_count = 0;
  for (const ExactReferenceCase& read_case : cases) {
    SCOPED_TRACE(read_case.kind);
    many_source_case_count += read_case.values.size() > 64 ? 1 : 0;
    CheckFillAgainstReference(read_case);
  }
  EXPECT_EQ(many_source_case_count, 6);
}

TEST(ApplySpreadInverse, MatchesExactReference) {
  const std::vector<ExactReferenceCase> cases = ReadCases();
  ASSERT_EQ(cases.size(), 40U);
  int not_invertible_case_count = 0;
  for (const ExactReferenceCase& read_case : cases) {
    SCOPED_TRACE(read_case.kind);
    not_invertible_case_count += CheckSpreadAgainstReference(read_case) ? 1 : 0;
  }
  // Six flat fills and one set too close to a cell edge have a spread the grid cannot invert.
  EXPECT_EQ(not_invertible_case_count, 7);
}

}  // namespace
}  // namespace fluidity::transfer
