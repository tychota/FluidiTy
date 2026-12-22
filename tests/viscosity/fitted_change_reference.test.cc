// The 40 cases of reference/viscosity/fitted_change.py: the choice of four positions and the fit through them.
//
// The choice is compared exactly (the face place index of each pick). The coefficients are compared with the exact
// answer rounded once to a double, within a share of the case's largest coefficient. The array form and the reader
// form give the same bits on every case.

#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "fluidity/grid/grid_ids.h"
#include "fluidity/viscosity/deformation_rate.h"
#include "fluidity/viscosity/fitted_change.h"
#include "fluidity/viscosity/viscosity_error.h"

namespace fluidity::viscosity {
namespace {

// The path of tests/viscosity/data/fitted_change_cases.txt, set by tests/viscosity/CMakeLists.txt.
constexpr const char* kCasesPath = FLUIDITY_FITTED_CHANGE_CASES_PATH;

// The agreement asked of the coefficients: this share of the case's largest coefficient.
constexpr double kShareOfLargestCoefficient = 1e-14;

constexpr int kPickCount = 4;
constexpr int kAxisCount = 3;

struct FittedChangeCase {
  double cell_width = 0;
  std::vector<NearbyFacePosition> positions;
  bool is_too_few = false;
  int picks[kPickCount] = {};  // NOLINT(modernize-avoid-c-arrays)
  double expected_coefficient[kAxisCount][kPickCount] = {};  // NOLINT(modernize-avoid-c-arrays)
  double largest_coefficient = 0;
};

double ReadNumber(std::istringstream& line) {
  std::string word;
  line >> word;
  return std::strtod(word.c_str(), nullptr);
}

NearbyFacePosition ReadPosition(std::istringstream& line) {
  std::uint32_t face_place_index = 0;
  line >> face_place_index;
  const double offset_x = ReadNumber(line);
  const double offset_y = ReadNumber(line);
  const double offset_z = ReadNumber(line);
  const double sort_key = ReadNumber(line);
  return {
      .face_piece_index = {.value = face_place_index},
      .offset = {.x = offset_x, .y = offset_y, .z = offset_z},
      .sort_key = sort_key,
  };
}

FittedChangeCase ReadCase(const std::string& text_line) {
  std::istringstream line(text_line);
  FittedChangeCase read_case;
  std::size_t position_count = 0;
  line >> position_count;
  read_case.cell_width = ReadNumber(line);
  for (std::size_t position = 0; position < position_count; ++position) {
    read_case.positions.push_back(ReadPosition(line));
  }
  std::string verdict;
  line >> verdict;
  read_case.is_too_few = verdict == "too_few";
  if (read_case.is_too_few) {
    return read_case;
  }
  for (int& pick : read_case.picks) {
    line >> pick;
  }
  for (auto& axis_coefficients : read_case.expected_coefficient) {
    for (double& coefficient : axis_coefficients) {
      coefficient = ReadNumber(line);
      read_case.largest_coefficient = std::max(read_case.largest_coefficient, std::abs(coefficient));
    }
  }
  return read_case;
}

std::vector<FittedChangeCase> ReadCases() {
  std::vector<FittedChangeCase> cases;
  std::ifstream file(kCasesPath);
  std::string text_line;
  while (std::getline(file, text_line)) {
    cases.push_back(ReadCase(text_line));
  }
  return cases;
}

// Says whether two coefficients name the same face and hold the same bits.
bool ComputeIsSameCoefficient(const FaceCoefficient& left, const FaceCoefficient& right) {
  return left.face_piece_index.value == right.face_piece_index.value
      && std::bit_cast<std::uint64_t>(left.coefficient) == std::bit_cast<std::uint64_t>(right.coefficient);
}

// Checks the faces and coefficients of a fit against the case's picks and exact coefficients.
void CheckFitAgainstReference(
    const FittedChangeCase& read_case,
    const FittedChange& fitted_change,
    std::size_t case_index
) {
  const double bound = kShareOfLargestCoefficient * read_case.largest_coefficient;
  for (int axis = 0; axis < kAxisCount; ++axis) {
    for (int pick = 0; pick < kPickCount; ++pick) {
      const FaceCoefficient& coefficient = fitted_change.per_axis[axis][pick];
      const NearbyFacePosition& picked = read_case.positions[static_cast<std::size_t>(read_case.picks[pick])];
      EXPECT_EQ(coefficient.face_piece_index.value, picked.face_piece_index.value)
          << "case " << case_index << " axis " << axis << " pick " << pick;
      EXPECT_NEAR(coefficient.coefficient, read_case.expected_coefficient[axis][pick], bound)
          << "case " << case_index << " axis " << axis << " pick " << pick;
    }
  }
}

// Checks that the two forms gave the same faces and the same bits.
void CheckFormsAgree(const FittedChange& from_array, const FittedChange& from_reader, std::size_t case_index) {
  for (int axis = 0; axis < kAxisCount; ++axis) {
    for (int pick = 0; pick < kPickCount; ++pick) {
      EXPECT_TRUE(ComputeIsSameCoefficient(from_array.per_axis[axis][pick], from_reader.per_axis[axis][pick]))
          << "case " << case_index << " axis " << axis << " pick " << pick;
    }
  }
}

// Runs both forms on one case; returns false when the case is one of too few positions.
bool CheckCase(const FittedChangeCase& read_case, std::size_t case_index) {
  const int position_count = static_cast<int>(read_case.positions.size());
  FittedChange from_array{};
  FittedChange from_reader{};
  const ViscosityError array_error =
      ComputeFittedChange(read_case.positions.data(), position_count, read_case.cell_width, &from_array);
  const auto read_position = [&read_case](int index) {
    return read_case.positions[static_cast<std::size_t>(index)];
  };
  const ViscosityError reader_error =
      ComputeFittedChangeFrom(position_count, read_position, read_case.cell_width, &from_reader);
  EXPECT_EQ(array_error, reader_error) << "case " << case_index;
  if (read_case.is_too_few) {
    EXPECT_EQ(array_error, ViscosityError::kTooFewNearbyFaces) << "case " << case_index;
    return false;
  }
  EXPECT_EQ(array_error, ViscosityError::kNone) << "case " << case_index;
  if (array_error != ViscosityError::kNone) {
    return true;
  }
  CheckFitAgainstReference(read_case, from_array, case_index);
  CheckFormsAgree(from_array, from_reader, case_index);
  return true;
}

TEST(FittedChangeReference, ArrayFormAndReaderForm_MatchTheReferenceOnEveryCase) {
  const std::vector<FittedChangeCase> cases = ReadCases();
  ASSERT_EQ(cases.size(), 40U);
  int fitted_count = 0;
  for (std::size_t case_index = 0; case_index < cases.size(); ++case_index) {
    if (CheckCase(cases[case_index], case_index)) {
      ++fitted_count;
    }
  }
  EXPECT_EQ(fitted_count, 35);
}

}  // namespace
}  // namespace fluidity::viscosity
