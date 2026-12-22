#include "fluidity/viscosity/fitted_change.h"

#include <gtest/gtest.h>

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "fluidity/base/vec3.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/weight_curve.h"
#include "fluidity/viscosity/deformation_rate.h"
#include "fluidity/viscosity/viscosity_error.h"

namespace fluidity::viscosity {
namespace {

static_assert(kFitReach == grid::kWeightCurveReach);
static_assert(kFitIndependence == 1.0e-4);
static_assert(kMaxFitPositions == 217);
static_assert(kMaxFitPositions == grid::kMaxNearbyFaces + 1);
static_assert(sizeof(NearbyFacePosition) == 40);
static_assert(sizeof(FittedChange) == 12U * sizeof(FaceCoefficient));

// A face at `offset` (cell widths) with the key |offset|^2 of a face.
NearbyFacePosition BuildFaceAt(std::uint32_t face_place_index, Vec3 offset) {
  return {
      .face_piece_index = {.value = face_place_index},
      .offset = offset,
      .sort_key = math::Dot(offset, offset),
  };
}

// The linear field 2 + 3 x - 5 y + 7 z, in m/s, at an offset in cell widths of a cell `cell_width` metres wide.
double ComputeLinearFieldAt(Vec3 offset, double cell_width) {
  return 2.0 + cell_width * (3.0 * offset.x - 5.0 * offset.y + 7.0 * offset.z);
}

// What the coefficients of one axis give for the linear field: the sum of coefficient x field at each pick.
double ComputeAppliedToLinearField(
    std::span<const FaceCoefficient> coefficients,
    const std::vector<NearbyFacePosition>& positions,
    double cell_width
) {
  double total = 0.0;
  for (const FaceCoefficient& coefficient : coefficients) {
    for (const NearbyFacePosition& position : positions) {
      if (position.face_piece_index.value == coefficient.face_piece_index.value) {
        total += coefficient.coefficient * ComputeLinearFieldAt(position.offset, cell_width);
      }
    }
  }
  return total;
}

// Says whether two fits name the same faces and hold the same bits.
bool ComputeIsSameFit(const FittedChange& left, const FittedChange& right) {
  for (int axis = 0; axis < 3; ++axis) {
    for (int pick = 0; pick < 4; ++pick) {
      const FaceCoefficient& left_coefficient = left.per_axis[axis][pick];
      const FaceCoefficient& right_coefficient = right.per_axis[axis][pick];
      if (left_coefficient.face_piece_index.value != right_coefficient.face_piece_index.value) {
        return false;
      }
      if (std::bit_cast<std::uint64_t>(left_coefficient.coefficient)
          != std::bit_cast<std::uint64_t>(right_coefficient.coefficient)) {
        return false;
      }
    }
  }
  return true;
}

// Says whether `scaled` names the faces of `base` and has each coefficient `factor` times `base`'s, within round-off.
bool ComputeIsScaledBy(const FittedChange& base, const FittedChange& scaled, double factor) {
  for (int axis = 0; axis < 3; ++axis) {
    for (int pick = 0; pick < 4; ++pick) {
      const FaceCoefficient& base_coefficient = base.per_axis[axis][pick];
      const FaceCoefficient& scaled_coefficient = scaled.per_axis[axis][pick];
      const double bound = 1e-12 * factor * std::abs(base_coefficient.coefficient);
      if (base_coefficient.face_piece_index.value != scaled_coefficient.face_piece_index.value
          || std::abs(scaled_coefficient.coefficient - factor * base_coefficient.coefficient) > bound) {
        return false;
      }
    }
  }
  return true;
}

TEST(ComputeFittedChange, LinearFieldAtFourPositions_IsFittedExactly) {
  const double cell_width = 0.25;  // m
  const std::vector<NearbyFacePosition> positions = {
      BuildFaceAt(4, {.x = 0.5, .y = 0.0, .z = 0.0}),
      BuildFaceAt(3, {.x = 0.0, .y = 0.5, .z = 0.0}),
      BuildFaceAt(2, {.x = 0.0, .y = 0.0, .z = 0.5}),
      BuildFaceAt(1, {.x = 0.25, .y = 0.25, .z = 0.25}),
  };
  FittedChange fitted_change{};
  ASSERT_EQ(ComputeFittedChange(positions.data(), 4, cell_width, &fitted_change), ViscosityError::kNone);
  // The field changes by 3, -5, 7 per metre at any cell width (3, -5, 7 times the width per cell width).
  EXPECT_NEAR(ComputeAppliedToLinearField(fitted_change.per_axis[0], positions, cell_width), 3.0, 1e-12);
  EXPECT_NEAR(ComputeAppliedToLinearField(fitted_change.per_axis[1], positions, cell_width), -5.0, 1e-12);
  EXPECT_NEAR(ComputeAppliedToLinearField(fitted_change.per_axis[2], positions, cell_width), 7.0, 1e-12);
  // The base is the face nearest the centre, by key then place index: face 1 (key 0.1875) is nearest.
  EXPECT_EQ(fitted_change.per_axis[0][0].face_piece_index.value, 1U);
}

TEST(ComputeFittedChange, CoefficientsOfEachAxis_AddToZero) {
  const std::vector<NearbyFacePosition> positions = {
      BuildFaceAt(4, {.x = 0.5, .y = 0.0, .z = 0.0}),
      BuildFaceAt(3, {.x = 0.0, .y = 0.5, .z = 0.0}),
      BuildFaceAt(2, {.x = 0.0, .y = 0.0, .z = 0.5}),
      BuildFaceAt(1, {.x = 0.25, .y = 0.25, .z = 0.25}),
  };
  FittedChange fitted_change{};
  ASSERT_EQ(ComputeFittedChange(positions.data(), 4, 0.25, &fitted_change), ViscosityError::kNone);
  for (const auto& axis_coefficients : fitted_change.per_axis) {
    const double sum = axis_coefficients[0].coefficient + axis_coefficients[1].coefficient
        + axis_coefficients[2].coefficient + axis_coefficients[3].coefficient;
    EXPECT_NEAR(sum, 0.0, 1e-12);
  }
}

TEST(ComputeFittedChange, ArrayFormAndReaderForm_GiveTheSameBits) {
  const std::vector<NearbyFacePosition> positions = {
      BuildFaceAt(9, {.x = 1.0, .y = 1.0, .z = 1.0}),
      BuildFaceAt(8, {.x = 0.5, .y = 0.0, .z = 0.0}),
      BuildFaceAt(7, {.x = 0.0, .y = 0.5, .z = 0.0}),
      BuildFaceAt(6, {.x = 0.0, .y = 0.0, .z = 0.5}),
      BuildFaceAt(5, {.x = -0.5, .y = 0.0, .z = 0.0}),
      BuildFaceAt(4, {.x = 0.0, .y = 0.0, .z = 0.0}),
  };
  FittedChange from_array{};
  FittedChange from_reader{};
  ASSERT_EQ(ComputeFittedChange(positions.data(), 6, 0.3, &from_array), ViscosityError::kNone);
  const auto read_position = [&positions](int index) {
    return positions[static_cast<std::size_t>(index)];
  };
  ASSERT_EQ(ComputeFittedChangeFrom(6, read_position, 0.3, &from_reader), ViscosityError::kNone);
  EXPECT_TRUE(ComputeIsSameFit(from_array, from_reader));
}

TEST(ComputeFittedChange, MoreThanMaxFitPositions_IsAnInternalFault) {
  const std::vector<NearbyFacePosition> positions(kMaxFitPositions + 1, BuildFaceAt(0, {.x = 0.0, .y = 0.0, .z = 0.0}));
  FittedChange fitted_change{};
  fitted_change.per_axis[1][2].coefficient = 42.0;
  EXPECT_EQ(
      ComputeFittedChange(positions.data(), kMaxFitPositions + 1, 1.0, &fitted_change),
      ViscosityError::kInternalFault
  );
  EXPECT_EQ(ComputeFittedChange(positions.data(), -1, 1.0, &fitted_change), ViscosityError::kInternalFault);
  EXPECT_EQ(fitted_change.per_axis[1][2].coefficient, 42.0);
}

TEST(ComputeFittedChange, ExactlyMaxFitPositionsOnOneLine_IsTooFewNotAFault) {
  std::vector<NearbyFacePosition> positions;
  positions.reserve(kMaxFitPositions);
  for (int index = 0; index < kMaxFitPositions; ++index) {
    positions.push_back(BuildFaceAt(static_cast<std::uint32_t>(index), {.x = 0.01 * index, .y = 0.0, .z = 0.0}));
  }
  FittedChange fitted_change{};
  EXPECT_EQ(
      ComputeFittedChange(positions.data(), kMaxFitPositions, 1.0, &fitted_change),
      ViscosityError::kTooFewNearbyFaces
  );
}

TEST(ComputeFittedChange, FirstPickAtExactlyTheThreshold_IsTaken) {
  // In double, 0.01 * 0.01 == 1e-4 exactly, so face 2 sits on the distance threshold and is taken ("at least").
  // Its squared cross product with face 3 is 1e-4 too, on the cross threshold, and is taken.
  const std::vector<NearbyFacePosition> positions = {
      BuildFaceAt(1, {.x = 0.0, .y = 0.0, .z = 0.0}),
      BuildFaceAt(2, {.x = 0.01, .y = 0.0, .z = 0.0}),
      BuildFaceAt(3, {.x = 0.0, .y = 1.0, .z = 0.0}),
      BuildFaceAt(4, {.x = 0.0, .y = 0.0, .z = 1.0}),
      BuildFaceAt(5, {.x = 1.0, .y = 0.0, .z = 0.0}),
  };
  FittedChange fitted_change{};
  ASSERT_EQ(ComputeFittedChange(positions.data(), 5, 1.0, &fitted_change), ViscosityError::kNone);
  EXPECT_EQ(fitted_change.per_axis[0][0].face_piece_index.value, 1U);
  EXPECT_EQ(fitted_change.per_axis[0][1].face_piece_index.value, 2U);
  EXPECT_EQ(fitted_change.per_axis[0][2].face_piece_index.value, 3U);
  EXPECT_EQ(fitted_change.per_axis[0][3].face_piece_index.value, 4U);
}

TEST(ComputeFittedChange, ThreePositions_AreTooFew_OutputKeepsItsBytes) {
  const std::vector<NearbyFacePosition> positions = {
      BuildFaceAt(1, {.x = 0.0, .y = 0.0, .z = 0.0}),
      BuildFaceAt(2, {.x = 1.0, .y = 0.0, .z = 0.0}),
      BuildFaceAt(3, {.x = 0.0, .y = 1.0, .z = 0.0}),
  };
  FittedChange fitted_change{};
  fitted_change.per_axis[0][0].coefficient = 7.0;
  EXPECT_EQ(ComputeFittedChange(positions.data(), 3, 1.0, &fitted_change), ViscosityError::kTooFewNearbyFaces);
  EXPECT_EQ(fitted_change.per_axis[0][0].coefficient, 7.0);
  EXPECT_EQ(ComputeFittedChange(positions.data(), 0, 1.0, &fitted_change), ViscosityError::kTooFewNearbyFaces);
}

TEST(ComputeFittedChange, ReaderFormTakesTheSmallestKeyAmongThosePassing_NotTheFirstInListOrder) {
  // Listed far to near. The base is the face at the centre (face 76). The first pick is the nearest face at least
  // 0.01 away: face 73 at 0.5 (lowest index of the keys 0.25), not face 70 at 1.0, which comes first in the list.
  const std::vector<NearbyFacePosition> positions = {
      BuildFaceAt(70, {.x = 1.0, .y = 1.0, .z = 1.0}),
      BuildFaceAt(71, {.x = 1.0, .y = 0.0, .z = 0.0}),
      BuildFaceAt(72, {.x = 0.0, .y = 1.0, .z = 0.0}),
      BuildFaceAt(73, {.x = 0.0, .y = 0.0, .z = 0.5}),
      BuildFaceAt(76, {.x = 0.0, .y = 0.0, .z = 0.0}),
      BuildFaceAt(74, {.x = 0.5, .y = 0.0, .z = 0.0}),
      BuildFaceAt(75, {.x = 0.0, .y = 0.5, .z = 0.0}),
  };
  FittedChange fitted_change{};
  const auto read_position = [&positions](int index) {
    return positions[static_cast<std::size_t>(index)];
  };
  ASSERT_EQ(ComputeFittedChangeFrom(7, read_position, 1.0, &fitted_change), ViscosityError::kNone);
  EXPECT_EQ(fitted_change.per_axis[0][0].face_piece_index.value, 76U);
  EXPECT_EQ(fitted_change.per_axis[0][1].face_piece_index.value, 73U);
  EXPECT_EQ(fitted_change.per_axis[0][2].face_piece_index.value, 74U);
  EXPECT_EQ(fitted_change.per_axis[0][3].face_piece_index.value, 75U);
}

TEST(ComputeFittedChange, SolidPoint_IsPickedByItsSurfaceKey_FittedAtItsMovedOffset) {
  // The surface point is 0.4 away (key 0.16); a slip length moved it to 1.4. Sorted by 1.4 it would be last.
  const std::vector<NearbyFacePosition> positions = {
      BuildFaceAt(5, {.x = 0.0, .y = 0.5, .z = 0.0}),
      BuildFaceAt(6, {.x = 0.5, .y = 0.0, .z = 0.0}),
      {.face_piece_index = {.value = grid::kNoIndex}, .offset = {.x = 1.4, .y = 0.0, .z = 0.0}, .sort_key = 0.16},
      BuildFaceAt(7, {.x = 0.0, .y = 0.0, .z = 0.5}),
      BuildFaceAt(8, {.x = -1.0, .y = 0.0, .z = 0.0}),
  };
  FittedChange fitted_change{};
  ASSERT_EQ(ComputeFittedChange(positions.data(), 5, 1.0, &fitted_change), ViscosityError::kNone);
  EXPECT_EQ(fitted_change.per_axis[0][0].face_piece_index.value, grid::kNoIndex);
  // The field 3 x, read at the picks' offsets, gives back its change 3: so the solid point is read at x = 1.4.
  double reproduced = 0.0;
  for (const FaceCoefficient& coefficient : fitted_change.per_axis[0]) {
    for (const NearbyFacePosition& position : positions) {
      if (position.face_piece_index.value == coefficient.face_piece_index.value) {
        reproduced += coefficient.coefficient * 3.0 * position.offset.x;
      }
    }
  }
  EXPECT_NEAR(reproduced, 3.0, 1e-12);
}

TEST(ComputeFittedChange, OffsetsAreInCellWidths_TheWidthOnlyScalesTheCoefficients) {
  // At 0.01 m the third position (0.99e-4 off the plane, in cell widths) is still rejected and the far fourth one is
  // taken; measured in metres, the cross product test would read |0.01 x 0.01|^2 = 1e-8 and no third position would
  // pass.
  const std::vector<NearbyFacePosition> positions = {
      BuildFaceAt(30, {.x = 0.0, .y = 0.0, .z = 0.0}),
      BuildFaceAt(31, {.x = 1.0, .y = 0.0, .z = 0.0}),
      BuildFaceAt(32, {.x = 0.0, .y = 1.0, .z = 0.0}),
      BuildFaceAt(33, {.x = 1.0, .y = 1.0, .z = 0.99e-4}),
      BuildFaceAt(34, {.x = 0.0, .y = 0.0, .z = 1.5}),
  };
  FittedChange metre_wide{};
  FittedChange centimetre_wide{};
  ASSERT_EQ(ComputeFittedChange(positions.data(), 5, 1.0, &metre_wide), ViscosityError::kNone);
  ASSERT_EQ(ComputeFittedChange(positions.data(), 5, 0.01, &centimetre_wide), ViscosityError::kNone);
  EXPECT_EQ(metre_wide.per_axis[2][3].face_piece_index.value, 34U);
  EXPECT_TRUE(ComputeIsScaledBy(metre_wide, centimetre_wide, 100.0));
}

}  // namespace
}  // namespace fluidity::viscosity
