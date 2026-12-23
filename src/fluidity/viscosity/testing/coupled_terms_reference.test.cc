#include "fluidity/viscosity/testing/coupled_terms_reference.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/viscosity/deformation_rate.h"
#include "fluidity/viscosity/rate_points.h"
#include "fluidity/viscosity/testing/rate_point_fixture.h"
#include "fluidity/viscosity/testing/viscosity_scenes.h"
#include "fluidity/viscosity/viscosity_buffers.h"

namespace fluidity::viscosity {
namespace {

constexpr double kStepDuration = 0.01;  // s, the scene's step.
constexpr double kFaceArea = 0.01;  // m2.
constexpr double kBlockedArea = 0.004;  // m2, the part of the face between cells 1 and 3 that its material blocks.
constexpr double kViscosity = 50;  // Pa s.
// The hand points that do not touch the near face (ReferenceRatePoint::touches_near_face): the points that the check on
// the open twin compares in full. The twin keeps the free plate, which the builder reads, so the 16
// points on the plate are compared too: 66 - 6.
constexpr int kPointsAwayFromNearFaceCount = 60;
// The hand points that touch neither the near face nor the free solid (touches_free_solid too): 66 - 6 - 16 = 44. No
// point touches both.
constexpr int kPointsAwayFromNearFaceAndFreeSolidCount = 44;

// The pressure numbers of the cells: cell n (1 to 7) is n - 1; the blob is kPressureBlob.
constexpr int kPressureCell1 = 0;
constexpr int kPressureCell2 = 1;
constexpr int kPressureCell3 = 2;
constexpr int kPressureCell4 = 3;
constexpr int kPressureCell7 = 6;

std::size_t ToIndex(int value) {
  return static_cast<std::size_t>(value);
}

double FindLargestAbsolute(const std::vector<double>& values) {
  double largest = 0;
  for (const double value : values) {
    largest = std::max(largest, std::abs(value));
  }
  return largest;
}

double FindLargestAbsolute(const DenseMatrix& matrix) {
  return FindLargestAbsolute(matrix.entries);
}

// The closeness of design 06 section 6 for a coefficient, a weight or a rate: 1e-15 + 1e-13 |expected|.
bool ComputeIsClose(double value, double expected) {
  return std::abs(value - expected) <= 1e-15 + (1e-13 * std::abs(expected));
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(CoupledTermsReference, Scene_HasTheStatedCounts) {
  const CoupledTermsReference reference = BuildCoupledTermsReference({});
  EXPECT_EQ(reference.unknown_names.size(), ToIndex(kUnknownCount));
  EXPECT_EQ(reference.unknown_positions.size(), ToIndex(kUnknownCount));
  EXPECT_EQ(reference.pressure_names.size(), ToIndex(kPressureCount));
  EXPECT_EQ(reference.inertia.output_count, kUnknownCount);
  EXPECT_EQ(reference.flow_operator.output_count, kPressureCount);
  EXPECT_EQ(reference.flow_operator.input_count, kUnknownCount);
  EXPECT_EQ(reference.push_per_pressure.output_count, kUnknownCount);
  EXPECT_EQ(reference.push_per_pressure.input_count, kPressureCount);
  // The full list of the builder on the grid: 3 stretch points for each of the 7 liquid cells and 45 shear points.
  ASSERT_EQ(reference.rate_points.size(), 66U);
  EXPECT_EQ(reference.rate_coefficients.output_count, 66);
  int stretch_count = 0;
  int near_face_count = 0;
  int free_solid_count = 0;
  int away_count = 0;
  for (const ReferenceRatePoint& rate_point : reference.rate_points) {
    EXPECT_FALSE(rate_point.source.empty()) << rate_point.name;
    EXPECT_GT(rate_point.weight, 0) << rate_point.name;
    stretch_count += rate_point.is_shear ? 0 : 1;
    near_face_count += rate_point.touches_near_face ? 1 : 0;
    free_solid_count += rate_point.touches_free_solid ? 1 : 0;
    away_count += !rate_point.touches_near_face && !rate_point.touches_free_solid ? 1 : 0;
  }
  EXPECT_EQ(stretch_count, 21);
  // The near face: the stretch y points of cells 1 and 3, the two shear points that read its stick (xy at (1, 1) built
  // by cell 0, yz at (1, 1) built by cell 1) and the two whose rule (b) looks at its piece (xy at (2, 1) and yz at
  // (1, 0), built by cell 1).
  EXPECT_EQ(near_face_count, 6);
  // The free solid: the 12 shear points xz and yz on the plane z = 0.2, and the four stretch z points of cells 4 to 7,
  // whose top piece lies on the solid.
  EXPECT_EQ(free_solid_count, 16);
  EXPECT_EQ(away_count, kPointsAwayFromNearFaceAndFreeSolidCount);
}

// Hand values of the entries that the coupled terms add, at a viscosity of 50 Pa s and a step of 0.01 s. A stretch
// point has the weight 2 mu V = 0.1; a shear point has 0.05 for each liquid quarter, so 0.15 beside the gas blob.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(CoupledTermsReference, VelocityOperator_HasTheHandEntriesOfTheNearFace) {
  const CoupledTermsReference reference = BuildCoupledTermsReference({.viscosity = kViscosity});
  const DenseMatrix velocity_operator = BuildVelocityOperator(reference);
  const auto entry = [&velocity_operator](int first, int second) {
    return velocity_operator.At(first, second);
  };
  // The near face: its mass 0.12 kg plus the two shear points that read it, each with the coefficient 10 on it (the
  // stick at h / 2): the xy point at the corner of cells 0 to 3 (weight 0.15) and the yz point between cells 1, 3, 5
  // and 7 (weight 0.2), 0.12 + 0.01 x 0.15 x 100 + 0.01 x 0.2 x 100 = 0.47, plus the stretch y points of cells 1 and 3
  // (weight 0.1 each), which read its blocked part on w with +/- A_k / V = +/- 0.004 / 0.001 = +/- 4: 2 x 0.01 x 0.1 x
  // 16 = 0.032.
  EXPECT_NEAR(entry(kUnknownNearFace, kUnknownNearFace), 0.502, 1e-15);
  // Its coupling to the read face of each point: 0.01 x 0.15 x (10)(-10) and 0.01 x 0.2 x (-10)(10).
  EXPECT_NEAR(entry(kUnknownNearFace, kUnknownFace02), -0.15, 1e-15);
  EXPECT_NEAR(entry(kUnknownNearFace, kUnknownFace57), -0.2, 1e-15);
  // The other pair of the xy point, the faces 01 and 23 of the x velocity: 0.01 x 0.15 x (+-5)(10).
  EXPECT_NEAR(entry(kUnknownNearFace, kUnknownFace01), -0.075, 1e-15);
  EXPECT_NEAR(entry(kUnknownNearFace, kUnknownFace23), 0.075, 1e-15);
  // The stretch points y of cells 1 and 3 read the blocked part on w: +4 in cell 1, whose high y side the face is, and
  // -4 in cell 3, whose low y side it is. Their other y side is the domain's wall, so w is their only unknown, and the
  // piece's flow at w_before, A_k w_before, is all the material's, so g is 0 (it was +/- 0.004 x 0.06 / 0.001 =
  // +/- 0.24 with the blocked part read at w_before).
  int near_face_stretch_count = 0;
  for (std::size_t point = 0; point < reference.rate_points.size(); ++point) {
    const ReferenceRatePoint& rate_point = reference.rate_points[point];
    const bool is_y_stretch_beside_near_face = !rate_point.is_shear && rate_point.first_axis == 1
        && (rate_point.cell_number == 1 || rate_point.cell_number == 3);
    if (is_y_stretch_beside_near_face) {
      ++near_face_stretch_count;
      const double expected_coefficient = rate_point.cell_number == 1 ? 4.0 : -4.0;
      EXPECT_EQ(rate_point.rate_from_solids, 0.0) << rate_point.name;
      EXPECT_NEAR(
          reference.rate_coefficients.At(static_cast<int>(point), kUnknownNearFace),
          expected_coefficient,
          1e-15
      ) << rate_point.name;
    }
  }
  EXPECT_EQ(near_face_stretch_count, 2);
}

// Hand values of two liquid faces that the shear points of the plate and of the blob touch.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(CoupledTermsReference, VelocityOperator_HasTheHandEntriesOfTheLiquidFaces) {
  const CoupledTermsReference reference = BuildCoupledTermsReference({.viscosity = kViscosity});
  const DenseMatrix velocity_operator = BuildVelocityOperator(reference);
  const auto entry = [&velocity_operator](int first, int second) {
    return velocity_operator.At(first, second);
  };
  // A connection of the blob: 1000 x 0.01 x 0.05 = 0.5 kg (half a cell to the pressure of the gas). Face 01 has the
  // stretch x of cell 1 (0.1 x 100) and the shear points: xy (0.15) and xz (0.15) at the corner of cells 0 to 3 and 0
  // to 5, each with 5: 0.01 x 0.1 x 100 + 2 x 0.01 x 0.15 x 25 = 0.175.
  EXPECT_NEAR(entry(kUnknownFace01, kUnknownFace01), 0.5 + 0.175, 1e-15);
  // Face 23: 1 kg, the stretch x of cells 2 and 3 (0.1 each), the xy point beside the blob (0.0375) and the xz point
  // of cells 2, 3, 6 and 7 (weight 0.2: 0.01 x 0.2 x 25 = 0.05).
  EXPECT_NEAR(entry(kUnknownFace23, kUnknownFace23), 1.0 + 0.1 + 0.1 + 0.0375 + 0.05, 1e-15);
}

// The block of the free solid, whose origin (0.12, 0.08, 0.24) is its centre of mass and not the centre of the plate.
// A shear point at the plate reads the solid at Q = (x, y, 0.2): along x it has the coefficient 10 on V_x and
// 10 (r_z, -r_y) on (Omega_y, Omega_z), with r = Q - origin; along y, 10 on V_y and 10 (-r_z, r_x) on (Omega_x,
// Omega_z).
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(CoupledTermsReference, VelocityOperator_HasTheHandEntriesOfTheFreeSolid) {
  const CoupledTermsReference reference = BuildCoupledTermsReference({.viscosity = kViscosity});
  const DenseMatrix velocity_operator = BuildVelocityOperator(reference);
  const auto entry = [&velocity_operator](int first, int second) {
    return velocity_operator.At(first, second);
  };
  const int solid = kUnknownSolidMotion;
  // Six xz points read V_x with the coefficient 10 and weights 0.05, 0.1, 0.05, 0.05, 0.1, 0.05 (their sum is 0.4), the
  // six yz points read V_y the same way: 0.5 + 0.01 x 0.4 x 100. No shear point reads V_z; the four stretch z points of
  // cells 4 to 7 read it with +area / volume = +10 (weight 0.1 each): 0.5 + 4 x 0.01 x 0.1 x 100 = 0.9.
  EXPECT_NEAR(entry(solid, solid), 0.5 + 0.4, 1e-15);
  EXPECT_NEAR(entry(solid + 1, solid + 1), 0.5 + 0.4, 1e-15);
  EXPECT_NEAR(entry(solid + 2, solid + 2), 0.5 + 0.4, 1e-15);
  // The angular entries: for the xz points r_z = -0.04 and -r_y = 0.03 or -0.07 (y of the cells 0.05 and 0.15 about
  // 0.08), so (Omega_y, Omega_z) have 10 x (-0.04, 0.03 or -0.07) = (-0.4, 0.3 or -0.7); the yz points have
  // 10 x (0.04, r_x) = (0.4, -0.7 or 0.3) on (Omega_x, Omega_z), with r_x = -0.07 or 0.03. Each line of three points
  // across the plate has the weights 0.05, 0.1 and 0.05, 0.2 in all. Omega_z: the xz points give
  // 0.01 x 0.2 x (0.09 + 0.49) = 0.00116 and the yz points the same, 0.00232 in all. Omega_x: the six yz points,
  // 0.01 x 0.4 x 0.16 = 0.00064, and the four stretch z points: their top piece's centre (x, y, 0.2) has the arm
  // r = (x - 0.12, y - 0.08, -0.04), and the velocity along z there is V_z + r_y Omega_x - r_x Omega_y, so each has
  // 10 r_y on Omega_x and -10 r_x on Omega_y: r_y is -0.03 for cells 4 and 5 and 0.07 for cells 6 and 7, so
  // 0.01 x 0.1 x 100 x (2 x 0.0009 + 2 x 0.0049) = 0.00116. No stretch point reads Omega_z (its arm part along z is 0).
  EXPECT_NEAR(entry(solid + 5, solid + 5), 0.9e-3 + 0.00232, 1e-15);
  EXPECT_NEAR(entry(solid + 3, solid + 3), 1.2e-3 + 0.00064 + 0.00116, 1e-15);
  // V_z with Omega_x: 0.01 x 0.1 x 10 x 10 x (the sum of r_y, 0.08) = 0.008; with Omega_y, -r_x is 0.07 for cells 4
  // and 6 and -0.03 for cells 5 and 7, the same sum: 0.008.
  EXPECT_NEAR(entry(solid + 2, solid + 3), 0.008, 1e-15);
  EXPECT_NEAR(entry(solid + 2, solid + 4), 0.008, 1e-15);
  // The tensor's off-diagonal entries and the viscous part: I_xz = -5e-5, I_yz = 8e-5.
  EXPECT_NEAR(entry(solid + 3, solid + 5), -5e-5 - 0.00032, 1e-15);
  EXPECT_NEAR(entry(solid + 4, solid + 5), 8e-5 + 0.00032, 1e-15);
  // V_x with Omega_y: the six xz points, 0.01 x weight x 10 x (-0.4) summed over weights 0.4 (all have r_z = -0.04).
  EXPECT_NEAR(entry(solid, solid + 4), -0.016, 1e-15);
  // The coupling of a liquid face to the solid: the one point that reads face 45 and the solid, the xz point at
  // (0.1, 0.05, 0.2) of weight 0.1: face 45 has -10 and V_x 10, Omega_z 0.3 (the origin is the centre of mass):
  // 0.01 x 0.1 x (-10)(10) = -0.1 and 0.01 x 0.1 x (-10)(0.3) = -0.003.
  EXPECT_NEAR(entry(kUnknownFace45, solid), -0.1, 1e-15);
  EXPECT_NEAR(entry(kUnknownFace45, solid + 5), -0.003, 1e-15);
  // The coupling through a stretch point: face 15 is the low z piece of cell 5 (-10), whose top piece is on the solid
  // (+10 on V_z, 10 r_y = -0.3 on Omega_x): 0.01 x 0.1 x (-10)(10) = -0.1 on V_z, which no shear point reads. On
  // Omega_x the stretch point gives 0.01 x 0.1 x (-10)(-0.3) = 0.003, and the three yz points on the plate at x cell 1
  // (weights 0.05, 0.1, 0.05) read face 15 with -5 in their dz/dy (rule (b), the pair of faces 15 and 37) and Omega_x
  // with 0.4: 0.01 x 0.2 x (-5)(0.4) = -0.004. In all -0.001.
  EXPECT_NEAR(entry(kUnknownFace15, solid + 2), -0.1, 1e-15);
  EXPECT_NEAR(entry(kUnknownFace15, solid + 3), -0.001, 1e-15);
}

// The four stretch z points under the plate, by hand: each reads the liquid face below it with -area / volume = -10
// and the solid's velocity along z at the centre of its top piece with +10 (V_z + r_y Omega_x - r_x Omega_y, r from
// the origin (0.12, 0.08, 0.24)), and holds no part of the solid in g: the piece moves with the unknown motion, not at
// the motion before pressure. Cell 4 at (0.05, 0.05): r = (-0.07, -0.03), so -0.3 on Omega_x and 0.7 on Omega_y; cell
// 5 at (0.15, 0.05): -0.3, -0.3; cell 6 at (0.05, 0.15): 0.7, 0.7; cell 7 at (0.15, 0.15): 0.7, -0.3.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(CoupledTermsReference, StretchPointsUnderThePlate_ReadThePlateAtItsMotion) {
  const CoupledTermsReference reference = BuildCoupledTermsReference({.viscosity = kViscosity});
  struct HandStretch {
    int cell_number;
    int face_below;
    double on_angular_x;
    double on_angular_y;
  };
  const std::array<HandStretch, 4> hand = {
      HandStretch{.cell_number = 4, .face_below = kUnknownFace04, .on_angular_x = -0.3, .on_angular_y = 0.7},
      HandStretch{.cell_number = 5, .face_below = kUnknownFace15, .on_angular_x = -0.3, .on_angular_y = -0.3},
      HandStretch{.cell_number = 6, .face_below = kUnknownFace26, .on_angular_x = 0.7, .on_angular_y = 0.7},
      HandStretch{.cell_number = 7, .face_below = kUnknownFace37, .on_angular_x = 0.7, .on_angular_y = -0.3},
  };
  int found_count = 0;
  for (std::size_t point = 0; point < reference.rate_points.size(); ++point) {
    const ReferenceRatePoint& rate_point = reference.rate_points[point];
    if (rate_point.is_shear || rate_point.first_axis != 2 || rate_point.cell_number < 4) {
      continue;
    }
    const HandStretch& expected = hand[ToIndex(rate_point.cell_number - 4)];
    ++found_count;
    EXPECT_TRUE(rate_point.touches_free_solid) << rate_point.name;
    EXPECT_EQ(rate_point.rate_from_solids, 0.0) << rate_point.name;
    const auto coefficient = [&](int unknown) {
      return reference.rate_coefficients.At(static_cast<int>(point), unknown);
    };
    EXPECT_NEAR(coefficient(expected.face_below), -10.0, 1e-12) << rate_point.name;
    EXPECT_NEAR(coefficient(kUnknownSolidMotion + 0), 0.0, 1e-12) << rate_point.name;
    EXPECT_NEAR(coefficient(kUnknownSolidMotion + 1), 0.0, 1e-12) << rate_point.name;
    EXPECT_NEAR(coefficient(kUnknownSolidMotion + 2), 10.0, 1e-12) << rate_point.name;
    EXPECT_NEAR(coefficient(kUnknownSolidMotion + 3), expected.on_angular_x, 1e-12) << rate_point.name;
    EXPECT_NEAR(coefficient(kUnknownSolidMotion + 4), expected.on_angular_y, 1e-12) << rate_point.name;
    EXPECT_NEAR(coefficient(kUnknownSolidMotion + 5), 0.0, 1e-12) << rate_point.name;
  }
  EXPECT_EQ(found_count, 4);
}

// A mistake in the sign of the angular part of R shows in the entry of a liquid face with the angular velocity: the
// hand value is -0.003, and the mutant (R with the cross product turned the wrong way) gives +0.003.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(CoupledTermsReference, AngularSignOfTheSolid_IsFoundByTheHandEntryOfFace45) {
  CoupledTermsReference reference = BuildCoupledTermsReference({.viscosity = kViscosity});
  const int angular_z = kUnknownSolidMotion + 5;
  EXPECT_NEAR(BuildVelocityOperator(reference).At(kUnknownFace45, angular_z), -0.003, 1e-15);
  for (int point = 0; point < reference.rate_coefficients.output_count; ++point) {
    for (int number = 3; number < 6; ++number) {
      reference.rate_coefficients.At(point, kUnknownSolidMotion + number) *= -1;
    }
  }
  const double mutant_entry = BuildVelocityOperator(reference).At(kUnknownFace45, angular_z);
  EXPECT_NEAR(mutant_entry, 0.003, 1e-15);
  EXPECT_GT(std::abs(mutant_entry - (-0.003)), 5e-3);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(CoupledTermsReference, VelocityOperator_IsSymmetric) {
  const CoupledTermsReference reference = BuildCoupledTermsReference({.viscosity = kViscosity});
  const DenseMatrix velocity_operator = BuildVelocityOperator(reference);
  EXPECT_EQ(ComputeLargestAsymmetry(velocity_operator), 0);
  // The sum of the rate point outer products is the product E^T (W E), formed here in the other order.
  DenseMatrix weighted_coefficients = reference.rate_coefficients;
  for (int point = 0; point < weighted_coefficients.output_count; ++point) {
    for (int unknown = 0; unknown < kUnknownCount; ++unknown) {
      weighted_coefficients.At(point, unknown) *= kStepDuration * reference.rate_weights[ToIndex(point)];
    }
  }
  const DenseMatrix transposed = ComputeTranspose(reference.rate_coefficients);
  for (int first = 0; first < kUnknownCount; ++first) {
    for (int second = 0; second < kUnknownCount; ++second) {
      double expected = reference.inertia.At(first, second);
      for (int point = 0; point < weighted_coefficients.output_count; ++point) {
        expected += transposed.At(first, point) * weighted_coefficients.At(point, second);
      }
      EXPECT_NEAR(velocity_operator.At(first, second), expected, 1e-15) << first << ", " << second;
    }
  }
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(CoupledTermsReference, VelocityOperator_IsPositiveDefinite) {
  const CoupledTermsReference reference = BuildCoupledTermsReference({.viscosity = kViscosity});
  const std::optional<DenseMatrix> factor = FindCholeskyFactor(BuildVelocityOperator(reference));
  ASSERT_TRUE(factor.has_value());
  double smallest_pivot = factor->At(0, 0);
  for (int pivot = 0; pivot < kUnknownCount; ++pivot) {
    smallest_pivot = std::min(smallest_pivot, factor->At(pivot, pivot));
  }
  EXPECT_GT(smallest_pivot, 0);
}

// The flow equation of a cell, a blob and the solid is the transpose of the push column: the force of the pressures on
// an unknown was built from the forces, D from the flow of volume, and they are minus each other entry by entry. This
// is what makes the system symmetric, and a wrong sign anywhere breaks it. D is pressure's inflow minus outflow (the
// display equations of design 06 D5 use outflow minus inflow), so the push is -D^T and the step has - dt D^T z.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(CoupledTermsReference, PushIsMinusTheFlowOperatorTransposed) {
  const CoupledTermsReference reference = BuildCoupledTermsReference({});
  const DenseMatrix flow_transposed = ComputeTranspose(reference.flow_operator);
  for (int unknown = 0; unknown < kUnknownCount; ++unknown) {
    for (int pressure = 0; pressure < kPressureCount; ++pressure) {
      EXPECT_EQ(reference.push_per_pressure.At(unknown, pressure), -flow_transposed.At(unknown, pressure))
          << reference.unknown_names[ToIndex(unknown)] << " by " << reference.pressure_names[ToIndex(pressure)];
    }
  }
  // Hand values: the blob (cell 0) is the low end of its three connections; the near face blocks 0.004 m2 between
  // cells 1 and 3; each of the cells 4 to 7 has a 0.01 m2 piece on the plate.
  EXPECT_DOUBLE_EQ(reference.flow_operator.At(kPressureBlob, kUnknownFace01), -kFaceArea);
  EXPECT_DOUBLE_EQ(reference.flow_operator.At(kPressureBlob, kUnknownFace02), -kFaceArea);
  EXPECT_DOUBLE_EQ(reference.flow_operator.At(kPressureBlob, kUnknownFace04), -kFaceArea);
  EXPECT_DOUBLE_EQ(reference.flow_operator.At(kPressureCell1, kUnknownNearFace), -kBlockedArea);
  EXPECT_DOUBLE_EQ(reference.flow_operator.At(kPressureCell3, kUnknownNearFace), kBlockedArea);
  // The plate is pushed up (+z) by the pressure of each cell under it: A e_z at the centre of the piece, and the torque
  // r x force about the origin (0.12, 0.08, 0.24). Cell 4: r = (-0.07, -0.03, -0.04), so
  // r x (0, 0, A) = (r_y, -r_x, 0) A = (-0.03, 0.07, 0) A. Cell 7: r = (0.03, 0.07, -0.04), so (0.07, -0.03, 0) A.
  const int solid = kUnknownSolidMotion;
  EXPECT_DOUBLE_EQ(reference.push_per_pressure.At(solid + 2, kPressureCell4), kFaceArea);
  EXPECT_NEAR(reference.push_per_pressure.At(solid + 3, kPressureCell4), -0.03 * kFaceArea, 1e-17);
  EXPECT_NEAR(reference.push_per_pressure.At(solid + 4, kPressureCell4), 0.07 * kFaceArea, 1e-17);
  EXPECT_EQ(reference.push_per_pressure.At(solid + 5, kPressureCell4), 0);
  EXPECT_NEAR(reference.push_per_pressure.At(solid + 3, kPressureCell7), 0.07 * kFaceArea, 1e-17);
  EXPECT_NEAR(reference.push_per_pressure.At(solid + 4, kPressureCell7), -0.03 * kFaceArea, 1e-17);
  EXPECT_EQ(reference.push_per_pressure.At(solid, kPressureCell7), 0);
  // The given part of the push: the blob's reference offset of 5 Pa on its three connections, + at the low end.
  EXPECT_NEAR(reference.given_push[ToIndex(kUnknownFace01)], 0.05, 1e-17);
  EXPECT_NEAR(reference.given_push[ToIndex(kUnknownFace02)], 0.05, 1e-17);
  EXPECT_NEAR(reference.given_push[ToIndex(kUnknownFace04)], 0.05, 1e-17);
}

// A wrong derivation shows: with the flow of the near face given the wrong sign, the push is no longer minus D^T and
// the operator of the pressures is not symmetric.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(CoupledTermsReference, NearFaceFlowWithWrongSign_MakesThePressureOperatorAsymmetric) {
  CoupledTermsReference reference = BuildCoupledTermsReference({.viscosity = kViscosity});
  reference.flow_operator.At(kPressureCell1, kUnknownNearFace) = kBlockedArea;
  const std::optional<DenseMatrix> pressure_operator =
      BuildPressureOperator(reference, BuildVelocityOperator(reference));
  ASSERT_TRUE(pressure_operator.has_value());
  EXPECT_GT(ComputeLargestAsymmetry(*pressure_operator), 1e-8);
}

// The sign of the stretch invariant with a solid: in every cell with an equation, the flow imbalance is minus the open
// volume times the sum of its three stretch rates, the part of the free solid and of the near face included.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(CoupledTermsReference, StretchRates_AddUpToMinusTheFlowImbalance) {
  const CoupledTermsReference reference = BuildCoupledTermsReference({.viscosity = kViscosity});
  const std::vector<double> rates = ComputeRatesAt(reference, reference.velocity_before);
  constexpr double kCellVolume = 0.001;  // m3.
  for (int cell = 1; cell <= 7; ++cell) {
    double stretch_sum = 0;
    for (std::size_t point = 0; point < reference.rate_points.size(); ++point) {
      const ReferenceRatePoint& rate_point = reference.rate_points[point];
      if (!rate_point.is_shear && rate_point.cell_number == cell) {
        stretch_sum += rates[point];
      }
    }
    double flow_imbalance = 0;
    for (int unknown = 0; unknown < kUnknownCount; ++unknown) {
      flow_imbalance += reference.flow_operator.At(cell - 1, unknown) * reference.velocity_before[ToIndex(unknown)];
    }
    EXPECT_NEAR(flow_imbalance, -kCellVolume * stretch_sum, 1e-15) << reference.pressure_names[ToIndex(cell - 1)];
  }
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(CoupledTermsReference, PressureOperator_IsSymmetric) {
  const CoupledTermsReference reference = BuildCoupledTermsReference({.viscosity = kViscosity});
  const std::optional<DenseMatrix> pressure_operator =
      BuildPressureOperator(reference, BuildVelocityOperator(reference));
  ASSERT_TRUE(pressure_operator.has_value());
  EXPECT_LE(ComputeLargestAsymmetry(*pressure_operator), 1e-13 * FindLargestAbsolute(*pressure_operator));
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(CoupledTermsReference, PressureOperator_IsPositiveDefinite) {
  const CoupledTermsReference reference = BuildCoupledTermsReference({.viscosity = kViscosity});
  const std::optional<DenseMatrix> pressure_operator =
      BuildPressureOperator(reference, BuildVelocityOperator(reference));
  ASSERT_TRUE(pressure_operator.has_value());
  const std::optional<DenseMatrix> factor = FindCholeskyFactor(*pressure_operator);
  ASSERT_TRUE(factor.has_value());
  double smallest_pivot = factor->At(0, 0);
  for (int pivot = 0; pivot < kPressureCount; ++pivot) {
    smallest_pivot = std::min(smallest_pivot, factor->At(pivot, pivot));
  }
  EXPECT_GT(smallest_pivot, 0);
}

// With no viscosity the operator is the one of the eliminated forms: a two-point weight dt A^2 / m for each liquid face
// and for the near face (A24, eq:material-face), the squeeze allowance of the blob, and the rank-one terms of the
// solid. The entries below are those of the blob and of cells 1 and 3, which the solid does not touch.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(CoupledTermsReference, PressureOperatorWithoutViscosity_HasTheTwoPointWeights) {
  const CoupledTermsReference reference = BuildCoupledTermsReference({.viscosity = 0});
  const std::optional<DenseMatrix> pressure_operator =
      BuildPressureOperator(reference, BuildVelocityOperator(reference));
  ASSERT_TRUE(pressure_operator.has_value());
  const double gas_squeeze_allowance = 0.001 / (1.4 * 101325 * kStepDuration);
  // The three connections of the blob, each of 0.5 kg: weight 0.01 x 0.01^2 / 0.5 = 2e-6 each, to cells 1, 2 and 4.
  EXPECT_NEAR(pressure_operator->At(kPressureBlob, kPressureBlob), gas_squeeze_allowance + 6e-6, 1e-20);
  EXPECT_NEAR(pressure_operator->At(kPressureBlob, kPressureCell1), -2e-6, 1e-20);
  EXPECT_NEAR(pressure_operator->At(kPressureBlob, kPressureCell2), -2e-6, 1e-20);
  EXPECT_NEAR(pressure_operator->At(kPressureBlob, kPressureCell4), -2e-6, 1e-20);
  // Cells 1 and 3: only the near face joins them, with the weight 0.01 x 0.004^2 / 0.12 = 1.3333e-6.
  const double near_face_weight = kStepDuration * kBlockedArea * kBlockedArea / 0.12;
  EXPECT_NEAR(near_face_weight, 1.33333333333e-6, 1e-17);
  EXPECT_NEAR(pressure_operator->At(kPressureCell1, kPressureCell3), -near_face_weight, 1e-20);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(CoupledTermsReference, DenseStep_SatisfiesBothEquationsByTwoRoutes) {
  const CoupledTermsReference reference = BuildCoupledTermsReference({.viscosity = kViscosity});
  const std::optional<DenseStepResult> through_pressure = SolveStepThroughPressure(reference);
  const std::optional<DenseStepResult> through_saddle_point = SolveStepThroughSaddlePoint(reference);
  ASSERT_TRUE(through_pressure.has_value());
  ASSERT_TRUE(through_saddle_point.has_value());
  const double momentum_scale = FindLargestAbsolute(ComputeBaseMomentum(reference));
  const double flow_scale = FindLargestAbsolute(reference.given_flow);
  EXPECT_LE(through_pressure->largest_momentum_error, 1e-12 * momentum_scale);
  EXPECT_LE(through_saddle_point->largest_momentum_error, 1e-12 * momentum_scale);
  EXPECT_LE(through_pressure->largest_flow_error, 1e-12 * flow_scale);
  EXPECT_LE(through_saddle_point->largest_flow_error, 1e-12 * flow_scale);
  const double velocity_scale = FindLargestAbsolute(through_pressure->velocity);
  const double pressure_scale = FindLargestAbsolute(through_pressure->pressure);
  for (int unknown = 0; unknown < kUnknownCount; ++unknown) {
    EXPECT_NEAR(
        through_pressure->velocity[ToIndex(unknown)],
        through_saddle_point->velocity[ToIndex(unknown)],
        1e-10 * velocity_scale
    ) << reference.unknown_names[ToIndex(unknown)];
  }
  for (int pressure = 0; pressure < kPressureCount; ++pressure) {
    EXPECT_NEAR(
        through_pressure->pressure[ToIndex(pressure)],
        through_saddle_point->pressure[ToIndex(pressure)],
        1e-10 * pressure_scale
    ) << reference.pressure_names[ToIndex(pressure)];
  }
}

// The driven open twin: both routes of the dense step solve it, the plate's six numbers come back as given, and the
// velocity operator and the operator of the pressures are symmetric, and the pressure operator is positive (it has a
// Cholesky factor). The twin is what the joint solve is compared with.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(CoupledTermsReference, OpenTwinDenseStep_KeepsTheGivenSolidMotion) {
  const CoupledTermsReference reference = BuildCoupledTermsReference({.viscosity = kViscosity, .is_open_twin = true});
  const DenseMatrix velocity_operator = BuildVelocityOperator(reference);
  EXPECT_LE(ComputeLargestAsymmetry(velocity_operator), 1e-15);
  const std::optional<DenseMatrix> pressure_operator = BuildPressureOperator(reference, velocity_operator);
  ASSERT_TRUE(pressure_operator.has_value());
  EXPECT_LE(ComputeLargestAsymmetry(*pressure_operator), 1e-13 * FindLargestAbsolute(*pressure_operator));
  EXPECT_TRUE(FindCholeskyFactor(*pressure_operator).has_value());
  const std::optional<DenseStepResult> through_pressure = SolveStepThroughPressure(reference);
  const std::optional<DenseStepResult> through_saddle_point = SolveStepThroughSaddlePoint(reference);
  ASSERT_TRUE(through_pressure.has_value());
  ASSERT_TRUE(through_saddle_point.has_value());
  const double momentum_scale = FindLargestAbsolute(ComputeBaseMomentum(reference));
  const double flow_scale = FindLargestAbsolute(reference.given_flow);
  EXPECT_LE(through_pressure->largest_momentum_error, 1e-12 * momentum_scale);
  EXPECT_LE(through_saddle_point->largest_momentum_error, 1e-12 * momentum_scale);
  EXPECT_LE(through_pressure->largest_flow_error, 1e-12 * flow_scale);
  EXPECT_LE(through_saddle_point->largest_flow_error, 1e-12 * flow_scale);
  const double velocity_scale = FindLargestAbsolute(through_pressure->velocity);
  const double pressure_scale = FindLargestAbsolute(through_pressure->pressure);
  for (int unknown = 0; unknown < kUnknownCount; ++unknown) {
    EXPECT_NEAR(
        through_pressure->velocity[ToIndex(unknown)],
        through_saddle_point->velocity[ToIndex(unknown)],
        1e-10 * velocity_scale
    ) << reference.unknown_names[ToIndex(unknown)];
  }
  for (int pressure = 0; pressure < kPressureCount; ++pressure) {
    EXPECT_NEAR(
        through_pressure->pressure[ToIndex(pressure)],
        through_saddle_point->pressure[ToIndex(pressure)],
        1e-10 * pressure_scale
    ) << reference.pressure_names[ToIndex(pressure)];
  }
  // The plate's motion is given: its six numbers are those before the step, to the bit of the solve.
  for (int number = 0; number < 6; ++number) {
    const auto index = ToIndex(kUnknownSolidMotion + number);
    EXPECT_NEAR(through_pressure->velocity[index], reference.velocity_before[index], 1e-14);
  }
  // No unknown of the twin carries a coefficient on the plate's six numbers.
  for (const ReferenceRatePoint& rate_point : reference.rate_points) {
    for (const ReferenceRatePointEntry& entry : rate_point.entries) {
      EXPECT_LT(entry.unknown_index, kUnknownSolidMotion) << rate_point.name;
    }
  }
}

// The sum, over the hand rate points, of dt x weight x (the point's coefficient of `unknown`) x (its rate): the
// viscous push on an unknown is minus this. Written from the entries of the points, not from the dense matrices.
double ComputeViscousMomentumChange(
    const CoupledTermsReference& reference,
    const std::vector<double>& rates,
    int unknown_index
) {
  double sum = 0;
  for (std::size_t point = 0; point < reference.rate_points.size(); ++point) {
    for (const ReferenceRatePointEntry& entry : reference.rate_points[point].entries) {
      if (entry.unknown_index == unknown_index) {
        sum += kStepDuration * reference.rate_points[point].weight * entry.coefficient * rates[point];
      }
    }
  }
  return sum;
}

// The three coupled terms of the solved step, each by its own balance (hand formulas, not the operators the solves
// use).
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(CoupledTermsReference, DenseStep_BalancesEachCoupledTerm) {
  const CoupledTermsReference reference = BuildCoupledTermsReference({.viscosity = kViscosity});
  const std::optional<DenseStepResult> result = SolveStepThroughPressure(reference);
  ASSERT_TRUE(result.has_value());
  const std::vector<double>& velocity = result->velocity;
  const std::vector<double>& pressure = result->pressure;
  const std::vector<double> rates = ComputeRatesAt(reference, velocity);
  // The near face: m (w - w_before) = dt A_k (p_1 - p_3) - the viscous momentum change of the rate points that read
  // it (two shear points and two stretch points).
  const double near_face_momentum_change =
      0.12 * (velocity[ToIndex(kUnknownNearFace)] - reference.velocity_before[ToIndex(kUnknownNearFace)]);
  const double near_face_momentum_applied =
      kStepDuration * kBlockedArea * (pressure[ToIndex(kPressureCell1)] - pressure[ToIndex(kPressureCell3)])
      - ComputeViscousMomentumChange(reference, rates, kUnknownNearFace);
  EXPECT_NEAR(near_face_momentum_change, near_face_momentum_applied, 1e-14);
  // The solid: M (xi - xi_before) = the pressure momentum change - the viscous momentum change (-dt R^T E_s^T W (E x +
  // g)).
  for (int number = 0; number < 6; ++number) {
    double momentum_change = 0;
    for (int other = 0; other < 6; ++other) {
      momentum_change += reference.inertia.At(kUnknownSolidMotion + number, kUnknownSolidMotion + other)
          * (velocity[ToIndex(kUnknownSolidMotion + other)]
             - reference.velocity_before[ToIndex(kUnknownSolidMotion + other)]);
    }
    double pressure_momentum = 0;
    for (int cell = 4; cell <= 7; ++cell) {
      pressure_momentum += kStepDuration * reference.push_per_pressure.At(kUnknownSolidMotion + number, cell - 1)
          * pressure[ToIndex(cell - 1)];
    }
    const double viscous_momentum = ComputeViscousMomentumChange(reference, rates, kUnknownSolidMotion + number);
    EXPECT_NEAR(momentum_change, pressure_momentum - viscous_momentum, 1e-15) << number;
  }
  // The blob: -A (u_01 + u_02 + u_04) (it is the low end of the three connections) plus the heat and boundary volume
  // rates equals S (q - q_carried).
  const double gas_squeeze_allowance = 0.001 / (1.4 * 101325 * kStepDuration);
  const double inflow = -kFaceArea
      * (velocity[ToIndex(kUnknownFace01)] + velocity[ToIndex(kUnknownFace02)] + velocity[ToIndex(kUnknownFace04)]);
  EXPECT_NEAR(inflow + 2e-6 + 0.5e-6, gas_squeeze_allowance * (pressure[ToIndex(kPressureBlob)] - 30), 1e-17);
  // The power lost is a sum of squares, positive here.
  EXPECT_GT(ComputePowerLostAt(reference, velocity), 0);
}

// With no viscosity the unknowns answer the pressures directly, as in the eliminated forms of pressure
// (eq:material-face, eq:correct) and as a free solid does under its push.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(CoupledTermsReference, DenseStepWithoutViscosity_GivesTheEliminatedVelocities) {
  const CoupledTermsReference reference = BuildCoupledTermsReference({.viscosity = 0});
  const std::optional<DenseStepResult> result = SolveStepThroughPressure(reference);
  ASSERT_TRUE(result.has_value());
  const std::vector<double>& velocity = result->velocity;
  const std::vector<double>& pressure = result->pressure;
  const auto before = [&reference](int unknown) {
    return reference.velocity_before[ToIndex(unknown)];
  };
  // w = w_before + dt A_k / m_k (p_1 - p_3).
  EXPECT_NEAR(
      velocity[ToIndex(kUnknownNearFace)],
      before(kUnknownNearFace)
          + kStepDuration * kBlockedArea / 0.12
              * (pressure[ToIndex(kPressureCell1)] - pressure[ToIndex(kPressureCell3)]),
      1e-14
  );
  // Face 01 (the blob is the low end, with the reference offset 5 Pa, 0.5 kg): u = u_before + dt A / m (q + 5 - p_1).
  EXPECT_NEAR(
      velocity[ToIndex(kUnknownFace01)],
      before(kUnknownFace01)
          + kStepDuration * kFaceArea / 0.5
              * (pressure[ToIndex(kPressureBlob)] + 5 - pressure[ToIndex(kPressureCell1)]),
      1e-14
  );
  // The solid's linear velocity: only z is pushed, by the four cells under the plate; x and y stay.
  double pressure_sum_under_plate = 0;
  for (int cell = 4; cell <= 7; ++cell) {
    pressure_sum_under_plate += pressure[ToIndex(cell - 1)];
  }
  EXPECT_NEAR(
      velocity[ToIndex(kUnknownSolidMotion + 2)],
      before(kUnknownSolidMotion + 2) + kStepDuration * kFaceArea / 0.5 * pressure_sum_under_plate,
      1e-14
  );
  EXPECT_NEAR(velocity[ToIndex(kUnknownSolidMotion)], before(kUnknownSolidMotion), 1e-14);
  EXPECT_NEAR(velocity[ToIndex(kUnknownSolidMotion + 1)], before(kUnknownSolidMotion + 1), 1e-14);
  EXPECT_EQ(ComputePowerLostAt(reference, velocity), 0);
}

// ---- The scene as the builders make it ----

// The rate points of the scene that the builder makes, read back with the scale divided out.
struct BuilderTable {
  std::unique_ptr<testing::RatePointFixture> fixture;
  RatePointsSnapshot snapshot;
  grid::GridTables tables;
};

std::optional<BuilderTable> BuildBuilderTable(const testing::CoupledTermsSceneSettings& settings) {
  BuilderTable table;
  table.fixture = testing::BuildRatePointFixture(settings);
  if (table.fixture == nullptr) {
    return std::nullopt;
  }
  testing::ApplyLiquidViscosity(*table.fixture, kViscosity);
  if (!testing::ApplyRatePointsAndWorkArrays(*table.fixture).has_value()) {
    return std::nullopt;
  }
  table.snapshot = ReadRatePoints(table.fixture->buffers());
  table.tables = table.fixture->staggered_grid().tables(RunOn::kCpu);
  return table;
}

// The twin of the scene: the face between cells 1 and 3 open and no material, which BuildRatePoints builds today.
testing::CoupledTermsSceneSettings BuildTwinSettings() {
  testing::CoupledTermsSceneSettings settings;
  settings.has_near_material_face = false;
  return settings;
}

// The cell number of the scene (x + 2 y + 4 z) of a builder point's cell.
int ToSceneCellNumber(const grid::CellId cell) {
  const grid::CellCoord coord = grid::ToCellCoord(cell);
  return static_cast<int>(coord.x) + (2 * static_cast<int>(coord.y)) + (4 * static_cast<int>(coord.z));
}

bool ComputeIsSamePosition(Vec3 first, Vec3 second) {
  return std::abs(first.x - second.x) < 1e-12 && std::abs(first.y - second.y) < 1e-12
      && std::abs(first.z - second.z) < 1e-12;
}

// The builder's coefficient of the face at `position` (axis `axis`) in `point`, summed over the point's entries, or 0.
double FindBuilderCoefficientAt(const BuilderTable& table, const DeformationRatePoint& point, int axis, Vec3 position) {
  double sum = 0;
  for (std::int32_t entry = 0; entry < point.coefficient_count; ++entry) {
    const FaceCoefficient& coefficient =
        table.snapshot
            .coefficients[static_cast<std::size_t>(point.first_coefficient) + static_cast<std::size_t>(entry)];
    if (coefficient.face_piece_index.value >= kFirstMaterialUnknown) {
      continue;  // The coefficient of a near face's unknown, compared on its own.
    }
    const Vec3 face_position = grid::ComputeFacePosition(table.tables, coefficient.face_piece_index);
    const bool is_same_face = static_cast<int>(grid::ToAxis(coefficient.face_piece_index)) == axis
        && ComputeIsSamePosition(face_position, position);
    if (is_same_face) {
      sum += coefficient.coefficient;
    }
  }
  return sum;
}

// The axis of each face unknown of the reference (the faces of the scene: see kInteriorFaces in the .cc file); read
// from the centre, which is on the face plane: the coordinate that is a multiple of the cell width.
int FindFaceAxis(Vec3 position) {
  const auto is_on_plane = [](double coordinate) {
    const double cells = coordinate / 0.1;
    return std::abs(cells - std::round(cells)) < 1e-9;
  };
  if (is_on_plane(position.x)) {
    return 0;
  }
  return is_on_plane(position.y) ? 1 : 2;
}

// The builder's coefficient on the unknown of the near face in `point` (the sum of its material unknown entries),
// plain.
double FindBuilderNearFaceCoefficient(const BuilderTable& table, const DeformationRatePoint& point) {
  double sum = 0;
  for (std::int32_t entry = 0; entry < point.coefficient_count; ++entry) {
    const FaceCoefficient& coefficient =
        table.snapshot
            .coefficients[static_cast<std::size_t>(point.first_coefficient) + static_cast<std::size_t>(entry)];
    if (coefficient.face_piece_index.value >= kFirstMaterialUnknown) {
      sum += coefficient.coefficient;
    }
  }
  return sum;
}

// The builder's stored coefficient k (below 6) of the solid beside rate point `point_index`, with the scale divided out
// (0 when the point stores no solid or its scale is 0).
double FindBuilderSolidCoefficient(const BuilderTable& table, std::size_t point_index, int k) {
  const ViscosityArrays& arrays = table.fixture->buffers().arrays();
  const DeformationRatePoint& point = table.snapshot.points[point_index];
  const double scale = std::sqrt(table.fixture->scene->step_duration * point.point_weight);
  if (arrays.solid_index_of_point.data()[point_index] < 0 || !(scale > 0.0)) {
    return 0.0;
  }
  return arrays.solid_point_coefficients.data()[(point_index * kSolidPointValues) + static_cast<std::size_t>(k)]
      / scale;
}

// Which hand points a comparison takes in full.
enum class PointSelection : std::uint8_t {
  kAwayFromNearFace,  // The points that do not touch the near face (the free solid they may touch is read).
  kAll,
};

bool ComputeIsSelected(const ReferenceRatePoint& point, PointSelection selection) {
  if (selection == PointSelection::kAll) {
    return true;
  }
  return !point.touches_near_face;
}

// A double with 17 significant digits, so that two doubles that differ by one bit print differently.
std::string ToFullPrecision(double value) {
  std::array<char, 32> text{};
  std::snprintf(text.data(), text.size(), "%.17g", value);
  return {text.data()};
}

// "name: built B, hand H" for one value of a point.
std::string ToDifference(const std::string& name, double built_value, double hand_value) {
  return " " + name + ": built " + ToFullPrecision(built_value) + ", hand " + ToFullPrecision(hand_value) + ";";
}

// What a comparison of the hand table with the builder's found.
struct TableComparison {
  int compared_point_count = 0;  // Points compared in full.
  int compared_face_count = 0;  // Face inertias compared.
  std::vector<std::string> mismatches;  // One line for each point or face that differs.
};

// Compares the rate points. A DeformationRatePoint has no position, so its cell and axes stand for it: the two lists
// are in the builder's order, and the kind, cell and axes of every point must agree. The points of `selection` are
// compared in full: the weight, the rate from solids (g) and the coefficient of every liquid face, at the closeness of
// design 06 section 6, and the squares of the builder's coefficients must add up to the hand's (which fails for a
// builder coefficient that the hand point lacks, or for one that differs). The weight of every point is compared,
// selected or not. Each point that differs adds one line to `comparison.mismatches`, with the builder's and the hand
// value at 17 digits.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): one check for each value of a point.
void ApplyRatePointComparison(
    const CoupledTermsReference& reference,
    const BuilderTable& table,
    PointSelection selection,
    TableComparison& comparison
) {
  if (table.snapshot.points.size() != reference.rate_points.size()) {
    comparison.mismatches.push_back(
        "the builder has " + std::to_string(table.snapshot.points.size()) + " points, the hand table "
        + std::to_string(reference.rate_points.size())
    );
    return;
  }
  for (std::size_t index = 0; index < reference.rate_points.size(); ++index) {
    const ReferenceRatePoint& hand = reference.rate_points[index];
    const DeformationRatePoint& built = table.snapshot.points[index];
    const bool is_same_point = static_cast<int>(built.kind) == (hand.is_shear ? 1 : 0)
        && ToSceneCellNumber(built.cell) == hand.cell_number && static_cast<int>(built.first_axis) == hand.first_axis
        && static_cast<int>(built.second_axis) == hand.second_axis;
    if (!is_same_point) {
      comparison.mismatches.push_back(hand.name + ": the builder's point has another kind, cell or axes");
      continue;
    }
    std::string differences;
    if (!ComputeIsClose(built.point_weight, hand.weight)) {
      differences += ToDifference("weight", built.point_weight, hand.weight);
    }
    if (!ComputeIsSelected(hand, selection)) {
      // The weight counts liquid quarters and none of them depends on how a builder reads the near face or the solid,
      // so every point's weight is compared.
      if (!differences.empty()) {
        comparison.mismatches.push_back(hand.name + ": the builder differs:" + differences);
      }
      continue;
    }
    ++comparison.compared_point_count;
    if (!ComputeIsClose(built.rate_from_solids, hand.rate_from_solids)) {
      differences += ToDifference("g", built.rate_from_solids, hand.rate_from_solids);
    }
    std::vector<double> hand_sum_of_face(ToIndex(reference.liquid_face_count), 0.0);
    for (const ReferenceRatePointEntry& entry : hand.entries) {
      if (entry.unknown_index < reference.liquid_face_count) {
        hand_sum_of_face[ToIndex(entry.unknown_index)] += entry.coefficient;
      }
    }
    double hand_sum_of_squares = 0;
    // The coefficient on the near face's unknown w, and the six on the free solid's (V, Omega), when the scene has
    // them.
    if (reference.liquid_face_count == kInteriorFaceCount) {
      double hand_near_face = 0;
      for (const ReferenceRatePointEntry& entry : hand.entries) {
        if (entry.unknown_index == kUnknownNearFace) {
          hand_near_face += entry.coefficient;
        }
      }
      const double built_near_face = FindBuilderNearFaceCoefficient(table, built);
      if (!ComputeIsClose(built_near_face, hand_near_face)) {
        differences += ToDifference("coefficient on the near face", built_near_face, hand_near_face);
      }
      hand_sum_of_squares += hand_near_face * hand_near_face;
      for (int k = 0; k < 6; ++k) {
        double hand_solid = 0;
        for (const ReferenceRatePointEntry& entry : hand.entries) {
          if (entry.unknown_index == kUnknownSolidMotion + k) {
            hand_solid += entry.coefficient;
          }
        }
        const double built_solid = FindBuilderSolidCoefficient(table, index, k);
        if (!ComputeIsClose(built_solid, hand_solid)) {
          differences += ToDifference("solid coefficient " + std::to_string(k), built_solid, hand_solid);
        }
      }
    }
    for (int face = 0; face < reference.liquid_face_count; ++face) {
      const Vec3 position = reference.unknown_positions[ToIndex(face)];
      const double built_coefficient = FindBuilderCoefficientAt(table, built, FindFaceAxis(position), position);
      const double hand_coefficient = hand_sum_of_face[ToIndex(face)];
      if (!ComputeIsClose(built_coefficient, hand_coefficient)) {
        differences += ToDifference(
            "coefficient on " + reference.unknown_names[ToIndex(face)],
            built_coefficient,
            hand_coefficient
        );
      }
      hand_sum_of_squares += hand_coefficient * hand_coefficient;
    }
    double built_sum_of_squares = 0;
    for (std::int32_t entry = 0; entry < built.coefficient_count; ++entry) {
      const double coefficient =
          table.snapshot
              .coefficients[static_cast<std::size_t>(built.first_coefficient) + static_cast<std::size_t>(entry)]
              .coefficient;
      built_sum_of_squares += coefficient * coefficient;
    }
    if (!ComputeIsClose(built_sum_of_squares, hand_sum_of_squares)) {
      differences += ToDifference("sum of the squares of the coefficients", built_sum_of_squares, hand_sum_of_squares);
    }
    if (!differences.empty()) {
      comparison.mismatches.push_back(hand.name + ": the builder differs:" + differences);
    }
  }
}

// Compares the face inertia of the built scene (ComputeFaceInertia of pressure) with the hand rule, density x open area
// x the distance between the two pressures: 1 kg, and 0.5 kg for a connection of the blob. Every hand face is found
// once among the built faces with an inertia, by position and axis. A built face with an inertia that the hand table
// lacks is a mismatch, except the face between cells 1 and 3 when the reference has the scene's near face: open in the
// twin (and then a hand face, the twelfth), closed (no inertia) in the full scene.
void ApplyFaceInertiaComparison(
    const CoupledTermsReference& reference,
    const BuilderTable& table,
    TableComparison& comparison
) {
  const std::size_t face_place_count =
      std::size_t{table.fixture->staggered_grid().counts().cell_blocks} * grid::kFacePlacesPerBlock;
  const Vec3 near_face_position = reference.unknown_positions[ToIndex(kUnknownNearFace)];
  const bool has_open_near_face = reference.liquid_face_count > kInteriorFaceCount;
  std::vector<int> found_count(ToIndex(reference.liquid_face_count), 0);
  for (std::size_t place = 0; place < face_place_count; ++place) {
    const double built_inertia = table.fixture->face_inertia_data()[place];
    if (!(built_inertia > 0)) {
      continue;
    }
    const grid::FacePlaceIndex face{static_cast<std::uint32_t>(place)};
    const Vec3 position = grid::ComputeFacePosition(table.tables, face);
    const int axis = static_cast<int>(grid::ToAxis(face));
    const bool is_near_face = !has_open_near_face && axis == 1 && ComputeIsSamePosition(position, near_face_position);
    if (is_near_face) {
      continue;
    }
    bool is_hand_face = false;
    for (int unknown = 0; unknown < reference.liquid_face_count; ++unknown) {
      const Vec3 hand_position = reference.unknown_positions[ToIndex(unknown)];
      if (axis != FindFaceAxis(hand_position) || !ComputeIsSamePosition(position, hand_position)) {
        continue;
      }
      is_hand_face = true;
      ++found_count[ToIndex(unknown)];
      ++comparison.compared_face_count;
      if (!ComputeIsClose(built_inertia, reference.inertia.At(unknown, unknown))) {
        comparison.mismatches.push_back(
            reference.unknown_names[ToIndex(unknown)] + ": the builder's face inertia is "
            + std::to_string(built_inertia)
        );
      }
    }
    if (!is_hand_face) {
      comparison.mismatches.push_back("face place " + std::to_string(place) + " has an inertia but no hand unknown");
    }
  }
  for (int unknown = 0; unknown < reference.liquid_face_count; ++unknown) {
    if (found_count[ToIndex(unknown)] != 1) {
      comparison.mismatches.push_back(reference.unknown_names[ToIndex(unknown)] + " is not found once");
    }
  }
}

TableComparison
BuildTableComparison(const CoupledTermsReference& reference, const BuilderTable& table, PointSelection selection) {
  TableComparison comparison;
  ApplyRatePointComparison(reference, table, selection, comparison);
  ApplyFaceInertiaComparison(reference, table, comparison);
  return comparison;
}

std::string ToMessage(const std::vector<std::string>& lines) {
  std::string joined;
  for (const std::string& line : lines) {
    joined += line + "\n";
  }
  return joined;
}

// The hand points that do not touch the near face, counted by the rule of ReferenceRatePoint: the points that the twin
// check compares in full.
int ComputePointCountAwayFromNearFace(const CoupledTermsReference& reference) {
  int count = 0;
  for (const ReferenceRatePoint& point : reference.rate_points) {
    count += ComputeIsSelected(point, PointSelection::kAwayFromNearFace) ? 1 : 0;
  }
  return count;
}

// The open twin with the free plate (the face between cells 1 and 3 open, no material, the plate still a free solid) is
// what BuildRatePoints builds. Every hand point that does not touch the near face (the 16 on the free plate included,
// with their coefficients on its six numbers), and every hand face inertia (none of them is the near face or a face of
// the plate), equals the builder's on the twin. The cell
// and axes of a point stand for its position, which DeformationRatePoint does not have.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(CoupledTermsReference, HandTable_IsTheTableOfBuildRatePointsOnTheOpenTwinWithTheFreePlate) {
  const CoupledTermsReference reference = BuildCoupledTermsReference({.viscosity = kViscosity});
  const std::optional<BuilderTable> table = BuildBuilderTable(BuildTwinSettings());
  ASSERT_TRUE(table.has_value());
  const TableComparison comparison = BuildTableComparison(reference, *table, PointSelection::kAwayFromNearFace);
  EXPECT_TRUE(comparison.mismatches.empty()) << ToMessage(comparison.mismatches);
  EXPECT_EQ(comparison.compared_point_count, kPointsAwayFromNearFaceCount);
  EXPECT_EQ(comparison.compared_point_count, ComputePointCountAwayFromNearFace(reference));
  EXPECT_EQ(comparison.compared_face_count, kInteriorFaceCount);
}

// The twin check catches one wrong coefficient: the first compared point that reads a liquid face gets its first
// coefficient off by 1e-11 of itself, past the closeness of design 06 section 6, and that point alone differs.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(CoupledTermsReference, HandTableWithOneWrongCoefficient_DiffersFromTheOpenTwinWithTheFreePlate) {
  CoupledTermsReference reference = BuildCoupledTermsReference({.viscosity = kViscosity});
  const auto is_mutable = [](const ReferenceRatePoint& point) {
    return ComputeIsSelected(point, PointSelection::kAwayFromNearFace) && !point.entries.empty()
        && point.entries.front().unknown_index < kInteriorFaceCount;
  };
  const auto mutated_point = std::ranges::find_if(reference.rate_points, is_mutable);
  ASSERT_NE(mutated_point, reference.rate_points.end());
  mutated_point->entries.front().coefficient *= 1 + 1e-11;
  const std::optional<BuilderTable> table = BuildBuilderTable(BuildTwinSettings());
  ASSERT_TRUE(table.has_value());
  const TableComparison comparison = BuildTableComparison(reference, *table, PointSelection::kAwayFromNearFace);
  ASSERT_EQ(comparison.mismatches.size(), 1U) << ToMessage(comparison.mismatches);
  EXPECT_EQ(comparison.mismatches.front().rfind(mutated_point->name + ":", 0), 0U) << comparison.mismatches.front();
}

// The open twin with the plate driven: the equations hold no free solid, and the builder reads the plate's motion as a
// driven solid's. The reference's CoupledTermsSettings::is_open_twin is this system, not the open twin with the free
// plate that the hand table test above compares.
testing::CoupledTermsSceneSettings BuildDrivenTwinSettings() {
  testing::CoupledTermsSceneSettings settings = BuildTwinSettings();
  settings.has_free_solid = false;
  return settings;
}

// The reference of the driven open twin has the 12 liquid faces (the face between cells 1 and 3 among them) and the
// plate's motion in `rate_from_solids`, and BuildRatePoints builds the same 66 points on the driven twin: the weight, g
// and the coefficient of every liquid face of every point, and all 12 face inertias, none left out.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(CoupledTermsReference, DrivenOpenTwinHandTable_IsTheTableOfBuildRatePointsOnTheDrivenOpenTwin) {
  const CoupledTermsReference reference = BuildCoupledTermsReference({.viscosity = kViscosity, .is_open_twin = true});
  EXPECT_EQ(reference.liquid_face_count, kInteriorFaceCount + 1);
  const std::optional<BuilderTable> table = BuildBuilderTable(BuildDrivenTwinSettings());
  ASSERT_TRUE(table.has_value());
  const TableComparison comparison = BuildTableComparison(reference, *table, PointSelection::kAll);
  EXPECT_TRUE(comparison.mismatches.empty()) << ToMessage(comparison.mismatches);
  EXPECT_EQ(comparison.compared_point_count, 66);
  EXPECT_EQ(comparison.compared_face_count, kInteriorFaceCount + 1);
}

// The plate's velocity enters a shear point of the driven open twin as a given part of the rate, g, by hand. The one
// xz shear point at (0.1, 0.05, 0.2) of weight 0.1 reads face 45 with -10 and has two given parts. Its dx/dz is stuck
// to the plate: 10 x the plate's velocity along x at the point, with r = (0.1, 0.05, 0.2) - (0.12, 0.08, 0.24) =
// (-0.02, -0.03, -0.04) m, V = (0.02, -0.01, 0.005) m/s and Omega = (0.1, -0.2, 0.3) rad/s, V_x + Omega_y r_z -
// Omega_z r_y = 0.02 + 0.008 + 0.009 = 0.037 m/s, so 0.37 1/s. Its dz/dx reads the two z faces of the plate at x = 0.05
// and 0.15, given at the plate's velocity along z, V_z + Omega_x r_y - Omega_y r_x, which differs by -Omega_y x 0.1 =
// 0.02 m/s from the low to the high face, with +-5 on them: 5 x 0.02 = 0.1 1/s. So g = 0.47 1/s. In the scene (free
// plate) the stick's part is an unknown and g is 0, so the driven twin and the builder agreeing on the 66 points does
// not settle it alone.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(CoupledTermsReference, DrivenOpenTwinPlateShearPoint_HasTheHandRateFromSolids) {
  const CoupledTermsReference scene = BuildCoupledTermsReference({.viscosity = kViscosity});
  const CoupledTermsReference twin = BuildCoupledTermsReference({.viscosity = kViscosity, .is_open_twin = true});
  const auto find_points = [](const CoupledTermsReference& reference) {
    std::vector<const ReferenceRatePoint*> found;
    for (const ReferenceRatePoint& point : reference.rate_points) {
      const bool is_on_face_45 = std::ranges::any_of(point.entries, [](const ReferenceRatePointEntry& entry) {
        return entry.unknown_index == kUnknownFace45 && std::abs(entry.coefficient + 10.0) < 1e-12;
      });
      if (is_on_face_45 && point.is_shear && point.weight > 0.099 && point.weight < 0.101) {
        found.push_back(&point);
      }
    }
    return found;
  };
  const std::vector<const ReferenceRatePoint*> in_twin = find_points(twin);
  const std::vector<const ReferenceRatePoint*> in_scene = find_points(scene);
  ASSERT_EQ(in_twin.size(), 1U);
  ASSERT_EQ(in_scene.size(), 1U);
  EXPECT_NEAR(in_twin[0]->rate_from_solids, 0.47, 1e-12);
  EXPECT_EQ(in_scene[0]->rate_from_solids, 0.0);
}

// BuildRatePoints gives a near material face its stick at h / 2, reads the faces of a free solid as missing, and lets a
// blocking material face join the wet quarters on its two sides. All 66 points and the 11 face inertias of the full
// scene equal the hand table's. The columns on the near face and on the six solid numbers are compared when the
// builder stores them.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(CoupledTermsReference, HandTable_IsTheBuiltTableWithJoiningNearFacesAndFreeSolidsInTheRatePoints) {
  const CoupledTermsReference reference = BuildCoupledTermsReference({.viscosity = kViscosity});
  const std::optional<BuilderTable> table = BuildBuilderTable(testing::CoupledTermsSceneSettings{});
  ASSERT_TRUE(table.has_value());
  const TableComparison comparison = BuildTableComparison(reference, *table, PointSelection::kAll);
  EXPECT_TRUE(comparison.mismatches.empty()) << ToMessage(comparison.mismatches);
  EXPECT_EQ(comparison.compared_point_count, 66);
  EXPECT_EQ(comparison.compared_face_count, kInteriorFaceCount);
}

}  // namespace
}  // namespace fluidity::viscosity
