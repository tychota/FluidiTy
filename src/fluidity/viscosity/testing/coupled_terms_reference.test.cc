#include "fluidity/viscosity/testing/coupled_terms_reference.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/viscosity/deformation_rate.h"
#include "fluidity/viscosity/rate_points.h"
#include "fluidity/viscosity/testing/rate_point_fixture.h"
#include "fluidity/viscosity/testing/viscosity_scenes.h"

namespace fluidity::viscosity {
namespace {

constexpr double kStepDuration = 0.01;  // s, the scene's step.
constexpr double kFaceArea = 0.01;  // m2.
constexpr double kBlockedArea = 0.004;  // m2, 40 % of the face between cells 1 and 3.
constexpr double kOpenArea = 0.006;  // m2, the other 60 %.
constexpr double kViscosity = 50;  // Pa s.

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
  int coupled_count = 0;
  for (const ReferenceRatePoint& rate_point : reference.rate_points) {
    EXPECT_FALSE(rate_point.source.empty()) << rate_point.name;
    EXPECT_GT(rate_point.weight, 0) << rate_point.name;
    stretch_count += rate_point.is_shear ? 0 : 1;
    coupled_count += rate_point.needs_coupled_inputs ? 1 : 0;
  }
  EXPECT_EQ(stretch_count, 21);
  // The points that read the near face or the free solid at its faces: the builder gives them after Task 27.
  EXPECT_EQ(coupled_count, 18);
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
  // and 7 (weight 0.2): 0.12 + 0.01 x 0.15 x 100 + 0.01 x 0.2 x 100.
  EXPECT_NEAR(entry(kUnknownNearFace, kUnknownNearFace), 0.47, 1e-15);
  // Its coupling to the read face of each point: 0.01 x 0.15 x (10)(-10) and 0.01 x 0.2 x (-10)(10).
  EXPECT_NEAR(entry(kUnknownNearFace, kUnknownFace02), -0.15, 1e-15);
  EXPECT_NEAR(entry(kUnknownNearFace, kUnknownFace57), -0.2, 1e-15);
  // The other pair of the xy point, the faces 01 and 23 of the x velocity: 0.01 x 0.15 x (+-5)(10).
  EXPECT_NEAR(entry(kUnknownNearFace, kUnknownFace01), -0.075, 1e-15);
  EXPECT_NEAR(entry(kUnknownNearFace, kUnknownFace23), 0.075, 1e-15);
  // The stretch points read the blocked part at w_before, so they add nothing between the near face and face 13.
  EXPECT_EQ(entry(kUnknownNearFace, kUnknownFace13), 0);
  // The open 60 % of the face: mass 1000 x 0.006 x 0.1 = 0.6 kg (pressure's rule) plus the two stretch points y of
  // cells 1 and 3, each of weight 0.1 and coefficient 6: 2 x 0.01 x 0.1 x 36 = 0.072.
  EXPECT_NEAR(entry(kUnknownFace13, kUnknownFace13), 0.672, 1e-15);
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
  // six yz points read V_y the same way: 0.5 + 0.01 x 0.4 x 100. No point reads V_z.
  EXPECT_NEAR(entry(solid, solid), 0.5 + 0.4, 1e-15);
  EXPECT_NEAR(entry(solid + 1, solid + 1), 0.5 + 0.4, 1e-15);
  EXPECT_NEAR(entry(solid + 2, solid + 2), 0.5, 1e-15);
  // The angular entries: for the xz points r_z = -0.04 and -r_y = 0.03 or 0.07 (y of the cells 0.05 and 0.15 about
  // 0.08), so (Omega_y, Omega_z) have 10 x (-0.04, 0.03 or -0.07) = (-0.4, 0.3 or -0.7); the yz points have
  // 10 x (0.04, r_x) with r_x = -0.07 or 0.03. Sums of 0.01 x weight x coefficient^2 over the points: Omega_z
  // 0.01 x (0.05 x 0.09 x 2 + 0.1 x 0.09 + 0.05 x 0.49 x ... ) are long, so the test states the total.
  EXPECT_NEAR(entry(solid + 5, solid + 5), 0.9e-3 + 0.00232, 1e-15);
  EXPECT_NEAR(entry(solid + 3, solid + 3), 1.2e-3 + 0.00064, 1e-15);
  // The tensor's off-diagonal entries and the viscous part: I_xz = -5e-5, I_yz = 8e-5.
  EXPECT_NEAR(entry(solid + 3, solid + 5), -5e-5 - 0.00032, 1e-15);
  EXPECT_NEAR(entry(solid + 4, solid + 5), 8e-5 + 0.00032, 1e-15);
  // V_x with Omega_y: the six xz points, 0.01 x weight x 10 x (-0.4) summed over weights 0.4 (all have r_z = -0.04).
  EXPECT_NEAR(entry(solid, solid + 4), -0.016, 1e-15);
  // The coupling of a liquid face to the solid: the one point that reads face 45 and the solid, the xz point at
  // (0.1, 0.05, 0.2) of weight 0.1: face 45 has -10 and V_x 10, Omega_z 0.3 (Ruling 90 and the origin at the centre of
  // mass): 0.01 x 0.1 x (-10)(10) = -0.1 and 0.01 x 0.1 x (-10)(0.3) = -0.003.
  EXPECT_NEAR(entry(kUnknownFace45, solid), -0.1, 1e-15);
  EXPECT_NEAR(entry(kUnknownFace45, solid + 5), -0.003, 1e-15);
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
// is what makes the system symmetric, and a wrong sign anywhere breaks it. D is pressure's inflow minus outflow
// (design as-built section 12), so the push is -D^T and the step has - dt D^T z.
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
  // r x force about the origin (0.12, 0.08, 0.24). Cell 4: r = (-0.07, -0.03, -0.04), r x (0, 0, A) = (r_y, -r_x, 0) A
  // =
  // (-0.03, 0.07, 0) A. Cell 7: r = (0.03, 0.07, -0.04), so (0.07, -0.03, 0) A.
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
  // Cells 1 and 3: the open 60 % (0.01 x 0.006^2 / 0.6 = 6e-7) and the blocked 40 % through the near face
  // (0.01 x 0.004^2 / 0.12 = 1.3333e-6).
  const double connection_weight = kStepDuration * kOpenArea * kOpenArea / 0.6;
  const double near_face_weight = kStepDuration * kBlockedArea * kBlockedArea / 0.12;
  EXPECT_NEAR(connection_weight + near_face_weight, 1.93333333333e-6, 1e-17);
  EXPECT_NEAR(pressure_operator->At(kPressureCell1, kPressureCell3), -(connection_weight + near_face_weight), 1e-20);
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
  // The near face: m (w - w_before) = dt A_k (p_1 - p_3) - the viscous momentum change of the shear points that read
  // it.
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
  // Face 13 (open 60 %, mass 0.6 kg): u = u_before + dt A_open / m (p_1 - p_3).
  EXPECT_NEAR(
      velocity[ToIndex(kUnknownFace13)],
      before(kUnknownFace13)
          + kStepDuration * kOpenArea / 0.6 * (pressure[ToIndex(kPressureCell1)] - pressure[ToIndex(kPressureCell3)]),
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

std::optional<BuilderTable> BuildBuilderTable() {
  BuilderTable table;
  table.fixture = testing::BuildRatePointFixture(testing::CoupledTermsSceneSettings{});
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

// The cell number of the scene (x + 2 y + 4 z) of a builder point's cell.
int ToSceneCellNumber(const grid::CellId cell) {
  const grid::CellCoord coord = grid::ToCellCoord(cell);
  return static_cast<int>(coord.x) + (2 * static_cast<int>(coord.y)) + (4 * static_cast<int>(coord.z));
}

// The builder's coefficient of the face at `position` (axis `axis`) in `point`, summed over the point's entries, or 0.
double FindBuilderCoefficientAt(const BuilderTable& table, const DeformationRatePoint& point, int axis, Vec3 position) {
  double sum = 0;
  for (std::int32_t entry = 0; entry < point.coefficient_count; ++entry) {
    const FaceCoefficient& coefficient =
        table.snapshot
            .coefficients[static_cast<std::size_t>(point.first_coefficient) + static_cast<std::size_t>(entry)];
    const Vec3 face_position = grid::ComputeFacePosition(table.tables, coefficient.face_piece_index);
    const bool is_same_face = static_cast<int>(grid::ToAxis(coefficient.face_piece_index)) == axis
        && std::abs(face_position.x - position.x) < 1e-12 && std::abs(face_position.y - position.y) < 1e-12
        && std::abs(face_position.z - position.z) < 1e-12;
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

// Compares the hand table with the builder's. The kind, cell, axes and weight of every point are compared. The
// coefficients on the liquid faces and the rate from solids are compared for the points that do not read the near
// face or the free solid in a way that only Task 27 builds (`include_coupled_points` false) or for all of them. The
// builder gives the faces of the plate as solid-flow faces, and has no near material face before Task 27, so the
// points whose `needs_coupled_inputs` is set (their count is in Scene_HasTheStatedCounts) differ from the hand table
// until then. Returns the number of points whose coefficients were compared.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
int CheckHandTableAgainstBuilder(bool include_coupled_points) {
  const CoupledTermsReference reference = BuildCoupledTermsReference({.viscosity = kViscosity});
  const std::optional<BuilderTable> table = BuildBuilderTable();
  EXPECT_TRUE(table.has_value());
  if (!table.has_value()) {
    return 0;
  }
  EXPECT_EQ(table->snapshot.points.size(), reference.rate_points.size());
  if (table->snapshot.points.size() != reference.rate_points.size()) {
    return 0;
  }
  int compared_count = 0;
  for (std::size_t index = 0; index < reference.rate_points.size(); ++index) {
    const ReferenceRatePoint& hand = reference.rate_points[index];
    const DeformationRatePoint& built = table->snapshot.points[index];
    EXPECT_EQ(static_cast<int>(built.kind), hand.is_shear ? 1 : 0) << hand.name;
    EXPECT_EQ(ToSceneCellNumber(built.cell), hand.cell_number) << hand.name;
    EXPECT_EQ(static_cast<int>(built.first_axis), hand.first_axis) << hand.name;
    EXPECT_EQ(static_cast<int>(built.second_axis), hand.second_axis) << hand.name;
    EXPECT_TRUE(ComputeIsClose(built.point_weight, hand.weight)) << hand.name << ": " << built.point_weight;
    if (hand.needs_coupled_inputs && !include_coupled_points) {
      continue;
    }
    ++compared_count;
    EXPECT_TRUE(ComputeIsClose(built.rate_from_solids, hand.rate_from_solids))
        << hand.name << ": g " << built.rate_from_solids << " against " << hand.rate_from_solids;
    // Every liquid face the hand point reads has the builder's coefficient, and every builder coefficient is the
    // hand's.
    std::vector<double> hand_sum_of_face(kInteriorFaceCount, 0.0);
    for (const ReferenceRatePointEntry& entry : hand.entries) {
      if (entry.unknown_index < kInteriorFaceCount) {
        hand_sum_of_face[ToIndex(entry.unknown_index)] += entry.coefficient;
      }
    }
    double builder_sum_of_squares = 0;
    for (std::int32_t entry = 0; entry < built.coefficient_count; ++entry) {
      const double coefficient =
          table->snapshot
              .coefficients[static_cast<std::size_t>(built.first_coefficient) + static_cast<std::size_t>(entry)]
              .coefficient;
      builder_sum_of_squares += coefficient * coefficient;
    }
    double hand_sum_of_squares = 0;
    for (int face = 0; face < kInteriorFaceCount; ++face) {
      const Vec3 position = reference.unknown_positions[ToIndex(face)];
      const double coefficient = FindBuilderCoefficientAt(*table, built, FindFaceAxis(position), position);
      EXPECT_TRUE(ComputeIsClose(coefficient, hand_sum_of_face[ToIndex(face)]))
          << hand.name << ", " << reference.unknown_names[ToIndex(face)] << ": " << coefficient << " against "
          << hand_sum_of_face[ToIndex(face)];
      hand_sum_of_squares += hand_sum_of_face[ToIndex(face)] * hand_sum_of_face[ToIndex(face)];
    }
    // No coefficient of the builder is left out: the squares of the matched ones add up to the builder's own.
    EXPECT_TRUE(ComputeIsClose(builder_sum_of_squares, hand_sum_of_squares)) << hand.name;
  }
  return compared_count;
}

// The face inertia of the builder's scene (ComputeFaceInertia of pressure) against the hand rule, which is density x
// open area x the distance between the two pressures: 1 kg, and 0.5 kg for a connection of the blob. The open part of
// the near face is the one face that differs before Task 27 (0.6 kg by hand, 1 kg in the built geometry, which keeps
// the face fully open). Returns the number of faces compared.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
int CheckFaceInertiaAgainstBuilder(bool include_near_face) {
  const CoupledTermsReference reference = BuildCoupledTermsReference({});
  const std::optional<BuilderTable> table = BuildBuilderTable();
  EXPECT_TRUE(table.has_value());
  if (!table.has_value()) {
    return 0;
  }
  const std::size_t face_place_count =
      std::size_t{table->fixture->staggered_grid().counts().cell_blocks} * grid::kFacePlacesPerBlock;
  int solved_face_count = 0;
  int compared_count = 0;
  for (std::size_t place = 0; place < face_place_count; ++place) {
    const double built_inertia = table->fixture->face_inertia_data()[place];
    if (!(built_inertia > 0)) {
      continue;
    }
    ++solved_face_count;
    const grid::FacePlaceIndex face{static_cast<std::uint32_t>(place)};
    const Vec3 position = grid::ComputeFacePosition(table->tables, face);
    for (int unknown = 0; unknown < kInteriorFaceCount; ++unknown) {
      const Vec3 hand_position = reference.unknown_positions[ToIndex(unknown)];
      const bool is_same_face = std::abs(position.x - hand_position.x) < 1e-12
          && std::abs(position.y - hand_position.y) < 1e-12 && std::abs(position.z - hand_position.z) < 1e-12
          && static_cast<int>(grid::ToAxis(face)) == FindFaceAxis(hand_position);
      if (!is_same_face || (unknown == kUnknownFace13 && !include_near_face)) {
        continue;
      }
      ++compared_count;
      EXPECT_TRUE(ComputeIsClose(built_inertia, reference.inertia.At(unknown, unknown)))
          << reference.unknown_names[ToIndex(unknown)] << ": " << built_inertia << " against "
          << reference.inertia.At(unknown, unknown);
    }
  }
  EXPECT_EQ(solved_face_count, kInteriorFaceCount);
  return compared_count;
}

// What the builder gives now: the kind, cell, axes and weight of all 66 points, and the liquid coefficients and the
// rate from solids of the 48 points that do not read the near face or the free solid at its faces, as Task 27 will.
// Left to the test below until Task 27: the 18 points that read the near face (m2), the faces of the free solid
// (m3), or a pair that rule (b) takes by them, and the face inertia of the near face's open part.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(CoupledTermsReference, HandTable_IsTheTableOfBuildRatePointsOnTheBuiltScene) {
  EXPECT_EQ(CheckHandTableAgainstBuilder(false), 48);
  EXPECT_EQ(CheckFaceInertiaAgainstBuilder(false), kInteriorFaceCount - 1);
}

// For Task 27 to switch on, by removing the prefix DISABLED_: with the near material faces and the free solids in the
// rate points, all 66 points of the hand table, and the near face's inertia, equal the builder's. Task 27 also
// compares the columns on the near face and on the six solid numbers, which the builder does not store before then.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(CoupledTermsReference, DISABLED_HandTable_IsTheTableOfBuildRatePointsAfterTask27) {
  EXPECT_EQ(CheckHandTableAgainstBuilder(true), 66);
  EXPECT_EQ(CheckFaceInertiaAgainstBuilder(true), kInteriorFaceCount);
}

}  // namespace
}  // namespace fluidity::viscosity
