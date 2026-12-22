#include "fluidity/viscosity/testing/coupled_terms_reference.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <optional>
#include <vector>

namespace fluidity::viscosity {
namespace {

constexpr double kStepDuration = 0.01;  // s, the scene's step.
constexpr double kFaceArea = 0.01;  // m2.
constexpr double kBlockedArea = 0.004;  // m2, 40 % of the face between cells 1 and 2.
constexpr double kOpenArea = 0.006;  // m2, the other 60 %.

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

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(CoupledTermsReference, Scene_HasTheStatedCounts) {
  const CoupledTermsReference reference = BuildCoupledTermsReference({});
  EXPECT_EQ(reference.unknown_names.size(), ToIndex(kUnknownCount));
  EXPECT_EQ(reference.pressure_names.size(), ToIndex(kPressureCount));
  EXPECT_EQ(reference.inertia.output_count, kUnknownCount);
  EXPECT_EQ(reference.flow_operator.output_count, kPressureCount);
  EXPECT_EQ(reference.flow_operator.input_count, kUnknownCount);
  EXPECT_EQ(reference.push_per_pressure.output_count, kUnknownCount);
  EXPECT_EQ(reference.push_per_pressure.input_count, kPressureCount);
  // 12 stretch points then 3 shear points (beside the blob, at the near face, at the free solid).
  ASSERT_EQ(reference.rate_points.size(), 15U);
  EXPECT_EQ(reference.rate_coefficients.output_count, 15);
  for (const ReferenceRatePoint& rate_point : reference.rate_points) {
    EXPECT_FALSE(rate_point.source.empty()) << rate_point.name;
    EXPECT_GT(rate_point.weight, 0) << rate_point.name;
  }
}

// Hand values of the entries that the coupled terms add, at a viscosity of 50 Pa s and a step of 0.01 s. A shear point
// of weight 4 mu V = 0.2 with the coefficients -/+ 10 1/m on the near face and the face above it adds dt x 0.2 x 10^2.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(CoupledTermsReference, VelocityOperator_HasTheHandEntriesOfTheCoupledTerms) {
  const CoupledTermsReference reference = BuildCoupledTermsReference({.viscosity = 50});
  const DenseMatrix velocity_operator = BuildVelocityOperator(reference);
  const auto entry = [&velocity_operator](int first, int second) {
    return velocity_operator.At(first, second);
  };
  // The near face: its mass 0.12 kg plus 0.01 x 0.2 x 10^2 = 0.2 from the one shear point that reads it.
  EXPECT_NEAR(entry(kUnknownNearFace, kUnknownNearFace), 0.32, 1e-15);
  // Its coupling to the face above it: 0.01 x 0.2 x (-10)(+10).
  EXPECT_NEAR(entry(kUnknownNearFace, kUnknownFace56), -0.2, 1e-15);
  // The stretch points read the blocked part at w_before, so they add nothing between the near face and the faces.
  EXPECT_EQ(entry(kUnknownNearFace, kUnknownFace12), 0);
  EXPECT_EQ(entry(kUnknownNearFace, kUnknownFace01), 0);
  // The open 60 % of the face: mass 1000 x 0.006 x 0.1 = 0.6 kg plus two stretch points of weight 0.1 and coefficient
  // 6: 2 x 0.01 x 0.1 x 36 = 0.072.
  EXPECT_NEAR(entry(kUnknownFace12, kUnknownFace12), 0.672, 1e-15);
  // Face 15: 1 kg, two stretch points (0.1 x 100 each) and two shear points (0.15 x 25 and 0.2 x 25).
  EXPECT_NEAR(entry(kUnknownFace15, kUnknownFace15), 1.0 + 0.1 + 0.1 + 0.0375 + 0.05, 1e-15);
  // Face 23: 1 kg, two stretch points and the shear point at the free solid (0.15 x 100).
  EXPECT_NEAR(entry(kUnknownFace23, kUnknownFace23), 1.0 + 0.1 + 0.1 + 0.15, 1e-15);
  // The free solid, with R at the corner Q: V_x and V_y have the coefficient 10 each, V_z none; the angular
  // coefficients are 10 x (0, 0.02, 0.06) + 10 x (-0.02, 0, -0.04) = (-0.2, 0.2, 0.2).
  const int solid = kUnknownSolidMotion;
  EXPECT_NEAR(entry(kUnknownFace23, solid), -0.15, 1e-15);
  EXPECT_NEAR(entry(kUnknownFace26, solid + 1), -0.15, 1e-15);
  EXPECT_NEAR(entry(solid, solid), 0.5 + 0.15, 1e-15);
  EXPECT_NEAR(entry(solid + 1, solid + 1), 0.5 + 0.15, 1e-15);
  EXPECT_NEAR(entry(solid + 2, solid + 2), 0.5, 1e-15);
  EXPECT_NEAR(entry(solid + 5, solid + 5), 0.9e-3 + 0.01 * 0.15 * 0.2 * 0.2, 1e-15);
  EXPECT_NEAR(entry(solid + 3, solid + 5), -5e-5 + 0.01 * 0.15 * (-0.2) * 0.2, 1e-15);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(CoupledTermsReference, VelocityOperator_IsSymmetric) {
  const CoupledTermsReference reference = BuildCoupledTermsReference({.viscosity = 50});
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
  const CoupledTermsReference reference = BuildCoupledTermsReference({.viscosity = 50});
  const DenseMatrix velocity_operator = BuildVelocityOperator(reference);
  const std::optional<DenseMatrix> factor = FindCholeskyFactor(velocity_operator);
  ASSERT_TRUE(factor.has_value());
  double smallest_pivot = factor->At(0, 0);
  for (int pivot = 0; pivot < kUnknownCount; ++pivot) {
    smallest_pivot = std::min(smallest_pivot, factor->At(pivot, pivot));
  }
  std::cout << "velocity operator: smallest Cholesky pivot " << smallest_pivot << "\n";
  EXPECT_GT(smallest_pivot, 0);
}

// The flow equation of a cell, a blob and the solid is the transpose of the push column: the force of the pressures on
// an unknown was built from the forces, D from the flow of volume, and they are minus each other entry by entry. This
// is what makes the system symmetric, and a wrong sign anywhere breaks it.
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
  // Hand values: the blob is the low end of face 45 and the high end of face 04; the solid is pushed along +x by cell 6
  // and along +y by cell 3, each with area 0.01.
  EXPECT_DOUBLE_EQ(reference.flow_operator.At(kPressureBlob, kUnknownFace45), -kFaceArea);
  EXPECT_DOUBLE_EQ(reference.flow_operator.At(kPressureBlob, kUnknownFace04), kFaceArea);
  EXPECT_DOUBLE_EQ(reference.flow_operator.At(kPressureCell1, kUnknownNearFace), -kBlockedArea);
  EXPECT_DOUBLE_EQ(reference.flow_operator.At(kPressureCell2, kUnknownNearFace), kBlockedArea);
  EXPECT_DOUBLE_EQ(reference.push_per_pressure.At(kUnknownSolidMotion, kPressureCell6), kFaceArea);
  EXPECT_DOUBLE_EQ(reference.push_per_pressure.At(kUnknownSolidMotion + 1, kPressureCell3), kFaceArea);
  // The torque of cell 6's push about the origin (0.34, 0.16, 0.03): r = (-0.04, -0.01, 0.02), r x e_x = (0, 0.02,
  // 0.01), times the area. The torque of cell 3's push: r = (0.01, -0.06, 0.02), r x e_y = (-0.02, 0, 0.01).
  EXPECT_NEAR(reference.push_per_pressure.At(kUnknownSolidMotion + 4, kPressureCell6), 0.01 * 0.02, 1e-17);
  EXPECT_NEAR(reference.push_per_pressure.At(kUnknownSolidMotion + 5, kPressureCell6), 0.01 * 0.01, 1e-17);
  EXPECT_NEAR(reference.push_per_pressure.At(kUnknownSolidMotion + 3, kPressureCell3), -0.01 * 0.02, 1e-17);
  EXPECT_NEAR(reference.push_per_pressure.At(kUnknownSolidMotion + 5, kPressureCell3), 0.01 * 0.01, 1e-17);
  // The given part of the push: the blob's reference offset of 5 Pa on the connections, + at the low end.
  EXPECT_NEAR(reference.given_push[ToIndex(kUnknownFace45)], 0.05, 1e-17);
  EXPECT_NEAR(reference.given_push[ToIndex(kUnknownFace04)], -0.05, 1e-17);
}

// A wrong derivation shows: with the flow of the near face given the wrong sign, the push is no longer minus D^T and
// the operator of the pressures is not symmetric.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(CoupledTermsReference, NearFaceFlowWithWrongSign_MakesThePressureOperatorAsymmetric) {
  CoupledTermsReference reference = BuildCoupledTermsReference({.viscosity = 50});
  reference.flow_operator.At(kPressureCell1, kUnknownNearFace) = kBlockedArea;
  const std::optional<DenseMatrix> pressure_operator =
      BuildPressureOperator(reference, BuildVelocityOperator(reference));
  ASSERT_TRUE(pressure_operator.has_value());
  EXPECT_GT(ComputeLargestAsymmetry(*pressure_operator), 1e-8);
}

// The sign of the stretch invariant with a solid: in every cell with an equation, the flow imbalance is minus the open
// volume times the sum of its stretch rates, the part of the free solid and of the near face included. The cell k of
// the scene has the stretch points 2 k (x) and 2 k + 1 (y) in the order of the pressures.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(CoupledTermsReference, StretchRates_AddUpToMinusTheFlowImbalance) {
  const CoupledTermsReference reference = BuildCoupledTermsReference({.viscosity = 50});
  const std::vector<double> rates = ComputeRatesAt(reference, reference.velocity_before);
  constexpr double kCellVolume = 0.001;  // m3.
  for (int cell = kPressureCell0; cell <= kPressureCell6; ++cell) {
    double flow_imbalance = 0;
    for (int unknown = 0; unknown < kUnknownCount; ++unknown) {
      flow_imbalance += reference.flow_operator.At(cell, unknown) * reference.velocity_before[ToIndex(unknown)];
    }
    const double stretch_sum = rates[ToIndex(2 * cell)] + rates[ToIndex(2 * cell + 1)];
    EXPECT_NEAR(flow_imbalance, -kCellVolume * stretch_sum, 1e-15) << reference.pressure_names[ToIndex(cell)];
  }
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(CoupledTermsReference, PressureOperator_IsSymmetric) {
  const CoupledTermsReference reference = BuildCoupledTermsReference({.viscosity = 50});
  const std::optional<DenseMatrix> pressure_operator =
      BuildPressureOperator(reference, BuildVelocityOperator(reference));
  ASSERT_TRUE(pressure_operator.has_value());
  EXPECT_LE(ComputeLargestAsymmetry(*pressure_operator), 1e-13 * FindLargestAbsolute(*pressure_operator));
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(CoupledTermsReference, PressureOperator_IsPositiveDefinite) {
  const CoupledTermsReference reference = BuildCoupledTermsReference({.viscosity = 50});
  const std::optional<DenseMatrix> pressure_operator =
      BuildPressureOperator(reference, BuildVelocityOperator(reference));
  ASSERT_TRUE(pressure_operator.has_value());
  const double scale = FindLargestAbsolute(*pressure_operator);
  const std::optional<DenseMatrix> factor = FindCholeskyFactor(*pressure_operator);
  ASSERT_TRUE(factor.has_value());
  double smallest_pivot = factor->At(0, 0);
  for (int pivot = 0; pivot < kPressureCount; ++pivot) {
    smallest_pivot = std::min(smallest_pivot, factor->At(pivot, pivot));
  }
  std::cout << "pressure operator: largest entry " << scale << ", smallest Cholesky pivot " << smallest_pivot << "\n";
  EXPECT_GT(smallest_pivot, 0);
}

// With no viscosity the operator is the one of the eliminated forms: a two-point weight dt A^2 / m for each liquid face
// and for the near face (A24, eq:material-face), the squeeze allowance of the blob, and the rank-one terms of the
// solid. The entries below are those of the cells and the blob that the solid does not touch.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(CoupledTermsReference, PressureOperatorWithoutViscosity_HasTheTwoPointWeights) {
  const CoupledTermsReference reference = BuildCoupledTermsReference({.viscosity = 0});
  const std::optional<DenseMatrix> pressure_operator =
      BuildPressureOperator(reference, BuildVelocityOperator(reference));
  ASSERT_TRUE(pressure_operator.has_value());
  const double gas_squeeze_allowance = 0.001 / (1.4 * 101325 * kStepDuration);
  // Faces 45 and 04 join the blob to cells 5 and 0: weight 0.01 x 0.01^2 / 1 kg = 1e-6 each.
  EXPECT_NEAR(pressure_operator->At(kPressureBlob, kPressureBlob), gas_squeeze_allowance + 2e-6, 1e-20);
  EXPECT_NEAR(pressure_operator->At(kPressureBlob, kPressureCell5), -1e-6, 1e-20);
  EXPECT_NEAR(pressure_operator->At(kPressureBlob, kPressureCell0), -1e-6, 1e-20);
  // Cells 1 and 2: the open 60 % (0.01 x 0.006^2 / 0.6 = 6e-7) and the blocked 40 % through the near face
  // (0.01 x 0.004^2 / 0.12 = 1.3333e-6).
  const double connection_weight = kStepDuration * kOpenArea * kOpenArea / 0.6;
  const double near_face_weight = kStepDuration * kBlockedArea * kBlockedArea / 0.12;
  EXPECT_NEAR(connection_weight + near_face_weight, 1.93333333333e-6, 1e-17);
  EXPECT_NEAR(pressure_operator->At(kPressureCell1, kPressureCell2), -(connection_weight + near_face_weight), 1e-20);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(CoupledTermsReference, DenseStep_SatisfiesBothEquationsByTwoRoutes) {
  const CoupledTermsReference reference = BuildCoupledTermsReference({.viscosity = 50});
  const std::optional<DenseStepResult> through_pressure = SolveStepThroughPressure(reference);
  const std::optional<DenseStepResult> through_saddle_point = SolveStepThroughSaddlePoint(reference);
  ASSERT_TRUE(through_pressure.has_value());
  ASSERT_TRUE(through_saddle_point.has_value());
  const double momentum_scale = FindLargestAbsolute(ComputeBaseMomentum(reference));
  const double flow_scale = FindLargestAbsolute(reference.given_flow);
  std::cout << "dense step: momentum error " << through_pressure->largest_momentum_error << " and flow error "
            << through_pressure->largest_flow_error << " N s and m3/s (pressure route), "
            << through_saddle_point->largest_momentum_error << " and " << through_saddle_point->largest_flow_error
            << " (saddle point route)\n";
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
  for (int unknown = 0; unknown < kUnknownCount; ++unknown) {
    std::cout << "  " << reference.unknown_names[ToIndex(unknown)] << ": before "
              << reference.velocity_before[ToIndex(unknown)] << ", after "
              << through_pressure->velocity[ToIndex(unknown)] << "\n";
  }
  for (int pressure = 0; pressure < kPressureCount; ++pressure) {
    std::cout << "  pressure of " << reference.pressure_names[ToIndex(pressure)] << ": "
              << through_pressure->pressure[ToIndex(pressure)] << " Pa\n";
  }
}

// The three coupled terms of the solved step, each by its own balance (hand formulas, not the operators the solves
// use).
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(CoupledTermsReference, DenseStep_BalancesEachCoupledTerm) {
  const CoupledTermsReference reference = BuildCoupledTermsReference({.viscosity = 50});
  const std::optional<DenseStepResult> result = SolveStepThroughPressure(reference);
  ASSERT_TRUE(result.has_value());
  const std::vector<double>& velocity = result->velocity;
  const std::vector<double>& pressure = result->pressure;
  const std::vector<double> rates = ComputeRatesAt(reference, velocity);
  // The near face: m (w - w_before) = dt A_k (p_1 - p_2) + the viscous force of the one shear point that reads it,
  // which is -dt x weight x rate x coefficient = -0.01 x 0.2 x rate x (-10) for the shear point at index 13.
  const double near_face_rate = rates[13];
  const double near_face_momentum_change =
      0.12 * (velocity[ToIndex(kUnknownNearFace)] - reference.velocity_before[ToIndex(kUnknownNearFace)]);
  const double near_face_momentum_applied =
      kStepDuration * kBlockedArea * (pressure[ToIndex(kPressureCell1)] - pressure[ToIndex(kPressureCell2)])
      + 0.01 * 0.2 * near_face_rate * 10;
  EXPECT_NEAR(near_face_momentum_change, near_face_momentum_applied, 1e-14);
  // The solid: M (xi - xi_before) = pressure push + viscous push, the viscous push being -dt R^T E_s^T W (E x + g),
  // which is -dt x weight x rate x the solid coefficients of the shear point at index 14.
  const double solid_rate = rates[14];
  for (int number = 0; number < 6; ++number) {
    double momentum_change = 0;
    for (int other = 0; other < 6; ++other) {
      momentum_change += reference.inertia.At(kUnknownSolidMotion + number, kUnknownSolidMotion + other)
          * (velocity[ToIndex(kUnknownSolidMotion + other)]
             - reference.velocity_before[ToIndex(kUnknownSolidMotion + other)]);
    }
    const double pressure_push = kStepDuration
        * (reference.push_per_pressure.At(kUnknownSolidMotion + number, kPressureCell6)
               * pressure[ToIndex(kPressureCell6)]
           + reference.push_per_pressure.At(kUnknownSolidMotion + number, kPressureCell3)
               * pressure[ToIndex(kPressureCell3)]);
    const double viscous_push =
        -kStepDuration * 0.15 * solid_rate * reference.rate_coefficients.At(14, kUnknownSolidMotion + number);
    EXPECT_NEAR(momentum_change, pressure_push + viscous_push, 1e-15) << number;
  }
  // The blob: inflow through faces 45 (blob is the low end) and 04 (blob is the high end), plus heat and boundary
  // volume rates, equals S (q - q_carried).
  const double gas_squeeze_allowance = 0.001 / (1.4 * 101325 * kStepDuration);
  const double inflow = -kFaceArea * velocity[ToIndex(kUnknownFace45)] + kFaceArea * velocity[ToIndex(kUnknownFace04)];
  EXPECT_NEAR(inflow + 2e-6 + 0.5e-6, gas_squeeze_allowance * (pressure[ToIndex(kPressureBlob)] - 30), 1e-17);
  // The power lost is a sum of squares: positive here, and 0 with no viscosity.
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
  // w = w_before + dt A_k / m_k (p_1 - p_2).
  EXPECT_NEAR(
      velocity[ToIndex(kUnknownNearFace)],
      before(kUnknownNearFace)
          + kStepDuration * kBlockedArea / 0.12
              * (pressure[ToIndex(kPressureCell1)] - pressure[ToIndex(kPressureCell2)]),
      1e-14
  );
  // Face 12 (open 60 %, mass 0.6 kg): u = u_before + dt A_open / m (p_1 - p_2).
  EXPECT_NEAR(
      velocity[ToIndex(kUnknownFace12)],
      before(kUnknownFace12)
          + kStepDuration * kOpenArea / 0.6 * (pressure[ToIndex(kPressureCell1)] - pressure[ToIndex(kPressureCell2)]),
      1e-14
  );
  // Face 45 (the blob is the low end, with the reference offset 5 Pa): u = u_before + dt A / m (q + 5 - p_5).
  EXPECT_NEAR(
      velocity[ToIndex(kUnknownFace45)],
      before(kUnknownFace45)
          + kStepDuration * kFaceArea / 1.0
              * (pressure[ToIndex(kPressureBlob)] + 5 - pressure[ToIndex(kPressureCell5)]),
      1e-14
  );
  // The solid's linear velocity: m (V - V_before) = dt x (force of cell 6 along x, of cell 3 along y) x its pressure.
  EXPECT_NEAR(
      velocity[ToIndex(kUnknownSolidMotion)],
      before(kUnknownSolidMotion) + kStepDuration * kFaceArea / 0.5 * pressure[ToIndex(kPressureCell6)],
      1e-14
  );
  EXPECT_NEAR(
      velocity[ToIndex(kUnknownSolidMotion + 1)],
      before(kUnknownSolidMotion + 1) + kStepDuration * kFaceArea / 0.5 * pressure[ToIndex(kPressureCell3)],
      1e-14
  );
  EXPECT_EQ(ComputePowerLostAt(reference, velocity), 0);
}

}  // namespace
}  // namespace fluidity::viscosity
