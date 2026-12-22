// Test-only: the coupled terms of the joint solve, written out by hand as dense matrices for a scene of eight cells.
//
// Purpose: give the tests of the coupled terms (a sealed gas blob, a near material face and a free solid) one small
//   system that was written down from the equations and not built by the sparse code, so a test compares the sparse
//   code with a definition and not with itself.
//
// Idea: the joint solve of one step has two equations. With the velocities x (liquid faces u, near material faces w,
//   free solid motions xi) and the pressures z (cells p, gas blobs q):
//     (M + dt E^T W E) x = M x_before - dt E^T W g + dt given_push - dt D^T z      (momentum)
//     D x + b = C (z - z_carried)                                                  (flow of volume)
//   M is the inertia, E the rate point coefficients, W the rate point weights, g the part of the rate that the solids
//   known beforehand give, D the flow imbalance operator (inflow minus outflow), b the given flows and C the squeeze
//   allowance. The reference builds each of them for the scene below, entry by entry, and names the design line that
//   each entry comes from. The push of the pressures on each unknown is built separately, from the forces, and the
//   tests show that it is minus the transpose of D: that is what makes the system symmetric.
//
// The scene, in a plane with every cell 0.1 m wide and 0.1 m deep (the depth has no flow and no drag, and every
//   closed side lets the liquid slide, slip length +infinity, so it adds no rate point). Cell numbers, x to the right:
//       cell 4 gas   cell 5 liquid   cell 6 liquid   cell 7 free solid
//       cell 0 liquid cell 1 liquid  cell 2 liquid   cell 3 liquid
//   The four cells of the bottom line are cells 0 to 3, the four of the top line cells 4 to 7. Cell 4 is a sealed gas
//   blob. The face between cells 1 and 2 is a near material face: 40 % of its area is blocked by a material of
//   face mass 0.12 kg, and the other 60 % is open to the liquid. Cell 7 is a free solid of mass 0.5 kg (its box is
//   the cell). The liquid has the density 1000 kg/m3 and a viscosity of CoupledTermsSettings::viscosity. The step is
//   0.01 s long. Eight faces carry a liquid velocity (face 01 joins cells 0 and 1, and so on), one carries the velocity
//   of the material, six numbers belong to the solid: 15 unknowns. Six cells and the blob have a pressure: 7 pressures.
//   Rate points: 12 stretch points (an x and a y point for each liquid cell; the z points read nothing and are left
//   out) and three shear points, each at the corner where four cells meet: one beside the gas blob (all four faces
//   read), one at the near material face (stick) and one at the free solid (stick). Shear points at a closed side
//   read nothing, since the side slides, so they are left out; so are the shear points that rule (b) of the design
//   gives at the gas blob and at the far corner of the solid. This is a hand-built input for the coupled terms, not
//   the point list that the builder of the rate points makes for such a grid.
//   Example: the velocity operator's entry for the material face with itself is the face mass 0.12 plus
//   dt x weight x coefficient^2 = 0.01 x 0.2 x 10^2 = 0.2, so 0.32 kg at a viscosity of 50 Pa s.
//
// Words:
//   near face      the near material face of the scene (design: ViscousMaterialFace)
//   unknown        one entry of x: a liquid face velocity, the material face velocity or one of the six solid numbers
//   pressure       one entry of z: the pressure of a cell with an equation or of the gas blob
//   push           the force of the pressures on an unknown, per unit of pressure (N/Pa), and the part that the given
//                  pressures add (N)
// Owns:    DenseMatrix, ReferenceRatePointEntry, ReferenceRatePoint, CoupledTermsSettings, CoupledTermsReference,
//          DenseStepResult, the unknown and pressure indexes of the scene, BuildCoupledTermsReference,
//          BuildVelocityOperator, BuildPressureOperator, ComputeBaseMomentum, ComputeRatesAt, ComputePowerLostAt,
//          ComputeLargestAsymmetry, ComputeTranspose, FindCholeskyFactor, SolveStepThroughPressure,
//          SolveStepThroughSaddlePoint
// Uses:    CPU-only guard (base/cpu_only.h)
// Used by: the tests of the coupled terms of the viscosity module (the library fluidity_viscosity_test_support), never
//          the library itself
// Read:    docs/method-paper/fluidity-method.typ <sec-viscosity-coupled>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace fluidity::viscosity {

// A dense matrix of doubles. At(output_index, input_index) is the entry that multiplies input number `input_index` in
// output number `output_index`; the entries are stored by output.
struct DenseMatrix {
  int output_count = 0;
  int input_count = 0;
  std::vector<double> entries;

  [[nodiscard]] double& At(int output_index, int input_index) {
    return entries
        [static_cast<std::size_t>(output_index) * static_cast<std::size_t>(input_count)
         + static_cast<std::size_t>(input_index)];
  }
  [[nodiscard]] double At(int output_index, int input_index) const {
    return entries
        [static_cast<std::size_t>(output_index) * static_cast<std::size_t>(input_count)
         + static_cast<std::size_t>(input_index)];
  }
};

// The unknown numbers of x. A face number says which two cells the face joins.
inline constexpr int kUnknownFace01 = 0;
inline constexpr int kUnknownFace12 = 1;  // The open 60 % of the face that the near face blocks 40 % of.
inline constexpr int kUnknownFace23 = 2;
inline constexpr int kUnknownFace45 = 3;  // Gas blob to liquid.
inline constexpr int kUnknownFace56 = 4;
inline constexpr int kUnknownFace04 = 5;  // Liquid to gas blob.
inline constexpr int kUnknownFace15 = 6;
inline constexpr int kUnknownFace26 = 7;
inline constexpr int kUnknownNearFace = 8;  // The velocity w of the near material face, m/s.
inline constexpr int kUnknownSolidMotion =
    9;  // Six numbers: velocity x y z (m/s), then angular velocity x y z (rad/s).
inline constexpr int kUnknownCount = 15;

// The pressure numbers of z. The cells 4 (gas) and 7 (solid) have none of their own; the blob is the last.
inline constexpr int kPressureCell0 = 0;
inline constexpr int kPressureCell1 = 1;
inline constexpr int kPressureCell2 = 2;
inline constexpr int kPressureCell3 = 3;
inline constexpr int kPressureCell5 = 4;
inline constexpr int kPressureCell6 = 5;
inline constexpr int kPressureBlob = 6;
inline constexpr int kPressureCount = 7;

// One coefficient of a rate point: the number of an unknown and the coefficient (1/m) it has in the rate.
struct ReferenceRatePointEntry {
  int unknown_index = 0;
  double coefficient = 0;  // 1/m.
};

// One rate point, as the design states it. Its rate is the sum of coefficient times unknown over `entries`, plus
// `rate_from_solids`. `source` names the line of design 06 step 2, step 3 or "Coupled terms" that gives its entries.
struct ReferenceRatePoint {
  std::string name;
  std::string source;
  double weight = 0;  // kg m2/s: 2 x viscosity x volume for a stretch point, 4 x viscosity x volume for a shear point.
  double rate_from_solids = 0;  // 1/s, the part of the rate that no unknown gives.
  std::vector<ReferenceRatePointEntry> entries;
};

struct CoupledTermsSettings {
  double viscosity = 50;  // Pa s, the same in every liquid cell. 0 gives the system of an inviscid liquid.
};

// The scene's terms. The vectors and matrices have the sizes kUnknownCount and kPressureCount.
struct CoupledTermsReference {
  double step_duration = 0;  // s.
  std::vector<std::string> unknown_names;  // For printing.
  std::vector<std::string> pressure_names;
  DenseMatrix inertia;  // M: kUnknownCount by kUnknownCount, kg and kg m2. Diagonal, with the 3 x 3 inertia tensor.
  std::vector<ReferenceRatePoint> rate_points;
  DenseMatrix rate_coefficients;  // E: one output for each rate point, one input for each unknown, 1/m.
  std::vector<double> rate_weights;  // W, one for each rate point, kg m2/s.
  std::vector<double> rate_from_solids;  // g, one for each rate point, 1/s.
  DenseMatrix
      flow_operator;  // D: kPressureCount by kUnknownCount, m2 and m2 per unit of solid motion. Inflow - outflow.
  // The force of the pressures on each unknown, per unit of pressure (N/Pa, or N m/Pa for a rotation of the solid).
  // Built from the forces, not from D.
  DenseMatrix push_per_pressure;  // kUnknownCount by kPressureCount.
  std::vector<double> given_push;  // N: the force that the given (reference) pressures add to each unknown.
  std::vector<double> velocity_before;  // x_before.
  std::vector<double> carried_pressure;  // z_carried, Pa.
  std::vector<double> given_flow;  // b, m3/s, for each pressure: added volume, heat and boundary volume rates.
  std::vector<double> squeeze_allowance;  // The diagonal of C, m3/(Pa s): 0 for a cell, S for the blob.
};

// What a dense solve of the step gives.
struct DenseStepResult {
  std::vector<double> velocity;  // x after the step: kUnknownCount numbers.
  std::vector<double> pressure;  // z: kPressureCount numbers.
  double largest_momentum_error = 0;  // Largest absolute error of the momentum equation, in N s.
  double largest_flow_error = 0;  // Largest absolute error of the flow equation, in m3/s.
};

// Builds the terms of the scene in the header's comment for `settings`.
//
// Method: each term is filled from a short table written beside the design line it comes from (the .cc file).
// Units: SI, as the fields say.
// Requires: `settings.viscosity` is zero or more.
CoupledTermsReference BuildCoupledTermsReference(const CoupledTermsSettings& settings);

// Builds the velocity operator M + dt E^T W E. It is the sum over the rate points of dt x weight x coefficient_i x
// coefficient_j, added in the order of the rate points, so entry (i, j) and entry (j, i) are equal to the bit.
DenseMatrix BuildVelocityOperator(const CoupledTermsReference& reference);

// Builds the operator of the pressures, dt D K^-1 D^T + C, where K is `velocity_operator`. Empty when
// `velocity_operator` is not positive definite.
std::optional<DenseMatrix>
BuildPressureOperator(const CoupledTermsReference& reference, const DenseMatrix& velocity_operator);

// Computes the momentum that the pressures do not give: M x_before - dt E^T W g + dt given_push.
std::vector<double> ComputeBaseMomentum(const CoupledTermsReference& reference);

// Computes the rate of every rate point at the velocities `velocity`: E x + g.
std::vector<double> ComputeRatesAt(const CoupledTermsReference& reference, const std::vector<double>& velocity);

// Computes the power lost to viscosity at `velocity`: the sum of weight x rate^2, in W. Never negative.
double ComputePowerLostAt(const CoupledTermsReference& reference, const std::vector<double>& velocity);

// Computes the largest absolute difference between an entry and its mirror entry of a square matrix.
double ComputeLargestAsymmetry(const DenseMatrix& matrix);

// Computes the transpose of a matrix.
DenseMatrix ComputeTranspose(const DenseMatrix& matrix);

// Finds the lower Cholesky factor of a symmetric matrix: entries above the diagonal are 0 and the factor times its
// transpose is the matrix. Empty when a pivot is not above 0, which is how a matrix that is not positive definite
// shows. Reads the lower triangle only.
std::optional<DenseMatrix> FindCholeskyFactor(const DenseMatrix& matrix);

// Solves the step by the pressures alone: the Cholesky factor of the velocity operator gives the operator of the
// pressures, its factor gives z, and x follows. This is the route of the joint solve (the inner loop is the first
// factor, the outer loop the second). Empty when either operator is not positive definite.
std::optional<DenseStepResult> SolveStepThroughPressure(const CoupledTermsReference& reference);

// Solves the step as one symmetric system in (x, z) by Gaussian elimination with the largest pivot. It shares no
// factor with SolveStepThroughPressure, so the two agreeing shows that the pressure operator is the right Schur
// complement. Empty when a pivot is exactly 0.
std::optional<DenseStepResult> SolveStepThroughSaddlePoint(const CoupledTermsReference& reference);

}  // namespace fluidity::viscosity
