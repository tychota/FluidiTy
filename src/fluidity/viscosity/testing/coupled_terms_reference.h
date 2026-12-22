// Test-only: the coupled terms of the joint solve, written out by hand as dense matrices for a scene of eight cells
// that the builders of the rebuild can build (viscosity_scenes.h, CoupledTermsSceneSettings).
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
//   tests show that it is minus the transpose of D: that is what makes the system symmetric. The sign of D is the one
//   of pressure (inflow minus outflow, push -dt D^T z); design 06 writes outflow minus inflow, and as-built section 12
//   of the design records the difference.
//
// The scene: a grid of 2 x 2 x 2 cells, each 0.1 m wide, numbered x + 2 y + 4 z. Cell 0 is a sealed gas blob, cells 1
//   to 7 are liquid, the domain box closes every side but the top and lets the liquid slide (slip length +infinity),
//   and a free solid, a plate, lies over the four upper cells with its lower side on the plane z = 0.2 m (slip length
//   0, the liquid sticks). The plate is thicker than the closed piece it shows to the liquid, so that every cell keeps
//   a corner off the solid: the geometry of pressure closes a cell whose eight corners are all on a solid, which
//   makes a one-cell-thick plane or a solid cell impossible to build. The face between cells 1 and 3 is the near
//   material face: 40 % of its area (0.004 m2) is blocked by a material of face mass 0.12 kg, and the other 60 % is
//   open to the liquid. The near face is a partial blocker between two liquid cells, and a rate point that reads the
//   face counts four liquid quarters for its weight. The geometry that the builder makes keeps that face fully open
//   (it cannot cut a face between two liquid cells to a share), so only the equations' BlockingMaterialFace carries
//   the blocked part, and the near face's rate points wait for Task 27 (below).
//   The liquid has the density 1000 kg/m3 and a viscosity of CoupledTermsSettings::viscosity. The step is 0.01 s
//   long. The free solid has the mass 0.5 kg, and its origin is its centre of mass, not the centre of the plate: its
//   mass is not uniform on purpose, so that the origin and the centre of the box differ (the condition of the
//   builders: origin_at_start is the centre of mass, the inertia is in world axes about it, and the motion is
//   converted to the pose centre of the contact). Twelve faces carry a liquid velocity (the three faces of the blob
//   are connections of the blob; face 13 is the open part of the near face), one carries the velocity of the
//   material, six numbers belong to the solid: 19 unknowns. Seven cells and the blob have a pressure: 8 pressures.
//   The face inertia is pressure's rule (ComputeFaceInertia): density x open area x pressure distance, 1 kg for a
//   whole face between liquid cells, 0.5 kg for a connection of the blob (half a cell), 0.6 kg for the open part of
//   the near face.
//   Rate points: the full list that BuildRatePoints gives on that grid, 66 of them (21 stretch points, 3 for each
//   liquid cell, and 45 shear points at the edges of the grid), each with the rule that makes it written in its
//   `source`. The reference does not copy the builder: it applies the rules of design 06 steps 2 and 3, (M), the four
//   missing-face cases, (a) and (b), to a small table of the faces of the scene.
//   What the builder gives now, and what waits: the builder of the rate points reads a free solid as a driven solid
//   (its faces are given faces) and has no near material face yet, so the points that read the near face (the stretch
//   points of cells 1 and 3 in y, the shear points around the near face) and the shear and z-stretch points that read
//   the free solid at its top faces differ from the hand table until Task 27 gives them the stick of a near material
//   face and the missing faces of a free solid. Each point says so in `needs_coupled_inputs`; the test
//   CoupledTermsBuilderCheck compares all others with BuildRatePoints now, and
//   DISABLED_CoupledTermsBuilderCheckAfterTask27 compares every point once Task 27 is in. A free solid's stretch part
//   is read at its motion before the pressure step, as for a material (Ruling 90): the viscous normal force of the
//   change of the motion in the step is left out of the liquid, and not given to the solid. The extra inertia that this
//   leaves is 2 mu dt V / h^2 for each stretch point that touches the solid in plug motion, with V the cell volume and
//   h the cell width. Example: the velocity operator's entry for the near face with itself is the face mass 0.12 plus
//   the sum over the rate points of dt x weight x coefficient^2 (see the test).
//
// Words:
//   near face      the near material face of the scene (design: ViscousMaterialFace)
//   unknown        one entry of x: a liquid face velocity, the material face velocity or one of the six solid numbers
//   pressure       one entry of z: the pressure of a cell with an equation or of the gas blob
//   push           the force of the pressures on an unknown, per unit of pressure (N/Pa), and the part that the given
//                  pressures add (N)
// Owns:    ToSceneSettings, DenseMatrix, ReferenceRatePointEntry, ReferenceRatePoint, CoupledTermsSettings,
// CoupledTermsReference,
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

#include "fluidity/base/vec3.h"
#include "fluidity/viscosity/testing/viscosity_scenes.h"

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
inline constexpr int kUnknownFace01 = 0;  // Blob connection, x.
inline constexpr int kUnknownFace02 = 1;  // Blob connection, y.
inline constexpr int kUnknownFace04 = 2;  // Blob connection, z.
inline constexpr int kUnknownFace13 = 3;  // The open 60 % of the near face (y).
inline constexpr int kUnknownFace23 = 4;
inline constexpr int kUnknownFace15 = 5;
inline constexpr int kUnknownFace26 = 6;
inline constexpr int kUnknownFace37 = 7;
inline constexpr int kUnknownFace45 = 8;
inline constexpr int kUnknownFace46 = 9;
inline constexpr int kUnknownFace57 = 10;
inline constexpr int kUnknownFace67 = 11;
inline constexpr int kUnknownNearFace = 12;  // The velocity w of the near material face, m/s.
inline constexpr int kUnknownSolidMotion =
    13;  // Six numbers: velocity x y z (m/s) of the origin, then angular velocity x y z (rad/s).
inline constexpr int kUnknownCount = 19;
inline constexpr int kInteriorFaceCount = 12;  // The first unknowns, the face velocities of the liquid.

// The pressure numbers of z: cells 1 to 7 are 0 to 6, the blob (cell 0) is the last.
inline constexpr int kPressureBlob = 7;
inline constexpr int kPressureCount = 8;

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
  bool is_shear = false;
  bool needs_coupled_inputs =
      false;  // It reads the near face or the free solid, so the builder gives it after Task 27.
  int cell_number = 0;  // The cell that builds it: the cell of a stretch point, the lowest cell around a shear edge.
  int first_axis = 0;  // Axes 0, 1, 2 are x, y, z. A stretch point has both equal.
  int second_axis = 0;
  Vec3 position{};  // m.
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
  // m: the centre of the face of each face unknown (the near face's is the centre of the face it blocks), the origin of
  // the free solid for its six numbers. The builders' face places are found by these positions.
  std::vector<Vec3> unknown_positions;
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

// The scene settings that the reference and the scene that the builders make share, with the viscosity of `settings`.
testing::CoupledTermsSceneSettings ToSceneSettings(const CoupledTermsSettings& settings);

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
