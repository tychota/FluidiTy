// Test-only: the coupled terms of the joint solve, written out by hand as dense matrices for a scene of eight cells
// whose grid, geometry and equations the builders of the rebuild make (viscosity_scenes.h, CoupledTermsSceneSettings).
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
//   of pressure (inflow minus outflow, push -dt D^T z); the display equations of design 06 D5 use the opposite sign
//   (outflow minus inflow), which turns the sign of both places and gives the same equations.
//
// The scene: a grid of 2 x 2 x 2 cells, each 0.1 m wide, numbered x + 2 y + 4 z. Cell 0 is a sealed gas blob, cells 1
//   to 7 are liquid, the domain box closes every side but the top and lets the liquid slide (slip length +infinity),
//   and a free solid, a plate, lies over the four upper cells with its lower side on the plane z = 0.2 m (slip length
//   0, the liquid sticks). The plate is thicker than the closed piece it shows to the liquid, so that every cell keeps
//   a corner off the solid: the geometry of pressure closes a cell whose eight corners are all on a solid, which
//   makes a one-cell-thick plane or a solid cell impossible to build.
//   The face between cells 1 and 3 is the near material face, and it is fully blocked: a material of face mass
//   0.12 kg moves 0.004 m2 of it, and the other 0.006 m2 is closed by the scene's geometry write (open area 0, no flow
//   through it), so no liquid flows through the face. A face that is only partly blocked would make
//   its two cells crossed, with fitted shear points that this reference does not have. The closed face joins no wet
//   quarters around an edge, so BuildRatePoints cannot build this scene until near faces reach the rate points (it
//   gives kLiquidAtEdgeNotConnected where only the near face joins the quarters).
//   The liquid has the density 1000 kg/m3 and a viscosity of CoupledTermsSettings::viscosity. The step is 0.01 s
//   long. The free solid has the mass 0.5 kg, and its origin is its centre of mass, not the centre of the plate: its
//   mass is not uniform on purpose, so that the origin and the centre of the box differ (the condition of the
//   builders: origin_at_start is the centre of mass, the inertia is in world axes about it, and the motion is
//   converted to the pose centre of the contact). Eleven faces carry a liquid velocity (the three faces of the blob are
//   connections of the blob), the near face carries the velocity w of the material, and six numbers belong to the
//   solid: 18 unknowns. Seven cells and the blob have a pressure: 8 pressures.
//   The face inertia is pressure's rule (ComputeFaceInertia): density x open area x pressure distance, 1 kg for a
//   whole face between liquid cells and 0.5 kg for a connection of the blob (half a cell).
//   Rate points: the full list that BuildRatePoints gives on the open twin of the scene (the plate driven, in the twin
//   that is_open_twin builds), 66 of them (21 stretch points, 3 for each liquid cell, and 45 shear points at the edges
//   of the grid), each with the rule that makes it written in its `source`. The reference does not copy the builder: it
//   applies the rules of design 06 steps 2 and 3, (M), the four missing-face cases, (a) and (b), to a small table of
//   the faces of the scene. The shear points that read the near face count the liquid quarters around their edge for
//   their weight: four between cells 1, 3, 5 and 7, three at the corner of cells 0 to 3, beside the blob. A free
//   solid's stretch part is read at its motion before the pressure step, as for a material: the viscous normal force of
//   the change of the motion in the step is left out of the liquid, and not given to the solid. This lag gives the
//   liquid at each stretch point that touches the solid in plug motion an extra inertia of 2 mu dt V / h^2, with V the
//   cell volume and h the cell width, where the exact term is 0. Example: the velocity operator's entry for the near
//   face with itself is the face mass 0.12 plus the sum over the rate points of dt x weight x coefficient^2 (see the
//   test).
//
// How the table is checked against the builder: each point records whether it touches the near face or the free solid
//   (a face it reads, or one that its rules look at). The scene's twin, with the face between cells 1 and 3 open and
//   no material (CoupledTermsSceneSettings::has_near_material_face false), is what BuildRatePoints builds today, and a
//   test compares every point and every face inertia that touches neither with it. The full scene, all 66 points,
//   waits in a disabled test for near faces and free solids in the rate points, with a blocking material face that
//   joins the wet quarters on its two sides.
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

// The unknown numbers of x. A face number says which two cells the face joins. The face between cells 1 and 3 is the
// near face: it is closed to the liquid and has no liquid unknown, only the velocity w of its material.
inline constexpr int kUnknownFace01 = 0;  // Blob connection, x.
inline constexpr int kUnknownFace02 = 1;  // Blob connection, y.
inline constexpr int kUnknownFace04 = 2;  // Blob connection, z.
inline constexpr int kUnknownFace23 = 3;
inline constexpr int kUnknownFace15 = 4;
inline constexpr int kUnknownFace26 = 5;
inline constexpr int kUnknownFace37 = 6;
inline constexpr int kUnknownFace45 = 7;
inline constexpr int kUnknownFace46 = 8;
inline constexpr int kUnknownFace57 = 9;
inline constexpr int kUnknownFace67 = 10;
inline constexpr int kUnknownNearFace = 11;  // The velocity w of the near material face, m/s.
// Six numbers: velocity x y z (m/s) of the origin, then angular velocity x y z (rad/s).
inline constexpr int kUnknownSolidMotion = 12;
inline constexpr int kUnknownCount = 18;
inline constexpr int kInteriorFaceCount = 11;  // The first unknowns, the face velocities of the liquid.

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
  // Whether the near face, or a face of the free solid, is one of the faces the point reads or one that its rules look
  // at (a face of its nominal pair, a face of a candidate pair of rule (b) or the piece of a candidate connection). A
  // point that touches neither has the same value whatever a builder makes of those faces. A stretch point does not
  // set touches_free_solid: it reads the solid's blocked part at the motion before pressure through
  // solid_volume_rate, as the builder does for a driven solid, so the two agree on the open twin and the test
  // compares it. A shear point sets it, since rule (a) reads the solid's faces.
  bool touches_near_face = false;
  bool touches_free_solid = false;
  int cell_number = 0;  // The cell that builds it: the cell of a stretch point, the lowest cell around a shear edge.
  int first_axis = 0;  // Axes 0, 1, 2 are x, y, z. A stretch point has both equal.
  int second_axis = 0;
  double weight = 0;  // kg m2/s: 2 x viscosity x volume for a stretch point, 4 x viscosity x volume for a shear point.
  double rate_from_solids = 0;  // 1/s, the part of the rate that no unknown gives.
  std::vector<ReferenceRatePointEntry> entries;
};

struct CoupledTermsSettings {
  double viscosity = 50;  // Pa s, the same in every liquid cell. 0 gives the system of an inviscid liquid.
  // The driven open twin of the scene (CoupledTermsSceneSettings with has_near_material_face and has_free_solid false;
  // the open twin with the free plate has only has_near_material_face false) in place of the scene: the face between
  // cells 1 and 3 is an open liquid face, the unknown kUnknownNearFace is its velocity (0 before pressure, face inertia
  // 1 kg, flow +-0.01 m2), and the plate's six numbers are given: they stay unknowns with inertia 1, no force and no
  // rate point coefficient, so a solve returns them as given, and what the plate's motion adds to a rate point or to
  // the flow of a cell under it is in `rate_from_solids` and `given_flow`. The rules are the same as the scene's, and
  // the twin's table is what BuildRatePoints gives on the twin.
  bool is_open_twin = false;
};

// The scene's terms. The vectors and matrices have the sizes kUnknownCount and kPressureCount.
struct CoupledTermsReference {
  double step_duration = 0;  // s.
  // The first unknowns are the velocities of the liquid faces: kInteriorFaceCount, or one more in the open twin (the
  // face between cells 1 and 3, as the unknown kUnknownNearFace).
  int liquid_face_count = 0;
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
  // D: kPressureCount by kUnknownCount, m2 and m2 per unit of solid motion. Inflow - outflow.
  DenseMatrix flow_operator;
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
