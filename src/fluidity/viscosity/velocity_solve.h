// The inner solve of the viscous velocity on the CPU: (M + dt E^T W E) x = momentum by conjugate gradients with the
// diagonal of the operator as its scaling, and the whole 6 x 6 block of each free solid.
//
// Purpose: find the face velocity for a given momentum, the one linear system that the joint solve of viscosity and
//   pressure solves again for each pressure that the outer loop tries, so the tests and the joint solve call it alone.
//
// Idea: the operator K = M + S^T S is symmetric and positive on the unknowns x = (u, w, xi): the velocities u of the
//   solved faces, the velocities w of the near material faces and the six numbers xi (velocity and angular velocity) of
//   each free solid (M the face inertias, the face masses and the solids' 6 x 6 mass blocks, S the stored coefficients
//   of the rate points). The solve starts from x = 0, so the first error is the momentum, and runs the
//   conjugate gradient method scaled by the diagonal of K (viscosity/velocity_solve_steps.h). One use of K is the two
//   passes of viscosity/viscosity_passes.h. Every dot product is one partial for each cell block and then math::TreeSum
//   over the partials in block order. The solve stops when the running error, the largest entry of the momentum minus
//   K u as the recurrence carries it, is at most the tolerance times the largest entry of the momentum. Rounding
//   lets the running error drift from the true one, so before it accepts, the solve recomputes the true error from
//   one use of K, and accepts only if that passes too; if it does not, the solve goes on from the true error with a
//   fresh direction. At the last iteration the true error is computed also, and decides. A given face (face inertia 0)
//   is not solved: its momentum is not read, and its velocity keeps its bytes. Example: a momentum of 0 at every solved
//   face gives the velocity 0 in 0 iterations; the shear wave of a 16 cell channel at the default step duration is
//   solved in 3 iterations. A near material face is scaled by its diagonal (its face mass plus the squared stored
//   coefficients), as a face is. A free solid is scaled by the inverse of its whole 6 x 6 block of K, factored once per
//   solve (Cholesky): the stick at a point off the solid's origin couples its force and its torque, so the diagonal of
//   the block is not enough. The mass block of the solid comes from the caller of BuildRatePoints, so it is checked: it
//   must be symmetric to the bit and positive definite, as the solid's inertia is, else kBadInput with the solid's
//   index. (The check on the block itself was chosen over a bit comparison with pressure's FreeSolidInertia, which the
//   viscosity module does not receive.) The arrays of the material faces and of the free solids are null where the rate
//   points hold none. SolveVelocity runs on the processor of the buffers, the CPU or the GPU (a GPU solve enqueues
//   every launch of the solve and reads one 160-byte control record at its end); SolveVelocityWithOperator and
//   ComputeVelocityDiagonal run on the CPU only.
//
// Words:
//   solved face      a face whose face inertia (the buffers' face_inertia) is above 0; the solve gives it a velocity
//   given face       a face with face inertia 0: not solved, its velocity and its momentum are not touched
//   near face        a near material face of the rate points: its velocity w is an unknown beside the face velocities
//   free solid       a free solid of the rate points: its six numbers xi are unknowns, V in m/s then Omega in rad/s
//   running error    the error the iteration carries by the recurrence, momentum minus K u, updated by each step
//   true error       momentum minus K u computed from one use of the operator; it differs from the running error by
//                    the rounding of the iterations
//   largest momentum entry   the largest magnitude of the momentum over the solved faces, in kg m/s
// Owns:    VelocitySolveSettings, VelocitySolveReport, UnknownPointers, UnknownCounts, ComputeDotOfUnknowns,
//          ComputeVelocityDiagonal, SolveVelocity, VelocityOperator, SolveVelocityWithOperator
// Uses:    CPU-only guard (base/cpu_only.h), Buffer (base/buffer.h), FaceValues (grid/grid_values.h),
//          ViscosityBuffers (viscosity/viscosity_buffers.h), ViscosityFailure (viscosity/viscosity_error.h)
// Implementation uses: the steps of viscosity/velocity_solve_steps.h (the dot product by blocks and the tree
//          included) and ComputeMomentumFromVelocityOnValues (viscosity/viscosity_passes.h)
// Used by: the joint solve of viscosity and pressure, and the tests of the viscosity module
// Read:    docs/method-paper/fluidity-method.typ <sec-viscosity-solve>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <cstdint>
#include <expected>
#include <functional>

#include "fluidity/base/buffer.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/viscosity/viscosity_buffers.h"
#include "fluidity/viscosity/viscosity_error.h"

namespace fluidity::viscosity {

// The limits of the inner solve: at most 256 iterations, stopping at 1e-10 times the largest momentum entry.
struct VelocitySolveSettings {
  int max_iterations = 256;  // At least 1. The limit of the velocity solve of main's viscosity.cc.
  double tolerance = 1.0e-10;  // No unit; above 0 and below 1. Times the largest momentum entry, kg m/s.
};

// What an accepted solve reports.
struct VelocitySolveReport {
  int iteration_count = 0;  // The iterations used, 0 for a momentum of 0 at every solved face.
  double largest_momentum_error = 0;  // kg m/s: the true error of the accepted velocity, from the operator.
};

// The unknowns of one vector of the solve as plain pointers: one value for each face place of the bound grid, one for
// each material face, six for each free solid.
struct UnknownPointers {
  const double* faces = nullptr;
  const double* materials = nullptr;
  const double* solids = nullptr;
};

// How many cell blocks of face places, material faces and free solids the vectors of UnknownPointers hold.
struct UnknownCounts {
  std::uint32_t block_count = 0;
  std::uint32_t material_face_count = 0;
  std::uint32_t free_solid_count = 0;
};

// The dot product of two vectors over every unknown, as the solve takes it: the cell part (one partial for each cell
// block, the face places of the block in place order from +0.0, then math::TreeSum over the blocks), then the
// material face part (math::TreeSum over the faces), then the free solid part (math::TreeSum over the solids, each
// solid's six products in one running sum from +0.0), each added once to the running total in that order. Declared so
// that a test can pin the order of the three parts: a total of 1e16 from the cells, 1 from the material faces and 2
// from the solids is (1e16 + 1) + 2 = 1e16 + 2, where the solid part before the material part gives 1e16 + 4.
//
// Requires: `faces` holds 240 places for each of counts.block_count blocks, `materials` one value for each material
//   face and `solids` six for each free solid, or a pointer of an empty part is null. Nothing is written.
// Fails: never.
double ComputeDotOfUnknowns(const UnknownPointers& first, const UnknownPointers& second, const UnknownCounts& counts);

// Writes the diagonal of the operator K = M + S^T S for every face place into the buffers' velocity_diagonal: 0 at a
// given face, else the face inertia plus the square of the stored coefficient of each use of the face, in the order of
// the list by face. It writes the same for each near material face (its face mass plus the squares of the uses of its
// unknown) into the buffers' material_face_vectors at kMaterialDiagonalVector, and the Cholesky factor of the whole 6 x
// 6 block of each free solid (its mass block plus the sum over the points that store it of R R^T) into the buffers'
// free_solid_factors, by matrix row. The joint solve needs the diagonal before any velocity solve has run (for the
// pressure diagonal). SolveVelocity computes the diagonal of the faces again in its step 2 with the same functions, so
// there is one way to find it, but it reuses the factors written here while the buffers say they are current
// (ViscosityBuffers::are_free_solid_factors_current: set by a successful call, cleared by any change of the rate point
// mark and at the start of the next call) and factors again when they are not, so a joint solve factors each block
// once.
//
// Method: steps 1 and 2.
//   Step 1 checks the processor, the rate point mark and the grid, in the order of Fails.
//   Step 2 writes the diagonal of each face place in face place order (ComputeDiagonalOfFace), and checks the face
//   inertia and the diagonal of the place before it goes on; then the diagonal of each near material face in index
//   order; then the factor of each free solid in index order (ComputeFreeSolidBlockEntry, ComputeFreeSolidFactor).
// Units: kg for a diagonal; the factor is of the block in kg, kg m and kg m2.
// Requires: `buffers` are on the CPU and the rate points were built (BuildRatePoints) for the grid; the buffers'
//   face_inertia and velocity_diagonal are bound to that grid, and face_inertia holds the inertia the rate points were
//   built with (see ComputeMomentumFromVelocity).
// Fails, in the order of the checks:
//        kRunOnCallFailed   `buffers`, the face_inertia or the velocity_diagonal is not on the CPU
//        kWrongStageOrder   the rate point mark of `buffers` is 0
//        kWrongGridVersion  the face_inertia or the velocity_diagonal is not bound to the grid version and block
//                           count of the rate points
//        kBadInput          a face inertia is negative or NaN (face_piece_index the face; magnitude the inertia); the
//                           mass block of a free solid is not symmetric to the bit or not positive definite (no
//                           place; magnitude the free solid's index, in the order of RatePointInputs::free_solids)
//        kNotFinite         a diagonal is not finite (face_piece_index the face, the near face's place for a near
//                           material face; magnitude the diagonal); a number of a free solid's block of K is not
//                           finite or the block has no positive pivot (no place; magnitude that number or pivot)
//        On failure the velocity_diagonal, the near faces' diagonal and the factors hold unspecified values from the
//        failing one on, in the order of step 2; nothing else changes.
std::expected<void, ViscosityFailure> ComputeVelocityDiagonal(ViscosityBuffers& buffers);

// Solves K x = momentum for x = (face velocities u, near face velocities w, free solid motions xi), from x = 0, by the
// conjugate gradient method scaled by the diagonal of each face and near face and the whole 6 x 6 block of each free
// solid.
//
// Method: steps 1 to 5.
//   Step 1 checks the settings, the arrays and the processor, the rate point mark and the grid, in that order of
//   Fails; the face inertia and the momentum are checked in step 2.
//   Step 2 writes the diagonal of every face place into the buffers' velocity_diagonal, the diagonal of every near face
//   and the factor of every free solid's block (ComputeVelocityDiagonal), sets the velocity of every solved face, near
//   face and free solid to 0, sets the buffers' error to the momentum at the solved faces (0 elsewhere), at the near
//   faces and at the free solids, and finds the largest momentum entry over all of them. It checks the face inertia,
//   the diagonal and the momentum entry of each face place in turn, in face place order, then the near faces, then the
//   free solids. A momentum of 0 at every unknown ends the call there with 0 iterations and error 0.
//   Step 3 sets the scaled error to the error over the diagonal at a face place and at a near face, and at a free
//   solid to the error times the inverse of its whole block (two substitutions with its factor), and the direction to
//   the scaled error (a copy: the old direction is not read).
//   Step 4, for each iteration: one use of K on the direction (into the operator's output), the curvature (direction
//   dot K direction), the step (error dot scaled error over the curvature), the velocity plus step x direction and the
//   error minus step x K direction at every unknown. When the largest running error is at most the tolerance
//   times the largest momentum entry, or this is the last iteration, one use of K on the velocity gives the true
//   error, which replaces the running error, and the solve ends if the true error is at most that limit. Else the
//   scaled error is computed again, and the next direction is the scaled error plus (error dot scaled error now over
//   error dot scaled error before) x the direction, or a copy of the scaled error after a true error was computed.
//   Step 5 reports the iteration count and the true error of the accepted velocity.
// Units: the momentum in kg m/s (a free solid's in N s then N m s), the velocity in m/s along +axis, one value per face
//   place of the bound grid; the free solid motion is V in m/s then Omega in rad/s.
// Order: every dot product is the cell part (one partial for each cell block, the places of the block in place order,
//   one running sum from +0.0, then math::TreeSum over the partials in block order), then the near face part
//   (math::TreeSum over the faces in index order), then the free solid part (math::TreeSum over the solids, each
//   solid's six products in one running sum from +0.0), each added once to the total in that order. The largest
//   entries are a maximum, which does not depend on the order. Two calls on equal inputs give equal bits. A use of K
//   is the passes of ComputeMomentumFromVelocityOnValues. The mixed units of the entries make "largest momentum entry"
//   a number without one meaning: the tolerance is read the same on every unknown.
// Requires: `buffers`, `momentum` and `velocity` are on one processor, the CPU or the GPU, and the rate points were
//   built (BuildRatePoints) for the grid `momentum` is bound to. On the GPU the material face and free solid arrays are
//   null (the GPU rate points hold neither). The buffers' face_inertia holds the inertia the rate points were built
//   with (see ComputeMomentumFromVelocity), and face_inertia, velocity_diagonal, error, scaled_error, direction and
//   operator_output are bound to that grid too. `velocity` and `momentum` are two arrays of the same grid and neither
//   is one of those six arrays (the buffers' momentum, base_momentum and candidate_velocity are allowed). The four
//   material face and free solid arrays are null where the rate points hold none of the kind (BuildRatePoints'
//   material_faces, free_solids), else at least one value for each near face and six for each free solid (the first
//   values are read and written; the joint solve's arrays hold room for the limits of the run), on the CPU; the two
//   momentum arrays are not their velocity arrays, and none of the four is one of the buffers' material_face_vectors,
//   free_solid_vectors, free_solid_factors or free_solid_blocks (the solve works in the vectors of
//   kMaterialDiagonalVector to kMaterialOperatorOutputVector and kFreeSolidErrorVector to
//   kFreeSolidOperatorOutputVector, and the factors). A face inertia is not negative and not NaN. The velocity at a
//   given face that a rate point names is finite: the true error reads it through K.
// Fails, in the order of the checks:
//        kBadInput          settings.max_iterations is below 1, or settings.tolerance is not above 0 and below 1; a
//                           material face or free solid array is null where the rate points hold some, not null where
//                           they hold none, or shorter than one value for each near face or six for each free
//                           solid; a velocity array is its momentum array or one of the buffers' arrays listed above;
//                           `velocity` is `momentum` or one of the six arrays above, or `momentum` is one of them
//        kRunOnCallFailed   `buffers`, `momentum`, `velocity` or one of the six arrays is on another processor than the
//                           buffers, or the GPU cannot run, or a GPU call failed
//        kWrongStageOrder   the rate point mark of `buffers` is 0
//        kWrongGridVersion  `momentum`, `velocity` or one of the six arrays is not bound to the grid version and block
//                           count of the rate points
//        kBadInput          a face inertia is negative or NaN (face_piece_index the face; magnitude the inertia);
//                           checked in step 2, in face place order, together with the next line; the mass block of a
//                           free solid is not symmetric positive definite (no place; magnitude the free solid's index)
//        kNotFinite         a diagonal or a momentum entry at a solved face or a near face is not finite
//                           (face_piece_index the face, the near face's place for a near face, magnitude the value); an
//                           iterate or an error is not finite (the same place, magnitude the value); the same at a free
//                           solid (no place; magnitude the value); a step is not finite or not normal, or the product
//                           of the error and the scaled error is not above 0, or the curvature is not above 0
//                           (magnitude that number); or a use of K fails, with its own failure (kNotFinite for a
//                           velocity that a rate point reads and that is not finite)
//        kVelocitySolveDidNotConverge  the last iteration's true error is above the limit (magnitude the true error,
//                           limit the tolerance times the largest momentum entry)
//        On failure `velocity`, the near face and free solid velocity arrays, the six arrays and the working vectors
//        hold unspecified values; nothing else changes. The velocity of a given face keeps its bytes on success and on
//        failure.
std::expected<VelocitySolveReport, ViscosityFailure> SolveVelocity(
    ViscosityBuffers& buffers,
    const VelocitySolveSettings& settings,
    const grid::FaceValues<double>& momentum,
    const Buffer<double>* material_face_momentum,
    const Buffer<double>* free_solid_momentum,
    grid::FaceValues<double>& velocity,
    Buffer<double>* material_face_velocity,
    Buffer<double>* free_solid_motion
);

// A use of the operator K for the private form below: writes K x into `output` for the velocity `input`, or fails.
using VelocityOperator = std::function<
    std::expected<void, ViscosityFailure>(const grid::FaceValues<double>& input, grid::FaceValues<double>& output)>;

// The private form of SolveVelocity: the same solve with `apply_operator` in place of the two passes, so a test can
// give it an operator whose use on a direction is not the one on a velocity, and see the true error decide.
//
// Method, Requires, Fails and Order: as SolveVelocity, with `apply_operator(input, output)` for each use of K. Its
//   `output` is the buffers' operator_output; its `input` is the buffers' direction or `velocity`. A failure of the
//   operator ends the solve with that failure. It solves the face unknowns alone: when the rate points hold a near
//   material face or a free solid it fails kBadInput (it has no array for them).
std::expected<VelocitySolveReport, ViscosityFailure> SolveVelocityWithOperator(
    ViscosityBuffers& buffers,
    const VelocitySolveSettings& settings,
    const grid::FaceValues<double>& momentum,
    grid::FaceValues<double>& velocity,
    const VelocityOperator& apply_operator
);

}  // namespace fluidity::viscosity
