// The inner solve of the viscous velocity on the CPU: (M + dt E^T W E) u = momentum by conjugate gradients with the
// diagonal of the operator as its scaling.
//
// Purpose: find the face velocity for a given momentum, the one linear system that the joint solve of viscosity and
//   pressure solves again for each pressure that the outer loop tries, so the tests and the joint solve call it alone.
//
// Idea: the operator K = M + S^T S is symmetric and positive on the solved faces (M the face inertias, S the stored
//   coefficients of the rate points). The solve starts from u = 0, so the first error is the momentum, and runs the
//   conjugate gradient method scaled by the diagonal of K (viscosity/velocity_solve_steps.h). One use of K is the two
//   passes of viscosity/viscosity_passes.h. Every dot product is one partial for each cell block and then math::TreeSum
//   over the partials in block order. The solve stops when the running error, the largest entry of the momentum minus
//   K u as the recurrence carries it, is at most the tolerance times the largest entry of the momentum. Rounding
//   lets the running error drift from the true one, so before it accepts, the solve recomputes the true error from
//   one use of K, and accepts only if that passes too; if it does not, the solve goes on from the true error with a
//   fresh direction. At the last iteration the true error is computed also, and decides. A given face (face inertia 0)
//   is not solved: its momentum is not read, and its velocity keeps its bytes. Example: a momentum of 0 at every solved
//   face gives the velocity 0 in 0 iterations; the shear wave of a 16 cell channel at the default step duration is
//   solved in 3 iterations. The material faces and the free solids are not built into the rate points yet: their arrays
//   are null here, and a non-null one is kBadInput until the rate points hold them. The solve runs on the CPU only.
//
// Words:
//   solved face      a face whose face inertia (the buffers' face_inertia) is above 0; the solve gives it a velocity
//   given face       a face with face inertia 0: not solved, its velocity and its momentum are not touched
//   running error    the error the iteration carries by the recurrence, momentum minus K u, updated by each step
//   true error       momentum minus K u computed from one use of the operator; it differs from the running error by
//                    the rounding of the iterations
//   largest momentum entry   the largest magnitude of the momentum over the solved faces, in kg m/s
// Owns:    VelocitySolveSettings, VelocitySolveReport, ComputeVelocityDiagonal, SolveVelocity, VelocityOperator,
//          SolveVelocityWithOperator
// Uses:    CPU-only guard (base/cpu_only.h), Buffer (base/buffer.h), FaceValues (grid/grid_values.h),
//          ViscosityBuffers (viscosity/viscosity_buffers.h), ViscosityFailure (viscosity/viscosity_error.h)
// Implementation uses: the steps of viscosity/velocity_solve_steps.h (the dot product by blocks and the tree
//          included) and ComputeMomentumFromVelocity (viscosity/viscosity_passes.h)
// Used by: the joint solve of viscosity and pressure, and the tests of the viscosity module
// Read:    docs/method-paper/fluidity-method.typ <sec-viscosity-solve>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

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

// Writes the diagonal of the operator K = M + S^T S for every face place into the buffers' velocity_diagonal: 0 at a
// given face, else the face inertia plus the square of the stored coefficient of each use of the face, in the order of
// the list by face. The joint solve needs the diagonal before any velocity solve has run (for the pressure diagonal),
// and SolveVelocity computes it again in its step 2 with the same function, so there is one way to find it.
//
// Method: steps 1 and 2.
//   Step 1 checks the processor, the rate point mark and the grid, in the order of Fails.
//   Step 2 writes the diagonal of each face place in face place order (ComputeDiagonalOfFace), and checks the face
//   inertia and the diagonal of the place before it goes on.
// Units: kg.
// Requires: `buffers` are on the CPU and the rate points were built (BuildRatePoints) for the grid; the buffers'
//   face_inertia and velocity_diagonal are bound to that grid, and face_inertia holds the inertia the rate points were
//   built with (see ComputeMomentumFromVelocity).
// Fails, in the order of the checks:
//        kRunOnCallFailed   `buffers`, the face_inertia or the velocity_diagonal is not on the CPU
//        kWrongStageOrder   the rate point mark of `buffers` is 0
//        kWrongGridVersion  the face_inertia or the velocity_diagonal is not bound to the grid version and block
//                           count of the rate points
//        kBadInput          a face inertia is negative or NaN (face_piece_index the face; magnitude the inertia)
//        kNotFinite         a diagonal is not finite (face_piece_index the face; magnitude the diagonal)
//        On failure the velocity_diagonal holds unspecified values at the places from the failing one on; nothing else
//        changes.
std::expected<void, ViscosityFailure> ComputeVelocityDiagonal(ViscosityBuffers& buffers);

// Solves K x = momentum for the face velocity x, from x = 0, by the conjugate gradient method scaled by the diagonal.
//
// Method: steps 1 to 5.
//   Step 1 checks the settings, the arrays and the processor, the rate point mark and the grid, in that order of
//   Fails; the face inertia and the momentum are checked in step 2.
//   Step 2 writes the diagonal of every face place into the buffers' velocity_diagonal, sets the velocity of every
//   solved face to 0, sets the buffers' error to the momentum at the solved faces (0 elsewhere), and finds the largest
//   momentum entry. It checks the face inertia, the diagonal and the momentum entry of each face place in turn, in face
//   place order. A momentum of 0 at every solved face ends the call there with 0 iterations and error 0.
//   Step 3 sets the buffers' scaled_error to the error over the diagonal and the direction to the scaled error (a copy:
//   the old direction is not read).
//   Step 4, for each iteration: one use of K on the direction (into operator_output), the curvature (direction dot
//   K direction), the step (error dot scaled error over the curvature), the velocity plus step x direction and the
//   error minus step x K direction at the solved faces. When the largest running error is at most the tolerance
//   times the largest momentum entry, or this is the last iteration, one use of K on the velocity gives the true
//   error, which replaces the running error, and the solve ends if the true error is at most that limit. Else the
//   scaled error is computed again, and the next direction is the scaled error plus (error dot scaled error now over
//   error dot scaled error before) x the direction, or a copy of the scaled error after a true error was computed.
//   Step 5 reports the iteration count and the true error of the accepted velocity.
// Units: the momentum in kg m/s, the velocity in m/s along +axis, one value per face place of the bound grid.
// Order: every dot product is one partial for each cell block (the places of the block in place order, one running
//   sum from +0.0), then math::TreeSum over the partials in block order. The largest entries are a maximum, which does
//   not depend on the order. Two calls on equal inputs give equal bits.
// Requires: `buffers`, `momentum` and `velocity` are on the CPU, and the rate points were built (BuildRatePoints) for
//   the grid `momentum` is bound to. The buffers' face_inertia holds the inertia the rate points were built with (see
//   ComputeMomentumFromVelocity), and face_inertia, velocity_diagonal, error, scaled_error, direction and
//   operator_output are bound to that grid too. `velocity` and `momentum` are two arrays of the same grid and neither
//   is one of those six arrays (the buffers' momentum, base_momentum and candidate_velocity are allowed). The three
//   material face and free solid arrays are null. A face inertia is not negative and not NaN. The velocity at a given
//   face that a rate point names is finite: the true error reads it through K.
// Fails, in the order of the checks:
//        kBadInput          settings.max_iterations is below 1, or settings.tolerance is not above 0 and below 1; a
//                           material face or free solid array is not null; `velocity` is `momentum` or one of the six
//                           arrays above, or `momentum` is one of them
//        kRunOnCallFailed   `buffers`, `momentum`, `velocity` or one of the six arrays is not on the CPU
//        kWrongStageOrder   the rate point mark of `buffers` is 0
//        kWrongGridVersion  `momentum`, `velocity` or one of the six arrays is not bound to the grid version and block
//                           count of the rate points
//        kBadInput          a face inertia is negative or NaN (face_piece_index the face; magnitude the inertia);
//                           checked in step 2, in face place order, together with the next line
//        kNotFinite         a diagonal or a momentum entry at a solved face is not finite (face_piece_index the face,
//                           magnitude the value); an iterate or an error is not finite (face_piece_index the face,
//                           magnitude the value); a step is not finite or not normal, or the product of the error and
//                           the scaled error is not above 0, or the curvature is not above 0 (magnitude that number);
//                           or a use of K fails, with its own failure (kNotFinite for a velocity that a rate point
//                           reads and that is not finite)
//        kVelocitySolveDidNotConverge  the last iteration's true error is above the limit (magnitude the true error,
//                           limit the tolerance times the largest momentum entry)
//        On failure `velocity` and the six arrays hold unspecified values; nothing else changes. The velocity of a
//        given face keeps its bytes on success and on failure.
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
//   operator ends the solve with that failure.
std::expected<VelocitySolveReport, ViscosityFailure> SolveVelocityWithOperator(
    ViscosityBuffers& buffers,
    const VelocitySolveSettings& settings,
    const grid::FaceValues<double>& momentum,
    grid::FaceValues<double>& velocity,
    const VelocityOperator& apply_operator
);

}  // namespace fluidity::viscosity
