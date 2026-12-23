// The joint solve of viscosity and pressure on the CPU: the velocity and the pressure of one step of a viscous scene.
//
// Purpose: find, in one call, the face velocity and the cell pressure of a scene whose liquid has a viscous
//   ingredient, so that thick liquid resists shearing and every cell still keeps its volume. It is called in place of
//   pressure::SolvePressure, which a viscous scene does not call.
//
// Idea: the velocity u after the step answers the viscous momentum equation (M + K_v) u = momentum, with M the face
//   inertias and K_v the rate points' stored coefficients (viscosity/viscosity_passes.h), and the pressure p must make
//   the flow imbalance of u small in every cell. Each pressure gives one velocity through the inner solve
//   (viscosity/velocity_solve.h), so the pressure is found by an outer loop: solve the velocity for the pressure
//   tried, measure the volume error of every cell, accept when pressure's own check (CheckFlowImbalance) accepts, else
//   correct the pressure along the volume error over the diagonal of the pressure equation, with a response that is
//   measured by one more inner solve (the loop of Larionov, Batty and Bridson, with the diagonal direction in place of
//   a multigrid correction). The pieces that know the equations (face inertia, push of the pressure, volume error, own
//   weight, start pressure, zero mean, offset) are pressure's own, so a given term (a reference pressure at an air end,
//   a jump, the flow of a solid) is counted as pressure counts it. Nothing is written to the caller's arrays until the
//   velocity is accepted.
//   Example: a liquid at rest in a closed box, no gravity, has momentum 0 at every solved face; the start pressure 0
//   is accepted at once, with 0 outer iterations.
//
// Choices beyond the design (decisions of this task):
//   - The outer direction takes the same combination as the response when the response is made orthogonal to the kept
//     ones, and both are divided by the same norm, as main does (its viscous pressure solve, a GCR loop), so the pair
//     stays one pair and the pressure goes down by (volume error . response) times the direction. The design text of
//     step 11 does not say it; the paper does.
//   - The equations may hold sealed gas blobs but no blocking-material face and no free solid yet: the rate points hold
//     none of those two, so such equations are kBadInput until the coupled terms are built.
//   - A sealed gas blob is an unknown q_j of the outer loop, as design 06 decision 13 has it, and not eliminated as in
//     pressure::SolvePressure. It stands where a cell's pressure stands, through the forms of pressure's pieces that
//     take a buffer of blob values: the diagonal of step 3, the start of step 5, the push of steps 4 and 6, the volume
//     error of step 6 and the check, the direction, response and orthonormal pair of step 7. Those values live in the
//     buffers' sealed_gas_blob_vectors (one Buffer for each vector, one value for each blob), so the call allocates
//     nothing.
//   - The face inertia is computed once, by pressure::ComputeFaceInertia into the buffers' face_inertia, and that one
//     array builds the rate points, gives the pressure diagonal its connection scale and is read by the passes and by
//     every velocity solve; the caller cannot give another (ViscosityInputs::rate_point_inputs.face_inertia is
//     kBadInput).
//   - A velocity that no solve writes is the velocity before pressure: the buffers' candidate_velocity starts as a copy
//     of it, and the inner solve keeps the bytes of a given face.
//
// Words:
//   outer iteration   one correction of the pressure: the candidate's volume error is above the limit, so one direction
//                     is solved for and the pressure moves. The count of an accepted call is the number of corrections.
//   candidate         the velocity and the pressure that the outer loop is trying
//   direction         a pressure change of the outer loop, the volume error over the pressure diagonal
//   response          the flow imbalance that a direction gives, with the given terms left out
// Owns:    ViscositySettings, ViscosityInputs, ViscousCouplingArrays, ViscosityResult, SolveViscosityAndPressure,
//          SolveViscosityAndPressureReportingWrites, OnOutputArrayWritten
// Uses:    CPU-only guard (base/cpu_only.h), RatePointInputs (viscosity/rate_points.h), VelocitySolveSettings
//          (viscosity/velocity_solve.h), ViscosityBuffers (viscosity/viscosity_buffers.h), ViscosityFailure
//          (viscosity/viscosity_error.h), PressureEquations (pressure/pressure_equations.h), PressureBuffers
//          (pressure/pressure_buffers.h), SolveSettings, SolvedArrays, FlowImbalanceReport (pressure/pressure_solve.h),
//          BlockingMaterialFace (pressure/pressure_equation_types.h)
// Implementation uses: ComputeFaceInertia, CheckFlowImbalance (pressure/flow_imbalance.h), ComputePressurePush,
//          ComputeVolumeError, ComputeOwnWeight, ComputeStartPressure, ApplyZeroMeanToSealedBlobs,
//          ApplyPressureOffset (pressure/coupled_solve_pieces.h; the forms with a blob buffer), BuildRatePoints
//          (viscosity/rate_points.h), ComputeVelocityDiagonal, SolveVelocity (viscosity/velocity_solve.h),
//          ComputePowerLostToViscosity (viscosity/viscosity_passes.h), ToViscosityFailure
//          (viscosity/pressure_failure_mapping.h)
// Used by: the step's viscous stage and the tests of the viscosity module
// Read:    docs/method-paper/fluidity-method.typ <sec-viscosity-solve>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <atomic>
#include <expected>
#include <functional>
#include <span>

#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_solve.h"
#include "fluidity/viscosity/rate_points.h"
#include "fluidity/viscosity/velocity_solve.h"
#include "fluidity/viscosity/viscosity_buffers.h"
#include "fluidity/viscosity/viscosity_error.h"

namespace fluidity::viscosity {

// The limits of the joint solve. Hashed with the scene; holds no cancel flag.
struct ViscositySettings {
  VelocitySolveSettings velocity_solve{};  // The inner solve: 256 iterations, tolerance 1e-10.
  int max_pressure_iterations = 256;  // At least 1. The limit of main's viscous pressure solve.
  // At least 1 and at most kKeptDirectionCount (32): the pairs of direction and response held before all are dropped.
  int kept_response_count = 32;
  // The acceptance limits of the pressure module; only max_volume_error_rate and jump_error_fraction are read.
  pressure::SolveSettings pressure_acceptance{};
};

// What the joint solve reads.
struct ViscosityInputs {
  // The liquid inputs. Its face_inertia stays null (kBadInput otherwise): the solve fills the buffers' face_inertia
  // from the equations. Its velocity_before_pressure is the array that the equations view (kBadInput otherwise), and
  // its block_range is every block of its grid.
  RatePointInputs rate_point_inputs{};
  // Same step try as the geometry. May hold sealed gas blobs; holds no blocking-material face and no free solid yet.
  const pressure::PressureEquations* pressure_equations = nullptr;
  // The buffers that built pressure_equations (the check, the zero mean and the offset take PressureBuffers&).
  pressure::PressureBuffers* pressure_buffers = nullptr;
  // CPU memory: the span given to pressure::EquationInputs::blocking_material_faces for these equations. A size other
  // than the equations' blocking_material_face_count is kBadInput.
  std::span<const pressure::BlockingMaterialFace> blocking_material_faces;
};

// What pressure::SolvedArrays lacks. Written with it, before its mark is set; the mark covers both. Both spans stay
// empty while the equations hold no blocking-material face and no free solid (kBadInput otherwise).
struct ViscousCouplingArrays {
  std::span<double> material_face_velocity_after_solve;  // m/s along +axis, one for each material face.
  std::span<double> free_solid_motion;  // V (m/s) then Omega (rad/s), 6 for each free solid.
};

// What an accepted solve measured.
struct ViscosityResult {
  pressure::FlowImbalanceReport flow_imbalance;  // From the accepted velocity, as SolvePressure reports it.
  int pressure_iteration_count = 0;  // Outer iterations: 0 when the start pressure was accepted.
  int velocity_solve_count = 0;  // Inner solves: one for each candidate and one for each direction.
  int velocity_iteration_count = 0;  // Iterations summed over all inner solves.
  double largest_momentum_error = 0;  // kg m/s, the true error of the accepted velocity (VelocitySolveReport).
  double power_lost_to_viscosity = 0;  // W, ComputePowerLostToViscosity at the accepted velocity.
};

// Finds the face velocity and the cell pressure together, in one solve, for a scene with a viscous ingredient.
//
// Method: steps 1 to 12.
//   Step 1 sets outputs.step_try to 0 and checks the inputs, in the order of Fails.
//   Step 2 binds the buffers' face and cell arrays to the grid, computes the face inertia into the buffers'
//   face_inertia (pressure::ComputeFaceInertia: the first pressure piece, which finds equations of another build) and
//   builds the rate points with it (BuildRatePoints).
//   Step 3 writes the velocity diagonal (ComputeVelocityDiagonal) and the pressure diagonal: pressure::ComputeOwnWeight
//   with connection_scale = face inertia / velocity diagonal at each solved face, the one use of a connection scale.
//   The same call gives each sealed gas blob its diagonal, S_j + the sum over its connections of g_c x connection
//   scale. Step 4 writes the base momentum of each solved face: face inertia x velocity before pressure, plus the push
//   of zero pressure with the given terms included (reference pressures, jumps), less, for each rate point of the face
//   in rate point order, stored coefficient x sqrt(step duration x weight) x rate_from_solids. Step 5 starts the
//   pressure from pressure::ComputeStartPressure and the candidate velocity from the velocity before pressure. Each
//   blob's q_j starts at its carried pressure (the same call). Blobs, in steps 4, 6 and 7: the far end of a blob
//   connection is at q_j plus the reference pressure (given terms included) or at q_j (left out), in every push; each
//   blob has a volume error E_j = inflow_j + heat and boundary rates - S_j (q_j - c_j) (with the given terms left out,
//   inflow_j - S_j q_j), which pressure's check accepts with the cells' under the same limit; its direction entry is
//   E_j / its diagonal; its response is the blob form of ComputeVolumeError with the given terms left out; and every
//   dot product is the cell part plus the blob part (one TreeSum over the blobs in index order), added once in that
//   order. A call with no blob has no blob part, and gives the bytes that it gave before blobs were accepted. Step 6,
//   for each outer iteration from 0: reads the cancel flag; the momentum is the base momentum plus the push of the
//   pressure with the given terms left out; SolveVelocity gives the candidate velocity (a given face keeps the velocity
//   before pressure); the volume error is pressure::ComputeVolumeError with the given terms included; and
//   pressure::CheckFlowImbalance accepts or not. On acceptance go to step 8; when the iteration is the
//   max_pressure_iterations-th without acceptance, fail.
//   Step 7 corrects the pressure: direction = volume error / pressure diagonal; pressure::ApplyZeroMeanToSealedBlobs on
//     its cell entries (the blob entries are left alone: a liquid blob at a blob connection has an air end, so it is
//     never sealed, and a sealed gas blob has no mean to remove); a velocity solve with no base momentum and no
//     pressure but the direction's push (given terms left out); the response is its volume error with the given terms
//     left out; the response is made orthogonal to the kept responses, in the order they were kept, the direction
//     taking the same combination; both are divided by the norm of the response; the pressure goes down by (volume
//     error . response) x direction; the pair is kept, and all pairs are dropped when kept_response_count are held.
//     Every dot product is one partial for each cell block, then math::TreeSum over the blocks in block order. Go back
//     to step 6.
//   Step 8 finds the power lost at the accepted velocity (ComputePowerLostToViscosity) and applies
//     pressure::ApplyPressureOffset to the accepted pressure.
//   Step 9 writes the outputs: the pressure, then the velocity after pressure (the accepted velocity at a solved face,
//     the velocity before pressure at every other place), then the accepted q_j of each blob into
//     outputs.sealed_gas_pressure (this step's, never the carried one), then the mark outputs.step_try = the equations'
//     step_try. Nothing is written before this step, and nothing after the mark.
// Outputs: outputs.pressure (Pa, 0 in a cell without an equation), outputs.velocity_after_pressure (m/s along +axis,
//   every face place) and outputs.sealed_gas_pressure (Pa above the atmosphere, one value for each sealed gas blob of
//   the equations, in blob order), the two arrays bound to the equations' grid version, distinct from every input and
//   from every array of the buffers. The result holds the report of the accepted check and the counts. On any failure,
//   kCancelled included, every array of `outputs` keeps its bytes and outputs.step_try is 0.
// Units: pressure in Pa, velocity in m/s, momentum in kg m/s, power in W.
// Order: as the steps above; every dot product by blocks, then the fixed tree. Two calls on equal inputs give equal
//   bits.
// Requires: the grid, the geometry, the cell amounts, the equations, the buffers and every array are on the CPU;
//   the geometry, the cell amounts and the equations carry one step try; `pressure_buffers` built `pressure_equations`;
//   the viscosity buffers are built for the grid (cells, face places, rate points, solids, ingredients); the arrays of
//   `outputs` are none of the arrays of the viscosity buffers or of the pressure buffers.
// Fails, in the order of the checks:
//        kBadInput          a pointer that must not be null is (the equations, the pressure buffers, the grid, the
//                           geometry, the arrays of `outputs`); rate_point_inputs.face_inertia is not null; its
//                           velocity_before_pressure is not the equations' array; its block_range is not every block;
//                           a setting is out of range (max_pressure_iterations below 1, kept_response_count below 1 or
//                           above 32); the equations hold a blocking-material face or a free solid;
//                           rate_point_inputs.material_faces, free_solids or free_solid_motion_before_pressure is
//                           not empty;
//                           blocking_material_faces or outputs.blocking_material_velocity_after_pressure or a span of
//                           `extra` is not empty, or outputs.sealed_gas_pressure does not hold one value for each
//                           sealed gas blob of the equations; the pressure or
//                           the velocity after pressure is the other, the equations' velocity before pressure or an
//                           array of the viscosity buffers
//        kRunOnCallFailed   the buffers, the grid or an array is not on the CPU
//        kWrongGridVersion  the equations or an array of `outputs` is bound to another grid version or block count than
//                           the grid
//        kWrongStageOrder   the geometry and the equations do not carry one step try (the cell amounts are checked by
//                           BuildRatePoints)
//        kBuffersTooSmall   the viscosity buffers hold fewer cells or face places than the grid, or fewer sealed gas
//                           blobs (max_sealed_gas_blobs) than the equations (magnitude the equations' count, limit the
//                           buffers'); found before the blobs' vectors or any output is written
//        kWrongStageOrder   the equations are not the build `pressure_buffers` hold (found by ComputeFaceInertia, which
//                           runs after the buffers' arrays are bound)
//        (the failures of BuildRatePoints, ComputeVelocityDiagonal and of the pressure pieces, as
//        ToViscosityFailure maps them), kVelocitySolveDidNotConverge (an inner solve used its iterations),
//        kPressureSolveDidNotConverge (max_pressure_iterations outer iterations without acceptance, or a response of
//        norm 0 or not finite, or a direction whose diagonal is not above 0 while its volume error is not 0; for the
//        first, cell_index the worst cell, magnitude its rate in 1/s and limit max_volume_error_rate; for the others
//        cell_index is kNoIndex when no cell is to blame, as for a blob and for the norm),
//        kNotFinite, kCancelled (cancel_requested was read set before an inner solve).
std::expected<ViscosityResult, ViscosityFailure> SolveViscosityAndPressure(
    const ViscosityInputs& inputs,
    const ViscositySettings& settings,
    const std::atomic<bool>* cancel_requested,
    ViscosityBuffers& buffers,
    pressure::SolvedArrays& outputs,
    ViscousCouplingArrays extra = {}
);

// Called by the private form after each array of step 9 is written, with the number of the array: 1 the pressure, 2
// the velocity after pressure, 3 the sealed gas pressures (only when the equations hold a blob).
using OnOutputArrayWritten = std::function<void(int array_number)>;

// The private form of SolveViscosityAndPressure: the same solve, calling `on_output_array_written` after each array of
// its step 9 is written, so a test can see the mark of `outputs` at each of those moments (it is 0 until the last array
// is written).
//
// Method, Requires, Fails and Order: as SolveViscosityAndPressure.
std::expected<ViscosityResult, ViscosityFailure> SolveViscosityAndPressureReportingWrites(
    const ViscosityInputs& inputs,
    const ViscositySettings& settings,
    const std::atomic<bool>* cancel_requested,
    ViscosityBuffers& buffers,
    pressure::SolvedArrays& outputs,
    ViscousCouplingArrays extra,
    const OnOutputArrayWritten& on_output_array_written
);

}  // namespace fluidity::viscosity
