// The pieces of the pressure solve that the joint solve of velocity and pressure reuses: given terms, volume error, own
// weight, start pressure and the marks of what was solved.
//
// Purpose: expose the arithmetic of the pressure solve for a search direction as well as for the physical candidate, so
//   the joint solve can run its own loop over the same equations.
//
// Idea: a solve looks at two kinds of vector. The physical candidate carries everything the scene gives: reference
//   pressures at the air ends, jumps between liquids, the flow of moving solids, the volume added to a cell and the
//   pressure a cell carried in. A search direction is a step of the solve; it carries only the part that is linear in
//   the pressure and velocity of the step. GivenTerms::kIncluded and GivenTerms::kLeftOut choose between them.
//   Example: a cell with 100 Pa, a connection to the air at a reference pressure of 20 Pa: the push of the candidate
//   counts the 20 Pa difference, the push of a search direction counts 100 Pa.
//
// The rules of pressure/flow_imbalance.h hold here too: kWrongStageOrder on equations that are not current,
// kWrongGridVersion on arrays of another grid version, unspecified outputs after a failure, every array on the
// processor of the equations (the CPU or the GPU). The forms without a blob buffer accept equations with no sealed gas
// blob only: given equations whose sealed_gas_blob_count is above 0 they return kBadInput and write nothing, since the
// far-end pressure of a blob connection is an input they lack. The forms with a blob buffer (the second group below)
// carry the blobs: one value for each sealed gas blob of the equations, entries [0, sealed_gas_blob_count), and no
// kBadInput comes from a blob or a material face in the equations. Blocking-material faces are accepted: the
// volume error adds each face's flow after the pressure, g (p_low - p_high) from its low end to its high end (an
// unsolved end at pressure 0; kLeftOut counts the same pressure part and no velocity before pressure), and the own
// weight adds g = step_duration blocked_area^2 / face_mass for each solved end of each face, not multiplied by any
// connection_scale, after the connections in ascending face_piece_index.
//
// On the GPU: every form runs on equations that hold blocking-material faces, sealed gas blobs and free solids (the
// GPU half is pressure/solve_pieces_gpu.h), and gives the CPU's bits: the faces and the pushes of a cell are gathered
// by that cell's own thread in the CPU's order, a sealed gas blob and a free solid's push sums are sums by the
// per-group rule of design step 20 (a thread for each blob, a thread for each group of a solid's pushes and one for the
// tree), and no thread adds into another's value. The buffers the forms are given (a blob buffer, the material
// velocities, the free-solid motions, the scale of the faces, the pushes) are GPU memory, checked by a thread for each
// value. The motion before pressure of the equations is the input's CPU array: the build of the equations copies it
// once into the buffers' GPU memory, the forms read it there, and the host checks the input's own values, so the
// array must not change after the build. The same holds for the pushes. A form fails with the failure of the CPU form
// on the same scene, the lowest failing item first, and writes nothing it cannot finish. No form allocates GPU memory
// beyond the one-record state of its launches (which holds the failure): ComputeBlockingMaterialVelocities writes into
// a scratch of one double for each face that the buffers hold, so every form is fit for each iteration of the joint
// solve. One cost differs from the CPU's: a form that has no PressureBuffers cannot list the connections by sealed gas
// blob again (the build of the ladder overwrites the list), so a blob's sum scans the connections as the CPU does,
// blobs times connections.
//
// The joint solve of velocity and pressure takes the material faces and the free solids as velocity unknowns, not
// eliminated: CoupledVelocities gives their velocities to the forms below (the third group), whose cell equations then
// hold the given flow of each face and solid and never a velocity recovered from the pressure.
//
// Words:
//   given terms   see GivenTerms
//   start pressure the first guess of a solve: the carried pressure in the cells that have an equation, 0 elsewhere
// Owns:    GivenTerms (declared in pressure/solve_pieces_steps.h), ComputePressurePush (with given terms),
//          ComputeVolumeError, ComputeOwnWeight, ComputeStartPressure (each also with a blob buffer),
//          ComputeBlockingMaterialVelocities, CoupledVelocities, ComputeVolumeError, ComputeCoupledPush,
//          ComputeOwnWeight and CheckFlowImbalance (each with the given velocities), ComputeWasSolved,
//          ApplyZeroMeanToSealedBlobs, ApplyPressureOffset
// Uses:    CPU-only guard (base/cpu_only.h), Buffer (base/buffer.h), GivenTerms (pressure/solve_pieces_steps.h),
//          CellValues, FaceValues (grid/grid_values.h), PressureEquations (pressure/pressure_equations.h),
//          PressureBuffers (pressure/pressure_buffers.h), PressureFailure (pressure/pressure_error.h), SolveSettings,
//          FlowImbalanceReport (pressure/pressure_solve.h)
// Implementation uses: the steps of pressure/solve_pieces_steps.h, the arrays that PressureEquations::arrays points at
// Used by: the joint solve of velocity and pressure (viscosity), the pressure solve and the tests
// Read:    docs/method-paper/fluidity-method.typ <sec-pressure-solve>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <cstdint>
#include <expected>
#include <span>

#include "fluidity/base/buffer.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_solve.h"
#include "fluidity/pressure/solve_pieces_steps.h"

namespace fluidity::pressure {

// Writes the push of every face place (N s), as the form of pressure/flow_imbalance.h: step_duration x open_area x
// (p_low - p_high + pressure_jump) at a face piece that holds a connection, 0 elsewhere. With
// GivenTerms::kLeftOut the reference pressures and the jumps count as zero.
//
// Units: pressure in Pa, push in N s.
// Example: step 0.001 s, open area 0.0025 m2, 100 Pa in the low cell, a reference pressure of 20 Pa at the high end:
//   kIncluded 0.001 x 0.0025 x 80 = 2e-4 N s; kLeftOut 0.001 x 0.0025 x 100 = 2.5e-4 N s.
// Requires: `pressure` and `push` are on the equations' processor, bound to the equations' grid version and block
//   count; `pressure` holds a finite value in every equation cell.
// Fails: as the form of pressure/flow_imbalance.h, with kBadInput for equations with sealed gas blobs.
std::expected<void, PressureFailure> ComputePressurePush(
    const PressureEquations& equations,
    const grid::CellValues<double>& pressure,
    GivenTerms given_terms,
    grid::FaceValues<double>& push
);

// Writes the volume error of every cell place (m3/s, step 21): flow_imbalance + material flow + added_volume_rate -
// squeeze_allowance (p - carried_pressure) in a cell that has an equation, 0 elsewhere. The material flow is that of
// the blocking-material faces: g (p_low - p_high) leaves the low end and enters the high end of each.
//
// Method: with GivenTerms::kIncluded the volume error is ComputeFlowImbalance(velocity) + added_volume_rate -
//   squeeze_allowance x (p - carried_pressure), step 21's form. The flow imbalance counts every face piece of the cell
//   (flow_imbalance_before_pressure of the build plus open_area x (velocity - velocity_before_pressure) of each
//   connection, in ascending face_piece_index), so the solid volume rates count as the build recorded them. With
//   GivenTerms::kLeftOut the volume error is the flow of `velocity` through the open areas of the connections only,
//   open_area x velocity, minus squeeze_allowance x p: a search direction has no added volume rate, no carried
//   pressure, no solid and no flow before pressure.
// Units: pressure in Pa, velocity in m/s, volume error in m3/s.
// Example: a cell with squeeze_allowance 2e-7 m3/(Pa s), 100 Pa, flow of `velocity` through open areas +1e-5 m3/s:
//   kLeftOut 1e-5 - 2e-5 = -1e-5 m3/s.
// Requires: `pressure`, `velocity` and `volume_error` are on the equations' processor, bound to the equations' grid
//   version and block count; `volume_error` is not the array `pressure`; `pressure` holds a finite value in every
//   equation cell and `velocity` at every connection. With kIncluded, `velocity` at a face piece that is no connection
//   must hold velocity_before_pressure, as SolvePressure writes it: those pieces are never read.
// Fails: kWrongStageOrder   `equations` is not the build its buffers hold
//        kWrongGridVersion  an array is bound to another grid version or block count
//        kRunOnCallFailed   the equations and the arrays are not on one processor that can run
//        kBadInput          the equations hold sealed gas blobs (nothing is written); `volume_error` is the array
//                           `pressure`; a velocity at a connection (face_piece_index) or a pressure in a cell
//                           (cell_index) that is not finite
//        kNotFinite         a flow or a volume error that is not finite (face_piece_index or cell_index)
//        On failure `volume_error` holds unspecified values.
std::expected<void, PressureFailure> ComputeVolumeError(
    const PressureEquations& equations,
    const grid::CellValues<double>& pressure,
    const grid::FaceValues<double>& velocity,
    GivenTerms given_terms,
    grid::CellValues<double>& volume_error
);

// Writes the own weight of every cell place (m3/(Pa s)): squeeze_allowance plus the sum over the cell's connections of
// flow_per_pressure x connection_scale, in ascending face_piece_index, plus g of each blocking-material face that has
// the cell at a solved end (unscaled), in input order; 0 in a cell with no equation. A null scale counts as 1 and gives
// CellEquation::own_weight, bit for bit.
//
// Units: connection_scale has no unit, 0 to 1 for each face piece (the joint solve passes face_inertia / velocity
//   diagonal); it is read at the connections' face places only.
// Example: squeeze_allowance 0, two connections of 5e-8 m3/(Pa s) with scales 1 and 0.5: 7.5e-8 m3/(Pa s).
// Requires: `own_weight` and `connection_scale` (when given) are on the equations' processor, bound to the equations'
//   grid version and block count; each scale at a connection is finite and not negative.
// Fails: kWrongStageOrder   `equations` is not the build its buffers hold
//        kWrongGridVersion  an array is bound to another grid version or block count
//        kRunOnCallFailed   the equations and the arrays are not on one processor that can run
//        kBadInput          the equations hold sealed gas blobs (nothing is written); a scale that is not finite or is
//                           negative (face_piece_index the connection)
//        kNotFinite         a term or an own weight that is not finite (face_piece_index or cell_index)
//        On failure `own_weight` holds unspecified values.
std::expected<void, PressureFailure> ComputeOwnWeight(
    const PressureEquations& equations,
    const grid::FaceValues<double>* connection_scale,
    grid::CellValues<double>& own_weight
);

// Writes the starting guess of a solve (Pa): carried_pressure in every cell that has an equation, 0 elsewhere.
//
// Example: a cell that carried 120 Pa and a cell with no equation: 120 and 0.
// Requires: `pressure` is on the equations' processor, bound to the equations' grid version and block count.
// Fails: kWrongStageOrder   `equations` is not the build its buffers hold
//        kWrongGridVersion  `pressure` is bound to another grid version or block count
//        kRunOnCallFailed   the equations and `pressure` are not on one processor that can run
//        kBadInput          the equations hold sealed gas blobs (nothing is written)
//        On failure `pressure` holds unspecified values.
std::expected<void, PressureFailure>
ComputeStartPressure(const PressureEquations& equations, grid::CellValues<double>& pressure);

// ---- The forms with a blob buffer ----
//
// One value for each sealed gas blob of the equations, entries [0, sealed_gas_blob_count) of a buffer on the equations'
// processor: Pa above the atmosphere (pressure), m3/s (volume error) and m3/(Pa s) (own weight). A blob buffer shorter
// than the count: kBadInput, no output written (a buffer longer than the count keeps its other entries); a blob buffer
// on another processor than the equations' while the count is above 0: kRunOnCallFailed. A blob connection's far end,
// the air end of a connection to a sealed gas blob, is at q_j + reference_pressure, with q_j the blob's pressure
// (GivenTerms::kLeftOut: the reference counts as zero). Without a blob they do what the forms without a blob buffer do
// and read no blob value. The cell values are those of the forms without a blob buffer, bit for bit, for equations with
// no blob.

// As ComputePressurePush above, with the far end of each blob connection at sealed_gas_pressure[j] +
// reference_pressure (kIncluded) or sealed_gas_pressure[j] (kLeftOut).
//
// Units: pressures in Pa, push in N s.
// Example: the spring step (cell at 0.25 Pa under a blob at 0.5 Pa, step 1 s, open area 1 m2, reference 0): the push
//   of the connection to the blob is 1 x 1 x (0.25 - 0.5) = -0.25 N s; with a reference pressure of 0.1 Pa, kIncluded
//   gives 1 x 1 x (0.25 - 0.6) = -0.35 N s and kLeftOut -0.25 N s.
// Requires: as ComputePressurePush above; `sealed_gas_pressure` holds a finite value for each blob.
// Fails: as ComputePressurePush above, with kBadInput for a blob buffer shorter than the blob count or a blob
//        pressure that is not finite, and not for the blobs of the equations. On failure `push` holds unspecified
//        values.
std::expected<void, PressureFailure> ComputePressurePush(
    const PressureEquations& equations,
    const grid::CellValues<double>& pressure,
    const Buffer<double>& sealed_gas_pressure,
    GivenTerms given_terms,
    grid::FaceValues<double>& push
);

// As ComputeVolumeError above for the cells; and for each sealed gas blob j its volume error (m3/s, section 5 C2):
//   kIncluded  inflow_j(velocity) + heat_volume_rate + boundary_volume_rate - S_j (q_j - c_j)
//   kLeftOut   inflow_j(velocity) - S_j q_j, the open areas only: no solid volume rate, no heat or boundary rate, no c
// with q_j = sealed_gas_pressure[j], c_j the blob's pressure_above_atmosphere, S_j its squeeze allowance (m3/(Pa s))
// and inflow_j the sum over the blob's connections, by the per-group rule of design step 20, of - s (open_area velocity
// [+ solid_volume_rate]), s = +1 when the air end of the connection is its low end, else -1.
//
// Example: the spring step with 0.5 m/s on both pieces, S = 1, c = 0: inflow 0.5; q = 0.5 gives 0, q = 0.6 gives -0.1
//   m3/s for both given terms.
// Requires: as ComputeVolumeError above; the two blob buffers are not one array.
// Fails: as ComputeVolumeError above, with kBadInput for a blob buffer shorter than the blob count, a blob pressure
//        that is not finite, or both blob buffers being one array; kNotFinite also for a blob's error (cell_index the
//        blob's first cell). On failure both outputs hold unspecified values.
std::expected<void, PressureFailure> ComputeVolumeError(
    const PressureEquations& equations,
    const grid::CellValues<double>& pressure,
    const Buffer<double>& sealed_gas_pressure,
    const grid::FaceValues<double>& velocity,
    GivenTerms given_terms,
    grid::CellValues<double>& volume_error,
    Buffer<double>& sealed_gas_volume_error
);

// As ComputeOwnWeight above for the cells; and for each sealed gas blob j: S_j + the sum over its connections of
// flow_per_pressure x connection_scale, by the per-group rule of design step 20 (m3/(Pa s)). A null scale gives
// S_j + sum of g, the divisor D_j of the build, bit for bit.
//
// Example: the spring step (S = 1, g = 2 on the blob's one connection): scale 0.5 gives 1 + 2 x 0.5 = 2; a null scale
//   gives 3.
// Requires: as ComputeOwnWeight above.
// Fails: as ComputeOwnWeight above, with kBadInput for a blob buffer shorter than the blob count and not for the blobs
//        of the equations; kNotFinite also for a blob's weight (cell_index the blob's first cell). On failure both
//        outputs hold unspecified values.
std::expected<void, PressureFailure> ComputeOwnWeight(
    const PressureEquations& equations,
    const grid::FaceValues<double>* connection_scale,
    grid::CellValues<double>& own_weight,
    Buffer<double>& sealed_gas_own_weight
);

// As ComputeStartPressure above for the cells; and for each sealed gas blob j its carried pressure c_j,
// pressure_above_atmosphere (Pa above the atmosphere).
//
// Example: a blob carried at 0.3 Pa: sealed_gas_pressure[0] = 0.3.
// Requires: as ComputeStartPressure above.
// Fails: as ComputeStartPressure above, with kBadInput for a blob buffer shorter than the blob count and not for the
//        blobs of the equations. On failure both outputs hold unspecified values.
std::expected<void, PressureFailure> ComputeStartPressure(
    const PressureEquations& equations,
    grid::CellValues<double>& pressure,
    Buffer<double>& sealed_gas_pressure
);

// Writes the velocity after pressure of every blocking-material face (m/s along +axis), in input order: the face's
// velocity before pressure + (step_duration blocked_area / face_mass) (p_low - p_high), an end that is no equation cell
// at pressure 0. The values SolvePressure writes as SolvedArrays::blocking_material_velocity_after_pressure, from
// `pressure` alone.
//
// Example: the velocity before pressure 0 m/s, step 0.01 s, blocked area 0.01 m2, face mass 0.5 kg, 3000 Pa in the low
//   cell and a solid cell above: 0 + 2e-4 x 3000 = 0.6 m/s.
// Requires: `pressure` is on the equations' processor, bound to the equations' grid version and block count, and holds
//   a finite value in the cell of each solved end of a face; `velocity_after_pressure` holds one value for each face.
// Fails: kWrongStageOrder   `equations` is not the build its buffers hold
//        kWrongGridVersion  `pressure` is bound to another grid version or block count
//        kRunOnCallFailed   the equations and `pressure` are not on one processor that can run
//        kBadInput          `velocity_after_pressure` does not hold one value for each face (nothing is written)
//        kNotFinite         a velocity that is not finite (face_piece_index the face's piece)
//        On failure `velocity_after_pressure` holds unspecified values, except for kBadInput (on the GPU it is not
//        written on any failure: the velocities are computed in GPU memory and copied after the check).
// `velocity_after_pressure` is CPU memory on either processor, as
// SolvedArrays::blocking_material_velocity_after_pressure.
std::expected<void, PressureFailure> ComputeBlockingMaterialVelocities(
    const PressureEquations& equations,
    const grid::CellValues<double>& pressure,
    std::span<double> velocity_after_pressure
);

// ---- The forms with given material and free-solid velocities ----
//
// For the joint solve only. A blocking-material face and a free solid are velocity unknowns of the joint solve, since
// the liquid sticks to the material and to the solid and they carry viscous terms: their velocities are given to the
// pieces and never recovered from `pressure`. The forms above that eliminate them (the material flow g (p_low - p_high)
// of the blob forms, the rank-one term of SolvePressure's check) stay for SolvePressure's arithmetic and the joint
// solve does not call them. F is the number of free solids (the length of EquationInputs::free_solids); a solid's
// motion xi = (V, Omega) is 6 numbers, V in m/s then Omega in rad/s, world axes, entries [6 s, 6 s + 6) for solid_index
// s.

// The velocities that the forms below take as given.
//
// Fails (every form below): kBadInput, with nothing written, when a pointer is null while its count is above 0 (the
//   faces for blocking_material_velocity, F for free_solid_motion); when a buffer holds fewer values than its count
//   (one for each BlockingMaterialFace, or 6 F; a longer buffer keeps its other entries); when GivenTerms::kIncluded
//   meets F > 0 and the equations' free_solid_motion_before_pressure does not hold 6 F numbers (it is empty); or for a
//   value that is not finite (face_piece_index the face's piece for a material velocity; the lowest face or entry
//   fails, on the GPU too). kRunOnCallFailed when a buffer that is read or written is on another processor than the
//   equations. A null pointer with a count of 0 is accepted.
// Requires: every buffer is on the equations' processor.
struct CoupledVelocities {
  const Buffer<double>* blocking_material_velocity = nullptr;  // m/s along +axis, one for each BlockingMaterialFace.
  const Buffer<double>* free_solid_motion = nullptr;  // V (m/s) then Omega (rad/s), 6 for each free solid.
};

// As the form with a blob buffer above for the cells, with the given velocities (the blob equations as the blob form,
// with the given blob pressures): each solved end e of blocking-material face k gets -s_e (A_k w_k -
// coverage_volume_rate) (GivenTerms::kIncluded) or -s_e A_k w_k (kLeftOut) in the cell's volume error, w_k the given
// velocity and s_e = +1 at the low end of the face's piece, -1 at the high end, whatever `pressure` is: no term g
// (p_low - p_high) is added to a given w. Each cell gets, for each FreeSolidPush entry e of the equations (ascending
// solid_index, after the material faces and before the blob terms), -push_e . (xi - xi_before) (kIncluded, xi_before
// the equations' free_solid_motion_before_pressure) or -push_e . xi (kLeftOut), with push_e = (force_per_pressure,
// torque_per_pressure).
//
// Sign of the free-solid term: it is the one that gives step 15's term +dt push^T G push in SolvePressure's operator.
//   SolvePressure eliminates a free solid as xi - xi_before = dt G P, P = the sum of push_e p_e, G = M^-1 (unguided),
//   and the cell of push e then has the volume error b - A p with -push_e . dt G P in it, so A holds +dt push_e^T G
//   push_e'. A given xi = xi_before + dt G P puts the same number in the cell.
// Units: velocities m/s and rad/s, pressures Pa, volume errors m3/s, push_e in N/Pa and N m/Pa.
// Example: the two-cell material fixture (A 0.01 m2, velocity before pressure 0): a given w of 0.3 m/s gives the low
//   cell -0.003 m3/s and the high cell +0.003 m3/s more than w = 0 does, at every pressure.
// Requires: as the form with a blob buffer above; `coupled_velocities` as CoupledVelocities says; the free solid pushes
//   and free_solid_motion_before_pressure that the equations view are alive and unchanged.
// Fails: as the form with a blob buffer above and as CoupledVelocities says.
std::expected<void, PressureFailure> ComputeVolumeError(
    const PressureEquations& equations,
    const grid::CellValues<double>& pressure,
    const Buffer<double>& sealed_gas_pressure,
    const grid::FaceValues<double>& velocity,
    CoupledVelocities coupled_velocities,
    GivenTerms given_terms,
    grid::CellValues<double>& volume_error,
    Buffer<double>& sealed_gas_volume_error
);

// Writes the push that `pressure` gives each blocking-material face and each free solid, for the momentum equations
// of the joint solve. Pressure only: no reference pressure, no jump and no given velocity enters.
//   blocking_material_push[k]  dt A_k (p_low - p_high) (N s along +axis, an unsolved end at pressure 0), faces in
//                              input order
//   free_solid_push[6 s + i]   dt x the sum over the pushes of solid s of entry i of (force_per_pressure,
//                              torque_per_pressure) x the pressure of the push's cell, i = 0, 1, 2 the force x, y, z
//                              (N s) and i = 3, 4, 5 the torque x, y, z (N m s)
// The sums of a solid are by the per-group rule of design step 20: one partial for each run of its pushes in one cell
// block, in ascending push order, then math::TreeSumOf over the partials in ascending block, so they are the bits of
// SolvePressure's push sums and do not depend on a thread order.
// Units: pressure in Pa, dt in s.
// Example: step 0.01 s, A 0.01 m2, 1 Pa in the low cell and 0 in the high cell: 1e-4 N s; with 3000 Pa under a lid
//   (the other end a solid): 0.3 N s.
// Requires: `pressure` is on the equations' processor, bound to the equations' grid version and block count, and holds
//   a finite value at the cell of each solved end of a face and of each push; each buffer is on the equations'
//   processor and holds at least one value for each blocking-material face (blocking_material_push) or 6 F values
//   (free_solid_push); the two buffers are not one array; the free solid pushes that the equations view are alive and
//   unchanged.
// Fails: kWrongStageOrder   `equations` is not the build its buffers hold
//        kWrongGridVersion  `pressure` is bound to another grid version or block count
//        kRunOnCallFailed   the equations and `pressure` are not on one processor that can run; a buffer that is used
//                           is on another processor
//        kBadInput          a buffer shorter than its count, or the two buffers are one array (nothing is written); a
//                           push that names a solid or an equation out of range (magnitude the push index)
//        kNotFinite         a push that is not finite (face_piece_index the face's piece for a face)
//        On failure the buffers hold unspecified values, except for kBadInput.
std::expected<void, PressureFailure> ComputeCoupledPush(
    const PressureEquations& equations,
    const grid::CellValues<double>& pressure,
    Buffer<double>& blocking_material_push,
    Buffer<double>& free_solid_push
);

// As the form of ComputeOwnWeight with a blob buffer above, except that each solved end of blocking-material face k
// adds g_k x material_face_scale[k] (null: 1, so g_k itself, bit for bit) in place of g_k; the joint solve passes
// face_mass_k / velocity_diagonal_k. A scale is not multiplied by any connection_scale. Free solids are left out of the
// diagonal: the free-solid term of the operator is not a diagonal term here, and the cells' own weight is the same with
// or without free solids.
//
// Units: material_face_scale has no unit, one value for each BlockingMaterialFace, in input order.
// Example: the two-cell material fixture, g = 2e-6 m3/(Pa s): a scale of 0.5 gives each end 1e-6, a null scale 2e-6,
//   and a connection_scale of 0.5 changes neither.
// Requires: as the form with a blob buffer above; a non-null `material_face_scale` is on the equations' processor and
//   holds one finite value, not negative, for each blocking-material face.
// Fails: as the form with a blob buffer above, with kBadInput for a material_face_scale shorter than the number of
//        faces, or a scale that is not finite or is negative (face_piece_index the face's piece); kRunOnCallFailed for
//        a scale on another processor than the equations.
std::expected<void, PressureFailure> ComputeOwnWeight(
    const PressureEquations& equations,
    const grid::FaceValues<double>* connection_scale,
    const Buffer<double>* material_face_scale,
    grid::CellValues<double>& own_weight,
    Buffer<double>& sealed_gas_own_weight
);

// The stop rule of CheckFlowImbalance with given blob pressures (pressure/flow_imbalance.h) with the material
// velocities and the free-solid motions given too: the cells' equations are those of ComputeVolumeError above with
// GivenTerms::kIncluded (the material faces' flow A_k w_k - coverage_volume_rate and the free solids' flow push_e .
// (xi - xi_before) from `coupled_velocities`, never recovered from `pressure`), the blob equations those of the
// given-blob form, and the report fields and the limits are the same. The norm rule, when it applies, uses the build's
// right side, as the given-blob form does.
//
// Example: one liquid cell of 0.1 m under a lid of A 0.01 m2, m 0.5 kg, dt 0.01 s (the one-cell material fixture), 3000
//   Pa, liquid at 2/3 m/s: the lid's recovered velocity is 0.6 m/s, so a given w = 0.6 gives the worst cell error of
//   SolvePressure's form, and a given w = 2/3 gives 0.01 (2/3 - 0.6) = 6.6667e-4 m3/s less. At 10000/3 Pa the recovered
//   velocity is 2/3 m/s and both forms agree; w = 2/3 + 1e-3 is kNotConverged.
// Requires: as the given-blob form of CheckFlowImbalance; `coupled_velocities` as CoupledVelocities says.
// Fails: as the given-blob form, and as CoupledVelocities says.
std::expected<FlowImbalanceReport, PressureFailure> CheckFlowImbalance(
    const PressureEquations& equations,
    const grid::CellValues<double>& pressure,
    const Buffer<double>& sealed_gas_pressure,
    const grid::FaceValues<double>& velocity,
    CoupledVelocities coupled_velocities,
    const SolveSettings& settings,
    PressureBuffers& buffers
);

// Writes what transfer reads after the solve. was_solved: 1 at each face place that holds a CellConnection (a face
// piece with open_area > 0 touching an equation cell), else 0; cell_was_solved: 1 at each cell place that holds a
// CellEquation, else 0; every place of every block of the equations' grid is written. The same on equations solved by
// SolvePressure or by the joint viscous solve. Material faces and blob terms add no mark.
//
// Example: the one-cell grid with six open face pieces: was_solved is 1 at the 6 face places of the cell and
//   cell_was_solved 1 at its cell place; every other place is 0.
// Requires: both arrays are on the processor of the equations' grid and bound to its version (SaveGridAfterPressure and
//   GridToParticles read them there); neither is an array of a transfer::GridSnapshot.
// Fails: kWrongStageOrder   `equations` is not the build its buffers hold
//        kWrongGridVersion  an array is bound to another grid version or block count
//        kRunOnCallFailed   the equations and the arrays are not on one processor that can run
//        On failure both arrays hold unspecified values.
std::expected<void, PressureFailure> ComputeWasSolved(
    const PressureEquations& equations,
    grid::FaceValues<std::uint8_t>& was_solved,
    grid::CellValues<std::uint8_t>& cell_was_solved
);

// Subtracts from each kSealed blob its volume-weighted mean, in `values` (the unit of the values), so that the blob's
// mean is 0. For a search direction. The other blobs and the places with no equation are not changed.
//
// Method: the mean of a blob is the sum over its equation cells of filled_volume x value, divided by the blob's
//   filled_volume. The sum is one partial for each (blob, cell block) pair, in ascending cell place, then math::TreeSum
//   over the blob's partials in ascending block (design step 20), the order of the blob's own filled_volume.
// Example: a sealed blob of two cells with filled volumes 1 and 3 m3 and values 4 and 8: the mean is 7 and the values
//   become -3 and 1.
// Requires: `values` is on the equations' processor, bound to the equations' grid version and block count, finite in
//   every cell of a kSealed blob; `buffers` is the buffers that hold `equations`. The call changes no solve vector: a
//   solver may call it on its search direction z (solve vector 2) and keep d (vector 3) and the others. As scratch it
//   overwrites block_partials, group_totals, first_partial_of_group and, on the CPU, blob_labels; on the GPU it
//   overwrites instead of blob_labels the arrays of the grouping of the equations by blob (equation_blob_destinations,
//   equation_blob_order, connection_offsets and the order buffers), and holds no array of weighted values: each run
//   partial sums filled_volume x value from `values` itself. connection_offsets is the connection list per equation
//   of the GPU solve, so a solver that keeps that list there rebuilds it after a call.
// Fails: kWrongStageOrder   `equations` is not the build its buffers hold
//        kWrongGridVersion  `values` is bound to another grid version or block count
//        kRunOnCallFailed   the equations and `values` are not on one processor that can run
//        kBadInput          `buffers` does not hold `equations`; a value that is not finite in a kSealed blob
//                           (cell_index the cell)
//        kNotFinite         a sum or a mean that is not finite (cell_index the blob's first cell)
//        kInternalFault     a blob whose filled volume is not above 0, which no build gives
//        On failure `values` holds unspecified values in the kSealed blobs; no other place changes.
std::expected<void, PressureFailure> ApplyZeroMeanToSealedBlobs(
    const PressureEquations& equations,
    grid::CellValues<double>& values,
    PressureBuffers& buffers
);

// Step 16: shifts each kSealed blob of `pressure` (Pa) so that its volume-weighted mean equals the volume-weighted
// mean of the carried pressure of its cells, and records the shift (Pa) as the blob's pressure_offset in `buffers`.
// The other blobs and the places with no equation are not changed.
//
// Method: as ApplyZeroMeanToSealedBlobs, for `pressure` and for the carried_pressure of the cells' equations; the
//   shift is mean of carried_pressure minus mean of `pressure`, added to every cell of the blob.
// Example: a sealed blob of two cells with filled volumes 1 and 3 m3, pressures 10 and 20 Pa (mean 17.5) and carried
//   pressures 100 and 100 Pa: the shift is +82.5 Pa and the pressures become 92.5 and 102.5 Pa.
// Requires: as ApplyZeroMeanToSealedBlobs, for `pressure`, which is not the solve vector 6 of `buffers`; the call
//   overwrites solve vector 6 with the shift of each blob (by blob) on either processor, changes no other solve
//   vector, and overwrites the scratch of ApplyZeroMeanToSealedBlobs; carried_pressure of the equations is finite (the
//   build checks it).
// Fails: as ApplyZeroMeanToSealedBlobs, with `pressure` for `values`. On failure no pressure_offset is recorded.
std::expected<void, PressureFailure>
ApplyPressureOffset(const PressureEquations& equations, grid::CellValues<double>& pressure, PressureBuffers& buffers);

}  // namespace fluidity::pressure
