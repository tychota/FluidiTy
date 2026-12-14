// The pieces of the pressure solve that act on one array at a time: face inertia, push, correction and flow imbalance.
//
// Purpose: expose what SolvePressure does with the equations, one array at a time, so the joint solve of velocity and
//   pressure, the checks and the tests can call each piece alone.
//
// Idea: the equations know, for each connection, how much its velocity and flow change per pascal. A pressure for
//   each cell then gives each connection a push (a change of momentum), the push divided by the mass it accelerates
//   (the face inertia) is a change of velocity, and the flow of the velocities through the faces of a cell is its
//   flow imbalance. Each function below is one of those steps over the whole grid.
//   Example: a cell of 1 m width in a 1 x 1 x 1 grid, 1 m/s along +x on its low x face piece and 0 on the others, all
//   six face pieces open to the air: the flow imbalance of the cell is +1 m3/s (1 m2 x 1 m/s enters).
//
// Every piece (this header and pressure/coupled_solve_pieces.h) fails kWrongStageOrder on equations that are not
// current and kWrongGridVersion on arrays of another grid version, and a failed piece leaves its output arrays with
// unspecified values; it changes nothing else. Equations with blocking-material faces, free solids and (in the forms
// with a blob buffer) sealed gas blobs are accepted on either processor, with the same results and failures: no form
// fails kRunOnCallFailed for them, only for arrays on another processor than the equations or a failed GPU call.
// Of the faces, ComputeFaceInertia, ComputePressurePush, ApplyPressure and ComputeFlowImbalance leave them out (the
// flow of the liquid's velocity only; a material face's velocity before pressure is already in the build's flow
// imbalance), and CheckFlowImbalance counts each face's flow after the pressure, recovered from `pressure`, also when
// the equations hold free solids (the free solids' outflow term reads the pushes and the pressure, not the faces).
// Equations that hold sealed gas blobs (C2 (b)) are kBadInput in the forms without a blob buffer that need a blob's
// far-end pressure (the pushes, the volume error, the own weight, the start pressure): the forms with a blob buffer,
// and the forms with given material and free-solid velocities, are in pressure/coupled_solve_pieces.h.
// CheckFlowImbalance accepts them: it recovers each blob's pressure from `pressure` and checks each blob's equation,
// or, in its second form, reads the blob pressures it is given. 0 on a face piece with no connection: its velocity is
// given, not solved. The pieces run on the processor of the equations (the CPU, or the GPU in a build with GPU code,
// pressure/solve_pieces_gpu.h): every array must be on it, else kRunOnCallFailed. A check (CheckFlowImbalance)
// overwrites solve vectors 2 to 6 of the buffers and block_partials, on either processor, so a solver restarts from the
// pressure p after one. The means of the sealed blobs (ApplyZeroMeanToSealedBlobs, ApplyPressureOffset) overwrite no
// solve vector except that ApplyPressureOffset overwrites vector 6 with its shifts, on either processor, so a solver
// keeps its search direction across them; their other scratch is named in pressure/coupled_solve_pieces.h.
//
// Batched layout (equations built on buffers with BufferSizes::max_loaded_blocks above 0, FindSolveBatches not null):
// CheckFlowImbalance, in every form here and in pressure/coupled_solve_pieces.h, is one sweep over the solve batches
// (pressure/solve_batches.h): every batch is loaded once, in order (LoadSolveBatch; the public forms have no cancel
// input, so no flag is read, while the check inside SolvePressure reads the solve's flag before every load), and checks
// the entries that its range holds. Which entries one batch reads:
//   - A cell's equation and a sealed gas blob: each by exactly one batch. A cell's volume error, its terms and the
//     square of its right side are written by the batch whose range holds the cell, and a blob's balance is checked by
//     the batch whose range holds the blob's first cell, whichever batches hold the rest of its cells.
//   - A connection or a blocking-material face on a batch border: by both batches, once for each end cell's own term,
//     as the check in one piece adds a connection's or a face's flow to both of its ends. Each batch writes only its
//     own cells, so no value is written twice. "Exactly one batch" does not cover connections and faces.
//   - A free solid's push: in the form that gives the free solids' motion, with its cell (by the batch that holds the
//     cell); in the form that eliminates them, the push sums come first, whole, from the step before the sweep (below),
//     and the sweep takes each cell's own outflow from them with that cell.
// The report's maxima are kept in the order of the batches and its sums by block partials in ascending block order,
// then one tree sum, so the report is the one of the check in one piece, bit for bit, whatever the cut. Its failure is
// the one of the check in one piece (the stage of the check first, then the key), not the smallest key over all stages.
// The report is formed after the sweep, and a failed check leaves the scratch unspecified as before.
// What runs on the processor and not in the sweep: the free solids' outflow, ApplyFreeSolidOutflowRates (the push sums
// P = the sum of push_e p_e by block partials, then one tree sum), before the sweep, on whole CPU arrays. A GPU form
// must take those push sums from the streamed pressure, either in the check's sweep (a partial of push_e p_e for each
// cell of the loaded piece, summed in block order after it) or in a sweep of its own before it, as it takes the arrays
// below. The arrays read are the whole CPU arrays (a CPU batched run computes on whole CPU arrays); a GPU form must
// stream the equations and connections through the loaded piece. Extra failures: kWrongStageOrder when the batches
// were never cut, kWrongGridVersion when they were cut for another version of the grid than the equations',
// kRunOnCallFailed when the buffers are batched and on the GPU (the GPU form streams and comes in a later module).
// The other pieces (ComputeFaceInertia,
// ComputePressurePush, ComputeVolumeError, ComputeOwnWeight, ComputeStartPressure, ApplyPressure, ComputeFlowImbalance,
// ComputeBlockingMaterialVelocities, ComputeCoupledPush, ComputeWasSolved, ApplyZeroMeanToSealedBlobs,
// ApplyPressureOffset, every form) take no sweep: in a CPU batched run they compute on the whole CPU arrays of the
// equations and give the bytes of the same call on equations built in one piece (Rulings 113-114). The build of
// equations on batched buffers fails kRunOnCallFailed on the GPU, so no piece sees such equations there; the GPU
// form of the batched layout, in a later module, gives them their streamed forms.
//
// Words:
//   push          N s, the change of momentum that the pressures give the liquid of one face piece in one step
//   face inertia  kg, the mass of that liquid that one push accelerates
// Owns:    ComputeFaceInertia, ComputePressurePush (without given terms), ApplyPressure, ComputeFlowImbalance,
//          CheckFlowImbalance (both forms)
// Uses:    CPU-only guard (base/cpu_only.h), Buffer (base/buffer.h), CellValues, FaceValues (grid/grid_values.h),
//          PressureEquations (pressure/pressure_equations.h), PressureBuffers (pressure/pressure_buffers.h),
//          PressureFailure (pressure/pressure_error.h), SolveSettings, FlowImbalanceReport
//          (pressure/pressure_solve.h)
// Implementation uses: the steps of pressure/solve_pieces_steps.h, ApplyFreeSolidOutflowRates
//          (pressure/pressure_solve_internal.h), the arrays that PressureEquations::arrays points at
// Used by: the joint solve of velocity and pressure (viscosity), the pressure solve, the checks and the tests
// Read:    docs/method-paper/fluidity-method.typ <sec-pressure-solve>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <expected>

#include "fluidity/base/buffer.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_solve.h"

namespace fluidity::pressure {

// Writes the face inertia of every face place (kg): open_area x pressure_distance x face_density at a face piece that
// holds a connection, 0 at every other face place.
//
// Method: step_duration x open_area / velocity_per_pressure of the connection, which equals the product up to
//   rounding, since a connection keeps velocity_per_pressure = step_duration / (face_density x pressure_distance).
// Example: open area 0.0025 m2, pressure distance 0.05 m, face density 1,000 kg/m3: 0.125 kg.
// Requires: `face_inertia` is on the processor of the equations, bound to the equations' grid version and block count.
// Fails: kWrongStageOrder   `equations` is not the build its buffers hold (rebuilt since, or after a failed build)
//        kWrongGridVersion  `face_inertia` is bound to another grid version or block count than the equations
//        kRunOnCallFailed   the equations and `face_inertia` are not on one processor that can run
//        kNotFinite         an inertia that is not finite; face_piece_index is the lowest such face place
//        On failure `face_inertia` holds unspecified values.
std::expected<void, PressureFailure>
ComputeFaceInertia(const PressureEquations& equations, grid::FaceValues<double>& face_inertia);

// Writes the push of every face place (N s): step_duration x open_area x (p_low - p_high + pressure_jump) at a face
// piece that holds a connection, with the reference pressure at an end that is no equation cell; 0 at every other
// face place. The same as the form with GivenTerms in pressure/coupled_solve_pieces.h with GivenTerms::kIncluded.
//
// Units: pressure in Pa, push in N s.
// Example: step 0.001 s, open area 0.0025 m2, 100 Pa in the low cell, 40 Pa in the high cell, no jump: 1.5e-4 N s.
// Requires: `pressure` and `push` are on the equations' processor, bound to the equations' grid version and block
//   count; `pressure` holds a finite value in every equation cell.
// Fails: kWrongStageOrder   `equations` is not the build its buffers hold
//        kWrongGridVersion  `pressure` or `push` is bound to another grid version or block count
//        kRunOnCallFailed   the equations and the arrays are not on one processor that can run
//        kBadInput          the equations hold sealed gas blobs (their far-end pressure is an input these forms
//                           lack; nothing is written), or a pressure that is not finite in an equation cell
//                           read by a connection (face_piece_index the connection)
//        kNotFinite         a push that is not finite; face_piece_index is the lowest such face place
//        On failure `push` holds unspecified values.
std::expected<void, PressureFailure> ComputePressurePush(
    const PressureEquations& equations,
    const grid::CellValues<double>& pressure,
    grid::FaceValues<double>& push
);

// Adds the change that `pressure` causes to the velocity of every connection's face piece (m/s along +axis):
// velocity += push / face_inertia. A face piece with no connection keeps its velocity.
//
// Sealed gas: at a connection to a sealed gas blob the far end is at the connection's reference_pressure and the blob
// pressure is not read, since this form has no blob buffer. The spring step of the tests (a cell at 0.25 Pa between
// open air below and a blob at 0.5 Pa above, 1 m/s before pressure) gives 1.5 m/s on the upper piece here, not the
// coupled 0.5 m/s; a caller that wants the coupled velocity adds push / face_inertia from the push of the form with a
// blob buffer (pressure/coupled_solve_pieces.h).
//
// Note: push / face_inertia is not bit equal to step 21's closed form velocity_per_pressure x (p_low - p_high + j)
//   (four roundings against one); a solve that wants the closed form's bits must not use this function.
//
// Units: pressure in Pa, velocity in m/s.
// Example: push 1.5e-4 N s, face inertia 0.125 kg: +1.2e-3 m/s.
// Requires: `pressure` and `velocity` are on the equations' processor, bound to the equations' grid version and block
//   count; `velocity` is not the array the equations keep as velocity_before_pressure (they hold it as a view: it must
//   not change); `velocity` holds a finite value at every connection.
// Fails: kWrongStageOrder   `equations` is not the build its buffers hold
//        kWrongGridVersion  `pressure` or `velocity` is bound to another grid version or block count
//        kRunOnCallFailed   the equations and the arrays are not on one processor that can run
//        kBadInput          `velocity` is the array of velocity_before_pressure; a pressure or a velocity that is not
//                           finite where a connection reads it (face_piece_index the connection)
//        kNotFinite         a velocity that is not finite after the change; face_piece_index is the lowest
//        On failure `velocity` holds unspecified values at the connections.
std::expected<void, PressureFailure> ApplyPressure(
    const PressureEquations& equations,
    const grid::CellValues<double>& pressure,
    grid::FaceValues<double>& velocity
);

// Writes the flow imbalance of every cell place (m3/s): inflow minus outflow of the flow of `velocity` through the
// face pieces of the cell, 0 in a cell that has no equation. It is the flow of the velocity only: no added volume rate
// and no squeeze term. It counts the same face pieces, with the same sign and order, as step 14's
// flow_imbalance_before_pressure: every face piece with an equation end, open_area x velocity +
// solid_volume_rate, so the solid volume rates and the open pieces that are no connection (to a solid cell) are in it.
//
// Method: a cell starts from its flow_imbalance_before_pressure, the sum of open_area x velocity_before_pressure +
//   solid_volume_rate over its face pieces in ascending face place; then, for each connection in ascending
//   face_piece_index, open_area x (velocity - velocity_before_pressure) leaves the low cell and enters the high cell.
//   At velocity_before_pressure the result is flow_imbalance_before_pressure, bit for bit. The viscosity module's
//   invariant (open_volume x the stretch values, with rate_from_solids, equals minus this: this function counts
//   inflow minus outflow, a stretch value outflow minus inflow) holds for the same reason.
// Units: velocity in m/s, flow imbalance in m3/s.
// Example: the one-cell grid above with 1 m/s on the low x face piece and 0 before pressure: +1 m3/s.
// Requires: `velocity` and `flow_imbalance` are on the equations' processor, bound to the equations' grid version and
//   block count; `velocity` holds a finite value at every connection; at a face piece that is no connection `velocity`
//   must hold velocity_before_pressure, as SolvePressure writes it (those pieces are never read: their flow stays as
//   the build counted it).
// Fails: kWrongStageOrder   `equations` is not the build its buffers hold
//        kWrongGridVersion  `velocity` or `flow_imbalance` is bound to another grid version or block count
//        kRunOnCallFailed   the equations and the arrays are not on one processor that can run
//        kBadInput          a velocity that is not finite at a connection (face_piece_index the connection)
//        kNotFinite         a flow or an imbalance that is not finite (face_piece_index the connection, or
//                           cell_index the cell, the lowest of the connections' failures first)
//        On failure `flow_imbalance` holds unspecified values.
std::expected<void, PressureFailure> ComputeFlowImbalance(
    const PressureEquations& equations,
    const grid::FaceValues<double>& velocity,
    grid::CellValues<double>& flow_imbalance
);

// The one stop rule of every pressure solve (design step 21): measures how far `pressure` and `velocity` are from
// satisfying every cell's equation, and fails with kNotConverged when a cell is above the limit.
//
// Method: `velocity` is the velocity after pressure. The check never recomputes it from the pressure and never reads a
//   vector of a solver: the flow through each connection comes from `velocity` alone (the same arithmetic as
//   ComputeVolumeError with GivenTerms::kIncluded, so the solid volume rates and the added volume rate count as the
//   build recorded them), and `pressure` enters in the squeeze term and in the free solids' term. For each cell with
//   an equation, in ascending cell place:
//     volume_error = flow_imbalance + material_flow_change + added_volume_rate
//                    - squeeze_allowance (p - carried_pressure) - free_solid_outflow_rate         (m3/s)
//   material_flow_change is 0 unless the equations hold blocking-material faces: each face carries A (u_k - u) =
//   g (p_low - p_high) (an unsolved end at pressure 0) from its low end to its high end, so the low end loses and
//   the high end gains it; u_k is the face's velocity after the pressure, recovered from `pressure`, never read.
//     rate         = |volume_error| / filled_volume                                                   (1/s)
//   free_solid_outflow_rate is 0 unless the equations hold free solids (EquationArrays::free_solid_count above 0).
//   Then the check computes it from `pressure` and the pushes of `equations` (free_solid_pushes): the push sums P of
//   each solid by design step 20's order, the velocity change dt G P of the solid, and for each push of a cell
//   push . (dt G P), the A27 sign. A free solid that the pressure pushes takes that volume out of the cells it
//   pushes, so A p = b gives a volume error of 0 with it and not without it. Equations with no free solid keep the
//   bits of the check without the term.
//   The sums run one partial for each cell block, in ascending cell place, then math::TreeSum over the partials in
//   block order (design step 20), so the report does not depend on the order of any thread.
//     max_volume_error_rate  the largest rate; worst_cell_index the cell of it, the lowest place among equal rates
//     net_volume_change      step_duration x sum of volume_error;  total_volume_change step_duration x sum of
//                            |volume_error|
//     equation_error_norm    the 2-norm of the volume errors, m3/s
//   Each sealed gas blob j of the equations (C2 (b)) has its pressure recovered from `pressure`, p_j = (r_j + the sum
//   over its connections of g p_c) / D_j (the sum by the per-group rule of design step 20, p_c the pressure of the
//   connection's liquid cell), and its row is checked like a cell's:
//     blob_error = inflow_after + heat_volume_rate + boundary_volume_rate - S_j (p_j - c_j)                (m3/s)
//   with inflow_after = the sum over the blob's connections of - s (open_area velocity + solid_volume_rate), s = +1
//   when the air end is the low end of the piece, and S_j the gas squeeze allowance. The largest |blob_error| over
//   gas_volume is max_sealed_gas_volume_error_rate; a blob row is not counted in net_volume_change, total_volume_change
//   or equation_error_norm. The velocity at a connection to a blob is the one given, so a velocity that is not the
//   correction of the pressure shows in the blob's row.
//   Accepted when every cell has |volume_error| <= settings.max_volume_error_rate x filled_volume, every blob has
//   |blob_error| <= settings.max_volume_error_rate x gas_volume and, when the
//   build counted a surface tension term (EquationArrays::surface_tension_term_count above 0: a connection with a
//   pressure_jump other than 0, or an air end with a surface tension times curvature other than 0, which
//   reference_pressure holds together with the air pressure), norm2(volume_error) <= settings.jump_error_fraction x
//   norm2(right side), the right side of a cell being that of ComputeRightHandSideOfRow. A flat surface has curvature
//   0 and adds no term; the right side of a cell with a sealed gas blob connection includes g r_j / D_j.
// Units: pressure in Pa, velocity in m/s, volume errors in m3/s, rates in 1/s, volume changes in m3.
// Example (sealed gas): one liquid cell of 1 m3 with weights g = 2 m3/(Pa s) to the air below and to a gas blob
//   of 1.4 m3 above (S = 1, D = 3, r = 1 m3/s), 0.5 m/s on both pieces: the cell's volume error is 0; with 0.3 Pa the
//   blob's pressure is (1 + 0.6) / 3 = 0.5333 Pa and its balance is 0.5 - 0.5333 = -0.0333 m3/s, a rate of 0.0238 1/s.
// Example: the two-cell fixture 1 of the tests (L of 1 m3 and S of 0.125 m3) with the exact pressures 1.75 and 1.375
//   Pa and the velocity they give: every volume error is 0 and the report is all zeros; with 1.7 and 1.4 Pa the
//   volume errors are +0.025 and -0.0375 m3/s, the rates 0.025 and 0.3 1/s, worst_cell_index the cell of S.
// Requires: `pressure` and `velocity` are on the equations' processor, bound to the equations' grid version and block
//   count, and are none of the solve vectors 2 to 6 of `buffers`; `buffers` is the buffers that hold `equations`; the
//   pressure is finite in every equation cell and the velocity at every connection; the free solid pushes the
//   equations view are alive and unchanged. After a check a solver restarts from p: the check overwrites the solve
//   vectors 2 to 6 (z, d, q, the products and volume_error), with block_partials and the free solid push sums of the
//   build's record, as scratch, and leaves vectors 0 and 1 alone. With free solids, solve vector 3 holds the free
//   solids' volume rates until the volume errors are formed.
// Fails: kWrongStageOrder   `equations` is not the build its buffers hold
//        kWrongGridVersion  `pressure` or `velocity` is bound to another grid version or block count
//        kRunOnCallFailed   the equations and the arrays are not on one processor that can run, or, on the GPU, a
//                           launch, a wait or a copy failed. Equations with blocking-material faces, sealed gas
//                           blobs or free solids are accepted on either processor.
//        kOutOfMemory       on the GPU, the arrays that list the connections of the sealed gas blobs hold fewer items
//                           than the connections or the blobs need (the memory estimate sizes them for every scene the
//                           CPU builds); magnitude the bytes asked
//        kBadInput          `buffers` does not hold `equations`; `pressure` or
//                           `velocity` is a scratch vector of `buffers`; a setting that is not finite or is below 0;
//                           a pressure or a velocity that is not finite where it is read (cell_index or
//                           face_piece_index); a free solid push out of range or out of order
//        kNotFinite         a flow, a push sum, a volume error, a rate, a blob pressure or a sum that is not finite
//        kNotConverged      a cell has |volume_error| above its limit, a sealed gas blob has |blob_error| above its
//                           limit, or the norm rule above fails. std::expected carries no report on failure:
//                           cell_index is the report's worst_cell_index, magnitude the largest rate (1/s) and limit
//                           settings.max_volume_error_rate for the cell rule; the first cell of the blob of the
//                           largest blob rate (1/s) for the blob rule, with the same limit; or the norm of the volume
//                           errors and the limit jump_error_fraction x norm of the right side (m3/s) for the norm rule
//        On failure the scratch holds unspecified values; nothing else changes.
std::expected<FlowImbalanceReport, PressureFailure> CheckFlowImbalance(
    const PressureEquations& equations,
    const grid::CellValues<double>& pressure,
    const grid::FaceValues<double>& velocity,
    const SolveSettings& settings,
    PressureBuffers& buffers
);

// The stop rule of CheckFlowImbalance above with the pressure of each sealed gas blob given, in `sealed_gas_pressure`
// (Pa above the atmosphere, entries [0, sealed_gas_blob_count)), instead of recovered from `pressure`. The cells' rows
// and the material velocities are as in the form above (the material faces' flow is recovered from `pressure`); each
// blob row is blob_error = inflow_after + heat_volume_rate + boundary_volume_rate - S_j (q_j - c_j) with q_j =
// sealed_gas_pressure[j], checked against settings.max_volume_error_rate x gas_volume, and
// max_sealed_gas_volume_error_rate is the largest |blob_error| over gas_volume. The norm rule, when it applies, uses
// the right side of the equations as the form above does: the build's, which holds g r_j / D_j of the elimination of
// each blob, so this form accepts as SolvePressure's form does.
// Example (sealed gas): the spring step with p = 0.25 Pa and 0.5 m/s on both pieces (S = 1, c = 0, V = 1.4 m3): q = 0.5
//   + 1.4e-5 Pa gives blob_error = -1.4e-5 m3/s and max_sealed_gas_volume_error_rate = 1e-5 1/s; q = 0.6 Pa gives
//   kNotConverged (a rate of 0.1 / 1.4 = 0.0714 1/s).
// Requires: as the form above; `sealed_gas_pressure` is on the equations' processor and holds a finite value for each
//   blob.
// Fails: as the form above, with kBadInput for a blob buffer shorter than the blob count or a blob pressure that is
//        not finite (cell_index the blob's first cell).
std::expected<FlowImbalanceReport, PressureFailure> CheckFlowImbalance(
    const PressureEquations& equations,
    const grid::CellValues<double>& pressure,
    const Buffer<double>& sealed_gas_pressure,
    const grid::FaceValues<double>& velocity,
    const SolveSettings& settings,
    PressureBuffers& buffers
);

}  // namespace fluidity::pressure
