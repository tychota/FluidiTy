// The limits of a pressure solve, the report of its stop rule and the solve of scenes without viscosity.
//
// Purpose: give every solve that ends in a pressure (the pressure solve, the joint solve of velocity and pressure,
//   gas) one acceptance limit, and one record of how far the pressure found is from satisfying every cell's equation;
//   and solve the equations of a scene that has no viscous ingredient.
//
// Idea: a solve is accepted when the velocity it gives balances every cell's volume: the volume error of each cell,
//   in m3/s, is at most max_volume_error_rate times the volume of liquid the cell holds. The check reads the velocity
//   after pressure and the pressure, never the vectors a solver keeps while it runs, so a solver that drifts from the
//   equations cannot report itself as accepted. FlowImbalanceReport is what that check measured.
//   SolvePressure is conjugate gradient on the equations of one build. Each iteration corrects the search direction
//   with one pass down and up the pressure ladder (coarser sets of the same equations), so a large grid needs few
//   iterations. When the error the iteration keeps passes the limit, the solve corrects the velocity and runs the
//   check; only a velocity that passes the check is returned.
//   Example: a cell of 0.001 m3 of liquid with a volume error of 1e-8 m3/s has a rate of 1e-5 1/s, below the limit of
//   2e-5 1/s; the same error in a cell of 0.0001 m3 has 1e-4 1/s and is not accepted.
//
// Words:
//   volume error rate  1/s, the size of a cell's volume error divided by its filled volume
//   equation error     m3/s, the volume errors of all cells taken together (their 2-norm in the report)
//   try copy           an array the step writes during one try and throws away when the try fails
// Owns:    SolveSettings, FlowImbalanceReport, SolvedArrays, SolveResult, SolvePressure
// Uses:    CPU-only guard (base/cpu_only.h), CellPlaceIndex, kNoIndex (grid/grid_ids.h), CellValues, FaceValues
//          (grid/grid_values.h), PressureEquations (pressure/pressure_equations.h), PressureBlob
//          (pressure/pressure_equation_types.h), PressureBuffers (pressure/pressure_buffers.h), PressureFailure
//          (pressure/pressure_error.h)
// Implementation uses: BuildPressureLadder, ApplyPressureLadderToArrays (pressure/pressure_ladder.h), the steps of the
//          ladder's pass in sweeps (pressure/pressure_ladder_sweeps.h), LoadSolveBatch (pressure/solve_batches.h),
//          CheckFlowImbalance (pressure/flow_imbalance.h), ApplyPressureOffset (pressure/coupled_solve_pieces.h), the
//          steps of pressure/pressure_solve_steps.h, ComputeBlockPartials and ComputeTotalOfBlocks
//          (pressure/block_sums.h)
// Used by: CheckFlowImbalance (pressure/flow_imbalance.h), the pressure solve and the joint solve of viscosity
// Read:    docs/method-paper/fluidity-method.typ <sec-pressure-solve>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <atomic>
#include <cstdint>
#include <expected>
#include <span>

#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_error.h"

namespace fluidity::pressure {

// The one acceptance limit of a pressure solve. The joint solve of viscosity (viscosity::SolveViscosityAndPressure) and
// gas use it too.
struct SolveSettings {
  int max_iterations = 256;
  // 1/s. The largest |volume error| of a cell per second, over its filled_volume.
  double max_volume_error_rate = 2e-5;
  // No unit. An extra limit on the norm of the equation error, as a fraction of the norm of the right side, when a
  // jump or a surface tension term is present.
  double jump_error_fraction = 1e-3;
  // The CPU reads one small progress record this often.
  int iterations_per_progress_read = 8;
};

// What CheckFlowImbalance measured. Every field comes from the velocity after pressure, never from the solver's own
// vectors.
struct FlowImbalanceReport {
  double max_volume_error_rate = 0;  // 1/s.
  // The cell of the largest rate; the lowest cell place among equal rates. kNoIndex when no cell has an equation.
  grid::CellPlaceIndex worst_cell_index{.value = grid::kNoIndex};
  // m3 this step: the step duration times the signed sum of the volume errors of the cells. Sealed gas blob equations
  // are not counted.
  double net_volume_change = 0;
  // m3 this step: the step duration times the sum of the absolute volume errors of the cells.
  double total_volume_change = 0;
  double equation_error_norm = 0;  // m3/s, the 2-norm of the volume errors of the cells.
  // 1/s. The largest |volume error| of a sealed gas blob's row over its gas_volume (step 21). 0 when the equations hold
  // no sealed gas blob.
  double max_sealed_gas_volume_error_rate = 0;
};

// The arrays SolvePressure writes: the try copies of the step, bound to the equations' grid version.
// viscosity::SolveViscosityAndPressure, the joint solve of a viscous scene, writes the same arrays and sets step_try
// the same way; it is called in place of SolvePressure, so a reader of these arrays does not know which one ran.
//
// The two spans hold one value for each blocking-material face and each sealed gas blob of the equations; a solve of
// equations with neither takes empty spans.
struct SolvedArrays {
  grid::CellValues<double>* pressure = nullptr;  // Pa, 0 in a cell without an equation.
  // m/s along +axis, every face piece: the velocity after pressure at a connection, the velocity before pressure at any
  // other piece.
  grid::FaceValues<double>* velocity_after_pressure = nullptr;
  // m/s along +axis, one for each BlockingMaterialFace in input order: the face's velocity before pressure plus
  // (step_duration blocked_area / face_mass) (p_low - p_high) of the pressure the check accepted (before the sealed
  // blobs' offset), an unsolved end at 0. The size must
  // equal PressureEquations::blocking_material_face_count (kBadInput otherwise). Written after the check passes and
  // not before; on a failure it holds no valid value.
  // In viscosity::SolveViscosityAndPressure each entry is instead the solved velocity of the near material face that
  // points at the blocking face (the face's own unknown of the joint solve), not the formula above.
  // NOLINTNEXTLINE(readability-redundant-member-init): the empty default lets a designated initializer leave it out.
  std::span<double> blocking_material_velocity_after_pressure{};
  // Pa above the atmosphere at the step end, one for each SealedGasBlob in input order: (right side + the sum of g p)
  // / divisor of the pressure the check accepted (before the sealed blobs' offset). The size must equal
  // PressureEquations::sealed_gas_blob_count (kBadInput otherwise). Written after the check passes and not before; on a
  // failure it holds no valid value.
  // NOLINTNEXTLINE(readability-redundant-member-init): the empty default lets a designated initializer leave it out.
  std::span<double> sealed_gas_pressure{};
  // The validity mark: the equations' step_try (PressureEquations::step_try) once SolvePressure
  // has written every array above and its check passed; 0 from the start of the call and after any failure. A reader
  // fails with kWrongStageOrder on 0 or on another try. viscosity::SolveViscosityAndPressure sets it the same way,
  // after it has also written its ViscousCouplingArrays.
  std::uint64_t step_try = 0;
};

// What a solve that was accepted measured and built.
struct SolveResult {
  FlowImbalanceReport report;  // The report of the check that accepted the velocity.
  // The blobs of the equations, with pressure_offset set (Pa, 0 unless the blob is kSealed). They lie in the buffers
  // and stay valid until the buffers build again.
  std::span<const PressureBlob> blobs;
  int iteration_count = 0;  // Iterations of the conjugate gradient; a restart is not one.
  // Checks that found a cell above its limit: each restarted the solve from the true error. 0 when the first check
  // accepted.
  int restart_count = 0;
  int ladder_rung_count = 0;  // Rungs of the ladder, rung 0 included.
  // Blobs beyond the direct-solve room of the buffers: each got one weighted-Jacobi pass down and up instead of a
  // direct solve.
  std::uint32_t blobs_without_direct_solve = 0;
};

// Solves for the pressure of the equations of one build, corrects the velocity and checks the result. For scenes with
// no viscous ingredient; a scene with a viscous ingredient is solved by the joint solve of velocity and pressure. The
// equations may hold blocking-material faces and sealed gas blobs: each face's velocity and each blob's pressure is
// eliminated, then recovered from the accepted pressure (design step 19, C2).
//
// Method: conjugate gradient on A p = b from the carried pressure. Per iteration (design step 19) error = b - A p;
//   z = one pass down and up the ladder (scale 1) of error, with each kSealed blob's mean removed; rz = error . z;
//   d = z + (rz / rz_before) d; q = A d with the rank-one term of each free solid; dq = d . q; p += (rz / dq) d;
//   error -= (rz / dq) q. A blocking-material face adds g (d_own - d_other) to the product of each solved end (an
//   unsolved end at 0); a sealed gas blob j adds the rank-one term - g_c h_j to the product of each cell joined to it,
//   with G_j = the sum over its connections of g d_c, h_j = G_j / D_j, and takes G_j h_j off d . q_local (a blob is
//   one unknown, p_j = (r_j + the sum of g p_c) / D_j, eliminated exactly). The error the iteration keeps has each
//   kSealed blob's total removed, shared out by
//   filled_volume, so the equations of a sealed blob are compatible; the check uses the true right side. When the
//   kept error is within the limits of the stop rule in every cell (and, with a surface tension term, within the norm
//   limit) the solve corrects the velocity (design step 21) and runs CheckFlowImbalance, which reads
//   only that velocity and the pressure. If the check fails, the solve restarts from the true error (error = b - A p, d
//   = z) and goes on; a restart costs no iteration and is followed by at least one. The sealed blobs' pressures then
//   get their offset (ApplyPressureOffset). The velocity at a connection to a sealed gas blob is corrected with the far
//   end at p_j + the connection's reference pressure. Every sum is in the order of design step 20. The check counts the
//   motion of each free solid that the pressure causes (its velocity change dt G P) as a flow out of the cells it
//   pushes, from the pressure it is given and the pushes of the equations.
// On the GPU (buffers, equations and arrays on the GPU, a build with GPU code): the same loop with the same sums in the
//   same order, so every result is the CPU's bits. The numbers of the loop (rz, dq and the step sizes) stay on the GPU,
//   in a progress record (iteration, finished flag, failure, rz, dq) and a record of scalars in the buffers. The CPU
//   starts passes (the test of the running error, then one iteration, the ladder's pass included) and makes no read of
//   the GPU between two reads of the progress record. Every launch of a pass returns at once when the solve has ended
//   (the stop rule met, max_iterations reached, or a failure), and no more passes than max_iterations - iteration + 1
//   are started before a read, so a pass started after the end changes nothing. A failure of the ladder's pass is
//   settled into the record on the GPU, under its own pass of the failure key. The reads of the CPU, in order: the
//   reads of the ladder's build, and the waits of the sort, the grouping and the prefix sum that first list the
//   equations by blob for the ladder's passes; one of the record after the start (a failure of the start); one of the
//   record after each window of passes, which runs to the next multiple of iterations_per_progress_read iterations (a
//   whole period when the count is a multiple, cut short only by the iteration limit). When that record shows the stop
//   rule met: one of the record after the velocity is corrected; the check's own reads (its sums and its status); and,
//   when the check failed, the waits of the sort, the grouping and the prefix sum that list the equations by blob again
//   for the ladder's passes (the check may have overwritten them), then one of the record after the true error of the
//   restart, and one of the record after the one iteration that follows the restart. A failure of an item adds one read
//   of the record, after the stage that holds the smallest key ran again (the whole pass, for the ladder). An iteration
//   limit with no check adds the reads of the kept error and of the equations, for the worst cell. Free solids work on
//   the GPU: the build of the equations copied their pushes to the buffers once, so the solve and its check allocate
//   nothing and copy nothing; the check's free solid term has a record of its own, so the loop's record and scalars
//   come out of a check as they went in. Blocking-material faces and sealed gas blobs work on the GPU too: the loop
//   has the face terms, the rank-one terms of the blobs and the equations of the blobs, in the same order as the CPU,
//   and the solve passes of their failures are numbered as the CPU finds them. The forms of the coupled pieces run on
//   the GPU too (pressure/coupled_solve_pieces.h).
// Batched layout (BufferSizes::max_loaded_blocks above 0, FindSolveBatches not null; design 5 F): the solve runs in
//   sweeps over the solve batches (pressure/solve_batches.h) and gives the bytes of the solve in one piece, whatever
//   the cut, when the direct-solve room (BufferSizes::max_direct_solve_values) is the same (the default room of the
//   batched layout is smaller, so the two then agree within the tolerance of the solver). A sweep loads every batch
//   once, in order (LoadSolveBatch), and runs every batch, so the failure of a sweep is the one the solve in one piece
//   finds first (the smallest failure key: the pass, then the place). The sweeps, which ReadSolveCopyReport counts: the
//   build of the ladder 5, the start 1; each iteration 3, or 4 with a kSealed blob in the equations, the first
//   iteration 3 (it has no step of an iteration before to take): sweep A takes the step of the iteration before
//   (p += step d, error -= step q), B is the weighted Jacobi pass down of the ladder at rung 0, C the pass up, D the
//   local product q_local = A_local d of the direction; A and B are one sweep when no blob is kSealed. The rungs from 1
//   up, the sums, the free solids, the sealed gas blobs, the step sizes and the stop test run on the processor between
//   the sweeps. After an iteration the step is taken by the sweep before the next test of the running error, so one
//   last sweep takes the step of the last iteration; the candidate velocity after pressure of a check is formed in 1
//   sweep; the check (CheckFlowImbalance, in the batched layout one sweep of its own, pressure/flow_imbalance.h) is 1
//   sweep; the outputs are written in 1 sweep after the check passed; a check that fails costs 3 (its candidate, the
//   check and the true error of the restart). The count of an iteration stays 3 or 4: the check runs after an
//   iteration, when the running error is within the limits, and is counted with the candidate, not with the iteration.
//   The pass of the ladder reuses the CPU arrays of the build as whole-grid scratch, as the rulings on the CPU
//   form allow; the arrays a GPU form must stream and the ones that stay whole are listed with the code
//   (pressure/pressure_solve_cpu.cc). The candidate pressure is solve vector 0 and the candidate velocity after
//   pressure lives in connection_pairs of the buffers (as the bits of doubles), so nothing is written to `outputs`
//   before the check has passed: the last sweep writes the pressure, the velocity, the velocity of each
//   blocking-material face (by the batch that stores its face piece) and the pressure of each sealed gas blob, and on a
//   cancel or a failure the arrays of `outputs` keep their bytes. The test seam ApplyOnIterationDone
//   (pressure/pressure_solve_internal.h) is called here too, after the step of the iteration is taken. In the
//   batched layout on a GPU run: kRunOnCallFailed; the GPU form streams and comes in a later module. That form needs rz
//   in the split form of design step 19 (the block partials of error . z_raw taken in sweep C, less the sum of m_b E_b
//   over the blobs), because z is not whole there when sweep D needs rz. The CPU form takes the plain dot of the
//   one-piece form and gives its bytes; the split form has other rounding, so the GPU form in batches differs from the
//   one-piece form by bytes unless the one-piece form changes to the split form too.
// Cancel: `cancel_requested` may be null. It is read before the first iteration and then after every
//   settings.iterations_per_progress_read iterations; set, the solve stops with kCancelled. In the batched layout it is
//   read before every load of the solve's own sweeps, so before every batch of the start, of each iteration, of the
//   candidate and of the check (the check's sweep takes the solve's flag through an internal form; the public
//   CheckFlowImbalance has no cancel input). It is not read by the 5 sweeps of the build of the ladder, which load
//   before the solve's own, and not by the last sweep, which writes the outputs. A cancel leaves the outputs with
//   their bytes.
// Outputs: after the check accepted the pressure, the velocity of each blocking-material face is
//   ComputeMaterialVelocityAfterPressure of it (an unsolved end at 0) and the pressure of each sealed gas blob is
//   recovered from it (the pressure the check accepted, before the sealed blobs' offset), both from the pressure alone
//   and never from a vector the solver keeps; they are written to
//   SolvedArrays::blocking_material_velocity_after_pressure and sealed_gas_pressure, in input order.
// Units: pressure in Pa, velocity in m/s, volume errors in m3/s.
// Example: the two-cell fixture 1 of the tests solves to 1.75 and 1.375 Pa in one iteration (the ladder solves a
//   blob of at most 32 cells directly), with velocities +0.5 m/s and -1.5 m/s. One liquid cell of 0.1 m under a
//   blocking material (A 0.01 m2, m 0.5 kg, u* 0) with 1 kg of liquid moving up at 1 m/s through its other piece: the
//   pressure 3333.33 Pa gives the liquid and the material 2/3 m/s, M U / (M + m).
// Requires: `equations` is the last build on `buffers` and the buffers, the equations and the arrays are on one
//   processor, the CPU or the GPU; the arrays of
//   `outputs` are bound to the equations' grid version and block count and are none of the solve vectors of
//   `buffers`; velocity_after_pressure is not the equations' velocity_before_pressure; the two spans of `outputs` have
//   one entry for each blocking-material face and each sealed gas blob of the equations; the free solid pushes the
//   equations view (PressureEquations::free_solid_pushes) are alive and unchanged. The solve overwrites the solve
//   vectors, the scratch of the ladder and of the check, and the blobs' pressure_offset; it builds the ladder.
// Fails: kBadInput           an array of `outputs` null or one of the solve vectors; velocity_after_pressure is the
//                            equations' velocity before pressure; the size of blocking_material_velocity_after_pressure
//                            is not the count of blocking-material faces or the size of sealed_gas_pressure is not the
//                            count of sealed gas blobs; a setting that is not finite, below 0, or
//                            iterations_per_progress_read below 1; `buffers` does not hold `equations`; in the
//                            batched layout also: connection_pairs holds fewer words than the grid has face places
//        kWrongGridVersion   an array of `outputs` is bound to another grid version or block count; in the batched
//                            layout also: the batches were cut for another version of the grid than the equations
//        kWrongStageOrder    `equations` is not the build `buffers` hold (rebuilt since, or the last build failed); in
//                            the batched layout also: the batches were never cut (ApplySolveBatches)
//        kRunOnCallFailed    the buffers, the equations or an array are not on one processor, or are on the GPU in a
//                            build without GPU code; on the GPU also a launch, a wait or a copy that failed; the
//                            buffers are in the batched layout and on the GPU (the GPU form streams and comes in a
//                            later module)
//        kEquationsNotPositive  rz or dq is not above 0, or a blob's direct solve is not positive (the ladder's
//                            failure); cell_index is the first cell of the blob when the ladder found it, magnitude
//                            the value
//        kNotConverged       max_iterations reached. When a check ran, the failure is the last check's (cell_index
//                            its worst cell, magnitude its largest rate in 1/s and limit
//                            settings.max_volume_error_rate). When no check ran (max_iterations is 0, or the kept
//                            error never passed the stop rule) it is the kept error's worst cell, with its rate in
//                            1/s and the same limit
//        kNotFinite          a product, a sum or a velocity that is not finite
//        kCancelled          cancel_requested was set
//        kInternalFault      as the ladder's build and pass
//        kOutOfMemory        as the ladder's build and pass, which include the room of the material-only pairs; on the
//                            GPU also the lists of the connections of the sealed gas blobs, which the solve lists
//                            again after the ladder, when the scratch arrays hold fewer items than the connections or
//                            the blobs need (the memory estimate sizes them for every scene the CPU builds); magnitude
//                            the bytes asked
//   The pressure and the velocity of `outputs` are written during the solve, at each candidate the check reads; the two
//   spans are written only after the check accepted. All are valid only when outputs.step_try equals
//   equations.step_try, which the call sets last. On every failure outputs.step_try is 0 and the arrays hold no valid
//   value: they are try copies the step discards (the spans keep the values they had unless the failure came after the
//   check). In the batched layout nothing of `outputs` is written before the check has passed: on every failure the
//   arrays and the spans keep the bytes they had.
std::expected<SolveResult, PressureFailure> SolvePressure(
    const PressureEquations& equations,
    const SolveSettings& settings,
    const std::atomic<bool>* cancel_requested,
    SolvedArrays& outputs,
    PressureBuffers& buffers
);

}  // namespace fluidity::pressure
