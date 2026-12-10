// The GPU half of SolvePressure and of the free solids' term of the check, private to pressure/: the declarations of
// what pressure/pressure_solve_gpu.cu defines.
//
// Purpose: let pressure/pressure_solve_cpu.cc run the conjugate gradient of the pressure solve on equations and
//   arrays that live on the GPU without including a CUDA header.
//
// Idea: the CPU half builds the ladder, sets the start, and then runs the loop of the CPU solve as launches over the
//   per-item steps of pressure/pressure_solve_steps.h, which a CPU test replays over every thread of a launch in launch
//   order and in reverse. The numbers of the loop, rz, dq and the step sizes, never leave the GPU: a dot product is the
//   products of one launch, one partial for each cell block, the layers of math::TreeSum one launch each, and a
//   one-thread launch that stores the total; the scalar steps that follow read the totals there and write the step
//   sizes. Everything lives in the progress record (iteration, the finished flag, the failure, rz, dq) and the scalars
//   of the buffers. Every launch of the loop reads the finished flag of the progress record first and returns at once
//   when the solve has ended (the stop rule met, max_iterations reached, or a failure), so the CPU half starts passes
//   without a read and reads the record only every iterations_per_progress_read iterations and before the first; the
//   ladder's pass (pressure/pressure_ladder.h, ApplyPressureLadderInSolve) stops on the same flag and settles its own
//   failure into the record (pass kPassLadder). The reads of one solve are listed in pressure/pressure_solve.h. A
//   failing item offers its key to the record with an integer minimum; one launch after each stage that can fail
//   settles the stage (a key makes the finished flag kFailed); the CPU half, at its next read, launches the failing
//   stage again with the key in write_key, in which the finished flag is not read and the item whose key it is writes
//   the failure. The first failure is the one of the smallest key: the CPU half's order of stages, then the smallest
//   cell, push or face place. The sums of every dot product follow design step 20, and no floating-point atomic is
//   used, so the result is the CPU's bits unless a value is NaN; the functions are compiled without fused multiply-add.
//
// Scratch: a dot product uses solve vector 5 (the products), block_partials and group_totals (the layers of the tree,
//   as the ladder's pass does, so no dot product runs while a pass does). The vector 6 is the scratch of the right
//   side.
//
// Stack: ptxas (-Xptxas=-v, release build, the build log of the CUDA container, CUDA 13.4.1) gave the GPU functions of
//   pressure/pressure_solve_gpu.cu these stack frames, in bytes for each thread, the same on sm_86, sm_89 and sm_120:
//   WritePushSums, WriteSealedGasRatios and WriteSealedGasPressures 512, the 64 pending sums of math::TreeSum at 8
//   bytes each; WriteLocalProducts, WriteMaterialFaceTerms, WriteSealedGasTerms, WriteTrueErrors and WriteRightSides
//   200, the face pieces of one cell and the records of a piece; every other function 0. No function spills.
//   kPressureSolveStackBytes is the largest, 512 bytes per thread, under the driver's default stack of 1,024 bytes, so
//   no launch raises the stack limit.
//
// Owns:    PressureSolveGpuCall, ApplyMaterialFaceTermsOnGpu, ApplySealedGasTermsOnGpu, ApplySealedGasPressuresOnGpu,
//          ApplyMaterialVelocitiesOnGpu, ResetProgressOnGpu, ResetRecordOnGpu, ClearRzBeforeOnGpu,
//          CheckInputPressuresOnGpu, FillValuesOnGpu, CopyValuesOnGpu, ApplyStartPressureOnGpu, ApplyOperatorOnGpu,
//          ApplyDotProductOnGpu, ApplyTrueErrorOnGpu, ApplyRightSidesOnGpu, CheckRunningErrorOnGpu, ApplyVerdictOnGpu,
//          ApplyRzOnGpu, ApplyDirectionOnGpu, ApplyDqOnGpu, ApplyOperatorDotOnGpu, ApplyStepOnGpu,
//          FinishIterationOnGpu, ApplyNormOnGpu, ApplyCorrectionsOnGpu, SettleOnGpu, ApplyFreeSolidPushSumsOnGpu,
//          ApplyFreeSolidResponsesOnGpu, kPressureSolveStackBytes, ReadPressureSolveStackOnGpu
// Uses:    RunOnCallStatus (base/run_on_call.h), the records and steps of pressure/pressure_solve_steps.h,
//          EquationArrays (pressure/pressure_equations_steps.h), PressureBlob (pressure/pressure_equation_types.h)
// Used by: pressure/pressure_solve_cpu.cc, the GPU test of the solve, and pressure/pressure_solve_gpu.cu, which
//          defines them
// Read:    docs/method-paper/fluidity-method.typ <sec-pressure-solve>

#pragma once

#include <cstdint>

#include "fluidity/base/run_on_call.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations_steps.h"
#include "fluidity/pressure/pressure_solve_steps.h"
#include "fluidity/pressure/pressure_status_record.h"

namespace fluidity::pressure {

// The arguments of every launch, all GPU memory. A launch reads the members it names; the CPU half fills each one
// before the stage that uses it. `write_key` is kNoFailureKey for the launches of the loop; for the launch that writes
// a failure it is the key to write: the launch then computes every item again, does not read the finished flag and
// writes the failure of the item whose key it is to progress->failure.
struct PressureSolveGpuCall {
  EquationArrays arrays{};  // The equations' arrays.
  FreeSolidArrays solids{};  // The free solids' arrays; push_count 0 and group_count 0 without a free solid.
  const PressureBlob* blobs = nullptr;  // By blob index.
  ProgressRecord* progress = nullptr;
  SolveScalars* scalars = nullptr;
  // The solve vectors, one double for each cell place: p, the error, z, d, q, the products and the scratch.
  double* pressure = nullptr;
  double* error = nullptr;
  double* correction = nullptr;
  double* direction = nullptr;
  double* product = nullptr;
  double* products = nullptr;
  double* right_sides = nullptr;
  // By sealed gas blob, GPU memory: G_j of the direction (PressureArrays::sealed_gas_blob_sums), h_j = G_j / D_j (solve
  // vector 6), and the pressures of the blobs after the solve (solve vector 6 again: the operator and the correction
  // never run at once). Null without sealed gas blobs.
  double* gas_sums = nullptr;
  double* gas_ratios = nullptr;
  double* gas_pressures = nullptr;
  double* block_partials = nullptr;  // The partials of a dot product, one for each cell block (and more room).
  double* layer_values = nullptr;  // The two layer arrays of the tree, ComputeLayerValueCount(block_count) entries.
  const double* operator_input = nullptr;  // Pa, the direction of ApplyOperatorOnGpu: p at the start, d in the loop.
  const double* velocity_before_pressure = nullptr;  // m/s along +axis, by face place.
  double* velocity_after_pressure = nullptr;  // m/s along +axis, by face place, written by the correction.
  double* pressure_output = nullptr;  // Pa, by cell place, written by the correction.
  double step_duration = 0;  // s.
  double max_volume_error_rate = 0;  // 1/s.
  double jump_error_fraction = 0;  // No unit.
  std::uint32_t max_iterations = 0;
  std::uint32_t has_surface_tension_term = 0;  // 1 when the equations hold a surface tension term.
  std::uint32_t cell_place_count = 0;
  std::uint32_t face_place_count = 0;
  std::uint32_t block_count = 0;  // Cell blocks.
  std::uint64_t write_key = kNoFailureKey;
};

// Sets *progress and *scalars (GPU memory) to the start of a solve: iteration 0, running, no failure, every number 0.
// One thread.
RunOnCallStatus ResetProgressOnGpu(ProgressRecord* progress, SolveScalars* scalars);

// Sets *progress alone (GPU memory) to the start of a call: iteration 0, running, no failure. One thread. The check's
// free solid term uses it on its own record, so the solve loop's record and scalars stay as the loop left them.
RunOnCallStatus ResetRecordOnGpu(ProgressRecord* progress);

// One thread: scalars->has_rz_before becomes 0, so the next iteration has no rz before. After a restart.
RunOnCallStatus ClearRzBeforeOnGpu(const PressureSolveGpuCall& call);

// Writes `fill` to the first `count` entries of `values`, one thread for each entry; returns at once when the solve has
// ended.
RunOnCallStatus FillValuesOnGpu(const PressureSolveGpuCall& call, double* values, std::uint32_t count, double fill);

// Copies the first `count` entries of `from` to `to`, one thread for each entry; returns at once when the solve has
// ended. The ranges do not overlap.
RunOnCallStatus CopyValuesOnGpu(const PressureSolveGpuCall& call, const double* from, std::uint32_t count, double* to);

// One thread for each equation offers the failure of a pressure in `values` that is not finite (CheckInputPressureAt);
// the failure is pass kPassInputPressures.
RunOnCallStatus CheckInputPressuresOnGpu(const PressureSolveGpuCall& call, const double* values);

// One thread for each equation writes call.pressure[cell place] = its carried pressure (ApplyStartPressureAt); the
// other places hold what the CPU half filled.
RunOnCallStatus ApplyStartPressureOnGpu(const PressureSolveGpuCall& call);

// q = A d of call.operator_input into call.product, and the totals d . q_local (scalars->local_dot), the free
// solids' part (scalars->solid_dot) and the sealed gas blobs' part (scalars->dot_total, only with sealed gas blobs: the
// last dot product of the call): the push sums of each free solid, the product of each cell without the solids' term,
// the term of the blocking-material faces added to each cell (ApplyMaterialFaceTermsOnGpu), the dot product, G_j and
// h_j of each blob and the rank-one term of the blobs taken from each cell (ApplySealedGasTermsOnGpu), the response of
// the pushes added to each cell, in the order of the CPU half. A failing stage ends the solve (SettleOnGpu) and the
// stages after it return at once. Uses solve vector 5 and the scratch above, and vector 6 and the blob sums with blobs.
RunOnCallStatus ApplyOperatorOnGpu(const PressureSolveGpuCall& call);

// One thread for each equation adds to call.product[cell place] the term of the blocking-material faces at its cell
// (ApplyMaterialFaceTermsAt); the failure is pass kPassMaterialFaceTerms. No launch for equations with no face.
RunOnCallStatus ApplyMaterialFaceTermsOnGpu(const PressureSolveGpuCall& call);

// One thread for each sealed gas blob writes G_j of call.operator_input to call.gas_sums[blob] and h_j to
// call.gas_ratios[blob] (ApplySealedGasRatioAt); one thread for each equation takes its rank-one term of the blobs from
// call.product (ApplySealedGasTermAt, the failure is pass kPassSealedGasTerms); then one thread sums G_j h_j over the
// blobs in ascending blob into scalars->dot_total, or ends the solve with kNotFinite. No launch without blobs.
RunOnCallStatus ApplySealedGasTermsOnGpu(const PressureSolveGpuCall& call);

// One thread for each sealed gas blob writes its pressure after call.pressure to call.gas_pressures
// (ApplySealedGasPressureAt); the failure is pass kPassSealedGasPressures. No launch without blobs. After the accepted
// solve it writes the pressures the CPU half reads back.
RunOnCallStatus ApplySealedGasPressuresOnGpu(const PressureSolveGpuCall& call);

// One thread for each blocking-material face writes its velocity after call.pressure, the solve's p, to `velocities`
// (one entry for each face, m/s along +axis; ApplyMaterialVelocityAt). The outputs of an accepted solve, which the CPU
// half reads back and checks. No launch without faces.
RunOnCallStatus ApplyMaterialVelocitiesOnGpu(const PressureSolveGpuCall& call, double* velocities);

// The dot product of two arrays over the equation cells into *destination (GPU memory): the products in
// call.products (zero at every other place), one partial for each cell block, math::TreeSum over the partials in block
// order. The arrays are neither call.products nor call.block_partials.
RunOnCallStatus
ApplyDotProductOnGpu(const PressureSolveGpuCall& call, const double* left, const double* right, double* destination);

// One thread for each equation writes the true error into call.error (ApplyTrueErrorAt) from call.product; the failure
// is pass kPassTrueError.
RunOnCallStatus ApplyTrueErrorOnGpu(const PressureSolveGpuCall& call);

// One thread for each equation writes its right side to `values` (ApplyRightSideAt); the failure is pass
// kPassRightSides.
RunOnCallStatus ApplyRightSidesOnGpu(const PressureSolveGpuCall& call, double* values);

// One thread for each equation tests call.error against its limit (CheckRunningErrorAt) and sets
// scalars->is_any_above_limit; the failure is pass kPassRunningError.
RunOnCallStatus CheckRunningErrorOnGpu(const PressureSolveGpuCall& call);

// One thread: decides whether the loop ends at the test of the running error (ComputeEndOfRunningError), with the total
// of the squared error in scalars->dot_total when the equations hold a surface tension term, and clears the flag of the
// test.
RunOnCallStatus ApplyVerdictOnGpu(const PressureSolveGpuCall& call);

// One thread: takes rz from scalars->dot_total, ends the solve with the failure of ComputeCarryRatioOfRz or stores rz
// in progress->rz and the carry ratio in scalars->carry_ratio.
RunOnCallStatus ApplyRzOnGpu(const PressureSolveGpuCall& call);

// One thread for each equation writes the search direction into call.direction (ApplyDirectionAt).
RunOnCallStatus ApplyDirectionOnGpu(const PressureSolveGpuCall& call);

// One thread: d . A d of the operator: ends the solve with the failure of ComputeStepLengthOfDq, or stores dq in
// progress->dq and the step length in scalars->step_length.
RunOnCallStatus ApplyDqOnGpu(const PressureSolveGpuCall& call);

// One thread: the same for the operator of the start, where there is no rz: ends the solve with the failure of
// ComputeOperatorDot or stores nothing.
RunOnCallStatus ApplyOperatorDotOnGpu(const PressureSolveGpuCall& call);

// One thread for each equation moves call.pressure and call.error along the direction and the product (ApplyStepAt).
RunOnCallStatus ApplyStepOnGpu(const PressureSolveGpuCall& call);

// One thread: rz becomes rz before, an rz before exists, and the iteration count rises by one.
RunOnCallStatus FinishIterationOnGpu(const PressureSolveGpuCall& call);

// One thread: the norm of the right side, the square root of scalars->dot_total, into scalars->right_side_norm.
RunOnCallStatus ApplyNormOnGpu(const PressureSolveGpuCall& call);

// One thread for each connection writes call.velocity_after_pressure from call.pressure (ApplyCorrectionAt); the
// failure is pass kPassCorrections.
RunOnCallStatus ApplyCorrectionsOnGpu(const PressureSolveGpuCall& call);

// One thread: when the solve runs and a key was offered since, ends it with kFailed. Run after each stage that can
// fail.
RunOnCallStatus SettleOnGpu(const PressureSolveGpuCall& call);

// The push sums of every free solid for `direction` (one launch over the groups, one over the solids) and the velocity
// change of every solid, into call.arrays.free_solid_push_sums and call.solids.velocity_changes. Used by the operator
// and by the free solids' term of the check.
RunOnCallStatus ApplyFreeSolidPushSumsOnGpu(const PressureSolveGpuCall& call, const double* direction);

// One thread for each equation adds the response of its pushes to `values` (ApplyPushResponsesAt); the failure is pass
// kPassPushResponses.
RunOnCallStatus ApplyFreeSolidResponsesOnGpu(const PressureSolveGpuCall& call, double* values);

// The local bytes per thread that the stack paragraph of this file's header states, and that the GPU test pins: the
// largest local memory any GPU function of this half may keep. Bytes.
inline constexpr std::uint64_t kPressureSolveStackBytes = 512;

// Raises *largest_bytes to the most local memory per thread that any GPU function of this half keeps, as the compiler
// sized it (cudaFuncGetAttributes, localSizeBytes). Requires: largest_bytes is not null.
// Fails: kCallFailed  a query failed
RunOnCallStatus ReadPressureSolveStackOnGpu(std::uint64_t* largest_bytes);

}  // namespace fluidity::pressure
