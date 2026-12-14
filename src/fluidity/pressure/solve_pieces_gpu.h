// The GPU half of the solve pieces of pressure/flow_imbalance.h and pressure/coupled_solve_pieces.h, private to
// pressure/: the declarations of what pressure/solve_pieces_gpu.cu defines.
//
// Purpose: let pressure/solve_pieces_cpu.cc run each piece on equations and arrays that live on the GPU without
//   including a CUDA header.
//
// Idea: the CPU half has checked the call (the equations are current, every array is bound to their grid version and on
//   their processor) and chosen the order of the launches. The functions here are those launches, thin grid-stride
//   loops over the per-item steps of pressure/solve_pieces_steps.h, one thread for each connection, equation cell, blob
//   or cell block. A piece that writes a value of each connection (face inertia, push, the velocity after the pressure)
//   runs one thread for each connection. A piece that sums over a cell's connections (flow imbalance, volume error, own
//   weight, the squares of the right sides) runs one thread for each equation cell, which visits the face pieces of its
//   cell in ascending face place and adds the terms of the connections it finds, the CPU's order, so no two threads
//   write one value and no floating-point atomic is used. A connection joins two cells, so a thread for each connection
//   would write both ends and race: that form is never launched. Every total goes through the blocks and the tree: one
//   partial for each cell block (ComputeBlockPartial), then base's ComputeTreeSum through ComputeTotalOfBlocks; a
//   blob's total is one partial for each run of the blob's equations in one cell block and a tree over them (the
//   grouping launches of pressure/pressure_equations_gpu.h and the run partials of this half, which sum filled_volume x
//   value straight from the input, so that no array holds the weighted values), the CPU's sums to the bit. A failing
//   item offers its failure key to the status record of the state with an integer atomic minimum; the CPU half reads
//   the record after each stage and, when a key is there, launches the same function again with that key in
//   SolveGpuCall::write_key, in which only the item whose key it is copies its failure to the state. The first failure
//   is the smallest key: pass kPassSolveFacePieces (the connection's face place), then kPassSolveCells (the cell
//   place), then kPassCheckCells, then kPassSealedGasEquations, then kPassBlobMeans, then the passes of the coupled
//   pieces (pressure/coupled_pieces_steps.h: kPassGivenMaterialVelocities to kPassSolidPushes), the CPU half's order.
//   This header is used only when GPU code is compiled in, so the CPU file names it only under
//   `#if defined(FLUIDITY_HAS_GPU)`. It uses the C++20 subset and includes no CPU-only header.
//
// Same bits: the CPU half and the GPU half run one function for each item, and every sum adds in the order the steps
//   fix, so every value is the same bits on both processors unless it is NaN, and the GPU functions are compiled
//   without fused multiply-add.
//
// Coupled forms: a blocking-material face is gathered by the cells at its two ends (a cell visits its face pieces in
//   ascending face place and takes each piece's faces in input order, after its connections), a free solid's given
//   motion is taken by each cell from its own pushes (arrays.free_solids lists them by equation, in ascending push
//   index), and a free solid's push sums are one partial for each group of its pushes in one cell block, one thread for
//   each group, then one thread for each solid that trees them: the per-group rule of design step 20, with no atomic on
//   a float. The values a form is given (the material velocities, the free-solid motions, the scale of the faces) are
//   GPU memory, so one thread checks each (CheckGivenMaterialVelocitiesOnGpu and its two siblings). The motion before
//   pressure of the equations is an input array of CPU memory that the build copied once into the buffers
//   (arrays.free_solids.motion_before_pressure), which the forms read there. A sealed gas blob's equation sums over the
//   blob's connections one thread for each blob. The forms that have no PressureBuffers (the volume error and the own
//   weight with a blob buffer) cannot list the connections by blob again, and the build of the ladder overwrites that
//   list, so their SolveGpuCall has arrays.blob_connection_starts null and the thread scans the connections as the CPU
//   does (the cost of a scan is blobs x connections); the check, which has the buffers, lists them again first and
//   reads its blob's own list.
//
// Scratch: a check (CheckFlowImbalance) overwrites solve vectors 2 to 6 and block_partials, so a solver restarts from
//   the pressure p (solve vector 0) after one. The means of the sealed blobs borrow no solve vector and no new buffer:
//   ApplyZeroMeanToSealedBlobs overwrites its own `values` and, as scratch, block_partials, group_totals and the arrays
//   of the grouping of the equations by blob (equation_blob_destinations, equation_blob_order,
//   first_partial_of_group, connection_offsets and the order buffers); ApplyPressureOffset overwrites its own
//   `pressure`, the pressure_offset of the blobs, solve vector 6 (the shift of each blob, as on the CPU) and the same
//   scratch. A solver keeps its search direction in solve vectors 2 to 5 across both. connection_offsets is the array
//   that design 6 calls the connection list per equation: a solver that keeps that list there must rebuild it after a
//   blob mean.
//
// State: each call builds its SolveGpuState (56 bytes of GPU memory, a synchronizing allocation and a read of the
//   state after each stage). That is only fit for calls outside the iterations: the solver keeps one state in
//   PressureBuffers (one entry of the memory estimate, as the progress record) and calls an internal form that reuses
//   it, so that nothing is allocated during an iteration.
//
// Stack: ptxas (-Xptxas=-v, release build, the build log of the CUDA container, CUDA 13.4.1) gave the GPU functions of
//   pressure/solve_pieces_gpu.cu these stack frames, in bytes for each thread, the same on sm_86, sm_89 and sm_120:
//   WriteWeightedBlobTotals, WriteSealedGasEquations, WriteSealedGasVolumeErrors, WriteSealedGasOwnWeights and
//   WritePushSumsOfSolids 512, the 64 pending sums of math::TreeSum at 8 bytes each (as WriteBlobTotals of
//   pressure/pressure_equations_gpu.h); WriteOwnWeights 304, the face pieces of one cell, the records of a piece and
//   its blocking-material faces; WriteFlowImbalances, WriteVolumeErrors and WriteRightSideSquares 200, the face pieces
//   of one cell and the records of a piece; every other function 0. No function spills. kSolveStackBytes is the
//   largest, 512 bytes per thread, under the driver's default stack of 1,024 bytes, so no launch raises the stack limit
//   and a call reserves no GPU memory beyond its state.
//
// Owns:    SolveGpuState, kSolveGpuStateBytes, SolveGpuCall, ResetSolveStateOnGpu, ResetSolveStatusOnGpu,
//          FillDoublesOnGpu, FillBytesOnGpu, ApplyFaceInertiaOnGpu, ApplyPushOnGpu, ApplyPressureOnGpu,
//          ApplyFlowImbalanceOnGpu, ApplyVolumeErrorOnGpu, ApplyOutflowToVolumeErrorOnGpu, ApplyOwnWeightOnGpu,
//          ApplySealedGasEquationsOnGpu, ApplySealedGasVolumeErrorsOnGpu, ApplySealedGasOwnWeightsOnGpu,
//          WriteStartPressureOnGpu, WriteStartPressuresOfBlobsOnGpu, CheckGivenMaterialVelocitiesOnGpu,
//          CheckGivenMotionsOnGpu, CheckMaterialFaceScalesOnGpu, ApplyMaterialVelocitiesOfFacesOnGpu,
//          ApplyMaterialPushesOnGpu, ApplyGroupPartialsOfSolidsOnGpu, ApplyPushSumsOfSolidsOnGpu,
//          WriteSolidPushesOnGpu, WriteWasSolvedOnGpu, ApplyErrorTermsOnGpu, WriteBlockPartialsOnGpu,
//          WriteBlockLargestOnGpu, ApplyWorstCellOnGpu, ApplyRightSideSquaresOnGpu, CheckWeightedValuesOnGpu,
//          ApplyWeightedBlobTotalsOnGpu, ApplyMeansOfBlobsOnGpu, ApplyMeanRemovalOnGpu, ApplyOffsetsOfBlobsOnGpu,
//          ApplyOffsetOnGpu, WriteBlobOffsetsOnGpu, kSolveStackBytes, ReadSolveStackOnGpu
// Uses:    RunOnCallStatus (base/run_on_call.h), EquationArrays (pressure/pressure_equations_steps.h),
//          EquationGpuWork (pressure/pressure_equations_gpu.h), GivenTerms, GivenMotion,
//          ErrorTermArrays (pressure/solve_pieces_steps.h), the steps of pressure/coupled_pieces_steps.h, PressureBlob
//          (pressure/pressure_equation_types.h), PressureStatusRecord (pressure/pressure_status_record.h),
//          PressureFailure (pressure/pressure_error.h)
// Used by: pressure/solve_pieces_cpu.cc, the GPU test of the pieces, and pressure/solve_pieces_gpu.cu, which defines
//          them
// Read:    docs/method-paper/fluidity-method.typ <sec-pressure-solve>

#pragma once

#include <cstdint>

#include "fluidity/base/run_on_call.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations_gpu.h"
#include "fluidity/pressure/pressure_equations_steps.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_status_record.h"
#include "fluidity/pressure/solve_pieces_steps.h"

namespace fluidity::pressure {

// What a call keeps on the GPU, in the buffers when the call has them: the record of SolveLaunchState
// (pressure/solve_pieces_steps.h).
using SolveGpuState = SolveLaunchState;

// Bytes. As kSolveLaunchStateBytes.
inline constexpr std::uint64_t kSolveGpuStateBytes = kSolveLaunchStateBytes;

// The arguments of every launch, all GPU memory. A launch reads the members it names; the CPU half fills each one
// before the stage that uses it. `write_key` is kNoFailureKey for the launch that offers keys, and the smallest key
// found for the launch that writes the failure; a launch with a key set computes every item again and writes the
// failure only.
struct SolveGpuCall {
  EquationArrays arrays{};  // The equations' arrays: cell_equations, connections, tables and the counts.
  const PressureBlob* blobs = nullptr;  // blob_count entries, read.
  PressureBlob* blobs_to_write = nullptr;  // The same blobs, where a launch writes pressure_offset.
  double step_duration = 0;  // s.
  GivenTerms given_terms = GivenTerms::kIncluded;
  double max_volume_error_rate = 0;  // 1/s.
  ValueSource value_source = ValueSource::kGivenValues;  // Which value the weighted run partials read.
  const double* pressure = nullptr;  // Pa, by cell place, read.
  const double* velocity = nullptr;  // m/s along +axis, by face place, read.
  const double* connection_scale = nullptr;  // No unit, by face place, read; null for 1.
  // The velocities that a coupled form is given, GPU memory: the material velocity of each face (m/s along +axis), the
  // free-solid motion (V then Omega, 6 for each solid) and the motion before pressure; each null when it is not given
  // (the material faces are then eliminated and the free solids add no term). Read by ApplyVolumeErrorOnGpu and the
  // checks of the given values.
  GivenMotion given{};
  const double* material_face_scale = nullptr;  // No unit, by blocking-material face, read; null for 1.
  const double* gas_pressures = nullptr;  // Pa above the atmosphere, by sealed gas blob, read; null: recovered or none.
  const double* values = nullptr;  // By cell place or by blob, read (rates, values, means or shifts: see the launch).
  const double* blob_values = nullptr;  // By blob, read.
  double* face_output = nullptr;  // By face place, written (a push, a face inertia) or replaced (a velocity).
  double* cell_output = nullptr;  // By cell place, written or replaced.
  double* blob_output = nullptr;  // By blob, written or replaced.
  double* material_face_output = nullptr;  // By blocking-material face, written (a push, a velocity after pressure).
  double* solid_output = nullptr;  // 6 for each free solid, written: the push of each solid, force then torque.
  double* blob_volume_errors =
      nullptr;  // By blob, written by ApplySealedGasEquationsOnGpu: the volume error of the equation, m3/s.
  double* blob_rates = nullptr;  // By blob, written by ApplySealedGasEquationsOnGpu: its rate, 1/s.
  ErrorTermArrays terms{};  // By cell place, written by ApplyErrorTermsOnGpu.
  std::uint8_t* face_marks = nullptr;  // By face place, written.
  std::uint8_t* cell_marks = nullptr;  // By cell place, written.
  std::uint64_t write_key = kNoFailureKey;
};

// Sets *state (GPU memory) to no failure, the fault failure, the flag 0 and no worst cell. One thread.
RunOnCallStatus ResetSolveStateOnGpu(SolveGpuState* state);

// Sets the status of *state to no failure and its failure to the fault, and keeps the flag and the worst cell. One
// thread. Run before each stage that offers keys.
RunOnCallStatus ResetSolveStatusOnGpu(SolveGpuState* state);

// Writes `fill` to the first `count` entries of `values`, one thread for each entry. Requires: count entries on the
// GPU.
RunOnCallStatus FillDoublesOnGpu(double* values, std::uint64_t count, double fill);
RunOnCallStatus FillBytesOnGpu(std::uint8_t* values, std::uint64_t count, std::uint8_t fill);

// One thread for each connection (arrays.connection_count) writes call.face_output[face place] = the face inertia
// (ApplyFaceInertiaAt) and offers the key of a failing connection (pass kPassSolveFacePieces).
RunOnCallStatus ApplyFaceInertiaOnGpu(const SolveGpuCall& call, SolveGpuState* state);

// One thread for each connection writes call.face_output[face place] = the push (ApplyPushOfConnectionAt) of
// call.pressure with call.given_terms, the far end of a connection to a sealed gas blob at call.gas_pressures[blob].
RunOnCallStatus ApplyPushOnGpu(const SolveGpuCall& call, SolveGpuState* state);

// One thread for each connection replaces call.face_output[face place], a velocity, by its velocity after call.pressure
// (ApplyPressureAt).
RunOnCallStatus ApplyPressureOnGpu(const SolveGpuCall& call, SolveGpuState* state);

// One thread for each equation (arrays.equation_count) writes call.cell_output[cell place] = the flow imbalance of
// call.velocity (ApplyFlowImbalanceAt, a gather over the cell's connections), and offers the key of a failing
// connection (pass kPassSolveFacePieces) or cell (kPassSolveCells).
RunOnCallStatus ApplyFlowImbalanceOnGpu(const SolveGpuCall& call, SolveGpuState* state);

// One thread for each equation writes call.cell_output[cell place] = the volume error (ApplyVolumeErrorAt) of
// call.pressure and call.velocity with call.given_terms and the velocities of call.given: a gather over the cell's
// connections, then its blocking-material faces and, when call.given.free_solid_motion is set, its pushes (one cell,
// one thread, the CPU's order).
RunOnCallStatus ApplyVolumeErrorOnGpu(const SolveGpuCall& call, SolveGpuState* state);

// One thread for each equation takes call.values[cell place] (the volume rate that free solids take out of the cell,
// m3/s) from call.cell_output[cell place], a volume error (ApplyOutflowToVolumeErrorAt); the failure is pass
// kPassSolveCells.
RunOnCallStatus ApplyOutflowToVolumeErrorOnGpu(const SolveGpuCall& call, SolveGpuState* state);

// One thread for each sealed gas blob (arrays.sealed_gas_blob_count) writes the volume error of its equation after the
// solve to call.blob_volume_errors[blob] and its rate to call.blob_rates[blob] (ApplySealedGasEquationAt), the pressure
// of the blob read from call.gas_pressures when that is set, else recovered from call.pressure, and the flow from
// call.velocity; the failure is pass kPassSealedGasEquations.
RunOnCallStatus ApplySealedGasEquationsOnGpu(const SolveGpuCall& call, SolveGpuState* state);

// One thread for each sealed gas blob writes call.blob_output[blob] = the volume error of its equation
// (ApplySealedGasVolumeErrorAt) from call.gas_pressures, call.velocity and call.given_terms; the failure is pass
// kPassSealedGasEquations.
RunOnCallStatus ApplySealedGasVolumeErrorsOnGpu(const SolveGpuCall& call, SolveGpuState* state);

// One thread for each equation writes call.cell_output[cell place] = the own weight (ApplyOwnWeightAt) with
// call.connection_scale, and the g of each blocking-material face at the cell scaled by call.material_face_scale.
RunOnCallStatus ApplyOwnWeightOnGpu(const SolveGpuCall& call, SolveGpuState* state);

// One thread for each sealed gas blob writes call.blob_output[blob] = its own weight (ApplySealedGasOwnWeightAt) with
// call.connection_scale; the failure is pass kPassSealedGasEquations.
RunOnCallStatus ApplySealedGasOwnWeightsOnGpu(const SolveGpuCall& call, SolveGpuState* state);

// One thread for each equation writes call.cell_output[cell place] = its carried pressure (ApplyStartPressureAt).
RunOnCallStatus WriteStartPressureOnGpu(const SolveGpuCall& call);

// One thread for each sealed gas blob writes call.blob_output[blob] = its carried pressure c_j
// (ApplyStartPressureOfBlobAt).
RunOnCallStatus WriteStartPressuresOfBlobsOnGpu(const SolveGpuCall& call);

// The checks of the values a coupled form is given, one thread for each value, which offer the failure of a value that
// is not finite and write nothing: the material velocities (arrays.material_face_count of them,
// CheckGivenMaterialVelocityAt, pass kPassGivenMaterialVelocities), the free-solid motions (6 arrays.free_solid_count,
// CheckGivenMotionAt, pass kPassGivenMotions) and the scales of the faces (CheckMaterialFaceScaleAt, pass
// kPassMaterialFaceScales, a value that is not finite or is negative).
RunOnCallStatus CheckGivenMaterialVelocitiesOnGpu(const SolveGpuCall& call, SolveGpuState* state);
RunOnCallStatus CheckGivenMotionsOnGpu(const SolveGpuCall& call, SolveGpuState* state);
RunOnCallStatus CheckMaterialFaceScalesOnGpu(const SolveGpuCall& call, SolveGpuState* state);

// One thread for each blocking-material face writes call.material_face_output[face] = its velocity after
// call.pressure (ApplyMaterialVelocityOfFaceAt, pass kPassMaterialVelocities).
RunOnCallStatus ApplyMaterialVelocitiesOfFacesOnGpu(const SolveGpuCall& call, SolveGpuState* state);

// One thread for each blocking-material face writes call.material_face_output[face] = the push of call.pressure on it
// (ApplyMaterialPushAt, pass kPassMaterialPushes).
RunOnCallStatus ApplyMaterialPushesOnGpu(const SolveGpuCall& call, SolveGpuState* state);

// The push of call.pressure on each free solid, three launches in this order, call.solid_output[6 s, 6 s + 6) = the
// force and the torque (N s, N m s). One thread for each group of pushes (the run of one solid's pushes in one cell
// block, arrays.free_solids.group_count) writes the six partials of its group (ApplyPushGroupPartialAt) to
// arrays.free_solids.group_partials; one thread for each solid trees its groups' partials in ascending group into
// arrays.free_solid_push_sums (ApplyPushSumOfSolidAt, the per-group rule of design step 20); one thread for each solid
// writes step_duration times each entry to call.solid_output (ApplySolidPushAt, pass kPassSolidPushes). No thread adds
// into another's value. The first two overwrite the buffers' scratch of the free solids (the group partials and the
// push sums of the operator).
RunOnCallStatus ApplyGroupPartialsOfSolidsOnGpu(const SolveGpuCall& call);
RunOnCallStatus ApplyPushSumsOfSolidsOnGpu(const SolveGpuCall& call);
RunOnCallStatus WriteSolidPushesOnGpu(const SolveGpuCall& call, SolveGpuState* state);

// Writes 1 to call.face_marks at the face place of each connection and to call.cell_marks at the cell place of each
// equation (two launches); the CPU half has filled both with 0.
RunOnCallStatus WriteWasSolvedOnGpu(const SolveGpuCall& call);

// The terms of the stop rule: one thread for each equation reads call.values (the volume error by cell place) and
// writes call.terms (ApplyErrorTermsAt); a cell above call.max_volume_error_rate sets state->is_any_above_limit to 1;
// the failure of a term that is not finite is pass kPassCheckCells.
RunOnCallStatus ApplyErrorTermsOnGpu(const SolveGpuCall& call, SolveGpuState* state);

// One thread for each of `block_count` cell blocks writes partials[block] = ComputeBlockPartial of the block's 64
// values (ascending place). Requires: values holds block_count x 64 entries; partials holds block_count.
RunOnCallStatus WriteBlockPartialsOnGpu(const double* values, std::uint32_t block_count, double* partials);

// One thread for each of `block_count` cell blocks writes largest[block] = the largest of the block's 64 values
// (ComputeLargestOfBlock), for values that are not negative and not NaN.
RunOnCallStatus WriteBlockLargestOnGpu(const double* values, std::uint32_t block_count, double* largest);

// One thread for each equation takes the minimum of the cell places whose rate (call.values, by cell place) is
// `largest_rate` into state->worst_cell_place (ComputeWorstCandidateAt) with an integer atomic minimum.
RunOnCallStatus ApplyWorstCellOnGpu(const SolveGpuCall& call, double largest_rate, SolveGpuState* state);

// One thread for each equation writes call.cell_output[cell place] = the square of its right side
// (ApplyRightSideSquareAt); the failure is pass kPassCheckCells.
RunOnCallStatus ApplyRightSideSquaresOnGpu(const SolveGpuCall& call, SolveGpuState* state);

// One thread for each equation offers the failure of its weighted value (CheckWeightedValueAt): the value, the
// carried pressure (call.value_source) or call.values at the cell place, that is not finite in a kSealed blob, pass
// kPassSolveCells. It writes no value.
RunOnCallStatus CheckWeightedValuesOnGpu(const SolveGpuCall& call, SolveGpuState* state);

// The totals of the blobs of the weighted values, in work.totals[blob] for each of `blob_count` blobs. Requires: the
// equations listed by blob (work.blob_order, work.first_of_group) and the run flags turned into ranks
// (work.run_index), as the launches of pressure/pressure_equations_gpu.h leave them. Two launches. One thread for each
// of `equation_count` positions writes the partial of the run it starts: filled_volume x value summed in ascending
// equation (ComputeWeightedRunPartialOfBlobAt), the value being call.values at the cell place or the carried pressure
// (call.value_source), into work.run_partials at the run's rank; then one thread for each blob writes the tree sum of
// its run partials (ComputeTotalOfBlobAt). The weighting is done here, so no array holds the weighted values.
RunOnCallStatus ApplyWeightedBlobTotalsOnGpu(
    const SolveGpuCall& call,
    const EquationGpuWork& work,
    std::uint32_t equation_count,
    std::uint32_t blob_count
);

// One thread for each of `blob_count` blobs replaces call.blob_output[blob], the weighted total, by the mean of a
// kSealed blob (ApplyMeanOfBlobAt); the failure is pass kPassBlobMeans.
RunOnCallStatus ApplyMeansOfBlobsOnGpu(const SolveGpuCall& call, std::uint32_t blob_count, SolveGpuState* state);

// One thread for each equation subtracts call.blob_values[blob] from call.cell_output[cell place] when its blob is
// kSealed (ApplyMeanRemovalAt).
RunOnCallStatus ApplyMeanRemovalOnGpu(const SolveGpuCall& call);

// One thread for each of `blob_count` blobs replaces call.blob_output[blob], the mean pressure, by the shift of a
// kSealed blob, call.blob_values[blob] (the mean carried pressure) minus it (ApplyOffsetOfBlobAt); the failure is pass
// kPassBlobMeans.
RunOnCallStatus ApplyOffsetsOfBlobsOnGpu(const SolveGpuCall& call, std::uint32_t blob_count, SolveGpuState* state);

// One thread for each equation adds call.blob_values[blob] to call.cell_output[cell place] when its blob is kSealed
// (ApplyOffsetAt).
RunOnCallStatus ApplyOffsetOnGpu(const SolveGpuCall& call);

// One thread for each of `blob_count` blobs writes call.blobs_to_write[blob].pressure_offset = call.blob_values[blob]
// for a kSealed blob (WriteOffsetOfBlobAt).
RunOnCallStatus WriteBlobOffsetsOnGpu(const SolveGpuCall& call, std::uint32_t blob_count);

// The local bytes per thread that the stack paragraph of this file's header states, and that the GPU test pins: the
// largest local memory any GPU function of this half may keep. Bytes.
inline constexpr std::uint64_t kSolveStackBytes = 512;

// Raises *largest_bytes to the most local memory per thread that any GPU function of this half keeps, as the compiler
// sized it (cudaFuncGetAttributes, localSizeBytes), among all its GPU functions. Requires: largest_bytes is not null.
// Fails: kCallFailed  a query failed; every read runs before any error is checked, so *largest_bytes is then raised by
// every read that succeeded
RunOnCallStatus ReadSolveStackOnGpu(std::uint64_t* largest_bytes);

}  // namespace fluidity::pressure
