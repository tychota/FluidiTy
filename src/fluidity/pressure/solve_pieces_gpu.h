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
//   runs one thread for each connection. A piece that sums over a cell's connections (flow imbalance, volume error,
//   own weight, the squares of the right sides) runs one thread for each equation cell, which visits the face pieces of
//   its cell in ascending face place and adds the terms of the connections it finds, the CPU's order, so no two threads
//   write one value and no floating-point atomic is used. A connection joins two cells, so a thread for each
//   connection would write both ends and race: that form is never launched. Every total goes through the blocks and
//   the tree: one partial for each cell block (ComputeBlockPartial), then base's ComputeTreeSum through
//   ComputeTotalOfBlocks; a blob's total is one partial for each run of the blob's equations in one cell block and a
//   tree over them (the launches of pressure/pressure_equations_gpu.h), the CPU's sums to the bit. A failing item
//   offers its failure key to the status record of the state with an integer atomic minimum; the CPU half reads the
//   record after each stage and, when a key is there, launches the same function again with that key in
//   SolveGpuCall::write_key, in which only the item whose key it is copies its failure to the state. The first failure
//   is the smallest key: pass kPassSolveFacePieces (the connection's face place), then kPassSolveCells (the cell
//   place), then kPassCheckCells, then kPassBlobMeans, the CPU half's order. This header is used only when GPU code is
//   compiled in, so the CPU file names it only under `#if defined(FLUIDITY_HAS_GPU)`. It uses the C++20 subset and
//   includes no CPU-only header.
//
// Same bits: the CPU half and the GPU half run one function for each item, and every sum adds in the order the steps
//   fix, so every value is the same bits on both processors unless it is NaN, and the GPU functions are compiled
//   without fused multiply-add.
//
// Scratch: a check (CheckFlowImbalance) overwrites solve vectors 2 to 6 and block_partials, and the means of the
//   sealed blobs (ApplyZeroMeanToSealedBlobs, ApplyPressureOffset) overwrite one of the solve vectors 2 to 5, solve
//   vector 6, block_partials, group_totals and the grouping arrays; a solver restarts from the pressure p (solve vector
//   0) after any of them and never holds a search direction in vectors 2 to 6 across one.
//
// Stack: ptxas (-Xptxas=-v, release build, the build log of the CUDA container, CUDA 13.4.1) gave the GPU functions of
//   pressure/solve_pieces_gpu.cu these stack frames, in bytes for each thread, the same on sm_86, sm_89 and sm_120:
//   WriteFlowImbalances, WriteVolumeErrors, WriteOwnWeights and WriteRightSideSquares 200, the face pieces of one cell
//   and the records of a piece; every other function 0. No function spills. kSolveStackBytes is the largest, 200 bytes
//   per thread, under the driver's default stack of 1,024 bytes, so no launch raises the stack limit and a call
//   reserves no GPU memory beyond its state.
//
// Owns:    SolveGpuState, kSolveGpuStateBytes, SolveGpuCall, ResetSolveStateOnGpu, ResetSolveStatusOnGpu,
//          FillDoublesOnGpu, FillBytesOnGpu, ApplyFaceInertiaOnGpu, ApplyPushOnGpu, ApplyPressureOnGpu,
//          ApplyFlowImbalanceOnGpu, ApplyVolumeErrorOnGpu, ApplyOwnWeightOnGpu, WriteStartPressureOnGpu,
//          WriteWasSolvedOnGpu, ApplyErrorTermsOnGpu, WriteBlockPartialsOnGpu, WriteBlockLargestOnGpu,
//          ApplyWorstCellOnGpu, ApplyRightSideSquaresOnGpu, ApplyWeightedValuesOnGpu, ApplyMeansOfBlobsOnGpu,
//          ApplyMeanRemovalOnGpu, ApplyOffsetsOfBlobsOnGpu, ApplyOffsetOnGpu, WriteBlobOffsetsOnGpu, kSolveStackBytes,
//          ReadSolveStackOnGpu
// Uses:    RunOnCallStatus (base/run_on_call.h), EquationArrays (pressure/pressure_equations_steps.h), GivenTerms,
//          ErrorTermArrays (pressure/solve_pieces_steps.h), PressureBlob (pressure/pressure_equation_types.h),
//          PressureStatusRecord (pressure/pressure_status_record.h), PressureFailure (pressure/pressure_error.h)
// Used by: pressure/solve_pieces_cpu.cc, the GPU test of the pieces, and pressure/solve_pieces_gpu.cu, which defines
//          them
// Read:    docs/method-paper/fluidity-method.typ <sec-pressure-solve>

#pragma once

#include <cstdint>

#include "fluidity/base/run_on_call.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations_steps.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_status_record.h"
#include "fluidity/pressure/solve_pieces_steps.h"

namespace fluidity::pressure {

// What a call keeps on the GPU: the status record (the smallest failure key offered; its count is not used), the
// failure that the launch with write_key set writes, the flag of the stop rule and the lowest cell place of the worst
// rate. The failure starts as kInternalFault (ResetSolveStateOnGpu), so a key that no thread holds, which no input
// gives, reports a fault.
struct SolveGpuState {
  PressureStatusRecord status;
  PressureFailure failure;
  std::uint32_t is_any_above_limit = 0;  // 1 once a cell is above its limit (ApplyErrorTermsOnGpu).
  std::uint32_t worst_cell_place = 0xFFFFFFFFU;  // The lowest cell place among the cells that hold the largest rate.
};

// Bytes. The state of a call: the 16-byte status record, the 32-byte failure and two 4-byte words. Checked below.
inline constexpr std::uint64_t kSolveGpuStateBytes = 56;
static_assert(sizeof(SolveGpuState) == kSolveGpuStateBytes, "the header states the state's size");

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
  ValueSource value_source = ValueSource::kGivenValues;  // Which value the weighted values read.
  const double* pressure = nullptr;  // Pa, by cell place, read.
  const double* velocity = nullptr;  // m/s along +axis, by face place, read.
  const double* connection_scale = nullptr;  // No unit, by face place, read; null for 1.
  const double* values = nullptr;  // By cell place or by blob, read (rates, values, means or shifts: see the launch).
  const double* blob_values = nullptr;  // By blob, read.
  double* face_output = nullptr;  // By face place, written (a push, a face inertia) or replaced (a velocity).
  double* cell_output = nullptr;  // By cell place, written or replaced.
  double* equation_output = nullptr;  // By equation index, written.
  double* blob_output = nullptr;  // By blob, written or replaced.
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

// One thread for each connection writes call.face_output[face place] = the push (ApplyPushAt) of call.pressure with
// call.given_terms.
RunOnCallStatus ApplyPushOnGpu(const SolveGpuCall& call, SolveGpuState* state);

// One thread for each connection replaces call.face_output[face place], a velocity, by its velocity after call.pressure
// (ApplyPressureAt).
RunOnCallStatus ApplyPressureOnGpu(const SolveGpuCall& call, SolveGpuState* state);

// One thread for each equation (arrays.equation_count) writes call.cell_output[cell place] = the flow imbalance of
// call.velocity (ApplyFlowImbalanceAt, a gather over the cell's connections), and offers the key of a failing
// connection (pass kPassSolveFacePieces) or cell (kPassSolveCells).
RunOnCallStatus ApplyFlowImbalanceOnGpu(const SolveGpuCall& call, SolveGpuState* state);

// One thread for each equation writes call.cell_output[cell place] = the volume error (ApplyVolumeErrorAt) of
// call.pressure and call.velocity with call.given_terms.
RunOnCallStatus ApplyVolumeErrorOnGpu(const SolveGpuCall& call, SolveGpuState* state);

// One thread for each equation writes call.cell_output[cell place] = the own weight (ApplyOwnWeightAt) with
// call.connection_scale.
RunOnCallStatus ApplyOwnWeightOnGpu(const SolveGpuCall& call, SolveGpuState* state);

// One thread for each equation writes call.cell_output[cell place] = its carried pressure (ApplyStartPressureAt).
RunOnCallStatus WriteStartPressureOnGpu(const SolveGpuCall& call);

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

// One thread for each equation writes call.equation_output[equation] = filled_volume x value (ApplyWeightedValueAt),
// the value being the carried pressure (call.value_source) or call.values at the cell place; the failure is
// the value of a kSealed blob that is not finite, pass kPassSolveCells.
RunOnCallStatus ApplyWeightedValuesOnGpu(const SolveGpuCall& call, SolveGpuState* state);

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
inline constexpr std::uint64_t kSolveStackBytes = 200;

// Raises *largest_bytes to the most local memory per thread that any GPU function of this half keeps, as the compiler
// sized it (cudaFuncGetAttributes, localSizeBytes), among all its GPU functions. Requires: largest_bytes is not null.
// Fails: kCallFailed  a query failed; every read runs before any error is checked, so *largest_bytes is then raised by
// every read that succeeded
RunOnCallStatus ReadSolveStackOnGpu(std::uint64_t* largest_bytes);

}  // namespace fluidity::pressure
