// The GPU half of BuildPressureEquations, ApplyAddedVolumeRate and ComputeBlobOfCell, private to pressure/: the
// declarations of what pressure/pressure_equations_gpu.cu defines.
//
// Purpose: let pressure/pressure_equations_cpu.cc run the three operations on the GPU without including a CUDA header.
//
// The connection pass reads, for a liquid-to-air connection, the curvature and the flag has_surface_curvature of the
// air cell and the two cells' distances, through the shared connection step (ComputeConnectionAt), and weighs the two
// curvatures at the crossing as the CPU form does, so the reference pressure of each such connection is the CPU's to
// the bit. The GPU test compares the connections on a drop and on two drops a cell width apart.
//
// Idea: the CPU half has checked the call, copied what lives on the CPU (the pocket pressures, G of each free solid,
//   the joins of the free solids) to GPU arrays, and chosen the order of the launches. The material boundaries are GPU
//   memory already (they are what FindMaterialBoundaries returns); a launch checks their order and range, and they are
//   copied on the GPU unless they are the buffers' own. The
//   functions here are those launches, thin loops over the per-item steps of pressure/pressure_equations_steps.h, one
//   thread for each cell block, cell place, face place, connection, equation, join, blob or run. The equation index of
//   a cell is an exclusive prefix sum over the equation counts of the cell blocks (the CPU half makes it with base's
//   ComputeExclusivePrefixSum), then the cells of a block are numbered in ascending cell place. The connections are
//   placed the same way: a flag for each face place, the flags counted for each block, their prefix sum, and each
//   flagged piece writes its connection at the prefix plus the flags before it in its block. So both lists are the
//   CPU's lists, byte for byte, whatever the order of the threads. The face pieces add to a cell's balance in one
//   thread for each equation (ascending face place, the CPU's order), and the right-hand side likewise, so no two
//   threads write one value and no floating-point atomic is used. The blobs are labelled by propagation: each
//   connection between two equations, and each pair of cells that push one free solid, lowers the labels of its two
//   ends with an atomic minimum, then every equation jumps to the label its label names; a device flag says a label
//   fell, and the CPU half repeats the pass until one leaves it at 0. The labels at the end are the smallest equation
//   of each blob whatever the schedule (pressure/label_propagation.h). The blob of an equation is the count of roots
//   below its label (an exclusive prefix sum of the root flags). The class of a blob is the smallest rank offered by an
//   integer atomic minimum. A blob's totals are one partial for each run of equations of one blob in one cell block, in
//   ascending order (the equations listed by blob with BuildGroupsByDestination, run starts marked, their prefix sum),
//   and a math::TreeSum over the partials of the blob, the CPU's sums to the bit. A failing item offers its failure key
//   to the status record of the state with an integer atomic minimum; a launch over one thread then writes the failure
//   of the item named by the smallest key. The CPU half runs one stage at a time and reads the status after each, so
//   the failure reported is the CPU half's first. This header is used only when GPU code is compiled in, so the CPU
//   file names it only under
//   `#if defined(FLUIDITY_HAS_GPU)`. It uses the C++20 subset and includes no CPU-only header.
//
// Same bits: the CPU half and the GPU half run one function for each item, and every sum adds in the order the steps
//   fix, so every value is the same bits on both processors unless it is NaN, and the GPU functions are compiled
//   without fused multiply-add.
//
// Stack: ptxas (-Xptxas=-v, release build, the build log of the CUDA container, CUDA 13.4.1) gave the GPU functions of
//   pressure/pressure_equations_gpu.cu these stack frames, in bytes for each thread, the same on sm_86, sm_89 and
//   sm_120: WriteFailure 624, the failure writer, which rebuilds the sealed gas blob's sums of one blob as well as the
//   other items; WriteBlobTotals and WriteSealedGasBlobs 512, the 64 pending sums of math::TreeSum at 8 bytes each;
//   WriteRightHandSides, AddBalances, AddMaterialFaceBalances, WriteConnections and ChooseConnections 200, the face
//   pieces of one cell and the records of a piece; every other function 0. No function spills. kEquationStackBytes is
//   the largest, 624 bytes per thread, under the driver's default stack of 1,024 bytes, so no launch raises the stack
//   limit and the call reserves no GPU memory beyond its buffers and its state. The excerpt of the log is kept in
//   task-59-ptxas.txt of the task's folder.
//
// Owns:    EquationGpuState, kEquationGpuStateBytes, EquationGpuWork, EquationFailureStage, ResetEquationStateOnGpu,
//          CheckMaterialBoundariesOnGpu, CopyMaterialBoundariesOnGpu, ComputeEquationIndexesOnGpu,
//          ComputeEquationBlockCountsOnGpu, ApplyEquationPassOnGpu,
//          ApplyConnectionChoiceOnGpu, ComputeConnectionBlockCountsOnGpu, ApplyConnectionEntriesOnGpu,
//          ApplyBalancesOnGpu, ApplyBalanceSumsOnGpu, ApplyStartLabelsOnGpu, ApplyBlobLabelPassOnGpu,
//          WriteRootFlagsOnGpu, ApplyBlobNumbersOnGpu, ApplyBlobClassesOnGpu, WriteBlobDestinationsOnGpu,
//          WriteFilledVolumeValuesOnGpu, ApplyBlobTotalsOnGpu, WriteBlobFilledVolumesOnGpu, ApplyRightHandSidesOnGpu,
//          ApplyBlobRatesOnGpu, CheckAddedRatesOnGpu, WriteAddedRatesOnGpu, ApplyBlobOfCellOnGpu,
//          MaterialFaceOutputs, CheckSealedGasBlobListOnGpu, ApplyMaterialFacesOnGpu, ApplyMaterialFaceBalancesOnGpu,
//          WriteBlobConnectionDestinationsOnGpu, WriteSealedGasHubsOnGpu, ApplySealedGasBlobsOnGpu,
//          WriteEquationFailureOnGpu, kEquationStackBytes, ReadEquationStackOnGpu
// Uses:    RunOnCallStatus (base/run_on_call.h), EquationCall, MismatchCheck (pressure/pressure_equations_steps.h),
//          CellEquation, CellConnection, PressureBlob (pressure/pressure_equation_types.h), PressureStatusRecord
//          (pressure/pressure_status_record.h), PressureFailure (pressure/pressure_error.h)
// Used by: pressure/pressure_equations_cpu.cc, the GPU test of the build, and pressure/pressure_equations_gpu.cu, which
//          defines them
// Read:    docs/method-paper/fluidity-method.typ <sec-pressure>

#pragma once

#include <cstdint>

#include "fluidity/base/run_on_call.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations_steps.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_status_record.h"

namespace fluidity::pressure {

// What a call keeps on the GPU: the status record (the smallest failure key offered; its count is not used), the
// failure that the failure launch writes, and the device flag of a label pass. The failure starts as kInternalFault
// (ResetEquationStateOnGpu), so a key that no thread holds, which no input gives, reports a fault.
struct EquationGpuState {
  PressureStatusRecord status;
  PressureFailure failure;
  std::uint32_t is_label_lowered = 0;  // The device flag: 1 once a thread lowered a label in the pass.
  std::uint32_t reserved = 0;  // Keeps the size a multiple of 8.
};

// Bytes. The state of a call: the 16-byte status record, the 32-byte failure and two 4-byte words. Checked below.
inline constexpr std::uint64_t kEquationGpuStateBytes = 56;
static_assert(sizeof(EquationGpuState) == kEquationGpuStateBytes, "the header states the state's size");

// The arrays the material pass writes, one entry for each blocking-material face of the call, all GPU memory: the
// coefficients (dt A / m and dt A^2 / m), the equation of the low and the high end (kNoEquation for an end that is no
// equation cell) and the flow each end adds to its flow imbalance before the pressure (m3/s: minus the face's flow at
// the low end, plus it at the high end). PressureArrays::blocking_material_face_coefficients,
// blocking_material_list_end_equations and blocking_material_list_end_flows.
struct MaterialFaceOutputs {
  ConnectionCoefficients* coefficients = nullptr;
  std::uint32_t* end_low = nullptr;
  std::uint32_t* end_high = nullptr;
  double* flow_low = nullptr;
  double* flow_high = nullptr;
};

// The arrays the launches read and write, all GPU memory. A launch reads the members it needs; the CPU half fills each
// one from the buffers before the stage that uses it. The members that reuse a buffer of another purpose, named below
// as PressureArrays (pressure/pressure_buffers_access.h) names them, are read only while that purpose is idle: no
// stage reads two uses of one buffer at once.
struct EquationGpuWork {
  CellEquation* cell_equations = nullptr;  // equation_count entries. PressureArrays::cell_equations.
  CellConnection* connections = nullptr;  // connection_count entries. PressureArrays::connections.
  std::uint32_t* equation_of_cell = nullptr;  // One per cell place. PressureArrays::equation_of_cell.
  std::uint32_t* first_equation_of_block = nullptr;  // One per cell block. PressureArrays::first_equation_of_block.
  // The counts of the cell blocks, then (after base's exclusive prefix sum, in place) the index of the first equation
  // or connection of each block, and the total in the entry after the last block: cell blocks + 1 entries. It is
  // PressureArrays::first_partial_of_group, which the blob totals fill (as first_of_group) only after the connections
  // are written.
  std::uint32_t* block_sums = nullptr;
  std::uint32_t* connection_flags =
      nullptr;  // One per face place: 1 for a connection. PressureArrays::connection_flags.
  std::uint32_t* labels = nullptr;  // One per equation; later the rank of each blob. PressureArrays::blob_labels.
  // equation_count + 1: the root flags, then the run flags, as prefix sums. PressureArrays::connection_offsets.
  std::uint32_t* run_index = nullptr;
  // One per equation: its blob, the destination of the grouping. PressureArrays::equation_blob_destinations.
  std::uint32_t* blob_destinations = nullptr;
  // One per equation: the equations listed by blob. PressureArrays::equation_blob_order.
  std::uint32_t* blob_order = nullptr;
  // blob_count + 1: the first position of each blob in blob_order. PressureArrays::first_partial_of_group, the same
  // buffer as block_sums.
  std::uint32_t* first_of_group = nullptr;
  // join_count entries: ToJoinPair of two cells pushing one free solid. PressureArrays::connection_pairs, which holds 2
  // x max_face_pieces: a call with more joins is kBadInput.
  const std::uint64_t* join_pairs = nullptr;
  std::uint32_t join_count = 0;
  PressureBlob* blobs = nullptr;  // blob_count entries. PressureArrays::blobs.
  double* values = nullptr;  // One per equation: the values summed by blob. PressureArrays::solve_vectors[0].
  double* run_partials = nullptr;  // One per run. PressureArrays::block_partials.
  // One per blob. PressureArrays::group_totals, which holds one value for each cell place. Before the blobs are summed,
  // its first entries hold the pressures of the air pockets (EquationCall::pocket_pressure_above_atmosphere).
  double* totals = nullptr;
  std::uint32_t* blob_of_cell = nullptr;  // One per cell place: the output of ComputeBlobOfCell.
  // The record of the build so far: the CPU half sets its members as the stages that write them end (the connections
  // and their count after the connection pass, the faces' arrays after the material pass, the blob lists after the
  // grouping by blob, the blobs' divisors and right sides before the sealed gas pass). The launches that gather the
  // faces of a cell or the connections of a blob read them here. Null members and zero counts: no faces, no blobs.
  EquationArrays record{};
  MaterialFaceOutputs material_face_outputs{};  // Writable views of the arrays the material pass fills.
  // One per sealed gas blob: the hub of the blob in the label passes (ComputeHubOfSealedGasBlobAt).
  // PressureArrays::equation_blob_destinations, which the grouping of the equations by blob overwrites later.
  std::uint32_t* sealed_gas_hubs = nullptr;
  // One per face place when the call has sealed gas blobs, else null: the blob of the connection at each face place,
  // kNoBlob for every other place. PressureArrays::blob_of_connection, written by the connection choice.
  std::uint32_t* blob_of_connection = nullptr;
  double* sealed_gas_divisors = nullptr;  // One per blob: D. PressureArrays::sealed_gas_divisors.
  double* sealed_gas_right_sides = nullptr;  // One per blob: r. PressureArrays::sealed_gas_right_sides.
};

// Which launch group a failure belongs to: the check of the list of material boundaries (kPassBoundaryList), the
// passes of the build (kPassEquations to kPassBalanceSums, told apart by the key's pass number), the passes
// kPassBlobRightHandSides and kPassBlobs, and the passes of the two other calls.
enum class EquationFailureStage : std::uint8_t {
  kMaterialBoundaries,
  kBuildPasses,
  kBlobCells,
  kBlobs,
  kAddedRates,
  kBlobOfCells,
  kSealedGasBlobList,
  kSealedGasBlobs,
};

// Sets *state (GPU memory) to no failure, the fault failure and the flag 0. One thread. The status of the launch.
RunOnCallStatus ResetEquationStateOnGpu(EquationGpuState* state);

// The check of the list of material boundaries, in GPU memory: one thread for each entry of call.material_boundaries
// (call.material_boundary_count entries) offers the key of a failing entry (ApplyBoundaryListCheckAt) to
// state->status. The face places of the grid are those of call.cell_place_count. Nothing is written but the status.
RunOnCallStatus CheckMaterialBoundariesOnGpu(const EquationCall& call, EquationGpuState* state);

// Copies `count` entries of the list `from` to `to`, both GPU memory, one thread for each entry. Requires: the two
// ranges do not overlap.
RunOnCallStatus CopyMaterialBoundariesOnGpu(const MaterialBoundary* from, MaterialBoundary* to, std::uint32_t count);

// ComputeEquationIndexes for a GPU geometry: writes to equation_of_cell (GPU memory, one entry for each of the
// `block_count` x 64 cell places) the index of each equation cell and kNoEquation for the others, and gives the number
// of equations in *equation_count. Three launches that use no memory but equation_of_cell: the count of each block at
// its first cell place (WriteEquationCountOfBlockAt), one thread for the prefix sum of the counts and the total at
// cell place 1 (ApplyEquationCountsToOffsets), the total read back to the CPU, then one thread for each block
// numbers its cells (ApplyEquationIndexesOfBlockAt). Requires: `cells` holds the cell places of the blocks and
// equation_of_cell does not alias it; equation_count is not null. Fails: kCallFailed  a launch or the read failed;
// then equation_of_cell and *equation_count are unspecified.
RunOnCallStatus ComputeEquationIndexesOnGpu(
    const CellGeometry* cells,
    std::uint32_t* equation_of_cell,
    std::uint32_t block_count,
    std::uint32_t* equation_count
);

// Step: one thread for each of `block_count` cell blocks writes work.block_sums[block] = the number of its cells that
// hold liquid or gas (ComputeEquationCountOfBlockAt).
RunOnCallStatus
ComputeEquationBlockCountsOnGpu(const EquationCall& call, const EquationGpuWork& work, std::uint32_t block_count);

// The equation pass: one thread for each cell place writes its equation and equation_of_cell (ApplyEquationAt) and
// offers the key of a failing cell to state->status. Requires: work.block_sums holds the prefix sums of the counts.
RunOnCallStatus ApplyEquationPassOnGpu(const EquationCall& call, const EquationGpuWork& work, EquationGpuState* state);

// The choice of the connection pass: one thread for each face place writes work.connection_flags (and
// work.blob_of_connection when it is not null) and offers the key of a failing piece. Requires: call.equation_count is
// set and call.equation_of_cell holds the equation pass's result.
RunOnCallStatus
ApplyConnectionChoiceOnGpu(const EquationCall& call, const EquationGpuWork& work, EquationGpuState* state);

// One thread for each of `block_count` cell blocks writes work.block_sums[block] = its number of connections.
RunOnCallStatus ComputeConnectionBlockCountsOnGpu(const EquationGpuWork& work, std::uint32_t block_count);

// One thread for each of `block_count` chunks of 240 connections writes work.block_sums[chunk] = the number of its
// connections with a surface tension term (ComputeSurfaceTensionTermCountOfChunkAt); a chunk past the last connection
// writes 0. Requires: work.connections holds the `connection_count` connections (the entries are written).
RunOnCallStatus ComputeSurfaceTensionTermCountsOnGpu(
    const EquationCall& call,
    const EquationGpuWork& work,
    std::uint32_t connection_count,
    std::uint32_t block_count
);

// The entries of the connection pass: one thread for each face place with a flag writes its connection at its place in
// the list, and offers kInternalFaultFailureKey to state->status for a flag that is no connection (which the choice and
// this step, computing one function, never give). Requires: work.block_sums holds the prefix sums of the block counts.
RunOnCallStatus
ApplyConnectionEntriesOnGpu(const EquationCall& call, const EquationGpuWork& work, EquationGpuState* state);

// The balance pass: one thread for each equation sums the flow imbalance and own weight of its cell
// (ApplyPiecesToBalanceOfEquation) and offers the key of a failing piece (ComputeBalanceFailureKey).
RunOnCallStatus ApplyBalancesOnGpu(
    const EquationCall& call,
    const EquationGpuWork& work,
    std::uint32_t connection_count,
    EquationGpuState* state
);

// The check of the sums: one thread for each equation offers the key of its cell when a sum is not finite.
RunOnCallStatus ApplyBalanceSumsOnGpu(const EquationCall& call, const EquationGpuWork& work, EquationGpuState* state);

// Writes the start label of every equation: its own index. One thread for each equation.
RunOnCallStatus ApplyStartLabelsOnGpu(const EquationGpuWork& work, std::uint32_t equation_count);

// One label pass: sets the flag to 0, lowers the labels over every connection between two equations, every join of a
// free solid, every blocking-material face with two solved ends (work.record.material_face_end_low and high) and every
// connection to a sealed gas blob (to the hub of its blob, work.sealed_gas_hubs) with an atomic minimum, then every
// equation jumps. Any thread that lowers a label sets
// state->is_label_lowered to 1. The launches are in order on the default stream, so the jumps read what the lowering
// wrote.
RunOnCallStatus ApplyBlobLabelPassOnGpu(
    const EquationGpuWork& work,
    std::uint32_t equation_count,
    std::uint32_t connection_count,
    EquationGpuState* state
);

// Writes work.run_index[equation] = 1 for an equation that is the label of its own blob (a root) and 0 for another.
RunOnCallStatus WriteRootFlagsOnGpu(const EquationGpuWork& work, std::uint32_t equation_count);

// After the exclusive prefix sum of the root flags (work.run_index): writes the blob of every equation and a fresh
// PressureBlob at every root (ApplyBlobNumberAt); offers kInternalFaultFailureKey for labels that did not settle.
RunOnCallStatus
ApplyBlobNumbersOnGpu(const EquationGpuWork& work, std::uint32_t equation_count, EquationGpuState* state);

// The classes: every blob's rank starts at the weakest; each connection with an air end offers the strongest rank to
// the blob of its equation (the middle rank when the connection leads to a sealed gas blob, work.blob_of_connection),
// each blocking-material face with one solved end offers the strongest rank to the blob of that end, each equation with
// a squeeze allowance above 0 offers the middle rank, with an integer atomic minimum; then each blob takes the class of
// its rank. Three launches in order. Uses work.labels as the ranks.
RunOnCallStatus ApplyBlobClassesOnGpu(
    const EquationGpuWork& work,
    std::uint32_t equation_count,
    std::uint32_t connection_count,
    std::uint32_t blob_count
);

// Writes work.blob_destinations[equation] = the blob of the equation, the destinations of the grouping by blob.
RunOnCallStatus WriteBlobDestinationsOnGpu(const EquationGpuWork& work, std::uint32_t equation_count);

// Writes work.values[equation] = the filled volume of its cell, the values of the blobs' filled volumes.
RunOnCallStatus WriteFilledVolumeValuesOnGpu(const EquationGpuWork& work, std::uint32_t equation_count);

// The totals of the blobs of work.values: after work.blob_order and work.first_of_group list the equations by blob, one
// launch marks the run starts in work.run_index; after their exclusive prefix sum, a launch writes the partial of each
// run to work.run_partials; a last launch writes work.totals[blob], the math::TreeSum of the blob's partials. This is
// the first and the third; the CPU half runs the prefix sum between them: MarkBlobRunsOnGpu, then ApplyBlobTotalsOnGpu.
RunOnCallStatus MarkBlobRunsOnGpu(const EquationGpuWork& work, std::uint32_t equation_count);

// The partials of the runs and the totals of the blobs, after the prefix sum of the run flags. Two launches.
RunOnCallStatus
ApplyBlobTotalsOnGpu(const EquationGpuWork& work, std::uint32_t equation_count, std::uint32_t blob_count);

// Writes blobs[blob].filled_volume = work.totals[blob]. One thread for each blob.
RunOnCallStatus WriteBlobFilledVolumesOnGpu(const EquationGpuWork& work, std::uint32_t blob_count);

// The right-hand sides: one thread for each equation writes work.values[equation] (ApplyRightHandSideAt) and offers the
// key of its cell when the value of a kSealed blob's cell is not finite.
RunOnCallStatus ApplyRightHandSidesOnGpu(
    const EquationCall& call,
    const EquationGpuWork& work,
    std::uint32_t equation_count,
    std::uint32_t connection_count,
    EquationGpuState* state
);

// The rates and the check of every blob from work.totals (ApplyBlobRateAt): one thread for each blob.
RunOnCallStatus ApplyBlobRatesOnGpu(
    const EquationGpuWork& work,
    std::uint32_t blob_count,
    double max_volume_error_rate,
    MismatchCheck mismatch_check,
    EquationGpuState* state
);

// The check of the added volume rates: one thread for each equation offers the key of its cell when its rate (GPU
// memory, one per cell place) is not finite.
RunOnCallStatus CheckAddedRatesOnGpu(
    const EquationGpuWork& work,
    const double* added_volume_rate,
    std::uint32_t equation_count,
    EquationGpuState* state
);

// Copies the added volume rates to the equations: cell_equations[equation].added_volume_rate = the rate of its cell.
RunOnCallStatus
WriteAddedRatesOnGpu(const EquationGpuWork& work, const double* added_volume_rate, std::uint32_t equation_count);

// ComputeBlobOfCell: one thread for each cell place writes work.blob_of_cell (ApplyBlobOfCellAt) and offers the key of
// a cell whose blob is past the list.
RunOnCallStatus ApplyBlobOfCellOnGpu(
    const EquationGpuWork& work,
    std::uint32_t cell_place_count,
    std::uint32_t equation_count,
    std::uint32_t blob_count,
    EquationGpuState* state
);

// The check of the list of sealed gas blobs, in GPU memory (the list itself is CPU memory, checked by the CPU half; it
// is copied to work.record.sealed_gas_blobs before this runs): one thread for each cell place offers the key of a cell
// whose blob index is past the list (ApplySealedGasBlobCellCheckAt), then one thread for each blob offers the key of
// a blob whose first cell is no cell of it (ApplySealedGasBlobFirstCellCheckAt). Two launches, in the CPU's order.
// Requires: call.sealed_gas_blob_of_cell is GPU memory, one entry for each of call.cell_place_count cell places.
RunOnCallStatus CheckSealedGasBlobListOnGpu(
    const EquationCall& call,
    const EquationGpuWork& work,
    std::uint32_t blob_count,
    EquationGpuState* state
);

// The material pass: one thread for each of `face_count` blocking-material faces writes its coefficients, its two
// equations and its two flows to work.material_face_outputs (ApplyMaterialFaceAt) and offers the key of a face that
// ComputeMaterialFaceAt rejects. Requires: call.blocking_material_faces is the GPU copy of the list,
// call.equation_of_cell and call.equation_count are set.
RunOnCallStatus ApplyMaterialFacesOnGpu(
    const EquationCall& call,
    const EquationGpuWork& work,
    std::uint32_t face_count,
    EquationGpuState* state
);

// One thread for each equation adds the blocking-material faces of its cell to its flow imbalance and own weight
// (ApplyMaterialFacesToBalanceOfEquation), after the balance pass. Requires: work.record holds the faces and the grid's
// tables, the faces' flows are written.
RunOnCallStatus ApplyMaterialFaceBalancesOnGpu(const EquationGpuWork& work, std::uint32_t equation_count);

// destinations[connection] = the sealed gas blob of connection `connection` or `blob_count` for a connection that leads
// to none (ComputeBlobDestinationOfConnectionAt), for each of `connection_count` connections: the destinations of the
// grouping of the connections by blob. Requires: work.record.connections and blob_of_connection are set.
RunOnCallStatus WriteBlobConnectionDestinationsOnGpu(
    const EquationGpuWork& work,
    std::uint32_t connection_count,
    std::uint32_t blob_count,
    std::uint32_t* destinations
);

// work.sealed_gas_hubs[blob] = the hub of each of `blob_count` blobs (ComputeHubOfSealedGasBlobAt). Requires:
// work.record holds the lists of the connections by blob.
RunOnCallStatus WriteSealedGasHubsOnGpu(const EquationGpuWork& work, std::uint32_t blob_count);

// The pass of the sealed gas blobs: one thread for each blob writes its divisor D and right side r to
// work.sealed_gas_divisors and work.sealed_gas_right_sides (ApplySealedGasBlobAt) and offers the key of a blob whose
// sums are not finite. Requires: work.record holds the blobs, the connections and the lists of them by blob.
RunOnCallStatus ApplySealedGasBlobsOnGpu(
    const EquationCall& call,
    const EquationGpuWork& work,
    std::uint32_t blob_count,
    EquationGpuState* state
);

// Lets the item whose key is `failure_key` write its failure to state->failure: one thread decodes the pass and the
// item from the key (item = place, 1 detail) and rebuilds that item's failure, for the launch group `stage`. Requires:
// failure_key is the smallest key offered, below kInternalFaultFailureKey, of a stage of this call;
// `max_volume_error_rate` and `mismatch_check` are those of the blob rates.
RunOnCallStatus WriteEquationFailureOnGpu(
    EquationFailureStage stage,
    const EquationCall& call,
    const EquationGpuWork& work,
    std::uint32_t equation_count,
    const double* added_volume_rate,
    double max_volume_error_rate,
    MismatchCheck mismatch_check,
    std::uint64_t failure_key,
    EquationGpuState* state
);

// The local bytes per thread that the stack paragraph of this file's header states, and that the GPU test pins: the
// largest local memory any GPU function of this half may keep. Bytes.
inline constexpr std::uint64_t kEquationStackBytes = 624;

// Raises *largest_bytes to the most local memory per thread that any GPU function of this half keeps, as the compiler
// sized it (cudaFuncGetAttributes, localSizeBytes), among all its GPU functions. Requires: largest_bytes is not null.
// Fails: kCallFailed  a query failed; every read runs before any error is checked, so *largest_bytes is then raised by
// every read that succeeded
RunOnCallStatus ReadEquationStackOnGpu(std::uint64_t* largest_bytes);

}  // namespace fluidity::pressure
