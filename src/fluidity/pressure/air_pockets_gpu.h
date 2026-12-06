// The GPU half of FindAirPockets, private to pressure/: the declarations of what pressure/air_pockets_gpu.cu defines.
//
// Purpose: let pressure/air_pockets_cpu.cc run FindAirPockets on the GPU without including a CUDA header.
//
// Idea: the CPU half has checked the call and chosen the order of the launches. The functions here are those launches,
//   thin loops over the per-item steps of pressure/air_pockets_steps.h, one thread for each cell place, face place,
//   pocket, position of a sorted list or entry. A label pass is two launches (the face pieces lower the labels of the
//   air cells they join, then the cells jump) and a device flag, a field of the call's state, that any thread sets to
//   1 when it lowered a label; the CPU half reads the flag after each pass and stops on the first pass that left it at
//   0. The pair launch stores a label with an atomic minimum, so a label only falls, even inside one launch, and a
//   thread that reads a label another thread has just lowered costs one more pass and never a wrong label: after pass k
//   every label is at most the smallest start label within k joined pairs, so a grid of n cell places settles in n
//   passes and the pass that sees no change is the next. The labels at the end are the smallest cell place of each
//   pocket whatever the schedule.
//   The stable orders and the prefix sums between the launches belong to base (BuildStableOrder,
//   ComputeExclusivePrefixSum); the CPU half calls them on the GPU arrays. Each thread writes only the entries of its
//   own item, except the class rank and the smallest size level of a pocket, which many threads raise or lower with an
//   integer atomic maximum and minimum, so no value depends on the order of the threads and no floating-point atomic is
//   used. A failing item offers its failure key to the status record of the state with an integer atomic minimum, so
//   the failure reported is the CPU half's first. A launch over one thread then writes the failure of the item named by
//   the smallest key. The last launch, one thread, runs the two sequential steps (the history of the gas and the
//   pressures) on the pocket_fields of the pockets. The state is one GPU buffer that the CPU half builds for the call.
//   This header is used only when GPU code is compiled in, so the CPU file names it only under
//   `#if defined(FLUIDITY_HAS_GPU)`. It uses the C++20 subset and includes no CPU-only header.
//
// Same bits: the CPU half and the GPU half run one function for each item, and the volumes add in the order the steps
//   fix, so every value is the same bits on both processors unless it is NaN, and the GPU functions are compiled
//   without fused multiply-add.
//
// Stack: ptxas (-Xptxas=-v, release build, the build log of the CUDA container, CUDA 13.4.1) gave the GPU functions of
//   pressure/air_pockets_gpu.cu these stack frames, in bytes for each thread (sm_86, sm_89 and sm_120 alike):
//   WriteAirVolumes 512, the 64 pending sums of math::TreeSum at 8 bytes each; every other function 0. No function
//   spills. kAirPocketStackBytes is the largest, 512 bytes per thread, under the driver's default stack of 1,024 bytes,
//   so no launch raises the stack limit and the call reserves no GPU memory beyond its buffers and its state.
//
// Owns:    AirPocketGpuState, kAirPocketGpuStateBytes, ResetAirPocketStateOnGpu, ApplyStartLabelsOnGpu,
//          ApplyLabelPassOnGpu, CheckLabelsOnGpu, WritePocketIndexesOnGpu, ApplyClassOffersOnGpu,
//          ApplySizeLevelsOnGpu, WritePocketKeysOnGpu, MarkRunStartsOnGpu, WriteRunPartialsOnGpu,
//          ApplyAirVolumesOnGpu, WriteOverlapKeysOnGpu, MarkOverlapEntryStartsOnGpu, WriteOverlapEntriesOnGpu,
//          ApplyHistoryAndPressuresOnGpu, HistoryUse, WriteAirPocketFailureOnGpu, kAirPocketStackBytes,
//          ReadAirPocketStackOnGpu
// Uses:    RunOnCallStatus (base/run_on_call.h), AirPocketCall, AirPocketWork, AirPocketLaw, GasHistory, StepLimit
//          (pressure/air_pockets_steps.h), PressureStatusRecord (pressure/pressure_status_record.h), PressureFailure
//          (pressure/pressure_error.h)
// Used by: pressure/air_pockets_cpu.cc, the GPU test of FindAirPockets, and pressure/air_pockets_gpu.cu, which defines
//          them
// Read:    docs/method-paper/fluidity-method.typ <sec-air-pockets>

#pragma once

#include <cstdint>

#include "fluidity/base/run_on_call.h"
#include "fluidity/pressure/air_pockets_steps.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_status_record.h"

namespace fluidity::pressure {

// What a call keeps on the GPU: the status record (the smallest failure key offered; its count is not used), the
// failure that the failure launch or the sequential launch writes, the history and step limit of the sequential launch,
// the device flag of a label pass, and whether the sequential launch failed. The failure starts as kInternalFault
// (ResetAirPocketStateOnGpu), so a key that no thread holds, which no input gives, reports a fault.
struct AirPocketGpuState {
  PressureStatusRecord status;
  PressureFailure failure;
  GasHistory history;
  StepLimit step_limit;
  std::uint32_t is_label_lowered = 0;  // The device flag: 1 once a thread lowered a label in the pass.
  std::uint32_t has_sequential_failed = 0;  // 1 when `failure` is the failure of the history or the pressures.
};

// Bytes. The state of a call: the 16-byte status record, the 32-byte failure, the 32-byte history, the 16-byte step
// limit and two 4-byte words. Checked below.
inline constexpr std::uint64_t kAirPocketGpuStateBytes = 104;
static_assert(sizeof(AirPocketGpuState) == kAirPocketGpuStateBytes, "the header states the state's size");

// Sets *state (GPU memory) to no failure, the fault failure, the history and step limit that start a call (the
// history's next_blob_id is 1; the caller sets another one when it has a committed history), and the flags to 0. One
// thread. The status of the launch.
RunOnCallStatus ResetAirPocketStateOnGpu(AirPocketGpuState* state);

// Step 7, start: writes the start label of every cell place below call.cell_place_count to work.labels. One thread for
// each cell place.
RunOnCallStatus ApplyStartLabelsOnGpu(const AirPocketCall& call, const AirPocketWork& work);

// Step 7, one pass: sets state->is_label_lowered to 0, lowers the labels over every face piece that joins two air cells
// (ApplyJoinedLabelsAt), then jumps every air cell (ApplyPointerJumpAt). Any thread that lowers a label sets
// is_label_lowered to 1. A face piece with an error in its opening offers its failure key (ComputeOpeningFailureKey) to
// state->status. The two launches are in order on the default stream, so the jumps read the labels the pairs wrote.
// Requires: work.labels holds the labels of the earlier pass or the start labels.
RunOnCallStatus ApplyLabelPassOnGpu(const AirPocketCall& call, const AirPocketWork& work, AirPocketGpuState* state);

// Step 8, the check: checks the label of every cell place, writes work.prefix_sums[cell] to 1 for a cell that is the
// first of its pocket and 0 for another, and offers the key of a label that is neither to state->status.
RunOnCallStatus CheckLabelsOnGpu(const AirPocketCall& call, const AirPocketWork& work, AirPocketGpuState* state);

// Step 8, the indexes: after the exclusive prefix sum of the flags (work.prefix_sums), one launch over the cell places
// writes the pocket index and a fresh record of every root, and a second writes the index of every other cell.
RunOnCallStatus WritePocketIndexesOnGpu(const AirPocketCall& call, const AirPocketWork& work);

// Step 9: one thread for each face place offers its class rank to the pocket beside an opening out of the grid with an
// atomic maximum on the record's class_rank. A face piece with an error in its opening offers its failure key to
// state->status.
// Requires: the pocket_fields hold the fresh pocket_fields of step 8.
RunOnCallStatus ApplyClassOffersOnGpu(const AirPocketCall& call, const AirPocketWork& work, AirPocketGpuState* state);

// Step 10, the size levels: one thread for each cell place in a pocket lowers the pocket's smallest_size_level with an
// atomic minimum.
RunOnCallStatus ApplySizeLevelsOnGpu(const AirPocketCall& call, const AirPocketWork& work);

// Step 10, the keys: writes the pocket of each cell place to work.keys as a 64-bit key, for the stable order of the
// cells by pocket (kNoAirLabel, the largest key, for a cell in no pocket).
RunOnCallStatus WritePocketKeysOnGpu(const AirPocketCall& call, const AirPocketWork& work);

// Step 10, the run flags: after the stable order has written work.order, one thread for each position writes 1 to
// work.prefix_sums[position] when the position starts a run (ComputeIsRunStartAt) and 0 otherwise.
RunOnCallStatus MarkRunStartsOnGpu(const AirPocketCall& call, const AirPocketWork& work);

// Step 10, the partials: after the exclusive prefix sum of the run flags, one thread for each run start writes the
// partial of its run to work.run_partials at its index.
RunOnCallStatus WriteRunPartialsOnGpu(const AirPocketCall& call, const AirPocketWork& work);

// Step 10, the volumes: one thread for each of the first pocket_count pockets writes its air volume and is_resolved
// (ApplyAirVolumeOfPocketAt) and offers the key of a volume that is not finite to state->status.
RunOnCallStatus ApplyAirVolumesOnGpu(
    const AirPocketCall& call,
    const AirPocketWork& work,
    std::uint32_t pocket_count,
    double min_radius_in_cells,
    AirPocketGpuState* state
);

// Step 11, the keys: writes the overlap key of every cell place to work.keys (ApplyOverlapKeyAt) and offers the key of
// a cell whose old pocket is not below work.old_pocket_count to state->status. Requires: work.old_pocket_of_cell is not
// null.
RunOnCallStatus WriteOverlapKeysOnGpu(const AirPocketCall& call, const AirPocketWork& work, AirPocketGpuState* state);

// Step 11, the entry flags: after the stable order of the cells by overlap key, writes 1 to work.prefix_sums[position]
// for a position that starts an entry (ComputeIsOverlapEntryStartAt) and 0 otherwise.
RunOnCallStatus MarkOverlapEntryStartsOnGpu(const AirPocketCall& call, const AirPocketWork& work);

// Step 11, the entries: after the exclusive prefix sum of the entry flags, one thread for each entry start writes the
// key and the volume of its entry (ApplyOverlapEntryAt) to work.entry_keys and work.entry_volumes at its index.
RunOnCallStatus WriteOverlapEntriesOnGpu(const AirPocketCall& call, const AirPocketWork& work);

// Whether the sequential launch shares out the gas of a committed history.
enum class HistoryUse : std::uint8_t {
  kWithHistory,
  kWithoutHistory,
};

// Steps 11 and 12, the sequential launch, one thread: shares the gas of work.old_pocket_fields out (ApplyGasHistory,
// when history_use is kWithHistory), sets the pressures (ApplyPressures) and checks the step limit
// (FindStepTooLongFailure) on the first pocket_count pocket_fields. Writes the history and step limit to the state,
// and, on a failure, the failure and has_sequential_failed 1. `next_blob_id` is the committed history's counter.
// Requires: the pocket_fields hold the class, volume and resolved flag of step 10; the entries are in ascending key.
RunOnCallStatus ApplyHistoryAndPressuresOnGpu(
    const AirPocketWork& work,
    const AirPocketLaw& law,
    HistoryUse history_use,
    std::uint32_t pocket_count,
    std::uint32_t entry_count,
    std::uint64_t next_blob_id,
    AirPocketGpuState* state
);

// Lets the item whose key is `failure_key` write its failure to state->failure: one thread decodes the pass and the
// item from the key (item = place, 1 detail) and rebuilds that item's failure. Requires: failure_key is the smallest
// key offered, below kInternalFaultFailureKey, of a pass of this call.
RunOnCallStatus WriteAirPocketFailureOnGpu(
    const AirPocketCall& call,
    const AirPocketWork& work,
    std::uint64_t failure_key,
    AirPocketGpuState* state
);

// The local bytes per thread that the stack paragraph of this file's header states, and that the GPU test pins: the
// largest local memory any GPU function of this half may keep. Bytes.
inline constexpr std::uint64_t kAirPocketStackBytes = 512;

// Raises *largest_bytes to the most local memory per thread that any GPU function of this half keeps, as the compiler
// sized it (cudaFuncGetAttributes, localSizeBytes), among all its GPU functions. Requires: largest_bytes is not null.
// Fails: kCallFailed  a query failed; every read runs before any error is checked, so *largest_bytes is then raised by
// every read that succeeded
RunOnCallStatus ReadAirPocketStackOnGpu(std::uint64_t* largest_bytes);

}  // namespace fluidity::pressure
