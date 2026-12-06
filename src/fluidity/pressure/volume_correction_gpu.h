// The GPU half of ComputeVolumeCorrectionRate, private to pressure/: the declarations of what
// pressure/volume_correction_gpu.cu defines.
//
// Purpose: let pressure/volume_correction_cpu.cc run ComputeVolumeCorrectionRate on the GPU without including a CUDA
//   header.
//
// Idea: the CPU half has checked the call and chosen the order of the launches. The functions here are those launches,
//   thin loops over the per-item steps of pressure/volume_correction_steps.h, one thread for each cell place, face
//   place or position of a sorted list. A label pass is two launches (the face pieces lower the labels of the cells
//   they join, then the cells jump) and a device flag, a field of the call's state, that any thread sets to 1 when it
//   lowered a label; the CPU half reads the flag after each pass and stops on the first pass that left it at 0. The
//   pair launch stores a label with an atomic minimum, so a label only falls, even inside one launch, and a thread
//   that reads a label another thread has just lowered costs one more pass and never a wrong label: the labels at the
//   end are the smallest cell place of each blob whatever the schedule. The air ends are offered with an integer
//   atomic maximum of 1 on the blob's flag. The stable order of the sealed cells and the prefix sum of the run flags
//   between the launches belong to base (BuildStableOrder, ComputeExclusivePrefixSum); the CPU half calls them on the
//   GPU arrays. The 64 bisections are 64 pairs of launches in order on the default stream: one thread for each position
//   writes the partial of the run that starts there, then one thread for each cell moves the bracket of the blob that
//   starts there, adding the blob's partials in the fixed tree. Each thread writes only the entries of its own item, so
//   no value depends on the order of the threads and no floating-point atomic is used. A failing item offers its
//   failure key to the status record of the state with an integer atomic minimum, so the failure reported is the CPU
//   half's first. A launch over one thread then writes the failure of the item named by the smallest key. The state is
//   one GPU buffer that the CPU half builds for the call. This header is used only when GPU code is compiled in, so the
//   CPU file names it only under `#if defined(FLUIDITY_HAS_GPU)`. It uses the C++20 subset and includes no CPU-only
//   header.
//
// Same bits: the CPU half and the GPU half run one function for each item, and the volumes add in the order the steps
//   fix, so every value is the same bits on both processors unless it is NaN or comes from math::Log, which the GPU
//   evaluates with its own function (base/scalar_math.h); the GPU functions are compiled without fused multiply-add.
//
// Stack: ptxas (-Xptxas=-v, release build, the build log of the CUDA container, CUDA 13.4.1) gave the GPU functions of
//   pressure/volume_correction_gpu.cu these stack frames, in bytes for each thread (sm_86, sm_89 and sm_120 alike):
//   MoveBrackets 512, the 64 pending sums of math::TreeSumOf at 8 bytes each; every other function 0. No function
//   spills. kVolumeCorrectionStackBytes is the largest, 512 bytes per thread, under the driver's default stack of
//   1,024 bytes, so no launch raises the stack limit and the call reserves no GPU memory beyond its buffers and its
//   state.
//
// Owns:    VolumeCorrectionGpuState, kVolumeCorrectionGpuStateBytes, ResetVolumeCorrectionStateOnGpu,
//          ApplyRawRatesOnGpu, WriteStartVolumeLabelsOnGpu, ApplyVolumeLabelPassOnGpu, ApplyAirEndOffersOnGpu,
//          WriteSealedKeysOnGpu, WriteRunFlagsOnGpu, WriteRunExtremesOnGpu, WriteBracketsOnGpu, ApplyBisectionsOnGpu,
//          ApplyContributionsOnGpu, WriteVolumeCorrectionFailureOnGpu, kVolumeCorrectionStackBytes,
//          ReadVolumeCorrectionStackOnGpu
// Uses:    RunOnCallStatus (base/run_on_call.h), VolumeCorrectionCall, VolumeCorrectionWork
//          (pressure/volume_correction_steps.h), PressureStatusRecord (pressure/pressure_status_record.h),
//          PressureFailure (pressure/pressure_error.h)
// Used by: pressure/volume_correction_cpu.cc, the GPU test of ComputeVolumeCorrectionRate, and
//          pressure/volume_correction_gpu.cu, which defines them
// Read:    docs/method-paper/fluidity-method.typ <sec-pressure>

#pragma once

#include <cstdint>

#include "fluidity/base/run_on_call.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_status_record.h"
#include "fluidity/pressure/volume_correction_steps.h"

namespace fluidity::pressure {

// What a call keeps on the GPU: the status record (the smallest failure key offered; its count is not used), the
// failure that the failure launch writes, and the device flag of a label pass. The failure starts as kInternalFault
// (ResetVolumeCorrectionStateOnGpu), so a key that no thread holds, which no input gives, reports a fault.
struct VolumeCorrectionGpuState {
  PressureStatusRecord status;
  PressureFailure failure;
  std::uint32_t is_label_lowered = 0;  // The device flag: 1 once a thread lowered a label in the pass.
  std::uint32_t unused = 0;  // Pads the record to a multiple of 8 bytes.
};

// Bytes. The state of a call: the 16-byte status record, the 32-byte failure and two 4-byte words. Checked below.
inline constexpr std::uint64_t kVolumeCorrectionGpuStateBytes = 56;
static_assert(sizeof(VolumeCorrectionGpuState) == kVolumeCorrectionGpuStateBytes, "the header states the state's size");

// Sets *state (GPU memory) to no failure, the fault failure and the flag at 0. One thread. The status of the launch.
RunOnCallStatus ResetVolumeCorrectionStateOnGpu(VolumeCorrectionGpuState* state);

// Pass kPassVolumeCells: one thread for each cell place writes the raw rate (ApplyRawRateAt) and offers the key of a
// cell that fails to state->status.
RunOnCallStatus
ApplyRawRatesOnGpu(const VolumeCorrectionCall& call, const VolumeCorrectionWork& work, VolumeCorrectionGpuState* state);

// Label start: writes the start label of every cell place below call.cell_place_count to work.labels. One thread for
// each cell place.
RunOnCallStatus WriteStartVolumeLabelsOnGpu(const VolumeCorrectionCall& call, const VolumeCorrectionWork& work);

// Label pass: sets state->is_label_lowered to 0, lowers the labels over every face piece that joins two cells with
// equations (ApplyJoinedVolumeLabelsAt), then jumps every cell (ApplyVolumePointerJumpAt). Any thread that lowers a
// label sets is_label_lowered to 1. A face piece with an error in its link offers its failure key
// (ComputeVolumePieceFailureKey) to state->status. The two launches are in order on the default stream, so the jumps
// read the labels the pairs wrote.
// Requires: work.labels holds the labels of the earlier pass or the start labels.
RunOnCallStatus ApplyVolumeLabelPassOnGpu(
    const VolumeCorrectionCall& call,
    const VolumeCorrectionWork& work,
    VolumeCorrectionGpuState* state
);

// Air ends: sets work.has_air_end to 0 for every cell place, then one thread for each face place that offers an air end
// (FindAirEndBlobAt) sets the flag of the blob with an atomic maximum.
// Requires: work.labels holds the final labels.
RunOnCallStatus ApplyAirEndOffersOnGpu(const VolumeCorrectionCall& call, const VolumeCorrectionWork& work);

// The sealed keys: writes the key of every cell place to work.sealed_keys (WriteSealedKeyAt), for the stable order of
// the cells by blob.
RunOnCallStatus WriteSealedKeysOnGpu(const VolumeCorrectionCall& call, const VolumeCorrectionWork& work);

// The run flags: after the stable order has written work.order, one thread for each position writes 1 to
// work.run_indexes[position] when the position starts a run (ComputeIsVolumeRunStartAt) and 0 otherwise.
RunOnCallStatus WriteRunFlagsOnGpu(const VolumeCorrectionCall& call, const VolumeCorrectionWork& work);

// The run extremes: after the exclusive prefix sum of the run flags, one thread for each run start writes the lowest
// and the highest raw rate of its run (ApplyRunExtremesAt).
RunOnCallStatus WriteRunExtremesOnGpu(const VolumeCorrectionCall& call, const VolumeCorrectionWork& work);

// The brackets: one thread for each cell place that is the first cell of a sealed blob writes the blob's bracket and
// first middle shift (ApplyBracketAt).
RunOnCallStatus WriteBracketsOnGpu(const VolumeCorrectionCall& call, const VolumeCorrectionWork& work);

// The 64 bisections of every sealed blob (kBisectionCount): each is one launch over the positions that writes the run
// partials (WriteRunPartialAt) and one launch over the cell places that moves the brackets (ApplyBisectionStepAt).
RunOnCallStatus ApplyBisectionsOnGpu(const VolumeCorrectionCall& call, const VolumeCorrectionWork& work);

// Pass kPassVolumeContributions: one thread for each cell place adds the cell's term to work.added_volume_rate
// (ApplyContributionAt) and offers the key of a cell whose new rate is not finite to state->status.
RunOnCallStatus ApplyContributionsOnGpu(
    const VolumeCorrectionCall& call,
    const VolumeCorrectionWork& work,
    VolumeCorrectionGpuState* state
);

// Lets the item whose key is `failure_key` write its failure to state->failure: one thread decodes the pass and the
// item from the key (item = place, 1 detail) and rebuilds that item's failure. Requires: failure_key is the smallest
// key offered, below kInternalFaultFailureKey, of a pass of this call.
RunOnCallStatus WriteVolumeCorrectionFailureOnGpu(
    const VolumeCorrectionCall& call,
    const VolumeCorrectionWork& work,
    std::uint64_t failure_key,
    VolumeCorrectionGpuState* state
);

// The local bytes per thread that the stack paragraph of this file's header states, and that the GPU test pins: the
// largest local memory any GPU function of this half may keep. Bytes.
inline constexpr std::uint64_t kVolumeCorrectionStackBytes = 512;

// Raises *largest_bytes to the most local memory per thread that any GPU function of this half keeps, as the compiler
// sized it (cudaFuncGetAttributes, localSizeBytes), among all its GPU functions. Requires: largest_bytes is not null.
// Fails: kCallFailed  a query failed; every read runs before any error is checked, so *largest_bytes is then raised by
// every read that succeeded
RunOnCallStatus ReadVolumeCorrectionStackOnGpu(std::uint64_t* largest_bytes);

}  // namespace fluidity::pressure
