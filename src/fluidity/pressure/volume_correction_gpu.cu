// The GPU half of ComputeVolumeCorrectionRate, private to pressure/: the functions declared in
// pressure/volume_correction_gpu.h.
//
// Thin grid-stride loops over the per-item steps of pressure/volume_correction_steps.h, which a CPU test runs over
// every thread of a launch in launch order and in reverse. Each thread reads and writes only what its item names: the
// entries of its cell place, face place, position or blob. Between threads there are integer atomics only: the minimum
// of the failure key in the status record, the minimum of a label in the pair launch of a label pass, the maximum of 1
// on the flag of a blob that has an air end, and plain stores of the flag that says a label was lowered. Two faces of
// one cell may lower its label at once; atomicMin keeps the lower one, so a label only falls in a launch, as in the
// CPU's passes, and the passes stop within the CPU's limit with the labels of the CPU whatever the order of the
// threads. The default stream runs the launches in order, so every launch reads what the launches before it wrote.
// Launches, the wait and statuses go through base/gpu_launch.cuh.
//
// Rounding: the sums add in the order of the steps, the CPU's code compiled for the GPU with --fmad=false (no fused
// multiply-add), as the CPU builds forbid contraction, so the values are the CPU's to the bit unless a value is NaN
// or comes from math::Log, which the GPU evaluates with its own function.
//
// Stack: the frame of each GPU function is in pressure/volume_correction_gpu.h, measured by ptxas (the build log of the
// CUDA container). Read: docs/method-paper/fluidity-method.typ <sec-pressure>

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>

#include "fluidity/base/gpu_launch.cuh"
#include "fluidity/base/run_on_call.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_status_record.h"
#include "fluidity/pressure/volume_correction_gpu.h"
#include "fluidity/pressure/volume_correction_steps.h"

namespace fluidity::pressure {
namespace {

// Offers a failure key to the status record of the state: an integer atomic minimum.
__device__ void OfferFailureKey(VolumeCorrectionGpuState* state, std::uint64_t failure_key) {
  atomicMin(ToAtomicUint64(&state->status.failure_key), failure_key);
}

// The state starts a call at no failure, the fault failure and the flag at 0. One thread.
__global__ void ResetGpuState(VolumeCorrectionGpuState* state) {
  state->status = PressureStatusRecord{};
  state->failure = PressureFailure{.error = PressureError::kInternalFault};
  state->is_label_lowered = 0;
  state->unused = 0;
}

// Sets the device flag of a label pass to 0. One thread.
__global__ void ResetLabelFlag(VolumeCorrectionGpuState* state) {
  state->is_label_lowered = 0;
}

__global__ void
WriteRawRates(const VolumeCorrectionCall call, const VolumeCorrectionWork work, VolumeCorrectionGpuState* state) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.cell_place_count; item += stride.item_step) {
    const std::uint64_t failure_key = ApplyRawRateAt(call, static_cast<std::uint32_t>(item), work.raw_rates);
    if (failure_key != kNoFailureKey) {
      OfferFailureKey(state, failure_key);
    }
  }
}

__global__ void WriteStartLabels(const VolumeCorrectionCall call, const VolumeCorrectionWork work) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.cell_place_count; item += stride.item_step) {
    WriteStartVolumeLabelAt(call, static_cast<std::uint32_t>(item), work.labels);
  }
}

// The store of a label in the pair launch: an atomic minimum. Lowered means the label it replaced was larger.
struct AtomicLabelLowering {
  std::uint32_t* labels;

  __device__ bool operator()(std::uint32_t item, std::uint32_t label) const {
    return atomicMin(&labels[item], label) > label;
  }
};

// One thread for each face place: lowers the labels of the two cells it joins with an atomic minimum. Sets the flag
// when it lowered one.
__global__ void LowerLabelsOverPairs(
    const VolumeCorrectionCall call,
    const VolumeCorrectionWork work,
    VolumeCorrectionGpuState* state
) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.face_place_count; item += stride.item_step) {
    const auto face_place = static_cast<std::uint32_t>(item);
    bool has_lowered = false;
    const PressureError error = ApplyJoinedVolumeLabelsAt(
        call,
        face_place,
        work.labels,
        AtomicLabelLowering{.labels = work.labels},
        &has_lowered
    );
    if (error != PressureError::kNone) {
      OfferFailureKey(state, ComputeVolumePieceFailureKey(face_place));
    }
    if (has_lowered) {
      state->is_label_lowered = 1;
    }
  }
}

// One thread for each cell place: pointer jumping. Sets the flag when it lowered a label.
__global__ void
JumpLabels(const VolumeCorrectionCall call, const VolumeCorrectionWork work, VolumeCorrectionGpuState* state) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.cell_place_count; item += stride.item_step) {
    if (ApplyVolumePointerJumpAt(work.labels, static_cast<std::uint32_t>(item))) {
      state->is_label_lowered = 1;
    }
  }
}

__global__ void ClearAirEnds(const VolumeCorrectionCall call, const VolumeCorrectionWork work) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.cell_place_count; item += stride.item_step) {
    work.has_air_end[item] = 0;
  }
}

// One thread for each face place: offers an air end to the blob beside it.
__global__ void OfferAirEnds(const VolumeCorrectionCall call, const VolumeCorrectionWork work) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.face_place_count; item += stride.item_step) {
    const std::uint32_t blob = FindAirEndBlobAt(call, work.labels, static_cast<std::uint32_t>(item));
    if (blob != kNoVolumeLabel) {
      atomicMax(&work.has_air_end[blob], 1U);
    }
  }
}

__global__ void WriteSealedKeys(const VolumeCorrectionCall call, const VolumeCorrectionWork work) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.cell_place_count; item += stride.item_step) {
    WriteSealedKeyAt(work.labels, work.has_air_end, static_cast<std::uint32_t>(item), work.sealed_keys);
  }
}

__global__ void WriteRunFlags(const VolumeCorrectionCall call, const VolumeCorrectionWork work) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.cell_place_count; item += stride.item_step) {
    const auto position = static_cast<std::uint32_t>(item);
    work.run_indexes[position] = ComputeIsVolumeRunStartAt(work.sealed_keys, work.order, position) ? 1U : 0U;
  }
}

// One thread for each position. The flags were turned into prefix sums, so the start test is made again.
__global__ void WriteRunExtremes(const VolumeCorrectionCall call, const VolumeCorrectionWork work) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.cell_place_count; item += stride.item_step) {
    const auto position = static_cast<std::uint32_t>(item);
    if (ComputeIsVolumeRunStartAt(work.sealed_keys, work.order, position)) {
      ApplyRunExtremesAt(call, work, position);
    }
  }
}

__global__ void WriteBrackets(const VolumeCorrectionCall call, const VolumeCorrectionWork work) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.cell_place_count; item += stride.item_step) {
    ApplyBracketAt(call, work, static_cast<std::uint32_t>(item));
  }
}

__global__ void WriteRunPartials(const VolumeCorrectionCall call, const VolumeCorrectionWork work) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.cell_place_count; item += stride.item_step) {
    WriteRunPartialAt(call, work, static_cast<std::uint32_t>(item));
  }
}

// One thread for each cell place; the thread of the first cell of a sealed blob sums the blob's run partials
// (math::TreeSumOf) and moves its bracket. Deterministic and free of atomics, but a blob of millions of cells has a
// long serial loop over its runs in one thread. Enough for the scenes of this task; a large run would sum a long array
// with one block for each 1024 elements (design 6) instead.
__global__ void MoveBrackets(const VolumeCorrectionCall call, const VolumeCorrectionWork work) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.cell_place_count; item += stride.item_step) {
    ApplyBisectionStepAt(call, work, static_cast<std::uint32_t>(item));
  }
}

__global__ void
WriteContributions(const VolumeCorrectionCall call, const VolumeCorrectionWork work, VolumeCorrectionGpuState* state) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.cell_place_count; item += stride.item_step) {
    const std::uint64_t failure_key = ApplyContributionAt(call, work, static_cast<std::uint32_t>(item));
    if (failure_key != kNoFailureKey) {
      OfferFailureKey(state, failure_key);
    }
  }
}

// One thread: decodes the pass and the item of the smallest key and writes that item's failure.
__global__ void WriteFailure(
    const VolumeCorrectionCall call,
    const VolumeCorrectionWork work,
    std::uint64_t failure_key,
    VolumeCorrectionGpuState* state
) {
  const auto pass = static_cast<std::uint32_t>(failure_key >> 56U);
  const auto item = static_cast<std::uint32_t>(failure_key & (kFailureKeyItemLimit - 1));
  PressureFailure failure;
  if (pass == kPassVolumeCells) {
    failure = FindRawRateFailureIfKeyMatches(call, item, failure_key);
  } else if (pass == kPassVolumePieces) {
    failure = FindVolumePieceFailureIfKeyMatches(call, item, failure_key);
  } else if (pass == kPassVolumeContributions) {
    failure = FindContributionFailureIfKeyMatches(call, work, item, failure_key);
  }
  if (failure.error != PressureError::kNone) {
    state->failure = failure;
  }
}

}  // namespace

RunOnCallStatus ResetVolumeCorrectionStateOnGpu(VolumeCorrectionGpuState* state) {
  return ApplyGpuFunctionAndWaitOnFailure(ResetGpuState, kOneThread, state);
}

RunOnCallStatus ApplyRawRatesOnGpu(
    const VolumeCorrectionCall& call,
    const VolumeCorrectionWork& work,
    VolumeCorrectionGpuState* state
) {
  if (call.cell_place_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(WriteRawRates, ComputeLaunchSize(call.cell_place_count), call, work, state);
}

RunOnCallStatus WriteStartVolumeLabelsOnGpu(const VolumeCorrectionCall& call, const VolumeCorrectionWork& work) {
  if (call.cell_place_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(WriteStartLabels, ComputeLaunchSize(call.cell_place_count), call, work);
}

RunOnCallStatus ApplyVolumeLabelPassOnGpu(
    const VolumeCorrectionCall& call,
    const VolumeCorrectionWork& work,
    VolumeCorrectionGpuState* state
) {
  if (const RunOnCallStatus reset = ApplyGpuFunctionAndWaitOnFailure(ResetLabelFlag, kOneThread, state);
      reset != RunOnCallStatus::kDone) {
    return reset;
  }
  if (call.face_place_count != 0) {
    if (const RunOnCallStatus paired = ApplyGpuFunctionAndWaitOnFailure(
            LowerLabelsOverPairs,
            ComputeLaunchSize(call.face_place_count),
            call,
            work,
            state
        );
        paired != RunOnCallStatus::kDone) {
      return paired;
    }
  }
  if (call.cell_place_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(JumpLabels, ComputeLaunchSize(call.cell_place_count), call, work, state);
}

RunOnCallStatus ApplyAirEndOffersOnGpu(const VolumeCorrectionCall& call, const VolumeCorrectionWork& work) {
  if (call.cell_place_count == 0) {
    return RunOnCallStatus::kDone;
  }
  if (const RunOnCallStatus cleared =
          ApplyGpuFunctionAndWaitOnFailure(ClearAirEnds, ComputeLaunchSize(call.cell_place_count), call, work);
      cleared != RunOnCallStatus::kDone) {
    return cleared;
  }
  if (call.face_place_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(OfferAirEnds, ComputeLaunchSize(call.face_place_count), call, work);
}

RunOnCallStatus WriteSealedKeysOnGpu(const VolumeCorrectionCall& call, const VolumeCorrectionWork& work) {
  if (call.cell_place_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(WriteSealedKeys, ComputeLaunchSize(call.cell_place_count), call, work);
}

RunOnCallStatus WriteRunFlagsOnGpu(const VolumeCorrectionCall& call, const VolumeCorrectionWork& work) {
  if (call.cell_place_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(WriteRunFlags, ComputeLaunchSize(call.cell_place_count), call, work);
}

RunOnCallStatus WriteRunExtremesOnGpu(const VolumeCorrectionCall& call, const VolumeCorrectionWork& work) {
  if (call.cell_place_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(WriteRunExtremes, ComputeLaunchSize(call.cell_place_count), call, work);
}

RunOnCallStatus WriteBracketsOnGpu(const VolumeCorrectionCall& call, const VolumeCorrectionWork& work) {
  if (call.cell_place_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(WriteBrackets, ComputeLaunchSize(call.cell_place_count), call, work);
}

RunOnCallStatus ApplyBisectionsOnGpu(const VolumeCorrectionCall& call, const VolumeCorrectionWork& work) {
  if (call.cell_place_count == 0) {
    return RunOnCallStatus::kDone;
  }
  for (std::uint32_t bisection = 0; bisection < kBisectionCount; ++bisection) {
    if (const RunOnCallStatus summed =
            ApplyGpuFunctionAndWaitOnFailure(WriteRunPartials, ComputeLaunchSize(call.cell_place_count), call, work);
        summed != RunOnCallStatus::kDone) {
      return summed;
    }
    if (const RunOnCallStatus moved =
            ApplyGpuFunctionAndWaitOnFailure(MoveBrackets, ComputeLaunchSize(call.cell_place_count), call, work);
        moved != RunOnCallStatus::kDone) {
      return moved;
    }
  }
  return RunOnCallStatus::kDone;
}

RunOnCallStatus ApplyContributionsOnGpu(
    const VolumeCorrectionCall& call,
    const VolumeCorrectionWork& work,
    VolumeCorrectionGpuState* state
) {
  if (call.cell_place_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(
      WriteContributions,
      ComputeLaunchSize(call.cell_place_count),
      call,
      work,
      state
  );
}

RunOnCallStatus WriteVolumeCorrectionFailureOnGpu(
    const VolumeCorrectionCall& call,
    const VolumeCorrectionWork& work,
    std::uint64_t failure_key,
    VolumeCorrectionGpuState* state
) {
  return ApplyGpuFunctionAndWaitOnFailure(WriteFailure, kOneThread, call, work, failure_key, state);
}

RunOnCallStatus ReadVolumeCorrectionStackOnGpu(std::uint64_t* largest_bytes) {
  const std::array<cudaError_t, 16> errors = {
      ApplyLargerStack(ResetGpuState, largest_bytes),
      ApplyLargerStack(ResetLabelFlag, largest_bytes),
      ApplyLargerStack(WriteRawRates, largest_bytes),
      ApplyLargerStack(WriteStartLabels, largest_bytes),
      ApplyLargerStack(LowerLabelsOverPairs, largest_bytes),
      ApplyLargerStack(JumpLabels, largest_bytes),
      ApplyLargerStack(ClearAirEnds, largest_bytes),
      ApplyLargerStack(OfferAirEnds, largest_bytes),
      ApplyLargerStack(WriteSealedKeys, largest_bytes),
      ApplyLargerStack(WriteRunFlags, largest_bytes),
      ApplyLargerStack(WriteRunExtremes, largest_bytes),
      ApplyLargerStack(WriteBrackets, largest_bytes),
      ApplyLargerStack(WriteRunPartials, largest_bytes),
      ApplyLargerStack(MoveBrackets, largest_bytes),
      ApplyLargerStack(WriteContributions, largest_bytes),
      ApplyLargerStack(WriteFailure, largest_bytes),
  };
  for (const cudaError_t error : errors) {
    if (error != cudaSuccess) {
      return ToRunOnCallStatus(error);
    }
  }
  return RunOnCallStatus::kDone;
}

}  // namespace fluidity::pressure
