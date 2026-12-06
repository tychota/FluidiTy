// The GPU half of FindAirPockets, private to pressure/: the functions declared in pressure/air_pockets_gpu.h.
//
// Thin grid-stride loops over the per-item steps of pressure/air_pockets_steps.h, which a CPU test runs over every
// thread of a launch in launch order and in reverse. Each thread reads and writes only what its item names: the entries
// of its cell place, face place, pocket, position or entry. Between threads there are integer atomics only: the minimum
// of the failure key in the status record, the maximum of a pocket's class rank, the minimum of its
// smallest size level, the minimum of a label in the pair launch of a label pass, and plain stores of the flag that
// says a label was lowered. Two faces of one cell may lower its label at once; atomicMin keeps the lower one, so a
// label only falls in a launch, as in the CPU's passes, and the passes stop within the CPU's limit with the labels of
// the CPU whatever the order of the threads. The jump launch has one writer for each cell and only lowers. A launch
// never reads what it writes, except the label passes, which read the labels that other threads write by design
// (label_propagation.h). The default stream runs the launches in order, so every launch reads what the launches before
// it wrote. Launches, the wait and statuses go through base/gpu_launch.cuh.
//
// Rounding: the volumes add in the order of the steps, the CPU's code compiled for the GPU with --fmad=false (no fused
// multiply-add), as the CPU builds forbid contraction, so the values are the CPU's to the bit unless a value is NaN.
//
// Stack: the frame of each GPU function is in pressure/air_pockets_gpu.h, measured by ptxas (the build log of the CUDA
// container). Read: docs/method-paper/fluidity-method.typ <sec-air-pockets>

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>

#include "fluidity/base/gpu_launch.cuh"
#include "fluidity/base/run_on_call.h"
#include "fluidity/pressure/air_pockets_gpu.h"
#include "fluidity/pressure/air_pockets_steps.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_status_record.h"

namespace fluidity::pressure {
namespace {

// Offers a failure key to the status record of the state: an integer atomic minimum.
__device__ void OfferFailureKey(AirPocketGpuState* state, std::uint64_t failure_key) {
  atomicMin(ToAtomicUint64(&state->status.failure_key), failure_key);
}

// The state starts a call at no failure, the fault failure, the history of a first step and the flags at 0. One thread.
__global__ void ResetGpuState(AirPocketGpuState* state) {
  state->status = PressureStatusRecord{};
  state->failure = PressureFailure{.error = PressureError::kInternalFault};
  state->history = GasHistory{};
  state->step_limit = StepLimit{};
  state->is_label_lowered = 0;
  state->has_sequential_failed = 0;
}

// Sets the device flag of a label pass to 0. One thread.
__global__ void ResetLabelFlag(AirPocketGpuState* state) {
  state->is_label_lowered = 0;
}

__global__ void WriteStartLabels(const AirPocketCall call, const AirPocketWork work) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.cell_place_count; item += stride.item_step) {
    WriteStartLabelAt(call, static_cast<std::uint32_t>(item), work.labels);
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
__global__ void LowerLabelsOverPairs(const AirPocketCall call, const AirPocketWork work, AirPocketGpuState* state) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.face_place_count; item += stride.item_step) {
    const auto face_place = static_cast<std::uint32_t>(item);
    bool has_lowered = false;
    const PressureError error =
        ApplyJoinedLabelsAt(call, face_place, work.labels, AtomicLabelLowering{.labels = work.labels}, &has_lowered);
    if (error != PressureError::kNone) {
      OfferFailureKey(state, ComputeOpeningFailureKey(face_place));
    }
    if (has_lowered) {
      state->is_label_lowered = 1;
    }
  }
}

// One thread for each cell place: pointer jumping. Sets the flag when it lowered a label.
__global__ void JumpLabels(const AirPocketCall call, const AirPocketWork work, AirPocketGpuState* state) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.cell_place_count; item += stride.item_step) {
    if (ApplyPointerJumpAt(work.labels, static_cast<std::uint32_t>(item))) {
      state->is_label_lowered = 1;
    }
  }
}

__global__ void WriteRootFlags(const AirPocketCall call, const AirPocketWork work, AirPocketGpuState* state) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.cell_place_count; item += stride.item_step) {
    const std::uint64_t failure_key =
        ApplyPocketRootFlagAt(work.labels, static_cast<std::uint32_t>(item), work.prefix_sums);
    if (failure_key != kNoFailureKey) {
      OfferFailureKey(state, failure_key);
    }
  }
}

__global__ void WriteRootPockets(const AirPocketCall call, const AirPocketWork work) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.cell_place_count; item += stride.item_step) {
    ApplyRootPocketAt(
        work.labels,
        static_cast<std::uint32_t>(item),
        work.prefix_sums,
        work.pocket_of_cell,
        work.pocket_fields
    );
  }
}

__global__ void WriteOtherPockets(const AirPocketCall call, const AirPocketWork work) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.cell_place_count; item += stride.item_step) {
    ApplyOtherPocketAt(work.labels, static_cast<std::uint32_t>(item), work.pocket_of_cell);
  }
}

// One thread for each face place: offers a class rank to the pocket beside its opening out of the grid.
__global__ void OfferClasses(const AirPocketCall call, const AirPocketWork work, AirPocketGpuState* state) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.face_place_count; item += stride.item_step) {
    const auto face_place = static_cast<std::uint32_t>(item);
    const ClassOffer offer = ComputeClassOfferAt(call, work.pocket_of_cell, face_place);
    if (offer.error != PressureError::kNone) {
      OfferFailureKey(state, ComputeOpeningFailureKey(face_place));
    } else if (offer.pocket != kNoAirLabel) {
      atomicMax(&work.pocket_fields[offer.pocket].class_rank, offer.class_rank);
    }
  }
}

// One thread for each cell place in a pocket: offers its size level to the pocket.
__global__ void OfferSizeLevels(const AirPocketCall call, const AirPocketWork work) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.cell_place_count; item += stride.item_step) {
    const auto cell_place = static_cast<std::uint32_t>(item);
    const std::uint32_t pocket = work.pocket_of_cell[cell_place];
    if (pocket != kNoAirLabel) {
      atomicMin(&work.pocket_fields[pocket].smallest_size_level, ComputeCellSizeLevelAt(call, cell_place));
    }
  }
}

__global__ void WritePocketKeys(const AirPocketCall call, const AirPocketWork work) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.cell_place_count; item += stride.item_step) {
    work.keys[item] = work.pocket_of_cell[item];
  }
}

__global__ void WriteRunFlags(const AirPocketCall call, const AirPocketWork work) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.cell_place_count; item += stride.item_step) {
    const auto position = static_cast<std::uint32_t>(item);
    work.prefix_sums[position] = ComputeIsRunStartAt(work.pocket_of_cell, work.order, position) ? 1U : 0U;
  }
}

// One thread for each position. The flags were turned into prefix sums, so the start test is made again.
__global__ void WriteRunPartials(const AirPocketCall call, const AirPocketWork work) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.cell_place_count; item += stride.item_step) {
    const auto position = static_cast<std::uint32_t>(item);
    if (ComputeIsRunStartAt(work.pocket_of_cell, work.order, position)) {
      work.run_partials[work.prefix_sums[position]] =
          ComputeRunPartialAt(call, work.pocket_of_cell, work.order, position);
    }
  }
}

// One thread for each pocket sums all run partials of its pocket (math::TreeSum) and one thread for each overlap entry
// (WriteEntries) sums the cells of its run in one serial loop. Both are deterministic and need no atomic, but a pocket
// of millions of cells is one long serial loop in one thread. Enough for the scenes of this task; a large run would sum
// a long array with one block for each 1024 elements (design 6) instead.
__global__ void WriteAirVolumes(
    const AirPocketCall call,
    const AirPocketWork work,
    std::uint32_t pocket_count,
    double min_radius_in_cells,
    AirPocketGpuState* state
) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < pocket_count; item += stride.item_step) {
    const std::uint64_t failure_key = ApplyAirVolumeOfPocketAt(
        call,
        work.pocket_of_cell,
        work.order,
        work.prefix_sums,
        work.run_partials,
        min_radius_in_cells,
        static_cast<std::uint32_t>(item),
        work.pocket_fields
    );
    if (failure_key != kNoFailureKey) {
      OfferFailureKey(state, failure_key);
    }
  }
}

__global__ void WriteOverlapKeys(const AirPocketCall call, const AirPocketWork work, AirPocketGpuState* state) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.cell_place_count; item += stride.item_step) {
    const std::uint64_t failure_key = ApplyOverlapKeyAt(
        work.old_pocket_of_cell,
        work.pocket_of_cell,
        static_cast<std::uint32_t>(item),
        work.old_pocket_count,
        work.keys
    );
    if (failure_key != kNoFailureKey) {
      OfferFailureKey(state, failure_key);
    }
  }
}

__global__ void WriteEntryFlags(const AirPocketCall call, const AirPocketWork work) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.cell_place_count; item += stride.item_step) {
    const auto position = static_cast<std::uint32_t>(item);
    work.prefix_sums[position] = ComputeIsOverlapEntryStartAt(work.keys, work.order, position) ? 1U : 0U;
  }
}

__global__ void WriteEntries(const AirPocketCall call, const AirPocketWork work) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.cell_place_count; item += stride.item_step) {
    const auto position = static_cast<std::uint32_t>(item);
    if (ComputeIsOverlapEntryStartAt(work.keys, work.order, position)) {
      ApplyOverlapEntryAt(
          call,
          work.keys,
          work.order,
          position,
          work.prefix_sums[position],
          work.entry_keys,
          work.entry_volumes
      );
    }
  }
}

// One thread: the gas history, the pressures and the step limit, in the order the CPU half runs them.
__global__ void ApplyHistoryAndPressures(
    const AirPocketWork work,
    const AirPocketLaw law,
    HistoryUse history_use,
    std::uint32_t pocket_count,
    std::uint32_t entry_count,
    std::uint64_t next_blob_id,
    AirPocketGpuState* state
) {
  GasHistory history = {.next_blob_id = next_blob_id};
  PressureFailure failure;
  if (history_use == HistoryUse::kWithHistory) {
    failure = ApplyGasHistory(
        law,
        work.old_pocket_fields,
        work.old_pocket_count,
        work.entry_keys,
        work.entry_volumes,
        entry_count,
        work.pocket_fields,
        &history
    );
  }
  StepLimit step_limit;
  if (failure.error == PressureError::kNone) {
    failure = ApplyPressures(law, work.pocket_fields, pocket_count, &history, &step_limit);
  }
  if (failure.error == PressureError::kNone) {
    failure = FindStepTooLongFailure(law, step_limit);
  }
  state->history = history;
  state->step_limit = step_limit;
  if (failure.error != PressureError::kNone) {
    state->failure = failure;
    state->has_sequential_failed = 1;
  }
}

// One thread: decodes the pass and the item of the smallest key and writes that item's failure.
__global__ void
WriteFailure(const AirPocketCall call, const AirPocketWork work, std::uint64_t failure_key, AirPocketGpuState* state) {
  const auto pass = static_cast<std::uint32_t>(failure_key >> 56U);
  const auto item = static_cast<std::uint32_t>(failure_key & (kFailureKeyItemLimit - 1));
  PressureFailure failure;
  if (pass == kPassOpenings) {
    failure = FindOpeningFailureIfKeyMatches(call, item, failure_key);
  } else if (pass == kPassPocketIndexes) {
    failure = FindPocketIndexFailureIfKeyMatches(work.labels, item, failure_key);
  } else if (pass == kPassAirVolumes) {
    failure = FindAirVolumeFailureIfKeyMatches(work.pocket_fields, item, failure_key);
  } else if (pass == kPassOverlapKeys) {
    failure = FindOverlapKeyFailureIfKeyMatches(work.old_pocket_of_cell, work.old_pocket_count, item, failure_key);
  }
  if (failure.error != PressureError::kNone) {
    state->failure = failure;
  }
}

}  // namespace

RunOnCallStatus ResetAirPocketStateOnGpu(AirPocketGpuState* state) {
  return ApplyGpuFunctionAndWaitOnFailure(ResetGpuState, kOneThread, state);
}

RunOnCallStatus ApplyStartLabelsOnGpu(const AirPocketCall& call, const AirPocketWork& work) {
  if (call.cell_place_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(WriteStartLabels, ComputeLaunchSize(call.cell_place_count), call, work);
}

RunOnCallStatus ApplyLabelPassOnGpu(const AirPocketCall& call, const AirPocketWork& work, AirPocketGpuState* state) {
  if (const RunOnCallStatus reset = ApplyGpuFunctionAndWaitOnFailure(ResetLabelFlag, kOneThread, state);
      reset != RunOnCallStatus::kDone) {
    return reset;
  }
  if (call.face_place_count > 0) {
    if (const RunOnCallStatus lowered = ApplyGpuFunctionAndWaitOnFailure(
            LowerLabelsOverPairs,
            ComputeLaunchSize(call.face_place_count),
            call,
            work,
            state
        );
        lowered != RunOnCallStatus::kDone) {
      return lowered;
    }
  }
  if (call.cell_place_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(JumpLabels, ComputeLaunchSize(call.cell_place_count), call, work, state);
}

RunOnCallStatus CheckLabelsOnGpu(const AirPocketCall& call, const AirPocketWork& work, AirPocketGpuState* state) {
  if (call.cell_place_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(WriteRootFlags, ComputeLaunchSize(call.cell_place_count), call, work, state);
}

RunOnCallStatus WritePocketIndexesOnGpu(const AirPocketCall& call, const AirPocketWork& work) {
  if (call.cell_place_count == 0) {
    return RunOnCallStatus::kDone;
  }
  const LaunchSize launch_size = ComputeLaunchSize(call.cell_place_count);
  if (const RunOnCallStatus roots = ApplyGpuFunctionAndWaitOnFailure(WriteRootPockets, launch_size, call, work);
      roots != RunOnCallStatus::kDone) {
    return roots;
  }
  return ApplyGpuFunctionAndWaitOnFailure(WriteOtherPockets, launch_size, call, work);
}

RunOnCallStatus ApplyClassOffersOnGpu(const AirPocketCall& call, const AirPocketWork& work, AirPocketGpuState* state) {
  if (call.face_place_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(OfferClasses, ComputeLaunchSize(call.face_place_count), call, work, state);
}

RunOnCallStatus ApplySizeLevelsOnGpu(const AirPocketCall& call, const AirPocketWork& work) {
  if (call.cell_place_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(OfferSizeLevels, ComputeLaunchSize(call.cell_place_count), call, work);
}

RunOnCallStatus WritePocketKeysOnGpu(const AirPocketCall& call, const AirPocketWork& work) {
  if (call.cell_place_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(WritePocketKeys, ComputeLaunchSize(call.cell_place_count), call, work);
}

RunOnCallStatus MarkRunStartsOnGpu(const AirPocketCall& call, const AirPocketWork& work) {
  if (call.cell_place_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(WriteRunFlags, ComputeLaunchSize(call.cell_place_count), call, work);
}

RunOnCallStatus WriteRunPartialsOnGpu(const AirPocketCall& call, const AirPocketWork& work) {
  if (call.cell_place_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(WriteRunPartials, ComputeLaunchSize(call.cell_place_count), call, work);
}

RunOnCallStatus ApplyAirVolumesOnGpu(
    const AirPocketCall& call,
    const AirPocketWork& work,
    std::uint32_t pocket_count,
    double min_radius_in_cells,
    AirPocketGpuState* state
) {
  if (pocket_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(
      WriteAirVolumes,
      ComputeLaunchSize(pocket_count),
      call,
      work,
      pocket_count,
      min_radius_in_cells,
      state
  );
}

RunOnCallStatus WriteOverlapKeysOnGpu(const AirPocketCall& call, const AirPocketWork& work, AirPocketGpuState* state) {
  if (call.cell_place_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(
      WriteOverlapKeys,
      ComputeLaunchSize(call.cell_place_count),
      call,
      work,
      state
  );
}

RunOnCallStatus MarkOverlapEntryStartsOnGpu(const AirPocketCall& call, const AirPocketWork& work) {
  if (call.cell_place_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(WriteEntryFlags, ComputeLaunchSize(call.cell_place_count), call, work);
}

RunOnCallStatus WriteOverlapEntriesOnGpu(const AirPocketCall& call, const AirPocketWork& work) {
  if (call.cell_place_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(WriteEntries, ComputeLaunchSize(call.cell_place_count), call, work);
}

RunOnCallStatus ApplyHistoryAndPressuresOnGpu(
    const AirPocketWork& work,
    const AirPocketLaw& law,
    HistoryUse history_use,
    std::uint32_t pocket_count,
    std::uint32_t entry_count,
    std::uint64_t next_blob_id,
    AirPocketGpuState* state
) {
  return ApplyGpuFunctionAndWaitOnFailure(
      ApplyHistoryAndPressures,
      kOneThread,
      work,
      law,
      history_use,
      pocket_count,
      entry_count,
      next_blob_id,
      state
  );
}

RunOnCallStatus WriteAirPocketFailureOnGpu(
    const AirPocketCall& call,
    const AirPocketWork& work,
    std::uint64_t failure_key,
    AirPocketGpuState* state
) {
  return ApplyGpuFunctionAndWaitOnFailure(WriteFailure, kOneThread, call, work, failure_key, state);
}

RunOnCallStatus ReadAirPocketStackOnGpu(std::uint64_t* largest_bytes) {
  const std::array<cudaError_t, 19> errors = {
      ApplyLargerStack(ResetGpuState, largest_bytes),    ApplyLargerStack(ResetLabelFlag, largest_bytes),
      ApplyLargerStack(WriteStartLabels, largest_bytes), ApplyLargerStack(LowerLabelsOverPairs, largest_bytes),
      ApplyLargerStack(JumpLabels, largest_bytes),       ApplyLargerStack(WriteRootFlags, largest_bytes),
      ApplyLargerStack(WriteRootPockets, largest_bytes), ApplyLargerStack(WriteOtherPockets, largest_bytes),
      ApplyLargerStack(OfferClasses, largest_bytes),     ApplyLargerStack(OfferSizeLevels, largest_bytes),
      ApplyLargerStack(WritePocketKeys, largest_bytes),  ApplyLargerStack(WriteRunFlags, largest_bytes),
      ApplyLargerStack(WriteRunPartials, largest_bytes), ApplyLargerStack(WriteAirVolumes, largest_bytes),
      ApplyLargerStack(WriteOverlapKeys, largest_bytes), ApplyLargerStack(WriteEntryFlags, largest_bytes),
      ApplyLargerStack(WriteEntries, largest_bytes),     ApplyLargerStack(ApplyHistoryAndPressures, largest_bytes),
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
