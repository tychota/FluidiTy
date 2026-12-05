// Proves that the shared header pressure/air_pockets_steps.h compiles as GPU code: label no_gpu.
//
// The GPU function below is never launched. Compiling it in the CUDA container makes the CUDA compiler read every step
// of the header (the label steps, the numbering steps, the class and size level steps, the volume steps, the overlap
// steps, the history and the pressures), and the functions they use, in GPU code. A shared header that includes a
// CPU-only header fails to compile in the CUDA container. That compile is the proof; the test only takes the function's
// address, which needs no GPU.

#include <gtest/gtest.h>

#include <cstdint>

#include "fluidity/pressure/air_pockets_steps.h"

namespace fluidity::pressure {
namespace {

// One thread: applies every step of the header once, on the arrays it is given, then the pure formulas of the steps.
__global__ void ApplyEveryAirPocketStep(
    const AirPocketCall* call,
    const AirPocketWork* work,
    const AirPocketLaw* law,
    std::uint64_t* failure_keys,
    PressureFailure* failures,
    std::uint32_t* counts,
    double* values
) {
  const std::uint32_t item = threadIdx.x;
  WriteStartLabelAt(*call, item, work->labels);
  bool has_lowered = false;
  counts[0] = static_cast<std::uint32_t>(ApplyJoinedLabelsAt(*call, item, work->labels, &has_lowered));
  counts[1] = has_lowered ? 1U : 0U;
  counts[2] = ApplyPointerJumpAt(work->labels, item) ? 1U : 0U;
  failure_keys[0] = ComputeOpeningFailureKey(item);
  failures[0] = ToOpeningFailure(PressureError::kBadInput, item);
  failures[1] = FindOpeningFailureIfKeyMatches(*call, item, failure_keys[0]);
  counts[3] = static_cast<std::uint32_t>(ComputeLabelError(work->labels, item));
  failure_keys[1] = ApplyPocketRootFlagAt(work->labels, item, work->prefix_sums);
  failures[2] = FindPocketIndexFailureIfKeyMatches(work->labels, item, failure_keys[1]);
  ApplyRootPocketAt(work->labels, item, work->prefix_sums, work->pocket_of_cell, work->pocket_fields);
  ApplyOtherPocketAt(work->labels, item, work->pocket_of_cell);
  const ClassOffer offer = ComputeClassOfferAt(*call, work->pocket_of_cell, item);
  counts[4] = offer.pocket;
  counts[5] = offer.class_rank;
  counts[6] = ComputeCellSizeLevelAt(*call, item);
  counts[7] = ComputeIsRunStartAt(work->pocket_of_cell, work->order, item) ? 1U : 0U;
  values[0] = ComputeRunPartialAt(*call, work->pocket_of_cell, work->order, item);
  values[1] = ComputeAirVolumeOfPocketAt(
      work->pocket_of_cell,
      work->order,
      call->cell_place_count,
      work->prefix_sums,
      work->run_partials,
      item
  );
  counts[8] = ComputeIsPocketResolved(values[1], values[0], law->heat_ratio) ? 1U : 0U;
  failure_keys[2] = ApplyAirVolumeOfPocketAt(
      *call,
      work->pocket_of_cell,
      work->order,
      work->prefix_sums,
      work->run_partials,
      law->heat_ratio,
      item,
      work->pocket_fields
  );
  failures[3] = FindAirVolumeFailureIfKeyMatches(work->pocket_fields, item, failure_keys[2]);
  failure_keys[3] =
      ApplyOverlapKeyAt(work->old_pocket_of_cell, work->pocket_of_cell, item, work->old_pocket_count, work->keys);
  failures[4] =
      FindOverlapKeyFailureIfKeyMatches(work->old_pocket_of_cell, work->old_pocket_count, item, failure_keys[3]);
  counts[9] = ComputeIsOverlapEntryStartAt(work->keys, work->order, item) ? 1U : 0U;
  ApplyOverlapEntryAt(*call, work->keys, work->order, item, item, work->entry_keys, work->entry_volumes);
  GasHistory history;
  StepLimit step_limit;
  failures[5] = ApplyGasHistory(
      *law,
      work->old_pocket_fields,
      work->old_pocket_count,
      work->entry_keys,
      work->entry_volumes,
      item,
      work->pocket_fields,
      &history
  );
  failures[6] = ApplyPressures(*law, work->pocket_fields, item, &history, &step_limit);
  failures[7] = FindStepTooLongFailure(*law, step_limit);
  values[2] = history.vented + history.too_small + history.unmatched + step_limit.value;
}

TEST(ApplyEveryAirPocketStep, BuiltForTheGpu_HasAnAddress) {
  const auto function_address = &ApplyEveryAirPocketStep;
  EXPECT_NE(function_address, nullptr);
}

}  // namespace
}  // namespace fluidity::pressure
