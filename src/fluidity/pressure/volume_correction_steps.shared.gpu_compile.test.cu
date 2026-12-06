// Proves that the shared header pressure/volume_correction_steps.h compiles as GPU code: label no_gpu.
//
// The GPU function below is never launched. Compiling it in the CUDA container makes the CUDA compiler read every step
// of the header (the raw rates, the links of the face pieces, the label steps, the sealed keys, the runs, the bracket,
// the bisection and the contributions), and the functions they use, in GPU code. A shared header that includes a
// CPU-only header fails to compile in the CUDA container. That compile is the proof; the test only takes the function's
// address, which needs no GPU.

#include <gtest/gtest.h>

#include <cstdint>

#include "fluidity/pressure/volume_correction_steps.h"

namespace fluidity::pressure {
namespace {

// One thread: applies every step of the header once, on the arrays it is given, then the pure formulas of the steps.
__global__ void ApplyEveryVolumeCorrectionStep(
    const VolumeCorrectionCall* call,
    const VolumeCorrectionWork* work,
    std::uint64_t* failure_keys,
    PressureFailure* failures,
    std::uint32_t* counts,
    double* values
) {
  const std::uint32_t item = threadIdx.x;
  failure_keys[0] = ApplyRawRateAt(*call, item, work->raw_rates);
  failures[0] = FindRawRateFailureIfKeyMatches(*call, item, failure_keys[0]);
  const RawRateResult raw_rate = ComputeRawRateAt(*call, item);
  values[0] = raw_rate.raw_rate;
  counts[0] = static_cast<std::uint32_t>(raw_rate.error);
  const VolumePieceLink link = ComputeVolumePieceLink(*call, item);
  counts[1] = static_cast<std::uint32_t>(link.kind);
  failure_keys[1] = ComputeVolumePieceFailureKey(item);
  failures[1] = ToVolumePieceFailure(link.error, item);
  failures[2] = FindVolumePieceFailureIfKeyMatches(*call, item, failure_keys[1]);
  WriteStartVolumeLabelAt(*call, item, work->labels);
  bool has_lowered = false;
  counts[2] = static_cast<std::uint32_t>(ApplyJoinedVolumeLabelsAt(*call, item, work->labels, &has_lowered));
  counts[3] = has_lowered ? 1U : 0U;
  counts[4] = ApplyVolumePointerJumpAt(work->labels, item) ? 1U : 0U;
  counts[5] = FindAirEndBlobAt(*call, work->labels, item);
  counts[6] = ComputeIsCellSealed(work->labels, work->has_air_end, item) ? 1U : 0U;
  WriteSealedKeyAt(work->labels, work->has_air_end, item, work->sealed_keys);
  counts[7] = ComputeIsVolumeRunStartAt(work->sealed_keys, work->order, item) ? 1U : 0U;
  counts[8] = ComputeFirstPositionOfKey(work->sealed_keys, work->order, call->cell_place_count, item);
  ApplyRunExtremesAt(*call, *work, item);
  ApplyBracketAt(*call, *work, item);
  values[1] = ComputeMiddleShift(values[0], values[1]);
  values[2] = ComputeClampedRate(values[0], call->max_rate);
  values[3] = ComputeVolumeRunPartialAt(*call, *work, item);
  WriteRunPartialAt(*call, *work, item);
  ApplyBisectionStepAt(*call, *work, item);
  failure_keys[2] = ApplyContributionAt(*call, *work, item);
  failures[3] = FindContributionFailureIfKeyMatches(*call, *work, item, failure_keys[2]);
}

TEST(ApplyEveryVolumeCorrectionStep, BuiltForTheGpu_HasAnAddress) {
  const auto function_address = &ApplyEveryVolumeCorrectionStep;
  EXPECT_NE(function_address, nullptr);
}

}  // namespace
}  // namespace fluidity::pressure
