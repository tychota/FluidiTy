// Proves that the shared header pressure/pressure_status_record.h compiles as GPU code: label no_gpu.
//
// The GPU function below is never launched. Compiling it in the CUDA container makes the CUDA compiler generate GPU
// code that fills both fields of PressureStatusRecord and calls ToPressureFailureKey, which GPU code uses to offer a
// failure. The CUDA compiler generates GPU code for a shared function only where GPU code uses it, so each is used
// here once. The static_asserts run in device code too: the CUDA compiler checks the size and the offsets that the CPU
// compiler checks. A shared header that includes a CPU-only header fails to compile in the CUDA container. That
// compile is the proof; the test only takes the function's address, which needs no GPU.

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>

#include "fluidity/pressure/pressure_status_record.h"

namespace fluidity::pressure {
namespace {

static_assert(sizeof(PressureStatusRecord) == 16, "one layout of PressureStatusRecord on both processors");
static_assert(offsetof(PressureStatusRecord, failure_key) == 0, "one layout of PressureStatusRecord");
static_assert(offsetof(PressureStatusRecord, count) == 8, "one layout of PressureStatusRecord");

// Writes both fields of `record` and offers the key of detail `detail` of place `place` in pass 1.
__global__ void ComputeWithEverySharedStatusField(
    PressureStatusRecord* record,
    std::uint64_t place,
    std::uint32_t detail,
    std::uint64_t* results
) {
  record->failure_key = kNoFailureKey;
  record->count = 1;
  results[0] = ToPressureFailureKey(1, place, detail, 18);
}

TEST(ComputeWithEverySharedStatusField, BuiltForTheGpu_HasAnAddress) {
  const auto function_address = &ComputeWithEverySharedStatusField;
  EXPECT_NE(function_address, nullptr);
}

}  // namespace
}  // namespace fluidity::pressure
