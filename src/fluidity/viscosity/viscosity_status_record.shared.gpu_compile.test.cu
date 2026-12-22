// Proves that the shared header viscosity/viscosity_status_record.h compiles as GPU code: label no_gpu.
//
// The GPU function below is never launched. Compiling it in the CUDA container makes the CUDA compiler generate GPU
// code that writes the key and the failure of ViscosityStatusRecord and calls ToViscosityFailureKey, which GPU code
// uses to offer a failure. The static_asserts run in device code too: the CUDA compiler checks the size and the
// offsets that the CPU compiler checks. A shared header that includes a CPU-only header fails to compile in the CUDA
// container. That compile is the proof; the test only takes the function's address, which needs no GPU.

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>

#include "fluidity/viscosity/viscosity_status_record.h"

namespace fluidity::viscosity {
namespace {

static_assert(sizeof(ViscosityStatusRecord) == 40, "one layout of ViscosityStatusRecord on both processors");
static_assert(offsetof(ViscosityStatusRecord, failure_key) == 0, "one layout of ViscosityStatusRecord");
static_assert(offsetof(ViscosityStatusRecord, failure) == 8, "one layout of ViscosityStatusRecord");

// Writes both fields of `record` and the key of detail `detail` of place `place` in pass 2.
__global__ void
ComputeWithEverySharedStatusField(ViscosityStatusRecord* record, std::uint64_t place, std::uint32_t detail) {
  record->failure_key = ToViscosityFailureKey(2, place, detail, 2);
  record->failure = ViscosityFailure{.error = ViscosityError::kInternalFault};
}

TEST(ComputeWithEverySharedStatusField, BuiltForTheGpu_HasAnAddress) {
  const auto function_address = &ComputeWithEverySharedStatusField;
  EXPECT_NE(function_address, nullptr);
}

}  // namespace
}  // namespace fluidity::viscosity
