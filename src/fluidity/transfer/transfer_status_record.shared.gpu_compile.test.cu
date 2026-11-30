// Proves that the shared header transfer/transfer_status_record.h compiles as GPU code: label no_gpu.
//
// The GPU function below is never launched. Compiling it in the CUDA container makes the CUDA compiler generate GPU
// code that fills every field of TransferStatusRecord, which GPU code writes and the CPU reads back, and that indexes
// particle_count_by_reason. The CUDA compiler generates GPU code for a shared function only where GPU code uses it, so
// each field is used here once. The static_asserts run in device code too: the CUDA compiler checks the size and the
// offsets that the CPU compiler checks. A shared header that includes a CPU-only header fails to compile in the CUDA
// container. That compile is the proof; the test only takes the function's address, which needs no GPU.

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>

#include "fluidity/transfer/transfer_status_record.h"

namespace fluidity::transfer {
namespace {

static_assert(sizeof(TransferStatusRecord) == 72, "one layout of TransferStatusRecord on both processors");
static_assert(offsetof(TransferStatusRecord, failure_key) == 0, "one layout of TransferStatusRecord");
static_assert(offsetof(TransferStatusRecord, particle_count_by_reason) == 8, "one layout of TransferStatusRecord");
static_assert(offsetof(TransferStatusRecord, face_count_from_particles) == 56, "one layout of TransferStatusRecord");
static_assert(offsetof(TransferStatusRecord, face_count_too_few_particles) == 64, "one layout of TransferStatusRecord");

// Writes every field of `record`, and reads one reason count back by its index.
__global__ void ComputeWithEverySharedStatusField(TransferStatusRecord* record, std::uint64_t* results) {
  record->failure_key = kNoFailureKey;
  for (int reason = 0; reason < kGridOnlyReasonCount; ++reason) {
    record->particle_count_by_reason[reason] = static_cast<std::uint64_t>(reason);
  }
  record->face_count_from_particles = 1;
  record->face_count_too_few_particles = 2;
  results[0] = record->particle_count_by_reason[kGridOnlyReasonCount - 1];
}

TEST(ComputeWithEverySharedStatusField, BuiltForTheGpu_HasAnAddress) {
  const auto function_address = &ComputeWithEverySharedStatusField;
  EXPECT_NE(function_address, nullptr);
}

}  // namespace
}  // namespace fluidity::transfer
