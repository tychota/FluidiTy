// Proves that the shared headers transfer/transfer_error.h and transfer/transfer_settings.h compile as GPU code: label
// no_gpu.
//
// The GPU function below is never launched. Compiling it in the CUDA container makes the CUDA compiler generate GPU
// code for TransferFailure, which GPU code fills and the CPU reads back, and for the constants of transfer_settings.h.
// The CUDA compiler generates GPU code for a shared function only where GPU code calls it, so each type is used here
// once. A shared header that includes a CPU-only header fails to compile in the CUDA container. That compile is the
// proof; the test only takes the function's address, which needs no GPU.

#include <gtest/gtest.h>

#include <cstdint>
#include <tuple>

#include "fluidity/transfer/transfer_error.h"
#include "fluidity/transfer/transfer_settings.h"

namespace fluidity::transfer {
namespace {

// Writes a failure and a setting read from the constants to `failure` and `results`.
__global__ void
ComputeWithEverySharedTransferValue(TransferFailure* failure, double* results, TransferSettings settings) {
  failure->error = kMaxSidesAtFace == 2 ? TransferError::kTooManySidesAtFace : TransferError::kNone;
  failure->particle_id = 1;
  failure->face = {.value = 0};
  failure->axis = Axis::kZ;
  failure->magnitude = settings.min_weight_sum_at_face;
  // Indexing a std::array is a host function the CUDA compiler rejects here, so only its size is read.
  results[0] = static_cast<double>(std::tuple_size_v<decltype(kFillRadiiInCells)>);
  results[1] = kFillPivotTolerance;
}

TEST(ComputeWithEverySharedTransferValue, BuiltForTheGpu_HasAnAddress) {
  const auto function_address = &ComputeWithEverySharedTransferValue;
  EXPECT_NE(function_address, nullptr);
}

}  // namespace
}  // namespace fluidity::transfer
