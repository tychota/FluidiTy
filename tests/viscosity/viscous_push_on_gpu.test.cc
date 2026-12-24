// GPU test: the stack of the GPU functions of the viscous push is within the constant that sizes the reserved stack.
//
// kViscousPushStackBytes is set from the compiler's figure for viscosity/viscous_push_gpu.cu (ptxas, -Xptxas=-v); this
// compares the constant with the driver's own figure: the functions keep at most the constant. The sums of the push
// are replayed in every thread order on the CPU by viscous_push_steps_in_every_thread_order_functional_test.

#include <gtest/gtest.h>

#include <cstdint>

#include "fluidity/base/run_on_call.h"
#include "fluidity/viscosity/viscous_push_gpu.h"

namespace fluidity::viscosity {
namespace {

TEST(ReadViscousPushStackOnGpu, StackOfThePush_IsWithinTheConstant) {
  std::uint64_t largest_bytes = 0;
  ASSERT_EQ(ReadViscousPushStackOnGpu(&largest_bytes), RunOnCallStatus::kDone);
  EXPECT_LE(largest_bytes, kViscousPushStackBytes);
}

}  // namespace
}  // namespace fluidity::viscosity
