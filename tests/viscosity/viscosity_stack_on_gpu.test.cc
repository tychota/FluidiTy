// Needs a CUDA GPU: label gpu. Built in the CUDA container, run only on the owner's machine with a GPU.
//
// Reads the local memory per thread of every viscosity GPU function (cudaFuncGetAttributes, localSizeBytes, through the
// Read<Op>StackOnGpu of each GPU file, which raises its argument by each function of the file) and compares it with
// the one stack that BuildViscosityStackEstimate counts and BuildViscosityBuffers reserves. A function that outgrows
// kViscosityStackBytes fails here, so the reserved stack never falls below what a launch needs. The bytes of each file
// go to the notes file, so the hardware run shows the measured frames next to the constants.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <expected>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

#include "fluidity/base/memory_count.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/run_on_call.h"
#include "fluidity/base/testing/base_support.h"
#include "fluidity/viscosity/rate_points_gpu.h"
#include "fluidity/viscosity/solve_viscosity_and_pressure_gpu.h"
#include "fluidity/viscosity/velocity_solve_gpu.h"
#include "fluidity/viscosity/viscosity_error.h"
#include "fluidity/viscosity/viscosity_memory_estimate.h"
#include "fluidity/viscosity/viscosity_passes_gpu.h"
#include "fluidity/viscosity/viscosity_stack_gpu.h"
#include "fluidity/viscosity/viscous_push_gpu.h"

namespace fluidity::viscosity {
namespace {

// The largest local bytes per thread of the GPU functions of one file, as its Read<Op>StackOnGpu reports them.
struct FileFrame {
  std::string_view name;
  RunOnCallStatus (*read_largest_bytes)(std::uint64_t*);
};

std::vector<FileFrame> BuildFileFrames() {
  return {
      {.name = "rate points", .read_largest_bytes = ReadRatePointStackOnGpu},
      {.name = "passes", .read_largest_bytes = ReadViscosityPassStackOnGpu},
      {.name = "velocity solve", .read_largest_bytes = ReadVelocitySolveStackOnGpu},
      {.name = "joint solve", .read_largest_bytes = ReadJointSolveStackOnGpu},
      {.name = "viscous push", .read_largest_bytes = ReadViscousPushStackOnGpu},
  };
}

TEST(BuildViscosityStackEstimate, OnGpu_CountsTheLargestFrameForEveryResidentThread) {
  const std::expected<MemoryEstimateEntry, ViscosityFailure> entry = BuildViscosityStackEstimate(RunOn::kGpu);
  ASSERT_TRUE(entry.has_value());
  EXPECT_EQ(entry->where, MemoryWhere::kDriverStack);
  EXPECT_EQ(entry->kept_for, KeptFor::kWholeRun);
  EXPECT_EQ(entry->bytes_each, kViscosityStackBytes);
  std::uint64_t resident_threads = 0;
  ASSERT_EQ(ComputeViscosityResidentThreadsOnGpu(&resident_threads), RunOnCallStatus::kDone);
  EXPECT_GT(resident_threads, 0U);
  EXPECT_EQ(entry->given_count, resident_threads);
}

TEST(ViscosityStack, EveryFunctionFrame_AtMostTheEntry) {
  const std::expected<MemoryEstimateEntry, ViscosityFailure> entry = BuildViscosityStackEstimate(RunOn::kGpu);
  ASSERT_TRUE(entry.has_value());
  std::uint64_t largest_of_all = 0;
  for (const FileFrame& file : BuildFileFrames()) {
    std::uint64_t file_bytes = 0;
    ASSERT_EQ(file.read_largest_bytes(&file_bytes), RunOnCallStatus::kDone) << file.name;
    std::cout << "Viscosity stack: the GPU functions of " << file.name << " keep at most " << file_bytes
              << " bytes per thread\n";
    EXPECT_LE(file_bytes, entry->bytes_each) << file.name;
    largest_of_all = std::max(largest_of_all, file_bytes);
  }
  WriteResultNote(
      "Viscosity on the GPU: the most local memory per thread of any viscosity GPU function is "
      + std::to_string(largest_of_all) + " bytes; the stack reserved for every thread is "
      + std::to_string(entry->bytes_each) + " bytes"
  );
  EXPECT_GT(largest_of_all, 0U);
  EXPECT_LE(largest_of_all, kViscosityStackBytes);
}

// The reservation is made at setup and sticks: after it a GPU too small for it would have failed, and a stack at the
// entry's size is left as it is.
TEST(ReserveViscosityStackOnGpu, TheEntryStack_IsGivenTwiceWithoutFailing) {
  EXPECT_EQ(ReserveViscosityStackOnGpu(kViscosityStackBytes), RunOnCallStatus::kDone);
  EXPECT_EQ(ReserveViscosityStackOnGpu(kViscosityStackBytes), RunOnCallStatus::kDone);
}

}  // namespace
}  // namespace fluidity::viscosity
