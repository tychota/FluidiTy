// Needs a CUDA GPU: label gpu. Built in the CUDA container, run only on the owner's machine with a GPU.
//
// Reads the local memory per thread of every pressure GPU function (cudaFuncGetAttributes, localSizeBytes, through the
// Read<Op>StackOnGpu of each GPU file, which raises its argument by each function of the file) and compares it with
// the one stack that BuildPressureStackEstimate counts and BuildPressureBuffers reserves. A function that outgrows
// kPressureStackBytes fails here, so the reserved stack never falls below what a launch needs. The bytes of each file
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
#include "fluidity/pressure/air_pockets_gpu.h"
#include "fluidity/pressure/carried_pressure_gpu.h"
#include "fluidity/pressure/distance_to_surface_gpu.h"
#include "fluidity/pressure/liquid_surface_gpu.h"
#include "fluidity/pressure/material_boundary_gpu.h"
#include "fluidity/pressure/open_sea_relaxation_gpu.h"
#include "fluidity/pressure/pressure_equations_gpu.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_ladder_gpu.h"
#include "fluidity/pressure/pressure_memory_estimate.h"
#include "fluidity/pressure/pressure_solve_gpu.h"
#include "fluidity/pressure/pressure_stack_gpu.h"
#include "fluidity/pressure/solve_batches_gpu.h"
#include "fluidity/pressure/solve_pieces_gpu.h"
#include "fluidity/pressure/volume_correction_gpu.h"

namespace fluidity::pressure {
namespace {

// The largest local bytes per thread of the GPU functions of one file, as its Read<Op>StackOnGpu reports them.
struct FileFrame {
  std::string_view name;
  RunOnCallStatus (*read_largest_bytes)(std::uint64_t*);
};

std::vector<FileFrame> BuildFileFrames() {
  return {
      {.name = "carried pressure", .read_largest_bytes = ReadCarriedPressureStackOnGpu},
      {.name = "volume correction", .read_largest_bytes = ReadVolumeCorrectionStackOnGpu},
      {.name = "ladder", .read_largest_bytes = ReadLadderStackOnGpu},
      {.name = "open sea relaxation", .read_largest_bytes = ReadOpenSeaRelaxationStackOnGpu},
      {.name = "distance to surface", .read_largest_bytes = ReadDistanceToSurfaceStackOnGpu},
      {.name = "liquid surface", .read_largest_bytes = ReadLiquidSurfaceStackOnGpu},
      {.name = "material boundary", .read_largest_bytes = ReadMaterialBoundaryStackOnGpu},
      {.name = "equations", .read_largest_bytes = ReadEquationStackOnGpu},
      {.name = "air pockets", .read_largest_bytes = ReadAirPocketStackOnGpu},
      {.name = "solve pieces", .read_largest_bytes = ReadSolveStackOnGpu},
      {.name = "pressure solve", .read_largest_bytes = ReadPressureSolveStackOnGpu},
      {.name = "solve batches", .read_largest_bytes = ReadSolveBatchesStackOnGpu},
  };
}

TEST(BuildPressureStackEstimate, OnGpu_CountsTheLargestFrameForEveryResidentThread) {
  const std::expected<MemoryEstimateEntry, PressureFailure> entry = BuildPressureStackEstimate(RunOn::kGpu);
  ASSERT_TRUE(entry.has_value());
  EXPECT_EQ(entry->where, MemoryWhere::kDriverStack);
  EXPECT_EQ(entry->kept_for, KeptFor::kWholeRun);
  EXPECT_EQ(entry->bytes_each, kPressureStackBytes);
  std::uint64_t resident_threads = 0;
  ASSERT_EQ(ComputePressureResidentThreadsOnGpu(&resident_threads), RunOnCallStatus::kDone);
  EXPECT_GT(resident_threads, 0U);
  EXPECT_EQ(entry->given_count, resident_threads);
}

TEST(PressureStack, EveryFunctionFrame_AtMostTheEntry) {
  const std::expected<MemoryEstimateEntry, PressureFailure> entry = BuildPressureStackEstimate(RunOn::kGpu);
  ASSERT_TRUE(entry.has_value());
  std::uint64_t largest_of_all = 0;
  for (const FileFrame& file : BuildFileFrames()) {
    std::uint64_t file_bytes = 0;
    ASSERT_EQ(file.read_largest_bytes(&file_bytes), RunOnCallStatus::kDone) << file.name;
    std::cout << "Pressure stack: the GPU functions of " << file.name << " keep at most " << file_bytes
              << " bytes per thread\n";
    EXPECT_LE(file_bytes, entry->bytes_each) << file.name;
    largest_of_all = std::max(largest_of_all, file_bytes);
  }
  WriteResultNote(
      "Pressure on the GPU: the most local memory per thread of any pressure GPU function is "
      + std::to_string(largest_of_all) + " bytes; the stack reserved for every thread is "
      + std::to_string(entry->bytes_each) + " bytes"
  );
  EXPECT_GT(largest_of_all, 0U);
  EXPECT_LE(largest_of_all, kPressureStackBytes);
}

}  // namespace
}  // namespace fluidity::pressure
