// The GPU runner of count_rule_on_gpu.test.cc: the cut of one cell's run into chunks by one GPU thread.
// Read: docs/method-paper/fluidity-method.typ <proc-adjust-particle-count>

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>

#include "fluidity/base/gpu_launch.cuh"
#include "fluidity/base/run_on_call.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/particles/adjust_particle_count_steps.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/testing/count_rule_runner_gpu.h"

namespace fluidity::particles {
namespace {

// One thread: every chunk number starts as kNoChunk, then each chunk of ApplyToEachChunkOfRun numbers its members.
__global__ void NumberChunksOfRun(
    const CellRun run,
    grid::SizeLevel cell_size_level,
    std::uint32_t* chunk_numbers,
    std::uint32_t* chunk_count
) {
  for (std::uint32_t position = 0; position < run.particle_count; ++position) {
    chunk_numbers[position] = kNoChunk;
  }
  std::uint32_t count = 0;
  ApplyToEachChunkOfRun(
      run,
      cell_size_level,
      [&](std::uint32_t chunk_number, const std::uint32_t* member_positions, std::uint32_t member_count) {
        for (std::uint32_t member = 0; member < member_count; ++member) {
          chunk_numbers[member_positions[member]] = chunk_number;
        }
        count = chunk_number + 1;
      }
  );
  *chunk_count = count;
}

template <typename Value>
RunOnCallStatus BuildAndCopy(std::span<const Value> values, GpuArray<Value>& array) {
  if (const RunOnCallStatus built = array.Build(values.size()); built != RunOnCallStatus::kDone) {
    return built;
  }
  return ToRunOnCallStatus(cudaMemcpy(array.values(), values.data(), values.size_bytes(), cudaMemcpyHostToDevice));
}

}  // namespace

RunOnCallStatus ComputeChunkNumbersOnGpu(
    std::span<const ParticleSizeLevel> size_level,
    std::span<const std::uint8_t> flags,
    std::span<const contact::PlateSide> plate_side,
    grid::SizeLevel cell_size_level,
    std::span<std::uint32_t> chunk_numbers,
    std::uint32_t* chunk_count
) {
  GpuArray<ParticleSizeLevel> device_size_level;
  GpuArray<std::uint8_t> device_flags;
  GpuArray<contact::PlateSide> device_plate_side;
  GpuArray<std::uint32_t> device_chunk_numbers;
  GpuArray<std::uint32_t> device_chunk_count;
  for (const RunOnCallStatus status : {
           BuildAndCopy(size_level, device_size_level),
           BuildAndCopy(flags, device_flags),
           plate_side.empty() ? RunOnCallStatus::kDone : BuildAndCopy(plate_side, device_plate_side),
           device_chunk_numbers.Build(size_level.size()),
           device_chunk_count.Build(1),
       }) {
    if (status != RunOnCallStatus::kDone) {
      return status;
    }
  }
  const CellRun run = {
      .size_level = device_size_level.values(),
      .flags = device_flags.values(),
      .plate_side = plate_side.empty() ? nullptr : device_plate_side.values(),
      .particle_count = static_cast<std::uint32_t>(size_level.size()),
  };
  if (const RunOnCallStatus started = ApplyGpuFunction(
          NumberChunksOfRun,
          kOneThread,
          run,
          cell_size_level,
          device_chunk_numbers.values(),
          device_chunk_count.values()
      );
      started != RunOnCallStatus::kDone) {
    return started;
  }
  // The copies wait for the GPU function, so an error while it ran is reported here.
  if (const cudaError_t copied = cudaMemcpy(
          chunk_numbers.data(),
          device_chunk_numbers.values(),
          chunk_numbers.size_bytes(),
          cudaMemcpyDeviceToHost
      );
      copied != cudaSuccess) {
    return ToRunOnCallStatus(copied);
  }
  if (const cudaError_t copied =
          cudaMemcpy(chunk_count, device_chunk_count.values(), sizeof(std::uint32_t), cudaMemcpyDeviceToHost);
      copied != cudaSuccess) {
    return ToRunOnCallStatus(copied);
  }
  return RunOnCallStatus::kDone;
}

}  // namespace fluidity::particles
