// The GPU half of ComputeCellsFromParticles, private to transfer/: the functions declared in
// transfer/cells_from_particles_gpu.h.
//
// Thin grid-stride loops over the per-item functions of transfer/cells_from_particles_steps.h, which a CPU test runs
// over every thread of a launch in launch order and in reverse. Each thread writes only the entries its item names: the
// amounts of its own cell place (pass 2). The one operation between threads is the integer atomic minimum of the
// failure key in the status record, so the values do not depend on the order of the threads. No floating-point value is
// summed between threads: a cell is one thread's own sum. After the first failure, one more launch lets the thread that
// holds the smallest key write its failure to a buffer of one entry, which the CPU reads once. Launches, the wait and
// statuses go through base/gpu_launch.cuh. Every call uses the default stream, so a launch sees what the one before it
// wrote.
//
// Rounding: the sums of a cell are the CPU's code (ApplyCellSumsAt) compiled for the GPU with --fmad=false (no fused
// multiply-add), as the CPU builds forbid contraction, so the fields equal the CPU's bit for bit unless a value is NaN.
//
// Stack: the frame of each GPU function is stated in transfer/cells_from_particles_gpu.h, once the container's build
// log has measured it.
// Read: docs/method-paper/fluidity-method.typ <sec-transfer>

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>

#include "fluidity/base/gpu_launch.cuh"
#include "fluidity/base/run_on_call.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/transfer/cells_from_particles_gpu.h"
#include "fluidity/transfer/cells_from_particles_steps.h"
#include "fluidity/transfer/transfer_error.h"
#include "fluidity/transfer/transfer_status_record.h"

namespace fluidity::transfer {
namespace {

// The status record starts a call at no failure and zero counts, one thread.
__global__ void ResetStatusRecord(TransferStatusRecord* status_record) {
  *status_record = TransferStatusRecord{};
}

// Pass 1: one thread for each counted particle of the range checks its values and offers a failure's key.
__global__ void CheckValuesOfParticles(const CellsFromParticlesCall call, TransferStatusRecord* status_record) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t counted_index = stride.first_item; counted_index < call.range_particle_count;
       counted_index += stride.item_step) {
    const TransferFailure failure = CheckRangeParticleAt(call, counted_index);
    if (failure.error != TransferError::kNone) {
      atomicMin(
          ToAtomicUint64(&status_record->failure_key),
          ToTransferFailureKey(kPassCheckInput, failure.particle_id)
      );
    }
  }
}

// Pass 2: one thread for each cell place of the range writes its cell and offers a failure's key.
__global__ void
SumParticlesOfCells(const CellsFromParticlesCall call, std::uint64_t place_count, TransferStatusRecord* status_record) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t cell_in_range = stride.first_item; cell_in_range < place_count; cell_in_range += stride.item_step) {
    const TransferFailure failure = ApplyCellSumsAt(call, cell_in_range);
    if (failure.error != TransferError::kNone) {
      atomicMin(ToAtomicUint64(&status_record->failure_key), ToTransferFailureKey(kPassCellSums, failure.particle_id));
    }
  }
}

// The failure of the particle whose key in pass 1 is `failure_key`: its thread writes it to *failure_out.
__global__ void
WriteFailureOfParticle(const CellsFromParticlesCall call, std::uint64_t failure_key, TransferFailure* failure_out) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t counted_index = stride.first_item; counted_index < call.range_particle_count;
       counted_index += stride.item_step) {
    const TransferFailure failure = ApplyCheckFailureIfKeyMatches(call, counted_index, failure_key);
    if (failure.error != TransferError::kNone) {
      *failure_out = failure;
    }
  }
}

// The failure of the cell whose key in pass 2 is `failure_key`: its thread writes it to *failure_out. The threads
// recompute their cells and write the same values again.
__global__ void WriteFailureOfCell(
    const CellsFromParticlesCall call,
    std::uint64_t place_count,
    std::uint64_t failure_key,
    TransferFailure* failure_out
) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t cell_in_range = stride.first_item; cell_in_range < place_count; cell_in_range += stride.item_step) {
    const TransferFailure failure = ApplyCellFailureIfKeyMatches(call, cell_in_range, failure_key);
    if (failure.error != TransferError::kNone) {
      *failure_out = failure;
    }
  }
}

// Copies `count` values from CPU memory to GPU memory.
template <typename Value>
RunOnCallStatus CopyToGpu(Value* gpu_values, const Value* cpu_values, std::size_t count) {
  return ToRunOnCallStatus(cudaMemcpy(gpu_values, cpu_values, sizeof(Value) * count, cudaMemcpyHostToDevice));
}

// Copies `count` values from GPU memory to CPU memory. The copy waits for the GPU, so it also reports an error of the
// work before it.
template <typename Value>
RunOnCallStatus CopyToCpu(Value* cpu_values, const Value* gpu_values, std::size_t count) {
  return ToRunOnCallStatus(cudaMemcpy(cpu_values, gpu_values, sizeof(Value) * count, cudaMemcpyDeviceToHost));
}

// The number of cell places of the range.
std::uint64_t ComputePlaceCount(const CellsFromParticlesCall& call) {
  return std::uint64_t{call.blocks.block_count} * static_cast<std::uint64_t>(grid::kCellPlacesPerBlock);
}

// Reads the failure of `failure_key` in `pass` to *failure: one launch lets the thread that holds the key write it to a
// buffer of one entry, which is read. A key that no thread holds (no input gives one) leaves kInternalFault.
RunOnCallStatus ReadFailureOfKey(
    const CellsFromParticlesCall& call,
    std::uint32_t pass,
    std::uint64_t failure_key,
    TransferFailure* failure
) {
  *failure = TransferFailure{.error = TransferError::kInternalFault};
  if (failure_key == kInternalFaultFailureKey) {
    return RunOnCallStatus::kDone;
  }
  GpuArray<TransferFailure> failure_buffer;
  if (const RunOnCallStatus built = failure_buffer.Build(1); built != RunOnCallStatus::kDone) {
    return built;
  }
  if (const RunOnCallStatus copied = CopyToGpu(failure_buffer.values(), failure, 1); copied != RunOnCallStatus::kDone) {
    return copied;
  }
  const RunOnCallStatus started = pass == kPassCellSums ? ApplyGpuFunctionAndWaitOnFailure(
                                                              WriteFailureOfCell,
                                                              ComputeLaunchSize(ComputePlaceCount(call)),
                                                              call,
                                                              ComputePlaceCount(call),
                                                              failure_key,
                                                              failure_buffer.values()
                                                          )
                                                        : ApplyGpuFunctionAndWaitOnFailure(
                                                              WriteFailureOfParticle,
                                                              ComputeLaunchSize(call.range_particle_count),
                                                              call,
                                                              failure_key,
                                                              failure_buffer.values()
                                                          );
  if (started != RunOnCallStatus::kDone) {
    return started;
  }
  if (const RunOnCallStatus copied = CopyToCpu(failure, failure_buffer.values(), 1); copied != RunOnCallStatus::kDone) {
    return copied;
  }
  return failure_buffer.Free();
}

// Waits for the GPU, reads the status record to *record and, when it holds a failure of `pass`, the failure to
// *failure.
RunOnCallStatus ReadOutcomeOfPass(
    const CellsFromParticlesCall& call,
    std::uint32_t pass,
    const TransferStatusRecord* status_record,
    TransferStatusRecord* record,
    TransferFailure* failure
) {
  if (const RunOnCallStatus waited = CheckGpuWork(); waited != RunOnCallStatus::kDone) {
    return waited;
  }
  if (const RunOnCallStatus read = CopyToCpu(record, status_record, 1); read != RunOnCallStatus::kDone) {
    return read;
  }
  if (record->failure_key == kNoFailureKey) {
    return RunOnCallStatus::kDone;
  }
  return ReadFailureOfKey(call, pass, record->failure_key, failure);
}

}  // namespace

RunOnCallStatus CellsFromParticlesOnGpu(
    const CellsFromParticlesCall& call,
    const CellsFromParticlesGpuLists& lists,
    TransferStatusRecord* status_record,
    TransferFailure* failure
) {
  // Steps: 1 copy the lists  2 reset the record  3 pass 1  4 pass 2
  *failure = TransferFailure{};
  // Step 1: the lists of CPU memory, as copies in GPU memory for this call. They are freed on every path.
  GpuArray<particles::ParticleFields> fields_on_gpu;
  GpuArray<std::uint32_t> counted_material_index_on_gpu;
  GpuArray<std::uint32_t> first_ingredient_on_gpu;
  if (const RunOnCallStatus built = fields_on_gpu.Build(lists.fields.size()); built != RunOnCallStatus::kDone) {
    return built;
  }
  if (const RunOnCallStatus built = counted_material_index_on_gpu.Build(lists.counted_material_index.size());
      built != RunOnCallStatus::kDone) {
    return built;
  }
  if (const RunOnCallStatus built = first_ingredient_on_gpu.Build(lists.first_ingredient_of_material.size());
      built != RunOnCallStatus::kDone) {
    return built;
  }
  if (const RunOnCallStatus copied = CopyToGpu(fields_on_gpu.values(), lists.fields.data(), lists.fields.size());
      copied != RunOnCallStatus::kDone) {
    return copied;
  }
  if (const RunOnCallStatus copied = CopyToGpu(
          counted_material_index_on_gpu.values(),
          lists.counted_material_index.data(),
          lists.counted_material_index.size()
      );
      copied != RunOnCallStatus::kDone) {
    return copied;
  }
  if (const RunOnCallStatus copied = CopyToGpu(
          first_ingredient_on_gpu.values(),
          lists.first_ingredient_of_material.data(),
          lists.first_ingredient_of_material.size()
      );
      copied != RunOnCallStatus::kDone) {
    return copied;
  }
  CellsFromParticlesCall gpu_call = call;
  gpu_call.fields = fields_on_gpu.values();
  gpu_call.counted_material_index = counted_material_index_on_gpu.values();
  gpu_call.first_ingredient_of_material = first_ingredient_on_gpu.values();

  // Step 2.
  if (const RunOnCallStatus reset = ApplyGpuFunction(ResetStatusRecord, kOneThread, status_record);
      reset != RunOnCallStatus::kDone) {
    return reset;
  }

  // Step 3: pass 1.
  TransferStatusRecord record;
  if (call.range_particle_count != 0) {
    if (const RunOnCallStatus started = ApplyGpuFunctionAndWaitOnFailure(
            CheckValuesOfParticles,
            ComputeLaunchSize(call.range_particle_count),
            gpu_call,
            status_record
        );
        started != RunOnCallStatus::kDone) {
      return started;
    }
    if (const RunOnCallStatus read = ReadOutcomeOfPass(gpu_call, kPassCheckInput, status_record, &record, failure);
        read != RunOnCallStatus::kDone || failure->error != TransferError::kNone) {
      return read;
    }
  }

  // Step 4: pass 2.
  const std::uint64_t place_count = ComputePlaceCount(call);
  if (place_count != 0) {
    if (const RunOnCallStatus started = ApplyGpuFunctionAndWaitOnFailure(
            SumParticlesOfCells,
            ComputeLaunchSize(place_count),
            gpu_call,
            place_count,
            status_record
        );
        started != RunOnCallStatus::kDone) {
      return started;
    }
    if (const RunOnCallStatus read = ReadOutcomeOfPass(gpu_call, kPassCellSums, status_record, &record, failure);
        read != RunOnCallStatus::kDone || failure->error != TransferError::kNone) {
      return read;
    }
  }
  if (const RunOnCallStatus freed = fields_on_gpu.Free(); freed != RunOnCallStatus::kDone) {
    return freed;
  }
  if (const RunOnCallStatus freed = counted_material_index_on_gpu.Free(); freed != RunOnCallStatus::kDone) {
    return freed;
  }
  return first_ingredient_on_gpu.Free();
}

RunOnCallStatus ReadCellsFromParticlesStackOnGpu(std::uint64_t* largest_bytes) {
  const std::array<cudaError_t, 5> errors = {
      ApplyLargerStack(ResetStatusRecord, largest_bytes),
      ApplyLargerStack(CheckValuesOfParticles, largest_bytes),
      ApplyLargerStack(SumParticlesOfCells, largest_bytes),
      ApplyLargerStack(WriteFailureOfParticle, largest_bytes),
      ApplyLargerStack(WriteFailureOfCell, largest_bytes),
  };
  for (const cudaError_t error : errors) {
    if (error != cudaSuccess) {
      return ToRunOnCallStatus(error);
    }
  }
  return RunOnCallStatus::kDone;
}

}  // namespace fluidity::transfer
