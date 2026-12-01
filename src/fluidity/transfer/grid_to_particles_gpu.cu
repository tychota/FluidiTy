// The GPU half of GridToParticles, private to transfer/: the functions declared in transfer/grid_to_particles_gpu.h.
//
// Thin grid-stride loops over the per-item functions of transfer/grid_to_particles_steps.h, which a CPU test runs over
// every thread of a launch in launch order and in reverse. Each thread writes only the record of its own particle. The
// operations between threads are the integer atomic minimum of the failure key in the status record and the integer
// additions of the reason counts, so the records and the counts do not depend on the order of the threads. No
// floating-point value is summed between threads. After the first failure of a pass, one more launch lets the thread
// that holds the smallest key write its failure to a buffer of one entry, which the CPU reads once. Launches, the wait
// and statuses go through base/gpu_launch.cuh. Every call uses the default stream, so a launch sees what the one
// before it wrote.
//
// Rounding: the records are the CPU's code (ComputeGridAtParticle) compiled for the GPU with --fmad=false (no fused
// multiply-add), as the CPU builds forbid contraction, so the records equal the CPU's bit for bit.
//
// Stack: the frame of each GPU function is in transfer/grid_to_particles_gpu.h, measured by ptxas (the build log of the
// CUDA container): MoveGridToParticles and WriteFailureOfRecord keep the most, 4,256 bytes (4,336 on sm_120), as the
// lists of the nearby faces and the fits of the three axes are the locals of ComputeGridAtParticle; the functions of
// pass 1 and the status reset keep none. Read: docs/method-paper/fluidity-method.typ <sec-grid-to-particles>

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "fluidity/base/gpu_launch.cuh"
#include "fluidity/base/run_on_call.h"
#include "fluidity/transfer/grid_at_particle.h"
#include "fluidity/transfer/grid_to_particles_gpu.h"
#include "fluidity/transfer/grid_to_particles_steps.h"
#include "fluidity/transfer/particles_to_grid_steps.h"
#include "fluidity/transfer/transfer_error.h"
#include "fluidity/transfer/transfer_status_record.h"

namespace fluidity::transfer {
namespace {

// The status record starts a call at no failure and zero counts, one thread.
__global__ void ResetStatusRecord(TransferStatusRecord* status_record) {
  *status_record = TransferStatusRecord{};
}

// Pass 1: one thread for each particle of the range checks its values and offers a failure's key.
__global__ void CheckValuesOfParticles(const GridToParticlesCall call, TransferStatusRecord* status_record) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.item_count; item += stride.item_step) {
    const TransferFailure failure = CheckValuesAt(call, item);
    if (failure.error != TransferError::kNone) {
      atomicMin(
          ToAtomicUint64(&status_record->failure_key),
          ToTransferFailureKey(kPassCheckInput, failure.particle_id)
      );
    }
  }
}

// Pass 2: one thread for each particle of the range writes its record, then offers a failure's key or adds one to the
// count of its reason.
__global__ void MoveGridToParticles(const GridToParticlesCall call, TransferStatusRecord* status_record) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.item_count; item += stride.item_step) {
    GridOnlyReason reason = GridOnlyReason::kNone;
    const TransferFailure failure = ApplyGridAtParticleAt(call, item, &reason);
    if (failure.error != TransferError::kNone) {
      atomicMin(
          ToAtomicUint64(&status_record->failure_key),
          ToTransferFailureKey(kPassGridAtParticle, failure.particle_id)
      );
      continue;
    }
    atomicAdd(ToAtomicUint64(&status_record->particle_count_by_reason[static_cast<std::size_t>(reason)]), 1ULL);
  }
}

// The failure of the particle whose key in pass 1 is `failure_key`: its thread writes it to *failure_out. The threads
// recompute their items with CheckValuesAt only.
__global__ void
WriteFailureOfCheck(const GridToParticlesCall call, std::uint64_t failure_key, TransferFailure* failure_out) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.item_count; item += stride.item_step) {
    const TransferFailure failure = ApplyFailureOfCheckIfKeyMatches(call, item, failure_key);
    if (failure.error != TransferError::kNone) {
      *failure_out = failure;
    }
  }
}

// The failure of the particle whose key in pass 2 is `failure_key`: its thread writes it to *failure_out. The threads
// recompute their items; pass 2 writes the same records again.
__global__ void
WriteFailureOfRecord(const GridToParticlesCall call, std::uint64_t failure_key, TransferFailure* failure_out) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.item_count; item += stride.item_step) {
    const TransferFailure failure = ApplyFailureOfRecordIfKeyMatches(call, item, failure_key);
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

// Launches the failure write of `pass` and waits: WriteFailureOfCheck for pass 1, WriteFailureOfRecord for pass 2, so
// each launch keeps only the frame of its pass.
RunOnCallStatus LaunchFailureWrite(
    const GridToParticlesCall& call,
    std::uint32_t pass,
    std::uint64_t failure_key,
    TransferFailure* failure_out
) {
  if (pass == kPassCheckInput) {
    return ApplyGpuFunctionAndWaitOnFailure(
        WriteFailureOfCheck,
        ComputeLaunchSize(call.item_count),
        call,
        failure_key,
        failure_out
    );
  }
  return ApplyGpuFunctionAndWaitOnFailure(
      WriteFailureOfRecord,
      ComputeLaunchSize(call.item_count),
      call,
      failure_key,
      failure_out
  );
}

// Reads the failure of `failure_key` in `pass` to *failure: one launch lets the thread that holds the key write it to a
// buffer of one entry, which is read. A key that no thread holds (no input gives one) leaves kInternalFault.
RunOnCallStatus ReadFailureOfKey(
    const GridToParticlesCall& call,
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
  const RunOnCallStatus started = LaunchFailureWrite(call, pass, failure_key, failure_buffer.values());
  if (started != RunOnCallStatus::kDone) {
    return started;
  }
  if (const RunOnCallStatus copied = CopyToCpu(failure, failure_buffer.values(), 1); copied != RunOnCallStatus::kDone) {
    return copied;
  }
  return failure_buffer.Free();
}

// Waits for the GPU, reads the status record to *record and, when it holds a failure of `pass`, the failure to
// answer->failure.
RunOnCallStatus ReadOutcomeOfPass(
    const GridToParticlesCall& call,
    std::uint32_t pass,
    const TransferStatusRecord* status_record,
    TransferStatusRecord* record,
    GridToParticlesGpuAnswer* answer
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
  return ReadFailureOfKey(call, pass, record->failure_key, &answer->failure);
}

// Reads the range of each counted material of `lists` from its group_begin (the first entry and the entry at
// block_count: two single-value reads) and appends the materials, numbered from item 0, to *materials. Adds the
// particles of the ranges to *item_count.
RunOnCallStatus ReadRangesOfMaterials(
    const GridToParticlesGpuLists& lists,
    std::vector<CountedMaterialParticles>* materials,
    std::uint64_t* item_count
) {
  for (std::size_t counted = 0; counted < lists.fields.size(); ++counted) {
    const particles::ParticleFields& fields = lists.fields[counted];
    std::uint64_t first_particle = 0;
    std::uint64_t end_particle = 0;
    if (const RunOnCallStatus read = CopyToCpu(&first_particle, fields.group_begin, 1);
        read != RunOnCallStatus::kDone) {
      return read;
    }
    if (const RunOnCallStatus read = CopyToCpu(&end_particle, fields.group_begin + fields.cell_blocks.block_count, 1);
        read != RunOnCallStatus::kDone) {
      return read;
    }
    const CountedMaterialParticles material = BuildCountedMaterialParticles(
        fields,
        lists.grid_at_particle[counted],
        first_particle,
        end_particle,
        *item_count
    );
    materials->push_back(material);
    *item_count += material.particle_count;
  }
  return RunOnCallStatus::kDone;
}

}  // namespace

RunOnCallStatus GridToParticlesOnGpu(
    const GridToParticlesCall& call,
    const GridToParticlesGpuLists& lists,
    TransferStatusRecord* status_record,
    GridToParticlesGpuAnswer* answer
) {
  // Steps: 1 the ranges  2 reset the record  3 pass 1  4 pass 2 and the counts
  *answer = GridToParticlesGpuAnswer{};
  // Step 1: the ranges of the counted materials, as a copy in GPU memory for this call. It is freed on every path.
  std::vector<CountedMaterialParticles> materials;
  std::uint64_t item_count = 0;
  if (const RunOnCallStatus read = ReadRangesOfMaterials(lists, &materials, &item_count);
      read != RunOnCallStatus::kDone) {
    return read;
  }
  GpuArray<CountedMaterialParticles> materials_on_gpu;
  if (const RunOnCallStatus built = materials_on_gpu.Build(materials.size()); built != RunOnCallStatus::kDone) {
    return built;
  }
  if (const RunOnCallStatus copied = CopyToGpu(materials_on_gpu.values(), materials.data(), materials.size());
      copied != RunOnCallStatus::kDone) {
    return copied;
  }
  GridToParticlesCall gpu_call = call;
  gpu_call.materials = materials_on_gpu.values();
  gpu_call.material_count = static_cast<std::uint32_t>(materials.size());
  gpu_call.item_count = item_count;

  // Step 2.
  if (const RunOnCallStatus reset = ApplyGpuFunction(ResetStatusRecord, kOneThread, status_record);
      reset != RunOnCallStatus::kDone) {
    return reset;
  }

  TransferStatusRecord record;
  if (item_count != 0) {
    // Step 3: pass 1.
    if (const RunOnCallStatus started = ApplyGpuFunctionAndWaitOnFailure(
            CheckValuesOfParticles,
            ComputeLaunchSize(item_count),
            gpu_call,
            status_record
        );
        started != RunOnCallStatus::kDone) {
      return started;
    }
    if (const RunOnCallStatus read = ReadOutcomeOfPass(gpu_call, kPassCheckInput, status_record, &record, answer);
        read != RunOnCallStatus::kDone || answer->failure.error != TransferError::kNone) {
      return read;
    }

    // Step 4: pass 2 and the counts.
    if (const RunOnCallStatus started = ApplyGpuFunctionAndWaitOnFailure(
            MoveGridToParticles,
            ComputeLaunchSize(item_count),
            gpu_call,
            status_record
        );
        started != RunOnCallStatus::kDone) {
      return started;
    }
    if (const RunOnCallStatus read = ReadOutcomeOfPass(gpu_call, kPassGridAtParticle, status_record, &record, answer);
        read != RunOnCallStatus::kDone || answer->failure.error != TransferError::kNone) {
      return read;
    }
    for (std::size_t reason = 0; reason < answer->particle_count_by_reason.size(); ++reason) {
      answer->particle_count_by_reason[reason] = record.particle_count_by_reason[reason];
    }
  }
  return materials_on_gpu.Free();
}

RunOnCallStatus ReadGridToParticlesStackOnGpu(std::uint64_t* largest_bytes) {
  const std::array<cudaError_t, 5> errors = {
      ApplyLargerStack(ResetStatusRecord, largest_bytes),
      ApplyLargerStack(CheckValuesOfParticles, largest_bytes),
      ApplyLargerStack(MoveGridToParticles, largest_bytes),
      ApplyLargerStack(WriteFailureOfCheck, largest_bytes),
      ApplyLargerStack(WriteFailureOfRecord, largest_bytes),
  };
  for (const cudaError_t error : errors) {
    if (error != cudaSuccess) {
      return ToRunOnCallStatus(error);
    }
  }
  return RunOnCallStatus::kDone;
}

}  // namespace fluidity::transfer
