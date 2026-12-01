// The GPU half of ParticlesToGrid, private to transfer/: the functions declared in transfer/particles_to_grid_gpu.h.
//
// Thin grid-stride loops over the per-item functions of transfer/particles_to_grid_steps.h, which a CPU test runs over
// every thread of a launch in launch order and in reverse. Each thread writes only the entries its item names: the
// three sums of its own particle (pass 2), or the seven values of its own face (pass 3). The one operation between
// threads is the integer atomic minimum of the failure key in the status record, and the integer additions of the face
// counts, so the values do not depend on the order of the threads. No floating-point value is summed between threads.
// After the first failure of a pass, one more launch lets the thread that holds the smallest key write its failure to a
// buffer of one entry, which the CPU reads once. Launches, the wait and statuses go through base/gpu_launch.cuh. Every
// call uses the default stream, so a launch sees what the one before it wrote.
//
// Rounding: the sums of a face are the CPU's code (ComputeFaceSums) compiled for the GPU with --fmad=false (no fused
// multiply-add), as the CPU builds forbid contraction, so the fields equal the CPU's bit for bit.
//
// Stack: the frame of each GPU function is in transfer/particles_to_grid_gpu.h, measured by ptxas (the build log of the
// CUDA container). A pass-2 thread, and the thread of WriteFailureOfParticle that runs the same sums, keep the most,
// well above the driver's default stack of 1,024 bytes, so the CPU half reserves the larger stack at setup
// (ReserveParticlesToGridStackOnGpu) and the memory estimate counts it (BuildTransferStackEstimate).
// Read: docs/method-paper/fluidity-method.typ <sec-transfer>

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>

#include "fluidity/base/gpu_launch.cuh"
#include "fluidity/base/run_on_call.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/transfer/face_value_types.h"
#include "fluidity/transfer/particles_to_grid_gpu.h"
#include "fluidity/transfer/particles_to_grid_steps.h"
#include "fluidity/transfer/transfer_error.h"
#include "fluidity/transfer/transfer_status_record.h"

namespace fluidity::transfer {
namespace {

// The status record starts a call at no failure and zero counts, one thread.
__global__ void ResetStatusRecord(TransferStatusRecord* status_record) {
  *status_record = TransferStatusRecord{};
}

// Pass 1: one thread for each counted particle checks its values and offers a failure's key.
__global__ void CheckValuesOfParticles(const ParticlesToGridCall call, TransferStatusRecord* status_record) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t counted_index = stride.first_item; counted_index < call.counted_particle_count;
       counted_index += stride.item_step) {
    const TransferFailure failure = CheckParticleAt(call, counted_index);
    if (failure.error != TransferError::kNone) {
      atomicMin(
          ToAtomicUint64(&status_record->failure_key),
          ToTransferFailureKey(kPassCheckInput, failure.particle_id)
      );
    }
  }
}

// Pass 2: one thread for each counted particle writes its sums and offers a failure's key.
__global__ void SumWeightsOfParticles(const ParticlesToGridCall call, TransferStatusRecord* status_record) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t counted_index = stride.first_item; counted_index < call.counted_particle_count;
       counted_index += stride.item_step) {
    const TransferFailure failure = ApplyParticleSumsAt(call, counted_index);
    if (failure.error != TransferError::kNone) {
      atomicMin(
          ToAtomicUint64(&status_record->failure_key),
          ToTransferFailureKey(kPassParticleSums, failure.particle_id)
      );
    }
  }
}

// Pass 3: one thread for each face place of the range writes its face and offers a failure's key, or adds its kind to
// the counts.
__global__ void SumFacesOfRange(const ParticlesToGridCall call, TransferStatusRecord* status_record) {
  const std::uint64_t place_count =
      std::uint64_t{call.blocks.block_count} * static_cast<std::uint64_t>(grid::kFacePlacesPerBlock);
  const GridStride stride = ComputeGridStride();
  for (std::size_t place_in_range = stride.first_item; place_in_range < place_count;
       place_in_range += stride.item_step) {
    FaceValueKind kind = FaceValueKind::kNoValue;
    const TransferFailure failure = ApplyFaceSumsAt(call, place_in_range, &kind);
    if (failure.error != TransferError::kNone) {
      atomicMin(ToAtomicUint64(&status_record->failure_key), ToTransferFailureKey(kPassFaceSums, failure.face.value));
      continue;
    }
    if (kind == FaceValueKind::kFromParticles) {
      atomicAdd(ToAtomicUint64(&status_record->face_count_from_particles), 1ULL);
    } else if (kind == FaceValueKind::kTooFewParticles) {
      atomicAdd(ToAtomicUint64(&status_record->face_count_too_few_particles), 1ULL);
    }
  }
}

// The failure of the particle whose key in `pass` (1 or 2) is `failure_key`: its thread writes it to *failure_out. The
// threads recompute their items; pass 2 writes the same sums again.
__global__ void WriteFailureOfParticle(
    const ParticlesToGridCall call,
    std::uint32_t pass,
    std::uint64_t failure_key,
    TransferFailure* failure_out
) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t counted_index = stride.first_item; counted_index < call.counted_particle_count;
       counted_index += stride.item_step) {
    const TransferFailure failure = ApplyParticleFailureIfKeyMatches(call, pass, counted_index, failure_key);
    if (failure.error != TransferError::kNone) {
      *failure_out = failure;
    }
  }
}

// The failure of the face whose key in pass 3 is `failure_key`: its thread writes it to *failure_out. The threads
// recompute their faces and write the same values again.
__global__ void
WriteFailureOfFace(const ParticlesToGridCall call, std::uint64_t failure_key, TransferFailure* failure_out) {
  const std::uint64_t place_count =
      std::uint64_t{call.blocks.block_count} * static_cast<std::uint64_t>(grid::kFacePlacesPerBlock);
  const GridStride stride = ComputeGridStride();
  for (std::size_t place_in_range = stride.first_item; place_in_range < place_count;
       place_in_range += stride.item_step) {
    const TransferFailure failure = ApplyFaceFailureIfKeyMatches(call, place_in_range, failure_key);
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

// The number of face places of the range.
std::uint64_t ComputePlaceCount(const ParticlesToGridCall& call) {
  return std::uint64_t{call.blocks.block_count} * static_cast<std::uint64_t>(grid::kFacePlacesPerBlock);
}

// Reads the failure of `failure_key` in `pass` to *failure: one launch lets the thread that holds the key write it to a
// buffer of one entry, which is read. A key that no thread holds (no input gives one) leaves kInternalFault.
RunOnCallStatus ReadFailureOfKey(
    const ParticlesToGridCall& call,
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
  const RunOnCallStatus started = pass == kPassFaceSums ? ApplyGpuFunctionAndWaitOnFailure(
                                                              WriteFailureOfFace,
                                                              ComputeLaunchSize(ComputePlaceCount(call)),
                                                              call,
                                                              failure_key,
                                                              failure_buffer.values()
                                                          )
                                                        : ApplyGpuFunctionAndWaitOnFailure(
                                                              WriteFailureOfParticle,
                                                              ComputeLaunchSize(call.counted_particle_count),
                                                              call,
                                                              pass,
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
// answer->failure.
RunOnCallStatus ReadOutcomeOfPass(
    const ParticlesToGridCall& call,
    std::uint32_t pass,
    const TransferStatusRecord* status_record,
    TransferStatusRecord* record,
    ParticlesToGridGpuAnswer* answer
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

}  // namespace

RunOnCallStatus ParticlesToGridOnGpu(
    const ParticlesToGridCall& call,
    const ParticlesToGridGpuLists& lists,
    TransferStatusRecord* status_record,
    ParticlesToGridGpuAnswer* answer
) {
  // Steps: 1 copy the lists  2 reset the record  3 pass 1  4 pass 2  5 pass 3 and the counts
  *answer = ParticlesToGridGpuAnswer{};
  // Step 1: the lists of CPU memory, as copies in GPU memory for this call. They are freed on every path.
  GpuArray<particles::ParticleFields> fields_on_gpu;
  GpuArray<std::uint32_t> counted_material_index_on_gpu;
  GpuArray<const Mat3*> internal_force_on_gpu;
  if (const RunOnCallStatus built = fields_on_gpu.Build(lists.fields.size()); built != RunOnCallStatus::kDone) {
    return built;
  }
  if (const RunOnCallStatus built = counted_material_index_on_gpu.Build(lists.counted_material_index.size());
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
  ParticlesToGridCall gpu_call = call;
  gpu_call.face_sums.fields = fields_on_gpu.values();
  gpu_call.face_sums.counted_material_index = counted_material_index_on_gpu.values();
  gpu_call.face_sums.internal_force_per_area = nullptr;
  if (!lists.internal_force_per_area.empty()) {
    if (const RunOnCallStatus built = internal_force_on_gpu.Build(lists.internal_force_per_area.size());
        built != RunOnCallStatus::kDone) {
      return built;
    }
    if (const RunOnCallStatus copied = CopyToGpu(
            internal_force_on_gpu.values(),
            lists.internal_force_per_area.data(),
            lists.internal_force_per_area.size()
        );
        copied != RunOnCallStatus::kDone) {
      return copied;
    }
    gpu_call.face_sums.internal_force_per_area = internal_force_on_gpu.values();
  }

  // Step 2.
  if (const RunOnCallStatus reset = ApplyGpuFunction(ResetStatusRecord, kOneThread, status_record);
      reset != RunOnCallStatus::kDone) {
    return reset;
  }

  // Step 3: pass 1.
  TransferStatusRecord record;
  if (call.counted_particle_count != 0) {
    if (const RunOnCallStatus started = ApplyGpuFunctionAndWaitOnFailure(
            CheckValuesOfParticles,
            ComputeLaunchSize(call.counted_particle_count),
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

    // Step 4: pass 2.
    if (const RunOnCallStatus started = ApplyGpuFunctionAndWaitOnFailure(
            SumWeightsOfParticles,
            ComputeLaunchSize(call.counted_particle_count),
            gpu_call,
            status_record
        );
        started != RunOnCallStatus::kDone) {
      return started;
    }
    if (const RunOnCallStatus read = ReadOutcomeOfPass(gpu_call, kPassParticleSums, status_record, &record, answer);
        read != RunOnCallStatus::kDone || answer->failure.error != TransferError::kNone) {
      return read;
    }
  }

  // Step 5: pass 3 and the counts.
  if (ComputePlaceCount(call) != 0) {
    if (const RunOnCallStatus started = ApplyGpuFunctionAndWaitOnFailure(
            SumFacesOfRange,
            ComputeLaunchSize(ComputePlaceCount(call)),
            gpu_call,
            status_record
        );
        started != RunOnCallStatus::kDone) {
      return started;
    }
    if (const RunOnCallStatus read = ReadOutcomeOfPass(gpu_call, kPassFaceSums, status_record, &record, answer);
        read != RunOnCallStatus::kDone || answer->failure.error != TransferError::kNone) {
      return read;
    }
    answer->face_count_from_particles = record.face_count_from_particles;
    answer->face_count_too_few_particles = record.face_count_too_few_particles;
  }
  if (const RunOnCallStatus freed = fields_on_gpu.Free(); freed != RunOnCallStatus::kDone) {
    return freed;
  }
  if (const RunOnCallStatus freed = counted_material_index_on_gpu.Free(); freed != RunOnCallStatus::kDone) {
    return freed;
  }
  return internal_force_on_gpu.Free();
}

RunOnCallStatus ReadParticlesToGridStackOnGpu(std::uint64_t* largest_bytes) {
  const std::array<cudaError_t, 6> errors = {
      ApplyLargerStack(ResetStatusRecord, largest_bytes),
      ApplyLargerStack(CheckValuesOfParticles, largest_bytes),
      ApplyLargerStack(SumWeightsOfParticles, largest_bytes),
      ApplyLargerStack(SumFacesOfRange, largest_bytes),
      ApplyLargerStack(WriteFailureOfParticle, largest_bytes),
      ApplyLargerStack(WriteFailureOfFace, largest_bytes),
  };
  for (const cudaError_t error : errors) {
    if (error != cudaSuccess) {
      return ToRunOnCallStatus(error);
    }
  }
  return RunOnCallStatus::kDone;
}

RunOnCallStatus ReserveParticlesToGridStackOnGpu(std::uint64_t bytes_per_thread) {
  // Steps: 1 the stack now  2 raise it  3 check what the driver gave
  // Step 1.
  std::size_t current_bytes = 0;
  if (const cudaError_t error = cudaDeviceGetLimit(&current_bytes, cudaLimitStackSize); error != cudaSuccess) {
    return ToRunOnCallStatus(error);
  }
  if (current_bytes >= bytes_per_thread) {
    return RunOnCallStatus::kDone;
  }
  // Step 2: the driver takes the memory now, so a GPU too full to hold it says so here.
  const cudaError_t set_error = cudaDeviceSetLimit(cudaLimitStackSize, static_cast<std::size_t>(bytes_per_thread));
  if (set_error == cudaErrorMemoryAllocation) {
    // Not a sticky error: reading it clears it, so the next GPU call does not report it again.
    static_cast<void>(cudaGetLastError());
    return RunOnCallStatus::kOutOfMemory;
  }
  if (set_error != cudaSuccess) {
    return ToRunOnCallStatus(set_error);
  }
  // Step 3: the driver may round the value; it must not be below what the functions need.
  std::size_t given_bytes = 0;
  if (const cudaError_t error = cudaDeviceGetLimit(&given_bytes, cudaLimitStackSize); error != cudaSuccess) {
    return ToRunOnCallStatus(error);
  }
  return given_bytes >= bytes_per_thread ? RunOnCallStatus::kDone : RunOnCallStatus::kCallFailed;
}

RunOnCallStatus ComputeParticlesToGridResidentThreadsOnGpu(std::uint64_t* resident_threads) {
  int device = 0;
  if (const cudaError_t error = cudaGetDevice(&device); error != cudaSuccess) {
    return ToRunOnCallStatus(error);
  }
  int threads_per_multiprocessor = 0;
  if (const cudaError_t error =
          cudaDeviceGetAttribute(&threads_per_multiprocessor, cudaDevAttrMaxThreadsPerMultiProcessor, device);
      error != cudaSuccess) {
    return ToRunOnCallStatus(error);
  }
  int multiprocessor_count = 0;
  if (const cudaError_t error = cudaDeviceGetAttribute(&multiprocessor_count, cudaDevAttrMultiProcessorCount, device);
      error != cudaSuccess) {
    return ToRunOnCallStatus(error);
  }
  *resident_threads =
      static_cast<std::uint64_t>(threads_per_multiprocessor) * static_cast<std::uint64_t>(multiprocessor_count);
  return RunOnCallStatus::kDone;
}

}  // namespace fluidity::transfer
