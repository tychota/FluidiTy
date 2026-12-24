// The GPU half of the viscosity passes and of the power lost, private to viscosity/: the functions declared in
// viscosity/viscosity_passes_gpu.h.
//
// Thin grid-stride loops over the per-item functions of viscosity/viscosity_pass_steps.h, which a CPU test runs over
// every thread of a launch in launch order and in reverse. Each thread reads arrays that the earlier launches wrote and
// no thread of its launch writes, and writes only the place its item names: its rate point's scaled rate, its face
// place's momentum or its block's power partial. The one operation between threads is the integer atomic minimum of the
// failure key in the status record, so the values and the failure do not depend on the order of the threads. No
// floating-point value is summed between threads: the partial of a block is one thread's running sum, and the total of
// the partials is base's fixed tree. Every launch runs on the default stream, so each sees the writes of the one before
// it. Launches and statuses go through base/gpu_launch.cuh.
//
// Rounding: the steps are the CPU's code compiled for the GPU with --fmad=false (no fused multiply-add), as the CPU
// builds forbid contraction, so the values are the CPU's bytes. The GPU test compares each value with the CPU's at
// 1e-15 + 1e-13 |value| (design 06 section 6) in case a build contracts.
//
// Stack: the frame of each GPU function is stated in viscosity/viscosity_passes_gpu.h, as ptxas measures it.
// Read: docs/method-paper/fluidity-method.typ <sec-viscosity-solve>

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>

#include "fluidity/base/gpu_launch.cuh"
#include "fluidity/base/run_on_call.h"
#include "fluidity/viscosity/viscosity_pass_steps.h"
#include "fluidity/viscosity/viscosity_passes_gpu.h"
#include "fluidity/viscosity/viscosity_status_record.h"

namespace fluidity::viscosity {
namespace {

// The point pass: one thread for each rate point writes its scaled rate and offers the key of one that is not finite.
__global__ void ApplyPointRatesOfPoints(const ViscosityPassCall call, ViscosityStatusRecord* record) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.point_count; item += stride.item_step) {
    const auto point_index = static_cast<std::uint32_t>(item);
    if (!ApplyPointRateAt(call, point_index)) {
      atomicMin(ToAtomicUint64(&record->failure_key), ComputePointRateFailureKey(point_index));
    }
  }
}

// The face pass: one thread for each face place writes its momentum and offers the key of one that is not finite.
__global__ void ApplyFaceMomentumOfFaces(const ViscosityPassCall call, ViscosityStatusRecord* record) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.face_place_count; item += stride.item_step) {
    const auto face_place = static_cast<std::uint32_t>(item);
    if (!ApplyFaceMomentumAt(call, face_place)) {
      atomicMin(ToAtomicUint64(&record->failure_key), ComputeFaceMomentumFailureKey(face_place));
    }
  }
}

// The partials of the free solids' matrix rows: one thread for each (cell block, free solid) pair writes its six
// numbers.
__global__ void ApplySolidPartialsOfPairs(const ViscosityPassCall call) {
  const GridStride stride = ComputeGridStride();
  const std::uint64_t pair_count = std::uint64_t{call.block_count} * call.free_solid_count;
  for (std::size_t item = stride.first_item; item < pair_count; item += stride.item_step) {
    const auto block = static_cast<std::uint32_t>(item / call.free_solid_count);
    const auto free_solid = static_cast<std::uint32_t>(item % call.free_solid_count);
    ApplySolidPartialAt(call, block, free_solid);
  }
}

// The record pass: one thread for each near face and each of the six values of each free solid writes its momentum and
// offers the key of one that is not finite.
__global__ void
ApplyRecordMomentumOfRecords(const ViscosityPassCall call, std::uint32_t thread_count, ViscosityStatusRecord* record) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < thread_count; item += stride.item_step) {
    const auto thread = static_cast<std::uint32_t>(item);
    if (!ApplyRecordMomentumAt(call, thread)) {
      atomicMin(ToAtomicUint64(&record->failure_key), ComputeRecordMomentumFailureKey(call, thread));
    }
  }
}

// The power partials: one thread for each cell block writes the running sum of its points' powers.
__global__ void ApplyPowerPartialsOfBlocks(const ViscosityPassCall call) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < call.block_count; item += stride.item_step) {
    ApplyPowerPartialAt(call, static_cast<std::uint32_t>(item));
  }
}

// The failure of the item whose key is `failure_key`: one thread finds it again and writes it to the record.
__global__ void
WriteFailureOfKey(const ViscosityPassCall call, std::uint64_t failure_key, ViscosityStatusRecord* record) {
  record->failure = FindPassFailureOfKey(call, failure_key);
}

}  // namespace

RunOnCallStatus ApplyPointRatesOnGpu(const ViscosityPassCall& call, ViscosityStatusRecord* record) {
  if (call.point_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(ApplyPointRatesOfPoints, ComputeLaunchSize(call.point_count), call, record);
}

RunOnCallStatus ApplyFaceMomentumOnGpu(const ViscosityPassCall& call, ViscosityStatusRecord* record) {
  if (call.face_place_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(
      ApplyFaceMomentumOfFaces,
      ComputeLaunchSize(call.face_place_count),
      call,
      record
  );
}

RunOnCallStatus ApplySolidPartialsOnGpu(const ViscosityPassCall& call) {
  const std::uint64_t pair_count = std::uint64_t{call.block_count} * call.free_solid_count;
  if (pair_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(ApplySolidPartialsOfPairs, ComputeLaunchSize(pair_count), call);
}

RunOnCallStatus ApplyRecordMomentumOnGpu(const ViscosityPassCall& call, ViscosityStatusRecord* record) {
  const std::uint32_t thread_count = call.material_face_count + (6U * call.free_solid_count);
  if (thread_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(
      ApplyRecordMomentumOfRecords,
      ComputeLaunchSize(thread_count),
      call,
      thread_count,
      record
  );
}

RunOnCallStatus ApplyPowerPartialsOnGpu(const ViscosityPassCall& call) {
  if (call.block_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(ApplyPowerPartialsOfBlocks, ComputeLaunchSize(call.block_count), call);
}

RunOnCallStatus
WritePassFailureOnGpu(const ViscosityPassCall& call, std::uint64_t failure_key, ViscosityStatusRecord* record) {
  return ApplyGpuFunctionAndWaitOnFailure(WriteFailureOfKey, kOneThread, call, failure_key, record);
}

RunOnCallStatus ReadViscosityPassStackOnGpu(std::uint64_t* largest_bytes) {
  const std::array<cudaError_t, 6> errors = {
      ApplyLargerStack(ApplyPointRatesOfPoints, largest_bytes),
      ApplyLargerStack(ApplyFaceMomentumOfFaces, largest_bytes),
      ApplyLargerStack(ApplySolidPartialsOfPairs, largest_bytes),
      ApplyLargerStack(ApplyRecordMomentumOfRecords, largest_bytes),
      ApplyLargerStack(ApplyPowerPartialsOfBlocks, largest_bytes),
      ApplyLargerStack(WriteFailureOfKey, largest_bytes),
  };
  for (const cudaError_t error : errors) {
    if (error != cudaSuccess) {
      return ToRunOnCallStatus(error);
    }
  }
  return RunOnCallStatus::kDone;
}

}  // namespace fluidity::viscosity
