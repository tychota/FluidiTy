// The GPU half of BuildRatePoints, private to viscosity/: the functions declared in viscosity/rate_points_gpu.h.
//
// Thin grid-stride loops over the per-item functions of viscosity/rate_point_build_steps.h, which a CPU test runs over
// every thread of a launch in launch order and in reverse. Each thread reads the arrays of the call, which the earlier
// launches wrote and no thread of this launch writes, and writes only the places its item names: its cell place of
// cell_viscosity, its entries of the two counts, the places the scan gave its cell, its block's first point, its rate
// point's coefficients, its coefficient's face or its use of the list by face. The one operation between threads is the
// integer atomic minimum of the failure key in the status record, so the values and the failure do not depend on the
// order of the threads. No floating-point value is summed between threads. Every launch runs on the default stream, so
// each sees the writes of the one before it. Launches and statuses go through base/gpu_launch.cuh.
//
// Rounding: the steps are the CPU's code compiled for the GPU with --fmad=false (no fused multiply-add), as the CPU
// builds forbid contraction, so the points are the CPU's bytes. The GPU test compares each coefficient and weight
// with the CPU's at 1e-15 + 1e-13 |value| (design 06 section 6) in case a build contracts, and the integers and the
// orders exactly.
//
// Stack: the frame of each GPU function is stated in viscosity/rate_points_gpu.h, as ptxas measures it.
// Read: docs/method-paper/fluidity-method.typ <sec-viscosity-rate-points>

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>

#include "fluidity/base/gpu_launch.cuh"
#include "fluidity/base/run_on_call.h"
#include "fluidity/viscosity/rate_point_build_steps.h"
#include "fluidity/viscosity/rate_points_gpu.h"
#include "fluidity/viscosity/viscosity_error.h"
#include "fluidity/viscosity/viscosity_status_record.h"

namespace fluidity::viscosity {
namespace {

// The status record starts a call at no failure and an empty failure. One thread.
__global__ void ResetStatus(ViscosityStatusRecord* record) {
  *record = ViscosityStatusRecord{};
}

// The viscosity of each cell place of the range: one thread for each, which offers the key of a failing cell.
__global__ void
ApplyCellViscosityOfRange(const RatePointBuildCall call, std::uint32_t item_count, ViscosityStatusRecord* record) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < item_count; item += stride.item_step) {
    const auto cell_item = static_cast<std::uint32_t>(item);
    const RatePointItemResult result = ApplyCellViscosityAt(call, cell_item);
    if (result.error != ViscosityError::kNone) {
      atomicMin(ToAtomicUint64(&record->failure_key), ComputeCellViscosityFailureKey(call, cell_item));
    }
  }
}

// The count pass: one thread for each cell place of the range stores its counts and offers the key of an edge shear
// failure and of a fitted failure.
__global__ void
CountPointsOfRange(const RatePointBuildCall call, std::uint32_t item_count, ViscosityStatusRecord* record) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < item_count; item += stride.item_step) {
    const auto cell_item = static_cast<std::uint32_t>(item);
    const CellBuildFailures failures = ApplyPointCountsOfCellAt(call, cell_item);
    if (failures.shear.error != ViscosityError::kNone) {
      atomicMin(ToAtomicUint64(&record->failure_key), ComputeEdgeShearFailureKey(call, cell_item));
    }
    if (failures.fitted.error != ViscosityError::kNone) {
      atomicMin(ToAtomicUint64(&record->failure_key), ComputeFittedShearFailureKey(call, cell_item));
    }
  }
}

// The write pass: one thread for each cell place of the range writes its points and offers the key of a failure.
__global__ void
WritePointsOfRange(const RatePointBuildCall call, std::uint32_t item_count, ViscosityStatusRecord* record) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < item_count; item += stride.item_step) {
    const auto cell_item = static_cast<std::uint32_t>(item);
    const CellPointsResult outcome = WritePointsOfCellAt(call, cell_item);
    if (outcome.item.error != ViscosityError::kNone) {
      atomicMin(ToAtomicUint64(&record->failure_key), ComputeCellPointsFailureKey(call, cell_item, outcome.detail));
    }
  }
}

// The first point of each block of the grid, and the total after the last: one thread for each entry.
__global__ void WriteFirstPointOfBlocks(const RatePointBuildCall call, std::uint32_t entry_count) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t entry = stride.first_item; entry < entry_count; entry += stride.item_step) {
    ApplyFirstPointOfBlockAt(call, static_cast<std::uint32_t>(entry));
  }
}

// The scale of each rate point: one thread for each, which offers the key of a point that fails.
__global__ void
ScaleCoefficientsOfPoints(const RatePointBuildCall call, std::uint32_t point_count, ViscosityStatusRecord* record) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < point_count; item += stride.item_step) {
    const auto point_index = static_cast<std::uint32_t>(item);
    const RatePointItemResult result = ApplyCoefficientScaleAt(call, point_index);
    if (result.error != ViscosityError::kNone) {
      atomicMin(ToAtomicUint64(&record->failure_key), ComputeCoefficientScaleFailureKey(point_index));
    }
  }
}

// The face each coefficient names, for the grouping: one thread for each coefficient.
__global__ void WriteGroupingDestinations(const RatePointBuildCall call, std::uint32_t coefficient_count) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < coefficient_count; item += stride.item_step) {
    ApplyGroupingDestinationAt(call, static_cast<std::uint32_t>(item));
  }
}

// The list by face: one thread for each use.
__global__ void WritePointUses(const RatePointBuildCall call, std::uint32_t point_count, std::uint32_t use_count) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < use_count; item += stride.item_step) {
    ApplyPointUseAt(call, point_count, static_cast<std::uint32_t>(item));
  }
}

// The record of each near face of the call: one thread for each.
__global__ void WriteMaterialFaceRecords(const RatePointBuildCall call, std::uint32_t face_count) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < face_count; item += stride.item_step) {
    ApplyMaterialFaceRecordAt(call, static_cast<std::uint32_t>(item));
  }
}

// The record of each free solid of the call: one thread for each.
__global__ void WriteFreeSolidRecords(const RatePointBuildCall call, std::uint32_t free_solid_count) {
  const GridStride stride = ComputeGridStride();
  for (std::size_t item = stride.first_item; item < free_solid_count; item += stride.item_step) {
    ApplyFreeSolidRecordAt(call, static_cast<std::uint32_t>(item));
  }
}

// The failure of the item whose key is `failure_key`: one thread finds it again and writes it to the record.
__global__ void WriteFailureOfKey(
    const RatePointBuildCall call,
    std::uint32_t point_count,
    std::uint64_t failure_key,
    ViscosityStatusRecord* record
) {
  record->failure = FindRatePointFailureOfKey(call, point_count, failure_key);
}

}  // namespace

RunOnCallStatus ResetRatePointStatusOnGpu(ViscosityStatusRecord* record) {
  return ApplyGpuFunctionAndWaitOnFailure(ResetStatus, kOneThread, record);
}

RunOnCallStatus ApplyCellViscosityOnGpu(const RatePointBuildCall& call, ViscosityStatusRecord* record) {
  const std::uint32_t item_count = ComputeRangeCellCount(call);
  if (item_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(
      ApplyCellViscosityOfRange,
      ComputeLaunchSize(item_count),
      call,
      item_count,
      record
  );
}

RunOnCallStatus CountPointsOnGpu(const RatePointBuildCall& call, ViscosityStatusRecord* record) {
  const std::uint32_t item_count = ComputeRangeCellCount(call);
  if (item_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(CountPointsOfRange, ComputeLaunchSize(item_count), call, item_count, record);
}

RunOnCallStatus WritePointsOnGpu(const RatePointBuildCall& call, ViscosityStatusRecord* record) {
  const std::uint32_t item_count = ComputeRangeCellCount(call);
  if (item_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(WritePointsOfRange, ComputeLaunchSize(item_count), call, item_count, record);
}

RunOnCallStatus WriteFirstPointOfBlockOnGpu(const RatePointBuildCall& call, std::uint32_t grid_block_count) {
  const std::uint32_t entry_count = grid_block_count + 1;
  return ApplyGpuFunctionAndWaitOnFailure(WriteFirstPointOfBlocks, ComputeLaunchSize(entry_count), call, entry_count);
}

RunOnCallStatus
ScaleCoefficientsOnGpu(const RatePointBuildCall& call, std::uint32_t point_count, ViscosityStatusRecord* record) {
  if (point_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(
      ScaleCoefficientsOfPoints,
      ComputeLaunchSize(point_count),
      call,
      point_count,
      record
  );
}

RunOnCallStatus WriteGroupingDestinationOnGpu(const RatePointBuildCall& call, std::uint32_t coefficient_count) {
  if (coefficient_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(
      WriteGroupingDestinations,
      ComputeLaunchSize(coefficient_count),
      call,
      coefficient_count
  );
}

RunOnCallStatus
WritePointUsesOnGpu(const RatePointBuildCall& call, std::uint32_t point_count, std::uint32_t coefficient_count) {
  if (coefficient_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(
      WritePointUses,
      ComputeLaunchSize(coefficient_count),
      call,
      point_count,
      coefficient_count
  );
}

RunOnCallStatus WriteRatePointFailureOnGpu(
    const RatePointBuildCall& call,
    std::uint32_t point_count,
    std::uint64_t failure_key,
    ViscosityStatusRecord* record
) {
  return ApplyGpuFunctionAndWaitOnFailure(WriteFailureOfKey, kOneThread, call, point_count, failure_key, record);
}

RunOnCallStatus WriteMaterialFaceRecordsOnGpu(const RatePointBuildCall& call, std::uint32_t face_count) {
  if (face_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(WriteMaterialFaceRecords, ComputeLaunchSize(face_count), call, face_count);
}

RunOnCallStatus WriteFreeSolidRecordsOnGpu(const RatePointBuildCall& call, std::uint32_t free_solid_count) {
  if (free_solid_count == 0) {
    return RunOnCallStatus::kDone;
  }
  return ApplyGpuFunctionAndWaitOnFailure(
      WriteFreeSolidRecords,
      ComputeLaunchSize(free_solid_count),
      call,
      free_solid_count
  );
}

RunOnCallStatus ReadRatePointStackOnGpu(std::uint64_t* largest_bytes) {
  const std::array<cudaError_t, 11> errors = {
      ApplyLargerStack(ResetStatus, largest_bytes),
      ApplyLargerStack(ApplyCellViscosityOfRange, largest_bytes),
      ApplyLargerStack(CountPointsOfRange, largest_bytes),
      ApplyLargerStack(WritePointsOfRange, largest_bytes),
      ApplyLargerStack(WriteFirstPointOfBlocks, largest_bytes),
      ApplyLargerStack(ScaleCoefficientsOfPoints, largest_bytes),
      ApplyLargerStack(WriteGroupingDestinations, largest_bytes),
      ApplyLargerStack(WritePointUses, largest_bytes),
      ApplyLargerStack(WriteFailureOfKey, largest_bytes),
      ApplyLargerStack(WriteMaterialFaceRecords, largest_bytes),
      ApplyLargerStack(WriteFreeSolidRecords, largest_bytes),
  };
  for (const cudaError_t error : errors) {
    if (error != cudaSuccess) {
      return ToRunOnCallStatus(error);
    }
  }
  return RunOnCallStatus::kDone;
}

}  // namespace fluidity::viscosity
