// The GPU half of BuildRatePoints, private to viscosity/: the declarations of what viscosity/rate_points_gpu.cu
// defines.
//
// Purpose: let viscosity/rate_points_cpu.cc build the rate points on arrays that live on the GPU without including a
//   CUDA header.
//
// Idea: the CPU half has checked the call, copied what lives on the CPU (the solids, their slip lengths and the
//   ingredient viscosities) to GPU arrays, bound the buffers to the grid and made a RatePointBuildCall of plain GPU
//   pointers, and it chooses the order of the launches. The functions here are those launches, thin grid-stride loops
//   over the per-item steps of viscosity/rate_point_build_steps.h, which a CPU test runs over every thread of a launch
//   in launch order and in reverse: the viscosity of each cell, the count of each cell's points, the points of each
//   cell, the first point of each cell block, the scale of each rate point, the face each coefficient names and the
//   list by face. The scan between the counting and the writing, and the grouping by face, are base's
//   (ComputeExclusivePrefixSum, BuildGroupsByDestination), which run on the GPU and give the CPU's bytes. Every launch
//   reads the geometry through the GeometrySnapshotOnProcessor of the call (EdgeShearInputs::geometry) and a rate
//   point thread reads the positions of its fit through its grid::NearbyFaceList by index. No two threads write one
//   value and no floating-point atomic is used; the only atomic is the integer minimum of the failure key in the
//   buffers' status record. A failing item offers its key; one more launch, given the smallest key, lets one thread
//   find that item's failure again and write it to the record, as pressure/carried_pressure_gpu.h says.
//   This header is used only when GPU code is compiled in, so the CPU file names it only under
//   `#if defined(FLUIDITY_HAS_GPU)`. It uses the C++20 subset and includes no CPU-only header.
//
// Stack: ptxas (-Xptxas=-v, release build, the build log of the CUDA container) gives each GPU function of
//   viscosity/rate_points_gpu.cu a stack frame for each thread. kRatePointStackBytes is the largest. The first value
//   below is an estimate from the sizes of the per-cell arrays that one thread holds (CellShearPoints 1,640 bytes,
//   CellFittedPoints 608, CellAxisFits 3,248 and their callers' temporaries, about 6.2 KB in the count, write and
//   failure functions); the coordinator's CUDA check reads the measured frames and a wrong value is fixed there.
//   It is above the driver's default stack of 1,024 bytes, so the stack of the viscosity module is reserved once at
//   setup (the pattern of pressure/pressure_stack_gpu.h), and a launch never has to grow it.
//
// Owns:    kRatePointStackBytes, ReadRatePointStackOnGpu, ResetRatePointStatusOnGpu, ApplyCellViscosityOnGpu,
//          CountPointsOnGpu, WritePointsOnGpu, WriteFirstPointOfBlockOnGpu, ScaleCoefficientsOnGpu,
//          WriteGroupingDestinationOnGpu, WritePointUsesOnGpu, WriteRatePointFailureOnGpu
// Uses:    RunOnCallStatus (base/run_on_call.h), RatePointBuildCall (viscosity/rate_point_build_steps.h),
//          ViscosityStatusRecord (viscosity/viscosity_status_record.h)
// Used by: viscosity/rate_points_cpu.cc, the GPU test of the rate points, and viscosity/rate_points_gpu.cu, which
//          defines them
// Read:    docs/method-paper/fluidity-method.typ <sec-viscosity-rate-points>

#pragma once

#include <cstdint>

#include "fluidity/base/run_on_call.h"
#include "fluidity/viscosity/rate_point_build_steps.h"
#include "fluidity/viscosity/viscosity_status_record.h"

namespace fluidity::viscosity {

// The local bytes per thread that the stack paragraph of this file's header states, and that the GPU test pins: the
// largest local memory any GPU function of the rate point build may keep. Bytes. A first estimate, not yet measured by
// ptxas: the CUDA check measures it.
inline constexpr std::uint64_t kRatePointStackBytes = 6400;

// Raises *largest_bytes to the most local memory per thread that any GPU function of the rate point build keeps, as
// the compiler sized it (cudaFuncGetAttributes, localSizeBytes).
// Requires: largest_bytes is not null. Fails: kCallFailed  a query failed; every read runs before any error is
// checked, so *largest_bytes is then raised by every read that succeeded
RunOnCallStatus ReadRatePointStackOnGpu(std::uint64_t* largest_bytes);

// Sets the status record to no failure and an empty failure. One thread. `record` is a GPU pointer.
RunOnCallStatus ResetRatePointStatusOnGpu(ViscosityStatusRecord* record);

// Writes cell_viscosity for every cell place of the call's range, and offers the key of a failing cell to `record`.
// Every launch below needs the arrays of `call` on the GPU and its range of whole cell blocks; a range of no cell
// launches nothing. Fails (all of them): kCallFailed  a launch did not start; the launch's own error is read by the
// next call that waits for the GPU.
RunOnCallStatus ApplyCellViscosityOnGpu(const RatePointBuildCall& call, ViscosityStatusRecord* record);

// The count pass: stores the number of rate points and coefficients of every cell of the range in
// first_point_of_cell and first_coefficient_of_cell (entries 0 to cells - 1), and offers the keys of the edge shear
// and fitted failures. Needs cell_viscosity written.
RunOnCallStatus CountPointsOnGpu(const RatePointBuildCall& call, ViscosityStatusRecord* record);

// The write pass: writes the points and coefficients of every cell of the range at the places the scan gave
// (first_point_of_cell and first_coefficient_of_cell as prefix sums over the range's cells, entry cells holding the
// totals), and offers the key of a cell with no room or a failing stretch point.
RunOnCallStatus WritePointsOnGpu(const RatePointBuildCall& call, ViscosityStatusRecord* record);

// Writes first_point_of_block for blocks 0 to grid_block_count of the grid. Needs the scan.
RunOnCallStatus WriteFirstPointOfBlockOnGpu(const RatePointBuildCall& call, std::uint32_t grid_block_count);

// Scales the coefficients of rate points 0 to point_count - 1, and offers the key of a point whose scaled coefficient
// is not finite.
RunOnCallStatus
ScaleCoefficientsOnGpu(const RatePointBuildCall& call, std::uint32_t point_count, ViscosityStatusRecord* record);

// Writes grouping_destination for coefficients 0 to coefficient_count - 1: the face place each names.
RunOnCallStatus WriteGroupingDestinationOnGpu(const RatePointBuildCall& call, std::uint32_t coefficient_count);

// Writes the list by face, point_uses, for uses 0 to coefficient_count - 1, from grouping_item_order. Needs the
// grouping and the scale; point_count above 0.
RunOnCallStatus
WritePointUsesOnGpu(const RatePointBuildCall& call, std::uint32_t point_count, std::uint32_t coefficient_count);

// Lets one thread find again the failure of the item whose key is `failure_key` and write it to record->failure.
// `point_count` is the number of rate points the scan counted. The failure is kInternalFault when no item holds the
// key.
RunOnCallStatus WriteRatePointFailureOnGpu(
    const RatePointBuildCall& call,
    std::uint32_t point_count,
    std::uint64_t failure_key,
    ViscosityStatusRecord* record
);

}  // namespace fluidity::viscosity
