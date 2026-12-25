// The GPU half of the viscosity passes and of the power lost, private to viscosity/: the declarations of what
// viscosity/viscosity_passes_gpu.cu defines.
//
// Purpose: let viscosity/viscosity_passes_cpu.cc run the point pass, the face pass and the power partials on arrays
//   that live on the GPU without including a CUDA header.
//
// Idea: the CPU half has checked the call, bound every array to one grid and made a ViscosityPassCall of plain GPU
//   pointers, and it chooses the order of the launches. The functions here are those launches, thin grid-stride loops
//   over the per-item steps of viscosity/viscosity_pass_steps.h, which a CPU test runs over every thread of a launch in
//   launch order and in reverse: the scaled rate of each rate point, the momentum of each face place and the power
//   partial of each cell block. Each thread writes only its own item, no sum crosses threads and no floating-point
//   atomic is used; the one atomic is the integer minimum of the failure key in the buffers' status record. A failing
//   item offers its key; one more launch, given the smallest key, lets one thread find that item's failure again and
//   write it to the record, as viscosity/rate_points_gpu.h says. The total of the power partials is base's
//   ComputeTreeSum, which adds the partials in the fixed tree on the GPU. This header is used only when GPU code is
//   compiled in, so the CPU file names it only under `#if defined(FLUIDITY_HAS_GPU)`. It uses the C++20 subset and
//   includes no CPU-only header.
//
// Stack: ptxas (-Xptxas=-v, release build, the build log of the CUDA container) gives each GPU function of
//   viscosity/viscosity_passes_gpu.cu a stack frame for each thread. kViscosityPassStackBytes is the largest. Measured
//   on the preset's three architectures (sm_86, sm_89, sm_120): ApplyRecordMomentumOfRecords, the tree sum of the
//   record momentum, keeps 512 bytes and no spill; every other function keeps 0 bytes. That is below the driver's
//   default stack of 1,024 bytes, and viscosity/viscosity_stack_gpu.h takes the largest of the constants of the
//   module's GPU files for the stack it reserves once at setup.
//
// Owns:    kViscosityPassStackBytes, ReadViscosityPassStackOnGpu, ApplyPointRatesOnGpu, ApplyFaceMomentumOnGpu,
//          ApplySolidPartialsOnGpu, ApplyRecordMomentumOnGpu, ApplyPowerPartialsOnGpu, WritePassFailureOnGpu
// Uses:    RunOnCallStatus (base/run_on_call.h), ViscosityPassCall (viscosity/viscosity_pass_steps.h),
//          ViscosityStatusRecord (viscosity/viscosity_status_record.h)
// Used by: viscosity/viscosity_passes_cpu.cc, the GPU test of the passes, and viscosity/viscosity_passes_gpu.cu, which
//          defines them
// Read:    docs/method-paper/fluidity-method.typ <sec-viscosity-solve>

#pragma once

#include <cstdint>

#include "fluidity/base/run_on_call.h"
#include "fluidity/viscosity/viscosity_pass_steps.h"
#include "fluidity/viscosity/viscosity_status_record.h"

namespace fluidity::viscosity {

// The local bytes per thread that the stack paragraph of this file's header states, and that the GPU test pins: the
// largest local memory any GPU function of the passes keeps. Bytes. Measured: ptxas (-Xptxas=-v) gave 512 for
// ApplyRecordMomentumOfRecords (the tree sum of the record momentum) and 0 for every other function of
// viscosity_passes_gpu.cu, on sm_86, sm_89 and sm_120.
inline constexpr std::uint64_t kViscosityPassStackBytes = 512;

// Raises *largest_bytes to the most local memory per thread that any GPU function of the passes keeps, as the compiler
// sized it (cudaFuncGetAttributes, localSizeBytes).
// Requires: largest_bytes is not null. Fails: kCallFailed  a query failed; every read runs before any error is
// checked, so *largest_bytes is then raised by every read that succeeded
RunOnCallStatus ReadViscosityPassStackOnGpu(std::uint64_t* largest_bytes);

// Writes point_rate for rate points 0 to call.point_count - 1 (the point pass), and offers the key of a point whose
// scaled rate is not finite to `record`. Launches nothing for a count of 0.
// Requires: the arrays of `call` and `record` are GPU pointers; the status record holds no failure from an earlier call
//   (ResetRatePointStatusOnGpu).
// Fails: kCallFailed  the launch did not start; the launch's own error is read by the next call that waits for the GPU.
RunOnCallStatus ApplyPointRatesOnGpu(const ViscosityPassCall& call, ViscosityStatusRecord* record);

// Writes momentum for face places 0 to call.face_place_count - 1 (the face pass), and offers the key of a face whose
// momentum is not finite. Needs point_rate written. Launches nothing for a count of 0. Fails and Requires as
// ApplyPointRatesOnGpu.
RunOnCallStatus ApplyFaceMomentumOnGpu(const ViscosityPassCall& call, ViscosityStatusRecord* record);

// Writes the six partials of every (cell block, free solid) pair into call.solid_partials (ApplySolidPartialAt). Needs
// point_rate written. Launches nothing when the call has no free solid. Fails as ApplyPointRatesOnGpu.
RunOnCallStatus ApplySolidPartialsOnGpu(const ViscosityPassCall& call);

// Writes the momentum of every near face and of the six values of every free solid (ApplyRecordMomentumAt), and offers
// the key of one that is not finite to `record`. Needs point_rate and, for the free solids, the partials written.
// Launches nothing when the call has neither. Fails and Requires as ApplyPointRatesOnGpu.
RunOnCallStatus ApplyRecordMomentumOnGpu(const ViscosityPassCall& call, ViscosityStatusRecord* record);

// Writes block_power for cell blocks 0 to call.block_count - 1: the power partial of each block. Launches nothing for
// a count of 0. Fails as ApplyPointRatesOnGpu.
RunOnCallStatus ApplyPowerPartialsOnGpu(const ViscosityPassCall& call);

// Lets one thread find again the failure of the item whose key is `failure_key` (FindPassFailureOfKey) and write it to
// record->failure. The failure is kInternalFault when no item holds the key. Needs point_rate and momentum as the
// passes wrote them. Fails as ApplyPointRatesOnGpu.
RunOnCallStatus
WritePassFailureOnGpu(const ViscosityPassCall& call, std::uint64_t failure_key, ViscosityStatusRecord* record);

}  // namespace fluidity::viscosity
