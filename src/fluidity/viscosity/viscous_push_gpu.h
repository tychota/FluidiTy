// The GPU half of the viscous push on the solids, private to viscosity/: the declarations of what
// viscosity/viscous_push_gpu.cu defines.
//
// Purpose: let viscosity/viscous_push_cpu.cc add the push of the liquid on each solid on arrays that live on the GPU
//   without including a CUDA header.
//
// Idea: the CPU half has checked the call and made a ViscosityPassCall of plain GPU pointers. The functions here are
//   its launches, thin grid-stride loops over the per-item steps of viscosity/viscous_push_steps.h, which a CPU test
//   runs over every thread of a launch in launch order and in reverse: one thread for each cell block adds its points
//   into its partials, and one thread for each of the six numbers of each solid takes the tree sum of that number's
//   partials in block order. Each thread writes only its own item and no floating-point atomic is used; the one atomic
//   is the integer minimum of the failure key in the buffers' status record. One more launch, given the smallest key,
//   lets one thread find that item's failure again and write it to the record, as viscosity/rate_points_gpu.h says.
//   This header is used only when GPU code is compiled in, so the CPU file names it only under
//   `#if defined(FLUIDITY_HAS_GPU)`.
//
// Stack: ptxas (-Xptxas=-v, release build, the build log of the CUDA container) gives each GPU function of
//   viscosity/viscous_push_gpu.cu a stack frame for each thread. kViscousPushStackBytes is the largest. The value
//   is 512, from the frame of the tree sum; the coordinator's CUDA check measures it, and the stack test of this file
//   fails when a function keeps more, which names the figure to put here. viscosity/viscosity_stack_gpu.h takes the
//   largest of the constants of the module's GPU files for the stack it reserves once at setup.
//
// Owns:    kViscousPushStackBytes, ReadViscousPushStackOnGpu, ApplyPushBlocksOnGpu, ApplyPushValuesOnGpu,
//          WritePushFailureOnGpu
// Uses:    RunOnCallStatus (base/run_on_call.h), ViscosityPassCall (viscosity/viscosity_pass_steps.h),
//          ViscosityStatusRecord (viscosity/viscosity_status_record.h)
// Used by: viscosity/viscous_push_cpu.cc, the GPU test of the push, and viscosity/viscous_push_gpu.cu, which defines
//          them
// Read:    docs/method-paper/fluidity-method.typ <sec-viscosity-coupled>

#pragma once

#include <cstdint>

#include "fluidity/base/run_on_call.h"
#include "fluidity/viscosity/viscosity_pass_steps.h"
#include "fluidity/viscosity/viscosity_status_record.h"

namespace fluidity::viscosity {

// The local bytes per thread that the stack paragraph of this file's header states: the largest local memory any GPU
// function of the push keeps. Bytes. 512 is the frame of math::TreeSumOf (64 doubles) that ComputeSolidPushValue
// takes; the coordinator's CUDA check measures it with ptxas, and the stack test of this file fails when a function
// keeps more.
inline constexpr std::uint64_t kViscousPushStackBytes = 512;

// Raises *largest_bytes to the local bytes per thread of every GPU function of the push that exceed it, as the driver
// reports them. Gives kDone, or the status of the first function the driver could not read.
RunOnCallStatus ReadViscousPushStackOnGpu(std::uint64_t* largest_bytes);

// Zeroes and fills the partials of every cell block of call.block_count (ApplyPushBlockAt) into `partials`, which holds
// block_count x call.solid_stride x 6 numbers, and offers the key of the first point of a block that is not finite.
// One launch. Does nothing for 0 blocks.
//
// Requires: the call's arrays are GPU memory of the current device; `record` is reset (kNoFailureKey).
RunOnCallStatus ApplyPushBlocksOnGpu(const ViscosityPassCall& call, double* partials, ViscosityStatusRecord* record);

// Writes the 6 x solid_count numbers of the push to `push_values` (ApplyPushValueAt) from the partials, and offers the
// key of a value that is not finite. One launch. Does nothing for 0 solids.
//
// Requires: as ApplyPushBlocksOnGpu, after it; `push_values` holds 6 x solid_count numbers on the GPU.
RunOnCallStatus ApplyPushValuesOnGpu(
    const ViscosityPassCall& call,
    const double* partials,
    double* push_values,
    std::uint32_t solid_count,
    ViscosityStatusRecord* record
);

// Lets one thread find again the failure of the item whose key is `failure_key` (FindPushFailureOfKey) and write it to
// `record`->failure.
RunOnCallStatus WritePushFailureOnGpu(
    const ViscosityPassCall& call,
    const double* partials,
    std::uint64_t failure_key,
    ViscosityStatusRecord* record
);

}  // namespace fluidity::viscosity
