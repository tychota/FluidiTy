// The GPU half of the two grid snapshot stages, private to transfer/: the declarations of what
// transfer/grid_snapshot_gpu.cu defines.
//
// Purpose: let transfer/grid_snapshot_cpu.cc run the copy pass and the fill pass of SaveGridBeforeForces and
//   SaveGridAfterPressure on the GPU without including a CUDA header.
//
// Idea: the CPU half has checked the call and found that every array lives on the GPU. The function here is the
//   launches: one thread for each face place of the grid in the copy pass, one thread for each plate side of each face
//   place of the range in the fill pass, each a thin loop over a per-item function of transfer/grid_snapshot_steps.h.
//   Each thread writes only its own place's values, or its own side's entries. The first failure is kept with an
//   integer atomic minimum of its failure key in the status record, so it does not depend on the order of the threads;
//   no floating-point atomic is used. Only the status record comes back, with one failure when the fill pass failed:
//   the thread that holds the failing item writes it to a one-entry buffer that is read once, on that path only. This
//   header is used only when GPU code is compiled in, so the CPU file names it only under `#if
//   defined(FLUIDITY_HAS_GPU)`. It uses the C++20 subset and includes no CPU-only header.
//
// Stack: ptxas (-Xptxas=-v, release build, the build log of the CUDA container, CUDA 13.4.1) gave the GPU functions of
//   transfer/grid_snapshot_gpu.cu these stack frames, in bytes for each thread (sm_86 and sm_89, then sm_120 when it
//   differs): FillSidesOfRange (the fill pass) 2,992 (3,168 on sm_120), WriteFailureOfFill 2,992 (3,264 on sm_120),
//   SaveFaceValuesOfGrid (the copy pass) 0 and ResetStatusRecord 0. A fill thread keeps the most: the fit's sums and
//   the face search of ComputeFill. kGridSnapshotStackBytes is the largest, 3,264 bytes per thread, more than the
//   driver's default stack of 1,024 bytes and less than kParticlesToGridStackBytes and kGridToParticlesStackBytes, so
//   the stack that BuildTransferBuffers reserves (the largest figure of the four transfer stages, read from the
//   compiled functions) and the entry of BuildTransferStackEstimate cover it.
//
// Owns:    GridSnapshotOnGpu, kGridSnapshotStackBytes, ReadGridSnapshotStackOnGpu
// Uses:    RunOnCallStatus (base/run_on_call.h), GridSnapshotCall (transfer/grid_snapshot_steps.h), TransferFailure
//          (transfer/transfer_error.h), TransferStatusRecord (transfer/transfer_status_record.h)
// Used by: transfer/grid_snapshot_cpu.cc, the GPU test of the snapshot stages, and transfer/grid_snapshot_gpu.cu, which
//          defines them
// Read:    docs/method-paper/fluidity-method.typ <sec-transfer>

#pragma once

#include <cstdint>

#include "fluidity/base/run_on_call.h"
#include "fluidity/transfer/grid_snapshot_steps.h"
#include "fluidity/transfer/transfer_error.h"
#include "fluidity/transfer/transfer_status_record.h"

namespace fluidity::transfer {

// Runs the copy pass and the fill pass of a snapshot stage on the GPU and tells what they found.
//
// Method: 1 One thread sets *status_record to no failure and zero counts. 2 Copy pass: one thread for each face place
//   of every block of call.tables runs ApplyFaceCopyAt. 3 Fill pass, after the copy pass: one thread for each fill item
//   of call.blocks runs ApplyFillAt and offers a failure to the status record with an integer atomic minimum of its key
//   (ComputeFillFailureKey). 4 The GPU half waits for the GPU and reads the record; when the fill pass failed, one more
//   launch lets the thread that holds the smallest key write its failure to a one-entry buffer, which is read. A pass
//   with no item is skipped. An integer minimum gives the same value in every order of the threads.
// Requires: every pointer of `call` is GPU memory of the grid the tables belong to; call.blocks lies inside the grid's
//   blocks; status_record is GPU memory of one entry.
// Returns kDone when *failure holds the outcome (a failure of the fill pass is an outcome, not a failed call; error
// kNone when there is none), kOutOfMemory when the failure buffer could not be allocated, kCallFailed when a launch or
// a copy failed. *failure is unspecified unless the status is kDone.
RunOnCallStatus
GridSnapshotOnGpu(const GridSnapshotCall& call, TransferStatusRecord* status_record, TransferFailure* failure);

// The local bytes per thread that the stack paragraph of this file's header states, and that the GPU test pins: the
// largest local memory any GPU function of GridSnapshotOnGpu may keep. Bytes.
inline constexpr std::uint64_t kGridSnapshotStackBytes = 3264;

// Raises *largest_bytes to the most local memory per thread that any GPU function of GridSnapshotOnGpu keeps, as the
// compiler sized it (cudaFuncGetAttributes, localSizeBytes): the status reset, the two passes and the failure write.
// Requires: largest_bytes is not null.
// Fails: kCallFailed  a query failed; all four reads run before any error is checked, so *largest_bytes is then raised
//        by every read that succeeded, including those after the failing one
RunOnCallStatus ReadGridSnapshotStackOnGpu(std::uint64_t* largest_bytes);

}  // namespace fluidity::transfer
