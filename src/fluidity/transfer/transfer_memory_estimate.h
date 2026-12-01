// The memory estimate of the transfer module: every array its builders take from the run's memory.
//
// Purpose: let the step add up the memory of transfer and reserve it before any buffer exists.
//
// Idea: each array is one entry, listed in the order the builders take their pieces, so ComputeRunMemoryBytes of the
//   estimate equals the bytes the builders hand out. The figures are sizeof of each stored element. Per cell block,
//   with 240 face places and 64 cell places: GridFromParticles 61 x 240, a snapshot before forces 67 x 240, a snapshot
//   after pressure 115 x 240 (67 x 240 for a set no solve writes), CellsFromParticles (24 + 8 I) x 64 for I
//   ingredients: 59,856 + 512 I bytes for a set a solve writes. The working buffers cost 168 bytes per particle.
//   SolidsAtFaces and GridAtParticle are not here: the step's two SolidsAtFaces (start and end) are counted by
//   solids::BuildSolidsMemoryEstimate (design 08, GPU layout; design 10), and GridAtParticle belongs to the step.
//
// Words:
//   memory estimate  the list of entries of a module or a run: every array it will allocate
//   set              the materials that share one grid velocity (transfer/material_set.h)
// Owns:    BuildTransferMemoryEstimate, BuildTransferStackEstimate
// Uses:    CPU-only guard (base/cpu_only.h), MemoryEstimateEntry (base/memory_count.h), RunOn (base/run_on.h),
//          TransferFailure (transfer/transfer_error.h), CheckCanRunOn and the GPU half's stack readers
//          (transfer/particles_to_grid_gpu.h)
// Used by: the step's run plan. BuildTransferBuffers and the builders of transfer_arrays.h hand out the same bytes;
//          their tests compare the two
// Read:    docs/method-paper/fluidity-method.typ <sec-memory-estimate>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <cstddef>
#include <cstdint>
#include <expected>
#include <vector>

#include "fluidity/base/memory_count.h"
#include "fluidity/base/run_on.h"
#include "fluidity/transfer/transfer_error.h"

namespace fluidity::transfer {

// Builds the memory estimate of the working buffers and of the arrays of `material_set_count` sets, one entry per
// array, named "transfer: <what>: <member>", all MemoryWhere::kRunOn and KeptFor::kWholeRun.
//
// Method: entries, in this order:
//   1 the working buffers: nearby face sums (CountedPer::kParticle, 168 bytes), material offsets (material_count items
//     of 8 bytes), status record (one item of sizeof(TransferStatusRecord)); copies 1.
//   2 for each of GridFromParticles (7 arrays), the snapshot before forces (6 arrays) and the snapshot after pressure
//     (6 arrays): CountedPer::kFacePlace, bytes_each = sizeof of the stored element, copies = material_set_count.
//   3 the snapshot after pressure's filled from solved: kFacePlace, 48 bytes, copies = material_set_count -
//     sets_without_solve ("filled from solved sources").
//   4 CellsFromParticles: mass, rest volume, current volume (kCellPlace, 8 bytes, copies = material_set_count) and
//     ingredient volume (kCellPlace, 8 x ingredient_count bytes, copies = material_set_count).
// Units: bytes, through ComputeMemoryBytes and ComputeRunMemoryBytes.
// Example: one set with a solve and 3 ingredients at 1 block, 64 cell places and 240 face places: the face and cell
//   entries sum to 59,856 + 1,536 = 61,392 bytes.
// Requires: sets_without_solve <= material_set_count; ingredient_count >= 1 and at most 2^28, so that 8 bytes per
//   ingredient fit the 32-bit bytes_each; material_set_count at most 2^32 - 1 (assert in debug builds). In a release
//   build a material_set_count above the limit is held at the largest 32-bit number, which gives a sum below the real
//   need, and an ingredient_count of 2^29 or more makes the 32-bit bytes_each wrap, which also gives a sum below the
//   real need. Neither is reachable: particles::kMaxIngredientCount is 8 per material.
// Fails: never.
// Read: docs/method-paper/fluidity-method.typ <sec-memory-estimate>
std::vector<MemoryEstimateEntry> BuildTransferMemoryEstimate(
    std::uint32_t ingredient_count,
    std::size_t material_count,
    std::size_t material_set_count,
    std::size_t sets_without_solve
);

// Builds the estimate entry of the stack the GPU's ParticlesToGrid, snapshot, GridToParticles and
// ComputeCellsFromParticles stages need, which BuildTransferBuffers takes on the GPU outside the run's memory:
// "transfer: GPU stack of the transfer stages", kGivenCount, kWholeRun, MemoryWhere::kDriverStack, the local bytes per
// thread of its largest GPU function (bytes_each) for every thread the GPU can hold at once (given_count: threads per
// multiprocessor x multiprocessors). For RunOn::kCpu the entry counts nothing. The driver keeps one stack, so a run's
// total takes the largest driver-stack entry of its modules, not their sum (base/memory_count.h).
//
// Method: the pass-2 thread keeps the list of the faces near its particle and its weights as locals, more than the
//   driver's default stack of 1,024 bytes per thread (transfer/particles_to_grid_gpu.h, transfer/grid_snapshot_gpu.h,
//   transfer/grid_to_particles_gpu.h and transfer/cells_from_particles_gpu.h state the bytes by function; the entry
//   takes the largest of the files' largest), and the driver gives each resident thread that stack. The bytes per
//   thread come from the compiled functions (cudaFuncGetAttributes).
// Example: 55,296 resident threads of a 36-multiprocessor sm_120 card, times the bytes per thread of the compiled
//   functions (kParticlesToGridStackBytes, kGridSnapshotStackBytes, kGridToParticlesStackBytes or
//   kCellsFromParticlesStackBytes at most). RunOn::kCpu: 0.
// Fails: kRunOnCallFailed  RunOn::kGpu cannot run (CheckCanRunOn), or a query of the GPU failed.
// Read: docs/method-paper/fluidity-method.typ <sec-memory-estimate>
std::expected<MemoryEstimateEntry, TransferFailure> BuildTransferStackEstimate(RunOn run_on);

}  // namespace fluidity::transfer
