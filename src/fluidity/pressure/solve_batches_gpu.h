// The GPU half of the solve batches' copies, private to pressure/: the declarations of what
// pressure/solve_batches_gpu.cu defines.
//
// Purpose: let pressure/solve_batches_cpu.cc fill the loaded piece of a batched GPU run from a whole array that stays
//   on the GPU, and add the members of a group inside one block on the GPU, without including a CUDA header.
//
// Idea: a batched GPU run keeps some whole arrays on the GPU (the pass 1 arrays and the solve's inputs) and some in
//   CPU memory (the solver's own per-place arrays). A whole array in CPU memory is gathered by the CPU into the copy
//   buffer and sent as one slice, so only the loaded blocks cross; that needs no GPU function. A whole array on the GPU
//   crosses nothing: one GPU function gathers it through the piece map, one thread for each loaded value, a thin loop
//   over the per-item step CopyLoadedValueBytesAt of pressure/solve_batches_steps.h, which a CPU test replays for every
//   thread block and thread. Each thread writes only the bytes of its own loaded value, so no value depends on the
//   order of the threads and nothing is summed or added between threads. The group partials are the second function:
//   one thread for each partial runs ComputeGroupPartialAt and writes the partial's own entry, so the partials are the
//   CPU's bytes whichever order the threads run in, and no floating-point atomic is used. Both functions use the
//   default stream and wait for the GPU before they return, so the copy report's seconds are the copy's and an error of
//   the launch is reported by the call that made it. This header is used only when GPU code is compiled in, so the CPU
//   file names it only under `#if defined(FLUIDITY_HAS_GPU)`. It uses the C++20 subset and includes no CPU-only header.
//
// Stack: ptxas (-Xptxas=-v, release build, the build log of the CUDA container) gave the two GPU functions of
//   pressure/solve_batches_gpu.cu a stack frame of 0 bytes each and no spill (sm_86, sm_89 and sm_120 alike).
//   kSolveBatchesStackBytes is the largest, 0 bytes per thread, so no launch asks the driver for a larger stack.
//
// Owns:    GatherBlocksIntoPieceOnGpu, WriteGroupPartialsOnGpu, kSolveBatchesStackBytes, ReadSolveBatchesStackOnGpu
// Uses:    RunOnCallStatus (base/run_on_call.h)
// Used by: pressure/solve_batches_cpu.cc, the GPU test of the solve batches, and pressure/solve_batches_gpu.cu, which
//          defines them
// Read:    docs/method-paper/fluidity-method.typ <sec-solve-in-batches>

#pragma once

#include <cstdint>

#include "fluidity/base/run_on_call.h"

namespace fluidity::pressure {

// Gathers the loaded blocks of one whole array that is on the GPU into the loaded array, through the piece map: one
// thread for each loaded value copies its bytes_per_value bytes (CopyLoadedValueBytesAt), so loaded value v of loaded
// block b is value v of whole block block_in_whole_grid[b]. The loaded blocks are the first loaded_block_count blocks
// of the loaded array; the rest of it is not touched. A call with no loaded value launches nothing. It waits for the
// GPU before it returns.
// Requires: the three arrays are GPU memory; block_in_whole_grid holds loaded_block_count whole block indexes, each
//   below the whole array's block count; the whole array holds values_per_block values of bytes_per_value bytes for
//   each of those blocks; the loaded array holds loaded_block_count * values_per_block such values; values_per_block
//   above 0; the two arrays do not overlap.
// Fails: kCallFailed  the launch did not start, or the GPU work failed
RunOnCallStatus GatherBlocksIntoPieceOnGpu(
    const std::uint8_t* whole_bytes,
    const std::uint32_t* block_in_whole_grid,
    std::uint32_t loaded_block_count,
    std::uint32_t values_per_block,
    std::uint32_t bytes_per_value,
    std::uint8_t* loaded_bytes
);

// Writes the partial of each of partial_count groups-in-blocks. No pressure pass calls it yet: its caller and the GPU
// per-group sum (one thread for each group adding the partials of its blocks in ascending block order) come with the
// deferred module of the batched GPU layout; the GPU test calls it directly.
// Computes group_block_partials[p] = ComputeGroupPartialAt of
// partial p, the sum of values[member_place[entry]] for entry from first_entry_of_partial[p] up to, not including,
// first_entry_of_partial[p + 1], in that order, with one running sum from +0.0. One thread for each partial; a call
// with no partial launches nothing. It waits for the GPU before it returns. The unit of a partial is the unit of the
// values.
// Requires: the four arrays are GPU memory; first_entry_of_partial holds partial_count + 1 entries that do not
//   decrease; member_place holds every entry below the last one, each a place that values holds; group_block_partials
//   holds partial_count values.
// Fails: kCallFailed  the launch did not start, or the GPU work failed
RunOnCallStatus WriteGroupPartialsOnGpu(
    const double* values,
    const std::uint32_t* member_place,
    const std::uint32_t* first_entry_of_partial,
    std::uint32_t partial_count,
    double* group_block_partials
);

// The local bytes per thread that the stack paragraph of this file's header states, and that the GPU test pins: the
// largest local memory any GPU function of this half may keep. Bytes.
inline constexpr std::uint64_t kSolveBatchesStackBytes = 0;

// Raises *largest_bytes to the most local memory per thread that any GPU function of this half keeps, as the compiler
// sized it (cudaFuncGetAttributes, localSizeBytes): the gather and the group partials.
// Requires: largest_bytes is not null.
// Fails: kCallFailed  a query failed; both reads run before any error is checked, so *largest_bytes is then raised by
//   every read that succeeded
RunOnCallStatus ReadSolveBatchesStackOnGpu(std::uint64_t* largest_bytes);

}  // namespace fluidity::pressure
