// The memory estimate of the pressure module: every array its builder takes from the run's memory.
//
// Purpose: let the step add up the memory of pressure and reserve it before any buffer exists.
//
// Idea: each buffer is one entry, listed in the order the builder takes its pieces, so ComputeRunMemoryBytes of the
//   estimate equals the bytes the builder hands out. The figures are sizeof of each stored element, never the
//   packed size of its fields. Entries that hold one value per cell, face piece or corner are counted per place;
//   entries that depend on another limit state their own count. With max_loaded_blocks above 0 the estimate is the
//   batched layout: the entries streamed through the loaded piece are listed twice, and the solve batches' entries
//   follow.
//
// Words:
//   memory estimate  the list of entries of a module or a run: every array it will allocate
//   entry            one line of a memory estimate: one buffer, or a group of identical buffers, and its size
// Owns:    BuildPressureMemoryEstimate, BuildPressureStackEstimate
// Uses:    CPU-only guard (base/cpu_only.h), MemoryEstimateEntry (base/memory_count.h), RunOn (base/run_on.h),
//          BufferSizes (pressure/pressure_buffers.h), PressureFailure (pressure/pressure_error.h), the stack size
//          of the pressure GPU functions (pressure/pressure_stack_gpu.h)
// Used by: ComputeBufferBytes and the builder of the pressure buffers, whose tests compare the two
// Read:    docs/method-paper/fluidity-method.typ <sec-memory-estimate>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <cstdint>
#include <expected>
#include <vector>

#include "fluidity/base/memory_count.h"
#include "fluidity/base/run_on.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_error.h"

namespace fluidity::pressure {

// Builds the entries of the pressure buffers, one per buffer, named "pressure: <what>", all KeptFor::kOneStepTry. In
// one piece (max_loaded_blocks 0) all are MemoryWhere::kRunOn.
//
// Batched layout (max_loaded_blocks > 0; design 05 part F, "what stays whole on the processor"): the entries below are
//   the ones of the one piece, with these changes, in this order after them.
//   Whole on the processor, MemoryWhere::kRunOn at the limits, one entry (the entries counted per place whose name is
//   in this list, and every entry counted per cell block or with a given count, but the two given counts streamed
//   below):
//     pass-1 arrays: corner distance to liquid and to solid, one-material corner distance, one-material centre
//       distance, one-material distances at curvature points, cell geometry, centre distance, distances at curvature
//       points, face piece geometry, cell eighths, face piece centres;
//     the blobs, block partials, group totals, ladder blob ends, ladder terminal cells; and by count (not counted per
//       place): the ladder entries other than the two above, direct-solve factors, first equation of block, first
//       partial of group, the curvature and crossed group starts, air pocket fields and old fields, the free solids'
//       arrays, the progress record, the blocking-material faces and their lists, the sealed gas blobs and their D, r,
//       blob sums, the sum buffers.
//     The ladder entries kept whole are not only rungs 1 and deeper: the member lists, the coarse cell of each cell,
//       the corrections and the errors each hold max_cells items of rung 0 (24 bytes per cell place in all with the
//       rung 0 own weights), and the connection weights end with max_face_pieces items of rung 0 weights (8 bytes per
//       face place). These rung 0 items stay on the processor too, by the count rule.
//     This departs from part F's words in one place: the blocking-material lists stay whole (part F copies the
//       material-face lists per sweep). They are counted per blocking-material face, which a block range does not cut,
//       and the order buffers already order all of those faces at once.
//   Streamed through the loaded piece (every other entry counted per cell, face or corner place, and the connection
//     offsets and connection pairs): one-material cell liquid moments, cell liquid moments, curvature cell
//     destinations and order, material boundaries, crossed piece destinations and order, cell equations, equation of
//     cell, connections, connection flags, equation blob destinations and order, solve vectors (7 copies), the label
//     working buffer ("blob labels": one label for each equation, then the rank of each blob, then scratch for the air
//     pockets, the group totals and the ladder; it is not part F's blob of each cell), air pocket keys and order, blob
//     of connection, connection offsets and connection pairs. Each is returned twice, under the same name: first
//     where = kCpu at the limits (the whole array; the step keeps CPU memory for copies locked in a GPU run,
//     MemoryWhere does not say), counted as in one piece; and again, after the entries of the one-piece list,
//     where = kRunOn, kGivenCount, at max_loaded_blocks blocks of places (the loaded piece), same bytes_each and
//     copies. The twins of the two entries with a given count follow the one-piece formulas with max_cells = 64 blocks
//     and max_face_pieces = 240 blocks (a block has 64 cell places and 240 face places): max_loaded_blocks * 64 + 1
//     offsets (one-piece: max_cells + 1) and 2 * max_loaded_blocks * 240 pairs (one-piece: 2 * max_face_pieces), 8
//     bytes each.
//   Two more entries follow the one-piece entries, before the twins, both MemoryWhere::kCpu and KeptFor::kOneStepTry
//     (they are the labels of the batched passes, FindAirPockets first): "pressure: final labels", one 32-bit label for
//     each cell place at the limits (CountedPer::kCellPlace), the union-find of JoinLabelsAcrossBatches over the whole
//     grid; and "pressure: label joins", kGivenCount of max_loaded_blocks * 64 joins of 8 bytes (LabelJoin: two 32-bit
//     labels), the joins that the border cells of one loaded batch make, at most one for each loaded cell place. They
//     have no twin: the whole grid's labels and the joins are CPU memory, and nothing allocates in a call that uses
//     them.
//   The batched ladder must not use the streamed arrays as whole-grid scratch: the one-piece ladder borrows the label
//     working buffer and the connection lists (and the other streamed arrays its scratch contract names) for the
//     whole grid, and in this layout their limit copies are CPU memory while their twins hold only the loaded piece.
//     The CPU form of the batched ladder (pressure/pressure_ladder.h) does compute on those limit copies, which are
//     whole CPU arrays (the rulings on the CPU form); a GPU form must not, and needs entries of its own.
//   Direct-solve factor default room: 4 * max_cells doubles (32 * max_cells in one piece).
//   Order buffers: counted for the largest of max_loaded_blocks * 240, max_cells and max_blocking_material_faces items
//     (instead of the larger of max_face_pieces and max_blocking_material_faces), kRunOn; the GPU ladder scan has that
//     count + 1 items.
//   After the twins, the entries of BuildSolveBatchesMemoryEstimate(run_on, max_cells / 64, max_loaded_blocks), with
//     the where each states: its ranges and copy buffer are kCpu, the loaded grid's own entries (builder cell ids and
//     piece map) are kCpu too, and the rest is kRunOn. Their kept_for is relabelled to kOneStepTry here, as the
//     buffers' entries are: the batches live inside PressureBuffers, which a rejected try discards, while
//     BuildSolveBatchesMemoryEstimate keeps kWholeRun for the viscosity and gas solves that own their batches. No sum
//     changes.
//
// Method: entries, in this order (copies 1 unless stated; sizes are sizeof of the stored element):
//   1 corner distances to liquid and to solid (corner places, 8 bytes); the corner and centre distances of one
//     material (8 bytes, copies max_boundary_materials); the curvature records of one material (cell places, the
//     stored size of DistancesAtCurvaturePoints, copies max_boundary_materials). So the records of one material cost
//     cell places * sizeof(DistancesAtCurvaturePoints) bytes, and the entry, all materials, costs
//     max_boundary_materials * cell places * sizeof(DistancesAtCurvaturePoints) bytes more than the all-liquids
//     records of entry 2, which keep their own buffer. The cell liquid moments of one material (cell places, 32
//     bytes: CellLiquidMoments, copies max_boundary_materials) follow, which the records of that material read.
//   2 cell geometry, centre distance, distances at curvature points, cell liquid moments (cell places, 32 bytes, the
//     liquid of all read particles); the curvature cell lists of the
//     distance to the surface: destinations and cell order (4 bytes per cell place each) and group starts (3 values of
//     4 bytes), counted on both processors; face piece geometry (face places).
//   3 cell eighths (96 bytes per cell place) and face piece centres (24 bytes per face place), only with
//     has_viscous_ingredient.
//   4 material boundaries (one per face place at most); the crossed piece lists of the GPU half of
//     FindMaterialBoundaries: destinations and order (4 bytes per face place each) and group starts (3 values of 4
//     bytes), counted on both processors; cell equations, equation of each cell, first equation of each
//     cell block, connections (one per face place at most), connection offsets (max_cells + 1) and connection pairs
//     (2 per connection, 8 bytes); the lists of the GPU half of BuildPressureEquations: the flag of each face place
//     that is a connection and, for each cell place, the blob of its equation and the equations listed by blob (4
//     bytes each).
//   5 the ladder, rungs 1 and up (and the items of rung 0 that its arrays also hold, see the batched layout above). Let
//   S be BufferSizes::size_level_count (1..grid::kMaxSizeLevels), N max_cells and F
//     max_face_pieces. The cells of all rungs are max(2 * N, max(S - 1, 1) * N + 25 * N / 64) items: own weights (8
//     bytes). Member lists and the coarse cell of each cell (4 bytes): N more items. Connection weights and connection
//     ends (8 bytes each, the ends being the two coarse cells of a connection packed in one number): max(2 * F,
//     (max(S - 1, 1) + 1) * F + 75 * N / 64) items each. The record of each blob (16 bytes) and the cells of the
//     blobs' terminal rungs (4 bytes): one of each per cell place. The corrections and the errors of one pass down and
//     up the ladder (8 bytes each): N more items than the cells of the rungs, that is, rung 0 by equation, then the
//     rungs above rung 0 sized by the same max as the rung cells. The 2 * N and 2 * F are what the first layout
//     reserved, so a count is never below it. Assumption: at most one continuing blob lies in each halving group of
//     2 x 2 x 2 coordinates on the halving rungs. A grid with several blobs split by closed faces in one group can
//     need more; BuildPressureLadder then fails kOutOfMemory, the guarded failure, and never overruns an array. The
//     sketch is in pressure/pressure_memory_estimate.cc, at ComputeLadderCellItems. Only when `run_on` is the GPU
//     (a CPU run has no such entry and builds no such array), five more follow, for the GPU half of the ladder: the
//     connections of each rung listed by their high end (one 4-byte item for each ladder connection), the start of
//     each cell's list (one item for each rung cell and kMaxLadderRungs more), a scratch of ComputeOrderItemCount items
//     (one for each face place or each blocking-material face, whichever is more, in one piece) and one more (4 bytes
//     each), the table of the rungs
//     (kMaxLadderRungs items of 28 bytes) and the state of the ladder's launches (one item of 64 bytes), which every
//     build and pass reuses so that none allocates.
//   6 direct-solve factors (max_direct_solve_values doubles, default 32 * max_cells, 4 * max_cells in the batched
//   layout), solve vectors (8 bytes per
//     cell place, copies 7: p, error, z, d, q, products and volume_error), blob labels, blobs, block partials
//     (one double per cell place: it serves the grid-wide block partials and the per-group partials, one per
//     (group, block) pair, at most one per cell place), first partial of group (max_cells + 1 uint32), group totals
//     (max_cells doubles), air pocket keys and order (8 bytes each per cell place: 16 per cell), air pocket fields
//     and old pocket_fields (72 bytes each, max_air_pockets of each; the pockets of this step and of the committed
//     history), guided inverse mass (288 bytes per free solid, filled with M^-1), push sums (48 bytes per free solid;
//     the type comes with the free-solid task), the progress record (one item of 64 bytes, ProgressRecord). Only when
//     `run_on` is the GPU, eleven more follow it, with the push limit being BufferSizes::max_free_solid_pushes: the
//     scalars of the solve loop (one item of 64 bytes, SolveScalars), the state of the solve pieces' launches (one item
//     of 56 bytes, SolveLaunchState), the free solids' pushes (push limit items of FreeSolidPush), the start of each
//     cell's pushes (max_cells + 1 indexes of 4 bytes), the push order (push limit indexes), the first push of each
//     group (push limit + 1 indexes), the first group of each free solid (max_free_solids + 1 indexes), the partials
//     of the groups (6 x push limit doubles), the velocity changes (max_free_solids items of 48 bytes), the copy of the
//     free solids' motion before the pressure that the build writes once (6 x max_free_solids doubles) and the record
//     of the check's free solid term (one item of 64 bytes, ProgressRecord).
//   6b only when max_blocking_material_faces M is not 0, after the progress record and before its
//     GPU-only entries: per face, in this order, the input face (sizeof(BlockingMaterialFace)), its coefficients
//     (sizeof(ConnectionCoefficients) = 16: velocity and flow per pressure), the per-equation material lists (for
//     each end the equation index, 4 bytes, and the flow imbalance the face adds before the pressure, 8 bytes; copies
//     2 each, together 2 x 12) and the ladder pairs (the two ends of the pair, 4 bytes, copies 2, and its weight, 8
//     bytes: 16): M items of each. sizeof(BlockingMaterialFace) + 16 + 2 x 12 + 16 bytes in all for each face. Only
//     when max_sealed_gas_blobs B is not 0, then: the input blob (sizeof(SealedGasBlob)) and three doubles for each
//     (D, the divisor of the elimination; r, the right side of the blob equation; the blob sum), sizeof(SealedGasBlob)
//     + 24 bytes in all for each blob, B items of each; then the blob of each connection, 4 bytes per face place.
//     Only when `run_on` is the GPU and M is not 0, one more entry follows the ladder pair weights: the scratch of
//     ComputeBlockingMaterialVelocities, M doubles (8 bytes for each face).
//     The velocity after the pressure of a face and the sealed gas pressure are the step's SolvedArrays spans.
//   7 the sum buffers and the order buffers of `run_on`, one entry each: kGivenCount, bytes_each 1, given_count the
//     bytes of ComputeSumBuffersSize at max_cells / 64 values and of ComputeOrderBuffersSize at ComputeOrderItemCount
//     items (the larger of max_face_pieces and max_blocking_material_faces in one piece). The GPU holds both, the CPU
//     holds the order buffers' digit counts and a second sequence.
// Units: bytes, through ComputeMemoryBytes and ComputeRunMemoryBytes.
// Example: 10 cell blocks (640 cells, 2,400 face pieces): the cell eighths take 640 * 96 bytes and the face piece
//   centres 2,400 * 24 bytes when has_viscous_ingredient is set, and nothing when it is not.
// Requires: sizes as BufferSizes states; max_loaded_blocks at most max_cells / 64 (above it the list is the one for
//   those numbers and BuildPressureBuffers rejects it). With max_blocking_material_faces and max_sealed_gas_blobs both
//   0 the list is the one of entries 1 to 7 above, with no coupling entry.
// Fails: never raises; a size_level_count outside 1..grid::kMaxSizeLevels gives the empty list, so no buffer is built
//   from it (BuildPressureBuffers rejects it with kBadInput first).
// Read: docs/method-paper/fluidity-method.typ <sec-memory-estimate>
std::vector<MemoryEstimateEntry> BuildPressureMemoryEstimate(const BufferSizes& sizes, RunOn run_on);

// The items of the order buffers: the larger of max_face_pieces and max_blocking_material_faces in one piece; with
// max_loaded_blocks above 0, the largest of max_loaded_blocks * 240, max_cells and max_blocking_material_faces.
std::uint64_t ComputeOrderItemCount(const BufferSizes& sizes);

// Builds the one estimate entry of the stack the pressure GPU functions need, which BuildPressureBuffers takes on the
// GPU outside the run's memory: "pressure: GPU stack of the pressure functions", kGivenCount, kWholeRun,
// MemoryWhere::kDriverStack, bytes_each = kPressureStackBytes (pressure/pressure_stack_gpu.h: the largest local bytes
// per thread of the module's compiled functions) and given_count = the threads the GPU holds at once (threads per
// multiprocessor x multiprocessors). For RunOn::kCpu the entry counts nothing: given_count and bytes_each are 0. The
// driver keeps one stack, so a run's total takes the largest driver-stack entry of its modules, not their sum
// (base/memory_count.h).
// Example: 55,296 resident threads of a 36-multiprocessor sm_120 card, each kPressureStackBytes (2,960 at the time of
//   writing, the liquid surface's frame). RunOn::kCpu: 0.
// Fails: kRunOnCallFailed  RunOn::kGpu cannot run (CheckCanRunOn), or a query of the GPU failed.
// Read: docs/method-paper/fluidity-method.typ <sec-memory-estimate>
std::expected<MemoryEstimateEntry, PressureFailure> BuildPressureStackEstimate(RunOn run_on);

}  // namespace fluidity::pressure
