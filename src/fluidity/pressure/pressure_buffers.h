// The limits of the pressure module's working buffers, and the bytes they take.
//
// Purpose: give the step one place that says how big the pressure buffers are, so it can reserve their memory before
//   any buffer exists.
//
// Idea: every array is built for the limits of the run, once, so no stage allocates. The limits are one record,
//   BufferSizes. The same table of entries (pressure/pressure_memory_estimate.h) gives the bytes here and the pieces
//   the builder hands out: BuildPressureBuffers walks the entries in order, one buffer per entry (a copy each when
//   the entry has several), and takes each from the block its `where` names. The class that owns the buffers keeps
//   them out of sight: the arrays are in pressure/pressure_buffers_access.h, which only the module's own code includes.
//
// Words:
//   cell place      one position of a cell array: 64 per cell block
//   face piece      one piece of a cell face, cut by solids (pressure/geometry_types.h)
//   memory estimate the list of entries of a module: every array it will allocate
// Owns:    BufferSizes, ComputeBufferBytes, PressureBuffers, BuildPressureBuffers, WriteSnapshotRange
// Uses:    CPU-only guard (base/cpu_only.h), RunMemory (base/run_memory.h), RunOn (base/run_on.h), GridPiece
//          (grid/grid_piece.h), PressureFailure (pressure/pressure_error.h)
// Implementation uses: BuildPressureMemoryEstimate (pressure/pressure_memory_estimate.h), CheckCanRunOn
//          (base/check_can_run_on.h), ToPressureFailure (pressure/failure_mapping.h)
// Used by: the memory estimate of the pressure module and the step's run
// Read:    docs/method-paper/fluidity-method.typ <sec-memory-estimate>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <cstdint>
#include <expected>
#include <memory>
#include <span>

#include "fluidity/base/memory_count.h"
#include "fluidity/base/run_memory.h"
#include "fluidity/base/run_on.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_piece.h"
#include "fluidity/pressure/pressure_error.h"

namespace fluidity::pressure {

// The limits every pressure buffer is built for.
//
// Requires (checked where the buffers are built, not here): max_cells is a multiple of 64, max_face_pieces is
//   max_cells / 64 * 240 and max_corners is max_cells / 64 * 125, so every array has max_cells / 64 cell blocks.
struct BufferSizes {
  std::uint32_t max_cells = 0;  // Cell places. A multiple of 64.
  std::uint32_t max_face_pieces = 0;  // Face pieces: 240 per cell block.
  std::uint32_t max_corners = 0;  // Corner places: 125 per cell block.
  std::uint32_t max_air_pockets = 0;  // Air pockets the step may track.
  std::uint32_t max_free_solids = 0;  // Free solids that take part in the pressure solve.
  // Pushes (FreeSolidPush, one per cell and free solid) that the equations of one build may list, all solids together.
  // 0 rejects every push: BuildPressureEquations fails with kBadInput for a list longer than this. On the GPU the
  // solve's arrays of the pushes are built for this limit.
  std::uint32_t max_free_solid_pushes = 0;
  // Liquid materials that touch another liquid material: 0, or 2 and up. Each one gets its own corner and centre
  // distances.
  std::uint32_t max_boundary_materials = 0;
  // true when a viscous ingredient is present: the cell eighths and face piece centres are allocated.
  bool has_viscous_ingredient = false;
  // Doubles of direct-solve factor room. 0 means the default of the layout: 32 * max_cells in one piece, 4 * max_cells
  // in the batched layout.
  std::uint32_t max_direct_solve_values = 0;
  // The grid's size levels, 1..grid::kMaxSizeLevels: the step sets it from GridFrame::size_level_count. The ladder's
  // rung storage grows with it, about max_cells for each size level, up to 15 * max_cells at 16 size levels (see
  // BuildPressureMemoryEstimate). 0 is not a size level count: BuildPressureBuffers and the estimate reject it, so a
  // limit that was never set cannot silently reserve the most.
  std::uint32_t size_level_count = 0;
  // Blocking-material faces and sealed gas blobs that the step's pressure solve may list. 0 gives no entry for them
  // (and the order buffers keep max_face_pieces items); otherwise each limit adds its arrays to the estimate, and the
  // order buffers count the larger of max_face_pieces and max_blocking_material_faces (in the batched layout the
  // largest of max_loaded_blocks * 240, max_cells and max_blocking_material_faces; see ComputeOrderItemCount).
  std::uint32_t max_blocking_material_faces = 0;
  std::uint32_t max_sealed_gas_blobs = 0;
  // Cell blocks. 0: one piece, every array whole in the run's memory. Above 0: the batched layout, with a loaded piece
  // of this many blocks (kBadInput above max_cells / 64). The streamed arrays are kept whole in CPU memory and once
  // more at the loaded piece's size in the run's memory, and the buffers hold a SolveBatches built with the stacked
  // widths {kTouchingCells} for a grid of up to max_cells / 64 blocks. The step cuts it later (ApplySolveBatches).
  std::uint32_t max_loaded_blocks = 0;
};

// Checks that sizes.size_level_count is 1..grid::kMaxSizeLevels, the counts a grid can have.
//
// Fails: kBadInput, with no place and magnitude 0, for 0 and for more than grid::kMaxSizeLevels.
[[nodiscard]] inline std::expected<void, PressureFailure> CheckSizeLevelCount(const BufferSizes& sizes) {
  const bool is_in_range = sizes.size_level_count >= 1 && sizes.size_level_count <= grid::kMaxSizeLevels;
  if (!is_in_range) {
    return std::unexpected(PressureFailure{.error = PressureError::kBadInput});
  }
  return {};
}

// Computes the bytes the pressure buffers take on `run_on`: every piece of the memory estimate, each rounded up to a
// multiple of 256 bytes, in the memory of the run and in CPU memory together.
//
// Method: the sum of ComputeRunMemoryBytes of BuildPressureMemoryEstimate(sizes, run_on) for MemoryWhere::kRunOn and
//   for MemoryWhere::kCpu, with the counts of max_cells / 64 cell blocks. The one-piece layout has no kCpu entry; the
//   batched layout has them (the streamed arrays at the limits and the batches' own).
// Units: bytes. Any overflow gives the largest 64-bit number.
// Requires: the limits of BufferSizes hold; they are not checked here. A size_level_count outside
//   1..grid::kMaxSizeLevels has no estimate, so the bytes are 0.
// Fails: never.
std::uint64_t ComputeBufferBytes(const BufferSizes& sizes, RunOn run_on);

// The arrays of the pressure buffers, one per entry of the memory estimate. Defined in
// pressure/pressure_buffers_access.h.
struct PressureArrays;

// The cut of the grid into solve batches and the copy report; defined in pressure/solve_batches.h.
class SolveBatches;
struct SolveCopyReport;

// The working buffers of the pressure module on one processor. Owns every array of the memory estimate and the two
// validity marks beside them, both 0 until a stage writes them: the geometry mark (the step_try of the call that wrote
// the geometry arrays) and the equations build number (the build that wrote the equations; the ladder keeps the number
// it was built for). The committed pressure, the pocket of each cell and the air pocket list are not here: the step
// owns them. Not copyable and not movable: it is handed out as a unique_ptr, so the marks keep one address. No
// allocation after it is built. The arrays are reached through pressure/pressure_buffers_access.h only.
//
// Batched layout (BufferSizes::max_loaded_blocks > 0): beside the arrays at the limits it owns the loaded piece, a
// second PressureArrays whose streamed arrays hold max_loaded_blocks blocks (its other members are empty), and the
// SolveBatches, and, in CPU memory, the final labels of the whole grid and the joins of one loaded batch that the
// batched labels use (FindAirPockets). One piece: none of them exists.
class PressureBuffers {
 public:
  PressureBuffers(const PressureBuffers&) = delete;
  PressureBuffers& operator=(const PressureBuffers&) = delete;
  PressureBuffers(PressureBuffers&&) = delete;
  PressureBuffers& operator=(PressureBuffers&&) = delete;
  ~PressureBuffers();

  // The processor the buffers live on.
  [[nodiscard]] RunOn run_on() const {
    return run_on_;
  }

  // Cell places the buffers hold: BufferSizes::max_cells.
  [[nodiscard]] std::uint32_t max_cells() const {
    return max_cells_;
  }

 private:
  friend PressureArrays& ToPressureArrays(PressureBuffers& buffers);
  friend const PressureArrays& ToPressureArrays(const PressureBuffers& buffers);
  friend PressureArrays* FindLoadedPressureArrays(PressureBuffers& buffers);
  friend const PressureArrays* FindLoadedPressureArrays(const PressureBuffers& buffers);
  friend SolveBatches* FindMutableSolveBatches(PressureBuffers& buffers);
  friend const SolveBatches* FindSolveBatches(const PressureBuffers& buffers);
  friend std::expected<std::unique_ptr<PressureBuffers>, PressureFailure> BuildPressureBuffersFromEstimate(
      const BufferSizes& sizes,
      RunOn run_on,
      RunMemory& run_memory,
      RunMemory& cpu_run_memory,
      std::span<const MemoryEstimateEntry> estimate
  );

  PressureBuffers(RunOn run_on, std::uint32_t max_cells);

  RunOn run_on_;
  std::uint32_t max_cells_;
  std::unique_ptr<PressureArrays> arrays_;
  std::unique_ptr<PressureArrays> loaded_arrays_;  // Null in one piece.
  std::unique_ptr<SolveBatches> batches_;  // Null in one piece.
};

// Builds the working buffers for the limits `sizes` on `run_on`: one buffer for each entry of
// BuildPressureMemoryEstimate(sizes, run_on), in the estimate's order, a copy each for an entry with several copies.
// An entry with MemoryWhere::kRunOn is a piece of `run_memory` (BuildBuffer, and BuildSumBuffers and BuildOrderBuffers
// by their RunMemory& forms); an entry with MemoryWhere::kCpu is a piece of `cpu_run_memory`. The one-piece layout has
// no kCpu entry, but a builder that builds on both processors takes both blocks: in a CPU run the caller passes the
// same object twice.
// Batched layout: the streamed entries are built twice, the one at the limits into the arrays and the one at the loaded
// piece's size into the loaded arrays (same member names), then BuildSolveBatches takes the entries of
// BuildSolveBatchesMemoryEstimate. The caller chooses how `cpu_run_memory` is allocated (a GPU run builds it locked for
// copies); MemoryWhere::kCpu does not say. Each piece comes zeroed. The geometry mark and the equations build number
// are 0.
//
// Units: bytes. Each estimate entry stands for `copies` buffers of count x bytes_each bytes, so the bytes taken from
//   each block equal ComputeRunMemoryBytes(estimate, counts, where): the build checks it and fails with kInternalFault
//   when they differ.
// On the GPU the builder first reserves the per-thread stack that the pressure GPU functions need
// (BuildPressureStackEstimate), outside the run's memory, so a GPU too full for it fails before any piece is taken.
// Requires: run_on == run_memory.run_on() and cpu_run_memory.run_on() == RunOn::kCpu (assert in debug builds).
// Fails: kRunOnCallFailed  CheckCanRunOn(run_on) failed, or a query or the setting of the GPU stack failed; nothing is
//                          taken
//        kBadInput         max_cells is not a multiple of 64, max_face_pieces is not max_cells / 64 * 240,
//                          max_corners is not max_cells / 64 * 125, size_level_count is not 1..grid::kMaxSizeLevels,
//                          or max_loaded_blocks is above max_cells / 64 (or the grid's block limit); nothing is taken
//        kOutOfMemory      the GPU could not provide the stack, nothing is taken, magnitude = the stack bytes of every
//                          thread the GPU can run at once; or a piece does not fit, magnitude = the bytes asked for
//                          that piece
//        kInternalFault    a buffer error no input causes, or the pieces taken differ from the estimate
//        On failure nothing is returned. The blocks may have handed out pieces, which stay counted in
//        handed_out_bytes(); the caller discards the blocks.
// Read: docs/method-paper/fluidity-method.typ <sec-memory-estimate>
std::expected<std::unique_ptr<PressureBuffers>, PressureFailure>
BuildPressureBuffers(const BufferSizes& sizes, RunOn run_on, RunMemory& run_memory, RunMemory& cpu_run_memory);

// The SolveBatches of `buffers` and its copy report; null in one piece (max_loaded_blocks 0).
const SolveBatches* FindSolveBatches(const PressureBuffers& buffers);
const SolveCopyReport* ReadSolveCopyReport(const PressureBuffers& buffers);

// Sets every field of the copy report of the buffers' SolveBatches to 0 (ResetSolveCopyReport of the batches); does
// nothing in one piece.
void ResetSolveCopyReport(PressureBuffers& buffers);

// Copies the liquid geometry that the first pass wrote for one range into the whole buffers: the blocks of the piece's
// range of every array that ComputeDistanceToSurface and FindLiquidSurface write, and the snapshot maxima.
// The batched run calls it after the first pass of each range, which ran on a piece, so that after the last range the
// whole buffers hold what one whole-grid pass would have written.
//
// What is copied, by field words (the bytes of a field, a double to the bit), through the piece map, so block b of the
//   range in the piece goes to block piece.range_in_whole_grid().first_block + (b - piece.range().first_block) of the
//   whole buffers (the range is one run in both grids): the corner distances to the liquid (125 per block), the centre
//   distances, the cell liquid moments, the cell geometry (64 per block), the face piece geometry (240 per block), the
//   cell eighths and face piece centres when the piece's are bound (a viscous ingredient), and for each one-material
//   copy its corner distances, centre distances and cell liquid moments. The corner distance to the solid is not
//   copied: no first-pass call writes it. The 125 corner places of each range block are copied whole: the piece
//   computed each from the block that stores the point, so they equal the whole grid's. A corner place of a border
//   block is not copied; the range that owns that block copies it.
// Curvature records (the all-liquids ones and those of each counted material) hold one record for each curvature cell
//   of the call, in ascending cell place, and the count the call wrote is kept beside them. The records of the range's
//   blocks are a run of the piece's list; they are written after the records of the ranges before, with cell_index
//   changed from the piece's cell place to the whole grid's (the piece map), and the whole count then grows by their
//   number. So the ranges must come in ascending block order, from the range that starts at block 0.
// Snapshot maxima: the whole buffers combine them over the ranges of one pass, as one whole-grid call
//   gives them: lengthened_distance_count is the sum and surface_tension_step_limit the least. The range that starts at
//   block 0 (piece.range_in_whole_grid().first_block == 0) starts a pass: its values replace those the whole buffers
//   held from the pass before, and each later range adds to them. A pass that does not run its first range, or runs
//   it twice, gets other maxima, and its geometry mark says nothing.
// The geometry mark: the whole buffers' mark is set to 0 first, whatever happens next, and on success it
//   becomes the piece buffers' mark. Every range of one pass carries the same try, so after the last range the whole
//   mark is that try. A failure of this call, or of the first-pass call on the piece (whose mark is then 0, so this
//   call fails with kWrongStageOrder), leaves it 0: the whole geometry is not valid, the step rejects the try and runs
//   no further range of that pass. A failure also leaves the whole arrays of the range partly written.
// Units: as the arrays: m, m2, m3, m3 m, s. No conversion.
// Requires: the whole buffers' cell geometry and face piece geometry, and, when the piece's cell eighths and face piece
//   centres are bound, those too, are bound to the whole grid (ApplyGridVersion) before the first range of the pass;
//   the piece buffers' are bound to piece.grid() (FindLiquidSurface binds them). Both buffers on one processor
//   (a debug assertion, not an error). The piece buffers, the whole buffers and the piece are not changed during
//   the call.
// Fails: kBadInput          step 1, the layout and the room: the piece buffers are not in the one-piece layout
//                           (max_loaded_blocks 0), they are the whole buffers, or the piece has more blocks than the
//                           piece buffers' room; no magnitude. Step 5, the range and the room of the arrays, after the
//                           other three failures below: the range is not inside the whole buffers' bound blocks, an
//                           array of the piece has places and the matching whole array has not enough (or the other
//                           way round), the two have another number of one-material copies, or the records do not fit
//                           the whole buffers; no magnitude
//        kRunOnCallFailed   the buffers are on the GPU: the GPU-to-GPU copy of a range is not written (the batched GPU
//                           layout is deferred, except the copies of solve_batches.h and FindMaterialBoundaries), so a
//                           GPU run fails here
//        kWrongStageOrder   the piece buffers' geometry mark is 0: the first pass did not succeed on the piece
//        kWrongGridVersion  a piece of another grid: the piece buffers' geometry is bound to another version or block
//                           count than piece.grid(), or the whole buffers' is bound to another version (a whole grid
//                           and its pieces share one version) or to none
//        The checks run in this order. On every failure the whole buffers' mark is 0; the arrays are unspecified for
//        the range, and nothing says they are valid.
// Read: docs/method-paper/fluidity-method.typ <sec-liquid-surface>, <sec-particle-copies>
std::expected<void, PressureFailure>
WriteSnapshotRange(const PressureBuffers& piece_buffers, const grid::GridPiece& piece, PressureBuffers& whole_buffers);

}  // namespace fluidity::pressure
