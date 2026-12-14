#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>

#include "fluidity/base/run_on.h"
#include "fluidity/base/scalar_math.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/pressure/geometry_snapshot.h"
#include "fluidity/pressure/liquid_surface.h"
#include "fluidity/pressure/material_boundary.h"
#include "fluidity/pressure/material_boundary_steps.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/solve_batches.h"

#if defined(FLUIDITY_HAS_GPU)
#include <chrono>
#include <utility>

#include "fluidity/base/buffer.h"
#include "fluidity/base/run_on_call.h"
#include "fluidity/base/stable_order.h"
#include "fluidity/pressure/failure_mapping.h"
#include "fluidity/pressure/material_boundary_gpu.h"
#include "fluidity/pressure/pressure_status_record.h"
#endif

namespace fluidity::pressure {
namespace {

// For this file only: a failure of a kind without a place, with the number that caused it as magnitude.
std::unexpected<PressureFailure> BuildFailure(PressureError error, double magnitude = 0) {
  return std::unexpected(PressureFailure{.error = error, .magnitude = magnitude});
}

// For this file only: step 1. Checks that every array the call reads is given and that the surface tension is a number
// in range.
std::expected<void, PressureFailure> CheckArraysAreGiven(const MaterialBoundaryInputs& inputs) {
  const bool is_everything_given = inputs.grid != nullptr && inputs.low_material.at_centers != nullptr
      && inputs.high_material.at_centers != nullptr && inputs.geometry.cells != nullptr
      && inputs.geometry.face_pieces != nullptr && inputs.geometry.arrays_step_try != nullptr;
  if (!is_everything_given) {
    return BuildFailure(PressureError::kBadInput);
  }
  const bool is_tension_valid = math::IsFinite(inputs.surface_tension) && inputs.surface_tension >= 0.0;
  if (!is_tension_valid) {
    return BuildFailure(PressureError::kBadInput, inputs.surface_tension);
  }
  return {};
}

// For this file only: step 2. Checks that the two fields are of two liquid materials in ascending order, and, for a
// surface tension above 0, that both hold the curvature points.
std::expected<void, PressureFailure> CheckFieldsAreOfTwoMaterials(const MaterialBoundaryInputs& inputs) {
  const std::uint32_t low_material_index = inputs.low_material.material_index;
  const std::uint32_t high_material_index = inputs.high_material.material_index;
  const bool are_one_material_fields =
      low_material_index != kAllLiquidMaterials && high_material_index != kAllLiquidMaterials;
  if (!are_one_material_fields) {
    return BuildFailure(PressureError::kBadInput);
  }
  if (!(low_material_index < high_material_index)) {
    return BuildFailure(PressureError::kBadInput, static_cast<double>(low_material_index));
  }
  const bool are_points_missing = inputs.surface_tension > 0.0
      && !(inputs.low_material.has_curvature_points && inputs.high_material.has_curvature_points);
  if (are_points_missing) {
    return BuildFailure(PressureError::kBadInput, inputs.surface_tension);
  }
  return {};
}

// For this file only: step 3. Checks the range.
std::expected<void, PressureFailure> CheckRange(const MaterialBoundaryInputs& inputs) {
  const std::uint32_t block_count = inputs.grid->counts().cell_blocks;
  const std::uint64_t range_end = std::uint64_t{inputs.blocks.first_block} + inputs.blocks.block_count;
  if (range_end > block_count) {
    return BuildFailure(PressureError::kBadInput, static_cast<double>(range_end));
  }
  if (inputs.blocks.block_count == 0 && block_count > 0) {
    return BuildFailure(PressureError::kBadInput);
  }
  return {};
}

// For this file only: step 4. Checks that the geometry's arrays hold the result of this try: the mark kept beside them
// is the snapshot's step_try, which is not 0.
std::expected<void, PressureFailure> CheckGeometryIsOfThisTry(const MaterialBoundaryInputs& inputs) {
  const bool is_mark_valid =
      inputs.geometry.step_try != 0 && *inputs.geometry.arrays_step_try == inputs.geometry.step_try;
  if (!is_mark_valid) {
    return BuildFailure(PressureError::kWrongStageOrder, static_cast<double>(inputs.geometry.step_try));
  }
  return {};
}

// For this file only: whether values are bound to the grid's version and block count.
template <typename Values>
bool ComputeAreBoundToGrid(const Values& values, const grid::StaggeredGrid& staggered_grid) {
  return values.grid_version().value == staggered_grid.version().value
      && values.block_count() == staggered_grid.counts().cell_blocks;
}

// For this file only: whether a field was written for the grid's version and block count.
bool ComputeIsFieldOfGrid(const SurfaceDistances& field, const grid::StaggeredGrid& staggered_grid) {
  return field.grid_version.value == staggered_grid.version().value
      && field.block_count == staggered_grid.counts().cell_blocks;
}

// For this file only: step 5. Checks that the geometry and the two fields are of the grid's version and block count,
// that the buffers were built for at least as many blocks as the grid has, and that the arrays hold every place they
// are read at, the lists of the GPU half included (the buffers build them on either processor).
std::expected<void, PressureFailure>
CheckArraysHoldTheGrid(const MaterialBoundaryInputs& inputs, const PressureBuffers& buffers) {
  const grid::StaggeredGrid& staggered_grid = *inputs.grid;
  const std::uint32_t block_count = staggered_grid.counts().cell_blocks;
  const auto block_count_value = static_cast<double>(block_count);
  const bool is_geometry_bound = inputs.geometry.grid_version.value == staggered_grid.version().value
      && ComputeAreBoundToGrid(*inputs.geometry.cells, staggered_grid)
      && ComputeAreBoundToGrid(*inputs.geometry.face_pieces, staggered_grid);
  const bool are_fields_bound = ComputeIsFieldOfGrid(inputs.low_material, staggered_grid)
      && ComputeIsFieldOfGrid(inputs.high_material, staggered_grid);
  if (!is_geometry_bound || !are_fields_bound) {
    return BuildFailure(PressureError::kWrongGridVersion, block_count_value);
  }
  const std::uint32_t buffer_block_count = buffers.max_cells() / static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
  if (block_count > buffer_block_count) {
    return BuildFailure(PressureError::kWrongGridVersion, block_count_value);
  }
  const std::size_t cell_place_count = std::size_t{block_count} * static_cast<std::size_t>(grid::kCellPlacesPerBlock);
  const std::size_t face_place_count = std::size_t{block_count} * static_cast<std::size_t>(grid::kFacePlacesPerBlock);
  const bool do_fields_hold_the_grid = inputs.low_material.at_centers->size() >= cell_place_count
      && inputs.high_material.at_centers->size() >= cell_place_count;
  const PressureArrays& arrays = ToPressureArrays(buffers);
  const bool does_list_hold_the_grid = arrays.material_boundaries.size() >= face_place_count;
  const bool do_crossed_lists_hold_the_grid = arrays.crossed_piece_destinations.size() >= face_place_count
      && arrays.crossed_piece_order.size() >= face_place_count
      && arrays.crossed_group_starts.size() >= kCrossedPieceDestinationCount + 1;
  if (!do_fields_hold_the_grid || !does_list_hold_the_grid || !do_crossed_lists_hold_the_grid) {
    return BuildFailure(PressureError::kBadInput, block_count_value);
  }
  return {};
}

// For this file only: step 6. Checks that the grid, the buffers and the arrays are on one processor, and that this
// processor can run: the CPU, or a GPU in a build with GPU code and a usable GPU.
std::expected<void, PressureFailure>
CheckProcessors(const MaterialBoundaryInputs& inputs, const PressureBuffers& buffers) {
  const RunOn run_on = inputs.grid->run_on();
  const bool are_arrays_on_one_processor = inputs.low_material.at_centers->run_on() == run_on
      && inputs.high_material.at_centers->run_on() == run_on && inputs.geometry.cells->run_on() == run_on
      && inputs.geometry.face_pieces->run_on() == run_on;
  if (!are_arrays_on_one_processor) {
    return BuildFailure(PressureError::kRunOnCallFailed);
  }
  return CheckCallIsOnOneProcessor(run_on, buffers.run_on(), run_on);
}

// For this file only: step 7, in the batched layout only. The buffers' batches were cut for the grid of the call, the
// range of the call is the whole grid (the batches cut the whole grid and write the list once, in batch order), and, on
// a GPU run, the loaded piece's twins of the arrays the pass streams (the destination and order of each face place and
// the entries) hold the face places of the largest range.
std::expected<void, PressureFailure>
CheckBatchesAreCutForTheGrid(const MaterialBoundaryInputs& inputs, const PressureBuffers& buffers) {
  const SolveBatches* batches = FindSolveBatches(buffers);
  if (batches == nullptr) {
    return {};
  }
  const bool is_cut = batches->bound_grid_version().value != 0;
  if (!is_cut) {
    return BuildFailure(PressureError::kWrongStageOrder);
  }
  const std::uint32_t block_count = inputs.grid->counts().cell_blocks;
  if (batches->bound_grid_version().value != inputs.grid->version().value) {
    return BuildFailure(PressureError::kWrongGridVersion, static_cast<double>(block_count));
  }
  const bool is_whole_grid = inputs.blocks.first_block == 0 && inputs.blocks.block_count == block_count;
  if (!is_whole_grid) {
    return BuildFailure(PressureError::kBadInput, static_cast<double>(inputs.blocks.block_count));
  }
  if (buffers.run_on() != RunOn::kCpu) {
    const PressureArrays* loaded = FindLoadedPressureArrays(buffers);
    const std::size_t loaded_face_place_count =
        std::size_t{batches->max_loaded_blocks()} * static_cast<std::size_t>(grid::kFacePlacesPerBlock);
    const bool does_loaded_piece_hold_the_range = loaded != nullptr
        && loaded->crossed_piece_destinations.size() >= loaded_face_place_count
        && loaded->crossed_piece_order.size() >= loaded_face_place_count
        && loaded->material_boundaries.size() >= loaded_face_place_count;
    if (!does_loaded_piece_hold_the_range) {
      // No buffers from BuildPressureBuffers give this: their loaded twins hold max_loaded_blocks blocks.
      return BuildFailure(PressureError::kInternalFault, static_cast<double>(loaded_face_place_count));
    }
  }
  return {};
}

// For this file only: the one pass on the CPU. Looks at every face place of the blocks of `face_blocks` in ascending
// order, writes the entry of each crossed piece to `entries` in that order, stops at the first failure, and returns the
// entry count. `entries` holds a place for every face place of the grid, so the list cannot overflow. The cells of a
// piece and their records are read through `call`, whose range decides where the records of a cell are valid.
std::expected<std::size_t, PressureFailure>
ApplyCrossedPiecePass(const MaterialBoundaryCall& call, grid::CellBlockRange face_blocks, MaterialBoundary* entries) {
  const std::uint32_t first_face_place =
      face_blocks.first_block * static_cast<std::uint32_t>(grid::kFacePlacesPerBlock);
  const std::uint32_t end_face_place =
      first_face_place + (face_blocks.block_count * static_cast<std::uint32_t>(grid::kFacePlacesPerBlock));
  std::size_t entry_count = 0;
  for (std::uint32_t face_place = first_face_place; face_place < end_face_place; ++face_place) {
    const CrossedPieceResult result = ComputeCrossedPieceAt(call, face_place);
    if (result.error != PressureError::kNone) {
      return std::unexpected(ToMaterialBoundaryItemFailure(result.error, face_place));
    }
    if (result.is_crossed) {
      entries[entry_count] = result.boundary;
      ++entry_count;
    }
  }
  return entry_count;
}

#if defined(FLUIDITY_HAS_GPU)
// For this file only: the failure of a GPU call that did not end as kDone.
PressureFailure ToGpuFailure(RunOnCallStatus status) {
  return ToPressureFailure(ToBufferError(status), kMaterialBoundaryGpuStateBytes);
}

// For this file only: the failure of a buffer call, with `bytes` the bytes asked.
std::unexpected<PressureFailure> BuildBufferFailure(BufferError error, std::uint64_t bytes) {
  return std::unexpected(ToPressureFailure(error, bytes));
}

// For this file only: reads the state of the call from the GPU. The copy waits for the GPU, so it also reports an error
// of the work before it.
std::expected<MaterialBoundaryGpuState, PressureFailure> ReadGpuState(const Buffer<MaterialBoundaryGpuState>& state) {
  MaterialBoundaryGpuState on_cpu;
  const std::expected<void, BufferError> read = ReadBuffer<MaterialBoundaryGpuState>(state, std::span(&on_cpu, 1));
  if (!read.has_value()) {
    return BuildBufferFailure(read.error(), kMaterialBoundaryGpuStateBytes);
  }
  return on_cpu;
}

// For this file only: reads item `index` of a GPU buffer of 32-bit values.
std::expected<std::uint32_t, PressureFailure> ReadGpuValue(const Buffer<std::uint32_t>& values, std::size_t index) {
  std::uint32_t on_cpu = 0;
  const std::expected<void, BufferError> read = ReadBuffer<std::uint32_t>(values, index, std::span(&on_cpu, 1));
  if (!read.has_value()) {
    return BuildBufferFailure(read.error(), sizeof(std::uint32_t));
  }
  return on_cpu;
}

// For this file only: the failure the state holds, or success when the status record holds none. The smallest key is
// the CPU half's first failure, since the key orders by face place. The key kInternalFaultFailureKey is the fault; a
// key that no thread holds leaves the fault the state started with.
std::expected<void, PressureFailure> ReportFailureOfState(
    const MaterialBoundaryCall& call,
    grid::CellBlockRange item_blocks,
    Buffer<MaterialBoundaryGpuState>& state
) {
  const std::expected<MaterialBoundaryGpuState, PressureFailure> found = ReadGpuState(state);
  if (!found.has_value()) {
    return std::unexpected(found.error());
  }
  const std::uint64_t failure_key = found->status.failure_key;
  if (failure_key == kNoFailureKey) {
    return {};
  }
  if (failure_key == kInternalFaultFailureKey) {
    return BuildFailure(PressureError::kInternalFault);
  }
  if (const RunOnCallStatus started = WriteMaterialBoundaryFailureOnGpu(call, item_blocks, failure_key, state.data());
      started != RunOnCallStatus::kDone) {
    return std::unexpected(ToGpuFailure(started));
  }
  const std::expected<MaterialBoundaryGpuState, PressureFailure> written = ReadGpuState(state);
  if (!written.has_value()) {
    return std::unexpected(written.error());
  }
  return std::unexpected(written->failure);
}

// For this file only: the arrays the pass on the GPU writes: the destination and the order of each face place of the
// item blocks, the starts of the two groups, the order buffers of the grouping, and the entries of the crossed pieces
// (GPU memory, with room for `entry_room` of them).
struct CrossedPieceLists {
  Buffer<std::uint32_t>& destination;
  Buffer<std::uint32_t>& crossed_order;
  Buffer<std::uint32_t>& first_of_group;
  OrderBuffers& order_buffers;
  MaterialBoundary* entries;
  std::size_t entry_room;
};

// For this file only: the one pass on the GPU over the face places of `item_blocks`. The choice writes the destination
// of each of them, the grouping by destination lists the crossed pieces first in ascending face place, and one thread
// for each crossed piece writes its entry at its position in that list. `destination` and `crossed_order` hold a place
// for each face place of the item blocks (`lists` names the arrays). `state` is the call's one 48-byte state on the
// GPU, reset here, so a caller that runs several passes builds it once. Returns the entry count. A failing choice ends
// the call before the grouping: the failure is the one with the smallest key, the CPU half's first.
std::expected<std::size_t, PressureFailure> ApplyCrossedPiecePassOnGpu(
    const MaterialBoundaryCall& call,
    grid::CellBlockRange item_blocks,
    const CrossedPieceLists& lists,
    Buffer<MaterialBoundaryGpuState>& state
) {
  const std::size_t item_count =
      std::size_t{item_blocks.block_count} * static_cast<std::size_t>(grid::kFacePlacesPerBlock);
  if (item_count == 0) {
    return std::size_t{0};
  }
  if (const RunOnCallStatus reset = ResetMaterialBoundaryStateOnGpu(state.data()); reset != RunOnCallStatus::kDone) {
    return std::unexpected(ToGpuFailure(reset));
  }
  if (const RunOnCallStatus chosen =
          ApplyCrossedPieceChoiceOnGpu(call, item_blocks, lists.destination.data(), state.data());
      chosen != RunOnCallStatus::kDone) {
    return std::unexpected(ToGpuFailure(chosen));
  }
  if (const std::expected<void, PressureFailure> reported = ReportFailureOfState(call, item_blocks, state);
      !reported.has_value()) {
    return std::unexpected(reported.error());
  }
  if (const std::expected<void, BufferError> grouped = BuildGroupsByDestination(
          lists.destination,
          item_count,
          kCrossedPieceDestinationCount,
          lists.first_of_group,
          lists.crossed_order,
          lists.order_buffers
      );
      !grouped.has_value()) {
    return BuildBufferFailure(grouped.error(), item_count * sizeof(std::uint32_t));
  }
  // The crossed pieces are destination 0, so the start of group 1 is their number.
  const std::expected<std::uint32_t, PressureFailure> crossed_count =
      ReadGpuValue(lists.first_of_group, kCrossedPieceDestination + 1);
  if (!crossed_count.has_value()) {
    return std::unexpected(crossed_count.error());
  }
  if (*crossed_count > lists.entry_room) {
    // No call gives this: the list holds one entry for each face place of the items.
    return BuildFailure(PressureError::kInternalFault, static_cast<double>(*crossed_count));
  }
  if (const RunOnCallStatus written = ApplyCrossedPieceEntriesOnGpu(
          call,
          item_blocks,
          lists.crossed_order.data(),
          *crossed_count,
          lists.entries,
          state.data()
      );
      written != RunOnCallStatus::kDone) {
    return std::unexpected(ToGpuFailure(written));
  }
  if (const std::expected<void, PressureFailure> reported = ReportFailureOfState(call, item_blocks, state);
      !reported.has_value()) {
    return std::unexpected(reported.error());
  }
  return std::size_t{*crossed_count};
}

// For this file only: the one 48-byte state of a call on the GPU, in GPU memory.
std::expected<Buffer<MaterialBoundaryGpuState>, PressureFailure> BuildStateOnGpu() {
  auto built = BuildBuffer<MaterialBoundaryGpuState>(RunOn::kGpu, 1);
  if (!built.has_value()) {
    return BuildBufferFailure(built.error(), kMaterialBoundaryGpuStateBytes);
  }
  return std::move(*built);
}

// For this file only: the one pass on the GPU in one piece: the whole range of the call, entries written in the
// buffers' own list. kInternalFault when the order buffers are missing.
std::expected<std::size_t, PressureFailure>
ApplyCrossedPiecePassOnGpuInOnePiece(const MaterialBoundaryCall& call, PressureArrays& arrays) {
  if (!arrays.order_buffers.has_value()) {
    return BuildFailure(PressureError::kInternalFault);
  }
  std::expected<Buffer<MaterialBoundaryGpuState>, PressureFailure> state = BuildStateOnGpu();
  if (!state.has_value()) {
    return std::unexpected(state.error());
  }
  const CrossedPieceLists lists = {
      .destination = arrays.crossed_piece_destinations,
      .crossed_order = arrays.crossed_piece_order,
      .first_of_group = arrays.crossed_group_starts,
      .order_buffers = *arrays.order_buffers,
      .entries = arrays.material_boundaries.data(),
      .entry_room = arrays.material_boundaries.size(),
  };
  return ApplyCrossedPiecePassOnGpu(call, call.blocks, lists, *state);
}

// For this file only: the one pass on the GPU in the batched layout. Runs the batches in order and, for each, the pass
// over the face places of its range into the loaded piece's twins of the destination, order and entry arrays (the range
// holds at most as many blocks as the loaded piece), then reads the entries of its crossed pieces back to the buffers'
// list, which is in CPU memory, after those of the batches before it. The inputs (the geometry, the centre distances,
// the curvature records, the grid's tables) are whole on the GPU, so no batch loads a piece: nothing is copied
// through the piece map and the only copy that is counted is the entries read back (bytes_from_processor and the
// seconds of the read). The crossed count (4 bytes) and the 48-byte state (the status record and the failure; read
// twice per batch, once more on a failure) that each batch reads back are not counted, as in one piece. The ranges
// hold every block once, in ascending order, so the list is that of one pass over the whole grid, and the first
// failing batch holds the smallest failing face place, so the pass stops there. `call.blocks` is the whole grid, so the
// records of both cells of a piece are valid for a piece at a range's edge. Returns the entry count.
std::expected<std::size_t, PressureFailure>
ApplyCrossedPiecePassOnGpuInBatches(const MaterialBoundaryCall& call, PressureBuffers& buffers) {
  SolveBatches* batches = FindMutableSolveBatches(buffers);
  PressureArrays* loaded = FindLoadedPressureArrays(buffers);
  PressureArrays& arrays = ToPressureArrays(buffers);
  if (batches == nullptr || loaded == nullptr || !arrays.order_buffers.has_value()) {
    return BuildFailure(PressureError::kInternalFault);
  }
  // The state is built once for the call: nothing allocates inside the loop over the batches. Each pass resets it.
  std::expected<Buffer<MaterialBoundaryGpuState>, PressureFailure> state = BuildStateOnGpu();
  if (!state.has_value()) {
    return std::unexpected(state.error());
  }
  std::size_t entry_count = 0;
  for (std::uint32_t batch = 0; batch < batches->batch_count(); ++batch) {
    const CrossedPieceLists lists = {
        .destination = loaded->crossed_piece_destinations,
        .crossed_order = loaded->crossed_piece_order,
        .first_of_group = arrays.crossed_group_starts,
        .order_buffers = *arrays.order_buffers,
        .entries = loaded->material_boundaries.data(),
        .entry_room = loaded->material_boundaries.size(),
    };
    const std::expected<std::size_t, PressureFailure> batch_entry_count =
        ApplyCrossedPiecePassOnGpu(call, batches->range(batch), lists, *state);
    if (!batch_entry_count.has_value()) {
      return batch_entry_count;
    }
    if (entry_count + *batch_entry_count > arrays.material_boundaries.size()) {
      return BuildFailure(PressureError::kInternalFault, static_cast<double>(entry_count + *batch_entry_count));
    }
    if (*batch_entry_count > 0) {
      const std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
      const std::expected<void, BufferError> read = ReadBuffer<MaterialBoundary>(
          loaded->material_boundaries,
          0,
          std::span<MaterialBoundary>(arrays.material_boundaries.data() + entry_count, *batch_entry_count)
      );
      if (!read.has_value()) {
        return BuildBufferFailure(read.error(), *batch_entry_count * sizeof(MaterialBoundary));
      }
      const std::chrono::duration<double> read_seconds = std::chrono::steady_clock::now() - start;
      ApplyBytesFromProcessor(*batches, *batch_entry_count * sizeof(MaterialBoundary), read_seconds.count());
    }
    entry_count += *batch_entry_count;
  }
  return entry_count;
}
#endif

// For this file only: the one pass in the batched layout, on the CPU. Runs the batches in order and, for each, looks at
// the face places of the blocks of its range only, in ascending order, and writes the entries of its crossed pieces
// after those of the batches before it. The ranges hold every block of the grid once, in ascending order, so the list
// is that of one pass over the whole grid and a piece is written once, by the batch whose range holds its face place (a
// piece beside a border is not written by the batch that has it in its border). The inputs are whole on the processor,
// so no batch loads anything: a load would copy no array this pass reads. The first failing batch holds the smallest
// failing face place, the one-piece failure, so the pass stops there. Returns the entry count.
// `call.blocks` is the whole grid, so the records of both cells of a piece are valid for a piece at a range's edge.
std::expected<std::size_t, PressureFailure> ApplyCrossedPiecePassInBatches(
    const MaterialBoundaryCall& call,
    const SolveBatches& batches,
    MaterialBoundary* entries
) {
  std::size_t entry_count = 0;
  for (std::uint32_t batch = 0; batch < batches.batch_count(); ++batch) {
    const std::expected<std::size_t, PressureFailure> batch_entry_count =
        ApplyCrossedPiecePass(call, batches.range(batch), entries + entry_count);
    if (!batch_entry_count.has_value()) {
      return batch_entry_count;
    }
    entry_count += *batch_entry_count;
  }
  return entry_count;
}

// For this file only: the one pass on the processor of the call.
std::expected<std::size_t, PressureFailure> ApplyCrossedPiecePassOnProcessor(
    [[maybe_unused]] RunOn run_on,
    const MaterialBoundaryCall& call,
    PressureBuffers& buffers
) {
  PressureArrays& arrays = ToPressureArrays(buffers);
#if defined(FLUIDITY_HAS_GPU)
  if (run_on != RunOn::kCpu) {
    if (FindSolveBatches(buffers) != nullptr) {
      return ApplyCrossedPiecePassOnGpuInBatches(call, buffers);
    }
    return ApplyCrossedPiecePassOnGpuInOnePiece(call, arrays);
  }
#endif
  const SolveBatches* batches = FindSolveBatches(buffers);
  if (batches != nullptr) {
    return ApplyCrossedPiecePassInBatches(call, *batches, arrays.material_boundaries.data());
  }
  return ApplyCrossedPiecePass(call, call.blocks, arrays.material_boundaries.data());
}

}  // namespace

std::expected<std::span<const MaterialBoundary>, PressureFailure>
FindMaterialBoundaries(const MaterialBoundaryInputs& inputs, PressureBuffers& buffers) {
  // Steps: 1 check the arrays are given  2 check the fields are of two materials  3 check the range  4 check the
  //   geometry's mark  5 check the arrays hold the grid  6 check the processors  7 check the batches (batched layout
  //   only)  then pass kPassCrossedPieces: each face place of the range's blocks in ascending order (step 1b of the
  //   design), batch by batch in the batched layout
  if (const std::expected<void, PressureFailure> checked = CheckArraysAreGiven(inputs); !checked.has_value()) {
    return std::unexpected(checked.error());
  }
  if (const std::expected<void, PressureFailure> checked = CheckFieldsAreOfTwoMaterials(inputs); !checked.has_value()) {
    return std::unexpected(checked.error());
  }
  if (const std::expected<void, PressureFailure> checked = CheckRange(inputs); !checked.has_value()) {
    return std::unexpected(checked.error());
  }
  if (const std::expected<void, PressureFailure> checked = CheckGeometryIsOfThisTry(inputs); !checked.has_value()) {
    return std::unexpected(checked.error());
  }
  if (const std::expected<void, PressureFailure> checked = CheckArraysHoldTheGrid(inputs, buffers);
      !checked.has_value()) {
    return std::unexpected(checked.error());
  }
  if (const std::expected<void, PressureFailure> checked = CheckProcessors(inputs, buffers); !checked.has_value()) {
    return std::unexpected(checked.error());
  }
  if (const std::expected<void, PressureFailure> checked = CheckBatchesAreCutForTheGrid(inputs, buffers);
      !checked.has_value()) {
    return std::unexpected(checked.error());
  }

  PressureArrays& arrays = ToPressureArrays(buffers);
  const RunOn run_on = inputs.grid->run_on();
  const MaterialBoundaryCall call = {
      .tables = inputs.grid->tables(run_on),
      .blocks = inputs.blocks,
      .face_pieces = ToGeometrySnapshotOnProcessor(inputs.geometry).face_pieces,
      .low_material_centre_distance = inputs.low_material.at_centers->data(),
      .high_material_centre_distance = inputs.high_material.at_centers->data(),
      .low_material_points =
          {
              .records = inputs.low_material.around_surface_cells.data(),
              .record_count = inputs.low_material.around_surface_cells.size(),
          },
      .high_material_points =
          {
              .records = inputs.high_material.around_surface_cells.data(),
              .record_count = inputs.high_material.around_surface_cells.size(),
          },
      .surface_tension = inputs.surface_tension,
  };
  const std::expected<std::size_t, PressureFailure> entry_count =
      ApplyCrossedPiecePassOnProcessor(run_on, call, buffers);
  if (!entry_count.has_value()) {
    return std::unexpected(entry_count.error());
  }
  return std::span<const MaterialBoundary>(arrays.material_boundaries.data(), *entry_count);
}

}  // namespace fluidity::pressure
