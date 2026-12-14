#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>

#include "fluidity/base/buffer.h"
#include "fluidity/base/run_on.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_piece.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/pressure/failure_mapping.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/surface_tension.h"

namespace fluidity::pressure {
namespace {

constexpr std::uint32_t kCellPlacesPerBlock = grid::kCellPlacesPerBlock;
constexpr std::uint32_t kFacePlacesPerBlock = grid::kFacePlacesPerBlock;
constexpr std::uint32_t kCornerPlacesPerBlock = grid::kCornerPlacesPerBlock;

PressureFailure ToBadInput() {
  return {.error = PressureError::kBadInput};
}

// The range as one run of blocks in the piece and in the whole grid: where it starts in each, and how many blocks.
struct RangeRun {
  std::uint32_t first_block_in_piece = 0;
  std::uint32_t first_block_in_whole_grid = 0;
  std::uint32_t block_count = 0;
};

// The blocks the whole buffers' geometry is bound to, and the piece's, for the checks that precede any write.
struct BlockExtents {
  std::uint32_t piece_block_count = 0;  // Blocks of piece.grid().
  std::uint32_t whole_block_count = 0;  // Blocks the whole buffers' geometry is bound to.
};

// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: two array sizes and two extents, in the order their names give.
// Checks one pair of arrays: both hold nothing (the array is not in the estimate; the pair is skipped, false), or the
// piece array holds its piece's blocks and the whole array the blocks up to the end of the range in the whole grid
// (true). Anything else is bad input.
std::expected<bool, PressureFailure> CheckPairHoldsRange(
    std::size_t piece_array_size,
    std::size_t whole_array_size,
    std::uint32_t places_per_block,
    const BlockExtents& extents,
    const RangeRun& run
) {
  if (piece_array_size == 0 && whole_array_size == 0) {
    return false;
  }
  const std::uint64_t piece_places_needed = std::uint64_t{extents.piece_block_count} * places_per_block;
  const std::uint64_t whole_places_needed =
      std::uint64_t{run.first_block_in_whole_grid + run.block_count} * places_per_block;
  if (piece_array_size < piece_places_needed || whole_array_size < whole_places_needed) {
    return std::unexpected(ToBadInput());
  }
  return true;
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// Copies the range's blocks of one array, one slice: the CPU case, where the whole array is in CPU memory, so the slice
// is a read of the piece array into it.
template <BufferValue Value>
std::expected<void, PressureFailure> ApplyRangeCopy(
    const Buffer<Value>& piece_array,
    Buffer<Value>& whole_array,
    std::uint32_t places_per_block,
    const RangeRun& run
) {
  const std::size_t first_piece_place = std::size_t{run.first_block_in_piece} * places_per_block;
  const std::size_t first_whole_place = std::size_t{run.first_block_in_whole_grid} * places_per_block;
  const std::size_t place_count = std::size_t{run.block_count} * places_per_block;
  const std::expected<void, BufferError> copied = ReadBuffer<Value>(
      piece_array,
      first_piece_place,
      std::span<Value>(whole_array.data() + first_whole_place, place_count)
  );
  if (!copied.has_value()) {
    return std::unexpected(ToPressureFailure(copied.error(), place_count * sizeof(Value)));
  }
  return {};
}

// Calls `visit(piece_array, whole_array, places_per_block)` for every pair of arrays that the call copies as a slice of
// blocks, in the order of the header, and stops at the first visit that fails. The viscous pair only when
// `has_viscous_pair`.
template <typename Visit>
std::expected<void, PressureFailure>
VisitSlicePairs(const PressureArrays& from, PressureArrays& whole, bool has_viscous_pair, Visit visit) {
  std::expected<void, PressureFailure> status = {};
  const auto then = [&status, &visit](const auto& piece_array, auto& whole_array, std::uint32_t places_per_block) {
    if (status.has_value()) {
      status = visit(piece_array, whole_array, places_per_block);
    }
  };
  then(from.corner_distance_to_liquid, whole.corner_distance_to_liquid, kCornerPlacesPerBlock);
  then(from.centre_distance, whole.centre_distance, kCellPlacesPerBlock);
  then(from.cell_liquid_moments, whole.cell_liquid_moments, kCellPlacesPerBlock);
  then(from.cell_geometry.buffer(), whole.cell_geometry.buffer(), kCellPlacesPerBlock);
  then(from.face_piece_geometry.buffer(), whole.face_piece_geometry.buffer(), kFacePlacesPerBlock);
  if (has_viscous_pair) {
    then(from.cell_eighths.buffer(), whole.cell_eighths.buffer(), kCellPlacesPerBlock);
    then(from.face_piece_centres.buffer(), whole.face_piece_centres.buffer(), kFacePlacesPerBlock);
  }
  for (std::size_t copy = 0; copy < from.one_material_corner_distances.size(); ++copy) {
    then(from.one_material_corner_distances[copy], whole.one_material_corner_distances[copy], kCornerPlacesPerBlock);
    then(from.one_material_centre_distances[copy], whole.one_material_centre_distances[copy], kCellPlacesPerBlock);
    then(
        from.one_material_cell_liquid_moments[copy],
        whole.one_material_cell_liquid_moments[copy],
        kCellPlacesPerBlock
    );
  }
  return status;
}

// Whether grid values are bound to `piece_grid_version` and `block_count` blocks.
template <BufferValue Value, int kPlaces>
bool IsBoundToPiece(
    const grid::GridValues<Value, kPlaces>& values,
    grid::GridVersion piece_grid_version,
    std::uint32_t block_count
) {
  return values.grid_version().value == piece_grid_version.value && values.block_count() == block_count;
}

// The grid values of the piece buffers and the whole buffers that a range copy reads and writes, checked as one set:
// the geometry always; the viscous pair when the piece's is bound.
struct GeometryValuesCheck {
  bool has_viscous_pair = false;
  std::uint32_t whole_block_count = 0;
};

// Checks the binds of the geometry arrays (the kWrongGridVersion cases) and finds the viscous pair's presence.
std::expected<GeometryValuesCheck, PressureFailure> CheckGeometryBinds(
    const PressureArrays& piece_arrays,
    const PressureArrays& whole_arrays,
    const grid::GridPiece& piece
) {
  const grid::GridVersion version = piece.grid().version();
  const std::uint32_t piece_block_count = piece.grid().counts().cell_blocks;
  const bool is_piece_geometry_bound = IsBoundToPiece(piece_arrays.cell_geometry, version, piece_block_count)
      && IsBoundToPiece(piece_arrays.face_piece_geometry, version, piece_block_count);
  const bool is_whole_geometry_in_this_grid = whole_arrays.cell_geometry.grid_version().value == version.value
      && whole_arrays.face_piece_geometry.grid_version().value == version.value
      && whole_arrays.cell_geometry.block_count() == whole_arrays.face_piece_geometry.block_count();
  if (!is_piece_geometry_bound || !is_whole_geometry_in_this_grid) {
    return std::unexpected(PressureFailure{.error = PressureError::kWrongGridVersion});
  }
  GeometryValuesCheck check;
  check.whole_block_count = whole_arrays.cell_geometry.block_count();
  const bool is_piece_viscous_bound =
      piece_arrays.cell_eighths.grid_version().value != 0 || piece_arrays.face_piece_centres.grid_version().value != 0;
  if (is_piece_viscous_bound) {
    const bool is_piece_viscous_pair_in_piece_grid =
        IsBoundToPiece(piece_arrays.cell_eighths, version, piece_block_count)
        && IsBoundToPiece(piece_arrays.face_piece_centres, version, piece_block_count);
    const bool is_whole_viscous_pair_in_this_grid = whole_arrays.cell_eighths.grid_version().value == version.value
        && whole_arrays.face_piece_centres.grid_version().value == version.value
        && whole_arrays.cell_eighths.block_count() == check.whole_block_count
        && whole_arrays.face_piece_centres.block_count() == check.whole_block_count;
    if (!is_piece_viscous_pair_in_piece_grid || !is_whole_viscous_pair_in_this_grid) {
      return std::unexpected(PressureFailure{.error = PressureError::kWrongGridVersion});
    }
    check.has_viscous_pair = true;
  }
  return check;
}

// Whether the range's blocks are listed in the piece as one run that is the run of the whole grid: block i of the
// piece's range is whole block range_in_whole_grid().first_block + i, as the piece map says. It holds for a piece of
// BuildGridPiece, whose blocks are in ascending whole-grid order and whose range no border block interrupts.
[[maybe_unused]] bool IsRangeOneRunInBothGrids(const grid::GridPiece& piece) {
  const std::span<const grid::CellBlockIndex> piece_map = piece.block_in_whole_grid();
  const grid::CellBlockRange range_in_piece = piece.range();
  const grid::CellBlockRange range_in_whole_grid = piece.range_in_whole_grid();
  for (std::uint32_t block_in_range = 0; block_in_range < range_in_piece.block_count; ++block_in_range) {
    const std::uint32_t whole_block = piece_map[range_in_piece.first_block + block_in_range].value;
    if (whole_block != range_in_whole_grid.first_block + block_in_range) {
      return false;
    }
  }
  return true;
}

// The records of the range among the piece's records of one buffer, as a run of that list: the records are in
// ascending cell place, so the range's are those whose cell place lies in the range's blocks.
struct RecordRun {
  std::size_t first_record = 0;
  std::size_t record_count = 0;
};

RecordRun FindRecordsOfRange(std::span<const DistancesAtCurvaturePoints> records, const RangeRun& run) {
  const std::uint32_t first_place = run.first_block_in_piece * kCellPlacesPerBlock;
  const std::uint32_t end_place = (run.first_block_in_piece + run.block_count) * kCellPlacesPerBlock;
  const auto is_before = [](const DistancesAtCurvaturePoints& record, std::uint32_t place) {
    return record.cell_index.value < place;
  };
  const auto* first = std::lower_bound(records.data(), records.data() + records.size(), first_place, is_before);
  const auto* end = std::lower_bound(first, records.data() + records.size(), end_place, is_before);
  return {
      .first_record = static_cast<std::size_t>(first - records.data()),
      .record_count = static_cast<std::size_t>(end - first),
  };
}

// Calls `visit(piece_records, piece_record_count, whole_records, whole_record_count)` for the all-liquids records and
// those of each counted material, and stops at the first visit that fails.
template <typename Visit>
std::expected<void, PressureFailure> VisitRecordPairs(const PressureArrays& from, PressureArrays& whole, Visit visit) {
  std::expected<void, PressureFailure> status = visit(
      from.curvature_point_distances,
      from.curvature_record_counts[0],
      whole.curvature_point_distances,
      whole.curvature_record_counts[0]
  );
  for (std::size_t copy = 0; copy < from.one_material_curvature_point_distances.size() && status.has_value(); ++copy) {
    status = visit(
        from.one_material_curvature_point_distances[copy],
        from.curvature_record_counts[1 + copy],
        whole.one_material_curvature_point_distances[copy],
        whole.curvature_record_counts[1 + copy]
    );
  }
  return status;
}

// Step 5 of WriteSnapshotRange: checks, before any write, that the range is inside both grids, that the piece buffers
// and the whole buffers have the same one-material copies, and that every array holds the blocks of the range and the
// whole record lists hold the range's records.
std::expected<void, PressureFailure> CheckRangeFits(
    const PressureArrays& from,
    PressureArrays& whole,
    const RangeRun& run,
    std::uint32_t piece_block_count,
    std::uint32_t whole_block_count,
    bool has_viscous_pair
) {
  const BlockExtents extents = {.piece_block_count = piece_block_count, .whole_block_count = whole_block_count};
  const bool is_range_in_piece = run.first_block_in_piece + run.block_count <= extents.piece_block_count;
  const bool is_range_in_whole_grid = run.first_block_in_whole_grid + run.block_count <= extents.whole_block_count;
  const bool has_same_copies = from.one_material_corner_distances.size() == whole.one_material_corner_distances.size()
      && from.one_material_centre_distances.size() == whole.one_material_centre_distances.size()
      && from.one_material_cell_liquid_moments.size() == whole.one_material_cell_liquid_moments.size()
      && from.one_material_curvature_point_distances.size() == whole.one_material_curvature_point_distances.size()
      && from.curvature_record_counts.size() == 1 + from.one_material_curvature_point_distances.size()
      && whole.curvature_record_counts.size() == 1 + whole.one_material_curvature_point_distances.size();
  if (!is_range_in_piece || !is_range_in_whole_grid || !has_same_copies) {
    return std::unexpected(ToBadInput());
  }
  const std::expected<void, PressureFailure> slices_fit = VisitSlicePairs(
      from,
      whole,
      has_viscous_pair,
      [&extents, &run](const auto& piece_array, auto& whole_array, std::uint32_t places_per_block) {
        const std::expected<bool, PressureFailure> holds =
            CheckPairHoldsRange(piece_array.size(), whole_array.size(), places_per_block, extents, run);
        return holds.has_value() ? std::expected<void, PressureFailure>{} : std::unexpected(holds.error());
      }
  );
  if (!slices_fit.has_value()) {
    return slices_fit;
  }
  const std::expected<void, PressureFailure> records_fit = VisitRecordPairs(
      from,
      whole,
      [&run, is_start_of_pass = run.first_block_in_whole_grid == 0](
          const Buffer<DistancesAtCurvaturePoints>& piece_records,
          std::uint32_t piece_record_count,
          Buffer<DistancesAtCurvaturePoints>& whole_records,
          std::uint32_t& whole_record_count
      ) {
        const bool is_list_in_buffer = piece_record_count <= piece_records.size();
        const std::span<const DistancesAtCurvaturePoints> piece_list(
            piece_records.data(),
            is_list_in_buffer ? piece_record_count : 0
        );
        const std::uint64_t whole_start = is_start_of_pass ? 0 : whole_record_count;
        const bool is_room_enough =
            whole_start + FindRecordsOfRange(piece_list, run).record_count <= whole_records.size();
        return is_list_in_buffer && is_room_enough
            ? std::expected<void, PressureFailure>{}
            : std::expected<void, PressureFailure>{std::unexpected(ToBadInput())};
      }
  );
  return records_fit;
}

}  // namespace

std::expected<void, PressureFailure>
WriteSnapshotRange(const PressureBuffers& piece_buffers, const grid::GridPiece& piece, PressureBuffers& whole_buffers) {
  // The whole geometry is not valid from here until a success says so.
  PressureArrays& whole = ToPressureArrays(whole_buffers);
  whole.geometry_step_try = 0;
  assert(piece_buffers.run_on() == whole_buffers.run_on() && "the buffers share a processor");

  // 1 The layouts and the room.
  const std::uint32_t piece_block_count = piece.grid().counts().cell_blocks;
  const bool is_piece_buffers_one_piece = FindSolveBatches(piece_buffers) == nullptr;
  const bool is_one_object = &piece_buffers == &whole_buffers;
  const bool has_piece_room = piece_buffers.max_cells() / kCellPlacesPerBlock >= piece_block_count;
  if (!is_piece_buffers_one_piece || is_one_object || !has_piece_room) {
    return std::unexpected(ToBadInput());
  }
  // 2 The processor.
  if (piece_buffers.run_on() != RunOn::kCpu || whole_buffers.run_on() != RunOn::kCpu) {
    return std::unexpected(PressureFailure{.error = PressureError::kRunOnCallFailed});
  }
  // 3 The first pass succeeded on the piece. A piece whose pass failed has mark 0, whatever its arrays are bound to.
  const PressureArrays& from = ToPressureArrays(piece_buffers);
  if (from.geometry_step_try == 0) {
    return std::unexpected(PressureFailure{.error = PressureError::kWrongStageOrder});
  }
  // 4 The grid the arrays are bound to.
  const std::expected<GeometryValuesCheck, PressureFailure> binds = CheckGeometryBinds(from, whole, piece);
  if (!binds.has_value()) {
    return std::unexpected(binds.error());
  }

  // 5 The range, and the room of every array, before any write.
  assert(IsRangeOneRunInBothGrids(piece) && "the range is one run of both grids");
  const grid::CellBlockRange range_in_piece = piece.range();
  const grid::CellBlockRange range_in_whole_grid = piece.range_in_whole_grid();
  const RangeRun run = {
      .first_block_in_piece = range_in_piece.first_block,
      .first_block_in_whole_grid = range_in_whole_grid.first_block,
      .block_count = range_in_piece.block_count,
  };
  if (const std::expected<void, PressureFailure> fits =
          CheckRangeFits(from, whole, run, piece_block_count, binds->whole_block_count, binds->has_viscous_pair);
      !fits.has_value()) {
    return fits;
  }
  const bool is_start_of_pass = run.first_block_in_whole_grid == 0;

  // 6 The copy. Every check has passed, so only a failed read of a buffer can stop it.
  const std::expected<void, PressureFailure> slices_copied = VisitSlicePairs(
      from,
      whole,
      binds->has_viscous_pair,
      [&run](const auto& piece_array, auto& whole_array, std::uint32_t places_per_block) {
        const bool has_places = piece_array.size() > 0;
        return has_places ? ApplyRangeCopy(piece_array, whole_array, places_per_block, run)
                          : std::expected<void, PressureFailure>{};
      }
  );
  if (!slices_copied.has_value()) {
    return slices_copied;
  }
  const std::span<const grid::CellBlockIndex> piece_map = piece.block_in_whole_grid();
  const std::expected<void, PressureFailure> records_copied = VisitRecordPairs(
      from,
      whole,
      [&run, &piece_map, is_start_of_pass](
          const Buffer<DistancesAtCurvaturePoints>& piece_records,
          std::uint32_t piece_record_count,
          Buffer<DistancesAtCurvaturePoints>& whole_records,
          std::uint32_t& whole_record_count
      ) {
        // Appends the range's records after those of the ranges before, with each cell place renumbered: the place in
        // block b of the piece is the same place within block piece_map[b] of the whole grid.
        const std::span<const DistancesAtCurvaturePoints> piece_list(piece_records.data(), piece_record_count);
        const RecordRun records = FindRecordsOfRange(piece_list, run);
        std::uint32_t whole_next = is_start_of_pass ? 0 : whole_record_count;
        for (std::size_t index = 0; index < records.record_count; ++index) {
          DistancesAtCurvaturePoints record = piece_list[records.first_record + index];
          const std::uint32_t piece_place = record.cell_index.value;
          const std::uint32_t whole_block = piece_map[piece_place / kCellPlacesPerBlock].value;
          record.cell_index.value = (whole_block * kCellPlacesPerBlock) + (piece_place % kCellPlacesPerBlock);
          whole_records.data()[whole_next] = record;
          ++whole_next;
        }
        whole_record_count = whole_next;
        return std::expected<void, PressureFailure>{};
      }
  );
  if (!records_copied.has_value()) {
    return records_copied;
  }

  // 7 The snapshot maxima combine over the ranges of the pass, and the first range starts them.
  if (is_start_of_pass) {
    whole.lengthened_distance_count = from.lengthened_distance_count;
    whole.surface_tension_step_limit = from.surface_tension_step_limit;
  } else {
    whole.lengthened_distance_count += from.lengthened_distance_count;
    whole.surface_tension_step_limit = std::min(whole.surface_tension_step_limit, from.surface_tension_step_limit);
  }
  whole.geometry_step_try = from.geometry_step_try;
  return {};
}

}  // namespace fluidity::pressure
