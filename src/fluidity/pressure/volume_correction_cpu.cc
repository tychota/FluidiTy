#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>

#include "fluidity/base/buffer.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/scalar_math.h"
#include "fluidity/base/stable_order.h"
#include "fluidity/base/tree_sum.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/pressure/failure_mapping.h"
#include "fluidity/pressure/geometry_snapshot.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/label_join_list.h"
#include "fluidity/pressure/liquid_surface.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_equations_steps.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_status_record.h"
#include "fluidity/pressure/solve_batches.h"
#include "fluidity/pressure/volume_correction.h"
#include "fluidity/pressure/volume_correction_steps.h"

#if defined(FLUIDITY_HAS_GPU)
#include <span>
#include <utility>

#include "fluidity/base/run_on_call.h"
#include "fluidity/pressure/volume_correction_gpu.h"
#endif

namespace fluidity::pressure {
namespace {

// The solve vectors this call uses: the raw rates, the lowest and highest raw rate of each run, and the three shifts of
// a blob's bisection. The buffers keep kSolveVectorCount of them.
inline constexpr std::size_t kVolumeSolveVectorCount = 6;
static_assert(kVolumeSolveVectorCount <= kSolveVectorCount, "the buffers hold the vectors the call uses");

// For this file only: a failure of a kind without a place.
std::unexpected<PressureFailure> BuildFailure(PressureError error, double magnitude = 0) {
  return std::unexpected(PressureFailure{.error = error, .magnitude = magnitude});
}

// For this file only: step 1. The geometry's arrays and mark are given, and the two settings are numbers in range.
std::expected<void, PressureFailure>
CheckPointersAndSettings(const GeometrySnapshot& geometry, const VolumeCorrectionSettings& settings) {
  if (geometry.cells == nullptr || geometry.face_pieces == nullptr || geometry.arrays_step_try == nullptr) {
    return BuildFailure(PressureError::kBadInput);
  }
  const bool is_duration_valid = math::IsFinite(settings.correction_duration) && settings.correction_duration > 0.0;
  if (!is_duration_valid) {
    return BuildFailure(PressureError::kBadInput, settings.correction_duration);
  }
  const bool is_rate_limit_valid = math::IsFinite(settings.max_rate) && settings.max_rate >= 0.0;
  if (!is_rate_limit_valid) {
    return BuildFailure(PressureError::kBadInput, settings.max_rate);
  }
  return {};
}

// For this file only: step 2. The geometry's arrays hold the result of this try: the mark kept beside them is the
// snapshot's step_try, which is not 0.
std::expected<void, PressureFailure> CheckGeometryIsOfThisTry(const GeometrySnapshot& geometry) {
  const bool is_mark_valid = geometry.step_try != 0 && *geometry.arrays_step_try == geometry.step_try;
  if (!is_mark_valid) {
    return BuildFailure(PressureError::kWrongStageOrder, static_cast<double>(geometry.step_try));
  }
  return {};
}

// For this file only: whether values are bound to the grid's version and block count.
template <typename Values>
bool ComputeIsBoundToGrid(const Values& values, const grid::StaggeredGrid& staggered_grid) {
  return values.grid_version().value == staggered_grid.version().value
      && values.block_count() == staggered_grid.counts().cell_blocks;
}

// For this file only: what the call reads and writes besides the buffers.
struct VolumeArrays {
  const GeometrySnapshot* geometry;
  const grid::CellValues<double>* sensed_volume_ratio;
  const grid::CellValues<double>* target_volume_ratio;
  grid::CellValues<double>* added_volume_rate;
};

// For this file only: step 3. Every array is bound to the grid's version and block count, and the buffers were built
// for at least as many blocks as the grid has.
std::expected<void, PressureFailure> CheckArraysAreOfTheGrid(
    const grid::StaggeredGrid& staggered_grid,
    const VolumeArrays& volume_arrays,
    const PressureBuffers& buffers
) {
  const std::uint32_t block_count = staggered_grid.counts().cell_blocks;
  const GeometrySnapshot& geometry = *volume_arrays.geometry;
  const bool is_everything_bound = geometry.grid_version.value == staggered_grid.version().value
      && ComputeIsBoundToGrid(*geometry.cells, staggered_grid)
      && ComputeIsBoundToGrid(*geometry.face_pieces, staggered_grid)
      && ComputeIsBoundToGrid(*volume_arrays.sensed_volume_ratio, staggered_grid)
      && ComputeIsBoundToGrid(*volume_arrays.target_volume_ratio, staggered_grid)
      && ComputeIsBoundToGrid(*volume_arrays.added_volume_rate, staggered_grid);
  const std::uint32_t buffer_block_count = buffers.max_cells() / static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
  if (!is_everything_bound || block_count > buffer_block_count) {
    return BuildFailure(PressureError::kWrongGridVersion, static_cast<double>(block_count));
  }
  return {};
}

// For this file only: step 4. The buffers' working arrays hold every cell place and face place, the order buffers are
// there and hold every cell place.
std::expected<void, PressureFailure>
CheckSizes(const grid::StaggeredGrid& staggered_grid, const PressureArrays& arrays) {
  const std::size_t cell_place_count =
      std::size_t{staggered_grid.counts().cell_blocks} * static_cast<std::size_t>(grid::kCellPlacesPerBlock);
  const std::size_t face_place_count =
      std::size_t{staggered_grid.counts().cell_blocks} * static_cast<std::size_t>(grid::kFacePlacesPerBlock);
  bool do_vectors_hold_the_cells = arrays.solve_vectors.size() >= kVolumeSolveVectorCount;
  for (std::size_t vector_index = 0; do_vectors_hold_the_cells && vector_index < kVolumeSolveVectorCount;
       ++vector_index) {
    do_vectors_hold_the_cells = arrays.solve_vectors[vector_index].size() >= cell_place_count;
  }
  const bool do_arrays_hold_the_grid = do_vectors_hold_the_cells && arrays.blob_labels.size() >= cell_place_count
      && arrays.equation_blob_order.size() >= cell_place_count && arrays.air_pocket_keys.size() >= cell_place_count
      && arrays.block_partials.size() >= cell_place_count
      && arrays.first_partial_of_group.size() >= cell_place_count + 1
      && arrays.connection_flags.size() >= face_place_count && face_place_count >= cell_place_count;
  if (!do_arrays_hold_the_grid) {
    return BuildFailure(PressureError::kBadInput, static_cast<double>(cell_place_count));
  }
  if (!arrays.order_buffers.has_value()) {
    return BuildFailure(PressureError::kInternalFault);
  }
  if (arrays.order_buffers->max_count() < cell_place_count) {
    return BuildFailure(PressureError::kBadInput, static_cast<double>(cell_place_count));
  }
  return {};
}

// For this file only: step 5. The grid, the buffers and every array are on one processor, and that processor can run:
// the CPU, or a GPU in a build with GPU code and a usable GPU.
std::expected<void, PressureFailure> CheckProcessors(
    const grid::StaggeredGrid& staggered_grid,
    const VolumeArrays& volume_arrays,
    const PressureBuffers& buffers
) {
  const RunOn run_on = staggered_grid.run_on();
  const GeometrySnapshot& geometry = *volume_arrays.geometry;
  const bool are_arrays_on_one_processor = geometry.cells->run_on() == run_on
      && geometry.face_pieces->run_on() == run_on && volume_arrays.sensed_volume_ratio->run_on() == run_on
      && volume_arrays.target_volume_ratio->run_on() == run_on && volume_arrays.added_volume_rate->run_on() == run_on;
  if (!are_arrays_on_one_processor) {
    return BuildFailure(PressureError::kRunOnCallFailed);
  }
  return CheckCallIsOnOneProcessor(run_on, buffers.run_on(), run_on);
}

// For this file only: the stable order of the cell places by the keys in air_pocket_keys, written to
// equation_blob_order. The cells with the largest key (the cells in no sealed blob) come last.
std::expected<void, PressureFailure> ApplyOrderOfCells(const VolumeCorrectionCall& call, PressureArrays& arrays) {
  if (!arrays.order_buffers.has_value()) {
    return BuildFailure(PressureError::kInternalFault);
  }
  if (const std::expected<void, BufferError> ordered = BuildStableOrder(
          arrays.air_pocket_keys,
          call.cell_place_count,
          nullptr,
          arrays.equation_blob_order,
          *arrays.order_buffers
      );
      !ordered.has_value()) {
    return std::unexpected(ToPressureFailure(ordered.error(), 0));
  }
  return {};
}

// For this file only: the exclusive prefix sum of the run flags in first_partial_of_group over the cell places, in
// place: entry i becomes the number of flags before position i, and entry cell_place_count the total.
std::expected<void, PressureFailure> ApplyPrefixSumOfFlags(const VolumeCorrectionCall& call, PressureArrays& arrays) {
  if (!arrays.order_buffers.has_value()) {
    return BuildFailure(PressureError::kInternalFault);
  }
  if (const std::expected<void, BufferError> summed = ComputeExclusivePrefixSum(
          arrays.first_partial_of_group,
          call.cell_place_count,
          arrays.first_partial_of_group,
          *arrays.order_buffers
      );
      !summed.has_value()) {
    return std::unexpected(ToPressureFailure(summed.error(), 0));
  }
  return {};
}

// For this file only: pass kPassVolumeCells on the CPU. The raw rate of every cell in ascending place; stops at the
// first failure, which is the lowest failure key of the GPU.
std::expected<void, PressureFailure>
ApplyRawRatesOnCpu(const VolumeCorrectionCall& call, const VolumeCorrectionWork& work) {
  for (std::uint32_t cell_place = 0; cell_place < call.cell_place_count; ++cell_place) {
    const std::uint64_t failure_key = ApplyRawRateAt(call, cell_place, work.raw_rates);
    if (failure_key != kNoFailureKey) {
      return std::unexpected(FindRawRateFailureIfKeyMatches(call, cell_place, failure_key));
    }
  }
  return {};
}

// For this file only: the label passes. Starts every cell with an equation at its own place and every other cell at
// kNoVolumeLabel, then lowers the labels over the joined pairs and by pointer jumping, pass after pass, until a pass
// changes nothing. Each pass lowers a label to the smallest label within one more joined pair, so a grid of n cells is
// settled after n passes and the pass that sees no change is the next: more than n + 2 passes contradicts the steps.
// Cost: a pass visits every face piece, so a blob whose cells lie against the order of the face pieces can take about
// one pass per cell, O(cells x face pieces) in the worst case. That is acceptable for this reference half of the CPU;
// note it before a large run is put on the CPU.
std::expected<void, PressureFailure>
ApplyLabelPassesOnCpu(const VolumeCorrectionCall& call, const VolumeCorrectionWork& work) {
  for (std::uint32_t cell_place = 0; cell_place < call.cell_place_count; ++cell_place) {
    WriteStartVolumeLabelAt(call, cell_place, work.labels);
  }
  const std::uint64_t pass_limit = std::uint64_t{call.cell_place_count} + 2;
  for (std::uint64_t pass = 0; pass < pass_limit; ++pass) {
    bool is_changed = false;
    for (std::uint32_t face_place = 0; face_place < call.face_place_count; ++face_place) {
      const PressureError error = ApplyJoinedVolumeLabelsAt(call, face_place, work.labels, &is_changed);
      if (error != PressureError::kNone) {
        return std::unexpected(ToVolumePieceFailure(error, face_place));
      }
    }
    for (std::uint32_t cell_place = 0; cell_place < call.cell_place_count; ++cell_place) {
      if (ApplyVolumePointerJumpAt(work.labels, cell_place)) {
        is_changed = true;
      }
    }
    if (!is_changed) {
      return {};
    }
  }
  // No input keeps the labels changing after n + 2 passes: each pass lowers some label while any is not settled.
  return BuildFailure(PressureError::kInternalFault, static_cast<double>(pass_limit));
}

// For this file only: the air ends. Clears the flag of every cell place, then every face piece that has an equation at
// one end and an air end at the other sets the flag of the blob.
void ApplyAirEndOffersOnCpu(const VolumeCorrectionCall& call, const VolumeCorrectionWork& work) {
  for (std::uint32_t cell_place = 0; cell_place < call.cell_place_count; ++cell_place) {
    work.has_air_end[cell_place] = 0;
  }
  for (std::uint32_t face_place = 0; face_place < call.face_place_count; ++face_place) {
    const std::uint32_t blob = FindAirEndBlobAt(call, work.labels, face_place);
    if (blob != kNoVolumeLabel) {
      work.has_air_end[blob] = 1;
    }
  }
}

// For this file only: the shifts of the sealed blobs: the keys, the stable order of the cells by blob, the run flags
// and their prefix sum, the extremes of each run, the bracket of each blob, then the 64 bisections, each over the run
// partials and the blobs' brackets (design steps 17 and 20).
std::expected<void, PressureFailure>
ApplyShiftsOnCpu(const VolumeCorrectionCall& call, const VolumeCorrectionWork& work, PressureArrays& arrays) {
  for (std::uint32_t cell_place = 0; cell_place < call.cell_place_count; ++cell_place) {
    WriteSealedKeyAt(work.labels, work.has_air_end, cell_place, work.sealed_keys);
  }
  if (const std::expected<void, PressureFailure> ordered = ApplyOrderOfCells(call, arrays); !ordered.has_value()) {
    return ordered;
  }
  for (std::uint32_t position = 0; position < call.cell_place_count; ++position) {
    work.run_indexes[position] = ComputeIsVolumeRunStartAt(work.sealed_keys, work.order, position) ? 1U : 0U;
  }
  if (const std::expected<void, PressureFailure> summed = ApplyPrefixSumOfFlags(call, arrays); !summed.has_value()) {
    return summed;
  }
  for (std::uint32_t position = 0; position < call.cell_place_count; ++position) {
    if (ComputeIsVolumeRunStartAt(work.sealed_keys, work.order, position)) {
      ApplyRunExtremesAt(call, work, position);
    }
  }
  for (std::uint32_t cell_place = 0; cell_place < call.cell_place_count; ++cell_place) {
    ApplyBracketAt(call, work, cell_place);
  }
  for (std::uint32_t bisection = 0; bisection < kBisectionCount; ++bisection) {
    for (std::uint32_t position = 0; position < call.cell_place_count; ++position) {
      WriteRunPartialAt(call, work, position);
    }
    for (std::uint32_t cell_place = 0; cell_place < call.cell_place_count; ++cell_place) {
      ApplyBisectionStepAt(call, work, cell_place);
    }
  }
  return {};
}

// For this file only: pass kPassVolumeContributions on the CPU. Every cell adds its term in ascending place; stops at
// the first failure, which is the lowest failure key of the GPU.
std::expected<void, PressureFailure>
ApplyContributionsOnCpu(const VolumeCorrectionCall& call, const VolumeCorrectionWork& work) {
  for (std::uint32_t cell_place = 0; cell_place < call.cell_place_count; ++cell_place) {
    const std::uint64_t failure_key = ApplyContributionAt(call, work, cell_place);
    if (failure_key != kNoFailureKey) {
      return std::unexpected(FindContributionFailureIfKeyMatches(call, work, cell_place, failure_key));
    }
  }
  return {};
}

// For this file only: the whole call on the CPU.
std::expected<void, PressureFailure>
ApplyPassesOnCpu(const VolumeCorrectionCall& call, const VolumeCorrectionWork& work, PressureArrays& arrays) {
  if (const std::expected<void, PressureFailure> rated = ApplyRawRatesOnCpu(call, work); !rated.has_value()) {
    return rated;
  }
  if (const std::expected<void, PressureFailure> labelled = ApplyLabelPassesOnCpu(call, work); !labelled.has_value()) {
    return labelled;
  }
  ApplyAirEndOffersOnCpu(call, work);
  if (const std::expected<void, PressureFailure> shifted = ApplyShiftsOnCpu(call, work, arrays); !shifted.has_value()) {
    return shifted;
  }
  return ApplyContributionsOnCpu(call, work);
}

// ---- The call in batches ----
//
// In the batched layout the passes of the CPU run batch by batch, in sweeps: a sweep loads every batch once, in order,
// and each batch visits the cell places or the face places that its range stores, in ascending order, so every pass
// that stops at its first failure reports the one-piece failure (the batches ascend). The geometry and the ratios stay
// whole on the processor. The sweeps are: 1 the raw rates, 2 the joins of the blobs, 3 the labels, 4 the air ends, 5
// the sealed cells, their runs and the brackets, then, when a sealed blob exists, 64 sweeps of the bisections (one for
// each bisection, as design 5 F says: each streams the raw rates and the labels, two cell arrays, through the loaded
// piece) and, last, the sweep that adds the contributions. A grid with no sealed blob runs 6 sweeps, one with a sealed
// blob 70. The bisection sums are those of the one-piece call: a run is one blob's cells in one cell block in ascending
// cell place, one running sum from +0.0, and a blob's total is the tree sum of its runs in ascending block, so no sum
// depends on how the grid is cut.

// For this file only: what the sweeps share.
struct BatchedVolume {
  const VolumeCorrectionCall* call = nullptr;
  const VolumeCorrectionWork* work = nullptr;
  PressureArrays* arrays = nullptr;
  PressureArrays* loaded = nullptr;
  SolveBatches* batches = nullptr;
};

// For this file only: one sweep: loads every batch once, in order (no cancel flag: the call has none), and runs
// `visit_batch(range)` after each, where `range` is the batch's blocks in the whole grid. Stops at the first failure.
template <typename VisitBatch>
std::expected<void, PressureFailure> ApplySweep(const BatchedVolume& volume, VisitBatch visit_batch) {
  const std::uint32_t batch_count = volume.batches->batch_count();
  for (std::uint32_t batch = 0; batch < batch_count; ++batch) {
    if (const std::expected<void, PressureFailure> loaded = LoadSolveBatch(nullptr, batch, *volume.batches);
        !loaded.has_value()) {
      return loaded;
    }
    if (const std::expected<void, PressureFailure> visited = visit_batch(volume.batches->range(batch));
        !visited.has_value()) {
      return visited;
    }
  }
  return {};
}

// For this file only: the cell places and face places of a block.
inline constexpr std::uint32_t kCellPlacesInBlock = static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
inline constexpr std::uint32_t kFacePlacesInBlock = static_cast<std::uint32_t>(grid::kFacePlacesPerBlock);

// NOLINTBEGIN(readability-function-cognitive-complexity)
// For this file only: sweeps 1 to 4. The raw rate of each cell (pass kPassVolumeCells, the first failing cell), the
// labels (each face piece that joins two equation cells joins their places in final_labels, and the label of an
// equation cell is then the smallest cell place of its blob, as the label passes leave it; the first failing face piece
// of the link stops the call, pass kPassVolumePieces), and the air ends (a blob that a face piece offers an air end has
// has_air_end 1 at its label).
std::expected<void, PressureFailure> ApplyRawRatesLabelsAndAirEnds(const BatchedVolume& volume) {
  const VolumeCorrectionCall& call = *volume.call;
  const VolumeCorrectionWork& work = *volume.work;
  PressureArrays& arrays = *volume.arrays;
  if (const std::expected<void, PressureFailure> rated = ApplySweep(
          volume,
          [&](const grid::CellBlockRange& range) -> std::expected<void, PressureFailure> {
            const std::uint32_t end_place = (range.first_block + range.block_count) * kCellPlacesInBlock;
            for (std::uint32_t cell_place = range.first_block * kCellPlacesInBlock; cell_place < end_place;
                 ++cell_place) {
              const std::uint64_t failure_key = ApplyRawRateAt(call, cell_place, work.raw_rates);
              if (failure_key != kNoFailureKey) {
                return std::unexpected(FindRawRateFailureIfKeyMatches(call, cell_place, failure_key));
              }
            }
            return {};
          }
      );
      !rated.has_value()) {
    return rated;
  }
  if (const std::expected<void, PressureFailure> reset = ResetFinalLabels(arrays.final_labels); !reset.has_value()) {
    return reset;
  }
  LabelJoinList joins(arrays.label_joins, arrays.final_labels);
  if (const std::expected<void, PressureFailure> joined = ApplySweep(
          volume,
          [&](const grid::CellBlockRange& range) -> std::expected<void, PressureFailure> {
            const std::uint32_t end_place = (range.first_block + range.block_count) * kFacePlacesInBlock;
            for (std::uint32_t face_place = range.first_block * kFacePlacesInBlock; face_place < end_place;
                 ++face_place) {
              const VolumePieceLink link = ComputeVolumePieceLink(call, face_place);
              if (link.error != PressureError::kNone) {
                return std::unexpected(ToVolumePieceFailure(link.error, face_place));
              }
              if (link.kind != VolumePieceKind::kJoinsTwoEquationCells) {
                continue;
              }
              if (const std::expected<void, PressureFailure> added = joins.Add(link.equation_cell, link.other_cell);
                  !added.has_value()) {
                return added;
              }
            }
            return {};
          }
      );
      !joined.has_value()) {
    return joined;
  }
  if (const std::expected<void, PressureFailure> flushed = joins.Flush(); !flushed.has_value()) {
    return flushed;
  }
  if (const std::expected<void, PressureFailure> labelled = ApplySweep(
          volume,
          [&](const grid::CellBlockRange& range) -> std::expected<void, PressureFailure> {
            const std::uint32_t end_place = (range.first_block + range.block_count) * kCellPlacesInBlock;
            for (std::uint32_t cell_place = range.first_block * kCellPlacesInBlock; cell_place < end_place;
                 ++cell_place) {
              const bool has_equation = ComputeHasEquation(call.cells[cell_place].content);
              work.labels[cell_place] = has_equation ? arrays.final_labels.data()[cell_place] : kNoVolumeLabel;
              work.has_air_end[cell_place] = 0;
            }
            return {};
          }
      );
      !labelled.has_value()) {
    return labelled;
  }
  return ApplySweep(volume, [&](const grid::CellBlockRange& range) -> std::expected<void, PressureFailure> {
    const std::uint32_t end_place = (range.first_block + range.block_count) * kFacePlacesInBlock;
    for (std::uint32_t face_place = range.first_block * kFacePlacesInBlock; face_place < end_place; ++face_place) {
      const std::uint32_t blob = FindAirEndBlobAt(call, work.labels, face_place);
      if (blob != kNoVolumeLabel) {
        work.has_air_end[blob] = 1;
      }
    }
    return {};
  });
}
// NOLINTEND(readability-function-cognitive-complexity)

// For this file only: whether the cells of the block before `place_in_block` hold a cell of the sealed blob `key`: the
// cell at `place_in_block` is then not the first of its run.
bool ComputeIsKeySeenInBlock(
    const std::uint64_t* sealed_keys,
    std::uint32_t first_cell_place,
    std::uint32_t place_in_block
) {
  const std::uint64_t key = sealed_keys[first_cell_place + place_in_block];
  for (std::uint32_t earlier = 0; earlier < place_in_block; ++earlier) {
    if (sealed_keys[first_cell_place + earlier] == key) {
      return true;
    }
  }
  return false;
}

// For this file only: sweep 5. Writes the sealed key of each cell (WriteSealedKeyAt), counts the runs of each sealed
// blob in the block of each cell into first_partial_of_group at the blob's label (a run is the cells of one blob in one
// cell block), and takes the lowest and the highest raw rate of each blob into lower_shifts and upper_shifts at its
// label, which are its bracket (the same numbers as the extremes of its runs). Then the prefix sum over the cell places
// turns the counts into the start of each blob's runs, and each blob's middle shift is the middle of its bracket.
// Returns the number of runs of every sealed blob together: 0 when no blob is sealed.
std::expected<std::uint32_t, PressureFailure> ApplySealedCellsAndBrackets(const BatchedVolume& volume) {
  const VolumeCorrectionCall& call = *volume.call;
  const VolumeCorrectionWork& work = *volume.work;
  PressureArrays& arrays = *volume.arrays;
  for (std::uint32_t cell_place = 0; cell_place < call.cell_place_count; ++cell_place) {
    work.run_indexes[cell_place] = 0;
    work.lower_shifts[cell_place] = std::numeric_limits<double>::infinity();
    work.upper_shifts[cell_place] = -std::numeric_limits<double>::infinity();
    work.middle_shifts[cell_place] = 0.0;
  }
  work.run_indexes[call.cell_place_count] = 0;
  if (const std::expected<void, PressureFailure> swept = ApplySweep(
          volume,
          [&](const grid::CellBlockRange& range) -> std::expected<void, PressureFailure> {
            for (std::uint32_t block = range.first_block; block < range.first_block + range.block_count; ++block) {
              const std::uint32_t first_cell_place = block * kCellPlacesInBlock;
              for (std::uint32_t place_in_block = 0; place_in_block < kCellPlacesInBlock; ++place_in_block) {
                WriteSealedKeyAt(work.labels, work.has_air_end, first_cell_place + place_in_block, work.sealed_keys);
              }
              for (std::uint32_t place_in_block = 0; place_in_block < kCellPlacesInBlock; ++place_in_block) {
                const std::uint32_t cell_place = first_cell_place + place_in_block;
                if (work.sealed_keys[cell_place] == kNoSealedKey) {
                  continue;
                }
                const auto label = static_cast<std::uint32_t>(work.sealed_keys[cell_place]);
                work.lower_shifts[label] = math::Min(work.lower_shifts[label], work.raw_rates[cell_place]);
                work.upper_shifts[label] = math::Max(work.upper_shifts[label], work.raw_rates[cell_place]);
                if (!ComputeIsKeySeenInBlock(work.sealed_keys, first_cell_place, place_in_block)) {
                  ++work.run_indexes[label];
                }
              }
            }
            return {};
          }
      );
      !swept.has_value()) {
    return std::unexpected(swept.error());
  }
  if (!arrays.order_buffers.has_value()) {
    return BuildFailure(PressureError::kInternalFault);
  }
  if (const std::expected<void, BufferError> summed = ComputeExclusivePrefixSum(
          arrays.first_partial_of_group,
          call.cell_place_count,
          arrays.first_partial_of_group,
          *arrays.order_buffers
      );
      !summed.has_value()) {
    return std::unexpected(ToPressureFailure(summed.error(), 0));
  }
  for (std::uint32_t cell_place = 0; cell_place < call.cell_place_count; ++cell_place) {
    if (work.sealed_keys[cell_place] == cell_place) {
      work.middle_shifts[cell_place] = ComputeMiddleShift(work.lower_shifts[cell_place], work.upper_shifts[cell_place]);
    }
  }
  return work.run_indexes[call.cell_place_count];
}

// For this file only: one bisection sweep. Each batch streams the raw rates and the labels of its loaded blocks to the
// loaded arrays (the two cell arrays of the sweep, WriteBatchValues) and, for each block of its range in ascending
// order, adds filled_volume x ComputeClampedRate(raw - middle shift of the blob, max_rate) of each sealed cell, in
// ascending cell place, to the partial of the cell's run, found from the start of the blob's runs and the count of runs
// of the blob that the sweep has met (the blocks ascend, so a blob's runs are met in ascending block). `run_partials`
// must be 0 and `next_run` 0 at the start of the sweep.
std::expected<void, PressureFailure>
ApplyBisectionSweep(const BatchedVolume& volume, std::uint32_t* next_run_of_label) {
  const VolumeCorrectionCall& call = *volume.call;
  const VolumeCorrectionWork& work = *volume.work;
  PressureArrays& arrays = *volume.arrays;
  PressureArrays& loaded = *volume.loaded;
  return ApplySweep(volume, [&](const grid::CellBlockRange& range) -> std::expected<void, PressureFailure> {
    if (const std::expected<void, PressureFailure> sent =
            WriteBatchValues(arrays.solve_vectors[0], kCellPlacesInBlock, *volume.batches, loaded.solve_vectors[0]);
        !sent.has_value()) {
      return sent;
    }
    if (const std::expected<void, PressureFailure> sent =
            WriteBatchValues(arrays.blob_labels, kCellPlacesInBlock, *volume.batches, loaded.blob_labels);
        !sent.has_value()) {
      return sent;
    }
    const grid::CellBlockRange range_in_piece = volume.batches->loaded_piece().range();
    for (std::uint32_t block_in_range = 0; block_in_range < range.block_count; ++block_in_range) {
      const std::uint32_t first_cell_place = (range.first_block + block_in_range) * kCellPlacesInBlock;
      const std::uint32_t first_loaded_place = (range_in_piece.first_block + block_in_range) * kCellPlacesInBlock;
      std::array<std::uint32_t, kCellPlacesInBlock> seen_labels{};
      std::array<std::uint32_t, kCellPlacesInBlock> runs_of_seen_labels{};
      std::uint32_t seen_count = 0;
      for (std::uint32_t place_in_block = 0; place_in_block < kCellPlacesInBlock; ++place_in_block) {
        const std::uint32_t label = loaded.blob_labels.data()[first_loaded_place + place_in_block];
        const bool is_sealed = label != kNoVolumeLabel && work.has_air_end[label] == 0;
        if (!is_sealed) {
          continue;
        }
        std::uint32_t seen_index = 0;
        while (seen_index < seen_count && seen_labels[seen_index] != label) {
          ++seen_index;
        }
        if (seen_index == seen_count) {
          seen_labels[seen_count] = label;
          runs_of_seen_labels[seen_count] = arrays.first_partial_of_group.data()[label] + next_run_of_label[label];
          ++next_run_of_label[label];
          ++seen_count;
        }
        const double raw_rate = loaded.solve_vectors[0].data()[first_loaded_place + place_in_block];
        const double clamped_rate = ComputeClampedRate(raw_rate - work.middle_shifts[label], call.max_rate);
        work.run_partials[runs_of_seen_labels[seen_index]] +=
            call.cells[first_cell_place + place_in_block].filled_volume * clamped_rate;
      }
    }
    return {};
  });
}

// For this file only: the 64 bisections of the shifts of the sealed blobs, one sweep for each, with the step of each
// between two sweeps on the processor: for each sealed blob in ascending label, the tree sum of its run partials in
// ascending block and the move of its bracket (ApplyBisectionStepAt, on the runs that the sweep wrote).
std::expected<void, PressureFailure> ApplyBisectionsInBatches(const BatchedVolume& volume, std::uint32_t run_count) {
  const VolumeCorrectionCall& call = *volume.call;
  const VolumeCorrectionWork& work = *volume.work;
  PressureArrays& arrays = *volume.arrays;
  for (std::uint32_t bisection = 0; bisection < kBisectionCount; ++bisection) {
    for (std::uint32_t run = 0; run < run_count; ++run) {
      work.run_partials[run] = 0.0;
    }
    for (std::uint32_t cell_place = 0; cell_place < call.cell_place_count; ++cell_place) {
      arrays.equation_blob_order.data()[cell_place] = 0;
    }
    if (const std::expected<void, PressureFailure> swept =
            ApplyBisectionSweep(volume, arrays.equation_blob_order.data());
        !swept.has_value()) {
      return swept;
    }
    for (std::uint32_t cell_place = 0; cell_place < call.cell_place_count; ++cell_place) {
      if (work.sealed_keys[cell_place] != cell_place) {
        continue;
      }
      const std::uint32_t first_run = work.run_indexes[cell_place];
      const std::uint32_t end_run = work.run_indexes[cell_place + 1];
      const double* blob_partials = work.run_partials + first_run;
      const double total = math::TreeSumOf(end_run - first_run, [blob_partials](std::size_t run) {
        return blob_partials[run];
      });
      if (total > 0.0) {
        work.lower_shifts[cell_place] = work.middle_shifts[cell_place];
      } else {
        work.upper_shifts[cell_place] = work.middle_shifts[cell_place];
      }
      work.middle_shifts[cell_place] = ComputeMiddleShift(work.lower_shifts[cell_place], work.upper_shifts[cell_place]);
    }
  }
  return {};
}

// For this file only: the whole call in the batched layout, on the CPU: the sweeps of the notes above. Fails as the
// one-piece passes do, with the first failure of the passes in order (cell, face piece, cell again), at the lowest
// item.
std::expected<void, PressureFailure>
ApplyPassesInBatches(const VolumeCorrectionCall& call, const VolumeCorrectionWork& work, PressureBuffers& buffers) {
  PressureArrays* loaded = FindLoadedPressureArrays(buffers);
  SolveBatches* batches = FindMutableSolveBatches(buffers);
  if (loaded == nullptr || batches == nullptr || loaded->solve_vectors.empty()) {
    return BuildFailure(PressureError::kInternalFault);
  }
  const BatchedVolume volume = {
      .call = &call,
      .work = &work,
      .arrays = &ToPressureArrays(buffers),
      .loaded = loaded,
      .batches = batches,
  };
  if (const std::expected<void, PressureFailure> prepared = ApplyRawRatesLabelsAndAirEnds(volume);
      !prepared.has_value()) {
    return prepared;
  }
  const std::expected<std::uint32_t, PressureFailure> run_count = ApplySealedCellsAndBrackets(volume);
  if (!run_count.has_value()) {
    return std::unexpected(run_count.error());
  }
  if (*run_count > 0) {
    if (const std::expected<void, PressureFailure> bisected = ApplyBisectionsInBatches(volume, *run_count);
        !bisected.has_value()) {
      return bisected;
    }
  }
  return ApplySweep(volume, [&](const grid::CellBlockRange& range) -> std::expected<void, PressureFailure> {
    const std::uint32_t end_place = (range.first_block + range.block_count) * kCellPlacesInBlock;
    for (std::uint32_t cell_place = range.first_block * kCellPlacesInBlock; cell_place < end_place; ++cell_place) {
      const std::uint64_t failure_key = ApplyContributionAt(call, work, cell_place);
      if (failure_key != kNoFailureKey) {
        return std::unexpected(FindContributionFailureIfKeyMatches(call, work, cell_place, failure_key));
      }
    }
    return {};
  });
}

#if defined(FLUIDITY_HAS_GPU)
// For this file only: the failure of a GPU call that did not end as kDone.
PressureFailure ToGpuFailure(RunOnCallStatus status) {
  // A launch asks for no memory, so no bytes are asked.
  return ToPressureFailure(ToBufferError(status), 0);
}

// For this file only: the failure of a buffer call, with `bytes` the bytes asked.
std::unexpected<PressureFailure> BuildBufferFailure(BufferError error, std::uint64_t bytes) {
  return std::unexpected(ToPressureFailure(error, bytes));
}

// For this file only: reads the state of the call from the GPU. The copy waits for the GPU, so it also reports an error
// of the work before it.
std::expected<VolumeCorrectionGpuState, PressureFailure> ReadGpuState(const Buffer<VolumeCorrectionGpuState>& state) {
  VolumeCorrectionGpuState on_cpu;
  const std::expected<void, BufferError> read = ReadBuffer<VolumeCorrectionGpuState>(state, std::span(&on_cpu, 1));
  if (!read.has_value()) {
    return BuildBufferFailure(read.error(), kVolumeCorrectionGpuStateBytes);
  }
  return on_cpu;
}

// For this file only: the failure the state holds after a pass whose items offer keys, or success when the status
// record holds none. The smallest key is the CPU half's first failure, since the key orders by pass, then place. The
// key kInternalFaultFailureKey is the fault; a key that no thread holds leaves the fault the state started with.
std::expected<void, PressureFailure> ReportFailureOfState(
    const VolumeCorrectionCall& call,
    const VolumeCorrectionWork& work,
    Buffer<VolumeCorrectionGpuState>& state
) {
  const std::expected<VolumeCorrectionGpuState, PressureFailure> found = ReadGpuState(state);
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
  if (const RunOnCallStatus started = WriteVolumeCorrectionFailureOnGpu(call, work, failure_key, state.data());
      started != RunOnCallStatus::kDone) {
    return std::unexpected(ToGpuFailure(started));
  }
  const std::expected<VolumeCorrectionGpuState, PressureFailure> written = ReadGpuState(state);
  if (!written.has_value()) {
    return std::unexpected(written.error());
  }
  return std::unexpected(written->failure);
}

// For this file only: the label passes on the GPU. One pass is two launches and the device flag; the CPU reads the flag
// and the status after each pass and stops at the first pass that lowered no label. The pair launch stores with an
// atomic minimum, so the bound is the CPU's: after pass k every label is at most the smallest start label within k
// joined pairs, and more than n + 2 passes contradicts the steps, as on the CPU.
std::expected<void, PressureFailure> ApplyLabelPassesOnGpu(
    const VolumeCorrectionCall& call,
    const VolumeCorrectionWork& work,
    Buffer<VolumeCorrectionGpuState>& state
) {
  if (const RunOnCallStatus started = WriteStartVolumeLabelsOnGpu(call, work); started != RunOnCallStatus::kDone) {
    return std::unexpected(ToGpuFailure(started));
  }
  const std::uint64_t pass_limit = std::uint64_t{call.cell_place_count} + 2;
  for (std::uint64_t pass = 0; pass < pass_limit; ++pass) {
    if (const RunOnCallStatus passed = ApplyVolumeLabelPassOnGpu(call, work, state.data());
        passed != RunOnCallStatus::kDone) {
      return std::unexpected(ToGpuFailure(passed));
    }
    const std::expected<VolumeCorrectionGpuState, PressureFailure> found = ReadGpuState(state);
    if (!found.has_value()) {
      return std::unexpected(found.error());
    }
    if (found->status.failure_key != kNoFailureKey) {
      return ReportFailureOfState(call, work, state);
    }
    if (found->is_label_lowered == 0) {
      return {};
    }
  }
  return BuildFailure(PressureError::kInternalFault, static_cast<double>(pass_limit));
}

// For this file only: the shifts of the sealed blobs on the GPU, the same chain as ApplyShiftsOnCpu with a launch for
// each loop.
std::expected<void, PressureFailure>
ApplyShiftsOnGpu(const VolumeCorrectionCall& call, const VolumeCorrectionWork& work, PressureArrays& arrays) {
  if (const RunOnCallStatus keyed = WriteSealedKeysOnGpu(call, work); keyed != RunOnCallStatus::kDone) {
    return std::unexpected(ToGpuFailure(keyed));
  }
  if (const std::expected<void, PressureFailure> ordered = ApplyOrderOfCells(call, arrays); !ordered.has_value()) {
    return ordered;
  }
  if (const RunOnCallStatus marked = WriteRunFlagsOnGpu(call, work); marked != RunOnCallStatus::kDone) {
    return std::unexpected(ToGpuFailure(marked));
  }
  if (const std::expected<void, PressureFailure> summed = ApplyPrefixSumOfFlags(call, arrays); !summed.has_value()) {
    return summed;
  }
  if (const RunOnCallStatus extremes = WriteRunExtremesOnGpu(call, work); extremes != RunOnCallStatus::kDone) {
    return std::unexpected(ToGpuFailure(extremes));
  }
  if (const RunOnCallStatus bracketed = WriteBracketsOnGpu(call, work); bracketed != RunOnCallStatus::kDone) {
    return std::unexpected(ToGpuFailure(bracketed));
  }
  if (const RunOnCallStatus bisected = ApplyBisectionsOnGpu(call, work); bisected != RunOnCallStatus::kDone) {
    return std::unexpected(ToGpuFailure(bisected));
  }
  return {};
}

// For this file only: the whole call on the GPU. A failing pass ends the call before the next one: the failure is the
// one with the smallest key, the CPU half's first.
std::expected<void, PressureFailure>
ApplyPassesOnGpu(const VolumeCorrectionCall& call, const VolumeCorrectionWork& work, PressureArrays& arrays) {
  auto built = BuildBuffer<VolumeCorrectionGpuState>(RunOn::kGpu, 1);
  if (!built.has_value()) {
    return BuildBufferFailure(built.error(), kVolumeCorrectionGpuStateBytes);
  }
  Buffer<VolumeCorrectionGpuState> state = std::move(*built);
  if (const RunOnCallStatus reset = ResetVolumeCorrectionStateOnGpu(state.data()); reset != RunOnCallStatus::kDone) {
    return std::unexpected(ToGpuFailure(reset));
  }
  if (const RunOnCallStatus rated = ApplyRawRatesOnGpu(call, work, state.data()); rated != RunOnCallStatus::kDone) {
    return std::unexpected(ToGpuFailure(rated));
  }
  if (const std::expected<void, PressureFailure> reported = ReportFailureOfState(call, work, state);
      !reported.has_value()) {
    return reported;
  }
  if (const std::expected<void, PressureFailure> labelled = ApplyLabelPassesOnGpu(call, work, state);
      !labelled.has_value()) {
    return labelled;
  }
  if (const RunOnCallStatus offered = ApplyAirEndOffersOnGpu(call, work); offered != RunOnCallStatus::kDone) {
    return std::unexpected(ToGpuFailure(offered));
  }
  if (const std::expected<void, PressureFailure> shifted = ApplyShiftsOnGpu(call, work, arrays); !shifted.has_value()) {
    return shifted;
  }
  if (const RunOnCallStatus added = ApplyContributionsOnGpu(call, work, state.data());
      added != RunOnCallStatus::kDone) {
    return std::unexpected(ToGpuFailure(added));
  }
  return ReportFailureOfState(call, work, state);
}
#endif

// For this file only: the whole call on the processor `run_on`.
std::expected<void, PressureFailure> ApplyPassesOnProcessor(
    [[maybe_unused]] RunOn run_on,
    const VolumeCorrectionCall& call,
    const VolumeCorrectionWork& work,
    PressureBuffers& buffers
) {
  PressureArrays& arrays = ToPressureArrays(buffers);
  if (FindSolveBatches(buffers) != nullptr) {
    return ApplyPassesInBatches(call, work, buffers);
  }
#if defined(FLUIDITY_HAS_GPU)
  if (run_on != RunOn::kCpu) {
    return ApplyPassesOnGpu(call, work, arrays);
  }
#endif
  return ApplyPassesOnCpu(call, work, arrays);
}

}  // namespace

std::expected<void, PressureFailure> ComputeVolumeCorrectionRate(
    const grid::StaggeredGrid& grid,
    const GeometrySnapshot& geometry,
    const grid::CellValues<double>& sensed_volume_ratio,
    const grid::CellValues<double>& target_volume_ratio,
    const VolumeCorrectionSettings& settings,
    grid::CellValues<double>& added_volume_rate,
    PressureBuffers& buffers
) {
  // Steps: 1 check the pointers and settings  2 check the geometry's mark  3 check the arrays are of the grid  4 check
  //   the sizes  5 check the processors  6 raw rates  7 label the blobs  8 find the air ends  9 shifts of the sealed
  //   blobs  10 add the rates
  // Steps 1 to 5 change nothing.
  if (const std::expected<void, PressureFailure> checked = CheckPointersAndSettings(geometry, settings);
      !checked.has_value()) {
    return checked;
  }
  if (const std::expected<void, PressureFailure> checked = CheckGeometryIsOfThisTry(geometry); !checked.has_value()) {
    return checked;
  }
  const VolumeArrays volume_arrays = {
      .geometry = &geometry,
      .sensed_volume_ratio = &sensed_volume_ratio,
      .target_volume_ratio = &target_volume_ratio,
      .added_volume_rate = &added_volume_rate,
  };
  if (const std::expected<void, PressureFailure> checked = CheckArraysAreOfTheGrid(grid, volume_arrays, buffers);
      !checked.has_value()) {
    return checked;
  }
  PressureArrays& arrays = ToPressureArrays(buffers);
  if (const std::expected<void, PressureFailure> checked = CheckSizes(grid, arrays); !checked.has_value()) {
    return checked;
  }
  if (const std::expected<void, PressureFailure> checked = CheckProcessors(grid, volume_arrays, buffers);
      !checked.has_value()) {
    return checked;
  }
  if (const std::expected<void, PressureFailure> checked = CheckBatchesAreCutForGrid(grid, buffers);
      !checked.has_value()) {
    return checked;
  }

  const RunOn run_on = grid.run_on();
  const GeometrySnapshotOnProcessor geometry_on_processor = ToGeometrySnapshotOnProcessor(geometry);
  const VolumeCorrectionCall call = {
      .tables = grid.tables(run_on),
      .cells = geometry_on_processor.cells,
      .face_pieces = geometry_on_processor.face_pieces,
      .sensed_volume_ratio = sensed_volume_ratio.data(),
      .target_volume_ratio = target_volume_ratio.data(),
      .correction_duration = settings.correction_duration,
      .max_rate = settings.max_rate,
      .cell_place_count = grid.counts().cell_blocks * static_cast<std::uint32_t>(grid::kCellPlacesPerBlock),
      .face_place_count = grid.counts().cell_blocks * static_cast<std::uint32_t>(grid::kFacePlacesPerBlock),
  };
  const VolumeCorrectionWork work = {
      .raw_rates = arrays.solve_vectors[0].data(),
      .labels = arrays.blob_labels.data(),
      .has_air_end = arrays.connection_flags.data(),
      .sealed_keys = arrays.air_pocket_keys.data(),
      .order = arrays.equation_blob_order.data(),
      .run_indexes = arrays.first_partial_of_group.data(),
      .run_partials = arrays.block_partials.data(),
      .run_lowest_rates = arrays.solve_vectors[1].data(),
      .run_highest_rates = arrays.solve_vectors[2].data(),
      .lower_shifts = arrays.solve_vectors[3].data(),
      .upper_shifts = arrays.solve_vectors[4].data(),
      .middle_shifts = arrays.solve_vectors[5].data(),
      .added_volume_rate = added_volume_rate.data(),
  };
  return ApplyPassesOnProcessor(run_on, call, work, buffers);
}

}  // namespace fluidity::pressure
