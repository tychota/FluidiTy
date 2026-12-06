#include <cstddef>
#include <cstdint>
#include <expected>

#include "fluidity/base/buffer.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/scalar_math.h"
#include "fluidity/base/stable_order.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/pressure/failure_mapping.h"
#include "fluidity/pressure/geometry_snapshot.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/liquid_surface.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_status_record.h"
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
    PressureArrays& arrays
) {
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
  return ApplyPassesOnProcessor(run_on, call, work, arrays);
}

}  // namespace fluidity::pressure
