#include <cstdint>
#include <expected>

#include "fluidity/base/run_on.h"
#include "fluidity/base/scalar_math.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/pressure/carried_pressure.h"
#include "fluidity/pressure/carried_pressure_steps.h"
#include "fluidity/pressure/liquid_surface.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_error.h"

#if defined(FLUIDITY_HAS_GPU)
#include "fluidity/base/buffer.h"
#include "fluidity/base/run_on_call.h"
#include "fluidity/pressure/carried_pressure_gpu.h"
#include "fluidity/pressure/failure_mapping.h"
#endif

namespace fluidity::pressure {
namespace {

// For this file only: a failure of a kind without a place.
std::unexpected<PressureFailure> BuildFailure(PressureError error, double magnitude = 0) {
  return std::unexpected(PressureFailure{.error = error, .magnitude = magnitude});
}

// For this file only: step 1. Checks the step, the fallback and the range: a finite step that is not negative, a finite
// fallback pressure, and blocks inside the grid.
std::expected<void, PressureFailure> CheckSettingsAndRange(
    const grid::StaggeredGrid& staggered_grid,
    grid::CellBlockRange blocks,
    double step_duration,
    double fallback_pressure
) {
  const bool is_step_valid = math::IsFinite(step_duration) && step_duration >= 0;
  if (!is_step_valid) {
    return BuildFailure(PressureError::kBadInput, step_duration);
  }
  if (!math::IsFinite(fallback_pressure)) {
    return BuildFailure(PressureError::kBadInput, fallback_pressure);
  }
  const std::uint64_t range_end = std::uint64_t{blocks.first_block} + blocks.block_count;
  if (range_end > staggered_grid.counts().cell_blocks) {
    return BuildFailure(PressureError::kBadInput, static_cast<double>(range_end));
  }
  return {};
}

// For this file only: whether values are bound to the grid's version and block count.
template <typename Values>
bool ComputeIsBoundToGrid(const Values& values, const grid::StaggeredGrid& staggered_grid) {
  return values.grid_version().value == staggered_grid.version().value
      && values.block_count() == staggered_grid.counts().cell_blocks;
}

// For this file only: step 2. Every array is bound to the grid's version and block count, the buffers were built for at
// least as many blocks as the grid has, and the carried pressure is not the array that is read.
std::expected<void, PressureFailure> CheckArrays(
    const grid::StaggeredGrid& staggered_grid,
    const grid::CellValues<double>& committed_pressure,
    const grid::CellValues<std::uint8_t>& has_committed_pressure,
    const grid::FaceValues<double>& committed_velocity,
    const grid::CellValues<double>& carried_pressure,
    const PressureBuffers& buffers
) {
  const std::uint32_t block_count = staggered_grid.counts().cell_blocks;
  const bool is_everything_bound = ComputeIsBoundToGrid(committed_pressure, staggered_grid)
      && ComputeIsBoundToGrid(has_committed_pressure, staggered_grid)
      && ComputeIsBoundToGrid(committed_velocity, staggered_grid)
      && ComputeIsBoundToGrid(carried_pressure, staggered_grid);
  const std::uint32_t buffer_block_count = buffers.max_cells() / static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
  if (!is_everything_bound || block_count > buffer_block_count) {
    return BuildFailure(PressureError::kWrongGridVersion, static_cast<double>(block_count));
  }
  // Each cell reads the committed pressure of other cells, so writing the carried pressure over it would feed later
  // cells with carried values.
  if (carried_pressure.data() == committed_pressure.data()) {
    return BuildFailure(PressureError::kBadInput);
  }
  return {};
}

// For this file only: step 3. The grid, the buffers and every array are on one processor, and that processor can run:
// the CPU, or a GPU in a build with GPU code and a usable GPU.
std::expected<void, PressureFailure> CheckProcessors(
    const grid::StaggeredGrid& staggered_grid,
    const grid::CellValues<double>& committed_pressure,
    const grid::CellValues<std::uint8_t>& has_committed_pressure,
    const grid::FaceValues<double>& committed_velocity,
    const grid::CellValues<double>& carried_pressure,
    const PressureBuffers& buffers
) {
  const RunOn run_on = staggered_grid.run_on();
  const bool are_arrays_on_one_processor = committed_pressure.run_on() == run_on
      && has_committed_pressure.run_on() == run_on && committed_velocity.run_on() == run_on
      && carried_pressure.run_on() == run_on;
  if (!are_arrays_on_one_processor) {
    return BuildFailure(PressureError::kRunOnCallFailed);
  }
  return CheckCallIsOnOneProcessor(run_on, buffers.run_on(), run_on);
}

// For this file only: step 4 on the CPU. Carries the cells of the range in ascending place and stops at the first
// failure, which is the lowest failure key of the GPU.
std::expected<void, PressureFailure> ApplyCarriedPressureOnCpu(const CarriedPressureCall& call) {
  const std::uint64_t item_count =
      std::uint64_t{call.blocks.block_count} * static_cast<std::uint64_t>(grid::kCellPlacesPerBlock);
  for (std::uint64_t item = 0; item < item_count; ++item) {
    const PressureFailure failure = ApplyCarriedPressureAt(call, item);
    if (failure.error != PressureError::kNone) {
      return std::unexpected(failure);
    }
  }
  return {};
}

#if defined(FLUIDITY_HAS_GPU)
// For this file only: step 4 on the GPU.
std::expected<void, PressureFailure> RunCarriedPressureOnGpu(const CarriedPressureCall& call) {
  PressureFailure failure;
  const RunOnCallStatus status = CarriedPressureOnGpu(call, &failure);
  if (status != RunOnCallStatus::kDone) {
    return std::unexpected(ToPressureFailure(ToBufferError(status), kCarriedPressureGpuStateBytes));
  }
  if (failure.error != PressureError::kNone) {
    return std::unexpected(failure);
  }
  return {};
}
#endif

// For this file only: step 4 on the processor `run_on`.
std::expected<void, PressureFailure> ApplyCarriedPressureOnProcessor(const CarriedPressureCall& call, RunOn run_on) {
  if (run_on == RunOn::kGpu) {
#if defined(FLUIDITY_HAS_GPU)
    return RunCarriedPressureOnGpu(call);
#else
    // Without GPU code CheckCanRunOn never accepts the GPU, so no caller reaches this.
    return BuildFailure(PressureError::kRunOnCallFailed);
#endif
  }
  return ApplyCarriedPressureOnCpu(call);
}

}  // namespace

std::expected<void, PressureFailure> ComputeCarriedPressure(
    const grid::StaggeredGrid& grid,
    grid::CellBlockRange blocks,
    const grid::CellValues<double>& committed_pressure,
    const grid::CellValues<std::uint8_t>& has_committed_pressure,
    const grid::FaceValues<double>& committed_velocity,
    double step_duration,
    double fallback_pressure,
    grid::CellValues<double>& carried_pressure,
    // NOLINTNEXTLINE(misc-const-correctness): the design's signature, the same buffers argument as every pressure call.
    PressureBuffers& buffers
) {
  // Steps: 1 check the settings and the range  2 check the arrays  3 check the processors  4 carry the cells
  // Steps 1 to 3 change nothing.
  if (const std::expected<void, PressureFailure> checked =
          CheckSettingsAndRange(grid, blocks, step_duration, fallback_pressure);
      !checked.has_value()) {
    return checked;
  }
  if (const std::expected<void, PressureFailure> checked =
          CheckArrays(grid, committed_pressure, has_committed_pressure, committed_velocity, carried_pressure, buffers);
      !checked.has_value()) {
    return checked;
  }
  if (const std::expected<void, PressureFailure> checked = CheckProcessors(
          grid,
          committed_pressure,
          has_committed_pressure,
          committed_velocity,
          carried_pressure,
          buffers
      );
      !checked.has_value()) {
    return checked;
  }

  // Step 4: every cell place of the range, on the processor of the grid.
  const RunOn run_on = grid.run_on();
  const CarriedPressureCall call = {
      .tables = grid.tables(run_on),
      .blocks = blocks,
      .committed_pressure = committed_pressure.data(),
      .has_committed_pressure = has_committed_pressure.data(),
      .committed_velocity = committed_velocity.data(),
      .step_duration = step_duration,
      .fallback_pressure = fallback_pressure,
      .carried_pressure = carried_pressure.data(),
  };
  return ApplyCarriedPressureOnProcessor(call, run_on);
}

}  // namespace fluidity::pressure
