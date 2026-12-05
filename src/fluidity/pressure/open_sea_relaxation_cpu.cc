#include <cstdint>
#include <expected>

#include "fluidity/base/axis.h"
#include "fluidity/base/check_can_run_on.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/scalar_math.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/pressure/failure_mapping.h"
#include "fluidity/pressure/open_sea.h"
#include "fluidity/pressure/open_sea_relaxation_steps.h"
#include "fluidity/pressure/pressure_error.h"

#if defined(FLUIDITY_HAS_GPU)
#include "fluidity/base/buffer.h"
#include "fluidity/base/run_on_call.h"
#include "fluidity/pressure/open_sea_relaxation_gpu.h"
#endif

namespace fluidity::pressure {
namespace {

// For this file only: the axis a domain side lies on, and whether it is the low side of that axis.
struct SideOnAxis {
  Axis axis;
  bool is_low;
};

SideOnAxis ToSideOnAxis(contact::DomainSide side) {
  switch (side) {
    case contact::DomainSide::kLeft:
      return {.axis = Axis::kX, .is_low = true};
    case contact::DomainSide::kRight:
      return {.axis = Axis::kX, .is_low = false};
    case contact::DomainSide::kFront:
      return {.axis = Axis::kY, .is_low = true};
    case contact::DomainSide::kBack:
      return {.axis = Axis::kY, .is_low = false};
    case contact::DomainSide::kBottom:
      return {.axis = Axis::kZ, .is_low = true};
    case contact::DomainSide::kTop:
      break;
  }
  return {.axis = Axis::kZ, .is_low = false};
}

// For this file only: the zone along `side` of the box, `width` m wide, measured into the domain from the side. The
// zone runs along the axis of the side: its side coordinate is the box's low or high corner on that axis, and its inner
// edge lies `width` m into the box.
OpenSeaZone BuildZone(const contact::DomainBox& domain_box, contact::DomainSide side, double width, double pull_rate) {
  const SideOnAxis on_axis = ToSideOnAxis(side);
  const double side_coordinate =
      math::ComputeAlongAxis(on_axis.is_low ? domain_box.low_corner : domain_box.high_corner, on_axis.axis);
  return {
      .axis = on_axis.axis,
      .side_coordinate = side_coordinate,
      .inner_coordinate = on_axis.is_low ? side_coordinate + width : side_coordinate - width,
      .pull_rate = pull_rate,
  };
}

// For this file only: the one failure of a kind without a place.
std::unexpected<PressureFailure> BuildFailure(PressureError error) {
  return std::unexpected(PressureFailure{.error = error});
}

// For this file only: step 1. Checks the step and the range: finite times, a step that is not negative, and blocks
// inside the grid.
std::expected<void, PressureFailure> CheckStepAndRange(
    const grid::StaggeredGrid& staggered_grid,
    grid::CellBlockRange blocks,
    double step_end_time,
    double step_duration
) {
  const bool is_step_valid = math::IsFinite(step_end_time) && math::IsFinite(step_duration) && step_duration >= 0;
  const std::uint64_t range_end = std::uint64_t{blocks.first_block} + blocks.block_count;
  const bool is_range_inside = range_end <= staggered_grid.counts().cell_blocks;
  if (!is_step_valid || !is_range_inside) {
    return BuildFailure(PressureError::kBadInput);
  }
  return {};
}

// For this file only: step 2. Checks that the velocity is bound to this grid version and to as many blocks as the grid
// has.
std::expected<void, PressureFailure>
CheckVelocityIsOfGrid(const grid::StaggeredGrid& staggered_grid, const grid::FaceValues<double>& velocity) {
  const std::expected<void, grid::GridFailure> version_checked =
      grid::CheckGridVersion(staggered_grid, velocity.grid_version());
  if (!version_checked.has_value()) {
    return std::unexpected(ToPressureFailure(version_checked.error()));
  }
  if (velocity.block_count() != staggered_grid.counts().cell_blocks) {
    return BuildFailure(PressureError::kWrongGridVersion);
  }
  return {};
}

// For this file only: step 3. Checks that the velocity is on the processor of the grid and that the processor can run.
std::expected<void, PressureFailure>
CheckProcessor(const grid::StaggeredGrid& staggered_grid, const grid::FaceValues<double>& velocity) {
  if (velocity.run_on() != staggered_grid.run_on()) {
    return BuildFailure(PressureError::kRunOnCallFailed);
  }
  const std::expected<void, RunOnError> can_run = CheckCanRunOn(staggered_grid.run_on());
  if (!can_run.has_value()) {
    return std::unexpected(ToPressureFailure(can_run.error()));
  }
  return {};
}

// For this file only: step 4 on the CPU. Relaxes the faces of the range in ascending place and stops at the first
// failure, which is the lowest failure key of the GPU.
std::expected<void, PressureFailure> ApplyRelaxationsOnCpu(const OpenSeaRelaxationCall& call) {
  const std::uint64_t item_count =
      std::uint64_t{call.blocks.block_count} * static_cast<std::uint64_t>(grid::kFacePlacesPerBlock);
  for (std::uint64_t item = 0; item < item_count; ++item) {
    const PressureFailure failure = ApplyRelaxationAt(call, item);
    if (failure.error != PressureError::kNone) {
      return std::unexpected(failure);
    }
  }
  return {};
}

#if defined(FLUIDITY_HAS_GPU)
// For this file only: step 4 on the GPU.
std::expected<void, PressureFailure> ApplyRelaxationsOnGpu(const OpenSeaRelaxationCall& call) {
  PressureFailure failure;
  const RunOnCallStatus status = OpenSeaRelaxationOnGpu(call, &failure);
  if (status != RunOnCallStatus::kDone) {
    return std::unexpected(ToPressureFailure(ToBufferError(status), kOpenSeaRelaxationGpuStateBytes));
  }
  if (failure.error != PressureError::kNone) {
    return std::unexpected(failure);
  }
  return {};
}
#endif

// For this file only: step 4 on the processor `run_on`.
std::expected<void, PressureFailure> ApplyRelaxationsOnProcessor(const OpenSeaRelaxationCall& call, RunOn run_on) {
  if (run_on == RunOn::kGpu) {
#if defined(FLUIDITY_HAS_GPU)
    return ApplyRelaxationsOnGpu(call);
#else
    // Without GPU code CheckCanRunOn never accepts the GPU, so no caller reaches this.
    return BuildFailure(PressureError::kRunOnCallFailed);
#endif
  }
  return ApplyRelaxationsOnCpu(call);
}

}  // namespace

std::expected<void, PressureFailure> ApplyOpenSeaRelaxation(
    const ReadyOpenSea& open_sea,
    const grid::StaggeredGrid& grid,
    grid::CellBlockRange blocks,
    double step_end_time,
    double step_duration,
    grid::FaceValues<double>& velocity
) {
  // Steps: 1 check the step and the range  2 check the velocity's grid  3 check the processor  4 relax the faces
  // Step 1.
  if (const std::expected<void, PressureFailure> checked =
          CheckStepAndRange(grid, blocks, step_end_time, step_duration);
      !checked.has_value()) {
    return checked;
  }
  // Step 2.
  if (const std::expected<void, PressureFailure> checked = CheckVelocityIsOfGrid(grid, velocity);
      !checked.has_value()) {
    return checked;
  }
  // Step 3.
  if (const std::expected<void, PressureFailure> checked = CheckProcessor(grid, velocity); !checked.has_value()) {
    return checked;
  }

  // Step 4: every face place of the range, on the processor of the grid.
  const OpenSeaSettings& settings = open_sea.settings();
  const RunOn run_on = grid.run_on();
  const OpenSeaRelaxationCall call = {
      .tables = grid.tables(run_on),
      .blocks = blocks,
      .wave = open_sea.stokes_wave(),
      .open_sea_zone = BuildZone(
          settings.domain_box,
          settings.open_sea_side,
          settings.open_sea_zone_width,
          settings.open_sea_pull_rate
      ),
      .outlet_zone =
          BuildZone(settings.domain_box, settings.outlet_side, settings.outlet_zone_width, settings.outlet_pull_rate),
      .step_end_time = step_end_time,
      .step_duration = step_duration,
      .face_velocity = velocity.data(),
  };
  return ApplyRelaxationsOnProcessor(call, run_on);
}

}  // namespace fluidity::pressure
