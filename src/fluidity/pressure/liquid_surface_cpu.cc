#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>

#include "fluidity/base/run_on.h"
#include "fluidity/base/scalar_math.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/pressure/failure_mapping.h"
#include "fluidity/pressure/geometry_snapshot.h"
#include "fluidity/pressure/liquid_surface.h"
#include "fluidity/pressure/liquid_surface_steps.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_error.h"

#if defined(FLUIDITY_HAS_GPU)
#include <bit>
#include <span>
#include <utility>

#include "fluidity/base/buffer.h"
#include "fluidity/base/run_on_call.h"
#include "fluidity/pressure/liquid_surface_gpu.h"
#include "fluidity/pressure/pressure_status_record.h"
#endif

// Reading guide for someone who knows C++ but not fluid simulation (details: pressure/liquid_surface.h).
//
// The liquid surface is where the distance to the liquid is 0. ComputeDistanceToSurface (distance_to_surface_cpu.cc)
// gives, at every corner place and cell centre, the distance (m) to the nearest particle's ball, negative inside the
// liquid. FindLiquidSurface, in this file, cuts each cell and each face piece by that surface and by the solids: the
// liquid, air and open volumes (m3) of a cell and the open area (m2) of a face piece. The curvature (1/m) of the
// surface cells feeds the surface tension. The passes run over a range of cell blocks in ascending place order, and a
// failing pass stops the call at the first failure.

namespace fluidity::pressure {
namespace {

// For this file only: a failure of a kind without a place, with the number that caused it as magnitude.
std::unexpected<PressureFailure> BuildFailure(PressureError error, double magnitude = 0) {
  return std::unexpected(PressureFailure{.error = error, .magnitude = magnitude});
}

// For this file only: step 1. Checks the try number and the numbers of the step.
std::expected<void, PressureFailure> CheckNumbers(const LiquidSurfaceInputs& inputs) {
  if (inputs.step_try == 0) {
    return BuildFailure(PressureError::kBadInput);
  }
  if (!math::IsFinite(inputs.step_start_time)) {
    return BuildFailure(PressureError::kBadInput, inputs.step_start_time);
  }
  const bool is_duration_valid = math::IsFinite(inputs.step_duration) && inputs.step_duration > 0;
  if (!is_duration_valid) {
    return BuildFailure(PressureError::kBadInput, inputs.step_duration);
  }
  const bool is_tension_valid = math::IsFinite(inputs.surface_tension_max) && inputs.surface_tension_max >= 0;
  if (!is_tension_valid) {
    return BuildFailure(PressureError::kBadInput, inputs.surface_tension_max);
  }
  const bool is_density_finite = math::IsFinite(inputs.lightest_density) && inputs.lightest_density >= 0;
  const bool is_density_needed_and_missing = inputs.surface_tension_max > 0 && !(inputs.lightest_density > 0);
  if (!is_density_finite || is_density_needed_and_missing) {
    return BuildFailure(PressureError::kBadInput, inputs.lightest_density);
  }
  return {};
}

// For this file only: step 2. Checks that every array the call reads is given, and that the distances are the field
// this call reads: the all-liquids field, with curvature points when a surface tension is asked.
std::expected<void, PressureFailure> CheckArraysAreGiven(const LiquidSurfaceInputs& inputs) {
  const bool is_everything_given = inputs.grid != nullptr && inputs.distance_to_surface.at_corners != nullptr
      && inputs.distance_to_surface.at_centers != nullptr && inputs.solids.distance_to_solid != nullptr
      && inputs.solids.solid_normal_velocity != nullptr;
  if (!is_everything_given) {
    return BuildFailure(PressureError::kBadInput);
  }
  const bool is_all_liquids_field = inputs.distance_to_surface.material_index == kAllLiquidMaterials;
  if (!is_all_liquids_field) {
    return BuildFailure(PressureError::kBadInput, static_cast<double>(inputs.distance_to_surface.material_index));
  }
  const bool are_curvature_points_missing =
      inputs.surface_tension_max > 0 && !inputs.distance_to_surface.has_curvature_points;
  if (are_curvature_points_missing) {
    return BuildFailure(PressureError::kBadInput, inputs.surface_tension_max);
  }
  return {};
}

// For this file only: step 3. Checks the range.
std::expected<void, PressureFailure> CheckRange(const LiquidSurfaceInputs& inputs) {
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

// For this file only: whether values are bound to the grid's version and block count.
template <typename Values>
bool ComputeAreBoundToGrid(const Values& values, const grid::StaggeredGrid& staggered_grid) {
  return values.grid_version().value == staggered_grid.version().value
      && values.block_count() == staggered_grid.counts().cell_blocks;
}

// For this file only: step 4. Checks that the distances and the solids are of the grid's version and block count, hold
// every place of its blocks, that the buffers were built for at least as many blocks as the grid has, and, when the
// call asks for viscosity, that they hold the viscous arrays.
std::expected<void, PressureFailure>
CheckArraysHoldTheGrid(const LiquidSurfaceInputs& inputs, const PressureBuffers& buffers) {
  const grid::StaggeredGrid& staggered_grid = *inputs.grid;
  const std::uint32_t block_count = staggered_grid.counts().cell_blocks;
  const auto block_count_value = static_cast<double>(block_count);
  const SurfaceDistances& distances = inputs.distance_to_surface;
  const bool are_distances_bound =
      distances.grid_version.value == staggered_grid.version().value && distances.block_count == block_count;
  const bool are_solids_bound = ComputeAreBoundToGrid(*inputs.solids.distance_to_solid, staggered_grid)
      && ComputeAreBoundToGrid(*inputs.solids.solid_normal_velocity, staggered_grid);
  if (!are_distances_bound || !are_solids_bound) {
    return BuildFailure(PressureError::kWrongGridVersion, block_count_value);
  }
  const std::size_t corner_place_count =
      std::size_t{block_count} * static_cast<std::size_t>(grid::kCornerPlacesPerBlock);
  const std::size_t cell_place_count = std::size_t{block_count} * static_cast<std::size_t>(grid::kCellPlacesPerBlock);
  const bool do_distances_hold_the_grid =
      distances.at_corners->size() >= corner_place_count && distances.at_centers->size() >= cell_place_count;
  if (!do_distances_hold_the_grid) {
    return BuildFailure(PressureError::kBadInput, block_count_value);
  }
  const std::uint32_t buffer_block_count = buffers.max_cells() / static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
  if (block_count > buffer_block_count) {
    return BuildFailure(PressureError::kWrongGridVersion, block_count_value);
  }
  if (inputs.has_viscous_ingredient) {
    const PressureArrays& arrays = ToPressureArrays(buffers);
    const bool do_viscous_arrays_hold_the_grid = arrays.cell_eighths.buffer().size() >= cell_place_count
        && arrays.face_piece_centres.buffer().size()
            >= std::size_t{block_count} * static_cast<std::size_t>(grid::kFacePlacesPerBlock);
    if (!do_viscous_arrays_hold_the_grid) {
      return BuildFailure(PressureError::kBadInput, block_count_value);
    }
  }
  return {};
}

// For this file only: step 5. Checks that the grid, the buffers and the arrays are on one processor, and that this
// processor can run: the CPU, or a GPU in a build with GPU code and a usable GPU.
std::expected<void, PressureFailure>
CheckProcessors(const LiquidSurfaceInputs& inputs, const PressureBuffers& buffers) {
  const RunOn run_on = inputs.grid->run_on();
  const SurfaceDistances& distances = inputs.distance_to_surface;
  const bool are_arrays_on_one_processor = distances.at_corners->run_on() == run_on
      && distances.at_centers->run_on() == run_on && inputs.solids.distance_to_solid->run_on() == run_on
      && inputs.solids.solid_normal_velocity->run_on() == run_on;
  if (!are_arrays_on_one_processor) {
    return BuildFailure(PressureError::kRunOnCallFailed);
  }
  return CheckCallIsOnOneProcessor(run_on, buffers.run_on(), run_on);
}

// For this file only: the arrays of `buffers` the passes write, bound to the grid.
std::expected<void, PressureFailure>
BindGeometryArrays(const grid::StaggeredGrid& staggered_grid, PressureArrays& arrays) {
  if (const std::expected<void, grid::GridFailure> bound = grid::ApplyGridVersion(arrays.cell_geometry, staggered_grid);
      !bound.has_value()) {
    return std::unexpected(ToPressureFailure(bound.error()));
  }
  if (const std::expected<void, grid::GridFailure> bound =
          grid::ApplyGridVersion(arrays.face_piece_geometry, staggered_grid);
      !bound.has_value()) {
    return std::unexpected(ToPressureFailure(bound.error()));
  }
  return {};
}

// For this file only: binds the two viscous arrays to the grid.
std::expected<void, PressureFailure>
BindViscousArrays(const grid::StaggeredGrid& staggered_grid, PressureArrays& arrays) {
  if (const std::expected<void, grid::GridFailure> bound = grid::ApplyGridVersion(arrays.cell_eighths, staggered_grid);
      !bound.has_value()) {
    return std::unexpected(ToPressureFailure(bound.error()));
  }
  if (const std::expected<void, grid::GridFailure> bound =
          grid::ApplyGridVersion(arrays.face_piece_centres, staggered_grid);
      !bound.has_value()) {
    return std::unexpected(ToPressureFailure(bound.error()));
  }
  return {};
}

// For this file only: the failure of the item at `place` of pass `pass` whose step returned `failure_key`. The step is
// run again, as the second launch of the GPU half runs it, so both halves build a failure the same way.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: a pass number, a place index and a key; the names say which is which, and all are integers by design.
std::unexpected<PressureFailure> BuildItemFailure(
    const LiquidSurfaceCall& call,
    const CurvatureCall& curvature,
    std::uint32_t pass,
    std::uint32_t place,
    std::uint64_t failure_key
) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  const PressureFailure failure = FindLiquidSurfaceFailureIfKeyMatches(call, curvature, pass, place, failure_key);
  if (failure.error == PressureError::kNone) {
    // The key came from the step of this very item, so the step fails again: no call gives a different answer.
    return BuildFailure(PressureError::kInternalFault);
  }
  return std::unexpected(failure);
}

// For this file only: the first cell place of the range, and the number of cell places of the range.
std::uint32_t ComputeFirstCellPlace(const LiquidSurfaceCall& call) {
  return call.blocks.first_block * static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
}

std::uint32_t ComputeEndCellPlace(const LiquidSurfaceCall& call) {
  return ComputeFirstCellPlace(call)
      + (call.blocks.block_count * static_cast<std::uint32_t>(grid::kCellPlacesPerBlock));
}

// For this file only: the first face place of the blocks of the range, and the end of them.
std::uint32_t ComputeFirstFacePlace(const LiquidSurfaceCall& call) {
  return call.blocks.first_block * static_cast<std::uint32_t>(grid::kFacePlacesPerBlock);
}

std::uint32_t ComputeEndFacePlace(const LiquidSurfaceCall& call) {
  return ComputeFirstFacePlace(call)
      + (call.blocks.block_count * static_cast<std::uint32_t>(grid::kFacePlacesPerBlock));
}

// What the passes found besides the arrays they wrote: the two totals the snapshot carries.
struct PassTotals {
  std::uint32_t lengthened_distance_count = 0;
  double surface_tension_step_limit = std::numeric_limits<double>::infinity();  // s.
};

// For this file only: pass 1. Writes the geometry of every cell place of the range, in ascending cell place, and stops
// at the first failure.
std::expected<void, PressureFailure> ApplyCellPass(const LiquidSurfaceCall& call, const CurvatureCall& curvature) {
  for (std::uint32_t cell_place = ComputeFirstCellPlace(call); cell_place < ComputeEndCellPlace(call); ++cell_place) {
    const std::uint64_t failure_key = ApplyClipCellAt(call, cell_place);
    if (failure_key != kNoFailureKey) {
      return BuildItemFailure(call, curvature, kPassClipCells, cell_place, failure_key);
    }
  }
  return {};
}

// For this file only: pass 2. Writes the geometry of every face place of the blocks of the range, in ascending face
// place, stops at the first failure, and counts the pieces whose liquid share was raised.
std::expected<std::uint32_t, PressureFailure>
ApplyFacePiecePass(const LiquidSurfaceCall& call, const CurvatureCall& curvature) {
  std::uint32_t lengthened_distance_count = 0;
  for (std::uint32_t face_place = ComputeFirstFacePlace(call); face_place < ComputeEndFacePlace(call); ++face_place) {
    bool was_share_raised = false;
    const std::uint64_t failure_key = ApplyClipFacePieceAt(call, face_place, was_share_raised);
    if (failure_key != kNoFailureKey) {
      return BuildItemFailure(call, curvature, kPassClipFacePieces, face_place, failure_key);
    }
    lengthened_distance_count += was_share_raised ? 1U : 0U;
  }
  return lengthened_distance_count;
}

// For this file only: pass 3 (step 3b). Writes the eighths and the liquid-covered solid of every cell place of the
// range, in ascending cell place, and stops at the first failure.
std::expected<void, PressureFailure>
ApplyCellEighthPass(const LiquidSurfaceCall& call, const CurvatureCall& curvature) {
  for (std::uint32_t cell_place = ComputeFirstCellPlace(call); cell_place < ComputeEndCellPlace(call); ++cell_place) {
    const std::uint64_t failure_key = ApplyCellEighthAt(call, cell_place);
    if (failure_key != kNoFailureKey) {
      return BuildItemFailure(call, curvature, kPassCellEighths, cell_place, failure_key);
    }
  }
  return {};
}

// For this file only: pass 4 (step 3b). Writes the liquid-covered open centre of every face place of the blocks of the
// range, in ascending face place, and stops at the first failure.
std::expected<void, PressureFailure>
ApplyFacePieceCentrePass(const LiquidSurfaceCall& call, const CurvatureCall& curvature) {
  for (std::uint32_t face_place = ComputeFirstFacePlace(call); face_place < ComputeEndFacePlace(call); ++face_place) {
    const std::uint64_t failure_key = ApplyFacePieceCentreAt(call, face_place);
    if (failure_key != kNoFailureKey) {
      return BuildItemFailure(call, curvature, kPassFacePieceCentres, face_place, failure_key);
    }
  }
  return {};
}

// For this file only: pass 5 (step 6, and step 7 over the surface cells). Writes the surface_curvature of every surface
// cell and of every air cell with curvature points of the range, in ascending cell place, stops at the first failure,
// and returns the smallest step limit over the surface cells, the air cells not counted (+infinity when there is none).
// A surface cell without a record of curvature points is kInternalFault: no input reaches it, since the checks of
// step 2 pass only the all-liquids field made with a surface tension above 0, and for that field
// ComputeDistanceToSurface writes a record for every liquid cell that touches air or the grid edge across any part of a
// side (the rule for the all-liquids field, which gives every air cell that touches liquid a record too), which
// includes every surface cell.
std::expected<double, PressureFailure>
ApplyCurvaturePass(const LiquidSurfaceCall& call, const CurvatureCall& curvature) {
  double smallest_step_limit = std::numeric_limits<double>::infinity();
  for (std::uint32_t cell_place = ComputeFirstCellPlace(call); cell_place < ComputeEndCellPlace(call); ++cell_place) {
    double step_limit = 0;
    const std::uint64_t failure_key = ApplyCurvatureAt(call, curvature, cell_place, step_limit);
    if (failure_key != kNoFailureKey) {
      return BuildItemFailure(call, curvature, kPassCurvature, cell_place, failure_key);
    }
    smallest_step_limit = std::min(smallest_step_limit, step_limit);
  }
  return smallest_step_limit;
}

// For this file only: passes 1 to 5 on the CPU, each stopping at the first failure.
std::expected<PassTotals, PressureFailure> ApplyPassesOnCpu(
    const LiquidSurfaceCall& call,
    const CurvatureCall& curvature,
    bool has_viscous_ingredient,
    bool has_surface_tension
) {
  PassTotals totals;
  if (const std::expected<void, PressureFailure> passed = ApplyCellPass(call, curvature); !passed.has_value()) {
    return std::unexpected(passed.error());
  }
  const std::expected<std::uint32_t, PressureFailure> lengthened_distance_count = ApplyFacePiecePass(call, curvature);
  if (!lengthened_distance_count.has_value()) {
    return std::unexpected(lengthened_distance_count.error());
  }
  totals.lengthened_distance_count = *lengthened_distance_count;
  // Step 3b: the cell eighths and the open centres, only with a viscous ingredient.
  if (has_viscous_ingredient) {
    if (const std::expected<void, PressureFailure> passed = ApplyCellEighthPass(call, curvature); !passed.has_value()) {
      return std::unexpected(passed.error());
    }
    if (const std::expected<void, PressureFailure> passed = ApplyFacePieceCentrePass(call, curvature);
        !passed.has_value()) {
      return std::unexpected(passed.error());
    }
  }
  // Steps 6 and 7: curvature and the step limit, only with surface tension.
  if (has_surface_tension) {
    const std::expected<double, PressureFailure> smallest_step_limit = ApplyCurvaturePass(call, curvature);
    if (!smallest_step_limit.has_value()) {
      return std::unexpected(smallest_step_limit.error());
    }
    totals.surface_tension_step_limit = *smallest_step_limit;
  }
  return totals;
}

#if defined(FLUIDITY_HAS_GPU)
// For this file only: the failure of a GPU call that did not end as kDone.
PressureFailure ToGpuFailure(RunOnCallStatus status) {
  return ToPressureFailure(ToBufferError(status), kLiquidSurfaceGpuStateBytes);
}

// For this file only: the failure of a buffer call, with `bytes` the bytes asked.
std::unexpected<PressureFailure> BuildBufferFailure(BufferError error, std::uint64_t bytes) {
  return std::unexpected(ToPressureFailure(error, bytes));
}

// For this file only: reads the state of the call from the GPU. The copy waits for the GPU, so it also reports an error
// of the work before it.
std::expected<LiquidSurfaceGpuState, PressureFailure> ReadGpuState(const Buffer<LiquidSurfaceGpuState>& state) {
  LiquidSurfaceGpuState on_cpu;
  const std::expected<void, BufferError> read = ReadBuffer<LiquidSurfaceGpuState>(state, std::span(&on_cpu, 1));
  if (!read.has_value()) {
    return BuildBufferFailure(read.error(), kLiquidSurfaceGpuStateBytes);
  }
  return on_cpu;
}

// For this file only: the failure the state holds, or success when the status record holds none. The smallest key of
// the passes so far is the CPU half's first failure, since the keys order by pass and then by place, and a pass that
// follows a failing pass is never started. The key kInternalFaultFailureKey is the fault; a key that no thread holds
// leaves the fault the state started with.
std::expected<void, PressureFailure> ReportFailureOfState(
    const LiquidSurfaceCall& call,
    const CurvatureCall& curvature,
    Buffer<LiquidSurfaceGpuState>& state
) {
  const std::expected<LiquidSurfaceGpuState, PressureFailure> found = ReadGpuState(state);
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
  if (const RunOnCallStatus started = WriteLiquidSurfaceFailureOnGpu(call, curvature, failure_key, state.data());
      started != RunOnCallStatus::kDone) {
    return std::unexpected(ToGpuFailure(started));
  }
  const std::expected<LiquidSurfaceGpuState, PressureFailure> written = ReadGpuState(state);
  if (!written.has_value()) {
    return std::unexpected(written.error());
  }
  return std::unexpected(written->failure);
}

// For this file only: the one GPU launch of a pass that offers failure keys, then the failure of the call so far.
// `start` is the launch of the passes; it runs and is checked before the state is read.
template <typename StartPasses>
std::expected<void, PressureFailure> ApplyPassesAndReportFailure(
    const LiquidSurfaceCall& call,
    const CurvatureCall& curvature,
    Buffer<LiquidSurfaceGpuState>& state,
    StartPasses start
) {
  if (const RunOnCallStatus started = start(); started != RunOnCallStatus::kDone) {
    return std::unexpected(ToGpuFailure(started));
  }
  return ReportFailureOfState(call, curvature, state);
}

// For this file only: passes 1 to 5 on the GPU, each group of passes followed by the failure of the call so far, which
// is the smallest failure key offered, the CPU half's first failure. A failure of passes 1 and 2 ends the call before
// pass 3, as it does on the CPU, and so on.
std::expected<PassTotals, PressureFailure> ApplyPassesOnGpu(
    const LiquidSurfaceCall& call,
    const CurvatureCall& curvature,
    bool has_viscous_ingredient,
    bool has_surface_tension
) {
  auto built = BuildBuffer<LiquidSurfaceGpuState>(RunOn::kGpu, 1);
  if (!built.has_value()) {
    return BuildBufferFailure(built.error(), kLiquidSurfaceGpuStateBytes);
  }
  Buffer<LiquidSurfaceGpuState> state = std::move(*built);
  LiquidSurfaceGpuState* const state_on_gpu = state.data();
  if (const RunOnCallStatus reset = ResetLiquidSurfaceStateOnGpu(state_on_gpu); reset != RunOnCallStatus::kDone) {
    return std::unexpected(ToGpuFailure(reset));
  }
  const auto apply_clip_passes = [&] {
    const RunOnCallStatus cells = ApplyClipCellsOnGpu(call, state_on_gpu);
    return cells != RunOnCallStatus::kDone ? cells : ApplyClipFacePiecesOnGpu(call, state_on_gpu);
  };
  if (const std::expected<void, PressureFailure> passed =
          ApplyPassesAndReportFailure(call, curvature, state, apply_clip_passes);
      !passed.has_value()) {
    return std::unexpected(passed.error());
  }
  if (has_viscous_ingredient) {
    const auto apply_eighth_passes = [&] {
      const RunOnCallStatus eighths = ApplyCellEighthsOnGpu(call, state_on_gpu);
      return eighths != RunOnCallStatus::kDone ? eighths : ApplyFacePieceCentresOnGpu(call, state_on_gpu);
    };
    if (const std::expected<void, PressureFailure> passed =
            ApplyPassesAndReportFailure(call, curvature, state, apply_eighth_passes);
        !passed.has_value()) {
      return std::unexpected(passed.error());
    }
  }
  if (has_surface_tension) {
    const auto apply_curvature_pass = [&] {
      return ApplyCurvatureOnGpu(call, curvature, state_on_gpu);
    };
    if (const std::expected<void, PressureFailure> passed =
            ApplyPassesAndReportFailure(call, curvature, state, apply_curvature_pass);
        !passed.has_value()) {
      return std::unexpected(passed.error());
    }
  }
  const std::expected<LiquidSurfaceGpuState, PressureFailure> finished = ReadGpuState(state);
  if (!finished.has_value()) {
    return std::unexpected(finished.error());
  }
  PassTotals totals;
  totals.lengthened_distance_count = static_cast<std::uint32_t>(finished->status.count);
  if (has_surface_tension) {
    totals.surface_tension_step_limit = std::bit_cast<double>(finished->smallest_step_limit_bits);
  }
  return totals;
}
#endif

// For this file only: passes 1 to 5 on the processor of the call.
std::expected<PassTotals, PressureFailure> ApplyPassesOnProcessor(
    [[maybe_unused]] RunOn run_on,
    const LiquidSurfaceCall& call,
    const CurvatureCall& curvature,
    bool has_viscous_ingredient,
    bool has_surface_tension
) {
#if defined(FLUIDITY_HAS_GPU)
  if (run_on != RunOn::kCpu) {
    return ApplyPassesOnGpu(call, curvature, has_viscous_ingredient, has_surface_tension);
  }
#endif
  return ApplyPassesOnCpu(call, curvature, has_viscous_ingredient, has_surface_tension);
}

}  // namespace

std::expected<GeometrySnapshot, PressureFailure>
FindLiquidSurface(const LiquidSurfaceInputs& inputs, PressureBuffers& buffers) {
  // Steps: 1 check the numbers  2 check the arrays are given  3 check the range  4 check the arrays hold the grid
  //   5 check the processors  then the passes: pass 1 the cells (steps 2, 3 and 8 of the design), pass 2 the face
  //   pieces (steps 4 and 5), pass 3 the cell eighths and pass 4 the face piece centres (step 3b, only with a viscous
  //   ingredient), pass 5 the curvature and the step limit (steps 6 and 7)
  PressureArrays& arrays = ToPressureArrays(buffers);
  if (const std::expected<void, PressureFailure> checked = CheckNumbers(inputs); !checked.has_value()) {
    return std::unexpected(checked.error());
  }
  if (const std::expected<void, PressureFailure> checked = CheckArraysAreGiven(inputs); !checked.has_value()) {
    return std::unexpected(checked.error());
  }
  if (const std::expected<void, PressureFailure> checked = CheckRange(inputs); !checked.has_value()) {
    return std::unexpected(checked.error());
  }
  if (const std::expected<void, PressureFailure> checked = CheckArraysHoldTheGrid(inputs, buffers);
      !checked.has_value()) {
    return std::unexpected(checked.error());
  }
  if (const std::expected<void, PressureFailure> checked = CheckProcessors(inputs, buffers); !checked.has_value()) {
    return std::unexpected(checked.error());
  }

  // The geometry mark goes to 0 before the first write, so a snapshot of these buffers is not valid after a failure.
  arrays.geometry_step_try = 0;
  if (const std::expected<void, PressureFailure> bound = BindGeometryArrays(*inputs.grid, arrays); !bound.has_value()) {
    return std::unexpected(bound.error());
  }
  if (inputs.has_viscous_ingredient) {
    if (const std::expected<void, PressureFailure> bound = BindViscousArrays(*inputs.grid, arrays);
        !bound.has_value()) {
      return std::unexpected(bound.error());
    }
  }
  const RunOn run_on = inputs.grid->run_on();
  const LiquidSurfaceCall call = {
      .tables = inputs.grid->tables(run_on),
      .blocks = inputs.blocks,
      .corner_distance_to_surface = inputs.distance_to_surface.at_corners->data(),
      .centre_distance_to_surface = inputs.distance_to_surface.at_centers->data(),
      .corner_distance_to_solid = inputs.solids.distance_to_solid->data(),
      .solid_normal_velocity = inputs.solids.solid_normal_velocity->data(),
      .cells = arrays.cell_geometry.data(),
      .face_pieces = arrays.face_piece_geometry.data(),
      .cell_eighths = inputs.has_viscous_ingredient ? arrays.cell_eighths.data() : nullptr,
      .face_piece_centres = inputs.has_viscous_ingredient ? arrays.face_piece_centres.data() : nullptr,
      .curvature_records = inputs.distance_to_surface.around_surface_cells.data(),
      .curvature_record_count = inputs.distance_to_surface.around_surface_cells.size(),
  };
  const CurvatureCall curvature = {
      .records = inputs.distance_to_surface.around_surface_cells.data(),
      .record_count = inputs.distance_to_surface.around_surface_cells.size(),
      .surface_tension = inputs.surface_tension_max,
      .lightest_density = inputs.lightest_density,
  };
  const bool has_surface_tension = inputs.surface_tension_max > 0.0;
  const std::expected<PassTotals, PressureFailure> totals =
      ApplyPassesOnProcessor(run_on, call, curvature, inputs.has_viscous_ingredient, has_surface_tension);
  if (!totals.has_value()) {
    return std::unexpected(totals.error());
  }
  if (has_surface_tension && inputs.step_duration > totals->surface_tension_step_limit) {
    return std::unexpected(
        PressureFailure{
            .error = PressureError::kStepTooLongForSurfaceTension,
            .magnitude = inputs.step_duration,
            .limit = totals->surface_tension_step_limit,
        }
    );
  }
  const double surface_tension_step_limit = totals->surface_tension_step_limit;

  arrays.lengthened_distance_count = totals->lengthened_distance_count;
  arrays.surface_tension_step_limit = surface_tension_step_limit;
  arrays.geometry_step_try = inputs.step_try;
  return GeometrySnapshot{
      .cells = &arrays.cell_geometry,
      .face_pieces = &arrays.face_piece_geometry,
      .step_start_time = inputs.step_start_time,
      .step_duration = inputs.step_duration,
      .grid_version = inputs.grid->version(),
      .lengthened_distance_count = totals->lengthened_distance_count,
      .surface_tension_step_limit = surface_tension_step_limit,
      .cell_eighths = inputs.has_viscous_ingredient ? &arrays.cell_eighths : nullptr,
      .face_piece_centres = inputs.has_viscous_ingredient ? &arrays.face_piece_centres : nullptr,
      .step_try = inputs.step_try,
      .arrays_step_try = &arrays.geometry_step_try,
  };
}

}  // namespace fluidity::pressure
