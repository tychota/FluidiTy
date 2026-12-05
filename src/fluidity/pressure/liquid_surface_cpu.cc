#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <limits>
#include <span>

#include "fluidity/base/run_on.h"
#include "fluidity/base/scalar_math.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/pressure/failure_mapping.h"
#include "fluidity/pressure/geometry_snapshot.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/liquid_surface.h"
#include "fluidity/pressure/liquid_surface_steps.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/surface_tension.h"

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
// every place of its blocks, and that the buffers were built for at least as many blocks as the grid has.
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
  if (inputs.has_viscous_ingredient) {
    const PressureArrays& arrays = ToPressureArrays(buffers);
    const bool do_viscous_arrays_hold_the_grid = arrays.cell_eighths.buffer().size() >= cell_place_count
        && arrays.face_piece_centres.buffer().size()
            >= std::size_t{block_count} * static_cast<std::size_t>(grid::kFacePlacesPerBlock);
    if (!do_viscous_arrays_hold_the_grid) {
      return BuildFailure(PressureError::kBadInput, block_count_value);
    }
  }
  const std::uint32_t buffer_block_count = buffers.max_cells() / static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
  if (block_count > buffer_block_count) {
    return BuildFailure(PressureError::kWrongGridVersion, block_count_value);
  }
  return {};
}

// For this file only: step 5. Checks that the grid, the buffers and the arrays are on one processor, and that this
// processor is the CPU, the only one this call runs on.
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
  if (const std::expected<void, PressureFailure> on_one_processor =
          CheckCallIsOnOneProcessor(run_on, buffers.run_on(), run_on);
      !on_one_processor.has_value()) {
    return std::unexpected(on_one_processor.error());
  }
  // The GPU half is not written: a call on the GPU fails, never moves to the CPU.
  if (run_on != RunOn::kCpu) {
    return BuildFailure(PressureError::kRunOnCallFailed);
  }
  return {};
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

// For this file only: pass 1. Writes the geometry of every cell place of the range, in ascending cell place, and stops
// at the first failure.
std::expected<void, PressureFailure> ApplyCellPass(const LiquidSurfaceCall& call) {
  const std::uint32_t first_place = call.blocks.first_block * static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
  const std::uint32_t end_place =
      first_place + (call.blocks.block_count * static_cast<std::uint32_t>(grid::kCellPlacesPerBlock));
  for (std::uint32_t cell_place = first_place; cell_place < end_place; ++cell_place) {
    const CellGeometryResult result = ComputeCellGeometryAt(call, cell_place);
    if (result.error != PressureError::kNone) {
      return std::unexpected(ToLiquidSurfaceItemFailure(result.error, kPassClipCells, cell_place));
    }
    call.cells[cell_place] = result.geometry;
  }
  return {};
}

// For this file only: pass 2. Writes the geometry of every face place of the blocks of the range, in ascending face
// place, stops at the first failure, and counts the pieces whose liquid share was raised.
std::expected<std::uint32_t, PressureFailure> ApplyFacePiecePass(const LiquidSurfaceCall& call) {
  const std::uint32_t first_place = call.blocks.first_block * static_cast<std::uint32_t>(grid::kFacePlacesPerBlock);
  const std::uint32_t end_place =
      first_place + (call.blocks.block_count * static_cast<std::uint32_t>(grid::kFacePlacesPerBlock));
  std::uint32_t lengthened_distance_count = 0;
  for (std::uint32_t face_place = first_place; face_place < end_place; ++face_place) {
    const FacePieceResult result = ComputeFacePieceGeometryAt(call, face_place);
    if (result.error != PressureError::kNone) {
      return std::unexpected(ToLiquidSurfaceItemFailure(result.error, kPassClipFacePieces, face_place));
    }
    call.face_pieces[face_place] = result.geometry;
    lengthened_distance_count += result.was_share_raised ? 1U : 0U;
  }
  return lengthened_distance_count;
}

// For this file only: pass 3 (step 3b). Writes the eighths and the liquid-covered solid of every cell place of the
// range, in ascending cell place, and stops at the first failure.
std::expected<void, PressureFailure> ApplyCellEighthPass(const LiquidSurfaceCall& call) {
  const std::uint32_t first_place = call.blocks.first_block * static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
  const std::uint32_t end_place =
      first_place + (call.blocks.block_count * static_cast<std::uint32_t>(grid::kCellPlacesPerBlock));
  for (std::uint32_t cell_place = first_place; cell_place < end_place; ++cell_place) {
    const CellEighthResult result = ComputeCellEighthsAt(call, cell_place);
    if (result.error != PressureError::kNone) {
      return std::unexpected(ToLiquidSurfaceItemFailure(result.error, kPassCellEighths, cell_place));
    }
    call.cell_eighths[cell_place] = result.geometry;
  }
  return {};
}

// For this file only: pass 4 (step 3b). Writes the liquid-covered open centre of every face place of the blocks of the
// range, in ascending face place, and stops at the first failure.
std::expected<void, PressureFailure> ApplyFacePieceCentrePass(const LiquidSurfaceCall& call) {
  const std::uint32_t first_place = call.blocks.first_block * static_cast<std::uint32_t>(grid::kFacePlacesPerBlock);
  const std::uint32_t end_place =
      first_place + (call.blocks.block_count * static_cast<std::uint32_t>(grid::kFacePlacesPerBlock));
  for (std::uint32_t face_place = first_place; face_place < end_place; ++face_place) {
    const FacePieceCentreResult result = ComputeFacePieceCentreAt(call, face_place);
    if (result.error != PressureError::kNone) {
      return std::unexpected(ToLiquidSurfaceItemFailure(result.error, kPassFacePieceCentres, face_place));
    }
    call.face_piece_centres[face_place] = result.centre;
  }
  return {};
}

// For this file only: the record of the curvature points of the cell place `cell_place`, or null when `records` has
// none. `records` is sorted by cell place, as SurfaceDistances::around_surface_cells is.
const DistancesAtCurvaturePoints*
FindRecordOfCell(std::span<const DistancesAtCurvaturePoints> records, std::uint32_t cell_place) {
  const auto found =
      std::ranges::lower_bound(records, cell_place, std::less<>{}, [](const DistancesAtCurvaturePoints& record) {
        return record.cell_index.value;
      });
  if (found == records.end() || found->cell_index.value != cell_place) {
    return nullptr;
  }
  return &*found;
}

// For this file only: pass 5 (step 6, and step 7 over the same cells). Writes the surface_curvature of every surface
// cell of the range, in ascending cell place, stops at the first failure, and returns the smallest step limit over the
// surface cells (+infinity when there is none). A surface cell without a record of curvature points is
// kInternalFault: no input reaches it, since the checks of step 2 pass only the all-liquids field made with a surface
// tension above 0, and for that field ComputeDistanceToSurface writes a record for every liquid cell that touches air
// or the grid edge across any part of a side (the rule for the all-liquids field), which includes every surface cell.
std::expected<double, PressureFailure> ApplyCurvaturePass(
    const LiquidSurfaceCall& call,
    std::span<const DistancesAtCurvaturePoints> records,
    double surface_tension,
    double lightest_density
) {
  const std::uint32_t first_place = call.blocks.first_block * static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
  const std::uint32_t end_place =
      first_place + (call.blocks.block_count * static_cast<std::uint32_t>(grid::kCellPlacesPerBlock));
  double smallest_step_limit = std::numeric_limits<double>::infinity();
  for (std::uint32_t cell_place = first_place; cell_place < end_place; ++cell_place) {
    if (!ComputeIsSurfaceCell(call, cell_place)) {
      continue;
    }
    const DistancesAtCurvaturePoints* record = FindRecordOfCell(records, cell_place);
    if (record == nullptr) {
      return std::unexpected(ToLiquidSurfaceItemFailure(PressureError::kInternalFault, kPassCurvature, cell_place));
    }
    const SurfaceCellResult result = ComputeSurfaceCellAt(call, cell_place, *record, surface_tension, lightest_density);
    if (result.error != PressureError::kNone) {
      return std::unexpected(ToLiquidSurfaceItemFailure(result.error, kPassCurvature, cell_place));
    }
    call.cells[cell_place].surface_curvature = result.surface_curvature;
    smallest_step_limit = std::min(smallest_step_limit, result.step_limit);
  }
  return smallest_step_limit;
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
  const LiquidSurfaceCall call = {
      .tables = inputs.grid->tables(RunOn::kCpu),
      .blocks = inputs.blocks,
      .corner_distance_to_surface = inputs.distance_to_surface.at_corners->data(),
      .centre_distance_to_surface = inputs.distance_to_surface.at_centers->data(),
      .corner_distance_to_solid = inputs.solids.distance_to_solid->data(),
      .solid_normal_velocity = inputs.solids.solid_normal_velocity->data(),
      .cells = arrays.cell_geometry.data(),
      .face_pieces = arrays.face_piece_geometry.data(),
      .cell_eighths = inputs.has_viscous_ingredient ? arrays.cell_eighths.data() : nullptr,
      .face_piece_centres = inputs.has_viscous_ingredient ? arrays.face_piece_centres.data() : nullptr,
  };
  if (const std::expected<void, PressureFailure> passed = ApplyCellPass(call); !passed.has_value()) {
    return std::unexpected(passed.error());
  }
  const std::expected<std::uint32_t, PressureFailure> lengthened_distance_count = ApplyFacePiecePass(call);
  if (!lengthened_distance_count.has_value()) {
    return std::unexpected(lengthened_distance_count.error());
  }

  // Step 3b: the cell eighths and the open centres, only with a viscous ingredient.
  if (inputs.has_viscous_ingredient) {
    if (const std::expected<void, PressureFailure> passed = ApplyCellEighthPass(call); !passed.has_value()) {
      return std::unexpected(passed.error());
    }
    if (const std::expected<void, PressureFailure> passed = ApplyFacePieceCentrePass(call); !passed.has_value()) {
      return std::unexpected(passed.error());
    }
  }

  // Steps 6 and 7: curvature and the step limit, only with surface tension.
  double surface_tension_step_limit = std::numeric_limits<double>::infinity();
  if (inputs.surface_tension_max > 0.0) {
    const std::expected<double, PressureFailure> smallest_step_limit = ApplyCurvaturePass(
        call,
        inputs.distance_to_surface.around_surface_cells,
        inputs.surface_tension_max,
        inputs.lightest_density
    );
    if (!smallest_step_limit.has_value()) {
      return std::unexpected(smallest_step_limit.error());
    }
    surface_tension_step_limit = *smallest_step_limit;
    if (inputs.step_duration > surface_tension_step_limit) {
      return std::unexpected(
          PressureFailure{
              .error = PressureError::kStepTooLongForSurfaceTension,
              .magnitude = inputs.step_duration,
              .limit = surface_tension_step_limit,
          }
      );
    }
  }

  arrays.geometry_step_try = inputs.step_try;
  return GeometrySnapshot{
      .cells = &arrays.cell_geometry,
      .face_pieces = &arrays.face_piece_geometry,
      .step_start_time = inputs.step_start_time,
      .step_duration = inputs.step_duration,
      .grid_version = inputs.grid->version(),
      .lengthened_distance_count = *lengthened_distance_count,
      .surface_tension_step_limit = surface_tension_step_limit,
      .cell_eighths = inputs.has_viscous_ingredient ? &arrays.cell_eighths : nullptr,
      .face_piece_centres = inputs.has_viscous_ingredient ? &arrays.face_piece_centres : nullptr,
      .step_try = inputs.step_try,
      .arrays_step_try = &arrays.geometry_step_try,
  };
}

}  // namespace fluidity::pressure
