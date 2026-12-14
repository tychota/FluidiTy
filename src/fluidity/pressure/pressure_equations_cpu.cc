#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <span>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/scalar_math.h"
#include "fluidity/base/stable_order.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/pressure/air_pockets.h"
#include "fluidity/pressure/blob_group_totals.h"
#include "fluidity/pressure/failure_mapping.h"
#include "fluidity/pressure/free_solid_guide_math.h"
#include "fluidity/pressure/geometry_snapshot.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/label_join_list.h"
#include "fluidity/pressure/label_propagation.h"
#include "fluidity/pressure/liquid_surface.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_equations_steps.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/solve_batches.h"

#if defined(FLUIDITY_HAS_GPU)
#include <algorithm>
#include <array>
#include <functional>
#include <initializer_list>
#include <type_traits>
#include <utility>

#include "fluidity/base/run_on_call.h"
#include "fluidity/pressure/pressure_equations_gpu.h"
#include "fluidity/pressure/pressure_solve_internal.h"
#include "fluidity/pressure/pressure_status_record.h"
#endif

// Reading guide for someone who knows C++ but not fluid simulation (details: pressure/pressure_equations.h).
//
// BuildPressureEquations turns the liquid of one grid into the unknowns and coefficients of the pressure solve. Each
// cell that holds liquid or gas is one equation whose unknown is the cell's pressure (Pa). Each open face piece beside
// such a cell is a connection: for each pascal of pressure difference between its two cells it changes the flow (m3/s)
// by flow_per_pressure (m3/(Pa s)). A blob is a connected body of liquid, joined through connections, free solids and
// sealed gas; the solve treats each blob on its own.
// Order matters: equations are numbered in ascending cell place and connections listed in ascending face place, and
// every sum adds its terms in that order, so the GPU gives the same bits as the CPU. The function checks everything
// first (steps 1 to 6) and writes nothing but the mark that the earlier equations are stale (equations_build_number
// is set to 0 before the checks); a failed build leaves no usable equations.

namespace fluidity::pressure {
namespace {

static_assert(kNoPocketIndex == kNoAirPocket, "the steps and the air pockets name the same pocket index for no pocket");

// For this file only: a failure of a kind without a place, with the number that caused it as magnitude.
std::unexpected<PressureFailure> BuildFailure(PressureError error, double magnitude = 0) {
  return std::unexpected(PressureFailure{.error = error, .magnitude = magnitude});
}

// For this file only: whether values are bound to the grid's version and block count.
template <typename Values>
bool ComputeIsBoundToGrid(const Values& values, const grid::StaggeredGrid& staggered_grid) {
  return values.grid_version().value == staggered_grid.version().value
      && values.block_count() == staggered_grid.counts().cell_blocks;
}

// For this file only: step 1. Checks that every array the call reads is given and that the numbers are in range.
std::expected<void, PressureFailure> CheckInputsAreGiven(const EquationInputs& inputs) {
  const bool is_everything_given = inputs.grid != nullptr && inputs.geometry.cells != nullptr
      && inputs.geometry.face_pieces != nullptr && inputs.geometry.arrays_step_try != nullptr
      && inputs.velocity_before_pressure != nullptr && inputs.mixture_density != nullptr
      && inputs.bulk_stiffness != nullptr && inputs.carried_pressure != nullptr;
  if (!is_everything_given) {
    return BuildFailure(PressureError::kBadInput);
  }
  const double step_duration = inputs.geometry.step_duration;
  const bool is_step_valid = math::IsFinite(step_duration) && step_duration > 0.0;
  if (!is_step_valid) {
    return BuildFailure(PressureError::kBadInput, step_duration);
  }
  const double surface_tension = inputs.surface_tension_with_air;
  const bool is_tension_valid = math::IsFinite(surface_tension) && surface_tension >= 0.0;
  if (!is_tension_valid) {
    return BuildFailure(PressureError::kBadInput, surface_tension);
  }
  const double volume_error_rate = inputs.max_volume_error_rate;
  const bool is_rate_valid = math::IsFinite(volume_error_rate) && volume_error_rate >= 0.0;
  if (!is_rate_valid) {
    return BuildFailure(PressureError::kBadInput, volume_error_rate);
  }
  return {};
}

// For this file only: step 2. Checks the inputs of the gas group: the two arrays of the sealed gas blobs come together
// or not at all, a list of blobs needs them, and the two arrays of the tracked gas come together or not at all.
std::expected<void, PressureFailure> CheckGasGroupIsPaired(const EquationInputs& inputs) {
  const bool is_blob_of_cell_given = inputs.sealed_gas_blob_of_cell != nullptr;
  const bool is_background_given = inputs.gas_pressure_above_background != nullptr;
  if (is_blob_of_cell_given != is_background_given) {
    return BuildFailure(PressureError::kBadInput);
  }
  if (!inputs.sealed_gas_blobs.empty() && !is_blob_of_cell_given) {
    return BuildFailure(PressureError::kBadInput, static_cast<double>(inputs.sealed_gas_blobs.size()));
  }
  const bool is_gas_given = inputs.gas_pressure_above_atmosphere != nullptr;
  const bool is_gas_mask_given = inputs.holds_tracked_gas != nullptr;
  if (is_gas_given != is_gas_mask_given) {
    return BuildFailure(PressureError::kBadInput);
  }
  if (inputs.air_pockets != nullptr && inputs.air_pockets->pocket_of_cell == nullptr) {
    return BuildFailure(PressureError::kBadInput);
  }
  return {};
}

// For this file only: step 3. Checks that the range is the whole grid: the equations are numbered over every cell
// place.
std::expected<void, PressureFailure> CheckRangeIsTheWholeGrid(const EquationInputs& inputs) {
  const std::uint32_t block_count = inputs.grid->counts().cell_blocks;
  if (inputs.blocks.first_block != 0 || inputs.blocks.block_count != block_count) {
    return BuildFailure(PressureError::kBadInput, static_cast<double>(inputs.blocks.block_count));
  }
  return {};
}

// For this file only: step 4. Checks that the geometry's arrays hold the result of this try: the mark kept beside them
// is the snapshot's step_try, which is not 0.
std::expected<void, PressureFailure> CheckGeometryIsOfThisTry(const GeometrySnapshot& geometry) {
  const bool is_mark_valid = geometry.step_try != 0 && *geometry.arrays_step_try == geometry.step_try;
  if (!is_mark_valid) {
    return BuildFailure(PressureError::kWrongStageOrder, static_cast<double>(geometry.step_try));
  }
  return {};
}

// For this file only: step 5. Checks that every array is bound to the grid's version and block count, that the buffers
// were built for at least as many blocks as the grid has, and that the buffers' arrays hold every place they are
// written at, the blob arrays included. On a CPU grid the material boundaries are sorted by face piece, each below the
// face places of the grid; on a GPU grid they are GPU memory, and a launch checks them (ApplyMaterialBoundariesOnGpu).
std::expected<void, PressureFailure>
CheckArraysHoldTheGrid(const EquationInputs& inputs, const PressureBuffers& buffers) {
  const grid::StaggeredGrid& staggered_grid = *inputs.grid;
  const std::uint32_t block_count = staggered_grid.counts().cell_blocks;
  const auto block_count_value = static_cast<double>(block_count);
  bool are_arrays_bound = inputs.geometry.grid_version.value == staggered_grid.version().value
      && ComputeIsBoundToGrid(*inputs.geometry.cells, staggered_grid)
      && ComputeIsBoundToGrid(*inputs.geometry.face_pieces, staggered_grid)
      && ComputeIsBoundToGrid(*inputs.velocity_before_pressure, staggered_grid)
      && ComputeIsBoundToGrid(*inputs.mixture_density, staggered_grid)
      && ComputeIsBoundToGrid(*inputs.bulk_stiffness, staggered_grid)
      && ComputeIsBoundToGrid(*inputs.carried_pressure, staggered_grid);
  if (inputs.added_volume_rate != nullptr) {
    are_arrays_bound = are_arrays_bound && ComputeIsBoundToGrid(*inputs.added_volume_rate, staggered_grid);
  }
  if (inputs.gas_pressure_above_atmosphere != nullptr) {
    are_arrays_bound = are_arrays_bound && ComputeIsBoundToGrid(*inputs.gas_pressure_above_atmosphere, staggered_grid)
        && ComputeIsBoundToGrid(*inputs.holds_tracked_gas, staggered_grid);
  }
  if (inputs.air_pockets != nullptr) {
    are_arrays_bound = are_arrays_bound && ComputeIsBoundToGrid(*inputs.air_pockets->pocket_of_cell, staggered_grid);
  }
  if (inputs.sealed_gas_blob_of_cell != nullptr) {
    are_arrays_bound = are_arrays_bound && ComputeIsBoundToGrid(*inputs.sealed_gas_blob_of_cell, staggered_grid)
        && ComputeIsBoundToGrid(*inputs.gas_pressure_above_background, staggered_grid);
  }
  if (!are_arrays_bound) {
    return BuildFailure(PressureError::kWrongGridVersion, block_count_value);
  }
  const std::uint32_t buffer_block_count = buffers.max_cells() / static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
  if (block_count > buffer_block_count) {
    return BuildFailure(PressureError::kWrongGridVersion, block_count_value);
  }
  const std::size_t cell_place_count = std::size_t{block_count} * static_cast<std::size_t>(grid::kCellPlacesPerBlock);
  const std::size_t face_place_count = std::size_t{block_count} * static_cast<std::size_t>(grid::kFacePlacesPerBlock);
  const PressureArrays& arrays = ToPressureArrays(buffers);
  const bool do_arrays_hold_the_grid = arrays.cell_equations.size() >= cell_place_count
      && arrays.equation_of_cell.size() >= cell_place_count && arrays.first_equation_of_block.size() >= block_count
      && arrays.connections.size() >= face_place_count;
  const bool do_blob_arrays_hold_the_grid = arrays.blob_labels.size() >= cell_place_count
      && arrays.blobs.size() >= cell_place_count && arrays.block_partials.size() >= cell_place_count
      && arrays.first_partial_of_group.size() >= cell_place_count + 1 && arrays.group_totals.size() >= cell_place_count
      && !arrays.solve_vectors.empty() && arrays.solve_vectors[0].size() >= cell_place_count
      && arrays.connection_offsets.size() >= cell_place_count + 1 && arrays.connection_flags.size() >= face_place_count
      && arrays.equation_blob_destinations.size() >= cell_place_count
      && arrays.equation_blob_order.size() >= cell_place_count;
  if (!do_arrays_hold_the_grid || !do_blob_arrays_hold_the_grid) {
    return BuildFailure(PressureError::kBadInput, block_count_value);
  }
  if (staggered_grid.run_on() != RunOn::kCpu) {
    return {};
  }
  std::uint64_t previous_face_place = 0;
  bool is_first = true;
  for (const MaterialBoundary& boundary : inputs.material_boundaries) {
    const std::uint32_t face_place = boundary.face_piece_index.value;
    const bool is_in_order = is_first || face_place > previous_face_place;
    if (face_place >= face_place_count || !is_in_order) {
      return std::unexpected(
          ToConnectionItemFailure(PressureError::kBadInput, static_cast<double>(face_place), face_place)
      );
    }
    previous_face_place = face_place;
    is_first = false;
  }
  return {};
}

// For this file only: step 5b. Checks the list of blocking-material faces before the first write: it fits the buffers
// (at most max_blocking_material_faces), every face piece is below the face places of the grid, and the faces ascend by
// (face_piece_index, material_set), each pair once. The list is CPU memory on either processor. kBadInput at the first
// failing face's piece, or with the count as magnitude when the list is too long.
std::expected<void, PressureFailure>
CheckMaterialFacesAreListed(const EquationInputs& inputs, const PressureBuffers& buffers) {
  const std::span<const BlockingMaterialFace> faces = inputs.blocking_material_faces;
  if (faces.empty()) {
    return {};
  }
  const PressureArrays& arrays = ToPressureArrays(buffers);
  const bool do_faces_fit = faces.size() <= arrays.blocking_material_faces.size()
      && faces.size() <= arrays.blocking_material_face_coefficients.size()
      && arrays.blocking_material_list_end_equations.size() == 2
      && faces.size() <= arrays.blocking_material_list_end_equations[0].size()
      && faces.size() <= arrays.blocking_material_list_end_equations[1].size()
      && arrays.blocking_material_list_end_flows.size() == 2
      && faces.size() <= arrays.blocking_material_list_end_flows[0].size()
      && faces.size() <= arrays.blocking_material_list_end_flows[1].size();
  if (!do_faces_fit) {
    return BuildFailure(PressureError::kBadInput, static_cast<double>(faces.size()));
  }
  const std::size_t face_place_count =
      std::size_t{inputs.grid->counts().cell_blocks} * static_cast<std::size_t>(grid::kFacePlacesPerBlock);
  for (std::size_t index = 0; index < faces.size(); ++index) {
    const std::uint32_t face_place = faces[index].face_piece_index.value;
    const bool is_in_range = face_place < face_place_count;
    bool is_in_order = true;
    if (index > 0) {
      const BlockingMaterialFace& previous = faces[index - 1];
      is_in_order = previous.face_piece_index.value < face_place
          || (previous.face_piece_index.value == face_place && previous.material_set < faces[index].material_set);
    }
    if (!is_in_range || !is_in_order) {
      return std::unexpected(
          ToConnectionItemFailure(PressureError::kBadInput, static_cast<double>(face_place), face_place)
      );
    }
  }
  return {};
}

// For this file only: the check of one sealed gas blob's own values: gas_volume, background_pressure and heat_ratio
// finite and above 0, pressure_above_atmosphere and the two rates finite. The failure names the blob's first cell and
// the offending value.
std::expected<void, PressureFailure> CheckSealedGasBlobValues(const SealedGasBlob& blob) {
  const bool is_volume_valid = math::IsFinite(blob.gas_volume) && blob.gas_volume > 0.0;
  const bool is_pressure_valid = math::IsFinite(blob.background_pressure) && blob.background_pressure > 0.0;
  const bool is_ratio_valid = math::IsFinite(blob.heat_ratio) && blob.heat_ratio > 0.0;
  double offending_value = 0.0;
  if (!is_volume_valid) {
    offending_value = blob.gas_volume;
  } else if (!is_pressure_valid) {
    offending_value = blob.background_pressure;
  } else if (!is_ratio_valid) {
    offending_value = blob.heat_ratio;
  } else if (!math::IsFinite(blob.pressure_above_atmosphere)) {
    offending_value = blob.pressure_above_atmosphere;
  } else if (!math::IsFinite(blob.heat_volume_rate)) {
    offending_value = blob.heat_volume_rate;
  } else if (!math::IsFinite(blob.boundary_volume_rate)) {
    offending_value = blob.boundary_volume_rate;
  } else {
    return {};
  }
  return std::unexpected(
      PressureFailure{
          .error = PressureError::kBadInput,
          .cell_index = blob.first_cell_index,
          .magnitude = offending_value,
      }
  );
}

// For this file only: step 5c. Checks the gas group of the sealed blobs before the first write, in this order:
//   - on a CPU grid, both gas arrays are on the CPU (kRunOnCallFailed before any host read of an array);
//   - the list fits the buffers and the cell places (kBadInput, the count as magnitude);
//   - each blob's values are valid (CheckSealedGasBlobValues);
//   - every blob index of the cell array is kNoBlob or below the list's size (kBadInput at the first such cell place,
//     the index as magnitude);
//   - the first_cell_index of each blob is a cell place that the cell array gives to that blob (kBadInput, with that
//     place as cell_index and as magnitude).
// The list of blobs is CPU memory on either processor, so the first three checks run here. On a GPU grid the arrays are
// GPU memory, so the last two run on the GPU, in the same order, after the processor check
// (CheckSealedGasBlobListOnGpu).
std::expected<void, PressureFailure>
CheckSealedGasBlobsAreListed(const EquationInputs& inputs, const PressureBuffers& buffers) {
  const std::span<const SealedGasBlob> blobs = inputs.sealed_gas_blobs;
  if (inputs.sealed_gas_blob_of_cell == nullptr) {
    return {};
  }
  // The host reads both arrays below, so each must be on the CPU before any read (CheckProcessors comes later).
  const bool is_grid_on_gpu = inputs.grid->run_on() != RunOn::kCpu;
  const bool are_gas_arrays_on_cpu = inputs.sealed_gas_blob_of_cell->run_on() == RunOn::kCpu
      && (inputs.gas_pressure_above_background == nullptr
          || inputs.gas_pressure_above_background->run_on() == RunOn::kCpu);
  if (!is_grid_on_gpu && !are_gas_arrays_on_cpu) {
    return BuildFailure(PressureError::kRunOnCallFailed, static_cast<double>(blobs.size()));
  }
  const std::size_t cell_place_count =
      std::size_t{inputs.grid->counts().cell_blocks} * static_cast<std::size_t>(grid::kCellPlacesPerBlock);
  const std::size_t face_place_count =
      std::size_t{inputs.grid->counts().cell_blocks} * static_cast<std::size_t>(grid::kFacePlacesPerBlock);
  const PressureArrays& arrays = ToPressureArrays(buffers);
  if (!blobs.empty()) {
    const bool do_blobs_fit = blobs.size() <= arrays.sealed_gas_blobs.size()
        && blobs.size() <= arrays.sealed_gas_divisors.size() && blobs.size() <= arrays.sealed_gas_right_sides.size()
        && blobs.size() <= arrays.sealed_gas_blob_sums.size() && blobs.size() <= cell_place_count
        && arrays.blob_of_connection.size() >= face_place_count;
    if (!do_blobs_fit) {
      return BuildFailure(PressureError::kBadInput, static_cast<double>(blobs.size()));
    }
  }
  for (const SealedGasBlob& blob : blobs) {
    if (const std::expected<void, PressureFailure> valid = CheckSealedGasBlobValues(blob); !valid.has_value()) {
      return valid;
    }
  }
  if (is_grid_on_gpu) {
    return {};
  }
  const std::uint32_t* blob_of_cell = inputs.sealed_gas_blob_of_cell->data();
  for (std::size_t cell_place = 0; cell_place < cell_place_count; ++cell_place) {
    const std::uint32_t blob = blob_of_cell[cell_place];
    if (blob != kNoBlob && blob >= blobs.size()) {
      return std::unexpected(ToEquationItemFailure(
          PressureError::kBadInput,
          static_cast<double>(blob),
          static_cast<std::uint32_t>(cell_place)
      ));
    }
  }
  for (std::size_t blob_index = 0; blob_index < blobs.size(); ++blob_index) {
    const std::uint32_t first_cell_place = blobs[blob_index].first_cell_index.value;
    const bool is_first_cell_a_cell_place = first_cell_place < cell_place_count;
    if (!is_first_cell_a_cell_place || blob_of_cell[first_cell_place] != blob_index) {
      return std::unexpected(
          ToEquationItemFailure(PressureError::kBadInput, static_cast<double>(first_cell_place), first_cell_place)
      );
    }
  }
  return {};
}

// For this file only: step 6. Checks that the grid, the buffers and every array are on one processor, and that this
// processor can run: the CPU, or a GPU in a build with GPU code and a usable GPU. The material boundaries are on the
// processor of the grid (a span cannot be asked); the air pockets' list, the free solids and their pushes are always
// CPU memory.
std::expected<void, PressureFailure> CheckProcessors(const EquationInputs& inputs, const PressureBuffers& buffers) {
  const RunOn run_on = inputs.grid->run_on();
  bool are_arrays_on_one_processor = inputs.geometry.cells->run_on() == run_on
      && inputs.geometry.face_pieces->run_on() == run_on && inputs.velocity_before_pressure->run_on() == run_on
      && inputs.mixture_density->run_on() == run_on && inputs.bulk_stiffness->run_on() == run_on
      && inputs.carried_pressure->run_on() == run_on;
  if (inputs.added_volume_rate != nullptr) {
    are_arrays_on_one_processor = are_arrays_on_one_processor && inputs.added_volume_rate->run_on() == run_on;
  }
  if (inputs.gas_pressure_above_atmosphere != nullptr) {
    are_arrays_on_one_processor = are_arrays_on_one_processor
        && inputs.gas_pressure_above_atmosphere->run_on() == run_on && inputs.holds_tracked_gas->run_on() == run_on;
  }
  if (inputs.air_pockets != nullptr) {
    are_arrays_on_one_processor = are_arrays_on_one_processor && inputs.air_pockets->pocket_of_cell->run_on() == run_on;
  }
  if (inputs.sealed_gas_blob_of_cell != nullptr) {
    are_arrays_on_one_processor = are_arrays_on_one_processor && inputs.sealed_gas_blob_of_cell->run_on() == run_on
        && inputs.gas_pressure_above_background->run_on() == run_on;
  }
  if (!are_arrays_on_one_processor) {
    return BuildFailure(PressureError::kRunOnCallFailed);
  }
  return CheckCallIsOnOneProcessor(run_on, buffers.run_on(), run_on);
}

// For this file only: pass kPassEquations on the CPU. Visits the cell places in ascending order, numbers the cells that
// hold liquid or gas, writes their equations and the equation of each cell place, and the first equation of each block.
// Returns the equation count.
std::expected<std::uint32_t, PressureFailure> ApplyEquationPass(const EquationCall& call, PressureArrays& arrays) {
  const auto cells_per_block = static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
  std::uint32_t equation_count = 0;
  for (std::uint32_t cell_place = 0; cell_place < call.cell_place_count; ++cell_place) {
    if (cell_place % cells_per_block == 0) {
      arrays.first_equation_of_block.data()[cell_place / cells_per_block] = equation_count;
    }
    if (!ComputeHasEquation(call.cells[cell_place].content)) {
      arrays.equation_of_cell.data()[cell_place] = kNoEquation;
      continue;
    }
    const CellEquationResult result = ComputeCellEquationAt(call, cell_place);
    if (result.error != PressureError::kNone) {
      return std::unexpected(ToEquationItemFailure(result.error, result.magnitude, cell_place));
    }
    arrays.cell_equations.data()[equation_count] = result.equation;
    arrays.equation_of_cell.data()[cell_place] = equation_count;
    ++equation_count;
  }
  return equation_count;
}

// For this file only: pass kPassConnections on the CPU. Visits the face places in ascending order and writes the
// connection of each piece that is one, in that order. `connections` holds a place for every face place of the grid, so
// the list cannot overflow. When `blob_of_connection` is not null (sealed gas blobs are listed) it gets an entry for
// every face place: the blob of a blob connection, kNoBlob for every other place. Returns the connection count.
std::expected<std::uint32_t, PressureFailure> ApplyConnectionPass(
    const EquationCall& call,
    std::uint32_t face_place_count,
    CellConnection* connections,
    std::uint32_t* blob_of_connection
) {
  std::uint32_t connection_count = 0;
  for (std::uint32_t face_place = 0; face_place < face_place_count; ++face_place) {
    const ConnectionResult result = ComputeConnectionAt(call, face_place);
    if (result.error != PressureError::kNone) {
      return std::unexpected(ToConnectionItemFailure(result.error, result.magnitude, face_place));
    }
    if (blob_of_connection != nullptr) {
      blob_of_connection[face_place] = result.is_connection ? result.sealed_gas_blob : kNoBlob;
    }
    if (result.is_connection) {
      connections[connection_count] = result.connection;
      ++connection_count;
    }
  }
  return connection_count;
}

// For this file only: the buffers' scratch of one double for each blocking-material face, which exists on a GPU build
// that has faces; null otherwise.
double* FindMaterialFaceScratch(PressureArrays& arrays, RunOn run_on, std::uint32_t material_face_count) {
  const bool has_scratch = run_on != RunOn::kCpu && material_face_count > 0;
  return has_scratch ? arrays.blocking_material_velocity_scratch.data() : nullptr;
}

// For this file only: step 6b. Checks that the free solids fit the buffers (one G and one push sum each), that the
// pushes are no more than the buffers' limit (max_free_solid_pushes) and that the motion before pressure, when given,
// holds 6 numbers for each free solid. The magnitude is the offending count.
std::expected<void, PressureFailure>
CheckFreeSolidsFitTheBuffers(const EquationInputs& inputs, const PressureBuffers& buffers) {
  const PressureArrays& arrays = ToPressureArrays(buffers);
  const std::size_t free_solid_count = inputs.free_solids.size();
  const bool do_solids_fit = free_solid_count <= arrays.guided_inverse_masses.size()
      && free_solid_count <= arrays.free_solid_push_sums.size()
      && free_solid_count <= std::numeric_limits<std::uint32_t>::max();
  if (!do_solids_fit) {
    return BuildFailure(PressureError::kBadInput, static_cast<double>(free_solid_count));
  }
  const std::size_t push_count = inputs.free_solid_pushes.size();
  if (push_count > arrays.max_free_solid_pushes) {
    return BuildFailure(PressureError::kBadInput, static_cast<double>(push_count));
  }
  const std::size_t motion_count = inputs.free_solid_motion_before_pressure.size();
  const bool is_motion_sized = motion_count == 0 || motion_count == 6 * free_solid_count;
  if (!is_motion_sized) {
    return BuildFailure(PressureError::kBadInput, static_cast<double>(motion_count));
  }
  return {};
}

// For this file only: pass kPassBalances on the CPU. Visits the face places in ascending order and adds each face
// piece to the balances of its ends (ApplyFacePieceToBalances): the flow before pressure of every piece, a connection
// or not, and the flow_per_pressure of each connection. A piece with an equation end whose values are not finite
// fails with that piece. (The check of each cell's sums is its own pass, ApplyBalanceSumPass.) `connections` is the
// list of the connection pass, in ascending face_piece_index, so the next unread connection is the one at the next
// face place that is a connection.
std::expected<void, PressureFailure> ApplyBalancePass(
    const EquationCall& call,
    std::uint32_t face_place_count,
    const CellConnection* connections,
    std::uint32_t connection_count,
    CellEquation* cell_equations
) {
  std::uint32_t next_connection = 0;
  for (std::uint32_t face_place = 0; face_place < face_place_count; ++face_place) {
    const bool is_connection =
        next_connection < connection_count && connections[next_connection].face_piece_index.value == face_place;
    const CellConnection* connection = is_connection ? &connections[next_connection] : nullptr;
    const PieceCheck checked = ApplyFacePieceToBalances(call, face_place, connection, cell_equations);
    if (checked.error != PressureError::kNone) {
      return std::unexpected(ToConnectionItemFailure(checked.error, checked.magnitude, face_place));
    }
    if (is_connection) {
      ++next_connection;
    }
  }
  return {};
}

// For this file only: the pass of the blocking-material faces on the CPU (after kPassBalances, before the sums are
// checked). Copies the faces to the buffers, and for each in input order writes its coefficients, the equation of each
// end and the flow imbalance it adds to each end before the pressure (-s (A u - coverage_volume_rate), m3/s: minus
// the flow at the low end, plus it at the high end), then adds it to the balances of its solved ends
// (ApplyMaterialFaceToBalances). A face that ComputeMaterialFaceAt rejects fails with its piece. Reads and writes the
// buffers' blocking_material_faces, blocking_material_face_coefficients, blocking_material_list_end_equations (both)
// and blocking_material_list_end_flows (both; the flow lists are read by the solve's operator, which will scan each
// equation's material list instead of every face); the ladder pairs are the ladder's, and the velocities after pressure
// are the step's SolvedArrays span: both stay untouched.
std::expected<void, PressureFailure>
ApplyMaterialFacePass(const EquationInputs& inputs, const EquationCall& call, PressureArrays& arrays) {
  const std::span<const BlockingMaterialFace> faces = inputs.blocking_material_faces;
  for (std::size_t index = 0; index < faces.size(); ++index) {
    const MaterialFaceResult result = ComputeMaterialFaceAt(call, faces[index]);
    if (result.error != PressureError::kNone) {
      return std::unexpected(
          ToConnectionItemFailure(result.error, result.magnitude, faces[index].face_piece_index.value)
      );
    }
    arrays.blocking_material_faces.data()[index] = faces[index];
    arrays.blocking_material_face_coefficients.data()[index] = result.coefficients;
    arrays.blocking_material_list_end_equations[0].data()[index] = result.equation_low;
    arrays.blocking_material_list_end_equations[1].data()[index] = result.equation_high;
    arrays.blocking_material_list_end_flows[0].data()[index] = -result.flow_before_pressure;
    arrays.blocking_material_list_end_flows[1].data()[index] = result.flow_before_pressure;
    ApplyMaterialFaceToBalances(result, arrays.cell_equations.data());
  }
  return {};
}

// For this file only: pass kPassBalanceSums on the CPU. After every face piece is added, checks in ascending equation
// order (the order of the cell places) that the flow imbalance and the own weight of each cell are finite: a sum of
// finite pieces can still overflow. Fails kNotFinite at the lowest such cell.
std::expected<void, PressureFailure>
ApplyBalanceSumPass(const CellEquation* cell_equations, std::uint32_t equation_count) {
  for (std::uint32_t equation = 0; equation < equation_count; ++equation) {
    const CellEquation& cell = cell_equations[equation];
    if (!math::IsFinite(cell.flow_imbalance_before_pressure)) {
      return std::unexpected(
          ToEquationItemFailure(PressureError::kNotFinite, cell.flow_imbalance_before_pressure, cell.cell_index.value)
      );
    }
    if (!math::IsFinite(cell.own_weight)) {
      return std::unexpected(ToEquationItemFailure(PressureError::kNotFinite, cell.own_weight, cell.cell_index.value));
    }
  }
  return {};
}

// For this file only: pass kPassFreeSolids on the CPU. Writes G of each free solid, once for the build. A solid that
// ComputeGuidedInverseMass rejects (a mass that is not above 0, a value that is not finite, an inertia that is not
// positive) fails with kBadInput and its index.
std::expected<void, PressureFailure>
ApplyFreeSolidPass(std::span<const FreeSolidInertia> free_solids, GuidedInverseMass* inverse_masses) {
  for (std::size_t solid = 0; solid < free_solids.size(); ++solid) {
    const PressureError error = ComputeGuidedInverseMass(free_solids[solid], inverse_masses[solid]);
    if (error != PressureError::kNone) {
      return std::unexpected(ToFreeSolidItemFailure(error, static_cast<std::uint32_t>(solid)));
    }
  }
  return {};
}

// For this file only: pass kPassPushes on the CPU. Checks each push in list order: its solid is in the list and its
// equation below the equation count (kBadInput), the list is sorted by (solid_index, equation_index) (kBadInput), and
// its force and torque are finite (kNotFinite). The failure's magnitude is the push's index.
// clang-tidy: the number of free solids and the number of equations are two counts, in that order.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
std::expected<void, PressureFailure>
ApplyPushPass(std::span<const FreeSolidPush> pushes, std::size_t free_solid_count, std::uint32_t equation_count) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  for (std::size_t push = 0; push < pushes.size(); ++push) {
    const FreeSolidPush& current = pushes[push];
    const auto push_index = static_cast<std::uint32_t>(push);
    const bool is_solid_listed = current.solid_index < free_solid_count;
    const bool is_equation_counted = current.equation_index < equation_count;
    if (!is_solid_listed || !is_equation_counted) {
      return std::unexpected(ToPushItemFailure(PressureError::kBadInput, push_index));
    }
    if (push > 0) {
      const FreeSolidPush& previous = pushes[push - 1];
      const bool is_after_previous = previous.solid_index < current.solid_index
          || (previous.solid_index == current.solid_index && previous.equation_index <= current.equation_index);
      if (!is_after_previous) {
        return std::unexpected(ToPushItemFailure(PressureError::kBadInput, push_index));
      }
    }
    if (!math::IsFinite(current.force_per_pressure) || !math::IsFinite(current.torque_per_pressure)) {
      return std::unexpected(ToPushItemFailure(PressureError::kNotFinite, push_index));
    }
  }
  return {};
}

// For this file only: the equations at the two ends of each blocking-material face (the buffers' end arrays),
// kNoEquation for an unsolved end. `count` entries each.
struct MaterialFaceEnds {
  const std::uint32_t* low = nullptr;
  const std::uint32_t* high = nullptr;
  std::uint32_t count = 0;
};

// For this file only: one label pass over the blocking-material faces with two solved ends, which join their two
// equations as a connection does. Returns whether a label was lowered.
bool ApplyMaterialFaceJoins(std::uint32_t* labels, const MaterialFaceEnds& material_ends) {
  bool is_changed = false;
  for (std::uint32_t face = 0; face < material_ends.count; ++face) {
    const std::uint32_t low = material_ends.low[face];
    const std::uint32_t high = material_ends.high[face];
    if (low == kNoEquation || high == kNoEquation) {
      continue;
    }
    const bool is_low_lowered = ApplySmallestLabel(labels, low, &high, 1);
    const bool is_high_lowered = ApplySmallestLabel(labels, high, &low, 1);
    is_changed = is_changed || is_low_lowered || is_high_lowered;
  }
  return is_changed;
}

// For this file only: the sealed gas blobs as the label passes see them: the blob of each face place's connection (null
// without blobs), the number of blobs, and a scratch array of that many entries for the hub of each blob.
struct SealedGasJoins {
  const std::uint32_t* blob_of_connection = nullptr;
  std::uint32_t* hubs = nullptr;
  std::uint32_t blob_count = 0;
};

// For this file only: starts the hub of each sealed gas blob: the liquid equation of its first connection, kNoEquation
// for a blob with none. The cells joined to one blob are one liquid blob, so each joins its blob's hub.
void ApplySealedGasHubs(
    const SealedGasJoins& joins,
    const CellConnection* connections,
    std::uint32_t connection_count
) {
  for (std::uint32_t blob = 0; blob < joins.blob_count; ++blob) {
    joins.hubs[blob] = kNoEquation;
  }
  for (std::uint32_t index = 0; index < connection_count; ++index) {
    const std::uint32_t blob = joins.blob_of_connection[connections[index].face_piece_index.value];
    if (blob != kNoBlob && joins.hubs[blob] == kNoEquation) {
      joins.hubs[blob] = ComputeLiquidEquationOfConnection(connections[index]);
    }
  }
}

// For this file only: one label pass over the blob connections: the liquid cell of each joins the hub of its blob.
// Returns whether a label was lowered.
bool ApplySealedGasJoins(
    std::uint32_t* labels,
    const SealedGasJoins& joins,
    const CellConnection* connections,
    std::uint32_t connection_count
) {
  bool is_changed = false;
  for (std::uint32_t index = 0; index < connection_count; ++index) {
    const std::uint32_t blob = joins.blob_of_connection[connections[index].face_piece_index.value];
    if (blob == kNoBlob) {
      continue;
    }
    const std::uint32_t equation = ComputeLiquidEquationOfConnection(connections[index]);
    const std::uint32_t hub = joins.hubs[blob];
    const bool is_equation_lowered = ApplySmallestLabel(labels, equation, &hub, 1);
    const bool is_hub_lowered = ApplySmallestLabel(labels, hub, &equation, 1);
    is_changed = is_changed || is_equation_lowered || is_hub_lowered;
  }
  return is_changed;
}

// For this file only: the label passes of the blobs. labels[equation] starts as the equation index; each pass lowers a
// label over the connections between two equation cells and over the consecutive pushes of one free solid (the cells
// that push one solid are one set), over the blocking-material faces with two solved ends, over the connections to one
// sealed gas blob (ApplySealedGasJoins), then by pointer jumping,
// until a pass changes nothing: the label of each equation is then the smallest equation index of its blob, which is
// the smallest cell place, since the equations ascend with the cells. A set of n equations is settled after n passes
// and the next pass sees no change; more than n + 2 passes contradicts the steps (kInternalFault). Cost: a pass visits
// every connection, so this reference half of the CPU is O(equations x connections) in the worst case, as the air
// pocket search.
std::expected<void, PressureFailure> ApplyBlobLabelPasses(
    std::uint32_t* labels,
    std::uint32_t equation_count,
    const CellConnection* connections,
    std::uint32_t connection_count,
    std::span<const FreeSolidPush> pushes,
    const MaterialFaceEnds& material_ends,
    const SealedGasJoins& sealed_gas_joins
) {
  for (std::uint32_t equation = 0; equation < equation_count; ++equation) {
    labels[equation] = equation;
  }
  if (sealed_gas_joins.blob_count > 0) {
    ApplySealedGasHubs(sealed_gas_joins, connections, connection_count);
  }
  const std::uint64_t pass_limit = std::uint64_t{equation_count} + 2;
  for (std::uint64_t pass = 0; pass < pass_limit; ++pass) {
    bool is_changed = false;
    for (std::uint32_t index = 0; index < connection_count; ++index) {
      const std::uint32_t low = connections[index].equation_low;
      const std::uint32_t high = connections[index].equation_high;
      if (low == kNoEquation || high == kNoEquation) {
        continue;
      }
      const bool is_low_lowered = ApplySmallestLabel(labels, low, &high, 1);
      const bool is_high_lowered = ApplySmallestLabel(labels, high, &low, 1);
      is_changed = is_changed || is_low_lowered || is_high_lowered;
    }
    is_changed = ApplyMaterialFaceJoins(labels, material_ends) || is_changed;
    if (sealed_gas_joins.blob_count > 0) {
      is_changed = ApplySealedGasJoins(labels, sealed_gas_joins, connections, connection_count) || is_changed;
    }
    for (std::size_t push = 1; push < pushes.size(); ++push) {
      if (pushes[push].solid_index != pushes[push - 1].solid_index) {
        continue;
      }
      const std::uint32_t previous_equation = pushes[push - 1].equation_index;
      const std::uint32_t equation = pushes[push].equation_index;
      const bool is_equation_lowered = ApplySmallestLabel(labels, equation, &previous_equation, 1);
      const bool is_previous_lowered = ApplySmallestLabel(labels, previous_equation, &equation, 1);
      is_changed = is_changed || is_equation_lowered || is_previous_lowered;
    }
    for (std::uint32_t equation = 0; equation < equation_count; ++equation) {
      is_changed = ApplyPointerJump(labels, equation) || is_changed;
    }
    if (!is_changed) {
      return {};
    }
  }
  return BuildFailure(PressureError::kInternalFault, static_cast<double>(pass_limit));
}

// For this file only: numbers the blobs in ascending first cell and writes the blob_index of each equation. An equation
// whose label is its own index starts a blob; every other equation takes the blob of its label, which is a lower
// equation and so is numbered already. Starts each blob as a sealed blob with no volume, to be raised by the class and
// total passes. Returns the number of blobs.
std::expected<std::uint32_t, PressureFailure> ApplyBlobNumbering(PressureArrays& arrays, std::uint32_t equation_count) {
  const std::uint32_t* labels = arrays.blob_labels.data();
  CellEquation* cell_equations = arrays.cell_equations.data();
  std::uint32_t blob_count = 0;
  for (std::uint32_t equation = 0; equation < equation_count; ++equation) {
    const std::uint32_t label = labels[equation];
    if (label > equation) {
      return std::unexpected(ToEquationItemFailure(
          PressureError::kInternalFault,
          static_cast<double>(label),
          cell_equations[equation].cell_index.value
      ));
    }
    if (label == equation) {
      arrays.blobs.data()[blob_count] = PressureBlob{.first_cell_index = cell_equations[equation].cell_index};
      cell_equations[equation].blob_index = blob_count;
      ++blob_count;
    } else {
      cell_equations[equation].blob_index = cell_equations[label].blob_index;
    }
  }
  return blob_count;
}

// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// For this file only: the class that the connections [first_connection, end_connection) offer their blobs:
// kHasReferencePressure for a connection with an air end (other than a connection to a sealed gas blob), which is
// kCanBeSqueezed for a connection to a sealed gas blob (the blob's squeeze allowance makes the equations definite). A
// blob takes the strongest class its parts offer, so the order of the connections does not matter.
void ApplyClassesOfConnections(
    PressureArrays& arrays,
    std::uint32_t first_connection,
    std::uint32_t end_connection,
    const std::uint32_t* blob_of_connection
) {
  const CellEquation* cell_equations = arrays.cell_equations.data();
  PressureBlob* blobs = arrays.blobs.data();
  for (std::uint32_t index = first_connection; index < end_connection; ++index) {
    const CellConnection& connection = arrays.connections.data()[index];
    const bool is_low_air = connection.equation_low == kNoEquation;
    const bool is_high_air = connection.equation_high == kNoEquation;
    if (!is_low_air && !is_high_air) {
      continue;
    }
    const std::uint32_t equation = is_low_air ? connection.equation_high : connection.equation_low;
    PressureBlob& blob = blobs[cell_equations[equation].blob_index];
    const bool is_blob_connection =
        blob_of_connection != nullptr && blob_of_connection[connection.face_piece_index.value] != kNoBlob;
    blob.blob_class = ComputeStrongerBlobClass(
        blob.blob_class,
        is_blob_connection ? BlobClass::kCanBeSqueezed : BlobClass::kHasReferencePressure
    );
  }
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// For this file only: the class that the blocking-material faces offer: a face with one solved end is a reference end,
// its g holds the blob's pressure.
void ApplyClassesOfMaterialFaces(PressureArrays& arrays, const MaterialFaceEnds& material_ends) {
  const CellEquation* cell_equations = arrays.cell_equations.data();
  PressureBlob* blobs = arrays.blobs.data();
  for (std::uint32_t face = 0; face < material_ends.count; ++face) {
    const std::uint32_t low = material_ends.low[face];
    const std::uint32_t high = material_ends.high[face];
    if ((low == kNoEquation) == (high == kNoEquation)) {
      continue;
    }
    const std::uint32_t equation = low == kNoEquation ? high : low;
    PressureBlob& blob = blobs[cell_equations[equation].blob_index];
    blob.blob_class = ComputeStrongerBlobClass(blob.blob_class, BlobClass::kHasReferencePressure);
  }
}

// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// For this file only: the class that the equations [first_equation, end_equation) offer: kCanBeSqueezed for a cell
// with a squeeze allowance above 0.
void ApplyClassesOfSqueeze(PressureArrays& arrays, std::uint32_t first_equation, std::uint32_t end_equation) {
  const CellEquation* cell_equations = arrays.cell_equations.data();
  PressureBlob* blobs = arrays.blobs.data();
  for (std::uint32_t equation = first_equation; equation < end_equation; ++equation) {
    if (cell_equations[equation].squeeze_allowance > 0.0) {
      PressureBlob& blob = blobs[cell_equations[equation].blob_index];
      blob.blob_class = ComputeStrongerBlobClass(blob.blob_class, BlobClass::kCanBeSqueezed);
    }
  }
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// For this file only: the class of each blob, from every part: its connections, its blocking-material faces and its
// squeezable cells (the three functions above, over everything).
// clang-tidy: the number of equations and the number of connections are two counts, in that order.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
void ApplyBlobClasses(
    PressureArrays& arrays,
    std::uint32_t equation_count,
    std::uint32_t connection_count,
    const MaterialFaceEnds& material_ends,
    const std::uint32_t* blob_of_connection
) {
  ApplyClassesOfConnections(arrays, 0, connection_count, blob_of_connection);
  ApplyClassesOfMaterialFaces(arrays, material_ends);
  ApplyClassesOfSqueeze(arrays, 0, equation_count);
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// For this file only: the filled volume of each blob, the per-group sum of its cells' filled volumes. The value of
// each equation is read from its CellEquation, so the call touches no solve vector (the batched build keeps the right
// sides in the first one while the blobs are summed).
std::expected<void, PressureFailure>
ApplyBlobFilledVolumes(PressureArrays& arrays, std::uint32_t equation_count, std::uint32_t blob_count) {
  const CellEquation* cell_equations = arrays.cell_equations.data();
  if (const std::expected<void, PressureFailure> summed = ApplyGroupTotalsOfBlobs(
          arrays,
          equation_count,
          blob_count,
          [cell_equations](std::uint32_t equation) {
            return cell_equations[equation].filled_volume;
          }
      );
      !summed.has_value()) {
    return summed;
  }
  for (std::uint32_t blob = 0; blob < blob_count; ++blob) {
    arrays.blobs.data()[blob].filled_volume = arrays.group_totals.data()[blob];
  }
  return {};
}

// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// For this file only: the start of the right-hand side (m3/s, in the first solve vector, by equation index) of the
// equations [first_equation, end_equation) (ComputeStartOfRightHandSide).
void ApplyStartOfRightHandSides(PressureArrays& arrays, std::uint32_t first_equation, std::uint32_t end_equation) {
  double* right_hand_sides = arrays.solve_vectors[0].data();
  for (std::uint32_t equation = first_equation; equation < end_equation; ++equation) {
    right_hand_sides[equation] = ComputeStartOfRightHandSide(arrays.cell_equations.data()[equation]);
  }
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// For this file only: adds the terms of the connections [first_connection, end_connection), in ascending
// face_piece_index, to the right-hand sides of their ends. Every equation must have its start before the first call,
// and the ranges must be added in ascending order, so each right-hand side takes its terms in the bits of
// ComputeRightHandSideOfRow.
void ApplyTermsOfConnectionsToRightHandSides(
    PressureArrays& arrays,
    std::uint32_t first_connection,
    std::uint32_t end_connection
) {
  double* right_hand_sides = arrays.solve_vectors[0].data();
  for (std::uint32_t index = first_connection; index < end_connection; ++index) {
    ApplyConnectionToRightHandSides(arrays.connections.data()[index], right_hand_sides);
  }
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// For this file only: the check of the right-hand sides of the equations [first_equation, end_equation), lowest first:
// one in a kSealed blob that is not finite fails kNotFinite at its cell, and a right-hand side of another class is set
// to 0 (only the sealed blobs sum their right-hand sides).
std::expected<void, PressureFailure>
CheckRightHandSidesOfSealedBlobs(PressureArrays& arrays, std::uint32_t first_equation, std::uint32_t end_equation) {
  double* right_hand_sides = arrays.solve_vectors[0].data();
  const PressureBlob* blobs = arrays.blobs.data();
  for (std::uint32_t equation = first_equation; equation < end_equation; ++equation) {
    const CellEquation& cell = arrays.cell_equations.data()[equation];
    const bool is_sealed = blobs[cell.blob_index].blob_class == BlobClass::kSealed;
    if (is_sealed && !math::IsFinite(right_hand_sides[equation])) {
      return std::unexpected(
          ToEquationItemFailure(PressureError::kNotFinite, right_hand_sides[equation], cell.cell_index.value)
      );
    }
    if (!is_sealed) {
      right_hand_sides[equation] = 0.0;
    }
  }
  return {};
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// For this file only: the incompatible volume rate of each kSealed blob, and its check. The rate of a kSealed blob is
// the per-group sum of its cells' right-hand sides (the first solve vector, finished and checked), 0 for the other
// classes. Then each kSealed blob is checked in ascending first cell (ComputeSealedBlobError): a rate that is not
// finite fails kNotFinite, a rate above the limit fails kSealedBlobVolumeMismatch when `is_mismatch_checked`. Both
// failures name the blob (ToBlobItemFailure). clang-tidy: the numbers of equations and blobs are two counts, in that
// order. NOLINTBEGIN(bugprone-easily-swappable-parameters)
std::expected<void, PressureFailure> ApplyBlobRateTotals(
    PressureArrays& arrays,
    std::uint32_t equation_count,
    std::uint32_t blob_count,
    bool is_mismatch_checked,
    double max_volume_error_rate
) {
  const double* right_hand_sides = arrays.solve_vectors[0].data();
  PressureBlob* blobs = arrays.blobs.data();
  if (const std::expected<void, PressureFailure> summed = ApplyGroupTotalsOfBlobs(
          arrays,
          equation_count,
          blob_count,
          [right_hand_sides](std::uint32_t equation) {
            return right_hand_sides[equation];
          }
      );
      !summed.has_value()) {
    return summed;
  }
  for (std::uint32_t blob = 0; blob < blob_count; ++blob) {
    const bool is_sealed = blobs[blob].blob_class == BlobClass::kSealed;
    blobs[blob].incompatible_volume_rate = is_sealed ? arrays.group_totals.data()[blob] : 0.0;
  }
  for (std::uint32_t blob = 0; blob < blob_count; ++blob) {
    if (blobs[blob].blob_class != BlobClass::kSealed) {
      continue;
    }
    const PressureError error = ComputeSealedBlobError(blobs[blob], max_volume_error_rate);
    const bool is_failure = error == PressureError::kNotFinite
        || (error == PressureError::kSealedBlobVolumeMismatch && is_mismatch_checked);
    if (is_failure) {
      return std::unexpected(ToBlobItemFailure(
          error,
          blobs[blob].incompatible_volume_rate,
          max_volume_error_rate * blobs[blob].filled_volume,
          blobs[blob].first_cell_index.value
      ));
    }
  }
  return {};
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// For this file only: the incompatible volume rate of each kSealed blob, and its check, in one piece. The right-hand
// side of each equation is built in one pass over the connections (ComputeStartOfRightHandSide, then each connection's
// terms in ascending face_piece_index: the bits of ComputeRightHandSideOfRow); one that is not finite in a kSealed blob
// fails kNotFinite at its cell (the lowest first); then the totals and the check of ApplyBlobRateTotals.
// clang-tidy: the numbers of equations, connections and blobs are three counts, in that order.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
std::expected<void, PressureFailure> ApplyBlobRates(
    PressureArrays& arrays,
    std::uint32_t equation_count,
    std::uint32_t connection_count,
    std::uint32_t blob_count,
    bool is_mismatch_checked,
    double max_volume_error_rate
) {
  ApplyStartOfRightHandSides(arrays, 0, equation_count);
  ApplyTermsOfConnectionsToRightHandSides(arrays, 0, connection_count);
  if (const std::expected<void, PressureFailure> checked = CheckRightHandSidesOfSealedBlobs(arrays, 0, equation_count);
      !checked.has_value()) {
    return checked;
  }
  return ApplyBlobRateTotals(arrays, equation_count, blob_count, is_mismatch_checked, max_volume_error_rate);
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// For this file only: step 16, the blobs of the build (labels, numbering, classes, filled volumes, rates and the sealed
// check of the build). Returns the number of blobs.
std::expected<std::uint32_t, PressureFailure> BuildBlobsOfEquations(
    PressureArrays& arrays,
    std::uint32_t equation_count,
    std::uint32_t connection_count,
    std::span<const FreeSolidPush> pushes,
    const MaterialFaceEnds& material_ends,
    const SealedGasJoins& sealed_gas_joins,
    SealedBlobCheck sealed_blob_check,
    double max_volume_error_rate
) {
  if (const std::expected<void, PressureFailure> labelled = ApplyBlobLabelPasses(
          arrays.blob_labels.data(),
          equation_count,
          arrays.connections.data(),
          connection_count,
          pushes,
          material_ends,
          sealed_gas_joins
      );
      !labelled.has_value()) {
    return std::unexpected(labelled.error());
  }
  const std::expected<std::uint32_t, PressureFailure> blob_count = ApplyBlobNumbering(arrays, equation_count);
  if (!blob_count.has_value()) {
    return blob_count;
  }
  ApplyBlobClasses(arrays, equation_count, connection_count, material_ends, sealed_gas_joins.blob_of_connection);
  if (const std::expected<void, PressureFailure> filled = ApplyBlobFilledVolumes(arrays, equation_count, *blob_count);
      !filled.has_value()) {
    return std::unexpected(filled.error());
  }
  const bool is_mismatch_checked = sealed_blob_check == SealedBlobCheck::kWhenBuilt;
  if (const std::expected<void, PressureFailure> rated = ApplyBlobRates(
          arrays,
          equation_count,
          connection_count,
          *blob_count,
          is_mismatch_checked,
          max_volume_error_rate
      );
      !rated.has_value()) {
    return std::unexpected(rated.error());
  }
  return *blob_count;
}

// For this file only: the pass of the sealed gas blobs on the CPU (kPassSealedGasBlobs, after the blobs). Copies the
// listed blobs to the buffers and writes the divisor D and the right side r of each, in list order, from the
// connections that lead to it (ComputeSealedGasBlobAt). A blob whose sums are not finite fails kNotFinite and names its
// first cell (ToBlobItemFailure, the value as magnitude).
std::expected<void, PressureFailure> ApplySealedGasBlobPass(
    std::span<const SealedGasBlob> blobs,
    double step_duration,
    const EquationArrays& partial_record,
    PressureArrays& arrays
) {
  for (std::size_t index = 0; index < blobs.size(); ++index) {
    const auto blob_index = static_cast<std::uint32_t>(index);
    const SealedGasBlobResult result = ComputeSealedGasBlobAt(partial_record, blobs[index], blob_index, step_duration);
    if (result.error != PressureError::kNone) {
      return std::unexpected(
          ToBlobItemFailure(result.error, result.magnitude, 0.0, blobs[index].first_cell_index.value)
      );
    }
    arrays.sealed_gas_blobs.data()[index] = blobs[index];
    arrays.sealed_gas_divisors.data()[index] = result.divisor;
    arrays.sealed_gas_right_sides.data()[index] = result.right_side;
  }
  return {};
}

// For this file only: whether `equations` is the build its buffers hold now: a build number that is not 0 and that the
// buffers' record still shows.
bool ComputeAreEquationsCurrent(const PressureEquations& equations) {
  const EquationArrays* record = equations.arrays;
  return record != nullptr && record->build_number_in_buffers != nullptr && equations.build_number != 0
      && *record->build_number_in_buffers == equations.build_number;
}

// For this file only: the number of air pockets of `air_pockets`, 0 for none.
std::size_t ComputePocketCount(const AirPockets* air_pockets) {
  return air_pockets == nullptr ? 0 : air_pockets->pockets.size();
}

// For this file only: writes the pressure of each air pocket above the atmosphere, in pocket order, to the first
// entries of group_totals (the steps take plain arrays) and points `call` at them, so the build allocates nothing.
// group_totals is free for this: only the connection passes read the pocket pressures, and the totals of the blobs
// (step 16) write group_totals after the last of them. A call without pockets leaves the pointer null.
// Fails: kBadInput (magnitude the count) when there are more pockets than group_totals holds (one for each cell place,
// which a list of pockets from FindAirPockets cannot exceed).
std::expected<void, PressureFailure>
WritePocketPressuresOnCpu(const AirPockets* air_pockets, PressureArrays& arrays, EquationCall& call) {
  if (air_pockets == nullptr || air_pockets->pockets.empty()) {
    return {};
  }
  const std::size_t pocket_count = air_pockets->pockets.size();
  if (pocket_count > arrays.group_totals.size()) {
    return BuildFailure(PressureError::kBadInput, static_cast<double>(pocket_count));
  }
  double* pressures = arrays.group_totals.data();
  for (std::size_t pocket = 0; pocket < pocket_count; ++pocket) {
    pressures[pocket] = air_pockets->pockets[pocket].pressure_above_atmosphere;
  }
  call.pocket_pressure_above_atmosphere = pressures;
  return {};
}

// For this file only: steps 1 to 6 of BuildPressureEquations, in this order, each returning the first failure: the
// inputs given and in range, the gas group paired, the range, the geometry's mark, the arrays holding the grid, the
// material faces listed, the sealed gas blobs listed, the processors, the free solids fitting the buffers.
std::expected<void, PressureFailure>
CheckBeforeTheFirstWrite(const EquationInputs& inputs, const PressureBuffers& buffers) {
  if (const std::expected<void, PressureFailure> checked = CheckInputsAreGiven(inputs); !checked.has_value()) {
    return checked;
  }
  if (const std::expected<void, PressureFailure> checked = CheckGasGroupIsPaired(inputs); !checked.has_value()) {
    return checked;
  }
  if (const std::expected<void, PressureFailure> checked = CheckRangeIsTheWholeGrid(inputs); !checked.has_value()) {
    return checked;
  }
  if (const std::expected<void, PressureFailure> checked = CheckGeometryIsOfThisTry(inputs.geometry);
      !checked.has_value()) {
    return checked;
  }
  if (const std::expected<void, PressureFailure> checked = CheckArraysHoldTheGrid(inputs, buffers);
      !checked.has_value()) {
    return checked;
  }
  if (const std::expected<void, PressureFailure> checked = CheckMaterialFacesAreListed(inputs, buffers);
      !checked.has_value()) {
    return checked;
  }
  if (const std::expected<void, PressureFailure> checked = CheckSealedGasBlobsAreListed(inputs, buffers);
      !checked.has_value()) {
    return checked;
  }
  if (const std::expected<void, PressureFailure> checked = CheckProcessors(inputs, buffers); !checked.has_value()) {
    return checked;
  }
  if (const std::expected<void, PressureFailure> checked = CheckBatchesAreCutForGrid(*inputs.grid, buffers);
      !checked.has_value()) {
    return checked;
  }
  return CheckFreeSolidsFitTheBuffers(inputs, buffers);
}

// For this file only: what the build found: the numbers of equations, connections and blobs.
struct EquationCounts {
  std::uint32_t equation_count = 0;
  std::uint32_t connection_count = 0;
  std::uint32_t surface_tension_term_count = 0;  // The connections with a surface tension term.
  std::uint32_t blob_count = 0;
};

// For this file only: the passes of the build on the CPU, from the equations to the sealed check of the blobs.
std::expected<EquationCounts, PressureFailure>
BuildOnCpu(const EquationInputs& inputs, EquationCall& call, PressureArrays& arrays) {
  const std::expected<std::uint32_t, PressureFailure> equation_count = ApplyEquationPass(call, arrays);
  if (!equation_count.has_value()) {
    return std::unexpected(equation_count.error());
  }
  call.equation_count = *equation_count;
  const std::uint32_t face_place_count = (call.cell_place_count / static_cast<std::uint32_t>(grid::kCellPlacesPerBlock))
      * static_cast<std::uint32_t>(grid::kFacePlacesPerBlock);
  const bool has_sealed_gas = !inputs.sealed_gas_blobs.empty();
  std::uint32_t* blob_of_connection = has_sealed_gas ? arrays.blob_of_connection.data() : nullptr;
  const std::expected<std::uint32_t, PressureFailure> connection_count =
      ApplyConnectionPass(call, face_place_count, arrays.connections.data(), blob_of_connection);
  if (!connection_count.has_value()) {
    return std::unexpected(connection_count.error());
  }
  if (const std::expected<void, PressureFailure> balanced = ApplyBalancePass(
          call,
          face_place_count,
          arrays.connections.data(),
          *connection_count,
          arrays.cell_equations.data()
      );
      !balanced.has_value()) {
    return std::unexpected(balanced.error());
  }
  if (const std::expected<void, PressureFailure> material_faces_applied = ApplyMaterialFacePass(inputs, call, arrays);
      !material_faces_applied.has_value()) {
    return std::unexpected(material_faces_applied.error());
  }
  if (const std::expected<void, PressureFailure> summed =
          ApplyBalanceSumPass(arrays.cell_equations.data(), call.equation_count);
      !summed.has_value()) {
    return std::unexpected(summed.error());
  }
  if (const std::expected<void, PressureFailure> built_masses =
          ApplyFreeSolidPass(inputs.free_solids, arrays.guided_inverse_masses.data());
      !built_masses.has_value()) {
    return std::unexpected(built_masses.error());
  }
  if (const std::expected<void, PressureFailure> checked_pushes =
          ApplyPushPass(inputs.free_solid_pushes, inputs.free_solids.size(), *equation_count);
      !checked_pushes.has_value()) {
    return std::unexpected(checked_pushes.error());
  }
  const auto material_face_count = static_cast<std::uint32_t>(inputs.blocking_material_faces.size());
  const MaterialFaceEnds material_ends = {
      .low = material_face_count > 0 ? arrays.blocking_material_list_end_equations[0].data() : nullptr,
      .high = material_face_count > 0 ? arrays.blocking_material_list_end_equations[1].data() : nullptr,
      .count = material_face_count,
  };
  const auto sealed_gas_blob_count = static_cast<std::uint32_t>(inputs.sealed_gas_blobs.size());
  const SealedGasJoins sealed_gas_joins = {
      .blob_of_connection = has_sealed_gas ? blob_of_connection : nullptr,
      .hubs = arrays.equation_blob_destinations.data(),
      .blob_count = sealed_gas_blob_count,
  };
  const std::expected<std::uint32_t, PressureFailure> blob_count = BuildBlobsOfEquations(
      arrays,
      *equation_count,
      *connection_count,
      inputs.free_solid_pushes,
      material_ends,
      sealed_gas_joins,
      inputs.sealed_blob_check,
      inputs.max_volume_error_rate
  );
  if (!blob_count.has_value()) {
    return std::unexpected(blob_count.error());
  }
  if (has_sealed_gas) {
    const EquationArrays partial_record = {
        .connections = arrays.connections.data(),
        .connection_count = *connection_count,
        .blob_of_connection = blob_of_connection,
        .sealed_gas_blob_count = sealed_gas_blob_count,
    };
    if (const std::expected<void, PressureFailure> eliminated =
            ApplySealedGasBlobPass(inputs.sealed_gas_blobs, call.step_duration, partial_record, arrays);
        !eliminated.has_value()) {
      return std::unexpected(eliminated.error());
    }
  }
  std::uint32_t surface_tension_term_count = 0;
  // The same chunk step the GPU half runs: chunks of kEquationFacesPerBlock connections, the last one cut at
  // connection_count. An integer count, so the order of the chunks cannot change it.
  const std::uint32_t chunk_count = (*connection_count + kEquationFacesPerBlock - 1) / kEquationFacesPerBlock;
  for (std::uint32_t chunk = 0; chunk < chunk_count; ++chunk) {
    surface_tension_term_count += ComputeSurfaceTensionTermCountOfChunkAt(
        call,
        arrays.cell_equations.data(),
        arrays.connections.data(),
        *connection_count,
        chunk
    );
  }
  return EquationCounts{
      .equation_count = *equation_count,
      .connection_count = *connection_count,
      .surface_tension_term_count = surface_tension_term_count,
      .blob_count = *blob_count,
  };
}

// ---- The build in batches ----
//
// In the batched layout the passes above run batch by batch, in sweeps: a sweep loads every batch once, in order
// (LoadSolveBatch, which reads the cancel flag of the inputs first), and each batch visits the cell places, the face
// places, the equations or the connections that its range stores, in ascending order. The geometry and the inputs stay
// whole on the processor, as design 5 F says, so every per-item function is the one of the pass in one piece, and a
// pass that visits its items in ascending order meets them in the same order, so the arrays are the same bytes. A pass
// that stops at its first failure reports the one-piece failure: the batches ascend, so the first failing batch holds
// the lowest failing item. The sums that depend on a cut do not: the equation index of a cell and the connection index
// of a face piece come from the counts of each block and ComputeExclusivePrefixSum over the blocks, so they do not
// depend on how the grid is cut.

// For this file only: the cell places and face places of a block, as the arrays index them.
inline constexpr std::uint32_t kCellPlacesInBlock = static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
inline constexpr std::uint32_t kFacePlacesInBlock = static_cast<std::uint32_t>(grid::kFacePlacesPerBlock);

// For this file only: what the sweeps of the batched build share. The pointers outlive the build; `call` is the call of
// the passes in one piece, whose equation count is set once the equations are numbered.
struct BatchedBuild {
  const EquationInputs* inputs = nullptr;
  const EquationCall* call = nullptr;
  PressureArrays* arrays = nullptr;
  PressureArrays* loaded = nullptr;
  SolveBatches* batches = nullptr;
  std::uint32_t block_count = 0;  // The cell blocks of the grid.
  std::uint32_t equation_count = 0;  // Known after the equation indexes are made.
};

// For this file only: one sweep. Loads every batch once, in order, reading the cancel flag of the inputs before each
// load, and runs `visit_batch(batch, range)` after each, where `range` is the batch's blocks in the whole grid. Stops
// at the first batch that fails to load or whose visit fails, and returns that failure.
template <typename VisitBatch>
std::expected<void, PressureFailure> ApplySweep(const BatchedBuild& build, VisitBatch visit_batch) {
  const std::uint32_t batch_count = build.batches->batch_count();
  for (std::uint32_t batch = 0; batch < batch_count; ++batch) {
    if (const std::expected<void, PressureFailure> loaded =
            LoadSolveBatch(build.inputs->cancel_requested, batch, *build.batches);
        !loaded.has_value()) {
      return loaded;
    }
    if (const std::expected<void, PressureFailure> visited = visit_batch(batch, build.batches->range(batch));
        !visited.has_value()) {
      return visited;
    }
  }
  return {};
}

// For this file only: the first equation index of cell block `block`; the equation count for the block past the last.
std::uint32_t FindFirstEquationOfBlock(const BatchedBuild& build, std::uint32_t block) {
  return block < build.block_count ? build.arrays->first_equation_of_block.data()[block] : build.equation_count;
}

// For this file only: the exclusive prefix sum of the first `block_count` entries of `counts`, in place (entry i
// becomes the sum of the counts before block i, entry block_count the total). The total is the return value. Fails:
// kInternalFault without the order buffers; the failure of ComputeExclusivePrefixSum (kBadInput for a total that does
// not fit 32 bits).
std::expected<std::uint32_t, PressureFailure>
ApplyPrefixSumOfBlockCounts(PressureArrays& arrays, Buffer<std::uint32_t>& counts, std::uint32_t block_count) {
  if (!arrays.order_buffers.has_value()) {
    return BuildFailure(PressureError::kInternalFault);
  }
  if (const std::expected<void, BufferError> summed =
          ComputeExclusivePrefixSum(counts, block_count, counts, *arrays.order_buffers);
      !summed.has_value()) {
    return std::unexpected(ToPressureFailure(summed.error(), 0));
  }
  return counts.data()[block_count];
}

// For this file only: sweep 1, the equation indexes. Each batch counts the cells with an equation of each of its blocks
// (ComputeEquationCountOfBlockAt) into equation_blob_order, one entry for each block, then the prefix sum over the
// blocks turns the counts into the first equation index of each block. Returns the equation count. The index of a cell
// is then its block's first index plus the equation cells before it in the block: it does not depend on the cut.
// A count per batch with each batch starting at 0 would number the cells of every batch from 0 and give other indexes.
std::expected<std::uint32_t, PressureFailure> ApplyEquationIndexes(const BatchedBuild& build) {
  PressureArrays& arrays = *build.arrays;
  std::uint32_t* counts = arrays.equation_blob_order.data();
  if (const std::expected<void, PressureFailure> counted = ApplySweep(
          build,
          [&](std::uint32_t, const grid::CellBlockRange& range) -> std::expected<void, PressureFailure> {
            for (std::uint32_t block = range.first_block; block < range.first_block + range.block_count; ++block) {
              counts[block] = ComputeEquationCountOfBlockAt(build.call->cells, block);
            }
            return {};
          }
      );
      !counted.has_value()) {
    return std::unexpected(counted.error());
  }
  return ApplyPrefixSumOfBlockCounts(arrays, arrays.equation_blob_order, build.block_count);
}

// For this file only: sweep 2, the equation entries. Each batch visits the cell places of its range in ascending order
// and runs ApplyEquationAt on each, the step of pass kPassEquations: a cell with an equation gets its CellEquation at
// the index that the block's first index and the cells before it give, every cell gets its equation of the cell place,
// and first_equation_of_block is written for each block.
// Fails: the first failing cell of the pass (ToEquationItemFailure), which is the lowest.
std::expected<void, PressureFailure> ApplyEquationEntries(const BatchedBuild& build) {
  PressureArrays& arrays = *build.arrays;
  const std::uint32_t* equation_index_of_block = arrays.equation_blob_order.data();
  return ApplySweep(
      build,
      [&](std::uint32_t, const grid::CellBlockRange& range) -> std::expected<void, PressureFailure> {
        const std::uint32_t end_cell_place = (range.first_block + range.block_count) * kCellPlacesInBlock;
        for (std::uint32_t cell_place = range.first_block * kCellPlacesInBlock; cell_place < end_cell_place;
             ++cell_place) {
          const std::uint64_t failure_key = ApplyEquationAt(
              *build.call,
              equation_index_of_block,
              cell_place,
              arrays.cell_equations.data(),
              arrays.equation_of_cell.data(),
              arrays.first_equation_of_block.data()
          );
          if (failure_key != kNoFailureKey) {
            return std::unexpected(FindEquationFailureIfKeyMatches(*build.call, cell_place, failure_key));
          }
        }
        return {};
      }
  );
}

// NOLINTBEGIN(readability-function-cognitive-complexity)
// For this file only: sweep 3, the connection counts. Each batch decides, for each face place of its range in ascending
// order, whether the piece is a connection (ComputeConnectionAt: the flag of the face place, and the sealed gas blob of
// a blob connection when blobs are listed, as pass kPassConnections writes them), and counts the connections of each
// block into connection_offsets; the prefix sum over the blocks makes connection_offsets[block] the index of the first
// connection of the block, and connection_offsets[block_count] the total. Returns the connection count.
// Fails: the first failing face piece (ToConnectionItemFailure), which is the lowest.
std::expected<std::uint32_t, PressureFailure>
ApplyConnectionIndexes(const BatchedBuild& build, std::uint32_t* blob_of_connection) {
  PressureArrays& arrays = *build.arrays;
  std::uint32_t* counts = arrays.connection_offsets.data();
  if (const std::expected<void, PressureFailure> counted = ApplySweep(
          build,
          [&](std::uint32_t, const grid::CellBlockRange& range) -> std::expected<void, PressureFailure> {
            for (std::uint32_t block = range.first_block; block < range.first_block + range.block_count; ++block) {
              std::uint32_t connection_count = 0;
              for (std::uint32_t place_in_block = 0; place_in_block < kFacePlacesInBlock; ++place_in_block) {
                const std::uint32_t face_place = (block * kFacePlacesInBlock) + place_in_block;
                const ConnectionResult result = ComputeConnectionAt(*build.call, face_place);
                if (result.error != PressureError::kNone) {
                  return std::unexpected(ToConnectionItemFailure(result.error, result.magnitude, face_place));
                }
                arrays.connection_flags.data()[face_place] = result.is_connection ? 1U : 0U;
                if (blob_of_connection != nullptr) {
                  blob_of_connection[face_place] = result.is_connection ? result.sealed_gas_blob : kNoBlob;
                }
                connection_count += result.is_connection ? 1U : 0U;
              }
              counts[block] = connection_count;
            }
            return {};
          }
      );
      !counted.has_value()) {
    return std::unexpected(counted.error());
  }
  return ApplyPrefixSumOfBlockCounts(arrays, arrays.connection_offsets, build.block_count);
}
// NOLINTEND(readability-function-cognitive-complexity)

// For this file only: sweep 4, the connection entries. Each batch writes the connection of each face place of its range
// that the flags say is one, at the index that the block's first connection and the flags before it in the block give.
// Fails: kInternalFault for a flag that says connection where the piece is none (the choice and this pass compute one
// function, so no input causes it), at the face piece.
std::expected<void, PressureFailure> ApplyConnectionEntries(const BatchedBuild& build) {
  PressureArrays& arrays = *build.arrays;
  return ApplySweep(
      build,
      [&](std::uint32_t, const grid::CellBlockRange& range) -> std::expected<void, PressureFailure> {
        for (std::uint32_t block = range.first_block; block < range.first_block + range.block_count; ++block) {
          std::uint32_t connection_index = arrays.connection_offsets.data()[block];
          for (std::uint32_t place_in_block = 0; place_in_block < kFacePlacesInBlock; ++place_in_block) {
            const std::uint32_t face_place = (block * kFacePlacesInBlock) + place_in_block;
            if (arrays.connection_flags.data()[face_place] == 0) {
              continue;
            }
            const ConnectionResult result = ComputeConnectionAt(*build.call, face_place);
            if (result.error != PressureError::kNone || !result.is_connection) {
              return std::unexpected(ToConnectionItemFailure(PressureError::kInternalFault, 0.0, face_place));
            }
            arrays.connections.data()[connection_index] = result.connection;
            ++connection_index;
          }
        }
        return {};
      }
  );
}

// For this file only: sweep 5, the balances. Each batch streams the connections of its loaded blocks to the loaded
// array (WriteBatchGroups: the 80-byte connections go whole through the copy buffer, a group of items for each
// block, with the begin offsets of the connections of each block), then visits the face places of its range in
// ascending order and adds each piece to the balances of its ends (ApplyFacePieceToBalances), reading the connection of
// the piece from the loaded array. The batches ascend, so every cell receives its pieces in ascending face place, the
// bits of the one-piece pass. Fails: the first failing face piece (ToConnectionItemFailure), which is the lowest.
std::expected<void, PressureFailure> ApplyBalances(const BatchedBuild& build) {
  PressureArrays& arrays = *build.arrays;
  PressureArrays& loaded = *build.loaded;
  return ApplySweep(
      build,
      [&](std::uint32_t, const grid::CellBlockRange& range) -> std::expected<void, PressureFailure> {
        if (const std::expected<std::uint32_t, PressureFailure> streamed = WriteBatchGroups(
                arrays.connections,
                arrays.connection_offsets,
                *build.batches,
                loaded.connections,
                loaded.connection_offsets
            );
            !streamed.has_value()) {
          return std::unexpected(streamed.error());
        }
        const grid::CellBlockRange range_in_piece = build.batches->loaded_piece().range();
        const CellConnection* loaded_connections = loaded.connections.data();
        std::uint32_t next_connection = loaded.connection_offsets.data()[range_in_piece.first_block];
        const std::uint32_t end_connection =
            loaded.connection_offsets.data()[range_in_piece.first_block + range_in_piece.block_count];
        const std::uint32_t first_face_place = range.first_block * kFacePlacesInBlock;
        const std::uint32_t end_face_place = first_face_place + (range.block_count * kFacePlacesInBlock);
        for (std::uint32_t face_place = first_face_place; face_place < end_face_place; ++face_place) {
          const bool is_connection = next_connection < end_connection
              && loaded_connections[next_connection].face_piece_index.value == face_place;
          const CellConnection* connection = is_connection ? &loaded_connections[next_connection] : nullptr;
          const PieceCheck checked =
              ApplyFacePieceToBalances(*build.call, face_place, connection, arrays.cell_equations.data());
          if (checked.error != PressureError::kNone) {
            return std::unexpected(ToConnectionItemFailure(checked.error, checked.magnitude, face_place));
          }
          if (is_connection) {
            ++next_connection;
          }
        }
        return {};
      }
  );
}

// For this file only: sweep 6, the sums of the balances. Each batch checks, in ascending equation order, that the flow
// imbalance and the own weight of the equations of its range are finite (as ApplyBalanceSumPass), and starts their
// right-hand sides (ApplyStartOfRightHandSides), which need the finished balances.
// Fails: the first equation whose sums are not finite (kNotFinite, at its cell), which is the lowest.
std::expected<void, PressureFailure> ApplyBalanceSumsAndStartOfRightHandSides(const BatchedBuild& build) {
  PressureArrays& arrays = *build.arrays;
  return ApplySweep(
      build,
      [&](std::uint32_t, const grid::CellBlockRange& range) -> std::expected<void, PressureFailure> {
        const std::uint32_t first_equation = FindFirstEquationOfBlock(build, range.first_block);
        const std::uint32_t end_equation = FindFirstEquationOfBlock(build, range.first_block + range.block_count);
        for (std::uint32_t equation = first_equation; equation < end_equation; ++equation) {
          const CellEquation& cell = arrays.cell_equations.data()[equation];
          if (!math::IsFinite(cell.flow_imbalance_before_pressure)) {
            return std::unexpected(ToEquationItemFailure(
                PressureError::kNotFinite,
                cell.flow_imbalance_before_pressure,
                cell.cell_index.value
            ));
          }
          if (!math::IsFinite(cell.own_weight)) {
            return std::unexpected(
                ToEquationItemFailure(PressureError::kNotFinite, cell.own_weight, cell.cell_index.value)
            );
          }
        }
        ApplyStartOfRightHandSides(arrays, first_equation, end_equation);
        return {};
      }
  );
}

// NOLINTBEGIN(readability-function-cognitive-complexity)
// For this file only: sweep 7, the labels of the blobs. The label of a cell is the smallest cell place of its blob, and
// a blob is joined through the connections between two equation cells, the connections that lead to one sealed gas blob
// (to the hub of the blob, the liquid cell of its first connection), the blocking-material faces with two solved ends
// and the consecutive pushes of one free solid. Every one of them is a join of two cell places, and
// JoinLabelsAcrossBatches gives each group of joined places the smallest of them whatever the order or the split of the
// joins, so the labels are those of the passes in one piece: each batch adds the joins of the connections its range
// stores (in ascending connection index, so the hub of a blob is the one of the one-piece pass), and the lists that
// stay whole (material faces, pushes) are added after the last batch. The labels are left in final_labels, one for
// each cell place.
std::expected<void, PressureFailure>
ApplyBlobLabels(const BatchedBuild& build, const MaterialFaceEnds& material_ends, const SealedGasJoins& sealed_gas) {
  PressureArrays& arrays = *build.arrays;
  if (const std::expected<void, PressureFailure> reset = ResetFinalLabels(arrays.final_labels); !reset.has_value()) {
    return reset;
  }
  LabelJoinList joins(arrays.label_joins, arrays.final_labels);
  const CellEquation* cell_equations = arrays.cell_equations.data();
  const auto cell_of = [cell_equations](std::uint32_t equation) {
    return cell_equations[equation].cell_index.value;
  };
  for (std::uint32_t blob = 0; blob < sealed_gas.blob_count; ++blob) {
    sealed_gas.hubs[blob] = kNoEquation;
  }
  if (const std::expected<void, PressureFailure> swept = ApplySweep(
          build,
          [&](std::uint32_t, const grid::CellBlockRange& range) -> std::expected<void, PressureFailure> {
            const std::uint32_t first_connection = arrays.connection_offsets.data()[range.first_block];
            const std::uint32_t end_connection =
                arrays.connection_offsets.data()[range.first_block + range.block_count];
            for (std::uint32_t index = first_connection; index < end_connection; ++index) {
              const CellConnection& connection = arrays.connections.data()[index];
              if (connection.equation_low != kNoEquation && connection.equation_high != kNoEquation) {
                if (const std::expected<void, PressureFailure> added =
                        joins.Add(cell_of(connection.equation_low), cell_of(connection.equation_high));
                    !added.has_value()) {
                  return added;
                }
              }
              const std::uint32_t blob = sealed_gas.blob_of_connection != nullptr
                  ? sealed_gas.blob_of_connection[connection.face_piece_index.value]
                  : kNoBlob;
              if (blob == kNoBlob) {
                continue;
              }
              const std::uint32_t equation = ComputeLiquidEquationOfConnection(connection);
              if (sealed_gas.hubs[blob] == kNoEquation) {
                sealed_gas.hubs[blob] = equation;
                continue;
              }
              if (const std::expected<void, PressureFailure> added =
                      joins.Add(cell_of(equation), cell_of(sealed_gas.hubs[blob]));
                  !added.has_value()) {
                return added;
              }
            }
            return {};
          }
      );
      !swept.has_value()) {
    return swept;
  }
  for (std::uint32_t face = 0; face < material_ends.count; ++face) {
    const std::uint32_t low = material_ends.low[face];
    const std::uint32_t high = material_ends.high[face];
    if (low == kNoEquation || high == kNoEquation) {
      continue;
    }
    if (const std::expected<void, PressureFailure> added = joins.Add(cell_of(low), cell_of(high)); !added.has_value()) {
      return added;
    }
  }
  const std::span<const FreeSolidPush> pushes = build.inputs->free_solid_pushes;
  for (std::size_t push = 1; push < pushes.size(); ++push) {
    if (pushes[push].solid_index != pushes[push - 1].solid_index) {
      continue;
    }
    if (const std::expected<void, PressureFailure> added =
            joins.Add(cell_of(pushes[push].equation_index), cell_of(pushes[push - 1].equation_index));
        !added.has_value()) {
      return added;
    }
  }
  return joins.Flush();
}
// NOLINTEND(readability-function-cognitive-complexity)

// For this file only: sweep 8, the numbering of the blobs. Each batch visits the equations of its range in ascending
// order: an equation whose cell is the label of its own blob starts the next blob, numbered in ascending first cell,
// and every other equation takes the blob of the equation at its label, whose cell is lower and so was numbered before.
// The count of blobs is carried from batch to batch. Returns the number of blobs.
// Fails: kInternalFault for a label above its cell, or at a cell with no equation, at the cell.
std::expected<std::uint32_t, PressureFailure> ApplyBlobNumbersInBatches(const BatchedBuild& build) {
  PressureArrays& arrays = *build.arrays;
  std::uint32_t blob_count = 0;
  if (const std::expected<void, PressureFailure> numbered = ApplySweep(
          build,
          [&](std::uint32_t, const grid::CellBlockRange& range) -> std::expected<void, PressureFailure> {
            const std::uint32_t first_equation = FindFirstEquationOfBlock(build, range.first_block);
            const std::uint32_t end_equation = FindFirstEquationOfBlock(build, range.first_block + range.block_count);
            CellEquation* cell_equations = arrays.cell_equations.data();
            for (std::uint32_t equation = first_equation; equation < end_equation; ++equation) {
              const std::uint32_t cell = cell_equations[equation].cell_index.value;
              const std::uint32_t label = arrays.final_labels.data()[cell];
              const std::uint32_t label_equation = label <= cell ? arrays.equation_of_cell.data()[label] : kNoEquation;
              if (label > cell || label_equation == kNoEquation) {
                return std::unexpected(
                    ToEquationItemFailure(PressureError::kInternalFault, static_cast<double>(label), cell)
                );
              }
              if (label == cell) {
                arrays.blobs.data()[blob_count] = PressureBlob{.first_cell_index = cell_equations[equation].cell_index};
                cell_equations[equation].blob_index = blob_count;
                ++blob_count;
              } else {
                cell_equations[equation].blob_index = cell_equations[label_equation].blob_index;
              }
            }
            return {};
          }
      );
      !numbered.has_value()) {
    return std::unexpected(numbered.error());
  }
  return blob_count;
}

// For this file only: sweep 9. Each batch gives the classes that the connections of its range and the equations of its
// range offer their blobs (ApplyClassesOfConnections, ApplyClassesOfSqueeze: the strongest class wins, so the order
// does not matter), adds the terms of its connections to the right-hand sides of their ends (the right-hand sides are
// started in sweep 6; the batches ascend, so every right-hand side takes its terms in ascending face_piece_index) and
// counts the connections with a surface tension term. Adds the count to *surface_tension_term_count.
void ApplyClassesAndTermsOfBatch(
    const BatchedBuild& build,
    const grid::CellBlockRange& range,
    const std::uint32_t* blob_of_connection,
    std::uint32_t* surface_tension_term_count
) {
  PressureArrays& arrays = *build.arrays;
  const std::uint32_t first_connection = arrays.connection_offsets.data()[range.first_block];
  const std::uint32_t end_connection = arrays.connection_offsets.data()[range.first_block + range.block_count];
  ApplyClassesOfConnections(arrays, first_connection, end_connection, blob_of_connection);
  ApplyClassesOfSqueeze(
      arrays,
      FindFirstEquationOfBlock(build, range.first_block),
      FindFirstEquationOfBlock(build, range.first_block + range.block_count)
  );
  ApplyTermsOfConnectionsToRightHandSides(arrays, first_connection, end_connection);
  for (std::uint32_t index = first_connection; index < end_connection; ++index) {
    if (ComputeHasSurfaceTensionTerm(*build.call, arrays.cell_equations.data(), arrays.connections.data()[index])) {
      ++*surface_tension_term_count;
    }
  }
}

// For this file only: step 16, the blobs, in batches: the labels, the numbers, the classes with the right-hand sides'
// terms, the filled volumes, the check of the right-hand sides and the rates (sweeps 7 to 10). The filled volumes and
// the rates are per-group totals, the block partials then one tree sum (step 20), so they do not depend on the cut.
// Returns the number of blobs, and adds the connections with a surface tension term to *surface_tension_term_count.
std::expected<std::uint32_t, PressureFailure> BuildBlobsInBatches(
    const BatchedBuild& build,
    const MaterialFaceEnds& material_ends,
    const SealedGasJoins& sealed_gas,
    std::uint32_t* surface_tension_term_count
) {
  PressureArrays& arrays = *build.arrays;
  if (const std::expected<void, PressureFailure> labelled = ApplyBlobLabels(build, material_ends, sealed_gas);
      !labelled.has_value()) {
    return std::unexpected(labelled.error());
  }
  const std::expected<std::uint32_t, PressureFailure> blob_count = ApplyBlobNumbersInBatches(build);
  if (!blob_count.has_value()) {
    return blob_count;
  }
  if (const std::expected<void, PressureFailure> classified = ApplySweep(
          build,
          [&](std::uint32_t, const grid::CellBlockRange& range) -> std::expected<void, PressureFailure> {
            ApplyClassesAndTermsOfBatch(build, range, sealed_gas.blob_of_connection, surface_tension_term_count);
            return {};
          }
      );
      !classified.has_value()) {
    return std::unexpected(classified.error());
  }
  ApplyClassesOfMaterialFaces(arrays, material_ends);
  if (const std::expected<void, PressureFailure> filled =
          ApplyBlobFilledVolumes(arrays, build.equation_count, *blob_count);
      !filled.has_value()) {
    return std::unexpected(filled.error());
  }
  if (const std::expected<void, PressureFailure> checked = ApplySweep(
          build,
          [&](std::uint32_t, const grid::CellBlockRange& range) -> std::expected<void, PressureFailure> {
            return CheckRightHandSidesOfSealedBlobs(
                arrays,
                FindFirstEquationOfBlock(build, range.first_block),
                FindFirstEquationOfBlock(build, range.first_block + range.block_count)
            );
          }
      );
      !checked.has_value()) {
    return std::unexpected(checked.error());
  }
  const bool is_mismatch_checked = build.inputs->sealed_blob_check == SealedBlobCheck::kWhenBuilt;
  if (const std::expected<void, PressureFailure> rated = ApplyBlobRateTotals(
          arrays,
          build.equation_count,
          *blob_count,
          is_mismatch_checked,
          build.inputs->max_volume_error_rate
      );
      !rated.has_value()) {
    return std::unexpected(rated.error());
  }
  return *blob_count;
}

// For this file only: the passes of the build in the batched layout, on the CPU, from the equations to the sealed check
// of the blobs: the passes of BuildOnCpu in the same order and with the same failures, each as one or more sweeps over
// the batches (the notes above). The geometry, the inputs and the lists of blocking-material faces, free solids and
// sealed gas blobs stay whole; the arrays are written range by range, and the connections stream through the loaded
// piece in the balance sweep. A sweep reads the cancel flag of the inputs before each load: a flag that is set gives
// kCancelled, and the equations are not valid.
std::expected<EquationCounts, PressureFailure>
BuildOnCpuInBatches(const EquationInputs& inputs, EquationCall& call, PressureBuffers& buffers) {
  PressureArrays& arrays = ToPressureArrays(buffers);
  PressureArrays* loaded = FindLoadedPressureArrays(buffers);
  SolveBatches* batches = FindMutableSolveBatches(buffers);
  if (loaded == nullptr || batches == nullptr) {
    return BuildFailure(PressureError::kInternalFault);
  }
  BatchedBuild build = {
      .inputs = &inputs,
      .call = &call,
      .arrays = &arrays,
      .loaded = loaded,
      .batches = batches,
      .block_count = call.cell_place_count / kCellPlacesInBlock,
  };
  const std::expected<std::uint32_t, PressureFailure> equation_count = ApplyEquationIndexes(build);
  if (!equation_count.has_value()) {
    return std::unexpected(equation_count.error());
  }
  build.equation_count = *equation_count;
  call.equation_count = *equation_count;
  if (const std::expected<void, PressureFailure> filled = ApplyEquationEntries(build); !filled.has_value()) {
    return std::unexpected(filled.error());
  }
  const bool has_sealed_gas = !inputs.sealed_gas_blobs.empty();
  std::uint32_t* blob_of_connection = has_sealed_gas ? arrays.blob_of_connection.data() : nullptr;
  const std::expected<std::uint32_t, PressureFailure> connection_count =
      ApplyConnectionIndexes(build, blob_of_connection);
  if (!connection_count.has_value()) {
    return std::unexpected(connection_count.error());
  }
  if (const std::expected<void, PressureFailure> listed = ApplyConnectionEntries(build); !listed.has_value()) {
    return std::unexpected(listed.error());
  }
  if (const std::expected<void, PressureFailure> balanced = ApplyBalances(build); !balanced.has_value()) {
    return std::unexpected(balanced.error());
  }
  if (const std::expected<void, PressureFailure> material_faces_applied = ApplyMaterialFacePass(inputs, call, arrays);
      !material_faces_applied.has_value()) {
    return std::unexpected(material_faces_applied.error());
  }
  if (const std::expected<void, PressureFailure> summed = ApplyBalanceSumsAndStartOfRightHandSides(build);
      !summed.has_value()) {
    return std::unexpected(summed.error());
  }
  if (const std::expected<void, PressureFailure> built_masses =
          ApplyFreeSolidPass(inputs.free_solids, arrays.guided_inverse_masses.data());
      !built_masses.has_value()) {
    return std::unexpected(built_masses.error());
  }
  if (const std::expected<void, PressureFailure> checked_pushes =
          ApplyPushPass(inputs.free_solid_pushes, inputs.free_solids.size(), *equation_count);
      !checked_pushes.has_value()) {
    return std::unexpected(checked_pushes.error());
  }
  const auto material_face_count = static_cast<std::uint32_t>(inputs.blocking_material_faces.size());
  const MaterialFaceEnds material_ends = {
      .low = material_face_count > 0 ? arrays.blocking_material_list_end_equations[0].data() : nullptr,
      .high = material_face_count > 0 ? arrays.blocking_material_list_end_equations[1].data() : nullptr,
      .count = material_face_count,
  };
  const auto sealed_gas_blob_count = static_cast<std::uint32_t>(inputs.sealed_gas_blobs.size());
  const SealedGasJoins sealed_gas_joins = {
      .blob_of_connection = has_sealed_gas ? blob_of_connection : nullptr,
      .hubs = arrays.equation_blob_destinations.data(),
      .blob_count = sealed_gas_blob_count,
  };
  std::uint32_t surface_tension_term_count = 0;
  const std::expected<std::uint32_t, PressureFailure> blob_count =
      BuildBlobsInBatches(build, material_ends, sealed_gas_joins, &surface_tension_term_count);
  if (!blob_count.has_value()) {
    return std::unexpected(blob_count.error());
  }
  if (has_sealed_gas) {
    const EquationArrays partial_record = {
        .connections = arrays.connections.data(),
        .connection_count = *connection_count,
        .blob_of_connection = blob_of_connection,
        .sealed_gas_blob_count = sealed_gas_blob_count,
    };
    if (const std::expected<void, PressureFailure> eliminated =
            ApplySealedGasBlobPass(inputs.sealed_gas_blobs, call.step_duration, partial_record, arrays);
        !eliminated.has_value()) {
      return std::unexpected(eliminated.error());
    }
  }
  return EquationCounts{
      .equation_count = *equation_count,
      .connection_count = *connection_count,
      .surface_tension_term_count = surface_tension_term_count,
      .blob_count = *blob_count,
  };
}

// For this file only: the CPU build of the layout of `buffers`: the pocket pressures into group_totals, then batch by
// batch when they are batched, else in one piece.
std::expected<EquationCounts, PressureFailure>
BuildOnCpuOfLayout(const EquationInputs& inputs, EquationCall& call, PressureBuffers& buffers) {
  if (const std::expected<void, PressureFailure> written =
          WritePocketPressuresOnCpu(inputs.air_pockets, ToPressureArrays(buffers), call);
      !written.has_value()) {
    return std::unexpected(written.error());
  }
  if (FindSolveBatches(buffers) != nullptr) {
    return BuildOnCpuInBatches(inputs, call, buffers);
  }
  return BuildOnCpu(inputs, call, ToPressureArrays(buffers));
}

#if defined(FLUIDITY_HAS_GPU)
// For this file only: what the stages of one GPU call share: the call's arrays as plain GPU pointers, the state (the
// status record and the failure), the counts found so far and the blob check of the rates.
struct GpuStages {
  EquationCall call{};
  EquationGpuWork work{};
  Buffer<EquationGpuState> state;
  PressureArrays* arrays = nullptr;
  std::uint32_t equation_count = 0;
  std::uint32_t connection_count = 0;
  std::uint32_t surface_tension_term_count = 0;  // Set after the connections are written.
  std::uint32_t blob_count = 0;
  const double* added_volume_rate = nullptr;  // GPU memory, one per cell place; only ApplyAddedVolumeRate sets it.
  double max_volume_error_rate = 0;
  MismatchCheck mismatch_check = MismatchCheck::kChecked;
};

// For this file only: the failure of a GPU call that did not end as kDone.
PressureFailure ToGpuFailure(RunOnCallStatus status) {
  // A launch asks for no memory, so no bytes are asked.
  return ToPressureFailure(ToBufferError(status), 0);
}

// For this file only: the failure of a buffer call, with `bytes` the bytes asked.
std::unexpected<PressureFailure> BuildBufferFailure(BufferError error, std::uint64_t bytes) {
  return std::unexpected(ToPressureFailure(error, bytes));
}

// For this file only: the result of a launch as a result of the stage.
std::expected<void, PressureFailure> CheckLaunch(RunOnCallStatus status) {
  if (status != RunOnCallStatus::kDone) {
    return std::unexpected(ToGpuFailure(status));
  }
  return {};
}

// For this file only: reads the state of the call from the GPU. The copy waits for the GPU, so it also reports an error
// of the work before it.
std::expected<EquationGpuState, PressureFailure> ReadGpuState(const Buffer<EquationGpuState>& state) {
  EquationGpuState on_cpu;
  const std::expected<void, BufferError> read = ReadBuffer<EquationGpuState>(state, std::span(&on_cpu, 1));
  if (!read.has_value()) {
    return BuildBufferFailure(read.error(), kEquationGpuStateBytes);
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

// For this file only: the failure the state holds after a stage whose items offer keys, or success when the status
// record holds none. The smallest key is the CPU half's first failure, since the key orders by pass, then place. The
// key kInternalFaultFailureKey is the fault; a key that no thread holds leaves the fault the state started with.
std::expected<void, PressureFailure> ReportFailureOfStage(GpuStages& stages, EquationFailureStage stage) {
  const std::expected<EquationGpuState, PressureFailure> found = ReadGpuState(stages.state);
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
  if (const std::expected<void, PressureFailure> started = CheckLaunch(WriteEquationFailureOnGpu(
          stage,
          stages.call,
          stages.work,
          stages.equation_count,
          stages.added_volume_rate,
          stages.max_volume_error_rate,
          stages.mismatch_check,
          failure_key,
          stages.state.data()
      ));
      !started.has_value()) {
    return started;
  }
  const std::expected<EquationGpuState, PressureFailure> written = ReadGpuState(stages.state);
  if (!written.has_value()) {
    return std::unexpected(written.error());
  }
  return std::unexpected(written->failure);
}

// For this file only: the end of a stage: the launch's own status, then the failure the items offered.
std::expected<void, PressureFailure>
FinishStage(GpuStages& stages, EquationFailureStage stage, RunOnCallStatus launched) {
  if (const std::expected<void, PressureFailure> checked = CheckLaunch(launched); !checked.has_value()) {
    return checked;
  }
  return ReportFailureOfStage(stages, stage);
}

// For this file only: the exclusive prefix sum of the first `count` entries of `values` in place, and the total, which
// the sum leaves in the entry after them.
std::expected<std::uint32_t, PressureFailure>
ApplyPrefixSumOnGpu(Buffer<std::uint32_t>& values, std::size_t count, OrderBuffers& order_buffers) {
  if (const std::expected<void, BufferError> summed = ComputeExclusivePrefixSum(values, count, values, order_buffers);
      !summed.has_value()) {
    return BuildBufferFailure(summed.error(), 0);
  }
  return ReadGpuValue(values, count);
}

// For this file only: the arrays of the call as the launches read them.
EquationGpuWork BuildGpuWork(PressureArrays& arrays) {
  return {
      .cell_equations = arrays.cell_equations.data(),
      .connections = arrays.connections.data(),
      .equation_of_cell = arrays.equation_of_cell.data(),
      .first_equation_of_block = arrays.first_equation_of_block.data(),
      .block_sums = arrays.first_partial_of_group.data(),
      .connection_flags = arrays.connection_flags.data(),
      .labels = arrays.blob_labels.data(),
      .run_index = arrays.connection_offsets.data(),
      .blob_destinations = arrays.equation_blob_destinations.data(),
      .blob_order = arrays.equation_blob_order.data(),
      .first_of_group = arrays.first_partial_of_group.data(),
      .join_pairs = arrays.connection_pairs.data(),
      .join_count = 0,
      .blobs = arrays.blobs.data(),
      .values = arrays.solve_vectors[0].data(),
      .run_partials = arrays.block_partials.data(),
      .totals = arrays.group_totals.data(),
      .blob_of_cell = nullptr,
  };
}

// For this file only: the stages of a call on the GPU: the state (reset) and the arrays of `arrays`.
std::expected<GpuStages, PressureFailure> BuildGpuStages(const EquationCall& call, PressureArrays& arrays) {
  auto built = BuildBuffer<EquationGpuState>(RunOn::kGpu, 1);
  if (!built.has_value()) {
    return BuildBufferFailure(built.error(), kEquationGpuStateBytes);
  }
  GpuStages stages = {
      .call = call,
      .work = BuildGpuWork(arrays),
      .state = std::move(*built),
      .arrays = &arrays,
  };
  // The record of the build so far: what the launches that gather the faces of a cell or the connections of a blob
  // read.
  stages.work.record.tables = call.tables;
  stages.work.record.cell_equations = arrays.cell_equations.data();
  stages.work.record.connections = arrays.connections.data();
  stages.work.record.equation_of_cell = arrays.equation_of_cell.data();
  if (const std::expected<void, PressureFailure> reset = CheckLaunch(ResetEquationStateOnGpu(stages.state.data()));
      !reset.has_value()) {
    return std::unexpected(reset.error());
  }
  return stages;
}

// For this file only: writes `values` to the first entries of `buffer` on the GPU; nothing for an empty list.
template <BufferValue Value>
std::expected<void, PressureFailure>
WriteListToGpu(std::type_identity_t<std::span<const Value>> values, Buffer<Value>& buffer) {
  if (values.empty()) {
    return {};
  }
  if (const std::expected<void, BufferError> written = WriteBuffer<Value>(values, buffer); !written.has_value()) {
    return BuildBufferFailure(written.error(), values.size_bytes());
  }
  return {};
}

// For this file only: how many values a window holds, for the lists that a GPU build writes in pieces from a small
// array on the stack, so that the build allocates nothing.
inline constexpr std::size_t kWindowValueCount = 256;

// For this file only: writes `count` zeros to the first entries of `buffer` on the GPU, in windows of
// kWindowValueCount values; nothing for a count of 0.
template <BufferValue Value>
std::expected<void, PressureFailure> WriteZerosToGpu(std::size_t count, Buffer<Value>& buffer) {
  const std::array<Value, kWindowValueCount> zeros{};
  for (std::size_t first = 0; first < count; first += kWindowValueCount) {
    const std::size_t window_count = std::min(kWindowValueCount, count - first);
    if (const std::expected<void, BufferError> written =
            WriteBuffer<Value>(std::span<const Value>(zeros.data(), window_count), buffer, first);
        !written.has_value()) {
      return BuildBufferFailure(written.error(), window_count * sizeof(Value));
    }
  }
  return {};
}

// For this file only: copies the lists of blocking-material faces and of sealed gas blobs (CPU memory) to the buffers'
// own arrays on the GPU and points the call and the work at them: the call reads the faces, the work's record holds the
// faces' arrays and the blobs, the writable views of the arrays that the material pass fills, the hubs and the blob
// of each connection. Does nothing for a list that is empty.
std::expected<void, PressureFailure>
ApplyCouplingInputsOnGpu(const EquationInputs& inputs, GpuStages& stages, PressureArrays& arrays) {
  EquationGpuWork& work = stages.work;
  const auto face_count = static_cast<std::uint32_t>(inputs.blocking_material_faces.size());
  if (face_count > 0) {
    if (const std::expected<void, BufferError> written = WriteBuffer<BlockingMaterialFace>(
            std::span<const BlockingMaterialFace>(inputs.blocking_material_faces),
            arrays.blocking_material_faces
        );
        !written.has_value()) {
      return BuildBufferFailure(written.error(), inputs.blocking_material_faces.size_bytes());
    }
    stages.call.blocking_material_faces = arrays.blocking_material_faces.data();
    work.material_face_outputs = {
        .coefficients = arrays.blocking_material_face_coefficients.data(),
        .end_low = arrays.blocking_material_list_end_equations[0].data(),
        .end_high = arrays.blocking_material_list_end_equations[1].data(),
        .flow_low = arrays.blocking_material_list_end_flows[0].data(),
        .flow_high = arrays.blocking_material_list_end_flows[1].data(),
    };
    work.record.material_faces = arrays.blocking_material_faces.data();
    work.record.material_face_coefficients = work.material_face_outputs.coefficients;
    work.record.material_face_end_low = work.material_face_outputs.end_low;
    work.record.material_face_end_high = work.material_face_outputs.end_high;
    work.record.material_face_count = face_count;
  }
  const auto blob_count = static_cast<std::uint32_t>(inputs.sealed_gas_blobs.size());
  if (blob_count > 0) {
    if (const std::expected<void, BufferError> written = WriteBuffer<SealedGasBlob>(
            std::span<const SealedGasBlob>(inputs.sealed_gas_blobs),
            arrays.sealed_gas_blobs
        );
        !written.has_value()) {
      return BuildBufferFailure(written.error(), inputs.sealed_gas_blobs.size_bytes());
    }
    work.record.sealed_gas_blobs = arrays.sealed_gas_blobs.data();
    work.record.sealed_gas_blob_count = blob_count;
    work.record.blob_of_connection = arrays.blob_of_connection.data();
    work.blob_of_connection = arrays.blob_of_connection.data();
    work.sealed_gas_hubs = arrays.equation_blob_destinations.data();
    work.sealed_gas_divisors = arrays.sealed_gas_divisors.data();
    work.sealed_gas_right_sides = arrays.sealed_gas_right_sides.data();
  }
  if (blob_count > 0 || stages.call.sealed_gas_blob_of_cell != nullptr) {
    return FinishStage(
        stages,
        EquationFailureStage::kSealedGasBlobList,
        CheckSealedGasBlobListOnGpu(stages.call, work, blob_count, stages.state.data())
    );
  }
  return {};
}

// For this file only: lists the connections by sealed gas blob (BuildGroupsByDestination of the blob of each
// connection, a group past the last blob for the connections that lead to none): the connection indexes grouped by
// blob, each blob's in ascending index, in crossed_piece_order, and the first position of each blob in
// connection_flags. Both arrays are free from the end of the connection pass until the ladder is built, so the solve
// lists again after its ladder. `work.record` must hold the connections, their count and the blob of each connection;
// it gets the two lists. A scratch of the destinations lives in crossed_piece_destinations.
std::expected<void, PressureFailure> BuildBlobConnectionListsOnGpu(
    EquationGpuWork& work,
    std::uint32_t connection_count,
    std::uint32_t blob_count,
    PressureArrays& arrays,
    OrderBuffers& order_buffers
) {
  if (blob_count == 0) {
    return {};
  }
  const std::size_t list_start_count = std::size_t{blob_count} + 2;
  const bool is_room_enough = arrays.crossed_piece_destinations.size() >= connection_count
      && arrays.crossed_piece_order.size() >= connection_count && arrays.connection_flags.size() >= list_start_count;
  if (!is_room_enough) {
    // The three arrays are sized by the estimate; the bytes asked are those of the largest of the three.
    const std::uint64_t items_needed = connection_count > list_start_count ? connection_count : list_start_count;
    return std::unexpected(
        PressureFailure{
            .error = PressureError::kOutOfMemory,
            .magnitude = static_cast<double>(items_needed * sizeof(std::uint32_t)),
        }
    );
  }
  work.record.connection_count = connection_count;
  if (connection_count > 0) {
    if (const std::expected<void, PressureFailure> keyed = CheckLaunch(WriteBlobConnectionDestinationsOnGpu(
            work,
            connection_count,
            blob_count,
            arrays.crossed_piece_destinations.data()
        ));
        !keyed.has_value()) {
      return keyed;
    }
    if (const std::expected<void, BufferError> grouped = BuildGroupsByDestination(
            arrays.crossed_piece_destinations,
            connection_count,
            std::size_t{blob_count} + 1,
            arrays.connection_flags,
            arrays.crossed_piece_order,
            order_buffers
        );
        !grouped.has_value()) {
      return BuildBufferFailure(grouped.error(), 0);
    }
  } else {
    if (const std::expected<void, PressureFailure> cleared =
            WriteZerosToGpu(std::size_t{blob_count} + 2, arrays.connection_flags);
        !cleared.has_value()) {
      return cleared;
    }
  }
  work.record.blob_connection_order = arrays.crossed_piece_order.data();
  work.record.blob_connection_starts = arrays.connection_flags.data();
  return {};
}

// For this file only: pass kPassEquations and kPassConnections, then the balances and the check of the sums, on the
// GPU. The equation index of a cell place is the exclusive prefix sum of the equation counts of the cell blocks plus
// the cells of its block before it; the connections are placed by the prefix sum of the counts of their flags the same
// way.
std::expected<void, PressureFailure> BuildEquationPassesOnGpu(GpuStages& stages, OrderBuffers& order_buffers) {
  PressureArrays& arrays = *stages.arrays;
  const std::uint32_t block_count =
      stages.call.cell_place_count / static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
  if (const std::expected<void, PressureFailure> counted =
          CheckLaunch(ComputeEquationBlockCountsOnGpu(stages.call, stages.work, block_count));
      !counted.has_value()) {
    return counted;
  }
  const std::expected<std::uint32_t, PressureFailure> equation_count =
      ApplyPrefixSumOnGpu(arrays.first_partial_of_group, block_count, order_buffers);
  if (!equation_count.has_value()) {
    return std::unexpected(equation_count.error());
  }
  stages.equation_count = *equation_count;
  stages.call.equation_count = *equation_count;
  if (const std::expected<void, PressureFailure> numbered = FinishStage(
          stages,
          EquationFailureStage::kBuildPasses,
          ApplyEquationPassOnGpu(stages.call, stages.work, stages.state.data())
      );
      !numbered.has_value()) {
    return numbered;
  }
  if (const std::expected<void, PressureFailure> chosen = FinishStage(
          stages,
          EquationFailureStage::kBuildPasses,
          ApplyConnectionChoiceOnGpu(stages.call, stages.work, stages.state.data())
      );
      !chosen.has_value()) {
    return chosen;
  }
  if (const std::expected<void, PressureFailure> counted =
          CheckLaunch(ComputeConnectionBlockCountsOnGpu(stages.work, block_count));
      !counted.has_value()) {
    return counted;
  }
  const std::expected<std::uint32_t, PressureFailure> connection_count =
      ApplyPrefixSumOnGpu(arrays.first_partial_of_group, block_count, order_buffers);
  if (!connection_count.has_value()) {
    return std::unexpected(connection_count.error());
  }
  stages.connection_count = *connection_count;
  stages.work.record.connection_count = *connection_count;
  if (const std::expected<void, PressureFailure> written = FinishStage(
          stages,
          EquationFailureStage::kBuildPasses,
          ApplyConnectionEntriesOnGpu(stages.call, stages.work, stages.state.data())
      );
      !written.has_value()) {
    return written;
  }
  // The connections of each sealed gas blob, listed by blob: its hub in the label passes and its sums read them.
  if (const std::expected<void, PressureFailure> listed = BuildBlobConnectionListsOnGpu(
          stages.work,
          stages.connection_count,
          stages.work.record.sealed_gas_blob_count,
          arrays,
          order_buffers
      );
      !listed.has_value()) {
    return listed;
  }
  // The connections with a surface tension term: one count for each chunk of 240 connections in work.block_sums (the
  // prefix sums of the connection counts are not read after the entries are written), then one sum.
  if (const std::expected<void, PressureFailure> counted = CheckLaunch(
          ComputeSurfaceTensionTermCountsOnGpu(stages.call, stages.work, stages.connection_count, block_count)
      );
      !counted.has_value()) {
    return counted;
  }
  const std::expected<std::uint32_t, PressureFailure> term_count =
      ApplyPrefixSumOnGpu(arrays.first_partial_of_group, block_count, order_buffers);
  if (!term_count.has_value()) {
    return std::unexpected(term_count.error());
  }
  stages.surface_tension_term_count = *term_count;
  if (const std::expected<void, PressureFailure> balanced = FinishStage(
          stages,
          EquationFailureStage::kBuildPasses,
          ApplyBalancesOnGpu(stages.call, stages.work, stages.connection_count, stages.state.data())
      );
      !balanced.has_value()) {
    return balanced;
  }
  // The blocking-material faces: each face's coefficients and flow, then each cell adds the faces at it, after its
  // pieces (the CPU's order).
  if (stages.work.record.material_face_count > 0) {
    if (const std::expected<void, PressureFailure> faced = FinishStage(
            stages,
            EquationFailureStage::kBuildPasses,
            ApplyMaterialFacesOnGpu(
                stages.call,
                stages.work,
                stages.work.record.material_face_count,
                stages.state.data()
            )
        );
        !faced.has_value()) {
      return faced;
    }
    if (const std::expected<void, PressureFailure> added =
            CheckLaunch(ApplyMaterialFaceBalancesOnGpu(stages.work, stages.equation_count));
        !added.has_value()) {
      return added;
    }
  }
  return FinishStage(
      stages,
      EquationFailureStage::kBuildPasses,
      ApplyBalanceSumsOnGpu(stages.call, stages.work, stages.state.data())
  );
}

// For this file only: how many free solids a window of inverse masses holds (288 bytes each).
inline constexpr std::size_t kInverseMassWindowCount = 8;

// For this file only: pass kPassFreeSolids and kPassPushes for a GPU call. The free solids and their pushes are CPU
// memory and a few values, so the two passes run on the CPU, in the CPU half's code, and G of each free solid is then
// copied to the GPU, kInverseMassWindowCount solids at a time from a window on the stack, so nothing is allocated. A
// failing solid stops the pass after the windows before it were written, which the failure of a pass allows.
std::expected<void, PressureFailure>
ApplyFreeSolidPassesOnGpu(const EquationInputs& inputs, std::uint32_t equation_count, PressureArrays& arrays) {
  const std::size_t solid_count = inputs.free_solids.size();
  std::array<GuidedInverseMass, kInverseMassWindowCount> window{};
  for (std::size_t first = 0; first < solid_count; first += kInverseMassWindowCount) {
    const std::size_t window_count = std::min(kInverseMassWindowCount, solid_count - first);
    for (std::size_t index = 0; index < window_count; ++index) {
      const std::size_t solid = first + index;
      const PressureError error = ComputeGuidedInverseMass(inputs.free_solids[solid], window[index]);
      if (error != PressureError::kNone) {
        return std::unexpected(ToFreeSolidItemFailure(error, static_cast<std::uint32_t>(solid)));
      }
    }
    if (const std::expected<void, BufferError> written = WriteBuffer<GuidedInverseMass>(
            std::span<const GuidedInverseMass>(window.data(), window_count),
            arrays.guided_inverse_masses,
            first
        );
        !written.has_value()) {
      return BuildBufferFailure(written.error(), window_count * sizeof(GuidedInverseMass));
    }
  }
  return ApplyPushPass(inputs.free_solid_pushes, inputs.free_solids.size(), equation_count);
}

// For this file only: fills the buffers' free solid arrays for this build, once, on the GPU: the pushes, the lists the
// solve gathers them by (BuildFreeSolidLists) and the record of where they end. The block of each push's equation
// comes from the first equation of each cell block, the one array read back, and only when there is a push. A build
// without free solids leaves the record empty. The motion before pressure, when the input gives it (6 numbers for each
// solid), is copied once beside the pushes, so that no form copies it. The pushes are checked and fit the buffers
// (ApplyFreeSolidPassesOnGpu, CheckFreeSolidsFitTheBuffers).
std::expected<void, PressureFailure>
ApplyFreeSolidArraysOnGpu(const EquationInputs& inputs, std::uint32_t equation_count, PressureArrays& arrays) {
  arrays.free_solids = FreeSolidArrays{};
  const auto solid_count = static_cast<std::uint32_t>(inputs.free_solids.size());
  if (solid_count == 0) {
    return {};
  }
  const std::span<const FreeSolidPush> pushes = inputs.free_solid_pushes;
  std::vector<std::uint32_t> first_equation_of_block;
  if (!pushes.empty()) {
    first_equation_of_block.assign(arrays.equation_arrays.cell_block_count, 0);
    if (const std::expected<void, BufferError> read = ReadBuffer<std::uint32_t>(
            arrays.first_equation_of_block,
            0,
            std::span<std::uint32_t>(first_equation_of_block)
        );
        !read.has_value()) {
      return BuildBufferFailure(read.error(), first_equation_of_block.size() * sizeof(std::uint32_t));
    }
  }
  const FreeSolidLists lists = BuildFreeSolidLists(pushes, solid_count, equation_count, first_equation_of_block);
  for (const std::expected<void, PressureFailure>& written : {
           WriteListToGpu(pushes, arrays.free_solid_pushes),
           WriteListToGpu(lists.push_starts, arrays.free_solid_push_starts),
           WriteListToGpu(lists.push_order, arrays.free_solid_push_order),
           WriteListToGpu(lists.group_first_push, arrays.free_solid_group_first_push),
           WriteListToGpu(lists.solid_first_group, arrays.free_solid_first_group),
       }) {
    if (!written.has_value()) {
      return written;
    }
  }
  const std::span<const double> motion_before_pressure = inputs.free_solid_motion_before_pressure;
  if (!motion_before_pressure.empty()) {
    if (const std::expected<void, BufferError> copied =
            WriteBuffer<double>(motion_before_pressure, arrays.free_solid_motion_before_pressure);
        !copied.has_value()) {
      return BuildBufferFailure(copied.error(), motion_before_pressure.size() * sizeof(double));
    }
  }
  arrays.free_solids = {
      .pushes = arrays.free_solid_pushes.data(),
      .push_starts = arrays.free_solid_push_starts.data(),
      .push_order = arrays.free_solid_push_order.data(),
      .group_first_push = arrays.free_solid_group_first_push.data(),
      .solid_first_group = arrays.free_solid_first_group.data(),
      .group_partials = arrays.free_solid_group_partials.data(),
      .velocity_changes = arrays.free_solid_velocity_changes.data(),
      .motion_before_pressure =
          motion_before_pressure.empty() ? nullptr : arrays.free_solid_motion_before_pressure.data(),
      .push_count = static_cast<std::uint32_t>(pushes.size()),
      .group_count = static_cast<std::uint32_t>(lists.group_first_push.size() - 1),
  };
  return {};
}

// For this file only: the totals of the blobs of `stages.work.values` in work.totals, as ApplyGroupTotalsOfBlobs sums
// them (design step 20): the equations listed by blob (BuildGroupsByDestination: ascending blob, each in ascending
// equation), one partial for each run of one blob in one cell block, a tree over each blob's partials.
std::expected<void, PressureFailure> ApplyGroupTotalsOnGpu(const GpuStages& stages, OrderBuffers& order_buffers) {
  PressureArrays& arrays = *stages.arrays;
  if (stages.equation_count == 0 || stages.blob_count == 0) {
    return {};
  }
  if (const std::expected<void, PressureFailure> keyed =
          CheckLaunch(WriteBlobDestinationsOnGpu(stages.work, stages.equation_count));
      !keyed.has_value()) {
    return keyed;
  }
  if (const std::expected<void, BufferError> grouped = BuildGroupsByDestination(
          arrays.equation_blob_destinations,
          stages.equation_count,
          stages.blob_count,
          arrays.first_partial_of_group,
          arrays.equation_blob_order,
          order_buffers
      );
      !grouped.has_value()) {
    return BuildBufferFailure(grouped.error(), 0);
  }
  if (const std::expected<void, PressureFailure> marked =
          CheckLaunch(MarkBlobRunsOnGpu(stages.work, stages.equation_count));
      !marked.has_value()) {
    return marked;
  }
  if (const std::expected<std::uint32_t, PressureFailure> run_count =
          ApplyPrefixSumOnGpu(arrays.connection_offsets, stages.equation_count, order_buffers);
      !run_count.has_value()) {
    return std::unexpected(run_count.error());
  }
  return CheckLaunch(ApplyBlobTotalsOnGpu(stages.work, stages.equation_count, stages.blob_count));
}

// For this file only: the right-hand side of each equation, the total of each blob and its rate and sealed check, on
// the GPU: ApplyBlobRates. A right-hand side that is not finite in a kSealed blob fails first (pass
// kPassBlobRightHandSides), then the blobs' totals (pass kPassBlobs).
std::expected<void, PressureFailure> ApplyBlobRatesOnGpuStages(GpuStages& stages, OrderBuffers& order_buffers) {
  if (const std::expected<void, PressureFailure> summed = FinishStage(
          stages,
          EquationFailureStage::kBlobCells,
          ApplyRightHandSidesOnGpu(
              stages.call,
              stages.work,
              stages.equation_count,
              stages.connection_count,
              stages.state.data()
          )
      );
      !summed.has_value()) {
    return summed;
  }
  if (const std::expected<void, PressureFailure> totalled = ApplyGroupTotalsOnGpu(stages, order_buffers);
      !totalled.has_value()) {
    return totalled;
  }
  return FinishStage(
      stages,
      EquationFailureStage::kBlobs,
      ApplyBlobRatesOnGpu(
          stages.work,
          stages.blob_count,
          stages.max_volume_error_rate,
          stages.mismatch_check,
          stages.state.data()
      )
  );
}

// For this file only: writes the joins of the free solids, one pair of equations for each two consecutive pushes of one
// solid, to the first entries of connection_pairs on the GPU, from a window on the stack, and returns their number.
// Fails: kBadInput (magnitude the count) when there are more joins than connection_pairs holds.
std::expected<std::uint32_t, PressureFailure>
WriteJoinsOfPushesToGpu(std::span<const FreeSolidPush> pushes, PressureArrays& arrays) {
  std::size_t join_count = 0;
  for (std::size_t push = 1; push < pushes.size(); ++push) {
    if (pushes[push].solid_index == pushes[push - 1].solid_index) {
      ++join_count;
    }
  }
  if (join_count > arrays.connection_pairs.size()) {
    return BuildFailure(PressureError::kBadInput, static_cast<double>(join_count));
  }
  std::array<std::uint64_t, kWindowValueCount> window{};
  std::size_t window_count = 0;
  std::size_t written_count = 0;
  for (std::size_t push = 1; push <= pushes.size(); ++push) {
    const bool is_join = push < pushes.size() && pushes[push].solid_index == pushes[push - 1].solid_index;
    if (is_join) {
      window[window_count] = ToJoinPair(pushes[push - 1].equation_index, pushes[push].equation_index);
      ++window_count;
    }
    const bool is_window_to_write = window_count == kWindowValueCount || (push == pushes.size() && window_count > 0);
    if (!is_window_to_write) {
      continue;
    }
    if (const std::expected<void, BufferError> written = WriteBuffer<std::uint64_t>(
            std::span<const std::uint64_t>(window.data(), window_count),
            arrays.connection_pairs,
            written_count
        );
        !written.has_value()) {
      return BuildBufferFailure(written.error(), window_count * sizeof(std::uint64_t));
    }
    written_count += window_count;
    window_count = 0;
  }
  return static_cast<std::uint32_t>(join_count);
}

// For this file only: step 16 on the GPU. The label passes (connections, the joins of the free solids, pointer jumps)
// until a pass lowers nothing, the numbering of the blobs from the prefix sum of the roots, the classes, the filled
// volumes, the rates and the sealed check. Returns the number of blobs.
std::expected<std::uint32_t, PressureFailure>
BuildBlobsOnGpu(GpuStages& stages, std::span<const FreeSolidPush> pushes, OrderBuffers& order_buffers) {
  PressureArrays& arrays = *stages.arrays;
  const std::uint32_t equation_count = stages.equation_count;
  const std::expected<std::uint32_t, PressureFailure> join_count = WriteJoinsOfPushesToGpu(pushes, arrays);
  if (!join_count.has_value()) {
    return std::unexpected(join_count.error());
  }
  stages.work.join_count = *join_count;
  if (equation_count == 0) {
    return 0U;
  }
  if (const std::expected<void, PressureFailure> hubbed =
          CheckLaunch(WriteSealedGasHubsOnGpu(stages.work, stages.work.record.sealed_gas_blob_count));
      !hubbed.has_value()) {
    return std::unexpected(hubbed.error());
  }
  if (const std::expected<void, PressureFailure> started =
          CheckLaunch(ApplyStartLabelsOnGpu(stages.work, equation_count));
      !started.has_value()) {
    return std::unexpected(started.error());
  }
  const std::uint64_t pass_limit = std::uint64_t{equation_count} + 2;
  bool is_settled = false;
  for (std::uint64_t pass = 0; pass < pass_limit && !is_settled; ++pass) {
    if (const std::expected<void, PressureFailure> passed = CheckLaunch(
            ApplyBlobLabelPassOnGpu(stages.work, equation_count, stages.connection_count, stages.state.data())
        );
        !passed.has_value()) {
      return std::unexpected(passed.error());
    }
    const std::expected<EquationGpuState, PressureFailure> found = ReadGpuState(stages.state);
    if (!found.has_value()) {
      return std::unexpected(found.error());
    }
    is_settled = found->is_label_lowered == 0;
  }
  if (!is_settled) {
    return BuildFailure(PressureError::kInternalFault, static_cast<double>(pass_limit));
  }
  if (const std::expected<void, PressureFailure> flagged =
          CheckLaunch(WriteRootFlagsOnGpu(stages.work, equation_count));
      !flagged.has_value()) {
    return std::unexpected(flagged.error());
  }
  const std::expected<std::uint32_t, PressureFailure> blob_count =
      ApplyPrefixSumOnGpu(arrays.connection_offsets, equation_count, order_buffers);
  if (!blob_count.has_value()) {
    return blob_count;
  }
  stages.blob_count = *blob_count;
  if (const std::expected<void, PressureFailure> numbered = FinishStage(
          stages,
          EquationFailureStage::kBuildPasses,
          ApplyBlobNumbersOnGpu(stages.work, equation_count, stages.state.data())
      );
      !numbered.has_value()) {
    return std::unexpected(numbered.error());
  }
  if (const std::expected<void, PressureFailure> classed =
          CheckLaunch(ApplyBlobClassesOnGpu(stages.work, equation_count, stages.connection_count, stages.blob_count));
      !classed.has_value()) {
    return std::unexpected(classed.error());
  }
  if (const std::expected<void, PressureFailure> valued =
          CheckLaunch(WriteFilledVolumeValuesOnGpu(stages.work, equation_count));
      !valued.has_value()) {
    return std::unexpected(valued.error());
  }
  if (const std::expected<void, PressureFailure> totalled = ApplyGroupTotalsOnGpu(stages, order_buffers);
      !totalled.has_value()) {
    return std::unexpected(totalled.error());
  }
  if (const std::expected<void, PressureFailure> filled =
          CheckLaunch(WriteBlobFilledVolumesOnGpu(stages.work, stages.blob_count));
      !filled.has_value()) {
    return std::unexpected(filled.error());
  }
  if (const std::expected<void, PressureFailure> rated = ApplyBlobRatesOnGpuStages(stages, order_buffers);
      !rated.has_value()) {
    return std::unexpected(rated.error());
  }
  return stages.blob_count;
}

// For this file only: copies the pressures of the air pockets, the one CPU memory a GPU call reads that is not a free
// solid or a push, to group_totals (which the blobs' sums use only after the connection pass is done), and points
// `call` at them. The pressures go through a window of kWindowValueCount values on the stack, so nothing is allocated.
std::expected<void, PressureFailure>
WriteCpuInputsToGpu(const AirPockets* air_pockets, PressureArrays& arrays, EquationCall& call) {
  if (air_pockets == nullptr || air_pockets->pockets.empty()) {
    return {};
  }
  const std::size_t pocket_count = air_pockets->pockets.size();
  if (pocket_count > arrays.group_totals.size()) {
    return BuildFailure(PressureError::kBadInput, static_cast<double>(pocket_count));
  }
  std::array<double, kWindowValueCount> window{};
  for (std::size_t first = 0; first < pocket_count; first += kWindowValueCount) {
    const std::size_t window_count = std::min(kWindowValueCount, pocket_count - first);
    for (std::size_t index = 0; index < window_count; ++index) {
      window[index] = air_pockets->pockets[first + index].pressure_above_atmosphere;
    }
    if (const std::expected<void, BufferError> written =
            WriteBuffer<double>(std::span<const double>(window.data(), window_count), arrays.group_totals, first);
        !written.has_value()) {
      return BuildBufferFailure(written.error(), window_count * sizeof(double));
    }
  }
  call.pocket_pressure_above_atmosphere = arrays.group_totals.data();
  return {};
}

// For this file only: whether the first entry of `boundaries` lies in the buffer's own list. A list is either the
// buffer's own, or another GPU array that does not overlap it.
bool ComputeIsListInBuffer(std::span<const MaterialBoundary> boundaries, const Buffer<MaterialBoundary>& list) {
  const std::less<> is_before;
  const void* first = boundaries.data();
  const void* buffer_first = list.data();
  const void* buffer_end = list.data() + list.size();
  return !is_before(first, buffer_first) && is_before(first, buffer_end);
}

// For this file only: the list of material boundaries of a GPU call, which is GPU memory: its order and range are
// checked on the GPU (the CPU's walk, one thread for each entry: kBadInput at the first entry that fails), then, unless
// the list is the buffers' own, it is copied on the GPU to the buffers' material_boundaries, and the call reads that
// copy. Nothing goes through the CPU.
std::expected<void, PressureFailure>
ApplyMaterialBoundariesOnGpu(GpuStages& stages, std::span<const MaterialBoundary> boundaries, PressureArrays& arrays) {
  if (const std::expected<void, PressureFailure> checked = FinishStage(
          stages,
          EquationFailureStage::kMaterialBoundaries,
          CheckMaterialBoundariesOnGpu(stages.call, stages.state.data())
      );
      !checked.has_value()) {
    return checked;
  }
  if (boundaries.empty() || ComputeIsListInBuffer(boundaries, arrays.material_boundaries)) {
    return {};
  }
  if (boundaries.size() > arrays.material_boundaries.size()) {
    return BuildFailure(PressureError::kBadInput, static_cast<double>(boundaries.size()));
  }
  if (const std::expected<void, PressureFailure> copied = CheckLaunch(CopyMaterialBoundariesOnGpu(
          boundaries.data(),
          arrays.material_boundaries.data(),
          static_cast<std::uint32_t>(boundaries.size())
      ));
      !copied.has_value()) {
    return copied;
  }
  stages.call.material_boundaries = arrays.material_boundaries.data();
  return {};
}

// For this file only: the whole build on the GPU, from the equations to the sealed check of the blobs.
std::expected<EquationCounts, PressureFailure>
BuildOnGpu(const EquationInputs& inputs, PressureArrays& arrays, EquationCall& call) {
  if (const std::expected<void, PressureFailure> written = WriteCpuInputsToGpu(inputs.air_pockets, arrays, call);
      !written.has_value()) {
    return std::unexpected(written.error());
  }
  if (!arrays.order_buffers.has_value()) {
    return BuildFailure(PressureError::kInternalFault);
  }
  OrderBuffers& order_buffers = *arrays.order_buffers;
  std::expected<GpuStages, PressureFailure> stages = BuildGpuStages(call, arrays);
  if (!stages.has_value()) {
    return std::unexpected(stages.error());
  }
  stages->max_volume_error_rate = inputs.max_volume_error_rate;
  stages->mismatch_check =
      inputs.sealed_blob_check == SealedBlobCheck::kWhenBuilt ? MismatchCheck::kChecked : MismatchCheck::kNotChecked;
  if (const std::expected<void, PressureFailure> listed =
          ApplyMaterialBoundariesOnGpu(*stages, inputs.material_boundaries, arrays);
      !listed.has_value()) {
    return std::unexpected(listed.error());
  }
  if (const std::expected<void, PressureFailure> coupled = ApplyCouplingInputsOnGpu(inputs, *stages, arrays);
      !coupled.has_value()) {
    return std::unexpected(coupled.error());
  }
  if (const std::expected<void, PressureFailure> passed = BuildEquationPassesOnGpu(*stages, order_buffers);
      !passed.has_value()) {
    return std::unexpected(passed.error());
  }
  if (const std::expected<void, PressureFailure> solids =
          ApplyFreeSolidPassesOnGpu(inputs, stages->equation_count, arrays);
      !solids.has_value()) {
    return std::unexpected(solids.error());
  }
  if (const std::expected<void, PressureFailure> filled =
          ApplyFreeSolidArraysOnGpu(inputs, stages->equation_count, arrays);
      !filled.has_value()) {
    return std::unexpected(filled.error());
  }
  const std::expected<std::uint32_t, PressureFailure> blob_count =
      BuildBlobsOnGpu(*stages, inputs.free_solid_pushes, order_buffers);
  if (!blob_count.has_value()) {
    return std::unexpected(blob_count.error());
  }
  // The divisor and the right side of each sealed gas blob, from the connections that lead to it.
  if (const std::expected<void, PressureFailure> eliminated = FinishStage(
          *stages,
          EquationFailureStage::kSealedGasBlobs,
          ApplySealedGasBlobsOnGpu(
              stages->call,
              stages->work,
              stages->work.record.sealed_gas_blob_count,
              stages->state.data()
          )
      );
      !eliminated.has_value()) {
    return std::unexpected(eliminated.error());
  }
  return EquationCounts{
      .equation_count = stages->equation_count,
      .connection_count = stages->connection_count,
      .surface_tension_term_count = stages->surface_tension_term_count,
      .blob_count = *blob_count,
  };
}

// For this file only: ApplyAddedVolumeRate on the GPU: the check of the rates, the rates copied to the equations, then
// the rates of the blobs and their check, as the CPU half does them.
std::expected<void, PressureFailure> ApplyAddedVolumeRateOnGpu(
    const grid::CellValues<double>& added_volume_rate,
    const PressureEquations& equations,
    PressureArrays& arrays
) {
  const EquationArrays& record = arrays.equation_arrays;
  if (!arrays.order_buffers.has_value()) {
    return BuildFailure(PressureError::kInternalFault);
  }
  EquationCall call;
  call.tables = record.tables;
  call.cell_place_count = record.cell_block_count * static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
  call.equation_count = record.equation_count;
  std::expected<GpuStages, PressureFailure> stages = BuildGpuStages(call, arrays);
  if (!stages.has_value()) {
    return std::unexpected(stages.error());
  }
  stages->equation_count = record.equation_count;
  stages->connection_count = record.connection_count;
  stages->blob_count = static_cast<std::uint32_t>(equations.blobs.size());
  stages->added_volume_rate = added_volume_rate.data();
  stages->max_volume_error_rate = equations.max_volume_error_rate;
  stages->mismatch_check = equations.sealed_blob_check == SealedBlobCheck::kWhenRatesApplied
      ? MismatchCheck::kChecked
      : MismatchCheck::kNotChecked;
  if (const std::expected<void, PressureFailure> checked = FinishStage(
          *stages,
          EquationFailureStage::kAddedRates,
          CheckAddedRatesOnGpu(stages->work, stages->added_volume_rate, stages->equation_count, stages->state.data())
      );
      !checked.has_value()) {
    return checked;
  }
  if (const std::expected<void, PressureFailure> written =
          CheckLaunch(WriteAddedRatesOnGpu(stages->work, stages->added_volume_rate, stages->equation_count));
      !written.has_value()) {
    return written;
  }
  return ApplyBlobRatesOnGpuStages(*stages, *arrays.order_buffers);
}

// For this file only: ComputeBlobOfCell on the GPU, over the arrays the equations keep.
std::expected<void, PressureFailure>
ApplyBlobOfCellOnGpuStage(const PressureEquations& equations, grid::CellValues<std::uint32_t>& blob_of_cell) {
  const EquationArrays& record = *equations.arrays;
  auto built = BuildBuffer<EquationGpuState>(RunOn::kGpu, 1);
  if (!built.has_value()) {
    return BuildBufferFailure(built.error(), kEquationGpuStateBytes);
  }
  Buffer<EquationGpuState> state = std::move(*built);
  if (const std::expected<void, PressureFailure> reset = CheckLaunch(ResetEquationStateOnGpu(state.data()));
      !reset.has_value()) {
    return reset;
  }
  GpuStages stages = {.state = std::move(state)};
  stages.work.cell_equations = record.cell_equations;
  stages.work.equation_of_cell = record.equation_of_cell;
  stages.work.blob_of_cell = blob_of_cell.data();
  stages.equation_count = record.equation_count;
  stages.blob_count = static_cast<std::uint32_t>(equations.blobs.size());
  const std::uint32_t cell_place_count =
      record.cell_block_count * static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
  return FinishStage(
      stages,
      EquationFailureStage::kBlobOfCells,
      ApplyBlobOfCellOnGpu(stages.work, cell_place_count, stages.equation_count, stages.blob_count, stages.state.data())
  );
}
#endif

}  // namespace

#if defined(FLUIDITY_HAS_GPU)
std::expected<void, PressureFailure>
BuildBlobConnectionListsOfEquations(const PressureEquations& equations, PressureBuffers& buffers) {
  PressureArrays& arrays = ToPressureArrays(buffers);
  if (equations.arrays != &arrays.equation_arrays || !ComputeAreEquationsCurrent(equations)) {
    return BuildFailure(PressureError::kWrongStageOrder, static_cast<double>(equations.build_number));
  }
  const EquationArrays& record = arrays.equation_arrays;
  if (record.run_on == RunOn::kCpu || record.sealed_gas_blob_count == 0) {
    return {};
  }
  if (!arrays.order_buffers.has_value()) {
    return BuildFailure(PressureError::kInternalFault);
  }
  EquationGpuWork work = BuildGpuWork(arrays);
  work.record = record;
  return BuildBlobConnectionListsOnGpu(
      work,
      record.connection_count,
      record.sealed_gas_blob_count,
      arrays,
      *arrays.order_buffers
  );
}
#endif

std::expected<PressureEquations, PressureFailure>
BuildPressureEquations(const EquationInputs& inputs, PressureBuffers& buffers) {
  // Steps: 0 stale the earlier equations  1 check the arrays are given and the numbers in range  2 check the gas
  //   group is paired  3 check the range  4 check the geometry's mark  5 check the arrays hold the grid and the
  //   boundaries are sorted  6 check the material-face list  7 check the sealed gas blobs are listed  8 check the
  //   processor  9 check the batches are cut  10 check that the free solids fit  then pass kPassEquations: each
  //   cell place in ascending order (steps 13, 14), pass kPassConnections: each face place in ascending order (step
  //   13), pass kPassBalances: the face pieces added to the balances of their cells (step 14), pass
  //   kPassMaterialFaces: the blocking-material faces added to the balances, pass kPassBalanceSums: the sums of each
  //   cell are finite, pass kPassFreeSolids: G of each free solid (step 15), pass kPassPushes: the sorted list of
  //   pushes, step 16 (kPassBlobRightHandSides, kPassBlobs) and pass kPassSealedGasBlobs
  PressureArrays& arrays = ToPressureArrays(buffers);
  // A build that fails leaves no equations: the number is 0 until the build has written them all.
  arrays.equations_build_number = 0;
  if (const std::expected<void, PressureFailure> checked = CheckBeforeTheFirstWrite(inputs, buffers);
      !checked.has_value()) {
    return std::unexpected(checked.error());
  }

  const grid::StaggeredGrid& staggered_grid = *inputs.grid;
  const RunOn run_on = staggered_grid.run_on();
  const std::size_t pocket_count = ComputePocketCount(inputs.air_pockets);
  if (pocket_count > std::numeric_limits<std::uint32_t>::max()) {
    return BuildFailure(PressureError::kBadInput, static_cast<double>(pocket_count));
  }
  EquationCall call = {
      .tables = staggered_grid.tables(run_on),
      .cell_place_count = staggered_grid.counts().cell_blocks * static_cast<std::uint32_t>(grid::kCellPlacesPerBlock),
      .equation_count = 0,
      .cells = inputs.geometry.cells->data(),
      .face_pieces = inputs.geometry.face_pieces->data(),
      .mixture_density = inputs.mixture_density->data(),
      .carried_pressure = inputs.carried_pressure->data(),
      .bulk_stiffness = inputs.bulk_stiffness->data(),
      .added_volume_rate = inputs.added_volume_rate != nullptr ? inputs.added_volume_rate->data() : nullptr,
      .velocity_before_pressure = inputs.velocity_before_pressure->data(),
      .equation_of_cell = arrays.equation_of_cell.data(),
      .pocket_of_cell = inputs.air_pockets != nullptr ? inputs.air_pockets->pocket_of_cell->data() : nullptr,
      .pocket_pressure_above_atmosphere = nullptr,  // Set below: the pressures go to group_totals.
      .pocket_count = static_cast<std::uint32_t>(pocket_count),
      .gas_pressure_above_atmosphere =
          inputs.gas_pressure_above_atmosphere != nullptr ? inputs.gas_pressure_above_atmosphere->data() : nullptr,
      .holds_tracked_gas = inputs.holds_tracked_gas != nullptr ? inputs.holds_tracked_gas->data() : nullptr,
      .material_boundaries = inputs.material_boundaries.data(),
      .material_boundary_count = static_cast<std::uint32_t>(inputs.material_boundaries.size()),
      .step_duration = inputs.geometry.step_duration,
      .surface_tension_with_air = inputs.surface_tension_with_air,
      .lightest_density = inputs.lightest_density,
      .blocking_material_faces = inputs.blocking_material_faces.data(),
      .blocking_material_face_count = static_cast<std::uint32_t>(inputs.blocking_material_faces.size()),
      .sealed_gas_blob_of_cell =
          inputs.sealed_gas_blob_of_cell != nullptr ? inputs.sealed_gas_blob_of_cell->data() : nullptr,
      .gas_pressure_above_background =
          inputs.gas_pressure_above_background != nullptr ? inputs.gas_pressure_above_background->data() : nullptr,
      .sealed_gas_blob_count = static_cast<std::uint32_t>(inputs.sealed_gas_blobs.size()),
  };
  EquationCounts counts;
#if defined(FLUIDITY_HAS_GPU)
  if (run_on != RunOn::kCpu) {
    const std::expected<EquationCounts, PressureFailure> built = BuildOnGpu(inputs, arrays, call);
    if (!built.has_value()) {
      return std::unexpected(built.error());
    }
    counts = *built;
  }
#endif
  if (run_on == RunOn::kCpu) {
    const std::expected<EquationCounts, PressureFailure> built = BuildOnCpuOfLayout(inputs, call, buffers);
    if (!built.has_value()) {
      return std::unexpected(built.error());
    }
    counts = *built;
  }
  const std::uint32_t equation_count = counts.equation_count;
  const std::uint32_t connection_count = counts.connection_count;
  const std::uint32_t blob_count = counts.blob_count;
  EquationArrays& record = arrays.equation_arrays;
  record.cell_equations = arrays.cell_equations.data();
  record.connections = arrays.connections.data();
  record.equation_of_cell = arrays.equation_of_cell.data();
  record.first_equation_of_block = arrays.first_equation_of_block.data();
  record.equation_count = equation_count;
  record.connection_count = connection_count;
  record.surface_tension_term_count = counts.surface_tension_term_count;
  record.guided_inverse_masses = arrays.guided_inverse_masses.data();
  record.free_solid_push_sums = arrays.free_solid_push_sums.data();
  record.free_solid_count = static_cast<std::uint32_t>(inputs.free_solids.size());
  record.free_solids = arrays.free_solids;
  const auto material_face_count = static_cast<std::uint32_t>(inputs.blocking_material_faces.size());
  record.material_face_count = material_face_count;
  record.material_face_scratch = FindMaterialFaceScratch(arrays, run_on, material_face_count);
  record.material_faces = material_face_count > 0 ? arrays.blocking_material_faces.data() : nullptr;
  record.material_face_coefficients =
      material_face_count > 0 ? arrays.blocking_material_face_coefficients.data() : nullptr;
  record.material_face_end_low =
      material_face_count > 0 ? arrays.blocking_material_list_end_equations[0].data() : nullptr;
  record.material_face_end_high =
      material_face_count > 0 ? arrays.blocking_material_list_end_equations[1].data() : nullptr;
  const auto sealed_gas_blob_count = static_cast<std::uint32_t>(inputs.sealed_gas_blobs.size());
  record.sealed_gas_blob_count = sealed_gas_blob_count;
  record.sealed_gas_blobs = sealed_gas_blob_count > 0 ? arrays.sealed_gas_blobs.data() : nullptr;
  record.sealed_gas_divisors = sealed_gas_blob_count > 0 ? arrays.sealed_gas_divisors.data() : nullptr;
  record.sealed_gas_right_sides = sealed_gas_blob_count > 0 ? arrays.sealed_gas_right_sides.data() : nullptr;
  record.blob_of_connection = sealed_gas_blob_count > 0 ? arrays.blob_of_connection.data() : nullptr;
  // The GPU half lists the connections by blob (the lists live in scratch that a later stage may overwrite: see
  // BuildBlobConnectionListsOfEquations); the CPU half scans them.
  const bool has_gpu_blob_lists = run_on != RunOn::kCpu && sealed_gas_blob_count > 0;
  record.blob_connection_order = has_gpu_blob_lists ? arrays.crossed_piece_order.data() : nullptr;
  record.blob_connection_starts = has_gpu_blob_lists ? arrays.connection_flags.data() : nullptr;
  record.cell_block_count = staggered_grid.counts().cell_blocks;
  record.tables = staggered_grid.tables(run_on);
  record.run_on = run_on;
  record.build_number_in_buffers = &arrays.equations_build_number;
  ++record.builds_finished;
  arrays.equations_build_number = record.builds_finished;
  return PressureEquations{
      .blobs = std::span<const PressureBlob>(arrays.blobs.data(), blob_count),
      .equation_count = equation_count,
      .connection_count = connection_count,
      .step_duration = inputs.geometry.step_duration,
      .grid_version = staggered_grid.version(),
      .velocity_before_pressure = inputs.velocity_before_pressure,
      .sealed_blob_check = inputs.sealed_blob_check,
      .max_volume_error_rate = inputs.max_volume_error_rate,
      .arrays = &record,
      .build_number = record.builds_finished,
      .step_try = inputs.geometry.step_try,
      .blocking_material_face_count = material_face_count,
      .sealed_gas_blob_count = sealed_gas_blob_count,
      .free_solid_pushes = inputs.free_solid_pushes,
      .free_solid_motion_before_pressure = inputs.free_solid_motion_before_pressure,
  };
}

// clang-tidy: the design's signature takes the equations by non-const reference: the call refreshes the blobs they view
// and invalidates them on failure, though the span itself is not reseated.
std::expected<void, PressureFailure> ApplyAddedVolumeRate(
    const grid::CellValues<double>& added_volume_rate,
    // NOLINTNEXTLINE(misc-const-correctness)
    PressureEquations& equations,
    PressureBuffers& buffers
) {
  PressureArrays& arrays = ToPressureArrays(buffers);
  // Equations that are not the buffers' current build fail without touching the current build's number.
  if (equations.arrays != &arrays.equation_arrays || !ComputeAreEquationsCurrent(equations)) {
    return BuildFailure(PressureError::kWrongStageOrder, static_cast<double>(equations.build_number));
  }
  // Every later failure leaves the equations unusable, as a failed build does.
  const auto fail = [&arrays](const PressureFailure& failure) {
    arrays.equations_build_number = 0;
    return std::unexpected(failure);
  };
  const EquationArrays& record = arrays.equation_arrays;
  const bool is_bound = added_volume_rate.grid_version().value == equations.grid_version.value
      && added_volume_rate.block_count() == record.cell_block_count;
  if (!is_bound) {
    return fail(
        PressureFailure{
            .error = PressureError::kWrongGridVersion,
            .magnitude = static_cast<double>(added_volume_rate.block_count()),
        }
    );
  }
  // The rates and the buffers are on one processor, and that processor can run.
  const RunOn run_on = buffers.run_on();
  if (added_volume_rate.run_on() != run_on) {
    return fail(PressureFailure{.error = PressureError::kRunOnCallFailed});
  }
  if (const std::expected<void, PressureFailure> usable = CheckCallIsOnOneProcessor(run_on, run_on, run_on);
      !usable.has_value()) {
    return fail(usable.error());
  }
#if defined(FLUIDITY_HAS_GPU)
  if (run_on != RunOn::kCpu) {
    if (const std::expected<void, PressureFailure> applied =
            ApplyAddedVolumeRateOnGpu(added_volume_rate, equations, arrays);
        !applied.has_value()) {
      return fail(applied.error());
    }
    return {};
  }
#endif
  const std::uint32_t equation_count = record.equation_count;
  for (std::uint32_t equation = 0; equation < equation_count; ++equation) {
    const std::uint32_t cell_place = arrays.cell_equations.data()[equation].cell_index.value;
    const double rate = added_volume_rate.data()[cell_place];
    if (!math::IsFinite(rate)) {
      return fail(ToEquationItemFailure(PressureError::kBadInput, rate, cell_place));
    }
  }
  for (std::uint32_t equation = 0; equation < equation_count; ++equation) {
    CellEquation& cell = arrays.cell_equations.data()[equation];
    cell.added_volume_rate = added_volume_rate.data()[cell.cell_index.value];
  }
  const bool is_mismatch_checked = equations.sealed_blob_check == SealedBlobCheck::kWhenRatesApplied;
  const auto blob_count = static_cast<std::uint32_t>(equations.blobs.size());
  if (const std::expected<void, PressureFailure> rated = ApplyBlobRates(
          arrays,
          equation_count,
          record.connection_count,
          blob_count,
          is_mismatch_checked,
          equations.max_volume_error_rate
      );
      !rated.has_value()) {
    return fail(rated.error());
  }
  return {};
}

std::expected<void, PressureFailure>
ComputeBlobOfCell(const PressureEquations& equations, grid::CellValues<std::uint32_t>& blob_of_cell) {
  if (!ComputeAreEquationsCurrent(equations)) {
    return BuildFailure(PressureError::kWrongStageOrder, static_cast<double>(equations.build_number));
  }
  const EquationArrays& record = *equations.arrays;
  const bool is_bound = blob_of_cell.grid_version().value == equations.grid_version.value
      && blob_of_cell.block_count() == record.cell_block_count;
  if (!is_bound) {
    return BuildFailure(PressureError::kWrongGridVersion, static_cast<double>(blob_of_cell.block_count()));
  }
  // The equations' arrays and the output are on one processor, and that processor can run.
  const RunOn run_on = record.run_on;
  if (blob_of_cell.run_on() != run_on) {
    return BuildFailure(PressureError::kRunOnCallFailed);
  }
  if (const std::expected<void, PressureFailure> usable = CheckCallIsOnOneProcessor(run_on, run_on, run_on);
      !usable.has_value()) {
    return std::unexpected(usable.error());
  }
#if defined(FLUIDITY_HAS_GPU)
  if (run_on != RunOn::kCpu) {
    return ApplyBlobOfCellOnGpuStage(equations, blob_of_cell);
  }
#endif
  const std::size_t cell_place_count =
      std::size_t{record.cell_block_count} * static_cast<std::size_t>(grid::kCellPlacesPerBlock);
  for (std::size_t cell_place = 0; cell_place < cell_place_count; ++cell_place) {
    const std::uint32_t equation = record.equation_of_cell[cell_place];
    if (equation == kNoEquation) {
      blob_of_cell.data()[cell_place] = kNoBlob;
      continue;
    }
    const bool is_equation_known = equation < record.equation_count;
    const std::uint32_t blob = is_equation_known ? record.cell_equations[equation].blob_index : kNoBlob;
    if (blob >= equations.blobs.size()) {
      return std::unexpected(ToEquationItemFailure(
          PressureError::kInternalFault,
          static_cast<double>(blob),
          static_cast<std::uint32_t>(cell_place)
      ));
    }
    blob_of_cell.data()[cell_place] = blob;
  }
  return {};
}

std::expected<std::uint32_t, PressureFailure> ComputeEquationIndexes(
    const GeometrySnapshot& geometry,
    grid::CellBlockRange blocks,
    grid::CellValues<std::uint32_t>& equation_of_cell
) {
  if (geometry.cells == nullptr || geometry.arrays_step_try == nullptr) {
    return BuildFailure(PressureError::kBadInput);
  }
  const std::uint32_t block_count = geometry.cells->block_count();
  if (blocks.first_block != 0 || blocks.block_count != block_count) {
    return BuildFailure(PressureError::kBadInput, static_cast<double>(blocks.block_count));
  }
  if (const std::expected<void, PressureFailure> checked = CheckGeometryIsOfThisTry(geometry); !checked.has_value()) {
    return std::unexpected(checked.error());
  }
  const bool is_bound = geometry.grid_version.value == geometry.cells->grid_version().value
      && equation_of_cell.grid_version().value == geometry.grid_version.value
      && equation_of_cell.block_count() == block_count;
  if (!is_bound) {
    return BuildFailure(PressureError::kWrongGridVersion, static_cast<double>(block_count));
  }
  // The geometry and the output are on one processor, and that processor can run.
  const RunOn run_on = geometry.cells->run_on();
  if (equation_of_cell.run_on() != run_on) {
    return BuildFailure(PressureError::kRunOnCallFailed);
  }
  if (const std::expected<void, PressureFailure> usable = CheckCallIsOnOneProcessor(run_on, run_on, run_on);
      !usable.has_value()) {
    return std::unexpected(usable.error());
  }
#if defined(FLUIDITY_HAS_GPU)
  if (run_on != RunOn::kCpu) {
    std::uint32_t gpu_equation_count = 0;
    if (const std::expected<void, PressureFailure> indexed = CheckLaunch(ComputeEquationIndexesOnGpu(
            geometry.cells->data(),
            equation_of_cell.data(),
            block_count,
            &gpu_equation_count
        ));
        !indexed.has_value()) {
      return std::unexpected(indexed.error());
    }
    return gpu_equation_count;
  }
#endif
  const std::size_t cell_place_count = std::size_t{block_count} * static_cast<std::size_t>(grid::kCellPlacesPerBlock);
  std::uint32_t equation_count = 0;
  for (std::size_t cell_place = 0; cell_place < cell_place_count; ++cell_place) {
    if (ComputeHasEquation(geometry.cells->data()[cell_place].content)) {
      equation_of_cell.data()[cell_place] = equation_count;
      ++equation_count;
    } else {
      equation_of_cell.data()[cell_place] = kNoEquation;
    }
  }
  return equation_count;
}

}  // namespace fluidity::pressure
