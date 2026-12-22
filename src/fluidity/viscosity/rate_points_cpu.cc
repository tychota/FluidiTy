#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>

#include "fluidity/base/run_on.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/pressure/geometry_snapshot.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/transfer/cells_from_particles.h"
#include "fluidity/viscosity/deformation_rate.h"
#include "fluidity/viscosity/failure_mapping.h"
#include "fluidity/viscosity/rate_point_steps.h"
#include "fluidity/viscosity/rate_points.h"
#include "fluidity/viscosity/viscosity_buffers.h"
#include "fluidity/viscosity/viscosity_error.h"

namespace fluidity::viscosity {
namespace {

// A failure of kind `error` with nothing to point at.
ViscosityFailure BuildFailure(ViscosityError error) {
  return {.error = error};
}

// The failure of an item of `cell`: the item's error and values, the cell it read and the face piece it blames.
ViscosityFailure ToItemFailure(const RatePointItemResult& item, grid::CellPlaceIndex cell) {
  const bool is_border_cell = item.cell_place != grid::kNoIndex;
  return {
      .error = item.error,
      .cell_index = is_border_cell ? grid::CellPlaceIndex{.value = item.cell_place} : cell,
      .face_piece_index = {.value = item.face_place},
      .magnitude = item.magnitude,
  };
}

// The failure for an array of `held` entries that must hold `needed`.
ViscosityFailure BuildBuffersTooSmall(std::uint64_t needed, std::uint64_t held, grid::CellPlaceIndex cell) {
  return {
      .error = ViscosityError::kBuffersTooSmall,
      .cell_index = cell,
      .magnitude = static_cast<double>(needed),
      .limit = static_cast<double>(held),
  };
}

// Whether a grid value array is bound to the grid's version and block count.
template <typename Values>
bool IsBoundToGrid(const Values& values, const grid::StaggeredGrid& grid) {
  return values.grid_version().value == grid.version().value && values.block_count() == grid.counts().cell_blocks;
}

// Whether the geometry's arrays and the pointer to their step try, which BuildRatePoints reads, are all set.
bool HasGeometryArrays(const pressure::GeometrySnapshot& geometry) {
  return geometry.cells != nullptr && geometry.face_pieces != nullptr && geometry.cell_eighths != nullptr
      && geometry.face_piece_centres != nullptr && geometry.arrays_step_try != nullptr;
}

// Whether every array BuildRatePoints reads or writes lives on the CPU.
bool IsEveryArrayOnCpu(
    const RatePointInputs& inputs,
    const transfer::CellsFromParticles& amounts,
    const ViscosityBuffers& buffers
) {
  const pressure::GeometrySnapshot& geometry = *inputs.geometry;
  return inputs.grid->run_on() == RunOn::kCpu && geometry.cells->run_on() == RunOn::kCpu
      && geometry.face_pieces->run_on() == RunOn::kCpu && geometry.cell_eighths->run_on() == RunOn::kCpu
      && geometry.face_piece_centres->run_on() == RunOn::kCpu && amounts.current_volume.run_on() == RunOn::kCpu
      && amounts.ingredient_volume.run_on() == RunOn::kCpu && buffers.run_on() == RunOn::kCpu
      && (inputs.face_inertia == nullptr || inputs.face_inertia->run_on() == RunOn::kCpu);
}

// Whether the ingredient viscosities are one finite, non-negative value per ingredient of the amounts.
bool AreIngredientViscositiesUsable(const RatePointInputs& inputs, const transfer::CellsFromParticles& amounts) {
  if (inputs.ingredient_viscosity.size() != amounts.ingredient_count) {
    return false;
  }
  return std::ranges::all_of(inputs.ingredient_viscosity, [](double viscosity) {
    return std::isfinite(viscosity) && viscosity >= 0.0;
  });
}

// Whether the slip lengths are empty, or one value for each solid with none negative or NaN.
bool AreSlipLengthsUsable(const RatePointInputs& inputs) {
  if (inputs.solid_slip_length.empty()) {
    return true;
  }
  if (inputs.solid_slip_length.size() != inputs.solids.size()) {
    return false;
  }
  return std::ranges::all_of(inputs.solid_slip_length, [](double slip_length) {
    return !std::isnan(slip_length) && slip_length >= 0.0;
  });
}

// Whether the range lies inside the grid's blocks.
bool IsRangeInsideGrid(const RatePointInputs& inputs) {
  const std::uint64_t end_block =
      std::uint64_t{inputs.block_range.first_block} + std::uint64_t{inputs.block_range.block_count};
  return end_block <= inputs.grid->counts().cell_blocks;
}

// The first problem with the inputs that makes no sense of a value (null pointers, sizes, ranges, a step duration),
// else kNone. Reads no pointer of `inputs` or of the geometry before it has checked that pointer.
ViscosityFailure CheckValues(const RatePointInputs& inputs) {
  if (inputs.grid == nullptr || inputs.geometry == nullptr || !HasGeometryArrays(*inputs.geometry)) {
    return BuildFailure(ViscosityError::kBadInput);
  }
  if (inputs.cells_from_particles.size() != 1 || inputs.cells_from_particles[0] == nullptr) {
    return BuildFailure(ViscosityError::kBadInput);
  }
  if (!AreIngredientViscositiesUsable(inputs, *inputs.cells_from_particles[0]) || !AreSlipLengthsUsable(inputs)) {
    return BuildFailure(ViscosityError::kBadInput);
  }
  if (!(inputs.step_duration > 0.0) || !std::isfinite(inputs.step_duration) || !IsRangeInsideGrid(inputs)) {
    return BuildFailure(ViscosityError::kBadInput);
  }
  const transfer::CellsFromParticles& amounts = *inputs.cells_from_particles[0];
  const std::uint64_t cell_place_count =
      std::uint64_t{inputs.grid->counts().cell_blocks} * static_cast<std::uint64_t>(grid::kCellPlacesPerBlock);
  if (amounts.ingredient_volume.size() < cell_place_count * amounts.ingredient_count) {
    return BuildFailure(ViscosityError::kBadInput);
  }
  return {};
}

// The first problem with where the inputs live and which grid they were built for, else kNone.
ViscosityFailure CheckPlacesAndVersions(
    const RatePointInputs& inputs,
    const transfer::CellsFromParticles& amounts,
    const ViscosityBuffers& buffers
) {
  if (!IsEveryArrayOnCpu(inputs, amounts, buffers)) {
    return BuildFailure(ViscosityError::kRunOnCallFailed);
  }
  const grid::StaggeredGrid& grid = *inputs.grid;
  const pressure::GeometrySnapshot& geometry = *inputs.geometry;
  const bool is_geometry_of_grid = geometry.grid_version.value == grid.version().value
      && IsBoundToGrid(*geometry.cells, grid) && IsBoundToGrid(*geometry.face_pieces, grid)
      && IsBoundToGrid(*geometry.cell_eighths, grid) && IsBoundToGrid(*geometry.face_piece_centres, grid);
  const bool is_amounts_of_grid =
      amounts.grid_version.value == grid.version().value && IsBoundToGrid(amounts.current_volume, grid);
  const bool is_inertia_of_grid = inputs.face_inertia == nullptr || IsBoundToGrid(*inputs.face_inertia, grid);
  if (!is_geometry_of_grid || !is_amounts_of_grid || !is_inertia_of_grid) {
    return BuildFailure(ViscosityError::kWrongGridVersion);
  }
  return {};
}

// The first problem with the marks of the geometry and of the cell amounts, else kNone.
ViscosityFailure CheckMarks(const pressure::GeometrySnapshot& geometry, const transfer::CellsFromParticles& amounts) {
  const bool is_geometry_current = geometry.step_try != 0 && *geometry.arrays_step_try == geometry.step_try;
  const bool is_amounts_current = amounts.step_try != 0 && amounts.step_try == geometry.step_try;
  if (!is_geometry_current || !is_amounts_current) {
    return BuildFailure(ViscosityError::kWrongStageOrder);
  }
  return {};
}

// The first problem with the buffers being too small for the grid, else kNone.
ViscosityFailure CheckRoom(const RatePointInputs& inputs, const ViscosityBuffers& buffers) {
  const std::uint64_t cell_place_count =
      std::uint64_t{inputs.grid->counts().cell_blocks} * static_cast<std::uint64_t>(grid::kCellPlacesPerBlock);
  const std::uint64_t held_cell_places =
      std::uint64_t{buffers.arrays().cell_viscosity.max_cell_blocks()} * grid::kCellPlacesPerBlock;
  if (held_cell_places < cell_place_count) {
    return BuildBuffersTooSmall(cell_place_count, held_cell_places, {.value = grid::kNoIndex});
  }
  return {};
}

// The first and one past the last cell place of the blocks of the range.
struct PlaceRange {
  std::uint32_t first_place = 0;
  std::uint32_t end_place = 0;
};

PlaceRange FindPlaceRange(const RatePointInputs& inputs) {
  const std::uint32_t first_place =
      inputs.block_range.first_block * static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
  const std::uint32_t end_place =
      first_place + (inputs.block_range.block_count * static_cast<std::uint32_t>(grid::kCellPlacesPerBlock));
  return {.first_place = first_place, .end_place = end_place};
}

// The arrays the viscosity of a cell is computed from.
CellAmountsOnProcessor ToCellAmounts(const RatePointInputs& inputs, const transfer::CellsFromParticles& amounts) {
  return {
      .current_volume = amounts.current_volume.data(),
      .ingredient_volume = amounts.ingredient_volume.data(),
      .ingredient_viscosity = inputs.ingredient_viscosity.data(),
      .ingredient_count = static_cast<int>(amounts.ingredient_count),
  };
}

// Writes cell_viscosity for every place of the blocks of the range (step 3). Gives the failure of the first cell that
// has one. The border cells around the range are not written: the edge shear points compute their viscosity from the
// same amounts (FindEdgeCellViscosity).
ViscosityFailure ApplyCellViscosity(
    const RatePointInputs& inputs,
    const transfer::CellsFromParticles& amounts,
    ViscosityBuffers& buffers
) {
  const grid::GridTables tables = inputs.grid->tables(RunOn::kCpu);
  const pressure::CellGeometry* cell_geometries = inputs.geometry->cells->data();
  const CellAmountsOnProcessor cell_amounts = ToCellAmounts(inputs, amounts);
  double* cell_viscosity = buffers.arrays().cell_viscosity.data();
  const PlaceRange places = FindPlaceRange(inputs);
  for (std::uint32_t place = places.first_place; place < places.end_place; ++place) {
    const grid::CellPlaceIndex cell{.value = place};
    const bool has_liquid =
        tables.cell_states[place] == grid::CellState::kActive && cell_geometries[place].filled_volume > 0.0;
    if (!has_liquid) {
      cell_viscosity[place] = 0.0;
      continue;
    }
    const CellViscosityResult result = ComputeCellViscosity(tables, cell, cell_amounts);
    if (result.item.error != ViscosityError::kNone) {
      return ToItemFailure(result.item, cell);
    }
    cell_viscosity[place] = result.viscosity;
  }
  return {};
}

// How many rate points and coefficients the passes wrote so far.
struct WrittenCounts {
  std::int32_t point_count = 0;
  std::int32_t coefficient_count = 0;
};

// What the edge shear steps read: the geometry, the cell viscosity of the range, the cell amounts for the border cells,
// the face inertia and the solids of `inputs`.
EdgeShearInputs ToEdgeShearInputs(
    const RatePointInputs& inputs,
    const transfer::CellsFromParticles& amounts,
    const ViscosityBuffers& buffers
) {
  const PlaceRange places = FindPlaceRange(inputs);
  return {
      .tables = inputs.grid->tables(RunOn::kCpu),
      .geometry = pressure::ToGeometrySnapshotOnProcessor(*inputs.geometry),
      .cell_viscosity = buffers.arrays().cell_viscosity.data(),
      .amounts = ToCellAmounts(inputs, amounts),
      .first_place = places.first_place,
      .end_place = places.end_place,
      .face_inertia = inputs.face_inertia == nullptr ? nullptr : inputs.face_inertia->data(),
      .solids = inputs.solids.data(),
      .solid_slip_length = inputs.solid_slip_length.empty() ? nullptr : inputs.solid_slip_length.data(),
      .solid_count = static_cast<int>(inputs.solids.size()),
  };
}

// Writes the stretch points of every active cell with filled_volume above 0 in the blocks of the range (step 4), each
// cell's three stretch points then the edge shear points the cell builds, so the points of a cell are one run: this
// pass writes the stretch points and leaves room after them for the cell's shear points, counted by running the shear
// step without writing. Gives the failure of the first cell whose stretch points fail; `shear_failure` gets the first
// failure of a cell's shear points, which ApplyShearPoints reports once no stretch point fails, so the first failure is
// the one of the smallest item kind and then the smallest cell. A cell whose points do not fit ends the pass at once
// with kBuffersTooSmall, which then comes before a shear failure held from an earlier cell. `written` holds the counts
// of the cells before.
ViscosityFailure ApplyStretchPoints(
    const RatePointInputs& inputs,
    const transfer::CellsFromParticles& amounts,
    ViscosityBuffers& buffers,
    WrittenCounts& written,
    ViscosityFailure& shear_failure
) {
  const EdgeShearInputs shear_inputs = ToEdgeShearInputs(inputs, amounts, buffers);
  const grid::GridTables& tables = shear_inputs.tables;
  const pressure::CellGeometry* cell_geometries = shear_inputs.geometry.cells;
  const pressure::FacePieceGeometry* face_pieces = shear_inputs.geometry.face_pieces;
  ViscosityArrays& arrays = buffers.arrays();
  const double* cell_viscosity = arrays.cell_viscosity.data();
  const std::uint64_t point_room = arrays.points.size();
  const std::uint64_t coefficient_room = arrays.coefficients.size();
  const PlaceRange places = FindPlaceRange(inputs);
  CellShearPoints cell_shear_points;
  for (std::uint32_t place = places.first_place; place < places.end_place; ++place) {
    if (tables.cell_states[place] != grid::CellState::kActive) {
      continue;
    }
    const grid::CellPlaceIndex cell{.value = place};
    const RatePointItemResult shear_item = BuildShearPointsOfCell(shear_inputs, cell, cell_shear_points);
    if (shear_item.error != ViscosityError::kNone) {
      if (shear_failure.error == ViscosityError::kNone) {
        shear_failure = ToItemFailure(shear_item, cell);
      }
      cell_shear_points.point_count = 0;
      cell_shear_points.coefficient_count = 0;
    }
    const bool has_liquid = cell_geometries[place].filled_volume > 0.0;
    const std::int32_t stretch_point_count = has_liquid ? 3 : 0;
    const std::int32_t stretch_coefficient_count =
        has_liquid ? ComputeStretchCoefficientCount(tables, face_pieces, cell) : 0;
    const std::uint64_t points_needed = std::uint64_t{static_cast<std::uint32_t>(written.point_count)}
        + static_cast<std::uint64_t>(stretch_point_count) + static_cast<std::uint64_t>(cell_shear_points.point_count);
    if (points_needed > point_room) {
      return BuildBuffersTooSmall(points_needed, point_room, cell);
    }
    const std::uint64_t coefficients_needed = std::uint64_t{static_cast<std::uint32_t>(written.coefficient_count)}
        + static_cast<std::uint64_t>(stretch_coefficient_count)
        + static_cast<std::uint64_t>(cell_shear_points.coefficient_count);
    if (coefficients_needed > coefficient_room) {
      return BuildBuffersTooSmall(coefficients_needed, coefficient_room, cell);
    }
    if (has_liquid) {
      const StretchPointOutputs outputs = {
          .points = arrays.points.data() + written.point_count,
          .coefficients = arrays.coefficients.data(),
          .first_coefficient = written.coefficient_count,
      };
      const RatePointItemResult item =
          BuildStretchPointsOfCell(tables, cell_geometries[place], face_pieces, cell, cell_viscosity[place], outputs);
      if (item.error != ViscosityError::kNone) {
        return ToItemFailure(item, cell);
      }
    }
    written.point_count += stretch_point_count + cell_shear_points.point_count;
    written.coefficient_count += stretch_coefficient_count + cell_shear_points.coefficient_count;
  }
  return {};
}

// Writes the edge shear points of every active cell of the blocks of the range into the room ApplyStretchPoints left
// after each cell's stretch points, with the coefficients after the cell's stretch coefficients. Runs only when no
// stretch point failed and no cell's shear points failed, so every step gives the points it gave there.
void ApplyShearPoints(
    const RatePointInputs& inputs,
    const transfer::CellsFromParticles& amounts,
    ViscosityBuffers& buffers
) {
  const EdgeShearInputs shear_inputs = ToEdgeShearInputs(inputs, amounts, buffers);
  const grid::GridTables& tables = shear_inputs.tables;
  const pressure::CellGeometry* cell_geometries = shear_inputs.geometry.cells;
  const pressure::FacePieceGeometry* face_pieces = shear_inputs.geometry.face_pieces;
  ViscosityArrays& arrays = buffers.arrays();
  const PlaceRange places = FindPlaceRange(inputs);
  CellShearPoints cell_shear_points;
  std::int32_t next_point = 0;
  std::int32_t next_coefficient = 0;
  for (std::uint32_t place = places.first_place; place < places.end_place; ++place) {
    if (tables.cell_states[place] != grid::CellState::kActive) {
      continue;
    }
    const grid::CellPlaceIndex cell{.value = place};
    if (cell_geometries[place].filled_volume > 0.0) {
      next_point += 3;
      next_coefficient += ComputeStretchCoefficientCount(tables, face_pieces, cell);
    }
    BuildShearPointsOfCell(shear_inputs, cell, cell_shear_points);
    for (int point_number = 0; point_number < cell_shear_points.point_count; ++point_number) {
      const EdgeShearPoint& built = cell_shear_points.points[point_number];
      DeformationRatePoint point = built.point;
      point.first_coefficient = next_coefficient;
      arrays.points.data()[next_point] = point;
      for (int entry = 0; entry < point.coefficient_count; ++entry) {
        arrays.coefficients.data()[next_coefficient + entry] = built.coefficients[entry];
      }
      next_point += 1;
      next_coefficient += point.coefficient_count;
    }
  }
}

}  // namespace

std::expected<void, ViscosityFailure> BuildRatePoints(const RatePointInputs& inputs, ViscosityBuffers& buffers) {
  // Steps: 1 clear the mark and the counts  2 check the inputs  3 bind the viscosity and write the cell viscosity
  //        4 stretch points and edge shear points  5 record the counts and the mark

  // Step 1: the mark says "not valid" from the start, so every failure below leaves it 0. No array byte changes.
  buffers.set_rate_point_step_try(0);
  buffers.set_rate_point_counts(0, 0);

  // Step 2: the checks come in the order of the Fails list; each leaves the arrays as they were.
  ViscosityFailure problem = CheckValues(inputs);
  if (problem.error != ViscosityError::kNone) {
    return std::unexpected(problem);
  }
  const transfer::CellsFromParticles& amounts = *inputs.cells_from_particles[0];
  problem = CheckPlacesAndVersions(inputs, amounts, buffers);
  if (problem.error != ViscosityError::kNone) {
    return std::unexpected(problem);
  }
  problem = CheckMarks(*inputs.geometry, amounts);
  if (problem.error != ViscosityError::kNone) {
    return std::unexpected(problem);
  }
  problem = CheckRoom(inputs, buffers);
  if (problem.error != ViscosityError::kNone) {
    return std::unexpected(problem);
  }

  // Step 3: from here the arrays change; the mark stays 0 until step 5.
  const std::expected<void, grid::GridFailure> bound =
      grid::ApplyGridVersion(buffers.arrays().cell_viscosity, *inputs.grid);
  if (!bound.has_value()) {
    return std::unexpected(ToViscosityFailure(bound.error()));
  }

  // The viscosity of every cell of the range, all cells before any stretch point.
  problem = ApplyCellViscosity(inputs, amounts, buffers);
  if (problem.error != ViscosityError::kNone) {
    return std::unexpected(problem);
  }

  // Step 4: the stretch points, with room for the edge shear points of each cell, then the edge shear points.
  WrittenCounts written;
  ViscosityFailure shear_failure;
  problem = ApplyStretchPoints(inputs, amounts, buffers, written, shear_failure);
  if (problem.error != ViscosityError::kNone) {
    return std::unexpected(problem);
  }
  if (shear_failure.error != ViscosityError::kNone) {
    return std::unexpected(shear_failure);
  }
  ApplyShearPoints(inputs, amounts, buffers);

  // Step 5: the points are valid for the geometry's try.
  buffers.set_rate_point_counts(written.point_count, written.coefficient_count);
  buffers.set_rate_point_step_try(inputs.geometry->step_try);
  return {};
}

RatePointsSnapshot ReadRatePoints(const ViscosityBuffers& buffers) {
  RatePointsSnapshot snapshot;
  if (buffers.run_on() != RunOn::kCpu || buffers.rate_point_step_try() == 0) {
    return snapshot;
  }
  const ViscosityArrays& arrays = buffers.arrays();
  const auto point_count = static_cast<std::size_t>(buffers.rate_point_count());
  const auto coefficient_count = static_cast<std::size_t>(buffers.rate_coefficient_count());
  snapshot.points.resize(point_count);
  for (std::size_t point = 0; point < point_count; ++point) {
    snapshot.points[point] = arrays.points.data()[point];
  }
  snapshot.coefficients.resize(coefficient_count);
  for (std::size_t coefficient = 0; coefficient < coefficient_count; ++coefficient) {
    snapshot.coefficients[coefficient] = arrays.coefficients.data()[coefficient];
  }
  const std::size_t cell_place_count =
      std::size_t{arrays.cell_viscosity.block_count()} * static_cast<std::size_t>(grid::kCellPlacesPerBlock);
  snapshot.cell_viscosity.resize(cell_place_count);
  for (std::size_t place = 0; place < cell_place_count; ++place) {
    snapshot.cell_viscosity[place] = arrays.cell_viscosity.data()[place];
  }
  return snapshot;
}

}  // namespace fluidity::viscosity
