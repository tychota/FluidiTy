#include "fluidity/pressure/testing/sealed_gas_box_scene.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <utility>
#include <vector>

#include "fluidity/base/axis.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_solve.h"
#include "fluidity/pressure/testing/coupling_scene_steps.h"
#include "fluidity/pressure/testing/held_values.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

// The distance from `position` to the flat rectangle of the box `low_corner`, `high_corner` that has no thickness on
// one axis, m.
double ComputeDistanceToRectangle(Vec3 position, Vec3 low_corner, Vec3 high_corner) {
  const double along_x = std::max({low_corner.x - position.x, 0.0, position.x - high_corner.x});
  const double along_y = std::max({low_corner.y - position.y, 0.0, position.y - high_corner.y});
  const double along_z = std::max({low_corner.z - position.z, 0.0, position.z - high_corner.z});
  return std::sqrt((along_x * along_x) + (along_y * along_y) + (along_z * along_z));
}

// z below the water top and above its bottom: negative in the water.
double ComputeDistanceToWaterSurface(Vec3 position, const void* context) {
  const GasBoxLayout& layout = *static_cast<const GasBoxLayout*>(context);
  return std::max(layout.water_bottom_height - position.z, position.z - layout.water_top_height);
}

// The four side walls and the top of the box, and its floor when it has one: 0 on a wall, positive elsewhere.
double ComputeDistanceToWalls(Vec3 position, const void* context) {
  const GasBoxLayout& layout = *static_cast<const GasBoxLayout*>(context);
  const Vec3 low = layout.box.low_corner;
  const Vec3 high = layout.box.high_corner;
  double distance = ComputeDistanceToRectangle(position, low, {.x = low.x, .y = high.y, .z = high.z});
  distance = std::min(distance, ComputeDistanceToRectangle(position, {.x = high.x, .y = low.y, .z = low.z}, high));
  distance = std::min(distance, ComputeDistanceToRectangle(position, low, {.x = high.x, .y = low.y, .z = high.z}));
  distance = std::min(distance, ComputeDistanceToRectangle(position, {.x = low.x, .y = high.y, .z = low.z}, high));
  distance = std::min(distance, ComputeDistanceToRectangle(position, {.x = low.x, .y = low.y, .z = high.z}, high));
  if (layout.has_floor) {
    distance = std::min(distance, ComputeDistanceToRectangle(position, low, {.x = high.x, .y = high.y, .z = low.z}));
  }
  return distance;
}

// Fills the gas arrays and the lists of cells of `gas`: every active cell whose centre is above the water top and below
// the box's top.
void FindGasCells(const grid::StaggeredGrid& staggered_grid, const GasBoxLayout& layout, GasCells& gas) {
  const grid::GridTables tables = staggered_grid.tables(RunOn::kCpu);
  const std::size_t cell_place_count = std::size_t{staggered_grid.counts().cell_blocks} * grid::kCellPlacesPerBlock;
  for (std::size_t place = 0; place < cell_place_count; ++place) {
    const grid::CellPlaceIndex cell{static_cast<std::uint32_t>(place)};
    if (!grid::ComputeIsActiveCellPlace(tables, cell)) {
      continue;
    }
    const double centre_height = grid::ComputeCellCenter(tables, cell).z;
    if (centre_height > layout.water_top_height && centre_height < layout.box.high_corner.z) {
      gas.blob_of_cell.values.data()[place] = 0;
      gas.holds_tracked_gas.values.data()[place] = 1;
      gas.first_cell_place = std::min(gas.first_cell_place, cell.value);
      gas.cell_places.push_back(cell.value);
    }
  }
}

// Lists the Z face places between the water's top layer and the gas, inside the box's sides.
void FindInterfacePlaces(const grid::StaggeredGrid& staggered_grid, const GasBoxLayout& layout, GasCells& gas) {
  const grid::GridTables tables = staggered_grid.tables(RunOn::kCpu);
  const std::size_t face_place_count = std::size_t{staggered_grid.counts().cell_blocks} * grid::kFacePlacesPerBlock;
  for (std::size_t place = 0; place < face_place_count; ++place) {
    const grid::FacePlaceIndex face{static_cast<std::uint32_t>(place)};
    if (tables.face_piece_kinds[place] != grid::FacePieceKind::kBetweenCells || grid::ToAxis(face) != Axis::kZ) {
      continue;
    }
    const Vec3 position = grid::ComputeFacePosition(tables, face);
    const bool is_inside_sides = position.x > layout.box.low_corner.x && position.x < layout.box.high_corner.x
        && position.y > layout.box.low_corner.y && position.y < layout.box.high_corner.y;
    if (is_inside_sides && std::abs(position.z - layout.water_top_height) < 1e-9) {
      gas.interface_places.push_back(face.value);
    }
  }
}

}  // namespace

std::unique_ptr<GasScene> BuildGasScene(
    const GasBoxLayout& layout,
    double cell_width,
    grid::CellCoord cell_count,
    std::uint32_t max_loaded_blocks
) {
  auto result = std::make_unique<GasScene>();
  result->layout = layout;
  auto test_grid = BuildBoxGrid(RunOn::kCpu, {.x = 0.0, .y = 0.0, .z = 0.0}, cell_width, cell_count);
  EXPECT_TRUE(test_grid.has_value());
  if (!test_grid.has_value()) {
    return nullptr;
  }
  auto scene = BuildEquationSceneFromFunctions(
      std::move(*test_grid),
      {
          .distance_to_surface = ComputeDistanceToWaterSurface,
          .surface_context = &result->layout,
          .distance_to_solid = ComputeDistanceToWalls,
          .solid_context = &result->layout,
      },
      {.max_sealed_gas_blobs = 1, .max_loaded_blocks = max_loaded_blocks}
  );
  EXPECT_TRUE(scene.has_value());
  if (!scene.has_value()) {
    return nullptr;
  }
  result->scene = std::move(*scene);
  const grid::StaggeredGrid& staggered_grid = result->scene->test_grid.grid;
  auto blob_of_cell = BuildHeldCellValues<std::uint32_t>(staggered_grid, kNoBlob);
  auto pressure_above_background = BuildHeldCellValues<double>(staggered_grid, 0.0);
  auto tracked_pressure = BuildHeldCellValues<double>(staggered_grid, 0.0);
  auto holds_tracked_gas = BuildHeldCellValues<std::uint8_t>(staggered_grid, std::uint8_t{0});
  if (!blob_of_cell.has_value() || !pressure_above_background.has_value() || !tracked_pressure.has_value()
      || !holds_tracked_gas.has_value()) {
    return nullptr;
  }
  result->gas = std::make_unique<GasCells>();
  GasCells& gas = *result->gas;
  gas.blob_of_cell = std::move(*blob_of_cell);
  gas.pressure_above_background = std::move(*pressure_above_background);
  gas.tracked_pressure = std::move(*tracked_pressure);
  gas.holds_tracked_gas = std::move(*holds_tracked_gas);

  FindGasCells(staggered_grid, layout, gas);
  FindInterfacePlaces(staggered_grid, layout, gas);
  return result;
}

std::vector<std::uint32_t> SolveGasStep(
    GasScene& gas_scene,
    GasCoupling coupling,
    const SealedGasBlob& blob,
    double step_duration,
    const SolveSettings& settings,
    SolveOutputs& outputs
) {
  EquationScene& scene = *gas_scene.scene;
  const GasCells& gas = *gas_scene.gas;
  EquationInputs inputs = scene.inputs();
  inputs.geometry.step_duration = step_duration;
  if (coupling == GasCoupling::kSealedBlob) {
    inputs.sealed_gas_blobs = std::span<const SealedGasBlob>(&blob, 1);
    inputs.sealed_gas_blob_of_cell = &gas.blob_of_cell.values;
    inputs.gas_pressure_above_background = &gas.pressure_above_background.values;
  } else {
    inputs.gas_pressure_above_atmosphere = &gas.tracked_pressure.values;
    inputs.holds_tracked_gas = &gas.holds_tracked_gas.values;
  }
  return SolveEquationInputs(scene, inputs, settings, outputs).connection_pieces;
}

HeatedPocket BuildHeatedPocket() {
  // Heat reaches the gas through one cell of 0.05^3 m3 = 1.25e-4 m3 at 35000 W/m3: 4.375 W into a pocket of 0.008 m3.
  const double cell_volume = kHeatedCellWidth * kHeatedCellWidth * kHeatedCellWidth;  // m3.
  const double heat_power = kHeatPowerDensity * cell_volume;  // W: 4.375.
  const double box_width = kHeatedCellCount.x * kHeatedCellWidth;  // m: 0.2.
  const double box_height = kHeatedCellCount.z * kHeatedCellWidth;  // m: 0.4.
  HeatedPocket pocket;
  pocket.gas_volume = box_width * box_width * (box_height - kHeatedWaterTopHeight);  // m3: 0.008.
  // The volume that heating adds at constant pressure: ((gamma - 1) / gamma) Q / p0 = (0.4 / 1.4) x 4.375 / 101325.
  pocket.heat_volume_rate = ((kGasHeatRatio - 1.0) / kGasHeatRatio) * heat_power / kGasAtmosphere;  // m3/s.
  // The gas alone would warm at (gamma - 1) Q / V = 0.4 x 546.875 Pa/s, so in the step it gains 6.5625 Pa.
  const double heating_pressure_rate = (kGasHeatRatio - 1.0) * heat_power / pocket.gas_volume;  // Pa/s.
  pocket.heated_pressure = heating_pressure_rate * kHeatedStepDuration;  // Pa: 6.5625.
  pocket.layout = {
      .box =
          {
              .low_corner = {.x = 0.0, .y = 0.0, .z = 0.0},
              .high_corner = {.x = box_width, .y = box_width, .z = box_height},
          },
      .water_bottom_height = -1.0,
      .water_top_height = kHeatedWaterTopHeight,
      .has_floor = true,
  };
  return pocket;
}

SealedGasBlob BuildHeatedPocketBlob(const HeatedPocket& pocket, const GasCells& gas) {
  return {
      .first_cell_index = {.value = gas.first_cell_place},
      .gas_volume = pocket.gas_volume,
      .background_pressure = kGasAtmosphere,
      .heat_ratio = kGasHeatRatio,
      .pressure_above_atmosphere = 0.0,
      .heat_volume_rate = pocket.heat_volume_rate,
      .boundary_volume_rate = 0.0,
  };
}

}  // namespace fluidity::pressure
