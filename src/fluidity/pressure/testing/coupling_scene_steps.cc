#include "fluidity/pressure/testing/coupling_scene_steps.h"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "fluidity/base/axis.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/pressure/air_pockets.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_solve.h"
#include "fluidity/pressure/testing/held_values.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {

std::unique_ptr<ScenePockets>
FindPocketsOfScene(EquationScene& scene, const grid::CellValues<std::uint8_t>* holds_tracked_gas) {
  const grid::StaggeredGrid& staggered_grid = scene.test_grid.grid;
  auto edge = BuildHeldFaceValues<std::uint8_t>(staggered_grid, std::uint8_t{1});
  auto pocket_of_cell = BuildHeldCellValues<std::uint32_t>(staggered_grid, kNoAirPocket);
  EXPECT_TRUE(edge.has_value() && pocket_of_cell.has_value());
  if (!edge.has_value() || !pocket_of_cell.has_value()) {
    return nullptr;
  }
  auto found = std::make_unique<ScenePockets>();
  found->edge_is_open_to_sky = std::move(*edge);
  found->pocket_of_cell = std::move(*pocket_of_cell);
  found->pocket_storage.resize(8);
  const AirPocketSettings pocket_settings;
  const AirPocketInputs pocket_inputs = {
      .grid = &staggered_grid,
      .blocks = staggered_grid.all_blocks(),
      .geometry = scene.geometry,
      .committed = nullptr,
      .grid_edge_is_open_to_sky = &found->edge_is_open_to_sky.values,
      .holds_tracked_gas = holds_tracked_gas,
      .settings = pocket_settings,
      .lightest_density = kEquationDensity,
  };
  const AirPocketArrays pocket_outputs = {
      .pocket_of_cell = &found->pocket_of_cell.values,
      .pocket_storage = std::span<AirPocket>(found->pocket_storage),
  };
  const std::expected<AirPockets, PressureFailure> pockets =
      FindAirPockets(pocket_inputs, pocket_outputs, *scene.held.buffers);
  EXPECT_TRUE(pockets.has_value());
  if (!pockets.has_value()) {
    return nullptr;
  }
  found->pockets = *pockets;
  return found;
}

std::optional<SolvedScene> SolveAndCopyOut(
    EquationScene& scene,
    const EquationInputs& inputs,
    const SolveSettings& settings,
    SolveOutputs& outputs,
    const ScenePockets* pockets
) {
  PressureBuffers& buffers = *scene.held.buffers;
  const std::expected<PressureEquations, PressureFailure> equations = BuildPressureEquations(inputs, buffers);
  EXPECT_TRUE(equations.has_value());
  if (!equations.has_value()) {
    return std::nullopt;
  }
  const std::expected<SolveResult, PressureFailure> result =
      SolvePressure(*equations, settings, nullptr, outputs.arrays, buffers);
  EXPECT_TRUE(result.has_value());
  if (!result.has_value()) {
    return std::nullopt;
  }
  SolvedScene solved;
  solved.discrete_words.push_back(equations->equation_count);
  solved.discrete_words.push_back(equations->connection_count);
  solved.discrete_words.push_back(equations->blobs.size());
  for (const PressureBlob& blob : equations->blobs) {
    solved.discrete_words.push_back(static_cast<std::uint64_t>(blob.blob_class));
  }
  const PressureArrays& arrays = ToPressureArrays(buffers);
  for (std::uint32_t equation = 0; equation < equations->equation_count; ++equation) {
    solved.discrete_words.push_back(arrays.cell_equations.data()[equation].blob_index);
  }
  const grid::StaggeredGrid& staggered_grid = scene.test_grid.grid;
  const std::size_t cell_place_count = std::size_t{staggered_grid.counts().cell_blocks} * grid::kCellPlacesPerBlock;
  if (pockets != nullptr) {
    solved.discrete_words.push_back(pockets->pockets.pockets.size());
    for (const AirPocket& pocket : pockets->pockets.pockets) {
      solved.discrete_words.push_back(pocket.first_cell_index.value);
      solved.discrete_words.push_back(static_cast<std::uint64_t>(pocket.pocket_class));
    }
    for (std::size_t place = 0; place < cell_place_count; ++place) {
      solved.discrete_words.push_back(pockets->pocket_of_cell.values.data()[place]);
    }
  }
  for (std::size_t place = 0; place < cell_place_count; ++place) {
    solved.pressure.push_back(outputs.pressure.values.data()[place]);
  }
  for (std::size_t place = 0; place < ComputeFacePlaceCount(staggered_grid); ++place) {
    solved.velocity_after_pressure.push_back(outputs.velocity.values.data()[place]);
  }
  solved.material_velocity_after_pressure = outputs.material_velocity;
  solved.sealed_gas_pressure = outputs.sealed_gas_pressure;
  solved.iteration_count = result->iteration_count;
  solved.free_solid_push_count = static_cast<std::uint32_t>(equations->free_solid_pushes.size());
  solved.max_volume_error_rate = result->report.max_volume_error_rate;
  for (const PressureBlob& blob : result->blobs) {
    solved.blob_pressure_offsets.push_back(blob.pressure_offset);
  }
  return solved;
}

std::unique_ptr<SolveOutputs> BuildSolveOutputs(const grid::StaggeredGrid& staggered_grid, SolveOutputsCounts counts) {
  auto pressure = BuildHeldCellValues<double>(staggered_grid, 0.0);
  auto velocity = BuildHeldFaceValues<double>(staggered_grid, 0.0);
  if (!pressure.has_value() || !velocity.has_value()) {
    return nullptr;
  }
  auto outputs = std::make_unique<SolveOutputs>();
  outputs->pressure = std::move(*pressure);
  outputs->velocity = std::move(*velocity);
  outputs->sealed_gas_pressure.assign(counts.sealed_gas_blob_count, 0.0);
  outputs->material_velocity.assign(counts.blocking_material_face_count, 0.0);
  outputs->arrays = {
      .pressure = &outputs->pressure.values,
      .velocity_after_pressure = &outputs->velocity.values,
      .blocking_material_velocity_after_pressure = std::span<double>(outputs->material_velocity),
      .sealed_gas_pressure = std::span<double>(outputs->sealed_gas_pressure),
  };
  return outputs;
}

StepSolution SolveEquationInputs(
    EquationScene& scene,
    const EquationInputs& inputs,
    const SolveSettings& settings,
    SolveOutputs& outputs
) {
  PressureBuffers& buffers = *scene.held.buffers;
  const std::expected<PressureEquations, PressureFailure> equations = BuildPressureEquations(inputs, buffers);
  EXPECT_TRUE(equations.has_value());
  if (!equations.has_value()) {
    return {};
  }
  const std::expected<SolveResult, PressureFailure> result =
      SolvePressure(*equations, settings, nullptr, outputs.arrays, buffers);
  EXPECT_TRUE(result.has_value());
  if (!result.has_value()) {
    return {};
  }
  StepSolution solution = {.solved = true, .result = *result, .connection_pieces = {}};
  solution.connection_pieces.reserve(equations->connection_count);
  const PressureArrays& arrays = ToPressureArrays(buffers);
  for (std::uint32_t index = 0; index < equations->connection_count; ++index) {
    solution.connection_pieces.push_back(arrays.connections.data()[index].face_piece_index.value);
  }
  return solution;
}

std::size_t ComputeFacePlaceCount(const grid::StaggeredGrid& staggered_grid) {
  return std::size_t{staggered_grid.counts().cell_blocks} * grid::kFacePlacesPerBlock;
}

void ApplyVelocityBeforePressure(
    EquationScene& scene,
    std::span<const double> carried_velocity,
    const ZFaceVelocity& z_face
) {
  const std::size_t face_place_count = ComputeFacePlaceCount(scene.test_grid.grid);
  for (std::size_t place = 0; place < face_place_count; ++place) {
    const grid::FacePlaceIndex face{static_cast<std::uint32_t>(place)};
    const bool is_z_face = grid::ToAxis(face) == Axis::kZ;
    double face_velocity = 0.0;
    if (!carried_velocity.empty()) {
      face_velocity = carried_velocity[place];
    } else if (is_z_face) {
      face_velocity = z_face.start_velocity;
    }
    if (is_z_face) {
      face_velocity += z_face.gravity_change;
    }
    scene.arrays.velocity_before_pressure.data()[place] = face_velocity;
  }
}

std::vector<double> CopyConnectionVelocity(
    const grid::StaggeredGrid& staggered_grid,
    const SolveOutputs& outputs,
    std::span<const std::uint32_t> connection_pieces
) {
  std::vector<double> copy(ComputeFacePlaceCount(staggered_grid), 0.0);
  for (const std::uint32_t place : connection_pieces) {
    copy[place] = outputs.velocity.values.data()[place];
  }
  return copy;
}

}  // namespace fluidity::pressure
