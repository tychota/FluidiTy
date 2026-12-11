#include "fluidity/pressure/testing/coupling_scene_steps.h"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <span>
#include <utility>
#include <vector>

#include "fluidity/base/axis.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_solve.h"
#include "fluidity/pressure/testing/held_values.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {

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
