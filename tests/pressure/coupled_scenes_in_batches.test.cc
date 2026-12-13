#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <vector>

#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_solve.h"
#include "fluidity/pressure/solve_batches.h"
#include "fluidity/pressure/testing/coupling_scene_steps.h"
#include "fluidity/pressure/testing/pressure_scenes.h"
#include "fluidity/pressure/testing/sealed_gas_box_scene.h"
#include "fluidity/pressure/testing/snow_layer_scene.h"

// The two coupled scenes at a cell width of 0.0125 m (16 x 16 x 32 cells, 8 layers of 16 cell blocks), each solved in
// one piece and in batches of 3, 5 and 7 layers, through CompareBatchedWithOnePiece: the tolerance of design 6.
//
// The snow layer is the scene of snow_layer_scenes.test.cc and the heated pocket that of sealed_gas_scenes.test.cc,
// each built by the builders those tests share (pressure/testing/snow_layer_scene.h and sealed_gas_box_scene.h).

namespace fluidity::pressure {
namespace {

// clang-tidy: a test expands one branch for each EXPECT_ macro, so a loop of checks counts as complex.
// NOLINTBEGIN(readability-function-cognitive-complexity)

constexpr double kGravity = kEquationGravity;  // m/s2.
const SolveSettings kDefaultSettings;
constexpr double kSnowStepDuration = 0.01;  // s: the step of the snow layer scene.
constexpr double kSpringStiffness = 475.0;  // N/m, for each face of the layer, as in the one-piece test.
// The acceptance limit of the heated pocket: 1e-12 1/s, as in the one-piece test, so that the rise of 6.5625 Pa is
// reached to 1e-9 relative.
constexpr double kHeatedVolumeErrorRate = 1e-12;

// Builds the equations of `inputs` in the buffers of `scene`, solves them with `settings` into `outputs` and copies out
// what the tolerance compares. Nothing when a stage failed (an EXPECT failure).
std::optional<SolvedScene> SolveSceneInputs(
    EquationScene& scene,
    const EquationInputs& inputs,
    const SolveSettings& settings,
    SolveOutputs& outputs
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
  // The discrete words: the counts of equations, connections and blobs, the class of each blob, the blob of each
  // equation.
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
  for (std::size_t place = 0; place < cell_place_count; ++place) {
    solved.pressure.push_back(outputs.pressure.values.data()[place]);
  }
  for (std::size_t place = 0; place < ComputeFacePlaceCount(staggered_grid); ++place) {
    solved.velocity_after_pressure.push_back(outputs.velocity.values.data()[place]);
  }
  solved.material_velocity_after_pressure = outputs.material_velocity;
  solved.sealed_gas_pressure = outputs.sealed_gas_pressure;
  solved.iteration_count = result->iteration_count;
  return solved;
}

// ---- Water on a snow layer ----

// One step of the water on the layer of 256 faces, from rest, with the layer at no extension: the liquid falls for the
// step, and each face's velocity before pressure is dt (-k x - m_s g) / m_s with x = 0. The solve is the default one,
// in the layout of `loaded_blocks` blocks (0: one piece).
std::optional<SolvedScene> SolveSnowLayerStep(std::uint32_t loaded_blocks) {
  const SnowLayerGeometry layout = BuildSnowLayerGeometry(0.0, kFineSnowLayerGrid);
  std::unique_ptr<EquationScene> scene = BuildSnowLayerScene(layout, kFineSnowLayerGrid, loaded_blocks);
  EXPECT_NE(scene, nullptr);
  if (scene == nullptr) {
    return std::nullopt;
  }
  const double cell_width = kFineSnowLayerGrid.cell_width;
  const double face_mass = kSnowDensity * cell_width * cell_width * cell_width;  // kg: m_s = 300 w^3.
  const grid::StaggeredGrid& staggered_grid = scene->test_grid.grid;
  std::vector<BlockingMaterialFace> faces =
      BuildBlockingMaterialFacesForTest(staggered_grid, scene->geometry, face_mass, 0.0);
  const auto expected_face_count =
      static_cast<std::size_t>(kFineSnowLayerGrid.cell_count.x) * kFineSnowLayerGrid.cell_count.y;
  EXPECT_EQ(faces.size(), expected_face_count);
  std::unique_ptr<SolveOutputs> outputs =
      BuildSolveOutputs(staggered_grid, {.blocking_material_face_count = faces.size()});
  EXPECT_NE(outputs, nullptr);
  if (faces.size() != expected_face_count || outputs == nullptr) {
    return std::nullopt;
  }
  ApplyVelocityBeforePressure(*scene, {}, {.gravity_change = -kGravity * kSnowStepDuration});
  for (BlockingMaterialFace& face : faces) {
    const double acceleration = ((-kSpringStiffness * 0.0) - (face_mass * kGravity)) / face_mass;  // m/s2.
    face.velocity_before_pressure = kSnowStepDuration * acceleration;
  }
  EquationInputs inputs = scene->inputs();
  inputs.geometry.step_duration = kSnowStepDuration;
  inputs.blocking_material_faces = faces;
  return SolveSceneInputs(*scene, inputs, kDefaultSettings, *outputs);
}

// The water on the snow layer at a cell width of 0.0125 m: the 256 material velocities, and the pressure and the
// water's velocity, of the solve in batches are within the bound of design 6 of the solve in one piece.
TEST(SolvePressureInBatches, WaterOnSnowLayer_WithinTolerance) {
  const std::optional<SolvedScene> one_piece = SolveSnowLayerStep(0);
  ASSERT_TRUE(one_piece.has_value());
  EXPECT_EQ(one_piece->material_velocity_after_pressure.size(), 256U);
  const SnowLayerGeometry layout = BuildSnowLayerGeometry(0.0, kFineSnowLayerGrid);
  const std::unique_ptr<EquationScene> scene = BuildSnowLayerScene(layout, kFineSnowLayerGrid);
  ASSERT_NE(scene, nullptr);
  CompareBatchedWithOnePiece(
      SolveSnowLayerStep,
      CountBlocksInLargestLayer(scene->test_grid.grid),
      {
          .max_volume_error_rate = kDefaultSettings.max_volume_error_rate,
          .cell_width = kFineSnowLayerGrid.cell_width,
          .face_density = kEquationDensity,
          .pressure_distance = kFineSnowLayerGrid.cell_width,
          .step_duration = kSnowStepDuration,
      }
  );
}

// ---- A heated pocket across batches ----

// The most that the heated pocket's rise may differ from 6.5625 Pa, relative.
constexpr double kRiseRelativeTolerance = 1e-9;

// One solve of the heated pocket at a cell width of 0.0125 m, from water at rest in the layout of `loaded_blocks`
// blocks (0: one piece), at the acceptance limit kHeatedVolumeErrorRate. In batches it checks that the blob's cells lie
// in several batches, from `batches.range(b)`, and the rise of the blob's pressure against 6.5625 Pa.
std::optional<SolvedScene> SolveHeatedPocket(std::uint32_t loaded_blocks) {
  const HeatedPocket pocket = BuildHeatedPocket();
  std::unique_ptr<GasScene> gas_scene =
      BuildGasScene(pocket.layout, kFineHeatedCellWidth, kFineHeatedCellCount, loaded_blocks);
  EXPECT_NE(gas_scene, nullptr);
  if (gas_scene == nullptr) {
    return std::nullopt;
  }
  const GasCells& gas = *gas_scene->gas;
  EXPECT_EQ(gas.cell_places.size(), 4096U);
  EquationScene& scene = *gas_scene->scene;
  const grid::StaggeredGrid& staggered_grid = scene.test_grid.grid;
  if (loaded_blocks > 0) {
    const SolveBatches* batches = FindSolveBatches(*scene.held.buffers);
    EXPECT_NE(batches, nullptr);
    if (batches == nullptr) {
      return std::nullopt;
    }
    // The batches whose range holds a cell of the gas: a cell place belongs to block place / 64.
    std::set<std::uint32_t> batches_with_gas;
    for (const std::uint32_t place : gas.cell_places) {
      const std::uint32_t block = place / grid::kCellPlacesPerBlock;
      for (std::uint32_t batch = 0; batch < batches->batch_count(); ++batch) {
        const grid::CellBlockRange range = batches->range(batch);
        if (block >= range.first_block && block < range.first_block + range.block_count) {
          batches_with_gas.insert(batch);
        }
      }
    }
    // The loaded piece of 3 layers cuts the grid into 8 batches of one layer; the gas fills the top 4 layers, so the
    // blob lies in 4 batches. The larger pieces hold the blob in fewer batches.
    if (loaded_blocks == 3U * 16U) {
      EXPECT_EQ(batches->batch_count(), 8U);
      EXPECT_EQ(batches_with_gas.size(), 4U);
    }
  }
  std::unique_ptr<SolveOutputs> outputs = BuildSolveOutputs(staggered_grid, {.sealed_gas_blob_count = 1});
  EXPECT_NE(outputs, nullptr);
  if (outputs == nullptr) {
    return std::nullopt;
  }
  const SealedGasBlob blob = BuildHeatedPocketBlob(pocket, gas);
  ApplyVelocityBeforePressure(scene, {}, {.gravity_change = -kGravity * kHeatedStepDuration});
  EquationInputs inputs = scene.inputs();
  inputs.geometry.step_duration = kHeatedStepDuration;
  inputs.sealed_gas_blobs = std::span<const SealedGasBlob>(&blob, 1);
  inputs.sealed_gas_blob_of_cell = &gas.blob_of_cell.values;
  inputs.gas_pressure_above_background = &gas.pressure_above_background.values;
  const SolveSettings settings = {.max_volume_error_rate = kHeatedVolumeErrorRate};
  std::optional<SolvedScene> solved = SolveSceneInputs(scene, inputs, settings, *outputs);
  if (solved.has_value()) {
    EXPECT_EQ(solved->sealed_gas_pressure.size(), 1U);
    if (solved->sealed_gas_pressure.size() == 1U) {
      EXPECT_NEAR(
          solved->sealed_gas_pressure[0],
          pocket.heated_pressure,
          kRiseRelativeTolerance * pocket.heated_pressure
      ) << "loaded blocks "
        << loaded_blocks;
    }
  }
  return solved;
}

// The heated pocket at a cell width of 0.0125 m, whose blob lies over four layers of cell blocks (so over four batches
// when a batch is one layer): the pressure of the blob, the water's pressure and its velocity, in batches, are within
// the bound of design 6 of the solve in one piece, and the blob's pressure is the rise of 6.5625 Pa to 1e-9 relative in
// every layout.
TEST(SolvePressureInBatches, SealedGasAcrossBatches_WithinTolerance) {
  const HeatedPocket pocket = BuildHeatedPocket();
  EXPECT_DOUBLE_EQ(pocket.heated_pressure, 6.5625);
  const std::unique_ptr<GasScene> gas_scene = BuildGasScene(pocket.layout, kFineHeatedCellWidth, kFineHeatedCellCount);
  ASSERT_NE(gas_scene, nullptr);
  CompareBatchedWithOnePiece(
      SolveHeatedPocket,
      CountBlocksInLargestLayer(gas_scene->scene->test_grid.grid),
      {
          .max_volume_error_rate = kHeatedVolumeErrorRate,
          .cell_width = kFineHeatedCellWidth,
          .face_density = kEquationDensity,
          .pressure_distance = kFineHeatedCellWidth,
          .step_duration = kHeatedStepDuration,
      }
  );
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::pressure
