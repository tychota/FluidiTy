#include "fluidity/pressure/testing/scene_runs.h"

#include <bit>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/pressure/air_pockets.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_solve.h"
#include "fluidity/pressure/testing/blob_scenes.h"
#include "fluidity/pressure/testing/drop_scenes.h"
#include "fluidity/pressure/testing/gas_and_layer_scenes.h"
#include "fluidity/pressure/testing/held_values.h"
#include "fluidity/pressure/testing/layered_step_scenes.h"
#include "fluidity/pressure/testing/material_boundary_scenes.h"
#include "fluidity/pressure/testing/one_piece_scenes.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

using GridBuilder = std::function<std::expected<grid::TestGrid, grid::GridFailure>(RunOn)>;

constexpr std::size_t kPocketStorageCount = 8;  // Pockets the list of FindAirPockets has room for.
constexpr Vec3 kGridOrigin = {.x = 0.0, .y = 0.0, .z = 0.0};

// The builder of a grid of one size level: `cell_counts` cells of `cell_width` m from the origin.
GridBuilder BuildBoxGridBuilder(double cell_width, grid::CellCoord cell_counts) {
  return [cell_width, cell_counts](RunOn run_on) {
    return BuildBoxGrid(run_on, kGridOrigin, cell_width, cell_counts);
  };
}

// The builder of the grid of a drop of `radius_in_cells` cell widths.
GridBuilder BuildDropGridBuilder(std::int32_t radius_in_cells) {
  const std::int32_t cell_count = ComputeDropCellCount(radius_in_cells);
  return BuildBoxGridBuilder(kDropCellWidth, {.x = cell_count, .y = cell_count, .z = cell_count});
}

// The builder of the two-level grid of the column: cells of 0.2 m below z 0.4 m and of 0.1 m above it.
GridBuilder BuildTwoSizeLevelColumnGridBuilder() {
  return [](RunOn run_on) {
    const contact::DomainBox small_cells = {
        .low_corner = {.x = 0.0, .y = 0.0, .z = 0.4},
        .high_corner = {.x = 0.4, .y = 0.4, .z = 0.6},
    };
    return BuildTwoLevelGrid(run_on, kGridOrigin, kColumnCellWidth, {.x = 2, .y = 2, .z = 3}, small_cells);
  };
}

// The spec of a column scene.
SceneRunSpec BuildColumnSpec(const std::string& name, ColumnLayout layout, double surface_height) {
  return {
      .name = name,
      .build_scene =
          [layout, surface_height] {
            return BuildColumnScene(layout, surface_height);
          },
      .build_grid = layout == ColumnLayout::kUniform ? BuildBoxGridBuilder(kColumnCellWidth, {.x = 4, .y = 4, .z = 6})
                                                     : BuildTwoSizeLevelColumnGridBuilder(),
      .gas_pressure = std::nullopt,
  };
}

// The spec of a scene of the layered box on one size level, then the box with a boundary of the steps' formula.
SceneRunSpec BuildStepsBoxSpec(const std::string& name, const BoundaryPlace& place, const LiquidDensities& densities) {
  return {
      .name = name,
      .build_scene =
          [place, densities] {
            std::unique_ptr<EquationScene> scene = BuildLayeredStepsBoxScene();
            if (scene == nullptr || !BuildBoundaryFieldsAndList(*scene, place, densities)) {
              return std::unique_ptr<EquationScene>();
            }
            ApplyGravityToLayeredStepsVelocity(*scene);
            return scene;
          },
      .build_grid = BuildLayeredBoxGrid,
      .gas_pressure = std::nullopt,
  };
}

// The spec of a scene that `build_scene` makes with the content of every liquid cell changed to gas in the snapshot
// (Task 50: gas content is solved as liquid content, so the equations are the same as for the unchanged scene).
SceneRunSpec BuildGasContentSpec(
    const std::string& name,
    std::unique_ptr<EquationScene> (*build_liquid_scene)(),
    const GridBuilder& build_grid
) {
  return {
      .name = name,
      .build_scene =
          [build_liquid_scene] {
            std::unique_ptr<EquationScene> scene = build_liquid_scene();
            if (scene == nullptr) {
              return std::unique_ptr<EquationScene>();
            }
            PressureArrays& arrays = ToPressureArrays(*scene->held.buffers);
            const std::size_t cell_place_count =
                std::size_t{scene->test_grid.grid.counts().cell_blocks} * grid::kCellPlacesPerBlock;
            for (std::size_t place = 0; place < cell_place_count; ++place) {
              CellGeometry& cell = arrays.cell_geometry.data()[place];
              if (cell.content == CellContent::kLiquid) {
                cell.content = CellContent::kGas;
              }
            }
            return scene;
          },
      .build_grid = build_grid,
      .gas_pressure = std::nullopt,
  };
}

// The words of a double array: the bits of each value.
void ApplyBitsToWords(std::vector<std::uint64_t>& words, const std::vector<double>& values) {
  for (const double value : values) {
    words.push_back(std::bit_cast<std::uint64_t>(value));
  }
}

}  // namespace

std::vector<SceneRunSpec> BuildSceneRunSpecs() {
  std::vector<SceneRunSpec> runs;
  runs.push_back(BuildColumnSpec(
      "hydrostatic column, one size level, surface in the lower half of a cell",
      ColumnLayout::kUniform,
      0.43
  ));
  runs.push_back(
      BuildColumnSpec("hydrostatic column, one size level, surface in the next cell", ColumnLayout::kUniform, 0.53)
  );
  runs.push_back(BuildColumnSpec(
      "hydrostatic column, two size levels, surface in the lower half of a cell",
      ColumnLayout::kTwoLevel,
      0.43
  ));
  runs.push_back(
      BuildColumnSpec("hydrostatic column, two size levels, surface in the next cell", ColumnLayout::kTwoLevel, 0.53)
  );
  runs.push_back({
      .name = "driven solid, swept volume",
      .build_scene = BuildDrivenSolidScene,
      .build_grid = BuildBoxGridBuilder(kColumnCellWidth, {.x = 8, .y = 4, .z = 4}),
      .gas_pressure = std::nullopt,
  });
  runs.push_back({
      .name = "static drop, 8 widths radius",
      .build_scene =
          [] {
            return BuildDropScene(8);
          },
      .build_grid = BuildDropGridBuilder(8),
      .gas_pressure = std::nullopt,
  });
  runs.push_back({
      .name = "static drop, 16 widths radius",
      .build_scene =
          [] {
            return BuildDropScene(16);
          },
      .build_grid = BuildDropGridBuilder(16),
      .gas_pressure = std::nullopt,
  });
  runs.push_back({
      .name = "two drops one width apart",
      .build_scene =
          [] {
            return BuildTwoDropScene({.radius_in_cells = 8, .separation_in_cells = 1});
          },
      .build_grid = BuildBoxGridBuilder(
          kDropCellWidth,
          ComputeTwoDropCellCounts({.radius_in_cells = 8, .separation_in_cells = 1})
      ),
      .gas_pressure = std::nullopt,
  });
  runs.push_back({
      .name = "static drop from particles on the lattice, known open",
      .build_scene =
          [] {
            return BuildDropFromParticlesScene(8, {});
          },
      .build_grid = BuildDropGridBuilder(8),
      .gas_pressure = std::nullopt,
  });
  runs.push_back({
      .name = "static drop from jittered particles, known open",
      .build_scene =
          [] {
            return BuildDropFromParticlesScene(
                8,
                {.amplitude_in_cell_widths = kParticleJitterInCellWidths, .seed = kParticleJitterSeed}
            );
          },
      .build_grid = BuildDropGridBuilder(8),
      .gas_pressure = std::nullopt,
  });
  runs.push_back({
      .name = "sealed container moved as one",
      .build_scene = BuildSealedBoxScene,
      .build_grid = BuildBoxGridBuilder(kBlobCellWidth, {.x = 4, .y = 4, .z = 4}),
      .gas_pressure = std::nullopt,
  });
  runs.push_back({
      .name = "two blobs, chamber on high x",
      .build_scene =
          [] {
            return BuildTwoBlobScene(ChamberSide::kHighX);
          },
      .build_grid = BuildBoxGridBuilder(kBlobCellWidth, {.x = 8, .y = 4, .z = 4}),
      .gas_pressure = std::nullopt,
  });
  runs.push_back({
      .name = "two blobs, chamber on low x",
      .build_scene =
          [] {
            return BuildTwoBlobScene(ChamberSide::kLowX);
          },
      .build_grid = BuildBoxGridBuilder(kBlobCellWidth, {.x = 8, .y = 4, .z = 4}),
      .gas_pressure = std::nullopt,
  });
  for (const double gas_pressure : {100.0, 150.0, 200.0, 225.0}) {
    runs.push_back({
        .name = "gas box, committed gas pressure " + std::to_string(static_cast<int>(gas_pressure)) + " Pa",
        .build_scene = BuildGasBoxScene,
        .build_grid = BuildBoxGridBuilder(kGasCellWidth, {.x = 4, .y = 4, .z = 6}),
        .gas_pressure = gas_pressure,
    });
  }
  runs.push_back({
      .name = "two liquids at rest, one size level",
      .build_scene = BuildLayeredBoxScene,
      .build_grid = BuildLayeredBoxGrid,
      .gas_pressure = std::nullopt,
  });
  runs.push_back({
      .name = "two liquids at rest, two size levels",
      .build_scene = BuildLayeredTwoSizeLevelScene,
      .build_grid = BuildLayeredTwoSizeLevelGrid,
      .gas_pressure = std::nullopt,
  });
  runs.push_back({
      .name = "two liquids from particles, one size level",
      .build_scene =
          [] {
            return BuildTwoLiquidParticleScene(BuildLayeredBoxGrid(RunOn::kCpu), 1);
          },
      .build_grid = BuildLayeredBoxGrid,
      .gas_pressure = std::nullopt,
  });
  runs.push_back({
      .name = "two liquids from particles, two size levels",
      .build_scene =
          [] {
            return BuildTwoLiquidParticleScene(BuildLayeredTwoSizeLevelGrid(RunOn::kCpu), 2);
          },
      .build_grid = BuildLayeredTwoSizeLevelGrid,
      .gas_pressure = std::nullopt,
  });
  runs.push_back(BuildStepsBoxSpec(
      "flat layers, first step",
      BuildFlatBoundary(kStepsRestHeight),
      {.low = kLayeredWaterDensity, .high = kLayeredOilDensity}
  ));
  runs.push_back(BuildStepsBoxSpec(
      "bump under the lighter layer, first step",
      BuildBumpBoundary(0.1 * kStepsCellWidth),
      {.low = kLayeredWaterDensity, .high = kLayeredOilDensity}
  ));
  runs.push_back(BuildStepsBoxSpec(
      "bump under the heavier layer, first step",
      BuildBumpBoundary(0.1 * kStepsCellWidth),
      {.low = kLayeredOilDensity, .high = kLayeredWaterDensity}
  ));
  runs.push_back({
      .name = "oil drop in water, no gravity",
      .build_scene =
          [] {
            return BuildOilDropScene(1.0);
          },
      .build_grid = BuildDropBoxGrid,
      .gas_pressure = std::nullopt,
  });
  runs.push_back({
      .name = "oil drop in water, jump reversed",
      .build_scene =
          [] {
            return BuildOilDropScene(-1.0);
          },
      .build_grid = BuildDropBoxGrid,
      .gas_pressure = std::nullopt,
  });
  runs.push_back(BuildGasContentSpec(
      "gas box, cells of content gas",
      BuildGasBoxScene,
      BuildBoxGridBuilder(kGasCellWidth, {.x = 4, .y = 4, .z = 6})
  ));
  runs.push_back(BuildGasContentSpec(
      "two liquids at rest, two size levels, cells of content gas",
      BuildLayeredTwoSizeLevelScene,
      BuildLayeredTwoSizeLevelGrid
  ));
  return runs;
}

std::unique_ptr<SceneRun> BuildSceneRun(const SceneRunSpec& spec) {
  auto run = std::make_unique<SceneRun>();
  run->scene = spec.build_scene();
  if (run->scene == nullptr) {
    return nullptr;
  }
  EquationScene& scene = *run->scene;
  const grid::StaggeredGrid& staggered_grid = scene.test_grid.grid;
  if (spec.gas_pressure.has_value()) {
    run->gas = BuildGasArrays(scene, *spec.gas_pressure);
    if (!run->gas.has_value()) {
      return nullptr;
    }
  }
  auto edge = BuildHeldFaceValues<std::uint8_t>(staggered_grid, std::uint8_t{1});
  auto pocket_of_cell = BuildHeldCellValues<std::uint32_t>(staggered_grid, kNoAirPocket);
  if (!edge.has_value() || !pocket_of_cell.has_value()) {
    return nullptr;
  }
  run->edge_is_open_to_sky = std::move(*edge);
  run->pocket_of_cell = std::move(*pocket_of_cell);
  run->pocket_storage.resize(kPocketStorageCount);

  const AirPocketSettings pocket_settings;
  const AirPocketInputs pocket_inputs = {
      .grid = &staggered_grid,
      .blocks = staggered_grid.all_blocks(),
      .geometry = scene.geometry,
      .committed = nullptr,
      .grid_edge_is_open_to_sky = &run->edge_is_open_to_sky.values,
      .holds_tracked_gas = run->gas.has_value() ? &run->gas->holds_tracked_gas.values : nullptr,
      .settings = pocket_settings,
      .lightest_density = kEquationDensity,
  };
  const AirPocketArrays pocket_outputs = {
      .pocket_of_cell = &run->pocket_of_cell.values,
      .pocket_storage = std::span<AirPocket>(run->pocket_storage),
  };
  const std::expected<AirPockets, PressureFailure> pockets =
      FindAirPockets(pocket_inputs, pocket_outputs, *scene.held.buffers);
  if (!pockets.has_value()) {
    return nullptr;
  }
  run->pockets = *pockets;
  run->inputs = scene.inputs();
  run->inputs.air_pockets = &run->pockets;
  if (run->gas.has_value()) {
    run->inputs.gas_pressure_above_atmosphere = &run->gas->pressure_above_atmosphere.values;
    run->inputs.holds_tracked_gas = &run->gas->holds_tracked_gas.values;
  }
  return run;
}

SolvedFields SolveSceneRunOnCpu(SceneRun& run) {
  SolvedFields fields;
  const grid::StaggeredGrid& staggered_grid = run.scene->test_grid.grid;
  PressureBuffers& buffers = *run.scene->held.buffers;
  auto pressure = BuildHeldCellValues<double>(staggered_grid, kUnwrittenPressure);
  auto velocity = BuildHeldFaceValues<double>(staggered_grid, kUnwrittenVelocity);
  if (!pressure.has_value() || !velocity.has_value()) {
    fields.failure = PressureFailure{.error = PressureError::kOutOfMemory};
    return fields;
  }
  const std::expected<PressureEquations, PressureFailure> equations = BuildPressureEquations(run.inputs, buffers);
  if (!equations.has_value()) {
    fields.failure = equations.error();
    return fields;
  }
  const SolveSettings settings;
  SolvedArrays outputs = {.pressure = &pressure->values, .velocity_after_pressure = &velocity->values};
  const std::expected<SolveResult, PressureFailure> solved =
      SolvePressure(*equations, settings, nullptr, outputs, buffers);
  if (!solved.has_value()) {
    fields.failure = solved.error();
    return fields;
  }
  fields.result = *solved;
  fields.equation_count = equations->equation_count;
  const std::size_t cell_place_count = std::size_t{staggered_grid.counts().cell_blocks} * grid::kCellPlacesPerBlock;
  const std::size_t face_place_count = std::size_t{staggered_grid.counts().cell_blocks} * grid::kFacePlacesPerBlock;
  fields.pressure.resize(cell_place_count);
  fields.velocity_after_pressure.resize(face_place_count);
  for (std::size_t place = 0; place < cell_place_count; ++place) {
    fields.pressure[place] = pressure->values.data()[place];
  }
  for (std::size_t place = 0; place < face_place_count; ++place) {
    fields.velocity_after_pressure[place] = velocity->values.data()[place];
  }
  for (const PressureBlob& blob : solved->blobs) {
    fields.blob_pressure_offsets.push_back(blob.pressure_offset);
  }
  return fields;
}

std::vector<std::uint64_t> ToSolveWords(const SolvedFields& fields) {
  std::vector<std::uint64_t> words;
  if (!fields.result.has_value()) {
    words.push_back(1);
    if (fields.failure.has_value()) {
      for (const std::uint64_t word : ToFieldWords(*fields.failure)) {
        words.push_back(word);
      }
    }
    return words;
  }
  const SolveResult& result = *fields.result;
  words.push_back(0);
  words.push_back(fields.equation_count);
  words.push_back(static_cast<std::uint64_t>(result.iteration_count));
  words.push_back(static_cast<std::uint64_t>(result.restart_count));
  words.push_back(static_cast<std::uint64_t>(result.ladder_rung_count));
  words.push_back(result.blobs_without_direct_solve);
  words.push_back(std::bit_cast<std::uint64_t>(result.report.max_volume_error_rate));
  words.push_back(result.report.worst_cell_index.value);
  words.push_back(std::bit_cast<std::uint64_t>(result.report.net_volume_change));
  words.push_back(std::bit_cast<std::uint64_t>(result.report.total_volume_change));
  words.push_back(std::bit_cast<std::uint64_t>(result.report.equation_error_norm));
  words.push_back(std::bit_cast<std::uint64_t>(result.report.max_sealed_gas_volume_error_rate));
  ApplyBitsToWords(words, fields.pressure);
  ApplyBitsToWords(words, fields.velocity_after_pressure);
  ApplyBitsToWords(words, fields.blob_pressure_offsets);
  return words;
}

}  // namespace fluidity::pressure
