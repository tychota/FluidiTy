#include "fluidity/pressure/testing/air_pockets_scenes.h"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <memory>
#include <span>
#include <utility>
#include <vector>

#include "fluidity/base/axis.h"
#include "fluidity/base/buffer.h"
#include "fluidity/base/memory_count.h"
#include "fluidity/base/run_memory.h"
#include "fluidity/base/run_on.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/pressure/air_pockets.h"
#include "fluidity/pressure/air_pockets_steps.h"
#include "fluidity/pressure/failure_mapping.h"
#include "fluidity/pressure/geometry_snapshot.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

bool ComputeIsInBox(grid::CellCoord coord, const CellBox& box) {
  return coord.x >= box.x_low && coord.x <= box.x_high && coord.y >= box.y_low && coord.y <= box.y_high
      && coord.z >= box.z_low && coord.z <= box.z_high;
}

bool ComputeIsInAnyBox(grid::CellCoord coord, const AirCells& boxes) {
  return std::ranges::any_of(boxes, [coord](const CellBox& box) {
    return ComputeIsInBox(coord, box);
  });
}

BufferSizes BuildSizesForBlocks(std::uint32_t block_count, std::size_t pocket_storage_size) {
  return {
      .max_cells = block_count * 64,
      .max_face_pieces = block_count * 240,
      .max_corners = block_count * 125,
      .max_air_pockets = static_cast<std::uint32_t>(std::max<std::size_t>(pocket_storage_size, 8)),
      .max_free_solids = 1,
      .max_free_solid_pushes = 64,
      .size_level_count = 1,
  };
}

std::size_t ComputePieceBytes(std::uint32_t room, std::size_t places_per_block, std::size_t value_bytes) {
  return ComputeRunMemoryPieceBytes(std::size_t{room} * places_per_block * value_bytes);
}

// The bytes of the arrays of a scene: the geometry, the sky marks, the tracked gas and the pockets of two try copies.
std::size_t ComputeSceneBytes(std::uint32_t block_count) {
  return ComputePieceBytes(block_count, grid::kCellPlacesPerBlock, sizeof(CellGeometry))
      + ComputePieceBytes(block_count, grid::kFacePlacesPerBlock, sizeof(FacePieceGeometry))
      + ComputePieceBytes(block_count, grid::kFacePlacesPerBlock, sizeof(std::uint8_t))
      + (3 * ComputePieceBytes(block_count, grid::kCellPlacesPerBlock, sizeof(std::uint32_t)));
}

PressureFailure BuildFailureOf(const grid::GridFailure& failure) {
  return ToPressureFailure(failure);
}

PressureFailure BuildFailureOf(BufferError error, std::uint64_t bytes) {
  return ToPressureFailure(error, bytes);
}

std::uint64_t ToWord(double value) {
  return std::bit_cast<std::uint64_t>(value);
}

AirStepSpec BuildStep(AirCells air_cells) {
  AirStepSpec step;
  step.air_cells = std::move(air_cells);
  return step;
}

// The cells of the comb of the comb case: a spine at x = 1, y = 1 from z = 1 to 14, and a tooth along x at every other
// z from 2 to 14, at y = 1. `missing_z` is a z at which the spine has no cell (-1: none).
AirCells BuildCombCells(int missing_z) {
  AirCells cells;
  for (int z = 1; z <= 14; ++z) {
    if (z != missing_z) {
      cells.push_back({.x_low = 1, .x_high = 1, .y_low = 1, .y_high = 1, .z_low = z, .z_high = z});
    }
  }
  for (int z = 2; z <= 14; z += 2) {
    cells.push_back({.x_low = 1, .x_high = 14, .y_low = 1, .y_high = 1, .z_low = z, .z_high = z});
  }
  return cells;
}

// One cell of air at every cell of the 16 x 16 x 16 grid whose coordinates add to an even number: no two touch.
AirCells BuildIsolatedCells() {
  AirCells cells;
  for (int z = 0; z < 16; ++z) {
    for (int y = 0; y < 16; ++y) {
      for (int x = 0; x < 16; ++x) {
        if ((x + y + z) % 2 == 0) {
          cells.push_back({.x_low = x, .x_high = x, .y_low = y, .y_high = y, .z_low = z, .z_high = z});
        }
      }
    }
  }
  return cells;
}

const CellBox kBubbleOf27 = {.x_low = 2, .x_high = 4, .y_low = 2, .y_high = 4, .z_low = 2, .z_high = 4};
const CellBox kBubbleOf64 = {.x_low = 2, .x_high = 5, .y_low = 2, .y_high = 5, .z_low = 2, .z_high = 5};
const CellBox kBubbleOf150 = {.x_low = 1, .x_high = 6, .y_low = 1, .y_high = 5, .z_low = 1, .z_high = 5};
const CellBox kLeftBubbleOf75 = {.x_low = 1, .x_high = 3, .y_low = 1, .y_high = 5, .z_low = 1, .z_high = 5};
const CellBox kRightBubbleOf50 = {.x_low = 5, .x_high = 6, .y_low = 1, .y_high = 5, .z_low = 1, .z_high = 5};
const CellBox kLeftBubbleOf50 = {.x_low = 1, .x_high = 2, .y_low = 1, .y_high = 5, .z_low = 1, .z_high = 5};

// Gives each air cell its own volume below kAirCellVolume: kAirCellVolume x (1 - k x 2^-24), k = place x 37 mod 1,021.
void ApplyUnequalAirVolumes(AirScene& scene) {
  const std::size_t cell_place_count =
      std::size_t{scene.test_grid.grid.counts().cell_blocks} * grid::kCellPlacesPerBlock;
  auto& cells = scene.snapshot_arrays.stored->cells;
  for (std::size_t place = 0; place < cell_place_count; ++place) {
    if (cells.data()[place].content == CellContent::kAir) {
      const double volume_step = static_cast<double>((place * 37) % 1021) * 0x1p-24;
      cells.data()[place].air_volume = kAirCellVolume * (1.0 - volume_step);
    }
  }
}

}  // namespace

std::unique_ptr<AirScene> BuildAirScene(grid::CellCoord cell_count, std::size_t pocket_storage_size) {
  auto test_grid = BuildBoxGrid(RunOn::kCpu, {}, kAirCellWidth, cell_count);
  if (!test_grid.has_value()) {
    return nullptr;
  }
  return BuildAirSceneOnGrid(std::move(*test_grid), cell_count, pocket_storage_size);
}

std::unique_ptr<AirScene>
BuildAirSceneOnGrid(grid::TestGrid test_grid, grid::CellCoord cell_count, std::size_t pocket_storage_size) {
  const std::uint32_t block_count = test_grid.grid.counts().cell_blocks;
  std::expected<RunMemory, BufferError> block = BuildRunMemory(RunOn::kCpu, ComputeSceneBytes(block_count));
  if (!block.has_value()) {
    return nullptr;
  }
  auto run_memory = std::make_unique<RunMemory>(std::move(*block));
  auto snapshot = BuildEmptySnapshot(test_grid.grid, kAirStepDuration, kAirStepTry);
  auto sky = grid::BuildFaceValues<std::uint8_t>(test_grid.grid, *run_memory);
  auto gas = grid::BuildCellValues<std::uint8_t>(test_grid.grid, *run_memory);
  auto first = grid::BuildCellValues<std::uint32_t>(test_grid.grid, *run_memory);
  auto second = grid::BuildCellValues<std::uint32_t>(test_grid.grid, *run_memory);
  auto held = BuildHeldPressureBuffers(BuildSizesForBlocks(block_count, pocket_storage_size), RunOn::kCpu);
  if (!snapshot.has_value() || !sky.has_value() || !gas.has_value() || !first.has_value() || !second.has_value()
      || !held.has_value()) {
    return nullptr;
  }
  auto scene = std::make_unique<AirScene>(AirScene{
      .test_grid = std::move(test_grid),
      .run_memory = std::move(run_memory),
      .snapshot_arrays = std::move(*snapshot),
      .grid_edge_is_open_to_sky = std::move(*sky),
      .holds_tracked_gas = std::move(*gas),
      .first_copies =
          {.pocket_of_cell = std::move(*first), .pocket_storage = std::vector<AirPocket>(pocket_storage_size)},
      .second_copies =
          {.pocket_of_cell = std::move(*second), .pocket_storage = std::vector<AirPocket>(pocket_storage_size)},
      .held = std::move(*held),
      .cell_count = cell_count,
      .has_gas = false,
      .settings = {.atmosphere_pressure = kAirAtmosphere, .heat_ratio = kAirHeatRatio, .min_radius_in_cells = 2.0},
      .lightest_density = kAirLightestDensity,
  });
  const std::size_t cell_place_count = std::size_t{block_count} * grid::kCellPlacesPerBlock;
  for (std::size_t place = 0; place < cell_place_count; ++place) {
    scene->holds_tracked_gas.data()[place] = 0;
  }
  const std::size_t face_place_count = std::size_t{block_count} * grid::kFacePlacesPerBlock;
  for (std::size_t place = 0; place < face_place_count; ++place) {
    scene->grid_edge_is_open_to_sky.data()[place] = 0;
  }
  return scene;
}

std::uint32_t ToCellPlace(const AirScene& scene, grid::CellCoord coord) {
  const grid::GridTables tables = scene.test_grid.grid.tables(RunOn::kCpu);
  return grid::FindCellPlace(tables, grid::ToCellId(grid::SizeLevel{0}, coord)).value;
}

void WriteGeometry(AirScene& scene, const AirCells& air_cells) {
  const grid::GridTables tables = scene.test_grid.grid.tables(RunOn::kCpu);
  auto& cells = scene.snapshot_arrays.stored->cells;
  auto& face_pieces = scene.snapshot_arrays.stored->face_pieces;
  const std::uint32_t cell_place_count = tables.block_count * static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
  for (std::uint32_t place = 0; place < cell_place_count; ++place) {
    if (tables.cell_states[place] != grid::CellState::kActive) {
      cells.data()[place] = CellGeometry{.content = CellContent::kSolid};
      continue;
    }
    const grid::CellCoord coord = grid::ToCellCoord(grid::ToCellId(tables, {.value = place}));
    if (ComputeIsInAnyBox(coord, air_cells)) {
      cells.data()[place] = {
          .air_volume = kAirCellVolume,
          .open_volume = kAirCellVolume,
          .content = CellContent::kAir,
      };
    } else {
      cells.data()[place] = {
          .filled_volume = kAirCellVolume,
          .open_volume = kAirCellVolume,
          .content = CellContent::kLiquid,
      };
    }
  }
  const std::uint32_t face_place_count = tables.block_count * static_cast<std::uint32_t>(grid::kFacePlacesPerBlock);
  for (std::uint32_t place = 0; place < face_place_count; ++place) {
    face_pieces.data()[place] = FacePieceGeometry{};
    if (tables.face_piece_kinds[place] == grid::FacePieceKind::kNotAPiece) {
      continue;
    }
    const grid::CellPlaceIndex cell_low = grid::FindCellLow(tables, {.value = place});
    const grid::CellPlaceIndex cell_high = grid::FindCellHigh(tables, {.value = place});
    const bool is_low_air =
        cell_low.value == grid::kNoIndex || cells.data()[cell_low.value].content == CellContent::kAir;
    const bool is_high_air =
        cell_high.value == grid::kNoIndex || cells.data()[cell_high.value].content == CellContent::kAir;
    const double area = kAirCellWidth * kAirCellWidth;
    face_pieces.data()[place] = {
        .open_area = area,
        .air_open_area = (is_low_air && is_high_air) ? area : 0.0,
    };
  }
  scene.snapshot_arrays.stored->arrays_step_try = kAirStepTry;
}

void ApplySkyMarkOnTop(AirScene& scene) {
  const grid::GridTables tables = scene.test_grid.grid.tables(RunOn::kCpu);
  const std::uint32_t face_place_count = tables.block_count * static_cast<std::uint32_t>(grid::kFacePlacesPerBlock);
  for (std::uint32_t place = 0; place < face_place_count; ++place) {
    const bool is_top = tables.face_piece_kinds[place] == grid::FacePieceKind::kGridEdgeHigh
        && grid::ToAxis({.value = place}) == Axis::kZ;
    scene.grid_edge_is_open_to_sky.data()[place] = is_top ? 1 : 0;
  }
}

void ApplyTrackedGas(AirScene& scene, grid::CellCoord coord) {
  scene.holds_tracked_gas.data()[ToCellPlace(scene, coord)] = 1;
  scene.has_gas = true;
}

AirPocketInputs BuildInputs(const AirScene& scene, const AirPockets* committed) {
  return {
      .grid = &scene.test_grid.grid,
      .blocks = scene.test_grid.grid.all_blocks(),
      .geometry = scene.snapshot_arrays.snapshot(),
      .committed = committed,
      .grid_edge_is_open_to_sky = &scene.grid_edge_is_open_to_sky,
      .holds_tracked_gas = scene.has_gas ? &scene.holds_tracked_gas : nullptr,
      .settings = scene.settings,
      .lightest_density = scene.lightest_density,
  };
}

AirPocketArrays BuildOutputs(TryCopies& copies) {
  return {.pocket_of_cell = &copies.pocket_of_cell, .pocket_storage = std::span<AirPocket>(copies.pocket_storage)};
}

std::expected<AirPockets, PressureFailure>
FindInScene(AirScene& scene, TryCopies& copies, const AirPockets* committed) {
  return FindAirPockets(BuildInputs(scene, committed), BuildOutputs(copies), *scene.held.buffers);
}

AirPocketCall BuildAirPocketCall(const AirScene& scene) {
  const grid::StaggeredGrid& staggered_grid = scene.test_grid.grid;
  return {
      .tables = staggered_grid.tables(RunOn::kCpu),
      .cells = scene.snapshot_arrays.stored->cells.data(),
      .face_pieces = scene.snapshot_arrays.stored->face_pieces.data(),
      .grid_edge_is_open_to_sky = scene.grid_edge_is_open_to_sky.data(),
      .holds_tracked_gas = scene.has_gas ? scene.holds_tracked_gas.data() : nullptr,
      .cell_place_count = staggered_grid.counts().cell_blocks * static_cast<std::uint32_t>(grid::kCellPlacesPerBlock),
      .face_place_count = staggered_grid.counts().cell_blocks * static_cast<std::uint32_t>(grid::kFacePlacesPerBlock),
  };
}

std::vector<AirCase> BuildAirCases() {
  std::vector<AirCase> cases;
  cases.push_back({.name = "ClosedBubble", .steps = {BuildStep({kBubbleOf27})}});
  cases.push_back({.name = "ResolvedBubble", .steps = {BuildStep({kBubbleOf64})}});
  AirStepSpec under_top = BuildStep({{.x_low = 2, .x_high = 4, .y_low = 2, .y_high = 4, .z_low = 5, .z_high = 7}});
  under_top.has_sky_on_top = true;
  cases.push_back({.name = "BubbleUnderOpenTop", .steps = {under_top}});
  cases.push_back({
      .name = "BubbleBesideMissingBlock",
      .steps = {BuildStep({{.x_low = 0, .x_high = 2, .y_low = 2, .y_high = 4, .z_low = 2, .z_high = 4}})},
  });
  AirStepSpec vented_and_enclosed = BuildStep({
      {.x_low = 0, .x_high = 0, .y_low = 3, .y_high = 3, .z_low = 3, .z_high = 7},
      {.x_low = 5, .x_high = 6, .y_low = 5, .y_high = 6, .z_low = 1, .z_high = 2},
  });
  vented_and_enclosed.has_sky_on_top = true;
  cases.push_back({.name = "VentedAndEnclosedPockets", .steps = {vented_and_enclosed}});
  cases.push_back(
      {.name = "SplitBubble", .steps = {BuildStep({kBubbleOf150}), BuildStep({kLeftBubbleOf75, kRightBubbleOf50})}}
  );
  cases.push_back(
      {.name = "MergedBubbles", .steps = {BuildStep({kLeftBubbleOf75, kRightBubbleOf50}), BuildStep({kBubbleOf150})}}
  );
  cases.push_back({
      .name = "MergedBubblesOfEqualOverlap",
      .steps =
          {BuildStep({kRightBubbleOf50}), BuildStep({kLeftBubbleOf50, kRightBubbleOf50}), BuildStep({kBubbleOf150})},
  });
  cases.push_back({
      .name = "RingAcrossBlocks",
      .steps = {
          BuildStep({
              {.x_low = 1, .x_high = 6, .y_low = 1, .y_high = 1, .z_low = 1, .z_high = 1},
              {.x_low = 6, .x_high = 6, .y_low = 1, .y_high = 6, .z_low = 1, .z_high = 1},
              {.x_low = 1, .x_high = 6, .y_low = 6, .y_high = 6, .z_low = 1, .z_high = 1},
              {.x_low = 1, .x_high = 1, .y_low = 1, .y_high = 6, .z_low = 1, .z_high = 1},
          }),
      },
  });
  AirStepSpec rising = BuildStep({{.x_low = 2, .x_high = 5, .y_low = 2, .y_high = 5, .z_low = 2, .z_high = 7}});
  AirStepSpec resting = BuildStep({kBubbleOf64});
  resting.has_sky_on_top = true;
  rising.has_sky_on_top = true;
  cases.push_back({.name = "TrackedGasReachesVent", .steps = {resting, rising}});
  cases.push_back({
      .name = "TrackedGasInSmallPocket",
      .steps = {
          BuildStep({kBubbleOf64}),
          BuildStep({{.x_low = 3, .x_high = 4, .y_low = 3, .y_high = 4, .z_low = 3, .z_high = 4}}),
      },
  });
  cases.push_back({
      .name = "TrackedGasWithNoPocketLeft",
      .steps = {
          BuildStep({kBubbleOf64}),
          BuildStep({{.x_low = 0, .x_high = 0, .y_low = 6, .y_high = 6, .z_low = 6, .z_high = 6}}),
      },
  });
  AirStepSpec gas_cell = BuildStep({{.x_low = 1, .x_high = 5, .y_low = 3, .y_high = 3, .z_low = 3, .z_high = 3}});
  gas_cell.tracked_gas_cells.push_back({.x = 3, .y = 3, .z = 3});
  cases.push_back({.name = "TrackedGasCells", .steps = {gas_cell}});
  // A column of air 4 x 4 cells wide through 16 layers of cell blocks, then split by a layer of liquid.
  cases.push_back({
      .name = "TallColumn",
      .cell_count = {.x = 8, .y = 8, .z = 64},
      .steps =
          {
              BuildStep({{.x_low = 2, .x_high = 5, .y_low = 2, .y_high = 5, .z_low = 1, .z_high = 60}}),
              BuildStep({
                  {.x_low = 2, .x_high = 5, .y_low = 2, .y_high = 5, .z_low = 1, .z_high = 30},
                  {.x_low = 2, .x_high = 5, .y_low = 2, .y_high = 5, .z_low = 32, .z_high = 60},
              }),
          },
      .has_pocket_in_several_thread_blocks = true,
  });
  // A comb of air in a 16 x 16 x 16 grid of 64 cell blocks, touching 16 of them, then a break in its spine that splits
  // it in two.
  cases.push_back({
      .name = "Comb",
      .cell_count = {.x = 16, .y = 16, .z = 16},
      .steps = {BuildStep(BuildCombCells(-1)), BuildStep(BuildCombCells(7))},
      .has_pocket_in_several_thread_blocks = true,
  });
  // Bubbles that split and merge, every air cell with its own volume: the volumes of the pockets and the overlaps of
  // the history add cells of unequal volume, so a sum in the order of the threads gives other bits.
  AirStepSpec unequal_whole = BuildStep({kBubbleOf150});
  AirStepSpec unequal_split = BuildStep({kLeftBubbleOf75, kRightBubbleOf50});
  unequal_whole.has_unequal_air_volumes = true;
  unequal_split.has_unequal_air_volumes = true;
  cases.push_back({.name = "UnequalVolumes", .steps = {unequal_whole, unequal_split, unequal_whole}});
  cases.push_back({
      .name = "IsolatedCells",
      .cell_count = {.x = 16, .y = 16, .z = 16},
      .pocket_storage_size = 2048,
      .steps = {BuildStep(BuildIsolatedCells())},
      .has_many_pockets = true,
  });
  return cases;
}

std::vector<AirCase> BuildFailingAirCases() {
  std::vector<AirCase> cases;
  cases.push_back({
      .name = "TrackedGasReachesFrontier",
      .steps = {
          BuildStep({kBubbleOf64}),
          BuildStep({{.x_low = 0, .x_high = 5, .y_low = 2, .y_high = 5, .z_low = 2, .z_high = 5}}),
      },
  });
  cases.push_back({.name = "StepLongerThanPocketLimit", .step_duration = 0.01, .steps = {BuildStep({kBubbleOf64})}});
  cases.push_back({
      .name = "MorePocketsThanStorage",
      .pocket_storage_size = 1,
      .steps = {
          BuildStep({
              {.x_low = 1, .x_high = 2, .y_low = 1, .y_high = 2, .z_low = 1, .z_high = 2},
              {.x_low = 5, .x_high = 6, .y_low = 5, .y_high = 6, .z_low = 5, .z_high = 6},
          }),
      },
  });
  // Two cells with a volume that is not finite, in two pockets of the many of the grid: the failure is the first
  // pocket's, whichever thread finds its volume last.
  AirStepSpec many = BuildStep(BuildIsolatedCells());
  many.not_finite_volume_cells = {{.x = 3, .y = 3, .z = 2}, {.x = 14, .y = 1, .z = 1}};
  cases.push_back({
      .name = "VolumeNotFinite",
      .cell_count = {.x = 16, .y = 16, .z = 16},
      .pocket_storage_size = 2048,
      .steps = {many},
      .has_many_pockets = true,
  });
  AirStepSpec corrupt = BuildStep({kBubbleOf64});
  corrupt.has_corrupt_history = true;
  cases.push_back({.name = "HistoryOfAnotherGrid", .steps = {BuildStep({kBubbleOf64}), corrupt}});
  return cases;
}

std::unique_ptr<AirScene> BuildAirCaseScene(const AirCase& air_case) {
  std::unique_ptr<AirScene> scene = BuildAirScene(air_case.cell_count, air_case.pocket_storage_size);
  if (scene != nullptr) {
    scene->snapshot_arrays.step_duration = air_case.step_duration;
  }
  return scene;
}

void ApplyStep(AirScene& scene, const AirStepSpec& step) {
  WriteGeometry(scene, step.air_cells);
  if (step.has_unequal_air_volumes) {
    ApplyUnequalAirVolumes(scene);
  }
  for (std::size_t place = 0;
       place < std::size_t{scene.test_grid.grid.counts().cell_blocks} * grid::kFacePlacesPerBlock;
       ++place) {
    scene.grid_edge_is_open_to_sky.data()[place] = 0;
  }
  if (step.has_sky_on_top) {
    ApplySkyMarkOnTop(scene);
  }
  const std::size_t cell_place_count =
      std::size_t{scene.test_grid.grid.counts().cell_blocks} * grid::kCellPlacesPerBlock;
  for (std::size_t place = 0; place < cell_place_count; ++place) {
    scene.holds_tracked_gas.data()[place] = 0;
  }
  scene.has_gas = !step.tracked_gas_cells.empty();
  for (const grid::CellCoord coord : step.tracked_gas_cells) {
    ApplyTrackedGas(scene, coord);
  }
  for (const grid::CellCoord coord : step.not_finite_volume_cells) {
    scene.snapshot_arrays.stored->cells.data()[ToCellPlace(scene, coord)].air_volume =
        std::numeric_limits<double>::quiet_NaN();
  }
}

TryCopies& ToCopiesOfStep(AirScene& scene, std::size_t step) {
  return step % 2 == 0 ? scene.first_copies : scene.second_copies;
}

TryCopies& ToCopiesOfStep(AirGpuScene& gpu_scene, std::size_t step) {
  return step % 2 == 0 ? gpu_scene.first_copies : gpu_scene.second_copies;
}

namespace {

// Copies a CPU array of the scene to its twin on the GPU.
template <typename Value, typename CpuValues, typename GpuValues>
std::expected<void, PressureFailure> CopyToGpu(const CpuValues& on_cpu, GpuValues& on_gpu, std::size_t place_count) {
  std::vector<Value> values(place_count);
  if (const std::expected<void, grid::GridFailure> read = grid::ReadValues<Value>(on_cpu, std::span<Value>(values));
      !read.has_value()) {
    return std::unexpected(BuildFailureOf(read.error()));
  }
  if (const std::expected<void, grid::GridFailure> written =
          grid::WriteValues<Value>(std::span<const Value>(values), &on_gpu);
      !written.has_value()) {
    return std::unexpected(BuildFailureOf(written.error()));
  }
  return {};
}

}  // namespace

std::expected<void, PressureFailure> ApplySceneToGpuScene(const AirScene& scene, AirGpuScene& gpu_scene) {
  const std::size_t block_count = scene.test_grid.grid.counts().cell_blocks;
  const std::size_t cell_count = block_count * grid::kCellPlacesPerBlock;
  const std::size_t face_count = block_count * grid::kFacePlacesPerBlock;
  const SnapshotArrays::Stored& stored = *scene.snapshot_arrays.stored;
  if (const auto copied = CopyToGpu<CellGeometry>(stored.cells, gpu_scene.arrays->cells, cell_count);
      !copied.has_value()) {
    return copied;
  }
  if (const auto copied = CopyToGpu<FacePieceGeometry>(stored.face_pieces, gpu_scene.arrays->face_pieces, face_count);
      !copied.has_value()) {
    return copied;
  }
  if (const auto copied =
          CopyToGpu<std::uint8_t>(scene.grid_edge_is_open_to_sky, gpu_scene.grid_edge_is_open_to_sky, face_count);
      !copied.has_value()) {
    return copied;
  }
  if (const auto copied = CopyToGpu<std::uint8_t>(scene.holds_tracked_gas, gpu_scene.holds_tracked_gas, cell_count);
      !copied.has_value()) {
    return copied;
  }
  gpu_scene.arrays->arrays_step_try = stored.arrays_step_try;
  gpu_scene.snapshot.step_duration = scene.snapshot_arrays.step_duration;
  gpu_scene.snapshot.step_try = scene.snapshot_arrays.step_try;
  gpu_scene.has_gas = scene.has_gas;
  gpu_scene.settings = scene.settings;
  gpu_scene.lightest_density = scene.lightest_density;
  return {};
}

std::expected<std::unique_ptr<AirGpuScene>, PressureFailure> BuildAirGpuScene(const AirScene& scene) {
  auto test_grid = BuildBoxGrid(RunOn::kGpu, {}, kAirCellWidth, scene.cell_count);
  if (!test_grid.has_value()) {
    return std::unexpected(BuildFailureOf(test_grid.error()));
  }
  const std::uint32_t block_count = test_grid->grid.counts().cell_blocks;
  std::expected<RunMemory, BufferError> block = BuildRunMemory(RunOn::kGpu, ComputeSceneBytes(block_count));
  if (!block.has_value()) {
    return std::unexpected(BuildFailureOf(block.error(), ComputeSceneBytes(block_count)));
  }
  auto gpu_scene = std::make_unique<AirGpuScene>(std::move(*test_grid));
  gpu_scene->run_memory = std::make_unique<RunMemory>(std::move(*block));
  const grid::StaggeredGrid& gpu_grid = gpu_scene->test_grid.grid;
  auto cells = grid::BuildCellValues<CellGeometry>(gpu_grid, *gpu_scene->run_memory);
  auto face_pieces = grid::BuildFaceValues<FacePieceGeometry>(gpu_grid, *gpu_scene->run_memory);
  auto sky = grid::BuildFaceValues<std::uint8_t>(gpu_grid, *gpu_scene->run_memory);
  auto gas = grid::BuildCellValues<std::uint8_t>(gpu_grid, *gpu_scene->run_memory);
  auto first = grid::BuildCellValues<std::uint32_t>(gpu_grid, *gpu_scene->run_memory);
  auto second = grid::BuildCellValues<std::uint32_t>(gpu_grid, *gpu_scene->run_memory);
  if (!cells.has_value()) {
    return std::unexpected(BuildFailureOf(cells.error()));
  }
  if (!face_pieces.has_value()) {
    return std::unexpected(BuildFailureOf(face_pieces.error()));
  }
  if (!sky.has_value()) {
    return std::unexpected(BuildFailureOf(sky.error()));
  }
  if (!gas.has_value()) {
    return std::unexpected(BuildFailureOf(gas.error()));
  }
  if (!first.has_value()) {
    return std::unexpected(BuildFailureOf(first.error()));
  }
  if (!second.has_value()) {
    return std::unexpected(BuildFailureOf(second.error()));
  }
  gpu_scene->arrays = std::make_unique<AirGpuScene::Arrays>(AirGpuScene::Arrays{
      .cells = std::move(*cells),
      .face_pieces = std::move(*face_pieces),
  });
  gpu_scene->grid_edge_is_open_to_sky = std::move(*sky);
  gpu_scene->holds_tracked_gas = std::move(*gas);
  gpu_scene->first_copies = {
      .pocket_of_cell = std::move(*first),
      .pocket_storage = std::vector<AirPocket>(scene.first_copies.pocket_storage.size()),
  };
  gpu_scene->second_copies = {
      .pocket_of_cell = std::move(*second),
      .pocket_storage = std::vector<AirPocket>(scene.second_copies.pocket_storage.size()),
  };
  auto held =
      BuildHeldPressureBuffers(BuildSizesForBlocks(block_count, scene.first_copies.pocket_storage.size()), RunOn::kGpu);
  if (!held.has_value()) {
    return std::unexpected(held.error());
  }
  gpu_scene->held = std::move(*held);
  gpu_scene->snapshot = {
      .cells = &gpu_scene->arrays->cells,
      .face_pieces = &gpu_scene->arrays->face_pieces,
      .step_duration = scene.snapshot_arrays.step_duration,
      .grid_version = gpu_grid.version(),
      .step_try = scene.snapshot_arrays.step_try,
      .arrays_step_try = &gpu_scene->arrays->arrays_step_try,
  };
  if (const std::expected<void, PressureFailure> copied = ApplySceneToGpuScene(scene, *gpu_scene);
      !copied.has_value()) {
    return std::unexpected(copied.error());
  }
  return gpu_scene;
}

std::expected<AirPockets, PressureFailure>
FindInGpuScene(AirGpuScene& gpu_scene, TryCopies& copies, const AirPockets* committed) {
  const AirPocketInputs inputs = {
      .grid = &gpu_scene.test_grid.grid,
      .blocks = gpu_scene.test_grid.grid.all_blocks(),
      .geometry = gpu_scene.snapshot,
      .committed = committed,
      .grid_edge_is_open_to_sky = &gpu_scene.grid_edge_is_open_to_sky,
      .holds_tracked_gas = gpu_scene.has_gas ? &gpu_scene.holds_tracked_gas : nullptr,
      .settings = gpu_scene.settings,
      .lightest_density = gpu_scene.lightest_density,
  };
  return FindAirPockets(inputs, BuildOutputs(copies), *gpu_scene.held.buffers);
}

std::vector<std::uint64_t> ToFieldWords(const AirPocket& pocket) {
  return {
      pocket.blob_id,
      pocket.first_cell_index.value,
      static_cast<std::uint64_t>(pocket.pocket_class),
      ToWord(pocket.air_volume),
      ToWord(pocket.rest_volume),
      ToWord(pocket.rest_pressure),
      ToWord(pocket.pressure),
      ToWord(pocket.pressure_above_atmosphere),
      pocket.is_resolved ? 1U : 0U,
  };
}

std::expected<void, PressureFailure>
WritePocketOfCell(TryCopies& copies, std::uint32_t cell_place, std::uint32_t pocket) {
  const std::size_t cell_place_count = std::size_t{copies.pocket_of_cell.block_count()} * grid::kCellPlacesPerBlock;
  std::vector<std::uint32_t> values(cell_place_count);
  if (const std::expected<void, grid::GridFailure> read =
          grid::ReadValues<std::uint32_t>(copies.pocket_of_cell, std::span<std::uint32_t>(values));
      !read.has_value()) {
    return std::unexpected(BuildFailureOf(read.error()));
  }
  values[cell_place] = pocket;
  if (const std::expected<void, grid::GridFailure> written =
          grid::WriteValues<std::uint32_t>(std::span<const std::uint32_t>(values), &copies.pocket_of_cell);
      !written.has_value()) {
    return std::unexpected(BuildFailureOf(written.error()));
  }
  return {};
}

std::expected<std::vector<std::uint32_t>, PressureFailure>
ReadPocketOfCells(const grid::CellValues<std::uint32_t>& values, std::size_t cell_place_count) {
  std::vector<std::uint32_t> pockets(cell_place_count);
  if (const std::expected<void, grid::GridFailure> read =
          grid::ReadValues<std::uint32_t>(values, std::span<std::uint32_t>(pockets));
      !read.has_value()) {
    return std::unexpected(BuildFailureOf(read.error()));
  }
  return pockets;
}

}  // namespace fluidity::pressure
