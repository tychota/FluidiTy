#include "fluidity/pressure/testing/box_scenes.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <span>
#include <utility>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/memory_count.h"
#include "fluidity/base/run_memory.h"
#include "fluidity/base/run_on.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/pressure/air_pockets.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/testing/held_values.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {

BufferSizes BuildSizesForBlocks(std::uint32_t block_count) {
  return {
      .max_cells = block_count * 64,
      .max_face_pieces = block_count * 240,
      .max_corners = block_count * 125,
      .max_air_pockets = 8,
      .max_free_solids = 3,
      .max_free_solid_pushes = 64,
      .size_level_count = 1,
  };
}

// clang-tidy: the two counts of blocking-material faces and sealed gas blobs, in that order.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
std::unique_ptr<BoxScene> BuildBoxScene(
    grid::CellCoord cell_count,
    BoxBuffers buffers,
    std::uint32_t max_blocking_material_faces,
    std::uint32_t max_sealed_gas_blobs,
    double cell_width
) {
  auto built_grid = BuildBoxGrid(RunOn::kCpu, {.x = 0.0, .y = 0.0, .z = 0.0}, cell_width, cell_count);
  if (!built_grid.has_value()) {
    return nullptr;
  }
  auto scene = std::make_unique<BoxScene>(std::move(*built_grid));
  scene->cell_width = cell_width;
  scene->block_count = scene->test_grid.grid.counts().cell_blocks;
  auto snapshot = BuildEmptySnapshot(scene->test_grid.grid, kBoxStepDuration, 7);
  auto arrays = BuildEquationSceneArrays(scene->test_grid.grid);
  if (!snapshot.has_value() || !arrays.has_value()) {
    return nullptr;
  }
  scene->snapshot = std::move(*snapshot);
  scene->arrays = std::move(*arrays);
  if (buffers == BoxBuffers::kBuild) {
    BufferSizes sizes = BuildSizesForBlocks(scene->block_count);
    sizes.max_blocking_material_faces = max_blocking_material_faces;
    sizes.max_sealed_gas_blobs = max_sealed_gas_blobs;
    auto held = BuildHeldPressureBuffers(sizes, RunOn::kCpu);
    if (!held.has_value()) {
      return nullptr;
    }
    scene->held = std::move(*held);
  }
  return scene;
}
// NOLINTEND(bugprone-easily-swappable-parameters)

std::unique_ptr<SealedGasColumn> BuildSealedGasColumn(std::uint32_t max_blocking_material_faces) {
  auto column = std::make_unique<SealedGasColumn>();
  column->scene = BuildBoxScene({.x = 2, .y = 2, .z = 6}, BoxBuffers::kBuild, max_blocking_material_faces, 4, 0.05);
  if (column->scene == nullptr) {
    return nullptr;
  }
  BoxScene& scene = *column->scene;
  column->blob_of_cell = BuildHeldCellValuesOnHeap<std::uint32_t>(scene.test_grid.grid, kNoBlob);
  column->gas_background = BuildHeldCellValuesOnHeap<double>(scene.test_grid.grid, 0.0);
  if (column->blob_of_cell == nullptr || column->gas_background == nullptr) {
    return nullptr;
  }
  for (std::int32_t y = 0; y < 2; ++y) {
    for (std::int32_t x = 0; x < 2; ++x) {
      for (std::int32_t z = 0; z < 5; ++z) {
        scene.MakeLiquid({.x = x, .y = y, .z = z});
        scene.CellAt({.x = x, .y = y, .z = z}).surface_curvature = 1.5;
      }
      scene.MakeAir({.x = x, .y = y, .z = 5});
      const std::uint32_t air_place = scene.PlaceOf({.x = x, .y = y, .z = 5});
      column->blob_of_cell->values.data()[air_place] = 0;
      column->gas_background->values.data()[air_place] = 12.0;
    }
  }
  scene.OpenPieces();
  scene.arrays.surface_tension_with_air = 0.3;
  for (std::int32_t y = 0; y < 2; ++y) {
    for (std::int32_t x = 0; x < 2; ++x) {
      const grid::FacePlaceIndex piece = scene.FindFaceBetween({.x = x, .y = y, .z = 4}, {.x = x, .y = y, .z = 5});
      if (piece.value == grid::kNoIndex) {
        return nullptr;
      }
      scene.arrays.velocity_before_pressure.data()[piece.value] = 0.02;
      scene.snapshot.stored->face_pieces.data()[piece.value].solid_volume_rate = 1e-6;
    }
  }
  column->blobs.push_back({
      .first_cell_index = {.value = scene.PlaceOf({.x = 0, .y = 0, .z = 5})},
      .gas_volume = 4 * scene.CellVolume(),
      .background_pressure = 101325.0,
      .heat_ratio = 1.4,
      .pressure_above_atmosphere = 15.0,
      .heat_volume_rate = 1e-7,
      .boundary_volume_rate = 2e-7,
  });
  return column;
}

// The full box of 4 x 4 x 4 cells of 0.1 m: every cell holds liquid, every inner piece is open, the sides are closed
// and nothing can be squeezed (bulk stiffness +infinity), so the whole box is one sealed blob of 0.064 m3.
std::unique_ptr<BoxScene> BuildFullBox() {
  std::unique_ptr<BoxScene> scene = BuildBoxScene({.x = 4, .y = 4, .z = 4});
  if (scene == nullptr) {
    return nullptr;
  }
  scene->MakeAllLiquid();
  scene->OpenPieces();
  return scene;
}

ThreeBodies BuildThreeBodies() {
  ThreeBodies bodies;
  bodies.scene = BuildBoxScene({.x = 4, .y = 4, .z = 4});
  bodies.open = {{.x = 0, .y = 0, .z = 0}, {.x = 0, .y = 0, .z = 1}};
  bodies.squeezable = {{.x = 3, .y = 0, .z = 0}, {.x = 3, .y = 1, .z = 0}};
  bodies.sealed = {{.x = 1, .y = 2, .z = 2}, {.x = 2, .y = 2, .z = 2}, {.x = 1, .y = 3, .z = 2}};
  if (bodies.scene == nullptr) {
    return bodies;
  }
  BoxScene& scene = *bodies.scene;
  for (const auto* body : {&bodies.open, &bodies.squeezable, &bodies.sealed}) {
    for (const grid::CellCoord coord : *body) {
      scene.MakeLiquid(coord);
    }
  }
  scene.MakeAir({.x = 0, .y = 0, .z = 2});
  for (const grid::CellCoord coord : bodies.squeezable) {
    scene.arrays.bulk_stiffness.data()[scene.PlaceOf(coord)] = 1e6;
  }
  scene.OpenPieces();
  return bodies;
}

namespace {

// A free solid of 2 kg and an inertia of 0.5 kg m2 about each axis.
FreeSolidInertia BuildSolidOfTwoKilograms() {
  return {
      .mass = 2.0,
      .inertia_at_start = {.xx = 0.5, .xy = 0, .xz = 0, .yx = 0, .yy = 0.5, .yz = 0, .zx = 0, .zy = 0, .zz = 0.5},
  };
}

// A push of `solid` on `equation_index` with a force and a torque that grow with `scale`.
FreeSolidPush BuildPushOn(std::uint32_t solid, std::uint32_t equation_index, double scale) {
  return {
      .solid_index = solid,
      .equation_index = equation_index,
      .force_per_pressure = {.x = 0.01 * scale, .y = 0.0, .z = 0.02},
      .torque_per_pressure = {.x = 0.0, .y = 0.001 * scale, .z = 0.0},
  };
}

}  // namespace

std::unique_ptr<BoxScene> BuildBoxWithTwoFreeSolids(std::uint32_t max_blocking_material_faces) {
  std::unique_ptr<BoxScene> box =
      BuildBoxScene({.x = 8, .y = 4, .z = 4}, BoxBuffers::kBuild, max_blocking_material_faces);
  if (box == nullptr) {
    return nullptr;
  }
  box->MakeAllLiquid();
  box->MakeAir({.x = 0, .y = 0, .z = 0});
  box->OpenPieces();
  const std::size_t face_place_count = std::size_t{box->block_count} * grid::kFacePlacesPerBlock;
  for (std::size_t place = 0; place < face_place_count; ++place) {
    box->arrays.velocity_before_pressure.data()[place] = 0.05 * std::cos(static_cast<double>(place));
  }
  const auto equation_of = [&box](grid::CellCoord coord) {
    return box->EquationIndexOf(box->PlaceOf(coord));
  };
  box->arrays.free_solids = {BuildSolidOfTwoKilograms(), BuildSolidOfTwoKilograms()};
  const std::uint32_t shared_cell = equation_of({.x = 1, .y = 1, .z = 1});
  std::vector<FreeSolidPush> first_solid_pushes = {
      BuildPushOn(0, shared_cell, 1.0),
      BuildPushOn(0, shared_cell, 2.0),
      BuildPushOn(0, equation_of({.x = 2, .y = 0, .z = 3}), 3.0),
      BuildPushOn(0, equation_of({.x = 5, .y = 2, .z = 1}), 4.0),
      BuildPushOn(0, equation_of({.x = 6, .y = 3, .z = 3}), 5.0),
  };
  std::vector<FreeSolidPush> second_solid_pushes = {
      BuildPushOn(1, shared_cell, 6.0),
      BuildPushOn(1, equation_of({.x = 5, .y = 2, .z = 1}), 7.0),
      BuildPushOn(1, equation_of({.x = 4, .y = 0, .z = 0}), 8.0),
  };
  const auto is_before = [](const FreeSolidPush& left, const FreeSolidPush& right) {
    return left.equation_index < right.equation_index;
  };
  std::ranges::stable_sort(first_solid_pushes, is_before);
  std::ranges::stable_sort(second_solid_pushes, is_before);
  box->arrays.free_solid_pushes.clear();
  for (const FreeSolidPush& push : first_solid_pushes) {
    box->arrays.free_solid_pushes.push_back(push);
  }
  for (const FreeSolidPush& push : second_solid_pushes) {
    box->arrays.free_solid_pushes.push_back(push);
  }
  return box;
}

std::uint32_t FindLowestPlace(const BoxScene& scene, const std::vector<grid::CellCoord>& body) {
  std::uint32_t lowest = grid::kNoIndex;
  for (const grid::CellCoord coord : body) {
    lowest = std::min(lowest, scene.PlaceOf(coord));
  }
  return lowest;
}

EquationInputs PocketScene::inputs() const {
  EquationInputs built = box->inputs();
  built.air_pockets = &air_pockets;
  built.gas_pressure_above_atmosphere = &gas_pressure_above_atmosphere;
  built.holds_tracked_gas = &holds_tracked_gas;
  return built;
}

std::unique_ptr<PocketScene> BuildPocketScene() {
  auto scene = std::make_unique<PocketScene>();
  scene->box = BuildBoxScene({.x = 8, .y = 8, .z = 8});
  if (scene->box == nullptr) {
    return nullptr;
  }
  BoxScene& box = *scene->box;
  const std::size_t cell_places = std::size_t{box.block_count} * 64;
  const std::size_t byte_count = ComputeRunMemoryPieceBytes(cell_places * sizeof(std::uint32_t))
      + ComputeRunMemoryPieceBytes(cell_places * sizeof(double))
      + ComputeRunMemoryPieceBytes(cell_places * sizeof(std::uint8_t));
  std::expected<RunMemory, BufferError> run_memory = BuildRunMemory(RunOn::kCpu, byte_count);
  if (!run_memory.has_value()) {
    return nullptr;
  }
  scene->run_memory = std::make_unique<RunMemory>(std::move(*run_memory));
  auto pocket_of_cell = grid::BuildCellValues<std::uint32_t>(box.test_grid.grid, *scene->run_memory);
  auto gas_pressure = grid::BuildCellValues<double>(box.test_grid.grid, *scene->run_memory);
  auto holds_gas = grid::BuildCellValues<std::uint8_t>(box.test_grid.grid, *scene->run_memory);
  if (!pocket_of_cell.has_value() || !gas_pressure.has_value() || !holds_gas.has_value()) {
    return nullptr;
  }
  scene->pocket_of_cell = std::move(*pocket_of_cell);
  scene->gas_pressure_above_atmosphere = std::move(*gas_pressure);
  scene->holds_tracked_gas = std::move(*holds_gas);
  for (std::size_t place = 0; place < cell_places; ++place) {
    scene->pocket_of_cell.data()[place] = kNoAirPocket;
    scene->gas_pressure_above_atmosphere.data()[place] = 0.0;
    scene->holds_tracked_gas.data()[place] = 0;
  }

  // The cells.
  const grid::CellCoord boundary_low_a = {.x = 0, .y = 0, .z = 0};
  const grid::CellCoord boundary_high_a = {.x = 1, .y = 0, .z = 0};
  const grid::CellCoord boundary_low_b = {.x = 6, .y = 6, .z = 5};
  const grid::CellCoord boundary_high_b = {.x = 6, .y = 6, .z = 6};
  for (const grid::CellCoord coord : {boundary_low_a, boundary_high_a, boundary_low_b, boundary_high_b}) {
    box.MakeLiquid(coord);
  }
  const grid::CellCoord pocket_liquid_low = {.x = 6, .y = 1, .z = 0};
  const grid::CellCoord pocket_liquid_high = {.x = 6, .y = 1, .z = 1};
  const grid::CellCoord pocket_air_a = {.x = 6, .y = 1, .z = 2};
  const grid::CellCoord pocket_air_b = {.x = 6, .y = 2, .z = 2};
  box.MakeLiquid(pocket_liquid_low);
  box.MakeLiquid(pocket_liquid_high);
  box.MakeAir(pocket_air_a);
  box.MakeAir(pocket_air_b);
  box.CellAt(pocket_liquid_high).surface_curvature = 1.5;
  const grid::CellCoord gas_liquid_low = {.x = 2, .y = 6, .z = 3};
  const grid::CellCoord gas_liquid_high = {.x = 2, .y = 6, .z = 4};
  const grid::CellCoord gas_air = {.x = 2, .y = 6, .z = 5};
  box.MakeLiquid(gas_liquid_low);
  box.MakeLiquid(gas_liquid_high);
  box.MakeAir(gas_air);
  box.OpenPieces();
  box.arrays.surface_tension_with_air = 0.5;

  // The pockets and the gas.
  scene->pockets.resize(2);
  scene->pockets[0].pocket_class = AirPocketClass::kEnclosed;
  scene->pockets[0].pressure_above_atmosphere = 250.0;
  scene->pockets[1].pocket_class = AirPocketClass::kEnclosed;
  scene->pockets[1].pressure_above_atmosphere = 123.0;
  scene->pocket_of_cell.data()[box.PlaceOf(pocket_air_a)] = 0;
  scene->pocket_of_cell.data()[box.PlaceOf(pocket_air_b)] = 0;
  scene->pocket_of_cell.data()[box.PlaceOf(gas_air)] = 1;
  scene->gas_pressure_above_atmosphere.data()[box.PlaceOf(gas_air)] = 400.0;
  scene->holds_tracked_gas.data()[box.PlaceOf(gas_air)] = 1;
  scene->air_pockets.pockets = std::span<const AirPocket>(scene->pockets);
  scene->air_pockets.pocket_of_cell = &scene->pocket_of_cell;

  // The boundaries, in ascending face place.
  const grid::FacePlaceIndex face_a = box.FindFaceBetween(boundary_low_a, boundary_high_a);
  const grid::FacePlaceIndex face_b = box.FindFaceBetween(boundary_low_b, boundary_high_b);
  scene->face_to_solid = box.FindFaceBetween(boundary_low_a, {.x = 0, .y = 1, .z = 0});
  if (face_a.value == grid::kNoIndex || face_b.value == grid::kNoIndex || face_a.value >= face_b.value
      || scene->face_to_solid.value == grid::kNoIndex) {
    return nullptr;
  }
  box.arrays.material_boundaries = {
      {.face_piece_index = face_a, .low_share = 0.3, .surface_tension = 0.03, .surface_curvature = 2.0},
      {.face_piece_index = face_b, .low_share = 0.6, .surface_tension = 0.03, .surface_curvature = -1.0},
  };
  return scene;
}

}  // namespace fluidity::pressure
