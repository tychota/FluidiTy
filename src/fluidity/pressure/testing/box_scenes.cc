#include "fluidity/pressure/testing/box_scenes.h"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "fluidity/base/run_on.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {

BufferSizes BuildSizesForBlocks(std::uint32_t block_count) {
  return {
      .max_cells = block_count * 64,
      .max_face_pieces = block_count * 240,
      .max_corners = block_count * 125,
      .max_air_pockets = 8,
      .max_free_solids = 3,
  };
}

std::unique_ptr<BoxScene> BuildBoxScene(grid::CellCoord cell_count) {
  auto built_grid = BuildBoxGrid(RunOn::kCpu, {.x = 0.0, .y = 0.0, .z = 0.0}, kBoxCellWidth, cell_count);
  if (!built_grid.has_value()) {
    return nullptr;
  }
  auto scene = std::make_unique<BoxScene>(std::move(*built_grid));
  scene->block_count = scene->test_grid.grid.counts().cell_blocks;
  auto snapshot = BuildEmptySnapshot(scene->test_grid.grid, kBoxStepDuration, 7);
  auto arrays = BuildEquationSceneArrays(scene->test_grid.grid);
  auto held = BuildHeldPressureBuffers(BuildSizesForBlocks(scene->block_count), RunOn::kCpu);
  if (!snapshot.has_value() || !arrays.has_value() || !held.has_value()) {
    return nullptr;
  }
  scene->snapshot = std::move(*snapshot);
  scene->arrays = std::move(*arrays);
  scene->held = std::move(*held);
  return scene;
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

std::uint32_t FindLowestPlace(const BoxScene& scene, const std::vector<grid::CellCoord>& body) {
  std::uint32_t lowest = grid::kNoIndex;
  for (const grid::CellCoord coord : body) {
    lowest = std::min(lowest, scene.PlaceOf(coord));
  }
  return lowest;
}

}  // namespace fluidity::pressure
