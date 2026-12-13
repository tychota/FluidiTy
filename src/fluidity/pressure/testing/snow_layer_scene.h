// Test-only: the scene of water on a snow layer (a light blocking material), that the one-piece and the batched scene
// tests of the pressure module share.
//
// Purpose: give the test of the layer's oscillation and the batched test of one step the same box, layer and water, at
//   a coarse and at a fine cell width.
//
// Idea: the box is open at the top and walled at the sides and floor. The layer is a half space of solid below the
//   plane z 0.1 m, so its top is a layer of closed Z pieces between a liquid cell and a solid cell, one blocking-
//   material face for each (BuildBlockingMaterialFacesForTest). The water fills the box from the layer's top to z 0.3
//   m. The box is 0.2 x 0.2 x 0.4 m at every cell width, so the width only changes how finely it is cut: 4 x 4 x 8
//   cells of 0.05 m (16 faces) or 16 x 16 x 32 cells of 0.0125 m (256 faces). Example:
//   BuildSnowLayerScene(BuildSnowLayerGeometry(0.0, kFineSnowLayerGrid), kFineSnowLayerGrid, 48) is the fine scene with
//   buffers in the batched layout and a loaded piece of 48 blocks.
//
// Words:
//   snow layer   the half space of solid whose top the faces lie on
// Owns:    SnowLayerGrid, kCoarseSnowLayerGrid, kFineSnowLayerGrid, kSnowTopHeight, kWaterTopHeight, kSnowDensity,
//          SnowLayerGeometry, BuildSnowLayerGeometry, BuildSnowLayerScene
// Uses:    CPU-only guard (base/cpu_only.h), EquationScene (pressure/testing/pressure_scenes.h), DomainBox
//          (contact/solid_shapes.h), CellCoord (grid/grid_ids.h)
// Implementation uses: BuildBoxGrid, BuildEquationSceneFromFunctions, DistanceToOpenTopBox
//          (pressure/testing/pressure_scenes.h)
// Used by: the tests of the pressure module (the library fluidity_pressure_test_support), never the library itself
// Read:    docs/method-paper/fluidity-method.typ <sec-pressure>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <cstdint>
#include <memory>

#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {

// The cells that cut the box: the width of one cell in m and the cell counts.
struct SnowLayerGrid {
  double cell_width = 0;  // m.
  grid::CellCoord cell_count{.x = 1, .y = 1, .z = 1};
};

inline constexpr SnowLayerGrid kCoarseSnowLayerGrid = {.cell_width = 0.05, .cell_count = {.x = 4, .y = 4, .z = 8}};
// 16 x 16 x 32 cells: 4 x 4 x 8 = 128 cell blocks in 8 layers of 16.
inline constexpr SnowLayerGrid kFineSnowLayerGrid = {.cell_width = 0.0125, .cell_count = {.x = 16, .y = 16, .z = 32}};
inline constexpr double kSnowTopHeight = 0.1;  // m: the layer's top, on a lattice plane of both cuts.
inline constexpr double kWaterTopHeight = 0.3;  // m: H, the water surface.
inline constexpr double kSnowDensity = 300.0;  // kg/m3.

// The context of the scene's two distance functions.
struct SnowLayerGeometry {
  contact::DomainBox box;  // The domain sides and floor.
  double snow_top_height = 0;  // m.
  double water_top_height = 0;  // m.
  double snow_velocity = 0;  // m/s along +z, of the snow's top faces: 0 unless the layer is a driven solid.
};

// The geometry of the box of `grid` (from {0, 0, 0} to cell_count x cell_width) with the layer's top at kSnowTopHeight,
// the water top at kWaterTopHeight and the top faces moving at `snow_velocity` m/s along +z.
SnowLayerGeometry BuildSnowLayerGeometry(double snow_velocity, const SnowLayerGrid& grid);

// Builds the scene of `grid` with the water on the layer of `layout`, room for one blocking-material face for each cell
// of the layer's top (cell_count.x x cell_count.y). With `max_loaded_blocks` above 0 the buffers are in the batched
// layout and cut for the grid (CouplingRoom::max_loaded_blocks). `layout` must outlive the building only. Null when a
// builder failed (the failure is an EXPECT failure).
std::unique_ptr<EquationScene>
BuildSnowLayerScene(const SnowLayerGeometry& layout, const SnowLayerGrid& grid, std::uint32_t max_loaded_blocks = 0);

}  // namespace fluidity::pressure
