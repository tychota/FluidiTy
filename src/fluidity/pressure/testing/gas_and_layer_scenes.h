// Test-only: the scenes of a closed box of water under gas and of oil over water at rest, built on the CPU, that the
// CPU tests of gas beside liquid and of two liquids, and the repeat and GPU tests of the pressure scenes, share.
//
// Purpose: give the tests of the pressure chain the same gas box and the same layers of two liquids, so a test of the
//   pressure of the layers and a test of a repeat run or of the GPU read one scene each, built in one place.
//
// Idea: a scene is built from functions of position, or from particles through the public path, and ends at the liquid
//   geometry of the try; a two-liquid scene also holds the list of material boundaries and the density of each cell.
//   The gas box is closed water whose air cells are given a committed pressure by GasArrays. The layers are water
//   (material 0, 1,000 kg/m3) below a plane and oil (material 1, 800 kg/m3) above it, in an open-top box.
//   Example: BuildLayeredBoxScene() is the box 0.4 x 0.4 x 0.8 m of 8 x 8 x 16 cells of 0.05 m with the plane at
//   0.2375 m and the oil's surface at 0.6 m: its list holds the 64 pieces of the plane.
//
// Words:
//   gas box     the closed box of water whose air cells hold gas
//   layers      the water below the plane and the oil above it
// Owns:    kGasScenesStepDuration, kGasCellWidth, kGasBoxSide, kGasBoxHeight, kGasWaterSurfaceHeight,
//          kGasTopLiquidCentreHeight, GasArrays, BuildGasBoxScene, BuildGasArrays, kLayeredBoundaryHeight,
//          kLayeredTopHeight, kLayeredBoxHeight, kLayeredBoxSide, kLayeredWaterDensity, kLayeredOilDensity,
//          kLayeredShareTolerance, kLayeredJumpBound, kLayeredBoundaryPieceCount, Layers, kFormulaLayers,
//          ComputeLayeredPressure, BuildLayeredBoxScene, BuildLayeredTwoSizeLevelScene, kParticleSplitHeight,
//          BuildParticleLayers, BuildTwoLiquidParticleScene
// Uses:    CPU-only guard (base/cpu_only.h), EquationScene (pressure/testing/pressure_scenes.h), HeldCellValues
//          (pressure/testing/held_values.h), kBoundarySurfaceTension (pressure/testing/material_boundary_scenes.h)
// Implementation uses: BuildSurfaceFromFunction, BuildTwoLiquidSurfaces, BuildLayeredCellEighthParticles
//          (pressure/testing/pressure_scenes.h), BuildLayeredBoxGrid, BuildLayeredTwoSizeLevelGrid
//          (pressure/testing/material_boundary_scenes.h), FindLiquidSurface, ComputeDistanceToSurface
//          (pressure/liquid_surface.h), FindMaterialBoundaries (pressure/material_boundary.h)
// Used by: the tests of the pressure module (the library fluidity_pressure_test_support), never the library itself
// Read:    docs/method-paper/fluidity-method.typ <sec-pressure>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>

#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/pressure/testing/held_values.h"
#include "fluidity/pressure/testing/material_boundary_scenes.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {

inline constexpr double kGasScenesStepDuration = 0.01;  // s, the step of the gas box and of the layers.

inline constexpr double kGasCellWidth = 0.1;  // m, every cell of the gas box.
inline constexpr double kGasBoxSide = 0.4;  // m, the box's extent along x and y.
inline constexpr double kGasBoxHeight = 0.6;  // m, the box's extent along z; the water fills it only up to the surface.
inline constexpr double kGasWaterSurfaceHeight = 0.43;  // m, the water's surface: inside the cell of centre z 0.45 m.
inline constexpr double kGasTopLiquidCentreHeight = 0.35;  // m, the centre of the water cells that touch the gas.

// The gas the caller hands to the pressure stages, one entry per cell place of the grid.
struct GasArrays {
  HeldCellValues<double> pressure_above_atmosphere;  // Pa; read only where holds_tracked_gas is 1.
  HeldCellValues<std::uint8_t> holds_tracked_gas;  // 1 in a cell that holds tracked gas.
};

// Builds the scene of the closed box 0.4 x 0.4 x 0.6 m of cells of 0.1 m with water to kGasWaterSurfaceHeight, at rest
// but for gravity: every z face place has -g dt m/s before pressure. The cells above the water are air cells. Null
// when a builder failed.
std::unique_ptr<EquationScene> BuildGasBoxScene();

// Builds the gas arrays of the gas box: holds_tracked_gas is 1 in every active cell that holds air (air_volume above 0
// in the snapshot), and 0 in every other cell place. pressure_above_atmosphere is `pressure` Pa in those cells and 7e7
// Pa in every other, which the pressure stages must not read. Empty when a builder failed.
std::optional<GasArrays> BuildGasArrays(const EquationScene& scene, double pressure);

inline constexpr double kLayeredBoundaryHeight = 0.2375;  // m, the plane between the water below and the oil above.
inline constexpr double kLayeredTopHeight = 0.6;  // m, the oil's surface under the air.
inline constexpr double kLayeredBoxHeight = 0.8;  // m, the open-top box's height.
inline constexpr double kLayeredBoxSide = 0.4;  // m, the box's extent along x and y.
inline constexpr double kLayeredWaterDensity = 1000.0;  // kg/m3, the low material (material 0).
inline constexpr double kLayeredOilDensity = 800.0;  // kg/m3, the high material (material 1), lighter, above the water.
// No unit: low_share is 0.0125 / 0.05 from the plane and the cell centres, exact up to round-off.
inline constexpr double kLayeredShareTolerance = 1e-12;
// The boundary's jump is - sigma x curvature; the curvature of a plane is 0 up to 1e-9 1/m (the bound of the boundary
// tests), so the jump is below sigma x 1e-9 Pa.
inline constexpr double kLayeredJumpBound = kBoundarySurfaceTension * 1e-9;  // Pa.
// One for each of the 8 x 8 columns of 0.05 m cells, on both grids (the boundary lies in the 0.05 m part).
inline constexpr std::size_t kLayeredBoundaryPieceCount = 64;

// Where the two layers are, and the share the boundary pieces must have.
struct Layers {
  double boundary_height = 0;  // m, the plane between the water below and the oil above.
  double top_height = 0;  // m, the oil's surface under the air.
  double low_share = 0;  // No unit: the share of a boundary piece that the low material (water) holds.
};

// The layers of the formula fields: the plane at 0.2375 m, 0.0125 m above the centre of the water cell of a cell pair
// 0.05 m apart (share 0.25), and the oil's surface at 0.6 m.
inline constexpr Layers kFormulaLayers = {
    .boundary_height = kLayeredBoundaryHeight,
    .top_height = kLayeredTopHeight,
    .low_share = 0.25,
};

// The pressure of the layered liquids at rest at `height` m, Pa: g times the oil above the height plus the water above
// it, from the top surface at layers.top_height (no air pressure).
double ComputeLayeredPressure(double height, const Layers& layers);

// Builds the scene of oil over water of the formula fields on one size level: the box of BuildLayeredBoxGrid, the three
// fields of BuildTwoLiquidSurfaces (the plane at kLayeredBoundaryHeight, the oil to kLayeredTopHeight),
// FindLiquidSurface from the all-liquids field, then FindMaterialBoundaries from the two material fields with
// kBoundarySurfaceTension. The list it found is copied to the arrays' material_boundaries (ascending face place); every
// cell has the density of its liquid by the height of its centre; every z face place has -g dt m/s before pressure.
// Null when a builder or a stage failed.
std::unique_ptr<EquationScene> BuildLayeredBoxScene();

// As BuildLayeredBoxScene, on the grid of two size levels (BuildLayeredTwoSizeLevelGrid).
std::unique_ptr<EquationScene> BuildLayeredTwoSizeLevelScene();

// m, between the particle layers at z 0.2375 m and 0.2625 m of the 0.05 m cells: the water's particles are those below
// it.
inline constexpr double kParticleSplitHeight = 0.25;

// The layers that the liquid of the particles of BuildTwoLiquidParticleScene fills: the boundary at
// kParticleSplitHeight with low_share 0.5, and the top surface at the height of the highest cell's centre
// (kLayeredTopHeight - top_cell_width / 2, m) plus `top_share` widths: the liquid share of the connection between the
// highest cell of particles and the air cell above it, which a flat surface reads the same in every column. The
// defaults (0.05 m, 0.5) give kLayeredTopHeight, the face of the highest cell.
Layers BuildParticleLayers(double top_cell_width = 0.05, double top_share = 0.5);

// Builds the scene of oil over water from particles in the open-top box on `built_grid`, through the public path:
// BuildLayeredCellEighthParticles with a split at kParticleSplitHeight (water below it, oil from there up, cells to
// kLayeredTopHeight), ComputeDistanceToSurface for all liquids and then for each material (surface_tension_max
// kBoundarySurfaceTension, so the curvature points exist), FindLiquidSurface from the all-liquids field, then
// FindMaterialBoundaries from the two material fields. The boundary list goes to the arrays as BuildLayeredBoxScene
// does it; every cell has the density of its liquid by the height of its centre; every z face place has -g dt m/s
// before pressure. `size_level_count` is the grid's number of size levels. Null when a builder or a stage failed.
std::unique_ptr<EquationScene> BuildTwoLiquidParticleScene(
    std::expected<grid::TestGrid, grid::GridFailure> built_grid,
    std::uint32_t size_level_count
);

}  // namespace fluidity::pressure
