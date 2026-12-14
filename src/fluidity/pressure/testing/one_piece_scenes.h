// Test-only: the scenes of whole liquids in one piece (a hydrostatic column, a bath with a driven plane, a drop
// from particles) that the CPU tests of the whole pressure chain and the repeat and GPU tests of its scenes share.
//
// Purpose: give the tests of the chain FindLiquidSurface, FindAirPockets, BuildPressureEquations and SolvePressure the
//   same liquids, so a test of the physics and a test of a repeat run or of the GPU read one scene each,
//   built in one place.
//
// Idea: a scene is built on the CPU from functions of position and ends at the liquid geometry of the try (the first
//   stage of the chain). The column is an open-top box of liquid at rest but for gravity. The bath is an open-top box
//   with a plane that pushes the liquid at a speed and no gravity. The drop from particles is the static drop whose
//   distance field comes from particles instead of from a formula.
//   Example: BuildColumnScene(ColumnLayout::kUniform, 0.43) is the box 0.4 x 0.4 x 0.6 m of 4 x 4 x 6 cells of 0.1 m
//   with liquid up to 0.43 m and -g dt on every z face place.
//
// Words:
//   column   an open-top box of liquid under gravity
//   bath     an open-top box of liquid with one driven plane
// Owns:    kOnePieceStepDuration, ColumnLayout, kColumnCellWidth, BuildColumnScene, kTallColumnCellWidth,
//          kTallColumnSurfaceHeight, BuildTallColumnScene, kLayeredColumnCellWidth, kLayeredColumnLayerCount,
//          kLayeredColumnSurfaceHeight, BuildLayeredColumnScene, kBathWidth, kBathDepth,
//          kPlaneSpeed, BuildDrivenSolidScene, kParticleJitterInCellWidths, kParticleJitterSeed,
//          BuildDropFromParticlesScene, BuildTwoDropsFromParticlesScene
// Uses:    CPU-only guard (base/cpu_only.h), EquationScene, EighthJitter (pressure/testing/pressure_scenes.h),
//          TwoDropCase (pressure/testing/drop_scenes.h)
// Implementation uses: BuildLiquidScene, kDropCellWidth (pressure/testing/drop_scenes.h), BuildDistanceScene,
//          ComputeDistanceToSurface (pressure/testing/distance_to_surface_scenes.h)
// Used by: the tests of the pressure module (the library fluidity_pressure_test_support), never the library itself
// Read:    docs/method-paper/fluidity-method.typ <sec-pressure>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <cstdint>
#include <memory>

#include "fluidity/pressure/testing/drop_scenes.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {

inline constexpr double kOnePieceStepDuration = 0.01;  // s, the step of the column and the bath.

inline constexpr double kColumnCellWidth =
    0.1;  // m, the cells of the uniform column and the small cells of the one of two size levels.

// The cells of the column.
enum class ColumnLayout : std::uint8_t {
  kUniform,  // 4 x 4 x 6 cells of 0.1 m.
  kTwoLevel,  // Cells of 0.2 m below z 0.4 m, cells of 0.1 m from there to the top.
};

// Builds the scene of the open-top box 0.4 x 0.4 x 0.6 m with liquid up to `surface_height` m, at rest but for gravity:
// every z face place has -g dt m/s before pressure. Null when a builder failed.
std::unique_ptr<EquationScene> BuildColumnScene(ColumnLayout layout, double surface_height);

inline constexpr double kTallColumnCellWidth = 0.025;  // m, the small cells of the tall column.
inline constexpr double kTallColumnSurfaceHeight = 1.43;  // m, H: the liquid's surface in the tall column.

// Builds the scene of the open-top box 0.4 x 0.4 x 1.6 m with liquid up to kTallColumnSurfaceHeight, at rest but for
// gravity (every z face place has -g dt m/s before pressure), on two size levels: cells of 0.05 m below z 0.8 m and
// cells of kTallColumnCellWidth from there to the top. It has about 9,000 cells in more than 8 layers of cell blocks.
// With `max_loaded_blocks` above 0 the buffers are in the batched layout and cut for the grid; 0 gives buffers in one
// piece. Null when a builder failed.
std::unique_ptr<EquationScene> BuildTallColumnScene(std::uint32_t max_loaded_blocks);

inline constexpr double kLayeredColumnCellWidth = 0.05;  // m, every cell of the layered column.
inline constexpr std::int32_t kLayeredColumnLayerCount = 64;  // Layers of cell blocks: 4 x 4 x 4 cells each, 1 block.
inline constexpr double kLayeredColumnSurfaceHeight = 11.975;  // m, H: in the middle of a cell of the top fifth.

// Builds the scene of the open-top box 0.2 x 0.2 x 12.8 m of one size level (4 x 4 x 256 cells of 0.05 m, 64 cell
// blocks above each other) with liquid up to kLayeredColumnSurfaceHeight, at rest but for gravity (every z face place
// has -g dt m/s before pressure). A loaded piece of a few blocks is then a small part of the grid. With
// `max_loaded_blocks` above 0 the buffers are in the batched layout and cut for the grid; 0 gives buffers in one piece.
// Null when a builder failed.
std::unique_ptr<EquationScene> BuildLayeredColumnScene(std::uint32_t max_loaded_blocks);

inline constexpr double kBathWidth = 0.4;  // m, the bath's extent along y.
inline constexpr double kBathDepth = 0.27;  // m, the liquid's height.
inline constexpr double kPlaneSpeed = 0.1;  // m/s along +x, the driven plane's speed.

// Builds the scene of the bath 0.8 x 0.4 x 0.4 m (open top) with liquid to kBathDepth, at rest and with no gravity, and
// the plane x = 0.05 m pushing at kPlaneSpeed. Null when a builder failed.
std::unique_ptr<EquationScene> BuildDrivenSolidScene();

inline constexpr double kParticleJitterInCellWidths =
    0.2;  // Each coordinate of a jittered particle moves by up to this.
inline constexpr std::uint64_t kParticleJitterSeed = 20261208;  // Fixes the jittered cloud.

// Builds the scene of the drop of `radius_in_cells` cell widths whose distance field comes from particles, as the
// scenes' particle path builds a field: 8 particles in each cell whose centre is inside the drop
// (BuildCellEighthParticles, lattice 2 x 2 x 2 or moved by `jitter`), radius 0.5 cell widths, ComputeDistanceToSurface
// on the CPU for the all-liquids field with surface tension, then FindLiquidSurface as every other drop. Null when a
// builder or a stage failed.
std::unique_ptr<EquationScene> BuildDropFromParticlesScene(std::int32_t radius_in_cells, const EighthJitter& jitter);

// Builds the scene of two drops of `drop_case` from particles, as BuildDropFromParticlesScene builds one, in the box of
// ComputeTwoDropCellCounts cells. Null when a builder or a stage failed.
std::unique_ptr<EquationScene>
BuildTwoDropsFromParticlesScene(const TwoDropCase& drop_case, const EighthJitter& jitter);

}  // namespace fluidity::pressure
