// Test-only: the scenes of liquid drops in air, built on the CPU from a function of position, that the CPU tests of the
// whole pressure chain and the GPU tests of the curvature at the crossing share.
//
// Purpose: give the tests of the curvature at the crossing of a liquid-to-air connection the same drops: one drop of a
//   few cell widths radius, and two drops whose surfaces are a cell width apart, so a test on the CPU and a test of the
//   GPU against the CPU read the same distance fields, the same geometry and the same equations' inputs.
//
// Idea: a drop is a sphere, its distance field |x - centre| - radius, negative inside. A scene is a box of cells of
//   kDropCellWidth with surface tension and no solid, whose geometry FindLiquidSurface wrote from the field on the CPU
//   (BuildLiquidScene). The curvature points of the scene are capped at 3 widths by the formula builder, so a scene
//   sees a cut like production's. A drop sits in vented air, so its air cells hold no pocket and the reference pressure
//   of a liquid-to-air connection is sigma times the curvature at the crossing.
//   Example: BuildDropScene(8) is a drop of 8 mm radius in 20 x 20 x 20 cells of 1 mm, 125 cell blocks, its centre at
//   the centre of the box; its liquid-to-air connections have a reference pressure of about 2 sigma / R = 18.2 Pa.
//
// Words:
//   drop         a sphere of liquid in air
//   crossing     the point of a connection between a liquid cell and an air cell where the distance is 0
// Owns:    SceneSpec, BuildLiquidScene, BuildLiquidSceneSizes, kDropCellWidth, kDropSurfaceTension,
//          kDropStepDuration, ComputeDistanceToDropSurface, TwoDropShapes, ComputeDistanceToTwoDropSurfaces,
//          ComputeDistanceToAbsentSolid, TwoDropCase, BuildDropShape, ComputeDropCellCount, BuildTwoDropShapes,
//          ComputeTwoDropCellCounts, BuildDropScene, BuildTwoDropScene
// Uses:    CPU-only guard (base/cpu_only.h), Vec3, DropShape, EquationScene, SurfaceDistanceFunction,
//          SolidNormalVelocityFunction (pressure/testing/pressure_scenes.h), DistanceFieldsOnCpu
//          (pressure/testing/distance_to_surface_scenes.h), TestGrid, GridFailure, CellCoord
// Implementation uses: BuildSurfaceFromFunction, BuildSolidFromFunction, BuildHeldPressureBuffers,
//          BuildEquationSceneArrays (pressure/testing/pressure_scenes.h), FindLiquidSurface
//          (pressure/liquid_surface.h), ApplySolveBatches (pressure/solve_batches.h), FindMutableSolveBatches
//          (pressure/pressure_buffers_access.h)
// Used by: the tests of the pressure module (the library fluidity_pressure_test_support), never the library itself
// Read:    docs/method-paper/fluidity-method.typ <sec-liquid-surface>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <cstdint>
#include <expected>
#include <memory>

#include "fluidity/base/vec3.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {

struct DistanceFieldsOnCpu;  // pressure/testing/distance_to_surface_scenes.h

// The functions and numbers that describe one scene, as the builders of pressure_scenes.h take them.
struct SceneSpec {
  SurfaceDistanceFunction distance_to_surface = nullptr;
  const void* surface_context = nullptr;
  double surface_tension_max = 0;  // N/m; above 0 gives the surface its curvature points.
  SurfaceDistanceFunction distance_to_solid = nullptr;
  SolidNormalVelocityFunction solid_normal_velocity = nullptr;
  const void* solid_context = nullptr;
  double step_duration = 0;  // s.
  std::uint32_t size_level_count = 1;
  // When not null, the distance field that ComputeDistanceToSurface wrote from particles (read back with
  // ReadDistanceFields): its corner values, centre values and curvature records replace those that distance_to_surface
  // gave, for a scene whose field comes from particles. Every corner, every centre and every record is replaced.
  // distance_to_surface is still called, because the builder makes the arrays from it, so it must be non-null. The
  // field must be of the grid the scene is built on: the builder checks only the array sizes (the same block count),
  // not the cell width, so the caller keeps the width the same. A size mismatch makes the builder return null.
  const DistanceFieldsOnCpu* measured_distances = nullptr;
  // Cell blocks of the loaded piece of the batched layout; 0 gives buffers in one piece. Above 0 the scene's buffers
  // are in the batched layout (BufferSizes::max_loaded_blocks) and cut for the grid (ApplySolveBatches) after the
  // geometry is found, with the default direct-solve room of that layout.
  std::uint32_t max_loaded_blocks = 0;
};

// The buffer limits of a scene of `block_count` cell blocks that BuildLiquidScene builds: 64 cells, 240 face pieces and
// 125 corners to a block, 8 air pockets, 1 free solid with up to 64 pushes, `size_level_count` size levels, and the
// loaded piece of `max_loaded_blocks` blocks (0: one piece). A test that counts the memory of a layout reads these.
BufferSizes
BuildLiquidSceneSizes(std::uint32_t block_count, std::uint32_t size_level_count, std::uint32_t max_loaded_blocks);

// Builds the grid's scene: both distance fields, the buffers, the liquid geometry of the try (FindLiquidSurface, the
// first stage of the chain) and the input arrays, all at their defaults. The functions of `spec` are called while the
// scene is built, and not afterwards. Null when a builder or the stage failed, or when `built_grid` holds a failure.
std::unique_ptr<EquationScene>
BuildLiquidScene(std::expected<grid::TestGrid, grid::GridFailure> built_grid, const SceneSpec& spec);

inline constexpr double kDropCellWidth = 1e-3;  // m.
inline constexpr double kDropSurfaceTension = 0.0728;  // N/m.
inline constexpr double kDropStepDuration = 5e-4;  // s.

// The distance, m, from `position` to the surface of the sphere that `context` points to (a DropShape): negative
// inside.
double ComputeDistanceToDropSurface(Vec3 position, const void* context);

// The two drops of ComputeDistanceToTwoDropSurfaces: a sphere each.
struct TwoDropShapes {
  DropShape first;
  DropShape second;
};

// The distance, m, to the surface of the two spheres of the TwoDropShapes that `context` points to: the smaller of the
// two distances to them, negative inside either.
double ComputeDistanceToTwoDropSurfaces(Vec3 position, const void* context);

// The distance to a solid that is nowhere: 1 m at every point.
double ComputeDistanceToAbsentSolid(Vec3 position, const void* context);

// Two drops of the same radius side by side on x.
struct TwoDropCase {
  std::int32_t radius_in_cells = 0;  // Cell widths.
  std::int32_t separation_in_cells = 0;  // Cell widths between the two surfaces, on x.
};

// The cells on each axis of the box of a drop of `radius_in_cells` cell widths: 2 R + 4, so 2 cells of air are left on
// each side of the drop. Requires: radius_in_cells is 1 or more.
std::int32_t ComputeDropCellCount(std::int32_t radius_in_cells);

// The drop of `radius_in_cells` cell widths at the centre of its box of ComputeDropCellCount cells of kDropCellWidth.
DropShape BuildDropShape(std::int32_t radius_in_cells);

// The two drops of `drop_case`: the first drop's surface is 2 cells from the low x edge, the second follows on +x
// after `separation_in_cells` cells of air, both centred on y and z in the box of ComputeTwoDropCellCounts.
TwoDropShapes BuildTwoDropShapes(const TwoDropCase& drop_case);

// The cells of the box of two drops: 40 on x (a multiple of 4), and 2 R + 4 on y and z. Requires: the two drops and
// their 2 + 2 cells of air fit in 40 cells on x, that is, 2 (2 R) + separation + 4 <= 40.
grid::CellCoord ComputeTwoDropCellCounts(const TwoDropCase& drop_case);

// Builds the scene of a drop of `radius_in_cells` cell widths in air, with surface tension kDropSurfaceTension and no
// gravity, on the CPU: BuildLiquidScene over a box of ComputeDropCellCount cells with the geometry of that try, and
// arrays.surface_tension_with_air set to kDropSurfaceTension. Null when a builder or the stage failed.
std::unique_ptr<EquationScene> BuildDropScene(std::int32_t radius_in_cells);

// Builds the scene of two drops as BuildDropScene builds one, in a box of ComputeTwoDropCellCounts cells. Null when a
// builder or the stage failed.
std::unique_ptr<EquationScene> BuildTwoDropScene(const TwoDropCase& drop_case);

}  // namespace fluidity::pressure
