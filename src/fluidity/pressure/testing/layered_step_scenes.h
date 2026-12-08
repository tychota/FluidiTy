// Test-only: the scenes of two liquids that do not mix in a closed box of 1,024 cells, and of an oil drop in water,
// that the CPU tests of many steps and the repeat and GPU tests of the pressure scenes share.
//
// Purpose: give the tests of the pressure chain over many steps, and those of a repeat run or of the GPU, the same box,
//   the same boundary between the liquids and the same oil drop, built in one place.
//
// Idea: the boundary between the liquids is a formula, its height in each of the 8 columns of cells along x
//   (BoundaryPlace). A scene is the box without a boundary (BuildLayeredStepsBoxScene); BuildBoundaryFieldsAndList then
//   builds the two material fields from a boundary, runs FindMaterialBoundaries on them, and gives every cell the
//   density of its liquid. The oil drop is a sphere of oil in water in an open-top box, with no gravity.
//   Example: BuildBoundaryFieldsAndList(scene, BuildFlatBoundary(kStepsRestHeight), {.low = 1000, .high = 800}) lists
//   the 64 pieces of the flat plane at 0.2375 m.
//
// Words:
//   boundary  the surface between the lower and the upper liquid
//   column    the cells along z that share one x (and one y)
// Owns:    kStepsStepDuration, kStepsCellWidth, kStepsBoxSide, kStepsBoxHeight, kStepsTopHeight, kStepsRestHeight,
//          kStepsColumnCount, kStepsBoundaryPieceCount, BoundaryPlace, ComputeColumnCentreX, ComputeBoundaryHeight,
//          BuildFlatBoundary, BuildBumpBoundary, ComputeMeanHeight, ComputeBumpAmplitude, BuildLayeredStepsBoxScene,
//          ApplyGravityToLayeredStepsVelocity, LiquidDensities, BuildBoundaryFieldsAndList, BuildOilDropScene
// Uses:    CPU-only guard (base/cpu_only.h), EquationScene (pressure/testing/pressure_scenes.h)
// Implementation uses: BuildLayeredBoxGrid, BuildDropBoxGrid, kDrop, ComputeDistanceInsideLiquid
//          (pressure/testing/material_boundary_scenes.h), BuildSurfaceFromFunction,
//          BuildOneMaterialSurfaceFromFunction (pressure/testing/pressure_scenes.h), FindLiquidSurface
//          (pressure/liquid_surface.h), FindMaterialBoundaries (pressure/material_boundary.h)
// Used by: the tests of the pressure module (the library fluidity_pressure_test_support), never the library itself
// Read:    docs/method-paper/fluidity-method.typ <sec-pressure>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <array>
#include <cstddef>
#include <memory>

#include "fluidity/pressure/testing/gas_and_layer_scenes.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {

inline constexpr double kStepsStepDuration = 0.005;  // s.
inline constexpr double kStepsCellWidth = 0.05;  // m, every cell of the layered box.
inline constexpr double kStepsBoxSide = 0.4;  // m, the box's extent along x and y.
inline constexpr double kStepsBoxHeight = 0.8;  // m, the box's extent along z.
inline constexpr double kStepsTopHeight = 0.6;  // m, the surface of the upper liquid under the air.
inline constexpr double kStepsRestHeight =
    0.2375;  // m, the flat boundary: 0.0125 m above the centre of the cells below.
inline constexpr std::size_t kStepsColumnCount = 8;  // Columns of cells along x (and along y) in the box.
// One crossed piece per column of cells.
inline constexpr std::size_t kStepsBoundaryPieceCount = kStepsColumnCount * kStepsColumnCount;

// Where the boundary is: its height in each column of cells along x. It does not depend on y.
struct BoundaryPlace {
  // m, world: the boundary's z in the column whose cell centres are at x = (k + 1/2) kStepsCellWidth.
  std::array<double, kStepsColumnCount> column_height{};
};

// The x of the cell centres of column `column`, m.
double ComputeColumnCentreX(std::size_t column);

// The boundary's height at `position_x` m: linear between the column centres, the end columns' height beyond them. At a
// column centre it is that column's height.
double ComputeBoundaryHeight(const BoundaryPlace& place, double position_x);

// A flat boundary at `height` m.
BoundaryPlace BuildFlatBoundary(double height);

// The bump of the bump tests: kStepsRestHeight + amplitude cos(2 pi x / 0.4) at each column centre, amplitude in m.
BoundaryPlace BuildBumpBoundary(double amplitude);

// The mean height of the boundary over the columns, m.
double ComputeMeanHeight(const BoundaryPlace& place);

// The amplitude of the boundary's cos(2 pi x / 0.4) part, m: the cosine component of its height above the mean on the
// cosine at the column centres (the squares of the 8 cosines sum to 4). It is the amplitude that BuildBumpBoundary was
// given.
double ComputeBumpAmplitude(const BoundaryPlace& place);

// Builds the scene of the box without a boundary: the all-liquids field of the surface at kStepsTopHeight, the open-top
// box of solid, the buffers, the arrays at their defaults and the liquid geometry (FindLiquidSurface with
// kStepsStepDuration as the step). Null when a builder or the stage failed.
std::unique_ptr<EquationScene> BuildLayeredStepsBoxScene();

// Adds -g kStepsStepDuration m/s to the velocity before pressure of every z face place of the scene's grid.
void ApplyGravityToLayeredStepsVelocity(EquationScene& scene);

// The densities of the two liquids, kg/m3.
struct LiquidDensities {
  double low = 0;  // The material below the boundary (material 0).
  double high = 0;  // The material above it (material 1).
};

// Builds the two material fields from `place_of_boundary`, runs FindMaterialBoundaries on them, copies the list it
// found to the scene's arrays (ascending face place, replacing the list of the step before) and gives every cell the
// density of the liquid its centre is in: `densities.low` at or below the boundary's height at the cell's x,
// `densities.high` above. False when a builder or the stage failed.
bool BuildBoundaryFieldsAndList(
    EquationScene& scene,
    const BoundaryPlace& place_of_boundary,
    const LiquidDensities& densities
);

// Builds the scene of the drop kDrop of oil (material 1, 800 kg/m3) in water (material 0, 1000 kg/m3) in the open-top
// box 0.3 x 0.3 x 0.4 m of the drop grid (24 x 24 x 32 cells of 0.0125 m, 18,432 cells): the liquid fills the box up to
// the open top, which is air at atmosphere. No gravity: the velocity before pressure is 0 on every face place.
// FindMaterialBoundaries gives the pieces of the sphere with the curvature of the formula fields, each curvature
// multiplied by `curvature_sign` (1 or -1). Null when a builder or a stage failed.
std::unique_ptr<EquationScene> BuildOilDropScene(double curvature_sign);

}  // namespace fluidity::pressure
