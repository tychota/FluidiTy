// Test-only: the scenes of sealed and open blobs of liquid (a sealed container moved as one, open water beside a sealed
// chamber) that the CPU tests of the blobs and the repeat and GPU tests of the pressure scenes share.
//
// Purpose: give the tests of the pressure chain the same blobs, so a test of a blob's pressure and a test of a repeat
//   run or of the GPU read one scene each, built in one place.
//
// Idea: a scene is built on the CPU from functions of position and ends at the liquid geometry of the try. The sealed
//   box is every cell of a closed cube of liquid with its six sides moving along x. The two-blob scene is open water
//   beside a full closed chamber that carries a pressure, on either side of a wall.
//   Example: BuildTwoBlobScene(ChamberSide::kHighX) is 8 x 4 x 4 cells of 0.1 m, water to 0.3 m in x < 0.4 m and the
//   chamber in x > 0.4 m carrying 500 Pa.
//
// Words:
//   sealed box  the full closed cube of liquid whose sides all move at one velocity
//   chamber     the full closed part of the two-blob scene
// Owns:    kBlobStepDuration, kBlobCellWidth, kSealedBoxSide, kSealedBoxSpeed, BuildSealedBoxScene, kBlobWaterHeight,
//          kBlobWallX, kBlobChamberPressure, kBlobSceneLength, ChamberSide, BuildTwoBlobScene, CubeLayout,
//          kCubeStepDuration, kCubeDensity, kCubePieceVelocity, BuildSealedCubeScene, BuildLongTwoBlobScene,
//          ComputeMeanOverEquationCells, ComputeSealedCubeShapeError
// Uses:    CPU-only guard (base/cpu_only.h), EquationScene (pressure/testing/pressure_scenes.h)
// Implementation uses: BuildLiquidScene (pressure/testing/drop_scenes.h), ComputeDistanceInsideLiquid
//          (pressure/testing/material_boundary_scenes.h)
// Used by: the tests of the pressure module (the library fluidity_pressure_test_support), never the library itself
// Read:    docs/method-paper/fluidity-method.typ <sec-pressure>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <cstdint>
#include <memory>
#include <span>

#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {

inline constexpr double kBlobStepDuration = 0.01;  // s.
inline constexpr double kBlobCellWidth = 0.1;  // m, every cell of both scenes.
inline constexpr double kSealedBoxSide = 0.4;  // m, the sealed container's extent on each axis (4 cells).
inline constexpr double kSealedBoxSpeed = 0.1;  // m/s along +x, the velocity of all six sides.

// Builds the scene of the full closed box 4 x 4 x 4 cells of 0.1 m, the liquid at rest relative to the sides: every x
// face place has kSealedBoxSpeed m/s before pressure, and there is no gravity. Null when a builder failed.
std::unique_ptr<EquationScene> BuildSealedBoxScene();

inline constexpr double kBlobWaterHeight = 0.3;  // m, the open water's surface height.
inline constexpr double kBlobWallX = 0.4;  // m, the solid wall between the water and the chamber.
inline constexpr double kBlobChamberPressure = 500.0;  // Pa, the carried pressure of every cell of the chamber.
inline constexpr double kBlobSceneLength = 0.8;  // m, the two-blob scene's extent along x (8 cells).

// Which side of the wall holds the chamber.
enum class ChamberSide : std::uint8_t {
  kHighX,  // The chamber is x > kBlobWallX; the water is x < kBlobWallX.
  kLowX,  // The mirror image: the chamber is x < kBlobWallX; the water is x > kBlobWallX.
};

// Builds the scene of the open water to kBlobWaterHeight beside the full closed chamber, 8 x 4 x 4 cells of 0.1 m,
// under gravity (every z face place has -g dt m/s before pressure), with kBlobChamberPressure carried by every chamber
// cell. Null when a builder failed.
std::unique_ptr<EquationScene> BuildTwoBlobScene(ChamberSide chamber_side);

// The cells of the sealed cube.
enum class CubeLayout : std::uint8_t {
  kUniform,  // Cells of the cube's cell width everywhere.
  kTwoLevel,  // Cells of twice that width for x below 0.5 m, cells of the cube's cell width for x from 0.5 m to 1 m.
};

inline constexpr double kCubeStepDuration = 0.5;  // s, the step of the sealed cube.
inline constexpr double kCubeDensity = 2.0;  // kg/m3, the mixture density of every cell of the sealed cube.
inline constexpr double kCubePieceVelocity = 0.1875;  // m/s along +x on every interior x piece before pressure.

// Builds the scene of the sealed cube [-1, 1]^3 m: liquid everywhere, closed on every side (every piece on the grid's
// sides is closed), nothing to squeeze, density kCubeDensity, the step kCubeStepDuration, `carried_pressure` Pa in
// every cell, and kCubePieceVelocity m/s on every interior x piece (the coarse-fine pieces included) before pressure.
// The solve of it has the pressure 0.125 + 0.75 x Pa, less its mean, and leaves every face at rest (the interior x
// pieces' velocity is dt / density times the gradient 0.75 Pa/m of that pressure). `cell_width` m is the width of the
// finest cells and divides 1 m into a whole number of pairs; the cube has 2 / cell_width cells on each axis in a
// uniform layout. With `max_loaded_blocks` above 0 the buffers are in the batched layout and cut for the grid; 0 gives
// buffers in one piece. Null when a builder failed.
std::unique_ptr<EquationScene>
BuildSealedCubeScene(CubeLayout layout, double cell_width, double carried_pressure, std::uint32_t max_loaded_blocks);

// Builds the scene of BuildTwoBlobScene lengthened along z: `cell_count_z` cells of kBlobCellWidth on z (a multiple of
// 4, 4 or more) in place of 4, the lid, the wall and the water scaled with it: the water's surface is at 3/4 of the
// height, and the chamber is closed by a lid at the top. `chamber_side` and `carried pressure` are those of
// BuildTwoBlobScene. With `max_loaded_blocks` above 0 the buffers are in the batched layout and cut for the grid.
// Null when a builder failed.
std::unique_ptr<EquationScene>
BuildLongTwoBlobScene(ChamberSide chamber_side, std::int32_t cell_count_z, std::uint32_t max_loaded_blocks);

// The volume-weighted mean of `values_by_cell_place` over the equation cells of `scene` (the first `equation_count`
// entries of its cell equations), each cell weighted by its filled volume. The unit is that of the values.
// Requires: `equation_count` is the count of equations built in the buffers of `scene`; the span covers every cell
//   place.
double ComputeMeanOverEquationCells(
    const EquationScene& scene,
    std::uint32_t equation_count,
    std::span<const double> values_by_cell_place
);

// The largest difference, Pa, over the equation cells of a sealed cube scene between the solved pressure and the
// analytic pressure 0.125 + 0.75 x, each less its own volume-weighted mean over the equation cells, so a constant the
// solve may add does not count. A sealed cube solve that is right gives a value near 0 (the tests hold it to 1e-4 Pa).
// Requires: `scene` is from BuildSealedCubeScene, `equation_count` is its count of equations and the span covers every
//   cell place.
double ComputeSealedCubeShapeError(
    const EquationScene& scene,
    std::uint32_t equation_count,
    std::span<const double> pressure_by_cell_place
);

}  // namespace fluidity::pressure
