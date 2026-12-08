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
//          kBlobWallX, kBlobChamberPressure, kBlobSceneLength, ChamberSide, BuildTwoBlobScene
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

}  // namespace fluidity::pressure
