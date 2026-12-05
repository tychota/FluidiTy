// Test-only: the scenes of the open-sea relaxation that its unit tests, its every-thread-order test and its GPU test
// share, and an independent reference for the velocity it gives.
//
// Purpose: give every test of ApplyOpenSeaRelaxation the same few grids with the same wave, the same zones and the
//   same starting velocity, built on the CPU or on the GPU, and give the CPU tests a velocity worked out by another
//   route than the code under test.
//
// Idea: a case names a box of cells, the two sides of the zones, their width and pull rates, and the step. A scene is
//   the grid of that case on one processor, the face velocity bound to it and filled with a fixed pattern that is
//   neither 0 nor constant, and the ReadyOpenSea of the case. The pattern gives each face place its own value, so a
//   face that is written, or skipped, shows in the result. ComputeReferenceVelocity works out the velocity of every
//   face place from the settings with standard functions: a face centre's distance from the domain side, the
//   weight 1 - exp(-ramp rate step), std::lerp, and the wave at the face centre. It shares no code with the steps.
//   Example: the case "FrontBackOnEightCells" is a box of 1 x 8 x 1 cells of 0.1 m, so it is 0.8 m long on Y, and its
//   two zones of 0.2 m hold the face pieces whose centres have Y below 0.2 m or above 0.6 m.
//
// Words:
//   case   the choices that make a scene: the box, the sides, the zones and the step
//   scene  the grid, the face velocity and the open sea of one case on one processor
// Owns:    RelaxationCase, BuildRelaxationCases, RelaxationScene, BuildRelaxationScene, ReadFaceVelocity,
//          ComputeReferenceVelocity, BuildReplayCall, kRelaxationGravity
// Uses:    CPU-only guard (base/cpu_only.h), RunOn, RunMemory, CellCoord, DomainSide, TestGrid, FaceValues,
//          CellBlockRange, ReadyOpenSea, PressureFailure, OpenSeaRelaxationCall
// Implementation uses: BuildBoxGrid, BuildTwoLevelGrid (pressure/testing/pressure_scenes.h), BuildOpenSea
//          (pressure/open_sea.h), ToPressureFailure (pressure/failure_mapping.h)
// Used by: the tests of the open-sea relaxation (the library fluidity_pressure_test_support), never the library itself
// Read:    docs/method-paper/fluidity-method.typ <sec-open-sea>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <expected>
#include <string>
#include <vector>

#include "fluidity/base/run_memory.h"
#include "fluidity/base/run_on.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/pressure/open_sea.h"
#include "fluidity/pressure/open_sea_relaxation_steps.h"
#include "fluidity/pressure/pressure_error.h"

namespace fluidity::pressure {

// m/s2. The gravity of every relaxation scene.
inline constexpr double kRelaxationGravity = 9.81;

// The choices of one scene. The cells are `cell_width` wide and start at the world origin; a case of two size levels
// has big cells of twice that width, of which the two lowest on X are split.
struct RelaxationCase {
  std::string name;
  grid::CellCoord cell_count{.x = 1, .y = 1, .z = 1};  // Cells on each axis; big cells for a case of two size levels.
  double cell_width = 0.1;  // m. The width of the smallest cells.
  bool has_two_size_levels = false;
  contact::DomainSide open_sea_side = contact::DomainSide::kLeft;
  contact::DomainSide outlet_side = contact::DomainSide::kRight;
  double zone_width = 0.2;  // m. The width of both zones.
  double open_sea_pull_rate = 3;  // 1/s
  double outlet_pull_rate = 5;  // 1/s
  double step_end_time = 0.37;  // s
  double step_duration = 0.01;  // s
};

// The cases of the tests: the box 8 x 1 x 1 with the zones on the left and right sides, then 1 x 8 x 1 with front and
// back, 1 x 8 x 1 with back and front, 1 x 1 x 8 with top and bottom, a box of 12 cell blocks, and a box of two size
// levels. Every wave is 0.06 m high with a period of 1.2 s in water 0.5 m deep, travelling along (0.6, 0.8, 0).
std::vector<RelaxationCase> BuildRelaxationCases();

// A case built on one processor.
struct RelaxationScene {
  grid::TestGrid test_grid;
  RunMemory run_memory;  // Declared before the values, which live in it, so it is destroyed after them.
  grid::FaceValues<double> velocity;  // m/s, bound to the grid, holding the starting pattern.
  std::vector<double> starting_velocity;  // m/s, the pattern, one value per face place of every block, on the CPU.
  ReadyOpenSea open_sea;
  grid::CellBlockRange blocks;  // Every block of the grid.
  double step_end_time = 0;  // s
  double step_duration = 0;  // s
};

// Builds the grid of `relaxation_case` on `run_on`, its face velocity filled with the starting pattern
// 0.3 + 0.01 (place mod 17) - 0.05 (place mod 5) m/s for the face place `place`, and its open sea.
// Fails: the failure of the grid build, of the buffers or of BuildOpenSea, mapped to a PressureFailure
// (kRunOnCallFailed
//   for a GPU without a GPU).
std::expected<RelaxationScene, PressureFailure>
BuildRelaxationScene(RunOn run_on, const RelaxationCase& relaxation_case);

// Reads the face velocity of `scene` to the CPU: one value per face place of every block.
// Fails: the failure of the read, mapped to a PressureFailure.
std::expected<std::vector<double>, PressureFailure> ReadFaceVelocity(const RelaxationScene& scene);

// Works out the velocity of every face place after the relaxation of the scene's start, by the rules of the paper and
// no code of the steps: a face piece whose centre is closer to a domain side than the zone width, in the zone of that
// side, is pulled by 1 - exp(-ramp rate step_duration) toward the wave's velocity at its centre (open-sea side) or
// toward 0 (outlet side), along the face's own axis; every other place keeps its start. Requires: the scene is on the
// CPU.
std::vector<double> ComputeReferenceVelocity(const RelaxationScene& scene);

// Builds the call of the per-item steps for a CPU scene, over every block of its grid, reading and writing the face
// velocity of `scene` in place. The two zones come from the scene's settings by the rules of the paper, not from
// ApplyOpenSeaRelaxation, so a replay of the steps checks that function's own set-up too.
// Requires: the scene is on the CPU.
OpenSeaRelaxationCall BuildReplayCall(RelaxationScene& scene);

}  // namespace fluidity::pressure
