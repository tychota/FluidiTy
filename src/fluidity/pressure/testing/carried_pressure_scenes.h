// Test-only: the scenes of ComputeCarriedPressure that its unit tests, its every-thread-order test, its GPU test and
// its no-GPU test share.
//
// Purpose: give every test of ComputeCarriedPressure the same few grids with the same committed pressure, committed
//   velocity and marks, built on the CPU or on the GPU, and give the CPU tests the pressure and velocity of a field
//   that is linear in position, so the result of a call can be worked out by another route than the code under test.
//
// Idea: a case names a grid (a box of one size level, or two size levels with a block of small cells inside), a kind of
//   field and a step. A scene is the grid of that case on one processor with the committed pressure, the marks of the
//   cells that have one, the committed face velocity, a carried pressure that starts at a value no call gives, and the
//   buffers of the call. The fields come in four kinds: a uniform flow of 0.1 m/s along +X over a pressure
//   3 x + 2 z, the same flow with values that add exactly, a linear flow over a linear pressure (so the carried
//   pressure of an inner cell is the pressure at the back point, to rounding), and fields with no structure that give
//   each cell and face place its own value, with some cells without a committed pressure, so a cell, face or corner
//   that is read wrongly shows in the result.
//   Example: the case "UniformFlowLinearPressure" is a box of 6 x 4 x 4 cells of 0.1 m with a step of 0.5 s: a cell not
//   in the first layer along x carries 3 (x - 0.05) + 2 z Pa.
//
// Words:
//   case   the choices that make a scene: the grid, the kind of fields and the step
//   scene  the grid, the arrays and the buffers of one case on one processor
// Owns:    kCarriedCellWidth, kCarriedFallbackPressure, kCarriedStartingPressure, CarriedFields, CarriedCase,
//          BuildCarriedCases, CarriedScene, BuildCarriedScene, ComputeScenePressure, ComputeSceneVelocity,
//          FindCarriedCellPlace, WriteCarriedFields, ComputeCarriedInScene, ReadCarriedPressure,
//          BuildCarriedReplayCall
// Uses:    CPU-only guard (base/cpu_only.h), RunOn, RunMemory, Axis, Vec3, CellCoord, TestGrid, CellValues, FaceValues,
//          CellBlockRange, PressureBuffersHeld, PressureFailure, CarriedPressureCall
// Implementation uses: BuildBoxGrid, BuildTwoLevelGrid, BuildHeldPressureBuffers (pressure/testing/pressure_scenes.h),
//          ComputeCarriedPressure (pressure/carried_pressure.h), ToPressureFailure (pressure/failure_mapping.h)
// Used by: the tests of ComputeCarriedPressure (the library fluidity_pressure_test_support), never the library itself
// Read:    docs/method-paper/fluidity-method.typ <sec-pressure>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <cstdint>
#include <expected>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "fluidity/base/axis.h"
#include "fluidity/base/run_memory.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/pressure/carried_pressure_steps.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {

inline constexpr double kCarriedCellWidth = 0.1;  // m: the smallest cells of every scene.
inline constexpr double kCarriedFallbackPressure = 7.0;  // Pa: the fallback of every scene.
inline constexpr double kCarriedStartingPressure = -999.0;  // Pa: what the carried pressure holds before a call.

// The kind of fields a case writes.
enum class CarriedFields : std::uint8_t {
  // Pressure 3 x + 2 z Pa at a cell centre (x, y, z); 0.1 m/s on every X face piece and 0 on the others; every cell has
  // a committed pressure.
  kUniformFlow,
  // The uniform pressure 5 Pa and 0.125 m/s on every X face piece, 0 on the others; every cell has a committed
  // pressure. The values add exactly in any order.
  kUniformExactFlow,
  // Pressure 3 x + 2 y - z + 10 Pa and a velocity linear in the face centre (x, y, z) m: ux = 0.3 + 0.2 y + 0.1 z,
  // uy = -0.1 + 0.15 z + 0.05 x and uz = 0.05 - 0.1 x + 0.08 y m/s; every cell has a committed pressure.
  kLinearFlow,
  // Each cell place has the pressure 100 + 0.5 (place x 37 mod 101) Pa and each face place the velocity
  // 0.3 + 0.01 (place mod 17) - 0.05 (place mod 5) m/s; the cells at places with place mod 7 = 3 have no pressure.
  kUnstructured,
};

// The choices of one scene.
struct CarriedCase {
  std::string name;
  grid::CellCoord cell_count{.x = 4, .y = 4, .z = 4};  // The cells of the box, or the big cells of two size levels.
  bool has_two_size_levels = false;  // Big cells of 0.2 m; the 2 x 2 x 2 big cells in [0.2, 0.6) m^3 are split.
  CarriedFields fields = CarriedFields::kUniformFlow;
  double step_duration = 0.5;  // s
};

// The cases of the tests: a uniform flow over a linear pressure in a box of 6 x 4 x 4 cells, a linear flow in a box of
// 8 x 8 x 8 cells (8 cell blocks) with a step of 0.1 s, unstructured fields in a box of 8 x 8 x 4 cells (4 cell
// blocks), and the uniform exact, the linear and the unstructured fields in a grid of two size levels of 4 x 4 x 4 big
// cells.
std::vector<CarriedCase> BuildCarriedCases();

// A case built on one processor. Held through a pointer, since the arrays are pieces of the run memory.
struct CarriedScene {
  explicit CarriedScene(grid::TestGrid moved_test_grid) : test_grid(std::move(moved_test_grid)) {
  }

  grid::TestGrid test_grid;
  std::unique_ptr<RunMemory> run_memory;  // The memory of the arrays below.
  grid::CellValues<double> committed_pressure;  // Pa, by cell place.
  grid::CellValues<std::uint8_t> has_committed_pressure;  // By cell place: 1 where the cell has a committed pressure.
  grid::FaceValues<double> committed_velocity;  // m/s, by face place.
  grid::CellValues<double> carried_pressure;  // Pa, by cell place: kCarriedStartingPressure before a call.
  PressureBuffersHeld held;
  grid::CellBlockRange blocks{};  // Every block of the grid.
  double step_duration = 0;  // s
  double fallback_pressure = 0;  // Pa
  // The fields of the case on the CPU, which WriteCarriedFields writes to the arrays; a test may change them first.
  std::vector<double> committed_pressure_values;  // Pa, by cell place.
  std::vector<std::uint8_t> has_committed_pressure_values;  // By cell place.
  std::vector<double> committed_velocity_values;  // m/s, by face place.
};

// Builds the grid of `carried_case` on `run_on`, its arrays filled with the fields of the case and the carried pressure
// with kCarriedStartingPressure.
// Fails: the failure of the grid build, of the memory or of the buffers, mapped to a PressureFailure (kRunOnCallFailed
//   for a GPU without a GPU).
std::expected<std::unique_ptr<CarriedScene>, PressureFailure>
BuildCarriedScene(RunOn run_on, const CarriedCase& carried_case);

// The committed pressure, in Pa, that a kind of fields gives at a cell centre `position` (m, world). For
// kUnstructured, which depends on places, 0.
double ComputeScenePressure(CarriedFields fields, Vec3 position);

// The committed velocity, in m/s, along `axis` that a kind of fields gives at a face centre `position` (m, world). For
// kUnstructured, which depends on places, 0.
double ComputeSceneVelocity(CarriedFields fields, Axis axis, Vec3 position);

// The place of the cell at `coord` of size level `size_level` in the scene's grid, or grid::kNoIndex.
std::uint32_t FindCarriedCellPlace(const CarriedScene& scene, grid::SizeLevel size_level, grid::CellCoord coord);

// Writes the fields of the scene's vectors to its arrays and sets the carried pressure to kCarriedStartingPressure.
// Fails: the failure of a write, mapped to a PressureFailure.
std::expected<void, PressureFailure> WriteCarriedFields(CarriedScene& scene);

// ComputeCarriedPressure over `blocks` of the scene.
std::expected<void, PressureFailure> ComputeCarriedInScene(CarriedScene& scene, grid::CellBlockRange blocks);

// The carried pressure of every cell place of the scene, copied to the CPU. Fails as the read of a grid value.
std::expected<std::vector<double>, PressureFailure> ReadCarriedPressure(const CarriedScene& scene);

// The call of the per-item steps over a CPU scene and `blocks`: its arrays are the scene's own, and the carried
// pressure is written in place. Requires: the scene is on the CPU.
CarriedPressureCall BuildCarriedReplayCall(CarriedScene& scene, grid::CellBlockRange blocks);

}  // namespace fluidity::pressure
