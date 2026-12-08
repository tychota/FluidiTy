// Test-only: the list of the whole liquid scenes of the pressure module, each built on the CPU up to the inputs of
// BuildPressureEquations and solved on the CPU, for the tests that run every scene twice or on the GPU.
//
// Purpose: give the repeat test (the CPU twice) and the GPU test (the GPU against the CPU) one list of the scenes of
// the
//   tests of the pressure chain, so a scene added to the list is repeated and run on the GPU with no other change.
//
// Idea: a run is one scene of the CPU scene tests: the hydrostatic columns, the driven solid, the static drops (from a
//   formula and from particles), the sealed box and the two blobs, the gas box, the layers of two liquids at rest, the
//   layers over a bump and the oil drops. BuildSceneRunSpecs names each one with the function that builds its scene and
//   the function that builds its grid on another processor. BuildSceneRun makes the scene and runs FindAirPockets on
//   it, so `inputs` holds what BuildPressureEquations reads. SolveSceneRunOnCpu runs BuildPressureEquations and
//   SolvePressure and gives SolvedFields; ToSolveWords gives their words, so two solves are compared to the bit.
//   Example: the run "two liquids at rest, one size level" has 64 material boundaries in its inputs and gives one blob
//   that holds a reference pressure.
//
// Words:
//   run            one scene of the list with the stages before the equations done
//   solved fields  what the equations and the solve gave: the failure or the counts, the report and the arrays
// Owns:    kUnwrittenPressure, kUnwrittenVelocity, SceneRunSpec, BuildSceneRunSpecs, SceneRun, BuildSceneRun,
//          SolvedFields, SolveSceneRunOnCpu, ToSolveWords
// Uses:    CPU-only guard (base/cpu_only.h), EquationScene, EquationInputs (pressure/testing/pressure_scenes.h),
//          GasArrays (pressure/testing/gas_and_layer_scenes.h), HeldCellValues, HeldFaceValues
//          (pressure/testing/held_values.h), AirPockets (pressure/air_pockets.h), SolveResult
//          (pressure/pressure_solve.h)
// Implementation uses: the scene builders of pressure/testing/one_piece_scenes.h, drop_scenes.h, blob_scenes.h,
//          gas_and_layer_scenes.h and layered_step_scenes.h; FindAirPockets, BuildPressureEquations, SolvePressure
// Used by: the repeat and GPU tests of the pressure scenes (the library fluidity_pressure_test_support), never the
//          library itself
// Read:    docs/method-paper/fluidity-method.typ <sec-pressure>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <cstdint>
#include <expected>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "fluidity/base/run_on.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/pressure/air_pockets.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_solve.h"
#include "fluidity/pressure/testing/gas_and_layer_scenes.h"
#include "fluidity/pressure/testing/held_values.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {

inline constexpr double kUnwrittenPressure = 7.0e7;  // Pa, in every cell place of the solve's pressure array before it.
inline constexpr double kUnwrittenVelocity =
    3.0e7;  // m/s, in every face place of the solve's velocity array before it.

// One scene of the list: its name, how to build it on the CPU, how to build its grid on any processor, and whether it
// is a known-open case.
struct SceneRunSpec {
  std::string name;
  std::function<std::unique_ptr<EquationScene>()> build_scene;  // Null when a builder or a stage failed.
  // The grid of the scene, built on `run_on` by the grid builder the scene uses on the CPU. The GPU test copies the
  // scene to a mirror over such a grid.
  std::function<std::expected<grid::TestGrid, grid::GridFailure>(RunOn run_on)> build_grid;
  // Pa above the atmosphere: the committed gas pressure of every cell that holds air (BuildGasArrays). Empty: the scene
  // has no tracked gas.
  std::optional<double> gas_pressure;
  // True for a scene whose physics is known open (docs/known-open-physics.md): the list runs it, a test of physics
  // does not assert on it.
  bool is_known_open = false;
};

// Lists every scene of the CPU scene tests of Tasks 48 to 51, in a fixed order, each name distinct. The first
// size-level scene of each kind comes first.
std::vector<SceneRunSpec> BuildSceneRunSpecs();

// A scene with the stages before the equations done. Not copyable or movable: `pockets` and `inputs` point into it.
struct SceneRun {
  SceneRun() = default;
  SceneRun(const SceneRun&) = delete;
  SceneRun& operator=(const SceneRun&) = delete;
  SceneRun(SceneRun&&) = delete;
  SceneRun& operator=(SceneRun&&) = delete;
  ~SceneRun() = default;

  std::unique_ptr<EquationScene> scene;
  std::optional<GasArrays> gas;  // The committed gas of the scene, when the spec gives a pressure.
  HeldFaceValues<std::uint8_t> edge_is_open_to_sky;  // 1 on every face place: the grid's edges open to the sky.
  HeldCellValues<std::uint32_t> pocket_of_cell;  // The array of FindAirPockets.
  std::vector<AirPocket> pocket_storage;  // The list of FindAirPockets.
  AirPockets pockets;
  EquationInputs inputs;  // What BuildPressureEquations reads, over `scene`, `pockets` and `gas`.
};

// Builds the scene of `spec` and runs FindAirPockets on it, with the gas of `spec.gas_pressure` when given. Null when
// the scene, the gas or the stage failed.
std::unique_ptr<SceneRun> BuildSceneRun(const SceneRunSpec& spec);

// What BuildPressureEquations and SolvePressure gave on one processor, read back to the CPU.
struct SolvedFields {
  std::optional<PressureFailure> failure;  // The failure of the build or of the solve; empty after a success.
  std::optional<SolveResult> result;  // Empty after a failure.
  std::uint32_t equation_count = 0;
  std::vector<double> pressure;  // Pa, one per cell place; empty after a failure.
  std::vector<double> velocity_after_pressure;  // m/s along +axis, one per face place; empty after a failure.
  std::vector<double> blob_pressure_offsets;  // Pa, one per blob; empty after a failure.
};

// Runs BuildPressureEquations and SolvePressure with the default settings on the CPU for `run`, into arrays that start
// at 7e7, and reads what they wrote. The equations live in the buffers of run.scene until the next call on them.
SolvedFields SolveSceneRunOnCpu(SceneRun& run);

// The words of the solved fields, to the bit: for a failure the words of the failure, for a success the equation count,
// the counts of the solve, the six fields of the report, then the bits of the pressure, the velocity after pressure and
// the blobs' offsets.
std::vector<std::uint64_t> ToSolveWords(const SolvedFields& fields);

}  // namespace fluidity::pressure
