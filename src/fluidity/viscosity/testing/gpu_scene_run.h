// Test-only: the steps of a held viscous scene run on the GPU, one joint solve after another.
//
// Purpose: give the GPU tests of the viscosity scenes one way to run a scene of the CPU tests (testing/
//   viscosity_scenes.h) for many steps on the GPU, as RunViscousSceneSteps runs it on the CPU, so each scene test
//   builds its fixture, steps it and reads what each step solved, and none repeats the copies to the GPU.
//
// Idea: the scene stays on the CPU, in the fixture, and is the one source of the step's inputs. A step first starts the
//   held scene on the CPU (ApplyStepStart: the velocity before pressure is the velocity the step before solved plus
//   gravity, the free solids carry their motion, the geometry carries their flow), then copies the scene's equations'
//   inputs to a new GPU twin, builds the equations there, and calls SolveViscosityAndPressure with the rate points'
//   mirror, which is built once. The solved pressure and velocity are read back into CPU arrays after each step: the
//   next step starts from them, and a test reads them. The twin of the equations is built again every step because the
//   start of a step changes what the equations read (the velocity before pressure and the flow of the free solids'
//   motion); the rate points' mirror keeps the geometry of its build. A step changes the geometry only in the flow
//   through the pieces a free cube or sphere closes (ApplyFreeSolidFlows), which the rate points do not read: a free
//   solid enters them through its R, and its fitted solid point does not read the given flow. One exception, of about
//   1e-9 relative effect: a piece whose blocked area is in (0, kSolidPlaneTolerance x area] takes the flow
//   ApplyFreeSolidFlows writes into its rate from solids, and the mirror keeps the flow of its build.
//   Example: `GpuSceneRun::Build(*fixture, {})` then `run->SolveNextStep(settings)` for each step.
//
// Words:
//   twin   the copy of a CPU object on a GPU grid of the same version and blocks
// Owns:    GpuSceneRun, ComputeTwinFreeSolidRoom
// Uses:    CPU-only guard (base/cpu_only.h), RatePointFixture, HeldSolvedArrays, RatePointRoom (viscosity/testing/
//          rate_point_fixture.h), GpuRatePointMirror (viscosity/testing/gpu_rate_point_mirror.h), GpuEquationMirror
//          (pressure/testing/gpu_equation_mirror.h), SolveViscosityAndPressure (viscosity/
//          solve_viscosity_and_pressure.h)
// Used by: the GPU tests of the viscosity scenes, the repeat run and the syrup sizing, never the library itself
// Read:    docs/method-paper/fluidity-method.typ <sec-viscosity>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <cstddef>
#include <expected>
#include <memory>
#include <optional>
#include <span>

#include "fluidity/grid/grid_values.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/testing/gpu_equation_mirror.h"
#include "fluidity/viscosity/solve_viscosity_and_pressure.h"
#include "fluidity/viscosity/testing/gpu_rate_point_mirror.h"
#include "fluidity/viscosity/testing/rate_point_fixture.h"
#include "fluidity/viscosity/viscosity_buffers.h"
#include "fluidity/viscosity/viscosity_error.h"

namespace fluidity::viscosity::testing {

// The free solid room of the equations' twin of a step whose CPU equation inputs are `cpu_inputs`: exactly its free
// solids and its pushes. The twin is built again every step, from that step's inputs, so the room always fits; the
// default room of the pressure tests' mirror (64 pushes) is far below a design-size cube's 384. A CPU test reads it to
// check the room without a GPU.
pressure::GpuMirrorFreeSolidRoom ComputeTwinFreeSolidRoom(const pressure::EquationInputs& cpu_inputs);

// A held scene stepped on the GPU. Held by a unique_ptr: the arrays of the call point into it. The fixture must outlive
// it, and nothing else may step the fixture (the run changes the fixture's scene at the start of each step).
class GpuSceneRun {
 public:
  GpuSceneRun(const GpuSceneRun&) = delete;
  GpuSceneRun& operator=(const GpuSceneRun&) = delete;
  ~GpuSceneRun();

  // Copies the rate points' inputs of `fixture` to the GPU, with buffers of the room `room` gives. Null, with a gtest
  // failure recorded, when a piece fails to build or copy. The fixture must hold its scene at the first step: no step
  // started yet.
  static std::unique_ptr<GpuSceneRun> Build(RatePointFixture& fixture, RatePointRoom room = {});

  // Starts the next step of the held scene and solves it on the GPU: the velocity before pressure, the free solids'
  // motion and the near faces' velocity are what the step before solved (the scene's own at the first step) with
  // gravity added, as RunViscousSceneSteps does; then SolveViscosityAndPressure with the GPU buffers. On success
  // pressure(), velocity_after_pressure() and free_solid_motion() hold the step's values; the step's viscous push is in
  // the result, a span over buffers() that the next step overwrites.
  //
  // Fails: the failure of the step's start or of the solve, as RunViscousSceneSteps gives it; from the equations' twin
  //   (BuildEquationTwin) kOutOfMemory when it does not allocate or copy, kInternalFault when its grid does not build,
  //   and the mapped failure of BuildPressureEquations (kBadInput for an input it rejects); kInternalFault when the
  //   solved values do not read back. Each comes with a gtest failure recorded, so a fault of the harness differs from
  //   a scene's kBadInput. A step that fails after its start has changed the fixture's scene (gravity added, the
  //   carries applied) and step_count() does not advance, so a second call would add them again: build a new run from
  //   a new fixture instead.
  std::expected<ViscosityResult, ViscosityFailure> SolveNextStep(const ViscositySettings& settings);

  // How many steps have succeeded.
  [[nodiscard]] int step_count() const {
    return step_count_;
  }

  // Seconds of the last step's call of SolveViscosityAndPressure alone (the copies of the step's start and of the
  // equations' twin are not in it), and of the start and the twin before it.
  [[nodiscard]] double solve_seconds() const {
    return solve_seconds_;
  }
  [[nodiscard]] double start_seconds() const {
    return start_seconds_;
  }

  // The pressure of each cell place after the last step, copied from the GPU. Empty before the first step.
  [[nodiscard]] std::span<const double> pressure() const;

  // The velocity of each face place after the last step, copied from the GPU. Empty before the first step.
  [[nodiscard]] std::span<const double> velocity_after_pressure() const;

  // V (m/s) then Omega (rad/s) of each free solid after the last step, six for each.
  [[nodiscard]] std::span<const double> free_solid_motion() const;

  // The viscosity buffers on the GPU that the solves use.
  [[nodiscard]] const ViscosityBuffers& buffers() const {
    return *rate_mirror_->buffers;
  }

  // The scene the run steps.
  [[nodiscard]] RatePointFixture& fixture() const {
    return fixture_;
  }

 private:
  explicit GpuSceneRun(RatePointFixture& fixture) : fixture_(fixture) {
  }

  // Builds the twin of the equations of the held scene on the GPU, and the arrays one solve writes there. Fails, with a
  // gtest failure recorded: kOutOfMemory when the twin or its arrays do not allocate or copy; kInternalFault when the
  // twin's grid does not build; the mapped failure of BuildPressureEquations otherwise (kBadInput for an input it
  // rejects, whose pressure error the gtest failure prints).
  std::expected<void, ViscosityFailure> BuildEquationTwin();

  // Reads the pressure and the velocity the solve wrote on the GPU into the CPU arrays of `held_solved_`.
  bool ReadSolvedArrays();

  RatePointFixture& fixture_;
  std::unique_ptr<GpuRatePointMirror> rate_mirror_;
  // The values of the last step on the CPU, and the CPU memory that the call writes the coupling outputs to.
  std::unique_ptr<HeldSolvedArrays> held_solved_;
  // The twin of the equations, built again every step. Declared in the order they are destroyed in reverse: the arrays
  // and the equations are pieces of the twin's memory.
  std::unique_ptr<pressure::GpuEquationMirror> equation_twin_;
  std::optional<pressure::PressureEquations> gpu_equations_;
  std::optional<grid::CellValues<double>> gpu_pressure_;
  std::optional<grid::FaceValues<double>> gpu_velocity_;
  pressure::SolvedArrays gpu_arrays_;
  std::size_t cell_place_count_ = 0;
  std::size_t face_place_count_ = 0;
  int step_count_ = 0;
  double solve_seconds_ = 0;
  double start_seconds_ = 0;
};

}  // namespace fluidity::viscosity::testing
