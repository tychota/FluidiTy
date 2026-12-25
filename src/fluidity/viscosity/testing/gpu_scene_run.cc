#include "fluidity/viscosity/testing/gpu_scene_run.h"

#include <gtest/gtest.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/run_on.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_error_message.h"
#include "fluidity/pressure/pressure_solve.h"
#include "fluidity/pressure/testing/gpu_equation_mirror.h"
#include "fluidity/viscosity/pressure_failure_mapping.h"
#include "fluidity/viscosity/rate_points.h"
#include "fluidity/viscosity/solve_viscosity_and_pressure.h"
#include "fluidity/viscosity/testing/gpu_rate_point_mirror.h"
#include "fluidity/viscosity/testing/rate_point_fixture.h"
#include "fluidity/viscosity/viscosity_error.h"

namespace fluidity::viscosity::testing {
namespace {

// The arrays of the equations' twin that the call needs: one cell array (the pressure) and one face array (the
// velocity), and two more of room. Each array has room for a double at each face place, 240 / 64 of them for each cell
// place, so the twin keeps 4 x 8 B x 240 / 64 = 120 bytes of work arrays for each cell place instead of the 1,440 bytes
// of the default 48.
constexpr std::size_t kTwinWorkArrayCount = 4;

}  // namespace

pressure::GpuMirrorFreeSolidRoom ComputeTwinFreeSolidRoom(const pressure::EquationInputs& cpu_inputs) {
  return {
      .max_free_solids = static_cast<std::uint32_t>(cpu_inputs.free_solids.size()),
      .max_free_solid_pushes = static_cast<std::uint32_t>(cpu_inputs.free_solid_pushes.size()),
  };
}

GpuSceneRun::~GpuSceneRun() = default;

std::unique_ptr<GpuSceneRun> GpuSceneRun::Build(RatePointFixture& fixture, RatePointRoom room) {
  std::unique_ptr<GpuSceneRun> run(new GpuSceneRun(fixture));
  const grid::StaggeredGrid& cpu_grid = fixture.staggered_grid();
  run->cell_place_count_ = std::size_t{cpu_grid.counts().cell_blocks} * grid::kCellPlacesPerBlock;
  run->face_place_count_ = std::size_t{cpu_grid.counts().cell_blocks} * grid::kFacePlacesPerBlock;
  run->held_solved_ = BuildHeldSolvedArrays(fixture);
  EXPECT_NE(run->held_solved_, nullptr);
  if (run->held_solved_ == nullptr) {
    return nullptr;
  }
  HeldBufferLimits limits = ComputeBufferLimitsOfRoom(cpu_grid, room);
  limits.max_solids = static_cast<std::uint32_t>(fixture.scene->solids.size());
  run->rate_mirror_ = BuildGpuRatePointMirror(fixture, limits);
  if (run->rate_mirror_ == nullptr) {
    return nullptr;
  }
  return run;
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
std::expected<void, ViscosityFailure> GpuSceneRun::BuildEquationTwin() {
  // The arrays and the equations of the step before are pieces of the old twin: they go first, then the twin.
  gpu_velocity_.reset();
  gpu_pressure_.reset();
  gpu_equations_.reset();
  equation_twin_.reset();
  const grid::StaggeredGrid& cpu_grid = fixture_.staggered_grid();
  const std::vector<grid::CellId> active_cells = FindActiveCells(cpu_grid);
  const grid::GridInputs grid_inputs = {
      .frame = cpu_grid.tables(RunOn::kCpu).frame,
      .active_cells = active_cells,
      .version = cpu_grid.version(),
  };
  const grid::GridSettings grid_settings = {.max_cell_blocks = cpu_grid.counts().cell_blocks, .run_on = RunOn::kGpu};
  std::expected<grid::TestGrid, grid::GridFailure> twin_grid = grid::BuildTestGrid(grid_inputs, grid_settings);
  EXPECT_TRUE(twin_grid.has_value());
  if (!twin_grid.has_value()) {
    // The CPU grid built, so a grid the GPU cannot rebuild from the same inputs is a fault of the harness.
    return std::unexpected(ViscosityFailure{.error = ViscosityError::kInternalFault});
  }
  const pressure::EquationInputs cpu_inputs = BuildStepEquationInputs(*fixture_.scene);
  equation_twin_ = pressure::BuildGpuEquationMirror(
      std::move(*twin_grid),
      cpu_inputs,
      kTwinWorkArrayCount,
      ComputeTwinFreeSolidRoom(cpu_inputs)
  );
  EXPECT_NE(equation_twin_, nullptr);
  if (equation_twin_ == nullptr) {
    return std::unexpected(ViscosityFailure{.error = ViscosityError::kOutOfMemory});
  }
  std::expected<pressure::PressureEquations, pressure::PressureFailure> equations =
      pressure::BuildPressureEquations(equation_twin_->inputs, *equation_twin_->held.buffers);
  EXPECT_TRUE(equations.has_value()) << "the equations of the twin: pressure error "
                                     << (equations.has_value() ? 0 : static_cast<int>(equations.error().error)) << " "
                                     << (equations.has_value() ? "" : ToName(equations.error().error));
  if (!equations.has_value()) {
    // The mapping keeps the error: kBadInput for an input the equations reject, kOutOfMemory for a lack of memory.
    return std::unexpected(ToViscosityFailure(equations.error()));
  }
  gpu_equations_ = *equations;
  const std::vector<double> cell_zeros(cell_place_count_, 0.0);
  const std::vector<double> face_zeros(face_place_count_, 0.0);
  gpu_pressure_ = pressure::BuildGpuCellValues<double>(*equation_twin_, cell_zeros);
  gpu_velocity_ = pressure::BuildGpuFaceValues<double>(*equation_twin_, face_zeros);
  EXPECT_TRUE(gpu_pressure_.has_value() && gpu_velocity_.has_value());
  if (!gpu_pressure_.has_value() || !gpu_velocity_.has_value()) {
    return std::unexpected(ViscosityFailure{.error = ViscosityError::kOutOfMemory});
  }
  gpu_arrays_ = held_solved_->arrays;
  gpu_arrays_.pressure = &*gpu_pressure_;
  gpu_arrays_.velocity_after_pressure = &*gpu_velocity_;
  return {};
}

bool GpuSceneRun::ReadSolvedArrays() {
  if (!held_solved_->pressure.has_value() || !held_solved_->velocity_after_pressure.has_value()) {
    ADD_FAILURE() << "the CPU arrays of the solved values are missing";
    return false;
  }
  if (!gpu_pressure_.has_value() || !gpu_velocity_.has_value()) {
    ADD_FAILURE() << "the GPU arrays of the solved values are missing";
    return false;
  }
  double* const pressure_on_cpu = held_solved_->pressure->values.data();
  double* const velocity_on_cpu = held_solved_->velocity_after_pressure->values.data();
  const bool is_pressure_read =
      ReadBuffer<double>(gpu_pressure_->buffer(), std::span<double>(pressure_on_cpu, cell_place_count_)).has_value();
  const bool is_velocity_read =
      ReadBuffer<double>(gpu_velocity_->buffer(), std::span<double>(velocity_on_cpu, face_place_count_)).has_value();
  EXPECT_TRUE(is_pressure_read);
  EXPECT_TRUE(is_velocity_read);
  return is_pressure_read && is_velocity_read;
}

std::expected<ViscosityResult, ViscosityFailure> GpuSceneRun::SolveNextStep(const ViscositySettings& settings) {
  const auto start_time = std::chrono::steady_clock::now();
  const bool is_first_step = step_count_ == 0;
  const grid::FaceValues<double>* last_velocity = nullptr;
  if (!is_first_step && held_solved_->velocity_after_pressure.has_value()) {
    last_velocity = &held_solved_->velocity_after_pressure->values;
  }
  const std::span<const double> last_sealed_gas_pressure =
      is_first_step ? std::span<const double>() : std::span<const double>(held_solved_->arrays.sealed_gas_pressure);
  const std::span<const double> last_free_solid_motion =
      is_first_step ? std::span<const double>() : std::span<const double>(held_solved_->extra.free_solid_motion);
  const std::span<const double> last_material_face_velocity = is_first_step
      ? std::span<const double>()
      : std::span<const double>(held_solved_->extra.material_face_velocity_after_solve);
  const std::expected<void, ViscosityFailure> started = ApplyStepStart(
      fixture_,
      last_velocity,
      last_sealed_gas_pressure,
      last_free_solid_motion,
      last_material_face_velocity
  );
  if (!started.has_value()) {
    return std::unexpected(started.error());
  }
  if (const std::expected<void, ViscosityFailure> twin = BuildEquationTwin(); !twin.has_value()) {
    return std::unexpected(twin.error());
  }
  // The solve takes the face inertia and the free solids' motion from the equations, and the velocity before pressure
  // from the twin's array, which the equations view.
  ViscosityInputs inputs;
  inputs.rate_point_inputs = rate_mirror_->inputs();
  inputs.rate_point_inputs.face_inertia = nullptr;
  inputs.rate_point_inputs.free_solid_motion_before_pressure = {};
  inputs.rate_point_inputs.velocity_before_pressure = &equation_twin_->velocity_before_pressure;
  inputs.rate_point_inputs.material_faces = fixture_.scene->material_faces;
  inputs.rate_point_inputs.free_solids = fixture_.scene->free_solids;
  if (!gpu_equations_.has_value()) {
    return std::unexpected(ViscosityFailure{.error = ViscosityError::kInternalFault});
  }
  inputs.pressure_equations = &*gpu_equations_;
  inputs.pressure_buffers = equation_twin_->held.buffers.get();
  inputs.blocking_material_faces = fixture_.scene->blocking_faces;
  const auto solve_start_time = std::chrono::steady_clock::now();
  start_seconds_ = std::chrono::duration<double>(solve_start_time - start_time).count();
  const std::expected<ViscosityResult, ViscosityFailure> result =
      SolveViscosityAndPressure(inputs, settings, nullptr, *rate_mirror_->buffers, gpu_arrays_, held_solved_->extra);
  solve_seconds_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - solve_start_time).count();
  if (!result.has_value()) {
    return result;
  }
  held_solved_->arrays.step_try = gpu_arrays_.step_try;
  if (!ReadSolvedArrays()) {
    return std::unexpected(ViscosityFailure{.error = ViscosityError::kInternalFault});
  }
  ++step_count_;
  return result;
}

std::span<const double> GpuSceneRun::pressure() const {
  if (step_count_ == 0 || !held_solved_->pressure.has_value()) {
    return {};
  }
  return {held_solved_->pressure->values.data(), cell_place_count_};
}

std::span<const double> GpuSceneRun::velocity_after_pressure() const {
  if (step_count_ == 0 || !held_solved_->velocity_after_pressure.has_value()) {
    return {};
  }
  return {held_solved_->velocity_after_pressure->values.data(), face_place_count_};
}

std::span<const double> GpuSceneRun::free_solid_motion() const {
  return held_solved_->extra.free_solid_motion;
}

}  // namespace fluidity::viscosity::testing
