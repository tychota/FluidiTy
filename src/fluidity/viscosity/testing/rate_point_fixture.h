// Test-only: a scene with the cell amounts, the buffers and the face inertia that BuildRatePoints needs.
//
// Purpose: give the tests of the fitted rate points one set-up, so each starts from a scene, calls BuildRatePoints or
//   a step of rate_point_steps.h on it and reads the result, and none repeats the memory for the amounts and the
//   buffers.
//
// Idea: BuildRatePoints reads a geometry, the cell amounts of the liquid (one ingredient of 1 Pa s, a particle volume
//   equal to the filled volume in every cell), the face inertia of the scene's equations, the solids and the velocity
//   before pressure, and writes into ViscosityBuffers. A RatePointFixture holds all of them, the memory first so that
//   it is destroyed last. The steps of rate_point_steps.h read the same arrays through EdgeShearInputs, which
//   ToStepInputs builds with the viscosity the scene states for every cell.
//   Example: BuildRatePointFixture(ClosedBoxSettings{.n = 4}) is 4^3 cells of 0.01 m full of liquid at rest.
//
// Owns:    HeldAmounts, HeldBuffers, HeldBufferLimits, RatePointRoom, ComputeBufferLimitsOfRoom,
//          FindCoefficientOfPoint, RatePointFixture, BuildHeldAmounts, BuildHeldBuffers, BuildRatePointFixture,
//          ApplyRatePointsAndWorkArrays, HeldSolvedArrays, BuildHeldSolvedArrays, ApplyLiquidViscosity,
//          ApplyTwoLiquids, BuildStepEquationInputs, ApplyStepStart, RunViscousSceneSteps
// Uses:    CPU-only guard (base/cpu_only.h), ViscousScene and the settings structs
//          (viscosity/testing/viscosity_scenes.h), RatePointInputs (viscosity/rate_points.h), EdgeShearInputs
//          (viscosity/rate_point_steps.h), ViscosityBuffers (viscosity/viscosity_buffers.h), HeldFaceValues
//          (pressure/testing/held_values.h)
// Used by: the tests of the fitted rate points and of the joint solve, never the library itself
// Read:    docs/method-paper/fluidity-method.typ <sec-viscosity-rate-points>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "fluidity/base/run_memory.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/pressure/flow_imbalance.h"
#include "fluidity/pressure/geometry_snapshot.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_solve.h"
#include "fluidity/pressure/testing/held_values.h"
#include "fluidity/transfer/cells_from_particles.h"
#include "fluidity/viscosity/deformation_rate.h"
#include "fluidity/viscosity/rate_point_steps.h"
#include "fluidity/viscosity/rate_points.h"
#include "fluidity/viscosity/solve_viscosity_and_pressure.h"
#include "fluidity/viscosity/testing/viscosity_scenes.h"
#include "fluidity/viscosity/viscosity_buffers.h"
#include "fluidity/viscosity/viscosity_error.h"

namespace fluidity::viscosity::testing {

// The cell amounts of the tests: arrays bound to the grid, with the memory they live in. Declared first, so the memory
// is destroyed after the arrays. The move assignment empties the old arrays before it lets the old memory go: the
// member-wise one would free the memory while its pieces still live (RunMemory requires its pieces gone first).
struct HeldAmounts {
  HeldAmounts() = default;
  HeldAmounts(const HeldAmounts&) = delete;
  HeldAmounts& operator=(const HeldAmounts&) = delete;
  HeldAmounts(HeldAmounts&& other) noexcept = default;
  HeldAmounts& operator=(HeldAmounts&& other) noexcept;
  ~HeldAmounts() = default;

  std::unique_ptr<RunMemory> run_memory;
  transfer::CellsFromParticles amounts;
};

// Builds cell amounts of one ingredient for `staggered_grid`, valid for `step_try`, every amount 0. Empty when the
// memory or the binding fails.
std::optional<HeldAmounts> BuildHeldAmounts(const grid::StaggeredGrid& staggered_grid, std::uint64_t step_try);

// The viscosity buffers of the tests with the memory they live in. As HeldAmounts, the move assignment lets the old
// buffers go before the old memory.
struct HeldBuffers {
  HeldBuffers() = default;
  HeldBuffers(const HeldBuffers&) = delete;
  HeldBuffers& operator=(const HeldBuffers&) = delete;
  HeldBuffers(HeldBuffers&& other) noexcept = default;
  HeldBuffers& operator=(HeldBuffers&& other) noexcept;
  ~HeldBuffers() = default;

  std::unique_ptr<RunMemory> run_memory;
  std::unique_ptr<ViscosityBuffers> buffers;
};

// How many rate points and coefficients a set of buffers has room for; a count of 0 gives the room for
// kMaxRatePointsPerCell points in every cell and kMaxFacesPerRatePoint coefficients in every point. The solids and the
// ingredients have the room of the fixture's scenes (4 solids, 1 ingredient) unless a count is given;
// BuildRatePointFixture gives the room of its scene: its solids, its one ingredient and its sealed gas blobs. The
// sealed gas blobs of a direct call of BuildHeldBuffers are none unless a count is given.
struct HeldBufferLimits {
  std::int64_t max_rate_point_count = 0;
  std::int64_t max_coefficient_count = 0;
  std::uint32_t max_solids = 4;
  std::uint32_t max_material_faces = 0;
  std::uint32_t max_free_solids = 0;
  std::uint32_t max_ingredients = 1;
  std::uint32_t max_sealed_gas_blobs = 0;
};

// Builds buffers for `staggered_grid` with the room `limits` give. Empty when the memory or the buffers fail.
std::optional<HeldBuffers> BuildHeldBuffers(const grid::StaggeredGrid& staggered_grid, HeldBufferLimits limits = {});

// How much room the buffers of a big scene keep for rate points: rate points for each cell place and coefficients for
// each rate point. 0 keeps the most the module allows, kMaxRatePointsPerCell and kMaxFacesPerRatePoint, which takes
// about 7 kB for each cell place and is too much for a scene of a million cells. A scene that needs more than it gives
// fails BuildRatePoints with kBuffersTooSmall, so a count that is too small shows at once.
struct RatePointRoom {
  std::int64_t rate_points_per_cell = 0;
  std::int64_t coefficients_per_rate_point = 0;
};

// The counts `room` gives for the cell places of `staggered_grid`, as the two counts of HeldBufferLimits; both are 0
// (the default room) for a room of 0.
HeldBufferLimits ComputeBufferLimitsOfRoom(const grid::StaggeredGrid& staggered_grid, RatePointRoom room);

// The coefficient of entry `entry` of `point` in `coefficients` (the plain ones of a snapshot).
inline const FaceCoefficient& FindCoefficientOfPoint(
    const std::vector<FaceCoefficient>& coefficients,
    const DeformationRatePoint& point,
    std::int32_t entry
) {
  return coefficients[static_cast<std::size_t>(point.first_coefficient) + static_cast<std::size_t>(entry)];
}

// A scene with the amounts, the buffers and the face inertia of its equations, to build its rate points. Held by a
// unique_ptr: the inputs point into it.
struct RatePointFixture {
  std::unique_ptr<ViscousScene> scene;
  HeldAmounts held_amounts;
  HeldBuffers held_buffers;
  std::optional<pressure::HeldFaceValues<double>> face_inertia;
  // The geometry the inputs read: the scene's.
  pressure::GeometrySnapshot geometry;
  std::vector<double> ingredient_viscosity;
  const transfer::CellsFromParticles* amounts_pointer = nullptr;

  [[nodiscard]] const grid::StaggeredGrid& staggered_grid() const {
    return scene->pressure_scene->test_grid.grid;
  }
  [[nodiscard]] ViscosityBuffers& buffers() const {
    return *held_buffers.buffers;
  }
  // The velocity before pressure of the scene, which a test writes to set a field.
  [[nodiscard]] grid::FaceValues<double>& velocity_before_pressure() const {
    return scene->pressure_scene->arrays.velocity_before_pressure;
  }

  // The face inertia of the fixture's values, null when it holds none.
  [[nodiscard]] const grid::FaceValues<double>* face_inertia_values() const {
    return face_inertia.has_value() ? &face_inertia->values : nullptr;
  }

  // The data of the face inertia, null when it holds none.
  [[nodiscard]] const double* face_inertia_data() const {
    return face_inertia.has_value() ? face_inertia->values.data() : nullptr;
  }

  // The pressure buffers that built the scene's equations.
  [[nodiscard]] pressure::PressureBuffers& pressure_buffers() const {
    return *scene->pressure_scene->held.buffers;
  }

  // The inputs of the joint solve over the whole grid: the rate point inputs with no face inertia and no motion of the
  // free solids before pressure (the solve takes both from the equations), with the scene's near faces and free
  // solids, the scene's equations and the buffers that built them, and the scene's blocking-material faces.
  [[nodiscard]] ViscosityInputs ToViscosityInputs() const {
    ViscosityInputs viscosity_inputs;
    viscosity_inputs.rate_point_inputs = inputs();
    viscosity_inputs.rate_point_inputs.face_inertia = nullptr;
    viscosity_inputs.rate_point_inputs.free_solid_motion_before_pressure = {};
    viscosity_inputs.pressure_equations = &scene->equations;
    viscosity_inputs.pressure_buffers = &pressure_buffers();
    viscosity_inputs.blocking_material_faces = scene->blocking_faces;
    return viscosity_inputs;
  }

  // The inputs of a call over the blocks of `block_range`.
  [[nodiscard]] RatePointInputs inputs(grid::CellBlockRange block_range) const {
    return {
        .grid = &staggered_grid(),
        .block_range = block_range,
        .geometry = &geometry,
        .cells_from_particles = std::span<const transfer::CellsFromParticles* const>(&amounts_pointer, 1),
        .ingredient_viscosity = ingredient_viscosity,
        .solids = scene->solids,
        .solid_slip_length = scene->solid_slip_length,
        .material_faces = scene->material_faces,
        .free_solids = scene->free_solids,
        .free_solid_motion_before_pressure = scene->free_solid_motion_before_pressure,
        .face_inertia = face_inertia.has_value() ? &face_inertia->values : nullptr,
        .velocity_before_pressure = &velocity_before_pressure(),
        .step_duration = scene->step_duration,
    };
  }

  // The inputs of a call over the whole grid.
  [[nodiscard]] RatePointInputs inputs() const {
    return inputs(staggered_grid().all_blocks());
  }

  // The inputs of the steps of rate_point_steps.h over the whole grid, reading the scene's arrays. `cell_viscosity`
  // is filled with the viscosity the scene states for every cell place and must outlive the result, which points
  // into it.
  [[nodiscard]] EdgeShearInputs ToStepInputs(std::vector<double>& cell_viscosity) const;
};

// Builds the rate points of `fixture` over the whole grid, then binds the buffers' face_inertia, velocity_diagonal,
// error, scaled_error, direction and operator_output to the fixture's grid, fills face_inertia with the inertia of the
// scene's equations (the array the rate points were built with) and every other of the five with 0, as the joint solve
// leaves them before its first inner solve. The one set-up of the tests of the two passes and of the inner solve.
//
// Fails: the failure of BuildRatePoints; kBadInput when the fixture holds no face inertia or an array does not bind.
std::expected<void, ViscosityFailure> ApplyRatePointsAndWorkArrays(RatePointFixture& fixture);

// The arrays one joint solve writes, with the memory they live in. Held by a unique_ptr: `arrays` points into it.
struct HeldSolvedArrays {
  std::optional<pressure::HeldCellValues<double>> pressure;
  std::optional<pressure::HeldFaceValues<double>> velocity_after_pressure;
  std::vector<double> sealed_gas_pressure;  // Pa above the atmosphere, one for each sealed gas blob of the scene.
  std::vector<double> blocking_material_velocity;  // m/s, one for each blocking-material face of the scene.
  std::vector<double> material_face_velocity;  // m/s, one for each near material face of the scene.
  std::vector<double> free_solid_motion;  // V then Omega, 6 for each free solid of the scene.
  pressure::SolvedArrays arrays;
  ViscousCouplingArrays extra;  // The two coupling spans over the vectors above.
};

// Builds the arrays of one joint solve for `staggered_grid`, every value 0 and the mark 0, with room for the
// pressure of each of `sealed_gas_blob_count` sealed gas blobs (arrays.sealed_gas_pressure is a span over it). Null
// when a piece does not build.
std::unique_ptr<HeldSolvedArrays>
BuildHeldSolvedArrays(const grid::StaggeredGrid& staggered_grid, std::size_t sealed_gas_blob_count = 0);

// As above, with room for what the scene of `fixture` gives: its sealed gas blobs, blocking-material faces, near
// material faces and free solids (arrays.blocking_material_velocity_after_pressure and extra are spans over the held
// vectors). Null when a piece does not build.
std::unique_ptr<HeldSolvedArrays> BuildHeldSolvedArrays(const RatePointFixture& fixture);

// Gives the liquid of `fixture` the viscosity `viscosity` (Pa s): its one ingredient, and the scene's viscosity of
// every cell that holds liquid. For the scenes of one liquid; BuildRatePointFixture gives 1 Pa s.
void ApplyLiquidViscosity(RatePointFixture& fixture, double viscosity);

// Gives `fixture` two liquids: ingredient 0 at 1 Pa s in the cells where the scene's viscosity is 1 Pa s, ingredient 1
// at `upper_viscosity` in every other cell with liquid. The fixture holds one ingredient; this replaces its cell
// amounts and its buffers by ones that hold two, with the room of its scene (its solids, near faces, free solids and
// sealed gas blobs, and the default room of rate points). For the two-viscosity scenes, whose cell viscosity is 1 Pa s
// below the change and the ratio above it. False when a piece does not build (the fixture is then unchanged).
bool ApplyTwoLiquids(RatePointFixture& fixture, double upper_viscosity);

// The equations' inputs of the held scene at the start of a step: the scene's own inputs with its blocking-material
// faces, its sealed gas blobs (when it has them) and the motion of its free solids before pressure. The spans and the
// pointers view `scene`, which must outlive the result. ApplyStepStart builds the scene's equations from them, and a
// test that copies the scene to the GPU copies them.
pressure::EquationInputs BuildStepEquationInputs(ViscousScene& scene);

// Starts one step of the held scene, which keeps the pose and the geometry it was built with: the velocity before
// pressure of each solved face (face inertia above 0) becomes `last_velocity` there (null: its own value) plus gravity
// x step duration along -z on a z face; a given face keeps its value. Then rebuilds the scene's equations from the held
// geometry and the new velocity before pressure, with everything the scene gave the first build: the blocking-material
// faces, the sealed gas blobs and the motion of the free solids before pressure. The blobs are carried: the carried
// pressure of blob j becomes `last_sealed_gas_pressure[j]` (the q the step before solved; empty: the blob's own value),
// and the gas volume and the heat and boundary rates stay as the scene built them (it holds the geometry of its first
// step). The free solids are carried: the motion of free solid s before pressure becomes `last_free_solid_motion[6 s
// .. 6 s + 5]` (the motion the step before solved) plus gravity x step duration along -z on its velocity (empty: the
// scene's own motion, unchanged), and the flow through the pieces each free cube of the scene closes follows that
// motion (ApplyFreeSolidFlows). The near material faces are carried: for near face f, `last_material_face_velocity[f]`
// is the w the step before solved (empty: the face keeps the velocity the scene gave it). A face with a spring
// (ViscousScene::material_face_spring_stiffness above 0), of any axis, first moves its extension by step duration x w,
// and then its velocity before pressure is w - step duration x stiffness x extension / face mass, less gravity x step
// duration on a z face only; a face with no spring is w, less that gravity term on a z face. The velocity of the near
// face and of the blocking-material face behind it (the one-source rule of ViscousMaterialFace) get the same bits.
//
// Requires: `last_velocity`, when given, is bound to the fixture's grid.
// Fails: kBadInput when `last_sealed_gas_pressure` is not empty and does not hold one value for each sealed gas blob of
//   the scene, `last_free_solid_motion` is not empty and does not hold six values for each free solid,
//   `last_material_face_velocity` is not empty and does not hold one value for each near face, or the scene's spring
//   stiffness is above 0 and `material_face_extension` does not hold one value for each near face (nothing is
//   changed); else the failure of BuildPressureEquations, as a ViscosityFailure. A blocking-material face's coverage
//   volume rate stays as the scene gave it: the held geometry does not move.
std::expected<void, ViscosityFailure> ApplyStepStart(
    RatePointFixture& fixture,
    const grid::FaceValues<double>* last_velocity,
    std::span<const double> last_sealed_gas_pressure = {},
    std::span<const double> last_free_solid_motion = {},
    std::span<const double> last_material_face_velocity = {}
);

// Runs `step_count` steps of the held scene: ApplyStepStart (with the velocity after pressure, the sealed gas pressure,
// the free solids' motion and the near faces' w of the step before, none at the first), then SolveViscosityAndPressure
// into `solved`. These of the last step stay in `solved`, which holds room for what the scene gives
// (BuildHeldSolvedArrays of the fixture). Gives the result of each step, or the failure of the first step that fails.
// `after_each_step`, when not empty, is called with the index of the step (from 0) after its solve, to change what the
// held scene gives the next step (the volume of a gas blob, a given face's velocity); it reads `solved`.
std::expected<std::vector<ViscosityResult>, ViscosityFailure> RunViscousSceneSteps(
    RatePointFixture& fixture,
    HeldSolvedArrays& solved,
    int step_count,
    const ViscositySettings& settings,
    const std::function<void(int step_index)>& after_each_step = {}
);

// Builds a fixture for `settings`: one ingredient of 1 Pa s, a particle volume equal to the filled volume in every
// cell, and the face inertia of the scene's equations. Gives null when a piece does not build.
// `room` limits the rate point buffers (RatePointRoom).
template <typename Settings>
std::unique_ptr<RatePointFixture> BuildRatePointFixture(const Settings& settings, RatePointRoom room = {}) {
  std::expected<std::unique_ptr<ViscousScene>, pressure::PressureFailure> scene = BuildViscousScene(settings);
  if (!scene.has_value()) {
    return nullptr;
  }
  auto fixture = std::make_unique<RatePointFixture>();
  fixture->scene = std::move(*scene);
  const grid::StaggeredGrid& staggered_grid = fixture->staggered_grid();
  fixture->geometry = fixture->scene->pressure_scene->geometry;
  std::optional<HeldAmounts> amounts = BuildHeldAmounts(staggered_grid, fixture->geometry.step_try);
  HeldBufferLimits limits = ComputeBufferLimitsOfRoom(staggered_grid, room);
  limits.max_solids = static_cast<std::uint32_t>(fixture->scene->solids.size());
  limits.max_material_faces = static_cast<std::uint32_t>(fixture->scene->material_faces.size());
  limits.max_free_solids = static_cast<std::uint32_t>(fixture->scene->free_solids.size());
  limits.max_sealed_gas_blobs = static_cast<std::uint32_t>(fixture->scene->sealed_gas_blobs.size());
  std::optional<HeldBuffers> buffers = BuildHeldBuffers(staggered_grid, limits);
  fixture->face_inertia = pressure::BuildHeldFaceValues<double>(staggered_grid, 0.0);
  if (!amounts.has_value() || !buffers.has_value() || !fixture->face_inertia.has_value()) {
    return nullptr;
  }
  if (!pressure::ComputeFaceInertia(fixture->scene->equations, fixture->face_inertia.value().values).has_value()) {
    return nullptr;
  }
  fixture->held_amounts = std::move(*amounts);
  fixture->held_buffers = std::move(*buffers);
  fixture->ingredient_viscosity = {1.0};
  fixture->amounts_pointer = &fixture->held_amounts.amounts;
  const std::size_t cell_places = std::size_t{staggered_grid.counts().cell_blocks} * grid::kCellPlacesPerBlock;
  for (std::size_t place = 0; place < cell_places; ++place) {
    const double filled_volume = fixture->geometry.cells->data()[place].filled_volume;
    fixture->held_amounts.amounts.mass.data()[place] = 1000.0 * filled_volume;
    fixture->held_amounts.amounts.rest_volume.data()[place] = filled_volume;
    fixture->held_amounts.amounts.current_volume.data()[place] = filled_volume;
    fixture->held_amounts.amounts.ingredient_volume.data()[place] = filled_volume;
  }
  return fixture;
}

}  // namespace fluidity::viscosity::testing
