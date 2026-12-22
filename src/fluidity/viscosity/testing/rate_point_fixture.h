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
// Owns:    HeldAmounts, HeldBuffers, HeldBufferLimits, FindCoefficientOfPoint, RatePointFixture, BuildHeldAmounts,
//          BuildHeldBuffers, BuildRatePointFixture, ApplyRatePointsAndWorkArrays
// Uses:    CPU-only guard (base/cpu_only.h), ViscousScene and the settings structs
//          (viscosity/testing/viscosity_scenes.h), RatePointInputs (viscosity/rate_points.h), EdgeShearInputs
//          (viscosity/rate_point_steps.h), ViscosityBuffers (viscosity/viscosity_buffers.h), HeldFaceValues
//          (pressure/testing/held_values.h)
// Used by: the tests of the fitted rate points, never the library itself
// Read:    docs/method-paper/fluidity-method.typ <sec-viscosity-rate-points>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <cstddef>
#include <cstdint>
#include <expected>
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
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/testing/held_values.h"
#include "fluidity/transfer/cells_from_particles.h"
#include "fluidity/viscosity/deformation_rate.h"
#include "fluidity/viscosity/rate_point_steps.h"
#include "fluidity/viscosity/rate_points.h"
#include "fluidity/viscosity/testing/viscosity_scenes.h"
#include "fluidity/viscosity/viscosity_buffers.h"
#include "fluidity/viscosity/viscosity_error.h"

namespace fluidity::viscosity::testing {

// The cell amounts of the tests: arrays bound to the grid, with the memory they live in. Declared first, so the memory
// is destroyed after the arrays.
struct HeldAmounts {
  std::unique_ptr<RunMemory> run_memory;
  transfer::CellsFromParticles amounts;
};

// Builds cell amounts of one ingredient for `staggered_grid`, valid for `step_try`, every amount 0. Empty when the
// memory or the binding fails.
std::optional<HeldAmounts> BuildHeldAmounts(const grid::StaggeredGrid& staggered_grid, std::uint64_t step_try);

// The viscosity buffers of the tests with the memory they live in.
struct HeldBuffers {
  std::unique_ptr<RunMemory> run_memory;
  std::unique_ptr<ViscosityBuffers> buffers;
};

// How many rate points and coefficients a set of buffers has room for; a count of 0 gives the room for
// kMaxRatePointsPerCell points in every cell and kMaxFacesPerRatePoint coefficients in every point. The solids and the
// ingredients have the room of the fixture's scenes (4 solids, 1 ingredient) unless a count is given;
// BuildRatePointFixture gives the room of its scene: its solids and its one ingredient.
struct HeldBufferLimits {
  std::int64_t max_rate_point_count = 0;
  std::int64_t max_coefficient_count = 0;
  std::uint32_t max_solids = 4;
  std::uint32_t max_ingredients = 1;
};

// Builds buffers for `staggered_grid` with the room `limits` give. Empty when the memory or the buffers fail.
std::optional<HeldBuffers> BuildHeldBuffers(const grid::StaggeredGrid& staggered_grid, HeldBufferLimits limits = {});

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

// Builds a fixture for `settings`: one ingredient of 1 Pa s, a particle volume equal to the filled volume in every
// cell, and the face inertia of the scene's equations. Gives null when a piece does not build.
template <typename Settings>
std::unique_ptr<RatePointFixture> BuildRatePointFixture(const Settings& settings) {
  std::expected<std::unique_ptr<ViscousScene>, pressure::PressureFailure> scene = BuildViscousScene(settings);
  if (!scene.has_value()) {
    return nullptr;
  }
  auto fixture = std::make_unique<RatePointFixture>();
  fixture->scene = std::move(*scene);
  const grid::StaggeredGrid& staggered_grid = fixture->staggered_grid();
  fixture->geometry = fixture->scene->pressure_scene->geometry;
  std::optional<HeldAmounts> amounts = BuildHeldAmounts(staggered_grid, fixture->geometry.step_try);
  HeldBufferLimits limits;
  limits.max_solids = static_cast<std::uint32_t>(fixture->scene->solids.size());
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
