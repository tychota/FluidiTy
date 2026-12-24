#include "fluidity/viscosity/testing/rate_point_fixture.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "fluidity/base/axis.h"
#include "fluidity/base/buffer.h"
#include "fluidity/base/memory_count.h"
#include "fluidity/base/run_memory.h"
#include "fluidity/base/run_on.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/pressure/geometry_snapshot.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_solve.h"
#include "fluidity/pressure/testing/held_values.h"
#include "fluidity/pressure/testing/pressure_scenes.h"
#include "fluidity/transfer/cells_from_particles.h"
#include "fluidity/transfer/transfer_arrays.h"
#include "fluidity/transfer/transfer_error.h"
#include "fluidity/viscosity/deformation_rate.h"
#include "fluidity/viscosity/pressure_failure_mapping.h"
#include "fluidity/viscosity/rate_point_steps.h"
#include "fluidity/viscosity/rate_points.h"
#include "fluidity/viscosity/solve_viscosity_and_pressure.h"
#include "fluidity/viscosity/testing/viscosity_scenes.h"
#include "fluidity/viscosity/viscosity_buffers.h"
#include "fluidity/viscosity/viscosity_error.h"
#include "fluidity/viscosity/viscous_solid_types.h"

namespace fluidity::viscosity::testing {

HeldAmounts& HeldAmounts::operator=(HeldAmounts&& other) noexcept {
  if (this != &other) {
    amounts = transfer::CellsFromParticles{};
    run_memory = std::move(other.run_memory);
    amounts = std::move(other.amounts);
  }
  return *this;
}

HeldBuffers& HeldBuffers::operator=(HeldBuffers&& other) noexcept {
  if (this != &other) {
    buffers.reset();
    run_memory = std::move(other.run_memory);
    buffers = std::move(other.buffers);
  }
  return *this;
}

std::optional<HeldAmounts> BuildHeldAmounts(const grid::StaggeredGrid& staggered_grid, std::uint64_t step_try) {
  constexpr std::uint32_t kIngredientCount = 1;
  const std::uint32_t room = std::max<std::uint32_t>(staggered_grid.counts().cell_blocks, 1);
  const std::size_t cell_places = std::size_t{room} * static_cast<std::size_t>(grid::kCellPlacesPerBlock);
  const std::size_t byte_count = (3 * ComputeRunMemoryPieceBytes(cell_places * sizeof(double)))
      + ComputeRunMemoryPieceBytes(cell_places * kIngredientCount * sizeof(double));
  std::expected<RunMemory, BufferError> block = BuildRunMemory(RunOn::kCpu, byte_count);
  if (!block.has_value()) {
    return std::nullopt;
  }
  HeldAmounts held;
  held.run_memory = std::make_unique<RunMemory>(std::move(*block));
  std::expected<transfer::CellsFromParticles, transfer::TransferFailure> built =
      transfer::BuildCellsFromParticles(RunOn::kCpu, room, kIngredientCount, *held.run_memory);
  if (!built.has_value()) {
    return std::nullopt;
  }
  held.amounts = std::move(*built);
  const bool is_bound = grid::ApplyGridVersion(held.amounts.mass, staggered_grid).has_value()
      && grid::ApplyGridVersion(held.amounts.rest_volume, staggered_grid).has_value()
      && grid::ApplyGridVersion(held.amounts.current_volume, staggered_grid).has_value();
  if (!is_bound) {
    return std::nullopt;
  }
  held.amounts.grid_version = staggered_grid.version();
  held.amounts.step_try = step_try;
  return held;
}

HeldBufferLimits ComputeBufferLimitsOfRoom(const grid::StaggeredGrid& staggered_grid, RatePointRoom room) {
  HeldBufferLimits limits;
  if (room.rate_points_per_cell <= 0) {
    return limits;
  }
  const std::int64_t block_count = std::max<std::int64_t>(staggered_grid.counts().cell_blocks, 1);
  limits.max_rate_point_count = room.rate_points_per_cell * block_count * grid::kCellPlacesPerBlock;
  if (room.coefficients_per_rate_point > 0) {
    limits.max_coefficient_count = limits.max_rate_point_count * room.coefficients_per_rate_point;
  }
  return limits;
}

std::optional<HeldBuffers> BuildHeldBuffers(const grid::StaggeredGrid& staggered_grid, HeldBufferLimits limits) {
  const std::int64_t block_count = std::max<std::int64_t>(staggered_grid.counts().cell_blocks, 1);
  const std::int64_t cell_count = block_count * grid::kCellPlacesPerBlock;
  const std::int64_t point_count =
      limits.max_rate_point_count > 0 ? limits.max_rate_point_count : kMaxRatePointsPerCell * cell_count;
  const std::int64_t coefficient_count =
      limits.max_coefficient_count > 0 ? limits.max_coefficient_count : point_count * kMaxFacesPerRatePoint;
  const ViscosityBufferSettings settings = {
      .run_on = RunOn::kCpu,
      .max_face_count = block_count * grid::kFacePlacesPerBlock,
      .max_cell_count = cell_count,
      .max_rate_point_count = point_count,
      .max_coefficient_count = coefficient_count,
      .max_sealed_gas_blobs = limits.max_sealed_gas_blobs,
      .max_material_faces = limits.max_material_faces,
      .max_free_solids = limits.max_free_solids,
      .max_solids = limits.max_solids,
      .max_ingredients = limits.max_ingredients,
  };
  std::expected<RunMemory, BufferError> block =
      BuildRunMemory(RunOn::kCpu, static_cast<std::size_t>(ComputeViscosityBufferBytes(settings)));
  if (!block.has_value()) {
    return std::nullopt;
  }
  HeldBuffers held;
  held.run_memory = std::make_unique<RunMemory>(std::move(*block));
  std::expected<ViscosityBuffers, ViscosityFailure> built =
      BuildViscosityBuffers(settings, *held.run_memory, *held.run_memory);
  if (!built.has_value()) {
    return std::nullopt;
  }
  held.buffers = std::make_unique<ViscosityBuffers>(std::move(*built));
  return held;
}

std::expected<void, ViscosityFailure> ApplyRatePointsAndWorkArrays(RatePointFixture& fixture) {
  const std::expected<void, ViscosityFailure> built = BuildRatePoints(fixture.inputs(), fixture.buffers());
  if (!built.has_value()) {
    return built;
  }
  if (!fixture.face_inertia.has_value()) {
    return std::unexpected(ViscosityFailure{.error = ViscosityError::kBadInput});
  }
  ViscosityArrays& arrays = fixture.buffers().arrays();
  const std::array<grid::FaceValues<double>*, 6> work_arrays = {
      &arrays.face_inertia,
      &arrays.velocity_diagonal,
      &arrays.error,
      &arrays.scaled_error,
      &arrays.direction,
      &arrays.operator_output,
  };
  for (grid::FaceValues<double>* work_array : work_arrays) {
    if (!grid::ApplyGridVersion(*work_array, fixture.staggered_grid()).has_value()) {
      return std::unexpected(ViscosityFailure{.error = ViscosityError::kBadInput});
    }
  }
  const std::size_t face_place_count =
      std::size_t{fixture.staggered_grid().counts().cell_blocks} * grid::kFacePlacesPerBlock;
  for (std::size_t place = 0; place < face_place_count; ++place) {
    arrays.face_inertia.data()[place] = fixture.face_inertia->values.data()[place];
    arrays.velocity_diagonal.data()[place] = 0.0;
    arrays.error.data()[place] = 0.0;
    arrays.scaled_error.data()[place] = 0.0;
    arrays.direction.data()[place] = 0.0;
    arrays.operator_output.data()[place] = 0.0;
  }
  return {};
}

std::unique_ptr<HeldSolvedArrays>
BuildHeldSolvedArrays(const grid::StaggeredGrid& staggered_grid, std::size_t sealed_gas_blob_count) {
  auto held = std::make_unique<HeldSolvedArrays>();
  held->pressure = pressure::BuildHeldCellValues<double>(staggered_grid, 0.0);
  held->velocity_after_pressure = pressure::BuildHeldFaceValues<double>(staggered_grid, 0.0);
  if (!held->pressure.has_value() || !held->velocity_after_pressure.has_value()) {
    return nullptr;
  }
  held->arrays.pressure = &held->pressure->values;
  held->arrays.velocity_after_pressure = &held->velocity_after_pressure->values;
  held->sealed_gas_pressure.resize(sealed_gas_blob_count, 0.0);
  held->arrays.sealed_gas_pressure = std::span<double>(held->sealed_gas_pressure);
  return held;
}

std::unique_ptr<HeldSolvedArrays> BuildHeldSolvedArrays(const RatePointFixture& fixture) {
  const ViscousScene& scene = *fixture.scene;
  std::unique_ptr<HeldSolvedArrays> held =
      BuildHeldSolvedArrays(fixture.staggered_grid(), scene.sealed_gas_blobs.size());
  if (held == nullptr) {
    return nullptr;
  }
  held->blocking_material_velocity.resize(scene.blocking_faces.size(), 0.0);
  held->material_face_velocity.resize(scene.material_faces.size(), 0.0);
  held->free_solid_motion.resize(scene.free_solids.size() * kFreeSolidMotionValues, 0.0);
  held->arrays.blocking_material_velocity_after_pressure = std::span<double>(held->blocking_material_velocity);
  held->extra.material_face_velocity_after_solve = std::span<double>(held->material_face_velocity);
  held->extra.free_solid_motion = std::span<double>(held->free_solid_motion);
  return held;
}

void ApplyLiquidViscosity(RatePointFixture& fixture, double viscosity) {
  fixture.ingredient_viscosity = {viscosity};
  for (double& cell_viscosity : fixture.scene->cell_viscosity) {
    cell_viscosity = cell_viscosity > 0.0 ? viscosity : 0.0;
  }
}

bool ApplyTwoLiquids(RatePointFixture& fixture, double upper_viscosity) {
  constexpr std::uint32_t kIngredientCount = 2;
  const grid::StaggeredGrid& staggered_grid = fixture.staggered_grid();
  const std::uint32_t room = std::max<std::uint32_t>(staggered_grid.counts().cell_blocks, 1);
  const std::size_t cell_places = std::size_t{room} * static_cast<std::size_t>(grid::kCellPlacesPerBlock);
  const std::size_t byte_count = (3 * ComputeRunMemoryPieceBytes(cell_places * sizeof(double)))
      + ComputeRunMemoryPieceBytes(cell_places * kIngredientCount * sizeof(double));
  std::expected<RunMemory, BufferError> memory = BuildRunMemory(RunOn::kCpu, byte_count);
  if (!memory.has_value()) {
    return false;
  }
  HeldAmounts held;
  held.run_memory = std::make_unique<RunMemory>(std::move(*memory));
  std::expected<transfer::CellsFromParticles, transfer::TransferFailure> built =
      transfer::BuildCellsFromParticles(RunOn::kCpu, room, kIngredientCount, *held.run_memory);
  if (!built.has_value()) {
    return false;
  }
  held.amounts = std::move(*built);
  const bool is_bound = grid::ApplyGridVersion(held.amounts.mass, staggered_grid).has_value()
      && grid::ApplyGridVersion(held.amounts.rest_volume, staggered_grid).has_value()
      && grid::ApplyGridVersion(held.amounts.current_volume, staggered_grid).has_value();
  if (!is_bound) {
    return false;
  }
  held.amounts.grid_version = staggered_grid.version();
  held.amounts.step_try = fixture.geometry.step_try;
  for (std::size_t place = 0; place < cell_places; ++place) {
    const double filled_volume = fixture.geometry.cells->data()[place].filled_volume;
    held.amounts.mass.data()[place] = 1000.0 * filled_volume;
    held.amounts.rest_volume.data()[place] = filled_volume;
    held.amounts.current_volume.data()[place] = filled_volume;
    const bool is_upper_liquid = fixture.scene->cell_viscosity[place] != 1.0;
    held.amounts.ingredient_volume.data()[place * kIngredientCount] = is_upper_liquid ? 0.0 : filled_volume;
    held.amounts.ingredient_volume.data()[(place * kIngredientCount) + 1] = is_upper_liquid ? filled_volume : 0.0;
  }
  HeldBufferLimits limits;
  limits.max_solids = static_cast<std::uint32_t>(fixture.scene->solids.size());
  limits.max_material_faces = static_cast<std::uint32_t>(fixture.scene->material_faces.size());
  limits.max_free_solids = static_cast<std::uint32_t>(fixture.scene->free_solids.size());
  limits.max_ingredients = kIngredientCount;
  limits.max_sealed_gas_blobs = static_cast<std::uint32_t>(fixture.scene->sealed_gas_blobs.size());
  std::optional<HeldBuffers> buffers = BuildHeldBuffers(staggered_grid, limits);
  if (!buffers.has_value()) {
    return false;
  }
  fixture.held_amounts = std::move(held);
  fixture.held_buffers = std::move(*buffers);
  fixture.ingredient_viscosity = {1.0, upper_viscosity};
  fixture.amounts_pointer = &fixture.held_amounts.amounts;
  return true;
}

namespace {

// Carries each near face: its extension moves with the w the step before solved (`last_material_face_velocity[f]`), and
// its velocity before pressure is that w plus the step's change from the spring (any axis) and gravity (a z face only).
// The blocking-material face behind a near face gets the same bits.
void ApplyNearFaceCarry(ViscousScene& scene, std::span<const double> last_material_face_velocity) {
  const double gravity_change = -scene.gravity * scene.step_duration;
  for (std::size_t face = 0; face < last_material_face_velocity.size(); ++face) {
    ViscousMaterialFace& near_face = scene.material_faces[face];
    const double solved_velocity = last_material_face_velocity[face];
    const bool is_z_face = grid::ToAxis(near_face.face_piece_index) == Axis::kZ;
    double velocity_change = is_z_face ? gravity_change : 0.0;
    if (scene.material_face_spring_stiffness > 0.0) {
      scene.material_face_extension[face] += scene.step_duration * solved_velocity;
      velocity_change -= scene.step_duration * scene.material_face_spring_stiffness
          * scene.material_face_extension[face] / near_face.face_mass;
    }
    near_face.velocity_before_pressure = solved_velocity + velocity_change;
    if (near_face.blocking_face_index != kNoBlockingFace) {
      scene.blocking_faces[near_face.blocking_face_index].velocity_before_pressure = near_face.velocity_before_pressure;
    }
  }
}

}  // namespace

pressure::EquationInputs BuildStepEquationInputs(ViscousScene& scene) {
  pressure::EquationInputs inputs = scene.pressure_scene->inputs();
  inputs.blocking_material_faces = std::span<const pressure::BlockingMaterialFace>(scene.blocking_faces);
  if (scene.sealed_gas_blob_of_cell.has_value() && scene.gas_pressure_above_background.has_value()) {
    inputs.sealed_gas_blobs = std::span<const pressure::SealedGasBlob>(scene.sealed_gas_blobs);
    inputs.sealed_gas_blob_of_cell = &scene.sealed_gas_blob_of_cell->values;
    inputs.gas_pressure_above_background = &scene.gas_pressure_above_background->values;
  }
  inputs.free_solid_motion_before_pressure = std::span<const double>(scene.free_solid_motion_before_pressure);
  return inputs;
}

std::expected<void, ViscosityFailure> ApplyStepStart(
    RatePointFixture& fixture,
    const grid::FaceValues<double>* last_velocity,
    std::span<const double> last_sealed_gas_pressure,
    std::span<const double> last_free_solid_motion,
    std::span<const double> last_material_face_velocity
) {
  ViscousScene& scene = *fixture.scene;
  const bool is_carry_the_wrong_size =
      (!last_sealed_gas_pressure.empty() && last_sealed_gas_pressure.size() != scene.sealed_gas_blobs.size())
      || (!last_free_solid_motion.empty()
          && last_free_solid_motion.size() != scene.free_solid_motion_before_pressure.size())
      || (!last_material_face_velocity.empty() && last_material_face_velocity.size() != scene.material_faces.size());
  const bool is_spring_the_wrong_size =
      scene.material_face_spring_stiffness > 0.0 && scene.material_face_extension.size() != scene.material_faces.size();
  if (is_carry_the_wrong_size || is_spring_the_wrong_size) {
    return std::unexpected(ViscosityFailure{.error = ViscosityError::kBadInput});
  }
  grid::FaceValues<double>& velocity_before_pressure = fixture.velocity_before_pressure();
  const std::size_t face_place_count =
      std::size_t{fixture.staggered_grid().counts().cell_blocks} * grid::kFacePlacesPerBlock;
  const double gravity_change = -scene.gravity * scene.step_duration;
  for (std::size_t place = 0; place < face_place_count; ++place) {
    if (!(fixture.face_inertia_data()[place] > 0.0)) {
      continue;
    }
    double velocity = last_velocity != nullptr ? last_velocity->data()[place] : velocity_before_pressure.data()[place];
    if (grid::ToAxis(grid::FacePlaceIndex{static_cast<std::uint32_t>(place)}) == Axis::kZ) {
      velocity += gravity_change;
    }
    velocity_before_pressure.data()[place] = velocity;
  }
  // The motion of each free solid before pressure is the motion the step before solved, plus gravity x step duration
  // along -z on its velocity.
  for (std::size_t value = 0; value < last_free_solid_motion.size(); ++value) {
    const bool is_velocity_z = value % kFreeSolidMotionValues == 2;
    scene.free_solid_motion_before_pressure[value] =
        last_free_solid_motion[value] + (is_velocity_z ? gravity_change : 0.0);
  }
  ApplyNearFaceCarry(scene, last_material_face_velocity);
  // The geometry carries the free cubes' flow at their new motion before pressure (a scene with no cube: nothing).
  ApplyFreeSolidFlows(scene);
  // The carried pressure of each blob is the one the step before solved.
  if (scene.sealed_gas_blob_of_cell.has_value() && scene.gas_pressure_above_background.has_value()) {
    for (std::size_t blob = 0; blob < last_sealed_gas_pressure.size(); ++blob) {
      scene.sealed_gas_blobs[blob].pressure_above_atmosphere = last_sealed_gas_pressure[blob];
    }
  }
  const pressure::EquationInputs inputs = BuildStepEquationInputs(scene);
  const std::expected<pressure::PressureEquations, pressure::PressureFailure> equations =
      pressure::BuildPressureEquations(inputs, *scene.pressure_scene->held.buffers);
  if (!equations.has_value()) {
    return std::unexpected(ToViscosityFailure(equations.error()));
  }
  scene.equations = *equations;
  return {};
}

std::expected<std::vector<ViscosityResult>, ViscosityFailure> RunViscousSceneSteps(
    RatePointFixture& fixture,
    HeldSolvedArrays& solved,
    int step_count,
    const ViscositySettings& settings,
    const std::function<void(int step_index)>& after_each_step
) {
  std::vector<ViscosityResult> results;
  std::span<const double> last_material_face_velocity;
  const grid::FaceValues<double>* last_velocity = nullptr;
  std::span<const double> last_sealed_gas_pressure;
  std::span<const double> last_free_solid_motion;
  for (int step = 0; step < step_count; ++step) {
    const std::expected<void, ViscosityFailure> started = ApplyStepStart(
        fixture,
        last_velocity,
        last_sealed_gas_pressure,
        last_free_solid_motion,
        last_material_face_velocity
    );
    if (!started.has_value()) {
      return std::unexpected(started.error());
    }
    const std::expected<ViscosityResult, ViscosityFailure> result = SolveViscosityAndPressure(
        fixture.ToViscosityInputs(),
        settings,
        nullptr,
        fixture.buffers(),
        solved.arrays,
        solved.extra
    );
    if (!result.has_value()) {
      return std::unexpected(result.error());
    }
    results.push_back(*result);
    last_velocity = solved.arrays.velocity_after_pressure;
    last_sealed_gas_pressure = solved.arrays.sealed_gas_pressure;
    last_free_solid_motion = solved.extra.free_solid_motion;
    last_material_face_velocity = solved.extra.material_face_velocity_after_solve;
    if (after_each_step) {
      after_each_step(step);
    }
  }
  return results;
}

EdgeShearInputs RatePointFixture::ToStepInputs(std::vector<double>& cell_viscosity) const {
  const std::size_t cell_places = std::size_t{staggered_grid().counts().cell_blocks} * grid::kCellPlacesPerBlock;
  cell_viscosity.assign(cell_places, 0.0);
  for (std::size_t place = 0; place < cell_places; ++place) {
    cell_viscosity[place] = scene->cell_viscosity[place];
  }
  const transfer::CellsFromParticles& amounts = held_amounts.amounts;
  return {
      .tables = staggered_grid().tables(RunOn::kCpu),
      .geometry = pressure::ToGeometrySnapshotOnProcessor(geometry),
      .cell_viscosity = cell_viscosity.data(),
      .amounts =
          {
              .current_volume = amounts.current_volume.data(),
              .ingredient_volume = amounts.ingredient_volume.data(),
              .ingredient_viscosity = ingredient_viscosity.data(),
              .ingredient_count = static_cast<int>(amounts.ingredient_count),
          },
      .first_place = 0,
      .end_place = static_cast<std::uint32_t>(cell_places),
      .face_inertia = face_inertia.has_value() ? face_inertia->values.data() : nullptr,
      .solids = scene->solids.data(),
      .solid_slip_length = scene->solid_slip_length.empty() ? nullptr : scene->solid_slip_length.data(),
      .solid_count = static_cast<int>(scene->solids.size()),
      .velocity_before_pressure = velocity_before_pressure().data(),
      .records = {
          .material_faces = scene->material_faces.data(),
          .material_face_count = static_cast<int>(scene->material_faces.size()),
          .free_solids = scene->free_solids.data(),
          .free_solid_count = static_cast<int>(scene->free_solids.size()),
          .free_solid_motion_before_pressure = scene->free_solid_motion_before_pressure.data(),
      },
  };
}

}  // namespace fluidity::viscosity::testing
