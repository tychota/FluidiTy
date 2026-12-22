#include "fluidity/viscosity/testing/rate_point_fixture.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/memory_count.h"
#include "fluidity/base/run_memory.h"
#include "fluidity/base/run_on.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/pressure/geometry_snapshot.h"
#include "fluidity/transfer/cells_from_particles.h"
#include "fluidity/transfer/transfer_arrays.h"
#include "fluidity/transfer/transfer_error.h"
#include "fluidity/viscosity/deformation_rate.h"
#include "fluidity/viscosity/rate_point_steps.h"
#include "fluidity/viscosity/rate_points.h"
#include "fluidity/viscosity/viscosity_buffers.h"
#include "fluidity/viscosity/viscosity_error.h"

namespace fluidity::viscosity::testing {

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
  };
}

}  // namespace fluidity::viscosity::testing
