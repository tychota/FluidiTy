#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>

#include "fluidity/base/buffer.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/scalar_math.h"
#include "fluidity/base/tree_sum.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/viscosity/deformation_rate.h"
#include "fluidity/viscosity/viscosity_buffers.h"
#include "fluidity/viscosity/viscosity_error.h"
#include "fluidity/viscosity/viscosity_pass_steps.h"
#include "fluidity/viscosity/viscosity_passes.h"

namespace fluidity::viscosity {
namespace {

// A failure of kind `error` with nothing to point at.
ViscosityFailure BuildFailure(ViscosityError error) {
  return {.error = error};
}

// Whether `values` is bound to the grid version and block count that the rate points were built for. The rate points
// bind the buffers' cell_viscosity array to their grid, so that array says which grid it is.
bool IsBoundToRatePoints(const grid::FaceValues<double>& values, const ViscosityArrays& arrays) {
  return values.grid_version().value == arrays.cell_viscosity.grid_version().value
      && values.block_count() == arrays.cell_viscosity.block_count();
}

// The first problem with where the arrays live, the mark of the rate points or the grid the arrays are bound to, in
// that order, else kNone. `face_arrays` are the face arrays that the pass reads or writes beside the buffers' own.
ViscosityFailure CheckBuffersAndFaceArrays(
    const ViscosityBuffers& buffers,
    std::span<const grid::FaceValues<double>* const> face_arrays
) {
  bool is_every_array_on_cpu = buffers.run_on() == RunOn::kCpu;
  for (const grid::FaceValues<double>* face_array : face_arrays) {
    is_every_array_on_cpu = is_every_array_on_cpu && face_array->run_on() == RunOn::kCpu;
  }
  if (!is_every_array_on_cpu) {
    return BuildFailure(ViscosityError::kRunOnCallFailed);
  }
  if (buffers.rate_point_step_try() == 0) {
    return BuildFailure(ViscosityError::kWrongStageOrder);
  }
  for (const grid::FaceValues<double>* face_array : face_arrays) {
    if (!IsBoundToRatePoints(*face_array, buffers.arrays())) {
      return BuildFailure(ViscosityError::kWrongGridVersion);
    }
  }
  return {};
}

// The failure of rate point `point_index` whose scaled rate `rate` is not finite: the point's cell place, found from
// the block that holds the point and the cell's coordinate.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: the point index and the rate are different quantities that the call site names.
ViscosityFailure BuildPointNotFinite(const ViscosityArrays& arrays, std::uint32_t point_index, double rate) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  const std::uint32_t block =
      FindBlockOfPoint(arrays.first_point_of_block.data(), arrays.cell_viscosity.block_count(), point_index);
  const grid::CellPlaceIndex cell =
      grid::ToCellPlaceIndex({.value = block}, grid::ToCellCoord(arrays.points.data()[point_index].cell));
  return {.error = ViscosityError::kNotFinite, .cell_index = cell, .magnitude = rate};
}

// The point pass (step 2 of ComputeScaledPointRates): writes the scaled rate of every written rate point into
// point_rate, in point order, and stops at the first one that is not finite.
ViscosityFailure ApplyPointRates(ViscosityBuffers& buffers, const grid::FaceValues<double>& velocity) {
  ViscosityArrays& arrays = buffers.arrays();
  const auto point_count = static_cast<std::uint32_t>(buffers.rate_point_count());
  for (std::uint32_t point_index = 0; point_index < point_count; ++point_index) {
    const double scaled_rate =
        ComputeScaledPointRate(arrays.points.data()[point_index], arrays.coefficients.data(), velocity.data());
    arrays.point_rate.data()[point_index] = scaled_rate;
    if (!math::IsFinite(scaled_rate)) {
      return BuildPointNotFinite(arrays, point_index, scaled_rate);
    }
  }
  return {};
}

// The face pass (step 3 of ComputeMomentumFromVelocity): writes the momentum of every face place of the bound grid, in
// ascending face place, from the point rates that the point pass wrote, and stops at the first that is not finite.
ViscosityFailure ApplyFaceMomentum(
    const ViscosityBuffers& buffers,
    const grid::FaceValues<double>& velocity,
    grid::FaceValues<double>& momentum
) {
  const ViscosityArrays& arrays = buffers.arrays();
  const std::uint32_t face_place_count =
      arrays.cell_viscosity.block_count() * static_cast<std::uint32_t>(grid::kFacePlacesPerBlock);
  for (std::uint32_t face_place = 0; face_place < face_place_count; ++face_place) {
    const std::uint32_t first_use = arrays.first_use_of_face.data()[face_place];
    const std::uint32_t use_count = arrays.first_use_of_face.data()[face_place + 1] - first_use;
    const double face_momentum = ComputeMomentumOfFace(
        arrays.face_inertia.data()[face_place],
        velocity.data()[face_place],
        arrays.point_uses.data() + first_use,
        use_count,
        arrays.point_rate.data()
    );
    momentum.data()[face_place] = face_momentum;
    if (!math::IsFinite(face_momentum)) {
      return {
          .error = ViscosityError::kNotFinite,
          .face_piece_index = {.value = face_place},
          .magnitude = face_momentum,
      };
    }
  }
  return {};
}

}  // namespace

std::expected<void, ViscosityFailure> ComputeScaledPointRates(
    ViscosityBuffers& buffers,
    const grid::FaceValues<double>& velocity,
    const Buffer<double>* material_face_velocity,
    const Buffer<double>* free_solid_motion
) {
  // Step 1: the checks, in the order of Fails. The rate points hold no material face and no free solid yet.
  if (material_face_velocity != nullptr || free_solid_motion != nullptr) {
    return std::unexpected(BuildFailure(ViscosityError::kBadInput));
  }
  const std::array<const grid::FaceValues<double>*, 1> face_arrays = {&velocity};
  ViscosityFailure problem = CheckBuffersAndFaceArrays(buffers, face_arrays);
  if (problem.error != ViscosityError::kNone) {
    return std::unexpected(problem);
  }

  // Step 2: the point pass.
  problem = ApplyPointRates(buffers, velocity);
  if (problem.error != ViscosityError::kNone) {
    return std::unexpected(problem);
  }
  return {};
}

// clang-tidy: the two momentum outputs are written by a later form of the pass; until then they are only null-checked.
// NOLINTBEGIN(misc-const-correctness)
std::expected<void, ViscosityFailure> ComputeMomentumFromVelocity(
    ViscosityBuffers& buffers,
    const grid::FaceValues<double>& velocity,
    const Buffer<double>* material_face_velocity,
    const Buffer<double>* free_solid_motion,
    grid::FaceValues<double>& momentum,
    Buffer<double>* material_face_momentum,
    Buffer<double>* free_solid_momentum
) {
  // NOLINTEND(misc-const-correctness)
  // Step 1: the checks, in the order of Fails. The output is one array of its own: the face pass reads the velocity
  // and the face inertia after the point pass, so neither may be overwritten.
  const bool is_material_or_solid_given = material_face_velocity != nullptr || free_solid_motion != nullptr
      || material_face_momentum != nullptr || free_solid_momentum != nullptr;
  // Two unbound arrays both hold null: that is a grid version problem, found by the checks below, not an alias.
  const bool is_momentum_aliased = momentum.data() != nullptr
      && (momentum.data() == velocity.data() || momentum.data() == buffers.arrays().face_inertia.data());
  if (is_material_or_solid_given || is_momentum_aliased) {
    return std::unexpected(BuildFailure(ViscosityError::kBadInput));
  }
  const std::array<const grid::FaceValues<double>*, 3> face_arrays = {
      &velocity,
      &momentum,
      &buffers.arrays().face_inertia,
  };
  ViscosityFailure problem = CheckBuffersAndFaceArrays(buffers, face_arrays);
  if (problem.error != ViscosityError::kNone) {
    return std::unexpected(problem);
  }

  // Step 2: the point pass.
  problem = ApplyPointRates(buffers, velocity);
  if (problem.error != ViscosityError::kNone) {
    return std::unexpected(problem);
  }

  // Step 3: the face pass.
  problem = ApplyFaceMomentum(buffers, velocity, momentum);
  if (problem.error != ViscosityError::kNone) {
    return std::unexpected(problem);
  }
  return {};
}

std::expected<double, ViscosityFailure> ComputePowerLostToViscosity(
    const ViscosityBuffers& buffers,
    const grid::FaceValues<double>& velocity,
    std::span<const double> material_face_velocity,
    std::span<const double> free_solid_motion
) {
  // Step 1: the checks, in the order of Fails.
  if (!material_face_velocity.empty() || !free_solid_motion.empty()) {
    return std::unexpected(BuildFailure(ViscosityError::kBadInput));
  }
  const std::array<const grid::FaceValues<double>*, 1> face_arrays = {&velocity};
  const ViscosityFailure problem = CheckBuffersAndFaceArrays(buffers, face_arrays);
  if (problem.error != ViscosityError::kNone) {
    return std::unexpected(problem);
  }

  // Step 2 and 3: one partial per cell block, read by the fixed tree when its turn comes, in block order. Powers are
  // not negative, so a partial that is not finite makes the total not finite.
  const ViscosityArrays& arrays = buffers.arrays();
  const double step_duration = buffers.rate_point_step_duration();
  const std::uint32_t block_count = arrays.cell_viscosity.block_count();
  const double total_power = math::TreeSumOf(block_count, [&](std::size_t block) {
    return ComputePowerOfBlock(
        arrays.first_point_of_block.data(),
        static_cast<std::uint32_t>(block),
        arrays.points.data(),
        arrays.coefficients.data(),
        velocity.data(),
        step_duration
    );
  });
  if (!math::IsFinite(total_power)) {
    return std::unexpected(ViscosityFailure{.error = ViscosityError::kNotFinite, .magnitude = total_power});
  }
  return total_power;
}

}  // namespace fluidity::viscosity
