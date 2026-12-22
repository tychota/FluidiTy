#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>

#include "fluidity/base/buffer.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/scalar_math.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/viscosity/velocity_solve.h"
#include "fluidity/viscosity/velocity_solve_steps.h"
#include "fluidity/viscosity/viscosity_buffers.h"
#include "fluidity/viscosity/viscosity_error.h"
#include "fluidity/viscosity/viscosity_passes.h"

namespace fluidity::viscosity {
namespace {

// The arrays of one solve as plain pointers on the CPU, so the loops below read one place per face. Every array has
// face_place_count entries; the call owns none of them.
struct SolveArrays {
  const double* face_inertia = nullptr;
  const double* momentum = nullptr;
  double* velocity = nullptr;
  double* diagonal = nullptr;
  double* error = nullptr;
  double* scaled_error = nullptr;
  double* direction = nullptr;
  double* operator_output = nullptr;
  std::uint32_t face_place_count = 0;
  std::uint32_t block_count = 0;
};

// A failure of kind `error` with nothing to point at.
ViscosityFailure BuildFailure(ViscosityError error) {
  return {.error = error};
}

// A failure of kind `error` at face place `face_place`, magnitude `value`.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: the face place and the magnitude are different quantities that the call sites name.
ViscosityFailure BuildFaceFailure(ViscosityError error, std::uint32_t face_place, double value) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  ViscosityFailure failure;
  failure.error = error;
  failure.face_piece_index.value = face_place;
  failure.magnitude = value;
  return failure;
}

// A failure of kind kNotFinite with no face, magnitude `value`: a dot product, a curvature or a step.
ViscosityFailure BuildNotFiniteFailure(double value) {
  return {.error = ViscosityError::kNotFinite, .magnitude = value};
}

// Whether `values` is bound to the grid version and block count that the rate points were built for. The rate points
// bind the buffers' cell_viscosity array to their grid, so that array says which grid it is.
bool IsBoundToRatePoints(const grid::FaceValues<double>& values, const ViscosityArrays& arrays) {
  return values.grid_version().value == arrays.cell_viscosity.grid_version().value
      && values.block_count() == arrays.cell_viscosity.block_count();
}

// Whether the settings are in range: at least one iteration, a tolerance above 0 and below 1 (not NaN).
bool IsSettingsInRange(const VelocitySolveSettings& settings) {
  return settings.max_iterations >= 1 && settings.tolerance > 0.0 && settings.tolerance < 1.0;
}

// Whether `velocity` or `momentum` shares memory with another of the arrays of the solve. Two arrays that are not
// bound hold null: that is a grid version problem, found later, not an alias.
bool IsAnyAliased(
    const grid::FaceValues<double>& momentum,
    const grid::FaceValues<double>& velocity,
    std::span<const grid::FaceValues<double>* const> work_arrays
) {
  if (momentum.data() != nullptr && momentum.data() == velocity.data()) {
    return true;
  }
  const auto is_aliased_work_array = [&](const grid::FaceValues<double>* work_array) {
    const bool is_work_array_set = work_array->data() != nullptr;
    return is_work_array_set && (work_array->data() == velocity.data() || work_array->data() == momentum.data());
  };
  return std::ranges::any_of(work_arrays, is_aliased_work_array);
}

// The first problem with the inputs, in the order of Fails (step 1), else kNone. The face inertia values are checked
// in step 2.
ViscosityFailure CheckInputs(
    const ViscosityBuffers& buffers,
    const VelocitySolveSettings& settings,
    const grid::FaceValues<double>& momentum,
    const grid::FaceValues<double>& velocity
) {
  const ViscosityArrays& arrays = buffers.arrays();
  const std::array<const grid::FaceValues<double>*, 6> work_arrays = {
      &arrays.face_inertia,
      &arrays.velocity_diagonal,
      &arrays.error,
      &arrays.scaled_error,
      &arrays.direction,
      &arrays.operator_output,
  };
  if (!IsSettingsInRange(settings) || IsAnyAliased(momentum, velocity, work_arrays)) {
    return BuildFailure(ViscosityError::kBadInput);
  }
  bool is_every_array_on_the_cpu =
      buffers.run_on() == RunOn::kCpu && momentum.run_on() == RunOn::kCpu && velocity.run_on() == RunOn::kCpu;
  for (const grid::FaceValues<double>* work_array : work_arrays) {
    is_every_array_on_the_cpu = is_every_array_on_the_cpu && work_array->run_on() == RunOn::kCpu;
  }
  if (!is_every_array_on_the_cpu) {
    return BuildFailure(ViscosityError::kRunOnCallFailed);
  }
  if (buffers.rate_point_step_try() == 0) {
    return BuildFailure(ViscosityError::kWrongStageOrder);
  }
  bool is_every_array_bound = IsBoundToRatePoints(momentum, arrays) && IsBoundToRatePoints(velocity, arrays);
  for (const grid::FaceValues<double>* work_array : work_arrays) {
    is_every_array_bound = is_every_array_bound && IsBoundToRatePoints(*work_array, arrays);
  }
  if (!is_every_array_bound) {
    return BuildFailure(ViscosityError::kWrongGridVersion);
  }
  return {};
}

// Gives the plain pointers of the solve over the buffers' arrays and the caller's `momentum` and `velocity`.
SolveArrays BuildSolveArrays(
    ViscosityBuffers& buffers,
    const grid::FaceValues<double>& momentum,
    grid::FaceValues<double>& velocity
) {
  ViscosityArrays& arrays = buffers.arrays();
  SolveArrays solve;
  solve.face_inertia = arrays.face_inertia.data();
  solve.momentum = momentum.data();
  solve.velocity = velocity.data();
  solve.diagonal = arrays.velocity_diagonal.data();
  solve.error = arrays.error.data();
  solve.scaled_error = arrays.scaled_error.data();
  solve.direction = arrays.direction.data();
  solve.operator_output = arrays.operator_output.data();
  solve.block_count = arrays.cell_viscosity.block_count();
  solve.face_place_count = solve.block_count * static_cast<std::uint32_t>(grid::kFacePlacesPerBlock);
  return solve;
}

// Writes the diagonal of face place `place` into `diagonal`, from the face inertia and the stored coefficients of the
// face's uses. This is the one place the diagonal is computed: SolveVelocity (step 2) and ComputeVelocityDiagonal both
// call it. Fails kBadInput for a face inertia that is negative or NaN, kNotFinite for a diagonal that is not finite;
// the failure names the face place and the value.
std::expected<void, ViscosityFailure> ApplyDiagonalOfFacePlace(
    const ViscosityArrays& arrays,
    const double* face_inertia,
    double* diagonal,
    std::uint32_t place
) {
  const double place_inertia = face_inertia[place];
  if (!(place_inertia >= 0.0)) {
    return std::unexpected(BuildFaceFailure(ViscosityError::kBadInput, place, place_inertia));
  }
  const std::uint32_t first_use = arrays.first_use_of_face.data()[place];
  const std::uint32_t use_count = arrays.first_use_of_face.data()[place + 1] - first_use;
  const double place_diagonal = ComputeDiagonalOfFace(place_inertia, arrays.point_uses.data() + first_use, use_count);
  diagonal[place] = place_diagonal;
  if (!math::IsFinite(place_diagonal)) {
    return std::unexpected(BuildFaceFailure(ViscosityError::kNotFinite, place, place_diagonal));
  }
  return {};
}

// Step 2, the first half: writes the diagonal of every face place, sets the velocity of every solved face to 0, the
// error to the momentum at a solved face and to 0 elsewhere, and gives the largest magnitude of the momentum over the
// solved faces. Fails kBadInput for a face inertia that is negative or NaN, kNotFinite for a momentum or a diagonal
// that is not finite.
std::expected<double, ViscosityFailure> ApplyStart(const ViscosityBuffers& buffers, const SolveArrays& solve) {
  const ViscosityArrays& arrays = buffers.arrays();
  double largest_momentum_entry = 0.0;
  for (std::uint32_t place = 0; place < solve.face_place_count; ++place) {
    const std::expected<void, ViscosityFailure> diagonal_written =
        ApplyDiagonalOfFacePlace(arrays, solve.face_inertia, solve.diagonal, place);
    if (!diagonal_written.has_value()) {
      return std::unexpected(diagonal_written.error());
    }
    if (solve.face_inertia[place] == 0.0) {
      solve.error[place] = 0.0;
      continue;
    }
    const double momentum_entry = solve.momentum[place];
    if (!math::IsFinite(momentum_entry)) {
      return std::unexpected(BuildFaceFailure(ViscosityError::kNotFinite, place, momentum_entry));
    }
    solve.velocity[place] = 0.0;
    solve.error[place] = momentum_entry;
    largest_momentum_entry = std::max(largest_momentum_entry, std::abs(momentum_entry));
  }
  return largest_momentum_entry;
}

// Writes the scaled error of every face place: the error over the diagonal, 0 at a given face.
void ApplyScaledError(const SolveArrays& solve) {
  for (std::uint32_t place = 0; place < solve.face_place_count; ++place) {
    solve.scaled_error[place] =
        ComputeScaledErrorOfFace(solve.face_inertia[place], solve.error[place], solve.diagonal[place]);
  }
}

// Writes the fresh direction of every face place: the scaled error itself. The old direction is not read, so a
// non-finite value left in it by an earlier call cannot reach the new one (0 x infinity is NaN).
void ApplyFreshDirection(const SolveArrays& solve) {
  for (std::uint32_t place = 0; place < solve.face_place_count; ++place) {
    solve.direction[place] = solve.scaled_error[place];
  }
}

// Writes the next direction of every face place: the scaled error plus `conjugacy_coefficient` times the direction.
// The coefficient is not 0 here: a fresh direction is ApplyFreshDirection.
void ApplyNextDirection(const SolveArrays& solve, double conjugacy_coefficient) {
  for (std::uint32_t place = 0; place < solve.face_place_count; ++place) {
    solve.direction[place] =
        ComputeNextDirectionOfFace(solve.scaled_error[place], conjugacy_coefficient, solve.direction[place]);
  }
}

// Moves the velocity of every solved face by `step` along the direction and the error by `step` against the
// operator's output, and gives the largest magnitude of the new error over the solved faces. Fails kNotFinite at the
// first face whose velocity or error is not finite.
std::expected<double, ViscosityFailure> ApplyStep(const SolveArrays& solve, double step) {
  double largest_running_error = 0.0;
  for (std::uint32_t place = 0; place < solve.face_place_count; ++place) {
    if (solve.face_inertia[place] == 0.0) {
      continue;
    }
    const double moved_velocity = solve.velocity[place] + (step * solve.direction[place]);
    const double moved_error = solve.error[place] - (step * solve.operator_output[place]);
    solve.velocity[place] = moved_velocity;
    solve.error[place] = moved_error;
    if (!math::IsFinite(moved_velocity)) {
      return std::unexpected(BuildFaceFailure(ViscosityError::kNotFinite, place, moved_velocity));
    }
    if (!math::IsFinite(moved_error)) {
      return std::unexpected(BuildFaceFailure(ViscosityError::kNotFinite, place, moved_error));
    }
    largest_running_error = std::max(largest_running_error, std::abs(moved_error));
  }
  return largest_running_error;
}

// Replaces the error of every solved face by the true error, the momentum minus the operator's output for the
// velocity, and gives its largest magnitude. Fails kNotFinite at the first face whose true error is not finite.
std::expected<double, ViscosityFailure> ApplyTrueError(const SolveArrays& solve) {
  double largest_true_error = 0.0;
  for (std::uint32_t place = 0; place < solve.face_place_count; ++place) {
    if (solve.face_inertia[place] == 0.0) {
      continue;
    }
    const double true_error = solve.momentum[place] - solve.operator_output[place];
    solve.error[place] = true_error;
    if (!math::IsFinite(true_error)) {
      return std::unexpected(BuildFaceFailure(ViscosityError::kNotFinite, place, true_error));
    }
    largest_true_error = std::max(largest_true_error, std::abs(true_error));
  }
  return largest_true_error;
}

// One iteration of the conjugate gradient method (step 4): one use of the operator on the direction, the curvature, the
// step, and the move of the velocity and of the running error. Gives the largest magnitude of the running error over
// the solved faces. Fails kNotFinite when the product of the error and the scaled error, the curvature or the step is
// not usable, or a value is not finite; or with the failure of the operator.
std::expected<double, ViscosityFailure> ApplyIteration(
    const SolveArrays& solve,
    const grid::FaceValues<double>& direction,
    grid::FaceValues<double>& operator_output,
    const VelocityOperator& apply_operator,
    double error_product
) {
  if (!math::IsFinite(error_product) || error_product <= 0.0) {
    return std::unexpected(BuildNotFiniteFailure(error_product));
  }
  const std::expected<void, ViscosityFailure> applied = apply_operator(direction, operator_output);
  if (!applied.has_value()) {
    return std::unexpected(applied.error());
  }
  const double curvature = ComputeDot(solve.direction, solve.operator_output, solve.block_count);
  if (!math::IsFinite(curvature) || curvature <= 0.0) {
    return std::unexpected(BuildNotFiniteFailure(curvature));
  }
  const double step = error_product / curvature;
  if (!std::isnormal(step)) {
    return std::unexpected(BuildNotFiniteFailure(step));
  }
  return ApplyStep(solve, step);
}

// The true error of the velocity (step 4): one use of the operator on the velocity, then the error replaced by the
// momentum minus its output. Gives the largest magnitude of the true error over the solved faces.
std::expected<double, ViscosityFailure> ApplyTrueErrorOfVelocity(
    const SolveArrays& solve,
    const grid::FaceValues<double>& velocity,
    grid::FaceValues<double>& operator_output,
    const VelocityOperator& apply_operator
) {
  const std::expected<void, ViscosityFailure> applied = apply_operator(velocity, operator_output);
  if (!applied.has_value()) {
    return std::unexpected(applied.error());
  }
  return ApplyTrueError(solve);
}

}  // namespace

std::expected<VelocitySolveReport, ViscosityFailure> SolveVelocityWithOperator(
    ViscosityBuffers& buffers,
    const VelocitySolveSettings& settings,
    const grid::FaceValues<double>& momentum,
    grid::FaceValues<double>& velocity,
    const VelocityOperator& apply_operator
) {
  // Step 1: the checks, in the order of Fails.
  const ViscosityFailure problem = CheckInputs(buffers, settings, momentum, velocity);
  if (problem.error != ViscosityError::kNone) {
    return std::unexpected(problem);
  }
  ViscosityArrays& arrays = buffers.arrays();
  const SolveArrays solve = BuildSolveArrays(buffers, momentum, velocity);

  // Step 2: the diagonal, the start x = 0 and the error, which is then the momentum. A momentum of 0 at every solved
  // face is solved by x = 0.
  const std::expected<double, ViscosityFailure> largest_momentum_entry = ApplyStart(buffers, solve);
  if (!largest_momentum_entry.has_value()) {
    return std::unexpected(largest_momentum_entry.error());
  }
  if (*largest_momentum_entry == 0.0) {
    return VelocitySolveReport{.iteration_count = 0, .largest_momentum_error = 0.0};
  }
  const double error_limit = settings.tolerance * *largest_momentum_entry;

  // Step 3: the scaled error and the first direction, the scaled error itself.
  ApplyScaledError(solve);
  ApplyFreshDirection(solve);
  double error_product = ComputeDot(solve.error, solve.scaled_error, solve.block_count);

  // Step 4: the iterations. The recurrence carries the error (error minus step x K direction); once it is at the limit,
  // or at the last iteration, the true error is computed from K x and decides.
  for (int iteration_count = 1; iteration_count <= settings.max_iterations; ++iteration_count) {
    const std::expected<double, ViscosityFailure> largest_running_error =
        ApplyIteration(solve, arrays.direction, arrays.operator_output, apply_operator, error_product);
    if (!largest_running_error.has_value()) {
      return std::unexpected(largest_running_error.error());
    }
    const bool is_true_error_wanted =
        *largest_running_error <= error_limit || iteration_count == settings.max_iterations;
    if (is_true_error_wanted) {
      const std::expected<double, ViscosityFailure> largest_true_error =
          ApplyTrueErrorOfVelocity(solve, velocity, arrays.operator_output, apply_operator);
      if (!largest_true_error.has_value()) {
        return std::unexpected(largest_true_error.error());
      }
      if (*largest_true_error <= error_limit) {
        // Step 5: the report of the accepted velocity.
        return VelocitySolveReport{.iteration_count = iteration_count, .largest_momentum_error = *largest_true_error};
      }
      if (iteration_count == settings.max_iterations) {
        return std::unexpected(
            ViscosityFailure{
                .error = ViscosityError::kVelocitySolveDidNotConverge,
                .magnitude = *largest_true_error,
                .limit = error_limit,
            }
        );
      }
    }
    ApplyScaledError(solve);
    const double next_error_product = ComputeDot(solve.error, solve.scaled_error, solve.block_count);
    if (is_true_error_wanted) {
      ApplyFreshDirection(solve);
    } else {
      ApplyNextDirection(solve, next_error_product / error_product);
    }
    error_product = next_error_product;
  }
  // The loop ends by a return at its last iteration; nothing else reaches here.
  return std::unexpected(BuildFailure(ViscosityError::kInternalFault));
}

std::expected<void, ViscosityFailure> ComputeVelocityDiagonal(ViscosityBuffers& buffers) {
  ViscosityArrays& arrays = buffers.arrays();
  // Step 1: the processor, the mark and the grid, in the order of Fails.
  if (buffers.run_on() != RunOn::kCpu || arrays.face_inertia.run_on() != RunOn::kCpu
      || arrays.velocity_diagonal.run_on() != RunOn::kCpu) {
    return std::unexpected(BuildFailure(ViscosityError::kRunOnCallFailed));
  }
  if (buffers.rate_point_step_try() == 0) {
    return std::unexpected(BuildFailure(ViscosityError::kWrongStageOrder));
  }
  if (!IsBoundToRatePoints(arrays.face_inertia, arrays) || !IsBoundToRatePoints(arrays.velocity_diagonal, arrays)) {
    return std::unexpected(BuildFailure(ViscosityError::kWrongGridVersion));
  }
  // Step 2: the diagonal of every face place, in face place order.
  const std::uint32_t face_place_count =
      arrays.cell_viscosity.block_count() * static_cast<std::uint32_t>(grid::kFacePlacesPerBlock);
  for (std::uint32_t place = 0; place < face_place_count; ++place) {
    const std::expected<void, ViscosityFailure> written =
        ApplyDiagonalOfFacePlace(arrays, arrays.face_inertia.data(), arrays.velocity_diagonal.data(), place);
    if (!written.has_value()) {
      return std::unexpected(written.error());
    }
  }
  return {};
}

// clang-tidy: the two velocity outputs are written by a later form of the solve; until then they are only null-checked.
// NOLINTBEGIN(misc-const-correctness)
std::expected<VelocitySolveReport, ViscosityFailure> SolveVelocity(
    ViscosityBuffers& buffers,
    const VelocitySolveSettings& settings,
    const grid::FaceValues<double>& momentum,
    const Buffer<double>* material_face_momentum,
    const Buffer<double>* free_solid_momentum,
    grid::FaceValues<double>& velocity,
    Buffer<double>* material_face_velocity,
    Buffer<double>* free_solid_motion
) {
  // NOLINTEND(misc-const-correctness)
  // The rate points hold no material face and no free solid yet.
  const bool is_material_or_solid_given = material_face_momentum != nullptr || free_solid_momentum != nullptr
      || material_face_velocity != nullptr || free_solid_motion != nullptr;
  if (is_material_or_solid_given) {
    return std::unexpected(BuildFailure(ViscosityError::kBadInput));
  }
  const VelocityOperator apply_operator =
      [&buffers](const grid::FaceValues<double>& input, grid::FaceValues<double>& output) {
        return ComputeMomentumFromVelocity(buffers, input, nullptr, nullptr, output, nullptr, nullptr);
      };
  return SolveVelocityWithOperator(buffers, settings, momentum, velocity, apply_operator);
}

}  // namespace fluidity::viscosity
