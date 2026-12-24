#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <span>

#include "fluidity/base/buffer.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/scalar_math.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/viscosity/velocity_solve.h"
#include "fluidity/viscosity/velocity_solve_device_steps.h"
#include "fluidity/viscosity/velocity_solve_loop.h"
#include "fluidity/viscosity/velocity_solve_steps.h"
#include "fluidity/viscosity/viscosity_buffers.h"
#include "fluidity/viscosity/viscosity_error.h"
#include "fluidity/viscosity/viscosity_pass_call.h"
#include "fluidity/viscosity/viscosity_passes.h"

#if defined(FLUIDITY_HAS_GPU)
#include "fluidity/base/run_on_call.h"
#include "fluidity/viscosity/failure_mapping.h"
#include "fluidity/viscosity/velocity_solve_gpu.h"
#include "fluidity/viscosity/viscous_solid_types.h"
#endif

namespace fluidity::viscosity {
namespace {

// The arrays of one solve as plain pointers on the CPU, so the loops below read one place per face. Every face array
// has face_place_count entries, every material face array material_face_count, every free solid array six for each
// free solid; the call owns none of them.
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
  // The near material faces: the caller's momentum and velocity, and the working vectors of the buffers.
  const MaterialFaceWords* material_words = nullptr;  // The record of each material face: its place and mass.
  const double* material_momentum = nullptr;
  double* material_velocity = nullptr;
  double* material_diagonal = nullptr;
  double* material_error = nullptr;
  double* material_scaled_error = nullptr;
  double* material_direction = nullptr;
  double* material_operator_output = nullptr;
  std::uint32_t material_face_count = 0;
  // The free solids: the caller's momentum and motion, the factor of each 6 x 6 block (36 numbers a solid) and the
  // working vectors of the buffers.
  const double* solid_momentum = nullptr;
  double* solid_motion = nullptr;
  const double* solid_factor = nullptr;
  double* solid_error = nullptr;
  double* solid_scaled_error = nullptr;
  double* solid_direction = nullptr;
  double* solid_operator_output = nullptr;
  std::uint32_t free_solid_count = 0;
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

// A failure of kind kNotFinite with no face, magnitude `value`: a dot product, a curvature, a step or a value of a free
// solid, which has no place to name.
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

// The caller's arrays of the near material faces and free solids: null where the rate points hold none.
struct RecordArrays {
  const Buffer<double>* material_face_momentum = nullptr;
  const Buffer<double>* free_solid_momentum = nullptr;
  Buffer<double>* material_face_velocity = nullptr;
  Buffer<double>* free_solid_motion = nullptr;
};

// A use of the operator K on every unknown: `input` to `output`, each as the face places, the material faces and the
// six values of each free solid. It is what the solve calls for the direction and for the velocity.
using UnknownsOperator = std::function<std::expected<void, ViscosityFailure>(
    const grid::FaceValues<double>& input_faces,
    std::span<const double> input_material_faces,
    std::span<const double> input_free_solids,
    grid::FaceValues<double>& output_faces,
    std::span<double> output_material_faces,
    std::span<double> output_free_solids
)>;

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

// Whether an array of the caller for the material faces or the free solids is as the rate points need it: null when
// they hold none of the kind, else at least one value for each material face and six for each free solid (the solve
// reads the first values; the joint solve's arrays hold room for the limits of the run).
bool IsRecordArrayRight(const Buffer<double>* array, std::int32_t count, std::size_t values_per_entry) {
  if (count == 0) {
    return array == nullptr;
  }
  return array != nullptr && array->size() >= static_cast<std::size_t>(count) * values_per_entry;
}

// Whether two arrays of the caller are one array, or one of them is a working array of the record vectors or a block
// of the free solids. A null array is none.
bool IsAnyRecordAliased(const ViscosityArrays& arrays, const RecordArrays& records) {
  const std::array<const double*, 4> given = {
      records.material_face_momentum == nullptr ? nullptr : records.material_face_momentum->data(),
      records.material_face_velocity == nullptr ? nullptr : records.material_face_velocity->data(),
      records.free_solid_momentum == nullptr ? nullptr : records.free_solid_momentum->data(),
      records.free_solid_motion == nullptr ? nullptr : records.free_solid_motion->data(),
  };
  const std::array<const double*, 4> inside = {
      arrays.material_face_vectors.data(),
      arrays.free_solid_vectors.data(),
      arrays.free_solid_factors.data(),
      arrays.free_solid_blocks.data(),
  };
  const bool is_material_pair_one = given[0] != nullptr && given[0] == given[1];
  const bool is_solid_pair_one = given[2] != nullptr && given[2] == given[3];
  const auto is_inside = [&inside](const double* array) {
    return array != nullptr && std::ranges::find(inside, array) != inside.end();
  };
  return is_material_pair_one || is_solid_pair_one || std::ranges::any_of(given, is_inside);
}

// Whether every array of the caller's records is on the processor `run_on` (a null array is).
bool IsEveryRecordArrayOn(const RecordArrays& records, RunOn run_on) {
  const auto is_on_run_on = [run_on](const Buffer<double>* array) {
    return array == nullptr || array->run_on() == run_on;
  };
  return is_on_run_on(records.material_face_momentum) && is_on_run_on(records.material_face_velocity)
      && is_on_run_on(records.free_solid_momentum) && is_on_run_on(records.free_solid_motion);
}

// The first problem with the inputs, in the order of Fails (step 1), else kNone. Every array must be on the processor
// `run_on`: the CPU for the CPU's solve, the GPU for the GPU's. The face inertia values are checked in step 2.
ViscosityFailure CheckInputs(
    const ViscosityBuffers& buffers,
    const VelocitySolveSettings& settings,
    const grid::FaceValues<double>& momentum,
    const grid::FaceValues<double>& velocity,
    const RecordArrays& records,
    RunOn run_on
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
  const bool is_material_right = IsRecordArrayRight(records.material_face_momentum, buffers.material_face_count(), 1)
      && IsRecordArrayRight(records.material_face_velocity, buffers.material_face_count(), 1);
  const bool is_solid_right = IsRecordArrayRight(records.free_solid_momentum, buffers.free_solid_count(), 6)
      && IsRecordArrayRight(records.free_solid_motion, buffers.free_solid_count(), 6);
  if (!IsSettingsInRange(settings) || IsAnyAliased(momentum, velocity, work_arrays) || !is_material_right
      || !is_solid_right || IsAnyRecordAliased(arrays, records)) {
    return BuildFailure(ViscosityError::kBadInput);
  }
  bool is_every_array_on_run_on = buffers.run_on() == run_on && momentum.run_on() == run_on
      && velocity.run_on() == run_on && IsEveryRecordArrayOn(records, run_on);
  for (const grid::FaceValues<double>* work_array : work_arrays) {
    is_every_array_on_run_on = is_every_array_on_run_on && work_array->run_on() == run_on;
  }
  if (!is_every_array_on_run_on) {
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

// The start of vector `vector` among the vectors of `count_per_vector` numbers that `vectors` holds, one after the
// other: null for a buffer that holds none.
double* FindVector(Buffer<double>& vectors, int vector, std::uint32_t count_per_vector) {
  if (vectors.data() == nullptr) {
    return nullptr;
  }
  return vectors.data() + (static_cast<std::size_t>(vector) * count_per_vector);
}

// Gives the plain pointers of the solve over the buffers' arrays and the caller's arrays.
SolveArrays BuildSolveArrays(
    ViscosityBuffers& buffers,
    const grid::FaceValues<double>& momentum,
    grid::FaceValues<double>& velocity,
    const RecordArrays& records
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
  solve.material_face_count = static_cast<std::uint32_t>(buffers.material_face_count());
  solve.material_words = arrays.material_face_words.data();
  solve.material_momentum =
      records.material_face_momentum == nullptr ? nullptr : records.material_face_momentum->data();
  solve.material_velocity =
      records.material_face_velocity == nullptr ? nullptr : records.material_face_velocity->data();
  solve.material_diagonal =
      FindVector(arrays.material_face_vectors, kMaterialDiagonalVector, solve.material_face_count);
  solve.material_error = FindVector(arrays.material_face_vectors, kMaterialErrorVector, solve.material_face_count);
  solve.material_scaled_error =
      FindVector(arrays.material_face_vectors, kMaterialScaledErrorVector, solve.material_face_count);
  solve.material_direction =
      FindVector(arrays.material_face_vectors, kMaterialDirectionVector, solve.material_face_count);
  solve.material_operator_output =
      FindVector(arrays.material_face_vectors, kMaterialOperatorOutputVector, solve.material_face_count);
  solve.free_solid_count = static_cast<std::uint32_t>(buffers.free_solid_count());
  const std::uint32_t solid_value_count = 6 * solve.free_solid_count;
  solve.solid_momentum = records.free_solid_momentum == nullptr ? nullptr : records.free_solid_momentum->data();
  solve.solid_motion = records.free_solid_motion == nullptr ? nullptr : records.free_solid_motion->data();
  solve.solid_factor = arrays.free_solid_factors.data();
  solve.solid_error = FindVector(arrays.free_solid_vectors, kFreeSolidErrorVector, solid_value_count);
  solve.solid_scaled_error = FindVector(arrays.free_solid_vectors, kFreeSolidScaledErrorVector, solid_value_count);
  solve.solid_direction = FindVector(arrays.free_solid_vectors, kFreeSolidDirectionVector, solid_value_count);
  solve.solid_operator_output =
      FindVector(arrays.free_solid_vectors, kFreeSolidOperatorOutputVector, solid_value_count);
  return solve;
}

// The pointers of the error, the scaled error, the direction and the operator's output of the solve, each as the
// three kinds of unknown.
UnknownPointers FindError(const SolveArrays& solve) {
  return {.faces = solve.error, .materials = solve.material_error, .solids = solve.solid_error};
}
UnknownPointers FindScaledError(const SolveArrays& solve) {
  return {.faces = solve.scaled_error, .materials = solve.material_scaled_error, .solids = solve.solid_scaled_error};
}
UnknownPointers FindDirection(const SolveArrays& solve) {
  return {.faces = solve.direction, .materials = solve.material_direction, .solids = solve.solid_direction};
}
UnknownPointers FindOperatorOutput(const SolveArrays& solve) {
  return {
      .faces = solve.operator_output,
      .materials = solve.material_operator_output,
      .solids = solve.solid_operator_output,
  };
}

// The sizes of the unknowns of the solve: the cell blocks of the face places, the material faces and the free solids.
UnknownCounts FindUnknownCounts(const SolveArrays& solve) {
  return {
      .block_count = solve.block_count,
      .material_face_count = solve.material_face_count,
      .free_solid_count = solve.free_solid_count,
  };
}

// The face place of material face `face`, from the buffers' record of it.
std::uint32_t FindFacePlaceOfMaterialFace(const SolveArrays& solve, std::uint32_t face) {
  return static_cast<std::uint32_t>(solve.material_words[face].first_word & 0xFFFFFFFFU);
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

// Writes the diagonal of material face `face` into `material_diagonal`: its face mass plus the squared stored
// coefficients of the uses of its unknown, in the order of the list by face. Fails kNotFinite for a diagonal that is
// not finite (face_piece_index the face's place, magnitude the diagonal). The mass is above 0 and finite:
// BuildRatePoints checked it.
std::expected<void, ViscosityFailure>
ApplyDiagonalOfMaterialFace(const ViscosityBuffers& buffers, const SolveArrays& solve, std::uint32_t face) {
  const ViscosityArrays& arrays = buffers.arrays();
  const auto face_mass = std::bit_cast<double>(solve.material_words[face].second_word);
  const std::uint32_t unknown = solve.face_place_count + face;
  const std::uint32_t first_use = arrays.first_use_of_face.data()[unknown];
  const std::uint32_t use_count = arrays.first_use_of_face.data()[unknown + 1] - first_use;
  const double face_diagonal = ComputeDiagonalOfFace(face_mass, arrays.point_uses.data() + first_use, use_count);
  solve.material_diagonal[face] = face_diagonal;
  if (!math::IsFinite(face_diagonal)) {
    return std::unexpected(
        BuildFaceFailure(ViscosityError::kNotFinite, FindFacePlaceOfMaterialFace(solve, face), face_diagonal)
    );
  }
  return {};
}

// Writes the factor (Cholesky, L L^T) of the whole 6 x 6 block of free solid `free_solid` of the operator into the
// buffers' free_solid_factors: its mass block plus, over the rate points that store it, the stored R times R (each
// entry by ComputeFreeSolidBlockEntry). The preconditioner inverts this whole block; a diagonal would not be exact,
// since the stick at a point off the origin couples the force and the torque.
//
// The mass block comes from the caller of BuildRatePoints, so it is checked first: symmetric to the bit and positive
// definite (a factor of it exists), else kBadInput with the magnitude the free solid's index (it has no place). A block
// of the operator that has a number that is not finite, or no positive pivot, is kNotFinite (magnitude that number).
std::expected<void, ViscosityFailure> ApplyFactorOfFreeSolid(ViscosityBuffers& buffers, std::uint32_t free_solid) {
  ViscosityArrays& arrays = buffers.arrays();
  const double* mass_block = arrays.free_solid_blocks.data() + (std::size_t{free_solid} * kFreeSolidBlockLength);
  double* factor = arrays.free_solid_factors.data() + (std::size_t{free_solid} * kFreeSolidBlockLength);
  const SolidPointCoefficients points = {
      .solid_index_of_point = arrays.solid_index_of_point.data(),
      .coefficients = arrays.solid_point_coefficients.data(),
      .first_point_of_block = arrays.first_point_of_block.data(),
      .block_count = arrays.cell_viscosity.block_count(),
  };
  const std::int32_t solid_entry = arrays.free_solid_entries.data()[free_solid];
  const FreeSolidFactorResult made = ComputeFreeSolidFactorOfOperator(points, solid_entry, mass_block, factor);
  if (made.detail == kFactorBadMass) {
    return std::unexpected(
        ViscosityFailure{.error = ViscosityError::kBadInput, .magnitude = static_cast<double>(free_solid)}
    );
  }
  if (made.detail == kFactorNotFinite) {
    return std::unexpected(BuildNotFiniteFailure(made.magnitude));
  }
  return {};
}

// Step 2, the first half: writes the diagonal of every unknown (the face places, the material faces and, unless
// ComputeVelocityDiagonal wrote them for these rate points, the factor of each free solid), sets the velocity of every
// solved face, every material face and every free solid to 0, the error to the momentum (at a solved face; 0 at a given
// one), and gives the largest magnitude of the momentum over all unknowns. Fails kBadInput for a face inertia that is
// negative or NaN or a free solid mass block that is not symmetric positive definite, kNotFinite for a momentum or a
// diagonal that is not finite.
std::expected<double, ViscosityFailure> ApplyStart(ViscosityBuffers& buffers, const SolveArrays& solve) {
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
  for (std::uint32_t face = 0; face < solve.material_face_count; ++face) {
    const std::expected<void, ViscosityFailure> diagonal_written = ApplyDiagonalOfMaterialFace(buffers, solve, face);
    if (!diagonal_written.has_value()) {
      return std::unexpected(diagonal_written.error());
    }
    const double momentum_entry = solve.material_momentum[face];
    if (!math::IsFinite(momentum_entry)) {
      return std::unexpected(
          BuildFaceFailure(ViscosityError::kNotFinite, FindFacePlaceOfMaterialFace(solve, face), momentum_entry)
      );
    }
    solve.material_velocity[face] = 0.0;
    solve.material_error[face] = momentum_entry;
    largest_momentum_entry = std::max(largest_momentum_entry, std::abs(momentum_entry));
  }
  for (std::uint32_t free_solid = 0; free_solid < solve.free_solid_count; ++free_solid) {
    if (!buffers.are_free_solid_factors_current()) {
      const std::expected<void, ViscosityFailure> factor_written = ApplyFactorOfFreeSolid(buffers, free_solid);
      if (!factor_written.has_value()) {
        return std::unexpected(factor_written.error());
      }
    }
    for (std::uint32_t value = 6 * free_solid; value < 6 * (free_solid + 1); ++value) {
      const double momentum_entry = solve.solid_momentum[value];
      if (!math::IsFinite(momentum_entry)) {
        return std::unexpected(BuildNotFiniteFailure(momentum_entry));
      }
      solve.solid_motion[value] = 0.0;
      solve.solid_error[value] = momentum_entry;
      largest_momentum_entry = std::max(largest_momentum_entry, std::abs(momentum_entry));
    }
  }
  return largest_momentum_entry;
}

// Writes the scaled error of every unknown: the error over the diagonal at a face place (0 at a given face) and at a
// material face, the error times the inverse of the whole 6 x 6 block (ApplyFreeSolidFactor) at a free solid.
void ApplyScaledError(const SolveArrays& solve) {
  for (std::uint32_t place = 0; place < solve.face_place_count; ++place) {
    solve.scaled_error[place] =
        ComputeScaledErrorOfFace(solve.face_inertia[place], solve.error[place], solve.diagonal[place]);
  }
  for (std::uint32_t face = 0; face < solve.material_face_count; ++face) {
    solve.material_scaled_error[face] = solve.material_error[face] / solve.material_diagonal[face];
  }
  for (std::uint32_t free_solid = 0; free_solid < solve.free_solid_count; ++free_solid) {
    ApplyFreeSolidFactor(
        solve.solid_factor + (std::size_t{free_solid} * kFreeSolidBlockLength),
        solve.solid_error + (std::size_t{6} * free_solid),
        solve.solid_scaled_error + (std::size_t{6} * free_solid)
    );
  }
}

// Writes the fresh direction of every unknown: the scaled error itself. The old direction is not read, so a non-finite
// value left in it by an earlier call cannot reach the new one (0 x infinity is NaN).
void ApplyFreshDirection(const SolveArrays& solve) {
  for (std::uint32_t place = 0; place < solve.face_place_count; ++place) {
    solve.direction[place] = solve.scaled_error[place];
  }
  for (std::uint32_t face = 0; face < solve.material_face_count; ++face) {
    solve.material_direction[face] = solve.material_scaled_error[face];
  }
  for (std::uint32_t value = 0; value < 6 * solve.free_solid_count; ++value) {
    solve.solid_direction[value] = solve.solid_scaled_error[value];
  }
}

// Writes the next direction of every unknown: the scaled error plus `conjugacy_coefficient` times the direction.
// The coefficient is not 0 here: a fresh direction is ApplyFreshDirection.
void ApplyNextDirection(const SolveArrays& solve, double conjugacy_coefficient) {
  for (std::uint32_t place = 0; place < solve.face_place_count; ++place) {
    solve.direction[place] =
        ComputeNextDirectionOfFace(solve.scaled_error[place], conjugacy_coefficient, solve.direction[place]);
  }
  for (std::uint32_t face = 0; face < solve.material_face_count; ++face) {
    solve.material_direction[face] = ComputeNextDirectionOfFace(
        solve.material_scaled_error[face],
        conjugacy_coefficient,
        solve.material_direction[face]
    );
  }
  for (std::uint32_t value = 0; value < 6 * solve.free_solid_count; ++value) {
    solve.solid_direction[value] = ComputeNextDirectionOfFace(
        solve.solid_scaled_error[value],
        conjugacy_coefficient,
        solve.solid_direction[value]
    );
  }
}

// Moves the velocity of every solved face, the velocity of every material face and the motion of every free solid by
// `step` along the direction, and the error by `step` against the operator's output, and gives the largest magnitude of
// the new error over the unknowns. Fails kNotFinite at the first unknown, in the order faces, material faces, free
// solids, whose velocity or error is not finite.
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
  for (std::uint32_t face = 0; face < solve.material_face_count; ++face) {
    const double moved_velocity = solve.material_velocity[face] + (step * solve.material_direction[face]);
    const double moved_error = solve.material_error[face] - (step * solve.material_operator_output[face]);
    solve.material_velocity[face] = moved_velocity;
    solve.material_error[face] = moved_error;
    const std::uint32_t place = FindFacePlaceOfMaterialFace(solve, face);
    if (!math::IsFinite(moved_velocity)) {
      return std::unexpected(BuildFaceFailure(ViscosityError::kNotFinite, place, moved_velocity));
    }
    if (!math::IsFinite(moved_error)) {
      return std::unexpected(BuildFaceFailure(ViscosityError::kNotFinite, place, moved_error));
    }
    largest_running_error = std::max(largest_running_error, std::abs(moved_error));
  }
  for (std::uint32_t value = 0; value < 6 * solve.free_solid_count; ++value) {
    const double moved_motion = solve.solid_motion[value] + (step * solve.solid_direction[value]);
    const double moved_error = solve.solid_error[value] - (step * solve.solid_operator_output[value]);
    solve.solid_motion[value] = moved_motion;
    solve.solid_error[value] = moved_error;
    if (!math::IsFinite(moved_motion)) {
      return std::unexpected(BuildNotFiniteFailure(moved_motion));
    }
    if (!math::IsFinite(moved_error)) {
      return std::unexpected(BuildNotFiniteFailure(moved_error));
    }
    largest_running_error = std::max(largest_running_error, std::abs(moved_error));
  }
  return largest_running_error;
}

// Replaces the error of every unknown by the true error, the momentum minus the operator's output for the velocity, and
// gives its largest magnitude. Fails kNotFinite at the first unknown whose true error is not finite.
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
  for (std::uint32_t face = 0; face < solve.material_face_count; ++face) {
    const double true_error = solve.material_momentum[face] - solve.material_operator_output[face];
    solve.material_error[face] = true_error;
    if (!math::IsFinite(true_error)) {
      return std::unexpected(
          BuildFaceFailure(ViscosityError::kNotFinite, FindFacePlaceOfMaterialFace(solve, face), true_error)
      );
    }
    largest_true_error = std::max(largest_true_error, std::abs(true_error));
  }
  for (std::uint32_t value = 0; value < 6 * solve.free_solid_count; ++value) {
    const double true_error = solve.solid_momentum[value] - solve.solid_operator_output[value];
    solve.solid_error[value] = true_error;
    if (!math::IsFinite(true_error)) {
      return std::unexpected(BuildNotFiniteFailure(true_error));
    }
    largest_true_error = std::max(largest_true_error, std::abs(true_error));
  }
  return largest_true_error;
}

// Uses the operator on the direction of the solve, into its operator_output.
std::expected<void, ViscosityFailure>
ApplyOperatorToDirection(const SolveArrays& solve, ViscosityArrays& arrays, const UnknownsOperator& apply_operator) {
  return apply_operator(
      arrays.direction,
      std::span<const double>(solve.material_direction, solve.material_face_count),
      std::span<const double>(solve.solid_direction, std::size_t{6} * solve.free_solid_count),
      arrays.operator_output,
      std::span<double>(solve.material_operator_output, solve.material_face_count),
      std::span<double>(solve.solid_operator_output, std::size_t{6} * solve.free_solid_count)
  );
}

// One iteration of the conjugate gradient method (step 4), which solves K x = momentum for the velocity x of a
// symmetric operator K by moving x along a direction that is made conjugate to the earlier ones: one use of the
// operator on the direction, the curvature, the step, and the move of the velocity and of the running error. Gives the
// largest magnitude of the running error over the unknowns. Fails kNotFinite when the product of the error and the
// scaled error, the curvature or the step is not usable, or a value is not finite; or with the failure of the
// operator.
std::expected<double, ViscosityFailure> ApplyIteration(
    const SolveArrays& solve,
    ViscosityArrays& arrays,
    const UnknownsOperator& apply_operator,
    double error_product
) {
  if (!math::IsFinite(error_product) || error_product <= 0.0) {
    return std::unexpected(BuildNotFiniteFailure(error_product));
  }
  const std::expected<void, ViscosityFailure> applied = ApplyOperatorToDirection(solve, arrays, apply_operator);
  if (!applied.has_value()) {
    return std::unexpected(applied.error());
  }
  const double curvature =
      ComputeDotOfUnknowns(FindDirection(solve), FindOperatorOutput(solve), FindUnknownCounts(solve));
  if (!math::IsFinite(curvature) || curvature <= 0.0) {
    return std::unexpected(BuildNotFiniteFailure(curvature));
  }
  const double step = error_product / curvature;
  if (!std::isnormal(step)) {
    return std::unexpected(BuildNotFiniteFailure(step));
  }
  return ApplyStep(solve, step);
}

// The true error of the velocity (step 4): one use of the operator on the velocity (the caller's velocity, material
// face velocity and free solid motion), then the error replaced by the momentum minus its output. Gives the largest
// magnitude of the true error over the unknowns.
std::expected<double, ViscosityFailure> ApplyTrueErrorOfVelocity(
    const SolveArrays& solve,
    ViscosityArrays& arrays,
    const grid::FaceValues<double>& velocity,
    const UnknownsOperator& apply_operator
) {
  const std::expected<void, ViscosityFailure> applied = apply_operator(
      velocity,
      std::span<const double>(solve.material_velocity, solve.material_face_count),
      std::span<const double>(solve.solid_motion, std::size_t{6} * solve.free_solid_count),
      arrays.operator_output,
      std::span<double>(solve.material_operator_output, solve.material_face_count),
      std::span<double>(solve.solid_operator_output, std::size_t{6} * solve.free_solid_count)
  );
  if (!applied.has_value()) {
    return std::unexpected(applied.error());
  }
  return ApplyTrueError(solve);
}

// The solve of SolveVelocity over the operator `apply_operator`; SolveVelocityWithOperator and SolveVelocity call it.
std::expected<VelocitySolveReport, ViscosityFailure> SolveWithOperator(
    ViscosityBuffers& buffers,
    const VelocitySolveSettings& settings,
    const grid::FaceValues<double>& momentum,
    grid::FaceValues<double>& velocity,
    const RecordArrays& records,
    const UnknownsOperator& apply_operator
) {
  // Step 1: the checks, in the order of Fails.
  const ViscosityFailure problem = CheckInputs(buffers, settings, momentum, velocity, records, RunOn::kCpu);
  if (problem.error != ViscosityError::kNone) {
    return std::unexpected(problem);
  }
  ViscosityArrays& arrays = buffers.arrays();
  const SolveArrays solve = BuildSolveArrays(buffers, momentum, velocity, records);

  // Step 2: the diagonal, the start velocity x = 0 and the error, which is then the momentum. A momentum of 0 at every
  // solved face, material face and free solid is solved by x = 0.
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
  double error_product = ComputeDotOfUnknowns(FindError(solve), FindScaledError(solve), FindUnknownCounts(solve));

  // Step 4: the iterations. The recurrence carries the error (error minus step x K direction); once it is at the limit,
  // or at the last iteration, the true error is computed from K x and decides.
  // The loop has no bound of its own: iteration max_iterations (at least 1, checked in step 1) always computes the true
  // error and returns, accepted or not converged, so no iteration above it starts.
  for (int iteration_count = 1;; ++iteration_count) {
    const std::expected<double, ViscosityFailure> largest_running_error =
        ApplyIteration(solve, arrays, apply_operator, error_product);
    if (!largest_running_error.has_value()) {
      return std::unexpected(largest_running_error.error());
    }
    const bool is_true_error_wanted =
        *largest_running_error <= error_limit || iteration_count == settings.max_iterations;
    if (is_true_error_wanted) {
      const std::expected<double, ViscosityFailure> largest_true_error =
          ApplyTrueErrorOfVelocity(solve, arrays, velocity, apply_operator);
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
    const double next_error_product =
        ComputeDotOfUnknowns(FindError(solve), FindScaledError(solve), FindUnknownCounts(solve));
    if (is_true_error_wanted) {
      ApplyFreshDirection(solve);
    } else {
      ApplyNextDirection(solve, next_error_product / error_product);
    }
    error_product = next_error_product;
  }
}

#if defined(FLUIDITY_HAS_GPU)

// The caller's record arrays as plain pointers (null for an array the caller gave none).
InnerSolveRecords ToInnerSolveRecords(const RecordArrays& records) {
  return {
      .material_face_momentum =
          records.material_face_momentum == nullptr ? nullptr : records.material_face_momentum->data(),
      .material_face_velocity =
          records.material_face_velocity == nullptr ? nullptr : records.material_face_velocity->data(),
      .free_solid_momentum = records.free_solid_momentum == nullptr ? nullptr : records.free_solid_momentum->data(),
      .free_solid_motion = records.free_solid_motion == nullptr ? nullptr : records.free_solid_motion->data(),
  };
}

// The solve of SolveVelocity on the GPU: checks the call as the CPU does (every array on the GPU), writes the control
// record its start, starts the launches of ApplyInnerSolveLaunches, and reads the control record once, which waits for
// the GPU. A failure the GPU found is the record's failure; else the report is the record's counts. The solve handles
// the near material faces and free solids of the rate points as the CPU does; its arrays are the caller's `records`.
std::expected<VelocitySolveReport, ViscosityFailure> SolveOnGpu(
    ViscosityBuffers& buffers,
    const VelocitySolveSettings& settings,
    const grid::FaceValues<double>& momentum,
    grid::FaceValues<double>& velocity,
    const RecordArrays& records
) {
  const ViscosityFailure problem = CheckInputs(buffers, settings, momentum, velocity, records, RunOn::kGpu);
  if (problem.error != ViscosityError::kNone) {
    return std::unexpected(problem);
  }
  ViscosityArrays& arrays = buffers.arrays();
  const InnerSolveControl start_control = {};
  const std::expected<void, BufferError> start_written =
      WriteBuffer<InnerSolveControl>(std::span<const InnerSolveControl>(&start_control, 1), arrays.solve_control);
  if (!start_written.has_value()) {
    return std::unexpected(ToViscosityFailure(start_written.error(), sizeof(InnerSolveControl)));
  }
  const InnerSolveState state = BuildInnerSolveState(
      buffers,
      momentum,
      velocity,
      settings,
      ToInnerSolveRecords(records),
      arrays.solve_control.data()
  );
  GpuInnerSolveLaunches launches;
  launches.state = &state;
  const RunOnCallStatus launched = ApplyInnerSolveLaunches(launches, state);
  if (launched != RunOnCallStatus::kDone) {
    return std::unexpected(ToViscosityFailure(ToBufferError(launched), 0));
  }
  InnerSolveControl control;
  const std::expected<void, BufferError> control_read =
      ReadBuffer<InnerSolveControl>(arrays.solve_control, std::span<InnerSolveControl>(&control, 1));
  if (!control_read.has_value()) {
    return std::unexpected(ToViscosityFailure(control_read.error(), sizeof(InnerSolveControl)));
  }
  if (control.is_failed != 0) {
    return std::unexpected(control.status.failure);
  }
  return VelocitySolveReport{
      .iteration_count = control.velocity_iteration_count,
      .largest_momentum_error = control.largest_momentum_error,
  };
}

#endif  // defined(FLUIDITY_HAS_GPU)

}  // namespace

std::expected<VelocitySolveReport, ViscosityFailure> SolveVelocityWithOperator(
    ViscosityBuffers& buffers,
    const VelocitySolveSettings& settings,
    const grid::FaceValues<double>& momentum,
    grid::FaceValues<double>& velocity,
    const VelocityOperator& apply_operator
) {
  // The private form solves the face unknowns alone: a rate point set with material faces or free solids finds no array
  // for them, which is kBadInput.
  const UnknownsOperator apply_to_faces = [&apply_operator](
                                              const grid::FaceValues<double>& input_faces,
                                              std::span<const double> /*input_material_faces*/,
                                              std::span<const double> /*input_free_solids*/,
                                              grid::FaceValues<double>& output_faces,
                                              std::span<double> /*output_material_faces*/,
                                              std::span<double> /*output_free_solids*/
                                          ) {
    return apply_operator(input_faces, output_faces);
  };
  const RecordArrays no_records;
  return SolveWithOperator(buffers, settings, momentum, velocity, no_records, apply_to_faces);
}

double ComputeDotOfUnknowns(const UnknownPointers& first, const UnknownPointers& second, const UnknownCounts& counts) {
  double dot = ComputeDot(first.faces, second.faces, counts.block_count);
  dot += ComputeMaterialFaceDot(first.materials, second.materials, counts.material_face_count);
  dot += ComputeFreeSolidDot(first.solids, second.solids, counts.free_solid_count);
  return dot;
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
  // Step 2: the diagonal of every face place, in face place order, then of every material face, then the factor of
  // every free solid.
  const std::uint32_t face_place_count =
      arrays.cell_viscosity.block_count() * static_cast<std::uint32_t>(grid::kFacePlacesPerBlock);
  for (std::uint32_t place = 0; place < face_place_count; ++place) {
    const std::expected<void, ViscosityFailure> written =
        ApplyDiagonalOfFacePlace(arrays, arrays.face_inertia.data(), arrays.velocity_diagonal.data(), place);
    if (!written.has_value()) {
      return std::unexpected(written.error());
    }
  }
  SolveArrays records_only;
  records_only.face_place_count = face_place_count;
  records_only.material_face_count = static_cast<std::uint32_t>(buffers.material_face_count());
  records_only.material_words = arrays.material_face_words.data();
  records_only.material_diagonal =
      FindVector(arrays.material_face_vectors, kMaterialDiagonalVector, records_only.material_face_count);
  for (std::uint32_t face = 0; face < records_only.material_face_count; ++face) {
    const std::expected<void, ViscosityFailure> written = ApplyDiagonalOfMaterialFace(buffers, records_only, face);
    if (!written.has_value()) {
      return std::unexpected(written.error());
    }
  }
  const auto free_solid_count = static_cast<std::uint32_t>(buffers.free_solid_count());
  buffers.clear_free_solid_factors_current();
  for (std::uint32_t free_solid = 0; free_solid < free_solid_count; ++free_solid) {
    const std::expected<void, ViscosityFailure> written = ApplyFactorOfFreeSolid(buffers, free_solid);
    if (!written.has_value()) {
      return std::unexpected(written.error());
    }
  }
  buffers.mark_free_solid_factors_current();
  return {};
}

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
  const RecordArrays records = {
      .material_face_momentum = material_face_momentum,
      .free_solid_momentum = free_solid_momentum,
      .material_face_velocity = material_face_velocity,
      .free_solid_motion = free_solid_motion,
  };
  const UnknownsOperator apply_to_all = [&buffers](
                                            const grid::FaceValues<double>& input_faces,
                                            std::span<const double> input_material_faces,
                                            std::span<const double> input_free_solids,
                                            grid::FaceValues<double>& output_faces,
                                            std::span<double> output_material_faces,
                                            std::span<double> output_free_solids
                                        ) {
    return ComputeMomentumFromVelocityOnValues(
        buffers,
        input_faces,
        input_material_faces,
        input_free_solids,
        output_faces,
        output_material_faces,
        output_free_solids
    );
  };
#if defined(FLUIDITY_HAS_GPU)
  if (buffers.run_on() == RunOn::kGpu) {
    return SolveOnGpu(buffers, settings, momentum, velocity, records);
  }
#endif
  return SolveWithOperator(buffers, settings, momentum, velocity, records, apply_to_all);
}

InnerSolveState BuildInnerSolveState(
    ViscosityBuffers& buffers,
    const grid::FaceValues<double>& momentum,
    grid::FaceValues<double>& velocity,
    const VelocitySolveSettings& settings,
    const InnerSolveRecords& records,
    InnerSolveControl* control
) {
  ViscosityArrays& arrays = buffers.arrays();
  const RecordArrays no_records;
  SolveArrays solve = BuildSolveArrays(buffers, momentum, velocity, no_records);
  solve.material_momentum = records.material_face_momentum;
  solve.material_velocity = records.material_face_velocity;
  solve.solid_momentum = records.free_solid_momentum;
  solve.solid_motion = records.free_solid_motion;
  const RecordValues direction_records = {
      .material_face_velocity = solve.material_direction,
      .free_solid_motion = solve.solid_direction,
      .material_face_momentum = solve.material_operator_output,
      .free_solid_momentum = solve.solid_operator_output,
  };
  const RecordValues velocity_records = {
      .material_face_velocity = solve.material_velocity,
      .free_solid_motion = solve.solid_motion,
      .material_face_momentum = solve.material_operator_output,
      .free_solid_momentum = solve.solid_operator_output,
  };
  InnerSolveState state;
  state.control = control;
  state.direction_call =
      BuildPassCall(buffers, arrays.direction.data(), arrays.operator_output.data(), direction_records);
  state.velocity_call = BuildPassCall(buffers, velocity.data(), arrays.operator_output.data(), velocity_records);
  state.momentum = momentum.data();
  state.velocity = velocity.data();
  state.diagonal = arrays.velocity_diagonal.data();
  state.error = arrays.error.data();
  state.scaled_error = arrays.scaled_error.data();
  state.direction = arrays.direction.data();
  state.operator_output = arrays.operator_output.data();
  state.partials = arrays.power_partials.data();
  state.block_count = solve.block_count;
  state.face_place_count = solve.face_place_count;
  state.max_iterations = settings.max_iterations;
  state.tolerance = settings.tolerance;
  state.material_words = arrays.material_face_words.data();
  state.material_momentum = solve.material_momentum;
  state.material_velocity = solve.material_velocity;
  state.material_diagonal = solve.material_diagonal;
  state.material_error = solve.material_error;
  state.material_scaled_error = solve.material_scaled_error;
  state.material_direction = solve.material_direction;
  state.material_operator_output = solve.material_operator_output;
  state.material_face_count = solve.material_face_count;
  state.solid_momentum = solve.solid_momentum;
  state.solid_motion = solve.solid_motion;
  state.solid_blocks = arrays.free_solid_blocks.data();
  state.solid_entries = arrays.free_solid_entries.data();
  state.solid_points = {
      .solid_index_of_point = arrays.solid_index_of_point.data(),
      .coefficients = arrays.solid_point_coefficients.data(),
      .first_point_of_block = arrays.first_point_of_block.data(),
      .block_count = solve.block_count,
  };
  state.solid_factor = arrays.free_solid_factors.data();
  state.solid_error = solve.solid_error;
  state.solid_scaled_error = solve.solid_scaled_error;
  state.solid_direction = solve.solid_direction;
  state.solid_operator_output = solve.solid_operator_output;
  state.free_solid_count = solve.free_solid_count;
  state.is_factor_wanted = buffers.are_free_solid_factors_current() ? 0U : 1U;
  return state;
}

}  // namespace fluidity::viscosity
