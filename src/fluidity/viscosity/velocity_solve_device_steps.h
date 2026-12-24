// The per-thread steps of the inner solve of the viscous velocity on the GPU: one face place, one cell block or one
// scalar step, shared by the GPU function and the CPU replay.
//
// Purpose: give the GPU's launches of viscosity/velocity_solve_gpu.cu and the CPU replay test the same code for each
//   step of the conjugate gradient solve of viscosity/velocity_solve.h, so the GPU adds the same numbers in the same
//   order as the CPU and writes the same bits, with no read of the GPU by the CPU inside the solve (the one read is the
//   control record, after the launches).
//
// Idea: the CPU solve is a loop whose every decision is a number the CPU has just computed. Here each decision is made
//   by a one-thread step that reads the numbers an earlier launch left in the control record (InnerSolveControl) and
//   writes the decision there, and each launch after it reads the record before it works. The caller starts the
//   iterations one after the other, max_iterations of them, without waiting. Once the solve is accepted or has failed,
//   every later launch finds is_finished or is_failed set and returns at once, so the extra iterations cost the
//   launches only. The record is read by the CPU once, after the solves it wants to know about. A failure follows the
//   rule of the passes (viscosity/viscosity_pass_steps.h): an item that fails offers its failure key, the smallest key
//   is the failure the CPU finds first (the pass, then the face place, then the detail), and the one-thread step
//   kSettle after the launch finds that item again, writes its failure to the record and sets is_failed, so the
//   failure does not depend on the order of the threads. A decision step that fails writes its failure itself.
//   The dot product of two face arrays is one partial for each cell block (kDotBlocks), written by one thread for each
//   block in the place order of the CPU, and one thread that adds the partials with math::TreeSumOf in block order
//   (kNextProduct, kCurvature), the same tree as the CPU's, so the sum has the CPU's bits. A largest magnitude is a
//   maximum, which does not depend on the order: one partial for each block (kLargestOfBlocks), then one thread that
//   takes the largest (kFoldLargest). No floating-point atomic is used anywhere.
//   The unknowns are the face places, then the near material faces, then the free solids' six motions each, in that
//   order everywhere (the CPU solve's order): a launch over "the unknowns" has a thread for each face place, near face
//   and free solid, and a launch over "the values" a thread for each face place, near face and one of the six values of
//   each free solid. A dot product adds, once and in this order, the face part (the block partials, math::TreeSumOf),
//   the near face part and the free solid part (each math::TreeSumOf, by one thread), as ComputeDotOfUnknowns does. The
//   operator's momentum of a free solid is the sum over the cell blocks of the block's partial (kSolidPartials, a
//   thread for each block and solid), then one thread for each value that adds the partials in block order and the mass
//   block part, so no sum crosses threads. The factor of a free solid's whole 6 x 6 block is made by one thread for
//   each solid (ComputeFreeSolidFactorOfOperator), in kDiagonal for the joint solve and in kStart for a solve of its
//   own.
//
// Steps of one inner solve, in launch order (the loop is viscosity/velocity_solve_loop.h):
//   begin   kBeginSolve, kStart (diagonal, velocity 0, error = momentum, one thread for each unknown), kSettle,
//           kLargestOfBlocks, kFoldLargest, kZeroMomentum (a momentum of 0 ends the solve with 0 iterations),
//           kScaledError, kDotBlocks, kNextProduct (the first error product), kDirection (the scaled error itself).
//   each iteration (max_iterations times)
//           kCheckProduct, the point pass, the solid partials and the face pass on the direction, kSettle, kDotBlocks,
//           kCurvature (the
//           step), kStep, kSettle, kLargestOfBlocks, kFoldLargest, kAfterStep (is the true error wanted), the three
//           passes on the velocity, kSettle, kTrueError, kSettle, kLargestOfBlocks, kFoldLargest, kAccept,
//           kScaledError, kDotBlocks, kNextProduct, kDirection.
//
// Words:
//   control record   the one InnerSolveControl the steps share, in GPU memory; the CPU reads it back whole
//   settle           the one-thread step that turns the smallest offered failure key into the record's failure
//   solved face      a face place whose face inertia is above 0
// Owns:    InnerSolveControl, InnerSolveState, InnerSolveStage, InnerStageArgs, ApplyInnerStageAt,
//          kPassSolveStart, kPassSolveStartMaterial, kPassSolveStartSolid, kPassSolveStep, kPassSolveStepMaterial,
//          kPassSolveStepSolid, kPassSolveTrueError, kPassSolveTrueErrorMaterial, kPassSolveTrueErrorSolid,
//          kStartSolidDetailCount, FindSolveFailureOfKey, ApplySolveFailure, BuildSolveFaceFailure,
//          BuildSolveNumberFailure, ComputeIsSolveRunning, ComputeIsNormalNumber, ApplyDiagonalAt,
//          ApplyDiagonalOfMaterialFaceAt, ApplyFactorAt, FindFirstNotFiniteMomentumOfSolid, ValueAt, FindValueAt,
//          ComputeDotOfUnknownsAt, ApplyStartOfRecordAt, ComputeUnknownCount, ComputeValueCount
// Uses:    FLUIDITY_CPU_AND_GPU (base/cpu_and_gpu.h), math::Abs, math::Max, math::IsFinite (base/scalar_math.h),
//          math::TreeSumOf (base/tree_sum.h), kFacePlacesPerBlock (grid/grid_ids.h), ViscosityPassCall and the pass
//          steps (viscosity/viscosity_pass_steps.h), ComputeDiagonalOfFace, ComputeDotOfBlock,
//          ComputeScaledErrorOfFace, ComputeNextDirectionOfFace, ComputeMaterialFaceDot, ComputeFreeSolidDot,
//          ApplyFreeSolidFactor, ComputeFreeSolidFactorOfOperator, SolidPointCoefficients
//          (viscosity/velocity_solve_steps.h), ApplySolidPartialAt, ApplyRecordMomentumAt (viscosity_pass_steps.h),
//          MaterialFaceWords, FindMassOfMaterialFace, FindFacePlaceOfMaterialFace (viscosity/viscous_solid_types.h),
//          ViscosityStatusRecord (viscosity/viscosity_status_record.h)
// Used by: viscosity/velocity_solve_gpu.cu, viscosity/velocity_solve_loop.h, viscosity/solve_viscosity_and_pressure_
//          steps.h, and the tests of the steps
// Read:    docs/method-paper/fluidity-method.typ <sec-viscosity-solve>

#pragma once

#include <cstddef>
#include <cstdint>

#include "fluidity/base/cpu_and_gpu.h"
#include "fluidity/base/scalar_math.h"
#include "fluidity/base/tree_sum.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/viscosity/deformation_rate.h"
#include "fluidity/viscosity/velocity_solve_steps.h"
#include "fluidity/viscosity/viscosity_error.h"
#include "fluidity/viscosity/viscosity_pass_steps.h"
#include "fluidity/viscosity/viscosity_status_record.h"
#include "fluidity/viscosity/viscous_solid_types.h"

namespace fluidity::viscosity {

// The pass numbers of the inner solve's failure keys, after the passes' own (viscosity_pass_steps.h gives 1 to 5). A
// key is (pass, item, detail), and the passes run faces, then near faces, then free solids, as the CPU's loops meet
// them, so the smallest key is the CPU's first failure.
//   kPassSolveStart*     the start: a face place has 3 details (0 a face inertia that is negative or NaN, 1 a diagonal
//                        that is not finite, 2 a momentum that is not finite), a near face 2 (0 its diagonal, 1 its
//                        momentum), a free solid kStartSolidDetailCount (0 a mass block that is no symmetric positive
//                        definite matrix, 1 a block of the operator with no usable factor, 2 to 7 the momentum value
//                        2 less)
//   kPassSolveStep*      the step: 2 details for a place, near face or free solid value (0 the moved velocity or
//                        motion, 1 the moved error)
//   kPassSolveTrueError* the true error: 1 detail
inline constexpr std::uint32_t kPassSolveStart = 6;
inline constexpr std::uint32_t kPassSolveStartMaterial = 7;
inline constexpr std::uint32_t kPassSolveStartSolid = 8;
inline constexpr std::uint32_t kPassSolveStep = 9;
inline constexpr std::uint32_t kPassSolveStepMaterial = 10;
inline constexpr std::uint32_t kPassSolveStepSolid = 11;
inline constexpr std::uint32_t kPassSolveTrueError = 12;
inline constexpr std::uint32_t kPassSolveTrueErrorMaterial = 13;
inline constexpr std::uint32_t kPassSolveTrueErrorSolid = 14;
inline constexpr std::uint32_t kStartSolidDetailCount = 8;

// The smallest positive number that is a normal number (not subnormal): std::isnormal's limit.
inline constexpr double kSmallestNormalNumber = 2.2250738585072014e-308;

// The control record of the GPU solves of one call, 160 bytes: what the one-thread steps decide and the launches read,
// and what the CPU reads back. Written by the GPU only, after the CPU wrote its start (a record of defaults).
struct InnerSolveControl {
  ViscosityStatusRecord status;  // The smallest offered failure key, and the failure once settled.
  std::uint32_t is_failed = 0;  // 1 once a failure is written to status.failure; every later launch returns at once.
  std::uint32_t is_finished = 0;  // 1 once the running solve is accepted; every later launch of it returns at once.
  std::uint32_t operator_wanted = 0;  // 0 none, 1 the operator on the direction, 2 on the velocity: gates the passes.
  std::uint32_t is_direction_fresh = 0;  // 1: the next direction is the scaled error, 0: it adds the conjugacy term.
  std::uint32_t is_true_error_wanted = 0;  // 1 in an iteration whose true error is computed.
  std::int32_t iteration_count = 0;  // Iterations started by the running solve.
  std::int32_t velocity_solve_count = 0;  // Accepted solves since the call started.
  std::int32_t velocity_iteration_count = 0;  // Iterations of the accepted solves since the call started.
  double largest_momentum_entry = 0;  // kg m/s: the largest |momentum| at a solved face.
  double largest_running_error = 0;  // kg m/s: after the step of the running iteration.
  double largest_true_error = 0;  // kg m/s: of the running iteration's true error.
  double error_limit = 0;  // kg m/s: the tolerance times largest_momentum_entry.
  double error_product = 0;  // error . scaled error.
  double conjugacy_coefficient = 0;  // error product now over error product before.
  double step = 0;  // The step of the running iteration.
  double largest_momentum_error = 0;  // kg m/s: the true error of the last accepted solve.
  double overlap = 0;  // The joint solve's overlap of two responses.
  double norm = 0;  // The joint solve's norm of a response.
  double pressure_step = 0;  // The joint solve's step of the pressure.
};
static_assert(sizeof(InnerSolveControl) == 160, "the CPU and the GPU read one layout of InnerSolveControl");

// The steps of the inner solve; the launch of each is told by viscosity/velocity_solve_loop.h.
enum class InnerSolveStage : std::uint8_t {
  kBeginSolve,  // 1 thread: resets the running solve's fields.
  kDiagonal,  // A thread for each unknown: the diagonal alone, the factor of a free solid (the joint solve's step 3).
  kStart,  // A thread for each unknown: diagonal, velocity 0, error = momentum.
  kSettle,  // 1 thread: the smallest offered key becomes the failure.
  kLargestOfBlocks,  // A thread for each block: the largest |args.first| over its solved faces, into the partials.
  kFoldLargest,  // 1 thread: the largest of the partials, near faces and free solid values into the field args.which.
  kZeroMomentum,  // 1 thread: a momentum of 0 ends the solve; else the error limit.
  kScaledError,  // A thread for each unknown.
  kDotBlocks,  // A thread for each block: the dot of args.first and args.second over its face places.
  kNextProduct,  // 1 thread: the error product from the partials and the records' dot, the conjugacy coefficient.
  kDirection,  // A thread for each value: the fresh or the next direction.
  kCheckProduct,  // 1 thread: starts an iteration, checks the error product.
  kPointRates,  // A thread for each rate point: the point pass of the operator args.which names.
  kSolidPartials,  // A thread for each (cell block, free solid): the partials of the free solids' matrix rows.
  kFaceMomentum,  // A thread for each face place, near face and free solid value: the face pass and the record pass.
  kCurvature,  // 1 thread: the curvature from the partials and the records' dot, and the step.
  kStep,  // A thread for each value: moves the velocity and the error.
  kAfterStep,  // 1 thread: whether the true error is wanted.
  kTrueError,  // A thread for each value: the momentum minus the operator's output.
  kAccept,  // 1 thread: accepts the solve, or fails it at the last iteration.
};

// What a launch needs beside the state: the face arrays of a dot or a largest, the near face arrays and the free solid
// arrays of the same vector (null when the call has none of the kind), and `which`: for kFoldLargest the field to write
// (0 largest_momentum_entry, 1 largest_running_error, 2 largest_true_error), for the passes the operator's input (1 the
// direction, 2 the velocity).
struct InnerStageArgs {
  const double* first = nullptr;
  const double* second = nullptr;
  const double* first_materials = nullptr;
  const double* second_materials = nullptr;
  const double* first_solids = nullptr;
  const double* second_solids = nullptr;
  std::uint32_t which = 0;
};

// What the steps read and write, as plain pointers on one processor: the buffers' arrays and the caller's momentum
// and velocity, with the near faces' and the free solids' arrays (null, with a count of 0, when the rate points hold
// none). The two calls are the operator's input (the direction and the velocity); both write the operator's output. The
// solve owns none of them.
struct InnerSolveState {
  InnerSolveControl* control = nullptr;
  ViscosityPassCall direction_call;  // velocity = the direction, momentum = the operator output.
  ViscosityPassCall velocity_call;  // velocity = the solved velocity, momentum = the operator output.
  const double* momentum = nullptr;  // kg m/s, the caller's.
  double* velocity = nullptr;  // m/s, the caller's.
  double* diagonal = nullptr;
  double* error = nullptr;
  double* scaled_error = nullptr;
  double* direction = nullptr;
  double* operator_output = nullptr;
  double* partials = nullptr;  // block_count entries: the partials of a dot or a largest.
  std::uint32_t block_count = 0;
  std::uint32_t face_place_count = 0;
  std::int32_t max_iterations = 0;
  double tolerance = 0;
  // The near faces: one value each in these arrays. The words and the diagonal are the buffers', the momentum and the
  // velocity w the caller's, the others the working vectors.
  const MaterialFaceWords* material_words = nullptr;
  const double* material_momentum = nullptr;
  double* material_velocity = nullptr;
  double* material_diagonal = nullptr;
  double* material_error = nullptr;
  double* material_scaled_error = nullptr;
  double* material_direction = nullptr;
  double* material_operator_output = nullptr;
  std::uint32_t material_face_count = 0;
  // The free solids: six values each. The factor is the 36 numbers of the Cholesky factor of the whole block.
  const double* solid_momentum = nullptr;
  double* solid_motion = nullptr;
  const double* solid_blocks = nullptr;  // The mass blocks, 36 numbers each.
  const std::int32_t* solid_entries = nullptr;  // The solid entry of each free solid in the rate points' records.
  SolidPointCoefficients solid_points;  // The stored R of the rate points, for the factor.
  double* solid_factor = nullptr;
  double* solid_error = nullptr;
  double* solid_scaled_error = nullptr;
  double* solid_direction = nullptr;
  double* solid_operator_output = nullptr;
  std::uint32_t free_solid_count = 0;
  // Whether kStart makes the factors of the free solids (a solve of its own); the joint solve made them in kDiagonal.
  std::uint32_t is_factor_wanted = 0;
};

// The number of threads of a launch over the unknowns: a face place, a near face or a free solid each.
FLUIDITY_CPU_AND_GPU inline std::uint32_t ComputeUnknownCount(const InnerSolveState& state) {
  return state.face_place_count + state.material_face_count + state.free_solid_count;
}

// The number of threads of a launch over the values: a face place, a near face or one of the six values of a free solid
// each.
FLUIDITY_CPU_AND_GPU inline std::uint32_t ComputeValueCount(const InnerSolveState& state) {
  return state.face_place_count + state.material_face_count + (6U * state.free_solid_count);
}

// Whether the running solve goes on: no failure and not accepted.
FLUIDITY_CPU_AND_GPU inline bool ComputeIsSolveRunning(const InnerSolveControl* control) {
  return control->is_failed == 0 && control->is_finished == 0;
}

// A failure of kind `error` at face place `face_place` with the measured number `value`.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: the face place and the measured number are different quantities that the call sites name.
FLUIDITY_CPU_AND_GPU inline ViscosityFailure
BuildSolveFaceFailure(ViscosityError error, std::uint32_t face_place, double value) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  ViscosityFailure failure;
  failure.error = error;
  failure.face_piece_index.value = face_place;
  failure.magnitude = value;
  return failure;
}

// A failure of kind `error` that names no place, with the measured number `value`: a dot, a curvature, a step.
FLUIDITY_CPU_AND_GPU inline ViscosityFailure BuildSolveNumberFailure(ViscosityError error, double value) {
  ViscosityFailure failure;
  failure.error = error;
  failure.magnitude = value;
  return failure;
}

// Writes `failure` to the record and stops every later launch of the solve.
FLUIDITY_CPU_AND_GPU inline void ApplySolveFailure(InnerSolveControl* control, const ViscosityFailure& failure) {
  control->status.failure = failure;
  control->is_failed = 1;
  control->operator_wanted = 0;
}

// Whether `value` is a normal number: finite, not 0, not subnormal (std::isnormal, which is not a GPU function).
FLUIDITY_CPU_AND_GPU inline bool ComputeIsNormalNumber(double value) {
  return math::IsFinite(value) && math::Abs(value) >= kSmallestNormalNumber;
}

// Finds again the failure of the item whose key is `failure_key`, for a key of the passes of the operator and of the
// solve (passes 1 to 14), from the arrays the launches wrote. Gives kInternalFault for a key that names no failing
// item. A free solid's factor that failed holds the number that failed in its first entry (ApplyFactorAt wrote it
// there).
FLUIDITY_CPU_AND_GPU inline ViscosityFailure
// NOLINTNEXTLINE(readability-function-cognitive-complexity): one case for each pass of the solve.
FindSolveFailureOfKey(const InnerSolveState& state, std::uint64_t failure_key) {
  const auto pass = static_cast<std::uint32_t>(failure_key >> 56U);
  const std::uint64_t item = failure_key & (kFailureKeyItemLimit - 1);
  if (pass <= kPassFreeSolidMomentum) {
    return FindPassFailureOfKey(state.direction_call, failure_key);
  }
  if (pass == kPassSolveStart) {
    const auto face_place = static_cast<std::uint32_t>(item / 3U);
    const std::uint64_t detail = item % 3U;
    if (face_place < state.face_place_count) {
      if (detail == 0) {
        return BuildSolveFaceFailure(
            ViscosityError::kBadInput,
            face_place,
            state.direction_call.face_inertia[face_place]
        );
      }
      if (detail == 1) {
        return BuildSolveFaceFailure(ViscosityError::kNotFinite, face_place, state.diagonal[face_place]);
      }
      return BuildSolveFaceFailure(ViscosityError::kNotFinite, face_place, state.momentum[face_place]);
    }
  }
  if (pass == kPassSolveStartMaterial && item / 2U < state.material_face_count) {
    const auto face = static_cast<std::uint32_t>(item / 2U);
    const std::uint32_t place = FindFacePlaceOfMaterialFace(state.material_words[face].first_word);
    const double value = item % 2U == 0 ? state.material_diagonal[face] : state.material_momentum[face];
    return BuildSolveFaceFailure(ViscosityError::kNotFinite, place, value);
  }
  if (pass == kPassSolveStartSolid && item / kStartSolidDetailCount < state.free_solid_count) {
    const auto free_solid = static_cast<std::uint32_t>(item / kStartSolidDetailCount);
    const auto detail = static_cast<std::uint32_t>(item % kStartSolidDetailCount);
    if (detail == 0) {
      return BuildSolveNumberFailure(ViscosityError::kBadInput, static_cast<double>(free_solid));
    }
    if (detail == 1) {
      return BuildSolveNumberFailure(ViscosityError::kNotFinite, state.solid_factor[std::uint64_t{free_solid} * 36U]);
    }
    return BuildSolveNumberFailure(
        ViscosityError::kNotFinite,
        state.solid_momentum[(std::uint64_t{free_solid} * 6U) + (detail - 2U)]
    );
  }
  if (pass == kPassSolveStep && item / 2U < state.face_place_count) {
    const auto face_place = static_cast<std::uint32_t>(item / 2U);
    const double value = item % 2U == 0 ? state.velocity[face_place] : state.error[face_place];
    return BuildSolveFaceFailure(ViscosityError::kNotFinite, face_place, value);
  }
  if (pass == kPassSolveStepMaterial && item / 2U < state.material_face_count) {
    const auto face = static_cast<std::uint32_t>(item / 2U);
    const std::uint32_t place = FindFacePlaceOfMaterialFace(state.material_words[face].first_word);
    const double value = item % 2U == 0 ? state.material_velocity[face] : state.material_error[face];
    return BuildSolveFaceFailure(ViscosityError::kNotFinite, place, value);
  }
  if (pass == kPassSolveStepSolid && item / 2U < std::uint64_t{6} * state.free_solid_count) {
    const std::uint64_t value_index = item / 2U;
    const double value = item % 2U == 0 ? state.solid_motion[value_index] : state.solid_error[value_index];
    return BuildSolveNumberFailure(ViscosityError::kNotFinite, value);
  }
  if (pass == kPassSolveTrueError && item < state.face_place_count) {
    return BuildSolveFaceFailure(ViscosityError::kNotFinite, static_cast<std::uint32_t>(item), state.error[item]);
  }
  if (pass == kPassSolveTrueErrorMaterial && item < state.material_face_count) {
    const std::uint32_t place = FindFacePlaceOfMaterialFace(state.material_words[item].first_word);
    return BuildSolveFaceFailure(ViscosityError::kNotFinite, place, state.material_error[item]);
  }
  if (pass == kPassSolveTrueErrorSolid && item < std::uint64_t{6} * state.free_solid_count) {
    return BuildSolveNumberFailure(ViscosityError::kNotFinite, state.solid_error[item]);
  }
  ViscosityFailure fault;
  fault.error = ViscosityError::kInternalFault;
  return fault;
}

// The largest magnitude of `values` over the solved faces of cell block `block` (face inertia above 0, as the CPU
// loops skip a given face), from +0.0. A maximum does not depend on the order.
// NOLINTBEGIN(bugprone-easily-swappable-parameters): the face inertia and the values are named at the calls.
FLUIDITY_CPU_AND_GPU inline double
ComputeLargestOfBlock(const double* face_inertia, const double* values, std::uint32_t block) {
  const std::uint32_t first_place = block * static_cast<std::uint32_t>(grid::kFacePlacesPerBlock);
  const std::uint32_t end_place = first_place + static_cast<std::uint32_t>(grid::kFacePlacesPerBlock);
  double largest = 0.0;
  for (std::uint32_t place = first_place; place < end_place; ++place) {
    if (face_inertia[place] != 0.0) {
      largest = math::Max(largest, math::Abs(values[place]));
    }
  }
  return largest;
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// The sum of `partials` over `block_count` blocks in the fixed tree, in block order.
FLUIDITY_CPU_AND_GPU inline double ComputeTreeSumOfPartials(const double* partials, std::uint32_t block_count) {
  return math::TreeSumOf(block_count, [partials](std::size_t block) {
    return partials[block];
  });
}

// Writes the diagonal of face place `place` and gives the failure key of a face inertia that is negative or NaN
// (detail 0) or a diagonal that is not finite (detail 1), as the CPU's ApplyDiagonalOfFacePlace fails; else
// kNoFailureKey.
FLUIDITY_CPU_AND_GPU inline std::uint64_t ApplyDiagonalAt(const InnerSolveState& state, std::uint32_t place) {
  const double place_inertia = state.direction_call.face_inertia[place];
  if (!(place_inertia >= 0.0)) {
    return ToViscosityFailureKey(kPassSolveStart, place, 0, 3);
  }
  const std::uint32_t first_use = state.direction_call.first_use_of_face[place];
  const std::uint32_t use_count = state.direction_call.first_use_of_face[place + 1] - first_use;
  const double place_diagonal =
      ComputeDiagonalOfFace(place_inertia, state.direction_call.point_uses + first_use, use_count);
  state.diagonal[place] = place_diagonal;
  return math::IsFinite(place_diagonal) ? kNoFailureKey : ToViscosityFailureKey(kPassSolveStart, place, 1, 3);
}

// Writes the diagonal of near face `face` and gives the failure key (pass kPassSolveStartMaterial, detail 0) of a
// diagonal that is not finite, as the CPU's ApplyDiagonalOfMaterialFace fails; else kNoFailureKey.
FLUIDITY_CPU_AND_GPU inline std::uint64_t
ApplyDiagonalOfMaterialFaceAt(const InnerSolveState& state, std::uint32_t face) {
  const double face_mass = FindMassOfMaterialFace(state.material_words[face].second_word);
  const std::uint32_t unknown = state.face_place_count + face;
  const std::uint32_t first_use = state.direction_call.first_use_of_face[unknown];
  const std::uint32_t use_count = state.direction_call.first_use_of_face[unknown + 1] - first_use;
  const double face_diagonal = ComputeDiagonalOfFace(face_mass, state.direction_call.point_uses + first_use, use_count);
  state.material_diagonal[face] = face_diagonal;
  return math::IsFinite(face_diagonal) ? kNoFailureKey : ToViscosityFailureKey(kPassSolveStartMaterial, face, 0, 2);
}

// Writes the factor of the whole 6 x 6 block of free solid `free_solid` (ComputeFreeSolidFactorOfOperator) and gives
// the failure key of a mass block that is no symmetric positive definite matrix (kPassSolveStartSolid, detail 0) or of
// a block with no usable factor (detail 1, the number that failed written to the factor's first entry); else
// kNoFailureKey.
FLUIDITY_CPU_AND_GPU inline std::uint64_t ApplyFactorAt(const InnerSolveState& state, std::uint32_t free_solid) {
  const std::uint64_t first_entry = std::uint64_t{free_solid} * 36U;
  const FreeSolidFactorResult made = ComputeFreeSolidFactorOfOperator(
      state.solid_points,
      state.solid_entries[free_solid],
      state.solid_blocks + first_entry,
      state.solid_factor + first_entry
  );
  if (made.detail == kFactorBadMass) {
    return ToViscosityFailureKey(kPassSolveStartSolid, free_solid, 0, kStartSolidDetailCount);
  }
  if (made.detail == kFactorNotFinite) {
    state.solid_factor[first_entry] = made.magnitude;
    return ToViscosityFailureKey(kPassSolveStartSolid, free_solid, 1, kStartSolidDetailCount);
  }
  return kNoFailureKey;
}

// The failure key (kPassSolveStartSolid, details 2 to 7) of the first of the six momentum values of free solid
// `free_solid` that is not finite, or kNoFailureKey.
FLUIDITY_CPU_AND_GPU inline std::uint64_t
FindFirstNotFiniteMomentumOfSolid(const double* momentum_values, std::uint32_t free_solid) {
  for (std::uint32_t value = 0; value < 6; ++value) {
    if (!math::IsFinite(momentum_values[value])) {
      return ToViscosityFailureKey(kPassSolveStartSolid, free_solid, 2 + value, kStartSolidDetailCount);
    }
  }
  return kNoFailureKey;
}

// The arrays and the place of one value of a launch over the values: kind 0 a face place, 1 a near face, 2 a free
// solid value (`index` is then 6 x solid + k, the place in the arrays of the six values). `kind` is also what the
// failure pass of the value adds to its face place pass.
struct ValueAt {
  std::uint32_t kind = 0;
  std::uint32_t index = 0;
  const double* momentum = nullptr;
  double* velocity = nullptr;
  double* error = nullptr;
  const double* scaled_error = nullptr;
  double* direction = nullptr;
  const double* operator_output = nullptr;
};

// Gives the arrays of value `thread` of a launch over the values: the face places first, then the near faces, then the
// six values of each free solid.
FLUIDITY_CPU_AND_GPU inline ValueAt FindValueAt(const InnerSolveState& state, std::uint32_t thread) {
  if (thread < state.face_place_count) {
    return {
        .kind = 0,
        .index = thread,
        .momentum = state.momentum,
        .velocity = state.velocity,
        .error = state.error,
        .scaled_error = state.scaled_error,
        .direction = state.direction,
        .operator_output = state.operator_output,
    };
  }
  const std::uint32_t after_faces = thread - state.face_place_count;
  if (after_faces < state.material_face_count) {
    return {
        .kind = 1,
        .index = after_faces,
        .momentum = state.material_momentum,
        .velocity = state.material_velocity,
        .error = state.material_error,
        .scaled_error = state.material_scaled_error,
        .direction = state.material_direction,
        .operator_output = state.material_operator_output,
    };
  }
  return {
      .kind = 2,
      .index = after_faces - state.material_face_count,
      .momentum = state.solid_momentum,
      .velocity = state.solid_motion,
      .error = state.solid_error,
      .scaled_error = state.solid_scaled_error,
      .direction = state.solid_direction,
      .operator_output = state.solid_operator_output,
  };
}

// The dot product of the unknowns from the partials of the faces that kDotBlocks wrote and the arrays of `args`: the
// faces' tree, then the near faces' tree added, then the free solids' tree added, as ComputeDotOfUnknowns adds them.
FLUIDITY_CPU_AND_GPU inline double ComputeDotOfUnknownsAt(const InnerSolveState& state, const InnerStageArgs& args) {
  double dot = ComputeTreeSumOfPartials(state.partials, state.block_count);
  dot += ComputeMaterialFaceDot(args.first_materials, args.second_materials, state.material_face_count);
  dot += ComputeFreeSolidDot(args.first_solids, args.second_solids, state.free_solid_count);
  return dot;
}

// Runs thread `record_thread` of kStart for the records: the near faces first, then the free solids. A near face gets
// its diagonal, velocity 0 and error = momentum; a free solid its factor (when state.is_factor_wanted), motion 0 and
// error = momentum. Gives the smallest failure key of the thread, or kNoFailureKey.
FLUIDITY_CPU_AND_GPU inline std::uint64_t
ApplyStartOfRecordAt(const InnerSolveState& state, std::uint32_t record_thread) {
  if (record_thread < state.material_face_count) {
    const std::uint32_t face = record_thread;
    const std::uint64_t diagonal_key = ApplyDiagonalOfMaterialFaceAt(state, face);
    if (diagonal_key != kNoFailureKey) {
      return diagonal_key;
    }
    const double momentum_entry = state.material_momentum[face];
    if (!math::IsFinite(momentum_entry)) {
      return ToViscosityFailureKey(kPassSolveStartMaterial, face, 1, 2);
    }
    state.material_velocity[face] = 0.0;
    state.material_error[face] = momentum_entry;
    return kNoFailureKey;
  }
  const std::uint32_t free_solid = record_thread - state.material_face_count;
  if (state.is_factor_wanted != 0) {
    const std::uint64_t factor_key = ApplyFactorAt(state, free_solid);
    if (factor_key != kNoFailureKey) {
      return factor_key;
    }
  }
  const std::uint64_t first_value = std::uint64_t{free_solid} * 6U;
  const std::uint64_t moment_key = FindFirstNotFiniteMomentumOfSolid(state.solid_momentum + first_value, free_solid);
  for (std::uint32_t value = 0; value < 6; ++value) {
    state.solid_motion[first_value + value] = 0.0;
    state.solid_error[first_value + value] = state.solid_momentum[first_value + value];
  }
  return moment_key;
}

// Runs thread `thread` of the launch of `stage` and gives the failure key the thread offers, or kNoFailureKey. The
// launch's threads are numbered from 0; the caller runs those below the stage's count (see InnerSolveStage). The
// caller applies the key with an atomic minimum into control->status.failure_key.
//
// Requires: the arrays of `state` are on the processor that runs the step and hold the sizes InnerSolveState says.
// Order: a step reads only what an earlier launch wrote, except kStart, kStep and kTrueError, each of which reads
//   and writes one face place of its own, so the values do not depend on the order of a launch's threads.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): one case for each step of the solve.
FLUIDITY_CPU_AND_GPU inline std::uint64_t ApplyInnerStageAt(
    const InnerSolveState& state,
    InnerSolveStage stage,
    const InnerStageArgs& args,
    std::uint32_t thread
) {
  InnerSolveControl* control = state.control;
  const double* face_inertia = state.direction_call.face_inertia;
  switch (stage) {
    case InnerSolveStage::kBeginSolve: {
      if (control->is_failed != 0) {
        return kNoFailureKey;
      }
      control->is_finished = 0;
      control->operator_wanted = 0;
      control->is_direction_fresh = 1;
      control->is_true_error_wanted = 0;
      control->iteration_count = 0;
      control->largest_momentum_entry = 0.0;
      control->largest_running_error = 0.0;
      control->largest_true_error = 0.0;
      control->error_limit = 0.0;
      control->error_product = 0.0;
      control->conjugacy_coefficient = 0.0;
      control->step = 0.0;
      return kNoFailureKey;
    }
    case InnerSolveStage::kDiagonal: {
      if (control->is_failed != 0) {
        return kNoFailureKey;
      }
      if (thread < state.face_place_count) {
        return ApplyDiagonalAt(state, thread);
      }
      const std::uint32_t after_faces = thread - state.face_place_count;
      if (after_faces < state.material_face_count) {
        return ApplyDiagonalOfMaterialFaceAt(state, after_faces);
      }
      return ApplyFactorAt(state, after_faces - state.material_face_count);
    }
    case InnerSolveStage::kStart: {
      if (!ComputeIsSolveRunning(control)) {
        return kNoFailureKey;
      }
      if (thread >= state.face_place_count) {
        return ApplyStartOfRecordAt(state, thread - state.face_place_count);
      }
      const std::uint32_t place = thread;
      const std::uint64_t diagonal_key = ApplyDiagonalAt(state, place);
      if (diagonal_key != kNoFailureKey) {
        return diagonal_key;
      }
      if (face_inertia[place] == 0.0) {
        state.error[place] = 0.0;
        return kNoFailureKey;
      }
      const double momentum_entry = state.momentum[place];
      if (!math::IsFinite(momentum_entry)) {
        return ToViscosityFailureKey(kPassSolveStart, place, 2, 3);
      }
      state.velocity[place] = 0.0;
      state.error[place] = momentum_entry;
      return kNoFailureKey;
    }
    case InnerSolveStage::kSettle: {
      if (control->is_failed != 0 || control->status.failure_key == kNoFailureKey) {
        return kNoFailureKey;
      }
      if (control->status.failure_key == kInternalFaultFailureKey) {
        ViscosityFailure fault;
        fault.error = ViscosityError::kInternalFault;
        ApplySolveFailure(control, fault);
        return kNoFailureKey;
      }
      ApplySolveFailure(control, FindSolveFailureOfKey(state, control->status.failure_key));
      return kNoFailureKey;
    }
    case InnerSolveStage::kLargestOfBlocks: {
      if (ComputeIsSolveRunning(control)) {
        state.partials[thread] = ComputeLargestOfBlock(face_inertia, args.first, thread);
      }
      return kNoFailureKey;
    }
    case InnerSolveStage::kFoldLargest: {
      if (!ComputeIsSolveRunning(control)) {
        return kNoFailureKey;
      }
      double largest = 0.0;
      for (std::uint32_t block = 0; block < state.block_count; ++block) {
        largest = math::Max(largest, state.partials[block]);
      }
      for (std::uint32_t face = 0; face < state.material_face_count; ++face) {
        largest = math::Max(largest, math::Abs(args.first_materials[face]));
      }
      for (std::uint32_t value = 0; value < 6U * state.free_solid_count; ++value) {
        largest = math::Max(largest, math::Abs(args.first_solids[value]));
      }
      double* field = &control->largest_momentum_entry;
      if (args.which == 1) {
        field = &control->largest_running_error;
      } else if (args.which == 2) {
        field = &control->largest_true_error;
      }
      *field = largest;
      return kNoFailureKey;
    }
    case InnerSolveStage::kZeroMomentum: {
      if (!ComputeIsSolveRunning(control)) {
        return kNoFailureKey;
      }
      if (control->largest_momentum_entry == 0.0) {
        control->is_finished = 1;
        control->iteration_count = 0;
        control->largest_momentum_error = 0.0;
        control->velocity_solve_count += 1;
        return kNoFailureKey;
      }
      control->error_limit = state.tolerance * control->largest_momentum_entry;
      return kNoFailureKey;
    }
    case InnerSolveStage::kScaledError: {
      if (!ComputeIsSolveRunning(control)) {
        return kNoFailureKey;
      }
      if (thread < state.face_place_count) {
        state.scaled_error[thread] =
            ComputeScaledErrorOfFace(face_inertia[thread], state.error[thread], state.diagonal[thread]);
        return kNoFailureKey;
      }
      const std::uint32_t after_faces = thread - state.face_place_count;
      if (after_faces < state.material_face_count) {
        state.material_scaled_error[after_faces] =
            state.material_error[after_faces] / state.material_diagonal[after_faces];
        return kNoFailureKey;
      }
      const std::uint64_t first_value = std::uint64_t{after_faces - state.material_face_count} * 6U;
      ApplyFreeSolidFactor(
          state.solid_factor + (first_value * 6U),
          state.solid_error + first_value,
          state.solid_scaled_error + first_value
      );
      return kNoFailureKey;
    }
    case InnerSolveStage::kDotBlocks: {
      if (ComputeIsSolveRunning(control)) {
        state.partials[thread] = ComputeDotOfBlock(args.first, args.second, thread);
      }
      return kNoFailureKey;
    }
    case InnerSolveStage::kNextProduct: {
      if (!ComputeIsSolveRunning(control)) {
        return kNoFailureKey;
      }
      const double next_error_product = ComputeDotOfUnknownsAt(state, args);
      control->conjugacy_coefficient = next_error_product / control->error_product;
      control->error_product = next_error_product;
      return kNoFailureKey;
    }
    case InnerSolveStage::kDirection: {
      if (!ComputeIsSolveRunning(control)) {
        return kNoFailureKey;
      }
      const ValueAt value = FindValueAt(state, thread);
      const double scaled_error = value.scaled_error[value.index];
      if (control->is_direction_fresh != 0) {
        value.direction[value.index] = scaled_error;
      } else {
        value.direction[value.index] =
            ComputeNextDirectionOfFace(scaled_error, control->conjugacy_coefficient, value.direction[value.index]);
      }
      return kNoFailureKey;
    }
    case InnerSolveStage::kCheckProduct: {
      if (!ComputeIsSolveRunning(control)) {
        return kNoFailureKey;
      }
      control->iteration_count += 1;
      const double error_product = control->error_product;
      if (!math::IsFinite(error_product) || error_product <= 0.0) {
        ApplySolveFailure(control, BuildSolveNumberFailure(ViscosityError::kNotFinite, error_product));
        return kNoFailureKey;
      }
      control->operator_wanted = 1;
      return kNoFailureKey;
    }
    case InnerSolveStage::kSolidPartials: {
      if (!ComputeIsSolveRunning(control) || control->operator_wanted != args.which) {
        return kNoFailureKey;
      }
      const ViscosityPassCall& call = args.which == 1 ? state.direction_call : state.velocity_call;
      ApplySolidPartialAt(call, thread / state.free_solid_count, thread % state.free_solid_count);
      return kNoFailureKey;
    }
    case InnerSolveStage::kPointRates: {
      if (!ComputeIsSolveRunning(control) || control->operator_wanted != args.which) {
        return kNoFailureKey;
      }
      const ViscosityPassCall& call = args.which == 1 ? state.direction_call : state.velocity_call;
      return ApplyPointRateAt(call, thread) ? kNoFailureKey : ComputePointRateFailureKey(thread);
    }
    case InnerSolveStage::kFaceMomentum: {
      if (!ComputeIsSolveRunning(control) || control->operator_wanted != args.which) {
        return kNoFailureKey;
      }
      const ViscosityPassCall& call = args.which == 1 ? state.direction_call : state.velocity_call;
      if (thread < state.face_place_count) {
        return ApplyFaceMomentumAt(call, thread) ? kNoFailureKey : ComputeFaceMomentumFailureKey(thread);
      }
      const std::uint32_t record_thread = thread - state.face_place_count;
      return ApplyRecordMomentumAt(call, record_thread) ? kNoFailureKey
                                                        : ComputeRecordMomentumFailureKey(call, record_thread);
    }
    case InnerSolveStage::kCurvature: {
      if (!ComputeIsSolveRunning(control)) {
        return kNoFailureKey;
      }
      const double curvature = ComputeDotOfUnknownsAt(state, args);
      if (!math::IsFinite(curvature) || curvature <= 0.0) {
        ApplySolveFailure(control, BuildSolveNumberFailure(ViscosityError::kNotFinite, curvature));
        return kNoFailureKey;
      }
      const double step = control->error_product / curvature;
      if (!ComputeIsNormalNumber(step)) {
        ApplySolveFailure(control, BuildSolveNumberFailure(ViscosityError::kNotFinite, step));
        return kNoFailureKey;
      }
      control->step = step;
      control->operator_wanted = 0;
      return kNoFailureKey;
    }
    case InnerSolveStage::kStep: {
      if (!ComputeIsSolveRunning(control)) {
        return kNoFailureKey;
      }
      const ValueAt value = FindValueAt(state, thread);
      if (value.kind == 0 && face_inertia[thread] == 0.0) {
        return kNoFailureKey;
      }
      const double step = control->step;
      const double moved_velocity = value.velocity[value.index] + (step * value.direction[value.index]);
      const double moved_error = value.error[value.index] - (step * value.operator_output[value.index]);
      value.velocity[value.index] = moved_velocity;
      value.error[value.index] = moved_error;
      const std::uint32_t step_pass = kPassSolveStep + value.kind;
      if (!math::IsFinite(moved_velocity)) {
        return ToViscosityFailureKey(step_pass, value.index, 0, 2);
      }
      if (!math::IsFinite(moved_error)) {
        return ToViscosityFailureKey(step_pass, value.index, 1, 2);
      }
      return kNoFailureKey;
    }
    case InnerSolveStage::kAfterStep: {
      if (!ComputeIsSolveRunning(control)) {
        return kNoFailureKey;
      }
      const bool is_last_iteration = control->iteration_count == state.max_iterations;
      const bool is_true_error_wanted = control->largest_running_error <= control->error_limit || is_last_iteration;
      control->is_true_error_wanted = is_true_error_wanted ? 1U : 0U;
      control->is_direction_fresh = is_true_error_wanted ? 1U : 0U;
      control->operator_wanted = is_true_error_wanted ? 2U : 0U;
      return kNoFailureKey;
    }
    case InnerSolveStage::kTrueError: {
      if (!ComputeIsSolveRunning(control) || control->is_true_error_wanted == 0) {
        return kNoFailureKey;
      }
      const ValueAt value = FindValueAt(state, thread);
      if (value.kind == 0 && face_inertia[thread] == 0.0) {
        return kNoFailureKey;
      }
      const double true_error = value.momentum[value.index] - value.operator_output[value.index];
      value.error[value.index] = true_error;
      const std::uint32_t true_error_pass = kPassSolveTrueError + value.kind;
      return math::IsFinite(true_error) ? kNoFailureKey : ToViscosityFailureKey(true_error_pass, value.index, 0, 1);
    }
    case InnerSolveStage::kAccept: {
      if (!ComputeIsSolveRunning(control) || control->is_true_error_wanted == 0) {
        return kNoFailureKey;
      }
      const double largest_true_error = control->largest_true_error;
      if (largest_true_error <= control->error_limit) {
        control->is_finished = 1;
        control->largest_momentum_error = largest_true_error;
        control->velocity_solve_count += 1;
        control->velocity_iteration_count += control->iteration_count;
        return kNoFailureKey;
      }
      if (control->iteration_count == state.max_iterations) {
        ViscosityFailure failure;
        failure.error = ViscosityError::kVelocitySolveDidNotConverge;
        failure.magnitude = largest_true_error;
        failure.limit = control->error_limit;
        ApplySolveFailure(control, failure);
      }
      return kNoFailureKey;
    }
  }
  return kNoFailureKey;
}

}  // namespace fluidity::viscosity
