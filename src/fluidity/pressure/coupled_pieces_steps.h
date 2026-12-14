// The per-item steps of the coupled solve pieces that only the GPU half needs: the checks of the given velocities, the
// pushes of the faces and of the free solids, and the sealed gas blobs' own steps.
//
// Purpose: give each face, free solid, push group and sealed gas blob of the coupled pieces
//   (pressure/coupled_solve_pieces.h) one function, so the GPU half (pressure/solve_pieces_gpu.cu) and a CPU replay of
//   every launch write the same numbers and find the same first failure as the CPU loops of
//   pressure/solve_pieces_cpu.cc.
//
// Idea: on the GPU the buffers a form is given (the material velocities, the free-solid motions, the scale of the
//   faces) live in GPU memory, so the host cannot loop over them to check them and one thread checks each value
//   instead. A free solid's push sums are one partial for each group of its pushes in one cell block, one thread for
//   each group (ApplyPushGroupPartialAt), then one thread for each solid trees them (ApplyPushSumOfSolidAt) and takes
//   dt times each entry (ApplySolidPushAt): no thread adds into another's value and no atomic is used on a float. A
//   sealed gas blob is one thread that sums over its connections by the per-group rule of design step 20. Example: a
//   solid whose pushes lie in two cell blocks has two groups; the sum of an entry is the tree over the two partials,
//   and the push of the solid is dt times that sum, whatever order the threads run in.
//
// Words:
//   given velocity  a material velocity or a free-solid motion that the joint solve gives to a piece
//                   (CoupledVelocities)
//   group           the run of one free solid's pushes in one cell block
// Owns:    kPassGivenMaterialVelocities, kPassGivenMotions, kPassMaterialFaceScales, kPassMaterialVelocities,
//          kPassMaterialPushes, kPassSolidPushes, ToCoupledPieceFailureKey, CheckGivenMaterialVelocityAt,
//          CheckGivenMotionAt, CheckMaterialFaceScaleAt, ApplyPushOfConnectionAt, ApplySealedGasVolumeErrorAt,
//          ApplySealedGasOwnWeightAt, ApplyStartPressureOfBlobAt, ApplyMaterialVelocityOfFaceAt, ApplyMaterialPushAt,
//          ApplySolidPushAt
// Uses:    FLUIDITY_CPU_AND_GPU (base/cpu_and_gpu.h), math::IsFinite (base/scalar_math.h), EquationArrays,
//          ReadSixEntry, ToConnectionItemFailure, ToEquationItemFailure (pressure/pressure_equations_steps.h),
//          OfferedFailure, GivenTerms, PieceValue, ComputePushOfConnection, ComputePushOfBlobConnection,
//          ComputeSealedGasVolumeErrorOfBlob, ComputeSealedGasOwnWeightOfBlob, ComputeMaterialVelocityOfFace,
//          ComputePushOfMaterialFace, ComputeSealedGasEquationFailureKey, ToConnectionOffer
//          (pressure/solve_pieces_steps.h), ToPressureFailureKey (pressure/pressure_status_record.h), PressureFailure
//          (pressure/pressure_error.h)
// Used by: the GPU half of the coupled pieces (pressure/solve_pieces_gpu.cu) and the replay of its launches
//          (tests/pressure/coupled_pieces_steps_in_every_thread_order.test.cc)
// Read:    docs/method-paper/fluidity-method.typ <sec-pressure-solve>

#pragma once

#include <cstddef>
#include <cstdint>

#include "fluidity/base/cpu_and_gpu.h"
#include "fluidity/base/scalar_math.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations_steps.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_status_record.h"
#include "fluidity/pressure/solve_pieces_steps.h"

namespace fluidity::pressure {

// The passes of the items of the coupled pieces, as the failure key names them, one for each kind of item, numbered in
// the order the CPU half checks them and after the passes of the solve pieces (kPassSolveFacePieces to kPassBlobMeans,
// pressure/solve_pieces_steps.h), because both sets are offered to one SolveGpuState and no two items of one call share
// a key. A pass number orders the stages of one form: the given material velocities (face index in the list) before
// the given motions (entry index, 6 s + i), as CheckCoupledVelocities checks them; the scale of each face; the velocity
// of each face after the pressure; the push on each face (face index) before the push on each free solid (6 s + i).
inline constexpr std::uint32_t kPassGivenMaterialVelocities = kPassBlobMeans + 1;
inline constexpr std::uint32_t kPassGivenMotions = kPassBlobMeans + 2;
inline constexpr std::uint32_t kPassMaterialFaceScales = kPassBlobMeans + 3;
inline constexpr std::uint32_t kPassMaterialVelocities = kPassBlobMeans + 4;
inline constexpr std::uint32_t kPassMaterialPushes = kPassBlobMeans + 5;
inline constexpr std::uint32_t kPassSolidPushes = kPassBlobMeans + 6;
static_assert(kPassBlobMeans < kPassGivenMaterialVelocities, "the coupled passes come after the solve passes");
static_assert(kPassGivenMaterialVelocities < kPassGivenMotions, "the passes are in the order the CPU half checks them");
static_assert(kPassGivenMotions < kPassMaterialFaceScales, "the passes are in the CPU order");
static_assert(kPassMaterialFaceScales < kPassMaterialVelocities, "the passes are in the CPU order");
static_assert(kPassMaterialVelocities < kPassMaterialPushes, "the passes are in the CPU order");
static_assert(kPassMaterialPushes < kPassSolidPushes, "the passes are in the CPU order");
static_assert(kPassSolidPushes < kFailureKeyPassLimit, "a pass number must fit the failure key");

// The failure key of item `item` (a face index or an entry index, as the pass says) of pass `pass`.
FLUIDITY_CPU_AND_GPU constexpr std::uint64_t ToCoupledPieceFailureKey(std::uint32_t pass, std::uint64_t item) noexcept {
  return ToPressureFailureKey(pass, item, 0, 1);
}

// Offers the failure of the given velocity `material_velocity[face]` (m/s along +axis) of the blocking-material face
// `face` when it is not finite: kBadInput at the face's piece, the value as magnitude (pass
// kPassGivenMaterialVelocities, the face index). Writes nothing.
FLUIDITY_CPU_AND_GPU inline OfferedFailure CheckGivenMaterialVelocityAt(
    const EquationArrays& arrays,
    const double* material_velocity,
    std::uint32_t face
) noexcept {
  const double velocity = material_velocity[face];
  if (math::IsFinite(velocity)) {
    return {};
  }
  return {
      .failure_key = ToCoupledPieceFailureKey(kPassGivenMaterialVelocities, face),
      .failure = ToConnectionItemFailure(
          PressureError::kBadInput,
          velocity,
          arrays.material_faces[face].face_piece_index.value
      ),
  };
}

// Offers the failure of the given free-solid motion `free_solid_motion[entry]` (V in m/s then Omega in rad/s, 6 for
// each solid) when it is not finite: kBadInput, the value as magnitude, at no place (pass kPassGivenMotions, the entry
// index). Writes nothing.
FLUIDITY_CPU_AND_GPU inline OfferedFailure
CheckGivenMotionAt(const double* free_solid_motion, std::uint32_t entry) noexcept {
  const double motion = free_solid_motion[entry];
  if (math::IsFinite(motion)) {
    return {};
  }
  return {
      .failure_key = ToCoupledPieceFailureKey(kPassGivenMotions, entry),
      .failure = {.error = PressureError::kBadInput, .magnitude = motion},
  };
}

// Offers the failure of the scale `material_face_scale[face]` (no unit) of the blocking-material face `face` when it is
// not finite or is negative: kBadInput at the face's piece, the value as magnitude (pass kPassMaterialFaceScales, the
// face index). Writes nothing.
FLUIDITY_CPU_AND_GPU inline OfferedFailure
CheckMaterialFaceScaleAt(const EquationArrays& arrays, const double* material_face_scale, std::uint32_t face) noexcept {
  const double scale = material_face_scale[face];
  if (math::IsFinite(scale) && scale >= 0.0) {
    return {};
  }
  return {
      .failure_key = ToCoupledPieceFailureKey(kPassMaterialFaceScales, face),
      .failure =
          ToConnectionItemFailure(PressureError::kBadInput, scale, arrays.material_faces[face].face_piece_index.value),
  };
}

// Writes the push (N s) of the connection `connection_index` to push[its face place]: the push of
// ComputePushOfConnection, or, for a connection to a sealed gas blob, that of ComputePushOfBlobConnection with the far
// end at the blob's pressure `gas_pressures[blob]` (Pa above the atmosphere, by blob; read only when the equations hold
// a sealed gas blob). Offers the failure of the connection (pass kPassSolveFacePieces, the face place). clang-tidy: the
// pressure and the blob pressures are two arrays of the call, named for what they hold.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
FLUIDITY_CPU_AND_GPU inline OfferedFailure ApplyPushOfConnectionAt(
    const EquationArrays& arrays,
    const double* pressure,
    const double* gas_pressures,
    GivenTerms given_terms,
    double step_duration,
    std::uint32_t connection_index,
    double* push
) noexcept {
  const CellConnection& connection = arrays.connections[connection_index];
  const std::uint32_t face_place = connection.face_piece_index.value;
  const std::uint32_t gas_blob = arrays.sealed_gas_blob_count > 0 ? arrays.blob_of_connection[face_place] : kNoBlob;
  const PieceValue value = gas_blob == kNoBlob
      ? ComputePushOfConnection(arrays, pressure, connection, step_duration, given_terms)
      : ComputePushOfBlobConnection(arrays, pressure, connection, gas_pressures[gas_blob], step_duration, given_terms);
  if (value.error != PressureError::kNone) {
    return ToConnectionOffer(value, connection);
  }
  push[face_place] = value.value;
  return {};
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// Writes the volume error (m3/s) of the equation of the sealed gas blob `blob` to volume_errors[blob]
// (ComputeSealedGasVolumeErrorOfBlob) from its pressure `gas_pressures[blob]` (Pa above the atmosphere) and `velocity`
// (m/s along +axis, by face place). Offers the failure at the blob's first cell (pass kPassSealedGasEquations, the blob
// index): kBadInput for a pressure that is not finite, else the failure of the volume error.
// clang-tidy: the pressures, the velocity and the volume errors are three arrays of the call, named for what they hold.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
FLUIDITY_CPU_AND_GPU inline OfferedFailure ApplySealedGasVolumeErrorAt(
    const EquationArrays& arrays,
    double step_duration,
    GivenTerms given_terms,
    const double* gas_pressures,
    const double* velocity,
    std::uint32_t blob,
    double* volume_errors
) noexcept {
  const std::uint32_t first_cell_place = arrays.sealed_gas_blobs[blob].first_cell_index.value;
  const std::uint64_t failure_key = ComputeSealedGasEquationFailureKey(blob);
  if (!math::IsFinite(gas_pressures[blob])) {
    return {
        .failure_key = failure_key,
        .failure = ToEquationItemFailure(PressureError::kBadInput, gas_pressures[blob], first_cell_place),
    };
  }
  const PieceValue error =
      ComputeSealedGasVolumeErrorOfBlob(arrays, blob, step_duration, gas_pressures[blob], velocity, given_terms);
  if (error.error != PressureError::kNone) {
    return {
        .failure_key = failure_key,
        .failure = ToEquationItemFailure(error.error, error.magnitude, first_cell_place),
    };
  }
  volume_errors[blob] = error.value;
  return {};
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// Writes the own weight (m3/(Pa s)) of the sealed gas blob `blob` to own_weights[blob] (ComputeSealedGasOwnWeightOfBlob
// with `connection_scale`, by face place, null for 1). Offers the failure at the blob's first cell (pass
// kPassSealedGasEquations, the blob index).
FLUIDITY_CPU_AND_GPU inline OfferedFailure ApplySealedGasOwnWeightAt(
    const EquationArrays& arrays,
    double step_duration,
    const double* connection_scale,
    std::uint32_t blob,
    double* own_weights
) noexcept {
  const PieceValue weight = ComputeSealedGasOwnWeightOfBlob(arrays, blob, step_duration, connection_scale);
  if (weight.error != PressureError::kNone) {
    return {
        .failure_key = ComputeSealedGasEquationFailureKey(blob),
        .failure =
            ToEquationItemFailure(weight.error, weight.magnitude, arrays.sealed_gas_blobs[blob].first_cell_index.value),
    };
  }
  own_weights[blob] = weight.value;
  return {};
}

// Writes the carried pressure c_j of the sealed gas blob `blob` (Pa above the atmosphere, pressure_above_atmosphere) to
// gas_pressures[blob].
FLUIDITY_CPU_AND_GPU inline void
ApplyStartPressureOfBlobAt(const EquationArrays& arrays, std::uint32_t blob, double* gas_pressures) noexcept {
  gas_pressures[blob] = arrays.sealed_gas_blobs[blob].pressure_above_atmosphere;
}

// Writes the velocity after the pressure `pressure` (Pa, by cell place) of the blocking-material face `face` (m/s along
// +axis) to velocities[face] (ComputeMaterialVelocityOfFace). Offers the failure of a velocity that is not finite
// (kNotFinite at the face's piece, pass kPassMaterialVelocities, the face index); the entry is then not written.
FLUIDITY_CPU_AND_GPU inline OfferedFailure ApplyMaterialVelocityOfFaceAt(
    const EquationArrays& arrays,
    const double* pressure,
    std::uint32_t face,
    double* velocities
) noexcept {
  const double velocity = ComputeMaterialVelocityOfFace(arrays, face, pressure);
  if (!math::IsFinite(velocity)) {
    return {
        .failure_key = ToCoupledPieceFailureKey(kPassMaterialVelocities, face),
        .failure = ToConnectionItemFailure(
            PressureError::kNotFinite,
            velocity,
            arrays.material_faces[face].face_piece_index.value
        ),
    };
  }
  velocities[face] = velocity;
  return {};
}

// Writes the push that `pressure` (Pa, by cell place) gives the blocking-material face `face` (N s along +axis) to
// pushes[face] (ComputePushOfMaterialFace). Offers the failure of a push that is not finite (kNotFinite at the face's
// piece, pass kPassMaterialPushes, the face index); the entry is then not written.
FLUIDITY_CPU_AND_GPU inline OfferedFailure ApplyMaterialPushAt(
    const EquationArrays& arrays,
    const double* pressure,
    double step_duration,
    std::uint32_t face,
    double* pushes
) noexcept {
  const double push = ComputePushOfMaterialFace(arrays, face, pressure, step_duration);
  if (!math::IsFinite(push)) {
    return {
        .failure_key = ToCoupledPieceFailureKey(kPassMaterialPushes, face),
        .failure = ToConnectionItemFailure(
            PressureError::kNotFinite,
            push,
            arrays.material_faces[face].face_piece_index.value
        ),
    };
  }
  pushes[face] = push;
  return {};
}

// Writes the push that the pressure gives the free solid `solid` (N s then N m s) to solid_pushes[6 solid, 6 solid +
// 6): step_duration times each entry of arrays.free_solid_push_sums[solid], which ApplyPushSumOfSolidAt wrote from the
// group partials (the force x, y, z, then the torque x, y, z). Offers the failure of the first entry that is not finite
// (kNotFinite, the value as magnitude, at no place; pass kPassSolidPushes, the item 6 solid + entry); the entries
// before it are written.
// clang-tidy: the step duration and the solid's index are two numbers named for what they hold.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
FLUIDITY_CPU_AND_GPU inline OfferedFailure ApplySolidPushAt(
    const EquationArrays& arrays,
    double step_duration,
    std::uint32_t solid,
    double* solid_pushes
) noexcept {
  const FreeSolidPushSum& sum = arrays.free_solid_push_sums[solid];
  for (int entry = 0; entry < 6; ++entry) {
    const double solid_push = step_duration * ReadSixEntry(sum.force, sum.torque, entry);
    const std::uint64_t item = (std::uint64_t{6} * solid) + static_cast<std::uint64_t>(entry);
    if (!math::IsFinite(solid_push)) {
      return {
          .failure_key = ToCoupledPieceFailureKey(kPassSolidPushes, item),
          .failure = {.error = PressureError::kNotFinite, .magnitude = solid_push},
      };
    }
    solid_pushes[item] = solid_push;
  }
  return {};
}
// NOLINTEND(bugprone-easily-swappable-parameters)

}  // namespace fluidity::pressure
