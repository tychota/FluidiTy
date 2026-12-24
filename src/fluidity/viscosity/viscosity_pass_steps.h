// The per-item steps of the two viscosity passes and of the power lost: one rate point, one face and one cell block,
// shared by the CPU and the GPU.
//
// Purpose: give the CPU loops and the GPU functions the same code for one item, so both add the same numbers in
//   the same order and write the same bits.
//
// Idea: the viscous operator is two passes. The point pass gives each rate point its scaled rate, the sum over its
//   stored coefficients, in the order of the coefficient array, of coefficient x face velocity: this is
//   sqrt(step duration x point weight) times the plain rate, without the part that known velocities fix. The face
//   pass gives each face its momentum: the face's inertia times its velocity, then, in the order of the list by face
//   (ascending rate point index), the stored coefficient of each point that reads the face times that point's scaled
//   rate. A face with inertia 0 is a given face and its momentum is 0. The power lost to viscosity is the sum over
//   the rate points of weight x rate^2, where the rate adds the known part. Written with the stored numbers it is
//   (scaled rate + sqrt(step duration x weight) x rate_from_solids)^2 / step duration, which needs no division by a
//   scale that can be 0. One cell block adds the powers of its points in the order of the points, one running sum, to
//   one partial; math::TreeSum over the partials in block order gives the total.
//   The near material faces and the free solids are two more kinds of unknown. A near material face gets its face
//   mass times its velocity, then the terms of its uses, as any face does. A free solid gets, for each matrix row of
//   its momentum, its 6 x 6 mass block times its motion (one running sum over the columns), plus the terms of the
//   rate points that store it: for each cell block the sum, over its members in ascending point order, of the stored
//   coefficient of that matrix row times the point's scaled rate (one running sum from +0.0), then math::TreeSum over
//   the blocks in block order, so a GPU thread for each block adds the same numbers as the CPU. Example: a point with
//   one stored coefficient 2 on a face of velocity 3 has scaled rate 6; with step duration 0.5 and weight 8 its scale
//   is 2, and with rate_from_solids 1 its power is (6 + 2)^2 / 0.5 = 128 = 8 x (3 + 1)^2. Precision: the products and
//   sums are rounded one by one (no fused multiply-add), so the order is part of the result.
//
// Words:
//   scaled rate   the sum of stored coefficient x face velocity of one rate point: sqrt(step duration x weight) times
//                 the plain rate, without rate_from_solids
//   given face    a face whose inertia is 0: it is not solved, and its momentum is 0
// Owns:    kPassPointRates, kPassFaceMomentum, kPassMaterialFaceMomentum, kPassFreeSolidMomentum,
//          kPassPowerBlocks, ComputeFreeSolidBlockPartial, ComputeFreeSolidMomentum, ApplySolidPartialAt,
//          ComputeFreeSolidMomentumFromPartials, ApplyMaterialFaceMomentumAt, ApplyFreeSolidValueAt,
//          ApplyRecordMomentumAt, ComputeRecordMomentumFailureKey,
//          ComputeMaterialFaceMomentumFailureKey, ComputeFreeSolidMomentumFailureKey,
//          ComputeScaledPointRate, ComputeMomentumOfFace,
//          ComputePowerOfPoint, ComputePowerOfBlock, FindBlockOfPoint, ViscosityPassCall, ApplyPointRateAt,
//          ApplyFaceMomentumAt, ApplyPowerPartialAt, ComputePointRateFailureKey, ComputeFaceMomentumFailureKey,
//          BuildPointNotFiniteFailure, BuildFaceNotFiniteFailure, FindPassFailureOfKey, PointSolidInputs,
//          FindPointSolidInputs
// Uses:    FLUIDITY_CPU_AND_GPU (base/cpu_and_gpu.h), math::Sqrt and math::IsFinite (base/scalar_math.h),
//          math::TreeSumOf (base/tree_sum.h),
//          ToCellCoord, ToCellPlaceIndex (grid/grid_ids.h), DeformationRatePoint, FaceCoefficient, RatePointUse
//          (viscosity/deformation_rate.h), ViscosityFailure (viscosity/viscosity_error.h), ToViscosityFailureKey
//          (viscosity/viscosity_status_record.h), FindFacePlaceOfMaterialFace, FindMassOfMaterialFace
//          (viscosity/viscous_solid_types.h)
// Used by: the viscosity passes (viscosity/viscosity_passes_cpu.cc), their GPU half
//          (viscosity/viscosity_passes_gpu.cu) and the tests of the steps
// Read:    docs/method-paper/fluidity-method.typ <sec-viscosity-solve>

#pragma once

#include <cstdint>

#include "fluidity/base/cpu_and_gpu.h"
#include "fluidity/base/scalar_math.h"
#include "fluidity/base/tree_sum.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/viscosity/deformation_rate.h"
#include "fluidity/viscosity/viscosity_error.h"
#include "fluidity/viscosity/viscosity_status_record.h"
#include "fluidity/viscosity/viscous_solid_types.h"

namespace fluidity::viscosity {

// The pass numbers of the failure order: a failure of the point pass comes before one of the face pass, then one of
// the material face pass, one of the free solid pass and, in its own call, one of the power lost. A failure key is
// (pass, item): the item of a material face is its index, the item of a free solid is its index and its matrix row.
inline constexpr std::uint32_t kPassPointRates = 1;
inline constexpr std::uint32_t kPassFaceMomentum = 2;
inline constexpr std::uint32_t kPassMaterialFaceMomentum = 3;
inline constexpr std::uint32_t kPassFreeSolidMomentum = 4;
inline constexpr std::uint32_t kPassPowerBlocks = 5;

// What a rate point reads besides the velocity of the liquid faces: the velocities of the material faces its entries
// of kFirstMaterialUnknown and above name, and the motion of the free solid it stores. The default value means none.
struct PointSolidInputs {
  const double* material_face_velocity = nullptr;  // m/s along +axis, one per material face.
  const double* solid_coefficients = nullptr;  // The point's six stored coefficients R; null: no free solid term.
  const double* free_solid_motion = nullptr;  // V (m/s) then Omega (rad/s) of the point's free solid.
};

// Computes the scaled rate of one rate point: the sum over its stored coefficients, in the order of the coefficient
// array, of coefficient x face velocity (a material face's velocity for an entry of kFirstMaterialUnknown and above),
// then the free solid term, the six stored coefficients R times the free solid's motion, one running sum from +0.0.
//
// Units: m kg^(1/2) / s, the stored coefficients being in 1/m times sqrt(step duration x weight) and the velocities
//   in m/s.
// Requires: `coefficients` holds the point's entries from point.first_coefficient on, and `face_velocity` holds every
//   face place the entries name; `solids.material_face_velocity` holds the material face of every unknown an entry
//   names; `solids.solid_coefficients` and `solids.free_solid_motion` are both null or both set. Nothing is written.
FLUIDITY_CPU_AND_GPU inline double ComputeScaledPointRate(
    const DeformationRatePoint& point,
    const FaceCoefficient* coefficients,
    const double* face_velocity,
    const PointSolidInputs& solids = {}
) {
  double scaled_rate = 0.0;
  for (std::int32_t entry = 0; entry < point.coefficient_count; ++entry) {
    const FaceCoefficient& stored = coefficients[point.first_coefficient + entry];
    const std::uint32_t named = stored.face_piece_index.value;
    const double velocity = named >= kFirstMaterialUnknown
        ? solids.material_face_velocity[named - kFirstMaterialUnknown]
        : face_velocity[named];
    scaled_rate += stored.coefficient * velocity;
  }
  if (solids.free_solid_motion != nullptr) {
    for (int value = 0; value < 6; ++value) {
      scaled_rate += solids.solid_coefficients[value] * solids.free_solid_motion[value];
    }
  }
  return scaled_rate;
}

// Computes the momentum of one face: 0 for a given face (inertia 0), else the face inertia times the face velocity,
// then the stored coefficient times the scaled rate of each use, in the order of `uses`, in one running sum.
//
// Units: kg m/s for a velocity in m/s and an inertia in kg; the stored coefficients and the scaled rates are as in
//   ComputeScaledPointRate.
// Requires: `uses` holds `use_count` entries, each naming a point of `scaled_point_rate`. Nothing is written.
FLUIDITY_CPU_AND_GPU inline double ComputeMomentumOfFace(
    double face_inertia,
    double face_velocity,
    const RatePointUse* uses,
    std::uint32_t use_count,
    const double* scaled_point_rate
) {
  if (face_inertia == 0.0) {
    return 0.0;
  }
  double momentum = face_inertia * face_velocity;
  for (std::uint32_t use = 0; use < use_count; ++use) {
    momentum += uses[use].coefficient * scaled_point_rate[uses[use].point_index];
  }
  return momentum;
}

// Computes the power one rate point loses: weight x (rate + rate_from_solids)^2, from its scaled rate.
//
// Method: with scale = sqrt(step_duration x weight), the power is (scaled_rate + scale x rate_from_solids)^2 / step
//   duration. A point of weight 0 has scale 0 and stored coefficients 0, so its power is 0.
// Units: W (kg m2 / s3).
// Requires: step_duration above 0.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: the scaled rate and the step duration are different quantities that the call sites name.
FLUIDITY_CPU_AND_GPU inline double
ComputePowerOfPoint(const DeformationRatePoint& point, double scaled_rate, double step_duration) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  const double scale = math::Sqrt(step_duration * point.point_weight);
  const double scaled_total_rate = scaled_rate + (scale * point.rate_from_solids);
  return (scaled_total_rate * scaled_total_rate) / step_duration;
}

// Computes the partial of the power lost of one cell block: the powers of its points, in the order of the points,
// one running sum from +0.0. The block's points are [first_point_of_block[block], first_point_of_block[block + 1]).
//
// Units: W.
// Requires: first_point_of_block holds block + 2 entries, non-decreasing; the points, coefficients and face_velocity
//   as in ComputeScaledPointRate; step_duration above 0. Nothing is written.
FLUIDITY_CPU_AND_GPU inline double ComputePowerOfBlock(
    const std::uint32_t* first_point_of_block,
    std::uint32_t block,
    const DeformationRatePoint* points,
    const FaceCoefficient* coefficients,
    const double* face_velocity,
    double step_duration
) {
  double block_partial = 0.0;
  for (std::uint32_t point = first_point_of_block[block]; point < first_point_of_block[block + 1]; ++point) {
    const double scaled_rate = ComputeScaledPointRate(points[point], coefficients, face_velocity);
    block_partial += ComputePowerOfPoint(points[point], scaled_rate, step_duration);
  }
  return block_partial;
}

// Finds the block that holds rate point `point_index`: the last block whose first point is at or below it.
//
// Example: first_point_of_block {0, 0, 3, 3, 5} (4 blocks): point 0 is in block 1, point 3 in block 3, point 4 in
//   block 3.
// Requires: block_count above 0; first_point_of_block holds block_count + 1 entries, non-decreasing, and point_index
//   is below the last entry.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: the block count and the point index are different quantities that the call sites name.
FLUIDITY_CPU_AND_GPU inline std::uint32_t
FindBlockOfPoint(const std::uint32_t* first_point_of_block, std::uint32_t block_count, std::uint32_t point_index) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  std::uint32_t low = 0;
  std::uint32_t high = block_count;  // The answer is in [low, high).
  while (high - low > 1) {
    const std::uint32_t middle = low + ((high - low) / 2);
    if (first_point_of_block[middle] <= point_index) {
      low = middle;
    } else {
      high = middle;
    }
  }
  return low;
}

// What the two passes and the power lost read and write, as plain pointers on one processor: the CPU loops and the GPU
// functions of one call share it, so both run the same items on the same arrays. The pointers are the buffers' arrays
// and the caller's velocity and momentum; the call owns none of them.
struct ViscosityPassCall {
  const DeformationRatePoint* points = nullptr;  // point_count entries.
  const FaceCoefficient* coefficients = nullptr;  // The stored coefficients the points name.
  const RatePointUse* point_uses = nullptr;  // The list by face.
  const std::uint32_t* first_use_of_face = nullptr;  // face_place_count + 1 entries.
  const std::uint32_t* first_point_of_block = nullptr;  // block_count + 1 entries.
  const double* face_inertia = nullptr;  // kg, face_place_count entries.
  const double* velocity = nullptr;  // m/s along +axis, face_place_count entries.
  // The near faces and free solids; all null / 0 when the rate points hold none.
  const double* material_face_velocity = nullptr;  // m/s along +axis, one per material face.
  const double* free_solid_motion = nullptr;  // V then Omega, 6 per free solid.
  const std::int32_t* solid_index_of_point = nullptr;  // point_count entries: the stored solid, or -1.
  const double* solid_point_coefficients = nullptr;  // kSolidPointValues (6) per point: R, scaled.
  const double* free_solid_blocks = nullptr;  // 36 per free solid: its 6 x 6 mass block by matrix row.
  const std::int32_t* free_solid_entries = nullptr;  // One per free solid: its solid_entry.
  std::uint32_t free_solid_count = 0;
  // The words of each near face: the face place in the low 32 bits of the first, the bits of the face mass in the
  // second. Null when the rate points hold no near face.
  const MaterialFaceWords* material_face_words = nullptr;
  std::uint32_t material_face_count = 0;
  double* point_rate = nullptr;  // Written by ApplyPointRateAt: point_count entries.
  double* momentum = nullptr;  // Written by ApplyFaceMomentumAt: face_place_count entries.
  double* material_face_momentum = nullptr;  // Written by ApplyMaterialFaceMomentumAt: material_face_count entries.
  double* free_solid_momentum = nullptr;  // Written by ApplyFreeSolidValueAt: 6 per free solid.
  // The partials of the free solids' matrix rows over the cell blocks, written by ApplySolidPartialAt: the six numbers
  // of free solid s in block b are at ((b x solid_stride) + s) x 6. Null when the call has no free solid.
  double* solid_partials = nullptr;
  std::uint32_t solid_stride = 0;  // Solids that one block's partials have room for: the buffers' max_solids.
  // Solids the caller's push array holds, for the push only: a rate point that stores a solid at or above it fails the
  // push (kBadInput), checked before any sum.
  std::int32_t push_solid_count = 0;
  double* block_power = nullptr;  // Written by ApplyPowerPartialAt: block_count entries.
  double step_duration = 0.0;  // s, above 0.
  std::uint32_t point_count = 0;
  std::uint32_t face_place_count = 0;
  std::uint32_t block_count = 0;
};

// What rate point `point_index` reads beside the liquid faces: the call's material face velocities, and, when the
// point stores a free solid (its stored solid index is the solid_entry of one of the call's free solids), its R and
// that solid's motion. A fixed or driven solid's R is stored for the force report only and is not read here.
FLUIDITY_CPU_AND_GPU inline PointSolidInputs
FindPointSolidInputs(const ViscosityPassCall& call, std::uint32_t point_index) {
  PointSolidInputs solids;
  solids.material_face_velocity = call.material_face_velocity;
  if (call.free_solid_motion == nullptr || call.solid_index_of_point[point_index] < 0) {
    return solids;
  }
  const std::int32_t stored_solid = call.solid_index_of_point[point_index];
  for (std::uint32_t free_solid = 0; free_solid < call.free_solid_count; ++free_solid) {
    if (call.free_solid_entries[free_solid] == stored_solid) {
      solids.solid_coefficients = call.solid_point_coefficients + (std::uint64_t{point_index} * 6U);
      solids.free_solid_motion = call.free_solid_motion + (std::uint64_t{free_solid} * 6U);
      return solids;
    }
  }
  return solids;
}

// Writes the scaled rate of rate point `point_index` to call.point_rate, and says whether it is finite.
FLUIDITY_CPU_AND_GPU inline bool ApplyPointRateAt(const ViscosityPassCall& call, std::uint32_t point_index) {
  const double scaled_rate = ComputeScaledPointRate(
      call.points[point_index],
      call.coefficients,
      call.velocity,
      FindPointSolidInputs(call, point_index)
  );
  call.point_rate[point_index] = scaled_rate;
  return math::IsFinite(scaled_rate);
}

// Writes the momentum of face place `face_place` to call.momentum, from the point rates the point pass wrote, and says
// whether it is finite.
FLUIDITY_CPU_AND_GPU inline bool ApplyFaceMomentumAt(const ViscosityPassCall& call, std::uint32_t face_place) {
  const std::uint32_t first_use = call.first_use_of_face[face_place];
  const std::uint32_t use_count = call.first_use_of_face[face_place + 1] - first_use;
  const double face_momentum = ComputeMomentumOfFace(
      call.face_inertia[face_place],
      call.velocity[face_place],
      call.point_uses + first_use,
      use_count,
      call.point_rate
  );
  call.momentum[face_place] = face_momentum;
  return math::IsFinite(face_momentum);
}

// Computes the part of matrix row `matrix_row` of free solid `free_solid`'s momentum that the rate points of cell block
// `block` give: the sum, over the points of the block that store the solid, in ascending point order, of the stored
// coefficient of that matrix row times the point's scaled rate, one running sum from +0.0. A block with no such point
// gives +0.0.
//
// Units: N s for matrix rows 0 to 2 and N m s for matrix rows 3 to 5, as the momentum of a free solid.
// Requires: call.free_solid_entries, solid_index_of_point, solid_point_coefficients, point_rate and
//   first_point_of_block are set, point_rate holds what the point pass wrote; `matrix_row` is below 6. Nothing is
//   written.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: the free solid and the block are different indexes that the call sites name.
FLUIDITY_CPU_AND_GPU inline double ComputeFreeSolidBlockPartial(
    const ViscosityPassCall& call,
    std::uint32_t free_solid,
    std::uint32_t block,
    int matrix_row
) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  const std::int32_t solid_entry = call.free_solid_entries[free_solid];
  double block_partial = 0.0;
  for (std::uint32_t point = call.first_point_of_block[block]; point < call.first_point_of_block[block + 1]; ++point) {
    if (call.solid_index_of_point[point] == solid_entry) {
      block_partial += call.solid_point_coefficients[(std::uint64_t{point} * 6U) + static_cast<unsigned>(matrix_row)]
          * call.point_rate[point];
    }
  }
  return block_partial;
}

// Computes matrix row `matrix_row` of the momentum of free solid `free_solid`: its 6 x 6 mass block's matrix row times
// its motion (one running sum over the columns from +0.0), plus math::TreeSum over the cell blocks, in block order, of
// ComputeFreeSolidBlockPartial.
//
// Example: a solid at rest with one point in each of four blocks that stores it, coefficient 1 on the matrix row, point
// rates
//   1e16, 1, -1e16 and 1: the partials are those four numbers and the tree gives 0.0, where a running sum in point
//   order gives 1.0.
// Requires: as ComputeFreeSolidBlockPartial, and call.free_solid_blocks and call.free_solid_motion set; `free_solid`
//   is below call.free_solid_count. Nothing is written.
FLUIDITY_CPU_AND_GPU inline double
ComputeFreeSolidMomentum(const ViscosityPassCall& call, std::uint32_t free_solid, int matrix_row) {
  const std::uint64_t mass_row_start =
      (std::uint64_t{free_solid} * 36U) + (std::uint64_t{6} * static_cast<std::uint64_t>(matrix_row));
  const double* mass_row = call.free_solid_blocks + mass_row_start;
  const double* motion = call.free_solid_motion + (std::uint64_t{free_solid} * 6U);
  double mass_part = 0.0;
  for (int column = 0; column < 6; ++column) {
    mass_part += mass_row[column] * motion[column];
  }
  const double point_part = math::TreeSumOf(call.block_count, [&call, free_solid, matrix_row](std::size_t block) {
    return ComputeFreeSolidBlockPartial(call, free_solid, static_cast<std::uint32_t>(block), matrix_row);
  });
  return mass_part + point_part;
}

// Writes the six partials of free solid `free_solid` in cell block `block` to call.solid_partials, one for each matrix
// row: ComputeFreeSolidBlockPartial. One thread for each (block, solid) pair writes them on the GPU, so the sum over
// the blocks that follows is the CPU's tree over the same numbers.
//
// Requires: as ComputeFreeSolidBlockPartial, and call.solid_partials set with room for `block` and `free_solid`.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: the block and the free solid are different indexes that the call sites name.
FLUIDITY_CPU_AND_GPU inline void
ApplySolidPartialAt(const ViscosityPassCall& call, std::uint32_t block, std::uint32_t free_solid) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  double* partials = call.solid_partials + (((std::uint64_t{block} * call.solid_stride) + free_solid) * 6U);
  for (int matrix_row = 0; matrix_row < 6; ++matrix_row) {
    partials[matrix_row] = ComputeFreeSolidBlockPartial(call, free_solid, block, matrix_row);
  }
}

// Computes matrix row `matrix_row` of the momentum of free solid `free_solid` from the partials that
// ApplySolidPartialAt wrote: the same number as ComputeFreeSolidMomentum, since the tree adds the same partials in
// block order.
//
// Requires: call.solid_partials holds the partials of every block for the solid; the rest as ComputeFreeSolidMomentum.
FLUIDITY_CPU_AND_GPU inline double
ComputeFreeSolidMomentumFromPartials(const ViscosityPassCall& call, std::uint32_t free_solid, int matrix_row) {
  const std::uint64_t mass_row_start =
      (std::uint64_t{free_solid} * 36U) + (std::uint64_t{6} * static_cast<std::uint64_t>(matrix_row));
  const double* mass_row = call.free_solid_blocks + mass_row_start;
  const double* motion = call.free_solid_motion + (std::uint64_t{free_solid} * 6U);
  double mass_part = 0.0;
  for (int column = 0; column < 6; ++column) {
    mass_part += mass_row[column] * motion[column];
  }
  const double point_part = math::TreeSumOf(call.block_count, [&call, free_solid, matrix_row](std::size_t block) {
    return call.solid_partials
        [(((std::uint64_t{block} * call.solid_stride) + free_solid) * 6U) + static_cast<std::uint64_t>(matrix_row)];
  });
  return mass_part + point_part;
}

// Writes the momentum of near material face `face` to call.material_face_momentum, from the point rates the point pass
// wrote: ComputeMomentumOfFace with the face's mass over the uses of its unknown (kFirstMaterialUnknown + face, held
// after the face places in the list by face), in rate point order, one running sum. Says whether it is finite.
FLUIDITY_CPU_AND_GPU inline bool ApplyMaterialFaceMomentumAt(const ViscosityPassCall& call, std::uint32_t face) {
  const double face_mass = FindMassOfMaterialFace(call.material_face_words[face].second_word);
  const std::uint32_t unknown = call.face_place_count + face;
  const std::uint32_t first_use = call.first_use_of_face[unknown];
  const std::uint32_t use_count = call.first_use_of_face[unknown + 1] - first_use;
  const double face_momentum = ComputeMomentumOfFace(
      face_mass,
      call.material_face_velocity[face],
      call.point_uses + first_use,
      use_count,
      call.point_rate
  );
  call.material_face_momentum[face] = face_momentum;
  return math::IsFinite(face_momentum);
}

// Writes matrix row `matrix_row` of the momentum of free solid `free_solid` to call.free_solid_momentum, from the
// partials of ApplySolidPartialAt, and says whether it is finite. The value is at free_solid x 6 + matrix_row.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: the free solid and the matrix row are different indexes that the call sites name.
FLUIDITY_CPU_AND_GPU inline bool
ApplyFreeSolidValueAt(const ViscosityPassCall& call, std::uint32_t free_solid, int matrix_row) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  const double value = ComputeFreeSolidMomentumFromPartials(call, free_solid, matrix_row);
  call.free_solid_momentum[(std::uint64_t{free_solid} * 6U) + static_cast<std::uint64_t>(matrix_row)] = value;
  return math::IsFinite(value);
}

// Runs thread `thread` of the record momentum launch: the threads [0, material_face_count) are the near faces, and the
// threads from there on are the six values of each free solid, solid after solid. Says whether the value is finite.
FLUIDITY_CPU_AND_GPU inline bool ApplyRecordMomentumAt(const ViscosityPassCall& call, std::uint32_t thread) {
  if (thread < call.material_face_count) {
    return ApplyMaterialFaceMomentumAt(call, thread);
  }
  const std::uint32_t value_number = thread - call.material_face_count;
  return ApplyFreeSolidValueAt(call, value_number / 6U, static_cast<int>(value_number % 6U));
}

// Writes the power partial of cell block `block` to call.block_power: ComputePowerOfBlock over the block's points.
FLUIDITY_CPU_AND_GPU inline void ApplyPowerPartialAt(const ViscosityPassCall& call, std::uint32_t block) {
  // The same sum as ComputePowerOfBlock, with the material face and free solid terms of each point.
  double block_partial = 0.0;
  for (std::uint32_t point = call.first_point_of_block[block]; point < call.first_point_of_block[block + 1]; ++point) {
    const double scaled_rate =
        ComputeScaledPointRate(call.points[point], call.coefficients, call.velocity, FindPointSolidInputs(call, point));
    block_partial += ComputePowerOfPoint(call.points[point], scaled_rate, call.step_duration);
  }
  call.block_power[block] = block_partial;
}

// The failure key of the scaled rate of rate point `point_index`: the pass kPassPointRates and the point's index.
FLUIDITY_CPU_AND_GPU inline std::uint64_t ComputePointRateFailureKey(std::uint32_t point_index) {
  return ToViscosityFailureKey(kPassPointRates, point_index, 0, 1);
}

// The failure key of the momentum of face place `face_place`: the pass kPassFaceMomentum and the face place.
FLUIDITY_CPU_AND_GPU inline std::uint64_t ComputeFaceMomentumFailureKey(std::uint32_t face_place) {
  return ToViscosityFailureKey(kPassFaceMomentum, face_place, 0, 1);
}

// The failure key of the momentum of material face `material_face`: the pass kPassMaterialFaceMomentum and its index.
FLUIDITY_CPU_AND_GPU inline std::uint64_t ComputeMaterialFaceMomentumFailureKey(std::uint32_t material_face) {
  return ToViscosityFailureKey(kPassMaterialFaceMomentum, material_face, 0, 1);
}

// The failure key of matrix row `matrix_row` (below 6) of the momentum of free solid `free_solid`: the pass
// kPassFreeSolidMomentum, the free solid and the matrix row, so the smallest key is the first free solid, then its
// first matrix row. NOLINTBEGIN(bugprone-easily-swappable-parameters) clang-tidy: the free solid and the matrix row are
// different indexes that the call sites name.
FLUIDITY_CPU_AND_GPU inline std::uint64_t
ComputeFreeSolidMomentumFailureKey(std::uint32_t free_solid, std::uint32_t matrix_row) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  return ToViscosityFailureKey(kPassFreeSolidMomentum, free_solid, matrix_row, 6);
}

// The failure key of record thread `thread` of ApplyRecordMomentumAt: the near face's index in its pass, or the free
// solid and the matrix row in theirs.
FLUIDITY_CPU_AND_GPU inline std::uint64_t
ComputeRecordMomentumFailureKey(const ViscosityPassCall& call, std::uint32_t thread) {
  if (thread < call.material_face_count) {
    return ComputeMaterialFaceMomentumFailureKey(thread);
  }
  const std::uint32_t value_number = thread - call.material_face_count;
  return ComputeFreeSolidMomentumFailureKey(value_number / 6U, value_number % 6U);
}

// The failure of rate point `point_index` whose scaled rate `rate` is not finite: kNotFinite at the point's cell place,
// found from the block that holds the point and the cell's coordinate, magnitude the rate.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: the point index and the rate are different quantities that the call sites name.
FLUIDITY_CPU_AND_GPU inline ViscosityFailure
BuildPointNotFiniteFailure(const ViscosityPassCall& call, std::uint32_t point_index, double rate) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  const std::uint32_t block = FindBlockOfPoint(call.first_point_of_block, call.block_count, point_index);
  ViscosityFailure failure;
  failure.error = ViscosityError::kNotFinite;
  failure.cell_index = grid::ToCellPlaceIndex({.value = block}, grid::ToCellCoord(call.points[point_index].cell));
  failure.magnitude = rate;
  return failure;
}

// The failure of face place `face_place` whose momentum is not finite: kNotFinite at the face place, magnitude the
// momentum.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: the face place and the momentum are different quantities that the call sites name.
FLUIDITY_CPU_AND_GPU inline ViscosityFailure BuildFaceNotFiniteFailure(std::uint32_t face_place, double face_momentum) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  ViscosityFailure failure;
  failure.error = ViscosityError::kNotFinite;
  failure.face_piece_index.value = face_place;
  failure.magnitude = face_momentum;
  return failure;
}

// Finds again the failure of the item whose key is `failure_key`, from the arrays the passes wrote: the point whose
// stored rate is not finite, the face, the near face or the free solid value whose stored momentum is not finite. Gives
// kInternalFault when the key names no such item: another pass, an item at or past the count, or an item whose value
// is finite.
//
// Requires: call.point_rate and call.momentum hold what the passes wrote; the call's counts as for the passes. Nothing
//   is written.
FLUIDITY_CPU_AND_GPU inline ViscosityFailure
FindPassFailureOfKey(const ViscosityPassCall& call, std::uint64_t failure_key) {
  // Step 1: the pass and the item of the key.
  const auto pass = static_cast<std::uint32_t>(failure_key >> 56U);
  const std::uint64_t item = failure_key & (kFailureKeyItemLimit - 1);
  // Step 2: the item of the pass, when its value is not finite.
  if (pass == kPassPointRates && item < call.point_count) {
    const double rate = call.point_rate[item];
    if (!math::IsFinite(rate)) {
      return BuildPointNotFiniteFailure(call, static_cast<std::uint32_t>(item), rate);
    }
  }
  if (pass == kPassFaceMomentum && item < call.face_place_count) {
    const double face_momentum = call.momentum[item];
    if (!math::IsFinite(face_momentum)) {
      return BuildFaceNotFiniteFailure(static_cast<std::uint32_t>(item), face_momentum);
    }
  }
  if (pass == kPassMaterialFaceMomentum && item < call.material_face_count) {
    const double face_momentum = call.material_face_momentum[item];
    if (!math::IsFinite(face_momentum)) {
      ViscosityFailure failure;
      failure.error = ViscosityError::kNotFinite;
      failure.face_piece_index.value = FindFacePlaceOfMaterialFace(call.material_face_words[item].first_word);
      failure.magnitude = face_momentum;
      return failure;
    }
  }
  if (pass == kPassFreeSolidMomentum && item / 6U < call.free_solid_count) {
    const double value = call.free_solid_momentum[item];
    if (!math::IsFinite(value)) {
      ViscosityFailure failure;
      failure.error = ViscosityError::kNotFinite;
      failure.magnitude = value;
      return failure;
    }
  }
  // Step 3: no item holds the key.
  ViscosityFailure fault;
  fault.error = ViscosityError::kInternalFault;
  return fault;
}

}  // namespace fluidity::viscosity
