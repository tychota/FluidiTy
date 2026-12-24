// The records of the solids beside a viscous liquid: the near material faces, the free solids and the viscous push on
// a solid.
//
// Purpose: name what the viscous solve reads about a blocking material and a free solid, and what it gives back to a
//   solid, so that the solids module that builds the records, the rate points that read them, the joint solve and GPU
//   code share one layout.
//
// Idea: a snow or springy-solid set that blocks a face of the liquid has its own velocity there: the face is a velocity
//   unknown of the joint solve, a ViscousMaterialFace. A free solid is a solid that the liquid pushes and that moves
//   with six values of its own: its motions (V, then Omega) are unknowns too, and its mass and inertia are the ones
//   pressure's FreeSolidInertia holds, one solids call filling both. What the viscous drag gives a solid over the step
//   is a ViscousPushOnSolid. The records are plain data (no pointer, no host container), so the CPU and the GPU read
//   the same bytes. Each has its padding at the end only: a record that left padding in the middle could be copied to
//   the GPU with another layout than the CPU's. A free solid has slip length 0 (it sticks to the liquid) and no
//   solid-flow face: the liquid at a point Q of its surface has the rigid velocity V + Omega x (Q - origin) of its
//   motion. A rate point reads that velocity, not a slip length. Example: a free cube of 0.2 kg and 0.1 m side at the
//   origin: mass 0.2, inertia 3.33e-4 kg m^2 on the diagonal (0.2 x 0.1^2 / 6), origin (0, 0, 0), solid_entry its index
//   in the rate point inputs' solids.
//
// Sizes and offsets (static_assert below): ViscousMaterialFace 48 bytes (face_piece_index 0, material_set 4,
//   face_mass 8, velocity_before_pressure 16, blocked_area 24, coverage_volume_rate 32, blocking_face_index 40, 4
//   bytes of tail padding),
//   FreeSolidForViscousSolve 112 bytes (mass 0, inertia_at_start 8, origin_at_start 80, solid_entry 104, 4 bytes of
//   tail padding), ViscousPushOnSolid 48 bytes (push 0, turning_push 24).
//
// Words:
//   near material face   a face piece of a blocking material set near liquid; its velocity is an unknown of the solve
//   free solid           a solid whose motion the liquid's pressure and drag decide, as pressure's FreeSolidPush says
// Owns:    kNoBlockingFace, ViscousMaterialFace, FreeSolidForViscousSolve, ViscousPushOnSolid, MaterialFaceWords,
//          FindFacePlaceOfMaterialFace, FindMassOfMaterialFace, ComputeWordOfMass
// Uses:    Vec3 (base/vec3.h), Mat3 (base/mat3.h), FacePlaceIndex, kNoIndex (grid/grid_ids.h)
// Used by: BuildRatePoints (viscosity/rate_points.h), the joint solve of velocity and pressure, and the tests of the
//          viscosity module
// Read:    docs/method-paper/fluidity-method.typ <sec-viscosity-coupled>

#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "fluidity/base/cpu_and_gpu.h"
#include "fluidity/base/mat3.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/grid_ids.h"

namespace fluidity::viscosity {

// The blocking_face_index of a near material face that no pressure::BlockingMaterialFace entry stands behind.
inline constexpr std::uint32_t kNoBlockingFace = 0xFFFFFFFFU;

// One face piece of a blocking material set within kFitReach cell widths of the centre of a cell with filled_volume >
// 0: a velocity unknown of the joint solve. A list of them is sorted by face_piece_index, then material_set, each pair
// once. 48 bytes: face_piece_index at 0, material_set at 4, face_mass at 8, velocity_before_pressure at 16,
// blocked_area at 24, coverage_volume_rate at 32, blocking_face_index at 40, 4 bytes of tail padding (no padding in the
// middle, so the GPU copy reads the same layout; the padding is never compared by memcmp).
struct ViscousMaterialFace {
  grid::FacePlaceIndex face_piece_index{.value = grid::kNoIndex};
  std::uint32_t material_set = 0;  // Index into the step's blocking sets, as BlockingMaterialFace's.
  double face_mass = 0;  // kg, > 0.
  double velocity_before_pressure = 0;  // m/s along +axis, after forces and solid contact.
  // m2, finite and > 0 with a blocking_face_index: the part of the piece that the material blocks and moves, which the
  // stretch points read on the unknown w. Not read without one.
  double blocked_area = 0;
  // m3/s along +axis, finite with a blocking_face_index: the material's share of the piece's solid_volume_rate, which
  // pressure replaces with blocked_area x w and the stretch points leave out of rate_from_solids. Not read without one.
  double coverage_volume_rate = 0;
  // Its pressure::BlockingMaterialFace entry, or kNoBlockingFace. An entry that has one is on the same face piece and
  // holds the same face_mass, velocity_before_pressure, blocked_area and coverage_volume_rate bits as that
  // BlockingMaterialFace, and every BlockingMaterialFace has exactly one entry pointing at it.
  std::uint32_t blocking_face_index = kNoBlockingFace;
};

// One free solid of the try, in pressure::FreeSolidPush::solid_index order, with its six free motions (V, then Omega
// about its origin). Its origin is its centre of mass, and its inertia is in world axes about that origin. No motion
// before pressure is held here: the joint part reads the six doubles the equations hold
// (PressureEquations::free_solid_motion_before_pressure). Mass and inertia are also given to pressure's
// FreeSolidInertia: one solids call fills both. A free solid has slip length 0 and no solid-flow face (it sticks to
// the liquid at its pose), and its velocity at a point Q is the rigid V + Omega x (Q - origin_at_start).
// 112 bytes: mass at 0, inertia_at_start at 8, origin_at_start at 80, solid_entry at 104, 4 bytes of tail padding (no
// padding in the middle, so the GPU copy reads the same layout).
struct FreeSolidForViscousSolve {
  double mass = 0;  // kg, > 0.
  Mat3 inertia_at_start{};  // kg m2, world axes, about origin_at_start; symmetric positive.
  Vec3 origin_at_start{};  // m, the centre of mass at the start of the step.
  std::uint32_t solid_entry = 0;  // Its index in RatePointInputs::solids, the contact::Solid that holds its shape.
};

// The viscous push on one solid over the step: N s, and N m s about the solid's origin at the step start, in world
// axes. 48 bytes: push at 0, turning_push at 24.
struct ViscousPushOnSolid {
  Vec3 push{};  // N s.
  Vec3 turning_push{};  // N m s.
};

// 16 bytes of the material face entry: the record of one material face that the later stages fill. Plain
// words, so that the array has its 16 bytes before the stage that gives them names.
//
// BuildRatePoints writes each entry from the material face of RatePointInputs::material_faces at the same index:
// first_word holds the face place in its low 32 bits and the material set in its high 32 bits, second_word the bits of
// the face mass (kg) as a double. The face pass reads the mass there (FindMassOfMaterialFace).
struct MaterialFaceWords {
  std::uint64_t first_word = 0;
  std::uint64_t second_word = 0;
};
static_assert(sizeof(MaterialFaceWords) == 16, "the estimate counts 16 bytes for a material face record");

// The face place of the material face whose words are `first_word`: its low 32 bits.
FLUIDITY_CPU_AND_GPU inline std::uint32_t FindFacePlaceOfMaterialFace(std::uint64_t first_word) {
  return static_cast<std::uint32_t>(first_word & 0xFFFFFFFFU);
}

// The second word of a material face whose mass is `face_mass`: its 64 bits. The inverse of FindMassOfMaterialFace.
FLUIDITY_CPU_AND_GPU inline std::uint64_t ComputeWordOfMass(double face_mass) {
#if defined(__CUDA_ARCH__)
  return static_cast<std::uint64_t>(__double_as_longlong(face_mass));
#else
  return __builtin_bit_cast(std::uint64_t, face_mass);
#endif
}

// The face mass (kg) of the material face whose second word is `second_word`: the same 64 bits read as a double. The
// GPU reads them with the CUDA intrinsic, the CPU with the compiler's bit cast; both give the same double.
FLUIDITY_CPU_AND_GPU inline double FindMassOfMaterialFace(std::uint64_t second_word) {
#if defined(__CUDA_ARCH__)
  return __longlong_as_double(static_cast<long long>(second_word));
#else
  return __builtin_bit_cast(double, second_word);
#endif
}

static_assert(sizeof(ViscousMaterialFace) == 48, "the CPU and the GPU read one layout of ViscousMaterialFace");
static_assert(offsetof(ViscousMaterialFace, face_piece_index) == 0, "one layout of ViscousMaterialFace");
static_assert(offsetof(ViscousMaterialFace, material_set) == 4, "one layout of ViscousMaterialFace");
static_assert(offsetof(ViscousMaterialFace, face_mass) == 8, "one layout of ViscousMaterialFace");
static_assert(offsetof(ViscousMaterialFace, velocity_before_pressure) == 16, "one layout of ViscousMaterialFace");
static_assert(offsetof(ViscousMaterialFace, blocked_area) == 24, "one layout of ViscousMaterialFace");
static_assert(offsetof(ViscousMaterialFace, coverage_volume_rate) == 32, "one layout of ViscousMaterialFace");
static_assert(offsetof(ViscousMaterialFace, blocking_face_index) == 40, "one layout of ViscousMaterialFace");

static_assert(
    sizeof(FreeSolidForViscousSolve) == 112,
    "the CPU and the GPU read one layout of FreeSolidForViscousSolve"
);
static_assert(offsetof(FreeSolidForViscousSolve, mass) == 0, "one layout of FreeSolidForViscousSolve");
static_assert(offsetof(FreeSolidForViscousSolve, inertia_at_start) == 8, "one layout of FreeSolidForViscousSolve");
static_assert(offsetof(FreeSolidForViscousSolve, origin_at_start) == 80, "one layout of FreeSolidForViscousSolve");
static_assert(offsetof(FreeSolidForViscousSolve, solid_entry) == 104, "one layout of FreeSolidForViscousSolve");

static_assert(sizeof(ViscousPushOnSolid) == 48, "the CPU and the GPU read one layout of ViscousPushOnSolid");
static_assert(offsetof(ViscousPushOnSolid, push) == 0, "one layout of ViscousPushOnSolid");
static_assert(offsetof(ViscousPushOnSolid, turning_push) == 24, "one layout of ViscousPushOnSolid");

static_assert(
    std::is_trivially_copyable_v<ViscousMaterialFace> && std::is_trivially_copyable_v<FreeSolidForViscousSolve>
        && std::is_trivially_copyable_v<ViscousPushOnSolid>,
    "GPU memory holds these types as plain bytes"
);

}  // namespace fluidity::viscosity
