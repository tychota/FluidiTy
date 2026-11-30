// The small value types that the transfer arrays store for each face.
//
// Purpose: declare, once and for both processors, what one face of a transfer array holds besides plain numbers: how
//   its value came about, which plate sides reached it, and the value a particle on one side reads when the face has
//   none of its own.
//
// Idea: a face is reached by particles of up to kMaxSidesAtFace plate sides, and each side needs its own value. A face
//   that no particle reaches gets a value from nearby faces, from a solid, or from none. These types carry that
//   outcome. They hold no allocation, so GPU code reads them through plain pointers. Their fixed-size members are C
//   arrays: GPU code cannot call std::array's member functions (nvcc without --expt-relaxed-constexpr).
//
// Words:
//   value kind  how a face's value came about (FaceValueKind)
//   fill  to give a face a value that no particle gave it (FillKind says how)
// Owns:    FaceValueKind, SidesAtFace, FillKind, FilledVelocity, FilledVelocitiesAtFace
// Uses:    PlateSide (contact/solid_shapes.h), kMaxSidesAtFace (transfer/transfer_settings.h)
// Used by: grid_from_particles.h, grid_snapshot.h, on_processor_views.h, and the shared formulas of the stages
// Read:    docs/method-paper/fluidity-method.typ <sec-transfer>

#pragma once

#include <cstdint>

#include "fluidity/contact/solid_shapes.h"
#include "fluidity/transfer/transfer_settings.h"

namespace fluidity::transfer {

// How the velocity of one face came about.
enum class FaceValueKind : std::uint8_t {
  kNoValue,  // No particle reached the face and no solve wrote it.
  kFromParticles,  // Enough particle weight: velocity = momentum / mass.
  kTooFewParticles,  // Some weight, at or below the minimum. The velocity is not trusted.
  kFromSolve,  // No particle weight, but a solve gave the face a velocity.
};

// The plate sides of the particles that reach one face. The array past `count` holds {0, kNoPlate}.
struct SidesAtFace {
  // NOLINTNEXTLINE(modernize-avoid-c-arrays): a C array, as in contact::CorrectionTargets (see the Idea above).
  contact::PlateSide side[kMaxSidesAtFace]{};  // In order of first appearance in the fixed order.
  std::uint8_t count = 0;
};
static_assert(sizeof(SidesAtFace) == 20, "the CPU and the GPU read one layout of SidesAtFace, 20 bytes per face");

// How a value was found for a particle on one side of a face.
enum class FillKind : std::uint8_t {
  kNotNeeded,  // The side reads the face's own value.
  kFitted,  // Linear fit over source faces.
  kNearestSource,  // Too few source faces for a fit: the nearest one was copied.
  kSolidVelocity,  // No source face: the solid's velocity was used.
  kNoSolvedSource,  // Value 4, last. No solved source face and no solid; no value is stored (velocity 0).
};

// The velocity a particle on `side` reads at one face. The empty value, {0, kNoPlate}, 0, kNotNeeded, is what an entry
// past the sides reaching the face holds.
struct FilledVelocity {
  contact::PlateSide side{};
  double velocity = 0;  // m/s, along the face's axis, for a particle on `side`.
  FillKind kind = FillKind::kNotNeeded;
};
static_assert(sizeof(FilledVelocity) == 24, "the CPU and the GPU read one layout of FilledVelocity, 24 bytes");

// The velocities one face gives, one entry per side in the face's SidesAtFace.
struct FilledVelocitiesAtFace {
  // NOLINTNEXTLINE(modernize-avoid-c-arrays): a C array, as in contact::CorrectionTargets (see the Idea above).
  FilledVelocity at_side[kMaxSidesAtFace];
};
static_assert(
    sizeof(FilledVelocitiesAtFace) == 48,
    "the CPU and the GPU read one layout of FilledVelocitiesAtFace, 48 bytes per face"
);

}  // namespace fluidity::transfer
