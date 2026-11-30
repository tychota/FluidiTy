// Why a particles call failed, and the record that carries it.
//
// Purpose: give the particles module its one error enum and a small record for a failure that GPU code can fill.
//
// Idea: particles are kept in arrays, grouped by cell block, and changed in tries. Adding them, grouping them, reading
//   and changing their arrays and moving them can fail in a dozen ways: a bad value, an array the material does not
//   carry, too many particles, ids that ran out, a particle outside the grid, a grouping that no longer matches, or a
//   fault in FluidiTy itself. Each way is a ParticlesError. ParticlesFailure holds the error, the material, the
//   failing particle and one number. It is a plain struct that never allocates. Code shared with the GPU reports
//   through a ParticlesError, so this header includes no host-only header. The text of each value is in
//   particles/particles_error_message.h, which only the CPU may include.
//
// Owns:    ParticlesError, ParticlesFailure
// Uses:    nothing
// Used by: every particles function that can fail, and the step, which maps a failure to a rejected try
// Read:    docs/method-paper/fluidity-method.typ <sec-particles>

#pragma once

#include <cstddef>
#include <cstdint>

namespace fluidity::particles {

// Why a particles call failed. The first value is no error. Values keep their numbers: a new value is added last,
// except that kInternalFault and kOutOfMemory stay the last two.
enum class ParticlesError : std::uint8_t {
  kNone,  // No error.
  kBadInput,  // A value is not finite, not positive where it must be, or a span has the wrong size.
  kWrongFields,  // A given array is not carried by this material, or a carried one was not given.
  kTooManyParticles,  // A material would exceed max_particle_count, or a try max_added_per_try.
  kIdsExhausted,  // next_particle_id would overflow.
  kOutsideGrid,  // A particle is in no active cell. The step should reject and shorten.
  kGroupingStale,  // Particles were added or removed, or the grid layout changed, since grouping.
  kMovedTooFarSinceGrouped,  // A particle is farther than max_move_since_grouped from position_when_grouped.
  kArrayPartlyWritten,  // CommitTry: an array was changed for some cell blocks only.
  kTryInProgress,  // BuildTry while another try of the same particles is alive.
  kRunOnCallFailed,  // CheckCanRunOn failed for the chosen processor, or a call to it failed.
  // A state no input produces: a fault in FluidiTy, not in the scene. Report it with the scene.
  kInternalFault,
  // A building function (or ComputeAmounts' one-call GPU memory, the accepted exception) could not get its memory;
  // magnitude = bytes asked. Nothing changed. Last value.
  kOutOfMemory,
};

// A failure with its context. Fields that do not apply keep their default. The error value of every std::expected of
// the module.
struct ParticlesFailure {
  ParticlesError error = ParticlesError::kNone;
  std::uint32_t material_index = 0;  // At byte 4, so the struct is 24 bytes on both processors.
  // The failing particle; on the GPU the one with the lowest id. Zero when no particle is involved.
  std::uint64_t particle_id = 0;
  // Three readings: the offending value; the amount by which a limit was passed; and, for a limit set below the
  // current count (a particle limit) or below the current value (the block limit), that current count or value.
  double magnitude = 0;
};
// The GPU writes a failure and the CPU reads it back byte for byte, so both compilers must lay it out alike: error at
// 0, material_index at 4, particle_id at 8, magnitude at 16.
static_assert(sizeof(ParticlesFailure) == 24, "the CPU and the GPU read one layout of ParticlesFailure");
static_assert(offsetof(ParticlesFailure, error) == 0, "the CPU and the GPU read one layout of ParticlesFailure");
static_assert(
    offsetof(ParticlesFailure, material_index) == 4,
    "the CPU and the GPU read one layout of ParticlesFailure"
);
static_assert(offsetof(ParticlesFailure, particle_id) == 8, "the CPU and the GPU read one layout of ParticlesFailure");
static_assert(offsetof(ParticlesFailure, magnitude) == 16, "the CPU and the GPU read one layout of ParticlesFailure");

// Liquid and gas markers may be split and merged; snow and springy solids keep their count.
enum class CountRule : std::uint8_t {
  kMayBeSplitAndMerged,
  kKeepsItsCount,
};

// Arrays beyond the common ones. A material pays only for those it asks for.
struct ExtraFields {
  bool has_springy_deformation = false;  // Snow, springy solids.
  bool has_permanent_volume_change = false;  // Snow.
  bool has_plate_side = false;  // Springy solids; any material in a scene with a plate.
};

}  // namespace fluidity::particles
