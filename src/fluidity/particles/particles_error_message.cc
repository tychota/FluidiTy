#include "fluidity/particles/particles_error_message.h"

#include <cstdint>
#include <string_view>

#include "fluidity/base/buffer.h"
#include "fluidity/particles/particles_error.h"

namespace fluidity::particles {

std::string_view ToMessage(ParticlesError error) {
  switch (error) {
    case ParticlesError::kNone:
      return "There is no particles error.";
    case ParticlesError::kBadInput:
      return "A particle value is not finite, or not positive where it must be, or a list has the wrong size. Check "
             "the particle settings and the lists the call was given.";
    case ParticlesError::kWrongFields:
      return "A given array is not carried by this material, or an array the material carries was not given. Give "
             "exactly the arrays the material has.";
    case ParticlesError::kTooManyParticles:
      return "A material would hold more particles than its limit, or one try would add more than its limit. Raise "
             "max_particle_count or max_added_per_try, or add fewer particles.";
    case ParticlesError::kIdsExhausted:
      return "The particle ids have run out: the next id would not fit. Start a new run with fewer particles added "
             "and removed.";
    case ParticlesError::kOutsideGrid:
      return "A particle is in no active cell. The step is rejected and tried again with a shorter step; if it keeps "
             "failing, check that the grid covers where the particles go.";
    case ParticlesError::kGroupingStale:
      return "Particles were added or removed, or the grid layout changed, since the particles were grouped by cell "
             "block. Group the particles again before this call.";
    case ParticlesError::kMovedTooFarSinceGrouped:
      return "A particle is farther from its place when grouped than the limit allows. Group the particles again or "
             "raise max_move_since_grouped.";
    case ParticlesError::kArrayPartlyWritten:
      return "An array was changed for some cell blocks only, so the try cannot be committed. Change an array for "
             "every cell block or for none.";
    case ParticlesError::kTryInProgress:
      return "A try of these particles is already alive. Commit or drop it before building another.";
    case ParticlesError::kRunOnCallFailed:
      return "The chosen processor cannot run here, or a call to it failed. Check the GPU and its driver, or choose "
             "the CPU.";
    case ParticlesError::kInternalFault:
      return "The particles code reached a state it should never reach. This is a fault in FluidiTy, not in the "
             "scene. Please report it and send the scene.";
    case ParticlesError::kOutOfMemory:
      return "There is not enough memory for the particles' arrays. Use fewer particles or free memory; the other "
             "processor may have more.";
  }
  return "An unknown particles error happened.";
}

std::string_view ToName(ParticlesError error) {
  switch (error) {
    case ParticlesError::kNone:
      return "none";
    case ParticlesError::kBadInput:
      return "bad_input";
    case ParticlesError::kWrongFields:
      return "wrong_fields";
    case ParticlesError::kTooManyParticles:
      return "too_many_particles";
    case ParticlesError::kIdsExhausted:
      return "ids_exhausted";
    case ParticlesError::kOutsideGrid:
      return "outside_grid";
    case ParticlesError::kGroupingStale:
      return "grouping_stale";
    case ParticlesError::kMovedTooFarSinceGrouped:
      return "moved_too_far_since_grouped";
    case ParticlesError::kArrayPartlyWritten:
      return "array_partly_written";
    case ParticlesError::kTryInProgress:
      return "try_in_progress";
    case ParticlesError::kRunOnCallFailed:
      return "run_on_call_failed";
    case ParticlesError::kInternalFault:
      return "internal_fault";
    case ParticlesError::kOutOfMemory:
      return "out_of_memory";
  }
  return "unknown";
}

ParticlesFailure ToParticlesFailure(BufferError error, std::uint64_t bytes_asked) {
  switch (error) {
    case BufferError::kOutOfMemory:
    case BufferError::kRunMemoryTooSmall:
      return {.error = ParticlesError::kOutOfMemory, .magnitude = static_cast<double>(bytes_asked)};
    case BufferError::kRunOnCallFailed:
      return {.error = ParticlesError::kRunOnCallFailed};
    case BufferError::kSizeMismatch:
    case BufferError::kNone:
      return {.error = ParticlesError::kInternalFault};
  }
  return {.error = ParticlesError::kInternalFault};
}

}  // namespace fluidity::particles
