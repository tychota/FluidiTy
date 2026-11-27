// The plain-language text and the stable code of each particles error, and the map from a buffer error.
//
// Purpose: turn a ParticlesError into a sentence for a person and a code for a program, and a BufferError into the
//   ParticlesFailure a building function returns.
//
// Idea: inner particles code returns the enum and never builds text. The outer boundary, the command line and the
//   Blender add-on, calls ToMessage and ToName. The message says what the user can do. The name is the enumerator
//   without the k, in snake case, such as "too_many_particles"; programs match on it, so a name in use never
//   changes. ToParticlesFailure is the one place where a BufferError becomes a ParticlesError.
//
// Owns:    ToMessage(ParticlesError), ToName(ParticlesError), ToParticlesFailure
// Uses:    CPU-only guard (base/cpu_only.h), BufferError (base/buffer.h), ParticlesError and ParticlesFailure
//          (particles/particles_error.h)
// Used by: the command line and the Blender add-on, through the step's reports; every function that builds buffers
// Read:    docs/method-paper/fluidity-method.typ <sec-particles>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <cstdint>
#include <string_view>

#include "fluidity/base/buffer.h"
#include "fluidity/particles/particles_error.h"

namespace fluidity::particles {

// Converts an error to a plain sentence that says what the user can do. Never empty; each error has its own text.
// An out-of-range value gives the text of an unknown error.
std::string_view ToMessage(ParticlesError error);

// Converts an error to its code: the enumerator without the k, in snake_case, such as "too_many_particles". The
// command line and the Blender add-on use it, so a code never changes once it is in use. An out-of-range value gives
// "unknown".
std::string_view ToName(ParticlesError error);

// Converts the error of a buffer function to the failure a building function returns, with material_index 0 and
// particle_id 0 (the caller sets the material). kOutOfMemory and kRunMemoryTooSmall give kOutOfMemory with
// magnitude = bytes_asked; kRunOnCallFailed gives kRunOnCallFailed; kSizeMismatch gives kInternalFault. kNone is no
// error, so a function that returns it as an error is itself at fault: it gives kInternalFault, as does an
// out-of-range value. magnitude is 0 for every error but kOutOfMemory.
ParticlesFailure ToParticlesFailure(BufferError error, std::uint64_t bytes_asked);

}  // namespace fluidity::particles
