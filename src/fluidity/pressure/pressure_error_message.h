// The plain-language text and the stable code of each pressure error.
//
// Purpose: turn a PressureError into a sentence for a person and a code for a program.
//
// Idea: inner pressure code returns the enum and never builds text. The outer boundary, the command line and the
//   Blender add-on, calls these two functions. The message says what the user can do. The name is the enumerator
//   without the k, in lower snake case, such as "sealed_blob_volume_mismatch"; programs match on it, so a name in use
//   never changes.
//
// Owns:    ToMessage(PressureError), ToName(PressureError)
// Uses:    CPU-only guard (base/cpu_only.h), PressureError (pressure/pressure_error.h)
// Used by: the command line and the Blender add-on, through the step's reports
// Read:    docs/method-paper/fluidity-method.typ <sec-pressure>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <string_view>

#include "fluidity/pressure/pressure_error.h"

namespace fluidity::pressure {

// Converts an error to a plain sentence that says what the user can do. Never empty; each error has its own text.
// An out-of-range value gives the text of an unknown error.
std::string_view ToMessage(PressureError error);

// Converts an error to its code: the enumerator without the k, in lower snake case, such as
// "sealed_blob_volume_mismatch". The command line and the Blender add-on use it, so a code never changes once it is in
// use. An out-of-range value gives "unknown".
std::string_view ToName(PressureError error);

}  // namespace fluidity::pressure
