// The call of the viscosity passes over the arrays of a set of buffers, private to viscosity/.
//
// Idea: the pointers of the call are the buffers' own arrays; nothing is copied or allocated, so a call built after a
//   change of the buffers' arrays (a rebuild, a bind to another grid) points at the new ones.
//
// Purpose: give the pass code of viscosity_passes_cpu.cc and the GPU solves one function that gathers the plain
//   pointers of a ViscosityPassCall from the buffers, so no solve builds its own copy of the list.
//
// Owns:    RecordValues, BuildPassCall
// Uses:    CPU-only guard (base/cpu_only.h), ViscosityBuffers (viscosity/viscosity_buffers.h), ViscosityPassCall
//          (viscosity/viscosity_pass_steps.h)
// Used by: viscosity/viscosity_passes_cpu.cc, viscosity/velocity_solve_cpu.cc
// Read:    docs/method-paper/fluidity-method.typ <sec-viscosity-solve>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include "fluidity/viscosity/viscosity_buffers.h"
#include "fluidity/viscosity/viscosity_pass_steps.h"

namespace fluidity::viscosity {

// The material face and free solid values a call is given, and the momentum it writes for them: null when the rate
// points hold none, and the two momentum arrays null for a call that writes none (the power lost).
struct RecordValues {
  const double* material_face_velocity = nullptr;
  const double* free_solid_motion = nullptr;
  double* material_face_momentum = nullptr;
  double* free_solid_momentum = nullptr;
};

// The call of the passes over the arrays of `buffers` and the caller's `velocity` and `momentum` (null for the power
// lost, which writes none), with the material face velocity and free solid motion of `records`. The pointers are the
// arrays' own, on the processor of the buffers; nothing is read or written.
ViscosityPassCall
BuildPassCall(ViscosityBuffers& buffers, const double* velocity, double* momentum, const RecordValues& records = {});

}  // namespace fluidity::viscosity
