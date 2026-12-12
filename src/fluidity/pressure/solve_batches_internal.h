// The test seam of LoadSolveBatch, for the pressure module's own code and tests.
//
// Purpose: let a test act at a chosen load of a sweep, such as setting the cancel flag at the third load, so that it
//   can see what a call does when it is cancelled between two batches.
//
// Idea: a solve in batches loads its batches one after another, and the cancel flag is read before every load. A test
//   cannot set the flag at a chosen load from outside, so LoadSolveBatch calls a callback, when one is set, before it
//   reads the flag, with the number of this load. The callback of a test sets the flag when the number is the one it
//   wants, and the same load then returns kCancelled.
//   Example: a callback that sets the flag at load 3 lets two batches load and cancels at the third.
//
// Owns:    OnBatchLoad, ApplyOnBatchLoad
// Uses:    CPU-only guard (base/cpu_only.h)
// Used by: pressure/solve_batches_cpu.cc and the tests of the batched calls
// Read:    docs/method-paper/fluidity-method.typ <sec-solve-in-batches>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <cstdint>

namespace fluidity::pressure {

// A test seam of LoadSolveBatch, named after its event. It is for the CPU loads only. Before every call of
// LoadSolveBatch reads the cancel flag, the load calls the callback, when one is set, with `load_number`: the number of
// successful loads counted in the copy report since its last reset, plus one, so the first load of a fresh report is
// load 1. The callback may set the cancel flag of the call. No cost when none is set: one test of a null pointer for
// each load.
using OnBatchLoad = void (*)(void* context, std::uint32_t load_number);

// Sets the callback of the next loads, with the `context` it gets, or clears it when `callback` is null. For tests
// only: call it from the thread that runs the loads, while no sweep is running, and clear it before the test ends.
void ApplyOnBatchLoad(OnBatchLoad callback, void* context);

}  // namespace fluidity::pressure
