// The numbers that shape the transfer between particles and grid.
//
// Purpose: declare, once, the limits and the one setting the transfer stages read.
//
// Idea: a face is reached by particles from at most two sides of a plate; a face with no source nearby is filled
//   from a linear fit over source faces within a radius that grows through three tries. These values are fixed by the
//   method. Only the smallest weight sum a face needs before its velocity is trusted is a setting of the scene. The
//   spread's pivot floor is grid::kMinPivotShare (grid/weight_curve.h); it is not declared again here.
//
// Owns:    kMaxSidesAtFace, kFillRadiusTries, ComputeFillRadiusInCells, kFillPivotTolerance, TransferSettings
// Uses:    FLUIDITY_CPU_AND_GPU (base/cpu_and_gpu.h)
// Used by: the transfer stages, and the step, which builds a TransferSettings from the scene
// Read:    docs/method-paper/fluidity-method.typ <sec-transfer>

#pragma once

#include <cassert>

#include "fluidity/base/cpu_and_gpu.h"

namespace fluidity::transfer {

// The most plate sides whose particles may reach one face. A third side is kTooManySidesAtFace.
inline constexpr int kMaxSidesAtFace = 2;

// How many radii a fit tries, in order, to find source faces.
inline constexpr int kFillRadiusTries = 3;

// The radius, in cell widths, within which try `try_index` looks for source faces: 2, 3 and 4 for tries 0, 1 and 2.
// A namespace-scope array has no device memory and std::array cannot be indexed in device code, so this is a formula.
// Requires: 0 <= try_index < kFillRadiusTries (assert in debug builds).
FLUIDITY_CPU_AND_GPU constexpr double ComputeFillRadiusInCells(int try_index) {
  assert(try_index >= 0 && try_index < kFillRadiusTries);
  return 2.0 + static_cast<double>(try_index);
}

// A fit whose smallest pivot is at most this ratio of the largest pivot is not used. No unit.
inline constexpr double kFillPivotTolerance = 1e-10;

// Chosen once for a scene.
struct TransferSettings {
  // No unit, zero or more. At or below this weight sum a face has too few particles, and its velocity is not trusted.
  double min_weight_sum_at_face = 0;
};

}  // namespace fluidity::transfer
