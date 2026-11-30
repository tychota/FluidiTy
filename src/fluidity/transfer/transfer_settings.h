// The numbers that shape the transfer between particles and grid.
//
// Purpose: declare, once, the limits and the one setting the transfer stages read.
//
// Idea: a face is reached by particles from at most two sides of a plate; a face with no source nearby is filled
//   from a linear fit over source faces within a radius that grows through three tries. These values are fixed by the
//   method. Only the smallest weight sum a face needs before its velocity is trusted is a setting of the scene. The
//   spread's pivot floor is grid::kMinPivotShare (grid/weight_curve.h); it is not declared again here.
//
// Owns:    kMaxSidesAtFace, kFillRadiiInCells, kFillPivotTolerance, TransferSettings
// Uses:    nothing
// Used by: the transfer stages, and the step, which builds a TransferSettings from the scene
// Read:    docs/method-paper/fluidity-method.typ <sec-transfer>

#pragma once

#include <array>

namespace fluidity::transfer {

// The most plate sides whose particles may reach one face. A third side is kTooManySidesAtFace.
inline constexpr int kMaxSidesAtFace = 2;

// The radii, in cell widths, within which a fit looks for source faces. Tried in this order.
inline constexpr std::array<double, 3> kFillRadiiInCells{2.0, 3.0, 4.0};

// A fit whose smallest pivot is at most this ratio of the largest pivot is not used. No unit.
inline constexpr double kFillPivotTolerance = 1e-10;

// Chosen once for a scene.
struct TransferSettings {
  // No unit, zero or more. At or below this weight sum a face has too few particles, and its velocity is not trusted.
  double min_weight_sum_at_face = 0;
};

}  // namespace fluidity::transfer
