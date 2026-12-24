// What a scene asks of viscosity, and the check that says whether viscosity can run it.
//
// Purpose: collect the few geometric facts that decide whether the viscous solve supports a scene, and reject the
//   scenes it does not support yet, each with its own error.
//
// Idea: the rate points are built for every case, but four cases are not yet accurate enough to use: a solid whose
//   surface cuts cells away from the cell faces, a solid surface that is not aligned with the axes, a size change
//   that the liquid surface, a solid or a change of viscosity touches, and a plate or box thinner than a cell with
//   viscous liquid on both sides. The step looks at the scene once and fills a ViscositySceneSummary of five flags.
//   CheckViscosityCanRun reads only those flags. A flag belongs to a case, and an exclusion is lifted by deleting its
//   line in the check, in the commit whose test meets the target of that case. The thin solid is not lifted in this
//   module.
//
// Owns:    ViscositySceneSummary, CheckViscosityCanRun
// Uses:    CPU-only guard (base/cpu_only.h), ViscosityError, ViscosityFailure (viscosity/viscosity_error.h)
// Used by: the step's capability check, before the first call of the viscous solve
// Read:    docs/method-paper/fluidity-method.typ <sec-viscosity-exclusions>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <expected>

#include "fluidity/viscosity/viscosity_error.h"

namespace fluidity::viscosity {

// The facts of one scene that the capability check reads. The step fills it once, from the scene at the step start.
struct ViscositySceneSummary {
  // false when no liquid of the scene has a viscosity above zero. Nothing is excluded then.
  bool has_viscous_ingredient = false;
  // A fixed or driven solid whose axes are the world axes up to quarter turns, with a plane off the face planes of a
  // cell of viscous liquid that the plane touches at the step start, or whose motion leaves the planes during the
  // step; a round driven solid that touches viscous liquid.
  bool has_solid_through_cells = false;
  // A solid that touches viscous liquid and has a surface not aligned with the world axes: a box or a plane turned
  // off the axes, every round solid, every free solid. No check reads it: the inclined solid is lifted, and a scene
  // with one runs.
  bool has_inclined_solid = false;
  // A size change that the liquid surface, a solid or a change of cell viscosity touches.
  bool has_size_change_at_surface_solid_or_viscosity_change = false;
  // A plate or a box thinner than a cell of viscous liquid it touches along one of its own axes, with cells of
  // viscous liquid on both of its sides along that axis.
  bool has_thin_solid_in_viscous_liquid = false;
};

// Returns the first exclusion that the scene meets, in the order of ViscosityError: kSolidThroughCellsNotSupported,
// kSizeChangeNotSupported, kThinSolidNotSupported. A scene with no viscous ingredient meets none, and
// has_inclined_solid is none. The failure holds the error and no index or number. Reads only the summary; allocates
// nothing.
std::expected<void, ViscosityFailure> CheckViscosityCanRun(const ViscositySceneSummary& scene);

}  // namespace fluidity::viscosity
