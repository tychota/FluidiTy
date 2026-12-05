// Where the liquid is in one try: the arrays of the liquid geometry and what goes with them.
//
// Purpose: hand the stages after FindLiquidSurface one read-only record of the liquid geometry.
//
// Idea: GeometrySnapshot points at the arrays of CellGeometry and FacePieceGeometry, which are grid values and so
//   CPU-only, and carries the step it was built for. The validity mark says whether the arrays hold the result of
//   the try the snapshot names: a writer sets the kept mark to 0 before it writes and to its step_try on success, and
//   a reader fails with kWrongStageOrder unless step_try != 0 and *arrays_step_try == step_try. GPU code reads the
//   arrays through GeometrySnapshotOnProcessor (pressure/geometry_types.h).
//
// Owns:    GeometrySnapshot, ToGeometrySnapshotOnProcessor
// Uses:    CellValues, FaceValues, GridVersion (grid/grid_values.h), CellGeometry, FacePieceGeometry,
//          GeometrySnapshotOnProcessor (pressure/geometry_types.h)
// Used by: the stages of the pressure module, and the viscosity, solids and gas modules
// Read:    docs/method-paper/fluidity-method.typ <sec-liquid-surface>

#pragma once

#include "fluidity/base/cpu_only.h"

#include <cstdint>

#include "fluidity/grid/grid_values.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/viscosity_geometry.h"

namespace fluidity::pressure {

// Read-only once returned. Lives in PressureBuffers.
struct GeometrySnapshot {
  const grid::CellValues<CellGeometry>* cells = nullptr;
  const grid::FaceValues<FacePieceGeometry>* face_pieces = nullptr;
  double step_start_time = 0;  // s. Solids and liquid are evaluated at this time.
  double step_duration = 0;  // s.
  grid::GridVersion grid_version{};
  std::uint32_t lengthened_distance_count = 0;  // Liquid-to-air pieces whose liquid_share was raised to 0.05.
  double surface_tension_step_limit = 0;  // s, +infinity without surface tension.
  // Both null when no ingredient has viscosity.
  const grid::CellValues<CellEighthGeometry>* cell_eighths = nullptr;
  const grid::FaceValues<FacePieceCentre>* face_piece_centres = nullptr;
  // The validity mark: the step_try of the call that wrote the arrays above, and a pointer to the mark kept beside
  // those arrays where they live (a CPU value).
  std::uint64_t step_try = 0;
  const std::uint64_t* arrays_step_try = nullptr;
};

// Gives the device view of the arrays of `snapshot`. Checks nothing: callers check the validity mark first.
// Requires: every non-null array is on one processor.
GeometrySnapshotOnProcessor ToGeometrySnapshotOnProcessor(const GeometrySnapshot& snapshot);

}  // namespace fluidity::pressure
