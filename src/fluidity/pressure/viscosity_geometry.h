// The extra geometry a viscous liquid needs, one record for each cell place and each face place.
//
// Purpose: give the viscosity stage the liquid volume of each eighth of a cell, and the centres of the solid surface
//   and of the open face piece that liquid touches.
//
// Idea: viscosity reads the stretch of the liquid at points inside a cell, so it needs the liquid split among the
//   eight eighths of the cell, and where the liquid meets a solid. FindLiquidSurface fills these records only when the
//   scene has an ingredient with viscosity; a scene without one never builds them.
//
// Owns:    CellEighthGeometry, FacePieceCentre
// Uses:    Vec3 (base/vec3.h)
// Used by: geometry_types.h, the viscosity stage
// Read:    docs/method-paper/fluidity-method.typ <sec-liquid-surface>

#pragma once

#include "fluidity/base/vec3.h"

namespace fluidity::pressure {

// The eight volumes are a plain C array, as in the design: the CUDA compiler does not index a std::array.
// NOLINTBEGIN(modernize-avoid-c-arrays)

// The liquid of one cell place, split among its eight eighths. 96 bytes per cell place.
struct CellEighthGeometry {
  // m3. Index bit 0 is the high x half, bit 1 the high y half, bit 2 the high z half. The 8 values sum to
  // CellGeometry::filled_volume within round-off.
  double filled_volume_in_cell_eighth[8] = {};
  Vec3 liquid_covered_solid_centre{};  // m, world. The centre of the solid surface that liquid touches in this cell.
  double liquid_covered_area = 0;  // m2 of that surface. 0: the cell has none.
};

// The liquid side of one face piece. 24 bytes per face place.
struct FacePieceCentre {
  // m, world. The centre of the open part of the piece that lies in liquid; the piece's centre when that part is
  // empty.
  Vec3 liquid_covered_open_centre{};
};

// NOLINTEND(modernize-avoid-c-arrays)

}  // namespace fluidity::pressure
