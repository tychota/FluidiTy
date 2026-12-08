// The element types of the liquid geometry, and the device view of a snapshot of it.
//
// Purpose: name what the pressure module knows about each cell place and each face place of the grid: how much of it
//   is liquid, air and solid, and how far apart the two pressures of a face piece are.
//
// Idea: FindLiquidSurface fills one CellGeometry for each cell place and one FacePieceGeometry for each face place.
//   Equations, correction, checks, viscosity and coupling read them and compute no area of their own. This header is
//   shared with the GPU, so it names no grid value type: the arrays of a snapshot are grid values, which only the CPU
//   may include (pressure/geometry_snapshot.h), and GPU code reads them through GeometrySnapshotOnProcessor, plain
//   pointers to the same arrays.
//
// Owns:    CellContent, CellGeometry, FacePieceEnds, FacePieceGeometry, ComputeOpenFraction,
//          GeometrySnapshotOnProcessor
// Uses:    CellEighthGeometry, FacePieceCentre (pressure/viscosity_geometry.h)
// Used by: pressure/geometry_snapshot.h and every stage that reads the liquid geometry
// Read:    docs/method-paper/fluidity-method.typ <sec-liquid-surface>

#pragma once

#include <cstdint>

#include "fluidity/base/cpu_and_gpu.h"
#include "fluidity/pressure/viscosity_geometry.h"

namespace fluidity::pressure {

// What a cell place holds at its centre.
enum class CellContent : std::uint8_t {
  kLiquid,  // The centre is inside liquid and filled_volume > 0.
  kAir,
  kSolid,
  kGas,  // Set only in the snapshot of the gas module. BuildPressureEquations treats it like kLiquid.
};

// The liquid, air and solid of one cell place.
struct CellGeometry {
  double distance_to_surface = 0;  // m, at the cell centre, negative inside the liquid.
  double filled_volume = 0;  // m3 of the cell that is liquid and outside every solid.
  double air_volume = 0;  // m3 of the cell that is outside liquid and outside every solid.
  double open_volume = 0;  // m3 of the cell that is outside every solid. Viscosity reads it.
  // 1/m, positive where liquid bulges out (a drop), at the cell's centre: a surface cell's, and an air cell's that has
  // curvature points and a clean distance field around them (has_surface_curvature). 0 for every other cell.
  double surface_curvature = 0;
  CellContent content = CellContent::kSolid;
  // True when surface_curvature was computed for the cell: a surface cell, or an air cell with curvature points whose
  // gradient length is at least kMinAirGradientLength. Then 0 is a curvature like any other (a flat surface). False
  // for every other cell, whose surface_curvature is 0 and means "none": the connections of an air cell without a
  // curvature take the liquid cell's (the curvature at the crossing, pressure/pressure_equations_steps.h).
  bool has_surface_curvature = false;
  // m, the smoothed centre distance of the cell's curvature record minus distance_to_surface; 0 for a cell with no
  // record. ComputeShareCentreDistances reads it for the share of a liquid-to-air connection.
  double smoothed_centre_shift = 0;
};
// Five doubles, the content and the flag (in the padding after the content), then the shift: the earlier fields keep
// their layout (the GPU half writes this record and the CPU reads it back).
static_assert(sizeof(CellGeometry) == 56, "the CPU and the GPU read one layout");

// What lies at the two ends of a face piece's pressure connection.
enum class FacePieceEnds : std::uint8_t {
  kNoLiquid,
  kLiquidToLiquid,
  kLiquidToAir,
  kLiquidToSolid,
};

// The open area, the solid flow and the pressure distance of one face piece.
struct FacePieceGeometry {
  double open_area = 0;  // m2 not blocked by solid, from 0 to the piece's area.
  double air_open_area = 0;  // m2 of open_area that lies in air. Used only for air pocket openings.
  double solid_volume_rate = 0;  // m3/s pushed along +axis by solids through the blocked part.
  double pressure_distance = 0;  // m between the two pressure positions of this piece.
  double liquid_share = 1;  // 0 to 1, the part of the centre-to-centre line inside liquid. 1 unless kLiquidToAir.
  FacePieceEnds ends = FacePieceEnds::kNoLiquid;
};

// Gives the part of a face piece that is open, from 0 to 1.
// piece: the piece's geometry. area: m2, the piece's whole area; 0 or less gives 0. The result is
// piece.open_area / area, held inside 0 to 1.
FLUIDITY_CPU_AND_GPU constexpr double ComputeOpenFraction(const FacePieceGeometry& piece, double area) {
  if (!(area > 0.0)) {
    return 0.0;
  }
  const double open_fraction = piece.open_area / area;
  if (open_fraction < 0.0) {
    return 0.0;
  }
  if (open_fraction > 1.0) {
    return 1.0;
  }
  return open_fraction;
}

// Plain pointers to the arrays of a GeometrySnapshot, on the processor they were built for, indexed by the cell place
// index or the face place index of the snapshot's grid version. The two viscous arrays are null when the snapshot has
// none.
struct GeometrySnapshotOnProcessor {
  const CellGeometry* cells;
  const FacePieceGeometry* face_pieces;
  const CellEighthGeometry* cell_eighths;
  const FacePieceCentre* face_piece_centres;
};

}  // namespace fluidity::pressure
