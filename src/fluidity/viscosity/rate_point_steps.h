// The per-cell items of the rate point builder: the viscosity of a cell, its stretch points, its edge shear points and
// its fitted shear points, and the two passes over the stored coefficients (the given faces and the scale).
//
// Purpose: give the CPU builder, and later the GPU builder, the same code for one cell, so both write the same bits.
//
// Idea: a cell's viscosity is the volume-weighted mean over the ingredients of the liquid in it. A cell that holds
//   liquid by its geometry but no particle takes the value of a touching cell that has particles, the one with the
//   lowest CellId. A stretch point measures how fast the liquid of a cell stretches along one axis. The cell's liquid
//   leaves through its high side and enters through its low side, so the stretch rate is the outflow minus the inflow
//   divided by the cell's open volume: each face piece adds `sign x open_area / open_volume` times its velocity, with
//   sign +1 on the high side and -1 on the low side. The part of the flow that a fixed or driven solid pushes through
//   a blocked piece is known, so it goes into `rate_from_solids` as `sign x solid_volume_rate / open_volume`. A piece
//   that a free solid closes moves with the solid's unknown motion xi: the point stores `sign x area / open_volume`
//   times the solid's velocity at the piece's centre, R xi, beside it, and nothing of the piece in `rate_from_solids`.
//   The blocked part of each blocking set that holds a piece moves with that set's unknown w: `sign x blocked_area /
//   open_volume` on w, for every set. Pressure counts the same face pieces with the same values (a free solid's at
//   xi, a material's at w), so in a cell with an equation the three stretch rates of the cell add up to minus its flow
//   imbalance over its open volume. The divisor is the open volume, the part of the cell outside every solid, so a
//   cell cut by the liquid surface keeps the exact derivative; the weight uses the filled volume, the liquid that the
//   point stands for.
//   An edge shear point measures the shear between two axes at a cell edge that four cells of one size share. It
//   is the half sum of two derivatives, each a difference of two faces of one axis a cell width apart, with
//   coefficients -/+ 0.5 / cell width. Each face of the pair is read or missing (rule M). A pair with one missing face
//   takes the solid whose face lies on the plane between the two faces (rule (a), the liquid sticks or slips by
//   Navier's condition); a pair with two missing faces, or with no solid there, takes the nearest pair of read faces
//   that shares an open connection with the edge (rule (b)). When rule (b) finds none for one of the two derivatives,
//   either one, the edge makes no rate point at all: half a shear is no shear, and a rigid rotation would read half of
//   du_z/dx there. A read face that is closed, a solid-flow face, is given: its velocity is the solid's flow through
//   it, so it adds to rate_from_solids and its stored coefficient is 0.
//   A fitted shear point stands where an edge point cannot: at a corner of a cell whose edge has cells of another size
//   around it, or a cell crossed by a solid. The cell's quarters at such edges that hold liquid join one fitted point
//   for the axis pair, of weight 4 x the cell's viscosity x the joined liquid volume. Its rate is the half sum of two
//   derivatives, du_f/ds and du_s/df, each read from a linear fit of the face velocities of one axis around the cell
//   centre: the base, the nearest face, the nearest face not in line with those two and the nearest not in their
//   plane, by squared distance of the open centre of the face in cell widths (ties by face place), over the faces of
//   the cell's window that rule M reads. A solid at most one cell width from the centre of the liquid's contact
//   with solids, with a finite slip length, adds a position of its own: its surface point moved into the solid by the
//   slip length, with the solid's velocity there, and the sort key of the surface point. Where no solid is near, a
//   cell at a material has a material position in the fit of each axis. A cell is at a material when one of its own
//   face pieces is a near material face (an entry of material_faces), blocking or not: a near face's velocity is a
//   material unknown. The position of an axis is the centre of the cell's own near face of that axis with the lowest
//   face place, and the fit reads there the unknown of that face. An axis with no near face of its own has none.
//   A stretch point reads the face pieces of its cell; one with no face inertia is given at the velocity before
//   pressure, so its stored coefficient is 0 and coefficient x velocity goes into rate_from_solids. Last, each stored
//   coefficient is scaled by sqrt(step duration x point weight), the form the viscous operator reads.
//   The weight of an edge point reads the viscosity of its four cells. A cell of the range has it in cell_viscosity; a
//   border cell, outside the range, gets it from the cell amounts by the same rule, and nothing is written to it.
//
// Words:
//   open volume    the part of a cell outside every solid, in m3 (pressure/geometry_types.h)
//   filled volume  the part of a cell that is liquid and outside every solid, in m3
//   item           the work for one cell: its viscosity, its three stretch points, or its edge shear points
//   solid-flow face  a closed face on the surface of a fixed solid, a driven solid or the domain box, read at the flow
//                  the solid pushes through it
//   edge corner    the quarter number 0 to 3 of the owner cell at the edge: bit 0 is the high side of the first axis
//                  of the plane, bit 1 the high side of the second axis
//
// Owns:    RatePointItemResult, CellViscosityResult, ComputeViscosityOfIngredients, ComputeCellViscosity,
//          ComputeStretchCoefficientCount, StretchPieceValues, ComputeStretchPieceValues, StretchPointOutputs,
//          BuildStretchPointsOfCell, EdgeShearInputs, EdgeFaceClass, ComputeEdgeFaceClass, EdgeFrame, FindEdgeFrame,
//          ComputeIsEdgeConnected, EdgeDerivativeResult, ComputeHasNoFacePair, ComputeEdgeDerivative, EdgeShearPoint,
//          BuildEdgeShearPoint, kMaxEdgeShearPointsPerCell, CellShearPoints, BuildShearPointsOfCell,
//          CellAmountsOnProcessor, kEdgeAxisAlignmentTolerance, WorldAxisOfColumn, FindWorldAxisOfColumn,
//          kMaxFittedShearCoefficients, MaterialAxisPoint, FittedSolidPoint, ComputeOffsetInWidths,
//          FindNearFaceOfCellAxis, GivenNormalVelocity, FindGivenNormalVelocity, FindFittedSolidPoint,
//          FittedShearPoint, CellFittedPoints, FindFittedFaces, FittedPositionReader,
//          ComputeIsQuarterFitted, AxisFit, FindAxisFit, FittedShearTerms, ApplyFitTerms, ComputeJoinedQuarterVolume,
//          CellAxisFits, FindFitsOfPair, CheckAndSortFittedTerms, BuildFittedPointsOfCell, ComputeHasFaceInertia,
//          ApplyGivenStretchFaces, ApplyCoefficientScale, SolidFacePlane, ReadAxesColumn, ReadHalfSize,
//          ComputeSolidFacePlaneCount, FindAxisAlignedFacePlane, FindBoxFacePlane, FindDomainBoxFacePlane,
//          FindSolidFacePlane, ComputeIsInsideSolidFaceExtent, FindStickSolid, FindEdgeAxis, FindEdgeCellViscosity,
//          ComputeIsEdgeFaceClosed, ComputeIsEdgeFaceRead, ComputeWithCoordAlongAxis, ReadCoordAlongAxis,
//          ComputeMovedCoord, FindActiveCellAtCoord, FindFaceAtCoord, ToEdgeCellCoord, ComputeQuarterVolume,
//          ComputeIsEdgeCellCrossed, ComputeIsOpenConnection, ComputeSquaredCellOffset, ReplacementPairSearch,
//          ApplyBetterReplacementPair, FindReplacementPair, kMaxEdgeShearCoefficients, EdgeShearTerms, ApplyFaceTerm,
//          ApplyDerivativeTerms, SolidRecordInputs, FindMaterialFaceEntry, FindFreeSolidEntry, kSolidCoefficientCount,
//          PointSolid, SolidTermSet, FindSolidOrigin, ApplySolidTerm, ApplyFinalSolidTerms, FindFreeSolidAtFace,
//          ComputeIsBlockingMaterialEntry, ComputeBlockingMaterialEntryCount, StretchAxisTerms,
//          kBlockingSolidReach, ComputeIsOnDomainBoxPlane, FindBlockingSolidOfPiece, ApplyFixedSolidStretchTerm,
//          FindStoredSolidTerms, ApplyBlockingMaterialStretchPiece, ApplyBlockingMaterialCoefficients,
//          ApplyClosedStretchPiece, ApplyOpenStretchPiece, StretchPieceResult, ApplyStretchPiece
// Uses:    Axis (base/axis.h), FLUIDITY_CPU_AND_GPU (base/cpu_and_gpu.h), math::IsFinite (base/scalar_math.h),
//          GridTables, FindCellLow, ToCellId, ToAxis, FindCellPlace, FindFacePlace, ComputeFaceArea,
//          ComputeFacePosition, ComputeCellCenter, ComputeCellWidth (grid/grid_tables.h), FindFacePieces,
//          FindTouchingCells (grid/touching_cells.h), FindCellsAroundEdge (grid/cell_corners.h), the id types
//          (grid/grid_ids.h), CellGeometry, FacePieceGeometry, CellEighthGeometry, GeometrySnapshotOnProcessor
//          (pressure/geometry_types.h, pressure/viscosity_geometry.h), Solid, ComputeDistanceToSolid,
//          ComputeSolidVelocity (contact/solid_shapes.h), DeformationRatePoint, FaceCoefficient, RatePointKind,
//          ComputeStretchWeight, ComputeShearWeight, ComputeMixtureViscosity, kSolidPlaneTolerance
//          (viscosity/deformation_rate.h), ViscosityError (viscosity/viscosity_error.h), FindNearbyFaces
//          (grid/nearby_face_weights.h), NearbyFacePosition, FittedChange, ComputeFittedChangeFrom
//          (viscosity/fitted_change.h)
// Used by: the rate point builder (viscosity/rate_points_cpu.cc) and the tests of the steps
// Read:    docs/method-paper/fluidity-method.typ <sec-viscosity-rate-points>

#pragma once

#include <cstddef>
#include <cstdint>

#include "fluidity/base/axis.h"
#include "fluidity/base/cpu_and_gpu.h"
#include "fluidity/base/mat3.h"
#include "fluidity/base/scalar_math.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/cell_corners.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/nearby_face_weights.h"
#include "fluidity/grid/touching_cells.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/viscosity/deformation_rate.h"
#include "fluidity/viscosity/fitted_change.h"
#include "fluidity/viscosity/viscosity_error.h"
#include "fluidity/viscosity/viscous_solid_types.h"

namespace fluidity::viscosity {

// What one item found: the error, the face piece that caused it when one did, the cell that caused it when it is not
// the item's own, and the offending value. error is kNone when the item succeeded.
struct RatePointItemResult {
  ViscosityError error = ViscosityError::kNone;
  std::uint32_t face_place =
      grid::kNoIndex;  // The face place of the failing piece; kNoIndex when no piece is to blame.
  // The cell place that caused the failure when it is not the cell the item is for: a border cell whose viscosity an
  // edge shear point read. kNoIndex: the item's own cell.
  std::uint32_t cell_place = grid::kNoIndex;
  double magnitude = 0;  // The offending value, in the unit of the quantity.
};

// The viscosity of one cell and what the item found.
struct CellViscosityResult {
  double viscosity = 0;  // Pa s. 0 on failure.
  RatePointItemResult item{};
};

// Computes the viscosity of the liquid of one cell from the volume of each ingredient in it (Pa s).
//
// Method: ComputeMixtureViscosity over the ingredient volumes. Only their ratios count, which are the ingredient
//   fractions ingredient_volume / current_volume whenever the ingredients add up to the current volume.
// Fails: kBadInput   an ingredient volume is negative or not finite (magnitude the volume)
//        kNotFinite  the mixture is not finite (magnitude the mixture)
// Requires: ingredient_viscosity holds ingredient_count finite values that are not negative; ingredient_volume holds
//   ingredient_count values.
FLUIDITY_CPU_AND_GPU inline CellViscosityResult ComputeViscosityOfIngredients(
    const double* ingredient_volume,
    const double* ingredient_viscosity,
    int ingredient_count
) {
  for (int ingredient = 0; ingredient < ingredient_count; ++ingredient) {
    const double volume = ingredient_volume[ingredient];
    if (!math::IsFinite(volume) || volume < 0.0) {
      return {.item = {.error = ViscosityError::kBadInput, .magnitude = volume}};
    }
  }
  const double mixture = ComputeMixtureViscosity(ingredient_volume, ingredient_viscosity, ingredient_count);
  if (!math::IsFinite(mixture)) {
    return {.item = {.error = ViscosityError::kNotFinite, .magnitude = mixture}};
  }
  return {.viscosity = mixture};
}

// The arrays the viscosity of a cell is read from.
struct CellAmountsOnProcessor {
  const double* current_volume;  // m3, by cell place.
  const double* ingredient_volume;  // m3, cell place x ingredient_count + ingredient index.
  const double* ingredient_viscosity;  // Pa s, by ingredient index.
  int ingredient_count;
};

// Computes the viscosity of the liquid of the active cell at `cell` (Pa s).
//
// Method: a cell with current_volume above 0 takes the mixture of its own ingredients. A cell with none takes the
//   mixture of the touching cell that has current_volume above 0 and the lowest CellId (a touching cell shares a side,
//   an edge or a corner, FindTouchingCells); without such a cell it is 0. The neighbour's value is its own mixture,
//   never a value it took from another cell, so the result does not depend on the order of the cells.
// Units: Pa s.
// Example: a cell with no particle between two cells with particles, of viscosity 2 and 5 Pa s and the lower CellId
//   2: the cell has 2 Pa s.
// Fails: as ComputeViscosityOfIngredients, for the cell or for the neighbour it reads.
// Requires: `cell` is an active place of `tables`, and the arrays cover it and its touching cells.
FLUIDITY_CPU_AND_GPU inline CellViscosityResult
ComputeCellViscosity(const grid::GridTables& tables, grid::CellPlaceIndex cell, const CellAmountsOnProcessor& amounts) {
  const auto ingredient_count = static_cast<std::uint64_t>(amounts.ingredient_count);
  if (amounts.current_volume[cell.value] > 0.0) {
    return ComputeViscosityOfIngredients(
        amounts.ingredient_volume + (std::uint64_t{cell.value} * ingredient_count),
        amounts.ingredient_viscosity,
        amounts.ingredient_count
    );
  }
  const grid::TouchingCells touching = grid::FindTouchingCells(tables, cell);
  grid::CellPlaceIndex lowest_cell{.value = grid::kNoIndex};
  std::uint64_t lowest_id = 0;
  for (int touching_number = 0; touching_number < touching.count; ++touching_number) {
    const grid::CellPlaceIndex touching_cell = touching.cells[touching_number];
    if (!(amounts.current_volume[touching_cell.value] > 0.0)) {
      continue;
    }
    const std::uint64_t touching_id = grid::ToCellId(tables, touching_cell).value;
    if (lowest_cell.value == grid::kNoIndex || touching_id < lowest_id) {
      lowest_cell = touching_cell;
      lowest_id = touching_id;
    }
  }
  if (lowest_cell.value == grid::kNoIndex) {
    return {};
  }
  return ComputeViscosityOfIngredients(
      amounts.ingredient_volume + (std::uint64_t{lowest_cell.value} * ingredient_count),
      amounts.ingredient_viscosity,
      amounts.ingredient_count
  );
}

// What one face piece adds to a stretch point.
struct StretchPieceValues {
  double coefficient = 0;  // 1/m: sign x open_area / open_volume.
  double solid_rate = 0;  // 1/s: sign x solid_volume_rate / open_volume.
  RatePointItemResult item{};
};

// Computes what the face piece `face` of the active cell at `cell` adds to the stretch point of its axis: the sign is
// +1 when the cell is the piece's low end (the piece is on the cell's high side) and -1 otherwise.
// Fails: kBadInput   the piece has a negative open area (magnitude the area, face_place the piece)
//        kNotFinite  the coefficient or the solid rate is not finite (face_place the piece)
FLUIDITY_CPU_AND_GPU inline StretchPieceValues ComputeStretchPieceValues(
    const grid::GridTables& tables,
    grid::CellPlaceIndex cell,
    grid::FacePlaceIndex face,
    const pressure::FacePieceGeometry& piece_geometry,
    double open_volume
) {
  if (piece_geometry.open_area < 0.0) {
    return {
        .item = {
            .error = ViscosityError::kBadInput,
            .face_place = face.value,
            .magnitude = piece_geometry.open_area,
        },
    };
  }
  const bool is_high_side = grid::FindCellLow(tables, face).value == cell.value;
  const double side_sign = is_high_side ? 1.0 : -1.0;
  const double coefficient = side_sign * piece_geometry.open_area / open_volume;
  const double solid_rate = side_sign * piece_geometry.solid_volume_rate / open_volume;
  if (!math::IsFinite(coefficient)) {
    return {.item = {.error = ViscosityError::kNotFinite, .face_place = face.value, .magnitude = coefficient}};
  }
  if (!math::IsFinite(solid_rate)) {
    return {.item = {.error = ViscosityError::kNotFinite, .face_place = face.value, .magnitude = solid_rate}};
  }
  return {.coefficient = coefficient, .solid_rate = solid_rate};
}

// ---- Edge shear points ----

// The near material faces and the free solids of the step, as the edge shear and fitted steps read them. The default
// value means none: no face is a near face, no solid is free, and no solid term is stored (the GPU build passes it).
struct SolidRecordInputs {
  const ViscousMaterialFace* material_faces = nullptr;  // material_face_count entries.
  int material_face_count = 0;
  const FreeSolidForViscousSolve* free_solids = nullptr;  // free_solid_count entries.
  int free_solid_count = 0;
  // V (m/s) then Omega (rad/s) of each free solid before pressure, 6 per free solid in the order of free_solids.
  const double* free_solid_motion_before_pressure = nullptr;
};

// What the edge shear steps read, on one processor.
struct EdgeShearInputs {
  grid::GridTables tables{};
  pressure::GeometrySnapshotOnProcessor geometry{};
  // Pa s, by cell place, read only for the places in [first_place, end_place): the cells of the range. The viscosity of
  // a cell outside it, a border cell, is computed from `amounts` and written nowhere (FindEdgeCellViscosity).
  const double* cell_viscosity = nullptr;
  CellAmountsOnProcessor amounts{};  // The cell amounts a border cell's viscosity is computed from.
  std::uint32_t first_place = 0;  // The first cell place of the range.
  std::uint32_t end_place = 0;  // One past the last cell place of the range.
  // kg, by face place; a face with 0 is given (rule M). Null: a face has inertia when its pressure connection has one,
  // which is the piece's ends being kLiquidToLiquid or kLiquidToAir.
  const double* face_inertia = nullptr;
  const contact::Solid* solids = nullptr;  // The solids of the step, by solid index.
  const double* solid_slip_length = nullptr;  // m, one per solid; null: every slip length is 0.
  int solid_count = 0;
  // m/s, by face place: the velocity of a face given in a stretch point (a piece with face inertia 0). Read by
  // ApplyGivenStretchFaces only.
  const double* velocity_before_pressure = nullptr;
  SolidRecordInputs records{};  // The near faces and the free solids; none by default.
};

// The class rule M gives one face of a pair, by the first test that holds: no face place (no place), a near material
// face (m2), a face centre in or on a free solid (m3), then read as solved, read as a solid-flow face, then not read
// (not read).
enum class EdgeFaceClass : std::uint8_t {
  kSolved,  // Read: face inertia above 0 and not closed.
  kSolidFlowFace,  // Read: closed, kLiquidToSolid, on the surface of a fixed solid, a driven solid or the domain box.
  kMissingNoPlace,  // Missing (no place): no face place (beyond the grid).
  kMissingNotRead,  // Missing (not read): closed or of face inertia 0, and no solid-flow face.
  kMissingNearMaterial,  // Missing (m2): the place is a material_faces entry. The material's surface is taken at h / 2.
  kMissingInFreeSolid,  // Missing (m3): the face centre is in or on a free solid (ComputeDistanceToSolid at most the
                        // tolerance). A free solid has no solid-flow face.
};

// Whether rule M reads a face of this class.
FLUIDITY_CPU_AND_GPU inline bool ComputeIsEdgeFaceRead(EdgeFaceClass face_class) {
  return face_class == EdgeFaceClass::kSolved || face_class == EdgeFaceClass::kSolidFlowFace;
}

// The index of the entry of records.material_faces that stands for `face`, or -1 when none names it. Two entries on one
// face place (two blocking sets hold the face): the one with the larger face_mass, the lower index on a tie.
FLUIDITY_CPU_AND_GPU inline int FindMaterialFaceEntry(const SolidRecordInputs& records, grid::FacePlaceIndex face) {
  int best_entry = -1;
  for (int entry = 0; entry < records.material_face_count; ++entry) {
    if (records.material_faces[entry].face_piece_index.value != face.value) {
      continue;
    }
    if (best_entry < 0 || records.material_faces[entry].face_mass > records.material_faces[best_entry].face_mass) {
      best_entry = entry;
    }
  }
  return best_entry;
}

// Whether entry `entry` of records.material_faces lies on `face` and has a blocking-material face behind it: a set
// that blocks part of the piece and moves that part with the entry's own unknown w. A piece that two or more blocking
// sets hold has one such entry for each set; a near face with no blocking_face_index (kNoBlockingFace) blocks no part.
// Requires: 0 <= entry < records.material_face_count.
FLUIDITY_CPU_AND_GPU inline bool
ComputeIsBlockingMaterialEntry(const SolidRecordInputs& records, int entry, grid::FacePlaceIndex face) {
  const ViscousMaterialFace& near_face = records.material_faces[entry];
  const bool is_on_face = near_face.face_piece_index.value == face.value;
  const bool has_blocking_face = near_face.blocking_face_index != kNoBlockingFace;
  return is_on_face && has_blocking_face;
}

// The number of entries of records.material_faces that block part of `face` (ComputeIsBlockingMaterialEntry): 0 for a
// piece no blocking set holds, 2 for a piece two sets hold.
FLUIDITY_CPU_AND_GPU inline int
ComputeBlockingMaterialEntryCount(const SolidRecordInputs& records, grid::FacePlaceIndex face) {
  int blocking_entry_count = 0;
  for (int entry = 0; entry < records.material_face_count; ++entry) {
    if (ComputeIsBlockingMaterialEntry(records, entry, face)) {
      ++blocking_entry_count;
    }
  }
  return blocking_entry_count;
}

// The index in records.free_solids of the free solid that is the solid `solid_index` of the inputs' solids, or -1 when
// that solid is not free.
FLUIDITY_CPU_AND_GPU inline int FindFreeSolidEntry(const SolidRecordInputs& records, int solid_index) {
  const auto wanted_solid_entry = static_cast<std::uint32_t>(solid_index);
  for (int entry = 0; entry < records.free_solid_count; ++entry) {
    if (records.free_solids[entry].solid_entry == wanted_solid_entry) {
      return entry;
    }
  }
  return -1;
}

// `vector` with its part along `axis` set to `value`.
FLUIDITY_CPU_AND_GPU inline Vec3 ComputeWithCoordAlongAxis(Vec3 vector, Axis axis, double value) {
  if (axis == Axis::kX) {
    vector.x = value;
  } else if (axis == Axis::kY) {
    vector.y = value;
  } else {
    vector.z = value;
  }
  return vector;
}

// The coordinate of `coord` along `axis`.
FLUIDITY_CPU_AND_GPU inline std::int32_t ReadCoordAlongAxis(grid::CellCoord coord, Axis axis) {
  if (axis == Axis::kX) {
    return coord.x;
  }
  return axis == Axis::kY ? coord.y : coord.z;
}

// `coord` moved by `steps` cells along `axis`.
FLUIDITY_CPU_AND_GPU inline grid::CellCoord ComputeMovedCoord(grid::CellCoord coord, Axis axis, std::int32_t steps) {
  if (axis == Axis::kX) {
    coord.x += steps;
  } else if (axis == Axis::kY) {
    coord.y += steps;
  } else {
    coord.z += steps;
  }
  return coord;
}

// The place of the active cell of `size_level` at `coord`, or kNoIndex when the grid has no active cell there.
FLUIDITY_CPU_AND_GPU inline grid::CellPlaceIndex
FindActiveCellAtCoord(const grid::GridTables& tables, grid::SizeLevel size_level, grid::CellCoord coord) {
  const grid::CellPlaceIndex place = grid::FindCellPlace(tables, grid::ToCellId(size_level, coord));
  if (place.value == grid::kNoIndex || !grid::ComputeIsActiveCellPlace(tables, place)) {
    return {.value = grid::kNoIndex};
  }
  return place;
}

// The face place of `axis` whose high cell is the cell of `size_level` at `high_coord`; kNoIndex beyond the grid.
FLUIDITY_CPU_AND_GPU inline grid::FacePlaceIndex
FindFaceAtCoord(const grid::GridTables& tables, Axis axis, grid::SizeLevel size_level, grid::CellCoord high_coord) {
  return grid::FindFacePlace(tables, grid::ToFacePieceId(axis, size_level, high_coord));
}

// Whether the face piece at `face` is closed: its open area is at most kSolidPlaneTolerance of its area.
FLUIDITY_CPU_AND_GPU inline bool ComputeIsEdgeFaceClosed(const EdgeShearInputs& inputs, grid::FacePlaceIndex face) {
  const double open_area = inputs.geometry.face_pieces[face.value].open_area;
  return open_area <= kSolidPlaneTolerance * grid::ComputeFaceArea(inputs.tables, face);
}

// Whether a face piece has face inertia: face_inertia above 0, or without that array a piece whose ends are
// kLiquidToLiquid or kLiquidToAir.
FLUIDITY_CPU_AND_GPU inline bool ComputeHasFaceInertia(const EdgeShearInputs& inputs, grid::FacePlaceIndex face) {
  if (inputs.face_inertia != nullptr) {
    return inputs.face_inertia[face.value] > 0.0;
  }
  const pressure::FacePieceEnds ends = inputs.geometry.face_pieces[face.value].ends;
  return ends == pressure::FacePieceEnds::kLiquidToLiquid || ends == pressure::FacePieceEnds::kLiquidToAir;
}

// The solid index (in inputs.solids) of the free solid whose surface the centre of the face piece `face` lies in or on
// (ComputeDistanceToSolid at most kSolidPlaneTolerance x `cell_width`, m), the first such entry of
// inputs.records.free_solids; -1 when none. This is the test of rule M's (m3).
FLUIDITY_CPU_AND_GPU inline int
FindFreeSolidAtFace(const EdgeShearInputs& inputs, grid::FacePlaceIndex face, double cell_width) {
  const Vec3 centre = grid::ComputeFacePosition(inputs.tables, face);
  const double tolerance_length = kSolidPlaneTolerance * cell_width;
  for (int free_entry = 0; free_entry < inputs.records.free_solid_count; ++free_entry) {
    const auto solid_index = static_cast<int>(inputs.records.free_solids[free_entry].solid_entry);
    const contact::Solid& free_solid = inputs.solids[solid_index];
    const double distance = contact::ComputeDistanceToSolid(free_solid, free_solid.pose_at_step_start, centre).distance;
    if (distance <= tolerance_length) {
      return solid_index;
    }
  }
  return -1;
}

// Gives the class rule M gives the face at `face`. `cell_width` (m) is the width of the cells of the pair, for the
// tolerance kSolidPlaneTolerance x cell_width.
//
// Method: the tests in the order of EdgeFaceClass: a face place the near faces name is (m2), a face centre within the
//   tolerance of a free solid (in it or on it) is (m3), and a free solid is never a solid-flow face. A face is solved
//   when it is not closed and has inertia: face_inertia above 0, or without that array a piece whose ends are
//   kLiquidToLiquid or kLiquidToAir. A solid-flow face is closed, has ends kLiquidToSolid and has its centre within the
//   tolerance of the surface of one of the solids.
FLUIDITY_CPU_AND_GPU inline EdgeFaceClass
ComputeEdgeFaceClass(const EdgeShearInputs& inputs, grid::FacePlaceIndex face, double cell_width) {
  if (face.value == grid::kNoIndex) {
    return EdgeFaceClass::kMissingNoPlace;
  }
  if (FindMaterialFaceEntry(inputs.records, face) >= 0) {
    return EdgeFaceClass::kMissingNearMaterial;
  }
  if (FindFreeSolidAtFace(inputs, face, cell_width) >= 0) {
    return EdgeFaceClass::kMissingInFreeSolid;
  }
  const Vec3 centre = grid::ComputeFacePosition(inputs.tables, face);
  const double tolerance_length = kSolidPlaneTolerance * cell_width;
  const pressure::FacePieceGeometry& piece = inputs.geometry.face_pieces[face.value];
  const bool is_closed = ComputeIsEdgeFaceClosed(inputs, face);
  const bool has_inertia = ComputeHasFaceInertia(inputs, face);
  if (has_inertia && !is_closed) {
    return EdgeFaceClass::kSolved;
  }
  if (is_closed && piece.ends == pressure::FacePieceEnds::kLiquidToSolid) {
    for (int solid_index = 0; solid_index < inputs.solid_count; ++solid_index) {
      if (FindFreeSolidEntry(inputs.records, solid_index) >= 0) {
        continue;
      }
      const contact::Solid& solid = inputs.solids[solid_index];
      const double distance = contact::ComputeDistanceToSolid(solid, solid.pose_at_step_start, centre).distance;
      if (math::Abs(distance) <= tolerance_length) {
        return EdgeFaceClass::kSolidFlowFace;
      }
    }
  }
  return EdgeFaceClass::kMissingNotRead;
}

// One flat face of a solid that rule (a) may take, in world axes.
struct SolidFacePlane {
  bool is_valid = false;  // False: the solid has no such face (a number past its faces, an open domain side, axes off
                          // the world axes).
  Axis axis = Axis::kX;  // The face is perpendicular to this axis.
  int normal_sign = 1;  // The out-of-solid normal is normal_sign along `axis`.
  double plane = 0;  // m, world coordinate along `axis`.
  bool is_cylinder_cap = false;
  // Extent on each world axis (the entry of `axis` is unused): the face covers low <= x <= high. A domain box side, a
  // flat solid and a plate are unbounded across their normal: the defaults.
  // NOLINTBEGIN(modernize-avoid-c-arrays)
  double low[3] = {-math::kPositiveInfinity, -math::kPositiveInfinity, -math::kPositiveInfinity};
  double high[3] = {math::kPositiveInfinity, math::kPositiveInfinity, math::kPositiveInfinity};
  // NOLINTEND(modernize-avoid-c-arrays)
  Vec3 disk_centre{};  // A cylinder cap: the cap's centre line passes through it.
  double radius = 0;  // m, a cylinder cap's radius.
};

// How far a column of a solid's axes may be from a world axis and still count as that axis.
inline constexpr double kEdgeAxisAlignmentTolerance = 1e-9;

// A world axis with the sign of the direction a column of a solid's axes points to.
struct WorldAxisOfColumn {
  bool is_aligned = false;
  Axis axis = Axis::kX;
  int sign = 1;
};

// The world axis `column` points along within kEdgeAxisAlignmentTolerance, or is_aligned false for a tilted column.
FLUIDITY_CPU_AND_GPU inline WorldAxisOfColumn FindWorldAxisOfColumn(Vec3 column) {
  WorldAxisOfColumn found;
  for (int axis_number = 0; axis_number < 3; ++axis_number) {
    const auto axis = static_cast<Axis>(axis_number);
    const double along = math::ComputeAlongAxis(column, axis);
    const double across_x = axis == Axis::kX ? 0.0 : column.x;
    const double across_y = axis == Axis::kY ? 0.0 : column.y;
    const double across_z = axis == Axis::kZ ? 0.0 : column.z;
    const bool is_aligned = math::Abs(math::Abs(along) - 1.0) <= kEdgeAxisAlignmentTolerance
        && math::Abs(across_x) + math::Abs(across_y) + math::Abs(across_z) <= kEdgeAxisAlignmentTolerance;
    if (is_aligned) {
      found.is_aligned = true;
      found.axis = axis;
      found.sign = along > 0 ? 1 : -1;
      return found;
    }
  }
  return found;
}

// The own axis `own_axis_number` (0 x, 1 y, 2 z) of a pose as a column in the world.
FLUIDITY_CPU_AND_GPU inline Vec3 ReadAxesColumn(Mat3 axes, int own_axis_number) {
  if (own_axis_number == 0) {
    return {.x = axes.xx, .y = axes.yx, .z = axes.zx};
  }
  if (own_axis_number == 1) {
    return {.x = axes.xy, .y = axes.yy, .z = axes.zy};
  }
  return {.x = axes.xz, .y = axes.yz, .z = axes.zz};
}

// The half size of a solid along its own axis `own_axis_number`.
FLUIDITY_CPU_AND_GPU inline double ReadHalfSize(Vec3 half_size, int own_axis_number) {
  if (own_axis_number == 0) {
    return half_size.x;
  }
  return own_axis_number == 1 ? half_size.y : half_size.z;
}

// How many candidate faces rule (a) numbers on a solid: the six sides of a domain box or a box, the one face of a flat
// solid, the two sides of a plate, the two flat ends of a cylinder, none for a sphere.
FLUIDITY_CPU_AND_GPU inline int ComputeSolidFacePlaneCount(const contact::Solid& solid) {
  switch (solid.shape) {
    case contact::SolidShape::kDomainBox:
    case contact::SolidShape::kBox:
      return 6;
    case contact::SolidShape::kPlate:
    case contact::SolidShape::kCylinder:
      return 2;
    case contact::SolidShape::kFlatSolid:
      return 1;
    case contact::SolidShape::kSphere:
      break;
  }
  return 0;
}

// The candidate face number `face_number` of a domain box: its sides in the order left, right, front, back, bottom,
// top, a closed one with its normal into the box.
FLUIDITY_CPU_AND_GPU inline SolidFacePlane FindDomainBoxFacePlane(const contact::Solid& solid, int face_number) {
  SolidFacePlane face;
  bool is_closed = false;
  switch (face_number) {
    case 0:
      is_closed = solid.closed.left;
      break;
    case 1:
      is_closed = solid.closed.right;
      break;
    case 2:
      is_closed = solid.closed.front;
      break;
    case 3:
      is_closed = solid.closed.back;
      break;
    case 4:
      is_closed = solid.closed.bottom;
      break;
    default:
      is_closed = solid.closed.top;
      break;
  }
  if (!is_closed) {
    return face;
  }
  face.axis = static_cast<Axis>(face_number / 2);
  const bool is_high_side = face_number % 2 == 1;
  const double centre = math::ComputeAlongAxis(solid.pose_at_step_start.origin, face.axis);
  const double half = math::ComputeAlongAxis(solid.half_size, face.axis);
  face.is_valid = true;
  face.normal_sign = is_high_side ? -1 : 1;
  face.plane = is_high_side ? centre + half : centre - half;
  return face;
}

// The candidate face number `face_number` of a flat solid (one face), a plate (the sides on its normal's side and
// against it) or a cylinder (its two flat ends): faces perpendicular to the own z axis when it lies along a world axis.
FLUIDITY_CPU_AND_GPU inline SolidFacePlane FindAxisAlignedFacePlane(const contact::Solid& solid, int face_number) {
  SolidFacePlane face;
  const contact::SolidPose& pose = solid.pose_at_step_start;
  const WorldAxisOfColumn normal = FindWorldAxisOfColumn(ReadAxesColumn(pose.axes, 2));
  if (!normal.is_aligned) {
    return face;
  }
  const double middle = math::ComputeAlongAxis(pose.origin, normal.axis);
  const int side = face_number == 0 ? 1 : -1;
  face.is_valid = true;
  face.axis = normal.axis;
  if (solid.shape == contact::SolidShape::kFlatSolid) {
    face.normal_sign = normal.sign;
    face.plane = middle;
    return face;
  }
  face.normal_sign = side * normal.sign;
  face.plane = middle + (side * normal.sign * solid.half_size.z);
  if (solid.shape == contact::SolidShape::kCylinder) {
    face.is_cylinder_cap = true;
    face.disk_centre = pose.origin;
    face.radius = solid.half_size.x;
  }
  return face;
}

// The candidate face number `face_number` of a box (2 x its own axis number, + 1 for the low side): needs all three
// own axes along world axes.
FLUIDITY_CPU_AND_GPU inline SolidFacePlane FindBoxFacePlane(const contact::Solid& solid, int face_number) {
  SolidFacePlane face;
  const contact::SolidPose& pose = solid.pose_at_step_start;
  for (int own = 0; own < 3; ++own) {
    const WorldAxisOfColumn world = FindWorldAxisOfColumn(ReadAxesColumn(pose.axes, own));
    if (!world.is_aligned) {
      return SolidFacePlane{};
    }
    const double centre = math::ComputeAlongAxis(pose.origin, world.axis);
    const double half = ReadHalfSize(solid.half_size, own);
    face.low[static_cast<int>(world.axis)] = centre - half;
    face.high[static_cast<int>(world.axis)] = centre + half;
  }
  const int own_axis_number = face_number / 2;
  const WorldAxisOfColumn world = FindWorldAxisOfColumn(ReadAxesColumn(pose.axes, own_axis_number));
  const int side = face_number % 2 == 0 ? 1 : -1;
  face.is_valid = true;
  face.axis = world.axis;
  face.normal_sign = side * world.sign;
  face.plane = math::ComputeAlongAxis(pose.origin, world.axis)
      + (side * world.sign * ReadHalfSize(solid.half_size, own_axis_number));
  return face;
}

// The candidate face number `face_number` of `solid`, in world axes: is_valid false when it has none.
FLUIDITY_CPU_AND_GPU inline SolidFacePlane FindSolidFacePlane(const contact::Solid& solid, int face_number) {
  switch (solid.shape) {
    case contact::SolidShape::kDomainBox:
      return FindDomainBoxFacePlane(solid, face_number);
    case contact::SolidShape::kBox:
      return FindBoxFacePlane(solid, face_number);
    case contact::SolidShape::kFlatSolid:
    case contact::SolidShape::kPlate:
    case contact::SolidShape::kCylinder:
      return FindAxisAlignedFacePlane(solid, face_number);
    case contact::SolidShape::kSphere:
      break;
  }
  return SolidFacePlane{};
}

// Whether `point_q` lies on the extent of `face` on the two axes across its own, each widened by `widening` (m); for a
// cylinder end, within radius + widening of the cylinder's axis.
FLUIDITY_CPU_AND_GPU inline bool
ComputeIsInsideSolidFaceExtent(const SolidFacePlane& face, Vec3 point_q, double widening) {
  if (face.is_cylinder_cap) {
    double squared_distance = 0;
    for (int axis_number = 0; axis_number < 3; ++axis_number) {
      const auto axis = static_cast<Axis>(axis_number);
      if (axis != face.axis) {
        const double offset = math::ComputeAlongAxis(point_q, axis) - math::ComputeAlongAxis(face.disk_centre, axis);
        squared_distance += offset * offset;
      }
    }
    return math::Sqrt(squared_distance) <= face.radius + widening;
  }
  for (int axis_number = 0; axis_number < 3; ++axis_number) {
    if (axis_number == static_cast<int>(face.axis)) {
      continue;
    }
    const double coordinate = math::ComputeAlongAxis(point_q, static_cast<Axis>(axis_number));
    if (coordinate < face.low[axis_number] - widening || coordinate > face.high[axis_number] + widening) {
      return false;
    }
  }
  return true;
}

// Finds the solid of rule (a): the lowest solid index with a face perpendicular to `along_axis`, whose out-of-solid
// normal is `normal_sign` along it, whose plane lies within kSolidPlaneTolerance x cell_width of `point_q` and whose
// extent holds `point_q`, widened by the same tolerance. -1 when no solid has one.
FLUIDITY_CPU_AND_GPU inline int
FindStickSolid(const EdgeShearInputs& inputs, Axis along_axis, int normal_sign, Vec3 point_q, double cell_width) {
  const double tolerance_length = kSolidPlaneTolerance * cell_width;
  for (int solid_index = 0; solid_index < inputs.solid_count; ++solid_index) {
    const contact::Solid& solid = inputs.solids[solid_index];
    const int face_count = ComputeSolidFacePlaneCount(solid);
    for (int face_number = 0; face_number < face_count; ++face_number) {
      const SolidFacePlane face = FindSolidFacePlane(solid, face_number);
      if (!face.is_valid || face.axis != along_axis || face.normal_sign != normal_sign) {
        continue;
      }
      const bool is_on_plane = math::Abs(face.plane - math::ComputeAlongAxis(point_q, along_axis)) <= tolerance_length;
      if (is_on_plane && ComputeIsInsideSolidFaceExtent(face, point_q, tolerance_length)) {
        return solid_index;
      }
    }
  }
  return -1;
}

// The axis of the plane of an edge that is neither `first_axis` nor `second_axis`: the axis the edge runs along.
FLUIDITY_CPU_AND_GPU inline Axis FindEdgeAxis(Axis first_axis, Axis second_axis) {
  for (int axis_number = 0; axis_number < 3; ++axis_number) {
    const auto axis = static_cast<Axis>(axis_number);
    if (axis != first_axis && axis != second_axis) {
      return axis;
    }
  }
  return first_axis;
}

// The edge of an axis pair at one corner of a cell, with the four cells around it numbered cell_number = bit 0 along
// the first axis + 2 x bit 1 along the second axis, 0 the cell on the low side along both axes.
struct EdgeFrame {
  bool is_edge_point = false;  // Same size, built by this cell, positive weight, no cell crossed by a solid.
  Axis first_axis = Axis::kX;
  Axis second_axis = Axis::kY;
  int corner_number = 0;  // 0 to 3 as in Words: the quarter of the cell that built it.
  grid::SizeLevel size_level{};
  grid::CellCoord low_cell{};  // The coordinates of cell number 0.
  double cell_width = 0;  // m.
  Vec3 owner_centre{};  // m, the centre of the cell that built the edge.
  unsigned wet_mask = 0;  // Bit n: cell number n holds liquid at its quarter of the edge.
  double weight = 0;  // kg m2/s: ComputeShearWeight over the four quarters, in cell number order.
  RatePointItemResult item{};  // The failure of a border cell's viscosity (is_edge_point false), else no error.
};

// The cell number `cell_number` of an edge: its coordinates.
FLUIDITY_CPU_AND_GPU inline grid::CellCoord ToEdgeCellCoord(const EdgeFrame& frame, int cell_number) {
  grid::CellCoord coord = frame.low_cell;
  coord = ComputeMovedCoord(coord, frame.first_axis, cell_number % 2);
  return ComputeMovedCoord(coord, frame.second_axis, cell_number / 2);
}

// The liquid volume of a cell at one quarter: the two eighths of the cell on side `first_side` of `first_axis` and
// side `second_side` of `second_axis`, each side 1 for the high side and 0 for the low side.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
FLUIDITY_CPU_AND_GPU inline double ComputeQuarterVolume(
    const pressure::CellEighthGeometry& eighths,
    Axis first_axis,
    Axis second_axis,
    unsigned first_side,
    unsigned second_side
) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  double volume = 0;
  for (unsigned eighth = 0; eighth < 8U; ++eighth) {
    const bool is_in_first_side = ((eighth >> static_cast<unsigned>(first_axis)) & 1U) == first_side;
    const bool is_in_second_side = ((eighth >> static_cast<unsigned>(second_axis)) & 1U) == second_side;
    if (is_in_first_side && is_in_second_side) {
      volume += eighths.filled_volume_in_cell_eighth[eighth];
    }
  }
  return volume;
}

// Whether a solid crosses the cell at `cell`: its open volume share, or the open area share of one of its face pieces,
// lies strictly between kSolidPlaneTolerance and 1 - kSolidPlaneTolerance.
//
// Only the pressure geometry is read, so a near material face that blocks part of its piece crosses the cells it joins,
// whether or not its material_faces entry has a blocking_face_index: the piece's open area share is then strictly
// between 0 and 1. The edge points at those cells are fitted points, and no edge point applies (m2) at such a face. A
// face that blocks all of its piece (open area 0) crosses nothing. This is a choice of the builder, left for the
// project owner to confirm.
FLUIDITY_CPU_AND_GPU inline bool ComputeIsEdgeCellCrossed(const EdgeShearInputs& inputs, grid::CellPlaceIndex cell) {
  const auto is_crossed_share = [](double share) {
    return share > kSolidPlaneTolerance && share < 1.0 - kSolidPlaneTolerance;
  };
  const double cell_width =
      grid::ComputeCellWidth(inputs.tables.frame, grid::ToSizeLevel(inputs.tables, grid::ToCellBlockIndex(cell)));
  const double cell_volume = cell_width * cell_width * cell_width;
  if (is_crossed_share(inputs.geometry.cells[cell.value].open_volume / cell_volume)) {
    return true;
  }
  const grid::CellFacePieces pieces = grid::FindFacePieces(inputs.tables, cell);
  for (int piece = 0; piece < pieces.count; ++piece) {
    const grid::FacePlaceIndex face = pieces.faces[piece];
    const double open_share =
        inputs.geometry.face_pieces[face.value].open_area / grid::ComputeFaceArea(inputs.tables, face);
    if (is_crossed_share(open_share)) {
      return true;
    }
  }
  return false;
}

// Gives the viscosity of the active cell at `place` (Pa s) as an edge shear point reads it.
//
// Method: a place in the range [first_place, end_place) reads cell_viscosity, which the builder wrote for it. A border
//   cell, outside the range, takes the rule of the builder's step 3 from the read-only cell amounts, so its value is
//   the one a build over every block gives, whatever cell_viscosity holds there: 0 without liquid (filled_volume not
//   above 0), else ComputeCellViscosity, the one-ring rule included. Nothing is written.
// Fails: as ComputeCellViscosity, with the border cell as item.cell_place.
FLUIDITY_CPU_AND_GPU inline CellViscosityResult
FindEdgeCellViscosity(const EdgeShearInputs& inputs, grid::CellPlaceIndex place) {
  if (place.value >= inputs.first_place && place.value < inputs.end_place) {
    return {.viscosity = inputs.cell_viscosity[place.value]};
  }
  if (!(inputs.geometry.cells[place.value].filled_volume > 0.0)) {
    return {};
  }
  CellViscosityResult result = ComputeCellViscosity(inputs.tables, place, inputs.amounts);
  if (result.item.error != ViscosityError::kNone) {
    result.item.cell_place = place.value;
  }
  return result;
}

// Finds the edge of the axis pair (`first_axis`, `second_axis`, the lower axis first) at corner `corner_number` of the
// active cell at `cell`, and says whether it is an edge shear point that `cell` builds.
//
// Method: the four cells around the edge are one size (FindCellsAroundEdge), `cell` has the lowest CellId of those
//   that exist, the weight ComputeShearWeight of the four quarters is above 0, and no cell at the edge is crossed by a
//   solid. A cell the grid does not have holds nothing. Otherwise is_edge_point is false. The viscosity of each cell is
//   FindEdgeCellViscosity; when a border cell's viscosity fails, is_edge_point is false and `item` holds the failure.
// Requires: `cell` is an active place of the tables; the axes differ; corner_number is 0 to 3.
FLUIDITY_CPU_AND_GPU inline EdgeFrame FindEdgeFrame(
    const EdgeShearInputs& inputs,
    grid::CellPlaceIndex cell,
    Axis first_axis,
    Axis second_axis,
    int corner_number
) {
  EdgeFrame frame;
  frame.first_axis = first_axis;
  frame.second_axis = second_axis;
  frame.corner_number = corner_number;
  const grid::CellsAroundEdge around =
      grid::FindCellsAroundEdge(inputs.tables, cell, first_axis, second_axis, corner_number);
  if (!around.is_same_size) {
    return frame;
  }
  const grid::CellId owner_id = grid::ToCellId(inputs.tables, cell);
  frame.size_level = grid::ToSizeLevel(owner_id);
  const bool is_first_high = corner_number % 2 == 1;
  const bool is_second_high = corner_number / 2 == 1;
  // The owner lies on the low side of the edge along an axis when the edge is on its high side.
  frame.low_cell = ComputeMovedCoord(grid::ToCellCoord(owner_id), first_axis, is_first_high ? 0 : -1);
  frame.low_cell = ComputeMovedCoord(frame.low_cell, second_axis, is_second_high ? 0 : -1);
  grid::CellPlaceIndex places[4];  // NOLINT(modernize-avoid-c-arrays)
  double volumes[4] = {0, 0, 0, 0};  // NOLINT(modernize-avoid-c-arrays)
  double viscosities[4] = {0, 0, 0, 0};  // NOLINT(modernize-avoid-c-arrays)
  for (int cell_number = 0; cell_number < 4; ++cell_number) {
    const grid::CellCoord coord = ToEdgeCellCoord(frame, cell_number);
    places[cell_number] = FindActiveCellAtCoord(inputs.tables, frame.size_level, coord);
    if (places[cell_number].value == grid::kNoIndex) {
      continue;
    }
    if (grid::ToCellId(frame.size_level, coord).value < owner_id.value) {
      return frame;  // Another cell builds this edge.
    }
    const unsigned first_side = cell_number % 2 == 0 ? 1U : 0U;
    const unsigned second_side = cell_number / 2 == 0 ? 1U : 0U;
    volumes[cell_number] = ComputeQuarterVolume(
        inputs.geometry.cell_eighths[places[cell_number].value],
        first_axis,
        second_axis,
        first_side,
        second_side
    );
    const CellViscosityResult cell_viscosity = FindEdgeCellViscosity(inputs, places[cell_number]);
    if (cell_viscosity.item.error != ViscosityError::kNone) {
      frame.item = cell_viscosity.item;
      return frame;
    }
    viscosities[cell_number] = cell_viscosity.viscosity;
    if (volumes[cell_number] > 0.0) {
      frame.wet_mask |= 1U << static_cast<unsigned>(cell_number);
    }
  }
  frame.weight = ComputeShearWeight(volumes, viscosities);
  if (!(frame.weight > 0.0)) {
    return frame;
  }
  for (const grid::CellPlaceIndex place : places) {
    if (place.value != grid::kNoIndex && ComputeIsEdgeCellCrossed(inputs, place)) {
      return frame;
    }
  }
  frame.cell_width = grid::ComputeCellWidth(inputs.tables.frame, frame.size_level);
  frame.owner_centre = grid::ComputeCellCenter(inputs.tables, cell);
  frame.is_edge_point = true;
  return frame;
}

// Whether the face of `axis` whose high cell is at `high_coord` is an open connection: the face piece exists, has an
// open area above 0 or is a blocking material face, and both cells it joins hold liquid (filled_volume above 0, a
// surface cell whose centre lies in air included).
//
// A blocking material face (a material_faces entry with a blocking_face_index) is a connection although its open area
// is 0, a departure from the open-connection rule for solids: the liquid beside it sticks to the material, which
// carries it along (the near face unknown), so the wet quarters on its two sides are one body of liquid. Without
// this, a fully blocked face between two wet cells would leave the wet quarters of an edge unconnected and the edge
// would fail kLiquidAtEdgeNotConnected. This is a choice of the builder, left for the project owner to confirm.
//
// The clause is read wherever a connection is: the connection of an edge's wet quarters and, through the same
// function, the pair search of rule (b), which walks from cell to cell across connections. A near face whose entry has
// no blocking_face_index (kNoBlockingFace) is not a blocking face: with open area 0 it is not a connection.
FLUIDITY_CPU_AND_GPU inline bool ComputeIsOpenConnection(
    const EdgeShearInputs& inputs,
    Axis axis,
    grid::SizeLevel size_level,
    grid::CellCoord high_coord
) {
  const grid::FacePlaceIndex face = FindFaceAtCoord(inputs.tables, axis, size_level, high_coord);
  if (face.value == grid::kNoIndex) {
    return false;
  }
  const bool is_open = inputs.geometry.face_pieces[face.value].open_area > 0.0;
  const int material_entry = FindMaterialFaceEntry(inputs.records, face);
  const bool is_blocking_material =
      material_entry >= 0 && inputs.records.material_faces[material_entry].blocking_face_index != kNoBlockingFace;
  if (!is_open && !is_blocking_material) {
    return false;
  }
  const grid::CellCoord low_coord = ComputeMovedCoord(high_coord, axis, -1);
  const grid::CellPlaceIndex low_place = grid::FindCellPlace(inputs.tables, grid::ToCellId(size_level, low_coord));
  const grid::CellPlaceIndex high_place = grid::FindCellPlace(inputs.tables, grid::ToCellId(size_level, high_coord));
  return low_place.value != grid::kNoIndex && inputs.geometry.cells[low_place.value].filled_volume > 0.0
      && high_place.value != grid::kNoIndex && inputs.geometry.cells[high_place.value].filled_volume > 0.0;
}

// Whether the wet quarters around the edge connect through open connections: two wet quarters that are neighbours along
// an axis are joined when the face between their cells is an open connection, and joining from the lowest wet quarter
// reaches every wet quarter in at most three passes. Zero or one wet quarter is connected.
FLUIDITY_CPU_AND_GPU inline bool ComputeIsEdgeConnected(const EdgeShearInputs& inputs, const EdgeFrame& frame) {
  // Each joint: the two cells it joins (a mask), the axis of the face between them and the cell on that face's high
  // side.
  const unsigned pair_masks[4] = {0b0011U, 0b1100U, 0b0101U, 0b1010U};  // NOLINT(modernize-avoid-c-arrays)
  const int high_cell_numbers[4] = {1, 3, 2, 3};  // NOLINT(modernize-avoid-c-arrays)
  unsigned connections[4] = {0, 0, 0, 0};  // NOLINT(modernize-avoid-c-arrays)
  for (int joint = 0; joint < 4; ++joint) {
    const bool is_across_first = joint < 2;
    const Axis face_axis = is_across_first ? frame.first_axis : frame.second_axis;
    const bool is_both_wet = (frame.wet_mask & pair_masks[joint]) == pair_masks[joint];
    if (is_both_wet
        && ComputeIsOpenConnection(
            inputs,
            face_axis,
            frame.size_level,
            ToEdgeCellCoord(frame, high_cell_numbers[joint])
        )) {
      connections[joint] = pair_masks[joint];
    }
  }
  unsigned reached = frame.wet_mask & (0U - frame.wet_mask);
  for (int pass = 0; pass < 3 && reached != frame.wet_mask; ++pass) {
    for (const unsigned connection : connections) {
      if ((reached & connection) != 0U) {
        reached |= connection;
      }
    }
  }
  return reached == frame.wet_mask;
}

// What one derivative of an edge found. The derivative is of the velocity component along `derivative_axis`, along the
// other axis of the plane of the edge: the pair is the two faces of `derivative_axis` a cell width apart.
struct EdgeDerivativeResult {
  EdgeFaceClass face_class[2] = {EdgeFaceClass::kSolved, EdgeFaceClass::kSolved};  // NOLINT: lower face, upper face.
  grid::FacePlaceIndex nominal_faces[2] = {{.value = grid::kNoIndex}, {.value = grid::kNoIndex}};  // NOLINT
  // The position in the solids of rule (a)'s solid, or -1: rule (b), no solid on the plane, or both faces read.
  int solid_index = -1;
  double stick_distance = 0;  // m: h / 2 for rule (a), else 0.
  // 1/m, on the read face: -/+ 0.5 / sqrt(d (d + lambda)), minus when the read face is the lower one. 0 for no solid.
  double coefficient = 0;
  Vec3 velocity{};  // m/s, world: the solid's at Q (rule (a)), else 0.
  // The index in material_faces of the near face the stick of (m2) reads, else -1. Then solid_index is -1, the
  // stick_distance is h / 2 and the coefficient is -/+ 0.5 / d = -/+ 1 / h on the read face, with the opposite one on
  // the near face's unknown w.
  int material_entry = -1;
  Vec3 point_q{};  // m, world: the point Q of rule (a), the middle of the pair on its plane; set with solid_index.
  // The pair of rule (b), lower face first; kNoIndex both when there is none or the result is not rule (b).
  grid::FacePlaceIndex replacement_faces[2] = {{.value = grid::kNoIndex}, {.value = grid::kNoIndex}};  // NOLINT
};

// The squared distance, in cells, between the cells `cell` and `nominal_cell`.
FLUIDITY_CPU_AND_GPU inline std::int64_t ComputeSquaredCellOffset(grid::CellCoord cell, grid::CellCoord nominal_cell) {
  const std::int64_t offset_x = std::int64_t{cell.x} - nominal_cell.x;
  const std::int64_t offset_y = std::int64_t{cell.y} - nominal_cell.y;
  const std::int64_t offset_z = std::int64_t{cell.z} - nominal_cell.z;
  return (offset_x * offset_x) + (offset_y * offset_y) + (offset_z * offset_z);
}

// The best pair of rule (b) found so far: its squared offset and whether any was found.
struct ReplacementPairSearch {
  bool is_found = false;
  std::int64_t best_offset = 0;
};

// Offers the two candidate pairs whose lower face has its high cell at `low_cell` (and the upper face at `high_cell`),
// or one cell further along `derivative_axis`, to `search`: a pair whose faces are both read and that is nearer to
// `nominal_lower_cell`, or as near with a lower face place, replaces the best so far in `search` and `result`.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
FLUIDITY_CPU_AND_GPU inline void ApplyBetterReplacementPair(
    const EdgeShearInputs& inputs,
    const EdgeFrame& frame,
    Axis derivative_axis,
    grid::CellCoord low_cell,
    grid::CellCoord high_cell,
    grid::CellCoord nominal_lower_cell,
    ReplacementPairSearch& search,
    EdgeDerivativeResult& result
) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  for (int derivative_shift = 0; derivative_shift <= 1; ++derivative_shift) {
    const grid::CellCoord lower_cell = ComputeMovedCoord(low_cell, derivative_axis, derivative_shift);
    const grid::CellCoord upper_cell = ComputeMovedCoord(high_cell, derivative_axis, derivative_shift);
    const grid::FacePlaceIndex lower_face =
        FindFaceAtCoord(inputs.tables, derivative_axis, frame.size_level, lower_cell);
    const grid::FacePlaceIndex upper_face =
        FindFaceAtCoord(inputs.tables, derivative_axis, frame.size_level, upper_cell);
    const bool is_every_face_read = ComputeIsEdgeFaceRead(ComputeEdgeFaceClass(inputs, lower_face, frame.cell_width))
        && ComputeIsEdgeFaceRead(ComputeEdgeFaceClass(inputs, upper_face, frame.cell_width));
    if (!is_every_face_read) {
      continue;
    }
    const std::int64_t offset = ComputeSquaredCellOffset(lower_cell, nominal_lower_cell);
    const bool is_better = !search.is_found || offset < search.best_offset
        || (offset == search.best_offset && lower_face.value < result.replacement_faces[0].value);
    if (is_better) {
      search.is_found = true;
      search.best_offset = offset;
      result.replacement_faces[0] = lower_face;
      result.replacement_faces[1] = upper_face;
    }
  }
}

// Finds the pair of rule (b) for the derivative of the velocity along `derivative_axis`, differentiated along
// `along_axis`: the candidate pair of read faces with the smallest squared offset of its lower face's cell from the
// nominal pair's, ties by the lower face place of its lower face. A candidate is made from each wet cell around the
// edge and each side of it along `along_axis`: the neighbour must be an active cell of the same size and share an open
// connection with it; the pair is then the faces of `derivative_axis` at the two cells, or at the two cells one further
// along `derivative_axis`. Writes the two faces, lower first, to `result` and returns true; false when no candidate
// has both faces read.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
FLUIDITY_CPU_AND_GPU inline bool FindReplacementPair(
    const EdgeShearInputs& inputs,
    const EdgeFrame& frame,
    Axis derivative_axis,
    Axis along_axis,
    grid::CellCoord nominal_lower_cell,
    EdgeDerivativeResult& result
) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  ReplacementPairSearch search;
  for (int cell_number = 0; cell_number < 4; ++cell_number) {
    if ((frame.wet_mask & (1U << static_cast<unsigned>(cell_number))) == 0U) {
      continue;
    }
    const grid::CellCoord wet_cell = ToEdgeCellCoord(frame, cell_number);
    for (int side = -1; side <= 1; side += 2) {
      const grid::CellCoord neighbour = ComputeMovedCoord(wet_cell, along_axis, side);
      if (FindActiveCellAtCoord(inputs.tables, frame.size_level, neighbour).value == grid::kNoIndex) {
        continue;
      }
      const grid::CellCoord low_cell = side > 0 ? wet_cell : neighbour;
      const grid::CellCoord high_cell = side > 0 ? neighbour : wet_cell;
      if (!ComputeIsOpenConnection(inputs, along_axis, frame.size_level, high_cell)) {
        continue;
      }
      ApplyBetterReplacementPair(
          inputs,
          frame,
          derivative_axis,
          low_cell,
          high_cell,
          nominal_lower_cell,
          search,
          result
      );
    }
  }
  return search.is_found;
}

// Whether `result` is a derivative with no usable pair of faces: some face of the nominal pair is missing, no solid
// of rule (a) stands in for it, no near material face is stuck to (m2) and rule (b) found no replacement pair.
FLUIDITY_CPU_AND_GPU inline bool ComputeHasNoFacePair(const EdgeDerivativeResult& result) {
  const bool is_nominal_pair_read =
      ComputeIsEdgeFaceRead(result.face_class[0]) && ComputeIsEdgeFaceRead(result.face_class[1]);
  return !is_nominal_pair_read && result.solid_index < 0 && result.material_entry < 0
      && result.replacement_faces[0].value == grid::kNoIndex;
}

// The point Q (m, world) of the edge `frame`: the corner of the owner cell's centre moved half a cell width along
// `derivative_axis` and along `along_axis`, toward the corner the point sits at.
FLUIDITY_CPU_AND_GPU inline Vec3 FindStickPointQ(const EdgeFrame& frame, Axis derivative_axis, Axis along_axis) {
  const bool is_derivative_high =
      derivative_axis == frame.first_axis ? frame.corner_number % 2 == 1 : frame.corner_number / 2 == 1;
  const bool is_along_high =
      along_axis == frame.first_axis ? frame.corner_number % 2 == 1 : frame.corner_number / 2 == 1;
  const double derivative_offset = is_derivative_high ? 0.5 * frame.cell_width : -0.5 * frame.cell_width;
  const double along_offset = is_along_high ? 0.5 * frame.cell_width : -0.5 * frame.cell_width;
  const Vec3 moved_along_derivative = ComputeWithCoordAlongAxis(
      frame.owner_centre,
      derivative_axis,
      math::ComputeAlongAxis(frame.owner_centre, derivative_axis) + derivative_offset
  );
  return ComputeWithCoordAlongAxis(
      moved_along_derivative,
      along_axis,
      math::ComputeAlongAxis(frame.owner_centre, along_axis) + along_offset
  );
}

// Computes the class of each face of the pair, and the solid, distance, coefficient and velocity of rule (a) or the
// replacement pair of rule (b), for the derivative of the velocity component along `derivative_axis` at `frame`.
//
// Method: the nominal pair is the two faces of `derivative_axis` on the plane across the edge, a cell width apart
//   along the other axis of the plane of the edge, `along_axis`; its midpoint Q is on the plane between them, at the
//   owner's centre along the edge. Both faces read: the nominal pair stands. Both missing: rule (b). One missing: rule
//   (a) with the solid that has a face on the plane through Q whose normal points from the missing face to the read
//   one, at d = h / 2; with no such solid, rule (b). A derivative with no pair of rule (b) keeps its classes,
//   solid_index -1 and kNoIndex replacement faces (ComputeHasNoFacePair), and BuildEdgeShearPoint then makes no point
//   for the edge.
// Requires: `frame` is an edge point (FindEdgeFrame) whose wet quarters connect (ComputeIsEdgeConnected);
//   `derivative_axis` is one of the two axes of the plane of the edge.
FLUIDITY_CPU_AND_GPU inline EdgeDerivativeResult
ComputeEdgeDerivative(const EdgeShearInputs& inputs, const EdgeFrame& frame, Axis derivative_axis) {
  EdgeDerivativeResult result;
  const Axis along_axis = derivative_axis == frame.first_axis ? frame.second_axis : frame.first_axis;
  // The faces of the pair are the faces of `derivative_axis` just above cell number 0 along it, at cell number 0's
  // coordinate along `along_axis` and one cell further.
  const grid::CellCoord lower_cell = ComputeMovedCoord(frame.low_cell, derivative_axis, 1);
  const grid::CellCoord upper_cell = ComputeMovedCoord(lower_cell, along_axis, 1);
  result.nominal_faces[0] = FindFaceAtCoord(inputs.tables, derivative_axis, frame.size_level, lower_cell);
  result.nominal_faces[1] = FindFaceAtCoord(inputs.tables, derivative_axis, frame.size_level, upper_cell);
  result.face_class[0] = ComputeEdgeFaceClass(inputs, result.nominal_faces[0], frame.cell_width);
  result.face_class[1] = ComputeEdgeFaceClass(inputs, result.nominal_faces[1], frame.cell_width);
  const bool is_lower_read = ComputeIsEdgeFaceRead(result.face_class[0]);
  const bool is_upper_read = ComputeIsEdgeFaceRead(result.face_class[1]);
  if (is_lower_read && is_upper_read) {
    return result;
  }
  if (is_lower_read || is_upper_read) {
    const int sign = is_upper_read ? 1 : -1;
    const Vec3 point_q = FindStickPointQ(frame, derivative_axis, along_axis);
    const EdgeFaceClass missing_class = result.face_class[is_upper_read ? 0 : 1];
    const double stick_distance = 0.5 * frame.cell_width;
    if (missing_class == EdgeFaceClass::kMissingNearMaterial) {
      // (m2): the material's surface is on the face plane between the point and the near face, at d = h / 2.
      const grid::FacePlaceIndex near_face = result.nominal_faces[is_upper_read ? 0 : 1];
      result.material_entry = FindMaterialFaceEntry(inputs.records, near_face);
      result.stick_distance = stick_distance;
      result.coefficient = sign * 0.5 / stick_distance;
      return result;
    }
    const int solid_index = FindStickSolid(inputs, along_axis, sign, point_q, frame.cell_width);
    if (solid_index >= 0) {
      const contact::Solid& solid = inputs.solids[solid_index];
      const bool is_free = FindFreeSolidEntry(inputs.records, solid_index) >= 0;
      const double slip_length =
          (inputs.solid_slip_length != nullptr && !is_free) ? inputs.solid_slip_length[solid_index] : 0.0;
      result.solid_index = solid_index;
      result.stick_distance = stick_distance;
      result.coefficient = sign * 0.5 / math::Sqrt(stick_distance * (stick_distance + slip_length));
      result.velocity = contact::ComputeSolidVelocity(solid, solid.pose_at_step_start, point_q);
      result.point_q = point_q;
      return result;
    }
  }
  FindReplacementPair(inputs, frame, derivative_axis, along_axis, lower_cell, result);
  return result;
}

// The most coefficients one edge shear point holds: two derivatives with two faces each.
inline constexpr int kMaxEdgeShearCoefficients = 4;

// The doubles of the solid coefficient R of one rate point: the coefficients of V (3), then of Omega (3).
inline constexpr int kSolidCoefficientCount = 6;

// The solid a rate point stores beside it: the solid index, or -1 for none, and the six coefficients R of its velocity
// at the point's places, plain (without the scale sqrt(step duration x weight)), 1/m.
struct PointSolid {
  std::int32_t solid_index = -1;
  double coefficients[kSolidCoefficientCount]{};  // NOLINT(modernize-avoid-c-arrays)
};

// The solid terms a rate point gathers before it stores the one of the lowest solid index: at most two solids (the two
// derivatives of an edge point may stick to two different solids; a fitted point has one solid point).
struct SolidTermSet {
  PointSolid terms[2]{};  // NOLINT(modernize-avoid-c-arrays)
  int count = 0;
  // True when a term for a third distinct solid came: a point stores two at most, so the third is lost and the point
  // is not to be made (the caller fails with kInternalFault). Nothing in the geometry gives it today: two derivatives
  // read two solids at most, and a fitted point has one solid point.
  bool is_over_full = false;
};

// The origin (m, world) the solid `solid_index` of the inputs turns about: the centre of mass at the start of the
// step for a free solid, the pose origin at the start of the step for any other.
FLUIDITY_CPU_AND_GPU inline Vec3 FindSolidOrigin(const EdgeShearInputs& inputs, int solid_index) {
  const int free_entry = FindFreeSolidEntry(inputs.records, solid_index);
  if (free_entry >= 0) {
    return inputs.records.free_solids[free_entry].origin_at_start;
  }
  return inputs.solids[solid_index].pose_at_step_start.origin;
}

// Adds to `terms` the part of a rate point that stands on the velocity of the solid `solid_index` along `axis` at the
// point `point` (m, world), with `coefficient_on_solid` (1/m; minus the coefficient on the liquid face in rule (a)).
//
// Method: the solid's velocity along `axis` at `point` is e_axis . V + ((point - origin) x e_axis) . Omega, so the
//   term adds coefficient_on_solid x e_axis to the coefficients of V and coefficient_on_solid x ((point - origin) x
//   e_axis) to those of Omega: the torque arm runs from the origin of the solid to `point`, not to the face's centre. A
//   solid that is not free also adds coefficient_on_solid x `velocity_along_axis` to `rate_from_solids`, its known
//   velocity; a free solid's velocity is an unknown, so nothing is added for it here (ApplyFinalSolidTerms).
// NOLINTBEGIN(bugprone-easily-swappable-parameters): the index, the coefficient and the velocity differ in meaning.
FLUIDITY_CPU_AND_GPU inline void ApplySolidTerm(
    const EdgeShearInputs& inputs,
    int solid_index,
    double coefficient_on_solid,
    Axis axis,
    Vec3 point,
    double velocity_along_axis,
    SolidTermSet& terms,
    double& rate_from_solids
) {
  int unknown = -1;
  for (int candidate = 0; candidate < terms.count; ++candidate) {
    if (terms.terms[candidate].solid_index == solid_index) {
      unknown = candidate;
    }
  }
  if (unknown < 0) {
    if (terms.count >= 2) {
      terms.is_over_full = true;
      return;
    }
    unknown = terms.count;
    terms.terms[unknown].solid_index = solid_index;
    ++terms.count;
  }
  const Vec3 arm = point - FindSolidOrigin(inputs, solid_index);
  Vec3 turning_arm{};  // arm x e_axis
  if (axis == Axis::kX) {
    turning_arm = {.x = 0.0, .y = arm.z, .z = -arm.y};
  } else if (axis == Axis::kY) {
    turning_arm = {.x = -arm.z, .y = 0.0, .z = arm.x};
  } else {
    turning_arm = {.x = arm.y, .y = -arm.x, .z = 0.0};
  }
  double* values = terms.terms[unknown].coefficients;
  values[static_cast<int>(axis)] += coefficient_on_solid;
  values[3] += coefficient_on_solid * turning_arm.x;
  values[4] += coefficient_on_solid * turning_arm.y;
  values[5] += coefficient_on_solid * turning_arm.z;
  if (FindFreeSolidEntry(inputs.records, solid_index) < 0) {
    rate_from_solids += coefficient_on_solid * velocity_along_axis;
  }
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// Whether all six coefficients R of `solid` are exactly 0.
FLUIDITY_CPU_AND_GPU inline bool ComputeIsEveryCoefficientZero(const PointSolid& solid) {
  // A device function cannot call std::ranges::all_of.
  // NOLINTNEXTLINE(readability-use-anyofallof)
  for (const double coefficient : solid.coefficients) {
    if (coefficient != 0.0) {
      return false;
    }
  }
  return true;
}

// Chooses the solid a rate point stores and folds the others into `rate_from_solids`: the stored solid is the lowest
// solid index of `terms` that has a coefficient other than 0, with its coefficients R; each other solid's term
// stays in rate_from_solids, a fixed or driven one already there at its velocity, a free one added here at its motion
// before pressure, R . xi_before.
FLUIDITY_CPU_AND_GPU inline PointSolid
ApplyFinalSolidTerms(const EdgeShearInputs& inputs, const SolidTermSet& terms, double& rate_from_solids) {
  PointSolid stored;
  if (terms.count == 0) {
    return stored;
  }
  int stored_unknown = (terms.count == 2 && terms.terms[1].solid_index < terms.terms[0].solid_index) ? 1 : 0;
  // A solid whose six coefficients are all zero (the domain box at slip length +infinity: no stick term) has nothing to
  // push, so it does not keep the point from the other solid, which is stored instead.
  if (terms.count == 2 && ComputeIsEveryCoefficientZero(terms.terms[stored_unknown])
      && !ComputeIsEveryCoefficientZero(terms.terms[1 - stored_unknown])) {
    stored_unknown = 1 - stored_unknown;
  }
  stored = terms.terms[stored_unknown];
  for (int unknown = 0; unknown < terms.count; ++unknown) {
    if (unknown == stored_unknown) {
      continue;
    }
    const int free_entry = FindFreeSolidEntry(inputs.records, terms.terms[unknown].solid_index);
    if (free_entry < 0) {
      continue;
    }
    const double* motion = inputs.records.free_solid_motion_before_pressure
        + (static_cast<std::ptrdiff_t>(kSolidCoefficientCount) * free_entry);
    double rate = 0.0;
    for (int value = 0; value < kSolidCoefficientCount; ++value) {
      rate += terms.terms[unknown].coefficients[value] * motion[value];
    }
    rate_from_solids += rate;
  }
  return stored;
}

// ---- Stretch points ----

// Counts the coefficients the three stretch points of the active cell at `cell` hold: one for each of its face pieces
// with an open area above 0, on every side, and one for each blocking set that holds one of its pieces
// (ComputeBlockingMaterialEntryCount), the coefficient on that set's unknown w. Any other piece is blocked and adds
// none.
//
// Example: a cell with all six sides open as one piece each: 6. The same cell with its high x side blocked: 5. The
//   same cell with its high x side closed by a blocking near face: 6 again; closed by two blocking sets: 7.
// Requires: `cell` is an active place of inputs.tables; inputs.geometry covers the cell's face places.
FLUIDITY_CPU_AND_GPU inline std::int32_t
ComputeStretchCoefficientCount(const EdgeShearInputs& inputs, grid::CellPlaceIndex cell) {
  const grid::CellFacePieces pieces = grid::FindFacePieces(inputs.tables, cell);
  std::int32_t coefficient_count = 0;
  for (int piece = 0; piece < pieces.count; ++piece) {
    const grid::FacePlaceIndex face = pieces.faces[piece];
    if (inputs.geometry.face_pieces[face.value].open_area > 0.0) {
      ++coefficient_count;
    }
    coefficient_count += ComputeBlockingMaterialEntryCount(inputs.records, face);
  }
  return coefficient_count;
}

// What the face pieces of one axis add to a stretch point beyond their coefficients.
struct StretchAxisTerms {
  double rate_from_solids = 0;  // 1/s.
  SolidTermSet free_solid_terms{};
  // The coefficients R of the fixed or driven solids that block the pieces, for the force report only (their known
  // flow is in rate_from_solids). A third solid finds no room and is not reported; is_over_full is not read here.
  SolidTermSet fixed_solid_terms{};
};

// How far from the centre of a face piece the solid that blocks part of it is looked for, in widths of the piece's
// cell (FindBlockingSolidOfPiece).
inline constexpr double kBlockingSolidReach = 1.5;

// Whether `point` (m, world) lies on a closed side of a domain box among inputs.solids (FindDomainBoxFacePlane), within
// kSolidPlaneTolerance x `cell_width` (m).
FLUIDITY_CPU_AND_GPU inline bool
ComputeIsOnDomainBoxPlane(const EdgeShearInputs& inputs, Vec3 point, double cell_width) {
  const double tolerance_length = kSolidPlaneTolerance * cell_width;
  for (int solid_index = 0; solid_index < inputs.solid_count; ++solid_index) {
    const contact::Solid& solid = inputs.solids[solid_index];
    if (solid.shape != contact::SolidShape::kDomainBox) {
      continue;
    }
    for (int face_number = 0; face_number < ComputeSolidFacePlaneCount(solid); ++face_number) {
      const SolidFacePlane side = FindDomainBoxFacePlane(solid, face_number);
      if (side.is_valid && math::Abs(math::ComputeAlongAxis(point, side.axis) - side.plane) <= tolerance_length) {
        return true;
      }
    }
  }
  return false;
}

// The solid that blocks the part of the face piece `face` that is not open, for the stretch point's stored R: of the
// solids of a finite slip length (a solid_slip_length of +infinity, free slip, is left out, and a null array means 0
// for every solid) other than a domain box, the one whose ComputeDistanceToSolid from the piece's centre at its start
// pose is the smallest and at most kBlockingSolidReach x `cell_width` (m), the lowest solid index on a tie. -1 when
// none is in reach, and for a piece whose centre lies on a closed side of a domain box (ComputeIsOnDomainBoxPlane): the
// domain box blocks it, and a solid near such a piece is not what blocks it.
// Example: an X piece whose centre lies 0.4 of a cell width outside a fixed box, the domain box's closed sides 3 widths
//   away: the box.
FLUIDITY_CPU_AND_GPU inline int
FindBlockingSolidOfPiece(const EdgeShearInputs& inputs, grid::FacePlaceIndex face, double cell_width) {
  const Vec3 centre = grid::ComputeFacePosition(inputs.tables, face);
  if (ComputeIsOnDomainBoxPlane(inputs, centre, cell_width)) {
    return -1;
  }
  const double reach = kBlockingSolidReach * cell_width;
  int nearest_solid_index = -1;
  double nearest_distance = 0.0;
  for (int solid_index = 0; solid_index < inputs.solid_count; ++solid_index) {
    const contact::Solid& solid = inputs.solids[solid_index];
    if (solid.shape == contact::SolidShape::kDomainBox) {
      continue;
    }
    const double slip_length = inputs.solid_slip_length == nullptr ? 0.0 : inputs.solid_slip_length[solid_index];
    if (!math::IsFinite(slip_length)) {
      continue;
    }
    const double distance = contact::ComputeDistanceToSolid(solid, solid.pose_at_step_start, centre).distance;
    const bool is_in_reach = distance <= reach;
    const bool is_nearer = nearest_solid_index < 0 || distance < nearest_distance;
    if (is_in_reach && is_nearer) {
      nearest_solid_index = solid_index;
      nearest_distance = distance;
    }
  }
  return nearest_solid_index;
}

// Adds to terms.fixed_solid_terms the coefficients R of the part of the face piece `face` of the active cell at `cell`
// that a fixed or driven solid blocks: sign x blocked_area / open_volume (blocked_area the piece's area less its open
// area) times that solid's velocity along the piece's axis at the piece's centre, with the arm from the solid's origin
// to the centre (ApplySolidTerm). The known flow of that part is already in terms.rate_from_solids, through the piece's
// solid_rate, and is not added again. Adds nothing when the blocked area is at most kSolidPlaneTolerance of the area,
// for a near material face (its blocked part is the material's), and when the blocking solid
// (FindBlockingSolidOfPiece) is none or a free solid.
// Why: the push on a solid, -dt R^T E_s^T W (E x + g), sums the rate points that store it, and a stretch point reads a
//   fixed or driven solid through the blocked flow of its pieces, which carries the viscous normal stress on the
//   solid. Without it a plate tilted by theta reports only the shear point's share of the tangential stress,
//   cos^2(2 theta): a quarter at 30 degrees.
// Requires: the cell's open volume is above 0 and finite.
FLUIDITY_CPU_AND_GPU inline void ApplyFixedSolidStretchTerm(
    const EdgeShearInputs& inputs,
    grid::CellPlaceIndex cell,
    grid::FacePlaceIndex face,
    StretchAxisTerms& terms
) {
  // Step 1: the blocked part of the piece, and the solid that blocks it.
  const grid::GridTables& tables = inputs.tables;
  const double piece_area = grid::ComputeFaceArea(tables, face);
  const double blocked_area = piece_area - inputs.geometry.face_pieces[face.value].open_area;
  const bool has_blocked_part = blocked_area > kSolidPlaneTolerance * piece_area;
  if (!has_blocked_part || FindMaterialFaceEntry(inputs.records, face) >= 0) {
    return;
  }
  const double cell_width =
      grid::ComputeCellWidth(tables.frame, grid::ToSizeLevel(tables, grid::ToCellBlockIndex(cell)));
  const int blocking_solid_index = FindBlockingSolidOfPiece(inputs, face, cell_width);
  if (blocking_solid_index < 0 || FindFreeSolidEntry(inputs.records, blocking_solid_index) >= 0) {
    return;
  }
  // Step 2: its coefficients R; the known rate ApplySolidTerm gives is already in the piece's solid_rate.
  const bool is_high_side = grid::FindCellLow(tables, face).value == cell.value;
  const double side_sign = is_high_side ? 1.0 : -1.0;
  const double open_volume = inputs.geometry.cells[cell.value].open_volume;
  const double coefficient_on_solid = side_sign * blocked_area / open_volume;
  double known_rate_in_solid_rate = 0.0;
  ApplySolidTerm(
      inputs,
      blocking_solid_index,
      coefficient_on_solid,
      grid::ToAxis(face),
      grid::ComputeFacePosition(tables, face),
      0.0,
      terms.fixed_solid_terms,
      known_rate_in_solid_rate
  );
}

// The solid terms a stretch point stores: those of the free solids when it reads one, else those of the fixed or driven
// solids. A fixed or driven solid's R is for the report only, so it never takes the place of a free solid's.
FLUIDITY_CPU_AND_GPU inline const SolidTermSet& FindStoredSolidTerms(const StretchAxisTerms& terms) {
  const bool has_free_solid = terms.free_solid_terms.count > 0;
  if (has_free_solid) {
    return terms.free_solid_terms;
  }
  return terms.fixed_solid_terms;
}

// Adds the known part of the face piece `face` of the active cell at `cell` to terms.rate_from_solids when one or more
// blocking sets hold the piece (ComputeIsBlockingMaterialEntry): each set's material moves with its own unknown w, so
// the piece's blocked flow is the sum of blocked_area x w over the sets, as pressure's flow imbalance holds it
// (pressure replaces each set's share of solid_volume_rate, its near face's coverage_volume_rate, with blocked_area x
// w). rate_from_solids gets `solid_rate` less sign x coverage_volume_rate / open_volume of every set, in ascending
// entry, each value the near face's own (ViscousMaterialFace); the coefficients on w are written by
// ApplyBlockingMaterialCoefficients. Gives false and adds nothing for a piece no blocking set holds.
// Units: `solid_rate` in 1/s (sign x solid_volume_rate / open_volume). Requires: the cell's open volume is above 0 and
//   finite.
FLUIDITY_CPU_AND_GPU inline bool ApplyBlockingMaterialStretchPiece(
    const EdgeShearInputs& inputs,
    grid::CellPlaceIndex cell,
    grid::FacePlaceIndex face,
    double solid_rate,
    StretchAxisTerms& terms
) {
  const bool is_high_side = grid::FindCellLow(inputs.tables, face).value == cell.value;
  const double side_sign = is_high_side ? 1.0 : -1.0;
  const double open_volume = inputs.geometry.cells[cell.value].open_volume;
  bool is_held_by_a_set = false;
  double piece_rate = solid_rate;
  for (int entry = 0; entry < inputs.records.material_face_count; ++entry) {
    if (!ComputeIsBlockingMaterialEntry(inputs.records, entry, face)) {
      continue;
    }
    is_held_by_a_set = true;
    const double covered_rate = side_sign * inputs.records.material_faces[entry].coverage_volume_rate / open_volume;
    piece_rate -= covered_rate;
  }
  if (!is_held_by_a_set) {
    return false;
  }
  terms.rate_from_solids += piece_rate;
  return true;
}

// Writes, from `coefficients`, one coefficient for each blocking set that holds the face piece `face` of the active
// cell at `cell` (ComputeIsBlockingMaterialEntry), in ascending entry m: sign x blocked_area / open_volume on
// kFirstMaterialUnknown + m, the set's blocked part moving with its unknown w. Returns how many it wrote,
// ComputeBlockingMaterialEntryCount(inputs.records, face).
// Example: a cell of open volume 1e-4 m3 whose high y piece two sets hold, of blocked areas 4e-4 and 2e-4 m2: +4 on
//   the first set's w and +2 on the second's.
// Requires: the cell's open volume is above 0 and finite; `coefficients` has room for that many entries.
FLUIDITY_CPU_AND_GPU inline int ApplyBlockingMaterialCoefficients(
    const EdgeShearInputs& inputs,
    grid::CellPlaceIndex cell,
    grid::FacePlaceIndex face,
    FaceCoefficient* coefficients
) {
  const bool is_high_side = grid::FindCellLow(inputs.tables, face).value == cell.value;
  const double side_sign = is_high_side ? 1.0 : -1.0;
  const double open_volume = inputs.geometry.cells[cell.value].open_volume;
  int written_count = 0;
  for (int entry = 0; entry < inputs.records.material_face_count; ++entry) {
    if (!ComputeIsBlockingMaterialEntry(inputs.records, entry, face)) {
      continue;
    }
    const double coefficient_on_material = side_sign * inputs.records.material_faces[entry].blocked_area / open_volume;
    coefficients[written_count] = {
        .face_piece_index = {.value = kFirstMaterialUnknown + static_cast<std::uint32_t>(entry)},
        .coefficient = coefficient_on_material,
    };
    ++written_count;
  }
  return written_count;
}

// Where BuildStretchPointsOfCell writes: three points, one per axis in x, y, z order, the coefficients of all three one
// after the other from first_coefficient, and the solid each point stores.
struct StretchPointOutputs {
  DeformationRatePoint* points;  // 3 entries.
  FaceCoefficient* coefficients;  // The whole coefficient array; the cell's start at first_coefficient.
  std::int32_t first_coefficient;  // Index into `coefficients` of the first coefficient of the x point.
  PointSolid* solids;  // 3 entries: the solid each point stores beside it, solid_index -1 for none.
};

// Adds what the closed face piece `face` (open area 0) of the active cell at `cell` gives the stretch point of its
// axis.
// A piece that is not a near material face and whose centre lies in or on a free solid (rule M's order: (m2) before
// (m3), FindFreeSolidAtFace) moves with the solid's unknown motion xi: it adds sign x area / open_volume times the
// solid's velocity along the axis at the piece's centre to that solid's terms in terms.free_solid_terms
// (ApplySolidTerm), and nothing to terms.rate_from_solids. Any other piece adds its `solid_rate` (1/s, sign x
// solid_volume_rate / open_volume) to terms.rate_from_solids, and, unless it is a near material face, the coefficients
// R of the fixed or driven solid that blocks it (ApplyFixedSolidStretchTerm). A piece that blocking sets hold is read
// before this, by ApplyBlockingMaterialStretchPiece. Requires: the cell's open volume is above 0 and finite.
FLUIDITY_CPU_AND_GPU inline void ApplyClosedStretchPiece(
    const EdgeShearInputs& inputs,
    grid::CellPlaceIndex cell,
    grid::FacePlaceIndex face,
    double solid_rate,
    StretchAxisTerms& terms
) {
  const grid::GridTables& tables = inputs.tables;
  const double cell_width =
      grid::ComputeCellWidth(tables.frame, grid::ToSizeLevel(tables, grid::ToCellBlockIndex(cell)));
  const bool is_near_material_face = FindMaterialFaceEntry(inputs.records, face) >= 0;
  const int free_solid_index = is_near_material_face ? -1 : FindFreeSolidAtFace(inputs, face, cell_width);
  if (free_solid_index < 0) {
    terms.rate_from_solids += solid_rate;
    ApplyFixedSolidStretchTerm(inputs, cell, face, terms);
    return;
  }
  // The piece moves with the free solid: its flow is area x R xi at its centre.
  const bool is_high_side = grid::FindCellLow(tables, face).value == cell.value;
  const double side_sign = is_high_side ? 1.0 : -1.0;
  const double open_volume = inputs.geometry.cells[cell.value].open_volume;
  const double coefficient_on_solid = side_sign * grid::ComputeFaceArea(tables, face) / open_volume;
  double unused_known_rate = 0.0;
  ApplySolidTerm(
      inputs,
      free_solid_index,
      coefficient_on_solid,
      grid::ToAxis(face),
      grid::ComputeFacePosition(tables, face),
      0.0,
      terms.free_solid_terms,
      unused_known_rate
  );
}

// What one face piece of a cell gives its stretch point along the piece's axis (ApplyStretchPiece).
struct StretchPieceResult {
  RatePointItemResult item{};
  bool has_face_coefficient = false;  // The piece is open: face_coefficient is the point's coefficient on its w.
  FaceCoefficient face_coefficient{};
};

// Adds what the open face piece `face` (open area above 0) of the active cell at `cell` gives the stretch point of its
// axis beyond its coefficient on its own w, when no blocking set holds it.
// A piece whose part that is not open a free solid blocks (FindBlockingSolidOfPiece: the blocked area above
// kSolidPlaneTolerance of the area, not a near material face) moves that part with the solid's unknown motion xi, as a
// closed piece in the solid does: it adds sign x blocked_area / open_volume times the solid's velocity along the axis
// at the piece's centre to that solid's terms in terms.free_solid_terms (ApplySolidTerm, the arm from the solid's
// origin to the centre), and nothing to terms.rate_from_solids: the whole blocked part is the free solid's. Any other
// piece adds its `solid_rate` (1/s, sign x solid_volume_rate / open_volume) to terms.rate_from_solids, and the
// coefficients R of the fixed or driven solid that blocks it (ApplyFixedSolidStretchTerm).
// Why: pressure's flow imbalance holds the blocked flow of a free solid at xi (the solid_volume_rate at xi_before plus
//   the push times the change of the motion). Read at xi_before through solid_rate, the point would hold the blocked
//   part at the motion before pressure and miss the change pressure adds: a sphere settling in syrup, whose motion
//   before pressure holds a step of gravity, then falls 3.6 times too fast (1.409e-2 against 3.863e-3 m/s), with the
//   liquid beside it pumped up past it.
// Example: a cell of width w = 0.125 m holding a free box's corner column a quarter cell wide (open volume 15/16 w^3),
//   whose low x piece the box blocks over a quarter of its area: -0.25 w^2 / (15/16 w^3) = -32/15 1/m on the box's V_x
//   (and the arm's parts on Omega), and nothing to rate_from_solids, where the flow before pressure would give it
//   -0.64 1/s at V_x = 0.3 m/s.
// Requires: the cell's open volume is above 0 and finite.
FLUIDITY_CPU_AND_GPU inline void ApplyOpenStretchPiece(
    const EdgeShearInputs& inputs,
    grid::CellPlaceIndex cell,
    grid::FacePlaceIndex face,
    double solid_rate,
    StretchAxisTerms& terms
) {
  // Step 1: the blocked part of the piece, and the solid that blocks it.
  const grid::GridTables& tables = inputs.tables;
  const double piece_area = grid::ComputeFaceArea(tables, face);
  const double blocked_area = piece_area - inputs.geometry.face_pieces[face.value].open_area;
  const bool has_blocked_part = blocked_area > kSolidPlaneTolerance * piece_area;
  const bool is_near_material_face = FindMaterialFaceEntry(inputs.records, face) >= 0;
  int free_solid_index = -1;
  if (has_blocked_part && !is_near_material_face) {
    const double cell_width =
        grid::ComputeCellWidth(tables.frame, grid::ToSizeLevel(tables, grid::ToCellBlockIndex(cell)));
    const int blocking_solid_index = FindBlockingSolidOfPiece(inputs, face, cell_width);
    const bool is_blocked_by_free_solid =
        blocking_solid_index >= 0 && FindFreeSolidEntry(inputs.records, blocking_solid_index) >= 0;
    free_solid_index = is_blocked_by_free_solid ? blocking_solid_index : -1;
  }
  // Step 2: a part a fixed or driven solid blocks, or none, is read at its known flow.
  if (free_solid_index < 0) {
    terms.rate_from_solids += solid_rate;
    ApplyFixedSolidStretchTerm(inputs, cell, face, terms);
    return;
  }
  // Step 3: a part a free solid blocks moves with it: its flow is blocked_area x R xi at the piece's centre.
  const bool is_high_side = grid::FindCellLow(tables, face).value == cell.value;
  const double side_sign = is_high_side ? 1.0 : -1.0;
  const double open_volume = inputs.geometry.cells[cell.value].open_volume;
  const double coefficient_on_solid = side_sign * blocked_area / open_volume;
  double unused_known_rate = 0.0;
  ApplySolidTerm(
      inputs,
      free_solid_index,
      coefficient_on_solid,
      grid::ToAxis(face),
      grid::ComputeFacePosition(tables, face),
      0.0,
      terms.free_solid_terms,
      unused_known_rate
  );
}

// Adds face piece `face` of `cell` to the stretch point of its axis: an open piece gives a coefficient on its own w
// (returned), and its known flow joins terms.rate_from_solids unless blocking sets move part of it
// (ApplyBlockingMaterialStretchPiece) or a free solid blocks part of it (ApplyOpenStretchPiece), with the coefficients
// R of the fixed or driven solid that blocks the rest of it (ApplyFixedSolidStretchTerm); a closed piece goes to
// ApplyClosedStretchPiece. Fails as ComputeStretchPieceValues does.
FLUIDITY_CPU_AND_GPU inline StretchPieceResult ApplyStretchPiece(
    const EdgeShearInputs& inputs,
    grid::CellPlaceIndex cell,
    grid::FacePlaceIndex face,
    double open_volume,
    StretchAxisTerms& terms
) {
  const pressure::FacePieceGeometry piece_geometry = inputs.geometry.face_pieces[face.value];
  const StretchPieceValues values = ComputeStretchPieceValues(inputs.tables, cell, face, piece_geometry, open_volume);
  if (values.item.error != ViscosityError::kNone) {
    return {.item = values.item};
  }
  StretchPieceResult result;
  const bool is_open = piece_geometry.open_area > 0.0;
  if (is_open) {
    result.has_face_coefficient = true;
    result.face_coefficient = {.face_piece_index = face, .coefficient = values.coefficient};
  }
  if (ApplyBlockingMaterialStretchPiece(inputs, cell, face, values.solid_rate, terms)) {
    return result;
  }
  if (is_open) {
    ApplyOpenStretchPiece(inputs, cell, face, values.solid_rate, terms);
    return result;
  }
  ApplyClosedStretchPiece(inputs, cell, face, values.solid_rate, terms);
  return result;
}

// Writes the three stretch points of the active cell at `cell` and the solid each one stores.
//
// Method: for each axis, in x, y, z order, the face pieces of the cell on that axis in ascending face place. A piece
//   on the high side has sign +1, one on the low side -1 (the cell is the piece's low end on the high side). A piece
//   with open area above 0 adds the coefficient sign x open_area / open_volume. A piece that blocking sets hold (one
//   blocking near material face for each set), open or closed, moves each set's blocked part with that set's unknown
//   w: it adds c = sign x blocked_area / open_volume on the w of every such set (kFirstMaterialUnknown + its entry,
//   after the open pieces' coefficients of the point, by piece then entry) and sign x (solid_volume_rate - the sets'
//   coverage_volume_rate) / open_volume to rate_from_solids, the piece's flow without the materials' shares
//   (ApplyBlockingMaterialStretchPiece, ApplyBlockingMaterialCoefficients). A closed
//   piece that is not a near material face and whose centre lies in or on a free solid (rule M's (m3) test)
//   moves with the solid's unknown motion xi: it adds sign x area / open_volume times the solid's velocity along the
//   axis at the piece's centre, R xi, to the coefficients R of that solid, and nothing to rate_from_solids. An open
//   piece whose blocked part a free solid blocks (the nearest solid as below) moves that part with xi the same way:
//   sign x blocked_area / open_volume on R at the piece's centre, and nothing to rate_from_solids
//   (ApplyOpenStretchPiece). Every other piece adds sign x solid_volume_rate / open_volume to rate_from_solids, the
//   value pressure's flow imbalance adds for the same piece: the known flow of a fixed or driven solid
//   (ApplyClosedStretchPiece for a closed piece). Such a piece, unless it is a near material face, also adds sign x
//   blocked_area / open_volume times the velocity along the axis at its centre of the solid that blocks it to that
//   solid's coefficients R, for the force report only: the nearest solid of finite slip length within 1.5 cell widths
//   of the centre, not a domain box, the lower index on a tie, and none for a piece on a closed side of a domain box
//   or when that solid is free (ApplyFixedSolidStretchTerm).
//   A point that reads a free solid stores a free solid, so a fixed or driven solid's term never folds a free solid's
//   motion: of two free solids it stores the lower solid index and folds the other into rate_from_solids at its motion
//   before pressure (ApplyFinalSolidTerms). A point that reads no free solid stores the fixed or driven solid of the
//   lower index; the other's share is not reported. The weight is ComputeStretchWeight(viscosity, filled_volume).
// Why: the flow imbalance of pressure holds a free solid's flow at xi (its geometry's solid_volume_rate, the flow at
//   xi_before, plus the push times the change of the motion) and a blocking material's at w (blocked_area x w in place
//   of its coverage in solid_volume_rate), so the stretch points read the same flows at xi and w, and the viscous
//   normal stress on the solid and on the material is in E. Read at xi_before or w_before, in rate_from_solids, they
//   would pin the liquid beside the solid or the material to its velocity before pressure with a weight that grows with
//   the viscosity, and the drag would stop growing with it.
// Units: coefficients in 1/m, rate_from_solids in 1/s, the weight in kg m2/s.
// Example: a cell of 0.1 m with open volume 1e-3 m3 whose x sides are each half open (5e-3 m2) and half blocked by a
//   driven solid that moves at 0.1 m/s along +x (solid_volume_rate 5e-4 m3/s on each side): the coefficients of the x
//   point are -5 (low side) and +5 (high side), and rate_from_solids = (5e-4 - 5e-4) / 1e-3 = 0. The same cell with its
//   high x side closed by a free box: that piece adds +10 on V_x (and the arm's parts on Omega) and nothing to
//   rate_from_solids; closed instead by a blocking near face of blocked_area 4e-3 m2, it adds +4 on the face's w.
// Fails: kBadInput      open_volume is not above 0 or not finite, or a piece has a negative open area (magnitude the
//                       value; face_place the piece for an area)
//        kNotFinite     a coefficient, a solid rate, rate_from_solids or the weight is not finite (face_place the
//                       piece for the first two)
//        kInternalFault a point reads three distinct free solids (SolidTermSet::is_over_full)
// Requires: `cell` is an active place of inputs.tables, with filled_volume above 0; inputs.geometry covers its face
//   places; viscosity (Pa s) is finite and not negative; `outputs` has room for 3 points, 3 solids and
//   ComputeStretchCoefficientCount(...) coefficients from first_coefficient.
FLUIDITY_CPU_AND_GPU inline RatePointItemResult BuildStretchPointsOfCell(
    const EdgeShearInputs& inputs,
    grid::CellPlaceIndex cell,
    double viscosity,
    const StretchPointOutputs& outputs
) {
  const grid::GridTables& tables = inputs.tables;
  const pressure::CellGeometry& cell_geometry = inputs.geometry.cells[cell.value];
  const double open_volume = cell_geometry.open_volume;
  if (!math::IsFinite(open_volume) || !(open_volume > 0.0)) {
    return {.error = ViscosityError::kBadInput, .magnitude = open_volume};
  }
  const double point_weight = ComputeStretchWeight(viscosity, cell_geometry.filled_volume);
  if (!math::IsFinite(point_weight)) {
    return {.error = ViscosityError::kNotFinite, .magnitude = point_weight};
  }
  const grid::CellFacePieces pieces = grid::FindFacePieces(tables, cell);
  std::int32_t next_coefficient = outputs.first_coefficient;
  for (int axis_number = 0; axis_number < 3; ++axis_number) {
    const auto axis = static_cast<Axis>(axis_number);
    std::int32_t axis_coefficient_count = 0;
    StretchAxisTerms terms;
    for (int piece = 0; piece < pieces.count; ++piece) {
      const grid::FacePlaceIndex face = pieces.faces[piece];
      if (grid::ToAxis(face) != axis) {
        continue;
      }
      const StretchPieceResult piece_result = ApplyStretchPiece(inputs, cell, face, open_volume, terms);
      if (piece_result.item.error != ViscosityError::kNone) {
        return piece_result.item;
      }
      if (piece_result.has_face_coefficient) {
        outputs.coefficients[next_coefficient] = piece_result.face_coefficient;
        ++next_coefficient;
        ++axis_coefficient_count;
      }
    }
    if (terms.free_solid_terms.is_over_full) {
      return {.error = ViscosityError::kInternalFault};
    }
    // The near faces' unknowns come after the face places, as in every rate point: every blocking set of each piece,
    // the pieces in ascending face place and the sets of a piece in ascending entry, so ascending unknown.
    for (int piece = 0; piece < pieces.count; ++piece) {
      const grid::FacePlaceIndex face = pieces.faces[piece];
      if (grid::ToAxis(face) != axis) {
        continue;
      }
      const int written_count =
          ApplyBlockingMaterialCoefficients(inputs, cell, face, outputs.coefficients + next_coefficient);
      next_coefficient += written_count;
      axis_coefficient_count += written_count;
    }
    outputs.solids[axis_number] = ApplyFinalSolidTerms(inputs, FindStoredSolidTerms(terms), terms.rate_from_solids);
    if (!math::IsFinite(terms.rate_from_solids)) {
      return {.error = ViscosityError::kNotFinite, .magnitude = terms.rate_from_solids};
    }
    outputs.points[axis_number] = {
        .kind = RatePointKind::kStretch,
        .first_axis = axis,
        .second_axis = axis,
        .cell = grid::ToCellId(tables, cell),
        .first_coefficient = next_coefficient - axis_coefficient_count,
        .coefficient_count = axis_coefficient_count,
        .point_weight = point_weight,
        .rate_from_solids = terms.rate_from_solids,
    };
  }
  return {};
}

// An edge shear point, or why there is none.
struct EdgeShearPoint {
  bool is_made = false;  // False: this cell builds no edge shear point at that edge (see item for a failure).
  RatePointItemResult item{};
  DeformationRatePoint point{};  // first_coefficient is 0: the caller places the coefficients.
  FaceCoefficient coefficients[kMaxEdgeShearCoefficients]{};  // NOLINT(modernize-avoid-c-arrays): by face place.
  PointSolid solid{};  // The solid stored beside the point (solid_index -1: none).
};

// Where the coefficients of an edge shear point are gathered.
struct EdgeShearTerms {
  FaceCoefficient entries[kMaxEdgeShearCoefficients]{};  // NOLINT(modernize-avoid-c-arrays)
  int entry_count = 0;
  double rate_from_solids = 0;  // 1/s.
  SolidTermSet solids{};
};

// Adds the face `face`, read, with coefficient `coefficient` (1/m) to `terms`: a solved face adds the coefficient; a
// solid-flow face is given, so it adds the entry with coefficient 0 and coefficient x the solid's flow through it
// (solid_volume_rate over its area) to rate_from_solids.
FLUIDITY_CPU_AND_GPU inline void ApplyFaceTerm(
    const EdgeShearInputs& inputs,
    double cell_width,
    grid::FacePlaceIndex face,
    double coefficient,
    EdgeShearTerms& terms
) {
  double stored_coefficient = coefficient;
  if (ComputeEdgeFaceClass(inputs, face, cell_width) == EdgeFaceClass::kSolidFlowFace) {
    const double solid_flow_velocity =
        inputs.geometry.face_pieces[face.value].solid_volume_rate / grid::ComputeFaceArea(inputs.tables, face);
    terms.rate_from_solids += coefficient * solid_flow_velocity;
    stored_coefficient = 0.0;
  }
  terms.entries[terms.entry_count].face_piece_index = face;
  terms.entries[terms.entry_count].coefficient = stored_coefficient;
  ++terms.entry_count;
}

// Adds what one derivative reads to `terms`, in the order lower face, upper face, then the solid's term: both read, the
// nominal pair with -/+ 0.5 / h; one read and its neighbour a near material face (m2), the read face with -/+ 1 / h
// and the near face's unknown w (the unknown kFirstMaterialUnknown + its material_faces index) with the opposite; one
// read and a solid, the read face with the rule (a) coefficient and the solid's term (ApplySolidTerm: a fixed or driven
// solid's velocity along `derivative_axis` at Q in rate_from_solids, its R in terms.solids); else the
// replacement pair of rule (b) with -/+ 0.5 / h. A derivative with no pair (ComputeHasNoFacePair) adds nothing; the
// caller makes no edge point of it.
FLUIDITY_CPU_AND_GPU inline void ApplyDerivativeTerms(
    const EdgeShearInputs& inputs,
    double cell_width,
    Axis derivative_axis,
    const EdgeDerivativeResult& result,
    EdgeShearTerms& terms
) {
  const double pair_coefficient = 0.5 / cell_width;
  const bool is_lower_read = ComputeIsEdgeFaceRead(result.face_class[0]);
  const bool is_upper_read = ComputeIsEdgeFaceRead(result.face_class[1]);
  if (is_lower_read && is_upper_read) {
    ApplyFaceTerm(inputs, cell_width, result.nominal_faces[0], -pair_coefficient, terms);
    ApplyFaceTerm(inputs, cell_width, result.nominal_faces[1], pair_coefficient, terms);
    return;
  }
  if (result.material_entry >= 0) {
    // (m2): the read face with the stick coefficient, and the near face's unknown w with the opposite one.
    const grid::FacePlaceIndex read_face = is_upper_read ? result.nominal_faces[1] : result.nominal_faces[0];
    ApplyFaceTerm(inputs, cell_width, read_face, result.coefficient, terms);
    terms.entries[terms.entry_count].face_piece_index.value =
        kFirstMaterialUnknown + static_cast<std::uint32_t>(result.material_entry);
    terms.entries[terms.entry_count].coefficient = -result.coefficient;
    ++terms.entry_count;
    return;
  }
  if (result.solid_index >= 0) {
    const grid::FacePlaceIndex read_face = is_upper_read ? result.nominal_faces[1] : result.nominal_faces[0];
    ApplyFaceTerm(inputs, cell_width, read_face, result.coefficient, terms);
    ApplySolidTerm(
        inputs,
        result.solid_index,
        -result.coefficient,
        derivative_axis,
        result.point_q,
        math::ComputeAlongAxis(result.velocity, derivative_axis),
        terms.solids,
        terms.rate_from_solids
    );
    return;
  }
  if (result.replacement_faces[0].value != grid::kNoIndex) {
    ApplyFaceTerm(inputs, cell_width, result.replacement_faces[0], -pair_coefficient, terms);
    ApplyFaceTerm(inputs, cell_width, result.replacement_faces[1], pair_coefficient, terms);
  }
}

// Builds the edge shear point of the axis pair (`first_axis`, `second_axis`) at corner `corner_number` of the active
// cell at `cell`, when `cell` builds one.
//
// Method: FindEdgeFrame says whether the edge is an edge point built by this cell. Then the wet quarters must connect
//   (ComputeIsEdgeConnected), else the item is kLiquidAtEdgeNotConnected. The derivative of the velocity along the
//   first axis, then the one along the second axis, is ComputeEdgeDerivative, and ApplyDerivativeTerms gathers its
//   coefficients and its part of rate_from_solids. The coefficients are by ascending face place. When either
//   derivative has no pair (ComputeHasNoFacePair) the edge is no rate point, is_made false and no failure. The weight
//   is the edge frame's.
// Units: coefficients in 1/m, rate_from_solids in 1/s, the weight in kg m2/s.
// Fails: kLiquidAtEdgeNotConnected  the wet quarters do not connect through open connections (is_made false)
//        kBadInput, kNotFinite      the viscosity of a border cell fails (FindEdgeCellViscosity; item.cell_place the
//                                   border cell)
//        kNotFinite                 the weight, a coefficient or rate_from_solids is not finite
//        kInternalFault             the derivatives read three distinct solids (SolidTermSet::is_over_full)
FLUIDITY_CPU_AND_GPU inline EdgeShearPoint BuildEdgeShearPoint(
    const EdgeShearInputs& inputs,
    grid::CellPlaceIndex cell,
    Axis first_axis,
    Axis second_axis,
    int corner_number
) {
  EdgeShearPoint result;
  const EdgeFrame frame = FindEdgeFrame(inputs, cell, first_axis, second_axis, corner_number);
  if (frame.item.error != ViscosityError::kNone) {
    result.item = frame.item;
    return result;
  }
  if (!frame.is_edge_point) {
    return result;
  }
  if (!ComputeIsEdgeConnected(inputs, frame)) {
    result.item.error = ViscosityError::kLiquidAtEdgeNotConnected;
    return result;
  }
  const EdgeDerivativeResult first_result = ComputeEdgeDerivative(inputs, frame, first_axis);
  const EdgeDerivativeResult second_result = ComputeEdgeDerivative(inputs, frame, second_axis);
  if (ComputeHasNoFacePair(first_result) || ComputeHasNoFacePair(second_result)) {
    return result;
  }
  EdgeShearTerms terms;
  ApplyDerivativeTerms(inputs, frame.cell_width, first_axis, first_result, terms);
  ApplyDerivativeTerms(inputs, frame.cell_width, second_axis, second_result, terms);
  if (terms.solids.is_over_full) {
    result.item.error = ViscosityError::kInternalFault;
    return result;
  }
  const PointSolid point_solid = ApplyFinalSolidTerms(inputs, terms.solids, terms.rate_from_solids);
  double nonfinite_value = frame.weight;
  bool is_every_value_finite = math::IsFinite(frame.weight) && math::IsFinite(terms.rate_from_solids);
  if (!math::IsFinite(terms.rate_from_solids)) {
    nonfinite_value = terms.rate_from_solids;
  }
  for (int entry = 0; entry < terms.entry_count; ++entry) {
    if (!math::IsFinite(terms.entries[entry].coefficient)) {
      is_every_value_finite = false;
      nonfinite_value = terms.entries[entry].coefficient;
    }
  }
  if (!is_every_value_finite) {
    result.item.error = ViscosityError::kNotFinite;
    result.item.magnitude = nonfinite_value;
    return result;
  }
  // Insertion sort by face place: at most four entries.
  for (int entry = 1; entry < terms.entry_count; ++entry) {
    const FaceCoefficient moving = terms.entries[entry];
    int position = entry;
    while (position > 0 && terms.entries[position - 1].face_piece_index.value > moving.face_piece_index.value) {
      terms.entries[position] = terms.entries[position - 1];
      --position;
    }
    terms.entries[position] = moving;
  }
  for (int entry = 0; entry < terms.entry_count; ++entry) {
    result.coefficients[entry] = terms.entries[entry];
  }
  result.solid = point_solid;
  result.is_made = true;
  result.point.kind = RatePointKind::kEdgeShear;
  result.point.first_axis = first_axis;
  result.point.second_axis = second_axis;
  result.point.cell = grid::ToCellId(inputs.tables, cell);
  result.point.first_coefficient = 0;
  result.point.coefficient_count = terms.entry_count;
  result.point.point_weight = frame.weight;
  result.point.rate_from_solids = terms.rate_from_solids;
  return result;
}

// The most edge shear points one cell builds: 3 axis pairs, 4 quarters each.
inline constexpr int kMaxEdgeShearPointsPerCell = 12;

// The edge shear points one cell builds, in axis pair order (XY, XZ, YZ), then corner number.
struct CellShearPoints {
  EdgeShearPoint points[kMaxEdgeShearPointsPerCell]{};  // NOLINT(modernize-avoid-c-arrays)
  int point_count = 0;
  std::int32_t coefficient_count = 0;  // The coefficients of all the points.
};

// Builds the edge shear points that the active cell at `cell` builds: for each axis pair, in the order XY, XZ, YZ, and
// each corner number 0 to 3 (BuildEdgeShearPoint). Gives the first item that failed, else an item with no error, and
// then `points` holds only the points made.
FLUIDITY_CPU_AND_GPU inline RatePointItemResult
BuildShearPointsOfCell(const EdgeShearInputs& inputs, grid::CellPlaceIndex cell, CellShearPoints& points) {
  points.point_count = 0;
  points.coefficient_count = 0;
  for (int pair_number = 0; pair_number < 3; ++pair_number) {
    const Axis first_axis = pair_number == 2 ? Axis::kY : Axis::kX;
    const Axis second_axis = pair_number == 0 ? Axis::kY : Axis::kZ;
    for (int corner_number = 0; corner_number < 4; ++corner_number) {
      const EdgeShearPoint built = BuildEdgeShearPoint(inputs, cell, first_axis, second_axis, corner_number);
      if (built.item.error != ViscosityError::kNone) {
        return built.item;
      }
      if (built.is_made) {
        points.points[points.point_count] = built;
        ++points.point_count;
        points.coefficient_count += built.point.coefficient_count;
      }
    }
  }
  return {};
}

// ---- Fitted shear points ----

// The material's point of one axis of a fit: the centre of a near material face of that axis.
struct MaterialAxisPoint {
  int entry = -1;  // The index in records.material_faces of the face, or -1: the axis has no material position.
  // The position the fit reads, in cell widths from the cell centre: the face centre, with the sort key of that offset.
  // face_piece_index is grid::kNoIndex.
  NearbyFacePosition position{};
};

// The solid point of the fit of a cell: the point of the nearest solid of finite slip length, with its velocity, or,
// where the cell is at a material and no solid is in reach, a point of the material for each axis.
struct FittedSolidPoint {
  bool is_found = false;  // False: no solid point, and the fit uses faces only.
  int solid_index = -1;  // The solid it lies on, or -1 (none, or the material's point: is_material).
  // True: the cell is at a material (one of its own face pieces is a near material face, blocking or not) and no
  // solid is in reach. The fit of each axis then reads, as its solid position, the centre of the cell's own near face
  // of that axis with the lowest face place (material_points), and the unknown w of that face is the surface velocity
  // (design 06 "Stick": first order). A face's velocity lies along its own axis only, so no other axis can use it.
  bool is_material = false;
  MaterialAxisPoint material_points[3]{};  // NOLINT(modernize-avoid-c-arrays): by axis; used when is_material.
  // The position the fit reads, in cell widths from the cell centre: the surface point moved by the slip length into
  // the solid, with the sort key of the surface point. face_piece_index is grid::kNoIndex. Used when !is_material.
  NearbyFacePosition position{};
  Vec3 surface_point{};  // m, world. Used when !is_material.
  // m/s, world: the solid's at the surface point, except along the axis of a face piece of the cell the surface point
  // lies on (FindGivenNormalVelocity), which is the given normal velocity of that piece's blocked part.
  Vec3 velocity{};
};

// The offset of `point` from `centre` in cell widths (each component divided by `cell_width`).
FLUIDITY_CPU_AND_GPU inline Vec3 ComputeOffsetInWidths(Vec3 point, Vec3 centre, double cell_width) {
  return {
      .x = (point.x - centre.x) / cell_width,
      .y = (point.y - centre.y) / cell_width,
      .z = (point.z - centre.z) / cell_width,
  };
}

// The index of the entry of records.material_faces of the near material face of axis `axis`, blocking or not, with the
// lowest face place among the own face pieces of the active cell at `cell`, or -1 when the cell has none of that axis.
// The pick compares face places only (no distance, no tolerance), so the CPU and the GPU pick the same face.
FLUIDITY_CPU_AND_GPU inline int
FindNearFaceOfCellAxis(const EdgeShearInputs& inputs, grid::CellPlaceIndex cell, Axis axis) {
  const grid::CellFacePieces pieces = grid::FindFacePieces(inputs.tables, cell);
  int lowest_entry = -1;
  std::uint32_t lowest_face_place = grid::kNoIndex;
  for (int piece = 0; piece < pieces.count; ++piece) {
    const grid::FacePlaceIndex face = pieces.faces[piece];
    const int entry = FindMaterialFaceEntry(inputs.records, face);
    if (entry < 0 || grid::ToAxis(face) != axis || face.value >= lowest_face_place) {
      continue;
    }
    lowest_entry = entry;
    lowest_face_place = face.value;
  }
  return lowest_entry;
}

// The given normal velocity (m/s along +axis) of the face piece of the active cell at `cell` that a solid's surface
// point lies on, and that axis.
struct GivenNormalVelocity {
  bool is_found = false;  // False: the point lies on no blocked face piece of the cell, or the normal is off its axis.
  Axis axis = Axis::kX;
  double velocity = 0;  // m/s along +axis: solid_volume_rate over the blocked area of the piece.
};

// Finds the face piece of the active cell at `cell` that `surface_point` (m, world) lies on, for a solid surface of
// normal `normal_out_of_solid` (unit) there, and gives the normal velocity of the piece's blocked part. The piece is
// the first one, in ascending face place order (FindFacePieces), that has a blocked part (open_area below its area),
// whose axis is the normal's to within kSolidPlaneTolerance, whose plane lies within kSolidPlaneTolerance x
// `cell_width` of the point and whose extent on the two other axes, widened by the same length, holds the point. Its
// velocity is the piece's solid_volume_rate over its blocked area: the geometry's solid_normal_velocity, the mean over
// the blocked part of the piece. A face given at a profile on a closed side carries that profile there as well as in
// the velocity before pressure; on any other piece it is the mean of the solids' motion over the blocked part, which
// is the solid's velocity at the surface point for a solid that does not turn, and differs from it for a turning
// one when the point is not the blocked part's centre. None found: is_found false.
// NOLINTBEGIN(bugprone-easily-swappable-parameters): the point and the normal are named at the one call.
FLUIDITY_CPU_AND_GPU inline GivenNormalVelocity FindGivenNormalVelocity(
    const EdgeShearInputs& inputs,
    grid::CellPlaceIndex cell,
    Vec3 surface_point,
    Vec3 normal_out_of_solid,
    double cell_width
) {
  GivenNormalVelocity result;
  const double tolerance_length = kSolidPlaneTolerance * cell_width;
  const grid::CellFacePieces pieces = grid::FindFacePieces(inputs.tables, cell);
  for (int piece_number = 0; piece_number < pieces.count; ++piece_number) {
    const grid::FacePlaceIndex face = pieces.faces[piece_number];
    const Axis axis = grid::ToAxis(face);
    const bool is_normal_along_axis =
        math::Abs(math::ComputeAlongAxis(normal_out_of_solid, axis)) >= 1.0 - kSolidPlaneTolerance;
    if (!is_normal_along_axis) {
      continue;
    }
    const pressure::FacePieceGeometry& piece = inputs.geometry.face_pieces[face.value];
    const double piece_area = grid::ComputeFaceArea(inputs.tables, face);
    const double blocked_area = piece_area - piece.open_area;
    // Any blocked area above 0 counts, not only one above kSolidPlaneTolerance of the area as the stretch terms ask:
    // pressure writes solid_volume_rate as (area - open area) x the solid's normal velocity from the same open area,
    // so the ratio below is that velocity up to rounding even for a blocked area of a few ulp.
    if (!(blocked_area > 0.0)) {
      continue;
    }
    const Vec3 piece_centre = grid::ComputeFacePosition(inputs.tables, face);
    const grid::SizeLevel piece_size_level = grid::ToSizeLevel(inputs.tables, grid::ToCellBlockIndex(face));
    const double half_piece_width = 0.5 * grid::ComputeCellWidth(inputs.tables.frame, piece_size_level);
    bool is_on_piece = true;
    for (int axis_number = 0; axis_number < 3; ++axis_number) {
      const Axis other_axis = static_cast<Axis>(axis_number);
      const double distance = math::Abs(
          math::ComputeAlongAxis(surface_point, other_axis) - math::ComputeAlongAxis(piece_centre, other_axis)
      );
      const double reach = other_axis == axis ? tolerance_length : half_piece_width + tolerance_length;
      if (!(distance <= reach)) {
        is_on_piece = false;
      }
    }
    if (!is_on_piece) {
      continue;
    }
    result.is_found = true;
    result.axis = axis;
    result.velocity = piece.solid_volume_rate / blocked_area;
    return result;
  }
  return result;
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// Finds the solid point of the fit of the active cell at `cell`: the surface point of the nearest solid that has a
// finite slip length, or the material's position of each axis.
//
// Method: a cell whose liquid touches a solid surface in the cell (liquid_covered_area above 0) looks first for a
//   solid, from c, the centre of that surface. The solids considered are those of a finite slip length (a
//   solid_slip_length of +infinity, free slip, is left out, and a null array means 0 for every solid). Of those, the
//   solid with the smallest ComputeDistanceToSolid from c at its start pose, at most one cell width away, ties to the
//   lowest solid index. The surface point is c moved by that distance against the normal out of the solid; the fit
//   reads it moved by the slip length into the solid. The sort key is that of the surface point.
//   A solid of any slip length within a cell width of c wins over a material, and with only free-slip solids there the
//   cell has no solid point.
//   Otherwise (no covered surface, or no solid in reach), the cell is at a material when one of its own face pieces
//   is a near material face, blocking or not, and is_material is set: a near face's velocity is a material unknown, so
//   it is the material's velocity at that face. Each axis then has as its material position the centre of the cell's
//   own near face of that axis with the lowest face place (FindNearFaceOfCellAxis), with the sort key of its offset
//   from the cell centre; an axis with no such face has none.
//   The fit of the axis reads the unknown w of that face there, and the stick is measured from the cell centre to the
//   face centre. No near face outside the cell's own is read.
//   The velocity of a solid point is the solid's at the surface point, except for its component along the normal
//   when the point lies on a blocked face piece of the cell perpendicular to the normal (FindGivenNormalVelocity):
//   that component is the piece's given normal velocity, so a face given at a profile on a closed side (given in
//   both the velocity before pressure and the geometry) gives the fit the flow it gives the pressure stages. A free
//   solid keeps its own motion: its point is the unknown R xi.
// Units: positions in m and in cell widths as stated; velocity in m/s.
// Requires: `cell` is an active place of the tables; solids and the geometry cover it.
FLUIDITY_CPU_AND_GPU inline FittedSolidPoint
FindFittedSolidPoint(const EdgeShearInputs& inputs, grid::CellPlaceIndex cell) {
  FittedSolidPoint result;
  const pressure::CellEighthGeometry& eighths = inputs.geometry.cell_eighths[cell.value];
  const double cell_width =
      grid::ComputeCellWidth(inputs.tables.frame, grid::ToSizeLevel(inputs.tables, grid::ToCellBlockIndex(cell)));
  const Vec3 cell_centre = grid::ComputeCellCenter(inputs.tables, cell);
  const Vec3 covered_centre = eighths.liquid_covered_solid_centre;
  contact::DistanceToSolid nearest{};
  double nearest_slip_length = 0.0;
  bool is_any_solid_in_reach = false;
  const int solid_count = eighths.liquid_covered_area > 0.0 ? inputs.solid_count : 0;
  for (int solid_index = 0; solid_index < solid_count; ++solid_index) {
    const contact::Solid& solid = inputs.solids[solid_index];
    const contact::DistanceToSolid candidate =
        contact::ComputeDistanceToSolid(solid, solid.pose_at_step_start, covered_centre);
    if (!(candidate.distance <= cell_width)) {
      continue;
    }
    is_any_solid_in_reach = true;
    const double slip_length = inputs.solid_slip_length == nullptr ? 0.0 : inputs.solid_slip_length[solid_index];
    if (!math::IsFinite(slip_length)) {
      continue;
    }
    if (!result.is_found || candidate.distance < nearest.distance) {
      result.is_found = true;
      result.solid_index = solid_index;
      nearest = candidate;
      nearest_slip_length = slip_length;
    }
  }
  if (!result.is_found) {
    if (is_any_solid_in_reach) {
      return result;
    }
    for (int axis_number = 0; axis_number < 3; ++axis_number) {
      MaterialAxisPoint& material_point = result.material_points[axis_number];
      material_point.entry = FindNearFaceOfCellAxis(inputs, cell, static_cast<Axis>(axis_number));
      if (material_point.entry < 0) {
        continue;
      }
      // A near face's velocity is a material unknown, so a cell that owns one, blocking or not, is at the material.
      result.is_found = true;
      result.is_material = true;
      const grid::FacePlaceIndex material_face = inputs.records.material_faces[material_point.entry].face_piece_index;
      const Vec3 face_offset =
          ComputeOffsetInWidths(grid::ComputeFacePosition(inputs.tables, material_face), cell_centre, cell_width);
      material_point.position.face_piece_index = {.value = grid::kNoIndex};
      material_point.position.offset = face_offset;
      material_point.position.sort_key = math::Dot(face_offset, face_offset);
    }
    return result;
  }
  result.surface_point = covered_centre - (nearest.distance * nearest.normal_out_of_solid);
  const Vec3 fit_point = result.surface_point - (nearest_slip_length * nearest.normal_out_of_solid);
  const Vec3 surface_offset = ComputeOffsetInWidths(result.surface_point, cell_centre, cell_width);
  result.position.face_piece_index = {.value = grid::kNoIndex};
  result.position.offset = ComputeOffsetInWidths(fit_point, cell_centre, cell_width);
  result.position.sort_key = math::Dot(surface_offset, surface_offset);
  const contact::Solid& nearest_solid = inputs.solids[result.solid_index];
  result.velocity =
      contact::ComputeSolidVelocity(nearest_solid, nearest_solid.pose_at_step_start, result.surface_point);
  if (FindFreeSolidEntry(inputs.records, result.solid_index) >= 0) {
    return result;
  }
  const GivenNormalVelocity given =
      FindGivenNormalVelocity(inputs, cell, result.surface_point, nearest.normal_out_of_solid, cell_width);
  if (given.is_found) {
    if (given.axis == Axis::kX) {
      result.velocity.x = given.velocity;
    } else if (given.axis == Axis::kY) {
      result.velocity.y = given.velocity;
    } else {
      result.velocity.z = given.velocity;
    }
  }
  return result;
}

// The most coefficients one fitted shear point holds: four picks in each of the two fits.
inline constexpr int kMaxFittedShearCoefficients = 8;

// A fitted shear point, or why there is none.
struct FittedShearPoint {
  bool is_made = false;
  RatePointItemResult item{};
  DeformationRatePoint point{};  // first_coefficient is 0: the caller places the coefficients.
  FaceCoefficient coefficients[kMaxFittedShearCoefficients]{};  // NOLINT(modernize-avoid-c-arrays): by face place.
  PointSolid solid{};  // The solid stored beside the point (solid_index -1: none).
};

// The fitted shear points one cell builds, in axis pair order (XY, XZ, YZ).
struct CellFittedPoints {
  FittedShearPoint points[3]{};  // NOLINT(modernize-avoid-c-arrays)
  int point_count = 0;
  std::int32_t coefficient_count = 0;  // The coefficients of all the points.
};

// Lists the faces of `axis` that a fit around `position` (m, world) may take: the candidates of FindNearbyFaces that
// rule M reads, solved faces and solid-flow faces, in ascending face place. A missing face never enters, so a closed
// face of a fixed box, or a face of face inertia 0, is not taken. `cell` is the active cell the fit is for: its
// block is the search hint, and its width gives the tolerance of the solid-flow test.
// Fails: kInternalFault when FindNearbyFaces fails (a position outside the grid, or no room); `faces` is empty then.
FLUIDITY_CPU_AND_GPU inline RatePointItemResult FindFittedFaces(
    const EdgeShearInputs& inputs,
    grid::CellPlaceIndex cell,
    Vec3 position,
    Axis axis,
    grid::NearbyFaceList* faces
) {
  grid::GridError error = grid::GridError::kNone;
  *faces = grid::FindNearbyFaces(inputs.tables, position, axis, grid::ToCellBlockIndex(cell), &error);
  if (error != grid::GridError::kNone) {
    faces->count = 0;
    return {.error = ViscosityError::kInternalFault};
  }
  const double cell_width =
      grid::ComputeCellWidth(inputs.tables.frame, grid::ToSizeLevel(inputs.tables, grid::ToCellBlockIndex(cell)));
  int kept_count = 0;
  for (int index = 0; index < faces->count; ++index) {
    const grid::FacePlaceIndex face = faces->faces[index];
    if (ComputeIsEdgeFaceRead(ComputeEdgeFaceClass(inputs, face, cell_width))) {
      faces->faces[kept_count] = face;
      ++kept_count;
    }
  }
  faces->count = kept_count;
  return {};
}

// Reads the positions of the fit of one axis for ComputeFittedChangeFrom: the faces of the list, then the solid point.
struct FittedPositionReader {
  const EdgeShearInputs* inputs;
  const grid::NearbyFaceList* faces;
  const NearbyFacePosition* solid_position;  // The position after the faces: a solid's or a material's.
  Vec3 cell_centre;
  double cell_width;

  FLUIDITY_CPU_AND_GPU NearbyFacePosition operator()(int index) const {
    if (index >= faces->count) {
      return *solid_position;
    }
    const grid::FacePlaceIndex face = faces->faces[index];
    const Vec3 open_centre = inputs->geometry.face_piece_centres[face.value].liquid_covered_open_centre;
    // Assigned field by field: nvcc (#177-D) may count a local that only designated initializers read as unused.
    NearbyFacePosition position{};
    position.face_piece_index = face;
    position.offset = ComputeOffsetInWidths(open_centre, cell_centre, cell_width);
    position.sort_key = math::Dot(position.offset, position.offset);
    return position;
  }
};

// Whether the quarter `quarter` of the active cell at `cell` for the axis pair joins the cell's fitted point: the edge
// at that corner is no edge shear point because the cells around it are not all one size, or because a solid crosses
// one of them (the cell's own included). Other quarters build an edge point, or none, and add nothing here.
// Requires: `cell` is an active place of the tables; the axes differ and first_axis is the lower.
FLUIDITY_CPU_AND_GPU inline bool ComputeIsQuarterFitted(
    const EdgeShearInputs& inputs,
    grid::CellPlaceIndex cell,
    Axis first_axis,
    Axis second_axis,
    int quarter
) {
  const grid::CellsAroundEdge around = grid::FindCellsAroundEdge(inputs.tables, cell, first_axis, second_axis, quarter);
  if (!around.is_same_size) {
    return true;
  }
  // NOLINTNEXTLINE(readability-use-anyofallof): GPU code cannot call the standard algorithms.
  for (const grid::CellPlaceIndex place : around.cells) {
    if (place.value != grid::kNoIndex && ComputeIsEdgeCellCrossed(inputs, place)) {
      return true;
    }
  }
  return false;
}

// The fit of one velocity axis of a cell: the four coefficients of its derivative along each axis.
struct AxisFit {
  FittedChange change{};
  grid::NearbyFaceList faces{};
};

// Finds the fit of the velocity of `axis` around the centre of the active cell at `cell`: the read faces of the cell's
// window, the solid point when `solid_point` has one for `axis` (a material's point only when the cell has a near face
// of that axis of its own), and ComputeFittedChangeFrom over them.
// Fails: kInternalFault (FindFittedFaces); kTooFewNearbyFaces when the positions have no four independent ones.
FLUIDITY_CPU_AND_GPU inline RatePointItemResult FindAxisFit(
    const EdgeShearInputs& inputs,
    grid::CellPlaceIndex cell,
    Axis axis,
    const FittedSolidPoint& solid_point,
    AxisFit& fit
) {
  const double cell_width =
      grid::ComputeCellWidth(inputs.tables.frame, grid::ToSizeLevel(inputs.tables, grid::ToCellBlockIndex(cell)));
  const Vec3 cell_centre = grid::ComputeCellCenter(inputs.tables, cell);
  const RatePointItemResult found = FindFittedFaces(inputs, cell, cell_centre, axis, &fit.faces);
  if (found.error != ViscosityError::kNone) {
    return found;
  }
  const int material_entry = solid_point.material_points[static_cast<int>(axis)].entry;
  const NearbyFacePosition& solid_position =
      solid_point.is_material ? solid_point.material_points[static_cast<int>(axis)].position : solid_point.position;
  const FittedPositionReader reader = {
      .inputs = &inputs,
      .faces = &fit.faces,
      .solid_position = &solid_position,
      .cell_centre = cell_centre,
      .cell_width = cell_width,
  };
  const bool has_solid_position = solid_point.is_found && (!solid_point.is_material || material_entry >= 0);
  const int position_count = fit.faces.count + (has_solid_position ? 1 : 0);
  // Assigned, not a designated initializer, for the reason at FittedPositionReader.
  RatePointItemResult fitted{};
  fitted.error = ComputeFittedChangeFrom(position_count, reader, cell_width, &fit.change);
  return fitted;
}

// Where the coefficients of a fitted shear point are gathered.
struct FittedShearTerms {
  FaceCoefficient entries[kMaxFittedShearCoefficients]{};  // NOLINT(modernize-avoid-c-arrays)
  int entry_count = 0;
  double rate_from_solids = 0;  // 1/s.
  SolidTermSet solids{};
};

// NOLINTBEGIN(bugprone-easily-swappable-parameters): the two axes are named at every call.
// Adds the four picks of `fit` along `derivative_axis`, with half the coefficient, to `terms`: a solved face adds its
// entry; a solid-flow face adds the entry with coefficient 0 and half the coefficient times the solid's flow through it
// (solid_volume_rate over its area) to rate_from_solids; the solid point of a solid adds no entry, only half the
// coefficient times its velocity along the fit's axis `velocity_axis` (ApplySolidTerm: a free solid's is the unknown R
// xi, kept in terms.solids; any other solid's known velocity is in rate_from_solids); the material's point adds the
// entry of the unknown of the cell's own near face of `velocity_axis` with the lowest face place
// (kFirstMaterialUnknown + its entry) with half the coefficient.
FLUIDITY_CPU_AND_GPU inline void ApplyFitTerms(
    const EdgeShearInputs& inputs,
    double cell_width,
    const AxisFit& fit,
    Axis velocity_axis,
    Axis derivative_axis,
    const FittedSolidPoint& solid_point,
    FittedShearTerms& terms
) {
  for (int pick = 0; pick < 4; ++pick) {
    const FaceCoefficient& picked = fit.change.per_axis[static_cast<int>(derivative_axis)][pick];
    const double half_coefficient = 0.5 * picked.coefficient;
    if (picked.face_piece_index.value == grid::kNoIndex && solid_point.is_material) {
      FaceCoefficient& entry = terms.entries[terms.entry_count];
      const int material_entry = solid_point.material_points[static_cast<int>(velocity_axis)].entry;
      entry.face_piece_index.value = kFirstMaterialUnknown + static_cast<std::uint32_t>(material_entry);
      entry.coefficient = half_coefficient;
      ++terms.entry_count;
      continue;
    }
    if (picked.face_piece_index.value == grid::kNoIndex) {
      ApplySolidTerm(
          inputs,
          solid_point.solid_index,
          half_coefficient,
          velocity_axis,
          solid_point.surface_point,
          math::ComputeAlongAxis(solid_point.velocity, velocity_axis),
          terms.solids,
          terms.rate_from_solids
      );
      continue;
    }
    double stored_coefficient = half_coefficient;
    if (ComputeEdgeFaceClass(inputs, picked.face_piece_index, cell_width) == EdgeFaceClass::kSolidFlowFace) {
      const double solid_flow_velocity = inputs.geometry.face_pieces[picked.face_piece_index.value].solid_volume_rate
          / grid::ComputeFaceArea(inputs.tables, picked.face_piece_index);
      terms.rate_from_solids += half_coefficient * solid_flow_velocity;
      stored_coefficient = 0.0;
    }
    FaceCoefficient& entry = terms.entries[terms.entry_count];
    entry.face_piece_index = picked.face_piece_index;
    entry.coefficient = stored_coefficient;
    ++terms.entry_count;
  }
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// The liquid volume of the quarters of the active cell at `cell` that join the fitted point of the axis pair, added in
// quarter order (m3): the quarters with liquid whose edge is no edge shear point (ComputeIsQuarterFitted).
FLUIDITY_CPU_AND_GPU inline double ComputeJoinedQuarterVolume(
    const EdgeShearInputs& inputs,
    grid::CellPlaceIndex cell,
    Axis first_axis,
    Axis second_axis
) {
  const pressure::CellEighthGeometry& eighths = inputs.geometry.cell_eighths[cell.value];
  double joined_volume = 0.0;
  for (int quarter = 0; quarter < 4; ++quarter) {
    const double quarter_volume = ComputeQuarterVolume(
        eighths,
        first_axis,
        second_axis,
        static_cast<unsigned>(quarter % 2),
        static_cast<unsigned>(quarter / 2)
    );
    if (quarter_volume > 0.0 && ComputeIsQuarterFitted(inputs, cell, first_axis, second_axis, quarter)) {
      joined_volume += quarter_volume;
    }
  }
  return joined_volume;
}

// The fits of the axes of one pair of a cell, each made on first use and kept for the other pairs.
struct CellAxisFits {
  AxisFit fits[3]{};  // NOLINT(modernize-avoid-c-arrays)
  bool is_made[3] = {false, false, false};  // NOLINT(modernize-avoid-c-arrays)
};

// Makes the fits of `first_axis` and `second_axis` that `cell_fits` does not hold yet (FindAxisFit).
// Fails: as FindAxisFit.
FLUIDITY_CPU_AND_GPU inline RatePointItemResult FindFitsOfPair(
    const EdgeShearInputs& inputs,
    grid::CellPlaceIndex cell,
    Axis first_axis,
    Axis second_axis,
    const FittedSolidPoint& solid_point,
    CellAxisFits& cell_fits
) {
  for (int fit_side = 0; fit_side < 2; ++fit_side) {
    const int fit_number = static_cast<int>(fit_side == 0 ? first_axis : second_axis);
    if (cell_fits.is_made[fit_number]) {
      continue;
    }
    const Axis fit_axis = fit_side == 0 ? first_axis : second_axis;
    const RatePointItemResult fit_item = FindAxisFit(inputs, cell, fit_axis, solid_point, cell_fits.fits[fit_number]);
    if (fit_item.error != ViscosityError::kNone) {
      return fit_item;
    }
    cell_fits.is_made[fit_number] = true;
  }
  return {};
}

// Checks that every coefficient and rate_from_solids of `terms` is finite, and sorts the entries by ascending face
// place (insertion sort: at most eight entries).
// Fails: kNotFinite (magnitude the first value that is not).
FLUIDITY_CPU_AND_GPU inline RatePointItemResult CheckAndSortFittedTerms(FittedShearTerms& terms) {
  if (!math::IsFinite(terms.rate_from_solids)) {
    return {.error = ViscosityError::kNotFinite, .magnitude = terms.rate_from_solids};
  }
  for (int entry = 0; entry < terms.entry_count; ++entry) {
    if (!math::IsFinite(terms.entries[entry].coefficient)) {
      return {.error = ViscosityError::kNotFinite, .magnitude = terms.entries[entry].coefficient};
    }
  }
  for (int entry = 1; entry < terms.entry_count; ++entry) {
    const FaceCoefficient moving = terms.entries[entry];
    int position = entry;
    while (position > 0 && terms.entries[position - 1].face_piece_index.value > moving.face_piece_index.value) {
      terms.entries[position] = terms.entries[position - 1];
      --position;
    }
    terms.entries[position] = moving;
  }
  return {};
}

// Builds the fitted shear points of the active cell at `cell`: for each axis pair in the order XY, XZ, YZ, one point
// when a quarter of the cell joins it.
//
// Method: a quarter joins when ComputeIsQuarterFitted and it holds liquid (ComputeQuarterVolume above 0). The weight
//   is 4 x the cell's own viscosity x the sum of the joined quarter volumes, added in quarter order; a weight that is
//   not above 0 makes no point. The shear rate of the pair (f, s) is half the derivative along s of the fit of the
//   velocity of axis f plus half the derivative along f of the fit of the velocity of axis s (FindAxisFit, each fit
//   made once and reused by the pairs that need it). Each pick adds an entry with half its coefficient (ApplyFitTerms).
//   The entries are by ascending face place; a zero coefficient of the fit keeps its entry.
// Units: coefficients in 1/m, rate_from_solids in 1/s, the weight in kg m2/s.
// Fails: kTooFewNearbyFaces, kInternalFault  from the fit (points holds the points made before)
//        kInternalFault                      a point reads three distinct solids (SolidTermSet::is_over_full)
//        kNotFinite                          the weight, a coefficient or rate_from_solids is not finite
// Requires: `cell` is an active place of the range (its cell_viscosity is written).
FLUIDITY_CPU_AND_GPU inline RatePointItemResult
BuildFittedPointsOfCell(const EdgeShearInputs& inputs, grid::CellPlaceIndex cell, CellFittedPoints& points) {
  points.point_count = 0;
  points.coefficient_count = 0;
  const double cell_width =
      grid::ComputeCellWidth(inputs.tables.frame, grid::ToSizeLevel(inputs.tables, grid::ToCellBlockIndex(cell)));
  const FittedSolidPoint solid_point = FindFittedSolidPoint(inputs, cell);
  CellAxisFits cell_fits;
  for (int pair_number = 0; pair_number < 3; ++pair_number) {
    const Axis first_axis = pair_number == 2 ? Axis::kY : Axis::kX;
    const Axis second_axis = pair_number == 0 ? Axis::kY : Axis::kZ;
    const double weight =
        4.0 * inputs.cell_viscosity[cell.value] * ComputeJoinedQuarterVolume(inputs, cell, first_axis, second_axis);
    if (!math::IsFinite(weight)) {
      return {.error = ViscosityError::kNotFinite, .magnitude = weight};
    }
    if (!(weight > 0.0)) {
      continue;
    }
    const RatePointItemResult fits_item = FindFitsOfPair(inputs, cell, first_axis, second_axis, solid_point, cell_fits);
    if (fits_item.error != ViscosityError::kNone) {
      return fits_item;
    }
    FittedShearTerms terms;
    ApplyFitTerms(
        inputs,
        cell_width,
        cell_fits.fits[static_cast<int>(first_axis)],
        first_axis,
        second_axis,
        solid_point,
        terms
    );
    ApplyFitTerms(
        inputs,
        cell_width,
        cell_fits.fits[static_cast<int>(second_axis)],
        second_axis,
        first_axis,
        solid_point,
        terms
    );
    if (terms.solids.is_over_full) {
      return {.error = ViscosityError::kInternalFault};
    }
    const PointSolid point_solid = ApplyFinalSolidTerms(inputs, terms.solids, terms.rate_from_solids);
    const RatePointItemResult terms_item = CheckAndSortFittedTerms(terms);
    if (terms_item.error != ViscosityError::kNone) {
      return terms_item;
    }
    FittedShearPoint& made = points.points[points.point_count];
    for (int entry = 0; entry < terms.entry_count; ++entry) {
      made.coefficients[entry] = terms.entries[entry];
    }
    made.solid = point_solid;
    made.is_made = true;
    made.point = {
        .kind = RatePointKind::kFittedShear,
        .first_axis = first_axis,
        .second_axis = second_axis,
        .cell = grid::ToCellId(inputs.tables, cell),
        .first_coefficient = 0,
        .coefficient_count = terms.entry_count,
        .point_weight = weight,
        .rate_from_solids = terms.rate_from_solids,
    };
    ++points.point_count;
    points.coefficient_count += terms.entry_count;
  }
  return {};
}

// Gives the faces of a cell's three stretch points that have no face inertia their value (a face with no inertia is
// given, not solved): the stored coefficient becomes 0, the entry stays, and coefficient x velocity_before_pressure of
// the face goes into the point's rate_from_solids. A face with inertia and a near face's unknown
// (kFirstMaterialUnknown and above) are left as they are.
// Fails: kNotFinite when the new rate_from_solids is not finite (magnitude the value).
// Requires: `points` are the three stretch points of one cell, `coefficients` the array they index into.
FLUIDITY_CPU_AND_GPU inline RatePointItemResult
ApplyGivenStretchFaces(const EdgeShearInputs& inputs, DeformationRatePoint* points, FaceCoefficient* coefficients) {
  for (int point_number = 0; point_number < 3; ++point_number) {
    DeformationRatePoint& point = points[point_number];
    double given_rate = 0.0;
    for (std::int32_t entry = 0; entry < point.coefficient_count; ++entry) {
      FaceCoefficient& stored = coefficients[point.first_coefficient + entry];
      const bool is_material_unknown = stored.face_piece_index.value >= kFirstMaterialUnknown;
      if (is_material_unknown || ComputeHasFaceInertia(inputs, stored.face_piece_index)) {
        continue;
      }
      given_rate += stored.coefficient * inputs.velocity_before_pressure[stored.face_piece_index.value];
      stored.coefficient = 0.0;
    }
    const double rate_from_solids = point.rate_from_solids + given_rate;
    if (!math::IsFinite(rate_from_solids)) {
      return {.error = ViscosityError::kNotFinite, .magnitude = rate_from_solids};
    }
    point.rate_from_solids = rate_from_solids;
  }
  return {};
}

// Scales the stored coefficients of a rate point in place by sqrt(step_duration x point_weight) (the viscous
// operator reads them scaled). rate_from_solids stays unscaled.
// Fails: kNotFinite when a scaled coefficient is not finite (face_place the coefficient's face, magnitude the value);
//   no coefficient of the point is written then.
FLUIDITY_CPU_AND_GPU inline RatePointItemResult
ApplyCoefficientScale(const DeformationRatePoint& point, FaceCoefficient* coefficients, double step_duration) {
  const double scale = math::Sqrt(step_duration * point.point_weight);
  // Step 1: find the first scaled coefficient that is not finite, before any is written, so a failing point keeps its
  // stored values and the same call, run again, gives the same failure.
  for (std::int32_t entry = 0; entry < point.coefficient_count; ++entry) {
    const FaceCoefficient& stored = coefficients[point.first_coefficient + entry];
    const double scaled = stored.coefficient * scale;
    if (!math::IsFinite(scaled)) {
      return {.error = ViscosityError::kNotFinite, .face_place = stored.face_piece_index.value, .magnitude = scaled};
    }
  }
  // Step 2: write them.
  for (std::int32_t entry = 0; entry < point.coefficient_count; ++entry) {
    FaceCoefficient& stored = coefficients[point.first_coefficient + entry];
    stored.coefficient = stored.coefficient * scale;
  }
  return {};
}

}  // namespace fluidity::viscosity
