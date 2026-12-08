// The per-item steps that find the face pieces crossed by the boundary between two liquids that do not mix.
//
// Purpose: give each face place of FindMaterialBoundaries one function, so the CPU loop and the GPU half decide the
//   same pieces, write the same entries and find the same first failure.
//
// Idea: a face piece is crossed when it lies between two liquid cells, one holds each of the two materials, and the
//   distance to the boundary of the two materials has a different sign at their centres. That distance is half the
//   difference of the two materials' own distance fields, (distance of the low material - distance of the high
//   material) / 2, negative on the low material's side. The low material is the one with the smaller material index.
//   The low cell is the cell on the low-coordinate side of the piece. The two are unrelated: either material can be in
//   the low cell. A cell holds a material when that material's distance at its centre is below 0; a cell of a third
//   liquid holds neither, so a third liquid between the two never makes a crossed piece. The share of the piece's
//   pressure distance that lies in the low cell's liquid is where the line between the centres meets the zero of the
//   boundary distance, counted from the low centre. The curvature is read where the line meets that zero, the crossing
//   point: the curvature of the boundary distance at the low cell's centre and at the high cell's centre, each from
//   that cell's own records at its own width, weighted by the unraised share of the line, (1 - share) for the low cell
//   and share for the high cell. The curvature at a centre is the curvature of the surface where the boundary distance
//   is 0, seen from its negative side, the low material's; it is negated when the low cell is on the positive side, and
//   then it is positive exactly when the liquid of the low cell bulges out. Example: an oil drop (material 1) in water
//   (material 0), the boundary distance R - r. At the drop's high-coordinate side the low cell is oil with a positive
//   value; the curvature of R - r is -2 / r, negated to +2 / r. At the drop's low-coordinate side the low cell is water
//   with a negative value; -2 / r is kept. A failing item is reported with its pass and its face place. The item
//   returns its failure key (ToPressureFailureKey of the pass, the face place, detail 0 of 1), so a GPU half can keep
//   the smallest.
//
// Words:
//   boundary distance  (distance of the low material - distance of the high material) / 2, m; negative on the low
//                      material's side
//   crossed piece      a face piece between two kLiquid cells, one holding each material, whose boundary distances at
//                      the centres differ in sign
// Owns:    kPassCrossedPieces, kCrossedPieceDestination, kOtherPieceDestination, kCrossedPieceDestinationCount,
//          MaterialBoundaryCall, ComputeBoundaryDistance, ComputeIsOnLowMaterialSide,
//          ComputeIsPieceCrossed, DistancesToTheTwoMaterials, ComputeHoldTheTwoMaterials, ComputeUnraisedLowShare,
//          ComputeLowShare, LowCellSide, ToLowCellSide, ComputeBoundaryCurvature, ComputeCellBoundaryCurvature,
//          CrossedPieceResult, ComputeCrossedPieceAt, ComputeMaterialBoundaryFailureKey, ToMaterialBoundaryItemFailure,
//          ApplyCrossedPieceChoiceAt, ApplyCrossedPieceEntryAt, FindMaterialBoundaryFailureIfKeyMatches
// Uses:    FLUIDITY_CPU_AND_GPU (base/cpu_and_gpu.h), math::IsFinite (base/scalar_math.h), GridTables,
//          ComputeCellWidth, ToSizeLevel, FindCellLow, FindCellHigh (grid/grid_tables.h), the id types
//          (grid/grid_ids.h), FacePieceGeometry, FacePieceEnds (pressure/geometry_types.h), kMinLiquidShare
//          (pressure/geometry_clip_math.h), MaterialBoundary (pressure/pressure_equation_types.h), PressureError,
//          PressureFailure (pressure/pressure_error.h), ToPressureFailureKey, kFailureKeyPassLimit
//          (pressure/pressure_status_record.h), DistancesAtCurvaturePoints, ComputeSurfaceCurvature,
//          kCurvaturePointCount (pressure/surface_tension.h), CurvatureCall, FindRecordOfCell
//          (pressure/liquid_surface_steps.h)
// Used by: the CPU half of FindMaterialBoundaries (pressure/material_boundary_cpu.cc), its GPU half
//          (pressure/material_boundary_gpu.cu) and the tests of the steps
// Read:    docs/method-paper/fluidity-method.typ <sec-liquid-surface>

#pragma once

#include <cstdint>

#include "fluidity/base/cpu_and_gpu.h"
#include "fluidity/base/scalar_math.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/pressure/geometry_clip_math.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/liquid_surface_steps.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_status_record.h"
#include "fluidity/pressure/surface_tension.h"

namespace fluidity::pressure {

// The corner arrays are plain C arrays, as in surface_tension.h: the CUDA compiler does not index a std::array.
// NOLINTBEGIN(modernize-avoid-c-arrays)

// The one pass of the items of FindMaterialBoundaries, as the failure key names it: the crossed pieces (face place).
inline constexpr std::uint32_t kPassCrossedPieces = 1;
static_assert(kPassCrossedPieces < kFailureKeyPassLimit, "a pass number must fit the failure key");

// The destinations of the GPU half's compaction (BuildGroupsByDestination): group 0 is the crossed pieces, group 1
// every other face place of the range.
inline constexpr std::uint32_t kCrossedPieceDestination = 0;
inline constexpr std::uint32_t kOtherPieceDestination = 1;
inline constexpr std::uint32_t kCrossedPieceDestinationCount = 2;

// Everything the per-item functions read, valid on the processor the functions run on.
struct MaterialBoundaryCall {
  grid::GridTables tables{};
  grid::CellBlockRange blocks{};  // The range: the face places of these blocks are the items.
  const FacePieceGeometry* face_pieces = nullptr;  // By face place. Read: the ends of each piece.
  // m, by cell place of the whole grid: the distance to the surface of the low material's and of the high material's
  // particles only, at each cell centre. Read, also for the cell across a face piece of the range.
  const double* low_material_centre_distance = nullptr;
  const double* high_material_centre_distance = nullptr;
  // The curvature cells of each field, ascending cell_index (only records and record_count are read). Read when
  // surface_tension is above 0.
  CurvatureCall low_material_points{};
  CurvatureCall high_material_points{};
  double surface_tension = 0;  // N/m, finite and not negative. 0 skips the curvature.
};

// The distance to the boundary of two liquid materials at a point, in m: (distance of the low material - distance of
// the high material) / 2. Negative where the low material is nearer, positive where the high material is.
// distance_to_low_material, distance_to_high_material: m, each the distance to the surface of that material's particles
// only.
FLUIDITY_CPU_AND_GPU constexpr double
ComputeBoundaryDistance(double distance_to_low_material, double distance_to_high_material) noexcept {
  return (distance_to_low_material - distance_to_high_material) / 2.0;
}

// Says whether a boundary distance (m) is on the low material's side: 0 or below. The value 0 is on the low material's
// side, so each value is on exactly one side and two values on different sides always differ.
FLUIDITY_CPU_AND_GPU constexpr bool ComputeIsOnLowMaterialSide(double boundary_distance) noexcept {
  return boundary_distance <= 0.0;
}

// Says whether the boundary crosses the line between two cell centres: exactly one of the two boundary distances (m) is
// on the low material's side. A NaN is on the high side, so callers check that both values are finite first.
FLUIDITY_CPU_AND_GPU constexpr bool
ComputeIsPieceCrossed(double boundary_distance_at_low_cell, double boundary_distance_at_high_cell) noexcept {
  return ComputeIsOnLowMaterialSide(boundary_distance_at_low_cell)
      != ComputeIsOnLowMaterialSide(boundary_distance_at_high_cell);
}

// The two distances at one cell's centre, m: the distance to the surface of the low material's particles only and of
// the high material's particles only.
struct DistancesToTheTwoMaterials {
  double to_low_material = 0;
  double to_high_material = 0;
};

// Says whether the two cells across a piece hold one material each: one centre is inside the low material (its distance
// is below 0) and the other inside the high material. Either cell can hold either material. A cell of a third liquid,
// or of one of the two materials but not inside it (both distances at or above 0), holds neither.
FLUIDITY_CPU_AND_GPU constexpr bool ComputeHoldTheTwoMaterials(
    const DistancesToTheTwoMaterials& low_cell,
    const DistancesToTheTwoMaterials& high_cell
) noexcept {
  const bool is_low_material_in_low_cell = low_cell.to_low_material < 0.0 && high_cell.to_high_material < 0.0;
  const bool is_low_material_in_high_cell = high_cell.to_low_material < 0.0 && low_cell.to_high_material < 0.0;
  return is_low_material_in_low_cell || is_low_material_in_high_cell;
}

// The share of the line between the two centres that lies in the low cell's liquid, from the low centre to the zero of
// the boundary distance: b_low_cell / (b_low_cell - b_high_cell). No unit. It is the weight of the curvatures at the
// crossing point; the pressure distance uses ComputeLowShare, which raises it.
// boundary_distance_at_low_cell, boundary_distance_at_high_cell: m, finite and on different sides (see
// ComputeIsPieceCrossed). They have opposite signs, or one is 0 and the other above 0 (a 0 is on the low side), so the
// quotient is in [0, 1], and the denominator is not 0.
// Example: -0.0125 m and 0.0375 m give 0.0125 / 0.05 = 0.25; 0.0375 m and -0.0125 m give 0.75.
FLUIDITY_CPU_AND_GPU constexpr double
ComputeUnraisedLowShare(double boundary_distance_at_low_cell, double boundary_distance_at_high_cell) noexcept {
  return boundary_distance_at_low_cell / (boundary_distance_at_low_cell - boundary_distance_at_high_cell);
}

// The unraised share, raised to at least kMinLiquidShare: the low cell's part of the pressure distance. No unit.
// The floor is on the low part only, as the design words it: seen from the other side of the same piece (the low cell
// and the high cell swapped, so the share is 1 minus this one) the part 0.01 is raised to 0.05 on the low side, while
// 0.99 on the other stays. A mirrored scene therefore gives another face density; that is the design's rule, kept.
// Same inputs as ComputeUnraisedLowShare.
// Example: -0.0125 m and 0.0375 m give 0.25; 0.0375 m and -0.0125 m give 0.75; -0.001 m and 0.1 m give 0.0099 and are
//   raised to 0.05.
FLUIDITY_CPU_AND_GPU constexpr double
ComputeLowShare(double boundary_distance_at_low_cell, double boundary_distance_at_high_cell) noexcept {
  const double share = ComputeUnraisedLowShare(boundary_distance_at_low_cell, boundary_distance_at_high_cell);
  return share < kMinLiquidShare ? kMinLiquidShare : share;
}

// Which material's side the low cell of a piece is on: the sign that makes a curvature positive when the low cell's
// liquid bulges out. kOnLowMaterialSide keeps the curvature of the zero surface seen from the low material's side,
// kOnHighMaterialSide negates it.
enum class LowCellSide : std::uint8_t {
  kOnLowMaterialSide,
  kOnHighMaterialSide,
};

// The side of the low cell, from its boundary distance (m): 0 or below is the low material's side.
FLUIDITY_CPU_AND_GPU constexpr LowCellSide ToLowCellSide(double boundary_distance_at_low_cell) noexcept {
  return ComputeIsOnLowMaterialSide(boundary_distance_at_low_cell) ? LowCellSide::kOnLowMaterialSide
                                                                   : LowCellSide::kOnHighMaterialSide;
}

// The curvature of the boundary at the centre of one of the two cells of a piece, in 1/m, positive when the low cell's
// liquid bulges out.
// Method: ComputeSurfaceCurvature of the boundary distance at the cell's centre and at its 18 curvature points gives
//   the curvature of the surface where the boundary distance is 0, seen from its negative side, the low material's; it
//   is negated when the piece's low cell is on the high material's side (kOnHighMaterialSide). The sign is
//   the low cell's for both cells of the piece, so the values of the two cells blend.
// boundary_distance_at_cell: m, at the cell's centre. boundary_distance_around: m, the boundary distance at the 18
// curvature points in the order of ToCurvaturePointOffset. cell_width: m, this cell's width, above 0.
// low_cell_side: the side of the piece's low cell (not necessarily this cell), from ToLowCellSide of its centre value.
// surface_curvature: not null; written on kNone only.
// Returns: kNone; kNotFinite or kSurfaceDirectionUnclear as ComputeSurfaceCurvature.
FLUIDITY_CPU_AND_GPU inline PressureError ComputeBoundaryCurvature(
    double boundary_distance_at_cell,
    const double boundary_distance_around[kCurvaturePointCount],
    double cell_width,
    LowCellSide low_cell_side,
    double* surface_curvature
) noexcept {
  double zero_surface_curvature = 0;
  const PressureError error =
      ComputeSurfaceCurvature(boundary_distance_at_cell, boundary_distance_around, cell_width, &zero_surface_curvature);
  if (error != PressureError::kNone) {
    return error;
  }
  *surface_curvature =
      low_cell_side == LowCellSide::kOnLowMaterialSide ? zero_surface_curvature : -zero_surface_curvature;
  return PressureError::kNone;
}

// The records of one cell in the two fields, and whether they could be found.
struct CellBoundaryRecords {
  const DistancesAtCurvaturePoints* low_material = nullptr;  // Meaningful when error is kNone.
  const DistancesAtCurvaturePoints* high_material = nullptr;  // Meaningful when error is kNone.
  // kNone; kBadInput (the cell's block is outside the range, so its records are not in the fields); kInternalFault (the
  // block is in the range and a field has no record for the cell).
  PressureError error = PressureError::kNone;
};

// Finds the records of the cell `cell` in the low material's field and in the high material's field.
FLUIDITY_CPU_AND_GPU inline CellBoundaryRecords
FindBoundaryRecordsOfCell(const MaterialBoundaryCall& call, grid::CellPlaceIndex cell) noexcept {
  CellBoundaryRecords found;
  const grid::CellBlockIndex block = grid::ToCellBlockIndex(cell);
  const bool is_cell_in_range =
      block.value >= call.blocks.first_block && block.value - call.blocks.first_block < call.blocks.block_count;
  if (!is_cell_in_range) {
    found.error = PressureError::kBadInput;
    return found;
  }
  found.low_material = FindRecordOfCell(call.low_material_points, cell.value);
  found.high_material = FindRecordOfCell(call.high_material_points, cell.value);
  if (found.low_material == nullptr || found.high_material == nullptr) {
    found.error = PressureError::kInternalFault;
  }
  return found;
}

// The boundary distance at the centre of the cell whose records are `records`, in m: ComputeBoundaryDistance of the two
// fields' smoothed centre distances. Requires: records.error is kNone.
FLUIDITY_CPU_AND_GPU constexpr double ComputeSmoothedBoundaryDistanceAtCentre(
    const CellBoundaryRecords& records
) noexcept {
  return ComputeBoundaryDistance(records.low_material->centre_distance, records.high_material->centre_distance);
}

// The curvature of the boundary at one cell of a piece, read from that cell's records in the two fields at the cell's
// own width (ComputeBoundaryCurvature of them), with the smoothed boundary distance at the centre as the centre of the
// second differences, so they difference one field. Returns kInternalFault for a cell block the grid does not have,
// else the result of ComputeBoundaryCurvature. surface_curvature is written on kNone only. Requires: records.error is
// kNone, the records of `cell`.
FLUIDITY_CPU_AND_GPU inline PressureError ComputeCellBoundaryCurvature(
    const MaterialBoundaryCall& call,
    grid::CellPlaceIndex cell,
    const CellBoundaryRecords& records,
    LowCellSide low_cell_side,
    double* surface_curvature
) noexcept {
  const grid::CellBlockIndex block = grid::ToCellBlockIndex(cell);
  if (block.value >= call.tables.block_count) {
    return PressureError::kInternalFault;
  }
  double boundary_distance_around[kCurvaturePointCount];
  for (int point = 0; point < kCurvaturePointCount; ++point) {
    boundary_distance_around[point] =
        ComputeBoundaryDistance(records.low_material->distance[point], records.high_material->distance[point]);
  }
  const double cell_width = grid::ComputeCellWidth(call.tables.frame, grid::ToSizeLevel(call.tables, block));
  return ComputeBoundaryCurvature(
      ComputeSmoothedBoundaryDistanceAtCentre(records),
      boundary_distance_around,
      cell_width,
      low_cell_side,
      surface_curvature
  );
}

// The entry of one face place, and whether it is crossed.
struct CrossedPieceResult {
  bool is_crossed = false;
  MaterialBoundary boundary{};  // Meaningful when error is kNone and is_crossed.
  // kNone; kNotFinite (a centre distance or a curvature point that is not finite); kSurfaceDirectionUnclear
  // (ComputeBoundaryCurvature); kBadInput (the low cell or the high cell lies in a block outside the range, so its
  // curvature points are not in the fields); kInternalFault (a place of a block the grid does not have, a
  // kLiquidToLiquid piece whose cell the tables do not give, or a crossed piece whose low cell or high cell has no
  // record in a field although its block is in the range).
  PressureError error = PressureError::kNone;
};

// Finds out whether the face piece at `face_place` is crossed and, if it is, its entry: low_share, surface_tension and
// surface_curvature (0 without a surface tension). A piece whose ends are not kLiquidToLiquid is not crossed, and
// neither is one whose cells do not hold the two materials, one each (ComputeHoldTheTwoMaterials), whatever sign the
// boundary distance has.
// The curvature is that at the crossing point: (1 - u) x the low cell's + u x the high cell's, with u the unraised
// share (ComputeUnraisedLowShare), not the raised low_share, which is for the pressure distance only.
// Requires: call.face_pieces and the two centre arrays hold the places read; with call.surface_tension above 0 the two
// point lists hold the low cell and the high cell of every crossed piece of the range.
FLUIDITY_CPU_AND_GPU inline CrossedPieceResult
ComputeCrossedPieceAt(const MaterialBoundaryCall& call, std::uint32_t face_place) noexcept {
  CrossedPieceResult result;
  const grid::FacePlaceIndex face = {.value = face_place};
  if (grid::ToCellBlockIndex(face).value >= call.tables.block_count) {
    result.error = PressureError::kInternalFault;
    return result;
  }
  if (call.face_pieces[face_place].ends != FacePieceEnds::kLiquidToLiquid) {
    return result;
  }
  const grid::CellPlaceIndex low_cell = grid::FindCellLow(call.tables, face);
  const grid::CellPlaceIndex high_cell = grid::FindCellHigh(call.tables, face);
  if (low_cell.value == grid::kNoIndex || high_cell.value == grid::kNoIndex) {
    result.error = PressureError::kInternalFault;
    return result;
  }
  const double low_cell_low_material = call.low_material_centre_distance[low_cell.value];
  const double low_cell_high_material = call.high_material_centre_distance[low_cell.value];
  const double high_cell_low_material = call.low_material_centre_distance[high_cell.value];
  const double high_cell_high_material = call.high_material_centre_distance[high_cell.value];
  const bool are_finite = math::IsFinite(low_cell_low_material) && math::IsFinite(low_cell_high_material)
      && math::IsFinite(high_cell_low_material) && math::IsFinite(high_cell_high_material);
  if (!are_finite) {
    result.error = PressureError::kNotFinite;
    return result;
  }
  const double boundary_distance_at_low_cell = ComputeBoundaryDistance(low_cell_low_material, low_cell_high_material);
  const double boundary_distance_at_high_cell =
      ComputeBoundaryDistance(high_cell_low_material, high_cell_high_material);
  const bool are_cells_of_the_two_materials = ComputeHoldTheTwoMaterials(
      {.to_low_material = low_cell_low_material, .to_high_material = low_cell_high_material},
      {.to_low_material = high_cell_low_material, .to_high_material = high_cell_high_material}
  );
  if (!are_cells_of_the_two_materials
      || !ComputeIsPieceCrossed(boundary_distance_at_low_cell, boundary_distance_at_high_cell)) {
    return result;
  }
  result.is_crossed = true;
  result.boundary.face_piece_index = face;
  result.boundary.low_share = ComputeLowShare(boundary_distance_at_low_cell, boundary_distance_at_high_cell);
  result.boundary.surface_tension = call.surface_tension;
  if (!(call.surface_tension > 0.0)) {
    return result;
  }
  // The records of the two cells, the low cell's first.
  const CellBoundaryRecords low_cell_records = FindBoundaryRecordsOfCell(call, low_cell);
  if (low_cell_records.error != PressureError::kNone) {
    result.error = low_cell_records.error;
    return result;
  }
  const CellBoundaryRecords high_cell_records = FindBoundaryRecordsOfCell(call, high_cell);
  if (high_cell_records.error != PressureError::kNone) {
    result.error = high_cell_records.error;
    return result;
  }
  // The shares come from the smoothed boundary distances at the two centres when both stay on the sides of the present
  // ones (a smoothed value across 0 would put the crossing outside the line between the centres), else from the present
  // ones; the second differences of each cell below always have their own smoothed centre.
  const double smoothed_distance_at_low_cell = ComputeSmoothedBoundaryDistanceAtCentre(low_cell_records);
  const double smoothed_distance_at_high_cell = ComputeSmoothedBoundaryDistanceAtCentre(high_cell_records);
  const bool are_smoothed_finite =
      math::IsFinite(smoothed_distance_at_low_cell) && math::IsFinite(smoothed_distance_at_high_cell);
  const bool is_smoothed_crossing_kept = are_smoothed_finite
      && ComputeIsPieceCrossed(smoothed_distance_at_low_cell, smoothed_distance_at_high_cell)
      && ComputeIsOnLowMaterialSide(smoothed_distance_at_low_cell)
          == ComputeIsOnLowMaterialSide(boundary_distance_at_low_cell);
  const double share_distance_at_low_cell =
      is_smoothed_crossing_kept ? smoothed_distance_at_low_cell : boundary_distance_at_low_cell;
  const double share_distance_at_high_cell =
      is_smoothed_crossing_kept ? smoothed_distance_at_high_cell : boundary_distance_at_high_cell;
  result.boundary.low_share = ComputeLowShare(share_distance_at_low_cell, share_distance_at_high_cell);
  // The curvature at the crossing point: the low cell's and the high cell's, each at its own width, weighted by the
  // unraised share. The sign is the low cell's liquid's for both.
  const LowCellSide low_cell_side = ToLowCellSide(boundary_distance_at_low_cell);
  double low_cell_curvature = 0;
  result.error = ComputeCellBoundaryCurvature(call, low_cell, low_cell_records, low_cell_side, &low_cell_curvature);
  if (result.error != PressureError::kNone) {
    return result;
  }
  double high_cell_curvature = 0;
  result.error = ComputeCellBoundaryCurvature(call, high_cell, high_cell_records, low_cell_side, &high_cell_curvature);
  if (result.error != PressureError::kNone) {
    return result;
  }
  const double unraised_share = ComputeUnraisedLowShare(share_distance_at_low_cell, share_distance_at_high_cell);
  result.boundary.surface_curvature =
      ((1.0 - unraised_share) * low_cell_curvature) + (unraised_share * high_cell_curvature);
  return result;
}

// The failure key of the item at face place `face_place`: ToPressureFailureKey of kPassCrossedPieces with 1 detail for
// each place.
FLUIDITY_CPU_AND_GPU constexpr std::uint64_t ComputeMaterialBoundaryFailureKey(std::uint64_t face_place) noexcept {
  return ToPressureFailureKey(kPassCrossedPieces, face_place, 0, 1);
}

// The failure of the item at face place `face_place` whose step returned `error`: face_piece_index is the place.
// Requires: error is not kNone.
FLUIDITY_CPU_AND_GPU constexpr PressureFailure
ToMaterialBoundaryItemFailure(PressureError error, std::uint32_t face_place) noexcept {
  return {.error = error, .face_piece_index = {.value = face_place}};
}

// The first step of the GPU half's two: decides the face place `face_place` and writes where its piece goes. Writes
// kCrossedPieceDestination to *destination_of_item when the piece is crossed and kOtherPieceDestination otherwise,
// a failing item included; returns the failure key of the item (ComputeMaterialBoundaryFailureKey) when
// ComputeCrossedPieceAt reports an error, else kNoFailureKey. Writes no entry, so the grouping that follows lists the
// crossed pieces in ascending face place and the second step writes the entries in that order.
// destination_of_item: not null; the item's own value, one 32-bit value for each face place of the range.
// Requires: as ComputeCrossedPieceAt.
FLUIDITY_CPU_AND_GPU inline std::uint64_t ApplyCrossedPieceChoiceAt(
    const MaterialBoundaryCall& call,
    std::uint32_t face_place,
    std::uint32_t* destination_of_item
) noexcept {
  const CrossedPieceResult result = ComputeCrossedPieceAt(call, face_place);
  if (result.error != PressureError::kNone) {
    *destination_of_item = kOtherPieceDestination;
    return ComputeMaterialBoundaryFailureKey(face_place);
  }
  *destination_of_item = result.is_crossed ? kCrossedPieceDestination : kOtherPieceDestination;
  return kNoFailureKey;
}

// The second step of the GPU half: writes the entry of the crossed piece at face place `face_place` to *entry. The
// piece was found crossed by ApplyCrossedPieceChoiceAt, and this step runs ComputeCrossedPieceAt again, so the bytes
// are the CPU half's. Returns kNoFailureKey, or kInternalFaultFailureKey when the piece is not crossed or fails, which
// no call gives: the choice just found it crossed and the arrays are not changed between the two steps. entry: not
// null; written only when the piece is crossed and does not fail.
FLUIDITY_CPU_AND_GPU inline std::uint64_t
ApplyCrossedPieceEntryAt(const MaterialBoundaryCall& call, std::uint32_t face_place, MaterialBoundary* entry) noexcept {
  const CrossedPieceResult result = ComputeCrossedPieceAt(call, face_place);
  if (result.error != PressureError::kNone || !result.is_crossed) {
    return kInternalFaultFailureKey;
  }
  *entry = result.boundary;
  return kNoFailureKey;
}

// The failure of the item at `face_place` when its failure key equals `failure_key`, else the default PressureFailure
// (error kNone). Compares the key first, so only the thread that holds the key runs the item again. Writes no array.
// The CPU half and the second launch of the GPU half build a failure from here, so both give the same fields.
FLUIDITY_CPU_AND_GPU inline PressureFailure FindMaterialBoundaryFailureIfKeyMatches(
    const MaterialBoundaryCall& call,
    std::uint32_t face_place,
    std::uint64_t failure_key
) noexcept {
  if (ComputeMaterialBoundaryFailureKey(face_place) != failure_key) {
    return {};
  }
  const PressureError error = ComputeCrossedPieceAt(call, face_place).error;
  if (error == PressureError::kNone) {
    return {};
  }
  return ToMaterialBoundaryItemFailure(error, face_place);
}

// NOLINTEND(modernize-avoid-c-arrays)

}  // namespace fluidity::pressure
