// The per-item steps that find the face pieces crossed by the boundary between two liquids that do not mix.
//
// Purpose: give each face place of FindMaterialBoundaries one function, so the CPU loop and a later GPU half decide the
//   same pieces, write the same entries and find the same first failure.
//
// Idea: a face piece is crossed when it lies between two liquid cells and the distance to the boundary of the two
//   materials has a different sign at their centres. That distance is half the difference of the two materials' own
//   distance fields, (distance of the low material - distance of the high material) / 2, negative on the low
//   material's side. The low material is the one with the smaller material index. The low cell is the cell on the
//   low-coordinate side of the piece. The two are unrelated: either material can be in the low cell. The share of the
//   piece's pressure distance that lies in the low cell's liquid is where the line between the centres meets the
//   zero of the boundary distance, counted from the low centre. The curvature is the curvature of the boundary
//   distance at the low cell. It is the curvature of the surface where the boundary distance is 0, seen from its
//   negative side, the low material's, so it is negated when the low cell is on the positive side, and then it is
//   positive exactly when the liquid of the low cell bulges out. Example: an oil drop (material 1) in water (material
//   0), the boundary distance R - r. At the drop's high-coordinate side the low cell is oil with a positive value; the
//   curvature of R - r is -2 / r, negated to +2 / r. At the drop's low-coordinate side the low cell is water with a
//   negative value; -2 / r is kept. A failing item is reported with its pass and its face place. The item returns its
//   failure key (ToPressureFailureKey of the pass, the face place, detail 0 of 1), so a GPU half can keep the smallest.
//
// Words:
//   boundary distance  (distance of the low material - distance of the high material) / 2, m; negative on the low
//                      material's side
//   crossed piece      a face piece between two kLiquid cells whose boundary distances at the centres differ in sign
// Owns:    kPassCrossedPieces, MaterialBoundaryCall, ComputeBoundaryDistance, ComputeIsOnLowMaterialSide,
//          ComputeIsPieceCrossed, ComputeLowShare, ComputeBoundaryCurvature, CrossedPieceResult,
//          ComputeCrossedPieceAt, ComputeMaterialBoundaryFailureKey, ToMaterialBoundaryItemFailure
// Uses:    FLUIDITY_CPU_AND_GPU (base/cpu_and_gpu.h), math::IsFinite (base/scalar_math.h), GridTables,
//          ComputeCellWidth, ToSizeLevel, FindCellLow, FindCellHigh (grid/grid_tables.h), the id types
//          (grid/grid_ids.h), FacePieceGeometry, FacePieceEnds (pressure/geometry_types.h), kMinLiquidShare
//          (pressure/geometry_clip_math.h), MaterialBoundary (pressure/pressure_equation_types.h), PressureError,
//          PressureFailure (pressure/pressure_error.h), ToPressureFailureKey, kFailureKeyPassLimit
//          (pressure/pressure_status_record.h), DistancesAtCurvaturePoints, ComputeSurfaceCurvature,
//          kCurvaturePointCount (pressure/surface_tension.h), CurvatureCall, FindRecordOfCell
//          (pressure/liquid_surface_steps.h)
// Used by: the CPU half of FindMaterialBoundaries (pressure/material_boundary_cpu.cc) and the tests of the steps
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

// The share of the line between the two centres that lies in the low cell's liquid, from the low centre to the zero of
// the boundary distance: b_low_cell / (b_low_cell - b_high_cell), raised to at least kMinLiquidShare. No unit.
// boundary_distance_at_low_cell, boundary_distance_at_high_cell: m, finite and on different sides (see
// ComputeIsPieceCrossed). The two have the same sign or one is 0 for no other input, so the quotient is in [0, 1], and
// the denominator is not 0.
// Example: -0.0125 m and 0.0375 m give 0.0125 / 0.05 = 0.25; 0.0375 m and -0.0125 m give 0.0375 / 0.05 = 0.75;
//   -0.001 m and 0.1 m give 0.0099 and are raised to 0.05.
FLUIDITY_CPU_AND_GPU constexpr double
ComputeLowShare(double boundary_distance_at_low_cell, double boundary_distance_at_high_cell) noexcept {
  const double share = boundary_distance_at_low_cell / (boundary_distance_at_low_cell - boundary_distance_at_high_cell);
  return share < kMinLiquidShare ? kMinLiquidShare : share;
}

// The curvature of the boundary at the low cell, in 1/m, positive when the low cell's liquid bulges out.
// Method: ComputeSurfaceCurvature of the boundary distance at the low cell's centre and at its 18 curvature points
// gives
//   the curvature of the surface where the boundary distance is 0, seen from its negative side, the low material's; it
//   is negated when the centre value is above 0, which puts the low cell on the high material's side.
// boundary_distance_at_low_cell: m, at the low cell's centre. boundary_distance_around: m, the boundary distance at the
// 18 curvature points in the order of ToCurvaturePointOffset. cell_width: m, the low cell's width, above 0.
// surface_curvature: not null; written on kNone only.
// Returns: kNone; kNotFinite or kSurfaceDirectionUnclear as ComputeSurfaceCurvature.
FLUIDITY_CPU_AND_GPU inline PressureError ComputeBoundaryCurvature(
    double boundary_distance_at_low_cell,
    const double boundary_distance_around[kCurvaturePointCount],
    double cell_width,
    double* surface_curvature
) noexcept {
  double zero_surface_curvature = 0;
  const PressureError error = ComputeSurfaceCurvature(
      boundary_distance_at_low_cell,
      boundary_distance_around,
      cell_width,
      &zero_surface_curvature
  );
  if (error != PressureError::kNone) {
    return error;
  }
  *surface_curvature =
      ComputeIsOnLowMaterialSide(boundary_distance_at_low_cell) ? zero_surface_curvature : -zero_surface_curvature;
  return PressureError::kNone;
}

// The entry of one face place, and whether it is crossed.
struct CrossedPieceResult {
  bool is_crossed = false;
  MaterialBoundary boundary{};  // Meaningful when error is kNone and is_crossed.
  // kNone; kNotFinite (a centre distance or a curvature point that is not finite); kSurfaceDirectionUnclear
  // (ComputeBoundaryCurvature); kBadInput (the low cell lies in a block outside the range, so its curvature points are
  // not in the fields); kInternalFault (a place of a block the grid does not have, a kLiquidToLiquid piece whose cell
  // the tables do not give, or a crossed piece whose low cell has no record in a field although its block is in the
  // range).
  PressureError error = PressureError::kNone;
};

// Finds out whether the face piece at `face_place` is crossed and, if it is, its entry: low_share, surface_tension and
// surface_curvature (0 without a surface tension). A piece whose ends are not kLiquidToLiquid is not crossed.
// Requires: call.face_pieces and the two centre arrays hold the places read; with call.surface_tension above 0 the two
// point lists hold the low cell of every crossed piece of the range.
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
  if (!ComputeIsPieceCrossed(boundary_distance_at_low_cell, boundary_distance_at_high_cell)) {
    return result;
  }
  result.is_crossed = true;
  result.boundary.face_piece_index = face;
  result.boundary.low_share = ComputeLowShare(boundary_distance_at_low_cell, boundary_distance_at_high_cell);
  result.boundary.surface_tension = call.surface_tension;
  if (!(call.surface_tension > 0.0)) {
    return result;
  }
  // The curvature points of the low cell, in both fields. A cell outside the range has none in the fields.
  const grid::CellBlockIndex low_block = grid::ToCellBlockIndex(low_cell);
  const bool is_low_cell_in_range =
      low_block.value >= call.blocks.first_block && low_block.value - call.blocks.first_block < call.blocks.block_count;
  if (!is_low_cell_in_range) {
    result.error = PressureError::kBadInput;
    return result;
  }
  const DistancesAtCurvaturePoints* low_material_record = FindRecordOfCell(call.low_material_points, low_cell.value);
  const DistancesAtCurvaturePoints* high_material_record = FindRecordOfCell(call.high_material_points, low_cell.value);
  if (low_material_record == nullptr || high_material_record == nullptr) {
    result.error = PressureError::kInternalFault;
    return result;
  }
  double boundary_distance_around[kCurvaturePointCount];
  for (int point = 0; point < kCurvaturePointCount; ++point) {
    boundary_distance_around[point] =
        ComputeBoundaryDistance(low_material_record->distance[point], high_material_record->distance[point]);
  }
  const double cell_width = grid::ComputeCellWidth(call.tables.frame, grid::ToSizeLevel(call.tables, low_block));
  result.error = ComputeBoundaryCurvature(
      boundary_distance_at_low_cell,
      boundary_distance_around,
      cell_width,
      &result.boundary.surface_curvature
  );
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

// NOLINTEND(modernize-avoid-c-arrays)

}  // namespace fluidity::pressure
