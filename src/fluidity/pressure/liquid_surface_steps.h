// The per-item steps that clip cells and face pieces against the liquid surface and the solids.
//
// Purpose: give each cell place and each face place of FindLiquidSurface one function, so the CPU loops and a later GPU
//   half write the same geometry and find the same first failure.
//
// Idea: a cell place is cut into its liquid, air and open volumes from the distances at its 8 corners, and a face place
//   into its open area from the distances at its 4 corners (pressure/geometry_clip_math.h); both are pure functions of
//   the distance arrays, so the order of the items cannot change a value. A face piece then looks at the two cells
//   across it. It does not read their cut volumes from an array: it cuts them again with the same function, so a cell
//   outside the range of the call, whose volumes this call did not write, gives the same answer as one inside it.
//   What lies at the ends of a face piece follows from the contents of the two cells, the open area and the centre
//   distances: see FindLiquidSurface (pressure/liquid_surface.h). Example: 0.1 m cells, a liquid plane at height 0.2 m,
//   no solid: the cell below the plane has centre distance -0.05 m and filled_volume 0.001 m3, so it is kLiquid; the
//   face piece above it has the other centre at +0.05 m, so it is kLiquidToAir with liquid_share 0.5 and
//   pressure_distance 0.05 m. Passes follow each other: pass 1 gives every cell place of the range, pass 2 every
//   face place of the blocks of the range, passes 3 and 4 (only with a viscous ingredient) the eighths of each cell
//   place and the open centre of each face place, and pass 5 the curvature of each surface cell (a kLiquid cell that
//   touches air or an open grid edge) with the longest step surface tension allows there, and the curvature of each air
//   cell that has curvature points (the crossing curvature of the pressure stage reads both ends). A failing item is
//   reported with its pass and place, and the first failure is the first in ascending place of the first failing pass.
//   Both halves run the same Apply...At step for each item: it writes the item's entries and returns the item's failure
//   key (ToPressureFailureKey of the pass, the place, detail 0 of 1), or kNoFailureKey. The GPU keeps the smallest key
//   offered by an integer atomic minimum; the item that holds it writes its failure in a second launch
//   (FindLiquidSurfaceFailureIfKeyMatches), and the CPU half builds its failure from its own first key in the same way.
//
// Words:
//   centre distance  the distance to the liquid surface at a cell's centre, m, negative inside the liquid
//   surface cell     a kLiquid cell with a side that touches air or an open grid edge, across any part of the side
// Owns:    kPassClipCells, kPassClipFacePieces, kPassCurvature, ComputeIsSurfaceCell, SurfaceCellResult,
//          ComputeSurfaceCellAt, LiquidSurfaceCall, CellGeometryResult, FacePieceResult, ReadCellDistances,
//          ComputeSmoothedCentreShift, SplitRule, ComputeCellGeometryWithRule, ComputeCellContentAt,
//          ComputeCellGeometryAt, FaceSide, ReadFaceSide, ApplyFacePieceEnds, ComputeFacePieceGeometryAt,
//          kPassCellEighths, kPassFacePieceCentres, CellEighthResult, ComputeCellEighthsAt, FacePieceCentreResult,
//          ComputeFacePieceCentreAt, ToLiquidSurfaceItemFailure, CurvatureCall, FindRecordOfCell, CurvatureItemResult,
//          ComputeAirCellCurvatureAt, ComputeCurvatureAt, ComputeLiquidSurfaceFailureKey, ApplyClipCellAt,
//          ApplyClipFacePieceAt, ApplyCellEighthAt, ApplyFacePieceCentreAt, ApplyCurvatureAt,
//          FindFailureOfPassIfKeyMatches, FindLiquidSurfaceFailureIfKeyMatches
// Uses:    FLUIDITY_CPU_AND_GPU (base/cpu_and_gpu.h), math::IsFinite, math::kPositiveInfinity (base/scalar_math.h),
//          GridTables,
//          ComputeCellWidth, ToSizeLevel, ComputeIsActiveCellPlace, ComputeFaceArea, ComputeCellCenterDistance,
//          FindCellLow, FindCellHigh (grid/grid_tables.h), FindFacePieces (grid/touching_cells.h), FindCornerPlaces
//          (grid/cell_corners.h), the id types (grid/grid_ids.h), ComputeFaceAreas, ComputeCellVolumes,
//          CheckCellSplitBySolid, ComputeLiquidShare (pressure/geometry_clip_math.h),
//          CellGeometry, FacePieceGeometry (pressure/geometry_types.h), PressureError, PressureFailure
//          (pressure/pressure_error.h), kFailureKeyPassLimit, kNoFailureKey, ToPressureFailureKey
//          (pressure/pressure_status_record.h),
//          DistancesAtCurvaturePoints, ComputeSurfaceCurvature, ComputeSurfaceTensionStepLimit
//          (pressure/surface_tension.h), CellEighthGeometry, FacePieceCentre (pressure/viscosity_geometry.h),
//          ComputeCellEighthVolumes, ComputeLiquidCoveredSolid, ComputeLiquidCoveredOpenCentre, CoveredPart
//          (pressure/geometry_clip_math.h), ComputeCornerPosition (grid/cell_corners.h), ComputeIsWallAcrossFace
//          (pressure/distance_to_surface_steps.h)
// Used by: the CPU half of FindLiquidSurface (pressure/liquid_surface_cpu.cc), its GPU half
//          (pressure/liquid_surface_gpu.cu) and the tests of the steps
// Read:    docs/method-paper/fluidity-method.typ <sec-liquid-surface>

#pragma once

#include <cstdint>

#include "fluidity/base/cpu_and_gpu.h"
#include "fluidity/base/scalar_math.h"
#include "fluidity/grid/cell_corners.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/touching_cells.h"
#include "fluidity/pressure/distance_to_surface_steps.h"
#include "fluidity/pressure/geometry_clip_math.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_status_record.h"
#include "fluidity/pressure/surface_tension.h"
#include "fluidity/pressure/viscosity_geometry.h"

namespace fluidity::pressure {

// The corner arrays are plain C arrays, as in geometry_clip_math.h: the CUDA compiler does not index a std::array.
// NOLINTBEGIN(modernize-avoid-c-arrays)

// The passes of the items of FindLiquidSurface, as the failure key names them: the order in which the CPU half runs
// them.
inline constexpr std::uint32_t kPassClipCells = 1;
inline constexpr std::uint32_t kPassClipFacePieces = 2;
static_assert(kPassClipCells < kFailureKeyPassLimit, "a pass number must fit the failure key");
static_assert(kPassClipFacePieces < kFailureKeyPassLimit, "a pass number must fit the failure key");
static_assert(kPassClipCells < kPassClipFacePieces, "the CPU half runs the cells first");
// Step 3b, only with a viscous ingredient: the cell eighths and liquid-covered solid centres (cell place), then the
// liquid-covered open centres of the face pieces (face place). Both run after the clip passes and before the curvature.
inline constexpr std::uint32_t kPassCellEighths = 3;
inline constexpr std::uint32_t kPassFacePieceCentres = 4;
// Step 6, the curvature of the surface cells (cell place).
inline constexpr std::uint32_t kPassCurvature = 5;
static_assert(kPassCellEighths < kFailureKeyPassLimit, "a pass number must fit the failure key");
static_assert(kPassFacePieceCentres < kFailureKeyPassLimit, "a pass number must fit the failure key");
static_assert(kPassClipFacePieces < kPassCellEighths, "the CPU half runs the eighths after the face pieces");
static_assert(kPassCellEighths < kPassFacePieceCentres, "the CPU half runs the cell eighths first");
static_assert(kPassFacePieceCentres < kPassCurvature, "the CPU half runs the curvature last");
static_assert(kPassCurvature < kFailureKeyPassLimit, "a pass number must fit the failure key");
static_assert(kPassClipFacePieces < kPassCurvature, "the CPU half runs the curvature after the face pieces");

// Everything the per-item functions read and write, valid on the processor the functions run on.
struct LiquidSurfaceCall {
  grid::GridTables tables{};
  grid::CellBlockRange blocks{};  // The range: pass 1 fills its cell places, pass 2 the face places of its blocks.
  const double* corner_distance_to_surface = nullptr;  // m, by corner place. Read.
  const double* centre_distance_to_surface =
      nullptr;  // m, by cell place. Read, also for the cells across a face piece.
  const double* corner_distance_to_solid = nullptr;  // m, by corner place. Read.
  const double* solid_normal_velocity = nullptr;  // m/s along +axis, by face place. Read.
  CellGeometry* cells = nullptr;  // By cell place. Written by pass 1 for the range.
  FacePieceGeometry* face_pieces = nullptr;  // By face place. Written by pass 2 for the blocks of the range.
  CellEighthGeometry* cell_eighths =
      nullptr;  // By cell place. Written by pass 3 for the range; null without viscosity.
  FacePieceCentre* face_piece_centres = nullptr;  // By face place. Written by pass 4; null without viscosity.
  // The curvature records of the range in ascending cell_index, the ones of CurvatureCall, which the centre of a cell
  // reads (ComputeSmoothedCentreShift). Null and 0 without surface tension.
  const DistancesAtCurvaturePoints* curvature_records = nullptr;
  std::uint64_t curvature_record_count = 0;  // The records `curvature_records` holds.
};

// Finds the record of the cell place `cell_place` by a binary search over the ascending cell_index of `records`, which
// holds `record_count` entries, or null when there is none.
FLUIDITY_CPU_AND_GPU inline const DistancesAtCurvaturePoints*
FindRecordIn(const DistancesAtCurvaturePoints* records, std::uint64_t record_count, std::uint32_t cell_place) noexcept {
  std::uint64_t first = 0;
  std::uint64_t end = record_count;
  while (first < end) {
    const std::uint64_t middle = first + ((end - first) / 2);
    if (records[middle].cell_index.value < cell_place) {
      first = middle + 1;
    } else {
      end = middle;
    }
  }
  const bool is_found = first < record_count && records[first].cell_index.value == cell_place;
  return is_found ? &records[first] : nullptr;
}

// The smoothed centre of the cell place `cell_place` minus its present centre `centre_distance`, in m: the shift a
// cell's geometry carries so that a liquid-to-air connection can take both smoothed centres or both present ones
// (ComputeShareCentreDistances). 0 when the cell has no curvature record or its smoothed centre is not finite. Example:
// present -0.01 m, smoothed -0.003 m: 0.007 m.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: a cell place and a distance in m; the names say which is which.
FLUIDITY_CPU_AND_GPU inline double
ComputeSmoothedCentreShift(const LiquidSurfaceCall& call, std::uint32_t cell_place, double centre_distance) noexcept {
  const DistancesAtCurvaturePoints* record =
      FindRecordIn(call.curvature_records, call.curvature_record_count, cell_place);
  if (record == nullptr || !math::IsFinite(record->centre_distance)) {
    return 0.0;
  }
  return record->centre_distance - centre_distance;
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// The geometry of one cell place, and whether it could be found.
struct CellGeometryResult {
  CellGeometry geometry{};  // Meaningful when error is kNone.
  // kNone; kNotFinite (a centre distance or a corner distance that is not finite); kCellSplitBySolid
  // (ComputeCellGeometryAt only); kInternalFault (a place of a block the grid does not have, or a corner of an active
  // cell that has no place).
  PressureError error = PressureError::kNone;
};

// The geometry of one face place, and whether it could be found.
struct FacePieceResult {
  FacePieceGeometry geometry{};  // Meaningful when error is kNone.
  bool was_share_raised = false;  // True when liquid_share was raised to kMinLiquidShare: counted by the caller.
  // kNone; kNotFinite (a corner distance, a centre distance or a solid normal velocity that is not finite); kBadInput
  // (a kOutsidePiece, whose other cell the tables do not hold); kInternalFault (a place of a block the grid does not
  // have, a face piece without its four corners, or a cell across the piece that the tables do not give).
  PressureError error = PressureError::kNone;
};

// Reads the distances at the 8 corners of the active cell at `cell_place` into `distance_to_surface` and
// `distance_to_solid` (m, in FindCornerPlaces order), and `centre_distance` (m). Returns kNone, kNotFinite for a value
// that is not finite, or kInternalFault for a place with no corner. Requires: the block of `cell_place` is below
// tables.block_count and the cell is active.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: three output arrays of one type; the names say which is which.
FLUIDITY_CPU_AND_GPU inline PressureError ReadCellDistances(
    const LiquidSurfaceCall& call,
    std::uint32_t cell_place,
    double distance_to_surface[8],
    double distance_to_solid[8],
    double& centre_distance
) noexcept {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  centre_distance = call.centre_distance_to_surface[cell_place];
  if (!math::IsFinite(centre_distance)) {
    return PressureError::kNotFinite;
  }
  const grid::CellCorners corner_places = grid::FindCornerPlaces(call.tables, grid::CellPlaceIndex{cell_place});
  for (int corner = 0; corner < 8; ++corner) {
    const std::uint32_t corner_place = corner_places.corners[corner].value;
    if (corner_place == grid::kNoIndex) {
      return PressureError::kInternalFault;
    }
    distance_to_surface[corner] = call.corner_distance_to_surface[corner_place];
    distance_to_solid[corner] = call.corner_distance_to_solid[corner_place];
    const bool are_finite = math::IsFinite(distance_to_surface[corner]) && math::IsFinite(distance_to_solid[corner]);
    if (!are_finite) {
      return PressureError::kNotFinite;
    }
  }
  return PressureError::kNone;
}

// Whether a cell's geometry is also checked for a thin solid that splits it.
enum class SplitRule : std::uint8_t {
  kIgnoreSplit,  // Content only: the cell of the other end of a face piece, whose own call reports a split.
  kCheckSplit,  // Step 8: a cell whose centre distance is below 0 and that a thin solid splits is kCellSplitBySolid.
};

// Computes the geometry of the cell place `cell_place`: the centre distance, the three volumes from the six tetrahedra
// and the content (kLiquid when the centre distance is below 0 and filled_volume is above 0, else kSolid when
// open_volume is 0, else kAir). With SplitRule::kCheckSplit it also runs step 8. A place that holds no active cell gets
// the default CellGeometry. surface_curvature is 0. Reads only the call's arrays, so any cell place of the grid can be
// asked for, inside the range or not.
// Requires: call.centre_distance_to_surface, corner_distance_to_surface and corner_distance_to_solid hold the places
// read.
FLUIDITY_CPU_AND_GPU inline CellGeometryResult
ComputeCellGeometryWithRule(const LiquidSurfaceCall& call, std::uint32_t cell_place, SplitRule split_rule) noexcept {
  CellGeometryResult result;
  // A place of a block the grid does not have is an internal fault; a place with no active cell is empty.
  const grid::CellBlockIndex block = grid::ToCellBlockIndex(grid::CellPlaceIndex{cell_place});
  if (block.value >= call.tables.block_count) {
    result.error = PressureError::kInternalFault;
    return result;
  }
  if (!grid::ComputeIsActiveCellPlace(call.tables, grid::CellPlaceIndex{cell_place})) {
    return result;
  }
  // The distances at the corners and the centre.
  double distance_to_surface[8];
  double distance_to_solid[8];
  double centre_distance = 0;
  result.error = ReadCellDistances(call, cell_place, distance_to_surface, distance_to_solid, centre_distance);
  if (result.error != PressureError::kNone) {
    return result;
  }
  // Step 3: the volumes, from the six tetrahedra.
  const double cell_width = grid::ComputeCellWidth(call.tables.frame, grid::ToSizeLevel(call.tables, block));
  const CellVolumes volumes = ComputeCellVolumes(distance_to_surface, distance_to_solid, cell_width);
  result.geometry.distance_to_surface = centre_distance;
  result.geometry.smoothed_centre_shift = ComputeSmoothedCentreShift(call, cell_place, centre_distance);
  result.geometry.filled_volume = volumes.filled_volume;
  result.geometry.air_volume = volumes.air_volume;
  result.geometry.open_volume = volumes.open_volume;
  // Step 2: the content.
  const bool is_centre_in_liquid = centre_distance < 0.0;
  if (is_centre_in_liquid && volumes.filled_volume > 0.0) {
    result.geometry.content = CellContent::kLiquid;
  } else if (volumes.open_volume == 0.0) {
    result.geometry.content = CellContent::kSolid;
  } else {
    result.geometry.content = CellContent::kAir;
  }
  // Step 8: a thin solid that leaves liquid on two sides of a cell whose centre is in liquid.
  if (split_rule == SplitRule::kCheckSplit && is_centre_in_liquid) {
    result.error = CheckCellSplitBySolid(distance_to_surface, distance_to_solid);
  }
  return result;
}

// Computes the geometry of the cell place `cell_place` without the check for a split cell. Requires: as
// ComputeCellGeometryWithRule.
FLUIDITY_CPU_AND_GPU inline CellGeometryResult
ComputeCellContentAt(const LiquidSurfaceCall& call, std::uint32_t cell_place) noexcept {
  return ComputeCellGeometryWithRule(call, cell_place, SplitRule::kIgnoreSplit);
}

// Computes the geometry of the cell place `cell_place`, kCellSplitBySolid for a cell that a thin solid splits.
// Requires: as ComputeCellGeometryWithRule.
FLUIDITY_CPU_AND_GPU inline CellGeometryResult
ComputeCellGeometryAt(const LiquidSurfaceCall& call, std::uint32_t cell_place) noexcept {
  return ComputeCellGeometryWithRule(call, cell_place, SplitRule::kCheckSplit);
}

// What one side of a face piece holds: no cell (the grid edge), or a cell and its content and centre distance.
struct FaceSide {
  bool has_cell = false;
  CellContent content = CellContent::kAir;  // Meaningful when has_cell.
  double centre_distance = 0;  // m. Meaningful when has_cell.
  double centre_shift = 0;  // m, smoothed minus present centre, 0 for none. Meaningful when has_cell.
  PressureError error = PressureError::kNone;
};

// Reads the content and the centre distance of the cell at `cell` across a face piece, or the grid edge for kNoIndex.
FLUIDITY_CPU_AND_GPU inline FaceSide ReadFaceSide(const LiquidSurfaceCall& call, grid::CellPlaceIndex cell) noexcept {
  FaceSide side;
  if (cell.value == grid::kNoIndex) {
    return side;
  }
  const CellGeometryResult found = ComputeCellContentAt(call, cell.value);
  side.error = found.error;
  if (found.error != PressureError::kNone) {
    return side;
  }
  side.has_cell = true;
  side.content = found.geometry.content;
  side.centre_distance = found.geometry.distance_to_surface;
  side.centre_shift = found.geometry.smoothed_centre_shift;
  return side;
}

// Step 5 for one face piece whose open area is already in `result.geometry`: sets ends, liquid_share and
// pressure_distance, and was_share_raised, from the two sides and the spacing (m) between the two cell centres.
// kNoLiquid when neither side is liquid; kLiquidToSolid when the open area is 0 or the other side is solid;
// kLiquidToLiquid when both are liquid; else kLiquidToAir, with the share from the two centre distances, 1 at a grid
// edge.
FLUIDITY_CPU_AND_GPU inline void ApplyFacePieceEnds(
    const FaceSide& low_side,
    const FaceSide& high_side,
    double center_spacing,
    FacePieceResult& result
) noexcept {
  const bool is_low_liquid = low_side.has_cell && low_side.content == CellContent::kLiquid;
  const bool is_high_liquid = high_side.has_cell && high_side.content == CellContent::kLiquid;
  if (!is_low_liquid && !is_high_liquid) {
    result.geometry.ends = FacePieceEnds::kNoLiquid;
    return;
  }
  const FaceSide& liquid_side = is_low_liquid ? low_side : high_side;
  const FaceSide& other_side = is_low_liquid ? high_side : low_side;
  const bool is_other_solid = other_side.has_cell && other_side.content == CellContent::kSolid;
  if (result.geometry.open_area == 0.0 || is_other_solid) {
    result.geometry.ends = FacePieceEnds::kLiquidToSolid;
    return;
  }
  if (is_low_liquid && is_high_liquid) {
    result.geometry.ends = FacePieceEnds::kLiquidToLiquid;
    result.geometry.pressure_distance = center_spacing;
    return;
  }
  result.geometry.ends = FacePieceEnds::kLiquidToAir;
  if (other_side.has_cell) {
    const ShareCentreDistances centres = ComputeShareCentreDistances(
        liquid_side.centre_distance,
        liquid_side.centre_shift,
        other_side.centre_distance,
        other_side.centre_shift
    );
    const LiquidShare share = ComputeLiquidShare(centres.liquid, centres.other);
    result.geometry.liquid_share = share.share;
    result.was_share_raised = share.was_raised;
  }
  result.geometry.pressure_distance = result.geometry.liquid_share * center_spacing;
}

// Computes the geometry of the face place `face_place` (ends, areas, solid flow, pressure distance, liquid share): the
// default FacePieceGeometry for a place that holds no face piece. The open areas are clipped from the piece's own four
// corners, so the open area of a big face is the sum of its pieces. Reads only the call's arrays.
// Requires: call.corner_distance_to_surface, corner_distance_to_solid, centre_distance_to_surface and
// solid_normal_velocity hold the places read.
FLUIDITY_CPU_AND_GPU inline FacePieceResult
ComputeFacePieceGeometryAt(const LiquidSurfaceCall& call, std::uint32_t face_place) noexcept {
  FacePieceResult result;
  // A place of a block the grid does not have is an internal fault; a place with no piece is empty.
  const grid::FacePlaceIndex face = {.value = face_place};
  if (grid::ToCellBlockIndex(face).value >= call.tables.block_count) {
    result.error = PressureError::kInternalFault;
    return result;
  }
  const grid::FacePieceKind kind = call.tables.face_piece_kinds[face_place];
  if (kind == grid::FacePieceKind::kNotAPiece) {
    return result;
  }
  if (kind == grid::FacePieceKind::kOutsidePiece) {
    result.error = PressureError::kBadInput;
    return result;
  }
  // The distances at the four corners and the solid velocity.
  const grid::FaceCorners corner_places = grid::FindCornerPlaces(call.tables, face);
  double distance_to_surface[4];
  double distance_to_solid[4];
  for (int corner = 0; corner < 4; ++corner) {
    const std::uint32_t corner_place = corner_places.corners[corner].value;
    if (corner_place == grid::kNoIndex) {
      result.error = PressureError::kInternalFault;
      return result;
    }
    distance_to_surface[corner] = call.corner_distance_to_surface[corner_place];
    distance_to_solid[corner] = call.corner_distance_to_solid[corner_place];
    const bool are_finite = math::IsFinite(distance_to_surface[corner]) && math::IsFinite(distance_to_solid[corner]);
    if (!are_finite) {
      result.error = PressureError::kNotFinite;
      return result;
    }
  }
  const double solid_normal_velocity = call.solid_normal_velocity[face_place];
  if (!math::IsFinite(solid_normal_velocity)) {
    result.error = PressureError::kNotFinite;
    return result;
  }
  // Step 4: the areas, from the piece's own corners, and the flow the solids carry through the blocked part.
  const double piece_area = grid::ComputeFaceArea(call.tables, face);
  const FaceAreas areas = ComputeFaceAreas(distance_to_surface, distance_to_solid, piece_area);
  result.geometry.open_area = areas.open_area;
  result.geometry.air_open_area = areas.air_open_area;
  result.geometry.solid_volume_rate = (piece_area - areas.open_area) * solid_normal_velocity;

  // Step 5: what lies at the two ends, and the pressure distance.
  const FaceSide low_side = ReadFaceSide(call, grid::FindCellLow(call.tables, face));
  const FaceSide high_side = ReadFaceSide(call, grid::FindCellHigh(call.tables, face));
  if (low_side.error != PressureError::kNone || high_side.error != PressureError::kNone) {
    result.error = low_side.error != PressureError::kNone ? low_side.error : high_side.error;
    return result;
  }
  ApplyFacePieceEnds(low_side, high_side, grid::ComputeCellCenterDistance(call.tables, face), result);
  return result;
}

// The liquid of one cell place split among its eighths, and the solid surface the liquid touches.
struct CellEighthResult {
  CellEighthGeometry geometry{};  // Meaningful when error is kNone.
  // kNone; kNotFinite (a corner distance or the centre distance that is not finite); kInternalFault (a place of a block
  // the grid does not have, or a corner of an active cell that has no place).
  PressureError error = PressureError::kNone;
};

// Step 3b for the cell at `cell_place`: the 8 eighth volumes (m3), the area (m2) and the centre (m, world) of the solid
// surface that liquid touches. A place that holds no active cell gets the default CellEighthGeometry. A cell with no
// covered solid has area 0 and its own centre as liquid_covered_solid_centre. The centre is the world position of the
// cell's low corner (corner 0, from the grid's corner position) plus the offset ComputeLiquidCoveredSolid gives from
// it. Reads only the call's arrays, so any cell place of the grid can be asked for. Requires:
// call.centre_distance_to_surface, corner_distance_to_surface and corner_distance_to_solid hold the places read.
FLUIDITY_CPU_AND_GPU inline CellEighthResult
ComputeCellEighthsAt(const LiquidSurfaceCall& call, std::uint32_t cell_place) noexcept {
  CellEighthResult result;
  const grid::CellPlaceIndex cell = {.value = cell_place};
  const grid::CellBlockIndex block = grid::ToCellBlockIndex(cell);
  if (block.value >= call.tables.block_count) {
    result.error = PressureError::kInternalFault;
    return result;
  }
  if (!grid::ComputeIsActiveCellPlace(call.tables, cell)) {
    return result;
  }
  double distance_to_surface[8];
  double distance_to_solid[8];
  double centre_distance = 0;
  result.error = ReadCellDistances(call, cell_place, distance_to_surface, distance_to_solid, centre_distance);
  if (result.error != PressureError::kNone) {
    return result;
  }
  const double cell_width = grid::ComputeCellWidth(call.tables.frame, grid::ToSizeLevel(call.tables, block));
  ComputeCellEighthVolumes(
      distance_to_surface,
      distance_to_solid,
      cell_width,
      result.geometry.filled_volume_in_cell_eighth
  );
  const CoveredPart covered = ComputeLiquidCoveredSolid(distance_to_surface, distance_to_solid, cell_width);
  const grid::CellCorners corner_places = grid::FindCornerPlaces(call.tables, cell);
  const Vec3 low_corner = grid::ComputeCornerPosition(call.tables, corner_places.corners[0]);
  result.geometry.liquid_covered_solid_centre = {
      .x = low_corner.x + covered.centre_offset.x,
      .y = low_corner.y + covered.centre_offset.y,
      .z = low_corner.z + covered.centre_offset.z,
  };
  result.geometry.liquid_covered_area = covered.area;
  return result;
}

// The liquid-covered open centre of one face place, and whether it could be found.
struct FacePieceCentreResult {
  FacePieceCentre centre{};  // Meaningful when error is kNone.
  // kNone; kNotFinite (a corner distance that is not finite); kBadInput (a kOutsidePiece); kInternalFault (a place of a
  // block the grid does not have, or a face piece without its four corners).
  PressureError error = PressureError::kNone;
};

// Step 3b for the face piece at `face_place`: the centre (m, world) of the part of the piece that is open and in
// liquid, the piece's own centre when that part is empty. The centre is the world position of the piece's low corner
// (its corner 0) plus the offset ComputeLiquidCoveredOpenCentre gives from it. A place that holds no face piece gets
// the default FacePieceCentre. Reads only the call's corner arrays. Requires: call.corner_distance_to_surface and
// corner_distance_to_solid hold the places read.
FLUIDITY_CPU_AND_GPU inline FacePieceCentreResult
ComputeFacePieceCentreAt(const LiquidSurfaceCall& call, std::uint32_t face_place) noexcept {
  FacePieceCentreResult result;
  const grid::FacePlaceIndex face = {.value = face_place};
  if (grid::ToCellBlockIndex(face).value >= call.tables.block_count) {
    result.error = PressureError::kInternalFault;
    return result;
  }
  const grid::FacePieceKind kind = call.tables.face_piece_kinds[face_place];
  if (kind == grid::FacePieceKind::kNotAPiece) {
    return result;
  }
  if (kind == grid::FacePieceKind::kOutsidePiece) {
    result.error = PressureError::kBadInput;
    return result;
  }
  const grid::FaceCorners corner_places = grid::FindCornerPlaces(call.tables, face);
  double distance_to_surface[4];
  double distance_to_solid[4];
  for (int corner = 0; corner < 4; ++corner) {
    const std::uint32_t corner_place = corner_places.corners[corner].value;
    if (corner_place == grid::kNoIndex) {
      result.error = PressureError::kInternalFault;
      return result;
    }
    distance_to_surface[corner] = call.corner_distance_to_surface[corner_place];
    distance_to_solid[corner] = call.corner_distance_to_solid[corner_place];
    const bool are_finite = math::IsFinite(distance_to_surface[corner]) && math::IsFinite(distance_to_solid[corner]);
    if (!are_finite) {
      result.error = PressureError::kNotFinite;
      return result;
    }
  }
  const Vec3 offset = ComputeLiquidCoveredOpenCentre(
      distance_to_surface,
      distance_to_solid,
      grid::ComputeFaceArea(call.tables, face),
      grid::ToAxis(face)
  );
  const Vec3 low_corner = grid::ComputeCornerPosition(call.tables, corner_places.corners[0]);
  result.centre.liquid_covered_open_centre = {
      .x = low_corner.x + offset.x,
      .y = low_corner.y + offset.y,
      .z = low_corner.z + offset.z,
  };
  return result;
}

// Says whether the cell at `cell_place` is a surface cell: kLiquid in call.cells, with a side that touches air (a cell
// across it whose centre distance is 0 or more) or an open grid edge, across any part of the side. A face piece that a
// solid closes (open area 0, on the grid edge or between two cells) is a wall, and so is a face piece whose cell across
// has its centre inside a solid: the cell across, or the edge, is not air for the liquid cell, and the side does not
// count. A cell beside a size step has up to four face pieces on a
// side, so every cell across it is seen. This is the rule of CurvatureRule::kLiquidBesideAir
// (pressure/distance_to_surface_steps.h, ComputeTouchesOtherKind), which chose the cells that have curvature points,
// with liquid meaning kLiquid in call.cells rather than a centre distance below 0 alone. Both ask
// ComputeIsWallAcrossFace of the same face piece and cell with the same corner solid distances, so they agree to the
// bit.
// Requires: pass 1 has written call.cells for the cell place; call.centre_distance_to_surface holds the cells across
// each face piece of the cell.
// A solid distance that is not finite reads as an open face piece here; pass 1 reads the same corners and has failed
// with kNotFinite before this runs, so the case does not arise, and ComputeTouchesOtherKind reports it.
FLUIDITY_CPU_AND_GPU inline bool
ComputeIsSurfaceCell(const LiquidSurfaceCall& call, std::uint32_t cell_place) noexcept {
  if (call.cells[cell_place].content != CellContent::kLiquid) {
    return false;
  }
  const grid::CellPlaceIndex cell = {.value = cell_place};
  const grid::CellFacePieces face_pieces = grid::FindFacePieces(call.tables, cell);
  for (int piece = 0; piece < face_pieces.count; ++piece) {
    const grid::FacePlaceIndex face = face_pieces.faces[piece];
    const grid::CellPlaceIndex low_cell = grid::FindCellLow(call.tables, face);
    const grid::CellPlaceIndex high_cell = grid::FindCellHigh(call.tables, face);
    const grid::CellPlaceIndex other_cell = low_cell.value == cell_place ? high_cell : low_cell;
    const bool is_air_across =
        other_cell.value == grid::kNoIndex || call.centre_distance_to_surface[other_cell.value] >= 0.0;
    if (!is_air_across) {
      continue;
    }
    // The edge or an air cell across the face piece: a wall when a solid closes the face piece or holds the centre of
    // the cell across, else air.
    const WallAcrossFaceResult wall =
        ComputeIsWallAcrossFace(call.tables, face, other_cell, call.corner_distance_to_solid);
    if (!wall.is_wall) {
      return true;
    }
  }
  return false;
}

// The curvature of a surface cell and the longest step surface tension allows at it.
struct SurfaceCellResult {
  double surface_curvature = 0;  // 1/m, positive where the liquid bulges out. Meaningful when error is kNone.
  double step_limit = 0;  // s. Meaningful when error is kNone.
  // kNone; kNotFinite or kSurfaceDirectionUnclear (ComputeSurfaceCurvature); kInternalFault (a place of a block the
  // grid does not have).
  PressureError error = PressureError::kNone;
};

// Step 6 and step 7 for one surface cell: computes its curvature from the record's centre distance and the distances at
// its 18 curvature points (`around`, at the cell's own width), and the step limit sqrt((0 + lightest_density) w^3 / (4
// pi surface_tension)) with w the cell's width (0 for the density of the air side). Requires: `around` holds the centre
// and the points of the cell at `cell_place`; surface_tension and lightest_density are above 0 and finite.
FLUIDITY_CPU_AND_GPU inline SurfaceCellResult ComputeSurfaceCellAt(
    const LiquidSurfaceCall& call,
    std::uint32_t cell_place,
    const DistancesAtCurvaturePoints& around,
    double surface_tension,
    double lightest_density
) noexcept {
  SurfaceCellResult result;
  const grid::CellBlockIndex block = grid::ToCellBlockIndex(grid::CellPlaceIndex{cell_place});
  if (block.value >= call.tables.block_count) {
    result.error = PressureError::kInternalFault;
    return result;
  }
  const double cell_width = grid::ComputeCellWidth(call.tables.frame, grid::ToSizeLevel(call.tables, block));
  result.error =
      ComputeSurfaceCurvature(around.centre_distance, around.distance, cell_width, &result.surface_curvature);
  if (result.error != PressureError::kNone) {
    return result;
  }
  constexpr double kDensityOfAir = 0.0;  // kg/m3, the air side of the surface has no density here.
  result.step_limit = ComputeSurfaceTensionStepLimit(kDensityOfAir, lightest_density, cell_width, surface_tension);
  return result;
}

// The failure of the item of pass `pass` at place `place` whose step returned `error`: the cell place of pass 1 is
// cell_index, the face place of pass 2 is face_piece_index.
// Requires: error is not kNone.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: a pass number and a place index; the names say which is which, and both are integers by design.
FLUIDITY_CPU_AND_GPU inline PressureFailure
ToLiquidSurfaceItemFailure(PressureError error, std::uint32_t pass, std::uint32_t place) noexcept {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  if (pass == kPassClipFacePieces || pass == kPassFacePieceCentres) {
    return {.error = error, .face_piece_index = {.value = place}};
  }
  return {.error = error, .cell_index = {.value = place}};
}

// What the curvature pass reads besides the call: the records of the curvature points and the numbers of the surface
// tension.
struct CurvatureCall {
  // One record per curvature cell, ascending cell_index, valid on the processor the functions run on. Read.
  const DistancesAtCurvaturePoints* records = nullptr;
  std::uint64_t record_count = 0;  // The records `records` holds.
  double surface_tension = 0;  // N/m, finite and above 0.
  double lightest_density = 0;  // kg/m3, finite and above 0.
};

// Finds the record of the cell place `cell_place` in the records of `curvature`, or null when there is none.
FLUIDITY_CPU_AND_GPU inline const DistancesAtCurvaturePoints*
FindRecordOfCell(const CurvatureCall& curvature, std::uint32_t cell_place) noexcept {
  return FindRecordIn(curvature.records, curvature.record_count, cell_place);
}

// The curvature item of one cell place: whether it is a surface cell, and its curvature and step limit.
struct CurvatureItemResult {
  bool is_surface_cell = false;
  // True when the cell takes a curvature: a surface cell, or an air cell with curvature points whose gradient is at
  // least kMinAirGradientLength long. False for every other cell, which keeps surface_curvature 0.
  bool has_curvature = false;
  double surface_curvature = 0;  // 1/m. Meaningful when error is kNone and has_curvature.
  double step_limit = math::kPositiveInfinity;  // s. +infinity for a cell that is not a surface cell.
  // kNone; kNotFinite (ComputeSurfaceCurvature, for a surface cell or an air cell); kSurfaceDirectionUnclear (the same,
  // for a surface cell only: an air cell with no direction, or with a gradient shorter than kMinAirGradientLength,
  // has no curvature and no error); kInternalFault (a surface cell without a record of curvature points: no input
  // reaches it, since the all-liquids field made with a surface tension holds a record for every liquid cell that
  // touches air or the grid edge, which includes every surface cell; or a cell place of a block the grid does not
  // have).
  PressureError error = PressureError::kNone;
};

// Step 6 for an air cell (`kAir` in call.cells): the curvature of the surface at the cell's centre, from its record of
// curvature points, which the all-liquids field made with a surface tension holds for every air cell that touches
// liquid. The step limit is not taken here: it is over the surface cells only. An air cell with no record, or whose
// curvature points do not lie in a clean distance field, has no curvature: the result has has_curvature false and the
// cell keeps surface_curvature 0 and has_surface_curvature false, which the pressure equations read as "none" (the
// liquid cell's curvature stands in). The distance field around the points is not clean when the gradient of the
// distance field, from the 6 face points, is shorter than kMinAirGradientLength: a layer of air one cell thick between
// two liquids has none at its middle, and where the points straddle two surfaces the length is far below 1 and the
// curvature belongs to neither. Requires: as ComputeCurvatureAt, for an air cell.
FLUIDITY_CPU_AND_GPU inline CurvatureItemResult ComputeAirCellCurvatureAt(
    const LiquidSurfaceCall& call,
    const CurvatureCall& curvature,
    std::uint32_t cell_place
) noexcept {
  CurvatureItemResult result;
  const DistancesAtCurvaturePoints* record = FindRecordOfCell(curvature, cell_place);
  if (record == nullptr) {
    return result;
  }
  const grid::CellBlockIndex block = grid::ToCellBlockIndex(grid::CellPlaceIndex{cell_place});
  if (block.value >= call.tables.block_count) {
    result.error = PressureError::kInternalFault;
    return result;
  }
  const double cell_width = grid::ComputeCellWidth(call.tables.frame, grid::ToSizeLevel(call.tables, block));
  // A NaN length is not below the bound, so ComputeSurfaceCurvature reports it as kNotFinite.
  const bool is_distance_field_unclean =
      ComputeCurvaturePointGradientLength(record->distance, cell_width) < kMinAirGradientLength;
  if (is_distance_field_unclean) {
    return result;
  }
  double surface_curvature = 0;
  const PressureError error =
      ComputeSurfaceCurvature(record->centre_distance, record->distance, cell_width, &surface_curvature);
  result.error = error;
  if (error == PressureError::kNone) {
    result.has_curvature = true;
    result.surface_curvature = surface_curvature;
  }
  return result;
}

// Step 6 and step 7 for the cell place `cell_place`: for a surface cell its curvature and step limit from its record;
// for an air cell its curvature (ComputeAirCellCurvatureAt) and step limit +infinity; nothing for any other cell (step
// limit +infinity). Requires: pass 1 has written call.cells for the cell place, and the places of the range, and
// `cell_place` is in the range.
FLUIDITY_CPU_AND_GPU inline CurvatureItemResult
ComputeCurvatureAt(const LiquidSurfaceCall& call, const CurvatureCall& curvature, std::uint32_t cell_place) noexcept {
  if (call.cells[cell_place].content == CellContent::kAir) {
    return ComputeAirCellCurvatureAt(call, curvature, cell_place);
  }
  CurvatureItemResult result;
  if (!ComputeIsSurfaceCell(call, cell_place)) {
    return result;
  }
  result.is_surface_cell = true;
  const DistancesAtCurvaturePoints* record = FindRecordOfCell(curvature, cell_place);
  if (record == nullptr) {
    result.error = PressureError::kInternalFault;
    return result;
  }
  const SurfaceCellResult found =
      ComputeSurfaceCellAt(call, cell_place, *record, curvature.surface_tension, curvature.lightest_density);
  result.error = found.error;
  if (found.error == PressureError::kNone) {
    result.has_curvature = true;
    result.surface_curvature = found.surface_curvature;
    result.step_limit = found.step_limit;
  }
  return result;
}

// The failure key of the item at `place` of pass `pass`: ToPressureFailureKey with 1 detail for each place. `place` is
// the cell place of passes 1, 3 and 5 and the face place of passes 2 and 4.
FLUIDITY_CPU_AND_GPU constexpr std::uint64_t
ComputeLiquidSurfaceFailureKey(std::uint32_t pass, std::uint64_t place) noexcept {
  return ToPressureFailureKey(pass, place, 0, 1);
}

// Pass 1 for the cell place `cell_place`: writes call.cells[cell_place] and returns kNoFailureKey, or writes nothing
// and returns the item's failure key (ComputeCellGeometryAt failed).
FLUIDITY_CPU_AND_GPU inline std::uint64_t
ApplyClipCellAt(const LiquidSurfaceCall& call, std::uint32_t cell_place) noexcept {
  const CellGeometryResult result = ComputeCellGeometryAt(call, cell_place);
  if (result.error != PressureError::kNone) {
    return ComputeLiquidSurfaceFailureKey(kPassClipCells, cell_place);
  }
  call.cells[cell_place] = result.geometry;
  return kNoFailureKey;
}

// Pass 2 for the face place `face_place`: writes call.face_pieces[face_place] and returns kNoFailureKey, or writes
// nothing and returns the item's failure key. `was_share_raised` is set to whether the piece's liquid share was raised
// to the least share (false on failure): the caller counts it, by an integer sum, so the order of the items cannot
// change the count.
FLUIDITY_CPU_AND_GPU inline std::uint64_t
ApplyClipFacePieceAt(const LiquidSurfaceCall& call, std::uint32_t face_place, bool& was_share_raised) noexcept {
  was_share_raised = false;
  const FacePieceResult result = ComputeFacePieceGeometryAt(call, face_place);
  if (result.error != PressureError::kNone) {
    return ComputeLiquidSurfaceFailureKey(kPassClipFacePieces, face_place);
  }
  call.face_pieces[face_place] = result.geometry;
  was_share_raised = result.was_share_raised;
  return kNoFailureKey;
}

// Pass 3 for the cell place `cell_place`: writes call.cell_eighths[cell_place] and returns kNoFailureKey, or writes
// nothing and returns the item's failure key. Requires: call.cell_eighths is not null.
FLUIDITY_CPU_AND_GPU inline std::uint64_t
ApplyCellEighthAt(const LiquidSurfaceCall& call, std::uint32_t cell_place) noexcept {
  const CellEighthResult result = ComputeCellEighthsAt(call, cell_place);
  if (result.error != PressureError::kNone) {
    return ComputeLiquidSurfaceFailureKey(kPassCellEighths, cell_place);
  }
  call.cell_eighths[cell_place] = result.geometry;
  return kNoFailureKey;
}

// Pass 4 for the face place `face_place`: writes call.face_piece_centres[face_place] and returns kNoFailureKey, or
// writes nothing and returns the item's failure key. Requires: call.face_piece_centres is not null.
FLUIDITY_CPU_AND_GPU inline std::uint64_t
ApplyFacePieceCentreAt(const LiquidSurfaceCall& call, std::uint32_t face_place) noexcept {
  const FacePieceCentreResult result = ComputeFacePieceCentreAt(call, face_place);
  if (result.error != PressureError::kNone) {
    return ComputeLiquidSurfaceFailureKey(kPassFacePieceCentres, face_place);
  }
  call.face_piece_centres[face_place] = result.centre;
  return kNoFailureKey;
}

// Pass 5 for the cell place `cell_place`: writes call.cells[cell_place].surface_curvature when the cell is a surface
// cell or an air cell with a curvature, and returns kNoFailureKey, or writes nothing and returns the item's failure
// key. `step_limit` is set to the cell's step limit (s), +infinity for a cell that is not a surface cell (an air cell
// among them) and for a failure: the caller keeps the smallest, an exact minimum in any order. Requires: as
// ComputeCurvatureAt.
FLUIDITY_CPU_AND_GPU inline std::uint64_t ApplyCurvatureAt(
    const LiquidSurfaceCall& call,
    const CurvatureCall& curvature,
    std::uint32_t cell_place,
    double& step_limit
) noexcept {
  step_limit = math::kPositiveInfinity;
  const CurvatureItemResult result = ComputeCurvatureAt(call, curvature, cell_place);
  if (result.error != PressureError::kNone) {
    return ComputeLiquidSurfaceFailureKey(kPassCurvature, cell_place);
  }
  if (result.has_curvature) {
    call.cells[cell_place].surface_curvature = result.surface_curvature;
    call.cells[cell_place].has_surface_curvature = true;
  }
  if (result.is_surface_cell) {
    step_limit = result.step_limit;
  }
  return kNoFailureKey;
}

// The failure of the item at `place` of pass `kPass` when its failure key equals `failure_key`, else the default
// PressureFailure (error kNone). Compares the key first, so only the thread that holds the key runs the item again.
// Recomputes the item and writes no array. `place` is the cell place of passes 1, 3 and 5 and the face place of passes
// 2 and 4. Each pass is its own instance, so the GPU function that writes the failure of one pass keeps only the frame
// of that pass.
template <std::uint32_t kPass>
FLUIDITY_CPU_AND_GPU inline PressureFailure FindFailureOfPassIfKeyMatches(
    const LiquidSurfaceCall& call,
    const CurvatureCall& curvature,
    std::uint32_t place,
    std::uint64_t failure_key
) noexcept {
  static_assert(kPass >= kPassClipCells && kPass <= kPassCurvature, "a pass of FindLiquidSurface");
  if (ComputeLiquidSurfaceFailureKey(kPass, place) != failure_key) {
    return {};
  }
  PressureError error = PressureError::kNone;
  if constexpr (kPass == kPassClipCells) {
    error = ComputeCellGeometryAt(call, place).error;
  } else if constexpr (kPass == kPassClipFacePieces) {
    error = ComputeFacePieceGeometryAt(call, place).error;
  } else if constexpr (kPass == kPassCellEighths) {
    error = ComputeCellEighthsAt(call, place).error;
  } else if constexpr (kPass == kPassFacePieceCentres) {
    error = ComputeFacePieceCentreAt(call, place).error;
  } else {
    error = ComputeCurvatureAt(call, curvature, place).error;
  }
  if (error == PressureError::kNone) {
    return {};
  }
  return ToLiquidSurfaceItemFailure(error, kPass, place);
}

// The failure of the item at `place` of pass `pass` when its failure key equals `failure_key`, else the default
// PressureFailure (error kNone): the CPU half's own failure comes from here, and the second launch of the GPU half runs
// the instance of FindFailureOfPassIfKeyMatches for its pass. `place` is the cell place of passes 1, 3 and 5 and the
// face place of passes 2 and 4; a pass that is not one of the five gives no failure.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
FLUIDITY_CPU_AND_GPU inline PressureFailure FindLiquidSurfaceFailureIfKeyMatches(
    const LiquidSurfaceCall& call,
    const CurvatureCall& curvature,
    std::uint32_t pass,
    std::uint32_t place,
    std::uint64_t failure_key
) noexcept {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  switch (pass) {
    case kPassClipCells:
      return FindFailureOfPassIfKeyMatches<kPassClipCells>(call, curvature, place, failure_key);
    case kPassClipFacePieces:
      return FindFailureOfPassIfKeyMatches<kPassClipFacePieces>(call, curvature, place, failure_key);
    case kPassCellEighths:
      return FindFailureOfPassIfKeyMatches<kPassCellEighths>(call, curvature, place, failure_key);
    case kPassFacePieceCentres:
      return FindFailureOfPassIfKeyMatches<kPassFacePieceCentres>(call, curvature, place, failure_key);
    case kPassCurvature:
      return FindFailureOfPassIfKeyMatches<kPassCurvature>(call, curvature, place, failure_key);
    default:
      return {};
  }
}

// NOLINTEND(modernize-avoid-c-arrays)

}  // namespace fluidity::pressure
