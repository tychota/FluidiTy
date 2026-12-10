// The per-item steps of the distance to the liquid surface: the same functions run in the CPU loops and in the GPU
// threads.
//
// Purpose: give each item of ComputeDistanceToSurface (a cell place of the moments pass, a corner place, a cell place,
//   a value of a curvature record) one function, so the CPU half, a CPU test of every thread order and the GPU half
//   write the same distances to the bit and find the same first failure.
//
// Idea: two kinds of distance. The corner and centre distances (passes 1 and 2) are the plain distance to the
// particles:
//   the smallest of |point - particle position| - radius over the particles of the read materials, capped at +2 widths
//   of the size level of the block that stores the point. A particle is a ball whose radius is
//   particle_radius_in_cell_widths times the width of the particle's own size level, one product: particles are sized
//   to their cell (eight per cell), so a radius in metres would leave the corners of big cells uncovered. A point
//   whose plain distance reads air just barely (below one radius) but whose six neighbours one width away along the
//   axes all read liquid is a hole between jittered balls and takes the largest of those six distances; a neighbour
//   inside a solid or beyond a closed grid edge is a wall, not air, and is left out of the six
//   (ComputeClosedDistanceAtPoint); every corner and centre goes through that rule. Only the particles that can lower
//   the distance are read. They are found by walking the tree of cell blocks from the blocks of size level 0 that the
//   ball of reach cap + largest particle radius touches, into the smaller blocks of each block read, and skipping a
//   block whose box is farther than the distance found so far plus the largest particle radius. The 27 blocks of the
//   point's own size level with the bigger block and the smaller blocks are not enough: a particle of a bigger cell has
//   a ball as wide as its cell and can sit in a block of the same size level as the point's bigger block, beside it (a
//   point in a block of size level 1 inside the first block of size level 0 and a particle in the second block of size
//   level 0: see ParticleBeyondTheDesignNeighbourhood_IsStillFound). The minimum is exact in any order and a skipped
//   block holds no particle that could lower it, so the result is the minimum over all the particles, to rounding.
//   The curvature records hold the smoothed particle distance instead (pressure/smoothed_distance_math.h): the moments
//   pass first sums, for each cell place, the rest volume and the first moment of the liquid of the particles in it
//   (CellLiquidMoments); each value of a record, the cell's centre and its 18 curvature points, then sums those moments
//   over the cells within 4 widths of the cell (kSmoothingRadiusInWidths) in the order of the same block walk, and
//   turns the weighted centroid of that liquid into a distance. Five passes follow each other: the moments of every
//   cell place of the grid, pass 1 every corner place, pass 2 every cell place of the range, and pass 3 the centre and
//   the 18 curvature points of each curvature cell. A failing item is reported with its failure key (pass, place,
//   detail), so the first failure is the same on every processor. A corner value is written at every lattice place of
//   every block and is computed from the block that stores the point, so all the places of one point hold one value.
//   Example: a particle of size level 0 in a grid with 0.05 m cells, radius 0.25 widths: its radius is 0.0125 m, and a
//   point 0.1 m from its centre has the plain distance 0.0875 m.
//
// Words:
//   read material   a material whose particles are read: a liquid, never a gas marker or a blocking material
//   curvature cell  a cell that gets a record of the distances at its centre and its curvature points: a liquid cell
//                   that touches air or an open grid edge, an air cell that touches liquid, or, for one material with
//                   surface tension, a cell within two touching steps of a cell of the other sign
//   distance cap    +2 widths of the size level of the block that stores the value, for corners and centres
// Owns:    kPassCorners, kPassCentres, kPassCurvaturePoints, kPassParticleSizeLevels, kPassCellMoments, CurvatureRule,
//          CellKind, DistanceToSurfaceCall, DistanceResult, CurvatureCellResult, ComputeDistanceCap, RootBlockSpan,
//          ComputeRootBlockSpan, ApplyToRootBlocksInReach, ComputeDistanceAtPoint, ComputeClosedDistanceAtPoint,
//          ComputeCornerDistanceAt, FindStoringBlock, ComputeCentreDistanceAt, CellMomentsResult, ComputeCellMomentsAt,
//          SmoothingSums, ApplyBlockMoments, ApplyBlockTreeMoments, ComputeSmoothedDistanceAt, ClosedFacePieceResult,
//          ComputeIsClosedFacePiece, SolidDistanceResult, ComputeSolidDistanceAt, ComputeSolidDistanceInCell,
//          WallAcrossFaceResult, ComputeIsWallAcrossFace, ReadAxisOfVec3,
//          ComputeVec3WithAxisReplaced, ComputeFractionInCell, FindFacePieceAtLine, ComputeIsEdgeFaceClosedAtLine,
//          WallNeighbourResult, FindCellOfLine, ComputeCoordinateInsideCell, ToSnappedFraction, ComputeIsWallNeighbour,
//          PointInSolidResult, ComputeIsPointInSolid, ComputeIsNeighbourSkipped,
//          kMirrorSearchReachInWidths, MirrorPlaneResult, ToPlaneWithinReach, FindMirrorPlaneAlongAxis,
//          AxisMirrorPlanesResult, FindMirrorPlanesOnAxis, MirrorBoxResult, FindMirrorBox, ReadCentreDistanceOfCell,
//          ComputeIsCurvatureCell, ComputeIsNearSurface, ComputeCurvatureValueAt, ComputeDistanceFailureKey,
//          ComputeLargestParticleRadius, ToDistanceItemFailure, kCurvatureCellDestination, kOtherCellDestination,
//          kCurvatureDestinationCount, ApplyCellMomentsPassAt, ApplyCornerPassAt, ApplyCentrePassAt,
//          ApplyCurvatureChoiceAt, ApplyCurvatureValueAt, FindCellMomentsFailureIfKeyMatches,
//          FindCornerFailureIfKeyMatches, FindCentreFailureIfKeyMatches, FindCurvatureFailureIfKeyMatches,
//          ComputeParticleSizeLevelKey, ApplyParticleSizeLevelCheckAt, FindParticleSizeLevelFailureIfKeyMatches
// Uses:    FLUIDITY_CPU_AND_GPU (base/cpu_and_gpu.h), math::Min, math::IsFinite (base/scalar_math.h), Vec3,
//          math::Length (base/vec3.h), GridTables, ComputeCellWidth, ToSizeLevel, ComputeCellCenter,
//          ComputeIsActiveCellPlace, ComputeLocalPlaceCoord, FindCellLow, FindCellHigh, FindCellBlock
//          (grid/grid_tables.h), ComputeCornerPosition, FindCornerPlaceInSizeLevel, LatticePoint
//          (grid/cell_corners.h), FindFacePieces (grid/touching_cells.h), the id types, ComputePackedId, kIdCellMark,
//          kMaxCoord (grid/grid_ids.h), ParticleFields, ToSizeLevel (particles/particle_fields.h),
//          ToCurvaturePointOffset, kCurvaturePointCount, kCurvatureValueCount (pressure/surface_tension.h),
//          CellLiquidMoments, kSmoothingRadiusInWidths, ComputeSmoothingWeight, ComputeSmoothedDistanceFromSums,
//          MirrorBox, AxisMirrorPlanes, ComputeFoldedPoint, ComputeIsInsideMirrorBox, ApplyAxisMirrorImages
//          (pressure/smoothed_distance_math.h), ComputeFaceAreas, FaceAreas (pressure/geometry_clip_math.h),
//          PressureError (pressure/pressure_error.h), PressureFailure,
//          DistancesAtCurvaturePoints (pressure/surface_tension.h), ToPressureFailureKey, kFailureKeyPassLimit,
//          kNoFailureKey, kInternalFaultFailureKey (pressure/pressure_status_record.h)
// Used by: the CPU half of ComputeDistanceToSurface (pressure/distance_to_surface_cpu.cc), its GPU half
//          (pressure/distance_to_surface_gpu.cu) and the tests of the steps
// Read:    docs/method-paper/fluidity-method.typ <sec-liquid-surface>

#pragma once

#include <cassert>
#include <cstdint>

#include "fluidity/base/cpu_and_gpu.h"
#include "fluidity/base/scalar_math.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/cell_corners.h"
#include "fluidity/grid/find_cell_at.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/touching_cells.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/pressure/geometry_clip_math.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_status_record.h"
#include "fluidity/pressure/smoothed_distance_math.h"
#include "fluidity/pressure/surface_tension.h"

namespace fluidity::pressure {

// The passes of the distance items, as the failure key names them: the order in which the CPU half checks them.
inline constexpr std::uint32_t kPassCorners = 1;
inline constexpr std::uint32_t kPassCentres = 2;
inline constexpr std::uint32_t kPassCurvaturePoints = 3;
static_assert(kPassCorners < kFailureKeyPassLimit, "a pass number must fit the failure key");
static_assert(kPassCentres < kFailureKeyPassLimit, "a pass number must fit the failure key");
static_assert(kPassCurvaturePoints < kFailureKeyPassLimit, "a pass number must fit the failure key");
// The check of the read particles' size levels, which both halves run before pass 1. On the GPU it is a launch of its
// own with a record of its own, so its key is never compared with the keys of the passes: 4 only keeps the numbers of
// one call apart.
inline constexpr std::uint32_t kPassParticleSizeLevels = 4;
static_assert(kPassParticleSizeLevels < kFailureKeyPassLimit, "a pass number must fit the failure key");
// The cell liquid moments, which both halves run after that check and before pass 1. On the GPU it is a launch of its
// own with a record of its own, so its key is never compared with the keys of the passes either.
inline constexpr std::uint32_t kPassCellMoments = 5;
static_assert(kPassCellMoments < kFailureKeyPassLimit, "a pass number must fit the failure key");

// Which cells get the distances at their curvature points.
enum class CurvatureRule : std::uint8_t {
  kNone,  // No cell: no ingredient has surface tension.
  kLiquidBesideAir,  // Every liquid cell (centre distance below 0) that touches air (centre distance at or above 0) or
                     // an open grid edge, and every air cell that touches liquid, across any part of a side. A face
                     // piece that a solid closes, on the grid edge or inside the grid, is a wall, not air.
  kNearSurface,  // Every cell within two touching steps of a cell of the other sign: see ComputeIsNearSurface.
};

// Everything the per-item functions read and write, valid on the processor the functions run on.
struct DistanceToSurfaceCall {
  grid::GridTables tables{};
  grid::CellBlockRange blocks{};  // The range: pass 2 fills the cell places of these blocks, pass 3 reads them.
  // One entry for each material of the scene, indexed by material index. Each covers every cell block of the grid
  // (cell_blocks.first_block 0) and describes the grouping the call was checked for. An entry of a material that is not
  // read is never used.
  const particles::ParticleFields* fields = nullptr;
  // One byte for each material, indexed by material index: 1 when the material's particles are read, else 0.
  const std::uint8_t* is_read = nullptr;
  std::uint32_t material_count = 0;
  // No unit, above 0. A particle's radius is this times the width of its own size level (one product).
  double particle_radius_in_cell_widths = 0;
  // m. At least the radius of every read particle: particle_radius_in_cell_widths times the width of size level 0, the
  // widest cell, or 0 when no particle is read. It bounds the blocks a point must look at.
  double largest_particle_radius = 0;
  CurvatureRule curvature_rule = CurvatureRule::kNone;
  double* corner_distance = nullptr;  // m, by corner place index of the whole grid. Written by pass 1, read for none.
  double* centre_distance = nullptr;  // m, by cell place index of the whole grid. Written by pass 2, read by pass 3.
  // By cell place index of the whole grid. Written by the moments pass (kPassCellMoments), read by the curvature
  // values. Null when the call has no curvature cells (CurvatureRule::kNone), which neither writes nor reads it.
  CellLiquidMoments* cell_liquid_moments = nullptr;
  // m, by corner place index of the whole grid, positive outside every solid. Read by the choice of the curvature cells
  // (a liquid cell beside a face piece that a solid closes is no surface cell) and by FindMirrorBox. Null when the call
  // has no curvature cells (CurvatureRule::kNone), which neither reads it.
  const double* corner_distance_to_solid = nullptr;
};

// A distance, and whether it can be kept.
struct DistanceResult {
  double distance = 0;  // m. Meaningful when error is kNone.
  // kNone; kNotFinite (a distance that is not finite, or a position that is not); kInternalFault (a place of a block
  // the grid does not have); kBadInput (a read particle whose size level is not below grid::kMaxSizeLevels, which the
  // check before the passes makes unreachable in a call).
  PressureError error = PressureError::kNone;
};

// Whether a cell is a curvature cell, and whether that could be found.
struct CurvatureCellResult {
  bool is_curvature_cell = false;
  PressureError error = PressureError::kNone;  // kNone, or an error of DistanceResult.
};

// Computes the distance cap of block `block`: +2 widths of the block's size level, in m.
// Requires: block < tables.block_count.
FLUIDITY_CPU_AND_GPU inline double ComputeDistanceCap(const grid::GridTables& tables, std::uint32_t block) noexcept {
  return 2.0 * grid::ComputeCellWidth(tables.frame, grid::ToSizeLevel(tables, grid::CellBlockIndex{block}));
}

// Reads the particles of one block into `*distance`: lowers it to the smallest |point - position| - radius found.
// Returns kNone, kNotFinite for a candidate that is not finite, or kBadInput for a particle size level that is not
// below grid::kMaxSizeLevels. The kBadInput is a defensive path only: both halves of ComputeDistanceToSurface check the
// size level of every read particle before any pass (the CPU loop over the particles, the GPU check with a failure
// key), so after that check no walk reaches it, and no failure that a call reports comes from here; the failure a call
// reports for a bad size level, and its magnitude, is the check's. On an error `*distance` is unspecified. For this
// header's own functions.
FLUIDITY_CPU_AND_GPU inline PressureError
ApplyBlockParticles(const DistanceToSurfaceCall& call, std::uint32_t block, Vec3 point, double* distance) noexcept {
  for (std::uint32_t material = 0; material < call.material_count; ++material) {
    if (call.is_read[material] == 0) {
      continue;
    }
    const particles::ParticleFields& fields = call.fields[material];
    const std::uint64_t first_particle = fields.group_begin[block];
    const std::uint64_t end_particle = fields.group_begin[block + 1];
    for (std::uint64_t particle = first_particle; particle < end_particle; ++particle) {
      const auto particle_size_level = static_cast<int>(static_cast<std::uint8_t>(fields.size_level[particle]));
      if (particle_size_level >= grid::kMaxSizeLevels) {
        return PressureError::kBadInput;
      }
      const double particle_width =
          grid::ComputeCellWidth(call.tables.frame, particles::ToSizeLevel(fields.size_level[particle]));
      const double particle_radius = call.particle_radius_in_cell_widths * particle_width;
      const double candidate_distance = math::Length(point - fields.position[particle]) - particle_radius;
      if (!math::IsFinite(candidate_distance)) {
        return PressureError::kNotFinite;
      }
      *distance = math::Min(*distance, candidate_distance);
    }
  }
  return PressureError::kNone;
}

// Computes the distance from `point` to the box of block `block`, in m: 0 for a point inside or on it.
//
// Method: the box of a block of size level l, with block coordinate c, is [origin + 4 c h_l, origin + (4 c + 4) h_l]
//   on each axis (a product then a sum); the distance is the length of the part of the point's offset that lies
//   outside the box on each axis. No particle of the block is nearer to the point than this.
// Requires: block < tables.block_count.
FLUIDITY_CPU_AND_GPU inline double
ComputeDistanceToBlockBox(const grid::GridTables& tables, std::uint32_t block, Vec3 point) noexcept {
  const grid::CellCoord block_coord = grid::ToCellCoord(grid::CellId{.value = tables.block_ids[block].value});
  const double block_width =
      4.0 * grid::ComputeCellWidth(tables.frame, grid::ToSizeLevel(tables, grid::CellBlockIndex{block}));
  const double low_x = tables.frame.origin.x + (static_cast<double>(block_coord.x) * block_width);
  const double low_y = tables.frame.origin.y + (static_cast<double>(block_coord.y) * block_width);
  const double low_z = tables.frame.origin.z + (static_cast<double>(block_coord.z) * block_width);
  const Vec3 outside = {
      .x = math::Max(math::Max(low_x - point.x, point.x - (low_x + block_width)), 0.0),
      .y = math::Max(math::Max(low_y - point.y, point.y - (low_y + block_width)), 0.0),
      .z = math::Max(math::Max(low_z - point.z, point.z - (low_z + block_width)), 0.0),
  };
  return math::Length(outside);
}

// The most blocks waiting in the walk of one tree: 8 for each of the grid::kMaxSizeLevels size levels. The real bound
// is lower (1 + 7 x 15 = 106): each block read adds at most 8, and the walk goes down at most 15 size levels.
inline constexpr int kMaxPendingBlocks = 8 * grid::kMaxSizeLevels;

// Reads the particles of the tree of blocks under `root_block` into `*distance`: a block whose box is at least
// `*distance` + call.largest_particle_radius from `point` is left out with all its smaller blocks, since no particle in
// it can lower the distance. Returns as ApplyBlockParticles, and kInternalFault when the walk would hold more than
// kMaxPendingBlocks blocks, which no grid does. For this header's own functions.
FLUIDITY_CPU_AND_GPU inline PressureError
ApplyBlockTree(const DistanceToSurfaceCall& call, std::uint32_t root_block, Vec3 point, double* distance) noexcept {
  // NOLINTNEXTLINE(modernize-avoid-c-arrays): a plain array, since GPU code cannot call std::array's member functions.
  std::uint32_t pending[kMaxPendingBlocks];
  int pending_count = 0;
  pending[pending_count++] = root_block;
  while (pending_count > 0) {
    const std::uint32_t block = pending[--pending_count];
    if (ComputeDistanceToBlockBox(call.tables, block, point) - call.largest_particle_radius >= *distance) {
      continue;
    }
    const PressureError error = ApplyBlockParticles(call, block, point, distance);
    if (error != PressureError::kNone) {
      return error;
    }
    for (std::uint32_t eighth = 0; eighth < 8; ++eighth) {
      const std::uint32_t smaller_block = call.tables.smaller_blocks[(std::uint64_t{block} * 8) + eighth];
      if (smaller_block == grid::kNoIndex) {
        continue;
      }
      if (pending_count >= kMaxPendingBlocks) {
        return PressureError::kInternalFault;
      }
      pending[pending_count++] = smaller_block;
    }
  }
  return PressureError::kNone;
}

// The first and the last block coordinate of size level 0 on one axis, both included.
struct RootBlockSpan {
  std::int32_t first_block_coord = 0;
  std::int32_t last_block_coord = 0;
};

// Computes the first and the last block coordinate of size level 0 whose box can hold a particle within `reach` of
// `coordinate`, on one axis: floor((coordinate - reach - origin) / block width) and floor((coordinate + reach - origin)
// / block width), each held to the range of a block coordinate: -(kMaxCoord + 1) / 4 = -2^16 to kMaxCoord / 4 =
// 2^16 - 1, the block coordinates an id keeps. A ball wholly beyond one end of that range gives the one coordinate at
// that end twice, which the walk then finds no block in, or a block that its box test prunes. For this header's own
// functions.
FLUIDITY_CPU_AND_GPU inline RootBlockSpan
ComputeRootBlockSpan(double origin, double block_width, double coordinate, double reach) noexcept {
  constexpr std::int32_t kSmallestBlockCoord = -(grid::kMaxCoord + 1) / 4;
  constexpr std::int32_t kLargestBlockCoord = grid::kMaxCoord / 4;
  const auto smallest_block_coord = static_cast<double>(kSmallestBlockCoord);
  const auto largest_block_coord = static_cast<double>(kLargestBlockCoord);
  const double first = math::Floor((coordinate - reach - origin) / block_width);
  const double last = math::Floor((coordinate + reach - origin) / block_width);
  // Both ends are held to both bounds: a ball wholly beyond one end of the range would otherwise leave an end outside
  // the range of std::int32_t, which a conversion cannot take.
  return {
      .first_block_coord =
          static_cast<std::int32_t>(math::Min(math::Max(first, smallest_block_coord), largest_block_coord)),
      .last_block_coord =
          static_cast<std::int32_t>(math::Max(math::Min(last, largest_block_coord), smallest_block_coord)),
  };
}

// Calls apply_root(root_block) for every block of size level 0 that the ball of `reach` (m) around `point` touches, in
// the order z, then y, then x of the block coordinate, and stops at the first error it returns. A root is found by its
// block coordinate (its id is packed from the block coordinate, so the block at -2^16 is found too); a position with no
// block is left out. A reach that touches more block positions than the grid has blocks walks the grid's blocks of size
// level 0 in ascending index instead of counting positions. `apply_root` takes the index of the block and returns a
// PressureError. Requires: reach is finite. For this header's own functions.
template <typename ApplyRoot>
FLUIDITY_CPU_AND_GPU inline PressureError
ApplyToRootBlocksInReach(const DistanceToSurfaceCall& call, Vec3 point, double reach, ApplyRoot apply_root) noexcept {
  const double root_width = 4.0 * call.tables.frame.biggest_cell_width;
  const grid::GridFrame& frame = call.tables.frame;
  const RootBlockSpan span_x = ComputeRootBlockSpan(frame.origin.x, root_width, point.x, reach);
  const RootBlockSpan span_y = ComputeRootBlockSpan(frame.origin.y, root_width, point.y, reach);
  const RootBlockSpan span_z = ComputeRootBlockSpan(frame.origin.z, root_width, point.z, reach);
  const double span_block_count = (static_cast<double>(span_x.last_block_coord) - span_x.first_block_coord + 1.0)
      * (static_cast<double>(span_y.last_block_coord) - span_y.first_block_coord + 1.0)
      * (static_cast<double>(span_z.last_block_coord) - span_z.first_block_coord + 1.0);
  if (span_block_count > static_cast<double>(call.tables.block_count)) {
    // The ball reaches more block positions than the grid has blocks: walk the blocks of size level 0 of the grid
    // instead.
    for (std::uint32_t root = 0; root < call.tables.block_count; ++root) {
      if (call.tables.bigger_block[root] != grid::kNoIndex) {
        continue;
      }
      const PressureError error = apply_root(root);
      if (error != PressureError::kNone) {
        return error;
      }
    }
    return PressureError::kNone;
  }
  for (std::int32_t block_z = span_z.first_block_coord; block_z <= span_z.last_block_coord; ++block_z) {
    for (std::int32_t block_y = span_y.first_block_coord; block_y <= span_y.last_block_coord; ++block_y) {
      for (std::int32_t block_x = span_x.first_block_coord; block_x <= span_x.last_block_coord; ++block_x) {
        const grid::CellBlockId root_id = {
            .value = grid::ComputePackedId(
                grid::kIdCellMark,
                grid::SizeLevel{0},
                {.x = block_x, .y = block_y, .z = block_z}
            ),
        };
        const grid::CellBlockIndex root = grid::FindCellBlock(call.tables, root_id);
        if (root.value == grid::kNoIndex) {
          continue;
        }
        const PressureError error = apply_root(root.value);
        if (error != PressureError::kNone) {
          return error;
        }
      }
    }
  }
  return PressureError::kNone;
}

// Computes the distance to the liquid surface at `point` (m, world), not above `cap` (m).
//
// Method: the distance starts at `cap`. Each block of size level 0 that the ball of reach cap +
//   call.largest_particle_radius around the point touches is walked with ApplyBlockTree (ApplyToRootBlocksInReach).
//   Each particle lowers the distance to |point - position| - radius, radius being call.particle_radius_in_cell_widths
//   times the width of the particle's own size level. Differences of exact doubles, a product, a sum of squares and a
//   square root: the same bits on the CPU and the GPU, unless a value is NaN.
// Units: m.
// Example: one particle of size level 0 at the origin, 0.05 m cells, radius 0.25 widths, point {0.1, 0, 0}, cap 0.1:
//   0.0875 m. With no particle read, the cap. The value is the plain minimum over the particles; the items of the
//   three passes call ComputeClosedDistanceAtPoint, which can replace it for a hole. A reach that is not finite is
//   kNotFinite.
// Requires: the fields of every read material cover every block with a valid grouping, with no particle moved since
//   (grid grouped with max_move_since_grouped 0), so every particle lies in the box of its block; a looser grouping
//   must widen the skip test of ApplyBlockTree by the move, or a particle outside its block's box could be skipped.
//   call.largest_particle_radius is not below any read particle's radius; cap is finite.
FLUIDITY_CPU_AND_GPU inline DistanceResult
ComputeDistanceAtPoint(const DistanceToSurfaceCall& call, Vec3 point, double cap) noexcept {
  double distance = cap;
  const double reach = cap + call.largest_particle_radius;
  if (!math::IsFinite(reach)) {
    return {.error = PressureError::kNotFinite};
  }
  const PressureError error = ApplyToRootBlocksInReach(call, point, reach, [&](std::uint32_t root_block) {
    return ApplyBlockTree(call, root_block, point, &distance);
  });
  if (error != PressureError::kNone) {
    return {.error = error};
  }
  return {.distance = distance};
}

// Says whether the face piece at `face` is closed by a solid: its open area is 0, computed from its four corner solid
// distances (`corner_distance_to_solid`, m, by corner place) with the rule of Task 49a (ComputeFaceAreas), whether it
// lies on the grid edge or between two cells. The open area does not read the liquid surface, so this is the very
// double that FindLiquidSurface writes as the piece's open area. error is kInternalFault for a face piece with a
// corner that has no place, and kNotFinite for a corner distance that is not finite; is_closed is then false. For this
// header's own functions and the surface-cell rule of pressure/liquid_surface_steps.h. A null
// `corner_distance_to_solid` means no solid: no face piece is closed (the curvature cells of a formula field, which
// the test scenes build without a solid, keep the rule they had).
struct ClosedFacePieceResult {
  bool is_closed = false;
  PressureError error = PressureError::kNone;
};

FLUIDITY_CPU_AND_GPU inline ClosedFacePieceResult ComputeIsClosedFacePiece(
    const grid::GridTables& tables,
    grid::FacePlaceIndex face,
    const double* corner_distance_to_solid
) noexcept {
  if (corner_distance_to_solid == nullptr) {
    return {};
  }
  const grid::FaceCorners corner_places = grid::FindCornerPlaces(tables, face);
  // NOLINTBEGIN(modernize-avoid-c-arrays): plain arrays, since GPU code cannot call std::array's member functions.
  double solid_distance[4];
  const double no_surface_distance[4] = {0.0, 0.0, 0.0, 0.0};
  // NOLINTEND(modernize-avoid-c-arrays)
  for (int corner = 0; corner < 4; ++corner) {
    const std::uint32_t corner_place = corner_places.corners[corner].value;
    if (corner_place == grid::kNoIndex) {
      return {.error = PressureError::kInternalFault};
    }
    solid_distance[corner] = corner_distance_to_solid[corner_place];
    if (!math::IsFinite(solid_distance[corner])) {
      return {.error = PressureError::kNotFinite};
    }
  }
  const FaceAreas areas = ComputeFaceAreas(no_surface_distance, solid_distance, grid::ComputeFaceArea(tables, face));
  return {.is_closed = areas.open_area == 0.0};
}

// The solid distance at a position of a cell, and whether it could be read.
struct SolidDistanceResult {
  double distance = 0;  // m. Meaningful when error is kNone.
  PressureError error = PressureError::kNone;  // kNone, kInternalFault (a corner with no place), kNotFinite.
};

// Interpolates the solid distance (m) trilinearly in the eight corner values of the cell at `cell`, read from
// `corner_distance_to_solid` (m, by corner place, not null), at the position that has the fractions `fraction` of the
// cell's width from its low corner on each axis, each in [0, 1] (0 and 1 give the corner values on that side
// exactly). The corners are in grid::FindCornerPlaces order. For this header's own functions and the surface-cell
// rule of pressure/liquid_surface_steps.h.
FLUIDITY_CPU_AND_GPU inline SolidDistanceResult ComputeSolidDistanceAt(
    const grid::GridTables& tables,
    const double* corner_distance_to_solid,
    grid::CellPlaceIndex cell,
    Vec3 fraction
) noexcept {
  const grid::CellCorners corner_places = grid::FindCornerPlaces(tables, cell);
  // NOLINTNEXTLINE(modernize-avoid-c-arrays): a plain array, since GPU code cannot call std::array's member functions.
  double corner_solid_distance[8];
  for (int corner = 0; corner < 8; ++corner) {
    const std::uint32_t corner_place = corner_places.corners[corner].value;
    if (corner_place == grid::kNoIndex) {
      return {.error = PressureError::kInternalFault};
    }
    corner_solid_distance[corner] = corner_distance_to_solid[corner_place];
    if (!math::IsFinite(corner_solid_distance[corner])) {
      return {.error = PressureError::kNotFinite};
    }
  }
  // NOLINTBEGIN(modernize-avoid-c-arrays): plain arrays, since GPU code cannot call std::array's member functions.
  double along_x[4];
  double along_y[2];
  // NOLINTEND(modernize-avoid-c-arrays)
  for (std::size_t row = 0; row < 4; ++row) {
    along_x[row] =
        (corner_solid_distance[row * 2] * (1.0 - fraction.x)) + (corner_solid_distance[(row * 2) + 1] * fraction.x);
  }
  for (std::size_t layer = 0; layer < 2; ++layer) {
    along_y[layer] = (along_x[layer * 2] * (1.0 - fraction.y)) + (along_x[(layer * 2) + 1] * fraction.y);
  }
  return {.distance = (along_y[0] * (1.0 - fraction.z)) + (along_y[1] * fraction.z)};
}

// ComputeSolidDistanceAt for the call's own solid (call.corner_distance_to_solid, not null). For this header's own
// functions.
FLUIDITY_CPU_AND_GPU inline SolidDistanceResult
ComputeSolidDistanceInCell(const DistanceToSurfaceCall& call, grid::CellPlaceIndex cell, Vec3 fraction) noexcept {
  return ComputeSolidDistanceAt(call.tables, call.corner_distance_to_solid, cell, fraction);
}

// What a liquid cell's side is, seen from the liquid: a wall (a solid closes it, or the cell across lies in a solid),
// or air.
struct WallAcrossFaceResult {
  bool is_wall = false;
  PressureError error = PressureError::kNone;  // kNone, kInternalFault, kNotFinite; is_wall is then false.
};

// Says whether the air side of face piece `face` is a wall, not air, for the liquid cell on its other side: the face
// piece is closed by a solid (ComputeIsClosedFacePiece, on the grid edge or between two cells), or the cell on the air
// side, `air_side_cell` (kNoIndex at the grid edge), has its centre inside a solid, the solid distance at the centre
// (m, trilinear in the cell's eight corners) being 0 or less. The second covers a solid that begins in the near half of
// the next cell, where the face piece is open and the cell across holds a sliver of fluid, and a closed grid edge
// whose solid begins in the near half of the last cell. This is the one rule that the choice of the curvature cells
// (ComputeTouchesOtherKind) and the surface cells (ComputeIsSurfaceCell) share, so they agree to the bit. A null
// `corner_distance_to_solid` means no solid: no wall. For this header's own functions and
// pressure/liquid_surface_steps.h.
FLUIDITY_CPU_AND_GPU inline WallAcrossFaceResult ComputeIsWallAcrossFace(
    const grid::GridTables& tables,
    grid::FacePlaceIndex face,
    grid::CellPlaceIndex air_side_cell,
    const double* corner_distance_to_solid
) noexcept {
  if (corner_distance_to_solid == nullptr) {
    return {};
  }
  const ClosedFacePieceResult closed = ComputeIsClosedFacePiece(tables, face, corner_distance_to_solid);
  if (closed.error != PressureError::kNone || closed.is_closed) {
    return {.is_wall = closed.is_closed, .error = closed.error};
  }
  if (air_side_cell.value == grid::kNoIndex) {
    return {};
  }
  const SolidDistanceResult at_centre =
      ComputeSolidDistanceAt(tables, corner_distance_to_solid, air_side_cell, {.x = 0.5, .y = 0.5, .z = 0.5});
  if (at_centre.error != PressureError::kNone) {
    return {.error = at_centre.error};
  }
  return {.is_wall = at_centre.distance <= 0.0};
}

// The coordinate of `vector` on axis `axis` (0 x, 1 y, 2 z). For this header's own functions.
FLUIDITY_CPU_AND_GPU constexpr double ReadAxisOfVec3(Vec3 vector, int axis) noexcept {
  if (axis == 0) {
    return vector.x;
  }
  if (axis == 1) {
    return vector.y;
  }
  return vector.z;
}

// `vector` with its coordinate on axis `axis` (0 x, 1 y, 2 z) replaced by `value`. For this header's own functions.
FLUIDITY_CPU_AND_GPU constexpr Vec3 ComputeVec3WithAxisReplaced(Vec3 vector, int axis, double value) noexcept {
  return {
      .x = axis == 0 ? value : vector.x,
      .y = axis == 1 ? value : vector.y,
      .z = axis == 2 ? value : vector.z,
  };
}

// The fractions of the width of the cell at `cell`, from its low corner on each axis, of `position` (m, world), each
// held to [0, 1]. For this header's own functions.
FLUIDITY_CPU_AND_GPU inline Vec3
ComputeFractionInCell(const grid::GridTables& tables, grid::CellPlaceIndex cell, Vec3 position) noexcept {
  const Vec3 cell_centre = grid::ComputeCellCenter(tables, cell);
  const double cell_width =
      grid::ComputeCellWidth(tables.frame, grid::ToSizeLevel(tables, grid::ToCellBlockIndex(cell)));
  return {
      .x = math::Max(math::Min(((position.x - cell_centre.x) / cell_width) + 0.5, 1.0), 0.0),
      .y = math::Max(math::Min(((position.y - cell_centre.y) / cell_width) + 0.5, 1.0), 0.0),
      .z = math::Max(math::Min(((position.z - cell_centre.z) / cell_width) + 0.5, 1.0), 0.0),
  };
}

// Finds the face piece of the cell at `cell` on side `side` (+1 high, -1 low) of axis `axis` that the line through
// `line_point` along the axis crosses; kNoIndex when the cell has none there. A cell beside a size step has up to four
// face pieces on a side: the one whose square holds the other two coordinates of the point, low sides included, is the
// one. For this header's own functions.
FLUIDITY_CPU_AND_GPU inline grid::FacePlaceIndex FindFacePieceAtLine(
    const DistanceToSurfaceCall& call,
    grid::CellPlaceIndex cell,
    int axis,
    double side,
    Vec3 line_point
) noexcept {
  const Vec3 cell_centre = grid::ComputeCellCenter(call.tables, cell);
  const grid::CellFacePieces face_pieces = grid::FindFacePieces(call.tables, cell);
  for (int piece = 0; piece < face_pieces.count; ++piece) {
    const grid::FacePlaceIndex face = face_pieces.faces[piece];
    if (static_cast<int>(grid::ToAxis(face)) != axis) {
      continue;
    }
    const Vec3 face_centre = grid::ComputeFacePosition(call.tables, face);
    const double side_offset = side * (ReadAxisOfVec3(face_centre, axis) - ReadAxisOfVec3(cell_centre, axis));
    if (!(side_offset > 0.0)) {
      continue;
    }
    const double face_width =
        grid::ComputeCellWidth(call.tables.frame, grid::ToSizeLevel(call.tables, grid::ToCellBlockIndex(face)));
    bool does_square_hold_line = true;
    for (int across_axis = 0; across_axis < 3; ++across_axis) {
      if (across_axis == axis) {
        continue;
      }
      const double offset_in_square =
          ReadAxisOfVec3(line_point, across_axis) - ReadAxisOfVec3(face_centre, across_axis);
      does_square_hold_line =
          does_square_hold_line && offset_in_square >= -0.5 * face_width && offset_in_square < 0.5 * face_width;
    }
    if (does_square_hold_line) {
      return face;
    }
  }
  return grid::FacePlaceIndex{grid::kNoIndex};
}

// Says whether the face piece of the cell at `cell` on side `side` (+1 high, -1 low) of axis `axis`, the one that the
// line through `line_point` along the axis crosses (FindFacePieceAtLine), is closed by a solid
// (ComputeIsClosedFacePiece). A side with no such piece is not closed. For this header's own functions.
FLUIDITY_CPU_AND_GPU inline ClosedFacePieceResult ComputeIsEdgeFaceClosedAtLine(
    const DistanceToSurfaceCall& call,
    grid::CellPlaceIndex cell,
    int axis,
    double side,
    Vec3 line_point
) noexcept {
  const grid::FacePlaceIndex face = FindFacePieceAtLine(call, cell, axis, side, line_point);
  if (face.value == grid::kNoIndex) {
    return {};
  }
  return ComputeIsClosedFacePiece(call.tables, face, call.corner_distance_to_solid);
}

// Whether a neighbour point of a hole is a wall, not air, and whether that could be found.
struct WallNeighbourResult {
  bool is_wall = false;
  PressureError error = PressureError::kNone;  // kNone, kInternalFault, kNotFinite; is_wall is then false.
};

// Finds the cell that holds `position` (m, world) the way grid::FindCellAt does (a position on a face, edge or corner
// of cells has one cell, the one above on each axis). A position on the high boundary of the grid on an axis other than
// `axis` (any axis when `axis` is -1) has none there, so those coordinates are moved `lateral_shift` (m) down and the
// cell below is read: the cell of a point of a line along `axis` that lies on the outer face of the grid. kNoIndex when
// there is no cell.
// For this header's own functions.
FLUIDITY_CPU_AND_GPU inline grid::CellPlaceIndex
FindCellOfLine(const grid::GridTables& tables, Vec3 position, int axis, double lateral_shift) noexcept {
  const grid::CellPlaceIndex first = grid::FindCellAt(tables, position);
  if (first.value != grid::kNoIndex) {
    return first;
  }
  return grid::FindCellAt(
      tables,
      {
          .x = axis == 0 ? position.x : position.x - lateral_shift,
          .y = axis == 1 ? position.y : position.y - lateral_shift,
          .z = axis == 2 ? position.z : position.z - lateral_shift,
      }
  );
}

// The coordinate `value` held to the span of the cell of centre `cell_centre` and width `cell_width` along one axis,
// less `inset` (m) at each end: a line that runs on the boundary between cells is moved into the cell that was
// chosen for it, so the face piece of that cell holds it whatever the rounding. For this header's own functions.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: four doubles in m; the names say which is which.
FLUIDITY_CPU_AND_GPU constexpr double
ComputeCoordinateInsideCell(double value, double cell_centre, double cell_width, double inset) noexcept {
  const double half_span = (0.5 * cell_width) - inset;
  return math::Max(math::Min(value, cell_centre + half_span), cell_centre - half_span);
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// A fraction of a cell's width within 1e-9 of 0, 1/2 or 1 is that value exactly: a corner or a centre of a cell is at
// one of them, and the quotient of positions that gives the fraction is off by rounding, 1e-16 of the width. For this
// header's own functions.
FLUIDITY_CPU_AND_GPU constexpr double ToSnappedFraction(double fraction) noexcept {
  constexpr double kSnapDistance = 1e-9;  // Of the cell's width.
  if (fraction < kSnapDistance) {
    return 0.0;
  }
  if (fraction > 1.0 - kSnapDistance) {
    return 1.0;
  }
  if (fraction > 0.5 - kSnapDistance && fraction < 0.5 + kSnapDistance) {
    return 0.5;
  }
  return fraction;
}

// Says whether the neighbour q = `point` + `signed_step` e_axis (m, world) of a hole point reads air only because
// something solid is there, not because there is air: no particle can be in a solid, so the particle field reads air
// there whatever the liquid is. `axis` is 0 (x), 1 (y) or 2 (z); `signed_step` is +axis_step or -axis_step in m.
// Without a solid (call.corner_distance_to_solid null) nothing is a wall. The solid is the one the surface cells read
// (ComputeIsWallAcrossFace), no second notion.
//
// Method: a quarter of the smallest cell width (the probe) separates the cells on the two sides of a face, as in
//   FindMirrorPlaneAlongAxis. The cell behind is the one at `point` moved the probe against the step, the cell
//   across the one at q moved the probe back toward `point` (FindCellOfLine); a point on a face or an edge of cells has
//   one cell. The line through `point` along the axis is held inside the cell behind, so that the face piece of that
//   cell which it crosses is found whatever the rounding of a point on the boundary of cells.
//   Step 1: with a cell across (q is in the grid): when that face piece lies strictly between `point` and q (a cell
//   centre: half a width ahead; a corner: no face piece lies strictly between, the edge between two corners holds
//   none), q is a wall exactly when ComputeIsWallAcrossFace says so for that face piece and the cell across: the face
//   piece is closed by a solid (a sheet on a grid plane, whose distance is 0 at its corners, between two fluid
//   points), or the centre of the cell across lies in a solid (a wall off the grid planes whose zero is in the near
//   half of the cell). Otherwise (a corner) the code asks nothing of a face piece: the segment is a cell edge shared
//   by up to four cells, and a face piece that holds it is closed only when its four corners, q among them, have the
//   solid distance 0 or less, so the solid distance at q (trilinear in the cell across, ComputeSolidDistanceAt, the
//   fractions snapped to 0, 1/2 and 1 against rounding) at or below 0 already covers it, and no diagonal cell is read.
//   Step 2: with no cell across, q is beyond the grid edge or the frontier of a sparse grid: a wall exactly when the
//   face piece of the cell behind that the line crosses is closed by a solid (ComputeIsClosedFacePiece); an open edge
//   (the sky) is air. A point with no cell behind and no cell across is not a wall.
// Units: m. Reads only call.tables and call.corner_distance_to_solid, so it is a function of the point alone.
// Returns: kInternalFault for a corner with no place, kNotFinite for a solid distance that is not finite.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: an axis and a step in m, an int and a double; the names say which is which.
FLUIDITY_CPU_AND_GPU inline WallNeighbourResult
ComputeIsWallNeighbour(const DistanceToSurfaceCall& call, Vec3 point, int axis, double signed_step) noexcept {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  if (call.corner_distance_to_solid == nullptr) {
    return {};
  }
  const grid::GridFrame& frame = call.tables.frame;
  const double smallest_width = grid::ComputeCellWidth(frame, static_cast<grid::SizeLevel>(frame.size_level_count - 1));
  const double probe = 0.25 * smallest_width;
  const double direction = signed_step > 0.0 ? 1.0 : -1.0;
  const double point_coordinate = ReadAxisOfVec3(point, axis);
  const Vec3 neighbour = ComputeVec3WithAxisReplaced(point, axis, point_coordinate + signed_step);
  const grid::CellPlaceIndex cell_behind = FindCellOfLine(
      call.tables,
      ComputeVec3WithAxisReplaced(point, axis, point_coordinate - (direction * probe)),
      axis,
      0.5 * probe
  );
  const grid::CellPlaceIndex cell_across = FindCellOfLine(
      call.tables,
      ComputeVec3WithAxisReplaced(neighbour, axis, ReadAxisOfVec3(neighbour, axis) - (direction * probe)),
      axis,
      0.5 * probe
  );
  auto face = grid::FacePlaceIndex{grid::kNoIndex};
  if (cell_behind.value != grid::kNoIndex) {
    const Vec3 behind_centre = grid::ComputeCellCenter(call.tables, cell_behind);
    const double behind_width =
        grid::ComputeCellWidth(frame, grid::ToSizeLevel(call.tables, grid::ToCellBlockIndex(cell_behind)));
    Vec3 line_point = point;
    for (int lateral_axis = 0; lateral_axis < 3; ++lateral_axis) {
      if (lateral_axis != axis) {
        line_point = ComputeVec3WithAxisReplaced(
            line_point,
            lateral_axis,
            ComputeCoordinateInsideCell(
                ReadAxisOfVec3(point, lateral_axis),
                ReadAxisOfVec3(behind_centre, lateral_axis),
                behind_width,
                0.5 * probe
            )
        );
      }
    }
    face = FindFacePieceAtLine(call, cell_behind, axis, direction, line_point);
  }
  // Step 1.
  if (cell_across.value != grid::kNoIndex) {
    if (face.value != grid::kNoIndex) {
      const double face_offset =
          direction * (ReadAxisOfVec3(grid::ComputeFacePosition(call.tables, face), axis) - point_coordinate);
      const bool is_face_strictly_between = face_offset > probe && face_offset < (direction * signed_step) - probe;
      if (is_face_strictly_between) {
        const WallAcrossFaceResult across =
            ComputeIsWallAcrossFace(call.tables, face, cell_across, call.corner_distance_to_solid);
        return {.is_wall = across.is_wall, .error = across.error};
      }
    }
    const Vec3 fraction = ComputeFractionInCell(call.tables, cell_across, neighbour);
    const SolidDistanceResult at_neighbour = ComputeSolidDistanceInCell(
        call,
        cell_across,
        {.x = ToSnappedFraction(fraction.x), .y = ToSnappedFraction(fraction.y), .z = ToSnappedFraction(fraction.z)}
    );
    if (at_neighbour.error != PressureError::kNone) {
      return {.error = at_neighbour.error};
    }
    return {.is_wall = at_neighbour.distance <= 0.0};
  }
  // Step 2.
  if (face.value == grid::kNoIndex) {
    return {};
  }
  const ClosedFacePieceResult edge = ComputeIsClosedFacePiece(call.tables, face, call.corner_distance_to_solid);
  return {.is_wall = edge.is_closed, .error = edge.error};
}

// Says whether `point` (m, world) lies strictly inside a solid, its solid distance (trilinear in the cell that holds
// it, the fractions snapped to 0, 1/2 and 1) below 0, and whether that could be found. A point on the surface of a
// solid (a sheet, or a wall on a grid plane, whose distance is 0) is not inside. A point with no cell is not inside.
// Without a solid (call.corner_distance_to_solid null) nothing is inside. For this header's own functions.
struct PointInSolidResult {
  bool is_inside = false;
  PressureError error = PressureError::kNone;  // kNone, kInternalFault, kNotFinite; is_inside is then false.
};

FLUIDITY_CPU_AND_GPU inline PointInSolidResult
ComputeIsPointInSolid(const DistanceToSurfaceCall& call, Vec3 point) noexcept {
  if (call.corner_distance_to_solid == nullptr) {
    return {};
  }
  const grid::GridFrame& frame = call.tables.frame;
  const double smallest_width = grid::ComputeCellWidth(frame, static_cast<grid::SizeLevel>(frame.size_level_count - 1));
  const grid::CellPlaceIndex cell = FindCellOfLine(call.tables, point, -1, 0.125 * smallest_width);
  if (cell.value == grid::kNoIndex) {
    return {};
  }
  const Vec3 fraction = ComputeFractionInCell(call.tables, cell, point);
  const SolidDistanceResult at_point = ComputeSolidDistanceInCell(
      call,
      cell,
      {.x = ToSnappedFraction(fraction.x), .y = ToSnappedFraction(fraction.y), .z = ToSnappedFraction(fraction.z)}
  );
  if (at_point.error != PressureError::kNone) {
    return {.error = at_point.error};
  }
  return {.is_inside = at_point.distance < 0.0};
}

// Says whether a neighbour that reads air is skipped by the walk of ComputeClosedDistanceAtPoint: it is a wall
// (ComputeIsWallNeighbour) and `point` itself is not strictly inside a solid (ComputeIsPointInSolid). A point inside a
// solid is no hole of the liquid: the walls around it are solid too, and it would read liquid. For this header's own
// functions. Not inlined on the GPU (FLUIDITY_NO_INLINE): the passes call ComputeClosedDistanceAtPoint at many sites,
// and a copy of this test at each of its six neighbours made the CUDA compile of the shared steps run out of memory.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: an axis and a step in m, an int and a double; the names say which is which.
FLUIDITY_CPU_AND_GPU FLUIDITY_NO_INLINE inline WallNeighbourResult
ComputeIsNeighbourSkipped(const DistanceToSurfaceCall& call, Vec3 point, int axis, double signed_step) noexcept {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  const WallNeighbourResult wall = ComputeIsWallNeighbour(call, point, axis, signed_step);
  if (wall.error != PressureError::kNone || !wall.is_wall) {
    return wall;
  }
  const PointInSolidResult in_solid = ComputeIsPointInSolid(call, point);
  return {.is_wall = !in_solid.is_inside, .error = in_solid.error};
}

// Closes a hole of the particle field: computes the distance at `point` (m, world), and when the point reads air only
// just (0 <= d < the particle radius of the size level whose width is `axis_step`) but liquid surrounds it on all six
// axes, returns the distance of the nearest of the six liquid neighbours instead. A neighbour that is a wall (a solid,
// or a closed grid edge) is not air and is not asked: the walk goes on past it.
//
// Why: the field is a union of balls of radius r = particle_radius_in_cell_widths x width. A point that lies in the
//   liquid is covered while each of its eight nearest particles stays within 0.039 w of its place in the lattice of
//   eight per cell (r / sqrt(3) - w / 4 = 0.039 w at the default r = 0.5 w). Past that, all eight can lie beyond r
//   (6.0e-4 per point at a jitter of 0.2 w) and the point reads air, a hole in the liquid that is barely out (0.05 w).
//   The rule needs no array and no particle count: it reads only the point, the particles and the solid distances.
//   Beside a wall: a neighbour inside a solid or beyond a closed grid edge holds no particle, because no particle can
//   be there, so the field reads air there although nothing is air. Taken for air it would stop the walk and leave the
//   hole beside every wall and the floor open, in the layer where the pressure is largest (about 2 holes in a box of
//   32 x 32 x 16 cells at a jitter of 0.2 w). ComputeIsWallNeighbour says which neighbours are walls: the same notion
//   as the surface cells (ComputeIsWallAcrossFace). An open grid edge (the sky, the frontier of a sparse grid) is air.
//   What it cannot close: a hole at the surface, a dent in the top layer, which has an air neighbour above it.
// Method: Step 1: the plain distance by ComputeDistanceAtPoint. Step 2: a distance below 0 or at or above r is kept.
//   Step 3: the six points one width away along +x, -x, +y, -y, +z, -z are computed with ComputeDistanceAtPoint and
//   the same cap, never read from an array, so the value is a function of the point alone, the same bits in any
//   thread order and on both processors (the wall test reads only call.tables and call.corner_distance_to_solid). The
//   first neighbour at or above 0 that is not a wall ends the walk and the plain distance is kept; a wall neighbour is
//   skipped, it neither ends the walk nor enters the largest, unless the point itself lies strictly inside a solid
//   (ComputeIsPointInSolid): that point is no hole of the liquid, it holds no particle because it is solid, and the
//   plain distance is kept. The wall test runs only for a neighbour at or above 0, so
//   with no solid every value is the one of the rule without walls, to the bit. Step 4: the result is the largest of
//   the neighbours below 0 that were not skipped (the one nearest 0, still negative). A point whose six neighbours
//   are all walls keeps its plain distance (it cannot happen in a valid grid). A convex ball cannot have both
//   neighbours of an axis inside while the point is outside, a real surface point has an air neighbour on some axis,
//   and so only a void narrower than 2 w on every axis is closed: a one-cell bubble is closed on purpose (it is below
//   what the cell classification resolves), a layer or tube of air 1 w thick is not, also against a wall.
// Units: m.
// Example: a point of d = 0.02 w whose six neighbours read -0.4, -0.3, -0.5, -0.45, -0.2 and -0.35 w gives -0.2 w; if
//   one of the six read 0.1 w, 0.02 w; if that one lies in a solid wall, -0.2 w again (the wall is skipped).
// Requires: as ComputeDistanceAtPoint; axis_step > 0 is the width of the size level whose cap is `cap`, in m.
// Returns: the errors of ComputeDistanceAtPoint, for the point or for a neighbour, and those of ComputeIsWallNeighbour.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: a cap and a width, both in m; the names say which is which.
FLUIDITY_CPU_AND_GPU inline DistanceResult
ComputeClosedDistanceAtPoint(const DistanceToSurfaceCall& call, Vec3 point, double cap, double axis_step) noexcept {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  // Step 1: the plain distance.
  const DistanceResult plain = ComputeDistanceAtPoint(call, point, cap);
  if (plain.error != PressureError::kNone) {
    return plain;
  }
  // Step 2: only a point just outside a ball can be a hole.
  const double particle_radius = call.particle_radius_in_cell_widths * axis_step;
  const bool is_liquid = plain.distance < 0;
  const bool is_far_from_particles = plain.distance >= particle_radius;
  if (is_liquid || is_far_from_particles) {
    return plain;
  }
  // Step 3: the six axial neighbours, in the order +x, -x, +y, -y, +z, -z.
  bool has_liquid_neighbour = false;
  double largest_neighbour_distance = 0;
  for (int neighbour = 0; neighbour < 6; ++neighbour) {
    const double signed_step = (neighbour % 2 == 0) ? axis_step : -axis_step;
    const int axis = neighbour / 2;
    const Vec3 neighbour_point = {
        .x = point.x + (axis == 0 ? signed_step : 0.0),
        .y = point.y + (axis == 1 ? signed_step : 0.0),
        .z = point.z + (axis == 2 ? signed_step : 0.0),
    };
    const DistanceResult neighbour_result = ComputeDistanceAtPoint(call, neighbour_point, cap);
    if (neighbour_result.error != PressureError::kNone) {
      return neighbour_result;
    }
    if (neighbour_result.distance >= 0) {
      const WallNeighbourResult skipped = ComputeIsNeighbourSkipped(call, point, axis, signed_step);
      if (skipped.error != PressureError::kNone) {
        return {.error = skipped.error};
      }
      if (!skipped.is_wall) {
        return plain;
      }
      continue;
    }
    largest_neighbour_distance = has_liquid_neighbour ? math::Max(largest_neighbour_distance, neighbour_result.distance)
                                                      : neighbour_result.distance;
    has_liquid_neighbour = true;
  }
  // Step 4: liquid on every axis that is not a wall.
  if (!has_liquid_neighbour) {
    return plain;
  }
  return {.distance = largest_neighbour_distance};
}

// Finds the block that stores the corner of corner place `corner_place`: the block of the smallest cells (the largest
// size level value) among the blocks of the grid whose lattice holds the same point, and among several of that size
// level the last in the fixed order (grid/cell_corners.h, "Where a corner is stored"). Every lattice place of one point
// gives the same block, so the distance computed around it is the same at every place of the point.
//
// Method: the place's lattice point is the integer coordinate of the place in cells of its block's size level l; at
//   each size level m from the frame's smallest down to l the point has the coordinate 2^(m - l) times that, and
//   grid::FindCornerPlaceInSizeLevel looks for the blocks of size level m whose lattice holds it. The first size level
//   with one gives the answer; the place's own block holds the point at size level l, so the search always ends there.
// Requires: corner_place is a place of a block of the grid.
FLUIDITY_CPU_AND_GPU inline std::uint32_t
FindStoringBlock(const grid::GridTables& tables, std::uint64_t corner_place) noexcept {
  const auto own_block =
      static_cast<std::uint32_t>(corner_place / static_cast<std::uint64_t>(grid::kCornerPlacesPerBlock));
  const auto place_in_block = static_cast<int>(corner_place % static_cast<std::uint64_t>(grid::kCornerPlacesPerBlock));
  const grid::CellCoord lattice_coord = grid::ComputeLocalPlaceCoord(
      tables,
      own_block,
      {.x = place_in_block % 5, .y = (place_in_block / 5) % 5, .z = place_in_block / 25}
  );
  const int own_size_level = static_cast<int>(grid::ToSizeLevel(tables, grid::CellBlockIndex{own_block}));
  const int smallest_size_level = tables.frame.size_level_count - 1;
  for (int size_level = smallest_size_level; size_level > own_size_level; --size_level) {
    const auto scale =
        static_cast<std::int64_t>(std::uint64_t{1} << static_cast<unsigned>(size_level - own_size_level));
    const grid::LatticePoint scaled_point = {
        .size_level = static_cast<grid::SizeLevel>(size_level),
        .x = lattice_coord.x * scale,
        .y = lattice_coord.y * scale,
        .z = lattice_coord.z * scale,
    };
    const grid::CornerPlaceIndex stored = grid::FindCornerPlaceInSizeLevel(tables, scaled_point);
    if (stored.value != grid::kNoIndex) {
      return grid::ToCellBlockIndex(stored).value;
    }
  }
  return own_block;
}

// Pass 1 for one corner place: computes the distance to the surface at the place's position, for any lattice place of
// any block of the grid, 125 per block, used or not. The value is a function of the point alone: it is computed from
// the block that stores the point (FindStoringBlock), with that block's distance cap and neighbourhood, so every place
// of one point holds the same bits. The caller writes call.corner_distance[corner_place] on success. Returns
// kInternalFault for a place of a block the grid does not have, kNotFinite for a position or a distance that is not
// finite, and the other errors of ComputeDistanceAtPoint.
FLUIDITY_CPU_AND_GPU inline DistanceResult
ComputeCornerDistanceAt(const DistanceToSurfaceCall& call, std::uint64_t corner_place) noexcept {
  const std::uint64_t block = corner_place / static_cast<std::uint64_t>(grid::kCornerPlacesPerBlock);
  if (block >= call.tables.block_count) {
    return {.error = PressureError::kInternalFault};
  }
  const Vec3 position = grid::ComputeCornerPosition(call.tables, {.value = static_cast<std::uint32_t>(corner_place)});
  if (!math::IsFinite(position)) {
    return {.error = PressureError::kNotFinite};
  }
  const std::uint32_t storing_block = FindStoringBlock(call.tables, corner_place);
  const double storing_width =
      grid::ComputeCellWidth(call.tables.frame, grid::ToSizeLevel(call.tables, grid::CellBlockIndex{storing_block}));
  return ComputeClosedDistanceAtPoint(call, position, ComputeDistanceCap(call.tables, storing_block), storing_width);
}

// Pass 2 for one cell place: computes the distance to the surface at the centre of the place, for any of the 64 places
// of a block, active or not. The caller writes call.centre_distance[cell_place] on success. Returns as
// ComputeCornerDistanceAt, for a cell place.
FLUIDITY_CPU_AND_GPU inline DistanceResult
ComputeCentreDistanceAt(const DistanceToSurfaceCall& call, std::uint64_t cell_place) noexcept {
  const std::uint64_t block = cell_place / static_cast<std::uint64_t>(grid::kCellPlacesPerBlock);
  if (block >= call.tables.block_count) {
    return {.error = PressureError::kInternalFault};
  }
  const Vec3 position = grid::ComputeCellCenter(call.tables, {.value = static_cast<std::uint32_t>(cell_place)});
  if (!math::IsFinite(position)) {
    return {.error = PressureError::kNotFinite};
  }
  const auto cell_block = static_cast<std::uint32_t>(block);
  const double cell_width =
      grid::ComputeCellWidth(call.tables.frame, grid::ToSizeLevel(call.tables, grid::CellBlockIndex{cell_block}));
  return ComputeClosedDistanceAtPoint(call, position, ComputeDistanceCap(call.tables, cell_block), cell_width);
}

// The moments of one cell place, and whether they could be found.
struct CellMomentsResult {
  CellLiquidMoments moments{};  // Meaningful when error is kNone.
  // kNone; kNotFinite (a position, or a sum, that is not finite); kInternalFault (a place of a block the grid does not
  // have); kBadInput (a read particle whose size level is not below grid::kMaxSizeLevels, which the check before the
  // passes makes unreachable in a call).
  PressureError error = PressureError::kNone;
};

// The moments pass for one cell place: the liquid of the read particles whose position lies in the cell, for any of the
// 64 places of a block, active or not (an inactive place holds no particle). The particles of a place are its run in
// the grouping (particles::ParticleFields::cell_begin), the cell that FindCellAt gives at the particle's exact
// position. liquid_volume is the sum of V_p = (w_p / 2)^3, w_p the width of the particle's own size level (the rest
// volume of a particle of a cell of that width, eight to a cell), and liquid_moment the sum of V_p (position - cell
// centre), both over the run in particle order, the read materials in index order: the same bits on both processors and
// in any thread order, since each sum belongs to one item. The moments are taken from the centre so that they stay
// small: a cell of width w holds a moment below w / 2 times its volume. Example: the eight particles of a lattice cell,
// at +-w / 4 on each axis, have the volume 8 (w / 2)^3 = w^3 and the moment 0. Returns kNotFinite for a particle of the
// place whose position is not finite or a sum that is not. Requires: the fields of every read material hold the
// grouping (cell_begin), as ComputeDistanceAtPoint requires.
FLUIDITY_CPU_AND_GPU inline CellMomentsResult
ComputeCellMomentsAt(const DistanceToSurfaceCall& call, std::uint64_t cell_place) noexcept {
  CellMomentsResult result;
  const std::uint64_t block_of_place = cell_place / static_cast<std::uint64_t>(grid::kCellPlacesPerBlock);
  if (block_of_place >= call.tables.block_count) {
    result.error = PressureError::kInternalFault;
    return result;
  }
  const auto block = static_cast<std::uint32_t>(block_of_place);
  const auto place_in_block = static_cast<int>(cell_place % static_cast<std::uint64_t>(grid::kCellPlacesPerBlock));
  const Vec3 cell_centre = grid::ComputeCellCenter(call.tables, {.value = static_cast<std::uint32_t>(cell_place)});
  double liquid_volume = 0;
  Vec3 liquid_moment = {.x = 0, .y = 0, .z = 0};
  for (std::uint32_t material = 0; material < call.material_count; ++material) {
    if (call.is_read[material] == 0) {
      continue;
    }
    const particles::ParticleFields& fields = call.fields[material];
    const std::uint64_t first_particle = fields.group_begin[block] + fields.cell_begin[cell_place];
    const bool is_last_place = place_in_block == grid::kCellPlacesPerBlock - 1;
    const std::uint64_t end_particle =
        is_last_place ? fields.group_begin[block + 1] : fields.group_begin[block] + fields.cell_begin[cell_place + 1];
    for (std::uint64_t particle = first_particle; particle < end_particle; ++particle) {
      const auto particle_size_level = static_cast<int>(static_cast<std::uint8_t>(fields.size_level[particle]));
      if (particle_size_level >= grid::kMaxSizeLevels) {
        result.error = PressureError::kBadInput;
        return result;
      }
      const Vec3 position = fields.position[particle];
      if (!math::IsFinite(position)) {
        result.error = PressureError::kNotFinite;
        return result;
      }
      const double half_particle_width =
          0.5 * grid::ComputeCellWidth(call.tables.frame, particles::ToSizeLevel(fields.size_level[particle]));
      const double particle_volume = half_particle_width * half_particle_width * half_particle_width;
      liquid_volume += particle_volume;
      liquid_moment.x += particle_volume * (position.x - cell_centre.x);
      liquid_moment.y += particle_volume * (position.y - cell_centre.y);
      liquid_moment.z += particle_volume * (position.z - cell_centre.z);
    }
  }
  if (!math::IsFinite(liquid_volume) || !math::IsFinite(liquid_moment)) {
    result.error = PressureError::kNotFinite;
    return result;
  }
  result.moments = {.liquid_volume = liquid_volume, .liquid_moment = liquid_moment};
  return result;
}

// The sums of the smoothing at one point, over the liquid of the cells in reach.
struct SmoothingSums {
  double weight_sum = 0;  // m3, sum of liquid volume times weight.
  Vec3 weighted_position_sum = {.x = 0, .y = 0, .z = 0};  // m3 m, sum of liquid volume times weight times centroid.
};

// Adds the active cell places of block `block` to `*sums`, in ascending place: a place with liquid whose liquid
// centroid (the cell centre plus liquid_moment / liquid_volume) lies in `box` adds, for each mirror image of the
// centroid across the planes of `box` (ApplyAxisMirrorImages, x outermost, z innermost) that lies within
// `smoothing_radius` of `point`, its liquid volume times ComputeSmoothingWeight of the squared offset of the image
// from the point, and that times the image. A centroid outside the box is left out: its liquid is beyond a wall. With
// no plane in the box the one image is the centroid, which is the sum of the smoothing before the mirror, bit for bit.
// For this header's own functions. Requires: call.cell_liquid_moments holds the places of every block of the grid;
// `point` lies in the box (ComputeFoldedPoint), so that no image is nearer to it than its cell (the lemma of the
// paper).
FLUIDITY_CPU_AND_GPU inline void ApplyBlockMoments(
    const DistanceToSurfaceCall& call,
    std::uint32_t block,
    Vec3 point,
    double smoothing_radius,
    const MirrorBox& box,
    SmoothingSums* sums
) noexcept {
  const double squared_radius = smoothing_radius * smoothing_radius;
  const std::uint64_t first_place = std::uint64_t{block} * static_cast<std::uint64_t>(grid::kCellPlacesPerBlock);
  for (std::uint64_t place = first_place; place < first_place + static_cast<std::uint64_t>(grid::kCellPlacesPerBlock);
       ++place) {
    const grid::CellPlaceIndex cell = {.value = static_cast<std::uint32_t>(place)};
    if (!grid::ComputeIsActiveCellPlace(call.tables, cell)) {
      continue;
    }
    const CellLiquidMoments moments = call.cell_liquid_moments[place];
    if (!(moments.liquid_volume > 0.0)) {
      continue;
    }
    const Vec3 cell_centre = grid::ComputeCellCenter(call.tables, cell);
    const Vec3 liquid_centroid = {
        .x = cell_centre.x + (moments.liquid_moment.x / moments.liquid_volume),
        .y = cell_centre.y + (moments.liquid_moment.y / moments.liquid_volume),
        .z = cell_centre.z + (moments.liquid_moment.z / moments.liquid_volume),
    };
    if (!ComputeIsInsideMirrorBox(liquid_centroid, box)) {
      continue;
    }
    const auto apply_image = [&](Vec3 image_centroid) {
      const double squared_offset = math::Dot(point - image_centroid, point - image_centroid);
      const double weighted_volume = moments.liquid_volume * ComputeSmoothingWeight(squared_offset, squared_radius);
      if (!(weighted_volume > 0.0)) {
        return;
      }
      sums->weight_sum += weighted_volume;
      sums->weighted_position_sum.x += weighted_volume * image_centroid.x;
      sums->weighted_position_sum.y += weighted_volume * image_centroid.y;
      sums->weighted_position_sum.z += weighted_volume * image_centroid.z;
    };
    ApplyAxisMirrorImages(liquid_centroid.x, box.x, smoothing_radius, [&](double image_x) {
      ApplyAxisMirrorImages(liquid_centroid.y, box.y, smoothing_radius, [&](double image_y) {
        ApplyAxisMirrorImages(liquid_centroid.z, box.z, smoothing_radius, [&](double image_z) {
          apply_image({.x = image_x, .y = image_y, .z = image_z});
        });
      });
    });
  }
}

// Adds the cells of the tree of blocks under `root_block` to `*sums`: a block whose box is at least `smoothing_radius`
// from `point` is left out with all its smaller blocks, since no centroid in it lies within the radius. Returns kNone,
// or kInternalFault when the walk would hold more than kMaxPendingBlocks blocks, which no grid does. For this header's
// own functions. `point` lies in `box` (ApplyBlockMoments): a block whose box is at least `smoothing_radius` from it
// holds no cell whose image is within the radius, since no image is nearer to a point of the box than its cell.
FLUIDITY_CPU_AND_GPU inline PressureError ApplyBlockTreeMoments(
    const DistanceToSurfaceCall& call,
    std::uint32_t root_block,
    Vec3 point,
    double smoothing_radius,
    const MirrorBox& box,
    SmoothingSums* sums
) noexcept {
  // NOLINTNEXTLINE(modernize-avoid-c-arrays): a plain array, since GPU code cannot call std::array's member functions.
  std::uint32_t pending[kMaxPendingBlocks];
  int pending_count = 0;
  pending[pending_count++] = root_block;
  while (pending_count > 0) {
    const std::uint32_t block = pending[--pending_count];
    if (ComputeDistanceToBlockBox(call.tables, block, point) >= smoothing_radius) {
      continue;
    }
    ApplyBlockMoments(call, block, point, smoothing_radius, box, sums);
    for (std::uint32_t eighth = 0; eighth < 8; ++eighth) {
      const std::uint32_t smaller_block = call.tables.smaller_blocks[(std::uint64_t{block} * 8) + eighth];
      if (smaller_block == grid::kNoIndex) {
        continue;
      }
      if (pending_count >= kMaxPendingBlocks) {
        return PressureError::kInternalFault;
      }
      pending[pending_count++] = smaller_block;
    }
  }
  return PressureError::kNone;
}

// Computes the smoothed particle distance at `point` (m, world) with the smoothing radius `smoothing_radius` (m): the
// distance to the liquid surface read from the liquid of the cells within that radius of the point, and of its mirror
// images across the closed walls of `box` (ComputeSmoothedDistanceFromSums), in [-smoothing_radius, smoothing_radius],
// negative in liquid, the radius when no liquid is in reach.
//
// Method: Step 1: the point is folded into the box (ComputeFoldedPoint), so a point past a wall reads the value of its
//   mirror point. Step 2: the blocks of size level 0 that the ball of the radius touches are walked in block coordinate
//   order, z then y then x (ApplyToRootBlocksInReach), each with its smaller blocks (ApplyBlockTreeMoments), the sums
//   added in that order, so the sums are the same bits on both processors and in any thread order. A block of a coarser
//   size level than the point's cell gives a cruder quadrature (its cells hold more liquid at one centroid each). Step
//   3: the inversion of the flat profile at the folded point. A box with no plane is the smoothing before the mirror,
//   bit for bit.
// Units: m. Example: a half-space of whole cells of liquid whose top face is at z = 0 and a point at z = 0 read 0.04
//   widths (the cells' centroids are not a continuous liquid): the value the flat-surface error of design 55a gives.
//   With a wall at x = 0 beside that half-space, a point at x = 0.5 w reads the same value.
// Returns kNotFinite for a sum or a distance that is not finite, kInternalFault for a walk that holds too many blocks.
// Requires: call.cell_liquid_moments holds the moments of every cell place of the grid (the moments pass has run);
//   smoothing_radius > 0 and finite; point finite.
FLUIDITY_CPU_AND_GPU inline DistanceResult ComputeSmoothedDistanceAt(
    const DistanceToSurfaceCall& call,
    Vec3 point,
    double smoothing_radius,
    const MirrorBox& box
) noexcept {
  // Step 1.
  const Vec3 folded_point = ComputeFoldedPoint(point, box);
  // Step 2.
  SmoothingSums sums;
  const PressureError error =
      ApplyToRootBlocksInReach(call, folded_point, smoothing_radius, [&](std::uint32_t root_block) {
        return ApplyBlockTreeMoments(call, root_block, folded_point, smoothing_radius, box, &sums);
      });
  if (error != PressureError::kNone) {
    return {.error = error};
  }
  // Step 3.
  const double distance =
      ComputeSmoothedDistanceFromSums(folded_point, sums.weight_sum, sums.weighted_position_sum, smoothing_radius);
  if (!math::IsFinite(distance)) {
    return {.error = PressureError::kNotFinite};
  }
  return {.distance = distance};
}

// How far along an axis, from a record's cell centre, the search for a wall reaches, in widths of the record's cell:
// the faces at 0.5, 1.5, 2.5, 3.5 and 4.5 widths of a uniform grid, and across a size step as many faces as lie within
// that distance. A point of a record lies at most 1 width from the centre along an axis, so a wall past 4.5 widths has
// no image within the radius of 4 widths of any of the 19 points.
inline constexpr double kMirrorSearchReachInWidths = 4.5;

// One wall found along a line, and whether the search could be made.
struct MirrorPlaneResult {
  bool has_plane = false;
  double plane = 0;  // m, world coordinate on the axis. Meaningful when has_plane.
  PressureError error = PressureError::kNone;
};

// The wall at world coordinate `plane` (m) when it lies within `reach` (m, with `tolerance` m for rounding) of the
// record's centre at `centre_coordinate` toward side `side` (+1 or -1), else no wall. For this header's own functions.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: four doubles; the names say which is which.
FLUIDITY_CPU_AND_GPU constexpr MirrorPlaneResult
ToPlaneWithinReach(double plane, double centre_coordinate, double side, double reach, double tolerance) noexcept {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  if (side * (plane - centre_coordinate) > reach + tolerance) {
    return {};
  }
  return {.has_plane = true, .plane = plane};
}

// Searches from the centre of the cell at `cell` along axis `axis` toward side `side` (+1 or -1) for the first wall,
// through the faces of the cells crossed in turn until the face is kMirrorSearchReachInWidths widths of the record's
// cell from the centre, and returns it as a world coordinate.
//
// Method: `centre` is the cell's centre and `centre_solid_distance` the solid distance there. Each face is probed on
//   the line: the solid distance at the face (ComputeFractionInCell on the cell the line is in, the fraction on the
//   axis exactly 0 or 1) and the cell across it (FindCellAt a quarter of the smallest cell width beyond the face).
//   Step 1: a solid distance at the face at or below 0 is a wall. It is the face when the distance is exactly 0 (a
//   solid on a grid plane), else the linear zero between the last two probes (the centre, then the faces), exact for a
//   plane, also at a grid edge whose solid begins inside the last cell. The search stops. Step 2: no cell across the
//   face is the grid edge: the wall is the face when the face piece the line crosses is closed by a solid
//   (ComputeIsEdgeFaceClosedAtLine), else there is no wall, an open edge: the sky or the frontier of a sparse grid. The
//   search stops. Step 3: the face is at least kMirrorSearchReachInWidths widths of the record's cell from the centre
//   (less a quarter of the smallest width, for rounding): no wall within reach, the search stops. Else go on in the
//   cell across. A wall found farther than the reach (the last face crossed lay before the reach, the wall at the next
//   one) is dropped, so a wall counts when it is within 4.5 widths of the record's cell, to a quarter of the smallest
//   width for rounding. The faces of a uniform grid are half a width apart from the centre, so the count of faces is 5
//   there; across a size step the count is whatever the widths give, at most reach / smallest width + 2.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: a solid distance and a side, both doubles, and an axis; the names say which is which.
FLUIDITY_CPU_AND_GPU inline MirrorPlaneResult FindMirrorPlaneAlongAxis(
    const DistanceToSurfaceCall& call,
    grid::CellPlaceIndex cell,
    Vec3 centre,
    double centre_solid_distance,
    int axis,
    double side
) noexcept {
  const grid::GridFrame& frame = call.tables.frame;
  const double smallest_width = grid::ComputeCellWidth(frame, static_cast<grid::SizeLevel>(frame.size_level_count - 1));
  const double probe_step = 0.25 * smallest_width;
  const double record_width =
      grid::ComputeCellWidth(frame, grid::ToSizeLevel(call.tables, grid::ToCellBlockIndex(cell)));
  const double reach = kMirrorSearchReachInWidths * record_width;  // m
  // Each face is at least one smallest width farther than the one before, so this many faces always pass the reach.
  const int face_count_limit = static_cast<int>(reach / smallest_width) + 2;
  const double centre_coordinate = ReadAxisOfVec3(centre, axis);
  grid::CellPlaceIndex line_cell = cell;
  double previous_offset = 0.0;
  double previous_solid_distance = centre_solid_distance;
  for (int face_number = 0; face_number < face_count_limit; ++face_number) {
    const Vec3 line_cell_centre = grid::ComputeCellCenter(call.tables, line_cell);
    const double line_cell_width =
        grid::ComputeCellWidth(frame, grid::ToSizeLevel(call.tables, grid::ToCellBlockIndex(line_cell)));
    const double face_coordinate = ReadAxisOfVec3(line_cell_centre, axis) + (side * 0.5 * line_cell_width);
    const double face_offset = side * (face_coordinate - centre_coordinate);
    const grid::CellPlaceIndex across_cell =
        grid::FindCellAt(call.tables, ComputeVec3WithAxisReplaced(centre, axis, face_coordinate + (side * probe_step)));
    // The solid distance at the face, on the line.
    const Vec3 fraction_on_face = ComputeVec3WithAxisReplaced(
        ComputeFractionInCell(call.tables, line_cell, centre),
        axis,
        side > 0.0 ? 1.0 : 0.0
    );
    const SolidDistanceResult face_solid = ComputeSolidDistanceInCell(call, line_cell, fraction_on_face);
    if (face_solid.error != PressureError::kNone) {
      return {.error = face_solid.error};
    }
    // Step 1.
    if (face_solid.distance <= 0.0) {
      if (face_solid.distance == 0.0) {
        return ToPlaneWithinReach(face_coordinate, centre_coordinate, side, reach, probe_step);
      }
      const double zero_fraction = previous_solid_distance / (previous_solid_distance - face_solid.distance);
      const double zero_offset = previous_offset + ((face_offset - previous_offset) * zero_fraction);
      return ToPlaneWithinReach(centre_coordinate + (side * zero_offset), centre_coordinate, side, reach, probe_step);
    }
    // Step 2.
    if (across_cell.value == grid::kNoIndex) {
      const ClosedFacePieceResult edge = ComputeIsEdgeFaceClosedAtLine(call, line_cell, axis, side, centre);
      if (edge.error != PressureError::kNone) {
        return {.error = edge.error};
      }
      if (!edge.is_closed) {
        return {};
      }
      return ToPlaneWithinReach(face_coordinate, centre_coordinate, side, reach, probe_step);
    }
    // Step 3.
    if (face_offset >= reach - probe_step) {
      return {};
    }
    previous_offset = face_offset;
    previous_solid_distance = face_solid.distance;
    line_cell = across_cell;
  }
  return {};
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// The walls along one axis, and whether the search could be made.
struct AxisMirrorPlanesResult {
  AxisMirrorPlanes planes;
  PressureError error = PressureError::kNone;
};

// Searches both sides of axis `axis` (FindMirrorPlaneAlongAxis, low then high). For this header's own functions.
FLUIDITY_CPU_AND_GPU inline AxisMirrorPlanesResult FindMirrorPlanesOnAxis(
    const DistanceToSurfaceCall& call,
    grid::CellPlaceIndex cell,
    Vec3 centre,
    double centre_solid_distance,
    int axis
) noexcept {
  AxisMirrorPlanesResult result;
  const MirrorPlaneResult low = FindMirrorPlaneAlongAxis(call, cell, centre, centre_solid_distance, axis, -1.0);
  if (low.error != PressureError::kNone) {
    result.error = low.error;
    return result;
  }
  const MirrorPlaneResult high = FindMirrorPlaneAlongAxis(call, cell, centre, centre_solid_distance, axis, 1.0);
  if (high.error != PressureError::kNone) {
    result.error = high.error;
    return result;
  }
  result.planes = {.has_low = low.has_plane, .has_high = high.has_plane, .low = low.plane, .high = high.plane};
  return result;
}

// The mirror box of a record, and whether it could be found.
struct MirrorBoxResult {
  MirrorBox box;
  // kNone; kNotFinite (a solid distance that is not finite); kInternalFault (a corner with no place).
  PressureError error = PressureError::kNone;
};

// Finds the mirror box of the curvature record of the cell at `cell`: per axis the closed walls within 4.5 widths of
// the cell's centre along the line through it (FindMirrorPlaneAlongAxis), at most two on an axis. All 19 values of the
// record read this one box. A cell whose centre is in a solid (solid distance at or below 0) has no plane, and is read
// as it was before the mirror. An open grid edge is no wall. A null call.corner_distance_to_solid means no solid: no
// plane, as in ComputeIsClosedFacePiece.
// Requires: call.corner_distance_to_solid is null or holds every corner place of the grid; cell is an active cell
// place.
FLUIDITY_CPU_AND_GPU inline MirrorBoxResult
FindMirrorBox(const DistanceToSurfaceCall& call, grid::CellPlaceIndex cell) noexcept {
  MirrorBoxResult result;
  if (call.corner_distance_to_solid == nullptr) {
    return result;  // No solid: no wall, as ComputeIsClosedFacePiece reads it.
  }
  const Vec3 centre = grid::ComputeCellCenter(call.tables, cell);
  const SolidDistanceResult centre_solid = ComputeSolidDistanceInCell(call, cell, {.x = 0.5, .y = 0.5, .z = 0.5});
  if (centre_solid.error != PressureError::kNone) {
    result.error = centre_solid.error;
    return result;
  }
  if (!(centre_solid.distance > 0.0)) {
    return result;
  }
  const AxisMirrorPlanesResult on_x = FindMirrorPlanesOnAxis(call, cell, centre, centre_solid.distance, 0);
  const AxisMirrorPlanesResult on_y = FindMirrorPlanesOnAxis(call, cell, centre, centre_solid.distance, 1);
  const AxisMirrorPlanesResult on_z = FindMirrorPlanesOnAxis(call, cell, centre, centre_solid.distance, 2);
  if (on_x.error != PressureError::kNone) {
    result.error = on_x.error;
    return result;
  }
  if (on_y.error != PressureError::kNone) {
    result.error = on_y.error;
    return result;
  }
  if (on_z.error != PressureError::kNone) {
    result.error = on_z.error;
    return result;
  }
  result.box = {.x = on_x.planes, .y = on_y.planes, .z = on_z.planes};
  return result;
}

// The kind of a cell for the choice of curvature cells: liquid when its centre distance is below 0, else air.
enum class CellKind : std::uint8_t {
  kLiquid,
  kAir,
};

// Reads the centre distance of the active cell place `cell` from call.centre_distance when its block is in the range,
// else computes it at the centre (ComputeCentreDistanceAt). For this header's own functions.
FLUIDITY_CPU_AND_GPU inline DistanceResult
ReadCentreDistanceOfCell(const DistanceToSurfaceCall& call, grid::CellPlaceIndex cell) noexcept {
  const std::uint64_t range_end = std::uint64_t{call.blocks.first_block} + call.blocks.block_count;
  const std::uint32_t block = grid::ToCellBlockIndex(cell).value;
  if (block >= call.blocks.first_block && block < range_end) {
    return {.distance = call.centre_distance[cell.value]};
  }
  return ComputeCentreDistanceAt(call, cell.value);
}

// Says whether any side of the active cell at `cell` touches the other kind of cell across any part of the side. For a
// liquid cell (`cell_kind`), the other kind is air (a cell with centre distance at or above 0) or an open grid edge: a
// grid edge face piece with open area above 0, the sky or the frontier of a sparse grid. For an air cell, the other
// kind is liquid (a cell with centre distance below 0), and the grid edge does not count. A side that is a wall
// (ComputeIsWallAcrossFace) does not count for either: a face piece that a solid closes (open area 0,
// ComputeIsClosedFacePiece), on the grid edge or between two cells, and a face piece whose air-side cell has its
// centre inside a solid: the cell across a liquid cell, or the edge, is not air for it, and an air cell in a solid
// touches no liquid. For this header's own functions.
//
// Method: each face piece of the cell (grid::FindFacePieces) has the cell on one side; the cell on the other side is
//   FindCellLow or FindCellHigh, whichever is not this cell, and none there is the grid edge (a face piece of a grid
//   piece whose other cell was not loaded reads as the edge too). A side beside a size step has up to four face
//   pieces, so every cell across it is seen. The other cell's centre distance is read from call.centre_distance when
//   its block is in the range, else computed at its centre. For a liquid cell, a face piece with the edge or an air
//   cell across it counts unless it is a wall; an air cell's side with a liquid cell across counts unless it is a wall.
//   A null call.corner_distance_to_solid has no wall.
FLUIDITY_CPU_AND_GPU inline CurvatureCellResult
ComputeTouchesOtherKind(const DistanceToSurfaceCall& call, grid::CellPlaceIndex cell, CellKind cell_kind) noexcept {
  const bool is_cell_liquid = cell_kind == CellKind::kLiquid;
  const grid::CellFacePieces face_pieces = grid::FindFacePieces(call.tables, cell);
  for (int piece = 0; piece < face_pieces.count; ++piece) {
    const grid::FacePlaceIndex face = face_pieces.faces[piece];
    const grid::CellPlaceIndex low_cell = grid::FindCellLow(call.tables, face);
    const grid::CellPlaceIndex high_cell = grid::FindCellHigh(call.tables, face);
    const grid::CellPlaceIndex other_cell = low_cell.value == cell.value ? high_cell : low_cell;
    bool is_other_kind = false;
    if (other_cell.value == grid::kNoIndex) {
      is_other_kind = is_cell_liquid;  // The edge is air for a liquid cell and nothing for an air cell.
    } else {
      const DistanceResult other_result = ReadCentreDistanceOfCell(call, other_cell);
      if (other_result.error != PressureError::kNone) {
        return {.error = other_result.error};
      }
      is_other_kind = (other_result.distance < 0) != is_cell_liquid;
    }
    if (!is_other_kind) {
      continue;
    }
    // The side is a wall, not a touch, when a solid closes the face piece or holds the centre of the cell on the air
    // side: the cell across a liquid cell's side (or the edge), or the air cell itself.
    const grid::CellPlaceIndex air_side_cell = is_cell_liquid ? other_cell : cell;
    const WallAcrossFaceResult wall =
        ComputeIsWallAcrossFace(call.tables, face, air_side_cell, call.corner_distance_to_solid);
    if (wall.error != PressureError::kNone) {
      return {.error = wall.error};
    }
    if (!wall.is_wall) {
      return {.is_curvature_cell = true};
    }
  }
  return {};
}

// The cell across face piece `face` of `cell`, or kNoIndex at the grid edge. For this header's own functions.
FLUIDITY_CPU_AND_GPU inline grid::CellPlaceIndex
FindCellAcrossFace(const grid::GridTables& tables, grid::CellPlaceIndex cell, grid::FacePlaceIndex face) noexcept {
  const grid::CellPlaceIndex low_cell = grid::FindCellLow(tables, face);
  const grid::CellPlaceIndex high_cell = grid::FindCellHigh(tables, face);
  return low_cell.value == cell.value ? high_cell : low_cell;
}

// Says whether the centre distance of `other` has the other sign than a cell of kind `cell_kind` (the cell
// `cell` is never `other`). is_curvature_cell is the answer; error as ReadCentreDistanceOfCell. For this header's own
// functions.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: two cell places and a flag; the names say which is which.
FLUIDITY_CPU_AND_GPU inline CurvatureCellResult ComputeHasOtherSign(
    const DistanceToSurfaceCall& call,
    grid::CellPlaceIndex other,
    grid::CellPlaceIndex cell,
    CellKind cell_kind
) noexcept {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  if (other.value == cell.value) {
    return {};
  }
  const DistanceResult other_result = ReadCentreDistanceOfCell(call, other);
  if (other_result.error != PressureError::kNone) {
    return {.error = other_result.error};
  }
  return {.is_curvature_cell = (other_result.distance < 0) != (cell_kind == CellKind::kLiquid)};
}

// Says whether the active cell at `cell` lies within two touching steps of a cell of the other sign of the centre
// distance (liquid below 0, air at or above 0), the rule of CurvatureRule::kNearSurface. For this header's own
// functions.
//
// Method: a step goes across a face piece, so a cell beside a size step has up to four cells across a side and all are
//   seen. Step 1: a cell across one of the cell's face pieces has the other sign. Step 2: no cell across a face piece
//   has, but a cell across a face piece of one of those does. The grid edge has no cell and is no surface here, unlike
//   for kLiquidBesideAir, whose liquid cells at the edge are surface cells: the liquid of a material that fills the
//   grid to its edge has no surface there to read a curvature from. The centre distance of a cell outside the range is
//   computed at its centre.
// Why two steps: the curvature points of a cell lie one width out, and the smoothed distance reads liquid up to four
//   widths out, so a cell at the surface needs its neighbours' records too; the all-liquids field has them through
//   kLiquidBesideAir, and two steps give the one-material fields the 2-wide set the |centre| < 2 w rule meant, without
//   a record for every cell deep inside a material (which would cost 19 smoothed distances each).
FLUIDITY_CPU_AND_GPU inline CurvatureCellResult
ComputeIsNearSurface(const DistanceToSurfaceCall& call, grid::CellPlaceIndex cell, CellKind cell_kind) noexcept {
  const grid::CellFacePieces pieces = grid::FindFacePieces(call.tables, cell);
  // Step 1: a cell across a face piece has the other sign.
  for (int piece = 0; piece < pieces.count; ++piece) {
    const grid::CellPlaceIndex neighbour = FindCellAcrossFace(call.tables, cell, pieces.faces[piece]);
    if (neighbour.value == grid::kNoIndex) {
      continue;
    }
    const CurvatureCellResult has_other_sign = ComputeHasOtherSign(call, neighbour, cell, cell_kind);
    if (has_other_sign.error != PressureError::kNone || has_other_sign.is_curvature_cell) {
      return has_other_sign;
    }
  }
  // Step 2: a cell across a face piece of a neighbour has the other sign.
  for (int piece = 0; piece < pieces.count; ++piece) {
    const grid::CellPlaceIndex neighbour = FindCellAcrossFace(call.tables, cell, pieces.faces[piece]);
    if (neighbour.value == grid::kNoIndex) {
      continue;
    }
    const grid::CellFacePieces far_pieces = grid::FindFacePieces(call.tables, neighbour);
    for (int far_piece = 0; far_piece < far_pieces.count; ++far_piece) {
      const grid::CellPlaceIndex far_cell = FindCellAcrossFace(call.tables, neighbour, far_pieces.faces[far_piece]);
      if (far_cell.value == grid::kNoIndex || far_cell.value == cell.value) {
        continue;
      }
      const CurvatureCellResult has_other_sign = ComputeHasOtherSign(call, far_cell, cell, cell_kind);
      if (has_other_sign.error != PressureError::kNone || has_other_sign.is_curvature_cell) {
        return has_other_sign;
      }
    }
  }
  return {};
}

// Pass 3, the choice: says whether the cell place `cell_place` is a curvature cell under call.curvature_rule, from
// call.centre_distance (pass 2 has filled the range).
//
// Method: a place that is not an active cell is not one. kNone: no cell. kNearSurface: ComputeIsNearSurface.
//   kLiquidBesideAir: a liquid cell (centre distance below 0) with a side that touches air or an open grid edge, and an
//   air cell (centre distance at or above 0) with a side that touches liquid. The air cells take the curvature at the
//   crossing of each connection from the air side (the surface tension jump of the pressure step), so both ends of a
//   liquid-to-air piece have points.
// Requires: cell_place is in the range of the call.
FLUIDITY_CPU_AND_GPU inline CurvatureCellResult
ComputeIsCurvatureCell(const DistanceToSurfaceCall& call, std::uint64_t cell_place) noexcept {
  const grid::CellPlaceIndex cell = {.value = static_cast<std::uint32_t>(cell_place)};
  if (call.curvature_rule == CurvatureRule::kNone || !grid::ComputeIsActiveCellPlace(call.tables, cell)) {
    return {};
  }
  const CellKind cell_kind = call.centre_distance[cell_place] < 0 ? CellKind::kLiquid : CellKind::kAir;
  if (call.curvature_rule == CurvatureRule::kNearSurface) {
    return ComputeIsNearSurface(call, cell, cell_kind);
  }
  return ComputeTouchesOtherKind(call, cell, cell_kind);
}

// Pass 3 for one value of a record: computes the smoothed particle distance (ComputeSmoothedDistanceAt, with the radius
// kSmoothingRadiusInWidths widths of the cell's own size level, so the 19 values of a record share one radius) at the
// cell's centre for value 0, and at curvature point `value` - 1 for value 1 to 18: the cell's centre plus the offset of
// grid::ToCurvaturePointOffset times the cell's width, on each axis one product and one sum, in m.
// Requires: cell_place is a place of a block of the grid; 0 <= value < kCurvatureValueCount; call.cell_liquid_moments
// is filled for the whole grid.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: a cell place and a value number are both integers, and each name says which one it is.
FLUIDITY_CPU_AND_GPU inline DistanceResult
ComputeCurvatureValueAt(const DistanceToSurfaceCall& call, std::uint64_t cell_place, int value) noexcept {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  const grid::CellPlaceIndex cell = {.value = static_cast<std::uint32_t>(cell_place)};
  const grid::CellBlockIndex block = grid::ToCellBlockIndex(cell);
  if (block.value >= call.tables.block_count) {
    return {.error = PressureError::kInternalFault};
  }
  const double cell_width = grid::ComputeCellWidth(call.tables.frame, grid::ToSizeLevel(call.tables, block));
  const Vec3 centre = grid::ComputeCellCenter(call.tables, cell);
  Vec3 position = centre;
  if (value > 0) {
    const grid::CellCoord offset = ToCurvaturePointOffset(value - 1);
    position = {
        .x = centre.x + (static_cast<double>(offset.x) * cell_width),
        .y = centre.y + (static_cast<double>(offset.y) * cell_width),
        .z = centre.z + (static_cast<double>(offset.z) * cell_width),
    };
  }
  if (!math::IsFinite(position)) {
    return {.error = PressureError::kNotFinite};
  }
  const MirrorBoxResult mirror = FindMirrorBox(call, cell);
  if (mirror.error != PressureError::kNone) {
    return {.error = mirror.error};
  }
  return ComputeSmoothedDistanceAt(call, position, kSmoothingRadiusInWidths * cell_width, mirror.box);
}

// The failure key of detail `detail` of place `place` in pass `pass`: ToPressureFailureKey with 19 details per place
// for kPassCurvaturePoints (the values of a record: detail 0 the centre, detail d the curvature point d - 1) and 1 for
// the other passes. `place` is the corner place (pass 1) or the cell place (passes 2, 3 and 5) of the whole grid, so
// the keys of two ranges of one grid order alike.
FLUIDITY_CPU_AND_GPU constexpr std::uint64_t
ComputeDistanceFailureKey(std::uint32_t pass, std::uint64_t place, std::uint32_t detail) noexcept {
  const auto details_per_place = pass == kPassCurvaturePoints ? static_cast<std::uint32_t>(kCurvatureValueCount) : 1U;
  return ToPressureFailureKey(pass, place, detail, details_per_place);
}

// Computes the largest radius of any read particle, in m: the radius of a particle of size level 0, the widest cell, so
// it needs no scan and is the same bound on every processor. 0 when `read_particle_count`, the particles of every read
// material, is 0, so a call with no liquid gives the cap whatever the radius. The walk stays exact; it prunes less only
// when no particle of size level 0 exists. Both halves of ComputeDistanceToSurface pass this value in
// DistanceToSurfaceCall::largest_particle_radius, and the GPU half takes it from the CPU, never from a reduction over
// the particles.
FLUIDITY_CPU_AND_GPU inline double ComputeLargestParticleRadius(
    double particle_radius_in_cell_widths,
    const grid::GridFrame& frame,
    std::uint64_t read_particle_count
) noexcept {
  if (read_particle_count == 0) {
    return 0;
  }
  return particle_radius_in_cell_widths * grid::ComputeCellWidth(frame, grid::SizeLevel{0});
}

// The failure of the item of pass `pass` at place `place` whose step returned `error`: the corner place of pass 1 is
// the magnitude, since a PressureFailure has no corner field; the cell place of passes 2, 3 and 5 is cell_index.
// Requires: error is not kNone.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: a pass number and a place index; the names say which is which, and both are integers by design.
FLUIDITY_CPU_AND_GPU inline PressureFailure
ToDistanceItemFailure(PressureError error, std::uint32_t pass, std::uint64_t place) noexcept {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  if (pass == kPassCorners) {
    return {.error = error, .magnitude = static_cast<double>(place)};
  }
  return {.error = error, .cell_index = {.value = static_cast<std::uint32_t>(place)}};
}

// The destinations of the cells of the range in the grouping that puts the curvature cells first: a curvature cell is
// destination 0, every other cell, a failed one included, destination 1.
inline constexpr std::uint32_t kCurvatureCellDestination = 0;
inline constexpr std::uint32_t kOtherCellDestination = 1;
inline constexpr std::uint32_t kCurvatureDestinationCount = 2;

// Pass 1 for the GPU, one corner place: computes the distance at the place and writes
// call.corner_distance[corner_place], or returns the failure key of the item. Returns kNoFailureKey on success, else
// ComputeDistanceFailureKey(kPassCorners, corner_place, 0); a failing item writes nothing. Reads and writes only its
// own place, so no value depends on the order of the items. Requires: call.corner_distance holds every corner place of
// the grid.
FLUIDITY_CPU_AND_GPU inline std::uint64_t
ApplyCornerPassAt(const DistanceToSurfaceCall& call, std::uint64_t corner_place) noexcept {
  const DistanceResult result = ComputeCornerDistanceAt(call, corner_place);
  if (result.error != PressureError::kNone) {
    return ComputeDistanceFailureKey(kPassCorners, corner_place, 0);
  }
  call.corner_distance[corner_place] = result.distance;
  return kNoFailureKey;
}

// Pass 2 for the GPU, one cell place of the range: as ApplyCornerPassAt, for call.centre_distance[cell_place] and the
// key of kPassCentres. Requires: call.centre_distance holds every cell place of the range.
FLUIDITY_CPU_AND_GPU inline std::uint64_t
ApplyCentrePassAt(const DistanceToSurfaceCall& call, std::uint64_t cell_place) noexcept {
  const DistanceResult result = ComputeCentreDistanceAt(call, cell_place);
  if (result.error != PressureError::kNone) {
    return ComputeDistanceFailureKey(kPassCentres, cell_place, 0);
  }
  call.centre_distance[cell_place] = result.distance;
  return kNoFailureKey;
}

// Pass 3 for the GPU, the choice, one cell place of the range: writes *destination_of_cell, kCurvatureCellDestination
// for a curvature cell and kOtherCellDestination for any other cell, and returns the key of a failed choice. Returns
// kNoFailureKey on success, else ComputeDistanceFailureKey(kPassCurvaturePoints, cell_place, 0), detail 0 being the
// first of the cell's 19 items; a cell whose choice failed is destination kOtherCellDestination, so none of its points
// is computed, as in the CPU half, which stops at the choice. Requires: call.centre_distance holds the range.
FLUIDITY_CPU_AND_GPU inline std::uint64_t ApplyCurvatureChoiceAt(
    const DistanceToSurfaceCall& call,
    std::uint64_t cell_place,
    std::uint32_t* destination_of_cell
) noexcept {
  const CurvatureCellResult chosen = ComputeIsCurvatureCell(call, cell_place);
  if (chosen.error != PressureError::kNone) {
    *destination_of_cell = kOtherCellDestination;
    return ComputeDistanceFailureKey(kPassCurvaturePoints, cell_place, 0);
  }
  *destination_of_cell = chosen.is_curvature_cell ? kCurvatureCellDestination : kOtherCellDestination;
  return kNoFailureKey;
}

// Pass 3 for the GPU, one value of a record: item `item` of the curvature cells' 19 values is value item % 19 of record
// item / 19 (value 0 the centre, value v the curvature point v - 1). The record's cell is the range's first cell place
// plus cell_in_range_of_record[record], an entry of the grouping that BuildGroupsByDestination made of the choices,
// which lists the curvature cells in ascending place. Writes records[record].centre_distance for value 0, else
// records[record].distance[value - 1], and the record's cell_index for value 0, or returns the failure key of the item.
// Returns kNoFailureKey on success, else ComputeDistanceFailureKey(kPassCurvaturePoints, cell place, value); a failing
// item writes no distance. Reads and writes only its own entries. Requires: record < the number of curvature cells;
// records holds that many entries.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: the arrays are different types except the two integers, and the names say which is which.
FLUIDITY_CPU_AND_GPU inline std::uint64_t ApplyCurvatureValueAt(
    const DistanceToSurfaceCall& call,
    const std::uint32_t* cell_in_range_of_record,
    DistancesAtCurvaturePoints* records,
    std::uint64_t item
) noexcept {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  const std::uint64_t record = item / static_cast<std::uint64_t>(kCurvatureValueCount);
  const auto value = static_cast<int>(item % static_cast<std::uint64_t>(kCurvatureValueCount));
  const std::uint64_t first_place =
      std::uint64_t{call.blocks.first_block} * static_cast<std::uint64_t>(grid::kCellPlacesPerBlock);
  const std::uint64_t cell_place = first_place + cell_in_range_of_record[record];
  const DistanceResult result = ComputeCurvatureValueAt(call, cell_place, value);
  if (result.error != PressureError::kNone) {
    return ComputeDistanceFailureKey(kPassCurvaturePoints, cell_place, static_cast<std::uint32_t>(value));
  }
  if (value == 0) {
    records[record].cell_index = {.value = static_cast<std::uint32_t>(cell_place)};
    records[record].centre_distance = result.distance;
  } else {
    records[record].distance[value - 1] = result.distance;
  }
  return kNoFailureKey;
}

// The moments pass for the GPU, one cell place of the whole grid: computes the moments of the place and writes
// call.cell_liquid_moments[cell_place], or returns the failure key of the item. Returns kNoFailureKey on success, else
// ComputeDistanceFailureKey(kPassCellMoments, cell_place, 0); a failing item writes nothing. Reads and writes only its
// own place. Requires: call.cell_liquid_moments holds every cell place of the grid.
FLUIDITY_CPU_AND_GPU inline std::uint64_t
ApplyCellMomentsPassAt(const DistanceToSurfaceCall& call, std::uint64_t cell_place) noexcept {
  const CellMomentsResult result = ComputeCellMomentsAt(call, cell_place);
  if (result.error != PressureError::kNone) {
    return ComputeDistanceFailureKey(kPassCellMoments, cell_place, 0);
  }
  call.cell_liquid_moments[cell_place] = result.moments;
  return kNoFailureKey;
}

// The failure of corner place `corner_place` when `failure_key` is the key of its item, else an empty failure. It
// writes nothing, so the launch that reads the failure after a pass changes no distance.
FLUIDITY_CPU_AND_GPU inline PressureFailure FindCornerFailureIfKeyMatches(
    const DistanceToSurfaceCall& call,
    std::uint64_t corner_place,
    std::uint64_t failure_key
) noexcept {
  if (ComputeDistanceFailureKey(kPassCorners, corner_place, 0) != failure_key) {
    return {};
  }
  const DistanceResult result = ComputeCornerDistanceAt(call, corner_place);
  if (result.error == PressureError::kNone) {
    return {};
  }
  return ToDistanceItemFailure(result.error, kPassCorners, corner_place);
}

// The failure of cell place `cell_place` in pass 2 when `failure_key` is the key of its item, else an empty failure.
FLUIDITY_CPU_AND_GPU inline PressureFailure FindCentreFailureIfKeyMatches(
    const DistanceToSurfaceCall& call,
    std::uint64_t cell_place,
    std::uint64_t failure_key
) noexcept {
  if (ComputeDistanceFailureKey(kPassCentres, cell_place, 0) != failure_key) {
    return {};
  }
  const DistanceResult result = ComputeCentreDistanceAt(call, cell_place);
  if (result.error == PressureError::kNone) {
    return {};
  }
  return ToDistanceItemFailure(result.error, kPassCentres, cell_place);
}

// The failure of cell place `cell_place` in pass 3 when `failure_key` is the key of one of its 19 items, else an empty
// failure. Detail 0 is the choice or, when the cell is a curvature cell, value 0 (the centre); detail d of 1..18 is
// value d (curvature point d - 1). The thread of a cell checks all 19 keys, so exactly one thread matches a key and
// writes the failure.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: a cell place and a failure key are both 64-bit integers, and each name says which one it is.
FLUIDITY_CPU_AND_GPU inline PressureFailure FindCurvatureFailureIfKeyMatches(
    const DistanceToSurfaceCall& call,
    std::uint64_t cell_place,
    std::uint64_t failure_key
) noexcept {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  const std::uint64_t first_key = ComputeDistanceFailureKey(kPassCurvaturePoints, cell_place, 0);
  const std::uint64_t last_key =
      ComputeDistanceFailureKey(kPassCurvaturePoints, cell_place, static_cast<std::uint32_t>(kCurvatureValueCount - 1));
  const bool is_key_of_cell =
      first_key != kInternalFaultFailureKey && failure_key >= first_key && failure_key <= last_key;
  if (!is_key_of_cell) {
    return {};
  }
  const auto detail = static_cast<int>(failure_key - first_key);
  const CurvatureCellResult chosen = ComputeIsCurvatureCell(call, cell_place);
  if (chosen.error != PressureError::kNone) {
    if (detail == 0) {
      return ToDistanceItemFailure(chosen.error, kPassCurvaturePoints, cell_place);
    }
    return {};
  }
  if (!chosen.is_curvature_cell) {
    return {};
  }
  const DistanceResult result = ComputeCurvatureValueAt(call, cell_place, detail);
  if (result.error == PressureError::kNone) {
    return {};
  }
  return ToDistanceItemFailure(result.error, kPassCurvaturePoints, cell_place);
}

// The failure of cell place `cell_place` in the moments pass when `failure_key` is the key of its item, else an empty
// failure. It writes nothing.
FLUIDITY_CPU_AND_GPU inline PressureFailure FindCellMomentsFailureIfKeyMatches(
    const DistanceToSurfaceCall& call,
    std::uint64_t cell_place,
    std::uint64_t failure_key
) noexcept {
  if (ComputeDistanceFailureKey(kPassCellMoments, cell_place, 0) != failure_key) {
    return {};
  }
  const CellMomentsResult result = ComputeCellMomentsAt(call, cell_place);
  if (result.error == PressureError::kNone) {
    return {};
  }
  return ToDistanceItemFailure(result.error, kPassCellMoments, cell_place);
}

// The key of the read particle `particle` of material `material` in the check of size levels: the keys order by
// material, then particle, the order in which the CPU half looks. A particle number that does not fit the 32 bits a
// detail has gives kInternalFaultFailureKey.
FLUIDITY_CPU_AND_GPU constexpr std::uint64_t
ComputeParticleSizeLevelKey(std::uint32_t material, std::uint64_t particle) noexcept {
  constexpr std::uint32_t kDetailsPerMaterial = 0xFFFFFFFFU;
  if (particle >= kDetailsPerMaterial) {
    return kInternalFaultFailureKey;
  }
  return ToPressureFailureKey(
      kPassParticleSizeLevels,
      material,
      static_cast<std::uint32_t>(particle),
      kDetailsPerMaterial
  );
}

// The size level check for the GPU, one particle: returns the key of the particle when its size level is not below
// grid::kMaxSizeLevels, else kNoFailureKey. Reads nothing but the particle's size level.
// Requires: fields[material] is a read material with size_level covering `particle`.
FLUIDITY_CPU_AND_GPU inline std::uint64_t ApplyParticleSizeLevelCheckAt(
    const particles::ParticleFields* fields,
    std::uint32_t material,
    std::uint64_t particle
) noexcept {
  const auto size_level_value = static_cast<int>(static_cast<std::uint8_t>(fields[material].size_level[particle]));
  if (size_level_value < grid::kMaxSizeLevels) {
    return kNoFailureKey;
  }
  return ComputeParticleSizeLevelKey(material, particle);
}

// The failure of the particle `particle` of material `material` when `failure_key` is its key and its size level is not
// below grid::kMaxSizeLevels, else an empty failure: kBadInput with the size level value as magnitude, as the CPU half
// reports it.
FLUIDITY_CPU_AND_GPU inline PressureFailure FindParticleSizeLevelFailureIfKeyMatches(
    const particles::ParticleFields* fields,
    std::uint32_t material,
    std::uint64_t particle,
    std::uint64_t failure_key
) noexcept {
  if (failure_key == kNoFailureKey || ApplyParticleSizeLevelCheckAt(fields, material, particle) != failure_key) {
    return {};
  }
  const auto size_level_value = static_cast<int>(static_cast<std::uint8_t>(fields[material].size_level[particle]));
  return {.error = PressureError::kBadInput, .magnitude = static_cast<double>(size_level_value)};
}

}  // namespace fluidity::pressure
