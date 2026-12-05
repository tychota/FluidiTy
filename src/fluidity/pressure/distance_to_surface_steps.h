// The per-item steps of the distance to the liquid surface: the same functions run in the CPU loops and, later, in the
// GPU threads.
//
// Purpose: give each item of ComputeDistanceToSurface (a corner place, a cell place, a curvature point) one function,
//   so the CPU half, a CPU test of every thread order and the GPU half write the same distances to the bit and find
//   the same first failure.
//
// Idea: the distance to the surface at a point is the smallest of |point - particle position| - radius over the
//   particles of the read materials, capped at +2 widths of the size level of the block that stores the point. A
//   particle is a ball whose radius is particle_radius_in_cell_widths times the width of the particle's own size level,
//   one product: particles are sized to their cell (eight per cell), so a radius in metres would leave the corners of
//   big cells uncovered. Only the particles that can lower the distance are read. They are found by walking the tree
//   of cell blocks from the blocks of size level 0 that the ball of reach cap + largest particle radius touches, into
//   the smaller blocks of each block read, and skipping a block whose box is farther than the distance found so far
//   plus the largest particle radius. The 27 blocks of the point's own size level with the bigger block and the
//   smaller blocks are not enough: a particle of a bigger cell has a ball as wide as its cell and can sit in a block
//   of the same size level as the point's bigger block, beside it (a point in a block of size level 1 inside the
//   first block of size level 0 and a particle in the second block of size level 0: see
//   ParticleBeyondTheDesignNeighbourhood_IsStillFound). The minimum is exact in any order and a skipped block holds no
//   particle that could lower it, so the result is the minimum over all the particles, to rounding. Three passes
//   follow each other: pass 1 gives every corner place, pass 2 every cell place of the range, pass 3 the 18 curvature
//   points of each curvature cell. A failing item is reported with its failure key (pass, place, detail), so the
//   first failure is the same on every processor. A corner value is written at every lattice place of every block and
//   is computed from the block that stores the point, so all the places of one point hold one value. Example: a
//   particle of size level 0 in a grid with 0.05 m cells, radius 0.25 widths: its radius is 0.0125 m, and a point
//   0.1 m from its centre has the distance 0.0875 m.
//
// Words:
//   read material   a material whose particles are read: a liquid, never a gas marker or a blocking material
//   curvature cell  a cell that gets the distances at its curvature points: a liquid cell that touches air or the grid
//                   edge, or, for one material with surface tension, a cell with |centre distance| < 2 cell widths
//   distance cap    +2 widths of the size level of the block that stores the value
// Owns:    kPassCorners, kPassCentres, kPassCurvaturePoints, CurvatureRule, DistanceToSurfaceCall, DistanceResult,
//          CurvatureCellResult, ComputeDistanceCap, RootBlockSpan, ComputeRootBlockSpan, ComputeDistanceAtPoint,
//          ComputeCornerDistanceAt, FindStoringBlock, ComputeCentreDistanceAt, ComputeIsCurvatureCell,
//          ComputeCurvaturePointDistanceAt, ComputeDistanceFailureKey
// Uses:    FLUIDITY_CPU_AND_GPU (base/cpu_and_gpu.h), math::Min, math::IsFinite (base/scalar_math.h), Vec3,
//          math::Length (base/vec3.h), GridTables, ComputeCellWidth, ToSizeLevel, ComputeCellCenter,
//          ComputeIsActiveCellPlace, ComputeLocalPlaceCoord, FindCellLow, FindCellHigh, FindCellBlock
//          (grid/grid_tables.h), ComputeCornerPosition, FindCornerPlaceInSizeLevel, LatticePoint
//          (grid/cell_corners.h), FindFacePieces (grid/touching_cells.h), the id types, ComputePackedId, kIdCellMark,
//          kMaxCoord (grid/grid_ids.h), ParticleFields, ToSizeLevel (particles/particle_fields.h),
//          ToCurvaturePointOffset, kCurvaturePointCount (pressure/surface_tension.h), PressureError
//          (pressure/pressure_error.h), ToPressureFailureKey, kFailureKeyPassLimit
//          (pressure/pressure_status_record.h)
// Used by: the CPU half of ComputeDistanceToSurface (pressure/distance_to_surface_cpu.cc), its GPU half and the tests
//          of the steps
// Read:    docs/method-paper/fluidity-method.typ <sec-liquid-surface>

#pragma once

#include <cassert>
#include <cstdint>

#include "fluidity/base/cpu_and_gpu.h"
#include "fluidity/base/scalar_math.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/cell_corners.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/touching_cells.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_status_record.h"
#include "fluidity/pressure/surface_tension.h"

namespace fluidity::pressure {

// The passes of the distance items, as the failure key names them: the order in which the CPU half checks them.
inline constexpr std::uint32_t kPassCorners = 1;
inline constexpr std::uint32_t kPassCentres = 2;
inline constexpr std::uint32_t kPassCurvaturePoints = 3;
static_assert(kPassCorners < kFailureKeyPassLimit, "a pass number must fit the failure key");
static_assert(kPassCentres < kFailureKeyPassLimit, "a pass number must fit the failure key");
static_assert(kPassCurvaturePoints < kFailureKeyPassLimit, "a pass number must fit the failure key");

// Which cells get the distances at their curvature points.
enum class CurvatureRule : std::uint8_t {
  kNone,  // No cell: no ingredient has surface tension.
  kLiquidBesideAir,  // Every liquid cell (centre distance below 0) that touches air (centre distance at or above 0) or
                     // the grid edge, across any part of a side.
  kNearSurface,  // Every cell with |centre distance| < 2 widths of its own, liquid or air.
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
};

// A distance, and whether it can be kept.
struct DistanceResult {
  double distance = 0;  // m. Meaningful when error is kNone.
  // kNone; kNotFinite (a distance that is not finite, or a position that is not); kBadInput (a read particle's size
  // level is not below grid::kMaxSizeLevels); kInternalFault (a place of a block the grid does not have).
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
// below grid::kMaxSizeLevels. On an error `*distance` is unspecified. For this header's own functions.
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
// is lower (1 + 7 x 14 = 99): each block read adds at most 8, and the walk goes down at most 14 size levels.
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
// / block width), held to the range of a block coordinate: -(kMaxCoord + 1) / 4 = -2^16 to kMaxCoord / 4 = 2^16 - 1,
// the block coordinates an id keeps. For this header's own functions.
FLUIDITY_CPU_AND_GPU inline RootBlockSpan
ComputeRootBlockSpan(double origin, double block_width, double coordinate, double reach) noexcept {
  constexpr std::int32_t kSmallestBlockCoord = -(grid::kMaxCoord + 1) / 4;
  constexpr std::int32_t kLargestBlockCoord = grid::kMaxCoord / 4;
  const auto smallest_block_coord = static_cast<double>(kSmallestBlockCoord);
  const auto largest_block_coord = static_cast<double>(kLargestBlockCoord);
  const double first = math::Floor((coordinate - reach - origin) / block_width);
  const double last = math::Floor((coordinate + reach - origin) / block_width);
  return {
      .first_block_coord = static_cast<std::int32_t>(math::Max(first, smallest_block_coord)),
      .last_block_coord = static_cast<std::int32_t>(math::Min(last, largest_block_coord)),
  };
}

// Computes the distance to the liquid surface at `point` (m, world), not above `cap` (m).
//
// Method: the distance starts at `cap`. Each block of size level 0 that the ball of reach cap +
//   call.largest_particle_radius around the point touches is found by its block coordinate (its id is packed from
//   the block coordinate, so the block at -2^16 is found too) and walked with ApplyBlockTree. Each particle lowers
//   the distance to |point - position| - radius, radius being call.particle_radius_in_cell_widths times the width of
//   the particle's own size level. Differences of exact doubles, a product, a sum of squares and a square root: the
//   same bits on the CPU and the GPU, unless a value is NaN.
// Units: m.
// Example: one particle of size level 0 at the origin, 0.05 m cells, radius 0.25 widths, point {0.1, 0, 0}, cap 0.1:
//   0.0875 m. With no particle read, the cap. A reach that is not finite is kNotFinite; a reach that touches more
//   block positions than the grid has blocks walks the grid's blocks of size level 0 instead of counting positions.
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
      const PressureError error = ApplyBlockTree(call, root, point, &distance);
      if (error != PressureError::kNone) {
        return {.error = error};
      }
    }
    return {.distance = distance};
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
        const PressureError error = ApplyBlockTree(call, root.value, point, &distance);
        if (error != PressureError::kNone) {
          return {.error = error};
        }
      }
    }
  }
  return {.distance = distance};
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
  return ComputeDistanceAtPoint(
      call,
      position,
      ComputeDistanceCap(call.tables, FindStoringBlock(call.tables, corner_place))
  );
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
  return ComputeDistanceAtPoint(call, position, ComputeDistanceCap(call.tables, static_cast<std::uint32_t>(block)));
}

// Says whether any side of the active cell at `cell_place` touches air (a cell with centre distance at or above 0) or
// the grid edge, across any part of the side. For this header's own functions.
//
// Method: each face piece of the cell (grid::FindFacePieces) has the cell on one side; the cell on the other side is
//   FindCellLow or FindCellHigh, whichever is not this cell, and none there is the grid edge (a face piece of a grid
//   piece whose other cell was not loaded reads as the edge too). A side beside a size step has up to four face
//   pieces, so every cell across it is seen. The other cell's centre distance is read from call.centre_distance when
//   its block is in the range, else computed at its centre.
FLUIDITY_CPU_AND_GPU inline CurvatureCellResult
ComputeTouchesAirOrEdge(const DistanceToSurfaceCall& call, grid::CellPlaceIndex cell) noexcept {
  const grid::CellFacePieces face_pieces = grid::FindFacePieces(call.tables, cell);
  const std::uint64_t range_end = std::uint64_t{call.blocks.first_block} + call.blocks.block_count;
  for (int piece = 0; piece < face_pieces.count; ++piece) {
    const grid::FacePlaceIndex face = face_pieces.faces[piece];
    const grid::CellPlaceIndex low_cell = grid::FindCellLow(call.tables, face);
    const grid::CellPlaceIndex high_cell = grid::FindCellHigh(call.tables, face);
    const grid::CellPlaceIndex other_cell = low_cell.value == cell.value ? high_cell : low_cell;
    if (other_cell.value == grid::kNoIndex) {
      return {.is_curvature_cell = true};
    }
    const std::uint32_t other_block = grid::ToCellBlockIndex(other_cell).value;
    double other_distance = 0;
    if (other_block >= call.blocks.first_block && other_block < range_end) {
      other_distance = call.centre_distance[other_cell.value];
    } else {
      const DistanceResult computed = ComputeCentreDistanceAt(call, other_cell.value);
      if (computed.error != PressureError::kNone) {
        return {.error = computed.error};
      }
      other_distance = computed.distance;
    }
    if (other_distance >= 0) {
      return {.is_curvature_cell = true};
    }
  }
  return {};
}

// Pass 3, the choice: says whether the cell place `cell_place` is a curvature cell under call.curvature_rule, from
// call.centre_distance (pass 2 has filled the range).
//
// Method: a place that is not an active cell is not one. kNone: no cell. kNearSurface: |centre distance| < 2 widths of
//   the cell, a strict inequality. kLiquidBesideAir: centre distance below 0 and a side that touches air or the grid
//   edge.
// Requires: cell_place is in the range of the call.
FLUIDITY_CPU_AND_GPU inline CurvatureCellResult
ComputeIsCurvatureCell(const DistanceToSurfaceCall& call, std::uint64_t cell_place) noexcept {
  const grid::CellPlaceIndex cell = {.value = static_cast<std::uint32_t>(cell_place)};
  if (call.curvature_rule == CurvatureRule::kNone || !grid::ComputeIsActiveCellPlace(call.tables, cell)) {
    return {};
  }
  const double centre_distance = call.centre_distance[cell_place];
  if (call.curvature_rule == CurvatureRule::kNearSurface) {
    const double width =
        grid::ComputeCellWidth(call.tables.frame, grid::ToSizeLevel(call.tables, grid::ToCellBlockIndex(cell)));
    return {.is_curvature_cell = math::Abs(centre_distance) < 2.0 * width};
  }
  const bool is_liquid = centre_distance < 0;
  if (is_liquid) {
    return ComputeTouchesAirOrEdge(call, cell);
  }
  return {};
}

// Pass 3 for one curvature point: computes the distance to the surface at curvature point `point` of the cell at
// `cell_place`: the cell's centre plus the offset of grid::ToCurvaturePointOffset times the cell's width, on each axis
// one product and one sum, in m. The distance cap is that of the cell's own block, and the particles are those around
// it. Requires: cell_place is a place of a block of the grid; 0 <= point < kCurvaturePointCount.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: a cell place and a curvature point number are both integers, and each name says which one it is.
FLUIDITY_CPU_AND_GPU inline DistanceResult
ComputeCurvaturePointDistanceAt(const DistanceToSurfaceCall& call, std::uint64_t cell_place, int point) noexcept {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  const grid::CellPlaceIndex cell = {.value = static_cast<std::uint32_t>(cell_place)};
  const grid::CellBlockIndex block = grid::ToCellBlockIndex(cell);
  if (block.value >= call.tables.block_count) {
    return {.error = PressureError::kInternalFault};
  }
  const double cell_width = grid::ComputeCellWidth(call.tables.frame, grid::ToSizeLevel(call.tables, block));
  const Vec3 centre = grid::ComputeCellCenter(call.tables, cell);
  const grid::CellCoord offset = ToCurvaturePointOffset(point);
  const Vec3 position = {
      .x = centre.x + (static_cast<double>(offset.x) * cell_width),
      .y = centre.y + (static_cast<double>(offset.y) * cell_width),
      .z = centre.z + (static_cast<double>(offset.z) * cell_width),
  };
  if (!math::IsFinite(position)) {
    return {.error = PressureError::kNotFinite};
  }
  return ComputeDistanceAtPoint(call, position, ComputeDistanceCap(call.tables, block.value));
}

// The failure key of detail `detail` of place `place` in pass `pass`: ToPressureFailureKey with 18 details per place
// for kPassCurvaturePoints (the curvature points of a cell) and 1 for the other passes. `place` is the corner place
// (pass 1) or the cell place (passes 2 and 3) of the whole grid, so the keys of two ranges of one grid order alike.
FLUIDITY_CPU_AND_GPU constexpr std::uint64_t
ComputeDistanceFailureKey(std::uint32_t pass, std::uint64_t place, std::uint32_t detail) noexcept {
  const auto details_per_place = pass == kPassCurvaturePoints ? static_cast<std::uint32_t>(kCurvaturePointCount) : 1U;
  return ToPressureFailureKey(pass, place, detail, details_per_place);
}

}  // namespace fluidity::pressure
