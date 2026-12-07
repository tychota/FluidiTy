#include "fluidity/pressure/pressure_memory_estimate.h"

#include <cstdint>
#include <limits>
#include <string_view>
#include <vector>

#include "fluidity/base/memory_count.h"
#include "fluidity/base/ordered_sums.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/stable_order.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/pressure/air_pockets_steps.h"
#include "fluidity/pressure/distance_to_surface_steps.h"
#include "fluidity/pressure/free_solid_guide_math.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/material_boundary_steps.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_ladder_steps.h"
#include "fluidity/pressure/surface_tension.h"
#include "fluidity/pressure/viscosity_geometry.h"

namespace fluidity::pressure {
namespace {

// Cell places, face places and corner places of one cell block.
constexpr std::uint32_t kCellPlacesInBlock = grid::kCellPlacesPerBlock;
constexpr std::uint32_t kFacePlacesInBlock = grid::kFacePlacesPerBlock;
constexpr std::uint32_t kCornerPlacesInBlock = grid::kCornerPlacesPerBlock;

// Direct-solve factor room per cell place when sizes.max_direct_solve_values is 0: 32 doubles.
constexpr std::uint64_t kDefaultDirectSolveValuesPerCell = 32;

// The bytes of one stored element, as the entry's bytes_each.
template <typename Element>
constexpr std::uint32_t kElementBytes = static_cast<std::uint32_t>(sizeof(Element));

// The entry of a buffer with one item per place of `counted_per`, kept for one try of a step in the run's memory.
MemoryEstimateEntry BuildCountedEntry(std::string_view name, CountedPer counted_per, std::uint32_t bytes_each) {
  return {
      .name = name,
      .counted_per = counted_per,
      .given_count = 0,
      .bytes_each = bytes_each,
      .copies = 1,
      .kept_for = KeptFor::kOneStepTry,
      .where = MemoryWhere::kRunOn,
  };
}

// The entry of a buffer with its own item count.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: an item count and the bytes of one item, in the order of the entry's fields; the names say which.
MemoryEstimateEntry BuildGivenEntry(std::string_view name, std::uint64_t given_count, std::uint32_t bytes_each) {
  MemoryEstimateEntry entry = BuildCountedEntry(name, CountedPer::kGivenCount, bytes_each);
  entry.given_count = given_count;
  return entry;
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// `entry` standing for `copies` identical buffers.
MemoryEstimateEntry WithCopies(MemoryEstimateEntry entry, std::uint32_t copies) {
  entry.copies = copies;
  return entry;
}

// Items of each cell array of the ladder's rungs 1 and up, all rungs together: twice max_cells. A merge can leave a
// blob of more than 32 cells barely shrunk and small blobs pass one to one, so this is a cap, not a proof; the
// ladder builder checks it and fails kOutOfMemory when the rungs exceed it.
std::uint64_t ComputeLadderCellItems(std::uint64_t cell_count) {
  return 2 * cell_count;
}

// Items of the ladder's connection weights, all rungs together: twice max_face_pieces, a cap of the same kind.
std::uint64_t ComputeLadderConnectionItems(std::uint64_t face_piece_count) {
  return 2 * face_piece_count;
}

// Bytes of the sum buffers of `run_on` for `max_count` values, or of the order buffers for `max_count` items.
std::uint64_t ComputeSumBytes(RunOn run_on, std::uint64_t max_count) {
  const SumBuffersSize size = ComputeSumBuffersSize(run_on);
  return (std::uint64_t{size.bytes_per_item} * max_count) + size.fixed_bytes;
}

std::uint64_t ComputeOrderBytes(RunOn run_on, std::uint64_t max_count) {
  const OrderBuffersSize size = ComputeOrderBuffersSize(run_on);
  return (std::uint64_t{size.bytes_per_item} * max_count) + size.fixed_bytes;
}

// The counts of places of a run at the limits of `sizes`.
MemoryCounts BuildCounts(const BufferSizes& sizes) {
  const std::uint64_t blocks = sizes.max_cells / kCellPlacesInBlock;
  return {
      .cell_blocks = blocks,
      .cell_places = std::uint64_t{blocks} * kCellPlacesInBlock,
      .face_places = std::uint64_t{blocks} * kFacePlacesInBlock,
      .corner_places = std::uint64_t{blocks} * kCornerPlacesInBlock,
      .particles = 0,
  };
}

}  // namespace

std::vector<MemoryEstimateEntry> BuildPressureMemoryEstimate(const BufferSizes& sizes, RunOn run_on) {
  constexpr CountedPer kCell = CountedPer::kCellPlace;
  constexpr CountedPer kFace = CountedPer::kFacePlace;
  constexpr CountedPer kCorner = CountedPer::kCornerPlace;
  constexpr std::uint32_t kDoubleBytes = kElementBytes<double>;
  constexpr std::uint32_t kIndexBytes = kElementBytes<std::uint32_t>;
  const std::uint64_t cell_count = sizes.max_cells;
  const std::uint64_t block_count = cell_count / kCellPlacesInBlock;
  const std::uint64_t face_piece_count = sizes.max_face_pieces;
  const std::uint64_t ladder_cell_items = ComputeLadderCellItems(cell_count);
  const std::uint64_t ladder_connection_items = ComputeLadderConnectionItems(face_piece_count);
  const std::uint64_t direct_solve_values = sizes.max_direct_solve_values != 0
      ? std::uint64_t{sizes.max_direct_solve_values}
      : kDefaultDirectSolveValuesPerCell * cell_count;

  std::vector<MemoryEstimateEntry> estimate = {
      // The distance fields at the corners, then the one-material copies of corner and centre distances.
      BuildCountedEntry("pressure: corner distance to liquid", kCorner, kDoubleBytes),
      BuildCountedEntry("pressure: corner distance to solid", kCorner, kDoubleBytes),
      WithCopies(
          BuildCountedEntry("pressure: one-material corner distance", kCorner, kDoubleBytes),
          sizes.max_boundary_materials
      ),
      WithCopies(
          BuildCountedEntry("pressure: one-material centre distance", kCell, kDoubleBytes),
          sizes.max_boundary_materials
      ),

      // The clipped geometry of cells and face pieces.
      BuildCountedEntry("pressure: cell geometry", kCell, kElementBytes<CellGeometry>),
      BuildCountedEntry("pressure: centre distance", kCell, kDoubleBytes),
      BuildCountedEntry("pressure: distances at curvature points", kCell, kElementBytes<DistancesAtCurvaturePoints>),
      // The curvature cells of the distance to the surface, on either processor: the destination of each cell place,
      // the cell places listed by destination, and the start of each destination group.
      BuildCountedEntry("pressure: curvature cell destinations", kCell, kIndexBytes),
      BuildCountedEntry("pressure: curvature cell order", kCell, kIndexBytes),
      BuildGivenEntry("pressure: curvature group starts", kCurvatureDestinationCount + 1, kIndexBytes),
      BuildCountedEntry("pressure: face piece geometry", kFace, kElementBytes<FacePieceGeometry>),
  };

  // The viscous scenes' two arrays follow the clipped geometry.
  if (sizes.has_viscous_ingredient) {
    estimate.push_back(BuildCountedEntry("pressure: cell eighths", kCell, kElementBytes<CellEighthGeometry>));
    estimate.push_back(BuildCountedEntry("pressure: face piece centres", kFace, kElementBytes<FacePieceCentre>));
  }

  // Equations, connections, the ladder, blobs, block sums, air pockets, free solids, the progress record and the
  // working buffers.
  const std::vector<MemoryEstimateEntry> later_entries = {
      BuildCountedEntry("pressure: material boundaries", kFace, kElementBytes<MaterialBoundary>),
      // The crossed pieces of the GPU half of FindMaterialBoundaries, on either processor: the destination of each face
      // place, the face places listed by destination, and the start of each destination group.
      BuildCountedEntry("pressure: crossed piece destinations", kFace, kIndexBytes),
      BuildCountedEntry("pressure: crossed piece order", kFace, kIndexBytes),
      BuildGivenEntry("pressure: crossed group starts", kCrossedPieceDestinationCount + 1, kIndexBytes),
      BuildCountedEntry("pressure: cell equations", kCell, kElementBytes<CellEquation>),
      BuildCountedEntry("pressure: equation of cell", kCell, kIndexBytes),
      BuildCountedEntry("pressure: first equation of block", CountedPer::kCellBlock, kIndexBytes),
      BuildCountedEntry("pressure: connections", kFace, kElementBytes<CellConnection>),
      BuildGivenEntry("pressure: connection offsets", cell_count + 1, kIndexBytes),
      BuildGivenEntry("pressure: connection pairs", 2 * face_piece_count, 2 * kIndexBytes),
      // The GPU half of BuildPressureEquations, on either processor: the flag of each face place that is a connection,
      // and the blob of each equation as the destination of the grouping by blob and the equations listed by blob.
      BuildCountedEntry("pressure: connection flags", kFace, kIndexBytes),
      BuildCountedEntry("pressure: equation blob destinations", kCell, kIndexBytes),
      BuildCountedEntry("pressure: equation blob order", kCell, kIndexBytes),
      BuildGivenEntry("pressure: ladder own weights", ladder_cell_items, kDoubleBytes),
      BuildGivenEntry("pressure: ladder connection weights", ladder_connection_items, kDoubleBytes),
      BuildGivenEntry("pressure: ladder connection ends", ladder_connection_items, kElementBytes<std::uint64_t>),
      BuildGivenEntry("pressure: ladder member lists", ladder_cell_items, kIndexBytes),
      BuildGivenEntry("pressure: ladder coarse cell of cell", ladder_cell_items, kIndexBytes),
      BuildCountedEntry("pressure: ladder blob ends", kCell, kElementBytes<LadderBlobEnd>),
      BuildCountedEntry("pressure: ladder terminal cells", kCell, kIndexBytes),
      BuildGivenEntry("pressure: direct-solve factors", direct_solve_values, kDoubleBytes),
      WithCopies(BuildCountedEntry("pressure: solve vectors", kCell, kDoubleBytes), kSolveVectorCount),

      BuildCountedEntry("pressure: blob labels", kCell, kIndexBytes),
      BuildCountedEntry("pressure: blobs", kCell, kElementBytes<PressureBlob>),
      // One double per cell place serves the grid-wide block partials and the per-group partials, one per (group,
      // block) pair, which are at most one per cell place.
      BuildCountedEntry("pressure: block partials", kCell, kDoubleBytes),
      BuildGivenEntry("pressure: first partial of group", cell_count + 1, kIndexBytes),
      BuildCountedEntry("pressure: group totals", kCell, kDoubleBytes),
      BuildCountedEntry("pressure: air pocket keys", kCell, kElementBytes<std::uint64_t>),
      BuildCountedEntry("pressure: air pocket order", kCell, kElementBytes<std::uint64_t>),
      // The pockets of this step and of the committed history, for FindAirPockets on either processor.
      BuildGivenEntry("pressure: air pocket fields", sizes.max_air_pockets, kElementBytes<AirPocketFields>),
      BuildGivenEntry("pressure: air pocket old fields", sizes.max_air_pockets, kElementBytes<AirPocketFields>),
      BuildGivenEntry(
          "pressure: free solids: guided inverse mass",
          sizes.max_free_solids,
          kElementBytes<GuidedInverseMass>
      ),
      BuildGivenEntry("pressure: free solids: push sums", sizes.max_free_solids, kFreeSolidSumBytes),
      BuildGivenEntry("pressure: progress record", 1, kProgressRecordBytes),

      // One entry each for the two sets of working buffers, as base writes them: bytes_each 1, the whole size as the
      // item count, so the two round once each.
      BuildGivenEntry("pressure: sum buffers", ComputeSumBytes(run_on, block_count), 1),
      BuildGivenEntry("pressure: order buffers", ComputeOrderBytes(run_on, face_piece_count), 1),
  };
  for (const MemoryEstimateEntry& entry : later_entries) {
    estimate.push_back(entry);
  }
  return estimate;
}

std::uint64_t ComputeBufferBytes(const BufferSizes& sizes, RunOn run_on) {
  const std::vector<MemoryEstimateEntry> estimate = BuildPressureMemoryEstimate(sizes, run_on);
  const MemoryCounts counts = BuildCounts(sizes);
  const std::uint64_t run_on_bytes = ComputeRunMemoryBytes(estimate, counts, MemoryWhere::kRunOn);
  const std::uint64_t cpu_bytes = ComputeRunMemoryBytes(estimate, counts, MemoryWhere::kCpu);
  if (run_on_bytes > std::numeric_limits<std::uint64_t>::max() - cpu_bytes) {
    return std::numeric_limits<std::uint64_t>::max();
  }
  return run_on_bytes + cpu_bytes;
}

}  // namespace fluidity::pressure
