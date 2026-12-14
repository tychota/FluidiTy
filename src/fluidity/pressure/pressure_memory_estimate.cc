#include "fluidity/pressure/pressure_memory_estimate.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <expected>
#include <limits>
#include <string_view>
#include <vector>

#include "fluidity/base/check_can_run_on.h"
#include "fluidity/base/memory_count.h"
#include "fluidity/base/ordered_sums.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/stable_order.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/pressure/air_pockets_steps.h"
#include "fluidity/pressure/cell_equation_math.h"
#include "fluidity/pressure/distance_to_surface_steps.h"
#include "fluidity/pressure/free_solid_guide_math.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/material_boundary_steps.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_ladder_steps.h"
#include "fluidity/pressure/pressure_solve_steps.h"
#include "fluidity/pressure/smoothed_distance_math.h"
#include "fluidity/pressure/solve_batches.h"
#include "fluidity/pressure/solve_pieces_steps.h"
#include "fluidity/pressure/surface_tension.h"
#include "fluidity/pressure/viscosity_geometry.h"

#if defined(FLUIDITY_HAS_GPU)
#include "fluidity/base/run_on_call.h"
#include "fluidity/pressure/pressure_stack_gpu.h"
#endif

// Reading guide for someone who knows C++ but not fluid simulation (details: pressure/pressure_memory_estimate.h).
//
// The pressure module allocates all its working memory once, from the limits in BufferSizes. This file lists every
// array as an entry (name, how its item count follows the grid, bytes for each item, copies, where it lives) and the
// ladder entries use bounds derived below. The list is the one source for the bytes asked of the GPU and for the
// buffers BuildPressureBuffers hands out, so the two never differ.

namespace fluidity::pressure {
namespace {

// Cell places, face places and corner places of one cell block.
constexpr std::uint32_t kCellPlacesInBlock = grid::kCellPlacesPerBlock;
constexpr std::uint32_t kFacePlacesInBlock = grid::kFacePlacesPerBlock;
constexpr std::uint32_t kCornerPlacesInBlock = grid::kCornerPlacesPerBlock;

// Direct-solve factor room per cell place when sizes.max_direct_solve_values is 0: 32 doubles in one piece, 4 in the
// batched layout (the factors stay on the processor there, so their room is kept small).
constexpr std::uint64_t kDefaultDirectSolveValuesPerCell = 32;
constexpr std::uint64_t kDefaultBatchedDirectSolveValuesPerCell = 4;

// The items of the order buffers of the batched layout for each loaded block: one for each face place.
constexpr std::uint64_t kOrderItemsPerLoadedBlock = kFacePlacesInBlock;

// Entries counted per cell, face or corner place that stay whole on the run's processor (MemoryWhere::kRunOn at the
// limits) in the batched layout, by their names. Pass-1 arrays first, then the state that every sweep reads whole:
// the blob list, the per-block partials, the per-group totals and the ladder's per-cell lists.
// Every other entry counted per place is streamed through the loaded piece (the header lists both groups). The label
// working buffer ("blob labels": a label for each equation, then the rank of each blob, then scratch) is streamed.
constexpr std::array kWholeOnProcessorEntryNames = {
    std::string_view("pressure: corner distance to liquid"),
    std::string_view("pressure: corner distance to solid"),
    std::string_view("pressure: one-material corner distance"),
    std::string_view("pressure: one-material centre distance"),
    std::string_view("pressure: one-material distances at curvature points"),
    std::string_view("pressure: cell geometry"),
    std::string_view("pressure: centre distance"),
    std::string_view("pressure: distances at curvature points"),
    std::string_view("pressure: face piece geometry"),
    std::string_view("pressure: cell eighths"),
    std::string_view("pressure: face piece centres"),
    std::string_view("pressure: ladder blob ends"),
    std::string_view("pressure: ladder terminal cells"),
    std::string_view("pressure: blobs"),
    std::string_view("pressure: block partials"),
    std::string_view("pressure: group totals"),
};

// The two entries with a given count that the batched layout streams too, because the count follows the places: the
// connection offsets (one more than the cells) and the connection pairs (two for each connection, a connection being
// at most one for each face place).
constexpr std::string_view kConnectionOffsetsEntryName = "pressure: connection offsets";
constexpr std::string_view kConnectionPairsEntryName = "pressure: connection pairs";
constexpr std::uint64_t kPairItemsPerConnection = 2;

// The entries of a push (three of force, three of torque): the partial of a group has one double for each.
constexpr std::uint64_t kEntriesOfPush = 6;

// The two ends of a blocking-material face, low and high: the entries of an end are kept once for each.
constexpr std::uint32_t kEndsOfMaterialFace = 2;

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

// The rungs of the ladder that merge cells by size level, rung 1 included: at most one for each size level but the
// biggest (size_level_count - 1), and at least 1, the rung of a ladder whose blobs all pass one to one.
std::uint64_t ComputeMergingRungCount(std::uint64_t size_level_count) {
  return std::max<std::uint64_t>(size_level_count - 1, 1);
}

// The most cells, over all halving rungs of a ladder (the rungs that merge cells of size level 0 by halved
// coordinates), for max_cells = 64 * block_count, when at most one continuing blob lies in each halving group:
// 8 * block_count for the first halving rung and block_count for each of the 17 after it.
std::uint64_t ComputeHalvingRungCells(std::uint64_t block_count) {
  constexpr std::uint64_t kCellsPerBlockOnFirstHalving = 8;
  constexpr std::uint64_t kLaterHalvingRungs = 17;
  return (kCellsPerBlockOnFirstHalving + kLaterHalvingRungs) * block_count;
}

// Items of each cell array of the ladder's rungs 1 and up, all rungs together: the larger of the floor 2 * max_cells
// and the bound below.
//
// Assumption: at most one continuing blob lies in each halving group of 2 x 2 x 2 coordinates on the halving rungs.
//   A grid with several blobs split by closed faces in one halving group can need more cells than the bound; then
//   BuildPressureLadder fails kOutOfMemory, the guarded failure, and never writes past an array. A provable bound for
//   every layout of blobs costs up to 18 * max_cells, which the run does not reserve.
// Bound: max(size_level_count - 1, 1) * max_cells + 25 * block_count, with max_cells = 64 * block_count.
// Sketch of the bound under the assumption, from BuildPressureLadder as built. Let N be max_cells, B the cell blocks,
//   S the size level count.
//   1 Every rung has at most as many cells as the cells of the rung below that continue, and rung 1 at most as many
//     as there are equations, so each rung has at most N cells.
//   2 The size level a rung merges is the largest size level among its continuing cells, and a rung that merges size
//     level L >= 1 turns every cell of size level L into one of size level L - 1 and keeps the others. So the largest
//     size level falls at each such rung, and there are at most S - 1 of them, rung 1 included. A ladder whose blobs
//     all have at most 32 cells has one rung, rung 1, which copies every cell: at most N cells, the 1 of the maximum.
//     A rung that halves coordinates comes after all of them (every continuing cell is then of size level 0) and
//     takes no size level; a ladder that starts with it has no rung that merges a size level.
//   3 A halving rung has one cell for each halved coordinate triple of its cells, when one blob continues in each
//     group (the assumption; a coarse cell is a pair of blob and merged id, so each further blob in a group adds
//     cells). The cells of size level 0, merged ones included, lie in at most B aligned blocks of 4 x 4 x 4 cells of
//     size level 0 (a block of any size level lies inside one of them), and a block holds 8 halved triples, so the
//     first halving rung has at most 8 * B cells. The next one halves again, and its cells are at most the aligned
//     blocks, B. Every later rung has at most as many cells as the one before, so at most B each. Coordinates are in
//     -(2^18 - 1)..2^18 - 1, so after 18 halvings every cell has coordinate -1 or 0 on each axis: at most 8 cells for
//     a blob, which has ended. That is at most 18 halving rungs: 8 * B + 17 * B = 25 * B cells.
//   4 Adding 2 and 3 gives the bound, N for each merging rung and 25 * B for the halving rungs.
//   The arrays of members and of the coarse cell of each cell hold, for each rung, one item for each cell of the rung
//   below: N for rung 0 and then the cells of every rung but the last, so N more than the cells.
//   Cost if wrong: more memory than needed for the ladder, or kOutOfMemory in BuildPressureLadder for a layout that
//   breaks the assumption.
std::uint64_t ComputeLadderCellItems(const BufferSizes& sizes) {
  constexpr std::uint64_t kReservedCellsPerCellPlace = 2;
  const std::uint64_t cell_count = sizes.max_cells;
  const std::uint64_t block_count = cell_count / kCellPlacesInBlock;
  const std::uint64_t bound_items =
      (ComputeMergingRungCount(sizes.size_level_count) * cell_count) + ComputeHalvingRungCells(block_count);
  return std::max(kReservedCellsPerCellPlace * cell_count, bound_items);
}

// Items of the member lists and of the coarse cell of each cell: the cells of the rungs plus the equations of rung 0.
// The cells of the rungs are ComputeLadderCellItems, so these are never below max_cells * 3. The
// corrections and the errors of one pass hold the same count: max_cells for rung 0, which has one cell for each
// equation, and the cells of the rungs above rung 0, sized by the same rule as the rung cells.
std::uint64_t ComputeLadderMemberItems(const BufferSizes& sizes) {
  return sizes.max_cells + ComputeLadderCellItems(sizes);
}

// Items of the ladder's connection weights and ends, all rungs together: the larger of the floor 2 * max_face_pieces
// and the bound of max_face_pieces for each merging rung (a rung has at most the connections
// of the rung below), 3 for each cell of a halving rung (its neighbours are the cells of a lattice of one size, so it
// has at most 3 connections to a higher cell, under the assumption of ComputeLadderCellItems), and max_face_pieces more
// for the weights of rung 0, which BuildPressureLadder keeps in the tail while it writes rung 1.
std::uint64_t ComputeLadderConnectionItems(const BufferSizes& sizes) {
  constexpr std::uint64_t kReservedConnectionsPerFacePiece = 2;
  constexpr std::uint64_t kConnectionsPerHalvingCell = 3;
  const std::uint64_t face_piece_count = sizes.max_face_pieces;
  const std::uint64_t block_count = sizes.max_cells / kCellPlacesInBlock;
  const std::uint64_t merging_rung_count = ComputeMergingRungCount(sizes.size_level_count);
  const std::uint64_t bound_items = ((merging_rung_count + 1) * face_piece_count)
      + (kConnectionsPerHalvingCell * ComputeHalvingRungCells(block_count));
  return std::max(kReservedConnectionsPerFacePiece * face_piece_count, bound_items);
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

// Whether `entry` is one of the two streamed entries with a given count.
bool IsStreamedGivenCountEntry(const MemoryEstimateEntry& entry) {
  return entry.name == kConnectionOffsetsEntryName || entry.name == kConnectionPairsEntryName;
}

// Whether the batched layout streams `entry` through the loaded piece: it is counted per cell, face or corner place and
// is not one of kWholeOnProcessorEntryNames, or it is the connection offsets or the connection pairs.
bool IsStreamedThroughLoadedPiece(const MemoryEstimateEntry& entry) {
  if (IsStreamedGivenCountEntry(entry)) {
    return true;
  }
  const bool is_counted_per_place = entry.counted_per == CountedPer::kCellPlace
      || entry.counted_per == CountedPer::kFacePlace || entry.counted_per == CountedPer::kCornerPlace;
  if (!is_counted_per_place) {
    return false;
  }
  const bool is_kept_whole =
      std::ranges::find(kWholeOnProcessorEntryNames, entry.name) != kWholeOnProcessorEntryNames.end();
  return !is_kept_whole;
}

// The items of the loaded piece's twin of a streamed entry with a given count, for `loaded_blocks` blocks: the
// one-piece formulas (max_cells + 1 offsets, 2 * max_face_pieces pairs) with max_cells = 64 * loaded_blocks and
// max_face_pieces = 240 * loaded_blocks.
std::uint64_t ComputeLoadedGivenCount(const MemoryEstimateEntry& entry, std::uint32_t loaded_blocks) {
  if (entry.name == kConnectionOffsetsEntryName) {
    return (std::uint64_t{loaded_blocks} * kCellPlacesInBlock) + 1;
  }
  return kPairItemsPerConnection * loaded_blocks * kFacePlacesInBlock;
}

// The places of the kind `counted_per` names in `loaded_blocks` blocks.
std::uint64_t ComputeLoadedPlaceCount(CountedPer counted_per, std::uint32_t loaded_blocks) {
  switch (counted_per) {
    case CountedPer::kFacePlace:
      return std::uint64_t{loaded_blocks} * kFacePlacesInBlock;
    case CountedPer::kCornerPlace:
      return std::uint64_t{loaded_blocks} * kCornerPlacesInBlock;
    case CountedPer::kCellBlock:
    case CountedPer::kCellPlace:
    case CountedPer::kParticle:
    case CountedPer::kGivenCount:
      break;
  }
  return std::uint64_t{loaded_blocks} * kCellPlacesInBlock;
}

// Splits the streamed entries of `limit_entries`, in place, for the batched layout: each becomes the entry in CPU
// memory at the limits, and its twin, an entry of the same name and bytes_each and copies at the loaded piece's places
// (kGivenCount) in the run's memory, is returned, in the same order.
std::vector<MemoryEstimateEntry>
SplitStreamedEntries(std::uint32_t loaded_blocks, std::vector<MemoryEstimateEntry>& limit_entries) {
  std::vector<MemoryEstimateEntry> loaded_entries;
  for (MemoryEstimateEntry& entry : limit_entries) {
    if (!IsStreamedThroughLoadedPiece(entry)) {
      continue;
    }
    MemoryEstimateEntry loaded_entry = entry;
    loaded_entry.given_count = IsStreamedGivenCountEntry(entry)
        ? ComputeLoadedGivenCount(entry, loaded_blocks)
        : ComputeLoadedPlaceCount(entry.counted_per, loaded_blocks);
    loaded_entry.counted_per = CountedPer::kGivenCount;
    loaded_entry.where = MemoryWhere::kRunOn;
    loaded_entries.push_back(loaded_entry);
    entry.where = MemoryWhere::kCpu;
  }
  return loaded_entries;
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

std::uint64_t ComputeOrderItemCount(const BufferSizes& sizes) {
  if (sizes.max_loaded_blocks == 0) {
    return std::max(sizes.max_face_pieces, sizes.max_blocking_material_faces);
  }
  const std::uint64_t loaded_item_count = std::uint64_t{sizes.max_loaded_blocks} * kOrderItemsPerLoadedBlock;
  return std::max(
      {loaded_item_count, std::uint64_t{sizes.max_cells}, std::uint64_t{sizes.max_blocking_material_faces}}
  );
}

std::vector<MemoryEstimateEntry> BuildPressureMemoryEstimate(const BufferSizes& sizes, RunOn run_on) {
  if (!CheckSizeLevelCount(sizes).has_value()) {
    return {};
  }
  constexpr CountedPer kCell = CountedPer::kCellPlace;
  constexpr CountedPer kFace = CountedPer::kFacePlace;
  constexpr CountedPer kCorner = CountedPer::kCornerPlace;
  constexpr std::uint32_t kDoubleBytes = kElementBytes<double>;
  constexpr std::uint32_t kIndexBytes = kElementBytes<std::uint32_t>;
  const std::uint64_t cell_count = sizes.max_cells;
  const std::uint64_t block_count = cell_count / kCellPlacesInBlock;
  const std::uint64_t face_piece_count = sizes.max_face_pieces;
  const std::uint64_t ladder_cell_items = ComputeLadderCellItems(sizes);
  const std::uint64_t ladder_member_items = ComputeLadderMemberItems(sizes);
  const std::uint64_t ladder_connection_items = ComputeLadderConnectionItems(sizes);
  const bool is_batched = sizes.max_loaded_blocks > 0;
  const std::uint64_t default_direct_solve_values_per_cell =
      is_batched ? kDefaultBatchedDirectSolveValuesPerCell : kDefaultDirectSolveValuesPerCell;
  const std::uint64_t direct_solve_values = sizes.max_direct_solve_values != 0
      ? std::uint64_t{sizes.max_direct_solve_values}
      : default_direct_solve_values_per_cell * cell_count;

  std::vector<MemoryEstimateEntry> estimate = {
      // The distance fields at the corners, then the one-material copies of corner distances, centre distances and
      // curvature records.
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
      WithCopies(
          BuildCountedEntry(
              "pressure: one-material distances at curvature points",
              kCell,
              kElementBytes<DistancesAtCurvaturePoints>
          ),
          sizes.max_boundary_materials
      ),
      // The cell liquid moments that the curvature records of one material read (32 bytes per cell place).
      WithCopies(
          BuildCountedEntry("pressure: one-material cell liquid moments", kCell, kElementBytes<CellLiquidMoments>),
          sizes.max_boundary_materials
      ),

      // The clipped geometry of cells and face pieces.
      BuildCountedEntry("pressure: cell geometry", kCell, kElementBytes<CellGeometry>),
      BuildCountedEntry("pressure: centre distance", kCell, kDoubleBytes),
      // One record for each cell place, the most any rule gives, so the records of the air cells beside liquid are in
      // it.
      BuildCountedEntry("pressure: distances at curvature points", kCell, kElementBytes<DistancesAtCurvaturePoints>),
      // The liquid of every read particle in each cell place, 32 bytes: the smoothed distance of the records reads it.
      BuildCountedEntry("pressure: cell liquid moments", kCell, kElementBytes<CellLiquidMoments>),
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

  // Equations, connections and the ladder's arrays that every run has.
  const std::vector<MemoryEstimateEntry> ladder_entries = {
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
      BuildGivenEntry("pressure: ladder member lists", ladder_member_items, kIndexBytes),
      BuildGivenEntry("pressure: ladder coarse cell of cell", ladder_member_items, kIndexBytes),
      BuildCountedEntry("pressure: ladder blob ends", kCell, kElementBytes<LadderBlobEnd>),
      BuildCountedEntry("pressure: ladder terminal cells", kCell, kIndexBytes),
      // The vectors of one pass down and up the ladder: the correction and the error of every cell of rung 0 (by
      // equation) and of every cell of the rungs above, whose count follows the rule of the rung cells.
      BuildGivenEntry("pressure: ladder corrections", ladder_member_items, kDoubleBytes),
      BuildGivenEntry("pressure: ladder errors", ladder_member_items, kDoubleBytes),
  };
  for (const MemoryEstimateEntry& entry : ladder_entries) {
    estimate.push_back(entry);
  }

  // The GPU half of the ladder, in the estimate only on the GPU: the connections of each rung listed by their high
  // end, the start of each cell's list (one more entry than cells for each rung, at most kMaxLadderRungs rungs), a
  // scratch of one entry for each face place or blocking-material face (the larger count, ComputeOrderItemCount) and
  // one more, for the flags and prefix sums of the compactions and of the material-only pairs, the table of the rungs
  // that the launches read and the one state of the ladder's launches, which every build and every pass reuses.
  if (run_on == RunOn::kGpu) {
    estimate.push_back(BuildGivenEntry("pressure: ladder high end lists", ladder_connection_items, kIndexBytes));
    estimate.push_back(
        BuildGivenEntry("pressure: ladder high end starts", ladder_cell_items + kMaxLadderRungs, kIndexBytes)
    );
    estimate.push_back(BuildGivenEntry("pressure: ladder scan", ComputeOrderItemCount(sizes) + 1, kIndexBytes));
    estimate.push_back(BuildGivenEntry("pressure: ladder rung table", kMaxLadderRungs, kElementBytes<LadderRung>));
    estimate.push_back(BuildGivenEntry("pressure: ladder launch state", 1, kLadderLaunchStateBytes));
  }

  // The direct solves, the blobs, block sums, air pockets, free solids, the progress record and the working buffers.
  const std::vector<MemoryEstimateEntry> later_entries = {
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
  };
  for (const MemoryEstimateEntry& entry : later_entries) {
    estimate.push_back(entry);
  }

  // The blocking-material faces, as design 05's memory table names the parts. Per face: the input face
  // (sizeof(BlockingMaterialFace)); "g and velocity per pressure", the coefficients of the face (16 bytes); the
  // "per-equation material lists", for each of the two ends the equation index (4 bytes) and the flow imbalance the
  // face adds to that end before the pressure (8 bytes), 2 x 12 bytes; the "ladder pairs", the two ends of the pair
  // (2 x 4 bytes) and its weight (8 bytes), 16 bytes. In all sizeof(BlockingMaterialFace) + 16 + 2 x 12 + 16 bytes.
  // The velocity after the pressure is not here: it is the step's SolvedArrays span.
  const bool has_material_faces = sizes.max_blocking_material_faces != 0;
  if (has_material_faces) {
    const std::uint64_t material_face_count = sizes.max_blocking_material_faces;
    estimate.push_back(
        BuildGivenEntry("pressure: blocking material faces", material_face_count, kElementBytes<BlockingMaterialFace>)
    );
    estimate.push_back(BuildGivenEntry(
        "pressure: blocking material face coefficients",
        material_face_count,
        kElementBytes<ConnectionCoefficients>
    ));
    estimate.push_back(WithCopies(
        BuildGivenEntry("pressure: blocking material list end equations", material_face_count, kIndexBytes),
        kEndsOfMaterialFace
    ));
    estimate.push_back(WithCopies(
        BuildGivenEntry("pressure: blocking material list end flows", material_face_count, kDoubleBytes),
        kEndsOfMaterialFace
    ));
    estimate.push_back(WithCopies(
        BuildGivenEntry("pressure: blocking material ladder pair ends", material_face_count, kIndexBytes),
        kEndsOfMaterialFace
    ));
    estimate.push_back(
        BuildGivenEntry("pressure: blocking material ladder pair weights", material_face_count, kDoubleBytes)
    );
    // GPU only: the scratch that ComputeBlockingMaterialVelocities writes the velocity after the pressure of each face
    // into before reading it back, so that no call allocates.
    if (run_on == RunOn::kGpu) {
      estimate.push_back(
          BuildGivenEntry("pressure: blocking material velocity scratch", material_face_count, kDoubleBytes)
      );
    }
  }

  // The sealed gas blobs: per blob, the input blob and "D, r, blob sum" (three doubles: the divisor of the
  // elimination, the right side of the blob equation, the blob's sum of connection weight times pressure):
  // sizeof(SealedGasBlob) + 24 bytes for each blob. Then the blob of each connection, one index per face place. The
  // sealed gas pressure is not here: it is the step's SolvedArrays span.
  const bool has_sealed_gas = sizes.max_sealed_gas_blobs != 0;
  if (has_sealed_gas) {
    const std::uint64_t gas_blob_count = sizes.max_sealed_gas_blobs;
    estimate.push_back(BuildGivenEntry("pressure: sealed gas blobs", gas_blob_count, kElementBytes<SealedGasBlob>));
    estimate.push_back(BuildGivenEntry("pressure: sealed gas divisors", gas_blob_count, kDoubleBytes));
    estimate.push_back(BuildGivenEntry("pressure: sealed gas right sides", gas_blob_count, kDoubleBytes));
    estimate.push_back(BuildGivenEntry("pressure: sealed gas blob sums", gas_blob_count, kDoubleBytes));
    estimate.push_back(BuildCountedEntry("pressure: blob of connection", kFace, kIndexBytes));
  }

  // The scalars of the solve loop and the state of the solve pieces' launches, then the free solids' arrays and the
  // record of the check's free solid term, in the estimate only on the GPU. The arrays follow
  // BufferSizes::max_free_solids and max_free_solid_pushes: the pushes and the indexes of the pushes by equation, the
  // groups of the push sums (at most one for each push), the partials of the groups (six entries each), the velocity
  // changes of the solids and the copy of the motion of the solids before the pressure (six doubles for each solid,
  // which the forms of the equations read there).
  if (run_on == RunOn::kGpu) {
    const std::uint64_t push_limit = sizes.max_free_solid_pushes;
    const std::uint64_t solid_limit = sizes.max_free_solids;
    estimate.push_back(BuildGivenEntry("pressure: solve scalars", 1, kSolveScalarsBytes));
    estimate.push_back(BuildGivenEntry("pressure: solve launch state", 1, kSolveLaunchStateBytes));
    estimate.push_back(BuildGivenEntry("pressure: free solids: pushes", push_limit, kElementBytes<FreeSolidPush>));
    estimate.push_back(BuildGivenEntry("pressure: free solids: push starts", cell_count + 1, kIndexBytes));
    estimate.push_back(BuildGivenEntry("pressure: free solids: push order", push_limit, kIndexBytes));
    estimate.push_back(BuildGivenEntry("pressure: free solids: group first push", push_limit + 1, kIndexBytes));
    estimate.push_back(BuildGivenEntry("pressure: free solids: first group", solid_limit + 1, kIndexBytes));
    estimate.push_back(
        BuildGivenEntry("pressure: free solids: group partials", kEntriesOfPush * push_limit, kDoubleBytes)
    );
    estimate.push_back(BuildGivenEntry("pressure: free solids: velocity changes", solid_limit, kFreeSolidSumBytes));
    estimate.push_back(
        BuildGivenEntry("pressure: free solids: motion before pressure", kEntriesOfPush * solid_limit, kDoubleBytes)
    );
    estimate.push_back(BuildGivenEntry("pressure: free solids: term record", 1, kProgressRecordBytes));
  }

  // One entry each for the two sets of working buffers, as base writes them: bytes_each 1, the whole size as the item
  // count, so the two round once each.
  estimate.push_back(BuildGivenEntry("pressure: sum buffers", ComputeSumBytes(run_on, block_count), 1));
  estimate.push_back(
      BuildGivenEntry("pressure: order buffers", ComputeOrderBytes(run_on, ComputeOrderItemCount(sizes)), 1)
  );
  if (!is_batched) {
    return estimate;
  }

  // The batched layout: the streamed entries are in CPU memory at the limits and again, at the loaded piece's places,
  // in the run's memory; then the entries of the solve batches. Their kept_for is the buffers' (BuildSolveBatches'
  // entries say kWholeRun, but the batches live inside PressureBuffers, which a rejected try discards), so they are
  // relabelled here and BuildSolveBatchesMemoryEstimate stays as the viscosity and gas solves use it. No sum changes.
  const std::vector<MemoryEstimateEntry> loaded_entries = SplitStreamedEntries(sizes.max_loaded_blocks, estimate);
  // The two arrays of the batched labels, in CPU memory, after the one-piece entries and before the twins. They are
  // added after the split, so that the split does not take the final labels, counted per cell place, for a streamed
  // entry.
  const std::uint64_t loaded_cell_count = std::uint64_t{sizes.max_loaded_blocks} * kCellPlacesInBlock;
  MemoryEstimateEntry final_labels_entry = BuildCountedEntry("pressure: final labels", kCell, kIndexBytes);
  final_labels_entry.where = MemoryWhere::kCpu;
  MemoryEstimateEntry label_joins_entry =
      BuildGivenEntry("pressure: label joins", loaded_cell_count, kElementBytes<LabelJoin>);
  label_joins_entry.where = MemoryWhere::kCpu;
  estimate.push_back(final_labels_entry);
  estimate.push_back(label_joins_entry);
  for (const MemoryEstimateEntry& entry : loaded_entries) {
    estimate.push_back(entry);
  }
  for (MemoryEstimateEntry entry :
       BuildSolveBatchesMemoryEstimate(run_on, static_cast<std::uint32_t>(block_count), sizes.max_loaded_blocks)) {
    entry.kept_for = KeptFor::kOneStepTry;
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

std::expected<MemoryEstimateEntry, PressureFailure> BuildPressureStackEstimate(RunOn run_on) {
  MemoryEstimateEntry entry = {
      .name = "pressure: GPU stack of the pressure functions",
      .counted_per = CountedPer::kGivenCount,
      .given_count = 0,
      .bytes_each = 0,
      .copies = 1,
      .kept_for = KeptFor::kWholeRun,
      .where = MemoryWhere::kDriverStack,
  };
  if (run_on == RunOn::kCpu) {
    return entry;
  }
  if (!CheckCanRunOn(run_on).has_value()) {
    return std::unexpected(PressureFailure{.error = PressureError::kRunOnCallFailed});
  }
#if defined(FLUIDITY_HAS_GPU)
  std::uint64_t resident_threads = 0;
  if (ComputePressureResidentThreadsOnGpu(&resident_threads) != RunOnCallStatus::kDone) {
    return std::unexpected(PressureFailure{.error = PressureError::kRunOnCallFailed});
  }
  entry.given_count = resident_threads;
  entry.bytes_each = static_cast<std::uint32_t>(kPressureStackBytes);
  return entry;
#else
  // Without GPU code CheckCanRunOn never accepts the GPU, so no caller reaches this.
  return std::unexpected(PressureFailure{.error = PressureError::kRunOnCallFailed});
#endif
}

}  // namespace fluidity::pressure
