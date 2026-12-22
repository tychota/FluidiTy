#include "fluidity/viscosity/testing/rate_point_sets_reference.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <memory>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

#include "fluidity/base/axis.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/viscosity_geometry.h"
#include "fluidity/viscosity/deformation_rate.h"

namespace fluidity::viscosity {

namespace {

constexpr std::array<Axis, 3> kAxes = {Axis::kX, Axis::kY, Axis::kZ};

// Two axes as indexes of kAxes, first before second.
struct AxisPair {
  std::size_t first_index = 0;
  std::size_t second_index = 0;
};

// The three axis pairs: XY, XZ, YZ.
constexpr std::array<AxisPair, 3> kAxisPairs = {
    AxisPair{.first_index = 0, .second_index = 1},
    AxisPair{.first_index = 0, .second_index = 2},
    AxisPair{.first_index = 1, .second_index = 2},
};

constexpr unsigned kQuarterCount = 4;

// The side of a quarter on its first axis, 0 low and 1 high, and on its second axis: quarter = first + 2 second.
unsigned ComputeFirstSide(unsigned quarter) {
  return quarter % 2U;
}

unsigned ComputeSecondSide(unsigned quarter) {
  return quarter / 2U;
}

// Whether bit `index` of `value` is set.
bool ComputeIsBitSet(unsigned value, std::size_t index) {
  return ((value >> index) & 1U) == 1U;
}

// The volume of the liquid of the cell at its quarter `quarter` of the axis pair: the two cell eighths whose bit on
// each of the two axes (bit 0 x, bit 1 y, bit 2 z) is the quarter's high or low side.
double ComputeQuarterVolume(const pressure::CellEighthGeometry& cell_eighths, const AxisPair& pair, unsigned quarter) {
  double volume = 0;
  for (unsigned eighth = 0; eighth < 8; ++eighth) {
    const bool is_in_first_side = ComputeIsBitSet(eighth, pair.first_index) == (ComputeFirstSide(quarter) == 1U);
    const bool is_in_second_side = ComputeIsBitSet(eighth, pair.second_index) == (ComputeSecondSide(quarter) == 1U);
    if (is_in_first_side && is_in_second_side) {
      volume += cell_eighths.filled_volume_in_cell_eighth[eighth];
    }
  }
  return volume;
}

}  // namespace

// The cells around one edge of a cell, found from the boxes of the grid.
//
// Method: the four boxes of the cell's width that meet at the edge, the cell's own and the three across it on the two
//   axes of the pair, each probed at its low corner plus half a unit of the last size level, which lies inside
//   whatever cell holds the box's low corner. A box with no cell is outside the grid and is left out. A box whose cell
//   has another size level than the cell's is a size change.
struct EdgeCells {
  // The cells of the same size at the edge, the cell itself first, with the index of each one's quarter at the edge.
  std::array<grid::CellId, kQuarterCount> cells{};
  std::array<unsigned, kQuarterCount> quarters{};
  std::size_t count = 0;
  bool is_one_size = true;  // False when a box is held by a cell of another size level.
};

// What BuildRatePointGeometry's geometry remembers: for each cell place the 12 edges (3 axis pairs times 4 quarters),
// once found, and whether the cell is crossed by a solid (-1 not yet asked, else 0 or 1).
struct RatePointLookupCache {
  std::vector<std::optional<EdgeCells>> edge_cells_by_place_pair_quarter;
  std::vector<std::int8_t> crossed_by_place;
};

namespace {

// The active cell that holds the low corner of the box of whole units `low` (inside it, by half a unit).
std::optional<grid::CellId>
FindCellAtBoxCorner(const RatePointGeometry& geometry, const std::array<std::int64_t, 3>& low) {
  const grid::GridFrame& frame = geometry.tables->frame;
  const double unit_width = grid::ComputeCellWidth(frame, static_cast<grid::SizeLevel>(frame.size_level_count - 1));
  const Vec3 probe = {
      .x = frame.origin.x + ((static_cast<double>(low[0]) + 0.5) * unit_width),
      .y = frame.origin.y + ((static_cast<double>(low[1]) + 0.5) * unit_width),
      .z = frame.origin.z + ((static_cast<double>(low[2]) + 0.5) * unit_width),
  };
  return geometry.checker->ContainingCell(probe);
}

EdgeCells FindEdgeCells(const RatePointGeometry& geometry, grid::CellId cell, const AxisPair& pair, unsigned quarter) {
  const grid::UnitBox box = grid::ToUnitBox(cell, geometry.tables->frame.size_level_count);
  const unsigned first_side = ComputeFirstSide(quarter);
  const unsigned second_side = ComputeSecondSide(quarter);
  const std::int64_t first_step = first_side == 1U ? box.width : -box.width;
  const std::int64_t second_step = second_side == 1U ? box.width : -box.width;
  EdgeCells edge_cells;
  edge_cells.cells[0] = cell;
  edge_cells.quarters[0] = quarter;
  edge_cells.count = 1;
  for (unsigned shift = 1; shift < 4; ++shift) {
    const bool is_first_shifted = ComputeFirstSide(shift) == 1U;
    const bool is_second_shifted = ComputeSecondSide(shift) == 1U;
    std::array<std::int64_t, 3> low = box.low;
    low[pair.first_index] += is_first_shifted ? first_step : 0;
    low[pair.second_index] += is_second_shifted ? second_step : 0;
    const std::optional<grid::CellId> found = FindCellAtBoxCorner(geometry, low);
    if (!found.has_value()) {
      continue;
    }
    if (grid::ToSizeLevel(*found) != grid::ToSizeLevel(cell)) {
      edge_cells.is_one_size = false;
      continue;
    }
    // Across the cell on an axis the shared edge is on the other side of the neighbour.
    const unsigned found_first_side = is_first_shifted ? 1U - first_side : first_side;
    const unsigned found_second_side = is_second_shifted ? 1U - second_side : second_side;
    edge_cells.cells[edge_cells.count] = *found;
    edge_cells.quarters[edge_cells.count] = found_first_side + (2U * found_second_side);
    ++edge_cells.count;
  }
  return edge_cells;
}

auto ToSortKey(const RatePointReference& point) {
  return std::make_tuple(
      point.cell.value,
      static_cast<int>(point.kind),
      static_cast<int>(point.first_axis),
      static_cast<int>(point.second_axis),
      static_cast<int>(point.quarters)
  );
}

bool ComputeIsBeforeInList(const RatePointReference& first, const RatePointReference& second) {
  return ToSortKey(first) < ToSortKey(second);
}

const char* ToKindName(RatePointKind kind) {
  switch (kind) {
    case RatePointKind::kStretch:
      return "kStretch";
    case RatePointKind::kEdgeShear:
      return "kEdgeShear";
    case RatePointKind::kFittedShear:
      break;
  }
  return "kFittedShear";
}

std::string ToMessage(const RatePointReference& point) {
  std::ostringstream text;
  text << ToKindName(point.kind) << " axes " << static_cast<int>(point.first_axis) << " "
       << static_cast<int>(point.second_axis) << " cell " << point.cell.value << " quarters "
       << static_cast<int>(point.quarters);
  return text.str();
}

}  // namespace

RatePointGeometry BuildRatePointGeometry(
    const grid::GeometricGrid& checker,
    const grid::GridTables& tables,
    std::span<const pressure::CellGeometry> cells,
    std::span<const pressure::FacePieceGeometry> face_pieces,
    std::span<const pressure::CellEighthGeometry> cell_eighths,
    std::span<const double> cell_viscosity
) {
  RatePointGeometry geometry = {
      .checker = &checker,
      .tables = &tables,
      .cells = cells,
      .face_pieces = face_pieces,
      .cell_eighths = cell_eighths,
      .cell_viscosity = cell_viscosity,
      .face_pieces_of_cell = {},
      .lookups = std::make_shared<RatePointLookupCache>(),
  };
  geometry.lookups->edge_cells_by_place_pair_quarter.resize(cells.size() * kAxisPairs.size() * kQuarterCount);
  geometry.lookups->crossed_by_place.assign(cells.size(), -1);
  const std::vector<grid::GeometricFacePiece>& pieces = checker.FacePieces();
  for (std::size_t index = 0; index < pieces.size(); ++index) {
    const auto piece_index = static_cast<std::uint32_t>(index);
    const std::optional<grid::CellId> cell_low = pieces[index].cell_low;
    const std::optional<grid::CellId> cell_high = pieces[index].cell_high;
    if (cell_low.has_value()) {
      geometry.face_pieces_of_cell[cell_low->value].push_back(piece_index);
    }
    if (cell_high.has_value()) {
      geometry.face_pieces_of_cell[cell_high->value].push_back(piece_index);
    }
  }
  return geometry;
}

bool ComputeIsCellCrossedBySolid(const RatePointGeometry& geometry, grid::CellId cell) {
  const grid::CellPlaceIndex place = grid::FindCellPlace(*geometry.tables, cell);
  if (!grid::ComputeIsActiveCellPlace(*geometry.tables, place)) {
    ADD_FAILURE() << "ComputeIsCellCrossedBySolid needs an active cell";
    return false;
  }
  const auto is_crossed_share = [](double share) {
    return share > kSolidPlaneTolerance && share < 1.0 - kSolidPlaneTolerance;
  };
  const double cell_width = grid::ComputeCellWidth(geometry.tables->frame, grid::ToSizeLevel(cell));
  const double cell_volume = cell_width * cell_width * cell_width;
  if (is_crossed_share(geometry.cells[place.value].open_volume / cell_volume)) {
    return true;
  }
  const auto pieces_of_cell = geometry.face_pieces_of_cell.find(cell.value);
  if (pieces_of_cell == geometry.face_pieces_of_cell.end()) {
    return false;
  }
  const std::vector<grid::GeometricFacePiece>& pieces = geometry.checker->FacePieces();
  return std::ranges::any_of(pieces_of_cell->second, [&](std::uint32_t piece_index) {
    const grid::GeometricFacePiece& piece = pieces[piece_index];
    const grid::FacePlaceIndex face_place = grid::FindFacePlace(*geometry.tables, piece.id);
    return is_crossed_share(geometry.face_pieces[face_place.value].open_area / piece.area);
  });
}

// NOLINTBEGIN(readability-function-cognitive-complexity)
// clang-tidy: the loops over cells, axis pairs and quarters are the definition, written out in that order.
std::vector<RatePointReference> BuildRatePointSetsReference(const RatePointGeometry& geometry, RatePointRule rule) {
  return BuildRatePointSetsReferenceWithoutEdges(geometry, rule, EdgeWithoutPairAnswer());
}

std::vector<RatePointReference> BuildRatePointSetsReferenceWithoutEdges(
    const RatePointGeometry& geometry,
    RatePointRule rule,
    const EdgeWithoutPairAnswer& is_edge_without_pair
) {
  std::vector<RatePointReference> points;
  RatePointLookupCache& lookups = *geometry.lookups;
  const auto is_crossed = [&](grid::CellId cell, std::size_t place) {
    if (lookups.crossed_by_place[place] < 0) {
      lookups.crossed_by_place[place] = static_cast<std::int8_t>(ComputeIsCellCrossedBySolid(geometry, cell) ? 1 : 0);
    }
    return lookups.crossed_by_place[place] == 1;
  };
  for (const grid::CellId cell : geometry.checker->ActiveCells()) {
    const std::size_t place = grid::FindCellPlace(*geometry.tables, cell).value;
    if (place >= geometry.cells.size()) {
      ADD_FAILURE() << "cell " << cell.value << " has no place in the tables";
      continue;
    }
    // Stretch points: one per axis for a cell that holds liquid.
    if (geometry.cells[place].filled_volume > 0 || rule.stretch_for_empty_cells) {
      for (const Axis axis : kAxes) {
        points.push_back({.kind = RatePointKind::kStretch, .first_axis = axis, .second_axis = axis, .cell = cell});
      }
    }
    // Shear points: each axis pair, each of the cell's four quarters, wet or not: the cell with the lowest CellId at an
    // edge owns it, whatever it holds there.
    for (std::size_t pair_index = 0; pair_index < kAxisPairs.size(); ++pair_index) {
      const AxisPair& pair = kAxisPairs[pair_index];
      std::uint8_t fitted_quarters = 0;
      double fitted_volume = 0;
      for (unsigned quarter = 0; quarter < kQuarterCount; ++quarter) {
        const double quarter_volume = ComputeQuarterVolume(geometry.cell_eighths[place], pair, quarter);
        std::optional<EdgeCells>& found_edge_cells =
            lookups.edge_cells_by_place_pair_quarter
                [(((place * kAxisPairs.size()) + pair_index) * kQuarterCount) + quarter];
        if (!found_edge_cells.has_value()) {
          found_edge_cells = FindEdgeCells(geometry, cell, pair, quarter);
        }
        const EdgeCells& edge_cells = *found_edge_cells;
        bool is_crossed_at_edge = false;
        std::array<double, kQuarterCount> volumes{};
        std::array<double, kQuarterCount> viscosities{};
        std::uint64_t lowest_cell_at_edge = rule.edge_owned_by_lowest_wet_cell ? ~std::uint64_t{0} : cell.value;
        for (std::size_t entry_index = 0; entry_index < edge_cells.count; ++entry_index) {
          const grid::CellId edge_cell = edge_cells.cells[entry_index];
          const std::size_t edge_place = grid::FindCellPlace(*geometry.tables, edge_cell).value;
          volumes[entry_index] =
              ComputeQuarterVolume(geometry.cell_eighths[edge_place], pair, edge_cells.quarters[entry_index]);
          viscosities[entry_index] = geometry.cell_viscosity[edge_place];
          if (!rule.edge_owned_by_lowest_wet_cell || volumes[entry_index] > 0) {
            lowest_cell_at_edge = std::min(lowest_cell_at_edge, edge_cell.value);
          }
          is_crossed_at_edge = is_crossed_at_edge || is_crossed(edge_cell, edge_place);
        }
        const bool is_edge_point = (edge_cells.is_one_size || rule.edge_across_size_change)
            && (!is_crossed_at_edge || rule.edge_beside_crossed_cell);
        if (!is_edge_point) {
          if (quarter_volume > 0) {
            fitted_quarters = static_cast<std::uint8_t>(fitted_quarters | (1U << quarter));
            fitted_volume += quarter_volume;
          }
          continue;
        }
        if (lowest_cell_at_edge != cell.value) {
          continue;  // Another cell builds this edge.
        }
        const double weight = ComputeShearWeight(volumes.data(), viscosities.data());
        if (weight > 0 || rule.point_of_zero_weight) {
          const RatePointReference edge_point = {
              .kind = RatePointKind::kEdgeShear,
              .first_axis = kAxes[pair.first_index],
              .second_axis = kAxes[pair.second_index],
              .cell = cell,
              .quarters = static_cast<std::uint8_t>(1U << quarter),
          };
          // An edge with a derivative that has no face pair makes no rate point.
          if (!is_edge_without_pair || !is_edge_without_pair(edge_point)) {
            points.push_back(edge_point);
          }
        }
      }
      const double fitted_weight = 4.0 * geometry.cell_viscosity[place] * fitted_volume;
      if (fitted_quarters != 0 && (fitted_weight > 0 || rule.point_of_zero_weight)) {
        points.push_back({
            .kind = RatePointKind::kFittedShear,
            .first_axis = kAxes[pair.first_index],
            .second_axis = kAxes[pair.second_index],
            .cell = cell,
            .quarters = fitted_quarters,
        });
      }
    }
  }
  std::ranges::sort(points, ComputeIsBeforeInList);
  return points;
}
// NOLINTEND(readability-function-cognitive-complexity)

std::optional<std::string> FindRatePointSetDifference(
    const std::vector<RatePointReference>& list,
    const std::vector<RatePointReference>& reference
) {
  std::vector<RatePointReference> sorted_list = list;
  std::vector<RatePointReference> sorted_reference = reference;
  std::ranges::sort(sorted_list, ComputeIsBeforeInList);
  std::ranges::sort(sorted_reference, ComputeIsBeforeInList);
  std::vector<RatePointReference> only_in_list;
  std::vector<RatePointReference> only_in_reference;
  std::ranges::set_difference(sorted_list, sorted_reference, std::back_inserter(only_in_list), ComputeIsBeforeInList);
  std::ranges::set_difference(
      sorted_reference,
      sorted_list,
      std::back_inserter(only_in_reference),
      ComputeIsBeforeInList
  );
  if (only_in_list.empty() && only_in_reference.empty()) {
    return std::nullopt;
  }
  std::ostringstream message;
  message << "list " << list.size() << " points, reference " << reference.size() << " points;";
  for (const RatePointReference& point : only_in_list) {
    message << " only in the list: " << ToMessage(point) << ";";
  }
  for (const RatePointReference& point : only_in_reference) {
    message << " only in the reference: " << ToMessage(point) << ";";
  }
  return message.str();
}

}  // namespace fluidity::viscosity
