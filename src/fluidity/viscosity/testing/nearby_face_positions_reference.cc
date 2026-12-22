#include "fluidity/viscosity/testing/nearby_face_positions_reference.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include "fluidity/base/axis.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/nearby_face_weights.h"
#include "fluidity/grid/testing/grid_support.h"

namespace fluidity::viscosity {

namespace {

// The width of a cell of `size_level` in units of the last size level: 2^(last size level - size_level).
std::int64_t ComputeWidthInUnits(int size_level, int size_level_count) {
  const auto halving_count = static_cast<unsigned>(size_level_count - 1 - size_level);
  return static_cast<std::int64_t>(std::uint64_t{1} << halving_count);
}

// The centre of a face piece in half units from the frame's origin: twice its low corner on its own axis, twice its
// low corner plus its width across it.
std::array<std::int64_t, 3> ComputeDoubledCentre(const grid::GeometricFacePiece& piece, int size_level_count) {
  const std::int64_t width = ComputeWidthInUnits(static_cast<int>(piece.size_level), size_level_count);
  const std::array<std::int64_t, 3> high_place = {
      piece.cell_high_coord.x,
      piece.cell_high_coord.y,
      piece.cell_high_coord.z,
  };
  std::array<std::int64_t, 3> doubled_centre{};
  for (std::size_t index = 0; index < 3; ++index) {
    const bool is_along_axis = index == static_cast<std::size_t>(piece.axis);
    doubled_centre[index] = (2 * high_place[index] * width) + (is_along_axis ? 0 : width);
  }
  return doubled_centre;
}

bool ComputeIsSameCell(const std::optional<grid::CellId>& side_cell, grid::CellId cell) {
  return side_cell.has_value() && side_cell->value == cell.value;
}

}  // namespace

std::vector<NearbyFacePositionReference> BuildNearbyFacePositionsReference(
    const grid::GeometricGrid& checker,
    const grid::GridTables& tables,
    grid::CellId cell,
    Axis axis,
    NearbyFaceRule rule
) {
  const std::vector<grid::CellId>& active_cells = checker.ActiveCells();
  const bool is_cell_active = std::ranges::any_of(active_cells, [cell](grid::CellId active_cell) {
    return active_cell.value == cell.value;
  });
  if (!is_cell_active) {
    ADD_FAILURE() << "BuildNearbyFacePositionsReference needs an active cell";
    return {};
  }
  if (rule.size_level_reach < 0 || rule.size_level_reach > 2) {
    ADD_FAILURE() << "BuildNearbyFacePositionsReference needs a size level reach of 0, 1 or 2";
    return {};
  }
  const int size_level_count = tables.frame.size_level_count;
  const int cell_size_level = static_cast<int>(grid::ToSizeLevel(cell));
  const grid::UnitBox cell_box = grid::ToUnitBox(cell, size_level_count);
  std::vector<grid::CellId> near_cells = checker.TouchingCells(cell);
  near_cells.push_back(cell);
  const std::int64_t lowest_offset = rule.window_low_end == WindowLowEnd::kClosed ? -12 : -11;

  std::vector<NearbyFacePositionReference> candidates;
  for (const grid::GeometricFacePiece& piece : checker.FacePieces()) {
    if (piece.axis != axis) {
      continue;
    }
    const bool belongs_to_near_cell = std::ranges::any_of(near_cells, [&piece](grid::CellId near_cell) {
      return ComputeIsSameCell(piece.cell_low, near_cell) || ComputeIsSameCell(piece.cell_high, near_cell);
    });
    const int size_level_difference = static_cast<int>(piece.size_level) - cell_size_level;
    if (!belongs_to_near_cell || std::abs(size_level_difference) > rule.size_level_reach) {
      continue;
    }
    // Offset in eighths = 8 (x_f - x_p) / h with both centres in half units: 4 (doubled difference) / h in units.
    const std::array<std::int64_t, 3> doubled_centre = ComputeDoubledCentre(piece, size_level_count);
    std::array<std::int64_t, 3> offset_in_eighths{};
    bool is_in_window = true;
    for (std::size_t index = 0; index < 3; ++index) {
      const std::int64_t doubled_cell_centre = (2 * cell_box.low[index]) + cell_box.width;
      const std::int64_t four_differences = 4 * (doubled_centre[index] - doubled_cell_centre);
      if (four_differences % cell_box.width != 0) {
        ADD_FAILURE() << "an offset of face piece " << piece.id.value << " is no whole number of eighths";
        is_in_window = false;
        break;
      }
      offset_in_eighths[index] = four_differences / cell_box.width;
      is_in_window = is_in_window && lowest_offset <= offset_in_eighths[index] && offset_in_eighths[index] <= 12;
    }
    if (!is_in_window) {
      continue;
    }
    const grid::FacePlaceIndex face_place = grid::FindFacePlace(tables, piece.id);
    if (face_place.value == grid::kNoIndex) {
      ADD_FAILURE() << "face piece " << piece.id.value << " has no place in the tables";
      continue;
    }
    candidates.push_back({
        .face_piece = piece.id,
        .face_place = face_place,
        .offset_in_eighths = offset_in_eighths,
        .squared_offset_in_eighths = (offset_in_eighths[0] * offset_in_eighths[0])
            + (offset_in_eighths[1] * offset_in_eighths[1]) + (offset_in_eighths[2] * offset_in_eighths[2]),
        .size_level_difference = size_level_difference,
    });
  }
  std::ranges::sort(
      candidates,
      [](const NearbyFacePositionReference& first, const NearbyFacePositionReference& second) {
        if (first.squared_offset_in_eighths != second.squared_offset_in_eighths) {
          return first.squared_offset_in_eighths < second.squared_offset_in_eighths;
        }
        return first.face_place.value < second.face_place.value;
      }
  );
  return candidates;
}

std::optional<std::string> FindNearbyFaceListDifference(
    const grid::NearbyFaceList& list,
    const std::vector<NearbyFacePositionReference>& reference
) {
  std::vector<std::uint32_t> listed_places(static_cast<std::size_t>(list.count));
  for (int entry = 0; entry < list.count; ++entry) {
    listed_places[static_cast<std::size_t>(entry)] = list.faces[entry].value;
  }
  std::vector<std::uint32_t> reference_places(reference.size());
  for (std::size_t entry = 0; entry < reference.size(); ++entry) {
    reference_places[entry] = reference[entry].face_place.value;
  }
  std::ranges::sort(listed_places);
  std::ranges::sort(reference_places);
  if (listed_places == reference_places) {
    return std::nullopt;
  }
  std::ostringstream message;
  message << "list " << listed_places.size() << " faces, reference " << reference_places.size() << " faces;";
  for (const std::uint32_t place : listed_places) {
    if (!std::ranges::binary_search(reference_places, place)) {
      message << " only in the list: place " << place << ";";
    }
  }
  for (const NearbyFacePositionReference& candidate : reference) {
    if (!std::ranges::binary_search(listed_places, candidate.face_place.value)) {
      message << " only in the reference: place " << candidate.face_place.value << " offset ("
              << candidate.offset_in_eighths[0] << ", " << candidate.offset_in_eighths[1] << ", "
              << candidate.offset_in_eighths[2] << ");";
    }
  }
  return message.str();
}

}  // namespace fluidity::viscosity
