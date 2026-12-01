#include "fluidity/transfer/testing/fill_sources_reference.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "fluidity/base/axis.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"

namespace fluidity::transfer {
namespace {

// A face centre as whole numbers of half widths of the smallest cells of the grid, world axes.
struct CentreInHalfWidths {
  std::array<std::int64_t, 3> along_axis;
};

// The size level of the block of a face place.
int ComputeFaceSizeLevel(const grid::GridTables& tables, grid::FacePlaceIndex face) {
  return static_cast<int>(grid::ToSizeLevel(tables, grid::ToCellBlockIndex(face)));
}

// Gives the centre of a face piece as whole numbers of half widths of the smallest cells.
//
// A face centre lies a whole or half number of widths of its own size level from the origin (grid_tables.h). Reading
// that number back from the double position is safe: the position is within 1e-15 of it relative, far from the next
// half number. Then the number is scaled by the power of two that turns half widths of the face's own size level into
// half widths of the smallest cells, which is exact in 64 bits (coordinates below 2^19, size levels below 16).
CentreInHalfWidths ComputeCentreInHalfWidths(const grid::GridTables& tables, grid::FacePlaceIndex face) {
  const Vec3 position = grid::ComputeFacePosition(tables, face);
  const int face_size_level = ComputeFaceSizeLevel(tables, face);
  const double face_cell_width = grid::ComputeCellWidth(tables.frame, static_cast<grid::SizeLevel>(face_size_level));
  const int smallest_size_level = static_cast<int>(tables.frame.size_level_count) - 1;
  const std::int64_t scale_to_smallest = std::int64_t{1} << (smallest_size_level - face_size_level);
  const auto to_half_widths = [&](double position_along_axis, double origin_along_axis) {
    const double half_widths = 2.0 * (position_along_axis - origin_along_axis) / face_cell_width;
    return static_cast<std::int64_t>(std::llround(half_widths)) * scale_to_smallest;
  };
  return {
      .along_axis = {
          to_half_widths(position.x, tables.frame.origin.x),
          to_half_widths(position.y, tables.frame.origin.y),
          to_half_widths(position.z, tables.frame.origin.z),
      },
  };
}

bool ComputeIsFacePiece(const grid::GridTables& tables, grid::FacePlaceIndex face) {
  const std::size_t face_place_count = std::size_t{tables.block_count} * grid::kFacePlacesPerBlock;
  if (face.value >= face_place_count) {
    return false;
  }
  return tables.face_piece_kinds[face.value] != grid::FacePieceKind::kNotAPiece;
}

bool ComputeIsFactsComplete(const grid::GridTables& tables, const SnapshotFacts& facts) {
  const std::size_t face_place_count = std::size_t{tables.block_count} * grid::kFacePlacesPerBlock;
  return facts.is_source.size() == face_place_count && facts.outside_solid.size() == face_place_count
      && facts.side.size() == face_place_count;
}

std::string BuildFaceDescription(const SourceFace& source_face) {
  return "face " + std::to_string(source_face.face.value) + " at offset {"
      + std::to_string(source_face.offset_in_cell_widths.x) + ", " + std::to_string(source_face.offset_in_cell_widths.y)
      + ", " + std::to_string(source_face.offset_in_cell_widths.z) + "}";
}

bool ComputeIsSameOffset(Vec3 first, Vec3 second) {
  return first.x == second.x && first.y == second.y && first.z == second.z;
}

}  // namespace

std::vector<SourceFace> BuildFillSourcesReference(
    const grid::GridTables& tables,
    const SnapshotFacts& facts,
    grid::FacePlaceIndex face,
    contact::PlateSide side,
    double radius_in_cell_widths
) {
  std::vector<SourceFace> sources;
  if (!ComputeIsFacePiece(tables, face) || !ComputeIsFactsComplete(tables, facts)) {
    return sources;
  }
  const Axis filled_axis = grid::ToAxis(face);
  const int filled_size_level = ComputeFaceSizeLevel(tables, face);
  const int smallest_size_level = static_cast<int>(tables.frame.size_level_count) - 1;
  const double half_widths_per_cell_width =
      static_cast<double>(std::int64_t{2} << (smallest_size_level - filled_size_level));
  const double radius_in_half_widths = radius_in_cell_widths * half_widths_per_cell_width;
  const CentreInHalfWidths filled_centre = ComputeCentreInHalfWidths(tables, face);

  const std::size_t face_place_count = std::size_t{tables.block_count} * grid::kFacePlacesPerBlock;
  for (std::size_t place = 0; place < face_place_count; ++place) {
    const grid::FacePlaceIndex candidate = {.value = static_cast<std::uint32_t>(place)};
    if (!ComputeIsFacePiece(tables, candidate) || grid::ToAxis(candidate) != filled_axis) {
      continue;
    }
    const int size_level_difference = ComputeFaceSizeLevel(tables, candidate) - filled_size_level;
    const bool is_within_one_size_level = size_level_difference >= -1 && size_level_difference <= 1;
    const bool is_usable = facts.is_source[place] == 1 && facts.outside_solid[place] == 1;
    if (!is_within_one_size_level || !is_usable || !(facts.side[place] == side)) {
      continue;
    }
    const CentreInHalfWidths candidate_centre = ComputeCentreInHalfWidths(tables, candidate);
    std::array<std::int64_t, 3> distance_in_half_widths{};
    bool is_inside_radius = true;
    for (std::size_t axis_number = 0; axis_number < 3; ++axis_number) {
      distance_in_half_widths[axis_number] =
          candidate_centre.along_axis[axis_number] - filled_centre.along_axis[axis_number];
      const double absolute_distance = static_cast<double>(std::llabs(distance_in_half_widths[axis_number]));
      is_inside_radius = is_inside_radius && absolute_distance < radius_in_half_widths;
    }
    if (!is_inside_radius) {
      continue;
    }
    // An integer over the half widths per cell width, a power of two: exact.
    sources.push_back({
        .face = candidate,
        .offset_in_cell_widths = {
            .x = static_cast<double>(distance_in_half_widths[0]) / half_widths_per_cell_width,
            .y = static_cast<double>(distance_in_half_widths[1]) / half_widths_per_cell_width,
            .z = static_cast<double>(distance_in_half_widths[2]) / half_widths_per_cell_width,
        },
    });
  }
  return sources;
}

std::string FindFirstFillSourcesDifference(std::span<const SourceFace> expected, std::span<const SourceFace> actual) {
  for (std::size_t entry = 1; entry < actual.size(); ++entry) {
    if (actual[entry].face.value <= actual[entry - 1].face.value) {
      return "the actual list is out of order: " + BuildFaceDescription(actual[entry]) + " follows "
          + BuildFaceDescription(actual[entry - 1]);
    }
  }
  std::size_t expected_entry = 0;
  std::size_t actual_entry = 0;
  while (expected_entry < expected.size() || actual_entry < actual.size()) {
    const bool has_expected = expected_entry < expected.size();
    const bool has_actual = actual_entry < actual.size();
    if (has_expected && (!has_actual || expected[expected_entry].face.value < actual[actual_entry].face.value)) {
      return "missing " + BuildFaceDescription(expected[expected_entry]);
    }
    if (has_actual && (!has_expected || actual[actual_entry].face.value < expected[expected_entry].face.value)) {
      return "extra " + BuildFaceDescription(actual[actual_entry]);
    }
    if (!ComputeIsSameOffset(
            expected[expected_entry].offset_in_cell_widths,
            actual[actual_entry].offset_in_cell_widths
        )) {
      return "offset differs: expected " + BuildFaceDescription(expected[expected_entry]) + ", actual "
          + BuildFaceDescription(actual[actual_entry]);
    }
    ++expected_entry;
    ++actual_entry;
  }
  return {};
}

std::optional<SourceFace>
FindNearestSourceReference(std::span<const SourceFace> sources, grid::FacePlaceIndex filled_face) {
  std::optional<SourceFace> nearest_source;
  double nearest_squared_distance = 0.0;
  for (const SourceFace& source : sources) {
    if (source.face.value == filled_face.value) {
      continue;
    }
    const Vec3 offset = source.offset_in_cell_widths;
    const double squared_distance = (offset.x * offset.x) + (offset.y * offset.y) + (offset.z * offset.z);
    const bool is_nearer = !nearest_source.has_value() || squared_distance < nearest_squared_distance;
    const bool is_tie_at_lower_index = nearest_source.has_value() && squared_distance == nearest_squared_distance
        && source.face.value < nearest_source->face.value;
    if (is_nearer || is_tie_at_lower_index) {
      nearest_source = source;
      nearest_squared_distance = squared_distance;
    }
  }
  return nearest_source;
}

}  // namespace fluidity::transfer
