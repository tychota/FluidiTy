#include "fluidity/pressure/testing/corner_places_reference.h"

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <vector>

#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/cell_corners.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_piece.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/staggered_grid.h"

namespace fluidity::pressure {
namespace {

using PositionBits = std::array<std::uint64_t, 3>;

constexpr std::size_t kPlacesPerBlock = grid::kCornerPlacesPerBlock;

PositionBits ToPositionBits(Vec3 position) {
  return {
      std::bit_cast<std::uint64_t>(position.x),
      std::bit_cast<std::uint64_t>(position.y),
      std::bit_cast<std::uint64_t>(position.z),
  };
}

std::string ToText(Vec3 position) {
  std::ostringstream text;
  text.precision(17);
  text << "{" << position.x << ", " << position.y << ", " << position.z << "}";
  return text.str();
}

std::string ToText(double value) {
  std::ostringstream text;
  text.precision(17);
  text << value;
  return text.str();
}

std::string ToLatticeText(std::size_t place_in_block) {
  const std::size_t lattice_x = place_in_block % 5;
  const std::size_t lattice_y = (place_in_block / 5) % 5;
  const std::size_t lattice_z = place_in_block / 25;
  return "(" + std::to_string(lattice_x) + ", " + std::to_string(lattice_y) + ", " + std::to_string(lattice_z) + ")";
}

}  // namespace

std::vector<double>
BuildExpectedCornerValues(const grid::StaggeredGrid& grid, const CornerFunction& function_of_position) {
  const grid::GridTables tables = grid.tables(RunOn::kCpu);
  const std::size_t place_count = std::size_t{tables.block_count} * kPlacesPerBlock;
  std::vector<double> expected_values;
  expected_values.reserve(place_count);
  for (std::size_t place = 0; place < place_count; ++place) {
    const Vec3 position =
        grid::ComputeCornerPosition(tables, grid::CornerPlaceIndex{static_cast<std::uint32_t>(place)});
    expected_values.push_back(function_of_position(position));
  }
  return expected_values;
}

std::optional<std::string> FindFirstCornerDifference(
    std::span<const double> expected,
    std::span<const double> actual,
    const grid::GridPiece& piece,
    const grid::StaggeredGrid& whole
) {
  const grid::GridTables whole_tables = whole.tables(RunOn::kCpu);
  const grid::GridTables piece_tables = piece.grid().tables(RunOn::kCpu);
  const std::size_t whole_place_count = std::size_t{whole_tables.block_count} * kPlacesPerBlock;
  const std::size_t piece_place_count = std::size_t{piece_tables.block_count} * kPlacesPerBlock;
  if (expected.size() != whole_place_count) {
    return "expected holds " + std::to_string(expected.size()) + " values; the whole grid has "
        + std::to_string(whole_place_count) + " corner places";
  }
  if (actual.size() != piece_place_count) {
    return "actual holds " + std::to_string(actual.size()) + " values; the piece has "
        + std::to_string(piece_place_count) + " corner places";
  }

  // Step 1: one expected value for each position of the whole grid.
  std::map<PositionBits, std::size_t> whole_place_of_position;
  for (std::size_t place = 0; place < whole_place_count; ++place) {
    const Vec3 position =
        grid::ComputeCornerPosition(whole_tables, grid::CornerPlaceIndex{static_cast<std::uint32_t>(place)});
    const auto [found, is_new] = whole_place_of_position.emplace(ToPositionBits(position), place);
    const bool is_other_value = !is_new
        && std::bit_cast<std::uint64_t>(expected[found->second]) != std::bit_cast<std::uint64_t>(expected[place]);
    if (is_other_value) {
      return "expected is not a function of position: whole grid corner places " + std::to_string(found->second)
          + " and " + std::to_string(place) + " are at " + ToText(position) + " m and hold "
          + ToText(expected[found->second]) + " and " + ToText(expected[place]);
    }
  }

  // Step 2: each place of the piece against the whole grid's place of the same position.
  for (std::size_t place = 0; place < piece_place_count; ++place) {
    const Vec3 position =
        grid::ComputeCornerPosition(piece_tables, grid::CornerPlaceIndex{static_cast<std::uint32_t>(place)});
    const std::size_t block_in_piece = place / kPlacesPerBlock;
    const std::size_t place_in_block = place % kPlacesPerBlock;
    std::ostringstream where;
    where << "corner place " << place << " (block " << block_in_piece << " of the piece, block ";
    if (piece.block_in_whole_grid().empty()) {
      where << "unknown";
    } else {
      where << piece.block_in_whole_grid()[block_in_piece].value;
    }
    where << " of the whole grid, lattice " << ToLatticeText(place_in_block) << ") at " << ToText(position) << " m";
    const auto found = whole_place_of_position.find(ToPositionBits(position));
    if (found == whole_place_of_position.end()) {
      return where.str() + ": the whole grid has no corner place at this position";
    }
    const double expected_value = expected[found->second];
    if (std::bit_cast<std::uint64_t>(expected_value) != std::bit_cast<std::uint64_t>(actual[place])) {
      return where.str() + ": expected " + ToText(expected_value) + ", actual " + ToText(actual[place]);
    }
  }
  return std::nullopt;
}

}  // namespace fluidity::pressure
