#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <iostream>
#include <numbers>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/pressure/geometry_snapshot.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/liquid_surface.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/testing/pressure_scenes.h"
#include "fluidity/pressure/viscosity_geometry.h"
#include "fluidity/viscosity/deformation_rate.h"
#include "fluidity/viscosity/testing/rate_point_sets_reference.h"

namespace fluidity::viscosity {
namespace {

// The grids of BuildShuffledRandomGrids that the checks read.
constexpr std::size_t kCheckedGridCount = 100;

// The smallest cell width of the random grids: 1 m cells halved 3 times.
constexpr double kSmallestCellWidth = 0.125;

// A cell whose centre is this near a box (two smallest cells) is beside it.
constexpr double kBesideBoxDistance = 0.25;

constexpr double kSurfaceTiltRadians = 20.0 * std::numbers::pi / 180.0;
constexpr double kBoxTurnRadians = 30.0 * std::numbers::pi / 180.0;

// The liquid surface: a plane tilted by 20 degrees about the y axis through `point`, liquid below it.
struct TiltedPlane {
  Vec3 point{};
  Vec3 unit_normal{};  // Points up and away from the liquid.
};

double ComputeDistanceToTiltedPlane(Vec3 position, const void* context) {
  const TiltedPlane& plane = *static_cast<const TiltedPlane*>(context);
  return ((position.x - plane.point.x) * plane.unit_normal.x) + ((position.y - plane.point.y) * plane.unit_normal.y)
      + ((position.z - plane.point.z) * plane.unit_normal.z);
}

// A box turned about z, in m: the distance to its surface is negative inside.
struct TurnedBox {
  Vec3 centre{};
  Vec3 half_size{};
  double turn_radians = 0;
};

double ComputeDistanceToTurnedBox(Vec3 position, const TurnedBox& box) {
  const double offset_x = position.x - box.centre.x;
  const double offset_y = position.y - box.centre.y;
  const double local_x = (std::cos(box.turn_radians) * offset_x) + (std::sin(box.turn_radians) * offset_y);
  const double local_y = (-std::sin(box.turn_radians) * offset_x) + (std::cos(box.turn_radians) * offset_y);
  const double local_z = position.z - box.centre.z;
  const std::array<double, 3> outside = {
      std::abs(local_x) - box.half_size.x,
      std::abs(local_y) - box.half_size.y,
      std::abs(local_z) - box.half_size.z,
  };
  const double outside_length =
      std::hypot(std::max(outside[0], 0.0), std::max(outside[1], 0.0), std::max(outside[2], 0.0));
  return outside_length + std::min(std::max({outside[0], outside[1], outside[2]}), 0.0);
}

// The two solids: a box turned by 30 degrees about z, and a box along the axes whose six planes lie 0.3 of the smallest
// cell width beside planes of the lattice of the smallest cells, so every cell they pass through is crossed.
struct SolidBoxes {
  TurnedBox turned;
  TurnedBox aligned;
};

// The two boxes. The aligned box: x from 2.0875 to 2.5875 m, y from 0.9125 to 1.5375 m, z from 0.5375 to 1.0375 m; each
// plane is 0.3 x 0.125 m from the nearest lattice plane k x 0.125 m.
SolidBoxes BuildSolidBoxes() {
  const double off_plane = 0.3 * kSmallestCellWidth;
  return {
      .turned =
          {
              .centre = {.x = 1.1, .y = 1.4, .z = 1.0},
              .half_size = {.x = 0.45, .y = 0.3, .z = 0.4},
              .turn_radians = kBoxTurnRadians,
          },
      .aligned = {
          .centre = {.x = 2.3 + off_plane, .y = 1.1875 + off_plane, .z = 0.75 + off_plane},
          .half_size = {.x = 0.25, .y = 0.3125, .z = 0.25},
          .turn_radians = 0.0,
      },
  };
}

double ComputeDistanceToSolidBoxes(Vec3 position, const void* context) {
  const SolidBoxes& boxes = *static_cast<const SolidBoxes*>(context);
  return std::min(
      ComputeDistanceToTurnedBox(position, boxes.turned),
      ComputeDistanceToTurnedBox(position, boxes.aligned)
  );
}

// Two ingredients split by a plane: viscosity 1 Pa s on one side of x + 0.3 y = 2.6 m, 0 on the other. The plane
// passes beside the aligned box (x 2.09 to 2.59, y 0.91 to 1.54), so viscous liquid lies next to it and next to the
// turned box.
double ComputeViscosityAt(Vec3 position) {
  return position.x + (0.3 * position.y) < 2.6 ? 1.0 : 0.0;
}

// The liquid geometry of one random grid, with the arrays it points into.
struct GridGeometry {
  pressure::SurfaceArrays surface;
  pressure::SolidArrays solid;
  pressure::PressureBuffersHeld held;
  pressure::GeometrySnapshot snapshot;
  std::vector<double> cell_viscosity;  // Pa s, by cell place.
};

// Builds the geometry of `staggered_grid` from the plane and the two boxes, as pressure's scene builders do (the
// distance fields from functions of position, FindLiquidSurface with the cell eighths on).
std::optional<GridGeometry> BuildGridGeometry(const grid::StaggeredGrid& staggered_grid) {
  const TiltedPlane plane = {
      .point = {.x = 1.5, .y = 1.5, .z = 1.45},
      .unit_normal = {.x = -std::sin(kSurfaceTiltRadians), .y = 0.0, .z = std::cos(kSurfaceTiltRadians)},
  };
  const SolidBoxes boxes = BuildSolidBoxes();
  auto surface = pressure::BuildSurfaceFromFunction(staggered_grid, ComputeDistanceToTiltedPlane, &plane, 0.0);
  auto solid = pressure::BuildSolidFromFunction(staggered_grid, ComputeDistanceToSolidBoxes, nullptr, &boxes);
  if (!surface.has_value() || !solid.has_value()) {
    ADD_FAILURE() << "the distance fields did not build";
    return std::nullopt;
  }
  const std::uint32_t block_count = staggered_grid.counts().cell_blocks;
  const pressure::BufferSizes sizes = {
      .max_cells = block_count * 64,
      .max_face_pieces = block_count * 240,
      .max_corners = block_count * 125,
      .max_air_pockets = 8,
      .max_free_solids = 1,
      .max_free_solid_pushes = 64,
      .has_viscous_ingredient = true,
      .size_level_count = static_cast<std::uint8_t>(grid::kRandomGridSizeLevelCount),
  };
  auto held = pressure::BuildHeldPressureBuffers(sizes, RunOn::kCpu);
  if (!held.has_value()) {
    ADD_FAILURE() << "the buffers did not build";
    return std::nullopt;
  }
  GridGeometry geometry;
  geometry.surface = std::move(*surface);
  geometry.solid = std::move(*solid);
  geometry.held = std::move(*held);
  const pressure::LiquidSurfaceInputs surface_inputs = {
      .grid = &staggered_grid,
      .blocks = staggered_grid.all_blocks(),
      .distance_to_surface = geometry.surface.distances(),
      .solids = geometry.solid.coverage(),
      .step_start_time = 0.0,
      .step_duration = pressure::kEquationStepDuration,
      .has_viscous_ingredient = true,
      .step_try = pressure::kEquationStepTry,
  };
  const std::expected<pressure::GeometrySnapshot, pressure::PressureFailure> snapshot =
      pressure::FindLiquidSurface(surface_inputs, *geometry.held.buffers);
  if (!snapshot.has_value()) {
    ADD_FAILURE() << "FindLiquidSurface failed with error " << static_cast<int>(snapshot.error().error);
    return std::nullopt;
  }
  geometry.snapshot = *snapshot;
  const grid::GridTables tables = staggered_grid.tables(RunOn::kCpu);
  const std::size_t cell_place_count = std::size_t{block_count} * grid::kCellPlacesPerBlock;
  geometry.cell_viscosity.assign(cell_place_count, 0.0);
  for (std::size_t place = 0; place < cell_place_count; ++place) {
    const grid::CellPlaceIndex cell_place{static_cast<std::uint32_t>(place)};
    if (grid::ComputeIsActiveCellPlace(tables, cell_place)
        && geometry.snapshot.cells->data()[place].filled_volume > 0) {
      geometry.cell_viscosity[place] = ComputeViscosityAt(grid::ComputeCellCenter(tables, cell_place));
    }
  }
  return geometry;
}

// The place of an edge shear point or a fitted shear quarter as numbers that name the physical edge: the size level,
// the axis pair, and the low corner of the cell's box with the quarter's high sides added, in units of the smallest
// cell.
using EdgeKey = std::tuple<int, int, int, std::int64_t, std::int64_t, std::int64_t>;

// clang-tidy: a quarter and a count of size levels, two numbers of different meaning.
// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
EdgeKey ToEdgeKey(const RatePointReference& point, unsigned quarter, int size_level_count) {
  const grid::UnitBox box = grid::ToUnitBox(point.cell, size_level_count);
  std::array<std::int64_t, 3> corner = box.low;
  const auto first_index = static_cast<std::size_t>(point.first_axis);
  const auto second_index = static_cast<std::size_t>(point.second_axis);
  corner[first_index] += quarter % 2U == 1U ? box.width : 0;
  corner[second_index] += quarter / 2U == 1U ? box.width : 0;
  return {
      static_cast<int>(grid::ToSizeLevel(point.cell)),
      static_cast<int>(point.first_axis),
      static_cast<int>(point.second_axis),
      corner[0],
      corner[1],
      corner[2],
  };
}

// What the checks count over the grids, for the printed summary and the coverage checks.
struct Totals {
  std::size_t cell_count = 0;
  std::size_t liquid_cell_count = 0;
  std::size_t air_cell_with_liquid_count =
      0;  // kAir cells with filled_volume > 0: a surface cell with air at its centre.
  std::size_t crossed_cell_count = 0;
  std::size_t stretch_count = 0;
  std::size_t edge_count = 0;
  std::size_t fitted_count = 0;
  std::size_t fitted_point_of_air_cell_count = 0;  // Fitted points of a kAir cell that holds liquid.
  std::size_t fitted_near_turned_box_count = 0;  // Fitted points of cells whose centre is within 0.25 m of the box.
  std::size_t fitted_near_aligned_box_count = 0;
  std::size_t liquid_cell_of_zero_viscosity_count = 0;
};

// How a wrong rule's list differs from the reference's over the grids.
struct VariantCounts {
  std::size_t differing_grid_count = 0;  // Grids where FindRatePointSetDifference reports a difference.
  std::size_t extra_stretch = 0;  // Entries only in the wrong rule's list, by kind.
  std::size_t extra_edge = 0;
  std::size_t extra_fitted = 0;
  std::size_t missing_stretch = 0;  // Entries only in the reference.
  std::size_t missing_edge = 0;
  std::size_t missing_fitted = 0;
};

// The counter of `kind` among the three.
std::size_t& FindCounter(RatePointKind kind, std::size_t& stretch, std::size_t& edge, std::size_t& fitted) {
  switch (kind) {
    case RatePointKind::kStretch:
      return stretch;
    case RatePointKind::kEdgeShear:
      return edge;
    case RatePointKind::kFittedShear:
      break;
  }
  return fitted;
}

// clang-tidy: the list and the reference are the same type, and the order is the name of the function's job.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
void ApplyDifferenceCounts(
    const std::vector<RatePointReference>& list,
    const std::vector<RatePointReference>& reference,
    VariantCounts& counts
) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  const auto key_of = [](const RatePointReference& point) {
    return std::make_tuple(
        point.cell.value,
        static_cast<int>(point.kind),
        static_cast<int>(point.first_axis),
        static_cast<int>(point.second_axis),
        static_cast<int>(point.quarters)
    );
  };
  std::set<decltype(key_of(list.front()))> list_keys;
  std::set<decltype(key_of(list.front()))> reference_keys;
  for (const RatePointReference& point : list) {
    list_keys.insert(key_of(point));
  }
  for (const RatePointReference& point : reference) {
    reference_keys.insert(key_of(point));
  }
  for (const RatePointReference& point : list) {
    if (!reference_keys.contains(key_of(point))) {
      FindCounter(point.kind, counts.extra_stretch, counts.extra_edge, counts.extra_fitted) += 1;
    }
  }
  for (const RatePointReference& point : reference) {
    if (!list_keys.contains(key_of(point))) {
      FindCounter(point.kind, counts.missing_stretch, counts.missing_edge, counts.missing_fitted) += 1;
    }
  }
}

// A wrong rule and where its difference from the reference is counted.
struct WrongRule {
  RatePointRule rule;
  VariantCounts* counts = nullptr;
};

// One test, so the 100 grids are built once: the reference on each grid, the structural checks of it, and each wrong
// rule against it.
// NOLINTBEGIN(readability-function-cognitive-complexity)
// clang-tidy: each EXPECT_ macro expands to a branch, and the checks run in loops over the grids and the points.
TEST(RatePointSets, ReferenceOnRandomGridsWithTiltedSurfaceSolidsAndTwoViscosities_RejectsEachWrongRule) {
  const grid::RandomGridsWithCheckers& built = grid::FindRandomGridsWithCheckers();
  ASSERT_GE(built.grids.size(), kCheckedGridCount);
  Totals totals;
  // Each plane of the aligned box lies 0.3 of the smallest cell width from the nearest lattice plane.
  const SolidBoxes plane_boxes = BuildSolidBoxes();
  for (const double plane : {
           plane_boxes.aligned.centre.x - plane_boxes.aligned.half_size.x,
           plane_boxes.aligned.centre.x + plane_boxes.aligned.half_size.x,
           plane_boxes.aligned.centre.y - plane_boxes.aligned.half_size.y,
           plane_boxes.aligned.centre.y + plane_boxes.aligned.half_size.y,
           plane_boxes.aligned.centre.z - plane_boxes.aligned.half_size.z,
           plane_boxes.aligned.centre.z + plane_boxes.aligned.half_size.z,
       }) {
    const double lattice_units = plane / kSmallestCellWidth;
    const double fraction = lattice_units - std::floor(lattice_units);
    EXPECT_NEAR(std::min(fraction, 1.0 - fraction), 0.3, 1e-9) << "plane " << plane;
  }
  VariantCounts empty_cell_counts;
  VariantCounts size_change_counts;
  VariantCounts crossed_counts;
  VariantCounts zero_weight_counts;
  VariantCounts owner_counts;
  for (std::size_t grid_number = 0; grid_number < kCheckedGridCount; ++grid_number) {
    const grid::StaggeredGrid& staggered_grid = built.grids[grid_number].grid;
    const grid::GridTables tables = staggered_grid.tables(RunOn::kCpu);
    const std::optional<GridGeometry> geometry_arrays = BuildGridGeometry(staggered_grid);
    ASSERT_TRUE(geometry_arrays.has_value()) << "grid " << grid_number;
    const std::size_t cell_place_count = std::size_t{tables.block_count} * grid::kCellPlacesPerBlock;
    const std::size_t face_place_count = std::size_t{tables.block_count} * grid::kFacePlacesPerBlock;
    const RatePointGeometry geometry = BuildRatePointGeometry(
        built.checkers[grid_number],
        tables,
        std::span<const pressure::CellGeometry>(geometry_arrays->snapshot.cells->data(), cell_place_count),
        std::span<const pressure::FacePieceGeometry>(geometry_arrays->snapshot.face_pieces->data(), face_place_count),
        std::span<const pressure::CellEighthGeometry>(geometry_arrays->snapshot.cell_eighths->data(), cell_place_count),
        geometry_arrays->cell_viscosity
    );
    const std::vector<RatePointReference> reference = BuildRatePointSetsReference(geometry);
    ASSERT_FALSE(reference.empty()) << "grid " << grid_number;

    // The reference against itself, and its structure.
    EXPECT_FALSE(FindRatePointSetDifference(reference, reference).has_value()) << "grid " << grid_number;
    std::size_t liquid_cells_here = 0;
    for (const grid::CellId cell : built.cell_lists[grid_number]) {
      const std::size_t place = grid::FindCellPlace(tables, cell).value;
      const pressure::CellGeometry& cell_geometry = geometry.cells[place];
      ++totals.cell_count;
      liquid_cells_here += cell_geometry.filled_volume > 0 ? 1 : 0;
      totals.air_cell_with_liquid_count +=
          (cell_geometry.filled_volume > 0 && cell_geometry.content == pressure::CellContent::kAir) ? 1 : 0;
      totals.crossed_cell_count += ComputeIsCellCrossedBySolid(geometry, cell) ? 1 : 0;
      totals.liquid_cell_of_zero_viscosity_count +=
          (cell_geometry.content == pressure::CellContent::kLiquid && geometry.cell_viscosity[place] == 0.0) ? 1 : 0;
    }
    totals.liquid_cell_count += liquid_cells_here;
    std::size_t stretch_here = 0;
    std::set<EdgeKey> edge_keys;
    std::set<EdgeKey> fitted_keys;
    const int size_level_count = tables.frame.size_level_count;
    const SolidBoxes boxes = BuildSolidBoxes();
    for (const RatePointReference& point : reference) {
      const pressure::CellGeometry& owner_geometry = geometry.cells[grid::FindCellPlace(tables, point.cell).value];
      if (point.kind == RatePointKind::kFittedShear && owner_geometry.filled_volume > 0
          && owner_geometry.content == pressure::CellContent::kAir) {
        ++totals.fitted_point_of_air_cell_count;
      }
      switch (point.kind) {
        case RatePointKind::kStretch:
          ++stretch_here;
          EXPECT_EQ(point.first_axis, point.second_axis);
          EXPECT_EQ(point.quarters, 0);
          EXPECT_GT(geometry.cells[grid::FindCellPlace(tables, point.cell).value].filled_volume, 0.0);
          break;
        case RatePointKind::kEdgeShear:
          ++totals.edge_count;
          EXPECT_LT(static_cast<int>(point.first_axis), static_cast<int>(point.second_axis));
          ASSERT_EQ(std::popcount(point.quarters), 1);
          EXPECT_TRUE(
              edge_keys
                  .insert(ToEdgeKey(point, static_cast<unsigned>(std::countr_zero(point.quarters)), size_level_count))
                  .second
          ) << "grid "
            << grid_number << ": an edge listed twice";
          EXPECT_FALSE(ComputeIsCellCrossedBySolid(geometry, point.cell)) << "grid " << grid_number;
          break;
        case RatePointKind::kFittedShear:
          ++totals.fitted_count;
          EXPECT_LT(static_cast<int>(point.first_axis), static_cast<int>(point.second_axis));
          EXPECT_GT(point.quarters, 0);
          EXPECT_LT(point.quarters, 16);
          for (unsigned quarter = 0; quarter < 4; ++quarter) {
            if (((static_cast<unsigned>(point.quarters) >> quarter) & 1U) == 1U) {
              fitted_keys.insert(ToEdgeKey(point, quarter, size_level_count));
            }
          }
          EXPECT_GT(geometry.cell_viscosity[grid::FindCellPlace(tables, point.cell).value], 0.0);
          // A fitted point has positive weight (the reference leaves out the others): count those beside each box.
          const Vec3 fitted_centre = grid::ComputeCellCenter(tables, grid::FindCellPlace(tables, point.cell));
          totals.fitted_near_turned_box_count +=
              ComputeDistanceToTurnedBox(fitted_centre, boxes.turned) <= kBesideBoxDistance ? 1 : 0;
          totals.fitted_near_aligned_box_count +=
              ComputeDistanceToTurnedBox(fitted_centre, boxes.aligned) <= kBesideBoxDistance ? 1 : 0;
          break;
      }
    }
    totals.stretch_count += stretch_here;
    EXPECT_EQ(stretch_here, 3 * liquid_cells_here) << "grid " << grid_number;
    // An edge is either an edge shear point or read by fitted points, never both.
    for (const EdgeKey& edge_key : fitted_keys) {
      EXPECT_FALSE(edge_keys.contains(edge_key)) << "grid " << grid_number << ": an edge is read both ways";
    }

    // Each wrong rule against the reference.
    const std::array<WrongRule, 5> wrong_rules = {
        WrongRule{.rule = {.stretch_for_empty_cells = true}, .counts = &empty_cell_counts},
        WrongRule{.rule = {.edge_across_size_change = true}, .counts = &size_change_counts},
        WrongRule{.rule = {.edge_beside_crossed_cell = true}, .counts = &crossed_counts},
        WrongRule{.rule = {.point_of_zero_weight = true}, .counts = &zero_weight_counts},
        WrongRule{.rule = {.edge_owned_by_lowest_wet_cell = true}, .counts = &owner_counts},
    };
    for (const auto& wrong_rule : wrong_rules) {
      const std::vector<RatePointReference> wrong_points = BuildRatePointSetsReference(geometry, wrong_rule.rule);
      const std::optional<std::string> difference = FindRatePointSetDifference(wrong_points, reference);
      wrong_rule.counts->differing_grid_count += difference.has_value() ? 1 : 0;
      ApplyDifferenceCounts(wrong_points, reference, *wrong_rule.counts);
    }
  }

  std::cout << "fitted shear points of kAir cells with liquid: " << totals.fitted_point_of_air_cell_count << "\n";
  std::cout << "rate point sets over " << kCheckedGridCount << " grids: " << totals.cell_count << " cells, "
            << totals.liquid_cell_count << " with liquid (" << totals.air_cell_with_liquid_count
            << " of them with air at the centre), " << totals.crossed_cell_count << " crossed by a solid, "
            << totals.liquid_cell_of_zero_viscosity_count << " liquid cells of viscosity 0; " << totals.stretch_count
            << " stretch, " << totals.edge_count << " edge shear, " << totals.fitted_count << " fitted shear points ("
            << totals.fitted_near_turned_box_count << " within 0.25 m of the turned box, "
            << totals.fitted_near_aligned_box_count << " within 0.25 m of the aligned box)\n";
  std::cout << "wrong rules, grids that differ / extra stretch, edge, fitted / missing stretch, edge, fitted:\n"
            << "  stretch for an empty cell " << empty_cell_counts.differing_grid_count << " / "
            << empty_cell_counts.extra_stretch << ", " << empty_cell_counts.extra_edge << ", "
            << empty_cell_counts.extra_fitted << " / " << empty_cell_counts.missing_stretch << ", "
            << empty_cell_counts.missing_edge << ", " << empty_cell_counts.missing_fitted << "\n"
            << "  edge across a size change " << size_change_counts.differing_grid_count << " / "
            << size_change_counts.extra_stretch << ", " << size_change_counts.extra_edge << ", "
            << size_change_counts.extra_fitted << " / " << size_change_counts.missing_stretch << ", "
            << size_change_counts.missing_edge << ", " << size_change_counts.missing_fitted << "\n"
            << "  edge beside a crossed cell " << crossed_counts.differing_grid_count << " / "
            << crossed_counts.extra_stretch << ", " << crossed_counts.extra_edge << ", " << crossed_counts.extra_fitted
            << " / " << crossed_counts.missing_stretch << ", " << crossed_counts.missing_edge << ", "
            << crossed_counts.missing_fitted << "\n"
            << "  rate point of zero weight " << zero_weight_counts.differing_grid_count << " / "
            << zero_weight_counts.extra_stretch << ", " << zero_weight_counts.extra_edge << ", "
            << zero_weight_counts.extra_fitted << " / " << zero_weight_counts.missing_stretch << ", "
            << zero_weight_counts.missing_edge << ", " << zero_weight_counts.missing_fitted << "\n"
            << "  edge owned by the lowest cell with liquid " << owner_counts.differing_grid_count << " / "
            << owner_counts.extra_stretch << ", " << owner_counts.extra_edge << ", " << owner_counts.extra_fitted
            << " / " << owner_counts.missing_stretch << ", " << owner_counts.missing_edge << ", "
            << owner_counts.missing_fitted << "\n";

  // The scene has every case the reference names.
  EXPECT_GT(totals.liquid_cell_count, 0U);
  EXPECT_GT(totals.air_cell_with_liquid_count, 0U);
  EXPECT_GT(totals.crossed_cell_count, 0U);
  EXPECT_GT(totals.liquid_cell_of_zero_viscosity_count, 0U);
  EXPECT_GT(totals.edge_count, 0U);
  EXPECT_GT(totals.fitted_count, 0U);
  // A kAir surface cell that holds liquid has a viscosity, so its liquid has fitted shear points.
  EXPECT_GT(totals.fitted_point_of_air_cell_count, 0U);
  // Each box, the aligned one off the cell planes included, has fitted points of positive weight beside it.
  EXPECT_GT(totals.fitted_near_turned_box_count, 0U);
  EXPECT_GT(totals.fitted_near_aligned_box_count, 0U);

  // A stretch point for an empty cell: extra stretch points only, in some grids.
  EXPECT_GT(empty_cell_counts.differing_grid_count, 0U);
  EXPECT_GT(empty_cell_counts.extra_stretch, 0U);
  EXPECT_EQ(empty_cell_counts.extra_edge + empty_cell_counts.extra_fitted, 0U);
  EXPECT_EQ(empty_cell_counts.missing_stretch + empty_cell_counts.missing_edge + empty_cell_counts.missing_fitted, 0U);
  // Edge points across a size change: edge points the reference reads by fitted points.
  EXPECT_GT(size_change_counts.differing_grid_count, 0U);
  EXPECT_GT(size_change_counts.extra_edge, 0U);
  EXPECT_GT(size_change_counts.missing_fitted, 0U);
  // Edge points beside a crossed cell: the same, with the cell crossed by a solid.
  EXPECT_GT(crossed_counts.differing_grid_count, 0U);
  EXPECT_GT(crossed_counts.extra_edge, 0U);
  EXPECT_GT(crossed_counts.missing_fitted, 0U);
  // Rate points of zero weight: extra shear points, never stretch points.
  EXPECT_GT(zero_weight_counts.differing_grid_count, 0U);
  EXPECT_GT(zero_weight_counts.extra_edge, 0U);
  EXPECT_EQ(zero_weight_counts.extra_stretch + zero_weight_counts.missing_stretch, 0U);
  // The owner of an edge: the same edges, listed by another cell and quarter, so edge points only, as many missing as
  // extra; the cell with the lowest CellId is often dry at the edge.
  EXPECT_GT(owner_counts.differing_grid_count, 0U);
  EXPECT_GT(owner_counts.extra_edge, 0U);
  EXPECT_EQ(owner_counts.extra_edge, owner_counts.missing_edge);
  EXPECT_EQ(owner_counts.extra_stretch + owner_counts.missing_stretch, 0U);
  EXPECT_EQ(owner_counts.extra_fitted + owner_counts.missing_fitted, 0U);
}
// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::viscosity
