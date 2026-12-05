#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <span>
#include <utility>
#include <vector>

#include "fluidity/base/axis.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/pressure/geometry_clip_math.h"
#include "fluidity/pressure/geometry_snapshot.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/liquid_surface.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/testing/distance_to_surface_scenes.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

// clang-tidy: the helpers below pass a point's coordinates, a block number and a block count, or two functions of
// position as adjacent parameters of one type, in the order their names give; their checks expand a branch per
// EXPECT_ macro; and a Vec3 normal is read through one more name in the cap sort.
// NOLINTBEGIN(bugprone-easily-swappable-parameters, readability-function-cognitive-complexity)
// NOLINTBEGIN(readability-suspicious-call-argument)

constexpr double kFlatSurfaceHeight = 0.137;  // m, the plane of the liquid, through cells of every size of the scenes.
constexpr double kRelativeTolerance = 1e-12;  // Of the cell volume, or of the piece area.
constexpr std::uint64_t kStepTry = 3;
// A cell or a piece whose reference value is this small, in cell volumes or piece areas, may fall on either side of the
// tests the content rule makes (volume above 0, open volume 0): its content is not compared.
constexpr double kAmbiguousFraction = 1e-9;

// ---- The exact values: convex shapes cut by half spaces, with no tetrahedra and no triangles. ----

using Polygon = std::vector<Vec3>;
using Polyhedron = std::vector<Polygon>;

// The part of space where dot(normal, point) - offset is at most 0.
struct HalfSpace {
  Vec3 normal{};
  double offset = 0;
};

double ComputeSignedValue(const HalfSpace& half_space, Vec3 point) {
  return math::Dot(half_space.normal, point) - half_space.offset;
}

// Keeps the part of the convex `polygon` inside `half_space` (Sutherland and Hodgman).
Polygon BuildClippedPolygon(const Polygon& polygon, const HalfSpace& half_space) {
  Polygon clipped;
  for (std::size_t index = 0; index < polygon.size(); ++index) {
    const Vec3 current = polygon[index];
    const Vec3 next = polygon[(index + 1) % polygon.size()];
    const double current_value = ComputeSignedValue(half_space, current);
    const double next_value = ComputeSignedValue(half_space, next);
    const bool is_current_kept = current_value <= 0.0;
    const bool is_next_kept = next_value <= 0.0;
    if (is_current_kept) {
      clipped.push_back(current);
    }
    if (is_current_kept != is_next_kept) {
      const double fraction = current_value / (current_value - next_value);
      clipped.push_back(current + ((next - current) * fraction));
    }
  }
  return clipped;
}

// m2, the area of a convex planar polygon: half the length of the sum of the cross products of a fan.
double ComputeArea(const Polygon& polygon) {
  if (polygon.size() < 3) {
    return 0.0;
  }
  Vec3 sum{};
  for (std::size_t index = 1; index + 1 < polygon.size(); ++index) {
    sum = sum + math::Cross(polygon[index] - polygon[0], polygon[index + 1] - polygon[0]);
  }
  return 0.5 * math::Length(sum);
}

// The point whose coordinate along `axis` is `along` and whose two other coordinates, in x, y, z order, are `first`
// and `second`.
Vec3 BuildPoint(int axis, double along, double first, double second) {
  if (axis == 0) {
    return {.x = along, .y = first, .z = second};
  }
  if (axis == 1) {
    return {.x = first, .y = along, .z = second};
  }
  return {.x = first, .y = second, .z = along};
}

// The square of one face of the box [low, high], on `axis`, at its low side (side 0) or high side (side 1).
Polygon BuildBoxSide(Vec3 low, Vec3 high, int axis, int side) {
  const std::array<double, 3> lows = {low.x, low.y, low.z};
  const std::array<double, 3> highs = {high.x, high.y, high.z};
  const int first_axis = axis == 0 ? 1 : 0;
  const int second_axis = axis == 2 ? 1 : 2;
  const double along = side == 0 ? lows[axis] : highs[axis];
  return {
      BuildPoint(axis, along, lows[first_axis], lows[second_axis]),
      BuildPoint(axis, along, highs[first_axis], lows[second_axis]),
      BuildPoint(axis, along, highs[first_axis], highs[second_axis]),
      BuildPoint(axis, along, lows[first_axis], highs[second_axis]),
  };
}

Polyhedron BuildBox(Vec3 low, Vec3 high) {
  Polyhedron box;
  for (int axis = 0; axis < 3; ++axis) {
    for (int side = 0; side < 2; ++side) {
      box.push_back(BuildBoxSide(low, high, axis, side));
    }
  }
  return box;
}

// Keeps the part of the convex polyhedron inside `half_space`: each face clipped, and the cap on the plane from the
// points the clips put on it, ordered by angle around their centre.
Polyhedron BuildClippedPolyhedron(const Polyhedron& polyhedron, const HalfSpace& half_space) {
  Polyhedron clipped;
  Polygon cap_points;
  for (const Polygon& face : polyhedron) {
    const Polygon part = BuildClippedPolygon(face, half_space);
    if (part.size() < 3) {
      continue;
    }
    clipped.push_back(part);
    for (const Vec3 point : part) {
      if (std::abs(ComputeSignedValue(half_space, point)) > 1e-12) {
        continue;
      }
      const bool is_new = std::ranges::none_of(cap_points, [point](Vec3 known) {
        return math::Length(known - point) < 1e-12;
      });
      if (is_new) {
        cap_points.push_back(point);
      }
    }
  }
  if (cap_points.size() < 3) {
    return clipped;
  }
  Vec3 centre{};
  for (const Vec3 point : cap_points) {
    centre = centre + point;
  }
  centre = centre * (1.0 / static_cast<double>(cap_points.size()));
  const Vec3 normal = math::Normalized(half_space.normal);
  const Vec3 helper = std::abs(normal.x) < 0.9 ? Vec3{.x = 1, .y = 0, .z = 0} : Vec3{.x = 0, .y = 1, .z = 0};
  const Vec3 first_direction = math::Normalized(math::Cross(normal, helper));
  const Vec3 second_direction = math::Cross(normal, first_direction);
  std::ranges::sort(cap_points, [&](Vec3 left, Vec3 right) {
    const double left_angle =
        std::atan2(math::Dot(left - centre, second_direction), math::Dot(left - centre, first_direction));
    const double right_angle =
        std::atan2(math::Dot(right - centre, second_direction), math::Dot(right - centre, first_direction));
    return left_angle < right_angle;
  });
  clipped.push_back(cap_points);
  return clipped;
}

// m3, the volume of a convex polyhedron: the tetrahedra from an inner point to a fan of each face.
double ComputeVolume(const Polyhedron& polyhedron) {
  Vec3 inner{};
  std::size_t point_count = 0;
  for (const Polygon& face : polyhedron) {
    for (const Vec3 point : face) {
      inner = inner + point;
      ++point_count;
    }
  }
  if (point_count == 0) {
    return 0.0;
  }
  inner = inner * (1.0 / static_cast<double>(point_count));
  double volume = 0.0;
  for (const Polygon& face : polyhedron) {
    for (std::size_t index = 1; index + 1 < face.size(); ++index) {
      const Vec3 first = face[0] - inner;
      const Vec3 second = face[index] - inner;
      const Vec3 third = face[index + 1] - inner;
      volume += std::abs(math::Dot(first, math::Cross(second, third))) / 6.0;
    }
  }
  return volume;
}

// The coordinate of `position` along `axis`.
double ReadCoordinate(Vec3 position, Axis axis) {
  if (axis == Axis::kX) {
    return position.x;
  }
  return axis == Axis::kY ? position.y : position.z;
}

// ---- The scenes. ----

// The fields of a scene: liquid below the plane z = height, and optionally a solid below a slanted plane.
struct FlatFields {
  double height = kFlatSurfaceHeight;  // m.
  bool has_solid = false;
  Vec3 solid_normal{};  // Unit vector; the solid is where dot(solid_normal, point) < solid_offset.
  double solid_offset = 0;  // m.
};

double ComputeDistanceToFlatSurface(Vec3 position, const void* context) {
  return position.z - static_cast<const FlatFields*>(context)->height;
}

double ComputeDistanceToFlatSolid(Vec3 position, const void* context) {
  const FlatFields& fields = *static_cast<const FlatFields*>(context);
  if (!fields.has_solid) {
    return 1.0;
  }
  return math::Dot(fields.solid_normal, position) - fields.solid_offset;
}

// No solid anywhere: the distance to the solid is +1 m.
double ComputeDistanceToNoSolid(Vec3 /*position*/, const void* /*context*/) {
  return 1.0;
}

// 0.3 m/s along x, -0.2 m/s along y, 0.1 m/s along z.
double ComputeSolidNormalVelocity(Vec3 /*face_position*/, Axis axis, const void* /*context*/) {
  switch (axis) {
    case Axis::kX:
      return 0.3;
    case Axis::kY:
      return -0.2;
    case Axis::kZ:
      return 0.1;
  }
  return 0.0;
}

BufferSizes BuildSizesForBlocks(std::uint32_t block_count) {
  return {
      .max_cells = block_count * 64,
      .max_face_pieces = block_count * 240,
      .max_corners = block_count * 125,
      .max_air_pockets = 8,
      .max_free_solids = 3,
      .max_boundary_materials = 2,
  };
}

// A grid with its distance and solid arrays written from functions.
struct Scene {
  grid::TestGrid test_grid;
  SurfaceArrays surface;
  SolidArrays solids;

  [[nodiscard]] LiquidSurfaceInputs BuildInputs(grid::CellBlockRange blocks) const {
    return {
        .grid = &test_grid.grid,
        .blocks = blocks,
        .distance_to_surface = surface.distances(),
        .solids = solids.coverage(),
        .step_start_time = 0.5,
        .step_duration = 0.02,
        .step_try = kStepTry,
    };
  }
};

std::unique_ptr<Scene> BuildSceneOnGrid(
    grid::TestGrid test_grid,
    SurfaceDistanceFunction distance_to_surface,
    SurfaceDistanceFunction distance_to_solid,
    const void* context
) {
  auto surface = BuildSurfaceFromFunction(test_grid.grid, distance_to_surface, context, 0);
  auto solids = BuildSolidFromFunction(test_grid.grid, distance_to_solid, ComputeSolidNormalVelocity, context);
  EXPECT_TRUE(surface.has_value() && solids.has_value());
  if (!surface.has_value() || !solids.has_value()) {
    return nullptr;
  }
  return std::make_unique<Scene>(
      Scene{.test_grid = std::move(test_grid), .surface = std::move(*surface), .solids = std::move(*solids)}
  );
}

// The two grids of the tests: a box of 8 x 8 x 8 cells of 0.05 m from the origin (8 cell blocks of one size level),
// and the box [-0.4, 0.4) m of big cells of 0.2 m whose 8 middle ones are split into cells of 0.1 m (size step).
enum class GridKind : std::uint8_t {
  kBox,  // The box of one size level.
  kSizeStep,  // The box of two size levels.
};

std::expected<grid::TestGrid, grid::GridFailure> BuildGridOfKind(GridKind kind) {
  if (kind == GridKind::kBox) {
    return BuildBoxGrid(RunOn::kCpu, {}, 0.05, {.x = 8, .y = 8, .z = 8});
  }
  return BuildTwoLevelGrid(
      RunOn::kCpu,
      {.x = -0.4, .y = -0.4, .z = -0.4},
      0.1,
      {.x = 4, .y = 4, .z = 4},
      {.low_corner = {.x = -0.2, .y = -0.2, .z = -0.2}, .high_corner = {.x = 0.2, .y = 0.2, .z = 0.2}}
  );
}

// The fields of a case: the liquid plane, and for `has_solid` a flat solid through the middle of the grid, slanted
// along all three axes, with its normal (0.3, -0.5, 0.8) divided by its length.
FlatFields BuildFields(GridKind kind, bool has_solid) {
  FlatFields fields;
  fields.has_solid = has_solid;
  const double length = std::sqrt((0.3 * 0.3) + (0.5 * 0.5) + (0.8 * 0.8));
  fields.solid_normal = {.x = 0.3 / length, .y = -0.5 / length, .z = 0.8 / length};
  const Vec3 through = kind == GridKind::kBox ? Vec3{.x = 0.2, .y = 0.2, .z = 0.2} : Vec3{.x = 0.0, .y = 0.0, .z = 0.0};
  fields.solid_offset = math::Dot(fields.solid_normal, through) + 0.013;
  return fields;
}

// ---- The checks. ----

// The planes of the reference for `fields`: liquid is z <= height, air z >= height, open (outside the solid) is
// dot(normal, point) >= offset.
HalfSpace BuildLiquidSide(const FlatFields& fields) {
  return {.normal = {.x = 0, .y = 0, .z = 1}, .offset = fields.height};
}

HalfSpace BuildAirSide(const FlatFields& fields) {
  return {.normal = {.x = 0, .y = 0, .z = -1}, .offset = -fields.height};
}

HalfSpace BuildOpenSide(const FlatFields& fields) {
  return {.normal = -fields.solid_normal, .offset = -fields.solid_offset};
}

struct ExactVolumes {
  double filled_volume = 0;
  double air_volume = 0;
  double open_volume = 0;
};

ExactVolumes ComputeExactVolumes(const FlatFields& fields, Vec3 low, Vec3 high) {
  Polyhedron open = BuildBox(low, high);
  if (fields.has_solid) {
    open = BuildClippedPolyhedron(open, BuildOpenSide(fields));
  }
  return {
      .filled_volume = ComputeVolume(BuildClippedPolyhedron(open, BuildLiquidSide(fields))),
      .air_volume = ComputeVolume(BuildClippedPolyhedron(open, BuildAirSide(fields))),
      .open_volume = ComputeVolume(open),
  };
}

struct ExactAreas {
  double open_area = 0;
  double air_open_area = 0;
};

// The piece's square: on `axis`, centred at `centre`, `width` wide.
Polygon BuildPieceSquare(Axis axis, Vec3 centre, double width) {
  const int axis_number = static_cast<int>(axis);
  const std::array<double, 3> centres = {centre.x, centre.y, centre.z};
  const int first_axis = axis_number == 0 ? 1 : 0;
  const int second_axis = axis_number == 2 ? 1 : 2;
  const double half = 0.5 * width;
  const double first = centres[first_axis];
  const double second = centres[second_axis];
  const double along = centres[axis_number];
  return {
      BuildPoint(axis_number, along, first - half, second - half),
      BuildPoint(axis_number, along, first + half, second - half),
      BuildPoint(axis_number, along, first + half, second + half),
      BuildPoint(axis_number, along, first - half, second + half),
  };
}

ExactAreas ComputeExactAreas(const FlatFields& fields, Axis axis, Vec3 centre, double width) {
  Polygon open = BuildPieceSquare(axis, centre, width);
  if (fields.has_solid) {
    open = BuildClippedPolygon(open, BuildOpenSide(fields));
  }
  return {
      .open_area = ComputeArea(open),
      .air_open_area = ComputeArea(BuildClippedPolygon(open, BuildAirSide(fields))),
  };
}

struct CheckedCounts {
  std::size_t liquid_cell_count = 0;
  std::size_t partly_filled_cell_count = 0;  // Cells with some liquid and some other part: air or solid.
  std::size_t partly_blocked_piece_count = 0;
};

// Checks every active cell of the call's range against the reference polyhedra.
// NOLINTBEGIN(readability-function-cognitive-complexity)
// clang-tidy: each ASSERT_ and EXPECT_ macro expands to a branch, and the check loops over every cell.
void CheckCells(const Scene& scene, const FlatFields& fields, const GeometrySnapshot& snapshot, CheckedCounts& counts) {
  const grid::GridTables tables = scene.test_grid.grid.tables(RunOn::kCpu);
  const std::uint32_t place_count = tables.block_count * static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
  for (std::uint32_t place = 0; place < place_count; ++place) {
    const grid::CellPlaceIndex cell = {.value = place};
    if (!grid::ComputeIsActiveCellPlace(tables, cell)) {
      continue;
    }
    const double width = grid::ComputeCellWidth(tables.frame, grid::ToSizeLevel(tables, grid::ToCellBlockIndex(cell)));
    const double volume = width * width * width;
    const Vec3 centre = grid::ComputeCellCenter(tables, cell);
    const Vec3 half = {.x = 0.5 * width, .y = 0.5 * width, .z = 0.5 * width};
    const ExactVolumes expected = ComputeExactVolumes(fields, centre - half, centre + half);
    const CellGeometry& actual = snapshot.cells->data()[place];
    const double tolerance = kRelativeTolerance * volume;
    EXPECT_NEAR(actual.filled_volume, expected.filled_volume, tolerance) << "cell place " << place;
    EXPECT_NEAR(actual.air_volume, expected.air_volume, tolerance) << "cell place " << place;
    EXPECT_NEAR(actual.open_volume, expected.open_volume, tolerance) << "cell place " << place;
    EXPECT_NEAR(actual.distance_to_surface, centre.z - fields.height, 1e-15) << "cell place " << place;
    const bool is_filled_clear = std::abs(expected.filled_volume) > kAmbiguousFraction * volume;
    const bool is_open_clear = expected.open_volume > kAmbiguousFraction * volume;
    if (is_filled_clear && centre.z < fields.height) {
      EXPECT_EQ(actual.content, CellContent::kLiquid) << "cell place " << place;
    }
    const bool is_liquid_by_centre = centre.z < fields.height && expected.filled_volume > 0;
    if (is_open_clear && !is_liquid_by_centre) {
      EXPECT_EQ(actual.content, CellContent::kAir) << "cell place " << place;
    }
    if (expected.open_volume == 0.0) {
      EXPECT_EQ(actual.content, CellContent::kSolid) << "cell place " << place;
    }
    counts.liquid_cell_count += actual.content == CellContent::kLiquid ? 1U : 0U;
    const bool has_liquid = expected.filled_volume > kAmbiguousFraction * volume;
    const bool is_all_liquid = expected.filled_volume > (1.0 - kAmbiguousFraction) * volume;
    counts.partly_filled_cell_count += has_liquid && !is_all_liquid ? 1U : 0U;
  }
}

// Checks every kept face piece of the snapshot against the reference polygons, and the solid flow.
void CheckPieces(
    const Scene& scene,
    const FlatFields& fields,
    const GeometrySnapshot& snapshot,
    CheckedCounts& counts
) {
  const grid::GridTables tables = scene.test_grid.grid.tables(RunOn::kCpu);
  const std::uint32_t place_count = tables.block_count * static_cast<std::uint32_t>(grid::kFacePlacesPerBlock);
  for (std::uint32_t place = 0; place < place_count; ++place) {
    const grid::FacePlaceIndex face = {.value = place};
    if (tables.face_piece_kinds[place] == grid::FacePieceKind::kNotAPiece) {
      continue;
    }
    const double area = grid::ComputeFaceArea(tables, face);
    const Axis axis = grid::ToAxis(face);
    const ExactAreas expected =
        ComputeExactAreas(fields, axis, grid::ComputeFacePosition(tables, face), std::sqrt(area));
    const FacePieceGeometry& actual = snapshot.face_pieces->data()[place];
    const double tolerance = kRelativeTolerance * area;
    EXPECT_NEAR(actual.open_area, expected.open_area, tolerance) << "face place " << place;
    EXPECT_NEAR(actual.air_open_area, expected.air_open_area, tolerance) << "face place " << place;
    const double velocity = ComputeSolidNormalVelocity({}, axis, nullptr);
    EXPECT_NEAR(actual.solid_volume_rate, (area - expected.open_area) * velocity, tolerance * std::abs(velocity))
        << "face place " << place;
    const bool is_partly_blocked =
        expected.open_area > kAmbiguousFraction * area && expected.open_area < (1.0 - kAmbiguousFraction) * area;
    counts.partly_blocked_piece_count += is_partly_blocked ? 1U : 0U;
  }
}
// NOLINTEND(readability-function-cognitive-complexity)

// The ends and the pressure distance of every piece follow the two cells across it, by the table of FindLiquidSurface,
// written here from the snapshot's cell contents and centre distances.
// NOLINTBEGIN(readability-function-cognitive-complexity)
// clang-tidy: each ASSERT_ and EXPECT_ macro expands to a branch, and the check loops over every piece.
void CheckEnds(const Scene& scene, const GeometrySnapshot& snapshot) {
  const grid::GridTables tables = scene.test_grid.grid.tables(RunOn::kCpu);
  const std::uint32_t place_count = tables.block_count * static_cast<std::uint32_t>(grid::kFacePlacesPerBlock);
  std::size_t liquid_to_air_count = 0;
  std::size_t liquid_to_liquid_count = 0;
  for (std::uint32_t place = 0; place < place_count; ++place) {
    const grid::FacePlaceIndex face = {.value = place};
    if (tables.face_piece_kinds[place] == grid::FacePieceKind::kNotAPiece) {
      continue;
    }
    const grid::CellPlaceIndex low = grid::FindCellLow(tables, face);
    const grid::CellPlaceIndex high = grid::FindCellHigh(tables, face);
    const bool has_low = low.value != grid::kNoIndex;
    const bool has_high = high.value != grid::kNoIndex;
    const bool is_low_liquid = has_low && snapshot.cells->data()[low.value].content == CellContent::kLiquid;
    const bool is_high_liquid = has_high && snapshot.cells->data()[high.value].content == CellContent::kLiquid;
    const FacePieceGeometry& piece = snapshot.face_pieces->data()[place];
    const double centre_distance = grid::ComputeCellCenterDistance(tables, face);
    if (!is_low_liquid && !is_high_liquid) {
      EXPECT_EQ(piece.ends, FacePieceEnds::kNoLiquid) << "face place " << place;
      continue;
    }
    const bool is_other_solid = is_low_liquid
        ? has_high && snapshot.cells->data()[high.value].content == CellContent::kSolid
        : has_low && snapshot.cells->data()[low.value].content == CellContent::kSolid;
    if (piece.open_area == 0.0 || is_other_solid) {
      EXPECT_EQ(piece.ends, FacePieceEnds::kLiquidToSolid) << "face place " << place;
    } else if (is_low_liquid && is_high_liquid) {
      EXPECT_EQ(piece.ends, FacePieceEnds::kLiquidToLiquid) << "face place " << place;
      EXPECT_EQ(piece.pressure_distance, centre_distance) << "face place " << place;
      ++liquid_to_liquid_count;
    } else {
      EXPECT_EQ(piece.ends, FacePieceEnds::kLiquidToAir) << "face place " << place;
      const grid::CellPlaceIndex liquid = is_low_liquid ? low : high;
      const grid::CellPlaceIndex other = is_low_liquid ? high : low;
      double expected_share = 1.0;
      if (other.value != grid::kNoIndex) {
        const double liquid_distance = snapshot.cells->data()[liquid.value].distance_to_surface;
        const double other_distance = snapshot.cells->data()[other.value].distance_to_surface;
        expected_share = std::clamp(liquid_distance / (liquid_distance - other_distance), kMinLiquidShare, 1.0);
        if (!(other_distance > liquid_distance)) {
          expected_share = 1.0;
        }
      }
      EXPECT_NEAR(piece.liquid_share, expected_share, 1e-12) << "face place " << place;
      EXPECT_NEAR(piece.pressure_distance, expected_share * centre_distance, 1e-12) << "face place " << place;
      ++liquid_to_air_count;
    }
  }
  EXPECT_GT(liquid_to_air_count, 0U);
  EXPECT_GT(liquid_to_liquid_count, 0U);
}
// NOLINTEND(readability-function-cognitive-complexity)

// Builds the scene of `kind` with `has_solid`, runs FindLiquidSurface over every block, checks the result against the
// exact values and counts what the scene holds into `counts`.
void CheckFlatScene(GridKind kind, bool has_solid, CheckedCounts& counts) {
  FlatFields fields = BuildFields(kind, has_solid);
  auto test_grid = BuildGridOfKind(kind);
  ASSERT_TRUE(test_grid.has_value());
  const std::unique_ptr<Scene> scene =
      BuildSceneOnGrid(std::move(*test_grid), ComputeDistanceToFlatSurface, ComputeDistanceToFlatSolid, &fields);
  ASSERT_NE(scene, nullptr);
  auto held = BuildHeldPressureBuffers(BuildSizesForBlocks(scene->test_grid.grid.counts().cell_blocks), RunOn::kCpu);
  ASSERT_TRUE(held.has_value());

  const std::expected<GeometrySnapshot, PressureFailure> snapshot =
      FindLiquidSurface(scene->BuildInputs(scene->test_grid.grid.all_blocks()), *held->buffers);

  ASSERT_TRUE(snapshot.has_value());
  CheckCells(*scene, fields, *snapshot, counts);
  CheckPieces(*scene, fields, *snapshot, counts);
  CheckEnds(*scene, *snapshot);
}

// The scenes must hold what the checks look for: liquid cells, cells the plane cuts, and with a solid, pieces it cuts.
TEST(FindLiquidSurface, FlatSurface_VolumesAndAreasExact) {
  for (const GridKind kind : {GridKind::kBox, GridKind::kSizeStep}) {
    CheckedCounts counts;
    CheckFlatScene(kind, false, counts);
    EXPECT_GT(counts.liquid_cell_count, 8U);
    EXPECT_GT(counts.partly_filled_cell_count, 8U);
  }
}

TEST(FindLiquidSurface, FlatSurfaceSlantedSolid_MatchesPolyhedra) {
  for (const GridKind kind : {GridKind::kBox, GridKind::kSizeStep}) {
    CheckedCounts counts;
    CheckFlatScene(kind, true, counts);
    EXPECT_GT(counts.liquid_cell_count, 8U);
    EXPECT_GT(counts.partly_filled_cell_count, 8U);
    EXPECT_GT(counts.partly_blocked_piece_count, 8U);
  }
}

// ---- A big face and its four pieces. ----

// A field of two coordinates across a face, linear on each of the triangles {0,1,3} and {0,2,3} of the face's four
// corner values: across_first and across_second are the two axes across the face, in x, y, z order, measured from the
// face's low corner in units of its width; the field does not depend on the coordinate along the axis.
struct CreaseField {
  Axis axis = Axis::kX;
  // m, at the face's corners 0 to 3: bit 0 the high first-across side, bit 1 the high second-across side.
  std::array<double, 4> corner_value = {};
  double low_u = 0;  // m, world.
  double low_v = 0;  // m, world.
  double width = 0;  // m, of the big face.
};

double ComputeCreaseValue(const CreaseField& field, double across_first, double across_second) {
  const double unit_u = (across_first - field.low_u) / field.width;
  const double unit_v = (across_second - field.low_v) / field.width;
  if (unit_u >= unit_v) {
    return ((1.0 - unit_u) * field.corner_value[0]) + ((unit_u - unit_v) * field.corner_value[1])
        + (unit_v * field.corner_value[3]);
  }
  return ((1.0 - unit_v) * field.corner_value[0]) + ((unit_v - unit_u) * field.corner_value[2])
      + (unit_u * field.corner_value[3]);
}

// The context of the two crease fields of one scene: one for the distance to the solid, one for the surface.
struct CreaseFields {
  CreaseField solid;
  CreaseField surface;
};

Vec3 ToWorld(Axis axis, double along, double across_first, double across_second) {
  return BuildPoint(static_cast<int>(axis), along, across_first, across_second);
}

// across_first and across_second of a point: its two coordinates across `axis`, in x, y, z order.
void ToAcrossCoordinates(Axis axis, Vec3 position, double& across_first, double& across_second) {
  if (axis == Axis::kX) {
    across_first = position.y;
    across_second = position.z;
  } else if (axis == Axis::kY) {
    across_first = position.x;
    across_second = position.z;
  } else {
    across_first = position.x;
    across_second = position.y;
  }
}

double ComputeDistanceToCreaseSolid(Vec3 position, const void* context) {
  const CreaseField& field = static_cast<const CreaseFields*>(context)->solid;
  double across_first = 0;
  double across_second = 0;
  ToAcrossCoordinates(field.axis, position, across_first, across_second);
  return ComputeCreaseValue(field, across_first, across_second);
}

double ComputeDistanceToCreaseSurface(Vec3 position, const void* context) {
  const CreaseField& field = static_cast<const CreaseFields*>(context)->surface;
  double across_first = 0;
  double across_second = 0;
  ToAcrossCoordinates(field.axis, position, across_first, across_second);
  return ComputeCreaseValue(field, across_first, across_second);
}

// The half space where `field` is above 0, on the triangle of corners {0,1,3} (triangle 0) or {0,2,3} (triangle 1),
// in world coordinates: the field is linear there, g = value0 + change_first (across_first - low_u) / w + change_second
// (across_second - low_v) / w.
HalfSpace BuildAboveZeroOnTriangle(const CreaseField& field, int triangle) {
  const double change_first =
      triangle == 0 ? field.corner_value[1] - field.corner_value[0] : field.corner_value[3] - field.corner_value[2];
  const double change_second =
      triangle == 0 ? field.corner_value[3] - field.corner_value[1] : field.corner_value[2] - field.corner_value[0];
  const double slope_u = change_first / field.width;
  const double slope_v = change_second / field.width;
  const Vec3 normal = ToWorld(field.axis, 0.0, -slope_u, -slope_v);
  const double offset = field.corner_value[0] - (slope_u * field.low_u) - (slope_v * field.low_v);
  return {.normal = normal, .offset = offset};
}

// The big face's triangle `triangle` as a polygon at `along`.
Polygon BuildBigTriangle(const CreaseField& field, double along, int triangle) {
  const double u0 = field.low_u;
  const double v0 = field.low_v;
  const double u1 = u0 + field.width;
  const double v1 = v0 + field.width;
  if (triangle == 0) {
    return {ToWorld(field.axis, along, u0, v0), ToWorld(field.axis, along, u1, v0), ToWorld(field.axis, along, u1, v1)};
  }
  return {ToWorld(field.axis, along, u0, v0), ToWorld(field.axis, along, u0, v1), ToWorld(field.axis, along, u1, v1)};
}

// The areas of the big face's own two triangles, from the polygons of the crease fields.
ExactAreas ComputeBigFaceAreas(const CreaseFields& fields, double along) {
  ExactAreas areas;
  for (int triangle = 0; triangle < 2; ++triangle) {
    const Polygon open = BuildClippedPolygon(
        BuildBigTriangle(fields.solid, along, triangle),
        BuildAboveZeroOnTriangle(fields.solid, triangle)
    );
    const Polygon air_open = BuildClippedPolygon(open, BuildAboveZeroOnTriangle(fields.surface, triangle));
    areas.open_area += ComputeArea(open);
    areas.air_open_area += ComputeArea(air_open);
  }
  return areas;
}

// The area where both fields are above 0 on the triangles of the other diagonal, {0,1,2} and {1,2,3}, where each field
// is the linear interpolation of its three corner values: what a big face cut on the other diagonal would get.
ExactAreas ComputeBigFaceAreasOnOtherDiagonal(const CreaseFields& fields, double along) {
  const double u0 = fields.solid.low_u;
  const double v0 = fields.solid.low_v;
  const double u1 = u0 + fields.solid.width;
  const double v1 = v0 + fields.solid.width;
  const double width = fields.solid.width;
  const std::array<Polygon, 2> triangles = {
      Polygon{
          ToWorld(fields.solid.axis, along, u0, v0),
          ToWorld(fields.solid.axis, along, u1, v0),
          ToWorld(fields.solid.axis, along, u0, v1),
      },
      Polygon{
          ToWorld(fields.solid.axis, along, u1, v0),
          ToWorld(fields.solid.axis, along, u0, v1),
          ToWorld(fields.solid.axis, along, u1, v1),
      },
  };
  // The linear field on triangle {0,1,2}: value0 + change_first unit_u + change_second unit_v with change_first =
  // value1 - value0, change_second = value2 - value0; on {1,2,3}: value3 + change_first (unit_u - 1) + change_second
  // (unit_v - 1) with change_first = value3 - value2 and change_second = value3 - value1.
  ExactAreas areas;
  for (int triangle = 0; triangle < 2; ++triangle) {
    Polygon open = triangles[triangle];
    Polygon air_open;
    for (int field_number = 0; field_number < 2; ++field_number) {
      const CreaseField& field = field_number == 0 ? fields.solid : fields.surface;
      const double* value = field.corner_value.data();
      const double change_first = triangle == 0 ? value[1] - value[0] : value[3] - value[2];
      const double change_second = triangle == 0 ? value[2] - value[0] : value[3] - value[1];
      const double base = triangle == 0 ? value[0] : value[3] - change_first - change_second;
      const double slope_u = change_first / width;
      const double slope_v = change_second / width;
      const HalfSpace above_zero = {
          .normal = ToWorld(field.axis, 0.0, -slope_u, -slope_v),
          .offset = base - (slope_u * u0) - (slope_v * v0),
      };
      if (field_number == 0) {
        open = BuildClippedPolygon(open, above_zero);
      } else {
        air_open = BuildClippedPolygon(open, above_zero);
      }
    }
    areas.open_area += ComputeArea(open);
    areas.air_open_area += ComputeArea(air_open);
  }
  return areas;
}

// The four pieces on the plane `along` of `axis` whose centres lie in the big face's square: the face places.
std::vector<std::uint32_t> FindPiecesOfBigFace(const grid::GridTables& tables, const CreaseField& field, double along) {
  std::vector<std::uint32_t> places;
  const std::uint32_t place_count = tables.block_count * static_cast<std::uint32_t>(grid::kFacePlacesPerBlock);
  for (std::uint32_t place = 0; place < place_count; ++place) {
    const grid::FacePlaceIndex face = {.value = place};
    if (tables.face_piece_kinds[place] != grid::FacePieceKind::kBetweenCells || grid::ToAxis(face) != field.axis) {
      continue;
    }
    const Vec3 centre = grid::ComputeFacePosition(tables, face);
    double across_first = 0;
    double across_second = 0;
    ToAcrossCoordinates(field.axis, centre, across_first, across_second);
    const double position_along = ReadCoordinate(centre, field.axis);
    const bool is_in_face = std::abs(position_along - along) < 1e-9 && across_first > field.low_u
        && across_first < field.low_u + field.width && across_second > field.low_v
        && across_second < field.low_v + field.width;
    if (is_in_face) {
      places.push_back(place);
    }
  }
  return places;
}

// NOLINTBEGIN(readability-function-cognitive-complexity)
// clang-tidy: each ASSERT_ and EXPECT_ macro expands to a branch.
TEST(FindLiquidSurface, BigFace_EqualsSumOfItsFourPieces) {
  // The faces at 0.2 m of the box [-0.2, 0.2)^3 of cells of 0.1 m: on each axis, the big face of the cell of 0.2 m
  // beyond it, [-0.2, 0) m across, is four pieces of 0.1 m. The fields are linear on the triangles {0,1,3} and
  // {0,2,3} of the big face and read on the lattice of 0.1 m, so each piece, cut on its own diagonal, which is parallel
  // to the big diagonal, lies inside one big triangle.
  const double along = 0.2;
  for (const Axis axis : {Axis::kX, Axis::kY, Axis::kZ}) {
    CreaseFields fields;
    fields.solid = {
        .axis = axis,
        .corner_value = {-0.03, 0.05, -0.02, 0.04},
        .low_u = -0.2,
        .low_v = -0.2,
        .width = 0.2,
    };
    fields.surface = {
        .axis = axis,
        .corner_value = {-0.03, -0.02, 0.05, 0.04},
        .low_u = -0.2,
        .low_v = -0.2,
        .width = 0.2,
    };
    auto test_grid = BuildGridOfKind(GridKind::kSizeStep);
    ASSERT_TRUE(test_grid.has_value());
    const std::unique_ptr<Scene> scene =
        BuildSceneOnGrid(std::move(*test_grid), ComputeDistanceToCreaseSurface, ComputeDistanceToCreaseSolid, &fields);
    ASSERT_NE(scene, nullptr);
    auto held = BuildHeldPressureBuffers(BuildSizesForBlocks(scene->test_grid.grid.counts().cell_blocks), RunOn::kCpu);
    ASSERT_TRUE(held.has_value());

    const std::expected<GeometrySnapshot, PressureFailure> snapshot =
        FindLiquidSurface(scene->BuildInputs(scene->test_grid.grid.all_blocks()), *held->buffers);

    ASSERT_TRUE(snapshot.has_value());
    const grid::GridTables tables = scene->test_grid.grid.tables(RunOn::kCpu);
    const std::vector<std::uint32_t> pieces = FindPiecesOfBigFace(tables, fields.solid, along);
    ASSERT_EQ(pieces.size(), 4U);
    ExactAreas sum;
    for (const std::uint32_t place : pieces) {
      sum.open_area += snapshot->face_pieces->data()[place].open_area;
      sum.air_open_area += snapshot->face_pieces->data()[place].air_open_area;
    }
    const ExactAreas big_face = ComputeBigFaceAreas(fields, along);
    const ExactAreas other_diagonal = ComputeBigFaceAreasOnOtherDiagonal(fields, along);
    const double big_area = fields.solid.width * fields.solid.width;
    EXPECT_NEAR(sum.open_area, big_face.open_area, kRelativeTolerance * big_area);
    EXPECT_NEAR(sum.air_open_area, big_face.air_open_area, kRelativeTolerance * big_area);
    // The scene tells the two diagonals apart: a big face cut on the other diagonal would not equal the pieces.
    EXPECT_GT(std::abs(other_diagonal.open_area - sum.open_area), 1e-4 * big_area);
    EXPECT_GT(std::abs(other_diagonal.air_open_area - sum.air_open_area), 1e-4 * big_area);
    EXPECT_GT(sum.open_area, 0.1 * big_area);
    EXPECT_LT(sum.open_area, 0.9 * big_area);
  }
}
// NOLINTEND(readability-function-cognitive-complexity)

// ---- Two ranges and one range. ----

std::vector<std::uint64_t>
ReadCellWords(const GeometrySnapshot& snapshot, std::uint32_t first_block, std::uint32_t count) {
  const std::size_t first = std::size_t{first_block} * static_cast<std::size_t>(grid::kCellPlacesPerBlock);
  const std::size_t size = std::size_t{count} * static_cast<std::size_t>(grid::kCellPlacesPerBlock);
  return ToFieldWords(std::span<const CellGeometry>(snapshot.cells->data() + first, size));
}

std::vector<std::uint64_t>
ReadPieceWords(const GeometrySnapshot& snapshot, std::uint32_t first_block, std::uint32_t count) {
  const std::size_t first = std::size_t{first_block} * static_cast<std::size_t>(grid::kFacePlacesPerBlock);
  const std::size_t size = std::size_t{count} * static_cast<std::size_t>(grid::kFacePlacesPerBlock);
  return ToFieldWords(std::span<const FacePieceGeometry>(snapshot.face_pieces->data() + first, size));
}

// The pieces whose liquid share was raised, counted by the whole call and by the two ranges' calls.
struct RaisedShareCounts {
  std::uint32_t whole = 0;
  std::uint32_t two_ranges = 0;
};

// Runs one call over every block and two calls over the two halves of the blocks, on buffers of their own, and checks
// that each range holds the bits of the whole call. Counts the raised shares into `raised`.
void CheckTwoRangesAgainstOneRange(GridKind kind, RaisedShareCounts& raised) {
  FlatFields fields = BuildFields(kind, true);
  auto test_grid = BuildGridOfKind(kind);
  ASSERT_TRUE(test_grid.has_value());
  const std::unique_ptr<Scene> scene =
      BuildSceneOnGrid(std::move(*test_grid), ComputeDistanceToFlatSurface, ComputeDistanceToFlatSolid, &fields);
  ASSERT_NE(scene, nullptr);
  const std::uint32_t block_count = scene->test_grid.grid.counts().cell_blocks;
  const std::uint32_t first_count = block_count / 2;
  const std::uint32_t second_count = block_count - first_count;
  const BufferSizes sizes = BuildSizesForBlocks(block_count);
  auto whole = BuildHeldPressureBuffers(sizes, RunOn::kCpu);
  auto first = BuildHeldPressureBuffers(sizes, RunOn::kCpu);
  auto second = BuildHeldPressureBuffers(sizes, RunOn::kCpu);
  ASSERT_TRUE(whole.has_value() && first.has_value() && second.has_value());

  const auto one_call = FindLiquidSurface(scene->BuildInputs(scene->test_grid.grid.all_blocks()), *whole->buffers);
  const auto first_call =
      FindLiquidSurface(scene->BuildInputs({.first_block = 0, .block_count = first_count}), *first->buffers);
  const auto second_call = FindLiquidSurface(
      scene->BuildInputs({.first_block = first_count, .block_count = second_count}),
      *second->buffers
  );

  ASSERT_TRUE(one_call.has_value() && first_call.has_value() && second_call.has_value());
  EXPECT_EQ(ReadCellWords(*first_call, 0, first_count), ReadCellWords(*one_call, 0, first_count));
  EXPECT_EQ(
      ReadCellWords(*second_call, first_count, second_count),
      ReadCellWords(*one_call, first_count, second_count)
  );
  EXPECT_EQ(ReadPieceWords(*first_call, 0, first_count), ReadPieceWords(*one_call, 0, first_count));
  EXPECT_EQ(
      ReadPieceWords(*second_call, first_count, second_count),
      ReadPieceWords(*one_call, first_count, second_count)
  );
  raised.whole = one_call->lengthened_distance_count;
  raised.two_ranges = first_call->lengthened_distance_count + second_call->lengthened_distance_count;
}

TEST(FindLiquidSurface, TwoRangesEqualOneRange_SameFields) {
  for (const GridKind kind : {GridKind::kBox, GridKind::kSizeStep}) {
    RaisedShareCounts raised;
    CheckTwoRangesAgainstOneRange(kind, raised);
    EXPECT_EQ(raised.two_ranges, raised.whole);
  }
}

// ---- No liquid. ----

// NOLINTBEGIN(readability-function-cognitive-complexity)
// clang-tidy: each ASSERT_ and EXPECT_ macro expands to a branch.
// The check of AllZeroMask_IsNoLiquid on the grid that `no_liquid_case` names.
void CheckAllZeroMaskOnGrid(const DistanceCase& no_liquid_case) {
  auto built = BuildDistanceScene(RunOn::kCpu, no_liquid_case);
  ASSERT_TRUE(built.has_value());
  DistanceScene& scene = **built;
  auto distances = ComputeDistanceToSurface(BuildDistanceInputs(scene), *scene.held.buffers);
  ASSERT_TRUE(distances.has_value());
  auto solids = BuildSolidFromFunction(*scene.grid, ComputeDistanceToNoSolid, nullptr, nullptr);
  ASSERT_TRUE(solids.has_value());
  const LiquidSurfaceInputs inputs = {
      .grid = scene.grid,
      .blocks = scene.grid->all_blocks(),
      .distance_to_surface = *distances,
      .solids = solids->coverage(),
      .step_duration = 0.01,
      .step_try = kStepTry,
  };

  const std::expected<GeometrySnapshot, PressureFailure> snapshot = FindLiquidSurface(inputs, *scene.held.buffers);

  ASSERT_TRUE(snapshot.has_value());
  const grid::GridTables tables = scene.grid->tables(RunOn::kCpu);
  std::size_t active_cell_count = 0;
  for (std::uint32_t place = 0; place < tables.block_count * static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
       ++place) {
    if (!grid::ComputeIsActiveCellPlace(tables, {.value = place})) {
      continue;
    }
    ++active_cell_count;
    EXPECT_EQ(snapshot->cells->data()[place].content, CellContent::kAir) << "cell place " << place;
    EXPECT_EQ(snapshot->cells->data()[place].filled_volume, 0.0) << "cell place " << place;
  }
  EXPECT_GT(active_cell_count, 0U);
  for (std::uint32_t place = 0; place < tables.block_count * static_cast<std::uint32_t>(grid::kFacePlacesPerBlock);
       ++place) {
    EXPECT_EQ(snapshot->face_pieces->data()[place].ends, FacePieceEnds::kNoLiquid) << "face place " << place;
  }
  EXPECT_EQ(snapshot->lengthened_distance_count, 0U);

  SurfaceDistanceInputs by_material = BuildDistanceInputs(scene);
  by_material.material_index = 0;
  const auto one_material = ComputeDistanceToSurface(by_material, *scene.held.buffers);
  ASSERT_FALSE(one_material.has_value());
  EXPECT_EQ(one_material.error().error, PressureError::kBadInput);
}

TEST(FindLiquidSurface, AllZeroMask_IsNoLiquid) {
  // The case of particles that no counted material owns: the distance is the cap everywhere, so FindLiquidSurface finds
  // every active cell open and in air, and no face piece with liquid. With a material index the distance call fails.
  // The case runs on the box grid and on the grid of two size levels.
  const std::vector<DistanceCase> cases = BuildDistanceCases();
  const auto no_liquid_case = std::ranges::find_if(cases, [](const DistanceCase& distance_case) {
    const bool is_none_counted = std::ranges::all_of(distance_case.material_is_counted, [](std::uint8_t counted) {
      return counted == 0;
    });
    return is_none_counted && distance_case.material_index == kAllLiquidMaterials;
  });
  ASSERT_NE(no_liquid_case, cases.end());
  for (const DistanceGridKind grid_kind : {DistanceGridKind::kBox, DistanceGridKind::kTwoSizeLevels}) {
    DistanceCase on_this_grid = *no_liquid_case;
    on_this_grid.grid_kind = grid_kind;
    CheckAllZeroMaskOnGrid(on_this_grid);
  }
}
// NOLINTEND(readability-function-cognitive-complexity)

// NOLINTEND(readability-suspicious-call-argument)
// NOLINTEND(bugprone-easily-swappable-parameters, readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::pressure
