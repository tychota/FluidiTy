#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <iostream>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/cell_block_range.h"
#include "fluidity/grid/cell_corners.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_piece.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_piece_support.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/grid/touching_cells.h"
#include "fluidity/particles/add_particles.h"
#include "fluidity/particles/group_particles_by_block.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particles.h"
#include "fluidity/particles/particles_try.h"
#include "fluidity/particles/testing/particles_support.h"
#include "fluidity/pressure/distance_to_surface_steps.h"
#include "fluidity/pressure/liquid_surface.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/smoothed_distance_math.h"
#include "fluidity/pressure/surface_tension.h"
#include "fluidity/pressure/testing/corner_places_reference.h"
#include "fluidity/pressure/testing/curvature_cells_reference.h"
#include "fluidity/pressure/testing/distance_to_surface_scenes.h"
#include "fluidity/pressure/testing/drop_scenes.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

constexpr std::size_t kGridCount = 10;  // The first 10 of the 200 random grids of 4 size levels in [0, 3)^3 m.
constexpr std::size_t kClosedBoxGridCount = 4;  // The first 4 of them, for each lid height of the closed box.
constexpr std::uint32_t kMaxLatticeGridBlocks = 50;  // The lattice check scans every particle at every place.
constexpr std::size_t kLatticeGridCount = 3;  // Grids of at most that many blocks the lattice check runs on.
constexpr double kPlaneZLimit = 1.0;  // m: the cells with centre below it hold 8 particles each.
constexpr double kEveryCellZLimit = 100.0;  // m: every cell holds particles.
constexpr double kRadiusInWidths = 0.5;
constexpr double kSurfaceTension = 0.0728;  // N/m.
constexpr double kSmoothedDistanceTolerance = 1e-12;  // m: the sums of the walk and of the scan differ in order only.

std::vector<particles::MaterialParticlesSettings> BuildTwoLiquids() {
  return {
      {.material_id = 1, .ingredient_count = 1, .max_particle_count = particles::kTestMaxParticleCount},
      {.material_id = 2, .ingredient_count = 1, .max_particle_count = particles::kTestMaxParticleCount},
  };
}

BufferSizes BuildSizesForBlocks(std::uint32_t block_count) {
  return {
      .max_cells = block_count * 64,
      .max_face_pieces = block_count * 240,
      .max_corners = block_count * 125,
      .max_air_pockets = 8,
      .max_free_solids = 3,
      .max_free_solid_pushes = 64,
      .max_boundary_materials = 2,
      .size_level_count = 1,
  };
}

std::uint64_t ToBits(double value) {
  return std::bit_cast<std::uint64_t>(value);
}

// The distance to the surface of the particles of `fields` at `point`, in m, not capped: the definition, scanning every
// particle, with a radius from the width of the particle's own size level.
double ComputeDistanceByScan(const particles::ParticleFields& fields, const grid::GridFrame& frame, Vec3 point) {
  double distance = 1e30;
  for (std::size_t particle = 0; particle < fields.particle_count; ++particle) {
    const Vec3 offset = point - fields.position[particle];
    const double width = grid::ComputeCellWidth(frame, particles::ToSizeLevel(fields.size_level[particle]));
    const double length = std::sqrt((offset.x * offset.x) + (offset.y * offset.y) + (offset.z * offset.z));
    distance = std::min(distance, length - (kRadiusInWidths * width));
  }
  return distance;
}

// The distance cap at `point`, in m: 2 widths of the smallest cells (the largest size level value) of the blocks whose
// lattice holds the point, active cell places or not, which is the size level of the block that stores a corner at the
// point. 0 when no block holds it.
double ComputeCapAt(const grid::GridTables& tables, Vec3 point) {
  constexpr double kTouchTolerance = 1e-9;  // m, far below the cell widths of the grids and far above rounding.
  double smallest_width = 0;
  const std::uint32_t place_count = tables.block_count * static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
  for (std::uint32_t place = 0; place < place_count; ++place) {
    const grid::CellPlaceIndex cell = {.value = place};
    const double width = grid::ComputeCellWidth(tables.frame, grid::ToSizeLevel(tables, grid::ToCellBlockIndex(cell)));
    const Vec3 centre = grid::ComputeCellCenter(tables, cell);
    const double reach = (width / 2) + kTouchTolerance;
    const bool is_on_box = std::abs(point.x - centre.x) <= reach && std::abs(point.y - centre.y) <= reach
        && std::abs(point.z - centre.z) <= reach;
    if (is_on_box && (smallest_width == 0 || width < smallest_width)) {
      smallest_width = width;
    }
  }
  return 2.0 * smallest_width;
}

// The solid of a scene of the random grids, which fill the box [0, 3)^3 m.
enum class WallKind : std::uint8_t {
  kNone,  // No solid: every face is open.
  // The sheets of an open-top box on the four sides and the floor, as the box scenes have them, and a sheet across the
  // box at z = `lid_height` m: a face piece on one of them has no open area, on the grid edge or inside the grid.
  kBoxWithALid,
  // A solid above the height `lid_height` m, no sheet: the solid distance is lid_height - z, 0 on the lid plane and
  // negative in the solid. The lid lies off the grid planes, so a cell just under it may have its neighbour above it
  // with the centre inside the solid while the face piece between them is open.
  kSolidLid,
};

constexpr double kBoxSideLength = 3.0;  // m: the random grids fill the box [0, 3)^3 m.

// The distance (m) to the sheets of the box with a lid at the height `context` points at (a `const double*`, m).
double ComputeDistanceToBoxWithALid(Vec3 position, const void* context) {
  const contact::DomainBox box = {
      .low_corner = {.x = 0.0, .y = 0.0, .z = 0.0},
      .high_corner = {.x = kBoxSideLength, .y = kBoxSideLength, .z = kBoxSideLength},
  };
  const double to_lid = std::abs(position.z - *static_cast<const double*>(context));
  return std::min(DistanceToOpenTopBox(position, &box), to_lid);
}

// The distance (m) to the solid above the height `context` points at (a `const double*`, m): negative above it.
double ComputeDistanceToSolidLid(Vec3 position, const void* context) {
  return *static_cast<const double*>(context) - position.z;
}

// What a test knows about the walls of a scene, from the walls' places and not from the solid distance: the planes of
// the walls on each axis (m, world), whether the unit face centred at a point is on one (a solid closes it), and
// whether the centre of a cell is inside a solid.
struct KnownWalls {
  bool has_walls = false;
  std::array<std::vector<double>, 3> planes;
  ClosedFaceFunction is_face_closed;
  SolidCentreFunction is_centre_in_solid;
};

KnownWalls BuildKnownWalls(WallKind kind, double lid_height) {
  if (kind == WallKind::kNone) {
    return {};
  }
  if (kind == WallKind::kSolidLid) {
    // Only the z faces of the liquid cells beside the lid can be closed (a face piece is closed when all four corners
    // are in the solid: the same height); the x and y faces of a liquid cell reach down below the lid, so stay open.
    return {
        .has_walls = true,
        .planes = {{{}, {}, {lid_height}}},
        .is_face_closed =
            [lid_height](Vec3 face_centre, int axis) {
              return axis == 2 && face_centre.z >= lid_height;
            },
        .is_centre_in_solid =
            [lid_height](Vec3 cell_centre) {
              return cell_centre.z >= lid_height;
            },
    };
  }
  return {
      .has_walls = true,
      .planes = {{{0.0, kBoxSideLength}, {0.0, kBoxSideLength}, {0.0, lid_height}}},
      .is_face_closed =
          [lid_height](Vec3 face_centre, int axis) {
            if (axis == 0) {
              return face_centre.x == 0.0 || face_centre.x == kBoxSideLength;
            }
            if (axis == 1) {
              return face_centre.y == 0.0 || face_centre.y == kBoxSideLength;
            }
            return face_centre.z == 0.0 || face_centre.z == lid_height;
          },
      .is_centre_in_solid = {},
  };
}

// One grid with its particles and buffers.
struct GridScene {
  const grid::StaggeredGrid* whole = nullptr;
  grid::GridFrame frame{};
  std::vector<grid::CellId> cells;
  CellEighthParticles eighths;
  PressureBuffersHeld held;
  SolidArrays solid;  // The solid of the scene's WallKind.
  double lid_height = 0;  // m, the height of the lid when the scene has one.
};

// Builds random grid `grid_index` with 8 particles of material 0 in each cell whose centre is below `z_limit`; null
// when a build fails.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: a grid number and a height in m; the names say which is which and the types convert only by value.
std::unique_ptr<GridScene>
BuildGridScene(std::size_t grid_index, double z_limit, WallKind wall_kind = WallKind::kNone, double lid_height = 0.0) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  const grid::RandomGridsWithCheckers& random_grids = grid::FindRandomGridsWithCheckers();
  const grid::StaggeredGrid& whole = random_grids.grids.at(grid_index).grid;
  const std::vector<particles::MaterialParticlesSettings> materials = BuildTwoLiquids();
  auto eighths = BuildCellEighthParticles(RunOn::kCpu, whole, z_limit, materials);
  auto held = BuildHeldPressureBuffers(BuildSizesForBlocks(whole.counts().cell_blocks), RunOn::kCpu);
  // The solid's function reads the lid height while the solid is built.
  const auto distance_to_solid =
      wall_kind == WallKind::kBoxWithALid ? ComputeDistanceToBoxWithALid : ComputeDistanceToSolidLid;
  auto solid = wall_kind == WallKind::kNone
      ? BuildSolidFromFunction(whole, ComputeDistanceToAbsentSolid, nullptr, nullptr)
      : BuildSolidFromFunction(whole, distance_to_solid, nullptr, &lid_height);
  EXPECT_TRUE(eighths.has_value() && held.has_value() && solid.has_value()) << "grid " << grid_index;
  if (!eighths.has_value() || !held.has_value() || !solid.has_value()) {
    return nullptr;
  }
  return std::make_unique<GridScene>(GridScene{
      .whole = &whole,
      .frame = random_grids.frames.at(grid_index),
      .cells = random_grids.cell_lists.at(grid_index),
      .eighths = std::move(*eighths),
      .held = std::move(*held),
      .solid = std::move(*solid),
      .lid_height = lid_height,
  });
}

SurfaceDistanceInputs BuildInputs(const GridScene& scene, std::span<const std::uint8_t> mask) {
  return {
      .grid = scene.whole,
      .blocks = scene.whole->all_blocks(),
      .particles_try = &scene.eighths.particles_try,
      .material_is_counted = mask,
      .particle_radius_in_cell_widths = kRadiusInWidths,
      .surface_tension_max = kSurfaceTension,
      .solids = scene.solid.coverage(),
  };
}

particles::ParticleFields ReadMaterialZero(const GridScene& scene) {
  const auto fields = particles::BuildFieldsToRead(scene.eighths.particles_try, 0, scene.whole->all_blocks());
  EXPECT_TRUE(fields.has_value());
  return fields.has_value() ? *fields : particles::ParticleFields{};
}

// A grid piece of every block of `whole`, with the memory it lives in.
struct WholeGridPiece {
  std::optional<grid::PieceBuffersRoom> room;
  std::optional<grid::GridPiece> piece;
};

std::unique_ptr<WholeGridPiece> BuildPieceOfAllBlocks(const grid::StaggeredGrid& whole) {
  auto held = std::make_unique<WholeGridPiece>();
  const std::expected<grid::RangeWithBorder, grid::GridFailure> range_with_border =
      grid::BuildRangeWithBorder(whole, whole.all_blocks());
  EXPECT_TRUE(range_with_border.has_value());
  std::optional<grid::PieceBuffersRoom> room = grid::BuildPieceBuffersRoom(whole.counts().cell_blocks);
  EXPECT_TRUE(room.has_value());
  if (!range_with_border.has_value() || !room.has_value()) {
    return held;
  }
  held->room.emplace(std::move(*room));
  auto built = grid::BuildGridPiece(whole, whole.all_blocks(), range_with_border->border_blocks, held->room->buffers);
  EXPECT_TRUE(built.has_value());
  if (built.has_value()) {
    held->piece.emplace(std::move(*built));
  }
  return held;
}

std::vector<double> CopyValues(const Buffer<double>& buffer, std::size_t count) {
  std::vector<double> values;
  values.resize(count);
  for (std::size_t index = 0; index < count; ++index) {
    values[index] = buffer.data()[index];
  }
  return values;
}

std::vector<grid::CellId>
ToCellIds(const grid::GridTables& tables, std::span<const DistancesAtCurvaturePoints> records) {
  std::vector<grid::CellId> cells;
  for (const DistancesAtCurvaturePoints& record : records) {
    cells.push_back(grid::ToCellId(tables, record.cell_index));
  }
  return cells;
}

// What the grids showed, counted so the checks bite.
struct Counts {
  std::size_t curvature_cell_count = 0;
  std::size_t near_surface_cell_count = 0;
  int grid_with_air_across_size_step_count = 0;  // Grids where "same size level only" leaves a cell out.
  // Curvature records whose cell lies across a size step from a cell of another size level: the smoothed distance
  // reads coarse and fine cells together there.
  std::size_t record_across_size_step_count = 0;
  // Curvature records whose reference box has a wall, and those with both walls on one axis (a box narrower than the
  // images repeat in): the mirrored smoothing of the closed scenes.
  std::size_t record_with_wall_count = 0;
  std::size_t record_with_two_walls_on_an_axis_count = 0;
  // Centre values that the closing rule changed from the plain distance, by where the cell lies: a cell wholly in the
  // solid (open volume 0), and a cell whose centre is in the solid with a sliver of fluid (the lid inside it).
  std::size_t closed_centre_in_cell_wholly_in_solid_count = 0;
  std::size_t closed_centre_in_cell_with_sliver_count = 0;
  // Places whose corner value changed from the plain distance (a place is counted at each block that holds it); each
  // lies strictly inside the solid.
  std::size_t closed_corner_count = 0;
};

// A cell centre whose value the closing rule changed: its position (m, world) and the value it has.
struct ClosedCentre {
  Vec3 position;
  double distance = 0;  // m, below 0.
};

// Says whether the cell of `record` has a face piece whose other cell is of another size level.
bool ComputeIsAcrossSizeStep(const grid::GridTables& tables, const DistancesAtCurvaturePoints& record) {
  const grid::CellFacePieces pieces = grid::FindFacePieces(tables, record.cell_index);
  const grid::SizeLevel own_level = grid::ToSizeLevel(tables, grid::ToCellBlockIndex(record.cell_index));
  for (int piece = 0; piece < pieces.count; ++piece) {
    const grid::CellPlaceIndex low = grid::FindCellLow(tables, pieces.faces[piece]);
    const grid::CellPlaceIndex high = grid::FindCellHigh(tables, pieces.faces[piece]);
    const grid::CellPlaceIndex other = low.value == record.cell_index.value ? high : low;
    if (other.value != grid::kNoIndex && grid::ToSizeLevel(tables, grid::ToCellBlockIndex(other)) != own_level) {
      return true;
    }
  }
  return false;
}

// The largest of the scan values (capped at `cap`) of the six neighbours one `width` from `centre` along the axes that
// are below 0, m; empty when none is.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: a width and a cap, both in m; the names say which is which.
std::optional<double> FindLargestScanBelowZeroAround(
    const particles::ParticleFields& fields,
    const grid::GridFrame& frame,
    Vec3 centre,
    double width,
    double cap
) {
  std::optional<double> largest;
  for (int axis = 0; axis < 3; ++axis) {
    for (const double sign : {1.0, -1.0}) {
      const Vec3 neighbour = {
          .x = centre.x + (axis == 0 ? sign * width : 0.0),
          .y = centre.y + (axis == 1 ? sign * width : 0.0),
          .z = centre.z + (axis == 2 ? sign * width : 0.0),
      };
      const double value = std::min(ComputeDistanceByScan(fields, frame, neighbour), cap);
      if (value < 0.0 && (!largest.has_value() || value > *largest)) {
        largest = value;
      }
    }
  }
  return largest;
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// Says whether all eight corners of the cell of centre `centre` and width `width` (m) are inside a solid, that is
// whether the cell is wholly in it (open volume 0).
bool ComputeIsCellWhollyInSolid(const KnownWalls& walls, Vec3 centre, double width) {
  for (const double sign_x : {-0.5, 0.5}) {
    for (const double sign_y : {-0.5, 0.5}) {
      for (const double sign_z : {-0.5, 0.5}) {
        const Vec3 corner = {
            .x = centre.x + (sign_x * width),
            .y = centre.y + (sign_y * width),
            .z = centre.z + (sign_z * width),
        };
        if (!walls.is_centre_in_solid(corner)) {
          return false;
        }
      }
    }
  }
  return true;
}

// The centre value of a cell, as the plain scan gave it (capped) and as the call gave it, m.
struct CentreValues {
  double plain = 0;
  double actual = 0;
};

// Says whether the centre value `values.actual` of `cell`, which is not the plain distance `values.plain` (the scan,
// capped), is the value of the closing rule at a cell inside a solid, and counts where the cell lies. The rule
// (ComputeClosedDistanceAtPoint) applies to a point with 0 <= plain < the particle radius whose neighbours one width
// away along the axes that read air are all walls, and then gives the largest of the neighbours below 0. Here the walls
// are the solid lid, so a changed centre must be: the centre of a cell inside the solid (is_centre_in_solid), a plain
// distance in [0, radius), and a value equal, to the bit, to the largest of the six neighbours that the scan reads
// below 0, capped as the cell's block caps. The cell is wholly in the solid (all eight corners inside: open volume 0)
// or holds a sliver of fluid.
bool ComputeIsClosedCentreOfCellInSolid(
    const grid::GridTables& tables,
    const particles::ParticleFields& fields,
    const KnownWalls& walls,
    grid::CellPlaceIndex cell,
    CentreValues values,
    Counts& counts
) {
  const Vec3 centre = grid::ComputeCellCenter(tables, cell);
  const double width = grid::ComputeCellWidth(tables.frame, grid::ToSizeLevel(tables, grid::ToCellBlockIndex(cell)));
  const double cap = ComputeDistanceCap(tables, grid::ToCellBlockIndex(cell).value);
  const bool is_in_solid = walls.is_centre_in_solid && walls.is_centre_in_solid(centre);
  const bool is_hole_point = values.plain >= 0.0 && values.plain < kRadiusInWidths * width;
  if (!is_in_solid || !is_hole_point || !(values.actual < 0.0)) {
    return false;
  }
  const std::optional<double> largest_below_zero =
      FindLargestScanBelowZeroAround(fields, tables.frame, centre, width, cap);
  if (!largest_below_zero.has_value() || ToBits(values.actual) != ToBits(*largest_below_zero)) {
    return false;
  }
  if (ComputeIsCellWhollyInSolid(walls, centre, width)) {
    ++counts.closed_centre_in_cell_wholly_in_solid_count;
  } else {
    ++counts.closed_centre_in_cell_with_sliver_count;
  }
  return true;
}

// Checks, to the bit, the centre distance of every cell place against a scan of every particle, capped at 2 widths of
// the cell's own block (ComputeDistanceCap), except the centres that the closing rule changed (a cell with its centre
// in a solid: ComputeIsClosedCentreOfCellInSolid says what each must be, and they are appended to `closed_centres`),
// and the cell liquid moments of every cell place against the moments of a
// scan of every particle; then the centre and the 18 curvature points of every record of `distances` against the
// smoothed distance of the scan's moments (ComputeSmoothedDistanceByScan, radius 4 widths of the record's cell), within
// kSmoothedDistanceTolerance: the walk sums the cells in the order of the block tree and the scan in place order.
// NOLINTBEGIN(readability-function-cognitive-complexity)
// clang-tidy: each ASSERT_ macro expands to a branch, and this check compares every place of a grid in loops.
void CheckCentresAndRecordsAgainstScan(
    const grid::GridTables& tables,
    const particles::ParticleFields& fields,
    const SurfaceDistances& distances,
    const Buffer<CellLiquidMoments>& cell_liquid_moments,
    const KnownWalls& walls,
    std::size_t grid_index,
    Counts& counts,
    std::vector<ClosedCentre>& closed_centres
) {
  const std::uint32_t cell_count = tables.block_count * static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
  for (std::uint32_t place = 0; place < cell_count; ++place) {
    const grid::CellPlaceIndex cell = {.value = place};
    const Vec3 centre = grid::ComputeCellCenter(tables, cell);
    const double cap = ComputeDistanceCap(tables, grid::ToCellBlockIndex(cell).value);
    const double expected = std::min(ComputeDistanceByScan(fields, tables.frame, centre), cap);
    const double actual = distances.at_centers->data()[place];
    if (ToBits(actual) != ToBits(expected)) {
      ASSERT_TRUE(
          ComputeIsClosedCentreOfCellInSolid(tables, fields, walls, cell, {.plain = expected, .actual = actual}, counts)
      ) << "grid "
        << grid_index << " cell place " << place;
      closed_centres.push_back({.position = centre, .distance = actual});
    }
  }
  const std::array<particles::ParticleFields, 1> field_list = {fields};
  const std::array<std::uint8_t, 1> is_read = {1};
  const std::vector<CellLiquidMoments> moments = BuildMomentsByScan(field_list, is_read, tables);
  for (std::uint32_t place = 0; place < cell_count; ++place) {
    const CellLiquidMoments& held = cell_liquid_moments.data()[place];
    ASSERT_EQ(ToBits(held.liquid_volume), ToBits(moments[place].liquid_volume))
        << "grid " << grid_index << " cell place " << place;
    ASSERT_EQ(ToBits(held.liquid_moment.x), ToBits(moments[place].liquid_moment.x)) << "grid " << grid_index;
    ASSERT_EQ(ToBits(held.liquid_moment.y), ToBits(moments[place].liquid_moment.y)) << "grid " << grid_index;
    ASSERT_EQ(ToBits(held.liquid_moment.z), ToBits(moments[place].liquid_moment.z)) << "grid " << grid_index;
  }
  for (const DistancesAtCurvaturePoints& record : distances.around_surface_cells) {
    const grid::CellPlaceIndex cell = record.cell_index;
    const double cell_width =
        grid::ComputeCellWidth(tables.frame, grid::ToSizeLevel(tables, grid::ToCellBlockIndex(cell)));
    const double smoothing_radius = kSmoothingRadiusInWidths * cell_width;
    const Vec3 centre = grid::ComputeCellCenter(tables, cell);
    // The liquid is mirrored across the walls of the record's box, by brute force (no walls: the plain scan). A cell
    // whose centre is inside a solid has no wall: its record reads the liquid as it is, on both sides of the solid.
    const bool is_centre_in_solid = walls.is_centre_in_solid && walls.is_centre_in_solid(centre);
    const ReferenceWallBox box =
        is_centre_in_solid ? ReferenceWallBox{} : FindWallBoxByScan(walls.planes, centre, cell_width);
    const auto smoothed_by_scan = [&](Vec3 value_position) {
      return walls.has_walls && !is_centre_in_solid
          ? ComputeMirroredSmoothedDistanceByScan(moments, tables, value_position, smoothing_radius, box)
          : ComputeSmoothedDistanceByScan(moments, tables, value_position, smoothing_radius);
    };
    ASSERT_NEAR(record.centre_distance, smoothed_by_scan(centre), kSmoothedDistanceTolerance)
        << "grid " << grid_index << " cell place " << cell.value << " centre";
    counts.record_across_size_step_count += ComputeIsAcrossSizeStep(tables, record) ? 1U : 0U;
    const bool has_wall = std::ranges::any_of(box.axes, [](const ReferenceAxisWalls& axis_walls) {
      return axis_walls.has_low || axis_walls.has_high;
    });
    const bool has_two_walls = std::ranges::any_of(box.axes, [](const ReferenceAxisWalls& axis_walls) {
      return axis_walls.has_low && axis_walls.has_high;
    });
    counts.record_with_wall_count += has_wall ? 1U : 0U;
    counts.record_with_two_walls_on_an_axis_count += has_two_walls ? 1U : 0U;
    for (int point = 0; point < kCurvaturePointCount; ++point) {
      const grid::CellCoord offset = ToCurvaturePointOffset(point);
      const Vec3 position = {
          .x = centre.x + (static_cast<double>(offset.x) * cell_width),
          .y = centre.y + (static_cast<double>(offset.y) * cell_width),
          .z = centre.z + (static_cast<double>(offset.z) * cell_width),
      };
      ASSERT_NEAR(record.distance[point], smoothed_by_scan(position), kSmoothedDistanceTolerance)
          << "grid " << grid_index << " cell place " << cell.value << " point " << point;
    }
  }
}
// NOLINTEND(readability-function-cognitive-complexity)

// The scan of the particles of `fields` (the definition, not capped), except at the centres in `closed_centres`, where
// it is the value the closing rule gave (checked by ComputeIsClosedCentreOfCellInSolid): the reference of the lists of
// curvature cells reads the closed centres as liquid. A position within 1e-9 m of a closed centre is that centre.
CornerFunction BuildScanWithClosedCentres(
    const particles::ParticleFields& fields,
    const grid::GridTables& tables,
    const std::vector<ClosedCentre>& closed_centres
) {
  return [&fields, &tables, &closed_centres](Vec3 position) {
    constexpr double kSameCentre = 1e-9;  // m.
    for (const ClosedCentre& closed : closed_centres) {
      const bool is_same = std::abs(position.x - closed.position.x) < kSameCentre
          && std::abs(position.y - closed.position.y) < kSameCentre
          && std::abs(position.z - closed.position.z) < kSameCentre;
      if (is_same) {
        return closed.distance;
      }
    }
    return ComputeDistanceByScan(fields, tables.frame, position);
  };
}

// Checks the liquid-beside-air cells of the all-liquids field against Task 20's reference and the cells within two
// steps of the surface of the field of material 0 alone.
void CheckCurvatureCells(GridScene& scene, const KnownWalls& walls, std::size_t grid_index, Counts& counts) {
  const grid::GridTables tables = scene.whole->tables(RunOn::kCpu);
  const particles::ParticleFields fields = ReadMaterialZero(scene);
  const std::array<std::uint8_t, 2> mask = {1, 0};
  const auto all_liquids = ComputeDistanceToSurface(BuildInputs(scene, mask), *scene.held.buffers);
  ASSERT_TRUE(all_liquids.has_value()) << "grid " << grid_index;
  std::vector<ClosedCentre> closed_centres;
  CheckCentresAndRecordsAgainstScan(
      tables,
      fields,
      *all_liquids,
      ToPressureArrays(*scene.held.buffers).cell_liquid_moments,
      walls,
      grid_index,
      counts,
      closed_centres
  );
  const CornerFunction scan = BuildScanWithClosedCentres(fields, tables, closed_centres);
  const std::vector<grid::CellId> actual = ToCellIds(tables, all_liquids->around_surface_cells);
  const auto beside_air = FindFirstCurvatureCellDifference(
      CurvatureCellRule::kLiquidBesideAir,
      scene.frame,
      scene.cells,
      scan,
      actual,
      walls.is_face_closed,
      walls.is_centre_in_solid
  );
  EXPECT_FALSE(beside_air.has_value()) << "grid " << grid_index << ": " << beside_air.value_or("");
  const std::vector<grid::CellId> reference = FindCurvatureCells(
      CurvatureCellRule::kLiquidBesideAir,
      scene.frame,
      scene.cells,
      scan,
      walls.is_face_closed,
      walls.is_centre_in_solid
  );
  const std::vector<grid::CellId> same_size_level_only = FindCurvatureCellsSameSizeLevelOnly(
      scene.frame,
      scene.cells,
      scan,
      walls.is_face_closed,
      walls.is_centre_in_solid
  );
  counts.curvature_cell_count += reference.size();
  if (same_size_level_only.size() < reference.size()) {
    ++counts.grid_with_air_across_size_step_count;
  }

  SurfaceDistanceInputs one_material = BuildInputs(scene, mask);
  one_material.material_index = 0;
  const auto material_zero = ComputeDistanceToSurface(one_material, *scene.held.buffers);
  ASSERT_TRUE(material_zero.has_value()) << "grid " << grid_index;
  // Only material 0 holds particles, so the scan of the all-liquids field is the reference of this field too.
  // The closed centres of this call are the same cells as of the all-liquids call, counted once.
  const std::size_t wholly_in_solid_count = counts.closed_centre_in_cell_wholly_in_solid_count;
  const std::size_t with_sliver_count = counts.closed_centre_in_cell_with_sliver_count;
  std::vector<ClosedCentre> closed_centres_of_material_zero;
  CheckCentresAndRecordsAgainstScan(
      tables,
      fields,
      *material_zero,
      ToPressureArrays(*scene.held.buffers).one_material_cell_liquid_moments[0],
      walls,
      grid_index,
      counts,
      closed_centres_of_material_zero
  );
  EXPECT_EQ(closed_centres_of_material_zero.size(), closed_centres.size()) << "grid " << grid_index;
  counts.closed_centre_in_cell_wholly_in_solid_count = wholly_in_solid_count;
  counts.closed_centre_in_cell_with_sliver_count = with_sliver_count;
  const std::vector<grid::CellId> actual_near = ToCellIds(tables, material_zero->around_surface_cells);
  const CornerFunction scan_of_material_zero =
      BuildScanWithClosedCentres(fields, tables, closed_centres_of_material_zero);
  const auto near_surface = FindFirstCurvatureCellDifference(
      CurvatureCellRule::kNearSurface,
      scene.frame,
      scene.cells,
      scan_of_material_zero,
      actual_near
  );
  EXPECT_FALSE(near_surface.has_value()) << "grid " << grid_index << ": " << near_surface.value_or("");
  counts.near_surface_cell_count += actual_near.size();
}

// Checks that every corner value that is not the plain distance (the scan, capped at the cap of the block that stores
// the corner) is that of a place inside the solid that the closing rule took from a liquid neighbour: the plain
// distance is in [0, the particle radius) and the value equals, to the bit, the largest of the six neighbours' scan
// values that are below 0 (capped as the storing block caps). Counts those places. A corner is stored once, but every
// lattice place of it holds the same value, so every place is read and the count is of places, not of corners.
// NOLINTBEGIN(readability-function-cognitive-complexity)
// clang-tidy: each ASSERT_ and EXPECT_ macro expands to a branch, and this check compares every corner of a grid.
void CheckChangedCornersAreInsideTheSolid(
    GridScene& scene,
    const KnownWalls& walls,
    std::size_t grid_index,
    Counts& counts
) {
  const grid::GridTables tables = scene.whole->tables(RunOn::kCpu);
  const particles::ParticleFields fields = ReadMaterialZero(scene);
  const std::array<std::uint8_t, 2> mask = {1, 0};
  const auto distances = ComputeDistanceToSurface(BuildInputs(scene, mask), *scene.held.buffers);
  ASSERT_TRUE(distances.has_value()) << "grid " << grid_index;
  const std::uint64_t corner_place_count =
      std::uint64_t{tables.block_count} * static_cast<std::uint64_t>(grid::kCornerPlacesPerBlock);
  for (std::uint64_t place = 0; place < corner_place_count; ++place) {
    const Vec3 position = grid::ComputeCornerPosition(tables, {.value = static_cast<std::uint32_t>(place)});
    const std::uint32_t storing_block = FindStoringBlock(tables, place);
    const double cap = ComputeDistanceCap(tables, storing_block);
    const double storing_width =
        grid::ComputeCellWidth(tables.frame, grid::ToSizeLevel(tables, grid::CellBlockIndex{storing_block}));
    const double plain = std::min(ComputeDistanceByScan(fields, tables.frame, position), cap);
    const double actual = distances->at_corners->data()[place];
    if (ToBits(actual) == ToBits(plain)) {
      continue;
    }
    EXPECT_TRUE(walls.is_centre_in_solid && walls.is_centre_in_solid(position))
        << "grid " << grid_index << " corner place " << place << " is outside the solid";
    EXPECT_GE(plain, 0.0) << "grid " << grid_index << " corner place " << place;
    EXPECT_LT(plain, kRadiusInWidths * storing_width) << "grid " << grid_index << " corner place " << place;
    const std::optional<double> largest_below_zero =
        FindLargestScanBelowZeroAround(fields, tables.frame, position, storing_width, cap);
    ASSERT_TRUE(largest_below_zero.has_value()) << "grid " << grid_index << " corner place " << place;
    EXPECT_EQ(ToBits(actual), ToBits(*largest_below_zero)) << "grid " << grid_index << " corner place " << place;
    ++counts.closed_corner_count;
  }
}
// NOLINTEND(readability-function-cognitive-complexity)

// Checks that a call over a range gives, for the cells of the range, the same centre distances and curvature cells as a
// call over every block.
// NOLINTBEGIN(readability-function-cognitive-complexity)
// clang-tidy: each ASSERT_ and EXPECT_ macro expands to a branch, and this check compares every range of a grid in
// loops.
void CheckRangeAgainstWholeGrid(GridScene& scene, std::size_t grid_index) {
  const std::array<std::uint8_t, 2> mask = {1, 0};
  const std::uint32_t block_count = scene.whole->counts().cell_blocks;
  const auto full = ComputeDistanceToSurface(BuildInputs(scene, mask), *scene.held.buffers);
  ASSERT_TRUE(full.has_value());
  const std::size_t cell_count = std::size_t{block_count} * 64;
  const std::vector<double> full_centres = CopyValues(*full->at_centers, cell_count);
  std::vector<DistancesAtCurvaturePoints> full_records;
  full_records.resize(full->around_surface_cells.size());
  for (std::size_t record = 0; record < full_records.size(); ++record) {
    full_records[record] = full->around_surface_cells[record];
  }
  SurfaceDistanceInputs range_inputs = BuildInputs(scene, mask);
  range_inputs.blocks = {.first_block = block_count / 3, .block_count = std::max<std::uint32_t>(block_count / 3, 1)};
  const auto ranged = ComputeDistanceToSurface(range_inputs, *scene.held.buffers);
  ASSERT_TRUE(ranged.has_value());
  const std::uint32_t range_end = range_inputs.blocks.first_block + range_inputs.blocks.block_count;
  for (std::uint32_t place = range_inputs.blocks.first_block * 64U; place < range_end * 64U; ++place) {
    ASSERT_EQ(ToBits(ranged->at_centers->data()[place]), ToBits(full_centres[place]))
        << "grid " << grid_index << " cell place " << place;
  }
  std::size_t next = 0;
  for (const DistancesAtCurvaturePoints& record : full_records) {
    const std::uint32_t block = record.cell_index.value / 64U;
    if (block < range_inputs.blocks.first_block || block >= range_end) {
      continue;
    }
    ASSERT_LT(next, ranged->around_surface_cells.size()) << "grid " << grid_index;
    const DistancesAtCurvaturePoints& ranged_record = ranged->around_surface_cells[next];
    ASSERT_EQ(ranged_record.cell_index.value, record.cell_index.value) << "grid " << grid_index;
    ASSERT_EQ(ToBits(ranged_record.centre_distance), ToBits(record.centre_distance)) << "grid " << grid_index;
    for (int point = 0; point < kCurvaturePointCount; ++point) {
      ASSERT_EQ(ToBits(ranged_record.distance[point]), ToBits(record.distance[point]))
          << "grid " << grid_index << " cell place " << record.cell_index.value << " point " << point;
    }
    ++next;
  }
  EXPECT_EQ(next, ranged->around_surface_cells.size()) << "grid " << grid_index;
}
// NOLINTEND(readability-function-cognitive-complexity)

// Checks every lattice place against Task 19's check, on a grid where every cell holds particles, with the scan capped
// at the cap of the smallest cells at the point, so no two places of one point differ.
void CheckCorners(GridScene& scene, std::size_t grid_index) {
  const grid::GridTables tables = scene.whole->tables(RunOn::kCpu);
  const particles::ParticleFields fields = ReadMaterialZero(scene);
  const std::array<std::uint8_t, 2> mask = {1, 0};
  const auto distances = ComputeDistanceToSurface(BuildInputs(scene, mask), *scene.held.buffers);
  ASSERT_TRUE(distances.has_value()) << "grid " << grid_index;
  const CornerFunction scan = [&fields, &tables](Vec3 position) {
    const double cap = ComputeCapAt(tables, position);
    return std::min(ComputeDistanceByScan(fields, tables.frame, position), cap);
  };
  const std::vector<double> expected = BuildExpectedCornerValues(*scene.whole, scan);
  const std::unique_ptr<WholeGridPiece> held_piece = BuildPieceOfAllBlocks(*scene.whole);
  ASSERT_TRUE(held_piece->piece.has_value());
  const std::vector<double> actual =
      CopyValues(*distances->at_corners, std::size_t{scene.whole->counts().cell_blocks} * 125);
  const std::optional<std::string> difference =
      FindFirstCornerDifference(expected, actual, *held_piece->piece, *scene.whole);
  EXPECT_FALSE(difference.has_value()) << "grid " << grid_index << ": " << difference.value_or("");
}

// NOLINTBEGIN(readability-function-cognitive-complexity)
// clang-tidy: each ASSERT_ and EXPECT_ macro expands to a branch, and these tests run the checks over many grids.
TEST(DistanceToSurfaceOnRandomGrids, CurvatureCellsFollowTask20AndRangesFollowTheWholeGrid) {
  // 10 random grids of 4 size levels, 8 particles in each cell below z = 1 m, radius 0.5 widths: the liquid-beside-air
  // cells of the call equal the reference's, the near-surface cells of material 0 alone equal the reference's, and a
  // call over a third of the blocks agrees with the call over all of them on those blocks, to the bit.
  Counts counts;
  const KnownWalls no_walls = BuildKnownWalls(WallKind::kNone, 0.0);
  for (std::size_t grid_index = 0; grid_index < kGridCount; ++grid_index) {
    const std::unique_ptr<GridScene> scene = BuildGridScene(grid_index, kPlaneZLimit);
    ASSERT_NE(scene, nullptr);
    CheckCurvatureCells(*scene, no_walls, grid_index, counts);
    CheckRangeAgainstWholeGrid(*scene, grid_index);
  }
  EXPECT_GT(counts.curvature_cell_count, 0U);
  EXPECT_GT(counts.near_surface_cell_count, 0U);
  EXPECT_GT(counts.grid_with_air_across_size_step_count, 0);
  EXPECT_GT(counts.record_across_size_step_count, 0U);
  EXPECT_EQ(counts.record_with_wall_count, 0U);
}

TEST(DistanceToSurfaceOnRandomGrids, ClosedBoxWithALid_CellsAndMirroredRecordsFollowTheReferences) {
  // The same grids and liquid (8 particles in each cell below z = 1 m) in the open-top box of sheets on the four sides
  // and the floor, with a sheet across it at the height of the top of the liquid (1 m: a face piece closed by a solid
  // inside the grid, with air across it) or one 1 m above it (2 m: a box 2 m high, so the liquid is mirrored across
  // the floor and the lid, and both walls of z are seen). Against references that know the planes of the sheets and
  // not the solid distance: the liquid-beside-air cells follow the rule that a closed face is a wall, not air, and
  // every record equals the smoothing of the liquid mirrored by brute force (padded reflected copies, the point folded
  // by reflection) to kSmoothedDistanceTolerance. Counted: records with a wall, and with both walls of one axis, so the
  // comparison bites across size steps.
  Counts counts;
  for (const double lid_height : {1.0, 2.0}) {
    const KnownWalls walls = BuildKnownWalls(WallKind::kBoxWithALid, lid_height);
    for (std::size_t grid_index = 0; grid_index < kClosedBoxGridCount; ++grid_index) {
      const std::unique_ptr<GridScene> scene =
          BuildGridScene(grid_index, kPlaneZLimit, WallKind::kBoxWithALid, lid_height);
      ASSERT_NE(scene, nullptr);
      CheckCurvatureCells(*scene, walls, grid_index, counts);
    }
  }
  EXPECT_GT(counts.curvature_cell_count, 0U);
  EXPECT_GT(counts.record_with_wall_count, 0U);
  EXPECT_GT(counts.record_with_two_walls_on_an_axis_count, 0U);
  EXPECT_GT(counts.record_across_size_step_count, 0U);
}

TEST(DistanceToSurfaceOnRandomGrids, SolidLidOffTheGridPlanes_CellsAndMirroredRecordsFollowTheReferences) {
  // The same grids and liquid (8 particles in each cell below z = 1 m) under a solid above the height of a lid that
  // lies off the grid planes, 0.04 m, 0.1 m and 0.2 m above the liquid's top: the cell above a liquid cell has its
  // centre inside the solid while the face piece between them is open, for the cells whose centre lies above the lid.
  // Against references that know the lid's plane and not the solid distance: the liquid-beside-air cells follow the
  // rule that a cell with its centre inside a solid is a wall, not air, as a closed face is, and every record equals
  // the smoothing of the liquid mirrored across the lid by brute force. Counted: records with the lid as a wall, so the
  // comparison bites; the lid's cells are asserted to differ from the cells of the rule without the solid centres. The
  // closing rule reads the solid beside a point as no air: the centre of a cell with its centre in the lid, 0 <= d <
  // the particle radius, takes the value of its liquid neighbour below it, and each such value is pinned to the
  // largest scan value of its six neighbours below 0. In this scene the layer between the liquid's top and the lid
  // holds air, not a sliver of fluid: the particles cannot tell that thin air layer from a dry sliver of fluid, so the
  // re-pinned centres are that air layer under the lid, read as liquid (docs/known-open-physics.md, "A thin air layer
  // under a solid reads liquid"; tests/pressure/dry_sliver_beside_wall.test.cc measures it).
  Counts counts;
  std::size_t cell_count_without_solid_centres = 0;
  for (const double lid_height : {1.04, 1.1, 1.2}) {
    const KnownWalls walls = BuildKnownWalls(WallKind::kSolidLid, lid_height);
    for (std::size_t grid_index = 0; grid_index < kClosedBoxGridCount; ++grid_index) {
      const std::unique_ptr<GridScene> scene =
          BuildGridScene(grid_index, kPlaneZLimit, WallKind::kSolidLid, lid_height);
      ASSERT_NE(scene, nullptr);
      CheckCurvatureCells(*scene, walls, grid_index, counts);
      CheckChangedCornersAreInsideTheSolid(*scene, walls, grid_index, counts);
      const particles::ParticleFields fields = ReadMaterialZero(*scene);
      const grid::GridTables tables = scene->whole->tables(RunOn::kCpu);
      const CornerFunction scan = [&fields, &tables](Vec3 position) {
        return ComputeDistanceByScan(fields, tables.frame, position);
      };
      cell_count_without_solid_centres += FindCurvatureCells(
                                              CurvatureCellRule::kLiquidBesideAir,
                                              scene->frame,
                                              scene->cells,
                                              scan,
                                              walls.is_face_closed
      )
                                              .size();
    }
  }
  EXPECT_GT(counts.curvature_cell_count, 0U);
  EXPECT_GT(counts.record_with_wall_count, 0U);
  EXPECT_LT(counts.curvature_cell_count, cell_count_without_solid_centres);
  EXPECT_GT(counts.closed_centre_in_cell_with_sliver_count, 0U);
  EXPECT_GT(counts.closed_corner_count, 0U);
  std::cout << "lid scenes: closed centres in cells wholly in the solid "
            << counts.closed_centre_in_cell_wholly_in_solid_count << ", in cells with a sliver of fluid "
            << counts.closed_centre_in_cell_with_sliver_count << "; closed corner places " << counts.closed_corner_count
            << "\n";
}
// NOLINTEND(readability-function-cognitive-complexity)

// Material 0 of `scene` as a list of particles, taken in the order of `order` (an index list over the particles).
std::vector<particles::TestParticle>
BuildParticleListInOrder(const GridScene& scene, std::span<const std::size_t> order) {
  const particles::ParticleFields fields = ReadMaterialZero(scene);
  std::vector<particles::TestParticle> listed;
  for (const std::size_t particle : order) {
    const double width = grid::ComputeCellWidth(scene.frame, particles::ToSizeLevel(fields.size_level[particle]));
    listed.push_back({
        .position = fields.position[particle],
        .size_level = fields.size_level[particle],
        .mass = 1.0,
        .rest_volume = width * width * width / 8.0,
    });
  }
  return listed;
}

// NOLINTBEGIN(readability-function-cognitive-complexity)
// clang-tidy: each ASSERT_ and EXPECT_ macro expands to a branch, and this test compares every place of three fills.
TEST(DistanceToSurfaceOnRandomGrids, ParticleOrderPermuted_SameFields) {
  // The particles of a random grid added in the order of the grouping, in the reverse order and in a stride order, are
  // grouped into the same blocks with another order inside each block: the corners and the centres are the same to the
  // bit, since the minimum over the particles does not depend on their order; the curvature records agree to
  // kSmoothedDistanceTolerance, since each cell's moments are sums over its particles, taken in the order of the run.
  constexpr std::size_t kGridIndex = 13;
  const std::unique_ptr<GridScene> scene = BuildGridScene(kGridIndex, kPlaneZLimit);
  ASSERT_NE(scene, nullptr);
  const std::size_t particle_count = ReadMaterialZero(*scene).particle_count;
  std::vector<std::size_t> in_order;
  in_order.reserve(particle_count);
  for (std::size_t particle = 0; particle < particle_count; ++particle) {
    in_order.push_back(particle);
  }
  std::vector<std::size_t> reversed(in_order);
  std::ranges::reverse(reversed);
  constexpr std::size_t kStride = 7919;  // A prime: it divides no particle count of the grid, so it permutes.
  ASSERT_NE(particle_count % kStride, 0U);
  std::vector<std::size_t> strided(particle_count);
  for (std::size_t position_in_order = 0; position_in_order < particle_count; ++position_in_order) {
    strided[position_in_order] = (position_in_order * kStride) % particle_count;
  }
  const std::vector<std::vector<std::size_t>*> orders = {&in_order, &reversed, &strided};
  const grid::StaggeredGrid& whole = *scene->whole;
  const std::size_t corner_count = std::size_t{whole.counts().cell_blocks} * 125;
  const std::size_t cell_count = std::size_t{whole.counts().cell_blocks} * 64;
  const std::array<std::uint8_t, 2> mask = {1, 0};
  std::vector<double> first_corners;
  std::vector<double> first_centres;
  std::vector<DistancesAtCurvaturePoints> first_records;
  for (std::size_t order_index = 0; order_index < orders.size(); ++order_index) {
    const std::vector<particles::TestParticle> listed = BuildParticleListInOrder(*scene, *orders[order_index]);
    const std::vector<particles::MaterialParticlesSettings> materials = BuildTwoLiquids();
    auto built = particles::BuildTestParticles(materials, listed.size(), whole.max_cell_blocks());
    ASSERT_TRUE(built.has_value());
    auto owner = std::make_unique<particles::TestParticles>(std::move(*built));
    auto particles_try = particles::BuildTry(owner->particles);
    ASSERT_TRUE(particles_try.has_value());
    const particles::NewParticlesArrays arrays = particles::BuildNewParticlesArrays(listed);
    ASSERT_TRUE(
        particles::AddParticles(*particles_try, 0, arrays.ToNewParticles(), particles::AddReason::kFromSource)
            .has_value()
    );
    ASSERT_TRUE(particles::GroupParticlesByBlock(*particles_try, whole).has_value());
    SurfaceDistanceInputs inputs = BuildInputs(*scene, mask);
    inputs.particles_try = &*particles_try;
    const auto distances = ComputeDistanceToSurface(inputs, *scene->held.buffers);
    ASSERT_TRUE(distances.has_value()) << "order " << order_index;
    const std::vector<double> corners = CopyValues(*distances->at_corners, corner_count);
    const std::vector<double> centres = CopyValues(*distances->at_centers, cell_count);
    if (order_index == 0) {
      first_corners = corners;
      first_centres = centres;
      first_records.resize(distances->around_surface_cells.size());
      for (std::size_t record = 0; record < first_records.size(); ++record) {
        first_records[record] = distances->around_surface_cells[record];
      }
      continue;
    }
    for (std::size_t place = 0; place < corner_count; ++place) {
      ASSERT_EQ(ToBits(corners[place]), ToBits(first_corners[place])) << "order " << order_index << " corner " << place;
    }
    for (std::size_t place = 0; place < cell_count; ++place) {
      ASSERT_EQ(ToBits(centres[place]), ToBits(first_centres[place])) << "order " << order_index << " cell " << place;
    }
    ASSERT_EQ(distances->around_surface_cells.size(), first_records.size()) << "order " << order_index;
    for (std::size_t record = 0; record < first_records.size(); ++record) {
      ASSERT_EQ(distances->around_surface_cells[record].cell_index.value, first_records[record].cell_index.value);
      ASSERT_NEAR(
          distances->around_surface_cells[record].centre_distance,
          first_records[record].centre_distance,
          kSmoothedDistanceTolerance
      ) << "order "
        << order_index << " record " << record;
      for (int point = 0; point < kCurvaturePointCount; ++point) {
        ASSERT_NEAR(
            distances->around_surface_cells[record].distance[point],
            first_records[record].distance[point],
            kSmoothedDistanceTolerance
        ) << "order "
          << order_index << " record " << record << " point " << point;
      }
    }
  }
  EXPECT_GT(first_records.size(), 0U);
}
// NOLINTEND(readability-function-cognitive-complexity)

TEST(DistanceToSurfaceOnRandomGrids, EveryLatticePlace_FollowsTask19) {
  // The first 3 random grids of at most 50 blocks, with particles in every cell: every place of every block, matched
  // with the whole grid's by position, holds the distance at its position.
  const grid::RandomGridsWithCheckers& random_grids = grid::FindRandomGridsWithCheckers();
  std::size_t checked_grid_count = 0;
  for (std::size_t grid_index = 0; grid_index < random_grids.grids.size() && checked_grid_count < kLatticeGridCount;
       ++grid_index) {
    if (random_grids.grids[grid_index].grid.counts().cell_blocks > kMaxLatticeGridBlocks) {
      continue;
    }
    const std::unique_ptr<GridScene> scene = BuildGridScene(grid_index, kEveryCellZLimit);
    ASSERT_NE(scene, nullptr);
    CheckCorners(*scene, grid_index);
    ++checked_grid_count;
  }
  EXPECT_EQ(checked_grid_count, kLatticeGridCount);
}

}  // namespace
}  // namespace fluidity::pressure
