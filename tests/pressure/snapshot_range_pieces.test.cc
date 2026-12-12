#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/border_block_steps.h"
#include "fluidity/grid/cell_block_range.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_piece.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_piece_support.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/particles/particle_groups.h"
#include "fluidity/particles/particles.h"
#include "fluidity/particles/particles_error.h"
#include "fluidity/particles/particles_try.h"
#include "fluidity/particles/testing/particles_support.h"
#include "fluidity/pressure/geometry_snapshot.h"
#include "fluidity/pressure/liquid_surface.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/testing/pressure_scenes.h"
#include "fluidity/pressure/testing/snapshot_mark_reference.h"

// WriteSnapshotRange, run as the batched first pass runs it: each range of a column of 8 layers of cell blocks (two
// size levels, the lowest cell split) is loaded as a grid piece with its border and its particles, the first pass runs
// on the piece (ComputeDistanceToSurface, FindLiquidSurface) into one-piece buffers, and WriteSnapshotRange copies the
// range into the whole buffers. The liquid fills the column up to a height that is not a layer boundary, and a slanted
// solid cuts the cells above the liquid floor. The cases follow the Task 68 fixture of the mark rule (the fixture
// writes its ranges straight into the whole buffers; here every range goes through production): both tries, and a
// range that fails in each position in turn, with the checker of testing/snapshot_mark_reference.h run on what each
// pass left.

namespace fluidity::pressure {
namespace {

// clang-tidy: the scene builders and the pass runner hold optional pieces that each check guards with an EXPECT_ and a
// return, and each EXPECT_ macro expands to a branch; the border lists are sorted by block index.
// NOLINTBEGIN(readability-function-cognitive-complexity, bugprone-unchecked-optional-access,
// bugprone-easily-swappable-parameters, bugprone-implicit-widening-of-multiplication-result, modernize-use-ranges)

constexpr double kSmallCellWidth = 0.05;  // m, the cells of the split block; the others are 0.1 m.
constexpr std::uint32_t kBigCellsInColumn = 32;  // 8 layers of cell blocks of 4 big cells.
constexpr std::uint32_t kBlocksPerRange = 2;
constexpr double kStepDuration = 0.01;  // s.
constexpr double kFirstTryHeight = 2.9;  // m, the cells whose centre is below it hold particles of the first try.
constexpr double kSecondTryHeight = 3.1;  // m, the same for the second try: other particles, a higher liquid.
constexpr double kSecondTryJitterInCellWidths = 0.1;  // Moves the particles of the second try off the lattice.
constexpr std::uint64_t kSecondTryJitterSeed = 7;
constexpr std::uint64_t kFirstTry = 1;
constexpr std::uint64_t kSecondTry = 2;
constexpr double kCornerTolerance = 1e-9;  // m, to find a lattice corner by position.
constexpr double kDropRadius = 0.14;  // m, of the drops of the scene with a surface tension.
constexpr double kSurfaceTension = 0.0728;  // N/m, water against air.
constexpr double kWaterDensity = 1000.0;  // kg/m3.

// The slanted solid: the half space below the plane z = 0.45 + 1.5 x + 0.5 y, which crosses the column through the
// cells of its second and third layers. The distance is that to the plane, positive above and negative in the solid.
double ComputeDistanceToSlantedSolid(Vec3 position, const void* /*context*/) {
  const double plane_height = 0.45 + (1.5 * position.x) + (0.5 * position.y);
  const double norm = std::sqrt(1.0 + (1.5 * 1.5) + (0.5 * 0.5));
  return (position.z - plane_height) / norm;
}

// A cell whose corners 1 to 6 are solid and whose corners 0 and 7 are open: two wet corners that no open edge joins.
struct SplitCell {
  Vec3 low_corner{};  // m, world.
  double width = 0;  // m.
};

bool ComputeIsNear(Vec3 position, Vec3 corner) {
  return std::abs(position.x - corner.x) < kCornerTolerance && std::abs(position.y - corner.y) < kCornerTolerance
      && std::abs(position.z - corner.z) < kCornerTolerance;
}

// The distance to a solid that holds every corner of the cell but its corners 0 and 7: -1 m there, +1 m elsewhere.
double ComputeDistanceToSplittingSolid(Vec3 position, const void* context) {
  const SplitCell& cell = *static_cast<const SplitCell*>(context);
  const Vec3 high_corner = {
      .x = cell.low_corner.x + cell.width,
      .y = cell.low_corner.y + cell.width,
      .z = cell.low_corner.z + cell.width,
  };
  const bool is_in_cell = position.x > cell.low_corner.x - kCornerTolerance
      && position.x < high_corner.x + kCornerTolerance && position.y > cell.low_corner.y - kCornerTolerance
      && position.y < high_corner.y + kCornerTolerance && position.z > cell.low_corner.z - kCornerTolerance
      && position.z < high_corner.z + kCornerTolerance;
  const bool is_open_corner = ComputeIsNear(position, cell.low_corner) || ComputeIsNear(position, high_corner);
  return is_in_cell && !is_open_corner ? -1.0 : 1.0;
}

// Finds the cell that the splitting solid of a range holds: the first active cell place of the range's first block.
std::optional<SplitCell> FindSplitCell(const grid::StaggeredGrid& staggered_grid, grid::CellBlockRange range) {
  const grid::GridTables tables = staggered_grid.tables(RunOn::kCpu);
  const std::uint32_t first_place = range.first_block * static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
  for (std::uint32_t place = first_place; place < first_place + grid::kCellPlacesPerBlock; ++place) {
    const grid::CellPlaceIndex cell = {.value = place};
    if (!grid::ComputeIsActiveCellPlace(tables, cell)) {
      continue;
    }
    const double width = grid::ComputeCellWidth(tables.frame, grid::ToSizeLevel(tables, grid::ToCellBlockIndex(cell)));
    const Vec3 centre = grid::ComputeCellCenter(tables, cell);
    return SplitCell{
        .low_corner = {.x = centre.x - (width / 2), .y = centre.y - (width / 2), .z = centre.z - (width / 2)},
        .width = width,
    };
  }
  return std::nullopt;
}

std::vector<particles::MaterialParticlesSettings> BuildLiquids() {
  std::vector<particles::MaterialParticlesSettings> materials;
  materials.reserve(2);
  for (std::size_t material = 0; material < 2; ++material) {
    materials.push_back({
        .material_id = material + 1,
        .ingredient_count = 1,
        .max_particle_count = particles::kTestMaxParticleCount,
    });
  }
  return materials;
}

// What one range needs to run the first pass as a piece: the piece, the memory it lives in, the particles loaded for
// it, and its two solids (the slanted one, and one that splits a cell of its first block so that the pass fails).
struct RangePiece {
  grid::CellBlockRange range{};
  std::optional<grid::PieceBuffersRoom> room;
  std::optional<grid::GridPiece> piece;
  std::optional<particles::TestParticles> loaded_particles;
  std::unique_ptr<SolidArrays> slanted_solid;
  std::unique_ptr<SolidArrays> splitting_solid;
};

// The whole grid, the particles of the two tries, the slanted solid of the whole grid and every range's piece. Built in
// place: the particles point into the grid.
struct Scene {
  std::unique_ptr<grid::TestGrid> test_grid;
  std::unique_ptr<CellEighthParticles> first_particles;
  std::unique_ptr<CellEighthParticles> second_particles;
  std::unique_ptr<SolidArrays> whole_solid;
  std::vector<std::unique_ptr<RangePiece>> range_pieces;
  std::unique_ptr<PressureBuffersHeld> piece_buffers;
  std::uint32_t block_count = 0;
  double surface_tension_max = 0;
  SurfaceDistanceFunction solid_function = ComputeDistanceToSlantedSolid;
  // The walls of the column, for the scene with a surface tension: an open-top box of the column's size.
  contact::DomainBox column_walls{
      .low_corner = {.x = 0.0, .y = 0.0, .z = 0.0},
      .high_corner = {.x = 0.2, .y = 0.2, .z = 0.4 * 8},
  };
  const void* solid_context = nullptr;
};

const CellEighthParticles& FindParticlesOfTry(const Scene& scene, std::uint64_t step_try) {
  return step_try == kFirstTry ? *scene.first_particles : *scene.second_particles;
}

BufferSizes BuildSizes(std::uint32_t block_count) {
  return {
      .max_cells = block_count * 64,
      .max_face_pieces = block_count * 240,
      .max_corners = block_count * 125,
      .max_air_pockets = 8,
      .max_free_solids = 3,
      .max_free_solid_pushes = 64,
      .max_boundary_materials = 2,
      .has_viscous_ingredient = true,
      .size_level_count = 2,
  };
}

std::unique_ptr<PressureBuffersHeld> BuildBuffers(std::uint32_t block_count) {
  auto held = BuildHeldPressureBuffers(BuildSizes(block_count), RunOn::kCpu);
  if (!held.has_value()) {
    return nullptr;
  }
  return std::make_unique<PressureBuffersHeld>(std::move(*held));
}

// Finds the border of `range` for the first pass, which runs two stages on one load (the distances, then the
// geometry): the blocks that the border of the range holds, and the blocks that the border of those blocks and the
// range holds, in ascending block order, each once.
std::expected<std::vector<grid::CellBlockIndex>, grid::GridFailure>
FindBorderOfTwoStages(const grid::StaggeredGrid& whole, grid::CellBlockRange range) {
  std::vector<grid::CellBlockIndex> range_blocks;
  for (std::uint32_t block = range.first_block; block < range.first_block + range.block_count; ++block) {
    range_blocks.push_back({.value = block});
  }
  std::expected<std::vector<grid::CellBlockIndex>, grid::GridFailure> inner =
      grid::FindBorderBlocks(whole, range_blocks, grid::BorderWidth::kTouchingCells);
  if (!inner.has_value()) {
    return inner;
  }
  std::vector<grid::CellBlockIndex> set_so_far = range_blocks;
  for (const grid::CellBlockIndex block : *inner) {
    set_so_far.push_back(block);
  }
  std::sort(set_so_far.begin(), set_so_far.end(), [](grid::CellBlockIndex first, grid::CellBlockIndex second) {
    return first.value < second.value;
  });
  const std::expected<std::vector<grid::CellBlockIndex>, grid::GridFailure> outer =
      grid::FindBorderBlocks(whole, set_so_far, grid::BorderWidth::kTouchingCells);
  if (!outer.has_value()) {
    return outer;
  }
  std::vector<grid::CellBlockIndex> border;
  for (const grid::CellBlockIndex block : set_so_far) {
    const bool is_in_range = block.value >= range.first_block && block.value < range.first_block + range.block_count;
    if (!is_in_range) {
      border.push_back(block);
    }
  }
  for (const grid::CellBlockIndex block : *outer) {
    border.push_back(block);
  }
  std::sort(border.begin(), border.end(), [](grid::CellBlockIndex first, grid::CellBlockIndex second) {
    return first.value < second.value;
  });
  return border;
}

// Builds the piece of one range with its border, its room, its loaded particles and its solids.
std::unique_ptr<RangePiece> BuildRangePiece(const Scene& scene, grid::CellBlockRange range) {
  const grid::StaggeredGrid& whole = scene.test_grid->grid;
  auto range_piece = std::make_unique<RangePiece>();
  range_piece->range = range;
  const std::expected<std::vector<grid::CellBlockIndex>, grid::GridFailure> border_blocks =
      FindBorderOfTwoStages(whole, range);
  std::optional<grid::PieceBuffersRoom> room = grid::BuildPieceBuffersRoom(scene.block_count);
  EXPECT_TRUE(border_blocks.has_value());
  EXPECT_TRUE(room.has_value());
  if (!border_blocks.has_value() || !room.has_value()) {
    return nullptr;
  }
  range_piece->room.emplace(std::move(*room));
  auto built = grid::BuildGridPiece(whole, range, *border_blocks, range_piece->room->buffers);
  EXPECT_TRUE(built.has_value());
  if (!built.has_value()) {
    return nullptr;
  }
  range_piece->piece.emplace(std::move(*built));
  const std::vector<particles::MaterialParticlesSettings> materials = BuildLiquids();
  auto loaded = particles::BuildTestParticles(materials, particles::kTestMaxParticleCount, scene.block_count);
  EXPECT_TRUE(loaded.has_value());
  if (!loaded.has_value()) {
    return nullptr;
  }
  range_piece->loaded_particles.emplace(std::move(*loaded));
  const grid::StaggeredGrid& piece_grid = range_piece->piece->grid();
  auto slanted = BuildSolidFromFunction(piece_grid, scene.solid_function, nullptr, scene.solid_context);
  const std::optional<SplitCell> split_cell = FindSplitCell(whole, range);
  EXPECT_TRUE(slanted.has_value());
  EXPECT_TRUE(split_cell.has_value());
  if (!slanted.has_value() || !split_cell.has_value()) {
    return nullptr;
  }
  auto splitting = BuildSolidFromFunction(piece_grid, ComputeDistanceToSplittingSolid, nullptr, &*split_cell);
  EXPECT_TRUE(splitting.has_value());
  if (!splitting.has_value()) {
    return nullptr;
  }
  range_piece->slanted_solid = std::make_unique<SolidArrays>(std::move(*slanted));
  range_piece->splitting_solid = std::make_unique<SolidArrays>(std::move(*splitting));
  return range_piece;
}

// Builds the column of 1 x 1 x 32 big cells (0.1 m) in 8 layers of cell blocks, whose first cell is split into 8 cells
// of 0.05 m (a ninth block), the particles of the two tries, and the pieces of the ranges of 2 blocks.
std::unique_ptr<Scene> BuildScene(double surface_tension_max) {
  auto scene = std::make_unique<Scene>();
  scene->surface_tension_max = surface_tension_max;
  // A column wider than one cell for the scene with walls: a wall of a cell's own width leaves it no open volume.
  const std::int32_t footprint = surface_tension_max > 0 ? 2 : 1;
  if (surface_tension_max > 0) {
    scene->solid_function = DistanceToOpenTopBox;
    scene->solid_context = &scene->column_walls;
  }
  const contact::DomainBox split_box = {
      .low_corner = {.x = 0.0, .y = 0.0, .z = 0.0},
      .high_corner = {.x = 0.1, .y = 0.1, .z = 0.1},
  };
  auto test_grid = BuildTwoLevelGrid(
      RunOn::kCpu,
      {},
      kSmallCellWidth,
      {.x = footprint, .y = footprint, .z = static_cast<std::int32_t>(kBigCellsInColumn)},
      split_box
  );
  EXPECT_TRUE(test_grid.has_value());
  if (!test_grid.has_value()) {
    return nullptr;
  }
  scene->test_grid = std::make_unique<grid::TestGrid>(std::move(*test_grid));
  const grid::StaggeredGrid& whole = scene->test_grid->grid;
  scene->block_count = whole.counts().cell_blocks;
  EXPECT_EQ(scene->block_count, 9U);
  const std::vector<particles::MaterialParticlesSettings> materials = BuildLiquids();
  // The scene with a surface tension holds four drops, one in each pair of layers, so that every range has surface
  // cells; the first drop lies among the cells of 0.05 m, whose step limit is the least, so a pass that kept the last
  // range's limit would differ from the whole grid's. The other scene fills the column up to a height.
  const bool has_drops = surface_tension_max > 0;
  std::vector<DropShape> first_drops;
  std::vector<DropShape> second_drops;
  for (const double drop_height : {0.1, 1.15, 1.95, 2.75}) {
    first_drops.push_back({.centre = {.x = 0.1, .y = 0.1, .z = drop_height}, .radius = kDropRadius});
    second_drops.push_back({.centre = {.x = 0.1, .y = 0.1, .z = drop_height + 0.1}, .radius = kDropRadius});
  }
  const EighthJitter second_jitter = {
      .amplitude_in_cell_widths = kSecondTryJitterInCellWidths,
      .seed = kSecondTryJitterSeed,
  };
  auto first = BuildCellEighthParticles(
      RunOn::kCpu,
      whole,
      kFirstTryHeight,
      materials,
      nullptr,
      has_drops ? first_drops : std::vector<DropShape>{}
  );
  auto second = BuildCellEighthParticles(
      RunOn::kCpu,
      whole,
      kSecondTryHeight,
      materials,
      nullptr,
      has_drops ? second_drops : std::vector<DropShape>{},
      second_jitter
  );
  auto whole_solid = BuildSolidFromFunction(whole, scene->solid_function, nullptr, scene->solid_context);
  EXPECT_TRUE(first.has_value());
  EXPECT_TRUE(second.has_value());
  EXPECT_TRUE(whole_solid.has_value());
  if (!first.has_value() || !second.has_value() || !whole_solid.has_value()) {
    return nullptr;
  }
  scene->first_particles = std::make_unique<CellEighthParticles>(std::move(*first));
  scene->second_particles = std::make_unique<CellEighthParticles>(std::move(*second));
  scene->whole_solid = std::make_unique<SolidArrays>(std::move(*whole_solid));
  const std::expected<std::vector<grid::CellBlockRange>, grid::GridFailure> ranges =
      grid::BuildRanges(whole, kBlocksPerRange);
  EXPECT_TRUE(ranges.has_value());
  if (!ranges.has_value()) {
    return nullptr;
  }
  for (const grid::CellBlockRange range : *ranges) {
    std::unique_ptr<RangePiece> range_piece = BuildRangePiece(*scene, range);
    if (range_piece == nullptr) {
      return nullptr;
    }
    scene->range_pieces.push_back(std::move(range_piece));
  }
  scene->piece_buffers = BuildBuffers(scene->block_count);
  EXPECT_NE(scene->piece_buffers, nullptr);
  if (scene->piece_buffers == nullptr) {
    return nullptr;
  }
  return scene;
}

// What one first-pass call gave: its error (PressureError::kNone when both calls succeeded) and, on success, the
// maxima of its snapshot.
struct PassOneResult {
  PressureError error = PressureError::kNone;
  SnapshotMaxima maxima;
};

// Runs ComputeDistanceToSurface of a try over every block of `staggered_grid` and FindLiquidSurface over `blocks`, with
// `solid` and the particles `particles_try` grouped for that grid, into `buffers`. On a piece the distances cover the
// range and its border, so that the centre distance of a cell across a face piece of the range, which lies in a border
// block, is there for FindLiquidSurface (it reads the cells across the range's face pieces).
PassOneResult ApplyPassOne(
    const Scene& scene,
    const grid::StaggeredGrid& staggered_grid,
    grid::CellBlockRange blocks,
    const particles::ParticlesTry& particles_try,
    const SolidArrays& solid,
    PressureBuffers& buffers,
    std::uint64_t step_try
) {
  const std::array<std::uint8_t, 2> mask = {1, 1};
  const SurfaceDistanceInputs distance_inputs = {
      .grid = &staggered_grid,
      .blocks = staggered_grid.all_blocks(),
      .particles_try = &particles_try,
      .material_is_counted = mask,
      .surface_tension_max = scene.surface_tension_max,
      .solids = solid.coverage(),
  };
  const std::expected<SurfaceDistances, PressureFailure> distances = ComputeDistanceToSurface(distance_inputs, buffers);
  if (!distances.has_value()) {
    return {.error = distances.error().error, .maxima = {}};
  }
  const LiquidSurfaceInputs surface_inputs = {
      .grid = &staggered_grid,
      .blocks = blocks,
      .distance_to_surface = *distances,
      .solids = solid.coverage(),
      .step_start_time = 0.0,
      .step_duration = kStepDuration,
      .surface_tension_max = scene.surface_tension_max,
      .lightest_density = scene.surface_tension_max > 0 ? kWaterDensity : 0.0,
      .has_viscous_ingredient = true,
      .step_try = step_try,
  };
  const std::expected<GeometrySnapshot, PressureFailure> snapshot = FindLiquidSurface(surface_inputs, buffers);
  if (!snapshot.has_value()) {
    return {.error = snapshot.error().error, .maxima = {}};
  }
  return {
      .error = PressureError::kNone,
      .maxima = {
          .lengthened_distance_count = snapshot->lengthened_distance_count,
          .surface_tension_step_limit = snapshot->surface_tension_step_limit,
      },
  };
}

// The two tries run over the whole grid, one after the other, in buffers of their own.
std::vector<WholeGridTry> BuildWholeGridTries(const Scene& scene) {
  std::vector<WholeGridTry> whole_grid_tries;
  for (const std::uint64_t step_try : {kFirstTry, kSecondTry}) {
    const std::unique_ptr<PressureBuffersHeld> held = BuildBuffers(scene.block_count);
    EXPECT_NE(held, nullptr);
    if (held == nullptr) {
      return {};
    }
    const grid::StaggeredGrid& whole = scene.test_grid->grid;
    const PassOneResult result = ApplyPassOne(
        scene,
        whole,
        whole.all_blocks(),
        FindParticlesOfTry(scene, step_try).particles_try,
        *scene.whole_solid,
        *held->buffers,
        step_try
    );
    EXPECT_EQ(result.error, PressureError::kNone);
    const auto words = ReadPassOneWords(*held->buffers, scene.block_count);
    EXPECT_TRUE(words.has_value());
    if (!words.has_value()) {
      return {};
    }
    whole_grid_tries.push_back({.step_try = step_try, .words = *words, .maxima = result.maxima});
  }
  return whole_grid_tries;
}

// Binds the geometry arrays of the whole buffers to the whole grid, as the step does before the first range of a pass.
void ApplyBindOfWholeBuffers(const grid::StaggeredGrid& whole, PressureBuffers& whole_buffers) {
  PressureArrays& arrays = ToPressureArrays(whole_buffers);
  EXPECT_TRUE(grid::ApplyGridVersion(arrays.cell_geometry, whole).has_value());
  EXPECT_TRUE(grid::ApplyGridVersion(arrays.face_piece_geometry, whole).has_value());
  EXPECT_TRUE(grid::ApplyGridVersion(arrays.cell_eighths, whole).has_value());
  EXPECT_TRUE(grid::ApplyGridVersion(arrays.face_piece_centres, whole).has_value());
}

// One pass of a scene: a try, and the range whose first pass fails, if any.
struct PassPlan {
  std::uint64_t step_try = 0;
  std::optional<std::uint32_t> failing_range;
};

// What a wrong rule of the mark does to the production call, so a test can show that the checker finds it.
enum class WrongRule : std::uint8_t {
  kNone,
  // The mark takes the try after the first range that succeeds, and a later failure leaves it there.
  kMarkOnFirstSuccess,
};

// Runs the ranges of one pass through the pieces, as the batched first pass does, into `whole_buffers`: for each range
// the piece is loaded with its particles, the first pass runs on it, and WriteSnapshotRange copies it. A range whose
// solid splits a cell fails the pass on the piece (kCellSplitBySolid), WriteSnapshotRange then fails with
// kWrongStageOrder and leaves the whole mark 0, and no later range of the pass runs. Gives the range that failed.
std::optional<std::uint32_t>
ApplyPass(const Scene& scene, PressureBuffers& whole_buffers, const PassPlan& plan, WrongRule wrong_rule) {
  const grid::StaggeredGrid& whole = scene.test_grid->grid;
  ApplyBindOfWholeBuffers(whole, whole_buffers);
  const particles::ParticlesTry& whole_try = FindParticlesOfTry(scene, plan.step_try).particles_try;
  for (std::uint32_t range_index = 0; range_index < scene.range_pieces.size(); ++range_index) {
    RangePiece& range_piece = *scene.range_pieces[range_index];
    const bool is_failing = plan.failing_range == range_index;
    std::expected<particles::ParticlesTry, particles::ParticlesFailure> loaded_try =
        particles::BuildTry(range_piece.loaded_particles->particles);
    EXPECT_TRUE(loaded_try.has_value());
    if (!loaded_try.has_value()) {
      return range_index;
    }
    const auto loaded = particles::WriteParticleGroups(*loaded_try, *range_piece.piece, whole_try);
    EXPECT_TRUE(loaded.has_value());
    if (!loaded.has_value()) {
      return range_index;
    }
    const SolidArrays& solid = is_failing ? *range_piece.splitting_solid : *range_piece.slanted_solid;
    const PassOneResult result = ApplyPassOne(
        scene,
        range_piece.piece->grid(),
        range_piece.piece->range(),
        *loaded_try,
        solid,
        *scene.piece_buffers->buffers,
        plan.step_try
    );
    EXPECT_EQ(result.error, is_failing ? PressureError::kCellSplitBySolid : PressureError::kNone)
        << "range " << range_index;
    const std::expected<void, PressureFailure> written =
        WriteSnapshotRange(*scene.piece_buffers->buffers, *range_piece.piece, whole_buffers);
    PressureArrays& arrays = ToPressureArrays(whole_buffers);
    if (is_failing) {
      EXPECT_FALSE(written.has_value()) << "range " << range_index;
      if (!written.has_value()) {
        EXPECT_EQ(written.error().error, PressureError::kWrongStageOrder) << "range " << range_index;
      }
      EXPECT_EQ(arrays.geometry_step_try, 0U) << "range " << range_index;
      if (wrong_rule == WrongRule::kMarkOnFirstSuccess && range_index > 0) {
        arrays.geometry_step_try = plan.step_try;
      }
      return range_index;
    }
    EXPECT_TRUE(written.has_value()) << "range " << range_index;
    if (!written.has_value()) {
      return range_index;
    }
    EXPECT_EQ(arrays.geometry_step_try, plan.step_try) << "range " << range_index;
  }
  return std::nullopt;
}

// Runs the passes of `plans` in order into one set of whole buffers and reads the mark, the words and the maxima after
// each.
std::vector<PassObservation> BuildPassObservations(
    const Scene& scene,
    WrongRule wrong_rule,
    std::span<const PassPlan> plans,
    std::vector<std::uint32_t>* curvature_record_counts = nullptr
) {
  std::vector<PassObservation> passes;
  const std::unique_ptr<PressureBuffersHeld> held = BuildBuffers(scene.block_count);
  EXPECT_NE(held, nullptr);
  if (held == nullptr) {
    return passes;
  }
  for (const PassPlan& plan : plans) {
    const std::optional<std::uint32_t> failed_range = ApplyPass(scene, *held->buffers, plan, wrong_rule);
    const PressureArrays& arrays = ToPressureArrays(*held->buffers);
    const auto words = ReadPassOneWords(*held->buffers, scene.block_count);
    EXPECT_TRUE(words.has_value());
    if (!words.has_value()) {
      return {};
    }
    if (curvature_record_counts != nullptr) {
      curvature_record_counts->push_back(arrays.curvature_record_counts[0]);
    }
    passes.push_back({
        .step_try = plan.step_try,
        .range_count = static_cast<std::uint32_t>(scene.range_pieces.size()),
        .failed_range_index = failed_range,
        .whole_mark = arrays.geometry_step_try,
        .whole_words = *words,
        .whole_maxima = {
            .lengthened_distance_count = arrays.lengthened_distance_count,
            .surface_tension_step_limit = arrays.surface_tension_step_limit,
        },
    });
  }
  return passes;
}

// Gives the first index at which two lists of words differ; the common length when equal.
std::size_t FindFirstDifferentWord(std::span<const std::uint64_t> first, std::span<const std::uint64_t> second) {
  const std::size_t common = std::min(first.size(), second.size());
  for (std::size_t index = 0; index < common; ++index) {
    if (first[index] != second[index]) {
      return index;
    }
  }
  return common;
}

bool ComputeAreMaximaEqual(const SnapshotMaxima& first, const SnapshotMaxima& second) {
  return first.lengthened_distance_count == second.lengthened_distance_count
      && std::bit_cast<std::uint64_t>(first.surface_tension_step_limit)
      == std::bit_cast<std::uint64_t>(second.surface_tension_step_limit);
}

// Checks that the whole buffers of a pass hold, field word for field word, what the whole-grid run of its try holds,
// the maxima exactly and the mark the try.
void CheckPassEqualsWholeGrid(const PassObservation& pass, const WholeGridTry& whole_grid_try) {
  ASSERT_EQ(pass.step_try, whole_grid_try.step_try);
  EXPECT_FALSE(pass.failed_range_index.has_value());
  EXPECT_EQ(pass.whole_mark, pass.step_try);
  ASSERT_EQ(pass.whole_words.size(), whole_grid_try.words.size());
  const std::size_t first_difference = FindFirstDifferentWord(pass.whole_words, whole_grid_try.words);
  EXPECT_EQ(first_difference, whole_grid_try.words.size())
      << "the first word that differs, of the try " << pass.step_try;
  EXPECT_TRUE(ComputeAreMaximaEqual(pass.whole_maxima, whole_grid_try.maxima))
      << "pieces: count " << pass.whole_maxima.lengthened_distance_count << ", limit "
      << pass.whole_maxima.surface_tension_step_limit << "; whole grid: count "
      << whole_grid_try.maxima.lengthened_distance_count << ", limit "
      << whole_grid_try.maxima.surface_tension_step_limit;
}

PassPlan BuildPlan(std::uint64_t step_try, std::optional<std::uint32_t> failing_range = std::nullopt) {
  return {.step_try = step_try, .failing_range = failing_range};
}

TEST(SnapshotRangeInPieces, PiecesGiveTheWholeGrid_SameFields) {
  // 9 blocks in 5 ranges of 2 (the last of 1): after the five ranges of the first try the whole buffers equal, by field
  // words, one whole-grid ComputeDistanceToSurface and FindLiquidSurface of that try, the maxima exactly and the mark
  // the try; the second pass, of the other try, equals the whole-grid run of that try (a pass starts again at block 0,
  // so no count of the first remains).
  const std::unique_ptr<Scene> scene = BuildScene(0.0);
  ASSERT_NE(scene, nullptr);
  ASSERT_EQ(scene->range_pieces.size(), 5U);
  const std::vector<WholeGridTry> whole_grid_tries = BuildWholeGridTries(*scene);
  ASSERT_EQ(whole_grid_tries.size(), 2U);
  const std::array<PassPlan, 2> plans = {BuildPlan(kFirstTry), BuildPlan(kSecondTry)};
  const std::vector<PassObservation> passes = BuildPassObservations(*scene, WrongRule::kNone, plans);
  ASSERT_EQ(passes.size(), 2U);
  CheckPassEqualsWholeGrid(passes[0], whole_grid_tries[0]);
  CheckPassEqualsWholeGrid(passes[1], whole_grid_tries[1]);
  // The two tries differ, so a pass that kept the other's words would fail the comparison.
  EXPECT_NE(whole_grid_tries[0].words, whole_grid_tries[1].words);
  EXPECT_FALSE(FindFirstMarkDifference(whole_grid_tries, passes).has_value());
}

TEST(SnapshotRangeInPieces, SurfaceTension_PiecesGiveTheWholeGrid_SameFields) {
  // With a surface tension the first pass also writes the curvature records, kept in each range's piece in the piece's
  // cell places: after the ranges the whole buffers hold them in the whole grid's order and cell places, and the least
  // step limit of the ranges is the whole grid's.
  const std::unique_ptr<Scene> scene = BuildScene(kSurfaceTension);
  ASSERT_NE(scene, nullptr);
  const std::vector<WholeGridTry> whole_grid_tries = BuildWholeGridTries(*scene);
  ASSERT_EQ(whole_grid_tries.size(), 2U);
  EXPECT_LT(whole_grid_tries[0].maxima.surface_tension_step_limit, std::numeric_limits<double>::infinity());
  const std::array<PassPlan, 2> plans = {BuildPlan(kFirstTry), BuildPlan(kSecondTry)};
  std::vector<std::uint32_t> record_counts;
  const std::vector<PassObservation> passes = BuildPassObservations(*scene, WrongRule::kNone, plans, &record_counts);
  ASSERT_EQ(passes.size(), 2U);
  CheckPassEqualsWholeGrid(passes[0], whole_grid_tries[0]);
  CheckPassEqualsWholeGrid(passes[1], whole_grid_tries[1]);
  // The records are there, and the whole buffers hold as many as the whole-grid run wrote (the words past them hold no
  // record in either).
  ASSERT_EQ(record_counts.size(), 2U);
  EXPECT_GT(record_counts[0], 0U);
  EXPECT_GT(record_counts[1], 0U);
}

// A first try that passes, a second try that fails in `failing_range`, and the second try again: the mark is the first
// try, 0 and the second try, and the checker finds no difference.
void CheckFailureInRangeThenSuccess(
    const Scene& scene,
    const std::vector<WholeGridTry>& tries,
    std::uint32_t failing_range
) {
  for (const std::uint64_t first_try : {kFirstTry, kSecondTry}) {
    const std::uint64_t other_try = first_try == kFirstTry ? kSecondTry : kFirstTry;
    const std::array<PassPlan, 3> plans = {
        BuildPlan(first_try),
        BuildPlan(other_try, failing_range),
        BuildPlan(other_try),
    };
    const std::vector<PassObservation> passes = BuildPassObservations(scene, WrongRule::kNone, plans);
    ASSERT_EQ(passes.size(), 3U);
    EXPECT_EQ(passes[0].whole_mark, first_try) << "range " << failing_range;
    EXPECT_EQ(passes[1].whole_mark, 0U) << "range " << failing_range;
    EXPECT_EQ(passes[2].whole_mark, other_try) << "range " << failing_range;
    const std::optional<std::string> difference = FindFirstMarkDifference(tries, passes);
    EXPECT_FALSE(difference.has_value()) << "range " << failing_range << ": " << difference.value_or("");
  }
}

TEST(SnapshotRangeInPieces, FailureInEachRangeInTurn_MarkIsZeroThenTheTry) {
  const std::unique_ptr<Scene> scene = BuildScene(0.0);
  ASSERT_NE(scene, nullptr);
  const std::vector<WholeGridTry> whole_grid_tries = BuildWholeGridTries(*scene);
  ASSERT_EQ(whole_grid_tries.size(), 2U);
  for (std::uint32_t failing_range = 0; failing_range < scene->range_pieces.size(); ++failing_range) {
    CheckFailureInRangeThenSuccess(*scene, whole_grid_tries, failing_range);
  }
}

TEST(SnapshotRangeInPieces, MarkOnTheFirstSuccess_FailsTheCheckerWhereProductionPasses) {
  // The rule "the mark is set after the first range that succeeds and a later failure leaves it": a pass of the first
  // try, then one of the second that fails in its second range. Production leaves the mark 0 and the checker is
  // content; the wrong rule leaves the second try's mark over words of no try, and the checker names it.
  const std::unique_ptr<Scene> scene = BuildScene(0.0);
  ASSERT_NE(scene, nullptr);
  const std::vector<WholeGridTry> whole_grid_tries = BuildWholeGridTries(*scene);
  ASSERT_EQ(whole_grid_tries.size(), 2U);
  const std::array<PassPlan, 2> plans = {BuildPlan(kFirstTry), BuildPlan(kSecondTry, 1)};
  const std::vector<PassObservation> production = BuildPassObservations(*scene, WrongRule::kNone, plans);
  const std::vector<PassObservation> wrong = BuildPassObservations(*scene, WrongRule::kMarkOnFirstSuccess, plans);
  ASSERT_EQ(production.size(), 2U);
  ASSERT_EQ(wrong.size(), 2U);
  EXPECT_FALSE(FindFirstMarkDifference(whole_grid_tries, production).has_value());
  const std::optional<std::string> difference = FindFirstMarkDifference(whole_grid_tries, wrong);
  ASSERT_TRUE(difference.has_value());
  EXPECT_TRUE(difference->contains("mark on the first success")) << *difference;
}

// NOLINTEND(readability-function-cognitive-complexity, bugprone-unchecked-optional-access,
// bugprone-easily-swappable-parameters, bugprone-implicit-widening-of-multiplication-result, modernize-use-ranges)

}  // namespace
}  // namespace fluidity::pressure
