// Functional test: ParticlesToGrid on grid pieces, one range of cell blocks at a time, against the run on the whole
// grid (design 04, section 6 "Ranges and border").
//
// A batch loads a range, the touching layer around it and the touching layer around both, as the step stacks them for
// this stage (BuildPieceBlocks), the grid piece of all three and the particles of every loaded block
// (WriteParticleGroups). The stage runs on the piece with the piece's range. Every face of the range must hold the
// same field words as the face of the whole-grid run, found through the piece map. The border particles are only read:
// they are never written back. The sums of a particle of the range or of the first layer equal the whole grid's,
// because the piece holds the second layer too; the sums of a particle of the second layer may differ and no face of
// the range reads them.
//
// Failures: step 1 checks the values of every loaded particle, the border's included, so a bad value is reported by
// every batch that loads the particle. Step 2 reports a particle without a face on its side only for a particle of the
// range, so the other batches that load it succeed. The failure tests show that each batch reports what the whole-grid
// run reports when it must, and succeeds otherwise.
//
// Sides: the plate of the size-step scene stands at y = 0.4 m. A particle that carries a plate side must
// stand where the faces around it carry that side. FindSideOfParticle gives each cloud particle a side for which the
// stage finds a same-side face on every axis at its position: the side it prefers when that works, else the other
// plate side, else no plate.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "fluidity/base/axis.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/border_block_steps.h"
#include "fluidity/grid/cell_block_range.h"
#include "fluidity/grid/find_cell_at.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_piece.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/cell_block_range_cases.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/grid/testing/staggered_grid_cases.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particle_groups.h"
#include "fluidity/particles/particles_try.h"
#include "fluidity/particles/testing/particles_support.h"
#include "fluidity/transfer/on_processor_views.h"
#include "fluidity/transfer/particles_to_grid.h"
#include "fluidity/transfer/same_side_weights.h"
#include "fluidity/transfer/solids_at_faces.h"
#include "fluidity/transfer/testing/transfer_scenes.h"
#include "fluidity/transfer/transfer_arrays.h"
#include "fluidity/transfer/transfer_error.h"
#include "fluidity/transfer/transfer_settings.h"

namespace fluidity::transfer {
namespace {

constexpr TransferSettings kNoMinimum = {.min_weight_sum_at_face = 0.0};
constexpr double kInfinity = std::numeric_limits<double>::infinity();
constexpr contact::PlateSide kNoSide = {};
constexpr contact::PlateSide kAgainstPlate = {.plate_id = kPlateId, .side = contact::SolidSide::kAgainstNormal};
constexpr contact::PlateSide kAlongPlate = {.plate_id = kPlateId, .side = contact::SolidSide::kAlongNormal};
// The id of the one bad particle of the failure tests: it stands in a block that is only in the border of some batch.
constexpr std::uint64_t kBadParticleId = 1;
// A side no face carries.
constexpr contact::PlateSide kSideOfNoFace = {.plate_id = 99, .side = contact::SolidSide::kAgainstNormal};

// The grid, the particles and the arrays of the whole-grid run. `test_grid` is first, so it is destroyed last.
struct WholeScene {
  std::unique_ptr<grid::TestGrid> test_grid;
  SceneParticles scene_particles;
  SceneArrays scene_arrays;
  std::vector<std::uint8_t> material_is_counted;
  std::vector<contact::Solid> solids;
};

// The whole scene of `specs` on `built_grid`, with `solids` applied at its faces.
std::optional<WholeScene> BuildWholeSceneOn(
    std::expected<grid::TestGrid, grid::GridFailure> built_grid,
    std::span<const ParticleSpec> specs,
    std::vector<contact::Solid> solids
) {
  if (!built_grid.has_value()) {
    return std::nullopt;
  }
  auto moved_grid = std::make_unique<grid::TestGrid>(*std::move(built_grid));
  const std::array<SceneMaterialKind, 1> kinds = {SceneMaterialKind::kLiquidWithPlateSide};
  const auto materials = BuildSceneMaterials(kinds);
  auto scene_particles = BuildSceneParticles(RunOn::kCpu, moved_grid->grid, specs, materials);
  if (!scene_particles.has_value()) {
    return std::nullopt;
  }
  auto scene_arrays =
      BuildSceneArrays(RunOn::kCpu, scene_particles->owner->particles, moved_grid->grid, 1, FilledFromSolved::kNotKept);
  if (!scene_arrays.has_value()) {
    return std::nullopt;
  }
  if (!ApplySolidsAtFaces(scene_arrays->solids_at_start, moved_grid->grid, solids, 0.0).has_value()) {
    return std::nullopt;
  }
  return WholeScene{
      .test_grid = std::move(moved_grid),
      .scene_particles = std::move(*scene_particles),
      .scene_arrays = std::move(*scene_arrays),
      .material_is_counted = {1},
      .solids = std::move(solids),
  };
}

// The size-step scene of `specs`, with the plate at y = 0.4 m.
std::optional<WholeScene> BuildWholeScene(std::span<const ParticleSpec> specs) {
  return BuildWholeSceneOn(BuildSizeStepGrid(RunOn::kCpu), specs, {PlateAtY(0.4)});
}

// True when the particle at `position` with `plate_side` has a same-side face on every axis in `staggered_grid`, with
// the solids `solids_at_start` holds at its faces.
bool ComputeHasFacesOnSide(
    const grid::StaggeredGrid& staggered_grid,
    const SolidsAtFaces& solids_at_start,
    Vec3 position,
    contact::PlateSide plate_side
) {
  const grid::GridTables tables = staggered_grid.tables(RunOn::kCpu);
  const SolidsAtFacesOnProcessor solids = ToSolidsAtFacesOnProcessor(solids_at_start);
  TransferError error = TransferError::kInternalFault;
  Axis failing_axis = Axis::kX;
  ComputeParticleSums(tables, position, plate_side, solids, &error, &failing_axis);
  return error == TransferError::kNone;
}

std::optional<contact::PlateSide>
FindSideOfParticle(const WholeScene& probe, Vec3 position, contact::PlateSide preferred) {
  const contact::PlateSide other = preferred == kAgainstPlate ? kAlongPlate : kAgainstPlate;
  for (const contact::PlateSide candidate : {preferred, other, kNoSide}) {
    if (ComputeHasFacesOnSide(probe.test_grid->grid, probe.scene_arrays.solids_at_start, position, candidate)) {
      return candidate;
    }
  }
  return std::nullopt;
}

// 200 particles of the cloud of the values test: BuildCloud(200, {0.1,0.1,0.1}, {1.5,0.7,0.7}), masses 1 to 1.4 times
// 0.125e-3 kg, velocities and fitted entries in [-1, 1], each on a plate side that has faces around it.
std::optional<std::vector<ParticleSpec>> BuildCloudSpecs() {
  const auto probe = BuildWholeScene({});
  if (!probe.has_value()) {
    return std::nullopt;
  }
  particles::SplitMix64 generator{.state = particles::kTestSeed + 1};
  const auto draw = [&generator] {
    return (2.0 * particles::ComputeNextUnitDouble(generator)) - 1.0;
  };
  std::vector<ParticleSpec> specs = BuildCloud(200, {.x = 0.1, .y = 0.1, .z = 0.1}, {.x = 1.5, .y = 0.7, .z = 0.7});
  std::size_t index = 0;
  for (ParticleSpec& spec : specs) {
    const contact::PlateSide preferred = spec.position.y > 0.4 ? kAlongPlate : kAgainstPlate;
    const auto side = FindSideOfParticle(*probe, spec.position, preferred);
    if (!side.has_value()) {
      return std::nullopt;
    }
    spec.plate_side = *side;
    spec.mass = 0.125e-3 * (1.0 + (0.1 * static_cast<double>(index % 5)));
    spec.velocity = {.x = draw(), .y = draw(), .z = draw()};
    spec.fitted_velocity_change = {
        .xx = draw(),
        .xy = draw(),
        .xz = draw(),
        .yx = draw(),
        .yy = draw(),
        .yz = draw(),
        .zx = draw(),
        .zy = draw(),
        .zz = draw(),
    };
    ++index;
  }
  return specs;
}

std::expected<ParticlesToGridResult, TransferFailure> ApplyStageToWholeScene(WholeScene& scene) {
  const ParticlesToGridInputs inputs = {
      .grid = scene.test_grid->grid,
      .blocks = scene.test_grid->grid.all_blocks(),
      .particles_try = scene.scene_particles.particles_try,
      .material_is_counted = scene.material_is_counted,
      .solids_at_start = scene.scene_arrays.solids_at_start,
      .internal_force_per_area = {},
      .step_try = 1,
  };
  return ParticlesToGrid(
      inputs,
      kNoMinimum,
      scene.scene_arrays.grid_from_particles,
      scene.scene_arrays.transfer_buffers
  );
}

// One batch: the grid piece of a range and its border, the particles loaded into it and the arrays bound to it. The
// owner of the piece's buffers is first, so it is destroyed last.
struct Batch {
  std::unique_ptr<std::expected<grid::TestGrid, grid::GridFailure>> buffer_owner;
  std::unique_ptr<grid::GridPiece> piece;
  SceneParticles loaded_particles;
  SceneArrays scene_arrays;
  std::vector<std::uint8_t> material_is_counted;
};

// The blocks of `blocks` and `layer`, ascending.
std::vector<grid::CellBlockIndex>
BuildMergedBlocks(std::span<const grid::CellBlockIndex> blocks, std::span<const grid::CellBlockIndex> layer) {
  std::vector<grid::CellBlockIndex> merged(blocks.begin(), blocks.end());
  merged.insert(merged.end(), layer.begin(), layer.end());
  std::ranges::sort(merged, {}, &grid::CellBlockIndex::value);
  return merged;
}

// The border blocks of `range` as the step stacks them for this stage: the touching layer around the range, then the
// touching layer around the range and that layer (stage 3's layer, which the sums of the first layer's particles
// need). With `is_second_layer_left_out` only the first layer. Ascending, outside the range. Fails the running test and
// gives nothing when a search fails.
std::optional<std::vector<grid::CellBlockIndex>>
BuildPieceBorder(const grid::StaggeredGrid& whole_grid, grid::CellBlockRange range, bool is_second_layer_left_out) {
  std::vector<grid::CellBlockIndex> range_blocks;
  range_blocks.reserve(range.block_count);
  for (std::uint32_t offset = 0; offset < range.block_count; ++offset) {
    range_blocks.push_back({.value = range.first_block + offset});
  }
  const auto first_layer = grid::FindBorderBlocks(whole_grid, range_blocks, grid::BorderWidth::kTouchingCells);
  if (!first_layer.has_value()) {
    ADD_FAILURE() << "the first layer cannot be found for the range starting at " << range.first_block;
    return std::nullopt;
  }
  if (is_second_layer_left_out) {
    return *first_layer;
  }
  const std::vector<grid::CellBlockIndex> range_and_first_layer = BuildMergedBlocks(range_blocks, *first_layer);
  const auto second_layer =
      grid::FindBorderBlocks(whole_grid, range_and_first_layer, grid::BorderWidth::kTouchingCells);
  if (!second_layer.has_value()) {
    ADD_FAILURE() << "the second layer cannot be found for the range starting at " << range.first_block;
    return std::nullopt;
  }
  return BuildMergedBlocks(*first_layer, *second_layer);
}

// Loads the batch of `range` from `whole`: the range with two touching layers around it (one when
// `is_second_layer_left_out`, which is short of what the stage needs), the piece, a loaded try filled by
// WriteParticleGroups, the arrays bound to the piece and the solids at its faces. Fails the running test and gives
// nothing when a step fails.
std::optional<Batch>
BuildBatch(const WholeScene& whole, grid::CellBlockRange range, bool is_second_layer_left_out = false) {
  const grid::StaggeredGrid& whole_grid = whole.test_grid->grid;
  const auto piece_border = BuildPieceBorder(whole_grid, range, is_second_layer_left_out);
  if (!piece_border.has_value()) {
    return std::nullopt;
  }
  const grid::GridInputs no_cells = {
      .frame = whole_grid.tables(RunOn::kCpu).frame,
      .active_cells = {},
      .version = {.value = 1},
  };
  auto buffer_owner = std::make_unique<std::expected<grid::TestGrid, grid::GridFailure>>(
      grid::BuildTestGrid(no_cells, {.max_cell_blocks = whole_grid.counts().cell_blocks})
  );
  if (!buffer_owner->has_value()) {
    ADD_FAILURE() << "the buffers of the piece cannot be built";
    return std::nullopt;
  }
  grid::GridBuffers buffers = grid::TakeEmptyGridBuffers(*buffer_owner);
  auto piece = grid::BuildGridPiece(whole_grid, range, *piece_border, buffers);
  if (!piece.has_value()) {
    ADD_FAILURE() << "BuildGridPiece failed for the range starting at " << range.first_block;
    return std::nullopt;
  }
  auto moved_piece = std::make_unique<grid::GridPiece>(std::move(*piece));
  const std::array<SceneMaterialKind, 1> kinds = {SceneMaterialKind::kLiquidWithPlateSide};
  auto loaded_particles = BuildSceneParticles(RunOn::kCpu, moved_piece->grid(), {}, BuildSceneMaterials(kinds));
  if (!loaded_particles.has_value()) {
    ADD_FAILURE() << "the particles of the batch cannot be built";
    return std::nullopt;
  }
  const auto written = particles::WriteParticleGroups(
      loaded_particles->particles_try,
      *moved_piece,
      whole.scene_particles.particles_try
  );
  if (!written.has_value()) {
    ADD_FAILURE() << "WriteParticleGroups failed for the range starting at " << range.first_block;
    return std::nullopt;
  }
  auto scene_arrays = BuildSceneArrays(
      RunOn::kCpu,
      loaded_particles->owner->particles,
      moved_piece->grid(),
      1,
      FilledFromSolved::kNotKept
  );
  if (!scene_arrays.has_value()) {
    ADD_FAILURE() << "the arrays of the batch cannot be built";
    return std::nullopt;
  }
  if (!ApplySolidsAtFaces(scene_arrays->solids_at_start, moved_piece->grid(), whole.solids, 0.0).has_value()) {
    ADD_FAILURE() << "the solids cannot be applied to the piece";
    return std::nullopt;
  }
  return Batch{
      .buffer_owner = std::move(buffer_owner),
      .piece = std::move(moved_piece),
      .loaded_particles = std::move(*loaded_particles),
      .scene_arrays = std::move(*scene_arrays),
      .material_is_counted = {1},
  };
}

std::expected<ParticlesToGridResult, TransferFailure> ApplyStageToBatch(Batch& batch) {
  const ParticlesToGridInputs inputs = {
      .grid = batch.piece->grid(),
      .blocks = batch.piece->range(),
      .particles_try = batch.loaded_particles.particles_try,
      .material_is_counted = batch.material_is_counted,
      .solids_at_start = batch.scene_arrays.solids_at_start,
      .internal_force_per_area = {},
      .step_try = 1,
  };
  return ParticlesToGrid(
      inputs,
      kNoMinimum,
      batch.scene_arrays.grid_from_particles,
      batch.scene_arrays.transfer_buffers
  );
}

// True when the loaded try of the batch holds the particle with `particle_id`.
bool ComputeIsLoaded(const Batch& batch, std::uint64_t particle_id) {
  const auto fields =
      particles::BuildFieldsToRead(batch.loaded_particles.particles_try, 0, batch.piece->grid().all_blocks());
  if (!fields.has_value()) {
    ADD_FAILURE() << "the loaded arrays cannot be read";
    return false;
  }
  for (std::size_t index = 0; index < fields->particle_count; ++index) {
    if (fields->id[index] == particle_id) {
      return true;
    }
  }
  return false;
}

// True when a block of the batch's range holds the particle with `particle_id`.
bool ComputeIsInRange(const Batch& batch, std::uint64_t particle_id) {
  const auto fields = particles::BuildFieldsToRead(batch.loaded_particles.particles_try, 0, batch.piece->range());
  if (!fields.has_value()) {
    ADD_FAILURE() << "the loaded arrays of the range cannot be read";
    return false;
  }
  for (std::size_t index = 0; index < fields->particle_count; ++index) {
    if (fields->id[index] == particle_id) {
      return true;
    }
  }
  return false;
}

// How many blocks of the range of `batch` hold values that differ from the whole run's, block by block through the
// piece map. The stage ran on the batch and on `whole` already.
std::uint64_t ComputeBlocksDifferingFromWholeRun(const WholeScene& whole, const Batch& batch) {
  std::uint64_t blocks_differing = 0;
  const auto piece_map = batch.piece->block_in_whole_grid();
  for (std::uint32_t offset = 0; offset < batch.piece->range().block_count; ++offset) {
    const std::uint32_t block_in_piece = batch.piece->range().first_block + offset;
    const std::uint32_t block_in_whole = piece_map[block_in_piece].value;
    const std::vector<std::uint64_t> piece_words = ToFieldWords(
        batch.piece->grid(),
        {.first_block = block_in_piece, .block_count = 1},
        batch.scene_arrays.grid_from_particles
    );
    const std::vector<std::uint64_t> whole_words = ToFieldWords(
        whole.test_grid->grid,
        {.first_block = block_in_whole, .block_count = 1},
        whole.scene_arrays.grid_from_particles
    );
    if (piece_words != whole_words) {
      ++blocks_differing;
    }
  }
  return blocks_differing;
}

// ---- tests ---------------------------------------------------------------------------------------------------------

// Each range of the cut equals the whole-grid run, block by block through the piece map. The cut has the ranges of
// `expected_range_sizes` blocks, in order. At least `min_faces_from_particles` faces of the whole run have a value.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
void CheckBatchesEqualWholeRun(
    WholeScene& whole,
    std::uint32_t max_blocks_per_range,
    const std::vector<std::uint32_t>& expected_range_sizes,
    std::uint64_t min_faces_from_particles
) {
  const auto whole_result = ApplyStageToWholeScene(whole);
  ASSERT_TRUE(whole_result.has_value());
  const auto ranges = grid::BuildRanges(whole.test_grid->grid, max_blocks_per_range);
  ASSERT_TRUE(ranges.has_value());
  std::vector<std::uint32_t> range_sizes;
  for (const grid::CellBlockRange& range : *ranges) {
    range_sizes.push_back(range.block_count);
  }
  ASSERT_EQ(range_sizes, expected_range_sizes);

  std::uint64_t count_from_particles = 0;
  std::uint64_t count_too_few = 0;
  std::uint64_t blocks_compared = 0;
  for (const grid::CellBlockRange& range : *ranges) {
    auto batch = BuildBatch(whole, range);
    ASSERT_TRUE(batch.has_value());
    ASSERT_EQ(batch->piece->range_in_whole_grid().first_block, range.first_block);
    ASSERT_EQ(batch->piece->range_in_whole_grid().block_count, range.block_count);
    const auto batch_result = ApplyStageToBatch(*batch);
    ASSERT_TRUE(batch_result.has_value())
        << "range starting at " << range.first_block << ": error " << static_cast<int>(batch_result.error().error)
        << " id " << batch_result.error().particle_id;
    count_from_particles += batch_result->face_count_from_particles;
    count_too_few += batch_result->face_count_too_few_particles;
    const auto piece_map = batch->piece->block_in_whole_grid();
    for (std::uint32_t offset = 0; offset < batch->piece->range().block_count; ++offset) {
      const std::uint32_t block_in_piece = batch->piece->range().first_block + offset;
      const std::uint32_t block_in_whole = piece_map[block_in_piece].value;
      const std::vector<std::uint64_t> piece_words = ToFieldWords(
          batch->piece->grid(),
          {.first_block = block_in_piece, .block_count = 1},
          batch->scene_arrays.grid_from_particles
      );
      const std::vector<std::uint64_t> whole_words = ToFieldWords(
          whole.test_grid->grid,
          {.first_block = block_in_whole, .block_count = 1},
          whole.scene_arrays.grid_from_particles
      );
      EXPECT_FALSE(whole_words.empty());
      EXPECT_EQ(piece_words, whole_words) << "range starting at " << range.first_block << ", block " << block_in_whole;
      ++blocks_compared;
    }
  }
  EXPECT_EQ(blocks_compared, whole.test_grid->grid.counts().cell_blocks);
  EXPECT_EQ(count_from_particles, whole_result->face_count_from_particles);
  EXPECT_EQ(count_too_few, whole_result->face_count_too_few_particles);
  EXPECT_GT(count_from_particles, min_faces_from_particles);
}

// Two ranges of the 10 blocks.
TEST(ParticlesToGrid, SplitIntoTwoRanges_SameFields) {
  const auto specs = BuildCloudSpecs();
  ASSERT_TRUE(specs.has_value());
  auto whole = BuildWholeScene(*specs);
  ASSERT_TRUE(whole.has_value());
  CheckBatchesEqualWholeRun(*whole, 5, {5, 5}, 100);
}

// Four ranges: 3, 3, 3 and 1 blocks, the last a range of one block.
TEST(ParticlesToGrid, SplitIntoFourRanges_SameFields) {
  const auto specs = BuildCloudSpecs();
  ASSERT_TRUE(specs.has_value());
  auto whole = BuildWholeScene(*specs);
  ASSERT_TRUE(whole.has_value());
  CheckBatchesEqualWholeRun(*whole, 3, {3, 3, 3, 1}, 100);
}

// The grid of the grid test ParticleSums_NeedAFaceBeyondTheNearBorder (BuildCarriedSumsCells, cells 1 m wide at the
// biggest size level) with a particle at {0.95, 0.5, 0.5} m. In the piece of the size-level-1 block of x in [2, 4)
// and its touching layer alone, that particle's sums would miss a face of the layer beyond; with the second touching
// layer they equal the whole grid's, and so do the fields of every range of one block. The test checks that the first
// layer alone gives a wrong field for some range. No solid: every particle has no plate side.
TEST(ParticlesToGrid, CarriedSumsGeometry_SameFieldsAsOneRun) {
  const std::vector<grid::CellId> cells = grid::BuildCarriedSumsCells();
  const grid::GridInputs inputs = grid::ToInputs(grid::ToUnitFrame(2), cells);
  const auto positions = std::to_array<Vec3>({
      {.x = -1.5, .y = 0.5, .z = 0.5},
      {.x = -0.75, .y = 0.25, .z = 0.25},
      {.x = -0.25, .y = 0.75, .z = 0.25},
      {.x = 0.3, .y = 0.4, .z = 0.6},
      {.x = 0.95, .y = 0.5, .z = 0.5},
      {.x = 1.2, .y = 0.3, .z = 0.7},
      {.x = 1.5, .y = 0.5, .z = 0.5},
      {.x = 2.25, .y = 0.25, .z = 0.25},
      {.x = 2.25, .y = 0.75, .z = 0.25},
      {.x = 2.75, .y = 0.75, .z = 0.75},
      {.x = 3.5, .y = 0.5, .z = 0.5},
  });
  std::vector<ParticleSpec> specs;
  specs.reserve(positions.size());
  for (std::size_t index = 0; index < positions.size(); ++index) {
    const auto scale = static_cast<double>(index + 1);
    specs.push_back({
        .position = positions[index],
        .velocity = {.x = 0.1 * scale, .y = -0.05 * scale, .z = 0.02 * scale},
        .mass = 1.0e-3 * (1.0 + (0.1 * scale)),
    });
  }
  auto whole = BuildWholeSceneOn(grid::BuildTestGrid(inputs), specs, {});
  ASSERT_TRUE(whole.has_value());
  const std::uint32_t block_count = whole->test_grid->grid.counts().cell_blocks;
  CheckBatchesEqualWholeRun(*whole, 1, std::vector<std::uint32_t>(block_count, 1), 0);

  // Self-check (the whole run was made above): with the first layer alone, some range of one block gets a field that
  // differs from the whole run's.
  std::uint64_t blocks_differing_with_first_layer = 0;
  for (std::uint32_t first_block = 0; first_block < block_count; ++first_block) {
    auto short_batch = BuildBatch(*whole, {.first_block = first_block, .block_count = 1}, true);
    ASSERT_TRUE(short_batch.has_value());
    ASSERT_TRUE(ApplyStageToBatch(*short_batch).has_value());
    blocks_differing_with_first_layer += ComputeBlocksDifferingFromWholeRun(*whole, *short_batch);
  }
  EXPECT_GE(blocks_differing_with_first_layer, 1U);
}

// The scene of the test below: 16 cells 1 m wide along x, one cell thick in y and z, and a particle at each of
// positions_x, those beyond x = 11 m on the side along the plate's normal.
std::optional<WholeScene> BuildLineScene(std::span<const double> positions_x) {
  std::vector<grid::CellId> cells;
  cells.reserve(16);
  for (std::int32_t cell_x = 0; cell_x < 16; ++cell_x) {
    cells.push_back(grid::ToCell(0, cell_x, 0, 0));
  }
  std::vector<ParticleSpec> specs;
  specs.reserve(positions_x.size());
  for (std::size_t index = 0; index < positions_x.size(); ++index) {
    const auto scale = static_cast<double>(index + 1);
    const bool is_along_plate = positions_x[index] > 11.0;
    specs.push_back({
        .position = {.x = positions_x[index], .y = 0.5, .z = 0.5},
        .velocity = {.x = 0.1 * scale, .y = -0.05 * scale, .z = 0.02 * scale},
        .mass = 1.0e-3 * (1.0 + (0.1 * scale)),
        .plate_side = is_along_plate ? kAlongPlate : kNoSide,
    });
  }
  return BuildWholeSceneOn(grid::BuildTestGrid(grid::ToInputs(grid::ToUnitFrame(1), cells)), specs, {PlateAtX(11.0)});
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
void CheckSecondLayerParticleDoesNotFailTheBatch() {
  constexpr std::uint64_t kSecondLayerParticleId = 6;
  constexpr std::uint64_t kBeyondPieceParticleId = 7;
  const std::array<double, 7> positions_x = {0.5, 2.3, 3.4, 4.5, 6.7, 11.9, 12.4};
  auto whole = BuildLineScene(positions_x);
  ASSERT_TRUE(whole.has_value());
  ASSERT_EQ(whole->test_grid->grid.counts().cell_blocks, 4U);
  const Vec3 second_layer_position = {.x = positions_x[kSecondLayerParticleId - 1], .y = 0.5, .z = 0.5};
  EXPECT_TRUE(ComputeHasFacesOnSide(
      whole->test_grid->grid,
      whole->scene_arrays.solids_at_start,
      second_layer_position,
      kAlongPlate
  ));

  const grid::CellPlaceIndex first_cell =
      grid::FindCellAt(whole->test_grid->grid.tables(RunOn::kCpu), {.x = positions_x[0], .y = 0.5, .z = 0.5});
  auto batch = BuildBatch(*whole, {.first_block = grid::ToCellBlockIndex(first_cell).value, .block_count = 1});
  ASSERT_TRUE(batch.has_value());
  ASSERT_TRUE(ComputeIsLoaded(*batch, kSecondLayerParticleId));
  ASSERT_FALSE(ComputeIsInRange(*batch, kSecondLayerParticleId));
  ASSERT_FALSE(ComputeIsLoaded(*batch, kBeyondPieceParticleId));
  EXPECT_FALSE(ComputeHasFacesOnSide(
      batch->piece->grid(),
      batch->scene_arrays.solids_at_start,
      second_layer_position,
      kAlongPlate
  ));
  const auto batch_result = ApplyStageToBatch(*batch);
  EXPECT_TRUE(batch_result.has_value()) << "error " << static_cast<int>(batch_result.error().error) << " id "
                                        << batch_result.error().particle_id;
  CheckBatchesEqualWholeRun(*whole, 1, {1, 1, 1, 1}, 0);
}

// A line of 16 cells 1 m wide along x (4 blocks of 4 cells) with a plate at x = 11 m. The faces at x = 12 and 13 m
// carry the side along the plate's normal; the face at x = 11 m is inside the plate. A particle at x = 11.9 m on that
// side has its X faces on that side in the block of x in [12, 16) only. A batch for the block of x in [0, 4) loads the
// blocks of x in [4, 8) and [8, 12) as its two layers, so the particle is loaded, in the second layer, and the piece
// has no X face on its side: its sums fail there. The batch must still succeed and give the fields of the whole run,
// because no face of its range reads that particle.
TEST(ParticlesToGrid, ParticleOfSecondLayerWithNoSameSideFace_DoesNotFailTheBatch) {
  CheckSecondLayerParticleDoesNotFailTheBatch();
}

// How many batches held the bad particle in the range, only in the border, and not at all.
struct BatchCoverage {
  int in_range = 0;
  int only_in_border = 0;
  int not_loaded = 0;
};

// One particle is bad: with a velocity written after the grouping, or by the specs. The whole-grid run fails with its
// id. Every batch whose range holds it reports the same failure, field for field. A batch that holds it only in its
// border reports it when `is_reported_from_border` (a bad value, found in step 1 for every loaded particle) and
// succeeds when not (a particle with no face on its side, found in step 2 for the particles of the range only). Every
// batch that does not load it succeeds.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
BatchCoverage CheckBadParticleIsReportedAsWholeRunReports(
    std::span<const ParticleSpec> specs,
    std::uint64_t bad_particle_id,
    TransferError expected_error,
    bool is_velocity_written_after_grouping,
    bool is_reported_from_border
) {
  BatchCoverage coverage;
  auto whole = BuildWholeScene(specs);
  if (!whole.has_value()) {
    ADD_FAILURE() << "the whole scene cannot be built";
    return coverage;
  }
  if (is_velocity_written_after_grouping) {
    const auto applied = ApplyVelocityToParticle(
        whole->scene_particles,
        whole->test_grid->grid,
        bad_particle_id,
        {.x = kInfinity, .y = 0.0, .z = 0.0}
    );
    if (!applied.has_value()) {
      ADD_FAILURE() << "the velocity cannot be written";
      return coverage;
    }
  }
  const auto whole_result = ApplyStageToWholeScene(*whole);
  EXPECT_FALSE(whole_result.has_value());
  if (whole_result.has_value()) {
    return coverage;
  }
  EXPECT_EQ(whole_result.error().error, expected_error);
  EXPECT_EQ(whole_result.error().particle_id, bad_particle_id);
  const auto ranges = grid::BuildRanges(whole->test_grid->grid, 1);
  if (!ranges.has_value()) {
    ADD_FAILURE() << "BuildRanges failed";
    return coverage;
  }
  for (const grid::CellBlockRange& range : *ranges) {
    auto batch = BuildBatch(*whole, range);
    if (!batch.has_value()) {
      return coverage;
    }
    const auto batch_result = ApplyStageToBatch(*batch);
    if (!ComputeIsLoaded(*batch, bad_particle_id)) {
      ++coverage.not_loaded;
      EXPECT_TRUE(batch_result.has_value())
          << "range starting at " << range.first_block << ": error " << static_cast<int>(batch_result.error().error)
          << " id " << batch_result.error().particle_id;
      continue;
    }
    const bool is_in_range = ComputeIsInRange(*batch, bad_particle_id);
    if (is_in_range) {
      ++coverage.in_range;
    } else {
      ++coverage.only_in_border;
    }
    const bool is_failure_expected = is_in_range || is_reported_from_border;
    EXPECT_EQ(batch_result.has_value(), !is_failure_expected) << "range starting at " << range.first_block;
    if (is_failure_expected && !batch_result.has_value()) {
      EXPECT_EQ(ToFieldWords(batch_result.error()), ToFieldWords(whole_result.error()))
          << "range starting at " << range.first_block;
    }
  }
  return coverage;
}

TEST(ParticlesToGrid, NonFiniteVelocityInBatches_BatchReportsWhatWholeRunReports) {
  auto specs = BuildCloudSpecs();
  ASSERT_TRUE(specs.has_value());
  const BatchCoverage coverage =
      CheckBadParticleIsReportedAsWholeRunReports(*specs, kBadParticleId, TransferError::kBadInput, true, true);
  EXPECT_EQ(coverage.in_range, 1);
  EXPECT_GE(coverage.only_in_border, 1);
  EXPECT_GE(coverage.not_loaded, 1);
}

TEST(ParticlesToGrid, NoSameSideFaceInBatches_BatchReportsWhatWholeRunReports) {
  auto specs = BuildCloudSpecs();
  ASSERT_TRUE(specs.has_value());
  (*specs)[kBadParticleId - 1].plate_side = kSideOfNoFace;
  const BatchCoverage coverage = CheckBadParticleIsReportedAsWholeRunReports(
      *specs,
      kBadParticleId,
      TransferError::kNoFaceOnSameSide,
      false,
      false
  );
  EXPECT_EQ(coverage.in_range, 1);
  EXPECT_GE(coverage.only_in_border, 1);
  EXPECT_GE(coverage.not_loaded, 1);
}

}  // namespace
}  // namespace fluidity::transfer
