// Functional test: ParticlesToGrid on grid pieces, one range of cell blocks at a time, against the run on the whole
// grid (design 04, section 6 "Ranges and border").
//
// A batch loads a range, its border at the width of the transfer stage (BuildRangeWithBorder), the grid piece of both
// and the particles of every loaded block (WriteParticleGroups). The stage runs on the piece with the piece's range.
// Every face of the range must hold the same field words as the face of the whole-grid run, found through the piece
// map. The border particles are only read: they are never written back, and the batch that owns them computes the same
// values.
//
// Failures: step 2 computes the sums of every loaded particle, the border's included, so a batch can fail on a border
// particle. The failure tests show that the batch reports what the whole-grid run reports when the one bad particle is
// in the batch's range or border, and succeeds when no loaded block holds it.
//
// Sides: the plate of the scene stands at y = 0.4 m on the size-step grid. A particle that carries a plate side must
// stand where the faces around it carry that side. FindSideOfParticle gives each cloud particle the side the stage
// would give it at its position: the side it prefers when it has weight on every axis, else the other plate side, else
// no plate.

#include <gtest/gtest.h>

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
#include "fluidity/grid/cell_block_range.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_piece.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particle_groups.h"
#include "fluidity/particles/particles_try.h"
#include "fluidity/particles/testing/particles_support.h"
#include "fluidity/transfer/on_processor_views.h"
#include "fluidity/transfer/particles_to_grid.h"
#include "fluidity/transfer/same_side_weights.h"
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
};

// The solids of every scene of this file.
std::array<contact::Solid, 1> BuildSolids() {
  return {PlateAtY(0.4)};
}

std::optional<WholeScene> BuildWholeScene(std::span<const ParticleSpec> specs) {
  auto size_step = BuildSizeStepGrid(RunOn::kCpu);
  if (!size_step.has_value()) {
    return std::nullopt;
  }
  auto moved_grid = std::make_unique<grid::TestGrid>(*std::move(size_step));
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
  const std::array<contact::Solid, 1> solids = BuildSolids();
  if (!ApplySolidsAtFaces(scene_arrays->solids_at_start, moved_grid->grid, solids, 0.0).has_value()) {
    return std::nullopt;
  }
  return WholeScene{
      .test_grid = std::move(moved_grid),
      .scene_particles = std::move(*scene_particles),
      .scene_arrays = std::move(*scene_arrays),
      .material_is_counted = {1},
  };
}

// The plate sides at `position` that the stage can use, as the functional test of the values chooses them.
bool ComputeHasFacesOnSide(const WholeScene& probe, Vec3 position, contact::PlateSide plate_side) {
  const grid::GridTables tables = probe.test_grid->grid.tables(RunOn::kCpu);
  const SolidsAtFacesOnProcessor solids = ToSolidsAtFacesOnProcessor(probe.scene_arrays.solids_at_start);
  TransferError error = TransferError::kInternalFault;
  Axis failing_axis = Axis::kX;
  ComputeParticleSums(tables, position, plate_side, solids, &error, &failing_axis);
  return error == TransferError::kNone;
}

std::optional<contact::PlateSide>
FindSideOfParticle(const WholeScene& probe, Vec3 position, contact::PlateSide preferred) {
  const contact::PlateSide other = preferred == kAgainstPlate ? kAlongPlate : kAgainstPlate;
  for (const contact::PlateSide candidate : {preferred, other, kNoSide}) {
    if (ComputeHasFacesOnSide(probe, position, candidate)) {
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

// Loads the batch of `range` from `whole`: the range with its border, the piece, a loaded try filled by
// WriteParticleGroups, the arrays bound to the piece and the solids at its faces. Fails the running test and gives
// nothing when a step fails.
std::optional<Batch> BuildBatch(const WholeScene& whole, grid::CellBlockRange range) {
  const grid::StaggeredGrid& whole_grid = whole.test_grid->grid;
  const auto range_with_border = grid::BuildRangeWithBorder(whole_grid, range);
  if (!range_with_border.has_value()) {
    ADD_FAILURE() << "BuildRangeWithBorder failed for the range starting at " << range.first_block;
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
  auto piece = grid::BuildGridPiece(whole_grid, range_with_border->range, range_with_border->border_blocks, buffers);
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
  const std::array<contact::Solid, 1> solids = BuildSolids();
  if (!ApplySolidsAtFaces(scene_arrays->solids_at_start, moved_piece->grid(), solids, 0.0).has_value()) {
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

// ---- tests ---------------------------------------------------------------------------------------------------------

// Each range of the cut equals the whole-grid run, block by block through the piece map.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
void CheckBatchesEqualWholeRun(std::uint32_t max_blocks_per_range) {
  const auto specs = BuildCloudSpecs();
  ASSERT_TRUE(specs.has_value());
  auto whole = BuildWholeScene(*specs);
  ASSERT_TRUE(whole.has_value());
  const auto whole_result = ApplyStageToWholeScene(*whole);
  ASSERT_TRUE(whole_result.has_value());
  const auto ranges = grid::BuildRanges(whole->test_grid->grid, max_blocks_per_range);
  ASSERT_TRUE(ranges.has_value());
  ASSERT_GT(ranges->size(), 1U);

  std::uint64_t count_from_particles = 0;
  std::uint64_t count_too_few = 0;
  std::uint64_t blocks_compared = 0;
  for (const grid::CellBlockRange& range : *ranges) {
    auto batch = BuildBatch(*whole, range);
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
          whole->test_grid->grid,
          {.first_block = block_in_whole, .block_count = 1},
          whole->scene_arrays.grid_from_particles
      );
      EXPECT_FALSE(whole_words.empty());
      EXPECT_EQ(piece_words, whole_words) << "range starting at " << range.first_block << ", block " << block_in_whole;
      ++blocks_compared;
    }
  }
  EXPECT_EQ(blocks_compared, whole->test_grid->grid.counts().cell_blocks);
  EXPECT_EQ(count_from_particles, whole_result->face_count_from_particles);
  EXPECT_EQ(count_too_few, whole_result->face_count_too_few_particles);
  EXPECT_GT(count_from_particles, 100U);
}

// Two ranges of the 10 blocks.
TEST(ParticlesToGrid, SplitIntoTwoRanges_SameFields) {
  CheckBatchesEqualWholeRun(5);
}

// Four ranges: 3, 3, 3 and 1 blocks, the last a range of one block.
TEST(ParticlesToGrid, SplitIntoFourRanges_SameFields) {
  CheckBatchesEqualWholeRun(3);
}

// One particle is bad: with a velocity written after the grouping, or by the specs. The whole-grid run fails with its
// id. Every batch whose loaded blocks hold it reports the same failure, field for field, whether it is in the batch's
// range or only in its border; every other batch succeeds. Returns how many batches held the particle in the range,
// only in the border, and not at all.
struct BatchCoverage {
  int in_range = 0;
  int only_in_border = 0;
  int not_loaded = 0;
};

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
BatchCoverage CheckBadParticleIsReportedAsWholeRunReports(
    std::span<const ParticleSpec> specs,
    std::uint64_t bad_particle_id,
    TransferError expected_error,
    bool is_velocity_written_after_grouping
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
  const auto ranges = grid::BuildRanges(whole->test_grid->grid, 3);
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
    if (ComputeIsInRange(*batch, bad_particle_id)) {
      ++coverage.in_range;
    } else {
      ++coverage.only_in_border;
    }
    EXPECT_FALSE(batch_result.has_value()) << "range starting at " << range.first_block;
    if (!batch_result.has_value()) {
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
      CheckBadParticleIsReportedAsWholeRunReports(*specs, kBadParticleId, TransferError::kBadInput, true);
  EXPECT_EQ(coverage.in_range, 1);
  EXPECT_GE(coverage.only_in_border, 1);
  EXPECT_GE(coverage.not_loaded, 1);
}

TEST(ParticlesToGrid, NoSameSideFaceInBatches_BatchReportsWhatWholeRunReports) {
  auto specs = BuildCloudSpecs();
  ASSERT_TRUE(specs.has_value());
  (*specs)[kBadParticleId - 1].plate_side = kSideOfNoFace;
  const BatchCoverage coverage =
      CheckBadParticleIsReportedAsWholeRunReports(*specs, kBadParticleId, TransferError::kNoFaceOnSameSide, false);
  EXPECT_EQ(coverage.in_range, 1);
  EXPECT_GE(coverage.only_in_border, 1);
  EXPECT_GE(coverage.not_loaded, 1);
}

}  // namespace
}  // namespace fluidity::transfer
