// Functional test: the order in which ParticlesToGrid adds the particles of a face, and what does not change it.
//
// The sum at a face is a rounded sum, so its bits say in which order the particles were added. Three tests pin that
// order from outside the stage. The first takes the scene of the visit reference, where the six orders a stage could
// plausibly use all give different doubles, and demands the contract's order to the bit. The second adds the same
// particles in another order in the arrays (the cells in a seeded shuffle, the particles of one cell in their old
// order) and demands every output field equal: the stage may depend on the grouped order, not on the ids' values or on
// where the arrays keep a particle. The third runs the stage twice on one scene.
//
// Which wrong stage each test rejects: a stage that sums cell by cell across the materials, material by material across
// the whole face, by id inside one material, with one partial for each block and material, or with one running sum for
// the whole face fails the first test; a stage that orders by id value, or by position in the arrays, fails the second;
// a stage that adds into the old output instead of writing it fails the third.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <utility>
#include <vector>

#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particles_try.h"
#include "fluidity/particles/testing/particles_support.h"
#include "fluidity/transfer/grid_from_particles.h"
#include "fluidity/transfer/particles_to_grid.h"
#include "fluidity/transfer/testing/face_visit_reference.h"
#include "fluidity/transfer/testing/transfer_scenes.h"
#include "fluidity/transfer/transfer_arrays.h"
#include "fluidity/transfer/transfer_error.h"
#include "fluidity/transfer/transfer_settings.h"

namespace fluidity::transfer {
namespace {

constexpr TransferSettings kNoMinimum = {.min_weight_sum_at_face = 0.0};

// The grid, the particles and the arrays of one test. `test_grid` is first, so it is destroyed last.
struct StageScene {
  std::unique_ptr<grid::TestGrid> test_grid;
  SceneParticles scene_particles;
  SceneArrays scene_arrays;
  std::vector<std::uint8_t> material_is_counted;
};

// Builds the scene on the uniform grid: the particles of `specs`, one material of each of `kinds`, all counted, no
// solid.
std::optional<StageScene>
BuildStageScene(std::span<const ParticleSpec> specs, std::span<const SceneMaterialKind> kinds) {
  auto uniform = BuildUniformGrid(RunOn::kCpu);
  if (!uniform.has_value()) {
    return std::nullopt;
  }
  auto moved_grid = std::make_unique<grid::TestGrid>(*std::move(uniform));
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
  if (!ApplySolidsAtFaces(scene_arrays->solids_at_start, moved_grid->grid, {}, 0.0).has_value()) {
    return std::nullopt;
  }
  return StageScene{
      .test_grid = std::move(moved_grid),
      .scene_particles = std::move(*scene_particles),
      .scene_arrays = std::move(*scene_arrays),
      .material_is_counted = std::vector<std::uint8_t>(kinds.size(), 1),
  };
}

// Runs the stage on the whole grid with the scene's own buffers.
std::expected<ParticlesToGridResult, TransferFailure> ApplyStageToScene(StageScene& scene) {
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

// The face arrays of the whole grid, as field words.
std::vector<std::uint64_t> ReadOutputWords(const StageScene& scene) {
  return ToFieldWords(
      scene.test_grid->grid,
      scene.test_grid->grid.all_blocks(),
      scene.scene_arrays.grid_from_particles
  );
}

// The momentum of the face place `face`, read from the output.
std::optional<double> ReadMomentumAt(const StageScene& scene, grid::FacePlaceIndex face) {
  std::vector<double> momentum(
      std::size_t{scene.scene_arrays.grid_from_particles.momentum.block_count()} * grid::kFacePlacesPerBlock
  );
  const std::expected<void, grid::GridFailure> read =
      grid::ReadValues(scene.scene_arrays.grid_from_particles.momentum, momentum);
  if (!read.has_value()) {
    return std::nullopt;
  }
  return momentum[face.value];
}

// ---- the contract's order, against the five others -----------------------------------------------------------------

constexpr std::array<SumOrder, 6> kAllSumOrders = {
    SumOrder::kMaterialThenGrouped,
    SumOrder::kCellMajorInBlock,
    SumOrder::kMaterialMajorAcrossFace,
    SumOrder::kMergedIdInsideOneMaterial,
    SumOrder::kOnePartialPerBlockAndMaterial,
    SumOrder::kOneRunningSumAcrossBlocks,
};

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ParticlesToGrid, TwoCountedMaterials_SumInMaterialThenGroupedOrder) {
  std::vector<ParticleSpec> specs;
  for (const ReferenceParticle& particle : kTwoCountedMaterialsParticles) {
    ParticleSpec spec;
    spec.position = particle.position;
    spec.velocity = {.x = particle.velocity_term, .y = 0.0, .z = 0.0};
    spec.mass = 1.0;
    spec.material_index = particle.material_index;
    specs.push_back(spec);
  }
  const std::array<SceneMaterialKind, 2> kinds = {
      SceneMaterialKind::kLiquidWithPlateSide,
      SceneMaterialKind::kLiquidWithPlateSide,
  };
  auto scene = BuildStageScene(specs, kinds);
  ASSERT_TRUE(scene.has_value());
  const auto result = ApplyStageToScene(*scene);
  ASSERT_TRUE(result.has_value());

  // The visit of the face: all twelve particles, and the six orders add them to six different doubles. The self-check
  // fails the test when a change of the scene made two orders agree, since then a wrong order could pass.
  const grid::GridTables tables = scene->test_grid->grid.tables(RunOn::kCpu);
  const FaceVisit visit =
      BuildFaceVisitReference(tables, kTwoCountedMaterialsParticles, kTwoCountedMaterialsFace, FaceSidesAtPlaces{});
  ASSERT_EQ(visit.id.size(), kTwoCountedMaterialsParticles.size());
  std::set<std::uint64_t> sum_bits;
  for (const SumOrder sum_order : kAllSumOrders) {
    sum_bits.insert(std::bit_cast<std::uint64_t>(ComputeSumInOrder(visit, sum_order)));
  }
  ASSERT_EQ(sum_bits.size(), kAllSumOrders.size()) << "two of the six orders add up to the same double at this face";

  const std::optional<double> momentum = ReadMomentumAt(*scene, kTwoCountedMaterialsFace);
  ASSERT_TRUE(momentum.has_value());
  const auto stage_bits = std::bit_cast<std::uint64_t>(*momentum);
  EXPECT_EQ(stage_bits, std::bit_cast<std::uint64_t>(ComputeSumInOrder(visit, SumOrder::kMaterialThenGrouped)));
  EXPECT_EQ(stage_bits, std::bit_cast<std::uint64_t>(ComputeOrderedSumReference(visit)));
  for (const SumOrder sum_order : kAllSumOrders) {
    if (sum_order == SumOrder::kMaterialThenGrouped) {
      continue;
    }
    EXPECT_NE(stage_bits, std::bit_cast<std::uint64_t>(ComputeSumInOrder(visit, sum_order)))
        << "the stage's sum equals the sum of order " << static_cast<int>(sum_order);
  }
}

// ---- order in the arrays and repetition
// ----------------------------------------------------------------------------------

// 150 particles of two materials in [0.3, 0.6)^3, in a cloud drawn from the seed: a particle's velocity has a random
// sign and a size from 1e-6 to 1e6 m/s on each axis, so the order of the additions shows in the bits of a sum. Material
// 0 takes the even draws and material 1 the odd ones.
std::vector<ParticleSpec> BuildWideRangeCloud() {
  std::vector<ParticleSpec> specs = BuildCloud(150, {.x = 0.3, .y = 0.3, .z = 0.3}, {.x = 0.6, .y = 0.6, .z = 0.6});
  particles::SplitMix64 generator{.state = particles::kTestSeed + 7};
  const auto draw = [&generator] {
    const double sign = particles::ComputeNextUnitDouble(generator) < 0.5 ? -1.0 : 1.0;
    return sign * std::pow(10.0, (12.0 * particles::ComputeNextUnitDouble(generator)) - 6.0);
  };
  std::size_t index = 0;
  for (ParticleSpec& spec : specs) {
    spec.velocity = {.x = draw(), .y = draw(), .z = draw()};
    spec.mass = 1.0 + (0.25 * static_cast<double>(index % 4));
    spec.material_index = index % 2;
    ++index;
  }
  return specs;
}

// The same particles, the cells in a seeded shuffle (a Fisher-Yates draw from SplitMix64), the particles of one cell in
// their old order. A cell is the 0.1 m cell of the uniform grid that holds the position.
std::vector<ParticleSpec> BuildShuffledSpecs(std::span<const ParticleSpec> specs) {
  std::map<std::array<int, 3>, std::vector<std::size_t>> specs_of_cell;
  for (std::size_t index = 0; index < specs.size(); ++index) {
    const Vec3 position = specs[index].position;
    const std::array<int, 3> cell = {
        static_cast<int>(std::floor(position.x / 0.1)),
        static_cast<int>(std::floor(position.y / 0.1)),
        static_cast<int>(std::floor(position.z / 0.1)),
    };
    specs_of_cell[cell].push_back(index);
  }
  std::vector<const std::vector<std::size_t>*> cells;
  cells.reserve(specs_of_cell.size());
  for (const auto& entry : specs_of_cell) {
    cells.push_back(&entry.second);
  }
  particles::SplitMix64 generator{.state = particles::kTestSeed + 11};
  for (std::size_t last = cells.size() - 1; last > 0; --last) {
    const auto chosen =
        static_cast<std::size_t>(particles::ComputeNextUnitDouble(generator) * static_cast<double>(last + 1));
    std::swap(cells[last], cells[std::min(chosen, last)]);
  }
  std::vector<ParticleSpec> shuffled;
  for (const std::vector<std::size_t>* cell : cells) {
    for (const std::size_t index : *cell) {
      shuffled.push_back(specs[index]);
    }
  }
  return shuffled;
}

// The ids of material 0 in the order the arrays hold them, for a scene of one try.
std::vector<std::uint64_t> ReadIdsOfMaterialZero(const StageScene& scene) {
  const auto fields =
      particles::BuildFieldsToRead(scene.scene_particles.particles_try, 0, scene.test_grid->grid.all_blocks());
  std::vector<std::uint64_t> ids;
  if (!fields.has_value()) {
    ADD_FAILURE() << "the arrays of material 0 cannot be read";
    return ids;
  }
  for (std::size_t index = 0; index < fields->particle_count; ++index) {
    ids.push_back(fields->id[index]);
  }
  return ids;
}

TEST(ParticlesToGrid, StorageOrderChanged_SameFields) {
  const std::vector<ParticleSpec> specs = BuildWideRangeCloud();
  const std::vector<ParticleSpec> shuffled = BuildShuffledSpecs(specs);
  ASSERT_EQ(shuffled.size(), specs.size());
  const std::array<SceneMaterialKind, 2> kinds = {
      SceneMaterialKind::kLiquidWithPlateSide,
      SceneMaterialKind::kLiquidWithPlateSide,
  };
  auto original_scene = BuildStageScene(specs, kinds);
  auto shuffled_scene = BuildStageScene(shuffled, kinds);
  ASSERT_TRUE(original_scene.has_value());
  ASSERT_TRUE(shuffled_scene.has_value());

  // The shuffle changed the ids across cells: the same grouped positions hold other ids in the two scenes.
  EXPECT_NE(ReadIdsOfMaterialZero(*original_scene), ReadIdsOfMaterialZero(*shuffled_scene));

  const auto original_result = ApplyStageToScene(*original_scene);
  const auto shuffled_result = ApplyStageToScene(*shuffled_scene);
  ASSERT_TRUE(original_result.has_value());
  ASSERT_TRUE(shuffled_result.has_value());
  EXPECT_EQ(ToFieldWords(*original_result), ToFieldWords(*shuffled_result));
  const std::vector<std::uint64_t> original_words = ReadOutputWords(*original_scene);
  EXPECT_GT(original_words.size(), 1000U);
  EXPECT_EQ(original_words, ReadOutputWords(*shuffled_scene));
}

TEST(ParticlesToGrid, RunTwice_SameFields) {
  const std::vector<ParticleSpec> specs = BuildWideRangeCloud();
  const std::array<SceneMaterialKind, 2> kinds = {
      SceneMaterialKind::kLiquidWithPlateSide,
      SceneMaterialKind::kLiquidWithPlateSide,
  };
  auto scene = BuildStageScene(specs, kinds);
  ASSERT_TRUE(scene.has_value());
  const auto first_result = ApplyStageToScene(*scene);
  ASSERT_TRUE(first_result.has_value());
  const std::vector<std::uint64_t> first_words = ReadOutputWords(*scene);
  const auto second_result = ApplyStageToScene(*scene);
  ASSERT_TRUE(second_result.has_value());
  EXPECT_EQ(ToFieldWords(*first_result), ToFieldWords(*second_result));
  EXPECT_EQ(first_words, ReadOutputWords(*scene));
}

}  // namespace
}  // namespace fluidity::transfer
