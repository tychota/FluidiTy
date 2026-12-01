#include "fluidity/transfer/cells_from_particles.h"

#include <gtest/gtest.h>

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <memory>
#include <span>
#include <utility>
#include <vector>

#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/find_cell_at.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particles_try.h"
#include "fluidity/transfer/cells_from_particles_steps.h"
#include "fluidity/transfer/material_set.h"
#include "fluidity/transfer/testing/transfer_scenes.h"
#include "fluidity/transfer/transfer_error.h"

namespace fluidity::transfer {
namespace {

constexpr double kEpsilon = std::numeric_limits<double>::epsilon();
constexpr double kInfinity = std::numeric_limits<double>::infinity();

static_assert(ComputeMixtureDensity(0.0, 0.0) == 0.0, "a cell with no volume has no density");
static_assert(ComputeMixtureDensity(4.0, 0.5) == 8.0, "mass over current volume");
static_assert(ComputeSensedVolumeRatio(0.0, 0.0) == 0.0, "a cell with no rest volume has no ratio");

// The three sums and the ingredient volumes of the whole grid, read to the CPU.
struct CellData {
  std::vector<double> mass;
  std::vector<double> rest_volume;
  std::vector<double> current_volume;
  std::vector<double> ingredient_volume;
};

// Reads the arrays of `scene`'s cells. The scene is on the CPU.
CellData ReadCells(const CellsFromParticlesScene& scene) {
  const CellsFromParticles& cells = scene.scene.scene_arrays.cells_from_particles;
  const std::size_t place_count = std::size_t{cells.mass.block_count()} * grid::kCellPlacesPerBlock;
  CellData data;
  data.mass.resize(place_count);
  data.rest_volume.resize(place_count);
  data.current_volume.resize(place_count);
  EXPECT_TRUE(grid::ReadValues(cells.mass, data.mass).has_value());
  EXPECT_TRUE(grid::ReadValues(cells.rest_volume, data.rest_volume).has_value());
  EXPECT_TRUE(grid::ReadValues(cells.current_volume, data.current_volume).has_value());
  const std::size_t volume_count = place_count * scene.ingredient_count;
  data.ingredient_volume.assign(cells.ingredient_volume.data(), cells.ingredient_volume.data() + volume_count);
  return data;
}

// The cell place that holds `position` in the grid of `scene`.
std::size_t FindCellPlace(const CellsFromParticlesScene& scene, Vec3 position) {
  const grid::CellPlaceIndex cell = grid::FindCellAt(scene.scene.test_grid->grid.tables(RunOn::kCpu), position);
  EXPECT_NE(cell.value, grid::kNoIndex);
  return cell.value;
}

// Builds the scene of `scene_case` on the CPU, and fails the test when it cannot be built.
std::unique_ptr<CellsFromParticlesScene> BuildScene(const ParticlesToGridCase& scene_case) {
  auto scene = BuildCellsFromParticlesScene(RunOn::kCpu, scene_case);
  EXPECT_TRUE(scene.has_value()) << scene_case.name;
  if (!scene.has_value()) {
    return nullptr;
  }
  return std::make_unique<CellsFromParticlesScene>(std::move(*scene));
}

// Runs the stage on `scene` with the numbers of the call given.
std::expected<void, TransferFailure> ApplyStage(
    CellsFromParticlesScene& scene,
    grid::CellBlockRange blocks,
    std::uint64_t step_try,
    std::span<const std::uint32_t> first_ingredient_of_material
) {
  const CellsFromParticlesInputs inputs = {
      .grid = scene.scene.test_grid->grid,
      .blocks = blocks,
      .particles_try = scene.scene.scene_particles.particles_try,
      .material_is_counted = scene.scene.material_is_counted,
      .first_ingredient_of_material = first_ingredient_of_material,
      .step_try = step_try,
  };
  return ComputeCellsFromParticles(
      inputs,
      scene.scene.scene_arrays.cells_from_particles,
      scene.scene.scene_arrays.transfer_buffers
  );
}

// Runs the stage on the whole grid of `scene`.
std::expected<void, TransferFailure> ApplyStageToWholeGrid(CellsFromParticlesScene& scene) {
  return ApplyCellsFromParticlesToScene(scene, scene.scene.test_grid->grid.all_blocks());
}

TEST(ComputeMixtureDensity, EmptyCell_IsZero) {
  EXPECT_EQ(ComputeMixtureDensity(0.0, 0.0), 0.0);
  EXPECT_EQ(ComputeMixtureDensity(3.0, 0.0), 0.0);
  EXPECT_EQ(ComputeMixtureDensity(4.0, 0.5), 8.0);
}

TEST(ComputeSensedVolumeRatio, HalfCompressed_IsHalf) {
  EXPECT_EQ(ComputeSensedVolumeRatio(0.5e-3, 1e-3), 0.5);
  EXPECT_EQ(ComputeSensedVolumeRatio(1e-3, 0.0), 0.0);
  EXPECT_EQ(ComputeSensedVolumeRatio(0.0, 0.0), 0.0);
}

// Two particles of a mixture in one cell, by hand: A has mass 2 kg, rest volume 1e-3 m3, volume ratio 0.5 and fractions
// 0.25, 0.75, 0; B has mass 3 kg, rest volume 2e-3 m3, volume ratio 0.75 and fractions 0.5, 0, 0.5. Their current
// volumes are 5e-4 and 1.5e-3 m3, so the cell holds mass 5 kg, rest volume 3e-3 m3, current volume 2e-3 m3 and
// ingredient volumes 8.75e-4, 3.75e-4 and 7.5e-4 m3, which add up to the current volume. The two particles together
// use all three ingredients of the mixture (A the first two, B the first and the third), so the cell has three
// entries.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ComputeCellsFromParticles, TwoIngredients_RowSumsToCurrentVolume) {
  ParticlesToGridCase scene_case;
  scene_case.name = "TwoParticlesOfAMixture";
  scene_case.kinds = {SceneMaterialKind::kMixtureOfThree};
  scene_case.specs = {
      {
          .position = {.x = 0.55, .y = 0.55, .z = 0.55},
          .mass = 2.0,
          .rest_volume = 1e-3,
          .volume_ratio = 0.5,
          .ingredient_fractions = {0.25, 0.75, 0.0},
      },
      {
          .position = {.x = 0.57, .y = 0.56, .z = 0.58},
          .mass = 3.0,
          .rest_volume = 2e-3,
          .volume_ratio = 0.75,
          .ingredient_fractions = {0.5, 0.0, 0.5},
      },
  };
  const auto scene = BuildScene(scene_case);
  ASSERT_NE(scene, nullptr);
  ASSERT_TRUE(ApplyStageToWholeGrid(*scene).has_value());
  const CellData data = ReadCells(*scene);
  const std::size_t place = FindCellPlace(*scene, scene_case.specs[0].position);
  ASSERT_EQ(place, FindCellPlace(*scene, scene_case.specs[1].position));
  EXPECT_NEAR(data.mass[place], 5.0, 4 * kEpsilon * 5.0);
  EXPECT_NEAR(data.rest_volume[place], 3e-3, 4 * kEpsilon * 3e-3);
  EXPECT_NEAR(data.current_volume[place], 2e-3, 4 * kEpsilon * 2e-3);
  ASSERT_EQ(scene->ingredient_count, 3U);
  const double* const ingredients = &data.ingredient_volume[place * 3];
  EXPECT_NEAR(ingredients[0], 8.75e-4, 4 * kEpsilon * 8.75e-4);
  EXPECT_NEAR(ingredients[1], 3.75e-4, 4 * kEpsilon * 3.75e-4);
  EXPECT_NEAR(ingredients[2], 7.5e-4, 4 * kEpsilon * 7.5e-4);
  EXPECT_NEAR(ingredients[0] + ingredients[1] + ingredients[2], data.current_volume[place], 4 * kEpsilon * 2e-3);
  EXPECT_NEAR(ComputeSensedVolumeRatio(data.current_volume[place], data.rest_volume[place]), 2.0 / 3.0, 4 * kEpsilon);
  // Every other cell holds nothing.
  for (std::size_t other = 0; other < data.mass.size(); ++other) {
    if (other != place) {
      EXPECT_EQ(data.mass[other], 0.0) << other;
      EXPECT_EQ(data.current_volume[other], 0.0) << other;
    }
  }
}

// A material of one ingredient, whose fractions are null, adds its whole current volume to its one ingredient, exactly:
// the same particles as a mixture with fractions {1, 0, 0} give the same bits in the first column and zeros in the
// other two, and in a scene of a mixture and a plain liquid the plain liquid's column is its cell's current volume and
// the mixture's columns hold zero.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ComputeCellsFromParticles, OneIngredientMaterial_SameAsFractionOne) {
  const std::vector<ParticleSpec> specs = {
      {.position = {.x = 0.55, .y = 0.55, .z = 0.55}, .mass = 2.0, .rest_volume = 1e-3, .volume_ratio = 0.7},
      {.position = {.x = 0.57, .y = 0.56, .z = 0.58}, .mass = 3.0, .rest_volume = 2e-3, .volume_ratio = 0.9},
      {.position = {.x = 0.15, .y = 0.15, .z = 0.15}, .mass = 1.0, .rest_volume = 3e-3, .volume_ratio = 1.1},
  };
  ParticlesToGridCase plain_case;
  plain_case.name = "PlainLiquid";
  plain_case.kinds = {SceneMaterialKind::kPlainLiquid};
  plain_case.specs = specs;
  ParticlesToGridCase fraction_one_case = plain_case;
  fraction_one_case.name = "MixtureWithFractionOne";
  fraction_one_case.kinds = {SceneMaterialKind::kMixtureOfThree};
  const auto plain = BuildScene(plain_case);
  const auto fraction_one = BuildScene(fraction_one_case);
  ASSERT_NE(plain, nullptr);
  ASSERT_NE(fraction_one, nullptr);
  ASSERT_TRUE(ApplyStageToWholeGrid(*plain).has_value());
  ASSERT_TRUE(ApplyStageToWholeGrid(*fraction_one).has_value());
  const CellData plain_data = ReadCells(*plain);
  const CellData mixture_data = ReadCells(*fraction_one);
  ASSERT_EQ(plain->ingredient_count, 1U);
  for (std::size_t place = 0; place < plain_data.mass.size(); ++place) {
    EXPECT_EQ(
        std::bit_cast<std::uint64_t>(plain_data.ingredient_volume[place]),
        std::bit_cast<std::uint64_t>(plain_data.current_volume[place])
    ) << place;
    EXPECT_EQ(
        std::bit_cast<std::uint64_t>(mixture_data.ingredient_volume[3 * place]),
        std::bit_cast<std::uint64_t>(plain_data.current_volume[place])
    ) << place;
    EXPECT_EQ(mixture_data.ingredient_volume[(3 * place) + 1], 0.0) << place;
    EXPECT_EQ(mixture_data.ingredient_volume[(3 * place) + 2], 0.0) << place;
    EXPECT_EQ(
        std::bit_cast<std::uint64_t>(mixture_data.current_volume[place]),
        std::bit_cast<std::uint64_t>(plain_data.current_volume[place])
    ) << place;
  }

  // The plain liquid as the second material of a scene with a mixture: its column is the fourth, the other three hold
  // 0.
  ParticlesToGridCase two_case = plain_case;
  two_case.name = "MixtureThenPlainLiquid";
  two_case.kinds = {SceneMaterialKind::kMixtureOfThree, SceneMaterialKind::kPlainLiquid};
  two_case.material_is_counted = {0, 1};
  for (ParticleSpec& spec : two_case.specs) {
    spec.material_index = 1;
  }
  const auto two = BuildScene(two_case);
  ASSERT_NE(two, nullptr);
  ASSERT_EQ(two->ingredient_count, 4U);
  ASSERT_EQ(two->first_ingredient_of_material[1], 3U);
  ASSERT_TRUE(ApplyStageToWholeGrid(*two).has_value());
  const CellData two_data = ReadCells(*two);
  for (std::size_t place = 0; place < two_data.mass.size(); ++place) {
    EXPECT_EQ(
        std::bit_cast<std::uint64_t>(two_data.ingredient_volume[(4 * place) + 3]),
        std::bit_cast<std::uint64_t>(plain_data.current_volume[place])
    ) << place;
    EXPECT_EQ(two_data.ingredient_volume[4 * place], 0.0) << place;
    EXPECT_EQ(two_data.ingredient_volume[(4 * place) + 1], 0.0) << place;
    EXPECT_EQ(two_data.ingredient_volume[(4 * place) + 2], 0.0) << place;
  }
}

// The ingredient volume is the current volume of the ingredient, fraction * volume_ratio * rest_volume, not a share of
// the rest volume: particles of volume ratio 0.5 give half of what the rest volume would.
TEST(ComputeCellsFromParticles, CompressedParticle_ChargesCurrentVolumeNotRestVolume) {
  ParticlesToGridCase scene_case;
  scene_case.name = "CompressedParticle";
  scene_case.kinds = {SceneMaterialKind::kMixtureOfThree};
  scene_case.specs = {
      {
          .position = {.x = 0.55, .y = 0.55, .z = 0.55},
          .mass = 2.0,
          .rest_volume = 1e-3,
          .volume_ratio = 0.5,
          .ingredient_fractions = {0.5, 0.5, 0.0},
      },
  };
  const auto scene = BuildScene(scene_case);
  ASSERT_NE(scene, nullptr);
  ASSERT_TRUE(ApplyStageToWholeGrid(*scene).has_value());
  const CellData data = ReadCells(*scene);
  const std::size_t place = FindCellPlace(*scene, scene_case.specs[0].position);
  EXPECT_EQ(data.rest_volume[place], 1e-3);
  EXPECT_EQ(data.current_volume[place], 0.5e-3);
  EXPECT_EQ(data.ingredient_volume[3 * place], 0.25e-3);
  EXPECT_EQ(data.ingredient_volume[(3 * place) + 1], 0.25e-3);
  EXPECT_EQ(ComputeSensedVolumeRatio(data.current_volume[place], data.rest_volume[place]), 0.5);
}

// Every success case of the stage equals the reference to the bit: each spec added to the cell its position gives, the
// counted materials in ascending order and the specs of a material in the order listed, with nothing of the grouping,
// the steps or the stage in the reference.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ComputeCellsFromParticles, EverySuccessScene_EqualsTheReferenceToTheBit) {
  const std::vector<ParticlesToGridCase> cases = BuildCellsFromParticlesCases();
  ASSERT_GE(cases.size(), 7U);
  std::size_t checked_scene_count = 0;
  for (const ParticlesToGridCase& scene_case : cases) {
    const auto scene = BuildScene(scene_case);
    ASSERT_NE(scene, nullptr) << scene_case.name;
    // Every output place holds 1e300 before the call, so a cell the stage leaves unwritten or adds to differs.
    WriteLargeValuesToCells(*scene);
    const auto result = ApplyStageToWholeGrid(*scene);
    if (!result.has_value()) {
      continue;
    }
    ++checked_scene_count;
    const std::vector<CellAmounts> reference = BuildCellsReference(scene_case, *scene);
    const CellData data = ReadCells(*scene);
    ASSERT_EQ(reference.size(), data.mass.size()) << scene_case.name;
    std::size_t nonzero_place_count = 0;
    for (std::size_t place = 0; place < reference.size(); ++place) {
      EXPECT_EQ(std::bit_cast<std::uint64_t>(data.mass[place]), std::bit_cast<std::uint64_t>(reference[place].mass))
          << scene_case.name << " mass " << place;
      EXPECT_EQ(
          std::bit_cast<std::uint64_t>(data.rest_volume[place]),
          std::bit_cast<std::uint64_t>(reference[place].rest_volume)
      ) << scene_case.name
        << " rest " << place;
      EXPECT_EQ(
          std::bit_cast<std::uint64_t>(data.current_volume[place]),
          std::bit_cast<std::uint64_t>(reference[place].current_volume)
      ) << scene_case.name
        << " current " << place;
      for (std::uint32_t ingredient = 0; ingredient < scene->ingredient_count; ++ingredient) {
        EXPECT_EQ(
            std::bit_cast<std::uint64_t>(data.ingredient_volume[(place * scene->ingredient_count) + ingredient]),
            std::bit_cast<std::uint64_t>(reference[place].ingredient_volume[ingredient])
        ) << scene_case.name
          << " ingredient " << place << " " << ingredient;
      }
      nonzero_place_count += data.mass[place] != 0.0 ? 1 : 0;
    }
    EXPECT_GT(nonzero_place_count, 0U) << scene_case.name;
  }
  EXPECT_EQ(checked_scene_count, cases.size() - 1);
}

TEST(ComputeCellsFromParticles, Success_SetsKeyVersionAndTry) {
  const std::vector<ParticlesToGridCase> cases = BuildCellsFromParticlesCases();
  const auto scene = BuildScene(cases[2]);
  ASSERT_NE(scene, nullptr);
  const CellsFromParticles& cells = scene->scene.scene_arrays.cells_from_particles;
  ASSERT_EQ(cells.step_try, 0U);
  ASSERT_TRUE(ApplyStageToWholeGrid(*scene).has_value());
  EXPECT_EQ(cells.step_try, 1U);
  EXPECT_EQ(cells.grid_version.value, scene->scene.test_grid->grid.version().value);
  EXPECT_EQ(cells.material_set, (MaterialSetKey{.lowest_material_index = 1, .counted_material_count = 1}));
}

// A call that fails leaves the output invalid.
TEST(ComputeCellsFromParticles, FailedCall_SetsStepTryToZero) {
  const std::vector<ParticlesToGridCase> cases = BuildCellsFromParticlesCases();
  const auto scene = BuildScene(cases.back());
  ASSERT_NE(scene, nullptr);
  const CellsFromParticles& cells = scene->scene.scene_arrays.cells_from_particles;
  const auto result = ApplyStageToWholeGrid(*scene);
  ASSERT_FALSE(result.has_value());
  EXPECT_EQ(result.error().error, TransferError::kBadInput);
  EXPECT_EQ(result.error().particle_id, 5U);
  EXPECT_TRUE(std::isinf(result.error().magnitude));
  EXPECT_EQ(cells.step_try, 0U);
}

// The stage reads only the particles stored in the blocks of the range and reports a failure only for one of them: a
// particle in another block, which a loaded border would hold, is never read.
TEST(ComputeCellsFromParticles, BadParticleOutsideTheRange_IsNotReported) {
  ParticlesToGridCase scene_case;
  scene_case.name = "TwoParticlesInTwoBlocks";
  scene_case.kinds = {SceneMaterialKind::kPlainLiquid};
  scene_case.specs = {
      {.position = {.x = 0.15, .y = 0.15, .z = 0.15}, .mass = 1.0},
      {.position = {.x = 0.65, .y = 0.65, .z = 0.65}, .mass = 1.0},
  };
  const Vec3 infinite = {.x = kInfinity, .y = 0.0, .z = 0.0};
  scene_case.velocity_after_grouping = {{1, infinite}};
  const auto scene = BuildScene(scene_case);
  ASSERT_NE(scene, nullptr);
  const grid::GridTables tables = scene->scene.test_grid->grid.tables(RunOn::kCpu);
  const std::uint32_t bad_block = grid::ToCellBlockIndex(grid::FindCellAt(tables, scene_case.specs[0].position)).value;
  const std::uint32_t good_block = grid::ToCellBlockIndex(grid::FindCellAt(tables, scene_case.specs[1].position)).value;
  ASSERT_NE(bad_block, good_block);
  const auto good_only = ApplyCellsFromParticlesToScene(*scene, {.first_block = good_block, .block_count = 1});
  EXPECT_TRUE(good_only.has_value());
  const auto bad_only = ApplyCellsFromParticlesToScene(*scene, {.first_block = bad_block, .block_count = 1});
  ASSERT_FALSE(bad_only.has_value());
  EXPECT_EQ(bad_only.error().error, TransferError::kBadInput);
  EXPECT_EQ(bad_only.error().particle_id, 1U);
  const auto whole = ApplyStageToWholeGrid(*scene);
  ASSERT_FALSE(whole.has_value());
  EXPECT_EQ(whole.error().particle_id, 1U);
}

// A position set after the grouping is never accepted: +infinity moved the particle out of its group, and a NaN is
// stopped by the explicit check of the values.
TEST(ComputeCellsFromParticles, NonFinitePositionAfterGrouping_IsNeverAccepted) {
  ParticlesToGridCase scene_case;
  scene_case.name = "TwoParticles";
  scene_case.kinds = {SceneMaterialKind::kPlainLiquid};
  scene_case.specs = {
      {.position = {.x = 0.55, .y = 0.55, .z = 0.55}, .mass = 1.0},
      {.position = {.x = 0.57, .y = 0.55, .z = 0.55}, .mass = 1.0},
  };
  const auto scene = BuildScene(scene_case);
  ASSERT_NE(scene, nullptr);
  const grid::StaggeredGrid& staggered_grid = scene->scene.test_grid->grid;
  ASSERT_TRUE(
      ApplyPositionToParticle(scene->scene.scene_particles, staggered_grid, 2, {.x = kInfinity, .y = 0.55, .z = 0.55})
          .has_value()
  );
  const auto infinite = ApplyStageToWholeGrid(*scene);
  ASSERT_FALSE(infinite.has_value());
  EXPECT_EQ(infinite.error().error, TransferError::kParticlesNotGrouped);
  EXPECT_EQ(infinite.error().particle_id, 2U);
  ASSERT_TRUE(ApplyPositionToParticle(
                  scene->scene.scene_particles,
                  staggered_grid,
                  2,
                  {.x = std::numeric_limits<double>::quiet_NaN(), .y = 0.55, .z = 0.55}
  )
                  .has_value());
  const auto not_a_number = ApplyStageToWholeGrid(*scene);
  ASSERT_FALSE(not_a_number.has_value());
  EXPECT_EQ(not_a_number.error().error, TransferError::kBadInput);
  EXPECT_EQ(not_a_number.error().particle_id, 2U);
}

TEST(ComputeCellsFromParticles, UnusableCallNumbers_AreBadInput) {
  const std::vector<ParticlesToGridCase> cases = BuildCellsFromParticlesCases();
  const auto scene = BuildScene(cases[0]);
  ASSERT_NE(scene, nullptr);
  const grid::CellBlockRange all_blocks = scene->scene.test_grid->grid.all_blocks();
  const std::vector<std::uint32_t> first_ingredients = scene->first_ingredient_of_material;
  EXPECT_TRUE(ApplyStage(*scene, all_blocks, 1, first_ingredients).has_value());

  const auto no_try = ApplyStage(*scene, all_blocks, 0, first_ingredients);
  ASSERT_FALSE(no_try.has_value());
  EXPECT_EQ(no_try.error().error, TransferError::kBadInput);

  const auto past_the_grid =
      ApplyStage(*scene, {.first_block = all_blocks.block_count - 1, .block_count = 2}, 1, first_ingredients);
  ASSERT_FALSE(past_the_grid.has_value());
  EXPECT_EQ(past_the_grid.error().error, TransferError::kBadInput);

  const std::vector<std::uint32_t> two_entries = {0, 3};
  const auto wrong_length = ApplyStage(*scene, all_blocks, 1, two_entries);
  ASSERT_FALSE(wrong_length.has_value());
  EXPECT_EQ(wrong_length.error().error, TransferError::kBadInput);
  EXPECT_EQ(wrong_length.error().magnitude, 2.0);

  // The mixture's three ingredients start at 1 and so end at 4, past the scene's three.
  const std::vector<std::uint32_t> too_late = {1};
  const auto does_not_fit = ApplyStage(*scene, all_blocks, 1, too_late);
  ASSERT_FALSE(does_not_fit.has_value());
  EXPECT_EQ(does_not_fit.error().error, TransferError::kBadInput);
  EXPECT_EQ(does_not_fit.error().magnitude, 0.0);
  EXPECT_EQ(scene->scene.scene_arrays.cells_from_particles.step_try, 0U);
}

TEST(ComputeCellsFromParticles, BadMask_IsBadInput) {
  const std::vector<ParticlesToGridCase> cases = BuildCellsFromParticlesCases();
  const auto scene = BuildScene(cases[1]);
  ASSERT_NE(scene, nullptr);
  scene->scene.material_is_counted = {0, 0, 0};
  const auto none_counted = ApplyStageToWholeGrid(*scene);
  ASSERT_FALSE(none_counted.has_value());
  EXPECT_EQ(none_counted.error().error, TransferError::kBadInput);
  scene->scene.material_is_counted = {1, 2, 0};
  const auto not_zero_or_one = ApplyStageToWholeGrid(*scene);
  ASSERT_FALSE(not_zero_or_one.has_value());
  EXPECT_EQ(not_zero_or_one.error().error, TransferError::kBadInput);
  EXPECT_EQ(not_zero_or_one.error().magnitude, 1.0);
  scene->scene.material_is_counted = {1, 1};
  const auto too_short = ApplyStageToWholeGrid(*scene);
  ASSERT_FALSE(too_short.has_value());
  EXPECT_EQ(too_short.error().error, TransferError::kBadInput);
  EXPECT_EQ(too_short.error().magnitude, 2.0);
}

TEST(ComputeCellsFromParticles, OtherGridVersion_IsWrongGridVersion) {
  const std::vector<ParticlesToGridCase> cases = BuildCellsFromParticlesCases();
  const auto scene = BuildScene(cases[0]);
  ASSERT_NE(scene, nullptr);
  ASSERT_TRUE(ApplyStageToWholeGrid(*scene).has_value());
  CellsFromParticles& cells = scene->scene.scene_arrays.cells_from_particles;
  // An output array bound to no grid (a moved-from array holds version 0).
  grid::CellValues<double> taken = std::move(cells.rest_volume);
  const auto result = ApplyStageToWholeGrid(*scene);
  ASSERT_FALSE(result.has_value());
  EXPECT_EQ(result.error().error, TransferError::kWrongGridVersion);
  cells.rest_volume = std::move(taken);
  EXPECT_TRUE(ApplyStageToWholeGrid(*scene).has_value());
}

// The private form: a cell whose particle stands where no cell holds it, or in another cell than the one the grouping
// gives it, is a fault in FluidiTy, reported with that particle's id. The grouping check cannot let such a particle
// through, so no input of the stage reaches this; the test calls the per-cell function itself.
TEST(ComputeCellsFromParticles, PrivateForm_PositionOutsideGrid_IsInternalFault) {
  ParticlesToGridCase scene_case;
  scene_case.name = "ThreeParticlesInOneCell";
  scene_case.kinds = {SceneMaterialKind::kPlainLiquid};
  scene_case.specs = {
      {.position = {.x = 0.55, .y = 0.55, .z = 0.55}, .mass = 1.0, .rest_volume = 1e-3},
      {.position = {.x = 0.56, .y = 0.55, .z = 0.55}, .mass = 2.0, .rest_volume = 1e-3},
      {.position = {.x = 0.57, .y = 0.55, .z = 0.55}, .mass = 4.0, .rest_volume = 1e-3},
  };
  const auto scene = BuildScene(scene_case);
  ASSERT_NE(scene, nullptr);
  const grid::StaggeredGrid& staggered_grid = scene->scene.test_grid->grid;
  const auto fields =
      particles::BuildFieldsToRead(scene->scene.scene_particles.particles_try, 0, staggered_grid.all_blocks());
  ASSERT_TRUE(fields.has_value());
  ASSERT_EQ(fields->particle_count, 3U);
  std::vector<Vec3> positions(fields->position, fields->position + fields->particle_count);
  const std::size_t place = FindCellPlace(*scene, scene_case.specs[0].position);

  const std::size_t place_count = std::size_t{staggered_grid.counts().cell_blocks} * grid::kCellPlacesPerBlock;
  std::vector<double> mass(place_count);
  std::vector<double> rest_volume(place_count);
  std::vector<double> current_volume(place_count);
  std::vector<double> ingredient_volume(place_count);
  const std::array<std::uint32_t, 1> counted_material_index = {0};
  const std::array<std::uint64_t, 1> material_offset = {0};
  const std::array<std::uint32_t, 1> first_ingredient = {0};
  particles::ParticleFields changed_fields = *fields;
  changed_fields.position = positions.data();
  const CellsFromParticlesCall call = {
      .tables = staggered_grid.tables(RunOn::kCpu),
      .blocks = staggered_grid.all_blocks(),
      .fields = &changed_fields,
      .counted_count = 1,
      .counted_material_index = counted_material_index.data(),
      .material_offset = material_offset.data(),
      .first_ingredient_of_material = first_ingredient.data(),
      .ingredient_count = 1,
      .range_particle_count = fields->particle_count,
      .outputs = {
          .mass = mass.data(),
          .rest_volume = rest_volume.data(),
          .current_volume = current_volume.data(),
          .ingredient_volume = ingredient_volume.data(),
      },
  };

  // Where the grouping put them, the cell holds the three: 1 + 2 + 4 kg.
  EXPECT_EQ(ApplyCellSumsAt(call, place).error, TransferError::kNone);
  EXPECT_EQ(mass[place], 7.0);
  EXPECT_NEAR(current_volume[place], 3e-3, 4 * kEpsilon * 3e-3);

  // The middle particle (id 2) outside the grid: the fault names it.
  positions[1] = {.x = 100.0, .y = 100.0, .z = 100.0};
  const TransferFailure outside = ApplyCellSumsAt(call, place);
  EXPECT_EQ(outside.error, TransferError::kInternalFault);
  EXPECT_EQ(outside.particle_id, fields->id[1]);

  // The last two in another cell: the lowest id is named.
  positions[1] = {.x = 0.75, .y = 0.55, .z = 0.55};
  positions[2] = {.x = 0.15, .y = 0.15, .z = 0.15};
  const TransferFailure elsewhere = ApplyCellSumsAt(call, place);
  EXPECT_EQ(elsewhere.error, TransferError::kInternalFault);
  EXPECT_EQ(elsewhere.particle_id, fields->id[1]);
}

}  // namespace
}  // namespace fluidity::transfer
