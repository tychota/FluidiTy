// Functional test: ComputeCellsFromParticles keeps the gas markers out of the liquid set and gives the same cells in
// one piece or in two ranges of blocks.
//
// The liquid set holds a mixture of two ingredients (the third fraction is 0) below z = 0.6 m. Gas markers, a second
// material with a mass and a volume of 1e30 so that any leak shows, stand in the surface cells, among the liquid. The
// liquid's call counts the mixture only. The first test runs it on the scene with the markers and on the scene
// without, and demands every field of the cells, the mixture density and the sensed volume ratio equal to the bit, and
// the liquid's face sums of ParticlesToGrid too. The second test counts the markers only and checks that no liquid
// ingredient column and no liquid amount reaches the gas set. The third runs the stage in one call and in two calls
// over the halves of the blocks and demands the same fields.
//
// Which wrong stage each test rejects: a stage that adds a particle of an uncounted material, or that reads the mask
// from the wrong end, changes the liquid's sums by 1e30; a stage that counts every material in both sets leaks the
// liquid into the gas set; a stage that depends on where the range starts differs between the one-piece run and the two
// halves.

#include <gtest/gtest.h>

#include <bit>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <string>
#include <vector>

#include "fluidity/base/run_on.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/particles/testing/particles_support.h"
#include "fluidity/transfer/cells_from_particles.h"
#include "fluidity/transfer/cells_from_particles_steps.h"
#include "fluidity/transfer/testing/transfer_scenes.h"

namespace fluidity::transfer {
namespace {

constexpr double kGasMarkerAmount = 1e30;

// The liquid below z = 0.6 m: `liquid_count` particles of material 0, then, when `marker_count` is not 0, markers of
// material 1 in the surface cells (z from 0.5 to 0.7 m), among the liquid.
ParticlesToGridCase BuildLiquidAndMarkersCase(const std::string& name, int liquid_count, int marker_count) {
  ParticlesToGridCase scene_case;
  scene_case.name = name;
  scene_case.kinds = {SceneMaterialKind::kMixtureOfThree, SceneMaterialKind::kGasMarkers};
  scene_case.material_is_counted = {1, 0};
  scene_case.specs = BuildCloud(liquid_count, {.x = 0.3, .y = 0.3, .z = 0.3}, {.x = 0.9, .y = 0.9, .z = 0.6});
  particles::SplitMix64 generator{.state = particles::kTestSeed + 31};
  for (ParticleSpec& spec : scene_case.specs) {
    const double first_fraction = particles::ComputeNextUnitDouble(generator);
    spec.material_index = 0;
    spec.mass = 1e-3 * (1.0 + particles::ComputeNextUnitDouble(generator));
    spec.rest_volume = 1e-6 * (1.0 + particles::ComputeNextUnitDouble(generator));
    spec.volume_ratio = 0.8 + (0.4 * particles::ComputeNextUnitDouble(generator));
    spec.ingredient_fractions = {first_fraction, 1.0 - first_fraction, 0.0};
  }
  std::vector<ParticleSpec> markers =
      BuildCloud(marker_count, {.x = 0.3, .y = 0.3, .z = 0.5}, {.x = 0.9, .y = 0.9, .z = 0.7});
  for (ParticleSpec& marker : markers) {
    marker.material_index = 1;
    marker.mass = kGasMarkerAmount;
    marker.rest_volume = kGasMarkerAmount;
    marker.volume_ratio = 5.0;
    marker.velocity = {.x = kGasMarkerAmount, .y = -kGasMarkerAmount, .z = kGasMarkerAmount};
  }
  scene_case.specs.insert(scene_case.specs.end(), markers.begin(), markers.end());
  return scene_case;
}

// The amounts of every cell, from the cells' words.
std::vector<std::uint64_t> ReadWords(const CellsFromParticlesScene& scene) {
  return ToFieldWords(
      scene.scene.grid_on_cpu(),
      scene.scene.grid_on_cpu().all_blocks(),
      scene.scene.scene_arrays.cells_from_particles
  );
}

// The mass, the rest volume and the current volume of every cell place of `scene`.
struct CellSums {
  std::vector<double> mass;
  std::vector<double> rest_volume;
  std::vector<double> current_volume;
};

CellSums ReadSums(const CellsFromParticlesScene& scene) {
  const CellsFromParticles& cells = scene.scene.scene_arrays.cells_from_particles;
  const std::size_t place_count = std::size_t{cells.mass.block_count()} * grid::kCellPlacesPerBlock;
  CellSums sums = {
      .mass = std::vector<double>(place_count),
      .rest_volume = std::vector<double>(place_count),
      .current_volume = std::vector<double>(place_count),
  };
  EXPECT_TRUE(grid::ReadValues(cells.mass, sums.mass).has_value());
  EXPECT_TRUE(grid::ReadValues(cells.rest_volume, sums.rest_volume).has_value());
  EXPECT_TRUE(grid::ReadValues(cells.current_volume, sums.current_volume).has_value());
  return sums;
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ComputeCellsFromParticles, GasMarkersLeftOut_LiquidSumsUnchanged) {
  const ParticlesToGridCase with_markers = BuildLiquidAndMarkersCase("LiquidAndMarkers", 400, 100);
  const ParticlesToGridCase without_markers = BuildLiquidAndMarkersCase("LiquidOnly", 400, 0);
  auto marker_scene = BuildCellsFromParticlesScene(RunOn::kCpu, with_markers);
  auto liquid_scene = BuildCellsFromParticlesScene(RunOn::kCpu, without_markers);
  ASSERT_TRUE(marker_scene.has_value());
  ASSERT_TRUE(liquid_scene.has_value());
  ASSERT_EQ(marker_scene->ingredient_count, liquid_scene->ingredient_count);
  ASSERT_EQ(marker_scene->ingredient_count, 4U);
  ASSERT_TRUE(
      ApplyCellsFromParticlesToScene(*marker_scene, marker_scene->scene.test_grid->grid.all_blocks()).has_value()
  );
  ASSERT_TRUE(
      ApplyCellsFromParticlesToScene(*liquid_scene, liquid_scene->scene.test_grid->grid.all_blocks()).has_value()
  );

  // Every field of the cells: mass, rest volume, current volume and the ingredient volumes.
  const std::vector<std::uint64_t> marker_words = ReadWords(*marker_scene);
  EXPECT_GT(marker_words.size(), 1000U);
  EXPECT_EQ(marker_words, ReadWords(*liquid_scene));

  // The mixture density and the sensed volume ratio, and a guard that the test is not empty: cells hold liquid, and no
  // cell holds a marker's amount.
  const CellSums marker_sums = ReadSums(*marker_scene);
  const CellSums liquid_sums = ReadSums(*liquid_scene);
  std::size_t liquid_cell_count = 0;
  for (std::size_t place = 0; place < marker_sums.mass.size(); ++place) {
    EXPECT_EQ(
        std::bit_cast<std::uint64_t>(ComputeMixtureDensity(marker_sums.mass[place], marker_sums.current_volume[place])),
        std::bit_cast<std::uint64_t>(ComputeMixtureDensity(liquid_sums.mass[place], liquid_sums.current_volume[place]))
    ) << place;
    EXPECT_EQ(
        std::bit_cast<std::uint64_t>(
            ComputeSensedVolumeRatio(marker_sums.current_volume[place], marker_sums.rest_volume[place])
        ),
        std::bit_cast<std::uint64_t>(
            ComputeSensedVolumeRatio(liquid_sums.current_volume[place], liquid_sums.rest_volume[place])
        )
    ) << place;
    EXPECT_LT(marker_sums.mass[place], 1e20) << place;
    liquid_cell_count += marker_sums.mass[place] > 0.0 ? 1 : 0;
  }
  EXPECT_GT(liquid_cell_count, 20U);

  // The liquid's face sums, from ParticlesToGrid, are the same too.
  const auto marker_faces =
      ApplyParticlesToGridToScene(marker_scene->scene, marker_scene->scene.test_grid->grid.all_blocks());
  const auto liquid_faces =
      ApplyParticlesToGridToScene(liquid_scene->scene, liquid_scene->scene.test_grid->grid.all_blocks());
  ASSERT_TRUE(marker_faces.has_value());
  ASSERT_TRUE(liquid_faces.has_value());
  EXPECT_EQ(ToFieldWords(*marker_faces), ToFieldWords(*liquid_faces));
  EXPECT_EQ(
      ToFieldWords(
          marker_scene->scene.grid_on_cpu(),
          marker_scene->scene.grid_on_cpu().all_blocks(),
          marker_scene->scene.scene_arrays.grid_from_particles
      ),
      ToFieldWords(
          liquid_scene->scene.grid_on_cpu(),
          liquid_scene->scene.grid_on_cpu().all_blocks(),
          liquid_scene->scene.scene_arrays.grid_from_particles
      )
  );
}

// The gas set counts the markers only: no liquid ingredient column and no liquid amount reaches it, and its sums are
// the reference's, from the markers alone.

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ComputeCellsFromParticles, GasSet_HoldsNoLiquid) {
  ParticlesToGridCase gas_case = BuildLiquidAndMarkersCase("GasSetOfLiquidAndMarkers", 400, 100);
  gas_case.material_is_counted = {0, 1};
  auto scene = BuildCellsFromParticlesScene(RunOn::kCpu, gas_case);
  ASSERT_TRUE(scene.has_value());
  ASSERT_TRUE(ApplyCellsFromParticlesToScene(*scene, scene->scene.test_grid->grid.all_blocks()).has_value());
  const std::vector<CellAmounts> reference = BuildCellsReference(gas_case, *scene);
  const CellSums sums = ReadSums(*scene);
  const CellsFromParticles& cells = scene->scene.scene_arrays.cells_from_particles;
  ASSERT_EQ(reference.size(), sums.mass.size());
  std::size_t marker_cell_count = 0;
  for (std::size_t place = 0; place < sums.mass.size(); ++place) {
    EXPECT_EQ(std::bit_cast<std::uint64_t>(sums.mass[place]), std::bit_cast<std::uint64_t>(reference[place].mass))
        << place;
    EXPECT_EQ(
        std::bit_cast<std::uint64_t>(sums.current_volume[place]),
        std::bit_cast<std::uint64_t>(reference[place].current_volume)
    ) << place;
    for (std::uint32_t ingredient = 0; ingredient < 3; ++ingredient) {
      EXPECT_EQ(cells.ingredient_volume.data()[(place * 4) + ingredient], 0.0) << place << " " << ingredient;
    }
    EXPECT_EQ(
        std::bit_cast<std::uint64_t>(cells.ingredient_volume.data()[(place * 4) + 3]),
        std::bit_cast<std::uint64_t>(sums.current_volume[place])
    ) << place;
    marker_cell_count += sums.mass[place] > 0.0 ? 1 : 0;
  }
  EXPECT_GT(marker_cell_count, 20U);
}

// The stage over the two halves of the blocks, in two calls, gives the fields of one call over all the blocks: a cell
// does not depend on where the range starts, and no border is read.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ComputeCellsFromParticles, SplitIntoTwoRanges_SameFields) {
  const std::vector<ParticlesToGridCase> cases = BuildCellsFromParticlesCases();
  std::size_t split_scene_count = 0;
  for (const ParticlesToGridCase& scene_case : cases) {
    auto whole_scene = BuildCellsFromParticlesScene(RunOn::kCpu, scene_case);
    auto split_scene = BuildCellsFromParticlesScene(RunOn::kCpu, scene_case);
    ASSERT_TRUE(whole_scene.has_value()) << scene_case.name;
    ASSERT_TRUE(split_scene.has_value()) << scene_case.name;
    const grid::CellBlockRange all_blocks = whole_scene->scene.test_grid->grid.all_blocks();
    const std::uint32_t half = all_blocks.block_count / 2;
    const auto whole_result = ApplyCellsFromParticlesToScene(*whole_scene, all_blocks);
    const auto first_half = ApplyCellsFromParticlesToScene(*split_scene, {.first_block = 0, .block_count = half});
    const auto second_half = ApplyCellsFromParticlesToScene(
        *split_scene,
        {.first_block = half, .block_count = all_blocks.block_count - half}
    );
    if (!whole_result.has_value()) {
      // The failing scene: the half that holds the bad particle with the smallest id gives the whole run's failure.
      // The other half fails with its own smallest id, or not at all.
      const bool is_first_half_failure_whole =
          !first_half.has_value() && ToFieldWords(first_half.error()) == ToFieldWords(whole_result.error());
      const bool is_second_half_failure_whole =
          !second_half.has_value() && ToFieldWords(second_half.error()) == ToFieldWords(whole_result.error());
      EXPECT_TRUE(is_first_half_failure_whole || is_second_half_failure_whole) << scene_case.name;
      continue;
    }
    ++split_scene_count;
    ASSERT_TRUE(first_half.has_value()) << scene_case.name;
    ASSERT_TRUE(second_half.has_value()) << scene_case.name;
    const std::vector<std::uint64_t> whole_words = ReadWords(*whole_scene);
    EXPECT_GT(whole_words.size(), 1000U) << scene_case.name;
    EXPECT_EQ(ReadWords(*split_scene), whole_words) << scene_case.name;
  }
  EXPECT_EQ(split_scene_count, cases.size() - 1);
}

}  // namespace
}  // namespace fluidity::transfer
