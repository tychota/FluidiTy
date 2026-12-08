// The pressure module on the 28 whole liquid scenes of Tasks 48 to 51, run twice, on the CPU: FindLiquidSurface, then
// FindAirPockets, then BuildPressureEquations, then SolvePressure, with the scenes of pressure/testing/scene_runs.h
// (the same list that the GPU test runs).
//
// The design test is "Repeat run": any case twice gives identical bytes. A run is read two ways. A scene built
// again from nothing and solved gives the words of the first scene's solve, and the first scene solved a second time
// into arrays of its own, with the equations rebuilt in the buffers the first solve used, gives them too. Words are the
// fields of the values (ToFieldWords, no padding) and the bits of every double, so "identical" is every field and every
// double to the bit. The geometry that FindLiquidSurface wrote is compared too, so the first stage of the chain is
// repeated as well as the last. The list is of single solves: the 100-step runs of Task 51 move the boundary and
// rebuild the fields in the test between solves, and call the same library functions as the first step, so the first
// step of each is the case repeated here. Two scenes of the list are known open (docs/known-open-physics.md): the drop
// from particles. Their physics is not asserted here, but a repeat of them is.

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <unordered_set>
#include <vector>

#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/testing/pressure_scenes.h"
#include "fluidity/pressure/testing/scene_runs.h"

namespace fluidity::pressure {
namespace {

// The words of the geometry that FindLiquidSurface wrote for the scene of `run`: every cell and every face piece.
std::vector<std::uint64_t> ToGeometryWords(const SceneRun& run) {
  const EquationScene& scene = *run.scene;
  const std::size_t block_count = scene.test_grid.grid.counts().cell_blocks;
  std::vector<std::uint64_t> words = ToFieldWords(
      std::span<const CellGeometry>(scene.geometry.cells->data(), block_count * grid::kCellPlacesPerBlock)
  );
  const std::vector<std::uint64_t> piece_words = ToFieldWords(
      std::span<const FacePieceGeometry>(scene.geometry.face_pieces->data(), block_count * grid::kFacePlacesPerBlock)
  );
  for (const std::uint64_t word : piece_words) {
    words.push_back(word);
  }
  return words;
}

// Checks that two lists of words are the same, and names the first word that differs.
void CheckSameWords(
    const std::string& where,
    const std::vector<std::uint64_t>& first,
    const std::vector<std::uint64_t>& second
) {
  ASSERT_EQ(first.size(), second.size()) << where;
  for (std::size_t word = 0; word < first.size(); ++word) {
    ASSERT_EQ(first[word], second[word]) << where << ": word " << word;
  }
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(PressureScenes, RepeatRun_SameFields) {
  const std::vector<SceneRunSpec> specs = BuildSceneRunSpecs();
  ASSERT_FALSE(specs.empty());
  std::unordered_set<std::string> names;
  for (const SceneRunSpec& spec : specs) {
    EXPECT_TRUE(names.insert(spec.name).second) << "two runs are named " << spec.name;
    const std::unique_ptr<SceneRun> first = BuildSceneRun(spec);
    const std::unique_ptr<SceneRun> second = BuildSceneRun(spec);
    ASSERT_NE(first, nullptr) << spec.name;
    ASSERT_NE(second, nullptr) << spec.name;
    CheckSameWords(spec.name + ", geometry", ToGeometryWords(*first), ToGeometryWords(*second));

    const SolvedFields first_outcome = SolveSceneRunOnCpu(*first);
    const SolvedFields second_outcome = SolveSceneRunOnCpu(*second);
    // A scene whose build or solve failed would repeat its failure and nothing else: each scene of the list is
    // accepted, with equations to solve.
    ASSERT_TRUE(first_outcome.result.has_value()) << spec.name;
    ASSERT_TRUE(second_outcome.result.has_value()) << spec.name;
    EXPECT_GT(first_outcome.equation_count, std::uint32_t{0}) << spec.name;
    const std::vector<std::uint64_t> first_words = ToSolveWords(first_outcome);
    CheckSameWords(spec.name + ", a scene built again", first_words, ToSolveWords(second_outcome));

    const SolvedFields again_outcome = SolveSceneRunOnCpu(*first);
    ASSERT_TRUE(again_outcome.result.has_value()) << spec.name;
    CheckSameWords(spec.name + ", the same scene solved again", first_words, ToSolveWords(again_outcome));
  }
}

}  // namespace
}  // namespace fluidity::pressure
