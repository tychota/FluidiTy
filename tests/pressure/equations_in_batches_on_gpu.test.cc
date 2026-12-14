// Needs a CUDA GPU: label gpu. Built in the CUDA container, run only on the owner's machine with a GPU.
//
// FindMaterialBoundaries on buffers in the batched layout on a GPU run, loaded 3 and 5 times the blocks of the largest
// layer of the grid, against the same call on GPU buffers in one piece: the lists are the same bytes. The scene is the
// oil drop of the drop box grid (24 x 24 x 32 cells of 0.0125 m, 6 x 6 x 8 blocks, 8 layers of 36), which lies in the
// block layers 2 to 5, so a cut of each load crosses it and the list is written by several batches. The results of
// every GPU run go to WriteResultDigest, so a repeat run shows that the GPU wrote the same bytes twice.
//
// The batched call keeps its list in CPU memory (a streamed array of the batched layout) and the one-piece call keeps
// its list in GPU memory, so each list is read through ReadBuffer from the buffers that wrote it.

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/testing/base_support.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/pressure/material_boundary.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/solve_batches.h"
#include "fluidity/pressure/testing/material_boundary_scenes.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

// clang-tidy: a test expands one branch for each EXPECT_ macro, so a loop of checks counts as complex.
// NOLINTBEGIN(readability-function-cognitive-complexity, bugprone-unchecked-optional-access)

constexpr double kDropSurfaceTension = 0.05;  // N/m.

BufferSizes BuildSizes(std::uint32_t block_count, std::uint32_t loaded_blocks) {
  return {
      .max_cells = block_count * 64,
      .max_face_pieces = block_count * 240,
      .max_corners = block_count * 125,
      .max_air_pockets = 8,
      .max_free_solids = 1,
      .max_free_solid_pushes = 64,
      .size_level_count = 1,
      .max_loaded_blocks = loaded_blocks,
  };
}

std::unique_ptr<BoundaryScene> BuildDropOnGpu() {
  std::expected<grid::TestGrid, grid::GridFailure> test_grid = BuildDropBoxGrid(RunOn::kGpu);
  EXPECT_TRUE(test_grid.has_value());
  if (!test_grid.has_value()) {
    return nullptr;
  }
  return BuildDropScene(std::move(*test_grid));
}

// The buffers of the scene's grid in the batched layout on the GPU with a loaded piece of `loaded_blocks` blocks, cut
// for the grid. They hold no geometry: the geometry the call reads is the scene's own.
std::optional<PressureBuffersHeld>
BuildBatchedBuffers(const grid::StaggeredGrid& staggered_grid, std::uint32_t loaded_blocks) {
  const std::uint32_t block_count = staggered_grid.counts().cell_blocks;
  std::expected<PressureBuffersHeld, PressureFailure> held =
      BuildHeldPressureBuffers(BuildSizes(block_count, loaded_blocks), RunOn::kGpu);
  EXPECT_TRUE(held.has_value());
  if (!held.has_value()) {
    return std::nullopt;
  }
  SolveBatches* batches = FindMutableSolveBatches(*held->buffers);
  EXPECT_TRUE(ApplySolveBatches(staggered_grid, *batches).has_value());
  return std::move(*held);
}

// The first `entry_count` entries of the boundary list of `buffers`, wherever the list is.
std::vector<MaterialBoundary> ReadList(const PressureBuffers& buffers, std::size_t entry_count) {
  std::vector<MaterialBoundary> entries(entry_count);
  if (entry_count == 0) {
    return entries;
  }
  const PressureArrays& arrays = ToPressureArrays(buffers);
  const std::expected<void, BufferError> read =
      ReadBuffer<MaterialBoundary>(arrays.material_boundaries, 0, std::span<MaterialBoundary>(entries));
  EXPECT_TRUE(read.has_value());
  return entries;
}

std::vector<std::vector<std::uint64_t>> ToWordsOfBoundaries(const std::vector<MaterialBoundary>& boundaries) {
  std::vector<std::vector<std::uint64_t>> words;
  words.reserve(boundaries.size());
  for (const MaterialBoundary& boundary : boundaries) {
    words.push_back(ToFieldWords(boundary));
  }
  return words;
}

TEST(FindMaterialBoundaries, InBatchesOnGpu_SameEntries) {
  const std::unique_ptr<BoundaryScene> scene = BuildDropOnGpu();
  ASSERT_NE(scene, nullptr);
  const grid::StaggeredGrid& staggered_grid = scene->grid();
  ASSERT_EQ(staggered_grid.counts().cell_blocks, 288U);
  const std::uint32_t layer_blocks = CountBlocksInLargestLayer(staggered_grid);
  ASSERT_EQ(layer_blocks, 36U);
  const std::expected<std::span<const MaterialBoundary>, PressureFailure> one_piece =
      FindMaterialBoundaries(scene->inputs(kDropSurfaceTension), *scene->held.buffers);
  ASSERT_TRUE(one_piece.has_value());
  ASSERT_FALSE(one_piece->empty());
  const std::vector<std::vector<std::uint64_t>> expected =
      ToWordsOfBoundaries(ReadList(*scene->held.buffers, one_piece->size()));

  for (const std::uint32_t load_count : {3U, 5U}) {
    std::optional<PressureBuffersHeld> held = BuildBatchedBuffers(staggered_grid, load_count * layer_blocks);
    ASSERT_TRUE(held.has_value()) << "load " << load_count;
    SolveBatches* batches = FindMutableSolveBatches(*held->buffers);
    ASSERT_NE(batches, nullptr);
    ASSERT_GE(batches->batch_count(), 2U) << "load " << load_count;
    ResetSolveCopyReport(*batches);

    const std::expected<std::span<const MaterialBoundary>, PressureFailure> batched =
        FindMaterialBoundaries(scene->inputs(kDropSurfaceTension), *held->buffers);

    ASSERT_TRUE(batched.has_value()) << "load " << load_count;
    EXPECT_EQ(batched->size(), one_piece->size()) << "load " << load_count;
    const std::vector<MaterialBoundary> entries = ReadList(*held->buffers, batched->size());
    EXPECT_EQ(ToWordsOfBoundaries(entries), expected) << "load " << load_count;
    // The entries read back from the loaded piece are the only counted copy of the call, and the read is timed.
    const SolveCopyReport& report = ReadSolveCopyReport(*batches);
    EXPECT_EQ(report.bytes_from_processor, batched->size() * sizeof(MaterialBoundary)) << "load " << load_count;
    EXPECT_EQ(report.bytes_to_processor, 0U) << "load " << load_count;
    EXPECT_EQ(report.batch_loads, 0U) << "load " << load_count;
    EXPECT_GT(report.copy_elapsed_seconds, 0.0) << "load " << load_count;
    for (std::size_t entry = 1; entry < entries.size(); ++entry) {
      EXPECT_LT(entries[entry - 1].face_piece_index.value, entries[entry].face_piece_index.value)
          << "load " << load_count << ", entry " << entry;
    }
    const std::vector<std::uint64_t> words = ToFieldWords(std::span<const MaterialBoundary>(entries));
    WriteResultDigest(
        "FindMaterialBoundaries in batches on the GPU, load " + std::to_string(load_count),
        std::span<const std::uint64_t>(words)
    );
  }
}

TEST(FindMaterialBoundaries, InBatchesOnGpuTwice_SameFields) {
  const std::unique_ptr<BoundaryScene> scene = BuildDropOnGpu();
  ASSERT_NE(scene, nullptr);
  const grid::StaggeredGrid& staggered_grid = scene->grid();
  std::optional<PressureBuffersHeld> held =
      BuildBatchedBuffers(staggered_grid, 3 * CountBlocksInLargestLayer(staggered_grid));
  ASSERT_TRUE(held.has_value());
  const std::expected<std::span<const MaterialBoundary>, PressureFailure> first =
      FindMaterialBoundaries(scene->inputs(kDropSurfaceTension), *held->buffers);
  ASSERT_TRUE(first.has_value());
  ASSERT_FALSE(first->empty());
  const std::vector<std::vector<std::uint64_t>> first_words =
      ToWordsOfBoundaries(ReadList(*held->buffers, first->size()));
  const std::expected<std::span<const MaterialBoundary>, PressureFailure> second =
      FindMaterialBoundaries(scene->inputs(kDropSurfaceTension), *held->buffers);
  ASSERT_TRUE(second.has_value());
  EXPECT_EQ(ToWordsOfBoundaries(ReadList(*held->buffers, second->size())), first_words);
}

// A failing call gives the one-piece failure, from the batch that holds the smallest failing face place. Each failing
// case runs once with the whole grid loaded (one batch), and the drop box also at loads of 3 and 5 layers, where the
// centres that are not numbers (at cell places 5 modulo 211) fail in every one of at least two batches, so the call
// must give the failure of the first batch and not that of a later one.
TEST(FindMaterialBoundaries, InBatchesOnGpu_AFailureIsTheOnePieceFailure) {
  for (const BoundaryCase& boundary_case : BuildFailingBoundaryCases()) {
    std::expected<std::unique_ptr<BoundaryScene>, PressureFailure> built =
        BuildBoundaryScene(RunOn::kGpu, boundary_case);
    ASSERT_TRUE(built.has_value()) << boundary_case.name;
    const std::unique_ptr<BoundaryScene>& scene = *built;
    const std::expected<std::span<const MaterialBoundary>, PressureFailure> one_piece =
        FindMaterialBoundaries(scene->inputs(boundary_case.surface_tension), *scene->held.buffers);
    ASSERT_FALSE(one_piece.has_value()) << boundary_case.name;
    const grid::StaggeredGrid& staggered_grid = scene->grid();
    const std::uint32_t layer_blocks = CountBlocksInLargestLayer(staggered_grid);
    std::vector<std::uint32_t> loaded_block_counts = {staggered_grid.counts().cell_blocks};
    if (boundary_case.name == "DropBoxNotFiniteCentres") {
      loaded_block_counts.push_back(3 * layer_blocks);
      loaded_block_counts.push_back(5 * layer_blocks);
    }
    for (const std::uint32_t loaded_blocks : loaded_block_counts) {
      std::optional<PressureBuffersHeld> held = BuildBatchedBuffers(staggered_grid, loaded_blocks);
      ASSERT_TRUE(held.has_value()) << boundary_case.name << ", loaded " << loaded_blocks;
      const SolveBatches* batches = FindSolveBatches(*held->buffers);
      ASSERT_NE(batches, nullptr);
      if (loaded_blocks < staggered_grid.counts().cell_blocks) {
        ASSERT_GE(batches->batch_count(), 2U) << boundary_case.name << ", loaded " << loaded_blocks;
      }
      const std::expected<std::span<const MaterialBoundary>, PressureFailure> batched =
          FindMaterialBoundaries(scene->inputs(boundary_case.surface_tension), *held->buffers);
      ASSERT_FALSE(batched.has_value()) << boundary_case.name << ", loaded " << loaded_blocks;
      EXPECT_EQ(ToFieldWords(batched.error()), ToFieldWords(one_piece.error()))
          << boundary_case.name << ", loaded " << loaded_blocks;
    }
  }
}

// NOLINTEND(readability-function-cognitive-complexity, bugprone-unchecked-optional-access)

}  // namespace
}  // namespace fluidity::pressure
