// Needs a CUDA GPU: label gpu. Built in the CUDA container, run only on the owner's machine with a GPU.
//
// Runs FindMaterialBoundaries on the GPU for the scenes of pressure/testing/material_boundary_scenes.h and compares
// each call with the CPU's on the same scene, to the bit: the list of crossed pieces, entry by entry (the face place,
// the share, the surface tension and the curvature), in the order of the list. The GPU runs the same steps as the CPU
// with contraction off and lists the crossed pieces in ascending face place, so the two lists are the same bytes
// unless a value is NaN. A scene in which nothing is crossed would match any GPU half that writes nothing, so each
// scene must hold a crossed piece except the four marked has_no_crossed_piece: a boundary below the box, and three
// whose pieces have one material in each cell but are not between two liquids (a thin solid on the faces, solid cells
// and air cells holding water), which a GPU half that skipped the ends rule would list against the CPU's empty list.
// The scenes that say so hold crossed pieces in more than one thread block of the launch over the face places: a
// compaction that kept the pieces of one thread block, or lost their order across thread blocks, gives another list.
// The results of every GPU run go to WriteResultDigest, so a repeat run shows that the GPU wrote the same bytes twice.
// The call is also run in a range of some blocks, and a failing call must give the CPU's failure, whichever thread
// finds its item last.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <iostream>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "fluidity/base/run_on.h"
#include "fluidity/base/run_on_call.h"
#include "fluidity/base/testing/base_support.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/pressure/material_boundary.h"
#include "fluidity/pressure/material_boundary_gpu.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/testing/material_boundary_scenes.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

// What one call gave on one processor: the failure, or the list of entries.
struct CallResult {
  std::optional<PressureFailure> failure;
  std::vector<MaterialBoundary> entries;
};

std::unique_ptr<BoundaryScene> BuildScene(RunOn run_on, const BoundaryCase& boundary_case) {
  std::expected<std::unique_ptr<BoundaryScene>, PressureFailure> scene = BuildBoundaryScene(run_on, boundary_case);
  EXPECT_TRUE(scene.has_value()) << boundary_case.name;
  return scene.has_value() ? std::move(*scene) : nullptr;
}

CallResult ApplyToScene(BoundaryScene& scene, const BoundaryCase& boundary_case, grid::CellBlockRange blocks) {
  MaterialBoundaryInputs inputs = scene.inputs(boundary_case.surface_tension);
  inputs.blocks = blocks;
  const std::expected<std::span<const MaterialBoundary>, PressureFailure> boundaries =
      FindMaterialBoundaries(inputs, *scene.held.buffers);
  CallResult result;
  if (!boundaries.has_value()) {
    result.failure = boundaries.error();
    return result;
  }
  std::expected<std::vector<MaterialBoundary>, PressureFailure> entries = ReadBoundaryList(scene, boundaries->size());
  EXPECT_TRUE(entries.has_value()) << boundary_case.name;
  if (entries.has_value()) {
    result.entries = std::move(*entries);
  }
  return result;
}

// Checks that two lists are equal word by word, and names the first entry that differs.
void CheckSameEntries(const std::string& where, const CallResult& cpu, const CallResult& gpu) {
  ASSERT_EQ(cpu.entries.size(), gpu.entries.size()) << where;
  for (std::size_t entry = 0; entry < cpu.entries.size(); ++entry) {
    ASSERT_EQ(ToFieldWords(cpu.entries[entry]), ToFieldWords(gpu.entries[entry])) << where << ": entry " << entry;
  }
}

// The thread blocks of a launch over the face places of the grid that hold a crossed piece.
std::size_t
ComputeThreadBlockCountOfCrossedPieces(const BoundaryScene& scene, const std::vector<MaterialBoundary>& list) {
  const std::size_t face_count = std::size_t{scene.grid().counts().cell_blocks} * grid::kFacePlacesPerBlock;
  const std::size_t thread_block_size = ComputeLaunchSize(face_count).thread_block_size;
  std::set<std::size_t> thread_blocks;
  for (const MaterialBoundary& boundary : list) {
    thread_blocks.insert(boundary.face_piece_index.value / thread_block_size);
  }
  return thread_blocks.size();
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(FindMaterialBoundaries, OnGpu_MatchesCpu) {
  for (const BoundaryCase& boundary_case : BuildBoundaryCases()) {
    const std::unique_ptr<BoundaryScene> cpu_scene = BuildScene(RunOn::kCpu, boundary_case);
    const std::unique_ptr<BoundaryScene> gpu_scene = BuildScene(RunOn::kGpu, boundary_case);
    ASSERT_NE(cpu_scene, nullptr) << boundary_case.name;
    ASSERT_NE(gpu_scene, nullptr) << boundary_case.name;
    const CallResult cpu = ApplyToScene(*cpu_scene, boundary_case, cpu_scene->grid().all_blocks());
    const CallResult gpu = ApplyToScene(*gpu_scene, boundary_case, gpu_scene->grid().all_blocks());
    ASSERT_FALSE(cpu.failure.has_value()) << boundary_case.name;
    ASSERT_FALSE(gpu.failure.has_value()) << boundary_case.name;
    CheckSameEntries(boundary_case.name, cpu, gpu);
    // A scene in which nothing is crossed would match any GPU half that writes nothing.
    EXPECT_EQ(cpu.entries.empty(), boundary_case.has_no_crossed_piece) << boundary_case.name;
    // The jump of a crossed piece is - sigma x the curvature of the boundary: a curved boundary with a surface tension
    // (the drops and the sphere at a size step) must hold a curvature that is not 0, or the entries would match a GPU
    // half that wrote 0 for it.
    const bool is_boundary_curved = boundary_case.shape == BoundaryShape::kSphere && boundary_case.surface_tension > 0;
    if (is_boundary_curved && !boundary_case.has_no_crossed_piece) {
      EXPECT_TRUE(std::ranges::any_of(cpu.entries, [](const MaterialBoundary& entry) {
        return entry.surface_curvature != 0.0;
      })) << boundary_case.name;
    }
    if (boundary_case.has_crossed_pieces_in_several_thread_blocks) {
      EXPECT_GT(ComputeThreadBlockCountOfCrossedPieces(*cpu_scene, cpu.entries), 1U) << boundary_case.name;
    }
    const std::vector<std::uint64_t> words = ToFieldWords(std::span<const MaterialBoundary>(gpu.entries));
    WriteResultDigest(
        "FindMaterialBoundaries on the GPU, " + boundary_case.name,
        std::span<const std::uint64_t>(words)
    );
  }
}

TEST(FindMaterialBoundaries, OnGpuTwice_SameFields) {
  const std::vector<BoundaryCase> cases = BuildBoundaryCases();
  ASSERT_FALSE(cases.empty());
  const BoundaryCase& boundary_case = cases.front();
  const std::unique_ptr<BoundaryScene> scene = BuildScene(RunOn::kGpu, boundary_case);
  ASSERT_NE(scene, nullptr);
  const CallResult first = ApplyToScene(*scene, boundary_case, scene->grid().all_blocks());
  const CallResult second = ApplyToScene(*scene, boundary_case, scene->grid().all_blocks());
  ASSERT_FALSE(first.failure.has_value());
  ASSERT_FALSE(second.failure.has_value());
  EXPECT_FALSE(first.entries.empty());
  EXPECT_TRUE(
      ToFieldWords(std::span<const MaterialBoundary>(first.entries))
      == ToFieldWords(std::span<const MaterialBoundary>(second.entries))
  );
}

// A range of some blocks: the list of the face places of its blocks, or the failure of a crossed piece whose cell lies
// outside the range, is the CPU's.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(FindMaterialBoundaries, OnGpuRangeOfSomeBlocks_MatchesCpu) {
  for (const BoundaryCase& boundary_case : BuildBoundaryCases()) {
    const std::unique_ptr<BoundaryScene> cpu_scene = BuildScene(RunOn::kCpu, boundary_case);
    const std::unique_ptr<BoundaryScene> gpu_scene = BuildScene(RunOn::kGpu, boundary_case);
    ASSERT_NE(cpu_scene, nullptr) << boundary_case.name;
    ASSERT_NE(gpu_scene, nullptr) << boundary_case.name;
    const std::uint32_t block_count = cpu_scene->grid().counts().cell_blocks;
    if (block_count < 3) {
      continue;  // The box of 4 x 4 x 4 cells is one cell block: it has no range of some blocks.
    }
    const grid::CellBlockRange blocks = {.first_block = 1, .block_count = block_count / 2};
    const CallResult cpu = ApplyToScene(*cpu_scene, boundary_case, blocks);
    const CallResult gpu = ApplyToScene(*gpu_scene, boundary_case, blocks);
    ASSERT_EQ(cpu.failure.has_value(), gpu.failure.has_value()) << boundary_case.name;
    if (cpu.failure.has_value() && gpu.failure.has_value()) {
      EXPECT_EQ(ToFieldWords(*gpu.failure), ToFieldWords(*cpu.failure)) << boundary_case.name;
      continue;
    }
    CheckSameEntries(boundary_case.name + " range", cpu, gpu);
  }
}

// The cases that fail: a centre distance that is not finite at many cells of the grid. Many items fail in each case, so
// the GPU reports the CPU's failure, the first failing face place, whichever thread finishes last. Run several times:
// with a key that does not order the face places, which thread wins would vary.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(FindMaterialBoundaries, OnGpuFailure_ReportsTheCpuFailure) {
  for (const BoundaryCase& boundary_case : BuildFailingBoundaryCases()) {
    const std::unique_ptr<BoundaryScene> cpu_scene = BuildScene(RunOn::kCpu, boundary_case);
    const std::unique_ptr<BoundaryScene> gpu_scene = BuildScene(RunOn::kGpu, boundary_case);
    ASSERT_NE(cpu_scene, nullptr) << boundary_case.name;
    ASSERT_NE(gpu_scene, nullptr) << boundary_case.name;
    const CallResult cpu = ApplyToScene(*cpu_scene, boundary_case, cpu_scene->grid().all_blocks());
    ASSERT_TRUE(cpu.failure.has_value()) << boundary_case.name;
    for (int run = 0; run < 5; ++run) {
      const CallResult gpu = ApplyToScene(*gpu_scene, boundary_case, gpu_scene->grid().all_blocks());
      ASSERT_TRUE(gpu.failure.has_value()) << boundary_case.name;
      EXPECT_EQ(ToFieldWords(*gpu.failure), ToFieldWords(*cpu.failure)) << boundary_case.name;
    }
  }
}

TEST(FindMaterialBoundaries, StackOfTheGpuFunctions_IsWrittenToTheNotes) {
  std::uint64_t largest_bytes = 0;
  ASSERT_EQ(ReadMaterialBoundaryStackOnGpu(&largest_bytes), RunOnCallStatus::kDone);
  std::cout << "FindMaterialBoundaries: the GPU function that keeps the most local memory keeps " << largest_bytes
            << " bytes per thread\n";
  WriteResultNote(
      "FindMaterialBoundaries on the GPU: the most local memory per thread of its GPU functions is "
      + std::to_string(largest_bytes) + " bytes; the driver's default stack is 1024"
  );
  EXPECT_LE(largest_bytes, kMaterialBoundaryStackBytes);
}

}  // namespace
}  // namespace fluidity::pressure
