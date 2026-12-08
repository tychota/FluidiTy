// Needs a CUDA GPU: label gpu. Built in the CUDA container, run only on the owner's machine with a GPU.
//
// Runs FindLiquidSurface on the GPU for the scenes of pressure/testing/liquid_surface_scenes.h and compares each phase
// with the CPU's on the same scene, to the bit: the cells and their content (pass 1), the face pieces (pass 2), the
// cell eighths (pass 3), the face piece centres (pass 4) and the curvature of the surface cells (pass 5, written to the
// cells), then the count of lengthened distances and the step limit. The GPU runs the same steps as the CPU with
// contraction off, the count is an integer sum and the limit an exact minimum, so the two give the same bits unless a
// value is NaN. A scene in which nothing is written would match any GPU half that writes nothing, so each scene must
// also hold a liquid cell, and a finite step limit where it has surface tension. The results of every GPU run go to
// WriteResultDigest, so a repeat run shows that the GPU wrote the same bytes twice. The call is also run in a range of
// some blocks, and a failing call must give the CPU's failure, whichever thread finds its item last.
//
// The scenes are those of Tasks 24 to 26 (the box of cells of 0.05 m, the creases of a big face, the sphere of 125 cell
// blocks), the drops of the curvature at the crossing (see OnGpuCrossingScenes_MatchesCpu) and scenes that need the two
// block reductions: a plane whose liquid shares are raised, so that the count of
// lengthened distances is above 0 and spans several warps and thread blocks (OnGpu_MatchesCpu requires it), and a
// scene whose smallest step limit lies beyond warp 0. BlockReductions_AreExactOverAllThreads runs the two
// reductions on known values: 256 thread indices sum to 32,640 in every thread block, and one small value of the last
// thread block, at thread 255, must be the minimum. A sum that read warp 0 alone, or never added the thread blocks
// together, or a minimum that read one warp, gives other numbers.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/run_on_call.h"
#include "fluidity/base/testing/base_support.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/pressure/geometry_snapshot.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/liquid_surface.h"
#include "fluidity/pressure/liquid_surface_gpu.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/surface_tension.h"
#include "fluidity/pressure/testing/liquid_surface_scenes.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

// What one call gave on one processor: the failure, or the geometry, the count and the limit.
struct CallResult {
  std::optional<PressureFailure> failure;
  SurfaceFieldsOnCpu fields;
  std::uint32_t lengthened_distance_count = 0;
  double surface_tension_step_limit = 0;
};

std::unique_ptr<SurfaceScene> BuildScene(RunOn run_on, const SurfaceCase& surface_case) {
  std::expected<std::unique_ptr<SurfaceScene>, PressureFailure> scene = BuildSurfaceScene(run_on, surface_case);
  EXPECT_TRUE(scene.has_value()) << surface_case.name;
  return scene.has_value() ? std::move(*scene) : nullptr;
}

CallResult ApplyToScene(SurfaceScene& scene, grid::CellBlockRange blocks) {
  LiquidSurfaceInputs inputs = BuildSurfaceInputs(scene);
  inputs.blocks = blocks;
  const std::expected<GeometrySnapshot, PressureFailure> snapshot = FindLiquidSurface(inputs, *scene.held.buffers);
  CallResult result;
  if (!snapshot.has_value()) {
    result.failure = snapshot.error();
    return result;
  }
  std::expected<SurfaceFieldsOnCpu, PressureFailure> fields = ReadSurfaceFields(
      *scene.held.buffers,
      scene.grid->counts().cell_blocks,
      scene.surface_case.has_viscous_ingredient ? ViscousArrays::kRead : ViscousArrays::kLeaveOut
  );
  EXPECT_TRUE(fields.has_value());
  if (fields.has_value()) {
    result.fields = std::move(*fields);
  }
  result.lengthened_distance_count = snapshot->lengthened_distance_count;
  result.surface_tension_step_limit = snapshot->surface_tension_step_limit;
  return result;
}

// Checks that two lists of words are equal, and names the first place that differs and the phase it belongs to.
void CheckSameWords(
    const std::string& where,
    const std::vector<std::uint64_t>& cpu,
    const std::vector<std::uint64_t>& gpu
) {
  ASSERT_EQ(cpu.size(), gpu.size()) << where;
  for (std::size_t word = 0; word < cpu.size(); ++word) {
    ASSERT_EQ(cpu[word], gpu[word]) << where << ": word " << word;
  }
}

// Compares the phases one by one, so a difference names the phase that has it.
void CheckSamePhases(const std::string& where, const CallResult& cpu, const CallResult& gpu) {
  const auto cells_of = [](const CallResult& result) {
    return ToFieldWords(std::span<const CellGeometry>(result.fields.cells));
  };
  const auto pieces_of = [](const CallResult& result) {
    return ToFieldWords(std::span<const FacePieceGeometry>(result.fields.face_pieces));
  };
  CheckSameWords(where + ", clip cells and curvature", cells_of(cpu), cells_of(gpu));
  CheckSameWords(where + ", clip face pieces", pieces_of(cpu), pieces_of(gpu));
  SurfaceFieldsOnCpu cpu_viscous;
  cpu_viscous.cell_eighths = cpu.fields.cell_eighths;
  SurfaceFieldsOnCpu gpu_viscous;
  gpu_viscous.cell_eighths = gpu.fields.cell_eighths;
  CheckSameWords(where + ", cell eighths", ToFieldWords(cpu_viscous), ToFieldWords(gpu_viscous));
  cpu_viscous = {};
  cpu_viscous.face_piece_centres = cpu.fields.face_piece_centres;
  gpu_viscous = {};
  gpu_viscous.face_piece_centres = gpu.fields.face_piece_centres;
  CheckSameWords(where + ", face piece centres", ToFieldWords(cpu_viscous), ToFieldWords(gpu_viscous));
  EXPECT_EQ(cpu.lengthened_distance_count, gpu.lengthened_distance_count) << where;
  EXPECT_EQ(cpu.surface_tension_step_limit, gpu.surface_tension_step_limit) << where;
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(FindLiquidSurface, OnGpu_MatchesCpu) {
  for (const SurfaceCase& surface_case : BuildSurfaceCases()) {
    const std::unique_ptr<SurfaceScene> cpu_scene = BuildScene(RunOn::kCpu, surface_case);
    const std::unique_ptr<SurfaceScene> gpu_scene = BuildScene(RunOn::kGpu, surface_case);
    ASSERT_NE(cpu_scene, nullptr) << surface_case.name;
    ASSERT_NE(gpu_scene, nullptr) << surface_case.name;
    const CallResult cpu = ApplyToScene(*cpu_scene, cpu_scene->grid->all_blocks());
    const CallResult gpu = ApplyToScene(*gpu_scene, gpu_scene->grid->all_blocks());
    ASSERT_FALSE(cpu.failure.has_value()) << surface_case.name;
    ASSERT_FALSE(gpu.failure.has_value()) << surface_case.name;
    CheckSamePhases(surface_case.name, cpu, gpu);
    // A scene in which nothing is written would match any GPU half that writes nothing.
    const auto liquid_count = std::ranges::count_if(cpu.fields.cells, [](const CellGeometry& cell) {
      return cell.content == CellContent::kLiquid;
    });
    EXPECT_GT(liquid_count, 0) << surface_case.name;
    if (surface_case.surface_tension_max > 0) {
      EXPECT_TRUE(std::isfinite(cpu.surface_tension_step_limit)) << surface_case.name;
    }
    if (surface_case.has_raised_shares) {
      EXPECT_GT(cpu.lengthened_distance_count, 0U) << surface_case.name;
      EXPECT_GT(gpu.lengthened_distance_count, 0U) << surface_case.name;
    }
    const std::vector<std::uint64_t> words = ToFieldWords(gpu.fields);
    WriteResultDigest("FindLiquidSurface on the GPU, " + surface_case.name, std::span<const std::uint64_t>(words));
  }
}

// The curvature at the crossing of a liquid-to-air connection is built from the curvature of the air cells beside the
// liquid, the flag that says an air cell holds one, and the guard on the gradient of its distance field. The scenes are
// the static drop of 8 cell widths radius and two such drops 1 cell width apart: the cells of the GPU, with their
// curvature and flag, are the CPU's to the bit (the same bits, since the GPU runs the steps of the CPU with contraction
// off, and the curvature of a cell is a few operations on the 19 distances of its record, copied to the GPU as they
// are). A scene that writes no air curvature would match a GPU half that skips the air cells, so the CPU's cells must
// hold air cells with a curvature, and the scene of two drops air cells that have curvature points and no curvature
// (the guard), which a GPU half that took the curvature of every air cell would give another number.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(FindLiquidSurface, OnGpuCrossingScenes_MatchesCpu) {
  for (const SurfaceCase& surface_case : BuildCrossingSurfaceCases()) {
    const std::unique_ptr<SurfaceScene> cpu_scene = BuildScene(RunOn::kCpu, surface_case);
    const std::unique_ptr<SurfaceScene> gpu_scene = BuildScene(RunOn::kGpu, surface_case);
    ASSERT_NE(cpu_scene, nullptr) << surface_case.name;
    ASSERT_NE(gpu_scene, nullptr) << surface_case.name;
    const CallResult cpu = ApplyToScene(*cpu_scene, cpu_scene->grid->all_blocks());
    const CallResult gpu = ApplyToScene(*gpu_scene, gpu_scene->grid->all_blocks());
    ASSERT_FALSE(cpu.failure.has_value()) << surface_case.name;
    ASSERT_FALSE(gpu.failure.has_value()) << surface_case.name;
    CheckSamePhases(surface_case.name, cpu, gpu);
    const std::vector<CellGeometry>& cells = cpu.fields.cells;
    const auto count_with_curvature = [&cells](CellContent content) {
      return std::ranges::count_if(cells, [content](const CellGeometry& cell) {
        return cell.content == content && cell.has_surface_curvature;
      });
    };
    EXPECT_GT(count_with_curvature(CellContent::kLiquid), 0) << surface_case.name;
    EXPECT_GT(count_with_curvature(CellContent::kAir), 0) << surface_case.name;
    const auto has_unclean_air_cell = [&](const DistancesAtCurvaturePoints& record) {
      const CellGeometry& cell = cells[record.cell_index.value];
      return cell.content == CellContent::kAir && !cell.has_surface_curvature;
    };
    const std::vector<DistancesAtCurvaturePoints>& records = cpu_scene->surface_on_cpu.stored->around_surface_cells;
    const std::ptrdiff_t unclean_air_cell_count = std::ranges::count_if(records, has_unclean_air_cell);
    if (surface_case.surface_shape == SurfaceShape::kTwoSpheres) {
      EXPECT_GT(unclean_air_cell_count, 0) << surface_case.name;
    }
    const std::vector<std::uint64_t> words = ToFieldWords(gpu.fields);
    WriteResultDigest("FindLiquidSurface on the GPU, " + surface_case.name, std::span<const std::uint64_t>(words));
  }
}

TEST(FindLiquidSurface, OnGpuTwice_SameFields) {
  const std::vector<SurfaceCase> cases = BuildSurfaceCases();
  ASSERT_FALSE(cases.empty());
  const std::unique_ptr<SurfaceScene> scene = BuildScene(RunOn::kGpu, cases[3]);
  ASSERT_NE(scene, nullptr);
  const CallResult first = ApplyToScene(*scene, scene->grid->all_blocks());
  const CallResult second = ApplyToScene(*scene, scene->grid->all_blocks());
  ASSERT_FALSE(first.failure.has_value());
  ASSERT_FALSE(second.failure.has_value());
  EXPECT_TRUE(ToFieldWords(first.fields) == ToFieldWords(second.fields));
  EXPECT_EQ(first.lengthened_distance_count, second.lengthened_distance_count);
  EXPECT_EQ(first.surface_tension_step_limit, second.surface_tension_step_limit);
}

// A range of some blocks: the cells of the range, the face pieces of its blocks, the count and the limit over them are
// the CPU's.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(FindLiquidSurface, OnGpuRangeOfSomeBlocks_MatchesCpu) {
  for (const SurfaceCase& surface_case : BuildSurfaceCases()) {
    const std::unique_ptr<SurfaceScene> cpu_scene = BuildScene(RunOn::kCpu, surface_case);
    const std::unique_ptr<SurfaceScene> gpu_scene = BuildScene(RunOn::kGpu, surface_case);
    ASSERT_NE(cpu_scene, nullptr) << surface_case.name;
    ASSERT_NE(gpu_scene, nullptr) << surface_case.name;
    const std::uint32_t block_count = cpu_scene->grid->counts().cell_blocks;
    ASSERT_GE(block_count, 3U) << surface_case.name;
    const grid::CellBlockRange blocks = {.first_block = 1, .block_count = block_count / 2};
    const CallResult cpu = ApplyToScene(*cpu_scene, blocks);
    const CallResult gpu = ApplyToScene(*gpu_scene, blocks);
    ASSERT_FALSE(cpu.failure.has_value()) << surface_case.name;
    ASSERT_FALSE(gpu.failure.has_value()) << surface_case.name;
    CheckSamePhases(surface_case.name + " range", cpu, gpu);
    if (surface_case.has_raised_shares) {
      EXPECT_GT(cpu.lengthened_distance_count, 0U) << surface_case.name;
      EXPECT_GT(gpu.lengthened_distance_count, 0U) << surface_case.name;
    }
  }
}

// The cases that fail, each in another pass: a thin sheet that splits cells (pass 1), a solid velocity that is not
// finite (pass 2), no surface direction (pass 5) and a step longer than the limit. Passes 3 and 4 are not reached: each
// error of pass 3 (a corner or centre distance that is not finite) is an error of pass 1 on the same input, and each
// error of pass 4 (a corner distance that is not finite, a kOutsidePiece) is an error of pass 2, so with the passes 1
// and 2 succeeding no input fails pass 3 or 4; the failure writers of those passes are run by the CPU test
// NotFiniteCorner_EveryPassNamesItsFirstItem and compiled here. Many items fail in each case, so the GPU
// reports the CPU's failure, the first item of the first failing pass, whichever thread finishes last. Run several
// times: with a key that does not order the places, which thread wins would vary.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(FindLiquidSurface, OnGpuFailure_ReportsTheCpuFailure) {
  for (const SurfaceCase& surface_case : BuildFailingSurfaceCases()) {
    const std::unique_ptr<SurfaceScene> cpu_scene = BuildScene(RunOn::kCpu, surface_case);
    const std::unique_ptr<SurfaceScene> gpu_scene = BuildScene(RunOn::kGpu, surface_case);
    ASSERT_NE(cpu_scene, nullptr) << surface_case.name;
    ASSERT_NE(gpu_scene, nullptr) << surface_case.name;
    const CallResult cpu = ApplyToScene(*cpu_scene, cpu_scene->grid->all_blocks());
    ASSERT_TRUE(cpu.failure.has_value()) << surface_case.name;
    for (int run = 0; run < 5; ++run) {
      const CallResult gpu = ApplyToScene(*gpu_scene, gpu_scene->grid->all_blocks());
      ASSERT_TRUE(gpu.failure.has_value()) << surface_case.name;
      EXPECT_EQ(ToFieldWords(*gpu.failure), ToFieldWords(*cpu.failure)) << surface_case.name;
    }
  }
}

// Both reductions on known values, over thread blocks of 256 threads (kThreadBlockSize).
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(FindLiquidSurface, BlockReductions_AreExactOverAllThreads) {
  constexpr std::uint32_t kThreadBlockCount = 5;
  constexpr std::uint64_t kSumOfThreadIndices = 32'640;  // 0 + 1 + ... + 255.
  constexpr std::uint64_t kNoValue = std::numeric_limits<std::uint64_t>::max();
  constexpr std::uint64_t kLoneValue = 12'345;
  auto total = BuildBuffer<std::uint64_t>(RunOn::kGpu, 1);
  auto smallest = BuildBuffer<std::uint64_t>(RunOn::kGpu, 1);
  ASSERT_TRUE(total.has_value());
  ASSERT_TRUE(smallest.has_value());
  const std::array<std::uint64_t, 1> zero = {0};
  const std::array<std::uint64_t, 1> no_value = {kNoValue};
  ASSERT_TRUE(WriteBuffer<std::uint64_t>(std::span<const std::uint64_t>(zero), *total).has_value());
  ASSERT_TRUE(WriteBuffer<std::uint64_t>(std::span<const std::uint64_t>(no_value), *smallest).has_value());

  ASSERT_EQ(ApplyBlockSumToThreadIndicesOnGpu(kThreadBlockCount, total->data()), RunOnCallStatus::kDone);
  std::array<std::uint64_t, 1> read = {};
  ASSERT_TRUE(ReadBuffer<std::uint64_t>(*total, std::span<std::uint64_t>(read)).has_value());
  EXPECT_EQ(read[0], kThreadBlockCount * kSumOfThreadIndices);

  // The smallest value sits in the last warp of the last thread block, and every other thread offers no value.
  ASSERT_EQ(
      ApplyBlockMinimumOfLoneValueOnGpu(kThreadBlockCount, kThreadBlockCount - 1, 255, kLoneValue, smallest->data()),
      RunOnCallStatus::kDone
  );
  ASSERT_TRUE(ReadBuffer<std::uint64_t>(*smallest, std::span<std::uint64_t>(read)).has_value());
  EXPECT_EQ(read[0], kLoneValue);

  // Another place for it: thread 37 (warp 1) of thread block 0, with a smaller value than before.
  ASSERT_EQ(
      ApplyBlockMinimumOfLoneValueOnGpu(kThreadBlockCount, 0, 37, kLoneValue - 1, smallest->data()),
      RunOnCallStatus::kDone
  );
  ASSERT_TRUE(ReadBuffer<std::uint64_t>(*smallest, std::span<std::uint64_t>(read)).has_value());
  EXPECT_EQ(read[0], kLoneValue - 1);
}

TEST(FindLiquidSurface, StackOfTheGpuFunctions_IsWrittenToTheNotes) {
  std::uint64_t largest_bytes = 0;
  ASSERT_EQ(ReadLiquidSurfaceStackOnGpu(&largest_bytes), RunOnCallStatus::kDone);
  std::cout << "FindLiquidSurface: the GPU function that keeps the most local memory keeps " << largest_bytes
            << " bytes per thread\n";
  WriteResultNote(
      "FindLiquidSurface on the GPU: the most local memory per thread of its GPU functions is "
      + std::to_string(largest_bytes) + " bytes; the driver's default stack is 1024"
  );
  EXPECT_LE(largest_bytes, kLiquidSurfaceStackBytes);
}

}  // namespace
}  // namespace fluidity::pressure
