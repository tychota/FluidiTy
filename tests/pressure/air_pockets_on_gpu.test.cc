// Needs a CUDA GPU: label gpu. Built in the CUDA container, run only on the owner's machine with a GPU.
//
// Runs FindAirPockets on the GPU for the cases of pressure/testing/air_pockets_scenes.h and compares each step with the
// CPU's on the same scene, to the bit: the pocket of every cell, the pockets field by field (the class, the volumes,
// the gas and the pressures), the history of the gas and the step limit. The GPU runs the same steps as the CPU with
// contraction off, numbers the pockets by the smallest cell place of each and adds the volumes in the order the steps
// fix, so the two are the same bytes unless a value is NaN. A case in which nothing is found would match any GPU half
// that writes nothing, so every case that succeeds must hold a pocket. The cases that say so hold a pocket whose cells
// lie in more than one thread block of the launch over the cell places, and more pockets than one thread block of the
// launch over the pockets holds: a numbering that kept the pockets of one thread block, or lost their order across
// thread blocks, gives other indexes. The labels of the chain cases need several passes, so the stop on a pass that
// changes nothing is also exercised. The results of every GPU run go to WriteResultDigest, so a repeat run shows that
// the GPU wrote the same bytes twice. A failing call must give the CPU's failure, whichever thread finds its item last.

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <expected>
#include <iostream>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "fluidity/base/run_on_call.h"
#include "fluidity/base/testing/base_support.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/pressure/air_pockets.h"
#include "fluidity/pressure/air_pockets_gpu.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/testing/air_pockets_scenes.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

// What one step gave on one processor: the failure, or everything a step returns.
struct StepResult {
  std::optional<PressureFailure> failure;
  std::vector<std::uint32_t> pocket_of_cell;
  std::vector<AirPocket> pockets;
  BlobHistory history;
  double step_limit = 0;
};

StepResult ReadStepResult(
    const std::expected<AirPockets, PressureFailure>& result,
    std::size_t cell_place_count,
    const std::string& where
) {
  StepResult step_result;
  if (!result.has_value()) {
    step_result.failure = result.error();
    return step_result;
  }
  const std::expected<std::vector<std::uint32_t>, PressureFailure> pockets =
      ReadPocketOfCells(*result->pocket_of_cell, cell_place_count);
  EXPECT_TRUE(pockets.has_value()) << where;
  if (pockets.has_value()) {
    step_result.pocket_of_cell = *pockets;
  }
  step_result.pockets.reserve(result->pockets.size());
  for (const AirPocket& pocket : result->pockets) {
    step_result.pockets.push_back(pocket);
  }
  step_result.history = result->history;
  step_result.step_limit = result->step_limit;
  return step_result;
}

// Checks that two results are equal: the failure by its field words, or the cells, the pockets word by word, the
// history and the step limit.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
void CheckSameResults(const std::string& where, const StepResult& cpu, const StepResult& gpu) {
  ASSERT_EQ(cpu.failure.has_value(), gpu.failure.has_value()) << where;
  if (cpu.failure.has_value() && gpu.failure.has_value()) {
    EXPECT_EQ(ToFieldWords(*gpu.failure), ToFieldWords(*cpu.failure)) << where;
    return;
  }
  EXPECT_EQ(cpu.pocket_of_cell, gpu.pocket_of_cell) << where;
  ASSERT_EQ(cpu.pockets.size(), gpu.pockets.size()) << where;
  for (std::size_t pocket = 0; pocket < cpu.pockets.size(); ++pocket) {
    EXPECT_EQ(ToFieldWords(cpu.pockets[pocket]), ToFieldWords(gpu.pockets[pocket])) << where << ": pocket " << pocket;
  }
  EXPECT_EQ(cpu.history.vented, gpu.history.vented) << where;
  EXPECT_EQ(cpu.history.too_small, gpu.history.too_small) << where;
  EXPECT_EQ(cpu.history.unmatched, gpu.history.unmatched) << where;
  EXPECT_EQ(cpu.history.next_blob_id, gpu.history.next_blob_id) << where;
  EXPECT_EQ(cpu.step_limit, gpu.step_limit) << where;
}

// The words of a result, for the digest: the cells, the pockets and the history.
std::vector<std::uint64_t> ToResultWords(const StepResult& result) {
  std::vector<std::uint64_t> words;
  words.reserve(result.pocket_of_cell.size());
  for (const std::uint32_t pocket_of_cell : result.pocket_of_cell) {
    words.push_back(pocket_of_cell);
  }
  for (const AirPocket& pocket : result.pockets) {
    for (const std::uint64_t word : ToFieldWords(pocket)) {
      words.push_back(word);
    }
  }
  words.push_back(result.history.next_blob_id);
  return words;
}

// Runs every step of a case on the CPU and on the GPU twin, in step, each with the history the step before left on its
// own processor, and calls `check` with the two results of each step. A step that fails ends the case.
template <typename Check>
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
void ApplyCaseOnBothProcessors(const AirCase& air_case, Check check) {
  const std::unique_ptr<AirScene> cpu_scene = BuildAirCaseScene(air_case);
  ASSERT_NE(cpu_scene, nullptr) << air_case.name;
  ApplyStep(*cpu_scene, air_case.steps.front());
  std::expected<std::unique_ptr<AirGpuScene>, PressureFailure> gpu_scene = BuildAirGpuScene(*cpu_scene);
  ASSERT_TRUE(gpu_scene.has_value()) << air_case.name;
  const std::size_t cell_place_count =
      std::size_t{cpu_scene->test_grid.grid.counts().cell_blocks} * grid::kCellPlacesPerBlock;
  std::optional<std::expected<AirPockets, PressureFailure>> cpu_committed;
  std::optional<std::expected<AirPockets, PressureFailure>> gpu_committed;
  for (std::size_t step = 0; step < air_case.steps.size(); ++step) {
    const AirStepSpec& spec = air_case.steps[step];
    ApplyStep(*cpu_scene, spec);
    ASSERT_TRUE(ApplySceneToGpuScene(*cpu_scene, **gpu_scene).has_value()) << air_case.name;
    if (spec.has_corrupt_history && step > 0) {
      const std::uint32_t place = ToCellPlace(*cpu_scene, {.x = 2, .y = 2, .z = 2});
      ASSERT_TRUE(WritePocketOfCell(ToCopiesOfStep(*cpu_scene, step - 1), place, 1000).has_value());
      ASSERT_TRUE(WritePocketOfCell(ToCopiesOfStep(**gpu_scene, step - 1), place, 1000).has_value());
    }
    const AirPockets* cpu_history =
        cpu_committed.has_value() && cpu_committed->has_value() ? &**cpu_committed : nullptr;
    const AirPockets* gpu_history =
        gpu_committed.has_value() && gpu_committed->has_value() ? &**gpu_committed : nullptr;
    const std::expected<AirPockets, PressureFailure> cpu_result =
        FindInScene(*cpu_scene, ToCopiesOfStep(*cpu_scene, step), cpu_history);
    const std::expected<AirPockets, PressureFailure> gpu_result =
        FindInGpuScene(**gpu_scene, ToCopiesOfStep(**gpu_scene, step), gpu_history);
    const std::string where = air_case.name + ", step " + std::to_string(step);
    const StepResult cpu = ReadStepResult(cpu_result, cell_place_count, where);
    const StepResult gpu = ReadStepResult(gpu_result, cell_place_count, where);
    check(where, cpu, gpu);
    if (!cpu_result.has_value()) {
      return;
    }
    cpu_committed = cpu_result;
    gpu_committed = gpu_result;
  }
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(FindAirPockets, OnGpu_MatchesCpu) {
  for (const AirCase& air_case : BuildAirCases()) {
    ApplyCaseOnBothProcessors(air_case, [](const std::string& where, const StepResult& cpu, const StepResult& gpu) {
      ASSERT_FALSE(cpu.failure.has_value()) << where;
      ASSERT_FALSE(gpu.failure.has_value()) << where;
      CheckSameResults(where, cpu, gpu);
      // A case in which nothing is found would match any GPU half that writes nothing.
      EXPECT_FALSE(cpu.pockets.empty()) << where;
      const std::vector<std::uint64_t> words = ToResultWords(gpu);
      WriteResultDigest("FindAirPockets on the GPU, " + where, std::span<const std::uint64_t>(words));
    });
  }
}

TEST(FindAirPockets, OnGpuTwice_SameFields) {
  const std::vector<AirCase> cases = BuildAirCases();
  ASSERT_FALSE(cases.empty());
  const AirCase& air_case = cases.front();
  const std::unique_ptr<AirScene> cpu_scene = BuildAirCaseScene(air_case);
  ASSERT_NE(cpu_scene, nullptr);
  ApplyStep(*cpu_scene, air_case.steps.front());
  std::expected<std::unique_ptr<AirGpuScene>, PressureFailure> gpu_scene = BuildAirGpuScene(*cpu_scene);
  ASSERT_TRUE(gpu_scene.has_value());
  const std::size_t cell_place_count =
      std::size_t{cpu_scene->test_grid.grid.counts().cell_blocks} * grid::kCellPlacesPerBlock;
  const std::expected<AirPockets, PressureFailure> first = FindInGpuScene(**gpu_scene, (*gpu_scene)->first_copies);
  const StepResult first_result = ReadStepResult(first, cell_place_count, "first run");
  const std::expected<AirPockets, PressureFailure> second = FindInGpuScene(**gpu_scene, (*gpu_scene)->second_copies);
  const StepResult second_result = ReadStepResult(second, cell_place_count, "second run");
  ASSERT_FALSE(first_result.failure.has_value());
  ASSERT_FALSE(second_result.failure.has_value());
  EXPECT_FALSE(first_result.pockets.empty());
  EXPECT_EQ(ToResultWords(first_result), ToResultWords(second_result));
}

// The cases that fail: the call reports the CPU's failure, the first failing item, whichever thread finishes last. Run
// several times: with a key that does not order the items, which thread wins would vary.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(FindAirPockets, OnGpuFailure_ReportsTheCpuFailure) {
  for (const AirCase& air_case : BuildFailingAirCases()) {
    for (int run = 0; run < 5; ++run) {
      ApplyCaseOnBothProcessors(air_case, [](const std::string& where, const StepResult& cpu, const StepResult& gpu) {
        if (cpu.failure.has_value()) {
          ASSERT_TRUE(gpu.failure.has_value()) << where;
          EXPECT_EQ(ToFieldWords(*gpu.failure), ToFieldWords(*cpu.failure)) << where;
        } else {
          CheckSameResults(where, cpu, gpu);
        }
      });
    }
  }
}

TEST(FindAirPockets, StackOfTheGpuFunctions_IsWrittenToTheNotes) {
  std::uint64_t largest_bytes = 0;
  ASSERT_EQ(ReadAirPocketStackOnGpu(&largest_bytes), RunOnCallStatus::kDone);
  std::cout << "FindAirPockets: the GPU function that keeps the most local memory keeps " << largest_bytes
            << " bytes per thread\n";
  WriteResultNote(
      "FindAirPockets on the GPU: the most local memory per thread of its GPU functions is "
      + std::to_string(largest_bytes) + " bytes; the driver's default stack is 1024"
  );
  EXPECT_LE(largest_bytes, kAirPocketStackBytes);
}

}  // namespace
}  // namespace fluidity::pressure
