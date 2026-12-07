// Needs a CUDA GPU: label gpu. Built in the CUDA container, run only on the owner's machine with a GPU.
//
// Runs ComputeVolumeCorrectionRate on the GPU for the cases of pressure/testing/volume_correction_scenes.h and compares
// each call with the CPU's on the same scene: the added volume rate of every cell place. The GPU runs the same steps as
// the CPU with contraction off, labels the blobs by the smallest cell place of each, decides which blobs are sealed
// with an atomic maximum of an integer flag, and adds the run partials of the 64 bisections in the order the steps fix,
// so the two are the same bytes unless a value is NaN or comes from the logarithm of a ratio: math::Log is the GPU's
// own function there and may differ from the CPU's in the last bits (base/scalar_math.h). The comparison therefore
// allows 1e-12 of the array's largest magnitude, and 1e-300 m3/s more; the bisections only move on the sign of a total,
// and a total within the rounding of 0 is the one case where a last-bit difference of a rate could change a step, which
// moves the shift of a blob by about ulp(lambda), a relative size of the shift, not of the spread of the rates. A case
// in which nothing is added would match any GPU half that writes nothing, so every case that succeeds must add
// something. The cases that say so hold a sealed blob across eight cell blocks (eight runs of one blob), a blob whose
// cells lie in more than one thread block of the launch over the cell places, and a sealed blob beside one that has an
// air end: a sum that did not follow the runs, or a flag that was lost, gives other rates. The results of every GPU run
// go to WriteResultDigest, so a repeat run shows that the GPU wrote the same bytes twice. A failing call must give the
// CPU's failure, whichever thread finds its item last.

#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cmath>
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
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/testing/volume_correction_scenes.h"
#include "fluidity/pressure/volume_correction_gpu.h"

namespace fluidity::pressure {
namespace {

// What one call gave on one processor: the failure, or the added volume rate of every cell place.
struct CallResult {
  std::optional<PressureFailure> failure;
  std::vector<double> rates;
};

CallResult ReadCallResult(
    const std::expected<void, PressureFailure>& called,
    const std::expected<std::vector<double>, PressureFailure>& rates
) {
  CallResult result;
  if (!called.has_value()) {
    result.failure = called.error();
    return result;
  }
  EXPECT_TRUE(rates.has_value());
  if (rates.has_value()) {
    result.rates = *rates;
  }
  return result;
}

CallResult ComputeOnCpu(VolumeScene& scene) {
  const std::expected<void, PressureFailure> called = ComputeVolumeRatesInScene(scene);
  return ReadCallResult(called, ReadAddedRates(scene));
}

CallResult ComputeOnGpu(VolumeGpuScene& gpu_scene) {
  const std::expected<void, PressureFailure> called = ComputeVolumeRatesInGpuScene(gpu_scene);
  return ReadCallResult(called, ReadAddedRates(gpu_scene));
}

// Checks that two failures are the same: every field exactly, the magnitude by its bits or both NaN.
void CheckSameFailure(const std::string& where, const PressureFailure& cpu, const PressureFailure& gpu) {
  EXPECT_EQ(cpu.error, gpu.error) << where;
  EXPECT_EQ(cpu.cell_index.value, gpu.cell_index.value) << where;
  EXPECT_EQ(cpu.face_piece_index.value, gpu.face_piece_index.value) << where;
  EXPECT_TRUE(CheckSameBitsOrBothNaN(cpu.magnitude, gpu.magnitude)) << where;
  EXPECT_TRUE(CheckSameBitsOrBothNaN(cpu.limit, gpu.limit)) << where;
}

// Checks that two results are the same: the failure, or every rate within the tolerance of the log of a ratio.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
void CheckSameResults(const std::string& where, const CallResult& cpu, const CallResult& gpu) {
  ASSERT_EQ(cpu.failure.has_value(), gpu.failure.has_value()) << where;
  if (cpu.failure.has_value() && gpu.failure.has_value()) {
    CheckSameFailure(where, *cpu.failure, *gpu.failure);
    return;
  }
  ASSERT_EQ(cpu.rates.size(), gpu.rates.size()) << where;
  double scale = 0.0;
  for (const double rate : cpu.rates) {
    scale = std::max(scale, std::abs(rate));
  }
  for (std::size_t place = 0; place < cpu.rates.size(); ++place) {
    EXPECT_TRUE(CheckWithinTolerance(
        cpu.rates[place],
        gpu.rates[place],
        {.absolute_floor = (1e-12 * scale) + 1e-300, .relative_term = 0}
    )) << where
       << ": cell place " << place;
  }
}

// The words of a result, for the digest.
std::vector<std::uint64_t> ToResultWords(const CallResult& result) {
  std::vector<std::uint64_t> words;
  words.reserve(result.rates.size());
  for (const double rate : result.rates) {
    words.push_back(std::bit_cast<std::uint64_t>(rate));
  }
  return words;
}

// Whether the call added something to any cell place.
bool ComputeHasMoved(const VolumeScene& scene, const CallResult& result) {
  for (std::size_t place = 0; place < result.rates.size(); ++place) {
    if (result.rates[place] != scene.starting_added_volume_rate[place]) {
      return true;
    }
  }
  return false;
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ComputeVolumeCorrectionRate, OnGpu_MatchesCpu) {
  for (const VolumeCase& volume_case : BuildVolumeCases()) {
    const std::unique_ptr<VolumeScene> cpu_scene = BuildVolumeScene(volume_case);
    ASSERT_NE(cpu_scene, nullptr) << volume_case.name;
    std::expected<std::unique_ptr<VolumeGpuScene>, PressureFailure> gpu_scene = BuildVolumeGpuScene(*cpu_scene);
    ASSERT_TRUE(gpu_scene.has_value()) << volume_case.name;
    const CallResult cpu = ComputeOnCpu(*cpu_scene);
    const CallResult gpu = ComputeOnGpu(**gpu_scene);
    ASSERT_FALSE(cpu.failure.has_value()) << volume_case.name;
    ASSERT_FALSE(gpu.failure.has_value()) << volume_case.name;
    CheckSameResults(volume_case.name, cpu, gpu);
    // A case in which nothing is added would match any GPU half that writes nothing.
    EXPECT_TRUE(ComputeHasMoved(*cpu_scene, cpu)) << volume_case.name;
    const std::vector<std::uint64_t> words = ToResultWords(gpu);
    WriteResultDigest(
        "ComputeVolumeCorrectionRate on the GPU, " + volume_case.name,
        std::span<const std::uint64_t>(words)
    );
  }
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ComputeVolumeCorrectionRate, OnGpuTwice_SameFields) {
  const std::vector<VolumeCase> cases = BuildVolumeCases();
  ASSERT_FALSE(cases.empty());
  for (const VolumeCase& volume_case : cases) {
    const std::unique_ptr<VolumeScene> cpu_scene = BuildVolumeScene(volume_case);
    ASSERT_NE(cpu_scene, nullptr) << volume_case.name;
    std::expected<std::unique_ptr<VolumeGpuScene>, PressureFailure> gpu_scene = BuildVolumeGpuScene(*cpu_scene);
    ASSERT_TRUE(gpu_scene.has_value()) << volume_case.name;
    const CallResult first = ComputeOnGpu(**gpu_scene);
    ASSERT_TRUE(ApplyStartingRates(**gpu_scene).has_value()) << volume_case.name;
    const CallResult second = ComputeOnGpu(**gpu_scene);
    ASSERT_FALSE(first.failure.has_value()) << volume_case.name;
    ASSERT_FALSE(second.failure.has_value()) << volume_case.name;
    EXPECT_EQ(ToResultWords(first), ToResultWords(second)) << volume_case.name;
  }
}

// The cases that fail: the call reports the CPU's failure, the first failing item, whichever thread finishes last. Run
// several times: with a key that does not order the items, which thread wins would vary.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ComputeVolumeCorrectionRate, OnGpuFailure_ReportsTheCpuFailure) {
  for (const VolumeCase& volume_case : BuildFailingVolumeCases()) {
    const std::unique_ptr<VolumeScene> cpu_scene = BuildVolumeScene(volume_case);
    ASSERT_NE(cpu_scene, nullptr) << volume_case.name;
    std::expected<std::unique_ptr<VolumeGpuScene>, PressureFailure> gpu_scene = BuildVolumeGpuScene(*cpu_scene);
    ASSERT_TRUE(gpu_scene.has_value()) << volume_case.name;
    const CallResult cpu = ComputeOnCpu(*cpu_scene);
    ASSERT_TRUE(cpu.failure.has_value()) << volume_case.name;
    for (int run = 0; run < 5; ++run) {
      ASSERT_TRUE(ApplyStartingRates(**gpu_scene).has_value()) << volume_case.name;
      const CallResult gpu = ComputeOnGpu(**gpu_scene);
      ASSERT_TRUE(gpu.failure.has_value()) << volume_case.name << ", run " << run;
      CheckSameFailure(volume_case.name + ", run " + std::to_string(run), *cpu.failure, *gpu.failure);
    }
  }
}

TEST(ComputeVolumeCorrectionRate, StackOfTheGpuFunctions_IsWrittenToTheNotes) {
  std::uint64_t largest_bytes = 0;
  ASSERT_EQ(ReadVolumeCorrectionStackOnGpu(&largest_bytes), RunOnCallStatus::kDone);
  std::cout << "ComputeVolumeCorrectionRate: the GPU function that keeps the most local memory keeps " << largest_bytes
            << " bytes per thread\n";
  WriteResultNote(
      "ComputeVolumeCorrectionRate on the GPU: the most local memory per thread of its GPU functions is "
      + std::to_string(largest_bytes) + " bytes; the driver's default stack is 1024"
  );
  EXPECT_LE(largest_bytes, kVolumeCorrectionStackBytes);
}

}  // namespace
}  // namespace fluidity::pressure
