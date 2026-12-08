#include "fluidity/pressure/volume_correction.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "fluidity/base/run_on.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/testing/air_pockets_scenes.h"
#include "fluidity/pressure/testing/pressure_scenes.h"
#include "fluidity/pressure/testing/volume_correction_scenes.h"
#include "fluidity/pressure/volume_correction_steps.h"

namespace fluidity::pressure {
namespace {

// The correction time of every case, in s.
constexpr double kDuration = 0.5;

// The cells of the 4 x 4 x 4 box of the cases of one block.
const CellBox kWholeBox = {.x_low = 0, .x_high = 3, .y_low = 0, .y_high = 3, .z_low = 0, .z_high = 3};

// Finds the case named `name`, which every test needs.
VolumeCase FindCase(const std::vector<VolumeCase>& cases, const std::string& name) {
  for (const VolumeCase& volume_case : cases) {
    if (volume_case.name == name) {
      return volume_case;
    }
  }
  ADD_FAILURE() << "no case named " << name;
  return {};
}

// Builds the scene of the case named `name`.
std::unique_ptr<VolumeScene> BuildNamedScene(const std::string& name) {
  const VolumeCase volume_case = FindCase(BuildVolumeCases(), name);
  std::unique_ptr<VolumeScene> scene = BuildVolumeScene(volume_case);
  EXPECT_NE(scene, nullptr) << name;
  return scene;
}

// The rates the call added to every cell place: the added volume rate after the call less the starting one.
std::vector<double> ReadAddedByCall(const VolumeScene& scene) {
  const std::expected<std::vector<double>, PressureFailure> rates = ReadAddedRates(scene);
  EXPECT_TRUE(rates.has_value());
  std::vector<double> added(scene.starting_added_volume_rate.size(), 0.0);
  if (rates.has_value()) {
    for (std::size_t place = 0; place < added.size(); ++place) {
      added[place] = (*rates)[place] - scene.starting_added_volume_rate[place];
    }
  }
  return added;
}

// The raw rate of the cell at `place`, in 1/s, from the ratios of the scene.
double ComputeRawRateOfPlace(const VolumeScene& scene, std::uint32_t place) {
  return (std::log(scene.target_volume_ratio.data()[place]) - std::log(scene.sensed_volume_ratio.data()[place]))
      / kDuration;
}

// The cell places of the box `low` to `high`, ends included, in ascending place.
std::vector<std::uint32_t> FindPlacesOfBox(const VolumeScene& scene, const CellBox& box) {
  std::vector<std::uint32_t> places;
  for (int z_coord = box.z_low; z_coord <= box.z_high; ++z_coord) {
    for (int y_coord = box.y_low; y_coord <= box.y_high; ++y_coord) {
      for (int x_coord = box.x_low; x_coord <= box.x_high; ++x_coord) {
        places.push_back(ToVolumeCellPlace(scene, {.x = x_coord, .y = y_coord, .z = z_coord}));
      }
    }
  }
  std::ranges::sort(places);
  return places;
}

// Checks that the cells at `places` added rates that sum to 0 to within 1e-12 of the sum of their magnitudes.
void CheckSumsToZero(const std::vector<double>& added, const std::vector<std::uint32_t>& places) {
  double sum = 0.0;
  double magnitude_sum = 0.0;
  for (const std::uint32_t place : places) {
    sum += added[place];
    magnitude_sum += std::abs(added[place]);
  }
  EXPECT_GT(magnitude_sum, 0.0);
  EXPECT_LE(std::abs(sum), 1e-12 * magnitude_sum);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ComputeVolumeCorrectionRate, OneCell_IsLogRatioOverDuration) {
  std::unique_ptr<VolumeScene> scene = BuildNamedScene("OneCellBesideAir");
  ASSERT_NE(scene, nullptr);
  const std::uint32_t place = ToVolumeCellPlace(*scene, {.x = 1, .y = 1, .z = 1});
  ASSERT_TRUE(ComputeVolumeRatesInScene(*scene).has_value());
  const std::vector<double> added = ReadAddedByCall(*scene);
  const double expected_rate = -std::log(1.01) / kDuration;
  EXPECT_NEAR(added[place], kVolumeCellVolume * expected_rate, 1e-15);
  EXPECT_LT(added[place], 0.0);
  // The cell is the only one that holds liquid: the air cells keep their rate.
  for (std::size_t other = 0; other < added.size(); ++other) {
    if (other != place) {
      EXPECT_EQ(added[other], 0.0) << other;
    }
  }
}

TEST(ComputeVolumeCorrectionRate, OneCellAboveTheLimit_IsClamped) {
  std::unique_ptr<VolumeScene> scene = BuildNamedScene("OneCellBesideAir");
  ASSERT_NE(scene, nullptr);
  scene->settings.max_rate = 0.01;
  const std::uint32_t place = ToVolumeCellPlace(*scene, {.x = 1, .y = 1, .z = 1});
  ASSERT_TRUE(ComputeVolumeRatesInScene(*scene).has_value());
  const std::vector<double> added = ReadAddedByCall(*scene);
  // The raw rate is -0.0199 1/s: the clamped rate is the limit exactly.
  EXPECT_NEAR(added[place], kVolumeCellVolume * -0.01, 1e-18);
}

TEST(ComputeVolumeCorrectionRate, SealedBlob_SumsToZero) {
  std::unique_ptr<VolumeScene> scene = BuildNamedScene("SealedBoxTwoLayers");
  ASSERT_NE(scene, nullptr);
  ASSERT_TRUE(ComputeVolumeRatesInScene(*scene).has_value());
  const std::vector<double> added = ReadAddedByCall(*scene);
  const std::vector<std::uint32_t> all_places =
      FindPlacesOfBox(*scene, {.x_low = 0, .x_high = 3, .y_low = 0, .y_high = 3, .z_low = 0, .z_high = 3});
  CheckSumsToZero(added, all_places);
  // 32 cells at raw rate -ln(1.01) / 0.5 and 32 at 0: the shift is half of the lower rate, so the lower cells lose and
  // the upper cells gain the same volume.
  const double lower_rate = -std::log(1.01) / kDuration;
  const std::uint32_t low_place = ToVolumeCellPlace(*scene, {.x = 2, .y = 1, .z = 0});
  const std::uint32_t high_place = ToVolumeCellPlace(*scene, {.x = 2, .y = 1, .z = 3});
  EXPECT_NEAR(added[low_place], kVolumeCellVolume * (0.5 * lower_rate), 1e-15);
  EXPECT_NEAR(added[high_place], kVolumeCellVolume * (-0.5 * lower_rate), 1e-15);
}

TEST(ComputeVolumeCorrectionRate, SealedBlobOfVariedRates_SumsToZero) {
  std::unique_ptr<VolumeScene> scene = BuildNamedScene("SealedBox");
  ASSERT_NE(scene, nullptr);
  ASSERT_TRUE(ComputeVolumeRatesInScene(*scene).has_value());
  const std::vector<double> added = ReadAddedByCall(*scene);
  CheckSumsToZero(
      added,
      FindPlacesOfBox(*scene, {.x_low = 0, .x_high = 3, .y_low = 0, .y_high = 3, .z_low = 0, .z_high = 3})
  );
}

TEST(ComputeVolumeCorrectionRate, SealedBlobAtTheLimit_SumsToZero) {
  std::unique_ptr<VolumeScene> scene = BuildNamedScene("SealedBoxClamped");
  ASSERT_NE(scene, nullptr);
  ASSERT_TRUE(ComputeVolumeRatesInScene(*scene).has_value());
  const std::vector<double> added = ReadAddedByCall(*scene);
  CheckSumsToZero(added, FindPlacesOfBox(*scene, kWholeBox));
}

TEST(ComputeVolumeCorrectionRate, SealedBlobAtTheLimit_HoldsTheExtremeCellsAtTheLimit) {
  std::unique_ptr<VolumeScene> scene = BuildNamedScene("SealedBoxClamped");
  ASSERT_NE(scene, nullptr);
  ASSERT_TRUE(ComputeVolumeRatesInScene(*scene).has_value());
  const std::vector<double> added = ReadAddedByCall(*scene);
  const double limit = kVolumeCellVolume * scene->settings.max_rate;
  std::size_t cells_at_limit = 0;
  for (const std::uint32_t place : FindPlacesOfBox(*scene, kWholeBox)) {
    EXPECT_LE(std::abs(added[place]), limit) << place;
    cells_at_limit += std::abs(added[place]) == limit ? 1U : 0U;
  }
  // The raw rates spread over 0.04 1/s and the limit is 0.01 1/s: the extreme cells are held at the limit.
  EXPECT_GT(cells_at_limit, 0U);
}

TEST(ComputeVolumeCorrectionRate, SealedColumnOfEightBlocks_SumsToZero) {
  std::unique_ptr<VolumeScene> scene = BuildNamedScene("SealedColumnOfEightBlocks");
  ASSERT_NE(scene, nullptr);
  ASSERT_TRUE(ComputeVolumeRatesInScene(*scene).has_value());
  const std::vector<double> added = ReadAddedByCall(*scene);
  CheckSumsToZero(
      added,
      FindPlacesOfBox(*scene, {.x_low = 0, .x_high = 3, .y_low = 0, .y_high = 3, .z_low = 0, .z_high = 31})
  );
}

TEST(ComputeVolumeCorrectionRate, TwoSealedBlobs_SumToZeroEach) {
  std::unique_ptr<VolumeScene> scene = BuildNamedScene("TwoSealedBoxes");
  ASSERT_NE(scene, nullptr);
  ASSERT_TRUE(ComputeVolumeRatesInScene(*scene).has_value());
  const std::vector<double> added = ReadAddedByCall(*scene);
  CheckSumsToZero(
      added,
      FindPlacesOfBox(*scene, {.x_low = 0, .x_high = 2, .y_low = 0, .y_high = 3, .z_low = 0, .z_high = 3})
  );
  CheckSumsToZero(
      added,
      FindPlacesOfBox(*scene, {.x_low = 5, .x_high = 7, .y_low = 0, .y_high = 3, .z_low = 0, .z_high = 3})
  );
  // The solid cells between the boxes are in no blob: nothing is added there.
  for (const std::uint32_t place :
       FindPlacesOfBox(*scene, {.x_low = 3, .x_high = 4, .y_low = 0, .y_high = 3, .z_low = 0, .z_high = 3})) {
    EXPECT_EQ(added[place], 0.0) << place;
  }
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ComputeVolumeCorrectionRate, SealedBlobBesideOpenBlob_ShiftsOnlyTheSealedOne) {
  std::unique_ptr<VolumeScene> scene = BuildNamedScene("SealedBesideOpenBox");
  ASSERT_NE(scene, nullptr);
  ASSERT_TRUE(ComputeVolumeRatesInScene(*scene).has_value());
  const std::vector<double> added = ReadAddedByCall(*scene);
  CheckSumsToZero(
      added,
      FindPlacesOfBox(*scene, {.x_low = 0, .x_high = 2, .y_low = 0, .y_high = 2, .z_low = 0, .z_high = 2})
  );
  // The box beside the air cells has an air end: each of its cells adds its own clamped rate, and the sum is not 0.
  double open_sum = 0.0;
  for (const std::uint32_t place :
       FindPlacesOfBox(*scene, {.x_low = 5, .x_high = 7, .y_low = 0, .y_high = 2, .z_low = 0, .z_high = 2})) {
    const double expected_rate = std::clamp(ComputeRawRateOfPlace(*scene, place), -10.0, 10.0);
    EXPECT_NEAR(added[place], kVolumeCellVolume * expected_rate, 1e-18) << place;
    open_sum += added[place];
  }
  EXPECT_GT(std::abs(open_sum), 1e-9);
}

TEST(ComputeVolumeCorrectionRate, BoxOpenAtTheEdge_AddsEachCellsOwnRate) {
  std::unique_ptr<VolumeScene> scene = BuildNamedScene("OpenBoxAtTheEdge");
  ASSERT_NE(scene, nullptr);
  ASSERT_TRUE(ComputeVolumeRatesInScene(*scene).has_value());
  const std::vector<double> added = ReadAddedByCall(*scene);
  const std::vector<std::uint32_t> places =
      FindPlacesOfBox(*scene, {.x_low = 0, .x_high = 3, .y_low = 0, .y_high = 3, .z_low = 0, .z_high = 3});
  for (const std::uint32_t place : places) {
    const double expected_rate = std::clamp(ComputeRawRateOfPlace(*scene, place), -10.0, 10.0);
    EXPECT_NEAR(added[place], kVolumeCellVolume * expected_rate, 1e-18) << place;
  }
}

TEST(ComputeVolumeCorrectionRate, SealedCellAlone_ShiftsToZeroRate) {
  // A sealed blob of one cell cannot change its volume: its rate is 0 whatever its ratios.
  VolumeCase volume_case;
  volume_case.name = "OneSealedCell";
  volume_case.liquid_boxes = {{.x_low = 1, .x_high = 1, .y_low = 1, .y_high = 1, .z_low = 1, .z_high = 1}};
  volume_case.ratios = VolumeRatios::kTwoLayers;
  std::unique_ptr<VolumeScene> scene = BuildVolumeScene(volume_case);
  ASSERT_NE(scene, nullptr);
  ASSERT_TRUE(ComputeVolumeRatesInScene(*scene).has_value());
  const std::vector<double> added = ReadAddedByCall(*scene);
  for (const double rate : added) {
    EXPECT_EQ(rate, 0.0);
  }
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ComputeVolumeCorrectionRate, TwoCalls_GiveTheSameBits) {
  std::unique_ptr<VolumeScene> scene = BuildNamedScene("SealedColumnOfEightBlocks");
  ASSERT_NE(scene, nullptr);
  ASSERT_TRUE(ComputeVolumeRatesInScene(*scene).has_value());
  const std::expected<std::vector<double>, PressureFailure> first = ReadAddedRates(*scene);
  ApplyStartingRates(*scene);
  ASSERT_TRUE(ComputeVolumeRatesInScene(*scene).has_value());
  const std::expected<std::vector<double>, PressureFailure> second = ReadAddedRates(*scene);
  ASSERT_TRUE(first.has_value());
  ASSERT_TRUE(second.has_value());
  ASSERT_EQ(first->size(), second->size());
  for (std::size_t place = 0; place < first->size(); ++place) {
    EXPECT_EQ(std::bit_cast<std::uint64_t>((*first)[place]), std::bit_cast<std::uint64_t>((*second)[place])) << place;
  }
}

TEST(ComputeVolumeCorrectionRate, StaleGeometry_IsWrongStageOrder) {
  std::unique_ptr<VolumeScene> scene = BuildNamedScene("SealedBox");
  ASSERT_NE(scene, nullptr);
  // The kept mark is another try's: the geometry arrays were rewritten, or never written, for this try.
  scene->snapshot_arrays.stored->arrays_step_try = kVolumeStepTry + 1;
  const std::expected<void, PressureFailure> result = ComputeVolumeRatesInScene(*scene);
  ASSERT_FALSE(result.has_value());
  EXPECT_EQ(result.error().error, PressureError::kWrongStageOrder);
  // Nothing was written.
  const std::expected<std::vector<double>, PressureFailure> rates = ReadAddedRates(*scene);
  ASSERT_TRUE(rates.has_value());
  EXPECT_EQ(*rates, scene->starting_added_volume_rate);
}

TEST(ComputeVolumeCorrectionRate, GeometryOfTryZero_IsWrongStageOrder) {
  std::unique_ptr<VolumeScene> scene = BuildNamedScene("SealedBox");
  ASSERT_NE(scene, nullptr);
  scene->snapshot_arrays.step_try = 0;
  scene->snapshot_arrays.stored->arrays_step_try = 0;
  const std::expected<void, PressureFailure> result = ComputeVolumeRatesInScene(*scene);
  ASSERT_FALSE(result.has_value());
  EXPECT_EQ(result.error().error, PressureError::kWrongStageOrder);
}

TEST(ComputeVolumeCorrectionRate, SettingsOutOfRange_IsBadInput) {
  std::unique_ptr<VolumeScene> scene = BuildNamedScene("SealedBox");
  ASSERT_NE(scene, nullptr);
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const auto bad_settings = std::to_array<VolumeCorrectionSettings>({
      {.correction_duration = 0.0, .max_rate = 1.0},
      {.correction_duration = -1.0, .max_rate = 1.0},
      {.correction_duration = nan, .max_rate = 1.0},
      {.correction_duration = std::numeric_limits<double>::infinity(), .max_rate = 1.0},
      {.correction_duration = 0.5, .max_rate = -1.0},
      {.correction_duration = 0.5, .max_rate = nan},
      {.correction_duration = 0.5, .max_rate = std::numeric_limits<double>::infinity()},
  });
  for (const VolumeCorrectionSettings& settings : bad_settings) {
    scene->settings = settings;
    const std::expected<void, PressureFailure> result = ComputeVolumeRatesInScene(*scene);
    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(result.error().error, PressureError::kBadInput);
  }
  const std::expected<std::vector<double>, PressureFailure> rates = ReadAddedRates(*scene);
  ASSERT_TRUE(rates.has_value());
  EXPECT_EQ(*rates, scene->starting_added_volume_rate);
}

TEST(ComputeVolumeCorrectionRate, RatioNotAboveZero_IsBadInputAtTheCell) {
  std::unique_ptr<VolumeScene> scene = BuildNamedScene("SealedBox");
  ASSERT_NE(scene, nullptr);
  const std::uint32_t place = ToVolumeCellPlace(*scene, {.x = 2, .y = 2, .z = 2});
  scene->target_volume_ratio.data()[place] = 0.0;
  const std::expected<void, PressureFailure> result = ComputeVolumeRatesInScene(*scene);
  ASSERT_FALSE(result.has_value());
  EXPECT_EQ(result.error().error, PressureError::kBadInput);
  EXPECT_EQ(result.error().cell_index.value, place);
  EXPECT_EQ(result.error().magnitude, 0.0);
}

TEST(ComputeVolumeCorrectionRate, TwoSensedRatiosNotFinite_ReportTheLowerCell) {
  const VolumeCase volume_case = FindCase(BuildFailingVolumeCases(), "TwoSensedNotFinite");
  std::unique_ptr<VolumeScene> scene = BuildVolumeScene(volume_case);
  ASSERT_NE(scene, nullptr);
  const std::uint32_t first_place = ToVolumeCellPlace(*scene, volume_case.not_finite_sensed_cells[0]);
  const std::uint32_t second_place = ToVolumeCellPlace(*scene, volume_case.not_finite_sensed_cells[1]);
  const std::expected<void, PressureFailure> result = ComputeVolumeRatesInScene(*scene);
  ASSERT_FALSE(result.has_value());
  EXPECT_EQ(result.error().error, PressureError::kBadInput);
  EXPECT_EQ(result.error().cell_index.value, std::min(first_place, second_place));
  EXPECT_TRUE(std::isnan(result.error().magnitude));
}

TEST(ComputeVolumeCorrectionRate, TwoAddedRatesNotFinite_ReportTheLowerCell) {
  const VolumeCase volume_case = FindCase(BuildFailingVolumeCases(), "TwoAddedNotFinite");
  std::unique_ptr<VolumeScene> scene = BuildVolumeScene(volume_case);
  ASSERT_NE(scene, nullptr);
  const std::uint32_t first_place = ToVolumeCellPlace(*scene, volume_case.not_finite_added_cells[0]);
  const std::uint32_t second_place = ToVolumeCellPlace(*scene, volume_case.not_finite_added_cells[1]);
  const std::expected<void, PressureFailure> result = ComputeVolumeRatesInScene(*scene);
  ASSERT_FALSE(result.has_value());
  EXPECT_EQ(result.error().error, PressureError::kNotFinite);
  EXPECT_EQ(result.error().cell_index.value, std::min(first_place, second_place));
}

TEST(ComputeVolumeCorrectionRate, BuffersForFewerBlocks_IsWrongGridVersion) {
  std::unique_ptr<VolumeScene> scene = BuildNamedScene("TwoSealedBoxes");
  ASSERT_NE(scene, nullptr);
  // The grid has 2 cell blocks; these buffers were built for 1.
  std::expected<PressureBuffersHeld, PressureFailure> held = BuildHeldPressureBuffers(
      {
          .max_cells = 64,
          .max_face_pieces = 240,
          .max_corners = 125,
          .max_air_pockets = 8,
          .max_free_solids = 1,
          .max_free_solid_pushes = 64,
          .size_level_count = 1,
      },
      RunOn::kCpu
  );
  ASSERT_TRUE(held.has_value());
  const std::expected<void, PressureFailure> result = ComputeVolumeCorrectionRate(
      scene->test_grid.grid,
      scene->snapshot_arrays.snapshot(),
      scene->sensed_volume_ratio,
      scene->target_volume_ratio,
      scene->settings,
      scene->added_volume_rate,
      *held->buffers
  );
  ASSERT_FALSE(result.has_value());
  EXPECT_EQ(result.error().error, PressureError::kWrongGridVersion);
}

TEST(ComputeClampedRate, RateBeyondTheLimit_IsHeldAtTheLimit) {
  EXPECT_EQ(ComputeClampedRate(0.5, 1.0), 0.5);
  EXPECT_EQ(ComputeClampedRate(2.0, 1.0), 1.0);
  EXPECT_EQ(ComputeClampedRate(-2.0, 1.0), -1.0);
  EXPECT_EQ(ComputeClampedRate(std::numeric_limits<double>::infinity(), 3.0), 3.0);
  EXPECT_EQ(ComputeClampedRate(-std::numeric_limits<double>::infinity(), 3.0), -3.0);
  EXPECT_TRUE(std::isnan(ComputeClampedRate(std::numeric_limits<double>::quiet_NaN(), 1.0)));
}

TEST(ComputeMiddleShift, BracketOfHugeEnds_StaysInside) {
  EXPECT_EQ(ComputeMiddleShift(0.25, 0.75), 0.5);
  EXPECT_EQ(ComputeMiddleShift(-3.0, -3.0), -3.0);
  const double huge = std::numeric_limits<double>::max();
  EXPECT_EQ(ComputeMiddleShift(-huge, huge), 0.0);
  EXPECT_EQ(ComputeMiddleShift(huge, huge), huge);
}

}  // namespace
}  // namespace fluidity::pressure
