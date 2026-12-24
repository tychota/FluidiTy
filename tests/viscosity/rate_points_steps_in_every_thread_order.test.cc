// Functional test: the passes of the GPU rate point build, run as the GPU runs them, give what the CPU gives.
//
// The GPU half of BuildRatePoints is a chain of thin loops over the per-item functions of
// viscosity/rate_point_build_steps.h: the viscosity of each cell, the count of each cell's points, the points of each
// cell at the places the scan gave it, the first point of each block, the scale of each point, the face of each
// coefficient and each use of the list by face. This test replays every loop on the CPU, thread by thread, in launch
// order and in reverse, with the GPU's own number of threads and with 7 threads that each take several items, with a
// scan and a grouping between them that it writes itself in the plainest form. It compares the words of every array the
// replay writes with the arrays BuildRatePoints leaves on the CPU, and the failure the replay reads (the smallest
// failure key, found again by one thread) with the failure BuildRatePoints gives, for a scene with a size change and a
// free solid, a scene with too little room, and a scene whose fits have no face to read.
//
// The replay builds its own call from the fixture's arrays; the steps are the code the CPU build also runs, so a GPU
// half that drops or wrongly indexes its own copy of a pointer does not show here: only the GPU test checks that.
//
// Which wrong GPU half each test rejects: a thread that builds a cell other than its own, or writes a place twice, or
// a cell that reads what another thread has just written, gives other words in one of the orders; a write pass that
// does not use the scan's places gives other points; a failure that is the first to finish instead of the smallest key
// gives another failure in the reverse order; a key that does not order by pass, then cell place, gives another
// failure; a failure thread that matches the wrong item gives another failure or a fault. A key that no item holds
// gives kInternalFault.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <utility>
#include <vector>

#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/testing/thread_replay.h"
#include "fluidity/grid/touching_cells.h"
#include "fluidity/viscosity/deformation_rate.h"
#include "fluidity/viscosity/rate_point_build_steps.h"
#include "fluidity/viscosity/rate_point_steps.h"
#include "fluidity/viscosity/rate_points.h"
#include "fluidity/viscosity/testing/rate_point_fixture.h"
#include "fluidity/viscosity/testing/viscosity_scenes.h"
#include "fluidity/viscosity/viscosity_buffers.h"
#include "fluidity/viscosity/viscosity_error.h"
#include "fluidity/viscosity/viscosity_status_record.h"
#include "fluidity/viscosity/viscous_solid_types.h"

namespace fluidity::viscosity {
namespace {

using testing::RatePointFixture;

// The threads of a replay: the GPU's own number (0), and 7, so that each thread takes several items.
constexpr std::size_t kSmallThreadCount = 7;

// The arrays one build leaves, as words, and the failure it gave.
struct BuildResult {
  std::optional<ViscosityFailure> failure;
  std::uint32_t failing_pass = 0;  // The pass of the replay's smallest failure key; 0 for the CPU.
  std::vector<std::uint64_t> point_words;
  std::vector<std::uint64_t> coefficient_words;
  std::vector<std::uint64_t> use_words;
  std::vector<std::uint32_t> first_use_of_face;
  std::vector<std::uint32_t> first_point_of_block;
  std::vector<double> cell_viscosity;
  std::vector<std::uint64_t> solid_words;  // The solid index and R of every point, then the records, as words.
  std::vector<std::uint64_t> grouping_words;  // The destination of every coefficient.
};

ViscosityError ToErrorOf(const BuildResult& result) {
  return result.failure.has_value() ? result.failure->error : ViscosityError::kNone;
}

std::uint64_t ToWord(double value) {
  return std::bit_cast<std::uint64_t>(value);
}

void ApplyPointWords(const DeformationRatePoint& point, std::vector<std::uint64_t>& words) {
  words.push_back(static_cast<std::uint64_t>(point.kind));
  words.push_back(static_cast<std::uint64_t>(point.first_axis));
  words.push_back(static_cast<std::uint64_t>(point.second_axis));
  words.push_back(static_cast<std::uint64_t>(point.cell.value));
  words.push_back(static_cast<std::uint64_t>(point.first_coefficient));
  words.push_back(static_cast<std::uint64_t>(point.coefficient_count));
  words.push_back(ToWord(point.point_weight));
  words.push_back(ToWord(point.rate_from_solids));
}

void ApplyCoefficientWords(const FaceCoefficient& coefficient, std::vector<std::uint64_t>& words) {
  words.push_back(coefficient.face_piece_index.value);
  words.push_back(ToWord(coefficient.coefficient));
}

void ApplyUseWords(const RatePointUse& use, std::vector<std::uint64_t>& words) {
  words.push_back(use.point_index);
  words.push_back(ToWord(use.coefficient));
}

// The result of BuildRatePoints on the CPU for `fixture`: the arrays it leaves on success, or its failure.
BuildResult BuildOnCpu(const RatePointFixture& fixture) {
  BuildResult result;
  const std::expected<void, ViscosityFailure> built = BuildRatePoints(fixture.inputs(), fixture.buffers());
  if (!built.has_value()) {
    result.failure = built.error();
    return result;
  }
  const ViscosityArrays& arrays = fixture.buffers().arrays();
  const auto point_count = static_cast<std::size_t>(fixture.buffers().rate_point_count());
  const auto coefficient_count = static_cast<std::size_t>(fixture.buffers().rate_coefficient_count());
  for (std::size_t point = 0; point < point_count; ++point) {
    ApplyPointWords(arrays.points.data()[point], result.point_words);
  }
  for (std::size_t coefficient = 0; coefficient < coefficient_count; ++coefficient) {
    ApplyCoefficientWords(arrays.coefficients.data()[coefficient], result.coefficient_words);
    ApplyUseWords(arrays.point_uses.data()[coefficient], result.use_words);
  }
  const std::size_t face_places =
      (std::size_t{fixture.staggered_grid().counts().cell_blocks} * grid::kFacePlacesPerBlock)
      + fixture.scene->material_faces.size();
  result.first_use_of_face.assign(arrays.first_use_of_face.data(), arrays.first_use_of_face.data() + face_places + 1);
  const std::size_t block_count = fixture.staggered_grid().counts().cell_blocks;
  result.first_point_of_block.assign(
      arrays.first_point_of_block.data(),
      arrays.first_point_of_block.data() + block_count + 1
  );
  const std::size_t cell_places = block_count * grid::kCellPlacesPerBlock;
  result.cell_viscosity.assign(arrays.cell_viscosity.data(), arrays.cell_viscosity.data() + cell_places);
  for (std::size_t point = 0; point < point_count; ++point) {
    result.solid_words.push_back(static_cast<std::uint64_t>(arrays.solid_index_of_point.data()[point]));
    for (int value = 0; value < kSolidCoefficientCount; ++value) {
      result.solid_words.push_back(
          ToWord(arrays.solid_point_coefficients.data()[(point * kSolidCoefficientCount) + value])
      );
    }
  }
  const auto face_count = fixture.scene->material_faces.size();
  for (std::size_t face = 0; face < face_count; ++face) {
    result.solid_words.push_back(arrays.material_face_words.data()[face].first_word);
    result.solid_words.push_back(arrays.material_face_words.data()[face].second_word);
    result.solid_words.push_back(ToWord(arrays.material_face_velocity_before_pressure.data()[face]));
    result.solid_words.push_back(arrays.material_face_blocking_index.data()[face]);
  }
  const auto solid_count = fixture.scene->free_solids.size();
  for (std::size_t solid = 0; solid < solid_count; ++solid) {
    for (int value = 0; value < kFreeSolidBlockLength; ++value) {
      result.solid_words.push_back(ToWord(arrays.free_solid_blocks.data()[(solid * kFreeSolidBlockLength) + value]));
    }
    result.solid_words.push_back(static_cast<std::uint64_t>(arrays.free_solid_entries.data()[solid]));
  }
  result.grouping_words.assign(
      arrays.grouping_destination.data(),
      arrays.grouping_destination.data() + coefficient_count
  );
  return result;
}

// Replays the GPU build for `fixture` with room for `max_point_count` points and `max_coefficient_count` coefficients,
// as the host of rate_points_cpu.cc orders the launches: viscosity, count, scan, write, blocks, failure read, scale,
// failure read, grouping, uses.
// NOLINTNEXTLINE(readability-function-cognitive-complexity,bugprone-easily-swappable-parameters): a chain of launches.
BuildResult BuildReplayResult(
    const RatePointFixture& fixture,
    grid::ReplayLaunch launch,
    std::uint32_t max_point_count,
    std::uint32_t max_coefficient_count
) {
  BuildResult result;
  std::vector<double> cell_viscosity;
  RatePointBuildCall call;
  call.inputs = fixture.ToStepInputs(cell_viscosity);
  std::ranges::fill(cell_viscosity, -1.0);
  const std::uint32_t range_cell_count = ComputeRangeCellCount(call);
  const std::uint32_t block_count = fixture.staggered_grid().counts().cell_blocks;
  std::vector<DeformationRatePoint> points(std::max(max_point_count, 1U));
  std::vector<FaceCoefficient> coefficients(std::max(max_coefficient_count, 1U));
  std::vector<RatePointUse> point_uses(std::max(max_coefficient_count, 1U));
  std::vector<std::uint32_t> grouping_destination(std::max(max_coefficient_count, 1U));
  std::vector<std::uint32_t> grouping_item_order(std::max(max_coefficient_count, 1U));
  std::vector<std::uint32_t> first_point_of_cell(range_cell_count + 1);
  std::vector<std::uint32_t> first_coefficient_of_cell(range_cell_count + 1);
  std::vector<std::uint32_t> first_point_of_block(block_count + 1);
  std::vector<std::int32_t> solid_index_of_point(std::max(max_point_count, 1U));
  std::vector<double> solid_point_coefficients(std::size_t{std::max(max_point_count, 1U)} * kSolidCoefficientCount);
  const std::size_t material_face_count = fixture.scene->material_faces.size();
  const std::size_t free_solid_count = fixture.scene->free_solids.size();
  std::vector<MaterialFaceWords> material_face_words(material_face_count + 1);
  std::vector<double> material_face_velocity(material_face_count + 1);
  std::vector<std::uint32_t> material_face_blocking_index(material_face_count + 1);
  std::vector<double> free_solid_blocks((free_solid_count + 1) * kFreeSolidBlockLength);
  std::vector<std::int32_t> free_solid_entries(free_solid_count + 1);
  std::vector<FaceCoefficient> failure_scratch(grid::kMaxCellFacePieces + material_face_count);
  call.solid_index_of_point = solid_index_of_point.data();
  call.solid_point_coefficients = solid_point_coefficients.data();
  call.material_face_words = material_face_words.data();
  call.material_face_velocity_before_pressure = material_face_velocity.data();
  call.material_face_blocking_index = material_face_blocking_index.data();
  call.free_solid_blocks = free_solid_blocks.data();
  call.free_solid_entries = free_solid_entries.data();
  call.failure_scratch = failure_scratch.data();
  call.failure_scratch_count = static_cast<std::uint32_t>(failure_scratch.size());
  call.cell_viscosity = cell_viscosity.data();
  call.step_duration = fixture.scene->step_duration;
  call.points = points.data();
  call.max_point_count = max_point_count;
  call.coefficients = coefficients.data();
  call.max_coefficient_count = max_coefficient_count;
  call.point_uses = point_uses.data();
  call.grouping_destination = grouping_destination.data();
  call.grouping_item_order = grouping_item_order.data();
  call.first_point_of_cell = first_point_of_cell.data();
  call.first_coefficient_of_cell = first_coefficient_of_cell.data();
  call.first_point_of_block = first_point_of_block.data();

  std::uint64_t smallest_key = kNoFailureKey;
  const auto offer = [&smallest_key](std::uint64_t key) {
    smallest_key = std::min(smallest_key, key);
  };
  const auto read_failure = [&](std::uint32_t point_total) -> bool {
    if (smallest_key == kNoFailureKey) {
      return false;
    }
    result.failure = FindRatePointFailureOfKey(call, point_total, smallest_key);
    result.failing_pass = static_cast<std::uint32_t>(smallest_key >> 56U);
    return true;
  };

  grid::ApplyEveryThreadOfLaunch(material_face_count, launch, [&](std::size_t index) {
    ApplyMaterialFaceRecordAt(call, static_cast<std::uint32_t>(index));
    return true;
  });
  grid::ApplyEveryThreadOfLaunch(free_solid_count, launch, [&](std::size_t index) {
    ApplyFreeSolidRecordAt(call, static_cast<std::uint32_t>(index));
    return true;
  });
  grid::ApplyEveryThreadOfLaunch(range_cell_count, launch, [&](std::size_t index) {
    const auto item = static_cast<std::uint32_t>(index);
    if (ApplyCellViscosityAt(call, item).error != ViscosityError::kNone) {
      offer(ComputeCellViscosityFailureKey(call, item));
    }
    return true;
  });
  grid::ApplyEveryThreadOfLaunch(range_cell_count, launch, [&](std::size_t index) {
    const auto item = static_cast<std::uint32_t>(index);
    const CellBuildFailures failures = ApplyPointCountsOfCellAt(call, item);
    if (failures.shear.error != ViscosityError::kNone) {
      offer(ComputeEdgeShearFailureKey(call, item));
    }
    if (failures.fitted.error != ViscosityError::kNone) {
      offer(ComputeFittedShearFailureKey(call, item));
    }
    return true;
  });
  // The scan: exclusive prefix sums in place, the totals in the entry after the last cell.
  std::uint32_t point_total = 0;
  std::uint32_t coefficient_total = 0;
  for (std::uint32_t item = 0; item < range_cell_count; ++item) {
    const std::uint32_t point_count = first_point_of_cell[item];
    const std::uint32_t coefficient_count = first_coefficient_of_cell[item];
    first_point_of_cell[item] = point_total;
    first_coefficient_of_cell[item] = coefficient_total;
    point_total += point_count;
    coefficient_total += coefficient_count;
  }
  first_point_of_cell[range_cell_count] = point_total;
  first_coefficient_of_cell[range_cell_count] = coefficient_total;
  grid::ApplyEveryThreadOfLaunch(range_cell_count, launch, [&](std::size_t index) {
    const auto item = static_cast<std::uint32_t>(index);
    const CellPointsResult outcome = WritePointsOfCellAt(call, item);
    if (outcome.item.error != ViscosityError::kNone) {
      offer(ComputeCellPointsFailureKey(call, item, outcome.detail));
    }
    return true;
  });
  grid::ApplyEveryThreadOfLaunch(block_count + 1, launch, [&](std::size_t index) {
    ApplyFirstPointOfBlockAt(call, static_cast<std::uint32_t>(index));
    return true;
  });
  if (read_failure(point_total)) {
    return result;
  }
  grid::ApplyEveryThreadOfLaunch(point_total, launch, [&](std::size_t index) {
    const auto point_index = static_cast<std::uint32_t>(index);
    if (ApplyCoefficientScaleAt(call, point_index).error != ViscosityError::kNone) {
      offer(ComputeCoefficientScaleFailureKey(point_index));
    }
    return true;
  });
  if (read_failure(point_total)) {
    return result;
  }
  grid::ApplyEveryThreadOfLaunch(coefficient_total, launch, [&](std::size_t index) {
    ApplyGroupingDestinationAt(call, static_cast<std::uint32_t>(index));
    return true;
  });
  // The grouping: stable by face place, in the plainest form.
  const std::size_t face_places = (std::size_t{block_count} * grid::kFacePlacesPerBlock) + material_face_count;
  result.first_use_of_face.assign(face_places + 1, 0);
  for (std::uint32_t item = 0; item < coefficient_total; ++item) {
    ++result.first_use_of_face[grouping_destination[item] + 1];
  }
  std::partial_sum(result.first_use_of_face.begin(), result.first_use_of_face.end(), result.first_use_of_face.begin());
  std::vector<std::uint32_t> next_use(result.first_use_of_face.begin(), result.first_use_of_face.end() - 1);
  for (std::uint32_t item = 0; item < coefficient_total; ++item) {
    grouping_item_order[next_use[grouping_destination[item]]++] = item;
  }
  grid::ApplyEveryThreadOfLaunch(coefficient_total, launch, [&](std::size_t index) {
    ApplyPointUseAt(call, point_total, static_cast<std::uint32_t>(index));
    return true;
  });
  for (std::uint32_t point = 0; point < point_total; ++point) {
    ApplyPointWords(points[point], result.point_words);
  }
  for (std::uint32_t coefficient = 0; coefficient < coefficient_total; ++coefficient) {
    ApplyCoefficientWords(coefficients[coefficient], result.coefficient_words);
    ApplyUseWords(point_uses[coefficient], result.use_words);
  }
  for (std::uint32_t point = 0; point < point_total; ++point) {
    result.solid_words.push_back(static_cast<std::uint64_t>(solid_index_of_point[point]));
    for (int value = 0; value < kSolidCoefficientCount; ++value) {
      result.solid_words.push_back(ToWord(solid_point_coefficients[(point * kSolidCoefficientCount) + value]));
    }
  }
  for (std::size_t face = 0; face < material_face_count; ++face) {
    result.solid_words.push_back(material_face_words[face].first_word);
    result.solid_words.push_back(material_face_words[face].second_word);
    result.solid_words.push_back(ToWord(material_face_velocity[face]));
    result.solid_words.push_back(material_face_blocking_index[face]);
  }
  for (std::size_t solid = 0; solid < free_solid_count; ++solid) {
    for (int value = 0; value < kFreeSolidBlockLength; ++value) {
      result.solid_words.push_back(ToWord(free_solid_blocks[(solid * kFreeSolidBlockLength) + value]));
    }
    result.solid_words.push_back(static_cast<std::uint64_t>(free_solid_entries[solid]));
  }
  result.grouping_words.assign(grouping_destination.begin(), grouping_destination.begin() + coefficient_total);
  result.first_point_of_block = std::move(first_point_of_block);
  result.cell_viscosity = std::move(cell_viscosity);
  return result;
}

// The fields of a failure as words, so two failures compare in one check; NaN compares by its bits.
std::array<std::uint64_t, 5> ToFailureWords(const ViscosityFailure& failure) {
  return {
      static_cast<std::uint64_t>(failure.error),
      failure.cell_index.value,
      failure.face_piece_index.value,
      ToWord(failure.magnitude),
      ToWord(failure.limit),
  };
}

void CheckSameFailure(const std::optional<ViscosityFailure>& replayed, const std::optional<ViscosityFailure>& cpu) {
  if (!replayed.has_value() || !cpu.has_value()) {
    EXPECT_EQ(replayed.has_value(), cpu.has_value());
    return;
  }
  EXPECT_EQ(ToFailureWords(*replayed), ToFailureWords(*cpu));
}

void CheckSameSolidWords(const BuildResult& replayed, const BuildResult& cpu) {
  EXPECT_EQ(replayed.solid_words, cpu.solid_words);
  EXPECT_EQ(replayed.grouping_words, cpu.grouping_words);
}

void CheckSameBuild(const BuildResult& replayed, const BuildResult& cpu) {
  CheckSameFailure(replayed.failure, cpu.failure);
  if (cpu.failure.has_value()) {
    return;
  }
  EXPECT_EQ(replayed.point_words, cpu.point_words);
  EXPECT_EQ(replayed.coefficient_words, cpu.coefficient_words);
  EXPECT_EQ(replayed.use_words, cpu.use_words);
  CheckSameSolidWords(replayed, cpu);
  EXPECT_EQ(replayed.first_use_of_face, cpu.first_use_of_face);
  EXPECT_EQ(replayed.first_point_of_block, cpu.first_point_of_block);
  EXPECT_EQ(replayed.cell_viscosity, cpu.cell_viscosity);
}

// A channel of 4 cells across the height with a size change, sheared by its plate.
std::unique_ptr<RatePointFixture> BuildChannel() {
  testing::ShearChannelSettings settings;
  settings.layout = testing::SceneLayout::kSizeChange;
  settings.n = 4;
  settings.top_speed = 1.0;
  settings.profile = [](double height) {
    return height;
  };
  return testing::BuildRatePointFixture(settings);
}

// A cube of liquid with a size change under it, a closed box and one free cube.
std::unique_ptr<RatePointFixture> BuildLiquidBlock() {
  testing::LiquidBlockInAirSettings settings;
  settings.layout = testing::SceneLayout::kSizeChange;
  settings.n = 8;
  return testing::BuildRatePointFixture(settings);
}

// A layer with near material faces (blocking sets and their unknowns) over a free box.
std::unique_ptr<RatePointFixture> BuildSpringyLayer() {
  return testing::BuildRatePointFixture(testing::SpringyLayerSettings{});
}

// Eight cells with a sealed blob, a near face and a free plate, which hold both kinds of record.
std::unique_ptr<RatePointFixture> BuildCoupledTerms() {
  return testing::BuildRatePointFixture(testing::CoupledTermsSceneSettings{});
}

// Two free boxes, which hold two solids' coefficients, blocks and records.
std::unique_ptr<RatePointFixture> BuildTwoFreeBoxes() {
  return testing::BuildRatePointFixture(testing::BuildTwoFreeBoxesSettings());
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(RatePointPassesInEveryThreadOrder, ChannelAndLiquidBlock_GiveTheCpuWords) {
  for (const auto& build_fixture :
       {&BuildChannel, &BuildLiquidBlock, &BuildSpringyLayer, &BuildCoupledTerms, &BuildTwoFreeBoxes}) {
    const std::unique_ptr<RatePointFixture> fixture = build_fixture();
    ASSERT_NE(fixture, nullptr);
    const BuildResult cpu = BuildOnCpu(*fixture);
    ASSERT_FALSE(cpu.failure.has_value());
    ASSERT_FALSE(cpu.point_words.empty());
    const auto max_point_count = static_cast<std::uint32_t>(fixture->buffers().rate_point_count());
    const auto max_coefficient_count = static_cast<std::uint32_t>(fixture->buffers().rate_coefficient_count());
    for (const grid::LaunchOrder order : grid::kLaunchOrders) {
      for (const std::size_t thread_count : {std::size_t{0}, kSmallThreadCount}) {
        SCOPED_TRACE(::testing::Message() << "order " << static_cast<int>(order) << " threads " << thread_count);
        CheckSameBuild(
            BuildReplayResult(
                *fixture,
                {.order = order, .thread_count = thread_count},
                max_point_count,
                max_coefficient_count
            ),
            cpu
        );
      }
    }
  }
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(RatePointPassesInEveryThreadOrder, RoomForOneFewerPoint_GivesTheCpuFailureWhateverTheOrder) {
  const std::unique_ptr<RatePointFixture> whole = BuildChannel();
  ASSERT_NE(whole, nullptr);
  const BuildResult whole_cpu = BuildOnCpu(*whole);
  ASSERT_FALSE(whole_cpu.failure.has_value());
  const auto point_count = static_cast<std::int64_t>(whole->buffers().rate_point_count());
  const auto coefficient_count = static_cast<std::int64_t>(whole->buffers().rate_coefficient_count());

  for (const bool is_point_room_short : {true, false}) {
    const std::unique_ptr<RatePointFixture> fixture = BuildChannel();
    ASSERT_NE(fixture, nullptr);
    fixture->held_buffers.buffers.reset();
    const testing::HeldBufferLimits limits = {
        .max_rate_point_count = is_point_room_short ? point_count - 1 : 0,
        .max_coefficient_count = is_point_room_short ? 0 : coefficient_count - 1,
        .max_solids = 4,
        .max_ingredients = 1,
    };
    std::optional<testing::HeldBuffers> short_buffers = testing::BuildHeldBuffers(fixture->staggered_grid(), limits);
    ASSERT_TRUE(short_buffers.has_value());
    fixture->held_buffers = std::move(*short_buffers);
    const BuildResult cpu = BuildOnCpu(*fixture);
    ASSERT_TRUE(cpu.failure.has_value());
    ASSERT_EQ(ToErrorOf(cpu), ViscosityError::kBuffersTooSmall);
    const auto point_room = static_cast<std::uint32_t>(is_point_room_short ? point_count - 1 : point_count);
    const auto coefficient_room =
        static_cast<std::uint32_t>(is_point_room_short ? coefficient_count : coefficient_count - 1);
    for (const grid::LaunchOrder order : grid::kLaunchOrders) {
      for (const std::size_t thread_count : {std::size_t{0}, kSmallThreadCount}) {
        CheckSameBuild(
            BuildReplayResult(*fixture, {.order = order, .thread_count = thread_count}, point_room, coefficient_room),
            cpu
        );
      }
    }
  }
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(RatePointPassesInEveryThreadOrder, FitsWithNoFaceToRead_GiveTheCpuFailureWhateverTheOrder) {
  const std::unique_ptr<RatePointFixture> fixture = BuildChannel();
  ASSERT_NE(fixture, nullptr);
  const std::size_t face_places =
      std::size_t{fixture->staggered_grid().counts().cell_blocks} * grid::kFacePlacesPerBlock;
  if (!fixture->face_inertia.has_value()) {
    FAIL();
  }
  for (std::size_t place = 0; place < face_places; ++place) {
    fixture->face_inertia->values.data()[place] = 0.0;
  }
  const BuildResult cpu = BuildOnCpu(*fixture);
  ASSERT_TRUE(cpu.failure.has_value());
  EXPECT_EQ(ToErrorOf(cpu), ViscosityError::kTooFewNearbyFaces);
  for (const grid::LaunchOrder order : grid::kLaunchOrders) {
    for (const std::size_t thread_count : {std::size_t{0}, kSmallThreadCount}) {
      CheckSameBuild(BuildReplayResult(*fixture, {.order = order, .thread_count = thread_count}, 4096, 4096), cpu);
    }
  }
}

// Some faces hold NaN, and no fit has a face to read: the stretch failure of a cell (pass kPassCellPoints) comes before
// the fitted failures of later passes, as the CPU's order says, whichever thread finds it last.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(RatePointPassesInEveryThreadOrder, NanFacesAndNoFaceToFit_GiveTheCpuStretchFailureWhateverTheOrder) {
  const std::unique_ptr<RatePointFixture> fixture = BuildChannel();
  ASSERT_NE(fixture, nullptr);
  const std::size_t face_places =
      std::size_t{fixture->staggered_grid().counts().cell_blocks} * grid::kFacePlacesPerBlock;
  if (!fixture->face_inertia.has_value()) {
    FAIL();
  }
  for (std::size_t place = 0; place < face_places; ++place) {
    fixture->face_inertia->values.data()[place] = 0.0;
    if (place % 7 == 3) {
      fixture->velocity_before_pressure().data()[place] = std::numeric_limits<double>::quiet_NaN();
    }
  }
  const BuildResult cpu = BuildOnCpu(*fixture);
  ASSERT_TRUE(cpu.failure.has_value());
  for (const grid::LaunchOrder order : grid::kLaunchOrders) {
    for (const std::size_t thread_count : {std::size_t{0}, kSmallThreadCount}) {
      const BuildResult replayed =
          BuildReplayResult(*fixture, {.order = order, .thread_count = thread_count}, 4096, 4096);
      CheckSameBuild(replayed, cpu);
      EXPECT_EQ(replayed.failing_pass, kPassCellPoints);
    }
  }
}

TEST(FindRatePointFailureOfKey, KeyNoItemHolds_IsInternalFault) {
  const std::unique_ptr<RatePointFixture> fixture = BuildChannel();
  ASSERT_NE(fixture, nullptr);
  std::vector<double> cell_viscosity;
  RatePointBuildCall call;
  call.inputs = fixture->ToStepInputs(cell_viscosity);
  call.cell_viscosity = cell_viscosity.data();
  // A pass that does not exist, a cell place past the range, and a point past the count.
  EXPECT_EQ(
      FindRatePointFailureOfKey(call, 0, ToViscosityFailureKey(9, 0, 0, 1)).error,
      ViscosityError::kInternalFault
  );
  EXPECT_EQ(
      FindRatePointFailureOfKey(call, 0, ToViscosityFailureKey(kPassEdgeShear, call.inputs.end_place, 0, 1)).error,
      ViscosityError::kInternalFault
  );
  EXPECT_EQ(
      FindRatePointFailureOfKey(call, 3, ToViscosityFailureKey(kPassCoefficientScale, 3, 0, 1)).error,
      ViscosityError::kInternalFault
  );
  EXPECT_EQ(FindRatePointFailureOfKey(call, 0, kInternalFaultFailureKey).error, ViscosityError::kInternalFault);
}

TEST(ViscosityFailureKey, PassBeforeCellBeforeDetail_OrdersAsTheCpuBuildFails) {
  // The CPU gives, in order: the cell viscosity of every cell, then the first cell with no room or a stretch failure,
  // then the first edge shear failure, the first fitted failure, then the scale. A later cell of an earlier pass is
  // still before an earlier cell of a later pass.
  EXPECT_LT(ToViscosityFailureKey(kPassCellViscosity, 900, 0, 1), ToViscosityFailureKey(kPassCellPoints, 0, 0, 2));
  EXPECT_LT(ToViscosityFailureKey(kPassCellPoints, 900, 1, 2), ToViscosityFailureKey(kPassEdgeShear, 0, 0, 1));
  EXPECT_LT(ToViscosityFailureKey(kPassEdgeShear, 900, 0, 1), ToViscosityFailureKey(kPassFittedShear, 0, 0, 1));
  EXPECT_LT(ToViscosityFailureKey(kPassFittedShear, 900, 0, 1), ToViscosityFailureKey(kPassCoefficientScale, 0, 0, 1));
  // Within the cell points pass, the room of a cell comes before its stretch point and both before the next cell.
  EXPECT_LT(
      ToViscosityFailureKey(kPassCellPoints, 7, kCellPointsRoomDetail, kCellPointsDetailCount),
      ToViscosityFailureKey(kPassCellPoints, 7, kCellPointsStretchDetail, kCellPointsDetailCount)
  );
  EXPECT_LT(
      ToViscosityFailureKey(kPassCellPoints, 7, kCellPointsStretchDetail, kCellPointsDetailCount),
      ToViscosityFailureKey(kPassCellPoints, 8, kCellPointsRoomDetail, kCellPointsDetailCount)
  );
}

}  // namespace
}  // namespace fluidity::viscosity
