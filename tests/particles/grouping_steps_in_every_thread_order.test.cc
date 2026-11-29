// Runs the per-item steps of the GPU grouping on the CPU, for every thread of the launch in launch order and in
// reverse, and compares the arrays they write with the bytes of the CPU grouping: the cloud of 200 particles on the
// centre-split grid and the six on the grid of three blocks. A GPU function is a grid-stride loop over these steps, so
// a result that depended on the order of the threads would show. The sort stands in for BuildStableOrder: a stable sort
// of the item numbers by key, which gives the same order because the keys are unique once the id breaks the tie.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <span>
#include <string>
#include <vector>

#include "fluidity/base/mat3.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/grid/testing/thread_replay.h"
#include "fluidity/particles/add_particles.h"
#include "fluidity/particles/group_particles_by_block.h"
#include "fluidity/particles/group_particles_by_block_steps.h"
#include "fluidity/particles/particle_checks_steps.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particles.h"
#include "fluidity/particles/particles_error.h"
#include "fluidity/particles/particles_storage.h"
#include "fluidity/particles/particles_try.h"
#include "fluidity/particles/testing/particles_support.h"

namespace fluidity::particles {
namespace {

constexpr grid::GridVersion kVersion{.value = 1};
constexpr std::size_t kMaxAddedPerTry = 512;
constexpr std::size_t kSeveralItemsPerThread = 7;

// The arrays this test moves: an 8-byte one, a 24-byte one, a 72-byte one (nine parts) and a 1-byte one.
struct MovedValues {
  std::vector<std::uint64_t> id;
  std::vector<Vec3> position;
  std::vector<Mat3> fitted_velocity_change;
  std::vector<ParticleSizeLevel> size_level;
  std::vector<std::uint64_t> group_begin;
  std::vector<std::uint32_t> cell_begin;
};

// A matrix whose nine entries differ between particles and between entries, so a part moved to the wrong place shows.
Mat3 BuildMatrixOf(std::size_t particle) {
  const auto base = static_cast<double>((particle + 1) * 10);
  return {
      .xx = base + 1,
      .xy = base + 2,
      .xz = base + 3,
      .yx = base + 4,
      .yy = base + 5,
      .yz = base + 6,
      .zx = base + 7,
      .zy = base + 8,
      .zz = base + 9,
  };
}

std::vector<TestParticle> BuildParticlesWithMatrices(std::vector<TestParticle> particles) {
  for (std::size_t index = 0; index < particles.size(); ++index) {
    particles[index].fitted_velocity_change = BuildMatrixOf(index);
  }
  return particles;
}

// The nine entries, each compared on its own: the structs are never compared as bytes.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
void CheckSameMatrix(const Mat3& expected, const Mat3& found, const std::string& label) {
  EXPECT_EQ(expected.xx, found.xx) << label;
  EXPECT_EQ(expected.xy, found.xy) << label;
  EXPECT_EQ(expected.xz, found.xz) << label;
  EXPECT_EQ(expected.yx, found.yx) << label;
  EXPECT_EQ(expected.yy, found.yy) << label;
  EXPECT_EQ(expected.yz, found.yz) << label;
  EXPECT_EQ(expected.zx, found.zx) << label;
  EXPECT_EQ(expected.zy, found.zy) << label;
  EXPECT_EQ(expected.zz, found.zz) << label;
}

void CheckSameVector(const Vec3& expected, const Vec3& found, const std::string& label) {
  EXPECT_EQ(expected.x, found.x) << label;
  EXPECT_EQ(expected.y, found.y) << label;
  EXPECT_EQ(expected.z, found.z) << label;
}

// The grouping of `particles` (ids 1 to n in the order given) by the CPU function, read from the try's buffers.
MovedValues BuildCpuGrouping(const grid::TestGrid& test_grid, std::span<const TestParticle> particles) {
  const std::array<MaterialParticlesSettings, 1> materials = {{{.material_id = 1, .max_particle_count = 1024}}};
  std::expected<TestParticles, ParticlesFailure> built =
      BuildTestParticles(materials, kMaxAddedPerTry, kTestGridCellBlocks);
  EXPECT_TRUE(built.has_value());
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(built->particles);
  EXPECT_TRUE(particles_try.has_value());
  const NewParticlesArrays arrays = BuildNewParticlesArrays(particles);
  EXPECT_TRUE(AddParticles(*particles_try, 0, arrays.ToNewParticles(), AddReason::kFromSource).has_value());
  EXPECT_TRUE(GroupParticlesByBlock(*particles_try, test_grid.grid).has_value());
  const MaterialStorage& storage = ToStorage(built->particles).arrays[0];
  const std::size_t count = particles_try->particle_count(0);
  const std::size_t block_count = test_grid.grid.counts().cell_blocks;
  const auto copy = [](const auto& buffer, std::size_t value_count) {
    return std::vector(buffer.data(), buffer.data() + value_count);
  };
  return {
      .id = copy(storage.id.for_try, count),
      .position = copy(storage.position.for_try, count),
      .fitted_velocity_change = copy(storage.fitted_velocity_change.for_try, count),
      .size_level = copy(storage.size_level.for_try, count),
      .group_begin = copy(storage.group_begin.for_try, block_count + 1),
      .cell_begin = copy(storage.cell_begin.for_try, block_count * grid::kCellPlacesPerBlock),
  };
}

// One array moved by the gather steps. The first `grouped_count` values stand for the try's particles and the rest for
// the waiting ones. Gathered in place, the destination holds the try's values at its first places, as the try buffer of
// an array that a stage already changed does.
template <typename Value>
std::vector<Value> BuildGatheredArray(
    std::span<const Value> values,
    std::size_t grouped_count,
    std::span<const std::uint32_t> order,
    bool is_in_place,
    grid::ReplayLaunch launch
) {
  const std::size_t count = values.size();
  const std::vector<Value> grouped(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(grouped_count));
  const std::vector<Value> waiting(values.begin() + static_cast<std::ptrdiff_t>(grouped_count), values.end());
  std::vector<Value> destination(count);
  std::vector<std::byte> working(count * kGatherPartBytes);
  GatherCall call = {
      .newest = std::as_bytes(std::span<const Value>(grouped)).data(),
      .waiting = std::as_bytes(std::span<const Value>(waiting)).data(),
      .destination = std::as_writable_bytes(std::span<Value>(destination)).data(),
      .working = working.data(),
      .order = order.data(),
      .grouped_count = grouped_count,
      .place_count = count,
      .element_bytes = sizeof(Value),
  };
  if (!is_in_place) {
    grid::ApplyEveryThreadOfLaunch(count, launch, [&](std::size_t place) {
      ApplyGatherElementAt(call, place);
      return true;
    });
    return destination;
  }
  std::ranges::copy(grouped, destination.begin());
  call.newest = std::as_bytes(std::span<const Value>(destination)).data();
  for (std::size_t part_offset = 0; part_offset < sizeof(Value); part_offset += kGatherPartBytes) {
    call.part_offset = part_offset;
    call.part_bytes = std::min(kGatherPartBytes, sizeof(Value) - part_offset);
    grid::ApplyEveryThreadOfLaunch(count, launch, [&](std::size_t place) {
      ApplyGatherPartAt(call, place);
      return true;
    });
    grid::ApplyEveryThreadOfLaunch(count, launch, [&](std::size_t place) {
      ApplyWritePartBackAt(call, place);
      return true;
    });
  }
  return destination;
}

// What the steps find for one input: the keys, the sorted order and the lowest id outside the grid.
struct FoundOrder {
  std::vector<std::uint64_t> keys;
  std::vector<std::uint32_t> order;
  std::uint64_t lowest_outside_id = 0;
  std::size_t kept_count = 0;
};

// The two sort passes: by id, then by key. The stable sort keeps the id order for equal keys.
std::vector<std::uint32_t>
BuildStableSortOrder(std::span<const std::uint64_t> keys, std::span<const std::uint32_t> previous) {
  std::vector<std::uint32_t> order(previous.begin(), previous.end());
  std::ranges::stable_sort(order, [&](std::uint32_t left, std::uint32_t right) {
    return keys[left] < keys[right];
  });
  return order;
}

FoundOrder FindOrderWithSteps(const GroupingInputs& base_input, grid::ReplayLaunch launch) {
  const std::size_t item_count = base_input.item_count;
  FoundOrder found;
  found.keys.assign(item_count, 0);
  GroupingInputs input = base_input;
  input.keys = found.keys.data();
  grid::ApplyEveryThreadOfLaunch(item_count, launch, [&](std::size_t item) {
    ApplyIdKeyAt(input, item);
    return true;
  });
  std::vector<std::uint32_t> by_item(item_count);
  for (std::size_t item = 0; item < item_count; ++item) {
    by_item[item] = static_cast<std::uint32_t>(item);
  }
  const std::vector<std::uint32_t> by_id = BuildStableSortOrder(found.keys, by_item);
  found.lowest_outside_id = 0;
  grid::ApplyEveryThreadOfLaunch(item_count, launch, [&](std::size_t item) {
    const std::uint64_t outside_id = ApplyGroupingKeyAt(input, item);
    if (outside_id != 0 && (found.lowest_outside_id == 0 || outside_id < found.lowest_outside_id)) {
      found.lowest_outside_id = outside_id;
    }
    return true;
  });
  found.order = BuildStableSortOrder(found.keys, by_id);
  found.kept_count = ComputeKeyCountBelow(found.keys.data(), found.order.data(), item_count, kDroppedGroupingKey);
  return found;
}

struct Inputs {
  std::vector<std::uint64_t> id;
  std::vector<Vec3> position;
  std::vector<Mat3> fitted_velocity_change;
  std::vector<ParticleSizeLevel> size_level;
};

Inputs BuildInputs(std::span<const TestParticle> particles) {
  Inputs inputs;
  for (std::size_t index = 0; index < particles.size(); ++index) {
    inputs.id.push_back(index + 1);
    inputs.position.push_back(particles[index].position);
    inputs.fitted_velocity_change.push_back(particles[index].fitted_velocity_change);
    inputs.size_level.push_back(particles[index].size_level);
  }
  return inputs;
}

// The whole grouping with the steps: keys, order, tables, and the gather of the four arrays.
MovedValues BuildGroupingWithSteps(
    const grid::TestGrid& test_grid,
    const Inputs& inputs,
    std::size_t grouped_count,
    bool is_in_place,
    grid::ReplayLaunch launch
) {
  const std::size_t item_count = inputs.id.size();
  const GroupingInputs input = {
      .tables = test_grid.grid.tables(RunOn::kCpu),
      .grouped_count = grouped_count,
      .item_count = item_count,
      .grouped_id = inputs.id.data(),
      .grouped_position = inputs.position.data(),
      .waiting_id = inputs.id.data() + grouped_count,
      .waiting_position = inputs.position.data() + grouped_count,
  };
  const FoundOrder found = FindOrderWithSteps(input, launch);
  EXPECT_EQ(found.lowest_outside_id, 0U);
  EXPECT_EQ(found.kept_count, item_count);
  const auto block_count = static_cast<std::uint32_t>(test_grid.grid.counts().cell_blocks);
  MovedValues moved;
  moved.group_begin.assign(std::size_t{block_count} + 1, 0);
  moved.cell_begin.assign(std::size_t{block_count} * kPlacesPerBlock, 0);
  const GroupTablesCall tables_call = {
      .keys = found.keys.data(),
      .order = found.order.data(),
      .kept_count = found.kept_count,
      .block_count = block_count,
      .group_begin = moved.group_begin.data(),
      .cell_begin = moved.cell_begin.data(),
  };
  grid::ApplyEveryThreadOfLaunch(moved.group_begin.size(), launch, [&](std::size_t block) {
    ApplyGroupBeginAt(tables_call, block);
    return true;
  });
  grid::ApplyEveryThreadOfLaunch(moved.cell_begin.size(), launch, [&](std::size_t cell_place) {
    ApplyCellBeginAt(tables_call, cell_place);
    return true;
  });
  const std::span<const std::uint32_t> order(found.order);
  moved.id = BuildGatheredArray<std::uint64_t>(inputs.id, grouped_count, order, is_in_place, launch);
  moved.position = BuildGatheredArray<Vec3>(inputs.position, grouped_count, order, is_in_place, launch);
  moved.fitted_velocity_change =
      BuildGatheredArray<Mat3>(inputs.fitted_velocity_change, grouped_count, order, is_in_place, launch);
  moved.size_level =
      BuildGatheredArray<ParticleSizeLevel>(inputs.size_level, grouped_count, order, is_in_place, launch);
  return moved;
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
void CheckSameMovedValues(const MovedValues& expected, const MovedValues& found, const std::string& label) {
  EXPECT_EQ(expected.id, found.id) << label;
  EXPECT_EQ(expected.group_begin, found.group_begin) << label;
  EXPECT_EQ(expected.cell_begin, found.cell_begin) << label;
  ASSERT_EQ(expected.position.size(), found.position.size()) << label;
  for (std::size_t index = 0; index < expected.position.size(); ++index) {
    CheckSameVector(expected.position[index], found.position[index], label + " position " + std::to_string(index));
    CheckSameMatrix(
        expected.fitted_velocity_change[index],
        found.fitted_velocity_change[index],
        label + " matrix " + std::to_string(index)
    );
    EXPECT_EQ(expected.size_level[index], found.size_level[index]) << label << " size level " << index;
  }
}

// Every order of the threads, one item or several for each thread, the gather in place or not, and a split of the input
// into try particles and waiting ones: the bytes of the CPU grouping each time.
void CheckEveryThreadOrder(const grid::TestGrid& test_grid, std::span<const TestParticle> particles) {
  const MovedValues expected = BuildCpuGrouping(test_grid, particles);
  ASSERT_EQ(expected.id.size(), particles.size());
  const Inputs inputs = BuildInputs(particles);
  const std::array<std::size_t, 3> grouped_counts = {0, particles.size() / 2, particles.size()};
  for (const grid::LaunchOrder order : grid::kLaunchOrders) {
    for (const std::size_t thread_count : {std::size_t{0}, kSeveralItemsPerThread}) {
      for (const std::size_t grouped_count : grouped_counts) {
        for (const bool is_in_place : {false, true}) {
          const MovedValues found = BuildGroupingWithSteps(
              test_grid,
              inputs,
              grouped_count,
              is_in_place,
              {.order = order, .thread_count = thread_count}
          );
          const std::string label = std::string(order == grid::LaunchOrder::kForward ? "forward" : "reverse")
              + ", threads " + std::to_string(thread_count) + ", try particles " + std::to_string(grouped_count)
              + (is_in_place ? ", in place" : ", into the other buffer");
          CheckSameMovedValues(expected, found, label);
        }
      }
    }
  }
}

TEST(GroupingSteps, Cloud_InEveryThreadOrder_SameBytesAsCpu) {
  const auto built = BuildCentreSplitGrid(kVersion, RunOn::kCpu);
  ASSERT_TRUE(built.has_value());
  const std::vector<TestParticle> cloud = BuildParticlesWithMatrices(BuildCloud(built->grid.tables(RunOn::kCpu)));
  ASSERT_EQ(cloud.size(), kCloudParticleCount);
  CheckEveryThreadOrder(*built, cloud);
}

TEST(GroupingSteps, Six_InEveryThreadOrder_SameBytesAsCpu) {
  const auto built = BuildThreeBlockGrid(kVersion, RunOn::kCpu);
  ASSERT_TRUE(built.has_value());
  const std::vector<TestParticle> six = BuildParticlesWithMatrices(BuildSixOnThreeBlocks());
  CheckEveryThreadOrder(*built, six);
}

// The ids stand in the order 2, 4, 6 | 1 | 3, 5 (see BuildSixOnThreeBlocksGrouping), so equal bytes are not all the
// same value.
TEST(GroupingSteps, Six_GroupedByTheSteps_HaveTheStatedIdsAndGroupBegin) {
  const auto built = BuildThreeBlockGrid(kVersion, RunOn::kCpu);
  ASSERT_TRUE(built.has_value());
  const std::vector<TestParticle> six = BuildParticlesWithMatrices(BuildSixOnThreeBlocks());
  const MovedValues grouped = BuildGroupingWithSteps(*built, BuildInputs(six), 3, true, {});
  EXPECT_EQ(grouped.id, (std::vector<std::uint64_t>{2, 4, 6, 1, 3, 5}));
  EXPECT_EQ(grouped.group_begin, (std::vector<std::uint64_t>{0, 3, 4, 6}));
  // The empty cell places too: the hand-written tables of the six.
  const SixOnThreeBlocksGrouping hand = BuildSixOnThreeBlocksGrouping();
  EXPECT_EQ(grouped.cell_begin, std::vector<std::uint32_t>(hand.cell_begin.begin(), hand.cell_begin.end()));
}

// The three-block grid's six, with particle 5 (id 6) marked removed and moved outside the grid.
struct SixWithRemovedOutside {
  Inputs inputs;
  std::array<std::uint8_t, 6> removal_marks{0, 0, 0, 0, 0, 1};
  Vec3 outside{.x = 100, .y = 100, .z = 100};

  explicit SixWithRemovedOutside() : inputs(BuildInputs(BuildSixOnThreeBlocks())) {
    inputs.position[5] = outside;
  }

  [[nodiscard]] GroupingInputs ToGroupingInputs(const grid::TestGrid& test_grid) const {
    return {
        .tables = test_grid.grid.tables(RunOn::kCpu),
        .grouped_count = 6,
        .item_count = 6,
        .grouped_id = inputs.id.data(),
        .grouped_position = inputs.position.data(),
        .removal_marks = removal_marks.data(),
    };
  }
};

// Removed particles get the largest key and sort last, wherever they lie: one outside the grid is no error.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(GroupingSteps, RemovedParticleOutsideGrid_InEveryThreadOrder_IsDroppedWithoutError) {
  const auto built = BuildThreeBlockGrid(kVersion, RunOn::kCpu);
  ASSERT_TRUE(built.has_value());
  const SixWithRemovedOutside six;
  const GroupingInputs input = six.ToGroupingInputs(*built);
  for (const grid::LaunchOrder order : grid::kLaunchOrders) {
    const FoundOrder found = FindOrderWithSteps(input, {.order = order});
    EXPECT_EQ(found.lowest_outside_id, 0U);
    EXPECT_EQ(found.kept_count, 5U);
    EXPECT_EQ(found.keys[5], kDroppedGroupingKey);
    EXPECT_EQ(found.order[5], 5U);
  }
}

// A kept particle outside the grid is reported by the lowest id, whatever the order of the threads.
TEST(GroupingSteps, KeptParticlesOutsideGrid_InEveryThreadOrder_LowestIdIsFound) {
  const auto built = BuildThreeBlockGrid(kVersion, RunOn::kCpu);
  ASSERT_TRUE(built.has_value());
  SixWithRemovedOutside six;
  six.inputs.position[1] = six.outside;
  six.inputs.position[3] = six.outside;
  const GroupingInputs input = six.ToGroupingInputs(*built);
  for (const grid::LaunchOrder order : grid::kLaunchOrders) {
    // One item for each thread, so that the reverse order offers id 4 before id 2.
    const FoundOrder found = FindOrderWithSteps(input, {.order = order, .thread_count = 0});
    EXPECT_EQ(found.lowest_outside_id, 2U);
  }
}

// Particles that moved from where they stood when grouped: the move check offers each failing id and the lowest wins,
// whatever the order of the threads.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(GroupingSteps, MovedTooFar_InEveryThreadOrder_LowestIdIsFound) {
  // The ids are not in order, and the lowest failing id (4) is not the first failing particle (id 5).
  const std::array<std::uint64_t, 6> ids = {5, 3, 9, 4, 7, 8};
  const std::array<Vec3, 6> grouped_positions{};
  const std::array<Vec3, 6> positions = {
      Vec3{.x = 0.3, .y = 0, .z = 0},  // Excess 0.05 m at the limit 0.25 m.
      Vec3{.x = 0.25, .y = 0, .z = 0},  // Exactly the limit: not above it.
      Vec3{.x = 0, .y = 1.0, .z = 0},  // Excess 0.75 m.
      Vec3{.x = 0.5, .y = 0, .z = 0.375},  // Excess 0.25 m on x and 0.125 m on z: the largest is 0.25 m.
      Vec3{.x = std::numeric_limits<double>::quiet_NaN(), .y = 0, .z = 0},  // A NaN move is not above the limit.
      Vec3{.x = 0, .y = 0, .z = 0},
  };
  const MovedTooFarInputs input = {
      .id = ids.data(),
      .position = positions.data(),
      .position_when_grouped = grouped_positions.data(),
      .particle_count = ids.size(),
      .max_move_since_grouped = 0.25,
  };
  for (const grid::LaunchOrder order : grid::kLaunchOrders) {
    for (const std::size_t thread_count : {std::size_t{0}, std::size_t{2}}) {
      // Pass 1, as the GPU does it: the integer minimum of the offered ids.
      std::uint64_t lowest_id = kNoFailingParticleId;
      grid::ApplyEveryThreadOfLaunch(ids.size(), {.order = order, .thread_count = thread_count}, [&](std::size_t item) {
        const ParticlesFailure failure = ComputeMovedTooFarFailureAt(input, item);
        if (failure.error != ParticlesError::kNone) {
          lowest_id = std::min(lowest_id, failure.particle_id);
        }
        return true;
      });
      // Pass 2: only the item whose failure carries the lowest id writes the record.
      ParticlesFailure lowest_failure{};
      std::size_t write_count = 0;
      grid::ApplyEveryThreadOfLaunch(ids.size(), {.order = order, .thread_count = thread_count}, [&](std::size_t item) {
        const ParticlesFailure failure = ComputeMovedTooFarFailureAt(input, item);
        if (failure.error != ParticlesError::kNone && failure.particle_id == lowest_id) {
          lowest_failure = failure;
          ++write_count;
        }
        return true;
      });
      EXPECT_EQ(write_count, 1U);
      EXPECT_EQ(lowest_failure.error, ParticlesError::kMovedTooFarSinceGrouped);
      EXPECT_EQ(lowest_failure.particle_id, 4U);
      EXPECT_EQ(lowest_failure.magnitude, 0.25);
    }
  }
  EXPECT_EQ(ComputeMovedTooFarFailureAt(input, 1).error, ParticlesError::kNone);
  EXPECT_EQ(ComputeMovedTooFarFailureAt(input, 4).error, ParticlesError::kNone);
}

}  // namespace
}  // namespace fluidity::particles
