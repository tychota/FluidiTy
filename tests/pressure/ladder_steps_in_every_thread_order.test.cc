// Functional test: the per-item steps of the GPU half of the pressure ladder, run as the GPU runs them, give what the
// CPU gives.
//
// The GPU half of BuildPressureLadder and ApplyPressureLadder (pressure/pressure_ladder_gpu.h) is a chain of launches
// over the per-item steps of pressure/pressure_ladder_steps.h: one thread for each equation, connection, coarse cell,
// coarse connection or blob. A cell gathers the connections at it in the order that reproduces the CPU's sums, which
// add into both ends of a connection in one loop, and each blob builds and factors its own matrix. This test replays
// every launch on the CPU, thread by thread, in launch order and in reverse, with the GPU's own number of threads and
// with fewer threads that each take several items, over the ladder the CPU built for the scene, and compares to the
// bit: the weights of rung 0 and the own weights, the ends and the weights of every rung, the blobs' terminal lists,
// the direct-solve factors (the whole matrix of each blob and its Cholesky factor) and the result of a pass down and
// up. The grouping, the sorts and the prefix sums between the launches are the references of this test (a stable sort
// of indexes), so the replay checks the steps and the GPU test checks the launches. A failing item offers its key; the
// replay keeps the smallest, and its failure is compared to the CPU's.
//
// Which wrong GPU half each test rejects: a gather that adds the connections of a cell in descending order, or that
// adds the connections where the cell is the low end before those where it is the high end, gives other bits in the
// cells with three or more connections of unequal weights; a thread that writes the other end of its connection gives
// other bits in the reverse order; a failure that is the first to finish instead of the smallest key gives another
// failure in the reverse order; a matrix that is not built in the order of the CPU's gives another factor.

#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/grid/testing/thread_replay.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_equations_steps.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_ladder.h"
#include "fluidity/pressure/pressure_ladder_steps.h"
#include "fluidity/pressure/pressure_status_record.h"
#include "fluidity/pressure/solve_pieces_steps.h"
#include "fluidity/pressure/testing/held_values.h"
#include "fluidity/pressure/testing/ladder_scenes.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

// clang-tidy: a test expands one branch for each EXPECT_ macro, so a loop of checks counts as complex.
// NOLINTBEGIN(readability-function-cognitive-complexity)

// The threads of a replay: the GPU's own number (0), and 7, so that each thread takes several items.
constexpr std::size_t kSmallThreadCount = 7;

// Sets values[i] to i. A loop, because the standard library of Xcode 16.4 has no std::ranges::iota and clang-tidy
// rejects std::iota.
void ApplyAscendingIndexes(std::vector<std::uint32_t>& values) {
  for (std::size_t index = 0; index < values.size(); ++index) {
    values[index] = static_cast<std::uint32_t>(index);
  }
}

std::vector<grid::ReplayLaunch> BuildLaunches() {
  std::vector<grid::ReplayLaunch> launches;
  for (const grid::LaunchOrder order : grid::kLaunchOrders) {
    launches.push_back({.order = order, .thread_count = 0});
    launches.push_back({.order = order, .thread_count = kSmallThreadCount});
  }
  return launches;
}

std::string ToLaunchName(grid::ReplayLaunch launch) {
  const std::string order = launch.order == grid::LaunchOrder::kForward ? "forward" : "reverse";
  return order + ", " + std::to_string(launch.thread_count) + " threads";
}

// Runs step(item) for every item below `count`, as one launch.
template <typename Step>
void ApplyLaunch(std::size_t count, grid::ReplayLaunch launch, Step step) {
  grid::ApplyEveryThreadOfLaunch(count, launch, [&step](std::size_t item) {
    step(static_cast<std::uint32_t>(item));
    return true;
  });
}

// The smallest failure key offered in one replayed stage, and the failure of the item that holds it.
struct Offers {
  std::uint64_t smallest_key = kNoFailureKey;
  PressureFailure failure;

  void Offer(const OfferedFailure& outcome) {
    if (outcome.failure_key == kNoFailureKey) {
      return;
    }
    const bool is_smaller = outcome.failure_key < smallest_key;
    if (is_smaller || (outcome.failure_key == smallest_key && outcome.is_failure_writer)) {
      smallest_key = outcome.failure_key;
      failure = outcome.failure;
    }
  }
};

void CheckSameBits(const double* actual, const double* expected, std::size_t count, const std::string& what) {
  for (std::size_t place = 0; place < count; ++place) {
    ASSERT_EQ(std::bit_cast<std::uint64_t>(actual[place]), std::bit_cast<std::uint64_t>(expected[place]))
        << what << " at " << place;
  }
}

// A scene with its equations built.
struct Prepared {
  std::unique_ptr<LadderScene> scene;
  PressureEquations equations;

  [[nodiscard]] PressureBuffers& buffers() const {
    return *scene->held.buffers;
  }
  [[nodiscard]] PressureArrays& arrays() const {
    return ToPressureArrays(*scene->held.buffers);
  }
};

bool BuildPrepared(const grid::StaggeredGrid& staggered_grid, const LiquidRule& rule, Prepared& prepared) {
  const BufferSizes sizes = BuildLadderBufferSizes(staggered_grid.counts().cell_blocks, 0);
  prepared.scene = BuildLadderScene(staggered_grid, sizes, rule);
  EXPECT_NE(prepared.scene, nullptr);
  if (prepared.scene == nullptr) {
    return false;
  }
  auto equations = BuildPressureEquations(prepared.scene->inputs(), *prepared.scene->held.buffers);
  EXPECT_TRUE(equations.has_value());
  if (!equations.has_value()) {
    return false;
  }
  prepared.equations = *equations;
  return true;
}

// Closes the pieces between the cells whose centres are below `plane` and the cells above it, on the x axis.
void ApplyClosedPiecesAcrossPlane(const grid::StaggeredGrid& staggered_grid, double plane, LadderScene& scene) {
  const grid::GridTables tables = staggered_grid.tables(RunOn::kCpu);
  for (std::uint32_t place = 0; place < staggered_grid.counts().cell_blocks * 240U; ++place) {
    if (tables.face_piece_kinds[place] != grid::FacePieceKind::kBetweenCells) {
      continue;
    }
    const grid::FacePlaceIndex face{place};
    const Vec3 low_centre = grid::ComputeCellCenter(tables, grid::FindCellLow(tables, face));
    const Vec3 high_centre = grid::ComputeCellCenter(tables, grid::FindCellHigh(tables, face));
    if (low_centre.x < plane && high_centre.x > plane) {
      scene.snapshot.stored->face_pieces.data()[place] = FacePieceGeometry{};
    }
  }
}

// One scene to replay: the grid, the equations, the scale (null: 1) and the ladder the CPU built.
struct ReplayScene {
  std::string name;
  std::unique_ptr<grid::TestGrid> test_grid;
  Prepared prepared;
  std::optional<HeldFaceValues<double>> scale;
};

// Fills the scale of each face place with a pattern in [0.25, 1].
void ApplyScalePattern(const grid::StaggeredGrid& staggered_grid, grid::FaceValues<double>& scale) {
  const std::size_t face_place_count = std::size_t{staggered_grid.counts().cell_blocks} * grid::kFacePlacesPerBlock;
  for (std::size_t place = 0; place < face_place_count; ++place) {
    scale.data()[place] = 0.25 + (0.75 * static_cast<double>(place % 4) / 3.0);
  }
}

// The case of the ladder with two size levels: 4 x 4 x 4 cells of liquid, 64 equations in one blob that merge into 8
// coarse cells, which a direct solve ends; with a scale of each face place.
bool BuildTwoSizeLevelsCase(ReplayScene& replay) {
  auto test_grid = BuildBoxGrid(RunOn::kCpu, {}, 0.1, {.x = 4, .y = 4, .z = 4});
  EXPECT_TRUE(test_grid.has_value());
  if (!test_grid.has_value()) {
    return false;
  }
  replay.name = "two size levels";
  replay.test_grid = std::make_unique<grid::TestGrid>(std::move(*test_grid));
  const auto is_liquid = [](grid::CellId /*cell*/, Vec3 /*centre*/) {
    return true;
  };
  if (!BuildPrepared(replay.test_grid->grid, is_liquid, replay.prepared)) {
    return false;
  }
  replay.scale = BuildHeldFaceValues<double>(replay.test_grid->grid, 1.0);
  EXPECT_TRUE(replay.scale.has_value());
  if (!replay.scale.has_value()) {
    return false;
  }
  ApplyScalePattern(replay.test_grid->grid, replay.scale->values);
  return true;
}

// The mixed-size scene: two sizes of cell, a sealed blob and an open blob of 76 cells each (the one of x below 0.3 m is
// closed from the other), with or without the scale pattern.
bool BuildMixedCase(bool is_scaled, ReplayScene& replay) {
  const contact::DomainBox split_box = {
      .low_corner = {.x = 0.2, .y = 0.1, .z = 0.1},
      .high_corner = {.x = 0.6, .y = 0.3, .z = 0.3},
  };
  auto test_grid = BuildTwoLevelGrid(RunOn::kCpu, {}, 0.05, {.x = 8, .y = 4, .z = 4}, split_box);
  EXPECT_TRUE(test_grid.has_value());
  if (!test_grid.has_value()) {
    return false;
  }
  replay.name = is_scaled ? "mixed-size, scaled" : "mixed-size";
  replay.test_grid = std::make_unique<grid::TestGrid>(std::move(*test_grid));
  const grid::StaggeredGrid& staggered_grid = replay.test_grid->grid;
  const BufferSizes sizes = BuildLadderBufferSizes(staggered_grid.counts().cell_blocks, 0);
  replay.prepared.scene = BuildLadderScene(staggered_grid, sizes, [](grid::CellId /*cell*/, Vec3 centre) {
    return centre.x < 0.3 || centre.x > 0.5;
  });
  EXPECT_NE(replay.prepared.scene, nullptr);
  if (replay.prepared.scene == nullptr) {
    return false;
  }
  ApplyClosedPiecesAcrossPlane(staggered_grid, 0.3, *replay.prepared.scene);
  auto equations = BuildPressureEquations(replay.prepared.scene->inputs(), *replay.prepared.scene->held.buffers);
  EXPECT_TRUE(equations.has_value());
  if (!equations.has_value()) {
    return false;
  }
  replay.prepared.equations = *equations;
  EXPECT_EQ(equations->blobs.size(), 2U);
  if (is_scaled) {
    replay.scale = BuildHeldFaceValues<double>(staggered_grid, 1.0);
    EXPECT_TRUE(replay.scale.has_value());
    if (!replay.scale.has_value()) {
      return false;
    }
    ApplyScalePattern(staggered_grid, replay.scale->values);
  }
  return equations->blobs.size() == 2U;
}

// What the replay of one scene holds: the ladder the CPU built, and the arrays of the steps over the CPU's ladder
// arrays, with the lists of the high ends that the GPU half builds with a grouping.
struct LadderReplay {
  PressureArrays* arrays = nullptr;
  const PressureEquations* equations = nullptr;
  const double* scale = nullptr;
  const BuiltLadder* ladder = nullptr;
  std::uint32_t equation_count = 0;
  std::uint32_t blob_count = 0;
  std::vector<std::uint32_t> high_end_lists;  // At each rung's first_connection.
  std::vector<std::uint32_t> high_end_starts;  // At ToHighEndStartOffset(rung, first_cell).
  std::vector<std::vector<std::uint32_t>> blob_of_cell;  // By rung, by cell.
  LadderStepArrays steps_arrays;  // Over the CPU's arrays, and the lists above.
};

std::uint32_t FindCellCountOfRung(const LadderReplay& replay, std::uint32_t rung) {
  return rung == 0 ? replay.equation_count : replay.ladder->rungs[rung].cell_count;
}

// The blob of each cell of each rung, from the blobs of the equations and the members of each coarse cell.
void BuildBlobsOfCells(LadderReplay& replay) {
  PressureArrays& arrays = *replay.arrays;
  replay.blob_of_cell.assign(replay.ladder->rung_count, {});
  for (std::uint32_t equation = 0; equation < replay.equation_count; ++equation) {
    replay.blob_of_cell[0].push_back(arrays.cell_equations.data()[equation].blob_index);
  }
  for (std::uint32_t rung = 1; rung < replay.ladder->rung_count; ++rung) {
    const LadderRung& this_rung = replay.ladder->rungs[rung];
    replay.blob_of_cell[rung].assign(this_rung.cell_count, 0);
    for (std::uint32_t lower = 0; lower < this_rung.lower_cell_count; ++lower) {
      const std::uint32_t coarse = arrays.ladder_coarse_cell_of_cell.data()[this_rung.first_member + lower];
      if (coarse != kNoCoarseCell) {
        replay.blob_of_cell[rung][coarse] = replay.blob_of_cell[rung - 1][lower];
      }
    }
  }
}

// The connections of each rung listed by their high end, ascending in each cell, by a stable sort of the connection
// places, and where each cell's list starts: the reference of the grouping the GPU half runs.
void BuildHighEndLists(LadderReplay& replay) {
  PressureArrays& arrays = *replay.arrays;
  replay.high_end_lists.assign(arrays.ladder_connection_weights.size(), 0);
  replay.high_end_starts.assign(arrays.ladder_own_weights.size() + kMaxLadderRungs, 0);
  for (std::uint32_t rung = 1; rung < replay.ladder->rung_count; ++rung) {
    const LadderRung& this_rung = replay.ladder->rungs[rung];
    const std::uint64_t* ends = arrays.ladder_connection_ends.data() + this_rung.first_connection;
    std::vector<std::uint32_t> order(this_rung.connection_count);
    ApplyAscendingIndexes(order);
    std::ranges::stable_sort(order, [ends](std::uint32_t first, std::uint32_t second) {
      return ToHighEnd(ends[first]) < ToHighEnd(ends[second]);
    });
    std::uint32_t* starts = replay.high_end_starts.data() + ToHighEndStartOffset(rung, this_rung.first_cell);
    for (const std::uint32_t connection : order) {
      ++starts[ToHighEnd(ends[connection]) + 1];
    }
    for (std::uint32_t cell = 0; cell < this_rung.cell_count; ++cell) {
      starts[cell + 1] += starts[cell];
    }
    for (std::uint32_t entry = 0; entry < this_rung.connection_count; ++entry) {
      replay.high_end_lists[this_rung.first_connection + entry] = order[entry];
    }
  }
}

bool BuildLadderReplay(const ReplayScene& scene, LadderReplay& replay) {
  PressureArrays& arrays = scene.prepared.arrays();
  replay.arrays = &arrays;
  replay.equations = &scene.prepared.equations;
  replay.scale = scene.scale.has_value() ? scene.scale->values.data() : nullptr;
  const auto rung_count = BuildPressureLadder(
      scene.prepared.equations,
      scene.scale.has_value() ? &scene.scale->values : nullptr,
      scene.prepared.buffers()
  );
  EXPECT_TRUE(rung_count.has_value());
  if (!rung_count.has_value()) {
    return false;
  }
  replay.ladder = &arrays.built_ladder;
  replay.equation_count = scene.prepared.equations.equation_count;
  replay.blob_count = static_cast<std::uint32_t>(scene.prepared.equations.blobs.size());
  BuildBlobsOfCells(replay);
  BuildHighEndLists(replay);
  replay.steps_arrays = {
      .equations = *scene.prepared.equations.arrays,
      .blobs = arrays.blobs.data(),
      .connection_scale = replay.scale,
      .rungs = arrays.built_ladder.rungs.data(),
      .own_weights = arrays.ladder_own_weights.data(),
      .connection_weights = arrays.ladder_connection_weights.data(),
      .connection_ends = arrays.ladder_connection_ends.data(),
      .member_lists = arrays.ladder_member_lists.data(),
      .coarse_cell_of_cell = arrays.ladder_coarse_cell_of_cell.data(),
      .blob_ends = arrays.ladder_blob_ends.data(),
      .terminal_cells = arrays.ladder_terminal_cells.data(),
      .high_end_lists = replay.high_end_lists.data(),
      .high_end_starts = replay.high_end_starts.data(),
      .direct_solve_factors = arrays.direct_solve_factors.data(),
  };
  return true;
}

// Replays the weights and own weights of every rung with the steps and compares them to the CPU's ladder.
void CheckWeights(const LadderReplay& replay, grid::ReplayLaunch launch, const std::string& name) {
  const PressureArrays& arrays = *replay.arrays;
  const EquationArrays& equations = *replay.equations->arrays;
  const std::uint32_t connection_count = equations.connection_count;
  std::vector<double> weights_zero(connection_count);
  std::vector<double> own_weights_zero(replay.equation_count);
  ApplyLaunch(connection_count, launch, [&](std::uint32_t item) {
    ApplyRungZeroConnectionWeightAt(replay.steps_arrays, item, weights_zero.data());
  });
  ApplyLaunch(replay.equation_count, launch, [&](std::uint32_t item) {
    own_weights_zero[item] = ComputeRungZeroOwnWeightOfEquation(replay.steps_arrays, item);
  });
  // The own weight of rung 0 as the CPU builds it: the squeeze allowance and the weights of the air ends in ascending
  // connection.
  std::vector<double> expected_own_zero(replay.equation_count);
  for (std::uint32_t equation = 0; equation < replay.equation_count; ++equation) {
    expected_own_zero[equation] = arrays.cell_equations.data()[equation].squeeze_allowance;
  }
  for (std::uint32_t index = 0; index < connection_count; ++index) {
    const CellConnection& connection = equations.connections[index];
    const double weight = ComputeLadderConnectionWeight(connection, replay.scale);
    if (connection.equation_low == kNoEquation && connection.equation_high != kNoEquation) {
      expected_own_zero[connection.equation_high] += weight;
    } else if (connection.equation_high == kNoEquation && connection.equation_low != kNoEquation) {
      expected_own_zero[connection.equation_low] += weight;
    }
  }
  CheckSameBits(own_weights_zero.data(), expected_own_zero.data(), replay.equation_count, name + " own weight, rung 0");
  for (std::uint32_t index = 0; index < connection_count; ++index) {
    ASSERT_EQ(
        weights_zero[index],
        equations.connections[index].flow_per_pressure
            * (replay.scale == nullptr ? 1.0 : replay.scale[equations.connections[index].face_piece_index.value])
    );
  }
  for (std::uint32_t rung = 1; rung < replay.ladder->rung_count; ++rung) {
    const LadderRung& this_rung = replay.ladder->rungs[rung];
    // The groups of members: the CPU's lists are grouped by coarse cell, so the starts follow from the counts.
    std::vector<std::uint32_t> group_starts(this_rung.cell_count + 1, 0);
    for (std::uint32_t lower = 0; lower < this_rung.lower_cell_count; ++lower) {
      const std::uint32_t coarse = arrays.ladder_coarse_cell_of_cell.data()[this_rung.first_member + lower];
      if (coarse != kNoCoarseCell) {
        ++group_starts[coarse + 1];
      }
    }
    for (std::uint32_t cell = 0; cell < this_rung.cell_count; ++cell) {
      group_starts[cell + 1] += group_starts[cell];
    }
    std::vector<double> own_weights(arrays.ladder_own_weights.size(), 0.0);
    LadderStepArrays steps = replay.steps_arrays;
    steps.own_weights = own_weights.data();
    const double* own_weights_below = rung == 1
        ? own_weights_zero.data()
        : arrays.ladder_own_weights.data() + replay.ladder->rungs[rung - 1].first_cell;
    Offers own_offers;
    ApplyLaunch(this_rung.cell_count, launch, [&](std::uint32_t item) {
      own_offers.Offer(ApplyCoarseOwnWeightAt(
          steps,
          arrays.ladder_member_lists.data() + this_rung.first_member,
          group_starts.data(),
          own_weights_below,
          replay.blob_of_cell[rung].data(),
          this_rung.first_cell,
          item
      ));
    });
    EXPECT_EQ(own_offers.smallest_key, kNoFailureKey) << name << " rung " << rung;
    CheckSameBits(
        own_weights.data() + this_rung.first_cell,
        arrays.ladder_own_weights.data() + this_rung.first_cell,
        this_rung.cell_count,
        name + " own weight, rung " + std::to_string(rung)
    );
    // The connections: the key of each lower connection, a stable order by key (the kept ones first), the groups.
    const bool is_lower_zero = rung == 1;
    const std::uint32_t lower_count =
        is_lower_zero ? connection_count : replay.ladder->rungs[rung - 1].connection_count;
    const std::uint32_t lower_first = is_lower_zero ? 0 : replay.ladder->rungs[rung - 1].first_connection;
    const std::uint64_t* lower_ends = arrays.ladder_connection_ends.data() + lower_first;
    const std::uint32_t* coarse_of_lower = arrays.ladder_coarse_cell_of_cell.data() + this_rung.first_member;
    std::vector<std::uint64_t> keys(lower_count);
    ApplyLaunch(lower_count, launch, [&](std::uint32_t item) {
      keys[item] = is_lower_zero ? ComputeCoarseConnectionKeyOfRungZeroAt(equations.connections, coarse_of_lower, item)
                                 : ComputeCoarseConnectionKeyAt(lower_ends, coarse_of_lower, item);
    });
    std::vector<std::uint32_t> order(lower_count);
    ApplyAscendingIndexes(order);
    std::ranges::stable_sort(order, [&keys](std::uint32_t first, std::uint32_t second) {
      return keys[first] < keys[second];
    });
    std::uint32_t kept_count = 0;
    while (kept_count < lower_count && keys[order[kept_count]] != kNoConnectionKey) {
      ++kept_count;
    }
    std::vector<std::uint32_t> starts;
    for (std::uint32_t entry = 0; entry < kept_count; ++entry) {
      if (entry == 0 || keys[order[entry]] != keys[order[entry - 1]]) {
        starts.push_back(entry);
      }
    }
    ASSERT_EQ(starts.size(), this_rung.connection_count) << name << " rung " << rung;
    // The same numbering as the GPU half does it: the kept count from the one entry that ends the kept run, the head
    // flags, their exclusive prefix sum, and each head writing its start.
    std::uint32_t replayed_kept_count = 0;
    ApplyLaunch(lower_count, launch, [&](std::uint32_t item) {
      if (ComputeIsLastKeptEntryAt(keys.data(), order.data(), lower_count, item)) {
        replayed_kept_count = item + 1;
      }
    });
    EXPECT_EQ(replayed_kept_count, kept_count) << name << " rung " << rung;
    std::vector<std::uint32_t> head_flags(lower_count);
    ApplyLaunch(lower_count, launch, [&](std::uint32_t item) {
      head_flags[item] = ComputeGroupHeadFlagAt(keys.data(), order.data(), replayed_kept_count, item);
    });
    std::vector<std::uint32_t> head_sums(lower_count + 1, 0);
    for (std::uint32_t entry = 0; entry < lower_count; ++entry) {
      head_sums[entry + 1] = head_sums[entry] + head_flags[entry];
    }
    std::vector<std::uint32_t> replayed_starts(head_sums[lower_count], 0);
    ApplyLaunch(lower_count, launch, [&](std::uint32_t item) {
      ApplyGroupStartAt(head_sums.data(), item, replayed_starts.data());
    });
    EXPECT_EQ(replayed_starts, starts) << name << " rung " << rung;
    std::vector<double> weights(arrays.ladder_connection_weights.size(), 0.0);
    std::vector<std::uint64_t> ends(arrays.ladder_connection_ends.size(), 0);
    steps.connection_weights = weights.data();
    steps.connection_ends = ends.data();
    const double* weights_below =
        is_lower_zero ? weights_zero.data() : arrays.ladder_connection_weights.data() + lower_first;
    Offers connection_offers;
    ApplyLaunch(this_rung.connection_count, launch, [&](std::uint32_t item) {
      const std::uint32_t end_entry = item + 1 < starts.size() ? starts[item + 1] : kept_count;
      connection_offers.Offer(ApplyCoarseConnectionAt(
          steps,
          weights_below,
          order.data(),
          keys.data(),
          replay.blob_of_cell[rung].data(),
          this_rung.first_connection,
          item,
          starts[item],
          end_entry
      ));
    });
    EXPECT_EQ(connection_offers.smallest_key, kNoFailureKey) << name << " rung " << rung;
    CheckSameBits(
        weights.data() + this_rung.first_connection,
        arrays.ladder_connection_weights.data() + this_rung.first_connection,
        this_rung.connection_count,
        name + " connection weight, rung " + std::to_string(rung)
    );
    for (std::uint32_t item = 0; item < this_rung.connection_count; ++item) {
      EXPECT_EQ(
          ends[this_rung.first_connection + item],
          arrays.ladder_connection_ends.data()[this_rung.first_connection + item]
      ) << name
        << " rung " << rung << " end " << item;
    }
  }
}

// Replays the terminal lists of the blobs and their direct-solve factors, and compares them to the CPU's.
void CheckTerminalBlobsAndFactors(const LadderReplay& replay, grid::ReplayLaunch launch, const std::string& name) {
  const PressureArrays& arrays = *replay.arrays;
  std::vector<LadderBlobEnd> blob_ends(replay.blob_count);
  std::vector<std::uint32_t> terminal_cells(arrays.ladder_terminal_cells.size(), 0);
  LadderStepArrays steps = replay.steps_arrays;
  steps.blob_ends = blob_ends.data();
  steps.terminal_cells = terminal_cells.data();
  std::uint32_t listed_before = 0;
  for (std::uint32_t rung = 1; rung < replay.ladder->rung_count; ++rung) {
    const std::uint32_t cell_count = FindCellCountOfRung(replay, rung);
    std::vector<std::uint32_t> cells_by_blob(cell_count);
    ApplyAscendingIndexes(cells_by_blob);
    const std::vector<std::uint32_t>& blob_of_cell = replay.blob_of_cell[rung];
    std::ranges::stable_sort(cells_by_blob, [&blob_of_cell](std::uint32_t first, std::uint32_t second) {
      return blob_of_cell[first] < blob_of_cell[second];
    });
    std::vector<std::uint32_t> first_of_group(replay.blob_count + 1, 0);
    for (std::uint32_t cell = 0; cell < cell_count; ++cell) {
      ++first_of_group[blob_of_cell[cell] + 1];
    }
    for (std::uint32_t blob = 0; blob < replay.blob_count; ++blob) {
      first_of_group[blob + 1] += first_of_group[blob];
    }
    std::vector<std::uint32_t> listed_sums(replay.blob_count + 1, 0);
    for (std::uint32_t blob = 0; blob < replay.blob_count; ++blob) {
      listed_sums[blob + 1] = listed_sums[blob] + ComputeTerminalCellCountOfBlobAt(first_of_group.data(), blob);
    }
    ApplyLaunch(replay.blob_count, launch, [&](std::uint32_t item) {
      ApplyTerminalBlobAt(
          steps,
          first_of_group.data(),
          cells_by_blob.data(),
          item,
          rung,
          listed_before + listed_sums[item]
      );
    });
    listed_before += listed_sums[replay.blob_count];
  }
  for (std::uint32_t blob = 0; blob < replay.blob_count; ++blob) {
    const LadderBlobEnd& expected = arrays.ladder_blob_ends.data()[blob];
    EXPECT_EQ(blob_ends[blob].terminal_rung, expected.terminal_rung) << name << " blob " << blob;
    EXPECT_EQ(blob_ends[blob].first_terminal_cell, expected.first_terminal_cell) << name << " blob " << blob;
    EXPECT_EQ(blob_ends[blob].cell_count, expected.cell_count) << name << " blob " << blob;
    for (std::uint32_t entry = 0; entry < expected.cell_count; ++entry) {
      EXPECT_EQ(
          terminal_cells[expected.first_terminal_cell + entry],
          arrays.ladder_terminal_cells.data()[expected.first_terminal_cell + entry]
      ) << name
        << " blob " << blob << " cell " << entry;
    }
  }
  // The factors: the CPU's offsets, one thread for each blob builds and factors its matrix.
  for (std::uint32_t blob = 0; blob < replay.blob_count; ++blob) {
    blob_ends[blob].factor_offset = arrays.ladder_blob_ends.data()[blob].factor_offset;
  }
  std::vector<double> factors(arrays.direct_solve_factors.size(), 0.0);
  steps.direct_solve_factors = factors.data();
  Offers factor_offers;
  ApplyLaunch(replay.blob_count, launch, [&](std::uint32_t item) {
    factor_offers.Offer(ApplyBlobFactorAt(steps, item));
  });
  EXPECT_EQ(factor_offers.smallest_key, kNoFailureKey) << name;
  CheckSameBits(
      factors.data(),
      arrays.direct_solve_factors.data(),
      replay.ladder->direct_solve_values_used,
      name + " factor"
  );
  EXPECT_GT(replay.ladder->direct_solve_values_used, 0U) << name;
}

// Replays a whole pass with the steps, in the order of the GPU half, and returns the result by equation.
std::vector<double>
ComputeReplayedPass(const LadderReplay& replay, const std::vector<double>& volume_error, grid::ReplayLaunch launch) {
  const PressureArrays& arrays = *replay.arrays;
  const EquationArrays& equations = *replay.equations->arrays;
  const BuiltLadder& ladder = *replay.ladder;
  const LadderStepArrays& steps = replay.steps_arrays;
  const std::uint32_t equation_count = replay.equation_count;
  const std::uint32_t blob_count = replay.blob_count;
  const std::uint32_t rung_count = ladder.rung_count;
  // The equations listed by blob (a stable sort), the run starts and their prefix sums.
  std::vector<std::uint32_t> order_by_blob(equation_count);
  ApplyAscendingIndexes(order_by_blob);
  std::ranges::stable_sort(order_by_blob, [&](std::uint32_t first, std::uint32_t second) {
    return equations.cell_equations[first].blob_index < equations.cell_equations[second].blob_index;
  });
  std::vector<std::uint32_t> first_of_blob(blob_count + 1, 0);
  for (std::uint32_t equation = 0; equation < equation_count; ++equation) {
    ++first_of_blob[equations.cell_equations[equation].blob_index + 1];
  }
  for (std::uint32_t blob = 0; blob < blob_count; ++blob) {
    first_of_blob[blob + 1] += first_of_blob[blob];
  }
  std::vector<std::uint32_t> run_index(equation_count + 1, 0);
  for (std::uint32_t position = 0; position < equation_count; ++position) {
    run_index[position + 1] = run_index[position]
        + (ComputeIsBlobRunStartAt(equations.cell_equations, order_by_blob.data(), position) ? 1U : 0U);
  }
  const auto compute_totals = [&](const std::vector<double>& values) {
    std::vector<double> partials(run_index[equation_count], 0.0);
    ApplyLaunch(equation_count, launch, [&](std::uint32_t position) {
      if (ComputeIsBlobRunStartAt(equations.cell_equations, order_by_blob.data(), position)) {
        partials[run_index[position]] = ComputeRunPartialOfBlobAt(
            equations.cell_equations,
            order_by_blob.data(),
            equation_count,
            values.data(),
            position
        );
      }
    });
    std::vector<double> totals(blob_count, 0.0);
    ApplyLaunch(blob_count, launch, [&](std::uint32_t blob) {
      totals[blob] =
          ComputeTotalOfBlobAt(partials.data(), run_index[first_of_blob[blob]], run_index[first_of_blob[blob + 1]]);
    });
    return totals;
  };
  const std::size_t vector_count = std::size_t{equation_count} + arrays.ladder_own_weights.size();
  std::vector<double> corrections(vector_count, 0.0);
  std::vector<double> errors(vector_count, 0.0);
  std::vector<double> diagonals(vector_count, 0.0);
  std::vector<double> applied(vector_count, 0.0);
  // Stage 1: the input errors.
  Offers input_offers;
  ApplyLaunch(equation_count, launch, [&](std::uint32_t item) {
    input_offers.Offer(CheckInputErrorAt(equations, volume_error.data(), item));
  });
  EXPECT_EQ(input_offers.smallest_key, kNoFailureKey);
  std::vector<double> values(equation_count, 0.0);
  ApplyLaunch(equation_count, launch, [&](std::uint32_t item) {
    ApplyVolumeErrorValueAt(equations, volume_error.data(), item, values.data());
  });
  std::vector<double> totals = compute_totals(values);
  Offers share_offers;
  ApplyLaunch(blob_count, launch, [&](std::uint32_t item) {
    share_offers.Offer(ApplyShareOfBlobAt(steps.blobs, item, totals.data()));
  });
  EXPECT_EQ(share_offers.smallest_key, kNoFailureKey);
  ApplyLaunch(equation_count, launch, [&](std::uint32_t item) {
    ApplyInputErrorAt(steps, volume_error.data(), totals.data(), item, errors.data());
  });
  const auto place_of_rung = [&](std::uint32_t rung) {
    return rung == 0 ? std::uint32_t{0} : equation_count + ladder.rungs[rung].first_cell;
  };
  // Stages 2 to 4: down.
  for (std::uint32_t rung = 0; rung < rung_count; ++rung) {
    const std::uint32_t cell_count = FindCellCountOfRung(replay, rung);
    const std::uint32_t place = place_of_rung(rung);
    ApplyLaunch(cell_count, launch, [&](std::uint32_t item) {
      ApplyDiagonalAt(steps, rung, item, diagonals.data());
    });
    ApplyLaunch(cell_count, launch, [&](std::uint32_t item) {
      ApplyDownCorrectionAt(
          steps,
          rung_count,
          rung,
          item,
          first_of_blob.data(),
          errors.data() + place,
          diagonals.data(),
          corrections.data() + place
      );
    });
    Offers terminal_offers;
    ApplyLaunch(blob_count, launch, [&](std::uint32_t item) {
      terminal_offers.Offer(ApplyTerminalBlobDownAt(
          steps,
          rung,
          item,
          errors.data() + place,
          diagonals.data(),
          corrections.data() + place
      ));
    });
    EXPECT_EQ(terminal_offers.smallest_key, kNoFailureKey);
    if (rung + 1 < rung_count) {
      ApplyLaunch(cell_count, launch, [&](std::uint32_t item) {
        ApplyEquationsOfCorrectionsAt(steps, rung, item, diagonals.data(), corrections.data() + place, applied.data());
      });
      ApplyLaunch(FindCellCountOfRung(replay, rung + 1), launch, [&](std::uint32_t item) {
        ApplyCoarseErrorAt(
            steps,
            rung + 1,
            item,
            errors.data() + place,
            applied.data(),
            errors.data() + place_of_rung(rung + 1)
        );
      });
    }
  }
  // Stage 5: up.
  for (std::uint32_t reverse_rung = rung_count; reverse_rung > 0; --reverse_rung) {
    const std::uint32_t rung = reverse_rung - 1;
    const std::uint32_t cell_count = FindCellCountOfRung(replay, rung);
    const std::uint32_t place = place_of_rung(rung);
    ApplyLaunch(cell_count, launch, [&](std::uint32_t item) {
      ApplyDiagonalAt(steps, rung, item, diagonals.data());
    });
    if (rung + 1 < rung_count) {
      ApplyLaunch(cell_count, launch, [&](std::uint32_t item) {
        ApplyCoarseCorrectionAt(
            steps,
            rung,
            item,
            corrections.data() + place_of_rung(rung + 1),
            corrections.data() + place
        );
      });
    }
    ApplyLaunch(cell_count, launch, [&](std::uint32_t item) {
      ApplyEquationsOfCorrectionsAt(steps, rung, item, diagonals.data(), corrections.data() + place, applied.data());
    });
    ApplyLaunch(cell_count, launch, [&](std::uint32_t item) {
      ApplyUpCorrectionAt(
          steps,
          rung_count,
          rung,
          item,
          first_of_blob.data(),
          errors.data() + place,
          diagonals.data(),
          applied.data(),
          corrections.data() + place
      );
    });
    ApplyLaunch(blob_count, launch, [&](std::uint32_t item) {
      ApplyTerminalBlobUpAt(
          steps,
          rung,
          item,
          errors.data() + place,
          diagonals.data(),
          applied.data(),
          corrections.data() + place
      );
    });
  }
  // Stage 6: the means of the corrections and the results.
  Offers result_offers;
  ApplyLaunch(equation_count, launch, [&](std::uint32_t item) {
    result_offers.Offer(CheckResultAt(equations, corrections.data(), item));
  });
  EXPECT_EQ(result_offers.smallest_key, kNoFailureKey);
  ApplyLaunch(equation_count, launch, [&](std::uint32_t item) {
    ApplyWeightedCorrectionValueAt(equations, corrections.data(), item, values.data());
  });
  std::vector<double> means = compute_totals(values);
  Offers mean_offers;
  ApplyLaunch(blob_count, launch, [&](std::uint32_t item) {
    mean_offers.Offer(ApplyResultMeanOfBlobAt(steps.blobs, item, means.data()));
  });
  EXPECT_EQ(mean_offers.smallest_key, kNoFailureKey);
  const std::size_t cell_place_count = std::size_t{equations.cell_block_count} * grid::kCellPlacesPerBlock;
  std::vector<double> pressure_change(cell_place_count, 0.0);
  ApplyLaunch(equation_count, launch, [&](std::uint32_t item) {
    ApplyResultAt(steps, means.data(), item, corrections.data(), pressure_change.data());
  });
  std::vector<double> by_equation(equation_count);
  for (std::uint32_t equation = 0; equation < equation_count; ++equation) {
    by_equation[equation] = pressure_change[equations.cell_equations[equation].cell_index.value];
  }
  return by_equation;
}

// The seed of the volume errors, a type of its own so that it is not mixed up with a count.
struct Seed {
  std::uint64_t value = 0;
};

// A volume error of each cell place of the grid, a pattern with both signs and no pattern of the size of a blob.
std::vector<double> BuildVolumeErrors(const PressureArrays& arrays, Seed seed) {
  const std::size_t cell_place_count = std::size_t{arrays.equation_arrays.cell_block_count} * grid::kCellPlacesPerBlock;
  std::mt19937_64 generator(seed.value);
  std::uniform_real_distribution<double> distribution(-1e-6, 1e-6);
  std::vector<double> volume_error(cell_place_count);
  for (double& value : volume_error) {
    value = distribution(generator);
  }
  return volume_error;
}

// Calls the CPU's pass on `volume_error` and returns the result by equation.
std::vector<double> ApplyCpuPass(const ReplayScene& scene, const std::vector<double>& volume_error) {
  auto input = BuildHeldCellValues<double>(scene.test_grid->grid, 0.0);
  auto output = BuildHeldCellValues<double>(scene.test_grid->grid, 0.0);
  EXPECT_TRUE(input.has_value() && output.has_value());
  if (!input.has_value() || !output.has_value()) {
    return {};
  }
  for (std::size_t place = 0; place < volume_error.size(); ++place) {
    input->values.data()[place] = volume_error[place];
  }
  const auto applied =
      ApplyPressureLadder(scene.prepared.equations, input->values, output->values, scene.prepared.buffers());
  EXPECT_TRUE(applied.has_value());
  std::vector<double> by_equation(scene.prepared.equations.equation_count);
  for (std::size_t equation = 0; equation < by_equation.size(); ++equation) {
    by_equation[equation] =
        output->values.data()[scene.prepared.arrays().cell_equations.data()[equation].cell_index.value];
  }
  return by_equation;
}

// Builds every scene of the test: the case of two size levels, the mixed-size scene, and the mixed-size scene with a
// scale.
std::vector<std::unique_ptr<ReplayScene>> BuildScenes() {
  std::vector<std::unique_ptr<ReplayScene>> scenes;
  auto two_size_levels = std::make_unique<ReplayScene>();
  EXPECT_TRUE(BuildTwoSizeLevelsCase(*two_size_levels));
  scenes.push_back(std::move(two_size_levels));
  for (const bool is_scaled : {false, true}) {
    auto mixed = std::make_unique<ReplayScene>();
    EXPECT_TRUE(BuildMixedCase(is_scaled, *mixed));
    scenes.push_back(std::move(mixed));
  }
  return scenes;
}

TEST(LadderStepsInEveryThreadOrder, Weights_AreTheCpuBits) {
  for (const std::unique_ptr<ReplayScene>& scene : BuildScenes()) {
    LadderReplay replay;
    ASSERT_TRUE(BuildLadderReplay(*scene, replay)) << scene->name;
    EXPECT_GE(replay.ladder->rung_count, 2U) << scene->name;
    for (const grid::ReplayLaunch launch : BuildLaunches()) {
      SCOPED_TRACE(scene->name + ": " + ToLaunchName(launch));
      CheckWeights(replay, launch, scene->name);
    }
  }
}

TEST(LadderStepsInEveryThreadOrder, TerminalBlobsAndFactors_AreTheCpuBits) {
  for (const std::unique_ptr<ReplayScene>& scene : BuildScenes()) {
    LadderReplay replay;
    ASSERT_TRUE(BuildLadderReplay(*scene, replay)) << scene->name;
    for (const grid::ReplayLaunch launch : BuildLaunches()) {
      SCOPED_TRACE(scene->name + ": " + ToLaunchName(launch));
      CheckTerminalBlobsAndFactors(replay, launch, scene->name);
    }
  }
}

TEST(LadderStepsInEveryThreadOrder, OnePass_IsTheCpuBits) {
  for (const std::unique_ptr<ReplayScene>& scene : BuildScenes()) {
    LadderReplay replay;
    ASSERT_TRUE(BuildLadderReplay(*scene, replay)) << scene->name;
    const std::vector<double> volume_error = BuildVolumeErrors(*replay.arrays, Seed{2026});
    const std::vector<double> expected = ApplyCpuPass(*scene, volume_error);
    ASSERT_EQ(expected.size(), replay.equation_count);
    double largest = 0.0;
    for (const double value : expected) {
      largest = std::max(largest, std::abs(value));
    }
    EXPECT_GT(largest, 0.0) << scene->name;
    for (const grid::ReplayLaunch launch : BuildLaunches()) {
      SCOPED_TRACE(scene->name + ": " + ToLaunchName(launch));
      const std::vector<double> replayed = ComputeReplayedPass(replay, volume_error, launch);
      ASSERT_EQ(replayed.size(), expected.size());
      CheckSameBits(replayed.data(), expected.data(), expected.size(), scene->name + " pass result");
    }
  }
}

TEST(LadderStepsInEveryThreadOrder, TwoOwnWeightsNotFinite_OfferTheSmallerKeyWhateverTheOrder) {
  // One equation of each blob of the mixed-size scene has an infinite squeeze allowance: both coarse cells of rung 1
  // that hold them fail in one stage. The replay keeps the smallest key in any thread order, which names the first
  // blob, as the CPU's build does.
  ReplayScene scene;
  ASSERT_TRUE(BuildMixedCase(false, scene));
  PressureArrays& arrays = scene.prepared.arrays();
  CellEquation* cell_equations = arrays.cell_equations.data();
  const std::uint32_t equation_count = scene.prepared.equations.equation_count;
  std::vector<bool> is_poisoned(scene.prepared.equations.blobs.size(), false);
  for (std::uint32_t equation = equation_count; equation > 0; --equation) {
    if (!is_poisoned[cell_equations[equation - 1].blob_index]) {
      is_poisoned[cell_equations[equation - 1].blob_index] = true;
      cell_equations[equation - 1].squeeze_allowance = std::numeric_limits<double>::infinity();
    }
  }
  ASSERT_TRUE(is_poisoned[0] && is_poisoned[1]);
  const auto cpu = BuildPressureLadder(scene.prepared.equations, nullptr, scene.prepared.buffers());
  ASSERT_FALSE(cpu.has_value());
  ASSERT_EQ(cpu.error().error, PressureError::kNotFinite);
  // The rung 1 of a ladder that did build: the same scene without the poison, for its coarse cells and members.
  ReplayScene clean;
  ASSERT_TRUE(BuildMixedCase(false, clean));
  LadderReplay replay;
  ASSERT_TRUE(BuildLadderReplay(clean, replay));
  const PressureArrays& clean_arrays = *replay.arrays;
  const LadderRung& rung_one = replay.ladder->rungs[1];
  std::vector<double> own_weights_zero(replay.equation_count);
  for (std::uint32_t equation = 0; equation < replay.equation_count; ++equation) {
    own_weights_zero[equation] = clean_arrays.cell_equations.data()[equation].squeeze_allowance;
  }
  for (std::uint32_t equation = equation_count; equation > 0; --equation) {
    const std::uint32_t blob = clean_arrays.cell_equations.data()[equation - 1].blob_index;
    if (is_poisoned[blob]) {
      own_weights_zero[equation - 1] = std::numeric_limits<double>::infinity();
      is_poisoned[blob] = false;
    }
  }
  std::vector<std::uint32_t> group_starts(rung_one.cell_count + 1, 0);
  for (std::uint32_t lower = 0; lower < rung_one.lower_cell_count; ++lower) {
    ++group_starts[clean_arrays.ladder_coarse_cell_of_cell.data()[rung_one.first_member + lower] + 1];
  }
  for (std::uint32_t cell = 0; cell < rung_one.cell_count; ++cell) {
    group_starts[cell + 1] += group_starts[cell];
  }
  for (const grid::ReplayLaunch launch : BuildLaunches()) {
    SCOPED_TRACE(ToLaunchName(launch));
    std::vector<double> own_weights(clean_arrays.ladder_own_weights.size(), 0.0);
    LadderStepArrays steps = replay.steps_arrays;
    steps.own_weights = own_weights.data();
    Offers offers;
    ApplyLaunch(rung_one.cell_count, launch, [&](std::uint32_t item) {
      offers.Offer(ApplyCoarseOwnWeightAt(
          steps,
          clean_arrays.ladder_member_lists.data(),
          group_starts.data(),
          own_weights_zero.data(),
          replay.blob_of_cell[1].data(),
          rung_one.first_cell,
          item
      ));
    });
    ASSERT_NE(offers.smallest_key, kNoFailureKey);
    EXPECT_EQ(offers.failure.error, PressureError::kNotFinite);
    EXPECT_EQ(offers.failure.cell_index.value, cpu.error().cell_index.value);
  }
}

TEST(LadderStepsInEveryThreadOrder, VolumeErrorsNotFinite_OfferTheFirstCellWhateverTheOrder) {
  ReplayScene scene;
  ASSERT_TRUE(BuildTwoSizeLevelsCase(scene));
  LadderReplay replay;
  ASSERT_TRUE(BuildLadderReplay(scene, replay));
  std::vector<double> volume_error = BuildVolumeErrors(*replay.arrays, Seed{2026});
  const EquationArrays& equations = *replay.equations->arrays;
  const std::uint32_t first_place = equations.cell_equations[5].cell_index.value;
  const std::uint32_t second_place = equations.cell_equations[40].cell_index.value;
  volume_error[first_place] = std::numeric_limits<double>::quiet_NaN();
  volume_error[second_place] = std::numeric_limits<double>::infinity();
  auto input = BuildHeldCellValues<double>(scene.test_grid->grid, 0.0);
  auto output = BuildHeldCellValues<double>(scene.test_grid->grid, 0.0);
  ASSERT_TRUE(input.has_value() && output.has_value());
  for (std::size_t place = 0; place < volume_error.size(); ++place) {
    input->values.data()[place] = volume_error[place];
  }
  const auto cpu =
      ApplyPressureLadder(scene.prepared.equations, input->values, output->values, scene.prepared.buffers());
  ASSERT_FALSE(cpu.has_value());
  EXPECT_EQ(cpu.error().error, PressureError::kBadInput);
  for (const grid::ReplayLaunch launch : BuildLaunches()) {
    SCOPED_TRACE(ToLaunchName(launch));
    Offers offers;
    ApplyLaunch(replay.equation_count, launch, [&](std::uint32_t item) {
      offers.Offer(CheckInputErrorAt(equations, volume_error.data(), item));
    });
    ASSERT_NE(offers.smallest_key, kNoFailureKey);
    EXPECT_EQ(offers.smallest_key, ToLadderInputFailureKey(first_place));
    EXPECT_EQ(offers.failure.error, cpu.error().error);
    EXPECT_EQ(offers.failure.cell_index.value, cpu.error().cell_index.value);
    EXPECT_EQ(offers.failure.cell_index.value, first_place);
  }
}

// The ids of the cells of every rung of a ladder, from the cells of the equations: rung 1 merges the size level of the
// smallest cell of the blobs above kMaxDirectSolveCells, each rung above the largest size level of its continuing
// cells.
std::vector<std::vector<std::uint64_t>> BuildCellIdsOfRungs(const LadderReplay& replay) {
  const PressureArrays& arrays = *replay.arrays;
  const EquationArrays& equations = *replay.equations->arrays;
  std::vector<std::uint32_t> equations_of_blobs(replay.blob_count, 0);
  for (std::uint32_t equation = 0; equation < replay.equation_count; ++equation) {
    ++equations_of_blobs[equations.cell_equations[equation].blob_index];
  }
  std::vector<std::vector<std::uint64_t>> ids(replay.ladder->rung_count);
  int merge_size_level = kNoMergeSizeLevel;
  for (std::uint32_t equation = 0; equation < replay.equation_count; ++equation) {
    ids[0].push_back(grid::ToCellId(equations.tables, equations.cell_equations[equation].cell_index).value);
    if (equations_of_blobs[equations.cell_equations[equation].blob_index] > kMaxDirectSolveCells) {
      merge_size_level = std::max(merge_size_level, ComputeSizeLevelOfCell(grid::CellId{.value = ids[0].back()}));
    }
  }
  for (std::uint32_t rung = 1; rung < replay.ladder->rung_count; ++rung) {
    const LadderRung& this_rung = replay.ladder->rungs[rung];
    ids[rung].assign(this_rung.cell_count, 0);
    int size_level = rung == 1 ? merge_size_level : 0;
    if (rung > 1) {
      for (std::uint32_t lower = 0; lower < this_rung.lower_cell_count; ++lower) {
        if (arrays.ladder_coarse_cell_of_cell.data()[this_rung.first_member + lower] != kNoCoarseCell) {
          size_level = std::max(size_level, ComputeSizeLevelOfCell(grid::CellId{.value = ids[rung - 1][lower]}));
        }
      }
    }
    for (std::uint32_t lower = 0; lower < this_rung.lower_cell_count; ++lower) {
      const std::uint32_t coarse = arrays.ladder_coarse_cell_of_cell.data()[this_rung.first_member + lower];
      if (coarse != kNoCoarseCell) {
        ids[rung][coarse] = ComputeMergedCellId(grid::CellId{.value = ids[rung - 1][lower]}, size_level).value;
      }
    }
  }
  return ids;
}

TEST(LadderStepsInEveryThreadOrder, NumberingOfRungsAboveOne_IsTheCpuNumbering) {
  // The integer stages of the GPU half that number rungs 2 and up: the flags of the continuing cells and their list,
  // the largest size level, the merged id and blob of each member, the flags of the new cells and the coarse cell of
  // each member. The sorts and prefix sums are the test's references. Compared with the numbering of the CPU's ladder.
  bool is_any_rung_above_one = false;
  for (const std::unique_ptr<ReplayScene>& scene : BuildScenes()) {
    LadderReplay replay;
    ASSERT_TRUE(BuildLadderReplay(*scene, replay)) << scene->name;
    const PressureArrays& arrays = *replay.arrays;
    const std::vector<std::vector<std::uint64_t>> ids = BuildCellIdsOfRungs(replay);
    for (std::uint32_t rung = 2; rung < replay.ladder->rung_count; ++rung) {
      is_any_rung_above_one = true;
      const LadderRung& this_rung = replay.ladder->rungs[rung];
      const std::uint32_t lower_count = this_rung.lower_cell_count;
      const std::vector<std::uint32_t>& blob_of_lower = replay.blob_of_cell[rung - 1];
      // The ends as the build has them when it numbers this rung: a blob that ended on a rung below has its terminal
      // rung, every other blob has 0.
      std::vector<LadderBlobEnd> blob_ends_so_far(replay.blob_count);
      for (std::uint32_t blob = 0; blob < replay.blob_count; ++blob) {
        blob_ends_so_far[blob] = arrays.ladder_blob_ends.data()[blob];
        if (blob_ends_so_far[blob].terminal_rung >= rung) {
          blob_ends_so_far[blob].terminal_rung = 0;
        }
      }
      for (const grid::ReplayLaunch launch : BuildLaunches()) {
        SCOPED_TRACE(scene->name + " rung " + std::to_string(rung) + ": " + ToLaunchName(launch));
        std::vector<std::uint32_t> flags(lower_count);
        ApplyLaunch(lower_count, launch, [&](std::uint32_t item) {
          flags[item] = ComputeContinuingFlagOfCellAt(blob_ends_so_far.data(), blob_of_lower.data(), item);
        });
        std::vector<std::uint32_t> continuing_sums(lower_count + 1, 0);
        for (std::uint32_t cell = 0; cell < lower_count; ++cell) {
          continuing_sums[cell + 1] = continuing_sums[cell] + flags[cell];
        }
        const std::uint32_t member_count = continuing_sums[lower_count];
        EXPECT_EQ(member_count, this_rung.member_count);
        std::vector<std::uint32_t> continuing(member_count, 0);
        ApplyLaunch(lower_count, launch, [&](std::uint32_t item) {
          ApplyContinuingCellAt(continuing_sums.data(), item, continuing.data());
        });
        std::vector<int> size_levels(member_count, 0);
        ApplyLaunch(member_count, launch, [&](std::uint32_t item) {
          size_levels[item] = ComputeSizeLevelOfContinuingMemberAt(ids[rung - 1].data(), continuing.data(), item);
        });
        const int merge_size_level = *std::ranges::max_element(size_levels);
        std::vector<std::uint64_t> merged_ids(member_count, 0);
        std::vector<std::uint64_t> blob_keys(member_count, 0);
        ApplyLaunch(member_count, launch, [&](std::uint32_t item) {
          ApplyMergedKeysAt(
              ids[rung - 1].data(),
              continuing.data(),
              blob_of_lower.data(),
              merge_size_level,
              item,
              merged_ids.data(),
              blob_keys.data()
          );
        });
        std::vector<std::uint32_t> sorted_members(member_count);
        ApplyAscendingIndexes(sorted_members);
        std::ranges::stable_sort(sorted_members, [&](std::uint32_t first, std::uint32_t second) {
          return std::pair(blob_keys[first], merged_ids[first]) < std::pair(blob_keys[second], merged_ids[second]);
        });
        std::vector<std::uint32_t> new_cell_flags(member_count);
        ApplyLaunch(member_count, launch, [&](std::uint32_t item) {
          new_cell_flags[item] = ComputeNewCellFlagAt(merged_ids.data(), blob_keys.data(), sorted_members.data(), item);
        });
        std::vector<std::uint32_t> cell_sums(member_count + 1, 0);
        for (std::uint32_t position = 0; position < member_count; ++position) {
          cell_sums[position + 1] = cell_sums[position] + new_cell_flags[position];
        }
        ASSERT_EQ(cell_sums[member_count], this_rung.cell_count);
        std::vector<std::uint32_t> coarse_of_lower(lower_count, kNoCoarseCell);
        std::vector<std::uint64_t> new_ids(this_rung.cell_count, 0);
        std::vector<std::uint32_t> blob_of_next(this_rung.cell_count, 0);
        ApplyLaunch(member_count, launch, [&](std::uint32_t item) {
          ApplyNextRungCellAt(
              merged_ids.data(),
              blob_keys.data(),
              sorted_members.data(),
              continuing.data(),
              cell_sums.data(),
              item,
              coarse_of_lower.data(),
              new_ids.data(),
              blob_of_next.data()
          );
        });
        for (std::uint32_t cell = 0; cell < lower_count; ++cell) {
          ASSERT_EQ(coarse_of_lower[cell], arrays.ladder_coarse_cell_of_cell.data()[this_rung.first_member + cell])
              << "lower cell " << cell;
        }
        EXPECT_EQ(new_ids, ids[rung]);
        EXPECT_EQ(blob_of_next, replay.blob_of_cell[rung]);
      }
    }
  }
  EXPECT_TRUE(is_any_rung_above_one) << "no scene has a rung above 1";
}

// The room of the direct solves as a plain loop of the rule: the factors are given out in ascending blob, and from the
// first blob that does not fit, no later blob with an unknown gets one.
struct ExpectedRoom {
  std::vector<std::uint32_t> factor_offsets;
  std::uint32_t blobs_without_direct_solve = 0;
};

ExpectedRoom BuildExpectedRoom(const std::vector<std::uint32_t>& values, std::uint32_t room) {
  ExpectedRoom expected;
  std::uint32_t used = 0;
  bool is_used_up = false;
  for (const std::uint32_t value : values) {
    if (value == 0) {
      expected.factor_offsets.push_back(used);
    } else if (!is_used_up && std::uint64_t{used} + value <= room) {
      expected.factor_offsets.push_back(used);
      used += value;
    } else {
      is_used_up = true;
      expected.factor_offsets.push_back(grid::kNoIndex);
      ++expected.blobs_without_direct_solve;
    }
  }
  return expected;
}

TEST(LadderStepsInEveryThreadOrder, DirectSolveRoom_IsTheRuleOfTheCpuInEveryRoom) {
  for (const std::unique_ptr<ReplayScene>& scene : BuildScenes()) {
    LadderReplay replay;
    ASSERT_TRUE(BuildLadderReplay(*scene, replay)) << scene->name;
    const PressureArrays& arrays = *replay.arrays;
    const std::uint32_t blob_count = replay.blob_count;
    // The values of each blob's factor, as the GPU half counts them.
    std::vector<std::uint32_t> values(blob_count, 0);
    for (std::uint32_t blob = 0; blob < blob_count; ++blob) {
      values[blob] = ComputeFactorValueCountOfBlobAt(replay.steps_arrays, blob);
    }
    const std::uint32_t total = std::accumulate(values.begin(), values.end(), 0U);
    ASSERT_GT(total, 0U) << scene->name;
    // The room of the CPU's ladder, the exact fit, one value short, the first blob only and no room.
    const std::vector<std::uint32_t> rooms = {
        static_cast<std::uint32_t>(arrays.direct_solve_factors.size()),
        total,
        total - 1,
        values[0],
        0,
    };
    for (const std::uint32_t room : rooms) {
      const ExpectedRoom expected = BuildExpectedRoom(values, room);
      for (const grid::ReplayLaunch launch : BuildLaunches()) {
        SCOPED_TRACE(scene->name + " room " + std::to_string(room) + ": " + ToLaunchName(launch));
        std::vector<std::uint32_t> value_sums(blob_count + 1, 0);
        for (std::uint32_t blob = 0; blob < blob_count; ++blob) {
          value_sums[blob + 1] = value_sums[blob] + values[blob];
        }
        std::vector<std::uint32_t> fit_values(blob_count, 0);
        std::uint32_t without_direct_solve = 0;
        ApplyLaunch(blob_count, launch, [&](std::uint32_t item) {
          if (!ApplyFactorRoomAt(values.data(), value_sums.data(), room, item, fit_values.data())) {
            ++without_direct_solve;
          }
        });
        EXPECT_EQ(without_direct_solve, expected.blobs_without_direct_solve);
        std::vector<std::uint32_t> fit_sums(blob_count + 1, 0);
        for (std::uint32_t blob = 0; blob < blob_count; ++blob) {
          fit_sums[blob + 1] = fit_sums[blob] + fit_values[blob];
        }
        std::vector<std::uint32_t> factor_offsets(blob_count, 0);
        ApplyLaunch(blob_count, launch, [&](std::uint32_t item) {
          factor_offsets[item] = ComputeFactorOffsetAt(values.data(), value_sums.data(), fit_sums.data(), room, item);
        });
        // A blob with no unknown has no factor to place: its offset is where the next one starts.
        EXPECT_EQ(factor_offsets, expected.factor_offsets);
      }
    }
    // The CPU's own ladder gave out the room the same way.
    const ExpectedRoom cpu_room =
        BuildExpectedRoom(values, static_cast<std::uint32_t>(arrays.direct_solve_factors.size()));
    for (std::uint32_t blob = 0; blob < blob_count; ++blob) {
      if (values[blob] != 0) {
        EXPECT_EQ(arrays.ladder_blob_ends.data()[blob].factor_offset, cpu_room.factor_offsets[blob]) << scene->name;
      }
    }
    EXPECT_EQ(replay.ladder->blobs_without_direct_solve, cpu_room.blobs_without_direct_solve) << scene->name;
  }
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::pressure
