// Functional test: the per-item steps that put blocking-material faces and sealed gas blobs in the GPU half of the
// equations' build, the ladder and the pressure solve, run as the GPU runs them, give what the CPU gives.
//
// The CPU half adds the faces to the balances of their cells by one walk over the list, scans every connection for the
// sums of a sealed gas blob, and scatters the pair weight of a face over rung 0. The GPU half cannot add to a cell that
// another thread owns, so each cell gathers the faces of its own face pieces (coupled_solve_steps.h), each blob sums
// the connections listed by blob, and each face writes its pair; the sums meet their terms in the CPU's order. This
// test replays those launches on the CPU, thread by thread, in launch order and in reverse, with the GPU's own number
// of threads and with seven threads that each take several items, on the scenes of pressure/testing/coupled_scenes.h,
// and compares every output bit for bit with what the CPU gives for the same scene. What is replayed, and against what:
//   the build         the material pass and the balances (BuildPressureEquations' arrays); the divisor and the right
//                     side of each blob, from the connections listed by blob (the CPU's scan); the choice of each
//                     connection and the blob of each (the CPU's blob_of_connection); the labels and classes
//   the ladder        rung 0: the weights of the connections and of the pairs that only faces make, their ends and the
//                     own weights, against what BuildPressureLadder wrote; rung 1: the keys of the rung 0 places (the
//                     pairs after the connections), their order and the weight of each coarse connection, against the
//                     rung 1 that BuildPressureLadder wrote
//   the solve         the operator (ApplyOperatorToDirection's product and its dot, the gas dot included); the cells'
//                     volume errors of the check (ComputeVolumeError); the correction, the material velocities, the
//                     blobs' pressures and equations (SolvePressure); the lowest failing item of each pass that the
//                     faces and the blobs added (the CPU's report where the CPU can be made to fail)
// The grouping of the connections by blob is this test's own host loop (base tests BuildGroupsByDestination): it is the
// same list. Not replayed: the sorts, groupings and prefix sums of base (base tests them) and the scalars of the loop.
//
// Which wrong GPU half each test rejects: a thread that adds the faces of its cell in another order than ascending
// piece and input order gives other bits in the balances, the operator or the rung-0 sums; a blob sum read from the
// list with other partials than the scan's (a running sum over a blob whose connections lie in three cell blocks, the
// scene "gas across blocks") gives other bits in D, r or the pressure of a blob; a join that misses the hub of a blob,
// or a face with two solved ends, gives another label; a rank offer that forgets the blob connection gives another
// class; a failing item whose key is not the smallest gives another failure in the reverse order.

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
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/tree_sum.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/thread_replay.h"
#include "fluidity/pressure/cell_equation_math.h"
#include "fluidity/pressure/coupled_solve_pieces.h"
#include "fluidity/pressure/coupled_solve_steps.h"
#include "fluidity/pressure/label_propagation.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_equations_steps.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_ladder.h"
#include "fluidity/pressure/pressure_ladder_steps.h"
#include "fluidity/pressure/pressure_solve.h"
#include "fluidity/pressure/pressure_solve_internal.h"
#include "fluidity/pressure/pressure_solve_steps.h"
#include "fluidity/pressure/pressure_status_record.h"
#include "fluidity/pressure/solve_pieces_steps.h"
#include "fluidity/pressure/testing/box_scenes.h"
#include "fluidity/pressure/testing/coupled_scenes.h"
#include "fluidity/pressure/testing/held_values.h"

namespace fluidity::pressure {
namespace {

// clang-tidy: a test expands one branch for each EXPECT_ macro, so a loop of checks counts as complex.
// NOLINTBEGIN(readability-function-cognitive-complexity)

// The launches of a replay: the GPU's own number of threads (0) and 7 threads, in launch order and in reverse.
constexpr std::array<std::size_t, 2> kThreadCounts = {0, 7};

template <typename Replay>
void ApplyEveryLaunch(Replay replay) {
  for (const grid::LaunchOrder order : grid::kLaunchOrders) {
    for (const std::size_t thread_count : kThreadCounts) {
      replay(grid::ReplayLaunch{.order = order, .thread_count = thread_count});
    }
  }
}

template <typename Step>
void ApplyItemsOfLaunch(std::size_t item_count, grid::ReplayLaunch launch, Step step) {
  grid::ApplyEveryThreadOfLaunch(item_count, launch, [&step](std::size_t item) {
    step(static_cast<std::uint32_t>(item));
    return true;
  });
}

std::string BuildLaunchName(const std::string& scene, grid::ReplayLaunch launch) {
  return scene + (launch.order == grid::LaunchOrder::kForward ? ", forward, " : ", reverse, ")
      + std::to_string(launch.thread_count) + " threads";
}

// One built scene: its equations on the CPU and the copies of what the replays read.
struct Built {
  std::unique_ptr<CoupledScene> scene;
  std::expected<PressureEquations, PressureFailure> equations = std::unexpected(PressureFailure{});
  EquationInputs inputs;
  EquationCall call;  // What the build's steps read, over the scene's arrays.
  PressureBuffers* buffers = nullptr;
  std::uint32_t cell_place_count = 0;
  std::uint32_t face_place_count = 0;
};

std::vector<std::unique_ptr<Built>> BuildAll() {
  std::vector<std::unique_ptr<Built>> all;
  for (std::unique_ptr<CoupledScene>& scene : BuildCoupledScenes()) {
    auto built = std::make_unique<Built>();
    built->scene = std::move(scene);
    const CoupledScene& coupled = *built->scene;
    built->inputs = coupled.inputs();
    built->buffers = coupled.scene().held.buffers.get();
    built->equations = BuildPressureEquations(built->inputs, *built->buffers);
    built->cell_place_count = coupled.scene().block_count * 64;
    built->face_place_count = coupled.scene().block_count * 240;
    if (built->equations.has_value()) {
      const EquationArrays& record = *built->equations->arrays;
      built->call.tables = record.tables;
      built->call.cell_place_count = built->cell_place_count;
      built->call.equation_count = record.equation_count;
      built->call.cells = built->inputs.geometry.cells->data();
      built->call.face_pieces = built->inputs.geometry.face_pieces->data();
      built->call.velocity_before_pressure = built->inputs.velocity_before_pressure->data();
      built->call.equation_of_cell = record.equation_of_cell;
      built->call.step_duration = built->inputs.geometry.step_duration;
      built->call.blocking_material_faces = built->inputs.blocking_material_faces.data();
      built->call.blocking_material_face_count =
          static_cast<std::uint32_t>(built->inputs.blocking_material_faces.size());
      // What the connection pass reads, beside the faces: the densities, the carried pressures and the gas group.
      built->call.mixture_density = built->inputs.mixture_density->data();
      built->call.carried_pressure = built->inputs.carried_pressure->data();
      built->call.bulk_stiffness = built->inputs.bulk_stiffness->data();
      built->call.material_boundaries = built->inputs.material_boundaries.data();
      built->call.material_boundary_count = static_cast<std::uint32_t>(built->inputs.material_boundaries.size());
      built->call.surface_tension_with_air = built->inputs.surface_tension_with_air;
      built->call.lightest_density = built->inputs.lightest_density;
      if (built->inputs.sealed_gas_blob_of_cell != nullptr) {
        built->call.sealed_gas_blob_of_cell = built->inputs.sealed_gas_blob_of_cell->data();
        built->call.gas_pressure_above_background = built->inputs.gas_pressure_above_background->data();
        built->call.sealed_gas_blob_count = static_cast<std::uint32_t>(built->inputs.sealed_gas_blobs.size());
      }
    }
    all.push_back(std::move(built));
  }
  return all;
}

bool ComputeIsSameWord(double first, double second) {
  return std::bit_cast<std::uint64_t>(first) == std::bit_cast<std::uint64_t>(second);
}

// The connections listed by sealed gas blob, as BuildGroupsByDestination lists them: ascending blob, each blob's
// connections in ascending index, with the group of the connections that lead to no blob last, and the first position
// of each blob (blob_count + 2 entries).
struct BlobLists {
  std::vector<std::uint32_t> order;
  std::vector<std::uint32_t> starts;
};

BlobLists BuildBlobLists(const Built& built, grid::ReplayLaunch launch) {
  const EquationArrays& record = *built.equations->arrays;
  const std::uint32_t blob_count = record.sealed_gas_blob_count;
  if (blob_count == 0) {
    return {.order = {}, .starts = {0, 0}};
  }
  std::vector<std::uint32_t> destinations(record.connection_count, 0);
  ApplyItemsOfLaunch(record.connection_count, launch, [&](std::uint32_t item) {
    destinations[item] =
        ComputeBlobDestinationOfConnectionAt(record.connections, record.blob_of_connection, blob_count, item);
  });
  BlobLists lists;
  lists.starts.assign(std::size_t{blob_count} + 2, 0);
  for (const std::uint32_t destination : destinations) {
    ++lists.starts[std::size_t{destination} + 1];
  }
  for (std::size_t group = 0; group <= blob_count; ++group) {
    lists.starts[group + 1] += lists.starts[group];
  }
  lists.order.assign(destinations.size(), 0);
  std::vector<std::uint32_t> cursor(lists.starts.size() - 1, 0);
  for (std::size_t group = 0; group < cursor.size(); ++group) {
    cursor[group] = lists.starts[group];
  }
  for (std::uint32_t connection = 0; connection < destinations.size(); ++connection) {
    lists.order[cursor[destinations[connection]]++] = connection;
  }
  return lists;
}

// ---- The build of the equations ----

TEST(CoupledBuild, MaterialPassAndBalances_EveryThreadOrder_MatchTheCpu) {
  const std::vector<std::unique_ptr<Built>> all = BuildAll();
  ASSERT_EQ(all.size(), 6U);
  for (const std::unique_ptr<Built>& built : all) {
    ASSERT_TRUE(built->equations.has_value()) << built->scene->name;
    const EquationArrays& record = *built->equations->arrays;
    const PressureArrays& arrays = ToPressureArrays(*built->buffers);
    const std::uint32_t face_count = record.material_face_count;
    ApplyEveryLaunch([&](grid::ReplayLaunch launch) {
      const std::string description = BuildLaunchName(built->scene->name, launch);
      std::vector<ConnectionCoefficients> coefficients(face_count);
      std::vector<std::uint32_t> end_low(face_count, kNoEquation);
      std::vector<std::uint32_t> end_high(face_count, kNoEquation);
      std::vector<double> flow_low(face_count, 0.0);
      std::vector<double> flow_high(face_count, 0.0);
      ApplyItemsOfLaunch(face_count, launch, [&](std::uint32_t face) {
        EXPECT_EQ(
            ApplyMaterialFaceAt(
                built->call,
                face,
                coefficients.data(),
                end_low.data(),
                end_high.data(),
                flow_low.data(),
                flow_high.data()
            ),
            kNoFailureKey
        );
      });
      for (std::uint32_t face = 0; face < face_count; ++face) {
        EXPECT_TRUE(ComputeIsSameWord(
            coefficients[face].flow_per_pressure,
            record.material_face_coefficients[face].flow_per_pressure
        )) << description;
        EXPECT_TRUE(ComputeIsSameWord(
            coefficients[face].velocity_per_pressure,
            record.material_face_coefficients[face].velocity_per_pressure
        )) << description;
        EXPECT_EQ(end_low[face], record.material_face_end_low[face]) << description;
        EXPECT_EQ(end_high[face], record.material_face_end_high[face]) << description;
        EXPECT_TRUE(ComputeIsSameWord(flow_low[face], arrays.blocking_material_list_end_flows[0].data()[face]))
            << description;
        EXPECT_TRUE(ComputeIsSameWord(flow_high[face], arrays.blocking_material_list_end_flows[1].data()[face]))
            << description;
      }
      // The balances: the pieces of each cell, then its faces, from the squeeze allowance and 0.
      std::vector<CellEquation> replayed(record.equation_count);
      for (std::uint32_t equation = 0; equation < record.equation_count; ++equation) {
        replayed[equation] = record.cell_equations[equation];
      }
      for (CellEquation& equation : replayed) {
        equation.flow_imbalance_before_pressure = 0.0;
        equation.own_weight = equation.squeeze_allowance;
      }
      ApplyItemsOfLaunch(record.equation_count, launch, [&](std::uint32_t equation) {
        const BalanceResult balanced = ApplyPiecesToBalanceOfEquation(
            built->call,
            record.connections,
            record.connection_count,
            equation,
            replayed.data()
        );
        EXPECT_EQ(balanced.error, PressureError::kNone);
      });
      ApplyItemsOfLaunch(record.equation_count, launch, [&](std::uint32_t equation) {
        ApplyMaterialFacesToBalanceOfEquation(record, flow_low.data(), flow_high.data(), equation, replayed.data());
      });
      for (std::uint32_t equation = 0; equation < record.equation_count; ++equation) {
        EXPECT_TRUE(ComputeIsSameWord(
            replayed[equation].flow_imbalance_before_pressure,
            record.cell_equations[equation].flow_imbalance_before_pressure
        )) << description
           << " equation " << equation;
        EXPECT_TRUE(ComputeIsSameWord(replayed[equation].own_weight, record.cell_equations[equation].own_weight))
            << description << " equation " << equation;
      }
    });
  }
}

TEST(CoupledBuild, SealedGasBlobSumsFromLists_EveryThreadOrder_MatchTheScan) {
  const std::vector<std::unique_ptr<Built>> all = BuildAll();
  std::size_t scene_with_blobs_count = 0;
  for (const std::unique_ptr<Built>& built : all) {
    ASSERT_TRUE(built->equations.has_value()) << built->scene->name;
    const EquationArrays& record = *built->equations->arrays;
    const std::uint32_t blob_count = record.sealed_gas_blob_count;
    scene_with_blobs_count += blob_count > 0 ? 1U : 0U;
    ApplyEveryLaunch([&](grid::ReplayLaunch launch) {
      const std::string description = BuildLaunchName(built->scene->name, launch);
      const BlobLists lists = BuildBlobLists(*built, launch);
      EquationArrays listed = record;
      listed.blob_connection_order = lists.order.data();
      listed.blob_connection_starts = lists.starts.data();
      std::vector<double> divisors(blob_count, 0.0);
      std::vector<double> right_sides(blob_count, 0.0);
      ApplyItemsOfLaunch(blob_count, launch, [&](std::uint32_t blob) {
        EXPECT_EQ(
            ApplySealedGasBlobAt(
                listed,
                record.sealed_gas_blobs,
                built->call.step_duration,
                blob,
                divisors.data(),
                right_sides.data()
            ),
            kNoFailureKey
        );
      });
      for (std::uint32_t blob = 0; blob < blob_count; ++blob) {
        EXPECT_TRUE(ComputeIsSameWord(divisors[blob], record.sealed_gas_divisors[blob]))
            << description << " blob " << blob;
        EXPECT_TRUE(ComputeIsSameWord(right_sides[blob], record.sealed_gas_right_sides[blob]))
            << description << " blob " << blob;
        // The hub of a blob is the liquid equation of its lowest connection.
        std::uint32_t expected_hub = kNoEquation;
        for (std::uint32_t index = 0; index < record.connection_count && expected_hub == kNoEquation; ++index) {
          if (record.blob_of_connection[record.connections[index].face_piece_index.value] == blob) {
            expected_hub = ComputeLiquidEquationOfConnection(record.connections[index]);
          }
        }
        EXPECT_EQ(ComputeHubOfSealedGasBlobAt(listed, blob), expected_hub) << description << " blob " << blob;
      }
    });
  }
  EXPECT_EQ(scene_with_blobs_count, 4U);
}

// The weights of the connections of blob 0 in ascending index, the cell block of each, and the divisor of the blob
// by one running sum over the weights and by the per-group rule (the partial of each cell block, then the tree).
struct BlobWeightSums {
  std::vector<double> weights;
  std::vector<std::uint32_t> blocks;
  double running_sum = 0.0;
  double group_sum = 0.0;
};

BlobWeightSums ComputeWeightSumsOfBlobZero(const EquationArrays& record) {
  BlobWeightSums sums;
  for (std::uint32_t index = 0; index < record.connection_count; ++index) {
    const CellConnection& connection = record.connections[index];
    if (record.blob_of_connection[connection.face_piece_index.value] == 0) {
      sums.weights.push_back(connection.flow_per_pressure);
      sums.blocks.push_back(grid::ToCellBlockIndex(connection.face_piece_index).value);
    }
  }
  for (const double weight : sums.weights) {
    sums.running_sum = sums.running_sum + weight;
  }
  std::vector<double> partials;
  for (std::size_t position = 0; position < sums.weights.size(); ++position) {
    if (position == 0 || sums.blocks[position] != sums.blocks[position - 1]) {
      partials.push_back(0.0);
    }
    partials.back() = partials.back() + sums.weights[position];
  }
  sums.group_sum = math::TreeSumOf(partials.size(), [&partials](std::size_t index) {
    return partials[index];
  });
  return sums;
}

TEST(CoupledBuild, GasAcrossBlocks_ConnectionsLieInThreeBlocksAndAPlainSumGivesOtherBits) {
  const std::vector<std::unique_ptr<Built>> all = BuildAll();
  const Built& built = *all[5];
  ASSERT_EQ(built.scene->name, "gas across blocks");
  ASSERT_TRUE(built.equations.has_value());
  const EquationArrays& record = *built.equations->arrays;
  const BlobWeightSums sums = ComputeWeightSumsOfBlobZero(record);
  ASSERT_EQ(sums.weights.size(), 12U);
  std::vector<std::uint32_t> distinct_blocks = sums.blocks;
  distinct_blocks.erase(std::ranges::unique(distinct_blocks).begin(), distinct_blocks.end());
  EXPECT_EQ(distinct_blocks.size(), 3U);
  // The scene is made so that the two sums differ: a GPU half that summed a blob's list as one running sum would give
  // the other bits in the divisor, the right side and every product that uses them.
  EXPECT_FALSE(ComputeIsSameWord(sums.running_sum, sums.group_sum))
      << "running sum " << sums.running_sum << " against per-block partials then tree " << sums.group_sum;
  // The divisor of the CPU is the squeeze allowance of the blob plus the group sum, not the running sum.
  EXPECT_TRUE(std::isfinite(record.sealed_gas_divisors[0]));
}

TEST(CoupledBuild, ConnectionChoiceAndBlobOfEachConnection_EveryThreadOrder_MatchTheCpu) {
  const std::vector<std::unique_ptr<Built>> all = BuildAll();
  std::size_t blob_connection_count = 0;
  for (const std::unique_ptr<Built>& built : all) {
    ASSERT_TRUE(built->equations.has_value()) << built->scene->name;
    const EquationArrays& record = *built->equations->arrays;
    const bool has_blobs = record.sealed_gas_blob_count > 0;
    ApplyEveryLaunch([&](grid::ReplayLaunch launch) {
      const std::string description = BuildLaunchName(built->scene->name, launch);
      std::vector<std::uint32_t> flags(built->face_place_count, 0xDEADU);
      std::vector<std::uint32_t> blob_of_connection(built->face_place_count, 0xDEADU);
      std::uint64_t smallest_key = kNoFailureKey;
      ApplyItemsOfLaunch(built->face_place_count, launch, [&](std::uint32_t face_place) {
        smallest_key = std::min(
            smallest_key,
            ApplyConnectionChoiceAt(
                built->call,
                face_place,
                flags.data(),
                has_blobs ? blob_of_connection.data() : nullptr
            )
        );
      });
      EXPECT_EQ(smallest_key, kNoFailureKey) << description;
      for (std::uint32_t face_place = 0; face_place < built->face_place_count; ++face_place) {
        const CellConnection* connection = FindConnectionAt(record.connections, record.connection_count, face_place);
        EXPECT_EQ(flags[face_place], connection != nullptr ? 1U : 0U) << description << " face " << face_place;
        if (has_blobs) {
          EXPECT_EQ(blob_of_connection[face_place], record.blob_of_connection[face_place])
              << description << " face " << face_place;
          blob_connection_count += blob_of_connection[face_place] != kNoBlob ? 1U : 0U;
        }
      }
    });
  }
  // The scenes with blobs have 4, 4, 2 and 12 connections that lead to a blob, each met in the 4 launches.
  EXPECT_EQ(blob_connection_count, std::size_t{4} * (4 + 4 + 2 + 12));
}

TEST(CoupledBuild, LabelsAndClasses_EveryThreadOrder_MatchTheBlobs) {
  const std::vector<std::unique_ptr<Built>> all = BuildAll();
  for (const std::unique_ptr<Built>& built : all) {
    ASSERT_TRUE(built->equations.has_value()) << built->scene->name;
    const EquationArrays& record = *built->equations->arrays;
    const std::uint32_t equation_count = record.equation_count;
    ApplyEveryLaunch([&](grid::ReplayLaunch launch) {
      const std::string description = BuildLaunchName(built->scene->name, launch);
      const BlobLists lists = BuildBlobLists(*built, launch);
      EquationArrays listed = record;
      listed.blob_connection_order = lists.order.data();
      listed.blob_connection_starts = lists.starts.data();
      std::vector<std::uint32_t> hubs(record.sealed_gas_blob_count, kNoEquation);
      ApplyItemsOfLaunch(record.sealed_gas_blob_count, launch, [&](std::uint32_t blob) {
        hubs[blob] = ComputeHubOfSealedGasBlobAt(listed, blob);
      });
      std::vector<std::uint32_t> labels(equation_count);
      for (std::uint32_t equation = 0; equation < equation_count; ++equation) {
        labels[equation] = equation;
      }
      const PlainLabelLowering lowering{.labels = labels.data()};
      bool is_changed = true;
      for (std::uint32_t pass = 0; pass < equation_count + 2 && is_changed; ++pass) {
        is_changed = false;
        ApplyItemsOfLaunch(record.connection_count, launch, [&](std::uint32_t index) {
          is_changed = ApplyJoinedConnectionAt(labels.data(), record.connections[index], lowering) || is_changed;
        });
        ApplyItemsOfLaunch(record.material_face_count, launch, [&](std::uint32_t face) {
          is_changed = ApplyMaterialFaceJoinAt(
                           labels.data(),
                           record.material_face_end_low[face],
                           record.material_face_end_high[face],
                           lowering
                       )
              || is_changed;
        });
        if (record.sealed_gas_blob_count > 0) {
          ApplyItemsOfLaunch(record.connection_count, launch, [&](std::uint32_t index) {
            is_changed = ApplySealedGasJoinAt(
                             labels.data(),
                             record.connections[index],
                             record.blob_of_connection,
                             hubs.data(),
                             lowering
                         )
                || is_changed;
          });
        }
        ApplyItemsOfLaunch(equation_count, launch, [&](std::uint32_t equation) {
          is_changed = ApplyPointerJump(labels.data(), equation) || is_changed;
        });
      }
      EXPECT_FALSE(is_changed) << description;
      // The label of an equation is the lowest equation of its blob, and the blobs number their roots in order.
      for (std::uint32_t equation = 0; equation < equation_count; ++equation) {
        const std::uint32_t blob = record.cell_equations[equation].blob_index;
        std::uint32_t lowest = equation;
        for (std::uint32_t other = 0; other < equation; ++other) {
          lowest = record.cell_equations[other].blob_index == blob ? std::min(lowest, other) : lowest;
        }
        EXPECT_EQ(labels[equation], lowest) << description << " equation " << equation;
      }
      // The classes: the smallest rank any connection, face or cell offers to the blob.
      const std::size_t blob_count = built->equations->blobs.size();
      std::vector<std::uint32_t> ranks(blob_count, ToBlobRank(BlobClass::kSealed));
      ApplyItemsOfLaunch(record.connection_count, launch, [&](std::uint32_t index) {
        std::uint32_t blob = kNoBlob;
        const std::uint32_t rank = ComputeBlobRankOfConnectionAt(
            record.connections[index],
            record.cell_equations,
            record.sealed_gas_blob_count > 0 ? record.blob_of_connection : nullptr,
            &blob
        );
        if (blob != kNoBlob) {
          ranks[blob] = std::min(ranks[blob], rank);
        }
      });
      ApplyItemsOfLaunch(record.material_face_count, launch, [&](std::uint32_t face) {
        const std::uint32_t blob = ComputeBlobOfMaterialFaceAt(record, record.cell_equations, face);
        if (blob != kNoBlob) {
          ranks[blob] = std::min(ranks[blob], ToBlobRank(BlobClass::kHasReferencePressure));
        }
      });
      for (std::uint32_t equation = 0; equation < equation_count; ++equation) {
        if (record.cell_equations[equation].squeeze_allowance > 0.0) {
          const std::uint32_t blob = record.cell_equations[equation].blob_index;
          ranks[blob] = std::min(ranks[blob], ToBlobRank(BlobClass::kCanBeSqueezed));
        }
      }
      for (std::size_t blob = 0; blob < blob_count; ++blob) {
        EXPECT_EQ(ToBlobClass(ranks[blob]), built->equations->blobs[blob].blob_class)
            << description << " blob " << blob;
      }
    });
  }
}

// ---- The operator, the correction and the check of the solve ----

std::vector<double> BuildDirection(const Built& built, std::uint32_t seed) {
  const EquationArrays& record = *built.equations->arrays;
  std::vector<double> direction(built.cell_place_count, 0.0);
  for (std::uint32_t equation = 0; equation < record.equation_count; ++equation) {
    const double wave = std::sin(0.7 * static_cast<double>(equation + seed) + 0.3 * static_cast<double>(seed));
    direction[record.cell_equations[equation].cell_index.value] = 3.0 * wave + 0.25 * static_cast<double>(seed);
  }
  return direction;
}

// d . q of the cells (the unit of the product of their values): the product of the direction and of `product` in every
// equation cell and 0 elsewhere, one partial for each cell block in ascending place, then the tree over the blocks, as
// the CPU's ComputeDotOfCells takes it.
double
ComputeLocalDotOfProduct(const Built& built, const std::vector<double>& direction, const std::vector<double>& product) {
  const EquationArrays& record = *built.equations->arrays;
  std::vector<double> products(built.cell_place_count, 0.0);
  for (std::uint32_t equation = 0; equation < record.equation_count; ++equation) {
    const std::uint32_t place = record.cell_equations[equation].cell_index.value;
    products[place] = direction[place] * product[place];
  }
  const std::size_t block_count = built.cell_place_count / 64;
  std::vector<double> partials(block_count, 0.0);
  for (std::size_t place = 0; place < products.size(); ++place) {
    partials[place / 64] = partials[place / 64] + products[place];
  }
  return math::TreeSumOf(block_count, [&partials](std::size_t block) {
    return partials[block];
  });
}

TEST(CoupledSolve, OperatorTerms_EveryThreadOrder_MatchTheCpuProduct) {
  const std::vector<std::unique_ptr<Built>> all = BuildAll();
  for (const std::unique_ptr<Built>& built : all) {
    ASSERT_TRUE(built->equations.has_value()) << built->scene->name;
    const EquationArrays& record = *built->equations->arrays;
    const std::vector<double> direction = BuildDirection(*built, 3);
    std::vector<double> expected_product(built->cell_place_count, 0.0);
    const std::expected<double, PressureFailure> expected_dot =
        ApplyOperatorToDirection(*built->equations, direction.data(), expected_product.data(), *built->buffers);
    ASSERT_TRUE(expected_dot.has_value()) << built->scene->name;
    ApplyEveryLaunch([&](grid::ReplayLaunch launch) {
      const std::string description = BuildLaunchName(built->scene->name, launch);
      const BlobLists lists = BuildBlobLists(*built, launch);
      EquationArrays listed = record;
      listed.blob_connection_order = lists.order.data();
      listed.blob_connection_starts = lists.starts.data();
      std::vector<double> product(built->cell_place_count, 0.0);
      ApplyItemsOfLaunch(record.equation_count, launch, [&](std::uint32_t equation) {
        EXPECT_EQ(ApplyLocalProductAt(listed, direction.data(), equation, product.data()).failure_key, kNoFailureKey);
      });
      ApplyItemsOfLaunch(record.equation_count, launch, [&](std::uint32_t equation) {
        EXPECT_EQ(
            ApplyMaterialFaceTermsAt(listed, direction.data(), equation, product.data()).failure_key,
            kNoFailureKey
        );
      });
      const double local_dot = ComputeLocalDotOfProduct(*built, direction, product);
      std::vector<double> gas_sums(record.sealed_gas_blob_count, 0.0);
      std::vector<double> gas_ratios(record.sealed_gas_blob_count, 0.0);
      ApplyItemsOfLaunch(record.sealed_gas_blob_count, launch, [&](std::uint32_t blob) {
        ApplySealedGasRatioAt(listed, direction.data(), blob, gas_sums.data(), gas_ratios.data());
      });
      if (record.sealed_gas_blob_count > 0) {
        ApplyItemsOfLaunch(record.equation_count, launch, [&](std::uint32_t equation) {
          EXPECT_EQ(
              ApplySealedGasTermAt(listed, gas_ratios.data(), equation, product.data()).failure_key,
              kNoFailureKey
          );
        });
      }
      for (std::uint32_t equation = 0; equation < record.equation_count; ++equation) {
        const std::uint32_t cell_place = record.cell_equations[equation].cell_index.value;
        EXPECT_TRUE(ComputeIsSameWord(product[cell_place], expected_product[cell_place]))
            << description << " cell " << cell_place << ": " << product[cell_place] << " against "
            << expected_product[cell_place];
      }
      // d . A d is the dot of the cells, taken before the blobs' terms, less the part that the blobs take away (free
      // solids add 0.0 here): it is the dot that ApplyOperatorToDirection gave, bit for bit.
      const double gas_dot = ComputeGasDotOfBlobs(record.sealed_gas_blob_count, gas_sums.data(), gas_ratios.data());
      EXPECT_TRUE(ComputeIsSameWord((local_dot + 0.0) - gas_dot, expected_dot.value()))
          << description << ": " << (local_dot + 0.0) - gas_dot << " against " << expected_dot.value();
    });
  }
}

TEST(CoupledSolve, CorrectionOutputsAndRows_EveryThreadOrder_MatchTheCpuSolve) {
  const std::vector<std::unique_ptr<Built>> all = BuildAll();
  for (const std::unique_ptr<Built>& built : all) {
    ASSERT_TRUE(built->equations.has_value()) << built->scene->name;
    const EquationArrays& record = *built->equations->arrays;
    auto pressure = BuildHeldCellValues<double>(built->scene->scene().test_grid.grid, 0.0);
    auto velocity = BuildHeldFaceValues<double>(built->scene->scene().test_grid.grid, 0.0);
    ASSERT_TRUE(pressure.has_value() && velocity.has_value());
    std::vector<double> material_velocity(record.material_face_count, 0.0);
    std::vector<double> gas_pressure(record.sealed_gas_blob_count, 0.0);
    SolvedArrays outputs = {
        .pressure = &pressure->values,
        .velocity_after_pressure = &velocity->values,
        .blocking_material_velocity_after_pressure = std::span<double>(material_velocity),
        .sealed_gas_pressure = std::span<double>(gas_pressure),
    };
    const SolveSettings settings;
    const std::expected<SolveResult, PressureFailure> solved =
        SolvePressure(*built->equations, settings, nullptr, outputs, *built->buffers);
    ASSERT_TRUE(solved.has_value()) << built->scene->name << ": " << static_cast<int>(solved.error().error);
    ApplyEveryLaunch([&](grid::ReplayLaunch launch) {
      const std::string description = BuildLaunchName(built->scene->name, launch);
      const BlobLists lists = BuildBlobLists(*built, launch);
      EquationArrays listed = record;
      listed.blob_connection_order = lists.order.data();
      listed.blob_connection_starts = lists.starts.data();
      const double* accepted = pressure->values.data();
      std::vector<double> replayed_gas(record.sealed_gas_blob_count, 0.0);
      ApplyItemsOfLaunch(record.sealed_gas_blob_count, launch, [&](std::uint32_t blob) {
        EXPECT_EQ(ApplySealedGasPressureAt(listed, accepted, blob, replayed_gas.data()).failure_key, kNoFailureKey);
      });
      for (std::uint32_t blob = 0; blob < record.sealed_gas_blob_count; ++blob) {
        EXPECT_TRUE(ComputeIsSameWord(replayed_gas[blob], gas_pressure[blob])) << description << " blob " << blob;
      }
      std::vector<double> replayed_velocity(built->face_place_count, 0.0);
      for (std::uint32_t place = 0; place < built->face_place_count; ++place) {
        replayed_velocity[place] = built->inputs.velocity_before_pressure->data()[place];
      }
      ApplyItemsOfLaunch(record.connection_count, launch, [&](std::uint32_t index) {
        EXPECT_EQ(
            ApplyCorrectionWithGasAt(
                listed,
                accepted,
                built->inputs.velocity_before_pressure->data(),
                replayed_gas.data(),
                index,
                replayed_velocity.data()
            )
                .failure_key,
            kNoFailureKey
        );
      });
      for (std::uint32_t place = 0; place < built->face_place_count; ++place) {
        EXPECT_TRUE(ComputeIsSameWord(replayed_velocity[place], velocity->values.data()[place]))
            << description << " face " << place;
      }
      std::vector<double> replayed_material(record.material_face_count, 0.0);
      ApplyItemsOfLaunch(record.material_face_count, launch, [&](std::uint32_t face) {
        ApplyMaterialVelocityAt(listed, accepted, face, replayed_material.data());
      });
      for (std::uint32_t face = 0; face < record.material_face_count; ++face) {
        EXPECT_TRUE(ComputeIsSameWord(replayed_material[face], material_velocity[face]))
            << description << " face " << face;
      }
      // The equations of the blobs: the worst rate is the one the CPU's check reports.
      std::vector<double> volume_errors(record.sealed_gas_blob_count, 0.0);
      std::vector<double> rates(record.sealed_gas_blob_count, 0.0);
      ApplyItemsOfLaunch(record.sealed_gas_blob_count, launch, [&](std::uint32_t blob) {
        EXPECT_EQ(
            ApplySealedGasEquationAt(
                listed,
                built->call.step_duration,
                accepted,
                velocity->values.data(),
                blob,
                volume_errors.data(),
                rates.data()
            )
                .failure_key,
            kNoFailureKey
        );
      });
      double worst_rate = 0.0;
      for (const double rate : rates) {
        worst_rate = std::max(worst_rate, rate);
      }
      EXPECT_TRUE(ComputeIsSameWord(worst_rate, solved->report.max_sealed_gas_volume_error_rate)) << description;
    });
  }
}

// The volume error of each cell that the GPU's check forms, from the face flows each cell gathers over its own pieces
// (ComputeVolumeErrorOfEquationAt), is what the CPU's public ComputeVolumeError gives from the same pressure and
// velocity, for the given terms of a candidate and of a search direction.
TEST(CoupledSolve, CheckVolumeErrorsOfCells_EveryThreadOrder_MatchTheCpu) {
  const std::vector<std::unique_ptr<Built>> all = BuildAll();
  for (const std::unique_ptr<Built>& built : all) {
    ASSERT_TRUE(built->equations.has_value()) << built->scene->name;
    const EquationArrays& record = *built->equations->arrays;
    const grid::StaggeredGrid& staggered_grid = built->scene->scene().test_grid.grid;
    const std::vector<double> pressure_values = BuildDirection(*built, 9);
    auto pressure = BuildHeldCellValues<double>(staggered_grid, 0.0);
    auto velocity = BuildHeldFaceValues<double>(staggered_grid, 0.0);
    auto volume_error = BuildHeldCellValues<double>(staggered_grid, 0.0);
    ASSERT_TRUE(pressure.has_value() && velocity.has_value() && volume_error.has_value());
    for (std::uint32_t place = 0; place < built->cell_place_count; ++place) {
      pressure->values.data()[place] = pressure_values[place];
    }
    for (std::uint32_t place = 0; place < built->face_place_count; ++place) {
      velocity->values.data()[place] =
          built->inputs.velocity_before_pressure->data()[place] + (0.003 * std::sin(static_cast<double>(place)));
    }
    const std::size_t blob_buffer_size = std::max<std::size_t>(record.sealed_gas_blob_count, 1);
    auto gas_pressure = BuildBuffer<double>(RunOn::kCpu, blob_buffer_size);
    auto gas_volume_error = BuildBuffer<double>(RunOn::kCpu, blob_buffer_size);
    ASSERT_TRUE(gas_pressure.has_value() && gas_volume_error.has_value());
    for (const GivenTerms given_terms : {GivenTerms::kIncluded, GivenTerms::kLeftOut}) {
      const std::expected<void, PressureFailure> computed = ComputeVolumeError(
          *built->equations,
          pressure->values,
          *gas_pressure,
          velocity->values,
          given_terms,
          volume_error->values,
          *gas_volume_error
      );
      ASSERT_TRUE(computed.has_value()) << built->scene->name;
      ApplyEveryLaunch([&](grid::ReplayLaunch launch) {
        const std::string description = BuildLaunchName(built->scene->name, launch);
        std::vector<double> replayed(built->cell_place_count, 0.0);
        ApplyItemsOfLaunch(record.equation_count, launch, [&](std::uint32_t equation) {
          const EquationValue value = ComputeVolumeErrorOfEquationAt(
              record,
              pressure->values.data(),
              velocity->values.data(),
              equation,
              given_terms
          );
          EXPECT_EQ(value.error, PressureError::kNone) << description;
          replayed[record.cell_equations[equation].cell_index.value] = value.value;
        });
        for (std::uint32_t equation = 0; equation < record.equation_count; ++equation) {
          const std::uint32_t place = record.cell_equations[equation].cell_index.value;
          EXPECT_TRUE(ComputeIsSameWord(replayed[place], volume_error->values.data()[place]))
              << description << " cell " << place << ": " << replayed[place] << " against "
              << volume_error->values.data()[place];
        }
      });
    }
  }
}

// The passes of the solve that the faces and the blobs added each give the failure of the lowest item when two items
// fail, whatever the order and the number of the threads: the smallest key is the lowest cell (or blob) and the failure
// the item offers is the one the CPU reports.
template <typename Offer>
void CheckSmallestKeyWins(
    std::size_t item_count,
    const std::string& scene,
    std::uint32_t pass,
    std::uint32_t lowest_item,
    PressureFailure expected_failure,
    Offer offer
) {
  ApplyEveryLaunch([&](grid::ReplayLaunch launch) {
    const std::string description = BuildLaunchName(scene, launch);
    std::uint64_t smallest_key = kNoFailureKey;
    PressureFailure smallest_failure{.error = PressureError::kInternalFault};
    std::size_t writer_count = 0;
    ApplyItemsOfLaunch(item_count, launch, [&](std::uint32_t item) {
      const OfferedFailure offered = offer(item);
      if (offered.failure_key == kNoFailureKey) {
        return;
      }
      if (offered.failure_key < smallest_key) {
        smallest_key = offered.failure_key;
        smallest_failure = offered.failure;
      }
    });
    ApplyItemsOfLaunch(item_count, launch, [&](std::uint32_t item) {
      const OfferedFailure offered = offer(item);
      if (offered.failure_key == smallest_key && offered.is_failure_writer) {
        ++writer_count;
      }
    });
    EXPECT_EQ(smallest_key, ToSolveFailureKey(pass, lowest_item)) << description;
    EXPECT_EQ(writer_count, 1U) << description;
    EXPECT_EQ(smallest_failure.error, expected_failure.error) << description;
    EXPECT_EQ(smallest_failure.cell_index.value, expected_failure.cell_index.value) << description;
    EXPECT_TRUE(ComputeIsSameWord(smallest_failure.magnitude, expected_failure.magnitude)) << description;
  });
}

// Two faced cells whose product overflows after the faces: the lowest cell fails in every order, and it is the cell the
// CPU's ApplyOperatorToDirection reports (it checks every equation after the last face and reports the lowest cell).
TEST(CoupledSolve, MaterialFaceTermsFailure_LowestCellWins_InEveryOrderAndOnTheCpu) {
  const std::vector<std::unique_ptr<Built>> all = BuildAll();
  const Built& built =
      *all[1];  // faces on pieces: faces between the cells (1,1,1) and (1,1,2), and (1,1,1) and (2,1,1)
  ASSERT_TRUE(built.equations.has_value());
  const EquationArrays& record = *built.equations->arrays;
  const grid::CellCoord low_coord{.x = 1, .y = 1, .z = 1};
  const std::uint32_t low_place = built.scene->scene().PlaceOf(low_coord);
  const std::uint32_t above_place = built.scene->scene().PlaceOf({.x = 1, .y = 1, .z = 2});
  const std::uint32_t beside_place = built.scene->scene().PlaceOf({.x = 2, .y = 1, .z = 1});
  // The cells (1,1,1) and (1,1,2) share one huge direction, so the connection between them adds no difference and
  // the cells' pass stays finite; the face on the closed piece to (2,1,1), whose direction is the opposite huge value,
  // has a difference that overflows, so the faces' pass fails at (1,1,1) and at (2,1,1): two cells, the lowest first.
  std::vector<double> direction(built.cell_place_count, 0.0);
  direction[low_place] = 1e308;
  direction[above_place] = 1e308;
  direction[beside_place] = -1e308;
  for (std::uint32_t equation = 0; equation < record.equation_count; ++equation) {
    const EquationValue local = ComputeLocalProductOfEquation(record, direction.data(), equation);
    EXPECT_EQ(local.error, PressureError::kNone) << "the cells' pass alone must succeed, equation " << equation;
  }
  std::vector<double> cpu_product(built.cell_place_count, 0.0);
  const std::expected<double, PressureFailure> cpu_dot =
      ApplyOperatorToDirection(*built.equations, direction.data(), cpu_product.data(), *built.buffers);
  ASSERT_FALSE(cpu_dot.has_value());
  EXPECT_EQ(cpu_dot.error().error, PressureError::kNotFinite);
  const std::uint32_t lowest_place = std::min(low_place, beside_place);
  ASSERT_NE(lowest_place, std::max(low_place, beside_place));
  EXPECT_EQ(cpu_dot.error().cell_index.value, lowest_place);
  const std::vector<std::unique_ptr<Built>> replay_all = BuildAll();
  const Built& replayed = *replay_all[1];
  const EquationArrays& replay_record = *replayed.equations->arrays;
  std::vector<double> product(replayed.cell_place_count, 0.0);
  EquationArrays listed = replay_record;
  CheckSmallestKeyWins(
      replay_record.equation_count,
      replayed.scene->name,
      kPassMaterialFaceTerms,
      lowest_place,
      cpu_dot.error(),
      [&](std::uint32_t equation) {
        // A fresh product for each offer, so the two passes of the helper see the same input.
        std::vector<double> local = product;
        return ApplyMaterialFaceTermsAt(listed, direction.data(), equation, local.data());
      }
  );
  EXPECT_GT(record.material_face_count, 0U);
}

TEST(CoupledSolve, SealedGasTermsFailure_LowestCellWins_InEveryOrder) {
  const std::vector<std::unique_ptr<Built>> all = BuildAll();
  const Built& built = *all[2];  // the gas column: four cells under the blob
  ASSERT_TRUE(built.equations.has_value());
  const EquationArrays& record = *built.equations->arrays;
  ASSERT_EQ(record.sealed_gas_blob_count, 1U);
  // A ratio that is not finite: every cell joined to the blob offers a failure; the lowest cell place is reported, with
  // the value of the product it was left with, as the CPU's ApplySealedGasTerms reports the first equation cell.
  const std::vector<double> gas_ratios = {std::numeric_limits<double>::infinity()};
  std::uint32_t lowest_place = grid::kNoIndex;
  for (std::uint32_t index = 0; index < record.connection_count; ++index) {
    const CellConnection& connection = record.connections[index];
    if (record.blob_of_connection[connection.face_piece_index.value] == kNoBlob) {
      continue;
    }
    lowest_place =
        std::min(lowest_place, record.cell_equations[ComputeLiquidEquationOfConnection(connection)].cell_index.value);
  }
  ASSERT_NE(lowest_place, grid::kNoIndex);
  const PressureFailure expected =
      ToEquationItemFailure(PressureError::kNotFinite, -std::numeric_limits<double>::infinity(), lowest_place);
  const std::vector<double> product = BuildDirection(built, 2);
  CheckSmallestKeyWins(
      record.equation_count,
      built.scene->name,
      kPassSealedGasTerms,
      lowest_place,
      expected,
      [&](std::uint32_t equation) {
        std::vector<double> local = product;
        return ApplySealedGasTermAt(record, gas_ratios.data(), equation, local.data());
      }
  );
}

TEST(CoupledSolve, SealedGasPressureAndRowFailures_LowestBlobWins_InEveryOrder) {
  const std::vector<std::unique_ptr<Built>> all = BuildAll();
  const Built& built = *all[4];  // two blobs over one body
  ASSERT_TRUE(built.equations.has_value());
  const EquationArrays& record = *built.equations->arrays;
  ASSERT_EQ(record.sealed_gas_blob_count, 2U);
  // A pressure that is not finite in the cells of both blobs: blob 0 fails first, at its first cell.
  std::vector<double> pressure(built.cell_place_count, 0.0);
  for (std::uint32_t equation = 0; equation < record.equation_count; ++equation) {
    pressure[record.cell_equations[equation].cell_index.value] = std::numeric_limits<double>::infinity();
  }
  const std::vector<double> velocity(built.face_place_count, 0.0);
  const double first_pressure = ComputeSealedGasPressureOfBlob(record, 0, pressure.data());
  ASSERT_FALSE(std::isfinite(first_pressure));
  const PressureFailure expected_pressure = ToEquationItemFailure(
      PressureError::kNotFinite,
      first_pressure,
      record.sealed_gas_blobs[0].first_cell_index.value
  );
  std::vector<double> gas_pressures(2, 0.0);
  CheckSmallestKeyWins(2, built.scene->name, kPassSealedGasPressures, 0, expected_pressure, [&](std::uint32_t blob) {
    return ApplySealedGasPressureAt(record, pressure.data(), blob, gas_pressures.data());
  });
  std::vector<double> volume_errors(2, 0.0);
  std::vector<double> rates(2, 0.0);
  CheckSmallestKeyWins(2, built.scene->name, kPassSealedGasEquations, 0, expected_pressure, [&](std::uint32_t blob) {
    return ApplySealedGasEquationAt(
        record,
        built.call.step_duration,
        pressure.data(),
        velocity.data(),
        blob,
        volume_errors.data(),
        rates.data()
    );
  });
}

// ---- The failures ----

TEST(CoupledBuild, FailureOfAMaterialFace_IsTheCpusAtTheLowestFace_InEveryOrder) {
  std::vector<std::unique_ptr<Built>> all = BuildAll();
  // The scene of faces on pieces: its second and fourth faces are spoiled, so the failing keys are those of faces 1
  // and 3.
  Built& built = *all[1];
  ASSERT_TRUE(built.equations.has_value());
  ASSERT_EQ(built.scene->faces.size(), 5U);
  built.scene->faces[1].face_mass = -1.0;
  built.scene->faces[3].blocked_area = 0.0;
  EquationInputs inputs = built.scene->inputs();
  const std::expected<PressureEquations, PressureFailure> failed = BuildPressureEquations(inputs, *built.buffers);
  ASSERT_FALSE(failed.has_value());
  EXPECT_EQ(failed.error().error, PressureError::kBadInput);
  EXPECT_EQ(failed.error().face_piece_index.value, built.scene->faces[1].face_piece_index.value);
  // Rebuild the valid call to replay on: the equations of the unspoiled list.
  built.scene->faces[1].face_mass = 0.7;
  built.scene->faces[3].blocked_area = 0.002;
  inputs = built.scene->inputs();
  const std::expected<PressureEquations, PressureFailure> rebuilt = BuildPressureEquations(inputs, *built.buffers);
  ASSERT_TRUE(rebuilt.has_value());
  EquationCall call = built.call;
  call.equation_of_cell = rebuilt->arrays->equation_of_cell;
  call.equation_count = rebuilt->arrays->equation_count;
  built.scene->faces[1].face_mass = -1.0;
  built.scene->faces[3].blocked_area = 0.0;
  ApplyEveryLaunch([&](grid::ReplayLaunch launch) {
    std::vector<ConnectionCoefficients> coefficients(5);
    std::vector<std::uint32_t> end_low(5);
    std::vector<std::uint32_t> end_high(5);
    std::vector<double> flow_low(5);
    std::vector<double> flow_high(5);
    std::uint64_t smallest_key = kNoFailureKey;
    ApplyItemsOfLaunch(5, launch, [&](std::uint32_t face) {
      smallest_key = std::min(
          smallest_key,
          ApplyMaterialFaceAt(
              call,
              face,
              coefficients.data(),
              end_low.data(),
              end_high.data(),
              flow_low.data(),
              flow_high.data()
          )
      );
    });
    EXPECT_EQ(smallest_key, ComputeMaterialFaceFailureKey(1));
    PressureFailure written{.error = PressureError::kInternalFault};
    std::size_t writer_count = 0;
    ApplyItemsOfLaunch(5, launch, [&](std::uint32_t face) {
      const PressureFailure failure = FindMaterialFaceFailureIfKeyMatches(call, face, smallest_key);
      if (failure.error != PressureError::kNone) {
        written = failure;
        ++writer_count;
      }
    });
    EXPECT_EQ(writer_count, 1U);
    EXPECT_EQ(written.error, failed.error().error);
    EXPECT_EQ(written.face_piece_index.value, failed.error().face_piece_index.value);
    EXPECT_TRUE(ComputeIsSameWord(written.magnitude, failed.error().magnitude));
  });
}

TEST(CoupledBuild, FailureOfTheBlobList_IsTheCpusAtTheLowestCellThenBlob_InEveryOrder) {
  std::vector<std::unique_ptr<Built>> all = BuildAll();
  Built& built = *all[3];  // the column with gas and faces
  ASSERT_TRUE(built.equations.has_value());
  SealedGasColumn& column = *built.scene->column;
  const std::uint32_t cell_count = built.cell_place_count;
  const std::uint32_t first_place = column.blobs[0].first_cell_index.value;
  // A cell past the list: the CPU's kBadInput at the lowest such cell, the blob index as magnitude.
  std::uint32_t spoiled_place = grid::kNoIndex;
  for (std::uint32_t place = 0; place < cell_count; ++place) {
    if (column.blob_of_cell->values.data()[place] == kNoBlob) {
      spoiled_place = place;
      break;
    }
  }
  ASSERT_NE(spoiled_place, grid::kNoIndex);
  column.blob_of_cell->values.data()[spoiled_place] = 9;
  const EquationInputs inputs = built.scene->inputs();
  const std::expected<PressureEquations, PressureFailure> failed = BuildPressureEquations(inputs, *built.buffers);
  ASSERT_FALSE(failed.has_value());
  EXPECT_EQ(failed.error().error, PressureError::kBadInput);
  EXPECT_EQ(failed.error().cell_index.value, spoiled_place);
  ApplyEveryLaunch([&](grid::ReplayLaunch launch) {
    std::uint64_t smallest_key = kNoFailureKey;
    ApplyItemsOfLaunch(cell_count, launch, [&](std::uint32_t place) {
      smallest_key =
          std::min(smallest_key, ApplySealedGasBlobCellCheckAt(column.blob_of_cell->values.data(), 1, place));
    });
    EXPECT_EQ(smallest_key, ComputeSealedGasBlobCellFailureKey(spoiled_place));
    PressureFailure written{.error = PressureError::kInternalFault};
    std::size_t writer_count = 0;
    ApplyItemsOfLaunch(cell_count, launch, [&](std::uint32_t place) {
      const PressureFailure failure = FindSealedGasBlobListFailureIfKeyMatches(
          column.blobs.data(),
          column.blob_of_cell->values.data(),
          place,
          smallest_key
      );
      if (failure.error != PressureError::kNone) {
        written = failure;
        ++writer_count;
      }
    });
    EXPECT_EQ(writer_count, 1U);
    EXPECT_EQ(written.error, failed.error().error);
    EXPECT_EQ(written.cell_index.value, failed.error().cell_index.value);
    EXPECT_TRUE(ComputeIsSameWord(written.magnitude, failed.error().magnitude));
  });
  // A blob whose first cell is no cell of it: the key of the blob, after every cell's.
  column.blob_of_cell->values.data()[spoiled_place] = kNoBlob;
  column.blobs[0].first_cell_index.value = spoiled_place;
  const std::expected<PressureEquations, PressureFailure> failed_first = BuildPressureEquations(inputs, *built.buffers);
  ASSERT_FALSE(failed_first.has_value());
  EXPECT_EQ(failed_first.error().cell_index.value, spoiled_place);
  EXPECT_EQ(
      ApplySealedGasBlobFirstCellCheckAt(column.blobs.data(), column.blob_of_cell->values.data(), cell_count, 0),
      ComputeSealedGasBlobFirstCellFailureKey(0)
  );
  EXPECT_GT(ComputeSealedGasBlobFirstCellFailureKey(0), ComputeSealedGasBlobCellFailureKey(cell_count));
  const PressureFailure written_first = FindSealedGasBlobListFailureIfKeyMatches(
      column.blobs.data(),
      column.blob_of_cell->values.data(),
      0,
      ComputeSealedGasBlobFirstCellFailureKey(0)
  );
  EXPECT_EQ(written_first.error, failed_first.error().error);
  EXPECT_EQ(written_first.cell_index.value, spoiled_place);
  column.blobs[0].first_cell_index.value = first_place;
}

// ---- The ladder's rung 0 ----

TEST(CoupledLadder, RungZeroSteps_EveryThreadOrder_MatchTheCpuScatter) {
  const std::vector<std::unique_ptr<Built>> all = BuildAll();
  std::uint32_t pair_total = 0;
  for (const std::unique_ptr<Built>& built : all) {
    ASSERT_TRUE(built->equations.has_value()) << built->scene->name;
    const EquationArrays& record = *built->equations->arrays;
    const LadderStepArrays steps = {.equations = record};
    // The CPU's way: scatter over the connections in ascending index, then over the faces in input order.
    std::vector<double> diagonals(record.equation_count);
    std::vector<double> own_weights(record.equation_count);
    std::vector<double> connection_weights(record.connection_count);
    for (std::uint32_t equation = 0; equation < record.equation_count; ++equation) {
      diagonals[equation] = record.cell_equations[equation].squeeze_allowance;
      own_weights[equation] = record.cell_equations[equation].squeeze_allowance;
    }
    for (std::uint32_t index = 0; index < record.connection_count; ++index) {
      const CellConnection& connection = record.connections[index];
      connection_weights[index] = connection.flow_per_pressure;
      for (const std::uint32_t equation : {connection.equation_low, connection.equation_high}) {
        if (equation != kNoEquation) {
          diagonals[equation] += connection.flow_per_pressure;
        }
      }
      if (connection.equation_low == kNoEquation && connection.equation_high != kNoEquation) {
        own_weights[connection.equation_high] += connection.flow_per_pressure;
      } else if (connection.equation_high == kNoEquation && connection.equation_low != kNoEquation) {
        own_weights[connection.equation_low] += connection.flow_per_pressure;
      }
    }
    std::vector<double> pair_weights;
    std::vector<std::uint64_t> pair_ends;
    std::uint32_t last_pair_piece = grid::kNoIndex;
    for (std::uint32_t face = 0; face < record.material_face_count; ++face) {
      const std::uint32_t low = record.material_face_end_low[face];
      const std::uint32_t high = record.material_face_end_high[face];
      const double weight = record.material_face_coefficients[face].flow_per_pressure;
      for (const std::uint32_t equation : {low, high}) {
        if (equation != kNoEquation) {
          diagonals[equation] += weight;
        }
      }
      if ((low == kNoEquation) == (high == kNoEquation)) {
        const std::uint32_t piece = record.material_faces[face].face_piece_index.value;
        const CellConnection* connection = FindConnectionAt(record.connections, record.connection_count, piece);
        if (connection != nullptr) {
          connection_weights[connection - record.connections] += weight;
        } else if (piece == last_pair_piece) {
          pair_weights.back() += weight;
        } else {
          pair_weights.push_back(weight);
          pair_ends.push_back(ToConnectionKey(std::min(low, high), std::max(low, high)));
          last_pair_piece = piece;
        }
      } else {
        own_weights[low == kNoEquation ? high : low] += weight;
      }
    }
    pair_total += static_cast<std::uint32_t>(pair_weights.size());
    // What the CPU's BuildPressureLadder wrote for rung 0: the weights of the connections and then of the pairs that
    // only faces make at the end of ladder_connection_weights, the ends of the pairs at the end of
    // ladder_connection_ends, and the own weight of each equation in group_totals (the ladder's scratch of anchors).
    // The loops above are only this test's own reading of the rules; the replays below are compared with the ladder.
    const std::expected<int, PressureFailure> built_ladder =
        BuildPressureLadder(*built->equations, nullptr, *built->buffers);
    ASSERT_TRUE(built_ladder.has_value()) << built->scene->name;
    const PressureArrays& ladder_arrays = ToPressureArrays(*built->buffers);
    const std::size_t weight_count = record.connection_count + pair_weights.size();
    ASSERT_GE(ladder_arrays.ladder_connection_weights.size(), weight_count) << built->scene->name;
    const double* ladder_weights = ladder_arrays.ladder_connection_weights.data()
        + (ladder_arrays.ladder_connection_weights.size() - weight_count);
    const std::uint64_t* ladder_pair_ends = ladder_arrays.ladder_connection_ends.data()
        + (ladder_arrays.ladder_connection_ends.size() - pair_weights.size());
    for (std::uint32_t index = 0; index < record.connection_count; ++index) {
      EXPECT_TRUE(ComputeIsSameWord(ladder_weights[index], connection_weights[index]))
          << built->scene->name << " connection " << index;
    }
    for (std::size_t pair = 0; pair < pair_weights.size(); ++pair) {
      EXPECT_TRUE(ComputeIsSameWord(ladder_weights[record.connection_count + pair], pair_weights[pair]))
          << built->scene->name << " pair " << pair;
      EXPECT_EQ(ladder_pair_ends[pair], pair_ends[pair]) << built->scene->name << " pair " << pair;
    }
    for (std::uint32_t equation = 0; equation < record.equation_count; ++equation) {
      EXPECT_TRUE(ComputeIsSameWord(ladder_arrays.group_totals.data()[equation], own_weights[equation]))
          << built->scene->name << " equation " << equation;
    }
    const std::vector<double> values = BuildDirection(*built, 5);
    std::vector<double> equation_values(record.equation_count);
    for (std::uint32_t equation = 0; equation < record.equation_count; ++equation) {
      equation_values[equation] = values[record.cell_equations[equation].cell_index.value];
    }
    std::vector<double> applied(record.equation_count);
    for (std::uint32_t equation = 0; equation < record.equation_count; ++equation) {
      applied[equation] = diagonals[equation] * equation_values[equation];
    }
    for (std::uint32_t index = 0; index < record.connection_count; ++index) {
      const CellConnection& connection = record.connections[index];
      if (connection.equation_low != kNoEquation && connection.equation_high != kNoEquation) {
        applied[connection.equation_low] -= connection.flow_per_pressure * equation_values[connection.equation_high];
        applied[connection.equation_high] -= connection.flow_per_pressure * equation_values[connection.equation_low];
      }
    }
    for (std::uint32_t face = 0; face < record.material_face_count; ++face) {
      const std::uint32_t low = record.material_face_end_low[face];
      const std::uint32_t high = record.material_face_end_high[face];
      if (low != kNoEquation && high != kNoEquation) {
        applied[low] -= record.material_face_coefficients[face].flow_per_pressure * equation_values[high];
        applied[high] -= record.material_face_coefficients[face].flow_per_pressure * equation_values[low];
      }
    }
    ApplyEveryLaunch([&](grid::ReplayLaunch launch) {
      const std::string description = BuildLaunchName(built->scene->name, launch);
      std::vector<double> replayed_connections(record.connection_count, 0.0);
      ApplyItemsOfLaunch(record.connection_count, launch, [&](std::uint32_t index) {
        ApplyRungZeroConnectionWeightAt(steps, index, replayed_connections.data());
      });
      for (std::uint32_t index = 0; index < record.connection_count; ++index) {
        EXPECT_TRUE(ComputeIsSameWord(replayed_connections[index], ladder_weights[index]))
            << description << " connection " << index;
      }
      std::vector<double> replayed_diagonals(record.equation_count, 0.0);
      std::vector<double> replayed_own(record.equation_count, 0.0);
      std::vector<double> replayed_applied(record.equation_count, 0.0);
      ApplyItemsOfLaunch(record.equation_count, launch, [&](std::uint32_t equation) {
        replayed_diagonals[equation] = ComputeRungZeroDiagonalOfEquation(steps, equation);
        replayed_own[equation] = ComputeRungZeroOwnWeightOfEquation(steps, equation);
      });
      ApplyItemsOfLaunch(record.equation_count, launch, [&](std::uint32_t equation) {
        replayed_applied[equation] =
            ComputeRungZeroEquationsOfEquation(steps, equation, replayed_diagonals[equation], equation_values.data());
      });
      for (std::uint32_t equation = 0; equation < record.equation_count; ++equation) {
        EXPECT_TRUE(ComputeIsSameWord(replayed_diagonals[equation], diagonals[equation]))
            << description << " equation " << equation;
        EXPECT_TRUE(ComputeIsSameWord(replayed_own[equation], ladder_arrays.group_totals.data()[equation]))
            << description << " equation " << equation;
        EXPECT_TRUE(ComputeIsSameWord(replayed_applied[equation], applied[equation]))
            << description << " equation " << equation;
      }
      // The pairs that only faces make: the flags, their prefix sums and the pair of each flagged face.
      std::vector<std::uint32_t> flags(record.material_face_count, 0);
      ApplyItemsOfLaunch(record.material_face_count, launch, [&](std::uint32_t face) {
        flags[face] = ComputeMaterialPairStartFlagAt(record, face);
      });
      std::vector<std::uint32_t> sums(record.material_face_count + 1, 0);
      for (std::uint32_t face = 0; face < record.material_face_count; ++face) {
        sums[face + 1] = sums[face] + flags[face];
      }
      EXPECT_EQ(sums[record.material_face_count], pair_weights.size()) << description;
      std::vector<double> weights_zero(record.connection_count + pair_weights.size(), 0.0);
      std::vector<std::uint64_t> replayed_ends(pair_weights.size(), 0);
      ApplyItemsOfLaunch(record.material_face_count, launch, [&](std::uint32_t face) {
        if (flags[face] != 0) {
          ApplyMaterialPairAt(record, face, sums[face], weights_zero.data(), replayed_ends.data());
        }
      });
      for (std::size_t pair = 0; pair < pair_weights.size(); ++pair) {
        EXPECT_TRUE(ComputeIsSameWord(
            weights_zero[record.connection_count + pair],
            ladder_weights[record.connection_count + pair]
        )) << description
           << " pair " << pair;
        EXPECT_EQ(replayed_ends[pair], ladder_pair_ends[pair]) << description << " pair " << pair;
      }
    });
  }
  // The scene of faces on pieces has one pair that only faces make, of two faces; no other scene has one.
  EXPECT_EQ(pair_total, 1U);
}

// Rung 1 reads the pairs that only faces make after the connections: the key of each rung 0 place (a connection's ends,
// or the ends of a pair), the places ordered by key with ties in ascending place, and the weight of each coarse
// connection as the sum over its places in that order. The replay compares the coarse connections with those the CPU's
// BuildPressureLadder wrote for rung 1, the pairs included.
TEST(CoupledLadder, RungOneConnections_EveryThreadOrder_MatchTheCpuLadder) {
  const std::vector<std::unique_ptr<Built>> all = BuildAll();
  std::size_t pair_scene_count = 0;
  for (const std::unique_ptr<Built>& built : all) {
    ASSERT_TRUE(built->equations.has_value()) << built->scene->name;
    const EquationArrays& record = *built->equations->arrays;
    ASSERT_TRUE(BuildPressureLadder(*built->equations, nullptr, *built->buffers).has_value()) << built->scene->name;
    const PressureArrays& arrays = ToPressureArrays(*built->buffers);
    const BuiltLadder& ladder = arrays.built_ladder;
    ASSERT_GE(ladder.rung_count, 2U) << built->scene->name;
    std::uint32_t pair_count = 0;
    for (std::uint32_t face = 0; face < record.material_face_count; ++face) {
      pair_count += ComputeMaterialPairStartFlagAt(record, face);
    }
    pair_scene_count += pair_count > 0 ? 1U : 0U;
    const std::uint32_t lower_count = record.connection_count + pair_count;
    const double* weights_below =
        arrays.ladder_connection_weights.data() + (arrays.ladder_connection_weights.size() - lower_count);
    const std::uint64_t* pair_ends =
        arrays.ladder_connection_ends.data() + (arrays.ladder_connection_ends.size() - pair_count);
    const std::uint32_t* coarse_of_lower = arrays.ladder_coarse_cell_of_cell.data() + ladder.rungs[1].first_member;
    const LadderRung rung = ladder.rungs[1];
    ApplyEveryLaunch([&](grid::ReplayLaunch launch) {
      const std::string description = BuildLaunchName(built->scene->name, launch);
      std::vector<std::uint64_t> keys(lower_count, kNoConnectionKey);
      ApplyItemsOfLaunch(lower_count, launch, [&](std::uint32_t place) {
        keys[place] = place < record.connection_count
            ? ComputeCoarseConnectionKeyOfRungZeroAt(record.connections, coarse_of_lower, place)
            : ComputeCoarseConnectionKeyAt(pair_ends, coarse_of_lower, place - record.connection_count);
      });
      // The kept places ordered by key, ties in ascending place (the stable order of the CPU).
      std::vector<std::uint32_t> ordered;
      for (std::uint32_t place = 0; place < lower_count; ++place) {
        if (keys[place] != kNoConnectionKey) {
          ordered.push_back(place);
        }
      }
      std::ranges::stable_sort(ordered, [&keys](std::uint32_t first, std::uint32_t second) {
        return keys[first] < keys[second];
      });
      std::uint32_t group_count = 0;
      std::size_t first_entry = 0;
      while (first_entry < ordered.size()) {
        std::size_t end_entry = first_entry + 1;
        while (end_entry < ordered.size() && keys[ordered[end_entry]] == keys[ordered[first_entry]]) {
          ++end_entry;
        }
        ASSERT_LT(group_count, rung.connection_count) << description;
        const double weight = ComputeCoarseConnectionWeightOfOrderedAt(
            weights_below,
            ordered.data(),
            static_cast<std::uint32_t>(first_entry),
            static_cast<std::uint32_t>(end_entry)
        );
        EXPECT_EQ(keys[ordered[first_entry]], arrays.ladder_connection_ends.data()[rung.first_connection + group_count])
            << description << " coarse connection " << group_count;
        EXPECT_TRUE(
            ComputeIsSameWord(weight, arrays.ladder_connection_weights.data()[rung.first_connection + group_count])
        ) << description
          << " coarse connection " << group_count;
        ++group_count;
        first_entry = end_entry;
      }
      EXPECT_EQ(group_count, rung.connection_count) << description;
    });
  }
  // The scene of faces on pieces has the one pair that only faces make.
  EXPECT_EQ(pair_scene_count, 1U);
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::pressure
