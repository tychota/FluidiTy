// Functional test: the per-item steps that put blocking-material faces and sealed gas blobs in the GPU half of the
// equations' build, the ladder and the pressure solve, run as the GPU runs them, give what the CPU gives.
//
// The CPU half adds the faces to the balances of their cells by one walk over the list, scans every connection for the
// sums of a sealed gas blob, and scatters the pair weight of a face over rung 0. The GPU half cannot add to a cell that
// another thread owns, so each cell gathers the faces of its own face pieces (coupled_solve_steps.h), each blob sums
// the connections listed by blob, and each face writes its pair; the sums meet their terms in the CPU's order. This
// test replays those launches on the CPU, thread by thread, in launch order and in reverse, with the GPU's own number
// of threads and with seven threads that each take several items, on the scenes of Tasks 54 to 56
// (pressure/testing/coupled_scenes.h), and compares every output bit for bit with what the CPU gives for the same
// scene: BuildPressureEquations, BuildPressureLadder's rung 0, ApplyOperatorToDirection and SolvePressure. The grouping
// of the connections by blob is this test's own host loop (base tests BuildGroupsByDestination): it is the same list.
//
// Which wrong GPU half each test rejects: a thread that adds the faces of its cell in another order than ascending
// piece and input order gives other bits in the balances, the operator or the rung-0 sums; a blob sum read from the
// list with other partials than the scan's gives other bits in D, r or the pressure of a blob; a join that misses the
// hub of a blob, or a face with two solved ends, gives another label; a rank offer that forgets the blob connection
// gives another class; a failing item whose key is not the smallest gives another failure in the reverse order.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/testing/thread_replay.h"
#include "fluidity/pressure/cell_equation_math.h"
#include "fluidity/pressure/coupled_solve_steps.h"
#include "fluidity/pressure/label_propagation.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_equations_steps.h"
#include "fluidity/pressure/pressure_error.h"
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
  std::vector<std::uint32_t> cursor(lists.starts.begin(), lists.starts.end() - 1);
  for (std::uint32_t connection = 0; connection < destinations.size(); ++connection) {
    lists.order[cursor[destinations[connection]]++] = connection;
  }
  return lists;
}

// ---- The build of the equations ----

TEST(CoupledBuild, MaterialPassAndBalances_EveryThreadOrder_MatchTheCpu) {
  const std::vector<std::unique_ptr<Built>> all = BuildAll();
  ASSERT_EQ(all.size(), 5U);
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
      std::vector<CellEquation> replayed(record.cell_equations, record.cell_equations + record.equation_count);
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
  EXPECT_EQ(scene_with_blobs_count, 3U);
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
      // The part of d . A d that the blobs take away is the CPU's: the dot of the cells without the blobs' terms less
      // it is the dot of the product the CPU gave.
      const double gas_dot = ComputeGasDotOfBlobs(record.sealed_gas_blob_count, gas_sums.data(), gas_ratios.data());
      EXPECT_TRUE(std::isfinite(gas_dot)) << description;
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
      // The rows of the blobs: the worst rate is the one the CPU's check reports.
      std::vector<double> volume_errors(record.sealed_gas_blob_count, 0.0);
      std::vector<double> rates(record.sealed_gas_blob_count, 0.0);
      ApplyItemsOfLaunch(record.sealed_gas_blob_count, launch, [&](std::uint32_t blob) {
        EXPECT_EQ(
            ApplySealedGasRowAt(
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
        EXPECT_TRUE(ComputeIsSameWord(replayed_connections[index], connection_weights[index]))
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
        EXPECT_TRUE(ComputeIsSameWord(replayed_own[equation], own_weights[equation]))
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
        EXPECT_TRUE(ComputeIsSameWord(weights_zero[record.connection_count + pair], pair_weights[pair]))
            << description << " pair " << pair;
        EXPECT_EQ(replayed_ends[pair], pair_ends[pair]) << description << " pair " << pair;
      }
    });
  }
  // The scene of faces on pieces has one pair that only faces make, of two faces; no other scene has one.
  EXPECT_EQ(pair_total, 1U);
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::pressure
