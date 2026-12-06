// Functional test: the per-item steps of BuildPressureEquations, ApplyAddedVolumeRate and ComputeBlobOfCell, run as the
// GPU runs them, give what the CPU gives.
//
// The GPU half of the build is one launch for each parallel phase (pressure/pressure_equations_steps.h): the equation
// cells counted for each cell block and numbered from the exclusive prefix sum of the counts; the connections chosen
// for each face place, counted for each cell block, numbered from their prefix sum and written; the balances summed per
// cell for each equation; the check of each cell's sums; the label passes (connections, shared free solids, pointer
// jumps); the numbering of the blobs from the prefix sum of the roots; the classes by integer minimum; the totals of
// the blobs by one partial for each (blob, cell block) run and a tree; the right-hand sides summed for each equation;
// and the rate and sealed check of each blob. This test replays those launches on the CPU, thread by thread, in launch
// order and in reverse, with the GPU's own number of threads and with fewer threads that each take several items. The
// prefix sums and the grouping by blob are this test's own host loops (base tests them): they are the same sums and the
// same order the base functions give. It compares the equations, the connections, the equation of each cell, the blobs
// and the failure with what BuildPressureEquations gives on the CPU for the same scene, then does the same for
// ApplyAddedVolumeRate and ComputeBlobOfCell.
//
// Which wrong GPU half each test rejects: a thread that writes an item other than its own, or an item written twice,
// gives other words in one of the orders; a balance or right-hand side that adds the pieces of a cell in another order
// than ascending face piece gives other bits; a label pass that raises a label, or a numbering that follows the order
// of the threads, gives another blob index; a failure that is the first to finish instead of the smallest key gives
// another failure in the reverse order; a failure writer that matches the wrong key gives no failure, another one, or
// two writers. The launches that use atomics in the GPU half (the label lowering, the class minimum) are replayed with
// their sequential twins, so a wrong atomic shows only in pressure_equations_on_gpu.test.cc.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "fluidity/base/axis.h"
#include "fluidity/base/buffer.h"
#include "fluidity/base/memory_count.h"
#include "fluidity/base/run_memory.h"
#include "fluidity/base/run_on.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/thread_replay.h"
#include "fluidity/grid/touching_cells.h"
#include "fluidity/pressure/air_pockets.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/label_propagation.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_equations_steps.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_status_record.h"
#include "fluidity/pressure/testing/box_scenes.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

// The threads of a replay: the GPU's own number (0), and 7, so that each thread takes several items.
constexpr std::size_t kSmallThreadCount = 7;
constexpr std::uint32_t kCellsPerBlock = 64;
constexpr std::uint32_t kFacesPerBlock = 240;

struct CallResult {
  std::optional<PressureFailure> failure;
  // The buffer of the blob totals, which holds the pressures of the air pockets until the totals overwrite them. Filled
  // by the replay of a build only.
  std::vector<double> group_totals;
  std::vector<CellEquation> cell_equations;
  std::vector<CellConnection> connections;
  std::vector<std::uint32_t> equation_of_cell;
  std::vector<std::uint32_t> first_equation_of_block;
  std::vector<PressureBlob> blobs;
};

std::string BuildLaunchName(const std::string& name, grid::ReplayLaunch launch) {
  return name + (launch.order == grid::LaunchOrder::kForward ? ", forward, " : ", reverse, ")
      + std::to_string(launch.thread_count) + " threads";
}

// Reads the failure with the smallest key, as the GPU half does: one launch over `item_count` items, in which the
// thread that holds the key writes its failure. Exactly one thread must write.
template <typename Finder>
PressureFailure
ReadFailureInReplay(std::size_t item_count, grid::ReplayLaunch launch, std::uint64_t failure_key, Finder find) {
  PressureFailure written{.error = PressureError::kInternalFault};
  std::size_t writer_count = 0;
  grid::ApplyEveryThreadOfLaunch(item_count, launch, [&](std::size_t item) {
    const PressureFailure failure = find(static_cast<std::uint32_t>(item), failure_key);
    if (failure.error != PressureError::kNone) {
      written = failure;
      ++writer_count;
    }
    return true;
  });
  EXPECT_EQ(writer_count, 1U);
  return written;
}

// The exclusive prefix sums of `counts`, with the total as the last entry: base's ComputeExclusivePrefixSum.
std::vector<std::uint32_t> ComputePrefixSums(const std::vector<std::uint32_t>& counts) {
  std::vector<std::uint32_t> sums(counts.size() + 1, 0);
  for (std::size_t index = 0; index < counts.size(); ++index) {
    sums[index + 1] = sums[index] + counts[index];
  }
  return sums;
}

// The group sums of the blobs for `values` (one per equation), as the GPU half builds them: the equations listed by
// blob (BuildGroupsByDestination: ascending blob, each in ascending equation), the starts of the runs (a blob and a
// cell block), one partial for each run and a tree over the partials of each blob. The totals go to the first
// `blob_count` entries of `group_totals`, as the GPU half writes them over the buffer that held the pocket pressures.
void ApplyGroupTotalsInReplay(
    const std::vector<CellEquation>& cell_equations,
    std::uint32_t blob_count,
    const std::vector<double>& values,
    grid::ReplayLaunch launch,
    std::vector<double>& group_totals
) {
  const auto equation_count = static_cast<std::uint32_t>(cell_equations.size());
  std::vector<std::uint32_t> order;
  std::vector<std::uint32_t> first_of_group(blob_count + 1, 0);
  for (std::uint32_t blob = 0; blob < blob_count; ++blob) {
    first_of_group[blob] = static_cast<std::uint32_t>(order.size());
    for (std::uint32_t equation = 0; equation < equation_count; ++equation) {
      if (cell_equations[equation].blob_index == blob) {
        order.push_back(equation);
      }
    }
  }
  first_of_group[blob_count] = static_cast<std::uint32_t>(order.size());
  std::vector<std::uint32_t> run_flags(equation_count, 0);
  grid::ApplyEveryThreadOfLaunch(equation_count, launch, [&](std::size_t position) {
    run_flags[position] =
        ComputeIsBlobRunStartAt(cell_equations.data(), order.data(), static_cast<std::uint32_t>(position)) ? 1U : 0U;
    return true;
  });
  const std::vector<std::uint32_t> run_index = ComputePrefixSums(run_flags);
  std::vector<double> run_partials(run_index[equation_count], -1.0);
  grid::ApplyEveryThreadOfLaunch(equation_count, launch, [&](std::size_t position) {
    const auto at = static_cast<std::uint32_t>(position);
    if (run_flags[position] != 0) {
      run_partials[run_index[position]] =
          ComputeRunPartialOfBlobAt(cell_equations.data(), order.data(), equation_count, values.data(), at);
    }
    return true;
  });
  EXPECT_GE(group_totals.size(), blob_count);
  grid::ApplyEveryThreadOfLaunch(blob_count, launch, [&](std::size_t blob) {
    group_totals[blob] =
        ComputeTotalOfBlobAt(run_partials.data(), run_index[first_of_group[blob]], run_index[first_of_group[blob + 1]]);
    return true;
  });
}

// The rates and the sealed check of every blob (BuildBlobsOfEquations after the classes and the filled volumes, or
// ApplyAddedVolumeRate): the right-hand side of each equation, the totals and the check of each blob. Returns the
// failure, if any.
std::optional<PressureFailure> ApplyBlobRatesInReplay(
    const EquationCall& call,
    const std::vector<CellConnection>& connections,
    std::vector<CellEquation>& cell_equations,
    std::vector<PressureBlob>& blobs,
    const std::vector<std::uint32_t>& equation_of_cell,
    MismatchCheck mismatch_check,
    double max_volume_error_rate,
    grid::ReplayLaunch launch,
    std::vector<double>& group_totals
) {
  const auto equation_count = static_cast<std::uint32_t>(cell_equations.size());
  const auto connection_count = static_cast<std::uint32_t>(connections.size());
  std::vector<double> values(equation_count, -1.0);
  std::uint64_t first_key = kNoFailureKey;
  grid::ApplyEveryThreadOfLaunch(equation_count, launch, [&](std::size_t equation) {
    first_key = std::min(
        first_key,
        ApplyRightHandSideAt(
            call,
            connections.data(),
            connection_count,
            cell_equations.data(),
            blobs.data(),
            static_cast<std::uint32_t>(equation),
            values.data()
        )
    );
    return true;
  });
  if (first_key != kNoFailureKey) {
    return ReadFailureInReplay(
        call.cell_place_count,
        launch,
        first_key,
        [&](std::uint32_t cell_place, std::uint64_t failure_key) {
          return FindBlobCellFailureIfKeyMatches(equation_of_cell.data(), values.data(), cell_place, failure_key);
        }
    );
  }
  const auto blob_count = static_cast<std::uint32_t>(blobs.size());
  ApplyGroupTotalsInReplay(cell_equations, blob_count, values, launch, group_totals);
  grid::ApplyEveryThreadOfLaunch(blob_count, launch, [&](std::size_t blob) {
    first_key = std::min(
        first_key,
        ApplyBlobRateAt(
            blobs.data(),
            static_cast<std::uint32_t>(blob),
            group_totals[blob],
            max_volume_error_rate,
            mismatch_check
        )
    );
    return true;
  });
  if (first_key != kNoFailureKey) {
    return ReadFailureInReplay(
        call.cell_place_count,
        launch,
        first_key,
        [&](std::uint32_t cell_place, std::uint64_t failure_key) {
          return FindBlobFailureIfKeyMatches(
              blobs.data(),
              cell_equations.data(),
              equation_of_cell.data(),
              cell_place,
              max_volume_error_rate,
              mismatch_check,
              failure_key
          );
        }
    );
  }
  return std::nullopt;
}

// The pressure of each air pocket of `inputs`, in pocket order, as the CPU half hands them to the steps.
std::vector<double> BuildPocketPressures(const EquationInputs& inputs) {
  std::vector<double> pressures;
  if (inputs.air_pockets != nullptr) {
    for (const AirPocket& pocket : inputs.air_pockets->pockets) {
      pressures.push_back(pocket.pressure_above_atmosphere);
    }
  }
  return pressures;
}

// The call the CPU half builds, over the arrays of `inputs` and the arrays of the result. The pressures of the air
// pockets are read from `pocket_pressures`, which the GPU half keeps in the buffer of the blob totals.
EquationCall BuildCall(
    const EquationInputs& inputs,
    const std::vector<std::uint32_t>& equation_of_cell,
    const double* pocket_pressures
) {
  const grid::StaggeredGrid& staggered_grid = *inputs.grid;
  const std::size_t pocket_count = inputs.air_pockets != nullptr ? inputs.air_pockets->pockets.size() : 0;
  return {
      .tables = staggered_grid.tables(RunOn::kCpu),
      .cell_place_count = staggered_grid.counts().cell_blocks * kCellsPerBlock,
      .equation_count = 0,
      .cells = inputs.geometry.cells->data(),
      .face_pieces = inputs.geometry.face_pieces->data(),
      .mixture_density = inputs.mixture_density->data(),
      .carried_pressure = inputs.carried_pressure->data(),
      .bulk_stiffness = inputs.bulk_stiffness->data(),
      .added_volume_rate = inputs.added_volume_rate != nullptr ? inputs.added_volume_rate->data() : nullptr,
      .velocity_before_pressure = inputs.velocity_before_pressure->data(),
      .equation_of_cell = equation_of_cell.data(),
      .pocket_of_cell = inputs.air_pockets != nullptr ? inputs.air_pockets->pocket_of_cell->data() : nullptr,
      .pocket_pressure_above_atmosphere = pocket_count > 0 ? pocket_pressures : nullptr,
      .pocket_count = static_cast<std::uint32_t>(pocket_count),
      .gas_pressure_above_atmosphere =
          inputs.gas_pressure_above_atmosphere != nullptr ? inputs.gas_pressure_above_atmosphere->data() : nullptr,
      .holds_tracked_gas = inputs.holds_tracked_gas != nullptr ? inputs.holds_tracked_gas->data() : nullptr,
      .material_boundaries = inputs.material_boundaries.data(),
      .material_boundary_count = static_cast<std::uint32_t>(inputs.material_boundaries.size()),
      .step_duration = inputs.geometry.step_duration,
      .surface_tension_with_air = inputs.surface_tension_with_air,
      .lightest_density = inputs.lightest_density,
  };
}

// The labels, numbering, classes and filled volumes of the blobs, then their rates and the sealed check.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each launch of the replay is a nested lambda.
std::optional<PressureFailure> ApplyBlobsInReplay(
    const EquationCall& call,
    CallResult& outcome,
    std::span<const FreeSolidPush> pushes,
    MismatchCheck mismatch_check,
    double max_volume_error_rate,
    grid::ReplayLaunch launch,
    std::vector<double>& group_totals
) {
  const auto equation_count = static_cast<std::uint32_t>(outcome.cell_equations.size());
  std::vector<std::uint32_t> labels(equation_count, 0);
  grid::ApplyEveryThreadOfLaunch(equation_count, launch, [&](std::size_t equation) {
    labels[equation] = static_cast<std::uint32_t>(equation);
    return true;
  });
  std::vector<std::uint64_t> join_pairs;
  for (std::size_t push = 1; push < pushes.size(); ++push) {
    if (pushes[push].solid_index == pushes[push - 1].solid_index) {
      join_pairs.push_back(ToJoinPair(pushes[push - 1].equation_index, pushes[push].equation_index));
    }
  }
  const std::uint64_t pass_limit = std::uint64_t{equation_count} + 2;
  bool is_settled = false;
  for (std::uint64_t pass = 0; pass < pass_limit && !is_settled; ++pass) {
    bool is_lowered = false;
    grid::ApplyEveryThreadOfLaunch(outcome.connections.size(), launch, [&](std::size_t index) {
      is_lowered = ApplyJoinedConnectionAt(labels.data(), outcome.connections[index], PlainLabelLowering{labels.data()})
          || is_lowered;
      return true;
    });
    grid::ApplyEveryThreadOfLaunch(join_pairs.size(), launch, [&](std::size_t index) {
      is_lowered = ApplyJoinedPairAt(labels.data(), join_pairs[index], PlainLabelLowering{labels.data()}) || is_lowered;
      return true;
    });
    grid::ApplyEveryThreadOfLaunch(equation_count, launch, [&](std::size_t equation) {
      is_lowered = ApplyPointerJump(labels.data(), static_cast<std::uint32_t>(equation)) || is_lowered;
      return true;
    });
    is_settled = !is_lowered;
  }
  EXPECT_TRUE(is_settled);
  std::vector<std::uint32_t> root_flags(equation_count, 0);
  grid::ApplyEveryThreadOfLaunch(equation_count, launch, [&](std::size_t equation) {
    root_flags[equation] = ComputeIsBlobRootAt(labels.data(), static_cast<std::uint32_t>(equation)) ? 1U : 0U;
    return true;
  });
  const std::vector<std::uint32_t> root_prefix = ComputePrefixSums(root_flags);
  const std::uint32_t blob_count = root_prefix[equation_count];
  outcome.blobs.assign(blob_count, PressureBlob{.first_cell_index = {.value = 0xDEADU}});
  grid::ApplyEveryThreadOfLaunch(equation_count, launch, [&](std::size_t equation) {
    EXPECT_EQ(
        ApplyBlobNumberAt(
            labels.data(),
            root_prefix.data(),
            static_cast<std::uint32_t>(equation),
            outcome.cell_equations.data(),
            outcome.blobs.data()
        ),
        kNoFailureKey
    );
    return true;
  });
  std::vector<std::uint32_t> ranks(blob_count, ToBlobRank(BlobClass::kSealed));
  grid::ApplyEveryThreadOfLaunch(outcome.connections.size(), launch, [&](std::size_t index) {
    const std::uint32_t blob = FindBlobOfAirEndAt(outcome.connections[index], outcome.cell_equations.data());
    if (blob != kNoBlob) {
      ranks[blob] = std::min(ranks[blob], ToBlobRank(BlobClass::kHasReferencePressure));
    }
    return true;
  });
  grid::ApplyEveryThreadOfLaunch(equation_count, launch, [&](std::size_t equation) {
    if (outcome.cell_equations[equation].squeeze_allowance > 0.0) {
      const std::uint32_t blob = outcome.cell_equations[equation].blob_index;
      ranks[blob] = std::min(ranks[blob], ToBlobRank(BlobClass::kCanBeSqueezed));
    }
    return true;
  });
  grid::ApplyEveryThreadOfLaunch(blob_count, launch, [&](std::size_t blob) {
    outcome.blobs[blob].blob_class = ToBlobClass(ranks[blob]);
    return true;
  });
  std::vector<double> filled_volumes(equation_count, 0.0);
  for (std::uint32_t equation = 0; equation < equation_count; ++equation) {
    filled_volumes[equation] = outcome.cell_equations[equation].filled_volume;
  }
  ApplyGroupTotalsInReplay(outcome.cell_equations, blob_count, filled_volumes, launch, group_totals);
  for (std::uint32_t blob = 0; blob < blob_count; ++blob) {
    outcome.blobs[blob].filled_volume = group_totals[blob];
  }
  return ApplyBlobRatesInReplay(
      call,
      outcome.connections,
      outcome.cell_equations,
      outcome.blobs,
      outcome.equation_of_cell,
      mismatch_check,
      max_volume_error_rate,
      launch,
      group_totals
  );
}

// Runs every launch of the build over the threads of `launch`, as the GPU half does.
CallResult ApplyBuildInReplay(const EquationInputs& inputs, grid::ReplayLaunch launch) {
  CallResult outcome;
  const std::uint32_t block_count = inputs.grid->counts().cell_blocks;
  const std::uint32_t cell_place_count = block_count * kCellsPerBlock;
  const std::uint32_t face_place_count = block_count * kFacesPerBlock;
  outcome.equation_of_cell.assign(cell_place_count, 0xDEADU);
  outcome.first_equation_of_block.assign(block_count, 0xDEADU);
  // The buffer of the blob totals holds the pocket pressures first, as on the GPU: the connection stages read them, and
  // the totals of the blobs overwrite them afterwards.
  outcome.group_totals.assign(cell_place_count, -1.0);
  const std::vector<double> pocket_pressures = BuildPocketPressures(inputs);
  for (std::size_t pocket = 0; pocket < pocket_pressures.size(); ++pocket) {
    outcome.group_totals[pocket] = pocket_pressures[pocket];
  }
  EquationCall call = BuildCall(inputs, outcome.equation_of_cell, outcome.group_totals.data());

  // The list of material boundaries: one thread for each entry offers the key of a failing entry.
  const auto boundary_count = static_cast<std::uint32_t>(inputs.material_boundaries.size());
  std::uint64_t first_key = kNoFailureKey;
  grid::ApplyEveryThreadOfLaunch(boundary_count, launch, [&](std::size_t entry) {
    first_key = std::min(
        first_key,
        ApplyBoundaryListCheckAt(inputs.material_boundaries.data(), static_cast<std::uint32_t>(entry), face_place_count)
    );
    return true;
  });
  if (first_key != kNoFailureKey) {
    outcome.failure =
        ReadFailureInReplay(boundary_count, launch, first_key, [&](std::uint32_t entry, std::uint64_t failure_key) {
          return FindBoundaryListFailureIfKeyMatches(inputs.material_boundaries.data(), entry, failure_key);
        });
    return outcome;
  }

  // The equations.
  std::vector<std::uint32_t> equation_counts(block_count, 0);
  grid::ApplyEveryThreadOfLaunch(block_count, launch, [&](std::size_t block) {
    equation_counts[block] = ComputeEquationCountOfBlockAt(call.cells, static_cast<std::uint32_t>(block));
    return true;
  });
  const std::vector<std::uint32_t> equation_prefix = ComputePrefixSums(equation_counts);
  call.equation_count = equation_prefix[block_count];
  outcome.cell_equations.assign(call.equation_count, CellEquation{.own_weight = -1.0});
  grid::ApplyEveryThreadOfLaunch(cell_place_count, launch, [&](std::size_t cell_place) {
    first_key = std::min(
        first_key,
        ApplyEquationAt(
            call,
            equation_prefix.data(),
            static_cast<std::uint32_t>(cell_place),
            outcome.cell_equations.data(),
            outcome.equation_of_cell.data(),
            outcome.first_equation_of_block.data()
        )
    );
    return true;
  });
  if (first_key != kNoFailureKey) {
    outcome.failure = ReadFailureInReplay(
        cell_place_count,
        launch,
        first_key,
        [&](std::uint32_t cell_place, std::uint64_t failure_key) {
          return FindEquationFailureIfKeyMatches(call, cell_place, failure_key);
        }
    );
    return outcome;
  }

  // The connections.
  std::vector<std::uint32_t> flags(face_place_count, 0xDEADU);
  grid::ApplyEveryThreadOfLaunch(face_place_count, launch, [&](std::size_t face_place) {
    first_key =
        std::min(first_key, ApplyConnectionChoiceAt(call, static_cast<std::uint32_t>(face_place), flags.data()));
    return true;
  });
  if (first_key != kNoFailureKey) {
    outcome.failure = ReadFailureInReplay(
        face_place_count,
        launch,
        first_key,
        [&](std::uint32_t face_place, std::uint64_t failure_key) {
          return FindConnectionFailureIfKeyMatches(call, face_place, failure_key);
        }
    );
    return outcome;
  }
  std::vector<std::uint32_t> connection_counts(block_count, 0);
  grid::ApplyEveryThreadOfLaunch(block_count, launch, [&](std::size_t block) {
    connection_counts[block] = ComputeConnectionCountOfBlockAt(flags.data(), static_cast<std::uint32_t>(block));
    return true;
  });
  const std::vector<std::uint32_t> connection_prefix = ComputePrefixSums(connection_counts);
  outcome.connections.assign(connection_prefix[block_count], CellConnection{.open_area = -1.0});
  grid::ApplyEveryThreadOfLaunch(face_place_count, launch, [&](std::size_t face_place) {
    EXPECT_EQ(
        ApplyConnectionEntryAt(
            call,
            flags.data(),
            connection_prefix.data(),
            static_cast<std::uint32_t>(face_place),
            outcome.connections.data()
        ),
        kNoFailureKey
    );
    return true;
  });

  // The balances, summed for each equation, and the check of each cell's sums.
  const auto connection_count = static_cast<std::uint32_t>(outcome.connections.size());
  grid::ApplyEveryThreadOfLaunch(call.equation_count, launch, [&](std::size_t equation) {
    const BalanceResult balanced = ApplyPiecesToBalanceOfEquation(
        call,
        outcome.connections.data(),
        connection_count,
        static_cast<std::uint32_t>(equation),
        outcome.cell_equations.data()
    );
    if (balanced.error != PressureError::kNone) {
      first_key = std::min(first_key, ComputeBalanceFailureKey(balanced.face_place));
    }
    return true;
  });
  if (first_key != kNoFailureKey) {
    outcome.failure = ReadFailureInReplay(
        face_place_count,
        launch,
        first_key,
        [&](std::uint32_t face_place, std::uint64_t failure_key) {
          return FindBalanceFailureIfKeyMatches(call, face_place, failure_key);
        }
    );
    return outcome;
  }
  grid::ApplyEveryThreadOfLaunch(call.equation_count, launch, [&](std::size_t equation) {
    const CellEquation& cell = outcome.cell_equations[equation];
    if (CheckBalanceSumsOfEquation(cell).error != PressureError::kNone) {
      first_key = std::min(first_key, ComputeBalanceSumFailureKey(cell.cell_index.value));
    }
    return true;
  });
  if (first_key != kNoFailureKey) {
    outcome.failure = ReadFailureInReplay(
        cell_place_count,
        launch,
        first_key,
        [&](std::uint32_t cell_place, std::uint64_t failure_key) {
          return FindBalanceSumFailureIfKeyMatches(
              outcome.cell_equations.data(),
              outcome.equation_of_cell.data(),
              cell_place,
              failure_key
          );
        }
    );
    return outcome;
  }

  // The blobs.
  outcome.failure = ApplyBlobsInReplay(
      call,
      outcome,
      inputs.free_solid_pushes,
      inputs.sealed_blob_check == SealedBlobCheck::kWhenBuilt ? MismatchCheck::kChecked : MismatchCheck::kNotChecked,
      inputs.max_volume_error_rate,
      launch,
      outcome.group_totals
  );
  return outcome;
}

// The equations, connections, cell numbers and blobs of a finished build, copied from the buffers.
CallResult ReadOutcome(const EquationInputs& inputs, const PressureBuffers& buffers, const PressureEquations& built) {
  CallResult outcome;
  const PressureArrays& arrays = ToPressureArrays(buffers);
  const std::uint32_t block_count = inputs.grid->counts().cell_blocks;
  outcome.cell_equations.resize(built.equation_count);
  for (std::uint32_t equation = 0; equation < built.equation_count; ++equation) {
    outcome.cell_equations[equation] = arrays.cell_equations.data()[equation];
  }
  outcome.connections.resize(built.connection_count);
  for (std::uint32_t index = 0; index < built.connection_count; ++index) {
    outcome.connections[index] = arrays.connections.data()[index];
  }
  outcome.equation_of_cell.resize(std::size_t{block_count} * kCellsPerBlock);
  for (std::size_t place = 0; place < outcome.equation_of_cell.size(); ++place) {
    outcome.equation_of_cell[place] = arrays.equation_of_cell.data()[place];
  }
  outcome.first_equation_of_block.resize(block_count);
  for (std::uint32_t block = 0; block < block_count; ++block) {
    outcome.first_equation_of_block[block] = arrays.first_equation_of_block.data()[block];
  }
  outcome.blobs.resize(built.blobs.size());
  for (std::size_t blob = 0; blob < built.blobs.size(); ++blob) {
    outcome.blobs[blob] = built.blobs[blob];
  }
  return outcome;
}

// The outcome of BuildPressureEquations on `inputs`, read from the buffers.
CallResult BuildOnCpu(const EquationInputs& inputs, PressureBuffers& buffers) {
  const std::expected<PressureEquations, PressureFailure> built = BuildPressureEquations(inputs, buffers);
  if (!built.has_value()) {
    CallResult failed;
    failed.failure = built.error();
    return failed;
  }
  return ReadOutcome(inputs, buffers, *built);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
void CheckSameOutcome(const std::string& where, const CallResult& expected, const CallResult& replayed) {
  ASSERT_EQ(expected.failure.has_value(), replayed.failure.has_value()) << where;
  if (expected.failure.has_value() && replayed.failure.has_value()) {
    EXPECT_EQ(ToFieldWords(*replayed.failure), ToFieldWords(*expected.failure)) << where;
    return;
  }
  EXPECT_EQ(replayed.equation_of_cell, expected.equation_of_cell) << where;
  EXPECT_EQ(replayed.first_equation_of_block, expected.first_equation_of_block) << where;
  ASSERT_EQ(replayed.cell_equations.size(), expected.cell_equations.size()) << where;
  for (std::size_t equation = 0; equation < expected.cell_equations.size(); ++equation) {
    ASSERT_EQ(ToFieldWords(replayed.cell_equations[equation]), ToFieldWords(expected.cell_equations[equation]))
        << where << ": equation " << equation;
  }
  ASSERT_EQ(replayed.connections.size(), expected.connections.size()) << where;
  for (std::size_t index = 0; index < expected.connections.size(); ++index) {
    ASSERT_EQ(ToFieldWords(replayed.connections[index]), ToFieldWords(expected.connections[index]))
        << where << ": connection " << index;
  }
  ASSERT_EQ(replayed.blobs.size(), expected.blobs.size()) << where;
  for (std::size_t blob = 0; blob < expected.blobs.size(); ++blob) {
    ASSERT_EQ(ToFieldWords(replayed.blobs[blob]), ToFieldWords(expected.blobs[blob])) << where << ": blob " << blob;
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

// Builds on the CPU, then replays in every launch and compares. `scene` is a function that builds a fresh scene and
// gives its inputs and buffers; a failing case may change the inputs first.
void CheckInputsBuildInReplay(
    const std::string& name,
    const EquationInputs& inputs,
    PressureBuffers& buffers,
    bool is_failure_expected
) {
  const CallResult expected = BuildOnCpu(inputs, buffers);
  ASSERT_EQ(expected.failure.has_value(), is_failure_expected) << name;
  for (const grid::ReplayLaunch launch : BuildLaunches()) {
    const CallResult replayed = ApplyBuildInReplay(inputs, launch);
    CheckSameOutcome(BuildLaunchName(name, launch), expected, replayed);
  }
}

template <typename Scene>
void CheckBuildInReplay(const std::string& name, Scene& scene, bool is_failure_expected) {
  CheckInputsBuildInReplay(name, scene.inputs(), *scene.held.buffers, is_failure_expected);
}

TEST(PressureEquationsStepsInEveryThreadOrder, HydrostaticColumn_EqualsTheCpu) {
  std::expected<std::unique_ptr<EquationScene>, PressureFailure> scene = BuildHydrostaticColumn(RunOn::kCpu, 4);
  ASSERT_TRUE(scene.has_value());
  CheckBuildInReplay("hydrostatic column", **scene, false);
}

TEST(PressureEquationsStepsInEveryThreadOrder, MixedSizeSceneWithPushes_EqualsTheCpu) {
  std::expected<std::unique_ptr<EquationScene>, PressureFailure> scene =
      BuildMixedSizeScene(RunOn::kCpu, {.x = 4, .y = 4, .z = 4}, 0.0);
  ASSERT_TRUE(scene.has_value());
  EXPECT_FALSE((*scene)->arrays.free_solid_pushes.empty());
  CheckBuildInReplay("mixed-size scene", **scene, false);
}

TEST(PressureEquationsStepsInEveryThreadOrder, ThreeBodies_EqualsTheCpu) {
  ThreeBodies bodies = BuildThreeBodies();
  ASSERT_NE(bodies.scene, nullptr);
  CheckBuildInReplay("three bodies", *bodies.scene, false);
}

TEST(PressureEquationsStepsInEveryThreadOrder, SealedBoxWithinTheLimit_EqualsTheCpu) {
  std::unique_ptr<BoxScene> scene = BuildFullBox();
  ASSERT_NE(scene, nullptr);
  CheckBuildInReplay("sealed box", *scene, false);
}

TEST(PressureEquationsStepsInEveryThreadOrder, SealedBoxPushedIn_FailsWithTheCpuFailure) {
  std::unique_ptr<BoxScene> scene = BuildFullBox();
  ASSERT_NE(scene, nullptr);
  scene->DriveLowSideOfX(0.1 * kBoxPieceArea);
  CheckBuildInReplay("sealed box pushed in", *scene, true);
}

TEST(PressureEquationsStepsInEveryThreadOrder, SealedBoxWithRateThatOverflows_FailsWithTheCpuFailure) {
  std::unique_ptr<BoxScene> scene = BuildFullBox();
  ASSERT_NE(scene, nullptr);
  scene->DriveLowSideOfX(std::numeric_limits<double>::max() / 8.0);
  CheckBuildInReplay("sealed box with an overflowing rate", *scene, true);
}

TEST(PressureEquationsStepsInEveryThreadOrder, BadDensityInTwoCells_ReportsTheLowerCell) {
  std::unique_ptr<BoxScene> scene = BuildFullBox();
  ASSERT_NE(scene, nullptr);
  scene->arrays.mixture_density.data()[40] = std::numeric_limits<double>::quiet_NaN();
  scene->arrays.mixture_density.data()[9] = -1.0;
  CheckBuildInReplay("bad density", *scene, true);
}

TEST(PressureEquationsStepsInEveryThreadOrder, BadVelocityOnTwoPieces_ReportsTheLowerPiece) {
  std::unique_ptr<BoxScene> scene = BuildFullBox();
  ASSERT_NE(scene, nullptr);
  const grid::GridTables tables = scene->tables();
  std::vector<std::uint32_t> places;
  for (std::uint32_t place = 0; place < scene->block_count * kFacesPerBlock && places.size() < 2; ++place) {
    if (tables.face_piece_kinds[place] == grid::FacePieceKind::kBetweenCells) {
      places.push_back(place);
    }
  }
  ASSERT_EQ(places.size(), 2U);
  scene->arrays.velocity_before_pressure.data()[places[1]] = std::numeric_limits<double>::quiet_NaN();
  scene->arrays.velocity_before_pressure.data()[places[0]] = std::numeric_limits<double>::infinity();
  CheckBuildInReplay("bad velocity", *scene, true);
}

TEST(PressureEquationsStepsInEveryThreadOrder, SumsThatOverflow_FailAtTheLowerCell) {
  std::unique_ptr<BoxScene> scene = BuildFullBox();
  ASSERT_NE(scene, nullptr);
  const grid::GridTables tables = scene->tables();
  // Two pieces of the cell at place 21, each finite, whose flows add to more than the largest double.
  const grid::CellFacePieces pieces = grid::FindFacePieces(tables, {.value = 21});
  ASSERT_GE(pieces.count, 2);
  // Each piece takes the sign that makes its contribution to the flow imbalance of this cell -max: the cell loses the
  // flow of a piece at its low end and gains that of a piece at its high end.
  for (int piece = 0; piece < 2; ++piece) {
    const grid::FacePlaceIndex face = pieces.faces[piece];
    const bool is_low_end = grid::FindCellLow(tables, face).value == 21;
    scene->snapshot.stored->face_pieces.data()[face.value].solid_volume_rate =
        is_low_end ? std::numeric_limits<double>::max() : -std::numeric_limits<double>::max();
  }
  CheckBuildInReplay("overflowing sums", *scene, true);
}

// The rates of ApplyAddedVolumeRate: 1e-7 m3/s in every third cell, -0.5e-7 in the others.
std::vector<double> BuildRates(std::uint32_t cell_place_count) {
  std::vector<double> rates(cell_place_count, 0.0);
  for (std::uint32_t place = 0; place < cell_place_count; ++place) {
    rates[place] = (place % 3 == 0 ? 1.0 : -0.5) * 1e-7;
  }
  return rates;
}

// Replays ApplyAddedVolumeRate over `before` (a finished build) with `rates`: the check of each rate, the rates copied
// to the equations, then the rates of the blobs. Returns the failure, if any; `replayed` holds the new state.
std::optional<PressureFailure> ApplyRatesInReplay(
    const EquationInputs& inputs,
    const std::vector<double>& rates,
    SealedBlobCheck check,
    grid::ReplayLaunch launch,
    CallResult& replayed
) {
  const EquationCall call = BuildCall(inputs, replayed.equation_of_cell, nullptr);
  const auto equation_count = static_cast<std::uint32_t>(replayed.cell_equations.size());
  std::vector<double> group_totals(replayed.cell_equations.size() + 1, -1.0);
  std::uint64_t first_key = kNoFailureKey;
  grid::ApplyEveryThreadOfLaunch(equation_count, launch, [&](std::size_t equation) {
    first_key = std::min(
        first_key,
        ApplyAddedRateCheckAt(replayed.cell_equations.data(), rates.data(), static_cast<std::uint32_t>(equation))
    );
    return true;
  });
  if (first_key != kNoFailureKey) {
    return ReadFailureInReplay(
        call.cell_place_count,
        launch,
        first_key,
        [&](std::uint32_t cell_place, std::uint64_t failure_key) {
          return FindAddedRateFailureIfKeyMatches(rates.data(), cell_place, failure_key);
        }
    );
  }
  grid::ApplyEveryThreadOfLaunch(equation_count, launch, [&](std::size_t equation) {
    replayed.cell_equations[equation].added_volume_rate = rates[replayed.cell_equations[equation].cell_index.value];
    return true;
  });
  return ApplyBlobRatesInReplay(
      call,
      replayed.connections,
      replayed.cell_equations,
      replayed.blobs,
      replayed.equation_of_cell,
      check == SealedBlobCheck::kWhenRatesApplied ? MismatchCheck::kChecked : MismatchCheck::kNotChecked,
      inputs.max_volume_error_rate,
      launch,
      group_totals
  );
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(PressureEquationsStepsInEveryThreadOrder, ApplyAddedVolumeRate_EqualsTheCpu) {
  for (const bool is_pushed : {false, true}) {
    for (const SealedBlobCheck check : {SealedBlobCheck::kWhenBuilt, SealedBlobCheck::kWhenRatesApplied}) {
      for (const bool is_rate_bad : {false, true}) {
        ThreeBodies bodies = BuildThreeBodies();
        ASSERT_NE(bodies.scene, nullptr);
        BoxScene& scene = *bodies.scene;
        if (is_pushed) {
          scene.DriveLowSideOfX(1e-5 * kBoxPieceArea);
        }
        EquationInputs inputs = scene.inputs();
        inputs.sealed_blob_check = check;
        const std::string name = std::string("three bodies, ") + (is_pushed ? "pushed, " : "at rest, ")
            + (check == SealedBlobCheck::kWhenBuilt ? "checked when built, " : "checked when rates applied, ")
            + (is_rate_bad ? "a bad rate" : "good rates");
        std::expected<PressureEquations, PressureFailure> built = BuildPressureEquations(inputs, *scene.held.buffers);
        if (!built.has_value()) {
          continue;  // The build failed on the CPU: the replay of the build is tested above.
        }
        const CallResult before = ReadOutcome(inputs, *scene.held.buffers, *built);
        const std::uint32_t cell_place_count = scene.block_count * kCellsPerBlock;
        std::vector<double> rates = BuildRates(cell_place_count);
        if (is_rate_bad) {
          rates[scene.PlaceOf(bodies.sealed[1])] = std::numeric_limits<double>::quiet_NaN();
          rates[scene.PlaceOf(bodies.open[0])] = std::numeric_limits<double>::infinity();
        }
        for (std::uint32_t place = 0; place < cell_place_count; ++place) {
          scene.arrays.added_volume_rate.data()[place] = rates[place];
        }
        const std::expected<void, PressureFailure> cpu_applied =
            ApplyAddedVolumeRate(scene.arrays.added_volume_rate, *built, *scene.held.buffers);
        for (const grid::ReplayLaunch launch : BuildLaunches()) {
          const std::string where = BuildLaunchName(name, launch);
          CallResult replayed = before;
          const std::optional<PressureFailure> failure = ApplyRatesInReplay(inputs, rates, check, launch, replayed);
          ASSERT_EQ(failure.has_value(), !cpu_applied.has_value()) << where;
          if (failure.has_value()) {
            EXPECT_EQ(ToFieldWords(*failure), ToFieldWords(cpu_applied.error())) << where;
            continue;
          }
          const CallResult expected = ReadOutcome(inputs, *scene.held.buffers, *built);
          CheckSameOutcome(where, expected, replayed);
        }
      }
    }
  }
}

// ComputeBlobOfCell: the blob of each cell place, and the fault of a cell whose equation names a blob past the list.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(PressureEquationsStepsInEveryThreadOrder, ComputeBlobOfCell_EqualsTheCpu) {
  for (const bool is_corrupt : {false, true}) {
    ThreeBodies bodies = BuildThreeBodies();
    ASSERT_NE(bodies.scene, nullptr);
    BoxScene& scene = *bodies.scene;
    const EquationInputs inputs = scene.inputs();
    const std::expected<PressureEquations, PressureFailure> built = BuildPressureEquations(inputs, *scene.held.buffers);
    ASSERT_TRUE(built.has_value());
    PressureArrays& arrays = ToPressureArrays(*scene.held.buffers);
    if (is_corrupt) {
      arrays.cell_equations.data()[2].blob_index = 99;
      arrays.cell_equations.data()[5].blob_index = 98;
    }
    const std::uint32_t cell_place_count = scene.block_count * kCellsPerBlock;
    const std::size_t bytes = ComputeRunMemoryPieceBytes(std::size_t{scene.block_count} * kCellsPerBlock * 4);
    std::expected<RunMemory, BufferError> memory = BuildRunMemory(RunOn::kCpu, bytes);
    ASSERT_TRUE(memory.has_value());
    std::expected<grid::CellValues<std::uint32_t>, grid::GridFailure> blob_of_cell =
        grid::BuildCellValues<std::uint32_t>(scene.test_grid.grid, *memory);
    ASSERT_TRUE(blob_of_cell.has_value());
    const std::expected<void, PressureFailure> cpu = ComputeBlobOfCell(*built, *blob_of_cell);
    const CallResult current = ReadOutcome(inputs, *scene.held.buffers, *built);
    const auto equation_count = static_cast<std::uint32_t>(current.cell_equations.size());
    const auto blob_count = static_cast<std::uint32_t>(current.blobs.size());
    for (const grid::ReplayLaunch launch : BuildLaunches()) {
      const std::string where = BuildLaunchName(is_corrupt ? "corrupt blob of cell" : "blob of cell", launch);
      std::vector<std::uint32_t> replayed(cell_place_count, 0xDEADU);
      std::uint64_t first_key = kNoFailureKey;
      grid::ApplyEveryThreadOfLaunch(cell_place_count, launch, [&](std::size_t cell_place) {
        first_key = std::min(
            first_key,
            ApplyBlobOfCellAt(
                current.equation_of_cell.data(),
                current.cell_equations.data(),
                equation_count,
                blob_count,
                static_cast<std::uint32_t>(cell_place),
                replayed.data()
            )
        );
        return true;
      });
      ASSERT_EQ(first_key != kNoFailureKey, !cpu.has_value()) << where;
      if (first_key != kNoFailureKey) {
        const PressureFailure failure = ReadFailureInReplay(
            cell_place_count,
            launch,
            first_key,
            [&](std::uint32_t cell_place, std::uint64_t failure_key) {
              return FindBlobOfCellFailureIfKeyMatches(
                  current.equation_of_cell.data(),
                  current.cell_equations.data(),
                  equation_count,
                  cell_place,
                  failure_key
              );
            }
        );
        EXPECT_EQ(ToFieldWords(failure), ToFieldWords(cpu.error())) << where;
        continue;
      }
      for (std::uint32_t place = 0; place < cell_place_count; ++place) {
        ASSERT_EQ(replayed[place], blob_of_cell->data()[place]) << where << ": cell " << place;
      }
    }
  }
}

// The pocket scene: two material boundaries, an air pocket and tracked gas, over 8 cell blocks. The connection stages
// read the pocket pressures from the buffer that the blob totals overwrite later, in every launch order.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(PressureEquationsStepsInEveryThreadOrder, PocketScene_EqualsTheCpu_AndTheTotalsOverwriteThePockets) {
  std::unique_ptr<PocketScene> scene = BuildPocketScene();
  ASSERT_NE(scene, nullptr);
  const EquationInputs inputs = scene->inputs();
  CheckInputsBuildInReplay("pocket scene", inputs, *scene->box->held.buffers, false);
  const std::vector<double> pocket_pressures = BuildPocketPressures(inputs);
  ASSERT_EQ(pocket_pressures.size(), 2U);
  for (const grid::ReplayLaunch launch : BuildLaunches()) {
    const CallResult replayed = ApplyBuildInReplay(inputs, launch);
    ASSERT_FALSE(replayed.failure.has_value()) << BuildLaunchName("pocket scene", launch);
    ASSERT_GE(replayed.blobs.size(), 2U);
    // The connections hold the pocket's 250 Pa and the gas's 400 Pa (and the surface tension): the stages read them
    // before the totals ran. The totals then overwrote the first entries of the buffer.
    bool is_pocket_pressure_in_a_connection = false;
    bool is_gas_pressure_in_a_connection = false;
    for (const CellConnection& connection : replayed.connections) {
      // 250 Pa of the pocket + 0.5 N/m x 1.5 1/m of surface tension; 400 Pa of the gas + 0.5 N/m x 0 1/m.
      is_pocket_pressure_in_a_connection =
          is_pocket_pressure_in_a_connection || connection.reference_pressure == 250.75;
      is_gas_pressure_in_a_connection = is_gas_pressure_in_a_connection || connection.reference_pressure == 400.0;
    }
    EXPECT_TRUE(is_pocket_pressure_in_a_connection) << BuildLaunchName("pocket scene", launch);
    EXPECT_TRUE(is_gas_pressure_in_a_connection) << BuildLaunchName("pocket scene", launch);
    EXPECT_NE(replayed.group_totals[0], pocket_pressures[0]) << BuildLaunchName("pocket scene", launch);
    EXPECT_NE(replayed.group_totals[1], pocket_pressures[1]) << BuildLaunchName("pocket scene", launch);
  }
}

// The boundary list of a GPU call is checked by one thread for each entry, and the failure is the CPU's walk's: the
// first failing entry of the list, which is not the entry with the smallest face place.
TEST(PressureEquationsStepsInEveryThreadOrder, BoundariesOutOfOrderOrRange_ReportTheFirstFailingEntry) {
  std::unique_ptr<PocketScene> scene = BuildPocketScene();
  ASSERT_NE(scene, nullptr);
  const std::vector<MaterialBoundary> good = scene->box->arrays.material_boundaries;
  ASSERT_EQ(good.size(), 2U);
  const MaterialBoundary beyond_the_grid = {.face_piece_index = {.value = 99999}, .low_share = 0.5};

  scene->box->arrays.material_boundaries = {good[1], good[0]};
  CheckInputsBuildInReplay("boundaries unsorted", scene->inputs(), *scene->box->held.buffers, true);
  EXPECT_EQ(
      BuildPressureEquations(scene->inputs(), *scene->box->held.buffers).error().face_piece_index.value,
      good[0].face_piece_index.value
  );

  scene->box->arrays.material_boundaries = {good[0], good[0]};
  CheckInputsBuildInReplay("boundary repeated", scene->inputs(), *scene->box->held.buffers, true);

  // Entry 0 is beyond the grid and entry 1 is then below it: the first failing entry is 0, whose face place is the
  // largest of the list.
  scene->box->arrays.material_boundaries = {beyond_the_grid, good[0], good[1]};
  CheckInputsBuildInReplay("first boundary beyond the grid", scene->inputs(), *scene->box->held.buffers, true);
  const auto beyond = BuildPressureEquations(scene->inputs(), *scene->box->held.buffers);
  ASSERT_FALSE(beyond.has_value());
  EXPECT_EQ(beyond.error().error, PressureError::kBadInput);
  EXPECT_EQ(beyond.error().face_piece_index.value, 99999U);

  scene->box->arrays.material_boundaries = {good[0], good[1], beyond_the_grid};
  CheckInputsBuildInReplay("last boundary beyond the grid", scene->inputs(), *scene->box->held.buffers, true);
}

// A boundary on a piece that is no connection between two equation cells fails in the connection stage, with the key
// of its piece, over the list the stage reads.
TEST(PressureEquationsStepsInEveryThreadOrder, BoundaryAtAPieceToASolid_FailsAtThatPiece) {
  std::unique_ptr<PocketScene> scene = BuildPocketScene();
  ASSERT_NE(scene, nullptr);
  std::vector<MaterialBoundary> list = scene->box->arrays.material_boundaries;
  list.push_back({.face_piece_index = scene->face_to_solid, .low_share = 0.5});
  std::ranges::sort(list, [](const MaterialBoundary& first, const MaterialBoundary& second) {
    return first.face_piece_index.value < second.face_piece_index.value;
  });
  scene->box->arrays.material_boundaries = list;
  CheckInputsBuildInReplay("boundary at a piece to a solid", scene->inputs(), *scene->box->held.buffers, true);
  const auto failed = BuildPressureEquations(scene->inputs(), *scene->box->held.buffers);
  ASSERT_FALSE(failed.has_value());
  EXPECT_EQ(failed.error().error, PressureError::kBadInput);
  EXPECT_EQ(failed.error().face_piece_index.value, scene->face_to_solid.value);
}

// Two sealed bodies of liquid in a box of 4 x 4 x 4 cells: a pair (0,0,0), (1,0,0) whose added volume rates are each
// 0.9 of the largest double, so each right-hand side is finite and the total of the blob overflows; and a single cell
// (0,3,3) whose added volume rate and the solid volume rate of its edge piece add up past the largest double, so its
// right-hand side is not finite. The pair's first cell has the lower cell place.
struct OverflowingBlobs {
  std::unique_ptr<BoxScene> scene;
  std::uint32_t pair_place = 0;
  std::uint32_t single_place = 0;
};

OverflowingBlobs BuildOverflowingBlobs(bool is_single_cell_overflowing) {
  OverflowingBlobs built;
  built.scene = BuildBoxScene({.x = 4, .y = 4, .z = 4});
  if (built.scene == nullptr) {
    return built;
  }
  BoxScene& scene = *built.scene;
  const grid::CellCoord pair_first = {.x = 0, .y = 0, .z = 0};
  const grid::CellCoord pair_second = {.x = 1, .y = 0, .z = 0};
  const grid::CellCoord single = {.x = 0, .y = 3, .z = 3};
  for (const grid::CellCoord coord : {pair_first, pair_second, single}) {
    scene.MakeLiquid(coord);
  }
  scene.OpenPieces();
  built.pair_place = scene.PlaceOf(pair_first);
  built.single_place = scene.PlaceOf(single);
  const double largest = std::numeric_limits<double>::max();
  scene.arrays.added_volume_rate.data()[built.pair_place] = 0.9 * largest;
  scene.arrays.added_volume_rate.data()[scene.PlaceOf(pair_second)] = 0.9 * largest;
  if (is_single_cell_overflowing) {
    scene.arrays.added_volume_rate.data()[built.single_place] = largest;
    // The piece on the grid's low side of x of the single cell: its solid volume rate adds to the cell's imbalance.
    const grid::GridTables tables = scene.tables();
    for (std::uint32_t place = 0; place < scene.block_count * kFacesPerBlock; ++place) {
      const grid::FacePlaceIndex face{place};
      if (tables.face_piece_kinds[place] == grid::FacePieceKind::kGridEdgeLow && grid::ToAxis(face) == Axis::kX
          && grid::FindCellHigh(tables, face).value == built.single_place) {
        scene.snapshot.stored->face_pieces.data()[place].solid_volume_rate = largest / 2.0;
      }
    }
  }
  return built;
}

// A blob whose total overflows (pass kPassBlobs, at the blob's first cell, the lower cell place) and a sealed cell
// whose right-hand side is not finite (pass kPassBlobRightHandSides, at a higher cell place) in one scene: the keys
// order by pass first, so the right-hand side is the smallest key and the one every launch order reports, as the CPU
// does. With the right-hand side repaired, the total of the blob is the failure.
TEST(PressureEquationsStepsInEveryThreadOrder, OverflowingTotalAndNotFiniteRightHandSide_ReportTheSmallestKey) {
  OverflowingBlobs both = BuildOverflowingBlobs(true);
  ASSERT_NE(both.scene, nullptr);
  ASSERT_LT(both.pair_place, both.single_place);
  CheckBuildInReplay("overflowing total and a right-hand side", *both.scene, true);
  const auto first = BuildPressureEquations(both.scene->inputs(), *both.scene->held.buffers);
  ASSERT_FALSE(first.has_value());
  EXPECT_EQ(first.error().error, PressureError::kNotFinite);
  EXPECT_EQ(first.error().cell_index.value, both.single_place);

  OverflowingBlobs total_only = BuildOverflowingBlobs(false);
  ASSERT_NE(total_only.scene, nullptr);
  CheckBuildInReplay("overflowing total only", *total_only.scene, true);
  const auto second = BuildPressureEquations(total_only.scene->inputs(), *total_only.scene->held.buffers);
  ASSERT_FALSE(second.has_value());
  EXPECT_EQ(second.error().error, PressureError::kNotFinite);
  EXPECT_EQ(second.error().cell_index.value, total_only.pair_place);
}

// The indexes of a geometry alone (ComputeEquationIndexes on the GPU): the count of each cell block at its first cell
// place, the one-thread sum with the total at cell place 1, the numbering of each block that reads its offset before it
// overwrites it. Only the output array is used, so the threads share no entry.
std::vector<std::uint32_t> ApplyIndexesInReplay(
    const CellGeometry* cells,
    std::uint32_t block_count,
    grid::ReplayLaunch launch,
    std::uint32_t& equation_count
) {
  std::vector<std::uint32_t> equation_of_cell(std::size_t{block_count} * kCellsPerBlock, 0xDEADU);
  grid::ApplyEveryThreadOfLaunch(block_count, launch, [&](std::size_t block) {
    WriteEquationCountOfBlockAt(cells, static_cast<std::uint32_t>(block), equation_of_cell.data());
    return true;
  });
  grid::ApplyEveryThreadOfLaunch(1, launch, [&](std::size_t) {
    static_cast<void>(ApplyEquationCountsToOffsets(equation_of_cell.data(), block_count));
    return true;
  });
  equation_count = equation_of_cell[1];
  grid::ApplyEveryThreadOfLaunch(block_count, launch, [&](std::size_t block) {
    ApplyEquationIndexesOfBlockAt(cells, static_cast<std::uint32_t>(block), equation_of_cell.data());
    return true;
  });
  return equation_of_cell;
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
void CheckIndexesInReplay(const std::string& name, const BoxScene& scene) {
  const std::size_t cell_places = std::size_t{scene.block_count} * kCellsPerBlock;
  std::expected<RunMemory, BufferError> memory =
      BuildRunMemory(RunOn::kCpu, ComputeRunMemoryPieceBytes(cell_places * sizeof(std::uint32_t)));
  ASSERT_TRUE(memory.has_value());
  auto equation_of_cell = grid::BuildCellValues<std::uint32_t>(scene.test_grid.grid, *memory);
  ASSERT_TRUE(equation_of_cell.has_value());
  const auto cpu_count =
      ComputeEquationIndexes(scene.snapshot.snapshot(), scene.test_grid.grid.all_blocks(), *equation_of_cell);
  ASSERT_TRUE(cpu_count.has_value()) << name;
  for (const grid::ReplayLaunch launch : BuildLaunches()) {
    const std::string where = BuildLaunchName(name, launch);
    std::uint32_t replayed_count = 0xDEADU;
    const std::vector<std::uint32_t> replayed =
        ApplyIndexesInReplay(scene.snapshot.stored->cells.data(), scene.block_count, launch, replayed_count);
    EXPECT_EQ(replayed_count, *cpu_count) << where;
    for (std::size_t place = 0; place < cell_places; ++place) {
      ASSERT_EQ(replayed[place], equation_of_cell->data()[place]) << where << ": cell place " << place;
    }
  }
}

TEST(PressureEquationsStepsInEveryThreadOrder, EquationIndexesOfAGeometry_EqualTheCpu) {
  const ThreeBodies bodies = BuildThreeBodies();
  ASSERT_NE(bodies.scene, nullptr);
  CheckIndexesInReplay("three bodies", *bodies.scene);
  std::unique_ptr<PocketScene> pockets = BuildPocketScene();
  ASSERT_NE(pockets, nullptr);
  CheckIndexesInReplay("pocket scene, 8 blocks", *pockets->box);
  const std::unique_ptr<BoxScene> full = BuildFullBox();
  ASSERT_NE(full, nullptr);
  CheckIndexesInReplay("full box", *full);
  const std::unique_ptr<BoxScene> solid = BuildBoxScene({.x = 8, .y = 8, .z = 8});
  ASSERT_NE(solid, nullptr);
  CheckIndexesInReplay("no equation at all", *solid);
}

}  // namespace
}  // namespace fluidity::pressure
