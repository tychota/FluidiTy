// Functional test: the per-item steps of the coupled solve pieces, run as the GPU runs them, give what the CPU gives.
//
// The GPU half of the coupled pieces (pressure/solve_pieces_gpu.h) runs the forms of pressure/coupled_solve_pieces.h
// that take a blob buffer, the scale of the faces or the given velocities of the joint solve as a few launches over the
// steps of pressure/solve_pieces_steps.h and pressure/coupled_pieces_steps.h: one thread for each connection (the
// push), each equation cell (the volume error and the own weight, each a gather over the cell's connections, its
// blocking-material faces and its free solids' pushes), each sealed gas blob (its equation, its own weight, its start
// pressure), each face (the velocity after the pressure, the push, the checks of the given values), each group of a
// free solid's pushes (its partials), and each free solid (the tree of its partials and its push). A failing item
// offers its failure key to a status record with an integer minimum; a second launch lets the item whose key is the
// smallest write the failure. This test replays every launch on the CPU, thread by thread, in launch order and in
// reverse, with the GPU's own number of threads and with seven threads that each take several items, on the coupled
// scenes of pressure/testing/coupled_scenes.h (faces, sealed gas blobs, both) and on the scene of two free solids
// with three faces added, and compares what the replay writes, to the bit, and the failure it finds with what
// the CPU form gives on the same scene.
//
// What is replayed: the push of every connection with a blob buffer; the volume error of every cell and every blob with
// the given material velocities and free-solid motions, for the given terms of a candidate and of a search direction;
// the own weight of every cell and every blob with the scale of the faces; the start pressure of the blobs; the
// velocity after the pressure of every face; the push on every face and on every free solid (the group partials, the
// tree, then dt times each entry); the checks of the given velocities, of the motions and of the scale of the faces.
// The lists of the free solids' pushes (by equation, by group) are those the GPU build writes (BuildFreeSolidLists); a
// sealed gas blob sums over its connections by the scan the forms use (no list by blob), which the CPU does too.
//
// Which wrong GPU half each test rejects: a cell that takes its free-solid pushes in another order than ascending push,
// or its faces in another order than the CPU's, gives other bits in the volume error; a free solid that sums its
// partials in another order, or from another cut of groups, gives other bits in its push; a failure that is the first
// to finish instead of the smallest key gives another failure in the reverse order; a given value that is checked after
// the form reads it gives another failure; a given-pressure check of a blob that recovers the pressure instead gives
// other bits in its volume error.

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
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/run_on.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/thread_replay.h"
#include "fluidity/pressure/coupled_pieces_steps.h"
#include "fluidity/pressure/coupled_solve_pieces.h"
#include "fluidity/pressure/coupled_solve_steps.h"
#include "fluidity/pressure/flow_imbalance.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_equations_steps.h"
#include "fluidity/pressure/pressure_error.h"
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
constexpr double kSentinel = 7777.0;  // Written before a call, so a place the call forgets to write shows.

template <typename Replay>
void ApplyEveryLaunch(Replay replay) {
  for (const grid::LaunchOrder order : grid::kLaunchOrders) {
    for (const std::size_t thread_count : kThreadCounts) {
      replay(grid::ReplayLaunch{.order = order, .thread_count = thread_count});
    }
  }
}

std::string BuildLaunchName(const std::string& scene, grid::ReplayLaunch launch) {
  return scene + (launch.order == grid::LaunchOrder::kForward ? ", forward, " : ", reverse, ")
      + std::to_string(launch.thread_count) + " threads";
}

// What one launch found: nothing, or the failure of the item with the smallest key.
using LaunchFailure = std::optional<PressureFailure>;

// Runs the launch of `item_count` items whose items are `body(item)`, each giving an OfferedFailure, as the GPU half
// does: every thread offers its item's key with a minimum, then a second run lets the item whose key is the smallest
// and that is the writer of its failure write it. Returns the failure, or nothing when no item failed.
template <typename Body>
LaunchFailure ComputeFailureOfLaunch(std::size_t item_count, grid::ReplayLaunch launch, Body body) {
  std::uint64_t first_key = kNoFailureKey;
  grid::ApplyEveryThreadOfLaunch(item_count, launch, [&](std::size_t item) {
    first_key = std::min(first_key, body(static_cast<std::uint32_t>(item)).failure_key);
    return true;
  });
  if (first_key == kNoFailureKey) {
    return std::nullopt;
  }
  PressureFailure failure = {.error = PressureError::kInternalFault};
  grid::ApplyEveryThreadOfLaunch(item_count, launch, [&](std::size_t item) {
    const OfferedFailure outcome = body(static_cast<std::uint32_t>(item));
    if (outcome.failure_key == first_key && outcome.is_failure_writer) {
      failure = outcome.failure;
    }
    return true;
  });
  return failure;
}

bool ComputeIsSameWord(double left, double right) {
  return std::bit_cast<std::uint64_t>(left) == std::bit_cast<std::uint64_t>(right);
}

void CheckSameFailure(const std::string& where, const PressureFailure& expected, const LaunchFailure& actual) {
  ASSERT_TRUE(actual.has_value()) << where;
  EXPECT_EQ(actual->error, expected.error) << where;
  EXPECT_EQ(actual->cell_index.value, expected.cell_index.value) << where;
  EXPECT_EQ(actual->face_piece_index.value, expected.face_piece_index.value) << where;
  EXPECT_TRUE(ComputeIsSameWord(actual->magnitude, expected.magnitude)) << where;
}

void CheckSameValues(
    const std::string& where,
    const double* replayed,
    const double* expected,
    const std::vector<std::uint32_t>& places
) {
  for (const std::uint32_t place : places) {
    EXPECT_TRUE(ComputeIsSameWord(replayed[place], expected[place]))
        << where << " place " << place << ": " << replayed[place] << " against " << expected[place];
  }
}

// One scene with its equations on the CPU, the lists of its free solids' pushes that the GPU build writes, and the
// patterns the pieces are given.
struct PieceCase {
  std::string name;
  std::unique_ptr<CoupledScene> coupled;  // Null for the scene of the free solids.
  std::unique_ptr<BoxScene> box;  // Null for a coupled scene.
  std::vector<BlockingMaterialFace> faces;  // Of the box.
  std::vector<double> motion_before_pressure;  // Of the box.
  EquationInputs inputs;
  PressureBuffers* buffers = nullptr;
  const grid::StaggeredGrid* staggered_grid = nullptr;
  std::expected<PressureEquations, PressureFailure> equations = std::unexpected(PressureFailure{});
  // The record the steps read: the build's, with the free solids' lists as the GPU build writes them.
  EquationArrays record;
  FreeSolidLists lists;
  std::vector<double> group_partials;
  std::vector<FreeSolidPushSum> push_sums;
  std::vector<FreeSolidPushSum> velocity_changes;
  std::uint32_t cell_place_count = 0;
  std::uint32_t face_place_count = 0;
  std::vector<std::uint32_t> cell_places;  // The cell place of each equation.
  // The patterns.
  std::vector<double> pressure;
  std::vector<double> velocity;
  std::vector<double> connection_scale;
  std::vector<double> gas_pressure;
  std::vector<double> material_velocity;
  std::vector<double> material_face_scale;
  std::vector<double> motion;
  std::vector<double> motion_before;
};

double ToPatternPressure(std::size_t place) {
  return 100.0 + (7.0 * static_cast<double>(place % 5)) + (0.001 * static_cast<double>(place));
}

double ToPatternScale(std::size_t place) {
  return 0.25 + (0.75 * static_cast<double>(place % 4) / 3.0);
}

// A velocity after pressure: the one before it, with a change at each connection.
void BuildVelocityPattern(PieceCase& built) {
  built.velocity.resize(built.face_place_count);
  for (std::uint32_t place = 0; place < built.face_place_count; ++place) {
    built.velocity[place] = built.inputs.velocity_before_pressure->data()[place];
  }
  for (std::uint32_t index = 0; index < built.record.connection_count; ++index) {
    const std::uint32_t place = built.record.connections[index].face_piece_index.value;
    built.velocity[place] += 0.1 * std::sin(static_cast<double>(place) + 1.0);
  }
}

// Finishes a case whose inputs and buffers are set: builds the equations, the replay record and the patterns.
bool BuildEquationsOfCase(PieceCase& built) {
  built.equations = BuildPressureEquations(built.inputs, *built.buffers);
  EXPECT_TRUE(built.equations.has_value()) << built.name;
  if (!built.equations.has_value()) {
    return false;
  }
  built.record = *built.equations->arrays;
  built.cell_place_count = built.record.cell_block_count * static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
  built.face_place_count = built.record.cell_block_count * static_cast<std::uint32_t>(grid::kFacePlacesPerBlock);
  for (std::uint32_t equation = 0; equation < built.record.equation_count; ++equation) {
    built.cell_places.push_back(built.record.cell_equations[equation].cell_index.value);
  }
  // The lists of the free solids' pushes, as ApplyFreeSolidArraysOnGpu writes them.
  const std::span<const std::uint32_t> first_equation_of_block(
      built.record.first_equation_of_block,
      built.record.cell_block_count
  );
  built.lists = BuildFreeSolidLists(
      built.equations->free_solid_pushes,
      built.record.free_solid_count,
      built.record.equation_count,
      first_equation_of_block
  );
  built.group_partials.assign((std::size_t{6} * (built.lists.group_first_push.size() - 1)) + 1, 0.0);
  built.push_sums.assign(std::size_t{built.record.free_solid_count} + 1, FreeSolidPushSum{});
  built.velocity_changes.assign(std::size_t{built.record.free_solid_count} + 1, FreeSolidPushSum{});
  built.record.free_solids = {
      .pushes = built.equations->free_solid_pushes.data(),
      .push_starts = built.lists.push_starts.data(),
      .push_order = built.lists.push_order.data(),
      .group_first_push = built.lists.group_first_push.data(),
      .solid_first_group = built.lists.solid_first_group.data(),
      .group_partials = built.group_partials.data(),
      .velocity_changes = built.velocity_changes.data(),
      .push_count = static_cast<std::uint32_t>(built.equations->free_solid_pushes.size()),
      .group_count = static_cast<std::uint32_t>(built.lists.group_first_push.size() - 1),
  };
  built.record.free_solid_push_sums = built.push_sums.data();
  for (std::uint32_t place = 0; place < built.cell_place_count; ++place) {
    built.pressure.push_back(ToPatternPressure(place));
  }
  BuildVelocityPattern(built);
  for (std::uint32_t place = 0; place < built.face_place_count; ++place) {
    built.connection_scale.push_back(ToPatternScale(place));
  }
  for (std::uint32_t blob = 0; blob < built.record.sealed_gas_blob_count; ++blob) {
    built.gas_pressure.push_back(3.0 + (0.5 * static_cast<double>(blob)));
  }
  for (std::uint32_t face = 0; face < built.record.material_face_count; ++face) {
    const auto index = static_cast<double>(face);
    built.material_velocity.push_back(0.01 * (index + 1.0) * std::cos(index + 0.5));
    built.material_face_scale.push_back(0.25 + (0.25 * static_cast<double>(face % 3)));
  }
  for (std::uint32_t entry = 0; entry < 6 * built.record.free_solid_count; ++entry) {
    built.motion.push_back(0.02 * std::sin(static_cast<double>(entry) + 1.0));
    built.motion_before.push_back(0.01 * std::cos(static_cast<double>(entry)));
  }
  return true;
}

// The two cells at the ends of a face that is added to the scene of the free solids.
struct FaceEnds {
  grid::CellCoord low;
  grid::CellCoord high;
};

std::vector<std::unique_ptr<PieceCase>> BuildCases() {
  std::vector<std::unique_ptr<PieceCase>> cases;
  for (std::unique_ptr<CoupledScene>& scene : BuildCoupledScenes()) {
    auto built = std::make_unique<PieceCase>();
    built->name = scene->name;
    built->coupled = std::move(scene);
    built->inputs = built->coupled->inputs();
    built->buffers = built->coupled->scene().held.buffers.get();
    built->staggered_grid = &built->coupled->scene().test_grid.grid;
    if (BuildEquationsOfCase(*built)) {
      cases.push_back(std::move(built));
    }
  }
  // The scene of the two free solids with three faces: one between two liquid cells that a solid pushes, one
  // between two liquid cells of the second cell block, one with an air cell at its low end.
  auto solids = std::make_unique<PieceCase>();
  solids->name = "two free solids and three faces";
  solids->box = BuildBoxWithTwoFreeSolids(4);
  if (solids->box == nullptr) {
    ADD_FAILURE() << "the scene of two free solids did not build";
    return cases;
  }
  const BoxScene& box = *solids->box;
  const std::array<FaceEnds, 3> face_cells = {
      FaceEnds{.low = {.x = 0, .y = 0, .z = 0}, .high = {.x = 0, .y = 0, .z = 1}},
      FaceEnds{.low = {.x = 1, .y = 1, .z = 1}, .high = {.x = 2, .y = 1, .z = 1}},
      FaceEnds{.low = {.x = 5, .y = 2, .z = 1}, .high = {.x = 6, .y = 2, .z = 1}},
  };
  for (const FaceEnds& ends : face_cells) {
    const grid::FacePlaceIndex piece = box.FindFaceBetween(ends.low, ends.high);
    EXPECT_NE(piece.value, grid::kNoIndex);
    solids->faces.push_back({
        .face_piece_index = piece,
        .material_set = 0,
        .blocked_area = 0.01,
        .face_mass = 0.5,
        .velocity_before_pressure = 0.03,
        .coverage_volume_rate = 1e-5,
    });
  }
  std::ranges::sort(solids->faces, [](const BlockingMaterialFace& left, const BlockingMaterialFace& right) {
    return left.face_piece_index.value < right.face_piece_index.value;
  });
  for (std::size_t entry = 0; entry < 12; ++entry) {
    solids->motion_before_pressure.push_back(0.004 * std::sin(static_cast<double>(entry) + 2.0));
  }
  solids->inputs = box.inputs();
  solids->inputs.blocking_material_faces = std::span<const BlockingMaterialFace>(solids->faces);
  solids->inputs.free_solid_motion_before_pressure = std::span<const double>(solids->motion_before_pressure);
  solids->buffers = box.held.buffers.get();
  solids->staggered_grid = &box.test_grid.grid;
  if (BuildEquationsOfCase(*solids)) {
    cases.push_back(std::move(solids));
  }
  return cases;
}

// A CPU buffer holding `values`; at least one entry, so its data is not null.
Buffer<double> BuildCpuBuffer(const std::vector<double>& values) {
  std::expected<Buffer<double>, BufferError> built =
      BuildBuffer<double>(RunOn::kCpu, std::max<std::size_t>(values.size(), 1));
  EXPECT_TRUE(built.has_value());
  if (!built.has_value()) {
    return Buffer<double>{};
  }
  for (std::size_t entry = 0; entry < values.size(); ++entry) {
    built->data()[entry] = values[entry];
  }
  return std::move(*built);
}

std::optional<HeldCellValues<double>> BuildCellPattern(const PieceCase& built, const std::vector<double>& values) {
  auto held = BuildHeldCellValues<double>(*built.staggered_grid, 0.0);
  EXPECT_TRUE(held.has_value());
  if (held.has_value()) {
    for (std::size_t place = 0; place < values.size(); ++place) {
      held->values.data()[place] = values[place];
    }
  }
  return held;
}

std::optional<HeldFaceValues<double>> BuildFacePattern(const PieceCase& built, const std::vector<double>& values) {
  auto held = BuildHeldFaceValues<double>(*built.staggered_grid, 0.0);
  EXPECT_TRUE(held.has_value());
  if (held.has_value()) {
    for (std::size_t place = 0; place < values.size(); ++place) {
      held->values.data()[place] = values[place];
    }
  }
  return held;
}

std::vector<std::uint32_t> ToAllFacePlaces(const PieceCase& built) {
  std::vector<std::uint32_t> places(built.face_place_count);
  for (std::uint32_t place = 0; place < built.face_place_count; ++place) {
    places[place] = place;
  }
  return places;
}

// The push of every connection with a blob buffer: replayed against ComputePressurePush with the blob buffer.
TEST(ComputePressurePush, WithABlobBufferReplayedInEveryThreadOrder_GivesTheCpuBits) {
  const std::vector<std::unique_ptr<PieceCase>> cases = BuildCases();
  ASSERT_GE(cases.size(), 7U);
  for (const std::unique_ptr<PieceCase>& built : cases) {
    auto pressure = BuildCellPattern(*built, built->pressure);
    ASSERT_TRUE(pressure.has_value());
    const Buffer<double> gas_pressure = BuildCpuBuffer(built->gas_pressure);
    for (const GivenTerms given_terms : {GivenTerms::kIncluded, GivenTerms::kLeftOut}) {
      auto expected = BuildHeldFaceValues<double>(*built->staggered_grid, kSentinel);
      ASSERT_TRUE(expected.has_value());
      ASSERT_TRUE(
          ComputePressurePush(*built->equations, pressure->values, gas_pressure, given_terms, expected->values)
              .has_value()
      ) << built->name;
      ApplyEveryLaunch([&](grid::ReplayLaunch launch) {
        std::vector<double> replayed(built->face_place_count, 0.0);
        const LaunchFailure failure =
            ComputeFailureOfLaunch(built->record.connection_count, launch, [&](std::uint32_t item) {
              return ApplyPushOfConnectionAt(
                  built->record,
                  built->pressure.data(),
                  built->gas_pressure.data(),
                  given_terms,
                  built->equations->step_duration,
                  item,
                  replayed.data()
              );
            });
        EXPECT_FALSE(failure.has_value()) << BuildLaunchName(built->name, launch);
        CheckSameValues(
            BuildLaunchName(built->name, launch),
            replayed.data(),
            expected->values.data(),
            ToAllFacePlaces(*built)
        );
      });
    }
  }
}

// The volume error of the cells and of the blobs' equations, with nothing given and with the material velocities and
// free-solid motions of the joint solve given.
TEST(ComputeVolumeError, WithGivenVelocitiesReplayedInEveryThreadOrder_GivesTheCpuBits) {
  const std::vector<std::unique_ptr<PieceCase>> cases = BuildCases();
  ASSERT_GE(cases.size(), 7U);
  for (const std::unique_ptr<PieceCase>& built : cases) {
    auto pressure = BuildCellPattern(*built, built->pressure);
    auto velocity = BuildFacePattern(*built, built->velocity);
    ASSERT_TRUE(pressure.has_value() && velocity.has_value());
    const Buffer<double> gas_pressure = BuildCpuBuffer(built->gas_pressure);
    Buffer<double> material_velocity = BuildCpuBuffer(built->material_velocity);
    const Buffer<double> motion = BuildCpuBuffer(built->motion);
    for (const bool is_given : {false, true}) {
      for (const GivenTerms given_terms : {GivenTerms::kIncluded, GivenTerms::kLeftOut}) {
        auto expected = BuildHeldCellValues<double>(*built->staggered_grid, kSentinel);
        ASSERT_TRUE(expected.has_value());
        const std::vector<double> expected_blob(built->gas_pressure.size() + 1, kSentinel);
        Buffer<double> blob_output = BuildCpuBuffer(expected_blob);
        std::expected<void, PressureFailure> computed;
        if (is_given) {
          const CoupledVelocities coupled = {
              .blocking_material_velocity = built->record.material_face_count > 0 ? &material_velocity : nullptr,
              .free_solid_motion = built->record.free_solid_count > 0 ? &motion : nullptr,
          };
          // The motion before pressure is the equations' own, so it is the one the scene gave.
          computed = ComputeVolumeError(
              *built->equations,
              pressure->values,
              gas_pressure,
              velocity->values,
              coupled,
              given_terms,
              expected->values,
              blob_output
          );
        } else {
          computed = ComputeVolumeError(
              *built->equations,
              pressure->values,
              gas_pressure,
              velocity->values,
              given_terms,
              expected->values,
              blob_output
          );
        }
        ASSERT_TRUE(computed.has_value()) << built->name;
        GivenMotion given;
        if (is_given) {
          given.material_velocity = built->record.material_face_count > 0 ? built->material_velocity.data() : nullptr;
          given.free_solid_motion = built->record.free_solid_count > 0 ? built->motion.data() : nullptr;
          given.free_solid_motion_before_pressure = built->equations->free_solid_motion_before_pressure.empty()
              ? nullptr
              : built->equations->free_solid_motion_before_pressure.data();
        }
        ApplyEveryLaunch([&](grid::ReplayLaunch launch) {
          const std::string description = BuildLaunchName(built->name, launch);
          std::vector<double> replayed(built->cell_place_count, 0.0);
          const LaunchFailure cell_failure =
              ComputeFailureOfLaunch(built->record.equation_count, launch, [&](std::uint32_t item) {
                return ApplyVolumeErrorAt(
                    built->record,
                    built->pressure.data(),
                    built->velocity.data(),
                    given,
                    given_terms,
                    item,
                    replayed.data()
                );
              });
          EXPECT_FALSE(cell_failure.has_value()) << description;
          CheckSameValues(description, replayed.data(), expected->values.data(), built->cell_places);
          std::vector<double> replayed_blob(built->gas_pressure.size() + 1, kSentinel);
          const LaunchFailure blob_failure =
              ComputeFailureOfLaunch(built->record.sealed_gas_blob_count, launch, [&](std::uint32_t item) {
                return ApplySealedGasVolumeErrorAt(
                    built->record,
                    built->equations->step_duration,
                    given_terms,
                    built->gas_pressure.data(),
                    built->velocity.data(),
                    item,
                    replayed_blob.data()
                );
              });
          EXPECT_FALSE(blob_failure.has_value()) << description;
          for (std::size_t blob = 0; blob < built->gas_pressure.size(); ++blob) {
            EXPECT_TRUE(ComputeIsSameWord(replayed_blob[blob], blob_output.data()[blob]))
                << description << " blob " << blob;
          }
        });
      }
    }
  }
}

// The own weight of the cells and the blobs, with and without the scale of the faces and of the connections.
TEST(ComputeOwnWeight, WithTheScaleOfTheFacesReplayedInEveryThreadOrder_GivesTheCpuBits) {
  const std::vector<std::unique_ptr<PieceCase>> cases = BuildCases();
  ASSERT_GE(cases.size(), 7U);
  for (const std::unique_ptr<PieceCase>& built : cases) {
    auto connection_scale = BuildFacePattern(*built, built->connection_scale);
    ASSERT_TRUE(connection_scale.has_value());
    Buffer<double> face_scale = BuildCpuBuffer(built->material_face_scale);
    for (const bool is_connection_scaled : {false, true}) {
      for (const bool is_face_scaled : {false, true}) {
        auto expected = BuildHeldCellValues<double>(*built->staggered_grid, kSentinel);
        ASSERT_TRUE(expected.has_value());
        Buffer<double> blob_output = BuildCpuBuffer(std::vector<double>(built->gas_pressure.size() + 1, kSentinel));
        const std::expected<void, PressureFailure> computed = ComputeOwnWeight(
            *built->equations,
            is_connection_scaled ? &connection_scale->values : nullptr,
            is_face_scaled ? &face_scale : nullptr,
            expected->values,
            blob_output
        );
        ASSERT_TRUE(computed.has_value()) << built->name;
        ApplyEveryLaunch([&](grid::ReplayLaunch launch) {
          const std::string description = BuildLaunchName(built->name, launch);
          std::vector<double> replayed(built->cell_place_count, 0.0);
          const LaunchFailure cell_failure =
              ComputeFailureOfLaunch(built->record.equation_count, launch, [&](std::uint32_t item) {
                return ApplyOwnWeightAt(
                    built->record,
                    is_connection_scaled ? built->connection_scale.data() : nullptr,
                    is_face_scaled ? built->material_face_scale.data() : nullptr,
                    item,
                    replayed.data()
                );
              });
          EXPECT_FALSE(cell_failure.has_value()) << description;
          CheckSameValues(description, replayed.data(), expected->values.data(), built->cell_places);
          std::vector<double> replayed_blob(built->gas_pressure.size() + 1, kSentinel);
          const LaunchFailure blob_failure =
              ComputeFailureOfLaunch(built->record.sealed_gas_blob_count, launch, [&](std::uint32_t item) {
                return ApplySealedGasOwnWeightAt(
                    built->record,
                    built->equations->step_duration,
                    is_connection_scaled ? built->connection_scale.data() : nullptr,
                    item,
                    replayed_blob.data()
                );
              });
          EXPECT_FALSE(blob_failure.has_value()) << description;
          for (std::size_t blob = 0; blob < built->gas_pressure.size(); ++blob) {
            EXPECT_TRUE(ComputeIsSameWord(replayed_blob[blob], blob_output.data()[blob]))
                << description << " blob " << blob;
          }
        });
      }
    }
  }
}

TEST(ComputeStartPressure, WithABlobBufferReplayedInEveryThreadOrder_GivesTheCpuBits) {
  const std::vector<std::unique_ptr<PieceCase>> cases = BuildCases();
  ASSERT_GE(cases.size(), 7U);
  for (const std::unique_ptr<PieceCase>& built : cases) {
    auto expected = BuildHeldCellValues<double>(*built->staggered_grid, kSentinel);
    ASSERT_TRUE(expected.has_value());
    Buffer<double> blob_output = BuildCpuBuffer(std::vector<double>(built->gas_pressure.size() + 1, kSentinel));
    ASSERT_TRUE(ComputeStartPressure(*built->equations, expected->values, blob_output).has_value()) << built->name;
    ApplyEveryLaunch([&](grid::ReplayLaunch launch) {
      const std::string description = BuildLaunchName(built->name, launch);
      std::vector<double> replayed(built->cell_place_count, 0.0);
      grid::ApplyEveryThreadOfLaunch(built->record.equation_count, launch, [&](std::size_t item) {
        ApplyStartPressureAt(built->record, static_cast<std::uint32_t>(item), replayed.data());
        return true;
      });
      CheckSameValues(description, replayed.data(), expected->values.data(), built->cell_places);
      std::vector<double> replayed_blob(built->gas_pressure.size() + 1, kSentinel);
      grid::ApplyEveryThreadOfLaunch(built->record.sealed_gas_blob_count, launch, [&](std::size_t item) {
        ApplyStartPressureOfBlobAt(built->record, static_cast<std::uint32_t>(item), replayed_blob.data());
        return true;
      });
      for (std::size_t blob = 0; blob < built->gas_pressure.size(); ++blob) {
        EXPECT_TRUE(ComputeIsSameWord(replayed_blob[blob], blob_output.data()[blob]))
            << description << " blob " << blob;
      }
    });
  }
}

TEST(ComputeBlockingMaterialVelocities, ReplayedInEveryThreadOrder_GivesTheCpuBits) {
  const std::vector<std::unique_ptr<PieceCase>> cases = BuildCases();
  ASSERT_GE(cases.size(), 7U);
  for (const std::unique_ptr<PieceCase>& built : cases) {
    auto pressure = BuildCellPattern(*built, built->pressure);
    ASSERT_TRUE(pressure.has_value());
    std::vector<double> expected(built->record.material_face_count, kSentinel);
    ASSERT_TRUE(
        ComputeBlockingMaterialVelocities(*built->equations, pressure->values, std::span<double>(expected)).has_value()
    ) << built->name;
    ApplyEveryLaunch([&](grid::ReplayLaunch launch) {
      std::vector<double> replayed(built->record.material_face_count, kSentinel);
      const LaunchFailure failure =
          ComputeFailureOfLaunch(built->record.material_face_count, launch, [&](std::uint32_t item) {
            return ApplyMaterialVelocityOfFaceAt(built->record, built->pressure.data(), item, replayed.data());
          });
      EXPECT_FALSE(failure.has_value()) << BuildLaunchName(built->name, launch);
      for (std::size_t face = 0; face < expected.size(); ++face) {
        EXPECT_TRUE(ComputeIsSameWord(replayed[face], expected[face]))
            << BuildLaunchName(built->name, launch) << " " << face;
      }
    });
  }
}

// The push of the pressure on each face and on each free solid. The solids' pushes are the three launches of the GPU
// half: one thread for each group writes its six partials, one thread for each solid trees them, one thread for each
// solid takes dt times each entry.
TEST(ComputeCoupledPush, ReplayedInEveryThreadOrder_GivesTheCpuBits) {
  const std::vector<std::unique_ptr<PieceCase>> cases = BuildCases();
  ASSERT_GE(cases.size(), 7U);
  std::size_t solid_count = 0;
  for (const std::unique_ptr<PieceCase>& built : cases) {
    auto pressure = BuildCellPattern(*built, built->pressure);
    ASSERT_TRUE(pressure.has_value());
    Buffer<double> face_push = BuildCpuBuffer(std::vector<double>(built->record.material_face_count, kSentinel));
    Buffer<double> solid_push =
        BuildCpuBuffer(std::vector<double>(6 * std::size_t{built->record.free_solid_count}, kSentinel));
    ASSERT_TRUE(ComputeCoupledPush(*built->equations, pressure->values, face_push, solid_push).has_value())
        << built->name;
    solid_count += built->record.free_solid_count;
    ApplyEveryLaunch([&](grid::ReplayLaunch launch) {
      const std::string description = BuildLaunchName(built->name, launch);
      std::vector<double> replayed_faces(built->record.material_face_count, kSentinel);
      const LaunchFailure face_failure =
          ComputeFailureOfLaunch(built->record.material_face_count, launch, [&](std::uint32_t item) {
            return ApplyMaterialPushAt(
                built->record,
                built->pressure.data(),
                built->equations->step_duration,
                item,
                replayed_faces.data()
            );
          });
      EXPECT_FALSE(face_failure.has_value()) << description;
      for (std::size_t face = 0; face < replayed_faces.size(); ++face) {
        EXPECT_TRUE(ComputeIsSameWord(replayed_faces[face], face_push.data()[face])) << description << " face " << face;
      }
      grid::ApplyEveryThreadOfLaunch(built->record.free_solids.group_count, launch, [&](std::size_t item) {
        ApplyPushGroupPartialAt(
            built->record,
            built->record.free_solids,
            built->pressure.data(),
            static_cast<std::uint32_t>(item)
        );
        return true;
      });
      grid::ApplyEveryThreadOfLaunch(built->record.free_solid_count, launch, [&](std::size_t item) {
        ApplyPushSumOfSolidAt(built->record, built->record.free_solids, static_cast<std::uint32_t>(item));
        return true;
      });
      std::vector<double> replayed_solids(6 * std::size_t{built->record.free_solid_count}, kSentinel);
      const LaunchFailure solid_failure =
          ComputeFailureOfLaunch(built->record.free_solid_count, launch, [&](std::uint32_t item) {
            return ApplySolidPushAt(built->record, built->equations->step_duration, item, replayed_solids.data());
          });
      EXPECT_FALSE(solid_failure.has_value()) << description;
      for (std::size_t entry = 0; entry < replayed_solids.size(); ++entry) {
        EXPECT_TRUE(ComputeIsSameWord(replayed_solids[entry], solid_push.data()[entry]))
            << description << " entry " << entry;
      }
    });
  }
  EXPECT_GE(solid_count, 2U);
}

// ---- The failures: the lowest failing item of a launch is the CPU's first failure, whatever the thread order ----

// Two bad values of one kind, the later one first in memory order of the threads of the reverse launch: the lowest face
// or entry fails, with the CPU's failure.
TEST(ComputeVolumeError, GivenValuesNotFinite_FailAsTheCpuDoesInEveryThreadOrder) {
  const std::vector<std::unique_ptr<PieceCase>> cases = BuildCases();
  ASSERT_GE(cases.size(), 7U);
  std::size_t checked_material_count = 0;
  std::size_t checked_motion_count = 0;
  for (const std::unique_ptr<PieceCase>& built : cases) {
    auto pressure = BuildCellPattern(*built, built->pressure);
    auto velocity = BuildFacePattern(*built, built->velocity);
    auto volume_error = BuildHeldCellValues<double>(*built->staggered_grid, kSentinel);
    ASSERT_TRUE(pressure.has_value() && velocity.has_value() && volume_error.has_value());
    const Buffer<double> gas_pressure = BuildCpuBuffer(built->gas_pressure);
    Buffer<double> gas_output = BuildCpuBuffer(std::vector<double>(built->gas_pressure.size() + 1, kSentinel));
    const double not_a_number = std::numeric_limits<double>::quiet_NaN();
    const double infinity = std::numeric_limits<double>::infinity();
    const std::uint32_t face_count = built->record.material_face_count;
    if (face_count >= 2) {
      std::vector<double> bad_velocity = built->material_velocity;
      bad_velocity[face_count - 1] = not_a_number;
      bad_velocity[1] = infinity;
      const Buffer<double> material = BuildCpuBuffer(bad_velocity);
      const Buffer<double> motion = BuildCpuBuffer(built->motion);
      const CoupledVelocities coupled = {
          .blocking_material_velocity = &material,
          .free_solid_motion = built->record.free_solid_count > 0 ? &motion : nullptr,
      };
      const std::expected<void, PressureFailure> failed = ComputeVolumeError(
          *built->equations,
          pressure->values,
          gas_pressure,
          velocity->values,
          coupled,
          GivenTerms::kIncluded,
          volume_error->values,
          gas_output
      );
      ASSERT_FALSE(failed.has_value()) << built->name;
      EXPECT_EQ(failed.error().error, PressureError::kBadInput) << built->name;
      ApplyEveryLaunch([&](grid::ReplayLaunch launch) {
        const LaunchFailure replayed = ComputeFailureOfLaunch(face_count, launch, [&](std::uint32_t item) {
          return CheckGivenMaterialVelocityAt(built->record, bad_velocity.data(), item);
        });
        CheckSameFailure(BuildLaunchName(built->name, launch), failed.error(), replayed);
      });
      ++checked_material_count;
    }
    if (built->record.free_solid_count >= 2) {
      std::vector<double> bad_motion = built->motion;
      bad_motion[9] = not_a_number;
      bad_motion[3] = infinity;
      const Buffer<double> material = BuildCpuBuffer(built->material_velocity);
      const Buffer<double> motion = BuildCpuBuffer(bad_motion);
      const CoupledVelocities coupled = {
          .blocking_material_velocity = face_count > 0 ? &material : nullptr,
          .free_solid_motion = &motion,
      };
      const std::expected<void, PressureFailure> failed = ComputeVolumeError(
          *built->equations,
          pressure->values,
          gas_pressure,
          velocity->values,
          coupled,
          GivenTerms::kIncluded,
          volume_error->values,
          gas_output
      );
      ASSERT_FALSE(failed.has_value()) << built->name;
      ApplyEveryLaunch([&](grid::ReplayLaunch launch) {
        const LaunchFailure replayed =
            ComputeFailureOfLaunch(6 * std::size_t{built->record.free_solid_count}, launch, [&](std::uint32_t item) {
              return CheckGivenMotionAt(bad_motion.data(), item);
            });
        CheckSameFailure(BuildLaunchName(built->name, launch), failed.error(), replayed);
      });
      ++checked_motion_count;
    }
  }
  EXPECT_GE(checked_material_count, 2U);
  EXPECT_GE(checked_motion_count, 1U);
}

TEST(ComputeOwnWeight, ScaleOfTheFacesNotValid_FailsAsTheCpuDoesInEveryThreadOrder) {
  const std::vector<std::unique_ptr<PieceCase>> cases = BuildCases();
  ASSERT_GE(cases.size(), 7U);
  std::size_t checked_count = 0;
  for (const std::unique_ptr<PieceCase>& built : cases) {
    const std::uint32_t face_count = built->record.material_face_count;
    if (face_count < 2) {
      continue;
    }
    auto own_weight = BuildHeldCellValues<double>(*built->staggered_grid, kSentinel);
    ASSERT_TRUE(own_weight.has_value());
    Buffer<double> gas_output = BuildCpuBuffer(std::vector<double>(built->gas_pressure.size() + 1, kSentinel));
    std::vector<double> bad_scale = built->material_face_scale;
    bad_scale[face_count - 1] = std::numeric_limits<double>::quiet_NaN();
    bad_scale[1] = -0.5;
    const Buffer<double> scale = BuildCpuBuffer(bad_scale);
    const std::expected<void, PressureFailure> failed =
        ComputeOwnWeight(*built->equations, nullptr, &scale, own_weight->values, gas_output);
    ASSERT_FALSE(failed.has_value()) << built->name;
    EXPECT_EQ(failed.error().error, PressureError::kBadInput) << built->name;
    ApplyEveryLaunch([&](grid::ReplayLaunch launch) {
      const LaunchFailure replayed = ComputeFailureOfLaunch(face_count, launch, [&](std::uint32_t item) {
        return CheckMaterialFaceScaleAt(built->record, bad_scale.data(), item);
      });
      CheckSameFailure(BuildLaunchName(built->name, launch), failed.error(), replayed);
    });
    ++checked_count;
  }
  EXPECT_GE(checked_count, 2U);
}

// A pressure that is not finite in the cell of a face end or of a push: the push of the lowest face fails, then, when
// no face fails, that of the lowest solid and entry.
TEST(ComputeCoupledPush, PressureNotFinite_FailsAsTheCpuDoesInEveryThreadOrder) {
  const std::vector<std::unique_ptr<PieceCase>> cases = BuildCases();
  ASSERT_GE(cases.size(), 7U);
  std::size_t face_failure_count = 0;
  std::size_t solid_failure_count = 0;
  for (const std::unique_ptr<PieceCase>& built : cases) {
    const double not_a_number = std::numeric_limits<double>::quiet_NaN();
    // The cells of the faces' solved ends fail the faces' pushes (a scene with one face has no face but its first).
    if (built->record.material_face_count > 1) {
      std::vector<double> bad_pressure = built->pressure;
      for (std::uint32_t face = 0; face < built->record.material_face_count; ++face) {
        for (const std::uint32_t end :
             {built->record.material_face_end_low[face], built->record.material_face_end_high[face]}) {
          if (end != kNoEquation && face != 0) {
            bad_pressure[built->record.cell_equations[end].cell_index.value] = not_a_number;
          }
        }
      }
      auto pressure = BuildCellPattern(*built, bad_pressure);
      ASSERT_TRUE(pressure.has_value());
      Buffer<double> face_push = BuildCpuBuffer(std::vector<double>(built->record.material_face_count, kSentinel));
      Buffer<double> solid_push =
          BuildCpuBuffer(std::vector<double>(6 * std::size_t{built->record.free_solid_count}, kSentinel));
      const std::expected<void, PressureFailure> failed =
          ComputeCoupledPush(*built->equations, pressure->values, face_push, solid_push);
      ASSERT_FALSE(failed.has_value()) << built->name;
      EXPECT_EQ(failed.error().error, PressureError::kNotFinite) << built->name;
      ApplyEveryLaunch([&](grid::ReplayLaunch launch) {
        std::vector<double> replayed(built->record.material_face_count, kSentinel);
        const LaunchFailure replayed_failure =
            ComputeFailureOfLaunch(built->record.material_face_count, launch, [&](std::uint32_t item) {
              return ApplyMaterialPushAt(
                  built->record,
                  bad_pressure.data(),
                  built->equations->step_duration,
                  item,
                  replayed.data()
              );
            });
        CheckSameFailure(BuildLaunchName(built->name, launch), failed.error(), replayed_failure);
      });
      ++face_failure_count;
    }
    // The cells of the pushes of the solids: an infinite pressure at the cell of the last push that no face ends at, so
    // that no face fails first.
    if (built->record.free_solid_count >= 2) {
      const auto is_face_end = [&](std::uint32_t equation) {
        for (std::uint32_t face = 0; face < built->record.material_face_count; ++face) {
          if (built->record.material_face_end_low[face] == equation
              || built->record.material_face_end_high[face] == equation) {
            return true;
          }
        }
        return false;
      };
      std::vector<double> bad_pressure = built->pressure;
      bool is_cell_found = false;
      for (const FreeSolidPush& push : built->equations->free_solid_pushes) {
        if (!is_face_end(push.equation_index)) {
          bad_pressure[built->record.cell_equations[push.equation_index].cell_index.value] =
              std::numeric_limits<double>::infinity();
          is_cell_found = true;
        }
      }
      ASSERT_TRUE(is_cell_found) << built->name;
      auto pressure = BuildCellPattern(*built, bad_pressure);
      ASSERT_TRUE(pressure.has_value());
      Buffer<double> face_push = BuildCpuBuffer(std::vector<double>(built->record.material_face_count, kSentinel));
      Buffer<double> solid_push =
          BuildCpuBuffer(std::vector<double>(6 * std::size_t{built->record.free_solid_count}, kSentinel));
      const std::expected<void, PressureFailure> failed =
          ComputeCoupledPush(*built->equations, pressure->values, face_push, solid_push);
      ASSERT_FALSE(failed.has_value()) << built->name;
      EXPECT_EQ(failed.error().error, PressureError::kNotFinite) << built->name;
      ApplyEveryLaunch([&](grid::ReplayLaunch launch) {
        const std::string description = BuildLaunchName(built->name, launch);
        grid::ApplyEveryThreadOfLaunch(built->record.free_solids.group_count, launch, [&](std::size_t item) {
          ApplyPushGroupPartialAt(
              built->record,
              built->record.free_solids,
              bad_pressure.data(),
              static_cast<std::uint32_t>(item)
          );
          return true;
        });
        grid::ApplyEveryThreadOfLaunch(built->record.free_solid_count, launch, [&](std::size_t item) {
          ApplyPushSumOfSolidAt(built->record, built->record.free_solids, static_cast<std::uint32_t>(item));
          return true;
        });
        std::vector<double> replayed(6 * std::size_t{built->record.free_solid_count}, kSentinel);
        const LaunchFailure replayed_failure =
            ComputeFailureOfLaunch(built->record.free_solid_count, launch, [&](std::uint32_t item) {
              return ApplySolidPushAt(built->record, built->equations->step_duration, item, replayed.data());
            });
        CheckSameFailure(description, failed.error(), replayed_failure);
      });
      ++solid_failure_count;
    }
  }
  EXPECT_GE(face_failure_count, 1U);
  EXPECT_GE(solid_failure_count, 1U);
}

// A blob pressure that is not finite fails the lowest blob's equation at its first cell, as the CPU's volume error
// does.
TEST(ComputeVolumeError, BlobPressureNotFinite_FailsAsTheCpuDoesInEveryThreadOrder) {
  const std::vector<std::unique_ptr<PieceCase>> cases = BuildCases();
  ASSERT_GE(cases.size(), 7U);
  std::size_t checked_count = 0;
  for (const std::unique_ptr<PieceCase>& built : cases) {
    const std::uint32_t blob_count = built->record.sealed_gas_blob_count;
    if (blob_count < 2) {
      continue;
    }
    auto pressure = BuildCellPattern(*built, built->pressure);
    auto velocity = BuildFacePattern(*built, built->velocity);
    auto volume_error = BuildHeldCellValues<double>(*built->staggered_grid, kSentinel);
    ASSERT_TRUE(pressure.has_value() && velocity.has_value() && volume_error.has_value());
    std::vector<double> bad_gas = built->gas_pressure;
    bad_gas[blob_count - 1] = std::numeric_limits<double>::quiet_NaN();
    bad_gas[1] = std::numeric_limits<double>::infinity();
    const Buffer<double> gas_pressure = BuildCpuBuffer(bad_gas);
    Buffer<double> gas_output = BuildCpuBuffer(std::vector<double>(bad_gas.size(), kSentinel));
    const std::expected<void, PressureFailure> failed = ComputeVolumeError(
        *built->equations,
        pressure->values,
        gas_pressure,
        velocity->values,
        GivenTerms::kIncluded,
        volume_error->values,
        gas_output
    );
    ASSERT_FALSE(failed.has_value()) << built->name;
    EXPECT_EQ(failed.error().error, PressureError::kBadInput) << built->name;
    ApplyEveryLaunch([&](grid::ReplayLaunch launch) {
      std::vector<double> replayed(bad_gas.size(), kSentinel);
      const LaunchFailure replayed_failure = ComputeFailureOfLaunch(blob_count, launch, [&](std::uint32_t item) {
        return ApplySealedGasVolumeErrorAt(
            built->record,
            built->equations->step_duration,
            GivenTerms::kIncluded,
            bad_gas.data(),
            built->velocity.data(),
            item,
            replayed.data()
        );
      });
      CheckSameFailure(BuildLaunchName(built->name, launch), failed.error(), replayed_failure);
    });
    ++checked_count;
  }
  EXPECT_GE(checked_count, 1U);
}

// The solve of a scene on the CPU, kept for the checks that read its pressure, velocity and blob pressures.
struct AcceptedSolve {
  std::unique_ptr<HeldCellValues<double>> pressure;
  std::unique_ptr<HeldFaceValues<double>> velocity;
  std::vector<double> gas_pressure;
  std::vector<double> pressure_values;
  std::vector<double> velocity_values;
};

// Solves the scene; nothing when the solve is not accepted.
std::optional<AcceptedSolve> ApplyAcceptedSolve(const PieceCase& built) {
  AcceptedSolve solved;
  solved.pressure = BuildHeldCellValuesOnHeap<double>(*built.staggered_grid, 0.0);
  solved.velocity = BuildHeldFaceValuesOnHeap<double>(*built.staggered_grid, 0.0);
  EXPECT_TRUE(solved.pressure != nullptr && solved.velocity != nullptr);
  if (solved.pressure == nullptr || solved.velocity == nullptr) {
    return std::nullopt;
  }
  std::vector<double> material_velocity(built.record.material_face_count, 0.0);
  solved.gas_pressure.assign(built.record.sealed_gas_blob_count, 0.0);
  SolvedArrays outputs = {
      .pressure = &solved.pressure->values,
      .velocity_after_pressure = &solved.velocity->values,
      .blocking_material_velocity_after_pressure = std::span<double>(material_velocity),
      .sealed_gas_pressure = std::span<double>(solved.gas_pressure),
  };
  const SolveSettings settings;
  if (!SolvePressure(*built.equations, settings, nullptr, outputs, *built.buffers).has_value()) {
    return std::nullopt;
  }
  for (std::uint32_t place = 0; place < built.cell_place_count; ++place) {
    solved.pressure_values.push_back(solved.pressure->values.data()[place]);
  }
  for (std::uint32_t place = 0; place < built.face_place_count; ++place) {
    solved.velocity_values.push_back(solved.velocity->values.data()[place]);
  }
  return solved;
}

// The check of a solve with the pressures of the sealed gas blobs given: each blob's equation from the given pressure
// (ApplySealedGasEquationAt with the given array) gives the rate that the CPU's report holds.
TEST(CheckFlowImbalance, GivenBlobPressuresReplayedInEveryThreadOrder_GiveTheCpuRates) {
  const std::vector<std::unique_ptr<PieceCase>> cases = BuildCases();
  ASSERT_GE(cases.size(), 7U);
  std::size_t accepted_count = 0;
  for (const std::unique_ptr<PieceCase>& built : cases) {
    const std::uint32_t blob_count = built->record.sealed_gas_blob_count;
    if (blob_count == 0) {
      continue;
    }
    std::optional<AcceptedSolve> solved = ApplyAcceptedSolve(*built);
    if (!solved.has_value()) {
      continue;
    }
    const Buffer<double> gas_pressure = BuildCpuBuffer(solved->gas_pressure);
    const SolveSettings settings;
    const std::expected<FlowImbalanceReport, PressureFailure> report = CheckFlowImbalance(
        *built->equations,
        solved->pressure->values,
        gas_pressure,
        solved->velocity->values,
        settings,
        *built->buffers
    );
    if (!report.has_value()) {
      continue;
    }
    ++accepted_count;
    ApplyEveryLaunch([&](grid::ReplayLaunch launch) {
      std::vector<double> volume_errors(blob_count, 0.0);
      std::vector<double> rates(blob_count, 0.0);
      const LaunchFailure failure = ComputeFailureOfLaunch(blob_count, launch, [&](std::uint32_t item) {
        return ApplySealedGasEquationAt(
            built->record,
            built->equations->step_duration,
            solved->pressure_values.data(),
            solved->gas_pressure.data(),
            solved->velocity_values.data(),
            item,
            volume_errors.data(),
            rates.data()
        );
      });
      EXPECT_FALSE(failure.has_value()) << BuildLaunchName(built->name, launch);
      double worst_rate = 0.0;
      for (const double rate : rates) {
        worst_rate = std::max(worst_rate, rate);
      }
      EXPECT_TRUE(ComputeIsSameWord(worst_rate, report->max_sealed_gas_volume_error_rate))
          << BuildLaunchName(built->name, launch);
    });
  }
  EXPECT_GE(accepted_count, 1U);
}

// A blob pressure that is not finite fails the lowest blob's equation at its first cell, as the CPU's check does.
TEST(CheckFlowImbalance, GivenBlobPressureNotFinite_FailsAsTheCpuDoesInEveryThreadOrder) {
  const std::vector<std::unique_ptr<PieceCase>> cases = BuildCases();
  ASSERT_GE(cases.size(), 7U);
  std::size_t failed_count = 0;
  for (const std::unique_ptr<PieceCase>& built : cases) {
    const std::uint32_t blob_count = built->record.sealed_gas_blob_count;
    if (blob_count < 2) {
      continue;
    }
    std::optional<AcceptedSolve> solved = ApplyAcceptedSolve(*built);
    if (!solved.has_value()) {
      continue;
    }
    std::vector<double> bad_gas = solved->gas_pressure;
    bad_gas[blob_count - 1] = std::numeric_limits<double>::quiet_NaN();
    bad_gas[1] = std::numeric_limits<double>::infinity();
    const Buffer<double> bad_buffer = BuildCpuBuffer(bad_gas);
    const SolveSettings settings;
    const std::expected<FlowImbalanceReport, PressureFailure> failed = CheckFlowImbalance(
        *built->equations,
        solved->pressure->values,
        bad_buffer,
        solved->velocity->values,
        settings,
        *built->buffers
    );
    ASSERT_FALSE(failed.has_value()) << built->name;
    ASSERT_EQ(failed.error().error, PressureError::kBadInput) << built->name;
    ApplyEveryLaunch([&](grid::ReplayLaunch launch) {
      std::vector<double> volume_errors(blob_count, 0.0);
      std::vector<double> rates(blob_count, 0.0);
      const LaunchFailure replayed = ComputeFailureOfLaunch(blob_count, launch, [&](std::uint32_t item) {
        return ApplySealedGasEquationAt(
            built->record,
            built->equations->step_duration,
            solved->pressure_values.data(),
            bad_gas.data(),
            solved->velocity_values.data(),
            item,
            volume_errors.data(),
            rates.data()
        );
      });
      CheckSameFailure(BuildLaunchName(built->name, launch), failed.error(), replayed);
    });
    ++failed_count;
  }
  EXPECT_GE(failed_count, 1U);
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::pressure
