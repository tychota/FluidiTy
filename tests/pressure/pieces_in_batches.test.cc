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
#include <set>
#include <span>
#include <utility>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/pressure/coupled_solve_pieces.h"
#include "fluidity/pressure/flow_imbalance.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_solve.h"
#include "fluidity/pressure/pressure_solve_internal.h"
#include "fluidity/pressure/solve_batches.h"
#include "fluidity/pressure/testing/held_values.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

// The pressure pieces on equations built in the batched layout, against the same calls on equations built in one piece.
//
// The scenes are columns of 8 cell blocks in a line, 1 block in each layer of blocks (BuildTallBoxGrid of 4 x 4 x 32
// cells of 1 m), so CountBlocksInLargestLayer is 1 and the loaded pieces of 3 and 5 times it hold 3 and 5 blocks. A
// loaded piece keeps room for the border blocks of its range, and the cut gives ranges of 1 and 4 blocks: the range of
// 1 block puts every block of the column in a batch of its own (8 batches, so every neighbouring pair of blocks meets
// at a batch border), and the ranges of 4 blocks cut the column in 2 batches (blocks 0-3 and 4-7), so a blob or a pair
// of cells can lie in one batch or in two. A test asserts the batch counts (kBatchCounts) from the cut. Every piece but
// the check takes no sweep (it computes on the whole CPU arrays and gives the bytes of the same call in one piece); the
// check is one sweep, each batch loaded once.

namespace fluidity::pressure {
namespace {

// clang-tidy: a test expands one branch for each EXPECT_ macro, so a loop of checks counts as complex; the builders
// hold optional pieces that each check guards with an ASSERT_ and a return.
// NOLINTBEGIN(readability-function-cognitive-complexity, bugprone-unchecked-optional-access,
// bugprone-easily-swappable-parameters)

constexpr std::array<std::uint32_t, 2> kLoadedBlockCounts = {3, 5};  // Times CountBlocksInLargestLayer, which is 1.
constexpr std::uint32_t kColumnBlocks = 8;
constexpr std::array<std::uint32_t, 2> kBatchCounts = {8, 2};  // Batches of the cuts of kLoadedBlockCounts.
constexpr std::uint32_t kBatchedRoom = 4 * kColumnBlocks * 64;
constexpr double kGravity = kEquationGravity;
constexpr SolveSettings kLooseSettings = {
    .max_iterations = 256,
    .max_volume_error_rate = 1e30,
    .jump_error_fraction = 1e30,
    .iterations_per_progress_read = 8,
};
constexpr SolveSettings kTightSettings = {.max_volume_error_rate = 1e-12};

// `count` numbers in [low, low + width) that only `seed` decides.
std::vector<double> BuildSeededValues(std::uint32_t seed, std::size_t count, double low, double width) {
  std::vector<double> values;
  values.reserve(count);
  std::uint32_t state = seed;
  for (std::size_t index = 0; index < count; ++index) {
    state = (state * 1664525U) + 1013904223U;
    values.push_back(low + (width * (static_cast<double>(state) / 4294967296.0)));
  }
  return values;
}

std::optional<Buffer<double>> BuildBufferOf(std::span<const double> values) {
  std::expected<Buffer<double>, BufferError> built = BuildBuffer<double>(RunOn::kCpu, values.size());
  if (!built.has_value()) {
    return std::nullopt;
  }
  for (std::size_t index = 0; index < values.size(); ++index) {
    built->data()[index] = values[index];
  }
  return std::move(*built);
}

// The words of a run: every output of every call as bit patterns, with the statuses of the calls.
struct Words {
  std::vector<std::uint64_t> words;
  int unexpected_results = 0;  // A call that failed when it should pass, or passed when it should fail.

  void AddDoubles(const double* values, std::size_t count) {
    for (std::size_t index = 0; index < count; ++index) {
      words.push_back(std::bit_cast<std::uint64_t>(values[index]));
    }
  }
  void AddFailure(const PressureFailure& failure) {
    const std::vector<std::uint64_t> failure_words = ToFieldWords(failure);
    words.insert(words.end(), failure_words.begin(), failure_words.end());
  }
  void AddResult(const std::expected<void, PressureFailure>& result, bool is_expected_ok) {
    words.push_back(result.has_value() ? 0U : 1U);
    if (!result.has_value()) {
      AddFailure(result.error());
    }
    if (result.has_value() != is_expected_ok) {
      ++unexpected_results;
    }
  }
  void AddReport(const std::expected<FlowImbalanceReport, PressureFailure>& report, bool is_expected_ok) {
    words.push_back(report.has_value() ? 0U : 1U);
    if (report.has_value()) {
      const double fields[] = {
          report->max_volume_error_rate,
          static_cast<double>(report->worst_cell_index.value),
          report->net_volume_change,
          report->total_volume_change,
          report->equation_error_norm,
          report->max_sealed_gas_volume_error_rate,
      };
      AddDoubles(fields, std::size(fields));
    } else {
      AddFailure(report.error());
    }
    if (report.has_value() != is_expected_ok) {
      ++unexpected_results;
    }
  }
};

// A scene, its equations and what a battery of pieces needs of the call.
struct PieceScene {
  std::unique_ptr<EquationScene> scene;
  std::vector<BlockingMaterialFace> faces;
  std::vector<double> motion_before_pressure;
  // With a sealed gas blob: every air cell is the blob (input of the build only; the buffers keep their own copy).
  bool has_gas = false;
  std::optional<HeldCellValues<std::uint32_t>> gas_blob_of_cell;
  std::optional<HeldCellValues<double>> gas_pressure_above_background;
  SealedGasBlob gas_blob;
  PressureEquations equations;

  [[nodiscard]] PressureBuffers& buffers() const {
    return *scene->held.buffers;
  }
  [[nodiscard]] const grid::StaggeredGrid& grid() const {
    return scene->test_grid.grid;
  }
};

std::optional<PieceScene> BuildEquationsOf(std::unique_ptr<EquationScene> scene, PieceScene setup) {
  setup.scene = std::move(scene);
  EquationInputs inputs = setup.scene->inputs();
  inputs.blocking_material_faces = std::span<const BlockingMaterialFace>(setup.faces);
  inputs.free_solid_motion_before_pressure = std::span<const double>(setup.motion_before_pressure);
  if (setup.has_gas) {
    inputs.sealed_gas_blobs = std::span<const SealedGasBlob>(&setup.gas_blob, 1);
    inputs.sealed_gas_blob_of_cell = &setup.gas_blob_of_cell->values;
    inputs.gas_pressure_above_background = &setup.gas_pressure_above_background->values;
  }
  const std::expected<PressureEquations, PressureFailure> equations =
      BuildPressureEquations(inputs, *setup.scene->held.buffers);
  if (!equations.has_value()) {
    return std::nullopt;
  }
  setup.equations = *equations;
  return setup;
}

// The two-cell fixture of the tall grid (L at z 3, S at z 4), in one piece (0) or with a loaded piece of that many
// blocks.
std::optional<PieceScene>
BuildFixtureSetup(int fixture, std::uint32_t loaded_blocks, TwoCellFixture* places = nullptr) {
  std::expected<TwoCellFixture, PressureFailure> built = BuildTwoCellFixtureInTallGrid(
      fixture,
      {.max_loaded_blocks = loaded_blocks, .max_direct_solve_values = kBatchedRoom}
  );
  if (!built.has_value()) {
    return std::nullopt;
  }
  if (places != nullptr) {
    places->large_cell = built->large_cell;
    places->small_cell = built->small_cell;
    places->large_small_face = built->large_small_face;
    places->outlet_face = built->outlet_face;
  }
  return BuildEquationsOf(std::move(built->scene), PieceScene{});
}

// The hydrostatic column of 32 layers with its top closed: one sealed blob.
std::optional<PieceScene> BuildSealedColumnSetup(std::uint32_t loaded_blocks) {
  auto scene = BuildHydrostaticColumn(
      RunOn::kCpu,
      32,
      {.max_loaded_blocks = loaded_blocks, .max_direct_solve_values = kBatchedRoom}
  );
  if (!scene.has_value()) {
    return std::nullopt;
  }
  const grid::StaggeredGrid& staggered_grid = (*scene)->test_grid.grid;
  const grid::GridTables tables = staggered_grid.tables(RunOn::kCpu);
  PressureArrays& arrays = ToPressureArrays(*(*scene)->held.buffers);
  const std::size_t face_place_count = std::size_t{staggered_grid.counts().cell_blocks} * grid::kFacePlacesPerBlock;
  for (std::size_t place = 0; place < face_place_count; ++place) {
    if (tables.face_piece_kinds[place] == grid::FacePieceKind::kGridEdgeHigh
        && grid::ToAxis(grid::FacePlaceIndex{static_cast<std::uint32_t>(place)}) == Axis::kZ) {
      arrays.face_piece_geometry.data()[place] = FacePieceGeometry{};
    }
  }
  return BuildEquationsOf(std::move(*scene), PieceScene{});
}

// The geometry of the material scene: water from a snow layer's top at z 4 m to z 28 m in domain sides.
struct MaterialGeometry {
  contact::DomainBox box;
  double layer_top_height = 4.0;
  double water_top_height = 28.0;
};

double ComputeDistanceBelowWaterTop(Vec3 position, const void* context) {
  return position.z - static_cast<const MaterialGeometry*>(context)->water_top_height;
}

double ComputeDistanceToWallsAndLayer(Vec3 position, const void* context) {
  const auto& layout = *static_cast<const MaterialGeometry*>(context);
  return std::min(DistanceToOpenTopBox(position, &layout.box), position.z - layout.layer_top_height);
}

// The tall grid with a blocking material under the water (16 faces) and, with `has_solid`, a free solid whose 3 pushes
// lie on cells of 3 different layers (z 5, 13 and 21 m, in the blocks 1, 3 and 5). With `has_gas` the water reaches
// only z 14 m (not 28 m), the air above it (z 14 to 32 m, the blocks 3 to 7) is one sealed gas blob whose first cell
// lies in block 3, so the blob crosses a border of the batches of both cuts (between the blocks 3 and 4 for the ranges
// of 4 blocks), its first cell is not in batch 0 under the cut of 1-block ranges, and there is no free solid.
std::optional<PieceScene> BuildMaterialSetup(bool has_solid, std::uint32_t loaded_blocks, bool has_gas = false) {
  static const MaterialGeometry kFullGeometry = {
      .box = {.low_corner = {.x = 0.0, .y = 0.0, .z = 0.0}, .high_corner = {.x = 4.0, .y = 4.0, .z = 32.0}},
  };
  static const MaterialGeometry kLowWaterGeometry = {
      .box = {.low_corner = {.x = 0.0, .y = 0.0, .z = 0.0}, .high_corner = {.x = 4.0, .y = 4.0, .z = 32.0}},
      .water_top_height = 14.0,
  };
  const MaterialGeometry& kGeometry = has_gas ? kLowWaterGeometry : kFullGeometry;
  auto test_grid = BuildTallBoxGrid(RunOn::kCpu, 1.0, {.x = 4, .y = 4, .z = 32});
  if (!test_grid.has_value()) {
    return std::nullopt;
  }
  auto built = BuildEquationSceneFromFunctions(
      std::move(*test_grid),
      {
          .distance_to_surface = ComputeDistanceBelowWaterTop,
          .surface_context = &kGeometry,
          .distance_to_solid = ComputeDistanceToWallsAndLayer,
          .solid_context = &kGeometry,
      },
      {.max_blocking_material_faces = 64,
       .max_sealed_gas_blobs = has_gas ? 1U : 0U,
       .max_loaded_blocks = loaded_blocks,
       .max_direct_solve_values = kBatchedRoom}
  );
  if (!built.has_value()) {
    return std::nullopt;
  }
  EquationScene& scene = **built;
  const std::size_t face_place_count =
      std::size_t{scene.test_grid.grid.counts().cell_blocks} * static_cast<std::size_t>(grid::kFacePlacesPerBlock);
  for (std::size_t place = 0; place < face_place_count; ++place) {
    if (grid::ToAxis(grid::FacePlaceIndex{static_cast<std::uint32_t>(place)}) == Axis::kZ) {
      scene.arrays.velocity_before_pressure.data()[place] = -kGravity * kEquationStepDuration;
    }
  }
  PieceScene setup;
  setup.faces = BuildBlockingMaterialFacesForTest(scene.test_grid.grid, scene.geometry, 0.0375, 0.05);
  if (has_gas) {
    const grid::StaggeredGrid& staggered_grid = scene.test_grid.grid;
    setup.has_gas = true;
    setup.gas_blob_of_cell = BuildHeldCellValues<std::uint32_t>(staggered_grid, kNoBlob);
    setup.gas_pressure_above_background = BuildHeldCellValues<double>(staggered_grid, 0.0);
    if (!setup.gas_blob_of_cell.has_value() || !setup.gas_pressure_above_background.has_value()) {
      return std::nullopt;
    }
    const std::uint32_t cell_place_count = staggered_grid.counts().cell_blocks * 64U;
    std::uint32_t first_air_place = grid::kNoIndex;
    for (std::uint32_t cell_place = 0; cell_place < cell_place_count; ++cell_place) {
      if (scene.geometry.cells->data()[cell_place].content == CellContent::kAir) {
        setup.gas_blob_of_cell->values.data()[cell_place] = 0;
        first_air_place = std::min(first_air_place, cell_place);
      }
    }
    setup.gas_blob = {
        .first_cell_index = {.value = first_air_place},
        .gas_volume = 0.5,
        .background_pressure = 101325.0,
        .heat_ratio = 1.4,
    };
  }
  if (has_solid) {
    scene.arrays.free_solids.push_back(BuildTurnedBoxInertia());
    const grid::GridTables tables = scene.test_grid.grid.tables(RunOn::kCpu);
    const std::size_t cell_place_count = std::size_t{tables.block_count} * grid::kCellPlacesPerBlock;
    std::uint32_t equation_index = 0;
    for (std::size_t place = 0; place < cell_place_count; ++place) {
      if (scene.geometry.cells->data()[place].content != CellContent::kLiquid) {
        continue;
      }
      const grid::CellPlaceIndex cell{static_cast<std::uint32_t>(place)};
      const double centre_height = grid::ComputeCellCenter(tables, cell).z;
      const bool is_pushed = std::abs(centre_height - 5.5) < 1e-9 || std::abs(centre_height - 13.5) < 1e-9
          || std::abs(centre_height - 21.5) < 1e-9;
      const Vec3 centre = grid::ComputeCellCenter(tables, cell);
      if (is_pushed && centre.x < 1.0 && centre.y < 1.0) {
        const double scale = static_cast<double>(scene.arrays.free_solid_pushes.size() + 1);
        scene.arrays.free_solid_pushes.push_back({
            .solid_index = 0,
            .equation_index = equation_index,
            .force_per_pressure = {.x = 0.01 * scale, .y = 0.0, .z = 0.02},
            .torque_per_pressure = {.x = 0.0, .y = 0.001 * scale, .z = 0.0},
        });
      }
      ++equation_index;
    }
    setup.motion_before_pressure = BuildSeededValues(11, 6, -0.5, 1.0);
  }
  return BuildEquationsOf(std::move(*built), std::move(setup));
}

// The arrays of one call, seeded the same for every layout.
struct Inputs {
  std::unique_ptr<HeldCellValues<double>> pressure;
  std::unique_ptr<HeldFaceValues<double>> velocity;
  std::unique_ptr<HeldFaceValues<double>> scale;
};

std::optional<Inputs> BuildInputs(const PieceScene& setup) {
  const grid::StaggeredGrid& staggered_grid = setup.grid();
  Inputs inputs;
  inputs.pressure = BuildHeldCellValuesOnHeap<double>(staggered_grid, 0.0);
  inputs.velocity = BuildHeldFaceValuesOnHeap<double>(staggered_grid, 0.0);
  inputs.scale = BuildHeldFaceValuesOnHeap<double>(staggered_grid, 0.0);
  if (inputs.pressure == nullptr || inputs.velocity == nullptr || inputs.scale == nullptr) {
    return std::nullopt;
  }
  const PressureArrays& arrays = ToPressureArrays(setup.buffers());
  const std::vector<double> pressures = BuildSeededValues(3, setup.equations.equation_count, 100.0, 50.0);
  for (std::uint32_t index = 0; index < setup.equations.equation_count; ++index) {
    inputs.pressure->values.data()[arrays.cell_equations.data()[index].cell_index.value] = pressures[index];
  }
  const std::size_t face_place_count = std::size_t{staggered_grid.counts().cell_blocks} * grid::kFacePlacesPerBlock;
  const std::vector<double> velocities = BuildSeededValues(5, face_place_count, -0.5, 1.0);
  const std::vector<double> scales = BuildSeededValues(7, face_place_count, 0.5, 1.0);
  for (std::size_t place = 0; place < face_place_count; ++place) {
    inputs.velocity->values.data()[place] = velocities[place];
    inputs.scale->values.data()[place] = scales[place];
  }
  return inputs;
}

// What a battery found besides the words: the loads of the pieces and of the checks.
struct Loads {
  std::uint32_t pieces = 0;  // Loads of every call but the checks: 0 (no sweep).
  std::uint32_t one_check = 0;  // Loads of one check.
  std::uint32_t sweeps_of_one_check = 0;
};

std::size_t ComputeCellPlaceCount(const PieceScene& setup) {
  return std::size_t{setup.grid().counts().cell_blocks} * grid::kCellPlacesPerBlock;
}
std::size_t ComputeFacePlaceCount(const PieceScene& setup) {
  return std::size_t{setup.grid().counts().cell_blocks} * grid::kFacePlacesPerBlock;
}

// Every piece of flow_imbalance.h and the A24 forms of coupled_solve_pieces.h, then the checks.
std::optional<Words> BuildPieceWords(const PieceScene& setup, Loads& loads) {
  std::optional<Inputs> inputs = BuildInputs(setup);
  if (!inputs.has_value()) {
    return std::nullopt;
  }
  const grid::StaggeredGrid& staggered_grid = setup.grid();
  const PressureEquations& equations = setup.equations;
  PressureBuffers& buffers = setup.buffers();
  const std::size_t cell_count = ComputeCellPlaceCount(setup);
  const std::size_t face_count = ComputeFacePlaceCount(setup);
  const bool is_batched = FindSolveBatches(buffers) != nullptr;
  if (is_batched) {
    ResetSolveCopyReport(buffers);
  }
  Words out;
  const auto new_faces = [&] {
    return BuildHeldFaceValuesOnHeap<double>(staggered_grid, 7777.0);
  };
  const auto new_cells = [&] {
    return BuildHeldCellValuesOnHeap<double>(staggered_grid, 7777.0);
  };
  auto gas_pressure = BuildBufferOf(std::vector<double>(equations.sealed_gas_blob_count, 0.5));
  auto gas_output = BuildBufferOf(std::vector<double>(equations.sealed_gas_blob_count, 7777.0));
  std::vector<double> material_output_values(equations.blocking_material_face_count, 7777.0);
  if (!gas_pressure.has_value() || !gas_output.has_value()) {
    return std::nullopt;
  }
  const grid::CellValues<double>& pressure = inputs->pressure->values;
  const grid::FaceValues<double>& velocity = inputs->velocity->values;
  const auto add_faces = [&](const grid::FaceValues<double>& values) {
    out.AddDoubles(values.data(), face_count);
  };
  const auto add_cells = [&](const grid::CellValues<double>& values) {
    out.AddDoubles(values.data(), cell_count);
  };

  {
    auto inertia = new_faces();
    out.AddResult(ComputeFaceInertia(equations, inertia->values), true);
    add_faces(inertia->values);
  }
  {
    auto push = new_faces();
    out.AddResult(ComputePressurePush(equations, pressure, push->values), true);
    add_faces(push->values);
  }
  for (const GivenTerms terms : {GivenTerms::kIncluded, GivenTerms::kLeftOut}) {
    auto push = new_faces();
    out.AddResult(ComputePressurePush(equations, pressure, terms, push->values), true);
    add_faces(push->values);
    auto blob_push = new_faces();
    out.AddResult(ComputePressurePush(equations, pressure, *gas_pressure, terms, blob_push->values), true);
    add_faces(blob_push->values);
    auto error = new_cells();
    out.AddResult(ComputeVolumeError(equations, pressure, velocity, terms, error->values), true);
    add_cells(error->values);
    auto blob_error = new_cells();
    out.AddResult(
        ComputeVolumeError(equations, pressure, *gas_pressure, velocity, terms, blob_error->values, *gas_output),
        true
    );
    add_cells(blob_error->values);
    out.AddDoubles(gas_output->data(), gas_output->size());
  }
  {
    auto changed = new_faces();
    for (std::size_t place = 0; place < face_count; ++place) {
      changed->values.data()[place] = velocity.data()[place];
    }
    out.AddResult(ApplyPressure(equations, pressure, changed->values), true);
    add_faces(changed->values);
    auto flow = new_cells();
    out.AddResult(ComputeFlowImbalance(equations, velocity, flow->values), true);
    add_cells(flow->values);
  }
  {
    auto weight = new_cells();
    out.AddResult(ComputeOwnWeight(equations, nullptr, weight->values), true);
    add_cells(weight->values);
    auto scaled = new_cells();
    out.AddResult(ComputeOwnWeight(equations, &inputs->scale->values, scaled->values), true);
    add_cells(scaled->values);
    auto blob_weight = new_cells();
    out.AddResult(ComputeOwnWeight(equations, &inputs->scale->values, blob_weight->values, *gas_output), true);
    add_cells(blob_weight->values);
    auto start = new_cells();
    out.AddResult(ComputeStartPressure(equations, start->values), true);
    add_cells(start->values);
    auto blob_start = new_cells();
    out.AddResult(ComputeStartPressure(equations, blob_start->values, *gas_output), true);
    add_cells(blob_start->values);
    const auto material = std::span<double>(material_output_values);
    out.AddResult(ComputeBlockingMaterialVelocities(equations, pressure, material), true);
    out.AddDoubles(material.data(), material.size());
  }
  {
    auto was_solved = BuildHeldFaceValuesOnHeap<std::uint8_t>(staggered_grid, std::uint8_t{9});
    auto cell_was_solved = BuildHeldCellValuesOnHeap<std::uint8_t>(staggered_grid, std::uint8_t{9});
    if (was_solved == nullptr || cell_was_solved == nullptr) {
      return std::nullopt;
    }
    out.AddResult(ComputeWasSolved(equations, was_solved->values, cell_was_solved->values), true);
    for (std::size_t place = 0; place < face_count; ++place) {
      out.words.push_back(was_solved->values.data()[place]);
    }
    for (std::size_t place = 0; place < cell_count; ++place) {
      out.words.push_back(cell_was_solved->values.data()[place]);
    }
  }
  for (int form = 0; form < 2; ++form) {
    auto values = new_cells();
    for (std::size_t place = 0; place < cell_count; ++place) {
      values->values.data()[place] = pressure.data()[place];
    }
    out.AddResult(
        form == 0 ? ApplyZeroMeanToSealedBlobs(equations, values->values, buffers)
                  : ApplyPressureOffset(equations, values->values, buffers),
        true
    );
    add_cells(values->values);
  }
  if (is_batched) {
    loads.pieces = ReadSolveCopyReport(buffers)->batch_loads;
    ResetSolveCopyReport(buffers);
  }
  // The checks: loose (accepted), tight (not converged), and the form with the blob pressures.
  out.AddReport(CheckFlowImbalance(equations, pressure, velocity, kLooseSettings, buffers), true);
  if (is_batched) {
    loads.one_check = ReadSolveCopyReport(buffers)->batch_loads;
    loads.sweeps_of_one_check = ReadSolveCopyReport(buffers)->sweep_count;
  }
  out.AddReport(CheckFlowImbalance(equations, pressure, velocity, kTightSettings, buffers), false);
  out.AddReport(CheckFlowImbalance(equations, pressure, *gas_pressure, velocity, kLooseSettings, buffers), true);
  return out;
}

// The coupled forms of the material scene.
std::optional<Words> BuildCoupledPieceWords(const PieceScene& setup) {
  std::optional<Inputs> inputs = BuildInputs(setup);
  if (!inputs.has_value()) {
    return std::nullopt;
  }
  const grid::StaggeredGrid& staggered_grid = setup.grid();
  const PressureEquations& equations = setup.equations;
  const std::size_t cell_count = ComputeCellPlaceCount(setup);
  const std::size_t face_count = std::size_t{equations.blocking_material_face_count};
  const std::size_t solid_count = equations.arrays->free_solid_count;
  auto material_velocity = BuildBufferOf(BuildSeededValues(13, face_count, -0.2, 0.4));
  auto material_scale = BuildBufferOf(BuildSeededValues(17, face_count, 0.5, 1.0));
  auto motion = BuildBufferOf(BuildSeededValues(19, 6 * solid_count, -0.5, 1.0));
  auto gas_pressure = BuildBufferOf(std::vector<double>(equations.sealed_gas_blob_count, 0.5));
  auto gas_output = BuildBufferOf(std::vector<double>(equations.sealed_gas_blob_count, 7777.0));
  auto material_push = BuildBufferOf(std::vector<double>(face_count, 7777.0));
  auto solid_push = BuildBufferOf(std::vector<double>(6 * solid_count, 7777.0));
  if (!material_velocity.has_value() || !material_scale.has_value() || !motion.has_value() || !gas_pressure.has_value()
      || !gas_output.has_value() || !material_push.has_value() || !solid_push.has_value()) {
    return std::nullopt;
  }
  Words out;
  const std::array<CoupledVelocities, 3> forms = {
      CoupledVelocities{.blocking_material_velocity = &*material_velocity, .free_solid_motion = nullptr},
      CoupledVelocities{.blocking_material_velocity = &*material_velocity, .free_solid_motion = &*motion},
      CoupledVelocities{.blocking_material_velocity = nullptr, .free_solid_motion = nullptr},
  };
  const std::size_t form_count = solid_count > 0 ? forms.size() : 1;
  for (std::size_t form = 0; form < form_count; ++form) {
    // With a free solid the form must give its motion (a form that does not is outside the contract).
    if (solid_count > 0 && form != 1) {
      continue;
    }
    const bool is_complete = true;
    for (const GivenTerms terms : {GivenTerms::kIncluded, GivenTerms::kLeftOut}) {
      auto error = BuildHeldCellValuesOnHeap<double>(staggered_grid, 7777.0);
      out.AddResult(
          ComputeVolumeError(
              equations,
              inputs->pressure->values,
              *gas_pressure,
              inputs->velocity->values,
              forms[form],
              terms,
              error->values,
              *gas_output
          ),
          is_complete
      );
      out.AddDoubles(error->values.data(), cell_count);
    }
    out.AddReport(
        CheckFlowImbalance(
            equations,
            inputs->pressure->values,
            *gas_pressure,
            inputs->velocity->values,
            forms[form],
            kLooseSettings,
            setup.buffers()
        ),
        is_complete
    );
  }
  out.AddResult(ComputeCoupledPush(equations, inputs->pressure->values, *material_push, *solid_push), true);
  out.AddDoubles(material_push->data(), material_push->size());
  out.AddDoubles(solid_push->data(), solid_push->size());
  const std::array<const Buffer<double>*, 2> scales = {nullptr, &*material_scale};
  for (const Buffer<double>* scale : scales) {
    auto weight = BuildHeldCellValuesOnHeap<double>(staggered_grid, 7777.0);
    out.AddResult(ComputeOwnWeight(equations, &inputs->scale->values, scale, weight->values, *gas_output), true);
    out.AddDoubles(weight->values.data(), cell_count);
  }
  return out;
}

void CheckSameWords(const Words& actual, const Words& expected) {
  ASSERT_EQ(actual.words.size(), expected.words.size());
  for (std::size_t index = 0; index < actual.words.size(); ++index) {
    ASSERT_EQ(actual.words[index], expected.words[index]) << "word " << index;
  }
}

// ---- CheckFlowImbalance ----

// Fixture `fixture` with 1.7 and 1.4 Pa in L and S (0 elsewhere) and the velocity ApplyPressure gives from 0.
struct WrongPressureRun {
  PieceScene setup;
  TwoCellFixture places;
  std::unique_ptr<HeldCellValues<double>> pressure;
  std::unique_ptr<HeldFaceValues<double>> velocity;
};

std::optional<WrongPressureRun>
BuildWrongPressureRun(int fixture, std::uint32_t loaded_blocks, double in_large, double in_small) {
  WrongPressureRun run;
  std::optional<PieceScene> setup = BuildFixtureSetup(fixture, loaded_blocks, &run.places);
  if (!setup.has_value()) {
    return std::nullopt;
  }
  run.setup = std::move(*setup);
  run.pressure = BuildHeldCellValuesOnHeap<double>(run.setup.grid(), 0.0);
  run.velocity = BuildHeldFaceValuesOnHeap<double>(run.setup.grid(), 0.0);
  if (run.pressure == nullptr || run.velocity == nullptr) {
    return std::nullopt;
  }
  run.pressure->values.data()[run.places.large_cell.value] = in_large;
  run.pressure->values.data()[run.places.small_cell.value] = in_small;
  if (!ApplyPressure(run.setup.equations, run.pressure->values, run.velocity->values).has_value()) {
    return std::nullopt;
  }
  return run;
}

std::expected<FlowImbalanceReport, PressureFailure> CheckRun(WrongPressureRun& run, const SolveSettings& settings) {
  return CheckFlowImbalance(
      run.setup.equations,
      run.pressure->values,
      run.velocity->values,
      settings,
      run.setup.buffers()
  );
}

// The wrong pressures of fixture 1 in the tall grid: one piece, then every cut gives the report of one piece to the
// bit, and the hand-computed numbers; the check is one sweep (each batch loaded once). With the limit below the worst
// rate, the failure is the same too.
TEST(CheckFlowImbalance, InBatches_SameReportAsOnePiece) {
  for (const int fixture : {1, 2}) {
    SCOPED_TRACE(fixture);
    const double in_large = fixture == 1 ? 1.7 : 1.2;
    const double in_small = fixture == 1 ? 1.4 : 1.0;
    std::optional<WrongPressureRun> one_piece = BuildWrongPressureRun(fixture, 0, in_large, in_small);
    ASSERT_TRUE(one_piece.has_value());
    const auto expected = CheckRun(*one_piece, kLooseSettings);
    ASSERT_TRUE(expected.has_value());
    if (fixture == 1) {
      EXPECT_NEAR(expected->max_volume_error_rate, 0.3, 1e-12 * 0.3);
      EXPECT_EQ(expected->worst_cell_index.value, one_piece->places.small_cell.value);
      EXPECT_NEAR(expected->net_volume_change, -0.0125, 1e-12 * 0.0125);
      EXPECT_NEAR(expected->total_volume_change, 0.0625, 1e-12 * 0.0625);
    }
    const auto expected_failure = CheckRun(*one_piece, {.max_volume_error_rate = 0.2});
    ASSERT_FALSE(expected_failure.has_value());
    EXPECT_EQ(expected_failure.error().error, PressureError::kNotConverged);
    for (const std::uint32_t loaded_blocks : kLoadedBlockCounts) {
      SCOPED_TRACE(loaded_blocks);
      std::optional<WrongPressureRun> batched = BuildWrongPressureRun(fixture, loaded_blocks, in_large, in_small);
      ASSERT_TRUE(batched.has_value());
      ResetSolveCopyReport(batched->setup.buffers());
      const auto report = CheckRun(*batched, kLooseSettings);
      ASSERT_TRUE(report.has_value());
      const SolveCopyReport& copies = *ReadSolveCopyReport(batched->setup.buffers());
      EXPECT_EQ(copies.sweep_count, 1U);
      EXPECT_EQ(copies.batch_loads, FindSolveBatches(batched->setup.buffers())->batch_count());
      Words actual;
      Words wanted;
      actual.AddReport(report, true);
      wanted.AddReport(expected, true);
      EXPECT_EQ(actual.words, wanted.words);
      const auto failure = CheckRun(*batched, {.max_volume_error_rate = 0.2});
      ASSERT_FALSE(failure.has_value());
      EXPECT_EQ(ToFieldWords(failure.error()), ToFieldWords(expected_failure.error()));
    }
  }
}

// Two failures of the same stage, in two batches (with the cut of 1-block ranges), come in key order, as in one piece:
// a pressure that is not finite in L (block 0, a failure of the cell) and a velocity that is not finite at the outlet
// piece of S (block 1, a failure of the connection, whose key comes first). It does not cover the order of the stages:
// InBatches_EarlierStageInLaterBatchComesFirst does.
TEST(CheckFlowImbalance, InBatches_FailureIsTheOneOfOnePiece) {
  std::array<std::vector<std::uint64_t>, 3> failures;
  std::size_t layout = 0;
  for (const std::uint32_t loaded_blocks : {0U, kLoadedBlockCounts[0], kLoadedBlockCounts[1]}) {
    std::optional<WrongPressureRun> run = BuildWrongPressureRun(1, loaded_blocks, 1.7, 1.4);
    ASSERT_TRUE(run.has_value());
    run->pressure->values.data()[run->places.large_cell.value] = std::numeric_limits<double>::quiet_NaN();
    run->velocity->values.data()[run->places.outlet_face.value] = std::numeric_limits<double>::infinity();
    const auto report = CheckRun(*run, kLooseSettings);
    ASSERT_FALSE(report.has_value());
    failures[layout++] = ToFieldWords(report.error());
  }
  EXPECT_EQ(failures[1], failures[0]);
  EXPECT_EQ(failures[2], failures[0]);
}

// Batches never cut for the grid of the equations fail kWrongStageOrder before anything is read.
TEST(CheckFlowImbalance, InBatches_NoCutIsWrongStageOrder) {
  std::optional<WrongPressureRun> run = BuildWrongPressureRun(1, kLoadedBlockCounts[0], 1.7, 1.4);
  ASSERT_TRUE(run.has_value());
  // A cut that fails drops the binding: a grid of more blocks than the buffers hold.
  auto big_grid = BuildTallBoxGrid(RunOn::kCpu, 1.0, {.x = 4, .y = 4, .z = 128});
  ASSERT_TRUE(big_grid.has_value());
  ASSERT_FALSE(ApplySolveBatches(big_grid->grid, *FindMutableSolveBatches(run->setup.buffers())).has_value());
  const auto report = CheckRun(*run, kLooseSettings);
  ASSERT_FALSE(report.has_value());
  EXPECT_EQ(report.error().error, PressureError::kWrongStageOrder);
}

// ---- The pieces of the two-cell fixtures (A24) ----

TEST(CoupledSolvePieces, InBatches_SameAsOnePiece) {
  for (const int fixture : {1, 2}) {
    SCOPED_TRACE(fixture);
    std::optional<PieceScene> one_piece = BuildFixtureSetup(fixture, 0);
    ASSERT_TRUE(one_piece.has_value());
    Loads one_piece_loads;
    const std::optional<Words> expected = BuildPieceWords(*one_piece, one_piece_loads);
    ASSERT_TRUE(expected.has_value());
    EXPECT_EQ(expected->unexpected_results, 0);
    for (const std::uint32_t loaded_blocks : kLoadedBlockCounts) {
      SCOPED_TRACE(loaded_blocks);
      std::optional<PieceScene> batched = BuildFixtureSetup(fixture, loaded_blocks);
      ASSERT_TRUE(batched.has_value());
      Loads loads;
      const std::optional<Words> actual = BuildPieceWords(*batched, loads);
      ASSERT_TRUE(actual.has_value());
      EXPECT_EQ(actual->unexpected_results, 0);
      CheckSameWords(*actual, *expected);
      EXPECT_EQ(loads.pieces, 0U);
      EXPECT_EQ(loads.sweeps_of_one_check, 1U);
      EXPECT_EQ(loads.one_check, FindSolveBatches(batched->buffers())->batch_count());
    }
  }
}

// The sealed column holds a sealed blob: its means and offsets, and the check, give the bytes of one piece.
TEST(CoupledSolvePieces, InBatches_SealedBlobSameAsOnePiece) {
  std::optional<PieceScene> one_piece = BuildSealedColumnSetup(0);
  ASSERT_TRUE(one_piece.has_value());
  Loads one_piece_loads;
  const std::optional<Words> expected = BuildPieceWords(*one_piece, one_piece_loads);
  ASSERT_TRUE(expected.has_value());
  EXPECT_EQ(expected->unexpected_results, 0);
  for (const std::uint32_t loaded_blocks : kLoadedBlockCounts) {
    SCOPED_TRACE(loaded_blocks);
    std::optional<PieceScene> batched = BuildSealedColumnSetup(loaded_blocks);
    ASSERT_TRUE(batched.has_value());
    Loads loads;
    const std::optional<Words> actual = BuildPieceWords(*batched, loads);
    ASSERT_TRUE(actual.has_value());
    CheckSameWords(*actual, *expected);
    EXPECT_EQ(loads.pieces, 0U);
  }
}

// ---- The pieces with blocking-material faces and a free solid (A26, A27) ----

// The batches that hold the pushes of the free solid, from the ranges of the cut.
std::set<std::uint32_t> FindBatchesOfPushes(const PieceScene& setup) {
  std::set<std::uint32_t> found;
  const SolveBatches& batches = *FindSolveBatches(setup.buffers());
  const PressureArrays& arrays = ToPressureArrays(setup.buffers());
  for (const FreeSolidPush& push : setup.equations.free_solid_pushes) {
    const std::uint32_t block = arrays.cell_equations.data()[push.equation_index].cell_index.value / 64U;
    for (std::uint32_t batch = 0; batch < batches.batch_count(); ++batch) {
      const grid::CellBlockRange range = batches.range(batch);
      if (block >= range.first_block && block < range.first_block + range.block_count) {
        found.insert(batch);
      }
    }
  }
  return found;
}

TEST(CoupledVelocityPieces, InBatches_SameAsOnePiece) {
  for (const bool has_solid : {false, true}) {
    SCOPED_TRACE(has_solid);
    std::optional<PieceScene> one_piece = BuildMaterialSetup(has_solid, 0);
    ASSERT_TRUE(one_piece.has_value());
    EXPECT_EQ(one_piece->equations.blocking_material_face_count, 16U);
    Loads one_piece_loads;
    const std::optional<Words> expected = BuildPieceWords(*one_piece, one_piece_loads);
    const std::optional<Words> expected_coupled = BuildCoupledPieceWords(*one_piece);
    ASSERT_TRUE(expected.has_value() && expected_coupled.has_value());
    EXPECT_EQ(expected->unexpected_results, 0);
    EXPECT_EQ(expected_coupled->unexpected_results, 0);
    for (const std::uint32_t loaded_blocks : kLoadedBlockCounts) {
      SCOPED_TRACE(loaded_blocks);
      std::optional<PieceScene> batched = BuildMaterialSetup(has_solid, loaded_blocks);
      ASSERT_TRUE(batched.has_value());
      if (has_solid && loaded_blocks == kLoadedBlockCounts[0]) {
        // The free solid's 3 entries lie in 3 different batches of the cut of 3 blocks.
        EXPECT_EQ(batched->equations.free_solid_pushes.size(), 3U);
        EXPECT_EQ(FindBatchesOfPushes(*batched).size(), 3U);
      }
      Loads loads;
      const std::optional<Words> actual = BuildPieceWords(*batched, loads);
      const std::optional<Words> actual_coupled = BuildCoupledPieceWords(*batched);
      ASSERT_TRUE(actual.has_value() && actual_coupled.has_value());
      CheckSameWords(*actual, *expected);
      CheckSameWords(*actual_coupled, *expected_coupled);
      EXPECT_EQ(loads.pieces, 0U);
      EXPECT_EQ(loads.sweeps_of_one_check, 1U);
    }
  }
}

// ---- Visits, stages, surface tension and edges of the batched check ----

// What the seam of the check saw in one sweep: for each stage and each index (equation or blob), the number of visits
// and the batch of the last visit.
struct VisitLog {
  std::array<std::vector<std::uint32_t>, 5> visit_counts;
  std::array<std::vector<std::uint32_t>, 5> batch_of_visit;
};

void ApplyVisitToLog(void* context, CheckStage stage, std::uint32_t batch, std::uint32_t index) {
  auto& log = *static_cast<VisitLog*>(context);
  const auto stage_number = static_cast<std::size_t>(stage);
  if (index >= log.visit_counts[stage_number].size()) {
    log.visit_counts[stage_number].resize(std::size_t{index} + 1, 0);
    log.batch_of_visit[stage_number].resize(std::size_t{index} + 1, 0);
  }
  ++log.visit_counts[stage_number][index];
  log.batch_of_visit[stage_number][index] = batch;
}

// Checks one sweep's log: every entry of each stage that runs is visited once, by the batch whose range holds the
// equation's cell, or the blob's first cell. `expected_stages` are the stages that run; the others saw no visit.
void CheckEveryEntryVisitedOnce(const PieceScene& setup, const VisitLog& log, std::array<bool, 5> expected_stages) {
  const SolveBatches& batches = *FindSolveBatches(setup.buffers());
  const PressureArrays& arrays = ToPressureArrays(setup.buffers());
  for (std::size_t stage = 0; stage < log.visit_counts.size(); ++stage) {
    SCOPED_TRACE(stage);
    if (!expected_stages[stage]) {
      EXPECT_TRUE(log.visit_counts[stage].empty());
      continue;
    }
    const bool is_blob_stage = stage == static_cast<std::size_t>(CheckStage::kBalancesOfBlobs);
    const std::size_t entry_count =
        is_blob_stage ? setup.equations.sealed_gas_blob_count : setup.equations.equation_count;
    ASSERT_EQ(log.visit_counts[stage].size(), entry_count);
    for (std::size_t entry = 0; entry < entry_count; ++entry) {
      EXPECT_EQ(log.visit_counts[stage][entry], 1U) << "entry " << entry;
      const std::uint32_t place = is_blob_stage ? arrays.equation_arrays.sealed_gas_blobs[entry].first_cell_index.value
                                                : arrays.cell_equations.data()[entry].cell_index.value;
      const grid::CellBlockRange range = batches.range(log.batch_of_visit[stage][entry]);
      EXPECT_GE(place / 64U, range.first_block) << "entry " << entry;
      EXPECT_LT(place / 64U, range.first_block + range.block_count) << "entry " << entry;
    }
  }
}

// Each equation and each sealed gas blob is visited exactly once over the sweep of a check, in every stage that runs,
// for every form: the material scene with the free solid (eliminated: the outflow stage runs; given motion: it does
// not) and the scene whose air is one sealed gas blob that crosses a batch border and whose first cell is not in batch
// 0. A surface tension term is counted in both, so the stage of the squares runs.
TEST(CheckFlowImbalance, InBatches_EveryEntryIsVisitedOnce) {
  for (const bool has_gas : {false, true}) {
    SCOPED_TRACE(has_gas);
    for (std::size_t cut = 0; cut < kLoadedBlockCounts.size(); ++cut) {
      SCOPED_TRACE(kLoadedBlockCounts[cut]);
      std::optional<PieceScene> setup = BuildMaterialSetup(!has_gas, kLoadedBlockCounts[cut], has_gas);
      ASSERT_TRUE(setup.has_value());
      EXPECT_EQ(FindSolveBatches(setup->buffers())->batch_count(), kBatchCounts[cut]);
      ToPressureArrays(setup->buffers()).equation_arrays.surface_tension_term_count = 1;
      if (has_gas) {
        ASSERT_EQ(setup->equations.sealed_gas_blob_count, 1U);
        // The blob's cells lie in more than one batch; under the 1-block ranges its first cell is not in batch 0.
        const grid::CellBlockRange first_range = FindSolveBatches(setup->buffers())->range(0);
        const std::uint32_t first_block = setup->gas_blob.first_cell_index.value / 64U;
        EXPECT_EQ(first_block >= first_range.first_block + first_range.block_count, cut == 0);
      }
      std::optional<Inputs> inputs = BuildInputs(*setup);
      ASSERT_TRUE(inputs.has_value());
      auto gas_pressure = BuildBufferOf(std::vector<double>(setup->equations.sealed_gas_blob_count, 0.5));
      ASSERT_TRUE(gas_pressure.has_value());
      const std::array<bool, 5> eliminated_stages = {true, !has_gas, true, has_gas, true};
      const std::array<bool, 5> given_stages = {true, false, true, has_gas, true};
      VisitLog log;
      ApplyOnCheckVisit(&ApplyVisitToLog, &log);
      const auto plain = CheckFlowImbalance(
          setup->equations,
          inputs->pressure->values,
          inputs->velocity->values,
          kLooseSettings,
          setup->buffers()
      );
      ApplyOnCheckVisit(nullptr, nullptr);
      ASSERT_TRUE(plain.has_value());
      CheckEveryEntryVisitedOnce(*setup, log, eliminated_stages);
      if (has_gas) {
        VisitLog blob_log;
        ApplyOnCheckVisit(&ApplyVisitToLog, &blob_log);
        const auto given_blob = CheckFlowImbalance(
            setup->equations,
            inputs->pressure->values,
            *gas_pressure,
            inputs->velocity->values,
            kLooseSettings,
            setup->buffers()
        );
        ApplyOnCheckVisit(nullptr, nullptr);
        ASSERT_TRUE(given_blob.has_value());
        CheckEveryEntryVisitedOnce(*setup, blob_log, eliminated_stages);
      } else {
        auto material_velocity =
            BuildBufferOf(BuildSeededValues(13, setup->equations.blocking_material_face_count, -0.2, 0.4));
        auto motion = BuildBufferOf(BuildSeededValues(19, 6 * setup->equations.arrays->free_solid_count, -0.5, 1.0));
        ASSERT_TRUE(material_velocity.has_value() && motion.has_value());
        auto no_blob_pressure = BuildBufferOf(std::vector<double>(0));
        VisitLog given_log;
        ApplyOnCheckVisit(&ApplyVisitToLog, &given_log);
        const auto given = CheckFlowImbalance(
            setup->equations,
            inputs->pressure->values,
            *no_blob_pressure,
            inputs->velocity->values,
            CoupledVelocities{.blocking_material_velocity = &*material_velocity, .free_solid_motion = &*motion},
            kLooseSettings,
            setup->buffers()
        );
        ApplyOnCheckVisit(nullptr, nullptr);
        ASSERT_TRUE(given.has_value());
        CheckEveryEntryVisitedOnce(*setup, given_log, given_stages);
      }
    }
  }
}

// The report and the failures of the gas scene are those of one piece, bytes (the blob's balance, its worst rate and
// its limit run in the batch of the blob's first cell).
TEST(CheckFlowImbalance, InBatches_SealedGasBlobSameAsOnePiece) {
  const auto run = [](std::uint32_t loaded_blocks, const SolveSettings& settings) {
    Words words;
    std::optional<PieceScene> setup = BuildMaterialSetup(false, loaded_blocks, true);
    EXPECT_TRUE(setup.has_value());
    std::optional<Inputs> inputs = setup.has_value() ? BuildInputs(*setup) : std::nullopt;
    EXPECT_TRUE(inputs.has_value());
    if (!inputs.has_value()) {
      return words;
    }
    auto gas_pressure = BuildBufferOf(std::vector<double>(1, 0.5));
    words.AddReport(
        CheckFlowImbalance(
            setup->equations,
            inputs->pressure->values,
            inputs->velocity->values,
            settings,
            setup->buffers()
        ),
        true
    );
    words.AddReport(
        CheckFlowImbalance(
            setup->equations,
            inputs->pressure->values,
            *gas_pressure,
            inputs->velocity->values,
            settings,
            setup->buffers()
        ),
        true
    );
    return words;
  };
  const Words expected = run(0, kLooseSettings);
  for (const std::uint32_t loaded_blocks : kLoadedBlockCounts) {
    SCOPED_TRACE(loaded_blocks);
    const Words actual = run(loaded_blocks, kLooseSettings);
    EXPECT_EQ(actual.words, expected.words);
    EXPECT_EQ(actual.unexpected_results, 0);
  }
}

// The block of the cell of an end of a connection, or the block count when the end is no equation.
std::uint32_t FindBlockOfEquation(const PressureArrays& arrays, std::uint32_t equation) {
  return equation == kNoEquation ? 0xFFFFFFFFU : arrays.cell_equations.data()[equation].cell_index.value / 64U;
}

// The first connection whose existing ends all lie in the blocks [first_block, last_block].
std::optional<std::uint32_t>
FindConnectionInBlocks(const PieceScene& setup, std::uint32_t first_block, std::uint32_t last_block) {
  const PressureArrays& arrays = ToPressureArrays(setup.buffers());
  for (std::uint32_t index = 0; index < setup.equations.connection_count; ++index) {
    const CellConnection& connection = arrays.connections.data()[index];
    const std::uint32_t low = FindBlockOfEquation(arrays, connection.equation_low);
    const std::uint32_t high = FindBlockOfEquation(arrays, connection.equation_high);
    const bool is_low_inside = low == 0xFFFFFFFFU || (low >= first_block && low <= last_block);
    const bool is_high_inside = high == 0xFFFFFFFFU || (high >= first_block && high <= last_block);
    if (is_low_inside && is_high_inside && (low != 0xFFFFFFFFU || high != 0xFFFFFFFFU)) {
      return index;
    }
  }
  return std::nullopt;
}

// A failure of an earlier stage in a later batch comes before a failure of a later stage in an earlier batch, whatever
// their keys. The squares of the right sides (a surface tension term is counted, a jump of 1e200 Pa on a connection in
// the blocks 0 to 3 makes the square of its two cells overflow) fail in an early batch, in pass 3 of the check, with
// the key of a low cell. The terms of the cells (a velocity of 1e200 m/s on a connection in the blocks 4 to 7 makes the
// square of the volume error overflow) fail in a later batch, also in pass 3, with a higher key. The terms come first
// in one piece, so the failure is at the high cell; a rule that took the smallest key over all stages would give the
// low cell. With the cut of 1-block ranges the two lie in different batches, and with the 4-block ranges too (batch 0
// holds the blocks 0 to 3).
TEST(CheckFlowImbalance, InBatches_EarlierStageInLaterBatchComesFirst) {
  std::array<std::vector<std::uint64_t>, 3> failures;
  std::array<std::vector<std::uint64_t>, 3> squares_failures;
  std::size_t layout = 0;
  for (const std::uint32_t loaded_blocks : {0U, kLoadedBlockCounts[0], kLoadedBlockCounts[1]}) {
    SCOPED_TRACE(loaded_blocks);
    std::optional<PieceScene> setup = BuildMaterialSetup(false, loaded_blocks);
    ASSERT_TRUE(setup.has_value());
    ToPressureArrays(setup->buffers()).equation_arrays.surface_tension_term_count = 1;
    const std::optional<std::uint32_t> low_connection = FindConnectionInBlocks(*setup, 0, 3);
    const std::optional<std::uint32_t> high_connection = FindConnectionInBlocks(*setup, 4, 7);
    ASSERT_TRUE(low_connection.has_value() && high_connection.has_value());
    PressureArrays& arrays = ToPressureArrays(setup->buffers());
    arrays.connections.data()[*low_connection].pressure_jump = 1e200;
    std::optional<Inputs> inputs = BuildInputs(*setup);
    ASSERT_TRUE(inputs.has_value());
    // Only the jump: the squares fail, at a cell of the blocks 0 to 3.
    const auto squares = CheckFlowImbalance(
        setup->equations,
        inputs->pressure->values,
        inputs->velocity->values,
        kLooseSettings,
        setup->buffers()
    );
    ASSERT_FALSE(squares.has_value());
    EXPECT_EQ(squares.error().error, PressureError::kNotFinite);
    EXPECT_LE(squares.error().cell_index.value / 64U, 3U);
    squares_failures[layout] = ToFieldWords(squares.error());
    // Also the velocity: the terms fail first, at a cell of the blocks 4 to 7.
    inputs->velocity->values.data()[arrays.connections.data()[*high_connection].face_piece_index.value] = 1e200;
    const auto terms = CheckFlowImbalance(
        setup->equations,
        inputs->pressure->values,
        inputs->velocity->values,
        kLooseSettings,
        setup->buffers()
    );
    ASSERT_FALSE(terms.has_value());
    EXPECT_EQ(terms.error().error, PressureError::kNotFinite);
    EXPECT_GE(terms.error().cell_index.value / 64U, 4U);
    failures[layout++] = ToFieldWords(terms.error());
  }
  EXPECT_EQ(failures[1], failures[0]);
  EXPECT_EQ(failures[2], failures[0]);
  EXPECT_EQ(squares_failures[1], squares_failures[0]);
  EXPECT_EQ(squares_failures[2], squares_failures[0]);
  EXPECT_NE(failures[0], squares_failures[0]);
}

// The two-cell fixtures carry a surface tension term (the outlet's reference pressure is sigma times a curvature), so
// the batched stage of the squares of the right sides, the sum of the squares and the norm limit run: the reports, and
// the failure on the norm limit (the cells are within their rate limit, the norm of the volume errors is above a
// fraction of the norm of the right sides), are those of one piece, bytes.
TEST(CheckFlowImbalance, InBatches_SurfaceTensionTermSameAsOnePiece) {
  const SolveSettings norm_limited = {.max_volume_error_rate = 1e30, .jump_error_fraction = 1e-6};
  for (const int fixture : {1, 2}) {
    SCOPED_TRACE(fixture);
    const double in_large = fixture == 1 ? 1.7 : 1.2;
    const double in_small = fixture == 1 ? 1.4 : 1.0;
    std::optional<WrongPressureRun> one_piece = BuildWrongPressureRun(fixture, 0, in_large, in_small);
    ASSERT_TRUE(one_piece.has_value());
    ASSERT_GT(one_piece->setup.equations.arrays->surface_tension_term_count, 0U);
    const auto expected = CheckRun(*one_piece, kLooseSettings);
    const auto expected_failure = CheckRun(*one_piece, norm_limited);
    ASSERT_TRUE(expected.has_value());
    ASSERT_FALSE(expected_failure.has_value());
    EXPECT_EQ(expected_failure.error().error, PressureError::kNotConverged);
    EXPECT_LT(expected_failure.error().limit, 1.0);  // The norm limit, not the rate limit 1e30.
    EXPECT_GT(expected_failure.error().magnitude, expected_failure.error().limit);
    for (const std::uint32_t loaded_blocks : kLoadedBlockCounts) {
      SCOPED_TRACE(loaded_blocks);
      std::optional<WrongPressureRun> batched = BuildWrongPressureRun(fixture, loaded_blocks, in_large, in_small);
      ASSERT_TRUE(batched.has_value());
      ASSERT_GT(batched->setup.equations.arrays->surface_tension_term_count, 0U);
      Words actual;
      Words wanted;
      actual.AddReport(CheckRun(*batched, kLooseSettings), true);
      wanted.AddReport(expected, true);
      EXPECT_EQ(actual.words, wanted.words);
      const auto failure = CheckRun(*batched, norm_limited);
      ASSERT_FALSE(failure.has_value());
      EXPECT_EQ(ToFieldWords(failure.error()), ToFieldWords(expected_failure.error()));
    }
  }
}

// Batches cut for a grid of version 2 give kWrongGridVersion for the grid of the equations (version 1), with the cell
// blocks of the equations' grid as magnitude.
TEST(CheckFlowImbalance, InBatches_BatchesOfAnotherGridVersionAreWrongGridVersion) {
  std::optional<WrongPressureRun> run = BuildWrongPressureRun(1, kLoadedBlockCounts[0], 1.7, 1.4);
  ASSERT_TRUE(run.has_value());
  const grid::GridFrame frame = {.origin = {}, .biggest_cell_width = 0.05, .size_level_count = 1};
  const std::array<grid::CellId, 1> cells = {grid::ToCellId(grid::SizeLevel{0}, {.x = 0, .y = 0, .z = 0})};
  auto other_version = grid::BuildTestGrid({.frame = frame, .active_cells = cells, .version = {2}});
  ASSERT_TRUE(other_version.has_value());
  ASSERT_TRUE(ApplySolveBatches(other_version->grid, *FindMutableSolveBatches(run->setup.buffers())).has_value());
  ASSERT_EQ(FindSolveBatches(run->setup.buffers())->bound_grid_version().value, 2U);
  const auto report = CheckRun(*run, kLooseSettings);
  ASSERT_FALSE(report.has_value());
  EXPECT_EQ(report.error().error, PressureError::kWrongGridVersion);
  EXPECT_EQ(report.error().magnitude, static_cast<double>(kColumnBlocks));
}

// Two cells with the same worst rate in two batches (L in block 0, S in block 1; with the 1-block ranges a border
// lies between them): the worst cell is the lower place, L, as in one piece. The exact velocities of fixture 1 give
// both volume errors 0, so both rates are 0; a rule that let a later batch replace the worst on an equal rate would
// name S.
TEST(CheckFlowImbalance, InBatches_WorstCellRateTieAcrossABorder_IsTheLowerPlace) {
  for (const std::uint32_t loaded_blocks : {0U, kLoadedBlockCounts[0], kLoadedBlockCounts[1]}) {
    SCOPED_TRACE(loaded_blocks);
    std::optional<WrongPressureRun> run = BuildWrongPressureRun(1, loaded_blocks, 1.75, 1.375);
    ASSERT_TRUE(run.has_value());
    ASSERT_LT(run->places.large_cell.value / 64U, run->places.small_cell.value / 64U);
    run->velocity->values.data()[run->places.large_small_face.value] = 0.5;
    run->velocity->values.data()[run->places.outlet_face.value] = -1.5;
    const auto report = CheckRun(*run, kLooseSettings);
    ASSERT_TRUE(report.has_value());
    EXPECT_EQ(report->max_volume_error_rate, 0.0);
    EXPECT_EQ(report->worst_cell_index.value, run->places.large_cell.value);
  }
}

// NOLINTEND(readability-function-cognitive-complexity, bugprone-unchecked-optional-access,
// bugprone-easily-swappable-parameters)

}  // namespace
}  // namespace fluidity::pressure
