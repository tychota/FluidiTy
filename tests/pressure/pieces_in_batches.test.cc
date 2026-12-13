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
#include "fluidity/pressure/coupled_solve_pieces.h"
#include "fluidity/pressure/flow_imbalance.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_solve.h"
#include "fluidity/pressure/solve_batches.h"
#include "fluidity/pressure/testing/held_values.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

// The pressure pieces on equations built in the batched layout, against the same calls on equations built in one piece.
//
// The scenes are columns of 8 cell blocks in a line, 1 block in each layer of blocks (BuildTallBoxGrid of 4 x 4 x 32
// cells of 1 m), so CountBlocksInLargestLayer is 1 and the loaded pieces of 3 and 5 times it hold 3 and 5 blocks
// (8 and 3 batches). Every piece but the check takes no sweep (it computes on the whole CPU arrays
// and gives the bytes of the same call in one piece); the check is one sweep, each batch loaded once.

namespace fluidity::pressure {
namespace {

// clang-tidy: a test expands one branch for each EXPECT_ macro, so a loop of checks counts as complex; the builders
// hold optional pieces that each check guards with an ASSERT_ and a return.
// NOLINTBEGIN(readability-function-cognitive-complexity, bugprone-unchecked-optional-access,
// bugprone-easily-swappable-parameters)

constexpr std::array<std::uint32_t, 2> kLoadedBlockCounts = {3, 5};  // Times CountBlocksInLargestLayer, which is 1.
constexpr std::uint32_t kColumnBlocks = 8;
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
// lie on cells of 3 different layers (z 5, 13 and 21 m, in the blocks 1, 3 and 5).
std::optional<PieceScene> BuildMaterialSetup(bool has_solid, std::uint32_t loaded_blocks) {
  static const MaterialGeometry kGeometry = {
      .box = {.low_corner = {.x = 0.0, .y = 0.0, .z = 0.0}, .high_corner = {.x = 4.0, .y = 4.0, .z = 32.0}},
  };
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
      {.max_blocking_material_faces = 64, .max_loaded_blocks = loaded_blocks, .max_direct_solve_values = kBatchedRoom}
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

// A failure in a later batch of an earlier stage comes before a failure in an earlier batch of a later stage, as in
// one piece: a pressure that is not finite in L (batch of block 0, a failure of the cell) and a velocity that is not
// finite at the outlet piece of S (block 1, a failure of the connection, which comes first).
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

// NOLINTEND(readability-function-cognitive-complexity, bugprone-unchecked-optional-access,
// bugprone-easily-swappable-parameters)

}  // namespace
}  // namespace fluidity::pressure
