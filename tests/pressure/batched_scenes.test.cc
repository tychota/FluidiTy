#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iostream>
#include <memory>
#include <optional>
#include <set>
#include <utility>
#include <vector>

#include "fluidity/base/memory_count.h"
#include "fluidity/base/run_on.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_memory_estimate.h"
#include "fluidity/pressure/pressure_solve.h"
#include "fluidity/pressure/solve_batches.h"
#include "fluidity/pressure/testing/blob_scenes.h"
#include "fluidity/pressure/testing/coupling_scene_steps.h"
#include "fluidity/pressure/testing/drop_scenes.h"
#include "fluidity/pressure/testing/one_piece_scenes.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

// The scenes of the one-piece tests, each on at least 8 layers of cell blocks, solved in one piece and in batches of 3,
// 5 and 7 layers through CompareBatchedWithOnePiece: the tolerance of design 6 and the same bytes for the three cuts.
// Each run also checks the analytic expectation of the scene's one-piece test, with that test's own tolerance, on its
// own result, so the batched solves are held to it too. The water on the snow layer and the heated pocket are in
// coupled_scenes_in_batches.test.cc.

namespace fluidity::pressure {
namespace {

// clang-tidy: a test expands one branch for each EXPECT_ macro, so a loop of checks counts as complex.
// NOLINTBEGIN(readability-function-cognitive-complexity)

const SolveSettings kDefaultSettings;

// What a case checks on a solved scene, beside the comparison of the layouts: its analytic expectation.
using SceneCheck = std::function<void(EquationScene&, const SolvedScene&)>;

// Finds the air pockets of `scene`, builds and solves its equations with the default settings, checks the analytic
// expectation with `check` and returns what the solve gave. Nothing when a stage failed (an EXPECT failure).
std::optional<SolvedScene> SolveBuiltScene(std::unique_ptr<EquationScene> scene, const SceneCheck& check) {
  EXPECT_NE(scene, nullptr);
  if (scene == nullptr) {
    return std::nullopt;
  }
  const std::unique_ptr<ScenePockets> pockets = FindPocketsOfScene(*scene);
  const std::unique_ptr<SolveOutputs> outputs = BuildSolveOutputs(scene->test_grid.grid, {});
  EXPECT_NE(outputs, nullptr);
  if (pockets == nullptr || outputs == nullptr) {
    return std::nullopt;
  }
  EquationInputs inputs = scene->inputs();
  inputs.air_pockets = &pockets->pockets;
  std::optional<SolvedScene> solved = SolveAndCopyOut(*scene, inputs, kDefaultSettings, *outputs, pockets.get());
  if (solved.has_value()) {
    check(*scene, *solved);
  }
  return solved;
}

// Prints the seconds a case took, for the report.
class CaseTimer {
 public:
  explicit CaseTimer(const char* name) : name_(name), start_(std::chrono::steady_clock::now()) {
  }
  CaseTimer(const CaseTimer&) = delete;
  CaseTimer& operator=(const CaseTimer&) = delete;
  ~CaseTimer() {
    const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start_;
    std::cout << "[ CASE TIME ] " << name_ << ": " << elapsed.count() << " s\n";
  }

 private:
  const char* name_;
  std::chrono::steady_clock::time_point start_;
};

// The equations' cell pressures of a solved scene: the cell place of each equation, in equation order.
std::vector<std::uint32_t> ReadEquationCells(const EquationScene& scene, const SolvedScene& solved) {
  const PressureArrays& arrays = ToPressureArrays(*scene.held.buffers);
  std::vector<std::uint32_t> cells;
  cells.reserve(solved.discrete_words[0]);
  for (std::uint64_t equation = 0; equation < solved.discrete_words[0]; ++equation) {
    cells.push_back(arrays.cell_equations.data()[equation].cell_index.value);
  }
  return cells;
}

// The bound of design 6 on a pressure, Pa, of `tolerance` and the largest velocity that the one-piece solve left.
double ComputePressureBound(const BatchedTolerance& tolerance) {
  const double velocity_bound = 2.0 * tolerance.max_volume_error_rate * tolerance.cell_width;
  return velocity_bound * tolerance.face_density * tolerance.pressure_distance / tolerance.step_duration;
}

// ---- The hydrostatic column ----

constexpr double kTallColumnLargestCellWidth = 0.05;  // m, the big cells of the tall column.

// The analytic expectation of the one-piece column test, on a solved column of liquid up to `surface_height` m whose
// smallest cells are `cell_width` m wide: the velocity after pressure is within max_volume_error_rate times the cell
// width on every connection, and each cell's pressure is rho g (H - z) within that velocity times rho times H over dt
// (the bound of the one-piece test, Pa).
// clang-tidy: a height and a width; the names say which.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
void CheckHydrostaticColumn(
    const EquationScene& scene,
    const SolvedScene& solved,
    double surface_height,
    double cell_width
) {
  const double velocity_bound = kDefaultSettings.max_volume_error_rate * cell_width;
  const double pressure_bound = velocity_bound * kEquationDensity * surface_height / kOnePieceStepDuration;
  const PressureArrays& arrays = ToPressureArrays(*scene.held.buffers);
  for (std::uint64_t index = 0; index < solved.discrete_words[1]; ++index) {
    const std::uint32_t place = arrays.connections.data()[index].face_piece_index.value;
    EXPECT_LE(std::abs(solved.velocity_after_pressure[place]), velocity_bound) << "face place " << place;
  }
  const grid::GridTables tables = scene.test_grid.grid.tables(RunOn::kCpu);
  const std::vector<std::uint32_t> cells = ReadEquationCells(scene, solved);
  EXPECT_FALSE(cells.empty());
  double largest_error = 0.0;
  for (const std::uint32_t place : cells) {
    const double height = grid::ComputeCellCenter(tables, grid::CellPlaceIndex{place}).z;
    const double hydrostatic_pressure = kEquationDensity * kEquationGravity * (surface_height - height);
    largest_error = std::max(largest_error, std::abs(solved.pressure[place] - hydrostatic_pressure));
  }
  EXPECT_LE(largest_error, pressure_bound);
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// The tall column solved in the layout of `loaded_blocks` blocks (0: one piece), checked by CheckHydrostaticColumn.
std::optional<SolvedScene> SolveTallColumn(std::uint32_t loaded_blocks) {
  return SolveBuiltScene(BuildTallColumnScene(loaded_blocks), [](EquationScene& scene, const SolvedScene& solved) {
    CheckHydrostaticColumn(scene, solved, kTallColumnSurfaceHeight, kTallColumnCellWidth);
  });
}

// The layered column solved in the layout of `loaded_blocks` blocks (0: one piece), checked by CheckHydrostaticColumn.
std::optional<SolvedScene> SolveLayeredColumn(std::uint32_t loaded_blocks) {
  return SolveBuiltScene(BuildLayeredColumnScene(loaded_blocks), [](EquationScene& scene, const SolvedScene& solved) {
    CheckHydrostaticColumn(scene, solved, kLayeredColumnSurfaceHeight, kLayeredColumnCellWidth);
  });
}

BatchedTolerance BuildTallColumnTolerance() {
  return {
      .max_volume_error_rate = kDefaultSettings.max_volume_error_rate,
      .cell_width = kTallColumnLargestCellWidth,
      .face_density = kEquationDensity,
      .pressure_distance = kTallColumnLargestCellWidth,
      .step_duration = kOnePieceStepDuration,
  };
}

std::uint32_t ComputeTallColumnBlocksInLargestLayer() {
  const std::unique_ptr<EquationScene> scene = BuildTallColumnScene(0);
  EXPECT_NE(scene, nullptr);
  return scene == nullptr ? 1U : CountBlocksInLargestLayer(scene->test_grid.grid);
}

// The open-top box 0.4 x 0.4 x 1.6 m of water to 1.43 m on two size levels (big cells below 0.8 m), solved in one piece
// and in batches: within the tolerance of design 6, the same bytes for the three cuts, and every run holds
// p = rho g (H - z) within the one-piece test's bound.
TEST(SolvePressureInBatches, HydrostaticColumn_WithinToleranceOfOnePiece) {
  const CaseTimer timer("HydrostaticColumn_WithinToleranceOfOnePiece");
  CompareBatchedWithOnePiece(SolveTallColumn, ComputeTallColumnBlocksInLargestLayer(), BuildTallColumnTolerance());
}

// ---- The sealed cube ----

constexpr double kCubeCellWidth = 0.0625;  // m: 32 x 32 x 32 cells, 8 layers of cell blocks.
constexpr double kCarriedPressure = 1e5;  // Pa.
constexpr double kCubePressureTolerance = 1e-4;  // Pa, as in pressure_solve_cases.test.cc.
constexpr double kCubeSpeedTolerance = 1e-5;  // m/s, as in pressure_solve_cases.test.cc.

// The volume-weighted mean of `values` (by cell place) over the equation cells of `scene`.
double
ComputeMeanOverEquations(const EquationScene& scene, const SolvedScene& solved, const std::vector<double>& values) {
  const PressureArrays& arrays = ToPressureArrays(*scene.held.buffers);
  double weighted_sum = 0.0;
  double volume = 0.0;
  for (std::uint64_t equation = 0; equation < solved.discrete_words[0]; ++equation) {
    const CellEquation& cell = arrays.cell_equations.data()[equation];
    weighted_sum += cell.filled_volume * values[cell.cell_index.value];
    volume += cell.filled_volume;
  }
  return weighted_sum / volume;
}

// The sealed cube that carries 1e5 Pa, solved in the layout of `loaded_blocks` blocks (0: one piece). Its analytic
// expectation is that of the one-piece tests: the mean pressure stays the carried 1e5 Pa and the pressure less its mean
// is the linear 0.75 x less its mean, each within 1e-4 Pa, and no face moves faster than 1e-5 m/s.
std::optional<SolvedScene> SolveSealedCube(std::uint32_t loaded_blocks) {
  return SolveBuiltScene(
      BuildSealedCubeScene(CubeLayout::kUniform, kCubeCellWidth, kCarriedPressure, loaded_blocks),
      [](EquationScene& scene, const SolvedScene& solved) {
        const grid::GridTables tables = scene.test_grid.grid.tables(RunOn::kCpu);
        std::vector<double> exact(solved.pressure.size(), 0.0);
        const std::vector<std::uint32_t> cells = ReadEquationCells(scene, solved);
        for (const std::uint32_t place : cells) {
          exact[place] = 0.125 + (0.75 * grid::ComputeCellCenter(tables, grid::CellPlaceIndex{place}).x);
        }
        std::vector<double> kept(solved.pressure.size(), 0.0);
        for (const std::uint32_t place : cells) {
          kept[place] = solved.pressure[place];
        }
        const double solved_mean = ComputeMeanOverEquations(scene, solved, kept);
        const double exact_mean = ComputeMeanOverEquations(scene, solved, exact);
        EXPECT_NEAR(solved_mean, kCarriedPressure, kCubePressureTolerance);
        double largest_error = 0.0;
        for (const std::uint32_t place : cells) {
          largest_error = std::max(largest_error, std::abs((kept[place] - solved_mean) - (exact[place] - exact_mean)));
        }
        EXPECT_LE(largest_error, kCubePressureTolerance);
        const PressureArrays& arrays = ToPressureArrays(*scene.held.buffers);
        for (std::uint64_t index = 0; index < solved.discrete_words[1]; ++index) {
          const std::uint32_t place = arrays.connections.data()[index].face_piece_index.value;
          EXPECT_LE(std::abs(solved.velocity_after_pressure[place]), kCubeSpeedTolerance) << "face place " << place;
        }
        EXPECT_EQ(solved.discrete_words[2], 1U);
        EXPECT_EQ(solved.discrete_words[3], static_cast<std::uint64_t>(BlobClass::kSealed));
      }
  );
}

// The sealed cube of 32 x 32 x 32 cells that carries 1e5 Pa, in one piece and cut into batches of 3, 5 and 7 layers.
TEST(SolvePressureInBatches, SealedCubeCutIntoThree_WithinToleranceAndSameBytesForEveryCut) {
  const CaseTimer timer("SealedCubeCutIntoThree_WithinToleranceAndSameBytesForEveryCut");
  const std::unique_ptr<EquationScene> scene =
      BuildSealedCubeScene(CubeLayout::kUniform, kCubeCellWidth, kCarriedPressure, 0);
  ASSERT_NE(scene, nullptr);
  EXPECT_EQ(scene->test_grid.grid.counts().cell_blocks, 512U);
  CompareBatchedWithOnePiece(
      SolveSealedCube,
      CountBlocksInLargestLayer(scene->test_grid.grid),
      {
          .max_volume_error_rate = kDefaultSettings.max_volume_error_rate,
          .cell_width = kCubeCellWidth,
          .face_density = kCubeDensity,
          .pressure_distance = kCubeCellWidth,
          .step_duration = kCubeStepDuration,
      }
  );
}

// ---- Two blobs, one sealed ----

constexpr std::int32_t kBlobCellsAlongZ = 32;  // 8 layers of cell blocks of 4 cells.

// The two-blob scene lengthened along z, solved in the layout of `loaded_blocks` blocks (0: one piece). Its analytic
// expectation is that of the one-piece test: the chamber's mean pressure is its mean carried pressure, 500 Pa, to 1e-9
// relative, and the water's cells away from the wall hold rho g (height - z) within the velocity bound times rho times
// the water's height over dt.
std::optional<SolvedScene> SolveTwoBlobs(std::uint32_t loaded_blocks) {
  return SolveBuiltScene(
      BuildLongTwoBlobScene(ChamberSide::kHighX, kBlobCellsAlongZ, loaded_blocks),
      [](EquationScene& scene, const SolvedScene& solved) {
        const double height = kBlobCellsAlongZ * kBlobCellWidth;
        const double water_height = 0.75 * height;
        const grid::GridTables tables = scene.test_grid.grid.tables(RunOn::kCpu);
        const PressureArrays& arrays = ToPressureArrays(*scene.held.buffers);
        ASSERT_EQ(solved.discrete_words[2], 2U);
        std::uint32_t sealed_blob = 0xFFFFFFFFU;
        for (std::uint32_t blob = 0; blob < 2; ++blob) {
          if (solved.discrete_words[3 + blob] == static_cast<std::uint64_t>(BlobClass::kSealed)) {
            sealed_blob = blob;
          }
        }
        ASSERT_NE(sealed_blob, 0xFFFFFFFFU);
        const double velocity_bound = kDefaultSettings.max_volume_error_rate * kBlobCellWidth;
        const double water_bound = velocity_bound * kEquationDensity * water_height / kBlobStepDuration;
        double chamber_volume = 0.0;
        double pressure_volume = 0.0;
        double carried_volume = 0.0;
        double largest_water_error = 0.0;
        std::size_t water_count = 0;
        for (std::uint64_t equation = 0; equation < solved.discrete_words[0]; ++equation) {
          const CellEquation& cell = arrays.cell_equations.data()[equation];
          const double pressure = solved.pressure[cell.cell_index.value];
          if (cell.blob_index == sealed_blob) {
            chamber_volume += cell.filled_volume;
            pressure_volume += cell.filled_volume * pressure;
            carried_volume += cell.filled_volume * cell.carried_pressure;
            continue;
          }
          const Vec3 centre = grid::ComputeCellCenter(tables, cell.cell_index);
          if (std::abs(centre.x - kBlobWallX) > 1.5 * kBlobCellWidth) {
            const double hydrostatic_pressure = kEquationDensity * kEquationGravity * (water_height - centre.z);
            largest_water_error = std::max(largest_water_error, std::abs(pressure - hydrostatic_pressure));
            ++water_count;
          }
        }
        EXPECT_NEAR(chamber_volume, 0.4 * 0.4 * height, 1e-12);
        EXPECT_NEAR(carried_volume / chamber_volume, kBlobChamberPressure, 1e-9 * kBlobChamberPressure);
        EXPECT_NEAR(pressure_volume / chamber_volume, kBlobChamberPressure, 1e-9 * kBlobChamberPressure);
        EXPECT_GT(water_count, std::size_t{0});
        EXPECT_LE(largest_water_error, water_bound);
      }
  );
}

// Open water of 2.4 m beside a full closed chamber of 3.2 m, 8 layers of cell blocks.
TEST(SolvePressureInBatches, TwoBlobsOneSealed_WithinTolerance) {
  const CaseTimer timer("TwoBlobsOneSealed_WithinTolerance");
  const std::unique_ptr<EquationScene> scene = BuildLongTwoBlobScene(ChamberSide::kHighX, kBlobCellsAlongZ, 0);
  ASSERT_NE(scene, nullptr);
  const double height = kBlobCellsAlongZ * kBlobCellWidth;
  CompareBatchedWithOnePiece(
      SolveTwoBlobs,
      CountBlocksInLargestLayer(scene->test_grid.grid),
      {
          .max_volume_error_rate = kDefaultSettings.max_volume_error_rate,
          .cell_width = kBlobCellWidth,
          .face_density = kEquationDensity,
          .pressure_distance = kBlobCellWidth,
          .step_duration = kBlobStepDuration,
      }
  );
  EXPECT_DOUBLE_EQ(height, 3.2);
}

// ---- A free solid across batches ----

constexpr double kFreeSolidCellWidth = 0.05;  // m: the cells of BuildHydrostaticColumn.
constexpr std::int32_t kFreeSolidLayerCells = 32;  // Cells on z of the column: 8 layers of cell blocks.

// The scene of the free solid: the hydrostatic column of kFreeSolidLayerCells cells (one block in each layer, so a
// loaded piece of 3, 5 and 7 layers holds a range and its border), the velocity before pressure of the one-piece
// free-solid test (0.05 cos(face place) m/s), and a free solid (BuildTurnedBoxInertia) with 3 pushes on the liquid
// cells at 1/6, 1/2 and 5/6 of the liquid cells in cell place order (the equation index of a cell is the count of
// liquid cells before it), so that they lie in 3 different batches of the cut at 3 layers. The cells of the pushes are
// listed in `push_cells`. Null when a builder failed (an EXPECT failure).
std::unique_ptr<EquationScene>
BuildFreeSolidScene(std::uint32_t loaded_blocks, std::vector<std::uint32_t>& push_cells) {
  auto built = BuildHydrostaticColumn(RunOn::kCpu, kFreeSolidLayerCells, {.max_loaded_blocks = loaded_blocks});
  EXPECT_TRUE(built.has_value());
  if (!built.has_value()) {
    return nullptr;
  }
  std::unique_ptr<EquationScene> scene = std::move(*built);
  const std::size_t face_place_count =
      std::size_t{scene->test_grid.grid.counts().cell_blocks} * grid::kFacePlacesPerBlock;
  for (std::size_t place = 0; place < face_place_count; ++place) {
    scene->arrays.velocity_before_pressure.data()[place] = 0.05 * std::cos(static_cast<double>(place));
  }
  const std::size_t cell_place_count =
      std::size_t{scene->test_grid.grid.counts().cell_blocks} * grid::kCellPlacesPerBlock;
  std::vector<std::uint32_t> liquid_cells;
  for (std::size_t place = 0; place < cell_place_count; ++place) {
    if (scene->geometry.cells->data()[place].content == CellContent::kLiquid) {
      liquid_cells.push_back(static_cast<std::uint32_t>(place));
    }
  }
  EXPECT_GE(liquid_cells.size(), 6U);
  if (liquid_cells.size() < 6U) {
    return nullptr;
  }
  scene->arrays.free_solids.push_back(BuildTurnedBoxInertia());
  push_cells.clear();
  const std::array<std::size_t, 3> chosen = {
      liquid_cells.size() / 6,
      liquid_cells.size() / 2,
      (5 * liquid_cells.size()) / 6,
  };
  for (std::size_t push = 0; push < chosen.size(); ++push) {
    const auto scale = static_cast<double>(push + 1);
    scene->arrays.free_solid_pushes.push_back({
        .solid_index = 0,
        .equation_index = static_cast<std::uint32_t>(chosen[push]),
        .force_per_pressure = {.x = 0.01 * scale, .y = 0.0, .z = 0.02},
        .torque_per_pressure = {.x = 0.0, .y = 0.001 * scale, .z = 0.0},
    });
    push_cells.push_back(liquid_cells[chosen[push]]);
  }
  return scene;
}

// The batches whose range holds a cell of `cells`, in a scene whose buffers are batched.
std::set<std::uint32_t> FindBatchesOfCells(const EquationScene& scene, const std::vector<std::uint32_t>& cells) {
  const SolveBatches* batches = FindSolveBatches(*scene.held.buffers);
  EXPECT_NE(batches, nullptr);
  std::set<std::uint32_t> found;
  if (batches == nullptr) {
    return found;
  }
  for (const std::uint32_t cell : cells) {
    const std::uint32_t block = cell / grid::kCellPlacesPerBlock;
    for (std::uint32_t batch = 0; batch < batches->batch_count(); ++batch) {
      const grid::CellBlockRange range = batches->range(batch);
      if (block >= range.first_block && block < range.first_block + range.block_count) {
        found.insert(batch);
      }
    }
  }
  return found;
}

// The free solid scene solved in the layout of `loaded_blocks` blocks (0: one piece). Its analytic expectation is that
// of the one-piece free-solid test: the solve is accepted after at least one iteration (so its volume error rate is at
// most the limit, 2e-5 1/s), with the 3 pushes in the equations. In the cut at 3 layers (3 blocks, as a layer is one
// block) the 3 pushes lie in 3 batches.
std::optional<SolvedScene> SolveFreeSolid(std::uint32_t loaded_blocks) {
  std::vector<std::uint32_t> push_cells;
  std::unique_ptr<EquationScene> scene = BuildFreeSolidScene(loaded_blocks, push_cells);
  EXPECT_NE(scene, nullptr);
  if (scene == nullptr) {
    return std::nullopt;
  }
  if (loaded_blocks == 3) {
    EXPECT_EQ(FindBatchesOfCells(*scene, push_cells).size(), 3U);
  }
  return SolveBuiltScene(std::move(scene), [](EquationScene& /*scene*/, const SolvedScene& solved) {
    EXPECT_GE(solved.iteration_count, 1);
  });
}

// The column of 8 layers with a free solid whose 3 pushes lie in 3 batches.
TEST(SolvePressureInBatches, FreeSolidAcrossBatches_WithinTolerance) {
  const CaseTimer timer("FreeSolidAcrossBatches_WithinTolerance");
  std::vector<std::uint32_t> push_cells;
  const std::unique_ptr<EquationScene> scene = BuildFreeSolidScene(0, push_cells);
  ASSERT_NE(scene, nullptr);
  const std::uint32_t blocks_in_largest_layer = CountBlocksInLargestLayer(scene->test_grid.grid);
  const std::unique_ptr<EquationScene> cut = [&] {
    std::vector<std::uint32_t> unused;
    return BuildFreeSolidScene(3 * blocks_in_largest_layer, unused);
  }();
  ASSERT_NE(cut, nullptr);
  EXPECT_GE(FindSolveBatches(*cut->held.buffers)->batch_count(), 8U);
  CompareBatchedWithOnePiece(
      SolveFreeSolid,
      blocks_in_largest_layer,
      {
          .max_volume_error_rate = kDefaultSettings.max_volume_error_rate,
          .cell_width = kFreeSolidCellWidth,
          .face_density = kEquationDensity,
          .pressure_distance = kFreeSolidCellWidth,
          .step_duration = kEquationStepDuration,
      }
  );
}

// ---- A scene that fits only in batches ----

// Bytes of the run's own memory (MemoryWhere::kRunOn) that buffers of `sizes` take on the CPU.
std::uint64_t ComputeRunOnBytes(const BufferSizes& sizes) {
  const std::uint64_t block_count = sizes.max_cells / grid::kCellPlacesPerBlock;
  const MemoryCounts counts = {
      .cell_blocks = block_count,
      .cell_places = block_count * grid::kCellPlacesPerBlock,
      .face_places = block_count * grid::kFacePlacesPerBlock,
      .corner_places = block_count * grid::kCornerPlacesPerBlock,
      .particles = 0,
  };
  return ComputeRunMemoryBytes(BuildPressureMemoryEstimate(sizes, RunOn::kCpu), counts, MemoryWhere::kRunOn);
}

// The layered column (32 layers of cell blocks) with a budget B of half the bytes that the one-piece layout takes in
// the run's memory: the layout of 3 layers takes fewer than B, so the scene fits in batches only, and solved in that
// layout it is within the tolerance of the solve in one piece and holds its analytic pressure (the check of
// SolveLayeredColumn). The tall column of the hydrostatic test has about 9 layers, so a loaded piece of 3 layers is a
// third of it, and the state and geometry that stay whole on the processor are another third of the one-piece bytes:
// only a scene of many layers fits a half.
TEST(SolvePressureInBatches, FitsOnlyInBatches) {
  const CaseTimer timer("FitsOnlyInBatches");
  const std::unique_ptr<EquationScene> scene = BuildLayeredColumnScene(0);
  ASSERT_NE(scene, nullptr);
  const std::uint32_t block_count = scene->test_grid.grid.counts().cell_blocks;
  EXPECT_EQ(block_count, 32U);
  const std::uint32_t blocks_in_largest_layer = CountBlocksInLargestLayer(scene->test_grid.grid);
  const std::uint64_t one_piece_bytes = ComputeRunOnBytes(BuildLiquidSceneSizes(block_count, 1, 0));
  const std::uint64_t budget = one_piece_bytes / 2;
  const std::uint64_t batched_bytes =
      ComputeRunOnBytes(BuildLiquidSceneSizes(block_count, 1, 3 * blocks_in_largest_layer));
  std::cout << "[ BYTES ] one piece " << one_piece_bytes << ", budget " << budget << ", batched at 3 layers "
            << batched_bytes << "\n";
  EXPECT_GT(one_piece_bytes, budget);
  EXPECT_LT(batched_bytes, budget);
  const std::optional<SolvedScene> one_piece = SolveLayeredColumn(0);
  const std::optional<SolvedScene> batched = SolveLayeredColumn(3 * blocks_in_largest_layer);
  ASSERT_TRUE(one_piece.has_value());
  ASSERT_TRUE(batched.has_value());
  EXPECT_EQ(batched->discrete_words, one_piece->discrete_words);
  const BatchedTolerance tolerance = {
      .max_volume_error_rate = kDefaultSettings.max_volume_error_rate,
      .cell_width = kLayeredColumnCellWidth,
      .face_density = kEquationDensity,
      .pressure_distance = kLayeredColumnCellWidth,
      .step_duration = kOnePieceStepDuration,
  };
  const double velocity_bound = 2.0 * tolerance.max_volume_error_rate * tolerance.cell_width;
  const double pressure_bound = ComputePressureBound(tolerance);
  for (std::size_t place = 0; place < batched->velocity_after_pressure.size(); ++place) {
    EXPECT_NEAR(batched->velocity_after_pressure[place], one_piece->velocity_after_pressure[place], velocity_bound);
  }
  for (std::size_t place = 0; place < batched->pressure.size(); ++place) {
    EXPECT_NEAR(batched->pressure[place], one_piece->pressure[place], pressure_bound);
  }
}

// ---- A repeat ----

std::vector<std::uint64_t> ToWords(const SolvedScene& solved) {
  std::vector<std::uint64_t> words = solved.discrete_words;
  for (const std::vector<double>* values : {
           &solved.pressure,
           &solved.velocity_after_pressure,
           &solved.material_velocity_after_pressure,
           &solved.sealed_gas_pressure,
       }) {
    for (const double value : *values) {
      words.push_back(std::bit_cast<std::uint64_t>(value));
    }
  }
  words.push_back(static_cast<std::uint64_t>(solved.iteration_count));
  return words;
}

// The tall column in the layout of 3 layers, run twice: the same bytes.
TEST(SolvePressureInBatches, RepeatRun_IdenticalBytes) {
  const CaseTimer timer("RepeatRun_IdenticalBytes");
  const std::uint32_t loaded_blocks = 3 * ComputeTallColumnBlocksInLargestLayer();
  const std::optional<SolvedScene> first = SolveTallColumn(loaded_blocks);
  const std::optional<SolvedScene> second = SolveTallColumn(loaded_blocks);
  ASSERT_TRUE(first.has_value());
  ASSERT_TRUE(second.has_value());
  EXPECT_TRUE(ToWords(*first) == ToWords(*second));
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::pressure
