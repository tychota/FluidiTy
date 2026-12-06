// Test-only: the scenes of FindAirPockets that its unit test, its every-thread-order test, its GPU test and its no-GPU
// test share.
//
// Purpose: give every test of FindAirPockets the same scenes of air and liquid, built on the CPU, with a twin on the
// GPU
//   that holds the same values.
//
// Idea: a scene is a box grid whose cells hold air inside some boxes of cells and liquid outside, the geometry of that
//   try (every face piece is open all over, and has air in its open part when the cells it touches hold air), the sky
//   marks, the tracked gas, the buffers of the call and two sets of try copies (the pocket of each cell and the pocket
//   storage), so a test can run a second step with the first one's pockets as its history. The geometry is always
//   written on the CPU. The GPU twin of a scene builds the same grid on the GPU and copies every array to it, so both
//   processors read the same values. A case names a scene and what a step does to it, as data, so the tests that loop
//   over cases agree on them.
//   Example: the case "ClosedBubble" is a box of 8 x 8 x 8 cells of 0.05 m, liquid everywhere except the cube of
//   3 x 3 x 3 cells of air at cells 2..4: one enclosed pocket of 27 cells.
//
// Words:
//   case   the choices that make a scene: the grid, the air, the gas and the sky marks
//   scene  the grid, the arrays and the buffers of one case on one processor
//   twin   the GPU copy of a CPU scene
// Owns:    kAirCellWidth, kAirCellVolume, kAirAtmosphere, kAirHeatRatio, kAirLightestDensity, kAirStepDuration,
//          kAirStepTry, CellBox, AirCells, TryCopies, AirScene, BuildAirScene, BuildAirSceneOnGrid, ToCellPlace,
//          WriteGeometry, ApplySkyMarkOnTop, ApplyTrackedGas, BuildInputs, BuildOutputs, FindInScene,
//          BuildAirPocketCall, AirStepSpec, AirCase, BuildAirCases, BuildFailingAirCases, BuildAirCaseScene, ApplyStep,
//          ToCopiesOfStep, AirGpuScene, BuildAirGpuScene, ApplySceneToGpuScene, FindInGpuScene, ToFieldWords
//          (AirPocket), WritePocketOfCell, ReadPocketOfCells
// Uses:    CPU-only guard (base/cpu_only.h), RunOn, TestGrid, SnapshotArrays, PressureBuffersHeld
//          (pressure/testing/pressure_scenes.h), AirPocketInputs, AirPocketArrays, AirPockets, AirPocket
//          (pressure/air_pockets.h), AirPocketCall (pressure/air_pockets_steps.h), GeometrySnapshot
//          (pressure/geometry_snapshot.h), CellCoord, CellValues, FaceValues (grid/grid_ids.h, grid/grid_values.h),
//          PressureFailure
// Implementation uses: BuildBoxGrid, BuildEmptySnapshot, BuildHeldPressureBuffers (pressure/testing/pressure_scenes.h),
//          FindAirPockets (pressure/air_pockets.h)
// Used by: the tests of FindAirPockets (the library fluidity_pressure_test_support), never the library itself
// Read:    docs/method-paper/fluidity-method.typ <sec-air-pockets>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "fluidity/base/run_memory.h"
#include "fluidity/base/run_on.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/pressure/air_pockets.h"
#include "fluidity/pressure/air_pockets_steps.h"
#include "fluidity/pressure/geometry_snapshot.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {

inline constexpr double kAirCellWidth = 0.05;  // m: the cells of every scene.
inline constexpr double kAirCellVolume = kAirCellWidth * kAirCellWidth * kAirCellWidth;  // m3.
inline constexpr double kAirAtmosphere = 101325.0;  // Pa, absolute.
inline constexpr double kAirHeatRatio = 1.4;  // No unit.
inline constexpr double kAirLightestDensity = 1000.0;  // kg/m3, water.
inline constexpr double kAirStepDuration = 1e-3;  // s, below the limit of every pocket of the scenes.
inline constexpr std::uint64_t kAirStepTry = 7;  // The step_try of the geometry of every scene.

// A block of cells by coordinate, ends included: the cells with x_low <= x <= x_high and so on.
struct CellBox {
  int x_low = 0;
  int x_high = 0;
  int y_low = 0;
  int y_high = 0;
  int z_low = 0;
  int z_high = 0;
};

// The cells that hold air. A cell outside every box holds liquid.
using AirCells = std::vector<CellBox>;

// What a call of FindAirPockets writes: the pocket of each cell and the pockets.
struct TryCopies {
  grid::CellValues<std::uint32_t> pocket_of_cell;
  std::vector<AirPocket> pocket_storage;
};

// The grid with its geometry, the sky marks, the tracked gas, the buffers and the memory they live in, on the CPU.
struct AirScene {
  grid::TestGrid test_grid;
  std::unique_ptr<RunMemory> run_memory;  // Declared before the values that are pieces of it.
  SnapshotArrays snapshot_arrays;
  grid::FaceValues<std::uint8_t> grid_edge_is_open_to_sky;
  grid::CellValues<std::uint8_t> holds_tracked_gas;
  TryCopies first_copies;
  TryCopies second_copies;
  PressureBuffersHeld held;
  grid::CellCoord cell_count{.x = 8, .y = 8, .z = 8};  // The cells of the box grid.
  bool has_gas = false;  // Whether the inputs give holds_tracked_gas.
  AirPocketSettings settings;
  double lightest_density = kAirLightestDensity;
};

// Builds a scene on the CPU: a box grid of `cell_count` cells of kAirCellWidth, with liquid everywhere, no sky mark, no
// gas, and room for `pocket_storage_size` pockets in each set of try copies and in the buffers. Null when a builder
// failed (the test fails).
std::unique_ptr<AirScene>
BuildAirScene(grid::CellCoord cell_count = {.x = 8, .y = 8, .z = 8}, std::size_t pocket_storage_size = 8);

// Builds a scene as BuildAirScene does, on a CPU grid the caller built (for instance of two size levels), with
// `cell_count` as the scene's cell_count field. Null when a builder failed (the test fails).
std::unique_ptr<AirScene>
BuildAirSceneOnGrid(grid::TestGrid test_grid, grid::CellCoord cell_count, std::size_t pocket_storage_size = 8);

// The place of the cell at `coord`.
std::uint32_t ToCellPlace(const AirScene& scene, grid::CellCoord coord);

// Writes the geometry of the scene: a cell of a box holds air (centre in air, no liquid), every other cell holds
// liquid. A face piece is open all over; its air_open_area is its area when every cell it touches holds air.
void WriteGeometry(AirScene& scene, const AirCells& air_cells);

// Marks the face pieces on the high z side of the grid as open to the sky: the open top of the domain.
void ApplySkyMarkOnTop(AirScene& scene);

// Marks the cell at `coord` as holding tracked gas.
void ApplyTrackedGas(AirScene& scene, grid::CellCoord coord);

// The inputs of a call on the scene, with `committed` as the history (null: a first step).
AirPocketInputs BuildInputs(const AirScene& scene, const AirPockets* committed);

// The outputs of a call: the try copies.
AirPocketArrays BuildOutputs(TryCopies& copies);

// FindAirPockets on the scene, writing to `copies`.
std::expected<AirPockets, PressureFailure>
FindInScene(AirScene& scene, TryCopies& copies, const AirPockets* committed = nullptr);

// The call of the per-item steps over a CPU scene: its arrays are the scene's own, read only.
AirPocketCall BuildAirPocketCall(const AirScene& scene);

// What one step of a case does to the scene: the air that its geometry holds, the sky mark and the tracked gas.
struct AirStepSpec {
  AirCells air_cells;
  bool has_sky_on_top = false;
  std::vector<grid::CellCoord> tracked_gas_cells;
  // Cells whose air_volume is NaN after the geometry is written: every pocket that holds one has a volume that is not
  // finite.
  std::vector<grid::CellCoord> not_finite_volume_cells;
  // Before the step, the committed pocket of the cell {2, 2, 2} is set to 1,000, an index that no committed pocket has,
  // so the history is corrupt and the step fails with kBadInput at that cell.
  bool has_corrupt_history = false;
  // The air_volume of each air cell is kAirCellVolume x (1 - k x 2^-24), k from 0 to 1,020 by the cell's place, so no
  // two neighbouring cells hold the same volume and a sum of them gives other bits when it adds in another order.
  bool has_unequal_air_volumes = false;
};

struct AirGpuScene;

// The choices of one scene: the grid and the steps. Every step after the first has the pockets of the step before as
// its history.
struct AirCase {
  std::string name;
  grid::CellCoord cell_count{.x = 8, .y = 8, .z = 8};
  std::size_t pocket_storage_size = 8;
  double step_duration = kAirStepDuration;  // s, the step_duration of the geometry.
  std::vector<AirStepSpec> steps;  // At least one.
  // The case has a pocket whose cells lie in more than one thread block of a launch over the cell places (256 threads
  // each): a test requires it, so a numbering that kept the pockets of one thread block gives other indexes.
  bool has_pocket_in_several_thread_blocks = false;
  // The case has more pockets than one thread block of a launch over the pockets holds (256).
  bool has_many_pockets = false;
};

// The cases whose calls succeed: the bubbles of the unit test (enclosed, vented, unknown frontier, two pockets, a
// bubble that splits, two that merge, tracked gas that goes to a vent), a column of air through 16 layers of cell
// blocks, a comb of air that touches 16 of the 64 cell blocks of its grid, a grid of 2,048 pockets of one cell each,
// and bubbles that split and merge with unequal cell volumes.
std::vector<AirCase> BuildAirCases();

// The cases whose call fails: tracked gas that reaches an unknown frontier, a step longer than a pocket's limit, more
// pockets than the storage holds.
std::vector<AirCase> BuildFailingAirCases();

// Builds the CPU scene of a case: the grid, the buffers and the step duration. No step is applied yet.
std::unique_ptr<AirScene> BuildAirCaseScene(const AirCase& air_case);

// Applies a step to the scene: its geometry, its sky mark (or none) and its tracked gas (or none).
void ApplyStep(AirScene& scene, const AirStepSpec& step);

// The try copies that step number `step` of a case writes: the first copies for an even step, the second for an odd
// one, so a step never overwrites the pockets that the step before it left as history.
TryCopies& ToCopiesOfStep(AirScene& scene, std::size_t step);
TryCopies& ToCopiesOfStep(AirGpuScene& gpu_scene, std::size_t step);

// The GPU twin of a scene: the same grid built on the GPU, the arrays copied to it, buffers on the GPU, and its own
// try copies. Held through a pointer, since the arrays point into each other and must not move.
struct AirGpuScene {
  explicit AirGpuScene(grid::TestGrid moved_test_grid) : test_grid(std::move(moved_test_grid)) {
  }

  struct Arrays {
    grid::CellValues<CellGeometry> cells;
    grid::FaceValues<FacePieceGeometry> face_pieces;
    std::uint64_t arrays_step_try = 0;  // The kept mark, a CPU value.
  };

  grid::TestGrid test_grid;  // The grid built on the GPU.
  std::unique_ptr<RunMemory> run_memory;  // The GPU memory of the arrays below.
  std::unique_ptr<Arrays> arrays;
  GeometrySnapshot snapshot;
  grid::FaceValues<std::uint8_t> grid_edge_is_open_to_sky;
  grid::CellValues<std::uint8_t> holds_tracked_gas;
  TryCopies first_copies;
  TryCopies second_copies;
  PressureBuffersHeld held;
  bool has_gas = false;
  AirPocketSettings settings;
  double lightest_density = kAirLightestDensity;
};

// Builds the GPU twin of `scene`: copies the geometry, the sky marks and the tracked gas.
// Fails: kRunOnCallFailed (a GPU without a GPU, from the grid, the memory or the buffers); the failure of the grid, the
//   arrays or the buffers, mapped to a PressureFailure.
std::expected<std::unique_ptr<AirGpuScene>, PressureFailure> BuildAirGpuScene(const AirScene& scene);

// Copies the geometry, the sky marks and the tracked gas of `scene` to its twin again, after a test changed the scene
// (a second step).
std::expected<void, PressureFailure> ApplySceneToGpuScene(const AirScene& scene, AirGpuScene& gpu_scene);

// FindAirPockets on the twin, writing to `copies`.
std::expected<AirPockets, PressureFailure>
FindInGpuScene(AirGpuScene& gpu_scene, TryCopies& copies, const AirPockets* committed = nullptr);

// The field words of a pocket: the bytes of each field in declaration order, as 64-bit words (a double is its bit
// pattern; the class and the flag are their values widened; the cell place is its value).
std::vector<std::uint64_t> ToFieldWords(const AirPocket& pocket);

// Sets the pocket of the cell place `cell_place` in `copies` (the history of the next step) to `pocket`, from either
// processor. Fails as the write of a grid value.
std::expected<void, PressureFailure>
WritePocketOfCell(TryCopies& copies, std::uint32_t cell_place, std::uint32_t pocket);

// The pocket of every cell place of `values`, copied to the CPU from either processor. Fails as the read of a grid
// value.
std::expected<std::vector<std::uint32_t>, PressureFailure>
ReadPocketOfCells(const grid::CellValues<std::uint32_t>& values, std::size_t cell_place_count);

}  // namespace fluidity::pressure
