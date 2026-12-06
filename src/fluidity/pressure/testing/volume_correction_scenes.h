// Test-only: the scenes of ComputeVolumeCorrectionRate that its unit test, its every-thread-order test, its GPU test
// and its no-GPU test share.
//
// Purpose: give every test of ComputeVolumeCorrectionRate the same scenes of liquid, air and solid cells, built on the
//   CPU, with a twin on the GPU that holds the same values.
//
// Idea: a scene is a box grid whose cells hold liquid inside some boxes of cells, air inside others and solid
//   everywhere else, the geometry of that try (every face piece is open all over, except that the pieces at the grid's
//   edge are open only when the case says so), the sensed and target volume ratios, a starting added volume rate and
//   the buffers of the call. A liquid box that touches an air box or an open edge has an air end; one that is closed in
//   by solid cells and closed edges is a sealed blob. The geometry is always written on the CPU. The GPU twin of a
//   scene builds the same grid on the GPU and copies every array to it, so both processors read the same values. A
//   case names a scene as data, so the tests that loop over cases agree on them.
//   Example: the case "SealedBox" is a box of 4 x 4 x 4 cells of 0.1 m, all liquid, with closed edges: one sealed blob
//   of 64 cells.
//
// Words:
//   case   the choices that make a scene: the grid, the cells' contents and the ratios
//   scene  the grid, the arrays and the buffers of one case on one processor
//   twin   the GPU copy of a CPU scene
// Owns:    kVolumeCellWidth, kVolumeCellVolume, kVolumeStepDuration, kVolumeStepTry, VolumeRatios, VolumeCase,
//          BuildVolumeCases, BuildFailingVolumeCases, VolumeScene, BuildVolumeScene, ToVolumeCellPlace,
//          ApplyStartingRates, ComputeVolumeRatesInScene, ReadAddedRates, BuildVolumeCall, VolumeGpuScene,
//          BuildVolumeGpuScene, ComputeVolumeRatesInGpuScene, ReadAddedRates (the twin)
// Uses:    CPU-only guard (base/cpu_only.h), RunOn, TestGrid, SnapshotArrays, PressureBuffersHeld
//          (pressure/testing/pressure_scenes.h), CellBox (pressure/testing/air_pockets_scenes.h),
//          VolumeCorrectionSettings (pressure/volume_correction.h), VolumeCorrectionCall
//          (pressure/volume_correction_steps.h), GeometrySnapshot (pressure/geometry_snapshot.h), CellCoord, CellValues
//          (grid/grid_ids.h, grid/grid_values.h), PressureFailure
// Implementation uses: BuildBoxGrid, BuildEmptySnapshot, BuildHeldPressureBuffers (pressure/testing/pressure_scenes.h),
//          ComputeVolumeCorrectionRate (pressure/volume_correction.h)
// Used by: the tests of ComputeVolumeCorrectionRate (fluidity_pressure_test_support), never the library itself
// Read:    docs/method-paper/fluidity-method.typ <sec-pressure>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "fluidity/base/run_memory.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/pressure/geometry_snapshot.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/testing/air_pockets_scenes.h"
#include "fluidity/pressure/testing/pressure_scenes.h"
#include "fluidity/pressure/volume_correction.h"
#include "fluidity/pressure/volume_correction_steps.h"

namespace fluidity::pressure {

inline constexpr double kVolumeCellWidth = 0.1;  // m: the cells of every scene.
inline constexpr double kVolumeCellVolume = kVolumeCellWidth * kVolumeCellWidth * kVolumeCellWidth;  // m3.
inline constexpr double kVolumeStepDuration = 1e-3;  // s: the step_duration of the geometry of every scene.
inline constexpr std::uint64_t kVolumeStepTry = 5;  // The step_try of the geometry of every scene.

// How the sensed and target ratios of a case are written.
enum class VolumeRatios : std::uint8_t {
  // Target 1 everywhere; sensed 1.01 in the cells whose z coordinate is below 2 (below 0.2 m), 1 above.
  kTwoLayers,
  // Sensed 1 + (k - 510) x 2e-5 with k = place x 37 mod 1,021, target 1 + (place x 11 mod 7) x 1e-3: no two
  // neighbouring cells have the same rate, so a sum of them gives other bits when it adds in another order.
  kVaried,
};

// The choices of one scene.
struct VolumeCase {
  std::string name;
  grid::CellCoord cell_count{.x = 4, .y = 4, .z = 4};  // The cells of the box grid.
  std::vector<CellBox> liquid_boxes;  // The cells that hold liquid. Every cell in no box of either list is solid.
  std::vector<CellBox> air_boxes;  // The cells that hold air.
  bool has_open_edges = false;  // Whether the face pieces at the grid's edge have open area (an air end), else none.
  VolumeRatios ratios = VolumeRatios::kVaried;
  VolumeCorrectionSettings settings{.correction_duration = 0.5, .max_rate = 10.0};
  // Cells whose sensed volume ratio is NaN: the call fails with kBadInput at the lowest of them.
  std::vector<grid::CellCoord> not_finite_sensed_cells;
  // Cells whose starting added volume rate is NaN: the call fails with kNotFinite at the lowest of them.
  std::vector<grid::CellCoord> not_finite_added_cells;
};

// The cases whose call succeeds: one cell beside air, a closed box (sealed), the same box with a rate limit that
// clamps its cells, a column of eight cell blocks (one sealed blob of eight runs), two sealed boxes, a sealed box
// beside an open one, and an open box.
std::vector<VolumeCase> BuildVolumeCases();

// The cases whose call fails: sensed ratios that are NaN, starting rates that are NaN.
std::vector<VolumeCase> BuildFailingVolumeCases();

// The grid with its geometry, the ratios, the rates and the buffers of a case, on the CPU. Held through a pointer,
// since the arrays point into each other and must not move.
struct VolumeScene {
  grid::TestGrid test_grid;
  std::unique_ptr<RunMemory> run_memory;  // Declared before the values that are pieces of it.
  SnapshotArrays snapshot_arrays;
  grid::CellValues<double> sensed_volume_ratio;
  grid::CellValues<double> target_volume_ratio;
  grid::CellValues<double> added_volume_rate;
  PressureBuffersHeld held;
  VolumeCorrectionSettings settings;
  grid::CellCoord cell_count{.x = 4, .y = 4, .z = 4};
  std::vector<double> starting_added_volume_rate;  // m3/s, by cell place: what ApplyStartingRates writes.
};

// Builds the CPU scene of a case. Null when a builder failed (the test fails). The added volume rate holds the starting
// rates.
std::unique_ptr<VolumeScene> BuildVolumeScene(const VolumeCase& volume_case);

// The place of the cell at `coord`.
std::uint32_t ToVolumeCellPlace(const VolumeScene& scene, grid::CellCoord coord);

// Writes the starting added volume rate of the scene to its array: the same bits before every call.
void ApplyStartingRates(VolumeScene& scene);

// ComputeVolumeCorrectionRate on the scene.
std::expected<void, PressureFailure> ComputeVolumeRatesInScene(VolumeScene& scene);

// The added volume rate of every cell place of the scene, copied to the CPU. Fails as the read of a grid value.
std::expected<std::vector<double>, PressureFailure> ReadAddedRates(const VolumeScene& scene);

// The call of the per-item steps over a CPU scene: its arrays are the scene's own, read only.
VolumeCorrectionCall BuildVolumeCall(const VolumeScene& scene);

// The GPU twin of a scene: the same grid built on the GPU, the arrays copied to it, and buffers on the GPU. Held
// through a pointer, since the arrays point into each other and must not move.
struct VolumeGpuScene {
  explicit VolumeGpuScene(grid::TestGrid moved_test_grid) : test_grid(std::move(moved_test_grid)) {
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
  grid::CellValues<double> sensed_volume_ratio;
  grid::CellValues<double> target_volume_ratio;
  grid::CellValues<double> added_volume_rate;
  PressureBuffersHeld held;
  VolumeCorrectionSettings settings;
  std::vector<double> starting_added_volume_rate;  // m3/s, by cell place.
};

// Builds the GPU twin of `scene`: copies the geometry, the ratios and the starting rates.
// Fails: kRunOnCallFailed (a GPU without a GPU, from the grid, the memory or the buffers); the failure of the grid, the
//   arrays or the buffers, mapped to a PressureFailure.
std::expected<std::unique_ptr<VolumeGpuScene>, PressureFailure> BuildVolumeGpuScene(const VolumeScene& scene);

// Writes the starting added volume rate of the twin to its array.
std::expected<void, PressureFailure> ApplyStartingRates(VolumeGpuScene& gpu_scene);

// ComputeVolumeCorrectionRate on the twin.
std::expected<void, PressureFailure> ComputeVolumeRatesInGpuScene(VolumeGpuScene& gpu_scene);

// The added volume rate of every cell place of the twin, copied to the CPU.
std::expected<std::vector<double>, PressureFailure> ReadAddedRates(const VolumeGpuScene& gpu_scene);

}  // namespace fluidity::pressure
