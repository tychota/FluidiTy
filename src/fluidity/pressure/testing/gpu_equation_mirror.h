// A scene of the pressure equations copied to the GPU, for the tests that run a piece of the pressure solve on both
// processors.
//
// Purpose: give the GPU tests of the solve pieces the equations of a CPU scene on a GPU grid, and plain helpers that
//   copy values to and from GPU arrays of that grid, so each piece can be run on the CPU and on the GPU and compared.
//
// Idea: a scene is built on the CPU (the hydrostatic column, the mixed-size scene, the box scenes). Its twin on the GPU
//   is the same grid built with the GPU as processor and every input array copied to a GPU array, so the build of the
//   equations on the GPU reads the same numbers. It copies the geometry, the velocity before pressure, the density, the
//   stiffness, the carried pressure, the added volume rate, the array of the air pockets of each cell (the list of
//   pockets stays CPU memory, as the build reads it there), the two gas arrays whenever they are given, with or
//   without pockets, the list of material boundaries, the array of the sealed gas blob of each cell and the gas
//   pressure above the background. The lists of blocking-material faces and of sealed gas blobs are CPU memory on the
//   GPU too, so the mirror keeps its own copies of them, and its buffers are built with room for them. The free solids,
//   their pushes and their motion pass through from the CPU inputs as CPU arrays, as the build reads them there; the
//   buffers keep BuildSizesForBlocks' room for them (3 free solids, 64 pushes) unless the caller asks for more
//   (GpuMirrorFreeSolidRoom).
//   Example: BuildGpuEquationMirror(BuildGpuBoxGrid(...), scene.inputs()) gives a mirror whose inputs build the same
//   equations on the GPU as scene.inputs() builds on the CPU.
//
// Owns:    GpuEquationMirror, GpuMirrorFreeSolidRoom, BuildGpuMirrorSizes, BuildGpuEquationMirror, BuildGpuCellValues,
//          BuildGpuFaceValues, ReadGpuValues
// Uses:    CPU-only guard (base/cpu_only.h), TestGrid (grid/testing/grid_support.h), EquationInputs
//          (pressure/pressure_equations.h), PressureBuffersHeld (pressure/testing/pressure_scenes.h), RunMemory
//          (base/run_memory.h), CellValues, FaceValues (grid/grid_values.h), WriteBuffer, ReadBuffer (base/buffer.h)
// Used by: the GPU tests of the solve pieces, never the library itself
// Read:    docs/method-paper/fluidity-method.typ <sec-pressure>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/run_memory.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/pressure/air_pockets.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {

// The arrays that a test of a piece makes on the GPU grid: enough room for this many arrays of one value for each face
// place (a cell array takes the same room).
inline constexpr std::size_t kGpuMirrorWorkArrayCount = 48;

// The room for free solids that a mirror's GPU buffers keep. A count of 0 keeps the room of BuildSizesForBlocks (3 free
// solids, 64 pushes), which every pressure test's mirror uses; a scene with more, such as a cube 8 cells across (384
// pushes), asks for its own counts.
struct GpuMirrorFreeSolidRoom {
  std::uint32_t max_free_solids = 0;
  std::uint32_t max_free_solid_pushes = 0;
};

// The sizes BuildGpuEquationMirror builds its GPU buffers with, for `block_count` cell blocks: BuildSizesForBlocks,
// with room for exactly the blocking-material faces and sealed gas blobs of `cpu_inputs`, and the counts of
// `free_solid_room` that are not 0 in place of its free solid room. A pure function, so a CPU test can check the room
// of a GPU run's mirror without a GPU.
BufferSizes BuildGpuMirrorSizes(
    std::uint32_t block_count,
    const EquationInputs& cpu_inputs,
    GpuMirrorFreeSolidRoom free_solid_room
);

// A scene copied to the GPU: the grid, the arrays of the inputs and the buffers, on the GPU.
struct GpuEquationMirror {
  explicit GpuEquationMirror(grid::TestGrid moved_test_grid) : test_grid(std::move(moved_test_grid)) {
  }

  grid::TestGrid test_grid;
  std::unique_ptr<RunMemory> run_memory;  // Declared before the arrays that are pieces of it.
  grid::CellValues<CellGeometry> cells;
  grid::FaceValues<FacePieceGeometry> face_pieces;
  grid::FaceValues<double> velocity_before_pressure;
  grid::CellValues<double> mixture_density;
  grid::CellValues<double> bulk_stiffness;
  grid::CellValues<double> carried_pressure;
  grid::CellValues<double> added_volume_rate;
  grid::CellValues<std::uint32_t> pocket_of_cell;  // Copy of the scene's pocket array; unfilled without pockets.
  // Copies of the scene's gas arrays; unfilled when the scene gives none (the inputs then stay null).
  grid::CellValues<double> gas_pressure_above_atmosphere;
  grid::CellValues<std::uint8_t> holds_tracked_gas;
  std::vector<AirPocket> pockets;  // CPU memory: the build reads the list of pockets on the CPU.
  AirPockets air_pockets;  // Views of `pockets` and `pocket_of_cell`.
  Buffer<MaterialBoundary> boundary_list;  // The scene's material boundaries on the GPU; empty without boundaries.
  // Copies of the scene's sealed gas arrays; unfilled when the scene gives none (the inputs then stay null).
  grid::CellValues<std::uint32_t> sealed_gas_blob_of_cell;
  grid::CellValues<double> gas_pressure_above_background;
  std::vector<BlockingMaterialFace> material_faces;  // CPU memory: the build reads the list on the CPU.
  std::vector<SealedGasBlob> sealed_gas_blobs;  // CPU memory.
  std::unique_ptr<RunMemory> work_memory;  // The arrays of a test: BuildGpuCellValues and BuildGpuFaceValues take them.
  PressureBuffersHeld held;  // The buffers of the GPU, built for the grid's blocks.
  std::uint64_t arrays_step_try = 0;  // The kept mark, a CPU value.
  EquationInputs inputs;  // Over the GPU arrays above.
  std::uint32_t block_count = 0;
};

// Copies the inputs `cpu_inputs` of a scene on the CPU to a mirror over `gpu_grid`, which the same grid builder made
// with the GPU as processor: the geometry, the arrays of the inputs, the air pockets when
// `cpu_inputs.air_pockets` is not null, the gas arrays when they are given, and the list of material boundaries when it
// is not empty. Null when a copy failed (a gtest failure is recorded, as the caller's expectations cannot see the
// reason). `work_array_count` is the number of arrays of a test (BuildGpuCellValues and BuildGpuFaceValues) that the
// mirror has room for, each as big as one array of a value for each face place; a scene too big for
// kGpuMirrorWorkArrayCount of them asks for fewer. The buffers have the sizes of BuildGpuMirrorSizes with
// `free_solid_room`; the default keeps BuildSizesForBlocks' free solid room.
std::unique_ptr<GpuEquationMirror> BuildGpuEquationMirror(
    grid::TestGrid gpu_grid,
    const EquationInputs& cpu_inputs,
    std::size_t work_array_count = kGpuMirrorWorkArrayCount,
    GpuMirrorFreeSolidRoom free_solid_room = {}
);

// Builds a GPU array over the mirror's grid with the values `values` (one for each cell place), or none when the room
// or a copy failed.
template <typename Value>
std::optional<grid::CellValues<Value>> BuildGpuCellValues(GpuEquationMirror& mirror, const std::vector<Value>& values) {
  std::expected<grid::CellValues<Value>, grid::GridFailure> built =
      grid::BuildCellValues<Value>(mirror.test_grid.grid, *mirror.work_memory);
  if (!built.has_value()) {
    return std::nullopt;
  }
  if (!WriteBuffer<Value>(std::span<const Value>(values), built->buffer()).has_value()) {
    return std::nullopt;
  }
  return std::move(*built);
}

// Builds a GPU array over the mirror's grid with the values `values` (one for each face place), or none.
template <typename Value>
std::optional<grid::FaceValues<Value>> BuildGpuFaceValues(GpuEquationMirror& mirror, const std::vector<Value>& values) {
  std::expected<grid::FaceValues<Value>, grid::GridFailure> built =
      grid::BuildFaceValues<Value>(mirror.test_grid.grid, *mirror.work_memory);
  if (!built.has_value()) {
    return std::nullopt;
  }
  if (!WriteBuffer<Value>(std::span<const Value>(values), built->buffer()).has_value()) {
    return std::nullopt;
  }
  return std::move(*built);
}

// Reads `count` values of a GPU array of the grid (cell or face values) to the CPU. Empty when the read failed.
template <typename Values>
auto ReadGpuValues(const Values& values, std::size_t count) {
  using Value = std::remove_cvref_t<decltype(*values.data())>;
  std::vector<Value> on_cpu(count);
  if (count > 0 && !ReadBuffer<Value>(values.buffer(), std::span<Value>(on_cpu)).has_value()) {
    on_cpu.clear();
  }
  return on_cpu;
}

}  // namespace fluidity::pressure
