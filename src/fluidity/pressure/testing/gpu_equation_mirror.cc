#include "fluidity/pressure/testing/gpu_equation_mirror.h"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <span>
#include <type_traits>
#include <utility>

#include "fluidity/base/buffer.h"
#include "fluidity/base/memory_count.h"
#include "fluidity/base/run_memory.h"
#include "fluidity/base/run_on.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/pressure/air_pockets.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/testing/box_scenes.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

constexpr std::size_t kCellPlacesPerBlock = grid::kCellPlacesPerBlock;
constexpr std::size_t kFacePlacesPerBlock = grid::kFacePlacesPerBlock;

// Copies `place_count` values of an array on the CPU to the array of the GPU. False when the copy failed.
template <typename Values>
bool CopyToGpu(const Values& on_cpu, Values& on_gpu, std::size_t place_count) {
  using Value = std::remove_cvref_t<decltype(*on_cpu.data())>;
  return WriteBuffer<Value>(std::span<const Value>(on_cpu.data(), place_count), on_gpu.buffer()).has_value();
}

}  // namespace

BufferSizes BuildGpuMirrorSizes(
    std::uint32_t block_count,
    const EquationInputs& cpu_inputs,
    GpuMirrorFreeSolidRoom free_solid_room
) {
  BufferSizes sizes = BuildSizesForBlocks(block_count);
  sizes.max_blocking_material_faces = static_cast<std::uint32_t>(cpu_inputs.blocking_material_faces.size());
  sizes.max_sealed_gas_blobs = static_cast<std::uint32_t>(cpu_inputs.sealed_gas_blobs.size());
  if (free_solid_room.max_free_solids > 0) {
    sizes.max_free_solids = free_solid_room.max_free_solids;
  }
  if (free_solid_room.max_free_solid_pushes > 0) {
    sizes.max_free_solid_pushes = free_solid_room.max_free_solid_pushes;
  }
  return sizes;
}

// NOLINTBEGIN(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
std::unique_ptr<GpuEquationMirror> BuildGpuEquationMirror(
    grid::TestGrid gpu_grid,
    const EquationInputs& cpu_inputs,
    std::size_t work_array_count,
    GpuMirrorFreeSolidRoom free_solid_room
) {
  auto mirror = std::make_unique<GpuEquationMirror>(std::move(gpu_grid));
  const grid::StaggeredGrid& staggered_grid = mirror->test_grid.grid;
  mirror->block_count = staggered_grid.counts().cell_blocks;
  const std::size_t cell_places = std::size_t{mirror->block_count} * kCellPlacesPerBlock;
  const std::size_t face_places = std::size_t{mirror->block_count} * kFacePlacesPerBlock;
  const bool has_blob_arrays =
      cpu_inputs.sealed_gas_blob_of_cell != nullptr && cpu_inputs.gas_pressure_above_background != nullptr;
  const bool is_blob_input_paired =
      (cpu_inputs.sealed_gas_blob_of_cell != nullptr) == (cpu_inputs.gas_pressure_above_background != nullptr);
  EXPECT_TRUE(is_blob_input_paired);
  if (!is_blob_input_paired) {
    return nullptr;
  }
  const std::size_t input_bytes = ComputeRunMemoryPieceBytes(cell_places * sizeof(CellGeometry))
      + ComputeRunMemoryPieceBytes(face_places * sizeof(FacePieceGeometry))
      + ComputeRunMemoryPieceBytes(face_places * sizeof(double))
      + (6 * ComputeRunMemoryPieceBytes(cell_places * sizeof(double)))
      + (2 * ComputeRunMemoryPieceBytes(cell_places * sizeof(std::uint32_t)))
      + ComputeRunMemoryPieceBytes(cell_places * sizeof(std::uint8_t));
  std::expected<RunMemory, BufferError> run_memory = BuildRunMemory(RunOn::kGpu, input_bytes);
  std::expected<RunMemory, BufferError> work_memory =
      BuildRunMemory(RunOn::kGpu, work_array_count * ComputeRunMemoryPieceBytes(face_places * sizeof(double)));
  EXPECT_TRUE(run_memory.has_value() && work_memory.has_value());
  if (!run_memory.has_value() || !work_memory.has_value()) {
    return nullptr;
  }
  mirror->run_memory = std::make_unique<RunMemory>(std::move(*run_memory));
  mirror->work_memory = std::make_unique<RunMemory>(std::move(*work_memory));
  auto cells = grid::BuildCellValues<CellGeometry>(staggered_grid, *mirror->run_memory);
  auto face_pieces = grid::BuildFaceValues<FacePieceGeometry>(staggered_grid, *mirror->run_memory);
  auto velocity = grid::BuildFaceValues<double>(staggered_grid, *mirror->run_memory);
  auto density = grid::BuildCellValues<double>(staggered_grid, *mirror->run_memory);
  auto stiffness = grid::BuildCellValues<double>(staggered_grid, *mirror->run_memory);
  auto carried = grid::BuildCellValues<double>(staggered_grid, *mirror->run_memory);
  auto added = grid::BuildCellValues<double>(staggered_grid, *mirror->run_memory);
  auto pocket_of_cell = grid::BuildCellValues<std::uint32_t>(staggered_grid, *mirror->run_memory);
  auto gas_pressure = grid::BuildCellValues<double>(staggered_grid, *mirror->run_memory);
  auto holds_gas = grid::BuildCellValues<std::uint8_t>(staggered_grid, *mirror->run_memory);
  auto blob_of_cell = grid::BuildCellValues<std::uint32_t>(staggered_grid, *mirror->run_memory);
  auto background_pressure = grid::BuildCellValues<double>(staggered_grid, *mirror->run_memory);
  const bool are_arrays_built = cells.has_value() && face_pieces.has_value() && velocity.has_value()
      && density.has_value() && stiffness.has_value() && carried.has_value() && added.has_value()
      && pocket_of_cell.has_value() && gas_pressure.has_value() && holds_gas.has_value() && blob_of_cell.has_value()
      && background_pressure.has_value();
  EXPECT_TRUE(are_arrays_built);
  if (!are_arrays_built) {
    return nullptr;
  }
  mirror->cells = std::move(*cells);
  mirror->face_pieces = std::move(*face_pieces);
  mirror->velocity_before_pressure = std::move(*velocity);
  mirror->mixture_density = std::move(*density);
  mirror->bulk_stiffness = std::move(*stiffness);
  mirror->carried_pressure = std::move(*carried);
  mirror->added_volume_rate = std::move(*added);
  mirror->pocket_of_cell = std::move(*pocket_of_cell);
  mirror->gas_pressure_above_atmosphere = std::move(*gas_pressure);
  mirror->holds_tracked_gas = std::move(*holds_gas);
  mirror->sealed_gas_blob_of_cell = std::move(*blob_of_cell);
  mirror->gas_pressure_above_background = std::move(*background_pressure);
  bool is_copied = CopyToGpu(*cpu_inputs.geometry.cells, mirror->cells, cell_places)
      && CopyToGpu(*cpu_inputs.geometry.face_pieces, mirror->face_pieces, face_places)
      && CopyToGpu(*cpu_inputs.velocity_before_pressure, mirror->velocity_before_pressure, face_places)
      && CopyToGpu(*cpu_inputs.mixture_density, mirror->mixture_density, cell_places)
      && CopyToGpu(*cpu_inputs.bulk_stiffness, mirror->bulk_stiffness, cell_places)
      && CopyToGpu(*cpu_inputs.carried_pressure, mirror->carried_pressure, cell_places);
  if (cpu_inputs.added_volume_rate != nullptr) {
    is_copied = is_copied && CopyToGpu(*cpu_inputs.added_volume_rate, mirror->added_volume_rate, cell_places);
  }
  const bool has_pockets = cpu_inputs.air_pockets != nullptr;
  if (has_pockets) {
    is_copied = is_copied && CopyToGpu(*cpu_inputs.air_pockets->pocket_of_cell, mirror->pocket_of_cell, cell_places);
  }
  // The gas arrays are copied whenever they are given, with or without pockets, so the inputs never point at a GPU
  // array that nothing filled.
  if (cpu_inputs.gas_pressure_above_atmosphere != nullptr) {
    is_copied = is_copied
        && CopyToGpu(*cpu_inputs.gas_pressure_above_atmosphere, mirror->gas_pressure_above_atmosphere, cell_places);
  }
  if (cpu_inputs.holds_tracked_gas != nullptr) {
    is_copied = is_copied && CopyToGpu(*cpu_inputs.holds_tracked_gas, mirror->holds_tracked_gas, cell_places);
  }
  if (has_blob_arrays) {
    is_copied = is_copied
        && CopyToGpu(*cpu_inputs.sealed_gas_blob_of_cell, mirror->sealed_gas_blob_of_cell, cell_places)
        && CopyToGpu(*cpu_inputs.gas_pressure_above_background, mirror->gas_pressure_above_background, cell_places);
  }
  EXPECT_TRUE(is_copied);
  if (!is_copied) {
    return nullptr;
  }
  for (const BlockingMaterialFace& face : cpu_inputs.blocking_material_faces) {
    mirror->material_faces.push_back(face);
  }
  for (const SealedGasBlob& blob : cpu_inputs.sealed_gas_blobs) {
    mirror->sealed_gas_blobs.push_back(blob);
  }
  if (has_pockets) {
    mirror->pockets.resize(cpu_inputs.air_pockets->pockets.size());
    for (std::size_t pocket = 0; pocket < mirror->pockets.size(); ++pocket) {
      mirror->pockets[pocket] = cpu_inputs.air_pockets->pockets[pocket];
    }
    mirror->air_pockets = *cpu_inputs.air_pockets;
    mirror->air_pockets.pockets = std::span<const AirPocket>(mirror->pockets);
    mirror->air_pockets.pocket_of_cell = &mirror->pocket_of_cell;
  }
  mirror->arrays_step_try = cpu_inputs.geometry.step_try;
  const BufferSizes sizes = BuildGpuMirrorSizes(mirror->block_count, cpu_inputs, free_solid_room);
  std::expected<PressureBuffersHeld, PressureFailure> held = BuildHeldPressureBuffers(sizes, RunOn::kGpu);
  EXPECT_TRUE(held.has_value());
  if (!held.has_value()) {
    return nullptr;
  }
  mirror->held = std::move(*held);
  mirror->inputs = cpu_inputs;
  mirror->inputs.grid = &staggered_grid;
  mirror->inputs.blocks = staggered_grid.all_blocks();
  mirror->inputs.geometry.cells = &mirror->cells;
  mirror->inputs.geometry.face_pieces = &mirror->face_pieces;
  mirror->inputs.geometry.grid_version = staggered_grid.version();
  mirror->inputs.geometry.arrays_step_try = &mirror->arrays_step_try;
  mirror->inputs.velocity_before_pressure = &mirror->velocity_before_pressure;
  mirror->inputs.mixture_density = &mirror->mixture_density;
  mirror->inputs.bulk_stiffness = &mirror->bulk_stiffness;
  mirror->inputs.carried_pressure = &mirror->carried_pressure;
  mirror->inputs.added_volume_rate = cpu_inputs.added_volume_rate == nullptr ? nullptr : &mirror->added_volume_rate;
  if (has_pockets) {
    mirror->inputs.air_pockets = &mirror->air_pockets;
  }
  if (cpu_inputs.gas_pressure_above_atmosphere != nullptr) {
    mirror->inputs.gas_pressure_above_atmosphere = &mirror->gas_pressure_above_atmosphere;
  }
  if (cpu_inputs.holds_tracked_gas != nullptr) {
    mirror->inputs.holds_tracked_gas = &mirror->holds_tracked_gas;
  }
  mirror->inputs.blocking_material_faces = std::span<const BlockingMaterialFace>(mirror->material_faces);
  mirror->inputs.sealed_gas_blobs = std::span<const SealedGasBlob>(mirror->sealed_gas_blobs);
  mirror->inputs.sealed_gas_blob_of_cell = has_blob_arrays ? &mirror->sealed_gas_blob_of_cell : nullptr;
  mirror->inputs.gas_pressure_above_background = has_blob_arrays ? &mirror->gas_pressure_above_background : nullptr;
  const std::span<const MaterialBoundary> boundaries = cpu_inputs.material_boundaries;
  mirror->inputs.material_boundaries = {};
  if (!boundaries.empty()) {
    std::expected<Buffer<MaterialBoundary>, BufferError> built_list =
        BuildBuffer<MaterialBoundary>(RunOn::kGpu, boundaries.size());
    EXPECT_TRUE(built_list.has_value());
    if (!built_list.has_value()) {
      return nullptr;
    }
    mirror->boundary_list = std::move(*built_list);
    const bool is_list_written = WriteBuffer<MaterialBoundary>(boundaries, mirror->boundary_list, 0).has_value();
    EXPECT_TRUE(is_list_written);
    if (!is_list_written) {
      return nullptr;
    }
    mirror->inputs.material_boundaries =
        std::span<const MaterialBoundary>(mirror->boundary_list.data(), boundaries.size());
  }
  return mirror;
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace fluidity::pressure
