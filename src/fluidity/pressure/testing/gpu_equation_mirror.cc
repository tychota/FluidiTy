#include "fluidity/pressure/testing/gpu_equation_mirror.h"

#include <gtest/gtest.h>

#include <cstddef>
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
#include "fluidity/pressure/geometry_types.h"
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

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
std::unique_ptr<GpuEquationMirror> BuildGpuEquationMirror(grid::TestGrid gpu_grid, const EquationInputs& cpu_inputs) {
  const bool is_scene_supported = cpu_inputs.air_pockets == nullptr
      && cpu_inputs.gas_pressure_above_atmosphere == nullptr && cpu_inputs.holds_tracked_gas == nullptr
      && cpu_inputs.material_boundaries.empty();
  EXPECT_TRUE(is_scene_supported);
  if (!is_scene_supported) {
    return nullptr;
  }
  auto mirror = std::make_unique<GpuEquationMirror>(std::move(gpu_grid));
  const grid::StaggeredGrid& staggered_grid = mirror->test_grid.grid;
  mirror->block_count = staggered_grid.counts().cell_blocks;
  const std::size_t cell_places = std::size_t{mirror->block_count} * kCellPlacesPerBlock;
  const std::size_t face_places = std::size_t{mirror->block_count} * kFacePlacesPerBlock;
  const std::size_t input_bytes = ComputeRunMemoryPieceBytes(cell_places * sizeof(CellGeometry))
      + ComputeRunMemoryPieceBytes(face_places * sizeof(FacePieceGeometry))
      + ComputeRunMemoryPieceBytes(face_places * sizeof(double))
      + (4 * ComputeRunMemoryPieceBytes(cell_places * sizeof(double)));
  std::expected<RunMemory, BufferError> run_memory = BuildRunMemory(RunOn::kGpu, input_bytes);
  std::expected<RunMemory, BufferError> work_memory =
      BuildRunMemory(RunOn::kGpu, kGpuMirrorWorkArrayCount * ComputeRunMemoryPieceBytes(face_places * sizeof(double)));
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
  const bool are_arrays_built = cells.has_value() && face_pieces.has_value() && velocity.has_value()
      && density.has_value() && stiffness.has_value() && carried.has_value() && added.has_value();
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
  bool is_copied = CopyToGpu(*cpu_inputs.geometry.cells, mirror->cells, cell_places)
      && CopyToGpu(*cpu_inputs.geometry.face_pieces, mirror->face_pieces, face_places)
      && CopyToGpu(*cpu_inputs.velocity_before_pressure, mirror->velocity_before_pressure, face_places)
      && CopyToGpu(*cpu_inputs.mixture_density, mirror->mixture_density, cell_places)
      && CopyToGpu(*cpu_inputs.bulk_stiffness, mirror->bulk_stiffness, cell_places)
      && CopyToGpu(*cpu_inputs.carried_pressure, mirror->carried_pressure, cell_places);
  if (cpu_inputs.added_volume_rate != nullptr) {
    is_copied = is_copied && CopyToGpu(*cpu_inputs.added_volume_rate, mirror->added_volume_rate, cell_places);
  }
  EXPECT_TRUE(is_copied);
  if (!is_copied) {
    return nullptr;
  }
  mirror->arrays_step_try = cpu_inputs.geometry.step_try;
  std::expected<PressureBuffersHeld, PressureFailure> held =
      BuildHeldPressureBuffers(BuildSizesForBlocks(mirror->block_count), RunOn::kGpu);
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
  return mirror;
}

}  // namespace fluidity::pressure
