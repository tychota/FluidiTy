// Test-only: grid values that keep the memory they live in, for the tests of the solve pieces.
//
// Purpose: give a test a cell array or a face array bound to a grid, filled with one number, without repeating the
//   memory set-up.
//
// Idea: grid values are pieces of a block of run memory, so a test has to keep the block beside them. HeldCellValues
//   and HeldFaceValues do that: the block is declared first, so it is destroyed after the values. Example:
//   BuildHeldCellValues<double>(grid, 7.0) holds one 7.0 for every cell place of the grid.
//
// Owns:    HeldCellValues, HeldFaceValues, BuildHeldCellValues, BuildHeldCellValuesOnHeap, BuildHeldFaceValues,
//          BuildHeldFaceValuesOnHeap
// Uses:    CPU-only guard (base/cpu_only.h), RunMemory (base/run_memory.h), CellValues, FaceValues
//          (grid/grid_values.h), StaggeredGrid (grid/staggered_grid.h)
// Used by: the tests of the solve pieces (pressure/flow_imbalance.test.cc, pressure/coupled_solve_pieces.test.cc), and
// the
//          scene support of the pressure tests (scene_runs, coupling_scene_steps, dense_reference)
// Read:    docs/method-paper/fluidity-method.typ <sec-pressure-solve>

#pragma once

#include "fluidity/base/cpu_only.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <utility>

#include "fluidity/base/memory_count.h"
#include "fluidity/base/run_memory.h"
#include "fluidity/base/run_on.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"

namespace fluidity::pressure {

// A cell array bound to a grid, with the memory it lives in. Move-only.
template <typename Value>
struct HeldCellValues {
  std::unique_ptr<RunMemory> run_memory;  // Declared first, so it is destroyed after the values.
  grid::CellValues<Value> values;
};

// A face array bound to a grid, with the memory it lives in. Move-only.
template <typename Value>
struct HeldFaceValues {
  std::unique_ptr<RunMemory> run_memory;  // Declared first, so it is destroyed after the values.
  grid::FaceValues<Value> values;
};

// Builds a cell array on the CPU, bound to `staggered_grid`, with `fill` at every cell place. Empty when memory or
// binding fails.
template <typename Value>
std::optional<HeldCellValues<Value>> BuildHeldCellValues(const grid::StaggeredGrid& staggered_grid, Value fill) {
  const std::uint32_t room = std::max<std::uint32_t>(staggered_grid.counts().cell_blocks, 1);
  const std::size_t byte_count = ComputeRunMemoryPieceBytes(
      std::size_t{room} * static_cast<std::size_t>(grid::kCellPlacesPerBlock) * sizeof(Value)
  );
  std::expected<RunMemory, BufferError> block = BuildRunMemory(RunOn::kCpu, byte_count);
  if (!block.has_value()) {
    return std::nullopt;
  }
  HeldCellValues<Value> held;
  held.run_memory = std::make_unique<RunMemory>(std::move(*block));
  std::expected<grid::CellValues<Value>, grid::GridFailure> built =
      grid::BuildCellValues<Value>(staggered_grid, *held.run_memory);
  if (!built.has_value()) {
    return std::nullopt;
  }
  held.values = std::move(*built);
  const std::size_t place_count = std::size_t{staggered_grid.counts().cell_blocks} * grid::kCellPlacesPerBlock;
  for (std::size_t place = 0; place < place_count; ++place) {
    held.values.data()[place] = fill;
  }
  return held;
}

// Builds a cell array as BuildHeldCellValues does and keeps it on the heap; null when it fails. For a struct that holds
// the array beside a scene and reads it through the pointer.
template <typename Value>
std::unique_ptr<HeldCellValues<Value>>
BuildHeldCellValuesOnHeap(const grid::StaggeredGrid& staggered_grid, Value fill) {
  std::optional<HeldCellValues<Value>> held = BuildHeldCellValues<Value>(staggered_grid, fill);
  if (!held.has_value()) {
    return nullptr;
  }
  return std::make_unique<HeldCellValues<Value>>(std::move(*held));
}

// Builds a face array on the CPU, bound to `staggered_grid`, with `fill` at every face place. Empty when memory or
// binding fails.
template <typename Value>
std::optional<HeldFaceValues<Value>> BuildHeldFaceValues(const grid::StaggeredGrid& staggered_grid, Value fill) {
  const std::uint32_t room = std::max<std::uint32_t>(staggered_grid.counts().cell_blocks, 1);
  const std::size_t byte_count = ComputeRunMemoryPieceBytes(
      std::size_t{room} * static_cast<std::size_t>(grid::kFacePlacesPerBlock) * sizeof(Value)
  );
  std::expected<RunMemory, BufferError> block = BuildRunMemory(RunOn::kCpu, byte_count);
  if (!block.has_value()) {
    return std::nullopt;
  }
  HeldFaceValues<Value> held;
  held.run_memory = std::make_unique<RunMemory>(std::move(*block));
  std::expected<grid::FaceValues<Value>, grid::GridFailure> built =
      grid::BuildFaceValues<Value>(staggered_grid, *held.run_memory);
  if (!built.has_value()) {
    return std::nullopt;
  }
  held.values = std::move(*built);
  const std::size_t place_count = std::size_t{staggered_grid.counts().cell_blocks} * grid::kFacePlacesPerBlock;
  for (std::size_t place = 0; place < place_count; ++place) {
    held.values.data()[place] = fill;
  }
  return held;
}

// Builds a face array as BuildHeldFaceValues does and keeps it on the heap; null when it fails.
template <typename Value>
std::unique_ptr<HeldFaceValues<Value>>
BuildHeldFaceValuesOnHeap(const grid::StaggeredGrid& staggered_grid, Value fill) {
  std::optional<HeldFaceValues<Value>> held = BuildHeldFaceValues<Value>(staggered_grid, fill);
  if (!held.has_value()) {
    return nullptr;
  }
  return std::make_unique<HeldFaceValues<Value>>(std::move(*held));
}

}  // namespace fluidity::pressure
