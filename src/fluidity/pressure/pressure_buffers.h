// The limits of the pressure module's working buffers, and the bytes they take.
//
// Purpose: give the step one place that says how big the pressure buffers are, so it can reserve their memory before
//   any buffer exists.
//
// Idea: every array is built for the limits of the run, once, so no stage allocates. The limits are one record,
//   BufferSizes. The same table of entries (pressure/pressure_memory_estimate.h) gives the bytes here and the pieces
//   the builder hands out. This file holds the limits and the byte count; the class that owns the buffers comes with
//   the builder.
//
// Words:
//   cell place      one position of a cell array: 64 per cell block
//   face piece      one piece of a cell face, cut by solids (pressure/geometry_types.h)
//   memory estimate the list of entries of a module: every array it will allocate
// Owns:    BufferSizes, ComputeBufferBytes
// Uses:    CPU-only guard (base/cpu_only.h), RunOn (base/run_on.h)
// Used by: the memory estimate of the pressure module and the step's run
// Read:    docs/method-paper/fluidity-method.typ <sec-memory-estimate>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <cstdint>

#include "fluidity/base/run_on.h"

namespace fluidity::pressure {

// The limits every pressure buffer is built for.
//
// Requires (checked where the buffers are built, not here): max_cells is a multiple of 64, max_face_pieces is
//   max_cells / 64 * 240 and max_corners is max_cells / 64 * 125, so every array has max_cells / 64 cell blocks.
struct BufferSizes {
  std::uint32_t max_cells = 0;  // Cell places. A multiple of 64.
  std::uint32_t max_face_pieces = 0;  // Face pieces: 240 per cell block.
  std::uint32_t max_corners = 0;  // Corner places: 125 per cell block.
  std::uint32_t max_air_pockets = 0;  // Air pockets the step may track.
  std::uint32_t max_free_solids = 0;  // Free solids that take part in the pressure solve.
  // Liquid materials that touch another liquid material: 0, or 2 and up. Each one gets its own corner and centre
  // distances.
  std::uint32_t max_boundary_materials = 0;
  // true when a viscous ingredient is present: the cell eighths and face piece centres are allocated.
  bool has_viscous_ingredient = false;
  // Doubles of direct-solve factor room. 0 means the default of the one-piece layout: 32 * max_cells.
  std::uint32_t max_direct_solve_values = 0;
  // Limits whose entries come later: the material faces and sealed gas blobs with task 53, the loaded piece of the
  // batched layout with task 71. Until then the memory estimate counts the one-piece entries only, whatever they hold.
  std::uint32_t max_blocking_material_faces = 0;
  std::uint32_t max_sealed_gas_blobs = 0;
  std::uint32_t max_loaded_blocks = 0;
};

// Computes the bytes the pressure buffers take on `run_on`: every piece of the memory estimate, each rounded up to a
// multiple of 256 bytes, in the memory of the run and in CPU memory together.
//
// Method: the sum of ComputeRunMemoryBytes of BuildPressureMemoryEstimate(sizes, run_on) for MemoryWhere::kRunOn and
//   for MemoryWhere::kCpu, with the counts of max_cells / 64 cell blocks. The one-piece layout has no kCpu entry.
// Units: bytes. Any overflow gives the largest 64-bit number.
// Requires: the limits of BufferSizes hold; they are not checked here.
// Fails: never.
std::uint64_t ComputeBufferBytes(const BufferSizes& sizes, RunOn run_on);

}  // namespace fluidity::pressure
