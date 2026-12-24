// Test-only: a rate point fixture copied to the GPU, for the tests that build the rate points on both processors.
//
// Purpose: give the GPU test of BuildRatePoints the inputs and the buffers of a CPU fixture on a GPU grid, so the build
//   can be run on the CPU and on the GPU for one scene and the two compared.
//
// Idea: a fixture (viscosity/testing/rate_point_fixture.h) is built on the CPU. Its twin on the GPU is the grid built
//   again on the GPU from the active cells of the CPU grid (the places come out the same, as the builder numbers cells
//   by their ids), every input array copied to a GPU array, the cell amounts and the buffers built on the GPU and the
//   spans (the solids, their slip lengths and the ingredient viscosity) left as CPU memory, which BuildRatePoints
//   copies to the GPU itself. The marks are copied too, so the checks of the call pass as they do on the CPU. Example:
//   BuildGpuRatePointMirror(*fixture) gives a mirror whose inputs() build the same rate points on the GPU as
//   fixture->inputs() build on the CPU.
//
// Owns:    GpuRatePointMirror, BuildGpuRatePointMirror, FindActiveCells
// Uses:    CPU-only guard (base/cpu_only.h), RatePointFixture (viscosity/testing/rate_point_fixture.h), TestGrid
//          (grid/testing/grid_support.h), RatePointInputs (viscosity/rate_points.h), ViscosityBuffers
//          (viscosity/viscosity_buffers.h), CellsFromParticles (transfer/cells_from_particles.h)
// Used by: the GPU test of the rate points, never the library itself
// Read:    docs/method-paper/fluidity-method.typ <sec-viscosity-rate-points>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "fluidity/base/run_memory.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/pressure/geometry_snapshot.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/transfer/cells_from_particles.h"
#include "fluidity/viscosity/rate_points.h"
#include "fluidity/viscosity/testing/rate_point_fixture.h"
#include "fluidity/viscosity/viscosity_buffers.h"

namespace fluidity::viscosity::testing {

// A fixture copied to the GPU. Held by a unique_ptr: the inputs point into it.
struct GpuRatePointMirror {
  explicit GpuRatePointMirror(grid::TestGrid moved_test_grid) : test_grid(std::move(moved_test_grid)) {
  }

  grid::TestGrid test_grid;  // The grid, built on the GPU.
  std::unique_ptr<RunMemory> run_memory;  // Declared before the arrays that are pieces of it.
  grid::CellValues<pressure::CellGeometry> cells;
  grid::FaceValues<pressure::FacePieceGeometry> face_pieces;
  grid::CellValues<pressure::CellEighthGeometry> cell_eighths;
  grid::FaceValues<pressure::FacePieceCentre> face_piece_centres;
  grid::FaceValues<double> face_inertia;
  grid::FaceValues<double> velocity_before_pressure;
  std::unique_ptr<RunMemory> amounts_memory;
  transfer::CellsFromParticles amounts;
  std::uint64_t arrays_step_try = 0;  // The kept mark, a CPU value.
  pressure::GeometrySnapshot geometry;
  std::unique_ptr<RunMemory> buffer_memory;  // GPU memory of the buffers.
  std::unique_ptr<RunMemory> buffer_cpu_memory;  // CPU memory of the buffers.
  std::unique_ptr<ViscosityBuffers> buffers;
  const transfer::CellsFromParticles* amounts_pointer = nullptr;
  // The spans of the inputs, CPU memory: copies of the fixture's.
  std::vector<contact::Solid> solids;
  std::vector<double> solid_slip_length;
  std::vector<ViscousMaterialFace> material_faces;  // The near faces and free solids, left as CPU memory too.
  std::vector<FreeSolidForViscousSolve> free_solids;
  std::vector<double> free_solid_motion_before_pressure;
  std::vector<double> ingredient_viscosity;
  double step_duration = 0;  // s.

  [[nodiscard]] const grid::StaggeredGrid& staggered_grid() const {
    return test_grid.grid;
  }
  // The inputs of a call over the whole grid.
  [[nodiscard]] RatePointInputs inputs() const;
};

// The active cells of a grid on the CPU, by cell place: the list that builds the same grid again on the GPU.
std::vector<grid::CellId> FindActiveCells(const grid::StaggeredGrid& cpu_grid);

// Copies `fixture` to the GPU, with buffers of the room `limits` give: the cell amounts with every ingredient the
// fixture holds (one, or two after ApplyTwoLiquids), and the room of at least the fixture's ingredients. A count of
// near faces, free solids or sealed gas blobs left at 0 in `limits` takes the fixture's scene's own. Null, with a gtest
// failure recorded, when a piece fails to build or copy.
std::unique_ptr<GpuRatePointMirror>
BuildGpuRatePointMirror(const RatePointFixture& fixture, HeldBufferLimits limits = {});

}  // namespace fluidity::viscosity::testing
