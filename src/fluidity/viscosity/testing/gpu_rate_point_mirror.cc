#include "fluidity/viscosity/testing/gpu_rate_point_mirror.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/memory_count.h"
#include "fluidity/base/run_memory.h"
#include "fluidity/base/run_on.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/pressure/geometry_snapshot.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/viscosity_geometry.h"
#include "fluidity/transfer/cells_from_particles.h"
#include "fluidity/transfer/transfer_arrays.h"
#include "fluidity/transfer/transfer_error.h"
#include "fluidity/viscosity/deformation_rate.h"
#include "fluidity/viscosity/rate_points.h"
#include "fluidity/viscosity/testing/rate_point_fixture.h"
#include "fluidity/viscosity/viscosity_buffers.h"
#include "fluidity/viscosity/viscosity_error.h"

namespace fluidity::viscosity::testing {
namespace {

// Copies `place_count` values of an array on the CPU to the array of the GPU. False when the copy failed.
template <typename Values>
bool CopyToGpu(const Values& on_cpu, Values& on_gpu, std::size_t place_count) {
  using Value = std::remove_cvref_t<decltype(*on_cpu.data())>;
  return WriteBuffer<Value>(std::span<const Value>(on_cpu.data(), place_count), on_gpu.buffer()).has_value();
}

}  // namespace

std::vector<grid::CellId> FindActiveCells(const grid::StaggeredGrid& cpu_grid) {
  const grid::GridTables tables = cpu_grid.tables(RunOn::kCpu);
  const std::uint32_t cell_places = tables.block_count * static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
  std::vector<grid::CellId> cells;
  for (std::uint32_t place = 0; place < cell_places; ++place) {
    const grid::CellPlaceIndex cell{.value = place};
    if (grid::ComputeIsActiveCellPlace(tables, cell)) {
      cells.push_back(grid::ToCellId(tables, cell));
    }
  }
  return cells;
}

RatePointInputs GpuRatePointMirror::inputs() const {
  return {
      .grid = &staggered_grid(),
      .block_range = staggered_grid().all_blocks(),
      .geometry = &geometry,
      .cells_from_particles = std::span<const transfer::CellsFromParticles* const>(&amounts_pointer, 1),
      .ingredient_viscosity = ingredient_viscosity,
      .solids = solids,
      .solid_slip_length = solid_slip_length,
      .material_faces = material_faces,
      .free_solids = free_solids,
      .free_solid_motion_before_pressure = free_solid_motion_before_pressure,
      .face_inertia = &face_inertia,
      .velocity_before_pressure = &velocity_before_pressure,
      .step_duration = step_duration,
  };
}

// NOLINTBEGIN(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
std::unique_ptr<GpuRatePointMirror> BuildGpuRatePointMirror(const RatePointFixture& fixture, HeldBufferLimits limits) {
  const grid::StaggeredGrid& cpu_grid = fixture.staggered_grid();
  const std::vector<grid::CellId> active_cells = FindActiveCells(cpu_grid);
  const grid::GridInputs grid_inputs = {
      .frame = cpu_grid.tables(RunOn::kCpu).frame,
      .active_cells = active_cells,
      .version = cpu_grid.version(),
  };
  const grid::GridSettings grid_settings = {.max_cell_blocks = cpu_grid.counts().cell_blocks, .run_on = RunOn::kGpu};
  std::expected<grid::TestGrid, grid::GridFailure> gpu_grid = grid::BuildTestGrid(grid_inputs, grid_settings);
  EXPECT_TRUE(gpu_grid.has_value());
  if (!gpu_grid.has_value()) {
    return nullptr;
  }
  auto mirror = std::make_unique<GpuRatePointMirror>(std::move(*gpu_grid));
  const grid::StaggeredGrid& staggered_grid = mirror->staggered_grid();
  const std::uint32_t block_count = staggered_grid.counts().cell_blocks;
  EXPECT_EQ(block_count, cpu_grid.counts().cell_blocks);
  const std::size_t cell_places = std::size_t{block_count} * grid::kCellPlacesPerBlock;
  const std::size_t face_places = std::size_t{block_count} * grid::kFacePlacesPerBlock;
  const pressure::GeometrySnapshot& cpu_geometry = fixture.geometry;
  EXPECT_NE(cpu_geometry.cell_eighths, nullptr);
  EXPECT_NE(cpu_geometry.face_piece_centres, nullptr);
  if (cpu_geometry.cell_eighths == nullptr || cpu_geometry.face_piece_centres == nullptr) {
    return nullptr;
  }

  // The fixture's ingredients: one, or two after ApplyTwoLiquids. The volumes of each are copied.
  const transfer::CellsFromParticles& cpu_amounts = fixture.held_amounts.amounts;
  const std::size_t ingredient_count = cpu_amounts.ingredient_count;
  const std::size_t array_bytes = ComputeRunMemoryPieceBytes(cell_places * sizeof(pressure::CellGeometry))
      + ComputeRunMemoryPieceBytes(face_places * sizeof(pressure::FacePieceGeometry))
      + ComputeRunMemoryPieceBytes(cell_places * sizeof(pressure::CellEighthGeometry))
      + ComputeRunMemoryPieceBytes(face_places * sizeof(pressure::FacePieceCentre))
      + (2 * ComputeRunMemoryPieceBytes(face_places * sizeof(double)));
  const std::size_t amounts_bytes = (3 * ComputeRunMemoryPieceBytes(cell_places * sizeof(double)))
      + ComputeRunMemoryPieceBytes(cell_places * ingredient_count * sizeof(double));
  std::expected<RunMemory, BufferError> run_memory = BuildRunMemory(RunOn::kGpu, array_bytes);
  std::expected<RunMemory, BufferError> amounts_memory = BuildRunMemory(RunOn::kGpu, amounts_bytes);
  EXPECT_TRUE(run_memory.has_value() && amounts_memory.has_value());
  if (!run_memory.has_value() || !amounts_memory.has_value()) {
    return nullptr;
  }
  mirror->run_memory = std::make_unique<RunMemory>(std::move(*run_memory));
  mirror->amounts_memory = std::make_unique<RunMemory>(std::move(*amounts_memory));
  auto cells = grid::BuildCellValues<pressure::CellGeometry>(staggered_grid, *mirror->run_memory);
  auto face_pieces = grid::BuildFaceValues<pressure::FacePieceGeometry>(staggered_grid, *mirror->run_memory);
  auto cell_eighths = grid::BuildCellValues<pressure::CellEighthGeometry>(staggered_grid, *mirror->run_memory);
  auto face_piece_centres = grid::BuildFaceValues<pressure::FacePieceCentre>(staggered_grid, *mirror->run_memory);
  auto face_inertia = grid::BuildFaceValues<double>(staggered_grid, *mirror->run_memory);
  auto velocity = grid::BuildFaceValues<double>(staggered_grid, *mirror->run_memory);
  if (!cells.has_value() || !face_pieces.has_value() || !cell_eighths.has_value() || !face_piece_centres.has_value()
      || !face_inertia.has_value() || !velocity.has_value()) {
    ADD_FAILURE() << "a GPU array of the mirror did not build";
    return nullptr;
  }
  mirror->cells = std::move(*cells);
  mirror->face_pieces = std::move(*face_pieces);
  mirror->cell_eighths = std::move(*cell_eighths);
  mirror->face_piece_centres = std::move(*face_piece_centres);
  mirror->face_inertia = std::move(*face_inertia);
  mirror->velocity_before_pressure = std::move(*velocity);
  if (!fixture.face_inertia.has_value()) {
    ADD_FAILURE() << "the fixture holds no face inertia";
    return nullptr;
  }
  const grid::FaceValues<double>& cpu_face_inertia = fixture.face_inertia->values;
  const bool is_geometry_copied = CopyToGpu(*cpu_geometry.cells, mirror->cells, cell_places)
      && CopyToGpu(*cpu_geometry.face_pieces, mirror->face_pieces, face_places)
      && CopyToGpu(*cpu_geometry.cell_eighths, mirror->cell_eighths, cell_places)
      && CopyToGpu(*cpu_geometry.face_piece_centres, mirror->face_piece_centres, face_places)
      && CopyToGpu(cpu_face_inertia, mirror->face_inertia, face_places)
      && CopyToGpu(fixture.velocity_before_pressure(), mirror->velocity_before_pressure, face_places);
  EXPECT_TRUE(is_geometry_copied);
  if (!is_geometry_copied) {
    return nullptr;
  }

  // The cell amounts: three cell arrays and the ingredient volumes, bound to the GPU grid, with the CPU fixture's mark.
  std::expected<transfer::CellsFromParticles, transfer::TransferFailure> amounts = transfer::BuildCellsFromParticles(
      RunOn::kGpu,
      block_count,
      cpu_amounts.ingredient_count,
      *mirror->amounts_memory
  );
  EXPECT_TRUE(amounts.has_value());
  if (!amounts.has_value()) {
    return nullptr;
  }
  mirror->amounts = std::move(*amounts);
  const bool is_bound = grid::ApplyGridVersion(mirror->amounts.mass, staggered_grid).has_value()
      && grid::ApplyGridVersion(mirror->amounts.rest_volume, staggered_grid).has_value()
      && grid::ApplyGridVersion(mirror->amounts.current_volume, staggered_grid).has_value();
  const bool are_amounts_copied = is_bound && CopyToGpu(cpu_amounts.mass, mirror->amounts.mass, cell_places)
      && CopyToGpu(cpu_amounts.rest_volume, mirror->amounts.rest_volume, cell_places)
      && CopyToGpu(cpu_amounts.current_volume, mirror->amounts.current_volume, cell_places)
      && WriteBuffer<double>(
             std::span<const double>(cpu_amounts.ingredient_volume.data(), cell_places * ingredient_count),
             mirror->amounts.ingredient_volume
      )
             .has_value();
  EXPECT_TRUE(are_amounts_copied);
  if (!are_amounts_copied) {
    return nullptr;
  }
  mirror->amounts.grid_version = staggered_grid.version();
  mirror->amounts.step_try = cpu_amounts.step_try;
  mirror->amounts_pointer = &mirror->amounts;

  // The geometry: the arrays of the mirror with the fixture's marks.
  mirror->arrays_step_try = *cpu_geometry.arrays_step_try;
  mirror->geometry = cpu_geometry;
  mirror->geometry.cells = &mirror->cells;
  mirror->geometry.face_pieces = &mirror->face_pieces;
  mirror->geometry.cell_eighths = &mirror->cell_eighths;
  mirror->geometry.face_piece_centres = &mirror->face_piece_centres;
  mirror->geometry.grid_version = staggered_grid.version();
  mirror->geometry.arrays_step_try = &mirror->arrays_step_try;

  // The buffers on the GPU, for the room `limits` give.
  const std::int64_t room_blocks = std::max<std::int64_t>(block_count, 1);
  const std::int64_t cell_count = room_blocks * grid::kCellPlacesPerBlock;
  const std::int64_t point_count =
      limits.max_rate_point_count > 0 ? limits.max_rate_point_count : kMaxRatePointsPerCell * cell_count;
  const std::int64_t coefficient_count =
      limits.max_coefficient_count > 0 ? limits.max_coefficient_count : point_count * kMaxFacesPerRatePoint;
  // A limit left at 0 takes the fixture's own count of near faces, free solids or sealed gas blobs; the ingredients
  // are at least the fixture's.
  if (limits.max_material_faces == 0) {
    limits.max_material_faces = static_cast<std::uint32_t>(fixture.scene->material_faces.size());
  }
  if (limits.max_free_solids == 0) {
    limits.max_free_solids = static_cast<std::uint32_t>(fixture.scene->free_solids.size());
  }
  if (limits.max_sealed_gas_blobs == 0) {
    limits.max_sealed_gas_blobs = static_cast<std::uint32_t>(fixture.scene->sealed_gas_blobs.size());
  }
  limits.max_ingredients = std::max(limits.max_ingredients, cpu_amounts.ingredient_count);
  const ViscosityBufferSettings buffer_settings = {
      .run_on = RunOn::kGpu,
      .max_face_count = room_blocks * grid::kFacePlacesPerBlock,
      .max_cell_count = cell_count,
      .max_rate_point_count = point_count,
      .max_coefficient_count = coefficient_count,
      .max_sealed_gas_blobs = limits.max_sealed_gas_blobs,
      .max_material_faces = limits.max_material_faces,
      .max_free_solids = limits.max_free_solids,
      .max_solids = limits.max_solids,
      .max_ingredients = limits.max_ingredients,
  };
  // Both memories are reserved for the whole estimate, so each holds its part with room to spare.
  const auto buffer_bytes = static_cast<std::size_t>(ComputeViscosityBufferBytes(buffer_settings));
  std::expected<RunMemory, BufferError> gpu_memory = BuildRunMemory(RunOn::kGpu, buffer_bytes);
  std::expected<RunMemory, BufferError> cpu_memory = BuildRunMemory(RunOn::kCpu, buffer_bytes);
  EXPECT_TRUE(gpu_memory.has_value() && cpu_memory.has_value());
  if (!gpu_memory.has_value() || !cpu_memory.has_value()) {
    return nullptr;
  }
  mirror->buffer_memory = std::make_unique<RunMemory>(std::move(*gpu_memory));
  mirror->buffer_cpu_memory = std::make_unique<RunMemory>(std::move(*cpu_memory));
  std::expected<ViscosityBuffers, ViscosityFailure> buffers =
      BuildViscosityBuffers(buffer_settings, *mirror->buffer_memory, *mirror->buffer_cpu_memory);
  EXPECT_TRUE(buffers.has_value());
  if (!buffers.has_value()) {
    return nullptr;
  }
  mirror->buffers = std::make_unique<ViscosityBuffers>(std::move(*buffers));

  mirror->solids = fixture.scene->solids;
  mirror->solid_slip_length = fixture.scene->solid_slip_length;
  mirror->material_faces = fixture.scene->material_faces;
  mirror->free_solids = fixture.scene->free_solids;
  mirror->free_solid_motion_before_pressure = fixture.scene->free_solid_motion_before_pressure;
  mirror->ingredient_viscosity = fixture.ingredient_viscosity;
  mirror->step_duration = fixture.scene->step_duration;
  return mirror;
}
// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace fluidity::viscosity::testing
