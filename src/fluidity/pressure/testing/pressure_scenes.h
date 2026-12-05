// Test-only: the grids, particles, held buffers and field words that the tests of the pressure module share.
//
// Purpose: give every pressure test the same few scenes, each built once and checked against what its name says, so a
//   test starts from a grid, a cloud of particles and a set of buffers without repeating the set-up.
//
// Idea: a scene is a grid. BuildBoxGrid is one size level, BuildTwoLevelGrid is two size levels with the small cells
//   inside a box, BuildTallBoxGrid is a column of cell blocks for the tests of layers. BuildCellEighthParticles then
//   puts 8 particles in every cell below a height, so the cells hold liquid up to that height. The buffers a test hands
//   to a stage come from BuildHeldPressureBuffers, which keeps the memory they live in beside them. ToFieldWords gives
//   the words of a value, so two outputs are compared field by field with no padding read. Example:
//   BuildTallBoxGrid(RunOn::kCpu, 0.1, {.x = 8, .y = 8, .z = 64}) has 2 x 2 x 16 = 64 cell blocks, 4 in each layer of
//   one block z coordinate, so CountBlocksInLargestLayer gives 4.
//
// Words:
//   layer         the cell blocks that share one block z coordinate
//   cell eighth   one of the 8 particles of a cell, each at the centre of one eighth of the cell
// Owns:    BuildBoxGrid, BuildTwoLevelGrid, BuildTallBoxGrid, CountBlocksInLargestLayer, CellEighthParticles,
//          BuildCellEighthParticles, PressureBuffersHeld, BuildHeldPressureBuffers, ToFieldWords
// Uses:    CPU-only guard (base/cpu_only.h), Vec3, RunOn, RunMemory, TestGrid, GridFailure, CellCoord,
//          StaggeredGrid, DomainBox, MaterialParticlesSettings, TestParticles, ParticlesTry, ParticlesFailure,
//          BufferSizes, PressureBuffers, PressureFailure, CellGeometry, FacePieceGeometry, CellEquation,
//          CellConnection, PressureBlob, FreeSolidPush, FreeSolidInertia, MaterialBoundary, BlockingMaterialFace,
//          SealedGasBlob
// Implementation uses: BuildTestGrid (grid/testing/grid_support.h), BuildTestParticles, kTestMaxParticleCount
//          (particles/testing/particles_support.h), BuildPressureBuffers, BuildPressureMemoryEstimate
//          (pressure/pressure_memory_estimate.h)
// Used by: the tests of the pressure module (the library fluidity_pressure_test_support), never the library itself
// Read:    docs/method-paper/fluidity-method.typ <sec-liquid-surface>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <span>
#include <vector>

#include "fluidity/base/run_memory.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/particles/particles.h"
#include "fluidity/particles/particles_error.h"
#include "fluidity/particles/particles_try.h"
#include "fluidity/particles/testing/particles_support.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_error.h"

namespace fluidity::pressure {

// Builds a grid of one size level: the cells 0..cell_count.x - 1 by 0..cell_count.y - 1 by 0..cell_count.z - 1, each
// `cell_width` wide, the low corner of cell {0,0,0} at `origin`. Version 1, on `run_on`, with the room its cells need.
//
// Units: m, world.
// Example: origin {-1,-1,-1}, cell_width 0.5 and cell_count {4,4,4} cover [-1, 1) m on each axis in 1 cell block.
// Requires: cell_width is finite and positive; each count is 1 or more.
// Fails: the failure of BuildTestGrid, kBadInput when a count is below 1.
std::expected<grid::TestGrid, grid::GridFailure>
BuildBoxGrid(RunOn run_on, Vec3 origin, double cell_width, grid::CellCoord cell_count);

// Builds a grid of two size levels: big cells of width 2 `small_cell_width`, the cells 0..big_cell_count.x - 1 by
// 0..big_cell_count.y - 1 by 0..big_cell_count.z - 1 with the low corner of cell {0,0,0} at `origin`. A big cell whose
// centre lies in `split_box`, low corner included and high corner left out on each axis, is replaced by its 8 small
// cells, each `small_cell_width` wide. Only low_corner and high_corner of the box are read. Version 1, on `run_on`.
//
// Units: m, world.
// Example: origin {-0.4,-0.4,-0.4}, small_cell_width 0.1, big_cell_count {4,4,4} and the box [-0.2, 0.2) m on each
//   axis: the big cell centres are -0.3, -0.1, 0.1 and 0.3 m, so the 2 x 2 x 2 cells with centres -0.1 and 0.1 m split.
//   The grid has 8 x 8 = 64 cells of size level 1 and 64 - 8 = 56 of size level 0.
// Requires: small_cell_width is finite and positive; each count is 1 or more.
// Fails: the failure of BuildTestGrid, kBadInput when a count is below 1.
std::expected<grid::TestGrid, grid::GridFailure> BuildTwoLevelGrid(
    RunOn run_on,
    Vec3 origin,
    double small_cell_width,
    grid::CellCoord big_cell_count,
    contact::DomainBox split_box
);

// Builds a box of one size level at origin {0,0,0} whose cells are `cell_width` wide, as BuildBoxGrid. A box that is
// much higher than it is wide has many cell blocks above each other.
//
// Example: {8, 8, 64} cells give 2 x 2 x 16 = 64 cell blocks.
// Fails: as BuildBoxGrid.
std::expected<grid::TestGrid, grid::GridFailure>
BuildTallBoxGrid(RunOn run_on, double cell_width, grid::CellCoord cell_count);

// Counts the cell blocks of the largest layer of `staggered_grid`: the most blocks that share one block z coordinate.
//
// Method: the block z coordinate is that of the block's id, in blocks of the block's own size level; blocks of every
//   size level are counted together by that number.
// Example: the grid of BuildTallBoxGrid with {8, 8, 64} cells has 16 layers of 4 blocks: 4.
// Requires: `staggered_grid` is on the CPU.
std::uint32_t CountBlocksInLargestLayer(const grid::StaggeredGrid& staggered_grid);

// Particles with the memory they live in and one open try that holds them grouped. `owner` is declared first, so the
// try is destroyed first, as the try requires. Move-only.
struct CellEighthParticles {
  std::unique_ptr<particles::TestParticles> owner;
  particles::ParticlesTry particles_try;
  std::size_t particle_count = 0;  // 8 for each cell that holds particles.
};

// Builds 8 particles in every active cell whose centre is below `z_limit` and adds them to material 0 of `materials`,
// then groups them. The try is left open: no CommitTry.
//
// Method: cells in the order of the grid's cell places, so the 8 particles of a cell have consecutive ids. Particle e
//   of a cell, e = 0..7, sits at the cell centre plus (w/4) (sx, sy, sz), with sx = -1 or +1 for bit 0 of e being 0 or
//   1, sy for bit 1 and sz for bit 2, w the width of the cell. Its size level is the cell's, its volume w^3 / 8 m3,
//   its mass 1,000 kg/m3 times that volume, volume ratio 1 and velocity zero. The ids are 1, 2, 3, ... in the order of
//   adding. On the GPU the particles are built as the GPU tests of the particles build them, and `staggered_grid` is a
//   GPU grid while `grid_on_cpu` is the same grid built on the CPU, which gives the cells; a null `grid_on_cpu` means
//   `staggered_grid`, which must then be on the CPU.
// Units: m, world, for z_limit.
// Example: the box grid of 4 x 4 x 4 cells of 0.5 m and z_limit 1.0 m hold the cells with centre z 0.25 and 0.75 m:
//   2 layers of 16 cells, so 32 cells and 256 particles.
// Requires: `materials` is not empty, and material 0 has one ingredient and carries no array beyond the common ones
//   (springy deformation, permanent volume change, plate side).
// Fails: kRunOnCallFailed  `run_on` is RunOn::kGpu and no GPU can run
//        kBadInput         `materials` is empty, material 0 does not fit the Requires, or `staggered_grid` is a GPU
//                          grid and `grid_on_cpu` is null
//        (others)          the failure of BuildTestParticles, BuildTry, AddParticles or GroupParticlesByBlock
std::expected<CellEighthParticles, particles::ParticlesFailure> BuildCellEighthParticles(
    RunOn run_on,
    const grid::StaggeredGrid& staggered_grid,
    double z_limit,
    std::span<const particles::MaterialParticlesSettings> materials,
    const grid::StaggeredGrid* grid_on_cpu = nullptr
);

// Pressure buffers with the memory they live in. The members are in the order of their lives: the memory comes first,
// so it is destroyed after the buffers, whose arrays are pieces of it. Move-only.
struct PressureBuffersHeld {
  std::unique_ptr<RunMemory> run_memory;  // The block of the run's processor; in a CPU run it holds every piece.
  std::unique_ptr<RunMemory> cpu_run_memory;  // The CPU block of a GPU run; null in a CPU run, which shares run_memory.
  std::unique_ptr<PressureBuffers> buffers;
};

// Builds the buffers of `sizes` on `run_on` in memory of exactly the estimate's bytes: for RunOn::kCpu one block
// passed as both memories, otherwise one block on the GPU and one on the CPU.
//
// Units: bytes, for the blocks.
// Fails: as BuildPressureBuffers, and kRunOnCallFailed, or kOutOfMemory (magnitude: the bytes asked), when a block
//   cannot be reserved.
std::expected<PressureBuffersHeld, PressureFailure> BuildHeldPressureBuffers(const BufferSizes& sizes, RunOn run_on);

// The field words of a value: the bytes of each field in declaration order, as 64-bit words, with padding skipped. Two
// values are identical exactly when their words are equal, a double to the bit. Padding bytes of a struct are never
// read, because they are not defined.
//
// Words: a double is its bit pattern; an integer or an enum is its value widened to 64 bits (a signed one as a signed
//   value); a place index is its value; a Vec3 is 3 words and a Mat3 is 9, from xx across the first line to zz.
// Example: ToFieldWords(CellGeometry) is 6 words: the bits of the five doubles, then content. Two values with the same
//   fields and different padding give the same 6 words.
// Words per value: PressureFailure 5 (error, cell_index, face_piece_index, magnitude, limit), CellGeometry 6,
//   FacePieceGeometry 6, CellEquation 8, CellConnection 11, PressureBlob 5, FreeSolidPush 8, FreeSolidInertia 10,
//   MaterialBoundary 4, BlockingMaterialFace 6, SealedGasBlob 7.
// The overload of a span gives the words of each value in order, the words of one value after those of the one before:
//   the words of an array over a range.
std::vector<std::uint64_t> ToFieldWords(const PressureFailure& failure);
std::vector<std::uint64_t> ToFieldWords(const CellGeometry& value);
std::vector<std::uint64_t> ToFieldWords(const FacePieceGeometry& value);
std::vector<std::uint64_t> ToFieldWords(const CellEquation& value);
std::vector<std::uint64_t> ToFieldWords(const CellConnection& value);
std::vector<std::uint64_t> ToFieldWords(const PressureBlob& value);
std::vector<std::uint64_t> ToFieldWords(const FreeSolidPush& value);
std::vector<std::uint64_t> ToFieldWords(const FreeSolidInertia& value);
std::vector<std::uint64_t> ToFieldWords(const MaterialBoundary& value);
std::vector<std::uint64_t> ToFieldWords(const BlockingMaterialFace& value);
std::vector<std::uint64_t> ToFieldWords(const SealedGasBlob& value);

template <typename Value>
std::vector<std::uint64_t> ToFieldWords(std::span<const Value> values) {
  std::vector<std::uint64_t> words;
  for (const Value& value : values) {
    for (const std::uint64_t word : ToFieldWords(value)) {
      words.push_back(word);
    }
  }
  return words;
}

}  // namespace fluidity::pressure
