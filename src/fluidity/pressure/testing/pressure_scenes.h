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
//   A scene can also be given by a function of position: BuildSurfaceFromFunction and BuildSolidFromFunction write the
//   distance to the liquid surface and the solid geometry of the whole grid from a function, and BuildEmptySnapshot
//   gives a snapshot whose every cell is solid.
// Owns:    BuildBoxGrid, BuildTwoLevelGrid, BuildTallBoxGrid, CountBlocksInLargestLayer, CellEighthParticles,
//          DropShape, MaterialSplit, BuildCellEighthParticles, BuildLayeredCellEighthParticles, PressureBuffersHeld,
//          BuildHeldPressureBuffers, ComputeRunOnBytesOfSizes, ToFieldWords, SurfaceDistanceFunction,
//          SolidNormalVelocityFunction, SurfaceArrays, BuildSurfaceFromFunction, BuildOneMaterialSurfaceFromFunction,
//          TwoLiquidSurfaces, BuildTwoLiquidSurfaces, SolidArrays, BuildSolidFromFunction, DistanceToOpenTopBox,
//          SnapshotArrays, BuildEmptySnapshot, kEquationStepDuration, kEquationStepTry, kEquationDensity,
//          kEquationGravity, EquationSceneArrays, BuildEquationSceneArrays, BuildTurnedBoxInertia, EquationScene,
//          BuildHydrostaticColumn, BuildOneCellScene, BuildMixedSizeScene, EquationSceneFunctions,
//          BuildEquationSceneFromFunctions, BuildBlockingMaterialFacesForTest, TwoCellFixture, BuildTwoCellFixture,
//          BuildTwoCellFixtureInTallGrid, SolvedScene, SceneSolver, BatchedTolerance, CheckWithinBatchedTolerance,
//          CheckSameBatchedRun, CompareBatchedWithOnePiece
// Uses:    CPU-only guard (base/cpu_only.h), Vec3, RunOn, RunMemory, TestGrid, GridFailure, CellCoord,
//          StaggeredGrid, DomainBox, MaterialParticlesSettings, TestParticles, ParticlesTry, ParticlesFailure,
//          BufferSizes, PressureBuffers, PressureFailure, CellGeometry, FacePieceGeometry, CellEquation,
//          CellConnection, PressureBlob, FreeSolidPush, FreeSolidInertia, MaterialBoundary, BlockingMaterialFace,
//          SealedGasBlob, EquationInputs (pressure/pressure_equations.h), SurfaceDistances, SolidCoverage
//          (pressure/liquid_surface.h), DistancesAtCurvaturePoints
//          (pressure/surface_tension.h), GeometrySnapshot (pressure/geometry_snapshot.h), CornerValues, CellValues,
//          FaceValues (grid/grid_values.h), Axis
// Implementation uses: BuildTestGrid (grid/testing/grid_support.h), BuildTestParticles, kTestMaxParticleCount
//          (particles/testing/particles_support.h), BuildPressureBuffers, BuildPressureMemoryEstimate
//          (pressure/pressure_memory_estimate.h), ComputeCornerPosition (grid/cell_corners.h), ComputeCellCenter,
//          ComputeFacePosition (grid/grid_tables.h), ComputeIsCurvatureCell (pressure/distance_to_surface_steps.h),
//          FindLiquidSurface (pressure/liquid_surface.h)
// Used by: the tests of the pressure module (the library fluidity_pressure_test_support), never the library itself
// Read:    docs/method-paper/fluidity-method.typ <sec-liquid-surface>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "fluidity/base/axis.h"
#include "fluidity/base/mat3.h"
#include "fluidity/base/run_memory.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/particles/particles.h"
#include "fluidity/particles/particles_error.h"
#include "fluidity/particles/particles_try.h"
#include "fluidity/particles/testing/particles_support.h"
#include "fluidity/pressure/geometry_snapshot.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/liquid_surface.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/surface_tension.h"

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

// A sphere: its centre, m, and radius, m. A drop of liquid in air, or the cells that hold particles in
// BuildCellEighthParticles.
struct DropShape {
  Vec3 centre{};
  double radius = 0;  // m.
};

// A random offset of each of the 8 particles of a cell, for a cloud that is not a lattice. Each coordinate of each
// particle moves by a value drawn uniformly from [-amplitude_in_cell_widths, +amplitude_in_cell_widths] widths of the
// cell, from a generator that only the seed and the order of the cells decide (the same bits on every platform).
struct EighthJitter {
  // Widths of the cell; 0 is the lattice. At most 0.25, so a particle stays inside its cell or on its boundary.
  double amplitude_in_cell_widths = 0;
  std::uint64_t seed = 0;
};

// Particles with the memory they live in and one open try that holds them grouped. `owner` is declared first, so the
// try is destroyed first, as the try requires. Move-only.
struct CellEighthParticles {
  std::unique_ptr<particles::TestParticles> owner;
  particles::ParticlesTry particles_try;
  std::size_t particle_count = 0;  // 8 for each cell that holds particles.
};

// Two liquids in layers: the particles of BuildCellEighthParticles whose z is at or above `upper_from_height` go to
// material 1 instead of material 0, with the mass per volume `upper_density`.
struct MaterialSplit {
  double upper_from_height = 0;  // m, world z. A particle's own z decides, not its cell's.
  double upper_density = 0;  // kg/m3, the mass of a particle of material 1 per its volume.
};

// Builds 8 particles in every active cell whose centre is below `z_limit`, or, when `drops` is not empty, in every
// active cell whose centre is inside a drop (distance to the drop's centre below its radius; `z_limit` is then not
// read), and adds them to material 0 of `materials`, then groups them. The try is left open: no CommitTry.
//
// Method: cells in the order of the grid's cell places, so the 8 particles of a cell have consecutive ids. Particle e
//   of a cell, e = 0..7, sits at the cell centre plus (w/4) (sx, sy, sz), with sx = -1 or +1 for bit 0 of e being 0 or
//   1, sy for bit 1 and sz for bit 2, w the width of the cell. Its size level is the cell's, its volume w^3 / 8 m3,
//   its mass 1,000 kg/m3 times that volume, volume ratio 1 and velocity zero. The ids are 1, 2, 3, ... in the order of
//   adding. With a `jitter` above 0 each coordinate of each particle is moved as EighthJitter says (the draws go in the
//   order of the cells, then e, then x, y, z). On the GPU the particles are built as the GPU tests of the particles
//   build them, and `staggered_grid` is a GPU grid while `grid_on_cpu` is the same grid built on the CPU, which gives
//   the cells; a null `grid_on_cpu` means `staggered_grid`, which must then be on the CPU. With a `material_split`
//   the particles at or above its height go to material 1, as BuildLayeredCellEighthParticles says.
// Units: m, world, for z_limit.
// Example: the box grid of 4 x 4 x 4 cells of 0.5 m and z_limit 1.0 m hold the cells with centre z 0.25 and 0.75 m:
//   2 layers of 16 cells, so 32 cells and 256 particles.
// Requires: `materials` is not empty, and material 0 has one ingredient and carries no array beyond the common ones
//   (springy deformation, permanent volume change, plate side).
// Fails: kRunOnCallFailed  `run_on` is RunOn::kGpu and no GPU can run
//        kBadInput         `materials` is empty, material 0 does not fit the Requires, `staggered_grid` is a GPU
//                          grid and `grid_on_cpu` is null, the jitter amplitude is not in [0, 0.25], or a
//                          `material_split` is given and material 1 does not fit the Requires or its density is not
//                          above 0
//        (others)          the failure of BuildTestParticles, BuildTry, AddParticles or GroupParticlesByBlock
std::expected<CellEighthParticles, particles::ParticlesFailure> BuildCellEighthParticles(
    RunOn run_on,
    const grid::StaggeredGrid& staggered_grid,
    double z_limit,
    std::span<const particles::MaterialParticlesSettings> materials,
    const grid::StaggeredGrid* grid_on_cpu = nullptr,
    std::span<const DropShape> drops = {},
    const EighthJitter& jitter = EighthJitter(),
    const std::optional<MaterialSplit>& material_split = std::nullopt
);

// Builds 8 particles in every active cell of the CPU grid `staggered_grid` whose centre is below `z_limit`, as
// BuildCellEighthParticles does (no drops, no jitter), with the particles at or above `split.upper_from_height` in
// material 1 and the others in material 0. All of material 0 is added before material 1, so the ids of material 0 come
// first. A particle's own z decides its material, not its cell's.
// Example: cells of 0.05 m up to z_limit 0.6 m and a split at 0.25 m: the particles at z 0.2375 m and below are water
//   (material 0), those at 0.2625 m and above oil (material 1).
// Requires: as BuildCellEighthParticles, and material 1 of `materials` also has one ingredient and no array beyond the
//   common ones; `split.upper_density` is above 0.
// Fails: kBadInput  `materials` has fewer than 2 entries, a material does not fit the Requires, the split density is
//                   not above 0, or `staggered_grid` is a GPU grid; otherwise as BuildCellEighthParticles.
std::expected<CellEighthParticles, particles::ParticlesFailure> BuildLayeredCellEighthParticles(
    const grid::StaggeredGrid& staggered_grid,
    double z_limit,
    std::span<const particles::MaterialParticlesSettings> materials,
    const MaterialSplit& split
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

// The bytes of the run's own memory (MemoryWhere::kRunOn) that the buffers of `sizes` take on the CPU, each piece
// rounded as BuildHeldPressureBuffers rounds it: the pieces that stay whole on the processor and the loaded piece, not
// the arrays streamed from CPU memory (MemoryWhere::kCpu). The estimate is the CPU's: a GPU run lists more entries
// (the ladder lists, the free-solid arrays), so what holds for these bytes is shown for the CPU layout only.
// Units: bytes.
// Example: with `max_loaded_blocks` 0 every array is in the run's memory; with it above 0 the streamed arrays count
//   at the loaded piece's size.
std::uint64_t ComputeRunOnBytesOfSizes(const BufferSizes& sizes);

// The field words of a value: the bytes of each field in declaration order, as 64-bit words, with padding skipped. Two
// values are identical exactly when their words are equal, a double to the bit. Padding bytes of a struct are never
// read, because they are not defined.
//
// Words: a double is its bit pattern; an integer or an enum is its value widened to 64 bits (a signed one as a signed
//   value); a place index is its value; a Vec3 is 3 words and a Mat3 is 9, from xx across the first line to zz.
// Example: ToFieldWords(CellGeometry) is 8 words: the bits of the six doubles, then content and has_surface_curvature.
//   Two values with the same fields and different padding give the same 8 words.
// Words per value: PressureFailure 5 (error, cell_index, face_piece_index, magnitude, limit), CellGeometry 8,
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

// A distance to the liquid surface as a function of position, in m, world, for a test input such as a plane or a
// sphere. `context` is the pointer the caller gave the builder, passed back unchanged.
using SurfaceDistanceFunction = double (*)(Vec3 position, const void* context);

// The solid velocity along +axis at a face place, in m/s, as a function of the place's position (m, world, from
// grid::ComputeFacePosition) and its axis. `context` is passed back unchanged.
using SolidNormalVelocityFunction = double (*)(Vec3 face_position, Axis axis, const void* context);

// The distance to the surface written for a whole grid, with the memory it lives in. Move-only. The arrays are held on
// the heap, so a SurfaceDistances from distances() stays valid when the object is moved, until it is destroyed. After
// a move the moved-from object holds no arrays and must not be read.
struct SurfaceArrays {
  struct Stored {
    grid::CornerValues<double> at_corners;  // m, every lattice place (125 per block) of every block of the grid.
    grid::CellValues<double> at_centers;  // m, every cell place (64 per block) of every block, active or not.
    // One entry per curvature cell, ascending cell place; empty when surface_tension_max was 0.
    std::vector<DistancesAtCurvaturePoints> around_surface_cells;
    bool has_curvature_points = false;  // Whether surface_tension_max was above 0.
    // The material the field belongs to: kAllLiquidMaterials for BuildSurfaceFromFunction, else the index it was given.
    std::uint32_t material_index = kAllLiquidMaterials;
  };

  std::unique_ptr<RunMemory> run_memory;  // Declared first, so it is destroyed after the arrays that are pieces of it.
  std::unique_ptr<Stored> stored;  // The arrays; never null in an object a builder returned.

  // The record the stages read, over the arrays above.
  [[nodiscard]] SurfaceDistances distances() const;
};

// Writes the distance to the liquid surface of `staggered_grid` from `distance_to_surface`, to compare a stage with an
// exact value, with no particles.
//
// Method: every corner place of every block, from grid::ComputeCornerPosition (the grid's position rule, so every
//   place of one point holds the same bits), including the places no cell of the block touches and the places of the
//   border blocks; every cell place of every block at grid::ComputeCellCenter; and, when `surface_tension_max` is above
//   0, the 18 curvature points of each curvature cell of the rule kLiquidBesideAir of distance_to_surface_steps.h, a
//   liquid cell (centre distance below 0) that touches air (centre distance at or above 0) or the grid edge across any
//   part of a side, or an air cell that touches liquid, at the cell's centre plus the offset of
//   ToCurvaturePointOffset times the cell's width. The
//   function's value is stored as given at the corners and centres (it is not capped at 2 cell widths as the particle
//   search caps it), and capped at the curvature points by the formula builder
//   (kFormulaPointCapInWidths, 3 widths of the cell's own size level), so a test sees the cut that production
//   sees.
// Units: m, world, for positions and distances; N/m for `surface_tension_max`.
// Order: ascending corner place, ascending cell place; the curvature cells by ascending cell place.
// Requires: `staggered_grid` is on the CPU. `distance_to_surface` is a function that gives a finite value at every
//   position it is asked for; `context` is whatever it reads.
// Fails: kBadInput        `distance_to_surface` is null, `surface_tension_max` is negative or not finite, or the grid
//                         is on the GPU
//        kInternalFault   the curvature-cell rule of distance_to_surface_steps.h reported a failure (a PressureError
//                         is not mapped; it becomes this error)
//        (others)         the failure of building the arrays: kOutOfMemory, kRunOnCallFailed
std::expected<SurfaceArrays, grid::GridFailure> BuildSurfaceFromFunction(
    const grid::StaggeredGrid& staggered_grid,
    SurfaceDistanceFunction distance_to_surface,
    const void* context,
    double surface_tension_max
);

// Writes the distance to the surface of one liquid material of `staggered_grid` from `distance_to_surface`, as
// BuildSurfaceFromFunction writes the all-liquids field, with the field of a one-material call of
// ComputeDistanceToSurface: its distances() carry `material_index`, and the curvature cells, when `surface_tension_max`
// is above 0, are the cells whose centre distance is below 2 cell widths of their own in magnitude, on both sides of
// the zero (the rule of a material index), not only the liquid cells beside air.
//
// Units: m, world, for positions and distances; N/m for `surface_tension_max`.
// Requires: as BuildSurfaceFromFunction; `material_index` is not kAllLiquidMaterials.
// Fails: kBadInput        `material_index` is kAllLiquidMaterials; the failures of BuildSurfaceFromFunction
std::expected<SurfaceArrays, grid::GridFailure> BuildOneMaterialSurfaceFromFunction(
    const grid::StaggeredGrid& staggered_grid,
    std::uint32_t material_index,
    SurfaceDistanceFunction distance_to_surface,
    const void* context,
    double surface_tension_max
);

// The three distance fields of oil over water: the all-liquids field and the field of each material.
struct TwoLiquidSurfaces {
  SurfaceArrays all_liquids;  // Both liquids together: a plane at the top, kAllLiquidMaterials, no curvature cells.
  SurfaceArrays low_material;  // Water, material 0: the plane z = boundary_height, negative below it.
  SurfaceArrays high_material;  // Oil, material 1: negative between the boundary and the top.
};

// Writes the fields of water (material 0) from the floor up to `boundary_height` and oil (material 1) from there up to
// `top_height`, with air above, on any grid, from exact planes and no particles.
//
// Method: the water field is z - boundary_height; the oil field is the larger of boundary_height - z and
//   z - top_height, negative inside the oil layer; the all-liquids field is z - top_height, since the boundary of the
//   two liquids is not a surface of the liquid. The two material fields are written as
//   BuildOneMaterialSurfaceFromFunction with a surface tension above 0, so they carry curvature points; the all-liquids
//   field has none. The boundary distance of the two, (water - oil) / 2, is z - boundary_height up to the height
//   (boundary_height + top_height) / 2, and (top_height - boundary_height) / 2 above it, where the oil's field is
//   z - top_height; a test reads it below that height only.
// Units: m, world.
// Example: a box of 0.05 m cells, boundary_height 0.2375 m: the cells with centre z = 0.225 m and 0.275 m have boundary
//   distances -0.0125 m and 0.0375 m, so a face piece between them has low_share 0.25.
// Requires: `staggered_grid` is on the CPU; both heights are finite and boundary_height < top_height.
// Fails: kBadInput        a height that is not finite, boundary_height at or above top_height, or the grid on the GPU
//        (others)         the failures of BuildSurfaceFromFunction
std::expected<TwoLiquidSurfaces, grid::GridFailure>
BuildTwoLiquidSurfaces(const grid::StaggeredGrid& staggered_grid, double boundary_height, double top_height);

// The solid geometry written for a whole grid, with the memory it lives in. Move-only, as SurfaceArrays: a
// SolidCoverage from coverage() stays valid when the object is moved, until it is destroyed.
struct SolidArrays {
  struct Stored {
    grid::CornerValues<double> distance_to_solid;  // m, every lattice place of every block.
    // m/s along +axis, every face place (240 per block) of every block.
    grid::FaceValues<double> solid_normal_velocity;
  };

  std::unique_ptr<RunMemory> run_memory;  // Declared first, so it is destroyed after the arrays.
  std::unique_ptr<Stored> stored;  // The arrays; never null in an object a builder returned.

  // The record the stages read, over the arrays above.
  [[nodiscard]] SolidCoverage coverage() const;
};

// Writes the solid distance and the solid velocity of `staggered_grid` from two functions of position.
//
// Method: every lattice place of every block, from grid::ComputeCornerPosition, as BuildSurfaceFromFunction writes the
//   corners; every face place of every block, whatever its kind, at grid::ComputeFacePosition with the place's axis.
//   A null `normal_velocity` writes 0 at every face place.
// Units: m, world, for positions and the distance; m/s for the velocity.
// Requires: `staggered_grid` is on the CPU; the functions give finite values.
// Fails: kBadInput        `distance_to_solid` is null, or the grid is on the GPU
//        (others)         the failure of building the arrays: kOutOfMemory, kRunOnCallFailed
std::expected<SolidArrays, grid::GridFailure> BuildSolidFromFunction(
    const grid::StaggeredGrid& staggered_grid,
    SurfaceDistanceFunction distance_to_solid,
    SolidNormalVelocityFunction normal_velocity,
    const void* context
);

// The distance to the walls of an open-top box, as a SurfaceDistanceFunction. `context` is a `const
// contact::DomainBox*` whose low corner and high corner give the box: the floor is the rectangle at z =
// low_corner.z, the four side walls rise from it to z = high_corner.z, and the top is open.
//
// Method: the Euclidean distance to the nearest of the five rectangles (floor and four walls, each of no thickness):
//   the point is moved to the nearest point of the rectangle, and the length of the move is the distance.
// Units: m, world.
// Example: for the box [0, 1] m on each axis, the centre of the floor and any point of a wall give 0, the centre of the
//   box gives 0.5 m, and the point {0.5, 0.5, 2} m above the open top gives sqrt(1.25) m, the distance to the rim of
//   a side wall.
// The value is never negative: it is 0 on a wall and positive everywhere else, inside the box and outside it, because
//   the walls have no thickness and so no inside.
// Requires: `context` points to a box whose high corner is above its low corner on each axis. The walls lie on lattice
//   planes, at positions that origin + k x width gives exactly (for example, the grid's own edges). A wall between
//   lattice planes, or off a plane by round-off, blocks nothing: a face is blocked only when the four corners of its
//   open part read exactly 0, and a corner that reads 5.6e-17 m leaves the face fully open.
double DistanceToOpenTopBox(Vec3 position, const void* context);

// A geometry snapshot with the arrays it points at and the mark kept beside them. Move-only. The arrays and the kept
// mark are held on the heap, so a GeometrySnapshot from snapshot() stays valid when the object is moved, until it is
// destroyed.
struct SnapshotArrays {
  struct Stored {
    grid::CellValues<CellGeometry> cells;
    grid::FaceValues<FacePieceGeometry> face_pieces;
    std::uint64_t arrays_step_try = 0;  // The kept mark the snapshot points at; readers compare it with `step_try`.
  };

  std::unique_ptr<RunMemory> run_memory;  // Declared first, so it is destroyed after the arrays.
  std::unique_ptr<Stored> stored;  // The arrays and the kept mark; never null in an object a builder returned.
  double step_duration = 0;  // s.
  std::uint64_t step_try = 0;  // The try the snapshot claims to describe; a reader accepts it when it equals the mark.
  grid::GridVersion grid_version{};  // The version of the grid the arrays were built for.

  // The snapshot of the arrays above.
  [[nodiscard]] GeometrySnapshot snapshot() const;
};

// Builds the snapshot of a try that found no liquid: every cell is CellContent::kSolid with zero volumes, every face
// piece is the default FacePieceGeometry (no open area, no liquid), and the kept mark is `step_try`, so a reader
// accepts it.
//
// Units: s, for `step_duration`. The snapshot's step_start_time is 0 s, its surface_tension_step_limit is +infinity and
//   its viscosity arrays are null.
// Requires: `staggered_grid` is on the CPU; `step_try` is not 0 (0 means "no valid arrays").
// Fails: kBadInput        `step_try` is 0, or the grid is on the GPU
//        (others)         the failure of building the arrays
std::expected<SnapshotArrays, grid::GridFailure>
BuildEmptySnapshot(const grid::StaggeredGrid& staggered_grid, double step_duration, std::uint64_t step_try);

// The step of the equation scenes, in s, and the step_try of their geometry.
inline constexpr double kEquationStepDuration = 1e-3;
inline constexpr std::uint64_t kEquationStepTry = 9;
inline constexpr double kEquationDensity = 1000.0;  // kg/m3: the mixture density of every cell of the equation scenes.
inline constexpr double kEquationGravity = 9.81;  // m/s2: the pull of the hydrostatic column.

// The arrays that EquationInputs points at, with the memory they live in, for a scene whose grid is on the CPU.
// Move-only. A freshly built set holds: velocity_before_pressure 0 m/s on every face place, mixture_density
// kEquationDensity on every cell place, bulk_stiffness +infinity, carried_pressure and added_volume_rate 0, no material
// boundary, no free solid, surface_tension_with_air 0 and lightest_density kEquationDensity. A test changes the values
// it needs before it calls inputs().
struct EquationSceneArrays {
  std::unique_ptr<RunMemory> run_memory;  // Declared first, so it is destroyed after the arrays that are pieces of it.
  grid::FaceValues<double> velocity_before_pressure;  // m/s along +axis.
  grid::CellValues<double> mixture_density;  // kg/m3.
  grid::CellValues<double> bulk_stiffness;  // Pa.
  grid::CellValues<double> carried_pressure;  // Pa.
  grid::CellValues<double> added_volume_rate;  // m3/s.
  std::vector<MaterialBoundary> material_boundaries;  // Sorted by face_piece_index.
  std::vector<FreeSolidPush> free_solid_pushes;  // Sorted by solid_index, then equation_index.
  std::vector<FreeSolidInertia> free_solids;
  double surface_tension_with_air = 0;  // N/m.
  double lightest_density = kEquationDensity;  // kg/m3.

  // The inputs of a call over the whole of `staggered_grid` and `geometry`: the pointers and spans of the members, and
  // for the rest the defaults of EquationInputs (no pockets, no gas, no gas group lists).
  [[nodiscard]] EquationInputs
  inputs(const grid::StaggeredGrid& staggered_grid, const GeometrySnapshot& geometry) const;
};

// Builds the arrays of EquationSceneArrays for `staggered_grid`, with the values it lists.
// Requires: `staggered_grid` is on the CPU.
// Fails: kBadInput when the grid is on the GPU; the failure of building the arrays: kOutOfMemory.
std::expected<EquationSceneArrays, grid::GridFailure> BuildEquationSceneArrays(
    const grid::StaggeredGrid& staggered_grid
);

// The free solid of the equation scenes: a box 0.1 m wide of 0.5 kg whose principal inertia 8.3333e-4, 1.0e-3 and
// 1.2e-3 kg m2 is turned by 30 degrees about z (R diag(...) R^T). Mass in kg, inertia_at_start in kg m2, world axes.
FreeSolidInertia BuildTurnedBoxInertia();

// A scene of the pressure equations on a CPU grid: the grid, the distance fields, the buffers, the geometry of one try
// (FindLiquidSurface, step_duration kEquationStepDuration, step_try kEquationStepTry, no surface tension) and the input
// arrays. Built by BuildHydrostaticColumn and BuildMixedSizeScene; held by a unique_ptr, so the pointers inside stay
// valid. A test may change the arrays before inputs().
struct EquationScene {
  explicit EquationScene(grid::TestGrid moved_test_grid) : test_grid(std::move(moved_test_grid)) {
  }

  grid::TestGrid test_grid;
  SurfaceArrays surface;  // The distance to the liquid surface, from a function of position.
  SolidArrays solid;  // The distance to the solids and their velocity, from functions of position.
  PressureBuffersHeld held;  // Built for the grid's blocks.
  GeometrySnapshot geometry;  // Of the buffers' arrays.
  EquationSceneArrays arrays;

  // The inputs of a call over the whole grid.
  [[nodiscard]] EquationInputs inputs() const {
    return arrays.inputs(test_grid.grid, geometry);
  }
};

// The room that the buffers of a scene keep for blocking-material faces and sealed gas blobs: BufferSizes of the same
// names. 0 (the default) gives no room.
struct CouplingRoom {
  std::uint32_t max_blocking_material_faces = 0;
  std::uint32_t max_sealed_gas_blobs = 0;
  // Cell blocks of the loaded piece of the batched layout; 0 gives buffers in one piece. Above 0 the scene's buffers
  // are in the batched layout, built for the grid's blocks and cut for the grid (ApplySolveBatches) after the geometry
  // is found, so a test can run the calls batch by batch on the same inputs.
  std::uint32_t max_loaded_blocks = 0;
  // Doubles of direct-solve factor room, BufferSizes::max_direct_solve_values: 0 gives the room of the layout, 32
  // doubles for each cell place in one piece and 4 in the batched layout. A test that compares the two layouts byte for
  // byte gives both the same number.
  std::uint32_t max_direct_solve_values = 0;
};

// Builds the hydrostatic column: a box open at the top, 4 x 4 cells wide and `layer_count` cells deep, cells of 0.05 m,
// the low corner at {0, 0, 0}, liquid up to the top of the grid. The four side walls and the floor are solid (the
// faces on the grid's sides are closed), the top faces are open to the grid's edge, which is air at atmosphere.
// velocity_before_pressure is -kEquationGravity x kEquationStepDuration on every Z face place: the liquid has fallen
// for one step. Every cell holds liquid; the top layer touches the air across the grid's edge.
//
// Units: m, m/s, s. The depth H of the column is layer_count x 0.05 m.
// Example: layer_count 4: a box of 0.2 m x 0.2 m x 0.2 m, 64 liquid cells in 1 cell block, velocity -0.00981 m/s on the
//   Z faces. At rest the pressure at a cell centre is rho g (H - z), 1000 x 9.81 x (0.2 - 0.025) Pa in the lowest
//   layer.
// With `room.max_loaded_blocks` above 0 the buffers are in the batched layout and cut for the grid, as for
// BuildEquationSceneFromFunctions; a column of 32 layers is 8 cell blocks in a line, one block in each layer of blocks.
// Requires: layer_count is 1 or more.
// Fails: kBadInput        layer_count below 1
//        kRunOnCallFailed `run_on` is RunOn::kGpu: the GPU twin of a scene is not built
//        (others)         the failure of a builder (mapped from the grid's or the buffers'), or of FindLiquidSurface
std::expected<std::unique_ptr<EquationScene>, PressureFailure>
BuildHydrostaticColumn(RunOn run_on, std::int32_t layer_count, CouplingRoom room = {});

// Builds the one-cell scene: a grid of 1 x 1 x 1 cells of 1 m (cell {0, 0, 0}, low corner at {0, 0, 0}), full of
// liquid, with no solid. All six face pieces of the cell are open over their whole area (1 m2) to the air beyond the
// grid's edge, which is at atmosphere. Every velocity is 0 and every density is kEquationDensity.
//
// Example: 1 equation and 6 connections; the low x face piece joins the grid's edge (the low end) to the cell.
// Fails: kRunOnCallFailed `run_on` is RunOn::kGpu; otherwise as BuildHydrostaticColumn.
std::expected<std::unique_ptr<EquationScene>, PressureFailure> BuildOneCellScene(RunOn run_on);

// Builds the mixed-size scene with solids, the case of the equation tests. The grid is BuildTwoLevelGrid with big cells
// of 0.1 m, `big_cell_count` of them from {0, 0, 0}, and the big cells whose centre lies in [0.2, 0.4)^2 x [0.2, 0.4 +
// h) split into small cells of 0.05 m. The liquid is below the plane z = 0.33 + h (the distance z - 0.33 - h), the
// solid is the half space (x + z - 0.12 - h) / sqrt(2) < 0 at rest, every cell has density kEquationDensity, and the
// free solid of BuildTurnedBoxInertia has 3 hand pushes, on the first 3 liquid cells in ascending cell place that the
// solid cuts (else the first liquid cells): force_per_pressure {0.01 (k + 1), 0, 0.02} N/Pa and torque_per_pressure {0,
// 0.001 (k + 1), 0} N m/Pa for the k-th push, solid_index 0. "The mixed-size scene" of the tests is big_cell_count {4,
// 4, 4} and height_offset 0.
//
// Numbers of the mixed-size scene {4, 4, 4}, h = 0 (measured; pressure_scenes.test.cc and pressure_equations.test.cc
// check them):
//   2 cell blocks and 120 cells: 56 of size level 0 (0.1 m) and 64 of size level 1 (0.05 m, the 8 big cells of
//   [0.2, 0.4)^3 split). 92 cells hold liquid (kLiquid) and 28 hold air; none is kSolid. The solid cuts 12
//   of the liquid cells, and 16 liquid cells (surface cells) hold some air. The equations of the scene: 92 equations
//   and 340 connections. The 3 pushes are on the equations 0, 1 and 4, the first 3 cells that the solid cuts.
// Units: m for lengths and `height_offset`.
// Requires: each big_cell_count entry is 1 or more; height_offset is finite.
// Fails: as BuildHydrostaticColumn, with kBadInput for a count below 1 or a height_offset that is not finite.
std::expected<std::unique_ptr<EquationScene>, PressureFailure>
BuildMixedSizeScene(RunOn run_on, grid::CellCoord big_cell_count, double height_offset, CouplingRoom room = {});

// The functions of position that give a scene its liquid surface and its solids, each with its context.
struct EquationSceneFunctions {
  SurfaceDistanceFunction distance_to_surface = nullptr;
  const void* surface_context = nullptr;
  SurfaceDistanceFunction distance_to_solid = nullptr;
  // Null: every solid is at rest.
  SolidNormalVelocityFunction solid_normal_velocity = nullptr;
  const void* solid_context = nullptr;
};

// Builds an equation scene on a CPU grid from two functions of position: the distance to the liquid surface and the
// distance to the solids, with the solid's velocity from a third. The geometry is FindLiquidSurface of both fields
// with step_duration kEquationStepDuration and step_try kEquationStepTry, no surface tension. The arrays are those of
// BuildEquationSceneArrays. A scene of a blocking material (a snow layer) puts the material in the solid field, a
// liquid cell on one side of it and a solid cell on the other.
//
// Units: m for the distances, m/s along +axis for the velocity.
// Requires: `test_grid` is on the CPU; `functions.distance_to_surface` and `functions.distance_to_solid` give finite
//   values at every position, and their planes lie on lattice planes where a piece is to be blocked (see
//   DistanceToOpenTopBox). `functions.solid_normal_velocity` may be null (every solid at rest). `room` is the room of
//   the buffers for blocking-material faces and sealed gas blobs.
// Fails: kBadInput `test_grid` is on the GPU; otherwise the failure of a builder, as BuildHydrostaticColumn.
std::expected<std::unique_ptr<EquationScene>, PressureFailure> BuildEquationSceneFromFunctions(
    grid::TestGrid test_grid,
    const EquationSceneFunctions& functions,
    CouplingRoom room = {}
);

// Lists the blocking-material faces of a snapshot: every Z face piece between two cells that is closed (open area 0)
// and has a liquid cell on one end and a solid cell on the other, which is what a light material that the liquid rests
// on or carries looks like in a scene whose material lies in the solid field. Each face has material set 0, the
// piece's whole area as blocked_area, `face_mass` and `velocity` (the velocity before pressure) and no coverage
// volume rate.
//
// Units: kg for `face_mass`, m/s along +axis for `velocity`, m2 for the area.
// Order: ascending face place, so ascending face_piece_index, as EquationInputs::blocking_material_faces needs.
// Requires: `snapshot` is a snapshot of `staggered_grid`, which is on the CPU; `face_mass` is above 0 and finite;
//   `velocity` is finite.
// Fails: returns an empty list when `staggered_grid` is not on the CPU or `snapshot` has no arrays.
std::vector<BlockingMaterialFace> BuildBlockingMaterialFacesForTest(
    const grid::StaggeredGrid& staggered_grid,
    const GeometrySnapshot& snapshot,
    double face_mass,
    double velocity
);

// The two-cell fixtures with a hand-written geometry: the places of what a test reads or changes, and the scene.
struct TwoCellFixture {
  std::unique_ptr<EquationScene> scene;  // Not built into equations yet: a test calls BuildPressureEquations.
  grid::CellPlaceIndex large_cell{.value = grid::kNoIndex};  // L, size level 0, 1 m wide, volume 1 m3.
  grid::CellPlaceIndex small_cell{.value = grid::kNoIndex};  // S, size level 1, 0.5 m wide, volume 0.125 m3.
  grid::FacePlaceIndex large_small_face{.value = grid::kNoIndex};  // The face piece between L (low) and S (high).
  grid::FacePlaceIndex outlet_face{.value = grid::kNoIndex};  // The low Y face piece of S, to the grid's edge.
  // The low X face piece of L, closed, with a solid volume rate; fixture 1 only.
  grid::FacePlaceIndex closed_low_x_face{.value = grid::kNoIndex};
};

// Builds the two-cell fixture 1 or 2 of the analytic tests (`main:docs/adaptivity/native-pressure-boundaries.md` and
// `main:docs/adaptivity/adaptive-pressure-graph-inputs.md`). The grid is BuildTwoLevelGrid of 2 x 1 x 1 big cells of 1
// m from {0, 0, 0}, the second split into small cells of 0.5 m; L is the big cell at {0, 0, 0}, S the small cell at {2,
// 0, 0}. Only L and S hold liquid (every other active cell is air with no open face piece, so it touches no
// connection); density 1 kg/m3, step duration 1 s, no bulk stiffness limit (no squeeze), velocity before pressure 0 on
// every face place.
//
// Fixture 1: the face piece L-S has open area 0.25 m2 (all of it) and pressure distance 0.75 m; the low Y face piece of
//   S has full area 0.25 m2, open area 0.125 m2, pressure distance 0.25 m, solid volume rate +0.0625 m3/s and reference
//   pressure 1 Pa; the low X face piece of L is closed (open area 0) with solid volume rate +0.125 m3/s. Pressures
//   1.75 Pa in L and 1.375 Pa in S; velocity +0.5 m/s on the L-S piece and -1.5 m/s on the low Y piece of S.
// Fixture 2: as 1, but the L-S piece has open area 0.125 m2 and solid volume rate +0.0625 m3/s (towards S), the low Y
//   piece of S is open over 0.25 m2 with no solid volume rate, L has no solid volume rate there (its low X piece is
//   closed with no rate), and L has an added volume rate of 0.09375 m3/s. Pressures 1.28125 Pa in L and 1.09375 Pa in
//   S; velocity +0.25 m/s on the L-S piece and -0.375 m/s on the low Y piece of S.
// The reference pressure of 1 Pa is a surface tension term: sigma_with_air 0.5 N/m times the curvature 2 1/m of S.
// Main's fixture holds a plain pressure of 1 Pa outside the outlet; here an air end beyond the grid's edge has no
// other source of pressure, so both fixtures carry a surface tension term (the equations count it).
// Requires: `fixture` is 1 or 2.
// Fails: kBadInput for another fixture number; otherwise as BuildHydrostaticColumn.
std::expected<TwoCellFixture, PressureFailure> BuildTwoCellFixture(int fixture);

// Builds the two-cell fixture 1 or 2 on two neighbouring cells of BuildTallBoxGrid(RunOn::kCpu, 1, {4, 4, 32}), the
// other cells kSolid: the hand-written geometry, the rates and the reference pressure of BuildTwoCellFixture, with the
// L-S piece on Z. L is the cell {0, 0, 3} and S the cell {0, 0, 4}: they lie in two cell blocks (4 cells to a block, so
// block layers of z 0 to 3 and 4 to 7), and both touch the grid's edge at x 0 and y 0, where the closed piece of L
// (fixture 1) and the outlet piece of S are. The grid is 8 cell blocks in a line, 1 block in each layer. Every cell has
// the width 1 m, so L and S have the volumes of the fixture by hand, not by their width: the volumes, areas and
// distances are the values the fixture writes into the geometry. The pressures are those of BuildTwoCellFixture: 1.75
// and 1.375 Pa in L and S (fixture 1), 1.28125 and 1.09375 Pa (fixture 2).
// `room` is the room of the buffers; with `room.max_loaded_blocks` above 0 they are in the batched layout and cut for
// the grid.
// Requires: `fixture` is 1 or 2.
// Fails: kBadInput for another fixture number; otherwise as BuildHydrostaticColumn.
std::expected<TwoCellFixture, PressureFailure> BuildTwoCellFixtureInTallGrid(int fixture, CouplingRoom room = {});

// What one solve of a scene gave, copied out of its buffers and arrays so that the runs of a scene in different layouts
// compare after the scene is gone.
struct SolvedScene {
  // The discrete results a batched run gives equal to the run in one piece: the counts of the equations, connections
  // and blobs, the class of each blob and the blob of each equation, in the words the scene chooses. A scene with air
  // pockets adds the words of its pocket lists; the scenes of the batched solve tests have none.
  std::vector<std::uint64_t> discrete_words;
  std::vector<double> pressure;  // Pa, by cell place.
  std::vector<double> velocity_after_pressure;  // m/s along +axis, by face place.
  std::vector<double> material_velocity_after_pressure;  // m/s along +axis, one for each blocking-material face.
  std::vector<double> sealed_gas_pressure;  // Pa above the atmosphere, one for each sealed gas blob.
  int iteration_count = 0;
  std::uint32_t free_solid_push_count = 0;  // The pushes of free solids that the equations hold.
  double max_volume_error_rate = 0;  // 1/s: the largest rate of the check that accepted the velocity.
  std::vector<double> blob_pressure_offsets;  // Pa, one for each blob: 0 unless the blob is sealed.
};

// One run of a scene: builds it with buffers in one piece (`max_loaded_blocks` 0) or in the batched layout with a
// loaded piece of that many blocks, solves it and returns what the solve gave. Empty when a build or the solve failed.
using SceneSolver = std::function<std::optional<SolvedScene>(std::uint32_t max_loaded_blocks)>;

// The numbers of the batched tolerance of design 6 for one scene.
struct BatchedTolerance {
  double max_volume_error_rate = 2e-5;  // 1/s: SolveSettings::max_volume_error_rate of the solve.
  double cell_width = 0;  // m: w, the width of the cells of the scene (the largest when there are several).
  double face_density = 0;  // kg/m3: the density at the faces of the scene.
  double pressure_distance = 0;  // m: the pressure distance of the faces of the scene.
  double step_duration = 0;  // s: dt.
};

// Checks that the run of a scene in batches `actual` gave the same results, to the bit, as another run of it
// `expected`, in batches or in the same layout: the discrete words, the pressure, the velocity after pressure, the
// material velocity after pressure, the sealed gas pressure, the pressure offsets of the blobs, the largest volume
// error rate and the iteration count. It does not compare free_solid_push_count.
void CheckSameBatchedRun(const SolvedScene& actual, const SolvedScene& expected);

// Checks one batched run `batched` of a scene against its run in one piece `one_piece` with gtest, as design 6 says:
// the discrete words equal; every velocity within `2 max_volume_error_rate w + 1e-9 max |u|` of the one-piece run, with
// max |u| the largest velocity of that run; every pressure within that bound times `face_density pressure_distance /
// step_duration`. A different size of an array is a failure.
void CheckWithinBatchedTolerance(
    const SolvedScene& batched,
    const SolvedScene& one_piece,
    const BatchedTolerance& tolerance
);

// Solves a scene in one piece and in batches with `max_loaded_blocks` 3, 5 and 7 times `blocks_in_largest_layer`
// (CountBlocksInLargestLayer of its grid), and checks the batched tolerance of design 6 with gtest: the discrete words
// equal; every velocity within `2 max_volume_error_rate w + 1e-9 max |u|` of the one-piece solve, with max |u| the
// largest velocity of that solve; every pressure within that bound times `face_density pressure_distance /
// step_duration`; and the three batched runs identical in every double to the bit and in the iteration count. The
// analytic expectation of a scene, where it has one, is checked by the caller on the one-piece run. A run that fails
// to build or to solve is a failure of the test.
void CompareBatchedWithOnePiece(
    const SceneSolver& solve_scene,
    std::uint32_t blocks_in_largest_layer,
    const BatchedTolerance& tolerance
);

}  // namespace fluidity::pressure
