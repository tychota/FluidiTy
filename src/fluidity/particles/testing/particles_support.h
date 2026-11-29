// Test-only: grids, materials and named sets of particles that the tests of the particles module share.
//
// Purpose: give every particles test the same frame, the same small grids, the same six materials and the same named
//   sets of particles, each written once and checked against the grid it lives on.
//
// Idea: a test of grouping, of the size rule or of a stage needs a grid whose cells it can name and particles whose
//   cell it knows. Every grid here lives in one frame: origin {0,0,0}, biggest cells 1 m wide, 3 size levels (cell
//   widths 1, 0.5 and 0.25 m), and size-level-0 cells x 0..15, y 0..7, z 0..7. Every grid is built with room for 144
//   cell blocks, which is the count of the cascade grid of step 0, the largest one. A named set is a short list of
//   particles at positions written by hand, and the tests find the cell of each one with FindCellAt, so the cell the
//   text names is checked, not assumed. Random numbers come from SplitMix64, whose output the integer arithmetic
//   fixes, so every machine draws the same cloud.
//   Example: the grid of three blocks has the size-level-0 cells x 0..7, y 0..3, z 0..3, with the big cell {4,0,0}
//   split into 8 size-level-1 cells. The six particles on it, added at {5.5,0.5,0.5}, {0.5,0.5,0.5},
//   {4.25,0.25,0.25}, {0.6,0.4,0.5}, {4.75,0.25,0.25} and {1.5,0.5,0.5}, have the ids 1 to 6. Grouped by block they
//   stand in the order 2, 4, 6 | 1 | 3, 5, so group_begin is {0,3,4,6}.
//
// Words:
//   named set    a list of particles at fixed positions, each with a stated cell
//   close eight  the 8 particles of one size level that fill the cell around a point
// Owns:    SplitMix64, kTestSeed, ComputeNext, ComputeNextUnitDouble, kTestSizeLevelCount, kTestGridCellBlocks,
//          kTestMaxParticleCount, BuildTestFrame, BuildBigCellsGrid, BuildCentreSplitGrid, BuildFarSplitGrid,
//          BuildCascadeGrid, BuildThreeBlockGrid, kPointP, kPointQ, BuildSixMaterials, TestParticle,
//          NewParticlesArrays, BuildNewParticlesArrays, TestParticles, BuildTestParticles,
//          BuildSplitParent, BuildEightClose, BuildSixOnThreeBlocks, kSixOnThreeBlocksCount, SixOnThreeBlocksGrouping,
//          BuildSixOnThreeBlocksGrouping, kCloudParticleCount, BuildCloud, BuildSideAndStepPositions, kTestGravity,
//          RunTestStep, ToFieldWords, ApplyCountPassResults, ApplyCommittedCountPass
// Uses:    CPU-only guard (base/cpu_only.h), Mat3, Vec3, RunOn, ParticleSizeLevel, ParticleFields
// (particles/particle_fields.h),
//          MaterialParticlesSettings, Particles (particles/particles.h), NewParticles (particles/add_particles.h),
//          RunMemory (base/run_memory.h), ParticlesFailure (particles/particles_error.h), GridFailure
//          (grid/grid_error.h), GridFrame, GridTables (grid/grid_tables.h), GridVersion (grid/grid_ids.h), TestGrid
//          (grid/testing/grid_support.h), StaggeredGrid (grid/staggered_grid.h), GroupingSettings
//          (particles/group_particles_by_block.h)
// Implementation uses: BuildTestGrid, ToUnitDouble (grid/testing/grid_support.h), ToCellId, ComputeSmallCell
//          (grid/grid_ids.h), FindCellAt, ToSizeLevel, ComputeCellWidth (grid/grid_tables.h)
// Used by: the tests of the particles module (the library fluidity_particles_test_support), never the library itself
// Read:    docs/method-paper/fluidity-method.typ <sec-particles>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <span>
#include <vector>

#include "fluidity/base/mat3.h"
#include "fluidity/base/run_memory.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/particles/add_particles.h"
#include "fluidity/particles/adjust_particle_count.h"
#include "fluidity/particles/group_particles_by_block.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particles.h"
#include "fluidity/particles/particles_error.h"

namespace fluidity::particles {

// A generator of 64-bit numbers from one 64-bit state, the SplitMix64 of Steele, Lea and Flood. Integer arithmetic
// only, so every machine gives the same numbers for the same state.
struct SplitMix64 {
  std::uint64_t state;
};

// The seed of every random set of the particles tests.
inline constexpr std::uint64_t kTestSeed = 20261114;

// Gives the next number of the generator and moves its state.
//
// Method: adds 0x9e3779b97f4a7c15 to the state, then mixes the sum: xor with itself shifted right by 30, times
//   0xbf58476d1ce4e5b9, xor with itself shifted right by 27, times 0x94d049bb133111eb, xor with itself shifted
//   right by 31. All products are modulo 2^64.
// Example: from state 0 the first number is 0xe220a8397b1dcdaf.
std::uint64_t ComputeNext(SplitMix64& generator);

// Gives the next number of the generator as a double in [0, 1): its 53 high bits times 2^-53, as ToUnitDouble of the
// grid tests does. Moves the state by one number.
double ComputeNextUnitDouble(SplitMix64& generator);

// The size levels of the test frame.
inline constexpr int kTestSizeLevelCount = 3;

// The room of every test grid, in cell blocks, and so max_cell_blocks of the particles built on it. The cascade grid of
// step 0 needs exactly this many blocks: 16 of size level 0, 64 of size level 1 and 64 of size level 2.
inline constexpr std::uint32_t kTestGridCellBlocks = 144;

// The most particles one material of the test materials may hold.
inline constexpr std::size_t kTestMaxParticleCount = 4096;

// The frame of every test grid: origin {0,0,0} m, biggest cells 1 m wide, kTestSizeLevelCount size levels.
grid::GridFrame BuildTestFrame();

// Builds the grids below, each of the version and on the processor given, with room for kTestGridCellBlocks cell
// blocks (144). The domain is the size-level-0 cells x 0..15, y 0..7, z 0..7 (16 x 8 x 8 m) unless a grid says
// otherwise. A grid that fails to build gives its GridFailure; a test that gets one fails.

// All cells at size level 0: 1,024 cells in 16 blocks.
std::expected<grid::TestGrid, grid::GridFailure> BuildBigCellsGrid(grid::GridVersion version, RunOn run_on);

// The big cells with x, y and z in 2..5 split once: 512 size-level-1 cells, the other 960 big cells stay.
std::expected<grid::TestGrid, grid::GridFailure> BuildCentreSplitGrid(grid::GridVersion version, RunOn run_on);

// The big cells with x in 10..13 and y, z in 2..5 split once: 512 size-level-1 cells, the other 960 big cells stay.
std::expected<grid::TestGrid, grid::GridFailure> BuildFarSplitGrid(grid::GridVersion version, RunOn run_on);

// One step of a cascade of finer cells: step 0 (A) splits the big cells 1..6 on every axis into size-level-1 cells
// and the 2..5 of those again into size-level-2 cells, step 1 (B) only the first, step 2 (C) none.
// Fails: kBadInput for a step outside 0..2.
std::expected<grid::TestGrid, grid::GridFailure> BuildCascadeGrid(int step, grid::GridVersion version, RunOn run_on);

// The size-level-0 cells x 0..7, y 0..3, z 0..3 with the big cell {4,0,0} split once: 127 big cells and 8 size-level-1
// cells in 3 blocks, in this order: size level 0 (0,0,0), size level 0 (1,0,0), size level 1 (2,0,0).
std::expected<grid::TestGrid, grid::GridFailure> BuildThreeBlockGrid(grid::GridVersion version, RunOn run_on);

// The centre of the 8 cells around which the near particles stand, in the centre-split grid and in the far-split grid:
// P is the corner shared by 8 size-level-1 cells there, Q the same in the far-split grid.
inline constexpr Vec3 kPointP{.x = 3.5, .y = 3.5, .z = 3.5};  // m, world.
inline constexpr Vec3 kPointQ{.x = 11.5, .y = 3.5, .z = 3.5};  // m, world.

// The six materials, with ids 1 to 6 and positions 0 to 5, each limited to kTestMaxParticleCount particles: a liquid,
// a mixture of 3 liquids, snow, a springy solid with a plate side, gas markers and a liquid with a plate side. The
// extra arrays and the count rule are those of the table of the layouts (design 5.1).
std::array<MaterialParticlesSettings, 6> BuildSixMaterials();

// One particle of a named set, with every value a stage needs, in the units of the particle arrays.
struct TestParticle {
  Vec3 position{};  // m, world.
  ParticleSizeLevel size_level{};  // The particle's own size, which may differ from that of its cell.
  double mass = 0;  // kg.
  double rest_volume = 0;  // m3.
  double volume_ratio = 1;  // No unit. Current volume / rest volume.
  Vec3 velocity{};  // m/s, world. velocity.for_next_step.
  Mat3 fitted_velocity_change{};  // 1/s. Papers: APIC matrix C.
  std::uint8_t flags = 0;  // kCarriesFittedChange | kHasOwnMotion.
};

// The arrays of a list of TestParticle, laid out as AddParticles takes them. Owns the values that a NewParticles points
// at; the NewParticles is valid while this object lives and is not moved or changed.
struct NewParticlesArrays {
  std::vector<Vec3> position;  // m, world.
  std::vector<Vec3> velocity;  // m/s, world.
  std::vector<Mat3> fitted_velocity_change;  // 1/s.
  std::vector<double> mass;  // kg.
  std::vector<double> rest_volume;  // m3.
  std::vector<double> volume_ratio;  // No unit.
  std::vector<ParticleSizeLevel> size_level;

  // The spans over these arrays. The arrays a liquid does not carry are empty.
  [[nodiscard]] NewParticles ToNewParticles() const;
};

// Copies the position, velocity, fitted velocity change, mass, rest volume, volume ratio and size level of each
// particle, in order. The flags of a TestParticle are not copied: AddParticles sets them.
NewParticlesArrays BuildNewParticlesArrays(std::span<const TestParticle> particles);

// A Particles with the run memory it lives in, so a test builds both with one call. The memory is declared first, so
// it is destroyed after the particles.
struct TestParticles {
  std::unique_ptr<RunMemory> run_memory;
  Particles particles;
};

// Builds particles on the CPU for `materials`, each with its limits, into a run memory of exactly the bytes of the
// memory estimate. The particles start with no particle.
// Fails: the failure of BuildParticles, or kOutOfMemory when the run memory could not be built (magnitude 0).
std::expected<TestParticles, ParticlesFailure> BuildTestParticles(
    std::span<const MaterialParticlesSettings> materials,
    std::size_t max_added_per_try,
    std::uint32_t max_cell_blocks
);

// One particle of size level 0 at kPointP that a split turns into eight: mass 8 kg, rest volume 2 m3, volume ratio
// 0.5, velocity {1,2,3} m/s, fitted velocity change with rows {1,2,3}, {4,5,6} and {7,8,9} per s, and
// kCarriesFittedChange on. In the centre-split grid it lies in the size-level-1 cell {7,7,7}, so it is too large for
// its cell.
std::vector<TestParticle> BuildSplitParent();

// Eight particles of size level 1 around kPointP, each at kPointP plus or minus 0.125 m on every axis, mass 1 kg, rest
// volume 0.125 m3, volume ratio 1, velocity and fitted velocity change zero. Particle i has plus on the x axis when
// bit 0 of i is set, on y for bit 1 and on z for bit 2, as the numbering of a cell's eighths. In the centre-split grid
// each lies in its own size-level-1 cell of the cell {3,3,3}, and in the big-cells grid all lie in that one cell.
std::vector<TestParticle> BuildEightClose();

// The number of particles of the six on three blocks.
inline constexpr std::size_t kSixOnThreeBlocksCount = 6;

// Six liquid particles on the grid of three blocks, with ids 1 to 6 in the order they are listed: at {5.5,0.5,0.5},
// {0.5,0.5,0.5}, {4.25,0.25,0.25}, {0.6,0.4,0.5}, {4.75,0.25,0.25} and {1.5,0.5,0.5}. Each has the size level of its
// cell (the first, second, fourth and sixth of size level 0; the third and fifth, in the 8 small cells, of size level
// 1), the mass and the rest volume of its cell at density 1 kg per m3, volume ratio 1, and zero velocity and fitted
// velocity change.
std::vector<TestParticle> BuildSixOnThreeBlocks();

// What the grouping of the six on three blocks gives, written by hand from their cells.
struct SixOnThreeBlocksGrouping {
  // The ids in grouped order: block by block, within a block by cell place, within a cell place by id.
  std::array<std::uint64_t, kSixOnThreeBlocksCount> grouped_ids;
  std::array<std::uint64_t, 4> group_begin;  // One entry per block, then the count.
  // 64 entries per block, 3 blocks: the first particle of each cell place, counted from the start of its block's group.
  std::array<std::uint32_t, 3 * static_cast<std::size_t>(grid::kCellPlacesPerBlock)> cell_begin;
};

// Gives the grouping of the six on three blocks: grouped ids 2, 4, 6 | 1 | 3, 5, group_begin {0,3,4,6}, and
// cell_begin built from the cells: block 0 holds the cell {0,0,0} (place 0, particles 2 and 4) and {1,0,0} (place 1,
// particle 6), so its entries are 0, 2 and then 3 for every later place; block 1 holds {5,0,0} (place 1), so 0, 0 and
// then 1; block 2 holds {8,0,0} (place 0, particle 3) and {9,0,0} (place 1, particle 5), so 0, 1 and then 2.
SixOnThreeBlocksGrouping BuildSixOnThreeBlocksGrouping();

// The number of particles of the cloud.
inline constexpr std::size_t kCloudParticleCount = 200;

// Builds 200 liquid particles drawn with SplitMix64 of kTestSeed: for each particle in turn, x, y and z of the
// position, each 1 + 6 u, in [1,7) m, then x, y and z of the velocity, each 2 u - 1, in [-1,1) m/s, with u the next
// unit double. Mass and rest volume 0.001 kg and 0.001 m3, volume ratio 1, fitted velocity change zero. The size
// level of each is that of the cell of `centre_split_tables` it lies in.
// Requires: `centre_split_tables` are the CPU tables of the grid of BuildCentreSplitGrid, or of another grid that holds
//   [1,7)^3; a position in no cell gets size level 0.
std::vector<TestParticle> BuildCloud(const grid::GridTables& centre_split_tables);

// Builds the positions that test the sides of cells in `grid`: for each of 8 chosen cells that is active in the grid,
// in this order, its low corner, then for each axis x, y, z the centre of its low side on that axis, the corner
// one std::nextafter step below on that axis and the side centre one step below on that axis: 10 positions a cell.
// The chosen cells are, in the test frame: size-level-1 cells {8,6,6} (beside a block side) and {4,6,6} (beside a size
// change) of the centre-split grid; {24,6,6} and {20,6,6} the same for the far-split grid; size-level-2 cells
// {16,12,12} and {8,12,12} the same for step 0 of the cascade; and, for the grid of three blocks, the size-level-0 cell
// {4,1,1} (beside a block side) and the size-level-1 cell {8,1,1} (beside a size change). The three-block cell {4,1,1}
// is also active in the centre-split and far-split grids, so those two give 30 positions, not 20. Example: the cell
// {8,6,6} of size level 1 has its low corner at {4,3,3} m; its x side centre is {4,3.25,3.25}, and
//   the step below that is {nextafter(4,0),3.25,3.25}, which lies in the cell {7,6,6}.
// The corner is stepped below on each of the three axes in turn, one position per axis. A chosen cell that is not
// active in the grid is left out, so a grid gives 10 positions for each chosen cell it holds.
// Requires: `grid` is a CPU grid of the test frame.
std::vector<Vec3> BuildSideAndStepPositions(const grid::TestGrid& grid);

// Gives every value of every particle of `fields` as 64-bit words, particle by particle: the id, the position, the
// position when grouped, the velocity for the next step, the fitted velocity change (nine entries in the order xx, xy,
// xz, yx, ...), the mass, the rest volume, the volume ratio, the flags, the size level, then the arrays the material
// carries (merge_wait_passes, the ingredient fractions, the springy deformation, the permanent volume change, the plate
// side). A liquid gives 25 words. A double is its bit pattern, so two lists are equal exactly when every value is equal
// to the bit, and no padding of a struct is read. Example: id 1 of BuildSplitParent gives {1, the bits of 3.5 three
// times for the position, ...}.
std::vector<std::uint64_t> ToFieldWords(const ParticleFields& fields);

// m/s2, along z. The acceleration RunTestStep gives every particle.
inline constexpr double kTestGravity = -9.81;

// Runs one step of a stand-in for the step module, to give a try that changes arrays over all blocks: BuildTry; then
// CheckGrouping, and GroupParticlesByBlock when it fails for any reason; then, for each material over all blocks of
// `grid`, velocity.for_next_step += {0, 0, kTestGravity * step_duration} and position += velocity.for_next_step *
// step_duration (the velocity just updated); then CommitTry with time() + step_duration.
// Example: a particle at rest at z = 2 m with step_duration 0.1 s ends the step at velocity {0, 0, -0.981} m/s and
// z = 2 - 0.0981 m.
// Requires: `particles` are on the CPU and live on `grid`, whose blocks are all the blocks the particles are grouped in
//   after the grouping.
// Fails: the failure of the first call that fails: BuildTry, GroupParticlesByBlock, BuildFieldsToChange, CommitTry.
//   A try that fails is dropped, as CommitTry or its destructor does.
std::expected<void, ParticlesFailure> RunTestStep(
    Particles& particles,
    const grid::StaggeredGrid& grid,
    const GroupingSettings& grouping_settings,
    double step_duration
);

// Adds the result of one call of AdjustParticleCount to the totals of a pass: every count is added, and so is every
// energy, in the order of the calls. When at most two blocks of the whole pass have a non-zero energy partial, the sum
// is the energy of one call over all blocks, to the bit: zeros add exactly and a sum of two numbers has one rounding.
void ApplyCountPassResults(AdjustParticleCountResult& total, const AdjustParticleCountResult& call);

// Runs one committed resize pass of the count rule: BuildTry; GroupParticlesByBlock for `grid`; AdjustParticleCount for
// each of `ranges` in the order given; GroupParticlesByBlock again, which places what waits and drops what a split or
// merge replaced; CommitTry at `time`. Returns the results of the calls added by ApplyCountPassResults.
// Requires: `particles` live on `grid`'s processor, which is the CPU; `ranges` are disjoint ranges in block order.
// Fails: the failure of the first call that fails: BuildTry, GroupParticlesByBlock, AdjustParticleCount, CommitTry. A
//   try that fails is dropped, as CommitTry or its destructor does.
std::expected<AdjustParticleCountResult, ParticlesFailure> ApplyCommittedCountPass(
    Particles& particles,
    const grid::StaggeredGrid& grid,
    std::span<const grid::CellBlockRange> ranges,
    double time
);

}  // namespace fluidity::particles
