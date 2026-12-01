// Test-only: the grids, solids, particles and arrays that the tests of the transfer stages share.
//
// Purpose: give every transfer test the same small frame, the same plates, particles written by hand or drawn from a
//   seed, and the arrays one stage reads and writes, each built once and checked against the grid it lives on.
//
// Idea: a transfer stage reads the particles of one grid, the solids at its faces and the arrays of one material set.
//   A test needs all of them to agree on one grid version. Every grid here has the same shape of frame, origin
//   {0,0,0} with cells 0.1 m wide at the smallest size, and room for kTestGridCellBlocks cell blocks. The solids are
//   plates and one flat floor at positions the tests name. A particle is a ParticleSpec; BuildSceneParticles adds
//   the specs material by material, so ids follow the add order (1, 2, 3, ...), groups them by cell block, and then
//   writes each particle's flags. Random numbers come from SplitMix64, whose output the integer arithmetic fixes, so
//   every machine draws the same cloud.
//   Example: the uniform grid has the cells 0..11 on each axis, so 27 cell blocks. A plate at x = 0.6 m with half
//   thickness 0.01 m puts the 144 X faces on the plane x = 0.6 m inside the solid, the 144 on x = 0.5 m on the
//   side against its normal and the 144 on x = 0.7 m on the side along it.
//
// Words:
//   scene  the grid, the particles and the arrays of one test, built together
//   spec   the values of one particle, before it is added
// Owns:    BuildUniformGrid, BuildSizeStepGrid, BuildOneLayerGrid, kPlateId, kObliqueFloorId, PlateAtX, PlateAtY,
//          ObliqueFloor, ApplySolidsAtFaces, ApplySolidsAtFacesByFunction, ParticleSpec, SceneMaterialKind,
//          kMixtureIngredientCount, BuildSceneMaterials, SceneParticles, BuildSceneParticles, ApplyVelocityToParticle,
//          ApplyPositionToParticle, BuildCloud, SceneArrays, BuildSceneArrays, GridFromParticlesWithMemory,
//          BuildGridFromParticlesByFunction, ToFieldWords, SceneGridKind, ParticlesToGridCase,
//          BuildParticlesToGridCases, ParticlesToGridScene, BuildParticlesToGridScene, ApplyParticlesToGridToScene,
//          FieldScene, BuildFieldScene, ApplyGridToParticlesToScene, CellsFromParticlesScene,
//          BuildCellsFromParticlesCases, BuildCellsFromParticlesScene, ApplyCellsFromParticlesToScene, CellAmounts,
//          BuildCellsReference
// Uses:    CPU-only guard (base/cpu_only.h), Axis (base/axis.h), Mat3, Vec3, RunOn, RunMemory, StaggeredGrid,
//          TestGrid, GridFailure, SizeLevel, ParticleSizeLevel, ParticleFields, MaterialParticlesSettings, Particles,
//          ParticlesTry, ParticlesFailure, TestParticles, Solid, PlateSide, TransferBuffers, SolidsAtFaces,
//          GridFromParticles, GridSnapshot, MaterialSetKey, CellsFromParticles, FilledFromSolved,
//          ParticlesToGridResult, GridToParticlesResult, GridAtParticle, ComputeCellsFromParticles, TransferFailure
//          (transfer/)
// Implementation uses: BuildTestParticles, ComputeNextUnitDouble, kTestSeed, kTestGridCellBlocks,
//          kTestMaxParticleCount (particles/testing/particles_support.h), BuildTestGrid
//          (grid/testing/grid_support.h), BuildTransferMemoryEstimate (transfer/transfer_memory_estimate.h),
//          ToTransferFailure (transfer/failure_mapping.h)
// Used by: the tests of the transfer module (the library fluidity_transfer_test_support), never the library itself
// Read:    docs/method-paper/fluidity-method.typ <sec-transfer>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "fluidity/base/axis.h"
#include "fluidity/base/buffer.h"
#include "fluidity/base/mat3.h"
#include "fluidity/base/run_memory.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particles.h"
#include "fluidity/particles/particles_error.h"
#include "fluidity/particles/particles_try.h"
#include "fluidity/particles/testing/particles_support.h"
#include "fluidity/transfer/cells_from_particles.h"
#include "fluidity/transfer/face_value_types.h"
#include "fluidity/transfer/grid_at_particle.h"
#include "fluidity/transfer/grid_from_particles.h"
#include "fluidity/transfer/grid_snapshot.h"
#include "fluidity/transfer/grid_to_particles.h"
#include "fluidity/transfer/material_set.h"
#include "fluidity/transfer/particles_to_grid.h"
#include "fluidity/transfer/solids_at_faces.h"
#include "fluidity/transfer/transfer_arrays.h"
#include "fluidity/transfer/transfer_buffers.h"
#include "fluidity/transfer/transfer_error.h"
#include "fluidity/transfer/transfer_settings.h"

namespace fluidity::transfer {

// The grids below are built at grid version 1, on `run_on`, with room for particles::kTestGridCellBlocks (144) cell
// blocks. A grid that fails to build gives its GridFailure.

// The cells 0..11 on each axis at one size level, 0.1 m wide, origin {0,0,0}: 1,728 cells in 27 cell blocks. Every
// face with its centre in [0.3, 0.9) m on each axis has its complete neighbourhood.
std::expected<grid::TestGrid, grid::GridFailure> BuildUniformGrid(RunOn run_on);

// Two size levels, biggest cells 0.2 m wide, origin {0,0,0}. The size-level-0 cells cover x in [0, 0.8) m, the
// size-level-1 cells (0.1 m wide) cover x in [0.8, 1.6) m, and y and z are in [0, 0.8) m for both: 1 cell block of
// size level 0 and 8 of size level 1 hold the active cells. The grid has 10 cell blocks: the size-level-0 cells over
// x in [0.8, 1.6) m are split cells, and they need a size-level-0 block of their own that holds no active cell. (The
// first count of 9 is superseded.)
std::expected<grid::TestGrid, grid::GridFailure> BuildSizeStepGrid(RunOn run_on);

// As the uniform grid, but z holds the cell 5 only (z in [0.5, 0.6) m): the cells 0..11 on x and y and one layer in
// z, 3 x 3 x 1 = 9 cell blocks.
std::expected<grid::TestGrid, grid::GridFailure> BuildOneLayerGrid(RunOn run_on);

// The solid_id of the plates PlateAtX and PlateAtY make.
inline constexpr std::uint32_t kPlateId = 7;

// The solid_id of the floor ObliqueFloor makes.
inline constexpr std::uint32_t kObliqueFloorId = 8;

// A plate at rest with its middle plane at x = `plane_x` m: centre {plane_x, 0.6, 0.6}, normal {1,0,0}, half
// thickness 0.01 m, solid_id kPlateId. A plate is unbounded sideways, so it cuts the whole domain.
contact::Solid PlateAtX(double plane_x);

// As PlateAtX for the plane y = `plane_y` m: centre {0.8, plane_y, 0.6}, normal {0,1,0}.
contact::Solid PlateAtY(double plane_y);

// A flat solid at rest through {0.6, 0.6, 0.25} m, normal {0.6, 0, 0.8} out of the solid, solid_id kObliqueFloorId.
contact::Solid ObliqueFloor();

// Fills the arrays of `solids_at_faces` for `solids` at `elapsed` seconds into the step, for every face piece of the
// grid, in its face place order.
//
// A face farther than twice its cell width from every solid gets no side ({0, kNoPlate}). A particle that carries a
// plate side must therefore stand where the faces around it carry that side, or it has no face on its own side. A test
// that needs a side farther out uses ApplySolidsAtFacesByFunction.
//
// Method: for the face piece's centre, ComputeSolidVelocitySample with a search distance of twice the cell width of
//   the face's cell block gives side and solid_velocity. outside_solid is 0 when ComputeDistanceToSolid of any solid
//   is at most 0 at that centre, else 1. A place that holds no face piece gets outside_solid 1 and empty values. time
//   becomes `elapsed` and grid_version the grid's.
// Units: m, world, and seconds.
// Example: PlateAtX(0.6) on the uniform grid: the face at x = 0.6 m is inside (outside_solid 0, side {0, kNoPlate}),
//   the face at x = 0.5 m is on {7, kAgainstNormal} and the face at x = 0.7 m on {7, kAlongNormal}.
// Requires: `solids_at_faces` is bound to `staggered_grid` (ApplyGridVersion); `staggered_grid` is on the CPU, and
//   `solids_at_faces` is on the CPU or, for a GPU scene, on the GPU with `staggered_grid` its twin on the CPU; each
//   solid passed CheckSolid.
// Fails: the GridFailure of the first ReadValues or WriteValues that fails (kWrongGridVersion for an array bound to no
//   grid).
std::expected<void, grid::GridFailure> ApplySolidsAtFaces(
    SolidsAtFaces& solids_at_faces,
    const grid::StaggeredGrid& staggered_grid,
    std::span<const contact::Solid> solids,
    double elapsed
);

// Fills the arrays of `solids_at_faces` with sides that `plate_side_at_face` gives, for hand-made cases.
//
// Method: for each face piece, outside_solid is 1 and side is plate_side_at_face(centre of the face piece, its
//   axis); solid_velocity is the empty sample. A place that holds no face piece gets the same empty values. time
//   becomes `elapsed` and grid_version the grid's.
// Requires and fails as ApplySolidsAtFaces.
std::expected<void, grid::GridFailure> ApplySolidsAtFacesByFunction(
    SolidsAtFaces& solids_at_faces,
    const grid::StaggeredGrid& staggered_grid,
    double elapsed,
    const std::function<contact::PlateSide(Vec3 face_position, Axis axis)>& plate_side_at_face
);

// The materials BuildSceneMaterials knows, each with the arrays its particles carry.
enum class SceneMaterialKind : std::uint8_t {
  kLiquidWithPlateSide,  // One ingredient, carries plate_side.
  kPlainLiquid,  // One ingredient, no plate_side.
  kMixtureOfThree,  // Three ingredients, with fractions that sum to 1.
  kSpringySolid,  // Carries springy_deformation and plate_side; keeps its count.
  kGasMarkers,  // One ingredient, no plate_side. The mass is a weight, not kg.
};

// The ingredients of kMixtureOfThree.
inline constexpr std::size_t kMixtureIngredientCount = 3;

// Everything BuildSceneParticles needs to add one particle.
struct ParticleSpec {
  Vec3 position{};  // m, world.
  Vec3 velocity{};  // m/s, world. Becomes velocity.for_next_step.
  Mat3 fitted_velocity_change{};  // 1/s. Papers: APIC matrix C.
  double mass = 0;  // kg.
  // m3. Empty: mass / 1000 when the particle is built, the volume of water at 1,000 kg per m3, so a mass set after
  // the spec is made still gives its rest volume.
  std::optional<double> rest_volume = std::nullopt;
  double volume_ratio = 1;  // No unit. Current volume / rest volume.
  // The particle's own size level. Empty: the size level of the cell that holds the position.
  std::optional<particles::ParticleSizeLevel> size_level = std::nullopt;
  contact::PlateSide plate_side{};  // Read only for a material that carries a plate side.
  // No unit. Read only for kMixtureOfThree; the three fractions sum to 1.
  std::array<double, kMixtureIngredientCount> ingredient_fractions{1.0, 0.0, 0.0};
  Mat3 springy_deformation = kIdentity;  // No unit. Read only for kSpringySolid.
  std::uint8_t flags = particles::kCarriesFittedChange | particles::kHasOwnMotion;  // Written after the grouping.
  std::size_t material_index = 0;  // The position in the materials list of BuildSceneParticles.
};

// Builds the settings of one material for each kind, in order, with material ids 1, 2, ... and the limit
// particles::kTestMaxParticleCount (4,096) each. Material index i of a scene is entry i.
std::vector<particles::MaterialParticlesSettings> BuildSceneMaterials(std::span<const SceneMaterialKind> kinds);

// Particles with the memory they live in and one open try that holds them grouped. `owner` is declared first, so the
// try is destroyed first, as the try requires. Move-only.
struct SceneParticles {
  std::unique_ptr<particles::TestParticles> owner;
  particles::ParticlesTry particles_try;
};

// Builds a scene's particles on `staggered_grid`: one AddParticles per material, materials in ascending order and the
// specs of a material in the order listed, so ids run 1, 2, 3, ... in that add order; then GroupParticlesByBlock; then
// writes the flags of each spec through BuildFieldsToChange(kFlags) over every cell block. The try is left open: no
// CommitTry. A material's limit is kTestMaxParticleCount or its number of specs when that is larger.
//
// The particles live on `run_on`. On the GPU they are built as the GPU tests of the particles build them: one run
// memory of the estimate on the GPU, the flags written to the try's buffer of the flags after the grouping. Then
// `staggered_grid` is a GPU grid, and `grid_on_cpu` is the same grid built on the CPU, which gives the cell, and so
// the size level, of each spec; a null `grid_on_cpu` means `staggered_grid`, which must then be on the CPU.
//
// Example: specs for materials 0, 1, 0 give the ids 1 and 2 to the two specs of material 0 and the id 3 to the spec
//   of material 1.
// Requires: every position lies in a cell of the grid on the CPU unless the spec gives its size level.
// Fails: kRunOnCallFailed  `run_on` is RunOn::kGpu and no GPU can run
//        kBadInput         a spec's material_index is not below materials.size(), or a spec with no size level is
//                          outside every cell
//        (others)          the failure of BuildTestParticles, BuildTry, AddParticles, GroupParticlesByBlock or
//                          BuildFieldsToChange
std::expected<SceneParticles, particles::ParticlesFailure> BuildSceneParticles(
    RunOn run_on,
    const grid::StaggeredGrid& staggered_grid,
    std::span<const ParticleSpec> specs,
    std::span<const particles::MaterialParticlesSettings> materials,
    const grid::StaggeredGrid* grid_on_cpu = nullptr
);

// Writes `velocity` as the velocity for the next step of the particle with `particle_id`, after the grouping, through
// BuildFieldsToChange over every cell block. The grouping stays valid. On GPU particles the array is read to the CPU,
// changed and written back.
// Fails: kBadInput  no particle has that id
//        (others)   the failure of BuildFieldsToRead or BuildFieldsToChange
std::expected<void, particles::ParticlesFailure> ApplyVelocityToParticle(
    SceneParticles& scene_particles,
    const grid::StaggeredGrid& staggered_grid,
    std::uint64_t particle_id,
    Vec3 velocity
);

// As ApplyVelocityToParticle for the position. Moving a particle out of its cell breaks the grouping.
std::expected<void, particles::ParticlesFailure> ApplyPositionToParticle(
    SceneParticles& scene_particles,
    const grid::StaggeredGrid& staggered_grid,
    std::uint64_t particle_id,
    Vec3 position
);

// Builds `count` specs of material 0, each of mass 0.125e-3 kg and zero velocity, at the positions
// low + (high - low) u, with u drawn from SplitMix64{kTestSeed} by ComputeNextUnitDouble: x, y and z in turn for each
// particle. Two calls with the same arguments give the same positions to the bit.
// Units: m, world.
std::vector<ParticleSpec> BuildCloud(int count, Vec3 low, Vec3 high);

// The arrays one set of materials uses, in one block of memory. `run_memory` is first, so it is destroyed last. Every
// array is bound to the grid it was built for. Move-only.
struct SceneArrays {
  std::unique_ptr<RunMemory> run_memory;
  TransferBuffers transfer_buffers;
  SolidsAtFaces solids_at_start;
  SolidsAtFaces solids_at_end;
  GridFromParticles grid_from_particles;
  GridSnapshot before_forces;
  GridSnapshot after_pressure;
  CellsFromParticles cells_from_particles;
};

// Builds the arrays of one material set for `particles` on `staggered_grid`: a RunMemory of exactly the transfer memory
// estimate for one set (every ingredient of the scene counted, filled_from_solved kept or not as asked) plus the two
// SolidsAtFaces, then the transfer buffers (all materials' limits together), the two SolidsAtFaces, the arrays of
// the set, each bound with grid::ApplyGridVersion, and the grid_version of each record set to the grid's. step_try is
// 0. Fails: as the builders of transfer/transfer_arrays.h and transfer/transfer_buffers.h, and kOutOfMemory when the
//   block cannot be reserved.
std::expected<SceneArrays, TransferFailure> BuildSceneArrays(
    RunOn run_on,
    const particles::Particles& scene_particles,
    const grid::StaggeredGrid& staggered_grid,
    std::uint32_t ingredient_count,
    FilledFromSolved filled_from_solved
);

// A GridFromParticles with the memory its arrays live in. `run_memory` is first, so it is destroyed last.
struct GridFromParticlesWithMemory {
  std::unique_ptr<RunMemory> run_memory;
  GridFromParticles grid_from_particles;
};

// Builds a hand-made GridFromParticles for snapshot tests, with its own memory.
//
// Method: for each face piece, the face is kNoValue with count 0 when `solids` says its centre is inside a solid
//   (outside_solid 0). Otherwise velocity is velocity_at_face(centre, axis), value_kind kFromParticles, mass 1 kg,
//   momentum = velocity (kg m/s), weight_sum 1, force 0, and sides_reaching holds one side, that of `solids`
//   at the face. A place with no face piece is kNoValue. step_try is 1, grid_version the grid's, material_set
//   `material_set`.
// Units: m/s along the face's axis for velocity_at_face; m, world, for the position.
// Requires: `solids` is bound to `staggered_grid`, and both are on the CPU.
// Fails: the failure of BuildRunMemory, BuildGridFromParticles or ApplyGridVersion, or of a read of `solids`.
std::expected<GridFromParticlesWithMemory, TransferFailure> BuildGridFromParticlesByFunction(
    const grid::StaggeredGrid& staggered_grid,
    const SolidsAtFaces& solids,
    MaterialSetKey material_set,
    const std::function<double(Vec3 face_position, Axis axis)>& velocity_at_face
);

// The field words of an output: the bytes of each field in declaration order, as 64-bit words, with padding skipped.
// Two outputs are identical exactly when their words are equal, a double to the bit. A digest of an output is taken
// from these words, never from the bytes of a struct, because the padding bytes of a struct are not defined.
//
// Words: a double is its bit pattern; a PlateSide is two words, plate_id and then side as a signed value widened to
//   64 bits; an enum or a flag is its value; a Vec3 is 3 words, a Mat3 is 9, from xx across the first line to zz.
// Example: ToFieldWords(SidesAtFace) is {side[0].plate_id, side[0].side, side[1].plate_id, side[1].side, count}: 5
//   words. Two values with the same fields and different padding give the same 5 words.
// Overloads of one value, in declaration order of the fields:
//   SidesAtFace          5 words: the two sides, then count. Both sides are read, so an entry past count must hold the
//                        empty side {0, kNoPlate} for two equal outputs to give equal words.
//   FilledVelocity       4 words: plate id and side, the bits of velocity, kind.
//   TransferFailure      5 words: error, particle_id, face, axis, the bits of magnitude.
//   GridAtParticle       26 words: the 24 double bit patterns of the four vectors and matrices, the reason, the flag.
//   ParticlesToGridResult 2 words: face_count_from_particles, face_count_too_few_particles.
// Overloads of an array output, taking the grid and a CellBlockRange: the words of every face place of the blocks
//   first_block..first_block + block_count - 1 in index order (for CellsFromParticles every cell place), each place's
//   members in declaration order, then the members that do not belong to a place (time, material_set, grid_version,
//   step_try) in declaration order. A face place that holds no face piece (kNotAPiece) is skipped. The arrays are read
//   to the CPU first.
//   GridFromParticles    per face piece: mass, momentum, force, weight_sum, velocity, value_kind, sides_reaching.
//   GridSnapshot         time first; per face piece: velocity, value_kind, is_source, side, outside_solid, every entry
//                        of filled (both sides), and, when filled_from_solved is bound to a grid, every entry of it.
//   CellsFromParticles   per cell place: mass, rest_volume, current_volume, then its ingredient_count values of
//                        ingredient_volume.
//   SolidsAtFaces        per face piece: outside_solid, side, every field of solid_velocity.
//   The output of the grid-to-particles stage has no overload yet; the task that adds its type adds the overload.
// Requires: for an array output, `staggered_grid` is on the CPU and the arrays are bound to it. Call it where a running
//   test can record a failure.
// Fails: an array output gives an empty vector and fails the running test (gtest ADD_FAILURE, naming what failed)
//   when the range reaches past the grid's blocks, when an array is bound to no grid or holds another block count than
//   the grid (for ingredient_volume, fewer values than the grid's blocks and ingredient_count need), or when a read of
//   an array fails. Every array the overload reads is checked. A failed read can therefore never make a test pass,
//   even a test that compares two failed results as equal.
std::vector<std::uint64_t> ToFieldWords(const SidesAtFace& sides_at_face);
std::vector<std::uint64_t> ToFieldWords(const FilledVelocity& filled_velocity);
std::vector<std::uint64_t> ToFieldWords(const TransferFailure& transfer_failure);
std::vector<std::uint64_t> ToFieldWords(const GridAtParticle& grid_at_particle);
std::vector<std::uint64_t> ToFieldWords(const ParticlesToGridResult& particles_to_grid_result);
std::vector<std::uint64_t> ToFieldWords(const GridToParticlesResult& grid_to_particles_result);
std::vector<std::uint64_t> ToFieldWords(
    const grid::StaggeredGrid& staggered_grid,
    grid::CellBlockRange block_range,
    const GridFromParticles& grid_from_particles
);
std::vector<std::uint64_t> ToFieldWords(
    const grid::StaggeredGrid& staggered_grid,
    grid::CellBlockRange block_range,
    const GridSnapshot& grid_snapshot
);
std::vector<std::uint64_t> ToFieldWords(
    const grid::StaggeredGrid& staggered_grid,
    grid::CellBlockRange block_range,
    const CellsFromParticles& cells_from_particles
);
std::vector<std::uint64_t> ToFieldWords(
    const grid::StaggeredGrid& staggered_grid,
    grid::CellBlockRange block_range,
    const SolidsAtFaces& solids_at_faces
);

// The grids the cases of ParticlesToGrid use.
enum class SceneGridKind : std::uint8_t {
  kUniform,  // BuildUniformGrid.
  kSizeStep,  // BuildSizeStepGrid.
  kOneLayer,  // BuildOneLayerGrid.
};

// One scene of ParticlesToGrid: what to build and how the stage is called. A case may end in a failure; the tests run
// every case on the CPU and compare the other processor, or another order of the threads, with what the CPU gave.
struct ParticlesToGridCase {
  std::string name;
  SceneGridKind grid_kind = SceneGridKind::kUniform;
  std::vector<SceneMaterialKind> kinds;  // One material for each entry.
  std::vector<ParticleSpec> specs;
  std::vector<contact::Solid> solids;  // At rest, at time 0. Empty: no solid.
  // Not empty: the plate side of each face, from its centre and axis (ApplySolidsAtFacesByFunction), instead of
  // `solids`.
  std::function<contact::PlateSide(Vec3 face_position, Axis axis)> plate_side_at_face;
  std::vector<std::uint8_t> material_is_counted;  // One 0 or 1 for each material. Empty: every material counted.
  // After the grouping, the velocity for the next step of the particles with these ids is set to these velocities.
  std::vector<std::pair<std::uint64_t, Vec3>> velocity_after_grouping;
  double min_weight_sum_at_face = 0.0;  // The TransferSettings of the call.
  // True: the call gets the force matrices of every counted particle, one symmetric matrix of random entries in
  // [-1e3, 1e3] Pa for each particle of each material, built on the scene's processor.
  bool has_internal_force = false;
};

// Gives the scenes of the stage, on the CPU, in this order: the successful ones (an interior cloud with no plate; a
// cloud on the size step with a plate, random velocities and fitted changes; two counted materials of wide-range
// velocities; the second of two materials alone; a sparse cloud with a minimum weight sum that makes some faces too
// few; two materials with an internal force matrix for each particle), then the failing ones (a non-finite velocity for
// the lowest of three ids, a particle with no face on its side, a third side at a face). Each case has a name that says
// what it is. Particle sides are chosen so that a successful case has a face on every particle's side.
std::vector<ParticlesToGridCase> BuildParticlesToGridCases();

// The grids, particles and arrays of one case, on one processor. `test_grid` is declared first, so it is destroyed
// last. Move-only.
struct ParticlesToGridScene {
  std::unique_ptr<grid::TestGrid> test_grid;  // On the processor of the scene.
  // The same grid on the CPU, for reading and for the cells of the specs; null when the scene is on the CPU.
  std::unique_ptr<grid::TestGrid> cpu_grid;
  SceneParticles scene_particles;
  SceneArrays scene_arrays;
  std::vector<std::uint8_t> material_is_counted;
  TransferSettings settings;
  // The force matrices of the scene's particles, one buffer for each material on the scene's processor, and the
  // pointer to each buffer's first matrix that the call takes (a CPU list of pointers into the processor's memory).
  // Both empty when the case has no internal force.
  std::vector<Buffer<Mat3>> internal_force_buffers;
  std::vector<const Mat3*> internal_force_per_area;

  // The grid whose tables the CPU can read: the scene's own on the CPU, else its twin.
  [[nodiscard]] const grid::StaggeredGrid& grid_on_cpu() const {
    return cpu_grid != nullptr ? cpu_grid->grid : test_grid->grid;
  }
};

// Builds the scene of `scene_case` on `run_on`: the grid and, for the GPU, its twin on the CPU; the particles
// (BuildSceneParticles); the arrays of one set (BuildSceneArrays, one ingredient, no solve); the solids at the faces
// (the arrays are written through the grid on the CPU); the velocities after the grouping; and the force matrices when
// the case has an internal force (written to the processor's buffers with WriteBuffer).
// Fails: the failure of the builders, as a TransferFailure (ToTransferFailure), and kBadInput for a mask whose length
//   is not the number of materials.
std::expected<ParticlesToGridScene, TransferFailure>
BuildParticlesToGridScene(RunOn run_on, const ParticlesToGridCase& scene_case);

// Runs ParticlesToGrid on the blocks `blocks` of the scene's grid, with the scene's own buffers and settings,
// step_try 1.
std::expected<ParticlesToGridResult, TransferFailure>
ApplyParticlesToGridToScene(ParticlesToGridScene& scene, grid::CellBlockRange blocks);

// The grid, particles and arrays of a scene whose two grid velocities are given by functions, on the CPU. `test_grid`
// is declared first, so it is destroyed last; `velocity_memory` is declared before the array that lives in it.
// Move-only.
struct FieldScene {
  std::unique_ptr<grid::TestGrid> test_grid;
  SceneParticles scene_particles;
  SceneArrays scene_arrays;
  GridFromParticlesWithMemory face_values;
  std::unique_ptr<RunMemory> velocity_memory;
  grid::FaceValues<double> velocity_after_pressure;  // The array SaveGridAfterPressure copied from.
  std::vector<std::uint8_t> material_is_counted;
  std::vector<Buffer<GridAtParticle>> grid_at_particles;  // One buffer for each material, as long as its particles.
};

// Builds a scene of one material of kind `kind` with the particles of `specs`, the solids of `solids` at rest, and two
// saved grid velocities: every face outside every solid is kFromParticles with the velocity that
// `velocity_before_forces` gives at its centre and axis, and, after pressure, `velocity_after_pressure`. Both
// snapshots are saved over every block of the grid (try 1, solids at time 0). A face within 0.16 m (on each axis) of a
// particle (its reach is 0.15 m) reaches that particle's plate side, so a particle on a plate side other than a face's
// own reads a filled value there. No solve wrote the set: no cell is solved. Fails: the failure of any builder or of a
// snapshot stage, as a TransferFailure.
std::expected<FieldScene, TransferFailure> BuildFieldScene(
    grid::TestGrid test_grid,
    std::span<const ParticleSpec> specs,
    SceneMaterialKind kind,
    std::span<const contact::Solid> solids,
    const std::function<double(Vec3 face_position, Axis axis)>& velocity_before_forces,
    const std::function<double(Vec3 face_position, Axis axis)>& velocity_after_pressure
);

// Runs GridToParticles on the blocks `blocks` of the scene's grid with the scene's own buffers.
std::expected<GridToParticlesResult, TransferFailure>
ApplyGridToParticlesToScene(FieldScene& scene, grid::CellBlockRange blocks);

// One scene of ComputeCellsFromParticles: the scene of a case built with room for every ingredient of its materials.
// Move-only.
struct CellsFromParticlesScene {
  ParticlesToGridScene scene;  // The arrays of cells_from_particles hold `ingredient_count` ingredients per cell.
  std::uint32_t ingredient_count;  // The ingredients of all the case's materials: 3 for a mixture, 1 for any other.
  // One entry for each material: the scene ingredient index of its first ingredient, the materials numbered in order.
  std::vector<std::uint32_t> first_ingredient_of_material;
};

// Gives the scenes of ComputeCellsFromParticles, on the CPU, in this order: a cloud of mixtures; three materials of
// wide-range masses standing together in dense cells (a plain liquid, a mixture, gas markers), all counted; the same
// with only the mixture counted; the same with only the gas markers counted; a cloud of mixtures across the size step;
// a sparse cloud that leaves most cells empty; then a failing one (a non-finite velocity for the lowest of three ids).
// Every particle has its own mass, rest volume and volume ratio, so a sum taken from the rest volume instead of the
// current volume differs. Each case has a name that says what it is.
std::vector<ParticlesToGridCase> BuildCellsFromParticlesCases();

// Builds the scene of `scene_case` on `run_on` as BuildParticlesToGridScene does (the solids are not used), with the
// ingredient count and the first ingredient of each material taken from the case's kinds.
// Fails: as BuildParticlesToGridScene.
std::expected<CellsFromParticlesScene, TransferFailure>
BuildCellsFromParticlesScene(RunOn run_on, const ParticlesToGridCase& scene_case);

// Runs ComputeCellsFromParticles on the blocks `blocks` of the scene's grid, with the scene's own buffers, step_try 1.
std::expected<void, TransferFailure>
ApplyCellsFromParticlesToScene(CellsFromParticlesScene& scene, grid::CellBlockRange blocks);

// Sets every place of the four arrays of the scene's cells_from_particles to 1e300: the three cell arrays over their
// bound blocks and the whole ingredient_volume buffer. A test calls it before ComputeCellsFromParticles, so a stage
// that skips a cell with no particle, or adds to the output instead of writing it, leaves 1e300 where the sums are
// not. Works on a scene on either processor.
// Fails the test (ADD_FAILURE) when a write fails.
void WriteLargeValuesToCells(CellsFromParticlesScene& scene);

// The amounts of one cell place, the members of CellsFromParticles for one place.
struct CellAmounts {
  double mass = 0;  // kg.
  double rest_volume = 0;  // m3.
  double current_volume = 0;  // m3.
  std::vector<double> ingredient_volume;  // m3. One entry for each scene ingredient.
};

// The amounts of every cell place of `scene`'s grid, from the specs of `scene_case`, with no use of the grouping, the
// per-item steps or the stage: each spec goes to the cell FindCellAt gives for its position, the counted materials in
// ascending material index and the specs of a material in the order listed, which is ascending id. A product and a sum
// are single operations in the order the stage documents, so the stage must equal it to the bit. The result has one
// entry for each cell place of the grid's blocks, in cell place order.
// Requires: the scene was built from `scene_case`, and no spec's mass or rest volume is left to a default other than
//   mass / 1000 m3.
std::vector<CellAmounts>
BuildCellsReference(const ParticlesToGridCase& scene_case, const CellsFromParticlesScene& scene);

}  // namespace fluidity::transfer
