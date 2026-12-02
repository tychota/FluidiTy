// Test-only: the scenes of the GridToParticles tests that run the stage as the GPU runs it, and on the GPU.
//
// Purpose: give the test of every thread order and the GPU test of GridToParticles the same list of scenes: the scenes
//   of the unit tests and of the functional tests of the stage (the linear and square fields, each reason, the solved
//   cells, the mask of materials), and the clouds of ParticlesToGrid read back through both snapshots.
//
// Idea: a scene is the grid, the particles, both saved snapshots, the solved cells and the buffers of the records of
//   one call, built on the CPU from functions that give the two grid velocities (as BuildFieldScene does) or from a
//   ParticlesToGrid call. A scene on the GPU is its twin: the same grid, the same specs added in the same order (so the
//   same ids and the same grouping), the snapshots and the solved cells copied from the CPU scene. The copy leaves the
//   snapshot stages out of the comparison, which tests their own GPU half. Every buffer of records starts with the byte
//   0xA5, so an entry no call wrote is the same on both processors and a write to an uncounted material shows.
//
// Words:
//   stage scene  everything one GridToParticles call reads and writes, on one processor
// Owns:    StageScene, StageCase, BuildStageCases, BuildStageSceneOnCpu, BuildStageSceneOnGpu,
//          ApplyGridToParticlesToStageScene, ApplyPatternToGridAtParticles, ReadGridAtParticles
// Uses:    CPU-only guard (base/cpu_only.h), the scenes of transfer/testing/transfer_scenes.h, RunMemory, CellValues,
//          GridSnapshot, GridAtParticle, GridToParticlesResult, TransferFailure (transfer/)
// Used by: the tests of the transfer module (the library fluidity_transfer_test_support), never the library itself
// Read:    docs/method-paper/fluidity-method.typ <sec-grid-to-particles>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <cstdint>
#include <expected>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/run_memory.h"
#include "fluidity/base/run_on.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/transfer/grid_at_particle.h"
#include "fluidity/transfer/grid_to_particles.h"
#include "fluidity/transfer/testing/transfer_scenes.h"
#include "fluidity/transfer/transfer_error.h"

namespace fluidity::transfer {

// The grid, particles, snapshots and buffers of one call of GridToParticles on one processor. `test_grid` is declared
// first, so it is destroyed last. Move-only.
struct StageScene {
  std::unique_ptr<grid::TestGrid> test_grid;  // On the processor of the scene.
  // The same grid on the CPU, for reading and for the cells of the specs; null when the scene is on the CPU.
  std::unique_ptr<grid::TestGrid> cpu_grid;
  std::unique_ptr<SceneParticles> scene_particles;
  // The snapshot before the forces, the snapshot after pressure when `solved_arrays` is empty, and the working buffers.
  std::unique_ptr<SceneArrays> scene_arrays;
  // The snapshot after pressure that keeps filled_from_solved, for a scene with solved cells.
  std::unique_ptr<SceneArrays> solved_arrays;
  // The face values the snapshots were saved from, for a scene built from a field scene; else scene_arrays holds them.
  std::unique_ptr<GridFromParticlesWithMemory> face_values;
  std::unique_ptr<RunMemory> cell_memory;
  grid::CellValues<std::uint8_t> cell_was_solved;  // Bound only in a scene with solved cells.
  bool has_solved_cells = false;
  // True: the call gets cell_was_solved. False: it gets none, as a call after no solve (and as the control scene).
  bool is_solved_cells_read = false;
  std::vector<std::uint8_t> material_is_counted;
  std::vector<Buffer<GridAtParticle>> grid_at_particles;  // One for each material, as long as its particles.
  // What the scene was built from, which the twin on the GPU is built from again.
  SceneGridKind grid_kind = SceneGridKind::kUniform;
  std::vector<SceneMaterialKind> kinds;
  std::vector<ParticleSpec> specs;

  // The grid whose tables the CPU can read: the scene's own on the CPU, else its twin.
  [[nodiscard]] const grid::StaggeredGrid& grid_on_cpu() const {
    return cpu_grid != nullptr ? cpu_grid->grid : test_grid->grid;
  }
  // The face values the call reads the sides of.
  [[nodiscard]] const GridFromParticles& grid_from_particles() const {
    return face_values != nullptr ? face_values->grid_from_particles : scene_arrays->grid_from_particles;
  }
  // The snapshot after pressure that the call reads.
  [[nodiscard]] const GridSnapshot& after_pressure() const {
    return solved_arrays != nullptr ? solved_arrays->after_pressure : scene_arrays->after_pressure;
  }
};

// One scene of the stage: a name that says what it is, and how to build it on the CPU. A case may end in a failure; the
// tests run every case on the CPU and compare another order of the threads, or the GPU, with what the CPU gave.
struct StageCase {
  std::string name;
  std::function<std::expected<StageScene, TransferFailure>()> build_on_cpu;
};

// Gives the scenes of the stage, in this order: the linear field in the four situations of the unit tests, two
// different fields, the square field, the field with a large constant, each reason, the one-layer grid, the filled
// faces, the solved cells (read, not read, and the three that end in a failure or not by where the particles stand),
// the far spray, the 200 particles that come back, the free fall and its control, the three materials with two counted,
// and the clouds of the ParticlesToGrid cases that succeed.
std::vector<StageCase> BuildStageCases();

// Builds the scene of `stage_case` on the CPU.
// Fails: the failure of the builders, as a TransferFailure.
std::expected<StageScene, TransferFailure> BuildStageSceneOnCpu(const StageCase& stage_case);

// Builds the twin of `cpu_scene` on the GPU: the grid, the particles and the arrays on the GPU, the snapshots and the
// solved cells copied from `cpu_scene`, and a buffer of records of the byte 0xA5 for each material.
// Fails: kRunOnCallFailed when no GPU can run, else the failure of the builders or of a copy.
std::expected<StageScene, TransferFailure> BuildStageSceneOnGpu(const StageScene& cpu_scene);

// Runs GridToParticles on the blocks `blocks` of the scene's grid with the scene's own buffers.
std::expected<GridToParticlesResult, TransferFailure>
ApplyGridToParticlesToStageScene(StageScene& scene, grid::CellBlockRange blocks);

// Sets every record of every material of `scene` back to the byte 0xA5, so a replay of the stage starts from the same
// buffers as the first call.
// Fails: the failure of a write to a buffer.
std::expected<void, TransferFailure> ApplyPatternToGridAtParticles(StageScene& scene);

// Reads the records of every material of `scene` to the CPU, in the order of the buffers. The entries of a particle no
// call wrote hold the byte 0xA5.
std::expected<std::vector<std::vector<GridAtParticle>>, TransferFailure> ReadGridAtParticles(const StageScene& scene);

}  // namespace fluidity::transfer
