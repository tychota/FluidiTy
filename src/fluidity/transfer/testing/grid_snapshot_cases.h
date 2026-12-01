// Test-only: the scenes of the two grid snapshot stages that the tests of the CPU and the GPU share.
//
// Purpose: give the replay of the GPU threads and the GPU test the same scenes that the unit tests of
//   SaveGridBeforeForces and SaveGridAfterPressure and the functional test of the fills build by hand: each scene is a
//   grid, solids, face values changed on purpose, and for the stage after the pressure solve the faces a solve wrote.
//
// Idea: a snapshot stage reads the face values ParticlesToGrid wrote, the solids at the faces, and for the stage after
//   the pressure solve the velocity after the solve and the flags of the faces the solve wrote. A SnapshotCase states
//   them as data and functions: the grid, the solids at the start and the end of the step, the velocity a face gets
//   from its position, and an edit that changes the values of chosen faces. BuildSnapshotInputs turns a case into the
//   values of every array, on the CPU; BuildSnapshotScene writes those values into the arrays of one processor, so the
//   same case runs on the CPU and on the GPU from the same numbers. Every scene runs both stages on one range of
//   blocks, the one block of a named face or every block of the grid. A scene may end in a failure of a stage; the
//   tests compare what each processor, or each order of the threads, gives with what the CPU stage gave. Example: the
//   case "LinearFieldAcrossPlate" puts a plate at x = 0.6 m on the uniform grid, gives the faces on the plane inside
//   the plate no value and both plate sides, and asks for the block of the face at {0.6, 0.55, 0.55}.
//
// Words:
//   case   the description of one scene, before any array is built
//   solve  the pressure solve that writes the velocity after pressure and marks the faces it wrote
// Owns:    SnapshotGridKind, SnapshotFaceEdits, SnapshotFaceAddress, SnapshotCase, SnapshotInputs, SnapshotScene,
//          BuildSnapshotCases, BuildSnapshotInputs, BuildSnapshotScene, ApplySaveGridBeforeForcesToScene,
//          ApplySaveGridAfterPressureToScene
// Uses:    CPU-only guard (base/cpu_only.h), Axis (base/axis.h), RunMemory (base/run_memory.h), RunOn (base/run_on.h),
//          Vec3 (base/vec3.h), PlateSide, SolidVelocitySample, Solid (contact/solid_shapes.h), CellBlockRange
//          (grid/grid_ids.h), GridTables (grid/grid_tables.h), FaceValues (grid/grid_values.h), StaggeredGrid
//          (grid/staggered_grid.h), TestGrid (grid/testing/grid_support.h), FaceValueKind, SidesAtFace
//          (transfer/face_value_types.h), SceneParticles, SceneArrays (transfer/testing/transfer_scenes.h),
//          TransferFailure (transfer/transfer_error.h)
// Implementation uses: SaveGridBeforeForces, SaveGridAfterPressure (transfer/grid_snapshot.h),
//          BuildGridFromParticlesByFunction, ApplySolidsAtFaces, BuildSceneParticles, BuildSceneArrays
//          (transfer/testing/transfer_scenes.h)
// Used by: the tests of the snapshot stages in every thread order and on the GPU (the library
//          fluidity_transfer_test_support), never the library itself
// Read:    docs/method-paper/fluidity-method.typ <sec-transfer>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "fluidity/base/axis.h"
#include "fluidity/base/run_memory.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/transfer/face_value_types.h"
#include "fluidity/transfer/testing/transfer_scenes.h"
#include "fluidity/transfer/transfer_error.h"

namespace fluidity::transfer {

// The grids the cases use.
enum class SnapshotGridKind : std::uint8_t {
  kUniform,  // BuildUniformGrid.
  kSizeStep,  // BuildSizeStepGrid.
  kThreeSizeLevels,  // Biggest cells 0.4 m wide and two size steps: size levels 0, 1 and 2 around a 0.4 m box.
  // The cells of size level 0 but one split cell, and size-level-1 cells beside the cells at x = 1.2 m.
  kSplitCellBesideFloor,
};

// The values of every face place of the grid, on the CPU, that a case may change before the stages run.
struct SnapshotFaceEdits {
  std::vector<double> velocity;  // m/s. What ParticlesToGrid wrote.
  std::vector<FaceValueKind> value_kind;
  std::vector<SidesAtFace> sides_reaching;
  // The answers of the solids at the start of the step, for an edit to read. An edit does not change them.
  std::vector<std::uint8_t> outside_solid;
  std::vector<contact::PlateSide> side;
  std::vector<contact::SolidVelocitySample> solid_velocity;
};

// A face named by its axis and its centre.
struct SnapshotFaceAddress {
  Axis axis = Axis::kX;
  Vec3 centre{};  // m, world.
};

// One scene of the snapshot stages.
struct SnapshotCase {
  std::string name;
  SnapshotGridKind grid_kind = SnapshotGridKind::kUniform;
  std::vector<contact::Solid> solids_at_start;  // At time 0. Empty: no solid.
  // At step_duration seconds into the step. Empty: the same solids as at the start.
  std::vector<contact::Solid> solids_at_end;
  double step_duration = 0.0;  // s.
  // The velocity of the face at `face_position` for axis `axis`, before the edit. Every face gets kFromParticles unless
  // it lies inside a solid, and one side: that of the solids at the face.
  std::function<double(Vec3 face_position, Axis axis)> velocity_at_face;
  // Changes the face values of the case; empty: none changed. Returns false when a face it names is not on the grid.
  std::function<bool(const grid::GridTables& tables, SnapshotFaceEdits& edits)> edit_faces;
  // The range of both stages: the cell block of this face. Empty: every block of the grid.
  std::optional<SnapshotFaceAddress> block_of_face;
  // True: a solve wrote the faces build_solved_flags names, and the snapshot after pressure keeps filled_from_solved.
  bool has_solve = false;
  // The flag of every face place, 1 for a face the solve wrote, built after the edits. Read only with has_solve.
  std::function<std::vector<std::uint8_t>(const grid::GridTables& tables, const SnapshotFaceEdits& edits)>
      build_solved_flags;
  double velocity_shift = 0.0;  // m/s. The velocity after pressure is the face values' velocity plus this.
};

// The values of every array of a case, on the CPU: what BuildSnapshotScene writes.
struct SnapshotInputs {
  SnapshotFaceEdits faces;  // After the edit.
  std::vector<std::uint8_t> was_solved;  // Every face place; empty without a solve.
  std::vector<double> velocity_after_pressure;  // Every face place.
  grid::CellBlockRange blocks{};  // The range of both stages.
};

// The grids, particles and arrays of one case, on one processor. `test_grid` is declared first, so it is destroyed
// last. Move-only.
struct SnapshotScene {
  std::unique_ptr<grid::TestGrid> test_grid;  // On the processor of the scene.
  // The same grid on the CPU, for reading and for the cells of the specs; null when the scene is on the CPU.
  std::unique_ptr<grid::TestGrid> cpu_grid;
  SceneParticles scene_particles;
  // The face values the stages read are scene_arrays.grid_from_particles; the snapshots are before_forces and
  // after_pressure, the latter built with filled_from_solved only when the case has a solve.
  SceneArrays scene_arrays;
  std::vector<std::uint8_t> material_is_counted;
  // The memory of the two arrays below. It is declared before them, so it is destroyed after them.
  std::unique_ptr<RunMemory> solve_memory;
  grid::FaceValues<double> velocity_after_pressure;
  grid::FaceValues<std::uint8_t> was_solved;  // Built only with a solve.
  bool has_solve = false;
  grid::CellBlockRange blocks{};  // The range of both stages.

  // The grid whose tables the CPU can read: the scene's own on the CPU, else its twin.
  [[nodiscard]] const grid::StaggeredGrid& grid_on_cpu() const {
    return cpu_grid != nullptr ? cpu_grid->grid : test_grid->grid;
  }
};

// Gives the cases, in this order: the scenes of SaveGridBeforeForces (fills across a plate, from the nearest source,
// from a solid, through an oblique solid, at the largest radius, across size steps, with nothing to read, with the two
// sides of one face failing differently, and the functional scenes with 6 % of the faces empty on two grids), then the
// scenes of SaveGridAfterPressure (no solve, a moved solid, the velocity after the solve, faces filled from solved
// faces only, a face no solved source reaches). Each case has a name that says what it is. Four cases end in a failure
// of the stage on both snapshots.
std::vector<SnapshotCase> BuildSnapshotCases();

// Builds the values of every array of `snapshot_case` on the CPU, after its edit.
// Fails: the failure of the builders (ToTransferFailure), and kBadInput when the edit names a face the grid has not.
std::expected<SnapshotInputs, TransferFailure> BuildSnapshotInputs(const SnapshotCase& snapshot_case);

// Builds the scene of `snapshot_case` on `run_on`: the grid and, for the GPU, its twin on the CPU; the particles; the
// arrays of one set (one ingredient); the solids at the faces at the start and at the end of the step; the face values
// `inputs` holds, with step_try 1; and with a solve the velocity after pressure and the solved flags. The arrays are
// written through the grid on the CPU.
// Fails: the failure of the builders, as a TransferFailure (ToTransferFailure).
std::expected<SnapshotScene, TransferFailure>
BuildSnapshotScene(RunOn run_on, const SnapshotCase& snapshot_case, const SnapshotInputs& inputs);

// Runs SaveGridBeforeForces on the range of the scene, with the scene's own buffers, and the solids at the start.
std::expected<void, TransferFailure> ApplySaveGridBeforeForcesToScene(SnapshotScene& scene);

// Runs SaveGridAfterPressure on the range of the scene, with the scene's own buffers, the solids at the end of the
// step, the velocity after pressure and, with a solve, the solved flags.
std::expected<void, TransferFailure> ApplySaveGridAfterPressureToScene(SnapshotScene& scene);

}  // namespace fluidity::transfer
