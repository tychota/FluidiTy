// A copy of the committed particles on the CPU, and the rebuild of particles from such a copy.
//
// Purpose: let the saved state, the render output and the particle playback read the committed values of every
//   material in grouped order, and let a continued run start again from a saved state with the same order, the same
//   values and the same sums as the run that was saved.
//
// Idea: ReadSnapshot copies the committed arrays of every material to vectors, one slice read for each array. A full
//   snapshot holds every array the material carries and position_when_grouped; an output snapshot holds the arrays a
//   render needs. The committed order is the grouping of position_when_grouped, not of position: between two groupings
//   a particle may move into another cell without being regrouped (max_move_since_grouped above 0). So
//   BuildParticlesFromSnapshot finds the cell place of each position_when_grouped on the given grid, checks that the
//   stored order is (that cell place, id), writes every array as stored without moving a particle, and builds
//   group_begin and cell_begin from the order. velocity_for_this_step is never stored: a try makes it.
//   Example: three particles with ids 4, 5 and 9 that were grouped in the cell places 7, 7 and 12 and then moved so
//   that particle 5 lies in the place 13 come back in the order 4, 5, 9 with the cell_begin of the grouping, not the
//   order 4, 9, 5 that their positions would give.
//
// Words:
//   committed order  the order of the arrays in the committed values, the grouping of position_when_grouped
//   full snapshot  every carried array and position_when_grouped: the saved state
//   output snapshot  the arrays a render needs: kOutputSnapshotFields and the constant arrays
// Owns:    ParticlesSnapshot, SnapshotFields, kOutputSnapshotFields, ReadSnapshot, BuildParticlesFromSnapshot
// Uses:    CPU-only guard (base/cpu_only.h), Vec3, Mat3, PlateSide (contact/solid_shapes.h), RunMemory
//          (base/run_memory.h), StaggeredGrid (grid/staggered_grid.h), Field, FieldList, ParticleSizeLevel
//          (particles/particle_fields.h), Particles, ParticlesSettings (particles/particles.h), ParticlesFailure
//          (particles/particles_error.h)
// Implementation uses: ParticlesStorage (particles/particles_storage.h), ReadBuffer, WriteBuffer (base/buffer.h),
//          ComputeGroupingKey (particles/group_particles_by_block_steps.h)
// Used by: the saved state and the restart of the step module, the output writer, particle playback, and the tests
//          of the particles module
// Read:    docs/method-paper/fluidity-method.typ <sec-particles>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <cstddef>
#include <cstdint>
#include <expected>
#include <vector>

#include "fluidity/base/mat3.h"
#include "fluidity/base/run_memory.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particles.h"
#include "fluidity/particles/particles_error.h"

namespace fluidity::particles {

// A CPU-owned copy of the committed values at one state_version. Every array is in grouped order and has particle_count
// entries (ingredient_fractions: particle_count * ingredient_count). An array the material does not carry, or the read
// did not ask for, is empty. Names, units and frames as in ParticleFields.
struct ParticlesSnapshot {
  struct Material {
    std::uint64_t material_id = 0;
    std::uint32_t ingredient_count = 1;
    std::size_t particle_count = 0;
    // Constant during a step: always present.
    std::vector<std::uint64_t> id;
    std::vector<double> rest_volume;  // m3.
    std::vector<ParticleSizeLevel> size_level;
    std::vector<double> ingredient_fractions;  // Empty when ingredient_count is 1.
    // Present when asked (SnapshotFields) and carried.
    std::vector<double> mass;  // kg. Field::kMass.
    std::vector<Vec3> position;  // m, world. Field::kPosition.
    std::vector<Vec3> velocity_for_next_step;  // m/s, world. Field::kVelocityForNextStep.
    std::vector<Mat3> fitted_velocity_change;  // 1/s.
    std::vector<double> volume_ratio;  // No unit.
    std::vector<std::uint8_t> flags;
    std::vector<Mat3> springy_deformation;  // No unit.
    std::vector<double> permanent_volume_change;  // Natural log.
    std::vector<contact::PlateSide> plate_side;
    // Field::kMergeWaitPasses; materials that may be split and merged. A full snapshot carries it (saved state).
    std::vector<std::uint8_t> merge_wait_passes;
    // Full snapshot only. With the grid it restores the committed grouping exactly.
    std::vector<Vec3> position_when_grouped;  // m, world.
  };
  double time = 0;  // s.
  std::uint64_t state_version = 0;
  std::uint64_t next_particle_id = 0;
  bool is_full = false;  // Every carried array, position_when_grouped included.
  std::vector<Material> materials;  // In material_index order.
};

// Which arrays ReadSnapshot copies besides the constant ones.
struct SnapshotFields {
  bool all = true;  // A full snapshot: the saved state.
  FieldList fields{};  // With all false: these arrays besides the constant ones. kVelocityForThisStep: kWrongFields.
};

// What an output snapshot carries (render output): position, velocity_for_next_step, volume_ratio, and the constant
// arrays id, rest_volume, size_level and ingredient_fractions.
inline constexpr SnapshotFields kOutputSnapshotFields{
    .all = false,
    .fields = ToFieldList({Field::kPosition, Field::kVelocityForNextStep, Field::kVolumeRatio}),
};

// Copies the committed values of every material to the CPU, in grouped order, and the time, state_version and
// next_particle_id. Blocking. On the GPU this is the one large copy to the CPU this module makes.
//
// Method: checks that no try is alive and that the fields do not name velocity_for_this_step, then reads each array of
//   each material with one slice read of its committed buffer, particle_count values (particle_count *
//   ingredient_count for ingredient_fractions). The constant arrays are always read. With fields.all every other array
//   the material carries is read, position_when_grouped and merge_wait_passes included; otherwise an array is read
//   when its Field is in fields.fields. An array the material does not carry is left empty, and asking for it is no
//   error: playback asks for the same fields of every material.
// Example: with kOutputSnapshotFields, a snow material gives id, rest_volume, size_level, position,
//   velocity_for_next_step and volume_ratio, and leaves mass and springy_deformation empty.
// Requires: nothing about the grouping: a fresh object, with no particle, gives empty arrays.
// Fails: kTryInProgress   a try of `particles` is alive
//        kWrongFields     fields.all is false and fields.fields names kVelocityForThisStep, which is never stored
//        kRunOnCallFailed a read from the GPU failed (material_index of the array)
//        kInternalFault   a read failed in a way no call produces
//        On failure no snapshot is returned and the particles are unchanged.
// Read: docs/method-paper/fluidity-method.typ <sec-particles>
std::expected<ParticlesSnapshot, ParticlesFailure> ReadSnapshot(const Particles& particles, SnapshotFields fields);

// Builds particles holding the values of a full snapshot, with its committed order. `grid` is the grid the snapshot's
// grouping was made for: the committed grid rebuilt from the saved active cells. It must be on the CPU, because the
// cell places are looked up there; the particles themselves may be on either processor.
//
// Method: checks the snapshot and the settings against each other, then that the stored order is the grouping of
//   position_when_grouped on `grid`: the cell place of each position_when_grouped (FindCellAt at the exact position)
//   and the id, taken as a pair, must ascend through the material. Then BuildParticles takes the arrays from
//   `run_memory`, each array is written as stored with one slice write, and group_begin and cell_begin are built from
//   the cell places in that order. No array is reordered, so a continued run sums in the order of the run that was
//   saved. The object gets the snapshot's time, state_version and next_particle_id, grouping_version 1, the version of
//   `grid` and the block count of `grid`.
// Example: a snapshot of the six on three blocks, whose ids stand 2, 4, 6 | 1 | 3, 5, gives particles with
//   group_begin {0, 3, 4, 6} on the grid of three blocks.
// Requires: `run_memory` and settings.run_on as for BuildParticles; `run_memory` outlives the particles;
//   settings.materials need only live during the call.
// Fails: kBadInput        the snapshot is not full (an output snapshot), `grid` is not on the CPU, the snapshot has
//                         another number of materials than settings, or an array has a size that fits neither its
//                         material's carried arrays nor none (material_index, magnitude the size found); or the
//                         failures of BuildParticles for the settings
//        kWrongFields     a material_id or an ingredient_count differs from settings, or an array is given that the
//                         material does not carry, or a carried array is empty while particle_count is above 0
//                         (material_index)
//        kTooManyParticles a particle_count is above max_particle_count (material_index, magnitude the count), or
//                         `grid` has more cell blocks than settings.max_cell_blocks (magnitude the block count)
//        kGroupingStale   the stored order is not the grouping of position_when_grouped on `grid`, or a
//                         position_when_grouped lies in no active cell of it (material_index, particle_id the first
//                         particle that breaks the order, magnitude its index)
//        kOutOfMemory, kRunOnCallFailed, kInternalFault  as BuildParticles, or a slice write failed
//        On failure no Particles is returned; the pieces already taken stay in `run_memory`.
// Read: docs/method-paper/fluidity-method.typ <sec-particles>
std::expected<Particles, ParticlesFailure> BuildParticlesFromSnapshot(
    const ParticlesSettings& settings,
    const ParticlesSnapshot& snapshot,
    const grid::StaggeredGrid& grid,
    RunMemory& run_memory
);

}  // namespace fluidity::particles
