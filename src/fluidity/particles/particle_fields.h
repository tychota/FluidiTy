// The arrays of a material's particles, the list of them a stage may change, and the size level of a particle.
//
// Purpose: name every per-particle array once, so a stage, a snapshot and a batch copy all say which arrays they mean,
//   and give a particle's size its own type.
//
// Idea: a material keeps one array for each thing a particle carries (position, velocity, mass and so on), grouped by
//   cell block. ParticleFields holds pointers to those arrays for one run of cell blocks. A stage that changes an array
//   gets an ArrayToChange: the newest values to read and a place to write. Field names an array that may change, as one
//   bit, and FieldList is a set of those bits. A particle's size is a ParticleSizeLevel, a type of its own: it can
//   differ from the size level of the cell the particle is in, until the count rule splits or merges it.
//
// Words:
//   size level  0 for the biggest cell or particle; each size level halves the width
//   particle size  follows the cell: eight particles of size level l fill one cell of size level l
// Owns:    kMaxIngredientCount, kCarriesFittedChange, kHasOwnMotion, ParticleSizeLevel, ToSizeLevel,
//          ToParticleSizeLevel, ComputeSmallerSizeLevel, ComputeBiggerSizeLevel, ParticleFields, ArrayToChange, Field,
//          FieldList, ToFieldList, HasField, ParticleFieldsToChange, ParticleAmounts, kFractionSumTolerance
// Uses:    FLUIDITY_CPU_AND_GPU (base/cpu_and_gpu.h), Vec3, Mat3, RunOn, PerParticleVelocity, PlateSide
//          (contact/solid_shapes.h), CellBlockRange and SizeLevel (grid/grid_ids.h)
// Used by: every particles function that reads or changes particle arrays, and the transfer and step modules
// Read:    docs/method-paper/fluidity-method.typ <sec-particles>

#pragma once

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <initializer_list>

#include "fluidity/base/cpu_and_gpu.h"
#include "fluidity/base/mat3.h"
#include "fluidity/base/per_particle_velocity.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_ids.h"

namespace fluidity::particles {

inline constexpr std::uint32_t kMaxIngredientCount = 8;  // Limit per material. Same value as main.

// Bits of the per-particle flags byte.
inline constexpr std::uint8_t kCarriesFittedChange = 1;  // Off: fitted_velocity_change is ignored.
inline constexpr std::uint8_t kHasOwnMotion = 2;  // Off until the particle has been through one GridToParticles.

// The most the fractions of one particle may differ from 1 in their sum. No unit. 8 ingredients, a few rounding steps
// each. CheckParticles and AddParticles use it.
inline constexpr double kFractionSumTolerance = 1e-12;

// How big a particle is, as a step on the same ladder as the grid's cell sizes: eight particles of size level l fill
// one cell of size level l. 0 is the biggest; each step halves the width. A type of its own, because the size level
// of a particle can differ from the size level of the cell it is in, until the count rule splits or merges it. Code
// names the cell's value cell_size_level, never size_level alone.
enum class ParticleSizeLevel : std::uint8_t {
};

// The size level of the cells that particles of this size fill, and back: the only two places where the size level
// of a particle and that of a cell meet. The number does not change.
FLUIDITY_CPU_AND_GPU constexpr grid::SizeLevel ToSizeLevel(ParticleSizeLevel size_level) noexcept {
  return static_cast<grid::SizeLevel>(static_cast<std::uint8_t>(size_level));
}

FLUIDITY_CPU_AND_GPU constexpr ParticleSizeLevel ToParticleSizeLevel(grid::SizeLevel cell_size_level) noexcept {
  return static_cast<ParticleSizeLevel>(static_cast<std::uint8_t>(cell_size_level));
}

// One step smaller (the particles a split makes) and one step bigger (a merged particle).
// Requires: the step exists: for ComputeSmallerSizeLevel the size level is below grid::kMaxSizeLevels - 1, for
// ComputeBiggerSizeLevel it is above 0. Checked by assert; a release build does not check it.
FLUIDITY_CPU_AND_GPU constexpr ParticleSizeLevel ComputeSmallerSizeLevel(ParticleSizeLevel size_level) noexcept {
  assert(static_cast<int>(size_level) < grid::kMaxSizeLevels - 1);
  return static_cast<ParticleSizeLevel>(static_cast<std::uint8_t>(size_level) + 1U);
}

FLUIDITY_CPU_AND_GPU constexpr ParticleSizeLevel ComputeBiggerSizeLevel(ParticleSizeLevel size_level) noexcept {
  assert(static_cast<int>(size_level) > 0);
  return static_cast<ParticleSizeLevel>(static_cast<std::uint8_t>(size_level) - 1U);
}

// Pointers to one material's arrays for one run of cell blocks. Pointers are CPU pointers when the particles were
// built for RunOn::kCpu and GPU pointers for RunOn::kGpu. A null pointer means the material does not carry that
// array. An index into these arrays is valid for one grouping_version only.
struct ParticleFields {
  grid::CellBlockRange cell_blocks{};  // The blocks these pointers cover.
  RunOn run_on = RunOn::kCpu;  // kGpu: GPU pointers.
  std::size_t particle_count = 0;
  const std::uint64_t* id = nullptr;  // Stable identity. Never zero, never reused.
  const Vec3* position = nullptr;  // m, world.
  const Vec3* position_when_grouped = nullptr;  // m, world.
  PerParticleVelocity<const Vec3*> velocity{};  // m/s, world. for_this_step is null outside a try.
  const Mat3* fitted_velocity_change = nullptr;  // 1/s. Papers: APIC matrix C.
  const double* mass = nullptr;  // kg. For gas markers: a positive weight, not a physical mass.
  const double* rest_volume = nullptr;  // m3, at rest density. Papers: reference volume V0.
  // No unit, positive. Current volume / rest volume. Papers: J.
  const double* volume_ratio = nullptr;
  const std::uint8_t* flags = nullptr;  // kCarriesFittedChange | kHasOwnMotion.
  const ParticleSizeLevel* size_level =
      nullptr;  // The particle's own size (above). Not always the size level of its cell.
  // Resize passes this particle has waited, too small for its cell, for a chunk of eight; saturates at 255; 0 when it
  // matches its cell or was just made. Null for a material with CountRule::kKeepsItsCount.
  const std::uint8_t* merge_wait_passes = nullptr;
  std::uint32_t ingredient_count = 1;  // 1..kMaxIngredientCount.
  // No unit. [particle * ingredient_count + ingredient]. The fractions of one particle sum to 1. Null when
  // ingredient_count is 1.
  const double* ingredient_fractions = nullptr;
  const Mat3* springy_deformation = nullptr;  // No unit. Papers: elastic deformation gradient.
  const double* permanent_volume_change = nullptr;  // Natural log. Papers: log plastic Jacobian.
  const contact::PlateSide* plate_side = nullptr;  // Which side of a plate the particle is on.
  // [block - cell_blocks.first_block], count = block_count + 1. Particles of block b are
  // [group_begin[b], group_begin[b+1]).
  const std::uint64_t* group_begin = nullptr;
  // [(block - cell_blocks.first_block) * 64 + place in block]. First particle of that cell place, counted from
  // group_begin[b]. A place ends where the next place of the block begins, or at the end of the group.
  const std::uint32_t* cell_begin = nullptr;
};

// One array a stage is about to change. read[i] is the newest value in this try. write[i] must be assigned for every
// particle. The two may be the same memory: never read read[j], j != i, after writing.
template <typename T>
struct ArrayToChange {
  const T* read = nullptr;
  T* write = nullptr;
};

// An array a stage may change during a step. The same values name the arrays a snapshot or a batch copy carries (3.7,
// 3.8); kMass names an array no stage changes, so BuildFieldsToChange returns kWrongFields for it.
enum class Field : std::uint16_t {
  kPosition = 1,
  kVelocityForNextStep = 2,
  kVelocityForThisStep = 4,  // Never in a snapshot.
  kFittedVelocityChange = 8,
  kVolumeRatio = 16,
  kFlags = 32,
  kSpringyDeformation = 64,
  kPermanentVolumeChange = 128,
  kPlateSide = 256,
  kMass = 512,  // Snapshot and batch copy only.
  // Written only by AdjustParticleCount (its written mark); snapshot and batch copy; BuildFieldsToChange returns
  // kWrongFields for it, as for kMass.
  kMergeWaitPasses = 1024,
};

// Any combination of Field values, one bit each.
struct FieldList {
  std::uint16_t bits = 0;
};

// The list that holds each of the given fields: the bitwise or of their values.
constexpr FieldList ToFieldList(std::initializer_list<Field> fields) {
  std::uint16_t bits = 0;
  for (const Field field : fields) {
    bits = static_cast<std::uint16_t>(bits | static_cast<std::uint16_t>(field));
  }
  return {.bits = bits};
}

// Says whether the list holds the field.
constexpr bool HasField(FieldList list, Field field) {
  return (list.bits & static_cast<std::uint16_t>(field)) != 0;
}

// Same blocks and order as the ParticleFields it was built with.
struct ParticleFieldsToChange {
  grid::CellBlockRange cell_blocks{};
  RunOn run_on = RunOn::kCpu;  // Set from the particles.
  std::size_t particle_count = 0;
  ArrayToChange<Vec3> position{};
  PerParticleVelocity<ArrayToChange<Vec3>> velocity{};  // for_next_step, for_this_step.
  ArrayToChange<Mat3> fitted_velocity_change{};
  ArrayToChange<double> volume_ratio{};
  ArrayToChange<std::uint8_t> flags{};
  ArrayToChange<Mat3> springy_deformation{};
  ArrayToChange<double> permanent_volume_change{};
  ArrayToChange<contact::PlateSide> plate_side{};
};

// kg, m3, kg m/s. What a set of particles amounts to.
struct ParticleAmounts {
  double mass = 0;
  double rest_volume = 0;
  double current_volume = 0;  // Sum of volume_ratio * rest_volume.
  Vec3 momentum{};  // Sum of mass * velocity.for_next_step.
};

}  // namespace fluidity::particles
