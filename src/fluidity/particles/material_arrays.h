// The raw pointers of one material's arrays, for the GPU functions of the particles module.
//
// Purpose: give a GPU function the addresses of the arrays it reads and writes, without the host-only buffers that own
//   them.
//
// Idea: a material keeps most arrays twice, the committed one and the one a try writes. MaterialArrays holds both
//   addresses of each array as a plain struct, so a GPU function takes it by value. A null pointer means the material
//   does not carry the array. The pointers are GPU pointers for particles built for RunOn::kGpu.
//   Example: for a liquid, springy_deformation.committed is null and position.for_try points at the try's positions.
//
// Owns:    ArrayPointers, MaterialArrays
// Uses:    Vec3, Mat3, PlateSide (contact/solid_shapes.h), ParticleSizeLevel (particles/particle_fields.h)
// Used by: the GPU functions of the particles module, through ToMaterialArrays (particles/particles_storage.h)
// Read:    docs/method-paper/fluidity-method.typ <sec-particles>

#pragma once

#include <cstdint>

#include "fluidity/base/mat3.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/particles/particle_fields.h"

namespace fluidity::particles {

// The two buffers of one array: the committed values and the buffer a try writes.
template <typename Value>
struct ArrayPointers {
  Value* committed = nullptr;
  Value* for_try = nullptr;
};

// The arrays of one material. Each pointer is at particle 0 (or block 0 for the tables).
struct MaterialArrays {
  ArrayPointers<std::uint64_t> id;
  ArrayPointers<Vec3> position;
  ArrayPointers<Vec3> position_when_grouped;
  ArrayPointers<Vec3> velocity_for_next_step;
  ArrayPointers<Mat3> fitted_velocity_change;
  ArrayPointers<double> mass;
  ArrayPointers<double> rest_volume;
  ArrayPointers<double> volume_ratio;
  ArrayPointers<std::uint8_t> flags;
  ArrayPointers<ParticleSizeLevel> size_level;
  ArrayPointers<std::uint8_t> merge_wait_passes;  // Null for a material that keeps its count.
  ArrayPointers<double> ingredient_fractions;  // ingredient_count values for each particle; null when it is 1.
  ArrayPointers<Mat3> springy_deformation;
  ArrayPointers<double> permanent_volume_change;
  ArrayPointers<contact::PlateSide> plate_side;
  ArrayPointers<std::uint64_t> group_begin;  // max_cell_blocks + 1 entries.
  ArrayPointers<std::uint32_t> cell_begin;  // 64 entries for each of max_cell_blocks blocks.
  Vec3* velocity_for_this_step = nullptr;  // One buffer, used inside a try.
};

}  // namespace fluidity::particles
