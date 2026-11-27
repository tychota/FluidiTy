// The settings a particles object is built from.
//
// Purpose: say how many materials there are, what arrays each one carries and how many particles it may hold.
//
// Idea: every material has its own arrays (particles/particle_fields.h). Its settings name the arrays it asks for
//   beyond the common ones, how many liquids mix inside it, and whether the count of its particles may change. A
//   material is found by its position in the list of ParticlesSettings, never by its id.
//
// Owns:    MaterialParticlesSettings, ParticlesSettings
// Uses:    CPU-only guard (base/cpu_only.h), CpuMemory (base/buffer.h), RunOn (base/run_on.h), CountRule and
//          ExtraFields (particles/particles_error.h)
// Used by: the particles object, the step, which builds it from the ready scene, and the tests of the particles module
// Read:    docs/method-paper/fluidity-method.typ <sec-particles>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <cstddef>
#include <cstdint>
#include <span>

#include "fluidity/base/buffer.h"
#include "fluidity/base/run_on.h"
#include "fluidity/particles/particles_error.h"

namespace fluidity::particles {

// What one material of the scene asks of its particles.
struct MaterialParticlesSettings {
  std::uint64_t material_id = 0;  // Stable id from the ready scene. Nonzero, unique.
  std::uint32_t ingredient_count = 1;  // Ingredients of one material mix freely; two materials never mix.
  ExtraFields extra_fields{};
  CountRule count_rule = CountRule::kMayBeSplitAndMerged;
  std::size_t max_particle_count = 0;  // Limit. The step may raise it with ApplyParticleLimits.
};

// What a whole particles object is built from.
struct ParticlesSettings {
  std::span<const MaterialParticlesSettings> materials;  // material_index is the position in this list.
  std::size_t max_added_per_try = 0;  // Limit on particles waiting to be grouped in.
  // Sizes group_begin, cell_begin, written marks and loaded block origin: the grid's GridSettings::max_cell_blocks
  // (for a loaded try, the batch plan's max_loaded_blocks). Zero: kBadInput. A grid with more blocks is
  // kTooManyParticles at grouping, magnitude = block count.
  std::uint32_t max_cell_blocks = 0;
  RunOn run_on = RunOn::kCpu;
  // For RunOn::kCpu only: kLockedForCopies in a batched run, where the arrays are copied to the GPU every pass
  // (base/buffer.h).
  CpuMemory cpu_memory = CpuMemory::kOrdinary;
};

}  // namespace fluidity::particles
