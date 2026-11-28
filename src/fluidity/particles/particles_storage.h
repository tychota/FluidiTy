// Everything a Particles owns, for the CPU code of the particles module and its tests.
//
// Purpose: name every buffer and every number a Particles holds, so the builders, the limit change and the field reads
//   get at them in one way while other modules see only the class.
//
// Idea: the object keeps its settings, its counts and versions, and one MaterialStorage for each material: the arrays
//   that a try can change as an ArrayPair (the committed buffer and the buffer a try writes), the arrays only a try
//   uses, the working buffers of grouping and the waiting list. Beside them it keeps the order buffers, the sum
//   buffers, and the two records the GPU writes failures to. Every buffer is a piece of a RunMemory, taken in the order
//   of the memory estimate. The functions ending in ForTest set what no public call sets yet.
//   Example: the storage of one liquid of 1,000 particles holds an ArrayPair<Vec3> position of two buffers of 1,000
//   values, and an empty ArrayPair<Mat3> springy_deformation.
//
// Words:
//   committed        the buffer that holds the values the last commit kept
//   try buffer       the other buffer of an ArrayPair, the one a try writes
//   waiting list     particles that were given an id and have no index yet
// Owns:    ArrayPair, WaitingList, MaterialStorage, ParticlesStorage, ParticlesAccess, ToStorage, ToMaterialArrays,
//          BuildParticlesFromEntries, ComputeAllocatedBytes, ApplyNextParticleIdForTest, ApplyCommittedIdForTest,
//          ApplyMergeWaitPassesForTest, CommittedStateForTest, ApplyCommittedStateForTest
// Uses:    CPU-only guard (base/cpu_only.h), Buffer (base/buffer.h), MemoryEstimateEntry (base/memory_count.h),
// RunMemory
//          (base/run_memory.h), OrderBuffers (base/stable_order.h), SumBuffers (base/ordered_sums.h), Particles,
//          ParticlesSettings (particles/particles.h), MaterialArrays (particles/material_arrays.h)
// Used by: particles/particles_cpu.cc and the tests of the particles module
// Read:    docs/method-paper/fluidity-method.typ <sec-particles>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/mat3.h"
#include "fluidity/base/memory_count.h"
#include "fluidity/base/ordered_sums.h"
#include "fluidity/base/run_memory.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/stable_order.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/particles/material_arrays.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particles.h"
#include "fluidity/particles/particles_error.h"

namespace fluidity::particles {

// The two buffers of one array. Empty (size 0) when the material does not carry the array.
template <BufferValue Value>
struct ArrayPair {
  Buffer<Value> committed;
  Buffer<Value> for_try;
};

// One buffer of each carried array that the waiting list holds, max_added_per_try values each (ingredient_count times
// that for ingredient_fractions).
struct WaitingList {
  Buffer<std::uint64_t> id;
  Buffer<Vec3> position;
  Buffer<Vec3> velocity_for_next_step;
  Buffer<Mat3> fitted_velocity_change;
  Buffer<double> mass;
  Buffer<double> rest_volume;
  Buffer<double> volume_ratio;
  Buffer<std::uint8_t> flags;
  Buffer<ParticleSizeLevel> size_level;
  Buffer<std::uint8_t> merge_wait_passes;
  Buffer<double> ingredient_fractions;
  Buffer<Mat3> springy_deformation;
  Buffer<double> permanent_volume_change;
  Buffer<contact::PlateSide> plate_side;
};

// The buffers of one material.
struct MaterialStorage {
  ArrayPair<std::uint64_t> id;
  ArrayPair<Vec3> position;
  ArrayPair<Vec3> position_when_grouped;
  ArrayPair<Vec3> velocity_for_next_step;
  ArrayPair<Mat3> fitted_velocity_change;
  ArrayPair<double> mass;
  ArrayPair<double> rest_volume;
  ArrayPair<double> volume_ratio;
  ArrayPair<std::uint8_t> flags;
  ArrayPair<ParticleSizeLevel> size_level;
  ArrayPair<std::uint8_t> merge_wait_passes;
  ArrayPair<double> ingredient_fractions;
  ArrayPair<Mat3> springy_deformation;
  ArrayPair<double> permanent_volume_change;
  ArrayPair<contact::PlateSide> plate_side;
  ArrayPair<std::uint64_t> group_begin;
  ArrayPair<std::uint32_t> cell_begin;
  // Only a try uses these.
  Buffer<Vec3> velocity_for_this_step;
  Buffer<std::uint8_t> removal_marks;
  Buffer<FieldList> written_marks;
  Buffer<std::uint32_t> loaded_block_origin;
  // Working buffers.
  Buffer<std::uint64_t> grouping_keys;
  Buffer<std::uint32_t> first_order;
  Buffer<std::uint32_t> second_order;
  Buffer<std::uint64_t> regroup_working_array;
  Buffer<std::uint32_t> count_rule_counts;  // GPU only, for a material that may be split and merged.
  WaitingList waiting_list;
};

// Everything one Particles owns.
struct ParticlesStorage {
  std::vector<MaterialParticlesSettings> materials;
  std::vector<std::size_t> particle_counts;
  std::size_t max_added_per_try = 0;
  std::uint32_t max_cell_blocks = 0;
  RunOn run_on = RunOn::kCpu;
  CpuMemory cpu_memory = CpuMemory::kOrdinary;
  double time = 0;
  std::uint64_t state_version = 0;
  std::uint64_t grouping_version = 0;
  grid::GridVersion grid_version{.value = 0};
  std::uint64_t next_particle_id = 1;
  std::uint32_t grouped_block_count = 0;  // Blocks of the committed grouping; 0 before the first grouping.
  bool try_in_progress = false;  // Set by BuildTry, cleared by CommitTry and RejectTry.
  std::vector<MaterialStorage> arrays;  // One for each material.
  std::optional<OrderBuffers> order_buffers;
  std::optional<SumBuffers> sum_buffers;
  Buffer<std::uint64_t> lowest_failing_id;  // One entry.
  Buffer<ParticlesFailure> run_on_failure;  // One entry.
};

// The way the module's own code gets inside a Particles.
struct ParticlesAccess {
  static Particles Make(std::unique_ptr<ParticlesStorage> storage);
  static ParticlesStorage& Storage(Particles& particles);
  static const ParticlesStorage& Storage(const Particles& particles);
  // Gives `particles` the storage and returns the old one.
  static std::unique_ptr<ParticlesStorage> Replace(Particles& particles, std::unique_ptr<ParticlesStorage> storage);
};

inline ParticlesStorage& ToStorage(Particles& particles) {
  return ParticlesAccess::Storage(particles);
}

inline const ParticlesStorage& ToStorage(const Particles& particles) {
  return ParticlesAccess::Storage(particles);
}

// The raw pointers of the arrays of one material. Requires: material_index < material_count().
MaterialArrays ToMaterialArrays(Particles& particles, std::size_t material_index);

// BuildParticles with the entries it must agree with. The public form passes BuildParticlesMemoryEstimate(settings);
// a test passes other entries to reach kInternalFault.
// Fails: as BuildParticles; kInternalFault when the entries differ from the arrays BuildParticlesArrayPlan lists, in
//   count, name, copies or bytes.
std::expected<Particles, ParticlesFailure> BuildParticlesFromEntries(
    const ParticlesSettings& settings,
    std::span<const MemoryEstimateEntry> estimate,
    RunMemory& run_memory
);

// Bytes: the exact bytes of every buffer of the object, without the rounding of memory pieces, so that it equals
// ComputeMemoryBytes of the estimate (with any counts).
std::uint64_t ComputeAllocatedBytes(const Particles& particles);

// Sets next_particle_id.
void ApplyNextParticleIdForTest(Particles& particles, std::uint64_t next_particle_id);

// Writes `ids` as the first committed ids of the material and sets its particle count to ids.size().
// Fails: kBadInput for a material_index out of range or more ids than max_particle_count.
std::expected<void, ParticlesFailure>
ApplyCommittedIdForTest(Particles& particles, std::size_t material_index, std::span<const std::uint64_t> ids);

// Writes the first committed merge_wait_passes of the material.
// Fails: kBadInput for a material_index out of range, a material that keeps its count, or more values than its particle
//   count.
std::expected<void, ParticlesFailure> ApplyMergeWaitPassesForTest(
    Particles& particles,
    std::size_t material_index,
    std::span<const std::uint8_t> merge_wait_passes
);

// The committed numbers that no public call sets before a commit exists.
struct CommittedStateForTest {
  double time = 0;
  std::uint64_t state_version = 0;
  std::uint64_t grouping_version = 0;
  grid::GridVersion grid_version{.value = 0};
  std::uint32_t grouped_block_count = 0;
};

void ApplyCommittedStateForTest(Particles& particles, const CommittedStateForTest& state);

}  // namespace fluidity::particles
