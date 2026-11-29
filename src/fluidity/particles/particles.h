// The particles object: the arrays of every material's particles, their limits and the memory they take.
//
// Purpose: say how many materials there are, what arrays each one carries and how many particles it may hold, and
//   build the object that owns those arrays on the CPU or on the GPU.
//
// Idea: every material has its own arrays (particles/particle_fields.h). Its settings name the arrays it asks for
//   beyond the common ones, how many liquids mix inside it, and whether the count of its particles may change. A
//   material is found by its position in the list of ParticlesSettings, never by its id. BuildParticles takes every
//   array from one RunMemory at the material's limit, in the order of the memory estimate
//   (particles/particle_memory_estimate.h), so the memory it hands out equals the memory the estimate counted.
//   ApplyParticleLimits raises the limits: it builds the arrays again at the new limits in a new RunMemory and copies
//   the committed values, or leaves the object as it was. A fresh object holds no particles; BuildFieldsToRead reads
//   its committed arrays.
//   Example: one liquid with max_particle_count 1,000, max_added_per_try 100 and max_cell_blocks 64 on the CPU holds
//   13 arrays with two buffers each, 4 for a try, 4 working arrays and 10 for the waiting list, and starts with
//   particle_count 0, time 0, both versions 0 and next_particle_id 1.
//
// Words:
//   committed        the values that last step's commit kept; they change only in CommitTry and ApplyParticleLimits
//   limit            max_particle_count, max_added_per_try and max_cell_blocks: the sizes the arrays are built at
//   waiting list     particles that were given an id and have no index yet
// Owns:    MaterialParticlesSettings, ParticlesSettings, Particles, BuildParticles, ApplyParticleLimits,
//          BuildFieldsToRead, kFractionSumTolerance
// Uses:    CPU-only guard (base/cpu_only.h), CpuMemory (base/buffer.h), RunMemory (base/run_memory.h), RunOn
//          (base/run_on.h), CountRule, ExtraFields and ParticlesFailure (particles/particles_error.h), ParticleFields
//          (particles/particle_fields.h), CellBlockRange and GridVersion (grid/grid_ids.h)
// Implementation uses: BuildBuffer, CopyBuffer (base/buffer.h), BuildOrderBuffers (base/stable_order.h),
//          BuildSumBuffers (base/ordered_sums.h), CheckCanRunOn (base/check_can_run_on.h), ToParticlesFailure
//          (particles/particles_error_message.h), BuildParticlesArrayPlan (particles/particle_memory_estimate.h)
// Used by: the step, which builds it from the ready scene, every stage of the particles module, and the tests of the
//          particles module
// Read:    docs/method-paper/fluidity-method.typ <sec-particles>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <span>

#include "fluidity/base/buffer.h"
#include "fluidity/base/run_memory.h"
#include "fluidity/base/run_on.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/particles/particle_fields.h"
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

struct ParticlesStorage;
struct ParticlesAccess;

// Owns every per-particle array, on the CPU or on the GPU. Move-only. Committed values change only in CommitTry and
// ApplyParticleLimits. A moved-from object holds nothing: call none of its functions but the destructor and
// assignment.
class Particles {
 public:
  Particles(const Particles&) = delete;
  Particles& operator=(const Particles&) = delete;
  Particles(Particles&& other) noexcept;
  Particles& operator=(Particles&& other) noexcept;
  ~Particles();

  [[nodiscard]] double time() const;  // s. The committed time the values describe.
  [[nodiscard]] std::uint64_t state_version() const;  // Grows by one at each CommitTry.
  [[nodiscard]] std::uint64_t grouping_version() const;  // Grows whenever the committed order changes.
  [[nodiscard]] grid::GridVersion grid_version() const;  // The grid version the committed grouping was made for.
  [[nodiscard]] std::uint64_t next_particle_id() const;  // Greater than every id ever given.
  [[nodiscard]] RunOn run_on() const;
  [[nodiscard]] std::size_t material_count() const;
  // Requires: material_index < material_count(), checked by assert in debug builds.
  [[nodiscard]] const MaterialParticlesSettings& material(std::size_t material_index) const;
  // The committed particles of the material. Requires: material_index < material_count(), as above.
  [[nodiscard]] std::size_t particle_count(std::size_t material_index) const;

 private:
  friend struct ParticlesAccess;

  explicit Particles(std::unique_ptr<ParticlesStorage> storage);

  // Everything the object owns, in particles/particles_storage.h, which only the CPU code of the module includes.
  std::unique_ptr<ParticlesStorage> storage_;
};

// Allocates every array at its limit, as pieces of `run_memory`, in the order of BuildParticlesMemoryEstimate. The
// object starts with no particles: every count 0, time 0, both versions 0, a grid version of 0 and next_particle_id 1.
//
// Method: checks the processor, then the settings, then takes one memory piece for each copy of each entry that
//   BuildParticlesArrayPlan lists (particles/particle_memory_estimate.h): the committed and try copies of each array of
//   each material, the arrays of a try, the working buffers, the waiting list, and the arrays that exist once (the
//   order buffers, the sum buffers, the lowest failing id and the GPU failure). The block is not larger than its
//   estimate needs, so a RunMemory built from the estimate is used up to the byte.
// Example: for one liquid of 1,000 particles with 100 waiting and 64 blocks, a RunMemory of
//   ComputeRunMemoryBytes(BuildParticlesMemoryEstimate(settings), {}, MemoryWhere::kRunOn) bytes has
//   unused_bytes() == 0 afterwards.
// Requires: settings.run_on == run_memory.run_on(), checked by assert in debug builds after CheckCanRunOn passed. In a
//   GPU run, CPU particles get the run's CPU run memory, built with settings.cpu_memory. The run memory outlives the
//   particles. settings.materials need only live during the call: the object keeps its own copy.
// Fails: kBadInput          max_cell_blocks is 0; a material_id is 0 or repeated (material_index: the later one); a
//                           max_particle_count is 0 (material_index; magnitude 0); an ingredient_count is 0 or
//                           above kMaxIngredientCount (magnitude the value); the most items of the order buffers,
//                           which hold 32-bit indexes, is above 2^32 - 1 (magnitude the item count)
//        kOutOfMemory       a piece does not fit in the run memory, or the processor could not give it (material_index
//                           the material of the array, magnitude the bytes of the piece asked)
//        kRunOnCallFailed   CheckCanRunOn failed for settings.run_on, or a call to it failed
//        kInternalFault     the pieces BuildParticles takes differ from the estimate (a fault in FluidiTy)
//        On failure no Particles is returned; the pieces already taken stay in the run memory (a piece is never freed
//        alone).
// Read: docs/method-paper/fluidity-method.typ <sec-particles>
std::expected<Particles, ParticlesFailure> BuildParticles(const ParticlesSettings& settings, RunMemory& run_memory);

// Raises the limits: max_particle_counts, one for each material and each at least the material's current particle
// count, and max_cell_blocks, at least the object's current value (so at least the committed grouping's block count).
// Reallocates the particle arrays and the per-block tables (group_begin, cell_begin, written marks, loaded block
// origin) at the new limits and copies the committed values. It takes max_cell_blocks, so step::ApplyLimits raises the
// grid limit and the particles' block limit in one call.
//
// Method: checks the call, builds the whole new set of arrays as pieces of `run_memory`, the new run memory that
//   step::ApplyLimits reserved for the whole new plan, then copies the committed values of each array
//   (particle_count values of each material; the group_begin and cell_begin of the committed grouping) into the new
//   arrays, and only then replaces the old arrays, so a failed call changes nothing in the object. The old arrays free
//   nothing: their run memory is freed whole by the step. Time, versions, grid version, next_particle_id, particle
//   counts and the committed grouping's block count are kept; the arrays of a try, the working buffers and the waiting
//   list start as zero bytes, because nothing in them survives a call.
// Requires: particles.run_on() == run_memory.run_on(), checked by assert in debug builds; the run memory outlives the
//   particles. Not inside a try.
// Fails: kBadInput        max_particle_counts has a different size from material_count(), a limit is below the current
//                         count of its material (material_index, magnitude the count), max_cell_blocks is below the
//                         current value (magnitude the current value), or the new limits fail the checks of
//                         BuildParticles (so a limit of 0 fails, with material_index and magnitude 0)
//        kTryInProgress   inside a try
//        kOutOfMemory     as BuildParticles
//        kRunOnCallFailed as BuildParticles, or a copy failed
//        kInternalFault   as BuildParticles
//        On failure the particles are unchanged and usable; the pieces already taken stay in the run memory.
std::expected<void, ParticlesFailure> ApplyParticleLimits(
    Particles& particles,
    std::span<const std::size_t> max_particle_counts,
    std::uint32_t max_cell_blocks,
    RunMemory& run_memory
);

// Gives the committed arrays of one material for a run of cell blocks of the committed grouping: the pointers of
// ParticleFields (particles/particle_fields.h) for particle 0 of the material, and the particles of the range as
// [group_begin[0], group_begin[block_count]).
//
// Method: checks the range against the blocks of the committed grouping, reads the two group_begin entries that bound
//   the range (one tiny read from the GPU for GPU particles), and points each field at the committed buffer; an array
//   the material does not carry is null, and velocity.for_this_step is null (no try is alive). A material that has no
//   grouping yet, or a grid with no block, gives a ParticleFields of 0 particles.
// Example: after a grouping of 3 blocks with group_begin {0, 3, 4, 6}, the range {first_block 1, block_count 2} gives
//   particle_count 3 and group_begin pointing at the entry of block 1.
// Fails: kBadInput      material_index is not below material_count(), or the range is not inside the blocks of the
//                       committed grouping, or it is empty while the grouping has a block
//        kRunOnCallFailed  the read of group_begin from the GPU failed
//        kInternalFault    the read of group_begin failed in a way no call produces
std::expected<ParticleFields, ParticlesFailure>
BuildFieldsToRead(const Particles& particles, std::size_t material_index, grid::CellBlockRange cell_blocks);

// The most the fractions of one particle may differ from 1 in their sum. No unit. 8 ingredients, a few rounding steps
// each. CheckParticles uses it.
inline constexpr double kFractionSumTolerance = 1e-12;

}  // namespace fluidity::particles
