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
//          BuildParticlesFromEntries, ApplyCountRuleStack, ComputeAllocatedBytes, ApplyNextParticleIdForTest,
//          ApplyCommittedIdForTest, ApplyMergeWaitPassesForTest, CommittedStateForTest, ApplyCommittedStateForTest,
//          MaterialTryState, LoadedGridPiece, ParticlesTryState, ParticlesTryAccess, ToArrayBit,
//          BuildFieldsFromBuffers, ApplyRemovalMarkForTest, FindFirstPartlyWrittenBlock, ApplyGroupingWrittenMarks,
//          BuildMergeWaitPassesToChange
// Uses:    CPU-only guard (base/cpu_only.h), Buffer (base/buffer.h), MemoryEstimateEntry (base/memory_count.h),
//          RunMemory (base/run_memory.h), OrderBuffers (base/stable_order.h), SumBuffers (base/ordered_sums.h),
//          Particles, ParticlesSettings (particles/particles.h), MaterialArrays (particles/material_arrays.h),
//          ParticlesTry (particles/particles_try.h), ParticlesArray (particles/particle_memory_estimate.h),
//          CountRuleStatus (particles/adjust_particle_count_steps.h)
// Used by: particles/particles_cpu.cc, the try, adding and grouping of the particles module, and its tests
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
#include "fluidity/particles/adjust_particle_count_steps.h"
#include "fluidity/particles/material_arrays.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particle_memory_estimate.h"
#include "fluidity/particles/particles.h"
#include "fluidity/particles/particles_error.h"
#include "fluidity/particles/particles_try.h"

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
  // For a material that may be split and merged: the number of descendants of each particle of a range, then its
  // exclusive prefix sum in place (one entry for each particle), and the number of merged particles of each cell
  // place of the range, likewise (one entry for each cell place).
  Buffer<std::uint32_t> count_rule_counts;
  Buffer<std::uint32_t> count_rule_cell_counts;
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
  // One entry each, written through a const Particles: mutable, since neither use changes a value of the particles.
  // CheckParticles writes the lowest failing id and the failure record on the GPU. CheckGrouping writes both for the
  // move check. A grouping uses lowest_failing_id for the outside id and the kept count.
  mutable Buffer<std::uint64_t> lowest_failing_id;
  mutable Buffer<ParticlesFailure> run_on_failure;
  // The count rule's working records, empty when no material may be split and merged. Zeroed or written whole by each
  // pass before use, so nothing is allocated while a pass runs.
  Buffer<CountRuleStatus> count_rule_statuses;  // One for each material that may be split and merged.
  // The new particles of each block and each such material: entry [block * (number of such materials) + the material's
  // rank among them].
  Buffer<std::uint64_t> count_rule_block_items;
  Buffer<double> count_rule_energy_change;  // One partial for each cell block.
  Buffer<double> count_rule_energy_lost;  // One partial for each cell block.
};

// What a try has done to one material so far.
struct MaterialTryState {
  // Particles in the try's arrays: the committed ones until a grouping, then those that grouping kept and brought in.
  std::size_t particle_count = 0;
  std::size_t waiting_count = 0;  // Particles in the waiting list.
  std::size_t removal_mark_count = 0;  // Entries of removal_marks that are not 0.
  // One bit for each array, as ToArrayBit gives it: set when the newest values of the array are in its try buffer.
  std::uint32_t changed_arrays = 0;
  // Set when some entry of the material's written_marks may be non-zero, so that ending the try clears the buffer and
  // the next try finds every mark zero. A try that changes no array never touches the buffer.
  bool has_written_marks = false;
};

struct ParticlesTryState;

// What WriteParticleGroups loaded into a try: where each loaded block came from, and the range the batch owns. Kept in
// the try, since only the CPU code of the module reads it.
struct LoadedGridPiece {
  // The piece map: for each block of the piece, in the piece's block order, its index in the whole grid.
  std::vector<grid::CellBlockIndex> block_in_whole_grid;
  grid::CellBlockRange range_in_piece{};  // The range as a run of the piece's blocks.
  grid::CellBlockRange range_in_whole_grid{};  // The same blocks as indexes of the whole grid.
  // The state of the whole try that was loaded from, and its grouping_count then. ReadParticleGroups compares them
  // with the whole try it is given: a different try, or a regroup in between, leaves the loaded particles in other
  // places. Only compared, never read through.
  const ParticlesTryState* whole_state = nullptr;
  std::uint64_t whole_grouping_count = 0;
};

// What a try holds. The committed values are in the ParticlesStorage and change only at a commit.
struct ParticlesTryState {
  std::vector<MaterialTryState> materials;  // One for each material.
  std::uint64_t next_particle_id = 1;  // Greater than every id the try or its particles gave.
  std::uint32_t block_count = 0;  // Blocks of the try's grouping: the committed one until the try groups.
  grid::GridVersion grid_version{.value = 0};  // The grid version of that grouping.
  bool has_grouped = false;  // GroupParticlesByBlock ran in this try.
  // How many times GroupParticlesByBlock succeeded in this try. A regroup can move particles inside a block and keep
  // every block count, so this is what tells a copy of the try's groups from the groups it holds now.
  std::uint64_t grouping_count = 0;
  // One byte for each block of the try's grouping: 1 when AdjustParticleCount adjusted the block since the last
  // grouping, else 0. Each successful grouping sets every byte to 0. Empty until the try groups.
  std::vector<std::uint8_t> is_block_adjusted;
  // Set when WriteParticleGroups was called on this try: a loaded try never removes particles.
  bool is_loaded_try = false;
  // The piece of the last successful WriteParticleGroups. Empty until then, after a failed call, and after a grouping
  // of this try: ReadParticleGroups needs it.
  std::optional<LoadedGridPiece> loaded_piece;
};

// The bit of an array in MaterialTryState::changed_arrays.
constexpr std::uint32_t ToArrayBit(ParticlesArray array) {
  return std::uint32_t{1} << static_cast<std::uint32_t>(array);
}

// Every array of a material has a bit in the 32 bits of changed_arrays; the arrays that exist once come after
// kCountRuleCellCounts and have none.
static_assert(static_cast<std::uint32_t>(ParticlesArray::kCountRuleCellCounts) < 32);

// The way the module's own code gets inside a ParticlesTry. Each function requires a try that holds its state.
struct ParticlesTryAccess {
  static ParticlesTry Make(Particles& particles, std::unique_ptr<ParticlesTryState> state);
  static Particles& Owner(const ParticlesTry& particles_try);
  static ParticlesTryState& State(ParticlesTry& particles_try);
  static const ParticlesTryState& State(const ParticlesTry& particles_try);
  // Ends the try without a commit: the committed values stay as they were and a new try may start.
  static void Drop(ParticlesTry& particles_try);
  // Ends the try and gives its state, for CommitTry.
  static std::unique_ptr<ParticlesTryState> Take(ParticlesTry& particles_try);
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

// Raises the GPU's per-thread stack to what the count rule's GPU functions need, once, when the particles are built on
// the GPU and some material may be split and merged; does nothing otherwise, and in a build without GPU code. The
// driver takes the memory at once and keeps it, so a GPU too full for it fails here, at setup, and not in a pass.
// BuildParticles calls it after the buffers are built.
// Fails: kOutOfMemory     the GPU could not provide the stack (magnitude the bytes: the stack of the largest function
//                         times the threads the GPU holds at once)
//        kRunOnCallFailed a query or the setting failed, or the GPU gave a smaller stack than asked
std::expected<void, ParticlesFailure> ApplyCountRuleStack(const ParticlesSettings& settings);

// Checks the settings alone, as BuildParticles does before it takes any memory. Zero materials is allowed.
// Fails: kBadInput for max_cell_blocks of 0; for a material, with its index, a material_id of 0 (magnitude 0), a
//   material_id used by an earlier material (magnitude the id), a max_particle_count of 0, or an ingredient_count of 0
//   or above kMaxIngredientCount (magnitude the count).
std::expected<void, ParticlesFailure> CheckParticlesSettings(const ParticlesSettings& settings);

// BuildParticles with the entries it must agree with. The public form passes BuildParticlesMemoryEstimate(settings);
// a test passes other entries to reach kInternalFault.
// Fails: as BuildParticles; kInternalFault when the entries differ from the arrays BuildParticlesArrayPlan lists, in
//   count, name, copies or bytes.
std::expected<Particles, ParticlesFailure> BuildParticlesFromEntries(
    const ParticlesSettings& settings,
    std::span<const MemoryEstimateEntry> estimate,
    RunMemory& run_memory
);

// Gives the arrays of one material for a run of cell blocks, as BuildFieldsToRead does, for `block_total` blocks of
// grouping. An array whose bit is set in `changed_arrays` (ToArrayBit) points at its try buffer, any other at its
// committed buffer; its group_begin entries come from the buffer of kGroupBegin.
// Requires: material_index < storage.materials.size().
// Fails: as BuildFieldsToRead of Particles.
std::expected<ParticleFields, ParticlesFailure> BuildFieldsFromBuffers(
    const ParticlesStorage& storage,
    std::size_t material_index,
    grid::CellBlockRange cell_blocks,
    std::uint32_t block_total,
    std::uint32_t changed_arrays
);

// Finds the lowest cell block, among the first `block_count`, where an array that the try changed lacks its written
// mark: some array of `changed_arrays` that has a Field (every changed array but those only a grouping writes, such as
// id and position_when_grouped, and velocity_for_this_step, which is never committed) is written for some of these
// blocks and not for all. Returns `block_count` when every such array is written for every block, or none is changed.
// Fails: the BufferError of the read of the marks (kRunOnCallFailed on the GPU).
std::expected<std::uint32_t, BufferError>
FindFirstPartlyWrittenBlock(const MaterialStorage& arrays, std::uint32_t changed_arrays, std::uint32_t block_count);

// Lets a read see the newest value of each block of an array that a stage wrote for some blocks only. For each array
// of `fields` that is in `changed_arrays`, has a Field and is written for some blocks of the range and not for all,
// copies the committed values of the particles of each run of unwritten blocks into the try buffer (one slice copy for
// each run), so that the try buffer then holds the newest value of every block of the range. The written marks and
// the committed buffers are not changed, and no newest value changes: the blocks copied were read from the committed
// buffer before and are read from the try buffer after. An array that no block of the range wrote, or that every block
// wrote, is left alone. So a const read of a try may call it.
// Requires: the range lies inside the blocks of the try's grouping; `changed_arrays` is the try's record.
// Fails: the BufferError of a read of the marks or of group_begin, or of a copy (kRunOnCallFailed on the GPU).
std::expected<void, BufferError> CopyCommittedValuesOfUnwrittenBlocks(
    MaterialStorage& arrays,
    std::uint32_t changed_arrays,
    FieldList fields,
    grid::CellBlockRange cell_blocks
);

// Makes the written marks of the first `block_count` blocks say that a grouping wrote every array the material carries
// (an array of Field, but velocity_for_this_step), and the marks of the blocks after them say nothing. A grouping
// reorders every array in full, so afterwards no array is partly written, whatever a stage wrote before it.
// The marks are written with one copy (WriteBuffer), so the buffer may be on either processor.
// Fails: the BufferError of the write (kRunOnCallFailed on the GPU). The state is updated first, so the end of the try
//   clears whatever was written.
std::expected<void, BufferError>
ApplyGroupingWrittenMarks(MaterialStorage& arrays, MaterialTryState& material_state, std::uint32_t block_count);

// Gives AdjustParticleCount the merge_wait_passes array of a material for a range of cell blocks, as
// BuildFieldsToChange gives any array (the same read and write buffers, the same copy of the blocks not yet written),
// and sets the written mark of the range. BuildFieldsToChange cannot name this array: no stage but the count rule
// writes it.
// Fails: kBadInput      as BuildFieldsToChange
//        kWrongFields   the material keeps its count and so carries no merge_wait_passes
//        kRunOnCallFailed, kInternalFault  as BuildFieldsToChange
std::expected<ArrayToChange<std::uint8_t>, ParticlesFailure>
BuildMergeWaitPassesToChange(ParticlesTry& particles_try, std::size_t material_index, grid::CellBlockRange cell_blocks);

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

// Sets the removal mark of one particle of a material in the try, and keeps the count of marks right. RemoveParticles
// sets the marks 1 to 4 (1 plus a RemoveReason); this sets any mark, such as the 255 that AdjustParticleCount gives a
// particle that a split or a merge replaced.
// Fails: kBadInput for a material_index out of range, a particle_index not below the material's particle_count in the
//   try, or particles on the GPU.
std::expected<void, ParticlesFailure> ApplyRemovalMarkForTest(
    ParticlesTry& particles_try,
    std::size_t material_index,
    std::size_t particle_index,
    std::uint8_t removal_mark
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
