// Proves that the shared headers particles/group_particles_by_block_steps.h, particles/material_arrays.h,
// particles/particle_fields.h, particles/particles_error.h, particles/remove_particles_steps.h and
// particles/split_and_merge_math.h compile as GPU code: label no_gpu.
//
// The GPU function below is never launched. Compiling it in the CUDA container makes the CUDA compiler generate GPU
// code for the size level functions of particle_fields.h and for ParticleFields, ArrayToChange,
// ParticleFieldsToChange, ParticleAmounts, ParticlesFailure, CountRule and ExtraFields read and written by GPU code,
// for the split, merge and refill formulas of split_and_merge_math.h, for the grouping key of
// group_particles_by_block_steps.h, and for the sums and marks of remove_particles_steps.h.
// The CUDA compiler generates GPU code for a shared function only where GPU code calls it, so each function is called
// here once. A shared function that calls a CPU-only function fails to compile in the CUDA container. That compile is
// the proof; the test only takes the function's address, which needs no GPU.

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>

#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/particles/group_particles_by_block_steps.h"
#include "fluidity/particles/material_arrays.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particles_error.h"
#include "fluidity/particles/remove_particles_steps.h"
#include "fluidity/particles/split_and_merge_math.h"

namespace fluidity::particles {
namespace {

// Reads the arrays of `fields`, writes its size level conversions, a failure and the amounts to `results`.
__global__ void ComputeWithEverySharedParticlesFunction(
    const ParticleFields fields,
    ParticleFieldsToChange to_change,
    ParticlesFailure* failure,
    std::uint64_t* results,
    const MaterialArrays arrays,
    const grid::GridTables tables,
    const RemoveParticlesCall remove_call
) {
  std::size_t result_index = 0;
  const ParticleSizeLevel size_level = fields.size_level[0];
  results[result_index++] = arrays.id.committed[0] + arrays.id.for_try[0];
  results[result_index++] = static_cast<std::uint64_t>(ToSizeLevel(size_level));
  results[result_index++] = static_cast<std::uint64_t>(ToParticleSizeLevel(grid::SizeLevel{3}));
  results[result_index++] = static_cast<std::uint64_t>(ComputeSmallerSizeLevel(size_level));
  results[result_index++] = static_cast<std::uint64_t>(ComputeBiggerSizeLevel(size_level));
  results[result_index++] = fields.id[0] + (fields.flags[0] & kCarriesFittedChange) + kMaxIngredientCount;
  to_change.position.write[0] = to_change.position.read[0];
  to_change.velocity.for_next_step.write[0] = to_change.velocity.for_this_step.read[0];
  const ExtraFields extra_fields = {.has_plate_side = true};
  const CountRule count_rule = CountRule::kKeepsItsCount;
  failure->error = extra_fields.has_plate_side && count_rule == CountRule::kKeepsItsCount
      ? ParticlesError::kInternalFault
      : ParticlesError::kNone;
  failure->particle_id = fields.id[0];
  failure->magnitude = ParticleAmounts{.mass = fields.mass[0]}.mass;

  const OneParticle parent = {.mass = 8, .rest_volume = 2};
  const OneParticle children[2] = {
      ComputeSplitChild(parent, ComputeSplitOffset(1.0), 0),
      ComputeSplitChild(parent, ComputeSplitOffset(1.0), 7),
  };
  const MergedParticle merged = ComputeMergedParticle(children, 2, 0.5);
  const double current_volumes[2] = {1, 1};
  const double merged_fractions_in[2] = {1, 1};
  double merged_fraction = 0;
  ComputeMergedFractions(merged_fractions_in, current_volumes, 2, 1, &merged_fraction);
  const OneParticle refilled = ComputeRefillParticle({.cell_width = 1, .current_volume = 1, .density = 1}, 8, 3);
  results[result_index++] = ComputeGroupingKey(tables, fields.position[0], fields.flags[0]);
  results[result_index++] = static_cast<std::uint64_t>(merged.gap > kMergeGapFloor)
      + static_cast<std::uint64_t>(merged_fraction + refilled.mass);
  const RemovalSum removal_sum = ComputeRemovalThreadBlockSum(remove_call, 0);
  ApplyRemovalMarkAt(remove_call, 0);
  results[result_index++] = removal_sum.first_marked_position + ComputeRemovalThreadBlockCount(remove_call.index_count)
      + static_cast<std::uint64_t>(removal_sum.removed.mass);
}

TEST(ComputeWithEverySharedParticlesFunction, BuiltForTheGpu_HasAnAddress) {
  const auto function_address = &ComputeWithEverySharedParticlesFunction;
  EXPECT_NE(function_address, nullptr);
}

}  // namespace
}  // namespace fluidity::particles
