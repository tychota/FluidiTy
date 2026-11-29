#include <cstddef>
#include <expected>
#include <span>
#include <vector>

#include "fluidity/base/check_can_run_on.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/tree_sum.h"
#include "fluidity/particles/particle_checks_steps.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particles.h"
#include "fluidity/particles/particles_error.h"

#if defined(FLUIDITY_HAS_GPU)
#include "fluidity/base/buffer.h"
#include "fluidity/base/run_on_call.h"
#include "fluidity/particles/compute_amounts_gpu.h"
#include "fluidity/particles/particles_error_message.h"
#endif

namespace fluidity::particles {
namespace {

std::unexpected<ParticlesFailure> ToRunOnCallFailed() {
  return std::unexpected(ParticlesFailure{.error = ParticlesError::kRunOnCallFailed});
}

// Writes the partial of each block of `fields` to per_block, which has one entry for each block. The processor is the
// one of the fields.
std::expected<void, ParticlesFailure>
WriteBlockPartials(const ParticleFields& fields, std::span<ParticleAmounts> per_block) {
  if (fields.run_on == RunOn::kGpu) {
    if (!CheckCanRunOn(RunOn::kGpu).has_value()) {
      return ToRunOnCallFailed();
    }
#if defined(FLUIDITY_HAS_GPU)
    const RunOnCallStatus status = ComputeAmountsPerBlockOnGpu(fields, per_block.data());
    if (status != RunOnCallStatus::kDone) {
      return std::unexpected(ToParticlesFailure(ToBufferError(status), per_block.size_bytes()));
    }
    return {};
#else
    // Without GPU code CheckCanRunOn never succeeds for the GPU, so no caller reaches this.
    return ToRunOnCallFailed();
#endif
  }
  for (std::size_t block = 0; block < per_block.size(); ++block) {
    per_block[block] = ComputeBlockAmountsAt(fields, block);
  }
  return {};
}

// The tree sum of one amount over the block partials: math::TreeSum in block order, the same on both processors.
template <typename AmountOf>
double SumOverBlocks(std::span<const ParticleAmounts> per_block, AmountOf amount_of) {
  return math::TreeSumOf(per_block.size(), [per_block, amount_of](std::size_t block) {
    return amount_of(per_block[block]);
  });
}

}  // namespace

std::expected<ParticleAmounts, ParticlesFailure> ComputeAmounts(const ParticleFields& fields) {
  std::vector<ParticleAmounts> per_block(fields.cell_blocks.block_count);
  if (const std::expected<void, ParticlesFailure> written = WriteBlockPartials(fields, per_block);
      !written.has_value()) {
    return std::unexpected(written.error());
  }
  const std::span<const ParticleAmounts> partials = per_block;
  return ParticleAmounts{
      .mass = SumOverBlocks(
          partials,
          [](const ParticleAmounts& amounts) {
            return amounts.mass;
          }
      ),
      .rest_volume = SumOverBlocks(
          partials,
          [](const ParticleAmounts& amounts) {
            return amounts.rest_volume;
          }
      ),
      .current_volume = SumOverBlocks(
          partials,
          [](const ParticleAmounts& amounts) {
            return amounts.current_volume;
          }
      ),
      .momentum = {
          .x = SumOverBlocks(
              partials,
              [](const ParticleAmounts& amounts) {
                return amounts.momentum.x;
              }
          ),
          .y = SumOverBlocks(
              partials,
              [](const ParticleAmounts& amounts) {
                return amounts.momentum.y;
              }
          ),
          .z = SumOverBlocks(partials, [](const ParticleAmounts& amounts) {
            return amounts.momentum.z;
          }),
      },
  };
}

std::expected<void, ParticlesFailure>
ComputeAmountsPerBlock(const ParticleFields& fields, std::span<ParticleAmounts> per_block) {
  if (per_block.size() != fields.cell_blocks.block_count) {
    return std::unexpected(
        ParticlesFailure{.error = ParticlesError::kBadInput, .magnitude = static_cast<double>(per_block.size())}
    );
  }
  return WriteBlockPartials(fields, per_block);
}

}  // namespace fluidity::particles
