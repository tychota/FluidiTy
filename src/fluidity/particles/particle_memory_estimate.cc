#include "fluidity/particles/particle_memory_estimate.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string_view>
#include <utility>
#include <vector>

#include "fluidity/base/mat3.h"
#include "fluidity/base/memory_count.h"
#include "fluidity/base/ordered_sums.h"
#include "fluidity/base/stable_order.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/particles/adjust_particle_count_steps.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particles.h"
#include "fluidity/particles/particles_error.h"

namespace fluidity::particles {
namespace {

constexpr std::uint64_t kLargestCount = std::numeric_limits<std::uint64_t>::max();

std::uint64_t AddSaturating(std::uint64_t first, std::uint64_t second) {
  return first > kLargestCount - second ? kLargestCount : first + second;
}

std::uint64_t MultiplySaturating(std::uint64_t first, std::uint64_t second) {
  return second != 0 && first > kLargestCount / second ? kLargestCount : first * second;
}

// The entry name of an array, one spelling for each.
std::string_view FindOwnName(ParticlesArray array) {
  switch (array) {
    case ParticlesArray::kId:
      return "particles: id";
    case ParticlesArray::kPosition:
      return "particles: position";
    case ParticlesArray::kPositionWhenGrouped:
      return "particles: position when grouped";
    case ParticlesArray::kVelocityForNextStep:
      return "particles: velocity for next step";
    case ParticlesArray::kFittedVelocityChange:
      return "particles: fitted velocity change";
    case ParticlesArray::kMass:
      return "particles: mass";
    case ParticlesArray::kRestVolume:
      return "particles: rest volume";
    case ParticlesArray::kVolumeRatio:
      return "particles: volume ratio";
    case ParticlesArray::kFlags:
      return "particles: flags";
    case ParticlesArray::kSizeLevel:
      return "particles: size level";
    case ParticlesArray::kMergeWaitPasses:
      return "particles: merge wait passes";
    case ParticlesArray::kIngredientFractions:
      return "particles: ingredient fractions";
    case ParticlesArray::kSpringyDeformation:
      return "particles: springy deformation";
    case ParticlesArray::kPermanentVolumeChange:
      return "particles: permanent volume change";
    case ParticlesArray::kPlateSide:
      return "particles: plate side";
    case ParticlesArray::kGroupBegin:
      return "particles: group begin";
    case ParticlesArray::kCellBegin:
      return "particles: cell begin";
    case ParticlesArray::kVelocityForThisStep:
      return "particles: velocity for this step";
    case ParticlesArray::kRemovalMarks:
      return "particles: removal marks";
    case ParticlesArray::kWrittenMarks:
      return "particles: written marks";
    case ParticlesArray::kLoadedBlockOrigin:
      return "particles: loaded block origin";
    case ParticlesArray::kGroupingKeys:
      return "particles: grouping keys";
    case ParticlesArray::kFirstOrder:
      return "particles: first order";
    case ParticlesArray::kSecondOrder:
      return "particles: second order";
    case ParticlesArray::kRegroupWorkingArray:
      return "particles: regroup working array";
    case ParticlesArray::kCountRuleCounts:
    case ParticlesArray::kCountRuleCellCounts:
      // Two entries of one name, as the paper's table lists them: the counts of the particles, then of the cell places.
      return "particles: count rule counts";
    case ParticlesArray::kOrderBuffers:
      return "particles: order buffers";
    case ParticlesArray::kSumBuffers:
      return "particles: sum buffers";
    case ParticlesArray::kLowestFailingId:
      return "particles: lowest failing id";
    case ParticlesArray::kRunOnFailure:
      return "particles: GPU failure";
    case ParticlesArray::kCountRuleStatuses:
      return "particles: count rule statuses";
    case ParticlesArray::kCountRuleBlockItems:
      return "particles: count rule new particles of block";
    case ParticlesArray::kCountRuleEnergyChange:
      return "particles: count rule energy change of block";
    case ParticlesArray::kCountRuleEnergyLost:
      return "particles: count rule energy lost of block";
  }
  return "";
}

// The entry name of the waiting list's copy of an array. Empty for an array the waiting list does not hold.
std::string_view FindWaitingListName(ParticlesArray array) {
  switch (array) {
    case ParticlesArray::kId:
      return "particles: waiting list: id";
    case ParticlesArray::kPosition:
      return "particles: waiting list: position";
    case ParticlesArray::kVelocityForNextStep:
      return "particles: waiting list: velocity for next step";
    case ParticlesArray::kFittedVelocityChange:
      return "particles: waiting list: fitted velocity change";
    case ParticlesArray::kMass:
      return "particles: waiting list: mass";
    case ParticlesArray::kRestVolume:
      return "particles: waiting list: rest volume";
    case ParticlesArray::kVolumeRatio:
      return "particles: waiting list: volume ratio";
    case ParticlesArray::kFlags:
      return "particles: waiting list: flags";
    case ParticlesArray::kSizeLevel:
      return "particles: waiting list: size level";
    case ParticlesArray::kMergeWaitPasses:
      return "particles: waiting list: merge wait passes";
    case ParticlesArray::kIngredientFractions:
      return "particles: waiting list: ingredient fractions";
    case ParticlesArray::kSpringyDeformation:
      return "particles: waiting list: springy deformation";
    case ParticlesArray::kPermanentVolumeChange:
      return "particles: waiting list: permanent volume change";
    case ParticlesArray::kPlateSide:
      return "particles: waiting list: plate side";
    default:
      break;
  }
  return "";
}

std::string_view FindName(ParticlesArray array, bool is_waiting_list) {
  return is_waiting_list ? FindWaitingListName(array) : FindOwnName(array);
}

// Builds the plan of one material's arrays and the arrays that exist once.
class PlanBuilder {
 public:
  explicit PlanBuilder(const ParticlesSettings& settings) : settings_(settings) {
  }

  std::vector<ParticlesArrayPlan> Build() {
    std::uint64_t order_max_count = AddSaturating(MultiplySaturating(settings_.max_cell_blocks, 64), 1);
    std::uint64_t sum_max_count = settings_.max_cell_blocks;
    for (std::size_t index = 0; index < settings_.materials.size(); ++index) {
      const MaterialParticlesSettings& material = settings_.materials[index];
      AddMaterial(static_cast<std::uint32_t>(index), material);
      order_max_count =
          std::max(order_max_count, AddSaturating(material.max_particle_count, settings_.max_added_per_try));
      sum_max_count = std::max<std::uint64_t>(sum_max_count, material.max_particle_count);
    }
    AddCountRuleRecords();
    AddOrderAndSumBuffers(order_max_count, sum_max_count);
    return std::move(plan_);
  }

 private:
  // One array of `copies` buffers: given_count items of bytes_each bytes each; each buffer holds buffer_items values.
  void Add(
      ParticlesArray array,
      bool is_waiting_list,
      std::uint32_t material_index,
      std::uint64_t given_count,
      std::uint32_t bytes_each,
      std::uint32_t copies,
      KeptFor kept_for,
      std::uint64_t buffer_items
  ) {
    plan_.push_back({
        .array = array,
        .is_waiting_list = is_waiting_list,
        .material_index = material_index,
        .item_count = buffer_items,
        .entry = {
            .name = FindName(array, is_waiting_list),
            .counted_per = CountedPer::kGivenCount,
            .given_count = given_count,
            .bytes_each = bytes_each,
            .copies = copies,
            .kept_for = kept_for,
            .where = MemoryWhere::kRunOn,
        },
    });
  }

  void AddCommittedAndTry(
      ParticlesArray array,
      std::uint32_t material_index,
      std::uint64_t given_count,
      std::uint32_t bytes_each,
      std::uint64_t values_per_item = 1
  ) {
    Add(array,
        false,
        material_index,
        given_count,
        bytes_each,
        2,
        KeptFor::kWholeRun,
        MultiplySaturating(given_count, values_per_item));
  }

  void AddWorking(
      ParticlesArray array,
      std::uint32_t material_index,
      std::uint64_t given_count,
      std::uint32_t bytes_each,
      KeptFor kept_for = KeptFor::kWholeRun
  ) {
    Add(array, false, material_index, given_count, bytes_each, 1, kept_for, given_count);
  }

  void AddWaiting(
      ParticlesArray array,
      std::uint32_t material_index,
      std::uint32_t bytes_each,
      std::uint64_t values_per_item = 1
  ) {
    Add(array,
        true,
        material_index,
        settings_.max_added_per_try,
        bytes_each,
        1,
        KeptFor::kWholeRun,
        MultiplySaturating(settings_.max_added_per_try, values_per_item));
  }

  void AddMaterial(std::uint32_t index, const MaterialParticlesSettings& material) {
    const std::uint64_t count = material.max_particle_count;
    const std::uint64_t blocks = settings_.max_cell_blocks;
    const bool may_be_split_and_merged = material.count_rule == CountRule::kMayBeSplitAndMerged;
    // A value out of range is read as the most, so the bytes_each of 8 N cannot wrap around.
    const std::uint32_t ingredients = std::min(material.ingredient_count, kMaxIngredientCount);
    const bool has_fractions = ingredients > 1;
    const ExtraFields& extra = material.extra_fields;

    AddCommittedAndTry(ParticlesArray::kId, index, count, sizeof(std::uint64_t));
    AddCommittedAndTry(ParticlesArray::kPosition, index, count, sizeof(Vec3));
    AddCommittedAndTry(ParticlesArray::kPositionWhenGrouped, index, count, sizeof(Vec3));
    AddCommittedAndTry(ParticlesArray::kVelocityForNextStep, index, count, sizeof(Vec3));
    AddCommittedAndTry(ParticlesArray::kFittedVelocityChange, index, count, sizeof(Mat3));
    AddCommittedAndTry(ParticlesArray::kMass, index, count, sizeof(double));
    AddCommittedAndTry(ParticlesArray::kRestVolume, index, count, sizeof(double));
    AddCommittedAndTry(ParticlesArray::kVolumeRatio, index, count, sizeof(double));
    AddCommittedAndTry(ParticlesArray::kFlags, index, count, sizeof(std::uint8_t));
    AddCommittedAndTry(ParticlesArray::kSizeLevel, index, count, sizeof(ParticleSizeLevel));
    if (may_be_split_and_merged) {
      AddCommittedAndTry(ParticlesArray::kMergeWaitPasses, index, count, sizeof(std::uint8_t));
    }
    if (has_fractions) {
      AddCommittedAndTry(ParticlesArray::kIngredientFractions, index, count, sizeof(double) * ingredients, ingredients);
    }
    if (extra.has_springy_deformation) {
      AddCommittedAndTry(ParticlesArray::kSpringyDeformation, index, count, sizeof(Mat3));
    }
    if (extra.has_permanent_volume_change) {
      AddCommittedAndTry(ParticlesArray::kPermanentVolumeChange, index, count, sizeof(double));
    }
    if (extra.has_plate_side) {
      AddCommittedAndTry(ParticlesArray::kPlateSide, index, count, sizeof(contact::PlateSide));
    }
    AddCommittedAndTry(ParticlesArray::kGroupBegin, index, AddSaturating(blocks, 1), sizeof(std::uint64_t));
    AddCommittedAndTry(
        ParticlesArray::kCellBegin,
        index,
        MultiplySaturating(blocks, grid::kCellPlacesPerBlock),
        sizeof(std::uint32_t)
    );

    AddWorking(ParticlesArray::kVelocityForThisStep, index, count, sizeof(Vec3), KeptFor::kOneStepTry);
    AddWorking(ParticlesArray::kRemovalMarks, index, count, sizeof(std::uint8_t), KeptFor::kOneStepTry);
    AddWorking(ParticlesArray::kWrittenMarks, index, blocks, sizeof(FieldList), KeptFor::kOneStepTry);
    AddWorking(ParticlesArray::kLoadedBlockOrigin, index, blocks, sizeof(std::uint32_t), KeptFor::kOneStepTry);

    const std::uint64_t grouped_count = AddSaturating(count, settings_.max_added_per_try);
    AddWorking(ParticlesArray::kGroupingKeys, index, grouped_count, sizeof(std::uint64_t));
    AddWorking(ParticlesArray::kFirstOrder, index, grouped_count, sizeof(std::uint32_t));
    AddWorking(ParticlesArray::kSecondOrder, index, grouped_count, sizeof(std::uint32_t));
    AddWorking(ParticlesArray::kRegroupWorkingArray, index, count, sizeof(std::uint64_t));

    AddWaiting(ParticlesArray::kId, index, sizeof(std::uint64_t));
    AddWaiting(ParticlesArray::kPosition, index, sizeof(Vec3));
    AddWaiting(ParticlesArray::kVelocityForNextStep, index, sizeof(Vec3));
    AddWaiting(ParticlesArray::kFittedVelocityChange, index, sizeof(Mat3));
    AddWaiting(ParticlesArray::kMass, index, sizeof(double));
    AddWaiting(ParticlesArray::kRestVolume, index, sizeof(double));
    AddWaiting(ParticlesArray::kVolumeRatio, index, sizeof(double));
    AddWaiting(ParticlesArray::kFlags, index, sizeof(std::uint8_t));
    AddWaiting(ParticlesArray::kSizeLevel, index, sizeof(ParticleSizeLevel));
    if (may_be_split_and_merged) {
      AddWaiting(ParticlesArray::kMergeWaitPasses, index, sizeof(std::uint8_t));
    }
    if (has_fractions) {
      AddWaiting(ParticlesArray::kIngredientFractions, index, sizeof(double) * ingredients, ingredients);
    }
    if (extra.has_springy_deformation) {
      AddWaiting(ParticlesArray::kSpringyDeformation, index, sizeof(Mat3));
    }
    if (extra.has_permanent_volume_change) {
      AddWaiting(ParticlesArray::kPermanentVolumeChange, index, sizeof(double));
    }
    if (extra.has_plate_side) {
      AddWaiting(ParticlesArray::kPlateSide, index, sizeof(contact::PlateSide));
    }

    if (may_be_split_and_merged) {
      // The counts of the count rule's two prefix sums, which a sum writes over in place: one entry for the particles,
      // then one for the cell places. Two buffers, since a prefix sum starts at the first entry of its buffer.
      AddWorking(ParticlesArray::kCountRuleCounts, index, count, sizeof(std::uint32_t));
      AddWorking(
          ParticlesArray::kCountRuleCellCounts,
          index,
          MultiplySaturating(blocks, grid::kCellPlacesPerBlock),
          sizeof(std::uint32_t)
      );
    }
  }

  void AddOrderAndSumBuffers(std::uint64_t order_max_count, std::uint64_t sum_max_count) {
    const OrderBuffersSize order_size = ComputeOrderBuffersSize(settings_.run_on);
    const std::uint64_t order_bytes =
        AddSaturating(MultiplySaturating(order_size.bytes_per_item, order_max_count), order_size.fixed_bytes);
    Add(ParticlesArray::kOrderBuffers, false, 0, order_bytes, 1, 1, KeptFor::kWholeRun, order_max_count);
    const SumBuffersSize sum_size = ComputeSumBuffersSize(settings_.run_on);
    const std::uint64_t sum_bytes =
        AddSaturating(MultiplySaturating(sum_size.bytes_per_item, sum_max_count), sum_size.fixed_bytes);
    Add(ParticlesArray::kSumBuffers, false, 0, sum_bytes, 1, 1, KeptFor::kWholeRun, sum_max_count);
    Add(ParticlesArray::kLowestFailingId, false, 0, 1, sizeof(std::uint64_t), 1, KeptFor::kWholeRun, 1);
    Add(ParticlesArray::kRunOnFailure, false, 0, 1, sizeof(ParticlesFailure), 1, KeptFor::kWholeRun, 1);
  }

  // The count rule's working records, once per Particles, when some material may be split and merged: one status for
  // each such material, one number of new particles for each cell block and such material, and the two energy partials
  // of each cell block.
  void AddCountRuleRecords() {
    std::uint64_t material_count = 0;
    for (const MaterialParticlesSettings& material : settings_.materials) {
      material_count += material.count_rule == CountRule::kMayBeSplitAndMerged ? 1 : 0;
    }
    if (material_count == 0) {
      return;
    }
    const std::uint64_t blocks = settings_.max_cell_blocks;
    const std::uint64_t block_items = MultiplySaturating(blocks, material_count);
    Add(ParticlesArray::kCountRuleStatuses,
        false,
        0,
        material_count,
        sizeof(CountRuleStatus),
        1,
        KeptFor::kWholeRun,
        material_count);
    Add(ParticlesArray::kCountRuleBlockItems,
        false,
        0,
        block_items,
        sizeof(std::uint64_t),
        1,
        KeptFor::kWholeRun,
        block_items);
    Add(ParticlesArray::kCountRuleEnergyChange, false, 0, blocks, sizeof(double), 1, KeptFor::kWholeRun, blocks);
    Add(ParticlesArray::kCountRuleEnergyLost, false, 0, blocks, sizeof(double), 1, KeptFor::kWholeRun, blocks);
  }

  const ParticlesSettings& settings_;
  std::vector<ParticlesArrayPlan> plan_;
};

}  // namespace

std::vector<ParticlesArrayPlan> BuildParticlesArrayPlan(const ParticlesSettings& settings) {
  return PlanBuilder(settings).Build();
}

std::vector<MemoryEstimateEntry> BuildParticlesMemoryEstimate(const ParticlesSettings& settings) {
  const std::vector<ParticlesArrayPlan> plan = BuildParticlesArrayPlan(settings);
  std::vector<MemoryEstimateEntry> estimate;
  estimate.reserve(plan.size());
  for (const ParticlesArrayPlan& step : plan) {
    estimate.push_back(step.entry);
  }
  return estimate;
}

}  // namespace fluidity::particles
