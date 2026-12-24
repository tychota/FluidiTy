#include "fluidity/viscosity/viscosity_memory_estimate.h"

#include <cstdint>
#include <expected>
#include <limits>
#include <string_view>
#include <vector>

#include "fluidity/base/check_can_run_on.h"
#include "fluidity/base/memory_count.h"
#include "fluidity/base/ordered_sums.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/stable_order.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/touching_cells.h"
#include "fluidity/viscosity/deformation_rate.h"
#include "fluidity/viscosity/velocity_solve_device_steps.h"
#include "fluidity/viscosity/viscosity_buffers.h"
#include "fluidity/viscosity/viscosity_error.h"
#include "fluidity/viscosity/viscosity_status_record.h"

#if defined(FLUIDITY_HAS_GPU)
#include "fluidity/base/run_on_call.h"
#include "fluidity/viscosity/viscosity_stack_gpu.h"
#include "fluidity/viscosity/viscous_solid_types.h"
#endif

namespace fluidity::viscosity {
namespace {

constexpr std::int64_t kCellPlacesInBlock = grid::kCellPlacesPerBlock;
constexpr std::int64_t kFacePlacesInBlock = grid::kFacePlacesPerBlock;

// The largest rate point or coefficient count: the indexes into them are 32 bits wide (DeformationRatePoint).
constexpr std::int64_t kLargestIndexCount = std::numeric_limits<std::int32_t>::max();

// The largest solid or ingredient count: the build reads both counts as ints.
constexpr std::uint32_t kLargestIntCount = static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max());

template <typename Element>
constexpr std::uint32_t kElementBytes = static_cast<std::uint32_t>(sizeof(Element));

// One entry for `copies` arrays of `count` items of `bytes_each` bytes, in the memory `where` names.
MemoryEstimateEntry BuildEntry(
    std::string_view name,
    std::uint64_t count,
    std::uint32_t bytes_each,
    std::uint32_t copies = 1,
    MemoryWhere where = MemoryWhere::kRunOn
) {
  return {
      .name = name,
      .counted_per = CountedPer::kGivenCount,
      .given_count = count,
      .bytes_each = bytes_each,
      .copies = copies,
      .kept_for = KeptFor::kOneStepTry,
      .where = where,
  };
}

}  // namespace

std::expected<void, ViscosityFailure> CheckViscosityBufferCounts(const ViscosityBufferSettings& settings) {
  const std::unexpected<ViscosityFailure> bad_input(ViscosityFailure{.error = ViscosityError::kBadInput});
  const bool is_cell_count_whole_blocks =
      settings.max_cell_count > 0 && settings.max_cell_count % kCellPlacesInBlock == 0;
  if (!is_cell_count_whole_blocks) {
    return bad_input;
  }
  const std::int64_t block_count = settings.max_cell_count / kCellPlacesInBlock;
  const bool is_block_count_in_grid = block_count <= std::int64_t{grid::kMaxCellBlocksLimit};
  const bool is_face_count_of_blocks = settings.max_face_count == block_count * kFacePlacesInBlock;
  if (!is_block_count_in_grid || !is_face_count_of_blocks) {
    return bad_input;
  }
  const bool are_rate_points_few_enough = settings.max_rate_point_count >= 0
      && settings.max_rate_point_count <= settings.max_cell_count * kMaxRatePointsPerCell
      && settings.max_rate_point_count <= kLargestIndexCount;
  if (!are_rate_points_few_enough) {
    return bad_input;
  }
  const bool are_solids_and_ingredients_few_enough =
      settings.max_solids <= kLargestIntCount && settings.max_ingredients <= kLargestIntCount;
  if (!are_solids_and_ingredients_few_enough) {
    return bad_input;
  }
  const bool are_coefficients_few_enough = settings.max_coefficient_count >= 0
      && settings.max_coefficient_count <= settings.max_rate_point_count * kMaxFacesPerRatePoint
      && settings.max_coefficient_count <= kLargestIndexCount;
  if (!are_coefficients_few_enough) {
    return bad_input;
  }
  return {};
}

std::vector<MemoryEstimateEntry> BuildViscosityMemoryEstimate(const ViscosityBufferSettings& settings) {
  if (!CheckViscosityBufferCounts(settings).has_value()) {
    return {};
  }
  const auto cells = static_cast<std::uint64_t>(settings.max_cell_count);
  const auto faces = static_cast<std::uint64_t>(settings.max_face_count);
  const auto points = static_cast<std::uint64_t>(settings.max_rate_point_count);
  const auto coefficients = static_cast<std::uint64_t>(settings.max_coefficient_count);
  const std::uint64_t blocks = cells / kCellPlacesInBlock;
  constexpr std::uint32_t kDoubleBytes = kElementBytes<double>;

  std::vector<MemoryEstimateEntry> estimate = {
      // Step 1: the cell arrays.
      BuildEntry("viscosity: cell viscosity", cells, kDoubleBytes),
      BuildEntry("viscosity: cell vectors", cells, kDoubleBytes, 3),
      BuildEntry("viscosity: kept directions", cells, kDoubleBytes, kKeptDirectionCount),
      BuildEntry("viscosity: kept responses", cells, kDoubleBytes, kKeptDirectionCount),

      // Step 2: the rate points and the two lists of coefficients, by rate point and by face.
      BuildEntry("viscosity: rate points", points, kElementBytes<DeformationRatePoint>),
      BuildEntry("viscosity: coefficients", coefficients, kElementBytes<FaceCoefficient>),
      BuildEntry("viscosity: point uses", coefficients, kElementBytes<RatePointUse>),
      BuildEntry("viscosity: first use of face", faces + settings.max_material_faces + 1, kElementBytes<std::uint32_t>),
      BuildEntry("viscosity: grouping destination", coefficients, kElementBytes<std::uint32_t>),
      BuildEntry("viscosity: grouping item order", coefficients, kElementBytes<std::uint32_t>),
      BuildEntry("viscosity: rate point rates", points, kDoubleBytes),
      BuildEntry("viscosity: first point of block", blocks + 1, kElementBytes<std::uint32_t>),
      BuildEntry("viscosity: power lost partials", blocks, kDoubleBytes),

      // Step 3: the face arrays. Face inertia is the output of pressure's ComputeFaceInertia; the other eight are the
      // vectors of the velocity solve.
      BuildEntry("viscosity: face inertia", faces, kDoubleBytes),
      BuildEntry("viscosity: face vectors", faces, kDoubleBytes, 8),

      // Step 4: the arrays of sealed gas blobs, material faces and free solids.
      BuildEntry(
          "viscosity: sealed gas blob vectors",
          settings.max_sealed_gas_blobs,
          kDoubleBytes,
          kSealedGasBlobVectors
      ),
      BuildEntry(
          "viscosity: material face vectors",
          std::uint64_t{settings.max_material_faces} * kMaterialFaceVectors,
          kDoubleBytes
      ),
      BuildEntry("viscosity: material face words", settings.max_material_faces, kElementBytes<MaterialFaceWords>),
      BuildEntry("viscosity: material face velocities before pressure", settings.max_material_faces, kDoubleBytes),
      BuildEntry(
          "viscosity: material face blocking indices",
          settings.max_material_faces,
          kElementBytes<std::uint32_t>
      ),
      BuildEntry(
          "viscosity: free solid vectors",
          std::uint64_t{settings.max_free_solids} * kFreeSolidVectors,
          kDoubleBytes
      ),
      BuildEntry(
          "viscosity: free solid blocks and factors",
          std::uint64_t{settings.max_free_solids} * kFreeSolidBlockLength,
          kDoubleBytes,
          2
      ),
      BuildEntry(
          "viscosity: free solid motions before pressure",
          std::uint64_t{settings.max_free_solids} * kFreeSolidMotionValues,
          kDoubleBytes
      ),
      BuildEntry("viscosity: free solid entries", settings.max_free_solids, kElementBytes<std::int32_t>),
      BuildEntry("viscosity: material face joint vectors", settings.max_material_faces, kDoubleBytes, 4),
      BuildEntry(
          "viscosity: free solid joint vectors",
          std::uint64_t{settings.max_free_solids} * kFreeSolidMotionValues,
          kDoubleBytes,
          3
      ),

      // Step 5: the solid at each rate point and the push on the solids.
      BuildEntry("viscosity: solid index of rate points", points, kElementBytes<std::int32_t>),
      BuildEntry("viscosity: solid point coefficients", points * kSolidPointValues, kDoubleBytes),
      BuildEntry("viscosity: solid viscous push partials", blocks * settings.max_solids * kPushValues, kDoubleBytes),
      BuildEntry("viscosity: viscous push on solids", std::uint64_t{settings.max_solids} * kPushValues, kDoubleBytes),
      BuildEntry(
          "viscosity: viscous push on solids, CPU copy",
          std::uint64_t{settings.max_solids} * kPushValues,
          kDoubleBytes,
          1,
          MemoryWhere::kCpu
      ),
      BuildEntry(
          "viscosity: viscous push numbers, CPU read",
          std::uint64_t{settings.max_solids} * kPushValues,
          kDoubleBytes,
          1,
          MemoryWhere::kCpu
      ),
      BuildEntry(
          "viscosity: blocking face marks, CPU copy",
          settings.max_material_faces,
          kElementBytes<std::uint8_t>,
          1,
          MemoryWhere::kCpu
      ),
  };

  // Step 6: the work arrays of the GPU build, the copies of the caller's spans and the status record, on the GPU only.
  if (settings.run_on == RunOn::kGpu) {
    const std::vector<MemoryEstimateEntry> gpu_entries = {
        BuildEntry("viscosity: first point of cell", cells + 1, kElementBytes<std::uint32_t>),
        BuildEntry("viscosity: first coefficient of cell", cells + 1, kElementBytes<std::uint32_t>),
        BuildEntry("viscosity: input solids", settings.max_solids, kElementBytes<contact::Solid>),
        BuildEntry("viscosity: input solid slip lengths", settings.max_solids, kDoubleBytes),
        BuildEntry("viscosity: input ingredient viscosities", settings.max_ingredients, kDoubleBytes),
        BuildEntry("viscosity: input material faces", settings.max_material_faces, kElementBytes<ViscousMaterialFace>),
        BuildEntry("viscosity: input free solids", settings.max_free_solids, kElementBytes<FreeSolidForViscousSolve>),
        BuildEntry(
            "viscosity: failure scratch coefficients",
            std::uint64_t{grid::kMaxCellFacePieces} + settings.max_material_faces,
            kElementBytes<FaceCoefficient>
        ),
        BuildEntry("viscosity: status record", 1, kElementBytes<ViscosityStatusRecord>),
        BuildEntry("viscosity: solve control record", 1, kElementBytes<InnerSolveControl>),
    };
    for (const MemoryEstimateEntry& entry : gpu_entries) {
      estimate.push_back(entry);
    }
  }

  // Step 7: the sum buffers and the order buffers, each one piece of the bytes the base module states. The sums run
  // over cell blocks (one partial for each); the order covers the point uses by face and the faces.
  const SumBuffersSize sum_size = ComputeSumBuffersSize(settings.run_on);
  const OrderBuffersSize order_size = ComputeOrderBuffersSize(settings.run_on);
  const std::uint64_t order_item_count = coefficients > faces ? coefficients : faces;
  const std::vector<MemoryEstimateEntry> buffer_entries = {
      BuildEntry("viscosity: sum buffers", (std::uint64_t{sum_size.bytes_per_item} * blocks) + sum_size.fixed_bytes, 1),
      BuildEntry(
          "viscosity: order buffers",
          (std::uint64_t{order_size.bytes_per_item} * order_item_count) + order_size.fixed_bytes,
          1
      ),
  };
  for (const MemoryEstimateEntry& entry : buffer_entries) {
    estimate.push_back(entry);
  }
  return estimate;
}

std::expected<MemoryEstimateEntry, ViscosityFailure> BuildViscosityStackEstimate(RunOn run_on) {
  MemoryEstimateEntry entry = {
      .name = "viscosity: GPU stack of the viscosity functions",
      .counted_per = CountedPer::kGivenCount,
      .given_count = 0,
      .bytes_each = 0,
      .copies = 1,
      .kept_for = KeptFor::kWholeRun,
      .where = MemoryWhere::kDriverStack,
  };
  if (run_on == RunOn::kCpu) {
    return entry;
  }
  if (!CheckCanRunOn(run_on).has_value()) {
    return std::unexpected(ViscosityFailure{.error = ViscosityError::kRunOnCallFailed});
  }
#if defined(FLUIDITY_HAS_GPU)
  std::uint64_t resident_threads = 0;
  if (ComputeViscosityResidentThreadsOnGpu(&resident_threads) != RunOnCallStatus::kDone) {
    return std::unexpected(ViscosityFailure{.error = ViscosityError::kRunOnCallFailed});
  }
  entry.given_count = resident_threads;
  entry.bytes_each = static_cast<std::uint32_t>(kViscosityStackBytes);
  return entry;
#else
  // Without GPU code CheckCanRunOn never accepts the GPU, so no caller reaches this.
  return std::unexpected(ViscosityFailure{.error = ViscosityError::kRunOnCallFailed});
#endif
}

}  // namespace fluidity::viscosity
