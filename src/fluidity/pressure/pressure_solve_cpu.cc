#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <span>

#include "fluidity/base/buffer.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/scalar_math.h"
#include "fluidity/base/tree_sum.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/pressure/block_sums.h"
#include "fluidity/pressure/coupled_solve_pieces.h"
#include "fluidity/pressure/flow_imbalance.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_equations_steps.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_ladder.h"
#include "fluidity/pressure/pressure_solve.h"
#include "fluidity/pressure/pressure_solve_internal.h"
#include "fluidity/pressure/pressure_solve_steps.h"
#include "fluidity/pressure/solve_pieces_steps.h"

#if defined(FLUIDITY_HAS_GPU)
#include <algorithm>
#include <initializer_list>
#include <utility>
#include <vector>

#include "fluidity/base/run_on_call.h"
#include "fluidity/pressure/failure_mapping.h"
#include "fluidity/pressure/pressure_solve_gpu.h"
#include "fluidity/pressure/pressure_status_record.h"
#endif

namespace fluidity::pressure {
namespace {

// The solve vectors, by the names of the design: p, the error, z, the direction d, the product q, the element products
// and a scratch that the check and the blob offsets use.
constexpr std::size_t kPressureVector = 0;
constexpr std::size_t kErrorVector = 1;
constexpr std::size_t kCorrectionVector = 2;
constexpr std::size_t kDirectionVector = 3;
constexpr std::size_t kProductVector = 4;
constexpr std::size_t kElementProductVector = 5;
constexpr std::size_t kRightSideVector = 6;  // The scratch of the GPU half's right side.
static_assert(kRightSideVector < kSolveVectorCount);

// For this file only: a failure of a kind without a place, with the number that caused it as magnitude.
std::unexpected<PressureFailure> BuildFailure(PressureError error, double magnitude = 0) {
  return std::unexpected(PressureFailure{.error = error, .magnitude = magnitude});
}

// For this file only: the failure of the cell at `cell_place` whose step stopped with `error` and `magnitude`.
std::unexpected<PressureFailure> BuildCellFailure(PressureError error, double magnitude, std::uint32_t cell_place) {
  return std::unexpected(ToEquationItemFailure(error, magnitude, cell_place));
}

// For this file only: whether `equations` is the build its buffers hold now: a build number that is not 0 and that the
// buffers' record still shows.
bool ComputeAreEquationsCurrent(const PressureEquations& equations) {
  const EquationArrays* record = equations.arrays;
  return record != nullptr && record->build_number_in_buffers != nullptr && equations.build_number != 0
      && *record->build_number_in_buffers == equations.build_number;
}

// For this file only: whether the processor is the CPU. ApplyOperatorToDirection, the seam of the tests, runs on it
// only.
bool ComputeIsOnCpu(RunOn run_on) {
  return run_on == RunOn::kCpu;
}

// For this file only: whether the processor can run in this build: the CPU always, the GPU only when GPU code is
// compiled in. Equations on the GPU exist only where the GPU could build them, so this is a guard, not a probe.
constexpr bool kIsGpuCodeCompiled =
#if defined(FLUIDITY_HAS_GPU)
    true;
#else
    false;
#endif

constexpr bool ComputeCanRunOn(RunOn run_on) {
  return run_on == RunOn::kCpu || (run_on == RunOn::kGpu && kIsGpuCodeCompiled);
}

// For this file only: the scratch arrays and the vectors of the buffers that the solve and the product read are there
// and long enough for the grid's cell places. kBadInput otherwise.
std::expected<void, PressureFailure>
CheckBuffersOfSolve(const PressureEquations& equations, const PressureBuffers& buffers) {
  const PressureArrays& arrays = ToPressureArrays(buffers);
  if (&arrays.equation_arrays != equations.arrays || arrays.solve_vectors.size() < kSolveVectorCount) {
    return BuildFailure(PressureError::kBadInput);
  }
  const std::size_t cell_place_count =
      std::size_t{equations.arrays->cell_block_count} * static_cast<std::size_t>(grid::kCellPlacesPerBlock);
  bool is_every_vector_long_enough = true;
  for (std::size_t vector = 0; vector < kSolveVectorCount; ++vector) {
    is_every_vector_long_enough =
        is_every_vector_long_enough && arrays.solve_vectors[vector].size() >= cell_place_count;
  }
  const bool is_scratch_enough = arrays.block_partials.size() >= cell_place_count
      && arrays.group_totals.size() >= cell_place_count && arrays.blobs.size() >= cell_place_count
      && arrays.sum_buffers.has_value() && arrays.sum_buffers->max_count() >= equations.arrays->cell_block_count;
  if (!is_every_vector_long_enough || !is_scratch_enough) {
    return BuildFailure(PressureError::kBadInput);
  }
  return {};
}

// For this file only: whether `values` is one of the solve vectors of `arrays`.
bool ComputeIsSolveVector(const PressureArrays& arrays, const double* values) {
  for (std::size_t vector = 0; vector < kSolveVectorCount; ++vector) {
    if (arrays.solve_vectors[vector].data() == values) {
      return true;
    }
  }
  return false;
}

// For this file only: what the steps below read, gathered once: the equations, their record and the arrays of the
// buffers.
struct SolveCall {
  const PressureEquations* equations = nullptr;
  const EquationArrays* record = nullptr;
  PressureArrays* arrays = nullptr;
  std::size_t cell_place_count = 0;
  std::uint32_t block_count = 0;
};

SolveCall BuildSolveCall(const PressureEquations& equations, PressureBuffers& buffers) {
  PressureArrays& arrays = ToPressureArrays(buffers);
  return {
      .equations = &equations,
      .record = equations.arrays,
      .arrays = &arrays,
      .cell_place_count =
          std::size_t{equations.arrays->cell_block_count} * static_cast<std::size_t>(grid::kCellPlacesPerBlock),
      .block_count = equations.arrays->cell_block_count,
  };
}

// For this file only: writes `fill` to every cell place of `values`.
void ApplyFillOfCells(const SolveCall& call, double* values, double fill) {
  for (std::size_t place = 0; place < call.cell_place_count; ++place) {
    values[place] = fill;
  }
}

// For this file only: the total of the cell place values in solve vector `vector`, one partial for each cell block in
// ascending place, then math::TreeSum over the partials in block order (design step 20).
std::expected<double, PressureFailure> ComputeTotalOfVector(const SolveCall& call, std::size_t vector) {
  PressureArrays& arrays = *call.arrays;
  const std::expected<void, PressureFailure> partials = ComputeBlockPartials(
      arrays.solve_vectors[vector],
      static_cast<std::uint32_t>(grid::kCellPlacesPerBlock),
      call.block_count,
      arrays.block_partials
  );
  if (!partials.has_value()) {
    return std::unexpected(partials.error());
  }
  if (!arrays.sum_buffers.has_value()) {
    return BuildFailure(PressureError::kBadInput);
  }
  return ComputeTotalOfBlocks(arrays.block_partials, call.block_count, *arrays.sum_buffers);
}

// For this file only: the dot product of two cell arrays over the equation cells (the unit of the product of their
// values): the products in solve vector 5, then the total of that vector. The two arrays are not vector 5.
std::expected<double, PressureFailure>
ComputeDotOfCells(const SolveCall& call, const double* left, const double* right) {
  double* products = call.arrays->solve_vectors[kElementProductVector].data();
  ApplyFillOfCells(call, products, 0.0);
  for (std::uint32_t equation_index = 0; equation_index < call.record->equation_count; ++equation_index) {
    const std::uint32_t cell_place = call.record->cell_equations[equation_index].cell_index.value;
    products[cell_place] = left[cell_place] * right[cell_place];
  }
  return ComputeTotalOfVector(call, kElementProductVector);
}

// For this file only: the push sums of every free solid for the direction `direction` (Pa, by cell place), in
// record.free_solid_push_sums (design step 20): per solid and per cell block, the push entries of the block in
// ascending push order; then math::TreeSum over the solid's partials in ascending block. The partials of the six
// entries sit in block_partials, entry after entry.
std::expected<void, PressureFailure> ApplyFreeSolidPushSums(const SolveCall& call, const double* direction) {
  const EquationArrays& record = *call.record;
  const std::span<const FreeSolidPush> pushes = call.equations->free_solid_pushes;
  double* partials = call.arrays->block_partials.data();
  constexpr auto kCellsPerBlock = static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
  std::size_t first_push = 0;
  for (std::uint32_t solid = 0; solid < record.free_solid_count; ++solid) {
    // Step 1: the pushes of this solid are [first_push, end_push).
    std::size_t end_push = first_push;
    while (end_push < pushes.size() && pushes[end_push].solid_index == solid) {
      ++end_push;
    }
    // Step 2: the number of cell blocks the pushes touch, then the partial of each block for each entry.
    std::uint32_t touched_block_count = 0;
    std::uint32_t last_block = grid::kNoIndex;
    for (std::size_t push = first_push; push < end_push; ++push) {
      const std::uint32_t block = record.cell_equations[pushes[push].equation_index].cell_index.value / kCellsPerBlock;
      if (block != last_block) {
        ++touched_block_count;
        last_block = block;
      }
    }
    if (std::size_t{6} * touched_block_count > call.arrays->block_partials.size()) {
      return BuildFailure(PressureError::kInternalFault, static_cast<double>(solid));
    }
    for (std::uint32_t partial_entry = 0; partial_entry < 6U * touched_block_count; ++partial_entry) {
      partials[partial_entry] = 0.0;
    }
    std::uint32_t touched_block = 0;
    last_block = grid::kNoIndex;
    for (std::size_t push = first_push; push < end_push; ++push) {
      const std::uint32_t cell_place = record.cell_equations[pushes[push].equation_index].cell_index.value;
      const std::uint32_t block = cell_place / kCellsPerBlock;
      if (last_block != grid::kNoIndex && block != last_block) {
        ++touched_block;
      }
      last_block = block;
      const double pressure = direction[cell_place];
      for (int entry = 0; entry < 6; ++entry) {
        const double entry_per_pressure =
            ReadSixEntry(pushes[push].force_per_pressure, pushes[push].torque_per_pressure, entry);
        const std::size_t partial_index = (static_cast<std::size_t>(entry) * touched_block_count) + touched_block;
        partials[partial_index] = partials[partial_index] + (entry_per_pressure * pressure);
      }
    }
    // Step 3: the tree over each entry's partials.
    std::array<double, 6> totals{};
    for (std::size_t entry = 0; entry < 6; ++entry) {
      totals[entry] = math::TreeSum(partials + (entry * touched_block_count), touched_block_count);
    }
    record.free_solid_push_sums[solid] = {
        .force = {.x = totals[0], .y = totals[1], .z = totals[2]},
        .torque = {.x = totals[3], .y = totals[4], .z = totals[5]},
    };
    first_push = end_push;
  }
  return {};
}

// For this file only: adds to `target` (by cell place) the response of every push of the free solids to the push sums
// in record.free_solid_push_sums, in the order of the sorted pushes: push . (dt G P) at the push's cell. A cell with
// no push keeps its value.
std::expected<void, PressureFailure> ApplyFreeSolidResponses(const SolveCall& call, double* target) {
  const EquationArrays& record = *call.record;
  const std::span<const FreeSolidPush> pushes = call.equations->free_solid_pushes;
  std::uint32_t solid_of_change = grid::kNoIndex;
  FreeSolidPushSum velocity_change{};
  for (const FreeSolidPush& push : pushes) {
    if (push.solid_index != solid_of_change) {
      velocity_change = ComputeSolidVelocityChange(
          record.guided_inverse_masses[push.solid_index],
          record.free_solid_push_sums[push.solid_index],
          call.equations->step_duration
      );
      solid_of_change = push.solid_index;
    }
    const std::uint32_t cell_place = record.cell_equations[push.equation_index].cell_index.value;
    target[cell_place] = target[cell_place] + ComputeResponseOfPush(push, velocity_change);
    if (!math::IsFinite(target[cell_place])) {
      return BuildCellFailure(PressureError::kNotFinite, target[cell_place], cell_place);
    }
  }
  return {};
}

// For this file only: the checks of the free solid pushes the equations view, which the solve reads: every solid index
// is below the solid count, every equation index below the equation count, and the pushes are sorted by solid, then
// equation. kBadInput otherwise (magnitude the index of the push).
std::expected<void, PressureFailure> CheckFreeSolidPushes(const PressureEquations& equations) {
  const EquationArrays& record = *equations.arrays;
  const std::span<const FreeSolidPush> pushes = equations.free_solid_pushes;
  for (std::size_t push = 0; push < pushes.size(); ++push) {
    const bool is_in_range =
        pushes[push].solid_index < record.free_solid_count && pushes[push].equation_index < record.equation_count;
    const bool is_sorted = push == 0 || pushes[push - 1].solid_index < pushes[push].solid_index
        || (pushes[push - 1].solid_index == pushes[push].solid_index
            && pushes[push - 1].equation_index <= pushes[push].equation_index);
    if (!is_in_range || !is_sorted) {
      return BuildFailure(PressureError::kBadInput, static_cast<double>(push));
    }
  }
  return {};
}

// For this file only: the sum over the free solids, in ascending solid, of the push sums dotted with the velocity
// change (Pa m3/s), the part of d . A d that the solids bring.
double ComputeDotOfSolids(const SolveCall& call) {
  return ComputeDotOfFreeSolids(*call.record, call.equations->step_duration);
}

// For this file only: q = A d into `product` and the number d . q, once the arguments are checked.
std::expected<double, PressureFailure> ApplyOperator(const SolveCall& call, const double* direction, double* product) {
  const EquationArrays& record = *call.record;
  // Steps: 1 the push sums of the direction  2 q_local of every cell, gathered over the cell  3 d . q_local  4 the
  //   response of every push added to its cell  5 d . q.
  if (const std::expected<void, PressureFailure> sums = ApplyFreeSolidPushSums(call, direction); !sums.has_value()) {
    return std::unexpected(sums.error());
  }
  ApplyFillOfCells(call, product, 0.0);
  for (std::uint32_t equation_index = 0; equation_index < record.equation_count; ++equation_index) {
    const CellEquation& equation = record.cell_equations[equation_index];
    const double own_direction = direction[equation.cell_index.value];
    if (!math::IsFinite(own_direction)) {
      return BuildCellFailure(PressureError::kBadInput, own_direction, equation.cell_index.value);
    }
    const EquationValue local = ComputeLocalProductOfEquation(record, direction, equation_index);
    if (local.error != PressureError::kNone) {
      return BuildCellFailure(local.error, local.magnitude, equation.cell_index.value);
    }
    product[equation.cell_index.value] = local.value;
  }
  const std::expected<double, PressureFailure> local_dot = ComputeDotOfCells(call, direction, product);
  if (!local_dot.has_value()) {
    return std::unexpected(local_dot.error());
  }
  if (const std::expected<void, PressureFailure> responses = ApplyFreeSolidResponses(call, product);
      !responses.has_value()) {
    return std::unexpected(responses.error());
  }
  const double dot = *local_dot + ComputeDotOfSolids(call);
  if (!math::IsFinite(dot)) {
    return BuildFailure(PressureError::kNotFinite, dot);
  }
  return dot;
}

// For this file only: the arguments of ApplyOperatorToDirection are not scratch of the buffers and not one array.
std::expected<void, PressureFailure>
CheckArraysOfOperator(const PressureArrays& arrays, const double* direction, const double* product) {
  const bool is_scratch = direction == arrays.block_partials.data() || product == arrays.block_partials.data()
      || direction == arrays.solve_vectors[kElementProductVector].data()
      || product == arrays.solve_vectors[kElementProductVector].data();
  if (direction == nullptr || product == nullptr || direction == product || is_scratch) {
    return BuildFailure(PressureError::kBadInput);
  }
  return {};
}

}  // namespace

std::expected<double, PressureFailure> ApplyOperatorToDirection(
    const PressureEquations& equations,
    const double* direction,
    double* product,
    PressureBuffers& buffers
) {
  if (!ComputeAreEquationsCurrent(equations)) {
    return BuildFailure(PressureError::kWrongStageOrder, static_cast<double>(equations.build_number));
  }
  if (!ComputeIsOnCpu(buffers.run_on()) || !ComputeIsOnCpu(equations.arrays->run_on)) {
    return BuildFailure(PressureError::kRunOnCallFailed);
  }
  if (const std::expected<void, PressureFailure> held = CheckBuffersOfSolve(equations, buffers); !held.has_value()) {
    return std::unexpected(held.error());
  }
  if (const std::expected<void, PressureFailure> arrays_checked =
          CheckArraysOfOperator(ToPressureArrays(buffers), direction, product);
      !arrays_checked.has_value()) {
    return std::unexpected(arrays_checked.error());
  }
  if (equations.blocking_material_face_count > 0 || equations.sealed_gas_blob_count > 0) {
    return BuildFailure(PressureError::kBadInput);
  }
  if (const std::expected<void, PressureFailure> pushes_checked = CheckFreeSolidPushes(equations);
      !pushes_checked.has_value()) {
    return std::unexpected(pushes_checked.error());
  }
  return ApplyOperator(BuildSolveCall(equations, buffers), direction, product);
}

#if defined(FLUIDITY_HAS_GPU)
namespace {

// ---- The GPU half: the launches of pressure/pressure_solve_gpu.h in the order of the CPU half ----

// For this file only: the failure of a GPU call that did not end as kDone. A launch asks for no memory.
PressureFailure ToGpuFailure(RunOnCallStatus status) {
  return ToPressureFailure(ToBufferError(status), 0);
}

// For this file only: the result of a launch as the result of a stage.
std::expected<void, PressureFailure> CheckLaunch(RunOnCallStatus status) {
  if (status != RunOnCallStatus::kDone) {
    return std::unexpected(ToGpuFailure(status));
  }
  return {};
}

// For this file only: the result of a buffer call (a read, a write or an allocation) of `bytes` as the result of a
// stage.
std::expected<void, PressureFailure>
CheckBufferCall(const std::expected<void, BufferError>& called, std::uint64_t bytes) {
  if (!called.has_value()) {
    return std::unexpected(ToPressureFailure(called.error(), bytes));
  }
  return {};
}

// For this file only: a GPU buffer of at least one entry that holds `values` (an empty list leaves one entry of zeros).
template <typename Value>
std::expected<Buffer<Value>, PressureFailure> BuildGpuValues(const std::vector<Value>& values) {
  const std::size_t count = std::max<std::size_t>(values.size(), 1);
  std::expected<Buffer<Value>, BufferError> built = BuildBuffer<Value>(RunOn::kGpu, count);
  if (!built.has_value()) {
    return std::unexpected(ToPressureFailure(built.error(), count * sizeof(Value)));
  }
  if (!values.empty()) {
    const std::expected<void, BufferError> written =
        WriteBuffer<Value>(std::span<const Value>(values.data(), values.size()), *built);
    if (const std::expected<void, PressureFailure> checked = CheckBufferCall(written, values.size() * sizeof(Value));
        !checked.has_value()) {
      return std::unexpected(checked.error());
    }
  }
  return std::move(*built);
}

// For this file only: the equations of the buffers copied to the CPU, in equation order, for the structures that group
// the pushes and for the checks that read a value of each equation cell.
std::expected<std::vector<CellEquation>, PressureFailure>
ReadEquationsOfCalls(const PressureEquations& equations, const PressureArrays& arrays) {
  std::vector<CellEquation> host_equations(equations.equation_count);
  if (equations.equation_count == 0) {
    return host_equations;
  }
  const std::expected<void, BufferError> read =
      ReadBuffer<CellEquation>(arrays.cell_equations, 0, std::span<CellEquation>(host_equations));
  if (const std::expected<void, PressureFailure> checked =
          CheckBufferCall(read, host_equations.size() * sizeof(CellEquation));
      !checked.has_value()) {
    return std::unexpected(checked.error());
  }
  return host_equations;
}

// For this file only: the GPU buffers of the free solids of one call, and the pointers the launches read.
struct FreeSolidBuffers {
  Buffer<FreeSolidPush> pushes;
  Buffer<std::uint32_t> push_starts;
  Buffer<std::uint32_t> push_order;
  Buffer<std::uint32_t> group_first_push;
  Buffer<std::uint32_t> solid_first_group;
  Buffer<double> group_partials;
  Buffer<FreeSolidPushSum> velocity_changes;
  FreeSolidArrays arrays;
};

// For this file only: copies the pushes of the equations (CPU memory, sorted by solid, then equation) to the GPU and
// builds what the launches gather with, once for a call: for each equation the indexes of its pushes in ascending push
// index; the groups of the push sums (the run of one solid's pushes in one cell block, as the CPU's partials split
// them) and each solid's groups. Allocates on the GPU, once for the call. Without a free solid nothing is built.
std::expected<FreeSolidBuffers, PressureFailure>
BuildFreeSolidBuffers(const PressureEquations& equations, const std::vector<CellEquation>& host_equations) {
  FreeSolidBuffers built;
  const std::uint32_t solid_count = equations.arrays->free_solid_count;
  if (solid_count == 0) {
    return built;
  }
  const std::span<const FreeSolidPush> pushes = equations.free_solid_pushes;
  const std::size_t equation_count = host_equations.size();
  std::vector<std::uint32_t> push_starts(equation_count + 1, 0);
  for (const FreeSolidPush& push : pushes) {
    ++push_starts[std::size_t{push.equation_index} + 1];
  }
  for (std::size_t equation = 0; equation < equation_count; ++equation) {
    push_starts[equation + 1] += push_starts[equation];
  }
  std::vector<std::uint32_t> cursors(equation_count, 0);
  for (std::size_t equation = 0; equation < equation_count; ++equation) {
    cursors[equation] = push_starts[equation];
  }
  std::vector<std::uint32_t> push_order(pushes.size(), 0);
  for (std::uint32_t push_index = 0; push_index < pushes.size(); ++push_index) {
    push_order[cursors[pushes[push_index].equation_index]++] = push_index;
  }
  std::vector<std::uint32_t> group_first_push;
  std::vector<std::uint32_t> solid_first_group(std::size_t{solid_count} + 1, 0);
  std::uint32_t next_push = 0;
  for (std::uint32_t solid = 0; solid < solid_count; ++solid) {
    solid_first_group[solid] = static_cast<std::uint32_t>(group_first_push.size());
    std::uint32_t last_block = grid::kNoIndex;
    while (next_push < pushes.size() && pushes[next_push].solid_index == solid) {
      const std::uint32_t block = host_equations[pushes[next_push].equation_index].cell_index.value
          / static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
      if (block != last_block) {
        group_first_push.push_back(next_push);
        last_block = block;
      }
      ++next_push;
    }
  }
  const auto group_count = static_cast<std::uint32_t>(group_first_push.size());
  solid_first_group[solid_count] = group_count;
  group_first_push.push_back(static_cast<std::uint32_t>(pushes.size()));
  std::vector<FreeSolidPush> push_values(pushes.size());
  for (std::size_t push_index = 0; push_index < pushes.size(); ++push_index) {
    push_values[push_index] = pushes[push_index];
  }
  std::expected<Buffer<FreeSolidPush>, PressureFailure> pushes_on_gpu = BuildGpuValues(push_values);
  if (!pushes_on_gpu.has_value()) {
    return std::unexpected(pushes_on_gpu.error());
  }
  std::expected<Buffer<std::uint32_t>, PressureFailure> starts_on_gpu = BuildGpuValues(push_starts);
  if (!starts_on_gpu.has_value()) {
    return std::unexpected(starts_on_gpu.error());
  }
  std::expected<Buffer<std::uint32_t>, PressureFailure> order_on_gpu = BuildGpuValues(push_order);
  if (!order_on_gpu.has_value()) {
    return std::unexpected(order_on_gpu.error());
  }
  std::expected<Buffer<std::uint32_t>, PressureFailure> groups_on_gpu = BuildGpuValues(group_first_push);
  if (!groups_on_gpu.has_value()) {
    return std::unexpected(groups_on_gpu.error());
  }
  std::expected<Buffer<std::uint32_t>, PressureFailure> solids_on_gpu = BuildGpuValues(solid_first_group);
  if (!solids_on_gpu.has_value()) {
    return std::unexpected(solids_on_gpu.error());
  }
  std::expected<Buffer<double>, PressureFailure> partials_on_gpu =
      BuildGpuValues(std::vector<double>(std::size_t{6} * group_count, 0.0));
  if (!partials_on_gpu.has_value()) {
    return std::unexpected(partials_on_gpu.error());
  }
  std::expected<Buffer<FreeSolidPushSum>, PressureFailure> changes_on_gpu =
      BuildGpuValues(std::vector<FreeSolidPushSum>(solid_count));
  if (!changes_on_gpu.has_value()) {
    return std::unexpected(changes_on_gpu.error());
  }
  built.pushes = std::move(*pushes_on_gpu);
  built.push_starts = std::move(*starts_on_gpu);
  built.push_order = std::move(*order_on_gpu);
  built.group_first_push = std::move(*groups_on_gpu);
  built.solid_first_group = std::move(*solids_on_gpu);
  built.group_partials = std::move(*partials_on_gpu);
  built.velocity_changes = std::move(*changes_on_gpu);
  built.arrays = {
      .pushes = built.pushes.data(),
      .push_starts = built.push_starts.data(),
      .push_order = built.push_order.data(),
      .group_first_push = built.group_first_push.data(),
      .solid_first_group = built.solid_first_group.data(),
      .group_partials = built.group_partials.data(),
      .velocity_changes = built.velocity_changes.data(),
      .push_count = static_cast<std::uint32_t>(pushes.size()),
      .group_count = group_count,
  };
  return built;
}

// For this file only: what every launch of a call reads, from the equations and the buffers: the arrays, the solve
// vectors and the scratch of the dot products. The settings and the correction's arrays are filled by the caller that
// needs them.
PressureSolveGpuCall
BuildSolveGpuCall(const PressureEquations& equations, PressureArrays& arrays, const FreeSolidBuffers& solids) {
  PressureSolveGpuCall call;
  call.arrays = *equations.arrays;
  call.solids = solids.arrays;
  call.blobs = arrays.blobs.data();
  call.progress = arrays.progress_record.data();
  call.scalars = arrays.solve_scalars.data();
  call.pressure = arrays.solve_vectors[kPressureVector].data();
  call.error = arrays.solve_vectors[kErrorVector].data();
  call.correction = arrays.solve_vectors[kCorrectionVector].data();
  call.direction = arrays.solve_vectors[kDirectionVector].data();
  call.product = arrays.solve_vectors[kProductVector].data();
  call.products = arrays.solve_vectors[kElementProductVector].data();
  call.right_sides = arrays.solve_vectors[kRightSideVector].data();
  call.block_partials = arrays.block_partials.data();
  call.layer_values = arrays.group_totals.data();
  call.step_duration = equations.step_duration;
  call.has_surface_tension_term = equations.arrays->surface_tension_term_count > 0 ? 1U : 0U;
  call.block_count = equations.arrays->cell_block_count;
  call.cell_place_count = call.block_count * static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
  call.face_place_count = call.block_count * static_cast<std::uint32_t>(grid::kFacePlacesPerBlock);
  return call;
}

// For this file only: reads the progress record from the GPU. The copy waits for the GPU, so it also reports an error
// of the work before it.
std::expected<ProgressRecord, PressureFailure> ReadProgress(const PressureArrays& arrays) {
  ProgressRecord record;
  const std::expected<void, BufferError> read =
      ReadBuffer<ProgressRecord>(arrays.progress_record, std::span<ProgressRecord>(&record, 1));
  if (const std::expected<void, PressureFailure> checked = CheckBufferCall(read, kProgressRecordBytes);
      !checked.has_value()) {
    return std::unexpected(checked.error());
  }
  return record;
}

// For this file only: writes the progress record to the GPU.
std::expected<void, PressureFailure> WriteProgress(PressureArrays& arrays, const ProgressRecord& record) {
  const std::expected<void, BufferError> written =
      WriteBuffer<ProgressRecord>(std::span<const ProgressRecord>(&record, 1), arrays.progress_record);
  return CheckBufferCall(written, kProgressRecordBytes);
}

// For this file only: the failure of the progress record of a solve that ended in kFailed. A scalar step wrote its
// failure into the record (no key); for the failure of an item the record holds its smallest key, and `launch_again`
// runs the stage of the key's pass again with the key in the call, in which the item that holds the key writes its
// failure. The first failure is the CPU half's, because the key orders the passes in the CPU's order and then the
// items. `launch_again(call, pass)` runs the stage of `pass` and returns its launch status.
template <typename LaunchAgain>
std::unexpected<PressureFailure> ResolveFailure(
    PressureArrays& arrays,
    PressureSolveGpuCall& call,
    const ProgressRecord& record,
    LaunchAgain launch_again
) {
  if (record.failure_key == kNoFailureKey) {
    return std::unexpected(record.failure);
  }
  if (record.failure_key == kInternalFaultFailureKey) {
    return BuildFailure(PressureError::kInternalFault);
  }
  call.write_key = record.failure_key;
  const RunOnCallStatus launched = launch_again(call, static_cast<std::uint32_t>(record.failure_key >> 56U));
  call.write_key = kNoFailureKey;
  if (launched != RunOnCallStatus::kDone) {
    return std::unexpected(ToGpuFailure(launched));
  }
  const std::expected<ProgressRecord, PressureFailure> written = ReadProgress(arrays);
  if (!written.has_value()) {
    return std::unexpected(written.error());
  }
  return std::unexpected(written->failure);
}

// For this file only: ApplyFreeSolidOutflowRates on the GPU: the push sums of `pressure`, then the response of each
// cell's pushes added to `outflow_rate` (0 where no push), as the CPU half does, with the first failure of the CPU's
// order.
std::expected<void, PressureFailure> ApplyFreeSolidOutflowRatesOnGpu(
    const PressureEquations& equations,
    const double* pressure,
    double* outflow_rate,
    PressureBuffers& buffers
) {
  PressureArrays& arrays = ToPressureArrays(buffers);
  const std::expected<std::vector<CellEquation>, PressureFailure> host_equations =
      ReadEquationsOfCalls(equations, arrays);
  if (!host_equations.has_value()) {
    return std::unexpected(host_equations.error());
  }
  const std::expected<FreeSolidBuffers, PressureFailure> solids = BuildFreeSolidBuffers(equations, *host_equations);
  if (!solids.has_value()) {
    return std::unexpected(solids.error());
  }
  PressureSolveGpuCall call = BuildSolveGpuCall(equations, arrays, *solids);
  // Steps: 1 the record starts a call  2 the pressure of every equation cell is finite  3 the outflow starts at 0  4
  // the
  //   push sums  5 the responses  6 settle.
  if (const std::expected<void, PressureFailure> started = CheckLaunch(ResetProgressOnGpu(call.progress, call.scalars));
      !started.has_value()) {
    return started;
  }
  const auto launch_stages = [&](const PressureSolveGpuCall& stages) {
    for (const RunOnCallStatus status : {
             CheckInputPressuresOnGpu(stages, pressure),
             SettleOnGpu(stages),
             FillValuesOnGpu(stages, outflow_rate, stages.cell_place_count, 0.0),
             ApplyFreeSolidPushSumsOnGpu(stages, pressure),
             ApplyFreeSolidResponsesOnGpu(stages, outflow_rate),
             SettleOnGpu(stages),
         }) {
      if (status != RunOnCallStatus::kDone) {
        return status;
      }
    }
    return RunOnCallStatus::kDone;
  };
  if (const std::expected<void, PressureFailure> launched = CheckLaunch(launch_stages(call)); !launched.has_value()) {
    return launched;
  }
  const std::expected<ProgressRecord, PressureFailure> record = ReadProgress(arrays);
  if (!record.has_value()) {
    return std::unexpected(record.error());
  }
  if (record->end != SolveEnd::kFailed) {
    return {};
  }
  return ResolveFailure(arrays, call, *record, [&launch_stages](const PressureSolveGpuCall& again, std::uint32_t) {
    return launch_stages(again);
  });
}

}  // namespace
#endif  // defined(FLUIDITY_HAS_GPU)

std::expected<void, PressureFailure> ApplyFreeSolidOutflowRates(
    const PressureEquations& equations,
    const double* pressure,
    double* outflow_rate,
    PressureBuffers& buffers
) {
  if (!ComputeAreEquationsCurrent(equations)) {
    return BuildFailure(PressureError::kWrongStageOrder, static_cast<double>(equations.build_number));
  }
  if (!ComputeCanRunOn(buffers.run_on()) || equations.arrays->run_on != buffers.run_on()) {
    return BuildFailure(PressureError::kRunOnCallFailed);
  }
  if (const std::expected<void, PressureFailure> held = CheckBuffersOfSolve(equations, buffers); !held.has_value()) {
    return held;
  }
  const PressureArrays& arrays = ToPressureArrays(buffers);
  const bool is_scratch = pressure == arrays.block_partials.data() || outflow_rate == arrays.block_partials.data();
  if (pressure == nullptr || outflow_rate == nullptr || pressure == outflow_rate || is_scratch
      || equations.blocking_material_face_count > 0 || equations.sealed_gas_blob_count > 0) {
    return BuildFailure(PressureError::kBadInput);
  }
  if (const std::expected<void, PressureFailure> pushes_checked = CheckFreeSolidPushes(equations);
      !pushes_checked.has_value()) {
    return pushes_checked;
  }
#if defined(FLUIDITY_HAS_GPU)
  if (buffers.run_on() == RunOn::kGpu) {
    return ApplyFreeSolidOutflowRatesOnGpu(equations, pressure, outflow_rate, buffers);
  }
#endif
  const SolveCall call = BuildSolveCall(equations, buffers);
  const EquationArrays& record = *call.record;
  for (std::uint32_t equation_index = 0; equation_index < record.equation_count; ++equation_index) {
    const std::uint32_t cell_place = record.cell_equations[equation_index].cell_index.value;
    if (!math::IsFinite(pressure[cell_place])) {
      return BuildCellFailure(PressureError::kBadInput, pressure[cell_place], cell_place);
    }
  }
  if (const std::expected<void, PressureFailure> sums = ApplyFreeSolidPushSums(call, pressure); !sums.has_value()) {
    return sums;
  }
  ApplyFillOfCells(call, outflow_rate, 0.0);
  return ApplyFreeSolidResponses(call, outflow_rate);
}

namespace {

// The callback of the tests (ApplyOnIterationDone) and its context; null in production.
struct IterationCallback {
  OnIterationDone on_done = nullptr;
  void* context = nullptr;
};

IterationCallback& FindIterationCallback() {
  static IterationCallback callback;
  return callback;
}

}  // namespace

void ApplyOnIterationDone(OnIterationDone callback, void* context) {
  IterationCallback& stored = FindIterationCallback();
  stored.on_done = callback;
  stored.context = context;
}

namespace {

// For this file only: the state of one solve beside the call: the vectors, the limits and what the stop rule needs.
struct SolveState {
  SolveCall call;
  const SolveSettings* settings = nullptr;
  PressureBuffers* buffers = nullptr;
  double* pressure = nullptr;  // Solve vector 0: p.
  double* error = nullptr;  // Solve vector 1: the error the iteration keeps, less the share of each sealed blob.
  double* correction = nullptr;  // Solve vector 2: z.
  double* direction = nullptr;  // Solve vector 3: d.
  double* product = nullptr;  // Solve vector 4: q.
  double right_side_norm = 0;  // m3/s, the 2-norm of the right side; only read with a surface tension term.
};

SolveState
BuildSolveState(const PressureEquations& equations, const SolveSettings& settings, PressureBuffers& buffers) {
  SolveState state;
  state.call = BuildSolveCall(equations, buffers);
  state.settings = &settings;
  state.buffers = &buffers;
  PressureArrays& arrays = *state.call.arrays;
  state.pressure = arrays.solve_vectors[kPressureVector].data();
  state.error = arrays.solve_vectors[kErrorVector].data();
  state.correction = arrays.solve_vectors[kCorrectionVector].data();
  state.direction = arrays.solve_vectors[kDirectionVector].data();
  state.product = arrays.solve_vectors[kProductVector].data();
  return state;
}

// For this file only: the pressure the iteration starts from (Pa): the carried pressure in every equation cell, 0 at
// every other cell place. Set after the build, which uses solve vector 0 as scratch.
void ApplyStartPressure(const SolveState& state) {
  ApplyFillOfCells(state.call, state.pressure, 0.0);
  const EquationArrays& record = *state.call.record;
  for (std::uint32_t equation_index = 0; equation_index < record.equation_count; ++equation_index) {
    const CellEquation& equation = record.cell_equations[equation_index];
    state.pressure[equation.cell_index.value] = equation.carried_pressure;
  }
}

// For this file only: the 2-norm of the right side (m3/s), by the equations' own order of terms. Uses solve vector 4.
std::expected<double, PressureFailure> ComputeNormOfRightSide(const SolveState& state) {
  const EquationArrays& record = *state.call.record;
  ApplyFillOfCells(state.call, state.product, 0.0);
  for (std::uint32_t equation_index = 0; equation_index < record.equation_count; ++equation_index) {
    const std::uint32_t cell_place = record.cell_equations[equation_index].cell_index.value;
    const double right_side = ComputeRightSideOfEquation(record, equation_index);
    if (!math::IsFinite(right_side)) {
      return BuildCellFailure(PressureError::kNotFinite, right_side, cell_place);
    }
    state.product[cell_place] = right_side;
  }
  const std::expected<double, PressureFailure> square_sum = ComputeDotOfCells(state.call, state.product, state.product);
  if (!square_sum.has_value()) {
    return std::unexpected(square_sum.error());
  }
  return std::sqrt(*square_sum);
}

// For this file only: the true error of the pressure p (solve vector 0) into the error vector (m3/s):
// error = right side - A p, with the share of each kSealed blob's incompatible volume rate taken out, so the error of a
// sealed blob sums to 0 and its equations have a solution. Uses solve vectors 4 and 5. Every other cell place is 0.
std::expected<void, PressureFailure> ApplyTrueError(const SolveState& state) {
  const EquationArrays& record = *state.call.record;
  const std::expected<double, PressureFailure> applied = ApplyOperator(state.call, state.pressure, state.product);
  if (!applied.has_value()) {
    return std::unexpected(applied.error());
  }
  ApplyFillOfCells(state.call, state.error, 0.0);
  const std::span<const PressureBlob> blobs = state.call.equations->blobs;
  for (std::uint32_t equation_index = 0; equation_index < record.equation_count; ++equation_index) {
    const CellEquation& equation = record.cell_equations[equation_index];
    const std::uint32_t cell_place = equation.cell_index.value;
    const double right_side = ComputeRightSideOfEquation(record, equation_index);
    const double error = right_side - state.product[cell_place];
    const double shared_error = ComputeErrorLessSealedShare(equation, blobs[equation.blob_index], error);
    if (!math::IsFinite(shared_error)) {
      return BuildCellFailure(PressureError::kNotFinite, shared_error, cell_place);
    }
    state.error[cell_place] = shared_error;
  }
  return {};
}

// For this file only: whether the error the iteration keeps passes the stop rule of step 21: every cell within
// max_volume_error_rate x filled_volume and, with a surface tension term, the 2-norm of the error within
// jump_error_fraction of the norm of the right side. The worst cell and its rate (1/s) are returned beside.
struct RunningErrorTest {
  bool is_within_limits = false;
  grid::CellPlaceIndex worst_cell_index{.value = grid::kNoIndex};
  double max_volume_error_rate = 0;  // 1/s
};

std::expected<RunningErrorTest, PressureFailure> TestRunningError(const SolveState& state) {
  const EquationArrays& record = *state.call.record;
  RunningErrorTest test;
  bool is_every_cell_within = true;
  for (std::uint32_t equation_index = 0; equation_index < record.equation_count; ++equation_index) {
    const CellEquation& equation = record.cell_equations[equation_index];
    const double error = state.error[equation.cell_index.value];
    if (!math::IsFinite(error)) {
      return BuildCellFailure(PressureError::kNotFinite, error, equation.cell_index.value);
    }
    is_every_cell_within =
        is_every_cell_within && ComputeIsWithinVolumeErrorLimit(equation, error, state.settings->max_volume_error_rate);
    const double rate = ComputeAbsoluteVolumeError(error) / equation.filled_volume;
    if (test.worst_cell_index.value == grid::kNoIndex || rate > test.max_volume_error_rate) {
      test.max_volume_error_rate = rate;
      test.worst_cell_index = equation.cell_index;
    }
  }
  test.is_within_limits = is_every_cell_within;
  if (is_every_cell_within && record.surface_tension_term_count > 0) {
    const std::expected<double, PressureFailure> square_sum = ComputeDotOfCells(state.call, state.error, state.error);
    if (!square_sum.has_value()) {
      return std::unexpected(square_sum.error());
    }
    test.is_within_limits = std::sqrt(*square_sum) <= state.settings->jump_error_fraction * state.right_side_norm;
  }
  return test;
}

// For this file only: the failure the solve returns when max_iterations is reached before a check passed: kNotConverged
// at the worst cell of the error the iteration keeps.
PressureFailure BuildNotConvergedFailure(const SolveState& state, const RunningErrorTest& test) {
  return {
      .error = PressureError::kNotConverged,
      .cell_index = test.worst_cell_index,
      .magnitude = test.max_volume_error_rate,
      .limit = state.settings->max_volume_error_rate,
  };
}

// For this file only: copies p to the pressure output and writes the velocity after pressure (design step 21): the
// closed form at each connection, the velocity before pressure at every other face piece.
std::expected<void, PressureFailure> ApplyCorrection(const SolveState& state, const SolvedArrays& outputs) {
  const PressureEquations& equations = *state.call.equations;
  const EquationArrays& record = *state.call.record;
  double* pressure_output = outputs.pressure->data();
  for (std::size_t place = 0; place < state.call.cell_place_count; ++place) {
    pressure_output[place] = state.pressure[place];
  }
  const double* velocity_before = equations.velocity_before_pressure->data();
  double* velocity_after = outputs.velocity_after_pressure->data();
  const std::size_t face_place_count =
      std::size_t{record.cell_block_count} * static_cast<std::size_t>(grid::kFacePlacesPerBlock);
  for (std::size_t place = 0; place < face_place_count; ++place) {
    velocity_after[place] = velocity_before[place];
  }
  for (std::uint32_t index = 0; index < record.connection_count; ++index) {
    const CellConnection& connection = record.connections[index];
    const std::uint32_t face_place = connection.face_piece_index.value;
    const PieceValue corrected =
        ComputeCorrectedVelocityOfConnection(record, state.pressure, connection, velocity_before[face_place]);
    if (corrected.error != PressureError::kNone) {
      return std::unexpected(ToConnectionItemFailure(corrected.error, corrected.magnitude, face_place));
    }
    velocity_after[face_place] = corrected.value;
  }
  return {};
}

// For this file only: the vectors of one iteration after the ladder has made z: rz, the direction, q and dq, the
// step, and the new error. There is no rz before the first iteration and after a restart.
struct IterationState {
  double rz_before = 0;  // Pa m3/s, valid when has_rz_before.
  bool has_rz_before = false;
};

std::expected<void, PressureFailure> ApplyIteration(const SolveState& state, IterationState& iteration) {
  const EquationArrays& record = *state.call.record;
  // Steps: 1 z from the ladder  2 rz = error . z  3 the direction  4 q and dq  5 the step.
  if (const std::expected<void, PressureFailure> ladder =
          ApplyPressureLadderToArrays(*state.call.equations, state.error, state.correction, *state.buffers);
      !ladder.has_value()) {
    return ladder;
  }
  // z has each kSealed blob's mean removed already, so rz is the plain dot product. The split form of
  // design step 19, error . z_raw - sum of m_b E_b over the blobs, equals it in exact arithmetic: it is the form of the
  // batched layout, which keeps z_raw.
  const std::expected<double, PressureFailure> rz = ComputeDotOfCells(state.call, state.error, state.correction);
  if (!rz.has_value()) {
    return std::unexpected(rz.error());
  }
  if (!math::IsFinite(*rz)) {
    return BuildFailure(PressureError::kNotFinite, *rz);
  }
  if (!(*rz > 0.0)) {
    return BuildFailure(PressureError::kEquationsNotPositive, *rz);
  }
  // The mean of d stays 0 on each kSealed blob: z has none, and d is z plus a multiple of the d before it.
  const double carry_ratio = iteration.has_rz_before ? *rz / iteration.rz_before : 0.0;
  for (std::uint32_t equation_index = 0; equation_index < record.equation_count; ++equation_index) {
    const std::uint32_t cell_place = record.cell_equations[equation_index].cell_index.value;
    state.direction[cell_place] = iteration.has_rz_before
        ? state.correction[cell_place] + (carry_ratio * state.direction[cell_place])
        : state.correction[cell_place];
  }
  const std::expected<double, PressureFailure> dq = ApplyOperator(state.call, state.direction, state.product);
  if (!dq.has_value()) {
    return std::unexpected(dq.error());
  }
  if (!(*dq > 0.0)) {
    return BuildFailure(PressureError::kEquationsNotPositive, *dq);
  }
  const double step_length = *rz / *dq;
  for (std::uint32_t equation_index = 0; equation_index < record.equation_count; ++equation_index) {
    const std::uint32_t cell_place = record.cell_equations[equation_index].cell_index.value;
    state.pressure[cell_place] = state.pressure[cell_place] + (step_length * state.direction[cell_place]);
    state.error[cell_place] = state.error[cell_place] - (step_length * state.product[cell_place]);
  }
  iteration.rz_before = *rz;
  iteration.has_rz_before = true;
  return {};
}

// For this file only: the checks of SolvePressure before it writes anything.
std::expected<void, PressureFailure> CheckInputsOfSolve(
    const PressureEquations& equations,
    const SolveSettings& settings,
    const SolvedArrays& outputs,
    const PressureBuffers& buffers
) {
  if (outputs.pressure == nullptr || outputs.velocity_after_pressure == nullptr) {
    return BuildFailure(PressureError::kBadInput);
  }
  if (!ComputeAreEquationsCurrent(equations)) {
    return BuildFailure(PressureError::kWrongStageOrder, static_cast<double>(equations.build_number));
  }
  const std::uint32_t block_count = equations.arrays->cell_block_count;
  const bool is_pressure_bound = outputs.pressure->grid_version().value == equations.grid_version.value
      && outputs.pressure->block_count() == block_count;
  const bool is_velocity_bound = outputs.velocity_after_pressure->grid_version().value == equations.grid_version.value
      && outputs.velocity_after_pressure->block_count() == block_count;
  if (!is_pressure_bound || !is_velocity_bound) {
    return BuildFailure(PressureError::kWrongGridVersion, static_cast<double>(block_count));
  }
  const RunOn run_on = buffers.run_on();
  const bool is_every_array_on_one_processor = ComputeCanRunOn(run_on) && equations.arrays->run_on == run_on
      && outputs.pressure->run_on() == run_on && outputs.velocity_after_pressure->run_on() == run_on;
  if (!is_every_array_on_one_processor) {
    return BuildFailure(PressureError::kRunOnCallFailed);
  }
  if (const std::expected<void, PressureFailure> held = CheckBuffersOfSolve(equations, buffers); !held.has_value()) {
    return held;
  }
  const PressureArrays& arrays = ToPressureArrays(buffers);
  const bool is_output_aliased = ComputeIsSolveVector(arrays, outputs.pressure->data())
      || equations.velocity_before_pressure == nullptr
      || outputs.velocity_after_pressure->data() == equations.velocity_before_pressure->data();
  const bool has_unsupported_terms = equations.blocking_material_face_count > 0 || equations.sealed_gas_blob_count > 0;
  const bool is_max_rate_valid =
      math::IsFinite(settings.max_volume_error_rate) && settings.max_volume_error_rate >= 0.0;
  const bool is_jump_fraction_valid =
      math::IsFinite(settings.jump_error_fraction) && settings.jump_error_fraction >= 0.0;
  const bool is_count_valid = settings.max_iterations >= 0 && settings.iterations_per_progress_read >= 1;
  if (is_output_aliased || has_unsupported_terms || !is_max_rate_valid || !is_jump_fraction_valid || !is_count_valid) {
    return BuildFailure(PressureError::kBadInput);
  }
  return CheckFreeSolidPushes(equations);
}

// For this file only: whether the caller asked to stop.
bool ComputeIsCancelRequested(const std::atomic<bool>* cancel_requested) {
  return cancel_requested != nullptr && cancel_requested->load();
}

// For this file only: the progress read before the first iteration and then after every
// iterations_per_progress_read iterations: kCancelled when the caller asked to stop. A count already read (a restart
// spends no iteration) is not read twice.
std::expected<void, PressureFailure> ApplyProgressRead(
    const std::atomic<bool>* cancel_requested,
    int iteration_count,
    const SolveSettings& settings,
    int& last_read_iteration
) {
  const bool is_due =
      iteration_count != last_read_iteration && iteration_count % settings.iterations_per_progress_read == 0;
  if (!is_due) {
    return {};
  }
  last_read_iteration = iteration_count;
  if (ComputeIsCancelRequested(cancel_requested)) {
    return BuildFailure(PressureError::kCancelled);
  }
  return {};
}

// For this file only: what the loop remembers between its passes.
struct LoopState {
  IterationState iteration;
  std::optional<PressureFailure> last_check_failure;  // The last check that found a cell above its limit.
  bool must_iterate = false;  // After a restart: one iteration comes before the kept error is tested again.
};

// For this file only: the kept error is within the limits, so correct the velocity and run the check. Returns true when
// the check accepted it (the report is in `result`). When the check found a cell above its limit, the kept error has
// drifted from the true one: start again from the true error, d = z and no rz before, and return false. Any other
// failure of the check is the failure of the solve.
std::expected<bool, PressureFailure>
ApplyCheckAndRestart(const SolveState& state, const SolvedArrays& outputs, SolveResult& result, LoopState& loop) {
  if (const std::expected<void, PressureFailure> corrected = ApplyCorrection(state, outputs); !corrected.has_value()) {
    return std::unexpected(corrected.error());
  }
  // The check reads only the velocity and the pressure that ApplyCorrection wrote, and counts the free solids' motion
  // itself. It overwrites solve vectors 2 to 6, the search direction d (vector 3) among them. That is free here: an
  // accepted check ends the loop, and a failed one restarts with d = z and no rz before.
  const std::expected<FlowImbalanceReport, PressureFailure> report = CheckFlowImbalance(
      *state.call.equations,
      *outputs.pressure,
      *outputs.velocity_after_pressure,
      *state.settings,
      *state.buffers
  );
  if (report.has_value()) {
    result.report = *report;
    return true;
  }
  if (report.error().error != PressureError::kNotConverged) {
    return std::unexpected(report.error());
  }
  loop.last_check_failure = report.error();
  // No iteration is spent on the restart, but one is made before the next test, so the loop cannot spin on one
  // pressure.
  if (const std::expected<void, PressureFailure> restarted = ApplyTrueError(state); !restarted.has_value()) {
    return std::unexpected(restarted.error());
  }
  loop.iteration = IterationState{};
  loop.must_iterate = true;
  return false;
}

// For this file only: the start of the solve: the ladder, the start pressure, the true error and, with a surface
// tension term, the norm of the right side. Returns the rung count.
std::expected<int, PressureFailure>
ApplyStartOfSolve(const PressureEquations& equations, SolveState& state, PressureBuffers& buffers) {
  const std::expected<int, PressureFailure> rung_count = BuildPressureLadder(equations, nullptr, buffers);
  if (!rung_count.has_value()) {
    return rung_count;
  }
  ApplyStartPressure(state);
  if (const std::expected<void, PressureFailure> started = ApplyTrueError(state); !started.has_value()) {
    return std::unexpected(started.error());
  }
  if (state.call.record->surface_tension_term_count > 0) {
    const std::expected<double, PressureFailure> norm = ComputeNormOfRightSide(state);
    if (!norm.has_value()) {
      return std::unexpected(norm.error());
    }
    state.right_side_norm = *norm;
  }
  return rung_count;
}

#if defined(FLUIDITY_HAS_GPU)

// ---- The solve on the GPU ----

// For this file only: the first launch that did not start, or kDone. Every launch is made before the result is read: a
// launch whose predecessor failed to start returns at once or reads what the earlier launches wrote, and the first
// status is the one reported.
RunOnCallStatus FindFirstFailedLaunch(std::initializer_list<RunOnCallStatus> statuses) {
  for (const RunOnCallStatus status : statuses) {
    if (status != RunOnCallStatus::kDone) {
      return status;
    }
  }
  return RunOnCallStatus::kDone;
}

// For this file only: the stages that make the true error of the pressure in solve vector 0: the product of the
// equations with it, its dot product (which must be finite), then the error less the share of each sealed blob in
// solve vector 1. Every other cell place of the error is 0.
RunOnCallStatus ApplyTrueErrorStages(PressureSolveGpuCall& call) {
  call.operator_input = call.pressure;
  return FindFirstFailedLaunch({
      ApplyOperatorOnGpu(call),
      ApplyOperatorDotOnGpu(call),
      SettleOnGpu(call),
      FillValuesOnGpu(call, call.error, call.cell_place_count, 0.0),
      ApplyTrueErrorOnGpu(call),
      SettleOnGpu(call),
  });
}

// For this file only: runs again the stage of failure key pass `pass` with the key in `again`, as ResolveFailure asks.
// `is_start` says that the operator of the stage was applied to the pressure (the start and a restart) rather than to
// the direction.
RunOnCallStatus LaunchStageOfPass(const PressureSolveGpuCall& again, std::uint32_t pass, bool is_start) {
  PressureSolveGpuCall stage = again;
  stage.operator_input = is_start ? stage.pressure : stage.direction;
  switch (pass) {
    case kPassOperatorCells:
    case kPassPushResponses:
      return ApplyOperatorOnGpu(stage);
    case kPassTrueError:
      return ApplyTrueErrorStages(stage);
    case kPassRightSides:
      return ApplyRightSidesOnGpu(stage, stage.right_sides);
    case kPassRunningError:
      return CheckRunningErrorOnGpu(stage);
    case kPassCorrections:
      return ApplyCorrectionsOnGpu(stage);
    default:
      return RunOnCallStatus::kCallFailed;
  }
}

// For this file only: the start of the solve on the GPU: the record, the start pressure (the carried pressure in every
// equation cell, 0 elsewhere), the true error and, with a surface tension term, the norm of the right side. The first
// failure, if any, is read at once.
std::expected<void, PressureFailure> ApplyStartOnGpu(PressureSolveGpuCall& call, PressureArrays& arrays) {
  if (const std::expected<void, PressureFailure> started = CheckLaunch(ResetProgressOnGpu(call.progress, call.scalars));
      !started.has_value()) {
    return started;
  }
  if (const std::expected<void, PressureFailure> launched = CheckLaunch(FindFirstFailedLaunch({
          FillValuesOnGpu(call, call.pressure, call.cell_place_count, 0.0),
          ApplyStartPressureOnGpu(call),
      }));
      !launched.has_value()) {
    return launched;
  }
  if (const std::expected<void, PressureFailure> staged = CheckLaunch(ApplyTrueErrorStages(call));
      !staged.has_value()) {
    return staged;
  }
  if (call.has_surface_tension_term != 0) {
    if (const std::expected<void, PressureFailure> normed = CheckLaunch(FindFirstFailedLaunch({
            FillValuesOnGpu(call, call.right_sides, call.cell_place_count, 0.0),
            ApplyRightSidesOnGpu(call, call.right_sides),
            SettleOnGpu(call),
            ApplyDotProductOnGpu(call, call.right_sides, call.right_sides, &call.scalars->dot_total),
            ApplyNormOnGpu(call),
        }));
        !normed.has_value()) {
      return normed;
    }
  }
  const std::expected<ProgressRecord, PressureFailure> record = ReadProgress(arrays);
  if (!record.has_value()) {
    return std::unexpected(record.error());
  }
  if (record->end == SolveEnd::kFailed) {
    return ResolveFailure(arrays, call, *record, [](const PressureSolveGpuCall& again, std::uint32_t pass) {
      return LaunchStageOfPass(again, pass, true);
    });
  }
  return {};
}

// For this file only: the test of the running error on the GPU and its verdict (ComputeEndOfRunningError): the cells
// above their limit and, with a surface tension term, the norm of the error. The launches return at once once the solve
// has ended.
std::expected<void, PressureFailure> ApplyTestOnGpu(const PressureSolveGpuCall& call) {
  if (const std::expected<void, PressureFailure> tested = CheckLaunch(FindFirstFailedLaunch({
          CheckRunningErrorOnGpu(call),
          SettleOnGpu(call),
      }));
      !tested.has_value()) {
    return tested;
  }
  if (call.has_surface_tension_term != 0) {
    if (const std::expected<void, PressureFailure> normed =
            CheckLaunch(ApplyDotProductOnGpu(call, call.error, call.error, &call.scalars->dot_total));
        !normed.has_value()) {
      return normed;
    }
  }
  return CheckLaunch(ApplyVerdictOnGpu(call));
}

// For this file only: one iteration on the GPU: z from the ladder, rz, the direction, q and dq, the step. The launches
// return at once once the solve has ended. The ladder pass (pressure/pressure_ladder.h) has no finished flag: a pass
// launched after the solve ended is wasted, and its failure, which the CPU half would never have seen, is dropped when
// the record shows that the solve had ended.
std::expected<void, PressureFailure>
ApplyIterationOnGpu(PressureSolveGpuCall& call, const PressureEquations& equations, PressureBuffers& buffers) {
  const PressureArrays& arrays = ToPressureArrays(buffers);
  if (const std::expected<void, PressureFailure> ladder =
          ApplyPressureLadderToArrays(equations, call.error, call.correction, buffers);
      !ladder.has_value()) {
    const std::expected<ProgressRecord, PressureFailure> record = ReadProgress(arrays);
    if (!record.has_value()) {
      return std::unexpected(record.error());
    }
    return record->end == SolveEnd::kRunning ? ladder : std::expected<void, PressureFailure>{};
  }
  call.operator_input = call.direction;
  return CheckLaunch(FindFirstFailedLaunch({
      ApplyDotProductOnGpu(call, call.error, call.correction, &call.scalars->dot_total),
      ApplyRzOnGpu(call),
      ApplyDirectionOnGpu(call),
      ApplyOperatorOnGpu(call),
      ApplyDqOnGpu(call),
      ApplyStepOnGpu(call),
      FinishIterationOnGpu(call),
  }));
}

// For this file only: the failure the solve returns when max_iterations is reached before a check passed: kNotConverged
// at the worst cell of the error the iteration keeps (the lowest cell place of the largest rate, 1/s), read from the
// GPU.
std::expected<PressureFailure, PressureFailure> BuildNotConvergedFailureOnGpu(
    const PressureEquations& equations,
    const SolveSettings& settings,
    const PressureArrays& arrays,
    const PressureSolveGpuCall& call
) {
  const std::expected<std::vector<CellEquation>, PressureFailure> host_equations =
      ReadEquationsOfCalls(equations, arrays);
  if (!host_equations.has_value()) {
    return std::unexpected(host_equations.error());
  }
  std::vector<double> kept_error(call.cell_place_count, 0.0);
  const std::expected<void, BufferError> read =
      ReadBuffer<double>(arrays.solve_vectors[kErrorVector], std::span<double>(kept_error));
  if (const std::expected<void, PressureFailure> checked = CheckBufferCall(read, kept_error.size() * sizeof(double));
      !checked.has_value()) {
    return std::unexpected(checked.error());
  }
  RunningErrorTest test;
  for (const CellEquation& equation : *host_equations) {
    const double rate = ComputeAbsoluteVolumeError(kept_error[equation.cell_index.value]) / equation.filled_volume;
    if (test.worst_cell_index.value == grid::kNoIndex || rate > test.max_volume_error_rate) {
      test.max_volume_error_rate = rate;
      test.worst_cell_index = equation.cell_index;
    }
  }
  return PressureFailure{
      .error = PressureError::kNotConverged,
      .cell_index = test.worst_cell_index,
      .magnitude = test.max_volume_error_rate,
      .limit = settings.max_volume_error_rate,
  };
}

// For this file only: the kept error is within the limits: the velocity is corrected and checked, as
// ApplyCheckAndRestart does on the CPU. Returns true when the check accepted (the report is in `result`). When the
// check found a cell above its limit, the solve starts again from the true error with no rz before, and the function
// returns false.
std::expected<bool, PressureFailure> ApplyCheckAndRestartOnGpu(
    PressureSolveGpuCall& call,
    const PressureEquations& equations,
    const SolveSettings& settings,
    const SolvedArrays& outputs,
    PressureBuffers& buffers,
    SolveResult& result,
    std::optional<PressureFailure>& last_check_failure
) {
  PressureArrays& arrays = ToPressureArrays(buffers);
  // The solve ended at the stop rule; the record runs again for the stages of the correction.
  const std::expected<ProgressRecord, PressureFailure> ended = ReadProgress(arrays);
  if (!ended.has_value()) {
    return std::unexpected(ended.error());
  }
  ProgressRecord running = *ended;
  running.end = SolveEnd::kRunning;
  if (const std::expected<void, PressureFailure> written = WriteProgress(arrays, running); !written.has_value()) {
    return std::unexpected(written.error());
  }
  call.pressure_output = outputs.pressure->data();
  call.velocity_before_pressure = equations.velocity_before_pressure->data();
  call.velocity_after_pressure = outputs.velocity_after_pressure->data();
  if (const std::expected<void, PressureFailure> corrected = CheckLaunch(FindFirstFailedLaunch({
          CopyValuesOnGpu(call, call.pressure, call.cell_place_count, call.pressure_output),
          CopyValuesOnGpu(call, call.velocity_before_pressure, call.face_place_count, call.velocity_after_pressure),
          ApplyCorrectionsOnGpu(call),
          SettleOnGpu(call),
      }));
      !corrected.has_value()) {
    return std::unexpected(corrected.error());
  }
  const std::expected<ProgressRecord, PressureFailure> after = ReadProgress(arrays);
  if (!after.has_value()) {
    return std::unexpected(after.error());
  }
  if (after->end == SolveEnd::kFailed) {
    return ResolveFailure(arrays, call, *after, [](const PressureSolveGpuCall& again, std::uint32_t pass) {
      return LaunchStageOfPass(again, pass, true);
    });
  }
  // The check overwrites solve vectors 2 to 6, the search direction among them: free here, since an accepted check ends
  // the loop and a failed one restarts with no rz before.
  const std::expected<FlowImbalanceReport, PressureFailure> report =
      CheckFlowImbalance(equations, *outputs.pressure, *outputs.velocity_after_pressure, settings, buffers);
  if (report.has_value()) {
    result.report = *report;
    return true;
  }
  if (report.error().error != PressureError::kNotConverged) {
    return std::unexpected(report.error());
  }
  last_check_failure = report.error();
  SolveScalars scalars;
  const std::expected<void, BufferError> read =
      ReadBuffer<SolveScalars>(arrays.solve_scalars, std::span<SolveScalars>(&scalars, 1));
  if (const std::expected<void, PressureFailure> checked = CheckBufferCall(read, kSolveScalarsBytes);
      !checked.has_value()) {
    return std::unexpected(checked.error());
  }
  scalars.has_rz_before = 0;
  const std::expected<void, BufferError> written =
      WriteBuffer<SolveScalars>(std::span<const SolveScalars>(&scalars, 1), arrays.solve_scalars);
  if (const std::expected<void, PressureFailure> checked = CheckBufferCall(written, kSolveScalarsBytes);
      !checked.has_value()) {
    return std::unexpected(checked.error());
  }
  if (const std::expected<void, PressureFailure> restarted = CheckLaunch(ApplyTrueErrorStages(call));
      !restarted.has_value()) {
    return std::unexpected(restarted.error());
  }
  const std::expected<ProgressRecord, PressureFailure> restarted_record = ReadProgress(arrays);
  if (!restarted_record.has_value()) {
    return std::unexpected(restarted_record.error());
  }
  if (restarted_record->end == SolveEnd::kFailed) {
    return ResolveFailure(arrays, call, *restarted_record, [](const PressureSolveGpuCall& again, std::uint32_t pass) {
      return LaunchStageOfPass(again, pass, true);
    });
  }
  return false;
}

// For this file only: the number of passes to launch before the next read of the progress record: up to the next
// multiple of iterations_per_progress_read iterations, a whole period when `iteration` is one.
std::uint32_t ComputePassesUntilRead(std::uint32_t iteration, std::uint32_t iterations_per_progress_read) {
  return iterations_per_progress_read - (iteration % iterations_per_progress_read);
}

// For this file only: the solve after its inputs are checked, on the GPU: the loop of design steps 19 and 21 with the
// scalars on the GPU. Steps: 1 the free solids' arrays, the ladder, the start  2 the loop: the passes up to the next
// progress read, then the record: cancel, or the end of the solve: failure, iteration limit, or the stop rule met,
// where the velocity is corrected and checked and the solve restarts from the true error when the check fails  3 the
// blobs' offsets.
// clang-tidy: a chain of launches and reads, each checked; one function for each would pass the same dozen arguments.
// NOLINTBEGIN(readability-function-cognitive-complexity)
std::expected<SolveResult, PressureFailure> SolveCheckedOnGpu(
    const PressureEquations& equations,
    const SolveSettings& settings,
    const std::atomic<bool>* cancel_requested,
    const SolvedArrays& outputs,
    PressureBuffers& buffers
) {
  PressureArrays& arrays = ToPressureArrays(buffers);
  const std::expected<std::vector<CellEquation>, PressureFailure> host_equations =
      ReadEquationsOfCalls(equations, arrays);
  if (!host_equations.has_value()) {
    return std::unexpected(host_equations.error());
  }
  const std::expected<FreeSolidBuffers, PressureFailure> solids = BuildFreeSolidBuffers(equations, *host_equations);
  if (!solids.has_value()) {
    return std::unexpected(solids.error());
  }
  PressureSolveGpuCall call = BuildSolveGpuCall(equations, arrays, *solids);
  call.max_volume_error_rate = settings.max_volume_error_rate;
  call.jump_error_fraction = settings.jump_error_fraction;
  call.max_iterations = static_cast<std::uint32_t>(settings.max_iterations);
  const std::expected<int, PressureFailure> rung_count = BuildPressureLadder(equations, nullptr, buffers);
  if (!rung_count.has_value()) {
    return std::unexpected(rung_count.error());
  }
  if (const std::expected<void, PressureFailure> started = ApplyStartOnGpu(call, arrays); !started.has_value()) {
    return std::unexpected(started.error());
  }
  SolveResult result;
  result.ladder_rung_count = *rung_count;
  result.blobs_without_direct_solve = arrays.built_ladder.blobs_without_direct_solve;
  std::optional<PressureFailure> last_check_failure;
  const auto period = static_cast<std::uint32_t>(settings.iterations_per_progress_read);
  // The read before the first iteration: cancel.
  if (ComputeIsCancelRequested(cancel_requested)) {
    return BuildFailure(PressureError::kCancelled);
  }
  std::uint32_t passes_until_read = ComputePassesUntilRead(0, period);
  while (true) {
    for (std::uint32_t pass = 0; pass < passes_until_read; ++pass) {
      if (const std::expected<void, PressureFailure> tested = ApplyTestOnGpu(call); !tested.has_value()) {
        return std::unexpected(tested.error());
      }
      if (const std::expected<void, PressureFailure> iterated = ApplyIterationOnGpu(call, equations, buffers);
          !iterated.has_value()) {
        return std::unexpected(iterated.error());
      }
    }
    const std::expected<ProgressRecord, PressureFailure> record = ReadProgress(arrays);
    if (!record.has_value()) {
      return std::unexpected(record.error());
    }
    result.iteration_count = static_cast<int>(record->iteration);
    if (record->end == SolveEnd::kFailed) {
      return ResolveFailure(arrays, call, *record, [](const PressureSolveGpuCall& again, std::uint32_t pass) {
        return LaunchStageOfPass(again, pass, false);
      });
    }
    if (record->end == SolveEnd::kWithinLimits || record->end == SolveEnd::kIterationLimit) {
      if (record->end == SolveEnd::kIterationLimit) {
        if (last_check_failure.has_value()) {
          return std::unexpected(*last_check_failure);
        }
        const std::expected<PressureFailure, PressureFailure> not_converged =
            BuildNotConvergedFailureOnGpu(equations, settings, arrays, call);
        return std::unexpected(not_converged.has_value() ? *not_converged : not_converged.error());
      }
      const std::expected<bool, PressureFailure> checked =
          ApplyCheckAndRestartOnGpu(call, equations, settings, outputs, buffers, result, last_check_failure);
      if (!checked.has_value()) {
        return std::unexpected(checked.error());
      }
      if (*checked) {
        break;
      }
      // A restart spends no iteration, and one is made before the kept error is tested again.
      const std::expected<ProgressRecord, PressureFailure> restarted = ReadProgress(arrays);
      if (!restarted.has_value()) {
        return std::unexpected(restarted.error());
      }
      if (restarted->iteration >= call.max_iterations) {
        return std::unexpected(last_check_failure.value_or(PressureFailure{}));
      }
      if (const std::expected<void, PressureFailure> iterated = ApplyIterationOnGpu(call, equations, buffers);
          !iterated.has_value()) {
        return std::unexpected(iterated.error());
      }
    } else if (ComputeIsCancelRequested(cancel_requested)) {
      return BuildFailure(PressureError::kCancelled);
    }
    const std::expected<ProgressRecord, PressureFailure> latest = ReadProgress(arrays);
    if (!latest.has_value()) {
      return std::unexpected(latest.error());
    }
    passes_until_read = ComputePassesUntilRead(latest->iteration, period);
  }
  // Step 3: each kSealed blob's mean pressure goes back to its carried mean, and the blobs get their offset.
  const std::expected<ProgressRecord, PressureFailure> final_record = ReadProgress(arrays);
  if (!final_record.has_value()) {
    return std::unexpected(final_record.error());
  }
  result.iteration_count = static_cast<int>(final_record->iteration);
  if (const std::expected<void, PressureFailure> offset = ApplyPressureOffset(equations, *outputs.pressure, buffers);
      !offset.has_value()) {
    return std::unexpected(offset.error());
  }
  result.blobs = equations.blobs;
  return result;
}

// NOLINTEND(readability-function-cognitive-complexity)

#endif  // defined(FLUIDITY_HAS_GPU)

// For this file only: the solve after its inputs are checked: the loop of design steps 19 and 21.
std::expected<SolveResult, PressureFailure> SolveChecked(
    const PressureEquations& equations,
    const SolveSettings& settings,
    const std::atomic<bool>* cancel_requested,
    const SolvedArrays& outputs,
    PressureBuffers& buffers
) {
  // Steps: 1 the start  2 the loop: a progress read every iterations_per_progress_read iterations; when the kept error
  //   is within the limits, the correction and the check, a restart from the true error when the check fails; else one
  //   iteration  3 the blobs' offsets.
  SolveState state = BuildSolveState(equations, settings, buffers);
  const std::expected<int, PressureFailure> rung_count = ApplyStartOfSolve(equations, state, buffers);
  if (!rung_count.has_value()) {
    return std::unexpected(rung_count.error());
  }
  SolveResult result;
  result.ladder_rung_count = *rung_count;
  result.blobs_without_direct_solve = ToPressureArrays(buffers).built_ladder.blobs_without_direct_solve;
  LoopState loop;
  int last_read_iteration = -1;
  while (true) {
    if (const std::expected<void, PressureFailure> read =
            ApplyProgressRead(cancel_requested, result.iteration_count, settings, last_read_iteration);
        !read.has_value()) {
      return std::unexpected(read.error());
    }
    const std::expected<RunningErrorTest, PressureFailure> test = TestRunningError(state);
    if (!test.has_value()) {
      return std::unexpected(test.error());
    }
    if (settings.max_iterations > 0 && test->is_within_limits && !loop.must_iterate) {
      const std::expected<bool, PressureFailure> is_accepted = ApplyCheckAndRestart(state, outputs, result, loop);
      if (!is_accepted.has_value()) {
        return std::unexpected(is_accepted.error());
      }
      if (*is_accepted) {
        break;
      }
    }
    if (result.iteration_count >= settings.max_iterations) {
      return std::unexpected(
          loop.last_check_failure.has_value() ? *loop.last_check_failure : BuildNotConvergedFailure(state, *test)
      );
    }
    if (const std::expected<void, PressureFailure> iterated = ApplyIteration(state, loop.iteration);
        !iterated.has_value()) {
      return std::unexpected(iterated.error());
    }
    ++result.iteration_count;
    loop.must_iterate = false;
    const IterationCallback& callback = FindIterationCallback();
    if (callback.on_done != nullptr) {
      callback.on_done(callback.context, result.iteration_count, state.error);
    }
  }
  // Step 3: each kSealed blob's mean pressure goes back to its carried mean, and the blobs get their offset.
  if (const std::expected<void, PressureFailure> offset = ApplyPressureOffset(equations, *outputs.pressure, buffers);
      !offset.has_value()) {
    return std::unexpected(offset.error());
  }
  result.blobs = equations.blobs;
  return result;
}

}  // namespace

std::expected<SolveResult, PressureFailure> SolvePressure(
    const PressureEquations& equations,
    const SolveSettings& settings,
    const std::atomic<bool>* cancel_requested,
    SolvedArrays& outputs,
    PressureBuffers& buffers
) {
  outputs.step_try = 0;
  if (const std::expected<void, PressureFailure> checked = CheckInputsOfSolve(equations, settings, outputs, buffers);
      !checked.has_value()) {
    return std::unexpected(checked.error());
  }
#if defined(FLUIDITY_HAS_GPU)
  const std::expected<SolveResult, PressureFailure> solved = buffers.run_on() == RunOn::kGpu
      ? SolveCheckedOnGpu(equations, settings, cancel_requested, outputs, buffers)
      : SolveChecked(equations, settings, cancel_requested, outputs, buffers);
#else
  const std::expected<SolveResult, PressureFailure> solved =
      SolveChecked(equations, settings, cancel_requested, outputs, buffers);
#endif
  if (!solved.has_value()) {
    outputs.step_try = 0;
    return solved;
  }
  outputs.step_try = equations.step_try;
  return solved;
}

}  // namespace fluidity::pressure
