#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <utility>

#include "fluidity/base/buffer.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/scalar_math.h"
#include "fluidity/base/tree_sum.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/touching_cells.h"
#include "fluidity/pressure/block_sums.h"
#include "fluidity/pressure/coupled_solve_pieces.h"
#include "fluidity/pressure/coupled_solve_steps.h"
#include "fluidity/pressure/flow_imbalance.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_equations_steps.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_ladder.h"
#include "fluidity/pressure/pressure_ladder_sweeps.h"
#include "fluidity/pressure/pressure_solve.h"
#include "fluidity/pressure/pressure_solve_internal.h"
#include "fluidity/pressure/pressure_solve_loop.h"
#include "fluidity/pressure/pressure_solve_steps.h"
#include "fluidity/pressure/solve_batches.h"
#include "fluidity/pressure/solve_pieces_steps.h"

#if defined(FLUIDITY_HAS_GPU)
#include <initializer_list>
#include <vector>

#include "fluidity/base/run_on_call.h"
#include "fluidity/pressure/failure_mapping.h"
#include "fluidity/pressure/pressure_solve_gpu.h"
#include "fluidity/pressure/pressure_status_record.h"
#endif

// Reading guide for someone who knows C++ but not fluid simulation (details: pressure/pressure_solve.h).
//
// SolvePressure finds the pressure p (Pa) in every cell so that the liquid neither gains nor loses volume: the
// equations are A p = b, solved by conjugate gradient, with the ladder of pressure_ladder_cpu.cc correcting the search
// direction of each iteration. A solve is accepted only when the check (CheckFlowImbalance) finds that the velocity
// after pressure leaves each cell with a volume error rate (1/s) at most max_volume_error_rate; the check reads the
// pressure and the velocity, never the solver's own vectors. In the batched layout the same loop runs in sweeps over
// loaded pieces of the grid; the sums are taken per cell block and then by a tree, so the one-piece and batched forms
// add in one order.

namespace fluidity::pressure {
namespace {

// The solve vectors, by the names of the design (conjugate gradient on A p = b, one entry per cell place): the
// pressure p (Pa), the error b - A p (m3/s), the correction z (Pa, the ladder applied to the error), the search
// direction d (Pa), the product q = A d (m3/s), the products of the elements and a scratch that the check and the blob
// offsets use.
constexpr std::size_t kPressureVector = 0;
constexpr std::size_t kErrorVector = 1;
constexpr std::size_t kCorrectionVector = 2;
constexpr std::size_t kDirectionVector = 3;
constexpr std::size_t kProductVector = 4;
constexpr std::size_t kElementProductVector = 5;
constexpr std::size_t kRightSideVector = kScratchSolveVector;  // The scratch of the GPU half's right side.
constexpr std::size_t kSealedBlobShiftVector = kScratchSolveVector;  // The shift of each sealed blob, by blob.
static_assert(kScratchSolveVector < kSolveVectorCount);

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

// For this file only: the sum over the free solids, in ascending solid, of the push sums dotted with the velocity
// change (Pa m3/s), the part of d . A d that the solids bring.
double ComputeDotOfSolids(const SolveCall& call) {
  return ComputeDotOfFreeSolids(*call.record, call.equations->step_duration);
}

// For this file only: adds to `product` (by cell place) the term of every blocking-material face in `direction` (Pa, by
// cell place): g (d_own - d_other) at each solved end of each face, with d_other the direction of the other solved end
// or 0 for an unsolved end, faces in input order, after the connections of the cell (the order of the equation of step
// 15). A cell that ends up with a product that is not finite fails kNotFinite after the last face is added, the lowest
// cell first: the GPU half gathers the faces of each cell, so it finds the failure of the lowest cell, and so does
// this.
std::expected<void, PressureFailure>
ApplyMaterialFaceTerms(const SolveCall& call, const double* direction, double* product) {
  const EquationArrays& record = *call.record;
  for (std::uint32_t face = 0; face < record.material_face_count; ++face) {
    const std::uint32_t low = record.material_face_end_low[face];
    const std::uint32_t high = record.material_face_end_high[face];
    const double weight = record.material_face_coefficients[face].flow_per_pressure;
    const double direction_low = low == kNoEquation ? 0.0 : direction[record.cell_equations[low].cell_index.value];
    const double direction_high = high == kNoEquation ? 0.0 : direction[record.cell_equations[high].cell_index.value];
    if (low != kNoEquation) {
      const std::uint32_t cell_place = record.cell_equations[low].cell_index.value;
      product[cell_place] = product[cell_place] + (weight * (direction_low - direction_high));
    }
    if (high != kNoEquation) {
      const std::uint32_t cell_place = record.cell_equations[high].cell_index.value;
      product[cell_place] = product[cell_place] + (weight * (direction_high - direction_low));
    }
  }
  if (record.material_face_count == 0) {
    return {};
  }
  for (std::uint32_t equation_index = 0; equation_index < record.equation_count; ++equation_index) {
    const std::uint32_t cell_place = record.cell_equations[equation_index].cell_index.value;
    if (!math::IsFinite(product[cell_place])) {
      return BuildCellFailure(PressureError::kNotFinite, product[cell_place], cell_place);
    }
  }
  return {};
}

// For this file only: takes from `product` (by cell place) the rank-one term of every sealed gas blob (design step 19)
// and returns the number that comes off d . q_local: the sum over the blobs, in ascending blob, of G_j h_j, with
// G_j = the sum over the blob's connections of g d_c (the per-group rule of step 20), h_j = G_j / D_j, and each cell
// loses the sum over its connections to blobs, in ascending face place, of g_c h_j. h_j of every blob is kept in solve
// vector 6, which no other step of the operator uses.
std::expected<double, PressureFailure>
ApplySealedGasTerms(const SolveCall& call, const double* direction, double* product) {
  const EquationArrays& record = *call.record;
  double* gas_ratios = call.arrays->solve_vectors[kRightSideVector].data();
  double gas_dot = 0.0;
  for (std::uint32_t blob = 0; blob < record.sealed_gas_blob_count; ++blob) {
    const double gas_sum = ComputeSealedGasSumOfBlob(record, blob, direction);
    gas_ratios[blob] = gas_sum / record.sealed_gas_divisors[blob];
    gas_dot = gas_dot + (gas_sum * gas_ratios[blob]);
  }
  for (std::uint32_t equation_index = 0; equation_index < record.equation_count; ++equation_index) {
    const std::uint32_t cell_place = record.cell_equations[equation_index].cell_index.value;
    const grid::CellFacePieces pieces =
        grid::FindFacePieces(record.tables, record.cell_equations[equation_index].cell_index);
    double gas_term = 0.0;
    bool is_joined_to_gas = false;
    for (int piece = 0; piece < pieces.count; ++piece) {
      const std::uint32_t face_place = pieces.faces[piece].value;
      const CellConnection* connection = FindConnectionAt(record.connections, record.connection_count, face_place);
      if (connection == nullptr || record.blob_of_connection[face_place] == kNoBlob) {
        continue;
      }
      gas_term = gas_term + (connection->flow_per_pressure * gas_ratios[record.blob_of_connection[face_place]]);
      is_joined_to_gas = true;
    }
    if (is_joined_to_gas) {
      product[cell_place] = product[cell_place] - gas_term;
      if (!math::IsFinite(product[cell_place])) {
        return BuildCellFailure(PressureError::kNotFinite, product[cell_place], cell_place);
      }
    }
  }
  if (!math::IsFinite(gas_dot)) {
    return BuildFailure(PressureError::kNotFinite, gas_dot);
  }
  return gas_dot;
}

// For this file only: the end of the product q = A d once the local products and the terms of the material faces are in
// `product`: d . q_local, the rank-one term of each sealed gas blob, the response of each free solid push and the
// number d . q. The same steps for the solve in one piece and for the solve in batches, which forms the local products
// in its sweep.
std::expected<double, PressureFailure> FinishOperator(const SolveCall& call, const double* direction, double* product) {
  const EquationArrays& record = *call.record;
  const std::expected<double, PressureFailure> local_dot = ComputeDotOfCells(call, direction, product);
  if (!local_dot.has_value()) {
    return std::unexpected(local_dot.error());
  }
  double gas_dot = 0.0;
  if (record.sealed_gas_blob_count > 0) {
    const std::expected<double, PressureFailure> gas_terms = ApplySealedGasTerms(call, direction, product);
    if (!gas_terms.has_value()) {
      return std::unexpected(gas_terms.error());
    }
    gas_dot = *gas_terms;
  }
  if (const std::expected<void, PressureFailure> responses = ApplyFreeSolidResponses(call, product);
      !responses.has_value()) {
    return std::unexpected(responses.error());
  }
  const double dot = (*local_dot + ComputeDotOfSolids(call)) - gas_dot;
  if (!math::IsFinite(dot)) {
    return BuildFailure(PressureError::kNotFinite, dot);
  }
  return dot;
}

// For this file only: q = A d into `product` and the number d . q, once the arguments are checked.
std::expected<double, PressureFailure> ApplyOperator(const SolveCall& call, const double* direction, double* product) {
  const EquationArrays& record = *call.record;
  // Steps: 1 the push sums of the direction  2 q_local of every cell, gathered over the cell, then its material faces
  //   3 d . q_local  4 the rank-one term of every sealed gas blob  5 the response of every push added to its cell
  //   6 d . q = d . q_local + the solids' part - the blobs' part.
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
  if (const std::expected<void, PressureFailure> faces = ApplyMaterialFaceTerms(call, direction, product);
      !faces.has_value()) {
    return std::unexpected(faces.error());
  }
  return FinishOperator(call, direction, product);
}

// For this file only: the arguments of ApplyOperatorToDirection are not scratch of the buffers and not one array. With
// sealed gas blobs the operator keeps the ratio of each blob in solve vector 6, so neither array may be that vector.
std::expected<void, PressureFailure> CheckArraysOfOperator(
    const PressureEquations& equations,
    const PressureArrays& arrays,
    const double* direction,
    const double* product
) {
  const bool is_scratch = direction == arrays.block_partials.data() || product == arrays.block_partials.data()
      || direction == arrays.solve_vectors[kElementProductVector].data()
      || product == arrays.solve_vectors[kElementProductVector].data();
  const bool is_gas_scratch = equations.sealed_gas_blob_count > 0
      && (direction == arrays.solve_vectors[kRightSideVector].data()
          || product == arrays.solve_vectors[kRightSideVector].data());
  if (direction == nullptr || product == nullptr || direction == product || is_scratch || is_gas_scratch) {
    return BuildFailure(PressureError::kBadInput);
  }
  return {};
}

}  // namespace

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
          CheckArraysOfOperator(equations, ToPressureArrays(buffers), direction, product);
      !arrays_checked.has_value()) {
    return std::unexpected(arrays_checked.error());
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

// For this file only: what every launch of a call reads, from the equations and the buffers: the arrays, the free
// solids' arrays the build of the equations filled, the solve vectors and the scratch of the dot products. The settings
// and the correction's arrays are filled by the caller that needs them.
PressureSolveGpuCall BuildSolveGpuCall(const PressureEquations& equations, PressureArrays& arrays) {
  PressureSolveGpuCall call;
  call.arrays = *equations.arrays;
  call.solids = arrays.free_solids;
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
  // The sealed gas blobs' vectors, by blob: G_j in the blob sums of the buffers, h_j and the pressures of the blobs in
  // solve vector 6 (the operator and the correction never run at once, as on the CPU).
  const bool has_sealed_gas = equations.sealed_gas_blob_count > 0;
  call.gas_sums = has_sealed_gas ? arrays.sealed_gas_blob_sums.data() : nullptr;
  call.gas_ratios = has_sealed_gas ? arrays.solve_vectors[kRightSideVector].data() : nullptr;
  call.gas_pressures = has_sealed_gas ? arrays.solve_vectors[kRightSideVector].data() : nullptr;
  call.block_partials = arrays.block_partials.data();
  call.layer_values = arrays.group_totals.data();
  call.step_duration = equations.step_duration;
  call.has_surface_tension_term = equations.arrays->surface_tension_term_count > 0 ? 1U : 0U;
  call.block_count = equations.arrays->cell_block_count;
  call.cell_place_count = call.block_count * static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
  call.face_place_count = call.block_count * static_cast<std::uint32_t>(grid::kFacePlacesPerBlock);
  return call;
}

// For this file only: reads the progress record `record_buffer` (the loop's, or the check's free solid term's) from the
// GPU. The copy waits for the GPU, so it also reports an error of the work before it.
std::expected<ProgressRecord, PressureFailure> ReadRecord(const Buffer<ProgressRecord>& record_buffer) {
  ProgressRecord record;
  const std::expected<void, BufferError> read =
      ReadBuffer<ProgressRecord>(record_buffer, std::span<ProgressRecord>(&record, 1));
  if (const std::expected<void, PressureFailure> checked = CheckBufferCall(read, kProgressRecordBytes);
      !checked.has_value()) {
    return std::unexpected(checked.error());
  }
  return record;
}

// For this file only: reads the solve loop's progress record from the GPU.
std::expected<ProgressRecord, PressureFailure> ReadProgress(const PressureArrays& arrays) {
  return ReadRecord(arrays.progress_record);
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
// items. `launch_again(call, pass)` runs the stage of `pass` and returns whether its launches started.
template <typename LaunchAgain>
std::unexpected<PressureFailure> ResolveFailure(
    const Buffer<ProgressRecord>& record_buffer,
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
  const std::expected<void, PressureFailure> launched =
      launch_again(call, static_cast<std::uint32_t>(record.failure_key >> 56U));
  call.write_key = kNoFailureKey;
  if (!launched.has_value()) {
    return std::unexpected(launched.error());
  }
  const std::expected<ProgressRecord, PressureFailure> written = ReadRecord(record_buffer);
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
  PressureSolveGpuCall call = BuildSolveGpuCall(equations, arrays);
  // The term has its own record, never the solve loop's: the check runs inside a solve, and the loop's progress and
  // scalars (the iteration count, the norm of the right side) must come out of it as they went in. The launches of the
  // term read neither the scalars nor the loop's record.
  call.progress = arrays.free_solid_term_record.data();
  call.scalars = nullptr;
  // Steps: 1 the term's record starts a call  2 the pressure of every equation cell is finite  3 the outflow starts
  //   at 0  4 the push sums  5 the responses  6 settle.
  if (const std::expected<void, PressureFailure> started = CheckLaunch(ResetRecordOnGpu(call.progress));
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
  const std::expected<ProgressRecord, PressureFailure> record = ReadRecord(arrays.free_solid_term_record);
  if (!record.has_value()) {
    return std::unexpected(record.error());
  }
  if (record->end != SolveEnd::kFailed) {
    return {};
  }
  return ResolveFailure(
      arrays.free_solid_term_record,
      call,
      *record,
      [&launch_stages](const PressureSolveGpuCall& again, std::uint32_t) {
        return CheckLaunch(launch_stages(again));
      }
  );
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
  if (pressure == nullptr || outflow_rate == nullptr || pressure == outflow_rate || is_scratch) {
    return BuildFailure(PressureError::kBadInput);
  }
  // Blocking-material faces and sealed gas blobs are accepted: the free solids' outflow term reads the pushes and the
  // pressure only.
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

// For this file only: the true error of the pressure p (solve vector 0) into the error vector (m3/s), from the product
// q = A p that solve vector 4 holds: error = right side - q, with the share of each kSealed blob's incompatible volume
// rate taken out, so the error of a sealed blob sums to 0 and its equations have a solution. Every other cell place is
// 0.
std::expected<void, PressureFailure> ApplyTrueErrorOfProduct(const SolveState& state) {
  const EquationArrays& record = *state.call.record;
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

// For this file only: the true error of the pressure p, ApplyTrueErrorOfProduct after the operator is applied to p
// (solve vector 4 holds q).
std::expected<void, PressureFailure> ApplyTrueError(const SolveState& state) {
  const std::expected<double, PressureFailure> applied = ApplyOperator(state.call, state.pressure, state.product);
  if (!applied.has_value()) {
    return std::unexpected(applied.error());
  }
  return ApplyTrueErrorOfProduct(state);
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

// For this file only: the velocity after pressure of the connection `connection` (m/s along +axis) from `pressure` and
// its velocity before pressure `velocity_in`: the closed form of step 21, with the far end of a connection to a sealed
// gas blob at the blob's pressure (`gas_pressures`, by blob) plus the connection's offset.
PieceValue ComputeCorrectedVelocityOfFace(
    const EquationArrays& record,
    const double* pressure,
    const CellConnection& connection,
    double velocity_in,
    const double* gas_pressures
) {
  const std::uint32_t face_place = connection.face_piece_index.value;
  const std::uint32_t gas_blob = record.sealed_gas_blob_count > 0 ? record.blob_of_connection[face_place] : kNoBlob;
  if (gas_blob == kNoBlob) {
    return ComputeCorrectedVelocityOfConnection(record, pressure, connection, velocity_in);
  }
  return ComputeCorrectedVelocityOfBlobConnection(record, pressure, connection, velocity_in, gas_pressures[gas_blob]);
}

// For this file only: copies p to the pressure output and writes the velocity after pressure (design step 21): the
// closed form at each connection, the velocity before pressure at every other face piece. At a connection to a sealed
// gas blob the far end is at the blob's pressure (ComputeSealedGasPressureOfBlob, kept in solve vector 6) plus the
// connection's offset.
std::expected<void, PressureFailure> ApplyCorrection(const SolveState& state, const SolvedArrays& outputs) {
  const PressureEquations& equations = *state.call.equations;
  const EquationArrays& record = *state.call.record;
  double* pressure_output = outputs.pressure->data();
  for (std::size_t place = 0; place < state.call.cell_place_count; ++place) {
    pressure_output[place] = state.pressure[place];
  }
  double* gas_pressures = state.call.arrays->solve_vectors[kRightSideVector].data();
  for (std::uint32_t blob = 0; blob < record.sealed_gas_blob_count; ++blob) {
    gas_pressures[blob] = ComputeSealedGasPressureOfBlob(record, blob, state.pressure);
    if (!math::IsFinite(gas_pressures[blob])) {
      const std::uint32_t first_cell_place = record.sealed_gas_blobs[blob].first_cell_index.value;
      return BuildCellFailure(PressureError::kNotFinite, gas_pressures[blob], first_cell_place);
    }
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
        ComputeCorrectedVelocityOfFace(record, state.pressure, connection, velocity_before[face_place], gas_pressures);
    if (corrected.error != PressureError::kNone) {
      return std::unexpected(ToConnectionItemFailure(corrected.error, corrected.magnitude, face_place));
    }
    velocity_after[face_place] = corrected.value;
  }
  return {};
}

// For this file only: writes the velocity after pressure of every blocking-material face and the pressure of every
// sealed gas blob from the accepted pressure (design step 21, C2): ComputeMaterialVelocityOfFace and
// ComputeSealedGasPressureOfBlob of the pressure output, in input order. Reads the pressure and nothing a solver keeps.
// Called only after the check accepted, so a failed solve leaves both spans as they were.
std::expected<void, PressureFailure> ApplyCoupledOutputs(const SolveState& state, const SolvedArrays& outputs) {
  const EquationArrays& record = *state.call.record;
  const double* accepted_pressure = outputs.pressure->data();
  for (std::uint32_t face = 0; face < record.material_face_count; ++face) {
    const double face_velocity = ComputeMaterialVelocityOfFace(record, face, accepted_pressure);
    if (!math::IsFinite(face_velocity)) {
      return BuildFailure(PressureError::kNotFinite, face_velocity);
    }
    outputs.blocking_material_velocity_after_pressure[face] = face_velocity;
  }
  for (std::uint32_t blob = 0; blob < record.sealed_gas_blob_count; ++blob) {
    const double gas_pressure = ComputeSealedGasPressureOfBlob(record, blob, accepted_pressure);
    if (!math::IsFinite(gas_pressure)) {
      return BuildCellFailure(
          PressureError::kNotFinite,
          gas_pressure,
          record.sealed_gas_blobs[blob].first_cell_index.value
      );
    }
    outputs.sealed_gas_pressure[blob] = gas_pressure;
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
  // z has each kSealed blob's mean removed already, so rz is the plain dot product. The split form of design step 19,
  // error . z_raw - sum of m_b E_b over the blobs, equals it in exact arithmetic but not in rounding. The CPU form in
  // batches holds z whole and takes this plain dot, so it gives the bytes of this one. A GPU form in batches does
  // not hold z whole, and needs the split form (see the note on the solve in batches), which differs from this plain
  // dot by bytes unless this form changes to the split form too.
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
  const bool is_coupling_sized =
      outputs.blocking_material_velocity_after_pressure.size() == equations.blocking_material_face_count
      && outputs.sealed_gas_pressure.size() == equations.sealed_gas_blob_count;
  const bool is_max_rate_valid =
      math::IsFinite(settings.max_volume_error_rate) && settings.max_volume_error_rate >= 0.0;
  const bool is_jump_fraction_valid =
      math::IsFinite(settings.jump_error_fraction) && settings.jump_error_fraction >= 0.0;
  const bool is_count_valid = settings.max_iterations >= 0 && settings.iterations_per_progress_read >= 1;
  if (is_output_aliased || !is_coupling_sized || !is_max_rate_valid || !is_jump_fraction_valid || !is_count_valid) {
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
      ComputeIsProgressReadDue(iteration_count, last_read_iteration, settings.iterations_per_progress_read);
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
    case kPassMaterialFaceTerms:
    case kPassSealedGasTerms:
    case kPassPushResponses:
      return ApplyOperatorOnGpu(stage);
    case kPassSealedGasPressures:
      return ApplySealedGasPressuresOnGpu(stage);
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
std::expected<void, PressureFailure> ApplyStartOnGpu(PressureSolveGpuCall& call, const PressureArrays& arrays) {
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
    return ResolveFailure(
        arrays.progress_record,
        call,
        *record,
        [](const PressureSolveGpuCall& again, std::uint32_t pass) {
          return CheckLaunch(LaunchStageOfPass(again, pass, true));
        }
    );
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

// For this file only: one iteration on the GPU: z from the ladder's pass, rz, the direction, q and dq, the step. It
// makes no read. Every launch returns at once once the solve has ended, the ladder's too (it settles a failure of its
// own into the progress record, and the CPU half reads it at its next progress read). The failures returned here are
// those of a call that cannot run (a scratch array too short) and of a launch that did not start.
std::expected<void, PressureFailure>
ApplyIterationOnGpu(PressureSolveGpuCall& call, const PressureEquations& equations, PressureBuffers& buffers) {
  if (const std::expected<void, PressureFailure> ladder =
          ApplyPressureLadderInSolve(equations, call.error, call.correction, call.progress, buffers);
      !ladder.has_value()) {
    return ladder;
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
// GPU. A failure to read is returned in its place.
PressureFailure BuildNotConvergedFailureOnGpu(
    const PressureEquations& equations,
    const SolveSettings& settings,
    const PressureArrays& arrays,
    const PressureSolveGpuCall& call
) {
  const std::expected<std::vector<CellEquation>, PressureFailure> host_equations =
      ReadEquationsOfCalls(equations, arrays);
  if (!host_equations.has_value()) {
    return host_equations.error();
  }
  std::vector<double> kept_error(call.cell_place_count, 0.0);
  const std::expected<void, BufferError> read =
      ReadBuffer<double>(arrays.solve_vectors[kErrorVector], std::span<double>(kept_error));
  if (const std::expected<void, PressureFailure> checked = CheckBufferCall(read, kept_error.size() * sizeof(double));
      !checked.has_value()) {
    return checked.error();
  }
  RunningErrorTest test;
  for (const CellEquation& equation : *host_equations) {
    const double rate = ComputeAbsoluteVolumeError(kept_error[equation.cell_index.value]) / equation.filled_volume;
    if (test.worst_cell_index.value == grid::kNoIndex || rate > test.max_volume_error_rate) {
      test.max_volume_error_rate = rate;
      test.worst_cell_index = equation.cell_index;
    }
  }
  return {
      .error = PressureError::kNotConverged,
      .cell_index = test.worst_cell_index,
      .magnitude = test.max_volume_error_rate,
      .limit = settings.max_volume_error_rate,
  };
}

// For this file only: what the loop of SolveByPasses needs of the GPU: the launches and the reads of one solve. The
// start (the ladder, the lists by blob, the start pressure and the true error) has run. Every function that can fail
// returns the failure of the solve.
class GpuSolveLaunches {
 public:
  GpuSolveLaunches(
      PressureSolveGpuCall& call,
      const PressureEquations& equations,
      const SolveSettings& settings,
      const SolvedArrays& outputs,
      PressureBuffers& buffers
  )
      : call_(call), equations_(equations), settings_(settings), outputs_(outputs), buffers_(buffers) {
  }

  // The loop's one read: the progress record.
  std::expected<ProgressRecord, PressureFailure> ReadProgress() {
    return ReadRecord(ToPressureArrays(buffers_).progress_record);
  }

  // Starts `pass_count` passes, each the test of the running error and one iteration. No read.
  std::expected<void, PressureFailure> ApplyPasses(std::uint32_t pass_count) {
    for (std::uint32_t pass = 0; pass < pass_count; ++pass) {
      if (const std::expected<void, PressureFailure> tested = ApplyTestOnGpu(call_); !tested.has_value()) {
        return tested;
      }
      if (const std::expected<void, PressureFailure> iterated = ApplyIterationOnGpu(call_, equations_, buffers_);
          !iterated.has_value()) {
        return iterated;
      }
    }
    return {};
  }

  // Starts the one iteration that follows a restart. No read.
  std::expected<void, PressureFailure> ApplyOneIteration() {
    return ApplyIterationOnGpu(call_, equations_, buffers_);
  }

  // The failure of a record that ended in kFailed. A scalar step wrote it; for an item the stage of its pass runs again
  // with the key, the ladder's whole pass included (pass kPassLadder).
  PressureFailure FindFailure(const ProgressRecord& record, FailureStage stage) {
    const bool is_start = stage == FailureStage::kStart;
    return ResolveFailure(
               ToPressureArrays(buffers_).progress_record,
               call_,
               record,
               [&](const PressureSolveGpuCall& again, std::uint32_t pass) {
                 if (pass == kPassLadder) {
                   return ApplyPressureLadderOnFailureKey(
                       equations_,
                       again.error,
                       again.correction,
                       again.progress,
                       ToLadderFailureKeyOfSettled(again.write_key),
                       buffers_
                   );
                 }
                 return CheckLaunch(LaunchStageOfPass(again, pass, is_start));
               }
    ).error();
  }

  PressureFailure BuildNotConvergedFailure() {
    return BuildNotConvergedFailureOnGpu(equations_, settings_, ToPressureArrays(buffers_), call_);
  }

  // The kept error is within the limits: corrects the velocity and checks it, as the CPU half's ApplyCheckAndRestart.
  // `ended` is the record that showed the stop rule met. Accepted: the report is in `result`. A cell above its limit:
  // the solve restarts from the true error with no rz before; the outcome holds the record after the restart.
  std::expected<CheckAndRestartResult, PressureFailure> ApplyCheckAndRestart(
      const ProgressRecord& ended,
      SolveResult& result,
      std::optional<PressureFailure>& last_check_failure
  ) {
    PressureArrays& arrays = ToPressureArrays(buffers_);
    // The solve ended at the stop rule; the record runs again for the stages of the correction.
    ProgressRecord running = ended;
    running.end = SolveEnd::kRunning;
    if (const std::expected<void, PressureFailure> written = WriteProgress(arrays, running); !written.has_value()) {
      return std::unexpected(written.error());
    }
    call_.pressure_output = outputs_.pressure->data();
    call_.velocity_before_pressure = equations_.velocity_before_pressure->data();
    call_.velocity_after_pressure = outputs_.velocity_after_pressure->data();
    if (const std::expected<void, PressureFailure> corrected = CheckLaunch(FindFirstFailedLaunch({
            CopyValuesOnGpu(call_, call_.pressure, call_.cell_place_count, call_.pressure_output),
            CopyValuesOnGpu(
                call_,
                call_.velocity_before_pressure,
                call_.face_place_count,
                call_.velocity_after_pressure
            ),
            ApplySealedGasPressuresOnGpu(call_),
            ApplyCorrectionsOnGpu(call_),
            SettleOnGpu(call_),
        }));
        !corrected.has_value()) {
      return std::unexpected(corrected.error());
    }
    const std::expected<ProgressRecord, PressureFailure> after = ReadRecord(arrays.progress_record);
    if (!after.has_value()) {
      return std::unexpected(after.error());
    }
    if (after->end == SolveEnd::kFailed) {
      return std::unexpected(FindFailure(*after, FailureStage::kStart));
    }
    // The check overwrites solve vectors 2 to 6, the search direction among them: free here, since an accepted check
    // ends the loop and a failed one restarts with no rz before. Its free solid term has a record of its own, so the
    // loop's record and scalars are as they were.
    const std::expected<FlowImbalanceReport, PressureFailure> report =
        CheckFlowImbalance(equations_, *outputs_.pressure, *outputs_.velocity_after_pressure, settings_, buffers_);
    if (report.has_value()) {
      result.report = *report;
      return CheckAndRestartResult{.is_accepted = true, .restarted_record = *after};
    }
    if (report.error().error != PressureError::kNotConverged) {
      return std::unexpected(report.error());
    }
    last_check_failure = report.error();
    // The check may have used the scratch that the ladder's lists by blob live in: list them again, then restart.
    if (const std::expected<void, PressureFailure> listed = BuildBlobListsOfLadderPasses(equations_, buffers_);
        !listed.has_value()) {
      return std::unexpected(listed.error());
    }
    if (const std::expected<void, PressureFailure> restarted = CheckLaunch(FindFirstFailedLaunch({
            ClearRzBeforeOnGpu(call_),
            ApplyTrueErrorStages(call_),
        }));
        !restarted.has_value()) {
      return std::unexpected(restarted.error());
    }
    const std::expected<ProgressRecord, PressureFailure> restarted_record = ReadRecord(arrays.progress_record);
    if (!restarted_record.has_value()) {
      return std::unexpected(restarted_record.error());
    }
    if (restarted_record->end == SolveEnd::kFailed) {
      return std::unexpected(FindFailure(*restarted_record, FailureStage::kStart));
    }
    return CheckAndRestartResult{.is_accepted = false, .restarted_record = *restarted_record};
  }

 private:
  PressureSolveGpuCall& call_;
  const PressureEquations& equations_;
  const SolveSettings& settings_;
  const SolvedArrays& outputs_;
  PressureBuffers& buffers_;
};

// For this file only: the outputs of an accepted solve on the GPU, as ApplyCoupledOutputs writes them on the CPU: the
// velocity after the pressure of each blocking-material face, then the pressure of each sealed gas blob, recovered from
// the accepted pressure (solve vector 0) and read back to the spans of `outputs`. A material velocity that is not
// finite fails kNotFinite first (the lowest face, as on the CPU), then a blob whose pressure is not finite fails at its
// first cell (the lowest blob). Nothing is written to a span when a failure is returned.
std::expected<void, PressureFailure> ApplyCoupledOutputsOnGpu(
    PressureSolveGpuCall& call,
    const PressureEquations& equations,
    const SolvedArrays& outputs,
    PressureBuffers& buffers
) {
  const std::uint32_t face_count = equations.blocking_material_face_count;
  const std::uint32_t blob_count = equations.sealed_gas_blob_count;
  if (face_count == 0 && blob_count == 0) {
    return {};
  }
  PressureArrays& arrays = ToPressureArrays(buffers);
  // Steps: 1 a fresh record  2 the velocities of the faces, read back and checked  3 the pressures of the blobs, read
  //   back.
  if (const std::expected<void, PressureFailure> started = CheckLaunch(ResetRecordOnGpu(call.progress));
      !started.has_value()) {
    return started;
  }
  std::vector<double> material_velocities(face_count, 0.0);
  if (face_count > 0) {
    double* device_velocities = arrays.blocking_material_ladder_pair_weights.data();
    if (const std::expected<void, PressureFailure> launched =
            CheckLaunch(ApplyMaterialVelocitiesOnGpu(call, device_velocities));
        !launched.has_value()) {
      return launched;
    }
    const std::expected<void, BufferError> read =
        ReadBuffer<double>(arrays.blocking_material_ladder_pair_weights, 0, std::span<double>(material_velocities));
    if (const std::expected<void, PressureFailure> checked =
            CheckBufferCall(read, material_velocities.size() * sizeof(double));
        !checked.has_value()) {
      return checked;
    }
    for (const double velocity : material_velocities) {
      if (!math::IsFinite(velocity)) {
        return BuildFailure(PressureError::kNotFinite, velocity);
      }
    }
  }
  std::vector<double> gas_pressures(blob_count, 0.0);
  if (blob_count > 0) {
    if (const std::expected<void, PressureFailure> launched =
            CheckLaunch(FindFirstFailedLaunch({ApplySealedGasPressuresOnGpu(call), SettleOnGpu(call)}));
        !launched.has_value()) {
      return launched;
    }
    const std::expected<ProgressRecord, PressureFailure> progress = ReadProgress(arrays);
    if (!progress.has_value()) {
      return std::unexpected(progress.error());
    }
    if (progress->end == SolveEnd::kFailed) {
      return ResolveFailure(
          arrays.progress_record,
          call,
          *progress,
          [](const PressureSolveGpuCall& again, std::uint32_t) {
            return CheckLaunch(ApplySealedGasPressuresOnGpu(again));
          }
      );
    }
    const std::expected<void, BufferError> read =
        ReadBuffer<double>(arrays.solve_vectors[kRightSideVector], 0, std::span<double>(gas_pressures));
    if (const std::expected<void, PressureFailure> checked =
            CheckBufferCall(read, gas_pressures.size() * sizeof(double));
        !checked.has_value()) {
      return checked;
    }
  }
  for (std::uint32_t face = 0; face < face_count; ++face) {
    outputs.blocking_material_velocity_after_pressure[face] = material_velocities[face];
  }
  for (std::uint32_t blob = 0; blob < blob_count; ++blob) {
    outputs.sealed_gas_pressure[blob] = gas_pressures[blob];
  }
  return {};
}

// For this file only: the solve after its inputs are checked, on the GPU: the loop of design steps 19 and 21 with the
// scalars on the GPU. Steps: 1 the ladder, its lists by blob, the start  2 the loop (SolveByPasses): the passes up to
// the next progress read, then the record: cancel, or the end of the solve: failure, iteration limit, or the stop rule
// met, where the velocity is corrected and checked and the solve restarts from the true error when the check fails
// 3 the blobs' offsets.
// The reads of the CPU, and that it makes none between two progress reads, are listed in pressure/pressure_solve.h.
std::expected<SolveResult, PressureFailure> SolveCheckedOnGpu(
    const PressureEquations& equations,
    const SolveSettings& settings,
    const std::atomic<bool>* cancel_requested,
    const SolvedArrays& outputs,
    PressureBuffers& buffers
) {
  PressureArrays& arrays = ToPressureArrays(buffers);
  PressureSolveGpuCall call = BuildSolveGpuCall(equations, arrays);
  call.max_volume_error_rate = settings.max_volume_error_rate;
  call.jump_error_fraction = settings.jump_error_fraction;
  call.max_iterations = static_cast<std::uint32_t>(settings.max_iterations);
  const std::expected<int, PressureFailure> rung_count = BuildPressureLadder(equations, nullptr, buffers);
  if (!rung_count.has_value()) {
    return std::unexpected(rung_count.error());
  }
  if (const std::expected<void, PressureFailure> listed = BuildBlobListsOfLadderPasses(equations, buffers);
      !listed.has_value()) {
    return std::unexpected(listed.error());
  }
  // The ladder's build used the scratch that the connections of each sealed gas blob are listed in: list them again.
  if (const std::expected<void, PressureFailure> gas_listed = BuildBlobConnectionListsOfEquations(equations, buffers);
      !gas_listed.has_value()) {
    return std::unexpected(gas_listed.error());
  }
  if (const std::expected<void, PressureFailure> started = ApplyStartOnGpu(call, arrays); !started.has_value()) {
    return std::unexpected(started.error());
  }
  SolveResult result;
  result.ladder_rung_count = *rung_count;
  result.blobs_without_direct_solve = arrays.built_ladder.blobs_without_direct_solve;
  GpuSolveLaunches launches(call, equations, settings, outputs, buffers);
  if (const std::expected<void, PressureFailure> ran = SolveByPasses(launches, settings, cancel_requested, result);
      !ran.has_value()) {
    return std::unexpected(ran.error());
  }
  // Step 3: the material velocities and gas pressures of the accepted pressure, then each kSealed blob's mean pressure
  // goes back to its carried mean, and the blobs get their offset.
  if (const std::expected<void, PressureFailure> coupled = ApplyCoupledOutputsOnGpu(call, equations, outputs, buffers);
      !coupled.has_value()) {
    return std::unexpected(coupled.error());
  }
  if (const std::expected<void, PressureFailure> offset = ApplyPressureOffset(equations, *outputs.pressure, buffers);
      !offset.has_value()) {
    return std::unexpected(offset.error());
  }
  result.blobs = equations.blobs;
  return result;
}

#endif  // defined(FLUIDITY_HAS_GPU)

// For this file only: what follows an accepted check: the material velocities and the gas pressures recovered from the
// accepted pressure (ApplyCoupledOutputs), then each kSealed blob's mean pressure goes back to its carried mean, and
// the blobs get their offset (ApplyPressureOffset).
std::expected<void, PressureFailure> ApplyAcceptedPressure(const SolveState& state, const SolvedArrays& outputs) {
  if (const std::expected<void, PressureFailure> coupled = ApplyCoupledOutputs(state, outputs); !coupled.has_value()) {
    return coupled;
  }
  return ApplyPressureOffset(*state.call.equations, *outputs.pressure, *state.buffers);
}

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
  //   iteration  3 the material velocities and gas pressures of the accepted pressure, then the blobs' offsets.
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
      ++result.restart_count;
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
  // Step 3: the outputs that the accepted pressure gives.
  if (const std::expected<void, PressureFailure> finished = ApplyAcceptedPressure(state, outputs);
      !finished.has_value()) {
    return std::unexpected(finished.error());
  }
  result.blobs = equations.blobs;
  return result;
}

// ---- The solve in batches (design 5 F, the CPU form) ----
//
// The buffers are in the batched layout: the solve runs the iteration of SolveChecked with the stages that visit the
// equations, connections and cell blocks inside sweeps, and the sums, the free solids, the sealed gas blobs and the
// per-block partials on the processor between the sweeps, with the same functions as the solve in one piece, so the
// two give the same bytes when the direct-solve room is the same. A sweep loads every batch once, in order
// (LoadSolveBatch, the cancel flag read before every load) and runs every batch, keeping the smallest failure key, so
// the failure is the one the solve in one piece finds first.
//
// Per iteration, from the second on (the first has no step to take): sweep A takes the step of the iteration before (p
// += step d, error -= step q), sweep B is the weighted Jacobi pass down of the ladder at rung 0, the whole rungs from
// 1 up run on the processor, sweep C is the pass up, then the correction z, rz and the direction d are formed on the
// processor, and sweep D forms q_local = A_local d. After it, on the processor, come d . q_local, the push sums of the
// free solids, the blob sums, the responses of the pushes and the rank-one terms of the blobs, which make q whole
// before the next step is taken. A and B are one sweep when the equations hold no kSealed blob: the batch then takes
// the step for the equations of its loaded piece (its range and its border) into the vector of z, which is free until
// the pass up has made z again, so that the equations around the range are not read half updated, and runs the pass
// down from that vector; the error and z then swap their vectors. Then an iteration takes 3 sweeps, else 4: the error
// total of a sealed blob needs the whole error of sweep A. The step of the last iteration is taken by the sweep that
// comes before the test of the running error, so the test, and the check after it, read the error and the pressure of
// the iteration they follow. In sweeps: the ladder build 5, the start 1 (the product of p and the diagonals of rung 0),
// each iteration 3 or 4 (the first 3), the last step 1, the candidate velocity of a check 1 and, after the check, the
// write of the outputs 1; the check, CheckFlowImbalance in the batched layout, is 1 sweep of its own (pressure/
// solve_pieces_cpu.cc), so a check that fails costs 3 (its candidate velocity, the check and the true error of the
// restart), and the count of an iteration stays 3 or 4.
//
// What this CPU form computes on the whole arrays (the batched layout's arrays are CPU memory already, so streaming
// them through the loaded piece would only copy memory to itself; the copy report counts loads only): every array it
// reads or writes, which the batch addresses by its range and the blocks of its loaded piece.
// What a GPU form must stream through the loaded piece: the equations and their connections, rung 0 of the ladder, the
// solve vectors (p, error, z, d, q), the candidate velocity and the material faces' velocity. What stays whole on the
// processor in a GPU form too: rungs 1 and up with their factors, the lists of the blobs, material faces and free
// solids, the block partials and the per-group totals. A GPU form must also take the push sums and blob sums by block
// partials in its sweep D, and give the candidate velocity and the scratch of its own, not use a streamed array as
// whole-grid scratch. And a GPU form needs rz in the split form: d needs rz before sweep D and z is not whole there,
// so sweep C takes the partials of error . z_raw and the sum of m_b E_b is taken off (design step 19). That is a
// different arithmetic from the plain dot of the one-piece form and of this CPU form, so the GPU form in batches
// differs from the one-piece form by bytes unless the one-piece form changes to the split form too.
// The candidate velocity, the velocity after pressure at every face piece that the check reads, is kept as the bits of
// doubles in connection_pairs (two words for each face place, so it holds one double for each), and the outputs of the
// caller are written only by the last sweep, after the check passed.

// For this file only: the cell places and the face places of one cell block.
constexpr auto kCellPlacesOfBlock = static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
constexpr auto kFacePlacesOfBlock = static_cast<std::uint32_t>(grid::kFacePlacesPerBlock);

// For this file only: the state of one solve in batches beside the SolveState: the cut, the cancel flag, the pass of
// the ladder and the candidate velocity. The fused sweep swaps the error and correction pointers of the SolveState.
struct BatchedSolve {
  SolveState state;
  SolveBatches* batches = nullptr;
  const std::atomic<bool>* cancel_requested = nullptr;
  LadderPass pass;
  double* candidate_velocity = nullptr;  // m/s, one for each face place: the velocity after pressure of the candidate.
  bool has_sealed_blob = false;  // The equations hold a kSealed blob.
  bool is_fused = false;  // Sweeps A and B are one sweep: the equations hold no kSealed blob.
  // The step of the last iteration, which the next sweep takes: p += step d, error -= step q.
  bool is_step_pending = false;
  double pending_step_length = 0;  // No unit, rz / dq.
};

// For this file only: offers `offer` to the smallest failure of a sweep.
void OfferToSweep(const OfferedFailure& offer, OfferedFailure& smallest) {
  if (offer.failure_key < smallest.failure_key) {
    smallest = offer;
  }
}

// For this file only: the first equation of cell block `block`, or the equation count for the block past the last.
std::uint32_t FindFirstEquationOfBlock(const PressureArrays& arrays, std::uint32_t block) {
  const EquationArrays& record = arrays.equation_arrays;
  return block < record.cell_block_count ? arrays.first_equation_of_block.data()[block] : record.equation_count;
}

// For this file only: one sweep over the batches. Loads every batch once, in order (the cancel flag of the solve is
// read before each load when `is_cancellable`), and calls `visit_batch(items, loaded_blocks)` for it: its items and the
// blocks of its loaded piece, ascending, which returns the failure of the batch with its key, or none. Every batch
// runs, and the failure with the smallest key is returned after the last. A failed load (a cancel) is returned at once.
template <typename VisitBatch>
std::expected<void, PressureFailure>
ApplySweepOfSolve(const BatchedSolve& run, bool is_cancellable, VisitBatch visit_batch) {
  SolveBatches& batches = *run.batches;
  const std::atomic<bool>* cancel_requested = is_cancellable ? run.cancel_requested : nullptr;
  OfferedFailure smallest;
  for (std::uint32_t batch = 0; batch < batches.batch_count(); ++batch) {
    if (const std::expected<void, PressureFailure> loaded = LoadSolveBatch(cancel_requested, batch, batches);
        !loaded.has_value()) {
      return loaded;
    }
    const BatchItems items = FindBatchItemsOfRange(run.pass, batches.range(batch));
    OfferToSweep(visit_batch(items, batches.loaded_piece().block_in_whole_grid()), smallest);
  }
  if (smallest.failure_key != kNoFailureKey) {
    return std::unexpected(smallest.failure);
  }
  return {};
}

// For this file only: the local product q_local = A_local d of the equations of one batch: ApplyLocalProductAt of each
// equation of the batch, then the term of each blocking-material face at the ends that lie in the batch, faces in input
// order, then the check that the product of each equation of the batch is finite when the equations hold faces.
// Offers the lowest failing equation of the first stage that fails (pass kPassOperatorCells, then
// kPassMaterialFaceTerms, the cell place).
OfferedFailure
ApplyOperatorOfBatch(const SolveCall& call, const double* direction, double* product, const BatchItems& items) {
  const EquationArrays& record = *call.record;
  OfferedFailure smallest;
  for (std::uint32_t equation_index = items.first_equation; equation_index < items.end_equation; ++equation_index) {
    const OfferedFailure offer = ApplyLocalProductAt(record, direction, equation_index, product);
    if (offer.failure_key != kNoFailureKey) {
      smallest = offer;
      break;
    }
  }
  const auto is_in_batch = [&items](std::uint32_t equation_index) {
    return equation_index >= items.first_equation && equation_index < items.end_equation;
  };
  for (std::uint32_t face = 0; face < record.material_face_count; ++face) {
    const std::uint32_t low = record.material_face_end_low[face];
    const std::uint32_t high = record.material_face_end_high[face];
    const double weight = record.material_face_coefficients[face].flow_per_pressure;
    const double direction_low = low == kNoEquation ? 0.0 : direction[record.cell_equations[low].cell_index.value];
    const double direction_high = high == kNoEquation ? 0.0 : direction[record.cell_equations[high].cell_index.value];
    if (low != kNoEquation && is_in_batch(low)) {
      const std::uint32_t cell_place = record.cell_equations[low].cell_index.value;
      product[cell_place] = product[cell_place] + (weight * (direction_low - direction_high));
    }
    if (high != kNoEquation && is_in_batch(high)) {
      const std::uint32_t cell_place = record.cell_equations[high].cell_index.value;
      product[cell_place] = product[cell_place] + (weight * (direction_high - direction_low));
    }
  }
  if (record.material_face_count == 0) {
    return smallest;
  }
  for (std::uint32_t equation_index = items.first_equation; equation_index < items.end_equation; ++equation_index) {
    const std::uint32_t cell_place = record.cell_equations[equation_index].cell_index.value;
    if (!math::IsFinite(product[cell_place])) {
      OfferToSweep(
          {
              .failure_key = ToSolveFailureKey(kPassMaterialFaceTerms, cell_place),
              .failure = ToEquationItemFailure(PressureError::kNotFinite, product[cell_place], cell_place),
          },
          smallest
      );
      break;
    }
  }
  return smallest;
}

// For this file only: q = A d into `product` and the number d . q (ApplyOperator) with the local products of the cells
// formed in one sweep. The push sums of the free solids come before it, and d . q_local, the sealed gas blobs, the
// responses of the pushes and the dot after it, all on the processor. With `is_diagonal_wanted` the sweep also writes
// the diagonals of rung 0 of the ladder, which do not depend on the direction.
std::expected<double, PressureFailure>
ApplyOperatorInBatches(const BatchedSolve& run, const double* direction, double* product, bool is_diagonal_wanted) {
  const SolveCall& call = run.state.call;
  if (const std::expected<void, PressureFailure> sums = ApplyFreeSolidPushSums(call, direction); !sums.has_value()) {
    return std::unexpected(sums.error());
  }
  ApplyFillOfCells(call, product, 0.0);
  if (const std::expected<void, PressureFailure> swept = ApplySweepOfSolve(
          run,
          true,
          [&](const BatchItems& items, std::span<const grid::CellBlockIndex> loaded_blocks) {
            if (is_diagonal_wanted) {
              ApplyLadderDiagonalsOfBatch(run.pass, items, loaded_blocks);
            }
            return ApplyOperatorOfBatch(call, direction, product, items);
          }
      );
      !swept.has_value()) {
    return std::unexpected(swept.error());
  }
  return FinishOperator(call, direction, product);
}

// For this file only: the true error of the pressure p in the error vector, as ApplyTrueError, with the product formed
// in one sweep.
std::expected<void, PressureFailure> ApplyTrueErrorInBatches(const BatchedSolve& run, bool is_diagonal_wanted) {
  const SolveState& state = run.state;
  const std::expected<double, PressureFailure> applied =
      ApplyOperatorInBatches(run, state.pressure, state.product, is_diagonal_wanted);
  if (!applied.has_value()) {
    return std::unexpected(applied.error());
  }
  return ApplyTrueErrorOfProduct(state);
}

// For this file only: the step of the iteration before, taken in its own sweep A only when the equations hold a kSealed
// blob or the test callback ApplyOnIterationDone is set (otherwise A is fused with B): p += step d and error -= step q
// for each equation of the batch, ApplyStepAt of each. Every value is written by the batch that holds its equation.
std::expected<void, PressureFailure> ApplyStepSweep(const BatchedSolve& run) {
  const SolveState& state = run.state;
  const EquationArrays& record = *state.call.record;
  const double step_length = run.pending_step_length;
  return ApplySweepOfSolve(
      run,
      true,
      [&](const BatchItems& items, std::span<const grid::CellBlockIndex> /*loaded_blocks*/) {
        for (std::uint32_t equation_index = items.first_equation; equation_index < items.end_equation;
             ++equation_index) {
          ApplyStepAt(record, step_length, state.direction, state.product, equation_index, state.pressure, state.error);
        }
        return OfferedFailure{};
      }
  );
}

// For this file only: sweep B, the weighted Jacobi pass down of the ladder at rung 0, on the error `error` (m3/s): the
// errors of the coarse cells of rung 1 are zeroed first, and with a kSealed blob the shares of the blobs are formed
// from `error` on the processor. Fails: the failure of the shares.
std::expected<void, PressureFailure> ApplyDownSweep(const BatchedSolve& run, const double* error) {
  ApplyLadderZeroCoarseErrors(run.pass);
  if (run.has_sealed_blob) {
    if (const std::expected<void, PressureFailure> shares = ApplyLadderSharesOfSealedBlobs(run.pass, error);
        !shares.has_value()) {
      return shares;
    }
  }
  return ApplySweepOfSolve(
      run,
      true,
      [&](const BatchItems& items, std::span<const grid::CellBlockIndex> loaded_blocks) {
        ApplyLadderDownOfBatch(run.pass, error, items, loaded_blocks);
        return OfferedFailure{};
      }
  );
}

// For this file only: sweeps A and B as one sweep, for equations with no kSealed blob. The batch takes the step for
// every equation of its loaded piece into the vector of z, which no stage reads between the last direction and the next
// pass (the same ApplyStepAt expression for the error, so the same bits however many batches write a value), takes p +=
// step d for the equations of its range, and runs the pass down from that vector. Then it is the error, and the vector
// of the error it replaced is the vector of z.
std::expected<void, PressureFailure> ApplyStepAndDownSweep(BatchedSolve& run) {
  const SolveState& state = run.state;
  const PressureArrays& arrays = *state.call.arrays;
  const EquationArrays& record = *state.call.record;
  const double step_length = run.pending_step_length;
  const double* error = state.error;
  double* spare_error = state.correction;
  ApplyLadderZeroCoarseErrors(run.pass);
  const std::expected<void, PressureFailure> swept =
      ApplySweepOfSolve(run, true, [&](const BatchItems& items, std::span<const grid::CellBlockIndex> loaded_blocks) {
        for (const grid::CellBlockIndex block : loaded_blocks) {
          const std::uint32_t end_equation = FindFirstEquationOfBlock(arrays, block.value + 1);
          for (std::uint32_t equation_index = FindFirstEquationOfBlock(arrays, block.value);
               equation_index < end_equation;
               ++equation_index) {
            const std::uint32_t cell_place = record.cell_equations[equation_index].cell_index.value;
            spare_error[cell_place] = error[cell_place] - (step_length * state.product[cell_place]);
          }
        }
        for (std::uint32_t equation_index = items.first_equation; equation_index < items.end_equation;
             ++equation_index) {
          const std::uint32_t cell_place = record.cell_equations[equation_index].cell_index.value;
          state.pressure[cell_place] = state.pressure[cell_place] + (step_length * state.direction[cell_place]);
        }
        ApplyLadderDownOfBatch(run.pass, spare_error, items, loaded_blocks);
        return OfferedFailure{};
      });
  if (swept.has_value()) {
    std::swap(run.state.error, run.state.correction);
  }
  return swept;
}

// For this file only: sweep C, the weighted Jacobi pass up of the ladder at rung 0. A correction that is not finite is
// offered under pass kPassLadder, the cell place.
std::expected<void, PressureFailure> ApplyUpSweep(const BatchedSolve& run) {
  return ApplySweepOfSolve(
      run,
      true,
      [&](const BatchItems& items, std::span<const grid::CellBlockIndex> loaded_blocks) {
        const std::expected<void, PressureFailure> up = ApplyLadderUpOfBatch(run.pass, items, loaded_blocks);
        if (up.has_value()) {
          return OfferedFailure{};
        }
        return OfferedFailure{
            .failure_key = ToSolveFailureKey(kPassLadder, up.error().cell_index.value),
            .failure = up.error(),
        };
      }
  );
}

// For this file only: one iteration after the step of the iteration before was taken and the kept error tested: z from
// the pass of the ladder (sweep B unless sweep AB made it, the whole rungs, sweep C, the means of the sealed blobs),
// rz = error . z, the direction, and q = A d (sweep D) with d . q. The step is left pending: the next sweep takes it.
std::expected<void, PressureFailure> ApplyIterationInBatches(BatchedSolve& run, LoopState& loop, bool is_down_done) {
  const SolveState& state = run.state;
  const EquationArrays& record = *state.call.record;
  // Steps: 1 the pass of the ladder  2 z  3 rz = error . z  4 the direction  5 q and dq (sweep D)  6 the step.
  if (!is_down_done) {
    if (const std::expected<void, PressureFailure> down = ApplyDownSweep(run, state.error); !down.has_value()) {
      return down;
    }
  }
  if (const std::expected<void, PressureFailure> coarse = ApplyLadderCoarseRungs(run.pass); !coarse.has_value()) {
    return coarse;
  }
  if (const std::expected<void, PressureFailure> up = ApplyUpSweep(run); !up.has_value()) {
    return up;
  }
  if (run.has_sealed_blob) {
    if (const std::expected<void, PressureFailure> means = ApplyLadderMeansOfSealedBlobs(run.pass);
        !means.has_value()) {
      return means;
    }
  }
  ApplyFillOfCells(state.call, state.correction, 0.0);
  for (std::uint32_t equation_index = 0; equation_index < record.equation_count; ++equation_index) {
    state.correction[record.cell_equations[equation_index].cell_index.value] =
        ComputeLadderCorrectionOfEquation(run.pass, equation_index);
  }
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
  const double carry_ratio = loop.iteration.has_rz_before ? *rz / loop.iteration.rz_before : 0.0;
  for (std::uint32_t equation_index = 0; equation_index < record.equation_count; ++equation_index) {
    const std::uint32_t cell_place = record.cell_equations[equation_index].cell_index.value;
    state.direction[cell_place] = loop.iteration.has_rz_before
        ? state.correction[cell_place] + (carry_ratio * state.direction[cell_place])
        : state.correction[cell_place];
  }
  const std::expected<double, PressureFailure> dq = ApplyOperatorInBatches(run, state.direction, state.product, false);
  if (!dq.has_value()) {
    return std::unexpected(dq.error());
  }
  if (!(*dq > 0.0)) {
    return BuildFailure(PressureError::kEquationsNotPositive, *dq);
  }
  run.pending_step_length = *rz / *dq;
  run.is_step_pending = true;
  loop.iteration.rz_before = *rz;
  loop.iteration.has_rz_before = true;
  return {};
}

// For this file only: the candidate of the check, in one sweep: the velocity after pressure of the candidate pressure p
// (solve vector 0) at every face piece, into the candidate velocity (the velocity before pressure at a piece with no
// connection, the closed form of step 21 at a connection), after the pressure of each sealed gas blob (kept in solve
// vector 6, by blob). A failing connection is offered under pass kPassCorrections, the face place.
std::expected<void, PressureFailure> ApplyCandidateInBatches(const BatchedSolve& run) {
  const SolveState& state = run.state;
  const PressureEquations& equations = *state.call.equations;
  const EquationArrays& record = *state.call.record;
  double* gas_pressures = state.call.arrays->solve_vectors[kRightSideVector].data();
  for (std::uint32_t blob = 0; blob < record.sealed_gas_blob_count; ++blob) {
    gas_pressures[blob] = ComputeSealedGasPressureOfBlob(record, blob, state.pressure);
    if (!math::IsFinite(gas_pressures[blob])) {
      const std::uint32_t first_cell_place = record.sealed_gas_blobs[blob].first_cell_index.value;
      return BuildCellFailure(PressureError::kNotFinite, gas_pressures[blob], first_cell_place);
    }
  }
  const double* velocity_before = equations.velocity_before_pressure->data();
  double* velocity_after = run.candidate_velocity;
  return ApplySweepOfSolve(
      run,
      true,
      [&](const BatchItems& items, std::span<const grid::CellBlockIndex> /*loaded_blocks*/) {
        for (std::uint32_t face_place = items.first_block * kFacePlacesOfBlock;
             face_place < items.end_block * kFacePlacesOfBlock;
             ++face_place) {
          velocity_after[face_place] = velocity_before[face_place];
        }
        for (std::uint32_t index = items.first_connection; index < items.end_connection; ++index) {
          const CellConnection& connection = record.connections[index];
          const std::uint32_t face_place = connection.face_piece_index.value;
          const PieceValue corrected = ComputeCorrectedVelocityOfFace(
              record,
              state.pressure,
              connection,
              velocity_before[face_place],
              gas_pressures
          );
          if (corrected.error != PressureError::kNone) {
            return OfferedFailure{
                .failure_key = ToSolveFailureKey(kPassCorrections, face_place),
                .failure = ToConnectionItemFailure(corrected.error, corrected.magnitude, face_place),
            };
          }
          velocity_after[face_place] = corrected.value;
        }
        return OfferedFailure{};
      }
  );
}

// For this file only: the kept error is within the limits, so form the candidate and run the check on it. Returns true
// when the check accepted it (the report is in `result`). When the check found a cell above its limit, start again from
// the true error, in the first error vector, with d = z and no rz before, and return false. Any other failure is the
// failure of the solve. The check reads the candidate pressure (solve vector 0) and the candidate velocity, never an
// output of the caller.
std::expected<bool, PressureFailure>
ApplyCheckAndRestartInBatches(BatchedSolve& run, SolveResult& result, LoopState& loop) {
  SolveState& state = run.state;
  if (const std::expected<void, PressureFailure> candidate = ApplyCandidateInBatches(run); !candidate.has_value()) {
    return std::unexpected(candidate.error());
  }
  // The check overwrites solve vectors 2 to 6, the vector of z among them, and leaves vectors 0 and 1 alone.
  const std::expected<FlowImbalanceReport, PressureFailure> report = CheckFlowImbalanceOfArrays(
      *state.call.equations,
      state.pressure,
      run.candidate_velocity,
      *state.settings,
      run.cancel_requested,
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
  PressureArrays& arrays = *state.call.arrays;
  state.error = arrays.solve_vectors[kErrorVector].data();
  state.correction = arrays.solve_vectors[kCorrectionVector].data();
  if (const std::expected<void, PressureFailure> restarted = ApplyTrueErrorInBatches(run, false);
      !restarted.has_value()) {
    return std::unexpected(restarted.error());
  }
  loop.iteration = IterationState{};
  loop.must_iterate = true;
  run.is_step_pending = false;
  return false;
}

// For this file only: checks that the velocity of each blocking-material face and the pressure of each sealed gas blob,
// from the accepted pressure, are finite, faces first, the lowest face or blob first. Nothing is written.
// Fails: kNotFinite  a face velocity (no place), or a blob pressure (cell_index the first cell of the blob)
std::expected<void, PressureFailure> CheckCoupledOutputsAreFinite(const SolveState& state) {
  const EquationArrays& record = *state.call.record;
  for (std::uint32_t face = 0; face < record.material_face_count; ++face) {
    const double face_velocity = ComputeMaterialVelocityOfFace(record, face, state.pressure);
    if (!math::IsFinite(face_velocity)) {
      return BuildFailure(PressureError::kNotFinite, face_velocity);
    }
  }
  for (std::uint32_t blob = 0; blob < record.sealed_gas_blob_count; ++blob) {
    const double gas_pressure = ComputeSealedGasPressureOfBlob(record, blob, state.pressure);
    if (!math::IsFinite(gas_pressure)) {
      return BuildCellFailure(
          PressureError::kNotFinite,
          gas_pressure,
          record.sealed_gas_blobs[blob].first_cell_index.value
      );
    }
  }
  return {};
}

// For this file only: what the last sweep writes for one batch: the pressure of every cell place of its range with the
// shift (solve vector 6, by blob) added to each cell of a kSealed blob, the velocity after pressure of every face place
// of its range, the velocity of each blocking-material face whose face piece lies in its range and, in the first batch,
// the pressure of each sealed gas blob. Every value is written by exactly one batch.
void ApplyOutputsOfBatch(const BatchedSolve& run, const SolvedArrays& outputs, const BatchItems& items) {
  const SolveState& state = run.state;
  const PressureEquations& equations = *state.call.equations;
  const EquationArrays& record = *state.call.record;
  const double* shifts = state.call.arrays->solve_vectors[kSealedBlobShiftVector].data();
  double* pressure_output = outputs.pressure->data();
  double* velocity_output = outputs.velocity_after_pressure->data();
  for (std::uint32_t place = items.first_block * kCellPlacesOfBlock; place < items.end_block * kCellPlacesOfBlock;
       ++place) {
    pressure_output[place] = state.pressure[place];
  }
  for (std::uint32_t equation_index = items.first_equation; equation_index < items.end_equation; ++equation_index) {
    const CellEquation& equation = record.cell_equations[equation_index];
    if (equations.blobs[equation.blob_index].blob_class == BlobClass::kSealed) {
      pressure_output[equation.cell_index.value] =
          pressure_output[equation.cell_index.value] + shifts[equation.blob_index];
    }
  }
  const std::uint32_t first_face_place = items.first_block * kFacePlacesOfBlock;
  const std::uint32_t end_face_place = items.end_block * kFacePlacesOfBlock;
  for (std::uint32_t place = first_face_place; place < end_face_place; ++place) {
    velocity_output[place] = run.candidate_velocity[place];
  }
  for (std::uint32_t face = 0; face < record.material_face_count; ++face) {
    const std::uint32_t face_place = record.material_faces[face].face_piece_index.value;
    if (face_place >= first_face_place && face_place < end_face_place) {
      outputs.blocking_material_velocity_after_pressure[face] =
          ComputeMaterialVelocityOfFace(record, face, state.pressure);
    }
  }
  if (items.first_block == 0) {
    for (std::uint32_t blob = 0; blob < record.sealed_gas_blob_count; ++blob) {
      outputs.sealed_gas_pressure[blob] = ComputeSealedGasPressureOfBlob(record, blob, state.pressure);
    }
  }
}

// For this file only: what follows an accepted check, all outputs written by the last sweep. Before it, with nothing
// written: the velocity of each blocking-material face and the pressure of each sealed gas blob from the accepted
// pressure are checked finite (faces first), and the shift of each kSealed blob is formed (ComputeOffsetsOfSealedBlobs,
// in solve vector 6). The last sweep reads no cancel flag and writes ApplyOutputsOfBatch for each batch. Then the blobs
// get their offset.
std::expected<void, PressureFailure>
ApplyAcceptedPressureInBatches(const BatchedSolve& run, const SolvedArrays& outputs) {
  const SolveState& state = run.state;
  const PressureEquations& equations = *state.call.equations;
  PressureArrays& arrays = *state.call.arrays;
  if (const std::expected<void, PressureFailure> finite = CheckCoupledOutputsAreFinite(state); !finite.has_value()) {
    return finite;
  }
  if (const std::expected<void, PressureFailure> offsets =
          ComputeOffsetsOfSealedBlobs(equations, state.pressure, *state.buffers);
      !offsets.has_value()) {
    return offsets;
  }
  if (const std::expected<void, PressureFailure> written = ApplySweepOfSolve(
          run,
          false,
          [&](const BatchItems& items, std::span<const grid::CellBlockIndex> /*loaded_blocks*/) {
            ApplyOutputsOfBatch(run, outputs, items);
            return OfferedFailure{};
          }
      );
      !written.has_value()) {
    return written;
  }
  const double* shifts = arrays.solve_vectors[kSealedBlobShiftVector].data();
  for (std::uint32_t blob = 0; blob < equations.blobs.size(); ++blob) {
    if (equations.blobs[blob].blob_class == BlobClass::kSealed) {
      arrays.blobs.data()[blob].pressure_offset = shifts[blob];
    }
  }
  return {};
}

// For this file only: the checks of the solve in batches that come before its first write: the equations' grid is the
// one the batches were cut for, and connection_pairs holds a double for each face place of the grid.
// Fails: kBadInput  connection_pairs is shorter than the face places of the grid (magnitude the face places)
std::expected<void, PressureFailure> CheckRoomOfBatchedSolve(const SolveCall& call) {
  const std::size_t face_place_count =
      std::size_t{call.block_count} * static_cast<std::size_t>(grid::kFacePlacesPerBlock);
  if (call.arrays->connection_pairs.size() < face_place_count) {
    return BuildFailure(PressureError::kBadInput, static_cast<double>(face_place_count));
  }
  return {};
}

// For this file only: the start of the solve in batches: the cut and the candidate velocity of `run`, the ladder, the
// pass over it, the start pressure, the true error (a sweep) and, with a surface tension term, the norm of the right
// side. Returns the rung count.
std::expected<int, PressureFailure> ApplyStartOfSolveInBatches(
    BatchedSolve& run,
    const PressureEquations& equations,
    const SolveSettings& settings,
    const std::atomic<bool>* cancel_requested,
    PressureBuffers& buffers
) {
  run.state = BuildSolveState(equations, settings, buffers);
  SolveState& state = run.state;
  if (const std::expected<void, PressureFailure> roomy = CheckRoomOfBatchedSolve(state.call); !roomy.has_value()) {
    return std::unexpected(roomy.error());
  }
  PressureArrays& arrays = *state.call.arrays;
  run.batches = FindMutableSolveBatches(buffers);
  run.cancel_requested = cancel_requested;
  // The candidate velocity is the bits of doubles in the 8-byte words of connection_pairs (the ladder's build, which
  // uses it, is over): reinterpreted, so that the check reads it as an array of doubles.
  static_assert(sizeof(double) == sizeof(std::uint64_t) && alignof(double) == alignof(std::uint64_t));
  run.candidate_velocity = reinterpret_cast<double*>(arrays.connection_pairs.data());
  run.has_sealed_blob = std::ranges::any_of(equations.blobs, [](const PressureBlob& blob) {
    return blob.blob_class == BlobClass::kSealed;
  });
  // A test seam that changes the error after each iteration (ApplyOnIterationDone) is called after the step is taken,
  // so with one set sweep A is a sweep of its own, and the pass down reads the error the callback left.
  run.is_fused = !run.has_sealed_blob && FindIterationCallback().on_done == nullptr;
  const std::expected<int, PressureFailure> rung_count = BuildPressureLadder(equations, nullptr, buffers);
  if (!rung_count.has_value()) {
    return rung_count;
  }
  const std::expected<LadderPass, PressureFailure> begun = BuildLadderPassInSweeps(equations, buffers);
  if (!begun.has_value()) {
    return std::unexpected(begun.error());
  }
  run.pass = *begun;
  ApplyStartPressure(state);
  if (const std::expected<void, PressureFailure> started = ApplyTrueErrorInBatches(run, true); !started.has_value()) {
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

// For this file only: starts a loop pass of the solve in batches: the pass over the ladder is made again (it counts the
// equations of each blob in scratch), then the step of the iteration before is taken, in sweep A or in sweep A and B
// when the equations hold no kSealed blob, and the callback of the tests is called. Returns whether sweep B was made.
std::expected<bool, PressureFailure> ApplyPendingStepInBatches(BatchedSolve& run, const SolveResult& result) {
  const std::expected<LadderPass, PressureFailure> pass =
      BuildLadderPassInSweeps(*run.state.call.equations, *run.state.buffers);
  if (!pass.has_value()) {
    return std::unexpected(pass.error());
  }
  run.pass = *pass;
  if (!run.is_step_pending) {
    return false;
  }
  const bool is_down_done = run.is_fused;
  const std::expected<void, PressureFailure> stepped = is_down_done ? ApplyStepAndDownSweep(run) : ApplyStepSweep(run);
  if (!stepped.has_value()) {
    return std::unexpected(stepped.error());
  }
  run.is_step_pending = false;
  const IterationCallback& callback = FindIterationCallback();
  if (callback.on_done != nullptr) {
    callback.on_done(callback.context, result.iteration_count, run.state.error);
  }
  return is_down_done;
}

// For this file only: the loop of design steps 19 and 21 of SolveChecked with the sweeps above, until the check accepts
// the candidate. Each pass: the step of the iteration before, the test of the running error, the check with its restart
// when the error is within the limits, else an iteration.
std::expected<void, PressureFailure>
ApplyLoopInBatches(BatchedSolve& run, const SolveSettings& settings, SolveResult& result) {
  const SolveState& state = run.state;
  LoopState loop;
  while (true) {
    const std::expected<bool, PressureFailure> stepped = ApplyPendingStepInBatches(run, result);
    if (!stepped.has_value()) {
      return std::unexpected(stepped.error());
    }
    bool is_down_done = *stepped;
    const std::expected<RunningErrorTest, PressureFailure> test = TestRunningError(state);
    if (!test.has_value()) {
      return std::unexpected(test.error());
    }
    if (settings.max_iterations > 0 && test->is_within_limits && !loop.must_iterate) {
      const std::expected<bool, PressureFailure> is_accepted = ApplyCheckAndRestartInBatches(run, result, loop);
      if (!is_accepted.has_value()) {
        return std::unexpected(is_accepted.error());
      }
      if (*is_accepted) {
        return {};
      }
      ++result.restart_count;
      is_down_done = false;
    }
    if (result.iteration_count >= settings.max_iterations) {
      return std::unexpected(
          loop.last_check_failure.has_value() ? *loop.last_check_failure : BuildNotConvergedFailure(state, *test)
      );
    }
    if (const std::expected<void, PressureFailure> iterated = ApplyIterationInBatches(run, loop, is_down_done);
        !iterated.has_value()) {
      return std::unexpected(iterated.error());
    }
    ++result.iteration_count;
    loop.must_iterate = false;
  }
}

// For this file only: the solve after its inputs are checked, in batches: the loop of design steps 19 and 21 of
// SolveChecked with the sweeps above.
std::expected<SolveResult, PressureFailure> SolveCheckedInBatches(
    const PressureEquations& equations,
    const SolveSettings& settings,
    const std::atomic<bool>* cancel_requested,
    const SolvedArrays& outputs,
    PressureBuffers& buffers
) {
  // Steps: 1 the start: the ladder, the start pressure, the true error (sweep) and, with a surface tension term, the
  //   norm of the right side  2 the loop: the step of the iteration before (sweep A, or A and B), the test of the
  //   running error, and then, when it is within the limits, the candidate and the check (a sweep), else an iteration
  //   3 the outputs (a sweep), the blobs' offsets.
  BatchedSolve run;
  const std::expected<int, PressureFailure> rung_count =
      ApplyStartOfSolveInBatches(run, equations, settings, cancel_requested, buffers);
  if (!rung_count.has_value()) {
    return std::unexpected(rung_count.error());
  }
  SolveResult result;
  result.ladder_rung_count = *rung_count;
  result.blobs_without_direct_solve = ToPressureArrays(buffers).built_ladder.blobs_without_direct_solve;
  if (const std::expected<void, PressureFailure> looped = ApplyLoopInBatches(run, settings, result);
      !looped.has_value()) {
    return std::unexpected(looped.error());
  }
  if (const std::expected<void, PressureFailure> finished = ApplyAcceptedPressureInBatches(run, outputs);
      !finished.has_value()) {
    return std::unexpected(finished.error());
  }
  result.blobs = equations.blobs;
  return result;
}

// For this file only: the solve on the CPU after its inputs are checked: in batches when the buffers are in the batched
// layout, else in one piece.
std::expected<SolveResult, PressureFailure> SolveCheckedOnCpu(
    const PressureEquations& equations,
    const SolveSettings& settings,
    const std::atomic<bool>* cancel_requested,
    const SolvedArrays& outputs,
    PressureBuffers& buffers
) {
  if (FindSolveBatches(buffers) != nullptr) {
    return SolveCheckedInBatches(equations, settings, cancel_requested, outputs, buffers);
  }
  return SolveChecked(equations, settings, cancel_requested, outputs, buffers);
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
  // Buffers in the batched layout run in batches on the CPU; the GPU form of the batched solve streams and comes in a
  // later module, so a batched GPU run fails here before the solve touches anything but the step try.
  if (FindSolveBatches(buffers) != nullptr && buffers.run_on() != RunOn::kCpu) {
    return BuildFailure(PressureError::kRunOnCallFailed);
  }
#if defined(FLUIDITY_HAS_GPU)
  const std::expected<SolveResult, PressureFailure> solved = buffers.run_on() == RunOn::kGpu
      ? SolveCheckedOnGpu(equations, settings, cancel_requested, outputs, buffers)
      : SolveCheckedOnCpu(equations, settings, cancel_requested, outputs, buffers);
#else
  const std::expected<SolveResult, PressureFailure> solved =
      SolveCheckedOnCpu(equations, settings, cancel_requested, outputs, buffers);
#endif
  if (!solved.has_value()) {
    outputs.step_try = 0;
    return solved;
  }
  outputs.step_try = equations.step_try;
  return solved;
}

}  // namespace fluidity::pressure
