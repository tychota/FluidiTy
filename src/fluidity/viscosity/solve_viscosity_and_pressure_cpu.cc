#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/scalar_math.h"
#include "fluidity/base/tree_sum.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/pressure/coupled_solve_pieces.h"
#include "fluidity/pressure/flow_imbalance.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_solve.h"
#include "fluidity/pressure/pressure_solve_steps.h"
#include "fluidity/pressure/solve_pieces_steps.h"
#include "fluidity/viscosity/deformation_rate.h"
#include "fluidity/viscosity/failure_mapping.h"
#include "fluidity/viscosity/pressure_failure_mapping.h"
#include "fluidity/viscosity/rate_points.h"
#include "fluidity/viscosity/solve_viscosity_and_pressure.h"
#include "fluidity/viscosity/solve_viscosity_and_pressure_loop.h"
#include "fluidity/viscosity/solve_viscosity_and_pressure_steps.h"
#include "fluidity/viscosity/velocity_solve.h"
#include "fluidity/viscosity/velocity_solve_device_steps.h"
#include "fluidity/viscosity/velocity_solve_loop.h"
#include "fluidity/viscosity/viscosity_buffers.h"
#include "fluidity/viscosity/viscosity_error.h"
#include "fluidity/viscosity/viscosity_passes.h"
#include "fluidity/viscosity/viscous_push.h"
#include "fluidity/viscosity/viscous_solid_types.h"

#if defined(FLUIDITY_HAS_GPU)
#include "fluidity/base/run_on_call.h"
#include "fluidity/viscosity/solve_viscosity_and_pressure_gpu.h"
#include "fluidity/viscosity/velocity_solve_gpu.h"
#endif

namespace fluidity::viscosity {
namespace {

// The numbers of one free solid's motion: V then Omega.
constexpr auto kMotionValues = static_cast<std::size_t>(kFreeSolidMotionValues);

// The numbers of one free solid's 6 x 6 block.
constexpr auto kBlockLength = static_cast<std::size_t>(kFreeSolidBlockLength);

// The vectors of the sealed gas blobs, one entry for each blob of the equations (the unknown q_j of each blob, in Pa
// above the atmosphere, and what goes with it). Each is one of the viscosity buffers' sealed_gas_blob_vectors, a whole
// Buffer as the blob forms of pressure take; the kept directions and responses are kKeptDirectionCount of them each,
// one Buffer for each kept index. A call without a blob has count 0 and uses none of their values.
struct BlobWork {
  std::uint32_t count = 0;
  Buffer<double>& zero_pressure;  // q = 0 for the base momentum; never written.
  Buffer<double>& pressure;  // The candidate q_j.
  Buffer<double>& volume_error;  // E_j of the candidate (m3/s), as ComputeVolumeError gives it.
  Buffer<double>& diagonal;  // S_j + the sum over the blob's connections of g_c x connection scale (m3/(Pa s)).
  Buffer<double>& direction;  // The direction's blob entries of the correction being made.
  Buffer<double>& response;  // The response's blob entries of the correction being made.
  std::span<Buffer<double>> kept_directions;  // kKeptDirectionCount Buffers, the blob entries of each kept direction.
  std::span<Buffer<double>> kept_responses;
};

// What one call works on: the equations and the buffers of both modules, the grid and the place counts. The call owns
// none of them (the blobs' vectors belong to the viscosity buffers).
struct SolveContext {
  const pressure::PressureEquations* equations = nullptr;
  pressure::PressureBuffers* pressure_buffers = nullptr;
  ViscosityBuffers* buffers = nullptr;
  const BlobWork* blobs = nullptr;
  const grid::StaggeredGrid* grid = nullptr;
  // The near material faces and the blocking-material faces of the call (CPU memory of the caller, alive for the
  // call), and the number of free solids. Each near face points at one blocking face or at none.
  std::span<const ViscousMaterialFace> near_faces;
  std::span<const pressure::BlockingMaterialFace> blocking_faces;
  // Told before each inner solve that starts and after each that finished (the private form's callbacks); null for the
  // public call.
  const OnInnerSolveStarting* on_inner_solve_starting = nullptr;
  const OnInnerSolveFinished* on_inner_solve_finished = nullptr;
  // The replay of the launch loop on CPU buffers (the private form of the tests); null for every other call.
  const JointLoopReplay* replay = nullptr;
  std::uint32_t free_solid_count = 0;
  std::uint32_t block_count = 0;
  std::uint32_t face_place_count = 0;
  std::uint32_t cell_place_count = 0;
};

// A failure of kind `error` with nothing to point at.
ViscosityFailure BuildFailure(ViscosityError error) {
  return {.error = error};
}

// A failure of kind `error` with the first failing cell place and a measured number.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: the cell place and the magnitude are different quantities that the call sites name.
ViscosityFailure BuildCellFailure(ViscosityError error, std::uint32_t cell_place, double magnitude) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  ViscosityFailure failure;
  failure.error = error;
  failure.cell_index.value = cell_place;
  failure.magnitude = magnitude;
  return failure;
}

// Turns the result of a pressure piece into the result of a joint step: a failure maps through ToViscosityFailure.
std::expected<void, ViscosityFailure> MapPressureResult(const std::expected<void, pressure::PressureFailure>& result) {
  if (result.has_value()) {
    return {};
  }
  return std::unexpected(ToViscosityFailure(result.error()));
}

// Whether `values` is bound to the grid version and block count of `grid`.
template <typename Values>
bool IsBoundToGrid(const Values& values, const grid::StaggeredGrid& grid) {
  return values.grid_version().value == grid.version().value && values.block_count() == grid.counts().cell_blocks;
}

// Whether two grid arrays are one array. An array that holds no memory is none.
template <typename FirstValues, typename SecondValues>
bool IsSameArray(const FirstValues* first, const SecondValues* second) {
  return first->data() != nullptr
      && static_cast<const void*>(first->data()) == static_cast<const void*>(second->data());
}

// Whether an output array is one of the arrays of the viscosity buffers.
bool IsOutputAmongTheBufferArrays(const pressure::SolvedArrays& outputs, const ViscosityArrays& arrays) {
  const std::array<const grid::FaceValues<double>*, 9> face_arrays = {
      &arrays.face_inertia,
      &arrays.velocity_diagonal,
      &arrays.base_momentum,
      &arrays.momentum,
      &arrays.candidate_velocity,
      &arrays.error,
      &arrays.scaled_error,
      &arrays.direction,
      &arrays.operator_output,
  };
  for (const grid::FaceValues<double>* face_array : face_arrays) {
    if (IsSameArray(outputs.velocity_after_pressure, face_array)) {
      return true;
    }
  }
  const std::array<const grid::CellValues<double>*, 4> cell_arrays = {
      &arrays.cell_viscosity,
      &arrays.pressure_candidate,
      &arrays.imbalance,
      &arrays.pressure_diagonal,
  };
  for (const grid::CellValues<double>* cell_array : cell_arrays) {
    if (IsSameArray(outputs.pressure, cell_array)) {
      return true;
    }
  }
  for (const grid::CellValues<double>& kept : arrays.kept_directions) {
    if (IsSameArray(outputs.pressure, &kept)) {
      return true;
    }
  }
  for (const grid::CellValues<double>& kept : arrays.kept_responses) {
    if (IsSameArray(outputs.pressure, &kept)) {
      return true;
    }
  }
  return false;
}

// Whether a push of the equations names a free solid that the rate point inputs do not hold.
bool IsAnyPushOfUnknownSolid(const pressure::PressureEquations& equations, std::size_t free_solid_count) {
  return std::ranges::any_of(equations.free_solid_pushes, [free_solid_count](const pressure::FreeSolidPush& push) {
    return push.solid_index >= free_solid_count;
  });
}

// The first problem with the inputs that kBadInput names, else kNone: a missing pointer, a setting out of range, a
// partial block range, a span of the wrong size, the output array that is an input. The one-source checks of the near
// faces need the rate points' room and are made after BuildRatePoints (CheckBlockingFacesHaveOneSource).
ViscosityFailure FindBadInput(
    const ViscosityInputs& inputs,
    const ViscositySettings& settings,
    const ViscosityBuffers& buffers,
    const pressure::SolvedArrays& outputs,
    const ViscousCouplingArrays& extra
) {
  const RatePointInputs& liquid = inputs.rate_point_inputs;
  const bool is_pointer_missing = inputs.pressure_equations == nullptr || inputs.pressure_buffers == nullptr
      || liquid.grid == nullptr || liquid.geometry == nullptr || liquid.velocity_before_pressure == nullptr
      || outputs.pressure == nullptr || outputs.velocity_after_pressure == nullptr;
  if (is_pointer_missing) {
    return BuildFailure(ViscosityError::kBadInput);
  }
  const pressure::PressureEquations& equations = *inputs.pressure_equations;
  // The inner solve's settings are read by every inner solve (SolveVelocity); they are checked here too, so a bad
  // setting fails before any work and not at the first inner solve.
  const bool is_inner_tolerance_in_range =
      settings.velocity_solve.tolerance > 0.0 && settings.velocity_solve.tolerance < 1.0;
  const bool is_setting_out_of_range = settings.max_pressure_iterations < 1 || settings.kept_response_count < 1
      || settings.kept_response_count > kKeptDirectionCount || settings.velocity_solve.max_iterations < 1
      || !is_inner_tolerance_in_range;
  const bool is_block_range_partial =
      liquid.block_range.first_block != 0 || liquid.block_range.block_count != liquid.grid->counts().cell_blocks;
  const std::size_t material_face_count = liquid.material_faces.size();
  const std::size_t motion_value_count = liquid.free_solids.size() * kMotionValues;
  // The motion of the free solids before pressure has one source, the equations: the solve gives it to the rate
  // points itself, so the rate point inputs hold none.
  const bool is_motion_source_other = !liquid.free_solid_motion_before_pressure.empty()
      || equations.free_solid_motion_before_pressure.size() != motion_value_count
      || IsAnyPushOfUnknownSolid(equations, liquid.free_solids.size());
  const bool is_span_wrong = inputs.blocking_material_faces.size() != equations.blocking_material_face_count
      || outputs.blocking_material_velocity_after_pressure.size() != equations.blocking_material_face_count
      || outputs.sealed_gas_pressure.size() != equations.sealed_gas_blob_count
      || extra.material_face_velocity_after_solve.size() != material_face_count
      || extra.free_solid_motion.size() != motion_value_count;
  const bool is_velocity_before_pressure_other = liquid.velocity_before_pressure != equations.velocity_before_pressure;
  const bool is_output_an_input = outputs.velocity_after_pressure == liquid.velocity_before_pressure
      || IsSameArray(outputs.velocity_after_pressure, liquid.velocity_before_pressure)
      || IsOutputAmongTheBufferArrays(outputs, buffers.arrays());
  const bool is_pressure_the_velocity = IsSameArray(outputs.pressure, outputs.velocity_after_pressure);
  const bool is_bad = liquid.face_inertia != nullptr || is_setting_out_of_range || is_block_range_partial
      || is_motion_source_other || is_span_wrong || is_velocity_before_pressure_other || is_output_an_input
      || is_pressure_the_velocity;
  return is_bad ? BuildFailure(ViscosityError::kBadInput) : ViscosityFailure{};
}

// The first problem with the inputs, in the order of Fails (step 1), else kNone.
ViscosityFailure CheckInputs(
    const ViscosityInputs& inputs,
    const ViscositySettings& settings,
    const ViscosityBuffers& buffers,
    const pressure::SolvedArrays& outputs,
    const ViscousCouplingArrays& extra
) {
  const ViscosityFailure bad_input = FindBadInput(inputs, settings, buffers, outputs, extra);
  if (bad_input.error != ViscosityError::kNone) {
    return bad_input;
  }
  const RatePointInputs& liquid = inputs.rate_point_inputs;
  const grid::StaggeredGrid& grid = *liquid.grid;
  // Every part is on the processor of the buffers, the CPU or the GPU; a build without GPU code holds no GPU array.
  const RunOn run_on = buffers.run_on();
  const bool is_every_part_on_run_on = grid.run_on() == run_on && inputs.pressure_buffers->run_on() == run_on
      && outputs.pressure->run_on() == run_on && outputs.velocity_after_pressure->run_on() == run_on
      && liquid.velocity_before_pressure->run_on() == run_on;
#if defined(FLUIDITY_HAS_GPU)
  const bool is_every_part_on_one_processor = is_every_part_on_run_on;
#else
  const bool is_every_part_on_one_processor = is_every_part_on_run_on && run_on == RunOn::kCpu;
#endif
  if (!is_every_part_on_one_processor) {
    return BuildFailure(ViscosityError::kRunOnCallFailed);
  }
  const bool is_every_part_bound = inputs.pressure_equations->grid_version.value == grid.version().value
      && IsBoundToGrid(*outputs.pressure, grid) && IsBoundToGrid(*outputs.velocity_after_pressure, grid);
  if (!is_every_part_bound) {
    return BuildFailure(ViscosityError::kWrongGridVersion);
  }
  if (liquid.geometry->step_try != inputs.pressure_equations->step_try) {
    return BuildFailure(ViscosityError::kWrongStageOrder);
  }
  return {};
}

// Whether two doubles hold the same bits.
bool AreBitsEqual(double first, double second) {
  return std::bit_cast<std::uint64_t>(first) == std::bit_cast<std::uint64_t>(second);
}

// The measured number of a kBadInput failure and the limit it is held to.
struct MeasuredNumber {
  double magnitude = 0;
  double limit = 0;
};

// A kBadInput failure that names the face piece of the offending face and a measured number.
ViscosityFailure BuildFaceInputFailure(grid::FacePlaceIndex face_piece_index, const MeasuredNumber& measured) {
  ViscosityFailure failure = BuildFailure(ViscosityError::kBadInput);
  failure.face_piece_index = face_piece_index;
  failure.magnitude = measured.magnitude;
  failure.limit = measured.limit;
  return failure;
}

// The one-source rule of the near faces (viscous_solid_types.h), against ViscosityInputs::blocking_material_faces:
// every blocking_face_index that is not kNoBlockingFace is below the number of blocking faces; no two near faces point
// at one blocking face; each near face that points at one is on the blocking face's face piece and repeats its
// face_mass, velocity_before_pressure, blocked_area and coverage_volume_rate to the bit; and every blocking face has a
// near face. Each failure is kBadInput. The first seven name the near face's face piece: magnitude the index it points
// at and limit the number of blocking faces for the first; the same index and limit 0 for the second; the place number
// of the near face's piece and that of the blocking face's for the third; the value of the near face and that of the
// blocking face for the fourth to the seventh. The last names the blocking face's piece (magnitude its index). The
// buffers' blocking_face_marks_cpu serves as the mark of the blocking faces already pointed at. The check reads only
// the caller's spans (CPU memory) and that CPU array, so it is the same on either processor.
//
// Requires: BuildRatePoints succeeded for these near faces, so the near faces fit the buffers and each index below
// kNoBlockingFace is below their number.
std::expected<void, ViscosityFailure> CheckBlockingFacesHaveOneSource(const SolveContext& context) {
  std::uint8_t* pointed_at = context.buffers->arrays().blocking_face_marks_cpu.data();
  const std::size_t near_face_count = context.near_faces.size();
  const std::size_t blocking_face_count = context.blocking_faces.size();
  for (std::size_t near_face = 0; near_face < near_face_count; ++near_face) {
    pointed_at[near_face] = 0;
  }
  for (const ViscousMaterialFace& near_face : context.near_faces) {
    const std::uint32_t blocking_index = near_face.blocking_face_index;
    if (blocking_index == kNoBlockingFace) {
      continue;
    }
    const bool is_index_listed = blocking_index < blocking_face_count && blocking_index < near_face_count;
    if (!is_index_listed) {
      return std::unexpected(BuildFaceInputFailure(
          near_face.face_piece_index,
          {.magnitude = static_cast<double>(blocking_index), .limit = static_cast<double>(blocking_face_count)}
      ));
    }
    if (pointed_at[blocking_index] != 0) {
      return std::unexpected(BuildFaceInputFailure(
          near_face.face_piece_index,
          {.magnitude = static_cast<double>(blocking_index), .limit = 0.0}
      ));
    }
    pointed_at[blocking_index] = 1;
    const pressure::BlockingMaterialFace& blocking_face = context.blocking_faces[blocking_index];
    if (near_face.face_piece_index.value != blocking_face.face_piece_index.value) {
      return std::unexpected(BuildFaceInputFailure(
          near_face.face_piece_index,
          {
              .magnitude = static_cast<double>(near_face.face_piece_index.value),
              .limit = static_cast<double>(blocking_face.face_piece_index.value),
          }
      ));
    }
    if (!AreBitsEqual(near_face.face_mass, blocking_face.face_mass)) {
      return std::unexpected(BuildFaceInputFailure(
          near_face.face_piece_index,
          {.magnitude = near_face.face_mass, .limit = blocking_face.face_mass}
      ));
    }
    if (!AreBitsEqual(near_face.velocity_before_pressure, blocking_face.velocity_before_pressure)) {
      return std::unexpected(BuildFaceInputFailure(
          near_face.face_piece_index,
          {.magnitude = near_face.velocity_before_pressure, .limit = blocking_face.velocity_before_pressure}
      ));
    }
    if (!AreBitsEqual(near_face.blocked_area, blocking_face.blocked_area)) {
      return std::unexpected(BuildFaceInputFailure(
          near_face.face_piece_index,
          {.magnitude = near_face.blocked_area, .limit = blocking_face.blocked_area}
      ));
    }
    if (!AreBitsEqual(near_face.coverage_volume_rate, blocking_face.coverage_volume_rate)) {
      return std::unexpected(BuildFaceInputFailure(
          near_face.face_piece_index,
          {.magnitude = near_face.coverage_volume_rate, .limit = blocking_face.coverage_volume_rate}
      ));
    }
  }
  for (std::size_t blocking_index = 0; blocking_index < blocking_face_count; ++blocking_index) {
    const bool has_near_face = blocking_index < near_face_count && pointed_at[blocking_index] != 0;
    if (!has_near_face) {
      return std::unexpected(BuildFaceInputFailure(
          context.blocking_faces[blocking_index].face_piece_index,
          {.magnitude = static_cast<double>(blocking_index), .limit = 0.0}
      ));
    }
  }
  return {};
}

// Writes into entry k of `blocking_velocity` the velocity w of the near face whose blocking_face_index is k, for every
// blocking face (the one-source checks leave each one exactly one near face). `near_face_velocity` holds w of near
// face f at f.
void GatherBlockingVelocities(
    const SolveContext& context,
    const double* near_face_velocity,
    double* blocking_velocity
) {
  for (std::size_t near_face = 0; near_face < context.near_faces.size(); ++near_face) {
    const std::uint32_t blocking_index = context.near_faces[near_face].blocking_face_index;
    if (blocking_index != kNoBlockingFace) {
      blocking_velocity[blocking_index] = near_face_velocity[near_face];
    }
  }
}

// The first value of working vector `vector` of the near faces: vector v of near face f is at v x count + f (the layout
// of ViscosityArrays::material_face_vectors, following the number of near faces of the rate points).
double* FindMaterialFaceVector(ViscosityArrays& arrays, int vector, std::size_t near_face_count) {
  return arrays.material_face_vectors.data() + (static_cast<std::size_t>(vector) * near_face_count);
}

// The first value of working vector `vector` of the free solids: value k of solid s is at ((v x count + s) x 6) + k.
double* FindFreeSolidVector(ViscosityArrays& arrays, int vector, std::size_t free_solid_count) {
  return arrays.free_solid_vectors.data() + (static_cast<std::size_t>(vector) * free_solid_count * kMotionValues);
}

// Binds every face array and cell array that the call writes to the grid, so no stage reads another grid's values.
// Fails kBuffersTooSmall when the buffers hold fewer cell blocks than the grid.
std::expected<void, ViscosityFailure> BindWorkArrays(ViscosityBuffers& buffers, const grid::StaggeredGrid& grid) {
  ViscosityArrays& arrays = buffers.arrays();
  const std::array<grid::FaceValues<double>*, 9> face_arrays = {
      &arrays.face_inertia,
      &arrays.velocity_diagonal,
      &arrays.base_momentum,
      &arrays.momentum,
      &arrays.candidate_velocity,
      &arrays.error,
      &arrays.scaled_error,
      &arrays.direction,
      &arrays.operator_output,
  };
  bool is_every_array_bound = true;
  for (grid::FaceValues<double>* face_array : face_arrays) {
    is_every_array_bound = is_every_array_bound && grid::ApplyGridVersion(*face_array, grid).has_value();
  }
  const std::array<grid::CellValues<double>*, 3> cell_arrays = {
      &arrays.pressure_candidate,
      &arrays.imbalance,
      &arrays.pressure_diagonal,
  };
  for (grid::CellValues<double>* cell_array : cell_arrays) {
    is_every_array_bound = is_every_array_bound && grid::ApplyGridVersion(*cell_array, grid).has_value();
  }
  for (grid::CellValues<double>& kept_direction : arrays.kept_directions) {
    is_every_array_bound = is_every_array_bound && grid::ApplyGridVersion(kept_direction, grid).has_value();
  }
  for (grid::CellValues<double>& kept_response : arrays.kept_responses) {
    is_every_array_bound = is_every_array_bound && grid::ApplyGridVersion(kept_response, grid).has_value();
  }
  if (!is_every_array_bound) {
    return std::unexpected(BuildFailure(ViscosityError::kBuffersTooSmall));
  }
  return {};
}

// The partial of the dot product of two cell arrays over one cell block (ComputeCellDotOfBlock, the step the GPU runs).
struct CellDotPartialOfBlock {
  const double* first = nullptr;
  const double* second = nullptr;

  double operator()(std::size_t block) const {
    return ComputeCellDotOfBlock(first, second, static_cast<std::uint32_t>(block));
  }
};

// The dot product of two cell arrays: one partial for each cell block, then math::TreeSumOf over the blocks in block
// order, the fixed order of every sum of the solve.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: a dot product is symmetric, so the two arrays may be given in either order.
double ComputeCellDot(const double* first, const double* second, std::uint32_t block_count) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  CellDotPartialOfBlock partial_of_block;
  partial_of_block.first = first;
  partial_of_block.second = second;
  return math::TreeSumOf(block_count, partial_of_block);
}

// The dot product of two vectors of the joint unknowns (the cells and the blobs): the cell part, then the blob part,
// added once in that order (design 06 step 11). A call without a blob gives the cell part alone, so its bytes are those
// of the cell dot.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: a dot product is symmetric, so the two vectors may be given in either order.
double ComputeJointDot(
    const SolveContext& context,
    const double* first_cells,
    const double* second_cells,
    const double* first_blobs,
    const double* second_blobs
) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  const double cell_dot = ComputeCellDot(first_cells, second_cells, context.block_count);
  if (context.blobs->count == 0) {
    return cell_dot;
  }
  return cell_dot + ComputeBlobDot(first_blobs, second_blobs, context.blobs->count);
}

// Step 3: the velocity diagonal and the pressure diagonal. The connection scale of a solved face is its face inertia
// over its velocity diagonal (0 at a given face, whose diagonal is 0); the buffers' scaled_error holds it for the one
// call of pressure::ComputeOwnWeight, which no later stage reads. The same call gives each sealed gas blob its
// diagonal, S_j + the sum over its connections of g_c x connection scale.
std::expected<void, ViscosityFailure> ApplyDiagonals(const SolveContext& context) {
  ViscosityArrays& arrays = context.buffers->arrays();
  const std::expected<void, ViscosityFailure> diagonal_written = ComputeVelocityDiagonal(*context.buffers);
  if (!diagonal_written.has_value()) {
    return diagonal_written;
  }
  for (std::uint32_t place = 0; place < context.face_place_count; ++place) {
    const double face_inertia = arrays.face_inertia.data()[place];
    arrays.scaled_error.data()[place] =
        face_inertia == 0.0 ? 0.0 : face_inertia / arrays.velocity_diagonal.data()[place];
  }
  // The scale of blocking face k is its face mass over the diagonal of the near face that points at it (the one-source
  // checks gave each blocking face one), kept in the buffers' blocking_material_push, which the first momentum
  // overwrites. A call with no blocking face gives no scale: g counts as it is.
  const Buffer<double>* material_face_scale = nullptr;
  if (!context.blocking_faces.empty()) {
    const double* material_diagonal =
        FindMaterialFaceVector(arrays, kMaterialDiagonalVector, context.near_faces.size());
    for (std::size_t near_face = 0; near_face < context.near_faces.size(); ++near_face) {
      const std::uint32_t blocking_index = context.near_faces[near_face].blocking_face_index;
      if (blocking_index != kNoBlockingFace) {
        arrays.blocking_material_push.data()[blocking_index] =
            context.blocking_faces[blocking_index].face_mass / material_diagonal[near_face];
      }
    }
    material_face_scale = &arrays.blocking_material_push;
  }
  return MapPressureResult(
      pressure::ComputeOwnWeight(
          *context.equations,
          &arrays.scaled_error,
          material_face_scale,
          arrays.pressure_diagonal,
          context.blobs->diagonal
      )
  );
}

// Step 4 for the near faces: the base momentum of near face f is its face mass x its velocity before pressure, less,
// for each rate point use of its unknown in rate point order, stored coefficient x sqrt(step duration x weight) x
// rate_from_solids, into the working vector kMaterialBaseMomentumVector. No pressure enters: the push of the pressure
// on a blocking face is added with the momentum (ApplyMomentum).
void ApplyBaseMomentumOfNearFaces(const SolveContext& context) {
  ViscosityArrays& arrays = context.buffers->arrays();
  const double step_duration = context.buffers->rate_point_step_duration();
  double* base_momentum = FindMaterialFaceVector(arrays, kMaterialBaseMomentumVector, context.near_faces.size());
  for (std::size_t near_face = 0; near_face < context.near_faces.size(); ++near_face) {
    const ViscousMaterialFace& face = context.near_faces[near_face];
    double momentum = face.face_mass * face.velocity_before_pressure;
    const std::size_t unknown = context.face_place_count + near_face;
    const std::uint32_t first_use = arrays.first_use_of_face.data()[unknown];
    const std::uint32_t end_use = arrays.first_use_of_face.data()[unknown + 1];
    for (std::uint32_t use = first_use; use < end_use; ++use) {
      const RatePointUse& point_use = arrays.point_uses.data()[use];
      const DeformationRatePoint& point = arrays.points.data()[point_use.point_index];
      const double scale = std::sqrt(step_duration * point.point_weight);
      momentum -= point_use.coefficient * (scale * point.rate_from_solids);
    }
    base_momentum[near_face] = momentum;
  }
}

// Step 4 for the free solids: matrix row r of the base momentum of free solid s is the matrix row of its 6 x 6 mass
// block times its motion before pressure (the equations' free_solid_motion_before_pressure), one running sum, less the
// sum over the rate points that store the solid of the stored R[r] x sqrt(step duration x weight) x rate_from_solids:
// one partial for each cell block, the points of the block in point order, then math::TreeSumOf over the blocks. It is
// written into the working vector kFreeSolidBaseMomentumVector. The pressure's push is added with the momentum.
void ApplyBaseMomentumOfFreeSolids(const SolveContext& context) {
  ViscosityArrays& arrays = context.buffers->arrays();
  const double step_duration = context.buffers->rate_point_step_duration();
  const double* motion_before_pressure = context.equations->free_solid_motion_before_pressure.data();
  double* base_momentum = FindFreeSolidVector(arrays, kFreeSolidBaseMomentumVector, context.free_solid_count);
  for (std::size_t free_solid = 0; free_solid < context.free_solid_count; ++free_solid) {
    const double* mass_block = arrays.free_solid_blocks.data() + (free_solid * kBlockLength);
    const double* motion = motion_before_pressure + (free_solid * kMotionValues);
    const std::int32_t solid_entry = arrays.free_solid_entries.data()[free_solid];
    for (std::size_t matrix_row = 0; matrix_row < kMotionValues; ++matrix_row) {
      double mass_part = 0.0;
      for (std::size_t column = 0; column < kMotionValues; ++column) {
        mass_part += mass_block[(kMotionValues * matrix_row) + column] * motion[column];
      }
      const double point_part =
          math::TreeSumOf(context.block_count, [&arrays, step_duration, solid_entry, matrix_row](std::size_t block) {
            double block_partial = 0.0;
            for (std::uint32_t point_index = arrays.first_point_of_block.data()[block];
                 point_index < arrays.first_point_of_block.data()[block + 1];
                 ++point_index) {
              if (arrays.solid_index_of_point.data()[point_index] != solid_entry) {
                continue;
              }
              const DeformationRatePoint& point = arrays.points.data()[point_index];
              const double scale = std::sqrt(step_duration * point.point_weight);
              const double stored_coefficient =
                  arrays.solid_point_coefficients.data()[(std::size_t{point_index} * kMotionValues) + matrix_row];
              block_partial += stored_coefficient * (scale * point.rate_from_solids);
            }
            return block_partial;
          });
      base_momentum[(free_solid * kMotionValues) + matrix_row] = mass_part - point_part;
    }
  }
}

// Step 4: the base momentum of every face place. A solved face: face inertia x velocity before pressure, plus the push
// of zero pressure with the given terms included, less, for each rate point of the face in rate point order, the stored
// coefficient x sqrt(step duration x weight) x rate_from_solids. A given face: 0 (its momentum is not read). The
// buffers' pressure_candidate holds the zero pressure and is overwritten by step 5; the blobs' zero_pressure is the
// zero q of each blob.
std::expected<void, ViscosityFailure> ApplyBaseMomentum(const SolveContext& context) {
  ViscosityArrays& arrays = context.buffers->arrays();
  for (std::uint32_t place = 0; place < context.cell_place_count; ++place) {
    arrays.pressure_candidate.data()[place] = 0.0;
  }
  const std::expected<void, ViscosityFailure> push_written = MapPressureResult(
      pressure::ComputePressurePush(
          *context.equations,
          arrays.pressure_candidate,
          context.blobs->zero_pressure,
          pressure::GivenTerms::kIncluded,
          arrays.base_momentum
      )
  );
  if (!push_written.has_value()) {
    return push_written;
  }
  const double* velocity_before_pressure = context.equations->velocity_before_pressure->data();
  const double step_duration = context.buffers->rate_point_step_duration();
  for (std::uint32_t place = 0; place < context.face_place_count; ++place) {
    const double face_inertia = arrays.face_inertia.data()[place];
    if (face_inertia == 0.0) {
      arrays.base_momentum.data()[place] = 0.0;
      continue;
    }
    double base_momentum = (face_inertia * velocity_before_pressure[place]) + arrays.base_momentum.data()[place];
    const std::uint32_t first_use = arrays.first_use_of_face.data()[place];
    const std::uint32_t end_use = arrays.first_use_of_face.data()[place + 1];
    for (std::uint32_t use = first_use; use < end_use; ++use) {
      const RatePointUse& point_use = arrays.point_uses.data()[use];
      const DeformationRatePoint& point = arrays.points.data()[point_use.point_index];
      const double scale = std::sqrt(step_duration * point.point_weight);
      base_momentum -= point_use.coefficient * (scale * point.rate_from_solids);
    }
    arrays.base_momentum.data()[place] = base_momentum;
  }
  ApplyBaseMomentumOfNearFaces(context);
  ApplyBaseMomentumOfFreeSolids(context);
  return {};
}

// What the inner solves of one call add up to.
struct SolveCounts {
  int velocity_solve_count = 0;
  int velocity_iteration_count = 0;
};

// Solves the velocity of the momentum in the buffers' momentum array into candidate_velocity (and the near faces' and
// free solids' momentum into their velocities, when the rate points hold some), gathers the velocity of each blocking
// face from the near face that points at it, and counts the solve. Reads the cancel flag first, then tells the starting
// callback (when the call has one) the number of this solve, just before the solve runs, and tells the finished
// callback the count after the solve has been counted.
std::expected<VelocitySolveReport, ViscosityFailure> ApplyInnerSolve(
    const SolveContext& context,
    const ViscositySettings& settings,
    const std::atomic<bool>* cancel_requested,
    SolveCounts& counts
) {
  if (cancel_requested != nullptr && cancel_requested->load()) {
    return std::unexpected(BuildFailure(ViscosityError::kCancelled));
  }
  if (context.on_inner_solve_starting != nullptr && *context.on_inner_solve_starting) {
    (*context.on_inner_solve_starting)(counts.velocity_solve_count + 1);
  }
  ViscosityArrays& arrays = context.buffers->arrays();
  const bool has_near_faces = !context.near_faces.empty();
  const bool has_free_solids = context.free_solid_count != 0;
  const std::expected<VelocitySolveReport, ViscosityFailure> report = SolveVelocity(
      *context.buffers,
      settings.velocity_solve,
      arrays.momentum,
      has_near_faces ? &arrays.material_face_momentum : nullptr,
      has_free_solids ? &arrays.free_solid_momentum : nullptr,
      arrays.candidate_velocity,
      has_near_faces ? &arrays.material_face_velocity : nullptr,
      has_free_solids ? &arrays.free_solid_motion : nullptr
  );
  if (!report.has_value()) {
    return report;
  }
  GatherBlockingVelocities(context, arrays.material_face_velocity.data(), arrays.blocking_material_velocity.data());
  ++counts.velocity_solve_count;
  counts.velocity_iteration_count += report->iteration_count;
  if (context.on_inner_solve_finished != nullptr && *context.on_inner_solve_finished) {
    (*context.on_inner_solve_finished)(counts.velocity_solve_count);
  }
  return report;
}

// The velocities that pressure's pieces take as given: the blocking faces' (the solved w of the near face that points
// at each) and the free solids' motion, both from the last inner solve.
pressure::CoupledVelocities ToCoupledVelocities(const SolveContext& context) {
  const ViscosityArrays& arrays = context.buffers->arrays();
  return {
      .blocking_material_velocity = &arrays.blocking_material_velocity,
      .free_solid_motion = &arrays.free_solid_motion,
  };
}

// Whether a momentum includes the base momentum.
enum class BaseMomentum : std::uint8_t {
  kIncluded,
  kLeftOut,
};

// The momentum for the pressure `pressure` and the blob pressures `blob_pressure`: the push of the pressure with the
// given terms left out (the far end of a blob connection at q_j), plus the base momentum when `base_momentum` is
// kIncluded, into the buffers' momentum (the faces), material_face_momentum (the near faces) and free_solid_momentum
// (the free solids). A near face that points at a blocking face gets that face's push dt A_k (p_low - p_high) and
// the free solid its push of the pressure (pressure::ComputeCoupledPush, which is pressure only: no reference pressure
// and no given velocity); a near face that points at none gets no push.
std::expected<void, ViscosityFailure> ApplyMomentum(
    const SolveContext& context,
    const grid::CellValues<double>& pressure,
    const Buffer<double>& blob_pressure,
    BaseMomentum base_momentum
) {
  ViscosityArrays& arrays = context.buffers->arrays();
  const std::expected<void, ViscosityFailure> push_written = MapPressureResult(
      pressure::ComputePressurePush(
          *context.equations,
          pressure,
          blob_pressure,
          pressure::GivenTerms::kLeftOut,
          arrays.momentum
      )
  );
  if (!push_written.has_value()) {
    return push_written;
  }
  const std::expected<void, ViscosityFailure> coupled_push_written = MapPressureResult(
      pressure::ComputeCoupledPush(*context.equations, pressure, arrays.blocking_material_push, arrays.free_solid_push)
  );
  if (!coupled_push_written.has_value()) {
    return coupled_push_written;
  }
  const bool is_base_included = base_momentum == BaseMomentum::kIncluded;
  const std::size_t near_face_count = context.near_faces.size();
  const double* base_of_near_faces = FindMaterialFaceVector(arrays, kMaterialBaseMomentumVector, near_face_count);
  for (std::size_t near_face = 0; near_face < near_face_count; ++near_face) {
    const std::uint32_t blocking_index = context.near_faces[near_face].blocking_face_index;
    double momentum = blocking_index == kNoBlockingFace ? 0.0 : arrays.blocking_material_push.data()[blocking_index];
    if (is_base_included) {
      momentum += base_of_near_faces[near_face];
    }
    arrays.material_face_momentum.data()[near_face] = momentum;
  }
  const std::size_t motion_value_count = context.free_solid_count * kMotionValues;
  const double* base_of_free_solids =
      FindFreeSolidVector(arrays, kFreeSolidBaseMomentumVector, context.free_solid_count);
  for (std::size_t value = 0; value < motion_value_count; ++value) {
    double momentum = arrays.free_solid_push.data()[value];
    if (is_base_included) {
      momentum += base_of_free_solids[value];
    }
    arrays.free_solid_momentum.data()[value] = momentum;
  }
  if (!is_base_included) {
    return {};
  }
  for (std::uint32_t place = 0; place < context.face_place_count; ++place) {
    arrays.momentum.data()[place] += arrays.base_momentum.data()[place];
  }
  return {};
}

// Step 7: the direction of one outer iteration into `direction` and `blob_direction` (the blob entries): the volume
// error over the diagonal in a cell with an equation and in each blob (E_j / diagonal_j), 0 elsewhere. A cell whose
// diagonal is not above 0 and whose volume error is not 0 has no usable direction: kPressureSolveDidNotConverge there;
// a blob has no cell to name, so its failure carries no cell place. A blob's diagonal is S_j plus non-negative terms
// and S_j is above 0, so a blob fails kPressureSolveDidNotConverge only when its diagonal is not a number (it is not
// above 0 then) while its volume error is not 0; a direction that is not finite fails kNotFinite.
std::expected<void, ViscosityFailure>
ApplyDirection(const SolveContext& context, grid::CellValues<double>& direction, double* blob_direction) {
  const ViscosityArrays& arrays = context.buffers->arrays();
  for (std::uint32_t place = 0; place < context.cell_place_count; ++place) {
    const double volume_error = arrays.imbalance.data()[place];
    const double diagonal = arrays.pressure_diagonal.data()[place];
    if (diagonal > 0.0) {
      direction.data()[place] = volume_error / diagonal;
    } else if (volume_error == 0.0) {
      direction.data()[place] = 0.0;
    } else {
      return std::unexpected(BuildCellFailure(ViscosityError::kPressureSolveDidNotConverge, place, volume_error));
    }
    if (!math::IsFinite(direction.data()[place])) {
      return std::unexpected(BuildCellFailure(ViscosityError::kNotFinite, place, direction.data()[place]));
    }
  }
  const BlobWork& blobs = *context.blobs;
  for (std::uint32_t blob = 0; blob < blobs.count; ++blob) {
    const double volume_error = blobs.volume_error.data()[blob];
    const double diagonal = blobs.diagonal.data()[blob];
    if (diagonal > 0.0) {
      blob_direction[blob] = volume_error / diagonal;
    } else if (volume_error == 0.0) {
      blob_direction[blob] = 0.0;
    } else {
      return std::unexpected(
          BuildCellFailure(ViscosityError::kPressureSolveDidNotConverge, grid::kNoIndex, volume_error)
      );
    }
    if (!math::IsFinite(blob_direction[blob])) {
      return std::unexpected(BuildCellFailure(ViscosityError::kNotFinite, grid::kNoIndex, blob_direction[blob]));
    }
  }
  return {};
}

// Makes the pair (direction, response) at kept index `kept_index_of_pair` orthogonal to the pairs before it, in the
// order they were kept: response -= overlap x kept response and direction -= overlap x kept direction, with overlap =
// response . kept response (the cells, then the blobs); then divides both by the norm of the response. The blob entries
// of the pair are the kept blocks of the blobs' work. Fails kPressureSolveDidNotConverge when the norm is 0 or not
// finite (magnitude the norm).
std::expected<void, ViscosityFailure> ApplyOrthonormalPair(const SolveContext& context, int kept_index_of_pair) {
  ViscosityArrays& arrays = context.buffers->arrays();
  const BlobWork& blobs = *context.blobs;
  const auto kept_index = static_cast<std::size_t>(kept_index_of_pair);
  grid::CellValues<double>& direction = arrays.kept_directions[kept_index];
  grid::CellValues<double>& response = arrays.kept_responses[kept_index];
  double* blob_direction = blobs.kept_directions[kept_index].data();
  double* blob_response = blobs.kept_responses[kept_index].data();
  for (std::size_t previous = 0; previous < kept_index; ++previous) {
    const grid::CellValues<double>& previous_response = arrays.kept_responses[previous];
    const grid::CellValues<double>& previous_direction = arrays.kept_directions[previous];
    const double* previous_blob_response = blobs.kept_responses[previous].data();
    const double* previous_blob_direction = blobs.kept_directions[previous].data();
    const double overlap =
        ComputeJointDot(context, response.data(), previous_response.data(), blob_response, previous_blob_response);
    for (std::uint32_t place = 0; place < context.cell_place_count; ++place) {
      response.data()[place] -= overlap * previous_response.data()[place];
      direction.data()[place] -= overlap * previous_direction.data()[place];
    }
    for (std::uint32_t blob = 0; blob < blobs.count; ++blob) {
      blob_response[blob] -= overlap * previous_blob_response[blob];
      blob_direction[blob] -= overlap * previous_blob_direction[blob];
    }
  }
  const double norm =
      std::sqrt(ComputeJointDot(context, response.data(), response.data(), blob_response, blob_response));
  if (!math::IsFinite(norm) || norm <= 0.0) {
    return std::unexpected(BuildCellFailure(ViscosityError::kPressureSolveDidNotConverge, grid::kNoIndex, norm));
  }
  for (std::uint32_t place = 0; place < context.cell_place_count; ++place) {
    response.data()[place] /= norm;
    direction.data()[place] /= norm;
  }
  for (std::uint32_t blob = 0; blob < blobs.count; ++blob) {
    blob_response[blob] /= norm;
    blob_direction[blob] /= norm;
  }
  return {};
}

// Copies `count` values from a vector in CPU memory into a blob Buffer.
void ApplyBlobCopy(const double* source, std::uint32_t count, Buffer<double>& target) {
  for (std::uint32_t blob = 0; blob < count; ++blob) {
    target.data()[blob] = source[blob];
  }
}

// Steps 6 and 7 for one outer iteration that was not accepted: the direction, its inner solve, its response, the
// orthonormal pair and the move of the pressure and of the blob pressures. `kept_count` is the number of pairs held and
// gives the kept index; when every kept index is in use, all kept pairs are dropped (design 06 step 11): kept_count
// goes back to 0, the new pair goes to index 0 and is made orthogonal to none, and each pair after it only to those
// kept since. The pairs above kept_count are not read again before they are overwritten. The blob entries go the same
// way as the cells: the direction E_j / diagonal_j, the push with the far end of each blob connection at the
// direction's blob entry (given terms left out), the response by the blob form of ComputeVolumeError (given terms left
// out), the same pair made orthonormal with the cells, and q_j moves by the same step.
std::expected<void, ViscosityFailure> ApplyPressureCorrection(
    const SolveContext& context,
    const ViscositySettings& settings,
    const std::atomic<bool>* cancel_requested,
    int& kept_count,
    SolveCounts& counts
) {
  ViscosityArrays& arrays = context.buffers->arrays();
  const BlobWork& blobs = *context.blobs;
  if (kept_count == settings.kept_response_count) {
    kept_count = 0;
  }
  const auto kept_index = static_cast<std::size_t>(kept_count);
  grid::CellValues<double>& direction = arrays.kept_directions[kept_index];
  grid::CellValues<double>& response = arrays.kept_responses[kept_index];
  double* blob_direction = blobs.kept_directions[kept_index].data();
  double* blob_response = blobs.kept_responses[kept_index].data();
  const std::expected<void, ViscosityFailure> direction_found = ApplyDirection(context, direction, blob_direction);
  if (!direction_found.has_value()) {
    return direction_found;
  }
  const std::expected<void, ViscosityFailure> mean_removed =
      MapPressureResult(pressure::ApplyZeroMeanToSealedBlobs(*context.equations, direction, *context.pressure_buffers));
  if (!mean_removed.has_value()) {
    return mean_removed;
  }
  ApplyBlobCopy(blob_direction, blobs.count, blobs.direction);
  const std::expected<void, ViscosityFailure> momentum_found =
      ApplyMomentum(context, direction, blobs.direction, BaseMomentum::kLeftOut);
  if (!momentum_found.has_value()) {
    return momentum_found;
  }
  const std::expected<VelocitySolveReport, ViscosityFailure> solved =
      ApplyInnerSolve(context, settings, cancel_requested, counts);
  if (!solved.has_value()) {
    return std::unexpected(solved.error());
  }
  const std::expected<void, ViscosityFailure> response_found = MapPressureResult(
      pressure::ComputeVolumeError(
          *context.equations,
          direction,
          blobs.direction,
          arrays.candidate_velocity,
          ToCoupledVelocities(context),
          pressure::GivenTerms::kLeftOut,
          response,
          blobs.response
      )
  );
  if (!response_found.has_value()) {
    return response_found;
  }
  for (std::uint32_t blob = 0; blob < blobs.count; ++blob) {
    blob_response[blob] = blobs.response.data()[blob];
  }
  const std::expected<void, ViscosityFailure> pair_made = ApplyOrthonormalPair(context, kept_count);
  if (!pair_made.has_value()) {
    return pair_made;
  }
  const double step =
      ComputeJointDot(context, arrays.imbalance.data(), response.data(), blobs.volume_error.data(), blob_response);
  for (std::uint32_t place = 0; place < context.cell_place_count; ++place) {
    const double moved_pressure = arrays.pressure_candidate.data()[place] - (step * direction.data()[place]);
    if (!math::IsFinite(moved_pressure)) {
      return std::unexpected(BuildCellFailure(ViscosityError::kNotFinite, place, moved_pressure));
    }
    arrays.pressure_candidate.data()[place] = moved_pressure;
  }
  for (std::uint32_t blob = 0; blob < blobs.count; ++blob) {
    const double moved_blob_pressure = blobs.pressure.data()[blob] - (step * blob_direction[blob]);
    if (!math::IsFinite(moved_blob_pressure)) {
      return std::unexpected(BuildCellFailure(ViscosityError::kNotFinite, grid::kNoIndex, moved_blob_pressure));
    }
    blobs.pressure.data()[blob] = moved_blob_pressure;
  }
  ++kept_count;
  return {};
}

// Step 6's last part: replaces the volume error of each equation cell in `imbalance` (m3/s, by cell place) with the
// error less the cell's share of its blob's incompatible_volume_rate when the blob is kSealed, by filled volume
// (pressure's ComputeErrorLessSealedShare, as SolvePressure takes it out of the error it keeps). No pressure changes a
// sealed blob's error sum, which is that rate, so without this the correction could not end. In equation order, as
// the joint steps' kErrorLessSealedShare, whose threads write one place each.
void ApplyErrorLessSealedShare(const pressure::PressureEquations& equations, grid::CellValues<double>& imbalance) {
  const pressure::EquationArrays& record = *equations.arrays;
  for (std::uint32_t equation_index = 0; equation_index < record.equation_count; ++equation_index) {
    const pressure::CellEquation& equation = record.cell_equations[equation_index];
    const std::uint32_t cell_place = equation.cell_index.value;
    imbalance.data()[cell_place] = pressure::ComputeErrorLessSealedShare(
        equation,
        equations.blobs[equation.blob_index],
        imbalance.data()[cell_place]
    );
  }
}

// What the outer loop found: the accepted check's report and the true error of the accepted velocity.
struct OuterResult {
  pressure::FlowImbalanceReport flow_imbalance;
  int pressure_iteration_count = 0;
  double largest_momentum_error = 0;
};

// Steps 5 to 7: the outer loop. Starts the pressure (and each blob's q_j at its carried value) and the candidate
// velocity, then for each outer iteration solves the candidate velocity, measures its volume error (the cells' and the
// blobs') and asks pressure's check with the blob pressures given; an iteration that the check does not accept corrects
// the pressure. Gives the report of the accepted check, or the failure.
std::expected<OuterResult, ViscosityFailure> RunOuterLoop(
    const SolveContext& context,
    const ViscositySettings& settings,
    const std::atomic<bool>* cancel_requested,
    SolveCounts& counts
) {
  ViscosityArrays& arrays = context.buffers->arrays();
  const BlobWork& blobs = *context.blobs;
  // Step 5: the start pressure, the blobs' carried pressures, and the candidate velocity from the velocity before
  // pressure (a given face keeps it).
  const std::expected<void, ViscosityFailure> started =
      MapPressureResult(pressure::ComputeStartPressure(*context.equations, arrays.pressure_candidate, blobs.pressure));
  if (!started.has_value()) {
    return std::unexpected(started.error());
  }
  const double* velocity_before_pressure = context.equations->velocity_before_pressure->data();
  for (std::uint32_t place = 0; place < context.face_place_count; ++place) {
    arrays.candidate_velocity.data()[place] = velocity_before_pressure[place];
  }
  int kept_count = 0;
  for (int outer_iteration = 0;; ++outer_iteration) {
    // Step 6: the candidate.
    const std::expected<void, ViscosityFailure> momentum_found =
        ApplyMomentum(context, arrays.pressure_candidate, blobs.pressure, BaseMomentum::kIncluded);
    if (!momentum_found.has_value()) {
      return std::unexpected(momentum_found.error());
    }
    const std::expected<VelocitySolveReport, ViscosityFailure> solved =
        ApplyInnerSolve(context, settings, cancel_requested, counts);
    if (!solved.has_value()) {
      return std::unexpected(solved.error());
    }
    const std::expected<void, ViscosityFailure> measured = MapPressureResult(
        pressure::ComputeVolumeError(
            *context.equations,
            arrays.pressure_candidate,
            blobs.pressure,
            arrays.candidate_velocity,
            ToCoupledVelocities(context),
            pressure::GivenTerms::kIncluded,
            arrays.imbalance,
            blobs.volume_error
        )
    );
    if (!measured.has_value()) {
      return std::unexpected(measured.error());
    }
    // The correction works on the volume error less each cell's share of a kSealed blob's incompatible volume rate,
    // as the pressure solve does; the check below reads the true right side.
    ApplyErrorLessSealedShare(*context.equations, arrays.imbalance);
    const std::expected<pressure::FlowImbalanceReport, pressure::PressureFailure> checked =
        pressure::CheckFlowImbalance(
            *context.equations,
            arrays.pressure_candidate,
            blobs.pressure,
            arrays.candidate_velocity,
            ToCoupledVelocities(context),
            settings.pressure_acceptance,
            *context.pressure_buffers
        );
    if (checked.has_value()) {
      return OuterResult{
          .flow_imbalance = *checked,
          .pressure_iteration_count = outer_iteration,
          .largest_momentum_error = solved->largest_momentum_error,
      };
    }
    const bool is_not_yet = checked.error().error == pressure::PressureError::kNotConverged;
    if (!is_not_yet || outer_iteration == settings.max_pressure_iterations) {
      return std::unexpected(ToViscosityFailure(checked.error()));
    }
    // Step 7: the correction.
    const std::expected<void, ViscosityFailure> corrected =
        ApplyPressureCorrection(context, settings, cancel_requested, kept_count, counts);
    if (!corrected.has_value()) {
      return std::unexpected(corrected.error());
    }
  }
}

#if defined(FLUIDITY_HAS_GPU)

// The launcher of ApplyJointSolveLoop for the GPU: the stages of the inner solve and of the joint steps start GPU
// functions, and the control record is the buffers' solve_control, in GPU memory.
class GpuJointLaunches {
 public:
  GpuJointLaunches(const JointState& state, Buffer<InnerSolveControl>& control_buffer)
      : device_(state), control_buffer_(control_buffer) {
  }

  [[nodiscard]] RunOnCallStatus
  Launch(InnerSolveStage stage, const InnerStageArgs& args, std::uint32_t thread_count) const {
    return ApplyInnerSolveStageOnGpu(device_.inner, stage, args, thread_count);
  }

  [[nodiscard]] RunOnCallStatus
  LaunchJoint(JointStage stage, const JointStageArgs& args, std::uint32_t thread_count) const {
    return ApplyJointStageOnGpu(device_, stage, args, thread_count);
  }

  // Writes the control record's start (no failure, no count).
  std::expected<void, ViscosityFailure> WriteControl(const InnerSolveControl& start_control) {
    const std::expected<void, BufferError> written =
        WriteBuffer<InnerSolveControl>(std::span<const InnerSolveControl>(&start_control, 1), control_buffer_);
    if (!written.has_value()) {
      return std::unexpected(ToViscosityFailure(written.error(), sizeof(InnerSolveControl)));
    }
    return {};
  }

  // Reads the control record; the copy waits for the GPU, so it also reports an error of the launches before it.
  std::expected<void, ViscosityFailure> ReadControl(InnerSolveControl& control) {
    const std::expected<void, BufferError> read =
        ReadBuffer<InnerSolveControl>(control_buffer_, std::span<InnerSolveControl>(&control, 1));
    if (!read.has_value()) {
      return std::unexpected(ToViscosityFailure(read.error(), sizeof(InnerSolveControl)));
    }
    return {};
  }

 private:
  const JointState& device_;
  Buffer<InnerSolveControl>& control_buffer_;
};

#endif  // defined(FLUIDITY_HAS_GPU)

// Steps 3 to 7 through the launch loop (viscosity/solve_viscosity_and_pressure_loop.h): `run_loop` runs the loop over
// the state built here, with the control record at `control`. The counts of inner solves are the loop's.
template <typename RunLoop>
std::expected<OuterResult, ViscosityFailure> RunStepsThroughLaunchLoop(
    const SolveContext& context,
    const ViscositySettings& settings,
    const std::atomic<bool>* cancel_requested,
    InnerSolveControl* control,
    const RunLoop& run_loop,
    SolveCounts& counts
) {
  const BlobWork& blob_work = *context.blobs;
  const JointBlobBuffers blobs = {
      .zero_pressure = blob_work.zero_pressure,
      .pressure = blob_work.pressure,
      .volume_error = blob_work.volume_error,
      .diagonal = blob_work.diagonal,
      .direction = blob_work.direction,
      .response = blob_work.response,
  };
  const JointState state = BuildJointState(*context.buffers, *context.equations, settings.velocity_solve, control);
  const JointSolveRun run = {
      .equations = *context.equations,
      .pressure_buffers = *context.pressure_buffers,
      .buffers = *context.buffers,
      .blobs = blobs,
      .state = state,
      .settings = settings,
      .cancel_requested = cancel_requested,
      .on_inner_solve_starting = context.on_inner_solve_starting,
      .on_inner_solve_finished = context.on_inner_solve_finished,
  };
  const std::expected<JointResult, ViscosityFailure> outcome = run_loop(run);
  if (!outcome.has_value()) {
    return std::unexpected(outcome.error());
  }
  counts.velocity_solve_count = outcome->velocity_solve_count;
  counts.velocity_iteration_count = outcome->velocity_iteration_count;
  return OuterResult{
      .flow_imbalance = outcome->flow_imbalance,
      .pressure_iteration_count = outcome->pressure_iteration_count,
      .largest_momentum_error = outcome->largest_momentum_error,
  };
}

#if defined(FLUIDITY_HAS_GPU)
// Steps 3 to 7 on the GPU: the loop with the GPU's launcher.
std::expected<OuterResult, ViscosityFailure> RunStepsOnGpu(
    const SolveContext& context,
    const ViscositySettings& settings,
    const std::atomic<bool>* cancel_requested,
    SolveCounts& counts
) {
  InnerSolveControl* control = context.buffers->arrays().solve_control.data();
  // The launcher holds the state of the loop, so it is built over the same arrays as the loop's own.
  const JointState launch_device =
      BuildJointState(*context.buffers, *context.equations, settings.velocity_solve, control);
  GpuJointLaunches launches(launch_device, context.buffers->arrays().solve_control);
  return RunStepsThroughLaunchLoop(
      context,
      settings,
      cancel_requested,
      control,
      [&launches](const JointSolveRun& run) {
        return ApplyJointSolveLoop(launches, run);
      },
      counts
  );
}
#endif  // defined(FLUIDITY_HAS_GPU)

// Steps 3 to 7 through the replay of the tests: the loop with the test's runner over a control record in CPU memory.
std::expected<OuterResult, ViscosityFailure> RunStepsOnReplay(
    const SolveContext& context,
    const ViscositySettings& settings,
    const std::atomic<bool>* cancel_requested,
    SolveCounts& counts
) {
  return RunStepsThroughLaunchLoop(
      context,
      settings,
      cancel_requested,
      context.replay->control,
      context.replay->run_steps,
      counts
  );
}

// Steps 3 to 7 on the processor of the buffers: the diagonals, the base momentum and the outer loop.
std::expected<OuterResult, ViscosityFailure> RunSteps(
    const SolveContext& context,
    const ViscositySettings& settings,
    const std::atomic<bool>* cancel_requested,
    SolveCounts& counts
) {
#if defined(FLUIDITY_HAS_GPU)
  if (context.buffers->run_on() == RunOn::kGpu) {
    return RunStepsOnGpu(context, settings, cancel_requested, counts);
  }
#endif
  if (context.replay != nullptr) {
    return RunStepsOnReplay(context, settings, cancel_requested, counts);
  }
  const std::expected<void, ViscosityFailure> diagonals_found = ApplyDiagonals(context);
  if (!diagonals_found.has_value()) {
    return std::unexpected(diagonals_found.error());
  }
  const std::expected<void, ViscosityFailure> base_found = ApplyBaseMomentum(context);
  if (!base_found.has_value()) {
    return std::unexpected(base_found.error());
  }
  return RunOuterLoop(context, settings, cancel_requested, counts);
}

// Copies the first `count` values of `from` into `to`, both on the processor of the buffers, for the outputs of step 9
// on the GPU. Fails with the buffer failure of the copy.
std::expected<void, ViscosityFailure>
CopyOutputValues(const Buffer<double>& from, std::size_t count, Buffer<double>& to) {
  const std::expected<void, BufferError> copied = CopyBuffer(from, 0, count, to, 0);
  if (!copied.has_value()) {
    return std::unexpected(ToViscosityFailure(copied.error(), 0));
  }
  return {};
}

// Binds the blobs' vectors to the viscosity buffers' sealed_gas_blob_vectors and, when `is_zeroed_here`, zeroes the
// first `blob_count` entries of each, so a call starts from the same values whatever the call before left. The CPU
// solve's own steps need it; the launch loop zeroes the vectors with its first launches (ApplyJointSolveLoop), on the
// GPU, where they are GPU memory, and in the replay of the tests, which then proves the launches on vectors that the
// call before left with values. Allocates nothing.
// Fails kBuffersTooSmall (magnitude the blob count, limit the buffers' blob count) when the equations hold more sealed
// gas blobs than the buffers were built for, before any vector is written.
std::expected<BlobWork, ViscosityFailure>
BindBlobWork(ViscosityBuffers& buffers, std::uint32_t blob_count, bool is_zeroed_here) {
  ViscosityArrays& arrays = buffers.arrays();
  const std::uint32_t max_blob_count = buffers.settings().max_sealed_gas_blobs;
  // BuildViscosityBuffers always takes kSealedGasBlobVectors vectors; a debug assertion states it, and no test can
  // reach a buffer set that holds another count.
  assert(arrays.sealed_gas_blob_vectors.size() == kSealedGasBlobVectors);
  const bool is_every_blob_held = blob_count <= max_blob_count;
  if (!is_every_blob_held) {
    ViscosityFailure failure = BuildFailure(ViscosityError::kBuffersTooSmall);
    failure.magnitude = static_cast<double>(blob_count);
    failure.limit = static_cast<double>(max_blob_count);
    return std::unexpected(failure);
  }
  std::vector<Buffer<double>>& vectors = arrays.sealed_gas_blob_vectors;
  if (is_zeroed_here) {
    for (Buffer<double>& vector : vectors) {
      for (std::uint32_t blob = 0; blob < blob_count; ++blob) {
        vector.data()[blob] = 0.0;
      }
    }
  }
  const std::span<Buffer<double>> all_vectors(vectors);
  return BlobWork{
      .count = blob_count,
      .zero_pressure = vectors[kBlobZeroPressureVector],
      .pressure = vectors[kBlobPressureVector],
      .volume_error = vectors[kBlobVolumeErrorVector],
      .diagonal = vectors[kBlobDiagonalVector],
      .direction = vectors[kBlobDirectionVector],
      .response = vectors[kBlobResponseVector],
      .kept_directions = all_vectors.subspan(kFirstBlobKeptDirectionVector, kKeptDirectionCount),
      .kept_responses = all_vectors.subspan(kFirstBlobKeptResponseVector, kKeptDirectionCount),
  };
}

// Step 9's first two outputs: the accepted pressure, then the velocity, each copied to the caller's array (a copy on
// the GPU, a loop on the CPU), with `on_output_array_written` told 1 then 2 after each. Fails with the buffer failure
// of a copy on the GPU.
std::expected<void, ViscosityFailure> WritePressureAndVelocity(
    const SolveContext& context,
    const pressure::SolvedArrays& outputs,
    const OnOutputArrayWritten& on_output_array_written
) {
  ViscosityArrays& arrays = context.buffers->arrays();
  const bool is_gpu = context.buffers->run_on() == RunOn::kGpu;
  if (is_gpu) {
    const std::expected<void, ViscosityFailure> copied =
        CopyOutputValues(arrays.pressure_candidate.buffer(), context.cell_place_count, outputs.pressure->buffer());
    if (!copied.has_value()) {
      return copied;
    }
  } else {
    std::copy_n(arrays.pressure_candidate.data(), context.cell_place_count, outputs.pressure->data());
  }
  if (on_output_array_written) {
    on_output_array_written(1);
  }
  if (is_gpu) {
    const std::expected<void, ViscosityFailure> copied = CopyOutputValues(
        arrays.candidate_velocity.buffer(),
        context.face_place_count,
        outputs.velocity_after_pressure->buffer()
    );
    if (!copied.has_value()) {
      return copied;
    }
  } else {
    std::copy_n(arrays.candidate_velocity.data(), context.face_place_count, outputs.velocity_after_pressure->data());
  }
  if (on_output_array_written) {
    on_output_array_written(2);
  }
  return {};
}

// Step 9's coupling outputs, each read from its array of the buffers into the caller's span (CPU memory), on either
// processor: the accepted q of each sealed gas blob, the solved velocity of each blocking-material face (the w of the
// near face that points at it, which the last inner solve copied into the buffers' blocking_material_velocity), the w
// of each near face and the motion of each free solid. The last inner solve of an accepted call is the candidate's, so
// the arrays hold the accepted velocity. Four reads at most, of 8 bytes for each blob, blocking face and near face and
// 48 for each free solid, once for each call. Fails with the buffer failure of a read on the GPU.
std::expected<void, ViscosityFailure> ReadCouplingOutputs(
    const SolveContext& context,
    const pressure::SolvedArrays& outputs,
    const ViscousCouplingArrays& extra
) {
  const ViscosityArrays& arrays = context.buffers->arrays();
  const std::span<double> blob_pressure = outputs.sealed_gas_pressure;
  const std::span<double> blocking_velocity = outputs.blocking_material_velocity_after_pressure;
  const std::span<double> near_face_velocity = extra.material_face_velocity_after_solve;
  const std::span<double> free_solid_motion = extra.free_solid_motion;
  const std::array<std::expected<void, BufferError>, 4> reads = {
      blob_pressure.empty() ? std::expected<void, BufferError>{}
                            : ReadBuffer<double>(context.blobs->pressure, 0, blob_pressure),
      blocking_velocity.empty() ? std::expected<void, BufferError>{}
                                : ReadBuffer<double>(arrays.blocking_material_velocity, 0, blocking_velocity),
      near_face_velocity.empty() ? std::expected<void, BufferError>{}
                                 : ReadBuffer<double>(arrays.material_face_velocity, 0, near_face_velocity),
      free_solid_motion.empty() ? std::expected<void, BufferError>{}
                                : ReadBuffer<double>(arrays.free_solid_motion, 0, free_solid_motion),
  };
  const std::array<std::size_t, 4> byte_counts = {
      blob_pressure.size_bytes(),
      blocking_velocity.size_bytes(),
      near_face_velocity.size_bytes(),
      free_solid_motion.size_bytes(),
  };
  for (std::size_t read = 0; read < reads.size(); ++read) {
    if (!reads[read].has_value()) {
      return std::unexpected(ToViscosityFailure(reads[read].error(), byte_counts[read]));
    }
  }
  return {};
}

// The joint solve with the callbacks of the private forms; both may be empty. The public call and the private forms
// are this function with their callbacks.
// NOLINTBEGIN(bugprone-easily-swappable-parameters): the two callbacks are named at the calls below.
std::expected<ViscosityResult, ViscosityFailure> SolveWithCallbacks(
    const ViscosityInputs& inputs,
    const ViscositySettings& settings,
    const std::atomic<bool>* cancel_requested,
    ViscosityBuffers& buffers,
    pressure::SolvedArrays& outputs,
    ViscousCouplingArrays extra,
    const OnOutputArrayWritten& on_output_array_written,
    const OnInnerSolveStarting& on_inner_solve_starting,
    const OnInnerSolveFinished& on_inner_solve_finished,
    const JointLoopReplay* replay
) {
  // Step 1: the mark is 0 from the start, then the checks in the order of Fails.
  outputs.step_try = 0;
  const ViscosityFailure problem = CheckInputs(inputs, settings, buffers, outputs, extra);
  if (problem.error != ViscosityError::kNone) {
    return std::unexpected(problem);
  }
  SolveContext context;
  context.equations = inputs.pressure_equations;
  context.pressure_buffers = inputs.pressure_buffers;
  context.buffers = &buffers;
  context.grid = inputs.rate_point_inputs.grid;
  context.near_faces = inputs.rate_point_inputs.material_faces;
  context.blocking_faces = inputs.blocking_material_faces;
  context.on_inner_solve_starting = &on_inner_solve_starting;
  context.on_inner_solve_finished = &on_inner_solve_finished;
  context.replay = replay;
  context.free_solid_count = static_cast<std::uint32_t>(inputs.rate_point_inputs.free_solids.size());
  context.block_count = context.grid->counts().cell_blocks;
  context.face_place_count = context.block_count * static_cast<std::uint32_t>(grid::kFacePlacesPerBlock);
  context.cell_place_count = context.block_count * static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);

  // Step 2: the arrays, the face inertia (the first pressure piece) and the rate points built with that face inertia.
  const std::expected<void, ViscosityFailure> bound = BindWorkArrays(buffers, *context.grid);
  if (!bound.has_value()) {
    return std::unexpected(bound.error());
  }
  // The sealed gas blobs' vectors are the buffers' own, one value for each blob (none without a blob). Nothing in them
  // reaches the outputs before step 9.
  const std::expected<BlobWork, ViscosityFailure> blob_work = BindBlobWork(
      buffers,
      context.equations->sealed_gas_blob_count,
      replay == nullptr && buffers.run_on() == RunOn::kCpu
  );
  if (!blob_work.has_value()) {
    return std::unexpected(blob_work.error());
  }
  context.blobs = &*blob_work;
  ViscosityArrays& arrays = buffers.arrays();
  const std::expected<void, ViscosityFailure> inertia_found =
      MapPressureResult(pressure::ComputeFaceInertia(*context.equations, arrays.face_inertia));
  if (!inertia_found.has_value()) {
    return std::unexpected(inertia_found.error());
  }
  // The face inertia and the free solids' motion before pressure have one source, the equations (and their buffers'
  // face_inertia): the rate points are built with them.
  RatePointInputs rate_point_inputs = inputs.rate_point_inputs;
  rate_point_inputs.face_inertia = &arrays.face_inertia;
  rate_point_inputs.free_solid_motion_before_pressure = context.equations->free_solid_motion_before_pressure;
  const std::expected<void, ViscosityFailure> built = BuildRatePoints(rate_point_inputs, buffers);
  if (!built.has_value()) {
    return std::unexpected(built.error());
  }
  const std::expected<void, ViscosityFailure> one_source = CheckBlockingFacesHaveOneSource(context);
  if (!one_source.has_value()) {
    return std::unexpected(one_source.error());
  }

  // Steps 3 to 7: the diagonals, the base momentum and the outer loop.
  SolveCounts counts;
  const std::expected<OuterResult, ViscosityFailure> outcome = RunSteps(context, settings, cancel_requested, counts);
  if (!outcome.has_value()) {
    return std::unexpected(outcome.error());
  }

  // Step 8: the power lost and the viscous push on the solids at the accepted velocity, and the offset of the accepted
  // pressure. Each can fail, so all come before the first output is written.
  const std::span<const double> near_face_velocity(arrays.material_face_velocity.data(), context.near_faces.size());
  const std::span<const double> free_solid_motion(
      arrays.free_solid_motion.data(),
      context.free_solid_count * kMotionValues
  );
  const std::expected<double, ViscosityFailure> power_lost =
      ComputePowerLostToViscosity(buffers, arrays.candidate_velocity, near_face_velocity, free_solid_motion);
  if (!power_lost.has_value()) {
    return std::unexpected(power_lost.error());
  }
  // The buffers' push array holds max_solids entries, and the BuildRatePoints of step 2 failed with kBuffersTooSmall
  // for more solids than that, so the array holds an entry for every solid here.
  // On the GPU the push is found by the GPU and copied to the buffers' CPU array (ComputeViscousPushOnSolidsOnValues).
  const std::size_t solid_count = inputs.rate_point_inputs.solids.size();
  const std::span<ViscousPushOnSolid> push_on_solids(arrays.push_on_solids_cpu.data(), solid_count);
  const std::expected<void, ViscosityFailure> push_found = ComputeViscousPushOnSolidsOnValues(
      buffers,
      arrays.candidate_velocity,
      near_face_velocity,
      free_solid_motion,
      push_on_solids
  );
  if (!push_found.has_value()) {
    return std::unexpected(push_found.error());
  }
  const std::expected<void, ViscosityFailure> offset_applied = MapPressureResult(
      pressure::ApplyPressureOffset(*context.equations, arrays.pressure_candidate, *context.pressure_buffers)
  );
  if (!offset_applied.has_value()) {
    return std::unexpected(offset_applied.error());
  }

  // Step 9: the outputs, the mark last. Nothing can fail from here on, except a copy on the GPU (a fault of the GPU,
  // not of the call: the mark is still 0 then).
  const std::expected<void, ViscosityFailure> written =
      WritePressureAndVelocity(context, outputs, on_output_array_written);
  if (!written.has_value()) {
    return std::unexpected(written.error());
  }
  // The coupling outputs, in CPU memory; the blobs' q is this step's value, never the carried one of the step before.
  const std::expected<void, ViscosityFailure> read = ReadCouplingOutputs(context, outputs, extra);
  if (!read.has_value()) {
    return std::unexpected(read.error());
  }
  // Array 3 is told after every coupling output is written (the callback order of the GPU's joint solve, see
  // OnOutputArrayWritten); a failed read above returned before it.
  if (on_output_array_written && context.blobs->count > 0) {
    on_output_array_written(3);
  }
  outputs.step_try = context.equations->step_try;
  ViscosityResult result;
  result.flow_imbalance = outcome->flow_imbalance;
  result.pressure_iteration_count = outcome->pressure_iteration_count;
  result.velocity_solve_count = counts.velocity_solve_count;
  result.velocity_iteration_count = counts.velocity_iteration_count;
  result.largest_momentum_error = outcome->largest_momentum_error;
  result.power_lost_to_viscosity = *power_lost;
  result.viscous_push_on_solids = push_on_solids;
  return result;
}
// NOLINTEND(bugprone-easily-swappable-parameters)

}  // namespace

JointState BuildJointState(
    ViscosityBuffers& buffers,
    const pressure::PressureEquations& equations,
    const VelocitySolveSettings& settings,
    InnerSolveControl* control
) {
  ViscosityArrays& arrays = buffers.arrays();
  JointState state;
  const bool has_near_faces = buffers.material_face_count() != 0;
  const bool has_free_solids = buffers.free_solid_count() != 0;
  const InnerSolveRecords records = {
      .material_face_momentum = has_near_faces ? arrays.material_face_momentum.data() : nullptr,
      .material_face_velocity = has_near_faces ? arrays.material_face_velocity.data() : nullptr,
      .free_solid_momentum = has_free_solids ? arrays.free_solid_momentum.data() : nullptr,
      .free_solid_motion = has_free_solids ? arrays.free_solid_motion.data() : nullptr,
  };
  state.inner = BuildInnerSolveState(buffers, arrays.momentum, arrays.candidate_velocity, settings, records, control);
  // The joint solve's step 3 (kDiagonal) makes the factors of the free solids, so no inner solve makes them again.
  state.inner.is_factor_wanted = 0;
  state.velocity_before_pressure = equations.velocity_before_pressure->data();
  state.base_momentum = arrays.base_momentum.data();
  state.momentum = arrays.momentum.data();
  state.imbalance = arrays.imbalance.data();
  state.pressure_diagonal = arrays.pressure_diagonal.data();
  state.pressure_candidate = arrays.pressure_candidate.data();
  state.cell_place_count = arrays.cell_viscosity.block_count() * static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
  state.cell_equations = equations.arrays->cell_equations;
  state.equation_count = equations.arrays->equation_count;
  state.liquid_blobs = equations.blobs.data();
  state.blob_count = equations.sealed_gas_blob_count;
  if (state.blob_count != 0) {
    std::vector<Buffer<double>>& blob_vectors = arrays.sealed_gas_blob_vectors;
    state.blob_pressure = blob_vectors[kBlobPressureVector].data();
    state.blob_volume_error = blob_vectors[kBlobVolumeErrorVector].data();
    state.blob_direction = blob_vectors[kBlobDirectionVector].data();
    state.blob_response = blob_vectors[kBlobResponseVector].data();
    state.blob_diagonal = blob_vectors[kBlobDiagonalVector].data();
  }
  state.blocking_material_push = arrays.blocking_material_push.data();
  state.blocking_material_velocity = arrays.blocking_material_velocity.data();
  const std::size_t near_face_count = buffers.material_face_count();
  if (near_face_count != 0) {
    state.material_blocking_index = arrays.material_face_blocking_index.data();
    state.material_velocity_before_pressure = arrays.material_face_velocity_before_pressure.data();
    state.material_base_momentum = FindMaterialFaceVector(arrays, kMaterialBaseMomentumVector, near_face_count);
    state.material_momentum = arrays.material_face_momentum.data();
    state.material_velocity = arrays.material_face_velocity.data();
  }
  const std::size_t free_solid_count = buffers.free_solid_count();
  if (free_solid_count != 0) {
    state.motion_before_pressure = arrays.free_solid_motion_before_pressure.data();
    state.solid_base_momentum = FindFreeSolidVector(arrays, kFreeSolidBaseMomentumVector, free_solid_count);
    state.solid_push = arrays.free_solid_push.data();
    state.solid_momentum = arrays.free_solid_momentum.data();
  }
  return state;
}

std::expected<ViscosityResult, ViscosityFailure> SolveViscosityAndPressureReportingWrites(
    const ViscosityInputs& inputs,
    const ViscositySettings& settings,
    const std::atomic<bool>* cancel_requested,
    ViscosityBuffers& buffers,
    pressure::SolvedArrays& outputs,
    ViscousCouplingArrays extra,
    const OnOutputArrayWritten& on_output_array_written
) {
  return SolveWithCallbacks(
      inputs,
      settings,
      cancel_requested,
      buffers,
      outputs,
      extra,
      on_output_array_written,
      {},
      {},
      nullptr
  );
}

std::expected<ViscosityResult, ViscosityFailure> SolveViscosityAndPressureReportingSolves(
    const ViscosityInputs& inputs,
    const ViscositySettings& settings,
    const std::atomic<bool>* cancel_requested,
    ViscosityBuffers& buffers,
    pressure::SolvedArrays& outputs,
    ViscousCouplingArrays extra,
    const OnInnerSolveStarting& on_inner_solve_starting,
    const OnInnerSolveFinished& on_inner_solve_finished
) {
  return SolveWithCallbacks(
      inputs,
      settings,
      cancel_requested,
      buffers,
      outputs,
      extra,
      {},
      on_inner_solve_starting,
      on_inner_solve_finished,
      nullptr
  );
}

std::expected<ViscosityResult, ViscosityFailure> SolveViscosityAndPressure(
    const ViscosityInputs& inputs,
    const ViscositySettings& settings,
    const std::atomic<bool>* cancel_requested,
    ViscosityBuffers& buffers,
    pressure::SolvedArrays& outputs,
    ViscousCouplingArrays extra
) {
  return SolveWithCallbacks(inputs, settings, cancel_requested, buffers, outputs, extra, {}, {}, {}, nullptr);
}

std::expected<ViscosityResult, ViscosityFailure> SolveViscosityAndPressureThroughLoop(
    const ViscosityInputs& inputs,
    const ViscositySettings& settings,
    const std::atomic<bool>* cancel_requested,
    ViscosityBuffers& buffers,
    pressure::SolvedArrays& outputs,
    ViscousCouplingArrays extra,
    const OnInnerSolveStarting& on_inner_solve_starting,
    const OnInnerSolveFinished& on_inner_solve_finished,
    const JointLoopReplay& replay
) {
  return SolveWithCallbacks(
      inputs,
      settings,
      cancel_requested,
      buffers,
      outputs,
      extra,
      {},
      on_inner_solve_starting,
      on_inner_solve_finished,
      &replay
  );
}

}  // namespace fluidity::viscosity
