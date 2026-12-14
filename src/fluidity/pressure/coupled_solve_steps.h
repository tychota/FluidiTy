// The per-item steps that put blocking-material faces and sealed gas blobs in the GPU half of the equations' build, the
// ladder and the pressure solve: one function for each face, blob, cell or connection of a launch.
//
// Purpose: give each item of the coupled launches one function, so the CPU loops and the GPU launches write the same
//   numbers, and a CPU test replays every launch over every thread in launch order and in reverse.
//
// Idea: a blocking-material face lies on one face piece and joins the cell at each end of it (an end is solved when its
//   cell has an equation). A sealed gas blob is a body of gas whose pressure is one more unknown, which the solve
//   eliminates: its connections are the face pieces between the blob's air cells and the liquid. The CPU half adds the
//   face terms by a walk over the list of faces and the blob sums by a scan of every connection. A GPU thread must not
//   add to a cell that another thread owns, so each cell gathers the faces of its own face pieces (the faces of a piece
//   are consecutive in the list, which is sorted by piece), and each blob sums its own listed connections
//   (BuildGroupsByDestination lists them by blob, EquationArrays::blob_connection_order). Both gathers meet the terms
//   in the order of the CPU walk, so every sum has the same bits. Each blob sum is the per-group rule of design step
//   20: one partial for each cell block, then math::TreeSum. Example: two cells joined by a face of g = 2e-6 m3/(Pa s):
//   the low cell adds g to its own weight and -(A u - coverage) to its flow imbalance, the high cell adds g and +(A u -
//   coverage), each in its own thread.
//
// Words:
//   solved end  the end of a face or connection whose cell has an equation
//   gather      one thread sums the terms of its own cell, blob or face in a fixed order
// Owns:    kPassSealedGasBlobCells, kPassSealedGasBlobFirstCells, ComputeSealedGasBlobCellFailureKey,
//          ComputeSealedGasBlobFirstCellFailureKey, ApplySealedGasBlobCellCheckAt, ApplySealedGasBlobFirstCellCheckAt,
//          FindSealedGasBlobListFailureIfKeyMatches, ComputeMaterialFaceFailureKey, ApplyMaterialFaceAt,
//          FindMaterialFaceFailureIfKeyMatches, ApplyMaterialFacesToBalanceOfEquation,
//          ComputeBlobDestinationOfConnectionAt, ComputeHubOfSealedGasBlobAt, ApplySealedGasJoinAt,
//          ApplyMaterialFaceJoinAt, ComputeBlobRankOfConnectionAt, ComputeBlobOfMaterialFaceAt,
//          ApplySealedGasBlobAt, FindSealedGasBlobFailureIfKeyMatches, ApplyMaterialFaceTermsAt,
//          ComputeSealedGasSumOfBlob, ApplySealedGasRatioAt, ComputeGasDotOfBlobs, ApplySealedGasTermAt,
//          ApplySealedGasPressureAt, ApplyCorrectionWithGasAt, ApplyMaterialVelocityAt, ApplySealedGasEquationAt
// Uses:    FLUIDITY_CPU_AND_GPU (base/cpu_and_gpu.h), math::IsFinite (base/scalar_math.h), grid::FindFacePieces
//          (grid/touching_cells.h), EquationArrays, EquationCall, MaterialFaceResult, ComputeMaterialFaceAt,
//          FindMaterialFacesOfPiece, FindConnectionAt, ComputeSealedGasBlobAt, ComputeSumOverBlobConnections,
//          ComputeLiquidEquationOfConnection, ApplyJoinedPairAt, ToJoinPair, FindBlobOfAirEndAt, ToBlobRank,
//          ToEquationItemFailure, ToConnectionItemFailure, ToBlobItemFailure (pressure/pressure_equations_steps.h),
//          OfferedFailure, ComputeSealedGasPressureOfBlob, ComputeSealedGasEquationOfBlob,
//          ComputeMaterialVelocityOfFace (pressure/solve_pieces_steps.h), ToSolveFailureKey,
//          ComputeCorrectedVelocityOfConnection, ComputeCorrectedVelocityOfBlobConnection
//          (pressure/pressure_solve_steps.h), CellEquation, CellConnection, SealedGasBlob, BlobClass, kNoBlob,
//          kNoEquation (pressure/pressure_equation_types.h), PressureFailure (pressure/pressure_error.h),
//          ToPressureFailureKey (pressure/pressure_status_record.h)
// Used by: the GPU halves of the equations, the ladder and the solve (pressure/pressure_equations_gpu.cu,
//          pressure/pressure_ladder_gpu.cu, pressure/pressure_solve_gpu.cu, pressure/solve_pieces_gpu.cu), the CPU half
//          of the solve for the sums of the blobs, and their tests
// Read:    docs/method-paper/fluidity-method.typ <sec-pressure>

#pragma once

#include <cstdint>

#include "fluidity/base/cpu_and_gpu.h"
#include "fluidity/base/scalar_math.h"
#include "fluidity/grid/touching_cells.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations_steps.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_solve_steps.h"
#include "fluidity/pressure/pressure_status_record.h"
#include "fluidity/pressure/solve_pieces_steps.h"

namespace fluidity::pressure {

// ---- The check of the list of sealed gas blobs on the GPU ----
//
// On a CPU grid the build reads the array of the blob of each cell on the host. On a GPU grid the array is GPU memory,
// so two launches of a stage of their own check it, in the order of the CPU's checks: every blob index of a cell
// (kPassSealedGasBlobCells, the cell place), then the first cell of every blob (kPassSealedGasBlobFirstCells, the
// blob).

inline constexpr std::uint32_t kPassSealedGasBlobCells = 1;
inline constexpr std::uint32_t kPassSealedGasBlobFirstCells = 2;
static_assert(
    kPassSealedGasBlobCells < kPassSealedGasBlobFirstCells && kPassSealedGasBlobFirstCells < kFailureKeyPassLimit
);

// The failure key of the cell at `cell_place` whose blob index is past the list (pass kPassSealedGasBlobCells).
FLUIDITY_CPU_AND_GPU constexpr std::uint64_t ComputeSealedGasBlobCellFailureKey(std::uint64_t cell_place) noexcept {
  return ToPressureFailureKey(kPassSealedGasBlobCells, cell_place, 0, 1);
}

// The failure key of the blob `blob_index` whose first cell is no cell of the blob (pass kPassSealedGasBlobFirstCells).
FLUIDITY_CPU_AND_GPU constexpr std::uint64_t ComputeSealedGasBlobFirstCellFailureKey(
    std::uint64_t blob_index
) noexcept {
  return ToPressureFailureKey(kPassSealedGasBlobFirstCells, blob_index, 0, 1);
}

// Checks the blob index of the cell at `cell_place`: kNoBlob or below `blob_count`. Returns the failure key of a cell
// whose index is past the list, else kNoFailureKey.
// clang-tidy: the arrays and counts are named for what they hold, in the order of the call.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
FLUIDITY_CPU_AND_GPU inline std::uint64_t ApplySealedGasBlobCellCheckAt(
    const std::uint32_t* sealed_gas_blob_of_cell,
    std::uint32_t blob_count,
    std::uint32_t cell_place
) noexcept {
  const std::uint32_t blob = sealed_gas_blob_of_cell[cell_place];
  const bool is_blob_listed = blob == kNoBlob || blob < blob_count;
  return is_blob_listed ? kNoFailureKey : ComputeSealedGasBlobCellFailureKey(cell_place);
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// Checks the first cell of the blob `blob_index`: a cell place of the grid whose entry in sealed_gas_blob_of_cell is
// the blob's own index. Returns the failure key of a blob that fails it, else kNoFailureKey.
// clang-tidy: the arrays and counts are named for what they hold, in the order of the call.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
FLUIDITY_CPU_AND_GPU inline std::uint64_t ApplySealedGasBlobFirstCellCheckAt(
    const SealedGasBlob* blobs,
    const std::uint32_t* sealed_gas_blob_of_cell,
    std::uint32_t cell_place_count,
    std::uint32_t blob_index
) noexcept {
  const std::uint32_t first_cell_place = blobs[blob_index].first_cell_index.value;
  const bool is_first_cell_a_cell_place = first_cell_place < cell_place_count;
  if (!is_first_cell_a_cell_place || sealed_gas_blob_of_cell[first_cell_place] != blob_index) {
    return ComputeSealedGasBlobFirstCellFailureKey(blob_index);
  }
  return kNoFailureKey;
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// The failure of the item whose key is `failure_key`, else a failure with error kNone: kBadInput at the cell with the
// blob index as magnitude (pass kPassSealedGasBlobCells, `item` the cell place), or at the first cell place of the
// blob with that place as magnitude (pass kPassSealedGasBlobFirstCells, `item` the blob index).
FLUIDITY_CPU_AND_GPU inline PressureFailure FindSealedGasBlobListFailureIfKeyMatches(
    const SealedGasBlob* blobs,
    const std::uint32_t* sealed_gas_blob_of_cell,
    std::uint32_t item,
    std::uint64_t failure_key
) noexcept {
  const auto pass = static_cast<std::uint32_t>(failure_key >> 56U);
  if (pass == kPassSealedGasBlobCells && failure_key == ComputeSealedGasBlobCellFailureKey(item)) {
    return ToEquationItemFailure(PressureError::kBadInput, static_cast<double>(sealed_gas_blob_of_cell[item]), item);
  }
  if (pass == kPassSealedGasBlobFirstCells && failure_key == ComputeSealedGasBlobFirstCellFailureKey(item)) {
    const std::uint32_t first_cell_place = blobs[item].first_cell_index.value;
    return ToEquationItemFailure(PressureError::kBadInput, static_cast<double>(first_cell_place), first_cell_place);
  }
  return {};
}

// ---- The blocking-material faces in the build of the equations ----

// The failure key of the face `face_index` of the list (pass kPassMaterialFaces): the faces ascend by face piece, so
// the lowest key is the CPU walk's first failing face.
FLUIDITY_CPU_AND_GPU constexpr std::uint64_t ComputeMaterialFaceFailureKey(std::uint64_t face_index) noexcept {
  return ToPressureFailureKey(kPassMaterialFaces, face_index, 0, 1);
}

// The material pass for the face `face_index` of call.blocking_material_faces: reads the face (ComputeMaterialFaceAt)
// and writes its coefficients (dt A / m and dt A^2 / m), the equation of each end (kNoEquation for an end that is no
// equation cell) and, for each end, the flow it adds to that end's flow imbalance before the pressure: minus the
// face's flow A u - coverage_volume_rate (m3/s) at the low end, plus it at the high end. Returns the failure key of a
// face that ComputeMaterialFaceAt rejects, writing nothing, else kNoFailureKey.
// clang-tidy: the arrays are named for what they hold, the two ends side by side.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
FLUIDITY_CPU_AND_GPU inline std::uint64_t ApplyMaterialFaceAt(
    const EquationCall& call,
    std::uint32_t face_index,
    ConnectionCoefficients* coefficients,
    std::uint32_t* end_low,
    std::uint32_t* end_high,
    double* flow_low,
    double* flow_high
) noexcept {
  const MaterialFaceResult result = ComputeMaterialFaceAt(call, call.blocking_material_faces[face_index]);
  if (result.error != PressureError::kNone) {
    return ComputeMaterialFaceFailureKey(face_index);
  }
  coefficients[face_index] = result.coefficients;
  end_low[face_index] = result.equation_low;
  end_high[face_index] = result.equation_high;
  flow_low[face_index] = -result.flow_before_pressure;
  flow_high[face_index] = result.flow_before_pressure;
  return kNoFailureKey;
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// The failure of the face `face_index` when `failure_key` is its key, else a failure with error kNone: the failure of
// ComputeMaterialFaceAt at the face's piece (ToConnectionItemFailure).
FLUIDITY_CPU_AND_GPU inline PressureFailure FindMaterialFaceFailureIfKeyMatches(
    const EquationCall& call,
    std::uint32_t face_index,
    std::uint64_t failure_key
) noexcept {
  if (failure_key != ComputeMaterialFaceFailureKey(face_index)) {
    return {};
  }
  const BlockingMaterialFace& face = call.blocking_material_faces[face_index];
  const MaterialFaceResult result = ComputeMaterialFaceAt(call, face);
  if (result.error == PressureError::kNone) {
    return {};
  }
  return ToConnectionItemFailure(result.error, result.magnitude, face.face_piece_index.value);
}

// Adds the blocking-material faces to the balances of the equation `equation_index`, after the pieces were added
// (ApplyPiecesToBalanceOfEquation): in input order, a face with this equation at its low end adds its low flow to the
// flow imbalance and g = flow_per_pressure to the own weight, a face with it at its high end adds its high flow and g.
// `faces` holds the list, the coefficients and the equation of each end (the record of the build so far); the two flow
// arrays are those of ApplyMaterialFaceAt. The sums are the CPU's, which subtracts the low flow where this adds the
// negated one (the two are the same bits). Gathers over the cell's face pieces in ascending face place, so no thread
// writes another's equation.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: the two flow arrays are the two ends, named for what they hold.
FLUIDITY_CPU_AND_GPU inline void ApplyMaterialFacesToBalanceOfEquation(
    const EquationArrays& faces,
    const double* flow_low,
    const double* flow_high,
    std::uint32_t equation_index,
    CellEquation* cell_equations
) noexcept {
  CellEquation& equation = cell_equations[equation_index];
  double flow_imbalance = equation.flow_imbalance_before_pressure;
  double own_weight = equation.own_weight;
  const grid::CellFacePieces pieces = grid::FindFacePieces(faces.tables, equation.cell_index);
  for (int piece = 0; piece < pieces.count; ++piece) {
    const MaterialFaceRun run =
        FindMaterialFacesOfPiece(faces.material_faces, faces.material_face_count, pieces.faces[piece].value);
    for (std::uint32_t face = run.first; face < run.end; ++face) {
      const double weight = faces.material_face_coefficients[face].flow_per_pressure;
      if (faces.material_face_end_low[face] == equation_index) {
        flow_imbalance = flow_imbalance + flow_low[face];
        own_weight = own_weight + weight;
      }
      if (faces.material_face_end_high[face] == equation_index) {
        flow_imbalance = flow_imbalance + flow_high[face];
        own_weight = own_weight + weight;
      }
    }
  }
  equation.flow_imbalance_before_pressure = flow_imbalance;
  equation.own_weight = own_weight;
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// ---- The blobs of the build ----

// The destination of the connection `connection_index` in the grouping by sealed gas blob: its blob, or `blob_count`,
// the group of every connection that leads to no blob, which no sum reads.
// clang-tidy: the arrays and counts are named for what they hold, in the order of the call.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
FLUIDITY_CPU_AND_GPU inline std::uint32_t ComputeBlobDestinationOfConnectionAt(
    const CellConnection* connections,
    const std::uint32_t* blob_of_connection,
    std::uint32_t blob_count,
    std::uint32_t connection_index
) noexcept {
  const std::uint32_t blob = blob_of_connection[connections[connection_index].face_piece_index.value];
  return blob == kNoBlob ? blob_count : blob;
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// The hub of the sealed gas blob `blob`: the liquid equation of its first connection, kNoEquation for a blob with none.
// The cells joined to one blob are one liquid blob, so each joins its blob's hub. Requires: `lists` holds the
// connections by blob (blob_connection_order and blob_connection_starts).
FLUIDITY_CPU_AND_GPU inline std::uint32_t
ComputeHubOfSealedGasBlobAt(const EquationArrays& lists, std::uint32_t blob) noexcept {
  const std::uint32_t first_position = lists.blob_connection_starts[blob];
  if (first_position == lists.blob_connection_starts[blob + 1]) {
    return kNoEquation;
  }
  return ComputeLiquidEquationOfConnection(lists.connections[lists.blob_connection_order[first_position]]);
}

// Lowers the labels of the liquid equation of `connection` and of its blob's hub to the smaller of the two, through
// `lower_label` (an atomic minimum on the device). Returns true when a label was lowered; false for a connection that
// leads to no blob.
// clang-tidy: the blob of each connection and the hubs are two arrays of the call, named for what they hold.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
template <typename LowerLabel>
FLUIDITY_CPU_AND_GPU inline bool ApplySealedGasJoinAt(
    std::uint32_t* labels,
    const CellConnection& connection,
    const std::uint32_t* blob_of_connection,
    const std::uint32_t* hubs,
    LowerLabel lower_label
) {
  const std::uint32_t blob = blob_of_connection[connection.face_piece_index.value];
  if (blob == kNoBlob) {
    return false;
  }
  const std::uint32_t hub = hubs[blob];
  const std::uint32_t equation = ComputeLiquidEquationOfConnection(connection);
  return ApplyJoinedPairAt(labels, ToJoinPair(equation, hub), lower_label);
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// Lowers the labels of the two equations of a blocking-material face that has two solved ends: such a face joins its
// two cells as a connection does. Returns true when a label was lowered, false for a face with one solved end.
template <typename LowerLabel>
FLUIDITY_CPU_AND_GPU inline bool
ApplyMaterialFaceJoinAt(std::uint32_t* labels, std::uint32_t end_low, std::uint32_t end_high, LowerLabel lower_label) {
  if (end_low == kNoEquation || end_high == kNoEquation) {
    return false;
  }
  return ApplyJoinedPairAt(labels, ToJoinPair(end_low, end_high), lower_label);
}

// The rank that `connection` offers to the blob of its equation, and that blob (*blob, kNoBlob when both ends of the
// connection are equations and it offers nothing): a connection to a sealed gas blob (`blob_of_connection` not null and
// set at its piece) makes the blob squeezable, the weaker rank, since the gas gives the equations a squeeze; any other
// air end gives a reference pressure.
FLUIDITY_CPU_AND_GPU inline std::uint32_t ComputeBlobRankOfConnectionAt(
    const CellConnection& connection,
    const CellEquation* cell_equations,
    const std::uint32_t* blob_of_connection,
    std::uint32_t* blob
) noexcept {
  *blob = FindBlobOfAirEndAt(connection, cell_equations);
  const bool is_blob_connection =
      blob_of_connection != nullptr && blob_of_connection[connection.face_piece_index.value] != kNoBlob;
  return ToBlobRank(is_blob_connection ? BlobClass::kCanBeSqueezed : BlobClass::kHasReferencePressure);
}

// The blob of the equation at the one solved end of the blocking-material face `face` when it has exactly one (the
// face is a reference end: its g holds the blob's pressure), else kNoBlob.
FLUIDITY_CPU_AND_GPU inline std::uint32_t ComputeBlobOfMaterialFaceAt(
    const EquationArrays& faces,
    const CellEquation* cell_equations,
    std::uint32_t face
) noexcept {
  const std::uint32_t low = faces.material_face_end_low[face];
  const std::uint32_t high = faces.material_face_end_high[face];
  if ((low == kNoEquation) == (high == kNoEquation)) {
    return kNoBlob;
  }
  return cell_equations[low == kNoEquation ? high : low].blob_index;
}

// The pass of the sealed gas blobs for the blob `blob_index` (ComputeSealedGasBlobAt over its listed connections):
// writes its divisor D and right side r. Returns the failure key of a blob whose sums are not finite
// (ComputeSealedGasBlobFailureKey), writing nothing, else kNoFailureKey.
// clang-tidy: the divisor and the right-side arrays are two arrays of the call, named for what they hold.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
FLUIDITY_CPU_AND_GPU inline std::uint64_t ApplySealedGasBlobAt(
    const EquationArrays& lists,
    const SealedGasBlob* blobs,
    double step_duration,
    std::uint32_t blob_index,
    double* divisors,
    double* right_sides
) noexcept {
  const SealedGasBlobResult result = ComputeSealedGasBlobAt(lists, blobs[blob_index], blob_index, step_duration);
  if (result.error != PressureError::kNone) {
    return ComputeSealedGasBlobFailureKey(blob_index);
  }
  divisors[blob_index] = result.divisor;
  right_sides[blob_index] = result.right_side;
  return kNoFailureKey;
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// The failure of the blob `blob_index` when `failure_key` is its key, else a failure with error kNone: kNotFinite at
// the blob's first cell, the offending value as magnitude (ToBlobItemFailure).
FLUIDITY_CPU_AND_GPU inline PressureFailure FindSealedGasBlobFailureIfKeyMatches(
    const EquationArrays& lists,
    const SealedGasBlob* blobs,
    double step_duration,
    std::uint32_t blob_index,
    std::uint64_t failure_key
) noexcept {
  if (failure_key != ComputeSealedGasBlobFailureKey(blob_index)) {
    return {};
  }
  const SealedGasBlobResult result = ComputeSealedGasBlobAt(lists, blobs[blob_index], blob_index, step_duration);
  if (result.error == PressureError::kNone) {
    return {};
  }
  return ToBlobItemFailure(result.error, result.magnitude, 0.0, blobs[blob_index].first_cell_index.value);
}

// ---- The operator of the solve ----

// Adds to product[cell place] of the equation `equation_index` the term of the blocking-material faces at the cell, g
// (d_own - d_other) for each face with the cell at an end, d_other the direction of the face's other solved end or 0
// for an unsolved end, faces in input order after the connections of the cell (step 15's order). `direction` is Pa
// by cell place. The cell gathers its faces over its face pieces; a cell with no face is untouched. Offers the failure
// of a product that is not finite (kNotFinite at the cell, pass kPassMaterialFaceTerms, checked after the last face).
FLUIDITY_CPU_AND_GPU inline OfferedFailure ApplyMaterialFaceTermsAt(
    const EquationArrays& arrays,
    const double* direction,
    std::uint32_t equation_index,
    double* product
) noexcept {
  const CellEquation& equation = arrays.cell_equations[equation_index];
  const std::uint32_t cell_place = equation.cell_index.value;
  double value = product[cell_place];
  bool has_face = false;
  const grid::CellFacePieces pieces = grid::FindFacePieces(arrays.tables, equation.cell_index);
  for (int piece = 0; piece < pieces.count; ++piece) {
    const MaterialFaceRun run =
        FindMaterialFacesOfPiece(arrays.material_faces, arrays.material_face_count, pieces.faces[piece].value);
    for (std::uint32_t face = run.first; face < run.end; ++face) {
      const std::uint32_t low = arrays.material_face_end_low[face];
      const std::uint32_t high = arrays.material_face_end_high[face];
      if (low != equation_index && high != equation_index) {
        continue;
      }
      const double weight = arrays.material_face_coefficients[face].flow_per_pressure;
      const double direction_low = low == kNoEquation ? 0.0 : direction[arrays.cell_equations[low].cell_index.value];
      const double direction_high = high == kNoEquation ? 0.0 : direction[arrays.cell_equations[high].cell_index.value];
      value = low == equation_index ? value + (weight * (direction_low - direction_high))
                                    : value + (weight * (direction_high - direction_low));
      has_face = true;
    }
  }
  if (!has_face) {
    return {};
  }
  product[cell_place] = value;
  if (!math::IsFinite(value)) {
    return {
        .failure_key = ToSolveFailureKey(kPassMaterialFaceTerms, cell_place),
        .failure = ToEquationItemFailure(PressureError::kNotFinite, value, cell_place),
    };
  }
  return {};
}

// Computes G_j, the sum over the connections of the sealed gas blob `blob` of g d (g = flow_per_pressure, d the
// direction of the connection's liquid cell, Pa by cell place): the per-group rule of design step 20, in m3/s.
FLUIDITY_CPU_AND_GPU inline double
ComputeSealedGasSumOfBlob(const EquationArrays& arrays, std::uint32_t blob, const double* direction) noexcept {
  return ComputeSumOverBlobConnections(arrays, blob, [&arrays, direction](const CellConnection& connection) {
    const std::uint32_t liquid_equation = ComputeLiquidEquationOfConnection(connection);
    return connection.flow_per_pressure * direction[arrays.cell_equations[liquid_equation].cell_index.value];
  });
}

// Writes G_j to gas_sums[blob] and h_j = G_j / D_j to gas_ratios[blob] for the blob `blob` (design step 19): the sum
// and the ratio the rank-one term of the operator needs.
// clang-tidy: the two arrays are named for what they hold.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
FLUIDITY_CPU_AND_GPU inline void ApplySealedGasRatioAt(
    const EquationArrays& arrays,
    const double* direction,
    std::uint32_t blob,
    double* gas_sums,
    double* gas_ratios
) noexcept {
  gas_sums[blob] = ComputeSealedGasSumOfBlob(arrays, blob, direction);
  gas_ratios[blob] = gas_sums[blob] / arrays.sealed_gas_divisors[blob];
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// Computes the part of d . A d that the sealed gas blobs take away (Pa m3/s): the sum over the blobs, in ascending
// blob, of G_j h_j, one running sum from +0.0.
FLUIDITY_CPU_AND_GPU inline double
ComputeGasDotOfBlobs(std::uint32_t blob_count, const double* gas_sums, const double* gas_ratios) noexcept {
  double gas_dot = 0.0;
  for (std::uint32_t blob = 0; blob < blob_count; ++blob) {
    gas_dot = gas_dot + (gas_sums[blob] * gas_ratios[blob]);
  }
  return gas_dot;
}

// Takes from product[cell place] of the equation `equation_index` the rank-one term of the blobs it leads to: the sum,
// over the cell's connections to blobs in ascending face place, of g h_j. A cell with no blob connection is untouched.
// Offers the failure of a product that is not finite (kNotFinite at the cell, pass kPassSealedGasTerms).
FLUIDITY_CPU_AND_GPU inline OfferedFailure ApplySealedGasTermAt(
    const EquationArrays& arrays,
    const double* gas_ratios,
    std::uint32_t equation_index,
    double* product
) noexcept {
  const CellEquation& equation = arrays.cell_equations[equation_index];
  const std::uint32_t cell_place = equation.cell_index.value;
  const grid::CellFacePieces pieces = grid::FindFacePieces(arrays.tables, equation.cell_index);
  double gas_term = 0.0;
  bool is_joined_to_gas = false;
  for (int piece = 0; piece < pieces.count; ++piece) {
    const std::uint32_t face_place = pieces.faces[piece].value;
    const CellConnection* connection = FindConnectionAt(arrays.connections, arrays.connection_count, face_place);
    if (connection == nullptr || arrays.blob_of_connection[face_place] == kNoBlob) {
      continue;
    }
    gas_term = gas_term + (connection->flow_per_pressure * gas_ratios[arrays.blob_of_connection[face_place]]);
    is_joined_to_gas = true;
  }
  if (!is_joined_to_gas) {
    return {};
  }
  product[cell_place] = product[cell_place] - gas_term;
  if (!math::IsFinite(product[cell_place])) {
    return {
        .failure_key = ToSolveFailureKey(kPassSealedGasTerms, cell_place),
        .failure = ToEquationItemFailure(PressureError::kNotFinite, product[cell_place], cell_place),
    };
  }
  return {};
}

// ---- The correction and the outputs of the solve ----

// Writes the pressure of the sealed gas blob `blob` (Pa above the atmosphere) after the pressure `pressure` (Pa, by
// cell place) to gas_pressures[blob] (ComputeSealedGasPressureOfBlob). Offers the failure of a value that is not finite
// (kNotFinite at the blob's first cell, pass kPassSealedGasPressures, the blob index).
FLUIDITY_CPU_AND_GPU inline OfferedFailure ApplySealedGasPressureAt(
    const EquationArrays& arrays,
    const double* pressure,
    std::uint32_t blob,
    double* gas_pressures
) noexcept {
  const double gas_pressure = ComputeSealedGasPressureOfBlob(arrays, blob, pressure);
  if (!math::IsFinite(gas_pressure)) {
    return {
        .failure_key = ToSolveFailureKey(kPassSealedGasPressures, blob),
        .failure = ToEquationItemFailure(
            PressureError::kNotFinite,
            gas_pressure,
            arrays.sealed_gas_blobs[blob].first_cell_index.value
        ),
    };
  }
  gas_pressures[blob] = gas_pressure;
  return {};
}

// Writes the velocity after the pressure of the connection `connection_index` (m/s along +axis) to
// velocity_after[its face place], as ApplyCorrectionAt does, but with the far end of a connection to a sealed gas blob
// at the blob's pressure `gas_pressures[blob]` plus the connection's offset (ComputeCorrectedVelocityOfBlobConnection).
// Offers the failure of the correction (pass kPassCorrections, the face place).
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: the two velocity arrays and the pressure arrays are named for what they hold.
FLUIDITY_CPU_AND_GPU inline OfferedFailure ApplyCorrectionWithGasAt(
    const EquationArrays& arrays,
    const double* pressure,
    const double* velocity_before,
    const double* gas_pressures,
    std::uint32_t connection_index,
    double* velocity_after
) noexcept {
  const CellConnection& connection = arrays.connections[connection_index];
  const std::uint32_t face_place = connection.face_piece_index.value;
  const std::uint32_t gas_blob = arrays.sealed_gas_blob_count > 0 ? arrays.blob_of_connection[face_place] : kNoBlob;
  const PieceValue corrected = gas_blob == kNoBlob
      ? ComputeCorrectedVelocityOfConnection(arrays, pressure, connection, velocity_before[face_place])
      : ComputeCorrectedVelocityOfBlobConnection(
            arrays,
            pressure,
            connection,
            velocity_before[face_place],
            gas_pressures[gas_blob]
        );
  if (corrected.error != PressureError::kNone) {
    return {
        .failure_key = ToSolveFailureKey(kPassCorrections, face_place),
        .failure = ToConnectionItemFailure(corrected.error, corrected.magnitude, face_place),
    };
  }
  velocity_after[face_place] = corrected.value;
  return {};
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// Writes the velocity after the pressure of the blocking-material face `face` (m/s along +axis) to velocities[face]
// (ComputeMaterialVelocityOfFace of the accepted pressure, Pa by cell place). The caller checks that it is finite.
FLUIDITY_CPU_AND_GPU inline void ApplyMaterialVelocityAt(
    const EquationArrays& arrays,
    const double* pressure,
    std::uint32_t face,
    double* velocities
) noexcept {
  velocities[face] = ComputeMaterialVelocityOfFace(arrays, face, pressure);
}

// ---- The check of the solve ----

// Writes the equation of the sealed gas blob `blob` after the solve (step 21): its pressure
// `given_gas_pressures[blob]` (Pa above the atmosphere) when that array is given, else recovered from `pressure` (Pa,
// by cell place), and the volume error of its equation from `velocity` (m/s along +axis, by face place), to
// volume_errors[blob] (m3/s) and rates[blob] (1/s, the volume error over the gas volume). Offers the failure of a
// pressure or an equation that is not finite (at the blob's first cell, pass kPassSealedGasEquations, the blob
// index): kBadInput for a given pressure that is not finite, kNotFinite for the others. clang-tidy: the pressure, the
// given pressures and the velocity are three arrays of the call, named for what they hold.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
FLUIDITY_CPU_AND_GPU inline OfferedFailure ApplySealedGasEquationAt(
    const EquationArrays& arrays,
    double step_duration,
    const double* pressure,
    const double* given_gas_pressures,
    const double* velocity,
    std::uint32_t blob,
    double* volume_errors,
    double* rates
) noexcept {
  const std::uint32_t first_cell_place = arrays.sealed_gas_blobs[blob].first_cell_index.value;
  const std::uint64_t failure_key = ComputeSealedGasEquationFailureKey(blob);
  const double gas_pressure = given_gas_pressures == nullptr ? ComputeSealedGasPressureOfBlob(arrays, blob, pressure)
                                                             : given_gas_pressures[blob];
  if (!math::IsFinite(gas_pressure)) {
    const PressureError error = given_gas_pressures == nullptr ? PressureError::kNotFinite : PressureError::kBadInput;
    return {
        .failure_key = failure_key,
        .failure = ToEquationItemFailure(error, gas_pressure, first_cell_place),
    };
  }
  const SealedGasEquationResult blob_equation =
      ComputeSealedGasEquationOfBlob(arrays, blob, step_duration, gas_pressure, velocity);
  if (blob_equation.error != PressureError::kNone) {
    return {
        .failure_key = failure_key,
        .failure = ToEquationItemFailure(blob_equation.error, blob_equation.magnitude, first_cell_place),
    };
  }
  volume_errors[blob] = blob_equation.volume_error;
  rates[blob] = blob_equation.rate;
  return {};
}

// ApplySealedGasEquationAt with the pressure of the blob recovered from `pressure`.
FLUIDITY_CPU_AND_GPU inline OfferedFailure ApplySealedGasEquationAt(
    const EquationArrays& arrays,
    double step_duration,
    const double* pressure,
    const double* velocity,
    std::uint32_t blob,
    double* volume_errors,
    double* rates
) noexcept {
  return ApplySealedGasEquationAt(arrays, step_duration, pressure, nullptr, velocity, blob, volume_errors, rates);
}
// NOLINTEND(bugprone-easily-swappable-parameters)

}  // namespace fluidity::pressure
