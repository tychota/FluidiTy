// The limits of the viscosity module's working buffers, and the buffers themselves.
//
// Purpose: give the step one place that says how big the viscosity buffers are, so it can reserve their memory
//   before any buffer exists, and give the viscous solve every array it works in, built once and reused every step.
//
// Idea: every array is built for the limits of the run, once, so no stage allocates. The limits are one record,
//   ViscosityBufferSettings. The list of entries of viscosity/viscosity_memory_estimate.h gives both the bytes here
//   and the pieces the builder hands out: BuildViscosityBuffers takes one piece for each array, in the order of the
//   estimate, from the RunMemory that the entry's `where` names. The buffers also keep the validity mark of the rate
//   points they hold and, on the GPU, the status record in which a failing item offers its failure key.
//   On the GPU the build also reserves the per-thread stack of the module's GPU functions, once, before any piece is
//   taken (BuildViscosityStackEstimate), so no launch has to grow it.
//   The batched layout (max_loaded_blocks above 0) is not built: it fails before any piece is taken.
//
// Words:
//   rate point       one place where the deformation rate is measured (viscosity/deformation_rate.h)
//   piece            the bytes of one array inside a RunMemory (base/run_memory.h)
//   memory estimate  the list of entries of a module: every array it will allocate
//   failure key      the number whose smallest value names the first failure of a GPU call
// Owns:    ViscosityBufferSettings, ComputeViscosityBufferBytes, ViscosityBuffers, ViscosityArrays,
// BuildViscosityBuffers, kKeptDirectionCount,
//          kSealedGasBlobVectors, the kBlob...Vector positions, kMaterialFaceVectors, kFreeSolidVectors, the
//          kMaterial...Vector and kFreeSolid...Vector positions of the inner solve, kFreeSolidBlockLength,
//          kFreeSolidMotionValues, kSolidPointValues, kPushValues
// Uses:    CPU-only guard (base/cpu_only.h), RunMemory (base/run_memory.h), RunOn (base/run_on.h), Buffer
//          (base/buffer.h), SumBuffers (base/ordered_sums.h), OrderBuffers (base/stable_order.h), CellValues and
//          FaceValues (grid/grid_values.h), DeformationRatePoint and FaceCoefficient (viscosity/deformation_rate.h),
//          ViscosityFailure (viscosity/viscosity_error.h), ViscosityStatusRecord (viscosity/viscosity_status_record.h)
// Implementation uses: BuildViscosityMemoryEstimate, BuildViscosityStackEstimate
//          (viscosity/viscosity_memory_estimate.h), CheckCanRunOn (base/check_can_run_on.h), ToViscosityFailure
//          (viscosity/failure_mapping.h) and, in a build with GPU code, the stack reservation of
//          viscosity/viscosity_stack_gpu.h
// Used by: the memory estimate of the viscosity module, the rate point builder and the viscous solve
// Read:    docs/method-paper/fluidity-method.typ <sec-viscosity>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/memory_count.h"
#include "fluidity/base/ordered_sums.h"
#include "fluidity/base/run_memory.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/stable_order.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/viscosity/deformation_rate.h"
#include "fluidity/viscosity/velocity_solve_device_steps.h"
#include "fluidity/viscosity/viscosity_error.h"
#include "fluidity/viscosity/viscosity_status_record.h"
#include "fluidity/viscosity/viscous_solid_types.h"

namespace fluidity::viscosity {

// The kept search directions of the outer loop, and as many kept responses: 32 cell vectors each.
inline constexpr int kKeptDirectionCount = 32;

// Doubles of one sealed gas blob: 70 (design 06 section 6, A24).
inline constexpr int kSealedGasBlobVectors = 70;

// Where each blob vector sits among the kSealedGasBlobVectors of ViscosityArrays::sealed_gas_blob_vectors: six single
// vectors, then kKeptDirectionCount kept directions, then as many kept responses.
inline constexpr int kBlobZeroPressureVector = 0;  // q = 0 for the base momentum; never written.
inline constexpr int kBlobPressureVector = 1;  // The candidate q_j.
inline constexpr int kBlobVolumeErrorVector = 2;  // E_j of the candidate.
inline constexpr int kBlobDiagonalVector = 3;  // The pressure diagonal of the blob.
inline constexpr int kBlobDirectionVector = 4;  // The blob entries of the direction being tried.
inline constexpr int kBlobResponseVector = 5;  // The blob entries of its response.
inline constexpr int kFirstBlobKeptDirectionVector = 6;
inline constexpr int kFirstBlobKeptResponseVector = kFirstBlobKeptDirectionVector + kKeptDirectionCount;
static_assert(kFirstBlobKeptResponseVector + kKeptDirectionCount == kSealedGasBlobVectors);

// Doubles of one material face: 6 vectors (A26).
inline constexpr int kMaterialFaceVectors = 6;

// Doubles of one free solid's vectors: 5 vectors of 6 (A27).
inline constexpr int kFreeSolidVectors = 5 * 6;

// Where the inner velocity solve keeps its vectors among the kMaterialFaceVectors of ViscosityArrays::
// material_face_vectors, one value for each material face, and among the 5 of free_solid_vectors, six for each free
// solid; the last of each is the joint solve's base momentum, which the CPU and the GPU forms share. A free solid's
// diagonal is its 6 x 6 factor, in free_solid_factors. The GPU form of the joint solve needs no vector beyond these
// (the vectors it left unused were dropped).
inline constexpr int kMaterialDiagonalVector = 0;  // Face mass plus the squared stored coefficients, kg.
inline constexpr int kMaterialErrorVector = 1;
inline constexpr int kMaterialScaledErrorVector = 2;
inline constexpr int kMaterialDirectionVector = 3;
inline constexpr int kMaterialOperatorOutputVector = 4;
// The joint solve's base momentum of each near face: face mass x velocity before pressure, less the terms of its uses.
inline constexpr int kMaterialBaseMomentumVector = 5;
inline constexpr int kFreeSolidErrorVector = 0;
inline constexpr int kFreeSolidScaledErrorVector = 1;
inline constexpr int kFreeSolidDirectionVector = 2;
inline constexpr int kFreeSolidOperatorOutputVector = 3;
// The joint solve's base momentum of each free solid: its mass block times its motion before pressure, less the terms
// of the rate points that store it.
inline constexpr int kFreeSolidBaseMomentumVector = 4;

// Doubles of one free solid's 6 x 6 block, and of its factor (A27).
inline constexpr int kFreeSolidBlockLength = 36;

// Doubles of one free solid's motion: V (3, m/s) then Omega (3, rad/s).
inline constexpr int kFreeSolidMotionValues = 6;

// Doubles beside every rate point for the solid it reads: the six coefficients R (A60). With the 4-byte solid index
// they are the 52 bytes beside a rate point.
inline constexpr int kSolidPointValues = 6;

// Doubles of the push on one solid: force and torque, 6 numbers (A60). 48 bytes.
inline constexpr int kPushValues = 6;

// The limits every viscosity buffer is built for.
//
// Requires (checked where the buffers are built, not here): see BuildViscosityBuffers.
struct ViscosityBufferSettings {
  RunOn run_on = RunOn::kCpu;
  std::int64_t max_face_count = 0;  // Face places: max_cell_count / 64 * 240, else kBadInput.
  std::int64_t max_cell_count = 0;  // Cell places: a positive multiple of 64, else kBadInput.
  std::int64_t max_rate_point_count = 0;  // At most kMaxRatePointsPerCell per cell.
  std::int64_t max_coefficient_count = 0;  // At most kMaxFacesPerRatePoint per rate point.
  // 0 only: one piece. Above 0 BuildViscosityBuffers fails kSolveInBatchesNotSupported (decision 40).
  std::uint32_t max_loaded_blocks = 0;
  std::uint32_t max_sealed_gas_blobs = 0;  // At least the equations' sealed_gas_blob_count; 0 without gas.
  std::uint32_t max_material_faces = 0;  // At least the material face count.
  std::uint32_t max_free_solids = 0;  // At least the free solid count.
  std::uint32_t max_solids = 0;  // At least RatePointInputs::solids.size(), domain box included.
  // At least RatePointInputs::ingredient_viscosity.size(): the scene's ingredients (a choice beyond the design, stated
  // in viscosity/rate_points.h). On the GPU the buffers hold a copy of the solids, their slip lengths and the
  // ingredient viscosities (max_solids and max_ingredients entries), so a build asks for no memory.
  std::uint32_t max_ingredients = 0;
};

// Computes the bytes the viscosity buffers take: every piece of the memory estimate, each rounded up to a multiple of
// 256 bytes, in the memory of the run and in CPU memory together.
//
// Method: the sum of ComputeRunMemoryBytes of BuildViscosityMemoryEstimate(settings) for MemoryWhere::kRunOn and for
//   MemoryWhere::kCpu. The same table as the build.
// Units: bytes. Any overflow gives the largest 64-bit number. The return type is unsigned, as pressure's
//   ComputeBufferBytes and the base's ComputeRunMemoryBytes are, so a byte count never reads as negative.
// Requires: nothing. Settings that BuildViscosityBuffers rejects as kBadInput have no estimate, so the bytes are 0.
// Fails: never.
std::uint64_t ComputeViscosityBufferBytes(const ViscosityBufferSettings& settings);

// The arrays of the viscosity buffers, one per entry of the memory estimate and in its order. Sizes are fixed when
// the buffers are built. Every array lives on the buffers' processor except push_on_solids_cpu,
// push_numbers_cpu and blocking_face_marks_cpu.
struct ViscosityArrays {
  grid::CellValues<double> cell_viscosity;  // Pa s.
  grid::CellValues<double> pressure_candidate;
  grid::CellValues<double> imbalance;
  grid::CellValues<double> pressure_diagonal;
  std::vector<grid::CellValues<double>> kept_directions;  // kKeptDirectionCount.
  std::vector<grid::CellValues<double>> kept_responses;  // kKeptDirectionCount.
  Buffer<DeformationRatePoint> points;  // max_rate_point_count.
  Buffer<FaceCoefficient> coefficients;  // By rate point: max_coefficient_count.
  // By face: max_coefficient_count entries. Each is a rate point's index and its scaled coefficient on the face.
  Buffer<RatePointUse> point_uses;
  Buffer<std::uint32_t> first_use_of_face;  // max_face_count + max_material_faces + 1: the face places, then one
                                            // unknown for each material face (kFirstMaterialUnknown), then the end.
  // The work arrays of the grouping that builds the two lists above (BuildGroupsByDestination): the face place of each
  // coefficient and the coefficients by face. Not read after the call.
  Buffer<std::uint32_t> grouping_destination;  // max_coefficient_count.
  Buffer<std::uint32_t> grouping_item_order;  // max_coefficient_count.
  Buffer<double> point_rate;  // max_rate_point_count.
  // The first rate point of each cell block of the bound grid, and one past the last point of the last block: cell
  // blocks + 1 entries, non-decreasing. The points of block b are [first_point_of_block[b], first_point_of_block[b +
  // 1]).
  Buffer<std::uint32_t> first_point_of_block;
  // The power lost partial of each cell block, W: block b at b, written by ComputePowerLostToViscosity, which adds them
  // in the fixed tree. One entry for each cell block of the buffers' cell count, on the buffers' processor.
  Buffer<double> power_partials;
  grid::FaceValues<double> face_inertia;  // kg.
  grid::FaceValues<double> velocity_diagonal;
  grid::FaceValues<double> base_momentum;
  grid::FaceValues<double> momentum;
  grid::FaceValues<double> candidate_velocity;
  grid::FaceValues<double> error;
  grid::FaceValues<double> scaled_error;
  grid::FaceValues<double> direction;
  grid::FaceValues<double> operator_output;
  // kSealedGasBlobVectors arrays, one for each vector, each of max_sealed_gas_blobs values with blob b at b. Array v is
  // the vector named by the kBlob...Vector constants above. Each is a whole Buffer, as pressure's blob forms take.
  std::vector<Buffer<double>> sealed_gas_blob_vectors;
  // kMaterialFaceVectors vectors, one after the other, of one value for each material face (material_face_count(), not
  // the limit): vector v (below kMaterialFaceVectors) of face f is at v x material_face_count() + f. So a vector is one
  // run of the size that ComputeMomentumFromVelocityOnValues takes.
  Buffer<double> material_face_vectors;
  Buffer<MaterialFaceWords> material_face_words;  // One per material face: face f at f.
  // m/s along +axis, one per material face: face f at f. The velocity before pressure BuildRatePoints was given, which
  // ComputePowerLostToViscosity reads for an empty span.
  Buffer<double> material_face_velocity_before_pressure;
  // One per material face: the index of the blocking face it points at (ViscousMaterialFace::blocking_face_index), or
  // kNoBlockingFace. Written by BuildRatePoints with the words, on either processor.
  Buffer<std::uint32_t> material_face_blocking_index;
  // kFreeSolidVectors / 6 vectors, one after the other, of six values for each free solid (free_solid_count(), not the
  // limit): value k (below 6) of vector v (below 5) of free solid s is at ((v x free_solid_count() + s) x 6) + k. So a
  // vector is one run of the size that ComputeMomentumFromVelocityOnValues takes.
  Buffer<double> free_solid_vectors;
  // The arrays that the inner solve and pressure's pieces take as whole Buffers, one value for each material face (the
  // first material_face_count() values; the rest is room for the limit) or six for each free solid (the first 6 x
  // free_solid_count()). The joint solve writes them and nothing else reads them.
  Buffer<double> material_face_momentum;  // The near faces' momentum of the inner solve, N s.
  Buffer<double> material_face_velocity;  // The near faces' velocity w, m/s along +axis.
  // The velocity of each blocking-material face given to pressure's pieces: entry k is the w of the near face whose
  // blocking_face_index is k (one for each BlockingMaterialFace, never more than the near faces).
  Buffer<double> blocking_material_velocity;
  Buffer<double> blocking_material_push;  // dt A_k (p_low - p_high) of face k (ComputeCoupledPush), N s.
  Buffer<double> free_solid_momentum;  // The free solids' momentum of the inner solve: force N s, then torque N m s.
  Buffer<double> free_solid_motion;  // V (m/s) then Omega (rad/s), as the inner solve's unknowns xi.
  Buffer<double> free_solid_push;  // The push of the pressure on each free solid (ComputeCoupledPush): N s then N m s.
  // kFreeSolidBlockLength per free solid, the 6 x 6 block (and its factor) by matrix row: the entry in matrix row r and
  // column c of free solid s is at s x kFreeSolidBlockLength + 6 r + c.
  Buffer<double> free_solid_blocks;
  Buffer<double> free_solid_factors;
  // kFreeSolidMotionValues per free solid: V then Omega before pressure, as BuildRatePoints was given them (component k
  // of free solid s is at s x kFreeSolidMotionValues + k). ComputePowerLostToViscosity reads them for an empty span.
  Buffer<double> free_solid_motion_before_pressure;
  // One per free solid: its solid_entry, its index in RatePointInputs::solids. A rate point that stores a solid index
  // reads the motion of the free solid whose entry here equals it.
  Buffer<std::int32_t> free_solid_entries;
  Buffer<std::int32_t> solid_index_of_point;  // One per rate point.
  // kSolidPointValues per rate point: coefficient k (below 6) of rate point p is at p x kSolidPointValues + k.
  Buffer<double> solid_point_coefficients;
  // kPushValues per solid, per cell block, by block: value k (below 6) of solid s in cell block b is at
  // (b x settings().max_solids + s) x kPushValues + k.
  Buffer<double> solid_push_partials;
  // kPushValues per solid, on the processor: value k of solid s is at s x kPushValues + k (force, then torque).
  Buffer<double> push_on_solids;
  // The CPU copy of the push on solids: one entry for each solid (kPushValues doubles, 48 bytes), always in CPU memory.
  Buffer<ViscousPushOnSolid> push_on_solids_cpu;
  // kPushValues doubles for each solid, always in CPU memory: the GPU push is read into it as plain numbers, then
  // written to push_on_solids_cpu, so a call allocates nothing. Solid s at s x kPushValues (force, then torque).
  Buffer<double> push_numbers_cpu;
  // One byte for each material face (max_material_faces), always in CPU memory: the one-source check of the near faces
  // (the caller's spans are CPU memory, so the check is made on the host for either processor) marks each blocking
  // face that a near face points at, then reads the marks. Written by the check of every call that has near faces.
  Buffer<std::uint8_t> blocking_face_marks_cpu;
  // The work arrays of the GPU build, cell places + 1 entries each, empty on the CPU. Entry i of both is for the i-th
  // cell place of the block range being built: first the number of rate points and of coefficients the cell holds, then
  // the exclusive prefix sums in place, so that entry i is the first rate point and the first coefficient of cell i,
  // and the last entry the total.
  Buffer<std::uint32_t> first_point_of_cell;
  Buffer<std::uint32_t> first_coefficient_of_cell;
  // The GPU copies of the spans of RatePointInputs that the build reads, empty on the CPU, which reads the spans
  // themselves. Each build writes the first entries of each: the solids (max_solids entries), their slip lengths
  // (max_solids) and the ingredient viscosities (max_ingredients). Entries past the caller's counts are not read.
  Buffer<contact::Solid> input_solids;
  Buffer<double> input_solid_slip_length;
  Buffer<double> input_ingredient_viscosity;
  // The GPU copies of the near faces (max_material_faces entries) and of the free solids (max_free_solids entries) of
  // RatePointInputs, which the build's launches read; and the room for one cell's stretch coefficients when a failure
  // is found again (kMaxCellFacePieces + max_material_faces entries).
  Buffer<ViscousMaterialFace> input_material_faces;
  Buffer<FreeSolidForViscousSolve> input_free_solids;
  Buffer<FaceCoefficient> failure_scratch;
  Buffer<ViscosityStatusRecord> status_record;  // One record on the GPU; empty on the CPU.
  // The control record of the GPU solves (velocity_solve_device_steps.h): one on the GPU, written by the GPU's
  // one-thread steps and read by viscosity once for each outer iteration (nothing inside an inner solve; pressure's
  // pieces read their own stage states); empty on the CPU.
  Buffer<InnerSolveControl> solve_control;
  std::optional<SumBuffers> sum_buffers;
  std::optional<OrderBuffers> order_buffers;
};

// The working buffers of the viscosity module on one processor. Owns every array of the memory estimate and the
// validity mark of the rate points it holds: the step_try of the BuildRatePoints call that wrote them, 0 before the
// first call and after a failure, and the number of rate points and coefficients that call wrote. Move-only. No
// allocation after it is built.
class ViscosityBuffers {
 public:
  ViscosityBuffers(const ViscosityBuffers&) = delete;
  ViscosityBuffers& operator=(const ViscosityBuffers&) = delete;
  ViscosityBuffers(ViscosityBuffers&&) noexcept = default;
  ViscosityBuffers& operator=(ViscosityBuffers&&) noexcept = default;
  ~ViscosityBuffers() = default;

  // The processor the buffers live on.
  [[nodiscard]] RunOn run_on() const {
    return settings_.run_on;
  }

  // The limits the buffers were built for.
  [[nodiscard]] const ViscosityBufferSettings& settings() const {
    return settings_;
  }

  [[nodiscard]] ViscosityArrays& arrays() {
    return arrays_;
  }
  [[nodiscard]] const ViscosityArrays& arrays() const {
    return arrays_;
  }

  // The step_try of the call that wrote the rate points and their coefficients; 0 when they are not valid.
  [[nodiscard]] std::uint64_t rate_point_step_try() const {
    return rate_point_step_try_;
  }

  // Sets the validity mark of the rate points: 0 before a writer starts and after it fails, its step_try on success.
  // Any change of the mark also clears are_free_solid_factors_current: the factors belong to the rate points that the
  // mark named.
  void set_rate_point_step_try(std::uint64_t step_try) {
    rate_point_step_try_ = step_try;
    are_free_solid_factors_current_ = false;
  }

  // Whether free_solid_factors hold the factors of the free solids' blocks of the rate points that the mark names:
  // ComputeVelocityDiagonal sets it after it wrote them, and a change of the mark clears it. SolveVelocity reuses the
  // factors while it is set and factors again while it is not.
  [[nodiscard]] bool are_free_solid_factors_current() const {
    return are_free_solid_factors_current_;
  }
  void mark_free_solid_factors_current() {
    are_free_solid_factors_current_ = true;
  }
  void clear_free_solid_factors_current() {
    are_free_solid_factors_current_ = false;
  }

  // How many entries of `points` and of `coefficients` the call that set the mark wrote, from index 0. A writer
  // sets them to 0 with the mark; read them only while the mark is above 0.
  [[nodiscard]] std::int32_t rate_point_count() const {
    return rate_point_count_;
  }
  [[nodiscard]] std::int32_t rate_coefficient_count() const {
    return rate_coefficient_count_;
  }

  // The step duration (s) the stored coefficients of the rate points are scaled with: each is sqrt(step duration x
  // point weight) times the plain coefficient (1/m). 0 while the mark is 0. Read it with the mark.
  [[nodiscard]] double rate_point_step_duration() const {
    return rate_point_step_duration_;
  }

  // Sets the step duration of the stored coefficients: 0 beside the mark before a writer starts, the step duration of
  // the call on success.
  void set_rate_point_step_duration(double step_duration) {
    rate_point_step_duration_ = step_duration;
  }

  // Sets the two counts of the entries written. A writer sets them to 0 beside the mark before it checks or writes
  // anything, and to the numbers it wrote on success.
  // clang-tidy: the two counts are in the order of their accessors.
  // NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
  void set_rate_point_counts(std::int32_t rate_point_count, std::int32_t rate_coefficient_count) {
    rate_point_count_ = rate_point_count;
    rate_coefficient_count_ = rate_coefficient_count;
  }

  // How many material faces and free solids the call that set the mark was given: the entries of material_face_words
  // and the blocks of free_solid_blocks it wrote. 0 with the mark, and when the call had none.
  [[nodiscard]] std::int32_t material_face_count() const {
    return material_face_count_;
  }
  [[nodiscard]] std::int32_t free_solid_count() const {
    return free_solid_count_;
  }

  // Sets the two counts of the records written, as set_rate_point_counts does for the points.
  // clang-tidy: the two counts are in the order of their accessors.
  // NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
  void set_record_counts(std::int32_t material_face_count, std::int32_t free_solid_count) {
    material_face_count_ = material_face_count;
    free_solid_count_ = free_solid_count;
  }

 private:
  friend std::expected<ViscosityBuffers, ViscosityFailure> BuildViscosityBuffersFromEstimate(
      const ViscosityBufferSettings& settings,
      RunMemory& run_memory,
      RunMemory& cpu_run_memory,
      std::span<const MemoryEstimateEntry> estimate
  );

  explicit ViscosityBuffers(const ViscosityBufferSettings& settings) : settings_(settings) {
  }

  ViscosityBufferSettings settings_;
  ViscosityArrays arrays_;
  std::uint64_t rate_point_step_try_ = 0;
  double rate_point_step_duration_ = 0;
  std::int32_t rate_point_count_ = 0;
  std::int32_t rate_coefficient_count_ = 0;
  std::int32_t material_face_count_ = 0;
  std::int32_t free_solid_count_ = 0;
  bool are_free_solid_factors_current_ = false;
};

// Builds the working buffers for the limits `settings`: one buffer for each array of
// BuildViscosityMemoryEstimate(settings), in the estimate's order. An entry with MemoryWhere::kRunOn is a piece of
// `run_memory` (BuildBuffer, BuildCellValues, BuildFaceValues, and BuildSumBuffers and BuildOrderBuffers by their
// RunMemory& forms); the entry with MemoryWhere::kCpu, the CPU copy of the push on solids, is a piece of
// `cpu_run_memory`. In a CPU run the step passes the same object twice. Each piece comes zeroed; the status record
// on the GPU holds kNoFailureKey; the rate point mark is 0.
//
// Units: bytes. The bytes taken from each block equal ComputeRunMemoryBytes of the estimate for that block's `where`:
//   the build checks it and fails with kInternalFault when they differ.
// Requires: settings.run_on == run_memory.run_on() and cpu_run_memory.run_on() == RunOn::kCpu (assert in debug
//   builds).
// Fails: kSolveInBatchesNotSupported  max_loaded_blocks is above 0; checked first, nothing is taken
//        kBadInput          max_cell_count is not a positive multiple of 64 (or has more cell blocks than a grid
//                           holds), max_face_count is not max_cell_count / 64 * 240, max_rate_point_count is
//                           negative or above kMaxRatePointsPerCell per cell, max_coefficient_count is negative or
//                           above kMaxFacesPerRatePoint per rate point, a count above what a 32-bit index holds, or
//                           max_solids or max_ingredients above what an int holds; nothing is taken
//        kRunOnCallFailed   CheckCanRunOn(settings.run_on) failed (nothing is taken), the stack of the viscosity GPU
//                           functions could not be set on the GPU for another reason than memory (nothing is taken),
//                           or the write of the status record on the GPU failed (the pieces were taken; the caller
//                           discards the blocks)
//        kOutOfMemory       the GPU could not provide the stack of the viscosity GPU functions (magnitude = its bytes
//                           for every thread the GPU holds at once; nothing is taken); or a piece does not fit its
//                           block; magnitude = the bytes asked for that piece, before rounding. Earlier pieces stay
//                           counted in handed_out_bytes(); the caller discards the blocks
//        kInternalFault     a buffer error no input causes, or the pieces taken differ from the estimate
//        On failure nothing is returned.
// Read: docs/method-paper/fluidity-method.typ <sec-viscosity>
std::expected<ViscosityBuffers, ViscosityFailure>
BuildViscosityBuffers(const ViscosityBufferSettings& settings, RunMemory& run_memory, RunMemory& cpu_run_memory);

// The private form of BuildViscosityBuffers: builds the arrays of `settings` and then checks the bytes taken against
// `estimate` instead of BuildViscosityMemoryEstimate(settings), so a test can hand it an estimate that disagrees with
// the builder. It does not check the layout, the counts or CheckCanRunOn: the public form does all three first, and
// `settings` must pass them.
//
// Method: as BuildViscosityBuffers, ending with the check that each block handed out ComputeRunMemoryBytes(estimate,
//   no counts, where) bytes. When `run_memory` and `cpu_run_memory` are one object, its bytes equal the two sums added.
// Fails: kOutOfMemory, kRunOnCallFailed as BuildViscosityBuffers; kInternalFault when the bytes differ.
std::expected<ViscosityBuffers, ViscosityFailure> BuildViscosityBuffersFromEstimate(
    const ViscosityBufferSettings& settings,
    RunMemory& run_memory,
    RunMemory& cpu_run_memory,
    std::span<const MemoryEstimateEntry> estimate
);

}  // namespace fluidity::viscosity
