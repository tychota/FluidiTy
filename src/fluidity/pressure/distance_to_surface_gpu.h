// The GPU half of the distance to the liquid surface, private to pressure/: the declarations of what
// pressure/distance_to_surface_gpu.cu defines.
//
// Purpose: let pressure/distance_to_surface_cpu.cc run ComputeDistanceToSurface on the GPU without including a CUDA
//   header.
//
// The GPU form chooses the curvature cells the CPU form chooses (ComputeIsCurvatureCell: the liquid cells that touch
// air or the grid edge and the air cells that touch liquid; for one material the cells within two touching steps of the
// surface) and fills each record with the smoothed particle distance at the cell's centre and its 18 curvature points
// (ComputeCurvatureValueAt, radius 4 widths of the cell's own size level), from the cell liquid moments that a launch
// of the moments pass wrote first. Both come from the shared steps these launches call, so the records are the CPU's to
// the bit; the GPU test compares them on drops of particles.
//
// Idea: the CPU half has checked the call, built the arrays of the read materials on the GPU and chosen the
//   launches. The functions here are those launches, thin loops over the per-item functions of
//   pressure/distance_to_surface_steps.h: one thread for each read particle (the check of size levels), cell place of
//   the grid (the moments), corner place, cell place of the range (the centre, then the choice of curvature cell) and
//   value of a record (the centre and the curvature points). Each thread writes only the entries of its own item, so no
//   value depends on the order of the threads. A failing item offers its failure key to a status record with an integer
//   atomic minimum, so the failure reported is the CPU half's first, whatever the order of the threads; no
//   floating-point atomic is used. The status record and the failure live in a DistanceGpuState, one GPU buffer that
//   the CPU half builds for the call. A second launch lets the thread that holds the smallest key write its failure to
//   the state. The curvature cells are compacted in cell order by the CPU half between two launches, with
//   BuildGroupsByDestination, so the thread of a curvature point finds its cell in the list of curvature cells. This
//   header is used only when GPU code is compiled in, so the CPU file names it only under `#if
//   defined(FLUIDITY_HAS_GPU)`. It uses the C++20 subset and includes no CPU-only header.
//
// Same bits: the CPU half and the GPU half run one function for each item, so every distance is the same bits on both
//   processors unless it is NaN: it is a minimum of exact differences, one product for each radius and
//   math::Length of an offset, and the GPU functions are compiled without fused multiply-add. A NaN is never
//   written: a candidate that is not finite fails its item.
//
// Stack: ptxas (-Xptxas=-v, release build, the build log of the CUDA container, CUDA 13.4.1) gave the GPU functions of
//   pressure/distance_to_surface_gpu.cu these stack frames, in bytes for each thread: sm_86 and sm_89:
//   ApplyCurvatureChoicePass 1,448; ApplyCurvatureValuePass 1,344; WriteCurvatureFailure 2,224; ApplyCornerPass,
//   ApplyCentrePass, WriteCornerFailure and WriteCentreFailure 1,088: the 128 pending blocks of the walk at 4 bytes
//   each, 512, and the wall test of the closing rule (ComputeIsNeighbourSkipped, kept as one copy by
//   FLUIDITY_NO_INLINE, since a copy at each of the six neighbours of each call site ran the CUDA compile of the
//   shared steps out of memory); ResetGpuState, OfferBadSizeLevels, WriteBadSizeLevelFailure, ApplyCellMomentsPass and
//   WriteCellMomentsFailure 0. sm_120: 1,008, 1,024 and 1,248 for the three curvature functions, 768 for the four
//   corner and centre ones, the others the same. The curvature functions grew with the mirror (FindMirrorBox, the
//   images, the closed-edge test of the choice), and the two that run both the choice and a value hold the frames of
//   both. kDistanceToSurfaceStackBytes is the largest, 2,224 bytes per thread,
//   above the driver's default stack of 1,024 bytes, so the stack of the context is raised: the pressure buffers
//   reserve it at setup at the size of the largest frame of every pressure GPU function (pressure_stack_gpu.h, 2,960
//   bytes today, the cell eighths of FindLiquidSurface), and the memory estimate counts it, so a launch needs no raise
//   and cannot fail on it. The functions have no recursion and no indirect call. The frames were read from the "bytes
//   stack frame" lines of the container's build log (out/check-commit/cuda.log) after the change.
//
// Owns:    DistanceGpuState, kDistanceToSurfaceGpuStateBytes, ResetDistanceStateOnGpu,
//          OfferBadParticleSizeLevelsOnGpu, WriteBadParticleSizeLevelFailureOnGpu, ApplyCornerAndCentrePassesOnGpu,
//          ChooseCurvatureCellsOnGpu, ComputeCurvaturePointsOnGpu, ApplyCellMomentsPassOnGpu,
//          WriteDistanceFailureOnGpu,
//          kDistanceToSurfaceStackBytes, ReadDistanceToSurfaceStackOnGpu
// Uses:    RunOnCallStatus (base/run_on_call.h), DistanceToSurfaceCall (pressure/distance_to_surface_steps.h),
//          ParticleFields (particles/particle_fields.h), PressureStatusRecord (pressure/pressure_status_record.h),
//          PressureFailure (pressure/pressure_error.h), DistancesAtCurvaturePoints (pressure/surface_tension.h)
// Used by: pressure/distance_to_surface_cpu.cc, the GPU test of the distance, and
//          pressure/distance_to_surface_gpu.cu, which defines them
// Read:    docs/method-paper/fluidity-method.typ <sec-liquid-surface>

#pragma once

#include <cstdint>
#include <span>

#include "fluidity/base/run_on_call.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/pressure/distance_to_surface_steps.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_status_record.h"
#include "fluidity/pressure/surface_tension.h"

namespace fluidity::pressure {

// What a call keeps on the GPU: the status record, and the failure that the failure launch writes. The failure starts
// as kInternalFault (ResetDistanceStateOnGpu), so a key that no thread holds, which no input gives, reports a fault.
struct DistanceGpuState {
  PressureStatusRecord status;
  PressureFailure failure;
};

// Bytes. The state of a call: the 16-byte status record and the 32-byte failure. Checked below.
inline constexpr std::uint64_t kDistanceToSurfaceGpuStateBytes = 48;
static_assert(sizeof(DistanceGpuState) == kDistanceToSurfaceGpuStateBytes, "the header states the state's size");

// Sets *state (GPU memory) to no failure, a zero count and the fault failure. One thread. The status of the launch.
RunOnCallStatus ResetDistanceStateOnGpu(DistanceGpuState* state);

// Offers the key of every read particle whose size level is not below grid::kMaxSizeLevels to state->status. One launch
// for each material whose count is not 0.
// Requires: fields_on_gpu holds one entry for each material, in GPU memory, whose size_level arrays cover that
//   material's particle count; particle_count_of_material[material] is the count of a read material and 0 for any
//   other, with one entry for each material; state is GPU memory that ResetDistanceStateOnGpu set.
RunOnCallStatus OfferBadParticleSizeLevelsOnGpu(
    const particles::ParticleFields* fields_on_gpu,
    std::span<const std::uint64_t> particle_count_of_material,
    DistanceGpuState* state
);

// Lets the thread of the particle whose key is `failure_key` write its failure (kBadInput, the size level value as
// magnitude) to state->failure. Requires: as OfferBadParticleSizeLevelsOnGpu; failure_key is the smallest key offered.
RunOnCallStatus WriteBadParticleSizeLevelFailureOnGpu(
    const particles::ParticleFields* fields_on_gpu,
    std::span<const std::uint64_t> particle_count_of_material,
    std::uint64_t failure_key,
    DistanceGpuState* state
);

// Runs the moments pass over every cell place of the grid (64 for each block of call.tables): writes
// call.cell_liquid_moments and offers the key of each failing item to state->status. A grid with no block launches
// nothing. Requires: call holds GPU pointers (tables, fields, is_read, cell_liquid_moments); state is GPU memory that
// ResetDistanceStateOnGpu set; call.curvature_rule is not kNone.
RunOnCallStatus ApplyCellMomentsPassOnGpu(const DistanceToSurfaceCall& call, DistanceGpuState* state);

// Runs pass 1 over every corner place of the grid and pass 2 over every cell place of call.blocks, writing
// call.corner_distance and call.centre_distance and offering the key of each failing item to state->status. A grid or a
// range with no block launches nothing for its pass.
// Requires: call holds GPU pointers (tables, fields, is_read, corner_distance, centre_distance); state is GPU memory
//   that ResetDistanceStateOnGpu set.
RunOnCallStatus ApplyCornerAndCentrePassesOnGpu(const DistanceToSurfaceCall& call, DistanceGpuState* state);

// Runs the choice of pass 3 over every cell place of call.blocks: destination_of_cell[i] is the destination of cell
// place first place + i, kCurvatureCellDestination for a curvature cell and kOtherCellDestination for any other, a cell
// whose choice failed included; the key of each failed choice is offered to state->status. Requires: as
// ApplyCornerAndCentrePassesOnGpu, after it; destination_of_cell is GPU memory of call.blocks.block_count x 64 entries;
// call.curvature_rule is not kNone.
RunOnCallStatus ChooseCurvatureCellsOnGpu(
    const DistanceToSurfaceCall& call,
    std::uint32_t* destination_of_cell,
    DistanceGpuState* state
);

// Runs the values of pass 3 over the curvature cells: for record `record` below record_count, with the cell place
// first place + cell_in_range_of_record[record], writes records[record] (the cell, its centre distance and its 18
// distances) and offers the key of each failing value to state->status. Requires: as ChooseCurvatureCellsOnGpu, after
// it, and cell_in_range_of_record lists the curvature cells in ascending place (the item order of the grouping by
// destination); records holds record_count entries in GPU memory.
RunOnCallStatus ComputeCurvaturePointsOnGpu(
    const DistanceToSurfaceCall& call,
    const std::uint32_t* cell_in_range_of_record,
    std::uint64_t record_count,
    DistancesAtCurvaturePoints* records,
    DistanceGpuState* state
);

// Lets the thread whose item has the key `failure_key` write its failure to state->failure: the launch that matches
// the pass of the key (cell places of the moments pass, corner places, cell places of pass 2, or cell places of pass
// 3). A key of another pass launches nothing and leaves the fault. Requires: call as for the passes; failure_key is the
// smallest key offered by the passes and is not kInternalFaultFailureKey.
RunOnCallStatus
WriteDistanceFailureOnGpu(const DistanceToSurfaceCall& call, std::uint64_t failure_key, DistanceGpuState* state);

// The local bytes per thread that the stack paragraph of this file's header states, and that the GPU test pins: the
// largest local memory any GPU function of the distance may keep. Bytes.
inline constexpr std::uint64_t kDistanceToSurfaceStackBytes = 2224;

// Raises *largest_bytes to the most local memory per thread that any GPU function of this half keeps, as the compiler
// sized it (cudaFuncGetAttributes, localSizeBytes), among all its GPU functions. Requires: largest_bytes is not null.
// Fails: kCallFailed  a query failed; every read runs before any error is checked, so *largest_bytes is then raised by
// every read that succeeded
RunOnCallStatus ReadDistanceToSurfaceStackOnGpu(std::uint64_t* largest_bytes);

}  // namespace fluidity::pressure
