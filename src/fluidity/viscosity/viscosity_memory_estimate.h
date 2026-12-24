// The memory estimate of the viscosity module: every array its builder takes from the run's memory.
//
// Purpose: let the step add up the memory of viscosity and reserve it before any buffer exists.
//
// Idea: each array is one entry, listed in the order the builder takes its pieces, so ComputeRunMemoryBytes of the
//   estimate equals the bytes the builder hands out. An entry with several copies stands for that many arrays of
//   one element size and count, each its own piece. Every count comes from the settings, so every entry states its
//   own item count.
//
// Words:
//   memory estimate  the list of entries of a module or a run: every array it will allocate
//   entry            one line of a memory estimate: one array, or a group of identical arrays, and its size
// Owns:    BuildViscosityMemoryEstimate, BuildViscosityStackEstimate, CheckViscosityBufferCounts
// Uses:    CPU-only guard (base/cpu_only.h), MemoryEstimateEntry (base/memory_count.h), RunOn (base/run_on.h),
//          ViscosityBufferSettings (viscosity/viscosity_buffers.h), ViscosityFailure (viscosity/viscosity_error.h)
// Implementation uses: the stack size of the viscosity GPU functions (viscosity/viscosity_stack_gpu.h)
// Used by: ComputeViscosityBufferBytes and the builder of the viscosity buffers, whose tests compare the two
// Read:    docs/method-paper/fluidity-method.typ <sec-memory-estimate>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <expected>
#include <vector>

#include "fluidity/base/memory_count.h"
#include "fluidity/base/run_on.h"
#include "fluidity/viscosity/viscosity_buffers.h"
#include "fluidity/viscosity/viscosity_error.h"

namespace fluidity::viscosity {

// Builds the entries of the viscosity buffers, one per array, named "viscosity: <what>", all KeptFor::kOneStepTry,
// all counted by given_count. Entries, in this order (copies 1 unless stated; sizes are sizeof of the stored element;
// cells, faces, points, coefficients, blobs, material faces, free solids, solids and ingredients are the settings'
// limits, and blocks is cells / 64):
//   1 cell viscosity (cells, 8 bytes); the cell vectors: pressure candidate, imbalance and pressure diagonal (cells, 8,
//     copies 3); kept directions (cells, 8, copies 32); kept responses (cells, 8, copies 32).
//   2 rate points (points, 40 bytes); coefficients by rate point and point uses by face (coefficients each, 16
//     bytes); first use of face (faces + material faces + 1, 4 bytes); the two work arrays of the grouping that makes
//     the two lists (grouping destination and grouping item order, coefficients each, 4 bytes); rate point rates
//     (points, 8); first point of block (blocks + 1, 4 bytes); power lost partials (blocks, 8 bytes: one partial of the
//     power lost for each cell block, which the fixed tree adds).
//   3 face inertia (faces, 8 bytes, its own entry: one value per face place, never per cell); the eight other face
//     vectors: velocity diagonal, base momentum, momentum, candidate velocity, error, scaled error, direction and
//     operator output (faces, 8, copies 8).
//   4 sealed gas blob vectors (blobs, 8 bytes, copies 70: 70 arrays of one value for each blob); material face vectors
//     (material faces x 6 doubles, kMaterialFaceVectors), material face words (material faces, 16 bytes), material
//     face velocities before pressure (material faces, 8 bytes) and material face blocking indices (material faces, 4
//     bytes); free solid vectors (free solids x 30 doubles, kFreeSolidVectors), free solid blocks and factors (free
//     solids x 36 doubles, copies 2), free solid motions before pressure (free solids x 6 doubles) and free solid
//     entries (free solids, 4 bytes); material face joint vectors (material faces, 8 bytes, copies 4) and free solid
//     joint vectors (free solids x 6 doubles, copies 3).
//   5 solid index of each rate point (points, 4 bytes) and solid point coefficients (points x 6 doubles): the 52
//     bytes beside every rate point; solid push partials (blocks x solids x 6 doubles); push on solids (solids x 6
//     doubles) and, MemoryWhere::kCpu, its CPU copy and the viscous push numbers of the CPU read (solids x 6 doubles
//     each); blocking face marks (material faces, 1 byte, also MemoryWhere::kCpu).
//   6 only when settings.run_on is RunOn::kGpu: the two work arrays of the GPU build, first point of cell and first
//     coefficient of cell (cells + 1 entries, 4 bytes each); the GPU copies of the caller's spans: input solids
//     (solids, sizeof(contact::Solid) = 200 bytes), input solid slip lengths (solids, 8), input ingredient viscosities
//     (ingredients, 8), input material faces (material faces, sizeof(ViscousMaterialFace) = 48 bytes) and input free
//     solids (free solids, sizeof(FreeSolidForViscousSolve)); the failure scratch coefficients (the most face pieces of
//     a cell, grid::kMaxCellFacePieces, plus material faces; 16 bytes each); then the status record (1, 40 bytes,
//     sizeof(ViscosityStatusRecord)) and the solve control record (1, 160 bytes, sizeof(InnerSolveControl)).
//   7 the sum buffers and the order buffers of settings.run_on, one entry each: kGivenCount, bytes_each 1, given_count
//     the bytes of ComputeSumBuffersSize at one value for each cell block and of ComputeOrderBuffersSize at one item
//     for each coefficient or face place, whichever is more.
// The estimate has no stack entry: the stack of the viscosity GPU functions is held by the driver outside the run's
// memory, so BuildViscosityStackEstimate gives its entry apart.
// Units: bytes, through ComputeMemoryBytes and ComputeRunMemoryBytes.
// Example: 10 cell blocks (640 cells, 2,400 faces) on the CPU: face inertia is 2,400 doubles, 19,200 bytes, in a
//   piece of 19,200; the eight other face vectors are eight such pieces.
// Fails: never raises; settings that BuildViscosityBuffers rejects as kBadInput give the empty list, so no buffer is
//   built from it. max_loaded_blocks is not read: the batched layout is not built.
// Read: docs/method-paper/fluidity-method.typ <sec-memory-estimate>
std::vector<MemoryEstimateEntry> BuildViscosityMemoryEstimate(const ViscosityBufferSettings& settings);

// Builds the one estimate entry of the stack the viscosity GPU functions need, which BuildViscosityBuffers reserves on
// the GPU outside the run's memory: "viscosity: GPU stack of the viscosity functions", kGivenCount, kWholeRun,
// MemoryWhere::kDriverStack, bytes_each = kViscosityStackBytes (viscosity/viscosity_stack_gpu.h: the largest local
// bytes per thread of the module's compiled functions) and given_count = the threads the GPU holds at once (threads
// per multiprocessor x multiprocessors). For RunOn::kCpu the entry counts nothing: given_count and bytes_each are 0.
// The driver keeps one stack, so a run's total takes the largest driver-stack entry of its modules, not their sum
// (base/memory_count.h).
// Example: 55,296 resident threads of a 36-multiprocessor sm_120 card, each kViscosityStackBytes. RunOn::kCpu: 0.
// Fails: kRunOnCallFailed  RunOn::kGpu cannot run (CheckCanRunOn), or a query of the GPU failed.
// Read: docs/method-paper/fluidity-method.typ <sec-memory-estimate>
std::expected<MemoryEstimateEntry, ViscosityFailure> BuildViscosityStackEstimate(RunOn run_on);

// Checks that the counts of `settings` are the ones the buffers can be built for: max_cell_count is a positive
// multiple of 64 with no more cell blocks than a grid holds; max_face_count is max_cell_count / 64 * 240;
// max_rate_point_count is from 0 to kMaxRatePointsPerCell per cell and max_coefficient_count from 0 to
// kMaxFacesPerRatePoint per rate point, both within what an index of 32 bits holds; max_solids and max_ingredients are
// at most what an int holds (2,147,483,647). The other limits are any value.
// Fails: kBadInput  a count is outside the limits above, with no place and magnitude 0.
std::expected<void, ViscosityFailure> CheckViscosityBufferCounts(const ViscosityBufferSettings& settings);

}  // namespace fluidity::viscosity
