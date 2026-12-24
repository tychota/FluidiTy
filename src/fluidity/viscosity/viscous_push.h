// The push that the viscous liquid gives every solid over the step.
//
// Purpose: find, from the velocity the joint solve accepted, how much momentum the liquid's viscosity gives each solid,
//   so the solids module can add it to the pressure's push on that solid.
//
// Idea: the viscous drag is the energy dt/2 (E x + g)^T W (E x + g) of the rate points, and a solid's motion enters the
//   rate of every point that reads it through the six stored coefficients R of that point. The push on the solid is the
//   derivative of that energy against its motion, with the sign of the force the liquid gives: -dt R^T E_s^T W (E x +
//   g). Each rate point stores the solid it reads, R included, for fixed, driven and free solids alike, and the push is
//   the sum over those points of -R x sqrt(step duration x weight) (E x + g) (the stored coefficients and the scaled
//   rate carry one sqrt(step duration x weight) each). The first three numbers are the force and the last three the
//   torque about the solid's origin at the start of the step (a free solid's centre of mass), in world axes: R holds
//   the arm from that origin to the rate point itself, so the force acts where the liquid touches the solid and not at
//   the solid's centre. A point stores the lowest-index solid that has a coefficient other than 0 (a solid at slip
//   length +infinity is read by no rate point), so the other solid gets nothing from that point. A fixed or driven
//   solid of slip length +infinity stores no R at the stretch points of the pieces it blocks either
//   (FindBlockingSolidOfPiece takes finite slip lengths only), so its report holds no viscous normal push: a free-slip
//   driven box pushing into liquid reports none, though the stretch rate at its face is not 0. Each cell block adds
//   its own points in ascending order into one partial for each solid, and math::TreeSum adds the partials in block
//   order. Example: a plate of area A over liquid of viscosity mu at the linear profile of speed U over the height H,
//   moving at U along +x: the push on the plate is -dt mu A U / H along +x, and the turning push is the arm of the
//   points times that force.
//
// Words:
//   push on a solid   the momentum the liquid's viscosity gives the solid over the step: N s and N m s about its origin
// Owns:    ComputeViscousPushOnSolids, ComputeViscousPushOnSolidsOnValues
// Uses:    CPU-only guard (base/cpu_only.h), Buffer (base/buffer.h), FaceValues (grid/grid_values.h),
//          ViscosityBuffers (viscosity/viscosity_buffers.h), ViscosityFailure (viscosity/viscosity_error.h),
//          ViscousPushOnSolid (viscosity/viscous_solid_types.h)
// Implementation uses: the steps of viscosity/viscous_push_steps.h and math::TreeSumOf (base/tree_sum.h)
// Used by: the joint solve of velocity and pressure and the tests of the viscosity module
// Read:    docs/method-paper/fluidity-method.typ <sec-viscosity-coupled>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <expected>
#include <span>

#include "fluidity/base/buffer.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/viscosity/viscosity_buffers.h"
#include "fluidity/viscosity/viscosity_error.h"
#include "fluidity/viscosity/viscous_solid_types.h"

namespace fluidity::viscosity {

// Computes the viscous push on every solid of `push_on_solids` for `velocity`, the near faces' velocities and the free
// solids' motion: entry s is -dt R^T E_s^T W (E x + g) over the rate points that store solid s, 0 for a solid no rate
// point stores.
//
// Method: steps 1 to 3.
//   Step 1 checks the inputs, in the order of Fails.
//   Step 2 gives each cell block its partials, ApplySolidPushPartialsOfBlock, into the buffers' solid_push_partials:
//   the points of the block in ascending point order, six numbers for each solid, one running sum from +0.0.
//   Step 3 writes each solid's entry, ComputeSolidPushValue: each of its six numbers is minus math::TreeSum over the
//   blocks, in block order, of the partials. A number that is not finite fails.
// Units: N s for the push and N m s for the turning push, the second about the solid's origin at the start of the step
//   (the centre of mass of a free solid) in world axes. The velocity is in m/s along +axis, a near face's velocity in
//   m/s along +axis and a free solid's motion V (m/s) then Omega (rad/s), as the joint solve's.
// Order: the partials by block, then the fixed tree: the result does not depend on how the points are cut into
//   threads. Two calls on equal inputs give equal bits.
// Requires: `buffers` and `velocity` are on the CPU; the rate points were built (BuildRatePoints) for the grid
//   `velocity` is bound to; `push_on_solids` holds one entry for each solid of RatePointInputs::solids, in that order,
//   and at most settings().max_solids entries; the arrays of the records are null (none of the kind in the rate points)
//   or as ComputeMomentumFromVelocity takes them. `buffers` is not const: the call writes its scratch,
//   solid_push_partials.
// Fails: kBadInput          a record array is not the size the rate points hold; `push_on_solids` holds more entries
//                           than the buffers' max_solids, or fewer than a rate point's stored solid index needs
//                           (checked after the mark and the grid)
//        kRunOnCallFailed   `buffers` and `velocity` are not on one processor, or are on the GPU where no GPU code is
//                           compiled in, or a GPU launch or copy failed
//        kWrongStageOrder   the rate point mark of `buffers` is 0
//        kWrongGridVersion  `velocity` is not bound to the grid version and block count of the rate points
//        kNotFinite         the rate of a point that stores a solid is not finite (cell_index the point's cell,
//                           magnitude the rate; the first point in point order), or a number of the push is not finite
//                           (magnitude the number)
//        On failure `push_on_solids` holds unspecified values; nothing else the caller owns changes.
std::expected<void, ViscosityFailure> ComputeViscousPushOnSolids(
    ViscosityBuffers& buffers,
    const grid::FaceValues<double>& velocity,
    const Buffer<double>* material_face_velocity,
    const Buffer<double>* free_solid_motion,
    Buffer<ViscousPushOnSolid>& push_on_solids
);

// The form of ComputeViscousPushOnSolids over spans of values: the same sums in the same order and the same failures.
// The joint solve gives it the first entries of the buffers' push array and the near faces' and free solids' values,
// which are not Buffers of the size the rate points hold.
//
// Method, Units, Order and Fails: as ComputeViscousPushOnSolids, with `push_on_solids` the solids of the call, one
//   entry for each (its size is the number of solids), and a span for each Buffer. A record span is right when its size
//   is the number of values the rate points hold for its kind: empty when they hold none.
// On the GPU (`buffers` and `velocity` on the GPU, GPU code compiled in): one launch gives each cell block's partials
// and one the six numbers of each solid, with the same sums in the same order, the same bits and the same failures as
// the CPU; the record spans are GPU memory and `push_on_solids` is CPU memory, written by one copy after the launches
// when nothing failed. The rate point build has checked each stored solid against settings().max_solids, and the first
// launch checks each against the size of `push_on_solids` as the CPU does (a stored solid it does not hold is kBadInput
// before any number is written); the stored solids are GPU memory, so the host cannot make that check itself.
// Requires: as ComputeViscousPushOnSolids; `push_on_solids` does not overlap a record span.
std::expected<void, ViscosityFailure> ComputeViscousPushOnSolidsOnValues(
    ViscosityBuffers& buffers,
    const grid::FaceValues<double>& velocity,
    std::span<const double> material_face_velocity,
    std::span<const double> free_solid_motion,
    std::span<ViscousPushOnSolid> push_on_solids
);

}  // namespace fluidity::viscosity
