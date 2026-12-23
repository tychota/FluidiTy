// The two passes of the viscous operator, and the power lost to viscosity, on the rate points of the buffers.
//
// Purpose: apply the operator K = M + dt E^T W E to a face velocity in two passes, and measure the power the
//   viscosity takes out of a velocity, so the inner solve, the push on solids and the tests call each piece alone.
//
// Idea: the rate points built by BuildRatePoints store their coefficients scaled by sqrt(step duration x weight), so
//   one use of the operator is symmetric by construction. The point pass (ComputeScaledPointRates) gives each rate
//   point its scaled rate, the sum of stored coefficient x face velocity over its coefficients in face order. The face
//   pass (ComputeMomentumFromVelocity, after the point pass) gives each face its face inertia times its velocity plus,
//   over the rate points of its list by face in rate point order, the stored coefficient times the point's scaled
//   rate; a given face (inertia 0) gets 0. Every output has one writer and no sum crosses items, so no floating-point
//   atomic is needed. The power lost is the sum over the rate points of weight x (E u + g)^2 for the velocity u and the
//   part g that known velocities fix; it is one partial per cell block, then math::TreeSum over the partials in block
//   order. It is 0 for a rigid motion that no solid or material touches, and never negative. A rigid translation with a
//   near material face or a free solid in the rate points is 0 too, and so is a rigid turn with a free solid that turns
//   with the liquid; a rigid turn with a near material face is not 0, because the stick takes the velocity of the
//   cell's own near face at half a cell width as the surface velocity, which is exact for a translation and not for
//   a turn. The passes run on the processor of the
//   buffers, the CPU or the GPU, with the same numbers in the same order: on the GPU one thread writes each rate
//   point's rate, each face's momentum and each cell block's partial, and a failing item offers its failure key, the
//   smallest of which names the failure the CPU would report first. The partials are kept in the buffers'
//   power_partials array, which the fixed tree adds on either processor. Example: a liquid block that moves as one has
//   every rate point at rate 0, so its power lost is 0.0. A channel sheared at rate s through liquid of viscosity mu
//   and volume V loses mu s^2 V. The rate points may also hold near material faces and free solids (BuildRatePoints):
//   then the point pass adds the coefficients on the near faces' velocities (the entries of kFirstMaterialUnknown and
//   above) in the same one running sum: the builder sorts the entries of a point by face place after it has built them,
//   wherever it first met a near face, so the near face entries come after the entries of the liquid faces. For a point
//   that stores a free solid it then adds the six stored coefficients R times that solid's motion; the face pass also
//   gives each near face its face mass times its velocity plus its terms, and each free solid, for each matrix row, its
//   6 x 6 mass block's matrix row times its motion plus the stored R of its points times their scaled rates: one
//   partial for each cell block (its members in point order), then math::TreeSum over the blocks in block order.
//
// Words:
//   scaled rate   the sum of stored coefficient x face velocity of one rate point, sqrt(step duration x weight) times
//                 the plain rate without the part from known velocities (viscosity/viscosity_pass_steps.h)
//   given face    a face with face inertia 0: it is not solved, and the operator gives it momentum 0
// Owns:    ComputeScaledPointRates, ComputeMomentumFromVelocity, ComputeMomentumFromVelocityOnValues,
//          ComputePowerLostToViscosity
// Uses:    CPU-only guard (base/cpu_only.h), Buffer (base/buffer.h), FaceValues (grid/grid_values.h),
//          ViscosityBuffers (viscosity/viscosity_buffers.h), ViscosityFailure (viscosity/viscosity_error.h)
// Implementation uses: the steps of viscosity/viscosity_pass_steps.h, ComputeTreeSum (base/ordered_sums.h) and, in a
//          build with GPU code, the GPU half of viscosity/viscosity_passes_gpu.h
// Used by: the viscous solve and the tests of the viscosity module
// Read:    docs/method-paper/fluidity-method.typ <sec-viscosity-solve>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <expected>
#include <span>

#include "fluidity/base/buffer.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/viscosity/viscosity_buffers.h"
#include "fluidity/viscosity/viscosity_error.h"

namespace fluidity::viscosity {

// Computes the scaled rate of every rate point of `buffers` for `velocity` into the buffers' point_rate array.
//
// Method: steps 1 and 2.
//   Step 1 checks the inputs, in the order of Fails.
//   Step 2 writes, for each rate point in index order, ComputeScaledPointRate: the sum over its stored coefficients,
//   in coefficient order, of stored coefficient x velocity at the coefficient's face. The first rate that is not
//   finite ends the step and fails.
// Units: m kg^(1/2) / s. The velocity is in m/s along +axis, one value per face place of the bound grid; every face
//   that a coefficient names, a given face included, is read and must be finite (a given face's coefficient is 0, but 0
//   times a NaN is a NaN); a face that no coefficient names is not read. The rate_from_solids of a point is not added:
//   this is sqrt(dt W) E u without g.
// Order: one sum per point, no sum across points. Two calls on equal inputs give equal bits.
// Requires: `buffers` and `velocity` are on one processor, the CPU or the GPU; the rate points were built
//   (BuildRatePoints) for the grid `velocity` is bound to. material_face_velocity holds one value for each material
//   face of the rate points (null when they hold none) and free_solid_motion six for each free solid (null when none).
// Fails: kBadInput          material_face_velocity or free_solid_motion is not the size the rate points hold (null with
//                           none, else one value per material face, six per free solid)
//        kRunOnCallFailed   `buffers` and `velocity` are not on one processor, a build without GPU code is given GPU
//                           arrays, or on the GPU a launch, the reset or a read of the status record failed
//        kWrongStageOrder   the rate point mark of `buffers` is 0
//        kWrongGridVersion  `velocity` is not bound to the grid version and block count of the rate points
//        kNotFinite         a rate is not finite (cell_index the point's cell, magnitude the rate)
//        kInternalFault     on the GPU the status record holds a key that no item gives (a fault of FluidiTy)
//        On failure the point_rate array holds unspecified values; nothing else changes. The failure is the one of the
//        first point in point order, on either processor.
std::expected<void, ViscosityFailure> ComputeScaledPointRates(
    ViscosityBuffers& buffers,
    const grid::FaceValues<double>& velocity,
    const Buffer<double>* material_face_velocity,
    const Buffer<double>* free_solid_motion
);

// Applies one use of the viscous operator K = M + dt E^T W E to `velocity`: the point pass, then the face pass, into
// `momentum`.
//
// Method: steps 1 to 3.
//   Step 1 checks the inputs, in the order of Fails.
//   Step 2 is ComputeScaledPointRates.
//   Step 3 writes, for each face place of the bound grid in ascending order, ComputeMomentumOfFace: 0 when the face
//   inertia (the buffers' face_inertia) is 0, else face inertia x velocity, then, for each use in the list by face in
//   rate point order, stored coefficient x the point's scaled rate, one running sum. A face place that is no face piece
//   has face inertia 0 and so gets 0. A momentum that is not finite fails.
// Units: kg m/s for a velocity in m/s and a face inertia in kg.
// Order: one sum per face, in the order of the list by face. No sum across faces. A free solid's matrix row: the mass
// block
//   matrix row times the motion, one running sum over the columns, plus math::TreeSum over the cell blocks, in block
//   order, of the block's partial (the stored coefficient of the matrix row times the scaled rate of each member point,
//   ascending, one running sum from +0.0).
// Requires: as ComputeScaledPointRates; `momentum` is on the buffers' processor, bound to the same grid, and is not
//   `velocity`; the buffers' face_inertia is bound to that grid too and holds the inertia the rate points were built
//   with (a face that BuildRatePoints solved must not read 0 there: its momentum would be 0 while its coefficients
//   still enter the other faces' momentum); the material face and free solid arrays, in and out, are
//   the size the rate points hold (null with none; one value per material face and six per free solid, a momentum in
//   kg m/s and in N s then N m s), and an output is not its input array. The material faces and free solids are on the
//   CPU: a buffer set that holds any is built by BuildRatePoints on the CPU only.
// Fails: kBadInput          a material face or free solid array is not the size the rate points hold; an output
//                           array is its input array; `momentum` is `velocity` or the buffers' face_inertia
//        kRunOnCallFailed   `buffers`, `velocity`, `momentum` or the buffers' face_inertia are not on one processor, a
//                           build without GPU code is given GPU arrays, or on the GPU a launch, the reset or a read of
//                           the status record failed
//        kWrongStageOrder   the rate point mark of `buffers` is 0
//        kWrongGridVersion  `velocity`, `momentum` or the buffers' face_inertia is not bound to the grid version and
//                           block count of the rate points
//        kNotFinite         a rate (cell_index the point's cell, magnitude the rate) or a momentum (face_piece_index
//                           the face, magnitude the momentum) is not finite; the first in this order: the rates, the
//                           face places, the material faces (face_piece_index its place), then the free solids by
//                           index and matrix row (a free solid's failure names no place: its magnitude is the
//                           momentum)
//        kInternalFault     on the GPU the status record holds a key that no item gives (a fault of FluidiTy)
//        On failure `momentum` and point_rate hold unspecified values; nothing else changes. The failure is the one the
//        CPU finds first: the first rate in point order, else the first momentum in face place order.
std::expected<void, ViscosityFailure> ComputeMomentumFromVelocity(
    ViscosityBuffers& buffers,
    const grid::FaceValues<double>& velocity,
    const Buffer<double>* material_face_velocity,
    const Buffer<double>* free_solid_motion,
    grid::FaceValues<double>& momentum,
    Buffer<double>* material_face_momentum,
    Buffer<double>* free_solid_momentum
);

// The form of ComputeMomentumFromVelocity over plain arrays of values in place of Buffers: the same two passes, the
// same numbers in the same order, and the same failures. The velocity solve gives it parts of the buffers' working
// vectors, which are not Buffers of the size the rate points hold.
//
// Method, Units, Order and Fails: as ComputeMomentumFromVelocity, with a span for each Buffer. A span is right when its
//   size is the number of values the rate points hold for its kind: 0 when they hold none of the kind (an empty span
//   stands for the null Buffer), else one value for each material face and six for each free solid. A span of the wrong
//   size is kBadInput, as is an output span that starts where its input span starts.
// Requires: as ComputeMomentumFromVelocity; the spans are on the CPU, and no output span overlaps an input span except
//   by starting at the same address (which is kBadInput).
std::expected<void, ViscosityFailure> ComputeMomentumFromVelocityOnValues(
    ViscosityBuffers& buffers,
    const grid::FaceValues<double>& velocity,
    std::span<const double> material_face_velocity,
    std::span<const double> free_solid_motion,
    grid::FaceValues<double>& momentum,
    std::span<double> material_face_momentum,
    std::span<double> free_solid_momentum
);

// Computes the power lost to viscosity at `velocity`: the sum over the rate points of weight x (E u + g)^2, in W.
//
// Method: steps 1 to 3.
//   Step 1 checks the inputs, in the order of Fails.
//   Step 2 gives each cell block of the bound grid its partial, ComputePowerOfBlock, into the buffers' power_partials:
//   the powers of its points in point order, one running sum from +0.0 (a block with no point has partial +0.0). Each
//   power is the weight x (rate + rate_from_solids)^2 of one point, from its stored coefficients and the point's own
//   rate_from_solids.
//   Step 3 adds the partials in block order with the fixed tree of math::TreeSum (ComputeTreeSum). A partial or the
//   total that is not finite fails.
// Order: the partials by block, then the tree. The result does not depend on how the points are cut into threads, and
//   is the same on the CPU and on the GPU, the same bits unless the total is NaN.
// Units: W (kg m2 / s3). The velocity is in m/s along +axis, one value per face place of the bound grid; every face a
//   coefficient names, a given face included, is read and must be finite; a given face enters the rate only through
//   g, which BuildRatePoints stored.
// Requires: `buffers` and `velocity` are on one processor, the CPU or the GPU; the rate points were built
//   (BuildRatePoints) for the grid `velocity` is bound to. The two spans hold one value for each material face and six
//   for each free solid of the rate points; an empty span stands for the values before pressure that BuildRatePoints
//   was given (the buffers hold them), and for none when the rate points hold no record of its kind. `buffers` is not
//   const: the call writes power_partials.
// Fails: kBadInput          a span is neither empty nor the size the rate points hold
//        kRunOnCallFailed   `buffers` and `velocity` are not on one processor, a build without GPU code is given GPU
//                           arrays, or on the GPU a launch or the sum of the partials failed
//        kWrongStageOrder   the rate point mark of `buffers` is 0
//        kWrongGridVersion  `velocity` is not bound to the grid version and block count of the rate points
//        kInternalFault     the buffers hold no sum buffers (checked after the mark and the grid), or the sum of the
//                           partials reports a size mismatch (a fault of FluidiTy)
//        kNotFinite         a partial or the total is not finite (magnitude the total)
//        On failure no total is returned; power_partials holds unspecified values and nothing else changes.
std::expected<double, ViscosityFailure> ComputePowerLostToViscosity(
    ViscosityBuffers& buffers,
    const grid::FaceValues<double>& velocity,
    std::span<const double> material_face_velocity = {},
    std::span<const double> free_solid_motion = {}
);

}  // namespace fluidity::viscosity
