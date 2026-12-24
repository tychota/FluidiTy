// The rate points of one step, built from the liquid geometry: the viscosity of each cell, its stretch points, its
// edge shear points and its fitted shear points, with the list of the points that read each face.
//
// Purpose: turn the liquid geometry and the particles' amounts into the list of rate points that the viscous
//   operator applies, so the operator and the pressure solve read one set of coefficients.
//
// Idea: the viscous force on the liquid comes from how fast it deforms, measured at rate points
//   (viscosity/deformation_rate.h). BuildRatePoints gives every cell that holds liquid a viscosity, the mixture of
//   its ingredients, and three stretch points, one per axis. A stretch point reads the face pieces of its cell with
//   the coefficient `sign x open_area / open_volume`, and the known flow that fixed or driven solids push through
//   blocked pieces goes into its `rate_from_solids`. A piece closed by a free solid moves with the solid's unknown
//   motion, so the point stores `sign x area / open_volume` times the solid's velocity there, R, beside it; the blocked
//   part of each blocking near material face moves with the face's unknown w, `sign x blocked_area / open_volume` on w,
//   for every blocking set that holds the piece.
//   Pressure's flow imbalance counts the same pieces, so in a cell with an equation the three stretch rates add up to
//   minus the flow imbalance over the open volume. The stretch points
//   are read from the geometry alone, not from the equations, so a surface cell whose centre is in air but that
//   holds liquid keeps its stretch points and its drag. An edge shear point is the half sum of two derivatives, each
//   read from a pair of face pieces a cell width apart: a face that is missing sticks to the solid whose face lies on
//   the plane between the pair (half a cell from the read face, with the solid's slip length), or is replaced by the
//   nearest read pair of the liquid surface, and an edge where either derivative finds no such pair has no point; a
//   face closed on the surface of a fixed or driven solid is given at the solid's flow. A cell quarter at an edge that
//   is no edge shear point (the cells around it are not one size, or a solid crosses one of them) joins the cell's
//   fitted shear point for the axis pair: a local linear fit of the face velocities around the cell centre gives the
//   derivative of each velocity component along each axis, from four face positions chosen by distance, and the point
//   is the half sum of two of them; a solid within a cell width adds its own surface point, moved into the solid by
//   its slip length, with the solid's velocity; where no solid is near and the cell is at a material (one of its own
//   face pieces is a near material face, blocking or not), the centre of the cell's own near face of the fit's axis
//   with the lowest face place is a position of its own, and the fit reads there the unknown w of that face. A face of
//   a stretch point that has no face inertia is given at the velocity before pressure. The stored coefficients are
//   scaled: each is sqrt(step_duration x point weight) times the plain value in 1/m, and ReadRatePoints divides the
//   scale out again. Every failed call leaves the rate point
//   mark of the buffers at 0, a failed input check included, so a later reader fails kWrongStageOrder.
//   Example: a cell of 0.1 m full of liquid at 1 Pa s, open on all six sides: viscosity 1 Pa s; three points of
//   weight 2 x 1 x 1e-3 = 2e-3 kg m2/s with the coefficients -10 and +10 1/m on the pieces of their axis.
//
// Choices beyond the design:
//   - ViscosityBufferSettings::max_ingredients is a field of its own, beside max_solids: the GPU buffers hold copies of
//     the solids, their slip lengths and the ingredient viscosities, so a build allocates nothing. The joint solve must
//     set it to at least the scene's ingredient count, or every GPU build fails kBuffersTooSmall with limit 0.
//   - A count above what the buffers were built for (solids, ingredients, points, coefficients, cells, face places) is
//     kBuffersTooSmall, as contact's MoveParticles gives for its solids; pressure gives kBadInput for the pushes and
//     free solids of its own lists. The same counts give the same error on the CPU and on the GPU.
//
// Words:
//   rate point mark  the step_try of the call that wrote the rate points, kept in ViscosityBuffers
//   missing face     a face of a pair that rule M does not read (no place, not read), see viscosity/rate_point_steps.h
//   list by face    for every face place, the rate points that hold a coefficient on it, in ascending rate point index
// Owns:    RatePointInputs, BuildRatePoints, RatePointsSnapshot, ReadRatePoints
// Uses:    CPU-only guard (base/cpu_only.h), Solid (contact/solid_shapes.h), CellBlockRange (grid/grid_ids.h),
//          FaceValues (grid/grid_values.h), StaggeredGrid (grid/staggered_grid.h), GeometrySnapshot
//          (pressure/geometry_snapshot.h), CellsFromParticles (transfer/cells_from_particles.h),
//          DeformationRatePoint, FaceCoefficient (viscosity/deformation_rate.h), ViscosityBuffers
//          (viscosity/viscosity_buffers.h), ViscosityFailure (viscosity/viscosity_error.h)
// Implementation uses: the items of viscosity/rate_point_steps.h, ApplyGridVersion (grid/grid_values.h),
//          ToViscosityFailure (viscosity/failure_mapping.h)
// Used by: the viscous operator, the joint solve of velocity and pressure and the tests of the viscosity module
// Read:    docs/method-paper/fluidity-method.typ <sec-viscosity-rate-points>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <vector>

#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/pressure/geometry_snapshot.h"
#include "fluidity/transfer/cells_from_particles.h"
#include "fluidity/viscosity/deformation_rate.h"
#include "fluidity/viscosity/viscosity_buffers.h"
#include "fluidity/viscosity/viscosity_error.h"
#include "fluidity/viscosity/viscous_solid_types.h"

namespace fluidity::viscosity {

// What BuildRatePoints reads. Nothing is copied: the pointers and spans stay alive for the call.
struct RatePointInputs {
  const grid::StaggeredGrid* grid = nullptr;
  // The cell blocks to work on; border cells are read only. Any range of the grid's blocks is accepted; the joint
  // solve needs every block. cell_viscosity is written for the cells of the range only: an edge shear point that reads
  // a border cell's viscosity computes it from the cell amounts, as step 3 does, and writes nothing there.
  grid::CellBlockRange block_range{};
  // Same step try as the cell amounts. cell_eighths and face_piece_centres must not be null.
  const pressure::GeometrySnapshot* geometry = nullptr;
  // One entry: the liquid material set's amounts. Only ingredient_volume, current_volume and step_try are read.
  std::span<const transfer::CellsFromParticles* const> cells_from_particles;
  std::span<const double> ingredient_viscosity;  // Pa s, by scene ingredient index. Zero for snow.
  std::span<const contact::Solid> solids;  // Ascending solid_id.
  // m, one per entry of `solids`, or empty (every solid sticks). 0 is full stick; +infinity is free slip.
  std::span<const double> solid_slip_length;
  // The near faces of every blocking material set: velocity unknowns of the joint solve. Sorted by face_piece_index,
  // then material_set, each pair once. May be empty. An edge shear point that
  // reads a near face as a missing face of its pair (rule M, (m2)) sticks to the material at half a cell width and
  // holds a coefficient on the face's unknown w (the entry kFirstMaterialUnknown + the index in this list). A blocking
  // material face joins the wet quarters of an edge (ComputeIsOpenConnection), although its open area is 0, and the
  // stretch points of its two cells read its blocked_area on w (its coverage_volume_rate left out of rate_from_solids),
  // each blocking near face of a piece that two sets hold on its own w.
  // NOLINTNEXTLINE(readability-redundant-member-init): the empty default lets a designated initializer leave it out.
  std::span<const ViscousMaterialFace> material_faces{};
  // One for each free solid of the try, in pressure::FreeSolidPush::solid_index order. May be empty. Each one's slip
  // length (solid_slip_length at its solid_entry) is 0: a free solid sticks. A face whose centre lies in or on a free
  // solid is a missing face (rule M, (m3)); an edge point that sticks to one holds, beside the point, the six
  // coefficients R of its velocity at the stick point Q (the solid_point_coefficients), and no rate_from_solids part
  // for it.
  // NOLINTNEXTLINE(readability-redundant-member-init): the empty default lets a designated initializer leave it out.
  std::span<const FreeSolidForViscousSolve> free_solids{};
  // V (m/s) then Omega (rad/s), 6 for each entry of free_solids: the motion before pressure. Empty with no free solid.
  // Read for a rate point that reads two different solids: the one of the higher solid index stays in rate_from_solids
  // at this motion.
  // NOLINTNEXTLINE(readability-redundant-member-init): the empty default lets a designated initializer leave it out.
  std::span<const double> free_solid_motion_before_pressure{};
  // kg; 0 marks a given face. Read by the edge shear points (rule M: a face is solved when its inertia is above 0 and
  // it is not closed). Null: a face has inertia when its piece ends are liquid to liquid or liquid to air.
  const grid::FaceValues<double>* face_inertia = nullptr;
  // m/s. The velocity of a face given in a stretch point: an open piece of a stretch point with no face inertia adds
  // coefficient x this velocity to its rate_from_solids. A solid-flow face is given at its solid flow, never at this
  // array. Must not be null.
  const grid::FaceValues<double>* velocity_before_pressure = nullptr;
  double step_duration = 0;  // s, positive.
};

// Builds the viscosity of each cell, the stretch, edge shear and fitted shear points of this step and the list of the
// points by face into the buffers, and sets their rate point mark to the geometry's step_try.
//
// Method: steps 1 to 5.
//   Step 1 sets the mark and the counts to 0, before any check and touching no array.
//   Step 2 checks the inputs, in the order of Fails. No array is written when one fails; the mark and the counts stay
//   0.
//   Step 3 binds cell_viscosity to the grid and writes it for every place of the blocks of the range: for an active
//   cell with filled_volume above 0 the mixture of its ingredients (ComputeCellViscosity), else 0. A cell with liquid
//   and no particle takes the value of the touching cell with particles and the lowest CellId, or 0 when there is none.
//   Step 4 writes, in ascending cell place of each block in order, the three stretch points (x, y, z) of every active
//   cell with filled_volume above 0, kAir surface cells with liquid included, whether or not it has an equation. A
//   point's coefficients are by ascending face place, `sign x open_area / open_volume` with sign +1 on the high side,
//   and its rate_from_solids is the sum of `sign x solid_volume_rate / open_volume` over its pieces but those closed
//   by a free solid (open area 0, centre in or on the solid by rule M's (m3) test). Such a piece adds
//   `sign x area / open_volume` x R(piece centre) to the point's stored solid coefficients: the solid's flow through
//   it at the unknown motion. A piece that blocking sets hold adds, for each set's blocking near material face,
//   `sign x blocked_area / open_volume` on the face's unknown w (after the point's face places, by piece then entry)
//   and takes the face's share, `sign x coverage_volume_rate / open_volume`, out of the piece's part of
//   rate_from_solids, as pressure replaces it for every set. The
//   weight is 2 x viscosity x filled_volume. Points are written compactly from index 0. first_point_of_block is
//   written for every block of the grid: 0 up to the first block of the range, the index of the block's first point
//   for each block of the range, and the number of points from the end of the range on.
//   Step 4 also writes the edge shear points. Each same-size edge is built once, by the lowest CellId among its cells
//   (liquid or not), as the half sum of the derivatives along its two axes with coefficients -/+ 0.5 / h on a face
//   pair. The weight is the shear weight of the four quarters (ComputeShearWeight), and no point is made at zero
//   weight, in a cell crossed by a solid or when either derivative finds no pair (no face pair of rule (b), at a
//   surface edge, a grid end or a size change), so a rigid rotation reads rate 0 at every edge point made away from
//   solids (and at a no-slip solid that turns with the liquid; not at a near material face: its stick takes the
//   velocity of the near face at half a cell width as the surface velocity, exact for a translation and not for
//   a turn). A cell's shear points come after its stretch points, by axis pair XY, XZ, YZ and corner 0 to 3. Step 4
//   also writes the fitted shear points, after the edge shear points of the cell. A cell gets one for an axis pair when
//   a quarter of it joins: the edge at that quarter's corner is no edge shear point because the cells around it are not
//   one size, or because a solid crosses one of them, and the quarter holds liquid. The weight is 4 x the cell's own
//   viscosity x the sum of the joined quarters' liquid volumes; no point is made at weight 0. The fit of one velocity
//   axis takes the faces of that axis that rule M reads, the faces of the cell's window whose place is read as solved
//   or as a solid-flow face, never a closed face of a fixed box. The faces are picked by squared distance of their open
//   centre from the cell centre, ties by face place, with the solid point of a solid whose slip length is finite.
//   Where no solid is near and the cell is at a material, the centre of the cell's own near face of the fit's axis
//   with the lowest face place is a position of its own, and the fit reads there the unknown w of that face (the entry
//   kFirstMaterialUnknown + its index in material_faces); an axis with no near face of its own has none. A cell is at
//   a material when one of its own face pieces is a near material face, blocking or not, since a near face's velocity
//   is a material unknown, so every fitted cell that owns a near face gets a stick term. The pick compares face places
//   only, with no distance and no tolerance. A solid in reach of the covered surface wins. A pick on a solid-flow face
//   is given (stored coefficient 0, the solid's flow in rate_from_solids), a pick on the solid point only adds to
//   rate_from_solids; the other picks keep an entry, a zero fit coefficient included. The coefficients are by
//   ascending face place, the near face unknowns last; at most 8 each. Step 4 also folds in the given stretch faces:
//   a stretch face without face inertia is given at the velocity before pressure, so its stored coefficient becomes 0
//   and coefficient x velocity goes into rate_from_solids. This is done for each cell right after its stretch points,
//   before any scale. Step 4 also stores, beside each rate point, the solid it reads (solid_index_of_point, -1 for
//   none) and the six coefficients R of its velocity there (solid_point_coefficients): for a solid of any motion kind.
//   A fixed or driven solid keeps its known velocity in rate_from_solids and R is stored for the force report; a free
//   solid's velocity is the unknown R xi. A point that reads two solids stores the lower solid index; the other's term
//   stays in rate_from_solids (a free one at its motion before pressure). The call also writes the near faces and free
//   solids into the buffers for the passes: for each material face its words and its velocity before pressure, for each
//   free solid its mass block, its motion before pressure and its solid entry. Step 5 scales every stored coefficient
//   and every stored R by sqrt(step_duration x point weight), then builds the list by face from the scaled values (the
//   near face unknowns are the unknowns after the face places): BuildGroupsByDestination over the coefficients
//   (point_uses, first_use_of_face). It sets the counts, the step duration and the mark last. On the GPU steps 3 to 5
//   give the same points, weights, coefficients, counts and lists as on the CPU, each double within 1e-15 + 1e-13
//   |value| of the CPU's and every integer and order the same: one thread for each cell builds its viscosity and counts
//   its points, a prefix sum gives each cell its first point and first coefficient, a second launch writes them, one
//   thread for each rate point scales its coefficients, and the list by face is grouped as on the CPU. The call writes
//   the solids, their slip lengths, the ingredient viscosities, the near faces, the free solids and their motion before
//   pressure to the buffers' GPU arrays first, and one thread for each near face and for each free solid writes its
//   record, so it asks for no memory. The GPU build takes near faces and free solids as the CPU does: the same R, the
//   same records and the same unknowns after the face places.
// Units: coefficients in 1/m, rate_from_solids in 1/s, weights in kg m2/s, viscosity in Pa s.
// Order: points by block of the range, then ascending cell place (the order of CellId inside a block), then kind
//   (the three stretch points, then the edge shear points, then the fitted shear points), then axis pair, then corner
//   (edge points only). The list by face holds, for each face place, the coefficients on it by ascending rate point
//   index.
// Invariant: in every cell with an equation, pressure::ComputeFlowImbalance is minus open_volume times the sum of the
//   three stretch rates of the cell, each rate = sum of coefficient x velocity + rate_from_solids, for a velocity
//   that is the velocity before pressure at the pieces that are no connection. Inflow minus outflow on one side,
//   outflow minus inflow on the other.
// Requires: the processor is the buffers' (CPU or GPU): the grid, the geometry's arrays, the cell amounts, the face
//   inertia and the velocity before pressure are on it too. The six spans (ingredient viscosities, solids, slip
//   lengths, material faces, free solids and their motion) are always CPU memory. The buffers are built for at least
//   the grid's cells, and on the GPU for at least as many solids as `solids` holds and as many ingredients as
//   `ingredient_viscosity` holds (settings.max_solids and max_ingredients).
// Fails, in the order of the checks of step 2:
//        kBadInput           a pointer that must not be null is (the grid, the geometry, its cells, face pieces, cell
//                            eighths, face piece centres or arrays_step_try, the one entry of cells_from_particles);
//                            the ingredient viscosities are not one finite non-negative value per ingredient; the slip
//                            lengths are neither empty nor one value for each solid, or one is negative or NaN;
//                            a free solid has a mass that is not finite and above 0, an inertia or an origin that
//                            is not finite, a solid_entry that is not an index of `solids` or that an earlier free
//                            solid has too, or a nonzero slip length; free_solid_motion_before_pressure is not 6
//                            finite values for each free solid (the magnitude is the offending number when there is
//                            one: the mass, the solid_entry, the slip length, the motion value, or the motion's
//                            size);
//                            step_duration is not positive and finite; the range reaches past the grid's blocks;
//                            ingredient_volume is shorter than the grid's cells need;
//                            a material face has a face place outside the grid, a face mass that is not finite and
//                            above 0, a velocity before pressure that is not finite, or a blocking_face_index that is
//                            neither kNoBlockingFace nor below material_faces.size() (a BlockingMaterialFace has
//                            an entry pointing at it, so the list is no longer than that; the joint solve checks the
//                            index against the equations' list), a face with a blocking_face_index whose blocked_area
//                            is not finite and above 0 or whose coverage_volume_rate is not finite, or the list is
//                            not strictly ascending by (face place, material_set) (the failure names the face place
//                            and the value of a material face);
//                            velocity_before_pressure is null
//        kRunOnCallFailed    an input array (the face inertia and the velocity before pressure included) is not on the
//                            buffers' processor, or the buffers' processor is the GPU and none is available (the
//                            build has no GPU code); also from steps 3 to 5 on the GPU, when a copy of a span, a
//                            launch, a prefix sum, the grouping or the read of the status record or of a total fails
//        kWrongGridVersion   the geometry, a geometry array, the cell amounts, the face inertia or the velocity before
//                            pressure is bound to another grid version or block count
//        kWrongStageOrder    the geometry's step_try is 0 or its arrays carry another try, or the cell amounts carry
//                            another try than the geometry's (including 0)
//        kBuffersTooSmall    cell_viscosity holds fewer cells than the grid, first_use_of_face fewer entries than the
//                            grid's face places + material_faces.size() + 1, material_faces or free_solids are more
//                            than settings.max_material_faces or max_free_solids hold, on the GPU the solids or the
//                            ingredient viscosities are more than the buffers' GPU arrays hold (settings.max_solids,
//                            max_ingredients), or the points or the coefficients are more than the arrays hold
//                            (magnitude the number needed, limit the number held); the solids and the ingredient
//                            viscosities are checked against settings.max_solids and max_ingredients on the CPU too; on
//                            the GPU a total of points or of coefficients above 2^32 - 1 is this error as well
//                            (magnitude 2^32, limit the entries of the points or of the coefficients)
//        Steps 3 and 4 report the first item in this order: the viscosity of all cells before the stretch points.
//        kBadInput           an ingredient volume is negative or not finite (cell_index the cell that read it, a
//                            border cell included when an edge point read its viscosity); an open volume is not
//                            above 0 or a piece has a negative open area (cell_index the cell)
//        kLiquidAtEdgeNotConnected  the liquid quarters around an edge are not joined through open face pieces
//                            (cell_index the cell that builds the edge); reported after any stretch point failure
//        kTooFewNearbyFaces  the fit of a fitted shear point found no four independent positions (cell_index the
//                            cell); reported after any stretch or edge shear failure. A known layout that gives it
//                            is not supported: a material surface on a size change from the fine side, a layer of near
//                            faces in the fine cells whose top lies on the change. The coarse cells over it read
//                            faces of x and y in their own layer only, one plane, and the fine cells of the layer
//                            have no read face of z within the window of the fit. The fit is not loosened, so the
//                            build fails there
//        kInternalFault      a stretch point reads three distinct free solids (cell_index the cell; a point stores
//                            one and folds a second in, so a third is a fault of FluidiTy's solid lists); the search
//                            for the faces of a fit failed (cell_index the cell), reported with the fitted
//                            failures; or the grouping of the list by face failed; on the GPU also the buffers hold no
//                            order buffers, a prefix sum of the build fails with a buffer error that is neither a
//                            size mismatch (that is kBuffersTooSmall, as an overflow of the totals) nor a failed
//                            launch (kRunOnCallFailed), or the status record holds a key that no item gives
//                            (every build of the buffers makes the order buffers, so these are faults of FluidiTy; no
//                            error of the prefix sum is neither of the two today, so that case is empty)
//        kNotFinite          a viscosity, a coefficient, a solid rate, a weight or a scaled coefficient is not finite
//        kBuffersTooSmall    also from step 4, when the points or the coefficients of a cell do not fit; it ends
//                            step 4 at once, so it comes before a failure of a shear point of an earlier cell
//        kOutOfMemory is never returned: the call allocates nothing (only BuildViscosityBuffers does).
//        A failure from step 2 leaves every array as it was. A failure from step 3, 4 or 5 leaves unspecified: the
//        points, the coefficients (a failed scale may have scaled the coefficients of other points, on the GPU of any
//        subset of them; those of the failing point are not scaled), cell_viscosity, first_point_of_block, the list by
//        face (point_uses and first_use_of_face), the work arrays of the grouping and, on the GPU, the work arrays of
//        the build and the buffers' copies of the spans. The mark, the counts and the step duration stay 0.
// Read: docs/method-paper/fluidity-method.typ <sec-viscosity-rate-points>
std::expected<void, ViscosityFailure> BuildRatePoints(const RatePointInputs& inputs, ViscosityBuffers& buffers);

// A CPU copy of the rate points of the buffers, for tests and diagnostics.
struct RatePointsSnapshot {
  std::vector<DeformationRatePoint> points;
  // 1/m. The plain coefficient values: the stored ones divided by sqrt(step duration x point weight), 0 for a point
  // of weight 0.
  std::vector<FaceCoefficient> coefficients;
  std::vector<double> cell_viscosity;  // Pa s, by cell place of the bound grid; empty when no grid is bound.
  std::vector<std::uint32_t> first_use_of_face;  // face places + 1 entries: the first use of each face.
  // The list by face: for each face place of the bound grid, its uses in ascending rate point index. Here the
  // coefficient of a RatePointUse is plain (1/m, as `coefficients` above), not stored.
  std::vector<RatePointUse> point_uses;
  // Cell blocks + 1 entries: the points of block b are [first_point_of_block[b], first_point_of_block[b + 1]).
  std::vector<std::uint32_t> first_point_of_block;
};

// Copies the rate points, their coefficients, the cell viscosity and the list by face out of `buffers`.
//
// Method: the first rate_point_count() points and the first rate_coefficient_count() coefficients, with the scale
//   divided out of each, and cell_viscosity, first_use_of_face, point_uses and first_point_of_block for all places
//   of the blocks the cell_viscosity array is bound to. While the buffers' rate point mark is 0 the snapshot is empty.
// Requires: `buffers` are on the CPU; a snapshot of buffers on the GPU is empty.
// Read: docs/method-paper/fluidity-method.typ <sec-viscosity-rate-points>
RatePointsSnapshot ReadRatePoints(const ViscosityBuffers& buffers);

// The private form of the exclusive prefix sum that BuildRatePoints runs on the GPU over the first point of each cell
// and the first coefficient of each cell, for the test of its failure: scans the first `count` entries of `values`
// (which holds count + 1, GPU memory) in place with the order buffers of `buffers`, and gives the failure of the call
// when it fails, else a failure with error kNone. A total above 2^32 - 1 is kBuffersTooSmall with magnitude 2^32 and
// limit `held_count`, as BuildRatePoints gives for more points or coefficients than any buffer holds.
// Requires: a build with GPU code and buffers on the GPU; `values` is an array of those buffers.
// Fails: kBuffersTooSmall  the total overflows 32 bits; the failure of the buffer otherwise (mapped as
// ToViscosityFailure)
//        kInternalFault    the buffers hold no order buffers (a state no input produces)
ViscosityFailure ApplyRatePointPrefixSumForTest(
    Buffer<std::uint32_t>& values,
    std::size_t count,
    std::size_t held_count,
    ViscosityBuffers& buffers
);

}  // namespace fluidity::viscosity
