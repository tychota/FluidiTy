// The distance to the liquid surface, from the particles of the liquid materials, the solid geometry the solids
// module gives the pressure stages, and the liquid cells and face pieces cut from them.
//
// Purpose: give the stages that find the liquid surface one array of the distance to the surface at every corner
//   place and cell centre, and the distances at the curvature points of the cells beside the surface; then cut every
//   cell and every face piece of a range of blocks by that surface and by the solids, so no other stage computes a
//   volume or an open area.
//
// Idea: the distance to the surface at a point is the smallest of |point - particle position| - radius over the nearby
//   particles of the liquid materials, capped at +2 widths of the size level of the block that stores the point (the
//   steps are in pressure/distance_to_surface_steps.h). The values of a curvature record are another kind of distance:
//   the smoothed particle distance (pressure/smoothed_distance_math.h), the weighted centre of the liquid within 4
//   widths turned into a distance in [-h, h] with h = 4 widths, so they have no cap of their own. Every liquid cell
//   holds particles, so the distance comes from particles
//   everywhere. A particle counts as a ball of radius particle_radius_in_cell_widths times the width of its
//   own size level: particles are sized to their cell (8 per cell, rest volume (w/2)^3), so one radius in metres would
//   leave the corners of big cells uncovered, while with 0.5 the corner of a cell, sqrt(3) w / 4 < w / 2 from its
//   nearest own particle, never reads as air. A corner value is a function of position, so it is written at every
//   lattice place, 125 per block, of every block of the grid the call is given, which holds the range and its border
//   blocks. It is computed from the block that stores the point (grid/cell_corners.h, "Where a corner is stored"), with
//   that block's cap and neighbourhood, so every place of one point holds the same bits. The search does not stop at
//   the 27 same-size-level blocks, the bigger block and the smaller blocks of the point's block: a counterexample is
//   two blocks of size level 0 side by side with a block of size level 1 inside the first, one particle ball in the
//   second reaching a point of the first (ParticleBeyondTheDesignNeighbourhood_IsStillFound), so the steps walk the
//   tree of blocks and skip a block only when no particle in it can lower the distance. Example: 0.05 m cells, one
//   particle of size level 0 at the origin and radius 0.25 widths: the distance at {0.1, 0, 0} m is 0.1 - 0.0125 =
//   0.0875 m; far from every particle it is the cap, 0.1 m. On the GPU each corner place, cell place and curvature
//   point is one thread of the same per-item steps, so every distance is the same bits as on the CPU unless it is NaN,
//   which fails its item: a corner or centre value is a minimum of exact differences, one product for each radius and
//   math::Length of an offset, and a curvature value is a weighted moment sum in the order of the block walk, both
//   compiled without fused multiply-add.
//
//   FindLiquidSurface clips each cell into its liquid, air and open volumes and each face piece into its open area, and
//   says what lies at the two ends of each face piece. A cell is liquid when the distance at its centre is negative
//   and some of it is liquid outside every solid. The pressure distance of a connection between two liquid cells is
//   the distance between their centres; to an air cell it is cut at the surface (the liquid share). Example: 0.1 m
//   cells, a liquid plane 0.03 m above the centre of cell A and the air cell B above it: the centre distances are
//   -0.03 m and 0.07 m, the liquid share is 0.03 / 0.10 = 0.3 and the pressure distance is 0.3 x 0.1 m = 0.03 m.
//
// Words:
//   all-liquids field   the distances computed from the particles of every counted liquid material together
//   one-material field  the distances computed from the particles of one liquid material only, in its own buffers
//   curvature cell      a cell that gets the distances at its curvature points (pressure/distance_to_surface_steps.h)
//   surface cell        a kLiquid cell with a side that touches air or an open grid edge, across any part of the side
//   closed face piece   a face piece whose open area is 0 (a solid closes it), on the grid edge or inside the grid: a
//                       wall, not air
// Owns:    kAllLiquidMaterials, SurfaceDistances, SurfaceDistanceInputs, ComputeDistanceToSurface,
//          CheckCallIsOnOneProcessor, SolidCoverage, LiquidSurfaceInputs, FindLiquidSurface
// Uses:    CPU-only guard (base/cpu_only.h), Buffer (base/buffer.h), RunOn (base/run_on.h), StaggeredGrid,
//          CellBlockRange, GridVersion, CornerValues, FaceValues (grid/staggered_grid.h, grid/grid_ids.h,
//          grid/grid_values.h), ParticlesTry (particles/particles_try.h), DistancesAtCurvaturePoints
//          (pressure/surface_tension.h), PressureBuffers (pressure/pressure_buffers.h), PressureFailure
//          (pressure/pressure_error.h), GeometrySnapshot (pressure/geometry_snapshot.h)
// Implementation uses: the steps of pressure/liquid_surface_steps.h, the steps of pressure/distance_to_surface_steps.h,
//          its GPU half
//          (pressure/distance_to_surface_gpu.h), the GPU half of FindLiquidSurface
//          (pressure/liquid_surface_gpu.h), BuildGroupsByDestination (base/stable_order.h), ToPressureArrays
//          (pressure/pressure_buffers_access.h), ToPressureFailure (pressure/failure_mapping.h), BuildFieldsToRead,
//          CheckGrouping (particles)
// Used by: FindLiquidSurface, FindMaterialBoundaries and the step
// Read:    docs/method-paper/fluidity-method.typ <sec-liquid-surface>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <cstdint>
#include <expected>
#include <span>

#include "fluidity/base/buffer.h"
#include "fluidity/base/run_on.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/particles/particles_try.h"
#include "fluidity/pressure/geometry_snapshot.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/surface_tension.h"

namespace fluidity::pressure {

// The value of SurfaceDistanceInputs::material_index that asks for the all-liquids field.
inline constexpr std::uint32_t kAllLiquidMaterials = 0xFFFFFFFFU;

// The distances ComputeDistanceToSurface wrote, and the grid they were written for. The arrays are buffers of
// PressureBuffers and stay valid as long as those buffers are not written again. The all-liquids field and the field
// of each counted material have each their own buffers, curvature records included, so a call for one field never
// replaces the arrays an earlier call for another field returned: the all-liquids call, then the call of each
// material, may all stay live together, in any order, until a call for the same field is made again.
struct SurfaceDistances {
  // m, distance_to_surface at every lattice place (125 per block) of every block of the grid the call was given, from
  // grid::ComputeCornerPosition: every place of one point holds the same value. Indexed by corner place index.
  const Buffer<double>* at_corners = nullptr;
  // m, distance_to_surface at the centre of every cell place (64 per block) of the range, active or not. Indexed by
  // cell place index of the whole grid.
  const Buffer<double>* at_centers = nullptr;
  // One entry per curvature cell, sorted by cell_index. Empty when surface_tension_max is 0. They are in the record
  // buffer of this call's field: curvature_point_distances for kAllLiquidMaterials, else the
  // one_material_curvature_point_distances entry numbered by the material's rank among the counted materials.
  std::span<const DistancesAtCurvaturePoints> around_surface_cells;
  grid::GridVersion grid_version{};  // The version of the grid the arrays were written for.
  // The block count of that grid: the places [0, block_count x places per block) hold values.
  std::uint32_t block_count = 0;
  // The material_index of the call that wrote the arrays. FindLiquidSurface reads only kAllLiquidMaterials.
  std::uint32_t material_index = kAllLiquidMaterials;
  // Whether that call wrote the curvature cells: it had surface_tension_max above 0. FindLiquidSurface needs them when
  // it is given a surface tension.
  bool has_curvature_points = false;
};

// What the solids module gives the pressure stages for one try. The only source of solid geometry.
struct SolidCoverage {
  // Over every active cell, also where there is no liquid (gas reads it).
  const grid::CornerValues<double>* distance_to_solid = nullptr;  // m, positive outside every solid.
  const grid::FaceValues<double>* solid_normal_velocity = nullptr;  // m/s along +axis, mean over the blocked part.
};

// What ComputeDistanceToSurface reads. The arrays of buffers are written, so none of them is an input.
struct SurfaceDistanceInputs {
  const grid::StaggeredGrid* grid = nullptr;
  grid::CellBlockRange blocks{};  // The range: the cell places of its blocks and the curvature cells among them.
  // The particles, grouped for `grid` (CheckGrouping with GroupingSettings{}: no particle has moved since).
  const particles::ParticlesTry* particles_try = nullptr;
  // One entry per material_index of the particles, 1 for each liquid material, 0 for the others: gas markers and
  // blocking materials are never read. All zero is accepted for kAllLiquidMaterials only: it means "no liquid", every
  // distance is the cap, positive, and no cell is a curvature cell (a gas-only scene calls it this way). Transfer's
  // stages still require at least one counted material.
  std::span<const std::uint8_t> material_is_counted;
  // kAllLiquidMaterials: the field of every liquid, the one FindLiquidSurface reads. A material index: the field of
  // that liquid only, in its own buffers (corner distances, centre distances and curvature records, all numbered by
  // the material's rank among the counted materials), kept for FindMaterialBoundaries until a call for the same
  // material is made again. A call for another field does not write them.
  std::uint32_t material_index = kAllLiquidMaterials;
  // No unit, above 0 and finite. A particle counts as a ball of radius particle_radius_in_cell_widths x the width of
  // the particle's own size level, one product, so both processors get the same bits. The step passes
  // StepSettings::particle_radius_in_cell_widths (0.5).
  double particle_radius_in_cell_widths = 0.5;
  // N/m, the largest surface tension over the ingredients, finite and not negative. 0 skips around_surface_cells.
  double surface_tension_max = 0;
  // The solids of the try, bound to the grid's version. Only distance_to_solid is read. The particle field reads it
  // whenever it is given: a point of the field beside a solid or a closed grid edge holds no particle there, and the
  // hole it makes in the liquid is closed (ComputeClosedDistanceAtPoint). With surface_tension_max above 0 it is also
  // read for the curvature: the smoothed distance of a curvature record is mirrored across the closed walls (a face
  // piece closed by a solid, or the zero of the solid distance) and the choice of curvature cells does not count a
  // closed face piece, on the grid edge or inside the grid, as air. Required with surface_tension_max above 0
  // (kBadInput when null); optional at surface_tension_max 0, where null means no walls, and when given it is checked
  // as with a tension.
  SolidCoverage solids;
};

// Computes the distance to the liquid surface at every corner place and cell centre, and the distances at the curvature
// points of the cells beside the surface (liquid cells that touch air, air cells that touch liquid), from the particles
// of the counted materials.
//
// Method: the checks in transfer's order, then the moments pass and three passes
//   (pressure/distance_to_surface_steps.h). The moments pass (kPassCellMoments) writes, for every cell place of the
//   grid, the rest volume and the first moment of the liquid of its particles. Pass 1 writes the corner places, pass 2
//   the cell places of the range, pass 3 the curvature cells in ascending cell place, each with its centre and its 18
//   curvature points in the order of ToCurvaturePointOffset, as smoothed distances read from the moments within 4 cell
//   widths. kAllLiquidMaterials writes
//   corner_distance_to_liquid, centre_distance and, when surface_tension_max is above 0, the curvature cells of every
//   liquid cell that touches air or the grid edge and of every air cell that touches liquid, across any part of a side.
//   A material index writes the buffers of
//   that material only (the one_material_corner_distances, one_material_centre_distances and
//   one_material_curvature_point_distances entry numbered by the material's rank among the counted materials) and,
//   when surface_tension_max is above 0, the curvature cells of every cell within two touching steps of a cell of the
//   other sign (CurvatureRule::kNearSurface).
// Lifetime: each field writes only its own buffers, curvature records included: kAllLiquidMaterials the buffers of
//   corner_distance_to_liquid, centre_distance and curvature_point_distances, a material index the three entries of
//   its rank. So the SurfaceDistances of one field stay valid across calls for the other fields, and are replaced
//   only by the next call for the same field (or by anything else that writes `buffers`, as the SurfaceDistances
//   comment says). A caller keeps one SurfaceDistances per field. The order is: the all-liquids call, then one call per
//   liquid material, then FindLiquidSurface, then FindMaterialBoundaries. The geometry mark is why: the all-liquids
//   call, and a one-material call with surface_tension_max above 0, set it to 0, and FindMaterialBoundaries needs the
//   geometry that FindLiquidSurface wrote with the mark of its try. A material call made after FindLiquidSurface
//   therefore spoils that geometry: FindMaterialBoundaries then fails with kWrongStageOrder.
// Records: the returned SurfaceDistances holds the material_index of the call and whether curvature points were
//   written (surface_tension_max above 0), which FindLiquidSurface checks.
// Units: m for every distance, N/m for surface_tension_max.
// Order: ascending cell place (moments pass), ascending corner place, ascending cell place, then ascending cell place
//   and curvature point. The failure reported is the first of that order, which is the one with the smallest failure
//   key.
// Requires: `buffers` was built for at least as many blocks as the grid has; `inputs.grid`, `buffers` and the particles
//   are on one processor, which can run (CheckCallIsOnOneProcessor); on the GPU the buffers are in the one-piece layout
//   (the batched layout keeps the moments and the curvature records in CPU memory, which the GPU launches cannot read,
//   and nothing returns an error for it). The grid and its particles are not changed during
//   the call.
// Processors: on the CPU one loop for each pass stops at the first failure. On the GPU one thread runs each item of a
//   pass, the curvature cells are compacted in cell order with BuildGroupsByDestination and the order buffers of
//   `buffers`, and the failure is the one with the smallest failure key. Both give the same distances to the bit,
//   unless a value is NaN, and the same failure, since the smallest key is the CPU's first failure. On the GPU the
//   passes after a failing pass 1 or 2 do not run, and the field written so far has unspecified values; the call
//   allocates GPU memory of its own for the arrays of the read materials and the one-entry state, and
//   frees it before it returns; the cell lists of the grouping are arrays of `buffers`.
// Checks, in this order: the mask (length particles_try->material_count(), entries 0 or 1); the material index (a
//   counted material, with at least one one-material buffer, and one buffer of curvature records, per counted
//   material); the range (inside the grid and not empty while the grid has blocks), the radius and the surface
//   tension; the block count of the buffers; the processors; the solids (a given solid distance bound to this grid and
//   on its processor; given when the surface tension is above 0); BuildFieldsToRead of each counted material;
//   particles::CheckGrouping(*particles_try, *grid, particles::GroupingSettings{}); then the size level of every read
//   particle, before any pass (on the GPU the first bad particle in material order, then particle order, is found by
//   an atomic minimum of its key, so the failure and its magnitude are the CPU's). A ParticlesFailure is mapped in
//   failure_mapping.h.
// Fails: kBadInput          a mask whose length is not the material count or that holds a value other than 0 and 1; a
//                           material index that is not counted, which includes any material index with an all-zero
//                           mask; more counted materials than one-material buffers (max_boundary_materials), for a
//                           material index; a range outside the grid or empty on a grid with blocks; a radius that is
//                           not finite and above 0; a surface tension that is not finite or is negative; a surface
//                           tension above 0 with no solid distance (solids.distance_to_solid null); a read
//                           particle whose size level is not below grid::kMaxSizeLevels
//        kWrongGridVersion  the grid has more blocks than the buffers were built for, or a given solid distance is
//                           bound to another grid version or block count
//        kParticlesNotGrouped  a particle moved since the grouping, or the grouping is not of this grid (CheckGrouping)
//        kNotFinite         a distance, a moment or a position is not finite; cell_index is the cell place of a moments
//                           pass, pass 2 or pass 3 failure, and magnitude is the corner place of a pass 1 failure
//        kRunOnCallFailed   the grid, the buffers, a read material's arrays and a given solid
//                           distance are not on one processor, that processor cannot run (CheckCallIsOnOneProcessor),
//                           or a GPU call failed
//        kOutOfMemory       the GPU could not provide the call's own memory (magnitude: the bytes asked)
//        kInternalFault     an item of a block the grid does not have, which no call gives (magnitude as for
//                           kNotFinite), more curvature cells than records, which no call gives, a failure key that
//                           no item holds or that cannot be ordered, a particles failure that no input causes (mapped),
//                           or order buffers missing or too small for the cells of the range on the GPU
//        A check that fails changes nothing: the buffers and the geometry mark are as before. Once the passes start, a
//        failure leaves the field written so far with unspecified values: the field named by material_index (the
//        all-liquids field for kAllLiquidMaterials) and, when the curvature cells are written, the record buffer
//        of that field (curvature_point_distances, or the one_material_curvature_point_distances entry of the rank).
//        The buffers of the other fields are not written. The geometry mark of the buffers is set to 0 just before the
//        first write of the all-liquids field or of the curvature cells, so a snapshot of those buffers is not valid
//        after a failure; a one-material call that writes no curvature cell leaves the mark as it was. Nothing is
//        returned on failure.
// Read: docs/method-paper/fluidity-method.typ <sec-liquid-surface>
std::expected<SurfaceDistances, PressureFailure>
ComputeDistanceToSurface(const SurfaceDistanceInputs& inputs, PressureBuffers& buffers);

// Checks that the grid, the buffers and the arrays of a read material are all on one processor, and that this processor
// can run: the check ComputeDistanceToSurface makes before it reads any array.
// Fails: kRunOnCallFailed  the three are not on one processor, or CheckCanRunOn failed for it (a GPU without a usable
//                          GPU, or in a build without GPU code)
std::expected<void, PressureFailure>
CheckCallIsOnOneProcessor(RunOn grid_run_on, RunOn buffers_run_on, RunOn particle_arrays_run_on);

// What FindLiquidSurface reads.
struct LiquidSurfaceInputs {
  const grid::StaggeredGrid* grid = nullptr;
  // The range: its cell places get a CellGeometry, and the face places of its blocks a FacePieceGeometry.
  grid::CellBlockRange blocks{};
  // The all-liquids field (kAllLiquidMaterials), for the same grid version. The corner values hold every corner of the
  // range's cells and face pieces, and the centre values the cells of the range and the cells across a face piece of
  // the range, which may lie in a border block. With surface_tension_max above 0 the curvature records of those cells
  // are needed too: a cell outside the range of the distance call has no record, and a face piece that touches it
  // takes the present centre distances, so the pieces would depend on how the grid is cut into ranges.
  SurfaceDistances distance_to_surface;
  SolidCoverage solids;  // Bound to the same grid version as the distances.
  double step_start_time = 0;  // s, finite. Solids and liquid are evaluated at this time; the snapshot carries it.
  double step_duration = 0;  // s, finite and above 0.
  // N/m, finite and not negative. 0 skips the curvature and the step limit; above 0 needs distance_to_surface to hold
  // the curvature cells (has_curvature_points), so it was made with a surface tension above 0.
  double surface_tension_max = 0;
  double lightest_density = 0;  // kg/m3, finite and not negative; above 0 when surface_tension_max is above 0.
  // true: passes 3 and 4 write the cell eighths and the face piece centres, and the snapshot points at them; the
  // buffers must have been built with has_viscous_ingredient. false: both arrays are left alone and the snapshot has
  // null pointers.
  bool has_viscous_ingredient = false;
  std::uint64_t step_try = 0;  // Which try of which step this is. Not 0: 0 means "no valid arrays".
};

// Cuts every cell place of a range of blocks and every face place of those blocks by the liquid surface and by the
// solids, and returns the snapshot of the result.
//
// Method: five checks, then the passes (pressure/liquid_surface_steps.h). Pass 1 writes the CellGeometry of each cell
//   place of the range, in ascending cell place. A place that holds no active cell gets the default CellGeometry
//   (kSolid, no volume). For an active cell: the cell is cut into six tetrahedra that share the diagonal from corner 0
//   to corner 7 (ComputeCellVolumes), so filled_volume is the part with surface distance below 0 and solid distance
//   above 0, air_volume the part with both above 0 and open_volume the part with solid distance above 0. The cell is
//   kLiquid when the distance at its centre is below 0 and filled_volume is above 0; else kSolid when open_volume is 0;
//   else kAir. A cell whose centre distance is below 0 that a thin solid leaves with liquid on two sides is
//   kCellSplitBySolid (CheckCellSplitBySolid). Pass 2 writes the FacePieceGeometry of each face place of the range's
//   blocks, in ascending face place. A face place with no face piece gets the default value. For a face piece:
//   open_area and air_open_area are clipped from its own four corners (ComputeFaceAreas), solid_volume_rate is (area -
//   open_area) times the solid normal velocity, and ends and the pressure distance follow the two cells across it. A
//   grid edge side holds no cell and is read as air. Both passes are loops of per-item functions. Ends of
//   a face piece: kNoLiquid when neither cell is kLiquid. Else kLiquidToSolid when open_area is 0 or the other cell is
//   kSolid: liquid_share 1, pressure_distance 0. Else kLiquidToLiquid when both are kLiquid: liquid_share 1,
//   pressure_distance the centre distance. Else kLiquidToAir (an air cell or an open grid edge): liquid_share from
//   ComputeLiquidShare of the two centre distances, 1 at a grid edge, raised to at least kMinLiquidShare and counted in
//   lengthened_distance_count when raised; pressure_distance the share times the centre distance. The two centre
//   distances are the smoothed centre distances of the two cells' curvature records when both cells have one and both
//   stay on their sides (the liquid one below 0, the other at or above 0), else the present ones
//   (ComputeShareCentreDistances). Example: present -0.067 and 0.329 m with smoothed shifts -0.01 and +0.02 m give the
//   share 0.077 / 0.426 = 0.181, not 0.067 / 0.396 = 0.169. A piece with no
//   liquid end keeps liquid_share 1 and pressure_distance 0.
//   With has_viscous_ingredient, passes 3 and 4 follow (step 3b). Pass 3 writes the CellEighthGeometry of each cell
//   place of the range, in ascending cell place: the 8 filled volumes of the cell's eighths (ComputeCellEighthVolumes),
//   which add up to filled_volume within round-off, the area of the solid surface that liquid touches and its centre
//   (ComputeLiquidCoveredSolid, in world metres: the cell's corner 0 position plus the offset). A place with no active
//   cell gets the default value; a cell with no covered solid has area 0 and its own centre. Pass 4 writes the
//   FacePieceCentre of each face place of the range's blocks, in ascending face place: the world centre of the part of
//   the piece that is open and in liquid (ComputeLiquidCoveredOpenCentre), the piece's own centre when that part is
//   empty; a place with no face piece gets the default value. Neither pass clips again: both read the corner distances
//   the clip passes read.
//   When surface_tension_max is above 0, pass 5 follows, the third that runs without a viscous ingredient and the
//   fifth with one (steps 6 and 7): for each surface cell, in ascending cell place, surface_curvature is
//   ComputeSurfaceCurvature of the smoothed centre distance of its curvature record and the 18 distances of its
//   curvature points at the cell's own width (distance_to_surface.around_surface_cells), positive where the liquid
//   bulges out; the step limit of the cell is ComputeSurfaceTensionStepLimit(0, lightest_density, w,
//   surface_tension_max), and the snapshot's surface_tension_step_limit is the smallest over the surface cells, not
//   over all cells. A kAir cell that has a record of curvature points (every air cell that touches liquid) gets its
//   surface_curvature the same way, so that the pressure stage reads the curvature at the crossing of a liquid-to-air
//   connection from both ends, when the gradient of its distance field (ComputeCurvaturePointGradientLength, from the 6
//   face points) is at least kMinAirGradientLength long; it has no step limit. A shorter gradient (no direction, or
//   curvature points that straddle two surfaces) is no failure for an air cell: the cell has no curvature,
//   surface_curvature 0 and has_surface_curvature false, "none". has_surface_curvature is true for a surface cell and
//   for an air cell that took a curvature, false for every other cell. Every cell without one has surface_curvature 0.
//   With surface_tension_max 0 no curvature is computed, every surface_curvature is 0 and the limit is +infinity; a
//   call with no surface cell has the limit +infinity too.
// Units: m, m2, m3, s, N/m, as the fields of CellGeometry and FacePieceGeometry say.
// Order: pass 1 (ascending cell place), pass 2 (ascending face place), pass 3 (ascending cell place), pass 4
//   (ascending face place), then pass 5 (ascending cell place). The failure reported is the first of that order.
// Processors: on the CPU one loop for each pass stops at the first failure. On the GPU one GPU function runs each pass
//   (pressure/liquid_surface_gpu.h), with one thread for each cell place of the range or each face place of its
//   blocks, and the call reads the failure after passes 1 and 2, after passes 3 and 4 and after pass 5. The failure is
//   the one with the smallest failure key, which is the CPU's first failure: the key is the pass, then the place.
//   lengthened_distance_count is an integer sum (a block sum, then one atomic add for each block) and the step limit
//   an exact minimum (a block minimum, then one atomic minimum for each block), so both are the CPU's bits whatever the
//   order of the threads. Every array is the CPU's to the bit, unless a value is NaN, which fails its item. The call
//   allocates GPU memory of its own, one state of 56 bytes, and frees it before it returns.
// Example: 4 x 4 x 4 cells of 0.1 m, liquid below z = 0.2 m, no solid: the 32 cells below are kLiquid with
//   filled_volume 0.001 m3, the 32 above kAir; each of the 16 face pieces between the layers is kLiquidToAir: the
//   centre distances -0.05 m and 0.05 m give liquid_share 0.5 and pressure_distance 0.5 x 0.1 m = 0.05 m.
// Requires: `buffers` was built for at least as many blocks as the grid has, and the grid, the buffers, the distances
//   and the solids are on one processor, which can run (CheckCallIsOnOneProcessor); on the GPU the records of
//   distance_to_surface.around_surface_cells are in GPU memory, so the buffers are in the one-piece layout. The grid
//   and the arrays are not changed during the call. distance_to_surface was made by ComputeDistanceToSurface with
//   material_index kAllLiquidMaterials and, when surface_tension_max is above 0, with a surface tension above 0 (it
//   records both).
// Fails: kBadInput          step_try is 0; a time, duration, surface tension or density out of range; a null grid,
//                           distance array or solid array; distances of a one-material field (material_index is not
//                           kAllLiquidMaterials); a surface tension above 0 with distances made without curvature
//                           points; has_viscous_ingredient with buffers built without the viscous arrays (cell
//                           eighths and face piece centres) or too small for the grid's places; a range outside the
//                           grid or empty on a grid with blocks; a face piece that is kOutsidePiece, which a whole grid
//                           has none of
//        kWrongGridVersion  the distances or the solids are bound to another grid version or block count, or the grid
//                           has more blocks than the buffers were built for
//        kNotFinite         a corner distance of a cell or face piece, a centre distance or a solid normal velocity is
//                           not finite, or a curvature point's distance is not finite; cell_index (a cell) or
//                           face_piece_index (a face piece) is the item
//        kSurfaceDirectionUnclear  the gradient at a surface cell is shorter than kMinSurfaceGradient: the distance
//                           is flat around the cell; cell_index is the cell place. An air cell never fails with it:
//                           a gradient shorter than kMinAirGradientLength leaves the air cell with no curvature
//        kStepTooLongForSurfaceTension  step_duration is above the smallest step limit; magnitude is step_duration
//                           (s) and limit the step limit (s); no cell is named
//        kCellSplitBySolid  a cell as above; cell_index is the cell place
//        kRunOnCallFailed   the grid, the buffers and the arrays are not on one processor, that processor cannot
//                           run (CheckCallIsOnOneProcessor), or a GPU call failed
//        kOutOfMemory       the GPU could not provide the call's state (magnitude: the bytes asked)
//        kInternalFault     an item of a block the grid does not have, a corner of an active cell that has no place, a
//                           face piece without its four corners, or a surface cell that has no record in
//                           distance_to_surface.around_surface_cells although the distances hold curvature points
//                           of the all-liquids field, which no call gives (ComputeDistanceToSurface writes a record
//                           for every liquid cell that touches air or the grid edge across any part of a side, and for
//                           every air cell that touches liquid), or
//                           a failure key that no item holds, which no call gives; cell_index is the cell place
//        A check that fails changes nothing: the buffers and the geometry mark are as before. The geometry mark of the
//        buffers is set to 0 just before the first write and to inputs.step_try on success, so after a failure that
//        starts writing no snapshot of these buffers is valid. The arrays written so far have unspecified values.
//        Nothing is returned on failure.
// Read: docs/method-paper/fluidity-method.typ <sec-liquid-surface>, <proc-find-liquid-surface>
std::expected<GeometrySnapshot, PressureFailure>
FindLiquidSurface(const LiquidSurfaceInputs& inputs, PressureBuffers& buffers);

}  // namespace fluidity::pressure
