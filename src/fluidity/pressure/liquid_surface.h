// The distance to the liquid surface, from the particles of the liquid materials, and the solid geometry the solids
// module gives the pressure stages.
//
// Purpose: give the stages that find the liquid surface one array of the distance to the surface at every corner
//   place and cell centre, and the distances at the curvature points of the cells that touch air.
//
// Idea: the distance to the surface at a point is the smallest of |point - particle position| - radius over the nearby
//   particles of the liquid materials, capped at +2 widths of the size level of the block that stores the point (the
//   steps are in pressure/distance_to_surface_steps.h). Every liquid cell holds particles, so the distance comes from
//   particles everywhere. A particle counts as a ball of radius particle_radius_in_cell_widths times the width of its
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
//   which fails its item: a minimum of exact differences, one product for each radius and math::Length of an offset,
//   compiled without fused multiply-add.
//
// Words:
//   all-liquids field   the distances computed from the particles of every counted liquid material together
//   one-material field  the distances computed from the particles of one liquid material only, in its own buffer
//   curvature cell      a cell that gets the distances at its curvature points (pressure/distance_to_surface_steps.h)
// Owns:    kAllLiquidMaterials, SurfaceDistances, SurfaceDistanceInputs, ComputeDistanceToSurface,
//          CheckCallIsOnOneProcessor, SolidCoverage
// Uses:    CPU-only guard (base/cpu_only.h), Buffer (base/buffer.h), RunOn (base/run_on.h), StaggeredGrid,
//          CellBlockRange, GridVersion, CornerValues, FaceValues (grid/staggered_grid.h, grid/grid_ids.h,
//          grid/grid_values.h), ParticlesTry (particles/particles_try.h), DistancesAtCurvaturePoints
//          (pressure/surface_tension.h), PressureBuffers (pressure/pressure_buffers.h), PressureFailure
//          (pressure/pressure_error.h)
// Implementation uses: the steps of pressure/distance_to_surface_steps.h, its GPU half
//          (pressure/distance_to_surface_gpu.h), BuildGroupsByDestination (base/stable_order.h), ToPressureArrays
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
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/surface_tension.h"

namespace fluidity::pressure {

// The value of SurfaceDistanceInputs::material_index that asks for the all-liquids field.
inline constexpr std::uint32_t kAllLiquidMaterials = 0xFFFFFFFFU;

// The distances ComputeDistanceToSurface wrote, and the grid they were written for. The arrays are buffers of
// PressureBuffers and stay valid as long as those buffers are not written again.
struct SurfaceDistances {
  // m, distance_to_surface at every lattice place (125 per block) of every block of the grid the call was given, from
  // grid::ComputeCornerPosition: every place of one point holds the same value. Indexed by corner place index.
  const Buffer<double>* at_corners = nullptr;
  // m, distance_to_surface at the centre of every cell place (64 per block) of the range, active or not. Indexed by
  // cell place index of the whole grid.
  const Buffer<double>* at_centers = nullptr;
  // One entry per curvature cell, sorted by cell_index. Empty when surface_tension_max is 0.
  std::span<const DistancesAtCurvaturePoints> around_surface_cells;
  grid::GridVersion grid_version{};  // The version of the grid the arrays were written for.
  // The block count of that grid: the places [0, block_count x places per block) hold values.
  std::uint32_t block_count = 0;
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
  // that liquid only, in its own buffer, kept for FindMaterialBoundaries.
  std::uint32_t material_index = kAllLiquidMaterials;
  // No unit, above 0 and finite. A particle counts as a ball of radius particle_radius_in_cell_widths x the width of
  // the particle's own size level, one product, so both processors get the same bits. The step passes
  // StepSettings::particle_radius_in_cell_widths (0.5).
  double particle_radius_in_cell_widths = 0.5;
  // N/m, the largest surface tension over the ingredients, finite and not negative. 0 skips around_surface_cells.
  double surface_tension_max = 0;
};

// Computes the distance to the liquid surface at every corner place and cell centre, and the distances at the curvature
// points of the cells that touch air, from the particles of the counted materials.
//
// Method: the checks in transfer's order, then three passes (pressure/distance_to_surface_steps.h). Pass 1 writes the
//   corner places, pass 2 the cell places of the range, pass 3 the curvature cells in ascending cell place, each with
//   its 18 curvature points in the order of ToCurvaturePointOffset. kAllLiquidMaterials writes
//   corner_distance_to_liquid, centre_distance and, when surface_tension_max is above 0, the curvature cells of every
//   liquid cell that touches air or the grid edge across any part of a side. A material index writes the buffers of
//   that material only (the one_material_corner_distances and one_material_centre_distances entry numbered by the
//   material's rank among the counted materials) and, when surface_tension_max is above 0, the curvature cells of every
//   cell whose centre distance is below 2 cell widths in size.
// Units: m for every distance, N/m for surface_tension_max.
// Order: ascending corner place, ascending cell place, then ascending cell place and curvature point. The failure
//   reported is the first of that order, which is the one with the smallest failure key.
// Requires: `buffers` was built for at least as many blocks as the grid has; `inputs.grid`, `buffers` and the particles
//   are on one processor, which can run (CheckCallIsOnOneProcessor). The grid and its particles are not changed during
//   the call.
// Processors: on the CPU one loop for each pass stops at the first failure. On the GPU one thread runs each item of a
//   pass, the curvature cells are compacted in cell order with BuildGroupsByDestination and the order buffers of
//   `buffers`, and the failure is the one with the smallest failure key. Both give the same distances to the bit,
//   unless a value is NaN, and the same failure, since the smallest key is the CPU's first failure. On the GPU the
//   passes after a failing pass 1 or 2 do not run, and the field written so far has unspecified values; the call
//   allocates GPU memory of its own for the arrays of the read materials and the one-entry state, and
//   frees it before it returns; the cell lists of the grouping are arrays of `buffers`.
// Checks, in this order: the mask (length particles_try->material_count(), entries 0 or 1); the material index (a
//   counted material, with at least one one-material buffer per counted material); the range (inside the grid and not
//   empty while the grid has blocks), the radius and the surface tension; the block count of the buffers; the
//   processors; BuildFieldsToRead of each counted material; particles::CheckGrouping(*particles_try, *grid,
//   particles::GroupingSettings{}); then the size level of every read particle, before any pass (on the GPU the
//   first bad particle in material order, then particle order, is found by an atomic minimum of its key, so the
//   failure and its magnitude are the CPU's). A ParticlesFailure is mapped in failure_mapping.h.
// Fails: kBadInput          a mask whose length is not the material count or that holds a value other than 0 and 1; a
//                           material index that is not counted, which includes any material index with an all-zero
//                           mask; more counted materials than one-material buffers (max_boundary_materials), for a
//                           material index; a range outside the grid or empty on a grid with blocks; a radius that is
//                           not finite and above 0; a surface tension that is not finite or is negative; a read
//                           particle whose size level is not below grid::kMaxSizeLevels
//        kWrongGridVersion  the grid has more blocks than the buffers were built for
//        kParticlesNotGrouped  a particle moved since the grouping, or the grouping is not of this grid (CheckGrouping)
//        kNotFinite         a distance or a position is not finite; cell_index is the cell place of a pass 2 or pass 3
//                           failure, and magnitude is the corner place of a pass 1 failure
//        kRunOnCallFailed   the grid, the buffers and a read material's arrays are not on one processor, that
//                           processor cannot run (CheckCallIsOnOneProcessor), or a GPU call failed
//        kOutOfMemory       the GPU could not provide the call's own memory (magnitude: the bytes asked)
//        kInternalFault     an item of a block the grid does not have, which no call gives (magnitude as for
//                           kNotFinite), more curvature cells than records, which no call gives, a failure key that
//                           no item holds or that cannot be ordered, a particles failure that no input causes (mapped),
//                           or order buffers missing or too small for the cells of the range on the GPU
//        A check that fails changes nothing: the buffers and the geometry mark are as before. Once the passes start, a
//        failure leaves the field written so far with unspecified values: the field named by material_index (the
//        all-liquids field for kAllLiquidMaterials) and, when the curvature cells are written, the buffer of
//        curvature_point_distances. The geometry mark of the buffers is set to 0 just before the first write of the
//        all-liquids field or of the curvature cells, so a snapshot of those buffers is not valid after a failure; a
//        one-material call that writes no curvature cell leaves the mark as it was. Nothing is returned on failure.
// Read: docs/method-paper/fluidity-method.typ <sec-liquid-surface>
std::expected<SurfaceDistances, PressureFailure>
ComputeDistanceToSurface(const SurfaceDistanceInputs& inputs, PressureBuffers& buffers);

// Checks that the grid, the buffers and the arrays of a read material are all on one processor, and that this processor
// can run: the check ComputeDistanceToSurface makes before it reads any array.
// Fails: kRunOnCallFailed  the three are not on one processor, or CheckCanRunOn failed for it (a GPU without a usable
//                          GPU, or in a build without GPU code)
std::expected<void, PressureFailure>
CheckCallIsOnOneProcessor(RunOn grid_run_on, RunOn buffers_run_on, RunOn particle_arrays_run_on);

// What the solids module gives the pressure stages for one try. The only source of solid geometry.
struct SolidCoverage {
  // Over every active cell, also where there is no liquid (gas reads it).
  const grid::CornerValues<double>* distance_to_solid = nullptr;  // m, positive outside every solid.
  const grid::FaceValues<double>* solid_normal_velocity = nullptr;  // m/s along +axis, mean over the blocked part.
};

}  // namespace fluidity::pressure
