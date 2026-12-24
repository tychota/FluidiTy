#include "fluidity/viscosity/testing/viscosity_scenes.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <limits>
#include <memory>
#include <numbers>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "fluidity/base/axis.h"
#include "fluidity/base/mat3.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/contact_error.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/cell_corners.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/pressure/failure_mapping.h"
#include "fluidity/pressure/geometry_snapshot.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/liquid_surface.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/testing/held_values.h"
#include "fluidity/pressure/testing/pressure_scenes.h"
#include "fluidity/pressure/testing/sealed_gas_box_scene.h"
#include "fluidity/pressure/testing/snow_layer_scene.h"
#include "fluidity/pressure/viscosity_geometry.h"
#include "fluidity/viscosity/deformation_rate.h"
#include "fluidity/viscosity/viscous_solid_types.h"

namespace fluidity::viscosity::testing {
namespace {

// A solid that stays where it is: no linear and no angular velocity.
constexpr contact::SolidMotion kNoMotion = {};

constexpr double kInfinity = std::numeric_limits<double>::infinity();
constexpr double kBaseThickness = 0.25;  // m, the shear channel's base box.
// m, how far inside a driven plate box the shear channel's liquid ends: past the cells that the plate crosses.
constexpr double kDrivenPlateLiquidDepth = 0.125;
constexpr double kWholeCellTolerance = 1e-9;  // Cell widths: how far a length may be from a whole number of cells.

using SceneResult = std::expected<std::unique_ptr<ViscousScene>, pressure::PressureFailure>;

std::unexpected<pressure::PressureFailure> BuildBadInput() {
  return std::unexpected(pressure::PressureFailure{.error = pressure::PressureError::kBadInput});
}

// What pressure's builder reads as the context of both solid functions: the solids, for the distance, and the given
// velocity of the faces the scene sets, for the solid normal velocity.
struct SolidFunctionsContext {
  std::span<const contact::Solid> solids;
  double smallest_cell_width = 0;  // m.
  pressure::SolidNormalVelocityFunction given_velocity = nullptr;  // Null: every solid at rest.
  const void* given_velocity_context = nullptr;
  // A material that the geometry treats as solid but the list of solids does not hold (a springy layer): its signed
  // distance, negative inside. Null: none.
  pressure::SurfaceDistanceFunction material_distance = nullptr;
  const void* material_context = nullptr;
};

// The distance to the solids written into the geometry: the smallest ComputeDistanceToSolid over every solid at its
// start pose (the domain box counts its closed sides only), snapped to 0 within the plane tolerance.
double ComputeSceneSolidDistance(Vec3 position, const void* context) {
  const SolidFunctionsContext& functions = *static_cast<const SolidFunctionsContext*>(context);
  double nearest_distance = kInfinity;
  for (const contact::Solid& solid : functions.solids) {
    const double distance = contact::ComputeDistanceToSolid(solid, solid.pose_at_step_start, position).distance;
    nearest_distance = std::min(nearest_distance, distance);
  }
  if (functions.material_distance != nullptr) {
    nearest_distance = std::min(nearest_distance, functions.material_distance(position, functions.material_context));
  }
  return SnapSolidDistance(nearest_distance, functions.smallest_cell_width);
}

// The solid velocity along +axis at a face: the scene's given velocity there, or 0.
double ComputeSceneSolidVelocity(Vec3 face_position, Axis axis, const void* context) {
  const SolidFunctionsContext& functions = *static_cast<const SolidFunctionsContext*>(context);
  if (functions.given_velocity == nullptr) {
    return 0.0;
  }
  return functions.given_velocity(face_position, axis, functions.given_velocity_context);
}

// The distance to the liquid surface of a scene whose liquid fills the grid: below 0 everywhere.
double ComputeDistanceInsideLiquid(Vec3 /*position*/, const void* /*context*/) {
  return -1.0;
}

// z - height: the surface of liquid that fills the grid up to the z coordinate (m) behind `context`.
double ComputeDistanceBelowHeight(Vec3 position, const void* context) {
  return position.z - *static_cast<const double*>(context);
}

// The cube of liquid [low, high]^3 (m, lattice values).
struct LiquidCube {
  double low = 0;
  double high = 0;
};

// Negative inside the cube, 0 on its faces: the largest of the distances beyond each face, written as a difference of
// a coordinate and a lattice value, so a position on a face gives exactly 0.
double ComputeDistanceToLiquidCube(Vec3 position, const void* context) {
  const LiquidCube& cube = *static_cast<const LiquidCube*>(context);
  const double along_x = std::max(cube.low - position.x, position.x - cube.high);
  const double along_y = std::max(cube.low - position.y, position.y - cube.high);
  const double along_z = std::max(cube.low - position.z, position.z - cube.high);
  return std::max({along_x, along_y, along_z});
}

// The block of liquid [low, high] in x and y and [low_height, high] in z (m, lattice values).
struct LiquidBlock {
  double low = 0;
  double low_height = 0;
  double high = 0;
};

// As ComputeDistanceToLiquidCube, for a block whose bottom plane is `low_height`.
double ComputeDistanceToLiquidBlock(Vec3 position, const void* context) {
  const LiquidBlock& block = *static_cast<const LiquidBlock*>(context);
  const double along_x = std::max(block.low - position.x, position.x - block.high);
  const double along_y = std::max(block.low - position.y, position.y - block.high);
  const double along_z = std::max(block.low_height - position.z, position.z - block.high);
  return std::max({along_x, along_y, along_z});
}

// The given velocity of a shear channel's X faces: `profile` at the height of a face at either x end; at any other X
// face that reaches above `plate_bottom_height`, the plate's speed (the part of the face that a driven box covers moves
// with it); 0 elsewhere.
struct ShearEnds {
  const std::function<double(double)>* profile = nullptr;
  double low_end_x = 0;  // m.
  double high_end_x = 0;  // m.
  double tolerance = 0;  // m, half a cell width: how far a face centre is from its plane, and half a face's height.
  double plate_bottom_height = std::numeric_limits<double>::infinity();  // m; infinity: no driven box.
  double plate_speed = 0;  // m/s along +x.
};

double ComputeShearEndVelocity(Vec3 face_position, Axis axis, const void* context) {
  const ShearEnds& ends = *static_cast<const ShearEnds*>(context);
  if (axis != Axis::kX) {
    return 0.0;
  }
  const bool has_profile = ends.profile != nullptr && static_cast<bool>(*ends.profile);
  const bool is_at_end = std::abs(face_position.x - ends.low_end_x) <= ends.tolerance
      || std::abs(face_position.x - ends.high_end_x) <= ends.tolerance;
  if (is_at_end) {
    return has_profile ? (*ends.profile)(face_position.z) : 0.0;
  }
  const bool is_covered_by_plate = face_position.z + ends.tolerance > ends.plate_bottom_height;
  return is_covered_by_plate ? ends.plate_speed : 0.0;
}

// The given velocity of the planar extension's box sides: the normal component of u = (x - 0.5, 0, 0.5 - z) on a face
// on a side of the box, 0 on every other face.
struct ExtensionBox {
  Vec3 high_corner{};  // m; the low corner is the origin.
  double tolerance = 0;  // m.
};

double ComputeExtensionVelocity(Vec3 face_position, Axis axis, const void* context) {
  const ExtensionBox& box = *static_cast<const ExtensionBox*>(context);
  const auto is_on_side = [&box](double coordinate, double high_coordinate) {
    return std::abs(coordinate) <= box.tolerance || std::abs(coordinate - high_coordinate) <= box.tolerance;
  };
  if (axis == Axis::kX && is_on_side(face_position.x, box.high_corner.x)) {
    return face_position.x - 0.5;
  }
  if (axis == Axis::kZ && is_on_side(face_position.z, box.high_corner.z)) {
    return 0.5 - face_position.z;
  }
  return 0.0;
}

// The given velocity of the stretched layer's x ends: u_x = rate x on an X face at x 0 or at `high_end_x`, 0 elsewhere.
struct StretchEnds {
  double rate = 0;  // 1/s.
  double high_end_x = 0;  // m.
  double tolerance = 0;  // m.
};

double ComputeStretchEndVelocity(Vec3 face_position, Axis axis, const void* context) {
  const StretchEnds& ends = *static_cast<const StretchEnds*>(context);
  if (axis != Axis::kX) {
    return 0.0;
  }
  const bool is_at_end =
      std::abs(face_position.x) <= ends.tolerance || std::abs(face_position.x - ends.high_end_x) <= ends.tolerance;
  return is_at_end ? ends.rate * face_position.x : 0.0;
}

// Everything the one assembly needs: the grid, the solids and what the liquid is.
struct SceneParts {
  grid::TestGrid test_grid;
  std::vector<contact::Solid> solids;
  std::vector<double> solid_slip_length;
  std::vector<pressure::FreeSolidInertia> free_solids;
  pressure::SurfaceDistanceFunction distance_to_surface = nullptr;
  const void* surface_context = nullptr;
  pressure::SolidNormalVelocityFunction given_velocity = nullptr;  // Null: every solid at rest.
  const void* given_velocity_context = nullptr;
  // A material solid to the geometry that is not in `solids`: see SolidFunctionsContext. Null: none.
  pressure::SurfaceDistanceFunction material_distance = nullptr;
  const void* material_context = nullptr;
  double density = 0;  // kg/m3.
  // Pa s, asked at the centre of each cell with filled_volume > 0: kLiquid cells and kAir surface cells that hold
  // liquid.
  std::function<double(Vec3 cell_centre)> viscosity_at;
  double step_duration = 0;  // s.
  double gravity = 0;  // m/s2.
  // The room of the buffers for blocking-material faces and sealed gas blobs: 0 for a scene with none.
  std::uint32_t max_blocking_material_faces = 0;
  std::uint32_t max_sealed_gas_blobs = 0;
  // The room of the buffers for the pushes of the free solids on the cells.
  std::uint32_t max_free_solid_pushes = 128;
  // Called after the viscosity is read and before the equations are built, to fill what the scene gives the equations
  // beyond the arrays every scene has: faces, blobs, pushes, velocities. Empty: nothing more.
  std::function<std::expected<void, pressure::PressureFailure>(ViscousScene&)> prepare_equation_inputs = nullptr;
};

// The buffer limits of a scene: its blocks, its size levels, and the viscous arrays.
pressure::BufferSizes BuildViscousBufferSizes(
    const grid::StaggeredGrid& staggered_grid,
    std::uint8_t size_level_count,
    const SceneParts& parts
) {
  const std::uint32_t block_count = staggered_grid.counts().cell_blocks;
  return {
      .max_cells = block_count * 64,
      .max_face_pieces = block_count * 240,
      .max_corners = block_count * 125,
      .max_air_pockets = 8,
      .max_free_solids = 3,
      .max_free_solid_pushes = parts.max_free_solid_pushes,
      .has_viscous_ingredient = true,
      .size_level_count = size_level_count,
      .max_blocking_material_faces = parts.max_blocking_material_faces,
      .max_sealed_gas_blobs = parts.max_sealed_gas_blobs,
  };
}

// The one assembly of every scene, as pressure's BuildEquationSceneFromFunctions assembles an equation scene but
// with viscous buffers. Steps: 1 check the step and the solids  2 the distance fields  3 the buffers, the geometry and
// the arrays  4 fill the density, the velocity before pressure and the free solids  5 read the viscosity of each cell
// 6 build the equations. It is written out here, not reused from pressure, because it sets has_viscous_ingredient
// and sizes the viscous buffers, which pressure's CouplingRoom cannot carry.
SceneResult BuildAssembledScene(SceneParts parts) {
  // Step 1.
  if (!(parts.step_duration > 0.0) || !std::isfinite(parts.step_duration)) {
    return BuildBadInput();
  }
  for (const contact::Solid& solid : parts.solids) {
    if (contact::CheckSolid(solid, parts.step_duration) != contact::ContactError::kNone) {
      return BuildBadInput();
    }
  }
  const grid::GridTables tables = parts.test_grid.grid.tables(RunOn::kCpu);
  const std::uint8_t size_level_count = tables.frame.size_level_count;
  const double smallest_cell_width =
      grid::ComputeCellWidth(tables.frame, static_cast<grid::SizeLevel>(size_level_count - 1));
  const std::size_t face_place_count = std::size_t{tables.block_count} * grid::kFacePlacesPerBlock;
  const std::size_t cell_place_count = std::size_t{tables.block_count} * grid::kCellPlacesPerBlock;

  // Step 2.
  auto scene = std::make_unique<ViscousScene>();
  scene->solids = std::move(parts.solids);
  scene->solid_slip_length = std::move(parts.solid_slip_length);
  scene->step_duration = parts.step_duration;
  scene->gravity = parts.gravity;
  scene->smallest_cell_width = smallest_cell_width;
  const SolidFunctionsContext solid_functions = {
      .solids = scene->solids,
      .smallest_cell_width = smallest_cell_width,
      .given_velocity = parts.given_velocity,
      .given_velocity_context = parts.given_velocity_context,
      .material_distance = parts.material_distance,
      .material_context = parts.material_context,
  };
  auto pressure_scene_owner = std::make_unique<pressure::EquationScene>(std::move(parts.test_grid));
  scene->pressure_scene = std::move(pressure_scene_owner);
  pressure::EquationScene& pressure_scene = *scene->pressure_scene;
  const grid::StaggeredGrid& staggered_grid = pressure_scene.test_grid.grid;
  auto surface =
      pressure::BuildSurfaceFromFunction(staggered_grid, parts.distance_to_surface, parts.surface_context, 0.0);
  if (!surface.has_value()) {
    return std::unexpected(pressure::ToPressureFailure(surface.error()));
  }
  pressure_scene.surface = std::move(*surface);
  auto solid = pressure::BuildSolidFromFunction(
      staggered_grid,
      ComputeSceneSolidDistance,
      ComputeSceneSolidVelocity,
      &solid_functions
  );
  if (!solid.has_value()) {
    return std::unexpected(pressure::ToPressureFailure(solid.error()));
  }
  pressure_scene.solid = std::move(*solid);

  // Step 3: the buffers carry the cell eighths and face piece centres that viscosity reads, which pressure's own
  // builder of this scene (BuildEquationSceneFromFunctions) does not ask for.
  std::expected<pressure::PressureBuffersHeld, pressure::PressureFailure> held =
      pressure::BuildHeldPressureBuffers(BuildViscousBufferSizes(staggered_grid, size_level_count, parts), RunOn::kCpu);
  if (!held.has_value()) {
    return std::unexpected(held.error());
  }
  pressure_scene.held = std::move(*held);
  const pressure::LiquidSurfaceInputs surface_inputs = {
      .grid = &staggered_grid,
      .blocks = staggered_grid.all_blocks(),
      .distance_to_surface = pressure_scene.surface.distances(),
      .solids = pressure_scene.solid.coverage(),
      .step_start_time = 0.0,
      .step_duration = scene->step_duration,
      .has_viscous_ingredient = true,
      .step_try = pressure::kEquationStepTry,
  };
  const std::expected<pressure::GeometrySnapshot, pressure::PressureFailure> geometry =
      pressure::FindLiquidSurface(surface_inputs, *pressure_scene.held.buffers);
  if (!geometry.has_value()) {
    return std::unexpected(geometry.error());
  }
  pressure_scene.geometry = *geometry;
  auto arrays = pressure::BuildEquationSceneArrays(staggered_grid);
  if (!arrays.has_value()) {
    return std::unexpected(pressure::ToPressureFailure(arrays.error()));
  }
  pressure_scene.arrays = std::move(*arrays);

  // Step 4: the velocity before pressure is 0 except at a given face, where it equals the solid normal velocity.
  for (std::size_t place = 0; place < face_place_count; ++place) {
    const grid::FacePlaceIndex face{static_cast<std::uint32_t>(place)};
    if (tables.face_piece_kinds[place] != grid::FacePieceKind::kNotAPiece) {
      pressure_scene.arrays.velocity_before_pressure.data()[place] =
          ComputeSceneSolidVelocity(grid::ComputeFacePosition(tables, face), grid::ToAxis(face), &solid_functions);
    }
  }
  for (std::size_t place = 0; place < cell_place_count; ++place) {
    pressure_scene.arrays.mixture_density.data()[place] = parts.density;
  }
  pressure_scene.arrays.lightest_density = parts.density;
  pressure_scene.arrays.free_solids = std::move(parts.free_solids);

  // Step 5.
  scene->cell_viscosity.assign(cell_place_count, 0.0);
  for (std::size_t place = 0; place < cell_place_count; ++place) {
    const grid::CellPlaceIndex cell{static_cast<std::uint32_t>(place)};
    if (grid::ComputeIsActiveCellPlace(tables, cell)
        && pressure_scene.geometry.cells->data()[place].filled_volume > 0) {
      scene->cell_viscosity[place] = parts.viscosity_at(grid::ComputeCellCenter(tables, cell));
    }
  }

  // Step 6.
  if (parts.prepare_equation_inputs) {
    const std::expected<void, pressure::PressureFailure> prepared = parts.prepare_equation_inputs(*scene);
    if (!prepared.has_value()) {
      return std::unexpected(prepared.error());
    }
  }
  pressure::EquationInputs inputs = pressure_scene.inputs();
  inputs.blocking_material_faces = std::span<const pressure::BlockingMaterialFace>(scene->blocking_faces);
  if (scene->sealed_gas_blob_of_cell.has_value() && scene->gas_pressure_above_background.has_value()) {
    inputs.sealed_gas_blobs = std::span<const pressure::SealedGasBlob>(scene->sealed_gas_blobs);
    inputs.sealed_gas_blob_of_cell = &scene->sealed_gas_blob_of_cell->values;
    inputs.gas_pressure_above_background = &scene->gas_pressure_above_background->values;
  }
  inputs.free_solid_motion_before_pressure = std::span<const double>(scene->free_solid_motion_before_pressure);
  const std::expected<pressure::PressureEquations, pressure::PressureFailure> equations =
      pressure::BuildPressureEquations(inputs, *pressure_scene.held.buffers);
  if (!equations.has_value()) {
    return std::unexpected(equations.error());
  }
  scene->equations = *equations;
  return scene;
}

// Counts of cells at the small size on each axis.
struct GridCells {
  int x = 0;
  int y = 0;
  int z = 0;
};

// A grid builder's result with the failure mapped to a pressure failure.
std::expected<grid::TestGrid, pressure::PressureFailure> ToPressureResult(
    std::expected<grid::TestGrid, grid::GridFailure> built
) {
  if (!built.has_value()) {
    return std::unexpected(pressure::ToPressureFailure(built.error()));
  }
  return std::move(*built);
}

// Builds the grid of a layout. kSameSize: `cells` cells of `small_width` m from the origin. kSizeChange: cells of
// 2 `small_width` m, half as many on each axis (each count even), the big cells whose centre lies in `split_box`
// replaced by their 8 small cells.
std::expected<grid::TestGrid, pressure::PressureFailure>
BuildLayoutGrid(SceneLayout layout, double small_width, GridCells cells, contact::DomainBox split_box) {
  if (layout == SceneLayout::kSameSize) {
    return ToPressureResult(
        pressure::BuildBoxGrid(RunOn::kCpu, {}, small_width, {.x = cells.x, .y = cells.y, .z = cells.z})
    );
  }
  const bool is_every_count_even = cells.x % 2 == 0 && cells.y % 2 == 0 && cells.z % 2 == 0;
  if (!is_every_count_even) {
    return BuildBadInput();
  }
  return ToPressureResult(
      pressure::BuildTwoLevelGrid(
          RunOn::kCpu,
          {},
          small_width,
          {.x = cells.x / 2, .y = cells.y / 2, .z = cells.z / 2},
          split_box
      )
  );
}

// The far corner of a box of `cells` cells of `small_width` m from the origin: the product the grid's corners use.
Vec3 ToBoxCorner(GridCells cells, double small_width) {
  return {
      .x = static_cast<double>(cells.x) * small_width,
      .y = static_cast<double>(cells.y) * small_width,
      .z = static_cast<double>(cells.z) * small_width,
  };
}

// A size change puts the change on a cell plane of both sizes only when n is a multiple of 4.
bool IsSizeChangeAllowed(SceneLayout layout, int n) {
  return layout == SceneLayout::kSameSize || n % 4 == 0;
}

contact::Solid BuildDomainSolid(Vec3 high_corner, contact::ClosedSides closed) {
  return contact::ToSolid(contact::DomainBox{.low_corner = {}, .high_corner = high_corner, .closed = closed}, 1);
}

constexpr contact::ClosedSides kAllSidesClosed = {
    .left = true,
    .right = true,
    .front = true,
    .back = true,
    .bottom = true,
    .top = true,
};

// The number of whole cells of `cell_width` in `length`, or -1 when `length` is not a whole number of them (within
// kWholeCellTolerance cell widths) or is not above 0.
int ComputeWholeCellCount(double length, double cell_width) {
  const double count = std::round(length / cell_width);
  const bool is_whole = count >= 1.0 && std::abs((count * cell_width) - length) <= kWholeCellTolerance * cell_width;
  return is_whole ? static_cast<int>(count) : -1;
}

// ---- The scene of the coupled terms ----

constexpr double kCoupledWidth = 0.1;  // m, every cell of the scene.
constexpr double kCoupledFaceArea = kCoupledWidth * kCoupledWidth;  // m2.
constexpr double kCoupledPlateHeight = 2.0 * kCoupledWidth;  // m, the plane of the free solid's surface.

std::unexpected<pressure::PressureFailure> BuildFailureAt(pressure::PressureError error) {
  return std::unexpected(pressure::PressureFailure{.error = error});
}

// The distance to the liquid surface of the coupled terms scene: the gas of cell 0, the box [0, 0.1]^3, is air (above
// 0) and everything else is liquid (below 0). Each side is a difference with a lattice value, so a position on a side
// gives exactly 0.
double ComputeDistanceToGasCell(Vec3 position, const void* /*context*/) {
  const double along_x = std::max(0.0 - position.x, position.x - kCoupledWidth);
  const double along_y = std::max(0.0 - position.y, position.y - kCoupledWidth);
  const double along_z = std::max(0.0 - position.z, position.z - kCoupledWidth);
  return -std::max({along_x, along_y, along_z});
}

// The motion of the free solid, the plate on top of the scene: the velocity of a point is V + Omega x (point - origin),
// which is what the faces it closes are given at.
struct CoupledSolidMotion {
  Vec3 origin{};  // m, the centre of mass.
  Vec3 velocity{};  // m/s, of the origin.
  Vec3 angular_velocity{};  // rad/s.
  double tolerance = 0;  // m.
};

// The solid's velocity along +axis at a face place on the plate (the plane z = 0.2 m), 0 at every other place.
double ComputeCoupledSolidVelocity(Vec3 face_position, Axis axis, const void* context) {
  const CoupledSolidMotion& solid = *static_cast<const CoupledSolidMotion*>(context);
  if (std::abs(face_position.z - kCoupledPlateHeight) > solid.tolerance) {
    return 0.0;
  }
  const Vec3 velocity = solid.velocity + math::Cross(solid.angular_velocity, face_position - solid.origin);
  if (axis == Axis::kX) {
    return velocity.x;
  }
  return axis == Axis::kY ? velocity.y : velocity.z;
}

// The face place of the face on `axis` whose high cell is `high_cell`, at size level 0.
grid::FacePlaceIndex FindCoupledFace(const grid::GridTables& tables, Axis axis, grid::CellCoord high_cell) {
  return grid::FindFacePlace(tables, grid::ToFacePieceId(axis, grid::SizeLevel{0}, high_cell));
}

grid::CellCoord ToCoupledCoord(int cell_number) {
  return {.x = cell_number % 2, .y = (cell_number / 2) % 2, .z = cell_number / 4};
}

// The place of the cell with number `cell_number` of the scene: x + 2 y + 4 z.
grid::CellPlaceIndex FindCoupledCell(const grid::GridTables& tables, int cell_number) {
  return grid::FindCellPlace(tables, grid::ToCellId(grid::SizeLevel{0}, ToCoupledCoord(cell_number)));
}

// The axis and the high cell (by number) of one liquid face of the scene.
struct CoupledLiquidFace {
  Axis axis = Axis::kX;
  int high_cell_number = 0;
};

// The liquid faces in the order of CoupledTermsSceneSettings::face_velocity_before: 0-1, 0-2, 0-4 (the blob's), 2-3,
// 1-5, 2-6, 3-7, 4-5, 4-6, 5-7, 6-7. The face between cells 1 and 3 is the near face, closed, and has no liquid
// velocity.
constexpr std::array<CoupledLiquidFace, 11> kCoupledLiquidFaces = {
    CoupledLiquidFace{.axis = Axis::kX, .high_cell_number = 1},
    CoupledLiquidFace{.axis = Axis::kY, .high_cell_number = 2},
    CoupledLiquidFace{.axis = Axis::kZ, .high_cell_number = 4},
    CoupledLiquidFace{.axis = Axis::kX, .high_cell_number = 3},
    CoupledLiquidFace{.axis = Axis::kZ, .high_cell_number = 5},
    CoupledLiquidFace{.axis = Axis::kZ, .high_cell_number = 6},
    CoupledLiquidFace{.axis = Axis::kZ, .high_cell_number = 7},
    CoupledLiquidFace{.axis = Axis::kX, .high_cell_number = 5},
    CoupledLiquidFace{.axis = Axis::kY, .high_cell_number = 6},
    CoupledLiquidFace{.axis = Axis::kY, .high_cell_number = 7},
    CoupledLiquidFace{.axis = Axis::kX, .high_cell_number = 7},
};

// Gives the equations of the coupled terms scene what no other scene gives them: the liquid velocities, the added
// volume rate of cell 5, the blocking-material face between cells 1 and 3 (and the geometry of its piece), the sealed
// gas blob in cell 0 and the free solid with the pushes of cells 4 to 7, the four cells under it.
std::expected<void, pressure::PressureFailure>
ApplyCoupledTermsInputs(ViscousScene& scene, const CoupledTermsSceneSettings& settings) {
  pressure::EquationScene& pressure_scene = *scene.pressure_scene;
  const grid::StaggeredGrid& staggered_grid = pressure_scene.test_grid.grid;
  const grid::GridTables tables = staggered_grid.tables(RunOn::kCpu);

  // Step 1: the liquid velocities before pressure.
  for (std::size_t index = 0; index < kCoupledLiquidFaces.size(); ++index) {
    const grid::FacePlaceIndex face = FindCoupledFace(
        tables,
        kCoupledLiquidFaces[index].axis,
        ToCoupledCoord(kCoupledLiquidFaces[index].high_cell_number)
    );
    if (face.value == grid::kNoIndex) {
      return BuildFailureAt(pressure::PressureError::kInternalFault);
    }
    pressure_scene.arrays.velocity_before_pressure.data()[face.value] = settings.face_velocity_before[index];
  }
  const grid::CellPlaceIndex cell_5 = FindCoupledCell(tables, 5);
  pressure_scene.arrays.added_volume_rate.data()[cell_5.value] = settings.added_volume_rate_of_cell_5;

  // Step 2: the blocking-material face between cells 1 and 3 (the y face whose high cell is cell 3). The face is fully
  // blocked: pressure's geometry cannot cut a face between two liquid cells to a share, so the piece is written here,
  // closed (open area 0), with the flow of the blocked part, A_k w_before, as the piece's solid volume rate. The
  // blocking face takes the same flow as its coverage volume rate, so that the balance of each end counts the blocked
  // part once: the piece adds A_k w_before and the face adds A_k w_before - coverage = 0 more. A piece with an open
  // part would make its cells crossed (fitted shear points), which the dense reference does not have. The twin keeps
  // the open piece that FindLiquidSurface made and has no blocking face.
  scene.blocking_faces.clear();
  if (settings.has_near_material_face) {
    const grid::FacePlaceIndex near_face = FindCoupledFace(tables, Axis::kY, ToCoupledCoord(3));
    if (near_face.value == grid::kNoIndex) {
      return BuildFailureAt(pressure::PressureError::kInternalFault);
    }
    const double blocked_flow = settings.near_face_blocked_area * settings.near_face_velocity_before;  // m3/s.
    pressure::FacePieceGeometry& near_piece =
        pressure::ToPressureArrays(*pressure_scene.held.buffers).face_piece_geometry.data()[near_face.value];
    near_piece.open_area = 0.0;
    near_piece.air_open_area = 0.0;
    near_piece.solid_volume_rate = blocked_flow;
    pressure_scene.arrays.velocity_before_pressure.data()[near_face.value] = settings.near_face_velocity_before;
    const pressure::BlockingMaterialFace blocking_face = {
        .face_piece_index = near_face,
        .material_set = 0,
        .blocked_area = settings.near_face_blocked_area,
        .face_mass = settings.near_face_mass,
        .velocity_before_pressure = settings.near_face_velocity_before,
        .coverage_volume_rate = blocked_flow,
    };
    scene.blocking_faces = {blocking_face};
    scene.material_faces = {
        {
            .face_piece_index = near_face,
            .material_set = 0,
            .face_mass = settings.near_face_mass,
            .velocity_before_pressure = settings.near_face_velocity_before,
            .blocked_area = settings.near_face_blocked_area,
            .coverage_volume_rate = blocked_flow,
            .blocking_face_index = 0,
        },
    };
  }

  // Step 3: the sealed gas blob in cell 0, whose connections carry the reference offset.
  std::optional<pressure::HeldCellValues<std::uint32_t>> blob_of_cell =
      pressure::BuildHeldCellValues<std::uint32_t>(staggered_grid, pressure::kNoBlob);
  std::optional<pressure::HeldCellValues<double>> gas_pressure =
      pressure::BuildHeldCellValues<double>(staggered_grid, 0.0);
  if (!blob_of_cell.has_value() || !gas_pressure.has_value()) {
    return BuildFailureAt(pressure::PressureError::kOutOfMemory);
  }
  const grid::CellPlaceIndex gas_cell = FindCoupledCell(tables, 0);
  blob_of_cell->values.data()[gas_cell.value] = 0;
  gas_pressure->values.data()[gas_cell.value] = settings.blob_reference_offset;
  scene.sealed_gas_blob_of_cell = std::move(blob_of_cell);
  scene.gas_pressure_above_background = std::move(gas_pressure);
  const pressure::SealedGasBlob sealed_gas_blob = {
      .first_cell_index = gas_cell,
      .gas_volume = settings.gas_volume,
      .background_pressure = settings.background_pressure,
      .heat_ratio = settings.heat_ratio,
      .pressure_above_atmosphere = settings.blob_pressure_above_atmosphere,
      .heat_volume_rate = settings.heat_volume_rate,
      .boundary_volume_rate = settings.boundary_volume_rate,
  };
  scene.sealed_gas_blobs = {sealed_gas_blob};

  // Step 4: the free solid (none when the plate is driven: its motion is then in the solid velocity of the scene). An
  // equation is numbered by the rank of its cell among the cells that hold liquid, in
  // ascending cell place: cells 1 to 7 are equations 0 to 6. The four under the plate push it along +z, each at the
  // centre of its top face.
  if (!settings.has_free_solid) {
    return {};
  }
  pressure_scene.arrays.free_solids = {{.mass = settings.solid_mass, .inertia_at_start = settings.solid_inertia}};
  // The plate is the second solid of the scene (the domain box is the first).
  scene.free_solids = {
      {
          .mass = settings.solid_mass,
          .inertia_at_start = settings.solid_inertia,
          .origin_at_start = settings.solid_origin,
          .solid_entry = 1,
      },
  };
  scene.free_solid_motion_before_pressure = {
      settings.solid_velocity.x,
      settings.solid_velocity.y,
      settings.solid_velocity.z,
      settings.solid_angular_velocity.x,
      settings.solid_angular_velocity.y,
      settings.solid_angular_velocity.z,
  };
  pressure_scene.arrays.free_solid_pushes.clear();
  for (int cell_number = 4; cell_number < 8; ++cell_number) {
    const grid::CellCoord coord = ToCoupledCoord(cell_number);
    const Vec3 face_centre = {
        .x = (static_cast<double>(coord.x) + 0.5) * kCoupledWidth,
        .y = (static_cast<double>(coord.y) + 0.5) * kCoupledWidth,
        .z = kCoupledPlateHeight,
    };
    const Vec3 force = {.x = 0.0, .y = 0.0, .z = kCoupledFaceArea};
    pressure_scene.arrays.free_solid_pushes.push_back({
        .solid_index = 0,
        .equation_index = static_cast<std::uint32_t>(cell_number - 1),
        .force_per_pressure = force,
        .torque_per_pressure = math::Cross(face_centre - settings.solid_origin, force),
    });
  }
  return {};
}

SceneResult BuildCoupledTermsScene(const CoupledTermsSceneSettings& settings) {
  const bool is_valid = settings.viscosity >= 0.0 && settings.dt > 0.0 && settings.density > 0.0
      && settings.near_face_blocked_area > 0.0 && settings.near_face_mass > 0.0 && settings.solid_mass > 0.0;
  if (!is_valid) {
    return BuildBadInput();
  }
  const GridCells cells = {.x = 2, .y = 2, .z = 2};
  const Vec3 high_corner = ToBoxCorner(cells, kCoupledWidth);
  std::expected<grid::TestGrid, pressure::PressureFailure> test_grid =
      BuildLayoutGrid(SceneLayout::kSameSize, kCoupledWidth, cells, {});
  if (!test_grid.has_value()) {
    return std::unexpected(test_grid.error());
  }
  // The free solid is a plate: a box that fills z in [0.2, 0.3] and runs past the domain in x and y, so its lower side
  // is the plane z = 0.2 over the whole top of the scene. The box's own origin is its centre; the contact solid's
  // velocity is that of the box's origin, so it is V + Omega x (centre - origin).
  const Vec3 plate_centre = {.x = 0.5 * high_corner.x, .y = 0.5 * high_corner.y, .z = high_corner.z + 0.05};
  const contact::Box plate = {
      .center = plate_centre,
      .axes = kIdentity,
      .half_size = {.x = high_corner.x, .y = high_corner.y, .z = 0.05},
  };
  const contact::SolidMotion motion = {
      .linear_velocity =
          settings.solid_velocity + math::Cross(settings.solid_angular_velocity, plate_centre - settings.solid_origin),
      .angular_velocity = settings.solid_angular_velocity,
  };
  contact::Solid free_solid = contact::ToSolid(plate, motion, 2);
  free_solid.reports_reaction = settings.has_free_solid;
  const CoupledSolidMotion solid_motion = {
      .origin = settings.solid_origin,
      .velocity = settings.solid_velocity,
      .angular_velocity = settings.solid_angular_velocity,
      .tolerance = 0.25 * kCoupledWidth,
  };
  // The domain box closes every side but the top, which the plate closes.
  const contact::ClosedSides sides_closed = {
      .left = true,
      .right = true,
      .front = true,
      .back = true,
      .bottom = true,
      .top = false,
  };
  const double viscosity = settings.viscosity;
  SceneParts parts = {
      .test_grid = std::move(*test_grid),
      .solids = {BuildDomainSolid(high_corner, sides_closed), free_solid},
      .solid_slip_length = {kInfinity, 0.0},
      .free_solids = {},
      .distance_to_surface = ComputeDistanceToGasCell,
      .surface_context = nullptr,
      .given_velocity = ComputeCoupledSolidVelocity,
      .given_velocity_context = &solid_motion,
      .density = settings.density,
      .viscosity_at =
          [viscosity](Vec3 /*cell_centre*/) {
            return viscosity;
          },
      .step_duration = settings.dt,
      .gravity = 0.0,
      .max_blocking_material_faces = 4,
      .max_sealed_gas_blobs = 4,
      .prepare_equation_inputs =
          [&settings](ViscousScene& scene) {
            return ApplyCoupledTermsInputs(scene, settings);
          },
  };
  return BuildAssembledScene(std::move(parts));
}

// ---- The scenes of the springy layers and the sealed gas ----

// The springy layer's top and the water's top are those of pressure's snow layer scene, so the two scenes stay one.
constexpr double kLayerTopHeight = pressure::kSnowTopHeight;  // m.
constexpr double kLayerWaterTopHeight = pressure::kWaterTopHeight;  // m.
constexpr double kLayerPlaneTolerance = 1e-12;  // m, how far a face may lie from the layer's top plane.
constexpr double kBathCellWidth = 0.025;  // m.
constexpr double kBathLayerLength = 0.2;  // m, the layer covers x in [0, 0.2].
constexpr double kBathLayerThickness = 0.1;  // m.
constexpr double kAtmosphere = 101325.0;  // Pa.
constexpr double kGasHeatRatio = 1.4;

// The half space below a plane z = `height` (m) behind `context`: negative below it.
double ComputeDistanceBelowPlane(Vec3 position, const void* context) {
  return position.z - *static_cast<const double*>(context);
}

// The bath layer: the box over x in [0, length] between two heights, negative inside.
struct BathLayerBox {
  double bottom_height = 0;  // m.
};

double ComputeDistanceToBathLayer(Vec3 position, const void* context) {
  const BathLayerBox& layer = *static_cast<const BathLayerBox*>(context);
  const double beyond_end = position.x - kBathLayerLength;
  const double below_layer = layer.bottom_height - position.z;
  const double above_layer = position.z - (layer.bottom_height + kBathLayerThickness);
  return std::max({beyond_end, below_layer, above_layer});
}

// What each face of a layer holds: its mass in kg and its velocity before pressure in m/s along +z.
struct LayerFaceValues {
  double face_mass = 0;
  double velocity_before = 0;
};

// Gives the scene the blocking-material faces of pressure's builder that `is_kept` accepts (by the centre of the face),
// each with `values`, and the near faces that stand behind them one for one, in the same order.
std::expected<void, pressure::PressureFailure> ApplyLayerFaces(
    ViscousScene& scene,
    const LayerFaceValues& values,
    const std::function<bool(Vec3 face_centre)>& is_kept
) {
  const pressure::EquationScene& pressure_scene = *scene.pressure_scene;
  const grid::StaggeredGrid& staggered_grid = pressure_scene.test_grid.grid;
  const grid::GridTables tables = staggered_grid.tables(RunOn::kCpu);
  const std::vector<pressure::BlockingMaterialFace> faces =
      pressure::BuildBlockingMaterialFacesForTest(staggered_grid, pressure_scene.geometry, values.face_mass, 0.0);
  scene.blocking_faces.clear();
  scene.material_faces.clear();
  for (pressure::BlockingMaterialFace face : faces) {
    if (!is_kept(grid::ComputeFacePosition(tables, face.face_piece_index))) {
      continue;
    }
    face.velocity_before_pressure = values.velocity_before;
    scene.material_faces.push_back({
        .face_piece_index = face.face_piece_index,
        .material_set = face.material_set,
        .face_mass = face.face_mass,
        .velocity_before_pressure = face.velocity_before_pressure,
        .blocked_area = face.blocked_area,
        .coverage_volume_rate = face.coverage_volume_rate,
        .blocking_face_index = static_cast<std::uint32_t>(scene.blocking_faces.size()),
    });
    scene.blocking_faces.push_back(face);
  }
  if (scene.blocking_faces.empty()) {
    return BuildFailureAt(pressure::PressureError::kInternalFault);
  }
  return {};
}

// What the free cube of a scene is: where it is, its density, how the step pulls it, the cells' width, and its place in
// the scene's solid list.
struct FreeCubeProperties {
  CubePlacement cube;
  double density = 0;  // kg/m3.
  double gravity = 0;  // m/s2, along -z.
  double step_duration = 0;  // s.
  double cell_width = 0;  // m.
  std::uint32_t solid_entry = 0;  // The cube's index in the scene's solids.
  // Whether the scene's geometry carries the cube's flow through the pieces it closes (ApplyFreeSolidFlows).
  bool has_solid_flow = false;
};

// The free cubes of a scene, in the order of `records` (cube i is entry i of the equations' free solids, of the scene's
// free_solids and of its motion before pressure): each cube's mass and inertia, its rate point record, its motion
// before pressure (-g dt on Vz), the push of every liquid cell beside it and, with has_solid_flow, the flow of that
// motion through the pieces it closes. A liquid cell whose neighbour along a direction has its centre inside a cube
// pushes through the face between them with force w^2 along the direction from the cell to the cube, at the face's
// centre. The pushes go by cube, then in ascending equation index, as pressure expects.
std::expected<void, pressure::PressureFailure>
ApplyFreeCubes(ViscousScene& scene, std::span<const FreeCubeProperties> records) {
  pressure::EquationScene& pressure_scene = *scene.pressure_scene;
  const grid::StaggeredGrid& staggered_grid = pressure_scene.test_grid.grid;
  const grid::GridTables tables = staggered_grid.tables(RunOn::kCpu);
  pressure_scene.arrays.free_solids.clear();
  scene.free_solids.clear();
  scene.free_solid_motion_before_pressure.clear();
  scene.free_cubes.clear();
  for (std::size_t cube_index = 0; cube_index < records.size(); ++cube_index) {
    const FreeCubeProperties& record = records[cube_index];
    const double side = record.cube.side;
    const Vec3 origin = record.cube.centre;
    const double mass = record.density * side * side * side;
    const double inertia = mass * side * side / 6.0;
    const Mat3 inertia_at_start = {
        .xx = inertia,
        .xy = 0.0,
        .xz = 0.0,
        .yx = 0.0,
        .yy = inertia,
        .yz = 0.0,
        .zx = 0.0,
        .zy = 0.0,
        .zz = inertia,
    };
    pressure_scene.arrays.free_solids.push_back({.mass = mass, .inertia_at_start = inertia_at_start});
    scene.free_solids.push_back({
        .mass = mass,
        .inertia_at_start = inertia_at_start,
        .origin_at_start = origin,
        .solid_entry = record.solid_entry,
    });
    const std::array<double, 6> motion = {0.0, 0.0, -record.gravity * record.step_duration, 0.0, 0.0, 0.0};
    for (const double value : motion) {
      scene.free_solid_motion_before_pressure.push_back(value);
    }
    if (record.has_solid_flow) {
      scene.free_cubes.push_back(
          {.centre = origin, .half_side = 0.5 * side, .free_solid_index = static_cast<std::uint32_t>(cube_index)}
      );
    }
  }
  std::optional<pressure::HeldCellValues<std::uint32_t>> equation_of_cell =
      pressure::BuildHeldCellValues<std::uint32_t>(staggered_grid, 0);
  if (!equation_of_cell.has_value()) {
    return BuildFailureAt(pressure::PressureError::kOutOfMemory);
  }
  const std::expected<std::uint32_t, pressure::PressureFailure> equation_count =
      pressure::ComputeEquationIndexes(pressure_scene.geometry, staggered_grid.all_blocks(), equation_of_cell->values);
  if (!equation_count.has_value()) {
    return std::unexpected(equation_count.error());
  }
  const std::array<Vec3, 6> directions = {
      Vec3{.x = 1.0, .y = 0.0, .z = 0.0},
      Vec3{.x = -1.0, .y = 0.0, .z = 0.0},
      Vec3{.x = 0.0, .y = 1.0, .z = 0.0},
      Vec3{.x = 0.0, .y = -1.0, .z = 0.0},
      Vec3{.x = 0.0, .y = 0.0, .z = 1.0},
      Vec3{.x = 0.0, .y = 0.0, .z = -1.0},
  };
  std::vector<pressure::FreeSolidPush> pushes;
  const std::size_t cell_place_count = std::size_t{tables.block_count} * grid::kCellPlacesPerBlock;
  for (std::size_t cube_index = 0; cube_index < records.size(); ++cube_index) {
    const FreeCubeProperties& record = records[cube_index];
    const Vec3 origin = record.cube.centre;
    const double cell_width = record.cell_width;
    const double half_side = 0.5 * record.cube.side;
    const auto is_inside_box = [&](Vec3 point) {
      return std::abs(point.x - origin.x) < half_side && std::abs(point.y - origin.y) < half_side
          && std::abs(point.z - origin.z) < half_side;
    };
    for (std::size_t place = 0; place < cell_place_count; ++place) {
      const grid::CellPlaceIndex cell{static_cast<std::uint32_t>(place)};
      if (!grid::ComputeIsActiveCellPlace(tables, cell)
          || pressure_scene.geometry.cells->data()[place].content != pressure::CellContent::kLiquid) {
        continue;
      }
      const Vec3 centre = grid::ComputeCellCenter(tables, cell);
      for (const Vec3 direction : directions) {
        if (!is_inside_box(centre + (cell_width * direction))) {
          continue;
        }
        const Vec3 face_centre = centre + (0.5 * cell_width * direction);
        const Vec3 force = (cell_width * cell_width) * direction;
        pushes.push_back({
            .solid_index = static_cast<std::uint32_t>(cube_index),
            .equation_index = equation_of_cell->values.data()[place],
            .force_per_pressure = force,
            .torque_per_pressure = math::Cross(face_centre - origin, force),
        });
      }
    }
  }
  std::ranges::stable_sort(pushes, [](const pressure::FreeSolidPush& left, const pressure::FreeSolidPush& right) {
    if (left.solid_index != right.solid_index) {
      return left.solid_index < right.solid_index;
    }
    return left.equation_index < right.equation_index;
  });
  pressure_scene.arrays.free_solid_pushes = std::move(pushes);
  ApplyFreeSolidFlows(scene);
  return {};
}

// The one free cube of a scene: ApplyFreeCubes of one record.
std::expected<void, pressure::PressureFailure> ApplyFreeCube(ViscousScene& scene, const FreeCubeProperties& record) {
  return ApplyFreeCubes(scene, std::span<const FreeCubeProperties>(&record, 1));
}

// The free box of the springy layer scene, solid 1 of its list.
std::expected<void, pressure::PressureFailure>
ApplyFreeBox(ViscousScene& scene, const SpringyLayerSettings& settings, double cell_width) {
  return ApplyFreeCube(
      scene,
      {
          .cube = settings.free_box,
          .density = settings.box_density,
          .gravity = settings.gravity,
          .step_duration = settings.dt,
          .cell_width = cell_width,
          .solid_entry = 1,
          .has_solid_flow = true,
      }
  );
}

SceneResult BuildSpringyLayerScene(const SpringyLayerSettings& settings) {
  const bool is_valid = settings.cell_width > 0.0 && settings.dt > 0.0 && settings.density > 0.0
      && settings.viscosity >= 0.0 && settings.layer_density > 0.0 && settings.spring_stiffness > 0.0
      && settings.box_density > 0.0 && (!settings.has_free_box || settings.free_box.side > 0.0);
  if (!is_valid) {
    return BuildBadInput();
  }
  const double width = settings.cell_width;
  const GridCells cells = {
      .x = ComputeWholeCellCount(0.2, width),
      .y = ComputeWholeCellCount(0.2, width),
      .z = ComputeWholeCellCount(0.4, width),
  };
  if (cells.x < 0 || cells.z < 0) {
    return BuildBadInput();
  }
  const Vec3 high_corner = ToBoxCorner(cells, width);
  std::expected<grid::TestGrid, pressure::PressureFailure> test_grid =
      BuildLayoutGrid(SceneLayout::kSameSize, width, cells, {});
  if (!test_grid.has_value()) {
    return std::unexpected(test_grid.error());
  }
  const contact::ClosedSides sides_closed = {
      .left = true,
      .right = true,
      .front = true,
      .back = true,
      .bottom = true,
      .top = false,
  };
  std::vector<contact::Solid> solids = {BuildDomainSolid(high_corner, sides_closed)};
  std::vector<double> slip_length = {0.0};
  if (settings.has_free_box) {
    const double half_side = 0.5 * settings.free_box.side;
    const contact::Box box = {
        .center = settings.free_box.centre,
        .axes = kIdentity,
        .half_size = {.x = half_side, .y = half_side, .z = half_side},
    };
    contact::Solid box_solid = contact::ToSolid(box, kNoMotion, 2);
    box_solid.reports_reaction = true;
    solids.push_back(box_solid);
    slip_length.push_back(0.0);
  }
  double layer_top = kLayerTopHeight;
  double water_top = kLayerWaterTopHeight;
  const double viscosity = settings.viscosity;
  SceneParts parts = {
      .test_grid = std::move(*test_grid),
      .solids = std::move(solids),
      .solid_slip_length = std::move(slip_length),
      .free_solids = {},
      .distance_to_surface = ComputeDistanceBelowHeight,
      .surface_context = &water_top,
      .given_velocity = nullptr,
      .given_velocity_context = nullptr,
      .material_distance = ComputeDistanceBelowPlane,
      .material_context = &layer_top,
      .density = settings.density,
      .viscosity_at =
          [viscosity](Vec3 /*cell_centre*/) {
            return viscosity;
          },
      .step_duration = settings.dt,
      .gravity = settings.gravity,
      .max_blocking_material_faces = static_cast<std::uint32_t>(cells.x * cells.y),
      .max_sealed_gas_blobs = 0,
      .prepare_equation_inputs = [&settings](ViscousScene& scene) -> std::expected<void, pressure::PressureFailure> {
        // The start of the step: x* = -(A p_1 + m g) / k from the lowest water cell's hydrostatic pressure, then the
        // spring's pull and the weight over one step.
        const double area = settings.cell_width * settings.cell_width;
        const double face_mass = settings.layer_density * area * settings.cell_width;
        const double lowest_depth = kLayerWaterTopHeight - (kLayerTopHeight + (0.5 * settings.cell_width));
        const double lowest_pressure = settings.density * settings.gravity * lowest_depth;
        const double rest_extension =
            -((area * lowest_pressure) + (face_mass * settings.gravity)) / settings.spring_stiffness;
        const double extension = rest_extension + settings.start_offset;
        const double acceleration =
            ((-settings.spring_stiffness * extension) - (face_mass * settings.gravity)) / face_mass;
        const double velocity_before = settings.dt * acceleration;
        const std::expected<void, pressure::PressureFailure> faces =
            ApplyLayerFaces(scene, {.face_mass = face_mass, .velocity_before = velocity_before}, [](Vec3 face_centre) {
              return std::abs(face_centre.z - kLayerTopHeight) <= kLayerPlaneTolerance;
            });
        if (faces.has_value()) {
          scene.material_face_spring_stiffness = settings.spring_stiffness;
          scene.material_face_extension.assign(scene.material_faces.size(), extension);
        }
        if (!faces.has_value() || !settings.has_free_box) {
          return faces;
        }
        return ApplyFreeBox(scene, settings, settings.cell_width);
      },
  };
  return BuildAssembledScene(std::move(parts));
}

SceneResult BuildBathLayerScene(const BathLayerSettings& settings) {
  const bool is_valid = settings.dt > 0.0 && settings.density > 0.0 && settings.viscosity >= 0.0
      && settings.layer_density > 0.0 && settings.layer_bottom_height > 0.0
      && settings.free_surface_height > settings.layer_bottom_height;
  if (!is_valid) {
    return BuildBadInput();
  }
  const GridCells cells = {.x = 16, .y = 2, .z = 12};
  const Vec3 high_corner = ToBoxCorner(cells, kBathCellWidth);
  std::expected<grid::TestGrid, pressure::PressureFailure> test_grid =
      BuildLayoutGrid(SceneLayout::kSameSize, kBathCellWidth, cells, {});
  if (!test_grid.has_value()) {
    return std::unexpected(test_grid.error());
  }
  const contact::ClosedSides sides_closed = {
      .left = true,
      .right = true,
      .front = true,
      .back = true,
      .bottom = true,
      .top = false,
  };
  BathLayerBox layer = {.bottom_height = settings.layer_bottom_height};
  double free_surface = settings.free_surface_height;
  const double viscosity = settings.viscosity;
  SceneParts parts = {
      .test_grid = std::move(*test_grid),
      .solids = {BuildDomainSolid(high_corner, sides_closed)},
      .solid_slip_length = {0.0},
      .free_solids = {},
      .distance_to_surface = ComputeDistanceBelowHeight,
      .surface_context = &free_surface,
      .given_velocity = nullptr,
      .given_velocity_context = nullptr,
      .material_distance = ComputeDistanceToBathLayer,
      .material_context = &layer,
      .density = settings.density,
      .viscosity_at =
          [viscosity](Vec3 /*cell_centre*/) {
            return viscosity;
          },
      .step_duration = settings.dt,
      .gravity = settings.gravity,
      .max_blocking_material_faces = 16,
      .max_sealed_gas_blobs = 0,
      .prepare_equation_inputs =
          [&settings](ViscousScene& scene) {
            const double face_mass = settings.layer_density * kBathCellWidth * kBathCellWidth * kBathLayerThickness;
            return ApplyLayerFaces(
                scene,
                {.face_mass = face_mass, .velocity_before = -settings.gravity * settings.dt},
                [](Vec3 /*face_centre*/) {
                  return true;
                }
            );
          },
  };
  return BuildAssembledScene(std::move(parts));
}

// A closed box of water with one sealed gas blob above it: the cells whose centre lies between the water top and the
// box's top.
struct GasBoxScene {
  Vec3 high_corner{};  // m.
  double cell_width = 0;  // m.
  GridCells cells{};
  contact::ClosedSides sides_closed{};
  double water_bottom_height = 0;  // m.
  double water_top_height = 0;  // m.
  double dt = 0;
  double density = 0;
  double viscosity = 0;
  double gravity = 0;
  double gas_volume = 0;  // m3.
  double blob_pressure_above_atmosphere = 0;  // Pa.
  double heat_volume_rate = 0;  // m3/s.
};

// The distance to the water: negative between its bottom and its top.
double ComputeDistanceToWaterBetweenHeights(Vec3 position, const void* context) {
  const GasBoxScene& box = *static_cast<const GasBoxScene*>(context);
  return std::max(box.water_bottom_height - position.z, position.z - box.water_top_height);
}

// Gives the equations of the gas box the sealed blob of its gas cells.
std::expected<void, pressure::PressureFailure> ApplyGasBlob(ViscousScene& scene, const GasBoxScene& box) {
  const pressure::EquationScene& pressure_scene = *scene.pressure_scene;
  const grid::StaggeredGrid& staggered_grid = pressure_scene.test_grid.grid;
  const grid::GridTables tables = staggered_grid.tables(RunOn::kCpu);
  std::optional<pressure::HeldCellValues<std::uint32_t>> blob_of_cell =
      pressure::BuildHeldCellValues<std::uint32_t>(staggered_grid, pressure::kNoBlob);
  std::optional<pressure::HeldCellValues<double>> gas_pressure =
      pressure::BuildHeldCellValues<double>(staggered_grid, 0.0);
  if (!blob_of_cell.has_value() || !gas_pressure.has_value()) {
    return BuildFailureAt(pressure::PressureError::kOutOfMemory);
  }
  std::uint32_t first_gas_cell = grid::kNoIndex;
  const std::size_t cell_place_count = std::size_t{tables.block_count} * grid::kCellPlacesPerBlock;
  for (std::size_t place = 0; place < cell_place_count; ++place) {
    const grid::CellPlaceIndex cell{static_cast<std::uint32_t>(place)};
    if (!grid::ComputeIsActiveCellPlace(tables, cell)) {
      continue;
    }
    const double centre_height = grid::ComputeCellCenter(tables, cell).z;
    if (centre_height > box.water_top_height && centre_height < box.high_corner.z) {
      blob_of_cell->values.data()[place] = 0;
      first_gas_cell = std::min(first_gas_cell, cell.value);
    }
  }
  if (first_gas_cell == grid::kNoIndex) {
    return BuildFailureAt(pressure::PressureError::kInternalFault);
  }
  scene.sealed_gas_blob_of_cell = std::move(blob_of_cell);
  scene.gas_pressure_above_background = std::move(gas_pressure);
  scene.sealed_gas_blobs = {
      {
          .first_cell_index = {.value = first_gas_cell},
          .gas_volume = box.gas_volume,
          .background_pressure = kAtmosphere,
          .heat_ratio = kGasHeatRatio,
          .pressure_above_atmosphere = box.blob_pressure_above_atmosphere,
          .heat_volume_rate = box.heat_volume_rate,
          .boundary_volume_rate = 0.0,
      },
  };
  return {};
}

SceneResult BuildGasBoxScene(GasBoxScene box) {
  const bool is_valid = box.dt > 0.0 && box.density > 0.0 && box.viscosity >= 0.0 && box.gas_volume > 0.0;
  if (!is_valid) {
    return BuildBadInput();
  }
  std::expected<grid::TestGrid, pressure::PressureFailure> test_grid =
      BuildLayoutGrid(SceneLayout::kSameSize, box.cell_width, box.cells, {});
  if (!test_grid.has_value()) {
    return std::unexpected(test_grid.error());
  }
  const double viscosity = box.viscosity;
  SceneParts parts = {
      .test_grid = std::move(*test_grid),
      .solids = {BuildDomainSolid(box.high_corner, box.sides_closed)},
      .solid_slip_length = {0.0},
      .free_solids = {},
      .distance_to_surface = ComputeDistanceToWaterBetweenHeights,
      .surface_context = &box,
      .given_velocity = nullptr,
      .given_velocity_context = nullptr,
      .density = box.density,
      .viscosity_at =
          [viscosity](Vec3 /*cell_centre*/) {
            return viscosity;
          },
      .step_duration = box.dt,
      .gravity = box.gravity,
      .max_blocking_material_faces = 0,
      .max_sealed_gas_blobs = 1,
      .prepare_equation_inputs =
          [&box](ViscousScene& scene) {
            return ApplyGasBlob(scene, box);
          },
  };
  return BuildAssembledScene(std::move(parts));
}

}  // namespace

// ---- The scene of the layer dragged by shear ----

namespace {

constexpr double kDraggedCellWidth = 0.0025;  // m.
constexpr int kDraggedCellsAcrossY = 2;
constexpr int kDraggedCellsAlongZ = 3;
constexpr double kDraggedLayerTop = kDraggedCellWidth;  // m, the layer's top plane: one cell above the floor.

// Whether the X face at `face_centre` is at one of the two x ends of the dragged layer scene, `length` m long.
bool ComputeIsDraggedLayerEnd(Vec3 face_centre, double length) {
  const double tolerance = 0.5 * kDraggedCellWidth;
  return std::abs(face_centre.x) <= tolerance || std::abs(face_centre.x - length) <= tolerance;
}

SceneResult BuildDraggedLayerScene(const DraggedLayerSettings& settings) {
  const bool is_valid = settings.layer_areal_mass > 0.0 && std::isfinite(settings.plate_speed)
      && settings.viscosity >= 0.0 && settings.density > 0.0 && settings.dt > 0.0;
  if (!is_valid) {
    return BuildBadInput();
  }
  if (settings.cells_along_x < 2) {
    return BuildBadInput();
  }
  const GridCells cells = {.x = settings.cells_along_x, .y = kDraggedCellsAcrossY, .z = kDraggedCellsAlongZ};
  const Vec3 high_corner = ToBoxCorner(cells, kDraggedCellWidth);
  std::expected<grid::TestGrid, pressure::PressureFailure> test_grid =
      BuildLayoutGrid(SceneLayout::kSameSize, kDraggedCellWidth, cells, {});
  if (!test_grid.has_value()) {
    return std::unexpected(test_grid.error());
  }
  const contact::ClosedSides sides_closed = {
      .left = true,
      .right = true,
      .front = true,
      .back = true,
      .bottom = true,
      .top = false,
  };
  const contact::FlatSolid plate = {
      .point_on_surface = {.x = 0.5 * high_corner.x, .y = 0.5 * high_corner.y, .z = high_corner.z},
      .normal_out_of_solid = {.x = 0.0, .y = 0.0, .z = -1.0},
  };
  const contact::SolidMotion plate_motion = {.linear_velocity = {.x = settings.plate_speed, .y = 0.0, .z = 0.0}};
  contact::Solid plate_solid = contact::ToSolid(plate, plate_motion, 2);
  plate_solid.reports_reaction = true;
  const ShearEnds ends = {
      .profile = nullptr,
      .low_end_x = 0.0,
      .high_end_x = high_corner.x,
      .tolerance = 0.5 * kDraggedCellWidth,
  };
  double layer_top = kDraggedLayerTop;
  const double viscosity = settings.viscosity;
  SceneParts parts = {
      .test_grid = std::move(*test_grid),
      .solids = {BuildDomainSolid(high_corner, sides_closed), plate_solid},
      .solid_slip_length = {kInfinity, 0.0},
      .free_solids = {},
      .distance_to_surface = ComputeDistanceInsideLiquid,
      .surface_context = nullptr,
      .given_velocity = ComputeShearEndVelocity,
      .given_velocity_context = &ends,
      .material_distance = ComputeDistanceBelowPlane,
      .material_context = &layer_top,
      .density = settings.density,
      .viscosity_at =
          [viscosity](Vec3 /*cell_centre*/) {
            return viscosity;
          },
      .step_duration = settings.dt,
      .gravity = 0.0,
      .max_blocking_material_faces = 0,
      .max_sealed_gas_blobs = 0,
      .prepare_equation_inputs = [&settings,
                                  high_corner](ViscousScene& scene) -> std::expected<void, pressure::PressureFailure> {
        // The near faces: the layer's interior X faces, ascending by face place.
        const pressure::EquationScene& pressure_scene = *scene.pressure_scene;
        const grid::GridTables tables = pressure_scene.test_grid.grid.tables(RunOn::kCpu);
        const std::size_t face_place_count = std::size_t{tables.block_count} * grid::kFacePlacesPerBlock;
        const double face_mass = settings.layer_areal_mass * kDraggedCellWidth * kDraggedCellWidth;
        scene.material_faces.clear();
        for (std::size_t place = 0; place < face_place_count; ++place) {
          const grid::FacePlaceIndex face{.value = static_cast<std::uint32_t>(place)};
          if (tables.face_piece_kinds[place] == grid::FacePieceKind::kNotAPiece || grid::ToAxis(face) != Axis::kX) {
            continue;
          }
          const Vec3 centre = grid::ComputeFacePosition(tables, face);
          const bool is_in_layer_cells = std::abs(centre.z - (0.5 * kDraggedCellWidth)) <= kLayerPlaneTolerance;
          if (is_in_layer_cells && !ComputeIsDraggedLayerEnd(centre, high_corner.x)) {
            scene.material_faces.push_back({
                .face_piece_index = face,
                .material_set = 0,
                .face_mass = face_mass,
                .velocity_before_pressure = 0.0,
                .blocking_face_index = kNoBlockingFace,
            });
          }
        }
        if (scene.material_faces.empty()) {
          return BuildFailureAt(pressure::PressureError::kInternalFault);
        }
        return {};
      },
  };
  return BuildAssembledScene(std::move(parts));
}

}  // namespace

SceneResult BuildViscousScene(const ShearChannelSettings& settings) {
  const bool is_valid =
      settings.n >= 2 && IsSizeChangeAllowed(settings.layout, settings.n) && settings.ratio > 0.0 && settings.dt > 0.0;
  const bool is_plate_valid = settings.plate == ShearPlateKind::kFlatSolid
      || (settings.plate_bottom_height > 0.0 && settings.plate_bottom_height < 1.0);
  if (!is_valid || !is_plate_valid || settings.x_cell_count < 0) {
    return BuildBadInput();
  }
  const double small_width = 1.0 / settings.n;
  const int across_cells = settings.layout == SceneLayout::kSameSize ? 2 : 4;
  const GridCells cells = {
      .x = settings.x_cell_count > 0 ? settings.x_cell_count : across_cells,
      .y = across_cells,
      .z = settings.n,
  };
  const Vec3 high_corner = ToBoxCorner(cells, small_width);
  // The size change lies at z 0.5: big cells above, small cells below.
  const contact::DomainBox split_box = {
      .low_corner = {},
      .high_corner = {.x = high_corner.x, .y = high_corner.y, .z = 0.5},
  };
  std::expected<grid::TestGrid, pressure::PressureFailure> test_grid =
      BuildLayoutGrid(settings.layout, small_width, cells, split_box);
  if (!test_grid.has_value()) {
    return std::unexpected(test_grid.error());
  }

  // Solids: the domain box, the fixed base below z 0 and the driven plate at the top. By default the domain box closes
  // its x and y sides, slip length +infinity. With sticking ends it closes its x sides only, at slip length 0, and the
  // y sides are two fixed boxes of slip length +infinity (solid ids 3 and 4, the plate then has id 5).
  const contact::ClosedSides sides_closed = {
      .left = true,
      .right = true,
      .front = !settings.ends_stick,
      .back = !settings.ends_stick,
      .bottom = false,
      .top = false,
  };
  const contact::Box base = {
      .center = {.x = 0.5 * high_corner.x, .y = 0.5 * high_corner.y, .z = -0.5 * kBaseThickness},
      .axes = kIdentity,
      .half_size = {.x = high_corner.x, .y = high_corner.y, .z = 0.5 * kBaseThickness},
  };
  // A fixed wall on the y side whose liquid face is the plane y = `face_y`, `kBaseThickness` thick away from the
  // liquid, past the domain in x and in z.
  const auto build_side_wall = [&high_corner](double face_y, double outward) {
    return contact::Box{
        .center = {.x = 0.5 * high_corner.x, .y = face_y + (outward * 0.5 * kBaseThickness), .z = 0.5 * high_corner.z},
        .axes = kIdentity,
        .half_size = {.x = high_corner.x, .y = 0.5 * kBaseThickness, .z = high_corner.z},
    };
  };
  const std::uint32_t plate_id = settings.ends_stick ? 5 : 3;
  const contact::FlatSolid plate = {
      .point_on_surface = {.x = 0.5 * high_corner.x, .y = 0.5 * high_corner.y, .z = high_corner.z},
      .normal_out_of_solid = {.x = 0.0, .y = 0.0, .z = -1.0},
  };
  const contact::SolidMotion plate_motion = {.linear_velocity = {.x = settings.top_speed, .y = 0.0, .z = 0.0}};
  // The driven box's top is `kBaseThickness` above the domain top; it runs past the domain in x and y.
  const double plate_box_top = high_corner.z + kBaseThickness;
  const double plate_box_centre_z = 0.5 * (settings.plate_bottom_height + plate_box_top);
  const double plate_box_half_height = 0.5 * (plate_box_top - settings.plate_bottom_height);
  const contact::Box plate_box = {
      .center = {.x = 0.5 * high_corner.x, .y = 0.5 * high_corner.y, .z = plate_box_centre_z},
      .axes = kIdentity,
      .half_size = {.x = high_corner.x, .y = high_corner.y, .z = plate_box_half_height},
  };
  contact::Solid plate_solid = settings.plate == ShearPlateKind::kDrivenBox
      ? contact::ToSolid(plate_box, plate_motion, plate_id)
      : contact::ToSolid(plate, plate_motion, plate_id);
  plate_solid.reports_reaction = true;
  std::vector<contact::Solid> solids = {
      BuildDomainSolid(high_corner, sides_closed),
      contact::ToSolid(base, kNoMotion, 2),
  };
  std::vector<double> solid_slip_length = {settings.ends_stick ? 0.0 : kInfinity, settings.base_slip_length};
  if (settings.ends_stick) {
    solids.push_back(contact::ToSolid(build_side_wall(0.0, -1.0), kNoMotion, 3));
    solids.push_back(contact::ToSolid(build_side_wall(high_corner.y, 1.0), kNoMotion, 4));
    solid_slip_length.push_back(kInfinity);
    solid_slip_length.push_back(kInfinity);
  }
  solids.push_back(plate_solid);
  solid_slip_length.push_back(settings.plate_slip_length);
  if (settings.fixed_boxes != nullptr) {
    for (const contact::Box& fixed_box : *settings.fixed_boxes) {
      solids.push_back(contact::ToSolid(fixed_box, kNoMotion, static_cast<std::uint32_t>(solids.size() + 1)));
      solid_slip_length.push_back(0.0);
    }
  }

  const ShearEnds ends = {
      .profile = &settings.profile,
      .low_end_x = 0.0,
      .high_end_x = high_corner.x,
      .tolerance = 0.5 * small_width,
      .plate_bottom_height = settings.plate == ShearPlateKind::kDrivenBox ? settings.plate_bottom_height
                                                                          : std::numeric_limits<double>::infinity(),
      .plate_speed = settings.top_speed,
  };
  // Under a driven box the liquid ends `kDrivenPlateLiquidDepth` inside the plate, so no cell that holds liquid has
  // its surface in it, and the cells above are air. Under a flat solid the liquid fills the grid.
  const bool has_plate_box = settings.plate == ShearPlateKind::kDrivenBox;
  const double liquid_top_height = settings.plate_bottom_height + kDrivenPlateLiquidDepth;
  const double viscosity_above = settings.ratio;
  SceneParts parts = {
      .test_grid = std::move(*test_grid),
      .solids = std::move(solids),
      .solid_slip_length = std::move(solid_slip_length),
      .free_solids = {},
      .distance_to_surface = has_plate_box ? ComputeDistanceBelowHeight : ComputeDistanceInsideLiquid,
      .surface_context = has_plate_box ? &liquid_top_height : nullptr,
      .given_velocity = ComputeShearEndVelocity,
      .given_velocity_context = &ends,
      .density = 1000.0,
      .viscosity_at =
          [viscosity_above](Vec3 cell_centre) {
            return cell_centre.z < 0.5 ? 1.0 : viscosity_above;
          },
      .step_duration = settings.dt,
      .gravity = 0.0,
  };
  return BuildAssembledScene(std::move(parts));
}

SceneResult BuildViscousScene(const PlanarExtensionSettings& settings) {
  const bool is_valid =
      settings.n >= 2 && IsSizeChangeAllowed(settings.layout, settings.n) && settings.ratio > 0.0 && settings.dt > 0.0;
  if (!is_valid) {
    return BuildBadInput();
  }
  const double small_width = 1.0 / settings.n;
  const int across_cells = settings.layout == SceneLayout::kSameSize ? 2 : 4;
  const GridCells cells = {.x = settings.n, .y = across_cells, .z = settings.n};
  const Vec3 high_corner = ToBoxCorner(cells, small_width);
  // The size change lies at x 0.5: small cells below, big cells above.
  const contact::DomainBox split_box = {
      .low_corner = {},
      .high_corner = {.x = 0.5, .y = high_corner.y, .z = high_corner.z},
  };
  std::expected<grid::TestGrid, pressure::PressureFailure> test_grid =
      BuildLayoutGrid(settings.layout, small_width, cells, split_box);
  if (!test_grid.has_value()) {
    return std::unexpected(test_grid.error());
  }
  const ExtensionBox box = {.high_corner = high_corner, .tolerance = 0.5 * small_width};
  const double viscosity_above = settings.ratio;
  SceneParts parts = {
      .test_grid = std::move(*test_grid),
      .solids = {BuildDomainSolid(high_corner, kAllSidesClosed)},
      .solid_slip_length = {kInfinity},
      .free_solids = {},
      .distance_to_surface = ComputeDistanceInsideLiquid,
      .surface_context = nullptr,
      .given_velocity = ComputeExtensionVelocity,
      .given_velocity_context = &box,
      .density = 1000.0,
      .viscosity_at =
          [viscosity_above](Vec3 cell_centre) {
            return cell_centre.x < 0.5 ? 1.0 : viscosity_above;
          },
      .step_duration = settings.dt,
      .gravity = 0.0,
  };
  return BuildAssembledScene(std::move(parts));
}

SceneResult BuildViscousScene(const LiquidBlockInAirSettings& settings) {
  const bool is_valid = settings.n >= 5 && IsSizeChangeAllowed(settings.layout, settings.n) && settings.dt > 0.0;
  if (!is_valid) {
    return BuildBadInput();
  }
  const double small_width = 1.0 / settings.n;
  const GridCells cells = {.x = settings.n, .y = settings.n, .z = settings.n};
  const Vec3 high_corner = ToBoxCorner(cells, small_width);
  const contact::DomainBox split_box = {
      .low_corner = {},
      .high_corner = {.x = high_corner.x, .y = high_corner.y, .z = 0.5},
  };
  std::expected<grid::TestGrid, pressure::PressureFailure> test_grid =
      BuildLayoutGrid(settings.layout, small_width, cells, split_box);
  if (!test_grid.has_value()) {
    return std::unexpected(test_grid.error());
  }
  // The liquid block [2/n, 1 - 2/n] in x and y and, by default, in z, on the lattice planes of both layouts.
  const LiquidBlock liquid = {
      .low = 2.0 * small_width,
      .low_height = settings.liquid_low_height > 0.0 ? settings.liquid_low_height : 2.0 * small_width,
      .high = static_cast<double>(settings.n - 2) * small_width,
  };
  std::vector<contact::Solid> solids = {BuildDomainSolid(high_corner, kAllSidesClosed)};
  std::vector<double> slip_length = {kInfinity};
  for (const contact::Box& box : settings.solids) {
    contact::Solid free_box = contact::ToSolid(box, kNoMotion, static_cast<std::uint32_t>(solids.size() + 1));
    free_box.reports_reaction = true;
    solids.push_back(free_box);
    slip_length.push_back(0.0);
  }
  SceneParts parts = {
      .test_grid = std::move(*test_grid),
      .solids = std::move(solids),
      .solid_slip_length = std::move(slip_length),
      .free_solids = {},
      .distance_to_surface = ComputeDistanceToLiquidBlock,
      .surface_context = &liquid,
      .given_velocity = nullptr,
      .given_velocity_context = nullptr,
      .density = 1000.0,
      .viscosity_at =
          [](Vec3 /*cell_centre*/) {
            return 1.0;
          },
      .step_duration = settings.dt,
      .gravity = 0.0,
  };
  return BuildAssembledScene(std::move(parts));
}

SceneResult BuildViscousScene(const SyrupColumnSettings& settings) {
  const bool is_valid = settings.cell_width > 0.0 && std::isfinite(settings.cell_width) && settings.viscosity > 0.0
      && settings.density > 0.0 && settings.dt > 0.0;
  if (!is_valid) {
    return BuildBadInput();
  }
  const int across_cells = ComputeWholeCellCount(0.1, settings.cell_width);
  const int high_cells = ComputeWholeCellCount(0.2, settings.cell_width);
  if (across_cells < 0 || high_cells < 0) {
    return BuildBadInput();
  }
  const GridCells cells = {.x = across_cells, .y = across_cells, .z = high_cells};
  const Vec3 high_corner = ToBoxCorner(cells, settings.cell_width);
  // The size change lies at half the height: small cells below, big cells above.
  const contact::DomainBox split_box = {
      .low_corner = {},
      .high_corner = {.x = high_corner.x, .y = high_corner.y, .z = 0.5 * high_corner.z},
  };
  std::expected<grid::TestGrid, pressure::PressureFailure> test_grid =
      BuildLayoutGrid(settings.layout, settings.cell_width, cells, split_box);
  if (!test_grid.has_value()) {
    return std::unexpected(test_grid.error());
  }
  // The domain box closes its sides and bottom; the top is open to the air.
  const contact::ClosedSides open_top = {
      .left = true,
      .right = true,
      .front = true,
      .back = true,
      .bottom = true,
      .top = false,
  };
  const double surface_height = settings.surface_height;
  const double viscosity = settings.viscosity;
  SceneParts parts = {
      .test_grid = std::move(*test_grid),
      .solids = {BuildDomainSolid(high_corner, open_top)},
      .solid_slip_length = {0.0},
      .free_solids = {},
      .distance_to_surface = ComputeDistanceBelowHeight,
      .surface_context = &surface_height,
      .given_velocity = nullptr,
      .given_velocity_context = nullptr,
      .density = settings.density,
      .viscosity_at =
          [viscosity](Vec3 /*cell_centre*/) {
            return viscosity;
          },
      .step_duration = settings.dt,
      .gravity = settings.gravity,
  };
  return BuildAssembledScene(std::move(parts));
}

SceneResult BuildViscousScene(const StretchedLayerSettings& settings) {
  const bool is_valid = settings.viscosity > 0.0 && settings.density > 0.0 && settings.dt > 0.0
      && std::isfinite(settings.stretch_rate) && settings.surface_height > 0.0 && settings.surface_height <= 1.0;
  if (!is_valid) {
    return BuildBadInput();
  }
  constexpr int kCellsAlongX = 16;
  constexpr int kCellsAlongZ = 16;
  constexpr double kCellWidth = 1.0 / kCellsAlongX;
  // A size change needs a channel two big cells across: 4 small cells along y.
  const int cells_along_y = settings.layout == SceneLayout::kSameSize ? 2 : 4;
  const GridCells cells = {.x = kCellsAlongX, .y = cells_along_y, .z = kCellsAlongZ};
  const Vec3 high_corner = ToBoxCorner(cells, kCellWidth);
  // The size change lies at z 0.5: small cells below, big cells above.
  const contact::DomainBox split_box = {
      .low_corner = {},
      .high_corner = {.x = high_corner.x, .y = high_corner.y, .z = 0.5},
  };
  std::expected<grid::TestGrid, pressure::PressureFailure> test_grid =
      BuildLayoutGrid(settings.layout, kCellWidth, cells, split_box);
  if (!test_grid.has_value()) {
    return std::unexpected(test_grid.error());
  }
  // The domain box closes every side but the top, at slip length +infinity: the layer slides on the sides and the
  // bottom, and the air above it is open.
  const contact::ClosedSides open_top = {
      .left = true,
      .right = true,
      .front = true,
      .back = true,
      .bottom = true,
      .top = false,
  };
  const double surface_height = settings.surface_height;
  const double viscosity = settings.viscosity;
  const StretchEnds ends = {
      .rate = settings.stretch_rate,
      .high_end_x = high_corner.x,
      .tolerance = 0.5 * kCellWidth,
  };
  SceneParts parts = {
      .test_grid = std::move(*test_grid),
      .solids = {BuildDomainSolid(high_corner, open_top)},
      .solid_slip_length = {kInfinity},
      .free_solids = {},
      .distance_to_surface = ComputeDistanceBelowHeight,
      .surface_context = &surface_height,
      .given_velocity = ComputeStretchEndVelocity,
      .given_velocity_context = &ends,
      .density = settings.density,
      .viscosity_at =
          [viscosity](Vec3 /*cell_centre*/) {
            return viscosity;
          },
      .step_duration = settings.dt,
      .gravity = 0.0,
  };
  return BuildAssembledScene(std::move(parts));
}

SceneResult BuildViscousScene(const ClosedBoxSettings& settings) {
  const bool is_valid = settings.n >= 1 && settings.w > 0.0 && std::isfinite(settings.w) && settings.density > 0.0
      && settings.viscosity > 0.0 && settings.dt > 0.0;
  if (!is_valid) {
    return BuildBadInput();
  }
  const GridCells cells = {.x = settings.n, .y = settings.n, .z = settings.n};
  const Vec3 high_corner = ToBoxCorner(cells, settings.w);
  std::expected<grid::TestGrid, pressure::PressureFailure> test_grid =
      BuildLayoutGrid(SceneLayout::kSameSize, settings.w, cells, {});
  if (!test_grid.has_value()) {
    return std::unexpected(test_grid.error());
  }
  const double viscosity = settings.viscosity;
  SceneParts parts = {
      .test_grid = std::move(*test_grid),
      .solids = {BuildDomainSolid(high_corner, kAllSidesClosed)},
      .solid_slip_length = {0.0},
      .free_solids = {},
      .distance_to_surface = ComputeDistanceInsideLiquid,
      .surface_context = nullptr,
      .given_velocity = nullptr,
      .given_velocity_context = nullptr,
      .density = settings.density,
      .viscosity_at =
          [viscosity](Vec3 /*cell_centre*/) {
            return viscosity;
          },
      .step_duration = settings.dt,
      .gravity = 0.0,
  };
  return BuildAssembledScene(std::move(parts));
}

// Whether the second cube of `settings` is allowed: inside the box and apart from every side and from the first cube by
// at least two cells (so no channel between two closed faces is one cell across).
bool ComputeIsSecondCubeAllowed(const FloatingCubeSettings& settings, Vec3 high_corner) {
  if (!settings.second_cube.has_value()) {
    return false;
  }
  const CubePlacement second = *settings.second_cube;
  const double second_half_side = 0.5 * second.side;
  const double first_half_side = 0.5 * settings.cube.side;
  const double reach = 2.0 * settings.w;
  const Vec3 second_centre = second.centre;
  const bool is_inside = second.side > 0.0 && second_centre.x - second_half_side >= reach
      && second_centre.x + second_half_side <= high_corner.x - reach && second_centre.y - second_half_side >= reach
      && second_centre.y + second_half_side <= high_corner.y - reach && second_centre.z - second_half_side >= reach
      && second_centre.z + second_half_side <= high_corner.z - reach;
  const double apart = first_half_side + second_half_side + reach;
  const Vec3 first_centre = settings.cube.centre;
  const bool is_apart = std::abs(second_centre.x - first_centre.x) >= apart
      || std::abs(second_centre.y - first_centre.y) >= apart || std::abs(second_centre.z - first_centre.z) >= apart;
  return is_inside && is_apart;
}

// The free cubes of a floating cube scene as ApplyFreeCubes takes them: the first cube, then the second when there is
// one; `first_entry` is the first cube's index in the scene's solids.
std::vector<FreeCubeProperties> BuildFreeCubeList(const FloatingCubeSettings& settings, std::uint32_t first_entry) {
  std::vector<FreeCubeProperties> cubes = {
      {
          .cube = settings.cube,
          .density = settings.densities.cube,
          .gravity = settings.gravity,
          .step_duration = settings.dt,
          .cell_width = settings.w,
          .solid_entry = first_entry,
          .has_solid_flow = true,
      },
  };
  if (settings.second_cube.has_value()) {
    cubes.push_back({
        .cube = *settings.second_cube,
        .density = settings.densities.cube,
        .gravity = settings.gravity,
        .step_duration = settings.dt,
        .cell_width = settings.w,
        .solid_entry = first_entry + 1,
        .has_solid_flow = true,
    });
  }
  return cubes;
}

// The mass and inertia of a uniform cube of side `side` (m) and `density` (kg/m3): the inertia m side^2 / 6 about every
// axis.
pressure::FreeSolidInertia BuildCubeInertia(double side, double density) {
  const double mass = density * side * side * side;
  const double inertia = mass * side * side / 6.0;
  return {
      .mass = mass,
      .inertia_at_start = {
          .xx = inertia,
          .xy = 0.0,
          .xz = 0.0,
          .yx = 0.0,
          .yy = inertia,
          .yz = 0.0,
          .zx = 0.0,
          .zy = 0.0,
          .zz = inertia,
      },
  };
}

// The solid of the second cube: a contact::Box at rest with id `solid_id`, which reports its reaction.
contact::Solid BuildSecondCubeSolid(const CubePlacement& placement, std::uint32_t solid_id) {
  const double half_side = 0.5 * placement.side;
  const contact::Box box = {
      .center = placement.centre,
      .axes = kIdentity,
      .half_size = {.x = half_side, .y = half_side, .z = half_side},
  };
  contact::Solid solid = contact::ToSolid(box, kNoMotion, solid_id);
  solid.reports_reaction = true;
  return solid;
}

// The mass and inertia of the free cubes of a floating cube scene, the first cube then the second when there is one.
std::vector<pressure::FreeSolidInertia> BuildFreeCubeInertias(const FloatingCubeSettings& settings) {
  std::vector<pressure::FreeSolidInertia> inertias = {BuildCubeInertia(settings.cube.side, settings.densities.cube)};
  if (settings.second_cube.has_value()) {
    inertias.push_back(BuildCubeInertia(settings.second_cube->side, settings.densities.cube));
  }
  return inertias;
}

SceneResult BuildViscousScene(const FloatingCubeSettings& settings) {
  const bool is_valid = settings.w > 0.0 && std::isfinite(settings.w) && settings.viscosity > 0.0
      && settings.densities.liquid > 0.0 && settings.densities.cube > 0.0 && settings.cube.side > 0.0
      && settings.dt > 0.0 && std::isfinite(settings.liquid_height) && settings.liquid_height >= 0.0;
  if (!is_valid) {
    return BuildBadInput();
  }
  const GridCells cells = {
      .x = ComputeWholeCellCount(settings.domain.x, settings.w),
      .y = ComputeWholeCellCount(settings.domain.y, settings.w),
      .z = ComputeWholeCellCount(settings.domain.z, settings.w),
  };
  if (cells.x < 0 || cells.y < 0 || cells.z < 0) {
    return BuildBadInput();
  }
  const bool has_open_top = settings.liquid_height > 0.0;
  const bool is_liquid_height_allowed = !has_open_top
      || (!settings.is_in_shear_channel && ComputeWholeCellCount(settings.liquid_height, settings.w) >= 0
          && settings.liquid_height < settings.domain.z);
  if (!is_liquid_height_allowed) {
    return BuildBadInput();
  }
  const Vec3 high_corner = ToBoxCorner(cells, settings.w);
  const double half_side = 0.5 * settings.cube.side;
  const Vec3 centre = settings.cube.centre;
  const bool is_cube_inside = centre.x - half_side > 0.0 && centre.x + half_side < high_corner.x
      && centre.y - half_side > 0.0 && centre.y + half_side < high_corner.y && centre.z - half_side > 0.0
      && centre.z + half_side < high_corner.z;
  if (!is_cube_inside) {
    return BuildBadInput();
  }
  std::expected<grid::TestGrid, pressure::PressureFailure> test_grid =
      BuildLayoutGrid(SceneLayout::kSameSize, settings.w, cells, {});
  if (!test_grid.has_value()) {
    return std::unexpected(test_grid.error());
  }
  const contact::Box cube = {
      .center = centre,
      .axes = kIdentity,
      .half_size = {.x = half_side, .y = half_side, .z = half_side},
  };
  const std::uint32_t cube_id = settings.is_in_shear_channel ? 4 : 2;
  contact::Solid cube_solid = contact::ToSolid(cube, kNoMotion, cube_id);
  cube_solid.reports_reaction = true;
  // The second cube, when there is one: the next solid after the first cube.
  const bool has_second_cube = settings.second_cube.has_value();
  if (has_second_cube && !ComputeIsSecondCubeAllowed(settings, high_corner)) {
    return BuildBadInput();
  }
  const double viscosity = settings.viscosity;
  const double liquid_height = settings.liquid_height;
  contact::ClosedSides box_sides_closed = kAllSidesClosed;
  box_sides_closed.top = !has_open_top;
  std::vector<contact::Solid> solids = {BuildDomainSolid(high_corner, box_sides_closed), cube_solid};
  std::vector<double> solid_slip_length = {0.0, 0.0};
  if (settings.is_in_shear_channel) {
    // The domain box closes the x and y sides only, at slip length +infinity; then the base, the plate and the cube.
    const contact::ClosedSides sides_closed = {
        .left = true,
        .right = true,
        .front = true,
        .back = true,
        .bottom = false,
        .top = false,
    };
    const contact::Box base = {
        .center = {.x = 0.5 * high_corner.x, .y = 0.5 * high_corner.y, .z = -0.5 * kBaseThickness},
        .axes = kIdentity,
        .half_size = {.x = high_corner.x, .y = high_corner.y, .z = 0.5 * kBaseThickness},
    };
    const contact::FlatSolid plate = {
        .point_on_surface = {.x = 0.5 * high_corner.x, .y = 0.5 * high_corner.y, .z = high_corner.z},
        .normal_out_of_solid = {.x = 0.0, .y = 0.0, .z = -1.0},
    };
    const contact::SolidMotion plate_motion = {.linear_velocity = {.x = settings.plate_speed, .y = 0.0, .z = 0.0}};
    contact::Solid plate_solid = contact::ToSolid(plate, plate_motion, 3);
    plate_solid.reports_reaction = true;
    solids =
        {BuildDomainSolid(high_corner, sides_closed), contact::ToSolid(base, kNoMotion, 2), plate_solid, cube_solid};
    solid_slip_length = {kInfinity, 0.0, 0.0, 0.0};
  }
  if (has_second_cube) {
    solids.push_back(BuildSecondCubeSolid(*settings.second_cube, cube_id + 1));
    solid_slip_length.push_back(0.0);
  }
  const ShearEnds ends = {
      .profile = &settings.profile,
      .low_end_x = 0.0,
      .high_end_x = high_corner.x,
      .tolerance = 0.5 * settings.w,
  };
  SceneParts parts = {
      .test_grid = std::move(*test_grid),
      .solids = std::move(solids),
      .solid_slip_length = std::move(solid_slip_length),
      .free_solids = BuildFreeCubeInertias(settings),
      .distance_to_surface = has_open_top ? ComputeDistanceBelowHeight : ComputeDistanceInsideLiquid,
      .surface_context = has_open_top ? &liquid_height : nullptr,
      .given_velocity = settings.is_in_shear_channel ? ComputeShearEndVelocity : nullptr,
      .given_velocity_context = settings.is_in_shear_channel ? &ends : nullptr,
      .density = settings.densities.liquid,
      .viscosity_at =
          [viscosity](Vec3 /*cell_centre*/) {
            return viscosity;
          },
      .step_duration = settings.dt,
      .gravity = settings.gravity,
      // A cube of 8 cells across pushes through 6 x 64 = 384 cell faces, more than the default room of 128.
      .max_free_solid_pushes = 1024,
      .prepare_equation_inputs =
          [settings, cube_entry = settings.is_in_shear_channel ? 3U : 1U](ViscousScene& scene) {
            const std::vector<FreeCubeProperties> cubes = BuildFreeCubeList(settings, cube_entry);
            return ApplyFreeCubes(scene, cubes);
          },
  };
  return BuildAssembledScene(std::move(parts));
}

SceneResult BuildViscousScene(const CoupledTermsSceneSettings& settings) {
  return BuildCoupledTermsScene(settings);
}

SceneResult BuildViscousScene(const SpringyLayerSettings& settings) {
  return BuildSpringyLayerScene(settings);
}

SceneResult BuildViscousScene(const BathLayerSettings& settings) {
  return BuildBathLayerScene(settings);
}

SceneResult BuildViscousScene(const GasColumnSettings& settings) {
  constexpr double kColumnWidth = 0.025;
  const GridCells cells = {.x = 2, .y = 2, .z = 16};
  const Vec3 high_corner = ToBoxCorner(cells, kColumnWidth);
  constexpr double kColumnWaterTop = 0.25;
  // The gas fills the tube above the water: A x (0.4 - 0.25) m.
  const double gas_volume = high_corner.x * high_corner.y * (high_corner.z - kColumnWaterTop);
  return BuildGasBoxScene({
      .high_corner = high_corner,
      .cell_width = kColumnWidth,
      .cells = cells,
      .sides_closed =
          {
              .left = true,
              .right = true,
              .front = true,
              .back = true,
              .bottom = false,
              .top = true,
          },
      .water_bottom_height = 0.05,
      .water_top_height = kColumnWaterTop,
      .dt = settings.dt,
      .density = settings.density,
      .viscosity = settings.viscosity,
      .gravity = settings.gravity,
      .gas_volume = gas_volume,
      .blob_pressure_above_atmosphere = settings.blob_pressure_above_atmosphere,
      .heat_volume_rate = settings.heat_volume_rate,
  });
}

SceneResult BuildViscousScene(const HeatedPocketSettings& settings) {
  const pressure::HeatedPocket pocket = pressure::BuildHeatedPocket();
  const GridCells cells = {
      .x = pressure::kHeatedCellCount.x,
      .y = pressure::kHeatedCellCount.y,
      .z = pressure::kHeatedCellCount.z,
  };
  return BuildGasBoxScene({
      .high_corner = pocket.layout.box.high_corner,
      .cell_width = pressure::kHeatedCellWidth,
      .cells = cells,
      .sides_closed = kAllSidesClosed,
      .water_bottom_height = pocket.layout.water_bottom_height,
      .water_top_height = pocket.layout.water_top_height,
      .dt = settings.dt,
      .density = settings.density,
      .viscosity = settings.viscosity,
      .gravity = settings.gravity,
      .gas_volume = pocket.gas_volume,
      .blob_pressure_above_atmosphere = settings.blob_pressure_above_atmosphere,
      .heat_volume_rate = pocket.heat_volume_rate,
  });
}

SceneResult BuildViscousScene(const DraggedLayerSettings& settings) {
  return BuildDraggedLayerScene(settings);
}

// ---- The scenes of a body in a block of liquid, and of the sheared plate ----

namespace {

constexpr double kBodyPlaneTolerance = 1e-9;  // Cell widths: how far the centre coordinates of a body may differ.

// The material cube of the springy case: every closed face piece with a liquid cell at one end and a solid cell at the
// other (every axis, ascending face place) becomes a blocking-material face and the near face that stands behind it.
// The faces share `total_mass` equally, and each is at the component of `velocity` along its axis before pressure.
// Its geometry carries no flow through the cube (the material is at rest to the geometry), so the coverage of each
// blocking face is 0, as the springy layer's.
std::expected<void, pressure::PressureFailure> ApplyCubeFaces(ViscousScene& scene, double total_mass, Vec3 velocity) {
  const pressure::EquationScene& pressure_scene = *scene.pressure_scene;
  const grid::GridTables tables = pressure_scene.test_grid.grid.tables(RunOn::kCpu);
  const std::size_t face_place_count = std::size_t{tables.block_count} * grid::kFacePlacesPerBlock;
  std::vector<grid::FacePlaceIndex> cube_faces;
  for (std::size_t place = 0; place < face_place_count; ++place) {
    const grid::FacePlaceIndex face{.value = static_cast<std::uint32_t>(place)};
    if (tables.face_piece_kinds[place] != grid::FacePieceKind::kBetweenCells
        || pressure_scene.geometry.face_pieces->data()[place].open_area > 0.0) {
      continue;
    }
    const pressure::CellContent low_content =
        pressure_scene.geometry.cells->data()[grid::FindCellLow(tables, face).value].content;
    const pressure::CellContent high_content =
        pressure_scene.geometry.cells->data()[grid::FindCellHigh(tables, face).value].content;
    const bool is_liquid_beside_solid =
        (low_content == pressure::CellContent::kLiquid && high_content == pressure::CellContent::kSolid)
        || (low_content == pressure::CellContent::kSolid && high_content == pressure::CellContent::kLiquid);
    if (is_liquid_beside_solid) {
      cube_faces.push_back(face);
    }
  }
  if (cube_faces.empty()) {
    return BuildFailureAt(pressure::PressureError::kInternalFault);
  }
  const double face_mass = total_mass / static_cast<double>(cube_faces.size());
  scene.blocking_faces.clear();
  scene.material_faces.clear();
  for (const grid::FacePlaceIndex face : cube_faces) {
    const double face_velocity = math::ComputeAlongAxis(velocity, grid::ToAxis(face));
    const double face_area = grid::ComputeFaceArea(tables, face);
    scene.material_faces.push_back({
        .face_piece_index = face,
        .material_set = 0,
        .face_mass = face_mass,
        .velocity_before_pressure = face_velocity,
        .blocked_area = face_area,
        .coverage_volume_rate = 0.0,
        .blocking_face_index = static_cast<std::uint32_t>(scene.blocking_faces.size()),
    });
    scene.blocking_faces.push_back({
        .face_piece_index = face,
        .material_set = 0,
        .blocked_area = face_area,
        .face_mass = face_mass,
        .velocity_before_pressure = face_velocity,
        .coverage_volume_rate = 0.0,
    });
  }
  return {};
}

SceneResult BuildBoxInLiquidBlockScene(const BoxInLiquidBlockSettings& settings) {
  const int air_layer = settings.air_layer_cells;
  const int across = settings.cells_across;
  const bool is_valid = settings.w > 0.0 && std::isfinite(settings.w) && settings.dt > 0.0 && air_layer >= 1
      && across >= (2 * air_layer) + 3 && settings.density > 0.0 && settings.viscosity > 0.0 && settings.body.side > 0.0
      && settings.body_density > 0.0;
  if (!is_valid) {
    return BuildBadInput();
  }
  const double w = settings.w;
  const GridCells cells = {.x = across, .y = across, .z = across};
  const Vec3 high_corner = ToBoxCorner(cells, w);
  const LiquidCube liquid = {
      .low = static_cast<double>(air_layer) * w,
      .high = static_cast<double>(across - air_layer) * w,
  };
  const double half_side = 0.5 * settings.body.side;
  const Vec3 centre = settings.body.centre;
  // To the geometry the body is the cube [low, high]^3: it lies a cell or more inside the liquid, and its centre has
  // one coordinate on every axis.
  const bool is_body_inside_liquid = centre.x - half_side > liquid.low + w && centre.x + half_side < liquid.high - w
      && std::abs(centre.x - centre.y) < kBodyPlaneTolerance * w
      && std::abs(centre.x - centre.z) < kBodyPlaneTolerance * w;
  if (!is_body_inside_liquid) {
    return BuildBadInput();
  }
  std::expected<grid::TestGrid, pressure::PressureFailure> test_grid =
      BuildLayoutGrid(SceneLayout::kSameSize, w, cells, {});
  if (!test_grid.has_value()) {
    return std::unexpected(test_grid.error());
  }
  std::vector<contact::Solid> solids = {BuildDomainSolid(high_corner, kAllSidesClosed)};
  std::vector<double> solid_slip_length = {kInfinity};
  const LiquidCube body_cube = {.low = centre.x - half_side, .high = centre.x + half_side};
  if (!settings.is_springy) {
    const contact::Box box = {
        .center = centre,
        .axes = kIdentity,
        .half_size = {.x = half_side, .y = half_side, .z = half_side},
    };
    contact::Solid box_solid = contact::ToSolid(box, kNoMotion, 2);
    box_solid.reports_reaction = true;
    solids.push_back(box_solid);
    solid_slip_length.push_back(0.0);
  }
  const double viscosity = settings.viscosity;
  SceneParts parts = {
      .test_grid = std::move(*test_grid),
      .solids = std::move(solids),
      .solid_slip_length = std::move(solid_slip_length),
      .free_solids = {},
      .distance_to_surface = ComputeDistanceToLiquidCube,
      .surface_context = &liquid,
      .given_velocity = nullptr,
      .given_velocity_context = nullptr,
      .material_distance = settings.is_springy ? ComputeDistanceToLiquidCube : nullptr,
      .material_context = settings.is_springy ? &body_cube : nullptr,
      .density = settings.density,
      .viscosity_at =
          [viscosity](Vec3 /*cell_centre*/) {
            return viscosity;
          },
      .step_duration = settings.dt,
      .gravity = 0.0,
      .max_blocking_material_faces = settings.is_springy ? 6U * 64U : 0U,
      .max_sealed_gas_blobs = 0,
      .prepare_equation_inputs = [&settings, w](ViscousScene& scene) -> std::expected<void, pressure::PressureFailure> {
        const double body_mass = settings.body_density * settings.body.side * settings.body.side * settings.body.side;
        if (settings.is_springy) {
          return ApplyCubeFaces(scene, body_mass, settings.body_velocity);
        }
        const std::expected<void, pressure::PressureFailure> applied = ApplyFreeCube(
            scene,
            {
                .cube = settings.body,
                .density = settings.body_density,
                .gravity = 0.0,
                .step_duration = settings.dt,
                .cell_width = w,
                .solid_entry = 1,
                .has_solid_flow = true,
            }
        );
        if (applied.has_value()) {
          scene.free_solid_motion_before_pressure = {
              settings.body_velocity.x,
              settings.body_velocity.y,
              settings.body_velocity.z,
              settings.body_turn_rate.x,
              settings.body_turn_rate.y,
              settings.body_turn_rate.z,
          };
          ApplyFreeSolidFlows(scene);
        }
        return applied;
      },
  };
  return BuildAssembledScene(std::move(parts));
}

// The liquid of the sheared plate: between two y planes, negative inside.
struct BetweenYPlanes {
  double low = 0;  // m.
  double high = 0;  // m.
};

double ComputeDistanceBetweenYPlanes(Vec3 position, const void* context) {
  const BetweenYPlanes& planes = *static_cast<const BetweenYPlanes*>(context);
  return std::max(planes.low - position.y, position.y - planes.high);
}

SceneResult BuildShearedPlateScene(const ShearedPlateSettings& settings) {
  const bool is_valid = settings.cells_along_x >= 2 && settings.cells_across_y >= 2 && settings.cells_along_z >= 2
      && settings.w > 0.0 && std::isfinite(settings.w) && settings.density > 0.0 && settings.viscosity > 0.0
      && std::isfinite(settings.plate_speed) && settings.dt > 0.0;
  if (!is_valid) {
    return BuildBadInput();
  }
  const double w = settings.w;
  const GridCells cells = {.x = settings.cells_along_x, .y = settings.cells_across_y + 2, .z = settings.cells_along_z};
  const Vec3 high_corner = ToBoxCorner(cells, w);
  std::expected<grid::TestGrid, pressure::PressureFailure> test_grid =
      BuildLayoutGrid(SceneLayout::kSameSize, w, cells, {});
  if (!test_grid.has_value()) {
    return std::unexpected(test_grid.error());
  }
  const contact::ClosedSides sides_closed = {
      .left = true,
      .right = true,
      .front = false,
      .back = false,
      .bottom = true,
      .top = false,
  };
  const contact::FlatSolid plate = {
      .point_on_surface = {.x = 0.5 * high_corner.x, .y = 0.5 * high_corner.y, .z = high_corner.z},
      .normal_out_of_solid = {.x = 0.0, .y = 0.0, .z = -1.0},
  };
  const contact::SolidMotion plate_motion = {.linear_velocity = {.x = settings.plate_speed, .y = 0.0, .z = 0.0}};
  contact::Solid plate_solid = contact::ToSolid(plate, plate_motion, 2);
  plate_solid.reports_reaction = true;
  const ShearEnds ends = {
      .profile = &settings.profile,
      .low_end_x = 0.0,
      .high_end_x = high_corner.x,
      .tolerance = 0.5 * w,
  };
  const BetweenYPlanes liquid = {.low = w, .high = high_corner.y - w};
  const double viscosity = settings.viscosity;
  SceneParts parts = {
      .test_grid = std::move(*test_grid),
      .solids = {BuildDomainSolid(high_corner, sides_closed), plate_solid},
      .solid_slip_length = {0.0, 0.0},
      .free_solids = {},
      .distance_to_surface = ComputeDistanceBetweenYPlanes,
      .surface_context = &liquid,
      .given_velocity = ComputeShearEndVelocity,
      .given_velocity_context = &ends,
      .density = settings.density,
      .viscosity_at =
          [viscosity](Vec3 /*cell_centre*/) {
            return viscosity;
          },
      .step_duration = settings.dt,
      .gravity = 0.0,
  };
  return BuildAssembledScene(std::move(parts));
}

// ---- The scene of the inclined shear ----

constexpr double kInclinedCellWidth = 1.0 / 32.0;  // m.
constexpr double kInclinedPlateThickness = 0.25;  // m, of every box.
// m, how far inside each plate the surface of the liquid lies: past the cells that a plate cuts, so no cell with liquid
// has its surface in it.
constexpr double kInclinedLiquidDepth = 0.125;
constexpr double kInclinedBoxRun = 2.0;  // m, the length along t of each end box: past the domain.
constexpr double kInclinedHalfBoxWidth = 0.25;  // m, half the extent of a box in y: past the domain.
// A point of the lower plate's liquid side, m, world: the origin of the plates' frame (a along t, height along n).
constexpr Vec3 kInclinedLowerPoint = {.x = 0.5, .y = 0.0625, .z = 0.375};
constexpr Vec3 kInclinedNormal = {.x = -kInclinedTiltSine, .y = 0.0, .z = kInclinedTiltCosine};
constexpr Vec3 kInclinedTangent = {.x = kInclinedTiltCosine, .y = 0.0, .z = kInclinedTiltSine};

// The distance of `position` from the plane of the lower plate's liquid side, along n (m): 0 on that plane,
// `kInclinedPlateSpacing` on the upper plate's.
double ComputeInclinedHeight(Vec3 position) {
  return math::Dot(position - kInclinedLowerPoint, kInclinedNormal);
}

// The distance to the surface of the liquid of the inclined shear: negative in the strip between the plates and
// `kInclinedLiquidDepth` into each plate.
double ComputeDistanceInInclinedStrip(Vec3 position, const void* /*context*/) {
  const double height = ComputeInclinedHeight(position);
  return std::max(-(height + kInclinedLiquidDepth), height - kInclinedPlateSpacing - kInclinedLiquidDepth);
}

// What the given velocity of the inclined shear reads.
struct InclinedGivenVelocity {
  InclinedShearSettings settings;
  double high_end_x = 0;  // m.
  double tolerance = 0;  // m.
  // No unit: the factor on the velocity given at the high x end, found by BuildInclinedShearScene.
  double high_end_scale = 1;
};

// The integral of min(max(height / kInclinedPlateSpacing, 0), 1) over heights from 0 to `height` (m): the share of the
// plate speed that the profile reaches, summed along n.
double ComputeProfileIntegral(double height) {
  if (height <= 0.0) {
    return 0.0;
  }
  if (height <= kInclinedPlateSpacing) {
    return 0.5 * height * height / kInclinedPlateSpacing;
  }
  return (0.5 * kInclinedPlateSpacing) + (height - kInclinedPlateSpacing);
}

// The solid normal velocity at a face, along the face's axis. At an X face of an x end, which the domain box closes
// whole: the mean over the face of the profile held at 0 below the lower plate and at the plate's speed above the upper
// one, so the plate's part of the face carries the plate's velocity and the liquid's part the linear profile (the mean
// over the blocked part, as pressure's geometry reads it). At any other face: the velocity of the plate that the
// face's centre is nearer to along n, 0 for the lower plate, which is the velocity of the part of the face that a plate
// covers.
double ComputeInclinedGivenVelocity(Vec3 face_position, Axis axis, const void* context) {
  const InclinedGivenVelocity& given = *static_cast<const InclinedGivenVelocity*>(context);
  const double height = ComputeInclinedHeight(face_position);
  const bool is_at_end =
      std::abs(face_position.x) <= given.tolerance || std::abs(face_position.x - given.high_end_x) <= given.tolerance;
  if (axis == Axis::kX && is_at_end) {
    // The face spans a cell width along z at fixed x and y: its heights along n run over cos 30 cell widths.
    const double half_span = 0.5 * kInclinedTiltCosine * kInclinedCellWidth;
    const double low_integral = ComputeProfileIntegral(height - half_span);
    const double high_integral = ComputeProfileIntegral(height + half_span);
    const double mean_share = (high_integral - low_integral) / (2.0 * half_span);
    const bool is_high_end = std::abs(face_position.x - given.high_end_x) <= given.tolerance;
    const double end_scale = is_high_end ? given.high_end_scale : 1.0;
    return end_scale * mean_share * given.settings.plate_speed * kInclinedTangent.x;
  }
  const bool is_nearer_upper_plate = height > 0.5 * kInclinedPlateSpacing;
  return is_nearer_upper_plate ? given.settings.plate_speed * math::ComputeAlongAxis(kInclinedTangent, axis) : 0.0;
}

// Where an inclined box lies: its liquid side is the plane at `liquid_height` along n (m), it is thick
// `kInclinedPlateThickness` away from the liquid on the side `outward` (+1 or -1) along n, and it runs along t from
// `low_along` to `high_along` (m, from the frame's origin).
struct InclinedBoxPlacement {
  double low_along = 0;
  double high_along = 0;
  double liquid_height = 0;
  double outward = 0;
};

contact::Box BuildInclinedBox(const InclinedBoxPlacement& placement) {
  const double low_along = placement.low_along;
  const double high_along = placement.high_along;
  const double liquid_height = placement.liquid_height;
  const double outward = placement.outward;
  const double along_centre = 0.5 * (low_along + high_along);
  const double height_centre = liquid_height + (outward * 0.5 * kInclinedPlateThickness);
  return {
      .center = kInclinedLowerPoint + (along_centre * kInclinedTangent) + (height_centre * kInclinedNormal),
      .axes =
          {
              .xx = kInclinedTangent.x,
              .xy = 0.0,
              .xz = kInclinedNormal.x,
              .yx = 0.0,
              .yy = 1.0,
              .yz = 0.0,
              .zx = kInclinedTangent.z,
              .zy = 0.0,
              .zz = kInclinedNormal.z,
          },
      .half_size =
          {.x = 0.5 * (high_along - low_along), .y = kInclinedHalfBoxWidth, .z = 0.5 * kInclinedPlateThickness},
  };
}

// Builds the scene once with the velocity given at the high x end scaled by `high_end_scale`.
SceneResult BuildInclinedShearWithEndScale(const InclinedShearSettings& settings, double high_end_scale) {
  const bool is_valid = settings.dt > 0.0 && std::isfinite(settings.plate_speed);
  if (!is_valid) {
    return BuildBadInput();
  }
  const GridCells cells = {.x = 32, .y = 4, .z = 32};
  const Vec3 high_corner = ToBoxCorner(cells, kInclinedCellWidth);
  std::expected<grid::TestGrid, pressure::PressureFailure> test_grid =
      BuildLayoutGrid(SceneLayout::kSameSize, kInclinedCellWidth, cells, {});
  if (!test_grid.has_value()) {
    return std::unexpected(test_grid.error());
  }
  const contact::ClosedSides sides_closed = {
      .left = true,
      .right = true,
      .front = true,
      .back = true,
      .bottom = false,
      .top = false,
  };
  // The middle box is centred, along t, where the upper liquid plane crosses x 0.5.
  const double middle_centre = kInclinedPlateSpacing * kInclinedTiltSine / kInclinedTiltCosine;
  const double middle_low = middle_centre - (0.5 * kInclinedMiddleBoxLength);
  const double middle_high = middle_centre + (0.5 * kInclinedMiddleBoxLength);
  const contact::SolidMotion plate_motion = {
      .linear_velocity = settings.plate_speed * kInclinedTangent,
  };
  std::vector<contact::Solid> solids = {
      BuildDomainSolid(high_corner, sides_closed),
      contact::ToSolid(
          BuildInclinedBox({
              .low_along = -kInclinedBoxRun,
              .high_along = kInclinedBoxRun,
              .liquid_height = 0.0,
              .outward = -1.0,
          }),
          kNoMotion,
          2
      ),
  };
  const std::array<contact::Box, 3> upper_boxes = {
      BuildInclinedBox({
          .low_along = middle_low - kInclinedBoxRun,
          .high_along = middle_low,
          .liquid_height = kInclinedPlateSpacing,
          .outward = 1.0,
      }),
      BuildInclinedBox({
          .low_along = middle_low,
          .high_along = middle_high,
          .liquid_height = kInclinedPlateSpacing,
          .outward = 1.0,
      }),
      BuildInclinedBox({
          .low_along = middle_high,
          .high_along = middle_high + kInclinedBoxRun,
          .liquid_height = kInclinedPlateSpacing,
          .outward = 1.0,
      }),
  };
  std::uint32_t solid_id = 3;
  for (const contact::Box& upper_box : upper_boxes) {
    contact::Solid driven = contact::ToSolid(upper_box, plate_motion, solid_id);
    driven.reports_reaction = true;
    solids.push_back(driven);
    ++solid_id;
  }
  const InclinedGivenVelocity given = {
      .settings = settings,
      .high_end_x = high_corner.x,
      .tolerance = 0.5 * kInclinedCellWidth,
      .high_end_scale = high_end_scale,
  };
  SceneParts parts = {
      .test_grid = std::move(*test_grid),
      .solids = std::move(solids),
      .solid_slip_length = {kInfinity, 0.0, 0.0, 0.0, 0.0},
      .free_solids = {},
      .distance_to_surface = ComputeDistanceInInclinedStrip,
      .surface_context = nullptr,
      .given_velocity = ComputeInclinedGivenVelocity,
      .given_velocity_context = &given,
      .density = 1000.0,
      .viscosity_at =
          [](Vec3 /*cell_centre*/) {
            return 1.0;
          },
      .step_duration = settings.dt,
      .gravity = 0.0,
  };
  return BuildAssembledScene(std::move(parts));
}

// The sealed blob's leftover rate of a build of the inclined shear scene (m3/s): its incompatible_volume_rate when the
// build passed, the rate pressure's sealed volume check reported when it failed on it; none for any other failure.
std::optional<double> FindInclinedLeftoverRate(const SceneResult& scene) {
  if (scene.has_value()) {
    const std::span<const pressure::PressureBlob> blobs = (*scene)->equations.blobs;
    if (blobs.size() != 1) {
      return std::nullopt;
    }
    return blobs[0].incompatible_volume_rate;
  }
  if (scene.error().error == pressure::PressureError::kSealedBlobVolumeMismatch) {
    return scene.error().magnitude;
  }
  return std::nullopt;
}

// Builds the inclined shear scene. The plane of a plate cuts the cells in steps, and the plate's crossed cells and the
// two x ends do not balance exactly: the liquid between the plates is one sealed body (the plates and the closed x and
// y sides bound it), and its net inflow, the sum of what the given faces and the plates' blocked parts push in, must be
// 0 within pressure's volume error limit. At 30 degrees the plates rise 0.577 m = 18.475 cells between the x ends, not
// a whole number of cells, and the net inflow is -2.6e-5 m3/s against the 7.8e-3 m3/s through an end and a limit of
// 7e-7 m3/s. So the velocity given at the high x end is scaled until the leftover is round-off: the leftover is linear
// in the scale, so the first round moves the scale by the leftover over the flow through that end and each later round
// by the secant of the last two builds, until a round no longer halves the leftover (the build before it is kept).
SceneResult BuildInclinedShearScene(const InclinedShearSettings& settings) {
  constexpr int kMaxScaleRounds = 12;
  // m3/s, the flow of the linear profile through one x end: the mean of the speed along x over the height between the
  // plates, cos 30 x plate_speed / 2, times the end's area, `kInclinedPlateSpacing` / cos 30 x the domain's width in y.
  const double end_flow = 0.5 * settings.plate_speed * kInclinedPlateSpacing * kInclinedDomainWidthY;
  double high_end_scale = 1.0;
  SceneResult scene = BuildInclinedShearWithEndScale(settings, high_end_scale);
  std::optional<double> leftover_rate = FindInclinedLeftoverRate(scene);
  if (!(end_flow > 0.0)) {
    return scene;
  }
  // m3/s per unit of scale: a larger flow given at the high end, which flows out, lowers the net inflow by end_flow.
  double leftover_per_scale = -end_flow;
  for (int scale_round = 1; scale_round < kMaxScaleRounds; ++scale_round) {
    const bool is_balanced = leftover_rate.has_value() && *leftover_rate == 0.0;
    if (!leftover_rate.has_value() || is_balanced) {
      break;
    }
    const double next_scale = high_end_scale - (*leftover_rate / leftover_per_scale);
    SceneResult next_scene = BuildInclinedShearWithEndScale(settings, next_scale);
    const std::optional<double> next_leftover_rate = FindInclinedLeftoverRate(next_scene);
    const bool is_halved =
        next_leftover_rate.has_value() && std::abs(*next_leftover_rate) <= 0.5 * std::abs(*leftover_rate);
    if (!is_halved) {
      break;
    }
    leftover_per_scale = (*next_leftover_rate - *leftover_rate) / (next_scale - high_end_scale);
    high_end_scale = next_scale;
    leftover_rate = next_leftover_rate;
    scene = std::move(next_scene);
  }
  return scene;
}

}  // namespace

Vec3 ComputeInclinedShearVelocity(const InclinedShearSettings& settings, Vec3 position) {
  const double along_normal = std::clamp(ComputeInclinedHeight(position) / kInclinedPlateSpacing, 0.0, 1.0);
  return (along_normal * settings.plate_speed) * kInclinedTangent;
}

SceneResult BuildViscousScene(const BoxInLiquidBlockSettings& settings) {
  return BuildBoxInLiquidBlockScene(settings);
}

SceneResult BuildViscousScene(const ShearedPlateSettings& settings) {
  return BuildShearedPlateScene(settings);
}

SceneResult BuildViscousScene(const InclinedShearSettings& settings) {
  return BuildInclinedShearScene(settings);
}

// ---- The scenes of the round solids ----

namespace {

// m, how far the fixed boxes of the rotating cylinder reach below z 0 and above the domain's top.
constexpr double kCylinderBoxOverhang = 0.05;
constexpr double kInertiaOfSolidSphere = 0.4;  // I = 0.4 m r^2.

// What the cylinder's given velocity reads: the cylinder, and how far from its surface a face centre still reads it.
struct CylinderGivenVelocity {
  contact::Solid cylinder;
  double reach = 0;  // m.
};

// The cylinder's surface velocity along +axis at a face whose centre lies within `reach` of the cylinder's surface,
// else 0: the faces that the cylinder closes in part take the cylinder's speed, every face farther away is not the
// cylinder's.
double ComputeCylinderGivenVelocity(Vec3 face_position, Axis axis, const void* context) {
  const CylinderGivenVelocity& given = *static_cast<const CylinderGivenVelocity*>(context);
  const contact::Solid& cylinder = given.cylinder;
  const double distance =
      contact::ComputeDistanceToSolid(cylinder, cylinder.pose_at_step_start, face_position).distance;
  if (!(distance <= given.reach)) {
    return 0.0;
  }
  const Vec3 velocity = contact::ComputeSolidVelocity(cylinder, cylinder.pose_at_step_start, face_position);
  return math::ComputeAlongAxis(velocity, axis);
}

// Gives each face piece of `scene` that the cylinder of `given` blocks in part, and whose centre lies within
// given.reach of the cylinder's surface, the cylinder's velocity along the piece's axis at the centroid of its blocked
// part, (A c - A_open c_open) / A_blocked, in both arrays (the solid normal velocity and the velocity before pressure),
// and the geometry's solid_volume_rate A_blocked times that velocity. A piece blocks in part when its open area is
// above 0 and its blocked area above kSolidPlaneTolerance of its area; a closed piece keeps the velocity at its centre,
// the centroid of its blocked part.
// Why: a turn's velocity is linear in position, so the flow through the blocked part is A_blocked times the velocity at
//   the part's centroid exactly. Read at the piece's centre, it is off by A_blocked omega x (centroid - centre), which
//   leaves a solid inflow in the cells the cylinder cuts where the exact one is 0.
// Requires: the scene's geometry is built and its equations are not (they read the solid_volume_rate).
void ApplyCylinderBlockedPartVelocity(ViscousScene& scene, const CylinderGivenVelocity& given) {
  pressure::EquationScene& pressure_scene = *scene.pressure_scene;
  const grid::GridTables tables = pressure_scene.test_grid.grid.tables(RunOn::kCpu);
  const std::size_t face_place_count = std::size_t{tables.block_count} * grid::kFacePlacesPerBlock;
  pressure::FacePieceGeometry* pieces =
      pressure::ToPressureArrays(*pressure_scene.held.buffers).face_piece_geometry.data();
  const pressure::FacePieceCentre* centres = pressure_scene.geometry.face_piece_centres->data();
  double* solid_normal_velocity = pressure_scene.solid.stored->solid_normal_velocity.data();
  double* velocity_before_pressure = pressure_scene.arrays.velocity_before_pressure.data();
  const contact::Solid& cylinder = given.cylinder;
  for (std::size_t place = 0; place < face_place_count; ++place) {
    if (tables.face_piece_kinds[place] == grid::FacePieceKind::kNotAPiece) {
      continue;
    }
    const grid::FacePlaceIndex face{.value = static_cast<std::uint32_t>(place)};
    const Vec3 centre = grid::ComputeFacePosition(tables, face);
    const double distance = contact::ComputeDistanceToSolid(cylinder, cylinder.pose_at_step_start, centre).distance;
    const bool is_in_reach = distance <= given.reach;
    const double piece_area = grid::ComputeFaceArea(tables, face);
    const double open_area = pieces[place].open_area;
    const double blocked_area = piece_area - open_area;
    const bool is_blocked_in_part = open_area > 0.0 && blocked_area > kSolidPlaneTolerance * piece_area;
    if (!is_in_reach || !is_blocked_in_part) {
      continue;
    }
    const Vec3 open_centre = centres[place].liquid_covered_open_centre;
    const Vec3 blocked_centroid = (1.0 / blocked_area) * ((piece_area * centre) - (open_area * open_centre));
    const Vec3 velocity = contact::ComputeSolidVelocity(cylinder, cylinder.pose_at_step_start, blocked_centroid);
    const double velocity_along_axis = math::ComputeAlongAxis(velocity, grid::ToAxis(face));
    solid_normal_velocity[place] = velocity_along_axis;
    velocity_before_pressure[place] = velocity_along_axis;
    pieces[place].solid_volume_rate = blocked_area * velocity_along_axis;
  }
}

// The fixed box with corners `low` and `high` (m, world), axes the world's.
contact::Box BuildBoxBetween(Vec3 low, Vec3 high) {
  return {
      .center = 0.5 * (low + high),
      .axes = kIdentity,
      .half_size = 0.5 * (high - low),
  };
}

SceneResult BuildRotatingCylinderScene(const RotatingCylinderSettings& settings) {
  const double half_width = settings.outer_half_width;
  const double thickness = kRotatingCylinderBoxThickness;
  const bool is_valid = settings.cell_width > 0.0 && std::isfinite(settings.cell_width) && settings.dt > 0.0
      && std::isfinite(settings.angular_speed) && settings.inner_radius > 0.0 && settings.inner_radius < half_width
      && settings.cylinder_half_height > 0.0;
  if (!is_valid) {
    return BuildBadInput();
  }
  const int cells_across = ComputeWholeCellCount(2.0 * half_width, settings.cell_width);
  const int cells_along_z = ComputeWholeCellCount(settings.height, settings.cell_width);
  if (cells_across < 0 || cells_along_z < 0) {
    return BuildBadInput();
  }
  const Vec3 low_corner = {.x = -half_width, .y = -half_width, .z = 0.0};
  const Vec3 high_corner = {.x = half_width, .y = half_width, .z = settings.height};
  std::expected<grid::TestGrid, pressure::PressureFailure> test_grid = ToPressureResult(
      pressure::BuildBoxGrid(
          RunOn::kCpu,
          low_corner,
          settings.cell_width,
          {.x = cells_across, .y = cells_across, .z = cells_along_z}
      )
  );
  if (!test_grid.has_value()) {
    return std::unexpected(test_grid.error());
  }
  // Solid 1: the domain box closes the bottom and the top; the fixed boxes close the four sides.
  const contact::ClosedSides ends_closed = {
      .left = false,
      .right = false,
      .front = false,
      .back = false,
      .bottom = true,
      .top = true,
  };
  const double box_low_z = -kCylinderBoxOverhang;
  const double box_high_z = settings.height + kCylinderBoxOverhang;
  const double outer = half_width + thickness;
  const std::array<contact::Box, kRotatingCylinderFixedBoxCount> fixed_boxes = {
      BuildBoxBetween({.x = half_width, .y = -outer, .z = box_low_z}, {.x = outer, .y = outer, .z = box_high_z}),
      BuildBoxBetween({.x = -outer, .y = -outer, .z = box_low_z}, {.x = -half_width, .y = outer, .z = box_high_z}),
      BuildBoxBetween(
          {.x = -half_width, .y = half_width, .z = box_low_z},
          {.x = half_width, .y = outer, .z = box_high_z}
      ),
      BuildBoxBetween(
          {.x = -half_width, .y = -outer, .z = box_low_z},
          {.x = half_width, .y = -half_width, .z = box_high_z}
      ),
  };
  const contact::DomainBox domain_box = {.low_corner = low_corner, .high_corner = high_corner, .closed = ends_closed};
  std::vector<contact::Solid> solids = {contact::ToSolid(domain_box, 1)};
  std::uint32_t solid_id = 2;
  for (const contact::Box& fixed_box : fixed_boxes) {
    solids.push_back(contact::ToSolid(fixed_box, kNoMotion, solid_id));
    ++solid_id;
  }
  const contact::Cylinder cylinder_shape = {
      .center = {.x = 0.0, .y = 0.0, .z = 0.5 * settings.height},
      .axis = {.x = 0.0, .y = 0.0, .z = 1.0},
      .radius = settings.inner_radius,
      .half_height = settings.cylinder_half_height,
  };
  const contact::SolidMotion turn = {.angular_velocity = {.x = 0.0, .y = 0.0, .z = settings.angular_speed}};
  contact::Solid cylinder = contact::ToSolid(cylinder_shape, turn, solid_id);
  cylinder.reports_reaction = true;
  solids.push_back(cylinder);
  const CylinderGivenVelocity given = {.cylinder = cylinder, .reach = settings.cell_width};
  SceneParts parts = {
      .test_grid = std::move(*test_grid),
      .solids = std::move(solids),
      .solid_slip_length = {kInfinity, 0.0, 0.0, 0.0, 0.0, 0.0},
      .free_solids = {},
      .distance_to_surface = ComputeDistanceInsideLiquid,
      .surface_context = nullptr,
      .given_velocity = ComputeCylinderGivenVelocity,
      .given_velocity_context = &given,
      .density = 1000.0,
      .viscosity_at =
          [](Vec3 /*cell_centre*/) {
            return 1.0;
          },
      .step_duration = settings.dt,
      .gravity = 0.0,
      .prepare_equation_inputs = [&given](ViscousScene& built) -> std::expected<void, pressure::PressureFailure> {
        ApplyCylinderBlockedPartVelocity(built, given);
        return {};
      },
  };
  return BuildAssembledScene(std::move(parts));
}

// Gives the settling sphere's scene its free solid: the mass and the inertia (0.4 m r^2) of the sphere, its record for
// the rate points, its motion before pressure (-g dt on Vz), its entry in the free spheres and the pushes of the cells.
// Each face piece between cells whose blocked area (area less open area) is above 0 and whose centre lies within
// the radius plus a cell diagonal of the sphere's centre adds, to the push of each end that has an equation, the force
// per pressure blocked area x the direction from that cell to the other end, and its torque about the centre: the area
// vector of the surface in the cell. The pushes go in ascending equation index, as pressure expects; the flow of the
// motion before pressure goes into the geometry.
std::expected<void, pressure::PressureFailure>
ApplySettlingSphere(ViscousScene& scene, const SettlingSphereSettings& settings) {
  pressure::EquationScene& pressure_scene = *scene.pressure_scene;
  const grid::StaggeredGrid& staggered_grid = pressure_scene.test_grid.grid;
  const grid::GridTables tables = staggered_grid.tables(RunOn::kCpu);
  const double radius = settings.radius;
  const double volume = 4.0 * std::numbers::pi * radius * radius * radius / 3.0;
  const double mass = settings.sphere_density * volume;
  const double inertia = kInertiaOfSolidSphere * mass * radius * radius;
  const Mat3 inertia_at_start = {
      .xx = inertia,
      .xy = 0.0,
      .xz = 0.0,
      .yx = 0.0,
      .yy = inertia,
      .yz = 0.0,
      .zx = 0.0,
      .zy = 0.0,
      .zz = inertia,
  };
  const double middle = 0.5 * settings.box_side;
  const Vec3 centre = {.x = middle, .y = middle, .z = middle};
  pressure_scene.arrays.free_solids = {{.mass = mass, .inertia_at_start = inertia_at_start}};
  const FreeSolidForViscousSolve free_solid = {
      .mass = mass,
      .inertia_at_start = inertia_at_start,
      .origin_at_start = centre,
      .solid_entry = static_cast<std::uint32_t>(kSettlingSphereEntry),
  };
  scene.free_solids = {free_solid};
  scene.free_solid_motion_before_pressure = {0.0, 0.0, -settings.gravity * settings.dt, 0.0, 0.0, 0.0};
  scene.free_spheres = {{.centre = centre, .radius = radius, .free_solid_index = 0}};
  std::optional<pressure::HeldCellValues<std::uint32_t>> equation_of_cell =
      pressure::BuildHeldCellValues<std::uint32_t>(staggered_grid, 0);
  if (!equation_of_cell.has_value()) {
    return BuildFailureAt(pressure::PressureError::kOutOfMemory);
  }
  const std::expected<std::uint32_t, pressure::PressureFailure> equation_count =
      pressure::ComputeEquationIndexes(pressure_scene.geometry, staggered_grid.all_blocks(), equation_of_cell->values);
  if (!equation_count.has_value()) {
    return std::unexpected(equation_count.error());
  }
  std::vector<pressure::FreeSolidPush> push_of_equation(*equation_count);
  std::vector<bool> has_push(*equation_count, false);
  const double reach = radius + (scene.smallest_cell_width * std::numbers::sqrt3);
  const std::size_t face_place_count = std::size_t{tables.block_count} * grid::kFacePlacesPerBlock;
  for (std::size_t place = 0; place < face_place_count; ++place) {
    const grid::FacePlaceIndex face{.value = static_cast<std::uint32_t>(place)};
    if (tables.face_piece_kinds[place] != grid::FacePieceKind::kBetweenCells) {
      continue;
    }
    const double blocked_area =
        grid::ComputeFaceArea(tables, face) - pressure_scene.geometry.face_pieces->data()[place].open_area;
    const Vec3 face_centre = grid::ComputeFacePosition(tables, face);
    const Vec3 offset = face_centre - centre;
    if (!(blocked_area > 0.0) || std::sqrt(math::Dot(offset, offset)) > reach) {
      continue;
    }
    const Vec3 along_axis = math::UnitVector(grid::ToAxis(face));
    const std::array<std::pair<grid::CellPlaceIndex, double>, 2> ends = {
        std::pair{grid::FindCellLow(tables, face), 1.0},
        std::pair{grid::FindCellHigh(tables, face), -1.0},
    };
    for (const auto& [end_cell, direction_sign] : ends) {
      const std::uint32_t equation = equation_of_cell->values.data()[end_cell.value];
      if (equation == pressure::kNoEquation) {
        continue;
      }
      const Vec3 force = (blocked_area * direction_sign) * along_axis;
      pressure::FreeSolidPush& push = push_of_equation[equation];
      push.force_per_pressure = push.force_per_pressure + force;
      push.torque_per_pressure = push.torque_per_pressure + math::Cross(offset, force);
      has_push[equation] = true;
    }
  }
  std::vector<pressure::FreeSolidPush> pushes;
  for (std::uint32_t equation = 0; equation < *equation_count; ++equation) {
    if (has_push[equation]) {
      pushes.push_back({
          .solid_index = 0,
          .equation_index = equation,
          .force_per_pressure = push_of_equation[equation].force_per_pressure,
          .torque_per_pressure = push_of_equation[equation].torque_per_pressure,
      });
    }
  }
  pressure_scene.arrays.free_solid_pushes = std::move(pushes);
  ApplyFreeSolidFlows(scene);
  return {};
}

SceneResult BuildSettlingSphereScene(const SettlingSphereSettings& settings) {
  const bool is_valid = settings.cell_width > 0.0 && std::isfinite(settings.cell_width) && settings.radius > 0.0
      && settings.viscosity > 0.0 && settings.liquid_density > 0.0 && settings.sphere_density > 0.0 && settings.dt > 0.0
      && std::isfinite(settings.gravity);
  if (!is_valid) {
    return BuildBadInput();
  }
  const int cells_across = ComputeWholeCellCount(settings.box_side, settings.cell_width);
  // The sphere's surface lies at least two cells from every side: a channel one cell across closes whole.
  if (cells_across < 0 || settings.radius + (2.0 * settings.cell_width) > 0.5 * settings.box_side) {
    return BuildBadInput();
  }
  const GridCells cells = {.x = cells_across, .y = cells_across, .z = cells_across};
  std::expected<grid::TestGrid, pressure::PressureFailure> test_grid =
      BuildLayoutGrid(SceneLayout::kSameSize, settings.cell_width, cells, {});
  if (!test_grid.has_value()) {
    return std::unexpected(test_grid.error());
  }
  const Vec3 high_corner = ToBoxCorner(cells, settings.cell_width);
  const double middle = 0.5 * settings.box_side;
  const contact::Sphere sphere_shape = {.center = {.x = middle, .y = middle, .z = middle}, .radius = settings.radius};
  contact::Solid sphere = contact::ToSolid(sphere_shape, kNoMotion, 2);
  sphere.reports_reaction = true;
  const double viscosity = settings.viscosity;
  SceneParts parts = {
      .test_grid = std::move(*test_grid),
      .solids = {BuildDomainSolid(high_corner, kAllSidesClosed), sphere},
      .solid_slip_length = {0.0, 0.0},
      .free_solids = {},
      .distance_to_surface = ComputeDistanceInsideLiquid,
      .surface_context = nullptr,
      .density = settings.liquid_density,
      .viscosity_at =
          [viscosity](Vec3 /*cell_centre*/) {
            return viscosity;
          },
      .step_duration = settings.dt,
      .gravity = settings.gravity,
      .max_free_solid_pushes = 1024,
      .prepare_equation_inputs =
          [settings](ViscousScene& scene) {
            return ApplySettlingSphere(scene, settings);
          },
  };
  return BuildAssembledScene(std::move(parts));
}

}  // namespace

SceneResult BuildViscousScene(const RotatingCylinderSettings& settings) {
  return BuildRotatingCylinderScene(settings);
}

SceneResult BuildViscousScene(const SettlingSphereSettings& settings) {
  return BuildSettlingSphereScene(settings);
}

void ApplyDraggedLayerEnds(ViscousScene& scene, const std::function<double(double height)>& profile) {
  pressure::EquationScene& pressure_scene = *scene.pressure_scene;
  const grid::GridTables tables = pressure_scene.test_grid.grid.tables(RunOn::kCpu);
  const std::size_t face_place_count = std::size_t{tables.block_count} * grid::kFacePlacesPerBlock;
  pressure::FacePieceGeometry* pieces =
      pressure::ToPressureArrays(*pressure_scene.held.buffers).face_piece_geometry.data();
  // The scene's length: the largest x of an X face piece.
  double length = 0.0;
  for (std::size_t place = 0; place < face_place_count; ++place) {
    const grid::FacePlaceIndex face{.value = static_cast<std::uint32_t>(place)};
    if (tables.face_piece_kinds[place] != grid::FacePieceKind::kNotAPiece && grid::ToAxis(face) == Axis::kX) {
      length = std::max(length, grid::ComputeFacePosition(tables, face).x);
    }
  }
  for (std::size_t place = 0; place < face_place_count; ++place) {
    const grid::FacePlaceIndex face{.value = static_cast<std::uint32_t>(place)};
    if (tables.face_piece_kinds[place] == grid::FacePieceKind::kNotAPiece || grid::ToAxis(face) != Axis::kX) {
      continue;
    }
    const Vec3 centre = grid::ComputeFacePosition(tables, face);
    if (!ComputeIsDraggedLayerEnd(centre, length)) {
      continue;
    }
    const double velocity = profile(centre.z);
    pressure_scene.arrays.velocity_before_pressure.data()[place] = velocity;
    pieces[place].solid_volume_rate = grid::ComputeFaceArea(tables, face) * velocity;
  }
}

namespace {

// The motion of free solid `free_solid_index` before pressure: its linear velocity and its turn rate.
contact::SolidMotion FindMotionBeforePressure(const ViscousScene& scene, std::uint32_t free_solid_index) {
  const std::size_t first_motion_value = std::size_t{6} * free_solid_index;
  const std::vector<double>& motion = scene.free_solid_motion_before_pressure;
  return {
      .linear_velocity =
          {
              .x = motion[first_motion_value],
              .y = motion[first_motion_value + 1],
              .z = motion[first_motion_value + 2],
          },
      .angular_velocity = {
          .x = motion[first_motion_value + 3],
          .y = motion[first_motion_value + 4],
          .z = motion[first_motion_value + 5],
      },
  };
}

}  // namespace

void ApplyFreeSolidFlows(ViscousScene& scene) {
  pressure::EquationScene& pressure_scene = *scene.pressure_scene;
  const grid::GridTables tables = pressure_scene.test_grid.grid.tables(RunOn::kCpu);
  const std::size_t face_place_count = std::size_t{tables.block_count} * grid::kFacePlacesPerBlock;
  pressure::FacePieceGeometry* pieces =
      pressure::ToPressureArrays(*pressure_scene.held.buffers).face_piece_geometry.data();
  for (const FreeCubeShape& cube : scene.free_cubes) {
    const contact::SolidMotion motion = FindMotionBeforePressure(scene, cube.free_solid_index);
    const auto is_inside_cube = [&cube](Vec3 point) {
      const Vec3 offset = point - cube.centre;
      return std::abs(offset.x) < cube.half_side && std::abs(offset.y) < cube.half_side
          && std::abs(offset.z) < cube.half_side;
    };
    for (std::size_t place = 0; place < face_place_count; ++place) {
      const grid::FacePlaceIndex face{.value = static_cast<std::uint32_t>(place)};
      if (tables.face_piece_kinds[place] != grid::FacePieceKind::kBetweenCells) {
        continue;
      }
      if (pieces[place].open_area > 0.0) {
        continue;
      }
      const bool is_low_cell_inside = is_inside_cube(grid::ComputeCellCenter(tables, grid::FindCellLow(tables, face)));
      const bool is_high_cell_inside =
          is_inside_cube(grid::ComputeCellCenter(tables, grid::FindCellHigh(tables, face)));
      if (is_low_cell_inside == is_high_cell_inside) {
        continue;
      }
      const Vec3 face_centre = grid::ComputeFacePosition(tables, face);
      const Vec3 piece_velocity =
          motion.linear_velocity + math::Cross(motion.angular_velocity, face_centre - cube.centre);
      pieces[place].solid_volume_rate =
          grid::ComputeFaceArea(tables, face) * math::ComputeAlongAxis(piece_velocity, grid::ToAxis(face));
    }
  }
  for (const FreeSphereShape& sphere : scene.free_spheres) {
    const contact::SolidMotion motion = FindMotionBeforePressure(scene, sphere.free_solid_index);
    const double reach = sphere.radius + (scene.smallest_cell_width * std::numbers::sqrt3);
    for (std::size_t place = 0; place < face_place_count; ++place) {
      const grid::FacePlaceIndex face{.value = static_cast<std::uint32_t>(place)};
      if (tables.face_piece_kinds[place] != grid::FacePieceKind::kBetweenCells) {
        continue;
      }
      const double blocked_area = grid::ComputeFaceArea(tables, face) - pieces[place].open_area;
      const Vec3 face_centre = grid::ComputeFacePosition(tables, face);
      const Vec3 offset = face_centre - sphere.centre;
      const bool is_near_sphere = std::sqrt(math::Dot(offset, offset)) <= reach;
      if (!(blocked_area > 0.0) || !is_near_sphere) {
        continue;
      }
      const Vec3 piece_velocity = motion.linear_velocity + math::Cross(motion.angular_velocity, offset);
      pieces[place].solid_volume_rate = blocked_area * math::ComputeAlongAxis(piece_velocity, grid::ToAxis(face));
    }
  }
}

// One pass per kind of problem, in the order the header gives.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): one branch per problem the function reports.
std::expected<void, SolidFacesFailure> CheckSolidFacesClosed(const ViscousScene& scene, std::uint32_t solid_id) {
  const auto found = std::ranges::find_if(scene.solids, [solid_id](const contact::Solid& solid) {
    return solid.solid_id == solid_id;
  });
  if (found == scene.solids.end()) {
    return std::unexpected(SolidFacesFailure{.problem = SolidFacesProblem::kUnknownSolid});
  }
  const contact::Solid& solid = *found;
  const grid::GridTables tables = scene.pressure_scene->test_grid.grid.tables(RunOn::kCpu);
  const pressure::GeometrySnapshot& geometry = scene.pressure_scene->geometry;
  // The distance to this solid alone at a position, snapped by the plane rule.
  const auto compute_snapped_distance = [&solid, &scene](Vec3 position) {
    const double distance = contact::ComputeDistanceToSolid(solid, solid.pose_at_step_start, position).distance;
    return SnapSolidDistance(distance, scene.smallest_cell_width);
  };
  const std::size_t cell_place_count = std::size_t{tables.block_count} * grid::kCellPlacesPerBlock;
  const std::size_t face_place_count = std::size_t{tables.block_count} * grid::kFacePlacesPerBlock;

  // Cells: none crossed by the solid, and each one inside it solid.
  std::vector<bool> is_inside_solid(cell_place_count, false);
  for (std::size_t place = 0; place < cell_place_count; ++place) {
    const grid::CellPlaceIndex cell{static_cast<std::uint32_t>(place)};
    if (!grid::ComputeIsActiveCellPlace(tables, cell)) {
      continue;
    }
    bool has_corner_inside = false;
    bool has_corner_outside = false;
    for (const grid::CornerPlaceIndex corner : grid::FindCornerPlaces(tables, cell).corners) {
      const double distance = compute_snapped_distance(grid::ComputeCornerPosition(tables, corner));
      has_corner_inside = has_corner_inside || distance < 0.0;
      has_corner_outside = has_corner_outside || distance > 0.0;
    }
    if (has_corner_inside && has_corner_outside) {
      return std::unexpected(
          SolidFacesFailure{
              .problem = SolidFacesProblem::kCellCrossed,
              .place = static_cast<std::uint32_t>(place),
          }
      );
    }
    is_inside_solid[place] = compute_snapped_distance(grid::ComputeCellCenter(tables, cell)) < 0.0;
    if (is_inside_solid[place] && geometry.cells->data()[place].content != pressure::CellContent::kSolid) {
      return std::unexpected(
          SolidFacesFailure{
              .problem = SolidFacesProblem::kCellNotSolid,
              .place = static_cast<std::uint32_t>(place),
          }
      );
    }
  }

  // Face pieces: every one with its four corners on the solid is closed.
  for (std::size_t place = 0; place < face_place_count; ++place) {
    const grid::FacePlaceIndex face{static_cast<std::uint32_t>(place)};
    if (tables.face_piece_kinds[place] == grid::FacePieceKind::kNotAPiece) {
      continue;
    }
    bool is_on_solid = true;
    for (const grid::CornerPlaceIndex corner : grid::FindCornerPlaces(tables, face).corners) {
      is_on_solid = is_on_solid && compute_snapped_distance(grid::ComputeCornerPosition(tables, corner)) == 0.0;
    }
    if (is_on_solid && geometry.face_pieces->data()[place].open_area > 0.0) {
      return std::unexpected(
          SolidFacesFailure{
              .problem = SolidFacesProblem::kFaceOpen,
              .place = static_cast<std::uint32_t>(place),
          }
      );
    }
  }

  // Blocking-material faces: none beside a cell of the solid.
  for (const pressure::BlockingMaterialFace& blocking_face : scene.blocking_faces) {
    const grid::FacePlaceIndex face = blocking_face.face_piece_index;
    const std::array<grid::CellPlaceIndex, 2> ends = {
        grid::FindCellLow(tables, face),
        grid::FindCellHigh(tables, face),
    };
    for (const grid::CellPlaceIndex end : ends) {
      if (end.value != grid::kNoIndex && is_inside_solid[end.value]) {
        return std::unexpected(
            SolidFacesFailure{
                .problem = SolidFacesProblem::kBlockingFaceBesideSolid,
                .place = face.value,
            }
        );
      }
    }
  }
  return {};
}

}  // namespace fluidity::viscosity::testing
