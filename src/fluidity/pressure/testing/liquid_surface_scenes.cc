#include "fluidity/pressure/testing/liquid_surface_scenes.h"

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <memory>
#include <numbers>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "fluidity/base/axis.h"
#include "fluidity/base/buffer.h"
#include "fluidity/base/run_memory.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/pressure/failure_mapping.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/liquid_surface.h"
#include "fluidity/pressure/liquid_surface_steps.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/surface_tension.h"
#include "fluidity/pressure/testing/drop_scenes.h"
#include "fluidity/pressure/testing/pressure_scenes.h"
#include "fluidity/pressure/viscosity_geometry.h"

namespace fluidity::pressure {

// clang-tidy: the two coordinates across a face are adjacent parameters of one type, in the order their names give.
// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
double ComputeCreaseValue(const CreaseField& field, double across_first, double across_second) {
  const double unit_u = (across_first - field.low_u) / field.width;
  const double unit_v = (across_second - field.low_v) / field.width;
  if (unit_u >= unit_v) {
    return ((1.0 - unit_u) * field.corner_value[0]) + ((unit_u - unit_v) * field.corner_value[1])
        + (unit_v * field.corner_value[3]);
  }
  return ((1.0 - unit_v) * field.corner_value[0]) + ((unit_v - unit_u) * field.corner_value[2])
      + (unit_u * field.corner_value[3]);
}

CreaseFields BuildCreaseFields(Axis axis) {
  CreaseFields fields;
  fields.solid = {
      .axis = axis,
      .corner_value = {-0.03, 0.05, -0.02, 0.04},
      .low_u = -0.2,
      .low_v = -0.2,
      .width = 0.2,
  };
  fields.surface = {
      .axis = axis,
      .corner_value = {-0.03, -0.02, 0.05, 0.04},
      .low_u = -0.2,
      .low_v = -0.2,
      .width = 0.2,
  };
  return fields;
}

// NOLINTNEXTLINE(bugprone-easily-swappable-parameters): the two outputs are in the order their names give.
void ToAcrossCoordinates(Axis axis, Vec3 position, double& across_first, double& across_second) {
  if (axis == Axis::kX) {
    across_first = position.y;
    across_second = position.z;
  } else if (axis == Axis::kY) {
    across_first = position.x;
    across_second = position.z;
  } else {
    across_first = position.x;
    across_second = position.y;
  }
}

double ComputeDistanceToCreaseSolid(Vec3 position, const void* context) {
  const CreaseField& field = static_cast<const CreaseFields*>(context)->solid;
  double across_first = 0;
  double across_second = 0;
  ToAcrossCoordinates(field.axis, position, across_first, across_second);
  return ComputeCreaseValue(field, across_first, across_second);
}

double ComputeDistanceToCreaseSurface(Vec3 position, const void* context) {
  const CreaseField& field = static_cast<const CreaseFields*>(context)->surface;
  double across_first = 0;
  double across_second = 0;
  ToAcrossCoordinates(field.axis, position, across_first, across_second);
  return ComputeCreaseValue(field, across_first, across_second);
}

Vec3 BuildFlatSolidNormal() {
  const double length = std::sqrt((0.3 * 0.3) + (0.5 * 0.5) + (0.8 * 0.8));
  return {.x = 0.3 / length, .y = -0.5 / length, .z = 0.8 / length};
}

double ComputeFlatSolidOffset(Vec3 through) {
  return math::Dot(BuildFlatSolidNormal(), through) + 0.013;
}

Vec3 BuildCurvatureSphereCentre() {
  return {
      .x = (10.0 + 0.3) * kCurvatureCellWidth,
      .y = (10.0 + 0.1) * kCurvatureCellWidth,
      .z = (10.0 + 0.2) * kCurvatureCellWidth,
  };
}

namespace {

constexpr double kWaterSurfaceTension = 0.0728;  // N/m.
constexpr double kLightestDensity = 1000.0;  // kg/m3, water.
constexpr std::uint64_t kStepTry = 7;
constexpr double kStepStartTime = 0.25;  // s.
constexpr std::size_t kBytesOfPieceSlack = 8192;  // Bytes: the 256-byte rounding of the pieces of a solid memory.

// The distance to the liquid surface of the case: negative inside the liquid.
double ComputeDistanceToLiquid(Vec3 position, const void* context) {
  const auto& surface_case = *static_cast<const SurfaceCase*>(context);
  switch (surface_case.surface_shape) {
    case SurfaceShape::kPlane:
      return position.z - surface_case.plane_height;
    case SurfaceShape::kSphere:
      return math::Length(position - surface_case.sphere_centre) - surface_case.sphere_radius;
    case SurfaceShape::kTwoSpheres: {
      const TwoDropShapes drops = {
          .first = {.centre = surface_case.sphere_centre, .radius = surface_case.sphere_radius},
          .second = {.centre = surface_case.second_sphere_centre, .radius = surface_case.sphere_radius},
      };
      return ComputeDistanceToTwoDropSurfaces(position, &drops);
    }
    case SurfaceShape::kEverywhereLiquid:
      return -1.0;
    case SurfaceShape::kCrease: {
      const CreaseFields fields = BuildCreaseFields(surface_case.crease_axis);
      return ComputeDistanceToCreaseSurface(position, &fields);
    }
  }
  return 0.0;
}

// The distance to the solid of the case: negative inside the solid.
double ComputeDistanceToSolid(Vec3 position, const void* context) {
  const auto& surface_case = *static_cast<const SurfaceCase*>(context);
  switch (surface_case.solid_shape) {
    case SolidShape::kNone:
      return 1.0;
    case SolidShape::kHalfSpace:
      return position.x - 0.15;
    case SolidShape::kSlanted: {
      constexpr double kSlopeX = 0.3;  // m of height per m along x.
      constexpr double kSlopeY = -0.2;  // m of height per m along y.
      const double plane_height =
          (0.4 * surface_case.plane_height) + (kSlopeX * (position.x - 0.15)) + (kSlopeY * (position.y - 0.25));
      return (position.z - plane_height) / std::sqrt(1.0 + (kSlopeX * kSlopeX) + (kSlopeY * kSlopeY));
    }
    case SolidShape::kDiagonalSheet:
      return (std::abs(position.x + position.y - 0.3) / std::numbers::sqrt2) - 0.01;
    case SolidShape::kFlatSlanted: {
      const double through = surface_case.grid_kind == SurfaceGridKind::kBox ? 4 * surface_case.cell_width : 0.0;
      const Vec3 through_point = {.x = through, .y = through, .z = through};
      return math::Dot(BuildFlatSolidNormal(), position) - ComputeFlatSolidOffset(through_point);
    }
    case SolidShape::kCrease: {
      const CreaseFields fields = BuildCreaseFields(surface_case.crease_axis);
      return ComputeDistanceToCreaseSolid(position, &fields);
    }
  }
  return 1.0;
}

// The solid velocity along +axis at a face place, for kSteady and kNotFiniteBeyondHighX.
double ComputeSolidVelocityAt(Vec3 face_position, Axis axis, const void* context) {
  const auto& surface_case = *static_cast<const SurfaceCase*>(context);
  const bool is_not_finite =
      surface_case.solid_velocity == SolidVelocity::kNotFiniteBeyondHighX && face_position.x > 0.55;
  if (is_not_finite) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  switch (axis) {
    case Axis::kX:
      return 0.3;
    case Axis::kY:
      return -0.2;
    case Axis::kZ:
      return 0.1;
  }
  return 0.0;
}

BufferSizes BuildSizesForBlocks(std::uint32_t block_count, bool has_viscous_ingredient) {
  return {
      .max_cells = block_count * 64,
      .max_face_pieces = block_count * 240,
      .max_corners = block_count * 125,
      .max_air_pockets = 8,
      .max_free_solids = 3,
      .max_free_solid_pushes = 64,
      .max_boundary_materials = 2,
      .has_viscous_ingredient = has_viscous_ingredient,
      .size_level_count = 1,
  };
}

std::expected<grid::TestGrid, grid::GridFailure> BuildGridOfCase(RunOn run_on, const SurfaceCase& surface_case) {
  if (surface_case.grid_kind == SurfaceGridKind::kBox) {
    const std::int32_t cells = surface_case.cells_per_axis;
    const std::int32_t cells_on_x = surface_case.cells_along_x == 0 ? cells : surface_case.cells_along_x;
    return BuildBoxGrid(run_on, {}, surface_case.cell_width, {.x = cells_on_x, .y = cells, .z = cells});
  }
  const contact::DomainBox split_box = {
      .low_corner = {.x = -0.2, .y = -0.2, .z = -0.2},
      .high_corner = {.x = 0.2, .y = 0.2, .z = 0.2},
  };
  return BuildTwoLevelGrid(run_on, {.x = -0.4, .y = -0.4, .z = -0.4}, 0.1, {.x = 4, .y = 4, .z = 4}, split_box);
}

SurfaceCase BuildCase(
    std::string name,
    SurfaceGridKind grid_kind,
    SurfaceShape surface_shape,
    SolidShape solid_shape,
    SolidVelocity solid_velocity,
    bool has_viscous_ingredient,
    double surface_tension_max
) {
  SurfaceCase surface_case;
  surface_case.name = std::move(name);
  surface_case.grid_kind = grid_kind;
  surface_case.surface_shape = surface_shape;
  surface_case.solid_shape = solid_shape;
  surface_case.solid_velocity = solid_velocity;
  surface_case.has_viscous_ingredient = has_viscous_ingredient;
  surface_case.surface_tension_max = surface_tension_max;
  if (grid_kind == SurfaceGridKind::kTwoSizeLevels) {
    surface_case.sphere_centre = {.x = 0.05, .y = -0.05, .z = -0.1};
    surface_case.sphere_radius = 0.25;
    surface_case.plane_height = -0.043;
  }
  return surface_case;
}

std::unexpected<PressureFailure> BuildFailureOf(const grid::GridFailure& failure) {
  return std::unexpected(ToPressureFailure(failure));
}

std::unexpected<PressureFailure> BuildFailureOf(BufferError error, std::uint64_t bytes) {
  return std::unexpected(ToPressureFailure(error, bytes));
}

// Copies the arrays written on the CPU to GPU memory, for a GPU scene.
std::expected<void, PressureFailure> BuildGpuCopies(SurfaceScene& scene) {
  const SurfaceArrays::Stored& surface = *scene.surface_on_cpu.stored;
  const SolidArrays::Stored& solids = *scene.solids_on_cpu.stored;
  const grid::StaggeredGrid& gpu_grid = *scene.grid;
  const std::uint32_t block_count = gpu_grid.counts().cell_blocks;
  const std::size_t corner_count = std::size_t{block_count} * grid::kCornerPlacesPerBlock;
  const std::size_t centre_count = std::size_t{block_count} * grid::kCellPlacesPerBlock;
  const std::size_t face_count = std::size_t{block_count} * grid::kFacePlacesPerBlock;
  scene.record_count = surface.around_surface_cells.size();

  auto corners = BuildBuffer<double>(RunOn::kGpu, corner_count);
  auto centres = BuildBuffer<double>(RunOn::kGpu, centre_count);
  auto records = BuildBuffer<DistancesAtCurvaturePoints>(RunOn::kGpu, scene.record_count == 0 ? 1 : scene.record_count);
  if (!corners.has_value() || !centres.has_value() || !records.has_value()) {
    BufferError error = records.has_value() ? BufferError::kRunOnCallFailed : records.error();
    error = centres.has_value() ? error : centres.error();
    error = corners.has_value() ? error : corners.error();
    return BuildFailureOf(error, corner_count * sizeof(double));
  }
  scene.gpu_corner_distances = std::move(*corners);
  scene.gpu_centre_distances = std::move(*centres);
  scene.gpu_curvature_records = std::move(*records);
  const std::expected<void, BufferError> corners_written =
      WriteBuffer<double>(std::span<const double>(surface.at_corners.data(), corner_count), scene.gpu_corner_distances);
  const std::expected<void, BufferError> centres_written =
      WriteBuffer<double>(std::span<const double>(surface.at_centers.data(), centre_count), scene.gpu_centre_distances);
  if (!corners_written.has_value() || !centres_written.has_value()) {
    return BuildFailureOf(!corners_written.has_value() ? corners_written.error() : centres_written.error(), 0);
  }
  if (scene.record_count != 0) {
    const std::expected<void, BufferError> records_written = WriteBuffer<DistancesAtCurvaturePoints>(
        std::span<const DistancesAtCurvaturePoints>(surface.around_surface_cells.data(), scene.record_count),
        scene.gpu_curvature_records
    );
    if (!records_written.has_value()) {
      return BuildFailureOf(records_written.error(), 0);
    }
  }

  const std::size_t solid_bytes = ((corner_count + face_count) * sizeof(double)) + kBytesOfPieceSlack;
  std::expected<RunMemory, BufferError> memory = BuildRunMemory(RunOn::kGpu, solid_bytes);
  if (!memory.has_value()) {
    return BuildFailureOf(memory.error(), solid_bytes);
  }
  scene.gpu_solid_memory = std::make_unique<RunMemory>(std::move(*memory));
  auto solid_distances = grid::BuildCornerValues<double>(gpu_grid, *scene.gpu_solid_memory);
  if (!solid_distances.has_value()) {
    return BuildFailureOf(solid_distances.error());
  }
  auto solid_velocities = grid::BuildFaceValues<double>(gpu_grid, *scene.gpu_solid_memory);
  if (!solid_velocities.has_value()) {
    return BuildFailureOf(solid_velocities.error());
  }
  scene.gpu_solid_distances = std::move(*solid_distances);
  scene.gpu_solid_velocities = std::move(*solid_velocities);
  const std::expected<void, grid::GridFailure> distances_written = grid::WriteValues<double>(
      std::span<const double>(solids.distance_to_solid.data(), corner_count),
      &scene.gpu_solid_distances
  );
  if (!distances_written.has_value()) {
    return BuildFailureOf(distances_written.error());
  }
  const std::expected<void, grid::GridFailure> velocities_written = grid::WriteValues<double>(
      std::span<const double>(solids.solid_normal_velocity.data(), face_count),
      &scene.gpu_solid_velocities
  );
  if (!velocities_written.has_value()) {
    return BuildFailureOf(velocities_written.error());
  }
  return {};
}

std::uint64_t ToWordOf(double value) {
  return std::bit_cast<std::uint64_t>(value);
}

void ApplyVec3ToWords(Vec3 value, std::vector<std::uint64_t>& words) {
  words.push_back(ToWordOf(value.x));
  words.push_back(ToWordOf(value.y));
  words.push_back(ToWordOf(value.z));
}

}  // namespace

std::vector<SurfaceCase> BuildSurfaceCases() {
  std::vector<SurfaceCase> cases;
  cases.push_back(BuildCase(
      "BoxPlaneNoSolid",
      SurfaceGridKind::kBox,
      SurfaceShape::kPlane,
      SolidShape::kNone,
      SolidVelocity::kNone,
      false,
      0.0
  ));
  cases.push_back(BuildCase(
      "BoxPlaneHalfSpaceSteadyTension",
      SurfaceGridKind::kBox,
      SurfaceShape::kPlane,
      SolidShape::kHalfSpace,
      SolidVelocity::kSteady,
      false,
      kWaterSurfaceTension
  ));
  cases.push_back(BuildCase(
      "BoxSphereHalfSpaceTension",
      SurfaceGridKind::kBox,
      SurfaceShape::kSphere,
      SolidShape::kHalfSpace,
      SolidVelocity::kNone,
      false,
      kWaterSurfaceTension
  ));
  cases.push_back(BuildCase(
      "BoxSphereSlantedViscousTension",
      SurfaceGridKind::kBox,
      SurfaceShape::kSphere,
      SolidShape::kSlanted,
      SolidVelocity::kSteady,
      true,
      kWaterSurfaceTension
  ));
  cases.push_back(BuildCase(
      "TwoSizeLevelsPlaneSlantedViscousTension",
      SurfaceGridKind::kTwoSizeLevels,
      SurfaceShape::kPlane,
      SolidShape::kSlanted,
      SolidVelocity::kSteady,
      true,
      kWaterSurfaceTension
  ));
  // The surface cell at cell place 6 is a big cell of 0.2 m (limit 2.96 s) and every surface cell of 0.1 m (limit
  // 1.05 s, the smallest) is at place 106 or later, so the smallest limit lies beyond warp 0 of thread block 0.
  SurfaceCase limit_beyond_first_warp = BuildCase(
      "TwoSizeLevelsSphereNoSolidTension",
      SurfaceGridKind::kTwoSizeLevels,
      SurfaceShape::kSphere,
      SolidShape::kNone,
      SolidVelocity::kNone,
      false,
      kWaterSurfaceTension
  );
  limit_beyond_first_warp.has_smallest_limit_beyond_first_warp = true;
  cases.push_back(std::move(limit_beyond_first_warp));
  cases.push_back(BuildCase(
      "TwoSizeLevelsSphereHalfSpaceViscous",
      SurfaceGridKind::kTwoSizeLevels,
      SurfaceShape::kSphere,
      SolidShape::kHalfSpace,
      SolidVelocity::kNone,
      true,
      0.0
  ));
  // The scenes of the geometry tests: the box of cells of 0.05 m with the flat slanted solid, and on two size levels
  // the same plane with the flat solid and the creases across a big face on each axis.
  SurfaceCase narrow_box = BuildCase(
      "NarrowCellBoxPlaneFlatSlanted",
      SurfaceGridKind::kBox,
      SurfaceShape::kPlane,
      SolidShape::kFlatSlanted,
      SolidVelocity::kSteady,
      false,
      0.0
  );
  narrow_box.cell_width = 0.05;
  cases.push_back(std::move(narrow_box));
  SurfaceCase flat_size_step = BuildCase(
      "TwoSizeLevelsPlaneFlatSlanted",
      SurfaceGridKind::kTwoSizeLevels,
      SurfaceShape::kPlane,
      SolidShape::kFlatSlanted,
      SolidVelocity::kSteady,
      false,
      0.0
  );
  flat_size_step.plane_height = 0.137;
  cases.push_back(std::move(flat_size_step));
  const std::array<std::string, 3> axis_names = {"X", "Y", "Z"};
  for (const Axis axis : {Axis::kX, Axis::kY, Axis::kZ}) {
    const std::string& axis_name = axis_names.at(static_cast<std::size_t>(axis));
    SurfaceCase crease = BuildCase(
        "TwoSizeLevelsCreaseAcross" + axis_name,
        SurfaceGridKind::kTwoSizeLevels,
        SurfaceShape::kCrease,
        SolidShape::kCrease,
        SolidVelocity::kSteady,
        false,
        0.0
    );
    crease.crease_axis = axis;
    cases.push_back(std::move(crease));
  }
  // The sphere of the curvature test, in 125 cell blocks.
  SurfaceCase curvature_sphere = BuildCase(
      "CurvatureSphere",
      SurfaceGridKind::kBox,
      SurfaceShape::kSphere,
      SolidShape::kNone,
      SolidVelocity::kNone,
      false,
      kWaterSurfaceTension
  );
  curvature_sphere.cell_width = kCurvatureCellWidth;
  curvature_sphere.cells_per_axis = kCurvatureCellsPerAxis;
  curvature_sphere.sphere_centre = BuildCurvatureSphereCentre();
  curvature_sphere.sphere_radius = kCurvatureSphereRadius;
  curvature_sphere.step_duration = 1e-4;
  cases.push_back(std::move(curvature_sphere));
  // The plane at 0.053 m: the liquid centre of a cell of 0.1 m is 0.003 m below it and the air centre 0.097 m above, so
  // every vertical face between them has a liquid share of 0.03, below the smallest share 0.05, which the call raises:
  // 64 faces in the 4 bottom cell blocks, 16 in each.
  SurfaceCase raised_shares = BuildCase(
      "BoxPlaneRaisedShares",
      SurfaceGridKind::kBox,
      SurfaceShape::kPlane,
      SolidShape::kNone,
      SolidVelocity::kNone,
      false,
      0.0
  );
  raised_shares.plane_height = 0.053;
  raised_shares.has_raised_shares = true;
  cases.push_back(std::move(raised_shares));
  return cases;
}

std::vector<SurfaceCase> BuildCrossingSurfaceCases() {
  constexpr std::int32_t kRadiusInCells = 8;
  const TwoDropCase two_drops = {.radius_in_cells = kRadiusInCells, .separation_in_cells = 1};
  const TwoDropShapes two_drop_shapes = BuildTwoDropShapes(two_drops);
  const DropShape one_drop = BuildDropShape(kRadiusInCells);
  SurfaceCase static_drop = BuildCase(
      "StaticDropEightWidths",
      SurfaceGridKind::kBox,
      SurfaceShape::kSphere,
      SolidShape::kNone,
      SolidVelocity::kNone,
      false,
      kWaterSurfaceTension
  );
  static_drop.cell_width = kDropCellWidth;
  static_drop.cells_per_axis = ComputeDropCellCount(kRadiusInCells);
  static_drop.sphere_centre = one_drop.centre;
  static_drop.sphere_radius = one_drop.radius;
  static_drop.step_duration = kDropStepDuration;
  SurfaceCase two_drops_apart = static_drop;
  two_drops_apart.name = "TwoDropsOneWidthApart";
  two_drops_apart.surface_shape = SurfaceShape::kTwoSpheres;
  two_drops_apart.cells_along_x = ComputeTwoDropCellCounts(two_drops).x;
  two_drops_apart.sphere_centre = two_drop_shapes.first.centre;
  two_drops_apart.second_sphere_centre = two_drop_shapes.second.centre;
  two_drops_apart.sphere_radius = two_drop_shapes.first.radius;
  std::vector<SurfaceCase> cases;
  cases.push_back(std::move(static_drop));
  cases.push_back(std::move(two_drops_apart));
  return cases;
}

std::vector<SurfaceCase> BuildFailingSurfaceCases() {
  std::vector<SurfaceCase> cases;
  cases.push_back(BuildCase(
      "BoxDiagonalSheetSplitsCells",
      SurfaceGridKind::kBox,
      SurfaceShape::kEverywhereLiquid,
      SolidShape::kDiagonalSheet,
      SolidVelocity::kNone,
      true,
      0.0
  ));
  cases.push_back(BuildCase(
      "BoxSolidVelocityNotFinite",
      SurfaceGridKind::kBox,
      SurfaceShape::kPlane,
      SolidShape::kNone,
      SolidVelocity::kNotFiniteBeyondHighX,
      true,
      0.0
  ));
  cases.push_back(BuildCase(
      "BoxLiquidEverywhereWithTension",
      SurfaceGridKind::kBox,
      SurfaceShape::kEverywhereLiquid,
      SolidShape::kNone,
      SolidVelocity::kNone,
      true,
      kWaterSurfaceTension
  ));
  SurfaceCase too_long = BuildCase(
      "TwoSizeLevelsStepTooLong",
      SurfaceGridKind::kTwoSizeLevels,
      SurfaceShape::kPlane,
      SolidShape::kNone,
      SolidVelocity::kNone,
      false,
      kWaterSurfaceTension
  );
  too_long.step_duration = 2.0;
  cases.push_back(std::move(too_long));
  return cases;
}

std::expected<std::unique_ptr<SurfaceScene>, PressureFailure>
BuildSurfaceScene(RunOn run_on, const SurfaceCase& surface_case) {
  auto scene = std::make_unique<SurfaceScene>();
  scene->surface_case = surface_case;
  scene->run_on = run_on;
  std::expected<grid::TestGrid, grid::GridFailure> on_cpu = BuildGridOfCase(RunOn::kCpu, surface_case);
  if (!on_cpu.has_value()) {
    return BuildFailureOf(on_cpu.error());
  }
  scene->cpu_grid.emplace(std::move(*on_cpu));
  scene->grid = &scene->cpu_grid->grid;
  if (run_on != RunOn::kCpu) {
    std::expected<grid::TestGrid, grid::GridFailure> on_run = BuildGridOfCase(run_on, surface_case);
    if (!on_run.has_value()) {
      return BuildFailureOf(on_run.error());
    }
    scene->gpu_grid.emplace(std::move(*on_run));
    scene->grid = &scene->gpu_grid->grid;
  }
  std::expected<SurfaceArrays, grid::GridFailure> surface = BuildSurfaceFromFunction(
      scene->cpu_grid->grid,
      ComputeDistanceToLiquid,
      &scene->surface_case,
      surface_case.surface_tension_max
  );
  if (!surface.has_value()) {
    return BuildFailureOf(surface.error());
  }
  scene->surface_on_cpu = std::move(*surface);
  const bool has_velocity = surface_case.solid_velocity != SolidVelocity::kNone;
  std::expected<SolidArrays, grid::GridFailure> solids = BuildSolidFromFunction(
      scene->cpu_grid->grid,
      ComputeDistanceToSolid,
      has_velocity ? ComputeSolidVelocityAt : nullptr,
      &scene->surface_case
  );
  if (!solids.has_value()) {
    return BuildFailureOf(solids.error());
  }
  scene->solids_on_cpu = std::move(*solids);
  if (run_on != RunOn::kCpu) {
    if (const std::expected<void, PressureFailure> copied = BuildGpuCopies(*scene); !copied.has_value()) {
      return std::unexpected(copied.error());
    }
  }
  auto held = BuildHeldPressureBuffers(
      BuildSizesForBlocks(scene->grid->counts().cell_blocks, surface_case.has_viscous_ingredient),
      run_on
  );
  if (!held.has_value()) {
    return std::unexpected(held.error());
  }
  scene->held = std::move(*held);
  return scene;
}

LiquidSurfaceInputs BuildSurfaceInputs(const SurfaceScene& scene) {
  LiquidSurfaceInputs inputs;
  inputs.grid = scene.grid;
  inputs.blocks = scene.grid->all_blocks();
  if (scene.run_on == RunOn::kCpu) {
    inputs.distance_to_surface = scene.surface_on_cpu.distances();
    inputs.solids = scene.solids_on_cpu.coverage();
  } else {
    inputs.distance_to_surface = {
        .at_corners = &scene.gpu_corner_distances,
        .at_centers = &scene.gpu_centre_distances,
        .around_surface_cells =
            std::span<const DistancesAtCurvaturePoints>(scene.gpu_curvature_records.data(), scene.record_count),
        .grid_version = scene.grid->version(),
        .block_count = scene.grid->counts().cell_blocks,
        .material_index = kAllLiquidMaterials,
        .has_curvature_points = scene.surface_case.surface_tension_max > 0,
    };
    inputs.solids = {
        .distance_to_solid = &scene.gpu_solid_distances,
        .solid_normal_velocity = &scene.gpu_solid_velocities,
    };
  }
  const double surface_tension_max = scene.surface_case.surface_tension_max;
  inputs.step_start_time = kStepStartTime;
  inputs.step_duration = scene.surface_case.step_duration;
  inputs.surface_tension_max = surface_tension_max;
  inputs.lightest_density = surface_tension_max > 0 ? kLightestDensity : 0.0;
  inputs.has_viscous_ingredient = scene.surface_case.has_viscous_ingredient;
  inputs.step_try = kStepTry;
  return inputs;
}

std::expected<SurfaceFieldsOnCpu, PressureFailure>
ReadSurfaceFields(const PressureBuffers& buffers, std::uint32_t block_count, ViscousArrays viscous_arrays) {
  const PressureArrays& arrays = ToPressureArrays(buffers);
  SurfaceFieldsOnCpu fields;
  fields.cells.resize(std::size_t{block_count} * grid::kCellPlacesPerBlock);
  fields.face_pieces.resize(std::size_t{block_count} * grid::kFacePlacesPerBlock);
  if (const std::expected<void, grid::GridFailure> read =
          grid::ReadValues<CellGeometry>(arrays.cell_geometry, std::span<CellGeometry>(fields.cells));
      !read.has_value()) {
    return BuildFailureOf(read.error());
  }
  if (const std::expected<void, grid::GridFailure> read = grid::ReadValues<FacePieceGeometry>(
          arrays.face_piece_geometry,
          std::span<FacePieceGeometry>(fields.face_pieces)
      );
      !read.has_value()) {
    return BuildFailureOf(read.error());
  }
  if (viscous_arrays == ViscousArrays::kLeaveOut) {
    return fields;
  }
  fields.cell_eighths.resize(fields.cells.size());
  fields.face_piece_centres.resize(fields.face_pieces.size());
  if (const std::expected<void, grid::GridFailure> read =
          grid::ReadValues<CellEighthGeometry>(arrays.cell_eighths, std::span<CellEighthGeometry>(fields.cell_eighths));
      !read.has_value()) {
    return BuildFailureOf(read.error());
  }
  if (const std::expected<void, grid::GridFailure> read = grid::ReadValues<FacePieceCentre>(
          arrays.face_piece_centres,
          std::span<FacePieceCentre>(fields.face_piece_centres)
      );
      !read.has_value()) {
    return BuildFailureOf(read.error());
  }
  return fields;
}

std::vector<std::uint64_t> ToFieldWords(const SurfaceFieldsOnCpu& fields) {
  std::vector<std::uint64_t> words = ToFieldWords(std::span<const CellGeometry>(fields.cells));
  for (const std::uint64_t word : ToFieldWords(std::span<const FacePieceGeometry>(fields.face_pieces))) {
    words.push_back(word);
  }
  for (const CellEighthGeometry& eighths : fields.cell_eighths) {
    for (const double volume : eighths.filled_volume_in_cell_eighth) {
      words.push_back(ToWordOf(volume));
    }
    ApplyVec3ToWords(eighths.liquid_covered_solid_centre, words);
    words.push_back(ToWordOf(eighths.liquid_covered_area));
  }
  for (const FacePieceCentre& centre : fields.face_piece_centres) {
    ApplyVec3ToWords(centre.liquid_covered_open_centre, words);
  }
  return words;
}

std::unique_ptr<SurfaceReplay> BuildSurfaceReplay(const SurfaceScene& scene) {
  auto replay = std::make_unique<SurfaceReplay>();
  const grid::GridTables tables = scene.grid->tables(RunOn::kCpu);
  const std::size_t cell_count = std::size_t{tables.block_count} * grid::kCellPlacesPerBlock;
  const std::size_t face_count = std::size_t{tables.block_count} * grid::kFacePlacesPerBlock;
  replay->cells.resize(cell_count);
  replay->face_pieces.resize(face_count);
  replay->cell_eighths.resize(cell_count);
  replay->face_piece_centres.resize(face_count);
  const SurfaceArrays::Stored& surface = *scene.surface_on_cpu.stored;
  const SolidArrays::Stored& solids = *scene.solids_on_cpu.stored;
  replay->call = {
      .tables = tables,
      .blocks = scene.grid->all_blocks(),
      .corner_distance_to_surface = surface.at_corners.data(),
      .centre_distance_to_surface = surface.at_centers.data(),
      .corner_distance_to_solid = solids.distance_to_solid.data(),
      .solid_normal_velocity = solids.solid_normal_velocity.data(),
      .cells = replay->cells.data(),
      .face_pieces = replay->face_pieces.data(),
      .cell_eighths = replay->cell_eighths.data(),
      .face_piece_centres = replay->face_piece_centres.data(),
      .curvature_records = surface.around_surface_cells.data(),
      .curvature_record_count = surface.around_surface_cells.size(),
  };
  const double surface_tension_max = scene.surface_case.surface_tension_max;
  replay->curvature = {
      .records = surface.around_surface_cells.data(),
      .record_count = surface.around_surface_cells.size(),
      .surface_tension = surface_tension_max,
      .lightest_density = surface_tension_max > 0 ? kLightestDensity : 0.0,
  };
  return replay;
}

}  // namespace fluidity::pressure
