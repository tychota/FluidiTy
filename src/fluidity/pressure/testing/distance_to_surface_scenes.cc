#include "fluidity/pressure/testing/distance_to_surface_scenes.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/run_memory.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/find_cell_at.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particles.h"
#include "fluidity/particles/particles_try.h"
#include "fluidity/particles/testing/particles_support.h"
#include "fluidity/pressure/distance_to_surface_steps.h"
#include "fluidity/pressure/failure_mapping.h"
#include "fluidity/pressure/liquid_surface.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/smoothed_distance_math.h"
#include "fluidity/pressure/surface_tension.h"
#include "fluidity/pressure/testing/drop_scenes.h"
#include "fluidity/pressure/testing/one_piece_scenes.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

constexpr std::size_t kMaterialCount = 2;  // Liquid materials of every scene; the particles are material 0's.
constexpr double kWaterSurfaceTension = 0.0728;  // N/m.
constexpr double kPlaneZLimit = 1.0;  // m, for the random grids, which span [0, 3) m.

std::unexpected<PressureFailure> BuildBadInput() {
  return std::unexpected(PressureFailure{.error = PressureError::kBadInput});
}

// The case of a box or of two size levels.
DistanceCase BuildSmallCase(
    std::string name,
    DistanceGridKind grid_kind,
    double z_limit,
    std::vector<std::uint8_t> material_is_counted,
    std::uint32_t material_index,
    double surface_tension_max
) {
  return {
      .name = std::move(name),
      .grid_kind = grid_kind,
      .random_grid_index = 0,
      .z_limit = z_limit,
      .material_is_counted = std::move(material_is_counted),
      .material_index = material_index,
      .surface_tension_max = surface_tension_max,
      .drops = {},
  };
}

DistanceCase BuildRandomCase(std::string name, std::size_t random_grid_index, std::uint32_t material_index) {
  return {
      .name = std::move(name),
      .grid_kind = DistanceGridKind::kRandom,
      .random_grid_index = random_grid_index,
      .z_limit = kPlaneZLimit,
      .material_is_counted = {1, 1},
      .material_index = material_index,
      .surface_tension_max = kWaterSurfaceTension,
      .drops = {},
  };
}

std::vector<particles::MaterialParticlesSettings> BuildLiquids() {
  std::vector<particles::MaterialParticlesSettings> materials;
  materials.reserve(kMaterialCount);
  for (std::size_t material = 0; material < kMaterialCount; ++material) {
    materials.push_back({
        .material_id = material + 1,
        .ingredient_count = 1,
        .max_particle_count = particles::kTestMaxParticleCount,
    });
  }
  return materials;
}

BufferSizes BuildSizesForBlocks(std::uint32_t block_count) {
  return {
      .max_cells = block_count * 64,
      .max_face_pieces = block_count * 240,
      .max_corners = block_count * 125,
      .max_air_pockets = 8,
      .max_free_solids = 3,
      .max_free_solid_pushes = 64,
      .max_boundary_materials = 2,
      .size_level_count = 1,
  };
}

// The grid of a box case or a case of two size levels on `run_on`.
std::expected<grid::TestGrid, grid::GridFailure> BuildSmallGrid(RunOn run_on, const DistanceCase& distance_case) {
  if (distance_case.grid_kind == DistanceGridKind::kBox) {
    return BuildBoxGrid(run_on, {}, distance_case.box_cell_width, distance_case.box_cell_counts);
  }
  if (distance_case.grid_kind == DistanceGridKind::kSplitBesideParticles) {
    const contact::DomainBox split_cell = {
        .low_corner = {.x = 0.0, .y = 0.0, .z = 0.4},
        .high_corner = {.x = 0.1, .y = 0.1, .z = 0.5},
    };
    return BuildTwoLevelGrid(run_on, {}, 0.05, {.x = 1, .y = 1, .z = 8}, split_cell);
  }
  const contact::DomainBox split_box = {
      .low_corner = {.x = -0.2, .y = -0.2, .z = -0.2},
      .high_corner = {.x = 0.2, .y = 0.2, .z = 0.2},
  };
  return BuildTwoLevelGrid(run_on, {.x = -0.4, .y = -0.4, .z = -0.4}, 0.1, {.x = 4, .y = 4, .z = 4}, split_box);
}

// Builds the grids of `scene` for its case: sets cpu_grid, gpu_grid, grid and grid_on_cpu.
std::expected<void, PressureFailure> BuildSceneGrids(DistanceScene& scene) {
  const DistanceCase& distance_case = scene.distance_case;
  if (distance_case.grid_kind == DistanceGridKind::kRandom) {
    const grid::RandomGridsWithCheckers& random_grids = grid::FindRandomGridsWithCheckers();
    if (distance_case.random_grid_index >= random_grids.grids.size()) {
      return BuildBadInput();
    }
    const std::size_t index = distance_case.random_grid_index;
    scene.grid_on_cpu = &random_grids.grids[index].grid;
    if (scene.run_on == RunOn::kCpu) {
      scene.grid = scene.grid_on_cpu;
      return {};
    }
    const grid::GridInputs inputs = {
        .frame = random_grids.frames[index],
        .active_cells = random_grids.cell_lists[index],
        .version = scene.grid_on_cpu->version(),
    };
    std::expected<grid::TestGrid, grid::GridFailure> built = grid::BuildTestGrid(inputs, {.run_on = scene.run_on});
    if (!built.has_value()) {
      return std::unexpected(ToPressureFailure(built.error()));
    }
    scene.gpu_grid.emplace(std::move(*built));
    scene.grid = &scene.gpu_grid->grid;
    return {};
  }
  std::expected<grid::TestGrid, grid::GridFailure> on_cpu = BuildSmallGrid(RunOn::kCpu, distance_case);
  if (!on_cpu.has_value()) {
    return std::unexpected(ToPressureFailure(on_cpu.error()));
  }
  scene.cpu_grid.emplace(std::move(*on_cpu));
  scene.grid_on_cpu = &scene.cpu_grid->grid;
  if (scene.run_on == RunOn::kCpu) {
    scene.grid = scene.grid_on_cpu;
    return {};
  }
  std::expected<grid::TestGrid, grid::GridFailure> on_gpu = BuildSmallGrid(scene.run_on, distance_case);
  if (!on_gpu.has_value()) {
    return std::unexpected(ToPressureFailure(on_gpu.error()));
  }
  scene.gpu_grid.emplace(std::move(*on_gpu));
  scene.grid = &scene.gpu_grid->grid;
  return {};
}

// The mask of the materials the field of `distance_case` reads: the counted ones, or the one material asked for.
std::vector<std::uint8_t> BuildReadMaskOfCase(const DistanceCase& distance_case) {
  std::vector<std::uint8_t> is_read = distance_case.material_is_counted;
  for (std::size_t material = 0; material < is_read.size(); ++material) {
    const bool is_asked_for =
        distance_case.material_index == kAllLiquidMaterials || material == distance_case.material_index;
    if (!is_asked_for) {
      is_read[material] = 0;
    }
  }
  return is_read;
}

CurvatureRule ComputeCurvatureRuleOfCase(const DistanceCase& distance_case) {
  if (distance_case.surface_tension_max <= 0) {
    return CurvatureRule::kNone;
  }
  return distance_case.material_index == kAllLiquidMaterials ? CurvatureRule::kLiquidBesideAir
                                                             : CurvatureRule::kNearSurface;
}

}  // namespace

std::vector<DistanceCase> BuildDistanceCases() {
  std::vector<DistanceCase> cases;
  cases.push_back(BuildSmallCase(
      "BoxAllLiquidsWithTension",
      DistanceGridKind::kBox,
      0.2,
      {1, 1},
      kAllLiquidMaterials,
      kWaterSurfaceTension
  ));
  cases.push_back(
      BuildSmallCase("BoxOneMaterialWithTension", DistanceGridKind::kBox, 0.2, {1, 1}, 0, kWaterSurfaceTension)
  );
  cases.push_back(
      BuildSmallCase("BoxNoLiquid", DistanceGridKind::kBox, 0.2, {0, 0}, kAllLiquidMaterials, kWaterSurfaceTension)
  );
  cases.push_back(BuildSmallCase(
      "TwoSizeLevelsAllLiquidsWithTension",
      DistanceGridKind::kTwoSizeLevels,
      0.0,
      {1, 1},
      kAllLiquidMaterials,
      kWaterSurfaceTension
  ));
  cases.push_back(BuildSmallCase(
      "TwoSizeLevelsWithoutTension",
      DistanceGridKind::kTwoSizeLevels,
      0.0,
      {1, 1},
      kAllLiquidMaterials,
      0.0
  ));
  cases.push_back(BuildRandomCase("RandomGridAllLiquids", 0, kAllLiquidMaterials));
  cases.push_back(BuildRandomCase("RandomGridOneMaterial", 1, 0));
  DistanceCase split_beside_particles = BuildSmallCase(
      "SplitCellBesideParticlesOfAnotherRootBlock",
      DistanceGridKind::kSplitBesideParticles,
      0.4,
      {1, 1},
      kAllLiquidMaterials,
      kWaterSurfaceTension
  );
  split_beside_particles.liquid_cells_at_least = 4;
  cases.push_back(std::move(split_beside_particles));
  // The walls of an open-top box on the sides and the floor, 4 layers of liquid: the records are mirrored across the
  // walls (a box of 8 cells has the walls of both sides of each axis within reach), and a liquid cell at a closed edge
  // is no curvature cell.
  DistanceCase closed_box = BuildSmallCase(
      "BoxAllLiquidsInClosedBoxWithTension",
      DistanceGridKind::kBox,
      0.2,
      {1, 1},
      kAllLiquidMaterials,
      kWaterSurfaceTension
  );
  closed_box.has_closed_box = true;
  cases.push_back(std::move(closed_box));
  // The same particles in the same walls with no surface tension: the solid is still read, so the holes beside the
  // walls and the floor are closed although no curvature cell is made.
  DistanceCase jittered_box_without_tension = BuildSmallCase(
      "BoxAllLiquidsInClosedBoxJitteredWithoutTension",
      DistanceGridKind::kBox,
      0.6,
      {1, 1},
      kAllLiquidMaterials,
      0.0
  );
  jittered_box_without_tension.box_cell_counts = {.x = 16, .y = 16, .z = 16};
  jittered_box_without_tension.particle_jitter = {
      .amplitude_in_cell_widths = kParticleJitterInCellWidths,
      .seed = kParticleJitterSeed,
  };
  jittered_box_without_tension.has_closed_box = true;
  cases.push_back(std::move(jittered_box_without_tension));
  // Particles moved by up to 0.2 widths per axis: some points inside the liquid read air from the plain distance and
  // are closed by ComputeClosedDistanceAtPoint. The box is large enough that the seed gives several such points. It
  // stands in the walls of an open-top box, so a point whose value a wall neighbour changes is compared across
  // processors and thread orders.
  DistanceCase jittered_box = BuildSmallCase(
      "BoxAllLiquidsWithTensionJittered",
      DistanceGridKind::kBox,
      0.6,
      {1, 1},
      kAllLiquidMaterials,
      kWaterSurfaceTension
  );
  jittered_box.box_cell_counts = {.x = 16, .y = 16, .z = 16};
  jittered_box.particle_jitter = {.amplitude_in_cell_widths = kParticleJitterInCellWidths, .seed = kParticleJitterSeed};
  jittered_box.has_closed_box = true;
  cases.push_back(std::move(jittered_box));
  return cases;
}

std::vector<DistanceCase> BuildDropDistanceCases() {
  constexpr std::int32_t kRadiusInCells = 8;
  const std::int32_t cell_count = ComputeDropCellCount(kRadiusInCells);
  const grid::CellCoord one_drop_cells = {.x = cell_count, .y = cell_count, .z = cell_count};
  const TwoDropCase two_drops = {.radius_in_cells = kRadiusInCells, .separation_in_cells = 1};
  const TwoDropShapes two_drop_shapes = BuildTwoDropShapes(two_drops);
  std::vector<DistanceCase> cases;
  for (const bool is_one_material : {false, true}) {
    cases.push_back({
        .name = is_one_material ? "DropEightWidthsOneMaterial" : "DropEightWidthsAllLiquids",
        .grid_kind = DistanceGridKind::kBox,
        .box_cell_width = kDropCellWidth,
        .box_cell_counts = one_drop_cells,
        .material_is_counted = {1, 1},
        .material_index = is_one_material ? 0U : kAllLiquidMaterials,
        .surface_tension_max = kWaterSurfaceTension,
        .drops = {BuildDropShape(kRadiusInCells)},
    });
  }
  cases.push_back({
      .name = "TwoDropsOneWidthApartAllLiquids",
      .grid_kind = DistanceGridKind::kBox,
      .box_cell_width = kDropCellWidth,
      .box_cell_counts = ComputeTwoDropCellCounts(two_drops),
      .material_is_counted = {1, 1},
      .material_index = kAllLiquidMaterials,
      .surface_tension_max = kWaterSurfaceTension,
      .drops = {two_drop_shapes.first, two_drop_shapes.second},
  });
  return cases;
}

// For this file only: the solid of the scene on the CPU, and its corner distances on the GPU for a GPU scene.
std::expected<void, PressureFailure> BuildSceneSolid(DistanceScene& scene) {
  const DistanceCase& distance_case = scene.distance_case;
  const grid::GridTables tables = scene.grid_on_cpu->tables(RunOn::kCpu);
  contact::DomainBox box = {};
  box.low_corner = tables.frame.origin;
  box.high_corner = {
      .x =
          tables.frame.origin.x + (static_cast<double>(distance_case.box_cell_counts.x) * distance_case.box_cell_width),
      .y =
          tables.frame.origin.y + (static_cast<double>(distance_case.box_cell_counts.y) * distance_case.box_cell_width),
      .z =
          tables.frame.origin.z + (static_cast<double>(distance_case.box_cell_counts.z) * distance_case.box_cell_width),
  };
  const bool has_box = distance_case.has_closed_box && distance_case.grid_kind == DistanceGridKind::kBox;
  std::expected<SolidArrays, grid::GridFailure> solid = BuildSolidFromFunction(
      *scene.grid_on_cpu,
      has_box ? DistanceToOpenTopBox : ComputeDistanceToAbsentSolid,
      nullptr,
      has_box ? static_cast<const void*>(&box) : nullptr
  );
  if (!solid.has_value()) {
    return std::unexpected(ToPressureFailure(solid.error()));
  }
  scene.solid_on_cpu = std::move(*solid);
  if (scene.run_on == RunOn::kCpu) {
    return {};
  }
  const std::size_t corner_count = std::size_t{tables.block_count} * grid::kCornerPlacesPerBlock;
  constexpr std::size_t kBytesOfPieceSlack = 8192;  // Bytes: the 256-byte rounding of the pieces of a memory.
  const std::size_t byte_count = (corner_count * sizeof(double)) + kBytesOfPieceSlack;
  std::expected<RunMemory, BufferError> memory = BuildRunMemory(RunOn::kGpu, byte_count);
  if (!memory.has_value()) {
    return std::unexpected(ToPressureFailure(memory.error(), byte_count));
  }
  scene.gpu_solid_memory = std::make_unique<RunMemory>(std::move(*memory));
  std::expected<grid::CornerValues<double>, grid::GridFailure> on_gpu =
      grid::BuildCornerValues<double>(*scene.grid, *scene.gpu_solid_memory);
  if (!on_gpu.has_value()) {
    return std::unexpected(ToPressureFailure(on_gpu.error()));
  }
  scene.gpu_solid_distances = std::move(*on_gpu);
  const std::expected<void, grid::GridFailure> written = grid::WriteValues<double>(
      std::span<const double>(scene.solid_on_cpu.stored->distance_to_solid.data(), corner_count),
      &scene.gpu_solid_distances
  );
  if (!written.has_value()) {
    return std::unexpected(ToPressureFailure(written.error()));
  }
  return {};
}

std::expected<std::unique_ptr<DistanceScene>, PressureFailure>
BuildDistanceScene(RunOn run_on, const DistanceCase& distance_case) {
  if (distance_case.material_is_counted.size() != kMaterialCount) {
    return BuildBadInput();
  }
  auto scene = std::make_unique<DistanceScene>();
  scene->distance_case = distance_case;
  scene->run_on = run_on;
  if (const std::expected<void, PressureFailure> grids = BuildSceneGrids(*scene); !grids.has_value()) {
    return std::unexpected(grids.error());
  }
  if (const std::expected<void, PressureFailure> solid = BuildSceneSolid(*scene); !solid.has_value()) {
    return std::unexpected(solid.error());
  }
  const std::vector<particles::MaterialParticlesSettings> materials = BuildLiquids();
  auto eighths = BuildCellEighthParticles(
      run_on,
      *scene->grid,
      distance_case.z_limit,
      materials,
      scene->grid_on_cpu,
      distance_case.drops,
      distance_case.particle_jitter,
      distance_case.material_split
  );
  if (!eighths.has_value()) {
    return std::unexpected(ToPressureFailure(eighths.error()));
  }
  scene->eighths = std::make_unique<CellEighthParticles>(std::move(*eighths));
  auto held = BuildHeldPressureBuffers(BuildSizesForBlocks(scene->grid->counts().cell_blocks), run_on);
  if (!held.has_value()) {
    return std::unexpected(held.error());
  }
  scene->held = std::move(*held);
  return scene;
}

SurfaceDistanceInputs BuildDistanceInputs(const DistanceScene& scene) {
  const SolidCoverage solids = scene.run_on == RunOn::kCpu
      ? scene.solid_on_cpu.coverage()
      : SolidCoverage{.distance_to_solid = &scene.gpu_solid_distances, .solid_normal_velocity = nullptr};
  return {
      .grid = scene.grid,
      .blocks = scene.grid->all_blocks(),
      .particles_try = &scene.eighths->particles_try,
      .material_is_counted = scene.distance_case.material_is_counted,
      .material_index = scene.distance_case.material_index,
      .particle_radius_in_cell_widths = scene.distance_case.particle_radius_in_cell_widths,
      .surface_tension_max = scene.distance_case.surface_tension_max,
      .solids = solids,
  };
}

// For this file only: the buffer of curvature records that `records` points into, the all-liquids one or a material's,
// or null when `records` is empty or points into none of them.
const Buffer<DistancesAtCurvaturePoints>*
FindRecordBuffer(std::span<const DistancesAtCurvaturePoints> records, const PressureArrays& arrays) {
  if (records.empty()) {
    return nullptr;
  }
  if (arrays.curvature_point_distances.data() == records.data()) {
    return &arrays.curvature_point_distances;
  }
  for (const Buffer<DistancesAtCurvaturePoints>& buffer : arrays.one_material_curvature_point_distances) {
    if (buffer.data() == records.data()) {
      return &buffer;
    }
  }
  return nullptr;
}

std::expected<DistanceFieldsOnCpu, PressureFailure>
ReadDistanceFields(const SurfaceDistances& distances, const PressureBuffers& buffers) {
  const std::size_t corner_count = std::size_t{distances.block_count} * grid::kCornerPlacesPerBlock;
  const std::size_t centre_count = std::size_t{distances.block_count} * grid::kCellPlacesPerBlock;
  DistanceFieldsOnCpu fields;
  fields.at_corners.resize(corner_count);
  fields.at_centers.resize(centre_count);
  fields.around_surface_cells.resize(distances.around_surface_cells.size());
  const std::expected<void, BufferError> corners_read =
      ReadBuffer<double>(*distances.at_corners, 0, std::span<double>(fields.at_corners));
  if (!corners_read.has_value()) {
    return std::unexpected(ToPressureFailure(corners_read.error(), corner_count * sizeof(double)));
  }
  const std::expected<void, BufferError> centres_read =
      ReadBuffer<double>(*distances.at_centers, 0, std::span<double>(fields.at_centers));
  if (!centres_read.has_value()) {
    return std::unexpected(ToPressureFailure(centres_read.error(), centre_count * sizeof(double)));
  }
  if (fields.around_surface_cells.empty()) {
    return fields;
  }
  const Buffer<DistancesAtCurvaturePoints>* record_buffer =
      FindRecordBuffer(distances.around_surface_cells, ToPressureArrays(buffers));
  if (record_buffer == nullptr) {
    return std::unexpected(PressureFailure{.error = PressureError::kInternalFault});
  }
  const std::expected<void, BufferError> records_read = ReadBuffer<DistancesAtCurvaturePoints>(
      *record_buffer,
      0,
      std::span<DistancesAtCurvaturePoints>(fields.around_surface_cells)
  );
  if (!records_read.has_value()) {
    return std::unexpected(ToPressureFailure(records_read.error(), 0));
  }
  return fields;
}

std::expected<std::unique_ptr<ReplayCall>, PressureFailure> BuildReplayCall(const DistanceScene& scene) {
  auto replay = std::make_unique<ReplayCall>();
  const DistanceCase& distance_case = scene.distance_case;
  replay->is_read = BuildReadMaskOfCase(distance_case);
  replay->fields.resize(replay->is_read.size());
  std::uint64_t read_particle_count = 0;
  for (std::size_t material = 0; material < replay->is_read.size(); ++material) {
    if (replay->is_read[material] == 0) {
      continue;
    }
    const auto fields = particles::BuildFieldsToRead(scene.eighths->particles_try, material, scene.grid->all_blocks());
    if (!fields.has_value()) {
      return std::unexpected(ToPressureFailure(fields.error()));
    }
    replay->fields[material] = *fields;
    read_particle_count += fields->particle_count;
  }
  const grid::GridTables tables = scene.grid->tables(RunOn::kCpu);
  replay->corner_distance.assign(std::size_t{tables.block_count} * grid::kCornerPlacesPerBlock, 0.0);
  replay->centre_distance.assign(std::size_t{tables.block_count} * grid::kCellPlacesPerBlock, 0.0);
  replay->cell_liquid_moments.resize(std::size_t{tables.block_count} * grid::kCellPlacesPerBlock);
  replay->records.resize(std::size_t{tables.block_count} * grid::kCellPlacesPerBlock);
  const std::size_t corner_count = std::size_t{tables.block_count} * grid::kCornerPlacesPerBlock;
  replay->corner_distance_to_solid.resize(corner_count);
  for (std::size_t place = 0; place < corner_count; ++place) {
    replay->corner_distance_to_solid[place] = scene.solid_on_cpu.stored->distance_to_solid.data()[place];
  }
  replay->call = {
      .tables = tables,
      .blocks = scene.grid->all_blocks(),
      .fields = replay->fields.data(),
      .is_read = replay->is_read.data(),
      .material_count = static_cast<std::uint32_t>(replay->fields.size()),
      .particle_radius_in_cell_widths = distance_case.particle_radius_in_cell_widths,
      .largest_particle_radius =
          ComputeLargestParticleRadius(distance_case.particle_radius_in_cell_widths, tables.frame, read_particle_count),
      .curvature_rule = ComputeCurvatureRuleOfCase(distance_case),
      .corner_distance = replay->corner_distance.data(),
      .centre_distance = replay->centre_distance.data(),
      .cell_liquid_moments = replay->cell_liquid_moments.data(),
      .corner_distance_to_solid = replay->corner_distance_to_solid.data(),
  };
  return replay;
}

std::vector<CellLiquidMoments> BuildMomentsByScan(
    std::span<const particles::ParticleFields> fields,
    std::span<const std::uint8_t> is_read,
    const grid::GridTables& tables
) {
  std::vector<CellLiquidMoments> moments(std::size_t{tables.block_count} * grid::kCellPlacesPerBlock);
  for (std::size_t material = 0; material < fields.size(); ++material) {
    if (is_read[material] == 0) {
      continue;
    }
    for (std::size_t particle = 0; particle < fields[material].particle_count; ++particle) {
      const Vec3 position = fields[material].position[particle];
      const grid::CellPlaceIndex cell = grid::FindCellAt(tables, position);
      if (cell.value == grid::kNoIndex) {
        continue;
      }
      const double half_width =
          0.5 * grid::ComputeCellWidth(tables.frame, particles::ToSizeLevel(fields[material].size_level[particle]));
      const double volume = half_width * half_width * half_width;
      const Vec3 centre = grid::ComputeCellCenter(tables, cell);
      CellLiquidMoments& cell_moments = moments[cell.value];
      cell_moments.liquid_volume += volume;
      cell_moments.liquid_moment.x += volume * (position.x - centre.x);
      cell_moments.liquid_moment.y += volume * (position.y - centre.y);
      cell_moments.liquid_moment.z += volume * (position.z - centre.z);
    }
  }
  return moments;
}

double ComputeSmoothedDistanceByScan(
    std::span<const CellLiquidMoments> moments,
    const grid::GridTables& tables,
    Vec3 point,
    double smoothing_radius
) {
  double weight_sum = 0.0;
  Vec3 weighted_position_sum = {.x = 0.0, .y = 0.0, .z = 0.0};
  for (std::size_t place = 0; place < moments.size(); ++place) {
    const grid::CellPlaceIndex cell = {.value = static_cast<std::uint32_t>(place)};
    if (!grid::ComputeIsActiveCellPlace(tables, cell) || !(moments[place].liquid_volume > 0.0)) {
      continue;
    }
    const Vec3 centre = grid::ComputeCellCenter(tables, cell);
    const Vec3 centroid = {
        .x = centre.x + (moments[place].liquid_moment.x / moments[place].liquid_volume),
        .y = centre.y + (moments[place].liquid_moment.y / moments[place].liquid_volume),
        .z = centre.z + (moments[place].liquid_moment.z / moments[place].liquid_volume),
    };
    const Vec3 offset = point - centroid;
    const double weighted_volume = moments[place].liquid_volume
        * ComputeSmoothingWeight((offset.x * offset.x) + (offset.y * offset.y) + (offset.z * offset.z),
                                 smoothing_radius * smoothing_radius);
    weight_sum += weighted_volume;
    weighted_position_sum.x += weighted_volume * centroid.x;
    weighted_position_sum.y += weighted_volume * centroid.y;
    weighted_position_sum.z += weighted_volume * centroid.z;
  }
  return ComputeSmoothedDistanceFromSums(point, weight_sum, weighted_position_sum, smoothing_radius);
}

namespace {

// A coordinate folded into [low, high] (the walls present) by reflecting it across the wall it lies beyond, again and
// again until it is inside.
double ComputeCoordinateReflectedIntoWalls(double coordinate, const ReferenceAxisWalls& walls) {
  constexpr int kMostReflections = 1000;
  for (int reflection = 0; reflection < kMostReflections; ++reflection) {
    if (walls.has_low && coordinate < walls.low) {
      coordinate = (2.0 * walls.low) - coordinate;
    } else if (walls.has_high && coordinate > walls.high) {
      coordinate = (2.0 * walls.high) - coordinate;
    } else {
      break;
    }
  }
  return coordinate;
}

// The images (m) of the centroid coordinate `centroid` across the walls of one axis that lie within `radius` (m) of
// `point_coordinate` (m): the coordinate of the images listed by loops over the periods of the reflections.
std::vector<double>
FindImagesWithinRadius(double centroid, const ReferenceAxisWalls& walls, double point_coordinate, double radius) {
  std::vector<double> candidates;
  if (walls.has_low && walls.has_high) {
    const double box_width = walls.high - walls.low;
    const int period_count = static_cast<int>(std::ceil((radius + box_width) / (2.0 * box_width))) + 1;
    for (int period = -period_count; period <= period_count; ++period) {
      const double shift = 2.0 * box_width * static_cast<double>(period);
      candidates.push_back(centroid + shift);
      candidates.push_back(((2.0 * walls.low) - centroid) + shift);
    }
  } else {
    candidates.push_back(centroid);
    if (walls.has_low) {
      candidates.push_back((2.0 * walls.low) - centroid);
    } else if (walls.has_high) {
      candidates.push_back((2.0 * walls.high) - centroid);
    }
  }
  std::vector<double> images;
  for (const double candidate : candidates) {
    if (std::abs(candidate - point_coordinate) < radius) {
      images.push_back(candidate);
    }
  }
  return images;
}

bool ComputeIsInsideWalls(double coordinate, const ReferenceAxisWalls& walls) {
  return (!walls.has_low || coordinate >= walls.low) && (!walls.has_high || coordinate <= walls.high);
}

}  // namespace

ReferenceWallBox
FindWallBoxByScan(const std::array<std::vector<double>, 3>& wall_planes, Vec3 record_centre, double record_width) {
  constexpr double kReachInWidths = 4.5;
  constexpr double kReachTolerance = 1e-9;  // m
  const std::array<double, 3> centre = {record_centre.x, record_centre.y, record_centre.z};
  ReferenceWallBox box;
  for (std::size_t axis = 0; axis < 3; ++axis) {
    ReferenceAxisWalls& walls = box.axes[axis];
    for (const double plane : wall_planes[axis]) {
      if (plane < centre[axis] && (!walls.has_low || plane > walls.low)) {
        walls.has_low = true;
        walls.low = plane;
      }
      if (plane > centre[axis] && (!walls.has_high || plane < walls.high)) {
        walls.has_high = true;
        walls.high = plane;
      }
    }
    const double reach = (kReachInWidths * record_width) + kReachTolerance;
    walls.has_low = walls.has_low && centre[axis] - walls.low <= reach;
    walls.has_high = walls.has_high && walls.high - centre[axis] <= reach;
  }
  return box;
}

double ComputeMirroredSmoothedDistanceByScan(
    std::span<const CellLiquidMoments> moments,
    const grid::GridTables& tables,
    Vec3 point,
    double smoothing_radius,
    const ReferenceWallBox& box
) {
  const Vec3 folded_point = {
      .x = ComputeCoordinateReflectedIntoWalls(point.x, box.axes[0]),
      .y = ComputeCoordinateReflectedIntoWalls(point.y, box.axes[1]),
      .z = ComputeCoordinateReflectedIntoWalls(point.z, box.axes[2]),
  };
  double weight_sum = 0.0;
  Vec3 weighted_position_sum = {.x = 0.0, .y = 0.0, .z = 0.0};
  for (std::size_t place = 0; place < moments.size(); ++place) {
    const grid::CellPlaceIndex cell = {.value = static_cast<std::uint32_t>(place)};
    if (!grid::ComputeIsActiveCellPlace(tables, cell) || !(moments[place].liquid_volume > 0.0)) {
      continue;
    }
    const Vec3 centre = grid::ComputeCellCenter(tables, cell);
    const Vec3 centroid = {
        .x = centre.x + (moments[place].liquid_moment.x / moments[place].liquid_volume),
        .y = centre.y + (moments[place].liquid_moment.y / moments[place].liquid_volume),
        .z = centre.z + (moments[place].liquid_moment.z / moments[place].liquid_volume),
    };
    const bool is_in_box = ComputeIsInsideWalls(centroid.x, box.axes[0])
        && ComputeIsInsideWalls(centroid.y, box.axes[1]) && ComputeIsInsideWalls(centroid.z, box.axes[2]);
    if (!is_in_box) {
      continue;
    }
    const std::vector<double> images_x =
        FindImagesWithinRadius(centroid.x, box.axes[0], folded_point.x, smoothing_radius);
    const std::vector<double> images_y =
        FindImagesWithinRadius(centroid.y, box.axes[1], folded_point.y, smoothing_radius);
    const std::vector<double> images_z =
        FindImagesWithinRadius(centroid.z, box.axes[2], folded_point.z, smoothing_radius);
    for (const double image_x : images_x) {
      for (const double image_y : images_y) {
        for (const double image_z : images_z) {
          const Vec3 offset = {
              .x = folded_point.x - image_x,
              .y = folded_point.y - image_y,
              .z = folded_point.z - image_z,
          };
          const double weighted_volume = moments[place].liquid_volume
              * ComputeSmoothingWeight((offset.x * offset.x) + (offset.y * offset.y) + (offset.z * offset.z),
                                       smoothing_radius * smoothing_radius);
          weight_sum += weighted_volume;
          weighted_position_sum.x += weighted_volume * image_x;
          weighted_position_sum.y += weighted_volume * image_y;
          weighted_position_sum.z += weighted_volume * image_z;
        }
      }
    }
  }
  return ComputeSmoothedDistanceFromSums(folded_point, weight_sum, weighted_position_sum, smoothing_radius);
}

}  // namespace fluidity::pressure
