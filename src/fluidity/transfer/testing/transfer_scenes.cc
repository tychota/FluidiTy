#include "fluidity/transfer/testing/transfer_scenes.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "fluidity/base/axis.h"
#include "fluidity/base/buffer.h"
#include "fluidity/base/check_can_run_on.h"
#include "fluidity/base/mat3.h"
#include "fluidity/base/memory_count.h"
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
#include "fluidity/particles/add_particles.h"
#include "fluidity/particles/group_particles_by_block.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particle_memory_estimate.h"
#include "fluidity/particles/particles.h"
#include "fluidity/particles/particles_error.h"
#include "fluidity/particles/particles_storage.h"
#include "fluidity/particles/particles_try.h"
#include "fluidity/particles/testing/particles_support.h"
#include "fluidity/transfer/cells_from_particles.h"
#include "fluidity/transfer/face_value_types.h"
#include "fluidity/transfer/failure_mapping.h"
#include "fluidity/transfer/grid_at_particle.h"
#include "fluidity/transfer/grid_from_particles.h"
#include "fluidity/transfer/grid_snapshot.h"
#include "fluidity/transfer/grid_to_particles.h"
#include "fluidity/transfer/material_set.h"
#include "fluidity/transfer/on_processor_views.h"
#include "fluidity/transfer/particles_to_grid.h"
#include "fluidity/transfer/same_side_weights.h"
#include "fluidity/transfer/solids_at_faces.h"
#include "fluidity/transfer/transfer_arrays.h"
#include "fluidity/transfer/transfer_buffers.h"
#include "fluidity/transfer/transfer_error.h"
#include "fluidity/transfer/transfer_memory_estimate.h"
#include "fluidity/transfer/transfer_settings.h"

namespace fluidity::transfer {
namespace {

constexpr grid::GridVersion kSceneGridVersion{.value = 1};
constexpr std::size_t kFacePlaces = static_cast<std::size_t>(grid::kFacePlacesPerBlock);

// A box of cells of one size level, each axis from its first to its last coordinate, both included.
struct CellBox {
  grid::SizeLevel size_level;
  grid::CellCoord first;
  grid::CellCoord last;
};

std::vector<grid::CellId> BuildCellsOfBox(const CellBox& box) {
  std::vector<grid::CellId> cells;
  for (int z = box.first.z; z <= box.last.z; ++z) {
    for (int y = box.first.y; y <= box.last.y; ++y) {
      for (int x = box.first.x; x <= box.last.x; ++x) {
        cells.push_back(grid::ToCellId(box.size_level, {.x = x, .y = y, .z = z}));
      }
    }
  }
  return cells;
}

std::expected<grid::TestGrid, grid::GridFailure>
BuildSceneGrid(const grid::GridFrame& frame, const std::vector<grid::CellId>& cells, RunOn run_on) {
  const grid::GridInputs inputs{.frame = frame, .active_cells = cells, .version = kSceneGridVersion};
  return grid::BuildTestGrid(inputs, {.max_cell_blocks = particles::kTestGridCellBlocks, .run_on = run_on});
}

contact::Solid ToPlateAt(Vec3 centre, Vec3 normal) {
  const contact::Plate plate{.center = centre, .normal = normal, .half_thickness = 0.01};
  const contact::SolidMotion at_rest;
  return contact::ToSolid(plate, at_rest, kPlateId);
}

// What a stage reads about the solids at one face.
struct FaceAnswer {
  std::uint8_t outside_solid = 1;
  contact::PlateSide side{};
  contact::SolidVelocitySample solid_velocity{};
};

// Whether `position` is inside any solid: the distance to its surface is at most 0.
bool ComputeIsInsideAnySolid(std::span<const contact::Solid> solids, double elapsed, Vec3 position) {
  return std::ranges::any_of(solids, [&](const contact::Solid& solid) {
    const contact::SolidPose pose = contact::ComputeSolidPose(solid, elapsed);
    return contact::ComputeDistanceToSolid(solid, pose, position).distance <= 0;
  });
}

// Writes one FaceAnswer per face place to the three arrays of `solids_at_faces`, then time and grid version. A place
// that holds no face piece gets the empty answer.
std::expected<void, grid::GridFailure> ApplyFaceAnswers(
    SolidsAtFaces& solids_at_faces,
    const grid::StaggeredGrid& staggered_grid,
    double elapsed,
    const std::function<FaceAnswer(Vec3 face_position, double cell_width, Axis axis)>& answer_at_face
) {
  const grid::GridTables tables = staggered_grid.tables(RunOn::kCpu);
  const std::size_t place_count = std::size_t{tables.block_count} * kFacePlaces;
  std::vector<std::uint8_t> outside_solid(place_count);
  std::vector<contact::PlateSide> side(place_count);
  std::vector<contact::SolidVelocitySample> solid_velocity(place_count);
  for (std::size_t place = 0; place < place_count; ++place) {
    FaceAnswer answer;
    if (tables.face_piece_kinds[place] != grid::FacePieceKind::kNotAPiece) {
      const grid::FacePlaceIndex face = {.value = static_cast<std::uint32_t>(place)};
      const double cell_width =
          grid::ComputeCellWidth(tables.frame, grid::ToSizeLevel(tables, grid::ToCellBlockIndex(face)));
      answer = answer_at_face(grid::ComputeFacePosition(tables, face), cell_width, grid::ToAxis(face));
    }
    outside_solid[place] = answer.outside_solid;
    side[place] = answer.side;
    solid_velocity[place] = answer.solid_velocity;
  }
  if (auto written =
          grid::WriteValues<std::uint8_t, grid::kFacePlacesPerBlock>(outside_solid, &solids_at_faces.outside_solid);
      !written.has_value()) {
    return written;
  }
  if (auto written = grid::WriteValues<contact::PlateSide, grid::kFacePlacesPerBlock>(side, &solids_at_faces.side);
      !written.has_value()) {
    return written;
  }
  if (auto written = grid::WriteValues<contact::SolidVelocitySample, grid::kFacePlacesPerBlock>(
          solid_velocity,
          &solids_at_faces.solid_velocity
      );
      !written.has_value()) {
    return written;
  }
  solids_at_faces.time = elapsed;
  solids_at_faces.grid_version = staggered_grid.version();
  return {};
}

// The indexes of the specs of each material, in the order listed.
std::vector<std::vector<std::size_t>> BuildSpecsOfEachMaterial(std::span<const ParticleSpec> specs, std::size_t count) {
  std::vector<std::vector<std::size_t>> specs_of_material(count);
  for (std::size_t spec = 0; spec < specs.size(); ++spec) {
    specs_of_material[specs[spec].material_index].push_back(spec);
  }
  return specs_of_material;
}

particles::ParticlesFailure BuildBadInputFailure() {
  return {.error = particles::ParticlesError::kBadInput};
}

// The arrays AddParticles takes for the specs of one material, with the spans over them.
struct MaterialArrays {
  std::vector<Vec3> position;
  std::vector<Vec3> velocity;
  std::vector<Mat3> fitted_velocity_change;
  std::vector<double> mass;
  std::vector<double> rest_volume;
  std::vector<double> volume_ratio;
  std::vector<particles::ParticleSizeLevel> size_level;
  std::vector<double> ingredient_fractions;
  std::vector<Mat3> springy_deformation;
  std::vector<double> permanent_volume_change;
  std::vector<contact::PlateSide> plate_side;

  [[nodiscard]] particles::NewParticles ToNewParticles() const {
    return {
        .position = position,
        .velocity = velocity,
        .fitted_velocity_change = fitted_velocity_change,
        .mass = mass,
        .rest_volume = rest_volume,
        .volume_ratio = volume_ratio,
        .size_level = size_level,
        .ingredient_fractions = ingredient_fractions,
        .springy_deformation = springy_deformation,
        .permanent_volume_change = permanent_volume_change,
        .plate_side = plate_side,
    };
  }
};

// The size level of the cell that holds `position`, or none when no cell does.
std::optional<particles::ParticleSizeLevel> FindSizeLevelOfCell(const grid::GridTables& tables, Vec3 position) {
  const grid::CellPlaceIndex place = grid::FindCellAt(tables, position);
  if (place.value == grid::kNoIndex) {
    return std::nullopt;
  }
  return particles::ToParticleSizeLevel(grid::ToSizeLevel(tables, grid::ToCellBlockIndex(place)));
}

// Collects the arrays for the specs listed, laid out as the material's settings ask. Fails kBadInput for a spec that
// needs a size level it does not have and no cell gives, or for a material with more than three ingredients.
std::expected<MaterialArrays, particles::ParticlesFailure> BuildMaterialArrays(
    const particles::MaterialParticlesSettings& material,
    std::span<const ParticleSpec> specs,
    std::span<const std::size_t> listed,
    const grid::GridTables& tables
) {
  if (material.ingredient_count > kMixtureIngredientCount) {
    return std::unexpected(BuildBadInputFailure());
  }
  MaterialArrays arrays;
  for (const std::size_t index : listed) {
    const ParticleSpec& spec = specs[index];
    std::optional<particles::ParticleSizeLevel> size_level = spec.size_level;
    if (!size_level.has_value()) {
      size_level = FindSizeLevelOfCell(tables, spec.position);
    }
    if (!size_level.has_value()) {
      return std::unexpected(BuildBadInputFailure());
    }
    arrays.position.push_back(spec.position);
    arrays.velocity.push_back(spec.velocity);
    arrays.fitted_velocity_change.push_back(spec.fitted_velocity_change);
    arrays.mass.push_back(spec.mass);
    arrays.rest_volume.push_back(spec.rest_volume.value_or(spec.mass / 1000));
    arrays.volume_ratio.push_back(spec.volume_ratio);
    arrays.size_level.push_back(*size_level);
    if (material.ingredient_count > 1) {
      for (std::uint32_t ingredient = 0; ingredient < material.ingredient_count; ++ingredient) {
        arrays.ingredient_fractions.push_back(spec.ingredient_fractions[ingredient]);
      }
    }
    if (material.extra_fields.has_springy_deformation) {
      arrays.springy_deformation.push_back(spec.springy_deformation);
    }
    if (material.extra_fields.has_permanent_volume_change) {
      arrays.permanent_volume_change.push_back(0.0);
    }
    if (material.extra_fields.has_plate_side) {
      arrays.plate_side.push_back(spec.plate_side);
    }
  }
  return arrays;
}

// The specs that were added and the spec of each id. `first_id` is the id of the first spec added; ids follow the add
// order, so `spec_of_id[id - first_id]` is the index of the spec of a particle.
struct AddedSpecs {
  std::span<const ParticleSpec> specs;
  std::span<const std::size_t> spec_of_id;
  std::uint64_t first_id;
};

// Writes the flags of each spec to the particles of one material, which the grouping has placed.
std::expected<void, particles::ParticlesFailure> WriteFlags(
    particles::ParticlesTry& particles_try,
    const grid::StaggeredGrid& staggered_grid,
    std::size_t material_index,
    const AddedSpecs& added_specs
) {
  if (particles_try.particle_count(material_index) == 0) {
    return {};
  }
  const grid::CellBlockRange blocks = staggered_grid.all_blocks();
  const std::expected<particles::ParticleFields, particles::ParticlesFailure> fields =
      particles::BuildFieldsToRead(particles_try, material_index, blocks);
  if (!fields.has_value()) {
    return std::unexpected(fields.error());
  }
  const std::expected<particles::ParticleFieldsToChange, particles::ParticlesFailure> change =
      particles::BuildFieldsToChange(
          particles_try,
          material_index,
          blocks,
          particles::ToFieldList({particles::Field::kFlags})
      );
  if (!change.has_value()) {
    return std::unexpected(change.error());
  }
  for (std::size_t particle = 0; particle < fields->particle_count; ++particle) {
    const std::uint64_t id = fields->id[particle];
    change->flags.write[particle] = added_specs.specs[added_specs.spec_of_id[id - added_specs.first_id]].flags;
  }
  return {};
}

// Writes the flags of each spec to the particles of one material of GPU particles, which the grouping has placed. The
// grouping wrote every array of the try's buffers, so the newest flags and ids are there: the ids are read to the CPU,
// the flags are made from them, and the array is written back. BuildFieldsToChange keeps the books of the written
// array, as it does for the CPU.
std::expected<void, particles::ParticlesFailure> WriteFlagsOnGpu(
    particles::Particles& scene_particles,
    particles::ParticlesTry& particles_try,
    const grid::StaggeredGrid& staggered_grid,
    std::size_t material_index,
    const AddedSpecs& added_specs
) {
  const std::size_t particle_count = particles_try.particle_count(material_index);
  if (particle_count == 0) {
    return {};
  }
  const std::expected<particles::ParticleFieldsToChange, particles::ParticlesFailure> change =
      particles::BuildFieldsToChange(
          particles_try,
          material_index,
          staggered_grid.all_blocks(),
          particles::ToFieldList({particles::Field::kFlags})
      );
  if (!change.has_value()) {
    return std::unexpected(change.error());
  }
  particles::MaterialStorage& arrays = particles::ToStorage(scene_particles).arrays[material_index];
  std::vector<std::uint64_t> ids(particle_count);
  std::vector<std::uint8_t> flags(particle_count);
  if (!ReadBuffer(arrays.id.for_try, 0, std::span<std::uint64_t>(ids)).has_value()) {
    return std::unexpected(particles::ParticlesFailure{.error = particles::ParticlesError::kRunOnCallFailed});
  }
  for (std::size_t particle = 0; particle < particle_count; ++particle) {
    flags[particle] = added_specs.specs[added_specs.spec_of_id[ids[particle] - added_specs.first_id]].flags;
  }
  if (!WriteBuffer(std::span<const std::uint8_t>(flags), arrays.flags.for_try, 0).has_value()) {
    return std::unexpected(particles::ParticlesFailure{.error = particles::ParticlesError::kRunOnCallFailed});
  }
  return {};
}

// One value of one particle to write.
struct ParticleWrite {
  std::uint64_t particle_id;
  particles::Field field;
  Vec3 value;
};

// Writes `write.value` to the particle with `write.particle_id` of GPU particles: reads the material's ids, and the
// array the field names, to the CPU, changes the value and writes the array back. Only the position and the velocity
// for the next step are supported. Returns whether the material holds that id.
std::expected<bool, particles::ParticlesFailure> ApplyValueToGpuParticle(
    SceneParticles& scene_particles,
    const grid::StaggeredGrid& staggered_grid,
    std::size_t material,
    const ParticleWrite& write
) {
  const std::size_t particle_count = scene_particles.particles_try.particle_count(material);
  particles::MaterialStorage& arrays = particles::ToStorage(scene_particles.owner->particles).arrays[material];
  std::vector<std::uint64_t> ids(particle_count);
  if (particle_count != 0 && !ReadBuffer(arrays.id.for_try, 0, std::span<std::uint64_t>(ids)).has_value()) {
    return std::unexpected(particles::ParticlesFailure{.error = particles::ParticlesError::kRunOnCallFailed});
  }
  const auto found = std::ranges::find(ids, write.particle_id);
  if (found == ids.end()) {
    return false;
  }
  const bool is_position = write.field == particles::Field::kPosition;
  if (!is_position && write.field != particles::Field::kVelocityForNextStep) {
    return std::unexpected(BuildBadInputFailure());
  }
  const std::expected<particles::ParticleFieldsToChange, particles::ParticlesFailure> change =
      particles::BuildFieldsToChange(
          scene_particles.particles_try,
          material,
          staggered_grid.all_blocks(),
          particles::ToFieldList({write.field})
      );
  if (!change.has_value()) {
    return std::unexpected(change.error());
  }
  Buffer<Vec3>& array = is_position ? arrays.position.for_try : arrays.velocity_for_next_step.for_try;
  std::vector<Vec3> values(particle_count);
  if (!ReadBuffer(array, 0, std::span<Vec3>(values)).has_value()) {
    return std::unexpected(particles::ParticlesFailure{.error = particles::ParticlesError::kRunOnCallFailed});
  }
  values[static_cast<std::size_t>(found - ids.begin())] = write.value;
  if (!WriteBuffer(std::span<const Vec3>(values), array, 0).has_value()) {
    return std::unexpected(particles::ParticlesFailure{.error = particles::ParticlesError::kRunOnCallFailed});
  }
  return true;
}

// Writes the value of `write` into the array that `select_array` names, for the particle with its id.
template <typename SelectArray>
std::expected<void, particles::ParticlesFailure> ApplyValueToParticle(
    SceneParticles& scene_particles,
    const grid::StaggeredGrid& staggered_grid,
    const ParticleWrite& write,
    SelectArray select_array
) {
  const grid::CellBlockRange blocks = staggered_grid.all_blocks();
  for (std::size_t material = 0; material < scene_particles.particles_try.material_count(); ++material) {
    const std::expected<particles::ParticleFields, particles::ParticlesFailure> fields =
        particles::BuildFieldsToRead(scene_particles.particles_try, material, blocks);
    if (!fields.has_value()) {
      return std::unexpected(fields.error());
    }
    if (fields->run_on == RunOn::kGpu) {
      const std::expected<bool, particles::ParticlesFailure> is_written =
          ApplyValueToGpuParticle(scene_particles, staggered_grid, material, write);
      if (!is_written.has_value()) {
        return std::unexpected(is_written.error());
      }
      if (*is_written) {
        return {};
      }
      continue;
    }
    const std::uint64_t* const ids_end = fields->id + fields->particle_count;
    const std::uint64_t* const found = std::find(fields->id, ids_end, write.particle_id);
    if (found == ids_end) {
      continue;
    }
    const auto particle = static_cast<std::size_t>(found - fields->id);
    const std::expected<particles::ParticleFieldsToChange, particles::ParticlesFailure> change =
        particles::BuildFieldsToChange(
            scene_particles.particles_try,
            material,
            blocks,
            particles::ToFieldList({write.field})
        );
    if (!change.has_value()) {
      return std::unexpected(change.error());
    }
    const particles::ArrayToChange<Vec3> array = select_array(*change);
    if (array.read != array.write) {
      std::copy_n(array.read, fields->particle_count, array.write);
    }
    array.write[particle] = write.value;
    return {};
  }
  return std::unexpected(BuildBadInputFailure());
}

// The arrays of the three SolidsAtFaces entries, as the solids design counts them: one array each, per face place.
std::vector<MemoryEstimateEntry> BuildSolidsAtFacesEntries() {
  return {
      {
          .name = "test: solids at faces: outside solid",
          .counted_per = CountedPer::kFacePlace,
          .bytes_each = sizeof(std::uint8_t),
      },
      {
          .name = "test: solids at faces: side",
          .counted_per = CountedPer::kFacePlace,
          .bytes_each = sizeof(contact::PlateSide),
      },
      {
          .name = "test: solids at faces: solid velocity",
          .counted_per = CountedPer::kFacePlace,
          .bytes_each = sizeof(contact::SolidVelocitySample),
      },
  };
}

// Binds each array it is given to `staggered_grid`, keeping the first failure.
class GridBinder {
 public:
  explicit GridBinder(const grid::StaggeredGrid& staggered_grid) : staggered_grid_(staggered_grid) {
  }

  template <typename Values>
  void Bind(Values& values) {
    if (first_failure_.has_value()) {
      return;
    }
    const std::expected<void, grid::GridFailure> bound = grid::ApplyGridVersion(values, staggered_grid_);
    if (!bound.has_value()) {
      first_failure_ = ToTransferFailure(bound.error());
    }
  }

  void BindSolids(SolidsAtFaces& solids_at_faces) {
    Bind(solids_at_faces.outside_solid);
    Bind(solids_at_faces.side);
    Bind(solids_at_faces.solid_velocity);
    solids_at_faces.grid_version = staggered_grid_.version();
  }

  void BindGridFromParticles(GridFromParticles& grid_from_particles) {
    Bind(grid_from_particles.mass);
    Bind(grid_from_particles.momentum);
    Bind(grid_from_particles.force);
    Bind(grid_from_particles.weight_sum);
    Bind(grid_from_particles.velocity);
    Bind(grid_from_particles.value_kind);
    Bind(grid_from_particles.sides_reaching);
    grid_from_particles.grid_version = staggered_grid_.version();
  }

  void BindSnapshot(GridSnapshot& snapshot) {
    Bind(snapshot.velocity);
    Bind(snapshot.value_kind);
    Bind(snapshot.is_source);
    Bind(snapshot.side);
    Bind(snapshot.outside_solid);
    Bind(snapshot.filled);
    // An empty filled_from_solved (kNotKept) has room 0 and is never bound.
    if (snapshot.filled_from_solved.max_cell_blocks() > 0) {
      Bind(snapshot.filled_from_solved);
    }
    snapshot.grid_version = staggered_grid_.version();
  }

  void BindCells(CellsFromParticles& cells_from_particles) {
    Bind(cells_from_particles.mass);
    Bind(cells_from_particles.rest_volume);
    Bind(cells_from_particles.current_volume);
    cells_from_particles.grid_version = staggered_grid_.version();
  }

  [[nodiscard]] const std::optional<TransferFailure>& first_failure() const {
    return first_failure_;
  }

 private:
  const grid::StaggeredGrid& staggered_grid_;
  std::optional<TransferFailure> first_failure_;
};

}  // namespace

std::expected<grid::TestGrid, grid::GridFailure> BuildUniformGrid(RunOn run_on) {
  const grid::GridFrame frame{.origin = {.x = 0, .y = 0, .z = 0}, .biggest_cell_width = 0.1, .size_level_count = 1};
  const CellBox box{
      .size_level = grid::SizeLevel{0},
      .first = {.x = 0, .y = 0, .z = 0},
      .last = {.x = 11, .y = 11, .z = 11},
  };
  return BuildSceneGrid(frame, BuildCellsOfBox(box), run_on);
}

std::expected<grid::TestGrid, grid::GridFailure> BuildSizeStepGrid(RunOn run_on) {
  const grid::GridFrame frame{.origin = {.x = 0, .y = 0, .z = 0}, .biggest_cell_width = 0.2, .size_level_count = 2};
  const CellBox big_cells{
      .size_level = grid::SizeLevel{0},
      .first = {.x = 0, .y = 0, .z = 0},
      .last = {.x = 3, .y = 3, .z = 3},
  };
  const CellBox small_cells{
      .size_level = grid::SizeLevel{1},
      .first = {.x = 8, .y = 0, .z = 0},
      .last = {.x = 15, .y = 7, .z = 7},
  };
  std::vector<grid::CellId> cells = BuildCellsOfBox(big_cells);
  for (const grid::CellId cell : BuildCellsOfBox(small_cells)) {
    cells.push_back(cell);
  }
  return BuildSceneGrid(frame, cells, run_on);
}

std::expected<grid::TestGrid, grid::GridFailure> BuildOneLayerGrid(RunOn run_on) {
  const grid::GridFrame frame{.origin = {.x = 0, .y = 0, .z = 0}, .biggest_cell_width = 0.1, .size_level_count = 1};
  const CellBox box{
      .size_level = grid::SizeLevel{0},
      .first = {.x = 0, .y = 0, .z = 5},
      .last = {.x = 11, .y = 11, .z = 5},
  };
  return BuildSceneGrid(frame, BuildCellsOfBox(box), run_on);
}

contact::Solid PlateAtX(double plane_x) {
  return ToPlateAt({.x = plane_x, .y = 0.6, .z = 0.6}, {.x = 1, .y = 0, .z = 0});
}

contact::Solid PlateAtY(double plane_y) {
  return ToPlateAt({.x = 0.8, .y = plane_y, .z = 0.6}, {.x = 0, .y = 1, .z = 0});
}

contact::Solid ObliqueFloor() {
  const contact::FlatSolid floor{
      .point_on_surface = {.x = 0.6, .y = 0.6, .z = 0.25},
      .normal_out_of_solid = {.x = 0.6, .y = 0, .z = 0.8},
  };
  const contact::SolidMotion at_rest;
  return contact::ToSolid(floor, at_rest, kObliqueFloorId);
}

std::expected<void, grid::GridFailure> ApplySolidsAtFaces(
    SolidsAtFaces& solids_at_faces,
    const grid::StaggeredGrid& staggered_grid,
    std::span<const contact::Solid> solids,
    double elapsed
) {
  const auto answer_at_face = [&](Vec3 face_position, double cell_width, Axis /*axis*/) {
    const contact::SolidVelocitySample sample = contact::ComputeSolidVelocitySample(
        solids.data(),
        static_cast<std::uint32_t>(solids.size()),
        elapsed,
        face_position,
        2.0 * cell_width
    );
    const bool is_inside = ComputeIsInsideAnySolid(solids, elapsed, face_position);
    return FaceAnswer{
        .outside_solid = static_cast<std::uint8_t>(is_inside ? 0 : 1),
        .side = sample.side,
        .solid_velocity = sample,
    };
  };
  return ApplyFaceAnswers(solids_at_faces, staggered_grid, elapsed, answer_at_face);
}

std::expected<void, grid::GridFailure> ApplySolidsAtFacesByFunction(
    SolidsAtFaces& solids_at_faces,
    const grid::StaggeredGrid& staggered_grid,
    double elapsed,
    const std::function<contact::PlateSide(Vec3 face_position, Axis axis)>& plate_side_at_face
) {
  const auto answer_at_face = [&](Vec3 face_position, double /*cell_width*/, Axis axis) {
    return FaceAnswer{.outside_solid = 1, .side = plate_side_at_face(face_position, axis), .solid_velocity = {}};
  };
  return ApplyFaceAnswers(solids_at_faces, staggered_grid, elapsed, answer_at_face);
}

std::vector<particles::MaterialParticlesSettings> BuildSceneMaterials(std::span<const SceneMaterialKind> kinds) {
  std::vector<particles::MaterialParticlesSettings> materials;
  for (std::size_t index = 0; index < kinds.size(); ++index) {
    particles::MaterialParticlesSettings material{
        .material_id = index + 1,
        .max_particle_count = particles::kTestMaxParticleCount,
    };
    switch (kinds[index]) {
      case SceneMaterialKind::kLiquidWithPlateSide:
        material.extra_fields.has_plate_side = true;
        break;
      case SceneMaterialKind::kPlainLiquid:
      case SceneMaterialKind::kGasMarkers:
        break;
      case SceneMaterialKind::kMixtureOfThree:
        material.ingredient_count = static_cast<std::uint32_t>(kMixtureIngredientCount);
        break;
      case SceneMaterialKind::kSpringySolid:
        material.extra_fields.has_springy_deformation = true;
        material.extra_fields.has_plate_side = true;
        material.count_rule = particles::CountRule::kKeepsItsCount;
        break;
    }
    materials.push_back(material);
  }
  return materials;
}

namespace {

// Builds particles on `run_on` for `materials`: on the CPU as BuildTestParticles does, on the GPU as the GPU tests of
// the particles do, with one run memory of the estimate's bytes for the processor. Fails kRunOnCallFailed when the GPU
// cannot run.
std::expected<particles::TestParticles, particles::ParticlesFailure> BuildParticlesOn(
    RunOn run_on,
    std::span<const particles::MaterialParticlesSettings> materials,
    std::size_t max_added_per_try,
    std::uint32_t max_cell_blocks
) {
  if (run_on == RunOn::kCpu) {
    return particles::BuildTestParticles(materials, max_added_per_try, max_cell_blocks);
  }
  if (!CheckCanRunOn(run_on).has_value()) {
    return std::unexpected(particles::ParticlesFailure{.error = particles::ParticlesError::kRunOnCallFailed});
  }
  const particles::ParticlesSettings settings = {
      .materials = materials,
      .max_added_per_try = max_added_per_try,
      .max_cell_blocks = max_cell_blocks,
      .run_on = run_on,
  };
  const std::vector<MemoryEstimateEntry> estimate = particles::BuildParticlesMemoryEstimate(settings);
  const MemoryCounts no_counts;
  const std::uint64_t bytes = ComputeRunMemoryBytes(estimate, no_counts, MemoryWhere::kRunOn);
  std::expected<RunMemory, BufferError> run_memory = BuildRunMemory(run_on, bytes);
  if (!run_memory.has_value()) {
    return std::unexpected(particles::ParticlesFailure{.error = particles::ParticlesError::kOutOfMemory});
  }
  auto owned_memory = std::make_unique<RunMemory>(std::move(*run_memory));
  std::expected<particles::Particles, particles::ParticlesFailure> built_particles =
      particles::BuildParticles(settings, *owned_memory);
  if (!built_particles.has_value()) {
    return std::unexpected(built_particles.error());
  }
  return particles::TestParticles{.run_memory = std::move(owned_memory), .particles = std::move(*built_particles)};
}

// Writes the flags of each spec to the particles of every material of `scene_particles`, on its processor.
std::expected<void, particles::ParticlesFailure> WriteFlagsOfEveryMaterial(
    RunOn run_on,
    particles::Particles& scene_particles,
    particles::ParticlesTry& particles_try,
    const grid::StaggeredGrid& staggered_grid,
    const AddedSpecs& added_specs
) {
  for (std::size_t material = 0; material < particles_try.material_count(); ++material) {
    const std::expected<void, particles::ParticlesFailure> flags_written = run_on == RunOn::kGpu
        ? WriteFlagsOnGpu(scene_particles, particles_try, staggered_grid, material, added_specs)
        : WriteFlags(particles_try, staggered_grid, material, added_specs);
    if (!flags_written.has_value()) {
      return flags_written;
    }
  }
  return {};
}

}  // namespace

std::expected<SceneParticles, particles::ParticlesFailure> BuildSceneParticles(
    RunOn run_on,
    const grid::StaggeredGrid& staggered_grid,
    std::span<const ParticleSpec> specs,
    std::span<const particles::MaterialParticlesSettings> materials,
    const grid::StaggeredGrid* grid_on_cpu
) {
  // Steps: 1 check the request  2 build the particles and a try  3 add each material  4 group  5 write the flags
  // Step 1.
  for (const ParticleSpec& spec : specs) {
    if (spec.material_index >= materials.size()) {
      return std::unexpected(BuildBadInputFailure());
    }
  }
  const std::vector<std::vector<std::size_t>> specs_of_material = BuildSpecsOfEachMaterial(specs, materials.size());

  // Step 2: a material holds up to kTestMaxParticleCount particles, or all its specs when there are more.
  std::vector<particles::MaterialParticlesSettings> limited;
  for (std::size_t material = 0; material < materials.size(); ++material) {
    limited.push_back(materials[material]);
    limited.back().max_particle_count = std::max(particles::kTestMaxParticleCount, specs_of_material[material].size());
  }
  auto built =
      BuildParticlesOn(run_on, limited, std::max<std::size_t>(specs.size(), 1), staggered_grid.max_cell_blocks());
  if (!built.has_value()) {
    return std::unexpected(built.error());
  }
  auto owner = std::make_unique<particles::TestParticles>(std::move(*built));
  std::expected<particles::ParticlesTry, particles::ParticlesFailure> particles_try =
      particles::BuildTry(owner->particles);
  if (!particles_try.has_value()) {
    return std::unexpected(particles_try.error());
  }

  // Step 3: one AddParticles per material, ascending, so ids follow the add order.
  const grid::GridTables tables = (grid_on_cpu != nullptr ? *grid_on_cpu : staggered_grid).tables(RunOn::kCpu);
  std::vector<std::size_t> spec_of_id;
  std::uint64_t first_id = 0;
  for (std::size_t material = 0; material < limited.size(); ++material) {
    const std::vector<std::size_t>& listed = specs_of_material[material];
    if (listed.empty()) {
      continue;
    }
    const std::expected<MaterialArrays, particles::ParticlesFailure> arrays =
        BuildMaterialArrays(limited[material], specs, listed, tables);
    if (!arrays.has_value()) {
      return std::unexpected(arrays.error());
    }
    const std::expected<particles::AddParticlesResult, particles::ParticlesFailure> added =
        particles::AddParticles(*particles_try, material, arrays->ToNewParticles(), particles::AddReason::kFromSource);
    if (!added.has_value()) {
      return std::unexpected(added.error());
    }
    if (spec_of_id.empty()) {
      first_id = added->first_id;
    }
    if (added->first_id != first_id + spec_of_id.size()) {
      return std::unexpected(particles::ParticlesFailure{.error = particles::ParticlesError::kInternalFault});
    }
    for (const std::size_t spec : listed) {
      spec_of_id.push_back(spec);
    }
  }

  // Step 4.
  if (const std::expected<void, particles::ParticlesFailure> grouped =
          particles::GroupParticlesByBlock(*particles_try, staggered_grid);
      !grouped.has_value()) {
    return std::unexpected(grouped.error());
  }

  // Step 5: AddParticles sets the flags itself, so the flags of each spec are written after the grouping, by id.
  const AddedSpecs added_specs = {.specs = specs, .spec_of_id = spec_of_id, .first_id = first_id};
  if (const std::expected<void, particles::ParticlesFailure> flags_written =
          WriteFlagsOfEveryMaterial(run_on, owner->particles, *particles_try, staggered_grid, added_specs);
      !flags_written.has_value()) {
    return std::unexpected(flags_written.error());
  }
  return SceneParticles{.owner = std::move(owner), .particles_try = std::move(*particles_try)};
}

std::expected<void, particles::ParticlesFailure> ApplyVelocityToParticle(
    SceneParticles& scene_particles,
    const grid::StaggeredGrid& staggered_grid,
    std::uint64_t particle_id,
    Vec3 velocity
) {
  return ApplyValueToParticle(
      scene_particles,
      staggered_grid,
      {.particle_id = particle_id, .field = particles::Field::kVelocityForNextStep, .value = velocity},
      [](const particles::ParticleFieldsToChange& change) {
        return change.velocity.for_next_step;
      }
  );
}

std::expected<void, particles::ParticlesFailure> ApplyPositionToParticle(
    SceneParticles& scene_particles,
    const grid::StaggeredGrid& staggered_grid,
    std::uint64_t particle_id,
    Vec3 position
) {
  return ApplyValueToParticle(
      scene_particles,
      staggered_grid,
      {.particle_id = particle_id, .field = particles::Field::kPosition, .value = position},
      [](const particles::ParticleFieldsToChange& change) {
        return change.position;
      }
  );
}

std::vector<ParticleSpec> BuildCloud(int count, Vec3 low, Vec3 high) {
  particles::SplitMix64 generator{.state = particles::kTestSeed};
  std::vector<ParticleSpec> specs;
  for (int particle = 0; particle < count; ++particle) {
    const double x_unit = particles::ComputeNextUnitDouble(generator);
    const double y_unit = particles::ComputeNextUnitDouble(generator);
    const double z_unit = particles::ComputeNextUnitDouble(generator);
    specs.push_back({
        .position =
            {
                .x = low.x + ((high.x - low.x) * x_unit),
                .y = low.y + ((high.y - low.y) * y_unit),
                .z = low.z + ((high.z - low.z) * z_unit),
            },
        .mass = 0.125e-3,
    });
  }
  return specs;
}

std::expected<SceneArrays, TransferFailure> BuildSceneArrays(
    RunOn run_on,
    const particles::Particles& scene_particles,
    const grid::StaggeredGrid& staggered_grid,
    std::uint32_t ingredient_count,
    FilledFromSolved filled_from_solved
) {
  // Steps: 1 size the memory  2 build the arrays in the order of the estimate  3 bind them to the grid
  // Step 1: the estimate of one set, plus the two SolidsAtFaces that solids counts, at the grid's room.
  const std::size_t material_count = scene_particles.material_count();
  std::size_t max_particle_count = 0;
  for (std::size_t material = 0; material < material_count; ++material) {
    max_particle_count += scene_particles.material(material).max_particle_count;
  }
  const std::size_t sets_without_solve = filled_from_solved == FilledFromSolved::kKept ? 0 : 1;
  std::vector<MemoryEstimateEntry> estimate =
      BuildTransferMemoryEstimate(ingredient_count, material_count, 1, sets_without_solve);
  for (int copy = 0; copy < 2; ++copy) {
    for (const MemoryEstimateEntry& entry : BuildSolidsAtFacesEntries()) {
      estimate.push_back(entry);
    }
  }
  const std::uint64_t room = staggered_grid.max_cell_blocks();
  const MemoryCounts counts = {
      .cell_blocks = room,
      .cell_places = std::uint64_t{grid::kCellPlacesPerBlock} * room,
      .face_places = std::uint64_t{grid::kFacePlacesPerBlock} * room,
      .corner_places = std::uint64_t{grid::kCornerPlacesPerBlock} * room,
      .particles = max_particle_count,
  };
  const std::uint64_t block_bytes = ComputeRunMemoryBytes(estimate, counts, MemoryWhere::kRunOn);
  std::expected<RunMemory, BufferError> run_memory = BuildRunMemory(run_on, block_bytes);
  if (!run_memory.has_value()) {
    return std::unexpected(ToTransferFailure(run_memory.error(), block_bytes));
  }
  auto owned_memory = std::make_unique<RunMemory>(std::move(*run_memory));

  // Step 2.
  const auto max_cell_blocks = static_cast<std::uint32_t>(room);
  auto transfer_buffers = BuildTransferBuffers(run_on, max_particle_count, material_count, *owned_memory);
  if (!transfer_buffers.has_value()) {
    return std::unexpected(transfer_buffers.error());
  }
  auto solids_at_start = BuildSolidsAtFaces(run_on, max_cell_blocks, *owned_memory);
  if (!solids_at_start.has_value()) {
    return std::unexpected(solids_at_start.error());
  }
  auto solids_at_end = BuildSolidsAtFaces(run_on, max_cell_blocks, *owned_memory);
  if (!solids_at_end.has_value()) {
    return std::unexpected(solids_at_end.error());
  }
  auto grid_from_particles = BuildGridFromParticles(run_on, max_cell_blocks, *owned_memory);
  if (!grid_from_particles.has_value()) {
    return std::unexpected(grid_from_particles.error());
  }
  auto before_forces =
      BuildGridSnapshot(run_on, max_cell_blocks, GridTime::kBeforeForces, FilledFromSolved::kNotKept, *owned_memory);
  if (!before_forces.has_value()) {
    return std::unexpected(before_forces.error());
  }
  auto after_pressure =
      BuildGridSnapshot(run_on, max_cell_blocks, GridTime::kAfterPressure, filled_from_solved, *owned_memory);
  if (!after_pressure.has_value()) {
    return std::unexpected(after_pressure.error());
  }
  auto cells_from_particles = BuildCellsFromParticles(run_on, max_cell_blocks, ingredient_count, *owned_memory);
  if (!cells_from_particles.has_value()) {
    return std::unexpected(cells_from_particles.error());
  }

  // Step 3: ingredient_volume is a plain buffer and is never bound.
  GridBinder binder(staggered_grid);
  binder.BindSolids(*solids_at_start);
  binder.BindSolids(*solids_at_end);
  binder.BindGridFromParticles(*grid_from_particles);
  binder.BindSnapshot(*before_forces);
  binder.BindSnapshot(*after_pressure);
  binder.BindCells(*cells_from_particles);
  if (binder.first_failure().has_value()) {
    return std::unexpected(*binder.first_failure());
  }
  return SceneArrays{
      .run_memory = std::move(owned_memory),
      .transfer_buffers = std::move(*transfer_buffers),
      .solids_at_start = std::move(*solids_at_start),
      .solids_at_end = std::move(*solids_at_end),
      .grid_from_particles = std::move(*grid_from_particles),
      .before_forces = std::move(*before_forces),
      .after_pressure = std::move(*after_pressure),
      .cells_from_particles = std::move(*cells_from_particles),
  };
}

std::expected<GridFromParticlesWithMemory, TransferFailure> BuildGridFromParticlesByFunction(
    const grid::StaggeredGrid& staggered_grid,
    const SolidsAtFaces& solids,
    MaterialSetKey material_set,
    const std::function<double(Vec3 face_position, Axis axis)>& velocity_at_face
) {
  // Steps: 1 read the solids  2 compute each face  3 build the memory and the arrays  4 write them
  const grid::GridTables tables = staggered_grid.tables(RunOn::kCpu);
  const std::size_t place_count = std::size_t{tables.block_count} * kFacePlaces;

  // Step 1.
  std::vector<std::uint8_t> outside_solid(place_count);
  if (const auto read = grid::ReadValues(solids.outside_solid, outside_solid); !read.has_value()) {
    return std::unexpected(ToTransferFailure(read.error()));
  }
  std::vector<contact::PlateSide> side(place_count);
  if (const auto read = grid::ReadValues(solids.side, side); !read.has_value()) {
    return std::unexpected(ToTransferFailure(read.error()));
  }

  // Step 2.
  std::vector<double> mass(place_count);
  std::vector<double> momentum(place_count);
  std::vector<double> weight_sum(place_count);
  std::vector<double> velocity(place_count);
  std::vector<double> force(place_count);
  std::vector<FaceValueKind> value_kind(place_count, FaceValueKind::kNoValue);
  std::vector<SidesAtFace> sides_reaching(place_count);
  for (std::size_t place = 0; place < place_count; ++place) {
    const bool is_face_piece = tables.face_piece_kinds[place] != grid::FacePieceKind::kNotAPiece;
    if (!is_face_piece || outside_solid[place] == 0) {
      continue;
    }
    const grid::FacePlaceIndex face = {.value = static_cast<std::uint32_t>(place)};
    const double face_velocity = velocity_at_face(grid::ComputeFacePosition(tables, face), grid::ToAxis(face));
    mass[place] = 1.0;
    momentum[place] = face_velocity;
    weight_sum[place] = 1.0;
    velocity[place] = face_velocity;
    value_kind[place] = FaceValueKind::kFromParticles;
    sides_reaching[place].side[0] = side[place];
    sides_reaching[place].count = 1;
  }

  // Step 3: one piece for each array, rounded up as the builders take them.
  const std::size_t room = staggered_grid.max_cell_blocks();
  const std::size_t face_place_count = room * kFacePlaces;
  const std::size_t block_bytes = (5 * ComputeRunMemoryPieceBytes(face_place_count * sizeof(double)))
      + ComputeRunMemoryPieceBytes(face_place_count * sizeof(FaceValueKind))
      + ComputeRunMemoryPieceBytes(face_place_count * sizeof(SidesAtFace));
  std::expected<RunMemory, BufferError> run_memory = BuildRunMemory(RunOn::kCpu, block_bytes);
  if (!run_memory.has_value()) {
    return std::unexpected(ToTransferFailure(run_memory.error(), block_bytes));
  }
  auto owned_memory = std::make_unique<RunMemory>(std::move(*run_memory));
  auto built = BuildGridFromParticles(RunOn::kCpu, static_cast<std::uint32_t>(room), *owned_memory);
  if (!built.has_value()) {
    return std::unexpected(built.error());
  }
  GridFromParticles grid_from_particles = std::move(*built);
  GridBinder binder(staggered_grid);
  binder.BindGridFromParticles(grid_from_particles);
  if (binder.first_failure().has_value()) {
    return std::unexpected(*binder.first_failure());
  }

  // Step 4.
  const auto write_failure = [](const std::expected<void, grid::GridFailure>& written) {
    return std::unexpected(ToTransferFailure(written.error()));
  };
  constexpr int kPlaces = grid::kFacePlacesPerBlock;
  if (const auto written = grid::WriteValues<double, kPlaces>(mass, &grid_from_particles.mass); !written.has_value()) {
    return write_failure(written);
  }
  if (const auto written = grid::WriteValues<double, kPlaces>(momentum, &grid_from_particles.momentum);
      !written.has_value()) {
    return write_failure(written);
  }
  if (const auto written = grid::WriteValues<double, kPlaces>(force, &grid_from_particles.force);
      !written.has_value()) {
    return write_failure(written);
  }
  if (const auto written = grid::WriteValues<double, kPlaces>(weight_sum, &grid_from_particles.weight_sum);
      !written.has_value()) {
    return write_failure(written);
  }
  if (const auto written = grid::WriteValues<double, kPlaces>(velocity, &grid_from_particles.velocity);
      !written.has_value()) {
    return write_failure(written);
  }
  if (const auto written = grid::WriteValues<FaceValueKind, kPlaces>(value_kind, &grid_from_particles.value_kind);
      !written.has_value()) {
    return write_failure(written);
  }
  if (const auto written = grid::WriteValues<SidesAtFace, kPlaces>(sides_reaching, &grid_from_particles.sides_reaching);
      !written.has_value()) {
    return write_failure(written);
  }
  grid_from_particles.step_try = 1;
  grid_from_particles.material_set = material_set;
  return GridFromParticlesWithMemory{
      .run_memory = std::move(owned_memory),
      .grid_from_particles = std::move(grid_from_particles),
  };
}

namespace {

// The words below follow ToFieldWords in transfer_scenes.h. Each helper appends the words of one value to `words`.

void ApplyDoubleWords(double value, std::vector<std::uint64_t>& words) {
  words.push_back(std::bit_cast<std::uint64_t>(value));
}

void ApplyVec3Words(const Vec3& value, std::vector<std::uint64_t>& words) {
  ApplyDoubleWords(value.x, words);
  ApplyDoubleWords(value.y, words);
  ApplyDoubleWords(value.z, words);
}

void ApplyMat3Words(const Mat3& value, std::vector<std::uint64_t>& words) {
  for (const double entry :
       {value.xx, value.xy, value.xz, value.yx, value.yy, value.yz, value.zx, value.zy, value.zz}) {
    ApplyDoubleWords(entry, words);
  }
}

// The side is widened as a signed value, so kAgainstNormal (-1) is the same 64 bits on every compiler.
void ApplyPlateSideWords(const contact::PlateSide& plate_side, std::vector<std::uint64_t>& words) {
  words.push_back(plate_side.plate_id);
  words.push_back(static_cast<std::uint64_t>(static_cast<std::int64_t>(plate_side.side)));
}

void ApplyFilledVelocityWords(const FilledVelocity& filled_velocity, std::vector<std::uint64_t>& words) {
  ApplyPlateSideWords(filled_velocity.side, words);
  ApplyDoubleWords(filled_velocity.velocity, words);
  words.push_back(static_cast<std::uint64_t>(filled_velocity.kind));
}

void ApplySidesAtFaceWords(const SidesAtFace& sides_at_face, std::vector<std::uint64_t>& words) {
  for (const contact::PlateSide& plate_side : sides_at_face.side) {
    ApplyPlateSideWords(plate_side, words);
  }
  words.push_back(sides_at_face.count);
}

void ApplyFilledVelocitiesAtFaceWords(const FilledVelocitiesAtFace& filled, std::vector<std::uint64_t>& words) {
  for (const FilledVelocity& filled_velocity : filled.at_side) {
    ApplyFilledVelocityWords(filled_velocity, words);
  }
}

void ApplySolidVelocitySampleWords(const contact::SolidVelocitySample& sample, std::vector<std::uint64_t>& words) {
  words.push_back(sample.has_solid ? 1U : 0U);
  words.push_back(sample.solid_index);
  ApplyPlateSideWords(sample.side, words);
  ApplyVec3Words(sample.normal_out_of_solid, words);
  ApplyVec3Words(sample.solid_velocity, words);
  ApplyDoubleWords(sample.distance, words);
}

void ApplyMaterialSetKeyWords(const MaterialSetKey& key, std::vector<std::uint64_t>& words) {
  words.push_back(key.lowest_material_index);
  words.push_back(key.counted_material_count);
}

// Copies all the bound values of `values` to `cpu_values`. When the values are bound to no grid, hold a block count
// other than `grid_block_count`, or the copy fails, the running test fails with the name of `values` and the reason,
// and the result is false; `cpu_values` is then unspecified.
template <typename Value, int kPlacesPerBlock>
bool ReadAllValues(
    const char* values_name,
    const grid::GridValues<Value, kPlacesPerBlock>& values,
    std::uint32_t grid_block_count,
    std::vector<Value>& cpu_values
) {
  if (values.grid_version().value == 0) {
    ADD_FAILURE() << "ToFieldWords: " << values_name << " is bound to no grid";
    return false;
  }
  if (values.block_count() != grid_block_count) {
    ADD_FAILURE() << "ToFieldWords: " << values_name << " holds " << values.block_count() << " blocks but the grid has "
                  << grid_block_count;
    return false;
  }
  cpu_values = std::vector<Value>(std::size_t{values.block_count()} * kPlacesPerBlock);
  const std::expected<void, grid::GridFailure> read = grid::ReadValues<Value, kPlacesPerBlock>(values, cpu_values);
  if (!read.has_value()) {
    ADD_FAILURE() << "ToFieldWords: reading " << values_name << " failed with grid error "
                  << static_cast<int>(read.error().error);
    return false;
  }
  return true;
}

// Copies `ingredient_volume` to `cpu_ingredient_volume`, which has the buffer's size. When the copy fails the running
// test fails and the result is false.
bool ReadIngredientVolume(const Buffer<double>& ingredient_volume, std::vector<double>& cpu_ingredient_volume) {
  if (!ReadBuffer(ingredient_volume, std::span<double>(cpu_ingredient_volume)).has_value()) {
    ADD_FAILURE() << "ToFieldWords: reading cells_from_particles.ingredient_volume failed";
    return false;
  }
  return true;
}

// The face places of the blocks of `block_range` that hold a face piece, in index order. Empty with `is_in_grid`
// false, and the running test failed, when the range reaches past the grid's blocks.
struct FacePlacesOfRange {
  bool is_in_grid = false;
  std::vector<std::size_t> places;
};

FacePlacesOfRange FindFacePlacesOfRange(const grid::StaggeredGrid& staggered_grid, grid::CellBlockRange block_range) {
  const grid::GridTables tables = staggered_grid.tables(RunOn::kCpu);
  FacePlacesOfRange found;
  const std::uint64_t end_block = std::uint64_t{block_range.first_block} + block_range.block_count;
  if (end_block > tables.block_count) {
    ADD_FAILURE() << "ToFieldWords: the range of blocks " << block_range.first_block << " + " << block_range.block_count
                  << " reaches past the grid's " << tables.block_count << " blocks";
    return found;
  }
  found.is_in_grid = true;
  const std::size_t first_place = std::size_t{block_range.first_block} * kFacePlaces;
  const std::size_t end_place = static_cast<std::size_t>(end_block) * kFacePlaces;
  for (std::size_t place = first_place; place < end_place; ++place) {
    if (tables.face_piece_kinds[place] != grid::FacePieceKind::kNotAPiece) {
      found.places.push_back(place);
    }
  }
  return found;
}

}  // namespace

std::vector<std::uint64_t> ToFieldWords(const SidesAtFace& sides_at_face) {
  std::vector<std::uint64_t> words;
  ApplySidesAtFaceWords(sides_at_face, words);
  return words;
}

std::vector<std::uint64_t> ToFieldWords(const FilledVelocity& filled_velocity) {
  std::vector<std::uint64_t> words;
  ApplyFilledVelocityWords(filled_velocity, words);
  return words;
}

std::vector<std::uint64_t> ToFieldWords(const TransferFailure& transfer_failure) {
  std::vector<std::uint64_t> words;
  words.push_back(static_cast<std::uint64_t>(transfer_failure.error));
  words.push_back(transfer_failure.particle_id);
  words.push_back(transfer_failure.face.value);
  words.push_back(static_cast<std::uint64_t>(transfer_failure.axis));
  ApplyDoubleWords(transfer_failure.magnitude, words);
  return words;
}

std::vector<std::uint64_t> ToFieldWords(const GridAtParticle& grid_at_particle) {
  std::vector<std::uint64_t> words;
  ApplyVec3Words(grid_at_particle.grid_velocity_at_particle, words);
  ApplyVec3Words(grid_at_particle.own_motion, words);
  ApplyMat3Words(grid_at_particle.fitted_velocity_change, words);
  ApplyMat3Words(grid_at_particle.exact_velocity_change, words);
  words.push_back(static_cast<std::uint64_t>(grid_at_particle.grid_only_reason));
  words.push_back(grid_at_particle.carries_fitted_change ? 1U : 0U);
  return words;
}

std::vector<std::uint64_t> ToFieldWords(const ParticlesToGridResult& particles_to_grid_result) {
  return {particles_to_grid_result.face_count_from_particles, particles_to_grid_result.face_count_too_few_particles};
}

std::vector<std::uint64_t> ToFieldWords(const GridToParticlesResult& grid_to_particles_result) {
  std::vector<std::uint64_t> words;
  words.reserve(grid_to_particles_result.particle_count_by_reason.size());
  for (const std::uint64_t particle_count : grid_to_particles_result.particle_count_by_reason) {
    words.push_back(particle_count);
  }
  return words;
}

std::vector<std::uint64_t> ToFieldWords(
    const grid::StaggeredGrid& staggered_grid,
    grid::CellBlockRange block_range,
    const GridFromParticles& grid_from_particles
) {
  const FacePlacesOfRange found = FindFacePlacesOfRange(staggered_grid, block_range);
  const grid::GridTables tables = staggered_grid.tables(RunOn::kCpu);
  std::vector<double> mass;
  std::vector<double> momentum;
  std::vector<double> force;
  std::vector<double> weight_sum;
  std::vector<double> velocity;
  std::vector<FaceValueKind> value_kind;
  std::vector<SidesAtFace> sides_reaching;
  const bool is_read = found.is_in_grid
      && ReadAllValues("grid_from_particles.mass", grid_from_particles.mass, tables.block_count, mass)
      && ReadAllValues("grid_from_particles.momentum", grid_from_particles.momentum, tables.block_count, momentum)
      && ReadAllValues("grid_from_particles.force", grid_from_particles.force, tables.block_count, force)
      && ReadAllValues("grid_from_particles.weight_sum", grid_from_particles.weight_sum, tables.block_count, weight_sum)
      && ReadAllValues("grid_from_particles.velocity", grid_from_particles.velocity, tables.block_count, velocity)
      && ReadAllValues("grid_from_particles.value_kind", grid_from_particles.value_kind, tables.block_count, value_kind)
      && ReadAllValues("grid_from_particles.sides_reaching",
                       grid_from_particles.sides_reaching,
                       tables.block_count,
                       sides_reaching);
  std::vector<std::uint64_t> words;
  if (!is_read) {
    return words;
  }
  for (const std::size_t place : found.places) {
    ApplyDoubleWords(mass[place], words);
    ApplyDoubleWords(momentum[place], words);
    ApplyDoubleWords(force[place], words);
    ApplyDoubleWords(weight_sum[place], words);
    ApplyDoubleWords(velocity[place], words);
    words.push_back(static_cast<std::uint64_t>(value_kind[place]));
    ApplySidesAtFaceWords(sides_reaching[place], words);
  }
  ApplyMaterialSetKeyWords(grid_from_particles.material_set, words);
  words.push_back(grid_from_particles.grid_version.value);
  words.push_back(grid_from_particles.step_try);
  return words;
}

std::vector<std::uint64_t> ToFieldWords(
    const grid::StaggeredGrid& staggered_grid,
    grid::CellBlockRange block_range,
    const GridSnapshot& grid_snapshot
) {
  const FacePlacesOfRange found = FindFacePlacesOfRange(staggered_grid, block_range);
  const grid::GridTables tables = staggered_grid.tables(RunOn::kCpu);
  std::vector<double> velocity;
  std::vector<FaceValueKind> value_kind;
  std::vector<std::uint8_t> is_source;
  std::vector<contact::PlateSide> side;
  std::vector<std::uint8_t> outside_solid;
  std::vector<FilledVelocitiesAtFace> filled;
  std::vector<FilledVelocitiesAtFace> filled_from_solved;
  const bool has_filled_from_solved = grid_snapshot.filled_from_solved.grid_version().value != 0;
  bool is_read = found.is_in_grid
      && ReadAllValues("grid_snapshot.velocity", grid_snapshot.velocity, tables.block_count, velocity)
      && ReadAllValues("grid_snapshot.value_kind", grid_snapshot.value_kind, tables.block_count, value_kind)
      && ReadAllValues("grid_snapshot.is_source", grid_snapshot.is_source, tables.block_count, is_source)
      && ReadAllValues("grid_snapshot.side", grid_snapshot.side, tables.block_count, side)
      && ReadAllValues("grid_snapshot.outside_solid", grid_snapshot.outside_solid, tables.block_count, outside_solid)
      && ReadAllValues("grid_snapshot.filled", grid_snapshot.filled, tables.block_count, filled);
  if (is_read && has_filled_from_solved) {
    is_read = ReadAllValues(
        "grid_snapshot.filled_from_solved",
        grid_snapshot.filled_from_solved,
        tables.block_count,
        filled_from_solved
    );
  }
  std::vector<std::uint64_t> words;
  if (!is_read) {
    return words;
  }
  words.push_back(static_cast<std::uint64_t>(grid_snapshot.time));
  for (const std::size_t place : found.places) {
    ApplyDoubleWords(velocity[place], words);
    words.push_back(static_cast<std::uint64_t>(value_kind[place]));
    words.push_back(is_source[place]);
    ApplyPlateSideWords(side[place], words);
    words.push_back(outside_solid[place]);
    ApplyFilledVelocitiesAtFaceWords(filled[place], words);
    if (has_filled_from_solved) {
      ApplyFilledVelocitiesAtFaceWords(filled_from_solved[place], words);
    }
  }
  ApplyMaterialSetKeyWords(grid_snapshot.material_set, words);
  words.push_back(grid_snapshot.grid_version.value);
  words.push_back(grid_snapshot.step_try);
  return words;
}

std::vector<std::uint64_t> ToFieldWords(
    const grid::StaggeredGrid& staggered_grid,
    grid::CellBlockRange block_range,
    const CellsFromParticles& cells_from_particles
) {
  const grid::GridTables tables = staggered_grid.tables(RunOn::kCpu);
  const std::uint64_t end_block = std::uint64_t{block_range.first_block} + block_range.block_count;
  std::vector<std::uint64_t> words;
  if (end_block > tables.block_count) {
    ADD_FAILURE() << "ToFieldWords: the range of blocks " << block_range.first_block << " + " << block_range.block_count
                  << " reaches past the grid's " << tables.block_count << " blocks";
    return words;
  }
  constexpr auto kCellPlaces = static_cast<std::size_t>(grid::kCellPlacesPerBlock);
  const std::size_t ingredient_count{cells_from_particles.ingredient_count};
  std::vector<double> mass;
  std::vector<double> rest_volume;
  std::vector<double> current_volume;
  std::vector<double> ingredient_volume(cells_from_particles.ingredient_volume.size());
  const bool is_read = ReadAllValues("cells_from_particles.mass", cells_from_particles.mass, tables.block_count, mass)
      && ReadAllValues("cells_from_particles.rest_volume",
                       cells_from_particles.rest_volume,
                       tables.block_count,
                       rest_volume)
      && ReadAllValues("cells_from_particles.current_volume",
                       cells_from_particles.current_volume,
                       tables.block_count,
                       current_volume)
      && ReadIngredientVolume(cells_from_particles.ingredient_volume, ingredient_volume);
  const std::size_t first_place = std::size_t{block_range.first_block} * kCellPlaces;
  const std::size_t end_place = static_cast<std::size_t>(end_block) * kCellPlaces;
  if (!is_read) {
    return words;
  }
  if (std::size_t{tables.block_count} * kCellPlaces * ingredient_count > ingredient_volume.size()) {
    ADD_FAILURE() << "ToFieldWords: cells_from_particles.ingredient_volume holds " << ingredient_volume.size()
                  << " values but the grid and ingredient_count need at least "
                  << std::size_t{tables.block_count} * kCellPlaces * ingredient_count;
    return words;
  }
  for (std::size_t place = first_place; place < end_place; ++place) {
    ApplyDoubleWords(mass[place], words);
    ApplyDoubleWords(rest_volume[place], words);
    ApplyDoubleWords(current_volume[place], words);
    for (std::size_t ingredient = 0; ingredient < ingredient_count; ++ingredient) {
      ApplyDoubleWords(ingredient_volume[(place * ingredient_count) + ingredient], words);
    }
  }
  words.push_back(cells_from_particles.ingredient_count);
  ApplyMaterialSetKeyWords(cells_from_particles.material_set, words);
  words.push_back(cells_from_particles.grid_version.value);
  words.push_back(cells_from_particles.step_try);
  return words;
}

std::vector<std::uint64_t> ToFieldWords(
    const grid::StaggeredGrid& staggered_grid,
    grid::CellBlockRange block_range,
    const SolidsAtFaces& solids_at_faces
) {
  const FacePlacesOfRange found = FindFacePlacesOfRange(staggered_grid, block_range);
  const grid::GridTables tables = staggered_grid.tables(RunOn::kCpu);
  std::vector<std::uint8_t> outside_solid;
  std::vector<contact::PlateSide> side;
  std::vector<contact::SolidVelocitySample> solid_velocity;
  const bool is_read = found.is_in_grid
      && ReadAllValues("solids_at_faces.outside_solid",
                       solids_at_faces.outside_solid,
                       tables.block_count,
                       outside_solid)
      && ReadAllValues("solids_at_faces.side", solids_at_faces.side, tables.block_count, side)
      && ReadAllValues("solids_at_faces.solid_velocity",
                       solids_at_faces.solid_velocity,
                       tables.block_count,
                       solid_velocity);
  std::vector<std::uint64_t> words;
  if (!is_read) {
    return words;
  }
  for (const std::size_t place : found.places) {
    words.push_back(outside_solid[place]);
    ApplyPlateSideWords(side[place], words);
    ApplySolidVelocitySampleWords(solid_velocity[place], words);
  }
  ApplyDoubleWords(solids_at_faces.time, words);
  words.push_back(solids_at_faces.grid_version.value);
  return words;
}

// ---- the scenes of ParticlesToGrid ---------------------------------------------------------------------------------

namespace {

constexpr contact::PlateSide kAgainstPlate = {.plate_id = kPlateId, .side = contact::SolidSide::kAgainstNormal};
constexpr contact::PlateSide kAlongPlate = {.plate_id = kPlateId, .side = contact::SolidSide::kAlongNormal};

std::expected<grid::TestGrid, grid::GridFailure> BuildGridOfKind(SceneGridKind grid_kind, RunOn run_on) {
  switch (grid_kind) {
    case SceneGridKind::kUniform:
      return BuildUniformGrid(run_on);
    case SceneGridKind::kSizeStep:
      return BuildSizeStepGrid(run_on);
    case SceneGridKind::kOneLayer:
      break;
  }
  return BuildOneLayerGrid(run_on);
}

// True when ComputeParticleSums finds a face on `plate_side` on every axis for a particle at `position`.
bool ComputeHasFacesOnSide(
    const grid::GridTables& tables,
    const SolidsAtFacesOnProcessor& solids,
    Vec3 position,
    contact::PlateSide plate_side
) {
  TransferError error = TransferError::kInternalFault;
  Axis failing_axis = Axis::kX;
  ComputeParticleSums(tables, position, plate_side, solids, &error, &failing_axis);
  return error == TransferError::kNone;
}

// The plate side a particle at `position` is given in a scene: `preferred` when it has faces on that side on every
// axis, else the other plate side, else no plate. None when no side has faces.
std::optional<contact::PlateSide> FindSideOfParticle(
    const grid::GridTables& tables,
    const SolidsAtFacesOnProcessor& solids,
    Vec3 position,
    contact::PlateSide preferred
) {
  const contact::PlateSide other = preferred == kAgainstPlate ? kAlongPlate : kAgainstPlate;
  for (const contact::PlateSide candidate : {preferred, other, contact::PlateSide{}}) {
    if (ComputeHasFacesOnSide(tables, solids, position, candidate)) {
      return candidate;
    }
  }
  return std::nullopt;
}

// Draws a value in [-1, 1].
double ComputeNextSignedDouble(particles::SplitMix64& generator) {
  return (2.0 * particles::ComputeNextUnitDouble(generator)) - 1.0;
}

// Gives each spec of `specs` a random velocity and fitted change, and a mass of 1 to 1.4 times 0.125e-3 kg. Every third
// spec does not carry its fitted change.
void ApplyRandomValues(std::vector<ParticleSpec>& specs, std::uint64_t seed) {
  particles::SplitMix64 generator{.state = seed};
  std::size_t index = 0;
  for (ParticleSpec& spec : specs) {
    spec.mass = 0.125e-3 * (1.0 + (0.1 * static_cast<double>(index % 5)));
    spec.velocity = {
        .x = ComputeNextSignedDouble(generator),
        .y = ComputeNextSignedDouble(generator),
        .z = ComputeNextSignedDouble(generator),
    };
    spec.fitted_velocity_change = {
        .xx = ComputeNextSignedDouble(generator),
        .xy = ComputeNextSignedDouble(generator),
        .xz = ComputeNextSignedDouble(generator),
        .yx = ComputeNextSignedDouble(generator),
        .yy = ComputeNextSignedDouble(generator),
        .yz = ComputeNextSignedDouble(generator),
        .zx = ComputeNextSignedDouble(generator),
        .zy = ComputeNextSignedDouble(generator),
        .zz = ComputeNextSignedDouble(generator),
    };
    spec.flags =
        index % 3 == 0 ? particles::kHasOwnMotion : (particles::kCarriesFittedChange | particles::kHasOwnMotion);
    ++index;
  }
}

// A symmetric matrix with entries drawn from [-1e3, 1e3] Pa by `generator`.
Mat3 BuildSymmetricForceMatrix(particles::SplitMix64& generator) {
  const auto draw = [&generator] {
    return 1e3 * ComputeNextSignedDouble(generator);
  };
  const double xx = draw();
  const double yy = draw();
  const double zz = draw();
  const double xy = draw();
  const double xz = draw();
  const double yz = draw();
  return {.xx = xx, .xy = xy, .xz = xz, .yx = xy, .yy = yy, .yz = yz, .zx = xz, .zy = yz, .zz = zz};
}

// Two materials with one random symmetric force matrix for each particle: 120 particles of the plain liquid in
// [0.3, 0.8)^3 with random velocities and fitted changes and a rest volume of 1e-3 m3, material 0 for the even draws
// and material 1 for the odd ones. The faces' forces are not 0, since each particle's matrix is not 0.
ParticlesToGridCase BuildInternalForceCase() {
  ParticlesToGridCase scene_case;
  scene_case.name = "InternalForceOfTwoMaterials";
  scene_case.kinds = {SceneMaterialKind::kPlainLiquid, SceneMaterialKind::kPlainLiquid};
  scene_case.specs = BuildCloud(120, {.x = 0.3, .y = 0.3, .z = 0.3}, {.x = 0.8, .y = 0.8, .z = 0.8});
  ApplyRandomValues(scene_case.specs, particles::kTestSeed + 9);
  std::size_t index = 0;
  for (ParticleSpec& spec : scene_case.specs) {
    spec.rest_volume = 1e-3;
    spec.material_index = index % 2;
    ++index;
  }
  scene_case.has_internal_force = true;
  return scene_case;
}

// The force matrices of `scene_case` on `run_on`: one buffer for each material with a matrix for each of its particles,
// written with WriteBuffer so that a GPU buffer holds them, and the pointer to each buffer's first matrix.
// Fails: the failure of BuildBuffer or WriteBuffer, as a TransferFailure.
std::expected<void, TransferFailure>
BuildInternalForce(RunOn run_on, const ParticlesToGridCase& scene_case, ParticlesToGridScene& scene) {
  std::vector<std::size_t> particle_count_of_material(scene_case.kinds.size(), 0);
  for (const ParticleSpec& spec : scene_case.specs) {
    ++particle_count_of_material[spec.material_index];
  }
  particles::SplitMix64 generator{.state = particles::kTestSeed + 13};
  for (const std::size_t particle_count : particle_count_of_material) {
    std::vector<Mat3> matrices;
    matrices.reserve(particle_count);
    for (std::size_t particle = 0; particle < particle_count; ++particle) {
      matrices.push_back(BuildSymmetricForceMatrix(generator));
    }
    std::expected<Buffer<Mat3>, BufferError> buffer = BuildBuffer<Mat3>(run_on, particle_count);
    if (!buffer.has_value()) {
      return std::unexpected(ToTransferFailure(buffer.error(), particle_count * sizeof(Mat3)));
    }
    const std::expected<void, BufferError> written = WriteBuffer<Mat3>(std::span<const Mat3>(matrices), *buffer);
    if (!written.has_value()) {
      return std::unexpected(ToTransferFailure(written.error(), particle_count * sizeof(Mat3)));
    }
    scene.internal_force_per_area.push_back(buffer->data());
    scene.internal_force_buffers.push_back(std::move(*buffer));
  }
  return {};
}

// One cloud in the middle of the uniform grid, no solid.
ParticlesToGridCase BuildInteriorCloudCase() {
  ParticlesToGridCase scene_case;
  scene_case.name = "InteriorCloudNoPlate";
  scene_case.kinds = {SceneMaterialKind::kPlainLiquid};
  scene_case.specs = BuildCloud(300, {.x = 0.3, .y = 0.3, .z = 0.3}, {.x = 0.9, .y = 0.9, .z = 0.9});
  ApplyRandomValues(scene_case.specs, particles::kTestSeed + 3);
  return scene_case;
}

// A cloud across the size step with a plate at y = 0.4 m. The side of each particle comes from a probe scene with the
// same grid and plate and no particle.
std::expected<ParticlesToGridCase, TransferFailure> BuildSizeStepPlateCase() {
  ParticlesToGridCase scene_case;
  scene_case.name = "SizeStepCloudWithPlate";
  scene_case.grid_kind = SceneGridKind::kSizeStep;
  scene_case.kinds = {SceneMaterialKind::kLiquidWithPlateSide};
  scene_case.solids = {PlateAtY(0.4)};
  ParticlesToGridCase probe_case = scene_case;
  probe_case.name = "probe";
  const std::expected<ParticlesToGridScene, TransferFailure> probe = BuildParticlesToGridScene(RunOn::kCpu, probe_case);
  if (!probe.has_value()) {
    return std::unexpected(probe.error());
  }
  const grid::GridTables tables = probe->grid_on_cpu().tables(RunOn::kCpu);
  const SolidsAtFacesOnProcessor solids = ToSolidsAtFacesOnProcessor(probe->scene_arrays.solids_at_start);
  scene_case.specs = BuildCloud(200, {.x = 0.1, .y = 0.1, .z = 0.1}, {.x = 1.5, .y = 0.7, .z = 0.7});
  ApplyRandomValues(scene_case.specs, particles::kTestSeed + 1);
  for (ParticleSpec& spec : scene_case.specs) {
    const contact::PlateSide preferred = spec.position.y > 0.4 ? kAlongPlate : kAgainstPlate;
    const std::optional<contact::PlateSide> side = FindSideOfParticle(tables, solids, spec.position, preferred);
    if (!side.has_value()) {
      return std::unexpected(TransferFailure{.error = TransferError::kInternalFault});
    }
    spec.plate_side = *side;
  }
  return scene_case;
}

// 150 particles of two materials in [0.3, 0.6)^3, drawn from the seed: a particle's velocity has a random sign and a
// size from 1e-6 to 1e6 m/s on each axis, so the order of the additions shows in the bits of a sum. Material 0 takes
// the even draws and material 1 the odd ones.
std::vector<ParticleSpec> BuildWideRangeSpecs() {
  std::vector<ParticleSpec> specs = BuildCloud(150, {.x = 0.3, .y = 0.3, .z = 0.3}, {.x = 0.6, .y = 0.6, .z = 0.6});
  particles::SplitMix64 generator{.state = particles::kTestSeed + 7};
  const auto draw = [&generator] {
    const double sign = particles::ComputeNextUnitDouble(generator) < 0.5 ? -1.0 : 1.0;
    return sign * std::pow(10.0, (12.0 * particles::ComputeNextUnitDouble(generator)) - 6.0);
  };
  std::size_t index = 0;
  for (ParticleSpec& spec : specs) {
    spec.velocity = {.x = draw(), .y = draw(), .z = draw()};
    spec.mass = 1.0 + (0.25 * static_cast<double>(index % 4));
    spec.material_index = index % 2;
    ++index;
  }
  return specs;
}

// `count` particles of mass 1 kg and velocity {1, 0, 0} m/s along a line of the uniform grid at y = z = 0.15 m.
std::vector<ParticleSpec> BuildFillerSpecs(std::size_t count) {
  std::vector<ParticleSpec> specs;
  for (std::size_t index = 0; index < count; ++index) {
    ParticleSpec spec;
    spec.position = {.x = 0.05 + (0.1 * static_cast<double>((index + 1) % 12)), .y = 0.15, .z = 0.15};
    spec.mass = 1.0;
    spec.velocity = {.x = 1.0, .y = 0.0, .z = 0.0};
    specs.push_back(spec);
  }
  return specs;
}

// The side a face carries in the three-sides case, by the height of its centre: below 0.52 m no plate, from 0.52 to
// 0.68 m the plate kPlateId against its normal, from 0.68 m a plate 9 along its normal.
contact::PlateSide FindSideByHeight(Vec3 face_position, Axis /*axis*/) {
  constexpr contact::PlateSide kOtherPlateAlong = {.plate_id = 9, .side = contact::SolidSide::kAlongNormal};
  if (face_position.z < 0.52) {
    return {};
  }
  return face_position.z < 0.68 ? kAgainstPlate : kOtherPlateAlong;
}

// Eighteen particles of two materials (ids 1 to 14 of material 0, 15 to 18 of material 1); the velocities of the ids 5,
// 12 and 16 are +infinity after the grouping. Id 12 stands in an earlier cell place than id 5.
ParticlesToGridCase BuildNonFiniteVelocityCase() {
  ParticlesToGridCase scene_case;
  scene_case.name = "NonFiniteVelocityLowestIdIsFive";
  scene_case.kinds = {SceneMaterialKind::kLiquidWithPlateSide, SceneMaterialKind::kLiquidWithPlateSide};
  scene_case.specs = BuildFillerSpecs(18);
  for (std::size_t index = 14; index < 18; ++index) {
    scene_case.specs[index].material_index = 1;
  }
  scene_case.specs[11].position = {.x = 0.45, .y = 0.45, .z = 0.45};
  scene_case.specs[4].position = {.x = 0.45, .y = 0.65, .z = 0.65};
  const Vec3 infinite = {.x = std::numeric_limits<double>::infinity(), .y = 0.0, .z = 0.0};
  scene_case.velocity_after_grouping = {{5, infinite}, {12, infinite}, {16, infinite}};
  return scene_case;
}

// Ids 9 and 4 of material 0 and id 14 of material 1 carry a plate side that no face carries (no solid), so none has a
// same-side face; the lowest id, 4, is reported, with the axis X.
ParticlesToGridCase BuildNoSameSideCase() {
  ParticlesToGridCase scene_case;
  scene_case.name = "NoFaceOnSameSideLowestIdIsFour";
  scene_case.kinds = {SceneMaterialKind::kLiquidWithPlateSide, SceneMaterialKind::kLiquidWithPlateSide};
  scene_case.specs = BuildFillerSpecs(14);
  scene_case.specs[8].position = {.x = 0.45, .y = 0.65, .z = 0.45};
  scene_case.specs[3].position = {.x = 0.45, .y = 0.75, .z = 0.65};
  scene_case.specs[8].plate_side = kAgainstPlate;
  scene_case.specs[3].plate_side = kAgainstPlate;
  scene_case.specs[13].material_index = 1;
  scene_case.specs[13].plate_side = kAgainstPlate;
  return scene_case;
}

// Ids 28, 29 and 30 stand at heights 0.49, 0.56 and 0.69 m on three different plate sides, each with faces of its own
// side around it, so a third side reaches the faces at the middle height.
ParticlesToGridCase BuildThreeSidesCase() {
  ParticlesToGridCase scene_case;
  scene_case.name = "ThreeSidesAtFace";
  scene_case.kinds = {SceneMaterialKind::kLiquidWithPlateSide};
  scene_case.specs = BuildFillerSpecs(30);
  scene_case.specs[27].position = {.x = 0.55, .y = 0.55, .z = 0.49};
  scene_case.specs[28].position = {.x = 0.55, .y = 0.55, .z = 0.56};
  scene_case.specs[28].plate_side = kAgainstPlate;
  scene_case.specs[29].position = {.x = 0.55, .y = 0.55, .z = 0.69};
  scene_case.specs[29].plate_side = {.plate_id = 9, .side = contact::SolidSide::kAlongNormal};
  scene_case.plate_side_at_face = FindSideByHeight;
  return scene_case;
}

}  // namespace

std::vector<ParticlesToGridCase> BuildParticlesToGridCases() {
  std::vector<ParticlesToGridCase> cases;
  cases.push_back(BuildInteriorCloudCase());

  const std::expected<ParticlesToGridCase, TransferFailure> size_step_case = BuildSizeStepPlateCase();
  EXPECT_TRUE(size_step_case.has_value()) << "the size step case cannot be built";
  if (size_step_case.has_value()) {
    cases.push_back(*size_step_case);
  }

  ParticlesToGridCase two_materials;
  two_materials.name = "TwoCountedMaterialsOfWideRangeVelocities";
  two_materials.kinds = {SceneMaterialKind::kLiquidWithPlateSide, SceneMaterialKind::kLiquidWithPlateSide};
  two_materials.specs = BuildWideRangeSpecs();
  cases.push_back(two_materials);

  ParticlesToGridCase second_only = two_materials;
  second_only.name = "SecondOfTwoMaterialsCounted";
  second_only.material_is_counted = {0, 1};
  cases.push_back(second_only);

  ParticlesToGridCase sparse;
  sparse.name = "SparseCloudWithAMinimumWeightSum";
  sparse.kinds = {SceneMaterialKind::kPlainLiquid};
  sparse.specs = BuildCloud(40, {.x = 0.3, .y = 0.3, .z = 0.3}, {.x = 0.9, .y = 0.9, .z = 0.9});
  ApplyRandomValues(sparse.specs, particles::kTestSeed + 5);
  sparse.min_weight_sum_at_face = 0.3;
  cases.push_back(sparse);
  cases.push_back(BuildInternalForceCase());

  cases.push_back(BuildNonFiniteVelocityCase());
  cases.push_back(BuildNoSameSideCase());
  cases.push_back(BuildThreeSidesCase());
  return cases;
}

namespace {

// For this file only: BuildParticlesToGridScene with the scene's ingredient count given, so a scene of mixtures can
// build the arrays of ComputeCellsFromParticles with room for every ingredient.
std::expected<ParticlesToGridScene, TransferFailure>
BuildSceneOfCase(RunOn run_on, const ParticlesToGridCase& scene_case, std::uint32_t ingredient_count) {
  // Steps: 1 the grids  2 the particles  3 the arrays  4 the solids  5 the velocities after the grouping  6 the forces
  // Step 1: the grid on the processor and, for the GPU, its twin on the CPU.
  auto built_grid = BuildGridOfKind(scene_case.grid_kind, run_on);
  if (!built_grid.has_value()) {
    return std::unexpected(ToTransferFailure(built_grid.error()));
  }
  auto test_grid = std::make_unique<grid::TestGrid>(std::move(*built_grid));
  std::unique_ptr<grid::TestGrid> cpu_grid;
  if (run_on == RunOn::kGpu) {
    auto built_twin = BuildGridOfKind(scene_case.grid_kind, RunOn::kCpu);
    if (!built_twin.has_value()) {
      return std::unexpected(ToTransferFailure(built_twin.error()));
    }
    cpu_grid = std::make_unique<grid::TestGrid>(std::move(*built_twin));
  }
  const grid::StaggeredGrid& grid_on_cpu = cpu_grid != nullptr ? cpu_grid->grid : test_grid->grid;
  std::vector<std::uint8_t> material_is_counted = scene_case.material_is_counted;
  if (material_is_counted.empty()) {
    material_is_counted.assign(scene_case.kinds.size(), 1);
  }
  if (material_is_counted.size() != scene_case.kinds.size()) {
    return std::unexpected(TransferFailure{.error = TransferError::kBadInput});
  }

  // Step 2.
  const std::vector<particles::MaterialParticlesSettings> materials = BuildSceneMaterials(scene_case.kinds);
  auto scene_particles = BuildSceneParticles(
      run_on,
      test_grid->grid,
      scene_case.specs,
      materials,
      cpu_grid != nullptr ? &cpu_grid->grid : nullptr
  );
  if (!scene_particles.has_value()) {
    return std::unexpected(ToTransferFailure(scene_particles.error()));
  }

  // Step 3.
  auto scene_arrays = BuildSceneArrays(
      run_on,
      scene_particles->owner->particles,
      test_grid->grid,
      ingredient_count,
      FilledFromSolved::kNotKept
  );
  if (!scene_arrays.has_value()) {
    return std::unexpected(scene_arrays.error());
  }

  // Step 4: the arrays are written through the grid on the CPU, which gives the face centres.
  const std::expected<void, grid::GridFailure> solids_applied = scene_case.plate_side_at_face
      ? ApplySolidsAtFacesByFunction(scene_arrays->solids_at_start, grid_on_cpu, 0.0, scene_case.plate_side_at_face)
      : ApplySolidsAtFaces(scene_arrays->solids_at_start, grid_on_cpu, scene_case.solids, 0.0);
  if (!solids_applied.has_value()) {
    return std::unexpected(ToTransferFailure(solids_applied.error()));
  }

  // Step 5.
  for (const std::pair<std::uint64_t, Vec3>& velocity : scene_case.velocity_after_grouping) {
    const std::expected<void, particles::ParticlesFailure> written =
        ApplyVelocityToParticle(*scene_particles, test_grid->grid, velocity.first, velocity.second);
    if (!written.has_value()) {
      return std::unexpected(ToTransferFailure(written.error()));
    }
  }
  ParticlesToGridScene scene = {
      .test_grid = std::move(test_grid),
      .cpu_grid = std::move(cpu_grid),
      .scene_particles = std::move(*scene_particles),
      .scene_arrays = std::move(*scene_arrays),
      .material_is_counted = std::move(material_is_counted),
      .settings = {.min_weight_sum_at_face = scene_case.min_weight_sum_at_face},
      .internal_force_buffers = {},
      .internal_force_per_area = {},
  };

  // Step 6: the force matrices on the scene's processor.
  if (scene_case.has_internal_force) {
    if (const std::expected<void, TransferFailure> built = BuildInternalForce(run_on, scene_case, scene);
        !built.has_value()) {
      return std::unexpected(built.error());
    }
  }
  return scene;
}

}  // namespace

std::expected<ParticlesToGridScene, TransferFailure>
BuildParticlesToGridScene(RunOn run_on, const ParticlesToGridCase& scene_case) {
  return BuildSceneOfCase(run_on, scene_case, 1);
}

std::expected<ParticlesToGridResult, TransferFailure>
ApplyParticlesToGridToScene(ParticlesToGridScene& scene, grid::CellBlockRange blocks) {
  const ParticlesToGridInputs inputs = {
      .grid = scene.test_grid->grid,
      .blocks = blocks,
      .particles_try = scene.scene_particles.particles_try,
      .material_is_counted = scene.material_is_counted,
      .solids_at_start = scene.scene_arrays.solids_at_start,
      .internal_force_per_area = scene.internal_force_per_area,
      .step_try = 1,
  };
  return ParticlesToGrid(
      inputs,
      scene.settings,
      scene.scene_arrays.grid_from_particles,
      scene.scene_arrays.transfer_buffers
  );
}

namespace {

// For this file only: the ingredients a material of `kind` has.
std::uint32_t ComputeIngredientCountOfKind(SceneMaterialKind kind) {
  return kind == SceneMaterialKind::kMixtureOfThree ? static_cast<std::uint32_t>(kMixtureIngredientCount) : 1U;
}

// Gives each spec of `specs` the material index `index % kinds.size()` (so the materials stand together in every
// cell), a mass of 1e-6 to 1 kg (a ratio of up to 1e6, so the order of the additions shows in the bits of a sum), a
// rest volume of 1e-4 to 2e-4 m3, a volume ratio of 0.5 to 1.5, and, for a mixture, three random fractions that sum
// to 1.
void ApplyRandomAmounts(
    std::vector<ParticleSpec>& specs,
    std::span<const SceneMaterialKind> kinds,
    std::uint64_t seed
) {
  particles::SplitMix64 generator{.state = seed};
  std::size_t index = 0;
  for (ParticleSpec& spec : specs) {
    spec.material_index = index % kinds.size();
    spec.mass = std::pow(10.0, (6.0 * particles::ComputeNextUnitDouble(generator)) - 6.0);
    spec.rest_volume = 1e-4 * (1.0 + particles::ComputeNextUnitDouble(generator));
    spec.volume_ratio = 0.5 + particles::ComputeNextUnitDouble(generator);
    const double first_fraction = particles::ComputeNextUnitDouble(generator);
    const double second_fraction = (1.0 - first_fraction) * particles::ComputeNextUnitDouble(generator);
    spec.ingredient_fractions = {first_fraction, second_fraction, 1.0 - first_fraction - second_fraction};
    ++index;
  }
}

// A case with the given kinds, grid, cloud and mask, its amounts drawn from `seed`.
ParticlesToGridCase BuildAmountsCase(
    const std::string& name,
    SceneGridKind grid_kind,
    std::vector<SceneMaterialKind> kinds,
    std::vector<ParticleSpec> specs,
    std::uint64_t seed
) {
  ParticlesToGridCase scene_case;
  scene_case.name = name;
  scene_case.grid_kind = grid_kind;
  scene_case.kinds = std::move(kinds);
  scene_case.specs = std::move(specs);
  ApplyRandomAmounts(scene_case.specs, scene_case.kinds, seed);
  return scene_case;
}

}  // namespace

std::vector<ParticlesToGridCase> BuildCellsFromParticlesCases() {
  const std::vector<SceneMaterialKind> three_kinds = {
      SceneMaterialKind::kPlainLiquid,
      SceneMaterialKind::kMixtureOfThree,
      SceneMaterialKind::kGasMarkers,
  };
  std::vector<ParticlesToGridCase> cases;
  cases.push_back(BuildAmountsCase(
      "CloudOfMixtures",
      SceneGridKind::kUniform,
      {SceneMaterialKind::kMixtureOfThree},
      BuildCloud(300, {.x = 0.3, .y = 0.3, .z = 0.3}, {.x = 0.9, .y = 0.9, .z = 0.9}),
      particles::kTestSeed + 21
  ));
  const ParticlesToGridCase dense = BuildAmountsCase(
      "ThreeMaterialsStandingTogetherAllCounted",
      SceneGridKind::kUniform,
      three_kinds,
      BuildCloud(240, {.x = 0.3, .y = 0.3, .z = 0.3}, {.x = 0.5, .y = 0.5, .z = 0.5}),
      particles::kTestSeed + 22
  );
  cases.push_back(dense);
  ParticlesToGridCase mixture_only = dense;
  mixture_only.name = "ThreeMaterialsOnlyTheMixtureCounted";
  mixture_only.material_is_counted = {0, 1, 0};
  cases.push_back(mixture_only);
  ParticlesToGridCase gas_only = dense;
  gas_only.name = "ThreeMaterialsOnlyTheGasMarkersCounted";
  gas_only.material_is_counted = {0, 0, 1};
  cases.push_back(gas_only);
  cases.push_back(BuildAmountsCase(
      "CloudOfMixturesAcrossTheSizeStep",
      SceneGridKind::kSizeStep,
      {SceneMaterialKind::kMixtureOfThree},
      BuildCloud(200, {.x = 0.1, .y = 0.1, .z = 0.1}, {.x = 1.5, .y = 0.7, .z = 0.7}),
      particles::kTestSeed + 23
  ));
  cases.push_back(BuildAmountsCase(
      "SparseCloudLeavesMostCellsEmpty",
      SceneGridKind::kUniform,
      {SceneMaterialKind::kPlainLiquid},
      BuildCloud(12, {.x = 0.1, .y = 0.1, .z = 0.1}, {.x = 1.1, .y = 1.1, .z = 1.1}),
      particles::kTestSeed + 24
  ));
  ParticlesToGridCase failing = BuildAmountsCase(
      "NonFiniteVelocityLowestIdIsFive",
      SceneGridKind::kUniform,
      {SceneMaterialKind::kPlainLiquid},
      BuildCloud(30, {.x = 0.3, .y = 0.3, .z = 0.3}, {.x = 0.9, .y = 0.9, .z = 0.9}),
      particles::kTestSeed + 25
  );
  const Vec3 infinite = {.x = std::numeric_limits<double>::infinity(), .y = 0.0, .z = 0.0};
  failing.velocity_after_grouping = {{5, infinite}, {12, infinite}, {16, infinite}};
  cases.push_back(failing);
  return cases;
}

std::expected<CellsFromParticlesScene, TransferFailure>
BuildCellsFromParticlesScene(RunOn run_on, const ParticlesToGridCase& scene_case) {
  std::vector<std::uint32_t> first_ingredient_of_material;
  std::uint32_t ingredient_count = 0;
  for (const SceneMaterialKind kind : scene_case.kinds) {
    first_ingredient_of_material.push_back(ingredient_count);
    ingredient_count += ComputeIngredientCountOfKind(kind);
  }
  if (ingredient_count == 0) {
    return std::unexpected(TransferFailure{.error = TransferError::kBadInput});
  }
  std::expected<ParticlesToGridScene, TransferFailure> scene = BuildSceneOfCase(run_on, scene_case, ingredient_count);
  if (!scene.has_value()) {
    return std::unexpected(scene.error());
  }
  return CellsFromParticlesScene{
      .scene = std::move(*scene),
      .ingredient_count = ingredient_count,
      .first_ingredient_of_material = std::move(first_ingredient_of_material),
  };
}

std::expected<void, TransferFailure>
ApplyCellsFromParticlesToScene(CellsFromParticlesScene& scene, grid::CellBlockRange blocks) {
  const CellsFromParticlesInputs inputs = {
      .grid = scene.scene.test_grid->grid,
      .blocks = blocks,
      .particles_try = scene.scene.scene_particles.particles_try,
      .material_is_counted = scene.scene.material_is_counted,
      .first_ingredient_of_material = scene.first_ingredient_of_material,
      .step_try = 1,
  };
  return ComputeCellsFromParticles(
      inputs,
      scene.scene.scene_arrays.cells_from_particles,
      scene.scene.scene_arrays.transfer_buffers
  );
}

void WriteLargeValuesToCells(CellsFromParticlesScene& scene) {
  constexpr double kLargeValue = 1e300;
  CellsFromParticles& cells = scene.scene.scene_arrays.cells_from_particles;
  const std::vector<double> large_cell_values(
      std::size_t{cells.mass.block_count()} * grid::kCellPlacesPerBlock,
      kLargeValue
  );
  EXPECT_TRUE(grid::WriteValues(std::span<const double>(large_cell_values), &cells.mass).has_value());
  EXPECT_TRUE(grid::WriteValues(std::span<const double>(large_cell_values), &cells.rest_volume).has_value());
  EXPECT_TRUE(grid::WriteValues(std::span<const double>(large_cell_values), &cells.current_volume).has_value());
  const std::vector<double> large_ingredient_values(cells.ingredient_volume.size(), kLargeValue);
  EXPECT_TRUE(WriteBuffer(std::span<const double>(large_ingredient_values), cells.ingredient_volume).has_value());
}

namespace {

// For this file only: adds the ingredient amounts of one spec of a material with `material_ingredient_count`
// ingredients, whose first ingredient is `first_ingredient`, to `cell_amounts`, each product and sum on its own.
void ApplyIngredientAmounts(
    const ParticleSpec& spec,
    // NOLINTNEXTLINE(bugprone-easily-swappable-parameters): a count and an index, in the order of the call.
    std::uint32_t material_ingredient_count,
    std::uint32_t first_ingredient,
    double particle_current_volume,
    CellAmounts& cell_amounts
) {
  for (std::uint32_t ingredient = 0; ingredient < material_ingredient_count; ++ingredient) {
    const double fraction = material_ingredient_count == 1 ? 1.0 : spec.ingredient_fractions[ingredient];
    const double ingredient_amount = fraction * particle_current_volume;
    cell_amounts.ingredient_volume[first_ingredient + ingredient] += ingredient_amount;
  }
}

}  // namespace

std::vector<CellAmounts>
BuildCellsReference(const ParticlesToGridCase& scene_case, const CellsFromParticlesScene& scene) {
  const grid::StaggeredGrid& staggered_grid = scene.scene.grid_on_cpu();
  const grid::GridTables tables = staggered_grid.tables(RunOn::kCpu);
  const std::size_t place_count = std::size_t{staggered_grid.counts().cell_blocks} * grid::kCellPlacesPerBlock;
  std::vector<CellAmounts> amounts(place_count);
  for (CellAmounts& cell_amounts : amounts) {
    cell_amounts.ingredient_volume.assign(scene.ingredient_count, 0.0);
  }
  for (std::size_t material = 0; material < scene_case.kinds.size(); ++material) {
    if (scene.scene.material_is_counted[material] == 0) {
      continue;
    }
    const std::uint32_t material_ingredient_count = ComputeIngredientCountOfKind(scene_case.kinds[material]);
    for (const ParticleSpec& spec : scene_case.specs) {
      if (spec.material_index != material) {
        continue;
      }
      const grid::CellPlaceIndex cell = grid::FindCellAt(tables, spec.position);
      EXPECT_NE(cell.value, grid::kNoIndex) << "a spec stands outside every cell";
      if (cell.value == grid::kNoIndex) {
        continue;
      }
      const double rest_volume = spec.rest_volume.value_or(spec.mass / 1000);
      const double particle_current_volume = spec.volume_ratio * rest_volume;
      CellAmounts& cell_amounts = amounts[cell.value];
      cell_amounts.mass += spec.mass;
      cell_amounts.rest_volume += rest_volume;
      cell_amounts.current_volume += particle_current_volume;
      ApplyIngredientAmounts(
          spec,
          material_ingredient_count,
          scene.first_ingredient_of_material[material],
          particle_current_volume,
          cell_amounts
      );
    }
  }
  return amounts;
}

namespace {

// For this file only: the sides a face reaches in a field scene: its own side when it is outside every solid, then the
// plate side of each spec within 0.16 m of its centre, once each, at most kMaxSidesAtFace.
SidesAtFace FindSidesOfFieldFace(
    Vec3 face_centre,
    bool is_outside_solid,
    contact::PlateSide own_side,
    std::span<const ParticleSpec> specs
) {
  SidesAtFace sides;
  const auto add_side = [&sides](contact::PlateSide side) {
    for (std::uint8_t side_number = 0; side_number < sides.count; ++side_number) {
      if (sides.side[side_number] == side) {
        return;
      }
    }
    if (sides.count < kMaxSidesAtFace) {
      sides.side[sides.count] = side;
      ++sides.count;
    }
  };
  if (is_outside_solid) {
    add_side(own_side);
  }
  for (const ParticleSpec& spec : specs) {
    const bool is_near = std::abs(spec.position.x - face_centre.x) < 0.16
        && std::abs(spec.position.y - face_centre.y) < 0.16 && std::abs(spec.position.z - face_centre.z) < 0.16;
    if (is_near) {
      add_side(spec.plate_side);
    }
  }
  return sides;
}

}  // namespace

// NOLINTBEGIN(bugprone-easily-swappable-parameters): the two functions are the two times, in the order of the steps.
std::expected<FieldScene, TransferFailure> BuildFieldScene(
    grid::TestGrid test_grid,
    std::span<const ParticleSpec> specs,
    SceneMaterialKind kind,
    std::span<const contact::Solid> solids,
    const std::function<double(Vec3 face_position, Axis axis)>& velocity_before_forces,
    const std::function<double(Vec3 face_position, Axis axis)>& velocity_after_pressure
) {
  // Steps: 1 particles and arrays  2 the first velocities and the sides  3 the velocity after pressure
  //        4 both snapshots  5 the output buffers
  auto moved_grid = std::make_unique<grid::TestGrid>(std::move(test_grid));
  const grid::StaggeredGrid& staggered_grid = moved_grid->grid;
  const grid::GridTables tables = staggered_grid.tables(RunOn::kCpu);
  const std::size_t place_count = std::size_t{tables.block_count} * kFacePlaces;

  // Step 1.
  const std::array<SceneMaterialKind, 1> kinds = {kind};
  const auto materials = BuildSceneMaterials(kinds);
  auto scene_particles = BuildSceneParticles(RunOn::kCpu, staggered_grid, specs, materials);
  if (!scene_particles.has_value()) {
    return std::unexpected(ToTransferFailure(scene_particles.error()));
  }
  auto scene_arrays =
      BuildSceneArrays(RunOn::kCpu, scene_particles->owner->particles, staggered_grid, 1, FilledFromSolved::kNotKept);
  if (!scene_arrays.has_value()) {
    return std::unexpected(scene_arrays.error());
  }
  for (SolidsAtFaces* solids_at_faces : {&scene_arrays->solids_at_start, &scene_arrays->solids_at_end}) {
    const std::expected<void, grid::GridFailure> applied =
        ApplySolidsAtFaces(*solids_at_faces, staggered_grid, solids, 0.0);
    if (!applied.has_value()) {
      return std::unexpected(ToTransferFailure(applied.error()));
    }
  }
  const std::vector<std::uint8_t> material_is_counted = {1};
  const std::expected<MaterialSetKey, TransferFailure> set_key = ToMaterialSetKey(material_is_counted, 1);
  if (!set_key.has_value()) {
    return std::unexpected(set_key.error());
  }

  // Step 2.
  auto face_values =
      BuildGridFromParticlesByFunction(staggered_grid, scene_arrays->solids_at_start, *set_key, velocity_before_forces);
  if (!face_values.has_value()) {
    return std::unexpected(face_values.error());
  }
  std::vector<std::uint8_t> outside_solid(place_count);
  std::vector<contact::PlateSide> own_side(place_count);
  std::vector<SidesAtFace> sides_reaching(place_count);
  const bool is_read = grid::ReadValues(scene_arrays->solids_at_start.outside_solid, outside_solid).has_value()
      && grid::ReadValues(scene_arrays->solids_at_start.side, own_side).has_value();
  if (!is_read) {
    return std::unexpected(TransferFailure{.error = TransferError::kInternalFault});
  }
  for (std::size_t place = 0; place < place_count; ++place) {
    if (tables.face_piece_kinds[place] == grid::FacePieceKind::kNotAPiece) {
      continue;
    }
    const grid::FacePlaceIndex face = {.value = static_cast<std::uint32_t>(place)};
    sides_reaching[place] = FindSidesOfFieldFace(
        grid::ComputeFacePosition(tables, face),
        outside_solid[place] != 0,
        own_side[place],
        specs
    );
  }
  const std::expected<void, grid::GridFailure> sides_written =
      grid::WriteValues<SidesAtFace, grid::kFacePlacesPerBlock>(
          sides_reaching,
          &face_values->grid_from_particles.sides_reaching
      );
  if (!sides_written.has_value()) {
    return std::unexpected(ToTransferFailure(sides_written.error()));
  }

  // Step 3: the velocity after pressure, in memory of its own.
  auto velocity_run_memory = BuildRunMemory(RunOn::kCpu, ComputeRunMemoryPieceBytes(place_count * sizeof(double)));
  if (!velocity_run_memory.has_value()) {
    return std::unexpected(ToTransferFailure(velocity_run_memory.error(), 0));
  }
  auto velocity_memory = std::make_unique<RunMemory>(std::move(*velocity_run_memory));
  auto velocity_values = grid::BuildFaceValues<double>(staggered_grid, *velocity_memory);
  if (!velocity_values.has_value()) {
    return std::unexpected(ToTransferFailure(velocity_values.error()));
  }
  std::vector<double> velocity(place_count);
  for (std::size_t place = 0; place < place_count; ++place) {
    if (tables.face_piece_kinds[place] != grid::FacePieceKind::kNotAPiece && outside_solid[place] != 0) {
      const grid::FacePlaceIndex face = {.value = static_cast<std::uint32_t>(place)};
      velocity[place] = velocity_after_pressure(grid::ComputeFacePosition(tables, face), grid::ToAxis(face));
    }
  }
  const std::expected<void, grid::GridFailure> velocity_written =
      grid::WriteValues<double, grid::kFacePlacesPerBlock>(velocity, &*velocity_values);
  if (!velocity_written.has_value()) {
    return std::unexpected(ToTransferFailure(velocity_written.error()));
  }

  // Step 4.
  const SaveGridInputs inputs = {
      .grid = staggered_grid,
      .blocks = staggered_grid.all_blocks(),
      .material_is_counted = material_is_counted,
      .grid_from_particles = face_values->grid_from_particles,
      .solids = scene_arrays->solids_at_start,
  };
  const std::expected<void, TransferFailure> before_saved =
      SaveGridBeforeForces(inputs, scene_arrays->before_forces, scene_arrays->transfer_buffers);
  if (!before_saved.has_value()) {
    return std::unexpected(before_saved.error());
  }
  const SaveGridInputs inputs_at_end = {
      .grid = staggered_grid,
      .blocks = staggered_grid.all_blocks(),
      .material_is_counted = material_is_counted,
      .grid_from_particles = face_values->grid_from_particles,
      .solids = scene_arrays->solids_at_end,
  };
  const std::expected<void, TransferFailure> after_saved = SaveGridAfterPressure(
      inputs_at_end,
      *velocity_values,
      nullptr,
      scene_arrays->after_pressure,
      scene_arrays->transfer_buffers
  );
  if (!after_saved.has_value()) {
    return std::unexpected(after_saved.error());
  }

  // Step 5.
  std::vector<Buffer<GridAtParticle>> grid_at_particles;
  for (std::size_t material = 0; material < scene_particles->owner->particles.material_count(); ++material) {
    auto buffer = BuildBuffer<GridAtParticle>(
        RunOn::kCpu,
        scene_particles->owner->particles.material(material).max_particle_count
    );
    if (!buffer.has_value()) {
      return std::unexpected(ToTransferFailure(buffer.error(), 0));
    }
    grid_at_particles.push_back(std::move(*buffer));
  }
  return FieldScene{
      .test_grid = std::move(moved_grid),
      .scene_particles = std::move(*scene_particles),
      .scene_arrays = std::move(*scene_arrays),
      .face_values = std::move(*face_values),
      .velocity_memory = std::move(velocity_memory),
      .velocity_after_pressure = std::move(*velocity_values),
      .material_is_counted = material_is_counted,
      .grid_at_particles = std::move(grid_at_particles),
  };
}
// NOLINTEND(bugprone-easily-swappable-parameters)

std::expected<GridToParticlesResult, TransferFailure>
ApplyGridToParticlesToScene(FieldScene& scene, grid::CellBlockRange blocks) {
  const GridToParticlesInputs inputs = {
      .grid = scene.test_grid->grid,
      .blocks = blocks,
      .particles_try = scene.scene_particles.particles_try,
      .material_is_counted = scene.material_is_counted,
      .before_forces = scene.scene_arrays.before_forces,
      .after_pressure = scene.scene_arrays.after_pressure,
      .grid_from_particles = scene.face_values.grid_from_particles,
      .cell_was_solved = nullptr,
  };
  return GridToParticles(inputs, scene.grid_at_particles, scene.scene_arrays.transfer_buffers);
}

}  // namespace fluidity::transfer
