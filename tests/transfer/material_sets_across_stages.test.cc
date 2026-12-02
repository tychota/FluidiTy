// Functional test: material sets across the five transfer stages.
//
// A material set is the materials that share one grid velocity (design 04, section 3). Every stage takes the set as a
// mask, reads only the particles of counted materials, writes only the arrays of its own set, and records the set's key
// in every output. These tests run the whole chain of a set (ComputeCellsFromParticles, ParticlesToGrid,
// SaveGridBeforeForces, SaveGridAfterPressure, GridToParticles) and compare what comes out.
//
// TwoSetsApart: a liquid in one corner of the grid and a springy block with an internal force and a plate side in
// another. The chain runs for both sets on the try that holds both, in both orders of the sets, and again on a try that
// holds only the liquid and on a try that holds only the block (the other set's materials left out, the indexes
// renumbered). Every output must be equal as field words, a double to the bit. The keys differ by construction (the
// block is material 1 in one try and material 0 in the other), so each key is checked against the material it names and
// then cleared before the words are compared.
//
// ParticleOfSetANeverAddsToSetB: the two sets stand in the same cells on both sides of a plate. The values of set A are
// then changed to 1e30 times what they were, and one particle of A gets a third plate side. Every output of set B must
// stay equal in every field. The second test of that kind gives A values that are not numbers, and a force buffer that
// is not numbers, which an uncounted particle must never even read.
//
// BadMaskOrWrongSet: the failures of the mask and of the key.
//
// Which wrong stage each test rejects: a stage that adds a particle of the uncounted set to a face sum, a cell sum or a
// side list fails the second and third tests; a stage that reads an uncounted material's force, or its values, to check
// them fails the third; a stage that keys the output by material index instead of by the set, or leaves state of the
// first set behind for the second, fails the first.

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/mat3.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/particles/particles.h"
#include "fluidity/particles/testing/particles_support.h"
#include "fluidity/transfer/cells_from_particles.h"
#include "fluidity/transfer/grid_at_particle.h"
#include "fluidity/transfer/grid_from_particles.h"
#include "fluidity/transfer/grid_snapshot.h"
#include "fluidity/transfer/grid_to_particles.h"
#include "fluidity/transfer/material_set.h"
#include "fluidity/transfer/particles_to_grid.h"
#include "fluidity/transfer/solids_at_faces.h"
#include "fluidity/transfer/testing/transfer_scenes.h"
#include "fluidity/transfer/transfer_arrays.h"
#include "fluidity/transfer/transfer_buffers.h"
#include "fluidity/transfer/transfer_error.h"
#include "fluidity/transfer/transfer_message.h"
#include "fluidity/transfer/transfer_settings.h"

namespace fluidity::transfer {
namespace {

constexpr contact::PlateSide kAgainstPlate = {.plate_id = kPlateId, .side = contact::SolidSide::kAgainstNormal};
constexpr contact::PlateSide kAlongPlate = {.plate_id = kPlateId, .side = contact::SolidSide::kAlongNormal};
constexpr double kHuge = 1e30;
constexpr double kNotANumber = std::numeric_limits<double>::quiet_NaN();

// ---- the chain of one set, on one processor ------------------------------------------------------------------------

// What one scene is built from. `internal_force_of_material` has one entry for each material: the matrices of its
// particles in the order of the grouping inside the material (Pa), or empty for a material without an internal force.
struct SceneCase {
  std::vector<SceneMaterialKind> kinds;
  std::vector<ParticleSpec> specs;
  std::vector<contact::Solid> solids;
  std::vector<std::vector<Mat3>> internal_force_of_material;
  // After the grouping, the velocity for the next step of each of these particles is set to NaN.
  std::vector<std::uint64_t> ids_with_velocity_not_a_number;
  // After the grouping, the position of each of these particles is set to NaN. The grouping check lets a NaN position
  // through, so only a stage that reads positions of uncounted materials would see it.
  std::vector<std::uint64_t> ids_with_position_not_a_number;
};

// One set: its mask, where each of its materials starts among the scene's ingredients, and the arrays and the buffers
// of records that its five stages write.
struct SetRun {
  std::vector<std::uint8_t> material_is_counted;
  std::vector<std::uint32_t> first_ingredient_of_material;
  SceneArrays arrays;
  std::vector<Buffer<GridAtParticle>> grid_at_particles;
  ParticlesToGridResult particles_to_grid_result{};
  GridToParticlesResult grid_to_particles_result{};
};

// The mask of a set and the first ingredient of each of its materials.
struct SetMask {
  std::vector<std::uint8_t> material_is_counted;
  std::vector<std::uint32_t> first_ingredient_of_material;
};

// The ingredients of the scene: one for each material, so the cell arrays of every scene have two columns.
constexpr std::uint32_t kSceneIngredientCount = 2;

// The grid, the particles and the sets of one scene. `test_grid` is first, so it is destroyed last.
struct ChainScene {
  std::unique_ptr<grid::TestGrid> test_grid;
  std::unique_ptr<grid::TestGrid> cpu_grid;  // The same grid on the CPU, null when the scene is on the CPU.
  std::unique_ptr<SceneParticles> scene_particles;
  std::vector<Buffer<Mat3>> internal_force_buffers;
  std::vector<const Mat3*> internal_force_per_area;  // One for each material, null for none.
  std::vector<std::size_t> particle_count_of_material;
  std::vector<std::unique_ptr<SetRun>> set_runs;

  [[nodiscard]] const grid::StaggeredGrid& grid_on_cpu() const {
    return cpu_grid != nullptr ? cpu_grid->grid : test_grid->grid;
  }
  [[nodiscard]] const grid::StaggeredGrid& grid_of_scene() const {
    return test_grid->grid;
  }
  // The one set of working buffers of the scene, passed to the stages of every set in turn (design 04, section 5.8).
  // It is the first set's, sized for all the materials of the try.
  [[nodiscard]] TransferBuffers& shared_transfer_buffers() const {
    return set_runs.front()->arrays.transfer_buffers;
  }
};

std::string ToText(const TransferFailure& failure) {
  return std::string(ToName(failure.error)) + " for particle " + std::to_string(failure.particle_id) + ", magnitude "
      + std::to_string(failure.magnitude);
}

// Builds the matrices' buffer of one material on `run_on`.
std::optional<Buffer<Mat3>> BuildForceBuffer(RunOn run_on, const std::vector<Mat3>& matrices) {
  auto buffer = BuildBuffer<Mat3>(run_on, matrices.size());
  if (!buffer.has_value()) {
    ADD_FAILURE() << "the force buffer cannot be built";
    return std::nullopt;
  }
  if (!WriteBuffer<Mat3>(std::span<const Mat3>(matrices), *buffer).has_value()) {
    ADD_FAILURE() << "the force buffer cannot be written";
    return std::nullopt;
  }
  return std::move(*buffer);
}

// Builds the arrays, the solids at the faces and the buffers of records of one set of `scene`. Fails the test and gives
// nothing when a builder fails.
std::optional<SetRun>
BuildSetRun(RunOn run_on, const ChainScene& scene, const SceneCase& scene_case, const SetMask& mask) {
  auto arrays = BuildSceneArrays(
      run_on,
      scene.scene_particles->owner->particles,
      scene.test_grid->grid,
      kSceneIngredientCount,
      FilledFromSolved::kNotKept
  );
  if (!arrays.has_value()) {
    ADD_FAILURE() << "the arrays cannot be built: " << ToText(arrays.error());
    return std::nullopt;
  }
  for (SolidsAtFaces* solids_at_faces : {&arrays->solids_at_start, &arrays->solids_at_end}) {
    if (!ApplySolidsAtFaces(*solids_at_faces, scene.grid_on_cpu(), scene_case.solids, 0.0).has_value()) {
      ADD_FAILURE() << "the solids at the faces cannot be written";
      return std::nullopt;
    }
  }
  std::vector<Buffer<GridAtParticle>> grid_at_particles;
  for (const std::size_t particle_count : scene.particle_count_of_material) {
    auto buffer = BuildBuffer<GridAtParticle>(run_on, particle_count);
    if (!buffer.has_value()) {
      ADD_FAILURE() << "a buffer of records cannot be built";
      return std::nullopt;
    }
    grid_at_particles.push_back(std::move(*buffer));
  }
  return SetRun{
      .material_is_counted = mask.material_is_counted,
      .first_ingredient_of_material = mask.first_ingredient_of_material,
      .arrays = std::move(*arrays),
      .grid_at_particles = std::move(grid_at_particles),
  };
}

// Builds the scene of `scene_case` on `run_on` with one set for each mask: the grid (and its twin on the CPU for the
// GPU), the particles, the solids at the faces, and for each set the arrays and the buffers of records. Fails the test
// and gives nothing when a builder fails.
std::optional<ChainScene> BuildChainScene(RunOn run_on, const SceneCase& scene_case, std::span<const SetMask> masks) {
  auto built_grid = BuildUniformGrid(run_on);
  if (!built_grid.has_value()) {
    ADD_FAILURE() << "the grid cannot be built";
    return std::nullopt;
  }
  ChainScene scene;
  scene.test_grid = std::make_unique<grid::TestGrid>(std::move(*built_grid));
  if (run_on == RunOn::kGpu) {
    auto built_twin = BuildUniformGrid(RunOn::kCpu);
    if (!built_twin.has_value()) {
      ADD_FAILURE() << "the grid on the CPU cannot be built";
      return std::nullopt;
    }
    scene.cpu_grid = std::make_unique<grid::TestGrid>(std::move(*built_twin));
  }
  const std::vector<particles::MaterialParticlesSettings> materials = BuildSceneMaterials(scene_case.kinds);
  auto scene_particles = BuildSceneParticles(
      run_on,
      scene.test_grid->grid,
      scene_case.specs,
      materials,
      scene.cpu_grid != nullptr ? &scene.cpu_grid->grid : nullptr
  );
  if (!scene_particles.has_value()) {
    ADD_FAILURE() << "the particles cannot be built";
    return std::nullopt;
  }
  scene.scene_particles = std::make_unique<SceneParticles>(std::move(*scene_particles));
  for (const std::uint64_t particle_id : scene_case.ids_with_velocity_not_a_number) {
    const Vec3 not_a_number = {.x = kNotANumber, .y = kNotANumber, .z = kNotANumber};
    if (!ApplyVelocityToParticle(*scene.scene_particles, scene.test_grid->grid, particle_id, not_a_number)
             .has_value()) {
      ADD_FAILURE() << "the velocity of particle " << particle_id << " cannot be written";
      return std::nullopt;
    }
  }
  for (const std::uint64_t particle_id : scene_case.ids_with_position_not_a_number) {
    const Vec3 not_a_number = {.x = kNotANumber, .y = kNotANumber, .z = kNotANumber};
    if (!ApplyPositionToParticle(*scene.scene_particles, scene.test_grid->grid, particle_id, not_a_number)
             .has_value()) {
      ADD_FAILURE() << "the position of particle " << particle_id << " cannot be written";
      return std::nullopt;
    }
  }
  scene.particle_count_of_material.assign(scene_case.kinds.size(), 0);
  for (const ParticleSpec& spec : scene_case.specs) {
    ++scene.particle_count_of_material[spec.material_index];
  }
  for (const std::vector<Mat3>& matrices : scene_case.internal_force_of_material) {
    if (matrices.empty()) {
      scene.internal_force_per_area.push_back(nullptr);
      continue;
    }
    auto buffer = BuildForceBuffer(run_on, matrices);
    if (!buffer.has_value()) {
      return std::nullopt;
    }
    scene.internal_force_per_area.push_back(buffer->data());
    scene.internal_force_buffers.push_back(std::move(*buffer));
  }
  for (const SetMask& mask : masks) {
    auto set_run = BuildSetRun(run_on, scene, scene_case, mask);
    if (!set_run.has_value()) {
      return std::nullopt;
    }
    scene.set_runs.push_back(std::make_unique<SetRun>(std::move(*set_run)));
  }
  return scene;
}

// The five stages of one set, each on the whole grid with the scene's try 1 and the set's own arrays.
std::expected<void, TransferFailure> ApplyCellsFromParticles(const ChainScene& scene, SetRun& set_run) {
  const CellsFromParticlesInputs inputs = {
      .grid = scene.grid_of_scene(),
      .blocks = scene.grid_of_scene().all_blocks(),
      .particles_try = scene.scene_particles->particles_try,
      .material_is_counted = set_run.material_is_counted,
      .first_ingredient_of_material = set_run.first_ingredient_of_material,
      .step_try = 1,
  };
  return ComputeCellsFromParticles(inputs, set_run.arrays.cells_from_particles, scene.shared_transfer_buffers());
}

std::expected<void, TransferFailure> ApplyParticlesToGridOfSet(const ChainScene& scene, SetRun& set_run) {
  const ParticlesToGridInputs inputs = {
      .grid = scene.grid_of_scene(),
      .blocks = scene.grid_of_scene().all_blocks(),
      .particles_try = scene.scene_particles->particles_try,
      .material_is_counted = set_run.material_is_counted,
      .solids_at_start = set_run.arrays.solids_at_start,
      .internal_force_per_area = scene.internal_force_per_area,
      .step_try = 1,
  };
  const auto result = ParticlesToGrid(
      inputs,
      TransferSettings{.min_weight_sum_at_face = 0.0},
      set_run.arrays.grid_from_particles,
      scene.shared_transfer_buffers()
  );
  if (!result.has_value()) {
    return std::unexpected(result.error());
  }
  set_run.particles_to_grid_result = *result;
  return {};
}

SaveGridInputs BuildSaveGridInputs(const ChainScene& scene, const SetRun& set_run, const SolidsAtFaces& solids) {
  return {
      .grid = scene.grid_of_scene(),
      .blocks = scene.grid_of_scene().all_blocks(),
      .material_is_counted = set_run.material_is_counted,
      .grid_from_particles = set_run.arrays.grid_from_particles,
      .solids = solids,
  };
}

std::expected<void, TransferFailure> ApplySaveGridBeforeForces(const ChainScene& scene, SetRun& set_run) {
  return SaveGridBeforeForces(
      BuildSaveGridInputs(scene, set_run, set_run.arrays.solids_at_start),
      set_run.arrays.before_forces,
      scene.shared_transfer_buffers()
  );
}

// The set's velocity after forces stands for the velocity after pressure: no solve writes this set (design 04, section
// 3).
std::expected<void, TransferFailure> ApplySaveGridAfterPressure(const ChainScene& scene, SetRun& set_run) {
  return SaveGridAfterPressure(
      BuildSaveGridInputs(scene, set_run, set_run.arrays.solids_at_end),
      set_run.arrays.grid_from_particles.velocity,
      nullptr,
      set_run.arrays.after_pressure,
      scene.shared_transfer_buffers()
  );
}

std::expected<void, TransferFailure> ApplyGridToParticlesOfSet(const ChainScene& scene, SetRun& set_run) {
  const GridToParticlesInputs inputs = {
      .grid = scene.grid_of_scene(),
      .blocks = scene.grid_of_scene().all_blocks(),
      .particles_try = scene.scene_particles->particles_try,
      .material_is_counted = set_run.material_is_counted,
      .before_forces = set_run.arrays.before_forces,
      .after_pressure = set_run.arrays.after_pressure,
      .grid_from_particles = set_run.arrays.grid_from_particles,
      .cell_was_solved = nullptr,
  };
  const auto result = GridToParticles(inputs, set_run.grid_at_particles, scene.shared_transfer_buffers());
  if (!result.has_value()) {
    return std::unexpected(result.error());
  }
  set_run.grid_to_particles_result = *result;
  return {};
}

// A stage of one set: its name for messages, the call, and the step_try of the array it writes (null for
// GridToParticles, which writes records without one).
struct NamedStage {
  const char* name;
  std::expected<void, TransferFailure> (*apply)(const ChainScene& scene, SetRun& set_run);
  std::uint64_t (*step_try_of_output)(const SetRun& set_run);
};

std::uint64_t ReadStepTryOfCells(const SetRun& set_run) {
  return set_run.arrays.cells_from_particles.step_try;
}

std::uint64_t ReadStepTryOfFaces(const SetRun& set_run) {
  return set_run.arrays.grid_from_particles.step_try;
}

std::uint64_t ReadStepTryOfBeforeForces(const SetRun& set_run) {
  return set_run.arrays.before_forces.step_try;
}

std::uint64_t ReadStepTryOfAfterPressure(const SetRun& set_run) {
  return set_run.arrays.after_pressure.step_try;
}

// The five stages in the order of a step.
std::array<NamedStage, 5> BuildStagesInStepOrder() {
  return {
      NamedStage{
          .name = "ComputeCellsFromParticles",
          .apply = &ApplyCellsFromParticles,
          .step_try_of_output = &ReadStepTryOfCells,
      },
      NamedStage{
          .name = "ParticlesToGrid",
          .apply = &ApplyParticlesToGridOfSet,
          .step_try_of_output = &ReadStepTryOfFaces,
      },
      NamedStage{
          .name = "SaveGridBeforeForces",
          .apply = &ApplySaveGridBeforeForces,
          .step_try_of_output = &ReadStepTryOfBeforeForces,
      },
      NamedStage{
          .name = "SaveGridAfterPressure",
          .apply = &ApplySaveGridAfterPressure,
          .step_try_of_output = &ReadStepTryOfAfterPressure,
      },
      NamedStage{.name = "GridToParticles", .apply = &ApplyGridToParticlesOfSet, .step_try_of_output = nullptr},
  };
}

// Runs the five stages of the set `set_index`, in the order of a step. Fails the test and returns false at the first
// stage that fails, naming it.
bool ApplyChain(const ChainScene& scene, std::size_t set_index) {
  SetRun& set_run = *scene.set_runs[set_index];
  for (const NamedStage& stage : BuildStagesInStepOrder()) {
    const std::expected<void, TransferFailure> applied = stage.apply(scene, set_run);
    if (!applied.has_value()) {
      ADD_FAILURE() << "set " << set_index << ": " << stage.name << " failed with " << ToText(applied.error());
      return false;
    }
  }
  return true;
}

// The field words of everything the chain of one set wrote.
struct SetWords {
  std::vector<std::uint64_t> cells;
  std::vector<std::uint64_t> grid_from_particles;
  std::vector<std::uint64_t> before_forces;
  std::vector<std::uint64_t> after_pressure;
  std::vector<std::uint64_t> records;  // The counted materials' records and both results.
};

// Reads the words. The keys must have been checked and cleared by the caller when two scenes with different material
// indexes are compared.
SetWords ReadSetWords(const ChainScene& scene, const SetRun& set_run) {
  const grid::StaggeredGrid& grid_on_cpu = scene.grid_on_cpu();
  const grid::CellBlockRange blocks = grid_on_cpu.all_blocks();
  SetWords words = {
      .cells = ToFieldWords(grid_on_cpu, blocks, set_run.arrays.cells_from_particles),
      .grid_from_particles = ToFieldWords(grid_on_cpu, blocks, set_run.arrays.grid_from_particles),
      .before_forces = ToFieldWords(grid_on_cpu, blocks, set_run.arrays.before_forces),
      .after_pressure = ToFieldWords(grid_on_cpu, blocks, set_run.arrays.after_pressure),
      .records = ToFieldWords(set_run.particles_to_grid_result),
  };
  const std::vector<std::uint64_t> result_words = ToFieldWords(set_run.grid_to_particles_result);
  words.records.insert(words.records.end(), result_words.begin(), result_words.end());
  for (std::size_t material = 0; material < set_run.grid_at_particles.size(); ++material) {
    if (set_run.material_is_counted[material] == 0) {
      continue;
    }
    std::vector<GridAtParticle> records(scene.particle_count_of_material[material]);
    if (!ReadBuffer<GridAtParticle>(set_run.grid_at_particles[material], std::span<GridAtParticle>(records))
             .has_value()) {
      ADD_FAILURE() << "the records of material " << material << " cannot be read";
      continue;
    }
    for (const GridAtParticle& record : records) {
      const std::vector<std::uint64_t> record_words = ToFieldWords(record);
      words.records.insert(words.records.end(), record_words.begin(), record_words.end());
    }
  }
  return words;
}

// Checks that two word lists are equal, naming the first word that differs instead of printing both lists.
void CheckSameWords(
    const std::string& label,
    const std::vector<std::uint64_t>& expected,
    const std::vector<std::uint64_t>& found
) {
  ASSERT_EQ(expected.size(), found.size()) << label << ": the number of words";
  for (std::size_t word = 0; word < expected.size(); ++word) {
    if (expected[word] != found[word]) {
      ADD_FAILURE() << label << ": word " << word << " of " << expected.size() << " differs";
      return;
    }
  }
}

void CheckSameSetWords(const std::string& label, const SetWords& expected, const SetWords& found) {
  CheckSameWords(label + " cells", expected.cells, found.cells);
  CheckSameWords(label + " grid_from_particles", expected.grid_from_particles, found.grid_from_particles);
  CheckSameWords(label + " before_forces", expected.before_forces, found.before_forces);
  CheckSameWords(label + " after_pressure", expected.after_pressure, found.after_pressure);
  CheckSameWords(label + " records and counts", expected.records, found.records);
}

// Checks that every output of the set records `expected_key`, then clears the four keys, so that two scenes in which
// the set's materials have other indexes can be compared field by field.
void CheckAndClearKeys(const std::string& label, SetRun& set_run, MaterialSetKey expected_key) {
  EXPECT_EQ(set_run.arrays.cells_from_particles.material_set, expected_key) << label << " cells";
  EXPECT_EQ(set_run.arrays.grid_from_particles.material_set, expected_key) << label << " grid_from_particles";
  EXPECT_EQ(set_run.arrays.before_forces.material_set, expected_key) << label << " before_forces";
  EXPECT_EQ(set_run.arrays.after_pressure.material_set, expected_key) << label << " after_pressure";
  const MaterialSetKey no_key = {};
  set_run.arrays.cells_from_particles.material_set = no_key;
  set_run.arrays.grid_from_particles.material_set = no_key;
  set_run.arrays.before_forces.material_set = no_key;
  set_run.arrays.after_pressure.material_set = no_key;
}

// The counted particles of a set, so a test can check that the chain did something.
std::size_t ComputeParticleCountOfSet(const ChainScene& scene, const SetRun& set_run) {
  std::size_t count = 0;
  for (std::size_t material = 0; material < set_run.material_is_counted.size(); ++material) {
    count += set_run.material_is_counted[material] != 0 ? scene.particle_count_of_material[material] : 0;
  }
  return count;
}

// Checks that the chain of a set left a result that is not empty: faces with values from particles, and a reason for
// each counted particle.
void CheckResultIsNotEmpty(const std::string& label, const ChainScene& scene, const SetRun& set_run) {
  EXPECT_GT(set_run.particles_to_grid_result.face_count_from_particles, 100U) << label;
  std::uint64_t reason_count = 0;
  for (const std::uint64_t count : set_run.grid_to_particles_result.particle_count_by_reason) {
    reason_count += count;
  }
  EXPECT_EQ(reason_count, ComputeParticleCountOfSet(scene, set_run)) << label;
}

// ---- the particles of the scenes -----------------------------------------------------------------------------------

// `count` specs of material `material_index` at positions drawn from `seed` in the box low..high, with velocities and
// fitted changes drawn from the same stream, in [-1, 1], and a mass of 1e-4 to 2e-4 kg. The plate side of a spec comes
// from `side_of_position`.
std::vector<ParticleSpec> BuildSeededSpecs(
    int count,
    Vec3 low,
    Vec3 high,
    std::size_t material_index,
    particles::SplitMix64 generator,
    contact::PlateSide (*side_of_position)(Vec3 position)
) {
  const auto draw_unit = [&generator] {
    return particles::ComputeNextUnitDouble(generator);
  };
  const auto draw_signed = [&draw_unit] {
    return (2.0 * draw_unit()) - 1.0;
  };
  std::vector<ParticleSpec> specs;
  for (int particle = 0; particle < count; ++particle) {
    ParticleSpec spec;
    spec.position = {
        .x = low.x + ((high.x - low.x) * draw_unit()),
        .y = low.y + ((high.y - low.y) * draw_unit()),
        .z = low.z + ((high.z - low.z) * draw_unit()),
    };
    spec.velocity = {.x = draw_signed(), .y = draw_signed(), .z = draw_signed()};
    spec.fitted_velocity_change = {
        .xx = draw_signed(),
        .xy = draw_signed(),
        .xz = draw_signed(),
        .yx = draw_signed(),
        .yy = draw_signed(),
        .yz = draw_signed(),
        .zx = draw_signed(),
        .zy = draw_signed(),
        .zz = draw_signed(),
    };
    spec.mass = 1e-4 * (1.0 + draw_unit());
    spec.material_index = material_index;
    spec.plate_side = side_of_position(spec.position);
    specs.push_back(spec);
  }
  return specs;
}

// One random symmetric matrix of entries in [-1e3, 1e3] Pa for each of `count` particles.
std::vector<Mat3> BuildForceMatrices(std::size_t count, particles::SplitMix64 generator) {
  const auto draw_signed = [&generator] {
    return 1e3 * ((2.0 * particles::ComputeNextUnitDouble(generator)) - 1.0);
  };
  std::vector<Mat3> matrices;
  for (std::size_t particle = 0; particle < count; ++particle) {
    const double xx = draw_signed();
    const double xy = draw_signed();
    const double xz = draw_signed();
    const double yy = draw_signed();
    const double yz = draw_signed();
    const double zz = draw_signed();
    matrices.push_back({.xx = xx, .xy = xy, .xz = xz, .yx = xy, .yy = yy, .yz = yz, .zx = xz, .zy = yz, .zz = zz});
  }
  return matrices;
}

contact::PlateSide ToNoSide(Vec3 /*position*/) {
  return {};
}

// The side of the plate at x = 0.9 m on which a position stands.
contact::PlateSide ToSideOfPlateAtNinetyCentimetres(Vec3 position) {
  return position.x < 0.9 ? kAgainstPlate : kAlongPlate;
}

// The side of the plate at x = 0.6 m on which a position stands.
contact::PlateSide ToSideOfPlateAtSixtyCentimetres(Vec3 position) {
  return position.x < 0.6 ? kAgainstPlate : kAlongPlate;
}

// Which materials of the two-set scene a scene holds.
enum class WhichSets : std::uint8_t {
  kBoth,  // Material 0 is the liquid, material 1 the springy block.
  kLiquidOnly,
  kBlockOnly,
};

// The two sets of the first test: set A, 300 particles of a plain liquid in [0.1, 0.4)^3, and set B, 200 particles of a
// springy block with a plate side and an internal force in [0.8, 1.1) x [0.1, 0.4)^2, on the two sides of a plate at
// x = 0.9 m. Set B is material 1 when both are present and material 0 when it is alone.
SceneCase BuildTwoSetsCase(WhichSets which) {
  SceneCase scene_case;
  const std::vector<Mat3> block_force =
      BuildForceMatrices(200, particles::SplitMix64{.state = particles::kTestSeed + 31});
  if (which != WhichSets::kBlockOnly) {
    scene_case.kinds.push_back(SceneMaterialKind::kPlainLiquid);
    scene_case.internal_force_of_material.emplace_back();
    scene_case.specs = BuildSeededSpecs(
        300,
        {.x = 0.1, .y = 0.1, .z = 0.1},
        {.x = 0.4, .y = 0.4, .z = 0.4},
        0,
        particles::SplitMix64{.state = particles::kTestSeed + 29},
        &ToNoSide
    );
  }
  if (which != WhichSets::kLiquidOnly) {
    const std::size_t block_material = scene_case.kinds.size();
    scene_case.kinds.push_back(SceneMaterialKind::kSpringySolid);
    scene_case.internal_force_of_material.push_back(block_force);
    const std::vector<ParticleSpec> block_specs = BuildSeededSpecs(
        200,
        {.x = 0.8, .y = 0.1, .z = 0.1},
        {.x = 1.1, .y = 0.4, .z = 0.4},
        block_material,
        particles::SplitMix64{.state = particles::kTestSeed + 30},
        &ToSideOfPlateAtNinetyCentimetres
    );
    scene_case.specs.insert(scene_case.specs.end(), block_specs.begin(), block_specs.end());
  }
  scene_case.solids = {PlateAtX(0.9)};
  return scene_case;
}

// ---- tests ---------------------------------------------------------------------------------------------------------

// Runs the two sets on the try that holds both, in the given order, and returns the scene with both chains run.
std::optional<ChainScene> BuildAndRunTwoSets(RunOn run_on, bool is_liquid_set_first) {
  const SceneCase joint_case = BuildTwoSetsCase(WhichSets::kBoth);
  const std::array<SetMask, 2> masks = {
      SetMask{.material_is_counted = {1, 0}, .first_ingredient_of_material = {0, 1}},
      SetMask{.material_is_counted = {0, 1}, .first_ingredient_of_material = {0, 1}},
  };
  auto scene = BuildChainScene(run_on, joint_case, masks);
  if (!scene.has_value()) {
    return std::nullopt;
  }
  const std::array<std::size_t, 2> order =
      is_liquid_set_first ? std::array<std::size_t, 2>{0, 1} : std::array<std::size_t, 2>{1, 0};
  for (const std::size_t set_index : order) {
    if (!ApplyChain(*scene, set_index)) {
      return std::nullopt;
    }
  }
  return scene;
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(MaterialSets, TwoSetsApart_SameFieldsAsSeparateRuns) {
  const std::array<SetMask, 1> liquid_mask = {
      SetMask{.material_is_counted = {1}, .first_ingredient_of_material = {0}},
  };
  const std::array<SetMask, 1> block_mask = {
      SetMask{.material_is_counted = {1}, .first_ingredient_of_material = {1}},
  };
  auto liquid_alone = BuildChainScene(RunOn::kCpu, BuildTwoSetsCase(WhichSets::kLiquidOnly), liquid_mask);
  auto block_alone = BuildChainScene(RunOn::kCpu, BuildTwoSetsCase(WhichSets::kBlockOnly), block_mask);
  ASSERT_TRUE(liquid_alone.has_value());
  ASSERT_TRUE(block_alone.has_value());
  ASSERT_TRUE(ApplyChain(*liquid_alone, 0));
  ASSERT_TRUE(ApplyChain(*block_alone, 0));
  SetRun& liquid_run_alone = *liquid_alone->set_runs[0];
  SetRun& block_run_alone = *block_alone->set_runs[0];
  CheckResultIsNotEmpty("the liquid alone", *liquid_alone, liquid_run_alone);
  CheckResultIsNotEmpty("the block alone", *block_alone, block_run_alone);
  CheckAndClearKeys("the liquid alone", liquid_run_alone, {.lowest_material_index = 0, .counted_material_count = 1});
  CheckAndClearKeys("the block alone", block_run_alone, {.lowest_material_index = 0, .counted_material_count = 1});
  const SetWords liquid_words_alone = ReadSetWords(*liquid_alone, liquid_run_alone);
  const SetWords block_words_alone = ReadSetWords(*block_alone, block_run_alone);
  EXPECT_GT(liquid_words_alone.grid_from_particles.size(), 1000U);
  EXPECT_GT(block_words_alone.grid_from_particles.size(), 1000U);

  for (const bool is_liquid_set_first : {true, false}) {
    const std::string order_label = is_liquid_set_first ? "liquid set first, " : "block set first, ";
    auto joint = BuildAndRunTwoSets(RunOn::kCpu, is_liquid_set_first);
    ASSERT_TRUE(joint.has_value()) << order_label;
    SetRun& liquid_run = *joint->set_runs[0];
    SetRun& block_run = *joint->set_runs[1];
    // The keys name the materials, not the sets' places in a list: the block is material 1 here and material 0 alone.
    CheckAndClearKeys(order_label + "liquid", liquid_run, {.lowest_material_index = 0, .counted_material_count = 1});
    CheckAndClearKeys(order_label + "block", block_run, {.lowest_material_index = 1, .counted_material_count = 1});
    CheckSameSetWords(order_label + "liquid", liquid_words_alone, ReadSetWords(*joint, liquid_run));
    CheckSameSetWords(order_label + "block", block_words_alone, ReadSetWords(*joint, block_run));
  }
}

// The scene of the second and third tests: A and B stand in the same cells, 200 particles each in [0.4, 0.8)^3, on the
// two sides of a plate at x = 0.6 m. A is a liquid with a plate side, B a springy block with a plate side and an
// internal force; both have a force matrix for each particle. `poison` says what is done to set A.
enum class Poison : std::uint8_t {
  kNone,
  // Mass, velocity, fitted change and force times 1e30, and one particle on a plate that does not exist.
  kHugeValuesAndThirdSide,
  kNanValues,  // Velocity not a number after the grouping, force not a number, the other values 1e30.
};

SceneCase BuildInterleavedCase(Poison poison) {
  SceneCase scene_case;
  scene_case.kinds = {SceneMaterialKind::kLiquidWithPlateSide, SceneMaterialKind::kSpringySolid};
  scene_case.specs = BuildSeededSpecs(
      200,
      {.x = 0.4, .y = 0.4, .z = 0.4},
      {.x = 0.8, .y = 0.8, .z = 0.8},
      0,
      particles::SplitMix64{.state = particles::kTestSeed + 41},
      &ToSideOfPlateAtSixtyCentimetres
  );
  const std::vector<ParticleSpec> block_specs = BuildSeededSpecs(
      200,
      {.x = 0.4, .y = 0.4, .z = 0.4},
      {.x = 0.8, .y = 0.8, .z = 0.8},
      1,
      particles::SplitMix64{.state = particles::kTestSeed + 42},
      &ToSideOfPlateAtSixtyCentimetres
  );
  std::vector<Mat3> liquid_force = BuildForceMatrices(200, particles::SplitMix64{.state = particles::kTestSeed + 43});
  if (poison != Poison::kNone) {
    for (ParticleSpec& spec : scene_case.specs) {
      spec.mass *= kHuge;
      spec.velocity = {.x = spec.velocity.x * kHuge, .y = spec.velocity.y * kHuge, .z = spec.velocity.z * kHuge};
      spec.fitted_velocity_change = {
          .xx = spec.fitted_velocity_change.xx * kHuge,
          .xy = spec.fitted_velocity_change.xy * kHuge,
          .xz = spec.fitted_velocity_change.xz * kHuge,
          .yx = spec.fitted_velocity_change.yx * kHuge,
          .yy = spec.fitted_velocity_change.yy * kHuge,
          .yz = spec.fitted_velocity_change.yz * kHuge,
          .zx = spec.fitted_velocity_change.zx * kHuge,
          .zy = spec.fitted_velocity_change.zy * kHuge,
          .zz = spec.fitted_velocity_change.zz * kHuge,
      };
    }
    for (Mat3& matrix : liquid_force) {
      matrix = matrix * kHuge;
    }
  }
  if (poison == Poison::kHugeValuesAndThirdSide) {
    scene_case.specs[0].plate_side = {.plate_id = 9, .side = contact::SolidSide::kAlongNormal};
  }
  if (poison == Poison::kNanValues) {
    for (Mat3& matrix : liquid_force) {
      matrix = {
          .xx = kNotANumber,
          .xy = kNotANumber,
          .xz = kNotANumber,
          .yx = kNotANumber,
          .yy = kNotANumber,
          .yz = kNotANumber,
          .zx = kNotANumber,
          .zy = kNotANumber,
          .zz = kNotANumber,
      };
    }
    for (std::uint64_t particle_id = 1; particle_id <= 200; ++particle_id) {
      scene_case.ids_with_velocity_not_a_number.push_back(particle_id);
    }
    scene_case.ids_with_position_not_a_number = {7};
  }
  scene_case.specs.insert(scene_case.specs.end(), block_specs.begin(), block_specs.end());
  scene_case.internal_force_of_material = {
      liquid_force,
      BuildForceMatrices(200, particles::SplitMix64{.state = particles::kTestSeed + 44}),
  };
  scene_case.solids = {PlateAtX(0.6)};
  return scene_case;
}

// The mask of set B in the scene of the interleaved clouds.
SetMask BuildBlockMask() {
  return {.material_is_counted = {0, 1}, .first_ingredient_of_material = {0, 1}};
}

// Runs the chain of set B alone on the interleaved scene made with `poison` and returns the words of what it wrote.
std::optional<SetWords> BuildWordsOfBlockSetInInterleavedScene(RunOn run_on, Poison poison) {
  const std::array<SetMask, 1> masks = {BuildBlockMask()};
  auto scene = BuildChainScene(run_on, BuildInterleavedCase(poison), masks);
  if (!scene.has_value()) {
    return std::nullopt;
  }
  if (!ApplyChain(*scene, 0)) {
    return std::nullopt;
  }
  CheckResultIsNotEmpty("set B", *scene, *scene->set_runs[0]);
  return ReadSetWords(*scene, *scene->set_runs[0]);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(MaterialSets, ParticleOfSetANeverAddsToSetB) {
  const auto normal_words = BuildWordsOfBlockSetInInterleavedScene(RunOn::kCpu, Poison::kNone);
  const auto huge_words = BuildWordsOfBlockSetInInterleavedScene(RunOn::kCpu, Poison::kHugeValuesAndThirdSide);
  ASSERT_TRUE(normal_words.has_value());
  ASSERT_TRUE(huge_words.has_value());
  EXPECT_GT(normal_words->grid_from_particles.size(), 1000U);
  CheckSameSetWords("set B with set A times 1e30", *normal_words, *huge_words);

  // The change to set A is not a change that no stage can see: A's own call stops at the third side, which no face has.
  const std::array<SetMask, 1> liquid_mask = {
      SetMask{.material_is_counted = {1, 0}, .first_ingredient_of_material = {0, 1}},
  };
  auto scene = BuildChainScene(RunOn::kCpu, BuildInterleavedCase(Poison::kHugeValuesAndThirdSide), liquid_mask);
  ASSERT_TRUE(scene.has_value());
  const std::expected<void, TransferFailure> liquid_applied = ApplyParticlesToGridOfSet(*scene, *scene->set_runs[0]);
  ASSERT_FALSE(liquid_applied.has_value());
  EXPECT_EQ(liquid_applied.error().error, TransferError::kNoFaceOnSameSide);
  EXPECT_EQ(liquid_applied.error().particle_id, 1U);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(MaterialSets, UncountedMaterialValues_AreNeverReadByAnyStage) {
  const auto normal_words = BuildWordsOfBlockSetInInterleavedScene(RunOn::kCpu, Poison::kNone);
  const auto not_a_number_words = BuildWordsOfBlockSetInInterleavedScene(RunOn::kCpu, Poison::kNanValues);
  ASSERT_TRUE(normal_words.has_value());
  ASSERT_TRUE(not_a_number_words.has_value());
  CheckSameSetWords("set B with set A not a number", *normal_words, *not_a_number_words);

  // The control: set A's own call reports the velocity that is not a number, so the scene does hold such values.
  const std::array<SetMask, 1> liquid_mask = {
      SetMask{.material_is_counted = {1, 0}, .first_ingredient_of_material = {0, 1}},
  };
  auto scene = BuildChainScene(RunOn::kCpu, BuildInterleavedCase(Poison::kNanValues), liquid_mask);
  ASSERT_TRUE(scene.has_value());
  const std::expected<void, TransferFailure> liquid_applied = ApplyParticlesToGridOfSet(*scene, *scene->set_runs[0]);
  ASSERT_FALSE(liquid_applied.has_value());
  EXPECT_EQ(liquid_applied.error().error, TransferError::kBadInput);
  EXPECT_EQ(liquid_applied.error().particle_id, 1U);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(MaterialSets, BadMaskOrWrongSet_IsReported) {
  auto scene = BuildAndRunTwoSets(RunOn::kCpu, true);
  ASSERT_TRUE(scene.has_value());
  SetRun& liquid_run = *scene->set_runs[0];
  const std::vector<std::uint8_t> liquid_mask = liquid_run.material_is_counted;
  const std::vector<std::uint8_t> block_mask = scene->set_runs[1]->material_is_counted;

  // A mask of the wrong length is kBadInput in the three stages that know the material count from the try; the two
  // snapshot stages take the count from the mask itself. The magnitude is the mask size: for a too-short mask it is the
  // first material index with no entry (design 3). For the too-long mask the design is silent; the code reports the
  // mask size, which names no material, and the test pins that.
  const std::vector<std::vector<std::uint8_t>> wrong_length_masks = {{1}, {}, {1, 0, 0}};
  for (const std::vector<std::uint8_t>& mask : wrong_length_masks) {
    liquid_run.material_is_counted = mask;
    const std::string label = "a mask of " + std::to_string(mask.size()) + " entries";
    const auto cells = ApplyCellsFromParticles(*scene, liquid_run);
    ASSERT_FALSE(cells.has_value()) << label;
    EXPECT_EQ(cells.error().error, TransferError::kBadInput) << label << " cells";
    EXPECT_EQ(cells.error().magnitude, static_cast<double>(mask.size())) << label << " cells";
    EXPECT_EQ(liquid_run.arrays.cells_from_particles.step_try, 0U) << label << " cells";
    const auto faces = ApplyParticlesToGridOfSet(*scene, liquid_run);
    ASSERT_FALSE(faces.has_value()) << label;
    EXPECT_EQ(faces.error().error, TransferError::kBadInput) << label << " ParticlesToGrid";
    EXPECT_EQ(faces.error().magnitude, static_cast<double>(mask.size())) << label << " ParticlesToGrid";
    EXPECT_EQ(liquid_run.arrays.grid_from_particles.step_try, 0U) << label << " ParticlesToGrid";
    const auto records = ApplyGridToParticlesOfSet(*scene, liquid_run);
    ASSERT_FALSE(records.has_value()) << label;
    EXPECT_EQ(records.error().error, TransferError::kBadInput) << label << " GridToParticles";
    EXPECT_EQ(records.error().magnitude, static_cast<double>(mask.size())) << label << " GridToParticles";
  }

  // An entry that is not 0 or 1 names its material index; a mask that counts nothing is bad too.
  const std::vector<std::uint8_t> entry_two = {0, 2};
  const std::vector<std::uint8_t> counts_nothing = {0, 0};
  const std::array<std::pair<std::string, const std::vector<std::uint8_t>*>, 2> bad_masks = {
      std::pair{std::string("an entry 2"), &entry_two},
      std::pair{std::string("no material"), &counts_nothing},
  };
  for (const auto& [name, mask] : bad_masks) {
    liquid_run.material_is_counted = *mask;
    for (const NamedStage& stage : BuildStagesInStepOrder()) {
      const std::expected<void, TransferFailure> applied = stage.apply(*scene, liquid_run);
      ASSERT_FALSE(applied.has_value()) << stage.name << " with " << name;
      EXPECT_EQ(applied.error().error, TransferError::kBadInput) << stage.name << " with " << name;
      if (stage.step_try_of_output != nullptr) {
        EXPECT_EQ(stage.step_try_of_output(liquid_run), 0U) << stage.name << " with " << name;
      }
      if (mask == &entry_two) {
        EXPECT_EQ(applied.error().magnitude, 1.0) << stage.name << " with " << name << ": the material at fault";
      }
    }
  }

  // The arrays of set A with the mask of set B: kWrongMaterialSet (no magnitude is defined). The chain of A ran first,
  // so its arrays are valid; each failure zeroes the output it was given, so the snapshots are saved again before the
  // next check.
  liquid_run.material_is_counted = liquid_mask;
  ASSERT_TRUE(ApplyParticlesToGridOfSet(*scene, liquid_run).has_value());
  ASSERT_TRUE(ApplySaveGridBeforeForces(*scene, liquid_run).has_value());
  ASSERT_TRUE(ApplySaveGridAfterPressure(*scene, liquid_run).has_value());
  liquid_run.material_is_counted = block_mask;
  const auto before_with_other_mask = ApplySaveGridBeforeForces(*scene, liquid_run);
  ASSERT_FALSE(before_with_other_mask.has_value());
  EXPECT_EQ(before_with_other_mask.error().error, TransferError::kWrongMaterialSet);
  const auto after_with_other_mask = ApplySaveGridAfterPressure(*scene, liquid_run);
  ASSERT_FALSE(after_with_other_mask.has_value());
  EXPECT_EQ(after_with_other_mask.error().error, TransferError::kWrongMaterialSet);
  liquid_run.material_is_counted = liquid_mask;
  ASSERT_TRUE(ApplySaveGridBeforeForces(*scene, liquid_run).has_value());
  ASSERT_TRUE(ApplySaveGridAfterPressure(*scene, liquid_run).has_value());
  liquid_run.material_is_counted = block_mask;
  const auto records_with_other_mask = ApplyGridToParticlesOfSet(*scene, liquid_run);
  ASSERT_FALSE(records_with_other_mask.has_value());
  EXPECT_EQ(records_with_other_mask.error().error, TransferError::kWrongMaterialSet);
}

TEST(MaterialSets, TwoSetsOfFourMaterials_AreCheckedLowestMaterialFirst) {
  const std::vector<std::uint8_t> first = {1, 1, 0, 0};
  const std::vector<std::uint8_t> overlapping = {0, 1, 1, 0};
  const std::vector<std::uint8_t> first_only = {1, 0, 0, 0};
  const std::vector<std::uint8_t> valid_first = {1, 0, 1, 0};
  const std::vector<std::uint8_t> valid_second = {0, 1, 0, 1};

  // Material 1 is in two sets and material 3 is in none: the lowest, 1, is reported.
  const std::array<std::span<const std::uint8_t>, 2> two_and_none = {first, overlapping};
  const auto both_faults = CheckMaterialSets(two_and_none, 4);
  ASSERT_FALSE(both_faults.has_value());
  EXPECT_EQ(both_faults.error().error, TransferError::kBadInput);
  EXPECT_EQ(both_faults.error().magnitude, 1.0);

  // Material 3 alone is in no set.
  const std::array<std::span<const std::uint8_t>, 2> only_none = {first_only, overlapping};
  const auto none = CheckMaterialSets(only_none, 4);
  ASSERT_FALSE(none.has_value());
  EXPECT_EQ(none.error().error, TransferError::kBadInput);
  EXPECT_EQ(none.error().magnitude, 3.0);

  const std::array<std::span<const std::uint8_t>, 2> valid = {valid_first, valid_second};
  EXPECT_TRUE(CheckMaterialSets(valid, 4).has_value());
}

}  // namespace
}  // namespace fluidity::transfer
