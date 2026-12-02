// Needs a CUDA GPU: label gpu. Built in the CUDA container, run only on the owner's machine with a GPU.
//
// Two groups of tests.
//
// The first runs the chain of the material sets on the GPU (design 04, section 7): the five stages for two sets that
// stand apart, against the same chains on a try that holds one set each, and set B of two interleaved sets with the
// values of set A changed to 1e30 times what they were or to values that are not numbers. The comparison is GPU against
// GPU, on the same scenes as the tests of the CPU (tests/transfer/material_sets_across_stages.test.cc): every output
// equal as field words, a double to the bit. The field words of every GPU result go to WriteResultDigest, so a repeat
// run shows that the GPU wrote the same bytes twice.
//
// The second runs the linear-field and the angular-momentum scenes of ParticlesToGrid (the scenes of
// tests/transfer/particles_to_grid_values.test.cc) on both processors and compares the faces of the GPU with the CPU's,
// within the bounds of design 04, section 7: the sums of a face within 1e-13 of the largest value of the array, the
// velocity within 1e-12 U + 1e-12 |value|, the kinds and the sides exactly. Since both processors run the same formulas
// in the same order with contraction off, the expected difference is zero: a difference that is not zero is written to
// the notes file, and only a difference past the bounds fails. The faces of the GPU must also reproduce the field, and
// give the grid the angular momentum of the particles, as the CPU's do.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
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

#include "fluidity/base/axis.h"
#include "fluidity/base/buffer.h"
#include "fluidity/base/mat3.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/testing/base_support.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/particles/particles.h"
#include "fluidity/particles/testing/particles_support.h"
#include "fluidity/transfer/cells_from_particles.h"
#include "fluidity/transfer/face_value_types.h"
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

// ---- the chain of one set, on one processor ------------------------------------------------------------------------

constexpr contact::PlateSide kAgainstPlate = {.plate_id = kPlateId, .side = contact::SolidSide::kAgainstNormal};
constexpr contact::PlateSide kAlongPlate = {.plate_id = kPlateId, .side = contact::SolidSide::kAlongNormal};
constexpr double kHuge = 1e30;
constexpr double kNotANumber = std::numeric_limits<double>::quiet_NaN();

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

// ---- the scenes of the tests ---------------------------------------------------------------------------------------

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

// ---- the material sets on the GPU ----------------------------------------------------------------------------------

// All the words of one set's outputs in one list, for the digest.
std::vector<std::uint64_t> ToDigestWords(const SetWords& words) {
  std::vector<std::uint64_t> digest_words;
  for (const std::vector<std::uint64_t>* part :
       {&words.cells, &words.grid_from_particles, &words.before_forces, &words.after_pressure, &words.records}) {
    digest_words.insert(digest_words.end(), part->begin(), part->end());
  }
  return digest_words;
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(MaterialSets, OnGpuTwoSetsApart_SameFieldsAsSeparateRuns) {
  const std::array<SetMask, 1> liquid_mask = {
      SetMask{.material_is_counted = {1}, .first_ingredient_of_material = {0}},
  };
  const std::array<SetMask, 1> block_mask = {
      SetMask{.material_is_counted = {1}, .first_ingredient_of_material = {1}},
  };
  auto liquid_alone = BuildChainScene(RunOn::kGpu, BuildTwoSetsCase(WhichSets::kLiquidOnly), liquid_mask);
  auto block_alone = BuildChainScene(RunOn::kGpu, BuildTwoSetsCase(WhichSets::kBlockOnly), block_mask);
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
  WriteResultDigest(
      "MaterialSets on the GPU, the liquid alone",
      std::span<const std::uint64_t>(ToDigestWords(liquid_words_alone))
  );
  WriteResultDigest(
      "MaterialSets on the GPU, the block alone",
      std::span<const std::uint64_t>(ToDigestWords(block_words_alone))
  );

  for (const bool is_liquid_set_first : {true, false}) {
    const std::string order_label = is_liquid_set_first ? "liquid set first, " : "block set first, ";
    auto joint = BuildAndRunTwoSets(RunOn::kGpu, is_liquid_set_first);
    ASSERT_TRUE(joint.has_value()) << order_label;
    SetRun& liquid_run = *joint->set_runs[0];
    SetRun& block_run = *joint->set_runs[1];
    CheckAndClearKeys(order_label + "liquid", liquid_run, {.lowest_material_index = 0, .counted_material_count = 1});
    CheckAndClearKeys(order_label + "block", block_run, {.lowest_material_index = 1, .counted_material_count = 1});
    const SetWords liquid_words = ReadSetWords(*joint, liquid_run);
    const SetWords block_words = ReadSetWords(*joint, block_run);
    CheckSameSetWords(order_label + "liquid", liquid_words_alone, liquid_words);
    CheckSameSetWords(order_label + "block", block_words_alone, block_words);
    WriteResultDigest(
        "MaterialSets on the GPU, two sets, " + order_label + "liquid",
        std::span<const std::uint64_t>(ToDigestWords(liquid_words))
    );
    WriteResultDigest(
        "MaterialSets on the GPU, two sets, " + order_label + "block",
        std::span<const std::uint64_t>(ToDigestWords(block_words))
    );
  }
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(MaterialSets, OnGpuParticleOfSetANeverAddsToSetB) {
  const auto normal_words = BuildWordsOfBlockSetInInterleavedScene(RunOn::kGpu, Poison::kNone);
  const auto huge_words = BuildWordsOfBlockSetInInterleavedScene(RunOn::kGpu, Poison::kHugeValuesAndThirdSide);
  const auto not_a_number_words = BuildWordsOfBlockSetInInterleavedScene(RunOn::kGpu, Poison::kNanValues);
  ASSERT_TRUE(normal_words.has_value());
  ASSERT_TRUE(huge_words.has_value());
  ASSERT_TRUE(not_a_number_words.has_value());
  EXPECT_GT(normal_words->grid_from_particles.size(), 1000U);
  CheckSameSetWords("set B with set A times 1e30", *normal_words, *huge_words);
  CheckSameSetWords("set B with set A not a number", *normal_words, *not_a_number_words);
  WriteResultDigest(
      "MaterialSets on the GPU, set B of the interleaved sets",
      std::span<const std::uint64_t>(ToDigestWords(*normal_words))
  );

  // The control: set A's own call stops at the third side that no face has, with the lowest id of A's changed particle.
  const std::array<SetMask, 1> liquid_mask = {
      SetMask{.material_is_counted = {1, 0}, .first_ingredient_of_material = {0, 1}},
  };
  auto scene = BuildChainScene(RunOn::kGpu, BuildInterleavedCase(Poison::kHugeValuesAndThirdSide), liquid_mask);
  ASSERT_TRUE(scene.has_value());
  const std::expected<void, TransferFailure> liquid_applied = ApplyParticlesToGridOfSet(*scene, *scene->set_runs[0]);
  ASSERT_FALSE(liquid_applied.has_value());
  EXPECT_EQ(liquid_applied.error().error, TransferError::kNoFaceOnSameSide);
  EXPECT_EQ(liquid_applied.error().particle_id, 1U);
}

// ---- the linear-field and angular-momentum scenes of ParticlesToGrid -----------------------------------------------

// Every place of a face array, read to the CPU.
template <typename Value>
std::vector<Value> ReadFaces(const grid::FaceValues<Value>& values) {
  std::vector<Value> everything(std::size_t{values.block_count()} * grid::kFacePlacesPerBlock);
  const std::expected<void, grid::GridFailure> read = grid::ReadValues(values, everything);
  EXPECT_TRUE(read.has_value());
  return everything;
}

// The largest absolute value of `values`.
double FindLargestAbsolute(const std::vector<double>& values) {
  double largest = 0.0;
  for (const double value : values) {
    largest = std::max(largest, std::abs(value));
  }
  return largest;
}

// Checks every place of `found` against `expected`: |difference| at most `bounds_per_scale.absolute_floor` times the
// largest absolute value of `expected` plus the relative term times the value. Writes the largest difference to the
// notes file when it is not 0.
void CheckArrayWithinBounds(
    const std::string& label,
    const std::vector<double>& expected,
    const std::vector<double>& found,
    Tolerance bounds_per_scale
) {
  ASSERT_EQ(expected.size(), found.size()) << label;
  const double scale = FindLargestAbsolute(expected);
  const Tolerance tolerance = {
      .absolute_floor = bounds_per_scale.absolute_floor * scale,
      .relative_term = bounds_per_scale.relative_term,
  };
  double largest_difference = 0.0;
  bool is_reported = false;
  for (std::size_t place = 0; place < expected.size(); ++place) {
    largest_difference = std::max(largest_difference, std::abs(expected[place] - found[place]));
    const ::testing::AssertionResult within = CheckWithinTolerance(expected[place], found[place], tolerance);
    if (!within && !is_reported) {
      ADD_FAILURE() << label << " place " << place << ": " << within.message();
      is_reported = true;
    }
  }
  if (largest_difference != 0.0) {
    WriteResultNote(
        "ParticlesToGrid on the GPU, " + label + ": largest difference " + std::to_string(largest_difference)
    );
  }
}

// The sides at every place of `values`, as field words.
std::vector<std::uint64_t> ToSideWords(const grid::FaceValues<SidesAtFace>& values) {
  std::vector<std::uint64_t> words;
  for (const SidesAtFace& sides : ReadFaces(values)) {
    const std::vector<std::uint64_t> place_words = ToFieldWords(sides);
    words.insert(words.end(), place_words.begin(), place_words.end());
  }
  return words;
}

// Checks that the faces of the GPU scene equal those of the CPU scene within the bounds in the header comment.
void CheckSameFaces(const std::string& label, const ParticlesToGridScene& cpu, const ParticlesToGridScene& gpu) {
  const GridFromParticles& expected = cpu.scene_arrays.grid_from_particles;
  const GridFromParticles& found = gpu.scene_arrays.grid_from_particles;
  EXPECT_EQ(found.step_try, expected.step_try) << label;
  EXPECT_TRUE(ReadFaces(found.value_kind) == ReadFaces(expected.value_kind)) << label << ": value_kind";
  EXPECT_EQ(ToSideWords(found.sides_reaching), ToSideWords(expected.sides_reaching)) << label << ": sides_reaching";
  const Tolerance sum_bounds = {.absolute_floor = 1e-13, .relative_term = 0.0};
  CheckArrayWithinBounds(label + ": mass", ReadFaces(expected.mass), ReadFaces(found.mass), sum_bounds);
  CheckArrayWithinBounds(label + ": momentum", ReadFaces(expected.momentum), ReadFaces(found.momentum), sum_bounds);
  CheckArrayWithinBounds(label + ": force", ReadFaces(expected.force), ReadFaces(found.force), sum_bounds);
  CheckArrayWithinBounds(
      label + ": weight_sum",
      ReadFaces(expected.weight_sum),
      ReadFaces(found.weight_sum),
      sum_bounds
  );
  const Tolerance velocity_bounds = {.absolute_floor = 1e-12, .relative_term = 1e-12};
  CheckArrayWithinBounds(
      label + ": velocity",
      ReadFaces(expected.velocity),
      ReadFaces(found.velocity),
      velocity_bounds
  );
}

// A linear velocity field v(x) = a + B x.
struct LinearField {
  Vec3 offset;  // a, m/s.
  Mat3 velocity_change;  // B, 1/s.
};

Vec3 ComputeFieldVelocity(const LinearField& field, Vec3 position) {
  const Vec3 change = field.velocity_change * position;
  return {.x = field.offset.x + change.x, .y = field.offset.y + change.y, .z = field.offset.z + change.z};
}

// The field of the linear-field test of the CPU: a = {1, -2, 3}, B with the lines {0.5, 0.1, -0.2}, {0.3, -0.4, 0.25},
// {-0.1, 0.2, 0.6}.
LinearField BuildTestField() {
  return {
      .offset = {.x = 1.0, .y = -2.0, .z = 3.0},
      .velocity_change =
          {.xx = 0.5, .xy = 0.1, .xz = -0.2, .yx = 0.3, .yy = -0.4, .yz = 0.25, .zx = -0.1, .zy = 0.2, .zz = 0.6},
  };
}

// The eight particles of a cell of width `width` centred at `centre`: its eighth centres, `width / 4` off the centre on
// each axis, each of mass 1000 (width / 2)^3 kg, with the velocity of the field and the fitted change B.
void ApplyCellParticles(const LinearField& field, Vec3 centre, double width, std::vector<ParticleSpec>& specs) {
  const double quarter = width / 4;
  const double half_width = width / 2;
  const double mass = 1000.0 * half_width * half_width * half_width;
  for (const double z_sign : {-1.0, 1.0}) {
    for (const double y_sign : {-1.0, 1.0}) {
      for (const double x_sign : {-1.0, 1.0}) {
        ParticleSpec spec;
        spec.position = {
            .x = centre.x + x_sign * quarter,
            .y = centre.y + y_sign * quarter,
            .z = centre.z + z_sign * quarter,
        };
        spec.velocity = ComputeFieldVelocity(field, spec.position);
        spec.fitted_velocity_change = field.velocity_change;
        spec.mass = mass;
        specs.push_back(spec);
      }
    }
  }
}

double ComputeAlongAxisValue(Vec3 vector, Axis axis) {
  switch (axis) {
    case Axis::kX:
      return vector.x;
    case Axis::kY:
      return vector.y;
    case Axis::kZ:
      break;
  }
  return vector.z;
}

// The scene of LinearFieldCompleteNeighbourhood_IsReproduced: 8 particles in each of the 512 cells with centre in
// [0.2, 1.0)^3 of the uniform grid, 4,096 particles of one plain liquid, no solid.
ParticlesToGridCase BuildLinearFieldCase(const LinearField& field) {
  ParticlesToGridCase scene_case;
  scene_case.name = "LinearFieldCompleteNeighbourhood";
  scene_case.kinds = {SceneMaterialKind::kPlainLiquid};
  for (int z_cell = 2; z_cell < 10; ++z_cell) {
    for (int y_cell = 2; y_cell < 10; ++y_cell) {
      for (int x_cell = 2; x_cell < 10; ++x_cell) {
        const Vec3 centre = {
            .x = 0.1 * (x_cell + 0.5),
            .y = 0.1 * (y_cell + 0.5),
            .z = 0.1 * (z_cell + 0.5),
        };
        ApplyCellParticles(field, centre, 0.1, scene_case.specs);
      }
    }
  }
  return scene_case;
}

// The scene of CompleteNeighbourhood_ConservesAngularMomentum: 50 particles in [0.4, 0.8)^3 of the uniform grid, mass
// 0.125 kg, velocity and fitted change with random entries in [-1, 1].
ParticlesToGridCase BuildAngularMomentumCase() {
  particles::SplitMix64 generator{.state = particles::kTestSeed};
  const auto draw_unit = [&generator] {
    return (2.0 * particles::ComputeNextUnitDouble(generator)) - 1.0;
  };
  ParticlesToGridCase scene_case;
  scene_case.name = "CompleteNeighbourhoodAngularMomentum";
  scene_case.kinds = {SceneMaterialKind::kPlainLiquid};
  scene_case.specs = BuildCloud(50, {.x = 0.4, .y = 0.4, .z = 0.4}, {.x = 0.8, .y = 0.8, .z = 0.8});
  for (ParticleSpec& spec : scene_case.specs) {
    spec.mass = 0.125;
    spec.velocity = {.x = draw_unit(), .y = draw_unit(), .z = draw_unit()};
    spec.fitted_velocity_change = {
        .xx = draw_unit(),
        .xy = draw_unit(),
        .xz = draw_unit(),
        .yx = draw_unit(),
        .yy = draw_unit(),
        .yz = draw_unit(),
        .zx = draw_unit(),
        .zy = draw_unit(),
        .zz = draw_unit(),
    };
  }
  return scene_case;
}

// Builds the scene of `scene_case` on both processors, runs ParticlesToGrid on the whole grid on each, and checks that
// the GPU's faces equal the CPU's within the bounds. Fails the test when a build or a call fails.
void CheckFacesOnGpuEqualFacesOnCpu(const ParticlesToGridCase& scene_case) {
  auto cpu_scene = BuildParticlesToGridScene(RunOn::kCpu, scene_case);
  auto gpu_scene = BuildParticlesToGridScene(RunOn::kGpu, scene_case);
  ASSERT_TRUE(cpu_scene.has_value()) << scene_case.name;
  ASSERT_TRUE(gpu_scene.has_value()) << scene_case.name;
  const auto cpu_result = ApplyParticlesToGridToScene(*cpu_scene, cpu_scene->grid_on_cpu().all_blocks());
  const auto gpu_result = ApplyParticlesToGridToScene(*gpu_scene, gpu_scene->test_grid->grid.all_blocks());
  ASSERT_TRUE(cpu_result.has_value()) << scene_case.name;
  ASSERT_TRUE(gpu_result.has_value()) << scene_case.name;
  EXPECT_EQ(ToFieldWords(*gpu_result), ToFieldWords(*cpu_result)) << scene_case.name;
  CheckSameFaces(scene_case.name, *cpu_scene, *gpu_scene);
  const std::vector<std::uint64_t> gpu_words = ToFieldWords(
      gpu_scene->grid_on_cpu(),
      gpu_scene->grid_on_cpu().all_blocks(),
      gpu_scene->scene_arrays.grid_from_particles
  );
  const std::vector<std::uint64_t> cpu_words = ToFieldWords(
      cpu_scene->grid_on_cpu(),
      cpu_scene->grid_on_cpu().all_blocks(),
      cpu_scene->scene_arrays.grid_from_particles
  );
  if (gpu_words != cpu_words) {
    WriteResultNote("ParticlesToGrid on the GPU, " + scene_case.name + ": the fields differ from the CPU's in bits");
  }
  WriteResultDigest(
      "ParticlesToGrid on the GPU, " + scene_case.name + " fields",
      std::span<const std::uint64_t>(gpu_words)
  );
}

// Builds the scene of `scene_case` on the GPU and runs ParticlesToGrid on the whole grid. Fails the test and gives
// nothing when a build or the call fails.
std::optional<ParticlesToGridScene> BuildSceneAfterParticlesToGridOnGpu(const ParticlesToGridCase& scene_case) {
  auto gpu_scene = BuildParticlesToGridScene(RunOn::kGpu, scene_case);
  if (!gpu_scene.has_value()) {
    ADD_FAILURE() << scene_case.name << ": the scene cannot be built";
    return std::nullopt;
  }
  if (!ApplyParticlesToGridToScene(*gpu_scene, gpu_scene->test_grid->grid.all_blocks()).has_value()) {
    ADD_FAILURE() << scene_case.name << ": the call failed";
    return std::nullopt;
  }
  return std::move(*gpu_scene);
}

TEST(ParticlesToGrid, OnGpuLinearFieldCompleteNeighbourhood_MatchesCpu) {
  const ParticlesToGridCase scene_case = BuildLinearFieldCase(BuildTestField());
  ASSERT_EQ(scene_case.specs.size(), 4096U);
  CheckFacesOnGpuEqualFacesOnCpu(scene_case);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ParticlesToGrid, OnGpuLinearFieldCompleteNeighbourhood_IsReproduced) {
  const LinearField field = BuildTestField();
  const ParticlesToGridCase scene_case = BuildLinearFieldCase(field);
  ASSERT_EQ(scene_case.specs.size(), 4096U);
  double largest_speed = 0.0;
  for (const ParticleSpec& spec : scene_case.specs) {
    largest_speed =
        std::max({largest_speed, std::abs(spec.velocity.x), std::abs(spec.velocity.y), std::abs(spec.velocity.z)});
  }
  const auto gpu_scene = BuildSceneAfterParticlesToGridOnGpu(scene_case);
  ASSERT_TRUE(gpu_scene.has_value());

  // The faces the GPU wrote hold the field, as the CPU's do.
  const grid::GridTables tables = gpu_scene->grid_on_cpu().tables(RunOn::kCpu);
  const std::vector<double> velocity = ReadFaces(gpu_scene->scene_arrays.grid_from_particles.velocity);
  const std::vector<FaceValueKind> value_kind = ReadFaces(gpu_scene->scene_arrays.grid_from_particles.value_kind);
  int checked_count = 0;
  for (std::size_t place = 0; place < velocity.size(); ++place) {
    if (tables.face_piece_kinds[place] == grid::FacePieceKind::kNotAPiece) {
      continue;
    }
    const grid::FacePlaceIndex face = {.value = static_cast<std::uint32_t>(place)};
    const Vec3 centre = grid::ComputeFacePosition(tables, face);
    const bool is_inside =
        centre.x >= 0.4 && centre.x <= 0.8 && centre.y >= 0.4 && centre.y <= 0.8 && centre.z >= 0.4 && centre.z <= 0.8;
    if (!is_inside) {
      continue;
    }
    ASSERT_EQ(value_kind[place], FaceValueKind::kFromParticles) << "face " << place;
    const double expected = ComputeAlongAxisValue(ComputeFieldVelocity(field, centre), grid::ToAxis(face));
    EXPECT_NEAR(velocity[place], expected, 1e-13 * largest_speed) << "face " << place;
    ++checked_count;
  }
  EXPECT_GT(checked_count, 200);
}

TEST(ParticlesToGrid, OnGpuCompleteNeighbourhoodAngularMomentum_MatchesCpu) {
  CheckFacesOnGpuEqualFacesOnCpu(BuildAngularMomentumCase());
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ParticlesToGrid, OnGpuCompleteNeighbourhood_ConservesAngularMomentum) {
  constexpr double kCellWidth = 0.1;
  const ParticlesToGridCase scene_case = BuildAngularMomentumCase();
  const auto gpu_scene = BuildSceneAfterParticlesToGridOnGpu(scene_case);
  ASSERT_TRUE(gpu_scene.has_value());

  const grid::GridTables tables = gpu_scene->grid_on_cpu().tables(RunOn::kCpu);
  const std::vector<double> momentum = ReadFaces(gpu_scene->scene_arrays.grid_from_particles.momentum);
  Vec3 grid_angular_momentum = {};
  for (std::size_t place = 0; place < momentum.size(); ++place) {
    if (tables.face_piece_kinds[place] == grid::FacePieceKind::kNotAPiece) {
      continue;
    }
    const grid::FacePlaceIndex face = {.value = static_cast<std::uint32_t>(place)};
    const Vec3 position = grid::ComputeFacePosition(tables, face);
    // x_f cross (momentum e_axis).
    switch (grid::ToAxis(face)) {
      case Axis::kX:
        grid_angular_momentum.y += position.z * momentum[place];
        grid_angular_momentum.z -= position.y * momentum[place];
        break;
      case Axis::kY:
        grid_angular_momentum.x -= position.z * momentum[place];
        grid_angular_momentum.z += position.x * momentum[place];
        break;
      case Axis::kZ:
        grid_angular_momentum.x += position.y * momentum[place];
        grid_angular_momentum.y -= position.x * momentum[place];
        break;
    }
  }

  // Every face the particles reach has a complete neighbourhood, so a particle gives the grid the angular momentum
  // m (x x v + (h^2 / 4) c), where c is the vector (C_zy - C_yz, C_xz - C_zx, C_yx - C_xy) of the fitted change C.
  Vec3 particle_angular_momentum = {};
  double scale = 0;
  for (const ParticleSpec& spec : scene_case.specs) {
    const Vec3 position = spec.position;
    const Vec3 velocity = spec.velocity;
    const Mat3 change = spec.fitted_velocity_change;
    const double spread = kCellWidth * kCellWidth / 4;
    particle_angular_momentum.x +=
        spec.mass * (position.y * velocity.z - position.z * velocity.y + spread * (change.zy - change.yz));
    particle_angular_momentum.y +=
        spec.mass * (position.z * velocity.x - position.x * velocity.z + spread * (change.xz - change.zx));
    particle_angular_momentum.z +=
        spec.mass * (position.x * velocity.y - position.y * velocity.x + spread * (change.yx - change.xy));
    scale += spec.mass * (1.5 * 3.0 + spread * 6.0);
  }
  EXPECT_NEAR(grid_angular_momentum.x, particle_angular_momentum.x, 1e-12 * scale);
  EXPECT_NEAR(grid_angular_momentum.y, particle_angular_momentum.y, 1e-12 * scale);
  EXPECT_NEAR(grid_angular_momentum.z, particle_angular_momentum.z, 1e-12 * scale);
  // The test is not empty: the angular momentum is far above its tolerance.
  EXPECT_GT(
      std::abs(particle_angular_momentum.x) + std::abs(particle_angular_momentum.y)
          + std::abs(particle_angular_momentum.z),
      1e-3 * scale
  );
}

}  // namespace
}  // namespace fluidity::transfer
