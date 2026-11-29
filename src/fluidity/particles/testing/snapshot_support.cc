#include "fluidity/particles/testing/snapshot_support.h"

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <span>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/mat3.h"
#include "fluidity/base/memory_count.h"
#include "fluidity/base/run_memory.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/particles/add_particles.h"
#include "fluidity/particles/group_particles_by_block.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particle_memory_estimate.h"
#include "fluidity/particles/particles.h"
#include "fluidity/particles/particles_error.h"
#include "fluidity/particles/particles_snapshot.h"
#include "fluidity/particles/particles_try.h"
#include "fluidity/particles/testing/particles_support.h"

namespace fluidity::particles {
namespace {

constexpr double kCommitTime = 0.25;  // s.
constexpr int kDrawnSizeLevelCount = 3;

double BuildDrawnNumber(SplitMix64& generator, double low, double high) {
  return low + ((high - low) * ComputeNextUnitDouble(generator));
}

Vec3 BuildDrawnVec3(SplitMix64& generator, double low, double high) {
  const double along_x = BuildDrawnNumber(generator, low, high);
  const double along_y = BuildDrawnNumber(generator, low, high);
  const double along_z = BuildDrawnNumber(generator, low, high);
  return {.x = along_x, .y = along_y, .z = along_z};
}

Mat3 BuildDrawnMat3(SplitMix64& generator) {
  const std::array<double, 9> entries = {
      BuildDrawnNumber(generator, -1, 1),
      BuildDrawnNumber(generator, -1, 1),
      BuildDrawnNumber(generator, -1, 1),
      BuildDrawnNumber(generator, -1, 1),
      BuildDrawnNumber(generator, -1, 1),
      BuildDrawnNumber(generator, -1, 1),
      BuildDrawnNumber(generator, -1, 1),
      BuildDrawnNumber(generator, -1, 1),
      BuildDrawnNumber(generator, -1, 1),
  };
  return {
      .xx = entries[0],
      .xy = entries[1],
      .xz = entries[2],
      .yx = entries[3],
      .yy = entries[4],
      .yz = entries[5],
      .zx = entries[6],
      .zy = entries[7],
      .zz = entries[8],
  };
}

// The arrays of the particles of one material, drawn from `generator`.
struct DrawnArrays {
  std::vector<Vec3> position;
  std::vector<Vec3> velocity;
  std::vector<Mat3> fitted_velocity_change;
  std::vector<double> mass;
  std::vector<double> rest_volume;
  std::vector<double> volume_ratio;
  std::vector<ParticleSizeLevel> size_level;
  std::vector<double> ingredient_fractions;
  std::vector<Mat3> springy_deformation;
  std::vector<double> permanent_volume_change;
  std::vector<contact::PlateSide> plate_side;

  [[nodiscard]] NewParticles ToNewParticles() const {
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

DrawnArrays BuildDrawnArrays(const MaterialParticlesSettings& settings, std::size_t count, SplitMix64& generator) {
  DrawnArrays drawn;
  for (std::size_t particle = 0; particle < count; ++particle) {
    drawn.position.push_back(BuildDrawnVec3(generator, 1, 4));
    drawn.velocity.push_back(BuildDrawnVec3(generator, -1, 1));
    drawn.fitted_velocity_change.push_back(BuildDrawnMat3(generator));
    drawn.mass.push_back(BuildDrawnNumber(generator, 0.5, 1.5));
    drawn.rest_volume.push_back(BuildDrawnNumber(generator, 0.001, 0.002));
    drawn.volume_ratio.push_back(BuildDrawnNumber(generator, 0.9, 1.1));
    const auto size_level = static_cast<std::uint64_t>(BuildDrawnNumber(generator, 0, kDrawnSizeLevelCount));
    drawn.size_level.push_back(static_cast<ParticleSizeLevel>(size_level));
    if (settings.ingredient_count > 1) {
      std::vector<double> weights;
      double weight_sum = 0;
      for (std::uint32_t ingredient = 0; ingredient < settings.ingredient_count; ++ingredient) {
        weights.push_back(BuildDrawnNumber(generator, 0.1, 1));
        weight_sum += weights.back();
      }
      for (const double weight : weights) {
        drawn.ingredient_fractions.push_back(weight / weight_sum);
      }
    }
    if (settings.extra_fields.has_springy_deformation) {
      drawn.springy_deformation.push_back(BuildDrawnMat3(generator));
    }
    if (settings.extra_fields.has_permanent_volume_change) {
      drawn.permanent_volume_change.push_back(BuildDrawnNumber(generator, -0.1, 0.1));
    }
    if (settings.extra_fields.has_plate_side) {
      const auto plate_id = static_cast<std::uint32_t>(BuildDrawnNumber(generator, 1, 4));
      drawn.plate_side.push_back({.plate_id = plate_id, .side = contact::SolidSide::kAlongNormal});
    }
  }
  return drawn;
}

// Says whether two values are the same: a double by its bits, a struct by its fields, anything else by ==.
bool ComputeIsSame(double left, double right) {
  return std::bit_cast<std::uint64_t>(left) == std::bit_cast<std::uint64_t>(right);
}

bool ComputeIsSame(const Vec3& left, const Vec3& right) {
  return ComputeIsSame(left.x, right.x) && ComputeIsSame(left.y, right.y) && ComputeIsSame(left.z, right.z);
}

bool ComputeIsSame(const Mat3& left, const Mat3& right) {
  return ComputeIsSame(left.xx, right.xx) && ComputeIsSame(left.xy, right.xy) && ComputeIsSame(left.xz, right.xz)
      && ComputeIsSame(left.yx, right.yx) && ComputeIsSame(left.yy, right.yy) && ComputeIsSame(left.yz, right.yz)
      && ComputeIsSame(left.zx, right.zx) && ComputeIsSame(left.zy, right.zy) && ComputeIsSame(left.zz, right.zz);
}

bool ComputeIsSame(const contact::PlateSide& left, const contact::PlateSide& right) {
  return left.plate_id == right.plate_id && left.side == right.side;
}

template <typename Value>
  requires std::is_arithmetic_v<Value> || std::is_enum_v<Value>
bool ComputeIsSame(Value left, Value right) {
  return left == right;
}

// The sentence for the first entry where two arrays differ, or the empty string.
template <typename Value>
std::string FindFirstArrayDifference(
    const std::string& where,
    const char* name,
    const std::vector<Value>& expected,
    const std::vector<Value>& actual
) {
  if (expected.size() != actual.size()) {
    return where + name + " has " + std::to_string(actual.size()) + " entries, expected "
        + std::to_string(expected.size());
  }
  for (std::size_t index = 0; index < expected.size(); ++index) {
    if (!ComputeIsSame(expected[index], actual[index])) {
      return where + name + "[" + std::to_string(index) + "] differs";
    }
  }
  return {};
}

std::string FindFirstMaterialDifference(
    const ParticlesSnapshot::Material& expected,
    const ParticlesSnapshot::Material& actual,
    std::size_t material_index
) {
  const std::string where = "material " + std::to_string(material_index) + ": ";
  if (expected.material_id != actual.material_id) {
    return where + "material_id differs";
  }
  if (expected.ingredient_count != actual.ingredient_count) {
    return where + "ingredient_count differs";
  }
  if (expected.particle_count != actual.particle_count) {
    return where + "particle_count is " + std::to_string(actual.particle_count) + ", expected "
        + std::to_string(expected.particle_count);
  }
  const std::array<std::string, 15> differences = {
      FindFirstArrayDifference(where, "id", expected.id, actual.id),
      FindFirstArrayDifference(where, "rest_volume", expected.rest_volume, actual.rest_volume),
      FindFirstArrayDifference(where, "size_level", expected.size_level, actual.size_level),
      FindFirstArrayDifference(
          where,
          "ingredient_fractions",
          expected.ingredient_fractions,
          actual.ingredient_fractions
      ),
      FindFirstArrayDifference(where, "mass", expected.mass, actual.mass),
      FindFirstArrayDifference(where, "position", expected.position, actual.position),
      FindFirstArrayDifference(
          where,
          "velocity_for_next_step",
          expected.velocity_for_next_step,
          actual.velocity_for_next_step
      ),
      FindFirstArrayDifference(
          where,
          "fitted_velocity_change",
          expected.fitted_velocity_change,
          actual.fitted_velocity_change
      ),
      FindFirstArrayDifference(where, "volume_ratio", expected.volume_ratio, actual.volume_ratio),
      FindFirstArrayDifference(where, "flags", expected.flags, actual.flags),
      FindFirstArrayDifference(where, "springy_deformation", expected.springy_deformation, actual.springy_deformation),
      FindFirstArrayDifference(
          where,
          "permanent_volume_change",
          expected.permanent_volume_change,
          actual.permanent_volume_change
      ),
      FindFirstArrayDifference(where, "plate_side", expected.plate_side, actual.plate_side),
      FindFirstArrayDifference(where, "merge_wait_passes", expected.merge_wait_passes, actual.merge_wait_passes),
      FindFirstArrayDifference(
          where,
          "position_when_grouped",
          expected.position_when_grouped,
          actual.position_when_grouped
      ),
  };
  for (const std::string& difference : differences) {
    if (!difference.empty()) {
      return difference;
    }
  }
  return {};
}

}  // namespace

std::expected<void, ParticlesFailure>
ApplyAddOfEveryMaterial(Particles& particles, const grid::StaggeredGrid& grid, std::size_t count_each) {
  std::expected<ParticlesTry, ParticlesFailure> particles_try = BuildTry(particles);
  if (!particles_try.has_value()) {
    return std::unexpected(particles_try.error());
  }
  SplitMix64 generator{.state = kTestSeed};
  for (std::size_t material_index = 0; material_index < particles.material_count(); ++material_index) {
    const DrawnArrays drawn = BuildDrawnArrays(particles.material(material_index), count_each, generator);
    const std::expected<AddParticlesResult, ParticlesFailure> added =
        AddParticles(*particles_try, material_index, drawn.ToNewParticles(), AddReason::kFromSource);
    if (!added.has_value()) {
      return std::unexpected(added.error());
    }
  }
  if (const std::expected<void, ParticlesFailure> grouped = GroupParticlesByBlock(*particles_try, grid);
      !grouped.has_value()) {
    return grouped;
  }
  return CommitTry(particles, std::move(*particles_try), kCommitTime);
}

RestoredParticles BuildRestoredParticles(
    std::span<const MaterialParticlesSettings> materials,
    std::size_t max_added_per_try,
    std::uint32_t max_cell_blocks,
    RunOn run_on,
    const ParticlesSnapshot& snapshot,
    const grid::StaggeredGrid& grid
) {
  const ParticlesSettings settings = {
      .materials = materials,
      .max_added_per_try = max_added_per_try,
      .max_cell_blocks = max_cell_blocks,
      .run_on = run_on,
  };
  const std::vector<MemoryEstimateEntry> estimate = BuildParticlesMemoryEstimate(settings);
  const MemoryCounts no_counts;
  std::uint64_t bytes = ComputeRunMemoryBytes(estimate, no_counts, MemoryWhere::kRunOn);
  if (run_on == RunOn::kCpu) {
    bytes += ComputeRunMemoryBytes(estimate, no_counts, MemoryWhere::kCpu);
  }
  std::expected<RunMemory, BufferError> run_memory = BuildRunMemory(run_on, bytes);
  if (!run_memory.has_value()) {
    return {
        .run_memory = nullptr,
        .particles = std::unexpected(ParticlesFailure{.error = ParticlesError::kOutOfMemory}),
    };
  }
  auto owned_memory = std::make_unique<RunMemory>(std::move(*run_memory));
  std::expected<Particles, ParticlesFailure> restored =
      BuildParticlesFromSnapshot(settings, snapshot, grid, *owned_memory);
  return {.run_memory = std::move(owned_memory), .particles = std::move(restored)};
}

std::string FindFirstSnapshotDifference(const ParticlesSnapshot& expected, const ParticlesSnapshot& actual) {
  if (!ComputeIsSame(expected.time, actual.time)) {
    return "time differs";
  }
  if (expected.state_version != actual.state_version) {
    return "state_version is " + std::to_string(actual.state_version) + ", expected "
        + std::to_string(expected.state_version);
  }
  if (expected.next_particle_id != actual.next_particle_id) {
    return "next_particle_id is " + std::to_string(actual.next_particle_id) + ", expected "
        + std::to_string(expected.next_particle_id);
  }
  if (expected.is_full != actual.is_full) {
    return "is_full differs";
  }
  if (expected.materials.size() != actual.materials.size()) {
    return "material count is " + std::to_string(actual.materials.size()) + ", expected "
        + std::to_string(expected.materials.size());
  }
  for (std::size_t material_index = 0; material_index < expected.materials.size(); ++material_index) {
    const std::string difference = FindFirstMaterialDifference(
        expected.materials[material_index],
        actual.materials[material_index],
        material_index
    );
    if (!difference.empty()) {
      return difference;
    }
  }
  return {};
}

}  // namespace fluidity::particles
