// Functional test: the faces SaveGridBeforeForces fills, against the source faces a plain loop over every face finds.
//
// Each test builds a scene on a test grid, gives every face a distinct value, and makes some faces empty so that the
// stage must fill them. The first test fills over the whole grid and compares each filled velocity with the value
// computed from the reference's source faces (transfer/testing/fill_sources_reference.h), which finds them without the
// face search: a face search or a fit that used other source faces would give other values, because every source has
// its own value. The second test cuts the grid into ranges, loads each range with its border as a grid piece, and
// compares each range's snapshot with the one the whole-grid call wrote for the same blocks, over 4 ranges.
//
// Not covered here: a fill that copies the nearest source face, and step 4 (the motion taken off at an oblique solid).
// The reference models neither: step 4 changes the value of a face on a solid whose normal has a part along its axis,
// which ApplyHoles leaves alone, and with holes on about 6 % of the faces a fit almost never lacks full rank. The
// unit tests of SaveGridBeforeForces cover both: CoplanarSources_CopiesNearest, ObliqueSolid_TakesOffMotionThroughIt
// and ObliqueSolid_OtherAxisSourcesAtFourWidths_AreUsed.

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <utility>
#include <vector>

#include "fluidity/base/axis.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/border_block_steps.h"
#include "fluidity/grid/cell_block_range.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_piece.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_piece_support.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/transfer/face_value_types.h"
#include "fluidity/transfer/grid_from_particles.h"
#include "fluidity/transfer/grid_snapshot.h"
#include "fluidity/transfer/linear_fit.h"
#include "fluidity/transfer/material_set.h"
#include "fluidity/transfer/solids_at_faces.h"
#include "fluidity/transfer/testing/fill_sources_reference.h"
#include "fluidity/transfer/testing/transfer_scenes.h"
#include "fluidity/transfer/transfer_arrays.h"
#include "fluidity/transfer/transfer_error.h"
#include "fluidity/transfer/transfer_settings.h"

namespace fluidity::transfer {
namespace {

constexpr int kFacePlaces = grid::kFacePlacesPerBlock;
constexpr std::uint64_t kHoleSeed = 20261201;  // Fixes which faces are made empty.
constexpr std::uint64_t kHolePercent = 6;  // Of the faces are made empty.
constexpr double kValueTolerance = 1e-9;  // m/s. The fits are of values of size 1 over at most 343 sources.
constexpr contact::PlateSide kAgainstPlate = {.plate_id = kPlateId, .side = contact::SolidSide::kAgainstNormal};
constexpr contact::PlateSide kAlongPlate = {.plate_id = kPlateId, .side = contact::SolidSide::kAlongNormal};

// The grid, the arrays the stage reads and writes, and the mask of one test. `test_grid` is first, so it is destroyed
// last.
struct FillScene {
  std::unique_ptr<grid::TestGrid> test_grid;
  SceneParticles scene_particles;
  SceneArrays scene_arrays;
  GridFromParticlesWithMemory face_values;
  std::vector<std::uint8_t> material_is_counted;
};

// A value that differs from face to face and from axis to axis, between -1 and 1.
double ComputeDistinctValue(Vec3 position, Axis axis) {
  return std::sin((31.0 * position.x) + (17.0 * position.y) + (7.0 * position.z) + (2.0 * static_cast<double>(axis)));
}

// Builds a scene on `test_grid` with the solids of `solids` at the faces and a distinct value on every face. One
// particle stands in the scene only because the arrays are sized from a particle store.
std::optional<FillScene> BuildFillScene(grid::TestGrid test_grid, std::span<const contact::Solid> solids) {
  auto moved_grid = std::make_unique<grid::TestGrid>(std::move(test_grid));
  const std::array<ParticleSpec, 1> specs = {ParticleSpec{.position = {.x = 0.45, .y = 0.45, .z = 0.45}, .mass = 1e-3}};
  const std::array<SceneMaterialKind, 1> kinds = {SceneMaterialKind::kPlainLiquid};
  const auto materials = BuildSceneMaterials(kinds);
  auto scene_particles = BuildSceneParticles(RunOn::kCpu, moved_grid->grid, specs, materials);
  if (!scene_particles.has_value()) {
    return std::nullopt;
  }
  auto scene_arrays =
      BuildSceneArrays(RunOn::kCpu, scene_particles->owner->particles, moved_grid->grid, 1, FilledFromSolved::kNotKept);
  if (!scene_arrays.has_value()) {
    return std::nullopt;
  }
  if (!ApplySolidsAtFaces(scene_arrays->solids_at_start, moved_grid->grid, solids, 0.0).has_value()) {
    return std::nullopt;
  }
  const std::vector<std::uint8_t> mask = {1};
  const std::expected<MaterialSetKey, TransferFailure> set_key = ToMaterialSetKey(mask, mask.size());
  if (!set_key.has_value()) {
    return std::nullopt;
  }
  auto face_values = BuildGridFromParticlesByFunction(
      moved_grid->grid,
      scene_arrays->solids_at_start,
      *set_key,
      [](Vec3 position, Axis axis) {
        return ComputeDistinctValue(position, axis);
      }
  );
  if (!face_values.has_value()) {
    return std::nullopt;
  }
  return FillScene{
      .test_grid = std::move(moved_grid),
      .scene_particles = std::move(*scene_particles),
      .scene_arrays = std::move(*scene_arrays),
      .face_values = std::move(*face_values),
      .material_is_counted = mask,
  };
}

template <typename Value>
std::vector<Value> ReadAll(const grid::FaceValues<Value>& values) {
  std::vector<Value> everything(std::size_t{values.block_count()} * kFacePlaces);
  const std::expected<void, grid::GridFailure> read = grid::ReadValues(values, everything);
  EXPECT_TRUE(read.has_value());
  return everything;
}

template <typename Value>
void WriteAll(const std::vector<Value>& everything, grid::FaceValues<Value>& values) {
  const std::expected<void, grid::GridFailure> written = grid::WriteValues<Value, kFacePlaces>(everything, &values);
  EXPECT_TRUE(written.has_value());
}

SidesAtFace ToTwoSides(contact::PlateSide first_side, contact::PlateSide second_side) {
  SidesAtFace sides;
  sides.side[0] = first_side;
  sides.side[1] = second_side;
  sides.count = 2;
  return sides;
}

// What the stage reads of the face values and of the solids, on the CPU.
struct FaceFacts {
  std::vector<double> velocity;
  std::vector<FaceValueKind> value_kind;
  std::vector<SidesAtFace> sides_reaching;
  std::vector<std::uint8_t> outside_solid;
  std::vector<contact::PlateSide> side;
  std::vector<contact::SolidVelocitySample> solid_sample;
};

FaceFacts ReadFaceFacts(const FillScene& scene) {
  const GridFromParticles& values = scene.face_values.grid_from_particles;
  const SolidsAtFaces& solids = scene.scene_arrays.solids_at_start;
  return {
      .velocity = ReadAll(values.velocity),
      .value_kind = ReadAll(values.value_kind),
      .sides_reaching = ReadAll(values.sides_reaching),
      .outside_solid = ReadAll(solids.outside_solid),
      .side = ReadAll(solids.side),
      .solid_sample = ReadAll(solids.solid_velocity),
  };
}

// Empties about kHolePercent of the faces so that the stage must fill them, and, when `plate_faces_reach_both_sides`,
// lets both sides of the plate reach every face on the plane inside the plate. A face on the plane of a solid whose
// normal has a part along its axis is left alone: the fill would then also take off the motion through the solid, which
// the reference does not do. Writes the result to the scene's face values and into `facts`.
void ApplyHoles(FillScene& scene, bool plate_faces_reach_both_sides, FaceFacts& facts) {
  const grid::GridTables tables = scene.test_grid->grid.tables(RunOn::kCpu);
  // NOLINTNEXTLINE(bugprone-random-generator-seed): the seed fixes which faces are holes.
  std::mt19937_64 generator(kHoleSeed);
  for (std::size_t place = 0; place < facts.value_kind.size(); ++place) {
    const grid::FacePlaceIndex face = {.value = static_cast<std::uint32_t>(place)};
    const std::uint64_t draw = generator();
    if (tables.face_piece_kinds[place] == grid::FacePieceKind::kNotAPiece) {
      continue;
    }
    if (plate_faces_reach_both_sides && facts.outside_solid[place] == 0) {
      facts.sides_reaching[place] = ToTwoSides(kAgainstPlate, kAlongPlate);
      continue;
    }
    const bool is_hole = draw % 100 < kHolePercent;
    const bool is_solid_beside_face_on_its_side =
        facts.solid_sample[place].has_solid && facts.solid_sample[place].side == facts.side[place];
    const bool is_corrected_by_solid = is_solid_beside_face_on_its_side && grid::ToAxis(face) == Axis::kX;
    if (is_hole && !is_corrected_by_solid && facts.outside_solid[place] != 0) {
      facts.value_kind[place] = FaceValueKind::kNoValue;
      facts.velocity[place] = 0.0;
    }
  }
  GridFromParticles& values = scene.face_values.grid_from_particles;
  WriteAll(facts.velocity, values.velocity);
  WriteAll(facts.value_kind, values.value_kind);
  WriteAll(facts.sides_reaching, values.sides_reaching);
}

// The velocity and the kind that the face fill gives for `side` at `face`, found from the reference's source faces.
struct ExpectedFill {
  double velocity;
  FillKind kind;
};

std::optional<ExpectedFill> ComputeExpectedFill(
    const grid::GridTables& tables,
    const SnapshotFacts& source_facts,
    const std::vector<double>& velocity,
    grid::FacePlaceIndex face,
    contact::PlateSide side
) {
  std::vector<SourceFace> sources;
  for (int try_index = 0; try_index < kFillRadiusTries; ++try_index) {
    sources = BuildFillSourcesReference(tables, source_facts, face, side, ComputeFillRadiusInCells(try_index));
    std::vector<Vec3> offsets;
    std::vector<double> values;
    for (const SourceFace& source : sources) {
      offsets.push_back(source.offset_in_cell_widths);
      values.push_back(velocity[source.face.value]);
    }
    const LinearFit fit = SolveLinearFit(offsets.data(), values.data(), static_cast<int>(sources.size()));
    if (fit.has_full_rank) {
      return ExpectedFill{.velocity = fit.value, .kind = FillKind::kFitted};
    }
  }
  const std::optional<SourceFace> nearest = FindNearestSourceReference(sources);
  if (nearest.has_value()) {
    return ExpectedFill{.velocity = velocity[nearest->face.value], .kind = FillKind::kNearestSource};
  }
  return std::nullopt;
}

// Fills every face of the scene's grid and compares each entry of the snapshot with the expected one. Gives the count
// of fitted and of nearest-source entries compared.
struct CompareCounts {
  std::size_t fitted_count = 0;
  std::size_t nearest_count = 0;
  std::size_t direct_count = 0;
};

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
CompareCounts ApplyStageAndCountEntries(FillScene& scene, const FaceFacts& facts) {
  CompareCounts counts;
  const grid::StaggeredGrid& staggered_grid = scene.test_grid->grid;
  const grid::GridTables tables = staggered_grid.tables(RunOn::kCpu);
  SnapshotFacts source_facts;
  for (const FaceValueKind value_kind : facts.value_kind) {
    source_facts.is_source.push_back(value_kind == FaceValueKind::kFromParticles ? 1 : 0);
  }
  source_facts.outside_solid = facts.outside_solid;
  source_facts.side = facts.side;

  const SaveGridInputs inputs = {
      .grid = staggered_grid,
      .blocks = staggered_grid.all_blocks(),
      .material_is_counted = scene.material_is_counted,
      .grid_from_particles = scene.face_values.grid_from_particles,
      .solids = scene.scene_arrays.solids_at_start,
  };
  const std::expected<void, TransferFailure> stage_result =
      SaveGridBeforeForces(inputs, scene.scene_arrays.before_forces, scene.scene_arrays.transfer_buffers);
  EXPECT_TRUE(stage_result.has_value());
  if (!stage_result.has_value()) {
    return counts;
  }
  const std::vector<FilledVelocitiesAtFace> filled = ReadAll(scene.scene_arrays.before_forces.filled);
  for (std::size_t place = 0; place < facts.value_kind.size(); ++place) {
    if (tables.face_piece_kinds[place] == grid::FacePieceKind::kNotAPiece) {
      continue;
    }
    const grid::FacePlaceIndex face = {.value = static_cast<std::uint32_t>(place)};
    for (std::uint8_t side_entry = 0; side_entry < facts.sides_reaching[place].count; ++side_entry) {
      const contact::PlateSide side = facts.sides_reaching[place].side[side_entry];
      const FilledVelocity actual = filled[place].at_side[side_entry];
      EXPECT_EQ(actual.side, side);
      const bool reads_directly =
          source_facts.is_source[place] != 0 && facts.outside_solid[place] != 0 && facts.side[place] == side;
      if (reads_directly) {
        EXPECT_EQ(actual.kind, FillKind::kNotNeeded);
        EXPECT_EQ(actual.velocity, facts.velocity[place]);
        ++counts.direct_count;
        continue;
      }
      const std::optional<ExpectedFill> expected =
          ComputeExpectedFill(tables, source_facts, facts.velocity, face, side);
      EXPECT_TRUE(expected.has_value()) << "face " << place << " has no source in the reference";
      if (!expected.has_value()) {
        continue;
      }
      EXPECT_EQ(actual.kind, expected->kind) << "face " << place;
      EXPECT_NEAR(actual.velocity, expected->velocity, kValueTolerance) << "face " << place;
      counts.fitted_count += expected->kind == FillKind::kFitted ? 1 : 0;
      counts.nearest_count += expected->kind == FillKind::kNearestSource ? 1 : 0;
    }
  }
  return counts;
}

TEST(SaveGridBeforeForces, EveryFill_MatchesTheSourceReference_PlateOnTheUniformGrid) {
  const std::array<contact::Solid, 1> plate = {PlateAtX(0.6)};
  auto uniform = BuildUniformGrid(RunOn::kCpu);
  ASSERT_TRUE(uniform.has_value());
  std::optional<FillScene> scene = BuildFillScene(*std::move(uniform), plate);
  ASSERT_TRUE(scene.has_value());
  FaceFacts facts = ReadFaceFacts(*scene);
  ApplyHoles(*scene, true, facts);

  const CompareCounts counts = ApplyStageAndCountEntries(*scene, facts);

  // 288 entries on the plane inside the plate (144 faces, two sides) and about 6 % of the other faces are filled: 585
  // fitted and 5,175 read directly. Every fill has full rank here; the nearest-source copy is a unit test.
  EXPECT_GT(counts.fitted_count, 500U);
  EXPECT_GT(counts.direct_count, 4000U);
}

TEST(SaveGridBeforeForces, EveryFill_MatchesTheSourceReference_SizeStepGrid) {
  auto size_step = BuildSizeStepGrid(RunOn::kCpu);
  ASSERT_TRUE(size_step.has_value());
  std::optional<FillScene> scene = BuildFillScene(*std::move(size_step), {});
  ASSERT_TRUE(scene.has_value());
  FaceFacts facts = ReadFaceFacts(*scene);
  ApplyHoles(*scene, false, facts);

  const CompareCounts counts = ApplyStageAndCountEntries(*scene, facts);

  EXPECT_GT(counts.fitted_count, 100U);
  EXPECT_GT(counts.direct_count, 1500U);
}

// The values of a whole-grid array for the blocks of a grid piece, in the piece's block order.
template <typename Value>
std::vector<Value> ToPieceValues(const std::vector<Value>& whole_values, std::span<const grid::CellBlockIndex> map) {
  std::vector<Value> piece_values;
  piece_values.reserve(map.size() * kFacePlaces);
  for (const grid::CellBlockIndex whole_block : map) {
    for (int place = 0; place < kFacePlaces; ++place) {
      piece_values.push_back(whole_values[(std::size_t{whole_block.value} * kFacePlaces) + place]);
    }
  }
  return piece_values;
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(SaveGridBeforeForces, SplitIntoRanges_SameFields) {
  auto size_step = BuildSizeStepGrid(RunOn::kCpu);
  ASSERT_TRUE(size_step.has_value());
  std::optional<FillScene> scene = BuildFillScene(*std::move(size_step), {});
  ASSERT_TRUE(scene.has_value());
  FaceFacts facts = ReadFaceFacts(*scene);
  ApplyHoles(*scene, false, facts);
  const grid::StaggeredGrid& whole = scene->test_grid->grid;
  scene->face_values.grid_from_particles.step_try = 1;

  // One call over the whole grid.
  const SaveGridInputs whole_inputs = {
      .grid = whole,
      .blocks = whole.all_blocks(),
      .material_is_counted = scene->material_is_counted,
      .grid_from_particles = scene->face_values.grid_from_particles,
      .solids = scene->scene_arrays.solids_at_start,
  };
  ASSERT_TRUE(
      SaveGridBeforeForces(whole_inputs, scene->scene_arrays.before_forces, scene->scene_arrays.transfer_buffers)
          .has_value()
  );

  // One call for each range of three blocks, over the range with its border, loaded as a grid piece.
  const auto ranges = grid::BuildRanges(whole, 3);
  ASSERT_TRUE(ranges.has_value());
  ASSERT_EQ(ranges->size(), 4U);
  for (const grid::CellBlockRange range : *ranges) {
    std::vector<grid::CellBlockIndex> range_blocks;
    for (std::uint32_t block = range.first_block; block < range.first_block + range.block_count; ++block) {
      range_blocks.push_back({.value = block});
    }
    const auto border = grid::FindBorderBlocks(whole, range_blocks, grid::BorderWidth::kFourCellWidths);
    ASSERT_TRUE(border.has_value());
    std::optional<grid::PieceBuffersRoom> room = grid::BuildPieceBuffersRoom(whole.counts().cell_blocks);
    ASSERT_TRUE(room.has_value());
    const auto piece = grid::BuildGridPiece(whole, range, *border, room->buffers);
    ASSERT_TRUE(piece.has_value());
    auto piece_arrays = BuildSceneArrays(
        RunOn::kCpu,
        scene->scene_particles.owner->particles,
        piece->grid(),
        1,
        FilledFromSolved::kNotKept
    );
    ASSERT_TRUE(piece_arrays.has_value());

    // Load the piece's blocks from the whole grid's arrays through the piece map.
    const std::span<const grid::CellBlockIndex> map = piece->block_in_whole_grid();
    SolidsAtFaces& piece_solids = piece_arrays->solids_at_start;
    WriteAll(ToPieceValues(facts.outside_solid, map), piece_solids.outside_solid);
    WriteAll(ToPieceValues(facts.side, map), piece_solids.side);
    WriteAll(ToPieceValues(facts.solid_sample, map), piece_solids.solid_velocity);
    piece_solids.time = 0.0;
    GridFromParticles& piece_values = piece_arrays->grid_from_particles;
    WriteAll(ToPieceValues(facts.velocity, map), piece_values.velocity);
    WriteAll(ToPieceValues(facts.value_kind, map), piece_values.value_kind);
    WriteAll(ToPieceValues(facts.sides_reaching, map), piece_values.sides_reaching);
    piece_values.material_set = scene->face_values.grid_from_particles.material_set;
    piece_values.step_try = 1;

    const SaveGridInputs piece_inputs = {
        .grid = piece->grid(),
        .blocks = piece->range(),
        .material_is_counted = scene->material_is_counted,
        .grid_from_particles = piece_values,
        .solids = piece_solids,
    };
    const std::expected<void, TransferFailure> piece_result =
        SaveGridBeforeForces(piece_inputs, piece_arrays->before_forces, piece_arrays->transfer_buffers);
    ASSERT_TRUE(piece_result.has_value());

    const std::vector<std::uint64_t> piece_words =
        ToFieldWords(piece->grid(), piece->range(), piece_arrays->before_forces);
    const std::vector<std::uint64_t> whole_words =
        ToFieldWords(whole, piece->range_in_whole_grid(), scene->scene_arrays.before_forces);
    EXPECT_FALSE(piece_words.empty());
    EXPECT_EQ(piece_words, whole_words) << "range starting at block " << range.first_block;
  }
}

}  // namespace
}  // namespace fluidity::transfer
