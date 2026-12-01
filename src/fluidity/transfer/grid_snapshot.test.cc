#include "fluidity/transfer/grid_snapshot.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "fluidity/base/axis.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/face_search.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/particles/testing/particles_support.h"
#include "fluidity/transfer/face_value_types.h"
#include "fluidity/transfer/fill_face.h"
#include "fluidity/transfer/filled_velocity.h"
#include "fluidity/transfer/grid_from_particles.h"
#include "fluidity/transfer/material_set.h"
#include "fluidity/transfer/on_processor_views.h"
#include "fluidity/transfer/solids_at_faces.h"
#include "fluidity/transfer/testing/transfer_scenes.h"
#include "fluidity/transfer/transfer_arrays.h"
#include "fluidity/transfer/transfer_error.h"

namespace fluidity::transfer {
namespace {

constexpr int kFacePlaces = grid::kFacePlacesPerBlock;
constexpr contact::PlateSide kNoSide = {};
constexpr contact::PlateSide kAgainstPlate = {.plate_id = kPlateId, .side = contact::SolidSide::kAgainstNormal};
constexpr contact::PlateSide kAlongPlate = {.plate_id = kPlateId, .side = contact::SolidSide::kAlongNormal};

// The grid, the arrays the stage reads and writes, and the mask of one test. `test_grid` is first, so it is destroyed
// last.
struct SnapshotScene {
  std::unique_ptr<grid::TestGrid> test_grid;
  SceneParticles scene_particles;
  SceneArrays scene_arrays;
  GridFromParticlesWithMemory face_values;
  std::vector<std::uint8_t> material_is_counted;
};

// Builds a scene on `test_grid` with the solids of `solids` at the faces, and face values from `velocity_at_face`. One
// particle stands in the scene only because the arrays are sized from a particle store.
std::optional<SnapshotScene> BuildSnapshotScene(
    grid::TestGrid test_grid,
    std::span<const contact::Solid> solids,
    const std::function<double(Vec3 face_position, Axis axis)>& velocity_at_face
) {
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
  auto face_values =
      BuildGridFromParticlesByFunction(moved_grid->grid, scene_arrays->solids_at_start, *set_key, velocity_at_face);
  if (!face_values.has_value()) {
    return std::nullopt;
  }
  return SnapshotScene{
      .test_grid = std::move(moved_grid),
      .scene_particles = std::move(*scene_particles),
      .scene_arrays = std::move(*scene_arrays),
      .face_values = std::move(*face_values),
      .material_is_counted = mask,
  };
}

// One value of the field a + B x for the velocity axis `axis` at `position`.
double ComputeLinearField(Vec3 position, Axis axis) {
  constexpr std::array<Vec3, 3> kFieldChange = {
      Vec3{.x = 0.5, .y = -0.25, .z = 0.125},
      Vec3{.x = -0.375, .y = 0.5, .z = 0.25},
      Vec3{.x = 0.125, .y = 0.25, .z = -0.5},
  };
  constexpr Vec3 kFieldAtOrigin = {.x = 0.3, .y = -0.2, .z = 0.1};
  const auto axis_number = static_cast<std::size_t>(axis);
  const Vec3 field_at_origin = kFieldAtOrigin;
  double constant = field_at_origin.z;
  if (axis == Axis::kX) {
    constant = field_at_origin.x;
  } else if (axis == Axis::kY) {
    constant = field_at_origin.y;
  }
  return constant + math::Dot(kFieldChange[axis_number], position);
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

// The face values the stage reads, on the CPU, for a test to change before the stage runs.
struct FaceEdits {
  std::vector<double> velocity;
  std::vector<FaceValueKind> value_kind;
  std::vector<SidesAtFace> sides_reaching;
};

FaceEdits ReadFaceEdits(const SnapshotScene& scene) {
  const GridFromParticles& values = scene.face_values.grid_from_particles;
  return {
      .velocity = ReadAll(values.velocity),
      .value_kind = ReadAll(values.value_kind),
      .sides_reaching = ReadAll(values.sides_reaching),
  };
}

void WriteFaceEdits(const FaceEdits& edits, SnapshotScene& scene) {
  GridFromParticles& values = scene.face_values.grid_from_particles;
  WriteAll(edits.velocity, values.velocity);
  WriteAll(edits.value_kind, values.value_kind);
  WriteAll(edits.sides_reaching, values.sides_reaching);
}

SidesAtFace ToOneSide(contact::PlateSide side) {
  SidesAtFace sides;
  sides.side[0] = side;
  sides.count = 1;
  return sides;
}

SidesAtFace ToTwoSides(contact::PlateSide first_side, contact::PlateSide second_side) {
  SidesAtFace sides;
  sides.side[0] = first_side;
  sides.side[1] = second_side;
  sides.count = 2;
  return sides;
}

// Gives every face no value and no reaching side: no face is a source, and the stage fills nothing.
void ApplyNoValues(FaceEdits& edits) {
  for (std::size_t place = 0; place < edits.value_kind.size(); ++place) {
    edits.value_kind[place] = FaceValueKind::kNoValue;
    edits.sides_reaching[place] = SidesAtFace{};
  }
}

// The place of the face piece of `axis` whose centre is `centre`, within rounding.
std::optional<std::uint32_t> FindFaceAt(const SnapshotScene& scene, Axis axis, Vec3 centre) {
  const grid::GridTables tables = scene.test_grid->grid.tables(RunOn::kCpu);
  const std::size_t place_count = std::size_t{tables.block_count} * kFacePlaces;
  for (std::size_t place = 0; place < place_count; ++place) {
    const grid::FacePlaceIndex face = {.value = static_cast<std::uint32_t>(place)};
    if (tables.face_piece_kinds[place] == grid::FacePieceKind::kNotAPiece || grid::ToAxis(face) != axis) {
      continue;
    }
    const Vec3 position = grid::ComputeFacePosition(tables, face);
    const bool is_there = std::abs(position.x - centre.x) < 1e-9 && std::abs(position.y - centre.y) < 1e-9
        && std::abs(position.z - centre.z) < 1e-9;
    if (is_there) {
      return static_cast<std::uint32_t>(place);
    }
  }
  return std::nullopt;
}

// Runs the stage over the one block that holds `place`.
std::expected<void, TransferFailure> ApplyStageToBlockOf(SnapshotScene& scene, std::uint32_t place) {
  const SaveGridInputs inputs = {
      .grid = scene.test_grid->grid,
      .blocks = {.first_block = place / kFacePlaces, .block_count = 1},
      .material_is_counted = scene.material_is_counted,
      .grid_from_particles = scene.face_values.grid_from_particles,
      .solids = scene.scene_arrays.solids_at_start,
  };
  return SaveGridBeforeForces(inputs, scene.scene_arrays.before_forces, scene.scene_arrays.transfer_buffers);
}

// The face at the centre of the plate scenes' block that the tests fill: the X face on the plane x = 0.6 m.
constexpr Vec3 kFilledFaceCentre = {.x = 0.6, .y = 0.55, .z = 0.55};

// The two entries of `filled` at `place`.
FilledVelocitiesAtFace ReadFilledAt(const SnapshotScene& scene, std::uint32_t place) {
  return ReadAll(scene.scene_arrays.before_forces.filled)[place];
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(SaveGridBeforeForces, LinearFieldAcrossPlate_FillIsExact) {
  const std::array<contact::Solid, 1> plate = {PlateAtX(0.6)};
  // The side against the plate's normal, x below 0.6 m, holds the linear field. The side along it holds 1e30.
  const auto field = [](Vec3 position, Axis axis) {
    return position.x < 0.6 ? ComputeLinearField(position, axis) : 1e30;
  };
  auto uniform = BuildUniformGrid(RunOn::kCpu);
  ASSERT_TRUE(uniform.has_value());
  auto scene = BuildSnapshotScene(*std::move(uniform), plate, field);
  ASSERT_TRUE(scene.has_value());
  const std::optional<std::uint32_t> face = FindFaceAt(*scene, Axis::kX, kFilledFaceCentre);
  ASSERT_TRUE(face.has_value());
  // The face on the plane inside the plate has no value of its own, and particles of both sides reach it.
  FaceEdits edits = ReadFaceEdits(*scene);
  ASSERT_EQ(edits.value_kind[*face], FaceValueKind::kNoValue);
  edits.sides_reaching[*face] = ToTwoSides(kAgainstPlate, kAlongPlate);
  WriteFaceEdits(edits, *scene);

  ASSERT_TRUE(ApplyStageToBlockOf(*scene, *face).has_value());

  // Radius 2 sees only the plane x = 0.5 m of the side against the plate, which pins no fit; radius 3 sees the planes
  // 0.5 m and 0.4 m.
  const FilledVelocitiesAtFace entries = ReadFilledAt(*scene, *face);
  EXPECT_EQ(entries.at_side[0].side, kAgainstPlate);
  EXPECT_EQ(entries.at_side[0].kind, FillKind::kFitted);
  EXPECT_NEAR(entries.at_side[0].velocity, ComputeLinearField(kFilledFaceCentre, Axis::kX), 1e-11);
  EXPECT_EQ(entries.at_side[1].side, kAlongPlate);
  EXPECT_EQ(entries.at_side[1].kind, FillKind::kFitted);
  EXPECT_NEAR(entries.at_side[1].velocity / 1e30, 1.0, 1e-9);
}

TEST(SaveGridBeforeForces, CoplanarSources_CopiesNearest) {
  auto uniform = BuildUniformGrid(RunOn::kCpu);
  ASSERT_TRUE(uniform.has_value());
  const auto field = [](Vec3 position, Axis axis) {
    return ComputeLinearField(position, axis);
  };
  auto scene = BuildSnapshotScene(*std::move(uniform), {}, field);
  ASSERT_TRUE(scene.has_value());
  // Two sources on the filled face's plane, one cell width either side of it along y, so that both are nearest. Their
  // velocities differ.
  const std::optional<std::uint32_t> face = FindFaceAt(*scene, Axis::kX, kFilledFaceCentre);
  const std::optional<std::uint32_t> source_below = FindFaceAt(*scene, Axis::kX, {.x = 0.6, .y = 0.45, .z = 0.55});
  const std::optional<std::uint32_t> source_above = FindFaceAt(*scene, Axis::kX, {.x = 0.6, .y = 0.65, .z = 0.55});
  ASSERT_TRUE(face.has_value() && source_below.has_value() && source_above.has_value());
  FaceEdits edits = ReadFaceEdits(*scene);
  ApplyNoValues(edits);
  edits.value_kind[*source_below] = FaceValueKind::kFromParticles;
  edits.velocity[*source_below] = 1.0;
  edits.value_kind[*source_above] = FaceValueKind::kFromParticles;
  edits.velocity[*source_above] = 2.0;
  edits.sides_reaching[*face] = ToOneSide(kNoSide);
  WriteFaceEdits(edits, *scene);

  ASSERT_TRUE(ApplyStageToBlockOf(*scene, *face).has_value());

  // The tie goes to the lower face place index, which the stage compares itself: the two velocities differ, so a tie
  // broken the other way gives the other value.
  const std::uint32_t lower_place = std::min(*source_below, *source_above);
  const double lower_velocity = lower_place == *source_below ? 1.0 : 2.0;
  const FilledVelocity entry = ReadFilledAt(*scene, *face).at_side[0];
  EXPECT_EQ(entry.kind, FillKind::kNearestSource);
  EXPECT_EQ(entry.velocity, lower_velocity);
}

TEST(SaveGridBeforeForces, NoSourceButSolid_UsesSolidVelocity) {
  contact::Solid floor = ObliqueFloor();
  floor.motion.linear_velocity = {.x = 0.1, .y = 0.0, .z = 0.0};
  const std::array<contact::Solid, 1> solids = {floor};
  auto uniform = BuildUniformGrid(RunOn::kCpu);
  ASSERT_TRUE(uniform.has_value());
  auto scene = BuildSnapshotScene(*std::move(uniform), solids, [](Vec3, Axis) {
    return 0.0;
  });
  ASSERT_TRUE(scene.has_value());
  // 0.08 m above the floor along its normal: inside the distance at which a face meets the solid, outside the solid.
  const std::optional<std::uint32_t> face = FindFaceAt(*scene, Axis::kX, {.x = 0.6, .y = 0.55, .z = 0.35});
  ASSERT_TRUE(face.has_value());
  FaceEdits edits = ReadFaceEdits(*scene);
  ApplyNoValues(edits);
  edits.sides_reaching[*face] = ToOneSide(kNoSide);
  WriteFaceEdits(edits, *scene);

  ASSERT_TRUE(ApplyStageToBlockOf(*scene, *face).has_value());

  // The velocity along x is the solid's 0.1 m/s. The z velocity of the solid, which the normal also has a part in, is
  // 0, so the motion through the solid, (0.1, 0, 0) - (0.1, 0, 0), is 0 and takes nothing off.
  const FilledVelocity entry = ReadFilledAt(*scene, *face).at_side[0];
  EXPECT_EQ(entry.kind, FillKind::kSolidVelocity);
  EXPECT_NEAR(entry.velocity, 0.1, 1e-15);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(SaveGridBeforeForces, ObliqueSolid_TakesOffMotionThroughIt) {
  const std::array<contact::Solid, 1> solids = {ObliqueFloor()};
  auto uniform = BuildUniformGrid(RunOn::kCpu);
  ASSERT_TRUE(uniform.has_value());
  // Every X face holds 1 m/s and every Z face 2 m/s, so a fit gives 1 and 2 at the face.
  const auto field = [](Vec3, Axis axis) {
    if (axis == Axis::kX) {
      return 1.0;
    }
    return axis == Axis::kZ ? 2.0 : 0.0;
  };
  auto scene = BuildSnapshotScene(*std::move(uniform), solids, field);
  ASSERT_TRUE(scene.has_value());
  const std::optional<std::uint32_t> face = FindFaceAt(*scene, Axis::kX, {.x = 0.6, .y = 0.55, .z = 0.35});
  ASSERT_TRUE(face.has_value());
  FaceEdits edits = ReadFaceEdits(*scene);
  edits.value_kind[*face] = FaceValueKind::kNoValue;
  edits.sides_reaching[*face] = ToOneSide(kNoSide);
  WriteFaceEdits(edits, *scene);

  ASSERT_TRUE(ApplyStageToBlockOf(*scene, *face).has_value());

  // By hand, with the normal {0.6, 0, 0.8} and a solid at rest: the vector at the face is (1, 0, 2), its part through
  // the solid is 0.6 x 1 + 0.8 x 2 = 2.2, and the value along x is 1 - 0.6 x 2.2 = -0.32.
  const FilledVelocity entry = ReadFilledAt(*scene, *face).at_side[0];
  EXPECT_EQ(entry.kind, FillKind::kFitted);
  EXPECT_NEAR(entry.velocity, -0.32, 1e-12);
}

// Fills the X face beside an oblique floor when the only Z sources lie on one plane `plane_offset_x` widths from it
// along x, and sets `entry` to the value the stage wrote.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
void ApplyObliqueFloorFillFromZPlane(double plane_offset_x, FilledVelocity& entry) {
  const std::array<contact::Solid, 1> solids = {ObliqueFloor()};
  auto uniform = BuildUniformGrid(RunOn::kCpu);
  ASSERT_TRUE(uniform.has_value());
  const auto field = [](Vec3, Axis axis) {
    return axis == Axis::kX ? 1.0 : 5.0;
  };
  auto scene = BuildSnapshotScene(*std::move(uniform), solids, field);
  ASSERT_TRUE(scene.has_value());
  const std::optional<std::uint32_t> face = FindFaceAt(*scene, Axis::kX, {.x = 0.6, .y = 0.55, .z = 0.35});
  ASSERT_TRUE(face.has_value());
  FaceEdits edits = ReadFaceEdits(*scene);
  const grid::GridTables tables = scene->test_grid->grid.tables(RunOn::kCpu);
  // Every Z face but those on the plane has no value, and those within 3 widths across and below 4 along z hold 5.
  for (std::uint32_t place = 0; place < edits.value_kind.size(); ++place) {
    const grid::FacePlaceIndex candidate = {.value = place};
    if (tables.face_piece_kinds[place] == grid::FacePieceKind::kNotAPiece || grid::ToAxis(candidate) != Axis::kZ) {
      continue;
    }
    const Vec3 position = grid::ComputeFacePosition(tables, candidate);
    const double offset_x = (position.x - 0.6) / 0.1;
    const double offset_y = (position.y - 0.55) / 0.1;
    const double offset_z = (position.z - 0.35) / 0.1;
    const bool is_on_plane = std::abs(offset_x - plane_offset_x) < 1e-9;
    const bool is_in_reach = std::abs(offset_y) < 3.0 + 1e-9 && std::abs(offset_z) < 4.0 - 1e-9;
    edits.value_kind[place] = is_on_plane && is_in_reach ? FaceValueKind::kFromParticles : FaceValueKind::kNoValue;
  }
  edits.value_kind[*face] = FaceValueKind::kNoValue;
  edits.sides_reaching[*face] = ToOneSide(kNoSide);
  WriteFaceEdits(edits, *scene);
  ASSERT_TRUE(ApplyStageToBlockOf(*scene, *face).has_value());
  entry = ReadFilledAt(*scene, *face).at_side[0];
}

// The Z faces of the oblique floor's other axis lie on one plane 3.5 widths from the filled face, on either side of it.
// Their offsets are the largest the fill may use, and a search that starts beside the face and reaches 4 widths sees
// them only from the start that lies on their side. The Z value is then the nearest source, 5, and the vector is
// (1, 0, 5): the part through the floor is 0.6 + 0.8 x 5 = 4.6 and the value 1 - 0.6 x 4.6 = -1.76.
TEST(SaveGridBeforeForces, ObliqueSolid_OtherAxisSourcesAtFourWidths_AreUsed) {
  for (const double plane_offset_x : {3.5, -3.5}) {
    FilledVelocity entry = {};
    ApplyObliqueFloorFillFromZPlane(plane_offset_x, entry);
    EXPECT_EQ(entry.kind, FillKind::kFitted) << plane_offset_x;
    EXPECT_NEAR(entry.velocity, -1.76, 1e-12) << plane_offset_x;
  }
}

// Adds to `cells` the cells of size level `size_level` whose coordinates are within `first..last` on each axis, but
// not those whose coordinates are within `hole_first..hole_last` on each axis.
void ApplyCellsOfBoxWithHole(
    grid::SizeLevel size_level,
    int first,
    int last,
    int hole_first,
    int hole_last,
    std::vector<grid::CellId>& cells
) {
  for (int z = first; z <= last; ++z) {
    for (int y = first; y <= last; ++y) {
      for (int x = first; x <= last; ++x) {
        const bool is_in_hole =
            x >= hole_first && x <= hole_last && y >= hole_first && y <= hole_last && z >= hole_first && z <= hole_last;
        if (!is_in_hole) {
          cells.push_back(grid::ToCellId(size_level, {.x = x, .y = y, .z = z}));
        }
      }
    }
  }
}

// Builds a grid of 3 size levels and two size steps, biggest cells 0.4 m wide, origin {0,0,0}: the size-level-0 cells
// 0..3 on each axis but the split cells 1..2, the size-level-1 cells 2..5 but the split cells 3..4, and the
// size-level-2 cells 6..9 (0.1 m wide, x, y and z in [0.6, 1.0) m).
std::expected<grid::TestGrid, grid::GridFailure> BuildTwoSizeStepGrid() {
  const grid::GridFrame frame{.origin = {.x = 0, .y = 0, .z = 0}, .biggest_cell_width = 0.4, .size_level_count = 3};
  std::vector<grid::CellId> cells;
  ApplyCellsOfBoxWithHole(grid::SizeLevel{0}, 0, 3, 1, 2, cells);
  ApplyCellsOfBoxWithHole(grid::SizeLevel{1}, 2, 5, 3, 4, cells);
  ApplyCellsOfBoxWithHole(grid::SizeLevel{2}, 6, 9, 10, 9, cells);
  const grid::GridInputs inputs{.frame = frame, .active_cells = cells, .version = {.value = 1}};
  return grid::BuildTestGrid(inputs, {.max_cell_blocks = particles::kTestGridCellBlocks, .run_on = RunOn::kCpu});
}

// A search from a start of size level l + 1 meets face pieces of size level l + 2. They are not sources of a fill of
// size level l, and their offsets cannot be read at l (a shift of -1): only faces within one size level of the filled
// face's count.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(SaveGridBeforeForces, StartOfOtherSizeLevel_NeverReachesFacesTwoSizeLevelsAway) {
  auto step_grid = BuildTwoSizeStepGrid();
  ASSERT_TRUE(step_grid.has_value());
  auto scene = BuildSnapshotScene(*std::move(step_grid), {}, [](Vec3, Axis) {
    return 1.0;
  });
  ASSERT_TRUE(scene.has_value());
  // The target: the size-level-0 X face at x = 0.4 m beside two size-level-0 cells. The start: the size-level-1 X face
  // at x = 0.4 m, y and z = 0.5 m, one size level bigger. Only the size-level-2 faces hold values.
  const std::optional<std::uint32_t> target_place = FindFaceAt(*scene, Axis::kX, {.x = 0.4, .y = 0.2, .z = 0.2});
  const std::optional<std::uint32_t> start_place = FindFaceAt(*scene, Axis::kX, {.x = 0.4, .y = 0.5, .z = 0.5});
  ASSERT_TRUE(target_place.has_value());
  ASSERT_TRUE(start_place.has_value());
  const grid::GridTables tables = scene->test_grid->grid.tables(RunOn::kCpu);
  FaceEdits edits = ReadFaceEdits(*scene);
  std::size_t two_levels_away_count = 0;
  for (std::uint32_t place = 0; place < edits.value_kind.size(); ++place) {
    const grid::FacePlaceIndex face = {.value = place};
    if (tables.face_piece_kinds[place] == grid::FacePieceKind::kNotAPiece) {
      continue;
    }
    const auto size_level = static_cast<int>(grid::ToSizeLevel(tables, grid::ToCellBlockIndex(face)));
    const bool is_size_level_2 = size_level == 2;
    edits.value_kind[place] = is_size_level_2 ? FaceValueKind::kFromParticles : FaceValueKind::kNoValue;
    edits.sides_reaching[place] = SidesAtFace{};
    two_levels_away_count += is_size_level_2 && grid::ToAxis(face) == Axis::kX ? 1 : 0;
  }
  ASSERT_GT(two_levels_away_count, 0U);
  WriteFaceEdits(edits, *scene);
  ASSERT_TRUE(ApplyStageToBlockOf(*scene, *target_place).has_value());

  const GridSnapshotOnProcessor snapshot = ToGridSnapshotOnProcessor(scene->scene_arrays.before_forces);
  const detail::FillTarget target = {
      .centre = grid::ComputeFaceCenterInQuarterWidths(tables, {.value = *target_place}, 0),
      .size_level = 0,
      .side = kNoSide,
      .was_solved = nullptr,
  };
  EXPECT_TRUE(detail::ComputeIsFaceWithinOneSizeLevel(tables, target, {.value = *start_place}));
  detail::SearchStarts starts;
  starts.faces[0] = {.value = *start_place};
  detail::FitSources fit_sources;
  detail::ApplySourcesOfStart(tables, snapshot, target, starts, {.value = *start_place}, 2.0, fit_sources);
  EXPECT_FALSE(fit_sources.has_nearest_source);

  // The other direction: a size-level-2 target never takes a size-level-0 face.
  const detail::FillTarget finest_target = {.centre = {}, .size_level = 2, .side = kNoSide, .was_solved = nullptr};
  EXPECT_FALSE(detail::ComputeIsFaceWithinOneSizeLevel(tables, finest_target, {.value = *target_place}));
  const std::optional<std::uint32_t> finest_place = FindFaceAt(*scene, Axis::kX, {.x = 0.6, .y = 0.65, .z = 0.65});
  ASSERT_TRUE(finest_place.has_value());
  EXPECT_FALSE(detail::ComputeIsFaceWithinOneSizeLevel(tables, target, {.value = *finest_place}));
}

// Known gap at size steps, waiting for an owner decision (Task 19 check, I1): a face search around a given centre and
// size level in the grid, or the approximation recorded in design 5.4. The X face at x = 0.6 m beside an oblique
// floor, the size-level-0 cell above its cell_high split into 8 size-level-1 cells, and the only Z source at
// (0.85, 0.55, 0.4) m, offset (+2.5, 0, +0.5) widths: the exact fit gives Z one source at radii 3 and 4, so Z copies
// it, 5, and the value is 1 - 0.6 x (0.6 + 0.8 x 5) = -1.76. The quarter start of size level 1 reads its radius in
// widths of its own level, misses the source and the value is 0.64.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(SaveGridBeforeForces, DISABLED_ObliqueSolid_SizeStepOtherAxisSource_IsUsed) {
  const std::array<contact::Solid, 1> solids = {ObliqueFloor()};
  const grid::GridFrame frame{.origin = {.x = 0, .y = 0, .z = 0}, .biggest_cell_width = 0.1, .size_level_count = 2};
  std::vector<grid::CellId> cells;
  for (int z = 0; z <= 11; ++z) {
    for (int y = 0; y <= 11; ++y) {
      for (int x = 0; x <= 11; ++x) {
        const bool is_split = x == 6 && y == 5 && z == 4;
        if (!is_split) {
          cells.push_back(grid::ToCellId(grid::SizeLevel{0}, {.x = x, .y = y, .z = z}));
        }
      }
    }
  }
  for (int z = 8; z <= 9; ++z) {
    for (int y = 10; y <= 11; ++y) {
      for (int x = 12; x <= 13; ++x) {
        cells.push_back(grid::ToCellId(grid::SizeLevel{1}, {.x = x, .y = y, .z = z}));
      }
    }
  }
  const grid::GridInputs inputs{.frame = frame, .active_cells = cells, .version = {.value = 1}};
  auto step_grid =
      grid::BuildTestGrid(inputs, {.max_cell_blocks = particles::kTestGridCellBlocks, .run_on = RunOn::kCpu});
  ASSERT_TRUE(step_grid.has_value());
  const auto field = [](Vec3, Axis axis) {
    return axis == Axis::kX ? 1.0 : 5.0;
  };
  auto scene = BuildSnapshotScene(*std::move(step_grid), solids, field);
  ASSERT_TRUE(scene.has_value());
  const std::optional<std::uint32_t> face = FindFaceAt(*scene, Axis::kX, {.x = 0.6, .y = 0.55, .z = 0.35});
  const std::optional<std::uint32_t> only_source = FindFaceAt(*scene, Axis::kZ, {.x = 0.85, .y = 0.55, .z = 0.4});
  ASSERT_TRUE(face.has_value());
  ASSERT_TRUE(only_source.has_value());
  FaceEdits edits = ReadFaceEdits(*scene);
  const grid::GridTables tables = scene->test_grid->grid.tables(RunOn::kCpu);
  for (std::uint32_t place = 0; place < edits.value_kind.size(); ++place) {
    const grid::FacePlaceIndex candidate = {.value = place};
    if (tables.face_piece_kinds[place] != grid::FacePieceKind::kNotAPiece && grid::ToAxis(candidate) == Axis::kZ) {
      edits.value_kind[place] = place == *only_source ? FaceValueKind::kFromParticles : FaceValueKind::kNoValue;
    }
  }
  edits.value_kind[*face] = FaceValueKind::kNoValue;
  edits.sides_reaching[*face] = ToOneSide(kNoSide);
  WriteFaceEdits(edits, *scene);
  ASSERT_TRUE(ApplyStageToBlockOf(*scene, *face).has_value());
  const FilledVelocity entry = ReadFilledAt(*scene, *face).at_side[0];
  EXPECT_EQ(entry.kind, FillKind::kFitted);
  EXPECT_NEAR(entry.velocity, -1.76, 1e-12);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(SaveGridBeforeForces, Nothing_IsFaceCannotBeFilled) {
  auto uniform = BuildUniformGrid(RunOn::kCpu);
  ASSERT_TRUE(uniform.has_value());
  auto scene = BuildSnapshotScene(*std::move(uniform), {}, [](Vec3, Axis) {
    return 0.0;
  });
  ASSERT_TRUE(scene.has_value());
  const std::optional<std::uint32_t> face = FindFaceAt(*scene, Axis::kX, kFilledFaceCentre);
  ASSERT_TRUE(face.has_value());
  FaceEdits edits = ReadFaceEdits(*scene);
  ApplyNoValues(edits);
  edits.sides_reaching[*face] = ToOneSide(kNoSide);
  WriteFaceEdits(edits, *scene);

  const std::expected<void, TransferFailure> stage_result = ApplyStageToBlockOf(*scene, *face);

  ASSERT_FALSE(stage_result.has_value());
  EXPECT_EQ(stage_result.error().error, TransferError::kFaceCannotBeFilled);
  EXPECT_EQ(stage_result.error().face.value, *face);
  EXPECT_EQ(stage_result.error().axis, Axis::kX);
  EXPECT_EQ(scene->scene_arrays.before_forces.step_try, 0U);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(SaveGridBeforeForces, SourcesAtThreeWidths_FitsAtSecondRadius) {
  auto uniform = BuildUniformGrid(RunOn::kCpu);
  ASSERT_TRUE(uniform.has_value());
  auto scene = BuildSnapshotScene(*std::move(uniform), {}, [](Vec3 position, Axis axis) {
    return ComputeLinearField(position, axis);
  });
  ASSERT_TRUE(scene.has_value());
  const std::optional<std::uint32_t> face = FindFaceAt(*scene, Axis::kX, kFilledFaceCentre);
  ASSERT_TRUE(face.has_value());
  FaceEdits edits = ReadFaceEdits(*scene);
  const grid::GridTables tables = scene->test_grid->grid.tables(RunOn::kCpu);
  ApplyNoValues(edits);
  // Sources: the plane two widths below the filled face (all of it within three widths on y and z), and on the plane
  // one width below only the ring of faces two widths away across. Every source is two widths or more from the face by
  // the largest coordinate, and fewer than three away. The plane three widths below holds decoys of 1000 m/s, which
  // radius 3 leaves out because its test is strict, and every other face of the grid is no source.
  for (std::uint32_t place = 0; place < edits.value_kind.size(); ++place) {
    const grid::FacePlaceIndex source = {.value = place};
    if (tables.face_piece_kinds[place] == grid::FacePieceKind::kNotAPiece || grid::ToAxis(source) != Axis::kX) {
      continue;
    }
    const Vec3 position = grid::ComputeFacePosition(tables, source);
    const double offset_x = std::round((position.x - kFilledFaceCentre.x) / 0.1);
    const double offset_y = std::round((position.y - kFilledFaceCentre.y) / 0.1);
    const double offset_z = std::round((position.z - kFilledFaceCentre.z) / 0.1);
    const double largest_across = std::max(std::abs(offset_y), std::abs(offset_z));
    const bool is_two_below = offset_x == -2 && largest_across <= 2;
    const bool is_ring_one_below = offset_x == -1 && largest_across == 2;
    const bool is_decoy = offset_x == -3 && largest_across <= 2;
    if (is_two_below || is_ring_one_below) {
      edits.value_kind[place] = FaceValueKind::kFromParticles;
    }
    if (is_decoy) {
      edits.value_kind[place] = FaceValueKind::kFromParticles;
      edits.velocity[place] = 1000.0;
    }
  }
  edits.sides_reaching[*face] = ToOneSide(kNoSide);
  WriteFaceEdits(edits, *scene);

  ASSERT_TRUE(ApplyStageToBlockOf(*scene, *face).has_value());

  const FilledVelocity entry = ReadFilledAt(*scene, *face).at_side[0];
  EXPECT_EQ(entry.kind, FillKind::kFitted);
  EXPECT_NEAR(entry.velocity, ComputeLinearField(kFilledFaceCentre, Axis::kX), 1e-11);
}

// Fills the X face at kFilledFaceCentre from the one source face `source_offset_x` widths from it along x, which holds
// 7 m/s, and gives the stage's result: the error, or the entry written.
std::expected<FilledVelocity, TransferError> ApplyOneSourceFill(double source_offset_x) {
  auto uniform = BuildUniformGrid(RunOn::kCpu);
  if (!uniform.has_value()) {
    return std::unexpected(TransferError::kInternalFault);
  }
  auto scene = BuildSnapshotScene(*std::move(uniform), {}, [](Vec3, Axis) {
    return 0.0;
  });
  if (!scene.has_value()) {
    return std::unexpected(TransferError::kInternalFault);
  }
  const std::optional<std::uint32_t> face = FindFaceAt(*scene, Axis::kX, kFilledFaceCentre);
  const std::optional<std::uint32_t> source = FindFaceAt(
      *scene,
      Axis::kX,
      {.x = kFilledFaceCentre.x + (0.1 * source_offset_x), .y = kFilledFaceCentre.y, .z = kFilledFaceCentre.z}
  );
  if (!face.has_value() || !source.has_value()) {
    return std::unexpected(TransferError::kInternalFault);
  }
  FaceEdits edits = ReadFaceEdits(*scene);
  ApplyNoValues(edits);
  edits.value_kind[*source] = FaceValueKind::kFromParticles;
  edits.velocity[*source] = 7.0;
  edits.sides_reaching[*face] = ToOneSide(kNoSide);
  WriteFaceEdits(edits, *scene);
  const std::expected<void, TransferFailure> stage_result = ApplyStageToBlockOf(*scene, *face);
  if (!stage_result.has_value()) {
    return std::unexpected(stage_result.error().error);
  }
  return ReadFilledAt(*scene, *face).at_side[0];
}

// The radius is strict: a source face exactly 4 widths away is out, one 3 widths away is in. A lone source cannot
// fit, so the one that is in is copied.
TEST(SaveGridBeforeForces, SourceExactlyAtTheLargestRadius_IsOutAndOneInside_IsIn) {
  const std::expected<FilledVelocity, TransferError> at_radius = ApplyOneSourceFill(-4.0);
  ASSERT_FALSE(at_radius.has_value());
  EXPECT_EQ(at_radius.error(), TransferError::kFaceCannotBeFilled);

  const std::expected<FilledVelocity, TransferError> inside_radius = ApplyOneSourceFill(-3.0);
  ASSERT_TRUE(inside_radius.has_value());
  EXPECT_EQ(inside_radius->kind, FillKind::kNearestSource);
  EXPECT_EQ(inside_radius->velocity, 7.0);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(SaveGridBeforeForces, TooFewParticlesFace_IsNotASource) {
  auto uniform = BuildUniformGrid(RunOn::kCpu);
  ASSERT_TRUE(uniform.has_value());
  auto scene = BuildSnapshotScene(*std::move(uniform), {}, [](Vec3 position, Axis axis) {
    return ComputeLinearField(position, axis);
  });
  ASSERT_TRUE(scene.has_value());
  const std::optional<std::uint32_t> face = FindFaceAt(*scene, Axis::kX, kFilledFaceCentre);
  const std::optional<std::uint32_t> too_few = FindFaceAt(*scene, Axis::kX, {.x = 0.5, .y = 0.55, .z = 0.55});
  const std::optional<std::uint32_t> from_solve = FindFaceAt(*scene, Axis::kX, {.x = 0.7, .y = 0.55, .z = 0.55});
  ASSERT_TRUE(face.has_value() && too_few.has_value() && from_solve.has_value());
  FaceEdits edits = ReadFaceEdits(*scene);
  edits.value_kind[*face] = FaceValueKind::kNoValue;
  edits.sides_reaching[*face] = ToOneSide(kNoSide);
  edits.value_kind[*too_few] = FaceValueKind::kTooFewParticles;
  edits.velocity[*too_few] = 1e30;
  edits.value_kind[*from_solve] = FaceValueKind::kFromSolve;
  WriteFaceEdits(edits, *scene);

  ASSERT_TRUE(ApplyStageToBlockOf(*scene, *face).has_value());

  const GridSnapshot& snapshot = scene->scene_arrays.before_forces;
  EXPECT_EQ(ReadAll(snapshot.is_source)[*too_few], 0);
  EXPECT_EQ(ReadAll(snapshot.is_source)[*face], 0);
  EXPECT_EQ(ReadAll(snapshot.is_source)[*from_solve], 1);
  EXPECT_EQ(ReadAll(snapshot.value_kind)[*too_few], FaceValueKind::kTooFewParticles);
  // The fit is over the linear field alone: a source of 1e30 would move it far off.
  const FilledVelocity entry = ReadFilledAt(*scene, *face).at_side[0];
  EXPECT_EQ(entry.kind, FillKind::kFitted);
  EXPECT_NEAR(entry.velocity, ComputeLinearField(kFilledFaceCentre, Axis::kX), 1e-11);
}

// The key of the set that a mask names.
MaterialSetKey ToKeyOf(const std::vector<std::uint8_t>& mask) {
  const std::expected<MaterialSetKey, TransferFailure> key = ToMaterialSetKey(mask, mask.size());
  EXPECT_TRUE(key.has_value());
  return key.value_or(MaterialSetKey{});
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(SaveGridBeforeForces, OutputOfAnotherSet_IsWrongMaterialSet) {
  const std::array<contact::Solid, 1> plate = {PlateAtX(0.6)};
  auto uniform = BuildUniformGrid(RunOn::kCpu);
  ASSERT_TRUE(uniform.has_value());
  auto scene = BuildSnapshotScene(*std::move(uniform), plate, [](Vec3, Axis) {
    return 0.0;
  });
  ASSERT_TRUE(scene.has_value());
  const std::vector<std::uint8_t> first_mask = {0, 1};
  const std::vector<std::uint8_t> second_mask = {1, 0};

  // Face values written for one set and a stage run for the other fail, in both directions. The same set passes.
  scene->face_values.grid_from_particles.material_set = ToKeyOf(first_mask);
  scene->material_is_counted = second_mask;
  const std::expected<void, TransferFailure> first_result = ApplyStageToBlockOf(*scene, 0);
  scene->face_values.grid_from_particles.material_set = ToKeyOf(second_mask);
  scene->material_is_counted = first_mask;
  const std::expected<void, TransferFailure> second_result = ApplyStageToBlockOf(*scene, 0);
  scene->material_is_counted = second_mask;
  const std::expected<void, TransferFailure> same_set_result = ApplyStageToBlockOf(*scene, 0);

  ASSERT_FALSE(first_result.has_value());
  EXPECT_EQ(first_result.error().error, TransferError::kWrongMaterialSet);
  ASSERT_FALSE(second_result.has_value());
  EXPECT_EQ(second_result.error().error, TransferError::kWrongMaterialSet);
  EXPECT_TRUE(same_set_result.has_value());
}

TEST(SaveGridBeforeForces, GridFromParticlesNotSaved_IsWrongStageOrder) {
  auto uniform = BuildUniformGrid(RunOn::kCpu);
  ASSERT_TRUE(uniform.has_value());
  auto scene = BuildSnapshotScene(*std::move(uniform), {}, [](Vec3, Axis) {
    return 0.0;
  });
  ASSERT_TRUE(scene.has_value());
  scene->face_values.grid_from_particles.step_try = 0;

  const std::expected<void, TransferFailure> stage_result = ApplyStageToBlockOf(*scene, 0);

  ASSERT_FALSE(stage_result.has_value());
  EXPECT_EQ(stage_result.error().error, TransferError::kWrongStageOrder);
  EXPECT_EQ(scene->scene_arrays.before_forces.step_try, 0U);
}

TEST(SaveGridBeforeForces, AfterPressureOutput_IsBadInput) {
  auto uniform = BuildUniformGrid(RunOn::kCpu);
  ASSERT_TRUE(uniform.has_value());
  auto scene = BuildSnapshotScene(*std::move(uniform), {}, [](Vec3, Axis) {
    return 0.0;
  });
  ASSERT_TRUE(scene.has_value());
  scene->scene_arrays.before_forces.time = GridTime::kAfterPressure;

  const std::expected<void, TransferFailure> stage_result = ApplyStageToBlockOf(*scene, 0);

  ASSERT_FALSE(stage_result.has_value());
  EXPECT_EQ(stage_result.error().error, TransferError::kBadInput);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(SaveGridBeforeForces, Success_RecordsTheOutputsIdentity) {
  auto uniform = BuildUniformGrid(RunOn::kCpu);
  ASSERT_TRUE(uniform.has_value());
  auto scene = BuildSnapshotScene(*std::move(uniform), {}, [](Vec3, Axis) {
    return 0.0;
  });
  ASSERT_TRUE(scene.has_value());
  scene->face_values.grid_from_particles.step_try = 5;

  ASSERT_TRUE(ApplyStageToBlockOf(*scene, 0).has_value());

  const GridSnapshot& snapshot = scene->scene_arrays.before_forces;
  EXPECT_EQ(snapshot.step_try, 5U);
  EXPECT_EQ(snapshot.time, GridTime::kBeforeForces);
  EXPECT_EQ(snapshot.material_set, ToKeyOf({1}));
  EXPECT_EQ(snapshot.grid_version.value, scene->test_grid->grid.version().value);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(SaveGridBeforeForces, EveryBlock_CopiesTheFaceValues) {
  const std::array<contact::Solid, 1> plate = {PlateAtX(0.6)};
  auto uniform = BuildUniformGrid(RunOn::kCpu);
  ASSERT_TRUE(uniform.has_value());
  auto scene = BuildSnapshotScene(*std::move(uniform), plate, [](Vec3 position, Axis axis) {
    return ComputeLinearField(position, axis);
  });
  ASSERT_TRUE(scene.has_value());
  const grid::GridTables tables = scene->test_grid->grid.tables(RunOn::kCpu);

  ASSERT_TRUE(ApplyStageToBlockOf(*scene, 0).has_value());

  // The copies cover every block, not the range alone, because a fill reads the border.
  const GridSnapshot& snapshot = scene->scene_arrays.before_forces;
  const FaceEdits expected = ReadFaceEdits(*scene);
  const std::vector<double> velocity = ReadAll(snapshot.velocity);
  const std::vector<FaceValueKind> value_kind = ReadAll(snapshot.value_kind);
  const std::vector<std::uint8_t> is_source = ReadAll(snapshot.is_source);
  const std::vector<std::uint8_t> outside_solid = ReadAll(snapshot.outside_solid);
  const std::vector<contact::PlateSide> side = ReadAll(snapshot.side);
  const std::vector<contact::PlateSide> solids_side = ReadAll(scene->scene_arrays.solids_at_start.side);
  const std::vector<std::uint8_t> solids_outside_solid = ReadAll(scene->scene_arrays.solids_at_start.outside_solid);
  std::size_t checked_place_count = 0;
  for (std::size_t place = 0; place < velocity.size(); ++place) {
    if (tables.face_piece_kinds[place] == grid::FacePieceKind::kNotAPiece) {
      continue;
    }
    ++checked_place_count;
    EXPECT_EQ(velocity[place], expected.velocity[place]);
    EXPECT_EQ(value_kind[place], expected.value_kind[place]);
    EXPECT_EQ(is_source[place], expected.value_kind[place] == FaceValueKind::kFromParticles ? 1 : 0);
    EXPECT_EQ(outside_solid[place], solids_outside_solid[place]);
    EXPECT_EQ(side[place], solids_side[place]);
  }
  // 3 axes x 13 planes x 12 x 12 faces.
  EXPECT_EQ(checked_place_count, 5616U);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ComputeFilledVelocity, MatchesTheSavedFill) {
  const std::array<contact::Solid, 1> plate = {PlateAtX(0.6)};
  auto uniform = BuildUniformGrid(RunOn::kCpu);
  ASSERT_TRUE(uniform.has_value());
  auto scene = BuildSnapshotScene(*std::move(uniform), plate, [](Vec3 position, Axis axis) {
    return position.x < 0.6 ? ComputeLinearField(position, axis) : 100.0 * ComputeLinearField(position, axis);
  });
  ASSERT_TRUE(scene.has_value());
  // Both sides reach the 4 X faces on the plane inside the plate at the height z = 0.55 m, so each is filled for two
  // sides, 8 fills; the other faces of the block read directly.
  FaceEdits edits = ReadFaceEdits(*scene);
  const grid::GridTables tables = scene->test_grid->grid.tables(RunOn::kCpu);
  const std::optional<std::uint32_t> any_face = FindFaceAt(*scene, Axis::kX, kFilledFaceCentre);
  ASSERT_TRUE(any_face.has_value());
  const std::uint32_t block = *any_face / kFacePlaces;
  for (std::uint32_t place = block * kFacePlaces; place < (block + 1) * kFacePlaces; ++place) {
    const grid::FacePlaceIndex face = {.value = place};
    const bool is_plate_face = tables.face_piece_kinds[place] != grid::FacePieceKind::kNotAPiece
        && grid::ToAxis(face) == Axis::kX && edits.value_kind[place] == FaceValueKind::kNoValue
        && std::abs(grid::ComputeFacePosition(tables, face).z - kFilledFaceCentre.z) < 1e-9;
    if (is_plate_face) {
      edits.sides_reaching[place] = ToTwoSides(kAgainstPlate, kAlongPlate);
    }
  }
  WriteFaceEdits(edits, *scene);
  ASSERT_TRUE(ApplyStageToBlockOf(*scene, *any_face).has_value());

  const GridSnapshot& snapshot = scene->scene_arrays.before_forces;
  const GridSnapshotOnProcessor snapshot_arrays = ToGridSnapshotOnProcessor(snapshot);
  const SolidsAtFacesOnProcessor solids = ToSolidsAtFacesOnProcessor(scene->scene_arrays.solids_at_start);
  const std::vector<FilledVelocitiesAtFace> saved = ReadAll(snapshot.filled);
  std::size_t fill_count = 0;
  std::size_t direct_count = 0;
  for (std::uint32_t place = block * kFacePlaces; place < (block + 1) * kFacePlaces; ++place) {
    if (tables.face_piece_kinds[place] == grid::FacePieceKind::kNotAPiece) {
      continue;
    }
    for (std::uint8_t side_entry = 0; side_entry < edits.sides_reaching[place].count; ++side_entry) {
      TransferError error = TransferError::kNone;
      const FilledVelocity found = ComputeFilledVelocity(
          tables,
          snapshot_arrays,
          solids,
          {.face = {.value = place}, .side = edits.sides_reaching[place].side[side_entry]},
          &error
      );
      EXPECT_EQ(error, TransferError::kNone);
      EXPECT_EQ(found.side, saved[place].at_side[side_entry].side);
      EXPECT_EQ(found.kind, saved[place].at_side[side_entry].kind);
      EXPECT_EQ(
          std::bit_cast<std::uint64_t>(found.velocity),
          std::bit_cast<std::uint64_t>(saved[place].at_side[side_entry].velocity)
      );
      fill_count += found.kind == FillKind::kNotNeeded ? 0 : 1;
      direct_count += found.kind == FillKind::kNotNeeded ? 1 : 0;
    }
  }
  EXPECT_EQ(fill_count, 8U);
  EXPECT_GT(direct_count, 100U);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ComputeFill, FacePlacePastTheGrid_IsInternalFault) {
  const std::array<contact::Solid, 1> plate = {PlateAtX(0.6)};
  auto uniform = BuildUniformGrid(RunOn::kCpu);
  ASSERT_TRUE(uniform.has_value());
  auto scene = BuildSnapshotScene(*std::move(uniform), plate, [](Vec3, Axis) {
    return 0.0;
  });
  ASSERT_TRUE(scene.has_value());
  ASSERT_TRUE(ApplyStageToBlockOf(*scene, 0).has_value());
  const grid::GridTables tables = scene->test_grid->grid.tables(RunOn::kCpu);
  const GridSnapshotOnProcessor snapshot_arrays = ToGridSnapshotOnProcessor(scene->scene_arrays.before_forces);
  const SolidsAtFacesOnProcessor solids = ToSolidsAtFacesOnProcessor(scene->scene_arrays.solids_at_start);
  std::optional<std::uint32_t> place_of_no_piece;
  for (std::uint32_t place = 0;
       place < tables.block_count * static_cast<std::uint32_t>(kFacePlaces) && !place_of_no_piece.has_value();
       ++place) {
    if (tables.face_piece_kinds[place] == grid::FacePieceKind::kNotAPiece) {
      place_of_no_piece = place;
    }
  }
  ASSERT_TRUE(place_of_no_piece.has_value());

  TransferError past_error = TransferError::kNone;
  const FilledVelocity past_fill = ComputeFill(
      tables,
      snapshot_arrays,
      solids,
      {.value = tables.block_count * static_cast<std::uint32_t>(kFacePlaces)},
      kNoSide,
      nullptr,
      &past_error
  );
  TransferError no_piece_error = TransferError::kNone;
  const FilledVelocity no_piece_fill =
      ComputeFill(tables, snapshot_arrays, solids, {.value = *place_of_no_piece}, kNoSide, nullptr, &no_piece_error);

  EXPECT_EQ(past_error, TransferError::kInternalFault);
  EXPECT_EQ(past_fill.kind, FillKind::kNotNeeded);
  EXPECT_EQ(no_piece_error, TransferError::kInternalFault);
  EXPECT_EQ(no_piece_fill.kind, FillKind::kNotNeeded);
}

}  // namespace
}  // namespace fluidity::transfer
