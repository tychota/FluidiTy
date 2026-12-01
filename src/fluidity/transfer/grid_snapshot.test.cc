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
#include "fluidity/base/memory_count.h"
#include "fluidity/base/run_memory.h"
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
    const std::function<double(Vec3 face_position, Axis axis)>& velocity_at_face,
    FilledFromSolved filled_from_solved = FilledFromSolved::kNotKept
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
      BuildSceneArrays(RunOn::kCpu, scene_particles->owner->particles, moved_grid->grid, 1, filled_from_solved);
  if (!scene_arrays.has_value()) {
    return std::nullopt;
  }
  if (!ApplySolidsAtFaces(scene_arrays->solids_at_start, moved_grid->grid, solids, 0.0).has_value()) {
    return std::nullopt;
  }
  if (!ApplySolidsAtFaces(scene_arrays->solids_at_end, moved_grid->grid, solids, 0.0).has_value()) {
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

// Gives every face of the block that holds `place` no reaching side, but the faces of `kept_places`: the stage then
// fills only those faces, which keeps a test of one face fast.
void ApplyNoReachingSidesExcept(FaceEdits& edits, std::uint32_t place, std::span<const std::uint32_t> kept_places) {
  const std::uint32_t block_first_place = (place / kFacePlaces) * kFacePlaces;
  for (std::uint32_t block_place = block_first_place; block_place < block_first_place + kFacePlaces; ++block_place) {
    if (std::ranges::find(kept_places, block_place) == kept_places.end()) {
      edits.sides_reaching[block_place] = SidesAtFace{};
    }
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

// Fills the X face `face` of `scene` (the oblique floor scene) when the only Z sources lie on one plane
// `plane_offset_x` widths from it along x, and sets `entry` to the value the stage wrote. The scene may be used again
// with another plane: every Z face and the face itself are set anew.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
void ApplyObliqueFloorFillFromZPlane(
    SnapshotScene& scene,
    grid::FacePlaceIndex face,
    double plane_offset_x,
    FilledVelocity& entry
) {
  FaceEdits edits = ReadFaceEdits(scene);
  const grid::GridTables tables = scene.test_grid->grid.tables(RunOn::kCpu);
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
  edits.value_kind[face.value] = FaceValueKind::kNoValue;
  edits.sides_reaching[face.value] = ToOneSide(kNoSide);
  WriteFaceEdits(edits, scene);
  ASSERT_TRUE(ApplyStageToBlockOf(scene, face.value).has_value());
  entry = ReadFilledAt(scene, face.value).at_side[0];
}

// The Z faces of the oblique floor's other axis lie on one plane 3.5 widths from the filled face, on either side of it.
// Their offsets are the largest the fill may use, and a search that starts beside the face and reaches 4 widths sees
// them only from the start that lies on their side. The Z value is then the nearest source, 5, and the vector is
// (1, 0, 5): the part through the floor is 0.6 + 0.8 x 5 = 4.6 and the value 1 - 0.6 x 4.6 = -1.76.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(SaveGridBeforeForces, ObliqueSolid_OtherAxisSourcesAtFourWidths_AreUsed) {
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
  for (const double plane_offset_x : {3.5, -3.5}) {
    FilledVelocity entry = {};
    ApplyObliqueFloorFillFromZPlane(*scene, {.value = *face}, plane_offset_x, entry);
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
  // at x = 0.4 m, y and z = 0.5 m, one size level smaller. Only the size-level-2 faces hold values.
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

// Not exact at size steps, and disabled until the design decides between a face search around a given centre and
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

TEST(SaveGridBeforeForces, MaskWithTrailingZeros_NamesTheSameSet) {
  const std::array<contact::Solid, 1> plate = {PlateAtX(0.6)};
  auto uniform = BuildUniformGrid(RunOn::kCpu);
  ASSERT_TRUE(uniform.has_value());
  auto scene = BuildSnapshotScene(*std::move(uniform), plate, [](Vec3, Axis) {
    return 0.0;
  });
  ASSERT_TRUE(scene.has_value());
  const std::vector<std::uint8_t> short_mask = {0, 1};
  const std::vector<std::uint8_t> long_mask = {0, 1, 0, 0};

  // The stage has no try, so it cannot see the length of the mask: the set is the lowest counted index and the count.
  scene->face_values.grid_from_particles.material_set = ToKeyOf(short_mask);
  scene->material_is_counted = long_mask;
  EXPECT_TRUE(ApplyStageToBlockOf(*scene, 0).has_value());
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

// The flags of the faces a solve wrote, with the memory they live in. `run_memory` is first, so it is destroyed last.
struct SolvedFlags {
  std::unique_ptr<RunMemory> run_memory;
  grid::FaceValues<std::uint8_t> was_solved;
};

// Builds flags for the grid of `scene` with `is_solved(place)` for each place.
std::optional<SolvedFlags>
BuildSolvedFlags(const SnapshotScene& scene, const std::function<bool(std::size_t)>& is_solved) {
  const grid::StaggeredGrid& staggered_grid = scene.test_grid->grid;
  const std::size_t place_count = std::size_t{staggered_grid.counts().cell_blocks} * kFacePlaces;
  auto run_memory = BuildRunMemory(RunOn::kCpu, ComputeRunMemoryPieceBytes(place_count));
  if (!run_memory.has_value()) {
    return std::nullopt;
  }
  auto owned_memory = std::make_unique<RunMemory>(std::move(*run_memory));
  auto built = grid::BuildFaceValues<std::uint8_t>(staggered_grid, *owned_memory);
  if (!built.has_value()) {
    return std::nullopt;
  }
  std::vector<std::uint8_t> flags(place_count);
  for (std::size_t place = 0; place < place_count; ++place) {
    flags[place] = is_solved(place) ? 1 : 0;
  }
  WriteAll(flags, *built);
  return SolvedFlags{.run_memory = std::move(owned_memory), .was_solved = std::move(*built)};
}

// The velocity after a solve, with the memory it lives in. `run_memory` is first, so it is destroyed last.
struct VelocityAfterPressure {
  std::unique_ptr<RunMemory> run_memory;
  grid::FaceValues<double> velocity;
};

// Builds a velocity array for the grid of `scene` that holds the velocity of the face values plus `shift` m/s.
std::optional<VelocityAfterPressure> BuildVelocityAfterPressure(const SnapshotScene& scene, double shift) {
  const grid::StaggeredGrid& staggered_grid = scene.test_grid->grid;
  const std::size_t place_count = std::size_t{staggered_grid.counts().cell_blocks} * kFacePlaces;
  auto run_memory = BuildRunMemory(RunOn::kCpu, ComputeRunMemoryPieceBytes(place_count * sizeof(double)));
  if (!run_memory.has_value()) {
    return std::nullopt;
  }
  auto owned_memory = std::make_unique<RunMemory>(std::move(*run_memory));
  auto built = grid::BuildFaceValues<double>(staggered_grid, *owned_memory);
  if (!built.has_value()) {
    return std::nullopt;
  }
  std::vector<double> velocity = ReadAll(scene.face_values.grid_from_particles.velocity);
  for (double& value : velocity) {
    value += shift;
  }
  WriteAll(velocity, *built);
  return VelocityAfterPressure{.run_memory = std::move(owned_memory), .velocity = std::move(*built)};
}

// Runs SaveGridAfterPressure over the block `first_block` with the given arrays and the solids at the end of the step.
std::expected<void, TransferFailure> ApplyAfterStageWithArrays(
    SnapshotScene& scene,
    std::uint32_t first_block,
    const grid::FaceValues<double>& velocity_after_pressure,
    const grid::FaceValues<std::uint8_t>* was_solved
) {
  const SaveGridInputs inputs = {
      .grid = scene.test_grid->grid,
      .blocks = {.first_block = first_block, .block_count = 1},
      .material_is_counted = scene.material_is_counted,
      .grid_from_particles = scene.face_values.grid_from_particles,
      .solids = scene.scene_arrays.solids_at_end,
  };
  return SaveGridAfterPressure(
      inputs,
      velocity_after_pressure,
      was_solved,
      scene.scene_arrays.after_pressure,
      scene.scene_arrays.transfer_buffers
  );
}

// Runs SaveGridAfterPressure over the one block that holds `place`, with the velocity of the face values plus
// `velocity_shift` as the velocity after the solve and the solids at the end of the step.
std::expected<void, TransferFailure> ApplyAfterStageToBlockOf(
    SnapshotScene& scene,
    std::uint32_t place,
    const SolvedFlags* flags,
    double velocity_shift = 0.0
) {
  const std::optional<VelocityAfterPressure> after_solve = BuildVelocityAfterPressure(scene, velocity_shift);
  if (!after_solve.has_value()) {
    return std::unexpected(TransferFailure{.error = TransferError::kInternalFault});
  }
  return ApplyAfterStageWithArrays(
      scene,
      place / kFacePlaces,
      after_solve->velocity,
      flags == nullptr ? nullptr : &flags->was_solved
  );
}

// The entries of `filled` or `filled_from_solved` of the after-pressure snapshot at `place`.
FilledVelocitiesAtFace ReadAfterFilledAt(const SnapshotScene& scene, std::uint32_t place) {
  return ReadAll(scene.scene_arrays.after_pressure.filled)[place];
}

FilledVelocitiesAtFace ReadAfterSolvedOnlyAt(const SnapshotScene& scene, std::uint32_t place) {
  return ReadAll(scene.scene_arrays.after_pressure.filled_from_solved)[place];
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(SaveGridAfterPressure, NoSolveForSet_EveryUsableFaceRead) {
  auto uniform = BuildUniformGrid(RunOn::kCpu);
  ASSERT_TRUE(uniform.has_value());
  // One face holds 1e30, the value an unsolved face would have: with no solve, it is usable and read as it is.
  auto scene = BuildSnapshotScene(*std::move(uniform), {}, [](Vec3 position, Axis axis) {
    return ComputeLinearField(position, axis);
  });
  ASSERT_TRUE(scene.has_value());
  const std::optional<std::uint32_t> face = FindFaceAt(*scene, Axis::kX, kFilledFaceCentre);
  ASSERT_TRUE(face.has_value());
  FaceEdits edits = ReadFaceEdits(*scene);
  edits.velocity[*face] = 1e30;
  WriteFaceEdits(edits, *scene);

  ASSERT_TRUE(ApplyAfterStageToBlockOf(*scene, *face, nullptr).has_value());

  const GridSnapshot& snapshot = scene->scene_arrays.after_pressure;
  EXPECT_EQ(snapshot.filled_from_solved.max_cell_blocks(), 0U);
  const std::vector<FaceValueKind> kinds = ReadAll(snapshot.value_kind);
  EXPECT_EQ(std::count(kinds.begin(), kinds.end(), FaceValueKind::kFromSolve), 0);
  const std::vector<FilledVelocitiesAtFace> filled = ReadAll(snapshot.filled);
  const std::uint32_t block = *face / kFacePlaces;
  std::size_t read_count = 0;
  for (std::uint32_t place = block * kFacePlaces; place < (block + 1) * kFacePlaces; ++place) {
    for (std::uint8_t side_entry = 0; side_entry < edits.sides_reaching[place].count; ++side_entry) {
      EXPECT_EQ(filled[place].at_side[side_entry].kind, FillKind::kNotNeeded);
      EXPECT_EQ(filled[place].at_side[side_entry].velocity, edits.velocity[place]);
      ++read_count;
    }
  }
  EXPECT_GT(read_count, 100U);
  EXPECT_EQ(filled[*face].at_side[0].velocity, 1e30);
  EXPECT_EQ(snapshot.step_try, scene->face_values.grid_from_particles.step_try);
  EXPECT_EQ(snapshot.time, GridTime::kAfterPressure);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(SaveGridSnapshots, ObliqueSolid_NoMotionThroughIt) {
  contact::Solid floor_at_start = ObliqueFloor();
  floor_at_start.motion.linear_velocity = {.x = 0.1, .y = 0.0, .z = 0.0};
  contact::Solid floor_at_end = ObliqueFloor();
  floor_at_end.motion.linear_velocity = {.x = 0.0, .y = 0.0, .z = 0.3};
  const std::array<contact::Solid, 1> solids_at_start = {floor_at_start};
  const std::array<contact::Solid, 1> solids_at_end = {floor_at_end};
  auto uniform = BuildUniformGrid(RunOn::kCpu);
  ASSERT_TRUE(uniform.has_value());
  // Every X face holds 1 m/s and every Z face 2 m/s, so a fit gives 1 and 2 at the face.
  const auto field = [](Vec3, Axis axis) {
    if (axis == Axis::kX) {
      return 1.0;
    }
    return axis == Axis::kZ ? 2.0 : 0.0;
  };
  auto scene = BuildSnapshotScene(*std::move(uniform), solids_at_start, field);
  ASSERT_TRUE(scene.has_value());
  constexpr double kStepDuration = 0.01;  // s.
  ASSERT_TRUE(
      ApplySolidsAtFaces(scene->scene_arrays.solids_at_end, scene->test_grid->grid, solids_at_end, kStepDuration)
          .has_value()
  );
  const std::optional<std::uint32_t> face = FindFaceAt(*scene, Axis::kX, {.x = 0.6, .y = 0.55, .z = 0.35});
  ASSERT_TRUE(face.has_value());
  FaceEdits edits = ReadFaceEdits(*scene);
  edits.value_kind[*face] = FaceValueKind::kNoValue;
  edits.sides_reaching[*face] = ToOneSide(kNoSide);
  WriteFaceEdits(edits, *scene);

  ASSERT_TRUE(ApplyStageToBlockOf(*scene, *face).has_value());
  ASSERT_TRUE(ApplyAfterStageToBlockOf(*scene, *face, nullptr).has_value());

  // By hand, with the normal {0.6, 0, 0.8}: the vector at the face is (1, 0, 2). Before the forces the solid moves at
  // (0.1, 0, 0), so the part through it is 0.6 x 0.9 + 0.8 x 2 = 2.14 and the value along x is 1 - 0.6 x 2.14 =
  // -0.284. After the pressure the solid moves at (0, 0, 0.3): 0.6 x 1 + 0.8 x 1.7 = 1.96 and 1 - 0.6 x 1.96 = -0.176.
  const FilledVelocity before_entry = ReadFilledAt(*scene, *face).at_side[0];
  const FilledVelocity after_entry = ReadAfterFilledAt(*scene, *face).at_side[0];
  EXPECT_EQ(before_entry.kind, FillKind::kFitted);
  EXPECT_NEAR(before_entry.velocity, -0.284, 1e-12);
  EXPECT_EQ(after_entry.kind, FillKind::kFitted);
  EXPECT_NEAR(after_entry.velocity, -0.176, 1e-12);
}

// What a face filled from solved sources reads, with and without the unsolved faces holding `unsolved_value`.
struct SolvedFillResult {
  FilledVelocity filled = {};
  FilledVelocity filled_from_solved = {};
  double face_position_field = 0.0;
};

// Fills the X face on the plane x = 0.6 m, which no solve wrote, over a linear field. Every other X face holds the
// field and is solved but the faces on the plane x = 0.7 m, which hold `unsolved_value` and are not solved.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
void ApplySolvedOnlyFill(double unsolved_value, SolvedFillResult& result) {
  auto uniform = BuildUniformGrid(RunOn::kCpu);
  ASSERT_TRUE(uniform.has_value());
  auto scene = BuildSnapshotScene(
      *std::move(uniform),
      {},
      [](Vec3 position, Axis axis) {
        return ComputeLinearField(position, axis);
      },
      FilledFromSolved::kKept
  );
  ASSERT_TRUE(scene.has_value());
  const std::optional<std::uint32_t> face = FindFaceAt(*scene, Axis::kX, kFilledFaceCentre);
  ASSERT_TRUE(face.has_value());
  FaceEdits edits = ReadFaceEdits(*scene);
  const grid::GridTables tables = scene->test_grid->grid.tables(RunOn::kCpu);
  const auto is_on_unsolved_plane = [&](std::size_t place) {
    const grid::FacePlaceIndex candidate = {.value = static_cast<std::uint32_t>(place)};
    return tables.face_piece_kinds[place] != grid::FacePieceKind::kNotAPiece && grid::ToAxis(candidate) == Axis::kX
        && std::abs(grid::ComputeFacePosition(tables, candidate).x - 0.7) < 1e-9;
  };
  for (std::size_t place = 0; place < edits.velocity.size(); ++place) {
    if (is_on_unsolved_plane(place)) {
      edits.velocity[place] = unsolved_value;
    }
  }
  edits.value_kind[*face] = FaceValueKind::kNoValue;
  edits.sides_reaching[*face] = ToOneSide(kNoSide);
  ApplyNoReachingSidesExcept(edits, *face, std::array{*face});
  WriteFaceEdits(edits, *scene);
  const auto is_solved = [&](std::size_t place) {
    const grid::FacePlaceIndex candidate = {.value = static_cast<std::uint32_t>(place)};
    return tables.face_piece_kinds[place] != grid::FacePieceKind::kNotAPiece && grid::ToAxis(candidate) == Axis::kX
        && place != *face && !is_on_unsolved_plane(place);
  };
  auto flags = BuildSolvedFlags(*scene, is_solved);
  ASSERT_TRUE(flags.has_value());

  ASSERT_TRUE(ApplyAfterStageToBlockOf(*scene, *face, &*flags).has_value());

  result.filled = ReadAfterFilledAt(*scene, *face).at_side[0];
  result.filled_from_solved = ReadAfterSolvedOnlyAt(*scene, *face).at_side[0];
  result.face_position_field = ComputeLinearField(kFilledFaceCentre, Axis::kX);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(SaveGridAfterPressure, FaceBeyondSolvedCells_ReachedBySolvedParticle_IsFilled) {
  SolvedFillResult result{};
  ApplySolvedOnlyFill(1e30, result);

  // The face is not solved, yet it has solved sources within 2 widths (the radius is strict, so offsets -1 to +1):
  // the planes x = 0.5 and 0.6 m. The plane x = 0.7 m holds 1e30 and is
  // not solved, so it never enters.
  EXPECT_EQ(result.filled_from_solved.kind, FillKind::kFitted);
  EXPECT_NEAR(result.filled_from_solved.velocity, result.face_position_field, 1e-12);
  // The fill from every source face does take the 1e30 faces in.
  EXPECT_GT(std::abs(result.filled.velocity - result.face_position_field), 1.0);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(SaveGridAfterPressure, FilledFromSolved_UsesSolvedSourcesOnly) {
  SolvedFillResult with_huge_value{};
  SolvedFillResult with_small_value{};
  ApplySolvedOnlyFill(1e30, with_huge_value);
  ApplySolvedOnlyFill(-3.0, with_small_value);

  // What the unsolved plane holds changes nothing of the fill from solved sources, to the last bit.
  EXPECT_EQ(with_huge_value.filled_from_solved.kind, with_small_value.filled_from_solved.kind);
  EXPECT_EQ(
      std::bit_cast<std::uint64_t>(with_huge_value.filled_from_solved.velocity),
      std::bit_cast<std::uint64_t>(with_small_value.filled_from_solved.velocity)
  );
  EXPECT_NE(
      std::bit_cast<std::uint64_t>(with_huge_value.filled.velocity),
      std::bit_cast<std::uint64_t>(with_small_value.filled.velocity)
  );
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(SaveGridAfterPressure, SolvedNoValueFace_IsFromSolve) {
  auto uniform = BuildUniformGrid(RunOn::kCpu);
  ASSERT_TRUE(uniform.has_value());
  auto scene = BuildSnapshotScene(
      *std::move(uniform),
      {},
      [](Vec3, Axis) {
        return 0.0;
      },
      FilledFromSolved::kKept
  );
  ASSERT_TRUE(scene.has_value());
  const std::optional<std::uint32_t> solved_face = FindFaceAt(*scene, Axis::kX, kFilledFaceCentre);
  const std::optional<std::uint32_t> unsolved_face = FindFaceAt(*scene, Axis::kX, {.x = 0.6, .y = 0.45, .z = 0.55});
  ASSERT_TRUE(solved_face.has_value() && unsolved_face.has_value());
  FaceEdits edits = ReadFaceEdits(*scene);
  edits.value_kind[*solved_face] = FaceValueKind::kNoValue;
  edits.velocity[*solved_face] = 0.7;
  edits.sides_reaching[*solved_face] = ToOneSide(kNoSide);
  edits.value_kind[*unsolved_face] = FaceValueKind::kNoValue;
  edits.velocity[*unsolved_face] = 9.0;
  // Two solved faces that have a kind keep it: a solve changes only a face without one.
  const std::optional<std::uint32_t> from_particles_face =
      FindFaceAt(*scene, Axis::kX, {.x = 0.6, .y = 0.65, .z = 0.55});
  const std::optional<std::uint32_t> too_few_face = FindFaceAt(*scene, Axis::kX, {.x = 0.6, .y = 0.55, .z = 0.45});
  ASSERT_TRUE(from_particles_face.has_value() && too_few_face.has_value());
  edits.value_kind[*from_particles_face] = FaceValueKind::kFromParticles;
  edits.value_kind[*too_few_face] = FaceValueKind::kTooFewParticles;
  ApplyNoReachingSidesExcept(edits, *solved_face, std::array{*solved_face});
  WriteFaceEdits(edits, *scene);
  auto flags = BuildSolvedFlags(*scene, [&](std::size_t place) {
    return place == *solved_face || place == *from_particles_face || place == *too_few_face;
  });
  ASSERT_TRUE(flags.has_value());

  ASSERT_TRUE(ApplyAfterStageToBlockOf(*scene, *solved_face, &*flags).has_value());

  // A solve writes no kind: the solved face with no kind is recorded as from the solve, a source, and read directly
  // from solved faces. The unsolved one stays without a value and is no source.
  const GridSnapshot& snapshot = scene->scene_arrays.after_pressure;
  EXPECT_EQ(ReadAll(snapshot.value_kind)[*solved_face], FaceValueKind::kFromSolve);
  EXPECT_EQ(ReadAll(snapshot.is_source)[*solved_face], 1);
  EXPECT_EQ(ReadAll(snapshot.velocity)[*solved_face], 0.7);
  EXPECT_EQ(ReadAll(snapshot.value_kind)[*unsolved_face], FaceValueKind::kNoValue);
  EXPECT_EQ(ReadAll(snapshot.is_source)[*unsolved_face], 0);
  EXPECT_EQ(ReadAll(snapshot.value_kind)[*from_particles_face], FaceValueKind::kFromParticles);
  EXPECT_EQ(ReadAll(snapshot.is_source)[*from_particles_face], 1);
  EXPECT_EQ(ReadAll(snapshot.value_kind)[*too_few_face], FaceValueKind::kTooFewParticles);
  EXPECT_EQ(ReadAll(snapshot.is_source)[*too_few_face], 0);
  const FilledVelocity solved_entry = ReadAfterSolvedOnlyAt(*scene, *solved_face).at_side[0];
  EXPECT_EQ(solved_entry.kind, FillKind::kNotNeeded);
  EXPECT_EQ(solved_entry.velocity, 0.7);
  const FilledVelocity plain_entry = ReadAfterFilledAt(*scene, *solved_face).at_side[0];
  EXPECT_EQ(plain_entry.kind, FillKind::kNotNeeded);
  EXPECT_EQ(plain_entry.velocity, 0.7);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(SaveGridAfterPressure, BeforeForcesSnapshotPassed_IsWrongStageOrder) {
  auto uniform = BuildUniformGrid(RunOn::kCpu);
  ASSERT_TRUE(uniform.has_value());
  auto scene = BuildSnapshotScene(*std::move(uniform), {}, [](Vec3, Axis) {
    return 0.0;
  });
  ASSERT_TRUE(scene.has_value());
  const SaveGridInputs inputs = {
      .grid = scene->test_grid->grid,
      .blocks = {.first_block = 0, .block_count = 1},
      .material_is_counted = scene->material_is_counted,
      .grid_from_particles = scene->face_values.grid_from_particles,
      .solids = scene->scene_arrays.solids_at_end,
  };
  scene->scene_arrays.before_forces.step_try = 4;

  const std::expected<void, TransferFailure> stage_result = SaveGridAfterPressure(
      inputs,
      scene->face_values.grid_from_particles.velocity,
      nullptr,
      scene->scene_arrays.before_forces,
      scene->scene_arrays.transfer_buffers
  );

  ASSERT_FALSE(stage_result.has_value());
  EXPECT_EQ(stage_result.error().error, TransferError::kWrongStageOrder);
  EXPECT_EQ(scene->scene_arrays.before_forces.step_try, 0U);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(SaveGridAfterPressure, FarSprayFace_IsNoSolvedSourceNotAFailure) {
  auto uniform = BuildUniformGrid(RunOn::kCpu);
  ASSERT_TRUE(uniform.has_value());
  auto scene = BuildSnapshotScene(
      *std::move(uniform),
      {},
      [](Vec3 position, Axis axis) {
        return ComputeLinearField(position, axis);
      },
      FilledFromSolved::kKept
  );
  ASSERT_TRUE(scene.has_value());
  const std::optional<std::uint32_t> face = FindFaceAt(*scene, Axis::kX, kFilledFaceCentre);
  ASSERT_TRUE(face.has_value());
  FaceEdits edits = ReadFaceEdits(*scene);
  edits.value_kind[*face] = FaceValueKind::kNoValue;
  edits.sides_reaching[*face] = ToOneSide(kNoSide);
  ApplyNoReachingSidesExcept(edits, *face, std::array{*face});
  WriteFaceEdits(edits, *scene);
  // The solve wrote no face at all, so no solved face is within 4 widths.
  auto flags = BuildSolvedFlags(*scene, [](std::size_t) {
    return false;
  });
  ASSERT_TRUE(flags.has_value());

  const std::expected<void, TransferFailure> stage_result = ApplyAfterStageToBlockOf(*scene, *face, &*flags);

  ASSERT_TRUE(stage_result.has_value());
  const FilledVelocity solved_entry = ReadAfterSolvedOnlyAt(*scene, *face).at_side[0];
  EXPECT_EQ(solved_entry.kind, FillKind::kNoSolvedSource);
  EXPECT_EQ(solved_entry.velocity, 0.0);
  const FilledVelocity plain_entry = ReadAfterFilledAt(*scene, *face).at_side[0];
  EXPECT_EQ(plain_entry.kind, FillKind::kFitted);
  EXPECT_EQ(scene->scene_arrays.after_pressure.step_try, scene->face_values.grid_from_particles.step_try);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(SaveGridAfterPressure, NoSolvedSourceButSolid_UsesSolidVelocity) {
  contact::Solid floor = ObliqueFloor();
  floor.motion.linear_velocity = {.x = 0.1, .y = 0.0, .z = 0.0};
  const std::array<contact::Solid, 1> solids = {floor};
  auto uniform = BuildUniformGrid(RunOn::kCpu);
  ASSERT_TRUE(uniform.has_value());
  auto scene = BuildSnapshotScene(
      *std::move(uniform),
      solids,
      [](Vec3, Axis) {
        return 0.0;
      },
      FilledFromSolved::kKept
  );
  ASSERT_TRUE(scene.has_value());
  const std::optional<std::uint32_t> face = FindFaceAt(*scene, Axis::kX, {.x = 0.6, .y = 0.55, .z = 0.35});
  ASSERT_TRUE(face.has_value());
  FaceEdits edits = ReadFaceEdits(*scene);
  edits.value_kind[*face] = FaceValueKind::kNoValue;
  edits.sides_reaching[*face] = ToOneSide(kNoSide);
  ApplyNoReachingSidesExcept(edits, *face, std::array{*face});
  WriteFaceEdits(edits, *scene);
  auto flags = BuildSolvedFlags(*scene, [](std::size_t) {
    return false;
  });
  ASSERT_TRUE(flags.has_value());

  ASSERT_TRUE(ApplyAfterStageToBlockOf(*scene, *face, &*flags).has_value());

  // No solved source, but a solid at the face: its 0.1 m/s along x, not kNoSolvedSource.
  const FilledVelocity solved_entry = ReadAfterSolvedOnlyAt(*scene, *face).at_side[0];
  EXPECT_EQ(solved_entry.kind, FillKind::kSolidVelocity);
  EXPECT_NEAR(solved_entry.velocity, 0.1, 1e-15);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(SaveGridAfterPressure, VelocityAfterPressureDiffers_EveryStageReadsIt) {
  auto uniform = BuildUniformGrid(RunOn::kCpu);
  ASSERT_TRUE(uniform.has_value());
  auto scene = BuildSnapshotScene(*std::move(uniform), {}, [](Vec3 position, Axis axis) {
    return ComputeLinearField(position, axis);
  });
  ASSERT_TRUE(scene.has_value());
  const std::optional<std::uint32_t> fitted_face = FindFaceAt(*scene, Axis::kX, kFilledFaceCentre);
  const std::optional<std::uint32_t> read_face = FindFaceAt(*scene, Axis::kX, {.x = 0.5, .y = 0.55, .z = 0.55});
  ASSERT_TRUE(fitted_face.has_value() && read_face.has_value());
  FaceEdits edits = ReadFaceEdits(*scene);
  edits.value_kind[*fitted_face] = FaceValueKind::kNoValue;
  edits.sides_reaching[*fitted_face] = ToOneSide(kNoSide);
  edits.sides_reaching[*read_face] = ToOneSide(kNoSide);
  ApplyNoReachingSidesExcept(edits, *fitted_face, std::array{*fitted_face, *read_face});
  WriteFaceEdits(edits, *scene);
  constexpr double kShift = 1.0;  // m/s between the velocity after the solve and the velocity from the particles.

  ASSERT_TRUE(ApplyAfterStageToBlockOf(*scene, *fitted_face, nullptr, kShift).has_value());

  // The saved velocity, a face read directly and a fitted face all follow the velocity after the solve.
  const GridSnapshot& snapshot = scene->scene_arrays.after_pressure;
  EXPECT_EQ(ReadAll(snapshot.velocity)[*read_face], edits.velocity[*read_face] + kShift);
  const FilledVelocity read_entry = ReadAfterFilledAt(*scene, *read_face).at_side[0];
  EXPECT_EQ(read_entry.kind, FillKind::kNotNeeded);
  EXPECT_EQ(read_entry.velocity, edits.velocity[*read_face] + kShift);
  const FilledVelocity fitted_entry = ReadAfterFilledAt(*scene, *fitted_face).at_side[0];
  EXPECT_EQ(fitted_entry.kind, FillKind::kFitted);
  EXPECT_NEAR(fitted_entry.velocity, ComputeLinearField(kFilledFaceCentre, Axis::kX) + kShift, 1e-11);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(SaveGridAfterPressure, UnsolvedSourceFace_FilledFromSolvedIsFittedNotRead) {
  auto uniform = BuildUniformGrid(RunOn::kCpu);
  ASSERT_TRUE(uniform.has_value());
  auto scene = BuildSnapshotScene(
      *std::move(uniform),
      {},
      [](Vec3 position, Axis axis) {
        return ComputeLinearField(position, axis);
      },
      FilledFromSolved::kKept
  );
  ASSERT_TRUE(scene.has_value());
  const std::optional<std::uint32_t> face = FindFaceAt(*scene, Axis::kX, kFilledFaceCentre);
  ASSERT_TRUE(face.has_value());
  FaceEdits edits = ReadFaceEdits(*scene);
  // The face has a value from the particles, 1e30, but no solve wrote it: only `filled` may read it as it is.
  edits.velocity[*face] = 1e30;
  edits.value_kind[*face] = FaceValueKind::kFromParticles;
  edits.sides_reaching[*face] = ToOneSide(kNoSide);
  ApplyNoReachingSidesExcept(edits, *face, std::array{*face});
  WriteFaceEdits(edits, *scene);
  const grid::GridTables tables = scene->test_grid->grid.tables(RunOn::kCpu);
  auto flags = BuildSolvedFlags(*scene, [&](std::size_t place) {
    const grid::FacePlaceIndex candidate = {.value = static_cast<std::uint32_t>(place)};
    return tables.face_piece_kinds[place] != grid::FacePieceKind::kNotAPiece && grid::ToAxis(candidate) == Axis::kX
        && place != *face;
  });
  ASSERT_TRUE(flags.has_value());

  ASSERT_TRUE(ApplyAfterStageToBlockOf(*scene, *face, &*flags).has_value());

  const FilledVelocity plain_entry = ReadAfterFilledAt(*scene, *face).at_side[0];
  EXPECT_EQ(plain_entry.kind, FillKind::kNotNeeded);
  EXPECT_EQ(plain_entry.velocity, 1e30);
  const FilledVelocity solved_entry = ReadAfterSolvedOnlyAt(*scene, *face).at_side[0];
  EXPECT_EQ(solved_entry.kind, FillKind::kFitted);
  EXPECT_NEAR(solved_entry.velocity, ComputeLinearField(kFilledFaceCentre, Axis::kX), 1e-12);
}

TEST(SaveGridAfterPressure, SolvedFlagsWithoutRoom_IsBadInputMinusOne) {
  auto uniform = BuildUniformGrid(RunOn::kCpu);
  ASSERT_TRUE(uniform.has_value());
  auto scene = BuildSnapshotScene(*std::move(uniform), {}, [](Vec3, Axis) {
    return 0.0;
  });
  ASSERT_TRUE(scene.has_value());
  auto flags = BuildSolvedFlags(*scene, [](std::size_t) {
    return true;
  });
  ASSERT_TRUE(flags.has_value());

  const std::expected<void, TransferFailure> stage_result = ApplyAfterStageToBlockOf(*scene, 0, &*flags);

  ASSERT_FALSE(stage_result.has_value());
  EXPECT_EQ(stage_result.error().error, TransferError::kBadInput);
  EXPECT_EQ(stage_result.error().magnitude, -1.0);
}

TEST(SaveGridAfterPressure, VelocityIsTheSnapshotsOwn_IsBadInputMinusTwo) {
  auto uniform = BuildUniformGrid(RunOn::kCpu);
  ASSERT_TRUE(uniform.has_value());
  auto scene = BuildSnapshotScene(*std::move(uniform), {}, [](Vec3, Axis) {
    return 0.0;
  });
  ASSERT_TRUE(scene.has_value());

  const std::expected<void, TransferFailure> stage_result =
      ApplyAfterStageWithArrays(*scene, 0, scene->scene_arrays.after_pressure.velocity, nullptr);

  ASSERT_FALSE(stage_result.has_value());
  EXPECT_EQ(stage_result.error().error, TransferError::kBadInput);
  EXPECT_EQ(stage_result.error().magnitude, -2.0);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(SaveGridAfterPressure, SolvedFlagsAreTheSnapshotsOwn_IsBadInputMinusThree) {
  auto uniform = BuildUniformGrid(RunOn::kCpu);
  ASSERT_TRUE(uniform.has_value());
  auto scene = BuildSnapshotScene(
      *std::move(uniform),
      {},
      [](Vec3, Axis) {
        return 0.0;
      },
      FilledFromSolved::kKept
  );
  ASSERT_TRUE(scene.has_value());
  const std::optional<VelocityAfterPressure> after_solve = BuildVelocityAfterPressure(*scene, 0.0);
  ASSERT_TRUE(after_solve.has_value());

  const std::expected<void, TransferFailure> is_source_result =
      ApplyAfterStageWithArrays(*scene, 0, after_solve->velocity, &scene->scene_arrays.after_pressure.is_source);
  const std::expected<void, TransferFailure> outside_solid_result =
      ApplyAfterStageWithArrays(*scene, 0, after_solve->velocity, &scene->scene_arrays.after_pressure.outside_solid);

  ASSERT_FALSE(is_source_result.has_value());
  EXPECT_EQ(is_source_result.error().error, TransferError::kBadInput);
  EXPECT_EQ(is_source_result.error().magnitude, -3.0);
  ASSERT_FALSE(outside_solid_result.has_value());
  EXPECT_EQ(outside_solid_result.error().error, TransferError::kBadInput);
  EXPECT_EQ(outside_solid_result.error().magnitude, -3.0);
}

}  // namespace
}  // namespace fluidity::transfer
