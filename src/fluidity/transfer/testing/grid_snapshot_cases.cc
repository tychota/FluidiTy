#include "fluidity/transfer/testing/grid_snapshot_cases.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "fluidity/base/axis.h"
#include "fluidity/base/memory_count.h"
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
#include "fluidity/particles/particles.h"
#include "fluidity/particles/testing/particles_support.h"
#include "fluidity/transfer/face_value_types.h"
#include "fluidity/transfer/failure_mapping.h"
#include "fluidity/transfer/grid_from_particles.h"
#include "fluidity/transfer/grid_snapshot.h"
#include "fluidity/transfer/material_set.h"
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
// The X face on the plane x = 0.6 m at the middle of its block: the face that most cases fill.
constexpr Vec3 kFilledFaceCentre = {.x = 0.6, .y = 0.55, .z = 0.55};
// The X face 0.08 m above the oblique floor along its normal: inside the distance at which a face meets the solid,
// outside the solid.
constexpr Vec3 kFloorFaceCentre = {.x = 0.6, .y = 0.55, .z = 0.35};
// The size-level-0 X face of the three-size-level grid that the size-step cases fill.
constexpr Vec3 kTargetCentre = {.x = 0.4, .y = 0.2, .z = 0.2};
// Faces next to kFilledFaceCentre in the case where a solve wrote some faces and not others: one a solve did not write,
// one from the particles and one with too few particles.
constexpr Vec3 kUnsolvedCentre = {.x = 0.6, .y = 0.45, .z = 0.55};
constexpr Vec3 kFromParticlesCentre = {.x = 0.6, .y = 0.65, .z = 0.55};
constexpr Vec3 kTooFewCentre = {.x = 0.6, .y = 0.55, .z = 0.45};
constexpr std::uint64_t kHoleSeed = 20261201;  // Fixes which faces are made empty.
constexpr std::uint64_t kHolePercent = 6;  // Of the faces are made empty.

// One value of the field a + B x for the velocity axis `axis` at `position`.
double ComputeLinearField(Vec3 position, Axis axis) {
  constexpr std::array<Vec3, 3> kFieldChange = {
      Vec3{.x = 0.5, .y = -0.25, .z = 0.125},
      Vec3{.x = -0.375, .y = 0.5, .z = 0.25},
      Vec3{.x = 0.125, .y = 0.25, .z = -0.5},
  };
  constexpr Vec3 kFieldAtOrigin = {.x = 0.3, .y = -0.2, .z = 0.1};
  const auto axis_number = static_cast<std::size_t>(axis);
  double constant = kFieldAtOrigin.z;
  if (axis == Axis::kX) {
    constant = kFieldAtOrigin.x;
  } else if (axis == Axis::kY) {
    constant = kFieldAtOrigin.y;
  }
  return constant + math::Dot(kFieldChange[axis_number], position);
}

double ComputeLinearFieldAt(Vec3 position, Axis axis) {
  return ComputeLinearField(position, axis);
}

double ComputeZero(Vec3 /*position*/, Axis /*axis*/) {
  return 0.0;
}

// 1 m/s along x, 2 m/s along z, 0 along y: a fit gives these at the face, and the oblique floor takes motion off them.
double ComputeXAndZField(Vec3 /*position*/, Axis axis) {
  if (axis == Axis::kX) {
    return 1.0;
  }
  return axis == Axis::kZ ? 2.0 : 0.0;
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

// The place of the face piece of `axis` whose centre is `centre`, within rounding.
std::optional<std::uint32_t> FindFacePlace(const grid::GridTables& tables, Axis axis, Vec3 centre) {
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

// Gives every face no value and no reaching side: no face is a source, and the stages fill nothing.
void ApplyNoValues(SnapshotFaceEdits& edits) {
  for (std::size_t place = 0; place < edits.value_kind.size(); ++place) {
    edits.value_kind[place] = FaceValueKind::kNoValue;
    edits.sides_reaching[place] = SidesAtFace{};
  }
}

// Gives every face of the block that holds `place` no reaching side, but the faces of `kept_places`: the stages then
// fill only those faces.
void ApplyNoReachingSidesExcept(
    SnapshotFaceEdits& edits,
    std::uint32_t place,
    std::span<const std::uint32_t> kept_places
) {
  const std::uint32_t block_first_place = (place / kFacePlaces) * kFacePlaces;
  for (std::uint32_t block_place = block_first_place; block_place < block_first_place + kFacePlaces; ++block_place) {
    if (std::ranges::find(kept_places, block_place) == kept_places.end()) {
      edits.sides_reaching[block_place] = SidesAtFace{};
    }
  }
}

bool ComputeIsFacePiece(const grid::GridTables& tables, std::size_t place) {
  return tables.face_piece_kinds[place] != grid::FacePieceKind::kNotAPiece;
}

bool ComputeIsFaceOfAxis(const grid::GridTables& tables, std::size_t place, Axis axis) {
  const grid::FacePlaceIndex face = {.value = static_cast<std::uint32_t>(place)};
  return ComputeIsFacePiece(tables, place) && grid::ToAxis(face) == axis;
}

Vec3 ComputeCentreOf(const grid::GridTables& tables, std::size_t place) {
  return grid::ComputeFacePosition(tables, {.value = static_cast<std::uint32_t>(place)});
}

// Adds to `cells` the cells of size level `size_level` whose coordinates are within `first..last` on each axis, but not
// those whose coordinates are within `hole_first..hole_last` on each axis.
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

// Biggest cells 0.4 m wide and two size steps: the size-level-0 cells 0..3 on each axis but the split cells 1..2, the
// size-level-1 cells 2..5 but the split cells 3..4, and the size-level-2 cells 6..9 (0.1 m wide, x, y and z in
// [0.6, 1.0) m).
std::expected<grid::TestGrid, grid::GridFailure> BuildThreeSizeLevelsGrid(RunOn run_on) {
  const grid::GridFrame frame{.origin = {.x = 0, .y = 0, .z = 0}, .biggest_cell_width = 0.4, .size_level_count = 3};
  std::vector<grid::CellId> cells;
  ApplyCellsOfBoxWithHole(grid::SizeLevel{0}, 0, 3, 1, 2, cells);
  ApplyCellsOfBoxWithHole(grid::SizeLevel{1}, 2, 5, 3, 4, cells);
  ApplyCellsOfBoxWithHole(grid::SizeLevel{2}, 6, 9, 10, 9, cells);
  const grid::GridInputs inputs{.frame = frame, .active_cells = cells, .version = {.value = 1}};
  return grid::BuildTestGrid(inputs, {.max_cell_blocks = particles::kTestGridCellBlocks, .run_on = run_on});
}

// Biggest cells 0.1 m wide, size level 0 over 0..11 on each axis but the split cell {6, 5, 4}, and the size-level-1
// cells 12..13 on x, 10..11 on y and 8..9 on z, which lie beside the cells at x = 1.2 m.
std::expected<grid::TestGrid, grid::GridFailure> BuildSplitCellBesideFloorGrid(RunOn run_on) {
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
  return grid::BuildTestGrid(inputs, {.max_cell_blocks = particles::kTestGridCellBlocks, .run_on = run_on});
}

std::expected<grid::TestGrid, grid::GridFailure> BuildGridOfKind(SnapshotGridKind grid_kind, RunOn run_on) {
  switch (grid_kind) {
    case SnapshotGridKind::kUniform:
      return BuildUniformGrid(run_on);
    case SnapshotGridKind::kSizeStep:
      return BuildSizeStepGrid(run_on);
    case SnapshotGridKind::kThreeSizeLevels:
      return BuildThreeSizeLevelsGrid(run_on);
    case SnapshotGridKind::kSplitCellBesideFloor:
      break;
  }
  return BuildSplitCellBesideFloorGrid(run_on);
}

// The floor of the oblique cases, moving at `linear_velocity`.
contact::Solid BuildMovingFloor(Vec3 linear_velocity) {
  contact::Solid floor = ObliqueFloor();
  floor.motion.linear_velocity = linear_velocity;
  return floor;
}

// ---- The cases of SaveGridBeforeForces. ----

// A plate at x = 0.6 m. The side against its normal holds the linear field and the side along it holds 1e30. The face
// on the plane inside the plate has no value of its own, and particles of both sides reach it.
SnapshotCase BuildLinearFieldAcrossPlateCase() {
  SnapshotCase snapshot_case;
  snapshot_case.name = "LinearFieldAcrossPlate";
  snapshot_case.solids_at_start = {PlateAtX(0.6)};
  snapshot_case.velocity_at_face = [](Vec3 position, Axis axis) {
    return position.x < 0.6 ? ComputeLinearField(position, axis) : 1e30;
  };
  snapshot_case.block_of_face = SnapshotFaceAddress{.axis = Axis::kX, .centre = kFilledFaceCentre};
  snapshot_case.edit_faces = [](const grid::GridTables& tables, SnapshotFaceEdits& edits) {
    const std::optional<std::uint32_t> face = FindFacePlace(tables, Axis::kX, kFilledFaceCentre);
    if (!face.has_value()) {
      return false;
    }
    edits.sides_reaching[*face] = ToTwoSides(kAgainstPlate, kAlongPlate);
    return true;
  };
  return snapshot_case;
}

// Two sources on the filled face's plane, one cell width either side of it along y, so that both are nearest. Their
// velocities differ.
SnapshotCase BuildCoplanarSourcesCase() {
  SnapshotCase snapshot_case;
  snapshot_case.name = "CoplanarSourcesCopyNearest";
  snapshot_case.velocity_at_face = ComputeLinearFieldAt;
  snapshot_case.block_of_face = SnapshotFaceAddress{.axis = Axis::kX, .centre = kFilledFaceCentre};
  snapshot_case.edit_faces = [](const grid::GridTables& tables, SnapshotFaceEdits& edits) {
    const std::optional<std::uint32_t> face = FindFacePlace(tables, Axis::kX, kFilledFaceCentre);
    const std::optional<std::uint32_t> source_below = FindFacePlace(tables, Axis::kX, {.x = 0.6, .y = 0.45, .z = 0.55});
    const std::optional<std::uint32_t> source_above = FindFacePlace(tables, Axis::kX, {.x = 0.6, .y = 0.65, .z = 0.55});
    if (!face.has_value() || !source_below.has_value() || !source_above.has_value()) {
      return false;
    }
    ApplyNoValues(edits);
    edits.value_kind[*source_below] = FaceValueKind::kFromParticles;
    edits.velocity[*source_below] = 1.0;
    edits.value_kind[*source_above] = FaceValueKind::kFromParticles;
    edits.velocity[*source_above] = 2.0;
    edits.sides_reaching[*face] = ToOneSide(kNoSide);
    return true;
  };
  return snapshot_case;
}

// No source face, but the oblique floor moves at 0.1 m/s along x and is 0.08 m from the face.
SnapshotCase BuildNoSourceButSolidCase() {
  SnapshotCase snapshot_case;
  snapshot_case.name = "NoSourceButSolid";
  snapshot_case.solids_at_start = {BuildMovingFloor({.x = 0.1, .y = 0.0, .z = 0.0})};
  snapshot_case.velocity_at_face = ComputeZero;
  snapshot_case.block_of_face = SnapshotFaceAddress{.axis = Axis::kX, .centre = kFloorFaceCentre};
  snapshot_case.edit_faces = [](const grid::GridTables& tables, SnapshotFaceEdits& edits) {
    const std::optional<std::uint32_t> face = FindFacePlace(tables, Axis::kX, kFloorFaceCentre);
    if (!face.has_value()) {
      return false;
    }
    ApplyNoValues(edits);
    edits.sides_reaching[*face] = ToOneSide(kNoSide);
    return true;
  };
  return snapshot_case;
}

// Every X face holds 1 m/s and every Z face 2 m/s, so a fit gives 1 and 2 at the face beside the oblique floor, and the
// motion through the floor is taken off.
SnapshotCase BuildObliqueFloorCase(const std::string& name, std::vector<contact::Solid> solids_at_start) {
  SnapshotCase snapshot_case;
  snapshot_case.name = name;
  snapshot_case.solids_at_start = std::move(solids_at_start);
  snapshot_case.velocity_at_face = ComputeXAndZField;
  snapshot_case.block_of_face = SnapshotFaceAddress{.axis = Axis::kX, .centre = kFloorFaceCentre};
  snapshot_case.edit_faces = [](const grid::GridTables& tables, SnapshotFaceEdits& edits) {
    const std::optional<std::uint32_t> face = FindFacePlace(tables, Axis::kX, kFloorFaceCentre);
    if (!face.has_value()) {
      return false;
    }
    edits.value_kind[*face] = FaceValueKind::kNoValue;
    edits.sides_reaching[*face] = ToOneSide(kNoSide);
    return true;
  };
  return snapshot_case;
}

// The floor moves at (0.1, 0, 0) at the start of the step and at (0, 0, 0.3) at its end.
SnapshotCase BuildMovingFloorCase() {
  SnapshotCase snapshot_case =
      BuildObliqueFloorCase("ObliqueFloorMovesDuringTheStep", {BuildMovingFloor({.x = 0.1, .y = 0.0, .z = 0.0})});
  snapshot_case.solids_at_end = {BuildMovingFloor({.x = 0.0, .y = 0.0, .z = 0.3})};
  snapshot_case.step_duration = 0.01;
  return snapshot_case;
}

// The Z faces beside the oblique floor lie on one plane `plane_offset_x` widths from the filled face along x, and every
// other Z face has no value: the Z value is found from sources at the largest offsets a fill may use.
SnapshotCase BuildOtherAxisPlaneCase(const std::string& name, double plane_offset_x) {
  SnapshotCase snapshot_case;
  snapshot_case.name = name;
  snapshot_case.solids_at_start = {ObliqueFloor()};
  snapshot_case.velocity_at_face = [](Vec3 /*position*/, Axis axis) {
    return axis == Axis::kX ? 1.0 : 5.0;
  };
  snapshot_case.block_of_face = SnapshotFaceAddress{.axis = Axis::kX, .centre = kFloorFaceCentre};
  snapshot_case.edit_faces = [plane_offset_x](const grid::GridTables& tables, SnapshotFaceEdits& edits) {
    const std::optional<std::uint32_t> face = FindFacePlace(tables, Axis::kX, kFloorFaceCentre);
    if (!face.has_value()) {
      return false;
    }
    // Every Z face but those on the plane has no value, and those within 3 widths across and below 4 along z hold 5.
    for (std::uint32_t place = 0; place < edits.value_kind.size(); ++place) {
      if (!ComputeIsFaceOfAxis(tables, place, Axis::kZ)) {
        continue;
      }
      const Vec3 position = ComputeCentreOf(tables, place);
      const double offset_x = (position.x - kFloorFaceCentre.x) / 0.1;
      const double offset_y = (position.y - kFloorFaceCentre.y) / 0.1;
      const double offset_z = (position.z - kFloorFaceCentre.z) / 0.1;
      const bool is_on_plane = std::abs(offset_x - plane_offset_x) < 1e-9;
      const bool is_in_reach = std::abs(offset_y) < 3.0 + 1e-9 && std::abs(offset_z) < 4.0 - 1e-9;
      edits.value_kind[place] = is_on_plane && is_in_reach ? FaceValueKind::kFromParticles : FaceValueKind::kNoValue;
    }
    edits.value_kind[*face] = FaceValueKind::kNoValue;
    edits.sides_reaching[*face] = ToOneSide(kNoSide);
    return true;
  };
  return snapshot_case;
}

// The size-level-0 X face at x = 0.4 m beside two size-level-0 cells is filled, and no other face reaches a side. The
// size-level-2 faces hold `size_level_two_velocity`; the size-level-1 faces, one size level from the target, hold the
// linear field when `has_size_level_one_sources`.
SnapshotCase
BuildThreeSizeLevelsCase(const std::string& name, bool has_size_level_one_sources, double size_level_two_velocity) {
  SnapshotCase snapshot_case;
  snapshot_case.name = name;
  snapshot_case.grid_kind = SnapshotGridKind::kThreeSizeLevels;
  snapshot_case.velocity_at_face = ComputeLinearFieldAt;
  snapshot_case.block_of_face = SnapshotFaceAddress{.axis = Axis::kX, .centre = kTargetCentre};
  snapshot_case.edit_faces = [has_size_level_one_sources,
                              size_level_two_velocity](const grid::GridTables& tables, SnapshotFaceEdits& edits) {
    const std::optional<std::uint32_t> target = FindFacePlace(tables, Axis::kX, kTargetCentre);
    if (!target.has_value()) {
      return false;
    }
    for (std::uint32_t place = 0; place < edits.value_kind.size(); ++place) {
      if (!ComputeIsFacePiece(tables, place)) {
        continue;
      }
      const grid::FacePlaceIndex face = {.value = place};
      const auto size_level = static_cast<int>(grid::ToSizeLevel(tables, grid::ToCellBlockIndex(face)));
      edits.value_kind[place] = FaceValueKind::kNoValue;
      if (size_level == 2) {
        edits.value_kind[place] = FaceValueKind::kFromParticles;
        edits.velocity[place] = size_level_two_velocity;
      } else if (size_level == 1 && has_size_level_one_sources) {
        edits.value_kind[place] = FaceValueKind::kFromParticles;
      }
      edits.sides_reaching[place] = SidesAtFace{};
    }
    edits.sides_reaching[*target] = ToOneSide(kNoSide);
    return true;
  };
  return snapshot_case;
}

// The beside-the-floor case that the fill does not get exactly right at a size step (design 5.4, an open question): the
// X face at x = 0.6 m beside an oblique floor, the size-level-0 cell above its cell_high split into 8 size-level-1
// cells, and the only Z source at (0.85, 0.55, 0.4) m. Both processors must give the same, inexact, value.
SnapshotCase BuildSizeStepOtherAxisSourceCase() {
  SnapshotCase snapshot_case;
  snapshot_case.name = "ObliqueFloorSizeStepOtherAxisSource";
  snapshot_case.grid_kind = SnapshotGridKind::kSplitCellBesideFloor;
  snapshot_case.solids_at_start = {ObliqueFloor()};
  snapshot_case.velocity_at_face = [](Vec3 /*position*/, Axis axis) {
    return axis == Axis::kX ? 1.0 : 5.0;
  };
  snapshot_case.block_of_face = SnapshotFaceAddress{.axis = Axis::kX, .centre = kFloorFaceCentre};
  snapshot_case.edit_faces = [](const grid::GridTables& tables, SnapshotFaceEdits& edits) {
    const std::optional<std::uint32_t> face = FindFacePlace(tables, Axis::kX, kFloorFaceCentre);
    const std::optional<std::uint32_t> only_source = FindFacePlace(tables, Axis::kZ, {.x = 0.85, .y = 0.55, .z = 0.4});
    if (!face.has_value() || !only_source.has_value()) {
      return false;
    }
    for (std::uint32_t place = 0; place < edits.value_kind.size(); ++place) {
      if (ComputeIsFaceOfAxis(tables, place, Axis::kZ)) {
        edits.value_kind[place] = place == *only_source ? FaceValueKind::kFromParticles : FaceValueKind::kNoValue;
      }
    }
    edits.value_kind[*face] = FaceValueKind::kNoValue;
    edits.sides_reaching[*face] = ToOneSide(kNoSide);
    return true;
  };
  return snapshot_case;
}

// Nothing holds a value and one face reaches a side: no source and no solid, so the stage fails kFaceCannotBeFilled.
SnapshotCase BuildNothingCase() {
  SnapshotCase snapshot_case;
  snapshot_case.name = "NothingToFillFrom";
  snapshot_case.velocity_at_face = ComputeZero;
  snapshot_case.block_of_face = SnapshotFaceAddress{.axis = Axis::kX, .centre = kFilledFaceCentre};
  snapshot_case.edit_faces = [](const grid::GridTables& tables, SnapshotFaceEdits& edits) {
    const std::optional<std::uint32_t> face = FindFacePlace(tables, Axis::kX, kFilledFaceCentre);
    if (!face.has_value()) {
      return false;
    }
    ApplyNoValues(edits);
    edits.sides_reaching[*face] = ToOneSide(kNoSide);
    return true;
  };
  return snapshot_case;
}

// One face that two sides reach, with one source face a width away that holds a NaN and no solid. The side that no
// solid gives (the first) reads the source and fails kNotFinite; the side of the plate (the second) finds no source
// of its side and fails kFaceCannotBeFilled. Both items fail, with different errors, so only the order by face place
// and then side picks the first.
SnapshotCase BuildTwoSidesFailDifferentlyCase() {
  SnapshotCase snapshot_case;
  snapshot_case.name = "TwoSidesOfAFaceFailDifferently";
  snapshot_case.velocity_at_face = ComputeZero;
  snapshot_case.block_of_face = SnapshotFaceAddress{.axis = Axis::kX, .centre = kFilledFaceCentre};
  snapshot_case.edit_faces = [](const grid::GridTables& tables, SnapshotFaceEdits& edits) {
    const std::optional<std::uint32_t> face = FindFacePlace(tables, Axis::kX, kFilledFaceCentre);
    const std::optional<std::uint32_t> source = FindFacePlace(
        tables,
        Axis::kX,
        {.x = kFilledFaceCentre.x - 0.1, .y = kFilledFaceCentre.y, .z = kFilledFaceCentre.z}
    );
    if (!face.has_value() || !source.has_value()) {
      return false;
    }
    ApplyNoValues(edits);
    edits.value_kind[*source] = FaceValueKind::kFromParticles;
    edits.velocity[*source] = std::numeric_limits<double>::quiet_NaN();
    edits.sides_reaching[*face] = ToTwoSides(kNoSide, kAlongPlate);
    return true;
  };
  return snapshot_case;
}

// Sources: the plane two widths below the filled face (all of it within three widths on y and z), and on the plane one
// width below only the ring of faces two widths away across. The plane three widths below holds decoys of 1000 m/s,
// which radius 3 leaves out because its test is strict.
SnapshotCase BuildSourcesAtThreeWidthsCase() {
  SnapshotCase snapshot_case;
  snapshot_case.name = "SourcesAtThreeWidths";
  snapshot_case.velocity_at_face = ComputeLinearFieldAt;
  snapshot_case.block_of_face = SnapshotFaceAddress{.axis = Axis::kX, .centre = kFilledFaceCentre};
  snapshot_case.edit_faces = [](const grid::GridTables& tables, SnapshotFaceEdits& edits) {
    const std::optional<std::uint32_t> face = FindFacePlace(tables, Axis::kX, kFilledFaceCentre);
    if (!face.has_value()) {
      return false;
    }
    ApplyNoValues(edits);
    for (std::uint32_t place = 0; place < edits.value_kind.size(); ++place) {
      if (!ComputeIsFaceOfAxis(tables, place, Axis::kX)) {
        continue;
      }
      const Vec3 position = ComputeCentreOf(tables, place);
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
    return true;
  };
  return snapshot_case;
}

// The one source face `source_offset_x` widths from the filled face along x holds 7 m/s. A source exactly 4 widths away
// is out of the largest radius and the stage fails; one 3 widths away is copied.
SnapshotCase BuildOneSourceCase(const std::string& name, double source_offset_x) {
  SnapshotCase snapshot_case;
  snapshot_case.name = name;
  snapshot_case.velocity_at_face = ComputeZero;
  snapshot_case.block_of_face = SnapshotFaceAddress{.axis = Axis::kX, .centre = kFilledFaceCentre};
  snapshot_case.edit_faces = [source_offset_x](const grid::GridTables& tables, SnapshotFaceEdits& edits) {
    const std::optional<std::uint32_t> face = FindFacePlace(tables, Axis::kX, kFilledFaceCentre);
    const std::optional<std::uint32_t> source = FindFacePlace(
        tables,
        Axis::kX,
        {.x = kFilledFaceCentre.x + (0.1 * source_offset_x), .y = kFilledFaceCentre.y, .z = kFilledFaceCentre.z}
    );
    if (!face.has_value() || !source.has_value()) {
      return false;
    }
    ApplyNoValues(edits);
    edits.value_kind[*source] = FaceValueKind::kFromParticles;
    edits.velocity[*source] = 7.0;
    edits.sides_reaching[*face] = ToOneSide(kNoSide);
    return true;
  };
  return snapshot_case;
}

// A neighbour with too few particles holds 1e30 and is no source; one a solve wrote has no kind and is a source.
SnapshotCase BuildTooFewParticlesCase() {
  SnapshotCase snapshot_case;
  snapshot_case.name = "TooFewParticlesFaceIsNotASource";
  snapshot_case.velocity_at_face = ComputeLinearFieldAt;
  snapshot_case.block_of_face = SnapshotFaceAddress{.axis = Axis::kX, .centre = kFilledFaceCentre};
  snapshot_case.edit_faces = [](const grid::GridTables& tables, SnapshotFaceEdits& edits) {
    const std::optional<std::uint32_t> face = FindFacePlace(tables, Axis::kX, kFilledFaceCentre);
    const std::optional<std::uint32_t> too_few = FindFacePlace(tables, Axis::kX, {.x = 0.5, .y = 0.55, .z = 0.55});
    const std::optional<std::uint32_t> from_solve = FindFacePlace(tables, Axis::kX, {.x = 0.7, .y = 0.55, .z = 0.55});
    if (!face.has_value() || !too_few.has_value() || !from_solve.has_value()) {
      return false;
    }
    edits.value_kind[*face] = FaceValueKind::kNoValue;
    edits.sides_reaching[*face] = ToOneSide(kNoSide);
    edits.value_kind[*too_few] = FaceValueKind::kTooFewParticles;
    edits.velocity[*too_few] = 1e30;
    edits.value_kind[*from_solve] = FaceValueKind::kFromSolve;
    return true;
  };
  return snapshot_case;
}

// Both sides of a plate reach the 4 X faces on the plane inside the plate at the height z = 0.55 m of one block, so
// each is filled for two sides, 8 fills; the other faces of the block read directly.
SnapshotCase BuildPlateFacesBothSidesCase() {
  SnapshotCase snapshot_case;
  snapshot_case.name = "PlateFacesReachedByBothSides";
  snapshot_case.solids_at_start = {PlateAtX(0.6)};
  snapshot_case.velocity_at_face = [](Vec3 position, Axis axis) {
    return position.x < 0.6 ? ComputeLinearField(position, axis) : 100.0 * ComputeLinearField(position, axis);
  };
  snapshot_case.block_of_face = SnapshotFaceAddress{.axis = Axis::kX, .centre = kFilledFaceCentre};
  snapshot_case.edit_faces = [](const grid::GridTables& tables, SnapshotFaceEdits& edits) {
    const std::optional<std::uint32_t> any_face = FindFacePlace(tables, Axis::kX, kFilledFaceCentre);
    if (!any_face.has_value()) {
      return false;
    }
    const std::uint32_t block = *any_face / kFacePlaces;
    for (std::uint32_t place = block * kFacePlaces; place < (block + 1) * kFacePlaces; ++place) {
      const bool is_plate_face = ComputeIsFaceOfAxis(tables, place, Axis::kX)
          && edits.value_kind[place] == FaceValueKind::kNoValue
          && std::abs(ComputeCentreOf(tables, place).z - kFilledFaceCentre.z) < 1e-9;
      if (is_plate_face) {
        edits.sides_reaching[place] = ToTwoSides(kAgainstPlate, kAlongPlate);
      }
    }
    return true;
  };
  return snapshot_case;
}

// A distinct value for each face and each axis, between -1 and 1.
double ComputeDistinctValue(Vec3 position, Axis axis) {
  return std::sin((31.0 * position.x) + (17.0 * position.y) + (7.0 * position.z) + (2.0 * static_cast<double>(axis)));
}

// Empties about kHolePercent of the faces so that the stages must fill them, over every block of the grid, and, with
// `plate_faces_reach_both_sides`, lets both sides of the plate reach every face on the plane inside the plate. A face
// on the plane of a solid whose normal has a part along its axis is left alone.
SnapshotCase BuildHolesCase(const std::string& name, SnapshotGridKind grid_kind, bool plate_faces_reach_both_sides) {
  SnapshotCase snapshot_case;
  snapshot_case.name = name;
  snapshot_case.grid_kind = grid_kind;
  if (plate_faces_reach_both_sides) {
    snapshot_case.solids_at_start = {PlateAtX(0.6)};
  }
  snapshot_case.velocity_at_face = ComputeDistinctValue;
  snapshot_case.edit_faces = [plate_faces_reach_both_sides](const grid::GridTables& tables, SnapshotFaceEdits& edits) {
    // NOLINTNEXTLINE(bugprone-random-generator-seed): the seed fixes which faces are holes.
    std::mt19937_64 generator(kHoleSeed);
    for (std::size_t place = 0; place < edits.value_kind.size(); ++place) {
      const grid::FacePlaceIndex face = {.value = static_cast<std::uint32_t>(place)};
      const std::uint64_t draw = generator();
      if (!ComputeIsFacePiece(tables, place)) {
        continue;
      }
      if (plate_faces_reach_both_sides && edits.outside_solid[place] == 0) {
        edits.sides_reaching[place] = ToTwoSides(kAgainstPlate, kAlongPlate);
        continue;
      }
      const bool is_hole = draw % 100 < kHolePercent;
      const bool is_solid_beside_face_on_its_side =
          edits.solid_velocity[place].has_solid && edits.solid_velocity[place].side == edits.side[place];
      const bool is_corrected_by_solid = is_solid_beside_face_on_its_side && grid::ToAxis(face) == Axis::kX;
      if (is_hole && !is_corrected_by_solid && edits.outside_solid[place] != 0) {
        edits.value_kind[place] = FaceValueKind::kNoValue;
        edits.velocity[place] = 0.0;
      }
    }
    return true;
  };
  return snapshot_case;
}

// ---- The cases of SaveGridAfterPressure. ----

// One face holds 1e30, the value an unsolved face would have: with no solve it is usable and read as it is.
SnapshotCase BuildHugeValueNoSolveCase() {
  SnapshotCase snapshot_case;
  snapshot_case.name = "FaceHoldsHugeValueWithNoSolve";
  snapshot_case.velocity_at_face = ComputeLinearFieldAt;
  snapshot_case.block_of_face = SnapshotFaceAddress{.axis = Axis::kX, .centre = kFilledFaceCentre};
  snapshot_case.edit_faces = [](const grid::GridTables& tables, SnapshotFaceEdits& edits) {
    const std::optional<std::uint32_t> face = FindFacePlace(tables, Axis::kX, kFilledFaceCentre);
    if (!face.has_value()) {
      return false;
    }
    edits.velocity[*face] = 1e30;
    return true;
  };
  return snapshot_case;
}

// The X face on the plane x = 0.6 m, which no solve wrote, over a linear field. Every other X face holds the field and
// is solved but the faces on the plane x = 0.7 m, which hold `unsolved_value` and are not solved.
SnapshotCase BuildSolvedOnlyFillCase(const std::string& name, double unsolved_value) {
  SnapshotCase snapshot_case;
  snapshot_case.name = name;
  snapshot_case.velocity_at_face = ComputeLinearFieldAt;
  snapshot_case.block_of_face = SnapshotFaceAddress{.axis = Axis::kX, .centre = kFilledFaceCentre};
  snapshot_case.has_solve = true;
  snapshot_case.edit_faces = [unsolved_value](const grid::GridTables& tables, SnapshotFaceEdits& edits) {
    const std::optional<std::uint32_t> face = FindFacePlace(tables, Axis::kX, kFilledFaceCentre);
    if (!face.has_value()) {
      return false;
    }
    for (std::size_t place = 0; place < edits.velocity.size(); ++place) {
      if (ComputeIsFaceOfAxis(tables, place, Axis::kX) && std::abs(ComputeCentreOf(tables, place).x - 0.7) < 1e-9) {
        edits.velocity[place] = unsolved_value;
      }
    }
    edits.value_kind[*face] = FaceValueKind::kNoValue;
    edits.sides_reaching[*face] = ToOneSide(kNoSide);
    ApplyNoReachingSidesExcept(edits, *face, std::array{*face});
    return true;
  };
  snapshot_case.build_solved_flags = [](const grid::GridTables& tables, const SnapshotFaceEdits& edits) {
    const std::optional<std::uint32_t> face = FindFacePlace(tables, Axis::kX, kFilledFaceCentre);
    std::vector<std::uint8_t> flags(edits.velocity.size(), 0);
    for (std::size_t place = 0; place < flags.size(); ++place) {
      const bool is_on_unsolved_plane =
          ComputeIsFaceOfAxis(tables, place, Axis::kX) && std::abs(ComputeCentreOf(tables, place).x - 0.7) < 1e-9;
      const bool is_solved = ComputeIsFaceOfAxis(tables, place, Axis::kX) && place != face && !is_on_unsolved_plane;
      flags[place] = is_solved ? 1 : 0;
    }
    return flags;
  };
  return snapshot_case;
}

// A solve writes no kind: the solved face with no kind is recorded as from the solve, a source, and read directly from
// solved faces. An unsolved one stays without a value, and two solved faces that have a kind keep it.
SnapshotCase BuildSolvedNoValueFaceCase() {
  SnapshotCase snapshot_case;
  snapshot_case.name = "SolvedFaceWithNoKindIsFromSolve";
  snapshot_case.velocity_at_face = [](Vec3 /*position*/, Axis /*axis*/) {
    return 0.0;
  };
  snapshot_case.block_of_face = SnapshotFaceAddress{.axis = Axis::kX, .centre = kFilledFaceCentre};
  snapshot_case.has_solve = true;
  snapshot_case.edit_faces = [](const grid::GridTables& tables, SnapshotFaceEdits& edits) {
    const std::optional<std::uint32_t> solved_face = FindFacePlace(tables, Axis::kX, kFilledFaceCentre);
    const std::optional<std::uint32_t> unsolved_face = FindFacePlace(tables, Axis::kX, kUnsolvedCentre);
    const std::optional<std::uint32_t> from_particles_face = FindFacePlace(tables, Axis::kX, kFromParticlesCentre);
    const std::optional<std::uint32_t> too_few_face = FindFacePlace(tables, Axis::kX, kTooFewCentre);
    if (!solved_face.has_value() || !unsolved_face.has_value() || !from_particles_face.has_value()
        || !too_few_face.has_value()) {
      return false;
    }
    edits.value_kind[*solved_face] = FaceValueKind::kNoValue;
    edits.velocity[*solved_face] = 0.7;
    edits.sides_reaching[*solved_face] = ToOneSide(kNoSide);
    edits.value_kind[*unsolved_face] = FaceValueKind::kNoValue;
    edits.velocity[*unsolved_face] = 9.0;
    edits.value_kind[*from_particles_face] = FaceValueKind::kFromParticles;
    edits.value_kind[*too_few_face] = FaceValueKind::kTooFewParticles;
    ApplyNoReachingSidesExcept(edits, *solved_face, std::array{*solved_face});
    return true;
  };
  snapshot_case.build_solved_flags = [](const grid::GridTables& tables, const SnapshotFaceEdits& edits) {
    const std::optional<std::uint32_t> solved_face = FindFacePlace(tables, Axis::kX, kFilledFaceCentre);
    const std::optional<std::uint32_t> from_particles_face = FindFacePlace(tables, Axis::kX, kFromParticlesCentre);
    const std::optional<std::uint32_t> too_few_face = FindFacePlace(tables, Axis::kX, kTooFewCentre);
    std::vector<std::uint8_t> flags(edits.velocity.size(), 0);
    for (const std::optional<std::uint32_t> place : {solved_face, from_particles_face, too_few_face}) {
      if (place.has_value()) {
        flags[*place] = 1;
      }
    }
    return flags;
  };
  return snapshot_case;
}

// The solve wrote no face at all, so no solved face is within 4 widths: the fill from solved faces is kNoSolvedSource,
// or the solid's velocity when a solid is at the face.
SnapshotCase BuildNoSolvedSourceCase(const std::string& name, std::vector<contact::Solid> solids, Vec3 face_centre) {
  SnapshotCase snapshot_case;
  snapshot_case.name = name;
  snapshot_case.solids_at_start = std::move(solids);
  snapshot_case.velocity_at_face = ComputeLinearFieldAt;
  snapshot_case.block_of_face = SnapshotFaceAddress{.axis = Axis::kX, .centre = face_centre};
  snapshot_case.has_solve = true;
  snapshot_case.edit_faces = [face_centre](const grid::GridTables& tables, SnapshotFaceEdits& edits) {
    const std::optional<std::uint32_t> face = FindFacePlace(tables, Axis::kX, face_centre);
    if (!face.has_value()) {
      return false;
    }
    edits.value_kind[*face] = FaceValueKind::kNoValue;
    edits.sides_reaching[*face] = ToOneSide(kNoSide);
    ApplyNoReachingSidesExcept(edits, *face, std::array{*face});
    return true;
  };
  snapshot_case.build_solved_flags = [](const grid::GridTables& /*tables*/, const SnapshotFaceEdits& edits) {
    return std::vector<std::uint8_t>(edits.velocity.size(), 0);
  };
  return snapshot_case;
}

// The velocity after the solve differs from the velocity from the particles by 1 m/s: the saved velocity, a face read
// directly and a fitted face all follow it.
SnapshotCase BuildVelocityAfterPressureDiffersCase() {
  SnapshotCase snapshot_case;
  snapshot_case.name = "VelocityAfterPressureDiffers";
  snapshot_case.velocity_at_face = ComputeLinearFieldAt;
  snapshot_case.block_of_face = SnapshotFaceAddress{.axis = Axis::kX, .centre = kFilledFaceCentre};
  snapshot_case.velocity_shift = 1.0;
  snapshot_case.edit_faces = [](const grid::GridTables& tables, SnapshotFaceEdits& edits) {
    const std::optional<std::uint32_t> fitted_face = FindFacePlace(tables, Axis::kX, kFilledFaceCentre);
    const std::optional<std::uint32_t> read_face = FindFacePlace(tables, Axis::kX, {.x = 0.5, .y = 0.55, .z = 0.55});
    if (!fitted_face.has_value() || !read_face.has_value()) {
      return false;
    }
    edits.value_kind[*fitted_face] = FaceValueKind::kNoValue;
    edits.sides_reaching[*fitted_face] = ToOneSide(kNoSide);
    edits.sides_reaching[*read_face] = ToOneSide(kNoSide);
    ApplyNoReachingSidesExcept(edits, *fitted_face, std::array{*fitted_face, *read_face});
    return true;
  };
  return snapshot_case;
}

// The face has a value from the particles, 1e30, but no solve wrote it: only `filled` may read it as it is.
SnapshotCase BuildUnsolvedSourceFaceCase() {
  SnapshotCase snapshot_case;
  snapshot_case.name = "UnsolvedSourceFaceIsFittedFromSolved";
  snapshot_case.velocity_at_face = ComputeLinearFieldAt;
  snapshot_case.block_of_face = SnapshotFaceAddress{.axis = Axis::kX, .centre = kFilledFaceCentre};
  snapshot_case.has_solve = true;
  snapshot_case.edit_faces = [](const grid::GridTables& tables, SnapshotFaceEdits& edits) {
    const std::optional<std::uint32_t> face = FindFacePlace(tables, Axis::kX, kFilledFaceCentre);
    if (!face.has_value()) {
      return false;
    }
    edits.velocity[*face] = 1e30;
    edits.value_kind[*face] = FaceValueKind::kFromParticles;
    edits.sides_reaching[*face] = ToOneSide(kNoSide);
    ApplyNoReachingSidesExcept(edits, *face, std::array{*face});
    return true;
  };
  snapshot_case.build_solved_flags = [](const grid::GridTables& tables, const SnapshotFaceEdits& edits) {
    const std::optional<std::uint32_t> face = FindFacePlace(tables, Axis::kX, kFilledFaceCentre);
    std::vector<std::uint8_t> flags(edits.velocity.size(), 0);
    for (std::size_t place = 0; place < flags.size(); ++place) {
      flags[place] = ComputeIsFaceOfAxis(tables, place, Axis::kX) && place != face ? 1 : 0;
    }
    return flags;
  };
  return snapshot_case;
}

// ---- Reading and writing the arrays. ----

template <typename Value>
std::expected<std::vector<Value>, TransferFailure> ReadFaceArray(const grid::FaceValues<Value>& values) {
  std::vector<Value> everything(std::size_t{values.block_count()} * kFacePlaces);
  const std::expected<void, grid::GridFailure> read = grid::ReadValues(values, everything);
  if (!read.has_value()) {
    return std::unexpected(ToTransferFailure(read.error()));
  }
  return everything;
}

template <typename Value>
std::expected<void, TransferFailure>
WriteFaceArray(const std::vector<Value>& everything, grid::FaceValues<Value>& values) {
  const std::expected<void, grid::GridFailure> written = grid::WriteValues<Value, kFacePlaces>(everything, &values);
  if (!written.has_value()) {
    return std::unexpected(ToTransferFailure(written.error()));
  }
  return {};
}

// Builds the scene of `snapshot_case` on `run_on` up to the solids: no face values are written.
std::expected<SnapshotScene, TransferFailure>
BuildSceneWithoutFaceValues(RunOn run_on, const SnapshotCase& snapshot_case) {
  auto built_grid = BuildGridOfKind(snapshot_case.grid_kind, run_on);
  if (!built_grid.has_value()) {
    return std::unexpected(ToTransferFailure(built_grid.error()));
  }
  auto test_grid = std::make_unique<grid::TestGrid>(std::move(*built_grid));
  std::unique_ptr<grid::TestGrid> cpu_grid;
  if (run_on == RunOn::kGpu) {
    auto built_twin = BuildGridOfKind(snapshot_case.grid_kind, RunOn::kCpu);
    if (!built_twin.has_value()) {
      return std::unexpected(ToTransferFailure(built_twin.error()));
    }
    cpu_grid = std::make_unique<grid::TestGrid>(std::move(*built_twin));
  }
  const grid::StaggeredGrid& grid_on_cpu = cpu_grid != nullptr ? cpu_grid->grid : test_grid->grid;

  // One particle stands in the scene only because the arrays are sized from a particle store.
  const std::array<ParticleSpec, 1> specs = {ParticleSpec{.position = {.x = 0.45, .y = 0.45, .z = 0.45}, .mass = 1e-3}};
  const std::array<SceneMaterialKind, 1> kinds = {SceneMaterialKind::kPlainLiquid};
  const std::vector<particles::MaterialParticlesSettings> materials = BuildSceneMaterials(kinds);
  auto scene_particles =
      BuildSceneParticles(run_on, test_grid->grid, specs, materials, cpu_grid != nullptr ? &cpu_grid->grid : nullptr);
  if (!scene_particles.has_value()) {
    return std::unexpected(ToTransferFailure(scene_particles.error()));
  }
  const FilledFromSolved filled_from_solved =
      snapshot_case.has_solve ? FilledFromSolved::kKept : FilledFromSolved::kNotKept;
  auto scene_arrays =
      BuildSceneArrays(run_on, scene_particles->owner->particles, test_grid->grid, 1, filled_from_solved);
  if (!scene_arrays.has_value()) {
    return std::unexpected(scene_arrays.error());
  }

  // The arrays are written through the grid on the CPU, which gives the face centres.
  const std::vector<contact::Solid>& solids_at_end =
      snapshot_case.solids_at_end.empty() ? snapshot_case.solids_at_start : snapshot_case.solids_at_end;
  if (const auto applied =
          ApplySolidsAtFaces(scene_arrays->solids_at_start, grid_on_cpu, snapshot_case.solids_at_start, 0.0);
      !applied.has_value()) {
    return std::unexpected(ToTransferFailure(applied.error()));
  }
  if (const auto applied =
          ApplySolidsAtFaces(scene_arrays->solids_at_end, grid_on_cpu, solids_at_end, snapshot_case.step_duration);
      !applied.has_value()) {
    return std::unexpected(ToTransferFailure(applied.error()));
  }
  return SnapshotScene{
      .test_grid = std::move(test_grid),
      .cpu_grid = std::move(cpu_grid),
      .scene_particles = std::move(*scene_particles),
      .scene_arrays = std::move(*scene_arrays),
      .material_is_counted = {1},
      .solve_memory = nullptr,
      .velocity_after_pressure = {},
      .was_solved = {},
      .has_solve = snapshot_case.has_solve,
      .blocks = {},
  };
}

}  // namespace

std::vector<SnapshotCase> BuildSnapshotCases() {
  std::vector<SnapshotCase> cases;
  // The scenes of SaveGridBeforeForces.
  cases.push_back(BuildLinearFieldAcrossPlateCase());
  cases.push_back(BuildCoplanarSourcesCase());
  cases.push_back(BuildNoSourceButSolidCase());
  cases.push_back(BuildObliqueFloorCase("ObliqueFloorTakesOffMotionThroughIt", {ObliqueFloor()}));
  cases.push_back(BuildMovingFloorCase());
  cases.push_back(BuildOtherAxisPlaneCase("ObliqueFloorOtherAxisSourcesAtPlusThreeAndAHalfWidths", 3.5));
  cases.push_back(BuildOtherAxisPlaneCase("ObliqueFloorOtherAxisSourcesAtMinusThreeAndAHalfWidths", -3.5));
  cases.push_back(BuildThreeSizeLevelsCase("SourcesOnlyTwoSizeLevelsAway", false, 1.0));
  cases.push_back(BuildThreeSizeLevelsCase("SourcesOneSizeLevelAwayAndDecoysTwoAway", true, 1e30));
  cases.push_back(BuildSizeStepOtherAxisSourceCase());
  cases.push_back(BuildNothingCase());
  cases.push_back(BuildTwoSidesFailDifferentlyCase());
  cases.push_back(BuildSourcesAtThreeWidthsCase());
  cases.push_back(BuildOneSourceCase("OneSourceAtFourWidths", -4.0));
  cases.push_back(BuildOneSourceCase("OneSourceAtThreeWidths", -3.0));
  cases.push_back(BuildTooFewParticlesCase());
  cases.push_back(BuildPlateFacesBothSidesCase());
  cases.push_back(BuildHolesCase("HolesOnTheUniformGridWithPlate", SnapshotGridKind::kUniform, true));
  cases.push_back(BuildHolesCase("HolesOnTheSizeStepGrid", SnapshotGridKind::kSizeStep, false));
  // The scenes of SaveGridAfterPressure.
  cases.push_back(BuildHugeValueNoSolveCase());
  cases.push_back(BuildSolvedOnlyFillCase("SolvedOnlyFillWithHugeUnsolvedValue", 1e30));
  cases.push_back(BuildSolvedOnlyFillCase("SolvedOnlyFillWithSmallUnsolvedValue", -3.0));
  cases.push_back(BuildSolvedNoValueFaceCase());
  cases.push_back(BuildNoSolvedSourceCase("FarSprayFaceHasNoSolvedSource", {}, kFilledFaceCentre));
  cases.push_back(BuildNoSolvedSourceCase(
      "NoSolvedSourceButSolid",
      {BuildMovingFloor({.x = 0.1, .y = 0.0, .z = 0.0})},
      kFloorFaceCentre
  ));
  cases.push_back(BuildVelocityAfterPressureDiffersCase());
  cases.push_back(BuildUnsolvedSourceFaceCase());
  return cases;
}

std::expected<SnapshotInputs, TransferFailure> BuildSnapshotInputs(const SnapshotCase& snapshot_case) {
  // Steps: 1 a scene on the CPU for the solids  2 the face values  3 the edit  4 the solve and the range
  // Step 1.
  auto scene = BuildSceneWithoutFaceValues(RunOn::kCpu, snapshot_case);
  if (!scene.has_value()) {
    return std::unexpected(scene.error());
  }
  const grid::StaggeredGrid& staggered_grid = scene->test_grid->grid;
  const grid::GridTables tables = staggered_grid.tables(RunOn::kCpu);
  const SolidsAtFaces& solids = scene->scene_arrays.solids_at_start;
  const std::expected<MaterialSetKey, TransferFailure> set_key = ToMaterialSetKey(scene->material_is_counted, 1);
  if (!set_key.has_value()) {
    return std::unexpected(set_key.error());
  }

  // Step 2.
  auto face_values = BuildGridFromParticlesByFunction(staggered_grid, solids, *set_key, snapshot_case.velocity_at_face);
  if (!face_values.has_value()) {
    return std::unexpected(face_values.error());
  }
  const GridFromParticles& values = face_values->grid_from_particles;
  auto velocity = ReadFaceArray(values.velocity);
  auto value_kind = ReadFaceArray(values.value_kind);
  auto sides_reaching = ReadFaceArray(values.sides_reaching);
  auto outside_solid = ReadFaceArray(solids.outside_solid);
  auto side = ReadFaceArray(solids.side);
  auto solid_velocity = ReadFaceArray(solids.solid_velocity);
  if (!velocity.has_value() || !value_kind.has_value() || !sides_reaching.has_value() || !outside_solid.has_value()
      || !side.has_value() || !solid_velocity.has_value()) {
    return std::unexpected(TransferFailure{.error = TransferError::kInternalFault});
  }
  SnapshotInputs inputs;
  inputs.faces = {
      .velocity = std::move(*velocity),
      .value_kind = std::move(*value_kind),
      .sides_reaching = std::move(*sides_reaching),
      .outside_solid = std::move(*outside_solid),
      .side = std::move(*side),
      .solid_velocity = std::move(*solid_velocity),
  };

  // Step 3.
  if (snapshot_case.edit_faces && !snapshot_case.edit_faces(tables, inputs.faces)) {
    return std::unexpected(TransferFailure{.error = TransferError::kBadInput});
  }

  // Step 4.
  if (snapshot_case.has_solve) {
    inputs.was_solved = snapshot_case.build_solved_flags(tables, inputs.faces);
  }
  inputs.velocity_after_pressure = inputs.faces.velocity;
  for (double& value : inputs.velocity_after_pressure) {
    value += snapshot_case.velocity_shift;
  }
  inputs.blocks = staggered_grid.all_blocks();
  if (snapshot_case.block_of_face.has_value()) {
    const std::optional<std::uint32_t> face =
        FindFacePlace(tables, snapshot_case.block_of_face->axis, snapshot_case.block_of_face->centre);
    if (!face.has_value()) {
      return std::unexpected(TransferFailure{.error = TransferError::kBadInput});
    }
    inputs.blocks = {.first_block = *face / kFacePlaces, .block_count = 1};
  }
  return inputs;
}

std::expected<SnapshotScene, TransferFailure>
BuildSnapshotScene(RunOn run_on, const SnapshotCase& snapshot_case, const SnapshotInputs& inputs) {
  // Steps: 1 the grids, the particles, the arrays and the solids  2 the face values  3 the solve
  // Step 1.
  auto scene = BuildSceneWithoutFaceValues(run_on, snapshot_case);
  if (!scene.has_value()) {
    return scene;
  }
  scene->blocks = inputs.blocks;

  // Step 2.
  GridFromParticles& face_values = scene->scene_arrays.grid_from_particles;
  if (auto written = WriteFaceArray(inputs.faces.velocity, face_values.velocity); !written.has_value()) {
    return std::unexpected(written.error());
  }
  if (auto written = WriteFaceArray(inputs.faces.value_kind, face_values.value_kind); !written.has_value()) {
    return std::unexpected(written.error());
  }
  if (auto written = WriteFaceArray(inputs.faces.sides_reaching, face_values.sides_reaching); !written.has_value()) {
    return std::unexpected(written.error());
  }
  const std::expected<MaterialSetKey, TransferFailure> set_key = ToMaterialSetKey(scene->material_is_counted, 1);
  if (!set_key.has_value()) {
    return std::unexpected(set_key.error());
  }
  face_values.material_set = *set_key;
  face_values.step_try = 1;

  // Step 3: the velocity after pressure and the solved flags, on the scene's processor.
  const grid::StaggeredGrid& staggered_grid = scene->test_grid->grid;
  const std::size_t place_count = std::size_t{staggered_grid.counts().cell_blocks} * kFacePlaces;
  auto run_memory = BuildRunMemory(
      run_on,
      ComputeRunMemoryPieceBytes(place_count * sizeof(double)) + ComputeRunMemoryPieceBytes(place_count)
  );
  if (!run_memory.has_value()) {
    return std::unexpected(ToTransferFailure(run_memory.error(), place_count * (sizeof(double) + 1)));
  }
  scene->solve_memory = std::make_unique<RunMemory>(std::move(*run_memory));
  auto velocity_after_pressure = grid::BuildFaceValues<double>(staggered_grid, *scene->solve_memory);
  if (!velocity_after_pressure.has_value()) {
    return std::unexpected(ToTransferFailure(velocity_after_pressure.error()));
  }
  scene->velocity_after_pressure = std::move(*velocity_after_pressure);
  if (auto written = WriteFaceArray(inputs.velocity_after_pressure, scene->velocity_after_pressure);
      !written.has_value()) {
    return std::unexpected(written.error());
  }
  if (snapshot_case.has_solve) {
    auto was_solved = grid::BuildFaceValues<std::uint8_t>(staggered_grid, *scene->solve_memory);
    if (!was_solved.has_value()) {
      return std::unexpected(ToTransferFailure(was_solved.error()));
    }
    scene->was_solved = std::move(*was_solved);
    if (auto written = WriteFaceArray(inputs.was_solved, scene->was_solved); !written.has_value()) {
      return std::unexpected(written.error());
    }
  }
  return scene;
}

std::expected<void, TransferFailure> ApplySaveGridBeforeForcesToScene(SnapshotScene& scene) {
  const SaveGridInputs inputs = {
      .grid = scene.test_grid->grid,
      .blocks = scene.blocks,
      .material_is_counted = scene.material_is_counted,
      .grid_from_particles = scene.scene_arrays.grid_from_particles,
      .solids = scene.scene_arrays.solids_at_start,
  };
  return SaveGridBeforeForces(inputs, scene.scene_arrays.before_forces, scene.scene_arrays.transfer_buffers);
}

std::expected<void, TransferFailure> ApplySaveGridAfterPressureToScene(SnapshotScene& scene) {
  const SaveGridInputs inputs = {
      .grid = scene.test_grid->grid,
      .blocks = scene.blocks,
      .material_is_counted = scene.material_is_counted,
      .grid_from_particles = scene.scene_arrays.grid_from_particles,
      .solids = scene.scene_arrays.solids_at_end,
  };
  return SaveGridAfterPressure(
      inputs,
      scene.velocity_after_pressure,
      scene.has_solve ? &scene.was_solved : nullptr,
      scene.scene_arrays.after_pressure,
      scene.scene_arrays.transfer_buffers
  );
}

}  // namespace fluidity::transfer
