#include "fluidity/transfer/testing/fill_sources_reference.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "fluidity/base/axis.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/transfer/testing/transfer_scenes.h"

namespace fluidity::transfer {
namespace {

constexpr double kPositionTolerance = 1e-9;  // m. Face centres are within rounding of their plane.
constexpr contact::PlateSide kSideA = {.plate_id = kPlateId, .side = contact::SolidSide::kAgainstNormal};
constexpr contact::PlateSide kSideB = {.plate_id = kPlateId, .side = contact::SolidSide::kAlongNormal};

std::size_t ComputeFacePlaceCount(const grid::GridTables& tables) {
  return std::size_t{tables.block_count} * grid::kFacePlacesPerBlock;
}

// Every place holds a source on side A, outside the solids.
SnapshotFacts BuildFactsOfSideA(const grid::GridTables& tables) {
  const std::size_t face_place_count = ComputeFacePlaceCount(tables);
  SnapshotFacts facts;
  facts.is_source.assign(face_place_count, 1);
  facts.outside_solid.assign(face_place_count, 1);
  facts.side.assign(face_place_count, kSideA);
  return facts;
}

// Calls `apply` with the place and the centre of every face piece of the grid.
void ApplyToEachFacePiece(const grid::GridTables& tables, const std::function<void(std::size_t, Vec3, Axis)>& apply) {
  for (std::size_t place = 0; place < ComputeFacePlaceCount(tables); ++place) {
    if (tables.face_piece_kinds[place] == grid::FacePieceKind::kNotAPiece) {
      continue;
    }
    const grid::FacePlaceIndex face = {.value = static_cast<std::uint32_t>(place)};
    apply(place, grid::ComputeFacePosition(tables, face), grid::ToAxis(face));
  }
}

// The face piece of `axis` whose centre is at `position`, found by a scan of the grid.
std::optional<grid::FacePlaceIndex> FindFaceAt(const grid::GridTables& tables, Axis axis, Vec3 position) {
  std::optional<grid::FacePlaceIndex> found;
  ApplyToEachFacePiece(tables, [&](std::size_t place, Vec3 centre, Axis place_axis) {
    const bool is_here = place_axis == axis && std::abs(centre.x - position.x) < kPositionTolerance
        && std::abs(centre.y - position.y) < kPositionTolerance && std::abs(centre.z - position.z) < kPositionTolerance;
    if (is_here) {
      found = grid::FacePlaceIndex{.value = static_cast<std::uint32_t>(place)};
    }
  });
  return found;
}

// The face centres, by hand: every combination of these coordinates, read in widths of the filled face's cell.
struct HandLattice {
  std::vector<double> xs;
  std::vector<double> ys;
  std::vector<double> zs;
};

// The expected sources of the X face centred at `start`, listed by hand as lattices of centres, sorted by place. An
// offset is rounded to the eighth of a width, which every offset of these grids is.
std::vector<SourceFace> BuildHandSources(
    const grid::GridTables& tables,
    Vec3 start,
    double filled_cell_width,
    const std::vector<HandLattice>& lattices
) {
  // Every X face piece once, so that finding the faces of a lattice does not scan the grid again for each.
  struct XFace {
    std::uint32_t place;
    Vec3 centre;
  };
  std::vector<XFace> x_faces;
  ApplyToEachFacePiece(tables, [&](std::size_t place, Vec3 centre, Axis axis) {
    if (axis == Axis::kX) {
      x_faces.push_back({.place = static_cast<std::uint32_t>(place), .centre = centre});
    }
  });
  const auto to_offset = [&](double coordinate, double start_coordinate) {
    return std::round((coordinate - start_coordinate) / filled_cell_width * 8.0) / 8.0;
  };
  std::vector<SourceFace> sources;
  for (const HandLattice& lattice : lattices) {
    for (const double centre_x : lattice.xs) {
      for (const double centre_y : lattice.ys) {
        for (const double centre_z : lattice.zs) {
          const auto face = std::ranges::find_if(x_faces, [&](const XFace& x_face) {
            return std::abs(x_face.centre.x - centre_x) < kPositionTolerance
                && std::abs(x_face.centre.y - centre_y) < kPositionTolerance
                && std::abs(x_face.centre.z - centre_z) < kPositionTolerance;
          });
          EXPECT_TRUE(face != x_faces.end()) << "no X face at " << centre_x << ", " << centre_y << ", " << centre_z;
          if (face == x_faces.end()) {
            continue;
          }
          sources.push_back({
              .face = {.value = face->place},
              .offset_in_cell_widths = {
                  .x = to_offset(centre_x, start.x),
                  .y = to_offset(centre_y, start.y),
                  .z = to_offset(centre_z, start.z),
              },
          });
        }
      }
    }
  }
  std::ranges::sort(sources, [](const SourceFace& first, const SourceFace& second) {
    return first.face.value < second.face.value;
  });
  return sources;
}

// The coordinates first + step k for k = 0..count - 1.
std::vector<double> BuildCoordinates(double first, double step, int count) {
  std::vector<double> coordinates;
  for (int entry = 0; entry < count; ++entry) {
    coordinates.push_back(first + (step * entry));
  }
  return coordinates;
}

// The uniform grid and the X face at {0.6, 0.65, 0.65} m, in the middle of the cells 3..8.
struct UniformCase {
  grid::TestGrid test_grid;
  grid::GridTables tables;
  grid::FacePlaceIndex face;
};

UniformCase BuildUniformCase() {
  auto uniform = BuildUniformGrid(RunOn::kCpu);
  EXPECT_TRUE(uniform.has_value());
  const grid::GridTables tables = uniform->grid.tables(RunOn::kCpu);
  const std::optional<grid::FacePlaceIndex> face = FindFaceAt(tables, Axis::kX, {.x = 0.6, .y = 0.65, .z = 0.65});
  EXPECT_TRUE(face.has_value());
  return {.test_grid = std::move(*uniform), .tables = tables, .face = face.value_or(grid::FacePlaceIndex{})};
}

// The size-step grid and the X faces the tests fill: the size level 1 piece at the step and the size level 0 piece
// beside it.
struct StepCase {
  grid::TestGrid test_grid;
  grid::GridTables tables;
  grid::FacePlaceIndex face_at_step;
  grid::FacePlaceIndex big_face_beside_step;
};

StepCase BuildStepCase() {
  auto size_step = BuildSizeStepGrid(RunOn::kCpu);
  EXPECT_TRUE(size_step.has_value());
  const grid::GridTables tables = size_step->grid.tables(RunOn::kCpu);
  const auto at_step = FindFaceAt(tables, Axis::kX, {.x = 0.8, .y = 0.35, .z = 0.35});
  const auto big_beside = FindFaceAt(tables, Axis::kX, {.x = 0.6, .y = 0.3, .z = 0.3});
  EXPECT_TRUE(at_step.has_value());
  EXPECT_TRUE(big_beside.has_value());
  return {
      .test_grid = std::move(*size_step),
      .tables = tables,
      .face_at_step = at_step.value_or(grid::FacePlaceIndex{}),
      .big_face_beside_step = big_beside.value_or(grid::FacePlaceIndex{}),
  };
}

// The X face centres of the uniform grid within `half_count` cell widths of the centre on each axis: 2 half_count + 1
// planes and as many centres across.
HandLattice BuildUniformLattice(double centre_x, double centre_y, double centre_z, int half_count) {
  const double width = 0.1;
  const int count = (2 * half_count) + 1;
  return {
      .xs = BuildCoordinates(centre_x - (half_count * width), width, count),
      .ys = BuildCoordinates(centre_y - (half_count * width), width, count),
      .zs = BuildCoordinates(centre_z - (half_count * width), width, count),
  };
}

TEST(BuildFillSourcesReference, UniformGridRadius2_Gives27AndTheExactPlanesAreOut) {
  const UniformCase uniform = BuildUniformCase();
  const SnapshotFacts facts = BuildFactsOfSideA(uniform.tables);
  const std::vector<SourceFace> sources = BuildFillSourcesReference(uniform.tables, facts, uniform.face, kSideA, 2.0);
  // Planes 0.5, 0.6, 0.7: the planes 0.4 and 0.8 are exactly 0.2 m away, and so are the y and z centres 0.45 and 0.85.
  const std::vector<SourceFace> expected = BuildHandSources(
      uniform.tables,
      {.x = 0.6, .y = 0.65, .z = 0.65},
      0.1,
      {BuildUniformLattice(0.6, 0.65, 0.65, 1)}
  );
  ASSERT_EQ(expected.size(), 27U);
  EXPECT_EQ(sources.size(), 27U);
  EXPECT_EQ(FindFirstFillSourcesDifference(expected, sources), "");
}

TEST(BuildFillSourcesReference, UniformGridRadius3And4_Give125And343) {
  const UniformCase uniform = BuildUniformCase();
  const SnapshotFacts facts = BuildFactsOfSideA(uniform.tables);
  const Vec3 start = {.x = 0.6, .y = 0.65, .z = 0.65};
  const std::vector<SourceFace> radius_3 = BuildFillSourcesReference(uniform.tables, facts, uniform.face, kSideA, 3.0);
  const std::vector<SourceFace> radius_4 = BuildFillSourcesReference(uniform.tables, facts, uniform.face, kSideA, 4.0);
  const std::vector<SourceFace> expected_3 =
      BuildHandSources(uniform.tables, start, 0.1, {BuildUniformLattice(0.6, 0.65, 0.65, 2)});
  const std::vector<SourceFace> expected_4 =
      BuildHandSources(uniform.tables, start, 0.1, {BuildUniformLattice(0.6, 0.65, 0.65, 3)});
  EXPECT_EQ(expected_3.size(), 125U);
  EXPECT_EQ(expected_4.size(), 343U);
  EXPECT_EQ(FindFirstFillSourcesDifference(expected_3, radius_3), "");
  EXPECT_EQ(FindFirstFillSourcesDifference(expected_4, radius_4), "");
}

TEST(BuildFillSourcesReference, OneSideBFaceRemoved_Gives26) {
  const UniformCase uniform = BuildUniformCase();
  SnapshotFacts facts = BuildFactsOfSideA(uniform.tables);
  const auto removed = FindFaceAt(uniform.tables, Axis::kX, {.x = 0.5, .y = 0.75, .z = 0.55});
  ASSERT_TRUE(removed.has_value());
  facts.side[removed->value] = kSideB;
  const std::vector<SourceFace> sources = BuildFillSourcesReference(uniform.tables, facts, uniform.face, kSideA, 2.0);
  std::vector<SourceFace> expected = BuildHandSources(
      uniform.tables,
      {.x = 0.6, .y = 0.65, .z = 0.65},
      0.1,
      {BuildUniformLattice(0.6, 0.65, 0.65, 1)}
  );
  std::erase_if(expected, [&](const SourceFace& source) {
    return source.face.value == removed->value;
  });
  EXPECT_EQ(sources.size(), 26U);
  EXPECT_EQ(FindFirstFillSourcesDifference(expected, sources), "");
  // The same face read for side B finds that one face alone.
  const std::vector<SourceFace> for_side_b =
      BuildFillSourcesReference(uniform.tables, facts, uniform.face, kSideB, 2.0);
  ASSERT_EQ(for_side_b.size(), 1U);
  EXPECT_EQ(for_side_b[0].face.value, removed->value);
}

TEST(BuildFillSourcesReference, InsideASolidOrNotASource_IsLeftOut) {
  const UniformCase uniform = BuildUniformCase();
  SnapshotFacts facts = BuildFactsOfSideA(uniform.tables);
  const auto inside = FindFaceAt(uniform.tables, Axis::kX, {.x = 0.6, .y = 0.65, .z = 0.65});
  const auto not_a_source = FindFaceAt(uniform.tables, Axis::kX, {.x = 0.7, .y = 0.65, .z = 0.65});
  ASSERT_TRUE(inside.has_value());
  ASSERT_TRUE(not_a_source.has_value());
  facts.outside_solid[inside->value] = 0;
  facts.is_source[not_a_source->value] = 0;
  const std::vector<SourceFace> sources = BuildFillSourcesReference(uniform.tables, facts, uniform.face, kSideA, 2.0);
  EXPECT_EQ(sources.size(), 25U);
  const auto has_face = [&](grid::FacePlaceIndex face) {
    return std::ranges::any_of(sources, [&](const SourceFace& source) {
      return source.face.value == face.value;
    });
  };
  EXPECT_FALSE(has_face(*inside));
  EXPECT_FALSE(has_face(*not_a_source));
}

TEST(BuildFillSourcesReference, OnlyTheAxisOfTheFilledFace_AndBadInputGivesNone) {
  const UniformCase uniform = BuildUniformCase();
  const SnapshotFacts facts = BuildFactsOfSideA(uniform.tables);
  for (const SourceFace& source : BuildFillSourcesReference(uniform.tables, facts, uniform.face, kSideA, 2.0)) {
    EXPECT_EQ(grid::ToAxis(source.face), Axis::kX);
  }
  const grid::FacePlaceIndex beyond = {.value = static_cast<std::uint32_t>(ComputeFacePlaceCount(uniform.tables))};
  EXPECT_TRUE(BuildFillSourcesReference(uniform.tables, facts, beyond, kSideA, 2.0).empty());
  SnapshotFacts short_facts = facts;
  short_facts.side.pop_back();
  EXPECT_TRUE(BuildFillSourcesReference(uniform.tables, short_facts, uniform.face, kSideA, 2.0).empty());
}

TEST(BuildFillSourcesReference, SizeStepGridFaceAtTheStep_UsesBothSizeLevels) {
  const StepCase step = BuildStepCase();
  const SnapshotFacts facts = BuildFactsOfSideA(step.tables);
  const Vec3 start = {.x = 0.8, .y = 0.35, .z = 0.35};
  // Radius 3 of 0.1 m is 0.3 m. Size level 1 (pieces 0.1 m): x 0.8, 0.9, 1.0 (1.1 is 0.3 m away); y and z 0.15 ... 0.55
  // (0.05 and 0.65 are 0.3 m away): 3 x 5 x 5 = 75. Size level 0 (pieces 0.2 m): the plane 0.6 only (0.4 is 0.4 m
  // away, and the plane 0.8 holds size level 1 pieces); y and z 0.1, 0.3, 0.5 (0.7 is 0.35 m away): 9.
  const std::vector<SourceFace> expected_radius_3 = BuildHandSources(
      step.tables,
      start,
      0.1,
      {
          {.xs = {0.8, 0.9, 1.0}, .ys = BuildCoordinates(0.15, 0.1, 5), .zs = BuildCoordinates(0.15, 0.1, 5)},
          {.xs = {0.6}, .ys = {0.1, 0.3, 0.5}, .zs = {0.1, 0.3, 0.5}},
      }
  );
  EXPECT_EQ(expected_radius_3.size(), 84U);
  const std::vector<SourceFace> radius_3 =
      BuildFillSourcesReference(step.tables, facts, step.face_at_step, kSideA, 3.0);
  EXPECT_EQ(FindFirstFillSourcesDifference(expected_radius_3, radius_3), "");
  // Radius 2 of 0.1 m is 0.2 m: size level 1 x 0.8, 0.9; y and z 0.25, 0.35, 0.45; no size level 0 face (0.6 is 0.2 m
  // away, exactly).
  const std::vector<SourceFace> expected_radius_2 = BuildHandSources(
      step.tables,
      start,
      0.1,
      {{.xs = {0.8, 0.9}, .ys = {0.25, 0.35, 0.45}, .zs = {0.25, 0.35, 0.45}}}
  );
  EXPECT_EQ(expected_radius_2.size(), 18U);
  const std::vector<SourceFace> radius_2 =
      BuildFillSourcesReference(step.tables, facts, step.face_at_step, kSideA, 2.0);
  EXPECT_EQ(FindFirstFillSourcesDifference(expected_radius_2, radius_2), "");
}

TEST(BuildFillSourcesReference, SizeStepGridBigFaceBesideTheStep_CountsWidthsOfItsOwnCell) {
  const StepCase step = BuildStepCase();
  const SnapshotFacts facts = BuildFactsOfSideA(step.tables);
  const Vec3 start = {.x = 0.6, .y = 0.3, .z = 0.3};
  // Radius 2 of 0.2 m is 0.4 m. Size level 0: planes 0.4, 0.6; y and z 0.1, 0.3, 0.5 (0.7 is 0.4 m away): 18. Size
  // size level 1: planes 0.8, 0.9 (1.0 is 0.4 m away); y and z 0.05 ... 0.65 (0.75 is 0.45 m away): 2 x 7 x 7 = 98.
  const std::vector<SourceFace> expected = BuildHandSources(
      step.tables,
      start,
      0.2,
      {
          {.xs = {0.4, 0.6}, .ys = {0.1, 0.3, 0.5}, .zs = {0.1, 0.3, 0.5}},
          {.xs = {0.8, 0.9}, .ys = BuildCoordinates(0.05, 0.1, 7), .zs = BuildCoordinates(0.05, 0.1, 7)},
      }
  );
  EXPECT_EQ(expected.size(), 116U);
  const std::vector<SourceFace> sources =
      BuildFillSourcesReference(step.tables, facts, step.big_face_beside_step, kSideA, 2.0);
  EXPECT_EQ(FindFirstFillSourcesDifference(expected, sources), "");
}

// Three wrong sets, each made by one wrong rule, and one list with a face left out: the checker names each fault.
TEST(FindFirstFillSourcesDifference, FiveWrongSets_EachIsNamed) {
  const UniformCase uniform = BuildUniformCase();
  SnapshotFacts facts = BuildFactsOfSideA(uniform.tables);
  ApplyToEachFacePiece(uniform.tables, [&](std::size_t place, Vec3 centre, Axis) {
    if (centre.x > 0.65) {
      facts.side[place] = kSideB;  // The faces from the plane 0.7 on belong to the other side.
    }
    if (std::abs(centre.x - 0.5) < kPositionTolerance) {
      facts.is_source[place] = 0;  // The faces of the plane 0.5 have too few particles.
    }
  });
  const std::vector<SourceFace> expected = BuildFillSourcesReference(uniform.tables, facts, uniform.face, kSideA, 2.0);
  ASSERT_EQ(expected.size(), 9U);  // Only the plane 0.6 remains.

  // Inclusive radius: the faces exactly 0.2 m away come in. The first one in place order is named as extra.
  const std::vector<SourceFace> inclusive =
      BuildFillSourcesReference(uniform.tables, facts, uniform.face, kSideA, 2.0 + 1e-9);
  EXPECT_GT(inclusive.size(), expected.size());
  EXPECT_EQ(FindFirstFillSourcesDifference(expected, inclusive).substr(0, 10), "extra face");

  // Different-side faces kept.
  SnapshotFacts one_side = facts;
  one_side.side.assign(one_side.side.size(), kSideA);
  const std::vector<SourceFace> with_other_side =
      BuildFillSourcesReference(uniform.tables, one_side, uniform.face, kSideA, 2.0);
  EXPECT_GT(with_other_side.size(), expected.size());
  EXPECT_EQ(FindFirstFillSourcesDifference(expected, with_other_side).substr(0, 10), "extra face");

  // A face with too few particles kept (is_source ignored).
  SnapshotFacts all_sources = facts;
  all_sources.is_source.assign(all_sources.is_source.size(), 1);
  const std::vector<SourceFace> with_too_few =
      BuildFillSourcesReference(uniform.tables, all_sources, uniform.face, kSideA, 2.0);
  EXPECT_GT(with_too_few.size(), expected.size());
  EXPECT_EQ(FindFirstFillSourcesDifference(expected, with_too_few).substr(0, 10), "extra face");

  // A face left out: the lists differ by a missing face, named with its place.
  std::vector<SourceFace> one_short = expected;
  const std::uint32_t left_out = one_short[4].face.value;
  one_short.erase(one_short.begin() + 4);
  const std::string missing = FindFirstFillSourcesDifference(expected, one_short);
  EXPECT_EQ(missing.substr(0, 12), "missing face");
  EXPECT_NE(missing.find(std::to_string(left_out)), std::string::npos);
}

TEST(FindFirstFillSourcesDifference, SizeStepSameSizeOnlySet_IsMissingFaces) {
  const StepCase step = BuildStepCase();
  const SnapshotFacts facts = BuildFactsOfSideA(step.tables);
  const std::vector<SourceFace> expected =
      BuildFillSourcesReference(step.tables, facts, step.face_at_step, kSideA, 3.0);
  ASSERT_EQ(expected.size(), 84U);
  const auto start_size_level = grid::ToSizeLevel(step.tables, grid::ToCellBlockIndex(step.face_at_step));
  std::vector<SourceFace> same_size_only;
  std::vector<SourceFace> start_block_only;
  for (const SourceFace& source : expected) {
    const grid::CellBlockIndex block = grid::ToCellBlockIndex(source.face);
    if (grid::ToSizeLevel(step.tables, block) == start_size_level) {
      same_size_only.push_back(source);
    }
    if (block.value == grid::ToCellBlockIndex(step.face_at_step).value) {
      start_block_only.push_back(source);
    }
  }
  EXPECT_EQ(same_size_only.size(), 75U);
  EXPECT_LT(start_block_only.size(), same_size_only.size());
  EXPECT_EQ(FindFirstFillSourcesDifference(expected, same_size_only).substr(0, 12), "missing face");
  EXPECT_EQ(FindFirstFillSourcesDifference(expected, start_block_only).substr(0, 12), "missing face");
}

TEST(FindFirstFillSourcesDifference, ChangedOffsetOrOrder_IsNamed) {
  const SourceFace first = {.face = {.value = 3}, .offset_in_cell_widths = {.x = 1.0, .y = 0.0, .z = 0.0}};
  const SourceFace second = {.face = {.value = 9}, .offset_in_cell_widths = {.x = 0.0, .y = 1.0, .z = 0.0}};
  const std::vector<SourceFace> expected = {first, second};
  EXPECT_EQ(FindFirstFillSourcesDifference(expected, expected), "");
  std::vector<SourceFace> moved = expected;
  moved[1].offset_in_cell_widths.y = 1.25;
  EXPECT_EQ(FindFirstFillSourcesDifference(expected, moved).substr(0, 14), "offset differs");
  const std::vector<SourceFace> swapped = {second, first};
  EXPECT_NE(FindFirstFillSourcesDifference(expected, swapped).find("out of order"), std::string::npos);
}

TEST(FindNearestSourceReference, TiesGoToTheLowerFace_FilledFaceIsSkipped) {
  const std::vector<SourceFace> sources = {
      {.face = {.value = 4}, .offset_in_cell_widths = {.x = 0.0, .y = 0.0, .z = 0.0}},
      {.face = {.value = 7}, .offset_in_cell_widths = {.x = 1.0, .y = 0.0, .z = 0.0}},
      {.face = {.value = 8}, .offset_in_cell_widths = {.x = 0.0, .y = 1.0, .z = 0.0}},
      {.face = {.value = 9}, .offset_in_cell_widths = {.x = 0.0, .y = 0.0, .z = -1.0}},
      {.face = {.value = 11}, .offset_in_cell_widths = {.x = 1.5, .y = 0.0, .z = 0.0}},
  };
  // Face 4 is the filled face itself at offset 0, so it is skipped; 7, 8 and 9 tie at 1 and 7 is the lowest.
  const std::optional<SourceFace> nearest = FindNearestSourceReference(sources, {.value = 4});
  ASSERT_TRUE(nearest.has_value());
  EXPECT_EQ(nearest->face.value, 7U);
  // Listed in the other order, the same answer.
  std::vector<SourceFace> reversed = sources;
  std::ranges::reverse(reversed);
  EXPECT_EQ(FindNearestSourceReference(reversed, {.value = 4})->face.value, 7U);
  // Another filled face: face 4 at offset 0 is the nearest.
  EXPECT_EQ(FindNearestSourceReference(sources, {.value = 100})->face.value, 4U);
  EXPECT_FALSE(FindNearestSourceReference({}, {.value = 4}).has_value());
}

}  // namespace
}  // namespace fluidity::transfer
