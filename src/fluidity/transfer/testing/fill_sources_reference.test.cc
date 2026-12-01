#include "fluidity/transfer/testing/fill_sources_reference.h"

#include <gtest/gtest-spi.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <iterator>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "fluidity/base/axis.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/face_search.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/transfer/testing/transfer_scenes.h"

namespace fluidity::transfer {
namespace {

// The reference accepts the radii the face search accepts: a change of one limit must change the other.
static_assert(kMaxFillSourcesRadius == grid::kMaxFaceSearchRadius);

constexpr double kSmallCellWidth = 0.1;  // m. The cell width of the uniform grid and of the small cells of the step.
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

// An X face piece: its place and its centre.
struct XFace {
  std::uint32_t place;
  Vec3 centre;
};

// Every X face piece of the grid once, so that finding the faces of a lattice does not scan the grid again for each.
std::vector<XFace> BuildXFaces(const grid::GridTables& tables) {
  std::vector<XFace> x_faces;
  ApplyToEachFacePiece(tables, [&](std::size_t place, Vec3 centre, Axis axis) {
    if (axis == Axis::kX) {
      x_faces.push_back({.place = static_cast<std::uint32_t>(place), .centre = centre});
    }
  });
  return x_faces;
}

// The place of the X face centred at `centre`, or empty after a failure is added to the running test.
std::optional<std::uint32_t> FindXFacePlace(const std::vector<XFace>& x_faces, Vec3 centre) {
  const auto face = std::ranges::find_if(x_faces, [&](const XFace& x_face) {
    return std::abs(x_face.centre.x - centre.x) < kPositionTolerance
        && std::abs(x_face.centre.y - centre.y) < kPositionTolerance
        && std::abs(x_face.centre.z - centre.z) < kPositionTolerance;
  });
  if (face == x_faces.end()) {
    ADD_FAILURE() << "no X face at " << centre.x << ", " << centre.y << ", " << centre.z;
    return std::nullopt;
  }
  return face->place;
}

// The expected sources of the X face centred at `start`, listed by hand as lattices of centres, sorted by place. An
// offset is rounded to the eighth of a width, which every offset of these grids is.
std::vector<SourceFace> BuildHandSources(
    const grid::GridTables& tables,
    Vec3 start,
    double filled_cell_width,
    const std::vector<HandLattice>& lattices
) {
  const std::vector<XFace> x_faces = BuildXFaces(tables);
  const auto to_offset = [&](double coordinate, double start_coordinate) {
    return std::round((coordinate - start_coordinate) / filled_cell_width * 8.0) / 8.0;
  };
  std::vector<SourceFace> sources;
  for (const HandLattice& lattice : lattices) {
    for (const double centre_x : lattice.xs) {
      for (const double centre_y : lattice.ys) {
        for (const double centre_z : lattice.zs) {
          const std::optional<std::uint32_t> place =
              FindXFacePlace(x_faces, {.x = centre_x, .y = centre_y, .z = centre_z});
          if (!place.has_value()) {
            continue;
          }
          sources.push_back({
              .face = {.value = *place},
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

// The coordinates first + 0.1 k for k = 0..count - 1, in metres: the cell width of the small cells of the grids.
std::vector<double> BuildCoordinates(double first, int count) {
  std::vector<double> coordinates;
  coordinates.reserve(static_cast<std::size_t>(count));
  for (int entry = 0; entry < count; ++entry) {
    coordinates.push_back(first + (kSmallCellWidth * entry));
  }
  return coordinates;
}

// The uniform grid and the X face at {0.6, 0.65, 0.65} m, in the middle of the cells 3..8.
struct UniformCase {
  grid::TestGrid test_grid;
  grid::GridTables tables;
  grid::FacePlaceIndex face;
};

// Empty, after a failure is added to the running test, when the grid or the face cannot be found.
std::optional<UniformCase> BuildUniformCase() {
  auto uniform = BuildUniformGrid(RunOn::kCpu);
  if (!uniform.has_value()) {
    ADD_FAILURE() << "the uniform grid was not built";
    return std::nullopt;
  }
  const grid::GridTables tables = uniform->grid.tables(RunOn::kCpu);
  const std::optional<grid::FacePlaceIndex> face = FindFaceAt(tables, Axis::kX, {.x = 0.6, .y = 0.65, .z = 0.65});
  if (!face.has_value()) {
    ADD_FAILURE() << "no X face at {0.6, 0.65, 0.65}";
    return std::nullopt;
  }
  return UniformCase{.test_grid = std::move(*uniform), .tables = tables, .face = *face};
}

// The size-step grid and the X faces the tests fill: the size level 1 piece at the step and the size level 0 piece
// beside it.
struct StepCase {
  grid::TestGrid test_grid;
  grid::GridTables tables;
  grid::FacePlaceIndex face_at_step;
  grid::FacePlaceIndex big_face_beside_step;
};

// Empty, after a failure is added to the running test, when the grid or a face cannot be found.
std::optional<StepCase> BuildStepCase() {
  auto size_step = BuildSizeStepGrid(RunOn::kCpu);
  if (!size_step.has_value()) {
    ADD_FAILURE() << "the size-step grid was not built";
    return std::nullopt;
  }
  const grid::GridTables tables = size_step->grid.tables(RunOn::kCpu);
  const auto at_step = FindFaceAt(tables, Axis::kX, {.x = 0.8, .y = 0.35, .z = 0.35});
  const auto big_beside = FindFaceAt(tables, Axis::kX, {.x = 0.6, .y = 0.3, .z = 0.3});
  if (!at_step.has_value() || !big_beside.has_value()) {
    ADD_FAILURE() << "the size-step grid lacks the X face at the step or the one beside it";
    return std::nullopt;
  }
  return StepCase{
      .test_grid = std::move(*size_step),
      .tables = tables,
      .face_at_step = *at_step,
      .big_face_beside_step = *big_beside,
  };
}

// The X face centres of the uniform grid within `half_count` cell widths of the centre on each axis: 2 half_count + 1
// planes and as many centres across.
HandLattice BuildUniformLattice(double centre_x, double centre_y, double centre_z, int half_count) {
  const double width = 0.1;
  const int count = (2 * half_count) + 1;
  return {
      .xs = BuildCoordinates(centre_x - (half_count * width), count),
      .ys = BuildCoordinates(centre_y - (half_count * width), count),
      .zs = BuildCoordinates(centre_z - (half_count * width), count),
  };
}

TEST(BuildFillSourcesReference, UniformGridRadius2_Gives27AndTheExactPlanesAreOut) {
  const std::optional<UniformCase> uniform_case = BuildUniformCase();
  ASSERT_TRUE(uniform_case.has_value());
  const UniformCase& uniform = *uniform_case;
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
  EXPECT_EQ(FindFirstFillSourcesDifference(expected, sources, FillSourcesExpectation::kHasSources), "");
}

TEST(BuildFillSourcesReference, UniformGridRadius3And4_Give125And343) {
  const std::optional<UniformCase> uniform_case = BuildUniformCase();
  ASSERT_TRUE(uniform_case.has_value());
  const UniformCase& uniform = *uniform_case;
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
  EXPECT_EQ(FindFirstFillSourcesDifference(expected_3, radius_3, FillSourcesExpectation::kHasSources), "");
  EXPECT_EQ(FindFirstFillSourcesDifference(expected_4, radius_4, FillSourcesExpectation::kHasSources), "");
}

TEST(BuildFillSourcesReference, OneSideBFaceRemoved_Gives26) {
  const std::optional<UniformCase> uniform_case = BuildUniformCase();
  ASSERT_TRUE(uniform_case.has_value());
  const UniformCase& uniform = *uniform_case;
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
  EXPECT_EQ(FindFirstFillSourcesDifference(expected, sources, FillSourcesExpectation::kHasSources), "");
  // The same face read for side B finds that one face alone.
  const std::vector<SourceFace> for_side_b =
      BuildFillSourcesReference(uniform.tables, facts, uniform.face, kSideB, 2.0);
  ASSERT_EQ(for_side_b.size(), 1U);
  EXPECT_EQ(for_side_b[0].face.value, removed->value);
}

TEST(BuildFillSourcesReference, InsideASolidOrNotASource_IsLeftOut) {
  const std::optional<UniformCase> uniform_case = BuildUniformCase();
  ASSERT_TRUE(uniform_case.has_value());
  const UniformCase& uniform = *uniform_case;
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

TEST(BuildFillSourcesReference, OnlyTheAxisOfTheFilledFace) {
  const std::optional<UniformCase> uniform_case = BuildUniformCase();
  ASSERT_TRUE(uniform_case.has_value());
  const UniformCase& uniform = *uniform_case;
  const SnapshotFacts facts = BuildFactsOfSideA(uniform.tables);
  for (const SourceFace& source : BuildFillSourcesReference(uniform.tables, facts, uniform.face, kSideA, 2.0)) {
    EXPECT_EQ(grid::ToAxis(source.face), Axis::kX);
  }
}

TEST(BuildFillSourcesReference, BadInput_FailsTheTest_GivesNone) {
  const std::optional<UniformCase> uniform_case = BuildUniformCase();
  ASSERT_TRUE(uniform_case.has_value());
  const UniformCase& uniform = *uniform_case;
  const SnapshotFacts facts = BuildFactsOfSideA(uniform.tables);
  const grid::FacePlaceIndex beyond = {.value = static_cast<std::uint32_t>(ComputeFacePlaceCount(uniform.tables))};
  std::vector<SourceFace> sources;
  EXPECT_NONFATAL_FAILURE(
      sources = BuildFillSourcesReference(uniform.tables, facts, beyond, kSideA, 2.0),
      "is not a face piece"
  );
  EXPECT_TRUE(sources.empty());
  SnapshotFacts short_facts = facts;
  short_facts.side.pop_back();
  EXPECT_NONFATAL_FAILURE(
      sources = BuildFillSourcesReference(uniform.tables, short_facts, uniform.face, kSideA, 2.0),
      "not as long as"
  );
  EXPECT_TRUE(sources.empty());
  EXPECT_NONFATAL_FAILURE(
      sources = BuildFillSourcesReference(uniform.tables, facts, uniform.face, kSideA, 5.0),
      "is not in (0, 4]"
  );
  EXPECT_TRUE(sources.empty());
  EXPECT_NONFATAL_FAILURE(
      sources = BuildFillSourcesReference(uniform.tables, facts, uniform.face, kSideA, 0.0),
      "is not in (0, 4]"
  );
  EXPECT_TRUE(sources.empty());
  EXPECT_NONFATAL_FAILURE(
      sources = BuildFillSourcesReference(uniform.tables, facts, uniform.face, kSideA, std::nan("")),
      "is not in (0, 4]"
  );
  EXPECT_TRUE(sources.empty());
}

TEST(BuildFillSourcesReference, SizeStepGridFaceAtTheStep_UsesBothSizeLevels) {
  const std::optional<StepCase> step_case = BuildStepCase();
  ASSERT_TRUE(step_case.has_value());
  const StepCase& step = *step_case;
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
          {.xs = {0.8, 0.9, 1.0}, .ys = BuildCoordinates(0.15, 5), .zs = BuildCoordinates(0.15, 5)},
          {.xs = {0.6}, .ys = {0.1, 0.3, 0.5}, .zs = {0.1, 0.3, 0.5}},
      }
  );
  EXPECT_EQ(expected_radius_3.size(), 84U);
  const std::vector<SourceFace> radius_3 =
      BuildFillSourcesReference(step.tables, facts, step.face_at_step, kSideA, 3.0);
  EXPECT_EQ(FindFirstFillSourcesDifference(expected_radius_3, radius_3, FillSourcesExpectation::kHasSources), "");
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
  EXPECT_EQ(FindFirstFillSourcesDifference(expected_radius_2, radius_2, FillSourcesExpectation::kHasSources), "");
}

TEST(BuildFillSourcesReference, SizeStepGridBigFaceBesideTheStep_CountsWidthsOfItsOwnCell) {
  const std::optional<StepCase> step_case = BuildStepCase();
  ASSERT_TRUE(step_case.has_value());
  const StepCase& step = *step_case;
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
          {.xs = {0.8, 0.9}, .ys = BuildCoordinates(0.05, 7), .zs = BuildCoordinates(0.05, 7)},
      }
  );
  EXPECT_EQ(expected.size(), 116U);
  const std::vector<SourceFace> sources =
      BuildFillSourcesReference(step.tables, facts, step.big_face_beside_step, kSideA, 2.0);
  EXPECT_EQ(FindFirstFillSourcesDifference(expected, sources, FillSourcesExpectation::kHasSources), "");
}

// The uniform grid with the faces from the plane 0.7 on on side B and the faces of the plane 0.5 not sources, and the
// right set for the face at {0.6, 0.65, 0.65}: the nine faces of the plane 0.6.
struct ReducedCase {
  UniformCase uniform;
  SnapshotFacts facts;
  std::vector<SourceFace> expected;
};

std::optional<ReducedCase> BuildReducedCase() {
  std::optional<UniformCase> uniform = BuildUniformCase();
  if (!uniform.has_value()) {
    return std::nullopt;
  }
  SnapshotFacts facts = BuildFactsOfSideA(uniform->tables);
  ApplyToEachFacePiece(uniform->tables, [&](std::size_t place, Vec3 centre, Axis) {
    if (centre.x > 0.65) {
      facts.side[place] = kSideB;  // The faces from the plane 0.7 on belong to the other side.
    }
    if (std::abs(centre.x - 0.5) < kPositionTolerance) {
      facts.is_source[place] = 0;  // The faces of the plane 0.5 have too few particles.
    }
  });
  std::vector<SourceFace> expected = BuildFillSourcesReference(uniform->tables, facts, uniform->face, kSideA, 2.0);
  if (expected.size() != 9U) {
    ADD_FAILURE() << "the reduced set has " << expected.size() << " faces, not the 9 of the plane 0.6";
    return std::nullopt;
  }
  return ReducedCase{.uniform = std::move(*uniform), .facts = std::move(facts), .expected = std::move(expected)};
}

// Inclusive radius: the faces exactly 0.2 m away come in. The first one in place order is named as extra.
TEST(FindFirstFillSourcesDifference, InclusiveRadius_NamesAnExtraFace) {
  const std::optional<ReducedCase> reduced = BuildReducedCase();
  ASSERT_TRUE(reduced.has_value());
  const std::vector<SourceFace> inclusive =
      BuildFillSourcesReference(reduced->uniform.tables, reduced->facts, reduced->uniform.face, kSideA, 2.0 + 1e-9);
  EXPECT_GT(inclusive.size(), reduced->expected.size());
  const std::string difference =
      FindFirstFillSourcesDifference(reduced->expected, inclusive, FillSourcesExpectation::kHasSources);
  EXPECT_EQ(difference.substr(0, 10), "extra face");
}

// Faces of the other side kept.
TEST(FindFirstFillSourcesDifference, OtherSideKept_NamesAnExtraFace) {
  const std::optional<ReducedCase> reduced = BuildReducedCase();
  ASSERT_TRUE(reduced.has_value());
  SnapshotFacts one_side = reduced->facts;
  one_side.side.assign(one_side.side.size(), kSideA);
  const std::vector<SourceFace> with_other_side =
      BuildFillSourcesReference(reduced->uniform.tables, one_side, reduced->uniform.face, kSideA, 2.0);
  EXPECT_GT(with_other_side.size(), reduced->expected.size());
  const std::string difference =
      FindFirstFillSourcesDifference(reduced->expected, with_other_side, FillSourcesExpectation::kHasSources);
  EXPECT_EQ(difference.substr(0, 10), "extra face");
}

// A face with too few particles kept (is_source ignored).
TEST(FindFirstFillSourcesDifference, TooFewParticlesKept_NamesAnExtraFace) {
  const std::optional<ReducedCase> reduced = BuildReducedCase();
  ASSERT_TRUE(reduced.has_value());
  SnapshotFacts all_sources = reduced->facts;
  all_sources.is_source.assign(all_sources.is_source.size(), 1);
  const std::vector<SourceFace> with_too_few =
      BuildFillSourcesReference(reduced->uniform.tables, all_sources, reduced->uniform.face, kSideA, 2.0);
  EXPECT_GT(with_too_few.size(), reduced->expected.size());
  const std::string difference =
      FindFirstFillSourcesDifference(reduced->expected, with_too_few, FillSourcesExpectation::kHasSources);
  EXPECT_EQ(difference.substr(0, 10), "extra face");
}

// A face left out: the lists differ by a missing face, named with its place.
TEST(FindFirstFillSourcesDifference, FaceLeftOut_NamesAMissingFace) {
  const std::optional<ReducedCase> reduced = BuildReducedCase();
  ASSERT_TRUE(reduced.has_value());
  std::vector<SourceFace> one_short = reduced->expected;
  const std::uint32_t left_out = one_short[4].face.value;
  one_short.erase(one_short.begin() + 4);
  const std::string missing =
      FindFirstFillSourcesDifference(reduced->expected, one_short, FillSourcesExpectation::kHasSources);
  EXPECT_EQ(missing.substr(0, 12), "missing face");
  EXPECT_NE(missing.find(std::to_string(left_out)), std::string::npos);
}

// The two wrong sets on the size-step grid that complete the five: only the faces of the same size level as the
// filled face, and only the faces of its own block.
TEST(FindFirstFillSourcesDifference, SizeStepSameSizeOnlySet_IsMissingFaces) {
  const std::optional<StepCase> step_case = BuildStepCase();
  ASSERT_TRUE(step_case.has_value());
  const StepCase& step = *step_case;
  const SnapshotFacts facts = BuildFactsOfSideA(step.tables);
  const std::vector<SourceFace> expected =
      BuildFillSourcesReference(step.tables, facts, step.face_at_step, kSideA, 3.0);
  ASSERT_EQ(expected.size(), 84U);
  const auto start_size_level = grid::ToSizeLevel(step.tables, grid::ToCellBlockIndex(step.face_at_step));
  const auto start_block = grid::ToCellBlockIndex(step.face_at_step);
  std::vector<SourceFace> same_size_only;
  std::vector<SourceFace> start_block_only;
  std::ranges::copy_if(expected, std::back_inserter(same_size_only), [&](const SourceFace& source) {
    return grid::ToSizeLevel(step.tables, grid::ToCellBlockIndex(source.face)) == start_size_level;
  });
  std::ranges::copy_if(expected, std::back_inserter(start_block_only), [&](const SourceFace& source) {
    return grid::ToCellBlockIndex(source.face).value == start_block.value;
  });
  EXPECT_EQ(same_size_only.size(), 75U);
  EXPECT_LT(start_block_only.size(), same_size_only.size());
  const std::string without_other_size_level =
      FindFirstFillSourcesDifference(expected, same_size_only, FillSourcesExpectation::kHasSources);
  const std::string without_other_blocks =
      FindFirstFillSourcesDifference(expected, start_block_only, FillSourcesExpectation::kHasSources);
  EXPECT_EQ(without_other_size_level.substr(0, 12), "missing face");
  EXPECT_EQ(without_other_blocks.substr(0, 12), "missing face");
}

TEST(FindFirstFillSourcesDifference, ChangedOffsetOrOrder_IsNamed) {
  const SourceFace first = {.face = {.value = 3}, .offset_in_cell_widths = {.x = 1.0, .y = 0.0, .z = 0.0}};
  const SourceFace second = {.face = {.value = 9}, .offset_in_cell_widths = {.x = 0.0, .y = 1.0, .z = 0.0}};
  const std::vector<SourceFace> expected = {first, second};
  EXPECT_EQ(FindFirstFillSourcesDifference(expected, expected, FillSourcesExpectation::kHasSources), "");
  std::vector<SourceFace> moved = expected;
  moved[1].offset_in_cell_widths.y = 1.25;
  EXPECT_EQ(
      FindFirstFillSourcesDifference(expected, moved, FillSourcesExpectation::kHasSources).substr(0, 14),
      "offset differs"
  );
  const std::vector<SourceFace> swapped = {second, first};
  EXPECT_NE(
      FindFirstFillSourcesDifference(expected, swapped, FillSourcesExpectation::kHasSources)
          .find("the actual list is out of order"),
      std::string::npos
  );
  // An expected list that is not ascending is named, not misread as missing or extra faces.
  EXPECT_NE(
      FindFirstFillSourcesDifference(swapped, expected, FillSourcesExpectation::kHasSources)
          .find("the expected list is out of order"),
      std::string::npos
  );
}

TEST(FindFirstFillSourcesDifference, OffsetsAreComparedWithinATolerance_FacesExactly) {
  const SourceFace first = {.face = {.value = 3}, .offset_in_cell_widths = {.x = 1.0, .y = 0.0, .z = 0.5}};
  const std::vector<SourceFace> expected = {first};
  // The stage builds offsets from differences of absolute positions: (0.7 - 0.6) / 0.1 is 0.9999999999999998.
  std::vector<SourceFace> near = expected;
  near[0].offset_in_cell_widths.x = 1.0 + 1e-13;
  EXPECT_EQ(FindFirstFillSourcesDifference(expected, near, FillSourcesExpectation::kHasSources), "");
  std::vector<SourceFace> far = expected;
  far[0].offset_in_cell_widths.z = 0.5 + 1e-11;
  const std::string difference = FindFirstFillSourcesDifference(expected, far, FillSourcesExpectation::kHasSources);
  EXPECT_EQ(difference.substr(0, 14), "offset differs");
  EXPECT_NE(difference.find("face 3"), std::string::npos);
  // Full precision: the two offsets do not print alike.
  EXPECT_NE(difference.find("0.50000000001"), std::string::npos);
  // A face at another place is never within a tolerance.
  std::vector<SourceFace> other_face = expected;
  other_face[0].face.value = 4;
  EXPECT_EQ(
      FindFirstFillSourcesDifference(expected, other_face, FillSourcesExpectation::kHasSources).substr(0, 7),
      "missing"
  );
}

TEST(FindFirstFillSourcesDifference, TwoEmptyLists_FailOnlyWhenTheCallerSaysThereAreSources) {
  const std::vector<SourceFace> none;
  EXPECT_NE(
      FindFirstFillSourcesDifference(none, none, FillSourcesExpectation::kHasSources).find("both lists are empty"),
      std::string::npos
  );
  EXPECT_EQ(FindFirstFillSourcesDifference(none, none, FillSourcesExpectation::kMayHaveNone), "");
}

TEST(FindNearestSourceReference, TiesGoToTheLowerFace) {
  const std::vector<SourceFace> sources = {
      {.face = {.value = 7}, .offset_in_cell_widths = {.x = 1.0, .y = 0.0, .z = 0.0}},
      {.face = {.value = 8}, .offset_in_cell_widths = {.x = 0.0, .y = 1.0, .z = 0.0}},
      {.face = {.value = 9}, .offset_in_cell_widths = {.x = 0.0, .y = 0.0, .z = -1.0}},
      {.face = {.value = 11}, .offset_in_cell_widths = {.x = 1.5, .y = 0.0, .z = 0.0}},
  };
  // 7, 8 and 9 tie at 1 and 7 is the lowest.
  const std::optional<SourceFace> nearest = FindNearestSourceReference(sources);
  ASSERT_TRUE(nearest.has_value());
  EXPECT_EQ(nearest->face.value, 7U);
  // Listed in the other order, the same answer.
  std::vector<SourceFace> reversed = sources;
  std::ranges::reverse(reversed);
  const std::optional<SourceFace> nearest_of_reversed = FindNearestSourceReference(reversed);
  ASSERT_TRUE(nearest_of_reversed.has_value());
  EXPECT_EQ(nearest_of_reversed->face.value, 7U);
  EXPECT_FALSE(FindNearestSourceReference({}).has_value());
}

TEST(FindNearestSourceReference, ASourceFaceIsItsOwnNearestSource) {
  const std::optional<UniformCase> uniform_case = BuildUniformCase();
  ASSERT_TRUE(uniform_case.has_value());
  const UniformCase& uniform = *uniform_case;
  const SnapshotFacts facts = BuildFactsOfSideA(uniform.tables);
  const std::vector<SourceFace> sources = BuildFillSourcesReference(uniform.tables, facts, uniform.face, kSideA, 2.0);
  const std::optional<SourceFace> nearest = FindNearestSourceReference(sources);
  ASSERT_TRUE(nearest.has_value());
  EXPECT_EQ(nearest->face.value, uniform.face.value);
  EXPECT_EQ(nearest->offset_in_cell_widths.x, 0.0);
  EXPECT_EQ(nearest->offset_in_cell_widths.y, 0.0);
  EXPECT_EQ(nearest->offset_in_cell_widths.z, 0.0);
}

}  // namespace
}  // namespace fluidity::transfer
