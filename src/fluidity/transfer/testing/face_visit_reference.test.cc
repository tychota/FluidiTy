#include "fluidity/transfer/testing/face_visit_reference.h"

#include <gtest/gtest-spi.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <set>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "fluidity/base/axis.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/find_cell_at.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/transfer/testing/transfer_scenes.h"

namespace fluidity::transfer {
namespace {

// A face's place in units of 0.05 m on each axis: every plane and centre of the test grids is a whole number of them
// (planes of 0.1 m cells at even numbers, their centres at odd ones).
using LatticePoint = std::array<long, 3>;

LatticePoint ToLatticePoint(Vec3 position) {
  return {std::lround(position.x * 20.0), std::lround(position.y * 20.0), std::lround(position.z * 20.0)};
}

// The lattice points of every combination of the three lists, as a set.
std::set<LatticePoint> BuildLatticeProduct(
    const std::vector<long>& along_x,
    const std::vector<long>& along_y,
    const std::vector<long>& along_z
) {
  std::set<LatticePoint> points;
  for (const long lattice_x : along_x) {
    for (const long lattice_y : along_y) {
      for (const long lattice_z : along_z) {
        points.insert({lattice_x, lattice_y, lattice_z});
      }
    }
  }
  return points;
}

// The points of all the sets together.
std::set<LatticePoint> BuildUnion(const std::vector<std::set<LatticePoint>>& sets) {
  std::set<LatticePoint> everything;
  for (const std::set<LatticePoint>& points : sets) {
    for (const LatticePoint& point : points) {
      everything.insert(point);
    }
  }
  return everything;
}

bool ComputeIsFacePiece(const grid::GridTables& tables, std::size_t place) {
  const grid::FacePieceKind kind = tables.face_piece_kinds[place];
  return kind == grid::FacePieceKind::kBetweenCells || kind == grid::FacePieceKind::kGridEdgeLow
      || kind == grid::FacePieceKind::kGridEdgeHigh;
}

// The faces of one axis that a particle reaches, found by asking BuildFaceVisitReference about every face piece of the
// grid: the lattice points of their centres, and how many have a given face area.
struct ReachedFaces {
  std::set<LatticePoint> points;
  int count_with_area = 0;
};

// Faces farther than this on one axis (m) cannot be reached by any particle of the test grids (the widest cell is 0.2
// m, so the reach is 0.3 m); skipping them only saves time.
constexpr double kFarAway = 0.5;

ReachedFaces FindReachedFaces(const grid::GridTables& tables, Axis axis, Vec3 position, double area) {
  const ReferenceParticle particle{.id = 1, .material_index = 0, .position = position, .contribution = 1.0};
  ReachedFaces reached;
  const std::size_t face_count = std::size_t{tables.block_count} * grid::kFacePlacesPerBlock;
  for (std::size_t place = 0; place < face_count; ++place) {
    const grid::FacePlaceIndex face{.value = static_cast<std::uint32_t>(place)};
    if (!ComputeIsFacePiece(tables, place) || grid::ToAxis(face) != axis) {
      continue;
    }
    const Vec3 centre = grid::ComputeFacePosition(tables, face);
    const bool is_far = std::abs(centre.x - position.x) > kFarAway || std::abs(centre.y - position.y) > kFarAway
        || std::abs(centre.z - position.z) > kFarAway;
    if (is_far || BuildFaceVisitReference(tables, std::span(&particle, 1), face).id.empty()) {
      continue;
    }
    reached.points.insert(ToLatticePoint(grid::ComputeFacePosition(tables, face)));
    if (std::abs(grid::ComputeFaceArea(tables, face) - area) < 1e-12) {
      ++reached.count_with_area;
    }
  }
  return reached;
}

// The face piece of `axis` centred at `position`, or an index of no face.
grid::FacePlaceIndex FindFaceAt(const grid::GridTables& tables, Axis axis, Vec3 position) {
  const std::size_t face_count = std::size_t{tables.block_count} * grid::kFacePlacesPerBlock;
  for (std::size_t place = 0; place < face_count; ++place) {
    const grid::FacePlaceIndex face{.value = static_cast<std::uint32_t>(place)};
    if (!ComputeIsFacePiece(tables, place) || grid::ToAxis(face) != axis) {
      continue;
    }
    const Vec3 centre = grid::ComputeFacePosition(tables, face);
    const double distance =
        std::abs(centre.x - position.x) + std::abs(centre.y - position.y) + std::abs(centre.z - position.z);
    if (distance < 1e-9) {
      return face;
    }
  }
  return {.value = grid::kNoIndex};
}

grid::CellCoord FindCellCoordAt(const grid::GridTables& tables, Vec3 position) {
  const grid::CellPlaceIndex cell = grid::FindCellAt(tables, position);
  return grid::ToCellCoord(grid::ToCellId(tables, cell));
}

// The X faces in the planes x = 0.4 m and x = 0.5 m, 0.55 m across, which the order scenes build around.
constexpr Vec3 kFaceAtPlane04{.x = 0.4, .y = 0.55, .z = 0.55};
constexpr Vec3 kFaceAtPlane05{.x = 0.5, .y = 0.55, .z = 0.55};

TEST(BuildFaceVisitReference, UniformGridInsideACell_ReachesTheTwentySevenFacesOfEachAxis) {
  const auto uniform = BuildUniformGrid(RunOn::kCpu);
  ASSERT_TRUE(uniform.has_value());
  const grid::GridTables tables = uniform->grid.tables(RunOn::kCpu);
  const Vec3 position{.x = 0.53, .y = 0.47, .z = 0.61};
  const double cell_face_area = 0.1 * 0.1;
  // Faces whose planes and centres lie less than 0.15 m (one and a half cell widths) from the position on each axis.
  EXPECT_EQ(
      FindReachedFaces(tables, Axis::kX, position, cell_face_area).points,
      BuildLatticeProduct({8, 10, 12}, {7, 9, 11}, {11, 13, 15})
  );
  EXPECT_EQ(
      FindReachedFaces(tables, Axis::kY, position, cell_face_area).points,
      BuildLatticeProduct({9, 11, 13}, {8, 10, 12}, {11, 13, 15})
  );
  EXPECT_EQ(
      FindReachedFaces(tables, Axis::kZ, position, cell_face_area).points,
      BuildLatticeProduct({9, 11, 13}, {7, 9, 11}, {10, 12, 14})
  );
}

// The cell owns its low side. At x = 0.5 m the particle is in the cell 5 (x in [0.5, 0.6)), one ulp below it is in the
// cell 4, and each cell lists the faces of its own window. The X faces are the same for both. On the Y axis the face
// centres at x = 0.35 m and x = 0.65 m are one and a half cell widths from 0.5 m: the cell 5 lists the one at 0.65 m
// with weight 0, so only the centres 0.45 m and 0.55 m are reached.
TEST(BuildFaceVisitReference, ParticleOnACellLowSide_GetsTheWindowOfThatCell) {
  const auto uniform = BuildUniformGrid(RunOn::kCpu);
  ASSERT_TRUE(uniform.has_value());
  const grid::GridTables tables = uniform->grid.tables(RunOn::kCpu);
  const Vec3 on_low_side{.x = 0.5, .y = 0.47, .z = 0.61};
  ASSERT_EQ(FindCellCoordAt(tables, on_low_side).x, 5);
  const double cell_face_area = 0.1 * 0.1;
  EXPECT_EQ(
      FindReachedFaces(tables, Axis::kX, on_low_side, cell_face_area).points,
      BuildLatticeProduct({8, 10, 12}, {7, 9, 11}, {11, 13, 15})
  );
  EXPECT_EQ(
      FindReachedFaces(tables, Axis::kY, on_low_side, cell_face_area).points,
      BuildLatticeProduct({9, 11}, {8, 10, 12}, {11, 13, 15})
  );
}

// One ulp below the low side the particle is in the cell 4, whose window lists the face centre at x = 0.35 m with a
// tiny weight above 0 (its centre is 1.5 cell widths less one ulp away) and does not list the one at 0.65 m.
TEST(BuildFaceVisitReference, ParticleOneUlpBelowACellLowSide_GetsTheWindowOfTheCellBelow) {
  const auto uniform = BuildUniformGrid(RunOn::kCpu);
  ASSERT_TRUE(uniform.has_value());
  const grid::GridTables tables = uniform->grid.tables(RunOn::kCpu);
  const Vec3 below_low_side{.x = std::nextafter(0.5, 0.0), .y = 0.47, .z = 0.61};
  ASSERT_EQ(FindCellCoordAt(tables, below_low_side).x, 4);
  const double cell_face_area = 0.1 * 0.1;
  EXPECT_EQ(
      FindReachedFaces(tables, Axis::kX, below_low_side, cell_face_area).points,
      BuildLatticeProduct({8, 10, 12}, {7, 9, 11}, {11, 13, 15})
  );
  EXPECT_EQ(
      FindReachedFaces(tables, Axis::kY, below_low_side, cell_face_area).points,
      BuildLatticeProduct({7, 9, 11}, {8, 10, 12}, {11, 13, 15})
  );
}

// Size steps: the cells x in [0, 0.8) m are 0.2 m wide, those x in [0.8, 1.6) m 0.1 m wide. A face reaches a particle
// when it is a piece of the particle's cell or of a cell touching it, of a size level within one of the cell's, and
// less than one and a half cell widths of the cell away on each axis. In 0.05 m units, 0.2 m pieces have centres at
// 2, 6, 10, 14 and 0.1 m pieces at the odd numbers.
TEST(BuildFaceVisitReference, SizeStepBiggerCellSide_ReachesFacesOfBothSizes) {
  const auto size_step = BuildSizeStepGrid(RunOn::kCpu);
  ASSERT_TRUE(size_step.has_value());
  const grid::GridTables tables = size_step->grid.tables(RunOn::kCpu);
  const Vec3 position{.x = 0.75, .y = 0.37, .z = 0.37};
  ASSERT_EQ(tables.block_count, 10U);
  ASSERT_EQ(FindCellCoordAt(tables, position).x, 3);
  const ReachedFaces reached = FindReachedFaces(tables, Axis::kX, position, 0.2 * 0.2);
  // Plane x = 0.6 m (12): 3 x 3 pieces of 0.2 m. Plane x = 0.8 m (16): 5 x 5 pieces of 0.1 m, those of the touching
  // bigger cells included. Plane x = 0.9 m (18): 4 x 4 pieces of the touching smaller cells. The plane x = 1.0 m lies
  // within 0.3 m but only beside cells that do not touch the particle's cell.
  EXPECT_EQ(
      reached.points,
      BuildUnion(
          {BuildLatticeProduct({12}, {2, 6, 10}, {2, 6, 10}),
           BuildLatticeProduct({16}, {3, 5, 7, 9, 11}, {3, 5, 7, 9, 11}),
           BuildLatticeProduct({18}, {3, 5, 7, 9}, {3, 5, 7, 9})}
      )
  );
  EXPECT_EQ(reached.count_with_area, 9);
}

TEST(BuildFaceVisitReference, SizeStepSmallerCellSide_ReachesFacesOfTheSmallerSize) {
  const auto size_step = BuildSizeStepGrid(RunOn::kCpu);
  ASSERT_TRUE(size_step.has_value());
  const grid::GridTables tables = size_step->grid.tables(RunOn::kCpu);
  const Vec3 position{.x = 0.84, .y = 0.37, .z = 0.37};
  ASSERT_EQ(FindCellCoordAt(tables, position).x, 8);
  const ReachedFaces reached = FindReachedFaces(tables, Axis::kX, position, 0.1 * 0.1);
  // Planes x = 0.8 m (16) and x = 0.9 m (18), 3 x 3 pieces of 0.1 m each; x = 1.0 m is 0.16 m away, more than 0.15 m.
  EXPECT_EQ(reached.points, BuildLatticeProduct({16, 18}, {5, 7, 9}, {5, 7, 9}));
  EXPECT_EQ(reached.count_with_area, 18);
}

// Two blocks (cells x = 3 and x = 4) around the face at x = 0.4 m. Id 4 (material 0) is in the later of the two cell
// places of block 0, id 9 (material 1) in the earlier one, id 2 (material 0) in block 1.
std::vector<ReferenceParticle> BuildOrderParticles() {
  return {
      {.id = 4, .material_index = 0, .position = {.x = 0.35, .y = 0.55, .z = 0.65}, .contribution = 1.0},
      {.id = 9, .material_index = 1, .position = {.x = 0.35, .y = 0.55, .z = 0.55}, .contribution = 1.0},
      {.id = 2, .material_index = 0, .position = {.x = 0.45, .y = 0.55, .z = 0.55}, .contribution = 1.0},
  };
}

// The grid and the visit of BuildOrderParticles at the face in the plane x = 0.4 m.
class OrderScene : public testing::Test {
 protected:
  void SetUp() override {
    auto built = BuildUniformGrid(RunOn::kCpu);
    ASSERT_TRUE(built.has_value());
    uniform = std::make_unique<grid::TestGrid>(*std::move(built));
    tables = uniform->grid.tables(RunOn::kCpu);
    const grid::FacePlaceIndex face = FindFaceAt(tables, Axis::kX, kFaceAtPlane04);
    ASSERT_NE(face.value, grid::kNoIndex);
    particles = BuildOrderParticles();
    visit = BuildFaceVisitReference(tables, particles, face);
  }

  std::unique_ptr<grid::TestGrid> uniform;
  grid::GridTables tables{};
  std::vector<ReferenceParticle> particles;
  FaceVisit visit;
};

// Block first, then material, then cell place, then id: the lower id 2 comes last because its block does, id 9 comes
// after id 4 because its material does although its place is earlier.
TEST_F(OrderScene, IdsFourTwoNineInTwoPlacesOfTwoBlocks_VisitIsFourNineTwo) {
  EXPECT_EQ(visit.id, (std::vector<std::uint64_t>{4, 9, 2}));
  EXPECT_EQ(visit.material_index, (std::vector<std::size_t>{0, 1, 0}));
}

TEST_F(OrderScene, Visit_RecordsWhereEachParticleLies) {
  ASSERT_EQ(visit.id.size(), 3U);
  EXPECT_EQ(visit.source_block[0], visit.source_block[1]);
  EXPECT_LT(visit.source_block[1], visit.source_block[2]);
  EXPECT_GT(visit.cell_place[0], visit.cell_place[1]);
  EXPECT_EQ(visit.cell_place[0], grid::FindCellAt(tables, particles[0].position).value);
  EXPECT_EQ(visit.cell_place[1], grid::FindCellAt(tables, particles[1].position).value);
}

TEST_F(OrderScene, Visit_ChainsTheContributionsBlockByBlock) {
  ASSERT_EQ(visit.id.size(), 3U);
  EXPECT_GT(*std::ranges::min_element(visit.contribution), 0.0);
  EXPECT_LE(*std::ranges::max_element(visit.contribution), 1.0);
  EXPECT_EQ(ComputeOrderedSumReference(visit), (visit.contribution[0] + visit.contribution[1]) + visit.contribution[2]);
}

TEST(BuildFaceVisitReference, ParticleOutsideEveryCell_FailsTheTestWithNoVisit) {
  const auto uniform = BuildUniformGrid(RunOn::kCpu);
  ASSERT_TRUE(uniform.has_value());
  const grid::GridTables tables = uniform->grid.tables(RunOn::kCpu);
  const grid::FacePlaceIndex face = FindFaceAt(tables, Axis::kX, kFaceAtPlane04);
  ASSERT_NE(face.value, grid::kNoIndex);
  const ReferenceParticle outside{.id = 5, .material_index = 0, .position = {.x = -3.0, .y = 0.5, .z = 0.5}};
  FaceVisit visit;
  EXPECT_NONFATAL_FAILURE(
      visit = BuildFaceVisitReference(tables, std::span(&outside, 1), face),
      "particle 5 has no list of nearby faces"
  );
  EXPECT_TRUE(visit.id.empty());
}

// Each wrong visit gets its own words.
TEST(FindFirstFaceVisitDifference, TouchingCellsOnly_NamesTheMissingIdOfAFartherCell) {
  const auto uniform = BuildUniformGrid(RunOn::kCpu);
  ASSERT_TRUE(uniform.has_value());
  const grid::GridTables tables = uniform->grid.tables(RunOn::kCpu);
  // The face at x = 0.5 m has the cells 4 and 5 on its sides. The particles of the cells 3 and 6 are 0.11 m away.
  const std::vector<ReferenceParticle> particles = {
      {.id = 1, .material_index = 0, .position = {.x = 0.39, .y = 0.55, .z = 0.55}, .contribution = 1.0},
      {.id = 2, .material_index = 0, .position = {.x = 0.45, .y = 0.55, .z = 0.55}, .contribution = 1.0},
      {.id = 3, .material_index = 0, .position = {.x = 0.55, .y = 0.55, .z = 0.55}, .contribution = 1.0},
      {.id = 4, .material_index = 0, .position = {.x = 0.61, .y = 0.55, .z = 0.55}, .contribution = 1.0},
  };
  const FaceVisit visit = BuildFaceVisitReference(tables, particles, FindFaceAt(tables, Axis::kX, kFaceAtPlane05));
  ASSERT_EQ(visit.id, (std::vector<std::uint64_t>{1, 2, 3, 4}));
  EXPECT_EQ(FindFirstFaceVisitDifference(visit, visit.id), "");
  const std::vector<std::uint64_t> cells_beside_the_face = {2, 3};
  EXPECT_EQ(FindFirstFaceVisitDifference(visit, cells_beside_the_face).rfind("missing id 1: ", 0), 0U);
}

TEST(FindFirstFaceVisitDifference, BiggerCellSkipped_NamesTheMissingIdOfTheBiggerCell) {
  const auto size_step = BuildSizeStepGrid(RunOn::kCpu);
  ASSERT_TRUE(size_step.has_value());
  const grid::GridTables tables = size_step->grid.tables(RunOn::kCpu);
  const std::vector<ReferenceParticle> particles = {
      {.id = 1, .material_index = 0, .position = {.x = 0.75, .y = 0.37, .z = 0.37}, .contribution = 1.0},
      {.id = 2, .material_index = 0, .position = {.x = 0.84, .y = 0.37, .z = 0.37}, .contribution = 1.0},
      {.id = 3, .material_index = 0, .position = {.x = 0.82, .y = 0.27, .z = 0.37}, .contribution = 1.0},
  };
  const grid::FacePlaceIndex face = FindFaceAt(tables, Axis::kX, {.x = 0.8, .y = 0.35, .z = 0.35});
  ASSERT_NE(face.value, grid::kNoIndex);
  const FaceVisit visit = BuildFaceVisitReference(tables, particles, face);
  ASSERT_EQ(visit.id.size(), 3U);
  EXPECT_EQ(FindFirstFaceVisitDifference(visit, visit.id), "");
  std::vector<std::uint64_t> without_the_bigger_cell;
  for (const std::uint64_t id : visit.id) {
    if (id != 1) {
      without_the_bigger_cell.push_back(id);
    }
  }
  EXPECT_EQ(FindFirstFaceVisitDifference(visit, without_the_bigger_cell).rfind("missing id 1: ", 0), 0U);
}

TEST(FindFirstFaceVisitDifference, OrderFaults_NameTheFirstDifferingPosition) {
  const auto uniform = BuildUniformGrid(RunOn::kCpu);
  ASSERT_TRUE(uniform.has_value());
  const grid::GridTables tables = uniform->grid.tables(RunOn::kCpu);
  const FaceVisit visit =
      BuildFaceVisitReference(tables, BuildOrderParticles(), FindFaceAt(tables, Axis::kX, kFaceAtPlane04));
  ASSERT_EQ(visit.id, (std::vector<std::uint64_t>{4, 9, 2}));
  // A block's particles merged by id: 2, 4, 9.
  const std::vector<std::uint64_t> merged_by_id = {2, 4, 9};
  const std::string merged_words = FindFirstFaceVisitDifference(visit, merged_by_id);
  EXPECT_EQ(merged_words.rfind("order differs at position 0: the visit has id 2 where the rule puts id 4 ", 0), 0U)
      << merged_words;
  // Cell-major order: the earlier cell place first, whatever its material: 9, 4, 2.
  const std::vector<std::uint64_t> cell_major = {9, 4, 2};
  const std::string cell_major_words = FindFirstFaceVisitDifference(visit, cell_major);
  EXPECT_EQ(cell_major_words.rfind("order differs at position 0: the visit has id 9 where the rule puts id 4 ", 0), 0U)
      << cell_major_words;
  // The words give where the rule puts the id: the block, material and cell place.
  EXPECT_NE(cell_major_words.find("material 0"), std::string::npos);
  EXPECT_NE(cell_major_words.find("cell place " + std::to_string(visit.cell_place[0])), std::string::npos);
  const std::vector<std::uint64_t> repeated = {4, 4, 9, 2};
  EXPECT_EQ(FindFirstFaceVisitDifference(visit, repeated).rfind("repeated id 4", 0), 0U);
}

TEST(FindFirstFaceVisitDifference, UncountedMaterialKept_NamesTheExtraId) {
  const auto uniform = BuildUniformGrid(RunOn::kCpu);
  ASSERT_TRUE(uniform.has_value());
  const grid::GridTables tables = uniform->grid.tables(RunOn::kCpu);
  const grid::FacePlaceIndex face = FindFaceAt(tables, Axis::kX, kFaceAtPlane04);
  const std::vector<ReferenceParticle> counted_particles = BuildOrderParticles();
  // A particle of an uncounted material 2 reaches the face too, but the caller leaves it out of the call.
  std::vector<ReferenceParticle> all_particles = counted_particles;
  all_particles.push_back(
      {.id = 20, .material_index = 2, .position = {.x = 0.35, .y = 0.56, .z = 0.56}, .contribution = 1.0}
  );
  const FaceVisit with_uncounted_particle = BuildFaceVisitReference(tables, all_particles, face);
  ASSERT_EQ(with_uncounted_particle.id.size(), 4U);
  const FaceVisit counted_only = BuildFaceVisitReference(tables, counted_particles, face);
  const std::string words = FindFirstFaceVisitDifference(counted_only, with_uncounted_particle.id);
  EXPECT_EQ(words.rfind("extra id 20: ", 0), 0U) << words;
}

// The words of the first way the scene's particles differ from the stated shape, or an empty string.
std::string FindSceneShapeFault(const grid::GridTables& tables) {
  // The cells (3,5,5) and (3,5,6) of block 0 and (4,5,5) and (4,5,6) of block 1: by block and material the ids go as
  // {lowest, highest} to the first cell and {middle} to the second.
  const std::array<grid::CellCoord, 6> cells_by_position_in_material = {
      {
          {.x = 3, .y = 5, .z = 5},
          {.x = 3, .y = 5, .z = 6},
          {.x = 3, .y = 5, .z = 5},
          {.x = 4, .y = 5, .z = 5},
          {.x = 4, .y = 5, .z = 6},
          {.x = 4, .y = 5, .z = 5},
      },
  };
  for (std::size_t index = 0; index < kTwoCountedMaterialsParticles.size(); ++index) {
    const ReferenceParticle& particle = kTwoCountedMaterialsParticles[index];
    const grid::CellCoord cell = FindCellCoordAt(tables, particle.position);
    const grid::CellCoord expected_cell = cells_by_position_in_material[index % 6];
    const bool is_shape = particle.id == index + 1 && particle.material_index == index / 6
        && particle.contribution == kTwoCountedMaterialsVelocityX[index] && cell.x == expected_cell.x
        && cell.y == expected_cell.y && cell.z == expected_cell.z;
    if (!is_shape) {
      return "particle " + std::to_string(index + 1) + " is not where the scene puts it";
    }
  }
  return {};
}

// The words of the first two sums that are equal, or an empty string.
std::string FindEqualSums(const std::array<double, 6>& sums) {
  for (std::size_t first = 0; first < sums.size(); ++first) {
    for (std::size_t second = first + 1; second < sums.size(); ++second) {
      if (sums[first] == sums[second]) {
        return "orders " + std::to_string(first) + " and " + std::to_string(second) + " give the same sum";
      }
    }
  }
  return {};
}

std::array<double, 6> ComputeSumsInEveryOrder(const FaceVisit& visit) {
  return {
      ComputeSumInOrder(visit, SumOrder::kMaterialThenGrouped),
      ComputeSumInOrder(visit, SumOrder::kCellMajorInBlock),
      ComputeSumInOrder(visit, SumOrder::kMaterialMajorAcrossFace),
      ComputeSumInOrder(visit, SumOrder::kMergedIdInsideOneMaterial),
      ComputeSumInOrder(visit, SumOrder::kOnePartialPerBlockAndMaterial),
      ComputeSumInOrder(visit, SumOrder::kOneRunningSumAcrossBlocks),
  };
}

class TwoCountedMaterialsScene : public testing::Test {
 protected:
  void SetUp() override {
    auto built = BuildUniformGrid(RunOn::kCpu);
    ASSERT_TRUE(built.has_value());
    uniform = std::make_unique<grid::TestGrid>(*std::move(built));
    tables = uniform->grid.tables(RunOn::kCpu);
    visit = BuildFaceVisitReference(tables, kTwoCountedMaterialsParticles, kTwoCountedMaterialsFace);
  }

  std::unique_ptr<grid::TestGrid> uniform;
  grid::GridTables tables{};
  FaceVisit visit;
};

TEST_F(TwoCountedMaterialsScene, Particles_StandInTheStatedCells) {
  EXPECT_EQ(FindSceneShapeFault(tables), "");
  EXPECT_EQ(kTwoCountedMaterialsFace.value, FindFaceAt(tables, Axis::kX, kFaceAtPlane04).value);
}

// Block 0 first, material 0 then 1, the earlier cell place (ids 1 and 3, 7 and 9) before the later one (2, 8).
TEST_F(TwoCountedMaterialsScene, Visit_ListsEveryParticleInBlockMaterialPlaceIdOrder) {
  EXPECT_EQ(visit.id, (std::vector<std::uint64_t>{1, 3, 2, 7, 9, 8, 4, 6, 5, 10, 12, 11}));
}

TEST_F(TwoCountedMaterialsScene, Visit_SixOrdersAreDifferent) {
  const std::array<double, 6> sums = ComputeSumsInEveryOrder(visit);
  EXPECT_EQ(FindEqualSums(sums), "");
  EXPECT_EQ(sums[0], ComputeOrderedSumReference(visit));
}

}  // namespace
}  // namespace fluidity::transfer
