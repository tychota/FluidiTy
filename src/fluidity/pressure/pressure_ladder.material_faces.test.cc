// The blocking-material faces in the pressure ladder: rung 0 weights a face's g like a pair or an own weight, never
// scaled, and the pass stays symmetric and positive. Unit tests of BuildPressureLadder and ApplyPressureLadder on box
// scenes written by hand.

#include "fluidity/pressure/pressure_ladder.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <utility>
#include <vector>

#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_equations_steps.h"
#include "fluidity/pressure/testing/box_scenes.h"
#include "fluidity/pressure/testing/held_values.h"

namespace fluidity::pressure {
namespace {

// clang-tidy: a test expands one branch for each EXPECT_ macro, so a loop of checks counts as complex.
// NOLINTBEGIN(readability-function-cognitive-complexity)

constexpr double kStep = 0.01;  // s.
constexpr std::uint32_t kMaxFaces = 512;
constexpr double kTolerance = 1e-12;  // Relative.

BlockingMaterialFace BuildFace(grid::FacePlaceIndex piece, std::uint32_t material_set = 0) {
  return {
      .face_piece_index = piece,
      .material_set = material_set,
      .blocked_area = 0.01,
      .face_mass = 0.5,
      .velocity_before_pressure = 0.0,
      .coverage_volume_rate = 0.0,
  };
}

// A box scene with its equations and ladder built for a list of faces.
struct LadderCase {
  std::unique_ptr<BoxScene> scene;
  std::vector<BlockingMaterialFace> faces;
  PressureEquations equations;
  std::unique_ptr<HeldCellValues<double>> input;
  std::unique_ptr<HeldCellValues<double>> output;

  [[nodiscard]] PressureBuffers& buffers() const {
    return *scene->held.buffers;
  }
  [[nodiscard]] const PressureArrays& arrays() const {
    return ToPressureArrays(*scene->held.buffers);
  }

  // Builds the equations of the scene with `faces` and the ladder. False, with a failed expectation, when one fails.
  bool Build() {
    EquationInputs inputs = scene->inputs();
    inputs.geometry.step_duration = kStep;
    inputs.blocking_material_faces = std::span<const BlockingMaterialFace>(faces);
    const auto built = BuildPressureEquations(inputs, buffers());
    EXPECT_TRUE(built.has_value());
    if (!built.has_value()) {
      return false;
    }
    equations = *built;
    const auto rungs = BuildPressureLadder(equations, nullptr, buffers());
    EXPECT_TRUE(rungs.has_value());
    if (!rungs.has_value()) {
      return false;
    }
    auto held_input = BuildHeldCellValues<double>(scene->test_grid.grid, 0.0);
    auto held_output = BuildHeldCellValues<double>(scene->test_grid.grid, 0.0);
    EXPECT_TRUE(held_input.has_value() && held_output.has_value());
    if (!held_input.has_value() || !held_output.has_value()) {
      return false;
    }
    input = std::make_unique<HeldCellValues<double>>(std::move(*held_input));
    output = std::make_unique<HeldCellValues<double>>(std::move(*held_output));
    return true;
  }

  // One pass of the ladder over `error` by equation (m3/s): the pressure change by equation (Pa).
  [[nodiscard]] std::vector<double> Apply(const std::vector<double>& error) const {
    for (std::size_t place = 0; place < scene->CellPlaceCount(); ++place) {
      input->values.data()[place] = 0.0;
    }
    for (std::size_t equation = 0; equation < error.size(); ++equation) {
      input->values.data()[arrays().cell_equations.data()[equation].cell_index.value] = error[equation];
    }
    const auto applied = ApplyPressureLadder(equations, input->values, output->values, buffers());
    EXPECT_TRUE(applied.has_value());
    std::vector<double> change(error.size(), 0.0);
    if (!applied.has_value()) {
      return change;
    }
    for (std::size_t equation = 0; equation < change.size(); ++equation) {
      change[equation] = output->values.data()[arrays().cell_equations.data()[equation].cell_index.value];
    }
    return change;
  }

  // The equations' operator applied to `pressures` (by equation), m3/s.
  [[nodiscard]] std::vector<double> ApplyOperator(const std::vector<double>& pressures) const {
    std::vector<double> applied(pressures.size());
    for (std::uint32_t equation = 0; equation < applied.size(); ++equation) {
      applied[equation] = ComputeRowOfProduct(*equations.arrays, equation, pressures.data(), 0.0);
    }
    return applied;
  }
};

struct Seed {
  std::uint64_t value = 0;
};

std::vector<double> BuildRandomVector(std::size_t count, Seed seed) {
  std::mt19937_64 generator(seed.value);
  std::uniform_real_distribution<double> distribution(-1.0, 1.0);
  std::vector<double> values(count);
  for (double& value : values) {
    value = distribution(generator);
  }
  return values;
}

double ComputeDot(const std::vector<double>& left, const std::vector<double>& right) {
  double sum = 0.0;
  for (std::size_t index = 0; index < left.size(); ++index) {
    sum += left[index] * right[index];
  }
  return sum;
}

// The two isolated liquid cells (1,1,1) and (2,1,1) with a lid on the first (a piece to the solid cell above it): the
// faces are the pair of its shared piece for each set in `pair_sets`, then the lid; `lid_cell` and `other_cell` are the
// equation indexes of the two cells.
struct TwoCells {
  LadderCase ladder;
  std::uint32_t lid_cell = 0;
  std::uint32_t other_cell = 0;
};

bool BuildTwoCells(std::uint32_t pair_sets, TwoCells& two) {
  two.ladder.scene = BuildBoxScene({.x = 4, .y = 4, .z = 4}, BoxBuffers::kBuild, kMaxFaces);
  EXPECT_NE(two.ladder.scene, nullptr);
  if (two.ladder.scene == nullptr) {
    return false;
  }
  const BoxScene& scene = *two.ladder.scene;
  scene.MakeLiquid({.x = 1, .y = 1, .z = 1});
  scene.MakeLiquid({.x = 2, .y = 1, .z = 1});
  const grid::FacePlaceIndex shared = scene.FindFaceBetween({.x = 1, .y = 1, .z = 1}, {.x = 2, .y = 1, .z = 1});
  const grid::FacePlaceIndex lid = scene.FindFaceBetween({.x = 1, .y = 1, .z = 1}, {.x = 1, .y = 1, .z = 2});
  EXPECT_NE(shared.value, grid::kNoIndex);
  EXPECT_NE(lid.value, grid::kNoIndex);
  std::vector<BlockingMaterialFace> faces;
  faces.reserve(pair_sets + 1);
  for (std::uint32_t material_set = 0; material_set < pair_sets; ++material_set) {
    faces.push_back(BuildFace(shared, material_set));
  }
  faces.push_back(BuildFace(lid));
  std::ranges::sort(faces, [](const BlockingMaterialFace& first, const BlockingMaterialFace& second) {
    if (first.face_piece_index.value != second.face_piece_index.value) {
      return first.face_piece_index.value < second.face_piece_index.value;
    }
    return first.material_set < second.material_set;
  });
  two.ladder.faces = std::move(faces);
  two.lid_cell = scene.EquationIndexOf(scene.PlaceOf({.x = 1, .y = 1, .z = 1}));
  two.other_cell = scene.EquationIndexOf(scene.PlaceOf({.x = 2, .y = 1, .z = 1}));
  return two.ladder.Build();
}

TEST(MaterialFacesInRungZero, PairWithNoConnectionAndLid_GiveTheHandPressures) {
  TwoCells two;
  ASSERT_TRUE(BuildTwoCells(1, two));
  const LadderCase& ladder = two.ladder;
  ASSERT_EQ(ladder.equations.equation_count, 2U);
  ASSERT_EQ(ladder.equations.connection_count, 0U);
  ASSERT_EQ(ladder.equations.blobs[0].blob_class, BlobClass::kHasReferencePressure);
  EXPECT_EQ(ladder.arrays().built_ladder.rung_count, 2U);

  // The matrix is [[g + g, -g], [-g, g]] with g = 2e-6 (the lid cell first): for an error of 1e-6 m3/s in the lid cell
  // the pressures are (0.5, 0.5) Pa, and for 1e-6 in the other cell (0.5, 1.0) Pa.
  std::vector<double> error(2, 0.0);
  error[two.lid_cell] = 1e-6;
  std::vector<double> change = ladder.Apply(error);
  EXPECT_NEAR(change[two.lid_cell], 0.5, 1e-12);
  EXPECT_NEAR(change[two.other_cell], 0.5, 1e-12);
  error.assign(2, 0.0);
  error[two.other_cell] = 1e-6;
  change = ladder.Apply(error);
  EXPECT_NEAR(change[two.lid_cell], 0.5, 1e-12);
  EXPECT_NEAR(change[two.other_cell], 1.0, 1e-12);
  const std::vector<double> applied = ladder.ApplyOperator(change);
  EXPECT_NEAR(applied[two.lid_cell], 0.0, 1e-18);
  EXPECT_NEAR(applied[two.other_cell], 1e-6, 1e-18);
}

TEST(MaterialFacesInRungZero, TwoSetsOnOnePiece_ShareOnePairOfTwiceTheWeight) {
  TwoCells two;
  ASSERT_TRUE(BuildTwoCells(2, two));
  const LadderCase& ladder = two.ladder;
  ASSERT_EQ(ladder.equations.blocking_material_face_count, 3U);
  // The matrix is [[2g + g, -2g], [-2g, 2g]]: for 1e-6 in the other cell the pressures are (0.5, 0.75) Pa.
  std::vector<double> error(2, 0.0);
  error[two.other_cell] = 1e-6;
  const std::vector<double> change = ladder.Apply(error);
  EXPECT_NEAR(change[two.lid_cell], 0.5, 1e-12);
  EXPECT_NEAR(change[two.other_cell], 0.75, 1e-12);
}

// A box of 4 x 4 x `layers` cells of liquid with air in the corner cell (0,0,layers), pieces open, and
// blocking-material faces on about a third of the pieces that touch liquid: a face on an open piece between two cells
// (a connection that is also blocked), on a piece closed for the purpose (a pair of its own, with two sets on every
// other one), and on a piece at the grid's edge (one solved end).
bool BuildFacesBox(std::int32_t layers, LadderCase& ladder) {
  ladder.scene = BuildBoxScene({.x = 4, .y = 4, .z = 4}, BoxBuffers::kBuild, kMaxFaces);
  EXPECT_NE(ladder.scene, nullptr);
  if (ladder.scene == nullptr) {
    return false;
  }
  BoxScene& scene = *ladder.scene;
  for (std::int32_t x = 0; x < 4; ++x) {
    for (std::int32_t y = 0; y < 4; ++y) {
      for (std::int32_t z = 0; z < layers; ++z) {
        scene.MakeLiquid({.x = x, .y = y, .z = z});
      }
    }
  }
  if (layers < 4) {
    scene.MakeAir({.x = 0, .y = 0, .z = layers});
  }
  scene.OpenPieces();
  const grid::GridTables tables = scene.tables();
  ladder.faces.reserve(kMaxFaces);
  std::uint32_t counter = 0;
  for (std::uint32_t place = 0; place < scene.block_count * grid::kFacePlacesPerBlock; ++place) {
    const grid::FacePieceKind kind = tables.face_piece_kinds[place];
    if (kind == grid::FacePieceKind::kNotAPiece || kind == grid::FacePieceKind::kOutsidePiece) {
      continue;
    }
    const grid::FacePlaceIndex face{place};
    const std::uint32_t low = grid::FindCellLow(tables, face).value;
    const std::uint32_t high = grid::FindCellHigh(tables, face).value;
    const bool is_low_liquid = low != grid::kNoIndex && scene.CellAtPlace(low).content == CellContent::kLiquid;
    const bool is_high_liquid = high != grid::kNoIndex && scene.CellAtPlace(high).content == CellContent::kLiquid;
    if (!is_low_liquid && !is_high_liquid) {
      continue;
    }
    ++counter;
    if (counter % 3 != 0) {
      continue;
    }
    ladder.faces.push_back(BuildFace(face));
    const bool is_between_liquids = is_low_liquid && is_high_liquid;
    if (is_between_liquids && counter % 6 == 0) {
      scene.snapshot.stored->face_pieces.data()[place] = FacePieceGeometry{};
      if (counter % 12 == 0) {
        ladder.faces.push_back(BuildFace(face, 1));
      }
    }
  }
  return ladder.Build();
}

TEST(MaterialFacesInRungZero, SmallBlobWithFaces_IsSolvedExactlyAgainstTheProduct) {
  LadderCase ladder;
  ASSERT_TRUE(BuildFacesBox(2, ladder));  // 32 liquid cells and one air cell: a blob that passes to rung 1 whole.
  ASSERT_EQ(ladder.equations.equation_count, 32U);
  ASSERT_GT(ladder.faces.size(), 10U);
  const std::vector<double> error = BuildRandomVector(32, Seed{21});
  const std::vector<double> change = ladder.Apply(error);
  const std::vector<double> applied = ladder.ApplyOperator(change);
  double largest = 0.0;
  for (const double value : error) {
    largest = std::max(largest, std::abs(value));
  }
  for (std::size_t equation = 0; equation < 32; ++equation) {
    EXPECT_NEAR(applied[equation], error[equation], kTolerance * largest) << "equation " << equation;
  }
}

TEST(MaterialFacesInRungZero, BlobAboveTheDirectSolveSize_MergesIntoCoarseCells) {
  LadderCase ladder;
  ASSERT_TRUE(BuildFacesBox(4, ladder));  // 64 liquid cells: more than 32, so rung 1 merges 2 x 2 x 2 groups.
  EXPECT_EQ(ladder.equations.equation_count, 64U);
  EXPECT_EQ(ladder.arrays().built_ladder.rung_count, 2U);
}

TEST(SymmetricAndPositiveWithMaterialFaces, LadderPass_IsSymmetric) {
  LadderCase ladder;
  ASSERT_TRUE(BuildFacesBox(4, ladder));
  const std::size_t count = ladder.equations.equation_count;
  const std::vector<double> first = BuildRandomVector(count, Seed{31});
  const std::vector<double> second = BuildRandomVector(count, Seed{32});
  const std::vector<double> of_first = ladder.Apply(first);
  const std::vector<double> of_second = ladder.Apply(second);
  const double scale = std::sqrt(ComputeDot(first, first) * ComputeDot(of_second, of_second));
  EXPECT_NEAR(ComputeDot(first, of_second), ComputeDot(second, of_first), kTolerance * scale);
}

TEST(SymmetricAndPositiveWithMaterialFaces, LadderPass_IsPositive) {
  LadderCase ladder;
  ASSERT_TRUE(BuildFacesBox(4, ladder));
  const std::size_t count = ladder.equations.equation_count;
  for (const std::uint64_t seed : {41U, 42U, 43U}) {
    const std::vector<double> error = BuildRandomVector(count, Seed{seed});
    EXPECT_GT(ComputeDot(error, ladder.Apply(error)), 0.0) << "seed " << seed;
  }
}

TEST(MaterialFacesInRungZero, FaceWeights_AreNotScaledByTheConnectionScale) {
  // The two cells of the hand case have no connection, so a scale cannot change the ladder: the pressures stay
  // (0.5, 0.5) Pa whatever the scale, since g is never multiplied by it.
  TwoCells two;
  ASSERT_TRUE(BuildTwoCells(1, two));
  LadderCase& ladder = two.ladder;
  auto scale = BuildHeldFaceValues<double>(ladder.scene->test_grid.grid, 0.25);
  ASSERT_TRUE(scale.has_value());
  const auto rungs = BuildPressureLadder(ladder.equations, &scale->values, ladder.buffers());
  ASSERT_TRUE(rungs.has_value());
  std::vector<double> error(2, 0.0);
  error[two.lid_cell] = 1e-6;
  const std::vector<double> change = ladder.Apply(error);
  EXPECT_NEAR(change[two.lid_cell], 0.5, 1e-12);
  EXPECT_NEAR(change[two.other_cell], 0.5, 1e-12);
}

// A box of 4 x 4 x 4 cells of liquid with every piece closed, so that the equations hold no connection, and a
// blocking-material face on every piece that touches liquid (a pair between two cells, or one solved end at the edge):
// the material faces alone join the 64 cells into one blob above kMaxDirectSolveCells, whose cells rung 0 smooths.
bool BuildClosedBoxOfFaces(LadderCase& ladder) {
  ladder.scene = BuildBoxScene({.x = 4, .y = 4, .z = 4}, BoxBuffers::kBuild, kMaxFaces);
  EXPECT_NE(ladder.scene, nullptr);
  if (ladder.scene == nullptr) {
    return false;
  }
  const BoxScene& scene = *ladder.scene;
  scene.MakeAllLiquid();
  const grid::GridTables tables = scene.tables();
  for (std::uint32_t place = 0; place < scene.block_count * grid::kFacePlacesPerBlock; ++place) {
    const grid::FacePieceKind kind = tables.face_piece_kinds[place];
    if (kind == grid::FacePieceKind::kNotAPiece || kind == grid::FacePieceKind::kOutsidePiece) {
      continue;
    }
    ladder.faces.push_back(BuildFace(grid::FacePlaceIndex{place}));
  }
  return ladder.Build();
}

TEST(MaterialFacesInRungZero, FaceWeightsInThePassOnABlobThatIsSmoothed_AreNotScaledByTheConnectionScale) {
  // No connection exists, so a connection scale can change nothing but a material term that is multiplied by it, at
  // the diagonals and the operator that rung 0's smoothing applies. The pass must give the same output with no scale
  // and with a scale of 0.25 on every piece.
  LadderCase ladder;
  ASSERT_TRUE(BuildClosedBoxOfFaces(ladder));
  ASSERT_EQ(ladder.equations.equation_count, 64U);
  ASSERT_EQ(ladder.equations.connection_count, 0U);
  ASSERT_GT(ladder.equations.blocking_material_face_count, 100U);
  const std::vector<double> error = BuildRandomVector(64, Seed{51});
  const std::vector<double> without_scale = ladder.Apply(error);

  auto scale = BuildHeldFaceValues<double>(ladder.scene->test_grid.grid, 0.25);
  ASSERT_TRUE(scale.has_value());
  const auto rungs = BuildPressureLadder(ladder.equations, &scale->values, ladder.buffers());
  ASSERT_TRUE(rungs.has_value());
  const std::vector<double> with_scale = ladder.Apply(error);
  double largest = 0.0;
  for (const double value : without_scale) {
    largest = std::max(largest, std::abs(value));
  }
  ASSERT_GT(largest, 0.0);
  for (std::size_t equation = 0; equation < 64; ++equation) {
    EXPECT_NEAR(with_scale[equation], without_scale[equation], kTolerance * largest) << "equation " << equation;
  }
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::pressure
