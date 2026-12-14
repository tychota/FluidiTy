#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <random>
#include <span>
#include <utility>
#include <vector>

#include "fluidity/base/mat3.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_equations_steps.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/testing/box_scenes.h"
#include "fluidity/pressure/testing/held_values.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

// clang-tidy: a test expands one branch for each EXPECT_ macro, so a loop of checks counts as complex.
// NOLINTBEGIN(readability-function-cognitive-complexity)

constexpr double kSymmetryTolerance = 1e-12;  // Relative to the larger of |x.A y| and the sum of the |terms|.
// Pa, of the cells of 0.05 m: a full cell of 0.05 m has a squeeze allowance of 1.25e-7 m3/(Pa s); a cut or surface
// cell has less, in proportion to its filled volume.
constexpr double kSqueezableStiffness = 1e6;
constexpr double kPressureRange = 1000.0;  // Pa, the random pressures lie in [-1000, 1000].
constexpr std::size_t kPairCount = 20;
constexpr std::uint64_t kSeed = 33;

// The inverse of a symmetric 3 x 3 matrix by its adjugate: an independent route from the Cholesky factor of G.
Mat3 ComputeInverseByAdjugate(Mat3 matrix) {
  const double determinant = math::Determinant(matrix);
  const Mat3 cofactors = {
      .xx = (matrix.yy * matrix.zz) - (matrix.yz * matrix.zy),
      .xy = (matrix.xz * matrix.zy) - (matrix.xy * matrix.zz),
      .xz = (matrix.xy * matrix.yz) - (matrix.xz * matrix.yy),
      .yx = (matrix.yz * matrix.zx) - (matrix.yx * matrix.zz),
      .yy = (matrix.xx * matrix.zz) - (matrix.xz * matrix.zx),
      .yz = (matrix.xz * matrix.yx) - (matrix.xx * matrix.yz),
      .zx = (matrix.yx * matrix.zy) - (matrix.yy * matrix.zx),
      .zy = (matrix.xy * matrix.zx) - (matrix.xx * matrix.zy),
      .zz = (matrix.xx * matrix.yy) - (matrix.xy * matrix.yx),
  };
  return cofactors * (1.0 / determinant);
}

double ComputeDotProduct(Vec3 left, Vec3 right) {
  return (left.x * right.x) + (left.y * right.y) + (left.z * right.z);
}

// The push sums of `vector`, summed in the sorted order of the pushes.
struct Sums {
  Vec3 force{};
  Vec3 torque{};
};

Sums ComputeSumsByHand(std::span<const FreeSolidPush> pushes, const std::vector<double>& vector) {
  Sums sums;
  for (const FreeSolidPush& push : pushes) {
    const double pressure = vector[push.equation_index];
    sums.force = sums.force + (push.force_per_pressure * pressure);
    sums.torque = sums.torque + (push.torque_per_pressure * pressure);
  }
  return sums;
}

// The fixture: the mixed-size scene with the cells of 0.05 m given a finite bulk stiffness (kSqueezableStiffness) and
// the cells of 0.1 m left at +infinity, so some equations have a squeeze term and some have none, beside the 3 pushes
// of its one free solid.
class EquationsSymmetricAndPositive : public testing::Test {
 protected:
  void SetUp() override {
    auto builtscene = BuildMixedSizeScene(RunOn::kCpu, {.x = 4, .y = 4, .z = 4}, 0.0);
    ASSERT_TRUE(builtscene.has_value());
    scene = std::move(*builtscene);
    const grid::GridTables tables = scene->test_grid.grid.tables(RunOn::kCpu);
    const std::uint32_t cell_place_count = tables.block_count * static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
    std::uint32_t squeezable_cells = 0;
    for (std::uint32_t place = 0; place < cell_place_count; ++place) {
      const grid::CellBlockIndex block = grid::ToCellBlockIndex(grid::CellPlaceIndex{.value = place});
      const double width = grid::ComputeCellWidth(tables.frame, grid::ToSizeLevel(tables, block));
      if (width < 0.07) {
        scene->arrays.bulk_stiffness.data()[place] = kSqueezableStiffness;
        ++squeezable_cells;
      }
    }
    ASSERT_GT(squeezable_cells, 0U);
    built = BuildPressureEquations(scene->inputs(), *scene->held.buffers);
    ASSERT_TRUE(built.has_value());
    ASSERT_EQ(built->equation_count, 92U);
    ASSERT_EQ(built->connection_count, 340U);
    ASSERT_EQ(scene->arrays.free_solid_pushes.size(), 3U);
  }

  // The product A y of the equations with `vector` (indexed by equation index), matrix row by matrix row in the
  // design's order.
  [[nodiscard]] std::vector<double> ComputeProduct(const std::vector<double>& vector) const {
    const EquationArrays& arrays = *built->arrays;
    const auto pushes = std::span<const FreeSolidPush>(scene->arrays.free_solid_pushes);
    ComputeFreeSolidPushSums(
        pushes.data(),
        static_cast<std::uint32_t>(pushes.size()),
        arrays.free_solid_count,
        vector.data(),
        arrays.free_solid_push_sums
    );
    std::vector<double> product(built->equation_count, 0.0);
    for (std::uint32_t equation = 0; equation < built->equation_count; ++equation) {
      const double solid_term = ComputeFreeSolidTermOfRow(
          pushes.data(),
          static_cast<std::uint32_t>(pushes.size()),
          arrays.guided_inverse_masses,
          arrays.free_solid_push_sums,
          built->step_duration,
          equation
      );
      product[equation] = ComputeRowOfProduct(arrays, equation, vector.data(), solid_term);
    }
    return product;
  }

  // The sum of |x_e| times the absolute value of each term of matrix row e of A y: the scale of the rounding of x.A y.
  // clang-tidy: the two vectors are x and y of x.A y, in that order.
  // NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
  [[nodiscard]] double ComputeTermScale(const std::vector<double>& x, const std::vector<double>& y) const {
    const EquationArrays& arrays = *built->arrays;
    const auto pushes = std::span<const FreeSolidPush>(scene->arrays.free_solid_pushes);
    ComputeFreeSolidPushSums(
        pushes.data(),
        static_cast<std::uint32_t>(pushes.size()),
        arrays.free_solid_count,
        y.data(),
        arrays.free_solid_push_sums
    );
    double scale = 0.0;
    for (std::uint32_t equation = 0; equation < built->equation_count; ++equation) {
      double row_scale = std::abs(arrays.cell_equations[equation].squeeze_allowance * y[equation]);
      for (std::uint32_t index = 0; index < built->connection_count; ++index) {
        const CellConnection& connection = arrays.connections[index];
        const bool is_low = connection.equation_low == equation;
        const bool is_high = connection.equation_high == equation;
        if (!is_low && !is_high) {
          continue;
        }
        const std::uint32_t other = is_low ? connection.equation_high : connection.equation_low;
        const double other_pressure = other == kNoEquation ? 0.0 : y[other];
        row_scale += std::abs(connection.flow_per_pressure * (y[equation] - other_pressure));
      }
      row_scale += std::abs(ComputeFreeSolidTermOfRow(
          pushes.data(),
          static_cast<std::uint32_t>(pushes.size()),
          arrays.guided_inverse_masses,
          arrays.free_solid_push_sums,
          built->step_duration,
          equation
      ));
      scale += std::abs(x[equation]) * row_scale;
    }
    return scale;
  }

  static double ComputeInnerProduct(const std::vector<double>& left, const std::vector<double>& right) {
    double sum = 0.0;
    for (std::size_t index = 0; index < left.size(); ++index) {
      sum += left[index] * right[index];
    }
    return sum;
  }

  [[nodiscard]] std::vector<double> DrawPressures(std::mt19937_64& generator) const {
    std::uniform_real_distribution<double> distribution(-kPressureRange, kPressureRange);
    std::vector<double> pressures(built->equation_count, 0.0);
    for (double& pressure : pressures) {
      pressure = distribution(generator);
    }
    return pressures;
  }

  std::unique_ptr<EquationScene> scene;
  std::expected<PressureEquations, PressureFailure> built = std::unexpected(PressureFailure{});
};

TEST_F(EquationsSymmetricAndPositive, RandomPairs_GiveASymmetricPositiveForm) {
  std::mt19937_64 generator(kSeed);  // NOLINT(bugprone-random-generator-seed): the fixed seed is the point.
  for (std::size_t pair = 0; pair < kPairCount; ++pair) {
    const std::vector<double> x = DrawPressures(generator);
    const std::vector<double> y = DrawPressures(generator);
    const double x_a_y = ComputeInnerProduct(x, ComputeProduct(y));
    const double y_a_x = ComputeInnerProduct(y, ComputeProduct(x));
    const double scale = std::max(std::abs(x_a_y), ComputeTermScale(x, y));
    EXPECT_NEAR(x_a_y, y_a_x, kSymmetryTolerance * scale) << "pair " << pair;
    EXPECT_GE(ComputeInnerProduct(x, ComputeProduct(x)), 0.0) << "pair " << pair;
    EXPECT_GE(ComputeInnerProduct(y, ComputeProduct(y)), 0.0) << "pair " << pair;
  }
}

// A box of 4 x 4 x 4 cells of 0.05 m with a sealed chamber (the 4 cells x, y in {0, 1}, z = 0: nothing to squeeze, no
// air) and a second body of 1 cell open to air ((3,3,2) liquid, (3,3,3) air), written by hand. The pieces between two
// cells that are not solid are open, all over. The equations have no free solid.
class SealedChamberScene : public testing::Test {
 protected:
  static constexpr double kWidth = 0.05;  // m.

  void SetUp() override {
    auto built_grid = BuildBoxGrid(RunOn::kCpu, {.x = 0.0, .y = 0.0, .z = 0.0}, kWidth, {.x = 4, .y = 4, .z = 4});
    ASSERT_TRUE(built_grid.has_value());
    test_grid = std::make_unique<grid::TestGrid>(std::move(*built_grid));
    auto built_snapshot = BuildEmptySnapshot(test_grid->grid, 1e-3, 3);
    auto built_arrays = BuildEquationSceneArrays(test_grid->grid);
    auto built_held = BuildHeldPressureBuffers(
        {
            .max_cells = 64,
            .max_face_pieces = 240,
            .max_corners = 125,
            .max_air_pockets = 8,
            .max_free_solids = 3,
            .max_free_solid_pushes = 64,
            .size_level_count = 1,
        },
        RunOn::kCpu
    );
    ASSERT_TRUE(built_snapshot.has_value() && built_arrays.has_value() && built_held.has_value());
    snapshot = std::move(*built_snapshot);
    arrays = std::move(*built_arrays);
    held = std::move(*built_held);
    const grid::GridTables tables = test_grid->grid.tables(RunOn::kCpu);
    const auto place_of = [&tables](int x, int y, int z) {
      return grid::FindCellPlace(tables, grid::ToCellId(grid::SizeLevel{0}, {.x = x, .y = y, .z = z})).value;
    };
    const double volume = kWidth * kWidth * kWidth;
    const auto make = [&](std::uint32_t place, CellContent content) {
      snapshot.stored->cells.data()[place] = {
          .filled_volume = content == CellContent::kLiquid ? volume : 0.0,
          .air_volume = content == CellContent::kAir ? volume : 0.0,
          .open_volume = volume,
          .content = content,
      };
    };
    for (int y = 0; y < 2; ++y) {
      for (int x = 0; x < 2; ++x) {
        make(place_of(x, y, 0), CellContent::kLiquid);
        chamber_places.push_back(place_of(x, y, 0));
      }
    }
    make(place_of(3, 3, 2), CellContent::kLiquid);
    make(place_of(3, 3, 3), CellContent::kAir);
    for (std::uint32_t place = 0; place < 240; ++place) {
      if (tables.face_piece_kinds[place] != grid::FacePieceKind::kBetweenCells) {
        continue;
      }
      const grid::FacePlaceIndex face{place};
      const CellContent low = snapshot.stored->cells.data()[grid::FindCellLow(tables, face).value].content;
      const CellContent high = snapshot.stored->cells.data()[grid::FindCellHigh(tables, face).value].content;
      const bool is_liquid_involved = low == CellContent::kLiquid || high == CellContent::kLiquid;
      const bool is_solid_involved = low == CellContent::kSolid || high == CellContent::kSolid;
      if (is_liquid_involved && !is_solid_involved) {
        const bool is_between_liquids = low == CellContent::kLiquid && high == CellContent::kLiquid;
        snapshot.stored->face_pieces.data()[place] = {
            .open_area = kWidth * kWidth,
            .pressure_distance = is_between_liquids ? kWidth : kWidth / 2,
        };
      }
    }
    built = BuildPressureEquations(arrays.inputs(test_grid->grid, snapshot.snapshot()), *held.buffers);
    ASSERT_TRUE(built.has_value());
  }

  std::unique_ptr<grid::TestGrid> test_grid;
  SnapshotArrays snapshot;
  EquationSceneArrays arrays;
  PressureBuffersHeld held;
  std::vector<std::uint32_t> chamber_places;  // Cell places of the sealed chamber.
  std::expected<PressureEquations, PressureFailure> built = std::unexpected(PressureFailure{});
};

// The quadratic form x . A x of a vector x by equation index: the sum over the equations of x[e] times the product of
// the matrix row of equation e (no free solid).
double
ComputeQuadraticForm(const EquationArrays& record, std::uint32_t equation_count, const std::vector<double>& pressures) {
  double sum = 0.0;
  for (std::uint32_t equation = 0; equation < equation_count; ++equation) {
    sum += pressures[equation] * ComputeRowOfProduct(record, equation, pressures.data(), 0.0);
  }
  return sum;
}

TEST_F(SealedChamberScene, ConstantOnTheSealedBlob_GivesZero) {
  ASSERT_EQ(built->equation_count, 5U);
  std::uint32_t sealed_count = 0;
  for (const PressureBlob& blob : built->blobs) {
    sealed_count += blob.blob_class == BlobClass::kSealed ? 1U : 0U;
  }
  ASSERT_EQ(sealed_count, 1U);
  const EquationArrays& record = *built->arrays;
  // x is 7 Pa on the cells of the chamber and 0 elsewhere.
  std::vector<double> constant(built->equation_count, 0.0);
  double flow_scale = 0.0;
  for (std::uint32_t equation = 0; equation < built->equation_count; ++equation) {
    const std::uint32_t place = record.cell_equations[equation].cell_index.value;
    if (std::ranges::find(chamber_places, place) != chamber_places.end()) {
      constant[equation] = 7.0;
      flow_scale += record.cell_equations[equation].own_weight * 49.0;
    }
  }
  ASSERT_GT(flow_scale, 0.0);
  for (std::uint32_t equation = 0; equation < built->equation_count; ++equation) {
    // Each matrix row of the chamber is zero: every connection of it has the same pressure at both ends.
    const std::uint32_t place = record.cell_equations[equation].cell_index.value;
    if (constant[equation] != 0.0) {
      EXPECT_NEAR(ComputeRowOfProduct(record, equation, constant.data(), 0.0), 0.0, kSymmetryTolerance * flow_scale)
          << "cell place " << place;
    }
  }
  EXPECT_NEAR(ComputeQuadraticForm(record, built->equation_count, constant), 0.0, kSymmetryTolerance * flow_scale);
}

TEST_F(SealedChamberScene, RandomVectors_GivePositive) {
  ASSERT_EQ(built->equation_count, 5U);
  const EquationArrays& record = *built->arrays;
  std::mt19937_64 generator(kSeed);  // NOLINT(bugprone-random-generator-seed): the fixed seed is the point.
  std::uniform_real_distribution<double> distribution(-kPressureRange, kPressureRange);
  for (std::size_t draw = 0; draw < kPairCount; ++draw) {
    std::vector<double> x(built->equation_count, 0.0);
    for (double& value : x) {
      value = distribution(generator);
    }
    EXPECT_GT(ComputeQuadraticForm(record, built->equation_count, x), 0.0) << "draw " << draw;
  }
}

// The free solid's part of x.A y, from the inputs alone: dt (F_x . F_y / mass + T_x . inertia^-1 T_y), with the inertia
// inverted by an adjugate and the pushes summed in their sorted order.
double ComputeSolidPartFromInputs(
    const EquationScene& scene,
    double step_duration,
    const std::vector<double>& x,
    const std::vector<double>& y,
    bool has_inertia
) {
  const std::span<const FreeSolidPush> pushes(scene.arrays.free_solid_pushes);
  const FreeSolidInertia& solid = scene.arrays.free_solids[0];
  const Sums sums_x = ComputeSumsByHand(pushes, x);
  const Sums sums_y = ComputeSumsByHand(pushes, y);
  const Mat3 inertia_inverse = has_inertia ? ComputeInverseByAdjugate(solid.inertia_at_start) : kIdentity;
  const double mass = has_inertia ? solid.mass : 1.0;
  return step_duration
      * ((ComputeDotProduct(sums_x.force, sums_y.force) / mass)
         + ComputeDotProduct(sums_x.torque, inertia_inverse * sums_y.torque));
}

TEST_F(EquationsSymmetricAndPositive, SolidTerm_MatchesMassAndInertiaOfTheInputs) {
  std::mt19937_64 generator(kSeed);  // NOLINT(bugprone-random-generator-seed): the fixed seed is the point.
  const EquationArrays& arrays = *built->arrays;
  const auto pushes = std::span<const FreeSolidPush>(scene->arrays.free_solid_pushes);
  for (std::size_t pair = 0; pair < kPairCount; ++pair) {
    const std::vector<double> x = DrawPressures(generator);
    const std::vector<double> y = DrawPressures(generator);
    // The solid's part of x.A y from the build: the sum over the equations of x_e times the equation's solid term.
    ComputeFreeSolidPushSums(
        pushes.data(),
        static_cast<std::uint32_t>(pushes.size()),
        arrays.free_solid_count,
        y.data(),
        arrays.free_solid_push_sums
    );
    double from_equations = 0.0;
    for (std::uint32_t equation = 0; equation < built->equation_count; ++equation) {
      from_equations += x[equation]
          * ComputeFreeSolidTermOfRow(
                            pushes.data(),
                            static_cast<std::uint32_t>(pushes.size()),
                            arrays.guided_inverse_masses,
                            arrays.free_solid_push_sums,
                            built->step_duration,
                            equation
          );
    }
    const double reference = ComputeSolidPartFromInputs(*scene, built->step_duration, x, y, true);
    const double without_inertia = ComputeSolidPartFromInputs(*scene, built->step_duration, x, y, false);
    EXPECT_NEAR(from_equations, reference, kSymmetryTolerance * std::abs(reference)) << "pair " << pair;
    // The check has teeth: a term with G = identity (no mass, no inertia) is far from the reference.
    EXPECT_GT(std::abs(without_inertia - reference), 1e-3 * std::abs(reference)) << "pair " << pair;
  }
}

// ---- Blocking-material faces and a sealed gas blob in the same equations ----

constexpr double kFaceArea = 1e-3;  // m2, the blocked area of each material face of the coupled scenes.
constexpr double kFaceMass = 0.5;  // kg.
constexpr double kBlobVolume = 1e-3;  // m3 of the sealed gas blob of the coupled scenes.

// The mixed-size scene with room for 16 faces and 4 blobs, in which a test lists blocking-material faces (two between
// two equation cells, four with one solved end) and a sealed gas blob (the air cells of even place at the surface
// connections; the odd ones stay at atmosphere), and builds the equations with either or both.
class EquationsWithCoupling : public testing::Test {
 protected:
  void SetUp() override {
    auto built_scene = BuildMixedSizeScene(
        RunOn::kCpu,
        {.x = 4, .y = 4, .z = 4},
        0.0,
        {.max_blocking_material_faces = 16, .max_sealed_gas_blobs = 4}
    );
    ASSERT_TRUE(built_scene.has_value());
    scene = std::move(*built_scene);
    const grid::GridTables tables = scene->test_grid.grid.tables(RunOn::kCpu);
    const std::uint32_t cell_place_count = tables.block_count * static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
    for (std::uint32_t place = 0; place < cell_place_count; ++place) {
      const grid::CellBlockIndex block = grid::ToCellBlockIndex(grid::CellPlaceIndex{.value = place});
      if (grid::ComputeCellWidth(tables.frame, grid::ToSizeLevel(tables, block)) < 0.07) {
        scene->arrays.bulk_stiffness.data()[place] = kSqueezableStiffness;
      }
    }
    // The plain build tells which pieces are connections between two equations and which have an air end.
    const auto plain = BuildPressureEquations(scene->inputs(), *scene->held.buffers);
    ASSERT_TRUE(plain.has_value());
    const PressureArrays& arrays = ToPressureArrays(*scene->held.buffers);
    std::vector<std::uint32_t> inner_pieces;
    std::vector<std::uint32_t> air_end_pieces;
    std::vector<std::uint32_t> blob_cells;
    for (std::uint32_t index = 0; index < plain->connection_count; ++index) {
      const CellConnection& connection = arrays.connections.data()[index];
      const std::uint32_t piece = connection.face_piece_index.value;
      if (connection.equation_low != kNoEquation && connection.equation_high != kNoEquation) {
        inner_pieces.push_back(piece);
        continue;
      }
      air_end_pieces.push_back(piece);
      const std::uint32_t air_cell = connection.equation_low == kNoEquation
          ? grid::FindCellLow(tables, connection.face_piece_index).value
          : grid::FindCellHigh(tables, connection.face_piece_index).value;
      if (air_cell != grid::kNoIndex && air_cell % 2 == 0) {
        blob_cells.push_back(air_cell);
      }
    }
    ASSERT_GT(inner_pieces.size(), 30U);
    ASSERT_GT(air_end_pieces.size(), 12U);
    ASSERT_GT(blob_cells.size(), 2U);
    std::vector<std::uint32_t> chosen = {inner_pieces[3], inner_pieces[20]};
    for (const std::uint32_t position : {0U, 3U, 6U, 9U}) {
      chosen.push_back(air_end_pieces[position]);
    }
    std::ranges::sort(chosen);
    for (const std::uint32_t piece : chosen) {
      faces.push_back({
          .face_piece_index = {.value = piece},
          .material_set = 0,
          .blocked_area = kFaceArea,
          .face_mass = kFaceMass,
          .velocity_before_pressure = 0.01,
          .coverage_volume_rate = 0.0,
      });
    }
    blob_of_cell = BuildHeldCellValuesOnHeap<std::uint32_t>(scene->test_grid.grid, kNoBlob);
    gas_background = BuildHeldCellValuesOnHeap<double>(scene->test_grid.grid, 0.0);
    ASSERT_TRUE(blob_of_cell != nullptr && gas_background != nullptr);
    for (const std::uint32_t air_cell : blob_cells) {
      blob_of_cell->values.data()[air_cell] = 0;
      gas_background->values.data()[air_cell] = 2.0 + (0.1 * static_cast<double>(air_cell));
    }
    blobs.push_back({
        .first_cell_index = {.value = blob_cells.front()},
        .gas_volume = kBlobVolume,
        .background_pressure = 101325.0,
        .heat_ratio = 1.4,
        .pressure_above_atmosphere = 5.0,
        .heat_volume_rate = 1e-7,
        .boundary_volume_rate = 0.0,
    });
  }

  // Builds the equations with the faces and the blob that the flags ask for.
  bool Prepare(bool has_faces, bool has_blob) {
    EquationInputs inputs = scene->inputs();
    if (has_faces) {
      inputs.blocking_material_faces = std::span<const BlockingMaterialFace>(faces);
    }
    if (has_blob) {
      inputs.sealed_gas_blobs = std::span<const SealedGasBlob>(blobs);
      inputs.sealed_gas_blob_of_cell = &blob_of_cell->values;
      inputs.gas_pressure_above_background = &gas_background->values;
    }
    built = BuildPressureEquations(inputs, *scene->held.buffers);
    return built.has_value();
  }

  // The product A y of the equations with `vector` (by equation index): the operator of the build, the free solid and
  // the blob's rank-one term.
  [[nodiscard]] std::vector<double> ComputeProduct(const std::vector<double>& vector) const {
    const EquationArrays& arrays = *built->arrays;
    const auto pushes = std::span<const FreeSolidPush>(scene->arrays.free_solid_pushes);
    ComputeFreeSolidPushSums(
        pushes.data(),
        static_cast<std::uint32_t>(pushes.size()),
        arrays.free_solid_count,
        vector.data(),
        arrays.free_solid_push_sums
    );
    std::vector<double> product(built->equation_count, 0.0);
    for (std::uint32_t equation = 0; equation < built->equation_count; ++equation) {
      const double solid_term = ComputeFreeSolidTermOfRow(
          pushes.data(),
          static_cast<std::uint32_t>(pushes.size()),
          arrays.guided_inverse_masses,
          arrays.free_solid_push_sums,
          built->step_duration,
          equation
      );
      product[equation] = ComputeRowOfProduct(arrays, equation, vector.data(), solid_term)
          + ComputeSealedGasTermOfRow(arrays, equation, vector.data());
    }
    return product;
  }

  [[nodiscard]] std::vector<double> DrawPressures(std::mt19937_64& generator) const {
    std::uniform_real_distribution<double> distribution(-kPressureRange, kPressureRange);
    std::vector<double> pressures(built->equation_count, 0.0);
    for (double& pressure : pressures) {
      pressure = distribution(generator);
    }
    return pressures;
  }

  // The scale of the rounding of x.A y: the sum over the equations of |x_e| times a bound of the terms of matrix row e
  // (twice the own weight times the largest |y|, which holds every g of the matrix row, plus the free solid's term).
  // clang-tidy: the two vectors are x and y of x.A y, in that order.
  // NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
  [[nodiscard]] double ComputeTermScale(const std::vector<double>& x, const std::vector<double>& y) const {
    double largest_y = 0.0;
    for (const double value : y) {
      largest_y = std::max(largest_y, std::abs(value));
    }
    const EquationArrays& arrays = *built->arrays;
    double scale = 0.0;
    for (std::uint32_t equation = 0; equation < built->equation_count; ++equation) {
      scale += std::abs(x[equation]) * 2.0 * arrays.cell_equations[equation].own_weight * largest_y;
    }
    return scale;
  }

  static double ComputeInnerProduct(const std::vector<double>& left, const std::vector<double>& right) {
    double sum = 0.0;
    for (std::size_t index = 0; index < left.size(); ++index) {
      sum += left[index] * right[index];
    }
    return sum;
  }

  // Checks x.A y = y.A x and x.A x >= 0 on random pairs, with the solid's term (bounded as the plain fixture does).
  void ExpectSymmetricAndPositive() {
    std::mt19937_64 generator(kSeed);  // NOLINT(bugprone-random-generator-seed): the fixed seed is the point.
    for (std::size_t pair = 0; pair < kPairCount; ++pair) {
      const std::vector<double> x = DrawPressures(generator);
      const std::vector<double> y = DrawPressures(generator);
      const double x_a_y = ComputeInnerProduct(x, ComputeProduct(y));
      const double y_a_x = ComputeInnerProduct(y, ComputeProduct(x));
      // The free solid's term is symmetric by construction; its size is a few times the largest push term.
      const double scale = std::max(std::abs(x_a_y), ComputeTermScale(x, y)) * 4.0;
      EXPECT_NEAR(x_a_y, y_a_x, kSymmetryTolerance * scale) << "pair " << pair;
      EXPECT_GE(ComputeInnerProduct(x, ComputeProduct(x)), -kSymmetryTolerance * ComputeTermScale(x, x))
          << "pair " << pair;
    }
  }

  std::unique_ptr<EquationScene> scene;
  std::vector<BlockingMaterialFace> faces;
  std::unique_ptr<HeldCellValues<std::uint32_t>> blob_of_cell;
  std::unique_ptr<HeldCellValues<double>> gas_background;
  std::vector<SealedGasBlob> blobs;
  std::expected<PressureEquations, PressureFailure> built = std::unexpected(PressureFailure{});
};

TEST_F(EquationsWithCoupling, SymmetricAndPositiveWithMaterialFaces) {
  ASSERT_TRUE(Prepare(true, false));
  ASSERT_EQ(built->blocking_material_face_count, 6U);
  ExpectSymmetricAndPositive();
}

TEST_F(EquationsWithCoupling, SymmetricAndPositiveWithSealedBlob) {
  ASSERT_TRUE(Prepare(false, true));
  ASSERT_EQ(built->sealed_gas_blob_count, 1U);
  ExpectSymmetricAndPositive();
}

TEST_F(EquationsWithCoupling, SymmetricAndPositiveWithMaterialFacesAndSealedBlob) {
  ASSERT_TRUE(Prepare(true, true));
  ASSERT_EQ(built->blocking_material_face_count, 6U);
  ASSERT_EQ(built->sealed_gas_blob_count, 1U);
  ExpectSymmetricAndPositive();
}

// ---- The elimination of a sealed gas blob is the Schur complement ----

TEST(BuildPressureEquations, SealedBlobElimination_EqualsSchurProduct) {
  std::unique_ptr<SealedGasColumn> column = BuildSealedGasColumn();
  ASSERT_NE(column, nullptr);
  const auto built = BuildPressureEquations(column->inputs(), *column->scene->held.buffers);
  ASSERT_TRUE(built.has_value());
  ASSERT_EQ(built->equation_count, 20U);
  ASSERT_EQ(built->sealed_gas_blob_count, 1U);
  const EquationArrays& record = *built->arrays;

  // The data of the column, by hand: g of each of the four pieces to the gas, the divisor and the blob's right side.
  const double width = 0.05;
  const double piece_area = width * width;
  const double step = built->step_duration;
  const double weight = piece_area * (step / (1000.0 * (width / 2)));
  const double allowance = (4 * width * width * width) / (1.4 * 101325.0 * step);
  const double divisor = allowance + (4 * weight);
  const double flow = (piece_area * 0.02) + 1e-6;
  const double reference = (0.3 * 1.5) + 12.0;
  const double blob_right_side = (4 * flow) + 1e-7 + 2e-7 + (allowance * 15.0) - (4 * weight * reference);
  EXPECT_NEAR(record.sealed_gas_divisors[0], divisor, 1e-13 * divisor);
  EXPECT_NEAR(record.sealed_gas_right_sides[0], blob_right_side, 1e-13 * std::abs(blob_right_side));

  // g of each equation: weight for the cells of the top layer, 0 below, found from the connections.
  std::vector<double> gas_weight(built->equation_count, 0.0);
  for (std::uint32_t index = 0; index < built->connection_count; ++index) {
    const CellConnection& connection = record.connections[index];
    if (connection.equation_low != kNoEquation && connection.equation_high != kNoEquation) {
      continue;
    }
    const std::uint32_t equation = ComputeLiquidEquationOfConnection(connection);
    gas_weight[equation] += connection.flow_per_pressure;
  }
  std::uint32_t top_cells = 0;
  for (const double value : gas_weight) {
    top_cells += value != 0.0 ? 1U : 0U;
    EXPECT_TRUE(value == 0.0 || std::abs(value - weight) < 1e-13 * weight);
  }
  ASSERT_EQ(top_cells, 4U);

  // The cells' own matrix, from the connections between two equations and the own weights (the blob's g counted once).
  std::mt19937_64 generator(kSeed);  // NOLINT(bugprone-random-generator-seed): the fixed seed is the point.
  std::uniform_real_distribution<double> distribution(-kPressureRange, kPressureRange);
  for (std::size_t draw = 0; draw < kPairCount; ++draw) {
    std::vector<double> x(built->equation_count, 0.0);
    for (double& value : x) {
      value = distribution(generator);
    }
    std::vector<double> cell_product(built->equation_count, 0.0);
    std::vector<double> row_scale(built->equation_count, 0.0);
    for (std::uint32_t equation = 0; equation < built->equation_count; ++equation) {
      cell_product[equation] = record.cell_equations[equation].own_weight * x[equation];
      row_scale[equation] = record.cell_equations[equation].own_weight * std::abs(x[equation]);
    }
    for (std::uint32_t index = 0; index < built->connection_count; ++index) {
      const CellConnection& connection = record.connections[index];
      if (connection.equation_low == kNoEquation || connection.equation_high == kNoEquation) {
        continue;
      }
      cell_product[connection.equation_low] -= connection.flow_per_pressure * x[connection.equation_high];
      cell_product[connection.equation_high] -= connection.flow_per_pressure * x[connection.equation_low];
      row_scale[connection.equation_low] += connection.flow_per_pressure * std::abs(x[connection.equation_high]);
      row_scale[connection.equation_high] += connection.flow_per_pressure * std::abs(x[connection.equation_low]);
    }
    double gas_sum = 0.0;
    double gas_scale = 0.0;
    for (std::uint32_t equation = 0; equation < built->equation_count; ++equation) {
      gas_sum += gas_weight[equation] * x[equation];
      gas_scale += gas_weight[equation] * std::abs(x[equation]);
    }
    for (std::uint32_t equation = 0; equation < built->equation_count; ++equation) {
      const double expected = cell_product[equation] - (gas_weight[equation] * gas_sum / divisor);
      const double actual =
          ComputeRowOfProduct(record, equation, x.data(), 0.0) + ComputeSealedGasTermOfRow(record, equation, x.data());
      const double scale = row_scale[equation] + (gas_weight[equation] * gas_scale / divisor);
      EXPECT_NEAR(actual, expected, 1e-13 * scale) << "draw " << draw << " equation " << equation;
    }
  }

  // The right side: the cells' own right side plus g r / D.
  for (std::uint32_t equation = 0; equation < built->equation_count; ++equation) {
    const CellEquation& cell = record.cell_equations[equation];
    const double cells_only = cell.added_volume_rate + cell.flow_imbalance_before_pressure
        + (cell.squeeze_allowance * cell.carried_pressure) + (gas_weight[equation] * reference);
    const double expected = cells_only + (gas_weight[equation] * blob_right_side / divisor);
    const double actual = ComputeRightHandSideOfRow(record, equation);
    const double scale = std::abs(cells_only) + std::abs(gas_weight[equation] * blob_right_side / divisor);
    EXPECT_NEAR(actual, expected, 1e-13 * scale + 1e-30) << "equation " << equation;
  }
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::pressure
