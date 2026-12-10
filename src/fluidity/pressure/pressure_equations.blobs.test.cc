// The blobs of the pressure equations: labels, classes, totals, the sealed check, ApplyAddedVolumeRate and
// ComputeBlobOfCell. Unit tests of BuildPressureEquations (blobs part), the box scenes are written by hand.

#include "fluidity/pressure/pressure_equations.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <memory>
#include <span>
#include <utility>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/memory_count.h"
#include "fluidity/base/run_memory.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations_steps.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_status_record.h"
#include "fluidity/pressure/testing/box_scenes.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

// clang-tidy: a test expands one branch for each EXPECT_ macro, so a loop of checks counts as complex.
// NOLINTBEGIN(readability-function-cognitive-complexity)

constexpr double kTolerance = 1e-12;  // Relative.
constexpr double kPushSpeed = 0.1;  // m/s, the speed of the driven side.
constexpr double kPushRate = kPushSpeed * 16 * kBoxPieceArea;  // m3/s: 0.1 m/s over the 0.4 x 0.4 m2 side.
constexpr double kBoxVolume = 64 * kBoxCellVolume;  // m3, the full box of 4 x 4 x 4 cells.

std::uint64_t ReadBuildNumber(const PressureBuffers& buffers) {
  return ToPressureArrays(buffers).equations_build_number;
}

// The place of the face piece between two cells whose high cell is the cell at `high_cell_place`.
std::uint32_t FindFacePlaceBelowCell(const BoxScene& scene, std::uint32_t high_cell_place) {
  const grid::GridTables grid_tables = scene.tables();
  for (std::uint32_t place = 0; place < scene.block_count * grid::kFacePlacesPerBlock; ++place) {
    if (grid_tables.face_piece_kinds[place] != grid::FacePieceKind::kBetweenCells) {
      continue;
    }
    if (grid::FindCellHigh(grid_tables, grid::FacePlaceIndex{place}).value == high_cell_place) {
      return place;
    }
  }
  return grid::kNoIndex;
}

// ---- Classes, totals, labels ----

TEST(BlobClasses, OneOfEachClass_AreOrderedByFirstCell) {
  ThreeBodies bodies = BuildThreeBodies();
  ASSERT_NE(bodies.scene, nullptr);
  BoxScene& scene = *bodies.scene;
  // The rates let the sealed body carry a rate it cannot absorb; the other two carry some too, and report 0.
  const std::array<double, 3> sealed_rates = {3e-7, -1e-7, 4e-7};
  for (std::size_t index = 0; index < 3; ++index) {
    scene.arrays.added_volume_rate.data()[scene.PlaceOf(bodies.sealed[index])] = sealed_rates[index];
  }
  scene.arrays.added_volume_rate.data()[scene.PlaceOf(bodies.open[0])] = 5e-7;
  scene.arrays.added_volume_rate.data()[scene.PlaceOf(bodies.squeezable[0])] = 6e-7;
  EquationInputs inputs = scene.inputs();
  inputs.sealed_blob_check = SealedBlobCheck::kWhenRatesApplied;
  const auto built = BuildPressureEquations(inputs, *scene.held.buffers);
  ASSERT_TRUE(built.has_value());
  ASSERT_EQ(built->blobs.size(), 3U);
  EXPECT_EQ(built->equation_count, 7U);

  struct Expected {
    std::uint32_t first_place;
    BlobClass blob_class;
    double filled_volume;
    double incompatible_volume_rate;
  };
  std::vector<Expected> expected = {
      {
          .first_place = FindLowestPlace(scene, bodies.open),
          .blob_class = BlobClass::kHasReferencePressure,
          .filled_volume = 2 * kBoxCellVolume,
          .incompatible_volume_rate = 0.0,
      },
      {
          .first_place = FindLowestPlace(scene, bodies.squeezable),
          .blob_class = BlobClass::kCanBeSqueezed,
          .filled_volume = 2 * kBoxCellVolume,
          .incompatible_volume_rate = 0.0,
      },
      {
          .first_place = FindLowestPlace(scene, bodies.sealed),
          .blob_class = BlobClass::kSealed,
          .filled_volume = 3 * kBoxCellVolume,
          .incompatible_volume_rate = 6e-7,
      },
  };
  std::ranges::sort(expected, {}, &Expected::first_place);
  for (std::size_t blob = 0; blob < 3; ++blob) {
    const PressureBlob& actual = built->blobs[blob];
    EXPECT_EQ(actual.first_cell_index.value, expected[blob].first_place) << "blob " << blob;
    EXPECT_EQ(actual.blob_class, expected[blob].blob_class) << "blob " << blob;
    EXPECT_NEAR(actual.filled_volume, expected[blob].filled_volume, expected[blob].filled_volume * kTolerance);
    EXPECT_NEAR(actual.incompatible_volume_rate, expected[blob].incompatible_volume_rate, 6e-7 * kTolerance)
        << "blob " << blob;
    EXPECT_EQ(actual.pressure_offset, 0.0);
  }
  // The blobs live in the buffers, and each equation names its blob.
  const PressureArrays& arrays = ToPressureArrays(*scene.held.buffers);
  EXPECT_EQ(built->blobs.data(), arrays.blobs.data());
  for (std::uint32_t equation = 0; equation < built->equation_count; ++equation) {
    const CellEquation& cell = arrays.cell_equations.data()[equation];
    ASSERT_LT(cell.blob_index, built->blobs.size());
    EXPECT_LE(built->blobs[cell.blob_index].first_cell_index.value, cell.cell_index.value);
  }
}

TEST(BlobClasses, SqueezableWithAnImbalance_ReportsNoIncompatibleRate) {
  ThreeBodies bodies = BuildThreeBodies();
  ASSERT_NE(bodies.scene, nullptr);
  BoxScene& scene = *bodies.scene;
  scene.arrays.added_volume_rate.data()[scene.PlaceOf(bodies.squeezable[0])] = 9e-3;
  const auto built = BuildPressureEquations(scene.inputs(), *scene.held.buffers);
  ASSERT_TRUE(built.has_value());
  for (const PressureBlob& blob : built->blobs) {
    EXPECT_EQ(blob.incompatible_volume_rate, 0.0);
  }
}

TEST(BlobClasses, CellsThatPushTheSameFreeSolid_AreOneBlob) {
  ThreeBodies bodies = BuildThreeBodies();
  ASSERT_NE(bodies.scene, nullptr);
  BoxScene& scene = *bodies.scene;
  scene.arrays.free_solids = {BuildTurnedBoxInertia(), BuildTurnedBoxInertia()};
  const std::uint32_t open_equation = scene.EquationIndexOf(scene.PlaceOf(bodies.open[1]));
  const std::uint32_t squeezable_equation = scene.EquationIndexOf(scene.PlaceOf(bodies.squeezable[0]));
  const std::uint32_t sealed_equation = scene.EquationIndexOf(scene.PlaceOf(bodies.sealed[0]));
  const Vec3 force = {.x = 0.01, .y = 0.0, .z = 0.02};
  const Vec3 torque = {.x = 0.0, .y = 0.001, .z = 0.0};
  // Solid 0 is pushed by the open body and by the squeezable body; solid 1 only by the sealed body.
  scene.arrays.free_solid_pushes = {
      {
          .solid_index = 0,
          .equation_index = std::min(open_equation, squeezable_equation),
          .force_per_pressure = force,
          .torque_per_pressure = torque,
      },
      {
          .solid_index = 0,
          .equation_index = std::max(open_equation, squeezable_equation),
          .force_per_pressure = force,
          .torque_per_pressure = torque,
      },
      {
          .solid_index = 1,
          .equation_index = sealed_equation,
          .force_per_pressure = force,
          .torque_per_pressure = torque,
      },
  };
  const auto built = BuildPressureEquations(scene.inputs(), *scene.held.buffers);
  ASSERT_TRUE(built.has_value());
  ASSERT_EQ(built->blobs.size(), 2U);
  const std::uint32_t joined_first =
      std::min(FindLowestPlace(scene, bodies.open), FindLowestPlace(scene, bodies.squeezable));
  EXPECT_EQ(built->blobs[0].first_cell_index.value, std::min(joined_first, FindLowestPlace(scene, bodies.sealed)));
  const PressureBlob& joined =
      built->blobs[0].first_cell_index.value == joined_first ? built->blobs[0] : built->blobs[1];
  EXPECT_EQ(joined.first_cell_index.value, joined_first);
  EXPECT_EQ(joined.blob_class, BlobClass::kHasReferencePressure);
  EXPECT_NEAR(joined.filled_volume, 4 * kBoxCellVolume, 4 * kBoxCellVolume * kTolerance);

  // With the squeezable body on solid 1 instead, the sealed body and it are joined, and the open body is alone.
  scene.arrays.free_solid_pushes = {
      {
          .solid_index = 0,
          .equation_index = open_equation,
          .force_per_pressure = force,
          .torque_per_pressure = torque,
      },
      {
          .solid_index = 1,
          .equation_index = std::min(squeezable_equation, sealed_equation),
          .force_per_pressure = force,
          .torque_per_pressure = torque,
      },
      {
          .solid_index = 1,
          .equation_index = std::max(squeezable_equation, sealed_equation),
          .force_per_pressure = force,
          .torque_per_pressure = torque,
      },
  };
  const auto rebuilt = BuildPressureEquations(scene.inputs(), *scene.held.buffers);
  ASSERT_TRUE(rebuilt.has_value());
  ASSERT_EQ(rebuilt->blobs.size(), 2U);
  // squeezable and sealed joined: kCanBeSqueezed, 5 cells.
  bool is_joined_found = false;
  for (const PressureBlob& blob : rebuilt->blobs) {
    if (blob.blob_class == BlobClass::kCanBeSqueezed) {
      is_joined_found = true;
      EXPECT_NEAR(blob.filled_volume, 5 * kBoxCellVolume, 5 * kBoxCellVolume * kTolerance);
    }
  }
  EXPECT_TRUE(is_joined_found);
}

TEST(BlobClasses, LabelsFollowTheSmallestCell_WhateverTheOrderOfThePieces) {
  // A snake of 10 cells whose cell places do not rise along it: the label of every cell is the smallest place.
  std::unique_ptr<BoxScene> scene = BuildBoxScene({.x = 4, .y = 4, .z = 4});
  ASSERT_NE(scene, nullptr);
  std::vector<grid::CellCoord> snake;
  for (int x = 3; x >= 0; --x) {
    snake.push_back({.x = x, .y = 0, .z = 0});
  }
  for (int y = 1; y < 4; ++y) {
    snake.push_back({.x = 0, .y = y, .z = 0});
  }
  for (int z = 1; z < 4; ++z) {
    snake.push_back({.x = 0, .y = 3, .z = z});
  }
  for (const grid::CellCoord coord : snake) {
    scene->MakeLiquid(coord);
  }
  scene->OpenPieces();
  const auto built = BuildPressureEquations(scene->inputs(), *scene->held.buffers);
  ASSERT_TRUE(built.has_value());
  ASSERT_EQ(built->blobs.size(), 1U);
  EXPECT_EQ(built->blobs[0].first_cell_index.value, FindLowestPlace(*scene, snake));
  EXPECT_EQ(built->blobs[0].blob_class, BlobClass::kSealed);
  EXPECT_NEAR(built->blobs[0].filled_volume, 10 * kBoxCellVolume, 10 * kBoxCellVolume * kTolerance);
}

// ---- The totals are per-group partials ----

TEST(BlobTotals, FilledVolumeAndRate_AreOnePartialPerCellBlockThenATree) {
  // A box of 8 x 4 x 4 cells has 2 cell blocks. One cell of block 0 holds 1e16, and two cells of block 1 hold 1 each:
  // the partials are 1e16 and 2, the total 1e16 + 2 (exact), where one running sum over the cells in ascending place
  // loses both ones (1e16 + 1 rounds to 1e16, twice) and gives 1e16.
  std::unique_ptr<BoxScene> scene = BuildBoxScene({.x = 8, .y = 4, .z = 4});
  ASSERT_NE(scene, nullptr);
  ASSERT_EQ(scene->block_count, 2U);
  scene->MakeAllLiquid();
  scene->OpenPieces();
  const std::uint32_t big_place = scene->PlaceOf({.x = 0, .y = 0, .z = 0});
  const std::uint32_t small_place_a = scene->PlaceOf({.x = 4, .y = 0, .z = 0});
  const std::uint32_t small_place_b = scene->PlaceOf({.x = 5, .y = 0, .z = 0});
  ASSERT_LT(big_place, 64U);
  ASSERT_GE(small_place_a, 64U);
  ASSERT_GE(small_place_b, 64U);
  for (std::uint32_t place = 0; place < scene->CellPlaceCount(); ++place) {
    scene->CellAtPlace(place).filled_volume = 0.0;
    scene->arrays.added_volume_rate.data()[place] = 0.0;
  }
  scene->CellAtPlace(big_place).filled_volume = 1e16;
  scene->CellAtPlace(small_place_a).filled_volume = 1.0;
  scene->CellAtPlace(small_place_b).filled_volume = 1.0;
  scene->arrays.added_volume_rate.data()[big_place] = 1e16;
  scene->arrays.added_volume_rate.data()[small_place_a] = 1.0;
  scene->arrays.added_volume_rate.data()[small_place_b] = 1.0;

  double running_sum = 0.0;
  for (std::uint32_t place = 0; place < scene->CellPlaceCount(); ++place) {
    running_sum += scene->CellAtPlace(place).filled_volume;
  }
  ASSERT_EQ(running_sum, 1e16);  // The rounding the test relies on: a running sum cannot give 1e16 + 2.

  EquationInputs inputs = scene->inputs();
  inputs.sealed_blob_check = SealedBlobCheck::kWhenRatesApplied;
  const auto built = BuildPressureEquations(inputs, *scene->held.buffers);
  ASSERT_TRUE(built.has_value());
  ASSERT_EQ(built->blobs.size(), 1U);
  EXPECT_EQ(built->blobs[0].blob_class, BlobClass::kSealed);
  EXPECT_EQ(built->blobs[0].filled_volume, 1e16 + 2.0);
  EXPECT_NE(built->blobs[0].filled_volume, running_sum);
  EXPECT_EQ(built->blobs[0].incompatible_volume_rate, 1e16 + 2.0);
}

TEST(BlobTotals, TwoBlobsInOneBlock_KeepTheirOwnPartials) {
  // Two bodies of cells that share cell blocks: each total is its own, however the cells of the two interleave.
  std::unique_ptr<BoxScene> scene = BuildBoxScene({.x = 8, .y = 4, .z = 4});
  ASSERT_NE(scene, nullptr);
  const std::vector<grid::CellCoord> first_body = {
      {.x = 0, .y = 0, .z = 0},
      {.x = 1, .y = 0, .z = 0},
      {.x = 2, .y = 0, .z = 0},
      {.x = 3, .y = 0, .z = 0},
      {.x = 4, .y = 0, .z = 0},
      {.x = 5, .y = 0, .z = 0},
  };
  const std::vector<grid::CellCoord> second_body = {
      {.x = 2, .y = 3, .z = 3},
      {.x = 3, .y = 3, .z = 3},
      {.x = 4, .y = 3, .z = 3},
      {.x = 5, .y = 3, .z = 3},
  };
  for (const auto* body : {&first_body, &second_body}) {
    for (const grid::CellCoord coord : *body) {
      scene->MakeLiquid(coord);
    }
  }
  scene->OpenPieces();
  const auto built = BuildPressureEquations(scene->inputs(), *scene->held.buffers);
  ASSERT_TRUE(built.has_value());
  ASSERT_EQ(built->blobs.size(), 2U);
  const bool is_first_body_first = FindLowestPlace(*scene, first_body) < FindLowestPlace(*scene, second_body);
  const PressureBlob& first = is_first_body_first ? built->blobs[0] : built->blobs[1];
  const PressureBlob& second = is_first_body_first ? built->blobs[1] : built->blobs[0];
  EXPECT_NEAR(first.filled_volume, 6 * kBoxCellVolume, 6 * kBoxCellVolume * kTolerance);
  EXPECT_NEAR(second.filled_volume, 4 * kBoxCellVolume, 4 * kBoxCellVolume * kTolerance);
}

TEST(BlobTotals, RightHandSideByConnectionsMatchesTheRowFunction) {
  auto scene = BuildMixedSizeScene(RunOn::kCpu, {.x = 4, .y = 4, .z = 4}, 0.0);
  ASSERT_TRUE(scene.has_value());
  for (std::size_t place = 0; place < 128; ++place) {
    (*scene)->arrays.carried_pressure.data()[place] = 10.0 + static_cast<double>(place);
    (*scene)->arrays.bulk_stiffness.data()[place] = 1e6;
    (*scene)->arrays.added_volume_rate.data()[place] = 1e-7 * static_cast<double>(place % 7);
  }
  const auto built = BuildPressureEquations((*scene)->inputs(), *(*scene)->held.buffers);
  ASSERT_TRUE(built.has_value());
  const EquationArrays& record = *built->arrays;
  std::vector<double> right_hand_sides(built->equation_count, 0.0);
  for (std::uint32_t equation = 0; equation < built->equation_count; ++equation) {
    right_hand_sides[equation] = ComputeStartOfRightHandSide(record.cell_equations[equation]);
  }
  for (std::uint32_t index = 0; index < built->connection_count; ++index) {
    ApplyConnectionToRightHandSides(record.connections[index], right_hand_sides.data());
  }
  bool is_any_air_end = false;
  for (std::uint32_t equation = 0; equation < built->equation_count; ++equation) {
    EXPECT_EQ(right_hand_sides[equation], ComputeRightHandSideOfRow(record, equation)) << "equation " << equation;
  }
  for (std::uint32_t index = 0; index < built->connection_count; ++index) {
    is_any_air_end = is_any_air_end || record.connections[index].equation_high == kNoEquation;
  }
  EXPECT_TRUE(is_any_air_end);
}

// ---- The sealed check ----

TEST(BlobsSealedCheck, SealedBlobOneSidePushedIn_IsVolumeMismatch) {
  std::unique_ptr<BoxScene> scene = BuildFullBox();
  ASSERT_NE(scene, nullptr);
  scene->DriveLowSideOfX(kPushSpeed * kBoxPieceArea);
  const auto failed = BuildPressureEquations(scene->inputs(), *scene->held.buffers);
  ASSERT_FALSE(failed.has_value());
  EXPECT_EQ(failed.error().error, PressureError::kSealedBlobVolumeMismatch);
  EXPECT_NEAR(failed.error().magnitude, kPushRate, kPushRate * kTolerance);
  EXPECT_NEAR(failed.error().limit, 2e-5 * kBoxVolume, 2e-5 * kBoxVolume * kTolerance);
  EXPECT_EQ(failed.error().cell_index.value, scene->PlaceOf({.x = 0, .y = 0, .z = 0}));
  EXPECT_EQ(ReadBuildNumber(*scene->held.buffers), 0U);
}

TEST(BlobsSealedCheck, SealedBlobWithinTheLimit_Builds) {
  std::unique_ptr<BoxScene> scene = BuildFullBox();
  ASSERT_NE(scene, nullptr);
  scene->DriveLowSideOfX(kPushSpeed * kBoxPieceArea);
  EquationInputs inputs = scene->inputs();
  inputs.max_volume_error_rate = 0.3;  // 1/s: 0.3 x 0.064 = 0.0192 m3/s, above the 0.016 m3/s the side pushes in.
  const auto built = BuildPressureEquations(inputs, *scene->held.buffers);
  ASSERT_TRUE(built.has_value());
  ASSERT_EQ(built->blobs.size(), 1U);
  EXPECT_NEAR(built->blobs[0].incompatible_volume_rate, kPushRate, kPushRate * kTolerance);
  inputs.max_volume_error_rate = 0.2;  // 0.0128 m3/s: below.
  const auto failed = BuildPressureEquations(inputs, *scene->held.buffers);
  ASSERT_FALSE(failed.has_value());
  EXPECT_EQ(failed.error().error, PressureError::kSealedBlobVolumeMismatch);
  EXPECT_NEAR(failed.error().limit, 0.2 * kBoxVolume, 0.2 * kBoxVolume * kTolerance);
}

TEST(BlobsSealedCheck, TwoSealedBlobsThatMismatch_LowerBlobReported) {
  std::unique_ptr<BoxScene> scene = BuildBoxScene({.x = 4, .y = 4, .z = 4});
  ASSERT_NE(scene, nullptr);
  const std::vector<grid::CellCoord> lower_chamber = {{.x = 0, .y = 0, .z = 0}, {.x = 1, .y = 0, .z = 0}};
  const std::vector<grid::CellCoord> upper_chamber = {{.x = 3, .y = 3, .z = 3}, {.x = 2, .y = 3, .z = 3}};
  for (const auto* chamber : {&lower_chamber, &upper_chamber}) {
    for (const grid::CellCoord coord : *chamber) {
      scene->MakeLiquid(coord);
    }
  }
  scene->OpenPieces();
  scene->arrays.added_volume_rate.data()[scene->PlaceOf(upper_chamber[0])] = 5e-3;
  scene->arrays.added_volume_rate.data()[scene->PlaceOf(lower_chamber[0])] = 1e-3;
  const auto failed = BuildPressureEquations(scene->inputs(), *scene->held.buffers);
  ASSERT_FALSE(failed.has_value());
  EXPECT_EQ(failed.error().error, PressureError::kSealedBlobVolumeMismatch);
  EXPECT_EQ(failed.error().cell_index.value, FindLowestPlace(*scene, lower_chamber));
  EXPECT_NEAR(failed.error().magnitude, 1e-3, 1e-3 * kTolerance);
  // Without the lower chamber's rate the upper chamber is the one reported.
  scene->arrays.added_volume_rate.data()[scene->PlaceOf(lower_chamber[0])] = 0.0;
  const auto upper_failed = BuildPressureEquations(scene->inputs(), *scene->held.buffers);
  ASSERT_FALSE(upper_failed.has_value());
  EXPECT_EQ(upper_failed.error().cell_index.value, FindLowestPlace(*scene, upper_chamber));
  EXPECT_NEAR(upper_failed.error().magnitude, 5e-3, 5e-3 * kTolerance);
}

TEST(BlobsSealedCheck, RateThatOverflows_IsNotFiniteAtTheBlob) {
  std::unique_ptr<BoxScene> scene = BuildFullBox();
  ASSERT_NE(scene, nullptr);
  const double largest = std::numeric_limits<double>::max();
  scene->arrays.added_volume_rate.data()[scene->PlaceOf({.x = 0, .y = 0, .z = 0})] = largest;
  scene->arrays.added_volume_rate.data()[scene->PlaceOf({.x = 1, .y = 0, .z = 0})] = largest;
  EquationInputs inputs = scene->inputs();
  inputs.sealed_blob_check = SealedBlobCheck::kWhenRatesApplied;
  const auto failed = BuildPressureEquations(inputs, *scene->held.buffers);
  ASSERT_FALSE(failed.has_value());
  EXPECT_EQ(failed.error().error, PressureError::kNotFinite);
  // The blob's total overflows: the failure names the blob's first cell, the lowest cell place of the full box.
  std::vector<grid::CellCoord> every_cell;
  for (std::int32_t z = 0; z < 4; ++z) {
    for (std::int32_t y = 0; y < 4; ++y) {
      for (std::int32_t x = 0; x < 4; ++x) {
        every_cell.push_back({.x = x, .y = y, .z = z});
      }
    }
  }
  EXPECT_EQ(failed.error().cell_index.value, FindLowestPlace(*scene, every_cell));
  EXPECT_EQ(ReadBuildNumber(*scene->held.buffers), 0U);
}

TEST(BlobsSealedCheck, CellNotFiniteInALaterBlob_IsReportedBeforeAnEarlierBlobTotal) {
  std::unique_ptr<BoxScene> scene = BuildBoxScene({.x = 4, .y = 4, .z = 4});
  ASSERT_NE(scene, nullptr);
  const double largest = std::numeric_limits<double>::max();
  // Blob A, the lower one: every right-hand side is finite, and the total overflows.
  const std::vector<grid::CellCoord> lower_chamber = {{.x = 0, .y = 0, .z = 0}, {.x = 1, .y = 0, .z = 0}};
  // Blob B, the higher one: the right-hand side of its cell (3, 3, 3) is not finite: an added volume rate of the
  // largest double on top of the same flow imbalance, which a solid volume rate of that size on the piece below brings.
  const std::vector<grid::CellCoord> upper_chamber = {{.x = 3, .y = 3, .z = 3}, {.x = 2, .y = 3, .z = 3}};
  for (const auto* chamber : {&lower_chamber, &upper_chamber}) {
    for (const grid::CellCoord coord : *chamber) {
      scene->MakeLiquid(coord);
    }
  }
  scene->OpenPieces();
  for (const grid::CellCoord coord : lower_chamber) {
    scene->arrays.added_volume_rate.data()[scene->PlaceOf(coord)] = largest;
  }
  const std::uint32_t failing_place = scene->PlaceOf({.x = 3, .y = 3, .z = 3});
  const std::uint32_t overflowing_first_place = FindLowestPlace(*scene, lower_chamber);
  ASSERT_LT(overflowing_first_place, failing_place);
  const std::uint32_t piece_place = FindFacePlaceBelowCell(*scene, failing_place);
  ASSERT_NE(piece_place, grid::kNoIndex);
  scene->snapshot.stored->face_pieces.data()[piece_place].solid_volume_rate = largest;
  scene->arrays.added_volume_rate.data()[failing_place] = largest;
  EquationInputs inputs = scene->inputs();
  inputs.sealed_blob_check = SealedBlobCheck::kWhenRatesApplied;
  const auto failed = BuildPressureEquations(inputs, *scene->held.buffers);
  ASSERT_FALSE(failed.has_value());
  EXPECT_EQ(failed.error().error, PressureError::kNotFinite);
  // The cell fails first, though the overflowing blob starts at a lower cell place: the cell's key is the smaller.
  EXPECT_EQ(failed.error().cell_index.value, failing_place);
  EXPECT_EQ(failed.error().face_piece_index.value, grid::kNoIndex);
  EXPECT_LT(ComputeBlobRightHandSideFailureKey(failing_place), ComputeBlobFailureKey(overflowing_first_place));
  EXPECT_EQ(ReadBuildNumber(*scene->held.buffers), 0U);
  // Without the cell's added volume rate, the overflowing blob is the one reported, at its first cell.
  scene->arrays.added_volume_rate.data()[failing_place] = 0.0;
  const auto overflowing = BuildPressureEquations(inputs, *scene->held.buffers);
  ASSERT_FALSE(overflowing.has_value());
  EXPECT_EQ(overflowing.error().error, PressureError::kNotFinite);
  EXPECT_EQ(overflowing.error().cell_index.value, overflowing_first_place);
}

TEST(ApplyAddedVolumeRate, RightHandSideThatIsNotFiniteAtOneCell_IsNotFiniteAtThatCell) {
  std::unique_ptr<BoxScene> scene = BuildFullBox();
  ASSERT_NE(scene, nullptr);
  const double largest = std::numeric_limits<double>::max();
  // A flow imbalance of the largest double at the cell (1, 1, 1), from a solid volume rate on the piece below it.
  const std::uint32_t cell_place = scene->PlaceOf({.x = 1, .y = 1, .z = 1});
  const std::uint32_t piece_place = FindFacePlaceBelowCell(*scene, cell_place);
  ASSERT_NE(piece_place, grid::kNoIndex);
  scene->snapshot.stored->face_pieces.data()[piece_place].solid_volume_rate = largest;
  EquationInputs inputs = scene->inputs();
  inputs.sealed_blob_check = SealedBlobCheck::kWhenRatesApplied;
  auto built = BuildPressureEquations(inputs, *scene->held.buffers);
  ASSERT_TRUE(built.has_value());
  std::expected<RunMemory, BufferError> memory =
      BuildRunMemory(RunOn::kCpu, ComputeRunMemoryPieceBytes(sizeof(double) * 64));
  ASSERT_TRUE(memory.has_value());
  auto rates = grid::BuildCellValues<double>(scene->test_grid.grid, *memory);
  ASSERT_TRUE(rates.has_value());
  for (std::size_t place = 0; place < 64; ++place) {
    rates->data()[place] = 0.0;
  }
  rates->data()[cell_place] = largest;  // The largest double on top of the largest double: infinite.
  const std::expected<void, PressureFailure> applied = ApplyAddedVolumeRate(*rates, *built, *scene->held.buffers);
  ASSERT_FALSE(applied.has_value());
  EXPECT_EQ(applied.error().error, PressureError::kNotFinite);
  EXPECT_EQ(applied.error().cell_index.value, cell_place);
  EXPECT_EQ(applied.error().face_piece_index.value, grid::kNoIndex);
  EXPECT_EQ(ReadBuildNumber(*scene->held.buffers), 0U);
}

TEST(SealedBlobCheck, WhenRatesApplied_BuildsThenApplyAddedVolumeRateChecks) {
  std::unique_ptr<BoxScene> scene = BuildFullBox();
  ASSERT_NE(scene, nullptr);
  scene->DriveLowSideOfX(kPushSpeed * kBoxPieceArea);
  EquationInputs inputs = scene->inputs();
  const auto at_build = BuildPressureEquations(inputs, *scene->held.buffers);
  ASSERT_FALSE(at_build.has_value());
  EXPECT_EQ(at_build.error().error, PressureError::kSealedBlobVolumeMismatch);

  inputs.sealed_blob_check = SealedBlobCheck::kWhenRatesApplied;
  auto built = BuildPressureEquations(inputs, *scene->held.buffers);
  ASSERT_TRUE(built.has_value());
  EXPECT_EQ(built->sealed_blob_check, SealedBlobCheck::kWhenRatesApplied);
  ASSERT_EQ(built->blobs.size(), 1U);
  EXPECT_NEAR(built->blobs[0].incompatible_volume_rate, kPushRate, kPushRate * kTolerance);

  // Rates that sum to -0.016 m3/s cancel the push: 64 cells of -0.00025 m3/s.
  std::expected<RunMemory, BufferError> memory =
      BuildRunMemory(RunOn::kCpu, ComputeRunMemoryPieceBytes(sizeof(double) * 64));
  ASSERT_TRUE(memory.has_value());
  auto rates = grid::BuildCellValues<double>(scene->test_grid.grid, *memory);
  ASSERT_TRUE(rates.has_value());
  for (std::size_t place = 0; place < 64; ++place) {
    rates->data()[place] = -kPushRate / 64.0;
  }
  const std::expected<void, PressureFailure> applied = ApplyAddedVolumeRate(*rates, *built, *scene->held.buffers);
  ASSERT_TRUE(applied.has_value());
  EXPECT_LE(std::abs(built->blobs[0].incompatible_volume_rate), 1e-12 * kPushRate);
  const PressureArrays& arrays = ToPressureArrays(*scene->held.buffers);
  EXPECT_EQ(arrays.cell_equations.data()[5].added_volume_rate, -kPushRate / 64.0);
  EXPECT_EQ(ReadBuildNumber(*scene->held.buffers), built->build_number);

  // Zero rates fail with the same magnitude as the build gave.
  for (std::size_t place = 0; place < 64; ++place) {
    rates->data()[place] = 0.0;
  }
  const std::expected<void, PressureFailure> zero_applied = ApplyAddedVolumeRate(*rates, *built, *scene->held.buffers);
  ASSERT_FALSE(zero_applied.has_value());
  EXPECT_EQ(zero_applied.error().error, PressureError::kSealedBlobVolumeMismatch);
  EXPECT_NEAR(zero_applied.error().magnitude, kPushRate, kPushRate * kTolerance);
  EXPECT_NEAR(zero_applied.error().limit, 2e-5 * kBoxVolume, 2e-5 * kBoxVolume * kTolerance);
  EXPECT_EQ(ReadBuildNumber(*scene->held.buffers), 0U);
  // The equations are not valid after it, as after a failed build.
  std::expected<RunMemory, BufferError> index_memory =
      BuildRunMemory(RunOn::kCpu, ComputeRunMemoryPieceBytes(sizeof(std::uint32_t) * 64));
  ASSERT_TRUE(index_memory.has_value());
  auto blob_of_cell = grid::BuildCellValues<std::uint32_t>(scene->test_grid.grid, *index_memory);
  ASSERT_TRUE(blob_of_cell.has_value());
  const std::expected<void, PressureFailure> stale = ComputeBlobOfCell(*built, *blob_of_cell);
  ASSERT_FALSE(stale.has_value());
  EXPECT_EQ(stale.error().error, PressureError::kWrongStageOrder);
}

TEST(SealedBlobCheck, WhenBuilt_ApplyAddedVolumeRateDoesNotCheck) {
  std::unique_ptr<BoxScene> scene = BuildFullBox();
  ASSERT_NE(scene, nullptr);
  auto built = BuildPressureEquations(scene->inputs(), *scene->held.buffers);
  ASSERT_TRUE(built.has_value());
  EXPECT_EQ(built->sealed_blob_check, SealedBlobCheck::kWhenBuilt);
  std::expected<RunMemory, BufferError> memory =
      BuildRunMemory(RunOn::kCpu, ComputeRunMemoryPieceBytes(sizeof(double) * 64));
  ASSERT_TRUE(memory.has_value());
  auto rates = grid::BuildCellValues<double>(scene->test_grid.grid, *memory);
  ASSERT_TRUE(rates.has_value());
  for (std::size_t place = 0; place < 64; ++place) {
    rates->data()[place] = 1e-3;
  }
  ASSERT_TRUE(ApplyAddedVolumeRate(*rates, *built, *scene->held.buffers).has_value());
  EXPECT_NEAR(built->blobs[0].incompatible_volume_rate, 0.064, 0.064 * kTolerance);
  EXPECT_EQ(ReadBuildNumber(*scene->held.buffers), built->build_number);
}

TEST(ApplyAddedVolumeRate, ChecksItsInputs) {
  std::unique_ptr<BoxScene> scene = BuildFullBox();
  ASSERT_NE(scene, nullptr);
  std::expected<RunMemory, BufferError> memory =
      BuildRunMemory(RunOn::kCpu, ComputeRunMemoryPieceBytes(sizeof(double) * 64));
  ASSERT_TRUE(memory.has_value());
  auto rates = grid::BuildCellValues<double>(scene->test_grid.grid, *memory);
  ASSERT_TRUE(rates.has_value());
  for (std::size_t place = 0; place < 64; ++place) {
    rates->data()[place] = 0.0;
  }

  // A rate that is not finite: kBadInput at the lowest such cell.
  auto built = BuildPressureEquations(scene->inputs(), *scene->held.buffers);
  ASSERT_TRUE(built.has_value());
  rates->data()[40] = std::numeric_limits<double>::quiet_NaN();
  rates->data()[9] = std::numeric_limits<double>::infinity();
  const std::expected<void, PressureFailure> not_finite = ApplyAddedVolumeRate(*rates, *built, *scene->held.buffers);
  ASSERT_FALSE(not_finite.has_value());
  EXPECT_EQ(not_finite.error().error, PressureError::kBadInput);
  EXPECT_EQ(not_finite.error().cell_index.value, 9U);
  EXPECT_EQ(ReadBuildNumber(*scene->held.buffers), 0U);
  rates->data()[40] = 0.0;
  rates->data()[9] = 0.0;

  // Equations of an earlier build, after a rebuild: kWrongStageOrder, and the newer build stays valid.
  PressureEquations earlier = *built;
  auto newer = BuildPressureEquations(scene->inputs(), *scene->held.buffers);
  ASSERT_TRUE(newer.has_value());
  const std::expected<void, PressureFailure> stale = ApplyAddedVolumeRate(*rates, earlier, *scene->held.buffers);
  ASSERT_FALSE(stale.has_value());
  EXPECT_EQ(stale.error().error, PressureError::kWrongStageOrder);
  EXPECT_EQ(ReadBuildNumber(*scene->held.buffers), newer->build_number);
  EXPECT_TRUE(ApplyAddedVolumeRate(*rates, *newer, *scene->held.buffers).has_value());

  // Rates of another block count: kWrongGridVersion, and the equations are no longer valid.
  std::unique_ptr<BoxScene> larger = BuildBoxScene({.x = 8, .y = 4, .z = 4});
  ASSERT_NE(larger, nullptr);
  const std::expected<void, PressureFailure> other_grid =
      ApplyAddedVolumeRate(larger->arrays.added_volume_rate, *newer, *scene->held.buffers);
  ASSERT_FALSE(other_grid.has_value());
  EXPECT_EQ(other_grid.error().error, PressureError::kWrongGridVersion);
  EXPECT_EQ(ReadBuildNumber(*scene->held.buffers), 0U);

  // A default PressureEquations (no build) is stale.
  PressureEquations none;
  const std::expected<void, PressureFailure> unbuilt = ApplyAddedVolumeRate(*rates, none, *scene->held.buffers);
  ASSERT_FALSE(unbuilt.has_value());
  EXPECT_EQ(unbuilt.error().error, PressureError::kWrongStageOrder);
}

// ---- ComputeBlobOfCell ----

TEST(ComputeBlobOfCell, TwoBodiesOfWaterAndAChamber) {
  ThreeBodies bodies = BuildThreeBodies();
  ASSERT_NE(bodies.scene, nullptr);
  BoxScene& scene = *bodies.scene;
  const auto built = BuildPressureEquations(scene.inputs(), *scene.held.buffers);
  ASSERT_TRUE(built.has_value());

  std::expected<RunMemory, BufferError> memory =
      BuildRunMemory(RunOn::kCpu, ComputeRunMemoryPieceBytes(sizeof(std::uint32_t) * 64));
  ASSERT_TRUE(memory.has_value());
  auto blob_of_cell = grid::BuildCellValues<std::uint32_t>(scene.test_grid.grid, *memory);
  ASSERT_TRUE(blob_of_cell.has_value());
  for (std::size_t place = 0; place < 64; ++place) {
    blob_of_cell->data()[place] = 12345U;
  }
  const std::expected<void, PressureFailure> mapped = ComputeBlobOfCell(*built, *blob_of_cell);
  ASSERT_TRUE(mapped.has_value());

  // Each cell's blob is the blob whose first_cell_index is the smallest place of the cell's body.
  std::vector<std::uint32_t> first_places;
  for (const auto* body : {&bodies.open, &bodies.squeezable, &bodies.sealed}) {
    first_places.push_back(FindLowestPlace(scene, *body));
  }
  const auto find_blob_of_first_place = [&built](std::uint32_t first_place) {
    for (std::uint32_t blob = 0; blob < built->blobs.size(); ++blob) {
      if (built->blobs[blob].first_cell_index.value == first_place) {
        return blob;
      }
    }
    return kNoBlob;
  };
  std::size_t body_number = 0;
  std::uint32_t liquid_cells = 0;
  for (const auto* body : {&bodies.open, &bodies.squeezable, &bodies.sealed}) {
    const std::uint32_t expected_blob = find_blob_of_first_place(first_places[body_number]);
    ASSERT_NE(expected_blob, kNoBlob);
    for (const grid::CellCoord coord : *body) {
      EXPECT_EQ(blob_of_cell->data()[scene.PlaceOf(coord)], expected_blob);
      ++liquid_cells;
    }
    ++body_number;
  }
  EXPECT_EQ(liquid_cells, built->equation_count);
  std::uint32_t no_blob_cells = 0;
  for (std::uint32_t place = 0; place < 64; ++place) {
    no_blob_cells += blob_of_cell->data()[place] == kNoBlob ? 1U : 0U;
  }
  EXPECT_EQ(no_blob_cells, 64U - built->equation_count);  // The air cell and the solid cells have no blob.
  EXPECT_EQ(blob_of_cell->data()[scene.PlaceOf({.x = 0, .y = 0, .z = 2})], kNoBlob);
}

TEST(ComputeBlobOfCell, ChecksItsInputs) {
  std::unique_ptr<BoxScene> scene = BuildFullBox();
  ASSERT_NE(scene, nullptr);
  const auto built = BuildPressureEquations(scene->inputs(), *scene->held.buffers);
  ASSERT_TRUE(built.has_value());
  std::expected<RunMemory, BufferError> memory =
      BuildRunMemory(RunOn::kCpu, ComputeRunMemoryPieceBytes(sizeof(std::uint32_t) * 128));
  ASSERT_TRUE(memory.has_value());
  // An array of another block count.
  std::unique_ptr<BoxScene> larger = BuildBoxScene({.x = 8, .y = 4, .z = 4});
  ASSERT_NE(larger, nullptr);
  auto other_cells = grid::BuildCellValues<std::uint32_t>(larger->test_grid.grid, *memory);
  ASSERT_TRUE(other_cells.has_value());
  const std::expected<void, PressureFailure> wrong_grid = ComputeBlobOfCell(*built, *other_cells);
  ASSERT_FALSE(wrong_grid.has_value());
  EXPECT_EQ(wrong_grid.error().error, PressureError::kWrongGridVersion);
  // The equations stay valid after a call that only read them.
  EXPECT_EQ(ReadBuildNumber(*scene->held.buffers), built->build_number);
  // A default PressureEquations.
  const PressureEquations none;
  const std::expected<void, PressureFailure> unbuilt = ComputeBlobOfCell(none, *other_cells);
  ASSERT_FALSE(unbuilt.has_value());
  EXPECT_EQ(unbuilt.error().error, PressureError::kWrongStageOrder);
}

// ---- Errors ----

TEST(BuildPressureEquations, TwoBadCells_LowerCellReported) {
  // A box of 8 x 4 x 4 cells has the places 0 to 127. NaN is carried in the places 70 and 5: place 5 is reported.
  std::unique_ptr<BoxScene> scene = BuildBoxScene({.x = 8, .y = 4, .z = 4});
  ASSERT_NE(scene, nullptr);
  scene->MakeAllLiquid();
  scene->OpenPieces();
  const auto earlier = BuildPressureEquations(scene->inputs(), *scene->held.buffers);
  ASSERT_TRUE(earlier.has_value());
  scene->arrays.carried_pressure.data()[70] = std::numeric_limits<double>::quiet_NaN();
  scene->arrays.carried_pressure.data()[5] = std::numeric_limits<double>::quiet_NaN();
  const auto failed = BuildPressureEquations(scene->inputs(), *scene->held.buffers);
  ASSERT_FALSE(failed.has_value());
  EXPECT_EQ(failed.error().cell_index.value, 5U);
  EXPECT_EQ(failed.error().error, PressureError::kBadInput);
  EXPECT_EQ(ReadBuildNumber(*scene->held.buffers), 0U);
  // No output is readable: the earlier equations are stale.
  std::expected<RunMemory, BufferError> memory =
      BuildRunMemory(RunOn::kCpu, ComputeRunMemoryPieceBytes(sizeof(std::uint32_t) * 128));
  ASSERT_TRUE(memory.has_value());
  auto blob_of_cell = grid::BuildCellValues<std::uint32_t>(scene->test_grid.grid, *memory);
  ASSERT_TRUE(blob_of_cell.has_value());
  const std::expected<void, PressureFailure> stale = ComputeBlobOfCell(*earlier, *blob_of_cell);
  ASSERT_FALSE(stale.has_value());
  EXPECT_EQ(stale.error().error, PressureError::kWrongStageOrder);
}

TEST(BuildPressureEquations, BuffersTooSmallForTheBlobArrays_AreBadInput) {
  std::unique_ptr<BoxScene> scene = BuildFullBox();
  ASSERT_NE(scene, nullptr);
  PressureArrays& arrays = ToPressureArrays(*scene->held.buffers);
  const std::size_t full_size = arrays.blobs.size();
  ASSERT_GE(full_size, 64U);
  auto small = BuildBuffer<PressureBlob>(RunOn::kCpu, 10);
  ASSERT_TRUE(small.has_value());
  std::swap(arrays.blobs, *small);
  const auto failed = BuildPressureEquations(scene->inputs(), *scene->held.buffers);
  ASSERT_FALSE(failed.has_value());
  EXPECT_EQ(failed.error().error, PressureError::kBadInput);
  std::swap(arrays.blobs, *small);
  EXPECT_TRUE(BuildPressureEquations(scene->inputs(), *scene->held.buffers).has_value());
}

// ---- Keys and failures of the blob items ----

TEST(PressureEquationsSteps, BlobKeyAndFailure_NameThePassAndTheFirstCell) {
  EXPECT_EQ(kPassBlobRightHandSides, 8U);
  EXPECT_EQ(kPassBlobs, 9U);
  static_assert(kPassPushes < kPassBlobRightHandSides, "the blobs' right-hand sides come after the pushes");
  static_assert(kPassBlobRightHandSides < kPassBlobs, "the blobs' totals come after their right-hand sides");
  EXPECT_EQ(ComputeBlobRightHandSideFailureKey(40), ToPressureFailureKey(kPassBlobRightHandSides, 40, 0, 1));
  EXPECT_EQ(ComputeBlobFailureKey(11), ToPressureFailureKey(kPassBlobs, 11, 0, 1));
  EXPECT_LT(ComputePushFailureKey(1000), ComputeBlobRightHandSideFailureKey(0));
  EXPECT_LT(ComputeBlobRightHandSideFailureKey(1000000), ComputeBlobFailureKey(0));
  EXPECT_LT(ComputeBlobRightHandSideFailureKey(3), ComputeBlobRightHandSideFailureKey(4));
  EXPECT_LT(ComputeBlobFailureKey(3), ComputeBlobFailureKey(4));
  const PressureFailure failure = ToBlobItemFailure(PressureError::kSealedBlobVolumeMismatch, 0.016, 1.28e-6, 11);
  EXPECT_EQ(failure.error, PressureError::kSealedBlobVolumeMismatch);
  EXPECT_EQ(failure.cell_index.value, 11U);
  EXPECT_EQ(failure.face_piece_index.value, grid::kNoIndex);
  EXPECT_EQ(failure.magnitude, 0.016);
  EXPECT_EQ(failure.limit, 1.28e-6);
}

TEST(PressureEquationsSteps, SealedBlobError_ComparesTheRateWithTheLimit) {
  PressureBlob blob;
  blob.filled_volume = 0.064;
  blob.incompatible_volume_rate = 1.2799e-6;  // Just below 2e-5 x 0.064 = 1.28e-6.
  EXPECT_EQ(ComputeSealedBlobError(blob, 2e-5), PressureError::kNone);
  blob.incompatible_volume_rate = -1.2801e-6;
  EXPECT_EQ(ComputeSealedBlobError(blob, 2e-5), PressureError::kSealedBlobVolumeMismatch);
  blob.incompatible_volume_rate = std::numeric_limits<double>::infinity();
  EXPECT_EQ(ComputeSealedBlobError(blob, 2e-5), PressureError::kNotFinite);
  blob.incompatible_volume_rate = std::numeric_limits<double>::quiet_NaN();
  EXPECT_EQ(ComputeSealedBlobError(blob, 2e-5), PressureError::kNotFinite);
  EXPECT_EQ(ComputeStrongerBlobClass(BlobClass::kSealed, BlobClass::kCanBeSqueezed), BlobClass::kCanBeSqueezed);
  EXPECT_EQ(ComputeStrongerBlobClass(BlobClass::kCanBeSqueezed, BlobClass::kSealed), BlobClass::kCanBeSqueezed);
  EXPECT_EQ(
      ComputeStrongerBlobClass(BlobClass::kHasReferencePressure, BlobClass::kCanBeSqueezed),
      BlobClass::kHasReferencePressure
  );
  EXPECT_EQ(ComputeStrongerBlobClass(BlobClass::kSealed, BlobClass::kSealed), BlobClass::kSealed);
}

TEST(BuildPressureEquations, PocketScene_HasTheBoundariesPocketAndGas) {
  std::unique_ptr<PocketScene> scene = BuildPocketScene();
  ASSERT_NE(scene, nullptr);
  const auto built = BuildPressureEquations(scene->inputs(), *scene->box->held.buffers);
  ASSERT_TRUE(built.has_value());
  EXPECT_EQ(built->equation_count, 8U);
  const PressureArrays& arrays = ToPressureArrays(*scene->box->held.buffers);
  const auto& boundaries = scene->box->arrays.material_boundaries;
  ASSERT_EQ(boundaries.size(), 2U);
  std::uint32_t boundary_count = 0;
  bool is_pocket_pressure_read = false;
  bool is_gas_pressure_read = false;
  for (std::uint32_t index = 0; index < built->connection_count; ++index) {
    const CellConnection& connection = arrays.connections.data()[index];
    for (const MaterialBoundary& boundary : boundaries) {
      if (connection.face_piece_index.value == boundary.face_piece_index.value) {
        // - sigma x curvature: -0.03 x 2 and -0.03 x -1.
        EXPECT_EQ(connection.pressure_jump, -boundary.surface_tension * boundary.surface_curvature);
        ++boundary_count;
      }
    }
    // The pocket's 250 Pa and 0.5 N/m x 1.5 1/m; the gas's 400 Pa (the cell is also in a pocket of 123 Pa).
    is_pocket_pressure_read = is_pocket_pressure_read || connection.reference_pressure == 250.75;
    is_gas_pressure_read = is_gas_pressure_read || connection.reference_pressure == 400.0;
  }
  EXPECT_EQ(boundary_count, 2U);
  EXPECT_TRUE(is_pocket_pressure_read);
  EXPECT_TRUE(is_gas_pressure_read);
}

TEST(PressureEquationsSteps, MaterialBoundaryCheck_KeysTheEntryAndNamesItsFace) {
  const std::array<MaterialBoundary, 4> list = {
      MaterialBoundary{.face_piece_index = {.value = 5}},
      MaterialBoundary{.face_piece_index = {.value = 9}},
      MaterialBoundary{.face_piece_index = {.value = 9}},
      MaterialBoundary{.face_piece_index = {.value = 4}},
  };
  EXPECT_EQ(ApplyBoundaryListCheckAt(list.data(), 0, 240), kNoFailureKey);
  EXPECT_EQ(ApplyBoundaryListCheckAt(list.data(), 1, 240), kNoFailureKey);
  // Entry 2 repeats entry 1 and entry 3 comes before entry 2: both fail, and the key orders them by entry.
  const std::uint64_t repeated_key = ApplyBoundaryListCheckAt(list.data(), 2, 240);
  const std::uint64_t unsorted_key = ApplyBoundaryListCheckAt(list.data(), 3, 240);
  EXPECT_EQ(repeated_key, ComputeBoundaryListFailureKey(2));
  EXPECT_EQ(unsorted_key, ComputeBoundaryListFailureKey(3));
  EXPECT_LT(repeated_key, unsorted_key);
  // An entry beyond the grid fails whatever its order.
  EXPECT_EQ(ApplyBoundaryListCheckAt(list.data(), 1, 9), ComputeBoundaryListFailureKey(1));
  // Only the entry whose key it is writes the failure: kBadInput at its face piece.
  EXPECT_EQ(FindBoundaryListFailureIfKeyMatches(list.data(), 1, repeated_key).error, PressureError::kNone);
  const PressureFailure failure = FindBoundaryListFailureIfKeyMatches(list.data(), 2, repeated_key);
  EXPECT_EQ(failure.error, PressureError::kBadInput);
  EXPECT_EQ(failure.face_piece_index.value, 9U);
  EXPECT_EQ(failure.magnitude, 9.0);
}

TEST(PressureEquationsSteps, EquationIndexesOfBlocks_UseOnlyTheOutput) {
  // Two blocks of 64 cells: the first full of liquid, the second with its first cell solid.
  std::vector<CellGeometry> cells(128, CellGeometry{.content = CellContent::kLiquid});
  cells[64].content = CellContent::kSolid;
  std::vector<std::uint32_t> output(128, 0xDEADU);
  WriteEquationCountOfBlockAt(cells.data(), 0, output.data());
  WriteEquationCountOfBlockAt(cells.data(), 1, output.data());
  EXPECT_EQ(output[0], 64U);
  EXPECT_EQ(output[64], 63U);
  EXPECT_EQ(ApplyEquationCountsToOffsets(output.data(), 2), 127U);
  EXPECT_EQ(output[0], 0U);
  EXPECT_EQ(output[64], 64U);
  EXPECT_EQ(output[1], 127U);
  ApplyEquationIndexesOfBlockAt(cells.data(), 0, output.data());
  ApplyEquationIndexesOfBlockAt(cells.data(), 1, output.data());
  for (std::uint32_t place = 0; place < 64; ++place) {
    EXPECT_EQ(output[place], place);
  }
  EXPECT_EQ(output[64], kNoEquation);
  EXPECT_EQ(output[65], 64U);
  EXPECT_EQ(output[127], 126U);
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::pressure
