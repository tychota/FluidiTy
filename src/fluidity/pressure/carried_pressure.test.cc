#include "fluidity/pressure/carried_pressure.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "fluidity/base/axis.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/touching_cells.h"
#include "fluidity/pressure/carried_pressure_steps.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/testing/carried_pressure_scenes.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

// Finds the case named `name`, which every test needs.
CarriedCase FindCase(const std::string& name) {
  for (const CarriedCase& carried_case : BuildCarriedCases()) {
    if (carried_case.name == name) {
      return carried_case;
    }
  }
  ADD_FAILURE() << "no case named " << name;
  return {};
}

// Builds the CPU scene of the case named `name`. Null when a builder failed (the test fails).
std::unique_ptr<CarriedScene> BuildNamedScene(const std::string& name) {
  std::expected<std::unique_ptr<CarriedScene>, PressureFailure> scene = BuildCarriedScene(RunOn::kCpu, FindCase(name));
  EXPECT_TRUE(scene.has_value()) << name;
  return scene.has_value() ? std::move(*scene) : nullptr;
}

// The carried pressure of every cell place after a call over every block, or an empty vector when it failed.
std::vector<double> ComputeAllCarriedPressures(CarriedScene& scene) {
  const std::expected<void, PressureFailure> carried = ComputeCarriedInScene(scene, scene.blocks);
  EXPECT_TRUE(carried.has_value());
  const std::expected<std::vector<double>, PressureFailure> read = ReadCarriedPressure(scene);
  EXPECT_TRUE(read.has_value());
  return read.has_value() ? *read : std::vector<double>{};
}

// The places of the active cells of the scene's grid, in ascending place.
std::vector<std::uint32_t> FindActivePlaces(const CarriedScene& scene) {
  const grid::GridTables tables = scene.test_grid.grid.tables(RunOn::kCpu);
  std::vector<std::uint32_t> places;
  const std::uint32_t place_count = tables.block_count * static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
  for (std::uint32_t place = 0; place < place_count; ++place) {
    if (tables.cell_states[place] == grid::CellState::kActive) {
      places.push_back(place);
    }
  }
  return places;
}

// The place of the size level 0 cell at (x, y, z) of a box scene.
std::uint32_t FindBoxPlace(const CarriedScene& scene, int x_coord, int y_coord, int z_coord) {
  return FindCarriedCellPlace(scene, grid::SizeLevel{0}, {.x = x_coord, .y = y_coord, .z = z_coord});
}

// The centre of the size level 0 cell at (x, y, z) of a box of cells kCarriedCellWidth wide from the origin, in m.
Vec3 ComputeBoxCentre(int x_coord, int y_coord, int z_coord) {
  return {
      .x = (x_coord + 0.5) * kCarriedCellWidth,
      .y = (y_coord + 0.5) * kCarriedCellWidth,
      .z = (z_coord + 0.5) * kCarriedCellWidth,
  };
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ComputeCarriedPressure, ZeroVelocity_IsCommitted) {
  std::unique_ptr<CarriedScene> scene = BuildNamedScene("UniformFlowLinearPressure");
  ASSERT_NE(scene, nullptr);
  scene->committed_velocity_values.assign(scene->committed_velocity_values.size(), 0.0);
  ASSERT_TRUE(WriteCarriedFields(*scene).has_value());
  const std::vector<double> carried = ComputeAllCarriedPressures(*scene);
  const std::vector<std::uint32_t> places = FindActivePlaces(*scene);
  ASSERT_EQ(places.size(), 6U * 4U * 4U);
  for (const std::uint32_t place : places) {
    EXPECT_EQ(carried[place], scene->committed_pressure_values[place]) << place;
  }
  // A place that holds no active cell is not written.
  for (std::size_t place = 0; place < carried.size(); ++place) {
    if (std::ranges::find(places, static_cast<std::uint32_t>(place)) == places.end()) {
      EXPECT_EQ(carried[place], kCarriedStartingPressure) << place;
    }
  }
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ComputeCarriedPressure, UniformVelocityLinearPressure_IsExact) {
  std::unique_ptr<CarriedScene> scene = BuildNamedScene("UniformFlowLinearPressure");
  ASSERT_NE(scene, nullptr);
  const std::vector<double> carried = ComputeAllCarriedPressures(*scene);
  for (int z_coord = 0; z_coord < 4; ++z_coord) {
    for (int y_coord = 0; y_coord < 4; ++y_coord) {
      for (int x_coord = 0; x_coord < 6; ++x_coord) {
        const Vec3 centre = ComputeBoxCentre(x_coord, y_coord, z_coord);
        const std::uint32_t place = FindBoxPlace(*scene, x_coord, y_coord, z_coord);
        // The back point is half a cell below the centre along X: 0.1 m/s for 0.5 s is 0.05 m. The first layer along x
        // has no cell below it: only its own cell counts, so it keeps its pressure.
        const double expected_x = x_coord == 0 ? centre.x : centre.x - 0.05;
        const double expected = (3.0 * expected_x) + (2.0 * centre.z);
        EXPECT_NEAR(carried[place], expected, 1e-12) << x_coord << " " << y_coord << " " << z_coord;
      }
    }
  }
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ComputeCarriedPressure, UniformVelocity_ForwardPointIsNotUsed) {
  std::unique_ptr<CarriedScene> scene = BuildNamedScene("UniformFlowLinearPressure");
  ASSERT_NE(scene, nullptr);
  const std::vector<double> carried = ComputeAllCarriedPressures(*scene);
  const Vec3 centre = ComputeBoxCentre(3, 2, 2);
  const double at_forward_point = (3.0 * (centre.x + 0.05)) + (2.0 * centre.z);
  const double at_back_point = (3.0 * (centre.x - 0.05)) + (2.0 * centre.z);
  const double carried_here = carried[FindBoxPlace(*scene, 3, 2, 2)];
  EXPECT_NEAR(carried_here, at_back_point, 1e-12);
  // The two points differ by 3 x 0.1 = 0.3 Pa.
  EXPECT_GT(std::abs(carried_here - at_forward_point), 0.29);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ComputeCarriedPressure, LinearFlowLinearPressure_IsPressureAtTheBackPoint) {
  std::unique_ptr<CarriedScene> scene = BuildNamedScene("LinearFlowLinearPressure");
  ASSERT_NE(scene, nullptr);
  const std::vector<double> carried = ComputeAllCarriedPressures(*scene);
  // The inner cells, at least 2 cells from every side of the box, have all 8 corners (the displacement is under 1.1
  // cells). Each velocity component is linear in the other two coordinates, so the mean of the two sides is its value
  // at the centre.
  for (int z_coord = 2; z_coord < 6; ++z_coord) {
    for (int y_coord = 2; y_coord < 6; ++y_coord) {
      for (int x_coord = 2; x_coord < 6; ++x_coord) {
        const Vec3 centre = ComputeBoxCentre(x_coord, y_coord, z_coord);
        const Vec3 velocity = {
            .x = ComputeSceneVelocity(CarriedFields::kLinearFlow, Axis::kX, centre),
            .y = ComputeSceneVelocity(CarriedFields::kLinearFlow, Axis::kY, centre),
            .z = ComputeSceneVelocity(CarriedFields::kLinearFlow, Axis::kZ, centre),
        };
        const Vec3 back_point = {
            .x = centre.x - (scene->step_duration * velocity.x),
            .y = centre.y - (scene->step_duration * velocity.y),
            .z = centre.z - (scene->step_duration * velocity.z),
        };
        const double expected = ComputeScenePressure(CarriedFields::kLinearFlow, back_point);
        EXPECT_NEAR(carried[FindBoxPlace(*scene, x_coord, y_coord, z_coord)], expected, 1e-11)
            << x_coord << " " << y_coord << " " << z_coord;
      }
    }
  }
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ComputeCarriedPressure, NoCommittedValue_KeepsOwnOrFallback) {
  std::unique_ptr<CarriedScene> scene = BuildNamedScene("UniformFlowLinearPressure");
  ASSERT_NE(scene, nullptr);
  const std::uint32_t own_place = FindBoxPlace(*scene, 3, 2, 2);
  const std::uint32_t other_place = FindBoxPlace(*scene, 3, 1, 1);
  // Only one cell has a committed pressure, 42 Pa. The velocity 0.2 m/s for 0.5 s is exactly one cell back, so the back
  // point of each cell is the centre of the cell below it along X, which has none.
  scene->has_committed_pressure_values.assign(scene->has_committed_pressure_values.size(), 0);
  scene->has_committed_pressure_values[own_place] = 1;
  scene->committed_pressure_values[own_place] = 42.0;
  scene->committed_velocity_values.assign(scene->committed_velocity_values.size(), 0.2);
  for (std::size_t place = 0; place < scene->committed_velocity_values.size(); ++place) {
    if (grid::ToAxis({.value = static_cast<std::uint32_t>(place)}) != Axis::kX) {
      scene->committed_velocity_values[place] = 0.0;
    }
  }
  ASSERT_TRUE(WriteCarriedFields(*scene).has_value());
  const std::vector<double> carried = ComputeAllCarriedPressures(*scene);
  EXPECT_EQ(carried[own_place], 42.0);
  EXPECT_EQ(carried[other_place], kCarriedFallbackPressure);
  // The cell above the one with a pressure reads it one cell back.
  EXPECT_EQ(carried[FindBoxPlace(*scene, 4, 2, 2)], 42.0);
  EXPECT_EQ(carried[FindBoxPlace(*scene, 5, 2, 2)], kCarriedFallbackPressure);

  // Without a flow the cell keeps its own pressure, or the fallback.
  scene->committed_velocity_values.assign(scene->committed_velocity_values.size(), 0.0);
  ASSERT_TRUE(WriteCarriedFields(*scene).has_value());
  const std::vector<double> still = ComputeAllCarriedPressures(*scene);
  EXPECT_EQ(still[own_place], 42.0);
  EXPECT_EQ(still[other_place], kCarriedFallbackPressure);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ComputeCarriedPressure, BigCellBesideSmallCells_UsesTheAreaWeightedFaceValue) {
  std::unique_ptr<CarriedScene> scene = BuildNamedScene("UniformExactFlowOnTwoSizeLevels");
  ASSERT_NE(scene, nullptr);
  const grid::GridTables tables = scene->test_grid.grid.tables(RunOn::kCpu);
  const CarriedPressureCall call = BuildCarriedReplayCall(*scene, scene->blocks);
  std::uint32_t big_cell_with_four_pieces = grid::kNoIndex;
  std::size_t big_cell_count = 0;
  std::size_t small_cell_count = 0;
  for (const std::uint32_t place : FindActivePlaces(*scene)) {
    const grid::SizeLevel size_level = grid::ToSizeLevel(tables, grid::ToCellBlockIndex(grid::CellPlaceIndex{place}));
    const grid::CellFacePieces pieces = grid::FindFacePieces(tables, {.value = place});
    if (size_level == grid::SizeLevel{0}) {
      ++big_cell_count;
      int x_piece_count = 0;
      for (int piece = 0; piece < pieces.count; ++piece) {
        x_piece_count += grid::ToAxis(pieces.faces[piece]) == Axis::kX ? 1 : 0;
      }
      if (x_piece_count > 2 && big_cell_with_four_pieces == grid::kNoIndex) {
        big_cell_with_four_pieces = place;
      }
    } else {
      ++small_cell_count;
    }
    // The same value, 0.125 m/s, on every X face piece gives it back exactly, whatever the number of face pieces.
    const CentreVelocity centre = ComputeCentreVelocity(call, place);
    EXPECT_EQ(centre.failure.error, PressureError::kNone);
    EXPECT_EQ(centre.velocity.x, 0.125) << place;
    EXPECT_EQ(centre.velocity.y, 0.0) << place;
    EXPECT_EQ(centre.velocity.z, 0.0) << place;
  }
  EXPECT_EQ(big_cell_count, 56U);
  EXPECT_EQ(small_cell_count, 64U);
  ASSERT_NE(big_cell_with_four_pieces, grid::kNoIndex);

  // Four different values on the 4 face pieces of that cell's side beside small cells: the side's value is their mean.
  const grid::CellFacePieces pieces = grid::FindFacePieces(tables, {.value = big_cell_with_four_pieces});
  std::size_t side_piece_count = 0;
  for (int piece = 0; piece < pieces.count; ++piece) {
    const grid::FacePlaceIndex face = pieces.faces[piece];
    const bool is_x_side_beside_small_cells =
        grid::ToAxis(face) == Axis::kX && grid::ToSizeLevel(tables, grid::ToCellBlockIndex(face)) == grid::SizeLevel{1};
    if (is_x_side_beside_small_cells) {
      scene->committed_velocity_values[face.value] = 0.125 * static_cast<double>(side_piece_count);
      ++side_piece_count;
    }
  }
  ASSERT_EQ(side_piece_count, 4U);
  ASSERT_TRUE(WriteCarriedFields(*scene).has_value());
  const CentreVelocity changed =
      ComputeCentreVelocity(BuildCarriedReplayCall(*scene, scene->blocks), big_cell_with_four_pieces);
  // The mean of 0, 0.125, 0.25 and 0.375 is 0.1875; the other side keeps 0.125. Which side is the low one does not
  // matter: the cell's mean is (0.125 + 0.1875) / 2.
  EXPECT_NEAR(changed.velocity.x, 0.15625, 1e-15);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ComputeCarriedPressure, UniformExactFlowOnTwoSizeLevels_KeepsUniformPressure) {
  std::unique_ptr<CarriedScene> scene = BuildNamedScene("UniformExactFlowOnTwoSizeLevels");
  ASSERT_NE(scene, nullptr);
  const std::vector<double> carried = ComputeAllCarriedPressures(*scene);
  for (const std::uint32_t place : FindActivePlaces(*scene)) {
    EXPECT_NEAR(carried[place], 5.0, 1e-12) << place;
  }
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ComputeCarriedPressure, BadSettings_AreBadInputAndChangeNothing) {
  std::unique_ptr<CarriedScene> scene = BuildNamedScene("UniformFlowLinearPressure");
  ASSERT_NE(scene, nullptr);
  const std::array<double, 3> bad_steps = {kNaN, -0.5, std::numeric_limits<double>::infinity()};
  for (const double step_duration : bad_steps) {
    scene->step_duration = step_duration;
    const std::expected<void, PressureFailure> carried = ComputeCarriedInScene(*scene, scene->blocks);
    ASSERT_FALSE(carried.has_value());
    EXPECT_EQ(carried.error().error, PressureError::kBadInput);
  }
  scene->step_duration = 0.5;
  scene->fallback_pressure = kNaN;
  const std::expected<void, PressureFailure> carried = ComputeCarriedInScene(*scene, scene->blocks);
  ASSERT_FALSE(carried.has_value());
  EXPECT_EQ(carried.error().error, PressureError::kBadInput);
  const std::expected<std::vector<double>, PressureFailure> read = ReadCarriedPressure(*scene);
  ASSERT_TRUE(read.has_value());
  for (const double value : *read) {
    EXPECT_EQ(value, kCarriedStartingPressure);
  }
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ComputeCarriedPressure, RangeOutsideTheGrid_IsBadInput) {
  std::unique_ptr<CarriedScene> scene = BuildNamedScene("UniformFlowLinearPressure");
  ASSERT_NE(scene, nullptr);
  const std::expected<void, PressureFailure> carried =
      ComputeCarriedInScene(*scene, {.first_block = scene->blocks.block_count - 1, .block_count = 2});
  ASSERT_FALSE(carried.has_value());
  EXPECT_EQ(carried.error().error, PressureError::kBadInput);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ComputeCarriedPressure, CarriedAndCommittedAreOneArray_IsBadInput) {
  std::unique_ptr<CarriedScene> scene = BuildNamedScene("UniformFlowLinearPressure");
  ASSERT_NE(scene, nullptr);
  const std::expected<void, PressureFailure> carried = ComputeCarriedPressure(
      scene->test_grid.grid,
      scene->blocks,
      scene->committed_pressure,
      scene->has_committed_pressure,
      scene->committed_velocity,
      scene->step_duration,
      scene->fallback_pressure,
      scene->committed_pressure,
      *scene->held.buffers
  );
  ASSERT_FALSE(carried.has_value());
  EXPECT_EQ(carried.error().error, PressureError::kBadInput);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ComputeCarriedPressure, BuffersOfFewerBlocks_AreWrongGridVersion) {
  std::unique_ptr<CarriedScene> scene = BuildNamedScene("UniformFlowLinearPressure");
  ASSERT_NE(scene, nullptr);
  ASSERT_EQ(scene->blocks.block_count, 2U);
  // The grid has 2 cell blocks; these buffers were built for 1.
  std::expected<PressureBuffersHeld, PressureFailure> held = BuildHeldPressureBuffers(
      {
          .max_cells = 64,
          .max_face_pieces = 240,
          .max_corners = 125,
          .max_air_pockets = 8,
          .max_free_solids = 1,
          .max_free_solid_pushes = 64,
          .size_level_count = 1,
      },
      RunOn::kCpu
  );
  ASSERT_TRUE(held.has_value());
  const std::expected<void, PressureFailure> carried = ComputeCarriedPressure(
      scene->test_grid.grid,
      scene->blocks,
      scene->committed_pressure,
      scene->has_committed_pressure,
      scene->committed_velocity,
      scene->step_duration,
      scene->fallback_pressure,
      scene->carried_pressure,
      *held->buffers
  );
  ASSERT_FALSE(carried.has_value());
  EXPECT_EQ(carried.error().error, PressureError::kWrongGridVersion);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ComputeCarriedPressure, MarkOfTwo_IsBadInputAtTheLowestCell) {
  std::unique_ptr<CarriedScene> scene = BuildNamedScene("UniformFlowLinearPressure");
  ASSERT_NE(scene, nullptr);
  const std::uint32_t low_place = FindBoxPlace(*scene, 2, 1, 1);
  const std::uint32_t high_place = FindBoxPlace(*scene, 2, 3, 3);
  scene->has_committed_pressure_values[high_place] = 2;
  scene->has_committed_pressure_values[low_place] = 2;
  ASSERT_TRUE(WriteCarriedFields(*scene).has_value());
  const std::expected<void, PressureFailure> carried = ComputeCarriedInScene(*scene, scene->blocks);
  ASSERT_FALSE(carried.has_value());
  EXPECT_EQ(carried.error().error, PressureError::kBadInput);
  EXPECT_EQ(carried.error().cell_index.value, low_place);
  EXPECT_EQ(carried.error().magnitude, 2.0);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ComputeCarriedPressure, PressureNotFiniteWhereMarked_IsBadInputAndUnmarkedIsNotRead) {
  std::unique_ptr<CarriedScene> scene = BuildNamedScene("UniformFlowLinearPressure");
  ASSERT_NE(scene, nullptr);
  const std::uint32_t bad_place = FindBoxPlace(*scene, 3, 2, 2);
  const std::uint32_t unmarked_place = FindBoxPlace(*scene, 1, 1, 1);
  scene->committed_pressure_values[unmarked_place] = kNaN;
  scene->has_committed_pressure_values[unmarked_place] = 0;
  ASSERT_TRUE(WriteCarriedFields(*scene).has_value());
  EXPECT_TRUE(ComputeCarriedInScene(*scene, scene->blocks).has_value());

  scene->committed_pressure_values[bad_place] = kNaN;
  ASSERT_TRUE(WriteCarriedFields(*scene).has_value());
  const std::expected<void, PressureFailure> carried = ComputeCarriedInScene(*scene, scene->blocks);
  ASSERT_FALSE(carried.has_value());
  EXPECT_EQ(carried.error().error, PressureError::kBadInput);
  // The cell itself reads it first, and no cell of a lower place reads it.
  EXPECT_EQ(carried.error().cell_index.value, bad_place);
  EXPECT_TRUE(std::isnan(carried.error().magnitude));
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ComputeAxisBackPoint, OffsetBeyondWhatACellIdNames_IsNotNameable) {
  // 0.1 m cells: the offset in cells is -travel / 0.1. 2^20 cells back is the last one that can be named.
  const AxisBackPoint at_limit = ComputeAxisBackPoint(5, 1048576.0 * 0.1, 0.1);
  EXPECT_TRUE(at_limit.is_nameable);
  const AxisBackPoint beyond_limit = ComputeAxisBackPoint(5, 1048577.0 * 0.1, 0.1);
  EXPECT_FALSE(beyond_limit.is_nameable);
  const AxisBackPoint beyond_limit_forward = ComputeAxisBackPoint(5, -1048577.0 * 0.1, 0.1);
  EXPECT_FALSE(beyond_limit_forward.is_nameable);
  const AxisBackPoint infinite_travel = ComputeAxisBackPoint(5, std::numeric_limits<double>::infinity(), 0.1);
  EXPECT_FALSE(infinite_travel.is_nameable);
  const AxisBackPoint not_a_number_travel = ComputeAxisBackPoint(5, kNaN, 0.1);
  EXPECT_FALSE(not_a_number_travel.is_nameable);
  // The unnameable fields mean 0, as the header of the step says.
  EXPECT_EQ(infinite_travel.lower_corner_coord, 0);
  EXPECT_EQ(infinite_travel.fraction, 0.0);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ComputeCarriedPressure, BackPointNoCellIdCanName_KeepsOwnOrFallback) {
  std::unique_ptr<CarriedScene> scene = BuildNamedScene("UniformFlowLinearPressure");
  ASSERT_NE(scene, nullptr);
  const std::uint32_t marked_place = FindBoxPlace(*scene, 3, 2, 2);
  const std::uint32_t unmarked_place = FindBoxPlace(*scene, 3, 1, 1);
  scene->has_committed_pressure_values[unmarked_place] = 0;
  ASSERT_TRUE(WriteCarriedFields(*scene).has_value());
  // 0.1 m/s along X for 1e30 s is far beyond the cells a cell id can name, so no corner can be read. An infinite
  // step_duration is a bad setting and never gets here.
  scene->step_duration = 1e30;
  const std::vector<double> committed_values = scene->committed_pressure_values;
  const std::vector<double> carried = ComputeAllCarriedPressures(*scene);
  ASSERT_FALSE(carried.empty());
  EXPECT_EQ(carried[marked_place], committed_values[marked_place]);
  EXPECT_EQ(carried[unmarked_place], kCarriedFallbackPressure);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ComputeCarriedPressure, BadValueOfANeighbour_ReportsTheValuesCellNotTheReadingCell) {
  std::unique_ptr<CarriedScene> scene = BuildNamedScene("UniformFlowLinearPressure");
  ASSERT_NE(scene, nullptr);
  // A flow of -0.2 m/s along X for 0.5 s is one cell towards +X, so a cell reads itself and its +X neighbour.
  for (std::size_t place = 0; place < scene->committed_velocity_values.size(); ++place) {
    const bool is_x_face = grid::ToAxis({.value = static_cast<std::uint32_t>(place)}) == Axis::kX;
    scene->committed_velocity_values[place] = is_x_face ? -0.2 : 0.0;
  }
  const std::uint32_t bad_place = FindBoxPlace(*scene, 3, 2, 2);
  const std::uint32_t reading_neighbour_place = FindBoxPlace(*scene, 2, 2, 2);
  ASSERT_LT(reading_neighbour_place, bad_place);
  scene->committed_pressure_values[bad_place] = kNaN;
  ASSERT_TRUE(WriteCarriedFields(*scene).has_value());
  const std::expected<void, PressureFailure> carried = ComputeCarriedInScene(*scene, scene->blocks);
  ASSERT_FALSE(carried.has_value());
  EXPECT_EQ(carried.error().error, PressureError::kBadInput);
  // The failure names the cell the bad value belongs to; the lowest reading cell decides which failure is reported,
  // and here it is the neighbour that reads the value as a corner.
  EXPECT_EQ(carried.error().cell_index.value, bad_place);
  EXPECT_NE(carried.error().cell_index.value, reading_neighbour_place);
  EXPECT_TRUE(std::isnan(carried.error().magnitude));
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ComputeCarriedPressure, VelocityNotFinite_IsBadInputWithTheFacePiece) {
  std::unique_ptr<CarriedScene> scene = BuildNamedScene("UniformFlowLinearPressure");
  ASSERT_NE(scene, nullptr);
  const grid::GridTables tables = scene->test_grid.grid.tables(RunOn::kCpu);
  const std::uint32_t cell_place = FindBoxPlace(*scene, 2, 2, 2);
  const grid::CellFacePieces pieces = grid::FindFacePieces(tables, {.value = cell_place});
  ASSERT_EQ(pieces.count, 6);
  std::uint32_t bad_face = grid::kNoIndex;
  for (int piece = 0; piece < pieces.count; ++piece) {
    if (grid::ToAxis(pieces.faces[piece]) == Axis::kY) {
      bad_face = pieces.faces[piece].value;
    }
  }
  ASSERT_NE(bad_face, grid::kNoIndex);
  scene->committed_velocity_values[bad_face] = std::numeric_limits<double>::infinity();
  ASSERT_TRUE(WriteCarriedFields(*scene).has_value());
  const std::expected<void, PressureFailure> carried = ComputeCarriedInScene(*scene, scene->blocks);
  ASSERT_FALSE(carried.has_value());
  EXPECT_EQ(carried.error().error, PressureError::kBadInput);
  EXPECT_EQ(carried.error().face_piece_index.value, bad_face);
  // The face piece is a side of two cells; the lower place of them is the first to read it.
  const std::uint32_t low_cell = grid::FindCellLow(tables, {.value = bad_face}).value;
  const std::uint32_t high_cell = grid::FindCellHigh(tables, {.value = bad_face}).value;
  EXPECT_EQ(carried.error().cell_index.value, std::min(low_cell, high_cell));
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ComputeCarriedPressure, RangeOfSomeBlocks_WritesOnlyTheirCells) {
  std::unique_ptr<CarriedScene> whole_scene = BuildNamedScene("UnstructuredFieldsOnFourBlocks");
  std::unique_ptr<CarriedScene> part_scene = BuildNamedScene("UnstructuredFieldsOnFourBlocks");
  ASSERT_NE(whole_scene, nullptr);
  ASSERT_NE(part_scene, nullptr);
  ASSERT_EQ(whole_scene->blocks.block_count, 4U);
  const std::vector<double> whole = ComputeAllCarriedPressures(*whole_scene);
  ASSERT_TRUE(ComputeCarriedInScene(*part_scene, {.first_block = 1, .block_count = 2}).has_value());
  const std::expected<std::vector<double>, PressureFailure> part = ReadCarriedPressure(*part_scene);
  ASSERT_TRUE(part.has_value());
  for (std::size_t place = 0; place < part->size(); ++place) {
    const bool is_in_range = place >= 64U && place < 192U;
    EXPECT_EQ((*part)[place], is_in_range ? whole[place] : kCarriedStartingPressure) << place;
  }
}

}  // namespace
}  // namespace fluidity::pressure
