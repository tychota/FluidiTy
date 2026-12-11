#include "fluidity/pressure/testing/coupling_scene_steps.h"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "fluidity/base/axis.h"
#include "fluidity/base/run_on.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/pressure/pressure_solve.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

// clang-tidy: a test expands one branch for each EXPECT_ macro, so a loop of checks counts as complex.
// NOLINTBEGIN(readability-function-cognitive-complexity)

TEST(BuildSolveOutputs, Counts_SizeTheBlobArrayAndTheFaceArray) {
  const auto scene = BuildHydrostaticColumn(RunOn::kCpu, 2);
  ASSERT_TRUE(scene.has_value());
  const auto outputs =
      BuildSolveOutputs((*scene)->test_grid.grid, {.sealed_gas_blob_count = 2, .blocking_material_face_count = 3});
  ASSERT_NE(outputs, nullptr);
  EXPECT_EQ(outputs->sealed_gas_pressure.size(), 2U);
  EXPECT_EQ(outputs->material_velocity.size(), 3U);
  EXPECT_EQ(outputs->arrays.sealed_gas_pressure.size(), 2U);
  EXPECT_EQ(outputs->arrays.blocking_material_velocity_after_pressure.size(), 3U);
  const auto empty = BuildSolveOutputs((*scene)->test_grid.grid, {});
  ASSERT_NE(empty, nullptr);
  EXPECT_TRUE(empty->arrays.sealed_gas_pressure.empty());
  EXPECT_TRUE(empty->arrays.blocking_material_velocity_after_pressure.empty());
}

TEST(ApplyVelocityBeforePressure, NothingCarried_StartsTheZFacesWithGravityChangeAdded) {
  const auto scene = BuildHydrostaticColumn(RunOn::kCpu, 2);
  ASSERT_TRUE(scene.has_value());
  ApplyVelocityBeforePressure(**scene, {}, {.start_velocity = 0.5, .gravity_change = -0.25});
  const std::size_t face_place_count = ComputeFacePlaceCount((*scene)->test_grid.grid);
  ASSERT_GT(face_place_count, 0U);
  for (std::size_t place = 0; place < face_place_count; ++place) {
    const bool is_z_face = grid::ToAxis(grid::FacePlaceIndex{static_cast<std::uint32_t>(place)}) == Axis::kZ;
    EXPECT_EQ((*scene)->arrays.velocity_before_pressure.data()[place], is_z_face ? 0.25 : 0.0) << "place " << place;
  }
}

TEST(ApplyVelocityBeforePressure, Carried_ReplacesTheStartWithGravityChangeAdded) {
  const auto scene = BuildHydrostaticColumn(RunOn::kCpu, 2);
  ASSERT_TRUE(scene.has_value());
  const std::size_t face_place_count = ComputeFacePlaceCount((*scene)->test_grid.grid);
  std::vector<double> carried(face_place_count);
  for (std::size_t place = 0; place < face_place_count; ++place) {
    carried[place] = static_cast<double>(place);
  }
  ApplyVelocityBeforePressure(**scene, carried, {.start_velocity = 9.0, .gravity_change = -0.5});
  for (std::size_t place = 0; place < face_place_count; ++place) {
    const bool is_z_face = grid::ToAxis(grid::FacePlaceIndex{static_cast<std::uint32_t>(place)}) == Axis::kZ;
    const double expected = static_cast<double>(place) + (is_z_face ? -0.5 : 0.0);
    EXPECT_EQ((*scene)->arrays.velocity_before_pressure.data()[place], expected) << "place " << place;
  }
}

TEST(SolveEquationInputs, HydrostaticColumn_SolvesWithConnectionPiecesListed) {
  const auto scene = BuildHydrostaticColumn(RunOn::kCpu, 2);
  ASSERT_TRUE(scene.has_value());
  const auto outputs = BuildSolveOutputs((*scene)->test_grid.grid, {});
  ASSERT_NE(outputs, nullptr);
  const SolveSettings settings;
  const StepSolution solution = SolveEquationInputs(**scene, (*scene)->inputs(), settings, *outputs);
  ASSERT_TRUE(solution.solved);
  EXPECT_FALSE(solution.connection_pieces.empty());
  const std::vector<double> carried =
      CopyConnectionVelocity((*scene)->test_grid.grid, *outputs, solution.connection_pieces);
  ASSERT_EQ(carried.size(), ComputeFacePlaceCount((*scene)->test_grid.grid));
  std::vector<bool> is_connection(carried.size(), false);
  for (const std::uint32_t place : solution.connection_pieces) {
    is_connection[place] = true;
    EXPECT_EQ(carried[place], outputs->velocity.values.data()[place]);
  }
  for (std::size_t place = 0; place < carried.size(); ++place) {
    if (!is_connection[place]) {
      EXPECT_EQ(carried[place], 0.0) << "place " << place;
    }
  }
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::pressure
