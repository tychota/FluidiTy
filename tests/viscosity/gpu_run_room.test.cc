// The room of the GPU runs of the settling scenes, checked on the CPU.
//
// GpuSceneRun builds the pressure equations of every step on a GPU twin (pressure::BuildGpuEquationMirror), whose
// buffers keep the free solid room ComputeTwinFreeSolidRoom gives. BuildPressureEquations checks the pushes against
// that room on both processors, and a step with more pushes than the room stops before it solves (kBadInput). Each test
// builds a settling scene the GPU tests run, takes the sizes of its twin's buffers (BuildGpuMirrorSizes) and builds the
// scene's equations on the CPU into buffers of those sizes: what the GPU run's first step builds, without a GPU. With
// the pressure tests' default room (64 pushes) the design-size cube (384 pushes) and sphere fail that build, which is
// what the GPU runs did before the twin took the scene's room.

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <expected>
#include <iostream>
#include <memory>
#include <string>

#include "fluidity/base/run_on.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/testing/gpu_equation_mirror.h"
#include "fluidity/pressure/testing/pressure_scenes.h"
#include "fluidity/viscosity/testing/gpu_scene_run.h"
#include "fluidity/viscosity/testing/rate_point_fixture.h"
#include "fluidity/viscosity/testing/viscosity_scenes.h"

namespace fluidity::viscosity {
namespace {

using testing::RatePointFixture;

// Builds the equations of `inputs` on the CPU into buffers of `sizes`; the error of the build, kNone when it built.
pressure::PressureError
BuildEquationsInRoom(const pressure::EquationInputs& inputs, const pressure::BufferSizes& sizes) {
  std::expected<pressure::PressureBuffersHeld, pressure::PressureFailure> held =
      pressure::BuildHeldPressureBuffers(sizes, RunOn::kCpu);
  if (!held.has_value()) {
    return held.error().error;
  }
  const std::expected<pressure::PressureEquations, pressure::PressureFailure> equations =
      pressure::BuildPressureEquations(inputs, *held->buffers);
  return equations.has_value() ? pressure::PressureError::kNone : equations.error().error;
}

// Checks that the twin of the first step of `fixture`'s scene, named `name`, has room for its free solids and pushes,
// and, when the scene has more pushes than the default room, that the default room fails the build with kBadInput.
void CheckTwinHasRoom(const RatePointFixture& fixture, const std::string& name) {
  const pressure::EquationInputs inputs = testing::BuildStepEquationInputs(*fixture.scene);
  const std::uint32_t block_count = fixture.staggered_grid().counts().cell_blocks;
  const pressure::BufferSizes twin_sizes =
      pressure::BuildGpuMirrorSizes(block_count, inputs, testing::ComputeTwinFreeSolidRoom(inputs));
  std::cout << name << ": " << inputs.free_solids.size() << " free solids, " << inputs.free_solid_pushes.size()
            << " pushes; the twin's room " << twin_sizes.max_free_solids << " and " << twin_sizes.max_free_solid_pushes
            << "\n";
  EXPECT_GE(twin_sizes.max_free_solids, inputs.free_solids.size()) << name;
  EXPECT_GE(twin_sizes.max_free_solid_pushes, inputs.free_solid_pushes.size()) << name;
  EXPECT_EQ(BuildEquationsInRoom(inputs, twin_sizes), pressure::PressureError::kNone) << name;
  const pressure::BufferSizes default_sizes = pressure::BuildGpuMirrorSizes(block_count, inputs, {});
  const bool is_above_default_room = inputs.free_solid_pushes.size() > default_sizes.max_free_solid_pushes;
  if (is_above_default_room) {
    EXPECT_EQ(BuildEquationsInRoom(inputs, default_sizes), pressure::PressureError::kBadInput) << name;
  }
}

// The design-size cube of CubeSettlingInSyrup_StokesLinearityAtDesignSize and NearWallCorrectedStokesAtDesignSize: 8
// cells across, so 6 x 64 = 384 pushes, six times the default room.
TEST(GpuRunRoom, DesignSizeSettlingCube_TwinHasRoomForItsPushes) {
  const std::unique_ptr<RatePointFixture> fixture =
      testing::BuildRatePointFixture(testing::BuildDesignSettlingCubeSettings(10.0, 2800.0));
  ASSERT_NE(fixture, nullptr);
  ASSERT_EQ(fixture->scene->free_solids.size(), 1U);
  EXPECT_EQ(testing::BuildStepEquationInputs(*fixture->scene).free_solid_pushes.size(), 384U);
  CheckTwinHasRoom(*fixture, "design-size settling cube");
}

// The design-size sphere of SettlingSphereAtDesignSize: 2.5 cells in radius.
TEST(GpuRunRoom, DesignSizeSettlingSphere_TwinHasRoomForItsPushes) {
  const std::unique_ptr<RatePointFixture> fixture =
      testing::BuildRatePointFixture(testing::BuildDesignSettlingSphereSettings());
  ASSERT_NE(fixture, nullptr);
  ASSERT_EQ(fixture->scene->free_solids.size(), 1U);
  CheckTwinHasRoom(*fixture, "design-size settling sphere");
}

// The sphere of SettlingSphere_MatchesCpu: the box of 0.08 m with cells of 5 mm, near the default room.
TEST(GpuRunRoom, SmallSettlingSphere_TwinHasRoomForItsPushes) {
  const std::unique_ptr<RatePointFixture> fixture = testing::BuildRatePointFixture(testing::SettlingSphereSettings{});
  ASSERT_NE(fixture, nullptr);
  ASSERT_EQ(fixture->scene->free_solids.size(), 1U);
  CheckTwinHasRoom(*fixture, "settling sphere, 0.08 m box");
}

}  // namespace
}  // namespace fluidity::viscosity
