// The pieces of the pressure solve that take the velocities of the blocking-material faces and of the free solids as
// given: the forms with CoupledVelocities of pressure/coupled_solve_pieces.h (ComputeVolumeError, ComputeCoupledPush,
// ComputeOwnWeight with a scale for the material faces, CheckFlowImbalance). The joint solve of velocity and pressure
// calls them, since there the faces and the solids are velocity unknowns, not eliminated.

#include "fluidity/pressure/coupled_solve_pieces.h"

#include <gtest/gtest.h>

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/mat3.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/pressure/flow_imbalance.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_equations_steps.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_solve.h"
#include "fluidity/pressure/pressure_solve_steps.h"
#include "fluidity/pressure/solve_pieces_steps.h"
#include "fluidity/pressure/testing/box_scenes.h"
#include "fluidity/pressure/testing/held_values.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

// clang-tidy: a test expands one branch for each EXPECT_ macro, so a loop of checks counts as complex.
// NOLINTBEGIN(readability-function-cognitive-complexity)

constexpr double kSentinel = 7777.0;  // Written before a call, so a place the call forgets to write shows.

void CheckNearRelative(double actual, double expected, double relative_tolerance) {
  EXPECT_NEAR(actual, expected, relative_tolerance * std::abs(expected));
}

// A buffer on the CPU that holds `values`; empty when the memory fails.
std::optional<Buffer<double>> BuildBufferOf(std::span<const double> values) {
  std::expected<Buffer<double>, BufferError> built = BuildBuffer<double>(RunOn::kCpu, values.size());
  if (!built.has_value()) {
    return std::nullopt;
  }
  for (std::size_t index = 0; index < values.size(); ++index) {
    built->data()[index] = values[index];
  }
  return std::move(*built);
}

// `count` numbers in [-0.5, 0.5) that only `seed` decides (a linear congruential generator, the same on every
// platform): the motion of a free solid in the tests.
// clang-tidy: the seed and the count are two numbers, named for what they hold.
// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
std::vector<double> BuildSeededMotion(std::uint32_t seed, std::size_t count) {
  std::vector<double> values;
  values.reserve(count);
  std::uint32_t state = seed;
  for (std::size_t index = 0; index < count; ++index) {
    state = (state * 1664525U) + 1013904223U;
    values.push_back((static_cast<double>(state) / 4294967296.0) - 0.5);
  }
  return values;
}

// ---- The fixtures ----

// A free solid of 2 kg and an inertia of 0.5 kg m2 about each axis.
FreeSolidInertia BuildSolidOfTwoKilograms() {
  const Mat3 inertia = {.xx = 0.5, .xy = 0, .xz = 0, .yx = 0, .yy = 0.5, .yz = 0, .zx = 0, .zy = 0, .zz = 0.5};
  return {.mass = 2.0, .inertia_at_start = inertia};
}

// The push of free solid 0 on the equation `equation_index`: force_per_pressure {0.01, 0, 0.02} N/Pa and
// torque_per_pressure {0, 0.001, 0} N m/Pa.
FreeSolidPush BuildHandPush(std::uint32_t equation_index) {
  return {
      .solid_index = 0,
      .equation_index = equation_index,
      .force_per_pressure = {.x = 0.01, .y = 0.0, .z = 0.02},
      .torque_per_pressure = {.x = 0.0, .y = 0.001, .z = 0.0},
  };
}

// The push sums (N and N m) that a pressure of `cell_pressure` Pa in the cell of `push` gives its solid.
FreeSolidPushSum BuildPushSum(const FreeSolidPush& push, double cell_pressure) {
  const Vec3 force = {
      .x = push.force_per_pressure.x * cell_pressure,
      .y = push.force_per_pressure.y * cell_pressure,
      .z = push.force_per_pressure.z * cell_pressure,
  };
  const Vec3 torque = {
      .x = push.torque_per_pressure.x * cell_pressure,
      .y = push.torque_per_pressure.y * cell_pressure,
      .z = push.torque_per_pressure.z * cell_pressure,
  };
  return {.force = force, .torque = torque};
}

// ---- The two-cell material fixture ----

// Two liquid cells of 0.1 m side by side, (1,1,1) low and (2,1,1) high, with the piece between them blocked by a
// material of A 0.01 m2 and m 0.5 kg in a step of 0.01 s: g = dt A^2 / m = 2e-6 m3/(Pa s). The cells have no connection
// and no squeeze allowance, so every value of the pieces is the material's, and, when `has_solid`, one free solid of 2
// kg that pushes on the low cell (force_per_pressure {0.01, 0, 0.02} N/Pa, torque_per_pressure {0, 0.001, 0} N m/Pa).
struct TwoCellMaterial {
  std::unique_ptr<BoxScene> scene;
  std::vector<BlockingMaterialFace> faces;
  std::vector<double> motion_before_pressure;
  PressureEquations equations;
  std::uint32_t low_place = 0;
  std::uint32_t high_place = 0;
};

struct TwoCellContent {
  double velocity_before_pressure = 0.0;  // m/s, of the material.
  double coverage_volume_rate = 0.0;  // m3/s, of the material.
  bool has_face = true;
  bool has_solid = false;
  bool gives_motion_before_pressure = false;  // Gives the equations 6 numbers for the solid.
};

bool BuildTwoCellMaterial(const TwoCellContent& options, TwoCellMaterial& built) {
  built.scene = BuildBoxScene({.x = 4, .y = 4, .z = 4}, BoxBuffers::kBuild, 4);
  EXPECT_NE(built.scene, nullptr);
  if (built.scene == nullptr) {
    return false;
  }
  BoxScene& scene = *built.scene;
  scene.MakeLiquid({.x = 1, .y = 1, .z = 1});
  scene.MakeLiquid({.x = 2, .y = 1, .z = 1});
  built.low_place = scene.PlaceOf({.x = 1, .y = 1, .z = 1});
  built.high_place = scene.PlaceOf({.x = 2, .y = 1, .z = 1});
  const grid::FacePlaceIndex piece = scene.FindFaceBetween({.x = 1, .y = 1, .z = 1}, {.x = 2, .y = 1, .z = 1});
  EXPECT_NE(piece.value, grid::kNoIndex);
  if (options.has_face) {
    built.faces.push_back({
        .face_piece_index = piece,
        .material_set = 0,
        .blocked_area = 0.01,
        .face_mass = 0.5,
        .velocity_before_pressure = options.velocity_before_pressure,
        .coverage_volume_rate = options.coverage_volume_rate,
    });
  }
  if (options.has_solid) {
    scene.arrays.free_solids.push_back(BuildSolidOfTwoKilograms());
    scene.arrays.free_solid_pushes.push_back(BuildHandPush(scene.EquationIndexOf(built.low_place)));
  }
  if (options.has_solid && options.gives_motion_before_pressure) {
    built.motion_before_pressure = BuildSeededMotion(11, 6);
  }
  EquationInputs inputs = scene.inputs();
  inputs.geometry.step_duration = 0.01;
  inputs.blocking_material_faces = std::span<const BlockingMaterialFace>(built.faces);
  inputs.free_solid_motion_before_pressure = std::span<const double>(built.motion_before_pressure);
  const std::expected<PressureEquations, PressureFailure> equations =
      BuildPressureEquations(inputs, *scene.held.buffers);
  EXPECT_TRUE(equations.has_value());
  if (!equations.has_value()) {
    return false;
  }
  built.equations = *equations;
  return true;
}

// The arrays of a call on a scene whose grid is `staggered_grid`: pressure and velocity of value 0, outputs of
// kSentinel.
struct CallArrays {
  std::unique_ptr<HeldCellValues<double>> pressure;
  std::unique_ptr<HeldFaceValues<double>> velocity;
  std::unique_ptr<HeldCellValues<double>> volume_error;
  std::unique_ptr<HeldCellValues<double>> own_weight;
  Buffer<double> gas_pressure;
  Buffer<double> gas_output;
};

// With no sealed gas blob the blob buffers hold no value.
bool BuildCallArrays(const grid::StaggeredGrid& staggered_grid, CallArrays& arrays) {
  arrays.pressure = BuildHeldCellValuesOnHeap<double>(staggered_grid, 0.0);
  arrays.velocity = BuildHeldFaceValuesOnHeap<double>(staggered_grid, 0.0);
  arrays.volume_error = BuildHeldCellValuesOnHeap<double>(staggered_grid, kSentinel);
  arrays.own_weight = BuildHeldCellValuesOnHeap<double>(staggered_grid, kSentinel);
  auto built_gas = BuildBuffer<double>(RunOn::kCpu, 0);
  auto built_output = BuildBuffer<double>(RunOn::kCpu, 0);
  const bool is_built = arrays.pressure != nullptr && arrays.velocity != nullptr && arrays.volume_error != nullptr
      && arrays.own_weight != nullptr && built_gas.has_value() && built_output.has_value();
  EXPECT_TRUE(is_built);
  if (!is_built) {
    return false;
  }
  arrays.gas_pressure = std::move(*built_gas);
  arrays.gas_output = std::move(*built_output);
  return true;
}

std::expected<void, PressureFailure> ComputeCoupledVolumeError(
    const PressureEquations& equations,
    CallArrays& arrays,
    CoupledVelocities coupled,
    GivenTerms given_terms
) {
  return ComputeVolumeError(
      equations,
      arrays.pressure->values,
      arrays.gas_pressure,
      arrays.velocity->values,
      coupled,
      given_terms,
      arrays.volume_error->values,
      arrays.gas_output
  );
}

TEST(ComputeVolumeError, GivenMaterialVelocity) {
  // The two-cell fixture, velocity 0, a material velocity w of 0.3 m/s (A w = 0.01 x 0.3 = 3e-3 m3/s from the low cell
  // to the high cell), with no squeeze allowance and no connection. The volume error of a cell is the material's alone:
  // -3e-3 m3/s in the low cell and +3e-3 in the high cell more than with w = 0, and that holds at every pressure:
  // the given w is not recovered from the pressure, so no term g (p_low - p_high) = 2e-6 x 1 is added to it (the
  // A24 form would add -2e-6 at p = (1, 0)).
  TwoCellMaterial cells;
  ASSERT_TRUE(BuildTwoCellMaterial({}, cells));
  CallArrays arrays;
  ASSERT_TRUE(BuildCallArrays(cells.scene->test_grid.grid, arrays));
  auto still = BuildBufferOf(std::array<double, 1>{0.0});
  auto moving = BuildBufferOf(std::array<double, 1>{0.3});
  ASSERT_TRUE(still.has_value() && moving.has_value());
  const std::array<std::array<double, 2>, 2> pressures = {{{0.0, 0.0}, {1.0, 0.0}}};
  for (const std::array<double, 2>& pair : pressures) {
    arrays.pressure->values.data()[cells.low_place] = pair[0];
    arrays.pressure->values.data()[cells.high_place] = pair[1];
    ASSERT_TRUE(ComputeCoupledVolumeError(
                    cells.equations,
                    arrays,
                    {.blocking_material_velocity = &*still},
                    GivenTerms::kLeftOut
    )
                    .has_value());
    const double low_at_rest = arrays.volume_error->values.data()[cells.low_place];
    const double high_at_rest = arrays.volume_error->values.data()[cells.high_place];
    ASSERT_TRUE(ComputeCoupledVolumeError(
                    cells.equations,
                    arrays,
                    {.blocking_material_velocity = &*moving},
                    GivenTerms::kLeftOut
    )
                    .has_value());
    CheckNearRelative(arrays.volume_error->values.data()[cells.low_place] - low_at_rest, -0.003, 1e-15);
    CheckNearRelative(arrays.volume_error->values.data()[cells.high_place] - high_at_rest, 0.003, 1e-15);
    // The whole value, not only the difference: nothing but A w is in it.
    CheckNearRelative(arrays.volume_error->values.data()[cells.low_place], -0.003, 1e-15);
    CheckNearRelative(arrays.volume_error->values.data()[cells.high_place], 0.003, 1e-15);
  }
}

TEST(ComputeVolumeError, GivenMaterialVelocity_IncludedCountsTheFlowOfTheGivenVelocityLessTheCoverage) {
  // The material has a velocity before pressure of 0.2 m/s and a coverage volume rate of 1e-3 m3/s, so the build holds
  // A u* - coverage = 2e-3 - 1e-3 = 1e-3 m3/s from the low cell to the high cell. With kIncluded the cell's face flow
  // is that of the given w: A w - coverage = 3e-3 - 1e-3 = 2e-3 m3/s whatever u* is, so the low cell has -2e-3 and the
  // high cell +2e-3 at p = (0, 0). kLeftOut has no coverage and no velocity before pressure: -3e-3 and +3e-3.
  TwoCellMaterial cells;
  ASSERT_TRUE(BuildTwoCellMaterial({.velocity_before_pressure = 0.2, .coverage_volume_rate = 1e-3}, cells));
  CallArrays arrays;
  ASSERT_TRUE(BuildCallArrays(cells.scene->test_grid.grid, arrays));
  auto moving = BuildBufferOf(std::array<double, 1>{0.3});
  ASSERT_TRUE(moving.has_value());
  const CoupledVelocities coupled = {.blocking_material_velocity = &*moving};
  ASSERT_TRUE(ComputeCoupledVolumeError(cells.equations, arrays, coupled, GivenTerms::kIncluded).has_value());
  CheckNearRelative(arrays.volume_error->values.data()[cells.low_place], -0.002, 1e-15);
  CheckNearRelative(arrays.volume_error->values.data()[cells.high_place], 0.002, 1e-15);
  ASSERT_TRUE(ComputeCoupledVolumeError(cells.equations, arrays, coupled, GivenTerms::kLeftOut).has_value());
  CheckNearRelative(arrays.volume_error->values.data()[cells.low_place], -0.003, 1e-15);
  CheckNearRelative(arrays.volume_error->values.data()[cells.high_place], 0.003, 1e-15);
  // The pressure is not read for the material: another pressure gives the same bits.
  arrays.pressure->values.data()[cells.low_place] = 5.0;
  ASSERT_TRUE(ComputeCoupledVolumeError(cells.equations, arrays, coupled, GivenTerms::kLeftOut).has_value());
  EXPECT_EQ(
      std::bit_cast<std::uint64_t>(arrays.volume_error->values.data()[cells.low_place]),
      std::bit_cast<std::uint64_t>(-0.01 * 0.3)
  );
}

// ---- The free solid of the mixed-size scene ----

// The velocity after pressure of the solid-free scenes below is 0 on every face place, and p is 0 unless a test sets
// it.
struct MixedScene {
  std::unique_ptr<EquationScene> scene;
  std::vector<double> motion_before_pressure;
  PressureEquations equations;
};

bool BuildMixedScene(bool gives_motion_before_pressure, MixedScene& built) {
  auto scene = BuildMixedSizeScene(RunOn::kCpu, {.x = 4, .y = 4, .z = 4}, 0.0);
  EXPECT_TRUE(scene.has_value());
  if (!scene.has_value()) {
    return false;
  }
  built.scene = std::move(*scene);
  EquationInputs inputs = built.scene->inputs();
  if (gives_motion_before_pressure) {
    built.motion_before_pressure = BuildSeededMotion(3, 6);
    inputs.free_solid_motion_before_pressure = std::span<const double>(built.motion_before_pressure);
  }
  const std::expected<PressureEquations, PressureFailure> equations =
      BuildPressureEquations(inputs, *built.scene->held.buffers);
  EXPECT_TRUE(equations.has_value());
  if (!equations.has_value()) {
    return false;
  }
  built.equations = *equations;
  return true;
}

TEST(ComputeVolumeError, GivenFreeSolidMotion) {
  // Sign of the free-solid term. SolvePressure eliminates a free solid as xi - xi_before = dt G P with P = the
  // sum of push_e p_e (G = M^-1, unguided), and writes a cell's volume error as b - A p with -push_e . dt G P in it:
  // the coefficient of p_e' in the error of the cell of push e is -dt push_e^T G push_e', so the operator A holds the
  // term +dt push^T G push. The given-motion form puts -push_e . (xi - xi_before) in the cell, which is that term once
  // xi = xi_before + dt G P, and -push_e . xi for a search direction (kLeftOut, no motion before pressure). Test: the
  // mixed-size scene's solid (3 pushes on the equations 0, 1 and 4, force_per_pressure {0.01 (k + 1), 0, 0.02},
  // torque_per_pressure {0, 0.001 (k + 1), 0}), velocity 0 and p 0, a seeded motion xi and a seeded motion before
  // pressure: each pushed cell gets -push . (xi - xi_before) (kIncluded) or -push . xi (kLeftOut), computed here; every
  // other cell has 0. With no motion before pressure in the equations, kIncluded is kBadInput and kLeftOut works.
  MixedScene mixed;
  ASSERT_TRUE(BuildMixedScene(true, mixed));
  const grid::StaggeredGrid& staggered_grid = mixed.scene->test_grid.grid;
  CallArrays arrays;
  ASSERT_TRUE(BuildCallArrays(staggered_grid, arrays));
  const std::vector<double> motion = BuildSeededMotion(7, 6);
  auto given_motion = BuildBufferOf(motion);
  ASSERT_TRUE(given_motion.has_value());
  const CoupledVelocities coupled = {.free_solid_motion = &*given_motion};
  const PressureArrays& pressure_arrays = ToPressureArrays(*mixed.scene->held.buffers);
  const std::span<const FreeSolidPush> pushes = mixed.equations.free_solid_pushes;
  ASSERT_EQ(pushes.size(), 3U);
  const std::size_t cell_place_count = std::size_t{staggered_grid.counts().cell_blocks} * grid::kCellPlacesPerBlock;
  for (const GivenTerms given_terms : {GivenTerms::kIncluded, GivenTerms::kLeftOut}) {
    std::vector<double> expected(cell_place_count, 0.0);
    for (const FreeSolidPush& push : pushes) {
      const std::uint32_t place = pressure_arrays.cell_equations.data()[push.equation_index].cell_index.value;
      const std::array<double, 6> push_entries = {
          push.force_per_pressure.x,
          push.force_per_pressure.y,
          push.force_per_pressure.z,
          push.torque_per_pressure.x,
          push.torque_per_pressure.y,
          push.torque_per_pressure.z,
      };
      for (std::size_t entry = 0; entry < 6; ++entry) {
        const double change =
            given_terms == GivenTerms::kIncluded ? motion[entry] - mixed.motion_before_pressure[entry] : motion[entry];
        expected[place] -= push_entries[entry] * change;
      }
    }
    ASSERT_TRUE(ComputeCoupledVolumeError(mixed.equations, arrays, coupled, given_terms).has_value());
    std::size_t pushed_cell_count = 0;
    for (std::size_t place = 0; place < cell_place_count; ++place) {
      if (expected[place] != 0.0) {
        ++pushed_cell_count;
        CheckNearRelative(arrays.volume_error->values.data()[place], expected[place], 1e-14);
      } else {
        EXPECT_EQ(arrays.volume_error->values.data()[place], 0.0) << "place " << place;
      }
    }
    EXPECT_EQ(pushed_cell_count, 3U);
  }
  // No motion before pressure in the equations: kIncluded cannot count the change of the motion.
  MixedScene without_before;
  ASSERT_TRUE(BuildMixedScene(false, without_before));
  CallArrays other_arrays;
  ASSERT_TRUE(BuildCallArrays(without_before.scene->test_grid.grid, other_arrays));
  const auto included =
      ComputeCoupledVolumeError(without_before.equations, other_arrays, coupled, GivenTerms::kIncluded);
  ASSERT_FALSE(included.has_value());
  EXPECT_EQ(included.error().error, PressureError::kBadInput);
  for (std::size_t place = 0; place < cell_place_count; ++place) {
    EXPECT_EQ(other_arrays.volume_error->values.data()[place], kSentinel);
  }
  ASSERT_TRUE(
      ComputeCoupledVolumeError(without_before.equations, other_arrays, coupled, GivenTerms::kLeftOut).has_value()
  );
}

// ---- The pushes of the pressure ----

// One liquid cell of 0.1 m under a blocking material that lies on its top piece, which borders the solid cell above:
// the material has one solved end, the cell, the low end of the piece. Air below the cell, open over 0.01 m2 at a
// pressure distance of 0.1 m, step 0.01 s, material A 0.01 m2, m 0.5 kg and velocity before pressure 0: g = 2e-6 m3/(Pa
// s) and the velocity per pressure of the material is dt A / m = 2e-4 (m/s)/Pa. The air piece holds 1 m/s before
// pressure.
struct LiquidUnderLid {
  std::unique_ptr<BoxScene> scene;
  std::vector<BlockingMaterialFace> faces;
  PressureEquations equations;
  std::uint32_t liquid_place = 0;
  grid::FacePlaceIndex air_piece{.value = grid::kNoIndex};
};

bool BuildLiquidUnderLid(LiquidUnderLid& built) {
  built.scene = BuildBoxScene({.x = 4, .y = 4, .z = 4}, BoxBuffers::kBuild, 1);
  EXPECT_NE(built.scene, nullptr);
  if (built.scene == nullptr) {
    return false;
  }
  BoxScene& scene = *built.scene;
  scene.MakeAir({.x = 1, .y = 1, .z = 0});
  scene.MakeLiquid({.x = 1, .y = 1, .z = 1});
  scene.OpenPieces();
  built.air_piece = scene.FindFaceBetween({.x = 1, .y = 1, .z = 0}, {.x = 1, .y = 1, .z = 1});
  const grid::FacePlaceIndex lid = scene.FindFaceBetween({.x = 1, .y = 1, .z = 1}, {.x = 1, .y = 1, .z = 2});
  EXPECT_NE(built.air_piece.value, grid::kNoIndex);
  EXPECT_NE(lid.value, grid::kNoIndex);
  scene.snapshot.stored->face_pieces.data()[built.air_piece.value] = {.open_area = 0.01, .pressure_distance = 0.1};
  scene.arrays.velocity_before_pressure.data()[built.air_piece.value] = 1.0;
  built.faces.push_back({
      .face_piece_index = lid,
      .material_set = 0,
      .blocked_area = 0.01,
      .face_mass = 0.5,
      .velocity_before_pressure = 0.0,
      .coverage_volume_rate = 0.0,
  });
  EquationInputs inputs = scene.inputs();
  inputs.geometry.step_duration = 0.01;
  inputs.blocking_material_faces = std::span<const BlockingMaterialFace>(built.faces);
  const std::expected<PressureEquations, PressureFailure> equations =
      BuildPressureEquations(inputs, *scene.held.buffers);
  EXPECT_TRUE(equations.has_value());
  if (!equations.has_value()) {
    return false;
  }
  built.equations = *equations;
  built.liquid_place = scene.PlaceOf({.x = 1, .y = 1, .z = 1});
  return true;
}

TEST(ComputeCoupledPush, MaterialAndFreeSolid) {
  // The two-cell fixture: dt A (p_low - p_high) = 0.01 x 0.01 x (1 - 0) = 1e-4 N s for p = (1, 0) and -1e-4 N s for
  // p = (0, 1). The one-cell fixture under the lid, p = 3000 Pa, the solid cell above at 0: 1e-4 x 3000 = 0.3 N s. No
  // free solid in these scenes: the free-solid buffer holds no value and is not read.
  TwoCellMaterial cells;
  ASSERT_TRUE(BuildTwoCellMaterial({}, cells));
  CallArrays arrays;
  ASSERT_TRUE(BuildCallArrays(cells.scene->test_grid.grid, arrays));
  auto material_push = BuildBufferOf(std::array<double, 1>{kSentinel});
  auto no_solid_push = BuildBufferOf(std::span<const double>());
  ASSERT_TRUE(material_push.has_value() && no_solid_push.has_value());
  arrays.pressure->values.data()[cells.low_place] = 1.0;
  ASSERT_TRUE(ComputeCoupledPush(cells.equations, arrays.pressure->values, *material_push, *no_solid_push).has_value());
  CheckNearRelative(material_push->data()[0], 1e-4, 1e-15);
  arrays.pressure->values.data()[cells.low_place] = 0.0;
  arrays.pressure->values.data()[cells.high_place] = 1.0;
  ASSERT_TRUE(ComputeCoupledPush(cells.equations, arrays.pressure->values, *material_push, *no_solid_push).has_value());
  CheckNearRelative(material_push->data()[0], -1e-4, 1e-15);

  LiquidUnderLid lid;
  ASSERT_TRUE(BuildLiquidUnderLid(lid));
  auto lid_pressure = BuildHeldCellValues<double>(lid.scene->test_grid.grid, 0.0);
  ASSERT_TRUE(lid_pressure.has_value());
  lid_pressure->values.data()[lid.liquid_place] = 3000.0;
  material_push->data()[0] = kSentinel;
  ASSERT_TRUE(ComputeCoupledPush(lid.equations, lid_pressure->values, *material_push, *no_solid_push).has_value());
  CheckNearRelative(material_push->data()[0], 0.3, 1e-15);

  // The free solids of the box with two free solids, whose pushes lie in both cell blocks, one cell is pushed by both
  // solids and one solid pushes a cell twice: the push of solid s is dt x the sum of its pushes' entries times the
  // pressure of their cells, computed here in the order of the pushes.
  std::unique_ptr<BoxScene> box = BuildBoxWithTwoFreeSolids();
  ASSERT_NE(box, nullptr);
  const std::expected<PressureEquations, PressureFailure> built =
      BuildPressureEquations(box->inputs(), *box->held.buffers);
  ASSERT_TRUE(built.has_value());
  const PressureEquations& equations = *built;
  const PressureArrays& pressure_arrays = ToPressureArrays(*box->held.buffers);
  auto pattern = BuildHeldCellValues<double>(box->test_grid.grid, 0.0);
  ASSERT_TRUE(pattern.has_value());
  for (std::uint32_t equation = 0; equation < equations.equation_count; ++equation) {
    pattern->values.data()[pressure_arrays.cell_equations.data()[equation].cell_index.value] =
        100.0 + (7.0 * static_cast<double>(equation % 5));
  }
  std::array<double, 12> expected{};
  for (const FreeSolidPush& push : equations.free_solid_pushes) {
    const double cell_pressure =
        pattern->values.data()[pressure_arrays.cell_equations.data()[push.equation_index].cell_index.value];
    const std::array<double, 6> push_entries = {
        push.force_per_pressure.x,
        push.force_per_pressure.y,
        push.force_per_pressure.z,
        push.torque_per_pressure.x,
        push.torque_per_pressure.y,
        push.torque_per_pressure.z,
    };
    for (std::size_t entry = 0; entry < 6; ++entry) {
      expected[(std::size_t{6} * push.solid_index) + entry] +=
          equations.step_duration * push_entries[entry] * cell_pressure;
    }
  }
  auto solid_push = BuildBufferOf(std::vector<double>(12, kSentinel));
  auto no_material_push = BuildBufferOf(std::span<const double>());
  ASSERT_TRUE(solid_push.has_value() && no_material_push.has_value());
  ASSERT_TRUE(ComputeCoupledPush(equations, pattern->values, *no_material_push, *solid_push).has_value());
  for (std::size_t entry = 0; entry < 12; ++entry) {
    if (expected[entry] == 0.0) {
      EXPECT_EQ(solid_push->data()[entry], 0.0) << "entry " << entry;
    } else {
      CheckNearRelative(solid_push->data()[entry], expected[entry], 1e-14);
    }
  }
}

// ---- The diagonal ----

TEST(ComputeOwnWeight, MaterialFaceScale) {
  // The two-cell fixture: g = 2e-6 m3/(Pa s) at each solved end, and no other term in the own weight. A scale of 0.5
  // for the face gives each end g x 0.5 = 1e-6; a null scale gives g = 2e-6; a connection_scale of 0.5 changes neither
  // (the cells have no connection, and the face's weight is never multiplied by a connection scale).
  TwoCellMaterial cells;
  ASSERT_TRUE(BuildTwoCellMaterial({}, cells));
  CallArrays arrays;
  ASSERT_TRUE(BuildCallArrays(cells.scene->test_grid.grid, arrays));
  auto face_scale = BuildBufferOf(std::array<double, 1>{0.5});
  auto connection_scale = BuildHeldFaceValues<double>(cells.scene->test_grid.grid, 0.5);
  ASSERT_TRUE(face_scale.has_value() && connection_scale.has_value());
  const grid::FaceValues<double>* const no_scale = nullptr;
  const grid::FaceValues<double>* const half_scale = &connection_scale->values;
  for (const grid::FaceValues<double>* scale : {no_scale, half_scale}) {
    ASSERT_TRUE(
        ComputeOwnWeight(cells.equations, scale, &*face_scale, arrays.own_weight->values, arrays.gas_output).has_value()
    );
    CheckNearRelative(arrays.own_weight->values.data()[cells.low_place], 1e-6, 1e-15);
    CheckNearRelative(arrays.own_weight->values.data()[cells.high_place], 1e-6, 1e-15);
    ASSERT_TRUE(
        ComputeOwnWeight(cells.equations, scale, nullptr, arrays.own_weight->values, arrays.gas_output).has_value()
    );
    CheckNearRelative(arrays.own_weight->values.data()[cells.low_place], 2e-6, 1e-15);
    CheckNearRelative(arrays.own_weight->values.data()[cells.high_place], 2e-6, 1e-15);
  }
  // The form without a scale of the blob forms is the form with a null scale, bit for bit.
  std::vector<std::uint64_t> without_scale_argument;
  without_scale_argument.reserve(cells.scene->CellPlaceCount());
  ASSERT_TRUE(ComputeOwnWeight(cells.equations, nullptr, arrays.own_weight->values, arrays.gas_output).has_value());
  const std::size_t cell_place_count = cells.scene->CellPlaceCount();
  for (std::size_t place = 0; place < cell_place_count; ++place) {
    without_scale_argument.push_back(std::bit_cast<std::uint64_t>(arrays.own_weight->values.data()[place]));
  }
  ASSERT_TRUE(
      ComputeOwnWeight(cells.equations, nullptr, nullptr, arrays.own_weight->values, arrays.gas_output).has_value()
  );
  for (std::size_t place = 0; place < cell_place_count; ++place) {
    EXPECT_EQ(std::bit_cast<std::uint64_t>(arrays.own_weight->values.data()[place]), without_scale_argument[place]);
  }
  // A scale that is not finite or is negative is kBadInput at the face's piece.
  for (const double bad_scale :
       {-0.5, std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()}) {
    face_scale->data()[0] = bad_scale;
    const auto done =
        ComputeOwnWeight(cells.equations, nullptr, &*face_scale, arrays.own_weight->values, arrays.gas_output);
    ASSERT_FALSE(done.has_value());
    EXPECT_EQ(done.error().error, PressureError::kBadInput);
    EXPECT_EQ(done.error().face_piece_index.value, cells.faces[0].face_piece_index.value);
  }

  // Free solids are left out of the diagonal: the equations with the solid hold the bytes of the equations without it.
  TwoCellMaterial with_solid;
  ASSERT_TRUE(BuildTwoCellMaterial({.has_solid = true}, with_solid));
  CallArrays solid_arrays;
  ASSERT_TRUE(BuildCallArrays(with_solid.scene->test_grid.grid, solid_arrays));
  face_scale->data()[0] = 0.5;
  ASSERT_TRUE(ComputeOwnWeight(
                  with_solid.equations,
                  nullptr,
                  &*face_scale,
                  solid_arrays.own_weight->values,
                  solid_arrays.gas_output
  )
                  .has_value());
  ASSERT_TRUE(
      ComputeOwnWeight(cells.equations, nullptr, &*face_scale, arrays.own_weight->values, arrays.gas_output).has_value()
  );
  for (std::size_t place = 0; place < cell_place_count; ++place) {
    EXPECT_EQ(
        std::bit_cast<std::uint64_t>(solid_arrays.own_weight->values.data()[place]),
        std::bit_cast<std::uint64_t>(arrays.own_weight->values.data()[place])
    ) << "place "
      << place;
  }
}

// ---- The stop rule ----

// The one-cell fixture with the liquid at 2/3 m/s through its air piece, as the tests of the stop rule give it.
struct LidCheck {
  LiquidUnderLid lid;
  std::unique_ptr<HeldCellValues<double>> pressure;
  std::unique_ptr<HeldFaceValues<double>> velocity;
  Buffer<double> no_gas_pressure;
};

bool BuildLidCheck(double pressure_in_cell, LidCheck& check) {
  if (!BuildLiquidUnderLid(check.lid)) {
    return false;
  }
  const grid::StaggeredGrid& staggered_grid = check.lid.scene->test_grid.grid;
  check.pressure = BuildHeldCellValuesOnHeap<double>(staggered_grid, 0.0);
  check.velocity = BuildHeldFaceValuesOnHeap<double>(staggered_grid, 0.0);
  auto built_gas = BuildBuffer<double>(RunOn::kCpu, 0);
  EXPECT_TRUE(check.pressure != nullptr && check.velocity != nullptr && built_gas.has_value());
  if (check.pressure == nullptr || check.velocity == nullptr || !built_gas.has_value()) {
    return false;
  }
  check.no_gas_pressure = std::move(*built_gas);
  check.pressure->values.data()[check.lid.liquid_place] = pressure_in_cell;
  check.velocity->values.data()[check.lid.air_piece.value] = 2.0 / 3.0;
  return true;
}

TEST(CheckFlowImbalance, CoupledVelocitiesChecked) {
  // The one-cell fixture, liquid at 2/3 m/s through the air piece: 0.01 x 2/3 = 6.6667e-3 m3/s enters the cell. At p =
  // 3000 Pa the A24 form recovers the lid's velocity 2e-4 x 3000 = 0.6 m/s (6e-3 m3/s leaves), so its cell error is
  // 6.6667e-4 m3/s. The given w = 2/3 takes 0.01 x 2/3 out: the error is that of the A24 form minus 0.01 (2/3 - 0.6) =
  // 6.6667e-4 m3/s, that is 0. At p = 10000/3 Pa the recovered velocity is 2/3 m/s and both forms agree. With w = 2/3 +
  // 1e-3 the error is -1e-5 m3/s, a rate of 0.01 1/s above the limit: kNotConverged. A loose limit lets the first two
  // reports come back.
  const SolveSettings loose = {.max_volume_error_rate = 10.0};
  const SolveSettings tight;
  {
    LidCheck check;
    ASSERT_TRUE(BuildLidCheck(3000.0, check));
    PressureBuffers& buffers = *check.lid.scene->held.buffers;
    auto given = BuildBufferOf(std::array<double, 1>{2.0 / 3.0});
    ASSERT_TRUE(given.has_value());
    const auto eliminated =
        CheckFlowImbalance(check.lid.equations, check.pressure->values, check.velocity->values, loose, buffers);
    const auto coupled = CheckFlowImbalance(
        check.lid.equations,
        check.pressure->values,
        check.no_gas_pressure,
        check.velocity->values,
        {.blocking_material_velocity = &*given},
        loose,
        buffers
    );
    ASSERT_TRUE(eliminated.has_value());
    ASSERT_TRUE(coupled.has_value());
    CheckNearRelative(eliminated->equation_error_norm, 0.01 * ((2.0 / 3.0) - 0.6), 1e-12);
    CheckNearRelative(
        eliminated->equation_error_norm - coupled->equation_error_norm,
        0.01 * ((2.0 / 3.0) - 0.6),
        1e-12
    );
    EXPECT_NEAR(coupled->equation_error_norm, 0.0, 1e-15);
  }
  {
    LidCheck check;
    ASSERT_TRUE(BuildLidCheck(10000.0 / 3.0, check));
    PressureBuffers& buffers = *check.lid.scene->held.buffers;
    auto given = BuildBufferOf(std::array<double, 1>{2.0 / 3.0});
    ASSERT_TRUE(given.has_value());
    const auto eliminated =
        CheckFlowImbalance(check.lid.equations, check.pressure->values, check.velocity->values, tight, buffers);
    const auto coupled = CheckFlowImbalance(
        check.lid.equations,
        check.pressure->values,
        check.no_gas_pressure,
        check.velocity->values,
        {.blocking_material_velocity = &*given},
        tight,
        buffers
    );
    ASSERT_TRUE(eliminated.has_value());
    ASSERT_TRUE(coupled.has_value());
    EXPECT_NEAR(eliminated->equation_error_norm, coupled->equation_error_norm, 1e-15);
    EXPECT_NEAR(coupled->max_volume_error_rate, 0.0, 1e-12);
    given->data()[0] = (2.0 / 3.0) + 1e-3;
    const auto off = CheckFlowImbalance(
        check.lid.equations,
        check.pressure->values,
        check.no_gas_pressure,
        check.velocity->values,
        {.blocking_material_velocity = &*given},
        tight,
        buffers
    );
    ASSERT_FALSE(off.has_value());
    EXPECT_EQ(off.error().error, PressureError::kNotConverged);
    EXPECT_EQ(off.error().cell_index.value, check.lid.liquid_place);
    CheckNearRelative(off.error().magnitude, 1e-5 / 1e-3, 1e-9);
  }
}

// One liquid cell of 0.1 m under air, open below over 0.01 m2 at a pressure distance of 0.1 m, with 0.5 m/s of liquid
// entering through the air piece before pressure and one free solid of 2 kg (inertia 0.5 kg m2) that pushes on the
// cell: the cell's one connection leaves the inflow nowhere to go, so the solve puts the pressure in the solid. A step
// of 0.01 s; the solid's motion before pressure is seeded.
struct CellWithSolid {
  std::unique_ptr<BoxScene> scene;
  std::vector<double> motion_before_pressure;
  PressureEquations equations;
  std::uint32_t liquid_place = 0;
};

bool BuildCellWithSolid(CellWithSolid& built) {
  built.scene = BuildBoxScene({.x = 4, .y = 4, .z = 4}, BoxBuffers::kBuild, 0);
  EXPECT_NE(built.scene, nullptr);
  if (built.scene == nullptr) {
    return false;
  }
  BoxScene& scene = *built.scene;
  scene.MakeAir({.x = 1, .y = 1, .z = 0});
  scene.MakeLiquid({.x = 1, .y = 1, .z = 1});
  scene.OpenPieces();
  const grid::FacePlaceIndex air_piece = scene.FindFaceBetween({.x = 1, .y = 1, .z = 0}, {.x = 1, .y = 1, .z = 1});
  EXPECT_NE(air_piece.value, grid::kNoIndex);
  scene.snapshot.stored->face_pieces.data()[air_piece.value] = {.open_area = 0.01, .pressure_distance = 0.1};
  scene.arrays.velocity_before_pressure.data()[air_piece.value] = 0.5;
  built.liquid_place = scene.PlaceOf({.x = 1, .y = 1, .z = 1});
  scene.arrays.free_solids.push_back(BuildSolidOfTwoKilograms());
  scene.arrays.free_solid_pushes.push_back(BuildHandPush(scene.EquationIndexOf(built.liquid_place)));
  built.motion_before_pressure = BuildSeededMotion(5, 6);
  EquationInputs inputs = scene.inputs();
  inputs.geometry.step_duration = 0.01;
  inputs.free_solid_motion_before_pressure = std::span<const double>(built.motion_before_pressure);
  const std::expected<PressureEquations, PressureFailure> equations =
      BuildPressureEquations(inputs, *scene.held.buffers);
  EXPECT_TRUE(equations.has_value());
  if (!equations.has_value()) {
    return false;
  }
  built.equations = *equations;
  return true;
}

TEST(CheckFlowImbalance, CoupledVelocitiesChecked_FreeSolidAfterTheSolve) {
  // The solve of the cell with the solid gives a pressure p and a velocity after pressure; the solid's motion that the
  // pressure causes is xi = xi_before + dt G P with P = push p. Given that xi, the check of the coupled form equals the
  // check of SolvePressure's form, which recovers the solid's term from the pressure. With the sign of the change
  // turned (xi_before - dt G P) the cell's error is of the size of the solid's whole term and the check fails.
  CellWithSolid cell;
  ASSERT_TRUE(BuildCellWithSolid(cell));
  const grid::StaggeredGrid& staggered_grid = cell.scene->test_grid.grid;
  PressureBuffers& buffers = *cell.scene->held.buffers;
  auto pressure = BuildHeldCellValues<double>(staggered_grid, 0.0);
  auto velocity_after_pressure = BuildHeldFaceValues<double>(staggered_grid, 0.0);
  ASSERT_TRUE(pressure.has_value() && velocity_after_pressure.has_value());
  SolvedArrays outputs;
  outputs.pressure = &pressure->values;
  outputs.velocity_after_pressure = &velocity_after_pressure->values;
  const SolveSettings settings;
  const auto solved = SolvePressure(cell.equations, settings, nullptr, outputs, buffers);
  ASSERT_TRUE(solved.has_value());
  const double cell_pressure = pressure->values.data()[cell.liquid_place];
  ASSERT_GT(cell_pressure, 0.0);
  const FreeSolidPush& push = cell.equations.free_solid_pushes[0];
  const FreeSolidPushSum push_sum = BuildPushSum(push, cell_pressure);
  const FreeSolidPushSum motion_change = ComputeSolidVelocityChange(
      cell.equations.arrays->guided_inverse_masses[0],
      push_sum,
      cell.equations.step_duration
  );
  std::vector<double> after_solve(6, 0.0);
  std::vector<double> turned_sign(6, 0.0);
  for (int entry = 0; entry < 6; ++entry) {
    const double change = ReadSixEntry(motion_change.force, motion_change.torque, entry);
    after_solve[static_cast<std::size_t>(entry)] =
        cell.motion_before_pressure[static_cast<std::size_t>(entry)] + change;
    turned_sign[static_cast<std::size_t>(entry)] =
        cell.motion_before_pressure[static_cast<std::size_t>(entry)] - change;
  }
  auto given_after = BuildBufferOf(after_solve);
  auto given_turned = BuildBufferOf(turned_sign);
  auto no_gas = BuildBuffer<double>(RunOn::kCpu, 0);
  ASSERT_TRUE(given_after.has_value() && given_turned.has_value() && no_gas.has_value());
  const auto eliminated =
      CheckFlowImbalance(cell.equations, pressure->values, velocity_after_pressure->values, settings, buffers);
  const auto coupled = CheckFlowImbalance(
      cell.equations,
      pressure->values,
      *no_gas,
      velocity_after_pressure->values,
      {.free_solid_motion = &*given_after},
      settings,
      buffers
  );
  ASSERT_TRUE(eliminated.has_value());
  ASSERT_TRUE(coupled.has_value());
  // The two checks add the solid's flow in two ways (given xi, or recovered from the pressure), so their reports agree
  // up to the rounding of that flow: the scale is the flow itself, in m3/s, and, per cell volume, in 1/s. The remaining
  // report fields are exact (the same cell) or sums of the same errors times the step duration.
  const double solid_flow_scale =
      std::abs(ComputeMotionFlowOfPush(push, after_solve.data(), cell.motion_before_pressure.data()));
  ASSERT_GT(solid_flow_scale, 0.0);
  constexpr double kCellVolume = 0.1 * 0.1 * 0.1;  // m3, the cell of 0.1 m.
  constexpr double kRoundingFraction = 1e-12;
  const double step_duration = cell.equations.step_duration;
  EXPECT_NEAR(coupled->equation_error_norm, eliminated->equation_error_norm, kRoundingFraction * solid_flow_scale);
  EXPECT_NEAR(
      coupled->max_volume_error_rate,
      eliminated->max_volume_error_rate,
      kRoundingFraction * solid_flow_scale / kCellVolume
  );
  EXPECT_EQ(coupled->worst_cell_index.value, eliminated->worst_cell_index.value);
  EXPECT_NEAR(
      coupled->net_volume_change,
      eliminated->net_volume_change,
      kRoundingFraction * solid_flow_scale * step_duration
  );
  EXPECT_NEAR(
      coupled->total_volume_change,
      eliminated->total_volume_change,
      kRoundingFraction * solid_flow_scale * step_duration
  );
  EXPECT_EQ(coupled->max_sealed_gas_volume_error_rate, eliminated->max_sealed_gas_volume_error_rate);
  const auto turned = CheckFlowImbalance(
      cell.equations,
      pressure->values,
      *no_gas,
      velocity_after_pressure->values,
      {.free_solid_motion = &*given_turned},
      settings,
      buffers
  );
  ASSERT_FALSE(turned.has_value());
  EXPECT_EQ(turned.error().error, PressureError::kNotConverged);
}

// ---- Bad input ----

TEST(CoupledVelocityPieces, ShortBuffers_AreBadInput) {
  // The two-cell fixture with a material face and a free solid: a null pointer while the count is above 0, each buffer
  // one entry short, a non-finite value and a motion before pressure of 5 numbers are kBadInput with nothing written;
  // a null pointer with a count of 0 is accepted.
  TwoCellMaterial both;
  ASSERT_TRUE(BuildTwoCellMaterial({.has_solid = true, .gives_motion_before_pressure = true}, both));
  const grid::StaggeredGrid& staggered_grid = both.scene->test_grid.grid;
  CallArrays arrays;
  ASSERT_TRUE(BuildCallArrays(staggered_grid, arrays));
  const std::size_t cell_place_count = both.scene->CellPlaceCount();
  const auto expect_nothing_written = [&] {
    for (std::size_t place = 0; place < cell_place_count; ++place) {
      EXPECT_EQ(arrays.volume_error->values.data()[place], kSentinel);
    }
  };
  auto material_velocity = BuildBufferOf(std::array<double, 1>{0.3});
  auto short_material = BuildBufferOf(std::span<const double>());
  auto motion = BuildBufferOf(BuildSeededMotion(2, 6));
  auto short_motion = BuildBufferOf(BuildSeededMotion(2, 5));
  ASSERT_TRUE(
      material_velocity.has_value() && short_material.has_value() && motion.has_value() && short_motion.has_value()
  );
  const CoupledVelocities complete = {.blocking_material_velocity = &*material_velocity, .free_solid_motion = &*motion};
  ASSERT_TRUE(ComputeCoupledVolumeError(both.equations, arrays, complete, GivenTerms::kIncluded).has_value());
  const SolveSettings settings;
  const CoupledVelocities no_pointer;
  const CoupledVelocities no_motion = {.blocking_material_velocity = &*material_velocity};
  const CoupledVelocities no_material = {.free_solid_motion = &*motion};
  const CoupledVelocities short_material_given = {
      .blocking_material_velocity = &*short_material,
      .free_solid_motion = &*motion,
  };
  const CoupledVelocities short_motion_given = {
      .blocking_material_velocity = &*material_velocity,
      .free_solid_motion = &*short_motion,
  };
  for (const CoupledVelocities& coupled :
       {no_pointer, no_motion, no_material, short_material_given, short_motion_given}) {
    for (std::size_t place = 0; place < cell_place_count; ++place) {
      arrays.volume_error->values.data()[place] = kSentinel;
    }
    for (const GivenTerms given_terms : {GivenTerms::kIncluded, GivenTerms::kLeftOut}) {
      const auto done = ComputeCoupledVolumeError(both.equations, arrays, coupled, given_terms);
      ASSERT_FALSE(done.has_value());
      EXPECT_EQ(done.error().error, PressureError::kBadInput);
      expect_nothing_written();
    }
    auto no_gas = BuildBuffer<double>(RunOn::kCpu, 0);
    ASSERT_TRUE(no_gas.has_value());
    const auto checked = CheckFlowImbalance(
        both.equations,
        arrays.pressure->values,
        *no_gas,
        arrays.velocity->values,
        coupled,
        settings,
        *both.scene->held.buffers
    );
    ASSERT_FALSE(checked.has_value());
    EXPECT_EQ(checked.error().error, PressureError::kBadInput);
  }
  // A value that is not finite: a given velocity of a face (at the face's piece) and an entry of the motion.
  material_velocity->data()[0] = std::numeric_limits<double>::infinity();
  const auto infinite_velocity = ComputeCoupledVolumeError(both.equations, arrays, complete, GivenTerms::kLeftOut);
  ASSERT_FALSE(infinite_velocity.has_value());
  EXPECT_EQ(infinite_velocity.error().error, PressureError::kBadInput);
  EXPECT_EQ(infinite_velocity.error().face_piece_index.value, both.faces[0].face_piece_index.value);
  material_velocity->data()[0] = 0.3;
  motion->data()[2] = std::numeric_limits<double>::quiet_NaN();
  const auto nan_motion = ComputeCoupledVolumeError(both.equations, arrays, complete, GivenTerms::kLeftOut);
  ASSERT_FALSE(nan_motion.has_value());
  EXPECT_EQ(nan_motion.error().error, PressureError::kBadInput);
  motion->data()[2] = 0.1;
  expect_nothing_written();

  // The motion before pressure of the equations holds 5 numbers: kIncluded fails, kLeftOut does not read it.
  const std::vector<double> five_numbers = BuildSeededMotion(9, 5);
  PressureEquations five = both.equations;
  five.free_solid_motion_before_pressure = std::span<const double>(five_numbers);
  const auto five_done = ComputeCoupledVolumeError(five, arrays, complete, GivenTerms::kIncluded);
  ASSERT_FALSE(five_done.has_value());
  EXPECT_EQ(five_done.error().error, PressureError::kBadInput);
  expect_nothing_written();
  EXPECT_TRUE(ComputeCoupledVolumeError(five, arrays, complete, GivenTerms::kLeftOut).has_value());

  // The outputs of ComputeCoupledPush and the scale of ComputeOwnWeight, one entry short: nothing is written.
  auto material_push = BuildBufferOf(std::array<double, 1>{kSentinel});
  auto solid_push = BuildBufferOf(std::vector<double>(6, kSentinel));
  auto short_solid_push = BuildBufferOf(std::vector<double>(5, kSentinel));
  ASSERT_TRUE(material_push.has_value() && solid_push.has_value() && short_solid_push.has_value());
  const auto short_material_push =
      ComputeCoupledPush(both.equations, arrays.pressure->values, *short_material, *solid_push);
  ASSERT_FALSE(short_material_push.has_value());
  EXPECT_EQ(short_material_push.error().error, PressureError::kBadInput);
  const auto short_solid_done =
      ComputeCoupledPush(both.equations, arrays.pressure->values, *material_push, *short_solid_push);
  ASSERT_FALSE(short_solid_done.has_value());
  EXPECT_EQ(short_solid_done.error().error, PressureError::kBadInput);
  EXPECT_EQ(material_push->data()[0], kSentinel);
  EXPECT_EQ(short_solid_push->data()[0], kSentinel);
  ASSERT_TRUE(ComputeCoupledPush(both.equations, arrays.pressure->values, *material_push, *solid_push).has_value());
  const auto short_scale =
      ComputeOwnWeight(both.equations, nullptr, &*short_material, arrays.own_weight->values, arrays.gas_output);
  ASSERT_FALSE(short_scale.has_value());
  EXPECT_EQ(short_scale.error().error, PressureError::kBadInput);
  for (std::size_t place = 0; place < cell_place_count; ++place) {
    EXPECT_EQ(arrays.own_weight->values.data()[place], kSentinel);
  }

  // Null with a count of 0 is accepted: the equations hold no face and no solid.
  TwoCellMaterial neither;
  ASSERT_TRUE(BuildTwoCellMaterial({.has_face = false}, neither));
  CallArrays plain_arrays;
  ASSERT_TRUE(BuildCallArrays(neither.scene->test_grid.grid, plain_arrays));
  EXPECT_TRUE(ComputeCoupledVolumeError(neither.equations, plain_arrays, {}, GivenTerms::kIncluded).has_value());
  EXPECT_TRUE(ComputeCoupledVolumeError(neither.equations, plain_arrays, {}, GivenTerms::kLeftOut).has_value());
  auto nothing = BuildBufferOf(std::span<const double>());
  ASSERT_TRUE(nothing.has_value());
  EXPECT_TRUE(ComputeCoupledPush(neither.equations, plain_arrays.pressure->values, *nothing, *nothing).has_value());
  EXPECT_TRUE(
      ComputeOwnWeight(neither.equations, nullptr, nullptr, plain_arrays.own_weight->values, plain_arrays.gas_output)
          .has_value()
  );
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::pressure
