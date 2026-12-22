// Functional tests of the joint solve (design 06 D5 steps 6 to 12) on whole scenes: chained steps, a linear shear that
// is a fixed point, a nearly inviscid liquid, rigid rotation, and the counts of the outer loop on two syrup scenes.
//
// The digests of the two linear-shear cases are read from tests/viscosity/data/joint_solve_uncoupled_words.txt. Run
// with FLUIDITY_WRITE_VISCOSITY_DATA=1 to write that file; every other run checks against it.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <expected>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <numbers>
#include <span>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "fluidity/base/axis.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/testing/base_support.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/viscosity/solve_viscosity_and_pressure.h"
#include "fluidity/viscosity/testing/rate_point_fixture.h"
#include "fluidity/viscosity/testing/viscosity_scenes.h"
#include "fluidity/viscosity/viscosity_error.h"

#ifndef FLUIDITY_JOINT_SOLVE_WORDS_PATH
#error "the build defines FLUIDITY_JOINT_SOLVE_WORDS_PATH, the digests of the linear shear cases"
#endif

namespace fluidity::viscosity {
namespace {

// NOLINTBEGIN(readability-function-cognitive-complexity): a test expands one branch for each EXPECT_ macro.

using testing::BuildRatePointFixture;
using testing::HeldSolvedArrays;
using testing::RatePointFixture;
using testing::SceneLayout;

constexpr double kTopSpeed = 1.0;  // m/s, the plate of the shear channel.
constexpr double kShearStepDuration = 0.005;  // s.
constexpr int kShearStepCount = 10;
// The bound of the drift of the linear shear, relative to the plate speed. The profile is a fixed point of the viscous
// operator everywhere but at the two x ends of the channel: those sides are closed with slip length +infinity, so the
// shear stress that the profile carries has no opposite side on the vertical faces of the first column, and they feel
// a force of about 2e-5 N. The drift measured is 8e-4 (same size) and 2.2e-3 (size change) after 10 steps; the bound
// is twice the larger.
constexpr double kShearProfileBound = 5e-3;
const ViscositySettings kDefaultSettings;

// The scene, its fixture and the arrays of the joint solve. Held by a unique_ptr: the arrays point into it.
struct JointRun {
  std::unique_ptr<RatePointFixture> fixture;
  std::unique_ptr<HeldSolvedArrays> solved;
};

// Builds the run of `fixture`. Null (with a test failure) when a piece does not build.
std::unique_ptr<JointRun> BuildRunOfFixture(std::unique_ptr<RatePointFixture> fixture) {
  if (fixture == nullptr) {
    ADD_FAILURE() << "the scene did not build";
    return nullptr;
  }
  auto run = std::make_unique<JointRun>();
  run->fixture = std::move(fixture);
  run->solved = testing::BuildHeldSolvedArrays(run->fixture->staggered_grid());
  if (run->solved == nullptr) {
    ADD_FAILURE() << "the solved arrays did not build";
    return nullptr;
  }
  return run;
}

// The number of face places of the grid of `fixture`.
std::size_t ComputeFacePlaceCount(const RatePointFixture& fixture) {
  return std::size_t{fixture.staggered_grid().counts().cell_blocks} * grid::kFacePlacesPerBlock;
}

// The number of cell places of the grid of `fixture`.
std::size_t ComputeCellPlaceCount(const RatePointFixture& fixture) {
  return std::size_t{fixture.staggered_grid().counts().cell_blocks} * grid::kCellPlacesPerBlock;
}

// The shear channel of `layout`: n 16, ratio 1, the plate at kTopSpeed, the profile `profile` of the height.
std::unique_ptr<JointRun> BuildShearRun(SceneLayout layout, std::function<double(double)> profile) {
  return BuildRunOfFixture(BuildRatePointFixture(
      testing::ShearChannelSettings{
          .layout = layout,
          .n = 16,
          .ratio = 1.0,
          .top_speed = kTopSpeed,
          .dt = kShearStepDuration,
          .profile = std::move(profile),
      }
  ));
}

// The words of an array: the bit pattern of each value, in place order.
std::vector<std::uint64_t> ToFieldWords(std::span<const double> values) {
  std::vector<std::uint64_t> words;
  words.reserve(values.size());
  for (const double value : values) {
    words.push_back(std::bit_cast<std::uint64_t>(value));
  }
  return words;
}

// The FNV-1a 64 digest of the words.
std::uint64_t ComputeWordsDigest(const std::vector<std::uint64_t>& words) {
  return ComputeResultDigest(std::as_bytes(std::span<const std::uint64_t>(words)));
}

// The digest of the pressure and of the velocity after pressure of `run`, as {pressure, velocity}.
std::array<std::uint64_t, 2> ComputeOutputDigests(const JointRun& run) {
  const grid::CellValues<double>& pressure = *run.solved->arrays.pressure;
  const grid::FaceValues<double>& velocity = *run.solved->arrays.velocity_after_pressure;
  const std::vector<std::uint64_t> pressure_words =
      ToFieldWords(std::span<const double>(pressure.data(), ComputeCellPlaceCount(*run.fixture)));
  const std::vector<std::uint64_t> velocity_words =
      ToFieldWords(std::span<const double>(velocity.data(), ComputeFacePlaceCount(*run.fixture)));
  return {ComputeWordsDigest(pressure_words), ComputeWordsDigest(velocity_words)};
}

// Reads the file of digests into a map from name to the 16 hex digits. Empty when the file does not exist.
std::map<std::string, std::string> ReadWordsFile() {
  std::map<std::string, std::string> digests;
  std::ifstream file(FLUIDITY_JOINT_SOLVE_WORDS_PATH);
  std::string line;
  while (std::getline(file, line)) {
    if (line.empty() || line.front() == '#') {
      continue;
    }
    std::istringstream fields(line);
    std::string name;
    std::string digest;
    if (fields >> name >> digest) {
      digests[name] = digest;
    }
  }
  return digests;
}

// The 16 hex digits of `digest`.
std::string ToHex(std::uint64_t digest) {
  std::ostringstream text;
  text << std::hex;
  text.width(16);
  text.fill('0');
  text << digest;
  return text.str();
}

// Writes the file of digests.
void WriteWordsFile(const std::map<std::string, std::string>& digests) {
  std::ofstream file(FLUIDITY_JOINT_SOLVE_WORDS_PATH);
  file << "# FNV-1a 64 digests of the words (the bit patterns of the values, in place order) of the outputs of\n"
       << "# the linear shear channel (JointSolve.LinearShear*): n 16, ratio 1, plate 1 m/s, dt 0.005 s, 10 steps.\n"
       << "# Written by FLUIDITY_WRITE_VISCOSITY_DATA=1 and checked on every other run. Line: name digest\n";
  for (const auto& [name, digest] : digests) {
    file << name << " " << digest << "\n";
  }
}

// Whether the run is to write the data file.
bool IsDataFileToBeWritten() {
  const char* value = std::getenv("FLUIDITY_WRITE_VISCOSITY_DATA");
  return value != nullptr && std::string(value) == "1";
}

// The largest |velocity - expected| over the solved faces (face inertia above 0), with `expected` given the face place.
template <typename Expected>
double ComputeLargestVelocityError(const JointRun& run, Expected expected) {
  const grid::GridTables tables = run.fixture->staggered_grid().tables(RunOn::kCpu);
  double largest_error = 0.0;
  for (std::size_t place = 0; place < ComputeFacePlaceCount(*run.fixture); ++place) {
    if (!(run.fixture->face_inertia_data()[place] > 0.0)) {
      continue;
    }
    const grid::FacePlaceIndex face{.value = static_cast<std::uint32_t>(place)};
    const double wanted = expected(grid::ComputeFacePosition(tables, face), grid::ToAxis(face));
    largest_error =
        std::max(largest_error, std::abs(run.solved->arrays.velocity_after_pressure->data()[place] - wanted));
  }
  return largest_error;
}

// Writes `field(position, axis)` into the velocity before pressure at every face piece of the run's scene.
template <typename Field>
void ApplyVelocityBeforePressure(JointRun& run, Field field) {
  const grid::GridTables tables = run.fixture->staggered_grid().tables(RunOn::kCpu);
  for (std::size_t place = 0; place < ComputeFacePlaceCount(*run.fixture); ++place) {
    if (tables.face_piece_kinds[place] == grid::FacePieceKind::kNotAPiece) {
      continue;
    }
    const grid::FacePlaceIndex face{.value = static_cast<std::uint32_t>(place)};
    run.fixture->velocity_before_pressure().data()[place] =
        field(grid::ComputeFacePosition(tables, face), grid::ToAxis(face));
  }
}

// The component of `vector` along `axis`.
double ComputeComponentAlong(Vec3 vector, Axis axis) {
  if (axis == Axis::kX) {
    return vector.x;
  }
  if (axis == Axis::kY) {
    return vector.y;
  }
  return vector.z;
}

// The height u_x profile of the linear shear: u = z.
double ComputeLinearProfile(double height) {
  return kTopSpeed * height;
}

// The solved faces' velocity of the linear shear: u_x = z on an x face, 0 on the others.
double ComputeLinearShearVelocity(Vec3 position, Axis axis) {
  return axis == Axis::kX ? ComputeLinearProfile(position.z) : 0.0;
}

// Runs the linear shear channel of `layout` for kShearStepCount steps. Returns the run, null with a test failure when a
// step fails.
std::unique_ptr<JointRun> SolveLinearShearSteps(SceneLayout layout) {
  std::unique_ptr<JointRun> run = BuildShearRun(layout, ComputeLinearProfile);
  if (run == nullptr) {
    return nullptr;
  }
  ApplyVelocityBeforePressure(*run, ComputeLinearShearVelocity);
  const std::expected<std::vector<ViscosityResult>, ViscosityFailure> results =
      testing::RunViscousSceneSteps(*run->fixture, *run->solved, kShearStepCount, kDefaultSettings);
  if (!results.has_value()) {
    ADD_FAILURE() << "a step failed: error " << static_cast<int>(results.error().error);
    return nullptr;
  }
  return run;
}

// Checks the digests of the two outputs of the linear shear `name` against the file, or collects them for writing.
void CheckLinearShearDigests(const std::string& name, const JointRun& run) {
  const std::array<std::uint64_t, 2> digests = ComputeOutputDigests(run);
  if (IsDataFileToBeWritten()) {
    std::map<std::string, std::string> merged = ReadWordsFile();
    merged.insert_or_assign(name + "_pressure", ToHex(digests[0]));
    merged.insert_or_assign(name + "_velocity", ToHex(digests[1]));
    WriteWordsFile(merged);
    return;
  }
  const std::map<std::string, std::string> stored = ReadWordsFile();
  ASSERT_TRUE(stored.contains(name + "_pressure")) << "no digest in " << FLUIDITY_JOINT_SOLVE_WORDS_PATH;
  EXPECT_EQ(stored.at(name + "_pressure"), ToHex(digests[0]));
  EXPECT_EQ(stored.at(name + "_velocity"), ToHex(digests[1]));
}

// What the probe prints: the counts and the seconds of a run of steps.
struct StepCounts {
  int outer_iteration_count = 0;
  int velocity_solve_count = 0;
  int velocity_iteration_count = 0;
};

// The counts of one step.
StepCounts ToStepCounts(const ViscosityResult& result) {
  StepCounts counts;
  counts.outer_iteration_count = result.pressure_iteration_count;
  counts.velocity_solve_count = result.velocity_solve_count;
  counts.velocity_iteration_count = result.velocity_iteration_count;
  return counts;
}

// Prints the counts of one probe and the seconds for each outer iteration, each inner iteration (one use of the
// operator) and each inner iteration and liquid cell.
void PrintProbe(const std::string& name, const StepCounts& counts, double seconds, std::size_t liquid_cell_count) {
  const double outer_rounds = counts.outer_iteration_count + 1;
  const double operator_uses = std::max(counts.velocity_iteration_count, 1);
  std::cout << name << ": " << counts.outer_iteration_count << " outer iterations, " << counts.velocity_solve_count
            << " inner solves, " << counts.velocity_iteration_count << " inner iterations, " << seconds << " s; "
            << seconds / outer_rounds << " s per outer round, " << seconds / operator_uses << " s per operator use, "
            << seconds / operator_uses / static_cast<double>(liquid_cell_count) << " s per operator use and cell ("
            << liquid_cell_count << " liquid cells)\n";
}

// The number of cells that hold liquid.
std::size_t ComputeLiquidCellCount(const RatePointFixture& fixture) {
  std::size_t liquid_cell_count = 0;
  for (std::size_t place = 0; place < ComputeCellPlaceCount(fixture); ++place) {
    liquid_cell_count += fixture.scene->cell_viscosity[place] > 0.0 ? 1 : 0;
  }
  return liquid_cell_count;
}

// Whether two runs hold the same output bits.
bool IsSameOutputBits(const JointRun& first, const JointRun& second) {
  return ComputeOutputDigests(first) == ComputeOutputDigests(second);
}

TEST(RunViscousSceneSteps, TwoSteps_EqualTwoChainedCalls) {
  std::unique_ptr<JointRun> steps = BuildRunOfFixture(BuildRatePointFixture(testing::ClosedBoxSettings{.n = 4}));
  std::unique_ptr<JointRun> chained = BuildRunOfFixture(BuildRatePointFixture(testing::ClosedBoxSettings{.n = 4}));
  ASSERT_NE(steps, nullptr);
  ASSERT_NE(chained, nullptr);
  // Gravity from rest gives the closed box a flow to solve in each step.
  steps->fixture->scene->gravity = 9.81;
  chained->fixture->scene->gravity = 9.81;
  const std::expected<std::vector<ViscosityResult>, ViscosityFailure> results =
      testing::RunViscousSceneSteps(*steps->fixture, *steps->solved, 2, kDefaultSettings);
  ASSERT_TRUE(results.has_value());
  ASSERT_EQ(results->size(), 2U);
  // The same two steps by hand: the start of a step, the solve, the start of the next step from the velocity just
  // solved, the solve.
  ASSERT_TRUE(testing::ApplyStepStart(*chained->fixture, nullptr).has_value());
  const std::expected<ViscosityResult, ViscosityFailure> first = SolveViscosityAndPressure(
      chained->fixture->ToViscosityInputs(),
      kDefaultSettings,
      nullptr,
      chained->fixture->buffers(),
      chained->solved->arrays
  );
  ASSERT_TRUE(first.has_value());
  ASSERT_TRUE(testing::ApplyStepStart(*chained->fixture, chained->solved->arrays.velocity_after_pressure).has_value());
  const std::expected<ViscosityResult, ViscosityFailure> second = SolveViscosityAndPressure(
      chained->fixture->ToViscosityInputs(),
      kDefaultSettings,
      nullptr,
      chained->fixture->buffers(),
      chained->solved->arrays
  );
  ASSERT_TRUE(second.has_value());
  EXPECT_EQ((*results)[0].pressure_iteration_count, first->pressure_iteration_count);
  EXPECT_EQ((*results)[1].pressure_iteration_count, second->pressure_iteration_count);
  EXPECT_EQ((*results)[1].velocity_iteration_count, second->velocity_iteration_count);
  EXPECT_TRUE(IsSameOutputBits(*steps, *chained));
  // Gravity on a liquid at rest in a closed box needs a pressure: the first step is not solved by the start pressure.
  EXPECT_GT((*results)[0].pressure_iteration_count, 0);
}

TEST(JointSolve, LinearShearSameSize_StaysNearTheProfile) {
  const std::unique_ptr<JointRun> run = SolveLinearShearSteps(SceneLayout::kSameSize);
  ASSERT_NE(run, nullptr);
  const double largest_error = ComputeLargestVelocityError(*run, ComputeLinearShearVelocity);
  std::cout << "linear shear, same size: largest velocity error " << largest_error << " m/s\n";
  EXPECT_LT(largest_error, kShearProfileBound * kTopSpeed);
  CheckLinearShearDigests("linear_shear_same_size", *run);
}

TEST(JointSolve, LinearShearSizeChange_StaysNearTheProfile) {
  const std::unique_ptr<JointRun> run = SolveLinearShearSteps(SceneLayout::kSizeChange);
  ASSERT_NE(run, nullptr);
  const double largest_error = ComputeLargestVelocityError(*run, ComputeLinearShearVelocity);
  std::cout << "linear shear, size change: largest velocity error " << largest_error << " m/s\n";
  EXPECT_LT(largest_error, kShearProfileBound * kTopSpeed);
  CheckLinearShearDigests("linear_shear_size_change", *run);
}

TEST(JointSolve, NearlyInviscidLiquid_KeepsItsVelocityBeforePressure) {
  // A profile that is not linear: u = z^2. A liquid of 1e-6 Pa s changes it by about 1e-10 m/s in 10 steps; a solve
  // that smoothed it as a thick liquid would change it by 1e-2.
  for (const SceneLayout layout : {SceneLayout::kSameSize, SceneLayout::kSizeChange}) {
    std::unique_ptr<JointRun> run = BuildShearRun(layout, [](double height) {
      return kTopSpeed * height * height;
    });
    ASSERT_NE(run, nullptr);
    testing::ApplyLiquidViscosity(*run->fixture, 1e-6);
    ApplyVelocityBeforePressure(*run, [](Vec3 position, Axis axis) {
      return axis == Axis::kX ? kTopSpeed * position.z * position.z : 0.0;
    });
    const std::expected<std::vector<ViscosityResult>, ViscosityFailure> results =
        testing::RunViscousSceneSteps(*run->fixture, *run->solved, kShearStepCount, kDefaultSettings);
    ASSERT_TRUE(results.has_value());
    const double largest_error = ComputeLargestVelocityError(*run, [](Vec3 position, Axis axis) {
      return axis == Axis::kX ? kTopSpeed * position.z * position.z : 0.0;
    });
    std::cout << "nearly inviscid, layout " << static_cast<int>(layout) << ": largest velocity error " << largest_error
              << " m/s\n";
    EXPECT_LT(largest_error, 1e-6 * kTopSpeed);
  }
}

// One step of a rotation of a block of liquid in air, rigid about the block's centre at `omega` rad/s along the axis
// `axis`; checks the velocity after pressure is the velocity before to 1e-9 of the largest speed.
void CheckRigidRotationIsKept(SceneLayout layout, Vec3 axis) {
  std::unique_ptr<JointRun> run = BuildRunOfFixture(
      BuildRatePointFixture(testing::LiquidBlockInAirSettings{.layout = layout, .n = 16, .solids = {}, .dt = 0.005})
  );
  ASSERT_NE(run, nullptr);
  const Vec3 omega = {.x = axis.x, .y = axis.y, .z = axis.z};  // 1 rad/s along a unit axis.
  const auto rotation_velocity = [&omega](Vec3 position) {
    const Vec3 arm = {.x = position.x - 0.5, .y = position.y - 0.5, .z = position.z - 0.5};
    return Vec3{
        .x = (omega.y * arm.z) - (omega.z * arm.y),
        .y = (omega.z * arm.x) - (omega.x * arm.z),
        .z = (omega.x * arm.y) - (omega.y * arm.x),
    };
  };
  const grid::GridTables tables = run->fixture->staggered_grid().tables(RunOn::kCpu);
  for (std::size_t place = 0; place < ComputeFacePlaceCount(*run->fixture); ++place) {
    if (tables.face_piece_kinds[place] == grid::FacePieceKind::kNotAPiece) {
      continue;
    }
    const grid::FacePlaceIndex face{.value = static_cast<std::uint32_t>(place)};
    const Vec3 value = rotation_velocity(grid::ComputeFacePosition(tables, face));
    const Axis face_axis = grid::ToAxis(face);
    run->fixture->velocity_before_pressure().data()[place] = ComputeComponentAlong(value, face_axis);
  }
  const std::expected<std::vector<ViscosityResult>, ViscosityFailure> results =
      testing::RunViscousSceneSteps(*run->fixture, *run->solved, 1, kDefaultSettings);
  ASSERT_TRUE(results.has_value()) << "error " << static_cast<int>(results.error().error);
  const double largest_error = ComputeLargestVelocityError(*run, [&](Vec3 position, Axis face_axis) {
    const Vec3 value = rotation_velocity(position);
    return ComputeComponentAlong(value, face_axis);
  });
  double largest_speed = 0.0;
  for (std::size_t place = 0; place < ComputeFacePlaceCount(*run->fixture); ++place) {
    if (run->fixture->face_inertia_data()[place] > 0.0) {
      largest_speed = std::max(largest_speed, std::abs(run->fixture->velocity_before_pressure().data()[place]));
    }
  }
  ASSERT_GT(largest_speed, 0.1);
  std::cout << "rigid rotation, layout " << static_cast<int>(layout) << ": largest velocity error " << largest_error
            << " m/s of " << largest_speed << " m/s, " << (*results)[0].pressure_iteration_count << " outer\n";
  EXPECT_LT(largest_error, 1e-9 * largest_speed);
}

TEST(JointSolve, RigidRotationAboutZ_IsKept) {
  CheckRigidRotationIsKept(SceneLayout::kSameSize, {.x = 0.0, .y = 0.0, .z = 1.0});
  CheckRigidRotationIsKept(SceneLayout::kSizeChange, {.x = 0.0, .y = 0.0, .z = 1.0});
}

TEST(JointSolve, RigidRotationAboutTheDiagonal_IsKept) {
  const double component = std::numbers::inv_sqrt3;
  CheckRigidRotationIsKept(SceneLayout::kSameSize, {.x = component, .y = component, .z = component});
  CheckRigidRotationIsKept(SceneLayout::kSizeChange, {.x = component, .y = component, .z = component});
}

TEST(JointSolve, OuterCountProbe) {
  // One step of the syrup column, then one step of a closed box of syrup under gravity from rest. Each prints the
  // counts and the seconds, and each expects success: a count of 256 is a failure to report, not to hide.
  {
    std::unique_ptr<JointRun> run = BuildRunOfFixture(BuildRatePointFixture(testing::SyrupColumnSettings{.dt = 0.005}));
    ASSERT_NE(run, nullptr);
    testing::ApplyLiquidViscosity(*run->fixture, 10.0);
    const auto start = std::chrono::steady_clock::now();
    const std::expected<std::vector<ViscosityResult>, ViscosityFailure> results =
        testing::RunViscousSceneSteps(*run->fixture, *run->solved, 1, kDefaultSettings);
    const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
    ASSERT_TRUE(results.has_value()) << "error " << static_cast<int>(results.error().error);
    const ViscosityResult& result = (*results)[0];
    PrintProbe(
        "syrup column n 8 x 8 x 16",
        ToStepCounts(result),
        elapsed.count(),
        ComputeLiquidCellCount(*run->fixture)
    );
    EXPECT_LT(result.pressure_iteration_count, kDefaultSettings.max_pressure_iterations);
  }
  {
    std::unique_ptr<JointRun> run = BuildRunOfFixture(BuildRatePointFixture(
        testing::ClosedBoxSettings{.n = 20, .w = 0.005, .density = 1400.0, .viscosity = 10.0, .dt = 0.002}
    ));
    ASSERT_NE(run, nullptr);
    run->fixture->scene->gravity = 9.81;
    testing::ApplyLiquidViscosity(*run->fixture, 10.0);
    const auto start = std::chrono::steady_clock::now();
    const std::expected<std::vector<ViscosityResult>, ViscosityFailure> results =
        testing::RunViscousSceneSteps(*run->fixture, *run->solved, 1, kDefaultSettings);
    const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
    ASSERT_TRUE(results.has_value()) << "error " << static_cast<int>(results.error().error);
    const ViscosityResult& result = (*results)[0];
    PrintProbe("closed box n 20 w 0.005", ToStepCounts(result), elapsed.count(), ComputeLiquidCellCount(*run->fixture));
    EXPECT_LT(result.pressure_iteration_count, kDefaultSettings.max_pressure_iterations);
  }
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::viscosity
