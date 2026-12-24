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
#include <optional>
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
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_solve.h"
#include "fluidity/viscosity/solve_viscosity_and_pressure.h"
#include "fluidity/viscosity/testing/coupled_terms_reference.h"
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
constexpr int kShearCellCount = 16;  // Cells across the height of the shear channel.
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

// The shear channel of `layout`: n 16, ratio 1, the plate at kTopSpeed, the profile `profile` of the height. With
// `ends_stick` the liquid sticks at the x ends (see ShearChannelSettings); `x_cell_count` lengthens the channel in x
// (0: the default).
std::unique_ptr<JointRun> BuildShearRun(
    SceneLayout layout,
    std::function<double(double)> profile,
    bool ends_stick = false,
    int x_cell_count = 0
) {
  return BuildRunOfFixture(BuildRatePointFixture(
      testing::ShearChannelSettings{
          .layout = layout,
          .n = kShearCellCount,
          .ratio = 1.0,
          .top_speed = kTopSpeed,
          .dt = kShearStepDuration,
          .profile = std::move(profile),
          .ends_stick = ends_stick,
          .x_cell_count = x_cell_count,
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
       << "# the linear shear channel with sticking x ends (JointSolve.LinearShear*): n 16, ratio 1, plate 1 m/s,\n"
       << "# dt 0.005 s, 10 steps.\n"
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

// The largest |velocity - expected| over the solved faces (face inertia above 0) whose position `is_kept` accepts, with
// `expected` given the face place's position and axis.
template <typename Expected, typename IsKept>
double ComputeLargestVelocityErrorOver(const JointRun& run, Expected expected, IsKept is_kept) {
  const grid::GridTables tables = run.fixture->staggered_grid().tables(RunOn::kCpu);
  double largest_error = 0.0;
  for (std::size_t place = 0; place < ComputeFacePlaceCount(*run.fixture); ++place) {
    if (!(run.fixture->face_inertia_data()[place] > 0.0)) {
      continue;
    }
    const grid::FacePlaceIndex face{.value = static_cast<std::uint32_t>(place)};
    const Vec3 position = grid::ComputeFacePosition(tables, face);
    if (!is_kept(position)) {
      continue;
    }
    const double wanted = expected(position, grid::ToAxis(face));
    largest_error =
        std::max(largest_error, std::abs(run.solved->arrays.velocity_after_pressure->data()[place] - wanted));
  }
  return largest_error;
}

// The same over every solved face.
template <typename Expected>
double ComputeLargestVelocityError(const JointRun& run, Expected expected) {
  return ComputeLargestVelocityErrorOver(run, expected, [](Vec3) {
    return true;
  });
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

// The counts of a run of steps, summed over the steps; the outer count also by its largest step.
struct StepCounts {
  int step_count = 0;
  int outer_iteration_count = 0;
  int largest_outer_iteration_count = 0;
  int velocity_solve_count = 0;
  int velocity_iteration_count = 0;
};

// The counts of `results`.
StepCounts ToStepCounts(std::span<const ViscosityResult> results) {
  StepCounts counts;
  for (const ViscosityResult& result : results) {
    counts.step_count += 1;
    counts.outer_iteration_count += result.pressure_iteration_count;
    counts.largest_outer_iteration_count =
        std::max(counts.largest_outer_iteration_count, result.pressure_iteration_count);
    counts.velocity_solve_count += result.velocity_solve_count;
    counts.velocity_iteration_count += result.velocity_iteration_count;
  }
  return counts;
}

// Prints the counts of a run of steps (the project owner reads them to choose the outer direction).
void PrintCounts(const std::string& name, std::span<const ViscosityResult> results) {
  const StepCounts counts = ToStepCounts(results);
  std::cout << name << ": " << counts.step_count << " steps, " << counts.outer_iteration_count
            << " outer iterations (at most " << counts.largest_outer_iteration_count << " in a step), "
            << counts.velocity_solve_count << " inner solves, " << counts.velocity_iteration_count
            << " inner iterations\n";
}

// A run that has been stepped, with the result of each step.
struct SteppedRun {
  std::unique_ptr<JointRun> run;
  std::vector<ViscosityResult> results;
};

// Runs the linear shear channel of `layout` for kShearStepCount steps from u = z, with sticking x ends or not and
// `x_cell_count` cells along x (0: the default), and prints its counts under `name`. A null run, with a test failure,
// when a step fails.
SteppedRun SolveLinearShearSteps(SceneLayout layout, bool ends_stick, int x_cell_count, const std::string& name) {
  std::unique_ptr<JointRun> run = BuildShearRun(layout, ComputeLinearProfile, ends_stick, x_cell_count);
  if (run == nullptr) {
    return {};
  }
  ApplyVelocityBeforePressure(*run, ComputeLinearShearVelocity);
  std::expected<std::vector<ViscosityResult>, ViscosityFailure> results =
      testing::RunViscousSceneSteps(*run->fixture, *run->solved, kShearStepCount, kDefaultSettings);
  if (!results.has_value()) {
    ADD_FAILURE() << "a step failed: error " << static_cast<int>(results.error().error);
    return {};
  }
  PrintCounts(name, *results);
  return {.run = std::move(run), .results = std::move(*results)};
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

// Prints the counts of one probe and the seconds for each outer iteration, each inner iteration (one use of the
// operator) and each inner iteration and liquid cell. The seconds are those of RunViscousSceneSteps, which also
// rebuilds the equations and the rate points, so each rate is an upper bound of the solve's.
void PrintProbe(const std::string& name, const ViscosityResult& result, double seconds, std::size_t liquid_cell_count) {
  const double outer_rounds = result.pressure_iteration_count + 1;
  const double operator_uses = std::max(result.velocity_iteration_count, 1);
  std::cout << name << ": " << result.pressure_iteration_count << " outer iterations, " << result.velocity_solve_count
            << " inner solves, " << result.velocity_iteration_count << " inner iterations, " << seconds << " s; "
            << seconds / outer_rounds << " s per outer round, " << seconds / operator_uses << " s per operator use, "
            << seconds / operator_uses / static_cast<double>(liquid_cell_count) << " s per operator use and cell ("
            << liquid_cell_count
            << " liquid cells; the seconds include the rebuild of the equations and the rate points)\n";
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

// The start of a step, written out here and not by ApplyStepStart: each solved face (face inertia above 0) takes the
// last solved velocity (null: its own value) plus gravity x step duration along -z on a z face, and the equations are
// built again from the scene's geometry. A given face is not touched.
bool ApplyStepStartByHand(JointRun& run, const grid::FaceValues<double>* last_velocity) {
  testing::ViscousScene& scene = *run.fixture->scene;
  double* velocity_before_pressure = run.fixture->velocity_before_pressure().data();
  for (std::size_t place = 0; place < ComputeFacePlaceCount(*run.fixture); ++place) {
    if (!(run.fixture->face_inertia_data()[place] > 0.0)) {
      continue;
    }
    const double last = last_velocity != nullptr ? last_velocity->data()[place] : velocity_before_pressure[place];
    const bool is_vertical = grid::ToAxis(grid::FacePlaceIndex{.value = static_cast<std::uint32_t>(place)}) == Axis::kZ;
    velocity_before_pressure[place] = is_vertical ? last - (scene.gravity * scene.step_duration) : last;
  }
  pressure::EquationInputs inputs = scene.pressure_scene->inputs();
  inputs.blocking_material_faces = std::span<const pressure::BlockingMaterialFace>(scene.blocking_faces);
  const std::expected<pressure::PressureEquations, pressure::PressureFailure> equations =
      pressure::BuildPressureEquations(inputs, *scene.pressure_scene->held.buffers);
  if (!equations.has_value()) {
    return false;
  }
  scene.equations = *equations;
  return true;
}

// The bit patterns of the velocity before pressure at every face piece that is not solved (face inertia 0): the given
// faces and the faces of the solids.
std::vector<std::uint64_t> ToUnsolvedFaceWords(const JointRun& run) {
  const grid::GridTables tables = run.fixture->staggered_grid().tables(RunOn::kCpu);
  std::vector<std::uint64_t> words;
  for (std::size_t place = 0; place < ComputeFacePlaceCount(*run.fixture); ++place) {
    if (tables.face_piece_kinds[place] == grid::FacePieceKind::kNotAPiece
        || run.fixture->face_inertia_data()[place] > 0.0) {
      continue;
    }
    words.push_back(std::bit_cast<std::uint64_t>(run.fixture->velocity_before_pressure().data()[place]));
  }
  return words;
}

TEST(RunViscousSceneSteps, TwoSteps_EqualTwoChainedCalls) {
  // The channel n 4 (2 x 2 x 4 cells) under gravity, from the linear profile: its x ends hold given faces at the
  // profile, and the plate and the base hold given z faces, which a step start must leave alone.
  const auto build_channel = [] {
    std::unique_ptr<JointRun> run = BuildRunOfFixture(BuildRatePointFixture(
        testing::ShearChannelSettings{
            .n = 4,
            .top_speed = kTopSpeed,
            .dt = kShearStepDuration,
            .profile = ComputeLinearProfile,
        }
    ));
    if (run != nullptr) {
      run->fixture->scene->gravity = 9.81;
      ApplyVelocityBeforePressure(*run, ComputeLinearShearVelocity);
    }
    return run;
  };
  std::unique_ptr<JointRun> steps = build_channel();
  std::unique_ptr<JointRun> chained = build_channel();
  ASSERT_NE(steps, nullptr);
  ASSERT_NE(chained, nullptr);
  const std::vector<std::uint64_t> unsolved_words_before = ToUnsolvedFaceWords(*steps);
  ASSERT_FALSE(unsolved_words_before.empty());
  const std::expected<std::vector<ViscosityResult>, ViscosityFailure> results =
      testing::RunViscousSceneSteps(*steps->fixture, *steps->solved, 2, kDefaultSettings);
  ASSERT_TRUE(results.has_value());
  ASSERT_EQ(results->size(), 2U);
  PrintCounts("two steps of the channel n 4", *results);
  // The same two steps by hand: the start of a step, the solve, the start of the next step from the velocity just
  // solved, the solve.
  ASSERT_TRUE(ApplyStepStartByHand(*chained, nullptr));
  const std::expected<ViscosityResult, ViscosityFailure> first = SolveViscosityAndPressure(
      chained->fixture->ToViscosityInputs(),
      kDefaultSettings,
      nullptr,
      chained->fixture->buffers(),
      chained->solved->arrays
  );
  ASSERT_TRUE(first.has_value());
  ASSERT_TRUE(ApplyStepStartByHand(*chained, chained->solved->arrays.velocity_after_pressure));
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
  // The given faces keep their bytes through the two steps.
  EXPECT_EQ(ToUnsolvedFaceWords(*steps), unsolved_words_before);
  // Gravity on the channel needs a pressure: the first step is not solved by the start pressure.
  EXPECT_GT((*results)[0].pressure_iteration_count, 0);
}

// The largest absolute value of the dense pressures.
double FindLargestAbsolutePressure(const std::vector<double>& pressures) {
  double largest = 0;
  for (const double pressure : pressures) {
    largest = std::max(largest, std::abs(pressure));
  }
  return largest;
}

// The carry of a sealed gas blob over two steps of the driven open twin (the scene of the dense reference). The second
// step starts from the first step's velocity and from its blob pressure q_1 as the carried one, and it is the dense
// reference's second step: the reference with x_before and the carried pressure taken from the dense first step. The
// scene's blob holds q_1 to the bit after the run, and the second step's pressures (7 cells and the blob) are the dense
// ones within 1e-8 of the largest of step 2 (307.9 Pa), 3.1e-6 Pa. The scene has no gravity (the dense step 2 adds no
// -g dt to the velocity, as ApplyStepStart would), which the test checks. The stop rule of 1e-11 1/s over 1e-3 m3
// leaves at most 3.7e-7 Pa in one step (the unit tests' derivation). Step 2 carries step 1's error in q_1 and in the
// velocities through the squeeze and the momentum; it stays a few times that reach, and the measured whole difference
// is 2.4e-10 Pa, against the bound of 3.1e-6 Pa.
TEST(RunViscousSceneSteps, TwoStepsOfTheBlobScene_CarryTheBlobPressure) {
  constexpr double kViscosity = 50;  // Pa s, the coupled terms scene's.
  testing::CoupledTermsSceneSettings scene_settings;
  scene_settings.has_near_material_face = false;
  scene_settings.has_free_solid = false;
  std::unique_ptr<JointRun> run = BuildRunOfFixture(BuildRatePointFixture(scene_settings));
  ASSERT_NE(run, nullptr);
  testing::ApplyLiquidViscosity(*run->fixture, kViscosity);
  run->solved = testing::BuildHeldSolvedArrays(run->fixture->staggered_grid(), 1);
  ASSERT_NE(run->solved, nullptr);
  ASSERT_EQ(run->fixture->scene->gravity, 0.0);
  ViscositySettings settings;
  settings.pressure_acceptance.max_volume_error_rate = 1e-11;
  settings.velocity_solve.tolerance = 1e-12;

  // The dense reference's two steps: the second from the velocity and the blob pressure of the first.
  const CoupledTermsReference first_reference =
      BuildCoupledTermsReference({.viscosity = kViscosity, .is_open_twin = true});
  const std::optional<DenseStepResult> first_dense = SolveStepThroughPressure(first_reference);
  ASSERT_TRUE(first_dense.has_value());
  CoupledTermsReference second_reference = first_reference;
  second_reference.velocity_before = first_dense->velocity;
  second_reference.carried_pressure[kPressureBlob] = first_dense->pressure[kPressureBlob];
  const std::optional<DenseStepResult> second_dense = SolveStepThroughPressure(second_reference);
  ASSERT_TRUE(second_dense.has_value());

  const std::expected<std::vector<ViscosityResult>, ViscosityFailure> results =
      testing::RunViscousSceneSteps(*run->fixture, *run->solved, 2, settings);
  ASSERT_TRUE(results.has_value());
  ASSERT_EQ(results->size(), 2U);
  PrintCounts("two steps of the blob scene", *results);
  const double second_blob_pressure = run->solved->arrays.sealed_gas_pressure[0];
  const double pressure_scale = FindLargestAbsolutePressure(second_dense->pressure);
  // The scene's blob holds the first step's pressure, the one the second step started from: the dense first step's
  // within the bound, and far from the 30 Pa it carried at the start.
  const double carried_pressure = run->fixture->scene->sealed_gas_blobs[0].pressure_above_atmosphere;
  EXPECT_NEAR(carried_pressure, first_dense->pressure[kPressureBlob], 1e-8 * pressure_scale);
  EXPECT_GT(std::abs(carried_pressure - first_reference.carried_pressure[kPressureBlob]), 1.0);
  EXPECT_EQ(run->fixture->scene->equations.sealed_gas_blob_count, 1U);
  EXPECT_NEAR(second_blob_pressure, second_dense->pressure[kPressureBlob], 1e-8 * pressure_scale);
  for (int cell_number = 1; cell_number < 8; ++cell_number) {
    const grid::CellCoord coord = {.x = cell_number % 2, .y = (cell_number / 2) % 2, .z = cell_number / 4};
    const grid::GridTables tables = run->fixture->staggered_grid().tables(RunOn::kCpu);
    const grid::CellPlaceIndex cell = grid::FindCellPlace(tables, grid::ToCellId(grid::SizeLevel{0}, coord));
    ASSERT_NE(cell.value, grid::kNoIndex);
    EXPECT_NEAR(
        run->solved->arrays.pressure->data()[cell.value],
        second_dense->pressure[static_cast<std::size_t>(cell_number - 1)],
        1e-8 * pressure_scale
    ) << "cell "
      << cell_number;
  }
}

// A step start with a carried pressure that does not hold one value for each blob of the scene is kBadInput, and
// changes nothing: the scene's blob keeps its pressure.
TEST(RunViscousSceneSteps, CarriedPressureOfAnotherSize_IsBadInput) {
  testing::CoupledTermsSceneSettings scene_settings;
  scene_settings.has_near_material_face = false;
  scene_settings.has_free_solid = false;
  const std::unique_ptr<JointRun> run = BuildRunOfFixture(BuildRatePointFixture(scene_settings));
  ASSERT_NE(run, nullptr);
  const double blob_pressure_before = run->fixture->scene->sealed_gas_blobs[0].pressure_above_atmosphere;
  const std::array<double, 2> two_values = {1.0, 2.0};
  const std::expected<void, ViscosityFailure> started = testing::ApplyStepStart(*run->fixture, nullptr, two_values);
  ASSERT_FALSE(started.has_value());
  EXPECT_EQ(started.error().error, ViscosityError::kBadInput);
  EXPECT_EQ(run->fixture->scene->sealed_gas_blobs[0].pressure_above_atmosphere, blob_pressure_before);
}

// The linear shear u_x = z between a fixed base and the plate at 1 m/s, n 16, ratio 1, dt 0.005, 10 steps, the liquid
// sticking at the x ends (ShearChannelSettings::ends_stick; the free-slip ends of the default scene leave the shear
// stress of the first column of z faces with no opposite side, a drift of 8e-4).
//
// Same size: the profile is a fixed point to the solve's tolerance. The largest error is 1.5e-10 m/s (measured): the
// inner solve stops at 1e-10 of the largest momentum entry (ViscositySettings' default tolerance), so each step can
// leave about that much, and not round-off. The bound is 1e-9 relative to the plate speed, room for that stop over 10
// steps (the design's 1e-10 is one step's words). A 1e-3 relative error in one rate point coefficient moves it to
// 7.6e-7 (a run with the first stored coefficient of the first rate point times 1.001), 760 times the bound.
constexpr double kSameSizeShearBound = 1e-9;  // Relative to the plate speed.

TEST(JointSolve, LinearShearSameSize_StaysAtTheProfile) {
  const SteppedRun stepped = SolveLinearShearSteps(SceneLayout::kSameSize, true, 0, "linear shear, same size");
  ASSERT_NE(stepped.run, nullptr);
  const double largest_error = ComputeLargestVelocityError(*stepped.run, ComputeLinearShearVelocity);
  std::cout << "linear shear, same size: largest velocity error " << largest_error << " m/s\n";
  EXPECT_LT(largest_error, kSameSizeShearBound * kTopSpeed);
  CheckLinearShearDigests("linear_shear_same_size", *stepped.run);
}

// The joint solve accepts sealed gas blobs and writes their pressures, and a call with no blob keeps the bytes it gave
// before: the two linear shear cases give the digests of tests/viscosity/data/joint_solve_uncoupled_words.txt, which
// were written when the solve took no blob. The digests are only read here, whatever FLUIDITY_WRITE_VISCOSITY_DATA is
// (the file is rewritten only when a change to the solve moves the bits on purpose: the size change channel's were
// written again when the outer loop began to take each cell's share of a sealed blob's leftover rate out of its volume
// error; that channel's leftover is round-off, and its pressure moved by 5e-13 of itself). The two cases
// call no libm function beyond sqrt (no turn, no trigonometry), so the digests are the same on every platform.
TEST(JointSolve, CouplingAbsent_SameBytesAsBefore) {
  const std::map<std::string, std::string> stored = ReadWordsFile();
  const std::array<std::pair<const char*, SceneLayout>, 2> cases = {
      std::pair<const char*, SceneLayout>{"linear_shear_same_size", SceneLayout::kSameSize},
      std::pair<const char*, SceneLayout>{"linear_shear_size_change", SceneLayout::kSizeChange},
  };
  for (const auto& [name, layout] : cases) {
    const SteppedRun stepped = SolveLinearShearSteps(layout, true, 0, name);
    ASSERT_NE(stepped.run, nullptr) << name;
    const std::array<std::uint64_t, 2> digests = ComputeOutputDigests(*stepped.run);
    ASSERT_TRUE(stored.contains(std::string(name) + "_pressure")) << "no digest in " << FLUIDITY_JOINT_SOLVE_WORDS_PATH;
    EXPECT_EQ(stored.at(std::string(name) + "_pressure"), ToHex(digests[0])) << name;
    EXPECT_EQ(stored.at(std::string(name) + "_velocity"), ToHex(digests[1])) << name;
  }
}

// The same channel with two size levels: the change at z 0.5. It is weaker than the same-size check: the checkerboard
// on the size change described below stays. The fitted point beside an x end reads the wall's solid point with the
// flow given through the end face along x (FindGivenNormalVelocity), not the wall at rest: with the wall at rest the
// field error was 1.16e-2 m/s beside the ends, and it is 1.53e-3 m/s since. The bound is 2e-2 relative to the plate
// speed, kept as pinned. It pins the field, not the physics; the digest pins the bits. The cells beyond the reach of
// the fit from either x end are checked on a longer channel, below.
constexpr double kSizeChangeShearBound = 2e-2;  // Relative to the plate speed.

TEST(JointSolve, LinearShearSizeChange_StaysNearTheProfile) {
  const SteppedRun stepped = SolveLinearShearSteps(SceneLayout::kSizeChange, true, 0, "linear shear, size change");
  ASSERT_NE(stepped.run, nullptr);
  const double largest_error = ComputeLargestVelocityError(*stepped.run, ComputeLinearShearVelocity);
  std::cout << "linear shear, size change: largest velocity error " << largest_error << " m/s\n";
  EXPECT_LT(largest_error, kSizeChangeShearBound * kTopSpeed);
  CheckLinearShearDigests("linear_shear_size_change", *stepped.run);
}

// The longer channel of the size change layout, 16 cells along x (1 m): the faces farther than kEndReach from both x
// ends. The fit of a rate point reads the faces within 1.5 cell widths, and the widest cell is 2/16 m, so the wall
// reaches 3/16 m; the face sits on the cell edge of a point, one more cell width of 2/16 m: kEndReach is 5/16 m.
constexpr int kLongChannelCellCount = 16;
constexpr double kEndReach = 5.0 / kShearCellCount;  // m, the distance from an x end that the end effects reach.
// The error there is 1.7e-3 m/s (measured) and it is not an end effect: it is a checkerboard of the z faces on the size
// change at z 0.5 (alternating sign from cell to cell, the same at every x between the ends). It is not the fit: every
// interior rate is exact for u = z. The cause is that the sum of weight x coefficient x stress at a face does not
// vanish where edge points meet fitted points, so a constant stress still gives a force near the size change. That is a
// property of the design's method, kept for the project owner to decide. The bound is 2.5e-3 relative to the plate
// speed; the same-size channel has no such error.
constexpr double kSizeChangeInteriorBound = 2.5e-3;

TEST(JointSolve, LinearShearSizeChange_InteriorStaysAtTheProfile) {
  const SteppedRun stepped =
      SolveLinearShearSteps(SceneLayout::kSizeChange, true, kLongChannelCellCount, "linear shear, size change, long");
  ASSERT_NE(stepped.run, nullptr);
  const double length = static_cast<double>(kLongChannelCellCount) / kShearCellCount;
  const auto is_interior = [length](Vec3 position) {
    return position.x > kEndReach && position.x < length - kEndReach;
  };
  const double interior_error = ComputeLargestVelocityErrorOver(*stepped.run, ComputeLinearShearVelocity, is_interior);
  const double whole_error = ComputeLargestVelocityError(*stepped.run, ComputeLinearShearVelocity);
  std::cout << "linear shear, size change, long: largest velocity error " << whole_error << " m/s over the field, "
            << interior_error << " m/s beyond " << kEndReach << " m of both x ends\n";
  EXPECT_LT(interior_error, kSizeChangeInteriorBound * kTopSpeed);
  EXPECT_LT(whole_error, kSizeChangeShearBound * kTopSpeed);
}

// Sets the velocity before pressure of every solved face of `run` to a fixed pseudo-random value of at most 0.005 m/s
// in magnitude: a velocity with flow imbalance in most cells, so the outer loop runs.
void ApplyDivergentStart(JointRun& run) {
  for (std::size_t place = 0; place < ComputeFacePlaceCount(*run.fixture); ++place) {
    if (run.fixture->face_inertia_data()[place] > 0.0) {
      const auto hash = static_cast<std::uint32_t>((place + 1) * 2654435761U);
      run.fixture->velocity_before_pressure().data()[place] =
          ((static_cast<double>(hash % 1000U) / 1000.0) - 0.5) * 0.01;
    }
  }
}

// The design's "Nearly inviscid" test: a liquid of 1e-12 Pa s gives the same velocity and pressure as SolvePressure on
// the same scene, to the pressure stop rule. The rule (SolveSettings::max_volume_error_rate, 2e-5 1/s) accepts any
// velocity whose volume error in each cell is at most 2e-5 times the cell's volume per second, so two accepted
// solutions differ by a field of volume error at most 4e-5 1/s in each cell: its velocity by at most 4e-5 times the
// height of the channel (1 m) per second, and its pressure by at most density / dt times that velocity times the
// height. The start velocity has flow imbalance, so the outer loop runs; both layouts. The reference starts from the
// same velocity before pressure and the same equations (a second scene of the same build).
TEST(JointSolve, NearlyInviscidLiquid_MatchesSolvePressure) {
  const pressure::SolveSettings stop_rule;
  const double accepted_difference_rate = 2.0 * stop_rule.max_volume_error_rate;  // 1/s.
  const double velocity_bound = accepted_difference_rate * 1.0;  // m/s, times the height 1 m.
  const double pressure_bound = 1000.0 / kShearStepDuration * velocity_bound * 1.0;  // Pa.
  for (const SceneLayout layout : {SceneLayout::kSameSize, SceneLayout::kSizeChange}) {
    std::unique_ptr<JointRun> joint = BuildShearRun(layout, ComputeLinearProfile);
    std::unique_ptr<JointRun> reference = BuildShearRun(layout, ComputeLinearProfile);
    ASSERT_NE(joint, nullptr);
    ASSERT_NE(reference, nullptr);
    testing::ApplyLiquidViscosity(*joint->fixture, 1e-12);
    for (JointRun* run : {joint.get(), reference.get()}) {
      ApplyDivergentStart(*run);
      ASSERT_TRUE(testing::ApplyStepStart(*run->fixture, nullptr).has_value());
    }
    const std::expected<ViscosityResult, ViscosityFailure> joint_result = SolveViscosityAndPressure(
        joint->fixture->ToViscosityInputs(),
        kDefaultSettings,
        nullptr,
        joint->fixture->buffers(),
        joint->solved->arrays
    );
    ASSERT_TRUE(joint_result.has_value()) << "error " << static_cast<int>(joint_result.error().error);
    const std::expected<pressure::SolveResult, pressure::PressureFailure> reference_result = pressure::SolvePressure(
        reference->fixture->scene->equations,
        stop_rule,
        nullptr,
        reference->solved->arrays,
        reference->fixture->pressure_buffers()
    );
    ASSERT_TRUE(reference_result.has_value()) << "error " << static_cast<int>(reference_result.error().error);
    double largest_velocity_difference = 0.0;
    for (std::size_t place = 0; place < ComputeFacePlaceCount(*joint->fixture); ++place) {
      largest_velocity_difference = std::max(
          largest_velocity_difference,
          std::abs(
              joint->solved->arrays.velocity_after_pressure->data()[place]
              - reference->solved->arrays.velocity_after_pressure->data()[place]
          )
      );
    }
    double largest_pressure_difference = 0.0;
    for (std::size_t place = 0; place < ComputeCellPlaceCount(*joint->fixture); ++place) {
      largest_pressure_difference = std::max(
          largest_pressure_difference,
          std::abs(joint->solved->arrays.pressure->data()[place] - reference->solved->arrays.pressure->data()[place])
      );
    }
    std::cout << "nearly inviscid, layout " << static_cast<int>(layout) << ": "
              << joint_result->pressure_iteration_count << " outer iterations, " << joint_result->velocity_solve_count
              << " inner solves, " << joint_result->velocity_iteration_count << " inner iterations (SolvePressure "
              << reference_result->iteration_count << " iterations); largest difference " << largest_velocity_difference
              << " m/s (bound " << velocity_bound << "), " << largest_pressure_difference << " Pa (bound "
              << pressure_bound << ")\n";
    EXPECT_GT(joint_result->pressure_iteration_count, 0);
    EXPECT_LE(joint_result->flow_imbalance.max_volume_error_rate, stop_rule.max_volume_error_rate);
    EXPECT_LE(reference_result->report.max_volume_error_rate, stop_rule.max_volume_error_rate);
    EXPECT_LT(largest_velocity_difference, velocity_bound);
    EXPECT_LT(largest_pressure_difference, pressure_bound);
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
            << " m/s of " << largest_speed << " m/s\n";
  PrintCounts("rigid rotation", *results);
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
    PrintProbe("syrup column n 8 x 8 x 16", result, elapsed.count(), ComputeLiquidCellCount(*run->fixture));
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
    PrintProbe("closed box n 20 w 0.005", result, elapsed.count(), ComputeLiquidCellCount(*run->fixture));
    EXPECT_LT(result.pressure_iteration_count, kDefaultSettings.max_pressure_iterations);
  }
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::viscosity
