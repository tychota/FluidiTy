#include "fluidity/viscosity/rate_points.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include "fluidity/base/axis.h"
#include "fluidity/base/buffer.h"
#include "fluidity/base/memory_count.h"
#include "fluidity/base/run_memory.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/scalar_math.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/pressure/flow_imbalance.h"
#include "fluidity/pressure/geometry_snapshot.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/testing/held_values.h"
#include "fluidity/pressure/testing/pressure_scenes.h"
#include "fluidity/transfer/cells_from_particles.h"
#include "fluidity/transfer/transfer_arrays.h"
#include "fluidity/transfer/transfer_error.h"
#include "fluidity/viscosity/deformation_rate.h"
#include "fluidity/viscosity/rate_point_steps.h"
#include "fluidity/viscosity/testing/edge_rules_reference.h"
#include "fluidity/viscosity/testing/viscosity_scenes.h"
#include "fluidity/viscosity/viscosity_buffers.h"
#include "fluidity/viscosity/viscosity_error.h"

namespace fluidity::viscosity {
namespace {

// NOLINTBEGIN(readability-function-cognitive-complexity): a test expands one branch for each EXPECT_ macro.

// The cell amounts of the tests: arrays bound to the grid, with the memory they live in. Declared first, so the memory
// is destroyed after the arrays.
struct HeldAmounts {
  std::unique_ptr<RunMemory> run_memory;
  transfer::CellsFromParticles amounts;
};

// Builds cell amounts of one ingredient for `staggered_grid`, valid for `step_try`, every amount 0.
std::optional<HeldAmounts> BuildHeldAmounts(const grid::StaggeredGrid& staggered_grid, std::uint64_t step_try) {
  constexpr std::uint32_t kIngredientCount = 1;
  const std::uint32_t room = std::max<std::uint32_t>(staggered_grid.counts().cell_blocks, 1);
  const std::size_t cell_places = std::size_t{room} * static_cast<std::size_t>(grid::kCellPlacesPerBlock);
  const std::size_t byte_count = (3 * ComputeRunMemoryPieceBytes(cell_places * sizeof(double)))
      + ComputeRunMemoryPieceBytes(cell_places * kIngredientCount * sizeof(double));
  std::expected<RunMemory, BufferError> block = BuildRunMemory(RunOn::kCpu, byte_count);
  if (!block.has_value()) {
    return std::nullopt;
  }
  HeldAmounts held;
  held.run_memory = std::make_unique<RunMemory>(std::move(*block));
  std::expected<transfer::CellsFromParticles, transfer::TransferFailure> built =
      transfer::BuildCellsFromParticles(RunOn::kCpu, room, kIngredientCount, *held.run_memory);
  if (!built.has_value()) {
    return std::nullopt;
  }
  held.amounts = std::move(*built);
  const bool is_bound = grid::ApplyGridVersion(held.amounts.mass, staggered_grid).has_value()
      && grid::ApplyGridVersion(held.amounts.rest_volume, staggered_grid).has_value()
      && grid::ApplyGridVersion(held.amounts.current_volume, staggered_grid).has_value();
  if (!is_bound) {
    return std::nullopt;
  }
  held.amounts.grid_version = staggered_grid.version();
  held.amounts.step_try = step_try;
  return held;
}

// The viscosity buffers of the tests with the memory they live in.
struct HeldBuffers {
  std::unique_ptr<RunMemory> run_memory;
  std::unique_ptr<ViscosityBuffers> buffers;
};

// Builds buffers for `staggered_grid` with room for kMaxRatePointsPerCell rate points in every cell.
std::optional<HeldBuffers> BuildHeldBuffers(const grid::StaggeredGrid& staggered_grid) {
  const std::int64_t block_count = std::max<std::int64_t>(staggered_grid.counts().cell_blocks, 1);
  const std::int64_t cell_count = block_count * grid::kCellPlacesPerBlock;
  const std::int64_t point_count = kMaxRatePointsPerCell * cell_count;
  const ViscosityBufferSettings settings = {
      .run_on = RunOn::kCpu,
      .max_face_count = block_count * grid::kFacePlacesPerBlock,
      .max_cell_count = cell_count,
      .max_rate_point_count = point_count,
      .max_coefficient_count = point_count * kMaxFacesPerRatePoint,
      .max_solids = 4,
      .max_ingredients = 2,
  };
  std::expected<RunMemory, BufferError> block =
      BuildRunMemory(RunOn::kCpu, static_cast<std::size_t>(ComputeViscosityBufferBytes(settings)));
  if (!block.has_value()) {
    return std::nullopt;
  }
  HeldBuffers held;
  held.run_memory = std::make_unique<RunMemory>(std::move(*block));
  std::expected<ViscosityBuffers, ViscosityFailure> built =
      BuildViscosityBuffers(settings, *held.run_memory, *held.run_memory);
  if (!built.has_value()) {
    return std::nullopt;
  }
  held.buffers = std::make_unique<ViscosityBuffers>(std::move(*built));
  return held;
}

// A scene with the amounts, the buffers and the face inertia of its equations, to build its rate points. Held by a
// unique_ptr: the inputs point into it.
struct Fixture {
  std::unique_ptr<testing::ViscousScene> scene;
  HeldAmounts held_amounts;
  HeldBuffers held_buffers;
  std::optional<pressure::HeldFaceValues<double>> face_inertia;
  // The geometry the inputs read: the scene's, or a copy whose face pieces a test changed.
  pressure::GeometrySnapshot geometry;
  std::optional<pressure::HeldFaceValues<pressure::FacePieceGeometry>> changed_face_pieces;
  std::vector<double> ingredient_viscosity;
  const transfer::CellsFromParticles* amounts_pointer = nullptr;

  [[nodiscard]] const grid::StaggeredGrid& staggered_grid() const {
    return scene->pressure_scene->test_grid.grid;
  }
  [[nodiscard]] ViscosityBuffers& buffers() const {
    return *held_buffers.buffers;
  }

  // The inputs of a call over the whole grid.
  [[nodiscard]] RatePointInputs inputs() const {
    return {
        .grid = &staggered_grid(),
        .block_range = staggered_grid().all_blocks(),
        .geometry = &geometry,
        .cells_from_particles = std::span<const transfer::CellsFromParticles* const>(&amounts_pointer, 1),
        .ingredient_viscosity = ingredient_viscosity,
        .solids = scene->solids,
        .solid_slip_length = scene->solid_slip_length,
        .face_inertia = face_inertia.has_value() ? &face_inertia->values : nullptr,
        .velocity_before_pressure = &scene->pressure_scene->arrays.velocity_before_pressure,
        .step_duration = scene->step_duration,
    };
  }
};

// Builds a fixture for `settings`: one ingredient of 1 Pa s, a particle volume equal to the filled volume in every
// cell, and the face inertia of the scene's equations.
template <typename Settings>
std::unique_ptr<Fixture> BuildFixture(const Settings& settings) {
  std::expected<std::unique_ptr<testing::ViscousScene>, pressure::PressureFailure> scene =
      testing::BuildViscousScene(settings);
  if (!scene.has_value()) {
    ADD_FAILURE() << "the scene did not build";
    return nullptr;
  }
  auto fixture = std::make_unique<Fixture>();
  fixture->scene = std::move(*scene);
  const grid::StaggeredGrid& staggered_grid = fixture->staggered_grid();
  fixture->geometry = fixture->scene->pressure_scene->geometry;
  std::optional<HeldAmounts> amounts = BuildHeldAmounts(staggered_grid, fixture->geometry.step_try);
  std::optional<HeldBuffers> buffers = BuildHeldBuffers(staggered_grid);
  fixture->face_inertia = pressure::BuildHeldFaceValues<double>(staggered_grid, 0.0);
  if (!amounts.has_value() || !buffers.has_value() || !fixture->face_inertia.has_value()) {
    ADD_FAILURE() << "the amounts, the buffers or the face inertia did not build";
    return nullptr;
  }
  if (!pressure::ComputeFaceInertia(fixture->scene->equations, fixture->face_inertia.value().values).has_value()) {
    ADD_FAILURE() << "ComputeFaceInertia failed";
    return nullptr;
  }
  fixture->held_amounts = std::move(*amounts);
  fixture->held_buffers = std::move(*buffers);
  fixture->ingredient_viscosity = {1.0};
  fixture->amounts_pointer = &fixture->held_amounts.amounts;
  const std::size_t cell_places = std::size_t{staggered_grid.counts().cell_blocks} * grid::kCellPlacesPerBlock;
  for (std::size_t place = 0; place < cell_places; ++place) {
    const double filled_volume = fixture->geometry.cells->data()[place].filled_volume;
    fixture->held_amounts.amounts.mass.data()[place] = 1000.0 * filled_volume;
    fixture->held_amounts.amounts.rest_volume.data()[place] = filled_volume;
    fixture->held_amounts.amounts.current_volume.data()[place] = filled_volume;
    fixture->held_amounts.amounts.ingredient_volume.data()[place] = filled_volume;
  }
  return fixture;
}

// Builds the rate points of `fixture` and gives their snapshot; fails the test when the build fails.
std::optional<RatePointsSnapshot> BuildSnapshot(const Fixture& fixture) {
  const std::expected<void, ViscosityFailure> built = BuildRatePoints(fixture.inputs(), fixture.buffers());
  if (!built.has_value()) {
    ADD_FAILURE() << "BuildRatePoints failed, error " << static_cast<int>(built.error().error);
    return std::nullopt;
  }
  return ReadRatePoints(fixture.buffers());
}

// The values of a face array of a velocity function of the face's centre: `component` of the field along each face's
// own axis.
using VelocityFunction = Vec3 (*)(Vec3 position);

std::optional<pressure::HeldFaceValues<double>>
BuildVelocityOfFunction(const grid::StaggeredGrid& staggered_grid, VelocityFunction velocity_function) {
  std::optional<pressure::HeldFaceValues<double>> velocity = pressure::BuildHeldFaceValues<double>(staggered_grid, 0.0);
  if (!velocity.has_value()) {
    return std::nullopt;
  }
  const grid::GridTables tables = staggered_grid.tables(RunOn::kCpu);
  const std::uint32_t face_places = tables.block_count * static_cast<std::uint32_t>(grid::kFacePlacesPerBlock);
  for (std::uint32_t place = 0; place < face_places; ++place) {
    if (tables.face_piece_kinds[place] == grid::FacePieceKind::kNotAPiece) {
      continue;
    }
    const grid::FacePlaceIndex face{.value = place};
    const Vec3 field = velocity_function(grid::ComputeFacePosition(tables, face));
    velocity->values.data()[place] = math::ComputeAlongAxis(field, grid::ToAxis(face));
  }
  return velocity;
}

// The rate of a point (1/s): the sum of coefficient x velocity over its face pieces, then rate_from_solids.
double ComputeRateOfPoint(
    const RatePointsSnapshot& snapshot,
    const DeformationRatePoint& point,
    const grid::FaceValues<double>& velocity
) {
  double rate = 0.0;
  for (std::int32_t entry = 0; entry < point.coefficient_count; ++entry) {
    const FaceCoefficient& coefficient =
        snapshot.coefficients[static_cast<std::size_t>(point.first_coefficient) + static_cast<std::size_t>(entry)];
    rate += coefficient.coefficient * velocity.data()[coefficient.face_piece_index.value];
  }
  return rate + point.rate_from_solids;
}

// The coefficient entries of a point.
std::vector<FaceCoefficient> ReadCoefficients(const RatePointsSnapshot& snapshot, const DeformationRatePoint& point) {
  std::vector<FaceCoefficient> coefficients;
  coefficients.reserve(static_cast<std::size_t>(point.coefficient_count));
  for (std::int32_t entry = 0; entry < point.coefficient_count; ++entry) {
    coefficients.push_back(
        snapshot.coefficients[static_cast<std::size_t>(point.first_coefficient) + static_cast<std::size_t>(entry)]
    );
  }
  return coefficients;
}

// The channel of the tests: 2 x 2 x 4 cells of w = 1/4 m, the plate at speed 1, ends given at u_x = z.
constexpr double kChannelWidth = 0.25;  // m.

Vec3 ComputeHeightProfile(Vec3 position) {
  return {.x = position.z, .y = 0.0, .z = 0.0};
}

// The channel scene of the tests with the given slip lengths.
struct ChannelSlip {
  double base = 0;  // m, the base's slip length.
  double plate = 0;  // m, the plate's slip length.
};

std::unique_ptr<Fixture> BuildChannelFixture(ChannelSlip slip, bool is_profile_slip) {
  testing::ShearChannelSettings settings;
  settings.n = 4;
  settings.top_speed = 1.0;
  settings.base_slip_length = slip.base;
  settings.plate_slip_length = slip.plate;
  if (is_profile_slip) {
    settings.profile = [slip](double height) {
      return (height + slip.base) / (1.0 + slip.base);
    };
  } else {
    settings.profile = [](double height) {
      return height;
    };
  }
  return BuildFixture(settings);
}

// The shear points of `pair` that hold exactly one face of `face_axis`, at x `x_face` on that face when `face_axis`
// is X and the face centre's `height_axis` coordinate is `height` (+-1e-9 m).
std::vector<DeformationRatePoint> FindPointsWithOneFace(
    const Fixture& fixture,
    const RatePointsSnapshot& snapshot,
    std::pair<Axis, Axis> axis_pair,
    Axis face_axis,
    double x_edge,
    double height
) {
  const grid::GridTables tables = fixture.staggered_grid().tables(RunOn::kCpu);
  std::vector<DeformationRatePoint> found;
  for (const DeformationRatePoint& point : snapshot.points) {
    if (point.kind != RatePointKind::kEdgeShear || point.first_axis != axis_pair.first
        || point.second_axis != axis_pair.second) {
      continue;
    }
    const std::vector<FaceCoefficient> coefficients = ReadCoefficients(snapshot, point);
    int face_count = 0;
    bool is_match = false;
    for (const FaceCoefficient& coefficient : coefficients) {
      if (grid::ToAxis(coefficient.face_piece_index) != face_axis) {
        continue;
      }
      ++face_count;
      const Vec3 position = grid::ComputeFacePosition(tables, coefficient.face_piece_index);
      const double along_height = face_axis == Axis::kX && axis_pair.second == Axis::kZ ? position.z : position.y;
      is_match = std::abs(position.x - x_edge) < 1e-9 && std::abs(along_height - height) < 1e-9;
    }
    if (face_count == 1 && is_match) {
      found.push_back(point);
    }
  }
  return found;
}

// The coefficient of the only X face entry of `point`.
double ReadXCoefficient(const RatePointsSnapshot& snapshot, const DeformationRatePoint& point) {
  for (const FaceCoefficient& coefficient : ReadCoefficients(snapshot, point)) {
    if (grid::ToAxis(coefficient.face_piece_index) == Axis::kX) {
      return coefficient.coefficient;
    }
  }
  ADD_FAILURE() << "no X face entry";
  return 0.0;
}

// Checks, for the base slip length `base_slip_length`, the bottom, top and side points of the channel: the bottom XZ
// edges at x = w (the partner face is stored with the coefficient), at the x ends (the partner face is given: stored 0,
// its coefficient x its flow in rate_from_solids), the top edges, ends included, and the XY edges at a y side.
void CheckChannelEdges(const Fixture& fixture, double base_slip_length) {
  const std::optional<RatePointsSnapshot> snapshot = BuildSnapshot(fixture);
  ASSERT_TRUE(snapshot.has_value());
  const std::optional<pressure::HeldFaceValues<double>> velocity =
      BuildVelocityOfFunction(fixture.staggered_grid(), ComputeHeightProfile);
  ASSERT_TRUE(velocity.has_value());
  const double half = 0.5 * kChannelWidth;
  // The coefficient on the partner face: 0.5 / sqrt(d (d + lambda)), d = w / 2: 4 for 0, 4 / sqrt(3) for w, 0 for +inf.
  const double bottom_coefficient = 0.5 / std::sqrt(half * (half + base_slip_length));
  const double expected_rate = bottom_coefficient * half;  // u_x at the partner face is z = w / 2; the base is at rest.
  for (const double x_edge : {0.0, kChannelWidth, 2.0 * kChannelWidth}) {
    const bool is_end = x_edge != kChannelWidth;
    const std::vector<DeformationRatePoint> bottom =
        FindPointsWithOneFace(fixture, *snapshot, {Axis::kX, Axis::kZ}, Axis::kX, x_edge, half);
    ASSERT_EQ(bottom.size(), 2U) << "x " << x_edge;
    for (const DeformationRatePoint& point : bottom) {
      // An end edge reads the base box's face at z 0, not the domain box's x side: the domain box's side gives 0.
      EXPECT_NEAR(ComputeRateOfPoint(*snapshot, point, velocity->values), expected_rate, 1e-12) << "x " << x_edge;
      if (is_end) {
        EXPECT_EQ(ReadXCoefficient(*snapshot, point), 0.0);
        EXPECT_NEAR(point.rate_from_solids, expected_rate, 1e-12);
      } else {
        EXPECT_NEAR(ReadXCoefficient(*snapshot, point), bottom_coefficient, 1e-12);
        EXPECT_EQ(point.rate_from_solids, 0.0);
      }
    }
    const std::vector<DeformationRatePoint> top =
        FindPointsWithOneFace(fixture, *snapshot, {Axis::kX, Axis::kZ}, Axis::kX, x_edge, 1.0 - half);
    ASSERT_EQ(top.size(), 2U) << "x " << x_edge;
    for (const DeformationRatePoint& point : top) {
      // The plate at z 1 moves at 1 m/s: (1 - (1 - w/2)) / (w/2) / 2 = 1/2.
      EXPECT_NEAR(ComputeRateOfPoint(*snapshot, point, velocity->values), 0.5, 1e-12) << "top x " << x_edge;
    }
  }
  // The XY edges at a y side hold one X face: they read the domain box, whose slip length is +infinity.
  int side_count = 0;
  for (const DeformationRatePoint& point : snapshot->points) {
    if (point.kind != RatePointKind::kEdgeShear || point.first_axis != Axis::kX || point.second_axis != Axis::kY) {
      continue;
    }
    int x_face_count = 0;
    for (const FaceCoefficient& coefficient : ReadCoefficients(*snapshot, point)) {
      x_face_count += grid::ToAxis(coefficient.face_piece_index) == Axis::kX ? 1 : 0;
    }
    if (x_face_count == 1) {
      ++side_count;
      EXPECT_EQ(ReadXCoefficient(*snapshot, point), 0.0);
    }
  }
  EXPECT_GT(side_count, 0);
}

TEST(BuildRatePoints, CornerCell_PicksBaseNotDomainSide) {
  for (const double base_slip_length : {0.0, kChannelWidth, math::kPositiveInfinity}) {
    const std::unique_ptr<Fixture> fixture = BuildChannelFixture({.base = base_slip_length}, false);
    ASSERT_NE(fixture, nullptr);
    CheckChannelEdges(*fixture, base_slip_length);
  }
}

TEST(BuildRatePoints, SolidFlowFace_ReadAtSolidFlow) {
  const ChannelSlip no_slip;
  const std::unique_ptr<Fixture> fixture = BuildChannelFixture(no_slip, false);
  ASSERT_NE(fixture, nullptr);
  // The end faces' velocity before pressure is 7 m/s; their solid flow stays at the profile.
  grid::FaceValues<double>& velocity_before_pressure = fixture->scene->pressure_scene->arrays.velocity_before_pressure;
  const grid::GridTables tables = fixture->staggered_grid().tables(RunOn::kCpu);
  const std::uint32_t face_places = tables.block_count * static_cast<std::uint32_t>(grid::kFacePlacesPerBlock);
  int end_face_count = 0;
  for (std::uint32_t place = 0; place < face_places; ++place) {
    const grid::FacePlaceIndex face{.value = place};
    if (tables.face_piece_kinds[place] == grid::FacePieceKind::kNotAPiece || grid::ToAxis(face) != Axis::kX) {
      continue;
    }
    const double x = grid::ComputeFacePosition(tables, face).x;
    if (x < 1e-9 || x > 2.0 * kChannelWidth - 1e-9) {
      velocity_before_pressure.data()[place] = 7.0;
      ++end_face_count;
    }
  }
  EXPECT_GT(end_face_count, 0);
  CheckChannelEdges(*fixture, 0.0);
}

TEST(BuildRatePoints, NavierSlipForce_IsMuAUOverHPlusLambda) {
  // The base slip length is w; u_x = (z + lambda) / (1 + lambda) everywhere, the ends given at it.
  const double lambda = kChannelWidth;
  const std::unique_ptr<Fixture> fixture = BuildChannelFixture({.base = lambda}, true);
  ASSERT_NE(fixture, nullptr);
  const std::optional<RatePointsSnapshot> snapshot = BuildSnapshot(*fixture);
  ASSERT_TRUE(snapshot.has_value());
  ASSERT_TRUE(fixture->face_inertia.has_value());
  const grid::GridTables tables = fixture->staggered_grid().tables(RunOn::kCpu);
  const std::size_t face_places = std::size_t{tables.block_count} * grid::kFacePlacesPerBlock;
  std::vector<double> velocity(face_places, 0.0);
  for (std::size_t place = 0; place < face_places; ++place) {
    const grid::FacePlaceIndex face{.value = static_cast<std::uint32_t>(place)};
    if (tables.face_piece_kinds[place] != grid::FacePieceKind::kNotAPiece && grid::ToAxis(face) == Axis::kX) {
      velocity[place] = (grid::ComputeFacePosition(tables, face).z + lambda) / (1.0 + lambda);
    }
  }
  // The bottom points at x = w that hold one X face at z = w / 2: the points whose force on the base is the slip force.
  const std::vector<DeformationRatePoint> bottom_points =
      FindPointsWithOneFace(*fixture, *snapshot, {Axis::kX, Axis::kZ}, Axis::kX, kChannelWidth, 0.5 * kChannelWidth);
  // The force of each point on each face: point_weight x coefficient x rate, summed by face place.
  std::vector<double> net_force(face_places, 0.0);
  std::vector<double> slip_force(face_places, 0.0);
  for (const DeformationRatePoint& point : snapshot->points) {
    double rate = point.rate_from_solids;
    for (const FaceCoefficient& coefficient : ReadCoefficients(*snapshot, point)) {
      rate += coefficient.coefficient * velocity[coefficient.face_piece_index.value];
    }
    const bool is_bottom_point = point.kind == RatePointKind::kEdgeShear
        && std::ranges::any_of(bottom_points, [&point](const DeformationRatePoint& bottom) {
                                   return bottom.first_coefficient == point.first_coefficient;
                                 });
    for (const FaceCoefficient& coefficient : ReadCoefficients(*snapshot, point)) {
      const double force = point.point_weight * coefficient.coefficient * rate;
      net_force[coefficient.face_piece_index.value] += force;
      if (is_bottom_point && grid::ToAxis(coefficient.face_piece_index) == Axis::kX) {
        slip_force[coefficient.face_piece_index.value] += force;
      }
    }
  }
  const double expected_force = (1.0 / 16.0) / 1.25;  // mu A U / (H + lambda), 0.05 N.
  int slip_face_count = 0;
  for (std::size_t place = 0; place < face_places; ++place) {
    if (slip_force[place] != 0.0) {
      ++slip_face_count;
      EXPECT_NEAR(slip_force[place], expected_force, 1e-12 * expected_force) << "face " << place;
    }
    const grid::FacePlaceIndex face{.value = static_cast<std::uint32_t>(place)};
    if (tables.face_piece_kinds[place] == grid::FacePieceKind::kNotAPiece || grid::ToAxis(face) != Axis::kX) {
      continue;
    }
    if (fixture->face_inertia->values.data()[place] > 0.0) {
      EXPECT_NEAR(net_force[place], 0.0, 1e-12 * expected_force) << "face " << place;
    }
  }
  EXPECT_EQ(slip_face_count, 2);
}

TEST(BuildRatePoints, ClosedBoxCorner_FiniteStick) {
  const std::unique_ptr<Fixture> fixture = BuildFixture(testing::ClosedBoxSettings{.n = 2, .w = 0.1});
  ASSERT_NE(fixture, nullptr);
  // The X faces on the x = 0 side are given at 0.1 m/s: the velocity array and the geometry's solid flow.
  const grid::GridTables tables = fixture->staggered_grid().tables(RunOn::kCpu);
  const std::size_t face_places = std::size_t{tables.block_count} * grid::kFacePlacesPerBlock;
  fixture->changed_face_pieces =
      pressure::BuildHeldFaceValues<pressure::FacePieceGeometry>(fixture->staggered_grid(), {});
  ASSERT_TRUE(fixture->changed_face_pieces.has_value());
  for (std::size_t place = 0; place < face_places; ++place) {
    fixture->changed_face_pieces.value().values.data()[place] = fixture->geometry.face_pieces->data()[place];
    const grid::FacePlaceIndex face{.value = static_cast<std::uint32_t>(place)};
    const bool is_given = tables.face_piece_kinds[place] != grid::FacePieceKind::kNotAPiece
        && grid::ToAxis(face) == Axis::kX && grid::ComputeFacePosition(tables, face).x < 1e-9;
    if (is_given) {
      fixture->scene->pressure_scene->arrays.velocity_before_pressure.data()[place] = 0.1;
      fixture->changed_face_pieces.value().values.data()[place].solid_volume_rate =
          0.1 * grid::ComputeFaceArea(tables, face);
    }
  }
  fixture->geometry.face_pieces = &fixture->changed_face_pieces.value().values;
  const std::optional<RatePointsSnapshot> snapshot = BuildSnapshot(*fixture);
  ASSERT_TRUE(snapshot.has_value());
  const std::vector<DeformationRatePoint> corner =
      FindPointsWithOneFace(*fixture, *snapshot, {Axis::kX, Axis::kZ}, Axis::kX, 0.0, 0.05);
  ASSERT_EQ(corner.size(), 2U);
  for (const DeformationRatePoint& point : corner) {
    // d = w / 2 = 0.05 m: 0.5 x 0.1 / 0.05 = 1 1/s.
    EXPECT_NEAR(point.rate_from_solids, 1.0, 1e-12);
    EXPECT_EQ(ReadXCoefficient(*snapshot, point), 0.0);
    EXPECT_TRUE(std::isfinite(point.point_weight));
  }
}

// The steps' view of a hand scene: the inputs of the shared steps over the scene's grid and geometry, every cell
// viscosity 1 Pa s, the face inertia of every face piece 1 kg unless a test changes it.
struct HandSteps {
  std::unique_ptr<EdgeRuleSceneData> data;
  std::vector<contact::Solid> solids;
  std::vector<double> solid_slip_length;
  std::vector<double> cell_viscosity;
  std::vector<double> face_inertia;
  EdgeShearInputs inputs{};
};

// The steps' view of `data`, with `face_inertia` pointing to the face inertia of the steps when `is_inertia_given`.
std::unique_ptr<HandSteps> BuildStepsOfData(std::unique_ptr<EdgeRuleSceneData> data, bool is_inertia_given) {
  auto steps = std::make_unique<HandSteps>();
  steps->data = std::move(data);
  const EdgeRuleScene scene = steps->data->Scene();
  const grid::GridTables tables = scene.staggered_grid.tables(RunOn::kCpu);
  for (const EdgeRuleSolid& solid : scene.solids) {
    steps->solids.push_back(solid.shape);
    steps->solid_slip_length.push_back(solid.slip_length);
  }
  const std::size_t place_count = std::size_t{tables.block_count} * grid::kCellPlacesPerBlock;
  steps->cell_viscosity.assign(place_count, 1.0);
  steps->face_inertia.assign(std::size_t{tables.block_count} * grid::kFacePlacesPerBlock, 1.0);
  steps->inputs = {
      .tables = tables,
      .geometry = pressure::ToGeometrySnapshotOnProcessor(scene.geometry),
      .cell_viscosity = steps->cell_viscosity.data(),
      .first_place = 0,
      .end_place = static_cast<std::uint32_t>(place_count),
      .face_inertia = is_inertia_given ? steps->face_inertia.data() : nullptr,
      .solids = steps->solids.data(),
      .solid_slip_length = steps->solid_slip_length.data(),
      .solid_count = static_cast<int>(steps->solids.size()),
  };
  return steps;
}

std::unique_ptr<HandSteps> BuildHandSteps(std::string_view scene_name) {
  std::unique_ptr<EdgeRuleSceneData> data = BuildNamedEdgeRuleScene(scene_name);
  if (data == nullptr) {
    ADD_FAILURE() << "scene " << scene_name << " did not build";
    return nullptr;
  }
  return BuildStepsOfData(std::move(data), false);
}

// The edge along Y at the high x, high z corner of the cell {1, 1, 4}, of the hand table.
grid::CellPlaceIndex FindTableEdgeCell(const HandSteps& steps) {
  return grid::FindCellPlace(steps.inputs.tables, grid::ToCellId(grid::SizeLevel{0}, {.x = 1, .y = 1, .z = 4}));
}

TEST(BuildRatePoints, WetQuartersTouchingOnlyThroughAClosedFace_IsNotConnected) {
  const std::unique_ptr<HandSteps> steps = BuildHandSteps("diagonal_liquid");
  ASSERT_NE(steps, nullptr);
  const grid::CellPlaceIndex cell = FindTableEdgeCell(*steps);
  const EdgeShearPoint result = BuildEdgeShearPoint(steps->inputs, cell, Axis::kX, Axis::kZ, 3);
  EXPECT_FALSE(result.is_made);
  EXPECT_EQ(result.item.error, ViscosityError::kLiquidAtEdgeNotConnected);
}

TEST(BuildRatePoints, MissingFaceWithNoReplacementPairOpenToTheEdge_MakesNoEdgePoint) {
  const std::unique_ptr<HandSteps> steps = BuildHandSteps("air_face_on_box");
  ASSERT_NE(steps, nullptr);
  const grid::CellPlaceIndex cell = FindTableEdgeCell(*steps);
  const EdgeFrame frame = FindEdgeFrame(steps->inputs, cell, Axis::kX, Axis::kZ, 3);
  ASSERT_TRUE(frame.is_edge_point);
  const EdgeDerivativeResult derivative = ComputeEdgeDerivative(steps->inputs, frame, Axis::kX);
  EXPECT_EQ(derivative.face_class[0], EdgeFaceClass::kSolved);
  EXPECT_EQ(derivative.face_class[1], EdgeFaceClass::kMissingNotRead);
  EXPECT_EQ(derivative.solid_index, -1);
  EXPECT_EQ(derivative.coefficient, 0.0);
  EXPECT_EQ(derivative.replacement_faces[0].value, grid::kNoIndex);
  EXPECT_EQ(derivative.replacement_faces[1].value, grid::kNoIndex);
  EXPECT_TRUE(ComputeHasNoFacePair(derivative));
  // The other derivative, of u_z, reads both nominal faces: it has a pair, yet the edge makes no point, not half of
  // one.
  const EdgeDerivativeResult other_derivative = ComputeEdgeDerivative(steps->inputs, frame, Axis::kZ);
  EXPECT_FALSE(ComputeHasNoFacePair(other_derivative));
  const EdgeShearPoint result = BuildEdgeShearPoint(steps->inputs, cell, Axis::kX, Axis::kZ, 3);
  EXPECT_EQ(result.item.error, ViscosityError::kNone);
  EXPECT_FALSE(result.is_made);
}

// The face place of the face of `axis` whose centre is within 1e-9 m of `centre`, or kNoIndex.
grid::FacePlaceIndex FindFaceAtPosition(const grid::GridTables& tables, Axis axis, Vec3 centre) {
  const std::uint32_t face_places = tables.block_count * static_cast<std::uint32_t>(grid::kFacePlacesPerBlock);
  for (std::uint32_t place = 0; place < face_places; ++place) {
    const grid::FacePlaceIndex face{.value = place};
    if (tables.face_piece_kinds[place] == grid::FacePieceKind::kNotAPiece || grid::ToAxis(face) != axis) {
      continue;
    }
    const Vec3 position = grid::ComputeFacePosition(tables, face);
    if (std::abs(position.x - centre.x) < 1e-9 && std::abs(position.y - centre.y) < 1e-9
        && std::abs(position.z - centre.z) < 1e-9) {
      return face;
    }
  }
  return {.value = grid::kNoIndex};
}

TEST(BuildRatePoints, TwoReplacementPairsAtTheSameSquaredOffset_TakeTheLowerFacePlaceNotTheFirstScanned) {
  // A closed grid of 6 x 6 x 6 cells of 1/8 m filled with liquid. The XY edge along Z at x = y = 2 w (x cell and
  // y cell 1 | 2), the derivative of u_y along x: the nominal pair is the Y faces of the cells {1, 2} and {2, 2},
  // and the second of them has no inertia, so a replacement pair is searched. Three candidates are read, all at
  // squared offset 1 from the nominal pair's lower cell {1, 2}:
  //   first   the cells {0, 2} and {1, 2}, scanned first (the low side of the first wet cell, shift 1);
  //   lower   the cells {1, 1} and {2, 1}, scanned after it, with the lowest face place: the Y faces run x fastest,
  //           then y, so the y cell 1 comes before the y cell 2;
  //   upper   the cells {1, 3} and {2, 3}, scanned last.
  // The rule takes the lowest face place of the lower face, not the first pair scanned (main's order).
  const HandSceneSettings settings = {
      .cell_counts = {6, 6, 6},
      .cell_width = 0.125,
      .closed_sides = {.left = true, .right = true, .front = true, .back = true, .bottom = true, .top = true},
      .solids = {},
  };
  auto built = BuildHandEdgeRuleScene(settings);
  ASSERT_TRUE(built.has_value());
  const std::unique_ptr<HandSteps> steps = BuildStepsOfData(std::move(*built), true);
  const grid::GridTables& tables = steps->inputs.tables;
  const double w = 0.125;
  // The Y face with its high cell {x_cell, y_cell, 1}: at x (x_cell + 1/2) w, y y_cell w, z 3/2 w.
  const auto find_y_face = [&](int x_cell, int y_cell) {
    return FindFaceAtPosition(tables, Axis::kY, {.x = (x_cell + 0.5) * w, .y = y_cell * w, .z = 1.5 * w});
  };
  const grid::FacePlaceIndex nominal_upper = find_y_face(2, 2);
  const grid::FacePlaceIndex first_lower = find_y_face(0, 2);
  const grid::FacePlaceIndex first_upper = find_y_face(1, 2);
  const grid::FacePlaceIndex lowest_lower = find_y_face(1, 1);
  const grid::FacePlaceIndex lowest_upper = find_y_face(2, 1);
  ASSERT_NE(nominal_upper.value, grid::kNoIndex);
  ASSERT_NE(first_lower.value, grid::kNoIndex);
  ASSERT_NE(first_upper.value, grid::kNoIndex);
  ASSERT_NE(lowest_lower.value, grid::kNoIndex);
  ASSERT_NE(lowest_upper.value, grid::kNoIndex);
  // The precondition of the test: the pair scanned first does not have the lowest face place.
  ASSERT_LT(lowest_lower.value, first_lower.value);
  steps->face_inertia[nominal_upper.value] = 0.0;
  const grid::CellPlaceIndex owner =
      grid::FindCellPlace(tables, grid::ToCellId(grid::SizeLevel{0}, {.x = 1, .y = 1, .z = 1}));
  ASSERT_NE(owner.value, grid::kNoIndex);
  const EdgeFrame frame = FindEdgeFrame(steps->inputs, owner, Axis::kX, Axis::kY, 3);
  ASSERT_TRUE(frame.is_edge_point);
  const EdgeDerivativeResult derivative = ComputeEdgeDerivative(steps->inputs, frame, Axis::kY);
  EXPECT_EQ(derivative.face_class[0], EdgeFaceClass::kSolved);
  EXPECT_EQ(derivative.face_class[1], EdgeFaceClass::kMissingNotRead);
  EXPECT_EQ(derivative.solid_index, -1);
  EXPECT_EQ(derivative.replacement_faces[0].value, lowest_lower.value);
  EXPECT_EQ(derivative.replacement_faces[1].value, lowest_upper.value);
}

TEST(BuildRatePoints, SpinningPlate_ReadsTheSolidVelocityAtQ) {
  // The channel n 4 (w = 1/4 m, both slip lengths 0) whose plate at z 1 spins, so its velocity differs from place to
  // place. The top XZ edges at x = 0, w, 2 w hold one X face, at z = 1 - w / 2: the pair's upper face is above the
  // grid, rule (a) takes the plate at d = w / 2, the coefficient on the lower face is -0.5 / d = -4 1/m, and
  // rate_from_solids adds -(-4) x v_Qx, with v_Q the plate's velocity at Q = {edge x, owner's y, 1}:
  //   v_Qx = linear x + omega_y (Q_z - origin_z) - omega_z (Q_y - origin_y).
  // The other derivative of the point reads the z faces closed by the plate, given at flow 0 (the plate moves along
  // x in the geometry), and, at an end edge, the domain box at rest with the coefficient 0.
  const ChannelSlip no_slip;
  const std::unique_ptr<Fixture> fixture = BuildChannelFixture(no_slip, false);
  ASSERT_NE(fixture, nullptr);
  contact::Solid& plate = fixture->scene->solids[2];
  ASSERT_TRUE(plate.shape == contact::SolidShape::kFlatSolid);
  plate.motion.angular_velocity = {.x = 0.5, .y = 3.0, .z = -2.0};
  const std::optional<RatePointsSnapshot> snapshot = BuildSnapshot(*fixture);
  ASSERT_TRUE(snapshot.has_value());
  const grid::GridTables tables = fixture->staggered_grid().tables(RunOn::kCpu);
  const double half = 0.5 * kChannelWidth;
  const double plate_coefficient = 0.5 / half;
  for (const double x_edge : {0.0, kChannelWidth, 2.0 * kChannelWidth}) {
    const std::vector<DeformationRatePoint> top =
        FindPointsWithOneFace(*fixture, *snapshot, {Axis::kX, Axis::kZ}, Axis::kX, x_edge, 1.0 - half);
    ASSERT_EQ(top.size(), 2U) << "x " << x_edge;
    for (const DeformationRatePoint& point : top) {
      const Vec3 owner_centre = grid::ComputeCellCenter(tables, grid::FindCellPlace(tables, point.cell));
      const Vec3 arm = {
          .x = x_edge - plate.pose_at_step_start.origin.x,
          .y = owner_centre.y - plate.pose_at_step_start.origin.y,
          .z = 1.0 - plate.pose_at_step_start.origin.z,
      };
      const double velocity_x = plate.motion.linear_velocity.x + (plate.motion.angular_velocity.y * arm.z)
          - (plate.motion.angular_velocity.z * arm.y);
      // At an x end the lower X face is closed by the domain box and given at the profile u_x = z: its coefficient is
      // stored as 0, and -4 x u_x(z = 1 - w / 2) goes to rate_from_solids instead.
      const bool is_end = x_edge != kChannelWidth;
      const double given_velocity = is_end ? 1.0 - half : 0.0;
      EXPECT_NEAR(point.rate_from_solids, plate_coefficient * (velocity_x - given_velocity), 1e-12) << "x " << x_edge;
    }
  }
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::viscosity
