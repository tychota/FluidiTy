#include "fluidity/transfer/grid_to_particles.h"

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "fluidity/base/axis.h"
#include "fluidity/base/mat3.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/find_cell_at.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/nearby_face_weights.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/transfer/face_value_types.h"
#include "fluidity/transfer/fill_face.h"
#include "fluidity/transfer/grid_at_particle.h"
#include "fluidity/transfer/on_processor_views.h"
#include "fluidity/transfer/testing/transfer_scenes.h"
#include "fluidity/transfer/transfer_arrays.h"
#include "fluidity/transfer/transfer_error.h"

namespace fluidity::transfer {
namespace {

constexpr contact::PlateSide kAgainstPlate = {.plate_id = kPlateId, .side = contact::SolidSide::kAgainstNormal};
constexpr double kCellWidth = 0.1;  // m. The width of the cells the particles of every case are in.

// The four situations the value tests run in.
struct FieldCase {
  std::string name;
  std::expected<grid::TestGrid, grid::GridFailure> (*build_grid)(RunOn run_on);
  Vec3 position;  // m, world.
  bool has_plate;  // A plate at x = 0.6 m; the particle is on its side against the normal.
};

// The size-step case stands at x = 0.84 m, not 0.85 m: from x = 0.85 m the plane x = 1.0 m is exactly 1.5 widths away,
// a face of weight 0 (as in the face-sum tests).
std::vector<FieldCase> BuildFieldCases() {
  return {
      FieldCase{
          .name = "UniformInterior",
          .build_grid = BuildUniformGrid,
          .position = {.x = 0.534, .y = 0.571, .z = 0.547},
          .has_plate = false,
      },
      FieldCase{
          .name = "SizeStep",
          .build_grid = BuildSizeStepGrid,
          .position = {.x = 0.84, .y = 0.437, .z = 0.321},
          .has_plate = false,
      },
      FieldCase{
          .name = "DomainSide",
          .build_grid = BuildUniformGrid,
          .position = {.x = 0.04, .y = 0.551, .z = 0.563},
          .has_plate = false,
      },
      FieldCase{
          .name = "PlateWithFill",
          .build_grid = BuildUniformGrid,
          .position = {.x = 0.57, .y = 0.543, .z = 0.557},
          .has_plate = true,
      },
  };
}

// The change B of the field a + B x before the forces, and the field's value a at the origin: B's matrix line for
// `axis` is kFieldChange[axis].
constexpr std::array<Vec3, 3> kFieldChange = {
    Vec3{.x = 0.5, .y = -0.25, .z = 0.125},
    Vec3{.x = -0.375, .y = 0.5, .z = 0.25},
    Vec3{.x = 0.125, .y = 0.25, .z = -0.5},
};
constexpr Vec3 kFieldAtOrigin = {.x = 0.3, .y = -0.2, .z = 0.1};

// The field a' + B' x after the pressure solve in the cases of two different fields; it shares no entry with the first.
constexpr std::array<Vec3, 3> kFieldChangeAfterPressure = {
    Vec3{.x = 0.25, .y = 0.125, .z = -0.5},
    Vec3{.x = 0.625, .y = -0.25, .z = 0.125},
    Vec3{.x = -0.25, .y = 0.375, .z = 0.5},
};
constexpr Vec3 kFieldAtOriginAfterPressure = {.x = 0.45, .y = 0.15, .z = -0.35};

// One value of the field `at_origin` + `change` x for the velocity axis `axis` at `position`.
// NOLINTNEXTLINE(bugprone-easily-swappable-parameters): the origin value comes first, as in a + B x.
double ComputeLinearFieldValue(const std::array<Vec3, 3>& change, Vec3 at_origin, Vec3 position, Axis axis) {
  const auto axis_number = static_cast<std::size_t>(axis);
  const std::array<double, 3> constants = {at_origin.x, at_origin.y, at_origin.z};
  return constants[axis_number] + math::Dot(change[axis_number], position);
}

double ComputeLinearField(Vec3 position, Axis axis) {
  return ComputeLinearFieldValue(kFieldChange, kFieldAtOrigin, position, axis);
}

Vec3 ComputeLinearFieldVector(Vec3 position) {
  return {
      .x = ComputeLinearField(position, Axis::kX),
      .y = ComputeLinearField(position, Axis::kY),
      .z = ComputeLinearField(position, Axis::kZ),
  };
}

double ComputeLinearFieldAfterPressure(Vec3 position, Axis axis) {
  return ComputeLinearFieldValue(kFieldChangeAfterPressure, kFieldAtOriginAfterPressure, position, axis);
}

Vec3 ComputeLinearFieldVectorAfterPressure(Vec3 position) {
  return {
      .x = ComputeLinearFieldAfterPressure(position, Axis::kX),
      .y = ComputeLinearFieldAfterPressure(position, Axis::kY),
      .z = ComputeLinearFieldAfterPressure(position, Axis::kZ),
  };
}

// The field u_x = x^2, zero on the other axes.
double ComputeSquareField(Vec3 position, Axis axis) {
  return axis == Axis::kX ? position.x * position.x : 0.0;
}

// Builds the scene of `field_case` with one particle at its position with velocity `velocity`, and the grid velocities
// `field_before_forces` and `field_after_pressure`.
std::optional<FieldScene> BuildCaseScene(
    const FieldCase& field_case,
    Vec3 velocity,
    const std::function<double(Vec3 face_position, Axis axis)>& field_before_forces,
    const std::function<double(Vec3 face_position, Axis axis)>& field_after_pressure
) {
  auto test_grid = field_case.build_grid(RunOn::kCpu);
  if (!test_grid.has_value()) {
    return std::nullopt;
  }
  ParticleSpec spec;
  spec.position = field_case.position;
  spec.velocity = velocity;
  spec.mass = 1e-3;
  if (field_case.has_plate) {
    spec.plate_side = kAgainstPlate;
  }
  const std::array<ParticleSpec, 1> specs = {spec};
  const std::array<contact::Solid, 1> plate = {PlateAtX(0.6)};
  std::span<const contact::Solid> solids;
  if (field_case.has_plate) {
    solids = plate;
  }
  auto scene = BuildFieldScene(
      *std::move(test_grid),
      specs,
      SceneMaterialKind::kLiquidWithPlateSide,
      solids,
      field_before_forces,
      field_after_pressure
  );
  if (!scene.has_value()) {
    return std::nullopt;
  }
  return std::move(*scene);
}

// The same field before the forces and after pressure.
std::optional<FieldScene> BuildCaseScene(
    const FieldCase& field_case,
    Vec3 velocity,
    const std::function<double(Vec3 face_position, Axis axis)>& field
) {
  return BuildCaseScene(field_case, velocity, field, field);
}

// Runs the stage over the one cell block that holds `position`.
std::expected<GridToParticlesResult, TransferFailure> ApplyStageToBlockOf(FieldScene& scene, Vec3 position) {
  const grid::GridTables tables = scene.test_grid->grid.tables(RunOn::kCpu);
  const grid::CellPlaceIndex cell = grid::FindCellAt(tables, position);
  return ApplyGridToParticlesToScene(scene, {.first_block = grid::ToCellBlockIndex(cell).value, .block_count = 1});
}

// The record of the only particle of a scene.
GridAtParticle ReadOnlyParticle(const FieldScene& scene) {
  return scene.grid_at_particles[0].data()[0];
}

// The value one entry of the scene's after-pressure snapshot gives a particle on `side`: the face's own velocity for a
// source face of the side, else the entry of `filled`.
double ReadAfterPressureValue(const FieldScene& scene, std::uint32_t place, contact::PlateSide side) {
  const GridSnapshotOnProcessor arrays = ToGridSnapshotOnProcessor(scene.scene_arrays.after_pressure);
  if (ComputeIsSourceOnSide(arrays, nullptr, side, place)) {
    return arrays.velocity[place];
  }
  for (const FilledVelocity& entry : arrays.filled[place].at_side) {
    if (entry.side == side) {
      return entry.velocity;
    }
  }
  ADD_FAILURE() << "no entry for the side at face " << place;
  return 0.0;
}

// The weighted mean of the after-pressure x velocities of all the nearby faces of `position`, as a function of the
// position: the interpolant whose derivative is the exact change. Built only from the grid's weights and the snapshot.
double ComputeInterpolant(const FieldScene& scene, Vec3 position, contact::PlateSide side) {
  const grid::GridTables tables = scene.test_grid->grid.tables(RunOn::kCpu);
  grid::GridError grid_error = grid::GridError::kNone;
  const grid::NearbyFaceList list =
      grid::FindNearbyFaces(tables, position, Axis::kX, grid::CellBlockIndex{.value = grid::kNoIndex}, &grid_error);
  EXPECT_EQ(grid_error, grid::GridError::kNone);
  const grid::NearbyFaceWeights weights =
      grid::ComputeNearbyFaceWeights(tables, list, position, grid::ToMaskOfAll(list));
  double mean = 0.0;
  for (int face_number = 0; face_number < list.count; ++face_number) {
    const grid::FaceWeight face_weight = grid::ComputeFaceWeight(tables, weights, face_number);
    if (face_weight.weight > 0.0) {
      mean += face_weight.weight * ReadAfterPressureValue(scene, list.faces[face_number].value, side);
    }
  }
  return mean;
}

TEST(GridAtParticle, Size_Is200Bytes) {
  EXPECT_EQ(sizeof(GridAtParticle), 200U);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
void CheckLinearFieldComesBack(const FieldCase& field_case, FieldScene& scene) {
  {
    SCOPED_TRACE(field_case.name);
    const Vec3 expected_velocity = ComputeLinearFieldVector(field_case.position);
    const std::expected<GridToParticlesResult, TransferFailure> result =
        ApplyStageToBlockOf(scene, field_case.position);
    ASSERT_TRUE(result.has_value());
    EXPECT_EQ(result->particle_count_by_reason[static_cast<std::size_t>(GridOnlyReason::kNone)], 1U);

    const GridAtParticle record = ReadOnlyParticle(scene);
    ASSERT_EQ(record.grid_only_reason, GridOnlyReason::kNone);
    EXPECT_TRUE(record.carries_fitted_change);
    constexpr double kLargestSpeed = 1.0;  // m/s. The field stays within 1 m/s on these grids.
    EXPECT_NEAR(record.grid_velocity_at_particle.x, expected_velocity.x, 1e-12 * kLargestSpeed);
    EXPECT_NEAR(record.grid_velocity_at_particle.y, expected_velocity.y, 1e-12 * kLargestSpeed);
    EXPECT_NEAR(record.grid_velocity_at_particle.z, expected_velocity.z, 1e-12 * kLargestSpeed);
    EXPECT_NEAR(record.own_motion.x, 0.0, 1e-12 * kLargestSpeed);
    EXPECT_NEAR(record.own_motion.y, 0.0, 1e-12 * kLargestSpeed);
    EXPECT_NEAR(record.own_motion.z, 0.0, 1e-12 * kLargestSpeed);
    const double fit_tolerance = 1e-10 * kLargestSpeed / kCellWidth;
    const Mat3& fitted = record.fitted_velocity_change;
    EXPECT_NEAR(fitted.xx, kFieldChange[0].x, fit_tolerance);
    EXPECT_NEAR(fitted.xy, kFieldChange[0].y, fit_tolerance);
    EXPECT_NEAR(fitted.xz, kFieldChange[0].z, fit_tolerance);
    EXPECT_NEAR(fitted.yx, kFieldChange[1].x, fit_tolerance);
    EXPECT_NEAR(fitted.yy, kFieldChange[1].y, fit_tolerance);
    EXPECT_NEAR(fitted.yz, kFieldChange[1].z, fit_tolerance);
    EXPECT_NEAR(fitted.zx, kFieldChange[2].x, fit_tolerance);
    EXPECT_NEAR(fitted.zy, kFieldChange[2].y, fit_tolerance);
    EXPECT_NEAR(fitted.zz, kFieldChange[2].z, fit_tolerance);
  }
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
void CheckExactChangeIsDerivative(const FieldCase& field_case, FieldScene& scene) {
  {
    SCOPED_TRACE(field_case.name);
    ASSERT_TRUE(ApplyStageToBlockOf(scene, field_case.position).has_value());
    const GridAtParticle record = ReadOnlyParticle(scene);

    // The central difference of the interpolant without the mean-offset term, step 1e-6 cell widths.
    const contact::PlateSide side = field_case.has_plate ? kAgainstPlate : contact::PlateSide{};
    const double step = 1e-6 * kCellWidth;
    const std::array<Vec3, 3> directions = {
        Vec3{.x = step, .y = 0.0, .z = 0.0},
        Vec3{.x = 0.0, .y = step, .z = 0.0},
        Vec3{.x = 0.0, .y = 0.0, .z = step},
    };
    std::array<double, 3> difference{};
    for (std::size_t axis = 0; axis < 3; ++axis) {
      const double above = ComputeInterpolant(scene, field_case.position + directions[axis], side);
      const double below = ComputeInterpolant(scene, field_case.position - directions[axis], side);
      difference[axis] = (above - below) / (2.0 * step);
    }
    constexpr double kLargestSpeed = 1.0;  // m/s. u_x = x^2 stays within 1 m/s for x up to 1 m.
    const double tolerance = 1e-6 * kLargestSpeed / kCellWidth;
    EXPECT_NEAR(record.exact_velocity_change.xx, difference[0], tolerance);
    EXPECT_NEAR(record.exact_velocity_change.xy, difference[1], tolerance);
    EXPECT_NEAR(record.exact_velocity_change.xz, difference[2], tolerance);
    // The other two axes hold 0 everywhere.
    EXPECT_EQ(record.exact_velocity_change.yx, 0.0);
    EXPECT_EQ(record.exact_velocity_change.zz, 0.0);
    // The fitted change is a different matrix: for this field it misses the derivative by the odd moment of the
    // weights. With a plate the particle reads filled values, which carry a linear extrapolation and not x^2, so the
    // odd moment the difference relies on is not there; only the other cases differ.
    if (!field_case.has_plate) {
      EXPECT_GT(std::abs(record.fitted_velocity_change.xx - record.exact_velocity_change.xx), 1e-4);
    }
  }
}

// The scene of `field_case` with the field a + B x in both snapshots and the particle velocity the field gives.
std::optional<FieldScene> BuildLinearFieldScene(const FieldCase& field_case) {
  return BuildCaseScene(field_case, ComputeLinearFieldVector(field_case.position), ComputeLinearField);
}

// The scene of `field_case` with the field u_x = x^2 in both snapshots and the particle velocity the field gives.
std::optional<FieldScene> BuildSquareFieldScene(const FieldCase& field_case) {
  const Vec3 velocity = {.x = ComputeSquareField(field_case.position, Axis::kX), .y = 0.0, .z = 0.0};
  return BuildCaseScene(field_case, velocity, ComputeSquareField);
}

// Runs the stage on the square-field scene of `field_case` and returns the record of the one particle.
std::optional<GridAtParticle> BuildSquareFieldGridAtParticle(const FieldCase& field_case) {
  auto scene = BuildSquareFieldScene(field_case);
  if (!scene.has_value() || !ApplyStageToBlockOf(*scene, field_case.position).has_value()) {
    return std::nullopt;
  }
  return ReadOnlyParticle(*scene);
}

// The snapshots hold different linear fields, a + B x before the forces and a' + B' x after pressure, and the particle
// has the velocity a + B x_p + d: the grid velocity at the particle is a' + B' x_p, the fitted change B', and the own
// motion d. A stage that reads the fit or the exact change in the snapshot before the forces, or corrects one
// snapshot with the fit of the other, gives another matrix or another own motion.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
void CheckTwoFieldsKeepApart(const FieldCase& field_case, bool is_exact_change_the_matrix) {
  {
    SCOPED_TRACE(field_case.name);
    constexpr Vec3 kOwnMotion = {.x = 0.02, .y = -0.03, .z = 0.04};  // m/s.
    const Vec3 velocity_before_forces = ComputeLinearFieldVector(field_case.position);
    const Vec3 velocity = velocity_before_forces + kOwnMotion;
    auto scene = BuildCaseScene(field_case, velocity, ComputeLinearField, ComputeLinearFieldAfterPressure);
    ASSERT_TRUE(scene.has_value());
    ASSERT_TRUE(ApplyStageToBlockOf(*scene, field_case.position).has_value());
    const GridAtParticle record = ReadOnlyParticle(*scene);
    ASSERT_EQ(record.grid_only_reason, GridOnlyReason::kNone);

    constexpr double kLargestSpeed = 2.0;  // m/s. Both fields stay within 2 m/s on these grids.
    const Vec3 expected_grid_velocity = ComputeLinearFieldVectorAfterPressure(field_case.position);
    EXPECT_NEAR(record.grid_velocity_at_particle.x, expected_grid_velocity.x, 1e-12 * kLargestSpeed);
    EXPECT_NEAR(record.grid_velocity_at_particle.y, expected_grid_velocity.y, 1e-12 * kLargestSpeed);
    EXPECT_NEAR(record.grid_velocity_at_particle.z, expected_grid_velocity.z, 1e-12 * kLargestSpeed);
    EXPECT_NEAR(record.own_motion.x, kOwnMotion.x, 1e-12 * kLargestSpeed);
    EXPECT_NEAR(record.own_motion.y, kOwnMotion.y, 1e-12 * kLargestSpeed);
    EXPECT_NEAR(record.own_motion.z, kOwnMotion.z, 1e-12 * kLargestSpeed);

    const double fit_tolerance = 1e-10 * kLargestSpeed / kCellWidth;
    const Mat3& fitted = record.fitted_velocity_change;
    EXPECT_NEAR(fitted.xx, kFieldChangeAfterPressure[0].x, fit_tolerance);
    EXPECT_NEAR(fitted.xy, kFieldChangeAfterPressure[0].y, fit_tolerance);
    EXPECT_NEAR(fitted.xz, kFieldChangeAfterPressure[0].z, fit_tolerance);
    EXPECT_NEAR(fitted.yx, kFieldChangeAfterPressure[1].x, fit_tolerance);
    EXPECT_NEAR(fitted.yy, kFieldChangeAfterPressure[1].y, fit_tolerance);
    EXPECT_NEAR(fitted.yz, kFieldChangeAfterPressure[1].z, fit_tolerance);
    EXPECT_NEAR(fitted.zx, kFieldChangeAfterPressure[2].x, fit_tolerance);
    EXPECT_NEAR(fitted.zy, kFieldChangeAfterPressure[2].y, fit_tolerance);
    EXPECT_NEAR(fitted.zz, kFieldChangeAfterPressure[2].z, fit_tolerance);
    if (is_exact_change_the_matrix) {
      // In a complete neighbourhood the interpolant of a linear field is that field, so the exact change is B'.
      const Mat3& exact = record.exact_velocity_change;
      EXPECT_NEAR(exact.xx, kFieldChangeAfterPressure[0].x, fit_tolerance);
      EXPECT_NEAR(exact.xy, kFieldChangeAfterPressure[0].y, fit_tolerance);
      EXPECT_NEAR(exact.xz, kFieldChangeAfterPressure[0].z, fit_tolerance);
      EXPECT_NEAR(exact.yx, kFieldChangeAfterPressure[1].x, fit_tolerance);
      EXPECT_NEAR(exact.yy, kFieldChangeAfterPressure[1].y, fit_tolerance);
      EXPECT_NEAR(exact.yz, kFieldChangeAfterPressure[1].z, fit_tolerance);
      EXPECT_NEAR(exact.zx, kFieldChangeAfterPressure[2].x, fit_tolerance);
      EXPECT_NEAR(exact.zy, kFieldChangeAfterPressure[2].y, fit_tolerance);
      EXPECT_NEAR(exact.zz, kFieldChangeAfterPressure[2].z, fit_tolerance);
    }
  }
}

TEST(GridToParticles, LinearFieldUniformInterior_ComesBackExactly) {
  const FieldCase field_case = BuildFieldCases()[0];
  auto scene = BuildLinearFieldScene(field_case);
  ASSERT_TRUE(scene.has_value());
  CheckLinearFieldComesBack(field_case, *scene);
}

TEST(GridToParticles, LinearFieldSizeStep_ComesBackExactly) {
  const FieldCase field_case = BuildFieldCases()[1];
  auto scene = BuildLinearFieldScene(field_case);
  ASSERT_TRUE(scene.has_value());
  CheckLinearFieldComesBack(field_case, *scene);
}

TEST(GridToParticles, LinearFieldDomainSide_ComesBackExactly) {
  const FieldCase field_case = BuildFieldCases()[2];
  auto scene = BuildLinearFieldScene(field_case);
  ASSERT_TRUE(scene.has_value());
  CheckLinearFieldComesBack(field_case, *scene);
}

TEST(GridToParticles, LinearFieldPlateWithFill_ComesBackExactly) {
  const FieldCase field_case = BuildFieldCases()[3];
  auto scene = BuildLinearFieldScene(field_case);
  ASSERT_TRUE(scene.has_value());
  CheckLinearFieldComesBack(field_case, *scene);
}

TEST(GridToParticles, ExactChangeUniformInterior_IsDerivativeOfInterpolant) {
  const FieldCase field_case = BuildFieldCases()[0];
  auto scene = BuildSquareFieldScene(field_case);
  ASSERT_TRUE(scene.has_value());
  CheckExactChangeIsDerivative(field_case, *scene);
}

TEST(GridToParticles, ExactChangeSizeStep_IsDerivativeOfInterpolant) {
  const FieldCase field_case = BuildFieldCases()[1];
  auto scene = BuildSquareFieldScene(field_case);
  ASSERT_TRUE(scene.has_value());
  CheckExactChangeIsDerivative(field_case, *scene);
}

TEST(GridToParticles, ExactChangeDomainSide_IsDerivativeOfInterpolant) {
  const FieldCase field_case = BuildFieldCases()[2];
  auto scene = BuildSquareFieldScene(field_case);
  ASSERT_TRUE(scene.has_value());
  CheckExactChangeIsDerivative(field_case, *scene);
}

TEST(GridToParticles, ExactChangePlateWithFill_IsDerivativeOfInterpolant) {
  const FieldCase field_case = BuildFieldCases()[3];
  auto scene = BuildSquareFieldScene(field_case);
  ASSERT_TRUE(scene.has_value());
  CheckExactChangeIsDerivative(field_case, *scene);
}

TEST(GridToParticles, TwoFieldsUniformInterior_AfterPressureFieldGivesEveryResult) {
  CheckTwoFieldsKeepApart(BuildFieldCases()[0], true);
}

TEST(GridToParticles, TwoFieldsSizeStep_AfterPressureFieldGivesEveryResult) {
  CheckTwoFieldsKeepApart(BuildFieldCases()[1], false);
}

// By hand, for u_x = x^2 on faces 0.1 m apart, in the complete interior at x_p = 0.534: the quadratic weights give
// the interpolant x^2 + h^2/4, whose derivative is 2 x_p = 1.068 1/s; the weights of the Y and Z faces add to 1 at
// every y and z, so the changes along Y and Z are 0.
TEST(GridToParticles, ExactChangeUniformInterior_IsTwiceThePosition) {
  const std::optional<GridAtParticle> record = BuildSquareFieldGridAtParticle(BuildFieldCases()[0]);
  ASSERT_TRUE(record.has_value());
  EXPECT_NEAR(record->exact_velocity_change.xx, 1.068, 1e-9);
  EXPECT_NEAR(record->exact_velocity_change.xy, 0.0, 1e-9);
  EXPECT_NEAR(record->exact_velocity_change.xz, 0.0, 1e-9);
}

// By hand, at x_p = 0.04 against the domain side: the faces x = 0 (weight 0.59, slope -8 1/m) and x = 0.1 (weight
// 0.405, slope 9 1/m) are there, x = -0.1 is not. The interpolant is f = 0.01 N1 / (N0 + N1), as the face x = 0 holds 0
// and the face x = 0.1 holds 0.01 m^2/s^2, so f' = 0.01 (9 x 0.995 - 0.405 x 1) / 0.995^2 = 0.0863615 1/s, not
// 2 x_p = 0.08 1/s.
TEST(GridToParticles, ExactChangeDomainSide_IsQuotientRuleDerivative) {
  const std::optional<GridAtParticle> record = BuildSquareFieldGridAtParticle(BuildFieldCases()[2]);
  ASSERT_TRUE(record.has_value());
  const double expected_change = 0.01 * (9.0 * 0.995 - 0.405) / (0.995 * 0.995);
  EXPECT_NEAR(expected_change, 0.0863615, 1e-7);
  EXPECT_NEAR(record->exact_velocity_change.xx, expected_change, 1e-9);
  EXPECT_NEAR(record->exact_velocity_change.xy, 0.0, 1e-9);
  EXPECT_NEAR(record->exact_velocity_change.xz, 0.0, 1e-9);
}

constexpr double kLargeConstant = 1073741824.0;  // m/s. 2^30: with steps of 0.25 every face value is exact.

// u_x = 2^30 + 0.25 k_x - 0.125 k_y + 0.0625 k_z, where k is the face position in cell widths rounded to a whole
// number, so every value is a double with no rounding error. The field is linear: the change of u_x is
// {2.5, -1.25, 0.625} 1/s and u_y and u_z are 0. The moments of values this large lose their digits unless the values
// are centred first.
double ComputeFieldOnTheIntegerStep(Vec3 face_position, Axis axis) {
  if (axis != Axis::kX) {
    return 0.0;
  }
  const double steps_x = std::round(face_position.x / kCellWidth);
  const double steps_y = std::round(face_position.y / kCellWidth);
  const double steps_z = std::round(face_position.z / kCellWidth);
  return kLargeConstant + (0.25 * steps_x) - (0.125 * steps_y) + (0.0625 * steps_z);
}

// The fit takes the values minus their weighted mean (A114). Uncentred, the moment of values near 2^30 is a sum of
// terms of about 1e3 whose exact sum is 0, and its rounding of about 1e-12 is divided by the spread h^2/4: the change
// is wrong by about 1e-9 1/s. Centred, the terms are about 1e-4 and the change is right to 1e-12 1/s.
TEST(GridToParticles, LargeConstantInTheField_FittedChangeStillExact) {
  const FieldCase field_case = BuildFieldCases()[0];
  auto scene = BuildCaseScene(field_case, {.x = 0.0, .y = 0.0, .z = 0.0}, ComputeFieldOnTheIntegerStep);
  ASSERT_TRUE(scene.has_value());
  ASSERT_TRUE(ApplyStageToBlockOf(*scene, field_case.position).has_value());
  const GridAtParticle record = ReadOnlyParticle(*scene);
  ASSERT_EQ(record.grid_only_reason, GridOnlyReason::kNone);
  constexpr double kChangeTolerance = 1e-12;  // 1/s.
  EXPECT_NEAR(record.fitted_velocity_change.xx, 2.5, kChangeTolerance);
  EXPECT_NEAR(record.fitted_velocity_change.xy, -1.25, kChangeTolerance);
  EXPECT_NEAR(record.fitted_velocity_change.xz, 0.625, kChangeTolerance);
}

TEST(ComputeGridAtParticle, PositionOutsideGrid_IsInternalFault) {
  const FieldCase field_case = BuildFieldCases()[0];
  auto scene = BuildCaseScene(field_case, ComputeLinearFieldVector(field_case.position), ComputeLinearField);
  ASSERT_TRUE(scene.has_value());
  const grid::GridTables tables = scene->test_grid->grid.tables(RunOn::kCpu);
  const GridSnapshotOnProcessor before_arrays = ToGridSnapshotOnProcessor(scene->scene_arrays.before_forces);
  const GridSnapshotOnProcessor after_arrays = ToGridSnapshotOnProcessor(scene->scene_arrays.after_pressure);
  TransferError error = TransferError::kNone;
  const contact::PlateSide no_plate = {};
  const Vec3 no_velocity = {.x = 0.0, .y = 0.0, .z = 0.0};
  const Vec3 outside = {.x = 5.0, .y = 5.0, .z = 5.0};
  static_cast<void>(ComputeGridAtParticle(
      tables,
      before_arrays,
      after_arrays,
      nullptr,
      outside,
      no_plate,
      no_velocity,
      particles::kHasOwnMotion,
      &error
  ));
  EXPECT_EQ(error, TransferError::kInternalFault);
}

TEST(GridToParticles, MaskOfNoMaterial_IsBadInput) {
  const FieldCase field_case = BuildFieldCases()[0];
  auto scene = BuildCaseScene(field_case, ComputeLinearFieldVector(field_case.position), ComputeLinearField);
  ASSERT_TRUE(scene.has_value());
  scene->material_is_counted = {0};
  const std::expected<GridToParticlesResult, TransferFailure> result = ApplyStageToBlockOf(*scene, field_case.position);
  ASSERT_FALSE(result.has_value());
  EXPECT_EQ(result.error().error, TransferError::kBadInput);
}

}  // namespace
}  // namespace fluidity::transfer
