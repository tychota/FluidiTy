#include "fluidity/transfer/grid_to_particles.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "fluidity/base/axis.h"
#include "fluidity/base/buffer.h"
#include "fluidity/base/mat3.h"
#include "fluidity/base/memory_count.h"
#include "fluidity/base/run_memory.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/find_cell_at.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/nearby_face_weights.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particles_error.h"
#include "fluidity/particles/particles_try.h"
#include "fluidity/transfer/face_value_types.h"
#include "fluidity/transfer/fill_face.h"
#include "fluidity/transfer/grid_at_particle.h"
#include "fluidity/transfer/grid_snapshot.h"
#include "fluidity/transfer/material_set.h"
#include "fluidity/transfer/on_processor_views.h"
#include "fluidity/transfer/solids_at_faces.h"
#include "fluidity/transfer/testing/transfer_scenes.h"
#include "fluidity/transfer/transfer_arrays.h"
#include "fluidity/transfer/transfer_error.h"

namespace fluidity::transfer {
namespace {

constexpr contact::PlateSide kNoPlateSide = {};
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
// and the face x = 0.1 holds 0.01 m/s, so f' = 0.01 (9 x 0.995 - 0.405 x 1) / 0.995^2 = 0.0863615 1/s, not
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

// m/s. 2^30: the field steps by multiples of 0.0625, so every face value is exact.
constexpr double kLargeConstant = 1073741824.0;

// u_x = 2^30 + 0.25 k_x - 0.125 k_y + 0.0625 k_z. A face of the X axis lies at a whole number of cell widths along X,
// so k_x is that number; along Y and Z it lies half a cell width above a cell place, so k_y and k_z are the index of
// the cell place below (the floor). Every value is a double with no rounding error. The field is linear: the change
// of u_x is {2.5, -1.25, 0.625} 1/s and u_y and u_z are 0. The moments of values this large lose their digits unless
// the values are centred first.
double ComputeFieldOnTheIntegerStep(Vec3 face_position, Axis axis) {
  if (axis != Axis::kX) {
    return 0.0;
  }
  const double steps_x = std::round(face_position.x / kCellWidth);
  const double steps_y = std::floor(face_position.y / kCellWidth);
  const double steps_z = std::floor(face_position.z / kCellWidth);
  return kLargeConstant + (0.25 * steps_x) - (0.125 * steps_y) + (0.0625 * steps_z);
}

// The fit takes the values minus their weighted mean (A114). Uncentred, the moment of values near 2^30 is a sum of
// terms up to about 1e7 whose exact sum is near 0, and its rounding of about 1e-9 divided by the spread h^2/4 makes
// the change wrong by about 1e-6 1/s. Centred, the terms are about 1e-3 and the change is right to 1e-12 1/s.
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
      scene->face_values.grid_from_particles.sides_reaching.data(),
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

constexpr int kFacePlaces = grid::kFacePlacesPerBlock;
constexpr int kCellPlaces = grid::kCellPlacesPerBlock;
using FaceVelocityFunction = std::function<double(Vec3 face_position, Axis axis)>;

template <typename Value>
std::vector<Value> ReadAllFaces(const grid::FaceValues<Value>& values) {
  std::vector<Value> everything(std::size_t{values.block_count()} * kFacePlaces);
  const std::expected<void, grid::GridFailure> read = grid::ReadValues(values, everything);
  EXPECT_TRUE(read.has_value());
  return everything;
}

template <typename Value>
void WriteAllFaces(const std::vector<Value>& everything, grid::FaceValues<Value>& values) {
  const std::expected<void, grid::GridFailure> written = grid::WriteValues<Value, kFacePlaces>(everything, &values);
  EXPECT_TRUE(written.has_value());
}

bool ComputeIsFacePiece(const grid::GridTables& tables, std::size_t place) {
  return tables.face_piece_kinds[place] != grid::FacePieceKind::kNotAPiece;
}

// The places of the face pieces whose centres are less than 0.16 m from `position` on every axis: a particle reads
// faces up to 0.15 m away, so these are its faces, and no face of a particle that is at least 0.32 m away on one axis.
std::vector<std::uint32_t> FindFacePlacesNear(const grid::GridTables& tables, Vec3 position) {
  constexpr double kRegion = 0.16;  // m.
  std::vector<std::uint32_t> places;
  const std::size_t place_count = std::size_t{tables.block_count} * kFacePlaces;
  for (std::size_t place = 0; place < place_count; ++place) {
    if (!ComputeIsFacePiece(tables, place)) {
      continue;
    }
    const Vec3 centre = grid::ComputeFacePosition(tables, {.value = static_cast<std::uint32_t>(place)});
    const bool is_near = std::abs(centre.x - position.x) < kRegion && std::abs(centre.y - position.y) < kRegion
        && std::abs(centre.z - position.z) < kRegion;
    if (is_near) {
      places.push_back(static_cast<std::uint32_t>(place));
    }
  }
  return places;
}

// A face a particle reads on one axis, with its weight.
struct WeightedFace {
  std::uint32_t place;
  double weight;
};

// The faces of `axis` with positive weight at `position`, in the grid's list order (ascending place).
std::vector<WeightedFace> FindPositiveWeightFaces(const grid::GridTables& tables, Vec3 position, Axis axis) {
  grid::GridError grid_error = grid::GridError::kNone;
  const grid::NearbyFaceList list =
      grid::FindNearbyFaces(tables, position, axis, grid::CellBlockIndex{.value = grid::kNoIndex}, &grid_error);
  EXPECT_EQ(grid_error, grid::GridError::kNone);
  const grid::NearbyFaceWeights weights =
      grid::ComputeNearbyFaceWeights(tables, list, position, grid::ToMaskOfAll(list));
  std::vector<WeightedFace> faces;
  for (int face_number = 0; face_number < list.count; ++face_number) {
    const grid::FaceWeight face_weight = grid::ComputeFaceWeight(tables, weights, face_number);
    if (face_weight.weight > 0.0) {
      faces.push_back({.place = list.faces[face_number].value, .weight = face_weight.weight});
    }
  }
  return faces;
}

// The place of the face of `axis` with the largest weight at `position`.
std::uint32_t FindHeaviestFace(const grid::GridTables& tables, Vec3 position, Axis axis) {
  const std::vector<WeightedFace> faces = FindPositiveWeightFaces(tables, position, axis);
  EXPECT_FALSE(faces.empty());
  const auto heaviest = std::ranges::max_element(faces, {}, &WeightedFace::weight);
  return heaviest == faces.end() ? 0U : heaviest->place;
}

// What every particle of the reason tests has beyond the grid velocity before the forces, in m/s.
constexpr Vec3 kReasonOwnMotion = {.x = 0.02, .y = -0.03, .z = 0.04};
constexpr std::uint8_t kFlagsWithoutOwnMotion = particles::kCarriesFittedChange;
constexpr std::uint8_t kFlagsWithOwnMotion = particles::kCarriesFittedChange | particles::kHasOwnMotion;

// Lattice points for the particles of one scene: two points differ by at least 0.336 m on one axis, so the faces of two
// particles never overlap (FindFacePlacesNear). None is at 1.5 widths from a face plane.
constexpr std::array<double, 3> kLatticeX = {0.234, 0.571, 0.917};
constexpr std::array<double, 3> kLatticeY = {0.246, 0.583, 0.921};
constexpr std::array<double, 3> kLatticeZ = {0.238, 0.574, 0.913};

Vec3 ComputeLatticePosition(std::size_t point) {
  return {.x = kLatticeX[point % 3], .y = kLatticeY[(point / 3) % 3], .z = kLatticeZ[point / 9]};
}

// A particle of material 0 at `position` that moves `kReasonOwnMotion` faster than the field before the forces.
ParticleSpec BuildReasonSpec(Vec3 position, std::uint8_t flags, contact::PlateSide plate_side) {
  ParticleSpec spec;
  spec.position = position;
  spec.velocity = ComputeLinearFieldVector(position) + kReasonOwnMotion;
  spec.mass = 1e-3;
  spec.plate_side = plate_side;
  spec.flags = flags;
  return spec;
}

// Builds a scene of material 0 on `test_grid` with the same field before the forces and after pressure.
std::optional<FieldScene> BuildSpecsScene(
    std::expected<grid::TestGrid, grid::GridFailure> test_grid,
    std::span<const ParticleSpec> specs,
    std::span<const contact::Solid> solids,
    const FaceVelocityFunction& field_before_forces,
    const FaceVelocityFunction& field_after_pressure
) {
  if (!test_grid.has_value()) {
    return std::nullopt;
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

// The record of each particle of material 0 after the stage, by id: entry `id - 1`.
std::vector<GridAtParticle> ReadGridAtParticlesById(const FieldScene& scene, std::size_t particle_count) {
  std::vector<GridAtParticle> records(particle_count);
  const std::expected<particles::ParticleFields, particles::ParticlesFailure> fields =
      particles::BuildFieldsToRead(scene.scene_particles.particles_try, 0, scene.test_grid->grid.all_blocks());
  EXPECT_TRUE(fields.has_value());
  if (!fields.has_value()) {
    return records;
  }
  const GridAtParticle* const written = scene.grid_at_particles[0].data();
  const std::uint64_t range_end = fields->group_begin[fields->cell_blocks.block_count];
  for (std::uint64_t particle = fields->group_begin[0]; particle < range_end; ++particle) {
    const std::uint64_t id = fields->id[particle];
    EXPECT_TRUE(id >= 1 && id <= particle_count);
    if (id >= 1 && id <= particle_count) {
      records[id - 1] = written[particle];
    }
  }
  return records;
}

void CheckIsZero(Vec3 vector) {
  EXPECT_EQ(vector.x, 0.0);
  EXPECT_EQ(vector.y, 0.0);
  EXPECT_EQ(vector.z, 0.0);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
void CheckIsZero(const Mat3& matrix) {
  EXPECT_EQ(matrix.xx, 0.0);
  EXPECT_EQ(matrix.xy, 0.0);
  EXPECT_EQ(matrix.xz, 0.0);
  EXPECT_EQ(matrix.yx, 0.0);
  EXPECT_EQ(matrix.yy, 0.0);
  EXPECT_EQ(matrix.yz, 0.0);
  EXPECT_EQ(matrix.zx, 0.0);
  EXPECT_EQ(matrix.zy, 0.0);
  EXPECT_EQ(matrix.zz, 0.0);
}

// Checks one record of a reason test: the reason, and what the reason decides about the other fields. A particle with
// a reason has no own motion, no fitted change and no flag; one with none keeps `kReasonOwnMotion`.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
void CheckGridAtParticleReason(const GridAtParticle& record, GridOnlyReason expected_reason) {
  EXPECT_EQ(record.grid_only_reason, expected_reason);
  if (expected_reason == GridOnlyReason::kNone) {
    EXPECT_TRUE(record.carries_fitted_change);
    EXPECT_NEAR(record.own_motion.x, kReasonOwnMotion.x, 1e-12);
    EXPECT_NEAR(record.own_motion.y, kReasonOwnMotion.y, 1e-12);
    EXPECT_NEAR(record.own_motion.z, kReasonOwnMotion.z, 1e-12);
    return;
  }
  EXPECT_FALSE(record.carries_fitted_change);
  CheckIsZero(record.own_motion);
  CheckIsZero(record.fitted_velocity_change);
}

// Checks the counts of a successful call against the reasons each particle must have.
void CheckReasonCounts(const GridToParticlesResult& result, std::span<const GridOnlyReason> expected_reasons) {
  std::array<std::uint64_t, kGridOnlyReasonCount> expected_counts{};
  for (const GridOnlyReason reason : expected_reasons) {
    ++expected_counts[static_cast<std::size_t>(reason)];
  }
  for (std::size_t reason = 0; reason < expected_counts.size(); ++reason) {
    EXPECT_EQ(result.particle_count_by_reason[reason], expected_counts[reason]) << "reason " << reason;
  }
}

// What a reason test does to the faces around one particle, and the reason the particle must get.
struct TooFewEdit {
  bool is_before_forces;  // The snapshot whose face is marked kTooFewParticles; else after pressure.
  Axis axis;  // The axis of the marked face: the one with the largest weight.
};

struct TooFewCase {
  std::uint8_t flags;
  std::optional<TooFewEdit> edit;
  GridOnlyReason expected_reason;
};

// The same field in both snapshots, 12 cells on each axis, no plate: every particle has a complete neighbourhood, so
// the unmarked one gets no reason and a marked one gets only the reason of its mark.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(GridToParticles, EachReason_IsReportedAndCounted) {
  // The first that applies, in enum order: a new particle with a marked face is new, not too few.
  const std::vector<TooFewCase> cases = {
      {
          .flags = kFlagsWithOwnMotion,
          .edit = std::nullopt,
          .expected_reason = GridOnlyReason::kNone,
      },
      {
          .flags = kFlagsWithoutOwnMotion,
          .edit = std::nullopt,
          .expected_reason = GridOnlyReason::kNewParticle,
      },
      {
          .flags = kFlagsWithOwnMotion,
          .edit = TooFewEdit{.is_before_forces = true, .axis = Axis::kX},
          .expected_reason = GridOnlyReason::kTooFewParticlesNearby,
      },
      {
          .flags = kFlagsWithOwnMotion,
          .edit = TooFewEdit{.is_before_forces = true, .axis = Axis::kY},
          .expected_reason = GridOnlyReason::kTooFewParticlesNearby,
      },
      {
          .flags = kFlagsWithOwnMotion,
          .edit = TooFewEdit{.is_before_forces = true, .axis = Axis::kZ},
          .expected_reason = GridOnlyReason::kTooFewParticlesNearby,
      },
      {
          .flags = kFlagsWithOwnMotion,
          .edit = TooFewEdit{.is_before_forces = false, .axis = Axis::kX},
          .expected_reason = GridOnlyReason::kTooFewParticlesNearby,
      },
      {
          .flags = kFlagsWithOwnMotion,
          .edit = TooFewEdit{.is_before_forces = false, .axis = Axis::kY},
          .expected_reason = GridOnlyReason::kTooFewParticlesNearby,
      },
      {
          .flags = kFlagsWithOwnMotion,
          .edit = TooFewEdit{.is_before_forces = false, .axis = Axis::kZ},
          .expected_reason = GridOnlyReason::kTooFewParticlesNearby,
      },
      {
          .flags = kFlagsWithoutOwnMotion,
          .edit = TooFewEdit{.is_before_forces = true, .axis = Axis::kX},
          .expected_reason = GridOnlyReason::kNewParticle,
      },
  };
  std::vector<ParticleSpec> specs;
  std::vector<GridOnlyReason> expected_reasons;
  for (std::size_t index = 0; index < cases.size(); ++index) {
    specs.push_back(BuildReasonSpec(ComputeLatticePosition(index), cases[index].flags, {}));
    expected_reasons.push_back(cases[index].expected_reason);
  }
  auto scene = BuildSpecsScene(BuildUniformGrid(RunOn::kCpu), specs, {}, ComputeLinearField, ComputeLinearField);
  ASSERT_TRUE(scene.has_value());
  const grid::GridTables tables = scene->test_grid->grid.tables(RunOn::kCpu);
  std::vector<FaceValueKind> kinds_before = ReadAllFaces(scene->scene_arrays.before_forces.value_kind);
  std::vector<FaceValueKind> kinds_after = ReadAllFaces(scene->scene_arrays.after_pressure.value_kind);
  for (std::size_t index = 0; index < cases.size(); ++index) {
    const std::optional<TooFewEdit>& edit = cases[index].edit;
    if (edit.has_value()) {
      const std::uint32_t place = FindHeaviestFace(tables, specs[index].position, edit->axis);
      std::vector<FaceValueKind>& kinds = edit->is_before_forces ? kinds_before : kinds_after;
      kinds[place] = FaceValueKind::kTooFewParticles;
    }
  }
  WriteAllFaces(kinds_before, scene->scene_arrays.before_forces.value_kind);
  WriteAllFaces(kinds_after, scene->scene_arrays.after_pressure.value_kind);

  const std::expected<GridToParticlesResult, TransferFailure> result =
      ApplyGridToParticlesToScene(*scene, scene->test_grid->grid.all_blocks());

  ASSERT_TRUE(result.has_value());
  CheckReasonCounts(*result, expected_reasons);
  const std::vector<GridAtParticle> records = ReadGridAtParticlesById(*scene, specs.size());
  for (std::size_t index = 0; index < cases.size(); ++index) {
    SCOPED_TRACE(index);
    CheckGridAtParticleReason(records[index], cases[index].expected_reason);
    // The exact change is returned with every reason: in a complete neighbourhood of a linear field it is B.
    EXPECT_NEAR(records[index].exact_velocity_change.xx, kFieldChange[0].x, 1e-10 / kCellWidth);
    EXPECT_NEAR(records[index].exact_velocity_change.yy, kFieldChange[1].y, 1e-10 / kCellWidth);
    EXPECT_NEAR(records[index].exact_velocity_change.zz, kFieldChange[2].z, 1e-10 / kCellWidth);
  }
}

// Makes the face at `place` a face the particle on `side` reads through `filled`: it is no source, and its entry for
// `side` has kind `kind`. Returns how many entries it changed, 0 or 1.
std::size_t ApplyFilledKindToFace(
    std::uint32_t place,
    contact::PlateSide side,
    FillKind kind,
    std::vector<std::uint8_t>& is_source,
    std::vector<FilledVelocitiesAtFace>& filled
) {
  is_source[place] = 0;
  for (FilledVelocity& entry : filled[place].at_side) {
    if (entry.side == side) {
      entry.kind = kind;
      return 1;
    }
  }
  return 0;
}

// Does that for every face near `position`. Returns how many entries it changed.
std::size_t ApplyFilledKindNear(
    const grid::GridTables& tables,
    Vec3 position,
    contact::PlateSide side,
    FillKind kind,
    std::vector<std::uint8_t>& is_source,
    std::vector<FilledVelocitiesAtFace>& filled
) {
  std::size_t changed_count = 0;
  for (const std::uint32_t place : FindFacePlacesNear(tables, position)) {
    changed_count += ApplyFilledKindToFace(place, side, kind, is_source, filled);
  }
  return changed_count;
}

// One layer of cells in z: the faces of a particle span only two Z planes and one layer of X and Y faces, so the
// spread of its X faces has no third direction. Four particles with that spread and a flag of own motion, except the
// first: the new one gets kNewParticle; the one with a too-few X face after pressure gets kTooFewParticlesNearby; the
// one with a filled X face after pressure gets kFilledWithoutFitAfterPressure; the last has none of these and gets
// kSpreadNotInvertible. Each earlier reason wins over the spread.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(GridToParticles, OneLayerGrid_SpreadNotInvertibleComesAfterTheOtherReasons) {
  const std::array<GridOnlyReason, 4> expected_reasons = {
      GridOnlyReason::kNewParticle,
      GridOnlyReason::kTooFewParticlesNearby,
      GridOnlyReason::kFilledWithoutFitAfterPressure,
      GridOnlyReason::kSpreadNotInvertible,
  };
  const std::array<ParticleSpec, 4> specs = {
      BuildReasonSpec({.x = 0.234, .y = 0.246, .z = 0.547}, kFlagsWithoutOwnMotion, {}),
      BuildReasonSpec({.x = 0.571, .y = 0.246, .z = 0.547}, kFlagsWithOwnMotion, {}),
      BuildReasonSpec({.x = 0.917, .y = 0.246, .z = 0.547}, kFlagsWithOwnMotion, {}),
      BuildReasonSpec({.x = 0.571, .y = 0.583, .z = 0.547}, kFlagsWithOwnMotion, {}),
  };
  auto scene = BuildSpecsScene(BuildOneLayerGrid(RunOn::kCpu), specs, {}, ComputeLinearField, ComputeLinearField);
  ASSERT_TRUE(scene.has_value());
  const grid::GridTables tables = scene->test_grid->grid.tables(RunOn::kCpu);
  GridSnapshot& after_pressure = scene->scene_arrays.after_pressure;
  std::vector<FaceValueKind> kinds_after = ReadAllFaces(after_pressure.value_kind);
  std::vector<std::uint8_t> is_source_after = ReadAllFaces(after_pressure.is_source);
  std::vector<FilledVelocitiesAtFace> filled_after = ReadAllFaces(after_pressure.filled);
  kinds_after[FindHeaviestFace(tables, specs[1].position, Axis::kX)] = FaceValueKind::kTooFewParticles;
  const std::size_t changed_count = ApplyFilledKindToFace(
      FindHeaviestFace(tables, specs[2].position, Axis::kX),
      kNoPlateSide,
      FillKind::kNearestSource,
      is_source_after,
      filled_after
  );
  EXPECT_EQ(changed_count, 1U);
  WriteAllFaces(kinds_after, after_pressure.value_kind);
  WriteAllFaces(is_source_after, after_pressure.is_source);
  WriteAllFaces(filled_after, after_pressure.filled);

  const std::expected<GridToParticlesResult, TransferFailure> result =
      ApplyGridToParticlesToScene(*scene, scene->test_grid->grid.all_blocks());

  ASSERT_TRUE(result.has_value());
  CheckReasonCounts(*result, expected_reasons);
  const std::vector<GridAtParticle> records = ReadGridAtParticlesById(*scene, specs.size());
  for (std::size_t index = 0; index < specs.size(); ++index) {
    SCOPED_TRACE(index);
    CheckGridAtParticleReason(records[index], expected_reasons[index]);
  }
}

// What a filled-face test does to the faces around one particle, and the reason it must get.
struct FilledCase {
  std::optional<FillKind> kind_before_forces;  // Set on the faces near the particle; empty: unchanged.
  std::optional<FillKind> kind_after_pressure;
  bool is_too_few_after_pressure;  // Also mark the heaviest X face kTooFewParticles after pressure.
  GridOnlyReason expected_reason;
};

// Particles at x = 0.571 m, on lattice points apart in y and z. A face no particle's weight reaches is no source: the
// particle reads the entry of `filled`, whatever the entry's kind says. The control, whose faces are unchanged, gets no
// reason. NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(GridToParticles, FilledFaces_GiveTheReasonOfTheirSnapshot) {
  // The first that applies: before the forces is checked before after pressure, and too few before both.
  const std::vector<FilledCase> cases = {
      {
          .kind_before_forces = std::nullopt,
          .kind_after_pressure = std::nullopt,
          .is_too_few_after_pressure = false,
          .expected_reason = GridOnlyReason::kNone,
      },
      {
          .kind_before_forces = FillKind::kNearestSource,
          .kind_after_pressure = std::nullopt,
          .is_too_few_after_pressure = false,
          .expected_reason = GridOnlyReason::kFilledWithoutFitBeforeForces,
      },
      {
          .kind_before_forces = FillKind::kSolidVelocity,
          .kind_after_pressure = std::nullopt,
          .is_too_few_after_pressure = false,
          .expected_reason = GridOnlyReason::kFilledWithoutFitBeforeForces,
      },
      {
          .kind_before_forces = FillKind::kFitted,
          .kind_after_pressure = std::nullopt,
          .is_too_few_after_pressure = false,
          .expected_reason = GridOnlyReason::kNone,
      },
      {
          .kind_before_forces = std::nullopt,
          .kind_after_pressure = FillKind::kNearestSource,
          .is_too_few_after_pressure = false,
          .expected_reason = GridOnlyReason::kFilledWithoutFitAfterPressure,
      },
      {
          .kind_before_forces = std::nullopt,
          .kind_after_pressure = FillKind::kSolidVelocity,
          .is_too_few_after_pressure = false,
          .expected_reason = GridOnlyReason::kFilledWithoutFitAfterPressure,
      },
      {
          .kind_before_forces = FillKind::kNearestSource,
          .kind_after_pressure = FillKind::kNearestSource,
          .is_too_few_after_pressure = false,
          .expected_reason = GridOnlyReason::kFilledWithoutFitBeforeForces,
      },
      {
          .kind_before_forces = FillKind::kNearestSource,
          .kind_after_pressure = std::nullopt,
          .is_too_few_after_pressure = true,
          .expected_reason = GridOnlyReason::kTooFewParticlesNearby,
      },
  };
  std::vector<ParticleSpec> specs;
  std::vector<GridOnlyReason> expected_reasons;
  for (std::size_t index = 0; index < cases.size(); ++index) {
    const Vec3 position = {.x = kLatticeX[1], .y = kLatticeY[index % 3], .z = kLatticeZ[index / 3]};
    specs.push_back(BuildReasonSpec(position, kFlagsWithOwnMotion, {}));
    expected_reasons.push_back(cases[index].expected_reason);
  }
  auto scene = BuildSpecsScene(BuildUniformGrid(RunOn::kCpu), specs, {}, ComputeLinearField, ComputeLinearField);
  ASSERT_TRUE(scene.has_value());
  const grid::GridTables tables = scene->test_grid->grid.tables(RunOn::kCpu);
  GridSnapshot& before_forces = scene->scene_arrays.before_forces;
  GridSnapshot& after_pressure = scene->scene_arrays.after_pressure;
  std::vector<std::uint8_t> is_source_before = ReadAllFaces(before_forces.is_source);
  std::vector<std::uint8_t> is_source_after = ReadAllFaces(after_pressure.is_source);
  std::vector<FilledVelocitiesAtFace> filled_before = ReadAllFaces(before_forces.filled);
  std::vector<FilledVelocitiesAtFace> filled_after = ReadAllFaces(after_pressure.filled);
  std::vector<FaceValueKind> kinds_after = ReadAllFaces(after_pressure.value_kind);
  for (std::size_t index = 0; index < cases.size(); ++index) {
    const Vec3 position = specs[index].position;
    const std::optional<FillKind>& kind_before = cases[index].kind_before_forces;
    const std::optional<FillKind>& kind_after = cases[index].kind_after_pressure;
    if (kind_before.has_value()) {
      const std::size_t changed_count =
          ApplyFilledKindNear(tables, position, kNoPlateSide, *kind_before, is_source_before, filled_before);
      EXPECT_GT(changed_count, 0U);
    }
    if (kind_after.has_value()) {
      const std::size_t changed_count =
          ApplyFilledKindNear(tables, position, kNoPlateSide, *kind_after, is_source_after, filled_after);
      EXPECT_GT(changed_count, 0U);
    }
    if (cases[index].is_too_few_after_pressure) {
      kinds_after[FindHeaviestFace(tables, position, Axis::kX)] = FaceValueKind::kTooFewParticles;
    }
  }
  WriteAllFaces(is_source_before, before_forces.is_source);
  WriteAllFaces(is_source_after, after_pressure.is_source);
  WriteAllFaces(filled_before, before_forces.filled);
  WriteAllFaces(filled_after, after_pressure.filled);
  WriteAllFaces(kinds_after, after_pressure.value_kind);

  const std::expected<GridToParticlesResult, TransferFailure> result =
      ApplyGridToParticlesToScene(*scene, scene->test_grid->grid.all_blocks());

  ASSERT_TRUE(result.has_value());
  CheckReasonCounts(*result, expected_reasons);
  const std::vector<GridAtParticle> records = ReadGridAtParticlesById(*scene, specs.size());
  for (std::size_t index = 0; index < cases.size(); ++index) {
    SCOPED_TRACE(index);
    CheckGridAtParticleReason(records[index], cases[index].expected_reason);
  }
}

// One filled face of one axis is enough: the particle reads all three axes, and each axis is checked alone. Each case
// fills the heaviest face of one axis, before the forces or after pressure; the particle gets that snapshot's reason.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(GridToParticles, FilledFaceOnOneAxis_GivesTheReasonOfItsSnapshot) {
  struct AxisCase {
    bool is_before_forces;
    Axis axis;
    GridOnlyReason expected_reason;
  };
  const std::array<AxisCase, 6> cases = {
      AxisCase{
          .is_before_forces = true,
          .axis = Axis::kX,
          .expected_reason = GridOnlyReason::kFilledWithoutFitBeforeForces,
      },
      AxisCase{
          .is_before_forces = true,
          .axis = Axis::kY,
          .expected_reason = GridOnlyReason::kFilledWithoutFitBeforeForces,
      },
      AxisCase{
          .is_before_forces = true,
          .axis = Axis::kZ,
          .expected_reason = GridOnlyReason::kFilledWithoutFitBeforeForces,
      },
      AxisCase{
          .is_before_forces = false,
          .axis = Axis::kX,
          .expected_reason = GridOnlyReason::kFilledWithoutFitAfterPressure,
      },
      AxisCase{
          .is_before_forces = false,
          .axis = Axis::kY,
          .expected_reason = GridOnlyReason::kFilledWithoutFitAfterPressure,
      },
      AxisCase{
          .is_before_forces = false,
          .axis = Axis::kZ,
          .expected_reason = GridOnlyReason::kFilledWithoutFitAfterPressure,
      },
  };
  std::vector<ParticleSpec> specs;
  std::vector<GridOnlyReason> expected_reasons;
  for (std::size_t index = 0; index < cases.size(); ++index) {
    specs.push_back(BuildReasonSpec(ComputeLatticePosition(index), kFlagsWithOwnMotion, {}));
    expected_reasons.push_back(cases[index].expected_reason);
  }
  auto scene = BuildSpecsScene(BuildUniformGrid(RunOn::kCpu), specs, {}, ComputeLinearField, ComputeLinearField);
  ASSERT_TRUE(scene.has_value());
  const grid::GridTables tables = scene->test_grid->grid.tables(RunOn::kCpu);
  GridSnapshot& before_forces = scene->scene_arrays.before_forces;
  GridSnapshot& after_pressure = scene->scene_arrays.after_pressure;
  std::vector<std::uint8_t> is_source_before = ReadAllFaces(before_forces.is_source);
  std::vector<std::uint8_t> is_source_after = ReadAllFaces(after_pressure.is_source);
  std::vector<FilledVelocitiesAtFace> filled_before = ReadAllFaces(before_forces.filled);
  std::vector<FilledVelocitiesAtFace> filled_after = ReadAllFaces(after_pressure.filled);
  for (std::size_t index = 0; index < cases.size(); ++index) {
    const AxisCase& axis_case = cases[index];
    const std::uint32_t place = FindHeaviestFace(tables, specs[index].position, axis_case.axis);
    const std::size_t changed_count = axis_case.is_before_forces
        ? ApplyFilledKindToFace(place, kNoPlateSide, FillKind::kNearestSource, is_source_before, filled_before)
        : ApplyFilledKindToFace(place, kNoPlateSide, FillKind::kNearestSource, is_source_after, filled_after);
    EXPECT_EQ(changed_count, 1U);
  }
  WriteAllFaces(is_source_before, before_forces.is_source);
  WriteAllFaces(is_source_after, after_pressure.is_source);
  WriteAllFaces(filled_before, before_forces.filled);
  WriteAllFaces(filled_after, after_pressure.filled);

  const std::expected<GridToParticlesResult, TransferFailure> result =
      ApplyGridToParticlesToScene(*scene, scene->test_grid->grid.all_blocks());

  ASSERT_TRUE(result.has_value());
  CheckReasonCounts(*result, expected_reasons);
  const std::vector<GridAtParticle> records = ReadGridAtParticlesById(*scene, specs.size());
  for (std::size_t index = 0; index < cases.size(); ++index) {
    SCOPED_TRACE(index);
    CheckGridAtParticleReason(records[index], cases[index].expected_reason);
  }
}

// The faces a solve wrote and the cells it solved, over a scene of material 0, with the memory they live in.
// `field` is first, so it is destroyed last. Move-only.
struct SolvedScene {
  FieldScene field;
  SceneArrays after_arrays;  // Its after_pressure keeps filled_from_solved; the snapshot before the forces is field's.
  std::unique_ptr<RunMemory> was_solved_memory;
  grid::FaceValues<std::uint8_t> was_solved;
  std::unique_ptr<RunMemory> cell_was_solved_memory;
  grid::CellValues<std::uint8_t> cell_was_solved;
};

// Writes 1 into `cell_was_solved` for the cell of each position in `solved_cell_positions` and 0 for every other cell.
bool ApplyCellFlags(SolvedScene& scene, std::span<const Vec3> solved_cell_positions) {
  const grid::GridTables tables = scene.field.test_grid->grid.tables(RunOn::kCpu);
  std::vector<std::uint8_t> flags(std::size_t{tables.block_count} * kCellPlaces);
  for (const Vec3 position : solved_cell_positions) {
    flags[grid::FindCellAt(tables, position).value] = 1;
  }
  return grid::WriteValues<std::uint8_t, kCellPlaces>(flags, &scene.cell_was_solved).has_value();
}

// Builds the scene of `specs` on the uniform grid, with `field_before_forces` and `field_after_pressure`, no plate. A
// face is solved when `is_face_solved` says so at its centre and axis; a cell is solved when it holds one of
// `solved_cell_positions`. The after-pressure snapshot is saved with those flags.
std::expected<SolvedScene, TransferFailure> BuildSolvedScene(
    std::span<const ParticleSpec> specs,
    const FaceVelocityFunction& field_before_forces,
    const FaceVelocityFunction& field_after_pressure,
    const std::function<bool(Vec3 face_position, Axis axis)>& is_face_solved,
    std::span<const Vec3> solved_cell_positions
) {
  auto test_grid = BuildUniformGrid(RunOn::kCpu);
  if (!test_grid.has_value()) {
    return std::unexpected(TransferFailure{.error = TransferError::kInternalFault});
  }
  auto field = BuildFieldScene(
      *std::move(test_grid),
      specs,
      SceneMaterialKind::kLiquidWithPlateSide,
      {},
      field_before_forces,
      field_after_pressure
  );
  if (!field.has_value()) {
    return std::unexpected(field.error());
  }
  const grid::StaggeredGrid& staggered_grid = field->test_grid->grid;
  const grid::GridTables tables = staggered_grid.tables(RunOn::kCpu);
  auto after_arrays = BuildSceneArrays(
      RunOn::kCpu,
      field->scene_particles.owner->particles,
      staggered_grid,
      1,
      FilledFromSolved::kKept
  );
  if (!after_arrays.has_value()) {
    return std::unexpected(after_arrays.error());
  }
  const std::size_t face_place_count = std::size_t{tables.block_count} * kFacePlaces;
  auto face_memory = BuildRunMemory(RunOn::kCpu, ComputeRunMemoryPieceBytes(face_place_count));
  auto cell_memory =
      BuildRunMemory(RunOn::kCpu, ComputeRunMemoryPieceBytes(std::size_t{tables.block_count} * kCellPlaces));
  if (!face_memory.has_value() || !cell_memory.has_value()) {
    return std::unexpected(TransferFailure{.error = TransferError::kOutOfMemory});
  }
  auto owned_face_memory = std::make_unique<RunMemory>(std::move(*face_memory));
  auto owned_cell_memory = std::make_unique<RunMemory>(std::move(*cell_memory));
  auto was_solved = grid::BuildFaceValues<std::uint8_t>(staggered_grid, *owned_face_memory);
  auto cell_was_solved = grid::BuildCellValues<std::uint8_t>(staggered_grid, *owned_cell_memory);
  if (!was_solved.has_value() || !cell_was_solved.has_value()) {
    return std::unexpected(TransferFailure{.error = TransferError::kInternalFault});
  }
  std::vector<std::uint8_t> face_flags(face_place_count);
  for (std::size_t place = 0; place < face_place_count; ++place) {
    if (ComputeIsFacePiece(tables, place)) {
      const grid::FacePlaceIndex face = {.value = static_cast<std::uint32_t>(place)};
      face_flags[place] = is_face_solved(grid::ComputeFacePosition(tables, face), grid::ToAxis(face)) ? 1 : 0;
    }
  }
  WriteAllFaces(face_flags, *was_solved);
  SolvedScene scene = {
      .field = *std::move(field),
      .after_arrays = *std::move(after_arrays),
      .was_solved_memory = std::move(owned_face_memory),
      .was_solved = *std::move(was_solved),
      .cell_was_solved_memory = std::move(owned_cell_memory),
      .cell_was_solved = *std::move(cell_was_solved),
  };
  if (!ApplyCellFlags(scene, solved_cell_positions)) {
    return std::unexpected(TransferFailure{.error = TransferError::kInternalFault});
  }
  // A fill is costly where no solved source exists, so only the blocks that hold the faces the particles read are
  // filled, each run of consecutive blocks in one call.
  std::vector<std::uint8_t> is_block_read(tables.block_count);
  for (const ParticleSpec& spec : specs) {
    for (const std::uint32_t place : FindFacePlacesNear(tables, spec.position)) {
      is_block_read[place / kFacePlaces] = 1;
    }
  }
  std::uint32_t block = 0;
  while (block < tables.block_count) {
    if (is_block_read[block] == 0) {
      ++block;
      continue;
    }
    const std::uint32_t first_block = block;
    while (block < tables.block_count && is_block_read[block] != 0) {
      ++block;
    }
    const SaveGridInputs inputs = {
        .grid = staggered_grid,
        .blocks = {.first_block = first_block, .block_count = block - first_block},
        .material_is_counted = scene.field.material_is_counted,
        .grid_from_particles = scene.field.face_values.grid_from_particles,
        .solids = scene.field.scene_arrays.solids_at_end,
    };
    const std::expected<void, TransferFailure> saved = SaveGridAfterPressure(
        inputs,
        scene.field.velocity_after_pressure,
        &scene.was_solved,
        scene.after_arrays.after_pressure,
        scene.after_arrays.transfer_buffers
    );
    if (!saved.has_value()) {
      return std::unexpected(saved.error());
    }
  }
  return scene;
}

// Runs the stage over every block, with the solved snapshot, and with the solved cells when `is_solved_cells_read`.
std::expected<GridToParticlesResult, TransferFailure>
ApplyStageToSolvedScene(SolvedScene& scene, bool is_solved_cells_read) {
  const GridToParticlesInputs inputs = {
      .grid = scene.field.test_grid->grid,
      .blocks = scene.field.test_grid->grid.all_blocks(),
      .particles_try = scene.field.scene_particles.particles_try,
      .material_is_counted = scene.field.material_is_counted,
      .before_forces = scene.field.scene_arrays.before_forces,
      .after_pressure = scene.after_arrays.after_pressure,
      .grid_from_particles = scene.field.face_values.grid_from_particles,
      .cell_was_solved = is_solved_cells_read ? &scene.cell_was_solved : nullptr,
  };
  return GridToParticles(inputs, scene.field.grid_at_particles, scene.after_arrays.transfer_buffers);
}

// The X faces on the plane x = 0.6 m: where the field after pressure is 1e30 and no solve wrote the face.
bool ComputeIsOnUnsolvedPlane(Vec3 face_position, Axis axis) {
  return axis == Axis::kX && std::abs(face_position.x - 0.6) < 1e-9;
}

bool ComputeIsEveryFaceSolved(Vec3 /*face_position*/, Axis /*axis*/) {
  return true;
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(GridToParticles, ParticleInSolvedCell_ReadsSolvedFacesOnly) {
  const Vec3 position = {.x = 0.534, .y = 0.571, .z = 0.547};
  const std::array<ParticleSpec, 1> specs = {BuildReasonSpec(position, kFlagsWithOwnMotion, {})};
  const std::array<Vec3, 1> solved_cells = {position};
  // The unsolved faces on x = 0.6 m hold 1e30 m/s after pressure; every other face holds the field.
  const auto field_after_pressure = [](Vec3 face_position, Axis axis) {
    return ComputeIsOnUnsolvedPlane(face_position, axis) ? 1e30 : ComputeLinearField(face_position, axis);
  };
  const auto is_face_solved = [](Vec3 face_position, Axis axis) {
    return !ComputeIsOnUnsolvedPlane(face_position, axis);
  };
  auto scene = BuildSolvedScene(specs, ComputeLinearField, field_after_pressure, is_face_solved, solved_cells);
  ASSERT_TRUE(scene.has_value());

  const std::expected<GridToParticlesResult, TransferFailure> solved_result = ApplyStageToSolvedScene(*scene, true);

  ASSERT_TRUE(solved_result.has_value());
  const GridAtParticle solved = ReadGridAtParticlesById(scene->field, 1)[0];
  ASSERT_EQ(solved.grid_only_reason, GridOnlyReason::kNone);
  const Vec3 expected_velocity = ComputeLinearFieldVector(position);
  constexpr double kLargestSpeed = 1.0;  // m/s.
  EXPECT_NEAR(solved.grid_velocity_at_particle.x, expected_velocity.x, 1e-12 * kLargestSpeed);
  EXPECT_NEAR(solved.grid_velocity_at_particle.y, expected_velocity.y, 1e-12 * kLargestSpeed);
  EXPECT_NEAR(solved.grid_velocity_at_particle.z, expected_velocity.z, 1e-12 * kLargestSpeed);
  EXPECT_NEAR(solved.fitted_velocity_change.xx, kFieldChange[0].x, 1e-10 * kLargestSpeed / kCellWidth);

  // The control: without the solved cells the particle reads the 1e30 faces, which are in its reach.
  const std::expected<GridToParticlesResult, TransferFailure> unsolved_result = ApplyStageToSolvedScene(*scene, false);
  ASSERT_TRUE(unsolved_result.has_value());
  const GridAtParticle unsolved = ReadGridAtParticlesById(scene->field, 1)[0];
  EXPECT_GT(std::abs(unsolved.grid_velocity_at_particle.x - expected_velocity.x), 1e6);
}

// A particle with no plate matches a side only among the recorded sides of a face: the empty entry past them, which
// holds {0, kNoPlate}, never matches.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(ComputeGridAtParticle, NoPlateParticleAtFaceWithoutItsSide_IsInternalFault) {
  const FieldCase field_case = BuildFieldCases()[0];
  auto scene = BuildCaseScene(field_case, ComputeLinearFieldVector(field_case.position), ComputeLinearField);
  ASSERT_TRUE(scene.has_value());
  const grid::GridTables tables = scene->test_grid->grid.tables(RunOn::kCpu);
  const GridSnapshotOnProcessor before_arrays = ToGridSnapshotOnProcessor(scene->scene_arrays.before_forces);
  const GridSnapshotOnProcessor after_arrays = ToGridSnapshotOnProcessor(scene->scene_arrays.after_pressure);
  std::vector<SidesAtFace> recorded_sides = ReadAllFaces(scene->face_values.grid_from_particles.sides_reaching);
  const contact::PlateSide no_plate = {};
  const auto run_with_recorded_sides = [&] {
    TransferError error = TransferError::kNone;
    static_cast<void>(ComputeGridAtParticle(
        tables,
        before_arrays,
        after_arrays,
        nullptr,
        recorded_sides.data(),
        field_case.position,
        no_plate,
        ComputeLinearFieldVector(field_case.position),
        particles::kHasOwnMotion,
        &error
    ));
    return error;
  };

  // Every face the particle reads is a source face of its side in both snapshots, so a lookup of the side that came
  // after the direct read of a source face would let the failures below pass.
  for (const Axis axis : {Axis::kX, Axis::kY, Axis::kZ}) {
    const std::vector<WeightedFace> read_faces = FindPositiveWeightFaces(tables, field_case.position, axis);
    EXPECT_FALSE(read_faces.empty());
    for (const WeightedFace& read_face : read_faces) {
      EXPECT_TRUE(ComputeIsSourceOnSide(before_arrays, nullptr, no_plate, read_face.place));
      EXPECT_TRUE(ComputeIsSourceOnSide(after_arrays, nullptr, no_plate, read_face.place));
    }
  }

  // As built, every face the particle reads records the side {0, kNoPlate}: it reads them.
  EXPECT_EQ(run_with_recorded_sides(), TransferError::kNone);

  // Every face records a plate side only: the particle has no entry among them.
  const contact::PlateSide plate_side = {.plate_id = 7, .side = contact::SolidSide::kAgainstNormal};
  for (SidesAtFace& recorded : recorded_sides) {
    recorded.side[0] = plate_side;
    recorded.side[1] = {};
    recorded.count = 1;
  }
  EXPECT_EQ(run_with_recorded_sides(), TransferError::kInternalFault);

  // Every face records no side: the empty entries {0, kNoPlate} hold no match either.
  for (SidesAtFace& recorded : recorded_sides) {
    recorded.count = 0;
  }
  EXPECT_EQ(run_with_recorded_sides(), TransferError::kInternalFault);
}

// A save after pressure that no solve wrote clears the solved-only entries an earlier save of the same arrays wrote, so
// a call given the solved cells cannot read them.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(GridToParticles, SavedAgainWithNoSolve_LeavesNoStaleSolvedEntry) {
  const Vec3 position = {.x = 0.534, .y = 0.571, .z = 0.547};
  const std::array<ParticleSpec, 1> specs = {BuildReasonSpec(position, kFlagsWithOwnMotion, {})};
  const std::array<Vec3, 1> solved_cells = {position};
  auto scene = BuildSolvedScene(specs, ComputeLinearField, ComputeLinearField, ComputeIsEveryFaceSolved, solved_cells);
  ASSERT_TRUE(scene.has_value());
  ASSERT_TRUE(ApplyStageToSolvedScene(*scene, true).has_value());
  const grid::GridTables tables = scene->field.test_grid->grid.tables(RunOn::kCpu);
  const std::vector<WeightedFace> faces = FindPositiveWeightFaces(tables, position, Axis::kX);
  ASSERT_FALSE(faces.empty());
  const std::vector<FilledVelocitiesAtFace> written_by_solve =
      ReadAllFaces(scene->after_arrays.after_pressure.filled_from_solved);
  EXPECT_NE(written_by_solve[faces.front().place].at_side[0].kind, FillKind::kNoSolvedSource);

  // The same arrays saved again over every block, with no solve.
  const SaveGridInputs inputs = {
      .grid = scene->field.test_grid->grid,
      .blocks = scene->field.test_grid->grid.all_blocks(),
      .material_is_counted = scene->field.material_is_counted,
      .grid_from_particles = scene->field.face_values.grid_from_particles,
      .solids = scene->field.scene_arrays.solids_at_end,
  };
  ASSERT_TRUE(SaveGridAfterPressure(
                  inputs,
                  scene->field.velocity_after_pressure,
                  nullptr,
                  scene->after_arrays.after_pressure,
                  scene->after_arrays.transfer_buffers
  )
                  .has_value());

  const std::vector<FilledVelocitiesAtFace> cleared =
      ReadAllFaces(scene->after_arrays.after_pressure.filled_from_solved);
  EXPECT_EQ(cleared[faces.front().place].at_side[0].kind, FillKind::kNoSolvedSource);
  EXPECT_EQ(cleared[faces.front().place].at_side[0].velocity, 0.0);
  const std::expected<GridToParticlesResult, TransferFailure> result = ApplyStageToSolvedScene(*scene, true);
  ASSERT_FALSE(result.has_value());
  EXPECT_EQ(result.error().error, TransferError::kFaceCannotBeFilled);
  EXPECT_EQ(result.error().particle_id, 1U);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(GridToParticles, SolvedParticleReadsNoSolvedSourceFace_IsFaceCannotBeFilled) {
  // Ids 1 and 2 are in cells of one cell block, id 1 in the cell that comes last in the grouped order, and the faces
  // they read are all in that block. The X faces with x at or above 0.5 m are unsolved and have no solved source within
  // 4 cell widths, and no solid is near. The Y and Z faces stay solved: the fill of an X face reads X faces only, so
  // this is the same as unsolving every axis there.
  const std::array<Vec3, 2> positions = {
      Vec3{.x = 1.072, .y = 0.633, .z = 0.627},
      Vec3{.x = 0.972, .y = 0.572, .z = 0.568},
  };
  std::vector<ParticleSpec> specs;
  specs.reserve(positions.size());
  for (const Vec3 position : positions) {
    specs.push_back(BuildReasonSpec(position, kFlagsWithOwnMotion, {}));
  }
  const auto is_face_solved = [](Vec3 face_position, Axis axis) {
    return axis != Axis::kX || face_position.x < 0.5;
  };
  auto scene = BuildSolvedScene(specs, ComputeLinearField, ComputeLinearField, is_face_solved, positions);
  ASSERT_TRUE(scene.has_value());

  const std::expected<GridToParticlesResult, TransferFailure> result = ApplyStageToSolvedScene(*scene, true);

  // Both fail; the report names the lower id, which the grouped order reads last.
  ASSERT_FALSE(result.has_value());
  EXPECT_EQ(result.error().error, TransferError::kFaceCannotBeFilled);
  EXPECT_EQ(result.error().particle_id, 1U);
  EXPECT_EQ(result.error().axis, Axis::kX);
  const grid::GridTables tables = scene->field.test_grid->grid.tables(RunOn::kCpu);
  const std::vector<WeightedFace> faces = FindPositiveWeightFaces(tables, positions[0], Axis::kX);
  ASSERT_FALSE(faces.empty());
  EXPECT_EQ(result.error().face.value, faces.front().place);
  const std::vector<FilledVelocitiesAtFace> solved_only =
      ReadAllFaces(scene->after_arrays.after_pressure.filled_from_solved);
  EXPECT_EQ(solved_only[faces.front().place].at_side[0].kind, FillKind::kNoSolvedSource);

  // Only id 2 in a solved cell: id 2 is the one that fails.
  const std::array<Vec3, 1> second_cell = {positions[1]};
  ASSERT_TRUE(ApplyCellFlags(*scene, second_cell));
  const std::expected<GridToParticlesResult, TransferFailure> second_result = ApplyStageToSolvedScene(*scene, true);
  ASSERT_FALSE(second_result.has_value());
  EXPECT_EQ(second_result.error().error, TransferError::kFaceCannotBeFilled);
  EXPECT_EQ(second_result.error().particle_id, 2U);

  // In unsolved cells the same particles succeed and read the faces directly.
  ASSERT_TRUE(ApplyCellFlags(*scene, {}));
  const std::expected<GridToParticlesResult, TransferFailure> moved_result = ApplyStageToSolvedScene(*scene, true);
  ASSERT_TRUE(moved_result.has_value());
  const std::vector<GridAtParticle> records = ReadGridAtParticlesById(scene->field, specs.size());
  for (std::size_t index = 0; index < positions.size(); ++index) {
    SCOPED_TRACE(index);
    CheckGridAtParticleReason(records[index], GridOnlyReason::kNone);
    EXPECT_NEAR(records[index].grid_velocity_at_particle.x, ComputeLinearFieldVector(positions[index]).x, 1e-12);
  }
}

// The X faces with x below 0.5 m are solved, the X faces at or above it are not, and the Y and Z faces stay solved
// everywhere; only the cell of `solved_position` is solved. The fill of an X face takes its sources among X faces
// alone, so the solved Y and Z faces change nothing and an X-only scene is equivalent to one with every axis
// unsolved at x >= 0.5 m: the spray at x = 1.072 m is more than 4 cell widths from every solved X face.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(SaveGridAfterPressure, FarSprayFaceWithNoSolid_Succeeds) {
  const Vec3 solved_position = {.x = 0.234, .y = 0.246, .z = 0.238};
  const Vec3 spray_position = {.x = 1.072, .y = 0.583, .z = 0.574};
  const std::array<ParticleSpec, 2> specs = {
      BuildReasonSpec(solved_position, kFlagsWithOwnMotion, {}),
      BuildReasonSpec(spray_position, kFlagsWithOwnMotion, {}),
  };
  const std::array<Vec3, 1> solved_cells = {solved_position};
  const auto is_face_solved = [](Vec3 face_position, Axis axis) {
    return axis != Axis::kX || face_position.x < 0.5;
  };
  auto scene = BuildSolvedScene(specs, ComputeLinearField, ComputeLinearField, is_face_solved, solved_cells);
  ASSERT_TRUE(scene.has_value());  // The after-pressure snapshot was saved: the stage succeeded.

  // The spray's faces have no solved source and no solid: kNoSolvedSource with velocity 0 and no error.
  const grid::GridTables tables = scene->field.test_grid->grid.tables(RunOn::kCpu);
  const std::vector<WeightedFace> faces = FindPositiveWeightFaces(tables, spray_position, Axis::kX);
  ASSERT_FALSE(faces.empty());
  const std::vector<FilledVelocitiesAtFace> solved_only =
      ReadAllFaces(scene->after_arrays.after_pressure.filled_from_solved);
  for (const WeightedFace& face : faces) {
    EXPECT_EQ(solved_only[face.place].at_side[0].kind, FillKind::kNoSolvedSource);
    EXPECT_EQ(solved_only[face.place].at_side[0].velocity, 0.0);
  }

  // The spray particle is in an unsolved cell: it reads its faces directly, and the stage succeeds for both.
  const std::expected<GridToParticlesResult, TransferFailure> result = ApplyStageToSolvedScene(*scene, true);
  ASSERT_TRUE(result.has_value());
  const std::vector<GridAtParticle> records = ReadGridAtParticlesById(scene->field, specs.size());
  for (std::size_t index = 0; index < specs.size(); ++index) {
    SCOPED_TRACE(index);
    CheckGridAtParticleReason(records[index], GridOnlyReason::kNone);
    EXPECT_NEAR(records[index].grid_velocity_at_particle.x, ComputeLinearFieldVector(specs[index].position).x, 1e-12);
    EXPECT_NEAR(records[index].grid_velocity_at_particle.z, ComputeLinearFieldVector(specs[index].position).z, 1e-12);
  }
}

// The three materials of the mask test, each with 30 particles of one cloud and its own velocity.
constexpr std::size_t kMaskParticleCount = 30;

bool ComputeIsFilledWithPattern(const Buffer<GridAtParticle>& buffer, std::size_t count) {
  const std::span<const std::byte> bytes = std::as_bytes(std::span<const GridAtParticle>(buffer.data(), count));
  return std::ranges::all_of(bytes, [](std::byte byte) {
    return byte == std::byte{0xA5};
  });
}

bool ComputeIsEveryEntryWritten(const Buffer<GridAtParticle>& buffer, std::size_t count) {
  for (std::size_t index = 0; index < count; ++index) {
    const std::span<const std::byte> bytes = std::as_bytes(std::span<const GridAtParticle>(buffer.data() + index, 1));
    const bool is_pattern = std::ranges::all_of(bytes, [](std::byte byte) {
      return byte == std::byte{0xA5};
    });
    if (is_pattern) {
      return false;
    }
  }
  return true;
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(GridToParticles, SetMask_WritesOnlyCountedMaterials) {
  ParticlesToGridCase scene_case;
  scene_case.name = "ThreeMaterialsTwoCounted";
  scene_case.grid_kind = SceneGridKind::kOneLayer;
  scene_case.kinds = {
      SceneMaterialKind::kLiquidWithPlateSide,
      SceneMaterialKind::kPlainLiquid,
      SceneMaterialKind::kPlainLiquid,
  };
  for (std::size_t material = 0; material < 3; ++material) {
    std::vector<ParticleSpec> cloud = BuildCloud(
        static_cast<int>(kMaskParticleCount),
        {.x = 0.3, .y = 0.3, .z = 0.52},
        {.x = 0.9, .y = 0.9, .z = 0.58}
    );
    for (ParticleSpec& spec : cloud) {
      spec.material_index = material;
      spec.velocity = {.x = 1.0 + static_cast<double>(material), .y = -2.0, .z = 0.5};
      scene_case.specs.push_back(spec);
    }
  }
  scene_case.material_is_counted = {1, 0, 1};
  auto scene = BuildParticlesToGridScene(RunOn::kCpu, scene_case);
  ASSERT_TRUE(scene.has_value());
  const grid::StaggeredGrid& staggered_grid = scene->test_grid->grid;
  ASSERT_TRUE(ApplyParticlesToGridToScene(*scene, staggered_grid.all_blocks()).has_value());
  SceneArrays& arrays = scene->scene_arrays;
  const SaveGridInputs inputs = {
      .grid = staggered_grid,
      .blocks = staggered_grid.all_blocks(),
      .material_is_counted = scene->material_is_counted,
      .grid_from_particles = arrays.grid_from_particles,
      .solids = arrays.solids_at_start,
  };
  ASSERT_TRUE(SaveGridBeforeForces(inputs, arrays.before_forces, arrays.transfer_buffers).has_value());
  ASSERT_TRUE(SaveGridAfterPressure(
                  inputs,
                  arrays.grid_from_particles.velocity,
                  nullptr,
                  arrays.after_pressure,
                  arrays.transfer_buffers
  )
                  .has_value());

  // Every buffer holds the byte 0xA5 in every entry; material 1's buffer is then the one a wrong stage would write.
  std::vector<Buffer<GridAtParticle>> buffers;
  for (std::size_t material = 0; material < 3; ++material) {
    auto buffer = BuildBuffer<GridAtParticle>(RunOn::kCpu, kMaskParticleCount);
    ASSERT_TRUE(buffer.has_value());
    std::ranges::fill(
        std::as_writable_bytes(std::span<GridAtParticle>(buffer->data(), kMaskParticleCount)),
        std::byte{0xA5}
    );
    buffers.push_back(*std::move(buffer));
  }
  const GridToParticlesInputs call_inputs = {
      .grid = staggered_grid,
      .blocks = staggered_grid.all_blocks(),
      .particles_try = scene->scene_particles.particles_try,
      .material_is_counted = scene->material_is_counted,
      .before_forces = arrays.before_forces,
      .after_pressure = arrays.after_pressure,
      .grid_from_particles = arrays.grid_from_particles,
      .cell_was_solved = nullptr,
  };

  const std::expected<GridToParticlesResult, TransferFailure> result =
      GridToParticles(call_inputs, buffers, arrays.transfer_buffers);

  ASSERT_TRUE(result.has_value());
  std::uint64_t counted_particle_count = 0;
  for (const std::uint64_t count : result->particle_count_by_reason) {
    counted_particle_count += count;
  }
  EXPECT_EQ(counted_particle_count, 2 * kMaskParticleCount);
  EXPECT_TRUE(ComputeIsEveryEntryWritten(buffers[0], kMaskParticleCount));
  EXPECT_TRUE(ComputeIsFilledWithPattern(buffers[1], kMaskParticleCount));
  EXPECT_TRUE(ComputeIsEveryEntryWritten(buffers[2], kMaskParticleCount));

  // The buffer of an uncounted material may be empty.
  auto empty_buffer = BuildBuffer<GridAtParticle>(RunOn::kCpu, 0);
  ASSERT_TRUE(empty_buffer.has_value());
  buffers[1] = *std::move(empty_buffer);
  const std::expected<GridToParticlesResult, TransferFailure> second_result =
      GridToParticles(call_inputs, buffers, arrays.transfer_buffers);
  ASSERT_TRUE(second_result.has_value());
  EXPECT_EQ(second_result->particle_count_by_reason, result->particle_count_by_reason);
}

SaveGridInputs BuildSaveInputs(const FieldScene& scene, const SolidsAtFaces& solids, grid::CellBlockRange blocks) {
  return {
      .grid = scene.test_grid->grid,
      .blocks = blocks,
      .material_is_counted = scene.material_is_counted,
      .grid_from_particles = scene.face_values.grid_from_particles,
      .solids = solids,
  };
}

// Saves the after-pressure snapshot of `scene` again, over every block, in the try of its grid_from_particles.
bool ApplyAfterPressureAgain(FieldScene& scene) {
  const SaveGridInputs inputs =
      BuildSaveInputs(scene, scene.scene_arrays.solids_at_end, scene.test_grid->grid.all_blocks());
  return SaveGridAfterPressure(
             inputs,
             scene.velocity_after_pressure,
             nullptr,
             scene.scene_arrays.after_pressure,
             scene.scene_arrays.transfer_buffers
  )
      .has_value();
}

// Saves the snapshot before the forces again, as ApplyAfterPressureAgain.
bool ApplyBeforeForcesAgain(FieldScene& scene) {
  const SaveGridInputs inputs =
      BuildSaveInputs(scene, scene.scene_arrays.solids_at_start, scene.test_grid->grid.all_blocks());
  return SaveGridBeforeForces(inputs, scene.scene_arrays.before_forces, scene.scene_arrays.transfer_buffers)
      .has_value();
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(GridToParticles, AfterFailedSnapshot_IsWrongStageOrder) {
  const FieldCase field_case = BuildFieldCases()[0];
  auto built = BuildCaseScene(field_case, ComputeLinearFieldVector(field_case.position), ComputeLinearField);
  ASSERT_TRUE(built.has_value());
  FieldScene& scene = *built;
  const auto run_stage = [&] {
    return ApplyStageToBlockOf(scene, field_case.position);
  };
  ASSERT_TRUE(run_stage().has_value());

  // A failed snapshot sets its step try to 0: the range reaches one block past the grid.
  const grid::CellBlockRange all_blocks = scene.test_grid->grid.all_blocks();
  const grid::CellBlockRange past_the_end = {.first_block = 0, .block_count = all_blocks.block_count + 1};
  const std::expected<void, TransferFailure> failed = SaveGridAfterPressure(
      BuildSaveInputs(scene, scene.scene_arrays.solids_at_end, past_the_end),
      scene.velocity_after_pressure,
      nullptr,
      scene.scene_arrays.after_pressure,
      scene.scene_arrays.transfer_buffers
  );
  ASSERT_FALSE(failed.has_value());
  EXPECT_EQ(failed.error().error, TransferError::kBadInput);
  EXPECT_EQ(scene.scene_arrays.after_pressure.step_try, 0U);
  const std::expected<GridToParticlesResult, TransferFailure> after_failure = run_stage();
  ASSERT_FALSE(after_failure.has_value());
  EXPECT_EQ(after_failure.error().error, TransferError::kWrongStageOrder);

  // Saved again in try 1, it works; saved in try 2 while the snapshot before the forces is in try 1, it does not.
  ASSERT_TRUE(ApplyAfterPressureAgain(scene));
  ASSERT_TRUE(run_stage().has_value());
  scene.face_values.grid_from_particles.step_try = 2;
  ASSERT_TRUE(ApplyAfterPressureAgain(scene));
  const std::expected<GridToParticlesResult, TransferFailure> after_try_2 = run_stage();
  ASSERT_FALSE(after_try_2.has_value());
  EXPECT_EQ(after_try_2.error().error, TransferError::kWrongStageOrder);

  // Both in try 2 works; before the forces in try 2 and after pressure in try 1 does not.
  ASSERT_TRUE(ApplyBeforeForcesAgain(scene));
  ASSERT_TRUE(run_stage().has_value());
  scene.face_values.grid_from_particles.step_try = 1;
  ASSERT_TRUE(ApplyAfterPressureAgain(scene));
  const std::expected<GridToParticlesResult, TransferFailure> before_try_2 = run_stage();
  ASSERT_FALSE(before_try_2.has_value());
  EXPECT_EQ(before_try_2.error().error, TransferError::kWrongStageOrder);

  // Both in try 1 works. Both with step try 0 are equal and still do not work: no snapshot was saved.
  ASSERT_TRUE(ApplyBeforeForcesAgain(scene));
  ASSERT_TRUE(run_stage().has_value());
  scene.scene_arrays.before_forces.step_try = 0;
  scene.scene_arrays.after_pressure.step_try = 0;
  const std::expected<GridToParticlesResult, TransferFailure> both_try_0 = run_stage();
  ASSERT_FALSE(both_try_0.has_value());
  EXPECT_EQ(both_try_0.error().error, TransferError::kWrongStageOrder);
  scene.scene_arrays.before_forces.step_try = 1;
  scene.scene_arrays.after_pressure.step_try = 1;
  ASSERT_TRUE(run_stage().has_value());

  // Before the forces with step try 0 does not work, and the order comes before the set.
  scene.scene_arrays.before_forces.step_try = 0;
  scene.scene_arrays.after_pressure.material_set = {.lowest_material_index = 1, .counted_material_count = 1};
  const std::expected<GridToParticlesResult, TransferFailure> not_valid = run_stage();
  ASSERT_FALSE(not_valid.has_value());
  EXPECT_EQ(not_valid.error().error, TransferError::kWrongStageOrder);
  scene.scene_arrays.before_forces.step_try = 1;
  const std::expected<GridToParticlesResult, TransferFailure> other_set = run_stage();
  ASSERT_FALSE(other_set.has_value());
  EXPECT_EQ(other_set.error().error, TransferError::kWrongMaterialSet);
  EXPECT_EQ(other_set.error().magnitude, 1.0);
}

// The three tests below change only `grid_from_particles` of a scene whose snapshots are valid and of one try, so a
// failure can come from no other input.
std::optional<FieldScene> BuildSceneWithValidSnapshots(const FieldCase& field_case) {
  return BuildCaseScene(field_case, ComputeLinearFieldVector(field_case.position), ComputeLinearField);
}

TEST(GridToParticles, GridFromParticlesOfAnotherTry_IsWrongStageOrder) {
  const FieldCase field_case = BuildFieldCases()[0];
  auto built = BuildSceneWithValidSnapshots(field_case);
  ASSERT_TRUE(built.has_value());
  FieldScene& scene = *built;
  ASSERT_TRUE(ApplyStageToBlockOf(scene, field_case.position).has_value());
  ASSERT_EQ(scene.scene_arrays.before_forces.step_try, scene.face_values.grid_from_particles.step_try);

  for (const std::uint64_t other_try : {std::uint64_t{0}, scene.scene_arrays.before_forces.step_try + 1}) {
    scene.face_values.grid_from_particles.step_try = other_try;
    const std::expected<GridToParticlesResult, TransferFailure> result =
        ApplyStageToBlockOf(scene, field_case.position);
    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(result.error().error, TransferError::kWrongStageOrder);
  }
}

TEST(GridToParticles, GridFromParticlesOfAnotherSet_IsWrongMaterialSet) {
  const FieldCase field_case = BuildFieldCases()[0];
  auto built = BuildSceneWithValidSnapshots(field_case);
  ASSERT_TRUE(built.has_value());
  FieldScene& scene = *built;
  ASSERT_TRUE(ApplyStageToBlockOf(scene, field_case.position).has_value());

  scene.face_values.grid_from_particles.material_set = {.lowest_material_index = 1, .counted_material_count = 1};
  const std::expected<GridToParticlesResult, TransferFailure> result = ApplyStageToBlockOf(scene, field_case.position);
  ASSERT_FALSE(result.has_value());
  EXPECT_EQ(result.error().error, TransferError::kWrongMaterialSet);
  EXPECT_EQ(result.error().magnitude, 1.0);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): each GoogleTest check expands to a branch.
TEST(GridToParticles, GridFromParticlesOfAnotherGrid_IsWrongGridVersion) {
  const FieldCase field_case = BuildFieldCases()[0];
  auto built = BuildSceneWithValidSnapshots(field_case);
  ASSERT_TRUE(built.has_value());
  FieldScene& scene = *built;
  GridFromParticles& grid_from_particles = scene.face_values.grid_from_particles;
  ASSERT_TRUE(ApplyStageToBlockOf(scene, field_case.position).has_value());

  // The version written on the struct.
  const grid::GridVersion bound_version = grid_from_particles.grid_version;
  grid_from_particles.grid_version = {.value = bound_version.value + 1};
  const std::expected<GridToParticlesResult, TransferFailure> other_version =
      ApplyStageToBlockOf(scene, field_case.position);
  ASSERT_FALSE(other_version.has_value());
  EXPECT_EQ(other_version.error().error, TransferError::kWrongGridVersion);
  grid_from_particles.grid_version = bound_version;
  ASSERT_TRUE(ApplyStageToBlockOf(scene, field_case.position).has_value());

  // The sides array bound to no grid (a moved-from array holds version 0): the only array the call reads from it.
  {
    grid::FaceValues<SidesAtFace> taken = std::move(grid_from_particles.sides_reaching);
    const std::expected<GridToParticlesResult, TransferFailure> unbound =
        ApplyStageToBlockOf(scene, field_case.position);
    ASSERT_FALSE(unbound.has_value());
    EXPECT_EQ(unbound.error().error, TransferError::kWrongGridVersion);
    grid_from_particles.sides_reaching = std::move(taken);
  }
  ASSERT_TRUE(ApplyStageToBlockOf(scene, field_case.position).has_value());

  // The sides array bound to a grid of another block count: the version number is the same.
  auto one_layer = BuildOneLayerGrid(RunOn::kCpu);
  ASSERT_TRUE(one_layer.has_value());
  ASSERT_TRUE(grid::ApplyGridVersion(grid_from_particles.sides_reaching, one_layer->grid).has_value());
  const std::expected<GridToParticlesResult, TransferFailure> other_block_count =
      ApplyStageToBlockOf(scene, field_case.position);
  ASSERT_FALSE(other_block_count.has_value());
  EXPECT_EQ(other_block_count.error().error, TransferError::kWrongGridVersion);
  ASSERT_TRUE(grid::ApplyGridVersion(grid_from_particles.sides_reaching, scene.test_grid->grid).has_value());
  EXPECT_TRUE(ApplyStageToBlockOf(scene, field_case.position).has_value());
}

}  // namespace
}  // namespace fluidity::transfer
