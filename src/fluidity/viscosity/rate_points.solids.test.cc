// Units of the near material faces and the free solids in the rate points of BuildRatePoints and in the passes: a
// liquid block in air whose bottom cell layer is a springy material (its faces are near faces) and which holds a free
// box, both moving with a rigid field. Rigid motion must give every rate point the rate 0, and the stick at the
// layer's top plane must take the material's surface at half a cell width.
//
// The scene: LiquidBlockInAirSettings, kSameSize, n 8, w = 1/8 m, liquid [1/4, 3/4]^3. The layer is z in [1/4, 3/8];
// every face of it within kFitReach of a liquid cell is a near face. The free box is 0.125 m wide at (0.4375, 0.4375,
// 0.5625): its planes are on the 1/8 lattice, above the layer.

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
#include <utility>
#include <vector>

#include "fluidity/base/axis.h"
#include "fluidity/base/buffer.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/testing/held_values.h"
#include "fluidity/viscosity/deformation_rate.h"
#include "fluidity/viscosity/fitted_change.h"
#include "fluidity/viscosity/rate_point_steps.h"
#include "fluidity/viscosity/testing/rate_point_fixture.h"
#include "fluidity/viscosity/testing/viscosity_scenes.h"
#include "fluidity/viscosity/viscosity_buffers.h"
#include "fluidity/viscosity/viscosity_error.h"
#include "fluidity/viscosity/viscosity_passes.h"

namespace fluidity::viscosity {
namespace {

using testing::RatePointFixture;

// NOLINTBEGIN(readability-function-cognitive-complexity): a test expands one branch for each EXPECT_ macro.

constexpr double kCellWidth = 0.125;  // m, 1/8.
constexpr double kLayerTop = 0.375;  // m, the layer's top plane.
constexpr double kLayerBottom = 0.25;  // m.
constexpr std::uint32_t kBoxSolidEntry = 1;  // The domain box is solid 0.
constexpr std::int32_t kBoxSolidIndex = 1;  // kBoxSolidEntry as the index a rate point stores.

using VelocityFunction = Vec3 (*)(Vec3 position);

Vec3 ComputeTranslation(Vec3 /*position*/) {
  return {.x = 0.3, .y = -0.2, .z = 0.1};
}

// A turn about the origin, with all three components so that every torque arm counts: rad/s.
constexpr Vec3 kTurn = {.x = 0.3, .y = 0.5, .z = 0.8};

Vec3 ComputeRotation(Vec3 position) {
  return math::Cross(kTurn, position);
}

// The free box at rest: 0.125 m wide.
contact::Box BuildFreeBox() {
  return {
      .center = {.x = 0.4375, .y = 0.4375, .z = 0.5625},
      .axes = {.xx = 1.0, .xy = 0.0, .xz = 0.0, .yx = 0.0, .yy = 1.0, .yz = 0.0, .zx = 0.0, .zy = 0.0, .zz = 1.0},
      .half_size = {.x = 0.0625, .y = 0.0625, .z = 0.0625},
  };
}

// The faces of the layer that are near faces: the face pieces whose centre is in z [kLayerBottom, kLayerTop] and within
// kFitReach cell widths of the centre of a liquid cell, ascending by face place.
std::vector<grid::FacePlaceIndex> FindLayerFaces(const RatePointFixture& fixture) {
  const grid::GridTables tables = fixture.staggered_grid().tables(RunOn::kCpu);
  std::vector<Vec3> liquid_centres;
  const std::uint32_t cell_places = tables.block_count * static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
  for (std::uint32_t place = 0; place < cell_places; ++place) {
    const grid::CellPlaceIndex cell{.value = place};
    if (grid::ComputeIsActiveCellPlace(tables, cell)
        && fixture.geometry.cells->data()[place].content == pressure::CellContent::kLiquid) {
      liquid_centres.push_back(grid::ComputeCellCenter(tables, cell));
    }
  }
  std::vector<grid::FacePlaceIndex> layer_faces;
  const std::uint32_t face_places = tables.block_count * static_cast<std::uint32_t>(grid::kFacePlacesPerBlock);
  const double reach = kFitReach * kCellWidth;
  for (std::uint32_t place = 0; place < face_places; ++place) {
    if (tables.face_piece_kinds[place] == grid::FacePieceKind::kNotAPiece) {
      continue;
    }
    const Vec3 centre = grid::ComputeFacePosition(tables, grid::FacePlaceIndex{.value = place});
    if (centre.z < kLayerBottom || centre.z > kLayerTop) {
      continue;
    }
    const bool is_near_liquid = std::ranges::any_of(liquid_centres, [&](Vec3 liquid) {
      return std::abs(centre.x - liquid.x) <= reach && std::abs(centre.y - liquid.y) <= reach
          && std::abs(centre.z - liquid.z) <= reach;
    });
    if (is_near_liquid) {
      layer_faces.push_back(grid::FacePlaceIndex{.value = place});
    }
  }
  return layer_faces;
}

// The scene of the units, with a rigid field that its liquid, its layer and its box all move with.
struct SolidsScene {
  std::unique_ptr<RatePointFixture> fixture;
  std::vector<grid::FacePlaceIndex> layer_faces;
  std::optional<pressure::HeldFaceValues<double>> velocity;  // The rigid field at every face place, m/s.
  std::vector<double> material_face_velocity;  // The rigid field at every near face, m/s.
  std::vector<double> free_solid_motion;  // V, Omega of the box.
};

// Builds the scene, with the springy layer when `has_layer`, and gives it the rigid field `field` with rotation
// `angular_velocity` (rad/s) about the origin. A box of origin o moves at V = Omega x o with the turn Omega.
std::optional<SolidsScene> BuildSolidsScene(VelocityFunction field, Vec3 angular_velocity, bool has_layer) {
  SolidsScene scene;
  scene.fixture = testing::BuildRatePointFixture(
      testing::LiquidBlockInAirSettings{.layout = testing::SceneLayout::kSameSize, .n = 8, .solids = {BuildFreeBox()}}
  );
  if (scene.fixture == nullptr) {
    return std::nullopt;
  }
  RatePointFixture& fixture = *scene.fixture;
  const grid::GridTables tables = fixture.staggered_grid().tables(RunOn::kCpu);
  if (has_layer) {
    scene.layer_faces = FindLayerFaces(fixture);
  }
  const Vec3 box_origin = BuildFreeBox().center;
  const Vec3 box_linear_velocity = field(box_origin);
  testing::ViscousScene& viscous = *fixture.scene;
  viscous.free_solids = {
      {
          .mass = 1.0,
          .inertia_at_start =
              {.xx = 1.0, .xy = 0.0, .xz = 0.0, .yx = 0.0, .yy = 1.0, .yz = 0.0, .zx = 0.0, .zy = 0.0, .zz = 1.0},
          .origin_at_start = box_origin,
          .solid_entry = kBoxSolidEntry,
      },
  };
  scene.free_solid_motion = {
      box_linear_velocity.x,
      box_linear_velocity.y,
      box_linear_velocity.z,
      angular_velocity.x,
      angular_velocity.y,
      angular_velocity.z,
  };
  viscous.free_solid_motion_before_pressure = scene.free_solid_motion;
  scene.velocity = pressure::BuildHeldFaceValues<double>(fixture.staggered_grid(), 0.0);
  if (!scene.velocity.has_value()) {
    return std::nullopt;
  }
  const std::uint32_t face_places = tables.block_count * static_cast<std::uint32_t>(grid::kFacePlacesPerBlock);
  for (std::uint32_t place = 0; place < face_places; ++place) {
    if (tables.face_piece_kinds[place] == grid::FacePieceKind::kNotAPiece) {
      continue;
    }
    const grid::FacePlaceIndex face{.value = place};
    const double along_axis =
        math::ComputeAlongAxis(field(grid::ComputeFacePosition(tables, face)), grid::ToAxis(face));
    scene.velocity->values.data()[place] = along_axis;
    fixture.velocity_before_pressure().data()[place] = along_axis;
  }
  // A face on the box moves with it: the solid flow through it is area x the box's velocity along its axis.
  const contact::Solid& box_solid = viscous.solids[kBoxSolidEntry];
  for (std::uint32_t place = 0; place < face_places; ++place) {
    if (tables.face_piece_kinds[place] == grid::FacePieceKind::kNotAPiece) {
      continue;
    }
    const grid::FacePlaceIndex face{.value = place};
    const Vec3 centre = grid::ComputeFacePosition(tables, face);
    const double distance = contact::ComputeDistanceToSolid(box_solid, box_solid.pose_at_step_start, centre).distance;
    if (std::abs(distance) <= 1e-9) {
      const double along_axis = math::ComputeAlongAxis(field(centre), grid::ToAxis(face));
      pressure::ToPressureArrays(fixture.pressure_buffers()).face_piece_geometry.data()[place].solid_volume_rate =
          grid::ComputeFaceArea(tables, face) * along_axis;
    }
  }
  for (const grid::FacePlaceIndex face : scene.layer_faces) {
    viscous.material_faces.push_back({
        .face_piece_index = face,
        .material_set = 0,
        .face_mass = 1.0,
        .velocity_before_pressure = scene.velocity->values.data()[face.value],
    });
    scene.material_face_velocity.push_back(scene.velocity->values.data()[face.value]);
  }
  testing::HeldBufferLimits limits;
  limits.max_solids = static_cast<std::uint32_t>(viscous.solids.size());
  limits.max_material_faces = static_cast<std::uint32_t>(viscous.material_faces.size());
  limits.max_free_solids = 1;
  std::optional<testing::HeldBuffers> buffers = testing::BuildHeldBuffers(fixture.staggered_grid(), limits);
  if (!buffers.has_value()) {
    return std::nullopt;
  }
  // The old buffers go first: they live in the old memory.
  fixture.held_buffers.buffers.reset();
  fixture.held_buffers.run_memory.reset();
  fixture.held_buffers = std::move(*buffers);
  return scene;
}

// The largest |scaled rate + scale x rate_from_solids| over the rate points, from the point pass with the rigid
// velocities of the liquid faces, the near faces and the box. The scaled rates carry the scale sqrt(dt W), so a rate of
// 0 is 0 whatever the scale.
double FindLargestRate(SolidsScene& scene) {
  RatePointFixture& fixture = *scene.fixture;
  if (!testing::ApplyRatePointsAndWorkArrays(fixture).has_value()) {
    ADD_FAILURE() << "BuildRatePoints failed";
    return -1.0;
  }
  if (!scene.velocity.has_value()) {
    ADD_FAILURE() << "no velocity";
    return -1.0;
  }
  std::expected<Buffer<double>, BufferError> material_velocity =
      BuildBuffer<double>(RunOn::kCpu, scene.material_face_velocity.size());
  std::expected<Buffer<double>, BufferError> motion = BuildBuffer<double>(RunOn::kCpu, scene.free_solid_motion.size());
  if (!material_velocity.has_value() || !motion.has_value()) {
    ADD_FAILURE() << "buffers";
    return -1.0;
  }
  std::ranges::copy(scene.material_face_velocity, material_velocity->data());
  std::ranges::copy(scene.free_solid_motion, motion->data());
  const std::expected<void, ViscosityFailure> computed = ComputeScaledPointRates(
      fixture.buffers(),
      scene.velocity->values,
      scene.material_face_velocity.empty() ? nullptr : &*material_velocity,
      &*motion
  );
  if (!computed.has_value()) {
    ADD_FAILURE() << "ComputeScaledPointRates failed, error " << static_cast<int>(computed.error().error);
    return -1.0;
  }
  const ViscosityArrays& arrays = fixture.buffers().arrays();
  double largest = 0.0;
  for (std::int32_t index = 0; index < fixture.buffers().rate_point_count(); ++index) {
    const DeformationRatePoint& point = arrays.points.data()[index];
    const double scale = std::sqrt(fixture.buffers().rate_point_step_duration() * point.point_weight);
    const double rate = std::abs(arrays.point_rate.data()[index] + (scale * point.rate_from_solids));
    largest = std::max(largest, rate);
  }
  return largest;
}

TEST(BuildRatePoints, RigidTranslationWithLayerAndBox_EveryRateZero) {
  std::optional<SolidsScene> scene = BuildSolidsScene(ComputeTranslation, {.x = 0.0, .y = 0.0, .z = 0.0}, true);
  ASSERT_TRUE(scene.has_value());
  EXPECT_FALSE(scene->layer_faces.empty());
  EXPECT_LT(FindLargestRate(*scene), 1e-12);
  // The scene reads both: some point has a coefficient on a near face, some stores the box.
  const ViscosityArrays& arrays = scene->fixture->buffers().arrays();
  bool has_near_face_entry = false;
  for (std::int32_t entry = 0; entry < scene->fixture->buffers().rate_coefficient_count(); ++entry) {
    has_near_face_entry =
        has_near_face_entry || arrays.coefficients.data()[entry].face_piece_index.value >= kFirstMaterialUnknown;
  }
  bool has_box_point = false;
  for (std::int32_t point = 0; point < scene->fixture->buffers().rate_point_count(); ++point) {
    has_box_point = has_box_point || arrays.solid_index_of_point.data()[point] == kBoxSolidIndex;
  }
  EXPECT_TRUE(has_near_face_entry);
  EXPECT_TRUE(has_box_point);
}

TEST(BuildRatePoints, RigidRotationWithBox_EveryRateZero) {
  std::optional<SolidsScene> scene = BuildSolidsScene(ComputeRotation, kTurn, false);
  ASSERT_TRUE(scene.has_value());
  EXPECT_LT(FindLargestRate(*scene), 1e-12);
  int box_point_count = 0;
  const ViscosityArrays& arrays = scene->fixture->buffers().arrays();
  for (std::int32_t point = 0; point < scene->fixture->buffers().rate_point_count(); ++point) {
    box_point_count += arrays.solid_index_of_point.data()[point] == kBoxSolidIndex ? 1 : 0;
  }
  EXPECT_GT(box_point_count, 0);
}

// The torque arm of a free solid's coefficient runs from its origin to the point Q of the stick, not to the centre of
// the face. Every edge point that stores the box has R . xi equal to the sum, over its derivatives that stick to the
// box, of minus the stick coefficient times the box's velocity along the derivative's axis at Q (ComputeSolidVelocity
// at the result's Q, which the steps give).
TEST(BuildRatePoints, TorqueArmOfTheBox_RunsFromTheOriginToTheStickPoint) {
  std::optional<SolidsScene> scene = BuildSolidsScene(ComputeRotation, kTurn, false);
  ASSERT_TRUE(scene.has_value());
  RatePointFixture& fixture = *scene->fixture;
  // The contact solid moves as the free solid does, so that ComputeSolidVelocity at Q is R . xi.
  contact::Solid& box_solid = fixture.scene->solids[kBoxSolidEntry];
  box_solid.motion = {
      .linear_velocity =
          {.x = scene->free_solid_motion[0], .y = scene->free_solid_motion[1], .z = scene->free_solid_motion[2]},
      .angular_velocity =
          {.x = scene->free_solid_motion[3], .y = scene->free_solid_motion[4], .z = scene->free_solid_motion[5]},
  };
  std::vector<double> cell_viscosity;
  const EdgeShearInputs inputs = fixture.ToStepInputs(cell_viscosity);
  const grid::GridTables tables = fixture.staggered_grid().tables(RunOn::kCpu);
  const std::uint32_t cell_places = tables.block_count * static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
  int checked_point_count = 0;
  for (std::uint32_t place = 0; place < cell_places; ++place) {
    const grid::CellPlaceIndex cell{.value = place};
    if (!grid::ComputeIsActiveCellPlace(tables, cell) || !(fixture.geometry.cells->data()[place].filled_volume > 0.0)) {
      continue;
    }
    for (int pair_number = 0; pair_number < 3; ++pair_number) {
      const Axis first_axis = pair_number == 2 ? Axis::kY : Axis::kX;
      const Axis second_axis = pair_number == 0 ? Axis::kY : Axis::kZ;
      for (int corner = 0; corner < 4; ++corner) {
        const EdgeShearPoint built = BuildEdgeShearPoint(inputs, cell, first_axis, second_axis, corner);
        if (!built.is_made || built.solid.solid_index != kBoxSolidIndex) {
          continue;
        }
        const EdgeFrame frame = FindEdgeFrame(inputs, cell, first_axis, second_axis, corner);
        double expected = 0.0;
        for (const Axis axis : {first_axis, second_axis}) {
          const EdgeDerivativeResult result = ComputeEdgeDerivative(inputs, frame, axis);
          if (result.solid_index == kBoxSolidIndex) {
            expected += -result.coefficient * math::ComputeAlongAxis(result.velocity, axis);
          }
        }
        double actual = 0.0;
        for (int value = 0; value < kSolidCoefficientCount; ++value) {
          actual += built.solid.coefficients[value] * scene->free_solid_motion[static_cast<std::size_t>(value)];
        }
        EXPECT_NEAR(actual, expected, 1e-12);
        ++checked_point_count;
      }
    }
  }
  EXPECT_GT(checked_point_count, 0);
}

TEST(BuildRatePoints, LayerInterface_StickAtHalfWidth) {
  std::optional<SolidsScene> scene = BuildSolidsScene(ComputeTranslation, {.x = 0.0, .y = 0.0, .z = 0.0}, true);
  ASSERT_TRUE(scene.has_value());
  ASSERT_TRUE(testing::ApplyRatePointsAndWorkArrays(*scene->fixture).has_value());
  const RatePointsSnapshot snapshot = ReadRatePoints(scene->fixture->buffers());
  // d = w / 2, so the coefficients on the liquid face and on the near face's unknown are +-0.5 / d = +-8 1/m, not the
  // +-0.5 / w = +-4 of a solved pair face.
  const double stick_coefficient = 0.5 / (0.5 * kCellWidth);
  int stick_point_count = 0;
  for (const DeformationRatePoint& point : snapshot.points) {
    for (std::int32_t entry = 0; entry < point.coefficient_count; ++entry) {
      const FaceCoefficient& near_entry =
          snapshot.coefficients[static_cast<std::size_t>(point.first_coefficient) + static_cast<std::size_t>(entry)];
      if (near_entry.face_piece_index.value < kFirstMaterialUnknown) {
        continue;
      }
      ++stick_point_count;
      EXPECT_NEAR(std::abs(near_entry.coefficient), stick_coefficient, 1e-12);
      // The liquid face of the same derivative carries the opposite coefficient, and no entry of the point is 4.
      bool has_opposite = false;
      for (std::int32_t other = 0; other < point.coefficient_count; ++other) {
        const FaceCoefficient& liquid_entry =
            snapshot.coefficients[static_cast<std::size_t>(point.first_coefficient) + static_cast<std::size_t>(other)];
        has_opposite = has_opposite
            || (liquid_entry.face_piece_index.value < kFirstMaterialUnknown
                && std::abs(liquid_entry.coefficient + near_entry.coefficient) < 1e-12);
      }
      EXPECT_TRUE(has_opposite);
    }
  }
  EXPECT_GT(stick_point_count, 0);
}

// The face pass of the material faces and the free solid, and the power lost, on the scene of the units.
// With the liquid at rest and the first near face at velocity 1 m/s, its momentum is its face mass plus the sum of the
// squares of the stored coefficients on its unknown (each point that reads it has rate coefficient x 1, and the face
// adds the coefficient times that rate); the second near face reads only its own mass x 0 plus the terms of the points
// it shares, and the free solid, at rest, has momentum 0 plus the stored R of each point times the point's rate (0,
// since no point that stores the box reads the near face).
TEST(ComputeMomentumFromVelocity, UnitNearFaceVelocity_GivesMassPlusSquaredCoefficients) {
  std::optional<SolidsScene> scene = BuildSolidsScene(ComputeTranslation, {.x = 0.0, .y = 0.0, .z = 0.0}, true);
  ASSERT_TRUE(scene.has_value());
  RatePointFixture& fixture = *scene->fixture;
  ASSERT_TRUE(testing::ApplyRatePointsAndWorkArrays(fixture).has_value());
  const ViscosityArrays& arrays = fixture.buffers().arrays();
  // The first near face that some point reads.
  std::uint32_t read_unknown = kFirstMaterialUnknown;
  double squared_sum = 0.0;
  for (std::int32_t entry = 0; entry < fixture.buffers().rate_coefficient_count(); ++entry) {
    const std::uint32_t named = arrays.coefficients.data()[entry].face_piece_index.value;
    if (named >= kFirstMaterialUnknown && (read_unknown == kFirstMaterialUnknown || named < read_unknown)) {
      read_unknown = named;
    }
  }
  ASSERT_LT(read_unknown, kFirstMaterialUnknown + scene->material_face_velocity.size());
  for (std::int32_t entry = 0; entry < fixture.buffers().rate_coefficient_count(); ++entry) {
    const FaceCoefficient& stored = arrays.coefficients.data()[entry];
    if (stored.face_piece_index.value == read_unknown) {
      squared_sum += stored.coefficient * stored.coefficient;
    }
  }
  std::expected<Buffer<double>, BufferError> material_velocity =
      BuildBuffer<double>(RunOn::kCpu, scene->material_face_velocity.size());
  std::expected<Buffer<double>, BufferError> material_momentum =
      BuildBuffer<double>(RunOn::kCpu, scene->material_face_velocity.size());
  std::expected<Buffer<double>, BufferError> motion = BuildBuffer<double>(RunOn::kCpu, 6);
  std::expected<Buffer<double>, BufferError> solid_momentum = BuildBuffer<double>(RunOn::kCpu, 6);
  ASSERT_TRUE(
      material_velocity.has_value() && material_momentum.has_value() && motion.has_value() && solid_momentum.has_value()
  );
  const std::size_t unknown = read_unknown - kFirstMaterialUnknown;
  material_velocity->data()[unknown] = 1.0;
  std::optional<pressure::HeldFaceValues<double>> at_rest =
      pressure::BuildHeldFaceValues<double>(fixture.staggered_grid(), 0.0);
  std::optional<pressure::HeldFaceValues<double>> momentum =
      pressure::BuildHeldFaceValues<double>(fixture.staggered_grid(), 0.0);
  ASSERT_TRUE(at_rest.has_value() && momentum.has_value());
  const std::expected<void, ViscosityFailure> applied = ComputeMomentumFromVelocity(
      fixture.buffers(),
      at_rest->values,
      &*material_velocity,
      &*motion,
      momentum->values,
      &*material_momentum,
      &*solid_momentum
  );
  ASSERT_TRUE(applied.has_value());
  EXPECT_NEAR(material_momentum->data()[unknown], 1.0 + squared_sum, 1e-12);
  EXPECT_GT(squared_sum, 0.0);
  for (std::size_t other = 0; other < scene->material_face_velocity.size(); ++other) {
    if (other != unknown) {
      // Another near face is touched only through a point that reads both.
      EXPECT_LT(std::abs(material_momentum->data()[other]), 1.0 + squared_sum);
    }
  }
  for (int value = 0; value < 6; ++value) {
    EXPECT_NEAR(solid_momentum->data()[value], 0.0, 1e-12);
  }
  // The power lost with the near face at 1 m/s against the liquid at rest differs from the one with every near face and
  // the box at rest, which keeps the part g of the moving box.
  const std::expected<double, ViscosityFailure> moving = ComputePowerLostToViscosity(
      fixture.buffers(),
      at_rest->values,
      std::span<const double>(material_velocity->data(), material_velocity->size()),
      std::span<const double>(motion->data(), motion->size())
  );
  ASSERT_TRUE(moving.has_value());
  EXPECT_GT(*moving, 0.0);
  const std::vector<double> still(scene->material_face_velocity.size(), 0.0);
  const std::vector<double> box_still(6, 0.0);
  const std::expected<double, ViscosityFailure> resting =
      ComputePowerLostToViscosity(fixture.buffers(), at_rest->values, still, box_still);
  ASSERT_TRUE(resting.has_value());
  EXPECT_GE(*resting, 0.0);  // The box and the faces on it are moving in g, so it is not 0.
  EXPECT_NE(*resting, *moving);
  // Arrays of another size than the rate points hold are kBadInput.
  const std::vector<double> too_few(1, 0.0);
  const std::expected<double, ViscosityFailure> wrong =
      ComputePowerLostToViscosity(fixture.buffers(), at_rest->values, too_few, box_still);
  ASSERT_FALSE(wrong.has_value());
  EXPECT_EQ(wrong.error().error, ViscosityError::kBadInput);
}

// Ruling 92 (a): a near material face that blocks only part of its piece makes the cells it joins crossed, because
// ComputeIsEdgeCellCrossed reads only the pressure geometry: the open area share of the piece lies between 0 and 1. The
// edge points at those cells are then fitted points, and no edge point applies (m2) at such a face (the builder's
// choice; an owner item). A fully blocked face (open area 0) is closed and crosses nothing.
TEST(BuildRatePoints, PartlyBlockingNearFace_CrossesItsCells) {
  std::optional<SolidsScene> scene = BuildSolidsScene(ComputeTranslation, {.x = 0.0, .y = 0.0, .z = 0.0}, true);
  ASSERT_TRUE(scene.has_value());
  RatePointFixture& fixture = *scene->fixture;
  const grid::GridTables tables = fixture.staggered_grid().tables(RunOn::kCpu);
  const auto count_crossed_cells = [&] {
    std::vector<double> cell_viscosity;
    const EdgeShearInputs inputs = fixture.ToStepInputs(cell_viscosity);
    int crossed = 0;
    const std::uint32_t cell_places = tables.block_count * static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
    for (std::uint32_t place = 0; place < cell_places; ++place) {
      const grid::CellPlaceIndex cell{.value = place};
      crossed += grid::ComputeIsActiveCellPlace(tables, cell) && ComputeIsEdgeCellCrossed(inputs, cell) ? 1 : 0;
    }
    return crossed;
  };
  const int crossed_before = count_crossed_cells();
  // The first near face that is an open liquid piece: half of it becomes blocked.
  bool is_changed = false;
  for (const grid::FacePlaceIndex face : scene->layer_faces) {
    pressure::FacePieceGeometry& piece =
        pressure::ToPressureArrays(fixture.pressure_buffers()).face_piece_geometry.data()[face.value];
    if (piece.open_area > 0.0 && piece.ends == pressure::FacePieceEnds::kLiquidToLiquid) {
      piece.open_area = 0.5 * grid::ComputeFaceArea(tables, face);
      is_changed = true;
      break;
    }
  }
  ASSERT_TRUE(is_changed);
  EXPECT_GT(count_crossed_cells(), crossed_before);
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::viscosity
