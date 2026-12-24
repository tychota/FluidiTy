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
#include <array>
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

#include "fluidity/base/axis.h"
#include "fluidity/base/buffer.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/touching_cells.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/testing/held_values.h"
#include "fluidity/pressure/viscosity_geometry.h"
#include "fluidity/viscosity/deformation_rate.h"
#include "fluidity/viscosity/fitted_change.h"
#include "fluidity/viscosity/rate_point_steps.h"
#include "fluidity/viscosity/testing/rate_point_fixture.h"
#include "fluidity/viscosity/testing/viscosity_scenes.h"
#include "fluidity/viscosity/viscosity_buffers.h"
#include "fluidity/viscosity/viscosity_error.h"
#include "fluidity/viscosity/viscosity_passes.h"
#include "fluidity/viscosity/viscous_solid_types.h"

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

// The free box of the scene: one cell wide, above the layer, or two cells wide, in the middle of the liquid.
enum class BoxKind : std::uint8_t {
  kOneCell,  // 0.125 m wide at (0.4375, 0.4375, 0.5625). Every point that stores it is at a box edge, where the two
             // derivatives stick to the box and the Omega parts of R cancel.
  kTwoCells,  // 0.25 m wide at (0.5, 0.5, 0.5), planes at 0.375 and 0.625. The face of the box is wider than a cell, so
              // the point Q of a stick is off the centre of the face and R has Omega parts.
  kCornerInCell,  // x and y in [0.375, 0.53125], z in [0.4375, 0.6875], centre (0.453125, 0.453125, 0.5625): its
                  // corner column enters the cell (4, 4, 4) a quarter cell along x and y, and blocks part of the cell's
                  // low x piece. Its z planes are off the cell planes, so the piece's corners at y = 0.5 are inside.
};

// The free box at rest.
contact::Box BuildFreeBox(BoxKind kind) {
  if (kind == BoxKind::kCornerInCell) {
    return {
        .center = {.x = 0.453125, .y = 0.453125, .z = 0.5625},
        .axes = {.xx = 1.0, .xy = 0.0, .xz = 0.0, .yx = 0.0, .yy = 1.0, .yz = 0.0, .zx = 0.0, .zy = 0.0, .zz = 1.0},
        .half_size = {.x = 0.078125, .y = 0.078125, .z = 0.125},
    };
  }
  const bool is_wide = kind == BoxKind::kTwoCells;
  const double half_width = is_wide ? 0.125 : 0.0625;
  return {
      .center = is_wide ? Vec3{.x = 0.5, .y = 0.5, .z = 0.5} : Vec3{.x = 0.4375, .y = 0.4375, .z = 0.5625},
      .axes = {.xx = 1.0, .xy = 0.0, .xz = 0.0, .yx = 0.0, .yy = 1.0, .yz = 0.0, .zx = 0.0, .zy = 0.0, .zz = 1.0},
      .half_size = {.x = half_width, .y = half_width, .z = half_width},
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

// Builds the scene, with the springy layer when `has_layer` and the free box `box_kind`, and gives it the rigid field
// `field` with rotation `angular_velocity` (rad/s) about the origin. A box of origin o moves at V = Omega x o with the
// turn Omega.
std::optional<SolidsScene>
BuildSolidsScene(VelocityFunction field, Vec3 angular_velocity, bool has_layer, BoxKind box_kind = BoxKind::kOneCell) {
  SolidsScene scene;
  scene.fixture = testing::BuildRatePointFixture(
      testing::LiquidBlockInAirSettings{
          .layout = testing::SceneLayout::kSameSize,
          .n = 8,
          .solids = {BuildFreeBox(box_kind)},
      }
  );
  if (scene.fixture == nullptr) {
    return std::nullopt;
  }
  RatePointFixture& fixture = *scene.fixture;
  const grid::GridTables tables = fixture.staggered_grid().tables(RunOn::kCpu);
  if (has_layer) {
    scene.layer_faces = FindLayerFaces(fixture);
  }
  const Vec3 box_origin = BuildFreeBox(box_kind).center;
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

// A rigid turn with a box two cells wide gives every rate point the rate 0 only when the torque arm of R runs from the
// box's origin to the point Q of the stick: the box's points then have Omega parts of R (Q is off the centre of the
// face), and an arm to the centre of the face or to the liquid face breaks the zero.
TEST(BuildRatePoints, RigidRotationWithWideBox_EveryRateZero) {
  std::optional<SolidsScene> scene = BuildSolidsScene(ComputeRotation, kTurn, false, BoxKind::kTwoCells);
  ASSERT_TRUE(scene.has_value());
  EXPECT_LT(FindLargestRate(*scene), 1e-12);
  int box_point_count = 0;
  int turning_point_count = 0;
  const ViscosityArrays& arrays = scene->fixture->buffers().arrays();
  for (std::int32_t point = 0; point < scene->fixture->buffers().rate_point_count(); ++point) {
    if (arrays.solid_index_of_point.data()[point] != kBoxSolidIndex) {
      continue;
    }
    ++box_point_count;
    const double* stored = arrays.solid_point_coefficients.data() + (std::size_t{6} * static_cast<std::size_t>(point));
    turning_point_count += (stored[3] != 0.0 || stored[4] != 0.0 || stored[5] != 0.0) ? 1 : 0;
  }
  EXPECT_GT(box_point_count, 0);
  EXPECT_GT(turning_point_count, 0);
}

// The x stretch point of the cell at `coord` (size level 0) of `scene`, built for that cell alone
// (BuildStretchPointsOfCell on the scene's step inputs, not the whole build, which took about 15 ms more in the debug
// build), with the solid it
// stores beside it. The coefficients are plain: the scale sqrt(dt W) comes later, in the whole build.
struct CellStretchX {
  bool is_built = false;
  DeformationRatePoint point{};
  PointSolid solid{};
};

CellStretchX BuildCellStretchX(const SolidsScene& scene, grid::CellCoord coord) {
  CellStretchX built;
  const RatePointFixture& fixture = *scene.fixture;
  const grid::GridTables tables = fixture.staggered_grid().tables(RunOn::kCpu);
  const grid::CellPlaceIndex cell = grid::FindCellPlace(tables, grid::ToCellId(grid::SizeLevel{0}, coord));
  if (cell.value == grid::kNoIndex) {
    ADD_FAILURE() << "no cell there";
    return built;
  }
  std::vector<double> cell_viscosity;
  const EdgeShearInputs inputs = fixture.ToStepInputs(cell_viscosity);
  std::array<DeformationRatePoint, 3> points{};
  std::array<PointSolid, 3> solids{};
  std::vector<FaceCoefficient> coefficients(static_cast<std::size_t>(ComputeStretchCoefficientCount(inputs, cell)));
  const RatePointItemResult item = BuildStretchPointsOfCell(
      inputs,
      cell,
      cell_viscosity[cell.value],
      {
          .points = points.data(),
          .coefficients = coefficients.data(),
          .first_coefficient = 0,
          .solids = solids.data(),
      }
  );
  if (item.error != ViscosityError::kNone) {
    ADD_FAILURE() << "error " << static_cast<int>(item.error);
    return built;
  }
  built.is_built = true;
  built.point = points[0];
  built.solid = solids[0];
  return built;
}

// A stretch point reads the piece that a free solid closes at the solid's unknown motion, R xi, and not at its motion
// before pressure: the piece's flow is sign x area / open_volume x R(piece centre), which the point stores beside it,
// and rate_from_solids holds nothing of it. The cell (4, 3, 4), on the +x side of the one-cell box, has its low x piece
// on the box at x = 0.5 (sign -1, area w^2, open volume w^3: -1 / w = -8 1/m) and its high x piece open to liquid: R is
// -8 on V_x, and the arm from the box's origin to the piece's centre, (0.0625, 0, 0), lies along the axis, so the
// Omega parts are 0; rate_from_solids is 0 (the translation's flow through the box piece, -8 x 0.3, before).
TEST(BuildRatePoints, FreeBoxClosedPiece_StretchPointStoresTheBoxMotion) {
  const std::optional<SolidsScene> narrow = BuildSolidsScene(ComputeTranslation, {.x = 0.0, .y = 0.0, .z = 0.0}, false);
  ASSERT_TRUE(narrow.has_value());
  const CellStretchX beside_narrow = BuildCellStretchX(*narrow, {.x = 4, .y = 3, .z = 4});
  ASSERT_TRUE(beside_narrow.is_built);
  EXPECT_EQ(beside_narrow.solid.solid_index, kBoxSolidIndex);
  EXPECT_EQ(beside_narrow.point.rate_from_solids, 0.0);
  const std::array<double, 6> narrow_expected = {-8.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  for (std::size_t value = 0; value < narrow_expected.size(); ++value) {
    EXPECT_NEAR(
        beside_narrow.solid.coefficients[value],
        narrow_expected[value],
        1e-15 + (1e-13 * std::abs(narrow_expected[value]))
    ) << "value "
      << value;
  }
}

// The same rule off the box's axis: the cell (5, 3, 3), on the +x side of the wide box, has its low x piece at
// (0.625, 0.4375, 0.4375), arm (0.125, -0.0625, -0.0625) from the origin (0.5, 0.5, 0.5): arm x e_x =
// (0, -0.0625, 0.0625), so R = -8 x (1, 0, 0, 0, -0.0625, 0.0625) = (-8, 0, 0, 0, 0.5, -0.5).
TEST(BuildRatePoints, FreeBoxClosedPieceOffTheAxis_StretchPointStoresTheTurnOfTheArm) {
  const std::optional<SolidsScene> wide = BuildSolidsScene(ComputeRotation, kTurn, false, BoxKind::kTwoCells);
  ASSERT_TRUE(wide.has_value());
  const CellStretchX beside_wide = BuildCellStretchX(*wide, {.x = 5, .y = 3, .z = 3});
  ASSERT_TRUE(beside_wide.is_built);
  EXPECT_EQ(beside_wide.solid.solid_index, kBoxSolidIndex);
  const std::array<double, 6> wide_expected = {-8.0, 0.0, 0.0, 0.0, 0.5, -0.5};
  for (std::size_t value = 0; value < wide_expected.size(); ++value) {
    EXPECT_NEAR(
        beside_wide.solid.coefficients[value],
        wide_expected[value],
        1e-15 + (1e-13 * std::abs(wide_expected[value]))
    ) << "value "
      << value;
  }
}

// A stretch point reads the part of an open piece that a free solid blocks at the solid's unknown motion, R xi, as it
// reads a closed piece, and not at the motion before pressure: the part's flow is sign x blocked_area / open_volume x
// R(piece centre), which the point stores beside it, and rate_from_solids holds nothing of it. The cell (4, 4, 4) of
// the corner box's scene, x, y and z in [0.5, 0.625], holds the box's corner column x and y in [0.5, 0.53125]: open
// volume 15/16 w^3. Its low x piece at x = 0.5 is on the box for y in [0.5, 0.53125], a quarter of its area (sign -1:
// -0.25 w^2 / (15/16 w^3) = -32/15 1/m). The piece's centre (0.5, 0.5625, 0.5625) has the arm (0.046875, 0.109375, 0)
// from the box's origin: arm x e_x = (0, 0, -0.109375), so R = -32/15 x (1, 0, 0, 0, 0, -0.109375) = (-32/15, 0, 0,
// 0, 0, 7/30). The piece's solid flow is the blocked part's at the motion before pressure, 0.25 w^2 x 0.3 m3/s: read
// through rate_from_solids, as the stretch points read it before the rule, it gives -0.64 1/s and no R.
TEST(BuildRatePoints, FreeBoxPartlyBlockedPiece_StretchPointStoresTheBoxMotion) {
  const std::optional<SolidsScene> corner =
      BuildSolidsScene(ComputeTranslation, {.x = 0.0, .y = 0.0, .z = 0.0}, false, BoxKind::kCornerInCell);
  ASSERT_TRUE(corner.has_value());
  const grid::GridTables tables = corner->fixture->staggered_grid().tables(RunOn::kCpu);
  const grid::CellPlaceIndex cell =
      grid::FindCellPlace(tables, grid::ToCellId(grid::SizeLevel{0}, {.x = 4, .y = 4, .z = 4}));
  ASSERT_NE(cell.value, grid::kNoIndex);
  // The cell's low x piece: the X piece whose high end is the cell.
  grid::FacePlaceIndex low_x_piece{.value = grid::kNoIndex};
  const grid::CellFacePieces pieces = grid::FindFacePieces(tables, cell);
  for (int piece_number = 0; piece_number < pieces.count; ++piece_number) {
    const grid::FacePlaceIndex face = pieces.faces[piece_number];
    const bool is_low_x_piece = grid::ToAxis(face) == Axis::kX && grid::FindCellLow(tables, face).value != cell.value;
    if (is_low_x_piece) {
      low_x_piece = face;
    }
  }
  ASSERT_NE(low_x_piece.value, grid::kNoIndex);
  const double piece_area = kCellWidth * kCellWidth;
  pressure::FacePieceGeometry& piece =
      pressure::ToPressureArrays(corner->fixture->pressure_buffers()).face_piece_geometry.data()[low_x_piece.value];
  ASSERT_NEAR(piece.open_area, 0.75 * piece_area, 1e-15 * piece_area);
  const double cell_volume = piece_area * kCellWidth;
  const double open_volume = corner->fixture->geometry.cells->data()[cell.value].open_volume;
  ASSERT_NEAR(open_volume, 0.9375 * cell_volume, 1e-15 * cell_volume);
  const double blocked_volume_rate = 0.25 * piece_area * ComputeTranslation({}).x;
  piece.solid_volume_rate = blocked_volume_rate;
  const CellStretchX beside_corner = BuildCellStretchX(*corner, {.x = 4, .y = 4, .z = 4});
  ASSERT_TRUE(beside_corner.is_built);
  EXPECT_EQ(beside_corner.solid.solid_index, kBoxSolidIndex);
  EXPECT_EQ(beside_corner.point.rate_from_solids, 0.0);
  const std::array<double, 6> corner_expected = {-32.0 / 15.0, 0.0, 0.0, 0.0, 0.0, 7.0 / 30.0};
  for (std::size_t value = 0; value < corner_expected.size(); ++value) {
    EXPECT_NEAR(
        beside_corner.solid.coefficients[value],
        corner_expected[value],
        1e-15 + (1e-13 * std::abs(corner_expected[value]))
    ) << "value "
      << value;
  }
}

// The free solid's momentum with the box moving and the liquid at rest: its mass block times its motion plus, for each
// matrix row, the stored coefficient R of that matrix row times the scaled rate of every point that stores the box. The
// scaled rates are not 0 (the box moves against the liquid), so a missing R^T term or a factor on the mass block shows.
// The expectation is added by hand from the stored arrays, in an order of its own, so it is close to the pass within
// rounding, not equal.
TEST(ComputeMomentumFromVelocity, MovingBox_IsMassTimesMotionPlusRTimesScaledRates) {
  std::optional<SolidsScene> scene = BuildSolidsScene(ComputeRotation, kTurn, false, BoxKind::kTwoCells);
  ASSERT_TRUE(scene.has_value());
  RatePointFixture& fixture = *scene->fixture;
  ASSERT_TRUE(testing::ApplyRatePointsAndWorkArrays(fixture).has_value());
  std::expected<Buffer<double>, BufferError> motion = BuildBuffer<double>(RunOn::kCpu, 6);
  std::expected<Buffer<double>, BufferError> solid_momentum = BuildBuffer<double>(RunOn::kCpu, 6);
  ASSERT_TRUE(motion.has_value() && solid_momentum.has_value());
  std::ranges::copy(scene->free_solid_motion, motion->data());
  std::optional<pressure::HeldFaceValues<double>> at_rest =
      pressure::BuildHeldFaceValues<double>(fixture.staggered_grid(), 0.0);
  std::optional<pressure::HeldFaceValues<double>> momentum =
      pressure::BuildHeldFaceValues<double>(fixture.staggered_grid(), 0.0);
  ASSERT_TRUE(at_rest.has_value() && momentum.has_value());
  const std::expected<void, ViscosityFailure> applied = ComputeMomentumFromVelocity(
      fixture.buffers(),
      at_rest->values,
      nullptr,
      &*motion,
      momentum->values,
      nullptr,
      &*solid_momentum
  );
  ASSERT_TRUE(applied.has_value());
  const ViscosityArrays& arrays = fixture.buffers().arrays();
  // The scene's mass block is the identity: a mass of 1 kg and an inertia of 1 kg m2.
  for (std::size_t matrix_row = 0; matrix_row < 6; ++matrix_row) {
    double expected = scene->free_solid_motion[matrix_row];
    double largest_term = std::abs(expected);
    for (std::int32_t point = 0; point < fixture.buffers().rate_point_count(); ++point) {
      if (arrays.solid_index_of_point.data()[point] == kBoxSolidIndex) {
        const double term = arrays.solid_point_coefficients.data()[(6 * static_cast<std::size_t>(point)) + matrix_row]
            * arrays.point_rate.data()[point];
        expected += term;
        largest_term = std::max(largest_term, std::abs(term));
      }
    }
    EXPECT_NEAR(solid_momentum->data()[matrix_row], expected, 1e-12 * (1.0 + largest_term))
        << "matrix row " << matrix_row;
    // The R terms are a real part of the momentum, not rounding.
    EXPECT_GT(std::abs(expected - scene->free_solid_motion[matrix_row]), 1e-6) << "matrix row " << matrix_row;
  }
}

// The solid terms of a step on hand numbers. Three solids with origins at 0, (1, 0, 0) and (0, 1, 0); solids 1 and 2
// are free with the motions below, solid 0 is fixed.
struct HandSolidTerms {
  std::array<contact::Solid, 3> solids{};
  std::array<FreeSolidForViscousSolve, 2> free_solids{};
  std::array<double, 12> free_solid_motion = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
  EdgeShearInputs inputs{};

  HandSolidTerms() {
    solids[1].pose_at_step_start.origin = {.x = 1.0, .y = 0.0, .z = 0.0};
    solids[2].pose_at_step_start.origin = {.x = 0.0, .y = 1.0, .z = 0.0};
    free_solids[0] = {.mass = 1.0, .origin_at_start = {.x = 1.0, .y = 0.0, .z = 0.0}, .solid_entry = 1};
    free_solids[1] = {.mass = 1.0, .origin_at_start = {.x = 0.0, .y = 1.0, .z = 0.0}, .solid_entry = 2};
    inputs.solids = solids.data();
    inputs.solid_count = 3;
    inputs.records = {
        .free_solids = free_solids.data(),
        .free_solid_count = 2,
        .free_solid_motion_before_pressure = free_solid_motion.data(),
    };
  }
};

// The arm of a free solid's term runs from its origin to the point Q: with the origin (1, 0, 0), Q = (3, 2, 1), axis y,
// coefficient 2 the arm is (2, 2, 1), arm x e_y = (-1, 0, 2), and R = (0, 2, 0, -2, 0, 4). A fixed solid adds its known
// velocity to rate_from_solids and a free one does not.
TEST(ApplySolidTerm, FreeSolid_ArmRunsFromTheOriginToQ) {
  const HandSolidTerms hand;
  SolidTermSet terms;
  double rate_from_solids = 0.5;
  ApplySolidTerm(hand.inputs, 1, 2.0, Axis::kY, {.x = 3.0, .y = 2.0, .z = 1.0}, 7.0, terms, rate_from_solids);
  ASSERT_EQ(terms.count, 1);
  EXPECT_EQ(terms.terms[0].solid_index, 1);
  const std::array<double, 6> expected = {0.0, 2.0, 0.0, -2.0, 0.0, 4.0};
  for (std::size_t value = 0; value < 6; ++value) {
    EXPECT_EQ(terms.terms[0].coefficients[value], expected[value]) << "value " << value;
  }
  EXPECT_EQ(rate_from_solids, 0.5);
  // The same on a fixed solid with the origin at 0: arm (3, 2, 1), arm x e_y = (-1, 0, 3), and its velocity 7 counts.
  ApplySolidTerm(hand.inputs, 0, 2.0, Axis::kY, {.x = 3.0, .y = 2.0, .z = 1.0}, 7.0, terms, rate_from_solids);
  ASSERT_EQ(terms.count, 2);
  const std::array<double, 6> fixed_expected = {0.0, 2.0, 0.0, -2.0, 0.0, 6.0};
  for (std::size_t value = 0; value < 6; ++value) {
    EXPECT_EQ(terms.terms[1].coefficients[value], fixed_expected[value]) << "value " << value;
  }
  EXPECT_EQ(rate_from_solids, 0.5 + 14.0);
}

// A point that reads two solids stores the lower solid index, in either order of arrival, and the other free solid's
// term joins rate_from_solids at its motion before pressure, R . xi; another solid that is not free adds nothing.
TEST(ApplyFinalSolidTerms, TwoFreeSolids_StoreTheLowerAndFoldTheOtherAtItsMotion) {
  const HandSolidTerms hand;
  for (const bool is_higher_first : {false, true}) {
    SolidTermSet terms;
    double rate_from_solids = 0.25;
    const std::array<int, 2> order = is_higher_first ? std::array<int, 2>{2, 1} : std::array<int, 2>{1, 2};
    for (const int solid_index : order) {
      ApplySolidTerm(
          hand.inputs,
          solid_index,
          1.0,
          Axis::kX,
          {.x = 1.0, .y = 1.0, .z = 1.0},
          0.0,
          terms,
          rate_from_solids
      );
    }
    ASSERT_EQ(terms.count, 2);
    ASSERT_FALSE(terms.is_over_full);
    EXPECT_EQ(rate_from_solids, 0.25);
    const PointSolid stored = ApplyFinalSolidTerms(hand.inputs, terms, rate_from_solids);
    EXPECT_EQ(stored.solid_index, 1);
    // Solid 2 (origin (0, 1, 0), Q = (1, 1, 1), axis x): arm (1, 0, 1), arm x e_x = (0, 1, 0), so R = (1, 0, 0, 0, 1,
    // 0) and R . xi = 7 + 11 = 18.
    EXPECT_EQ(rate_from_solids, 0.25 + 18.0);
    EXPECT_EQ(stored.coefficients[0], 1.0);
  }
  // The stored solid is the fixed solid 0, the lowest index, and the free solid 1 is the one the fold adds, in either
  // order of arrival. Solid 1 (origin (1, 0, 0)), Q = (1, 2, 1), axis x: arm (0, 2, 1), arm x e_x = (0, 1, -2), so R =
  // (1, 0, 0, 0, 1, -2) and R . xi = 1 + 5 - 12 = -6, which is not 0: a fold that ran only for a free stored solid
  // would leave rate_from_solids at 0.25.
  for (const bool is_fixed_first : {true, false}) {
    SolidTermSet fixed_stored;
    double rate_from_solids_beside_fixed = 0.25;
    const std::array<int, 2> order = is_fixed_first ? std::array<int, 2>{0, 1} : std::array<int, 2>{1, 0};
    for (const int solid_index : order) {
      ApplySolidTerm(
          hand.inputs,
          solid_index,
          1.0,
          Axis::kX,
          {.x = 1.0, .y = 2.0, .z = 1.0},
          0.0,
          fixed_stored,
          rate_from_solids_beside_fixed
      );
    }
    ASSERT_EQ(fixed_stored.count, 2);
    EXPECT_EQ(rate_from_solids_beside_fixed, 0.25);
    const PointSolid stored_fixed = ApplyFinalSolidTerms(hand.inputs, fixed_stored, rate_from_solids_beside_fixed);
    EXPECT_EQ(stored_fixed.solid_index, 0);
    EXPECT_EQ(rate_from_solids_beside_fixed, 0.25 - 6.0);
  }
}

// A free solid beside a solid at slip length +infinity: the domain box (solid 0, fixed) reads the point with a
// coefficient of exactly 0 (0.5 / sqrt(d (d + infinity))), so it has nothing to push and does not keep the point. The
// point stores the free solid, in either order of arrival, and rate_from_solids holds no term of the free solid: the
// free solid's motion is an unknown of the point, not a known part. Before the storing rule skipped a solid of
// coefficient 0, the box was stored and R . xi_before of the free solid went into rate_from_solids. Solid 1's term here
// would be R . xi = 1 + 5 - 12 = -6 (origin (1, 0, 0), Q = (1, 2, 1), axis x, as above), so a fold that ran for it
// would move rate_from_solids off 0.25.
TEST(ApplyFinalSolidTerms, FreeSolidBesideInfiniteSlipSide_IsStoredAndNotFolded) {
  const HandSolidTerms hand;
  for (const bool is_box_first : {true, false}) {
    SolidTermSet terms;
    double rate_from_solids = 0.25;
    // The box adds coefficient 0 x its velocity 9 m/s: nothing, to rate_from_solids or to its coefficients.
    const auto apply_box = [&] {
      ApplySolidTerm(hand.inputs, 0, 0.0, Axis::kX, {.x = 1.0, .y = 2.0, .z = 1.0}, 9.0, terms, rate_from_solids);
    };
    const auto apply_free_solid = [&] {
      ApplySolidTerm(hand.inputs, 1, 1.0, Axis::kX, {.x = 1.0, .y = 2.0, .z = 1.0}, 0.0, terms, rate_from_solids);
    };
    if (is_box_first) {
      apply_box();
      apply_free_solid();
    } else {
      apply_free_solid();
      apply_box();
    }
    ASSERT_EQ(terms.count, 2);
    EXPECT_EQ(rate_from_solids, 0.25);
    const PointSolid stored = ApplyFinalSolidTerms(hand.inputs, terms, rate_from_solids);
    EXPECT_EQ(stored.solid_index, 1);
    const std::array<double, 6> expected = {1.0, 0.0, 0.0, 0.0, 1.0, -2.0};
    for (std::size_t value = 0; value < 6; ++value) {
      EXPECT_EQ(stored.coefficients[value], expected[value]) << "value " << value;
    }
    EXPECT_EQ(rate_from_solids, 0.25);
  }
}

// A third distinct solid would be lost: the set says so, and a repeat of a held solid is not a third.
TEST(ApplySolidTerm, ThirdDistinctSolid_MakesTheSetOverFull) {
  const HandSolidTerms hand;
  SolidTermSet terms;
  double rate_from_solids = 0.0;
  const Vec3 point = {.x = 1.0, .y = 1.0, .z = 1.0};
  ApplySolidTerm(hand.inputs, 0, 1.0, Axis::kX, point, 0.0, terms, rate_from_solids);
  ApplySolidTerm(hand.inputs, 1, 1.0, Axis::kY, point, 0.0, terms, rate_from_solids);
  ApplySolidTerm(hand.inputs, 1, 1.0, Axis::kZ, point, 0.0, terms, rate_from_solids);
  EXPECT_FALSE(terms.is_over_full);
  ApplySolidTerm(hand.inputs, 2, 1.0, Axis::kX, point, 0.0, terms, rate_from_solids);
  EXPECT_TRUE(terms.is_over_full);
  EXPECT_EQ(terms.count, 2);
}

// A set that is over full says so for a third distinct solid in each order of arrival, whichever two solids it holds
// first, and keeps the two held terms as they were: the lost third term is not mixed into either, so the caller that
// fails the point with kInternalFault never reads a changed one. This is the state behind the kInternalFault sites of
// the edge point (BuildEdgeShearPoint) and of the fitted point, which no geometry reaches: two derivatives read two
// solids at most and a fitted point has one solid point.
TEST(ApplySolidTerm, OverFullSet_KeepsTheTwoHeldTermsAndCountsAThirdInEveryOrder) {
  const HandSolidTerms hand;
  const Vec3 point = {.x = 1.0, .y = 2.0, .z = 3.0};
  std::array<int, 3> order = {0, 1, 2};
  do {
    SolidTermSet terms;
    double rate_from_solids = 0.0;
    ApplySolidTerm(hand.inputs, order[0], 1.0, Axis::kX, point, 0.0, terms, rate_from_solids);
    ApplySolidTerm(hand.inputs, order[1], 2.0, Axis::kY, point, 0.0, terms, rate_from_solids);
    ASSERT_FALSE(terms.is_over_full);
    const std::array<PointSolid, 2> held = {terms.terms[0], terms.terms[1]};
    const double held_rate_from_solids = rate_from_solids;
    ApplySolidTerm(hand.inputs, order[2], 4.0, Axis::kZ, point, 5.0, terms, rate_from_solids);
    EXPECT_TRUE(terms.is_over_full);
    EXPECT_EQ(terms.count, 2);
    EXPECT_EQ(rate_from_solids, held_rate_from_solids);
    for (std::size_t held_term = 0; held_term < held.size(); ++held_term) {
      EXPECT_EQ(terms.terms[held_term].solid_index, held[held_term].solid_index);
      for (std::size_t value = 0; value < 6; ++value) {
        EXPECT_EQ(terms.terms[held_term].coefficients[value], held[held_term].coefficients[value]);
      }
    }
  } while (std::ranges::next_permutation(order).found);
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
  // The power lost with the near face at 1 m/s against the liquid at rest is above 0; with every near face and the box
  // at rest it is 0 exactly: the liquid is at rest too, and no rate point of this scene has a known solid velocity in
  // its g (measured: 0).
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
  EXPECT_EQ(*resting, 0.0);
  // Arrays of another size than the rate points hold are kBadInput.
  const std::vector<double> too_few(1, 0.0);
  const std::expected<double, ViscosityFailure> wrong =
      ComputePowerLostToViscosity(fixture.buffers(), at_rest->values, too_few, box_still);
  ASSERT_FALSE(wrong.has_value());
  EXPECT_EQ(wrong.error().error, ViscosityError::kBadInput);
}

// Makes `near_face` a blocking one, pointing at blocking face 0, that blocks `blocked_area` m2 of its piece (the area
// its stretch points read) with no coverage in the piece's solid volume rate.
void ApplyHalfBlockingFace(ViscousMaterialFace& near_face, double blocked_area) {
  near_face.blocking_face_index = 0;
  near_face.blocked_area = blocked_area;
  near_face.coverage_volume_rate = 0.0;
}

// A near material face that blocks only part of its piece makes the cells it joins crossed, because
// ComputeIsEdgeCellCrossed reads only the pressure geometry: the open area share of the piece lies between 0 and 1. The
// edge points at those cells are then fitted points, and no edge point applies (m2) at such a face (the builder's
// choice; an owner item). The face's entry has a blocking_face_index, as a blocking material face has.
TEST(BuildRatePoints, PartlyBlockingNearFace_CrossesItsCellsAndMakesNoEdgePointThere) {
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
  // The first near face that is an open liquid piece: half of it becomes blocked, and its entry stands behind a
  // blocking material face.
  grid::FacePlaceIndex blocked_face{.value = grid::kNoIndex};
  for (std::size_t entry = 0; entry < scene->layer_faces.size(); ++entry) {
    const grid::FacePlaceIndex face = scene->layer_faces[entry];
    pressure::FacePieceGeometry& piece =
        pressure::ToPressureArrays(fixture.pressure_buffers()).face_piece_geometry.data()[face.value];
    if (piece.open_area > 0.0 && piece.ends == pressure::FacePieceEnds::kLiquidToLiquid) {
      piece.open_area = 0.5 * grid::ComputeFaceArea(tables, face);
      ApplyHalfBlockingFace(fixture.scene->material_faces[entry], 0.5 * grid::ComputeFaceArea(tables, face));
      blocked_face = face;
      break;
    }
  }
  ASSERT_NE(blocked_face.value, grid::kNoIndex);
  EXPECT_GT(count_crossed_cells(), crossed_before);
  // Each cell that has the face is crossed and builds no edge shear point.
  std::vector<double> cell_viscosity;
  const EdgeShearInputs inputs = fixture.ToStepInputs(cell_viscosity);
  int joined_cell_count = 0;
  const std::uint32_t cell_places = tables.block_count * static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
  for (std::uint32_t place = 0; place < cell_places; ++place) {
    const grid::CellPlaceIndex cell{.value = place};
    if (!grid::ComputeIsActiveCellPlace(tables, cell)) {
      continue;
    }
    const grid::CellFacePieces pieces = grid::FindFacePieces(tables, cell);
    bool has_face = false;
    for (int piece = 0; piece < pieces.count; ++piece) {
      has_face = has_face || pieces.faces[piece].value == blocked_face.value;
    }
    if (!has_face) {
      continue;
    }
    ++joined_cell_count;
    EXPECT_TRUE(ComputeIsEdgeCellCrossed(inputs, cell));
    for (int pair_number = 0; pair_number < 3; ++pair_number) {
      const Axis first_axis = pair_number == 2 ? Axis::kY : Axis::kX;
      const Axis second_axis = pair_number == 0 ? Axis::kY : Axis::kZ;
      for (int corner = 0; corner < 4; ++corner) {
        EXPECT_FALSE(BuildEdgeShearPoint(inputs, cell, first_axis, second_axis, corner).is_made);
      }
    }
  }
  EXPECT_EQ(joined_cell_count, 2);
}

// The same scene, built to the end. A fitted cell that owns a near material face, blocking or not, is at the material,
// so the fits of the crossed cells and of the neighbours whose quarters join them read the unknown w of their own near
// faces, and the build succeeds. The cells have no covered surface of a solid and no solid in reach. A material pick
// keeps its entry when its coefficient is exactly 0, as a face pick does, so the coefficient count of a point does not
// hang on the bits of a computed value: some material entry is exactly 0, and every fitted point that stores no solid
// holds the four picks of each of its two fits, 8 entries.
TEST(BuildRatePoints, PartlyBlockingNearFace_FittedCellsReadTheirOwnNearFaces) {
  std::optional<SolidsScene> scene = BuildSolidsScene(ComputeTranslation, {.x = 0.0, .y = 0.0, .z = 0.0}, true);
  ASSERT_TRUE(scene.has_value());
  RatePointFixture& fixture = *scene->fixture;
  const grid::GridTables tables = fixture.staggered_grid().tables(RunOn::kCpu);
  grid::FacePlaceIndex blocked_face{.value = grid::kNoIndex};
  for (std::size_t entry = 0; entry < scene->layer_faces.size(); ++entry) {
    const grid::FacePlaceIndex face = scene->layer_faces[entry];
    pressure::FacePieceGeometry& piece =
        pressure::ToPressureArrays(fixture.pressure_buffers()).face_piece_geometry.data()[face.value];
    if (piece.open_area > 0.0 && piece.ends == pressure::FacePieceEnds::kLiquidToLiquid) {
      piece.open_area = 0.5 * grid::ComputeFaceArea(tables, face);
      ApplyHalfBlockingFace(fixture.scene->material_faces[entry], 0.5 * grid::ComputeFaceArea(tables, face));
      blocked_face = face;
      break;
    }
  }
  ASSERT_NE(blocked_face.value, grid::kNoIndex);
  const std::expected<void, ViscosityFailure> built = testing::ApplyRatePointsAndWorkArrays(fixture);
  ASSERT_TRUE(built.has_value()) << "BuildRatePoints failed with " << static_cast<int>(built.error().error)
                                 << " at cell place " << built.error().cell_index.value;
  const RatePointsSnapshot snapshot = ReadRatePoints(fixture.buffers());
  const std::uint32_t cell_places = tables.block_count * static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
  const auto find_cell_place = [&](grid::CellId cell_id) {
    for (std::uint32_t place = 0; place < cell_places; ++place) {
      const grid::CellPlaceIndex candidate{.value = place};
      if (grid::ComputeIsActiveCellPlace(tables, candidate)
          && grid::ToCellId(tables, candidate).value == cell_id.value) {
        return candidate;
      }
    }
    return grid::CellPlaceIndex{.value = grid::kNoIndex};
  };
  const auto is_own_face = [&](grid::CellPlaceIndex cell, std::uint32_t face_place) {
    const grid::CellFacePieces pieces = grid::FindFacePieces(tables, cell);
    for (int piece = 0; piece < pieces.count; ++piece) {
      if (pieces.faces[piece].value == face_place) {
        return true;
      }
    }
    return false;
  };
  std::vector<std::uint32_t> cells_with_material_term;
  int fitted_point_count = 0;
  int zero_material_entry_count = 0;
  const std::int32_t* solid_index_of_point = fixture.buffers().arrays().solid_index_of_point.data();
  for (std::size_t point_index = 0; point_index < snapshot.points.size(); ++point_index) {
    const DeformationRatePoint& point = snapshot.points[point_index];
    if (point.kind != RatePointKind::kFittedShear) {
      continue;
    }
    ++fitted_point_count;
    if (solid_index_of_point[point_index] < 0) {
      EXPECT_EQ(point.coefficient_count, kMaxFittedShearCoefficients) << "rate point " << point_index;
    }
    const grid::CellPlaceIndex cell = find_cell_place(point.cell);
    ASSERT_NE(cell.value, grid::kNoIndex);
    for (std::int32_t entry = 0; entry < point.coefficient_count; ++entry) {
      const FaceCoefficient& stored =
          snapshot.coefficients[static_cast<std::size_t>(point.first_coefficient) + static_cast<std::size_t>(entry)];
      if (stored.face_piece_index.value < kFirstMaterialUnknown) {
        continue;
      }
      const std::size_t material_entry = stored.face_piece_index.value - kFirstMaterialUnknown;
      ASSERT_LT(material_entry, scene->layer_faces.size());
      // The fit reads only a near face of the point's own cell.
      EXPECT_TRUE(is_own_face(cell, scene->layer_faces[material_entry].value));
      if (stored.coefficient != 0.0) {
        cells_with_material_term.push_back(cell.value);
      } else {
        ++zero_material_entry_count;
      }
    }
  }
  EXPECT_GT(fitted_point_count, 0);
  EXPECT_GT(zero_material_entry_count, 0);
  // Each of the two crossed cells, the cells that own the half-blocked face, has a nonzero material term.
  int crossed_cell_count = 0;
  for (std::uint32_t place = 0; place < cell_places; ++place) {
    const grid::CellPlaceIndex cell{.value = place};
    if (!grid::ComputeIsActiveCellPlace(tables, cell) || !is_own_face(cell, blocked_face.value)) {
      continue;
    }
    ++crossed_cell_count;
    EXPECT_NE(std::ranges::find(cells_with_material_term, place), cells_with_material_term.end()) << "cell " << place;
  }
  EXPECT_EQ(crossed_cell_count, 2);
}

// The material position of each axis is the cell's own near face of that axis with the lowest face place, blocking or
// not. In the scene of the test above, cell 42 owns the half-blocked face and cell 46, its y neighbour, owns only near
// faces without a blocking entry. Each has two near faces of every axis, so the lowest and the highest face place
// differ and the pick is pinned.
TEST(FindFittedSolidPoint, AtAMaterial_TakesTheOwnNearFaceOfEachAxisWithTheLowestFacePlace) {
  std::optional<SolidsScene> scene = BuildSolidsScene(ComputeTranslation, {.x = 0.0, .y = 0.0, .z = 0.0}, true);
  ASSERT_TRUE(scene.has_value());
  RatePointFixture& fixture = *scene->fixture;
  const grid::GridTables tables = fixture.staggered_grid().tables(RunOn::kCpu);
  bool is_blocked = false;
  for (std::size_t entry = 0; entry < scene->layer_faces.size() && !is_blocked; ++entry) {
    const grid::FacePlaceIndex face = scene->layer_faces[entry];
    pressure::FacePieceGeometry& piece =
        pressure::ToPressureArrays(fixture.pressure_buffers()).face_piece_geometry.data()[face.value];
    if (piece.open_area > 0.0 && piece.ends == pressure::FacePieceEnds::kLiquidToLiquid) {
      piece.open_area = 0.5 * grid::ComputeFaceArea(tables, face);
      ApplyHalfBlockingFace(fixture.scene->material_faces[entry], 0.5 * grid::ComputeFaceArea(tables, face));
      is_blocked = true;
    }
  }
  ASSERT_TRUE(is_blocked);
  std::vector<double> cell_viscosity;
  const EdgeShearInputs inputs = fixture.ToStepInputs(cell_viscosity);
  const auto face_place_of = [&](std::size_t material_entry) {
    return inputs.records.material_faces[material_entry].face_piece_index.value;
  };
  constexpr std::array<std::uint32_t, 2> kCellPlaces = {42, 46};
  for (const std::uint32_t cell_place : kCellPlaces) {
    SCOPED_TRACE(cell_place);
    const grid::CellPlaceIndex cell{.value = cell_place};
    const FittedSolidPoint point = FindFittedSolidPoint(inputs, cell);
    ASSERT_TRUE(point.is_found);
    ASSERT_TRUE(point.is_material);
    const grid::CellFacePieces pieces = grid::FindFacePieces(tables, cell);
    const Vec3 centre = grid::ComputeCellCenter(tables, cell);
    const double cell_width =
        grid::ComputeCellWidth(tables.frame, grid::ToSizeLevel(tables, grid::ToCellBlockIndex(cell)));
    for (int axis_number = 0; axis_number < 3; ++axis_number) {
      std::vector<std::size_t> own_entries;
      for (int piece_number = 0; piece_number < pieces.count; ++piece_number) {
        const int own_entry = FindMaterialFaceEntry(inputs.records, pieces.faces[piece_number]);
        if (own_entry >= 0 && static_cast<int>(grid::ToAxis(pieces.faces[piece_number])) == axis_number) {
          own_entries.push_back(static_cast<std::size_t>(own_entry));
        }
      }
      ASSERT_EQ(own_entries.size(), 2U);
      const int picked_entry = point.material_points[axis_number].entry;
      ASSERT_GE(picked_entry, 0);
      const std::uint32_t lowest_place = face_place_of(*std::ranges::min_element(own_entries, {}, face_place_of));
      const std::uint32_t highest_place = face_place_of(*std::ranges::max_element(own_entries, {}, face_place_of));
      ASSERT_NE(lowest_place, highest_place);
      EXPECT_EQ(face_place_of(static_cast<std::size_t>(picked_entry)), lowest_place);
      // The position is the centre of the picked face, from the cell centre, in cell widths.
      const Vec3 face_centre = grid::ComputeFacePosition(tables, grid::FacePlaceIndex{.value = lowest_place});
      const Vec3 offset = point.material_points[axis_number].position.offset;
      EXPECT_NEAR(offset.x, (face_centre.x - centre.x) / cell_width, 1e-12);
      EXPECT_NEAR(offset.y, (face_centre.y - centre.y) / cell_width, 1e-12);
      EXPECT_NEAR(offset.z, (face_centre.z - centre.z) / cell_width, 1e-12);
      EXPECT_EQ(point.material_points[axis_number].position.face_piece_index.value, grid::kNoIndex);
    }
  }
}

// The blocking clause of an open connection: with the open area 0, a near material face whose entry has a
// blocking_face_index joins the two wet cells beside it, and one without (kNoBlockingFace), or no near face, does not.
// The same function serves the pair search of rule (b).
TEST(ComputeIsOpenConnection, ClosedFace_IsAConnectionOnlyWithABlockingMaterialEntry) {
  std::unique_ptr<RatePointFixture> fixture = testing::BuildRatePointFixture(
      testing::LiquidBlockInAirSettings{.layout = testing::SceneLayout::kSameSize, .n = 8, .solids = {}}
  );
  ASSERT_NE(fixture, nullptr);
  const grid::GridTables tables = fixture->staggered_grid().tables(RunOn::kCpu);
  // A cell inside the liquid and the face on its low x side: both cells it joins are liquid.
  grid::CellCoord high_coord{};
  grid::SizeLevel size_level{};
  grid::FacePlaceIndex face{.value = grid::kNoIndex};
  const std::uint32_t cell_places = tables.block_count * static_cast<std::uint32_t>(grid::kCellPlacesPerBlock);
  for (std::uint32_t place = 0; place < cell_places; ++place) {
    const grid::CellPlaceIndex cell{.value = place};
    if (grid::ComputeIsActiveCellPlace(tables, cell)
        && math::Length(grid::ComputeCellCenter(tables, cell) - Vec3{.x = 0.4375, .y = 0.4375, .z = 0.4375}) < 1e-9) {
      const grid::CellId id = grid::ToCellId(tables, cell);
      high_coord = grid::ToCellCoord(id);
      size_level = grid::ToSizeLevel(id);
      face = FindFaceAtCoord(tables, Axis::kX, size_level, high_coord);
    }
  }
  ASSERT_NE(face.value, grid::kNoIndex);
  pressure::ToPressureArrays(fixture->pressure_buffers()).face_piece_geometry.data()[face.value].open_area = 0.0;
  const auto is_connection = [&] {
    std::vector<double> cell_viscosity;
    const EdgeShearInputs inputs = fixture->ToStepInputs(cell_viscosity);
    return ComputeIsOpenConnection(inputs, Axis::kX, size_level, high_coord);
  };
  EXPECT_FALSE(is_connection());
  fixture->scene->material_faces.push_back({.face_piece_index = face, .material_set = 0, .face_mass = 1.0});
  EXPECT_FALSE(is_connection());
  fixture->scene->material_faces[0].blocking_face_index = 0;
  EXPECT_TRUE(is_connection());
}

// NOLINTEND(readability-function-cognitive-complexity)

// The solids of a tie: the domain box of `inputs` at index 0, then two equal boxes of a tenth of a cell width on a side
// whose centres lie 0.3 cell widths from `point` (m, world) along +x, so that both are 0.25 cell widths from the point
// to the bit.
std::array<contact::Solid, 3> BuildTwinBoxesBesideAPoint(const EdgeShearInputs& inputs, Vec3 point, double cell_width) {
  std::array<contact::Solid, 3> solids{};
  solids[0] = inputs.solids[0];
  for (std::size_t solid_index = 1; solid_index < solids.size(); ++solid_index) {
    contact::Solid& box = solids[solid_index];
    box.shape = contact::SolidShape::kBox;
    box.solid_id = static_cast<std::uint32_t>(solid_index + 1);
    box.pose_at_step_start.origin = {.x = point.x + (0.3 * cell_width), .y = point.y, .z = point.z};
    box.half_size = {.x = 0.05 * cell_width, .y = 0.05 * cell_width, .z = 0.05 * cell_width};
  }
  return solids;
}

// The solid that blocks a piece: of two boxes at the same distance from the piece's centre, the lower solid index; a
// nearer box wins over the lower index; a box of slip length +infinity is left out even when it is the nearer; the
// domain box is never taken; and with no box within kBlockingSolidReach (1.5) cell widths, -1.
TEST(FindBlockingSolidOfPiece, EqualDistances_TakeTheLowerIndexOfFiniteSlip) {
  const testing::ClosedBoxSettings settings{.n = 4};
  const std::unique_ptr<RatePointFixture> fixture = testing::BuildRatePointFixture(settings);
  ASSERT_NE(fixture, nullptr);
  std::vector<double> cell_viscosity;
  EdgeShearInputs inputs = fixture->ToStepInputs(cell_viscosity);
  ASSERT_GE(inputs.solid_count, 1);
  ASSERT_EQ(inputs.solids[0].shape, contact::SolidShape::kDomainBox);
  const grid::CellPlaceIndex cell =
      grid::FindCellPlace(inputs.tables, grid::ToCellId(grid::SizeLevel{0}, {.x = 1, .y = 1, .z = 1}));
  ASSERT_NE(cell.value, grid::kNoIndex);
  const grid::FacePlaceIndex face = grid::FindFacePieces(inputs.tables, cell).faces[0];
  const Vec3 piece_centre = grid::ComputeFacePosition(inputs.tables, face);
  std::array<contact::Solid, 3> solids = BuildTwinBoxesBesideAPoint(inputs, piece_centre, settings.w);
  std::array<double, 3> slip_lengths = {0.0, 0.0, 0.0};
  inputs.solids = solids.data();
  inputs.solid_slip_length = slip_lengths.data();
  inputs.solid_count = static_cast<int>(solids.size());
  EXPECT_EQ(FindBlockingSolidOfPiece(inputs, face, settings.w), 1);

  slip_lengths[1] = std::numeric_limits<double>::infinity();
  EXPECT_EQ(FindBlockingSolidOfPiece(inputs, face, settings.w), 2);

  slip_lengths[1] = 0.0;
  solids[2].pose_at_step_start.origin.x = piece_centre.x + (0.2 * settings.w);
  EXPECT_EQ(FindBlockingSolidOfPiece(inputs, face, settings.w), 2);
  slip_lengths[2] = std::numeric_limits<double>::infinity();
  EXPECT_EQ(FindBlockingSolidOfPiece(inputs, face, settings.w), 1);

  solids[1].pose_at_step_start.origin.x = piece_centre.x + (3.0 * settings.w);
  EXPECT_EQ(FindBlockingSolidOfPiece(inputs, face, settings.w), -1);
}

// The solid point of a fitted cell: of two boxes at the same distance from the covered centre, the lower solid index; a
// nearer box wins over the lower index; a box of slip length +infinity is left out; and with only free-slip boxes in
// reach the cell has no solid point and is not at a material.
TEST(FindFittedSolidPoint, EqualDistances_TakeTheLowerIndexOfFiniteSlip) {
  const testing::ClosedBoxSettings settings{.n = 4};
  const std::unique_ptr<RatePointFixture> fixture = testing::BuildRatePointFixture(settings);
  ASSERT_NE(fixture, nullptr);
  std::vector<double> cell_viscosity;
  EdgeShearInputs inputs = fixture->ToStepInputs(cell_viscosity);
  ASSERT_GE(inputs.solid_count, 1);
  ASSERT_EQ(inputs.solids[0].shape, contact::SolidShape::kDomainBox);
  const grid::CellPlaceIndex cell =
      grid::FindCellPlace(inputs.tables, grid::ToCellId(grid::SizeLevel{0}, {.x = 1, .y = 1, .z = 1}));
  ASSERT_NE(cell.value, grid::kNoIndex);
  // The cell's liquid touches a solid surface at its centre, 1.5 cell widths from the domain box's sides, out of reach.
  const std::size_t place_count = std::size_t{inputs.tables.block_count} * grid::kCellPlacesPerBlock;
  const std::span<const pressure::CellEighthGeometry> held_eighths(inputs.geometry.cell_eighths, place_count);
  std::vector<pressure::CellEighthGeometry> cell_eighths(held_eighths.begin(), held_eighths.end());
  const Vec3 covered_centre = grid::ComputeCellCenter(inputs.tables, cell);
  cell_eighths[cell.value].liquid_covered_area = 1e-5;
  cell_eighths[cell.value].liquid_covered_solid_centre = covered_centre;
  inputs.geometry.cell_eighths = cell_eighths.data();
  std::array<contact::Solid, 3> solids = BuildTwinBoxesBesideAPoint(inputs, covered_centre, settings.w);
  std::array<double, 3> slip_lengths = {0.0, 0.0, 0.0};
  inputs.solids = solids.data();
  inputs.solid_slip_length = slip_lengths.data();
  inputs.solid_count = static_cast<int>(solids.size());
  const FittedSolidPoint tie = FindFittedSolidPoint(inputs, cell);
  EXPECT_TRUE(tie.is_found);
  EXPECT_EQ(tie.solid_index, 1);

  slip_lengths[1] = std::numeric_limits<double>::infinity();
  EXPECT_EQ(FindFittedSolidPoint(inputs, cell).solid_index, 2);

  slip_lengths[1] = 0.0;
  solids[2].pose_at_step_start.origin.x = covered_centre.x + (0.2 * settings.w);
  EXPECT_EQ(FindFittedSolidPoint(inputs, cell).solid_index, 2);

  slip_lengths[1] = std::numeric_limits<double>::infinity();
  slip_lengths[2] = std::numeric_limits<double>::infinity();
  const FittedSolidPoint free_slip_only = FindFittedSolidPoint(inputs, cell);
  EXPECT_FALSE(free_slip_only.is_found);
  EXPECT_FALSE(free_slip_only.is_material);
}

// A stretch point stores the free solid's terms over a fixed solid's, whatever their indices: the fixed solid 0 has the
// lower index, and the free solid 2 still wins. With no free solid term the fixed solid's terms are stored.
TEST(FindStoredSolidTerms, FreeAndFixedTerms_StoreTheFreeSolidsOverTheLowerFixedIndex) {
  StretchAxisTerms terms;
  terms.fixed_solid_terms.terms[0].solid_index = 0;
  terms.fixed_solid_terms.terms[0].coefficients[0] = 1.0;
  terms.fixed_solid_terms.count = 1;
  terms.free_solid_terms.terms[0].solid_index = 2;
  terms.free_solid_terms.terms[0].coefficients[0] = 2.0;
  terms.free_solid_terms.count = 1;
  const SolidTermSet& both = FindStoredSolidTerms(terms);
  EXPECT_EQ(&both, &terms.free_solid_terms);
  EXPECT_EQ(both.terms[0].solid_index, 2);

  terms.free_solid_terms = {};
  const SolidTermSet& fixed_only = FindStoredSolidTerms(terms);
  EXPECT_EQ(&fixed_only, &terms.fixed_solid_terms);
  EXPECT_EQ(fixed_only.terms[0].solid_index, 0);
}

}  // namespace
}  // namespace fluidity::viscosity
