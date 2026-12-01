// Compares the transfer formulas with the values the old tests expect.
//
// Purpose: show that this code's grid-to-particle stage, same-side weights, face contributions and least-squares fit
//   agree with the old code on the inputs of the old gather and plate tests.
// Idea: each case of testing/transfer_main_comparison_cases.h is turned into Z-up axes and built on a grid whose cells
//   are the old cells, shifted so that every cell coordinate is not negative. The gather cases run GridToParticles
//   on a scene whose faces hold the old field; the plate cases run the shared formulas on the faces of one cell block.
//   Gather values agree within 1e-12 of the value plus 1e-12; plate values within 1e-9 of the quantity's own unit.
//   The old values are supporting evidence only: the old code was not built or run.
// Used by: ctest, label cpu, tier functional

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "fluidity/base/axis.h"
#include "fluidity/base/mat3.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/nearby_face_weights.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/particles/testing/particles_support.h"
#include "fluidity/transfer/face_sums.h"
#include "fluidity/transfer/face_value_types.h"
#include "fluidity/transfer/grid_at_particle.h"
#include "fluidity/transfer/grid_snapshot.h"
#include "fluidity/transfer/grid_to_particles.h"
#include "fluidity/transfer/linear_fit.h"
#include "fluidity/transfer/on_processor_views.h"
#include "fluidity/transfer/same_side_weights.h"
#include "fluidity/transfer/testing/transfer_main_comparison_cases.h"
#include "fluidity/transfer/testing/transfer_scenes.h"
#include "fluidity/transfer/transfer_error.h"

namespace fluidity::transfer {
namespace {

constexpr double kGatherRelativeTolerance = 1e-12;
constexpr double kGatherAbsoluteTolerance = 1e-12;
constexpr double kPlateTolerance = 1e-9;  // In the unit of the quantity compared.
constexpr double kLatticeTolerance = 1e-9;  // m. Two face centres this close are the same face.

// Fails the calling test unless `actual` is within 1e-12 of `expected` plus 1e-12 times its size.
void CheckGatherAgrees(double actual, double expected, const char* quantity) {
  const double bound = (kGatherRelativeTolerance * std::abs(expected)) + kGatherAbsoluteTolerance;
  EXPECT_NEAR(actual, expected, bound) << quantity;
}

void CheckGatherAgrees(Vec3 actual, Vec3 expected, const char* quantity) {
  CheckGatherAgrees(actual.x, expected.x, quantity);
  CheckGatherAgrees(actual.y, expected.y, quantity);
  CheckGatherAgrees(actual.z, expected.z, quantity);
}

void CheckGatherAgrees(Mat3 actual, Mat3 expected, const char* quantity) {
  CheckGatherAgrees(actual.xx, expected.xx, quantity);
  CheckGatherAgrees(actual.xy, expected.xy, quantity);
  CheckGatherAgrees(actual.xz, expected.xz, quantity);
  CheckGatherAgrees(actual.yx, expected.yx, quantity);
  CheckGatherAgrees(actual.yy, expected.yy, quantity);
  CheckGatherAgrees(actual.yz, expected.yz, quantity);
  CheckGatherAgrees(actual.zx, expected.zx, quantity);
  CheckGatherAgrees(actual.zy, expected.zy, quantity);
  CheckGatherAgrees(actual.zz, expected.zz, quantity);
}

void CheckPlateAgrees(double actual, double expected, const char* quantity) {
  EXPECT_NEAR(actual, expected, kPlateTolerance) << quantity;
}

void CheckPlateAgrees(Vec3 actual, Vec3 expected, const char* quantity) {
  CheckPlateAgrees(actual.x, expected.x, quantity);
  CheckPlateAgrees(actual.y, expected.y, quantity);
  CheckPlateAgrees(actual.z, expected.z, quantity);
}

double ComputeAlongAxisOf(Vec3 vector, Axis axis) {
  if (axis == Axis::kX) {
    return vector.x;
  }
  return axis == Axis::kY ? vector.y : vector.z;
}

// The world position, Z-up, of a point given in old Y-up cell widths from the old grid's origin.
Vec3 ToZUpWorldPosition(const MainGrid& main_grid, Vec3 position_in_widths) {
  return ToZUp(main_grid.world_origin) + (main_grid.cell_width * ToZUp(position_in_widths));
}

// The world position, Z-up, of the centre of an old X face with the old lattice index {x, y, z}: its centre is at
// {x, y + 0.5, z + 0.5} cell widths.
Vec3 ToZUpXFaceCentre(const MainGrid& main_grid, std::array<int, 3> lattice) {
  const Vec3 centre_in_widths = {
      .x = static_cast<double>(lattice[0]),
      .y = static_cast<double>(lattice[1]) + 0.5,
      .z = static_cast<double>(lattice[2]) + 0.5,
  };
  return ToZUpWorldPosition(main_grid, centre_in_widths);
}

bool ComputeIsSamePosition(Vec3 first, Vec3 second) {
  const Vec3 difference = first - second;
  return std::abs(difference.x) < kLatticeTolerance && std::abs(difference.y) < kLatticeTolerance
      && std::abs(difference.z) < kLatticeTolerance;
}

// Builds a grid of `cells_per_axis` cells along each Z-up axis, of the cell width of `main_grid`, that holds the old
// box whose low corner is `old_low_in_widths` (old Y-up cell widths from the old origin) and whose edge is
// `cells_per_axis` widths. The turn (x, y, z) -> (x, -z, y) puts that box on x from the old low x, on y below minus
// the old low z and on z from the old low y, so the grid's origin is the Z-up low corner of that box.
std::expected<grid::TestGrid, grid::GridFailure>
BuildBoxGrid(const MainGrid& main_grid, Vec3 old_low_in_widths, int cells_per_axis) {
  const double cells = cells_per_axis;
  const Vec3 low_corner_in_widths = {
      .x = old_low_in_widths.x,
      .y = -(old_low_in_widths.z + cells),
      .z = old_low_in_widths.y,
  };
  const grid::GridFrame frame = {
      .origin = ToZUp(main_grid.world_origin) + (main_grid.cell_width * low_corner_in_widths),
      .biggest_cell_width = main_grid.cell_width,
      .size_level_count = 1,
  };
  std::vector<grid::CellId> cells_of_box;
  for (int cell_z = 0; cell_z < cells_per_axis; ++cell_z) {
    for (int cell_y = 0; cell_y < cells_per_axis; ++cell_y) {
      for (int cell_x = 0; cell_x < cells_per_axis; ++cell_x) {
        cells_of_box.push_back(grid::ToCellId(grid::SizeLevel{0}, {.x = cell_x, .y = cell_y, .z = cell_z}));
      }
    }
  }
  const grid::GridInputs inputs = {.frame = frame, .active_cells = cells_of_box, .version = {.value = 1}};
  return grid::BuildTestGrid(inputs, {.max_cell_blocks = particles::kTestGridCellBlocks, .run_on = RunOn::kCpu});
}

// The velocity along `axis` of the old field of a gather case at a Z-up face position.
double
ComputeGatherFieldAtFace(const MainGatherCase& gather_case, Vec3 particle_position, Vec3 face_position, Axis axis) {
  const Vec3 offset = face_position - particle_position;
  if (gather_case.field == MainGatherField::kLinear) {
    const Vec3 velocity = ToZUp(gather_case.particle_velocity);
    const Mat3 matrix = ToZUp(gather_case.particle_fitted_velocity_change);
    return ComputeAlongAxisOf(velocity, axis) + ComputeAlongAxisOf(matrix * offset, axis);
  }
  // The old Z faces are the Z-up Y faces with the sign changed, so the square on that axis is negated.
  const double displacement = ComputeAlongAxisOf(offset, axis);
  const double square = displacement * displacement;
  return axis == Axis::kY ? -square : square;
}

// The record GridToParticles gives the one particle of `scene`, after a run on every block of its grid.
std::optional<GridAtParticle> FindRecordOfRun(FieldScene& scene) {
  const std::expected<GridToParticlesResult, TransferFailure> result =
      ApplyGridToParticlesToScene(scene, scene.test_grid->grid.all_blocks());
  if (!result.has_value()) {
    return std::nullopt;
  }
  return scene.grid_at_particles[0].data()[0];
}

std::optional<GridAtParticle> FindRecordOfGatherCase(const MainGatherCase& gather_case) {
  const Vec3 old_low_in_widths = {.x = 0.0, .y = -4.0, .z = 0.0};
  auto test_grid = BuildBoxGrid(gather_case.grid, old_low_in_widths, 8);
  if (!test_grid.has_value()) {
    return std::nullopt;
  }
  const Vec3 particle_position = ToZUpWorldPosition(gather_case.grid, gather_case.particle_position_in_widths);
  const ParticleSpec spec = {
      .position = particle_position,
      .velocity = ToZUp(gather_case.particle_velocity),
      .fitted_velocity_change = ToZUp(gather_case.particle_fitted_velocity_change),
      .mass = gather_case.particle_mass,
  };
  const Vec3 old_grid_velocity = ToZUp(gather_case.old_grid_velocity);
  const std::vector<ParticleSpec> specs = {spec};
  auto scene = BuildFieldScene(
      *std::move(test_grid),
      specs,
      SceneMaterialKind::kPlainLiquid,
      {},
      [&old_grid_velocity](Vec3 /*face_position*/, Axis axis) {
        return ComputeAlongAxisOf(old_grid_velocity, axis);
      },
      [&gather_case, particle_position](Vec3 face_position, Axis axis) {
        return ComputeGatherFieldAtFace(gather_case, particle_position, face_position, axis);
      }
  );
  if (!scene.has_value()) {
    return std::nullopt;
  }
  return FindRecordOfRun(*scene);
}

TEST(MainComparison, GatherCases_MatchTheValuesMainExpects) {
  for (const MainGatherCase& gather_case : BuildMainGatherCases()) {
    SCOPED_TRACE(std::string(gather_case.old_test) + " at cell width " + std::to_string(gather_case.grid.cell_width));
    const std::optional<GridAtParticle> record = FindRecordOfGatherCase(gather_case);
    ASSERT_TRUE(record.has_value());
    EXPECT_EQ(record->grid_only_reason, GridOnlyReason::kNone);
    // The velocity back is the grid velocity after the pressure solve at the particle.
    CheckGatherAgrees(
        record->grid_velocity_at_particle,
        ToZUp(gather_case.expected_new_grid_velocity),
        "grid velocity at the particle"
    );
    // The old increment is the new grid velocity minus the old one at the particle, and own_motion is the particle's
    // velocity minus the old one, so the increment is the grid velocity plus own_motion minus the particle's velocity.
    const Vec3 velocity_increment =
        record->grid_velocity_at_particle + record->own_motion - ToZUp(gather_case.particle_velocity);
    CheckGatherAgrees(velocity_increment, ToZUp(gather_case.expected_velocity_increment), "velocity increment");
    CheckGatherAgrees(
        record->fitted_velocity_change,
        ToZUp(gather_case.expected_fitted_velocity_change),
        "fitted velocity change"
    );
    CheckGatherAgrees(
        record->exact_velocity_change,
        ToZUp(gather_case.expected_exact_velocity_change),
        "exact velocity change"
    );
  }
}

// What the same-side faces of one axis give for the masked particle of the old plate file.
struct MaskedFaceSums {
  double total_mass = 0.0;  // kg.
  double total_momentum = 0.0;  // kg m/s.
  Vec3 weight_change_sum{};  // 1/m.
  Vec3 centred_offset_sum{};  // m. Sum of weight times offset from the mean.
  std::optional<FaceContribution> center_contribution;
  std::optional<grid::FaceWeight> probe_weight;
};

// The plate side of the particle and the other plate side.
struct PlateSides {
  contact::PlateSide particle;
  contact::PlateSide other;
};

// The plate side of every face place of `tables`: `particle_side`, except on the X faces of the old lattice plane
// `other_side_lattice_x`, which carry `other_side`.
std::vector<contact::PlateSide> BuildPlateSides(
    const grid::GridTables& tables,
    const MainGrid& main_grid,
    int other_side_lattice_x,
    const PlateSides& plate_sides
) {
  const std::size_t place_count = std::size_t{tables.block_count} * grid::kFacePlacesPerBlock;
  std::vector<contact::PlateSide> side(place_count, plate_sides.particle);
  for (std::size_t place = 0; place < place_count; ++place) {
    const grid::FacePlaceIndex face = {.value = static_cast<std::uint32_t>(place)};
    if (tables.face_piece_kinds[place] == grid::FacePieceKind::kNotAPiece || grid::ToAxis(face) != Axis::kX) {
      continue;
    }
    const double lattice_x = (grid::ComputeFacePosition(tables, face).x - tables.frame.origin.x) / main_grid.cell_width;
    if (std::abs(lattice_x - other_side_lattice_x) < kLatticeTolerance) {
      side[place] = plate_sides.other;
    }
  }
  return side;
}

std::optional<MaskedFaceSums> FindMaskedFaceSums(const MainMaskedDepositCase& deposit_case) {
  const MainGrid main_grid = kMainUnitGrid;
  auto test_grid = BuildBoxGrid(main_grid, {.x = 0.0, .y = 0.0, .z = 0.0}, 4);
  if (!test_grid.has_value()) {
    return std::nullopt;
  }
  const grid::GridTables tables = test_grid->grid.tables(RunOn::kCpu);
  const contact::PlateSide particle_side = {.plate_id = 7, .side = contact::SolidSide::kAlongNormal};
  const contact::PlateSide other_side = {.plate_id = 7, .side = contact::SolidSide::kAgainstNormal};
  const std::vector<contact::PlateSide> side = BuildPlateSides(
      tables,
      main_grid,
      deposit_case.other_side_lattice_x,
      {.particle = particle_side, .other = other_side}
  );
  const std::vector<std::uint8_t> outside_solid(side.size(), 1);
  const SolidsAtFacesOnProcessor solids = {
      .outside_solid = outside_solid.data(),
      .side = side.data(),
      .solid_velocity = nullptr,
      .time = 0.0,
  };
  const Vec3 position = ToZUpWorldPosition(main_grid, deposit_case.particle_position_in_widths);
  grid::GridError grid_error = grid::GridError::kNone;
  const grid::NearbyFaceList face_list =
      grid::FindNearbyFaces(tables, position, Axis::kX, grid::CellBlockIndex{.value = grid::kNoIndex}, &grid_error);
  if (grid_error != grid::GridError::kNone) {
    return std::nullopt;
  }
  const grid::NearbyFaceMask same_side_mask = FindSameSideFaces(face_list, solids, particle_side);
  const grid::NearbyFaceWeights face_weights =
      grid::ComputeNearbyFaceWeights(tables, face_list, position, same_side_mask);
  const Vec3 velocity = ToZUp(deposit_case.particle_velocity);
  const Mat3 fitted_velocity_change = ToZUp(deposit_case.particle_fitted_velocity_change);
  const Vec3 center_centre = ToZUpXFaceCentre(main_grid, deposit_case.center_face_lattice);
  const Vec3 probe_centre = ToZUpXFaceCentre(main_grid, deposit_case.probe_face_lattice);
  MaskedFaceSums sums;
  for (int entry = 0; entry < face_list.count; ++entry) {
    if (!grid::ComputeIsKept(same_side_mask, entry)) {
      continue;
    }
    const grid::FaceWeight face_weight = grid::ComputeFaceWeight(tables, face_weights, entry);
    const FaceContribution contribution = ComputeFaceContribution(
        face_weight,
        Axis::kX,
        deposit_case.particle_mass,
        velocity,
        &fitted_velocity_change,
        nullptr,
        0.0
    );
    sums.total_mass += contribution.mass;
    sums.total_momentum += contribution.momentum;
    sums.weight_change_sum = sums.weight_change_sum + face_weight.weight_change;
    sums.centred_offset_sum = sums.centred_offset_sum + (face_weight.weight * face_weight.offset_from_mean);
    const Vec3 face_centre = grid::ComputeFacePosition(tables, face_weight.face);
    if (ComputeIsSamePosition(face_centre, center_centre)) {
      sums.center_contribution = contribution;
    }
    if (ComputeIsSamePosition(face_centre, probe_centre)) {
      sums.probe_weight = face_weight;
    }
  }
  return sums;
}

// The weights, contributions and sums of the masked deposit of the old plate file.
void CheckMaskedDeposit(const MainMaskedDepositCase& deposit_case) {
  const std::optional<MaskedFaceSums> sums = FindMaskedFaceSums(deposit_case);
  ASSERT_TRUE(sums.has_value());
  CheckPlateAgrees(sums->total_mass, deposit_case.expected_total_mass, "mass over the faces");
  CheckPlateAgrees(sums->total_momentum, deposit_case.expected_total_momentum, "momentum over the faces");
  CheckPlateAgrees(sums->weight_change_sum, Vec3{}, "sum of the weight changes");
  CheckPlateAgrees(sums->centred_offset_sum, Vec3{}, "sum of weight times offset from the mean");
  ASSERT_TRUE(sums->center_contribution.has_value());
  const FaceContribution center = *sums->center_contribution;
  CheckPlateAgrees(center.mass, deposit_case.expected_center_mass, "center face mass");
  CheckPlateAgrees(center.momentum, deposit_case.expected_center_momentum, "center face momentum");
  CheckPlateAgrees(center.momentum / center.mass, deposit_case.expected_center_velocity, "center face velocity");
  ASSERT_TRUE(sums->probe_weight.has_value());
  const grid::FaceWeight probe = *sums->probe_weight;
  const double cell_width = kMainUnitGrid.cell_width;
  CheckPlateAgrees(probe.weight, deposit_case.expected_probe_weight, "probe face weight");
  // The old weight change is per cell width and the old offset in cell widths.
  CheckPlateAgrees(
      probe.weight_change * cell_width,
      ToZUp(deposit_case.expected_probe_weight_change),
      "probe face weight change"
  );
  CheckPlateAgrees(
      probe.offset_from_mean * (1.0 / cell_width),
      ToZUp(deposit_case.expected_probe_offset_from_mean),
      "probe face offset from the mean"
  );
}

// The fit of the four points of the old plate file with the fourth at `height`, turned to Z-up.
LinearFit ComputeFitAtHeight(double height) {
  const std::array<Vec3, 4> old_offsets = {
      Vec3{.x = 0.0, .y = 0.0, .z = 0.0},
      Vec3{.x = 1.0, .y = 0.0, .z = 0.0},
      Vec3{.x = 0.0, .y = 1.0, .z = 0.0},
      Vec3{.x = 1.0, .y = 1.0, .z = height},
  };
  const std::array<double, 4> values = {7.0, 9.0, 10.0, 12.0 + (4.0 * height)};
  std::array<Vec3, 4> offsets{};
  for (std::size_t point = 0; point < offsets.size(); ++point) {
    offsets[point] = ToZUp(old_offsets[point]);
  }
  return SolveLinearFit(offsets.data(), values.data(), 4);
}

void CheckFullRankFit(const LinearFit& fit, const MainPivotedFitCase& fit_case) {
  CheckPlateAgrees(fit.value, fit_case.expected_value_at_target, "value at the target");
  const Vec3 expected_change = ToZUp(fit_case.expected_change_per_width);
  EXPECT_NEAR(fit.change.x, expected_change.x, fit_case.change_tolerance);
  EXPECT_NEAR(fit.change.y, expected_change.y, fit_case.change_tolerance);
  EXPECT_NEAR(fit.change.z, expected_change.z, fit_case.change_tolerance);
}

// The rank and the fit of four points that become flat.
void CheckPivotedFit(const MainPivotedFitCase& fit_case) {
  for (const double height : fit_case.fourth_point_heights) {
    SCOPED_TRACE(height);
    const LinearFit fit = ComputeFitAtHeight(height);
    EXPECT_EQ(fit.has_full_rank, height == fit_case.full_rank_height);
    if (fit.has_full_rank) {
      CheckFullRankFit(fit, fit_case);
    }
  }
}

// Writes kNoValue over every X face of the scene except the two named by their Z-up centres, then saves both
// snapshots again.
std::expected<void, TransferFailure>
ApplyOnlyTwoXFacesWithValue(FieldScene& scene, Vec3 low_face_centre, Vec3 high_face_centre) {
  const grid::GridTables tables = scene.test_grid->grid.tables(RunOn::kCpu);
  const std::size_t place_count = std::size_t{tables.block_count} * grid::kFacePlacesPerBlock;
  std::vector<FaceValueKind> value_kind(place_count);
  if (const auto read = grid::ReadValues(scene.face_values.grid_from_particles.value_kind, value_kind);
      !read.has_value()) {
    return std::unexpected(TransferFailure{.error = TransferError::kInternalFault});
  }
  for (std::size_t place = 0; place < place_count; ++place) {
    const grid::FacePlaceIndex face = {.value = static_cast<std::uint32_t>(place)};
    if (tables.face_piece_kinds[place] == grid::FacePieceKind::kNotAPiece || grid::ToAxis(face) != Axis::kX) {
      continue;
    }
    const Vec3 centre = grid::ComputeFacePosition(tables, face);
    const bool has_value =
        ComputeIsSamePosition(centre, low_face_centre) || ComputeIsSamePosition(centre, high_face_centre);
    value_kind[place] = has_value ? FaceValueKind::kFromParticles : FaceValueKind::kNoValue;
  }
  if (const auto written = grid::WriteValues<FaceValueKind, grid::kFacePlacesPerBlock>(
          value_kind,
          &scene.face_values.grid_from_particles.value_kind
      );
      !written.has_value()) {
    return std::unexpected(TransferFailure{.error = TransferError::kInternalFault});
  }
  const SaveGridInputs inputs_at_start = {
      .grid = scene.test_grid->grid,
      .blocks = scene.test_grid->grid.all_blocks(),
      .material_is_counted = scene.material_is_counted,
      .grid_from_particles = scene.face_values.grid_from_particles,
      .solids = scene.scene_arrays.solids_at_start,
  };
  if (const auto saved =
          SaveGridBeforeForces(inputs_at_start, scene.scene_arrays.before_forces, scene.scene_arrays.transfer_buffers);
      !saved.has_value()) {
    return saved;
  }
  const SaveGridInputs inputs_at_end = {
      .grid = scene.test_grid->grid,
      .blocks = scene.test_grid->grid.all_blocks(),
      .material_is_counted = scene.material_is_counted,
      .grid_from_particles = scene.face_values.grid_from_particles,
      .solids = scene.scene_arrays.solids_at_end,
  };
  return SaveGridAfterPressure(
      inputs_at_end,
      scene.velocity_after_pressure,
      nullptr,
      scene.scene_arrays.after_pressure,
      scene.scene_arrays.transfer_buffers
  );
}

// Builds the scene of the nearest source case: one particle on a face plane, the new field set by the case, and only
// the low and the high X face with a value of their own.
std::optional<FieldScene> BuildNearestSourceScene(const MainNearestSourceCase& source_case) {
  const MainGrid main_grid = kMainUnitGrid;
  auto test_grid = BuildBoxGrid(main_grid, {.x = 0.0, .y = 0.0, .z = 0.0}, 4);
  if (!test_grid.has_value()) {
    return std::nullopt;
  }
  const Vec3 low_face_centre = ToZUpXFaceCentre(main_grid, source_case.low_face_lattice);
  const Vec3 high_face_centre = ToZUpXFaceCentre(main_grid, source_case.high_face_lattice);
  const ParticleSpec spec = {
      .position = ToZUpWorldPosition(main_grid, source_case.particle_position_in_widths),
      .velocity = ToZUp(source_case.particle_velocity),
      .mass = source_case.particle_mass,
  };
  const std::vector<ParticleSpec> specs = {spec};
  const double old_velocity = source_case.old_velocity;
  auto scene = BuildFieldScene(
      *std::move(test_grid),
      specs,
      SceneMaterialKind::kPlainLiquid,
      {},
      [old_velocity](Vec3 /*face_position*/, Axis /*axis*/) {
        return old_velocity;
      },
      [&](Vec3 face_position, Axis axis) {
        if (axis == Axis::kX && ComputeIsSamePosition(face_position, low_face_centre)) {
          return source_case.low_face_new_velocity;
        }
        if (axis == Axis::kX && ComputeIsSamePosition(face_position, high_face_centre)) {
          return source_case.high_face_new_velocity;
        }
        return source_case.new_velocity;
      }
  );
  if (!scene.has_value()) {
    return std::nullopt;
  }
  if (!ApplyOnlyTwoXFacesWithValue(*scene, low_face_centre, high_face_centre).has_value()) {
    return std::nullopt;
  }
  return std::move(*scene);
}

// A particle on a face plane that reads X faces with a value on one side only.
void CheckNearestSource(const MainNearestSourceCase& source_case) {
  std::optional<FieldScene> scene = BuildNearestSourceScene(source_case);
  ASSERT_TRUE(scene.has_value());
  const std::optional<GridAtParticle> record = FindRecordOfRun(*scene);
  ASSERT_TRUE(record.has_value());
  EXPECT_NE(record->grid_only_reason, GridOnlyReason::kNone);
  EXPECT_FALSE(record->carries_fitted_change);
  CheckPlateAgrees(record->own_motion, Vec3{}, "own motion");
  // The X axis is the same in both frames. With a reason the own motion is 0, so the old increment is the grid
  // velocity minus the constant old field.
  CheckPlateAgrees(record->grid_velocity_at_particle.x, source_case.expected_new_velocity_x, "grid velocity along X");
  CheckPlateAgrees(
      record->grid_velocity_at_particle.x - source_case.old_velocity,
      source_case.expected_velocity_increment_x,
      "velocity increment along X"
  );
  CheckPlateAgrees(record->exact_velocity_change.xx, source_case.expected_exact_change_xx, "exact change xx");
}

TEST(MainComparison, PlateCases_MatchTheValuesMainExpects) {
  CheckMaskedDeposit(BuildMainMaskedDepositCase());
  CheckPivotedFit(BuildMainPivotedFitCase());
  CheckNearestSource(BuildMainNearestSourceCase());
}

}  // namespace
}  // namespace fluidity::transfer
