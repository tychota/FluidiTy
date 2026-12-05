#include "fluidity/pressure/testing/open_sea_relaxation_scenes.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <string>
#include <utility>
#include <vector>

#include "fluidity/base/axis.h"
#include "fluidity/base/buffer.h"
#include "fluidity/base/memory_count.h"
#include "fluidity/base/run_memory.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/pressure/failure_mapping.h"
#include "fluidity/pressure/open_sea.h"
#include "fluidity/pressure/open_sea_math.h"
#include "fluidity/pressure/open_sea_relaxation_steps.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

// m. The wave of every case: its height, depth of the water and the still water height.
constexpr double kWaveHeight = 0.06;
constexpr double kWaterDepth = 0.5;
constexpr double kStillWaterHeight = 0.4;
constexpr double kWavePeriod = 1.2;  // s

// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: the two sides are always written open-sea side first, and the names say which is which.
RelaxationCase BuildCase(
    std::string name,
    grid::CellCoord cell_count,
    contact::DomainSide open_sea_side,
    contact::DomainSide outlet_side
) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  RelaxationCase relaxation_case;
  relaxation_case.name = std::move(name);
  relaxation_case.cell_count = cell_count;
  relaxation_case.open_sea_side = open_sea_side;
  relaxation_case.outlet_side = outlet_side;
  return relaxation_case;
}

// The value written to face place `place` before the relaxation: different for neighbouring places, never constant.
double ComputeStartingVelocity(std::size_t place) {
  return 0.3 + (0.01 * static_cast<double>(place % 17)) - (0.05 * static_cast<double>(place % 5));
}

// The axis a domain side lies on, and whether it is the low side of that axis.
struct SideOnAxis {
  Axis axis;
  bool is_low;
};

SideOnAxis ToSideOnAxis(contact::DomainSide side) {
  switch (side) {
    case contact::DomainSide::kLeft:
      return {.axis = Axis::kX, .is_low = true};
    case contact::DomainSide::kRight:
      return {.axis = Axis::kX, .is_low = false};
    case contact::DomainSide::kFront:
      return {.axis = Axis::kY, .is_low = true};
    case contact::DomainSide::kBack:
      return {.axis = Axis::kY, .is_low = false};
    case contact::DomainSide::kBottom:
      return {.axis = Axis::kZ, .is_low = true};
    case contact::DomainSide::kTop:
      break;
  }
  return {.axis = Axis::kZ, .is_low = false};
}

// Builds the open-sea settings of a case, with the domain box the case's cells fill.
OpenSeaSettings BuildSettings(const RelaxationCase& relaxation_case) {
  const double cell_width =
      relaxation_case.has_two_size_levels ? 2 * relaxation_case.cell_width : relaxation_case.cell_width;
  return {
      .wave =
          {
              .still_water_height = kStillWaterHeight,
              .water_depth = kWaterDepth,
              .wave_height = kWaveHeight,
              .wave_period = kWavePeriod,
              .travel_direction = {.x = 0.6, .y = 0.8, .z = 0},
              .phase_at_origin = 0.2,
          },
      .domain_box =
          {
              .low_corner = {.x = 0, .y = 0, .z = 0},
              .high_corner =
                  {
                      .x = relaxation_case.cell_count.x * cell_width,
                      .y = relaxation_case.cell_count.y * cell_width,
                      .z = relaxation_case.cell_count.z * cell_width,
                  },
          },
      .open_sea_side = relaxation_case.open_sea_side,
      .outlet_side = relaxation_case.outlet_side,
      .open_sea_zone_width = relaxation_case.zone_width,
      .outlet_zone_width = relaxation_case.zone_width,
      .open_sea_pull_rate = relaxation_case.open_sea_pull_rate,
      .outlet_pull_rate = relaxation_case.outlet_pull_rate,
  };
}

std::expected<grid::TestGrid, grid::GridFailure> BuildCaseGrid(RunOn run_on, const RelaxationCase& relaxation_case) {
  const Vec3 origin = {.x = 0, .y = 0, .z = 0};
  if (!relaxation_case.has_two_size_levels) {
    return BuildBoxGrid(run_on, origin, relaxation_case.cell_width, relaxation_case.cell_count);
  }
  // The big cells have centres 0.5, 1.5, ... of their width; the box [0, 2 big widths) splits the first two on X.
  const double big_width = 2 * relaxation_case.cell_width;
  const contact::DomainBox split_box = {
      .low_corner = {.x = 0, .y = 0, .z = 0},
      .high_corner = {.x = 2 * big_width, .y = 1e9, .z = 1e9},
  };
  return BuildTwoLevelGrid(run_on, origin, relaxation_case.cell_width, relaxation_case.cell_count, split_box);
}

// The part of a vector along the axis of a face.
double ComputeOnAxis(Vec3 vector, Axis axis) {
  switch (axis) {
    case Axis::kX:
      return vector.x;
    case Axis::kY:
      return vector.y;
    case Axis::kZ:
      break;
  }
  return vector.z;
}

// The distance, in m, of a face centre from a domain side, measured into the domain.
double ComputeDistanceFromSide(const OpenSeaSettings& settings, contact::DomainSide side, Vec3 face_centre) {
  const SideOnAxis on_axis = ToSideOnAxis(side);
  const double coordinate = ComputeOnAxis(face_centre, on_axis.axis);
  return on_axis.is_low ? coordinate - ComputeOnAxis(settings.domain_box.low_corner, on_axis.axis)
                        : ComputeOnAxis(settings.domain_box.high_corner, on_axis.axis) - coordinate;
}

// A face about to be pulled: its velocity and target (m/s), and its distance from the domain side (m).
struct FaceToPull {
  double velocity;
  double target;
  double distance_from_side;
};

// The width (m) and the pull rate (1/s) of a zone.
struct ZoneShape {
  double width;
  double pull_rate;
};

// The reference velocity after one zone has pulled `face`: the share 1 - exp(-ramp pull_rate step_duration) of the way
// from its velocity to its target, with the zone position 1 - distance / width.
double ComputePulledVelocity(const FaceToPull& face, const ZoneShape& zone, double step_duration) {
  const double zone_position = std::min(1 - (face.distance_from_side / zone.width), 1.0);
  const double ramp = zone_position * zone_position * (3 - (2 * zone_position));
  const double weight = 1 - std::exp(-ramp * zone.pull_rate * step_duration);
  return std::lerp(face.velocity, face.target, weight);
}

}  // namespace

std::vector<RelaxationCase> BuildRelaxationCases() {
  std::vector<RelaxationCase> cases;
  cases.push_back(BuildCase(
      "LeftRightOnEightCells",
      {.x = 8, .y = 1, .z = 1},
      contact::DomainSide::kLeft,
      contact::DomainSide::kRight
  ));
  cases.push_back(BuildCase(
      "FrontBackOnEightCells",
      {.x = 1, .y = 8, .z = 1},
      contact::DomainSide::kFront,
      contact::DomainSide::kBack
  ));
  cases.push_back(BuildCase(
      "BackFrontOnEightCells",
      {.x = 1, .y = 8, .z = 1},
      contact::DomainSide::kBack,
      contact::DomainSide::kFront
  ));
  cases.push_back(BuildCase(
      "TopBottomOnEightCells",
      {.x = 1, .y = 1, .z = 8},
      contact::DomainSide::kTop,
      contact::DomainSide::kBottom
  ));
  // 24 x 6 x 4 cells are 6 x 2 x 1 cell blocks, so a range of some blocks holds only part of each zone.
  cases.push_back(BuildCase(
      "LeftRightOnTwelveCellBlocks",
      {.x = 24, .y = 6, .z = 4},
      contact::DomainSide::kLeft,
      contact::DomainSide::kRight
  ));
  RelaxationCase two_size_levels = BuildCase(
      "LeftRightOnTwoSizeLevels",
      {.x = 4, .y = 1, .z = 1},
      contact::DomainSide::kLeft,
      contact::DomainSide::kRight
  );
  two_size_levels.has_two_size_levels = true;
  cases.push_back(two_size_levels);
  return cases;
}

std::expected<RelaxationScene, PressureFailure>
BuildRelaxationScene(RunOn run_on, const RelaxationCase& relaxation_case) {
  std::expected<grid::TestGrid, grid::GridFailure> test_grid = BuildCaseGrid(run_on, relaxation_case);
  if (!test_grid.has_value()) {
    return std::unexpected(ToPressureFailure(test_grid.error()));
  }
  const grid::CellBlockRange blocks = test_grid->grid.all_blocks();
  const std::size_t place_count = std::size_t{blocks.block_count} * grid::kFacePlacesPerBlock;
  const std::uint64_t memory_bytes = ComputeRunMemoryPieceBytes(place_count * sizeof(double));
  std::expected<RunMemory, BufferError> run_memory = BuildRunMemory(run_on, memory_bytes);
  if (!run_memory.has_value()) {
    return std::unexpected(ToPressureFailure(run_memory.error(), memory_bytes));
  }
  std::expected<grid::FaceValues<double>, grid::GridFailure> velocity =
      grid::BuildFaceValues<double>(test_grid->grid, *run_memory);
  if (!velocity.has_value()) {
    return std::unexpected(ToPressureFailure(velocity.error()));
  }
  std::vector<double> starting_velocity(place_count);
  for (std::size_t place = 0; place < place_count; ++place) {
    starting_velocity[place] = ComputeStartingVelocity(place);
  }
  const std::expected<void, grid::GridFailure> written = grid::WriteValues<double>(starting_velocity, &*velocity);
  if (!written.has_value()) {
    return std::unexpected(ToPressureFailure(written.error()));
  }
  const std::expected<ReadyOpenSea, PressureFailure> open_sea =
      BuildOpenSea(BuildSettings(relaxation_case), kRelaxationGravity);
  if (!open_sea.has_value()) {
    return std::unexpected(open_sea.error());
  }
  return RelaxationScene{
      .test_grid = std::move(*test_grid),
      .run_memory = std::move(*run_memory),
      .velocity = std::move(*velocity),
      .starting_velocity = std::move(starting_velocity),
      .open_sea = *open_sea,
      .blocks = blocks,
      .step_end_time = relaxation_case.step_end_time,
      .step_duration = relaxation_case.step_duration,
  };
}

std::expected<std::vector<double>, PressureFailure> ReadFaceVelocity(const RelaxationScene& scene) {
  std::vector<double> everything(std::size_t{scene.velocity.block_count()} * grid::kFacePlacesPerBlock);
  const std::expected<void, grid::GridFailure> read = grid::ReadValues(scene.velocity, everything);
  if (!read.has_value()) {
    return std::unexpected(ToPressureFailure(read.error()));
  }
  return everything;
}

std::vector<double> ComputeReferenceVelocity(const RelaxationScene& scene) {
  const grid::GridTables tables = scene.test_grid.grid.tables(RunOn::kCpu);
  const OpenSeaSettings& settings = scene.open_sea.settings();
  std::vector<double> reference = scene.starting_velocity;
  for (std::size_t place = 0; place < reference.size(); ++place) {
    if (tables.face_piece_kinds[place] == grid::FacePieceKind::kNotAPiece) {
      continue;
    }
    const grid::FacePlaceIndex face = {.value = static_cast<std::uint32_t>(place)};
    const Vec3 face_centre = grid::ComputeFacePosition(tables, face);
    const double open_sea_distance = ComputeDistanceFromSide(settings, settings.open_sea_side, face_centre);
    const double outlet_distance = ComputeDistanceFromSide(settings, settings.outlet_side, face_centre);
    if (settings.open_sea_pull_rate > 0 && open_sea_distance < settings.open_sea_zone_width) {
      const OpenSeaWaveAtPoint wave = ComputeOpenSeaWave(scene.open_sea, face_centre, scene.step_end_time);
      reference[place] = ComputePulledVelocity(
          {
              .velocity = reference[place],
              .target = ComputeOnAxis(wave.velocity, grid::ToAxis(face)),
              .distance_from_side = open_sea_distance,
          },
          {.width = settings.open_sea_zone_width, .pull_rate = settings.open_sea_pull_rate},
          scene.step_duration
      );
    } else if (settings.outlet_pull_rate > 0 && outlet_distance < settings.outlet_zone_width) {
      reference[place] = ComputePulledVelocity(
          {.velocity = reference[place], .target = 0.0, .distance_from_side = outlet_distance},
          {.width = settings.outlet_zone_width, .pull_rate = settings.outlet_pull_rate},
          scene.step_duration
      );
    }
  }
  return reference;
}

OpenSeaRelaxationCall BuildReplayCall(RelaxationScene& scene) {
  const OpenSeaSettings& settings = scene.open_sea.settings();
  const auto build_zone = [&settings](contact::DomainSide side, double width, double pull_rate) {
    const SideOnAxis on_axis = ToSideOnAxis(side);
    const Vec3 corner = on_axis.is_low ? settings.domain_box.low_corner : settings.domain_box.high_corner;
    const double side_coordinate = ComputeOnAxis(corner, on_axis.axis);
    return OpenSeaZone{
        .axis = on_axis.axis,
        .side_coordinate = side_coordinate,
        .inner_coordinate = side_coordinate + (on_axis.is_low ? width : -width),
        .pull_rate = pull_rate,
    };
  };
  return {
      .tables = scene.test_grid.grid.tables(RunOn::kCpu),
      .blocks = scene.blocks,
      .wave = scene.open_sea.stokes_wave(),
      .open_sea_zone = build_zone(settings.open_sea_side, settings.open_sea_zone_width, settings.open_sea_pull_rate),
      .outlet_zone = build_zone(settings.outlet_side, settings.outlet_zone_width, settings.outlet_pull_rate),
      .step_end_time = scene.step_end_time,
      .step_duration = scene.step_duration,
      .face_velocity = scene.velocity.data(),
  };
}

}  // namespace fluidity::pressure
