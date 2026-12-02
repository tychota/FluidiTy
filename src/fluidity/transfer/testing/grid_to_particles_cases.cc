#include "fluidity/transfer/testing/grid_to_particles_cases.h"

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
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/particles/particle_fields.h"
#include "fluidity/particles/particles.h"
#include "fluidity/transfer/face_value_types.h"
#include "fluidity/transfer/failure_mapping.h"
#include "fluidity/transfer/grid_at_particle.h"
#include "fluidity/transfer/grid_snapshot.h"
#include "fluidity/transfer/grid_to_particles.h"
#include "fluidity/transfer/material_set.h"
#include "fluidity/transfer/testing/transfer_scenes.h"
#include "fluidity/transfer/transfer_arrays.h"
#include "fluidity/transfer/transfer_error.h"

namespace fluidity::transfer {
namespace {

constexpr int kFacePlaces = grid::kFacePlacesPerBlock;
constexpr int kCellPlaces = grid::kCellPlacesPerBlock;
constexpr double kCellWidth = 0.1;  // m. The width of the cells the particles of every case are in.
constexpr contact::PlateSide kNoPlateSide = {};
constexpr contact::PlateSide kAgainstPlate = {.plate_id = kPlateId, .side = contact::SolidSide::kAgainstNormal};
using FaceVelocityFunction = std::function<double(Vec3 face_position, Axis axis)>;

// The change B of the field a + B x, and the value a at the origin: B's matrix line for `axis` is kFieldChange[axis].
constexpr std::array<Vec3, 3> kFieldChange = {
    Vec3{.x = 0.5, .y = -0.25, .z = 0.125},
    Vec3{.x = -0.375, .y = 0.5, .z = 0.25},
    Vec3{.x = 0.125, .y = 0.25, .z = -0.5},
};
constexpr Vec3 kFieldAtOrigin = {.x = 0.3, .y = -0.2, .z = 0.1};
constexpr std::array<Vec3, 3> kFieldChangeAfterPressure = {
    Vec3{.x = 0.25, .y = 0.125, .z = -0.5},
    Vec3{.x = 0.625, .y = -0.25, .z = 0.125},
    Vec3{.x = -0.25, .y = 0.375, .z = 0.5},
};
constexpr Vec3 kFieldAtOriginAfterPressure = {.x = 0.45, .y = 0.15, .z = -0.35};
constexpr double kLargeConstant = 1073741824.0;  // m/s. 2^30: with steps of 0.25 every face value is exact.
constexpr Vec3 kReasonOwnMotion = {.x = 0.02, .y = -0.03, .z = 0.04};
constexpr std::uint8_t kFlagsWithoutOwnMotion = particles::kCarriesFittedChange;
constexpr std::uint8_t kFlagsWithOwnMotion = particles::kCarriesFittedChange | particles::kHasOwnMotion;
constexpr std::uint8_t kRecordPatternByte = 0xA5;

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

// The field u_x = x^2, zero on the other axes.
double ComputeSquareField(Vec3 position, Axis axis) {
  return axis == Axis::kX ? position.x * position.x : 0.0;
}

// u_x = 2^30 + 0.25 k_x - 0.125 k_y + 0.0625 k_z, with k the face position in cell widths rounded to a whole number.
double ComputeFieldOnTheIntegerStep(Vec3 face_position, Axis axis) {
  if (axis != Axis::kX) {
    return 0.0;
  }
  const double steps_x = std::round(face_position.x / kCellWidth);
  const double steps_y = std::round(face_position.y / kCellWidth);
  const double steps_z = std::round(face_position.z / kCellWidth);
  return kLargeConstant + (0.25 * steps_x) - (0.125 * steps_y) + (0.0625 * steps_z);
}

constexpr Vec3 kOldVelocity = {.x = 0.3, .y = -0.2, .z = 0.1};
constexpr double kGravityStep = 0.01 * -9.81;  // m/s. One step of gravity on the Z faces.

double ComputeOldVelocity(Vec3 /*face_position*/, Axis axis) {
  if (axis == Axis::kX) {
    return kOldVelocity.x;
  }
  return axis == Axis::kY ? kOldVelocity.y : kOldVelocity.z;
}

double ComputeVelocityAfterGravity(Vec3 face_position, Axis axis) {
  return ComputeOldVelocity(face_position, axis) + (axis == Axis::kZ ? kGravityStep : 0.0);
}

// The X faces on the plane x = 0.6 m: where the field after pressure is 1e30 and no solve wrote the face.
bool ComputeIsOnUnsolvedPlane(Vec3 face_position, Axis axis) {
  return axis == Axis::kX && std::abs(face_position.x - 0.6) < 1e-9;
}

// The grid of `kind` on `run_on`.
std::expected<grid::TestGrid, grid::GridFailure> BuildGridOfKind(SceneGridKind kind, RunOn run_on) {
  switch (kind) {
    case SceneGridKind::kUniform:
      return BuildUniformGrid(run_on);
    case SceneGridKind::kSizeStep:
      return BuildSizeStepGrid(run_on);
    case SceneGridKind::kOneLayer:
      return BuildOneLayerGrid(run_on);
  }
  return std::unexpected(grid::GridFailure{.error = grid::GridError::kBadInput});
}

TransferFailure BuildInternalFault() {
  return TransferFailure{.error = TransferError::kInternalFault};
}

template <typename Value>
std::expected<std::vector<Value>, TransferFailure> ReadAllFaces(const grid::FaceValues<Value>& values) {
  std::vector<Value> everything(std::size_t{values.block_count()} * kFacePlaces);
  const std::expected<void, grid::GridFailure> read = grid::ReadValues(values, everything);
  if (!read.has_value()) {
    return std::unexpected(ToTransferFailure(read.error()));
  }
  return everything;
}

template <typename Value>
std::expected<void, TransferFailure>
WriteAllFaces(const std::vector<Value>& everything, grid::FaceValues<Value>& values) {
  const std::expected<void, grid::GridFailure> written =
      grid::WriteValues<Value, grid::kFacePlacesPerBlock>(everything, &values);
  if (!written.has_value()) {
    return std::unexpected(ToTransferFailure(written.error()));
  }
  return {};
}

// Copies the bound part of `from` to `to`, which may be on another processor.
template <typename Value>
std::expected<void, TransferFailure> CopyAllFaces(const grid::FaceValues<Value>& from, grid::FaceValues<Value>& to) {
  const std::expected<std::vector<Value>, TransferFailure> everything = ReadAllFaces(from);
  if (!everything.has_value()) {
    return std::unexpected(everything.error());
  }
  return WriteAllFaces(*everything, to);
}

// Copies every array of `from` to `to` (built for the same grid kind), and sets the descriptive fields. `version` is
// the grid version `to` is bound to. filled_from_solved is copied when both have room.
std::expected<void, TransferFailure>
CopySnapshot(const GridSnapshot& from, GridSnapshot& to, grid::GridVersion version) {
  const std::array<std::expected<void, TransferFailure>, 6> copies = {
      CopyAllFaces(from.velocity, to.velocity),
      CopyAllFaces(from.value_kind, to.value_kind),
      CopyAllFaces(from.is_source, to.is_source),
      CopyAllFaces(from.side, to.side),
      CopyAllFaces(from.outside_solid, to.outside_solid),
      CopyAllFaces(from.filled, to.filled),
  };
  for (const std::expected<void, TransferFailure>& copy : copies) {
    if (!copy.has_value()) {
      return copy;
    }
  }
  if (from.filled_from_solved.max_cell_blocks() != 0 && to.filled_from_solved.max_cell_blocks() != 0) {
    if (const std::expected<void, TransferFailure> copied =
            CopyAllFaces(from.filled_from_solved, to.filled_from_solved);
        !copied.has_value()) {
      return copied;
    }
  }
  to.time = from.time;
  to.material_set = from.material_set;
  to.grid_version = version;
  to.step_try = from.step_try;
  return {};
}

// A face place that holds a face piece.
bool ComputeIsFacePiece(const grid::GridTables& tables, std::size_t place) {
  return tables.face_piece_kinds[place] != grid::FacePieceKind::kNotAPiece;
}

// The face places within 0.16 m (on each axis) of `position`: those a particle there reaches.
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

std::vector<WeightedFace> FindPositiveWeightFaces(const grid::GridTables& tables, Vec3 position, Axis axis) {
  grid::GridError grid_error = grid::GridError::kNone;
  const grid::NearbyFaceList list =
      grid::FindNearbyFaces(tables, position, axis, grid::CellBlockIndex{.value = grid::kNoIndex}, &grid_error);
  std::vector<WeightedFace> faces;
  if (grid_error != grid::GridError::kNone) {
    return faces;
  }
  const grid::NearbyFaceWeights weights =
      grid::ComputeNearbyFaceWeights(tables, list, position, grid::ToMaskOfAll(list));
  for (int face_number = 0; face_number < list.count; ++face_number) {
    const grid::FaceWeight face_weight = grid::ComputeFaceWeight(tables, weights, face_number);
    if (face_weight.weight > 0.0) {
      faces.push_back({.place = list.faces[face_number].value, .weight = face_weight.weight});
    }
  }
  return faces;
}

// The place of the face of `axis` with the largest weight at `position`, or kNoIndex when no face has a weight.
std::uint32_t FindHeaviestFace(const grid::GridTables& tables, Vec3 position, Axis axis) {
  const std::vector<WeightedFace> faces = FindPositiveWeightFaces(tables, position, axis);
  const auto heaviest = std::ranges::max_element(faces, {}, &WeightedFace::weight);
  return heaviest == faces.end() ? grid::kNoIndex : heaviest->place;
}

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

// The records of every material start as the byte 0xA5, so an entry no call wrote is the same on both processors.
std::expected<void, TransferFailure> ApplyRecordPattern(std::vector<Buffer<GridAtParticle>>& buffers) {
  for (Buffer<GridAtParticle>& buffer : buffers) {
    std::vector<GridAtParticle> pattern(buffer.size());
    std::ranges::fill(std::as_writable_bytes(std::span<GridAtParticle>(pattern)), std::byte{kRecordPatternByte});
    const std::expected<void, BufferError> written =
        WriteBuffer<GridAtParticle>(std::span<const GridAtParticle>(pattern), buffer);
    if (!written.has_value()) {
      return std::unexpected(ToTransferFailure(written.error(), 0));
    }
  }
  return {};
}

// The number of particles of each material of `specs`.
std::vector<std::size_t>
ComputeParticleCountsOfMaterials(const std::vector<ParticleSpec>& specs, std::size_t material_count) {
  std::vector<std::size_t> counts(material_count, 0);
  for (const ParticleSpec& spec : specs) {
    ++counts[spec.material_index];
  }
  return counts;
}

// Gives the stage scene its meta and its record pattern: the scene is then complete.
std::expected<StageScene, TransferFailure> BuildFinishedStageScene(
    StageScene scene,
    SceneGridKind grid_kind,
    std::vector<SceneMaterialKind> kinds,
    std::vector<ParticleSpec> specs
) {
  scene.grid_kind = grid_kind;
  scene.kinds = std::move(kinds);
  scene.specs = std::move(specs);
  if (const std::expected<void, TransferFailure> patterned = ApplyRecordPattern(scene.grid_at_particles);
      !patterned.has_value()) {
    return std::unexpected(patterned.error());
  }
  return scene;
}

// Moves what a call needs out of `field`, a scene of one material of kind `kind`.
StageScene ToStageScene(FieldScene&& field) {
  StageScene scene;
  scene.test_grid = std::move(field.test_grid);
  scene.scene_particles = std::make_unique<SceneParticles>(std::move(field.scene_particles));
  scene.scene_arrays = std::make_unique<SceneArrays>(std::move(field.scene_arrays));
  scene.face_values = std::make_unique<GridFromParticlesWithMemory>(std::move(field.face_values));
  scene.material_is_counted = field.material_is_counted;
  scene.grid_at_particles = std::move(field.grid_at_particles);
  return scene;
}

// What a scene of two functions is made of.
struct FieldStageInputs {
  SceneGridKind grid_kind = SceneGridKind::kUniform;
  SceneMaterialKind kind = SceneMaterialKind::kLiquidWithPlateSide;
  std::vector<ParticleSpec> specs;
  std::vector<contact::Solid> solids;
  FaceVelocityFunction field_before_forces;
  FaceVelocityFunction field_after_pressure;
};

// Builds the field scene on the CPU, and the stage scene from it.
std::expected<FieldScene, TransferFailure> BuildFieldOfInputs(const FieldStageInputs& inputs) {
  auto test_grid = BuildGridOfKind(inputs.grid_kind, RunOn::kCpu);
  if (!test_grid.has_value()) {
    return std::unexpected(ToTransferFailure(test_grid.error()));
  }
  return BuildFieldScene(
      *std::move(test_grid),
      inputs.specs,
      inputs.kind,
      inputs.solids,
      inputs.field_before_forces,
      inputs.field_after_pressure
  );
}

std::expected<StageScene, TransferFailure> BuildFieldStage(const FieldStageInputs& inputs) {
  auto field = BuildFieldOfInputs(inputs);
  if (!field.has_value()) {
    return std::unexpected(field.error());
  }
  return BuildFinishedStageScene(ToStageScene(std::move(*field)), inputs.grid_kind, {inputs.kind}, inputs.specs);
}

// The scene of one particle in one of the four situations the value tests run in.
struct FieldCase {
  std::string name;
  SceneGridKind grid_kind;
  Vec3 position;  // m, world.
  bool has_plate;  // A plate at x = 0.6 m; the particle is on its side against the normal.
};

// The size-step case stands at x = 0.84 m, not 0.85 m: from x = 0.85 m the plane x = 1.0 m is exactly 1.5 widths away.
std::vector<FieldCase> BuildFieldCases() {
  return {
      FieldCase{
          .name = "UniformInterior",
          .grid_kind = SceneGridKind::kUniform,
          .position = {.x = 0.534, .y = 0.571, .z = 0.547},
          .has_plate = false,
      },
      FieldCase{
          .name = "SizeStep",
          .grid_kind = SceneGridKind::kSizeStep,
          .position = {.x = 0.84, .y = 0.437, .z = 0.321},
          .has_plate = false,
      },
      FieldCase{
          .name = "DomainSide",
          .grid_kind = SceneGridKind::kUniform,
          .position = {.x = 0.04, .y = 0.551, .z = 0.563},
          .has_plate = false,
      },
      FieldCase{
          .name = "PlateWithFill",
          .grid_kind = SceneGridKind::kUniform,
          .position = {.x = 0.57, .y = 0.543, .z = 0.557},
          .has_plate = true,
      },
  };
}

// The stage scene of one particle of `field_case` with velocity `velocity` and the two fields.
std::expected<StageScene, TransferFailure> BuildOneParticleStage(
    const FieldCase& field_case,
    Vec3 velocity,
    FaceVelocityFunction field_before_forces,
    FaceVelocityFunction field_after_pressure
) {
  ParticleSpec spec;
  spec.position = field_case.position;
  spec.velocity = velocity;
  spec.mass = 1e-3;
  if (field_case.has_plate) {
    spec.plate_side = kAgainstPlate;
  }
  FieldStageInputs inputs;
  inputs.grid_kind = field_case.grid_kind;
  inputs.specs = {spec};
  if (field_case.has_plate) {
    inputs.solids = {PlateAtX(0.6)};
  }
  inputs.field_before_forces = std::move(field_before_forces);
  inputs.field_after_pressure = std::move(field_after_pressure);
  return BuildFieldStage(inputs);
}

// Writes the kind `kind_of_face` to the marked faces: the heaviest face of `axis` at each position, in the snapshot.
std::expected<void, TransferFailure>
ApplyTooFewMarks(GridSnapshot& snapshot, const grid::GridTables& tables, std::span<const std::pair<Vec3, Axis>> marks) {
  auto kinds = ReadAllFaces(snapshot.value_kind);
  if (!kinds.has_value()) {
    return std::unexpected(kinds.error());
  }
  for (const std::pair<Vec3, Axis>& mark : marks) {
    const std::uint32_t place = FindHeaviestFace(tables, mark.first, mark.second);
    if (place == grid::kNoIndex) {
      return std::unexpected(BuildInternalFault());
    }
    (*kinds)[place] = FaceValueKind::kTooFewParticles;
  }
  return WriteAllFaces(*kinds, snapshot.value_kind);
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

// The arrays of one snapshot that the filled-face edits change, on the CPU.
struct SnapshotArrays {
  std::vector<std::uint8_t> is_source;
  std::vector<FilledVelocitiesAtFace> filled;
};

std::expected<SnapshotArrays, TransferFailure> ReadSnapshotArrays(const GridSnapshot& snapshot) {
  auto is_source = ReadAllFaces(snapshot.is_source);
  auto filled = ReadAllFaces(snapshot.filled);
  if (!is_source.has_value()) {
    return std::unexpected(is_source.error());
  }
  if (!filled.has_value()) {
    return std::unexpected(filled.error());
  }
  return SnapshotArrays{.is_source = std::move(*is_source), .filled = std::move(*filled)};
}

std::expected<void, TransferFailure> WriteSnapshotArrays(const SnapshotArrays& arrays, GridSnapshot& snapshot) {
  if (const std::expected<void, TransferFailure> written = WriteAllFaces(arrays.is_source, snapshot.is_source);
      !written.has_value()) {
    return written;
  }
  return WriteAllFaces(arrays.filled, snapshot.filled);
}

// Does that for every face near `position`. Returns how many entries it changed.
std::size_t ApplyFilledKindNear(const grid::GridTables& tables, Vec3 position, FillKind kind, SnapshotArrays& arrays) {
  std::size_t changed_count = 0;
  for (const std::uint32_t place : FindFacePlacesNear(tables, position)) {
    changed_count += ApplyFilledKindToFace(place, kNoPlateSide, kind, arrays.is_source, arrays.filled);
  }
  return changed_count;
}

// The nine particles of the reasons test: each reason, in the same field in both snapshots with 12 cells on each axis
// and no plate. The first that applies, in enum order: a new particle with a marked face is new, not too few.
std::expected<StageScene, TransferFailure> BuildEachReasonStage() {
  struct ReasonCase {
    std::uint8_t flags;
    std::optional<std::pair<bool, Axis>>
        edit;  // The snapshot before the forces (true) or after pressure, and the axis.
  };
  const std::array<ReasonCase, 9> cases = {
      ReasonCase{.flags = kFlagsWithOwnMotion, .edit = std::nullopt},
      ReasonCase{.flags = kFlagsWithoutOwnMotion, .edit = std::nullopt},
      ReasonCase{.flags = kFlagsWithOwnMotion, .edit = std::pair{true, Axis::kX}},
      ReasonCase{.flags = kFlagsWithOwnMotion, .edit = std::pair{true, Axis::kY}},
      ReasonCase{.flags = kFlagsWithOwnMotion, .edit = std::pair{true, Axis::kZ}},
      ReasonCase{.flags = kFlagsWithOwnMotion, .edit = std::pair{false, Axis::kX}},
      ReasonCase{.flags = kFlagsWithOwnMotion, .edit = std::pair{false, Axis::kY}},
      ReasonCase{.flags = kFlagsWithOwnMotion, .edit = std::pair{false, Axis::kZ}},
      ReasonCase{.flags = kFlagsWithoutOwnMotion, .edit = std::pair{true, Axis::kX}},
  };
  FieldStageInputs inputs;
  inputs.field_before_forces = ComputeLinearField;
  inputs.field_after_pressure = ComputeLinearField;
  std::vector<std::pair<Vec3, Axis>> marks_before;
  std::vector<std::pair<Vec3, Axis>> marks_after;
  for (std::size_t index = 0; index < cases.size(); ++index) {
    const Vec3 position = ComputeLatticePosition(index);
    inputs.specs.push_back(BuildReasonSpec(position, cases[index].flags, kNoPlateSide));
    if (const auto& edit = cases[index].edit; edit.has_value()) {
      (edit->first ? marks_before : marks_after).emplace_back(position, edit->second);
    }
  }
  auto stage = BuildFieldStage(inputs);
  if (!stage.has_value()) {
    return stage;
  }
  const grid::GridTables tables = stage->grid_on_cpu().tables(RunOn::kCpu);
  if (const auto marked = ApplyTooFewMarks(stage->scene_arrays->before_forces, tables, marks_before);
      !marked.has_value()) {
    return std::unexpected(marked.error());
  }
  if (const auto marked = ApplyTooFewMarks(stage->scene_arrays->after_pressure, tables, marks_after);
      !marked.has_value()) {
    return std::unexpected(marked.error());
  }
  return stage;
}

// One layer of cells in z: the faces of a particle span only two Z planes, so the spread of its X faces has no third
// direction. Four particles: a new one, one with a too-few X face after pressure, one with a filled X face after
// pressure, and one with none of these, which gets kSpreadNotInvertible.
std::expected<StageScene, TransferFailure> BuildOneLayerStage() {
  FieldStageInputs inputs;
  inputs.grid_kind = SceneGridKind::kOneLayer;
  inputs.specs = {
      BuildReasonSpec({.x = 0.234, .y = 0.246, .z = 0.547}, kFlagsWithoutOwnMotion, kNoPlateSide),
      BuildReasonSpec({.x = 0.571, .y = 0.246, .z = 0.547}, kFlagsWithOwnMotion, kNoPlateSide),
      BuildReasonSpec({.x = 0.917, .y = 0.246, .z = 0.547}, kFlagsWithOwnMotion, kNoPlateSide),
      BuildReasonSpec({.x = 0.571, .y = 0.583, .z = 0.547}, kFlagsWithOwnMotion, kNoPlateSide),
  };
  inputs.field_before_forces = ComputeLinearField;
  inputs.field_after_pressure = ComputeLinearField;
  auto stage = BuildFieldStage(inputs);
  if (!stage.has_value()) {
    return stage;
  }
  const grid::GridTables tables = stage->grid_on_cpu().tables(RunOn::kCpu);
  GridSnapshot& after_pressure = stage->scene_arrays->after_pressure;
  const std::array<std::pair<Vec3, Axis>, 1> marks = {std::pair{inputs.specs[1].position, Axis::kX}};
  if (const auto marked = ApplyTooFewMarks(after_pressure, tables, marks); !marked.has_value()) {
    return std::unexpected(marked.error());
  }
  auto arrays = ReadSnapshotArrays(after_pressure);
  if (!arrays.has_value()) {
    return std::unexpected(arrays.error());
  }
  const std::uint32_t place = FindHeaviestFace(tables, inputs.specs[2].position, Axis::kX);
  if (place == grid::kNoIndex
      || ApplyFilledKindToFace(place, kNoPlateSide, FillKind::kNearestSource, arrays->is_source, arrays->filled) != 1) {
    return std::unexpected(BuildInternalFault());
  }
  if (const auto written = WriteSnapshotArrays(*arrays, after_pressure); !written.has_value()) {
    return std::unexpected(written.error());
  }
  return stage;
}

// What a filled-face scene does to the faces around one particle.
struct FilledCase {
  std::optional<FillKind> kind_before_forces;  // Set on the faces near the particle; empty: unchanged.
  std::optional<FillKind> kind_after_pressure;
  bool is_too_few_after_pressure;  // Also mark the heaviest X face kTooFewParticles after pressure.
};

// Particles at x = 0.571 m, on lattice points apart in y and z. A face no particle's weight reaches is no source: the
// particle reads the entry of `filled`, whatever the entry's kind says. The first, whose faces are unchanged, is the
// control.
std::expected<StageScene, TransferFailure> BuildFilledFacesStage() {
  const std::array<FilledCase, 8> cases = {
      FilledCase{
          .kind_before_forces = std::nullopt,
          .kind_after_pressure = std::nullopt,
          .is_too_few_after_pressure = false,
      },
      FilledCase{
          .kind_before_forces = FillKind::kNearestSource,
          .kind_after_pressure = std::nullopt,
          .is_too_few_after_pressure = false,
      },
      FilledCase{
          .kind_before_forces = FillKind::kSolidVelocity,
          .kind_after_pressure = std::nullopt,
          .is_too_few_after_pressure = false,
      },
      FilledCase{
          .kind_before_forces = FillKind::kFitted,
          .kind_after_pressure = std::nullopt,
          .is_too_few_after_pressure = false,
      },
      FilledCase{
          .kind_before_forces = std::nullopt,
          .kind_after_pressure = FillKind::kNearestSource,
          .is_too_few_after_pressure = false,
      },
      FilledCase{
          .kind_before_forces = std::nullopt,
          .kind_after_pressure = FillKind::kSolidVelocity,
          .is_too_few_after_pressure = false,
      },
      FilledCase{
          .kind_before_forces = FillKind::kNearestSource,
          .kind_after_pressure = FillKind::kNearestSource,
          .is_too_few_after_pressure = false,
      },
      FilledCase{
          .kind_before_forces = FillKind::kNearestSource,
          .kind_after_pressure = std::nullopt,
          .is_too_few_after_pressure = true,
      },
  };
  FieldStageInputs inputs;
  inputs.field_before_forces = ComputeLinearField;
  inputs.field_after_pressure = ComputeLinearField;
  for (std::size_t index = 0; index < cases.size(); ++index) {
    const Vec3 position = {.x = kLatticeX[1], .y = kLatticeY[index % 3], .z = kLatticeZ[index / 3]};
    inputs.specs.push_back(BuildReasonSpec(position, kFlagsWithOwnMotion, kNoPlateSide));
  }
  auto stage = BuildFieldStage(inputs);
  if (!stage.has_value()) {
    return stage;
  }
  const grid::GridTables tables = stage->grid_on_cpu().tables(RunOn::kCpu);
  auto before = ReadSnapshotArrays(stage->scene_arrays->before_forces);
  auto after = ReadSnapshotArrays(stage->scene_arrays->after_pressure);
  if (!before.has_value() || !after.has_value()) {
    return std::unexpected(BuildInternalFault());
  }
  std::vector<std::pair<Vec3, Axis>> too_few_marks;
  for (std::size_t index = 0; index < cases.size(); ++index) {
    const Vec3 position = inputs.specs[index].position;
    const FilledCase& filled_case = cases[index];
    if (filled_case.kind_before_forces.has_value()
        && ApplyFilledKindNear(tables, position, *filled_case.kind_before_forces, *before) == 0) {
      return std::unexpected(BuildInternalFault());
    }
    if (filled_case.kind_after_pressure.has_value()
        && ApplyFilledKindNear(tables, position, *filled_case.kind_after_pressure, *after) == 0) {
      return std::unexpected(BuildInternalFault());
    }
    if (cases[index].is_too_few_after_pressure) {
      too_few_marks.emplace_back(position, Axis::kX);
    }
  }
  if (const auto written = WriteSnapshotArrays(*before, stage->scene_arrays->before_forces); !written.has_value()) {
    return std::unexpected(written.error());
  }
  if (const auto written = WriteSnapshotArrays(*after, stage->scene_arrays->after_pressure); !written.has_value()) {
    return std::unexpected(written.error());
  }
  if (const auto marked = ApplyTooFewMarks(stage->scene_arrays->after_pressure, tables, too_few_marks);
      !marked.has_value()) {
    return std::unexpected(marked.error());
  }
  return stage;
}

// One filled face of one axis: each of six particles has the heaviest face of one axis filled, before the forces or
// after pressure.
std::expected<StageScene, TransferFailure> BuildFilledFaceOnOneAxisStage() {
  struct AxisCase {
    bool is_before_forces;
    Axis axis;
  };
  const std::array<AxisCase, 6> cases = {
      AxisCase{.is_before_forces = true, .axis = Axis::kX},
      AxisCase{.is_before_forces = true, .axis = Axis::kY},
      AxisCase{.is_before_forces = true, .axis = Axis::kZ},
      AxisCase{.is_before_forces = false, .axis = Axis::kX},
      AxisCase{.is_before_forces = false, .axis = Axis::kY},
      AxisCase{.is_before_forces = false, .axis = Axis::kZ},
  };
  FieldStageInputs inputs;
  inputs.field_before_forces = ComputeLinearField;
  inputs.field_after_pressure = ComputeLinearField;
  for (std::size_t index = 0; index < cases.size(); ++index) {
    inputs.specs.push_back(BuildReasonSpec(ComputeLatticePosition(index), kFlagsWithOwnMotion, kNoPlateSide));
  }
  auto stage = BuildFieldStage(inputs);
  if (!stage.has_value()) {
    return stage;
  }
  const grid::GridTables tables = stage->grid_on_cpu().tables(RunOn::kCpu);
  auto before = ReadSnapshotArrays(stage->scene_arrays->before_forces);
  auto after = ReadSnapshotArrays(stage->scene_arrays->after_pressure);
  if (!before.has_value() || !after.has_value()) {
    return std::unexpected(BuildInternalFault());
  }
  for (std::size_t index = 0; index < cases.size(); ++index) {
    const std::uint32_t place = FindHeaviestFace(tables, inputs.specs[index].position, cases[index].axis);
    SnapshotArrays& arrays = cases[index].is_before_forces ? *before : *after;
    if (place == grid::kNoIndex
        || ApplyFilledKindToFace(place, kNoPlateSide, FillKind::kNearestSource, arrays.is_source, arrays.filled) != 1) {
      return std::unexpected(BuildInternalFault());
    }
  }
  if (const auto written = WriteSnapshotArrays(*before, stage->scene_arrays->before_forces); !written.has_value()) {
    return std::unexpected(written.error());
  }
  if (const auto written = WriteSnapshotArrays(*after, stage->scene_arrays->after_pressure); !written.has_value()) {
    return std::unexpected(written.error());
  }
  return stage;
}

// What a scene with a solve is made of, on the uniform grid with no plate.
struct SolvedStageInputs {
  std::vector<ParticleSpec> specs;
  FaceVelocityFunction field_before_forces;
  FaceVelocityFunction field_after_pressure;
  // A face is solved when this says so at its centre and axis.
  std::function<bool(Vec3 face_position, Axis axis)> is_face_solved;
  std::vector<Vec3> solved_cell_positions;  // A cell is solved when it holds one of these.
  bool is_solved_cells_read = true;
};

// 1 for each face place whose face `is_face_solved` says is solved at its centre and axis, else 0.
std::vector<std::uint8_t> ComputeSolvedFaceFlags(
    const grid::GridTables& tables,
    const std::function<bool(Vec3 face_position, Axis axis)>& is_face_solved
) {
  std::vector<std::uint8_t> face_flags(std::size_t{tables.block_count} * kFacePlaces);
  for (std::size_t place = 0; place < face_flags.size(); ++place) {
    if (ComputeIsFacePiece(tables, place)) {
      const grid::FacePlaceIndex face = {.value = static_cast<std::uint32_t>(place)};
      face_flags[place] = is_face_solved(grid::ComputeFacePosition(tables, face), grid::ToAxis(face)) ? 1 : 0;
    }
  }
  return face_flags;
}

// Builds the scene of the particles of `inputs` with a solve: the after-pressure snapshot is saved with the flags of
// the solved faces, over the blocks that hold the faces the particles read (a fill is costly where no solved source
// exists).
std::expected<StageScene, TransferFailure> BuildSolvedStage(const SolvedStageInputs& inputs) {
  FieldStageInputs field_inputs;
  field_inputs.specs = inputs.specs;
  field_inputs.field_before_forces = inputs.field_before_forces;
  field_inputs.field_after_pressure = inputs.field_after_pressure;
  auto field = BuildFieldOfInputs(field_inputs);
  if (!field.has_value()) {
    return std::unexpected(field.error());
  }
  const grid::StaggeredGrid& staggered_grid = field->test_grid->grid;
  const grid::GridTables tables = staggered_grid.tables(RunOn::kCpu);
  auto solved_arrays = BuildSceneArrays(
      RunOn::kCpu,
      field->scene_particles.owner->particles,
      staggered_grid,
      1,
      FilledFromSolved::kKept
  );
  if (!solved_arrays.has_value()) {
    return std::unexpected(solved_arrays.error());
  }
  const std::size_t face_place_count = std::size_t{tables.block_count} * kFacePlaces;
  const std::size_t cell_place_count = std::size_t{tables.block_count} * kCellPlaces;
  auto face_memory = BuildRunMemory(RunOn::kCpu, ComputeRunMemoryPieceBytes(face_place_count));
  auto cell_memory = BuildRunMemory(RunOn::kCpu, ComputeRunMemoryPieceBytes(cell_place_count));
  if (!face_memory.has_value() || !cell_memory.has_value()) {
    return std::unexpected(TransferFailure{.error = TransferError::kOutOfMemory});
  }
  auto owned_face_memory = std::make_unique<RunMemory>(std::move(*face_memory));
  auto owned_cell_memory = std::make_unique<RunMemory>(std::move(*cell_memory));
  auto was_solved = grid::BuildFaceValues<std::uint8_t>(staggered_grid, *owned_face_memory);
  auto cell_was_solved = grid::BuildCellValues<std::uint8_t>(staggered_grid, *owned_cell_memory);
  if (!was_solved.has_value() || !cell_was_solved.has_value()) {
    return std::unexpected(BuildInternalFault());
  }
  const std::vector<std::uint8_t> face_flags = ComputeSolvedFaceFlags(tables, inputs.is_face_solved);
  if (const auto written = WriteAllFaces(face_flags, *was_solved); !written.has_value()) {
    return std::unexpected(written.error());
  }
  std::vector<std::uint8_t> cell_flags(cell_place_count);
  for (const Vec3 position : inputs.solved_cell_positions) {
    cell_flags[grid::FindCellAt(tables, position).value] = 1;
  }
  const std::expected<void, grid::GridFailure> cells_written =
      grid::WriteValues<std::uint8_t, grid::kCellPlacesPerBlock>(cell_flags, &*cell_was_solved);
  if (!cells_written.has_value()) {
    return std::unexpected(ToTransferFailure(cells_written.error()));
  }

  // Each run of consecutive blocks that hold the faces a particle reads is filled in one call.
  std::vector<std::uint8_t> is_block_read(tables.block_count);
  for (const ParticleSpec& spec : inputs.specs) {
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
    const SaveGridInputs save_inputs = {
        .grid = staggered_grid,
        .blocks = {.first_block = first_block, .block_count = block - first_block},
        .material_is_counted = field->material_is_counted,
        .grid_from_particles = field->face_values.grid_from_particles,
        .solids = field->scene_arrays.solids_at_end,
    };
    const std::expected<void, TransferFailure> saved = SaveGridAfterPressure(
        save_inputs,
        field->velocity_after_pressure,
        &*was_solved,
        solved_arrays->after_pressure,
        solved_arrays->transfer_buffers
    );
    if (!saved.has_value()) {
      return std::unexpected(saved.error());
    }
  }
  StageScene scene = ToStageScene(std::move(*field));
  scene.solved_arrays = std::make_unique<SceneArrays>(std::move(*solved_arrays));
  scene.cell_memory = std::move(owned_cell_memory);
  scene.cell_was_solved = std::move(*cell_was_solved);
  scene.has_solved_cells = true;
  scene.is_solved_cells_read = inputs.is_solved_cells_read;
  return BuildFinishedStageScene(
      std::move(scene),
      SceneGridKind::kUniform,
      {SceneMaterialKind::kLiquidWithPlateSide},
      inputs.specs
  );
}

constexpr Vec3 kSolvedPosition = {.x = 0.534, .y = 0.571, .z = 0.547};

// The faces on the plane x = 0.6 m hold 1e30 m/s after pressure and no solve wrote them; every other face holds the
// field. The particle stands in a solved cell, so it reads the solved faces only, unless the call is not given the
// cells.
std::expected<StageScene, TransferFailure> BuildSolvedCellStage(bool is_solved_cells_read) {
  SolvedStageInputs inputs;
  inputs.specs = {BuildReasonSpec(kSolvedPosition, kFlagsWithOwnMotion, kNoPlateSide)};
  inputs.field_before_forces = ComputeLinearField;
  inputs.field_after_pressure = [](Vec3 face_position, Axis axis) {
    return ComputeIsOnUnsolvedPlane(face_position, axis) ? 1e30 : ComputeLinearField(face_position, axis);
  };
  inputs.is_face_solved = [](Vec3 face_position, Axis axis) {
    return !ComputeIsOnUnsolvedPlane(face_position, axis);
  };
  inputs.solved_cell_positions = {kSolvedPosition};
  inputs.is_solved_cells_read = is_solved_cells_read;
  return BuildSolvedStage(inputs);
}

// Two particles in cells of one cell block; the X faces with x at or above 0.5 m are unsolved and have no solved source
// within 4 cell widths. `solved_cells` says which of the two particles stand in solved cells.
std::expected<StageScene, TransferFailure> BuildNoSolvedSourceStage(std::vector<Vec3> solved_cells) {
  const std::array<Vec3, 2> positions = {
      Vec3{.x = 1.072, .y = 0.633, .z = 0.627},
      Vec3{.x = 0.972, .y = 0.572, .z = 0.568},
  };
  SolvedStageInputs inputs;
  for (const Vec3 position : positions) {
    inputs.specs.push_back(BuildReasonSpec(position, kFlagsWithOwnMotion, kNoPlateSide));
  }
  inputs.field_before_forces = ComputeLinearField;
  inputs.field_after_pressure = ComputeLinearField;
  inputs.is_face_solved = [](Vec3 face_position, Axis axis) {
    return axis != Axis::kX || face_position.x < 0.5;
  };
  inputs.solved_cell_positions = std::move(solved_cells);
  return BuildSolvedStage(inputs);
}

// A solved particle and a spray particle far from every solved X face, which stands in an unsolved cell.
std::expected<StageScene, TransferFailure> BuildFarSprayStage() {
  const Vec3 solved_position = {.x = 0.234, .y = 0.246, .z = 0.238};
  const Vec3 spray_position = {.x = 1.072, .y = 0.583, .z = 0.574};
  SolvedStageInputs inputs;
  inputs.specs = {
      BuildReasonSpec(solved_position, kFlagsWithOwnMotion, kNoPlateSide),
      BuildReasonSpec(spray_position, kFlagsWithOwnMotion, kNoPlateSide),
  };
  inputs.field_before_forces = ComputeLinearField;
  inputs.field_after_pressure = ComputeLinearField;
  inputs.is_face_solved = [](Vec3 face_position, Axis axis) {
    return axis != Axis::kX || face_position.x < 0.5;
  };
  inputs.solved_cell_positions = {solved_position};
  return BuildSolvedStage(inputs);
}

// 200 particles inside the complete interior, each with a velocity of its own that the field does not give.
std::expected<StageScene, TransferFailure> BuildOwnVelocityStage() {
  FieldStageInputs inputs;
  inputs.kind = SceneMaterialKind::kPlainLiquid;
  inputs.specs = BuildCloud(200, {.x = 0.4, .y = 0.4, .z = 0.4}, {.x = 0.8, .y = 0.8, .z = 0.8});
  for (std::size_t particle = 0; particle < inputs.specs.size(); ++particle) {
    const auto phase = static_cast<double>(particle);
    const Vec3 position = inputs.specs[particle].position;
    inputs.specs[particle].velocity = {
        .x = ComputeLinearField(position, Axis::kX) + (0.1 * std::sin(phase)),
        .y = ComputeLinearField(position, Axis::kY) + (0.1 * std::cos(phase)),
        .z = ComputeLinearField(position, Axis::kZ) + (0.05 * std::sin(2.0 * phase)),
    };
  }
  inputs.field_before_forces = ComputeLinearField;
  inputs.field_after_pressure = ComputeLinearField;
  return BuildFieldStage(inputs);
}

// 300 particles at the old velocity; the grid saved before the forces holds the old velocity and, after pressure, one
// step of gravity more. The control saves the first snapshot after the force.
std::expected<StageScene, TransferFailure> BuildFreeFallStage(bool is_control) {
  FieldStageInputs inputs;
  inputs.kind = SceneMaterialKind::kPlainLiquid;
  inputs.specs = BuildCloud(300, {.x = 0.3, .y = 0.3, .z = 0.3}, {.x = 0.9, .y = 0.9, .z = 0.9});
  for (ParticleSpec& spec : inputs.specs) {
    spec.velocity = kOldVelocity;
  }
  inputs.field_before_forces = is_control ? FaceVelocityFunction(ComputeVelocityAfterGravity) : ComputeOldVelocity;
  inputs.field_after_pressure = ComputeVelocityAfterGravity;
  return BuildFieldStage(inputs);
}

// Saves both snapshots of a scene built from a ParticlesToGrid case, after its call: the velocity after pressure is the
// velocity of the faces, and no solve wrote the set.
std::expected<StageScene, TransferFailure> BuildCloudStage(const ParticlesToGridCase& scene_case) {
  auto scene = BuildParticlesToGridScene(RunOn::kCpu, scene_case);
  if (!scene.has_value()) {
    return std::unexpected(scene.error());
  }
  const grid::StaggeredGrid& staggered_grid = scene->test_grid->grid;
  if (const auto applied = ApplyParticlesToGridToScene(*scene, staggered_grid.all_blocks()); !applied.has_value()) {
    return std::unexpected(applied.error());
  }
  SceneArrays& arrays = scene->scene_arrays;
  const SaveGridInputs inputs = {
      .grid = staggered_grid,
      .blocks = staggered_grid.all_blocks(),
      .material_is_counted = scene->material_is_counted,
      .grid_from_particles = arrays.grid_from_particles,
      .solids = arrays.solids_at_start,
  };
  if (const auto saved = SaveGridBeforeForces(inputs, arrays.before_forces, arrays.transfer_buffers);
      !saved.has_value()) {
    return std::unexpected(saved.error());
  }
  if (const auto saved = SaveGridAfterPressure(
          inputs,
          arrays.grid_from_particles.velocity,
          nullptr,
          arrays.after_pressure,
          arrays.transfer_buffers
      );
      !saved.has_value()) {
    return std::unexpected(saved.error());
  }
  StageScene stage;
  stage.test_grid = std::move(scene->test_grid);
  stage.scene_particles = std::make_unique<SceneParticles>(std::move(scene->scene_particles));
  stage.scene_arrays = std::make_unique<SceneArrays>(std::move(scene->scene_arrays));
  stage.material_is_counted = scene->material_is_counted;
  const particles::Particles& particles_of_scene = stage.scene_particles->owner->particles;
  for (std::size_t material = 0; material < particles_of_scene.material_count(); ++material) {
    auto buffer = BuildBuffer<GridAtParticle>(RunOn::kCpu, particles_of_scene.material(material).max_particle_count);
    if (!buffer.has_value()) {
      return std::unexpected(ToTransferFailure(buffer.error(), 0));
    }
    stage.grid_at_particles.push_back(std::move(*buffer));
  }
  return BuildFinishedStageScene(std::move(stage), scene_case.grid_kind, scene_case.kinds, scene_case.specs);
}

// Three materials of 30 particles each on the one-layer grid; the mask counts the first and the last.
ParticlesToGridCase BuildMaskCase() {
  constexpr int kParticleCountOfMaterial = 30;
  ParticlesToGridCase scene_case;
  scene_case.name = "ThreeMaterialsTwoCounted";
  scene_case.grid_kind = SceneGridKind::kOneLayer;
  scene_case.kinds = {
      SceneMaterialKind::kLiquidWithPlateSide,
      SceneMaterialKind::kPlainLiquid,
      SceneMaterialKind::kPlainLiquid,
  };
  for (std::size_t material = 0; material < 3; ++material) {
    std::vector<ParticleSpec> cloud =
        BuildCloud(kParticleCountOfMaterial, {.x = 0.3, .y = 0.3, .z = 0.52}, {.x = 0.9, .y = 0.9, .z = 0.58});
    for (ParticleSpec& spec : cloud) {
      spec.material_index = material;
      spec.velocity = {.x = 1.0 + static_cast<double>(material), .y = -2.0, .z = 0.5};
      scene_case.specs.push_back(spec);
    }
  }
  scene_case.material_is_counted = {1, 0, 1};
  return scene_case;
}

// The cases of ParticlesToGrid that succeed are the first six of its list; the last three end in a failure of that
// stage.
constexpr std::size_t kParticlesToGridSuccessCount = 6;

// The stage case that wraps `build_on_cpu`.
StageCase BuildNamedCase(std::string name, std::function<std::expected<StageScene, TransferFailure>()> build_on_cpu) {
  return {.name = std::move(name), .build_on_cpu = std::move(build_on_cpu)};
}

// The field case `index` of BuildFieldCases.
FieldCase BuildFieldCaseAt(std::size_t index) {
  return BuildFieldCases()[index];
}

void ApplyFieldCases(std::vector<StageCase>& cases) {
  constexpr std::size_t kFieldCaseCount = 4;
  for (std::size_t index = 0; index < kFieldCaseCount; ++index) {
    cases.push_back(BuildNamedCase("LinearField" + BuildFieldCaseAt(index).name, [index] {
      const FieldCase field_case = BuildFieldCaseAt(index);
      return BuildOneParticleStage(
          field_case,
          ComputeLinearFieldVector(field_case.position),
          ComputeLinearField,
          ComputeLinearField
      );
    }));
  }
  for (const std::size_t index : {std::size_t{0}, std::size_t{1}}) {
    cases.push_back(BuildNamedCase("TwoFields" + BuildFieldCaseAt(index).name, [index] {
      const FieldCase field_case = BuildFieldCaseAt(index);
      const Vec3 velocity = ComputeLinearFieldVector(field_case.position) + Vec3{.x = 0.02, .y = -0.03, .z = 0.04};
      return BuildOneParticleStage(field_case, velocity, ComputeLinearField, ComputeLinearFieldAfterPressure);
    }));
  }
  cases.push_back(BuildNamedCase("SquareFieldDomainSide", [] {
    const FieldCase domain_side = BuildFieldCaseAt(2);
    const Vec3 velocity = {.x = ComputeSquareField(domain_side.position, Axis::kX), .y = 0.0, .z = 0.0};
    return BuildOneParticleStage(domain_side, velocity, ComputeSquareField, ComputeSquareField);
  }));
  cases.push_back(BuildNamedCase("LargeConstantInTheField", [] {
    return BuildOneParticleStage(
        BuildFieldCaseAt(0),
        {.x = 0.0, .y = 0.0, .z = 0.0},
        ComputeFieldOnTheIntegerStep,
        ComputeFieldOnTheIntegerStep
    );
  }));
}

void ApplyReasonCases(std::vector<StageCase>& cases) {
  cases.push_back(BuildNamedCase("EachReason", BuildEachReasonStage));
  cases.push_back(BuildNamedCase("OneLayerGridSpreadNotInvertible", BuildOneLayerStage));
  cases.push_back(BuildNamedCase("FilledFacesGiveTheReasonOfTheirSnapshot", BuildFilledFacesStage));
  cases.push_back(BuildNamedCase("FilledFaceOnOneAxis", BuildFilledFaceOnOneAxisStage));
}

// The cells of the two particles of BuildNoSolvedSourceStage.
std::vector<Vec3> BuildBothSolvedCells() {
  return {{.x = 1.072, .y = 0.633, .z = 0.627}, {.x = 0.972, .y = 0.572, .z = 0.568}};
}

void ApplySolvedCases(std::vector<StageCase>& cases) {
  cases.push_back(BuildNamedCase("ParticleInSolvedCell", [] {
    return BuildSolvedCellStage(true);
  }));
  cases.push_back(BuildNamedCase("ParticleInSolvedCellWithoutTheCells", [] {
    return BuildSolvedCellStage(false);
  }));
  cases.push_back(BuildNamedCase("SolvedParticlesReadNoSolvedSourceFaceLowestIdOne", [] {
    return BuildNoSolvedSourceStage(BuildBothSolvedCells());
  }));
  cases.push_back(BuildNamedCase("SolvedParticleReadsNoSolvedSourceFaceIdTwo", [] {
    return BuildNoSolvedSourceStage({BuildBothSolvedCells()[1]});
  }));
  cases.push_back(BuildNamedCase("ParticlesInUnsolvedCellsReadFacesDirectly", [] {
    return BuildNoSolvedSourceStage({});
  }));
  cases.push_back(BuildNamedCase("FarSprayFaceWithNoSolid", BuildFarSprayStage));
}

void ApplyFunctionalCases(std::vector<StageCase>& cases) {
  cases.push_back(BuildNamedCase("SameSnapshotsParticleVelocityComesBack", BuildOwnVelocityStage));
  cases.push_back(BuildNamedCase("FreeFall", [] {
    return BuildFreeFallStage(false);
  }));
  cases.push_back(BuildNamedCase("FreeFallControlSavedAfterTheForce", [] {
    return BuildFreeFallStage(true);
  }));
  cases.push_back(BuildNamedCase("ThreeMaterialsTwoCounted", [] {
    return BuildCloudStage(BuildMaskCase());
  }));
  const std::vector<ParticlesToGridCase> cloud_cases = BuildParticlesToGridCases();
  for (std::size_t index = 0; index < std::min(kParticlesToGridSuccessCount, cloud_cases.size()); ++index) {
    cases.push_back(BuildNamedCase("Cloud" + cloud_cases[index].name, [index] {
      return BuildCloudStage(BuildParticlesToGridCases()[index]);
    }));
  }
}

}  // namespace

std::vector<StageCase> BuildStageCases() {
  std::vector<StageCase> cases;
  ApplyFieldCases(cases);
  ApplyReasonCases(cases);
  ApplySolvedCases(cases);
  ApplyFunctionalCases(cases);
  return cases;
}

std::expected<StageScene, TransferFailure> BuildStageSceneOnCpu(const StageCase& stage_case) {
  return stage_case.build_on_cpu();
}

std::expected<StageScene, TransferFailure> BuildStageSceneOnGpu(const StageScene& cpu_scene) {
  // Steps: 1 the grids  2 the particles  3 the arrays  4 the snapshots  5 the solved cells  6 the buffers
  // Step 1: the grid on the GPU and its twin on the CPU.
  auto built_grid = BuildGridOfKind(cpu_scene.grid_kind, RunOn::kGpu);
  if (!built_grid.has_value()) {
    return std::unexpected(ToTransferFailure(built_grid.error()));
  }
  auto built_twin = BuildGridOfKind(cpu_scene.grid_kind, RunOn::kCpu);
  if (!built_twin.has_value()) {
    return std::unexpected(ToTransferFailure(built_twin.error()));
  }
  StageScene scene;
  scene.test_grid = std::make_unique<grid::TestGrid>(std::move(*built_grid));
  scene.cpu_grid = std::make_unique<grid::TestGrid>(std::move(*built_twin));
  scene.grid_kind = cpu_scene.grid_kind;
  scene.kinds = cpu_scene.kinds;
  scene.specs = cpu_scene.specs;
  scene.material_is_counted = cpu_scene.material_is_counted;
  scene.has_solved_cells = cpu_scene.has_solved_cells;
  scene.is_solved_cells_read = cpu_scene.is_solved_cells_read;
  const grid::StaggeredGrid& staggered_grid = scene.test_grid->grid;

  // Step 2: the same specs in the same order, so the same ids and the same grouping.
  const std::vector<particles::MaterialParticlesSettings> materials = BuildSceneMaterials(scene.kinds);
  auto scene_particles =
      BuildSceneParticles(RunOn::kGpu, staggered_grid, scene.specs, materials, &scene.cpu_grid->grid);
  if (!scene_particles.has_value()) {
    return std::unexpected(ToTransferFailure(scene_particles.error()));
  }
  scene.scene_particles = std::make_unique<SceneParticles>(std::move(*scene_particles));

  // Steps 3 and 4: the arrays of the two snapshots, filled from the CPU scene's.
  const particles::Particles& particles_of_scene = scene.scene_particles->owner->particles;
  auto scene_arrays = BuildSceneArrays(RunOn::kGpu, particles_of_scene, staggered_grid, 1, FilledFromSolved::kNotKept);
  if (!scene_arrays.has_value()) {
    return std::unexpected(scene_arrays.error());
  }
  scene.scene_arrays = std::make_unique<SceneArrays>(std::move(*scene_arrays));
  if (const auto copied = CopySnapshot(
          cpu_scene.scene_arrays->before_forces,
          scene.scene_arrays->before_forces,
          staggered_grid.version()
      );
      !copied.has_value()) {
    return std::unexpected(copied.error());
  }
  GridFromParticles& gpu_face_values = scene.scene_arrays->grid_from_particles;
  if (const auto copied = CopyAllFaces(cpu_scene.grid_from_particles().sides_reaching, gpu_face_values.sides_reaching);
      !copied.has_value()) {
    return std::unexpected(copied.error());
  }
  gpu_face_values.material_set = cpu_scene.grid_from_particles().material_set;
  gpu_face_values.grid_version = staggered_grid.version();
  gpu_face_values.step_try = cpu_scene.grid_from_particles().step_try;
  if (cpu_scene.solved_arrays != nullptr) {
    auto solved_arrays = BuildSceneArrays(RunOn::kGpu, particles_of_scene, staggered_grid, 1, FilledFromSolved::kKept);
    if (!solved_arrays.has_value()) {
      return std::unexpected(solved_arrays.error());
    }
    scene.solved_arrays = std::make_unique<SceneArrays>(std::move(*solved_arrays));
  }
  if (const auto copied = CopySnapshot(
          cpu_scene.after_pressure(),
          scene.solved_arrays != nullptr ? scene.solved_arrays->after_pressure : scene.scene_arrays->after_pressure,
          staggered_grid.version()
      );
      !copied.has_value()) {
    return std::unexpected(copied.error());
  }

  // Step 5: the solved cells, in memory of their own on the GPU.
  if (cpu_scene.has_solved_cells) {
    const std::size_t cell_place_count = std::size_t{cpu_scene.test_grid->grid.counts().cell_blocks} * kCellPlaces;
    auto cell_memory = BuildRunMemory(RunOn::kGpu, ComputeRunMemoryPieceBytes(cell_place_count));
    if (!cell_memory.has_value()) {
      return std::unexpected(ToTransferFailure(cell_memory.error(), cell_place_count));
    }
    scene.cell_memory = std::make_unique<RunMemory>(std::move(*cell_memory));
    auto cell_was_solved = grid::BuildCellValues<std::uint8_t>(staggered_grid, *scene.cell_memory);
    if (!cell_was_solved.has_value()) {
      return std::unexpected(ToTransferFailure(cell_was_solved.error()));
    }
    scene.cell_was_solved = std::move(*cell_was_solved);
    std::vector<std::uint8_t> cell_flags(cell_place_count);
    const std::expected<void, grid::GridFailure> read = grid::ReadValues(cpu_scene.cell_was_solved, cell_flags);
    if (!read.has_value()) {
      return std::unexpected(ToTransferFailure(read.error()));
    }
    const std::expected<void, grid::GridFailure> written =
        grid::WriteValues<std::uint8_t, grid::kCellPlacesPerBlock>(cell_flags, &scene.cell_was_solved);
    if (!written.has_value()) {
      return std::unexpected(ToTransferFailure(written.error()));
    }
  }

  // Step 6: a buffer of records on the GPU for each material, as long as the CPU scene's.
  for (const Buffer<GridAtParticle>& cpu_buffer : cpu_scene.grid_at_particles) {
    auto buffer = BuildBuffer<GridAtParticle>(RunOn::kGpu, cpu_buffer.size());
    if (!buffer.has_value()) {
      return std::unexpected(ToTransferFailure(buffer.error(), 0));
    }
    scene.grid_at_particles.push_back(std::move(*buffer));
  }
  if (const auto patterned = ApplyRecordPattern(scene.grid_at_particles); !patterned.has_value()) {
    return std::unexpected(patterned.error());
  }
  return scene;
}

std::expected<GridToParticlesResult, TransferFailure>
ApplyGridToParticlesToStageScene(StageScene& scene, grid::CellBlockRange blocks) {
  const GridToParticlesInputs inputs = {
      .grid = scene.test_grid->grid,
      .blocks = blocks,
      .particles_try = scene.scene_particles->particles_try,
      .material_is_counted = scene.material_is_counted,
      .before_forces = scene.scene_arrays->before_forces,
      .after_pressure =
          scene.solved_arrays != nullptr ? scene.solved_arrays->after_pressure : scene.scene_arrays->after_pressure,
      .grid_from_particles = scene.grid_from_particles(),
      .cell_was_solved = scene.has_solved_cells && scene.is_solved_cells_read ? &scene.cell_was_solved : nullptr,
  };
  return GridToParticles(inputs, scene.grid_at_particles, scene.scene_arrays->transfer_buffers);
}

std::expected<void, TransferFailure> ApplyPatternToGridAtParticles(StageScene& scene) {
  return ApplyRecordPattern(scene.grid_at_particles);
}

std::expected<std::vector<std::vector<GridAtParticle>>, TransferFailure> ReadGridAtParticles(const StageScene& scene) {
  const std::vector<std::size_t> counts = ComputeParticleCountsOfMaterials(scene.specs, scene.grid_at_particles.size());
  std::vector<std::vector<GridAtParticle>> records;
  for (std::size_t material = 0; material < scene.grid_at_particles.size(); ++material) {
    std::vector<GridAtParticle> read_records(counts[material]);
    const std::expected<void, BufferError> read =
        ReadBuffer<GridAtParticle>(scene.grid_at_particles[material], 0, std::span<GridAtParticle>(read_records));
    if (!read.has_value()) {
      return std::unexpected(ToTransferFailure(read.error(), 0));
    }
    records.push_back(std::move(read_records));
  }
  return records;
}

}  // namespace fluidity::transfer
