#include "fluidity/viscosity/testing/coupled_terms_reference.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "fluidity/base/vec3.h"
#include "fluidity/viscosity/testing/viscosity_scenes.h"

namespace fluidity::viscosity {
namespace {

// The settings of the scene (see the header): the reference reads the numbers of the scene that the builders make from
// the same settings. The cell width, the plate height, the gas cell, the near face's cells and the list of faces are
// not settings: they are written again below and in viscosity_scenes.cc, and the builder check finds the built faces
// by the positions written here.
constexpr testing::CoupledTermsSceneSettings kScene{};

constexpr double kCellWidth = 0.1;  // m.
constexpr double kFaceArea = kCellWidth * kCellWidth;  // m2.
constexpr double kCellVolume = kFaceArea * kCellWidth;  // m3.
constexpr double kPlateHeight = 2 * kCellWidth;  // m, the plane z of the free solid's lower side.
constexpr double kBlockedArea = kScene.near_face_blocked_area;  // m2, A_k: what the material blocks and moves.
constexpr double kStepDuration = kScene.dt;  // s.
constexpr int kSolidNumberCount = 6;
constexpr int kCellCount = 8;
constexpr int kGasCell = 0;  // The cell of the sealed gas blob.
constexpr int kNearFaceLowCell = 1;  // The near material face lies between cells 1 and 3, on a y face.
constexpr int kNearFaceHighCell = 3;
// The stick of rule (a) and of a near material face: the surface lies half a cell from the read face, d = h / 2, so the
// rate point (half the sum of two derivatives) has -/+ 0.5 / d = -/+ 1 / h on the read face and +/- 1 / h on what the
// surface moves with.
constexpr double kStickCoefficient = 1 / kCellWidth;  // 1/m.
// A face pair one cell apart: -/+ 0.5 / h.
constexpr double kPairCoefficient = 0.5 / kCellWidth;  // 1/m.

// Which of the two systems the reference builds: the scene (the near face blocked by its material, the plate a free
// solid with six unknowns) or its open twin (the near face an open liquid face, the plate's motion given). The rules
// engine below reads it where the two differ.
struct SceneVariant {
  bool is_open_twin = false;
};

constexpr std::size_t ToIndex(int value) {
  return static_cast<std::size_t>(value);
}

// ---- The lattice: cells, faces and the classes rule M gives them ----

// A cell by its coordinates (x, y, z), each 0 or 1; the number of the cell is x + 2 y + 4 z. A face is named by the
// coordinates of its high cell, which along the face's own axis may be 0 (the low side of the grid), 1 or 2 (the high
// side of the grid); a coordinate across the grid on another axis means the face has no place.
using Coordinates = std::array<int, 3>;

int ToCellNumber(const Coordinates& coordinates) {
  return coordinates[0] + (2 * coordinates[1]) + (4 * coordinates[2]);
}

Coordinates ToCoordinates(int cell_number) {
  return {cell_number % 2, (cell_number / 2) % 2, cell_number / 4};
}

bool ComputeIsInGrid(const Coordinates& coordinates) {
  return std::ranges::all_of(coordinates, [](int coordinate) {
    return coordinate >= 0 && coordinate <= 1;
  });
}

bool ComputeIsLiquidCell(int cell_number) {
  return cell_number != kGasCell;
}

Coordinates ToMoved(Coordinates coordinates, int axis, int step) {
  coordinates[ToIndex(axis)] += step;
  return coordinates;
}

// The pressure number of a cell: cells 1 to 7 are 0 to 6, the blob (cell 0) is kPressureBlob.
int ToPressureIndex(int cell_number) {
  return cell_number == kGasCell ? kPressureBlob : cell_number - 1;
}

// One face between two cells of the grid, with the number of its unknown: the faces of the liquid (and of the blob's
// connections), whose velocity is solved. The near face is not one of them.
struct InteriorFace {
  int axis = 0;
  int low_cell = 0;
  int high_cell = 0;
  int unknown_index = 0;
};

constexpr std::array<InteriorFace, kInteriorFaceCount> kInteriorFaces = {
    InteriorFace{.axis = 0, .low_cell = 0, .high_cell = 1, .unknown_index = kUnknownFace01},
    InteriorFace{.axis = 1, .low_cell = 0, .high_cell = 2, .unknown_index = kUnknownFace02},
    InteriorFace{.axis = 2, .low_cell = 0, .high_cell = 4, .unknown_index = kUnknownFace04},
    InteriorFace{.axis = 0, .low_cell = 2, .high_cell = 3, .unknown_index = kUnknownFace23},
    InteriorFace{.axis = 2, .low_cell = 1, .high_cell = 5, .unknown_index = kUnknownFace15},
    InteriorFace{.axis = 2, .low_cell = 2, .high_cell = 6, .unknown_index = kUnknownFace26},
    InteriorFace{.axis = 2, .low_cell = 3, .high_cell = 7, .unknown_index = kUnknownFace37},
    InteriorFace{.axis = 0, .low_cell = 4, .high_cell = 5, .unknown_index = kUnknownFace45},
    InteriorFace{.axis = 1, .low_cell = 4, .high_cell = 6, .unknown_index = kUnknownFace46},
    InteriorFace{.axis = 1, .low_cell = 5, .high_cell = 7, .unknown_index = kUnknownFace57},
    InteriorFace{.axis = 0, .low_cell = 6, .high_cell = 7, .unknown_index = kUnknownFace67},
};

// What rule M makes of one face of a pair (design 06 step 3).
enum class FaceKind : std::uint8_t {
  kNoPlace,  // Beyond the grid: missing.
  kLiquid,  // A solved face (a liquid face or a connection of the blob): read, an unknown.
  kNearMaterialFace,  // The closed piece of the near face: missing, and the material sticks.
  kGivenAtWall,  // A closed face on a closed side of the domain box with liquid behind it: read, given at 0.
  kNotRead,  // A closed face of the gas cell: missing.
  kInFreeSolid,  // A face on the free solid: missing.
  kGivenOnPlate,  // The open twin's face on the plate, a driven solid: read, given at the plate's velocity.
};

struct FaceInfo {
  FaceKind kind = FaceKind::kNoPlace;
  int unknown_index = -1;  // For kLiquid.
  Vec3 centre{};  // m.
  double given_velocity = 0;  // m/s along the axis, for kGivenOnPlate: a known part of the rates that read the face.
};

bool ComputeIsRead(FaceKind kind) {
  return kind == FaceKind::kLiquid || kind == FaceKind::kGivenAtWall || kind == FaceKind::kGivenOnPlate;
}

// Which of the coupled faces a rate point touches: the near face, or a face of the free solid. A point touches a face
// when the face is one of the faces it reads or one that its rules look at: a face of its nominal pair, a face of a
// candidate pair of rule (b), or the piece of a candidate connection of rule (b). The value of a point that touches
// neither does not depend on how a builder reads those faces.
struct FaceTouches {
  bool near_face = false;
  bool free_solid = false;
};

void ApplyFaceTouch(const FaceInfo& face, FaceTouches& touches) {
  touches.near_face = touches.near_face || face.kind == FaceKind::kNearMaterialFace;
  touches.free_solid = touches.free_solid || face.kind == FaceKind::kInFreeSolid;
}

void ApplyFaceTouches(const FaceTouches& other, FaceTouches& touches) {
  touches.near_face = touches.near_face || other.near_face;
  touches.free_solid = touches.free_solid || other.free_solid;
}

Vec3 ToFaceCentre(int axis, const Coordinates& high_cell) {
  Vec3 centre{};
  const std::array<double, 3> parts = {
      (static_cast<double>(high_cell[0]) + (axis == 0 ? 0.0 : 0.5)) * kCellWidth,
      (static_cast<double>(high_cell[1]) + (axis == 1 ? 0.0 : 0.5)) * kCellWidth,
      (static_cast<double>(high_cell[2]) + (axis == 2 ? 0.0 : 0.5)) * kCellWidth,
  };
  centre.x = parts[0];
  centre.y = parts[1];
  centre.z = parts[2];
  return centre;
}

double ComputeSolidVelocityBefore(int axis, Vec3 point);

// NOLINTNEXTLINE(readability-function-cognitive-complexity): one branch for each kind of face.
FaceInfo ComputeFaceInfo(const SceneVariant& variant, int axis, const Coordinates& high_cell) {
  FaceInfo info;
  info.centre = ToFaceCentre(axis, high_cell);
  for (int other = 0; other < 3; ++other) {
    const int coordinate = high_cell[ToIndex(other)];
    if (other != axis && (coordinate < 0 || coordinate > 1)) {
      return info;
    }
  }
  const int position = high_cell[ToIndex(axis)];
  if (position < 0 || position > 2) {
    return info;
  }
  if (position == 1) {
    const int high_number = ToCellNumber(high_cell);
    const int low_number = ToCellNumber(ToMoved(high_cell, axis, -1));
    const bool is_near_face = axis == 1 && low_number == kNearFaceLowCell && high_number == kNearFaceHighCell;
    if (is_near_face) {
      // The twin's face is an open liquid face with the unknown that the near face has in the reference.
      info.kind = variant.is_open_twin ? FaceKind::kLiquid : FaceKind::kNearMaterialFace;
      info.unknown_index = variant.is_open_twin ? kUnknownNearFace : -1;
      return info;
    }
    for (const InteriorFace& face : kInteriorFaces) {
      if (face.axis == axis && face.low_cell == low_number && face.high_cell == high_number) {
        info.kind = FaceKind::kLiquid;
        info.unknown_index = face.unknown_index;
        return info;
      }
    }
    return info;
  }
  // A face on a side of the grid: the cell behind it is the one the face is a side of.
  const bool is_top_plate = axis == 2 && position == 2;
  if (is_top_plate) {
    // The free solid's face is missing; the driven plate's is a given face at the plate's velocity.
    info.kind = variant.is_open_twin ? FaceKind::kGivenOnPlate : FaceKind::kInFreeSolid;
    info.given_velocity = variant.is_open_twin ? ComputeSolidVelocityBefore(axis, info.centre) : 0.0;
    return info;
  }
  const int inside_cell = ToCellNumber(ToMoved(high_cell, axis, position == 0 ? 0 : -1));
  info.kind = ComputeIsLiquidCell(inside_cell) ? FaceKind::kGivenAtWall : FaceKind::kNotRead;
  return info;
}

// ---- The free solid ----

Vec3 ToUnitVector(int axis) {
  return {.x = axis == 0 ? 1.0 : 0.0, .y = axis == 1 ? 1.0 : 0.0, .z = axis == 2 ? 1.0 : 0.0};
}

double ComputeAxisPart(Vec3 vector, int axis) {
  if (axis == 0) {
    return vector.x;
  }
  return axis == 1 ? vector.y : vector.z;
}

// The velocity of a point of the solid along `axis`, for each of the six numbers: e_axis . V + (Omega x r)_axis with r
// the point minus the origin. Each angular entry is found by turning the solid about one world axis at 1 rad/s, so the
// push of the solid (below) is a different formula, r x force, that the tests compare with.
std::array<double, kSolidNumberCount> ComputeSolidVelocityCoefficients(int axis, Vec3 point) {
  const Vec3 offset = point - kScene.solid_origin;
  std::array<double, kSolidNumberCount> coefficients{};
  coefficients[ToIndex(axis)] = 1;
  for (int turn_axis = 0; turn_axis < 3; ++turn_axis) {
    const Vec3 point_velocity = math::Cross(ToUnitVector(turn_axis), offset);
    coefficients[ToIndex(3 + turn_axis)] = ComputeAxisPart(point_velocity, axis);
  }
  return coefficients;
}

// The velocity of the solid at `point` along `axis` before the step: R x_before.
double ComputeSolidVelocityBefore(int axis, Vec3 point) {
  const std::array<double, kSolidNumberCount> coefficients = ComputeSolidVelocityCoefficients(axis, point);
  const std::array<double, kSolidNumberCount> motion = {
      kScene.solid_velocity.x,
      kScene.solid_velocity.y,
      kScene.solid_velocity.z,
      kScene.solid_angular_velocity.x,
      kScene.solid_angular_velocity.y,
      kScene.solid_angular_velocity.z,
  };
  double velocity = 0;
  for (std::size_t number = 0; number < kSolidNumberCount; ++number) {
    velocity += coefficients[number] * motion[number];
  }
  return velocity;
}

// ---- The rate points ----

void ApplyEntry(std::vector<ReferenceRatePointEntry>& entries, int unknown_index, double coefficient) {
  entries.push_back({.unknown_index = unknown_index, .coefficient = coefficient});
}

// Adds the velocity of the free solid at `point` along `axis`, times `scale`, as entries on the six numbers.
void ApplySolidEntries(std::vector<ReferenceRatePointEntry>& entries, int axis, Vec3 point, double scale) {
  const std::array<double, kSolidNumberCount> coefficients = ComputeSolidVelocityCoefficients(axis, point);
  for (int number = 0; number < kSolidNumberCount; ++number) {
    ApplyEntry(entries, kUnknownSolidMotion + number, scale * coefficients[ToIndex(number)]);
  }
}

// What one derivative of an edge point gives: entries and the parts of the rate that no unknown gives. `has_pair` is
// false when rule (b) finds no pair for it, and then the edge has no point.
struct DerivativeTerms {
  bool has_pair = true;
  FaceTouches touches;
  std::string source;
  std::vector<ReferenceRatePointEntry> entries;
  double rate_from_solids = 0;  // 1/s: what the plate's given motion adds in the twin; 0 in the scene.
};

// Where an edge shear point lies: the lattice position (0 to 2) on the two axes of the edge's plane, the cell index on
// the third axis (along the edge), and the point in m.
struct EdgeSpot {
  std::array<int, 3> lattice{};
  Vec3 position{};
};

// Whether the piece between the cells `low_cell` and `high_cell`, neighbours along `axis`, is an open connection
// (design 06 rule (b)): both cells hold liquid, and the piece has an open area. Every piece between two liquid cells of
// the grid is open in the scene but the near face's piece, which is closed (open area 0). A piece to the gas blob is
// not open: the gas cell holds no liquid. The piece is added to `touches`.
bool ComputeIsOpenConnection(
    const SceneVariant& variant,
    int axis,
    const Coordinates& low_cell,
    const Coordinates& high_cell,
    FaceTouches& touches
) {
  if (!ComputeIsInGrid(low_cell) || !ComputeIsInGrid(high_cell)) {
    return false;
  }
  const bool is_between_liquid_cells =
      ComputeIsLiquidCell(ToCellNumber(low_cell)) && ComputeIsLiquidCell(ToCellNumber(high_cell));
  const FaceInfo info = ComputeFaceInfo(variant, axis, high_cell);
  ApplyFaceTouch(info, touches);
  return is_between_liquid_cells && info.kind == FaceKind::kLiquid;
}

// The face place order of the lower face of a candidate pair of rule (b): by z, then y, then x of its high cell.
bool ComputeIsEarlierFace(const Coordinates& first, const Coordinates& second) {
  const std::array<int, 3> first_key = {first[2], first[1], first[0]};
  const std::array<int, 3> second_key = {second[2], second[1], second[0]};
  return first_key < second_key;
}

int ComputeSquaredCellOffset(const Coordinates& first, const Coordinates& second) {
  int sum = 0;
  for (std::size_t axis = 0; axis < 3; ++axis) {
    sum += (first[axis] - second[axis]) * (first[axis] - second[axis]);
  }
  return sum;
}

// Rule (b), for the derivative of the velocity along `axis` taken along `across`: among the pairs of faces of `axis`
// that a wet cell around the edge and a neighbour of it along `across` (joined by an open piece) give, at the two cells
// or one cell further along `axis`, with both faces read, the pair whose lower face's high cell is nearest (squared
// offset in cells) to the nominal pair's, ties by the earlier lower face. Gives the two faces' unknowns, lower first.
struct ReplacementPair {
  bool is_found = false;
  Coordinates lower_cell{};
  FaceInfo lower_face;
  FaceInfo upper_face;
};

// Offers the two pairs of faces of `axis` that the cells `low_cell` and `high_cell` (neighbours along `across`, joined
// by an open piece) give, at those cells and one cell further along `axis`, to `best`: a pair of read faces that is
// nearer to `nominal_lower_cell` than the best so far, or as near with an earlier lower face, replaces it. Every face
// looked at is added to `touches`.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
void ApplyReplacementPairs(
    const SceneVariant& variant,
    int axis,
    const Coordinates& low_cell,
    const Coordinates& high_cell,
    const Coordinates& nominal_lower_cell,
    ReplacementPair& best,
    FaceTouches& touches
) {
  for (int shift = 0; shift <= 1; ++shift) {
    const Coordinates lower_cell = ToMoved(low_cell, axis, shift);
    const Coordinates upper_cell = ToMoved(high_cell, axis, shift);
    const FaceInfo lower_face = ComputeFaceInfo(variant, axis, lower_cell);
    const FaceInfo upper_face = ComputeFaceInfo(variant, axis, upper_cell);
    ApplyFaceTouch(lower_face, touches);
    ApplyFaceTouch(upper_face, touches);
    if (!ComputeIsRead(lower_face.kind) || !ComputeIsRead(upper_face.kind)) {
      continue;
    }
    const int offset = ComputeSquaredCellOffset(lower_cell, nominal_lower_cell);
    const int best_offset = ComputeSquaredCellOffset(best.lower_cell, nominal_lower_cell);
    const bool is_better = !best.is_found || offset < best_offset
        || (offset == best_offset && ComputeIsEarlierFace(lower_cell, best.lower_cell));
    if (is_better) {
      best.is_found = true;
      best.lower_cell = lower_cell;
      best.lower_face = lower_face;
      best.upper_face = upper_face;
    }
  }
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// NOLINTBEGIN(bugprone-easily-swappable-parameters)
ReplacementPair FindReplacementPair(
    const SceneVariant& variant,
    int axis,
    int across,
    const std::vector<Coordinates>& wet_cells,
    const Coordinates& nominal_lower_cell,
    FaceTouches& touches
) {
  ReplacementPair best;
  for (const Coordinates& wet_cell : wet_cells) {
    for (int side = -1; side <= 1; side += 2) {
      const Coordinates neighbour = ToMoved(wet_cell, across, side);
      const Coordinates& low_cell = side > 0 ? wet_cell : neighbour;
      const Coordinates& high_cell = side > 0 ? neighbour : wet_cell;
      if (ComputeIsOpenConnection(variant, across, low_cell, high_cell, touches)) {
        ApplyReplacementPairs(variant, axis, low_cell, high_cell, nominal_lower_cell, best, touches);
      }
    }
  }
  return best;
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// Adds a read face of a pair with `coefficient`: an entry on its unknown, nothing for a face given at 0 on a closed
// side, and coefficient x the plate's velocity in the rate from solids for a face given on the plate.
void ApplyReadFace(DerivativeTerms& terms, const FaceInfo& face, double coefficient) {
  if (face.kind == FaceKind::kLiquid) {
    ApplyEntry(terms.entries, face.unknown_index, coefficient);
  } else if (face.kind == FaceKind::kGivenOnPlate) {
    terms.rate_from_solids += coefficient * face.given_velocity;
  }
}

// One derivative of the edge at `spot`: the velocity along `axis` differentiated along `across`, the third axis being
// `along_edge`. `wet_cells` are the cells with liquid around the edge.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): one branch for each case of the rules.
DerivativeTerms ComputeDerivative(
    const SceneVariant& variant,
    int axis,
    int across,
    int along_edge,
    const EdgeSpot& spot,
    const std::vector<Coordinates>& wet_cells
) {
  DerivativeTerms terms;
  // The nominal pair: the faces of `axis` at the lattice position of the edge, in the cells either side of it along
  // `across`; the lower face's high cell is one cell before the edge.
  Coordinates lower_cell{};
  lower_cell[ToIndex(axis)] = spot.lattice[ToIndex(axis)];
  lower_cell[ToIndex(across)] = spot.lattice[ToIndex(across)] - 1;
  lower_cell[ToIndex(along_edge)] = spot.lattice[ToIndex(along_edge)];
  const Coordinates upper_cell = ToMoved(lower_cell, across, 1);
  const FaceInfo lower_face = ComputeFaceInfo(variant, axis, lower_cell);
  const FaceInfo upper_face = ComputeFaceInfo(variant, axis, upper_cell);
  ApplyFaceTouch(lower_face, terms.touches);
  ApplyFaceTouch(upper_face, terms.touches);
  const bool is_lower_read = ComputeIsRead(lower_face.kind);
  const bool is_upper_read = ComputeIsRead(upper_face.kind);
  if (is_lower_read && is_upper_read) {
    terms.source = "both faces of the pair read";
    ApplyReadFace(terms, lower_face, -kPairCoefficient);
    ApplyReadFace(terms, upper_face, kPairCoefficient);
    return terms;
  }
  if (is_lower_read || is_upper_read) {
    const FaceInfo& read_face = is_lower_read ? lower_face : upper_face;
    const FaceInfo& missing_face = is_lower_read ? upper_face : lower_face;
    // The sign of the read face's coefficient: minus when it is the lower face (the surface is above it).
    const double read_sign = is_lower_read ? -1.0 : 1.0;
    if (missing_face.kind == FaceKind::kNearMaterialFace) {
      // A near material face sticks at d = h / 2, with its velocity w on the other side of the read face.
      terms.source = "a near material face: the material sticks at d = h / 2";
      ApplyReadFace(terms, read_face, read_sign * kStickCoefficient);
      ApplyEntry(terms.entries, kUnknownNearFace, -read_sign * kStickCoefficient);
      return terms;
    }
    // A face with no place, in a free solid or not read: rule (a), a solid whose face lies on the plane Q between the
    // two faces. Q lies on the lattice plane of the edge along `across`; a solid is there only on a side of the grid,
    // on the far side of the face that is missing.
    const int plane = spot.lattice[ToIndex(across)];
    const bool is_on_low_side = plane == 0 && !is_lower_read;
    const bool is_on_high_side = plane == 2 && !is_upper_read;
    if (is_on_low_side || is_on_high_side) {
      const bool is_free_solid = across == 2 && is_on_high_side;
      if (is_free_solid) {
        // The plate over the scene, slip length 0: -/+ 1/h on the read face, +/- 1/h times R xi on the solid.
        terms.source = "rule (a) with the free solid: stick at d = h / 2, the solid at R xi";
        ApplyReadFace(terms, read_face, read_sign * kStickCoefficient);
        if (variant.is_open_twin) {
          // The plate's motion is given: its velocity at Q is a known part of the rate, not an unknown.
          terms.source = "rule (a) with the given solid: stick at d = h / 2, the solid's velocity at Q in g";
          terms.rate_from_solids += -read_sign * kStickCoefficient * ComputeSolidVelocityBefore(axis, spot.position);
        } else {
          ApplySolidEntries(terms.entries, axis, spot.position, -read_sign * kStickCoefficient);
        }
      } else {
        // A closed side of the domain box, slip length +infinity: the liquid slides, so the pair adds nothing.
        terms.source = "rule (a) with a closed side of the domain box (slip length +infinity): no coefficient";
      }
      return terms;
    }
  }
  // Rule (b): both faces missing, or one missing with no solid of rule (a) on the plane.
  const ReplacementPair replacement = FindReplacementPair(variant, axis, across, wet_cells, lower_cell, terms.touches);
  if (!replacement.is_found) {
    terms.has_pair = false;
    terms.source = "rule (b) finds no pair";
    return terms;
  }
  terms.source = "rule (b): the nearest pair of read faces";
  ApplyReadFace(terms, replacement.lower_face, -kPairCoefficient);
  ApplyReadFace(terms, replacement.upper_face, kPairCoefficient);
  return terms;
}

void ApplyNewRatePoint(CoupledTermsReference& reference, ReferenceRatePoint point) {
  reference.rate_points.push_back(std::move(point));
}

std::string ToAxisName(int axis) {
  std::string name;
  name.push_back("xyz"[axis]);
  return name;
}

// The three stretch points (x, y, z) of the liquid cell `cell_number`.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: the viscosity is a double and the cell number an int.
void ApplyStretchPointsOfCell(
    const SceneVariant& variant,
    CoupledTermsReference& reference,
    double viscosity,
    int cell_number
) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  const double weight = 2 * viscosity * kCellVolume;
  if (!(weight > 0) || !ComputeIsLiquidCell(cell_number)) {
    return;
  }
  const Coordinates cell = ToCoordinates(cell_number);
  for (int axis = 0; axis < 3; ++axis) {
    ReferenceRatePoint point;
    point.name = "stretch " + ToAxisName(axis) + " of cell " + std::to_string(cell_number);
    point.source = "design 06 step 2: sign x open_area / open_volume, + on the high side";
    point.cell_number = cell_number;
    point.first_axis = axis;
    point.second_axis = axis;
    point.weight = weight;
    for (int side = 0; side <= 1; ++side) {
      const double sign = side == 0 ? -1.0 : 1.0;
      const FaceInfo face = ComputeFaceInfo(variant, axis, ToMoved(cell, axis, side));
      FaceTouches touches;
      ApplyFaceTouch(face, touches);
      point.touches_near_face = point.touches_near_face || touches.near_face;
      point.touches_free_solid = point.touches_free_solid || touches.free_solid;
      if (face.kind == FaceKind::kLiquid) {
        ApplyEntry(point.entries, face.unknown_index, sign * kFaceArea / kCellVolume);
      } else if (face.kind == FaceKind::kNearMaterialFace) {
        // The piece is closed, and its blocked part moves with the material's unknown w: sign x A_k / open_volume on w,
        // as pressure's flow holds it. The piece's solid volume rate, A_k w_before, is all the material's coverage,
        // which pressure replaces with A_k w, so nothing of it stays in g.
        ApplyEntry(point.entries, kUnknownNearFace, sign * kBlockedArea / kCellVolume);
        point.source += "; the blocked part of the near face on its unknown w";
      } else if (face.kind == FaceKind::kInFreeSolid) {
        // The piece moves with the free solid, so its flow is the solid's velocity along the axis at the piece's
        // centre, R xi: sign x area / open_volume on the six numbers ("Coupled terms", E = [E_u E_w E_s R]).
        ApplySolidEntries(point.entries, axis, face.centre, sign * kFaceArea / kCellVolume);
        point.source += "; the free solid's part on its motion, R xi";
      } else if (face.kind == FaceKind::kGivenOnPlate) {
        // The driven plate's flow through the piece is known: its given motion, in g.
        point.rate_from_solids += sign * kFaceArea * ComputeSolidVelocityBefore(axis, face.centre) / kCellVolume;
        point.source += "; the given plate's part at its motion in g";
      }
    }
    ApplyNewRatePoint(reference, std::move(point));
  }
}

// The three axis pairs of a shear point: the two axes of its plane and the axis of the edge.
struct ShearPair {
  int first_axis = 0;
  int second_axis = 0;
  int edge_axis = 0;
};

constexpr std::array<ShearPair, 3> kShearPairs = {
    ShearPair{.first_axis = 0, .second_axis = 1, .edge_axis = 2},
    ShearPair{.first_axis = 0, .second_axis = 2, .edge_axis = 1},
    ShearPair{.first_axis = 1, .second_axis = 2, .edge_axis = 0},
};

// The cells that exist around the edge at `spot` (the cells beside it on the two axes of the plane, at the cell index
// of the edge along the third axis), ascending by number.
std::vector<Coordinates> FindCellsAroundEdge(const ShearPair& pair, const EdgeSpot& spot) {
  std::vector<Coordinates> cells;
  for (int second_step = 0; second_step <= 1; ++second_step) {
    for (int first_step = 0; first_step <= 1; ++first_step) {
      Coordinates cell{};
      cell[ToIndex(pair.first_axis)] = spot.lattice[ToIndex(pair.first_axis)] - 1 + first_step;
      cell[ToIndex(pair.second_axis)] = spot.lattice[ToIndex(pair.second_axis)] - 1 + second_step;
      cell[ToIndex(pair.edge_axis)] = spot.lattice[ToIndex(pair.edge_axis)];
      if (ComputeIsInGrid(cell)) {
        cells.push_back(cell);
      }
    }
  }
  std::ranges::sort(cells, [](const Coordinates& first, const Coordinates& second) {
    return ToCellNumber(first) < ToCellNumber(second);
  });
  return cells;
}

// The shear points that cell `cell_number` builds, in the builder's order: the axis pair XY, XZ, YZ, then the corner of
// the cell 0 to 3. A cell builds the edges for which it has the lowest cell number of those around the edge.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
// clang-tidy: the viscosity is a double and the cell number an int.
void ApplyShearPointsOfCell(
    const SceneVariant& variant,
    CoupledTermsReference& reference,
    double viscosity,
    int cell_number
) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  const Coordinates cell = ToCoordinates(cell_number);
  for (const ShearPair& pair : kShearPairs) {
    for (int corner = 0; corner < 4; ++corner) {
      EdgeSpot spot;
      spot.lattice[ToIndex(pair.first_axis)] = cell[ToIndex(pair.first_axis)] + (corner % 2);
      spot.lattice[ToIndex(pair.second_axis)] = cell[ToIndex(pair.second_axis)] + (corner / 2);
      spot.lattice[ToIndex(pair.edge_axis)] = cell[ToIndex(pair.edge_axis)];
      const std::vector<Coordinates> around = FindCellsAroundEdge(pair, spot);
      // The edge is built once, by the lowest cell number around it, liquid or not.
      if (around.empty() || ToCellNumber(around.front()) != cell_number) {
        continue;
      }
      std::vector<Coordinates> wet_cells;
      for (const Coordinates& neighbour : around) {
        if (ComputeIsLiquidCell(ToCellNumber(neighbour))) {
          wet_cells.push_back(neighbour);
        }
      }
      // The weight is 4 x viscosity x the liquid volume of the quarters: a quarter is a quarter of a cell.
      const double weight = viscosity * kCellVolume * static_cast<double>(wet_cells.size());
      if (!(weight > 0)) {
        continue;
      }
      std::array<double, 3> position{};
      position[ToIndex(pair.first_axis)] = static_cast<double>(spot.lattice[ToIndex(pair.first_axis)]) * kCellWidth;
      position[ToIndex(pair.second_axis)] = static_cast<double>(spot.lattice[ToIndex(pair.second_axis)]) * kCellWidth;
      position[ToIndex(pair.edge_axis)] =
          (static_cast<double>(spot.lattice[ToIndex(pair.edge_axis)]) + 0.5) * kCellWidth;
      spot.position = {.x = position[0], .y = position[1], .z = position[2]};
      const DerivativeTerms first =
          ComputeDerivative(variant, pair.first_axis, pair.second_axis, pair.edge_axis, spot, wet_cells);
      const DerivativeTerms second =
          ComputeDerivative(variant, pair.second_axis, pair.first_axis, pair.edge_axis, spot, wet_cells);
      if (!first.has_pair || !second.has_pair) {
        continue;
      }
      ReferenceRatePoint point;
      point.is_shear = true;
      point.cell_number = cell_number;
      point.first_axis = pair.first_axis;
      point.second_axis = pair.second_axis;
      point.weight = weight;
      point.name = "shear " + ToAxisName(pair.first_axis) + ToAxisName(pair.second_axis) + " at ("
          + std::to_string(spot.lattice[ToIndex(pair.first_axis)]) + ", "
          + std::to_string(spot.lattice[ToIndex(pair.second_axis)]) + ") built by cell " + std::to_string(cell_number);
      point.source = "design 06 step 3, " + std::to_string(wet_cells.size()) + " liquid quarters; d"
          + ToAxisName(pair.first_axis) + "/d" + ToAxisName(pair.second_axis) + ": " + first.source + "; d"
          + ToAxisName(pair.second_axis) + "/d" + ToAxisName(pair.first_axis) + ": " + second.source;
      FaceTouches touches = first.touches;
      ApplyFaceTouches(second.touches, touches);
      point.touches_near_face = touches.near_face;
      point.touches_free_solid = touches.free_solid;
      point.rate_from_solids = first.rate_from_solids + second.rate_from_solids;
      point.entries = first.entries;
      for (const ReferenceRatePointEntry& entry : second.entries) {
        point.entries.push_back(entry);
      }
      ApplyNewRatePoint(reference, std::move(point));
    }
  }
}

void ApplyInertia(const SceneVariant& variant, CoupledTermsReference& reference) {
  DenseMatrix& inertia = reference.inertia;
  for (const InteriorFace& face : kInteriorFaces) {
    // The liquid on the path between the centres: density x open area x the distance between the pressures, which is
    // a cell width between two liquid cells and half of it from a liquid cell to the gas (pressure's face density).
    const bool is_blob_connection = face.low_cell == kGasCell;
    const double distance = is_blob_connection ? 0.5 * kCellWidth : kCellWidth;
    inertia.At(face.unknown_index, face.unknown_index) = kScene.density * kFaceArea * distance;
  }
  if (variant.is_open_twin) {
    // The near face's unknown is an open liquid face between two liquid cells: pressure's face rule, 1 kg. The plate's
    // six numbers are held: 1 on the diagonal, no coefficient and no force on them, so a solve gives them back as
    // given.
    inertia.At(kUnknownNearFace, kUnknownNearFace) = kScene.density * kFaceArea * kCellWidth;
    for (int number = 0; number < kSolidNumberCount; ++number) {
      inertia.At(kUnknownSolidMotion + number, kUnknownSolidMotion + number) = 1.0;
    }
    return;
  }
  inertia.At(kUnknownNearFace, kUnknownNearFace) = kScene.near_face_mass;
  const std::array<std::array<double, 3>, 3> tensor = {
      std::array<double, 3>{kScene.solid_inertia.xx, kScene.solid_inertia.xy, kScene.solid_inertia.xz},
      std::array<double, 3>{kScene.solid_inertia.yx, kScene.solid_inertia.yy, kScene.solid_inertia.yz},
      std::array<double, 3>{kScene.solid_inertia.zx, kScene.solid_inertia.zy, kScene.solid_inertia.zz},
  };
  for (int axis = 0; axis < 3; ++axis) {
    inertia.At(kUnknownSolidMotion + axis, kUnknownSolidMotion + axis) = kScene.solid_mass;
    for (int turn_axis = 0; turn_axis < 3; ++turn_axis) {
      inertia.At(kUnknownSolidMotion + 3 + axis, kUnknownSolidMotion + 3 + turn_axis) =
          tensor[ToIndex(axis)][ToIndex(turn_axis)];
    }
  }
}

// The cells under the plate, each with a closed piece of area A on the free solid, normal +z out of the liquid.
constexpr std::array<int, 4> kCellsUnderPlate = {4, 5, 6, 7};

Vec3 ToPlatePieceCentre(int cell_number) {
  const Coordinates cell = ToCoordinates(cell_number);
  return {
      .x = (static_cast<double>(cell[0]) + 0.5) * kCellWidth,
      .y = (static_cast<double>(cell[1]) + 0.5) * kCellWidth,
      .z = kPlateHeight,
  };
}

// D from the flow of volume: a face is outflow for its low cell and inflow for its high cell; a piece of the free solid
// is outflow for the cell when the solid moves away along the normal out of the cell (the liquid at the piece moves
// with it).
void ApplyFlowOperator(const SceneVariant& variant, CoupledTermsReference& reference) {
  DenseMatrix& flow = reference.flow_operator;
  for (const InteriorFace& face : kInteriorFaces) {
    flow.At(ToPressureIndex(face.low_cell), face.unknown_index) = -kFaceArea;
    flow.At(ToPressureIndex(face.high_cell), face.unknown_index) = kFaceArea;
  }
  if (variant.is_open_twin) {
    flow.At(ToPressureIndex(kNearFaceLowCell), kUnknownNearFace) = -kFaceArea;
    flow.At(ToPressureIndex(kNearFaceHighCell), kUnknownNearFace) = kFaceArea;
    // The plate's piece moves with the given motion: its flow, A times the plate's normal velocity at the piece, is a
    // given flow of the cell (the sign of the solid's column of D), not a column.
    for (const int cell_number : kCellsUnderPlate) {
      const double plate_velocity = ComputeSolidVelocityBefore(2, ToPlatePieceCentre(cell_number));
      reference.given_flow[ToIndex(ToPressureIndex(cell_number))] += -kFaceArea * plate_velocity;
    }
    return;
  }
  flow.At(ToPressureIndex(kNearFaceLowCell), kUnknownNearFace) = -kBlockedArea;
  flow.At(ToPressureIndex(kNearFaceHighCell), kUnknownNearFace) = kBlockedArea;
  for (const int cell_number : kCellsUnderPlate) {
    const std::array<double, kSolidNumberCount> coefficients =
        ComputeSolidVelocityCoefficients(2, ToPlatePieceCentre(cell_number));
    for (int number = 0; number < kSolidNumberCount; ++number) {
      flow.At(ToPressureIndex(cell_number), kUnknownSolidMotion + number) = -kFaceArea * coefficients[ToIndex(number)];
    }
  }
}

// The push from the forces: a pressure p on a face pushes with A (p_low - p_high) along +axis; on the solid the cell's
// pressure pushes with the force A e_z at the piece centre and the torque r x force about the origin.
void ApplyPush(const SceneVariant& variant, CoupledTermsReference& reference) {
  DenseMatrix& push = reference.push_per_pressure;
  for (const InteriorFace& face : kInteriorFaces) {
    const double area = kFaceArea;
    push.At(face.unknown_index, ToPressureIndex(face.low_cell)) = area;
    push.At(face.unknown_index, ToPressureIndex(face.high_cell)) = -area;
    // The blob end of a connection is at the blob pressure plus the offset; the given part is the offset's push.
    const double low_offset = face.low_cell == kGasCell ? kScene.blob_reference_offset : 0.0;
    const double high_offset = face.high_cell == kGasCell ? kScene.blob_reference_offset : 0.0;
    reference.given_push[ToIndex(face.unknown_index)] = area * (low_offset - high_offset);
  }
  if (variant.is_open_twin) {
    push.At(kUnknownNearFace, ToPressureIndex(kNearFaceLowCell)) = kFaceArea;
    push.At(kUnknownNearFace, ToPressureIndex(kNearFaceHighCell)) = -kFaceArea;
    return;
  }
  push.At(kUnknownNearFace, ToPressureIndex(kNearFaceLowCell)) = kBlockedArea;
  push.At(kUnknownNearFace, ToPressureIndex(kNearFaceHighCell)) = -kBlockedArea;
  for (const int cell_number : kCellsUnderPlate) {
    const Vec3 force = kFaceArea * ToUnitVector(2);
    const Vec3 torque = math::Cross(ToPlatePieceCentre(cell_number) - kScene.solid_origin, force);
    const int pressure_index = ToPressureIndex(cell_number);
    push.At(kUnknownSolidMotion + 0, pressure_index) = force.x;
    push.At(kUnknownSolidMotion + 1, pressure_index) = force.y;
    push.At(kUnknownSolidMotion + 2, pressure_index) = force.z;
    push.At(kUnknownSolidMotion + 3, pressure_index) = torque.x;
    push.At(kUnknownSolidMotion + 4, pressure_index) = torque.y;
    push.At(kUnknownSolidMotion + 5, pressure_index) = torque.z;
  }
}

DenseMatrix BuildZeroMatrix(int output_count, int input_count) {
  DenseMatrix matrix;
  matrix.output_count = output_count;
  matrix.input_count = input_count;
  matrix.entries.resize(ToIndex(output_count) * ToIndex(input_count), 0.0);
  return matrix;
}

std::vector<double> ComputeMatrixVectorProduct(const DenseMatrix& matrix, const std::vector<double>& vector) {
  std::vector<double> product(static_cast<std::size_t>(matrix.output_count), 0.0);
  for (int output_index = 0; output_index < matrix.output_count; ++output_index) {
    double sum = 0;
    for (int input_index = 0; input_index < matrix.input_count; ++input_index) {
      sum += matrix.At(output_index, input_index) * vector[static_cast<std::size_t>(input_index)];
    }
    product[static_cast<std::size_t>(output_index)] = sum;
  }
  return product;
}

// Solves L L^T result = right_side for the lower factor L.
std::vector<double> SolveWithCholeskyFactor(const DenseMatrix& factor, const std::vector<double>& right_side) {
  const int count = factor.output_count;
  std::vector<double> middle(static_cast<std::size_t>(count), 0.0);
  for (int output_index = 0; output_index < count; ++output_index) {
    double sum = right_side[static_cast<std::size_t>(output_index)];
    for (int input_index = 0; input_index < output_index; ++input_index) {
      sum -= factor.At(output_index, input_index) * middle[static_cast<std::size_t>(input_index)];
    }
    middle[static_cast<std::size_t>(output_index)] = sum / factor.At(output_index, output_index);
  }
  std::vector<double> result(static_cast<std::size_t>(count), 0.0);
  for (int output_index = count - 1; output_index >= 0; --output_index) {
    double sum = middle[static_cast<std::size_t>(output_index)];
    for (int input_index = output_index + 1; input_index < count; ++input_index) {
      // NOLINTNEXTLINE(readability-suspicious-call-argument): the transposed factor swaps the two indexes.
      sum -= factor.At(input_index, output_index) * result[static_cast<std::size_t>(input_index)];
    }
    result[static_cast<std::size_t>(output_index)] = sum / factor.At(output_index, output_index);
  }
  return result;
}

// The two errors of a solution, from the equations as written in the header (not from the operators the solves use).
void ApplyStepErrors(const CoupledTermsReference& reference, DenseStepResult& result) {
  const std::vector<double> rates = ComputeRatesAt(reference, result.velocity);
  std::vector<double> momentum_error(kUnknownCount, 0.0);
  for (int unknown = 0; unknown < kUnknownCount; ++unknown) {
    double sum = 0;
    for (int other = 0; other < kUnknownCount; ++other) {
      sum += reference.inertia.At(unknown, other)
          * (result.velocity[static_cast<std::size_t>(other)]
             - reference.velocity_before[static_cast<std::size_t>(other)]);
    }
    for (int point = 0; point < reference.rate_coefficients.output_count; ++point) {
      sum += reference.step_duration * reference.rate_weights[static_cast<std::size_t>(point)]
          * reference.rate_coefficients.At(point, unknown) * rates[static_cast<std::size_t>(point)];
    }
    for (int pressure = 0; pressure < kPressureCount; ++pressure) {
      sum -= reference.step_duration * reference.push_per_pressure.At(unknown, pressure)
          * result.pressure[static_cast<std::size_t>(pressure)];
    }
    sum -= reference.step_duration * reference.given_push[static_cast<std::size_t>(unknown)];
    momentum_error[static_cast<std::size_t>(unknown)] = sum;
  }
  result.largest_momentum_error = 0;
  for (const double value : momentum_error) {
    result.largest_momentum_error = std::max(result.largest_momentum_error, std::abs(value));
  }
  const std::vector<double> flow = ComputeMatrixVectorProduct(reference.flow_operator, result.velocity);
  result.largest_flow_error = 0;
  for (int pressure = 0; pressure < kPressureCount; ++pressure) {
    const auto index = static_cast<std::size_t>(pressure);
    const double flow_error = flow[index] + reference.given_flow[index]
        - reference.squeeze_allowance[index] * (result.pressure[index] - reference.carried_pressure[index]);
    result.largest_flow_error = std::max(result.largest_flow_error, std::abs(flow_error));
  }
}

}  // namespace

CoupledTermsReference BuildCoupledTermsReference(const CoupledTermsSettings& settings) {
  const SceneVariant variant = {.is_open_twin = settings.is_open_twin};
  CoupledTermsReference reference;
  reference.step_duration = kStepDuration;
  reference.liquid_face_count = variant.is_open_twin ? kInteriorFaceCount + 1 : kInteriorFaceCount;
  reference.unknown_names = {
      "face 01",
      "face 02",
      "face 04",
      "face 23",
      "face 15",
      "face 26",
      "face 37",
      "face 45",
      "face 46",
      "face 57",
      "face 67",
      variant.is_open_twin ? "face 13" : "near face",
      "solid Vx",
      "solid Vy",
      "solid Vz",
      "solid Wx",
      "solid Wy",
      "solid Wz",
  };
  reference.unknown_positions.assign(kUnknownCount, kScene.solid_origin);
  for (const InteriorFace& face : kInteriorFaces) {
    reference.unknown_positions[ToIndex(face.unknown_index)] = ToFaceCentre(face.axis, ToCoordinates(face.high_cell));
  }
  reference.unknown_positions[ToIndex(kUnknownNearFace)] = ToFaceCentre(1, ToCoordinates(kNearFaceHighCell));
  reference.pressure_names = {"cell 1", "cell 2", "cell 3", "cell 4", "cell 5", "cell 6", "cell 7", "blob"};
  reference.inertia = BuildZeroMatrix(kUnknownCount, kUnknownCount);
  reference.flow_operator = BuildZeroMatrix(kPressureCount, kUnknownCount);
  reference.push_per_pressure = BuildZeroMatrix(kUnknownCount, kPressureCount);
  reference.given_push.resize(kUnknownCount, 0.0);
  reference.velocity_before.assign(kUnknownCount, 0.0);
  for (std::size_t face = 0; face < kScene.face_velocity_before.size(); ++face) {
    reference.velocity_before[ToIndex(kInteriorFaces[face].unknown_index)] = kScene.face_velocity_before[face];
  }
  // The twin's face is open at 0 m/s before pressure.
  reference.velocity_before[ToIndex(kUnknownNearFace)] = variant.is_open_twin ? 0.0 : kScene.near_face_velocity_before;
  const std::array<double, kSolidNumberCount> solid_motion = {
      kScene.solid_velocity.x,
      kScene.solid_velocity.y,
      kScene.solid_velocity.z,
      kScene.solid_angular_velocity.x,
      kScene.solid_angular_velocity.y,
      kScene.solid_angular_velocity.z,
  };
  for (int number = 0; number < kSolidNumberCount; ++number) {
    reference.velocity_before[ToIndex(kUnknownSolidMotion + number)] = solid_motion[ToIndex(number)];
  }
  // Pa. Only the blob's counts: C is 0 for a cell.
  reference.carried_pressure = {100, 90, 80, 70, 60, 50, 40, kScene.blob_pressure_above_atmosphere};
  // The given flows: the cell that is told to make volume, and the blob's heat and boundary volume rates.
  reference.given_flow.assign(kPressureCount, 0.0);
  reference.given_flow[ToIndex(ToPressureIndex(5))] = kScene.added_volume_rate_of_cell_5;
  reference.given_flow[ToIndex(kPressureBlob)] = kScene.heat_volume_rate + kScene.boundary_volume_rate;
  // The blob's squeeze allowance S = gas volume / (heat ratio x background pressure x dt).
  reference.squeeze_allowance.assign(kPressureCount, 0.0);
  reference.squeeze_allowance[ToIndex(kPressureBlob)] =
      kScene.gas_volume / (kScene.heat_ratio * kScene.background_pressure * kStepDuration);

  ApplyInertia(variant, reference);
  // The builder's order: by cell, and in a cell the stretch points first, then the shear points.
  for (int cell_number = 0; cell_number < kCellCount; ++cell_number) {
    ApplyStretchPointsOfCell(variant, reference, settings.viscosity, cell_number);
    ApplyShearPointsOfCell(variant, reference, settings.viscosity, cell_number);
  }
  ApplyFlowOperator(variant, reference);
  ApplyPush(variant, reference);

  const int point_count = static_cast<int>(reference.rate_points.size());
  // NOLINTNEXTLINE(readability-suspicious-call-argument): one output for each rate point, one input for each unknown.
  reference.rate_coefficients = BuildZeroMatrix(point_count, kUnknownCount);
  for (int point = 0; point < point_count; ++point) {
    const ReferenceRatePoint& rate_point = reference.rate_points[ToIndex(point)];
    for (const ReferenceRatePointEntry& entry : rate_point.entries) {
      reference.rate_coefficients.At(point, entry.unknown_index) += entry.coefficient;
    }
    reference.rate_weights.push_back(rate_point.weight);
    reference.rate_from_solids.push_back(rate_point.rate_from_solids);
  }
  return reference;
}

DenseMatrix BuildVelocityOperator(const CoupledTermsReference& reference) {
  DenseMatrix operator_matrix = reference.inertia;
  for (std::size_t point = 0; point < reference.rate_points.size(); ++point) {
    const double scaled_weight = reference.step_duration * reference.rate_weights[point];
    for (int first = 0; first < kUnknownCount; ++first) {
      for (int second = 0; second < kUnknownCount; ++second) {
        // The product of the two coefficients comes first, so it is the same for (first, second) and (second, first).
        const double product = reference.rate_coefficients.At(static_cast<int>(point), first)
            * reference.rate_coefficients.At(static_cast<int>(point), second);
        operator_matrix.At(first, second) += scaled_weight * product;
      }
    }
  }
  return operator_matrix;
}

std::optional<DenseMatrix>
BuildPressureOperator(const CoupledTermsReference& reference, const DenseMatrix& velocity_operator) {
  const std::optional<DenseMatrix> factor = FindCholeskyFactor(velocity_operator);
  if (!factor.has_value()) {
    return std::nullopt;
  }
  DenseMatrix pressure_operator = BuildZeroMatrix(kPressureCount, kPressureCount);
  for (int second = 0; second < kPressureCount; ++second) {
    // K^-1 push of a unit of pressure `second`: the velocity answer to it.
    std::vector<double> push_column(kUnknownCount, 0.0);
    for (int unknown = 0; unknown < kUnknownCount; ++unknown) {
      push_column[static_cast<std::size_t>(unknown)] = reference.push_per_pressure.At(unknown, second);
    }
    const std::vector<double> answer = SolveWithCholeskyFactor(*factor, push_column);
    for (int first = 0; first < kPressureCount; ++first) {
      double sum = 0;
      for (int unknown = 0; unknown < kUnknownCount; ++unknown) {
        sum += reference.flow_operator.At(first, unknown) * answer[static_cast<std::size_t>(unknown)];
      }
      // D K^-1 D^T = -D K^-1 push, since the push is -D^T (the tests show it); the sign is taken once, here.
      pressure_operator.At(first, second) = -reference.step_duration * sum;
    }
  }
  for (int pressure = 0; pressure < kPressureCount; ++pressure) {
    pressure_operator.At(pressure, pressure) += reference.squeeze_allowance[static_cast<std::size_t>(pressure)];
  }
  return pressure_operator;
}

std::vector<double> ComputeBaseMomentum(const CoupledTermsReference& reference) {
  std::vector<double> momentum = ComputeMatrixVectorProduct(reference.inertia, reference.velocity_before);
  for (int unknown = 0; unknown < kUnknownCount; ++unknown) {
    double sum = 0;
    for (std::size_t point = 0; point < reference.rate_points.size(); ++point) {
      sum += reference.rate_coefficients.At(static_cast<int>(point), unknown) * reference.rate_weights[point]
          * reference.rate_from_solids[point];
    }
    const auto index = static_cast<std::size_t>(unknown);
    momentum[index] += reference.step_duration * (reference.given_push[index] - sum);
  }
  return momentum;
}

std::vector<double> ComputeRatesAt(const CoupledTermsReference& reference, const std::vector<double>& velocity) {
  std::vector<double> rates = ComputeMatrixVectorProduct(reference.rate_coefficients, velocity);
  for (std::size_t point = 0; point < rates.size(); ++point) {
    rates[point] += reference.rate_from_solids[point];
  }
  return rates;
}

double ComputePowerLostAt(const CoupledTermsReference& reference, const std::vector<double>& velocity) {
  const std::vector<double> rates = ComputeRatesAt(reference, velocity);
  double power_lost = 0;
  for (std::size_t point = 0; point < rates.size(); ++point) {
    power_lost += reference.rate_weights[point] * rates[point] * rates[point];
  }
  return power_lost;
}

double ComputeLargestAsymmetry(const DenseMatrix& matrix) {
  double largest = 0;
  for (int first = 0; first < matrix.output_count; ++first) {
    for (int second = 0; second < first; ++second) {
      largest = std::max(largest, std::abs(matrix.At(first, second) - matrix.At(second, first)));
    }
  }
  return largest;
}

DenseMatrix ComputeTranspose(const DenseMatrix& matrix) {
  DenseMatrix transpose = BuildZeroMatrix(matrix.input_count, matrix.output_count);
  for (int output_index = 0; output_index < matrix.output_count; ++output_index) {
    for (int input_index = 0; input_index < matrix.input_count; ++input_index) {
      // NOLINTNEXTLINE(readability-suspicious-call-argument): the transpose swaps the two indexes.
      transpose.At(input_index, output_index) = matrix.At(output_index, input_index);
    }
  }
  return transpose;
}

std::optional<DenseMatrix> FindCholeskyFactor(const DenseMatrix& matrix) {
  const int count = matrix.output_count;
  DenseMatrix factor = BuildZeroMatrix(count, count);
  for (int output_index = 0; output_index < count; ++output_index) {
    for (int input_index = 0; input_index <= output_index; ++input_index) {
      double sum = matrix.At(output_index, input_index);
      for (int inner = 0; inner < input_index; ++inner) {
        // NOLINTNEXTLINE(readability-suspicious-call-argument): entry (input, inner) of the factor.
        sum -= factor.At(output_index, inner) * factor.At(input_index, inner);
      }
      if (output_index == input_index) {
        // A pivot that is not above 0, or not a number, means the matrix is not positive definite.
        if (!(sum > 0)) {
          return std::nullopt;
        }
        factor.At(output_index, output_index) = std::sqrt(sum);
      } else {
        factor.At(output_index, input_index) = sum / factor.At(input_index, input_index);
      }
    }
  }
  return factor;
}

std::optional<DenseStepResult> SolveStepThroughPressure(const CoupledTermsReference& reference) {
  const DenseMatrix velocity_operator = BuildVelocityOperator(reference);
  const std::optional<DenseMatrix> velocity_factor = FindCholeskyFactor(velocity_operator);
  if (!velocity_factor.has_value()) {
    return std::nullopt;
  }
  const std::optional<DenseMatrix> pressure_operator = BuildPressureOperator(reference, velocity_operator);
  if (!pressure_operator.has_value()) {
    return std::nullopt;
  }
  const std::optional<DenseMatrix> pressure_factor = FindCholeskyFactor(*pressure_operator);
  if (!pressure_factor.has_value()) {
    return std::nullopt;
  }
  // The pressure equation: (dt D K^-1 D^T + C) z = D K^-1 base_momentum + b + C z_carried.
  const std::vector<double> base_momentum = ComputeBaseMomentum(reference);
  const std::vector<double> velocity_without_pressure = SolveWithCholeskyFactor(*velocity_factor, base_momentum);
  std::vector<double> right_side = ComputeMatrixVectorProduct(reference.flow_operator, velocity_without_pressure);
  for (int pressure = 0; pressure < kPressureCount; ++pressure) {
    const auto index = static_cast<std::size_t>(pressure);
    right_side[index] +=
        reference.given_flow[index] + reference.squeeze_allowance[index] * reference.carried_pressure[index];
  }
  DenseStepResult result;
  result.pressure = SolveWithCholeskyFactor(*pressure_factor, right_side);
  // x = K^-1 (base_momentum - dt D^T z), with D^T z the minus of the push.
  std::vector<double> momentum = base_momentum;
  for (int unknown = 0; unknown < kUnknownCount; ++unknown) {
    double push = 0;
    for (int pressure = 0; pressure < kPressureCount; ++pressure) {
      push += reference.push_per_pressure.At(unknown, pressure) * result.pressure[static_cast<std::size_t>(pressure)];
    }
    momentum[static_cast<std::size_t>(unknown)] += reference.step_duration * push;
  }
  result.velocity = SolveWithCholeskyFactor(*velocity_factor, momentum);
  ApplyStepErrors(reference, result);
  return result;
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): one assembly and one elimination, kept together.
std::optional<DenseStepResult> SolveStepThroughSaddlePoint(const CoupledTermsReference& reference) {
  // One symmetric system in (x, z): [K, dt D^T; dt D, -dt C] [x; z] = [base_momentum; -dt (b + C z_carried)].
  const int count = kUnknownCount + kPressureCount;
  const DenseMatrix velocity_operator = BuildVelocityOperator(reference);
  DenseMatrix system = BuildZeroMatrix(count, count);
  std::vector<double> right_side(static_cast<std::size_t>(count), 0.0);
  const std::vector<double> base_momentum = ComputeBaseMomentum(reference);
  for (int first = 0; first < kUnknownCount; ++first) {
    for (int second = 0; second < kUnknownCount; ++second) {
      system.At(first, second) = velocity_operator.At(first, second);
    }
    right_side[static_cast<std::size_t>(first)] = base_momentum[static_cast<std::size_t>(first)];
  }
  for (int pressure = 0; pressure < kPressureCount; ++pressure) {
    const int equation = kUnknownCount + pressure;
    const auto index = static_cast<std::size_t>(pressure);
    for (int unknown = 0; unknown < kUnknownCount; ++unknown) {
      const double flow_entry = reference.step_duration * reference.flow_operator.At(pressure, unknown);
      system.At(equation, unknown) = flow_entry;
      system.At(unknown, equation) = flow_entry;
    }
    system.At(equation, equation) = -reference.step_duration * reference.squeeze_allowance[index];
    right_side[static_cast<std::size_t>(equation)] = -reference.step_duration
        * (reference.given_flow[index] + reference.squeeze_allowance[index] * reference.carried_pressure[index]);
  }
  // Gaussian elimination with the largest pivot of the column.
  for (int column = 0; column < count; ++column) {
    int pivot_equation = column;
    for (int equation = column + 1; equation < count; ++equation) {
      if (std::abs(system.At(equation, column)) > std::abs(system.At(pivot_equation, column))) {
        pivot_equation = equation;
      }
    }
    if (system.At(pivot_equation, column) == 0) {
      return std::nullopt;
    }
    if (pivot_equation != column) {
      for (int input_index = 0; input_index < count; ++input_index) {
        std::swap(system.At(pivot_equation, input_index), system.At(column, input_index));
      }
      std::swap(right_side[static_cast<std::size_t>(pivot_equation)], right_side[static_cast<std::size_t>(column)]);
    }
    for (int equation = column + 1; equation < count; ++equation) {
      const double factor = system.At(equation, column) / system.At(column, column);
      for (int input_index = column; input_index < count; ++input_index) {
        system.At(equation, input_index) -= factor * system.At(column, input_index);
      }
      right_side[static_cast<std::size_t>(equation)] -= factor * right_side[static_cast<std::size_t>(column)];
    }
  }
  std::vector<double> solution(static_cast<std::size_t>(count), 0.0);
  for (int equation = count - 1; equation >= 0; --equation) {
    double sum = right_side[static_cast<std::size_t>(equation)];
    for (int input_index = equation + 1; input_index < count; ++input_index) {
      sum -= system.At(equation, input_index) * solution[static_cast<std::size_t>(input_index)];
    }
    solution[static_cast<std::size_t>(equation)] = sum / system.At(equation, equation);
  }
  DenseStepResult result;
  result.velocity.resize(kUnknownCount);
  result.pressure.resize(kPressureCount);
  for (int unknown = 0; unknown < kUnknownCount; ++unknown) {
    result.velocity[ToIndex(unknown)] = solution[ToIndex(unknown)];
  }
  for (int pressure = 0; pressure < kPressureCount; ++pressure) {
    result.pressure[ToIndex(pressure)] = solution[ToIndex(kUnknownCount + pressure)];
  }
  ApplyStepErrors(reference, result);
  return result;
}

}  // namespace fluidity::viscosity
