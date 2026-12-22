#include "fluidity/viscosity/testing/coupled_terms_reference.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "fluidity/base/vec3.h"

namespace fluidity::viscosity {
namespace {

// The numbers of the scene (see the header). Every cell is 0.1 m wide and deep.
constexpr double kCellWidth = 0.1;  // m.
constexpr double kFaceArea = kCellWidth * kCellWidth;  // m2.
constexpr double kCellVolume = kFaceArea * kCellWidth;  // m3.
constexpr double kLiquidDensity = 1000;  // kg/m3.
constexpr double kStepDuration = 0.01;  // s.
constexpr double kBlockedShare = 0.4;  // Share of the face between cells 1 and 2 that the material blocks.
constexpr double kBlockedArea = kBlockedShare * kFaceArea;  // m2, A_k.
constexpr double kOpenArea = (1 - kBlockedShare) * kFaceArea;  // m2.
constexpr double kNearFaceMass = 0.12;  // kg.
constexpr double kSolidMass = 0.5;  // kg.
constexpr double kReferenceOffset = 5;  // Pa, the far end of a blob connection is the blob pressure plus this.
// The stick of rule (a) and of the near face (m2): the surface lies half a cell from the read face, d = h / 2, so a
// shear point has -/+ 0.5 / d = -/+ 1 / h on the read face and +/- 1 / h on what the surface moves with.
constexpr double kStickCoefficient = 1 / kCellWidth;  // 1/m.
// A shear point of two faces one cell apart: -/+ 0.5 / h.
constexpr double kPairCoefficient = 0.5 / kCellWidth;  // 1/m.
constexpr int kSolidNumberCount = 6;

// The free solid: the origin (its centre of mass), the points of its faces that touch liquid, and its inertia tensor.
constexpr Vec3 kSolidOrigin{.x = 0.34, .y = 0.16, .z = 0.03};  // m.
constexpr Vec3 kCornerPoint{.x = 0.3, .y = 0.1, .z = 0.05};  // m, Q of the shear point at the solid.
constexpr Vec3 kCell6SolidFaceCentre{.x = 0.3, .y = 0.15, .z = 0.05};  // m, the face of cell 6 on the solid.
constexpr Vec3 kCell3SolidFaceCentre{.x = 0.35, .y = 0.1, .z = 0.05};  // m, the face of cell 3 on the solid.
constexpr std::array<std::array<double, 3>, 3> kSolidInertiaTensor{
    std::array<double, 3>{1.2e-3, 1e-4, -5e-5},
    std::array<double, 3>{1e-4, 1.0e-3, 8e-5},
    std::array<double, 3>{-5e-5, 8e-5, 0.9e-3},
};  // kg m2, about the origin, world axes.

constexpr double kGasVolume = kCellVolume;  // m3.
constexpr double kHeatRatio = 1.4;
constexpr double kAtmosphere = 101325;  // Pa.
constexpr double kHeatVolumeRate = 2e-6;  // m3/s.
constexpr double kBoundaryVolumeRate = 0.5e-6;  // m3/s.

constexpr std::size_t ToIndex(int value) {
  return static_cast<std::size_t>(value);
}

double ComputeAxisPart(Vec3 vector, int axis) {
  if (axis == 0) {
    return vector.x;
  }
  if (axis == 1) {
    return vector.y;
  }
  return vector.z;
}

Vec3 ToUnitVector(int axis) {
  return {.x = axis == 0 ? 1.0 : 0.0, .y = axis == 1 ? 1.0 : 0.0, .z = axis == 2 ? 1.0 : 0.0};
}

// The velocity of a point of the solid along `axis`, for each of the six numbers: e_axis . V + (Omega x r)_axis with r
// the point minus the origin. Each angular entry is found by turning the solid about one world axis at 1 rad/s, so the
// push of the solid (below) is a different formula, r x force, that the tests compare with.
std::array<double, kSolidNumberCount> ComputeSolidVelocityCoefficients(int axis, Vec3 point) {
  const Vec3 offset = point - kSolidOrigin;
  std::array<double, kSolidNumberCount> coefficients{};
  coefficients[static_cast<std::size_t>(axis)] = 1;
  for (int turn_axis = 0; turn_axis < 3; ++turn_axis) {
    const Vec3 point_velocity = math::Cross(ToUnitVector(turn_axis), offset);
    const int angular_number = 3 + turn_axis;
    coefficients[ToIndex(angular_number)] = ComputeAxisPart(point_velocity, axis);
  }
  return coefficients;
}

// A face of a liquid cell that a closed solid covers, with the axis of its normal and its centre.
struct SolidFace {
  int pressure_index = 0;
  int axis = 0;
  Vec3 centre{};
};

constexpr SolidFace kCell6Face{.pressure_index = kPressureCell6, .axis = 0, .centre = kCell6SolidFaceCentre};
constexpr SolidFace kCell3Face{.pressure_index = kPressureCell3, .axis = 1, .centre = kCell3SolidFaceCentre};

// A liquid face between a low cell and a high cell, with its open area and the offsets of the reference pressures at
// its ends: a blob end is at the blob pressure plus the offset.
struct LiquidFace {
  int unknown_index = 0;
  int low_pressure = 0;
  int high_pressure = 0;
  double open_area = 0;  // m2.
  double low_offset = 0;  // Pa.
  double high_offset = 0;  // Pa.
};

constexpr std::array<LiquidFace, 8> kLiquidFaces{
    LiquidFace{
        .unknown_index = kUnknownFace01,
        .low_pressure = kPressureCell0,
        .high_pressure = kPressureCell1,
        .open_area = kFaceArea,
    },
    LiquidFace{
        .unknown_index = kUnknownFace12,
        .low_pressure = kPressureCell1,
        .high_pressure = kPressureCell2,
        .open_area = kOpenArea,
    },
    LiquidFace{
        .unknown_index = kUnknownFace23,
        .low_pressure = kPressureCell2,
        .high_pressure = kPressureCell3,
        .open_area = kFaceArea,
    },
    LiquidFace{
        .unknown_index = kUnknownFace45,
        .low_pressure = kPressureBlob,
        .high_pressure = kPressureCell5,
        .open_area = kFaceArea,
        .low_offset = kReferenceOffset,
    },
    LiquidFace{
        .unknown_index = kUnknownFace56,
        .low_pressure = kPressureCell5,
        .high_pressure = kPressureCell6,
        .open_area = kFaceArea,
    },
    LiquidFace{
        .unknown_index = kUnknownFace04,
        .low_pressure = kPressureCell0,
        .high_pressure = kPressureBlob,
        .open_area = kFaceArea,
        .high_offset = kReferenceOffset,
    },
    LiquidFace{
        .unknown_index = kUnknownFace15,
        .low_pressure = kPressureCell1,
        .high_pressure = kPressureCell5,
        .open_area = kFaceArea,
    },
    LiquidFace{
        .unknown_index = kUnknownFace26,
        .low_pressure = kPressureCell2,
        .high_pressure = kPressureCell6,
        .open_area = kFaceArea,
    },
};

DenseMatrix BuildZeroMatrix(int output_count, int input_count) {
  DenseMatrix matrix;
  matrix.output_count = output_count;
  matrix.input_count = input_count;
  matrix.entries.resize(ToIndex(output_count) * ToIndex(input_count), 0.0);
  return matrix;
}

void ApplyNewRatePoint(
    CoupledTermsReference& reference,
    std::string name,
    std::string source,
    double weight,
    double rate_from_solids,
    std::vector<ReferenceRatePointEntry> entries
) {
  reference.rate_points.push_back(
      ReferenceRatePoint{
          .name = std::move(name),
          .source = std::move(source),
          .weight = weight,
          .rate_from_solids = rate_from_solids,
          .entries = std::move(entries),
      }
  );
}

ReferenceRatePointEntry ToEntry(int unknown_index, double coefficient) {
  return {.unknown_index = unknown_index, .coefficient = coefficient};
}

// The velocity of the solid at the centre of a covered face, along the face's axis, for the six numbers, as entries.
std::vector<ReferenceRatePointEntry> ToSolidEntries(int axis, Vec3 point, double scale) {
  const std::array<double, kSolidNumberCount> coefficients = ComputeSolidVelocityCoefficients(axis, point);
  std::vector<ReferenceRatePointEntry> entries;
  entries.reserve(kSolidNumberCount);
  for (int number = 0; number < kSolidNumberCount; ++number) {
    entries.push_back({
        .unknown_index = kUnknownSolidMotion + number,
        .coefficient = scale * coefficients[static_cast<std::size_t>(number)],
    });
  }
  return entries;
}

// The velocity of the solid at a covered face before the step, along the face's axis: R x_before.
double ComputeSolidVelocityBefore(const SolidFace& face, const std::vector<double>& velocity_before) {
  const std::array<double, kSolidNumberCount> coefficients = ComputeSolidVelocityCoefficients(face.axis, face.centre);
  double velocity = 0;
  for (int number = 0; number < kSolidNumberCount; ++number) {
    const int unknown_number = kUnknownSolidMotion + number;
    velocity += coefficients[ToIndex(number)] * velocity_before[ToIndex(unknown_number)];
  }
  return velocity;
}

void ApplyStretchPoints(CoupledTermsReference& reference, double viscosity) {
  const double weight = 2 * viscosity * kCellVolume;
  const double near_face_before = reference.velocity_before[ToIndex(kUnknownNearFace)];
  const double open_coefficient = kOpenArea / kCellVolume;  // 6 1/m: open area over open volume.
  const double full_coefficient = kFaceArea / kCellVolume;  // 10 1/m.
  const std::string source = "design 06 step 2: sign x open_area / open_volume, + on the high side";
  const std::string solid_source = source + "; the solid part at its velocity before the step in g";
  const std::string near_source = source + "; the blocked 40 % at w_before in g (A24 text kept by A26)";
  // Cell 0 and cell 1: the left side of cell 0 and the bottom of both are closed sides at velocity 0.
  ApplyNewRatePoint(reference, "stretch x of cell 0", source, weight, 0, {ToEntry(kUnknownFace01, full_coefficient)});
  ApplyNewRatePoint(reference, "stretch y of cell 0", source, weight, 0, {ToEntry(kUnknownFace04, full_coefficient)});
  ApplyNewRatePoint(
      reference,
      "stretch x of cell 1",
      near_source,
      weight,
      kBlockedArea * near_face_before / kCellVolume,
      {ToEntry(kUnknownFace01, -full_coefficient), ToEntry(kUnknownFace12, open_coefficient)}
  );
  ApplyNewRatePoint(reference, "stretch y of cell 1", source, weight, 0, {ToEntry(kUnknownFace15, full_coefficient)});
  ApplyNewRatePoint(
      reference,
      "stretch x of cell 2",
      near_source,
      weight,
      -kBlockedArea * near_face_before / kCellVolume,
      {ToEntry(kUnknownFace12, -open_coefficient), ToEntry(kUnknownFace23, full_coefficient)}
  );
  ApplyNewRatePoint(reference, "stretch y of cell 2", source, weight, 0, {ToEntry(kUnknownFace26, full_coefficient)});
  ApplyNewRatePoint(reference, "stretch x of cell 3", source, weight, 0, {ToEntry(kUnknownFace23, -full_coefficient)});
  ApplyNewRatePoint(
      reference,
      "stretch y of cell 3",
      solid_source,
      weight,
      kFaceArea * ComputeSolidVelocityBefore(kCell3Face, reference.velocity_before) / kCellVolume,
      {}
  );
  ApplyNewRatePoint(
      reference,
      "stretch x of cell 5",
      source,
      weight,
      0,
      {ToEntry(kUnknownFace45, -full_coefficient), ToEntry(kUnknownFace56, full_coefficient)}
  );
  ApplyNewRatePoint(reference, "stretch y of cell 5", source, weight, 0, {ToEntry(kUnknownFace15, -full_coefficient)});
  ApplyNewRatePoint(
      reference,
      "stretch x of cell 6",
      solid_source,
      weight,
      kFaceArea * ComputeSolidVelocityBefore(kCell6Face, reference.velocity_before) / kCellVolume,
      {ToEntry(kUnknownFace56, -full_coefficient)}
  );
  ApplyNewRatePoint(reference, "stretch y of cell 6", source, weight, 0, {ToEntry(kUnknownFace26, -full_coefficient)});
}

void ApplyShearPoints(CoupledTermsReference& reference, double viscosity) {
  // The weight of an edge shear point is 4 x viscosity x the liquid volume of its quarters: a quarter is a quarter of
  // a cell, so 3 liquid cells give 3 x viscosity x cell volume and 4 give 4 x viscosity x cell volume.
  const double three_quarter_weight = 3 * viscosity * kCellVolume;
  const double four_quarter_weight = 4 * viscosity * kCellVolume;
  ApplyNewRatePoint(
      reference,
      "shear xy at the corner of cells 0, 1, 4, 5 (beside the blob)",
      "design 06 step 3, edge point, all four faces read; cell 4 is gas, so 3 liquid quarters",
      three_quarter_weight,
      0,
      {
          ToEntry(kUnknownFace01, -kPairCoefficient),
          ToEntry(kUnknownFace45, kPairCoefficient),
          ToEntry(kUnknownFace04, -kPairCoefficient),
          ToEntry(kUnknownFace15, kPairCoefficient),
      }
  );
  ApplyNewRatePoint(
      reference,
      "shear xy at the corner of cells 1, 2, 5, 6 (near face)",
      "design 06 'Stick' (A26, A27) and rule M (m2): the face between cells 1 and 2 is the near face, d = h / 2, so "
      "-1/h on w and +1/h on the read face above it; the other derivative reads two faces one cell apart",
      four_quarter_weight,
      0,
      {
          ToEntry(kUnknownNearFace, -kStickCoefficient),
          ToEntry(kUnknownFace56, kStickCoefficient),
          ToEntry(kUnknownFace15, -kPairCoefficient),
          ToEntry(kUnknownFace26, kPairCoefficient),
      }
  );
  std::vector<ReferenceRatePointEntry> solid_point_entries;
  solid_point_entries.push_back({.unknown_index = kUnknownFace23, .coefficient = -kStickCoefficient});
  solid_point_entries.push_back({.unknown_index = kUnknownFace26, .coefficient = -kStickCoefficient});
  const std::vector<ReferenceRatePointEntry> x_entries = ToSolidEntries(0, kCornerPoint, kStickCoefficient);
  const std::vector<ReferenceRatePointEntry> y_entries = ToSolidEntries(1, kCornerPoint, kStickCoefficient);
  for (std::size_t number = 0; number < x_entries.size(); ++number) {
    solid_point_entries.push_back({
        .unknown_index = x_entries[number].unknown_index,
        .coefficient = x_entries[number].coefficient + y_entries[number].coefficient,
    });
  }
  ApplyNewRatePoint(
      reference,
      "shear xy at the corner of cells 2, 3, 6, 7 (free solid)",
      "design 06 rule (a) with m3 and 'Stick' (A27): both derivatives take the solid, d = h / 2, "
      "-1/h on the read faces and +1/h R xi at Q on the solid; cell 7 is solid, so 3 liquid quarters",
      three_quarter_weight,
      0,
      std::move(solid_point_entries)
  );
}

void ApplyInertia(CoupledTermsReference& reference) {
  DenseMatrix& inertia = reference.inertia;
  for (const LiquidFace& face : kLiquidFaces) {
    // The liquid on the path between the centres: density x open area x distance (design 06 step 6).
    inertia.At(face.unknown_index, face.unknown_index) = kLiquidDensity * face.open_area * kCellWidth;
  }
  inertia.At(kUnknownNearFace, kUnknownNearFace) = kNearFaceMass;
  for (int axis = 0; axis < 3; ++axis) {
    inertia.At(kUnknownSolidMotion + axis, kUnknownSolidMotion + axis) = kSolidMass;
    for (int turn_axis = 0; turn_axis < 3; ++turn_axis) {
      inertia.At(kUnknownSolidMotion + 3 + axis, kUnknownSolidMotion + 3 + turn_axis) =
          kSolidInertiaTensor[ToIndex(axis)][ToIndex(turn_axis)];
    }
  }
}

// D from the flow of volume: a face is outflow for its low cell and inflow for its high cell; a solid face is outflow
// for the cell when the solid moves away along the normal out of the cell (the liquid at the face moves with it).
void ApplyFlowOperator(CoupledTermsReference& reference) {
  DenseMatrix& flow = reference.flow_operator;
  for (const LiquidFace& face : kLiquidFaces) {
    flow.At(face.low_pressure, face.unknown_index) = -face.open_area;
    flow.At(face.high_pressure, face.unknown_index) = face.open_area;
  }
  flow.At(kPressureCell1, kUnknownNearFace) = -kBlockedArea;
  flow.At(kPressureCell2, kUnknownNearFace) = kBlockedArea;
  for (const SolidFace& face : {kCell6Face, kCell3Face}) {
    const std::array<double, kSolidNumberCount> coefficients = ComputeSolidVelocityCoefficients(face.axis, face.centre);
    for (int number = 0; number < kSolidNumberCount; ++number) {
      flow.At(face.pressure_index, kUnknownSolidMotion + number) =
          -kFaceArea * coefficients[static_cast<std::size_t>(number)];
    }
  }
}

// The push from the forces: a pressure p on a face pushes with A (p_low - p_high) along +axis; on the solid the cell's
// pressure pushes with the force A e_axis at the face centre and the torque r x force about the origin.
void ApplyPush(CoupledTermsReference& reference) {
  DenseMatrix& push = reference.push_per_pressure;
  for (const LiquidFace& face : kLiquidFaces) {
    push.At(face.unknown_index, face.low_pressure) = face.open_area;
    push.At(face.unknown_index, face.high_pressure) = -face.open_area;
    reference.given_push[static_cast<std::size_t>(face.unknown_index)] =
        face.open_area * (face.low_offset - face.high_offset);
  }
  push.At(kUnknownNearFace, kPressureCell1) = kBlockedArea;
  push.At(kUnknownNearFace, kPressureCell2) = -kBlockedArea;
  for (const SolidFace& face : {kCell6Face, kCell3Face}) {
    const Vec3 force = kFaceArea * ToUnitVector(face.axis);
    const Vec3 torque = math::Cross(face.centre - kSolidOrigin, force);
    push.At(kUnknownSolidMotion + 0, face.pressure_index) = force.x;
    push.At(kUnknownSolidMotion + 1, face.pressure_index) = force.y;
    push.At(kUnknownSolidMotion + 2, face.pressure_index) = force.z;
    push.At(kUnknownSolidMotion + 3, face.pressure_index) = torque.x;
    push.At(kUnknownSolidMotion + 4, face.pressure_index) = torque.y;
    push.At(kUnknownSolidMotion + 5, face.pressure_index) = torque.z;
  }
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
  CoupledTermsReference reference;
  reference.step_duration = kStepDuration;
  reference.unknown_names = {
      "face 01",
      "face 12",
      "face 23",
      "face 45",
      "face 56",
      "face 04",
      "face 15",
      "face 26",
      "near face",
      "solid Vx",
      "solid Vy",
      "solid Vz",
      "solid Wx",
      "solid Wy",
      "solid Wz",
  };
  reference.pressure_names = {"cell 0", "cell 1", "cell 2", "cell 3", "cell 5", "cell 6", "blob"};
  reference.inertia = BuildZeroMatrix(kUnknownCount, kUnknownCount);
  reference.flow_operator = BuildZeroMatrix(kPressureCount, kUnknownCount);
  reference.push_per_pressure = BuildZeroMatrix(kUnknownCount, kPressureCount);
  reference.given_push.resize(kUnknownCount, 0.0);
  reference.velocity_before = {
      0.05,
      0.02,
      -0.03,
      0.04,
      0.01,
      -0.02,
      0.03,
      0.015,  // The eight liquid faces, m/s.
      0.06,  // The near face, m/s.
      0.02,
      -0.01,
      0.005,
      0.1,
      -0.2,
      0.3,  // The solid: V (m/s) then Omega (rad/s).
  };
  reference.carried_pressure = {100, 90, 80, 70, 60, 50, 30};  // Pa. Only the blob's counts: C is 0 for a cell.
  // The given flows: a cell that is told to make volume, and the blob's heat and boundary volume rates.
  reference.given_flow = {0, 0, 0, 0, 1e-6, 0, kHeatVolumeRate + kBoundaryVolumeRate};
  // The blob's squeeze allowance S = gas volume / (heat ratio x atmosphere x dt).
  reference.squeeze_allowance = {0, 0, 0, 0, 0, 0, kGasVolume / (kHeatRatio * kAtmosphere * kStepDuration)};

  ApplyInertia(reference);
  ApplyStretchPoints(reference, settings.viscosity);
  ApplyShearPoints(reference, settings.viscosity);
  ApplyFlowOperator(reference);
  ApplyPush(reference);

  const int point_count = static_cast<int>(reference.rate_points.size());
  // NOLINTNEXTLINE(readability-suspicious-call-argument): one output for each rate point, one input for each unknown.
  reference.rate_coefficients = BuildZeroMatrix(point_count, kUnknownCount);
  for (int point = 0; point < point_count; ++point) {
    const ReferenceRatePoint& rate_point = reference.rate_points[static_cast<std::size_t>(point)];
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
