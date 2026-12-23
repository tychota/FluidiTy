// The element types of the pressure equations that the CPU and the GPU share.
//
// Purpose: name what one cell equation, one connection, one blob of liquid, one free solid, one material boundary,
//   one blocking material face and one sealed gas blob hold, so that the builders, the solver and GPU code read one
//   layout.
//
// Idea: every cell that holds liquid or gas has one CellEquation: the volume it must gain, the squeeze it allows and
//   the pressure it carried in. Every face piece that is open and touches such a cell has one CellConnection: how
//   much flow a pressure difference of 1 Pa moves through it. A blob is a connected body of liquid in one solve; its
//   class says how its pressure is fixed (BlobClass). The other types describe what presses on the equations from
//   outside: a free solid, the boundary of two liquids that do not mix, a blocking material and a sealed gas blob.
//   This header includes no host-only header (no <expected>, no grid values). The equations of a whole solve, their
//   inputs and the functions that build them are CPU-only (pressure/pressure_equations.h).
//   Sizes (static_assert below, one layout on the CPU and the GPU): CellEquation 56 bytes, CellConnection 80,
//   PressureBlob 32, FreeSolidPush 56, FreeSolidInertia 80, MaterialBoundary 32, BlockingMaterialFace 40,
//   SealedGasBlob 56.
//
// Owns:    kNoEquation, kNoBlob, CellEquation, CellConnection, BlobClass, PressureBlob, FreeSolidPush,
//          FreeSolidInertia, MaterialBoundary, SealedBlobCheck, BlockingMaterialFace, SealedGasBlob
// Uses:    CellPlaceIndex, FacePlaceIndex, kNoIndex (grid/grid_ids.h), Vec3 (base/vec3.h), Mat3 (base/mat3.h)
// Used by: the pressure equations and the free-solid inverse mass (pressure/free_solid_guide_math.h)
// Read:    docs/method-paper/fluidity-method.typ <sec-pressure>

#pragma once

#include <cstdint>
#include <type_traits>

#include "fluidity/base/mat3.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/grid_ids.h"

namespace fluidity::pressure {

// The equation index of a connection end that is not an equation cell.
inline constexpr std::uint32_t kNoEquation = 0xFFFFFFFFU;

// The blob index of a cell that has no equation.
inline constexpr std::uint32_t kNoBlob = 0xFFFFFFFFU;

// The balance equation of one cell that holds liquid or gas. One per such cell, ordered by cell_index. 56 bytes.
struct CellEquation {
  grid::CellPlaceIndex cell_index{.value = grid::kNoIndex};
  std::uint32_t blob_index = 0;  // Which connected body of liquid.
  double filled_volume = 0;  // m3.
  double added_volume_rate = 0;  // m3/s the cell must gain: sources, gas expansion, volume correction.
  double squeeze_allowance = 0;  // m3/(Pa s) = filled_volume / (bulk_stiffness step_duration). 0: none.
  double carried_pressure = 0;  // Pa. Pressure brought into this step; also the starting guess.
  double flow_imbalance_before_pressure = 0;  // m3/s, inflow minus outflow, liquid and solid parts.
  // m3/(Pa s): squeeze_allowance plus flow_per_pressure of every connection, then g of every blocking-material face
  // that has this cell's equation at an end.
  double own_weight = 0;
};

// The term that couples two cells: one per face piece with open_area > 0 that touches an equation cell. 80 bytes.
struct CellConnection {
  grid::FacePlaceIndex face_piece_index{.value = grid::kNoIndex};
  std::uint32_t equation_low = kNoEquation;  // The equation of cell_low, or kNoEquation.
  std::uint32_t equation_high = kNoEquation;  // The equation of cell_high, or kNoEquation.
  double open_area = 0;  // m2. Copied from the snapshot; the only area used anywhere.
  double face_density = 0;  // kg/m3.
  double velocity_per_pressure = 0;  // (m/s)/Pa = step_duration / (face_density pressure_distance).
  double flow_per_pressure = 0;  // m3/(Pa s) = open_area velocity_per_pressure.
  double pressure_jump = 0;  // Pa, high minus low at rest, between two liquids that do not mix.
  // Pa at an end that is not an equation cell: surface tension times the curvature at the crossing of the connection
  // (ComputeCurvatureAtCrossing) plus, in this order, the sealed gas
  // blob's gas_pressure_above_background (the blob's own pressure is the unknown), the tracked gas's pressure, the air
  // pocket's pressure, else 0 (atmosphere).
  double reference_pressure = 0;
  double solid_volume_rate = 0;  // m3/s along +axis. Copied from the snapshot.
  double velocity_before_pressure = 0;  // m/s along +axis.
};

// How a blob's pressure is fixed.
enum class BlobClass : std::uint8_t {
  kHasReferencePressure,  // A connection to air gives the blob's pressure a value.
  kCanBeSqueezed,  // No air end, but some cell may be squeezed, so the volume it gains has a place to go.
  kSealed,  // No air end and nothing to squeeze: its pressure is known only up to a constant.
};

// One connected body of liquid in one solve. 32 bytes.
struct PressureBlob {
  grid::CellPlaceIndex first_cell_index{.value = grid::kNoIndex};
  BlobClass blob_class = BlobClass::kSealed;
  double filled_volume = 0;  // m3.
  // m3/s a kSealed blob cannot absorb. The solve takes each cell's share of it (by filled_volume) out of the error it
  // keeps, so that error sums to 0 over a sealed blob; the check uses the true right side.
  double incompatible_volume_rate = 0;
  double pressure_offset = 0;  // Pa added to a kSealed blob after the solve.
};

// The motion map of one free solid, from the solids module. 56 bytes.
struct FreeSolidPush {
  std::uint32_t solid_index = 0;
  std::uint32_t equation_index = 0;  // The equation whose cell pressure pushes the solid.
  Vec3 force_per_pressure{};  // N/Pa on the solid from this cell's pressure.
  Vec3 torque_per_pressure{};  // N m/Pa on the solid from this cell's pressure.
};

// One free solid as the pressure solve sees it, in FreeSolidPush::solid_index order. 80 bytes.
// M = diag(mass identity, inertia_at_start): the six axes are the linear velocity V then the angular velocity Omega,
// in world axes. torque_per_pressure of FreeSolidPush is about origin_at_start, which is the solid's centre of mass at
// the start of the step; inertia_at_start is in world axes about that centre.
struct FreeSolidInertia {
  double mass = 0;  // kg, > 0.
  Mat3 inertia_at_start{};  // kg m2, world axes, about origin_at_start; symmetric positive.
};

// The boundary between two liquids that do not mix. 32 bytes.
struct MaterialBoundary {
  grid::FacePlaceIndex face_piece_index{.value = grid::kNoIndex};
  double low_share = 0;  // 0..1 of pressure_distance inside the low cell's liquid.
  double surface_tension = 0;  // N/m.
  double surface_curvature = 0;  // 1/m, positive when the low liquid bulges out.
};

// When kSealedBlobVolumeMismatch is checked.
enum class SealedBlobCheck : std::uint8_t {
  kWhenBuilt,  // The build fails with kSealedBlobVolumeMismatch (liquid).
  kWhenRatesApplied,  // The build only reports incompatible_volume_rate; ApplyAddedVolumeRate checks (gas).
};

// One face piece where liquid meets a blocking material set. 40 bytes.
struct BlockingMaterialFace {
  grid::FacePlaceIndex face_piece_index{.value = grid::kNoIndex};
  std::uint32_t material_set = 0;  // Index into the step's list of blocking sets.
  double blocked_area = 0;  // m2, > 0: this set's corner areas summed.
  double face_mass = 0;  // kg, > 0: the set's mass on the piece.
  double velocity_before_pressure = 0;  // m/s along +axis, after forces and solid contact.
  double coverage_volume_rate = 0;  // m3/s along +axis: this set's share of the snapshot's solid_volume_rate.
};

// One sealed tracked-gas blob that touches liquid and is not held at atmosphere. 56 bytes.
struct SealedGasBlob {
  grid::CellPlaceIndex first_cell_index{.value = grid::kNoIndex};
  double gas_volume = 0;  // m3, > 0, step start.
  double background_pressure = 0;  // Pa absolute, > 0, step start, equalised.
  double heat_ratio = 1.4;  // No unit.
  double pressure_above_atmosphere = 0;  // Pa: the blob's carried value.
  double heat_volume_rate = 0;  // m3/s = ((heat_ratio - 1) / heat_ratio) sum V q / p0.
  // m3/s of solid moving into the blob through pieces that are not liquid connections (inflow positive).
  double boundary_volume_rate = 0;
};

static_assert(sizeof(CellEquation) == 56, "the CPU and the GPU read one layout of CellEquation");
static_assert(sizeof(CellConnection) == 80, "the CPU and the GPU read one layout of CellConnection");
static_assert(sizeof(PressureBlob) == 32, "the CPU and the GPU read one layout of PressureBlob");
static_assert(sizeof(FreeSolidPush) == 56, "the CPU and the GPU read one layout of FreeSolidPush");
static_assert(sizeof(FreeSolidInertia) == 80, "the CPU and the GPU read one layout of FreeSolidInertia");
static_assert(sizeof(MaterialBoundary) == 32, "the CPU and the GPU read one layout of MaterialBoundary");
static_assert(sizeof(BlockingMaterialFace) == 40, "the CPU and the GPU read one layout of BlockingMaterialFace");
static_assert(sizeof(SealedGasBlob) == 56, "the CPU and the GPU read one layout of SealedGasBlob");
static_assert(
    std::is_trivially_copyable_v<CellEquation> && std::is_trivially_copyable_v<CellConnection>
        && std::is_trivially_copyable_v<PressureBlob> && std::is_trivially_copyable_v<FreeSolidPush>
        && std::is_trivially_copyable_v<FreeSolidInertia> && std::is_trivially_copyable_v<MaterialBoundary>
        && std::is_trivially_copyable_v<BlockingMaterialFace> && std::is_trivially_copyable_v<SealedGasBlob>,
    "GPU memory holds these types as plain bytes"
);

}  // namespace fluidity::pressure
