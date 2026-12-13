// Test-only: the box of water under a sealed gas pocket, and the heated pocket above still water, that the one-piece
// and the batched scene tests of the pressure module share.
//
// Purpose: give the test of the tube column, the test of the heated pocket and the batched test of the heated pocket
//   one scene builder, so the one-piece run and the run in batches start from the same box, gas and heat.
//
// Idea: the box has solid sides and top and a floor that is solid or open; the water fills a range of heights and the
//   gas is every cell above the water top, one sealed blob. The heated pocket is a box of 0.2 x 0.2 x 0.4 m with
//   water to 0.2 m at rest, over a solid floor, whose gas takes 4.375 W: in one step of 0.03 s the gas alone would gain
//   6.5625 Pa. The pocket is the same at every cell width, so the width only changes how finely it is cut.
//   Example: BuildHeatedPocket().heated_pressure is 0.4 x 546.875 Pa/s x 0.03 s = 6.5625 Pa.
//
// Words:
//   gas box   the closed box of water with a gas pocket above it
//   pocket    the gas of a gas box, every cell above the water top inside the box
// Owns:    GasBoxLayout, GasCells, GasScene, BuildGasScene, GasCoupling, SolveGasStep, kGasHeatRatio, kGasAtmosphere,
//          kHeatedCellWidth, kHeatedCellCount, kFineHeatedCellWidth, kFineHeatedCellCount, kHeatedWaterTopHeight,
//          kHeatedStepDuration, kHeatPowerDensity, HeatedPocket, BuildHeatedPocket, BuildHeatedPocketBlob
// Uses:    CPU-only guard (base/cpu_only.h), EquationScene, SolveOutputs (pressure/testing/pressure_scenes.h,
//          pressure/testing/coupling_scene_steps.h), HeldCellValues (pressure/testing/held_values.h), SealedGasBlob
//          (pressure/pressure_equation_types.h), SolveSettings (pressure/pressure_solve.h), DomainBox
//          (contact/solid_shapes.h)
// Implementation uses: BuildBoxGrid, BuildEquationSceneFromFunctions (pressure/testing/pressure_scenes.h),
//          SolveEquationInputs (pressure/testing/coupling_scene_steps.h)
// Used by: the tests of the pressure module (the library fluidity_pressure_test_support), never the library itself
// Read:    docs/method-paper/fluidity-method.typ <sec-pressure>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <cstdint>
#include <memory>
#include <vector>

#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_solve.h"
#include "fluidity/pressure/testing/coupling_scene_steps.h"
#include "fluidity/pressure/testing/held_values.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {

inline constexpr double kGasHeatRatio = 1.4;  // No unit.
inline constexpr double kGasAtmosphere = 101325.0;  // Pa absolute.

// The box of a scene: its sides and top are solid, its floor is solid or open, the water fills [water_bottom_height,
// water_top_height] and the gas pocket is the rest of the box above the water.
struct GasBoxLayout {
  contact::DomainBox box;  // m: the domain.
  double water_bottom_height = 0;  // m.
  double water_top_height = 0;  // m.
  bool has_floor = false;  // Whether the floor of the box is solid; else open to the air below.
};

// The cell places that the arrays of a scene name, and the arrays themselves: the sealed blob of each gas cell and the
// pressure of the tracked gas that the lagged reference gives.
struct GasCells {
  HeldCellValues<std::uint32_t> blob_of_cell;  // 0 in every gas cell, else kNoBlob.
  HeldCellValues<double> pressure_above_background;  // Pa: 0 in every cell.
  HeldCellValues<double> tracked_pressure;  // Pa above the atmosphere, in every gas cell.
  HeldCellValues<std::uint8_t> holds_tracked_gas;  // 1 in every gas cell.
  std::uint32_t first_cell_place = grid::kNoIndex;  // The lowest cell place of the gas.
  std::vector<std::uint32_t> cell_places;  // Every gas cell, ascending.
  std::vector<std::uint32_t> interface_places;  // The Z face places between the water's top layer and the gas.
};

// A scene with its gas.
struct GasScene {
  GasBoxLayout layout;
  std::unique_ptr<EquationScene> scene;
  std::unique_ptr<GasCells> gas;
};

// Builds the scene of `layout` on a grid of `cell_count` cells of `cell_width` m from the origin, and the arrays of its
// gas: every cell above the water top and inside the box is a gas cell of the one blob. With `max_loaded_blocks` above
// 0 the buffers are in the batched layout and cut for the grid (CouplingRoom::max_loaded_blocks). The box walls must
// lie on lattice planes. Null when a builder failed.
std::unique_ptr<GasScene> BuildGasScene(
    const GasBoxLayout& layout,
    double cell_width,
    grid::CellCoord cell_count,
    std::uint32_t max_loaded_blocks = 0
);

// How the gas enters one solve.
enum class GasCoupling : std::uint8_t {
  kSealedBlob,  // The gas is one more unknown of the solve.
  kGivenPressure,  // The gas pressure is the pressure of tracked gas, as given by the caller.
};

// Builds the equations of `gas_scene` and solves them with `settings` into `outputs`. `blob` is the sealed blob of
// kSealedBlob. The step lasts `step_duration` seconds. Returns the face places that were connections, empty when a
// stage failed.
std::vector<std::uint32_t> SolveGasStep(
    GasScene& gas_scene,
    GasCoupling coupling,
    const SealedGasBlob& blob,
    double step_duration,
    const SolveSettings& settings,
    SolveOutputs& outputs
);

inline constexpr double kHeatedCellWidth = 0.05;  // m: the coarse cut of the heated pocket.
inline constexpr grid::CellCoord kHeatedCellCount{.x = 4, .y = 4, .z = 8};
inline constexpr double kFineHeatedCellWidth = 0.0125;  // m: the fine cut, 16 x 16 x 32 cells, 8 layers of 16 blocks.
inline constexpr grid::CellCoord kFineHeatedCellCount{.x = 16, .y = 16, .z = 32};
inline constexpr double kHeatedWaterTopHeight = 0.2;  // m.
inline constexpr double kHeatedStepDuration = 0.03;  // s: ten times the step that a lagged scheme allows, 3.0e-3 s.
inline constexpr double kHeatPowerDensity = 35000.0;  // W/m3, in one coarse cell of the gas.

// The numbers of the heated pocket, from its setup.
struct HeatedPocket {
  GasBoxLayout layout;  // The box of 0.2 x 0.2 x 0.4 m over a solid floor, water to 0.2 m.
  double gas_volume = 0;  // m3: 0.008.
  double heat_volume_rate = 0;  // m3/s: ((heat_ratio - 1) / heat_ratio) Q / p0.
  double heated_pressure = 0;  // Pa: the rise of the gas in one step, (heat_ratio - 1) Q / V dt = 6.5625.
};

// The heated pocket: heat power Q = 35000 W/m3 x (0.05 m)^3 = 4.375 W reaches the gas, whatever the cell width of the
// cut that solves it, so the pocket and its rise are the same for the coarse and the fine cut.
HeatedPocket BuildHeatedPocket();

// The sealed blob of the heated pocket over the gas cells `gas`: its volume, the atmosphere as background and the heat
// volume rate of `pocket`, no carried pressure and no boundary rate.
SealedGasBlob BuildHeatedPocketBlob(const HeatedPocket& pocket, const GasCells& gas);

}  // namespace fluidity::pressure
