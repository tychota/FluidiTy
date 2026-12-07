// Test-only: liquid scenes on any grid for the tests of the pressure ladder.
//
// Purpose: give the tests of the ladder equations of liquid on a grid of any cells (several size levels, negative
//   coordinates) without a particle cloud: a rule says which cells hold liquid, and every piece between two cells that
//   are not solid is open.
//
// Idea: every cell of the grid either holds liquid, by the rule applied to the cell and its centre, or holds air. Each
//   face piece between two cells with liquid in at least one is open over the face of the smaller cell; the pressure
//   distance is the distance between the two centres between two liquid cells and half the liquid cell's width to an
//   air cell. The pieces at the grid's edge stay closed. A test changes the arrays of the scene before it builds the
//   equations (for example to close a piece).
//   Example: a box of 8 x 8 x 8 cells of 0.1 m with the rule "liquid where x is below 0.4 m" holds 256 liquid cells in
//   one blob that touches air across the plane x = 0.4 m.
//
// Words:
//   rule   a function of a cell and its centre that says whether the cell holds liquid
// Owns:    kLadderStepDuration, kLadderStepTry, LiquidRule, LadderScene, BuildLadderBufferSizes, BuildLadderScene
// Uses:    CPU-only guard (base/cpu_only.h), StaggeredGrid (grid/staggered_grid.h), SnapshotArrays,
//          EquationSceneArrays, PressureBuffersHeld (pressure/testing/pressure_scenes.h)
// Used by: the tests of the pressure ladder
// Read:    docs/method-paper/fluidity-method.typ <sec-pressure-solve>

#pragma once

#include "fluidity/base/cpu_only.h"

#include <cstdint>
#include <functional>
#include <memory>

#include "fluidity/base/vec3.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {

inline constexpr double kLadderStepDuration = 1e-3;  // s.
inline constexpr std::uint64_t kLadderStepTry = 7;

// Says whether a cell holds liquid, given the cell and its centre (m, world).
using LiquidRule = std::function<bool(grid::CellId cell, Vec3 centre)>;

// The arrays of one liquid scene: the snapshot of its cells and pieces, the input arrays and the buffers. Move-only.
struct LadderScene {
  const grid::StaggeredGrid* grid = nullptr;  // The grid the scene was built on; it outlives the scene.
  SnapshotArrays snapshot;
  EquationSceneArrays arrays;
  PressureBuffersHeld held;

  // The inputs of BuildPressureEquations over the whole grid.
  [[nodiscard]] EquationInputs inputs() const {
    return arrays.inputs(*grid, snapshot.snapshot());
  }
};

// The buffer sizes for `block_count` cell blocks, with 8 air pockets, 3 free solids and `max_direct_solve_values`
// doubles of direct-solve room (0: the default of 32 per cell place).
BufferSizes BuildLadderBufferSizes(std::uint32_t block_count, std::uint32_t max_direct_solve_values);

// Builds the scene of `rule` on `staggered_grid`: a cell holds liquid (filled volume of its whole cell) or air, and the
// pieces are open as the header says. Null when a builder failed.
//
// Units: m, world, for the centres given to the rule.
// Requires: `staggered_grid` is on the CPU; `sizes` is built for at least its blocks.
std::unique_ptr<LadderScene>
BuildLadderScene(const grid::StaggeredGrid& staggered_grid, const BufferSizes& sizes, const LiquidRule& is_liquid);

}  // namespace fluidity::pressure
