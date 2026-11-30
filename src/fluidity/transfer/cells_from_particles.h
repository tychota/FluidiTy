// The sums that the particles give each cell, for one material set.
//
// Purpose: declare the arrays that hold, for each cell, the mass and the volumes of the particles inside it.
//
// Idea: the pressure and the viscosity solves ask each cell for its mixture density and its sensed volume ratio. Both
//   come from sums over the particles of the set that lie in the cell: their mass, their rest volume, their current
//   volume, and their volume by ingredient. A cell with no particle of the set holds zero. One record exists per
//   material set, valid for one step try.
//
// Words:
//   ingredient  one of the substances a material is mixed from; a scene numbers all of them
// Owns:    CellsFromParticles
// Uses:    CPU-only guard (base/cpu_only.h), CellValues, GridVersion (grid/grid_values.h, grid/grid_ids.h), Buffer
//          (base/buffer.h), MaterialSetKey (transfer/material_set.h)
// Used by: ComputeCellsFromParticles, the pressure solve and the viscosity solve
// Read:    docs/method-paper/fluidity-method.typ <sec-transfer>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <cstdint>

#include "fluidity/base/buffer.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/transfer/material_set.h"

namespace fluidity::transfer {

// Arrays per cell for one material set, valid for one step try. Built by BuildCellsFromParticles
// (transfer/transfer_arrays.h) with unspecified contents and step_try 0.
struct CellsFromParticles {
  grid::CellValues<double> mass;  // kg. Counted materials and their ingredients together.
  grid::CellValues<double> rest_volume;  // m3.
  grid::CellValues<double> current_volume;  // m3. Sum of volume_ratio * rest_volume.
  std::uint32_t ingredient_count = 0;  // Ingredients of the whole scene.
  // m3. Index: cell place index * ingredient_count + scene ingredient index. Zero for ingredients of materials outside
  // the set.
  Buffer<double> ingredient_volume;
  MaterialSetKey material_set{};
  grid::GridVersion grid_version{.value = 0};
  std::uint64_t step_try = 0;  // Which try of which step wrote this. Zero means not valid.
};

}  // namespace fluidity::transfer
