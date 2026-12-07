// The limits of a pressure solve and the report of its stop rule.
//
// Purpose: give every solve that ends in a pressure (the pressure solve, the joint solve of velocity and pressure,
//   gas) one acceptance limit, and one record of how far the pressure found is from satisfying every cell's equation.
//
// Idea: a solve is accepted when the velocity it gives balances every cell's volume: the volume error of each cell,
//   in m3/s, is at most max_volume_error_rate times the volume of liquid the cell holds. The check reads the velocity
//   after pressure and the pressure, never the vectors a solver keeps while it runs, so a solver that drifts from the
//   equations cannot report itself as accepted. FlowImbalanceReport is what that check measured.
//   Example: a cell of 0.001 m3 of liquid with a volume error of 1e-8 m3/s has a rate of 1e-5 1/s, below the limit of
//   2e-5 1/s; the same error in a cell of 0.0001 m3 has 1e-4 1/s and is not accepted.
//
// Words:
//   volume error rate  1/s, the size of a cell's volume error divided by its filled volume
//   equation error     m3/s, the volume errors of all cells taken together (their 2-norm in the report)
// Owns:    SolveSettings, FlowImbalanceReport
// Uses:    CPU-only guard (base/cpu_only.h), CellPlaceIndex, kNoIndex (grid/grid_ids.h)
// Used by: CheckFlowImbalance (pressure/flow_imbalance.h), the pressure solve and the joint solve of viscosity
// Read:    docs/method-paper/fluidity-method.typ <sec-pressure-solve>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include "fluidity/grid/grid_ids.h"

namespace fluidity::pressure {

// The one acceptance limit of a pressure solve. The joint solve of viscosity and gas use it too.
struct SolveSettings {
  int max_iterations = 256;
  // 1/s. The largest |volume error| of a cell per second, over its filled_volume.
  double max_volume_error_rate = 2e-5;
  // No unit. An extra limit on the norm of the equation error, as a fraction of the norm of the right side, when a
  // jump or a surface tension term is present.
  double jump_error_fraction = 1e-3;
  // The CPU reads one small progress record this often.
  int iterations_per_progress_read = 8;
};

// What CheckFlowImbalance measured. Every field comes from the velocity after pressure, never from the solver's own
// vectors.
struct FlowImbalanceReport {
  double max_volume_error_rate = 0;  // 1/s.
  // The cell of the largest rate; the lowest cell place among equal rates. kNoIndex when no cell has an equation.
  grid::CellPlaceIndex worst_cell_index{.value = grid::kNoIndex};
  // m3 this step: the step duration times the signed sum of the volume errors of the cells. Sealed gas blob equations
  // are not counted.
  double net_volume_change = 0;
  // m3 this step: the step duration times the sum of the absolute volume errors of the cells.
  double total_volume_change = 0;
  double equation_error_norm = 0;  // m3/s, the 2-norm of the volume errors of the cells.
  // 1/s. The largest |volume error| of a sealed gas blob's equation over its gas_volume (step 21). 0 until the gas
  // group.
  double max_sealed_gas_volume_error_rate = 0;
};

}  // namespace fluidity::pressure
