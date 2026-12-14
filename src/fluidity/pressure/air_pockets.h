// The bodies of air that liquid has closed in, their classes, and what became of their gas since the last step.
//
// Purpose: find every connected body of air cells (an air pocket), say whether it reaches the atmosphere, an unknown
//   frontier or neither, give each enclosed pocket that is big enough a pressure of its own, and carry the gas of
//   last step's pockets over to this step's pockets.
//
// Idea: air above the liquid is at atmosphere pressure. A bubble that the liquid has closed in is not: the liquid
//   presses it, and its pressure follows from its volume (pressure/air_pocket_math.h). Two air cells belong to one
//   pocket when they share a face piece with some air in its open part. A pocket is vented when any such opening leads
//   to the atmosphere (the open top of the domain, or an edge of the grid marked as open to the sky). It has an unknown
//   frontier when an opening leads out of the grid through an edge that is not marked: the grid keeps no cell there,
//   so nobody knows where the opening goes. Otherwise it is enclosed.
//   A pocket that carries gas keeps a blob_id from step to step. When a bubble splits, its gas is shared out in
//   proportion to the volume each part took over from it, and the larger part keeps the blob_id. The gas that left
//   through a vent, went into a pocket too small to carry a pressure, or found no pocket is added up in a BlobHistory.
//   Gas that now touches an unknown frontier cannot be followed: that is an error.
//   Example: a tracked pocket of 150 cells of air splits into a part of 75 cells and a part of 50 cells, all inside
//   it. With min_radius_in_cells = 2 (the default) both parts are resolved. The gas amount G is shared in proportion to
//   the overlaps: 0.6 G goes to the part of 75 cells, which keeps the blob_id, and 0.4 G to the part of 50 cells, which
//   gets a new blob_id. At atmosphere pressure the shares fill 90 and 60 cell volumes, 1.2 times the 75 and 50 cell
//   volumes of air that each part holds, so each part has the pressure 101325 x 1.2^1.4 Pa. A part of 5 cells would
//   have an equivalent radius of 1.06 cell widths, below 2, so it would not be resolved: it would get no blob_id and
//   its share would be added to BlobHistory::too_small.
//
// Words:
//   air cell          an active cell with air_volume above 0, whatever holds its centre, that holds no tracked gas: a
//                     liquid surface cell with air in it is an air cell
//   opening           a face piece with air_open_area above 0 beside an air cell; it joins two air cells or leads out
//   air pocket        a body of air cells joined by openings; its air_volume is the sum of air_volume over its cells
//   vented            a pocket with an opening to the atmosphere (kVented)
//   enclosed          a pocket whose openings all lead to air cells of the same pocket or to tracked gas (kEnclosed)
//   unknown frontier  an opening out of the grid through an edge that is not marked as open to the sky
//   resolved          a pocket whose equivalent radius is at least min_radius_in_cells widths of its widest cell
//   tracked gas       gas that the gas module follows; its cells belong to no air pocket
// Owns:    AirPocketClass, AirPocket, AirPocketSettings, BlobHistory, kNoAirPocket, AirPockets, AirPocketArrays,
//          AirPocketInputs, FindAirPockets
// Uses:    CPU-only guard (base/cpu_only.h), StaggeredGrid, CellBlockRange, CellPlaceIndex, CellValues, FaceValues
//          (grid/staggered_grid.h, grid/grid_ids.h, grid/grid_values.h), GeometrySnapshot
//          (pressure/geometry_snapshot.h), PressureBuffers (pressure/pressure_buffers.h), PressureFailure
//          (pressure/pressure_error.h)
// Implementation uses: SolveBatches, LoadSolveBatch, WriteBatchValues, ReadBatchValues, ResetFinalLabels,
//          JoinLabelsAcrossBatches (pressure/solve_batches.h) for the labels in the batched layout, the steps of
//          pressure/air_pockets_steps.h (which run ApplySmallestLabel, ApplyPointerJump
//          (pressure/label_propagation.h), ComputeAirPocketPressure, ComputeGasAmount, ComputeEquivalentRadius and
//          ComputeAirPocketStepLimit (pressure/air_pocket_math.h)), its GPU half (pressure/air_pockets_gpu.h),
//          BuildStableOrder, ComputeExclusivePrefixSum (base/stable_order.h), ToPressureArrays
//          (pressure/pressure_buffers_access.h), ApplyAirPocketIndexes (pressure/air_pockets_internal.h)
// Used by: the step's pressure stage, the pressure equations (the pressure of an air end) and the cell size rule
// Read:    docs/method-paper/fluidity-method.typ <sec-air-pockets>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <cstdint>
#include <expected>
#include <span>

#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/pressure/geometry_snapshot.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_error.h"

namespace fluidity::pressure {

// Where the openings of an air pocket lead. A pocket with openings of several kinds has the first of these that
// applies, in the order kVented, kUnknownFrontier, kEnclosed.
enum class AirPocketClass : std::uint8_t {
  kEnclosed,  // Closed in by liquid, solid and tracked gas only. Textbook: a trapped bubble.
  kVented,  // An opening leads to the atmosphere.
  kUnknownFrontier,  // An opening leads out of the grid where nobody says what lies beyond.
};

// One air pocket of one step.
struct AirPocket {
  std::uint64_t blob_id = 0;  // Stable across steps. 0 while the pocket carries no tracked gas.
  grid::CellPlaceIndex first_cell_index{.value = grid::kNoIndex};  // The smallest cell place of the pocket.
  AirPocketClass pocket_class = AirPocketClass::kUnknownFrontier;
  double air_volume = 0;  // m3 now: the sum of air_volume over its cells, as a per-group total.
  double rest_volume = 0;  // m3 the gas fills at rest_pressure. 0 when not tracked.
  double rest_pressure = 0;  // Pa, absolute. 0 when not tracked; the atmosphere pressure when tracked.
  double pressure = 0;  // Pa, absolute, now. The atmosphere pressure unless enclosed and resolved.
  double pressure_above_atmosphere = 0;  // Pa. What the equations use, before surface tension.
  bool is_resolved = false;  // Equivalent radius is at least min_radius_in_cells cell widths.
};

// What FindAirPockets needs to know about the gas.
struct AirPocketSettings {
  double atmosphere_pressure = 101325;  // Pa, absolute, finite and above 0.
  double heat_ratio = 1.4;  // No unit, finite and above 0. Textbook: polytropic exponent, air.
  double min_radius_in_cells = 2;  // Finite, 0 or more. Below this a pocket is not given a pressure of its own.
};

// What became of last step's tracked gas, as gas amounts in m3 * Pa^(1/heat_ratio) (ComputeGasAmount), and the next
// blob_id to hand out. The three amounts are those of one step, not running totals.
struct BlobHistory {
  double vented = 0;  // Gas that went into a pocket with an opening to the atmosphere.
  double too_small = 0;  // Gas that went into a pocket that is not resolved.
  double unmatched = 0;  // Gas of a pocket that no pocket of this step overlaps.
  std::uint64_t next_blob_id = 1;  // 1 or more; larger than every blob_id given so far.
};

// The pocket_of_cell value of a cell that is in no air pocket.
inline constexpr std::uint32_t kNoAirPocket = 0xFFFFFFFFU;

// The result of one FindAirPockets call, as views of the step's arrays: the try copy, or the committed copy after the
// commit. Valid while those arrays are not rewritten.
struct AirPockets {
  std::span<const AirPocket> pockets;  // Ordered by first_cell_index.
  const grid::CellValues<std::uint32_t>* pocket_of_cell = nullptr;  // Index into pockets, or kNoAirPocket.
  BlobHistory history;
  double step_limit = 0;  // s, smallest over enclosed resolved pockets; +infinity if none.
};

// The step's try copies, the only arrays FindAirPockets writes besides the pressure buffers.
struct AirPocketArrays {
  grid::CellValues<std::uint32_t>* pocket_of_cell = nullptr;  // Bound to this try's grid version.
  std::span<AirPocket> pocket_storage;  // CPU, max_air_pockets long. The first pockets.size() are used.
};

// What FindAirPockets reads.
struct AirPocketInputs {
  const grid::StaggeredGrid* grid = nullptr;
  // The range of blocks. It must be the whole grid: a pocket crosses block borders, so a part of the grid cannot be
  // labelled alone.
  grid::CellBlockRange blocks{};
  GeometrySnapshot geometry;  // Its validity mark is checked.
  // Last committed pockets, or null on the first step. Its pocket_of_cell is bound to this grid version: the step
  // remaps it when the grid changed, as it remaps holds_tracked_gas.
  const AirPockets* committed = nullptr;
  // 1 for a grid-edge face piece whose opening leads to the atmosphere, 0 for one whose opening leads to an unknown
  // frontier. Read only where a face piece of kind kGridEdgeLow or kGridEdgeHigh has air. The open top of the domain
  // is marked here too, so this function tests no side of the domain itself. From the solids.
  const grid::FaceValues<std::uint8_t>* grid_edge_is_open_to_sky = nullptr;
  // 1 for a cell that holds the gas module's tracked gas (committed, remapped to this grid). Such a cell belongs to no
  // air pocket. Null: the scene has no gas.
  const grid::CellValues<std::uint8_t>* holds_tracked_gas = nullptr;
  AirPocketSettings settings;
  double lightest_density = 0;  // kg/m3, finite and not negative; above 0 when a pocket is enclosed and resolved.
};

// Finds the air pockets of one try, their classes, volumes and pressures, and the history of last step's tracked gas.
//
// Method: steps 9 to 12 of the design.
//   1 Joins: an air cell is an active cell whose air_volume is above 0 (or not finite, which step 3 then reports),
//     whatever its CellContent, that holds no tracked gas: the air in a liquid surface cell joins the pocket its open
//     air pieces reach, so a thin channel of air under half a cell wide joins the pockets at its ends, and the pocket
//     volume moves by the cell's air, not by a whole cell, when the cell's centre crosses the surface. Two air cells
//     are joined when a face piece of kind kBetweenCells between them has air_open_area above 0. Labels start as each
//     air cell's own cell place and are lowered by ApplySmallestLabel over the joined pairs and ApplyPointerJump, pass
//     after pass, until a pass changes nothing: each pocket's label is its smallest cell place, whatever the order of
//     the passes. On the GPU one thread runs each face piece and each cell of a pass, and a device flag that any thread
//     sets when it lowers a label says whether the pass changed anything; the CPU reads it after each pass.
//   2 Classes: a face piece of kind kGridEdgeLow or kGridEdgeHigh whose one cell is an air cell and whose
//     air_open_area is above 0 is an opening out of the grid: to the atmosphere when grid_edge_is_open_to_sky is 1 at
//     the piece, else to an unknown frontier. A pocket is kVented if it has one of the first, else kUnknownFrontier if
//     it has one of the second, else kEnclosed. An opening between an air cell and any other cell (liquid, solid,
//     tracked gas) changes no class.
//   3 Volumes: air_volume of a pocket is a per-group total: for each cell block the pocket's cells in ascending cell
//     place, one running sum, then math::TreeSum over the block partials in ascending block. Both processors list the
//     cells by pocket with a stable order (BuildStableOrder) and add each pocket's runs in that order.
//     A pocket is resolved when air_volume is above 0 and cbrt(3 air_volume / (4 pi)) is at least
//     min_radius_in_cells times the width of the widest cell in the pocket.
//   4 History: the overlap of an old pocket and a new one is the sum, over the cells they share (a cell in an old
//     pocket and in a new pocket), of the new air_volume of the cell, in ascending cell place. An old pocket with a
//     blob_id is tracked: its gas amount ComputeGasAmount(rest_volume, rest_pressure, heat_ratio) is shared out among
//     the new pockets it overlaps in proportion to the overlaps. A share that reaches a vented pocket is added to
//     history.vented, one that reaches a pocket that is not resolved to history.too_small, and the gas of an old
//     pocket that overlaps no new pocket to history.unmatched. A share that reaches an enclosed
//     resolved pocket is added to its gas, stored at atmosphere_pressure: rest_pressure = atmosphere_pressure and
//     rest_volume = the sum of the shares / atmosphere_pressure^(1 / heat_ratio). The shares of one pocket add in
//     ascending old pocket, then ascending new pocket. Both processors list the overlaps with a stable order on the key
//     (old pocket << 32) | new pocket and sum each entry's cells in ascending place; the gas is shared out in one
//     sequence (on the GPU in one thread). Each tracked old pocket nominates the enclosed resolved pocket
//     with its largest overlap (the lowest pocket on a tie); a new pocket takes the blob_id of the nominating old
//     pocket with the largest overlap with it, the lower old blob_id on a tie. A new enclosed resolved pocket that got
//     no blob_id takes history.next_blob_id, and the counter goes up by one, in ascending first_cell_index. One
//     that got no gas starts at the atmosphere: rest_volume = air_volume, rest_pressure = atmosphere_pressure.
//   5 Pressure: an enclosed resolved pocket has pressure = ComputeAirPocketPressure(rest_volume, rest_pressure,
//     air_volume, heat_ratio) and pressure_above_atmosphere = pressure - atmosphere_pressure; every other pocket has
//     the atmosphere pressure, 0 above it, blob_id 0, rest_volume 0 and rest_pressure 0. step_limit is the smallest
//     ComputeAirPocketStepLimit over the enclosed resolved pockets of their equivalent radius, lightest_density and
//     pressure, +infinity when there is none.
// Batched layout: when `buffers` were built with BufferSizes::max_loaded_blocks above 0 (FindSolveBatches is not
//   null), the labels (the label step, the first of the list above) are found batch by batch, in three sweeps over the
//   batches of the buffers, each loading every batch once in order (LoadSolveBatch, no cancel flag: this call has
//   none). Sweep 1: each batch labels the air cells inside its loaded piece, the range and its border, with the
//   smallest whole cell place a cell reaches through the openings between cells of the piece, and writes the labels of
//   its range to the whole label array. Sweep 2: each batch labels its piece again and, for every air cell of a border
//   block, joins the label this batch gave it with the label that its own batch gave it (the whole array holds it since
//   sweep 1); JoinLabelsAcrossBatches accumulates the joins, reset once. Every join is kept, whatever the size levels
//   of the blocks of the two labels. Sweep 3: each batch replaces the labels of its range by their final labels. The
//   labels are then the ones the passes over the whole grid give, so classes, volumes, history and pressures (every
//   step of the list above after the labels) run on them over the whole grid, on the whole working arrays, which are in
//   CPU memory in this layout: a volume is still the per-group total of per-block partials added by one tree sum, so no
//   sum depends on the cut. The result is the one-piece result by bytes, for any cut. The pocket of each cell is first
//   written to the buffers' final labels array, and pocket_of_cell and the pocket storage are written once, after the
//   pressures have succeeded: a failure of any step leaves both as they were. The failure of a sweep is the smallest
//   failure key over the sweep (the failing face piece of the smallest place), which is the failure of the one-piece
//   passes. The batches must be cut for the grid of the call (ApplySolveBatches, which the step does): batches never
//   cut are kWrongStageOrder, batches cut for another grid version are kWrongGridVersion. In the batched layout on a
//   GPU run: kRunOnCallFailed; the GPU form streams and comes in a later module. Only the CPU path uses the loaded
//   piece here. A GPU batched form must run the classes, volumes, history and pressures per batch (volumes as per-group
//   partials with one tree sum per group) and stage the read of the owner label in sweep 2, since air_pocket_keys,
//   air_pocket_order, blob_labels and final_labels are not on the GPU. One piece (max_loaded_blocks 0): nothing of this
//   applies.
// Units: m3, Pa (absolute unless named above atmosphere), s, kg/m3; gas amounts in m3 * Pa^(1/heat_ratio).
// Order: pockets by first_cell_index; each cell's pocket_of_cell is its index in that order, kNoAirPocket for a cell
//   that is not an air cell (no air in it, tracked gas, or a place that holds no active cell).
// Example: a box of 8 x 8 x 8 cells of 0.05 m, liquid everywhere except the cube of 3 x 3 x 3 cells of air at cells
//   2..4: one pocket of air_volume 27 x 0.05^3 m3, class kEnclosed, first_cell_index the place of cell (2, 2, 2); its
//   radius is 0.093 m, below 2 cell widths of 0.1 m, so it is not resolved and sits at the atmosphere pressure.
// Requires: `inputs.grid`, `buffers`, the geometry's arrays, grid_edge_is_open_to_sky, holds_tracked_gas, the
//   committed pocket_of_cell and outputs.pocket_of_cell are on one processor, the grid's, bound to the grid's version
//   and block count and not changed during the call; `buffers` was built for at least as many blocks as the grid has
//   and with max_air_pockets at least outputs.pocket_storage.size(). The pocket storage and the committed pockets are
//   CPU memory whatever the processor. The committed pockets hold distinct blob_ids, each below next_blob_id (two
//   pockets with one id could each nominate a new pocket, and two pockets would carry one id), and the committed
//   pocket_of_cell is another array than outputs.pocket_of_cell (step 8 overwrites it before step 11 reads the old
//   pockets, and no failure says so). The result's views live in `outputs` and `buffers`.
// Checks, in this order: the pointers, settings and step duration; the range; the geometry's validity mark; the grid
//   version and block count of every array and of the buffers; the sizes of the buffers' arrays and of the committed
//   history; the processors. All of them run before the first write. On the GPU the call allocates only the one-entry
//   state of its GPU half, and frees it before it returns.
// Fails: kBadInput          a null pointer; atmosphere_pressure or heat_ratio not finite and above 0;
//                           min_radius_in_cells not finite or negative; a geometry step duration that is not finite
//                           and above 0; a range that is not the whole grid; a committed pocket_of_cell value at or
//                           above committed->pockets.size(); a committed pocket with a blob_id not below
//                           history.next_blob_id, or tracked with a rest_volume or rest_pressure that is not finite
//                           and above 0; a committed next_blob_id of 0 or too large to hand out one id to every
//                           pocket of the storage; lightest_density not finite, negative, or 0 with an enclosed
//                           resolved pocket; arrays or buffers too small for the grid; more pockets than
//                           pocket_storage holds (magnitude: the pocket count, limit: the storage size); a face piece
//                           of kind kOutsidePiece (the grid is a grid piece)
//        kWrongGridVersion  an array is bound to another grid version or block count, or the grid has more blocks
//                           than the buffers were built for; or the batches of batched buffers were cut for another
//                           grid version
//        kWrongStageOrder   the geometry's step_try is 0, or the mark kept beside its arrays is another try's; or the
//                           batches of batched buffers were never cut (ApplySolveBatches)
//        kAirPocketFateUnknown  last step's tracked gas now reaches a pocket of class kUnknownFrontier; cell_index is
//                           the first cell of that pocket, magnitude the overlap volume in m3
//        kStepTooLongForAirPocket  geometry.step_duration is above step_limit; cell_index is the first cell of the
//                           pocket with the smallest limit, magnitude the step duration, limit the step limit
//        kNotFinite         a pocket's air_volume, a tracked pocket's gas amount, or the total of its overlaps is not
//                           finite, or an enclosed resolved pocket's pressure is not finite and above 0; cell_index is
//                           the first cell of the pocket
//        kRunOnCallFailed   the grid, the buffers and the arrays are not on one processor, that processor cannot run
//                           (CheckCallIsOnOneProcessor), or a GPU call failed; or the buffers are in the batched layout
//                           and the run is on the GPU (the GPU form streams and comes in a later module)
//        kOutOfMemory       the GPU half could not allocate its state; magnitude is the bytes asked
//        kInternalFault     a state no input produces: a label that is no smallest cell place, a face piece whose cell
//                           the tables do not give, labels still changing after more passes than the grid has cells,
//                           missing order buffers, or a stable order that a size check turns down
//        A check that fails changes nothing. Once the passes start, a failure leaves pocket_of_cell, the pocket storage
//        and the buffers' working arrays with unspecified values: they are the step's try copies, which the step
//        discards. In the batched layout pocket_of_cell and the pocket storage keep their bytes on every failure. No
//        result is returned on failure.
// Read: docs/method-paper/fluidity-method.typ <sec-air-pockets>
std::expected<AirPockets, PressureFailure>
FindAirPockets(const AirPocketInputs& inputs, AirPocketArrays outputs, PressureBuffers& buffers);

}  // namespace fluidity::pressure
