// The box scenes of the pressure equations: a box of cells of 0.1 m written by hand, for the tests of the blobs, and
// the bodies of liquid the tests of the GPU half share with them.
//
// Purpose: give the unit tests of the blobs and the replay and GPU tests of BuildPressureEquations one set of scenes,
// so
//   the three read the same boxes.
//
// Idea: every cell of a BoxScene starts solid and every face piece closed; a test makes the liquid and the air it needs
//   and OpenPieces opens each face piece between two cells that are not solid. The scenes are built on the CPU.
//   Example: BuildFullBox is the box of 4 x 4 x 4 cells of liquid with closed sides: one sealed blob of 0.064 m3.
//
// Owns:    SealedGasColumn, BuildSealedGasColumn, kBoxCellWidth, kBoxPieceArea, kBoxCellVolume, kBoxStepDuration,
// BuildSizesForBlocks, BoxScene, BuildBoxScene,
//          BuildFullBox, ThreeBodies, BuildThreeBodies, BuildBoxWithTwoFreeSolids, FindLowestPlace, PocketScene,
//          BuildPocketScene
// Uses:    TestGrid (grid/testing/grid_support.h), SnapshotArrays, EquationSceneArrays, PressureBuffersHeld
//          (pressure/testing/pressure_scenes.h)
// Used by: the tests of the pressure equations
// Read:    docs/method-paper/fluidity-method.typ <sec-pressure>

#pragma once

#include "fluidity/base/cpu_only.h"

#include <cstdint>
#include <memory>
#include <span>
#include <utility>
#include <vector>

#include "fluidity/base/run_memory.h"
#include "fluidity/base/run_on.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/pressure/air_pockets.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/testing/held_values.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {

inline constexpr double kBoxCellWidth = 0.1;  // m, the cells of the box scenes.
inline constexpr double kBoxPieceArea = kBoxCellWidth * kBoxCellWidth;  // m2.
inline constexpr double kBoxCellVolume = kBoxCellWidth * kBoxCellWidth * kBoxCellWidth;  // m3.
inline constexpr double kBoxStepDuration = 1e-3;  // s.

// The buffer sizes for `block_count` cell blocks, with 8 air pockets and 3 free solids.
BufferSizes BuildSizesForBlocks(std::uint32_t block_count);

// A box of cells of 0.1 m written by hand: every cell starts solid and every face piece closed. A test makes the
// liquid and the air it needs, then OpenPieces opens each face piece between two cells that are not solid.
struct BoxScene {
  explicit BoxScene(grid::TestGrid moved_test_grid) : test_grid(std::move(moved_test_grid)) {
  }

  grid::TestGrid test_grid;
  SnapshotArrays snapshot;
  EquationSceneArrays arrays;
  PressureBuffersHeld held;
  std::uint32_t block_count = 0;
  double cell_width = kBoxCellWidth;  // m. Set by BuildBoxScene; the cells, their volumes and their pieces follow it.

  [[nodiscard]] double CellVolume() const {
    return cell_width * cell_width * cell_width;
  }
  [[nodiscard]] double PieceArea() const {
    return cell_width * cell_width;
  }
  [[nodiscard]] EquationInputs inputs() const {
    return arrays.inputs(test_grid.grid, snapshot.snapshot());
  }
  [[nodiscard]] grid::GridTables tables() const {
    return test_grid.grid.tables(RunOn::kCpu);
  }
  [[nodiscard]] std::uint32_t PlaceOf(grid::CellCoord coord) const {
    return grid::FindCellPlace(tables(), grid::ToCellId(grid::SizeLevel{0}, coord)).value;
  }
  [[nodiscard]] CellGeometry& CellAt(grid::CellCoord coord) const {
    return snapshot.stored->cells.data()[PlaceOf(coord)];
  }
  [[nodiscard]] CellGeometry& CellAtPlace(std::uint32_t place) const {
    return snapshot.stored->cells.data()[place];
  }
  // The face piece between two neighbouring cells, the first the low one; kNoIndex when they are not neighbours.
  // clang-tidy: the two cells are a low and a high cell, in that order.
  // NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
  [[nodiscard]] grid::FacePlaceIndex FindFaceBetween(grid::CellCoord low_cell, grid::CellCoord high_cell) const {
    const grid::GridTables grid_tables = tables();
    const std::uint32_t low_place = PlaceOf(low_cell);
    const std::uint32_t high_place = PlaceOf(high_cell);
    for (std::uint32_t place = 0; place < block_count * grid::kFacePlacesPerBlock; ++place) {
      const grid::FacePlaceIndex face{place};
      if (grid_tables.face_piece_kinds[place] == grid::FacePieceKind::kBetweenCells
          && grid::FindCellLow(grid_tables, face).value == low_place
          && grid::FindCellHigh(grid_tables, face).value == high_place) {
        return face;
      }
    }
    return grid::FacePlaceIndex{grid::kNoIndex};
  }
  [[nodiscard]] std::uint32_t CellPlaceCount() const {
    return block_count * 64;
  }
  void MakeLiquid(grid::CellCoord coord) const {
    CellAt(coord) = {
        .filled_volume = CellVolume(),
        .open_volume = CellVolume(),
        .content = CellContent::kLiquid,
    };
  }
  void MakeAir(grid::CellCoord coord) const {
    CellAt(coord) = {.air_volume = CellVolume(), .open_volume = CellVolume(), .content = CellContent::kAir};
  }
  void MakeAllLiquid() const {
    for (std::uint32_t place = 0; place < CellPlaceCount(); ++place) {
      CellAtPlace(place) = {
          .filled_volume = CellVolume(),
          .open_volume = CellVolume(),
          .content = CellContent::kLiquid,
      };
    }
  }

  // Opens, all over, each face piece between two cells of which none is solid and one holds liquid: the area of a face
  // of the cell, and a pressure distance of one cell width between two liquids, half of it to air.
  void OpenPieces() const {
    const grid::GridTables grid_tables = tables();
    for (std::uint32_t place = 0; place < block_count * grid::kFacePlacesPerBlock; ++place) {
      const grid::FacePlaceIndex face{place};
      if (grid_tables.face_piece_kinds[place] != grid::FacePieceKind::kBetweenCells) {
        continue;
      }
      const CellContent low = CellAtPlace(grid::FindCellLow(grid_tables, face).value).content;
      const CellContent high = CellAtPlace(grid::FindCellHigh(grid_tables, face).value).content;
      const bool is_low_liquid = low == CellContent::kLiquid;
      const bool is_high_liquid = high == CellContent::kLiquid;
      const bool is_low_air = low == CellContent::kAir;
      const bool is_high_air = high == CellContent::kAir;
      if (is_low_liquid && is_high_liquid) {
        snapshot.stored->face_pieces.data()[place] = {.open_area = PieceArea(), .pressure_distance = cell_width};
      } else if ((is_low_liquid && is_high_air) || (is_low_air && is_high_liquid)) {
        snapshot.stored->face_pieces.data()[place] = {
            .open_area = PieceArea(),
            .pressure_distance = cell_width / 2,
        };
      }
    }
  }

  // Sets the solid volume rate (m3/s along +axis) of every piece at the grid's low edge on axis x.
  void DriveLowSideOfX(double solid_volume_rate) const {
    const grid::GridTables grid_tables = tables();
    for (std::uint32_t place = 0; place < block_count * grid::kFacePlacesPerBlock; ++place) {
      const grid::FacePlaceIndex face{place};
      if (grid_tables.face_piece_kinds[place] == grid::FacePieceKind::kGridEdgeLow && grid::ToAxis(face) == Axis::kX) {
        snapshot.stored->face_pieces.data()[place].solid_volume_rate = solid_volume_rate;
      }
    }
  }

  // The index among the equations of the cell at `place`: the count of cells that hold liquid below it.
  [[nodiscard]] std::uint32_t EquationIndexOf(std::uint32_t place) const {
    std::uint32_t index = 0;
    for (std::uint32_t before = 0; before < place; ++before) {
      index += CellAtPlace(before).content == CellContent::kLiquid ? 1U : 0U;
    }
    return index;
  }
};

// What BuildBoxScene gives the scene besides its grid and arrays.
enum class BoxBuffers : std::uint8_t {
  kBuild,  // The pressure buffers of the scene's blocks on the CPU (`held`).
  kLeaveOut,  // No buffers: `held` stays empty. For a box too big for them, whose arrays only a GPU mirror reads.
};

// Builds the box scene of `cell_count` cells of `cell_width` m (0.1 m unless given), every cell solid, every piece
// closed. The buffers hold `max_blocking_material_faces` blocking-material faces and `max_sealed_gas_blobs` sealed gas
// blobs (BufferSizes of the same names; 0 holds none). Null when a builder failed.
// clang-tidy: the two counts of blocking-material faces and sealed gas blobs, in that order.
// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
std::unique_ptr<BoxScene> BuildBoxScene(
    grid::CellCoord cell_count,
    BoxBuffers buffers = BoxBuffers::kBuild,
    std::uint32_t max_blocking_material_faces = 0,
    std::uint32_t max_sealed_gas_blobs = 0,
    double cell_width = kBoxCellWidth
);

// The column of the sealed gas tests: 2 x 2 x 6 cells of 0.05 m, liquid in the layers z = 0 to 4 (20 cells), the four
// air cells of the layer z = 5 as the whole of sealed gas blob 0 (gas_volume 5e-4 m3, 101325 Pa, ratio 1.4, carried 15
// Pa, heat 1e-7 m3/s, boundary 2e-7 m3/s, 12 Pa above the background in each air cell), every side closed. The surface
// curvature of the liquid is 1.5 1/m and sigma 0.3 N/m; each piece to the gas has velocity 0.02 m/s before pressure and
// the top layer's pieces to the gas carry a solid volume rate of 1e-6 m3/s. The buffers hold
// `max_blocking_material_faces` faces and 4 blobs.
struct SealedGasColumn {
  std::unique_ptr<BoxScene> scene;
  std::unique_ptr<HeldCellValues<std::uint32_t>> blob_of_cell;
  std::unique_ptr<HeldCellValues<double>> gas_background;
  std::vector<SealedGasBlob> blobs;

  // The inputs of the column with its gas group.
  [[nodiscard]] EquationInputs inputs() const {
    EquationInputs built = scene->inputs();
    built.sealed_gas_blobs = std::span<const SealedGasBlob>(blobs);
    built.sealed_gas_blob_of_cell = &blob_of_cell->values;
    built.gas_pressure_above_background = &gas_background->values;
    return built;
  }
};

// Builds the column; null when a builder failed.
std::unique_ptr<SealedGasColumn> BuildSealedGasColumn(std::uint32_t max_blocking_material_faces = 0);

// The full box of 4 x 4 x 4 cells of 0.1 m: every cell holds liquid, every inner piece is open, the sides are closed
// and nothing can be squeezed (bulk stiffness +infinity), so the whole box is one sealed blob of 0.064 m3.
std::unique_ptr<BoxScene> BuildFullBox();

// Three bodies in a box of 4 x 4 x 4 cells (none touches another):
//   open       (0,0,0), (0,0,1) liquid with air at (0,0,2): a reference pressure.
//   squeezable (3,0,0), (3,1,0) liquid, bulk stiffness 1e6 Pa, no air.
//   sealed     (1,2,2), (2,2,2), (1,3,2) liquid, nothing to squeeze, no air.
struct ThreeBodies {
  std::unique_ptr<BoxScene> scene;
  std::vector<grid::CellCoord> open;
  std::vector<grid::CellCoord> squeezable;
  std::vector<grid::CellCoord> sealed;
};

ThreeBodies BuildThreeBodies();

// A box of 8 x 4 x 4 cells of 0.1 m (two cell blocks) whose cells all hold liquid but the air cell (0,0,0), with a
// velocity before pressure of 0.05 cos(face place) m/s and two free solids of 2 kg, so that the order of the sums of
// the pushes shows. Solid 0 pushes the cell (1,1,1) twice (two pushes on one equation), (2,0,3) and, in the second
// block, (5,2,1) and (6,3,3); solid 1 pushes (1,1,1) too (two solids on one cell) and (5,2,1) and (4,0,0). The pushes
// are sorted by solid, then equation. Built on the CPU; null when a builder failed. The buffers hold
// `max_blocking_material_faces` blocking-material faces, for a test that adds faces to the scene.
std::unique_ptr<BoxScene> BuildBoxWithTwoFreeSolids(std::uint32_t max_blocking_material_faces = 0);

// The lowest cell place of the cells at `body`, or kNoIndex for an empty body.
std::uint32_t FindLowestPlace(const BoxScene& scene, const std::vector<grid::CellCoord>& body);

// A box of 8 x 8 x 8 cells of 0.1 m (8 cell blocks) whose liquid has what the GPU's own copies of the inputs carry: two
// material boundaries between liquid cells, an enclosed air pocket and tracked gas, and a surface tension with air.
//   boundaries   liquid (0,0,0)-(1,0,0) along x and (6,6,5)-(6,6,6) along z; low_share 0.3 and 0.6, surface tension
//                0.03 N/m, curvature 2 and -1 1/m, in ascending face place
//   pocket 0     enclosed, 250 Pa above the atmosphere: air (6,1,2) and (6,2,2) over liquid (6,1,0), (6,1,1)
//   gas          air (2,6,5) holds tracked gas at 400 Pa, over liquid (2,6,3), (2,6,4); the cell is also in pocket 1
//                of 123 Pa, so the gas wins
// surface_tension_with_air is 0.5 N/m and the liquid cell (6,1,1) has surface curvature 1.5 1/m. Built on the CPU; held
// by a unique_ptr, so the pointers inside stay valid. A test may change `box->arrays.material_boundaries` before
// inputs().
struct PocketScene {
  std::unique_ptr<RunMemory> run_memory;  // Declared first, so it is destroyed after the arrays that are pieces of it.
  grid::CellValues<std::uint32_t> pocket_of_cell;  // Index into pockets, or kNoAirPocket.
  grid::CellValues<double> gas_pressure_above_atmosphere;  // Pa.
  grid::CellValues<std::uint8_t> holds_tracked_gas;  // 1 where the cell holds tracked gas.
  std::vector<AirPocket> pockets;
  AirPockets air_pockets;
  std::unique_ptr<BoxScene> box;
  // The face piece between the liquid cell (0,0,0) and the solid cell (0,1,0): no connection, so a boundary there is
  // misplaced.
  grid::FacePlaceIndex face_to_solid{grid::kNoIndex};

  [[nodiscard]] EquationInputs inputs() const;
};

// Builds the scene above. Null when a builder failed.
std::unique_ptr<PocketScene> BuildPocketScene();

}  // namespace fluidity::pressure
