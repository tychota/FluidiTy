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
// Owns:    kBoxCellWidth, kBoxPieceArea, kBoxCellVolume, kBoxStepDuration, BuildSizesForBlocks, BoxScene,
// BuildBoxScene,
//          BuildFullBox, ThreeBodies, BuildThreeBodies, FindLowestPlace
// Uses:    TestGrid (grid/testing/grid_support.h), SnapshotArrays, EquationSceneArrays, PressureBuffersHeld
//          (pressure/testing/pressure_scenes.h)
// Used by: the tests of the pressure equations
// Read:    docs/method-paper/fluidity-method.typ <sec-pressure>

#pragma once

#include "fluidity/base/cpu_only.h"

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "fluidity/base/run_on.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_equations.h"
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
  [[nodiscard]] std::uint32_t CellPlaceCount() const {
    return block_count * 64;
  }
  void MakeLiquid(grid::CellCoord coord) const {
    CellAt(coord) = {
        .filled_volume = kBoxCellVolume,
        .open_volume = kBoxCellVolume,
        .content = CellContent::kLiquid,
    };
  }
  void MakeAir(grid::CellCoord coord) const {
    CellAt(coord) = {.air_volume = kBoxCellVolume, .open_volume = kBoxCellVolume, .content = CellContent::kAir};
  }
  void MakeAllLiquid() const {
    for (std::uint32_t place = 0; place < CellPlaceCount(); ++place) {
      CellAtPlace(place) = {
          .filled_volume = kBoxCellVolume,
          .open_volume = kBoxCellVolume,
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
        snapshot.stored->face_pieces.data()[place] = {.open_area = kBoxPieceArea, .pressure_distance = kBoxCellWidth};
      } else if ((is_low_liquid && is_high_air) || (is_low_air && is_high_liquid)) {
        snapshot.stored->face_pieces.data()[place] = {
            .open_area = kBoxPieceArea,
            .pressure_distance = kBoxCellWidth / 2,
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

// Builds the box scene of `cell_count` cells of 0.1 m, every cell solid, every piece closed. Null when a builder
// failed.
std::unique_ptr<BoxScene> BuildBoxScene(grid::CellCoord cell_count);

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

// The lowest cell place of the cells at `body`, or kNoIndex for an empty body.
std::uint32_t FindLowestPlace(const BoxScene& scene, const std::vector<grid::CellCoord>& body);

}  // namespace fluidity::pressure
