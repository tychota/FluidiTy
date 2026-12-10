#include "fluidity/pressure/testing/coupled_scenes.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <utility>
#include <vector>

#include "fluidity/grid/grid_ids.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/testing/box_scenes.h"
#include "fluidity/pressure/testing/held_values.h"

namespace fluidity::pressure {
namespace {

// The faces of a scene in the order the equations require: ascending face piece, then material set.
void ApplyFaceOrder(std::vector<BlockingMaterialFace>& faces) {
  for (std::size_t first = 1; first < faces.size(); ++first) {
    for (std::size_t place = first; place > 0; --place) {
      const BlockingMaterialFace& before = faces[place - 1];
      const BlockingMaterialFace& after = faces[place];
      const bool is_in_order = before.face_piece_index.value < after.face_piece_index.value
          || (before.face_piece_index.value == after.face_piece_index.value
              && before.material_set < after.material_set);
      if (is_in_order) {
        break;
      }
      std::swap(faces[place - 1], faces[place]);
    }
  }
}

// clang-tidy: the area, the mass, the velocity and the coverage rate are four different quantities, in this order.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
BlockingMaterialFace BuildFace(
    grid::FacePlaceIndex piece,
    std::uint32_t material_set,
    double blocked_area,
    double face_mass,
    double velocity,
    double coverage_volume_rate
) {
  return {
      .face_piece_index = piece,
      .material_set = material_set,
      .blocked_area = blocked_area,
      .face_mass = face_mass,
      .velocity_before_pressure = velocity,
      .coverage_volume_rate = coverage_volume_rate,
  };
}
// NOLINTEND(bugprone-easily-swappable-parameters)

// One liquid cell of 0.1 m at (1,1,1) with air below it and a material on its top piece, which borders a solid cell.
std::unique_ptr<CoupledScene> BuildOneSolvedEnd() {
  auto built = std::make_unique<CoupledScene>();
  built->name = "one solved end";
  built->box = BuildBoxScene({.x = 4, .y = 4, .z = 4}, BoxBuffers::kBuild, 1);
  if (built->box == nullptr) {
    return nullptr;
  }
  BoxScene& scene = *built->box;
  scene.MakeAir({.x = 1, .y = 1, .z = 0});
  scene.MakeLiquid({.x = 1, .y = 1, .z = 1});
  scene.OpenPieces();
  const grid::FacePlaceIndex air_piece = scene.FindFaceBetween({.x = 1, .y = 1, .z = 0}, {.x = 1, .y = 1, .z = 1});
  const grid::FacePlaceIndex lid = scene.FindFaceBetween({.x = 1, .y = 1, .z = 1}, {.x = 1, .y = 1, .z = 2});
  if (air_piece.value == grid::kNoIndex || lid.value == grid::kNoIndex) {
    return nullptr;
  }
  scene.snapshot.stored->face_pieces.data()[air_piece.value] = {.open_area = 0.01, .pressure_distance = 0.1};
  scene.arrays.velocity_before_pressure.data()[air_piece.value] = 1.0;
  built->faces.push_back(BuildFace(lid, 0, 0.01, 0.5, 0.2, 1e-4));
  built->step_duration = 0.01;
  return built;
}

// Three liquid cells at (1,1,1), (1,1,2), (1,1,3) over air at (1,1,0), a fourth liquid cell at (2,1,1) joined to the
// first by a closed piece only, and a solid cell at (0,1,1).
std::unique_ptr<CoupledScene> BuildFacesOnPieces() {
  auto built = std::make_unique<CoupledScene>();
  built->name = "faces on pieces";
  built->box = BuildBoxScene({.x = 4, .y = 4, .z = 4}, BoxBuffers::kBuild, 5);
  if (built->box == nullptr) {
    return nullptr;
  }
  BoxScene& scene = *built->box;
  scene.MakeAir({.x = 1, .y = 1, .z = 0});
  for (const grid::CellCoord coord : {
           grid::CellCoord{.x = 1, .y = 1, .z = 1},
           grid::CellCoord{.x = 1, .y = 1, .z = 2},
           grid::CellCoord{.x = 1, .y = 1, .z = 3},
           grid::CellCoord{.x = 2, .y = 1, .z = 1},
       }) {
    scene.MakeLiquid(coord);
  }
  scene.OpenPieces();
  const grid::FacePlaceIndex closed = scene.FindFaceBetween({.x = 1, .y = 1, .z = 1}, {.x = 2, .y = 1, .z = 1});
  const grid::FacePlaceIndex open = scene.FindFaceBetween({.x = 1, .y = 1, .z = 1}, {.x = 1, .y = 1, .z = 2});
  const grid::FacePlaceIndex side = scene.FindFaceBetween({.x = 0, .y = 1, .z = 1}, {.x = 1, .y = 1, .z = 1});
  const grid::FacePlaceIndex air_piece = scene.FindFaceBetween({.x = 1, .y = 1, .z = 0}, {.x = 1, .y = 1, .z = 1});
  if (closed.value == grid::kNoIndex || open.value == grid::kNoIndex || side.value == grid::kNoIndex
      || air_piece.value == grid::kNoIndex) {
    return nullptr;
  }
  scene.snapshot.stored->face_pieces.data()[closed.value] = {};
  scene.snapshot.stored->face_pieces.data()[air_piece.value].solid_volume_rate = 2e-6;
  scene.arrays.velocity_before_pressure.data()[air_piece.value] = 0.5;
  scene.arrays.velocity_before_pressure.data()[open.value] = -0.3;
  built->faces.push_back(BuildFace(open, 0, 0.004, 0.2, 0.1, 1e-5));
  built->faces.push_back(BuildFace(open, 1, 0.006, 0.7, -0.2, 0.0));
  built->faces.push_back(BuildFace(closed, 0, 0.005, 0.3, 0.4, 2e-5));
  built->faces.push_back(BuildFace(closed, 3, 0.002, 0.1, 0.0, -1e-5));
  built->faces.push_back(BuildFace(side, 0, 0.01, 0.5, 0.0, 0.0));
  ApplyFaceOrder(built->faces);
  built->step_duration = 0.01;
  return built;
}

std::unique_ptr<CoupledScene> BuildGasColumn(bool has_faces) {
  auto built = std::make_unique<CoupledScene>();
  built->name = has_faces ? "gas and faces" : "gas column";
  built->column = BuildSealedGasColumn(has_faces ? 4 : 0);
  if (built->column == nullptr) {
    return nullptr;
  }
  built->cell_count = {.x = 2, .y = 2, .z = 6};
  if (has_faces) {
    const BoxScene& scene = *built->column->scene;
    const grid::FacePlaceIndex inner = scene.FindFaceBetween({.x = 0, .y = 0, .z = 1}, {.x = 0, .y = 0, .z = 2});
    const grid::FacePlaceIndex inner_x = scene.FindFaceBetween({.x = 0, .y = 1, .z = 3}, {.x = 1, .y = 1, .z = 3});
    if (inner.value == grid::kNoIndex || inner_x.value == grid::kNoIndex) {
      return nullptr;
    }
    built->faces.push_back(BuildFace(inner, 0, 0.0025, 0.05, 0.01, 1e-6));
    built->faces.push_back(BuildFace(inner_x, 0, 0.0025, 0.08, -0.02, 0.0));
    ApplyFaceOrder(built->faces);
  }
  return built;
}

// Three liquid cells in a row at (0,0,0), (1,0,0), (2,0,0) and air cells at (0,0,1) and (2,0,1) above the first and the
// last: two sealed gas blobs of one air cell each press on one body of liquid.
std::unique_ptr<CoupledScene> BuildTwoGasBlobs() {
  auto built = std::make_unique<CoupledScene>();
  built->name = "two gas blobs";
  built->box = BuildBoxScene({.x = 4, .y = 4, .z = 4}, BoxBuffers::kBuild, 2, 2);
  if (built->box == nullptr) {
    return nullptr;
  }
  BoxScene& scene = *built->box;
  built->blob_of_cell = BuildHeldCellValuesOnHeap<std::uint32_t>(scene.test_grid.grid, kNoBlob);
  built->gas_background = BuildHeldCellValuesOnHeap<double>(scene.test_grid.grid, 0.0);
  if (built->blob_of_cell == nullptr || built->gas_background == nullptr) {
    return nullptr;
  }
  for (const std::int32_t x : {0, 1, 2}) {
    scene.MakeLiquid({.x = x, .y = 0, .z = 0});
  }
  scene.MakeAir({.x = 0, .y = 0, .z = 1});
  scene.MakeAir({.x = 2, .y = 0, .z = 1});
  scene.OpenPieces();
  const std::uint32_t first_air = scene.PlaceOf({.x = 0, .y = 0, .z = 1});
  const std::uint32_t second_air = scene.PlaceOf({.x = 2, .y = 0, .z = 1});
  built->blob_of_cell->values.data()[first_air] = 0;
  built->blob_of_cell->values.data()[second_air] = 1;
  built->gas_background->values.data()[first_air] = 5.0;
  built->gas_background->values.data()[second_air] = -8.0;
  const grid::FacePlaceIndex first_piece = scene.FindFaceBetween({.x = 0, .y = 0, .z = 0}, {.x = 0, .y = 0, .z = 1});
  const grid::FacePlaceIndex second_piece = scene.FindFaceBetween({.x = 2, .y = 0, .z = 0}, {.x = 2, .y = 0, .z = 1});
  const grid::FacePlaceIndex joint = scene.FindFaceBetween({.x = 0, .y = 0, .z = 0}, {.x = 1, .y = 0, .z = 0});
  if (first_piece.value == grid::kNoIndex || second_piece.value == grid::kNoIndex || joint.value == grid::kNoIndex) {
    return nullptr;
  }
  scene.arrays.velocity_before_pressure.data()[first_piece.value] = 0.01;
  scene.arrays.velocity_before_pressure.data()[second_piece.value] = -0.02;
  scene.snapshot.stored->face_pieces.data()[second_piece.value].solid_volume_rate = -3e-6;
  built->blobs.push_back({
      .first_cell_index = {.value = first_air},
      .gas_volume = scene.CellVolume(),
      .background_pressure = 101325.0,
      .heat_ratio = 1.4,
      .pressure_above_atmosphere = 4.0,
      .heat_volume_rate = 2e-7,
      .boundary_volume_rate = -1e-7,
  });
  built->blobs.push_back({
      .first_cell_index = {.value = second_air},
      .gas_volume = 2 * scene.CellVolume(),
      .background_pressure = 90000.0,
      .heat_ratio = 1.3,
      .pressure_above_atmosphere = -6.0,
      .heat_volume_rate = 0.0,
      .boundary_volume_rate = 5e-8,
  });
  built->faces.push_back(BuildFace(joint, 0, 0.004, 0.25, 0.05, 2e-6));
  built->step_duration = 0.002;
  return built;
}

// A row of 12 liquid cells at (0..11,0,0) under a row of 12 air cells at (0..11,0,1), all of one sealed gas blob. The
// box is 12 x 4 x 4 cells, so three cell blocks of 4 x 4 x 4 cells (x from 0 to 3, 4 to 7 and 8 to 11), and the 12
// connections of the blob, one for each column, are 4 in each block. The open area of the connections is chosen so that
// a sum of their weights g in one running pass gives other bits than the per-block partials then the tree: the first
// block holds one connection of the full area and three of a negligible one, the second four connections whose
// weights are each under half the spacing of the numbers beside the first block's sum, so a running sum loses all four
// and the partial of the block, four times as large, does not; the third block's weights are negligible.
std::unique_ptr<CoupledScene> BuildGasAcrossBlocks() {
  constexpr std::int32_t kColumnCount = 12;
  // The open area of each connection as a share of a cell face, by column.
  constexpr std::array<double, kColumnCount> kAreaShares = {
      1.0,
      1e-30,
      1e-30,
      1e-30,
      7e-17,
      7e-17,
      7e-17,
      7e-17,
      1e-30,
      1e-30,
      1e-30,
      1e-30,
  };
  auto built = std::make_unique<CoupledScene>();
  built->name = "gas across blocks";
  built->box = BuildBoxScene({.x = kColumnCount, .y = 4, .z = 4}, BoxBuffers::kBuild, 0, 1);
  if (built->box == nullptr) {
    return nullptr;
  }
  built->cell_count = {.x = kColumnCount, .y = 4, .z = 4};
  BoxScene& scene = *built->box;
  built->blob_of_cell = BuildHeldCellValuesOnHeap<std::uint32_t>(scene.test_grid.grid, kNoBlob);
  built->gas_background = BuildHeldCellValuesOnHeap<double>(scene.test_grid.grid, 0.0);
  if (built->blob_of_cell == nullptr || built->gas_background == nullptr) {
    return nullptr;
  }
  for (std::int32_t x = 0; x < kColumnCount; ++x) {
    scene.MakeLiquid({.x = x, .y = 0, .z = 0});
    scene.MakeAir({.x = x, .y = 0, .z = 1});
  }
  scene.OpenPieces();
  for (std::int32_t x = 0; x < kColumnCount; ++x) {
    const std::uint32_t air_place = scene.PlaceOf({.x = x, .y = 0, .z = 1});
    built->blob_of_cell->values.data()[air_place] = 0;
    built->gas_background->values.data()[air_place] = 3.0 + (0.5 * static_cast<double>(x));
    const grid::FacePlaceIndex piece = scene.FindFaceBetween({.x = x, .y = 0, .z = 0}, {.x = x, .y = 0, .z = 1});
    if (piece.value == grid::kNoIndex) {
      return nullptr;
    }
    const auto column = static_cast<std::size_t>(x);
    scene.snapshot.stored->face_pieces.data()[piece.value].open_area = kAreaShares[column] * scene.PieceArea();
    scene.arrays.velocity_before_pressure.data()[piece.value] = 0.01 * static_cast<double>(1 + (x % 5));
  }
  built->blobs.push_back({
      .first_cell_index = {.value = scene.PlaceOf({.x = 0, .y = 0, .z = 1})},
      .gas_volume = kColumnCount * scene.CellVolume(),
      .background_pressure = 101325.0,
      .heat_ratio = 1.4,
      .pressure_above_atmosphere = 7.0,
      .heat_volume_rate = 3e-7,
      .boundary_volume_rate = -2e-7,
  });
  built->step_duration = 0.002;
  return built;
}

}  // namespace

EquationInputs CoupledScene::inputs() const {
  EquationInputs built = scene().inputs();
  built.geometry.step_duration = step_duration;
  built.blocking_material_faces = std::span<const BlockingMaterialFace>(faces);
  if (column != nullptr) {
    built.sealed_gas_blobs = std::span<const SealedGasBlob>(column->blobs);
    built.sealed_gas_blob_of_cell = &column->blob_of_cell->values;
    built.gas_pressure_above_background = &column->gas_background->values;
  } else if (!blobs.empty()) {
    built.sealed_gas_blobs = std::span<const SealedGasBlob>(blobs);
    built.sealed_gas_blob_of_cell = &blob_of_cell->values;
    built.gas_pressure_above_background = &gas_background->values;
  }
  return built;
}

std::vector<std::unique_ptr<CoupledScene>> BuildCoupledScenes() {
  std::vector<std::unique_ptr<CoupledScene>> scenes;
  scenes.push_back(BuildOneSolvedEnd());
  scenes.push_back(BuildFacesOnPieces());
  scenes.push_back(BuildGasColumn(false));
  scenes.push_back(BuildGasColumn(true));
  scenes.push_back(BuildTwoGasBlobs());
  scenes.push_back(BuildGasAcrossBlocks());
  for (const std::unique_ptr<CoupledScene>& scene : scenes) {
    if (scene == nullptr) {
      return {};
    }
  }
  return scenes;
}

}  // namespace fluidity::pressure
