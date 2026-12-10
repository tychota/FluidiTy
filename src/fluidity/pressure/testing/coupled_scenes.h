// The scenes of blocking-material faces and sealed gas blobs of the pressure module, shared by the replay and GPU tests
// of the coupled build, ladder and solve.
//
// Purpose: give the tests of the coupled GPU forms the scenes of the coupled CPU forms in one list, each with its
// faces,
//   its gas and its buffers, so the CPU's equations, ladder and solve can be compared with the replay of the GPU steps
//   and with the GPU.
//
// Idea: each scene is a small box of liquid whose equations hold one of the two coupling terms or both. The list covers
//   a face with one solved end, faces on a piece that is a connection and faces on a piece that is none (the pair of
//   rung 0 that only the faces make), a column of liquid under one sealed gas blob, that column with faces, two blobs
//   over one body of liquid, and one blob whose connections lie in three cell blocks, so each of the sums over a
//   blob's connections, over a cell's faces and over a face's pair is met with its several terms.
//   Example: BuildCoupledScenes()[0] is one liquid cell of 0.1 m under a blocking material that borders a solid cell.
//
// Owns:    CoupledScene, BuildCoupledScenes
// Uses:    CPU-only guard (base/cpu_only.h), BoxScene, SealedGasColumn (pressure/testing/box_scenes.h),
//          EquationInputs (pressure/pressure_equations.h), BlockingMaterialFace, SealedGasBlob
//          (pressure/pressure_equation_types.h), HeldCellValues (pressure/testing/held_values.h)
// Used by: the replay and GPU tests of the coupled build, ladder and solve (tests/pressure)
// Read:    docs/method-paper/fluidity-method.typ <sec-pressure>

#pragma once

#include "fluidity/base/cpu_only.h"

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/testing/box_scenes.h"
#include "fluidity/pressure/testing/held_values.h"

namespace fluidity::pressure {

// One scene of the coupling: a box scene on the CPU (the one of `column` when there is a column, else `box`), its list
// of blocking-material faces, and its sealed gas arrays. Held by a unique_ptr, so the pointers inside stay valid.
struct CoupledScene {
  std::string name;
  std::unique_ptr<BoxScene> box;  // Null when `column` holds the scene.
  std::unique_ptr<SealedGasColumn> column;  // Null when `box` holds the scene.
  std::vector<BlockingMaterialFace> faces;
  // The sealed gas of a scene built from a box: the blob of each cell and the gas pressure above the background.
  std::unique_ptr<HeldCellValues<std::uint32_t>> blob_of_cell;
  std::unique_ptr<HeldCellValues<double>> gas_background;
  std::vector<SealedGasBlob> blobs;
  double step_duration = kBoxStepDuration;  // s.
  grid::CellCoord cell_count{.x = 4, .y = 4, .z = 4};  // The cells of the scene's box, for the grid of a GPU twin.

  [[nodiscard]] BoxScene& scene() const {
    return column != nullptr ? *column->scene : *box;
  }
  // The inputs of the scene on the CPU: its box scene's, with the faces and the gas group.
  [[nodiscard]] EquationInputs inputs() const;
};

// Builds the scenes, in this order:
//   one solved end     one liquid cell over air with a material on a piece to a solid cell (one face)
//   faces on pieces    a column of three liquid cells over air; two faces on one open piece between two cells, two
//                      faces on a closed piece to a fourth liquid cell (the pair that only faces make), one face to a
//                      solid
//   gas column         the sealed gas column of the gas tests, no face
//   gas and faces      that column with a face on one open piece between two cells and one on a piece between two cells
//   two gas blobs      one body of three liquid cells in a row under two sealed gas blobs of one air cell each, with a
//                      face on a piece between two cells of the body
//   gas across blocks  a row of 12 liquid cells under a row of 12 air cells that are one sealed gas blob, in a box of
//                      three cell blocks, so that the blob's 12 connections lie in three cell blocks, 4 in each, with
//                      weights that differ widely; no face
// Each scene's faces ascend by (face piece, material set), and every value is finite and valid. Empty when a builder
// failed.
std::vector<std::unique_ptr<CoupledScene>> BuildCoupledScenes();

}  // namespace fluidity::pressure
