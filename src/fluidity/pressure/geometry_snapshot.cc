#include "fluidity/pressure/geometry_snapshot.h"

#include <cassert>

#include "fluidity/base/run_on.h"
#include "fluidity/pressure/geometry_types.h"

namespace fluidity::pressure {
namespace {

// For this file only: whether every array of `snapshot` that is not null lives on the processor of the cells. Used by
// the debug assertion of the Requires line, so a release build, where the assertion is gone, does not call it.
[[maybe_unused]] bool ComputeAreArraysOnOneProcessor(const GeometrySnapshot& snapshot) {
  if (snapshot.cells == nullptr || snapshot.face_pieces == nullptr) {
    return true;
  }
  const RunOn run_on = snapshot.cells->run_on();
  const bool is_face_array_there = snapshot.face_pieces->run_on() == run_on;
  const bool is_eighth_array_there = snapshot.cell_eighths == nullptr || snapshot.cell_eighths->run_on() == run_on;
  const bool is_centre_array_there =
      snapshot.face_piece_centres == nullptr || snapshot.face_piece_centres->run_on() == run_on;
  return is_face_array_there && is_eighth_array_there && is_centre_array_there;
}

}  // namespace

GeometrySnapshotOnProcessor ToGeometrySnapshotOnProcessor(const GeometrySnapshot& snapshot) {
  assert(ComputeAreArraysOnOneProcessor(snapshot) && "the arrays of a snapshot are on one processor");
  return {
      .cells = snapshot.cells != nullptr ? snapshot.cells->data() : nullptr,
      .face_pieces = snapshot.face_pieces != nullptr ? snapshot.face_pieces->data() : nullptr,
      .cell_eighths = snapshot.cell_eighths != nullptr ? snapshot.cell_eighths->data() : nullptr,
      .face_piece_centres = snapshot.face_piece_centres != nullptr ? snapshot.face_piece_centres->data() : nullptr,
  };
}

}  // namespace fluidity::pressure
