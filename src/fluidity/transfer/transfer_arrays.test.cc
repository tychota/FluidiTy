#include "fluidity/transfer/transfer_arrays.h"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <expected>
#include <type_traits>
#include <utility>

#include "fluidity/base/buffer.h"
#include "fluidity/base/memory_count.h"
#include "fluidity/base/run_memory.h"
#include "fluidity/base/run_on.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/transfer/cells_from_particles.h"
#include "fluidity/transfer/face_value_types.h"
#include "fluidity/transfer/grid_at_particle.h"
#include "fluidity/transfer/grid_from_particles.h"
#include "fluidity/transfer/grid_snapshot.h"
#include "fluidity/transfer/on_processor_views.h"
#include "fluidity/transfer/solids_at_faces.h"
#include "fluidity/transfer/transfer_error.h"

namespace fluidity::transfer {
namespace {

constexpr std::uint32_t kEightBlocks = 8;
constexpr std::size_t kBlockBytes = 1048576;  // Room for every array of these tests.
constexpr std::size_t kFacePlaces = std::size_t{8} * 240;  // Eight blocks of 240 face places.
constexpr std::size_t kCellPlaces = std::size_t{8} * 64;  // Eight blocks of 64 cell places.

// The element type that a grid value stores.
template <typename Values>
using StoredElement = std::remove_pointer_t<decltype(std::declval<Values&>().data())>;

// The bytes a piece of a run memory takes for `place_count` elements of `element_bytes` bytes.
std::size_t ComputePieceBytes(std::size_t place_count, std::size_t element_bytes) {
  return ComputeRunMemoryPieceBytes(place_count * element_bytes);
}

RunMemory BuildCpuRunMemory(std::size_t byte_count) {
  std::expected<RunMemory, BufferError> run_memory = BuildRunMemory(RunOn::kCpu, byte_count);
  EXPECT_TRUE(run_memory.has_value());
  return std::move(*run_memory);
}

// The bytes of the seven arrays of a GridFromParticles at eight blocks, from the sizes of the stored elements.
std::size_t ComputeGridFromParticlesBytes() {
  return 5 * ComputePieceBytes(kFacePlaces, sizeof(double)) + ComputePieceBytes(kFacePlaces, sizeof(FaceValueKind))
      + ComputePieceBytes(kFacePlaces, sizeof(SidesAtFace));
}

// The bytes of the six arrays of a GridSnapshot that are always built, at eight blocks, from the stored elements.
std::size_t ComputeGridSnapshotBytesWithoutFilledFromSolved() {
  return ComputePieceBytes(kFacePlaces, sizeof(double)) + ComputePieceBytes(kFacePlaces, sizeof(FaceValueKind))
      + ComputePieceBytes(kFacePlaces, sizeof(std::uint8_t))
      + ComputePieceBytes(kFacePlaces, sizeof(contact::PlateSide))
      + ComputePieceBytes(kFacePlaces, sizeof(std::uint8_t))
      + ComputePieceBytes(kFacePlaces, sizeof(FilledVelocitiesAtFace));
}

TEST(TransferArrays, ElementSizes_AreThePlannedOnes) {
  EXPECT_EQ(sizeof(contact::PlateSide), 8U);
  EXPECT_EQ(sizeof(SidesAtFace), 20U);
  EXPECT_EQ(sizeof(FilledVelocity), 24U);
  EXPECT_EQ(sizeof(FilledVelocitiesAtFace), 48U);
  EXPECT_EQ(sizeof(GridAtParticle), 200U);

  // The arrays store those elements, not wider ones.
  std::expected<RunMemory, BufferError> run_memory = BuildRunMemory(RunOn::kCpu, kBlockBytes);
  ASSERT_TRUE(run_memory.has_value());
  const std::expected<GridFromParticles, TransferFailure> grid_from_particles =
      BuildGridFromParticles(RunOn::kCpu, kEightBlocks, *run_memory);
  ASSERT_TRUE(grid_from_particles.has_value());
  EXPECT_EQ(sizeof(StoredElement<decltype(grid_from_particles->sides_reaching)>), 20U);
  EXPECT_EQ(sizeof(StoredElement<decltype(grid_from_particles->value_kind)>), 1U);
  const std::expected<GridSnapshot, TransferFailure> snapshot =
      BuildGridSnapshot(RunOn::kCpu, kEightBlocks, GridTime::kAfterPressure, FilledFromSolved::kKept, *run_memory);
  ASSERT_TRUE(snapshot.has_value());
  EXPECT_EQ(sizeof(StoredElement<decltype(snapshot->side)>), 8U);
  EXPECT_EQ(sizeof(StoredElement<decltype(snapshot->filled)>), 48U);
  EXPECT_EQ(sizeof(StoredElement<decltype(snapshot->filled_from_solved)>), 48U);
  const std::expected<SolidsAtFaces, TransferFailure> solids_at_faces =
      BuildSolidsAtFaces(RunOn::kCpu, kEightBlocks, *run_memory);
  ASSERT_TRUE(solids_at_faces.has_value());
  EXPECT_EQ(sizeof(StoredElement<decltype(solids_at_faces->solid_velocity)>), sizeof(contact::SolidVelocitySample));
}

TEST(BuildSolidsAtFaces, OnCpu_HasRoomForEveryBlock) {
  RunMemory run_memory = BuildCpuRunMemory(kBlockBytes);
  const std::expected<SolidsAtFaces, TransferFailure> solids_at_faces =
      BuildSolidsAtFaces(RunOn::kCpu, kEightBlocks, run_memory);
  ASSERT_TRUE(solids_at_faces.has_value());
  EXPECT_EQ(solids_at_faces->outside_solid.max_cell_blocks(), kEightBlocks);
  EXPECT_EQ(solids_at_faces->side.max_cell_blocks(), kEightBlocks);
  EXPECT_EQ(solids_at_faces->solid_velocity.max_cell_blocks(), kEightBlocks);
  EXPECT_EQ(solids_at_faces->solid_velocity.block_count(), 0U);
  EXPECT_EQ(solids_at_faces->grid_version.value, 0U);
  EXPECT_EQ(solids_at_faces->time, 0.0);
  const std::size_t expected_bytes = ComputePieceBytes(kFacePlaces, sizeof(std::uint8_t))
      + ComputePieceBytes(kFacePlaces, sizeof(contact::PlateSide))
      + ComputePieceBytes(kFacePlaces, sizeof(contact::SolidVelocitySample));
  EXPECT_EQ(run_memory.handed_out_bytes(), expected_bytes);
}

TEST(BuildSolidsAtFaces, ZeroBlocks_IsBadInput) {
  RunMemory run_memory = BuildCpuRunMemory(kBlockBytes);
  const std::expected<SolidsAtFaces, TransferFailure> solids_at_faces = BuildSolidsAtFaces(RunOn::kCpu, 0, run_memory);
  ASSERT_FALSE(solids_at_faces.has_value());
  EXPECT_EQ(solids_at_faces.error().error, TransferError::kBadInput);
  EXPECT_EQ(run_memory.handed_out_bytes(), 0U);
}

TEST(BuildGridFromParticles, OnCpu_HasRoomAndNoTry) {
  RunMemory run_memory = BuildCpuRunMemory(kBlockBytes);
  const std::expected<GridFromParticles, TransferFailure> grid_from_particles =
      BuildGridFromParticles(RunOn::kCpu, kEightBlocks, run_memory);
  ASSERT_TRUE(grid_from_particles.has_value());
  EXPECT_EQ(grid_from_particles->mass.max_cell_blocks(), kEightBlocks);
  EXPECT_EQ(grid_from_particles->momentum.max_cell_blocks(), kEightBlocks);
  EXPECT_EQ(grid_from_particles->force.max_cell_blocks(), kEightBlocks);
  EXPECT_EQ(grid_from_particles->weight_sum.max_cell_blocks(), kEightBlocks);
  EXPECT_EQ(grid_from_particles->velocity.max_cell_blocks(), kEightBlocks);
  EXPECT_EQ(grid_from_particles->value_kind.max_cell_blocks(), kEightBlocks);
  EXPECT_EQ(grid_from_particles->sides_reaching.max_cell_blocks(), kEightBlocks);
  EXPECT_EQ(grid_from_particles->mass.run_on(), RunOn::kCpu);
  EXPECT_EQ(grid_from_particles->mass.block_count(), 0U);
  EXPECT_EQ(grid_from_particles->step_try, 0U);
  EXPECT_EQ(grid_from_particles->grid_version.value, 0U);
  EXPECT_EQ(run_memory.handed_out_bytes(), ComputeGridFromParticlesBytes());
}

TEST(BuildGridFromParticles, ZeroBlocks_IsBadInput) {
  RunMemory run_memory = BuildCpuRunMemory(kBlockBytes);
  const std::expected<GridFromParticles, TransferFailure> grid_from_particles =
      BuildGridFromParticles(RunOn::kCpu, 0, run_memory);
  ASSERT_FALSE(grid_from_particles.has_value());
  EXPECT_EQ(grid_from_particles.error().error, TransferError::kBadInput);
  EXPECT_EQ(run_memory.handed_out_bytes(), 0U);
}

TEST(BuildGridSnapshot, NotKept_LeavesFilledFromSolvedEmpty) {
  RunMemory run_memory = BuildCpuRunMemory(kBlockBytes);
  const std::expected<GridSnapshot, TransferFailure> snapshot =
      BuildGridSnapshot(RunOn::kCpu, kEightBlocks, GridTime::kBeforeForces, FilledFromSolved::kNotKept, run_memory);
  ASSERT_TRUE(snapshot.has_value());
  EXPECT_EQ(snapshot->time, GridTime::kBeforeForces);
  EXPECT_EQ(snapshot->filled.max_cell_blocks(), kEightBlocks);
  EXPECT_EQ(snapshot->filled_from_solved.max_cell_blocks(), 0U);
  EXPECT_EQ(snapshot->filled_from_solved.block_count(), 0U);
  EXPECT_EQ(snapshot->filled_from_solved.data(), nullptr);
  EXPECT_EQ(snapshot->step_try, 0U);
  EXPECT_EQ(run_memory.handed_out_bytes(), ComputeGridSnapshotBytesWithoutFilledFromSolved());
}

TEST(BuildGridSnapshot, KeptBeforeForces_IsBadInput) {
  RunMemory run_memory = BuildCpuRunMemory(kBlockBytes);
  const std::expected<GridSnapshot, TransferFailure> snapshot =
      BuildGridSnapshot(RunOn::kCpu, kEightBlocks, GridTime::kBeforeForces, FilledFromSolved::kKept, run_memory);
  ASSERT_FALSE(snapshot.has_value());
  EXPECT_EQ(snapshot.error().error, TransferError::kBadInput);
  EXPECT_EQ(run_memory.handed_out_bytes(), 0U);
}

TEST(BuildGridSnapshot, Kept_AllocatesIt) {
  RunMemory run_memory = BuildCpuRunMemory(kBlockBytes);
  const std::expected<GridSnapshot, TransferFailure> snapshot =
      BuildGridSnapshot(RunOn::kCpu, kEightBlocks, GridTime::kAfterPressure, FilledFromSolved::kKept, run_memory);
  ASSERT_TRUE(snapshot.has_value());
  EXPECT_EQ(snapshot->time, GridTime::kAfterPressure);
  EXPECT_EQ(snapshot->filled_from_solved.max_cell_blocks(), kEightBlocks);
  EXPECT_NE(snapshot->filled_from_solved.data(), nullptr);
  EXPECT_EQ(snapshot->filled_from_solved.run_on(), RunOn::kCpu);
  EXPECT_EQ(
      run_memory.handed_out_bytes(),
      ComputeGridSnapshotBytesWithoutFilledFromSolved() + ComputePieceBytes(kFacePlaces, sizeof(FilledVelocitiesAtFace))
  );
}

TEST(BuildCellsFromParticles, ThreeIngredients_HoldThreePerCellPlace) {
  RunMemory run_memory = BuildCpuRunMemory(kBlockBytes);
  const std::expected<CellsFromParticles, TransferFailure> cells_from_particles =
      BuildCellsFromParticles(RunOn::kCpu, kEightBlocks, 3, run_memory);
  ASSERT_TRUE(cells_from_particles.has_value());
  EXPECT_EQ(cells_from_particles->ingredient_count, 3U);
  EXPECT_EQ(cells_from_particles->ingredient_volume.size(), 1536U);
  EXPECT_EQ(cells_from_particles->mass.max_cell_blocks(), kEightBlocks);
  EXPECT_EQ(cells_from_particles->rest_volume.max_cell_blocks(), kEightBlocks);
  EXPECT_EQ(cells_from_particles->current_volume.max_cell_blocks(), kEightBlocks);
  EXPECT_EQ(cells_from_particles->step_try, 0U);
  const std::size_t expected_bytes =
      3 * ComputePieceBytes(kCellPlaces, sizeof(double)) + ComputePieceBytes(kCellPlaces * 3, sizeof(double));
  EXPECT_EQ(run_memory.handed_out_bytes(), expected_bytes);
}

TEST(BuildCellsFromParticles, NoIngredient_IsBadInput) {
  RunMemory run_memory = BuildCpuRunMemory(kBlockBytes);
  const std::expected<CellsFromParticles, TransferFailure> cells_from_particles =
      BuildCellsFromParticles(RunOn::kCpu, kEightBlocks, 0, run_memory);
  ASSERT_FALSE(cells_from_particles.has_value());
  EXPECT_EQ(cells_from_particles.error().error, TransferError::kBadInput);
  EXPECT_EQ(run_memory.handed_out_bytes(), 0U);
}

// The block holds 256 bytes, the first array of a snapshot needs 15,360.
TEST(BuildGridSnapshot, RunMemoryOnePieceShort_IsOutOfMemory) {
  RunMemory run_memory = BuildCpuRunMemory(256);
  const std::expected<GridSnapshot, TransferFailure> snapshot =
      BuildGridSnapshot(RunOn::kCpu, kEightBlocks, GridTime::kBeforeForces, FilledFromSolved::kNotKept, run_memory);
  ASSERT_FALSE(snapshot.has_value());
  EXPECT_EQ(snapshot.error().error, TransferError::kOutOfMemory);
  EXPECT_EQ(snapshot.error().magnitude, static_cast<double>(kFacePlaces * sizeof(double)));
  EXPECT_EQ(run_memory.handed_out_bytes(), 0U);
}

// A builder that fails on its second piece leaves the first one counted: pieces are never given back.
TEST(BuildGridSnapshot, SecondPieceDoesNotFit_KeepsTheFirstPieceHandedOut) {
  const std::size_t first_piece_bytes = ComputePieceBytes(kFacePlaces, sizeof(double));
  RunMemory run_memory = BuildCpuRunMemory(first_piece_bytes);
  const std::expected<GridSnapshot, TransferFailure> snapshot =
      BuildGridSnapshot(RunOn::kCpu, kEightBlocks, GridTime::kBeforeForces, FilledFromSolved::kNotKept, run_memory);
  ASSERT_FALSE(snapshot.has_value());
  EXPECT_EQ(snapshot.error().error, TransferError::kOutOfMemory);
  EXPECT_EQ(snapshot.error().magnitude, static_cast<double>(kFacePlaces * sizeof(FaceValueKind)));
  EXPECT_EQ(run_memory.handed_out_bytes(), first_piece_bytes);
  EXPECT_EQ(run_memory.live_piece_count(), 0U);
}

TEST(BuildCellsFromParticles, LastPieceDoesNotFit_IsOutOfMemoryWithItsBytes) {
  RunMemory run_memory = BuildCpuRunMemory(3 * ComputePieceBytes(kCellPlaces, sizeof(double)));
  const std::expected<CellsFromParticles, TransferFailure> cells_from_particles =
      BuildCellsFromParticles(RunOn::kCpu, kEightBlocks, 3, run_memory);
  ASSERT_FALSE(cells_from_particles.has_value());
  EXPECT_EQ(cells_from_particles.error().error, TransferError::kOutOfMemory);
  EXPECT_EQ(cells_from_particles.error().magnitude, static_cast<double>(kCellPlaces * 3 * sizeof(double)));
  EXPECT_EQ(run_memory.handed_out_bytes(), 3 * ComputePieceBytes(kCellPlaces, sizeof(double)));
}

// The pieces of a SolidsAtFaces are taken in the order outside_solid, side, solid_velocity: a block that holds only
// the first piece fails on the second, and a builder that took the side piece first would hand out nothing.
TEST(BuildSolidsAtFaces, SecondPieceDoesNotFit_FailsOnSideAfterOutsideSolid) {
  const std::size_t first_piece_bytes = ComputePieceBytes(kFacePlaces, sizeof(std::uint8_t));
  RunMemory run_memory = BuildCpuRunMemory(first_piece_bytes);
  const std::expected<SolidsAtFaces, TransferFailure> solids_at_faces =
      BuildSolidsAtFaces(RunOn::kCpu, kEightBlocks, run_memory);
  ASSERT_FALSE(solids_at_faces.has_value());
  EXPECT_EQ(solids_at_faces.error().error, TransferError::kOutOfMemory);
  EXPECT_EQ(solids_at_faces.error().magnitude, static_cast<double>(kFacePlaces * sizeof(contact::PlateSide)));
  EXPECT_EQ(run_memory.handed_out_bytes(), first_piece_bytes);
}

// The pieces of a GridFromParticles are taken in the order mass, momentum, force, weight_sum, velocity, value_kind,
// sides_reaching: a block that holds the first six fails on the last.
TEST(BuildGridFromParticles, LastPieceDoesNotFit_FailsOnSidesReachingAfterValueKind) {
  const std::size_t first_six_bytes =
      5 * ComputePieceBytes(kFacePlaces, sizeof(double)) + ComputePieceBytes(kFacePlaces, sizeof(FaceValueKind));
  RunMemory run_memory = BuildCpuRunMemory(first_six_bytes);
  const std::expected<GridFromParticles, TransferFailure> grid_from_particles =
      BuildGridFromParticles(RunOn::kCpu, kEightBlocks, run_memory);
  ASSERT_FALSE(grid_from_particles.has_value());
  EXPECT_EQ(grid_from_particles.error().error, TransferError::kOutOfMemory);
  EXPECT_EQ(grid_from_particles.error().magnitude, static_cast<double>(kFacePlaces * sizeof(SidesAtFace)));
  EXPECT_EQ(run_memory.handed_out_bytes(), first_six_bytes);
}

TEST(ToSolidsAtFacesOnProcessor, Built_PointsAtTheThreeArrays) {
  RunMemory run_memory = BuildCpuRunMemory(kBlockBytes);
  std::expected<SolidsAtFaces, TransferFailure> solids_at_faces =
      BuildSolidsAtFaces(RunOn::kCpu, kEightBlocks, run_memory);
  ASSERT_TRUE(solids_at_faces.has_value());
  solids_at_faces->time = 0.25;
  const SolidsAtFacesOnProcessor on_processor = ToSolidsAtFacesOnProcessor(*solids_at_faces);
  EXPECT_EQ(on_processor.outside_solid, solids_at_faces->outside_solid.data());
  EXPECT_EQ(on_processor.side, solids_at_faces->side.data());
  EXPECT_EQ(on_processor.solid_velocity, solids_at_faces->solid_velocity.data());
  EXPECT_NE(on_processor.side, nullptr);
  EXPECT_EQ(on_processor.time, 0.25);
}

TEST(ToGridSnapshotOnProcessor, NotKept_HasNullFilledFromSolved) {
  RunMemory run_memory = BuildCpuRunMemory(kBlockBytes);
  const std::expected<GridSnapshot, TransferFailure> snapshot =
      BuildGridSnapshot(RunOn::kCpu, kEightBlocks, GridTime::kBeforeForces, FilledFromSolved::kNotKept, run_memory);
  ASSERT_TRUE(snapshot.has_value());
  const GridSnapshotOnProcessor on_processor = ToGridSnapshotOnProcessor(*snapshot);
  EXPECT_EQ(on_processor.velocity, snapshot->velocity.data());
  EXPECT_EQ(on_processor.value_kind, snapshot->value_kind.data());
  EXPECT_EQ(on_processor.is_source, snapshot->is_source.data());
  EXPECT_EQ(on_processor.side, snapshot->side.data());
  EXPECT_EQ(on_processor.outside_solid, snapshot->outside_solid.data());
  EXPECT_EQ(on_processor.filled, snapshot->filled.data());
  EXPECT_NE(on_processor.filled, nullptr);
  EXPECT_EQ(on_processor.filled_from_solved, nullptr);
}

TEST(ToGridSnapshotOnProcessor, Kept_PointsAtFilledFromSolved) {
  RunMemory run_memory = BuildCpuRunMemory(kBlockBytes);
  const std::expected<GridSnapshot, TransferFailure> snapshot =
      BuildGridSnapshot(RunOn::kCpu, kEightBlocks, GridTime::kAfterPressure, FilledFromSolved::kKept, run_memory);
  ASSERT_TRUE(snapshot.has_value());
  const GridSnapshotOnProcessor on_processor = ToGridSnapshotOnProcessor(*snapshot);
  EXPECT_NE(on_processor.filled_from_solved, nullptr);
  EXPECT_EQ(on_processor.filled_from_solved, snapshot->filled_from_solved.data());
  EXPECT_NE(on_processor.filled_from_solved, on_processor.filled);
}

}  // namespace
}  // namespace fluidity::transfer
