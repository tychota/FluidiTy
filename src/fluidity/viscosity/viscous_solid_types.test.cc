#include "fluidity/viscosity/viscous_solid_types.h"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "fluidity/base/mat3.h"
#include "fluidity/base/vec3.h"
#include "fluidity/grid/grid_ids.h"

namespace fluidity::viscosity {
namespace {

TEST(ViscousMaterialFace, Layout_Is48BytesWithPaddingAfterTheBlockingIndexOnly) {
  EXPECT_EQ(sizeof(ViscousMaterialFace), 48U);
  EXPECT_EQ(offsetof(ViscousMaterialFace, face_piece_index), 0U);
  EXPECT_EQ(offsetof(ViscousMaterialFace, material_set), 4U);
  EXPECT_EQ(offsetof(ViscousMaterialFace, face_mass), 8U);
  EXPECT_EQ(offsetof(ViscousMaterialFace, velocity_before_pressure), 16U);
  EXPECT_EQ(offsetof(ViscousMaterialFace, blocking_face_index), 24U);
  // The blocking index ends at 28: 4 bytes of padding, then the two doubles up to the end.
  EXPECT_EQ(offsetof(ViscousMaterialFace, blocking_face_index) + sizeof(std::uint32_t), 28U);
  EXPECT_EQ(offsetof(ViscousMaterialFace, blocked_area), 32U);
  EXPECT_EQ(offsetof(ViscousMaterialFace, coverage_volume_rate), 40U);
  EXPECT_EQ(offsetof(ViscousMaterialFace, coverage_volume_rate) + sizeof(double), 48U);
  EXPECT_TRUE(std::is_trivially_copyable_v<ViscousMaterialFace>);
  EXPECT_TRUE(std::is_standard_layout_v<ViscousMaterialFace>);
}

TEST(ViscousMaterialFace, Default_HasNoFaceOrBlockingFace) {
  const ViscousMaterialFace face;
  EXPECT_EQ(face.face_piece_index.value, grid::kNoIndex);
  EXPECT_EQ(face.material_set, 0U);
  EXPECT_EQ(face.face_mass, 0.0);
  EXPECT_EQ(face.velocity_before_pressure, 0.0);
  EXPECT_EQ(face.blocking_face_index, kNoBlockingFace);
  EXPECT_EQ(face.blocked_area, 0.0);
  EXPECT_EQ(face.coverage_volume_rate, 0.0);
  EXPECT_EQ(kNoBlockingFace, 0xFFFFFFFFU);
}

TEST(FreeSolidForViscousSolve, Layout_Is112BytesWithTailPaddingOnly) {
  EXPECT_EQ(sizeof(FreeSolidForViscousSolve), 112U);
  EXPECT_EQ(offsetof(FreeSolidForViscousSolve, mass), 0U);
  EXPECT_EQ(offsetof(FreeSolidForViscousSolve, inertia_at_start), 8U);
  EXPECT_EQ(offsetof(FreeSolidForViscousSolve, origin_at_start), 80U);
  EXPECT_EQ(offsetof(FreeSolidForViscousSolve, solid_entry), 104U);
  // A Mat3 is 9 doubles and a Vec3 is 3: each field starts where the one before it ends.
  EXPECT_EQ(offsetof(FreeSolidForViscousSolve, mass) + sizeof(double), 8U);
  EXPECT_EQ(offsetof(FreeSolidForViscousSolve, inertia_at_start) + sizeof(Mat3), 80U);
  EXPECT_EQ(offsetof(FreeSolidForViscousSolve, origin_at_start) + sizeof(Vec3), 104U);
  EXPECT_EQ(offsetof(FreeSolidForViscousSolve, solid_entry) + sizeof(std::uint32_t), 108U);
  EXPECT_TRUE(std::is_trivially_copyable_v<FreeSolidForViscousSolve>);
  EXPECT_TRUE(std::is_standard_layout_v<FreeSolidForViscousSolve>);
}

TEST(FreeSolidForViscousSolve, Default_IsAllZero) {
  const FreeSolidForViscousSolve solid;
  EXPECT_EQ(solid.mass, 0.0);
  EXPECT_EQ(solid.inertia_at_start.xx, 0.0);
  EXPECT_EQ(solid.inertia_at_start.zz, 0.0);
  EXPECT_EQ(solid.origin_at_start.x, 0.0);
  EXPECT_EQ(solid.origin_at_start.z, 0.0);
  EXPECT_EQ(solid.solid_entry, 0U);
}

TEST(ViscousPushOnSolid, Layout_Is48BytesWithNoPadding) {
  EXPECT_EQ(sizeof(ViscousPushOnSolid), 48U);
  EXPECT_EQ(offsetof(ViscousPushOnSolid, push), 0U);
  EXPECT_EQ(offsetof(ViscousPushOnSolid, turning_push), 24U);
  EXPECT_EQ(offsetof(ViscousPushOnSolid, turning_push) + sizeof(Vec3), sizeof(ViscousPushOnSolid));
  EXPECT_TRUE(std::is_trivially_copyable_v<ViscousPushOnSolid>);
  const ViscousPushOnSolid push_on_solid;
  EXPECT_EQ(push_on_solid.push.x, 0.0);
  EXPECT_EQ(push_on_solid.turning_push.z, 0.0);
}

}  // namespace
}  // namespace fluidity::viscosity
