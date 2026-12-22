# Functional tests of the viscosity module, one file each.

fluidity_add_test(
  nearby_face_positions_functional_test
  SOURCES
  nearby_face_positions.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_viscosity_test_support
)
