# Functional tests of the pressure module, one file each.

fluidity_add_test(
  blocked_corner_areas_on_random_corners_functional_test
  SOURCES
  blocked_corner_areas_on_random_corners.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_particles_test_support
)
