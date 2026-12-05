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

fluidity_add_test(
  cell_eighths_on_random_fields_functional_test
  SOURCES
  cell_eighths_on_random_fields.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_particles_test_support
)
