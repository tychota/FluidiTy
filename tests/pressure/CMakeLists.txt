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

fluidity_add_test(
  curvature_cells_on_random_grids_functional_test
  SOURCES
  curvature_cells_on_random_grids.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_pressure_test_support
)

fluidity_add_test(
  distance_to_surface_sets_functional_test
  SOURCES
  distance_to_surface_sets.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_pressure_test_support
)

fluidity_add_test(
  distance_to_surface_steps_in_every_thread_order_functional_test
  SOURCES
  distance_to_surface_steps_in_every_thread_order.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_pressure_test_support
)

fluidity_add_test(
  distance_to_surface_on_gpu_functional_test
  SOURCES
  distance_to_surface_on_gpu.test.cc
  LABEL
  gpu
  TIER
  functional
  LINKS
  fluidity_pressure_test_support
)

fluidity_add_test(
  open_sea_relaxation_steps_in_every_thread_order_functional_test
  SOURCES
  open_sea_relaxation_steps_in_every_thread_order.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_pressure_test_support
)

fluidity_add_test(
  open_sea_relaxation_on_gpu_functional_test
  SOURCES
  open_sea_relaxation_on_gpu.test.cc
  LABEL
  gpu
  TIER
  functional
  LINKS
  fluidity_pressure_test_support
)
