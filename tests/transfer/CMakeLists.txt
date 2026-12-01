# Functional tests of the transfer module, one file each.

fluidity_add_test(
  fits_against_exact_reference_functional_test
  SOURCES
  fits_against_exact_reference.test.cc
  LABEL
  cpu
  TIER
  functional
)
# The cases the exact reference wrote (reference/transfer/least_squares.py).
target_compile_definitions(
  fits_against_exact_reference_functional_test
  PRIVATE
    FLUIDITY_LEAST_SQUARES_CASES_PATH="${CMAKE_CURRENT_SOURCE_DIR}/data/least_squares_cases.txt"
)

fluidity_add_test(
  face_sums_against_visit_reference_functional_test
  SOURCES
  face_sums_against_visit_reference.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_transfer_test_support
)

fluidity_add_test(
  grid_to_particles_values_functional_test
  SOURCES
  grid_to_particles_values.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_transfer_test_support
)

fluidity_add_test(
  particles_to_grid_values_functional_test
  SOURCES
  particles_to_grid_values.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_transfer_test_support
)

fluidity_add_test(
  particles_to_grid_orders_and_failures_functional_test
  SOURCES
  particles_to_grid_orders_and_failures.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_transfer_test_support
)

fluidity_add_test(
  particles_to_grid_in_batches_functional_test
  SOURCES
  particles_to_grid_in_batches.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_transfer_test_support
)

fluidity_add_test(
  grid_snapshot_fills_functional_test
  SOURCES
  grid_snapshot_fills.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_transfer_test_support
)

fluidity_add_test(
  particles_to_grid_steps_in_every_thread_order_functional_test
  SOURCES
  particles_to_grid_steps_in_every_thread_order.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_transfer_test_support
)

fluidity_add_test(
  particles_to_grid_on_gpu_functional_test
  SOURCES
  particles_to_grid_on_gpu.test.cc
  LABEL
  gpu
  TIER
  functional
  LINKS
  fluidity_transfer_test_support
)

fluidity_add_test(
  grid_snapshot_steps_in_every_thread_order_functional_test
  SOURCES
  grid_snapshot_steps_in_every_thread_order.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_transfer_test_support
)

fluidity_add_test(
  grid_snapshot_on_gpu_functional_test
  SOURCES
  grid_snapshot_on_gpu.test.cc
  LABEL
  gpu
  TIER
  functional
  LINKS
  fluidity_transfer_test_support
)
