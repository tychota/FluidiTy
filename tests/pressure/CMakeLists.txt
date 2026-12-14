# Functional tests of the pressure module, one file each.

fluidity_add_test(
  air_pockets_on_gpu_functional_test
  SOURCES
  air_pockets_on_gpu.test.cc
  LABEL
  gpu
  TIER
  functional
  LINKS
  fluidity_pressure_test_support
)

fluidity_add_test(
  air_pockets_steps_in_every_thread_order_functional_test
  SOURCES
  air_pockets_steps_in_every_thread_order.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_pressure_test_support
)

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
  coupled_pieces_on_gpu_functional_test
  SOURCES
  coupled_pieces_on_gpu.test.cc
  LABEL
  gpu
  TIER
  functional
  LINKS
  fluidity_pressure_test_support
)

fluidity_add_test(
  coupled_pieces_steps_in_every_thread_order_functional_test
  SOURCES
  coupled_pieces_steps_in_every_thread_order.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_pressure_test_support
)

fluidity_add_test(
  coupled_solve_on_gpu_functional_test
  SOURCES
  coupled_solve_on_gpu.test.cc
  LABEL
  gpu
  TIER
  functional
  LINKS
  fluidity_pressure_test_support
)

fluidity_add_test(
  coupled_solve_steps_in_every_thread_order_functional_test
  SOURCES
  coupled_solve_steps_in_every_thread_order.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_pressure_test_support
)

fluidity_add_test(
  dry_sliver_beside_wall_functional_test
  SOURCES
  dry_sliver_beside_wall.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_pressure_test_support
)

# Known-open physics (docs/known-open-physics.md): the disabled test runs as an entry of its own and must fail. The
# passing tests of the same program (the scene builds and solves, no wall cell reads air) guard the scene build, since a
# scene that failed to build would also make this entry fail.
if(BUILD_TESTING)
  add_test(
    NAME DrySliverBesideWall.DeepCellsBesideTheWall_AreWithinOnePercentOfHydrostatic_KnownOpen
    COMMAND
      dry_sliver_beside_wall_functional_test
      --gtest_filter=DrySliverBesideWall.DISABLED_DeepCellsBesideTheWall_AreWithinOnePercentOfHydrostatic_KnownOpen
      --gtest_also_run_disabled_tests
  )
  set_tests_properties(
    DrySliverBesideWall.DeepCellsBesideTheWall_AreWithinOnePercentOfHydrostatic_KnownOpen
    PROPERTIES
      WILL_FAIL TRUE
      LABELS "cpu;pressure;functional;known_open"
      TIMEOUT ${FLUIDITY_FUNCTIONAL_TEST_TIMEOUT_SECONDS}
  )

  add_test(
    NAME ThinAirLayerUnderLid.LidOverTheWholeTop_PressureAtDepthIsWithinFivePercent_KnownOpen
    COMMAND
      dry_sliver_beside_wall_functional_test
      --gtest_filter=ThinAirLayerUnderLid.DISABLED_LidOverTheWholeTop_PressureAtDepthIsWithinFivePercent_KnownOpen
      --gtest_also_run_disabled_tests
  )
  set_tests_properties(
    ThinAirLayerUnderLid.LidOverTheWholeTop_PressureAtDepthIsWithinFivePercent_KnownOpen
    PROPERTIES
      WILL_FAIL TRUE
      LABELS "cpu;pressure;functional;known_open"
      TIMEOUT ${FLUIDITY_FUNCTIONAL_TEST_TIMEOUT_SECONDS}
  )
endif()

fluidity_add_test(
  batch_cut_on_random_grids_functional_test
  SOURCES
  batch_cut_on_random_grids.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_pressure_test_support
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
  dense_reference_functional_test
  SOURCES
  dense_reference.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_pressure_test_support
)
# The cases the exact reference wrote (reference/pressure/dense_cell_equations.py).
target_compile_definitions(
  dense_reference_functional_test
  PRIVATE
    FLUIDITY_DENSE_CELL_EQUATIONS_CASES_PATH="${CMAKE_CURRENT_SOURCE_DIR}/data/dense_cell_equations_cases.txt"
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
  equations_symmetric_and_positive_functional_test
  SOURCES
  equations_symmetric_and_positive.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_pressure_test_support
)

fluidity_add_test(
  ladder_steps_in_every_thread_order_functional_test
  SOURCES
  ladder_steps_in_every_thread_order.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_pressure_test_support
)

fluidity_add_test(
  ladder_on_gpu_functional_test
  SOURCES
  ladder_on_gpu.test.cc
  LABEL
  gpu
  TIER
  functional
  LINKS
  fluidity_pressure_test_support
)

fluidity_add_test(
  ladder_on_random_grids_functional_test
  SOURCES
  ladder_on_random_grids.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_pressure_test_support
)

fluidity_add_test(
  ladder_preconditioner_functional_test
  SOURCES
  ladder_preconditioner.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_pressure_test_support
)

fluidity_add_test(
  liquid_surface_curvature_functional_test
  SOURCES
  liquid_surface_curvature.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_pressure_test_support
)

fluidity_add_test(
  liquid_surface_geometry_functional_test
  SOURCES
  liquid_surface_geometry.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_pressure_test_support
)

fluidity_add_test(
  liquid_surface_steps_in_every_thread_order_functional_test
  SOURCES
  liquid_surface_steps_in_every_thread_order.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_pressure_test_support
)

fluidity_add_test(
  liquid_surface_on_gpu_functional_test
  SOURCES
  liquid_surface_on_gpu.test.cc
  LABEL
  gpu
  TIER
  functional
  LINKS
  fluidity_pressure_test_support
)

fluidity_add_test(
  material_boundary_on_gpu_functional_test
  SOURCES
  material_boundary_on_gpu.test.cc
  LABEL
  gpu
  TIER
  functional
  LINKS
  fluidity_pressure_test_support
)

fluidity_add_test(
  material_boundary_shapes_functional_test
  SOURCES
  material_boundary_shapes.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_pressure_test_support
)

fluidity_add_test(
  material_boundary_steps_in_every_thread_order_functional_test
  SOURCES
  material_boundary_steps_in_every_thread_order.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_pressure_test_support
)

fluidity_add_test(
  pressure_equations_on_gpu_functional_test
  SOURCES
  pressure_equations_on_gpu.test.cc
  LABEL
  gpu
  TIER
  functional
  LINKS
  fluidity_pressure_test_support
)

fluidity_add_test(
  pressure_equations_steps_in_every_thread_order_functional_test
  SOURCES
  pressure_equations_steps_in_every_thread_order.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_pressure_test_support
)

fluidity_add_test(
  pressure_main_comparison_functional_test
  SOURCES
  pressure_main_comparison.test.cc
  LABEL
  cpu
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

fluidity_add_test(
  volume_correction_steps_in_every_thread_order_functional_test
  SOURCES
  volume_correction_steps_in_every_thread_order.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_pressure_test_support
)

fluidity_add_test(
  volume_correction_on_gpu_functional_test
  SOURCES
  volume_correction_on_gpu.test.cc
  LABEL
  gpu
  TIER
  functional
  LINKS
  fluidity_pressure_test_support
)

fluidity_add_test(
  carried_pressure_steps_in_every_thread_order_functional_test
  SOURCES
  carried_pressure_steps_in_every_thread_order.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_pressure_test_support
)

fluidity_add_test(
  carried_pressure_on_gpu_functional_test
  SOURCES
  carried_pressure_on_gpu.test.cc
  LABEL
  gpu
  TIER
  functional
  LINKS
  fluidity_pressure_test_support
)

fluidity_add_test(
  solve_batches_steps_in_every_thread_order_functional_test
  SOURCES
  solve_batches_steps_in_every_thread_order.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_pressure_test_support
)

fluidity_add_test(
  solve_batches_on_gpu_functional_test
  SOURCES
  solve_batches_on_gpu.test.cc
  LABEL
  gpu
  TIER
  functional
  LINKS
  fluidity_pressure_test_support
)

fluidity_add_test(
  solve_pieces_steps_in_every_thread_order_functional_test
  SOURCES
  solve_pieces_steps_in_every_thread_order.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_pressure_test_support
)

fluidity_add_test(
  snapshot_range_pieces_functional_test
  SOURCES
  snapshot_range_pieces.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_pressure_test_support
)

fluidity_add_test(
  solve_pieces_on_gpu_functional_test
  SOURCES
  solve_pieces_on_gpu.test.cc
  LABEL
  gpu
  TIER
  functional
  LINKS
  fluidity_pressure_test_support
)

fluidity_add_test(
  pressure_solve_steps_in_every_thread_order_functional_test
  SOURCES
  pressure_solve_steps_in_every_thread_order.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_pressure_test_support
)

fluidity_add_test(
  pressure_solve_on_gpu_functional_test
  SOURCES
  pressure_solve_on_gpu.test.cc
  LABEL
  gpu
  TIER
  functional
  LINKS
  fluidity_pressure_test_support
)

fluidity_add_test(
  pressure_stack_on_gpu_functional_test
  SOURCES
  pressure_stack_on_gpu.test.cc
  LABEL
  gpu
  TIER
  functional
  LINKS
  fluidity_pressure_test_support
)

fluidity_add_test(
  pressure_solve_cases_functional_test
  SOURCES
  pressure_solve_cases.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_pressure_test_support
)

fluidity_add_test(
  pressure_scenes_blobs_functional_test
  SOURCES
  pressure_scenes_blobs.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_pressure_test_support
)

fluidity_add_test(
  pressure_scenes_gas_and_two_liquids_functional_test
  SOURCES
  pressure_scenes_gas_and_two_liquids.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_pressure_test_support
)

fluidity_add_test(
  pressure_scenes_on_gpu_functional_test
  SOURCES
  pressure_scenes_on_gpu.test.cc
  LABEL
  gpu
  TIER
  functional
  LINKS
  fluidity_pressure_test_support
)

fluidity_add_test(
  pressure_scenes_one_piece_functional_test
  SOURCES
  pressure_scenes_one_piece.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_pressure_test_support
)

fluidity_add_test(
  sealed_gas_scenes_functional_test
  SOURCES
  sealed_gas_scenes.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_pressure_test_support
)

fluidity_add_test(
  snow_layer_scenes_functional_test
  SOURCES
  snow_layer_scenes.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_pressure_test_support
)

fluidity_add_test(
  pressure_scenes_repeat_functional_test
  SOURCES
  pressure_scenes_repeat.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_pressure_test_support
)

fluidity_add_test(
  two_liquids_over_steps_functional_test
  SOURCES
  two_liquids_over_steps.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_pressure_test_support
)

# Known-open physics (docs/known-open-physics.md): the disabled test runs as an entry of its own and must fail.
if(BUILD_TESTING)
  add_test(
    NAME PressureScenesOnePiece.DrivenSolidReceivingVolume_KnownOpen
    COMMAND
      pressure_scenes_one_piece_functional_test
      --gtest_filter=PressureScenesOnePiece.DISABLED_DrivenSolidReceivingVolume_KnownOpen
      --gtest_also_run_disabled_tests
  )
  set_tests_properties(
    PressureScenesOnePiece.DrivenSolidReceivingVolume_KnownOpen
    PROPERTIES
      WILL_FAIL TRUE
      LABELS "cpu;pressure;functional;known_open"
      TIMEOUT ${FLUIDITY_FUNCTIONAL_TEST_TIMEOUT_SECONDS}
  )
endif()

fluidity_add_test(
  liquid_surface_at_closed_walls_functional_test
  SOURCES
  liquid_surface_at_closed_walls.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_pressure_test_support
)

fluidity_add_test(
  smoothed_distance_functional_test
  SOURCES
  smoothed_distance.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_pressure_test_support
)

fluidity_add_test(
  validity_marks_across_stages_functional_test
  SOURCES
  validity_marks_across_stages.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_pressure_test_support
)

fluidity_add_test(
  pockets_and_boundaries_in_batches_functional_test
  SOURCES
  pockets_and_boundaries_in_batches.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_pressure_test_support
)

fluidity_add_test(
  equations_in_batches_on_gpu_functional_test
  SOURCES
  equations_in_batches_on_gpu.test.cc
  LABEL
  gpu
  TIER
  functional
  LINKS
  fluidity_pressure_test_support
)

fluidity_add_test(
  equations_in_batches_functional_test
  SOURCES
  equations_in_batches.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_pressure_test_support
)

fluidity_add_test(
  ladder_in_batches_functional_test
  SOURCES
  ladder_in_batches.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_pressure_test_support
)

fluidity_add_test(
  pressure_solve_in_batches_functional_test
  SOURCES
  pressure_solve_in_batches.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_pressure_test_support
)

fluidity_add_test(
  batched_scenes_functional_test
  SOURCES
  batched_scenes.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_pressure_test_support
)

fluidity_add_test(
  coupled_scenes_in_batches_functional_test
  SOURCES
  coupled_scenes_in_batches.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_pressure_test_support
)

fluidity_add_test(
  pieces_in_batches_functional_test
  SOURCES
  pieces_in_batches.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_pressure_test_support
)
