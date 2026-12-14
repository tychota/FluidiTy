fluidity_add_headers(
  air_pocket_math.h
  air_pockets.h
  air_pockets_gpu.h
  air_pockets_internal.h
  air_pockets_steps.h
  blob_group_totals.h
  block_sums.h
  block_sums_steps.h
  carried_pressure.h
  carried_pressure_gpu.h
  carried_pressure_steps.h
  cell_equation_math.h
  coupled_pieces_steps.h
  coupled_solve_pieces.h
  coupled_solve_steps.h
  distance_to_surface_gpu.h
  distance_to_surface_steps.h
  failure_mapping.h
  flow_imbalance.h
  free_solid_guide_math.h
  geometry_clip_math.h
  geometry_snapshot.h
  geometry_types.h
  label_join_list.h
  label_propagation.h
  liquid_surface.h
  liquid_surface_gpu.h
  liquid_surface_steps.h
  material_boundary.h
  material_boundary_gpu.h
  material_boundary_steps.h
  open_sea.h
  open_sea_math.h
  open_sea_relaxation_gpu.h
  open_sea_relaxation_steps.h
  pressure_buffers.h
  pressure_buffers_access.h
  pressure_equation_types.h
  pressure_equations.h
  pressure_equations_gpu.h
  pressure_equations_steps.h
  pressure_error.h
  pressure_error_message.h
  pressure_ladder.h
  pressure_ladder_gpu.h
  pressure_ladder_steps.h
  pressure_ladder_sweeps.h
  pressure_law.h
  pressure_memory_estimate.h
  pressure_solve.h
  pressure_solve_gpu.h
  pressure_solve_internal.h
  pressure_solve_loop.h
  pressure_solve_steps.h
  pressure_stack_gpu.h
  pressure_status_record.h
  smoothed_distance_math.h
  solve_batches.h
  solve_batches_gpu.h
  solve_batches_internal.h
  solve_batches_steps.h
  solve_pieces_gpu.h
  solve_pieces_steps.h
  surface_tension.h
  viscosity_geometry.h
  volume_correction.h
  volume_correction_gpu.h
  volume_correction_steps.h
)

target_sources(
  fluidity
  PRIVATE
    air_pockets_cpu.cc
    block_sums_cpu.cc
    carried_pressure_cpu.cc
    distance_to_surface_cpu.cc
    geometry_snapshot.cc
    label_join_cpu.cc
    liquid_surface_cpu.cc
    material_boundary_cpu.cc
    open_sea_cpu.cc
    open_sea_relaxation_cpu.cc
    pressure_buffers_cpu.cc
    pressure_equations_cpu.cc
    pressure_error_message.cc
    pressure_ladder_cpu.cc
    pressure_memory_estimate.cc
    pressure_solve_cpu.cc
    snapshot_range_cpu.cc
    solve_batches_cpu.cc
    solve_pieces_cpu.cc
    volume_correction_cpu.cc
)
fluidity_add_gpu_sources(
  air_pockets_gpu.cu
  carried_pressure_gpu.cu
  distance_to_surface_gpu.cu
  liquid_surface_gpu.cu
  material_boundary_gpu.cu
  open_sea_relaxation_gpu.cu
  pressure_equations_gpu.cu
  pressure_ladder_gpu.cu
  pressure_solve_gpu.cu
  pressure_stack_gpu.cu
  solve_batches_gpu.cu
  solve_pieces_gpu.cu
  volume_correction_gpu.cu
)
# ptxas prints the stack frame and the spills of each GPU function for each architecture, so every compile of the file
# with CUDA shows the stack the GPU functions keep against the driver's default (air_pockets_gpu.h,
# carried_pressure_gpu.h, distance_to_surface_gpu.h, liquid_surface_gpu.h, material_boundary_gpu.h,
# open_sea_relaxation_gpu.h, pressure_equations_gpu.h, pressure_ladder_gpu.h, pressure_solve_gpu.h, solve_batches_gpu.h,
# solve_pieces_gpu.h, volume_correction_gpu.h).
# Source properties are seen only in the folder that made the target, so the line names the library's folder.
set_source_files_properties(
  air_pockets_gpu.cu
  carried_pressure_gpu.cu
  distance_to_surface_gpu.cu
  liquid_surface_gpu.cu
  material_boundary_gpu.cu
  open_sea_relaxation_gpu.cu
  pressure_equations_gpu.cu
  pressure_ladder_gpu.cu
  pressure_solve_gpu.cu
  solve_batches_gpu.cu
  solve_pieces_gpu.cu
  volume_correction_gpu.cu
  TARGET_DIRECTORY fluidity
  PROPERTIES COMPILE_OPTIONS "-Xptxas=-v"
)

fluidity_add_test(pressure_failure_mapping_test SOURCES failure_mapping.test.cc LABEL cpu)
fluidity_add_test(pressure_error_message_test SOURCES pressure_error_message.test.cc LABEL cpu)
fluidity_add_test(
  pressure_error_shared_gpu_compile_test
  SOURCES pressure_error.shared.gpu_compile.test.cu
  LABEL no_gpu
)
fluidity_add_test(pressure_geometry_clip_math_test SOURCES geometry_clip_math.test.cc LABEL cpu)
fluidity_add_test(
  pressure_geometry_clip_math_zero_corners_test SOURCES geometry_clip_math.zero_corners.test.cc LABEL cpu
)
fluidity_add_test(pressure_geometry_types_test SOURCES geometry_types.test.cc LABEL cpu)
fluidity_add_test(
  pressure_geometry_snapshot_test SOURCES geometry_snapshot.test.cc LABEL cpu LINKS fluidity_pressure_test_support
)
fluidity_add_test(pressure_viscosity_geometry_test SOURCES viscosity_geometry.test.cc LABEL cpu)
fluidity_add_test(
  pressure_geometry_clip_math_shared_gpu_compile_test
  SOURCES geometry_clip_math.shared.gpu_compile.test.cu
  LABEL no_gpu
)
fluidity_add_test(
  pressure_geometry_types_shared_gpu_compile_test
  SOURCES geometry_types.shared.gpu_compile.test.cu
  LABEL no_gpu
)
fluidity_add_test(
  pressure_viscosity_geometry_shared_gpu_compile_test
  SOURCES viscosity_geometry.shared.gpu_compile.test.cu
  LABEL no_gpu
)
fluidity_add_test(pressure_surface_tension_test SOURCES surface_tension.test.cc LABEL cpu)
fluidity_add_test(
  pressure_surface_tension_shared_gpu_compile_test
  SOURCES surface_tension.shared.gpu_compile.test.cu
  LABEL no_gpu
)
fluidity_add_test(pressure_smoothed_distance_math_test SOURCES smoothed_distance_math.test.cc LABEL cpu)
fluidity_add_test(
  pressure_smoothed_distance_math_shared_gpu_compile_test
  SOURCES smoothed_distance_math.shared.gpu_compile.test.cu
  LABEL no_gpu
)
fluidity_add_test(pressure_law_test SOURCES pressure_law.test.cc LABEL cpu)
fluidity_add_test(
  pressure_law_shared_gpu_compile_test
  SOURCES pressure_law.shared.gpu_compile.test.cu
  LABEL no_gpu
)
fluidity_add_test(pressure_air_pocket_math_test SOURCES air_pocket_math.test.cc LABEL cpu)
fluidity_add_test(
  pressure_air_pocket_math_shared_gpu_compile_test
  SOURCES air_pocket_math.shared.gpu_compile.test.cu
  LABEL no_gpu
)
fluidity_add_test(pressure_label_propagation_test SOURCES label_propagation.test.cc LABEL cpu)
fluidity_add_test(
  pressure_label_propagation_shared_gpu_compile_test
  SOURCES label_propagation.shared.gpu_compile.test.cu
  LABEL no_gpu
)
fluidity_add_test(
  pressure_air_pockets_test SOURCES air_pockets.test.cc LABEL cpu LINKS fluidity_pressure_test_support
)
fluidity_add_test(
  pressure_air_pockets_no_gpu_test
  SOURCES air_pockets.no_gpu.test.cc
  LABEL no_gpu
  LINKS fluidity_pressure_test_support
)
fluidity_add_test(
  pressure_air_pockets_steps_shared_gpu_compile_test
  SOURCES air_pockets_steps.shared.gpu_compile.test.cu
  LABEL no_gpu
)
fluidity_add_test(pressure_cell_equation_math_test SOURCES cell_equation_math.test.cc LABEL cpu)
fluidity_add_test(
  pressure_cell_equation_math_shared_gpu_compile_test
  SOURCES cell_equation_math.shared.gpu_compile.test.cu
  LABEL no_gpu
)
fluidity_add_test(pressure_equation_types_test SOURCES pressure_equation_types.test.cc LABEL cpu)
fluidity_add_test(
  pressure_equation_types_shared_gpu_compile_test
  SOURCES pressure_equation_types.shared.gpu_compile.test.cu
  LABEL no_gpu
)
fluidity_add_test(pressure_free_solid_guide_math_test SOURCES free_solid_guide_math.test.cc LABEL cpu)
fluidity_add_test(
  pressure_free_solid_guide_math_shared_gpu_compile_test
  SOURCES free_solid_guide_math.shared.gpu_compile.test.cu
  LABEL no_gpu
)
fluidity_add_test(pressure_block_sums_test SOURCES block_sums.test.cc LABEL cpu LINKS fluidity_base_testing)
fluidity_add_test(
  pressure_block_sums_shared_gpu_compile_test
  SOURCES block_sums.shared.gpu_compile.test.cu
  LABEL no_gpu
)
fluidity_add_test(
  pressure_open_sea_relaxation_steps_shared_gpu_compile_test
  SOURCES open_sea_relaxation_steps.shared.gpu_compile.test.cu
  LABEL no_gpu
)
fluidity_add_test(
  pressure_distance_to_surface_steps_shared_gpu_compile_test
  SOURCES distance_to_surface_steps.shared.gpu_compile.test.cu
  LABEL no_gpu
)
fluidity_add_test(pressure_open_sea_math_test SOURCES open_sea_math.test.cc LABEL cpu)
fluidity_add_test(
  pressure_open_sea_math_shared_gpu_compile_test
  SOURCES open_sea_math.shared.gpu_compile.test.cu
  LABEL no_gpu
)
fluidity_add_test(pressure_open_sea_test SOURCES open_sea.test.cc LABEL cpu)
fluidity_add_test(
  pressure_open_sea_relaxation_test
  SOURCES open_sea.relaxation.test.cc
  LABEL cpu
  LINKS fluidity_pressure_test_support
)
fluidity_add_test(
  pressure_open_sea_relaxation_no_gpu_test
  SOURCES open_sea.relaxation.no_gpu.test.cc
  LABEL no_gpu
  LINKS fluidity_pressure_test_support
)
fluidity_add_test(
  pressure_liquid_surface_distance_test
  SOURCES liquid_surface.distance.test.cc
  LABEL cpu
  LINKS fluidity_pressure_test_support
)
fluidity_add_test(
  pressure_liquid_surface_test SOURCES liquid_surface.test.cc LABEL cpu LINKS fluidity_pressure_test_support
)
fluidity_add_test(
  pressure_liquid_surface_steps_shared_gpu_compile_test
  SOURCES liquid_surface_steps.shared.gpu_compile.test.cu
  LABEL no_gpu
)
fluidity_add_test(
  pressure_liquid_surface_distance_no_gpu_test
  SOURCES liquid_surface.distance.no_gpu.test.cc
  LABEL no_gpu
  LINKS fluidity_pressure_test_support
)
fluidity_add_test(
  pressure_liquid_surface_no_gpu_test
  SOURCES liquid_surface.no_gpu.test.cc
  LABEL no_gpu
  LINKS fluidity_pressure_test_support
)
fluidity_add_test(
  pressure_material_boundary_test
  SOURCES material_boundary.test.cc
  LABEL cpu
  LINKS fluidity_pressure_test_support
)
fluidity_add_test(
  pressure_material_boundary_no_gpu_test
  SOURCES material_boundary.no_gpu.test.cc
  LABEL no_gpu
  LINKS fluidity_pressure_test_support
)
fluidity_add_test(
  pressure_material_boundary_steps_shared_gpu_compile_test
  SOURCES material_boundary_steps.shared.gpu_compile.test.cu
  LABEL no_gpu
)
fluidity_add_test(
  pressure_equations_test SOURCES pressure_equations.test.cc LABEL cpu LINKS fluidity_pressure_test_support
)
fluidity_add_test(
  pressure_equations_blobs_test
  SOURCES pressure_equations.blobs.test.cc
  LABEL cpu
  LINKS fluidity_pressure_test_support
)
fluidity_add_test(
  pressure_equations_material_faces_test
  SOURCES pressure_equations.material_faces.test.cc
  LABEL cpu
  LINKS fluidity_pressure_test_support
)
fluidity_add_test(
  pressure_equations_sealed_gas_test
  SOURCES pressure_equations.sealed_gas.test.cc
  LABEL cpu
  LINKS fluidity_pressure_test_support
)
fluidity_add_test(
  pressure_equations_no_gpu_test
  SOURCES pressure_equations.no_gpu.test.cc
  LABEL no_gpu
  LINKS fluidity_pressure_test_support
)
fluidity_add_test(
  pressure_equations_steps_shared_gpu_compile_test
  SOURCES pressure_equations_steps.shared.gpu_compile.test.cu
  LABEL no_gpu
)
fluidity_add_test(
  pressure_volume_correction_test
  SOURCES volume_correction.test.cc
  LABEL cpu
  LINKS fluidity_pressure_test_support
)
fluidity_add_test(
  pressure_volume_correction_no_gpu_test
  SOURCES volume_correction.no_gpu.test.cc
  LABEL no_gpu
  LINKS fluidity_pressure_test_support
)
fluidity_add_test(
  pressure_volume_correction_steps_shared_gpu_compile_test
  SOURCES volume_correction_steps.shared.gpu_compile.test.cu
  LABEL no_gpu
)
fluidity_add_test(
  pressure_carried_pressure_test
  SOURCES carried_pressure.test.cc
  LABEL cpu
  LINKS fluidity_pressure_test_support
)
fluidity_add_test(
  pressure_carried_pressure_no_gpu_test
  SOURCES carried_pressure.no_gpu.test.cc
  LABEL no_gpu
  LINKS fluidity_pressure_test_support
)
fluidity_add_test(
  pressure_carried_pressure_steps_shared_gpu_compile_test
  SOURCES carried_pressure_steps.shared.gpu_compile.test.cu
  LABEL no_gpu
)
fluidity_add_test(
  pressure_flow_imbalance_test SOURCES flow_imbalance.test.cc LABEL cpu LINKS fluidity_pressure_test_support
)
fluidity_add_test(
  pressure_flow_imbalance_check_test
  SOURCES flow_imbalance.check.test.cc
  LABEL cpu
  LINKS fluidity_pressure_test_support
)
fluidity_add_test(
  pressure_coupled_solve_pieces_test
  SOURCES coupled_solve_pieces.test.cc
  LABEL cpu
  LINKS fluidity_pressure_test_support
)
fluidity_add_test(
  pressure_coupled_solve_pieces_sealed_gas_test
  SOURCES coupled_solve_pieces.sealed_gas.test.cc
  LABEL cpu
  LINKS fluidity_pressure_test_support
)
fluidity_add_test(
  pressure_coupled_solve_pieces_coupled_velocities_test
  SOURCES coupled_solve_pieces.coupled_velocities.test.cc
  LABEL cpu
  LINKS fluidity_pressure_test_support
)
fluidity_add_test(
  pressure_coupled_solve_pieces_no_gpu_test
  SOURCES coupled_solve_pieces.no_gpu.test.cc
  LABEL no_gpu
  LINKS fluidity_pressure_test_support
)
fluidity_add_test(
  pressure_solve_test SOURCES pressure_solve.test.cc LABEL cpu LINKS fluidity_pressure_test_support
)
fluidity_add_test(
  pressure_solve_coupled_test SOURCES pressure_solve.coupled.test.cc LABEL cpu LINKS fluidity_pressure_test_support
)
fluidity_add_test(
  pressure_solve_no_gpu_test SOURCES pressure_solve.no_gpu.test.cc LABEL no_gpu LINKS fluidity_pressure_test_support
)
fluidity_add_test(
  pressure_solve_coupled_no_gpu_test
  SOURCES pressure_solve.coupled.no_gpu.test.cc
  LABEL no_gpu
  LINKS fluidity_pressure_test_support
)
fluidity_add_test(
  pressure_solve_steps_shared_gpu_compile_test
  SOURCES pressure_solve_steps.shared.gpu_compile.test.cu
  LABEL no_gpu
)
fluidity_add_test(
  pressure_coupled_pieces_steps_shared_gpu_compile_test
  SOURCES coupled_pieces_steps.shared.gpu_compile.test.cu
  LABEL no_gpu
)
fluidity_add_test(
  pressure_coupled_solve_steps_shared_gpu_compile_test
  SOURCES coupled_solve_steps.shared.gpu_compile.test.cu
  LABEL no_gpu
)
fluidity_add_test(
  pressure_solve_pieces_steps_shared_gpu_compile_test
  SOURCES solve_pieces_steps.shared.gpu_compile.test.cu
  LABEL no_gpu
)
fluidity_add_test(
  pressure_ladder_test SOURCES pressure_ladder.test.cc LABEL cpu LINKS fluidity_pressure_test_support
)
fluidity_add_test(
  pressure_ladder_pass_test SOURCES pressure_ladder.pass.test.cc LABEL cpu LINKS fluidity_pressure_test_support
)
fluidity_add_test(
  pressure_ladder_material_faces_test
  SOURCES pressure_ladder.material_faces.test.cc
  LABEL cpu
  LINKS fluidity_pressure_test_support
)
fluidity_add_test(
  pressure_ladder_no_gpu_test SOURCES pressure_ladder.no_gpu.test.cc LABEL no_gpu LINKS fluidity_pressure_test_support
)
fluidity_add_test(
  pressure_ladder_steps_shared_gpu_compile_test
  SOURCES pressure_ladder_steps.shared.gpu_compile.test.cu
  LABEL no_gpu
)
fluidity_add_test(pressure_memory_estimate_test SOURCES pressure_memory_estimate.test.cc LABEL cpu)
fluidity_add_test(
  pressure_memory_estimate_no_gpu_test SOURCES pressure_memory_estimate.no_gpu.test.cc LABEL no_gpu
)
fluidity_add_test(
  pressure_buffers_test SOURCES pressure_buffers.test.cc LABEL cpu LINKS fluidity_pressure_test_support
)
fluidity_add_test(
  pressure_buffers_snapshot_range_test
  SOURCES pressure_buffers.snapshot_range.test.cc
  LABEL cpu
  LINKS fluidity_pressure_test_support
)
fluidity_add_test(
  pressure_solve_batches_test SOURCES solve_batches.test.cc LABEL cpu LINKS fluidity_pressure_test_support
)
fluidity_add_test(
  pressure_solve_batches_label_join_test
  SOURCES solve_batches.label_join.test.cc
  LABEL cpu
  LINKS fluidity_pressure_test_support
)
fluidity_add_test(pressure_label_join_list_test SOURCES label_join_list.test.cc LABEL cpu)
fluidity_add_test(
  pressure_solve_batches_no_gpu_test
  SOURCES solve_batches.no_gpu.test.cc
  LABEL no_gpu
  LINKS fluidity_pressure_test_support
)
fluidity_add_test(
  pressure_solve_batches_copies_functional_test
  SOURCES solve_batches.copies.test.cc
  LABEL cpu
  TIER functional
  LINKS fluidity_pressure_test_support
)
fluidity_add_test(pressure_solve_batches_steps_test SOURCES solve_batches_steps.test.cc LABEL cpu)
fluidity_add_test(
  pressure_solve_batches_steps_shared_gpu_compile_test
  SOURCES solve_batches_steps.shared.gpu_compile.test.cu
  LABEL no_gpu
)
fluidity_add_test(pressure_status_record_test SOURCES pressure_status_record.test.cc LABEL cpu)
fluidity_add_test(
  pressure_status_record_shared_gpu_compile_test
  SOURCES pressure_status_record.shared.gpu_compile.test.cu
  LABEL no_gpu
)

# Test-only: the grids, particles, held buffers and field words that the tests of this module share. Never linked by the
# library.
fluidity_add_test_library(
  fluidity_pressure_test_support
  SOURCES
  testing/air_pockets_scenes.cc
  testing/batch_cut_reference.cc
  testing/blob_scenes.cc
  testing/box_scenes.cc
  testing/coupled_scenes.cc
  testing/carried_pressure_scenes.cc
  testing/corner_places_reference.cc
  testing/coupling_scene_steps.cc
  testing/curvature_cells_reference.cc
  testing/distance_to_surface_scenes.cc
  testing/drop_scenes.cc
  testing/gas_and_layer_scenes.cc
  testing/gpu_equation_mirror.cc
  testing/ladder_scenes.cc
  testing/label_join_reference.cc
  testing/layered_step_scenes.cc
  testing/liquid_surface_scenes.cc
  testing/material_boundary_scenes.cc
  testing/one_piece_scenes.cc
  testing/open_sea_relaxation_scenes.cc
  testing/pressure_scenes.cc
  testing/scene_runs.cc
  testing/sealed_gas_box_scene.cc
  testing/snow_layer_scene.cc
  testing/snapshot_mark_reference.cc
  testing/volume_correction_scenes.cc
  LINKS
  fluidity_particles_test_support
  fluidity_grid_testing
  fluidity_base_testing
)
fluidity_add_test(
  pressure_scenes_test SOURCES testing/pressure_scenes.test.cc LABEL cpu LINKS fluidity_pressure_test_support
)
fluidity_add_test(
  pressure_batch_cut_reference_test
  SOURCES testing/batch_cut_reference.test.cc
  LABEL cpu
  LINKS fluidity_pressure_test_support
)
fluidity_add_test(
  pressure_label_join_reference_test
  SOURCES testing/label_join_reference.test.cc
  LABEL cpu
  LINKS fluidity_pressure_test_support
)
fluidity_add_test(
  pressure_snapshot_mark_reference_test
  SOURCES testing/snapshot_mark_reference.test.cc
  LABEL cpu
  LINKS fluidity_pressure_test_support
)
fluidity_add_test(
  pressure_corner_places_reference_test
  SOURCES testing/corner_places_reference.test.cc
  LABEL cpu
  LINKS fluidity_pressure_test_support
)
fluidity_add_test(
  pressure_coupling_scene_steps_test
  SOURCES testing/coupling_scene_steps.test.cc
  LABEL cpu
  LINKS fluidity_pressure_test_support
)
fluidity_add_test(
  pressure_curvature_cells_reference_test
  SOURCES testing/curvature_cells_reference.test.cc
  LABEL cpu
  LINKS fluidity_pressure_test_support
)
