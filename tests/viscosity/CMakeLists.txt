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

fluidity_add_test(
  fitted_change_reference_functional_test
  SOURCES
  fitted_change_reference.test.cc
  LABEL
  cpu
  TIER
  functional
)
# The cases the exact reference wrote (reference/viscosity/fitted_change.py).
target_compile_definitions(
  fitted_change_reference_functional_test
  PRIVATE
    FLUIDITY_FITTED_CHANGE_CASES_PATH="${CMAKE_CURRENT_SOURCE_DIR}/data/fitted_change_cases.txt"
)

fluidity_add_test(
  viscosity_scenes_functional_test
  SOURCES
  viscosity_scenes.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_viscosity_test_support
)

fluidity_add_test(
  rate_point_sets_functional_test
  SOURCES
  rate_point_sets.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_viscosity_test_support
)

fluidity_add_test(
  edge_rules_functional_test
  SOURCES
  edge_rules.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_viscosity_test_support
)
target_compile_definitions(
  edge_rules_functional_test
  PRIVATE
    FLUIDITY_EDGE_RULE_CASES_PATH="${CMAKE_SOURCE_DIR}/tests/viscosity/data/edge_rule_cases.txt"
)

fluidity_add_test(
  rate_points_stretch_functional_test
  SOURCES
  rate_points_stretch.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_viscosity_test_support
)

fluidity_add_test(
  rate_points_shear_functional_test
  SOURCES
  rate_points_shear.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_viscosity_test_support
)

fluidity_add_test(
  rate_points_solids_functional_test
  SOURCES
  rate_points_solids.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_viscosity_test_support
)

fluidity_add_test(
  rate_points_fitted_functional_test
  SOURCES
  rate_points_fitted.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_viscosity_test_support
)

fluidity_add_test(
  passes_symmetric_functional_test
  SOURCES
  passes_symmetric.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_viscosity_test_support
)

fluidity_add_test(
  operator_with_solids_functional_test
  SOURCES
  operator_with_solids.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_viscosity_test_support
)

fluidity_add_test(
  rate_points_steps_in_every_thread_order_functional_test
  SOURCES
  rate_points_steps_in_every_thread_order.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_viscosity_test_support
)

fluidity_add_test(
  rate_points_on_gpu_functional_test
  SOURCES
  rate_points_on_gpu.test.cc
  LABEL
  gpu
  TIER
  functional
  LINKS
  fluidity_viscosity_test_support
)

fluidity_add_test(
  velocity_solve_steps_in_every_thread_order_functional_test
  SOURCES
  velocity_solve_steps_in_every_thread_order.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_viscosity_test_support
)

fluidity_add_test(
  solve_viscosity_and_pressure_steps_in_every_thread_order_functional_test
  SOURCES
  solve_viscosity_and_pressure_steps_in_every_thread_order.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_viscosity_test_support
)

fluidity_add_test(
  viscosity_passes_steps_in_every_thread_order_functional_test
  SOURCES
  viscosity_passes_steps_in_every_thread_order.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_viscosity_test_support
)

fluidity_add_test(
  viscous_push_steps_in_every_thread_order_functional_test
  SOURCES
  viscous_push_steps_in_every_thread_order.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_viscosity_test_support
)

fluidity_add_test(
  viscous_push_on_gpu_functional_test
  SOURCES
  viscous_push_on_gpu.test.cc
  LABEL
  gpu
  TIER
  functional
  LINKS
  fluidity_viscosity_test_support
)

fluidity_add_test(
  velocity_solve_on_gpu_functional_test
  SOURCES
  velocity_solve_on_gpu.test.cc
  LABEL
  gpu
  TIER
  functional
  LINKS
  fluidity_viscosity_test_support
)

fluidity_add_test(
  solve_viscosity_and_pressure_on_gpu_functional_test
  SOURCES
  solve_viscosity_and_pressure_on_gpu.test.cc
  LABEL
  gpu
  TIER
  functional
  LINKS
  fluidity_viscosity_test_support
)

fluidity_add_test(
  viscosity_passes_on_gpu_functional_test
  SOURCES
  viscosity_passes_on_gpu.test.cc
  LABEL
  gpu
  TIER
  functional
  LINKS
  fluidity_viscosity_test_support
)

fluidity_add_test(
  viscosity_stack_on_gpu_functional_test
  SOURCES
  viscosity_stack_on_gpu.test.cc
  LABEL
  gpu
  TIER
  functional
  LINKS
  fluidity_viscosity_test_support
)

# The room of the GPU runs' equation twins, built on the CPU: no GPU needed.
fluidity_add_test(
  gpu_run_room_functional_test
  SOURCES
  gpu_run_room.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_viscosity_test_support
)

fluidity_add_test(
  viscosity_scenes_on_gpu_functional_test
  SOURCES
  viscosity_scenes_on_gpu.test.cc
  LABEL
  gpu
  TIER
  functional
  LINKS
  fluidity_viscosity_test_support
)

fluidity_add_test(
  repeat_runs_on_gpu_functional_test
  SOURCES
  repeat_runs_on_gpu.test.cc
  LABEL
  gpu
  TIER
  functional
  LINKS
  fluidity_viscosity_test_support
)

fluidity_add_test(
  syrup_sizing_on_gpu_functional_test
  SOURCES
  syrup_sizing_on_gpu.test.cc
  LABEL
  gpu
  TIER
  functional
  LINKS
  fluidity_viscosity_test_support
)

# The design sizes run many steps of scenes of up to a million cells, so these two programs get 4 hours in place of the
# default time of a functional test.
foreach(long_gpu_test viscosity_scenes_on_gpu_functional_test syrup_sizing_on_gpu_functional_test)
  if(TEST ${long_gpu_test})
    set_tests_properties(${long_gpu_test} PROPERTIES TIMEOUT 14400)
  endif()
endforeach()

fluidity_add_test(
  joint_solve_functional_test
  SOURCES
  joint_solve.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_viscosity_test_support
)
target_compile_definitions(
  joint_solve_functional_test
  PRIVATE
    FLUIDITY_JOINT_SOLVE_WORDS_PATH="${CMAKE_SOURCE_DIR}/tests/viscosity/data/joint_solve_uncoupled_words.txt"
)

fluidity_add_test(
  inclined_solid_functional_test
  SOURCES
  inclined_solid.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_viscosity_test_support
)

fluidity_add_test(
  driven_solid_functional_test
  SOURCES
  driven_solid.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_viscosity_test_support
)

fluidity_add_test(
  round_solid_scenes_functional_test
  SOURCES
  round_solid_scenes.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_viscosity_test_support
)

fluidity_add_test(
  size_change_functional_test
  SOURCES
  size_change.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_viscosity_test_support
)

fluidity_add_test(
  analytic_scenes_functional_test
  SOURCES
  analytic_scenes.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_viscosity_test_support
)

# Known-open physics (docs/known-open-physics.md): the disabled test runs as an entry of its own and must fail. The
# passing tests of the same program guard the scene build, since a scene that failed to build would also make this
# entry fail.
if(BUILD_TESTING)
  add_test(
    NAME AnalyticScenes.SticksToSolids_SizeChangeChannelKeepsTheLinearProfile_KnownOpen
    COMMAND
      analytic_scenes_functional_test
      --gtest_filter=AnalyticScenes.DISABLED_SticksToSolids_SizeChangeChannelKeepsTheLinearProfile_KnownOpen
      --gtest_also_run_disabled_tests
  )
  set_tests_properties(
    AnalyticScenes.SticksToSolids_SizeChangeChannelKeepsTheLinearProfile_KnownOpen
    PROPERTIES
      WILL_FAIL TRUE
      LABELS "cpu;viscosity;functional;known_open"
      TIMEOUT ${FLUIDITY_FUNCTIONAL_TEST_TIMEOUT_SECONDS}
  )

  add_test(
    NAME AnalyticScenes.LinearShearSizeChange_ForceAtRatio1000N16_KnownOpen
    COMMAND
      analytic_scenes_functional_test
      --gtest_filter=AnalyticScenes.DISABLED_LinearShearSizeChange_ForceAtRatio1000N16_KnownOpen
      --gtest_also_run_disabled_tests
  )
  set_tests_properties(
    AnalyticScenes.LinearShearSizeChange_ForceAtRatio1000N16_KnownOpen
    PROPERTIES
      WILL_FAIL TRUE
      LABELS "cpu;viscosity;functional;known_open"
      TIMEOUT ${FLUIDITY_FUNCTIONAL_TEST_TIMEOUT_SECONDS}
  )

  add_test(
    NAME AnalyticScenes.LinearShearSizeChange_LongChannelForceAtRatio1000N16_KnownOpen
    COMMAND
      analytic_scenes_functional_test
      --gtest_filter=AnalyticScenes.DISABLED_LinearShearSizeChange_LongChannelForceAtRatio1000N16_KnownOpen
      --gtest_also_run_disabled_tests
  )
  set_tests_properties(
    AnalyticScenes.LinearShearSizeChange_LongChannelForceAtRatio1000N16_KnownOpen
    PROPERTIES
      WILL_FAIL TRUE
      LABELS "cpu;viscosity;functional;known_open"
      TIMEOUT ${FLUIDITY_FUNCTIONAL_TEST_TIMEOUT_SECONDS}
  )

  add_test(
    NAME AnalyticScenes.LinearShearSizeChange_LongChannelForceAtRatio1000N32_KnownOpen
    COMMAND
      analytic_scenes_functional_test
      --gtest_filter=AnalyticScenes.DISABLED_LinearShearSizeChange_LongChannelForceAtRatio1000N32_KnownOpen
      --gtest_also_run_disabled_tests
  )
  set_tests_properties(
    AnalyticScenes.LinearShearSizeChange_LongChannelForceAtRatio1000N32_KnownOpen
    PROPERTIES
      WILL_FAIL TRUE
      LABELS "cpu;viscosity;functional;known_open"
      TIMEOUT ${FLUIDITY_FUNCTIONAL_TEST_TIMEOUT_SECONDS}
  )

  add_test(
    NAME AnalyticScenes.StretchedLayerSizeChange_SurfaceInABigCell_PressureIsMinusTwoViscosityRate_KnownOpen
    COMMAND
      analytic_scenes_functional_test
      --gtest_filter=AnalyticScenes.DISABLED_StretchedLayerSizeChange_SurfaceInABigCell_PressureIsMinusTwoViscosityRate_KnownOpen
      --gtest_also_run_disabled_tests
  )
  set_tests_properties(
    AnalyticScenes.StretchedLayerSizeChange_SurfaceInABigCell_PressureIsMinusTwoViscosityRate_KnownOpen
    PROPERTIES
      WILL_FAIL TRUE
      LABELS "cpu;viscosity;functional;known_open"
      TIMEOUT ${FLUIDITY_FUNCTIONAL_TEST_TIMEOUT_SECONDS}
  )

  add_test(
    NAME AnalyticScenes.StretchedLayerSizeChange_SurfaceJustOverTheChange_PressureIsMinusTwoViscosityRate_KnownOpen
    COMMAND
      analytic_scenes_functional_test
      --gtest_filter=AnalyticScenes.DISABLED_StretchedLayerSizeChange_SurfaceJustOverTheChange_PressureIsMinusTwoViscosityRate_KnownOpen
      --gtest_also_run_disabled_tests
  )
  set_tests_properties(
    AnalyticScenes.StretchedLayerSizeChange_SurfaceJustOverTheChange_PressureIsMinusTwoViscosityRate_KnownOpen
    PROPERTIES
      WILL_FAIL TRUE
      LABELS "cpu;viscosity;functional;known_open"
      TIMEOUT ${FLUIDITY_FUNCTIONAL_TEST_TIMEOUT_SECONDS}
  )

  add_test(
    NAME DrivenSolid.PlateAt051_PushIsMuUOverHeight_KnownOpen
    COMMAND
      driven_solid_functional_test
      --gtest_filter=DrivenSolid.DISABLED_PlateAt051_PushIsMuUOverHeight_KnownOpen
      --gtest_also_run_disabled_tests
  )
  set_tests_properties(
    DrivenSolid.PlateAt051_PushIsMuUOverHeight_KnownOpen
    PROPERTIES
      WILL_FAIL TRUE
      LABELS "cpu;viscosity;functional;known_open"
      TIMEOUT ${FLUIDITY_FUNCTIONAL_TEST_TIMEOUT_SECONDS}
  )

  add_test(
    NAME DrivenSolid.PlateAt0515625_PushIsMuUOverHeight_KnownOpen
    COMMAND
      driven_solid_functional_test
      --gtest_filter=DrivenSolid.DISABLED_PlateAt0515625_PushIsMuUOverHeight_KnownOpen
      --gtest_also_run_disabled_tests
  )
  set_tests_properties(
    DrivenSolid.PlateAt0515625_PushIsMuUOverHeight_KnownOpen
    PROPERTIES
      WILL_FAIL TRUE
      LABELS "cpu;viscosity;functional;known_open"
      TIMEOUT ${FLUIDITY_FUNCTIONAL_TEST_TIMEOUT_SECONDS}
  )

  add_test(
    NAME LiquidForce.RotatingCylinder_TorquePerLength_KnownOpen
    COMMAND
      round_solid_scenes_functional_test
      --gtest_filter=LiquidForce.DISABLED_RotatingCylinder_TorquePerLength_KnownOpen
      --gtest_also_run_disabled_tests
  )
  set_tests_properties(
    LiquidForce.RotatingCylinder_TorquePerLength_KnownOpen
    PROPERTIES
      WILL_FAIL TRUE
      LABELS "cpu;viscosity;functional;known_open"
      TIMEOUT ${FLUIDITY_FUNCTIONAL_TEST_TIMEOUT_SECONDS}
  )

  add_test(
    NAME LiquidForce.SettlingSphere_BalancesNetWeight_KnownOpen
    COMMAND
      round_solid_scenes_functional_test
      --gtest_filter=LiquidForce.DISABLED_SettlingSphere_BalancesNetWeight_KnownOpen
      --gtest_also_run_disabled_tests
  )
  set_tests_properties(
    LiquidForce.SettlingSphere_BalancesNetWeight_KnownOpen
    PROPERTIES
      WILL_FAIL TRUE
      LABELS "cpu;viscosity;functional;known_open"
      TIMEOUT ${FLUIDITY_FUNCTIONAL_TEST_TIMEOUT_SECONDS}
  )

  add_test(
    NAME AnalyticScenes.StretchedLayer_SurfaceCellPressureIsMinusTwoViscosityRate_KnownOpen
    COMMAND
      analytic_scenes_functional_test
      --gtest_filter=AnalyticScenes.DISABLED_StretchedLayer_SurfaceCellPressureIsMinusTwoViscosityRate_KnownOpen
      --gtest_also_run_disabled_tests
  )
  set_tests_properties(
    AnalyticScenes.StretchedLayer_SurfaceCellPressureIsMinusTwoViscosityRate_KnownOpen
    PROPERTIES
      WILL_FAIL TRUE
      LABELS "cpu;viscosity;functional;known_open"
      TIMEOUT ${FLUIDITY_FUNCTIONAL_TEST_TIMEOUT_SECONDS}
  )
endif()

fluidity_add_test(
  viscosity_main_comparison_functional_test
  SOURCES
  viscosity_main_comparison.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_viscosity_test_support
)

fluidity_add_test(
  joint_solve_coupled_functional_test
  SOURCES
  joint_solve_coupled.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_viscosity_test_support
)

fluidity_add_test(
  solve_viscosity_and_pressure_push_functional_test
  SOURCES
  solve_viscosity_and_pressure.push.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_viscosity_test_support
)

fluidity_add_test(
  coupled_scenes_functional_test
  SOURCES
  coupled_scenes.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_viscosity_test_support
)

fluidity_add_test(
  solid_scenes_functional_test
  SOURCES
  solid_scenes.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_viscosity_test_support
)

fluidity_add_test(
  liquid_force_functional_test
  SOURCES
  liquid_force.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_viscosity_test_support
)

fluidity_add_test(
  errors_functional_test
  SOURCES
  errors.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_viscosity_test_support
)
