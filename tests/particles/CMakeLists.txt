fluidity_add_test(
  formulas_main_comparison_functional_test
  SOURCES
  formulas_main_comparison.test.cc
  LABEL
  cpu
  TIER
  functional
)

fluidity_add_test(
  merge_energy_on_many_cases_functional_test
  SOURCES
  merge_energy_on_many_cases.test.cc
  LABEL
  cpu
  TIER
  functional
)

fluidity_add_test(
  particles_on_gpu_test SOURCES particles_on_gpu.test.cc LABEL gpu LINKS fluidity_base_testing
  fluidity_particles_test_support
)
