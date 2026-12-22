fluidity_add_headers(
  deformation_rate.h
  failure_mapping.h
  viscosity_advice.h
  viscosity_error.h
  viscosity_error_message.h
)

target_sources(
  fluidity
  PRIVATE
    viscosity_advice.cc
    viscosity_error_message.cc
)

fluidity_add_test(viscosity_failure_mapping_test SOURCES failure_mapping.test.cc LABEL cpu)
fluidity_add_test(viscosity_error_message_test SOURCES viscosity_error_message.test.cc LABEL cpu)
fluidity_add_test(
  viscosity_error_shared_gpu_compile_test
  SOURCES viscosity_error.shared.gpu_compile.test.cu
  LABEL no_gpu
)
fluidity_add_test(viscosity_deformation_rate_test SOURCES deformation_rate.test.cc LABEL cpu)
fluidity_add_test(
  viscosity_deformation_rate_shared_gpu_compile_test
  SOURCES deformation_rate.shared.gpu_compile.test.cu
  LABEL no_gpu
)
fluidity_add_test(viscosity_advice_test SOURCES viscosity_advice.test.cc LABEL cpu)
