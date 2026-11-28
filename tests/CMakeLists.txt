add_executable(gpu_model_tests
  test_main.cpp
  arch/arch_registry_test.cpp
  arch/arch_profile_test.cpp
  arch/gpu_arch_spec_test.cpp
  arch/topology_defaults_test.cpp
  occupancy/occupancy_calculator_test.cpp
  isa/isa_table_test.cpp
  functional/mapper_test.cpp
  xcore/vecadd_test.cpp
  xcore/shared_memory_test.cpp
  xcore/fma_test.cpp
  xcore/atomic_test.cpp
  xcore/cycle_timing_test.cpp
  xcore/example_kernels_test.cpp
  xcore/decode_coverage_test.cpp
  xcore/generic_execution_test.cpp
  xcore/execution_coverage_test.cpp
  xcore/operand_coverage_test.cpp
  xcore/maca_device_image_loader_test.cpp
)

target_link_libraries(gpu_model_tests
  PRIVATE
    gpu_model
    GTest::gtest
)

get_filename_component(GPU_MODEL_TEST_REPO_ROOT_REAL
  "${CMAKE_CURRENT_SOURCE_DIR}/.."
  REALPATH
)

target_include_directories(gpu_model_tests
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../src
    ${CMAKE_CURRENT_SOURCE_DIR}/..
)
target_compile_definitions(gpu_model_tests
  PRIVATE
    GPU_MODEL_TEST_REPO_ROOT="${GPU_MODEL_TEST_REPO_ROOT_REAL}"
)

# Use warnings without -Werror for tests (test code may have intentional patterns)
gpu_model_enable_warnings_no_error(gpu_model_tests)

# Model-backed MC runtime API tests (adapted from mcruntime runtime_api tests).
if(TARGET gpu_model_mc_runtime)
  foreach(mc_test IN ITEMS mc_api_memory_test mc_api_moduleload_test
      mc_api_device_test mc_api_fatbin_module_test)
    add_executable(gpu_model_${mc_test} maca_api/${mc_test}.cpp)
    target_include_directories(gpu_model_${mc_test} SYSTEM PRIVATE
      "${GPU_MODEL_MACA_INCLUDE_DIR}"
      "${GPU_MODEL_MACA_INCLUDE_DIR}/mcr"
    )
    target_compile_definitions(gpu_model_${mc_test} PRIVATE
      GPU_MODEL_TEST_REPO_ROOT="${GPU_MODEL_TEST_REPO_ROOT_REAL}"
    )
    target_link_libraries(gpu_model_${mc_test} PRIVATE gpu_model_mc_runtime)
    gpu_model_enable_warnings_no_error(gpu_model_${mc_test})
    add_test(NAME ${mc_test} COMMAND gpu_model_${mc_test})
  endforeach()

  # Implicit `kernel<<<...>>>` launch path. These sources must be built by
  # mxcc (CUDA-style syntax); the run preloads the model shim because
  # libmccompiler also exports the compiler runtime hooks.
  if(GPU_MODEL_MXCC_EXECUTABLE)
    foreach(mc_mxcc_test IN ITEMS
        mc_api_implicit_vectoradd_test mc_api_streams_test mc_api_graph_test)
      set(mc_mxcc_source ${CMAKE_CURRENT_SOURCE_DIR}/maca_api/${mc_mxcc_test}.cpp)
      set(mc_mxcc_binary ${CMAKE_CURRENT_BINARY_DIR}/${mc_mxcc_test})
      add_custom_command(
        OUTPUT ${mc_mxcc_binary}
        COMMAND ${GPU_MODEL_MXCC_EXECUTABLE} -g -x maca ${mc_mxcc_source}
                -o ${mc_mxcc_binary} --maca-path=${GPU_MODEL_MACA_PATH}
        DEPENDS ${mc_mxcc_source}
        COMMENT "Building mxcc MC API test ${mc_mxcc_test}"
      )
      add_custom_target(gpu_model_${mc_mxcc_test} ALL DEPENDS ${mc_mxcc_binary})
      string(REPLACE "_test" "" mc_mxcc_name ${mc_mxcc_test})
      add_test(NAME ${mc_mxcc_name}
        COMMAND ${CMAKE_COMMAND} -E env
          "LD_PRELOAD=$<TARGET_FILE:gpu_model_mc_runtime>"
          "LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}:$ENV{LD_LIBRARY_PATH}"
          ${mc_mxcc_binary})
    endforeach()
  endif()
endif()
