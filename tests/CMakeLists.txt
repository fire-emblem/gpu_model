add_executable(gpu_model_tests
  test_main.cpp
  test_utils/llvm_mc_test_support.cpp
  instruction/internal/generated_encoded_gcn_full_opcode_table_test.cpp
  instruction/internal/generated_encoded_gcn_inst_db_test.cpp
  instruction/internal/encoded_gcn_db_lookup_test.cpp
  arch/arch_registry_test.cpp
  arch/arch_profile_test.cpp
  occupancy/occupancy_calculator_test.cpp
  isa/isa_table_test.cpp
  xcore/vecadd_test.cpp
  xcore/example_kernels_test.cpp
  xcore/decode_coverage_test.cpp
  xcore/generic_execution_test.cpp
  xcore/execution_coverage_test.cpp
  xcore/operand_coverage_test.cpp
  xcore/maca_device_image_loader_test.cpp
  arch/issue_config_test.cpp
  arch/gpu_arch_spec_test.cpp
  arch/topology_defaults_test.cpp
  instruction/instruction_decoder_test.cpp
  instruction/instruction_formatter_test.cpp
  instruction/encoded_gcn_inst_format_test.cpp

  # execution/*
  execution/execution_naming_test.cpp
  execution/memory_ops_test.cpp
  execution/wave_context_builder_test.cpp
  execution/sync_ops_test.cpp
  execution/plan_apply_test.cpp
  execution/functional_exec_engine_waitcnt_test.cpp
  state/ap_runtime_state_test.cpp
  state/wave_runtime_state_test.cpp

  # instruction/execution migrated coverage
  instruction/tensor_result_writer_test.cpp
  execution/internal/issue_eligibility_test.cpp
  execution/internal/issue_scheduler_test.cpp
  execution/sync_ops/barrier_resource_pool_test.cpp
  execution/internal/cycle_issue_policy_test.cpp
  execution/internal/cycle_issue_schedule_test.cpp
  execution/issue_logic/instruction_issue_classification_test.cpp
  execution/issue_logic/encoded_issue_type_test.cpp
  execution/issue_logic/encoded_issue_candidate_test.cpp
  instruction/instruction_array_parser_test.cpp
  instruction/encoded_instruction_binding_test.cpp
  instruction/encoded_instruction_descriptor_test.cpp
  instruction/instruction_object_execute_test.cpp
  execution/encoded_semantic_execute_test.cpp
  execution/encoded_semantic_handler_registry_test.cpp
  execution/plan/semantic_handler_test.cpp
  isa/opcode_descriptor_test.cpp
  functional/mapper_test.cpp
  functional/vecadd_functional_test.cpp
  functional/predicated_if_functional_test.cpp
  functional/shared_barrier_functional_test.cpp
  functional/private_memory_functional_test.cpp
  functional/constant_memory_functional_test.cpp
  functional/waitcnt_functional_test.cpp
  functional/fma_loop_functional_test.cpp
  functional/scaling_functional_test.cpp
  functional/shared_sync_functional_test.cpp
  functional/softmax_shared_functional_test.cpp
  functional/representative_kernels_functional_test.cpp
  functional/advanced_syntax_functional_test.cpp
  functional/local_bitwise_functional_test.cpp
  functional/builtin_scalarbit_functional_test.cpp
  functional/practical_vector_isa_functional_test.cpp
  functional/divrem_functional_test.cpp
  functional/three_dimensional_functional_test.cpp
  functional/two_dimensional_functional_test.cpp
  functional/transpose_shared_functional_test.cpp
  cycle/cycle_smoke_test.cpp
  cycle/async_memory_cycle_test.cpp
  cycle/shared_barrier_cycle_test.cpp
  cycle/private_memory_cycle_test.cpp
  cycle/constant_memory_cycle_test.cpp
  cycle/cache_cycle_test.cpp
  cycle/shared_bank_conflict_cycle_test.cpp
  cycle/fma_loop_cycle_test.cpp
  cycle/scaling_cycle_test.cpp
  cycle/shared_sync_cycle_test.cpp
  cycle/softmax_shared_cycle_test.cpp
  cycle/representative_kernels_cycle_test.cpp
  cycle/advanced_syntax_cycle_test.cpp
  cycle/local_bitwise_cycle_test.cpp
  cycle/builtin_scalarbit_cycle_test.cpp
  cycle/divrem_cycle_test.cpp
  cycle/three_dimensional_cycle_test.cpp
  cycle/two_dimensional_cycle_test.cpp
  cycle/transpose_shared_cycle_test.cpp
  cycle/cycle_ap_resident_blocks_test.cpp
  cycle/hardware_design_config_cycle_test.cpp
  cycle/waitcnt_barrier_switch_focused_test.cpp
  # loader/*
  loader/asm_parser_test.cpp
  loader/asm_module_integration_test.cpp
  loader/amdgpu_obj_loader_test.cpp
  loader/device_image_loader_test.cpp
  loader/device_segment_image_test.cpp
  loader/gcn_text_parser_test.cpp
  loader/amdgpu_code_object_decoder_test.cpp
  loader/executable_image_io_test.cpp
  loader/program_bundle_io_test.cpp
  loader/program_object_launch_test.cpp
  loader/artifact_parser_test.cpp

  # program/*
  program/program_source_reader_test.cpp
  program/program_object_types_test.cpp

  # runtime/*
  runtime/kernel_metadata_test.cpp
  runtime/kernarg_packer_test.cpp
  runtime/hipcc_parallel_execution_test.cpp
  runtime/program_object_launch_test.cpp
  runtime/model_runtime_test.cpp
  runtime/runtime_naming_test.cpp
  runtime/debug_info_io_test.cpp
  runtime/cycle_timeline_test.cpp
  runtime/timeline_expectation_test.cpp
  runtime/parallel_execution_mode_test.cpp
  runtime/executed_flow_program_cycle_stats_test.cpp
  runtime/program_cycle_stats_test.cpp
  runtime/device_memory_manager_test.cpp
  runtime/runtime_session_test.cpp
  runtime/hip_ld_preload_test.cpp
  runtime/hip_cts_test.cpp
  runtime/hip_feature_cts_test.cpp
  runtime/trace_event_test.cpp
  runtime/trace_flow_test.cpp
  runtime/trace_recorder_test.cpp
  runtime/trace_sink_test.cpp
  runtime/trace_perfetto_test.cpp
  runtime/trace_wavestats_test.cpp
  runtime/trace_functional_test.cpp
  runtime/trace_encoded_test.cpp
  runtime/hip_runtime_test.cpp
  runtime/execution_stats_test.cpp
  runtime/multi_launch_test.cpp
  runtime/multi_launch_debug_test.cpp
  runtime/hip_cycle_validation_test.cpp
  instruction/instruction_naming_test.cpp

  # validation/*
  validation/cycle_validation_test.cpp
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
