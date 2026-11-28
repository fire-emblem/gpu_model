cmake_minimum_required(VERSION 3.22)

project(gpu_model LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(CMAKE_CONFIGURATION_TYPES)
  set(_gpu_model_enable_asan_default OFF)
else()
  if(CMAKE_BUILD_TYPE STREQUAL "Debug")
    set(_gpu_model_enable_asan_default ON)
  else()
    set(_gpu_model_enable_asan_default OFF)
  endif()
endif()
option(GPU_MODEL_ENABLE_ASAN "Enable AddressSanitizer" ${_gpu_model_enable_asan_default})

find_package(Threads REQUIRED)

find_program(CCACHE_PROGRAM ccache)
if(CCACHE_PROGRAM)
  set(CMAKE_CXX_COMPILER_LAUNCHER "${CCACHE_PROGRAM}" CACHE STRING "" FORCE)
  message(STATUS "Using ccache: ${CCACHE_PROGRAM}")
endif()

option(GPU_MODEL_ENABLE_MOLD "Enable mold linker" ON)
if(GPU_MODEL_ENABLE_MOLD)
  find_program(MOLD_LD_PROGRAM ld.mold)
  if(MOLD_LD_PROGRAM AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    get_filename_component(MOLD_LD_DIR "${MOLD_LD_PROGRAM}" DIRECTORY)
    add_link_options("-B${MOLD_LD_DIR}" "-fuse-ld=mold")
    message(STATUS "Using mold linker: ${MOLD_LD_PROGRAM}")
  endif()
endif()

if(GPU_MODEL_ENABLE_ASAN)
  if(NOT CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    message(FATAL_ERROR "GPU_MODEL_ENABLE_ASAN requires GCC or Clang")
  endif()
  add_compile_options(-fsanitize=address -fno-omit-frame-pointer)
  add_link_options(-fsanitize=address -fno-omit-frame-pointer)
  message(STATUS "AddressSanitizer enabled")
endif()

include(cmake/warnings.cmake)

include(FetchContent)
FetchContent_Declare(
  googletest
  URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.zip
  URL_HASH SHA256=f179ec217f9b3b3f3c6e8b02d3e7eda997b49e4ce26d6b235c9053bec9c0bf9f
)
FetchContent_MakeAvailable(googletest)

FetchContent_Declare(
  nlohmann_json
  URL https://github.com/nlohmann/json/archive/refs/tags/v3.11.3.zip
)
set(JSON_GlobalDiagnosticFixes ON CACHE INTERNAL "")
FetchContent_MakeAvailable(nlohmann_json)

add_library(gpu_model_loguru STATIC
  third_party/loguru/loguru.cpp
)
set_target_properties(gpu_model_loguru PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(gpu_model_loguru
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/loguru
)
target_link_libraries(gpu_model_loguru
  PUBLIC
    Threads::Threads
    dl
)

add_library(gpu_model SHARED
  # gpu_arch/chip_config/
  src/gpu_arch/chip_config/arch_registry.cpp
  src/gpu_arch/chip_config/xcore1000_spec.cpp
  src/gpu_arch/chip_config/arch_config/arch_config.cpp
  # gpu_arch/issue_config/
  src/gpu_arch/issue_config/issue_config.cpp
  # gpu_arch/occupancy/
  src/gpu_arch/occupancy/occupancy_calculator.cpp
  src/gpu_arch/occupancy/occupancy_report.cpp
  # gpu_arch/xcore/
  src/gpu_arch/xcore/xcore_generation.cpp
  src/gpu_arch/xcore/xcore_arch_profile.cpp
  # instruction/decode/xcore/
  src/instruction/decode/xcore/xcore_isa_table.cpp
  src/instruction/decode/xcore/internal/generated_xcore1000_isa_table.cpp
  src/instruction/decode/xcore/internal/generated_xcore1000_opcodes.cpp
  src/instruction/decode/xcore/xcore_binary_decoder.cpp
  # xcore/
  src/xcore/xcore_machine.cpp
  # program/loader/
  src/program/loader/maca_device_image_loader.cpp
  # execution/xcore/
  src/execution/xcore/xcore_functional_exec_engine.cpp
  # execution/internal/
  src/execution/internal/worker_pool.cpp
  # runtime/maca_runtime/
  src/runtime/maca_runtime/maca_runtime.cpp
  # runtime/model_runtime/
  src/runtime/model_runtime/core/model_runtime.cpp
  src/runtime/model_runtime/core/model_runtime_device_info.cpp
  src/runtime/model_runtime/core/model_runtime_device_state.cpp
  src/runtime/model_runtime/core/model_runtime_memory_ops.cpp
  src/runtime/model_runtime/core/model_runtime_reset_helper.cpp
  # runtime/exec_engine/
  src/runtime/exec_engine/cycle_timing_config_resolver.cpp
  src/runtime/exec_engine/exec_engine.cpp
  src/runtime/exec_engine/launch_trace_emitter.cpp
  src/runtime/exec_engine/runtime_startup_config.cpp
  src/runtime/exec_engine/trace_sink_resolver.cpp
  # runtime/config/
  src/runtime/config/runtime_config.cpp
  src/runtime/config/runtime_env_config.cpp
  # utils/config/
  src/utils/config/mapper.cpp
  src/utils/config/invocation.cpp
  # state/memory/
  src/state/memory/memory_system.cpp
  # debug/trace/
  src/debug/trace/trace_artifact_recorder.cpp
  src/debug/trace/trace_format.cpp
  src/debug/trace/trace_json_fields.cpp
  src/debug/trace/trace_event_export.cpp
  src/debug/trace/trace_event_view.cpp
  src/debug/trace/trace_sink.cpp
  # debug/recorder/
  src/debug/recorder/recorder.cpp
  src/debug/recorder/recorder_export.cpp
  src/debug/recorder/trace_recorder_adapter.cpp
  # debug/timeline/
  src/debug/timeline/actual_timeline_builder.cpp
  src/debug/timeline/cycle_timeline.cpp
  src/debug/timeline/cycle_timeline_google_trace.cpp
  src/debug/timeline/cycle_timeline_layout.cpp
  src/debug/timeline/cycle_timeline_perfetto.cpp
  src/debug/timeline/timeline_comparator.cpp
  src/debug/timeline/trace_perfetto_proto.cpp
  # utils/logging/
  src/utils/logging/runtime_log_service.cpp
)

set_target_properties(gpu_model PROPERTIES POSITION_INDEPENDENT_CODE ON)

target_include_directories(gpu_model
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(gpu_model
  PUBLIC
    gpu_model_loguru
    nlohmann_json::nlohmann_json
)

gpu_model_enable_warnings(gpu_model)

add_executable(occupancy_analysis_demo
  examples/16-occupancy-analysis/occupancy_analysis_demo.cpp
)
target_link_libraries(occupancy_analysis_demo PRIVATE gpu_model)
target_include_directories(occupancy_analysis_demo PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/src
)
gpu_model_enable_warnings(occupancy_analysis_demo)

add_executable(gpu_model_examples_demo
  examples/common/examples_demo.cpp
)
target_link_libraries(gpu_model_examples_demo PRIVATE gpu_model)
target_include_directories(gpu_model_examples_demo PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_compile_definitions(gpu_model_examples_demo PRIVATE
  GPU_MODEL_EXAMPLES_DIR="${CMAKE_CURRENT_SOURCE_DIR}/examples"
)
gpu_model_enable_warnings(gpu_model_examples_demo)

# MACA/MetaX toolchain discovery (used for mxcc device images and C500 examples).
option(GPU_MODEL_ENABLE_MACA "Enable MACA/MetaX toolchain discovery" ON)
set(GPU_MODEL_MACA_PATH "$ENV{MACA_PATH}" CACHE PATH "MACA installation path")
set(GPU_MODEL_CUDA_BRIDGE_PATH "$ENV{CUDA_PATH}" CACHE PATH "MACA cu-bridge path")
if(GPU_MODEL_ENABLE_MACA)
  find_program(GPU_MODEL_MXCC_EXECUTABLE mxcc
    HINTS "${GPU_MODEL_MACA_PATH}/mxgpu_llvm/bin" "${GPU_MODEL_MACA_PATH}/bin")
  find_program(GPU_MODEL_MXOBJDUMP_OPEN_EXECUTABLE mxobjdump-open
    HINTS "${GPU_MODEL_MACA_PATH}/mxgpu_llvm/bin" "${GPU_MODEL_MACA_PATH}/bin")
  find_program(GPU_MODEL_LLVM_OBJCOPY_EXECUTABLE llvm-objcopy
    HINTS "${GPU_MODEL_MACA_PATH}/mxgpu_llvm/bin")
  find_path(GPU_MODEL_MACA_INCLUDE_DIR
    NAMES mcr/mc_runtime_api.h
    HINTS "${GPU_MODEL_MACA_PATH}/include")
  if(GPU_MODEL_MXCC_EXECUTABLE AND GPU_MODEL_MXOBJDUMP_OPEN_EXECUTABLE)
    message(STATUS "Using MACA toolchain: ${GPU_MODEL_MXCC_EXECUTABLE}")
  else()
    message(STATUS "MACA toolchain not found; MC device-image examples are disabled")
  endif()
  if(GPU_MODEL_MACA_INCLUDE_DIR)
    add_library(gpu_model_mc_runtime SHARED
      src/runtime/maca_runtime/mc_runtime_api.cpp
    )
    target_include_directories(gpu_model_mc_runtime SYSTEM PRIVATE
      "${GPU_MODEL_MACA_INCLUDE_DIR}"
      "${GPU_MODEL_MACA_INCLUDE_DIR}/mcr"
    )
    target_link_libraries(gpu_model_mc_runtime PRIVATE gpu_model)
    gpu_model_enable_warnings(gpu_model_mc_runtime)
    message(STATUS "Building model-backed MC runtime API: gpu_model_mc_runtime")
  else()
    message(STATUS "MACA runtime headers not found; MC API tests are disabled")
  endif()
endif()

enable_testing()
add_subdirectory(tests)

