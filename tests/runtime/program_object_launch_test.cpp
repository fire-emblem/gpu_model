#include <gtest/gtest.h>

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "debug/trace/sink.h"
#include "runtime/exec_engine/exec_engine.h"
#include "runtime/hip_runtime/hip_runtime.h"
#include "tests/test_utils/llvm_mc_test_support.h"

namespace gpu_model {
namespace {

std::string ReadTextFile(const std::filesystem::path& path) {
  std::ifstream input(path);
  if (!input) {
    throw std::runtime_error("failed to read text file: " + path.string());
  }
  std::ostringstream buffer;
  buffer << input.rdbuf();
  return buffer.str();
}

TEST(ProgramObjectLaunchTest, ExecEngineLaunchesExplicitProgramObjectInput) {
  if (!test_utils::HasLlvmMcAmdgpuToolchain()) {
    GTEST_SKIP() << "required llvm-mc/LLVM/binutils tools not available";
  }

  const auto assembled = test_utils::AssembleAndDecodeLlvmMcModule(
      "gpu_model_runtime_program_object",
      "asm_kernarg_aggregate_by_value",
      ReadTextFile(std::filesystem::path("tests/asm_cases/loader/kernarg_aggregate_by_value.s")));
  const auto& image = assembled.image;

  ExecEngine runtime;
  const uint64_t out_addr = runtime.memory().AllocateGlobal(sizeof(int32_t));
  runtime.memory().StoreGlobalValue<int32_t>(out_addr, 0);

  struct AggregateArg {
    int32_t x;
    int32_t y;
    int32_t z;
  } aggregate{3, 5, 7};

  LaunchRequest request;
  request.arch_name = "xcore1000";
  request.program_object = &image;
  request.config = LaunchConfig{.grid_dim_x = 1, .block_dim_x = 64};
  request.args.PushU64(out_addr);
  request.args.PushBytes(&aggregate, sizeof(aggregate));

  const auto result = runtime.Launch(request);
  ASSERT_TRUE(result.ok) << result.error_message;
  EXPECT_EQ(runtime.memory().LoadGlobalValue<int32_t>(out_addr), 15);

  std::filesystem::remove_all(assembled.temp_dir);
}

TEST(ProgramObjectLaunchTest, CycleLaunchWaitsForLoadArrivalBeforeDependentUse) {
  if (!test_utils::HasLlvmMcAmdgpuToolchain()) {
    GTEST_SKIP() << "required llvm-mc/LLVM/binutils tools not available";
  }

  const auto assembled = test_utils::AssembleAndDecodeLlvmMcModule(
      "gpu_model_cycle_load_use_no_wait",
      "cycle_load_use_no_wait",
      R"(.amdgcn_target "amdgcn-amd-amdhsa--gfx900"

.text
.globl cycle_load_use_no_wait
.p2align 8
.type cycle_load_use_no_wait,@function
cycle_load_use_no_wait:
  s_load_dwordx2 s[2:3], s[0:1], 0x0
  s_waitcnt lgkmcnt(0)
  v_mov_b32_e32 v0, s2
  v_mov_b32_e32 v1, s3
  global_load_dword v3, v[0:1], off
  v_add_u32_e32 v4, v3, v3
  global_store_dword v[0:1], v4, off
  s_endpgm
.Lfunc_end0:
  .size cycle_load_use_no_wait, .Lfunc_end0-cycle_load_use_no_wait

.rodata
.p2align 6
.amdhsa_kernel cycle_load_use_no_wait
  .amdhsa_user_sgpr_kernarg_segment_ptr 1
  .amdhsa_next_free_vgpr 6
  .amdhsa_next_free_sgpr 4
  .amdhsa_accum_offset 4
.end_amdhsa_kernel

.amdgpu_metadata
---
amdhsa.version:
  - 1
  - 0
amdhsa.kernels:
  - .name: cycle_load_use_no_wait
    .symbol: cycle_load_use_no_wait.kd
    .kernarg_segment_size: 8
    .group_segment_fixed_size: 0
    .private_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .wavefront_size: 64
    .sgpr_count: 4
    .vgpr_count: 6
    .max_flat_workgroup_size: 256
    .args:
      - .size: 8
        .offset: 0
        .value_kind: global_buffer
        .address_space: global
        .actual_access: read_write
...
.end_amdgpu_metadata
)");
  const auto& image = assembled.image;
  ExecEngine runtime;
  runtime.SetGlobalMemoryLatencyProfile(/*dram=*/40, /*l2=*/20, /*l1=*/8);
  CollectingTraceSink trace;
  const uint64_t out_addr = runtime.memory().AllocateGlobal(sizeof(uint32_t));
  runtime.memory().StoreGlobalValue<uint32_t>(out_addr, 7u);

  LaunchRequest request;
  request.arch_name = "xcore1000";
  request.program_object = &image;
  request.mode = ExecutionMode::Cycle;
  request.trace = &trace;
  request.config = LaunchConfig{.grid_dim_x = 1, .block_dim_x = 64};
  request.args.PushU64(out_addr);

  const auto result = runtime.Launch(request);
  ASSERT_TRUE(result.ok) << result.error_message;
  EXPECT_EQ(runtime.memory().LoadGlobalValue<uint32_t>(out_addr), 14u);
  ASSERT_TRUE(result.program_cycle_stats.has_value());
  const auto& stats = *result.program_cycle_stats;
  EXPECT_GT(stats.issue_bundle_count, 0u);
  EXPECT_GT(stats.selected_instructions, 0u);
  EXPECT_EQ(stats.selected_instructions, stats.issued_instructions);
  EXPECT_EQ(stats.issued_instructions, stats.executed_instructions);
  EXPECT_EQ(stats.executed_instructions, stats.instructions_executed);
  EXPECT_GE(stats.sum_bundle_width, stats.issue_bundle_count);
  EXPECT_GE(stats.max_bundle_width, 1u);
  EXPECT_GT(stats.issue_selection_rounds, 0u);
  EXPECT_GT(stats.issue_ready_selection_rounds, 0u);
  EXPECT_GT(stats.issue_selected_selection_rounds, 0u);
  EXPECT_GE(stats.issue_selection_rounds, stats.issue_ready_selection_rounds);
  EXPECT_GE(stats.issue_ready_selection_rounds, stats.issue_selected_selection_rounds);
  EXPECT_GE(stats.issue_candidate_count, stats.issue_ready_candidate_count);
  EXPECT_GE(stats.issue_ready_candidate_count, stats.issue_selected_candidate_count);
  EXPECT_EQ(stats.issue_selected_candidate_count, stats.selected_instructions);
  EXPECT_GT(stats.max_issue_candidates_per_selection_round, 0u);
  EXPECT_GE(stats.max_issue_candidates_per_selection_round,
            stats.max_ready_candidates_per_selection_round);
  EXPECT_GE(stats.max_ready_candidates_per_selection_round,
            stats.max_selected_candidates_per_selection_round);
  EXPECT_EQ(stats.max_selected_candidates_per_selection_round, stats.max_bundle_width);
  EXPECT_GT(stats.IssuedPerIssueCycle(), 0.0);
  EXPECT_GT(stats.issued_scalar_alu_or_memory, 0u);
  EXPECT_GT(stats.issued_vector_alu, 0u);
  EXPECT_GT(stats.issued_vector_memory, 0u);
  EXPECT_GT(stats.issued_special, 0u);

  size_t load_step = std::numeric_limits<size_t>::max();
  size_t add_step = std::numeric_limits<size_t>::max();
  const auto& events = trace.events();
  for (size_t i = 0; i < events.size(); ++i) {
    if (events[i].kind == TraceEventKind::WaveStep &&
        events[i].message.find("global_load_dword") != std::string::npos &&
        load_step == std::numeric_limits<size_t>::max()) {
      load_step = i;
    }
    if (events[i].kind == TraceEventKind::WaveStep &&
        events[i].message.find("v_add_u32_e32") != std::string::npos &&
        add_step == std::numeric_limits<size_t>::max()) {
      add_step = i;
    }
  }
  ASSERT_NE(load_step, std::numeric_limits<size_t>::max());
  ASSERT_NE(add_step, std::numeric_limits<size_t>::max());
  bool saw_load_arrive_between = false;
  bool saw_dependency_wait_between = false;
  for (size_t i = load_step + 1; i < add_step; ++i) {
    if (events[i].kind == TraceEventKind::Arrive &&
        events[i].arrive_kind == TraceArriveKind::Load) {
      saw_load_arrive_between = true;
    }
    if (events[i].kind == TraceEventKind::Stall &&
        events[i].message.find("reason=dependency_wait") != std::string::npos) {
      saw_dependency_wait_between = true;
    }
  }
  EXPECT_GT(events[add_step].cycle, events[load_step].cycle);
  EXPECT_TRUE(saw_load_arrive_between || saw_dependency_wait_between ||
              events[add_step].cycle > events[load_step].cycle + 1);

  std::filesystem::remove_all(assembled.temp_dir);
}

}  // namespace
}  // namespace gpu_model
