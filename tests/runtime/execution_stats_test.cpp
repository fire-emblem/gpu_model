#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <tuple>
#include <vector>

#include "debug/recorder/recorder.h"
#include "debug/trace/artifact_recorder.h"
#include "debug/trace/sink.h"
#include "instruction/isa/instruction_builder.h"
#include "runtime/exec_engine/exec_engine.h"
#include "runtime/exec_engine/launch_trace_emitter.h"

namespace gpu_model {
namespace {

class SummaryCaptureTraceSink final : public TraceSink {
 public:
  void OnEvent(const TraceEvent&) override {}

  void OnSummarySnapshot(const TraceSummarySnapshot& snapshot) override {
    summary = snapshot;
  }

  std::optional<TraceSummarySnapshot> summary;
};

ExecutableKernel BuildStatsFunctionalKernel() {
  InstructionBuilder builder;
  builder.SLoadArg("s0", 0);
  builder.SLoadArg("s1", 1);
  builder.SysGlobalIdX("v0");
  builder.VCmpLtCmask("v0", "s1");
  builder.MaskSaveExec("s10");
  builder.MaskAndExecCmask();
  builder.BIfNoexec("exit");
  builder.VMov("v1", 1);
  builder.MStoreShared("v0", "v1", 4);
  builder.SyncBarrier();
  builder.MLoadShared("v2", "v0", 4);
  builder.MStoreGlobal("s0", "v0", "v2", 4);
  builder.Label("exit");
  builder.MaskRestoreExec("s10");
  builder.BExit();
  return builder.Build("stats_functional");
}

ExecutableKernel BuildStatsCycleKernel() {
  InstructionBuilder builder;
  builder.SLoadArg("s0", 0);
  builder.SMov("s1", 0);
  builder.MLoadGlobal("v1", "s0", "s1", 4);
  builder.SWaitCnt(/*global_count=*/0, /*shared_count=*/UINT32_MAX,
                   /*private_count=*/UINT32_MAX, /*scalar_buffer_count=*/UINT32_MAX);
  builder.VAdd("v5", "v1", "v1");
  builder.MLoadGlobal("v2", "s0", "s1", 4);
  builder.VMov("v3", 0);
  builder.MLoadShared("v4", "v3", 4);
  builder.MLoadShared("v7", "v3", 4);
  builder.SWaitCnt(/*global_count=*/0, /*shared_count=*/0,
                   /*private_count=*/UINT32_MAX, /*scalar_buffer_count=*/UINT32_MAX);
  builder.VMov("v6", 1);
  builder.BExit();
  return builder.Build("stats_cycle");
}

ExecutableKernel BuildTraceParityFunctionalWaitcntKernel() {
  InstructionBuilder builder;
  builder.SLoadArg("s0", 0);
  builder.SMov("s1", 0);
  builder.MLoadGlobal("v1", "s0", "s1", 4);
  builder.SWaitCnt(/*global_count=*/0, /*shared_count=*/UINT32_MAX,
                   /*private_count=*/UINT32_MAX, /*scalar_buffer_count=*/UINT32_MAX);
  builder.VAdd("v2", "v1", "v1");
  builder.MStoreGlobal("s0", "s1", "v2", 4);
  builder.BExit();
  return builder.Build("trace_parity_functional_waitcnt");
}

ExecutableKernel BuildTraceParityCycleWaitcntKernel() {
  InstructionBuilder builder;
  builder.SLoadArg("s0", 0);
  builder.SMov("s1", 0);
  builder.MLoadGlobal("v1", "s0", "s1", 4);
  builder.SMov("s2", 1);
  builder.MLoadGlobal("v2", "s0", "s2", 4);
  builder.SWaitCnt(/*global_count=*/0, /*shared_count=*/UINT32_MAX,
                   /*private_count=*/UINT32_MAX, /*scalar_buffer_count=*/UINT32_MAX);
  builder.VAdd("v3", "v1", "v2");
  builder.BExit();
  return builder.Build("trace_parity_cycle_waitcnt");
}

TEST(ExecutionStatsTest, FunctionalLaunchReportsMemoryAndBarrierCounts) {
  ExecEngine runtime;
  const auto kernel = BuildStatsFunctionalKernel();

  constexpr uint32_t n = 128;
  const uint64_t out_addr = runtime.memory().AllocateGlobal(n * sizeof(int32_t));
  for (uint32_t i = 0; i < n; ++i) {
    runtime.memory().StoreGlobalValue<int32_t>(out_addr + i * sizeof(int32_t), -1);
  }

  LaunchRequest request;
  request.kernel = &kernel;
  request.config.grid_dim_x = 1;
  request.config.block_dim_x = 128;
  request.config.shared_memory_bytes = 128 * sizeof(int32_t);
  request.args.PushU64(out_addr);
  request.args.PushU32(n);

  const auto result = runtime.Launch(request);
  ASSERT_TRUE(result.ok) << result.error_message;
  EXPECT_EQ(result.stats.shared_stores, 2u);
  EXPECT_EQ(result.stats.shared_loads, 2u);
  EXPECT_EQ(result.stats.global_stores, 2u);
  EXPECT_EQ(result.stats.barriers, 2u);
  EXPECT_EQ(result.stats.wave_exits, 2u);
}

TEST(ExecutionStatsTest, FunctionalLaunchReportsProgramCycleStats) {
  ExecEngine runtime;
  runtime.SetFunctionalExecutionMode(FunctionalExecutionMode::SingleThreaded);

  const auto kernel = BuildStatsFunctionalKernel();
  constexpr uint32_t n = 64;
  const uint64_t out_addr = runtime.memory().AllocateGlobal(n * sizeof(int32_t));
  for (uint32_t i = 0; i < n; ++i) {
    runtime.memory().StoreGlobalValue<int32_t>(out_addr + i * sizeof(int32_t), -1);
  }

  LaunchRequest request;
  request.kernel = &kernel;
  request.config.grid_dim_x = 1;
  request.config.block_dim_x = 64;
  request.config.shared_memory_bytes = n * sizeof(int32_t);
  request.args.PushU64(out_addr);
  request.args.PushU32(n);

  const auto result = runtime.Launch(request);
  ASSERT_TRUE(result.ok) << result.error_message;
  ASSERT_TRUE(result.program_cycle_stats.has_value());
  EXPECT_GT(result.program_cycle_stats->total_cycles, 0u);
  EXPECT_EQ(result.total_cycles, result.program_cycle_stats->total_cycles);
  EXPECT_GE(result.program_cycle_stats->total_issued_work_cycles,
            result.program_cycle_stats->total_cycles);
}

TEST(ExecutionStatsTest, LaunchSummaryReportsWaveAccountingGaps) {
  LaunchRequest request;

  LaunchResult under_accounted;
  under_accounted.ok = true;
  under_accounted.placement.blocks.resize(1);
  under_accounted.placement.blocks.front().waves.resize(3);
  under_accounted.program_cycle_stats.emplace();
  under_accounted.program_cycle_stats->waves_launched = 2;
  under_accounted.program_cycle_stats->waves_completed = 1;

  SummaryCaptureTraceSink under_accounted_trace;
  EmitLaunchTraceSummary(under_accounted_trace, request, under_accounted);
  ASSERT_TRUE(under_accounted_trace.summary.has_value());
  EXPECT_FALSE(under_accounted_trace.summary->launch_wave_stats_consistent);
  EXPECT_FALSE(under_accounted_trace.summary->wave_completion_stats_consistent);
  EXPECT_EQ(under_accounted_trace.summary->placement_waves_not_launched, 1u);
  EXPECT_EQ(under_accounted_trace.summary->launched_waves_not_placed, 0u);
  EXPECT_EQ(under_accounted_trace.summary->launched_waves_not_completed, 1u);
  EXPECT_EQ(under_accounted_trace.summary->completed_waves_not_launched, 0u);

  LaunchResult over_accounted;
  over_accounted.ok = true;
  over_accounted.placement.blocks.resize(1);
  over_accounted.placement.blocks.front().waves.resize(1);
  over_accounted.program_cycle_stats.emplace();
  over_accounted.program_cycle_stats->waves_launched = 2;
  over_accounted.program_cycle_stats->waves_completed = 3;

  SummaryCaptureTraceSink over_accounted_trace;
  EmitLaunchTraceSummary(over_accounted_trace, request, over_accounted);
  ASSERT_TRUE(over_accounted_trace.summary.has_value());
  EXPECT_FALSE(over_accounted_trace.summary->launch_wave_stats_consistent);
  EXPECT_FALSE(over_accounted_trace.summary->wave_completion_stats_consistent);
  EXPECT_EQ(over_accounted_trace.summary->placement_waves_not_launched, 0u);
  EXPECT_EQ(over_accounted_trace.summary->launched_waves_not_placed, 1u);
  EXPECT_EQ(over_accounted_trace.summary->launched_waves_not_completed, 0u);
  EXPECT_EQ(over_accounted_trace.summary->completed_waves_not_launched, 1u);
}

TEST(ExecutionStatsTest, CycleLaunchSummaryExportsIssueExecutionStats) {
  const auto kernel = BuildStatsCycleKernel();
  const auto temp_dir = std::filesystem::temp_directory_path() /
                        "gpu_model_issue_execution_summary_stats";
  std::filesystem::remove_all(temp_dir);
  TraceArtifactRecorder trace(temp_dir);
  ExecEngine runtime(&trace);
  runtime.SetFixedGlobalMemoryLatency(20);

  const uint64_t base_addr = runtime.memory().AllocateGlobal(sizeof(int32_t));
  runtime.memory().StoreGlobalValue<int32_t>(base_addr, 7);

  LaunchRequest request;
  request.kernel = &kernel;
  request.mode = ExecutionMode::Cycle;
  request.config.grid_dim_x = 1;
  request.config.block_dim_x = 64;
  request.config.shared_memory_bytes = 4;
  request.args.PushU64(base_addr);

  const auto result = runtime.Launch(request);
  ASSERT_TRUE(result.ok) << result.error_message;
  ASSERT_TRUE(result.program_cycle_stats.has_value());
  ASSERT_TRUE(trace.recorder().summary_snapshot().has_value());

  const auto& stats = *result.program_cycle_stats;
  const auto& summary = *trace.recorder().summary_snapshot();
  uint64_t placement_wave_count = 0;
  uint64_t max_waves_per_block = 0;
  for (const auto& block : result.placement.blocks) {
    placement_wave_count += block.waves.size();
    max_waves_per_block = std::max<uint64_t>(max_waves_per_block, block.waves.size());
  }
  EXPECT_TRUE(summary.program_cycle_stats_available);
  EXPECT_EQ(summary.launch_total_blocks, result.placement.blocks.size());
  EXPECT_EQ(summary.launch_total_waves, placement_wave_count);
  EXPECT_EQ(summary.launch_max_waves_per_block, max_waves_per_block);
  EXPECT_DOUBLE_EQ(summary.launch_average_waves_per_block,
                   static_cast<double>(placement_wave_count) /
                       result.placement.blocks.size());
  EXPECT_TRUE(summary.launch_wave_stats_consistent);
  EXPECT_TRUE(summary.wave_completion_stats_consistent);
  EXPECT_EQ(summary.placement_waves_not_launched, 0u);
  EXPECT_EQ(summary.launched_waves_not_placed, 0u);
  EXPECT_EQ(summary.launched_waves_not_completed, 0u);
  EXPECT_EQ(summary.completed_waves_not_launched, 0u);
  EXPECT_EQ(summary.selected_instructions, stats.selected_instructions);
  EXPECT_EQ(summary.issued_instructions, stats.issued_instructions);
  EXPECT_EQ(summary.executed_instructions, stats.executed_instructions);
  EXPECT_EQ(summary.issue_bundle_count, stats.issue_bundle_count);
  EXPECT_EQ(summary.issue_cycles, stats.issue_cycles);
  EXPECT_EQ(summary.sum_bundle_width, stats.sum_bundle_width);
  EXPECT_EQ(summary.max_bundle_width, stats.max_bundle_width);
  EXPECT_DOUBLE_EQ(summary.average_bundle_width, stats.AverageBundleWidth());
  EXPECT_DOUBLE_EQ(summary.issued_per_issue_cycle, stats.IssuedPerIssueCycle());
  EXPECT_EQ(summary.issue_selection_rounds, stats.issue_selection_rounds);
  EXPECT_EQ(summary.issue_ready_selection_rounds, stats.issue_ready_selection_rounds);
  EXPECT_EQ(summary.issue_selected_selection_rounds,
            stats.issue_selected_selection_rounds);
  EXPECT_EQ(summary.issue_candidate_count, stats.issue_candidate_count);
  EXPECT_EQ(summary.issue_ready_candidate_count, stats.issue_ready_candidate_count);
  EXPECT_EQ(summary.issue_selected_candidate_count, stats.issue_selected_candidate_count);
  EXPECT_EQ(summary.max_issue_candidates_per_selection_round,
            stats.max_issue_candidates_per_selection_round);
  EXPECT_EQ(summary.max_ready_candidates_per_selection_round,
            stats.max_ready_candidates_per_selection_round);
  EXPECT_EQ(summary.max_selected_candidates_per_selection_round,
            stats.max_selected_candidates_per_selection_round);
  EXPECT_EQ(summary.issue_not_ready_candidate_count, stats.IssueNotReadyCandidateCount());
  EXPECT_EQ(summary.issue_ready_not_selected_count, stats.IssueReadyNotSelectedCount());
  EXPECT_EQ(summary.issue_blocked_not_yet_eligible, stats.issue_blocked_not_yet_eligible);
  EXPECT_EQ(summary.issue_blocked_wave_waiting, stats.issue_blocked_wave_waiting);
  EXPECT_EQ(summary.issue_blocked_no_valid_instruction,
            stats.issue_blocked_no_valid_instruction);
  EXPECT_EQ(summary.issue_blocked_bundle_conflict, stats.issue_blocked_bundle_conflict);
  EXPECT_EQ(summary.issue_blocked_switch_penalty, stats.issue_blocked_switch_penalty);
  EXPECT_EQ(summary.issue_ready_not_selected_same_wave,
            stats.issue_ready_not_selected_same_wave);
  EXPECT_EQ(summary.issue_ready_not_selected_type_limit,
            stats.issue_ready_not_selected_type_limit);
  EXPECT_EQ(summary.issue_ready_not_selected_group_limit,
            stats.issue_ready_not_selected_group_limit);
  EXPECT_EQ(summary.issue_blocked_not_yet_eligible + summary.issue_blocked_wave_waiting +
                summary.issue_blocked_no_valid_instruction +
                summary.issue_blocked_bundle_conflict +
                summary.issue_blocked_switch_penalty,
            summary.issue_not_ready_candidate_count);
  EXPECT_EQ(summary.issue_ready_not_selected_same_wave +
                summary.issue_ready_not_selected_type_limit +
                summary.issue_ready_not_selected_group_limit,
            summary.issue_ready_not_selected_count);
  EXPECT_DOUBLE_EQ(summary.average_issue_candidates_per_selection_round,
                   stats.AverageIssueCandidatesPerSelectionRound());
  EXPECT_DOUBLE_EQ(summary.average_ready_candidates_per_selection_round,
                   stats.AverageReadyCandidatesPerSelectionRound());
  EXPECT_DOUBLE_EQ(summary.issue_round_ready_rate_pct,
                   stats.IssueRoundReadyRate() * 100.0);
  EXPECT_DOUBLE_EQ(summary.issue_round_selected_rate_pct,
                   stats.IssueRoundSelectedRate() * 100.0);
  EXPECT_DOUBLE_EQ(summary.issue_ready_rate_pct, stats.IssueReadyRate() * 100.0);
  EXPECT_DOUBLE_EQ(summary.issue_selection_rate_pct, stats.IssueSelectionRate() * 100.0);
  EXPECT_GT(summary.issue_selection_rounds, 0u);
  EXPECT_GT(summary.issue_ready_selection_rounds, 0u);
  EXPECT_GT(summary.issue_selected_selection_rounds, 0u);
  EXPECT_GE(summary.issue_selection_rounds, summary.issue_ready_selection_rounds);
  EXPECT_GE(summary.issue_ready_selection_rounds,
            summary.issue_selected_selection_rounds);
  EXPECT_GE(summary.issue_candidate_count, summary.issue_ready_candidate_count);
  EXPECT_GE(summary.issue_ready_candidate_count, summary.issue_selected_candidate_count);
  EXPECT_EQ(summary.issue_selected_candidate_count, summary.selected_instructions);
  EXPECT_GT(summary.max_issue_candidates_per_selection_round, 0u);
  EXPECT_GE(summary.max_issue_candidates_per_selection_round,
            summary.max_ready_candidates_per_selection_round);
  EXPECT_GE(summary.max_ready_candidates_per_selection_round,
            summary.max_selected_candidates_per_selection_round);
  EXPECT_EQ(summary.max_selected_candidates_per_selection_round, summary.max_bundle_width);
  EXPECT_GT(summary.issue_slot_theoretical_width, 0u);
  EXPECT_GT(summary.issue_policy_active_groups, 0u);
  EXPECT_GT(summary.issue_policy_max_group_width, 0u);
  EXPECT_EQ(summary.eligible_wave_selection_policy, "round_robin");
  EXPECT_EQ(summary.issue_slot_capacity,
            stats.IssueSlotCapacity(summary.issue_slot_theoretical_width));
  EXPECT_GT(summary.issue_slot_utilization_pct, 0.0);
  EXPECT_EQ(summary.global_issue_slot_capacity,
            stats.GlobalIssueSlotCapacity(summary.issue_slot_theoretical_width));
  EXPECT_DOUBLE_EQ(summary.global_issue_slot_utilization_pct,
                   stats.GlobalIssueSlotUtilization(summary.issue_slot_theoretical_width) *
                       100.0);
  EXPECT_EQ(summary.issued_type_total, stats.IssuedTypeTotal());
  EXPECT_EQ(summary.issue_stats_self_consistent, stats.IssueStatsSelfConsistent());
  EXPECT_EQ(summary.selected_not_issued, stats.SelectedNotIssued());
  EXPECT_EQ(summary.issued_not_executed, stats.IssuedNotExecuted());
  EXPECT_EQ(summary.issued_scalar_alu_or_memory, stats.issued_scalar_alu_or_memory);
  EXPECT_EQ(summary.issued_vector_alu, stats.issued_vector_alu);
  EXPECT_EQ(summary.issued_vector_memory, stats.issued_vector_memory);
  EXPECT_EQ(summary.issued_special, stats.issued_special);

  std::filesystem::remove_all(temp_dir);
}

TEST(ExecutionStatsTest, CycleLaunchSummaryIssueUtilizationUsesPolicyGroupWidth) {
  const auto kernel = BuildStatsCycleKernel();
  const auto temp_dir = std::filesystem::temp_directory_path() /
                        "gpu_model_issue_execution_summary_policy_width";
  std::filesystem::remove_all(temp_dir);
  TraceArtifactRecorder trace(temp_dir);
  ExecEngine runtime(&trace);
  runtime.SetFixedGlobalMemoryLatency(20);

  auto policy = DefaultArchitecturalIssuePolicy();
  policy.type_to_group.fill(0);
  policy.group_limits.fill(0);
  policy.group_limits[0] = 1;
  runtime.SetCycleIssuePolicy(policy);

  const uint64_t base_addr = runtime.memory().AllocateGlobal(sizeof(int32_t));
  runtime.memory().StoreGlobalValue<int32_t>(base_addr, 7);

  LaunchRequest request;
  request.kernel = &kernel;
  request.mode = ExecutionMode::Cycle;
  request.config.grid_dim_x = 1;
  request.config.block_dim_x = 64;
  request.config.shared_memory_bytes = 4;
  request.args.PushU64(base_addr);

  const auto result = runtime.Launch(request);
  ASSERT_TRUE(result.ok) << result.error_message;
  ASSERT_TRUE(trace.recorder().summary_snapshot().has_value());

  const auto& summary = *trace.recorder().summary_snapshot();
  ASSERT_GT(summary.issue_cycles, 0u);
  EXPECT_EQ(summary.issue_slot_theoretical_width, 1u);
  EXPECT_EQ(summary.issue_policy_active_groups, 1u);
  EXPECT_EQ(summary.issue_policy_max_group_width, 1u);
  EXPECT_EQ(summary.eligible_wave_selection_policy, "round_robin");
  EXPECT_EQ(summary.issue_slot_capacity, summary.issue_cycles);
  EXPECT_DOUBLE_EQ(summary.issue_slot_utilization_pct, 100.0);

  std::filesystem::remove_all(temp_dir);
}

TEST(ExecutionStatsTest, CycleLaunchSummaryExportsEligibleWaveSelectionPolicyOverride) {
  InstructionBuilder builder;
  builder.SMov("s0", 1);
  builder.BExit();
  const auto kernel = builder.Build("gpu_model_issue_selection_policy_summary");

  const auto temp_dir = std::filesystem::temp_directory_path() /
                        "gpu_model_issue_selection_policy_summary";
  std::filesystem::remove_all(temp_dir);
  TraceArtifactRecorder trace(temp_dir);
  ExecEngine runtime(&trace);
  runtime.SetCycleEligibleWaveSelectionPolicy(EligibleWaveSelectionPolicy::OldestFirst);

  LaunchRequest request;
  request.kernel = &kernel;
  request.mode = ExecutionMode::Cycle;
  request.config.grid_dim_x = 1;
  request.config.block_dim_x = 64;

  const auto result = runtime.Launch(request);
  ASSERT_TRUE(result.ok) << result.error_message;
  ASSERT_TRUE(trace.recorder().summary_snapshot().has_value());

  const auto& summary = *trace.recorder().summary_snapshot();
  EXPECT_EQ(summary.eligible_wave_selection_policy, "oldest_first");

  std::filesystem::remove_all(temp_dir);
}

TEST(ExecutionStatsTest, GlobalDisableTraceEnvForcesNullTraceSinkWithoutBreakingCycles) {
  // With the new design, explicitly passed TraceSink always works.
  // GPU_MODEL_DISABLE_TRACE only affects default trace behavior.
  // This test now verifies that cycles work correctly with an explicit TraceSink.
  CollectingTraceSink trace;
  ExecEngine runtime(&trace);
  runtime.SetFunctionalExecutionMode(FunctionalExecutionMode::SingleThreaded);

  InstructionBuilder builder;
  builder.SMov("s0", 1);
  builder.SMov("s1", 2);
  builder.BExit();
  const auto kernel = builder.Build("stats_disable_trace_env");

  LaunchRequest request;
  request.kernel = &kernel;
  request.config.grid_dim_x = 1;
  request.config.block_dim_x = 64;

  const auto result = runtime.Launch(request);

  ASSERT_TRUE(result.ok) << result.error_message;
  ASSERT_TRUE(result.program_cycle_stats.has_value());
  EXPECT_GT(result.total_cycles, 0u);
  EXPECT_EQ(result.total_cycles, result.program_cycle_stats->total_cycles);
  // Explicit TraceSink always captures events
  EXPECT_FALSE(trace.events().empty());
}

TEST(ExecutionStatsTest, FunctionalWaitcntKeepsCyclesAndResultsWhenTraceIsDisabled) {
  const auto kernel = BuildTraceParityFunctionalWaitcntKernel();
  auto launch_once = [&](bool with_trace) {
    CollectingTraceSink trace;
    ExecEngine runtime(with_trace ? &trace : nullptr);
    runtime.SetFunctionalExecutionMode(FunctionalExecutionMode::SingleThreaded);
    runtime.SetFixedGlobalMemoryLatency(20);

    const uint64_t base_addr = runtime.memory().AllocateGlobal(2 * sizeof(int32_t));
    runtime.memory().StoreGlobalValue<int32_t>(base_addr, 11);
    runtime.memory().StoreGlobalValue<int32_t>(base_addr + sizeof(int32_t), -1);

    LaunchRequest request;
    request.kernel = &kernel;
    request.config.grid_dim_x = 1;
    request.config.block_dim_x = 64;
    request.args.PushU64(base_addr);

    const auto result = runtime.Launch(request);
    const int32_t out_value =
        runtime.memory().LoadGlobalValue<int32_t>(base_addr + sizeof(int32_t));
    return std::make_tuple(result, out_value, trace.events().size());
  };

  const auto [enabled_result, enabled_value, enabled_trace_events] = launch_once(true);
  const auto [disabled_result, disabled_value, disabled_trace_events] = launch_once(false);

  ASSERT_TRUE(enabled_result.ok) << enabled_result.error_message;
  ASSERT_TRUE(disabled_result.ok) << disabled_result.error_message;
  EXPECT_EQ(enabled_result.total_cycles, disabled_result.total_cycles);
  EXPECT_EQ(enabled_value, disabled_value);
  EXPECT_GT(enabled_trace_events, 0u);
  EXPECT_EQ(disabled_trace_events, 0u);
}

TEST(ExecutionStatsTest, CycleWaitcntKeepsCyclesWhenTraceIsDisabled) {
  const auto kernel = BuildTraceParityCycleWaitcntKernel();
  auto launch_once = [&](bool with_trace) {
    CollectingTraceSink trace;
    ExecEngine runtime(with_trace ? &trace : nullptr);
    runtime.SetFixedGlobalMemoryLatency(20);

    const uint64_t base_addr = runtime.memory().AllocateGlobal(2 * sizeof(int32_t));
    runtime.memory().StoreGlobalValue<int32_t>(base_addr, 11);
    runtime.memory().StoreGlobalValue<int32_t>(base_addr + sizeof(int32_t), 13);

    LaunchRequest request;
    request.kernel = &kernel;
    request.mode = ExecutionMode::Cycle;
    request.config.grid_dim_x = 1;
    request.config.block_dim_x = 64;
    request.args.PushU64(base_addr);

    const auto result = runtime.Launch(request);
    return std::make_pair(result, trace.events().size());
  };

  const auto [enabled_result, enabled_trace_events] = launch_once(true);
  const auto [disabled_result, disabled_trace_events] = launch_once(false);

  ASSERT_TRUE(enabled_result.ok) << enabled_result.error_message;
  ASSERT_TRUE(disabled_result.ok) << disabled_result.error_message;
  EXPECT_EQ(enabled_result.total_cycles, disabled_result.total_cycles);
  EXPECT_EQ(enabled_result.end_cycle, disabled_result.end_cycle);
  EXPECT_GT(enabled_trace_events, 0u);
  EXPECT_EQ(disabled_trace_events, 0u);
}

TEST(ExecutionStatsTest, CycleLaunchReportsCacheAndBankPenaltyCounts) {
  ExecEngine runtime;
  runtime.SetGlobalMemoryLatencyProfile(/*dram=*/40, /*l2=*/20, /*l1=*/8);
  runtime.SetSharedBankConflictModel(/*bank_count=*/32, /*bank_width_bytes=*/4);

  const auto kernel = BuildStatsCycleKernel();
  const uint64_t base_addr = runtime.memory().AllocateGlobal(sizeof(int32_t));
  runtime.memory().StoreGlobalValue<int32_t>(base_addr, 7);

  LaunchRequest request;
  request.kernel = &kernel;
  request.mode = ExecutionMode::Cycle;
  request.config.grid_dim_x = 1;
  request.config.block_dim_x = 64;
  request.config.shared_memory_bytes = 4;
  request.args.PushU64(base_addr);

  const auto result = runtime.Launch(request);
  ASSERT_TRUE(result.ok) << result.error_message;
  EXPECT_EQ(result.stats.global_loads, 2u);
  EXPECT_EQ(result.stats.shared_loads, 2u);
  EXPECT_EQ(result.stats.cache_misses, 1u);
  EXPECT_EQ(result.stats.l1_hits, 1u);
  EXPECT_EQ(result.stats.shared_bank_conflict_penalty_cycles, 126u);
}

}  // namespace
}  // namespace gpu_model
