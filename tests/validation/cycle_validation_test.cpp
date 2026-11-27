#include <gtest/gtest.h>

#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "debug/trace/event.h"
#include "debug/trace/event_factory.h"
#include "debug/trace/document.h"
#include "debug/trace/sink.h"
#include "execution/stats/program_cycle_stats.h"
#include "gpu_arch/occupancy/occupancy_calculator.h"
#include "gpu_arch/device/gpu_arch_spec.h"
#include "instruction/isa/instruction_builder.h"
#include "runtime/exec_engine/exec_engine.h"
#include "tests/test_utils/trace_test_support.h"
#include "tests/validation/cycle_validator.h"

namespace gpu_model {
namespace {

// =============================================================================
// CycleValidator Unit Tests
// =============================================================================

TEST(CycleValidatorTest, MonotonicityPassesOnEmptyEvents) {
  const CycleTraceValidator validator;
  const auto result = validator.CheckMonotonicity({});
  EXPECT_TRUE(result.passed);
}

TEST(CycleValidatorTest, MonotonicityPassesOnIncreasingCycles) {
  CollectingTraceSink sink;
  sink.OnEvent(MakeTraceRuntimeLaunchEvent(10, "launch"));
  sink.OnEvent(MakeTraceRuntimeLaunchEvent(20, "block_placed"));
  sink.OnEvent(MakeTraceRuntimeLaunchEvent(30, "done"));

  const CycleTraceValidator validator;
  const auto result = validator.CheckMonotonicity(sink.events());
  EXPECT_TRUE(result.passed) << result.detail;
}

TEST(CycleValidatorTest, MonotonicityFailsOnDecreasingCycle) {
  CollectingTraceSink sink;
  sink.OnEvent(MakeTraceRuntimeLaunchEvent(100, "launch"));
  // Non-Launch event at cycle 50 goes backward within the same launch group
  TraceEvent stalled;
  stalled.kind = TraceEventKind::Stall;
  stalled.cycle = 50;
  stalled.display_name = "stall";
  stalled.message = "reason=warp_switch";
  sink.OnEvent(stalled);
  // Another non-Launch event at cycle 49 — still going backward
  TraceEvent stalled2;
  stalled2.kind = TraceEventKind::Stall;
  stalled2.cycle = 49;
  stalled2.display_name = "stall";
  stalled2.message = "reason=warp_switch";
  sink.OnEvent(stalled2);

  const CycleTraceValidator validator;
  const auto result = validator.CheckMonotonicity(sink.events());
  EXPECT_FALSE(result.passed) << result.detail;
  EXPECT_NE(result.detail.find("non-monotonic"), std::string::npos);
}

TEST(CycleValidatorTest, MonotonicityPassesOnLaunchReset) {
  // Launch events starting new groups with lower cycles is allowed
  // in per-launch mode (default).
  CollectingTraceSink sink;
  sink.OnEvent(MakeTraceRuntimeLaunchEvent(100, "first"));
  sink.OnEvent(MakeTraceRuntimeLaunchEvent(50, "second"));

  const CycleTraceValidator validator;
  const auto result = validator.CheckMonotonicity(sink.events());
  EXPECT_TRUE(result.passed) << result.detail;
}

TEST(CycleValidatorTest, MonotonicityPassesOnEqualCycles) {
  // Equal cycles (multiple events at the same cycle) are fine
  CollectingTraceSink sink;
  sink.OnEvent(MakeTraceRuntimeLaunchEvent(42, "event_a"));
  sink.OnEvent(MakeTraceRuntimeLaunchEvent(42, "event_b"));
  sink.OnEvent(MakeTraceRuntimeLaunchEvent(42, "event_c"));

  const CycleTraceValidator validator;
  const auto result = validator.CheckMonotonicity(sink.events());
  EXPECT_TRUE(result.passed) << result.detail;
}

TEST(CycleValidatorTest, NoNegativeCyclesPasses) {
  CollectingTraceSink sink;
  sink.OnEvent(MakeTraceRuntimeLaunchEvent(0, "first"));
  sink.OnEvent(MakeTraceRuntimeLaunchEvent(100, "second"));

  const CycleTraceValidator validator;
  const auto result = validator.CheckNoNegativeCycles(sink.events());
  EXPECT_TRUE(result.passed);
}

TEST(CycleValidatorTest, NoNegativeCyclesFailsOnUninitializedCycle) {
  TraceEvent bad_event;
  bad_event.kind = TraceEventKind::Launch;
  bad_event.cycle = UINT64_MAX;  // sentinel/uninitialized

  CollectingTraceSink sink;
  sink.OnEvent(bad_event);

  const CycleTraceValidator validator;
  const auto result = validator.CheckNoNegativeCycles(sink.events());
  EXPECT_FALSE(result.passed) << result.detail;
}

TEST(CycleValidatorTest, CausalityPassesOnWellOrderedEvents) {
  // Build a minimal but realistic event sequence
  CollectingTraceSink sink;
  sink.OnEvent(MakeTraceRuntimeLaunchEvent(10, "kernel=test arch=xcore1000"));

  TraceWaveView wave{
      .dpc_id = 0, .ap_id = 0, .peu_id = 0, .slot_id = 0,
      .block_id = 0, .wave_id = 0, .pc = 0,
  };

  sink.OnEvent(MakeTraceBlockPlacedEvent(
      0, 0, 0, 20, "block 0 placed"));

  sink.OnEvent(MakeTraceWaveLaunchEvent(
      wave, 30, "wave_start", TraceSlotModelKind::ResidentFixed));

  sink.OnEvent(MakeTraceWaveStepEvent(
      wave, 40, TraceSlotModelKind::ResidentFixed, "op=s_mov_b32"));

  sink.OnEvent(MakeTraceWaveExitEvent(
      wave, 50, TraceSlotModelKind::ResidentFixed));

  const CycleTraceValidator validator;
  const auto result = validator.CheckCausality(sink.events());
  EXPECT_TRUE(result.passed) << result.detail;
}

TEST(CycleValidatorTest, CausalityFailsWhenWaveStepPrecedesLaunch) {
  CollectingTraceSink sink;
  sink.OnEvent(MakeTraceRuntimeLaunchEvent(100, "launch"));

  TraceWaveView wave{
      .dpc_id = 0, .ap_id = 0, .peu_id = 0, .slot_id = 0,
      .block_id = 0, .wave_id = 0, .pc = 0,
  };

  // WaveLaunch at cycle 200
  sink.OnEvent(MakeTraceWaveLaunchEvent(
      wave, 200, "wave_start", TraceSlotModelKind::ResidentFixed));

  // WaveStep at cycle 50 — BEFORE the launch!
  sink.OnEvent(MakeTraceWaveStepEvent(
      wave, 50, TraceSlotModelKind::ResidentFixed, "op=s_mov_b32"));

  const CycleTraceValidator validator;
  const auto result = validator.CheckCausality(sink.events());
  EXPECT_FALSE(result.passed) << result.detail;
}

TEST(CycleValidatorTest, CausalityFailsWhenExitBeforeStep) {
  CollectingTraceSink sink;
  sink.OnEvent(MakeTraceRuntimeLaunchEvent(10, "launch"));

  TraceWaveView wave{
      .dpc_id = 0, .ap_id = 0, .peu_id = 0, .slot_id = 0,
      .block_id = 0, .wave_id = 0, .pc = 0,
  };

  sink.OnEvent(MakeTraceWaveLaunchEvent(
      wave, 20, "wave_start", TraceSlotModelKind::ResidentFixed));

  // Step at 40
  sink.OnEvent(MakeTraceWaveStepEvent(
      wave, 40, TraceSlotModelKind::ResidentFixed, "op=s_mov_b32"));

  // Exit at 30 — before step!
  sink.OnEvent(MakeTraceWaveExitEvent(
      wave, 30, TraceSlotModelKind::ResidentFixed));

  const CycleTraceValidator validator;
  const auto result = validator.CheckCausality(sink.events());
  EXPECT_FALSE(result.passed) << result.detail;
}

// =============================================================================
// Cycle Accounting Tests
// =============================================================================

TEST(CycleValidatorTest, CycleAccountingPassesWhenBalanced) {
  ProgramCycleStats stats;
  stats.total_cycles = 1000;
  stats.active_cycles = 800;
  stats.idle_cycles = 200;

  const CycleTraceValidator validator;
  const auto result = validator.CheckCycleAccounting(stats);
  EXPECT_TRUE(result.passed) << result.detail;
}

TEST(CycleValidatorTest, CycleAccountingFailsOnLargeMismatch) {
  ProgramCycleStats stats;
  stats.total_cycles = 1000;
  stats.active_cycles = 600;
  stats.idle_cycles = 100;  // sums to 700, not 1000

  const CycleTraceValidator validator;
  const auto result = validator.CheckCycleAccounting(stats);
  EXPECT_FALSE(result.passed) << result.detail;
}

// =============================================================================
// IPC Bounds Tests
// =============================================================================

TEST(CycleValidatorTest, IpcBoundsPassesOnReasonableIPC) {
  ProgramCycleStats stats;
  stats.instructions_executed = 10000;
  stats.active_cycles = 5000;  // IPC = 2.0

  const CycleTraceValidator validator;
  const auto result = validator.CheckIpcBounds(stats);
  EXPECT_TRUE(result.passed) << result.detail;
}

TEST(CycleValidatorTest, IpcBoundsFailsOnZeroActiveCycles) {
  ProgramCycleStats stats;
  stats.instructions_executed = 1000;
  stats.active_cycles = 0;  // IPC = 0

  const CycleTraceValidator validator;
  const auto result = validator.CheckIpcBounds(stats);
  EXPECT_FALSE(result.passed) << result.detail;
}

TEST(CycleValidatorTest, IpcBoundsFailsOnExtremelyHighIPC) {
  ProgramCycleStats stats;
  stats.instructions_executed = 100000;
  stats.active_cycles = 100;  // IPC = 1000 — way too high

  const CycleTraceValidator validator;
  const auto result = validator.CheckIpcBounds(stats);
  EXPECT_FALSE(result.passed) << result.detail;
}

// =============================================================================
// Full Validation Result Tests
// =============================================================================

TEST(CycleValidatorTest, ValidateReturnsAllChecks) {
  CollectingTraceSink sink;
  sink.OnEvent(MakeTraceRuntimeLaunchEvent(10, "kernel=test"));

  TraceWaveView wave{
      .dpc_id = 0, .ap_id = 0, .peu_id = 0, .slot_id = 0,
      .block_id = 0, .wave_id = 0, .pc = 0,
  };
  sink.OnEvent(MakeTraceBlockPlacedEvent(0, 0, 0, 20, "block 0"));
  sink.OnEvent(MakeTraceWaveLaunchEvent(
      wave, 30, "wave_start", TraceSlotModelKind::ResidentFixed));
  sink.OnEvent(MakeTraceWaveStepEvent(
      wave, 40, TraceSlotModelKind::ResidentFixed, "op=s_mov_b32"));
  sink.OnEvent(MakeTraceWaveExitEvent(
      wave, 50, TraceSlotModelKind::ResidentFixed));

  ProgramCycleStats cycle_stats;
  cycle_stats.total_cycles = 100;
  cycle_stats.active_cycles = 80;
  cycle_stats.idle_cycles = 20;
  cycle_stats.instructions_executed = 50;

  OccupancyResult occ;
  occ.occupancy_ratio = 0.75f;
  occ.max_waves_per_peu = 8;
  occ.wave_limiting_factor = "vgpr";

  const CycleTraceValidator validator;
  const auto result = validator.Validate(
      sink.events(), nullptr, &cycle_stats, &occ, nullptr);

  EXPECT_GT(result.checks.size(), 0u);
  EXPECT_EQ(result.PassCount() + result.FailCount(), result.checks.size());

  const auto failures = result.Failures();
  for (const auto& failure : failures) {
    EXPECT_TRUE(failure.suggestion.has_value())
        << "check '" << failure.name << "' failed without suggestion";
  }
}

TEST(CycleValidatorTest, ValidateReturnsResultWithSuggestionOnFailure) {
  // Build a trace that fails monotonicity (non-Launch events going backward)
  CollectingTraceSink sink;
  sink.OnEvent(MakeTraceRuntimeLaunchEvent(100, "first"));
  TraceEvent ev;
  ev.kind = TraceEventKind::WaveStep;
  ev.cycle = 90;
  ev.display_name = "step";
  ev.message = "op=s_mov";
  sink.OnEvent(ev);
  TraceEvent ev2;
  ev2.kind = TraceEventKind::WaveStep;
  ev2.cycle = 50;  // backward within the same launch group
  ev2.display_name = "step";
  ev2.message = "op=s_mov";
  sink.OnEvent(ev2);

  const CycleTraceValidator validator;
  const auto result = validator.Validate(sink.events());

  EXPECT_FALSE(result.AllPassed());
  EXPECT_EQ(result.FailCount(), 1u);

  const auto failures = result.Failures();
  ASSERT_EQ(failures.size(), 1u);
  EXPECT_EQ(failures[0].name, "cycle_monotonicity");
  EXPECT_TRUE(failures[0].suggestion.has_value());
}

// =============================================================================
// Utilization vs Occupancy Tests
// =============================================================================

TEST(CycleValidatorTest, UtilizationVsOccupancyPassesWhenUtilBelowOcc) {
  TraceSummarySnapshot summary;
  summary.active_utilization_pct = 50.0;  // 50% active

  OccupancyResult occ;
  occ.occupancy_ratio = 0.75f;  // 75% theoretical

  const CycleTraceValidator validator;
  const auto result = validator.CheckUtilizationVsOccupancy(summary, occ);
  EXPECT_TRUE(result.passed) << result.detail;
}

TEST(CycleValidatorTest, UtilizationVsOccupancyFailsWhenUtilFarExceedsOcc) {
  TraceSummarySnapshot summary;
  summary.active_utilization_pct = 95.0;  // 95% active

  OccupancyResult occ;
  occ.occupancy_ratio = 0.50f;  // 50% theoretical — util should not exceed this by much

  const CycleTraceValidator validator;
  const auto result = validator.CheckUtilizationVsOccupancy(summary, occ);
  EXPECT_FALSE(result.passed) << result.detail;
}

// =============================================================================
// Wave Accounting Tests
// =============================================================================

TEST(CycleValidatorTest, WaveAccountingPassesWithBalancedLaunchesAndExits) {
  CollectingTraceSink sink;
  const TraceWaveView wave{
      .dpc_id = 0, .ap_id = 0, .peu_id = 0, .slot_id = 0,
      .block_id = 0, .wave_id = 0, .pc = 0,
  };
  sink.OnEvent(MakeTraceWaveLaunchEvent(
      wave, 10, "wave_start", TraceSlotModelKind::None));
  sink.OnEvent(MakeTraceWaveExitEvent(
      wave, 50, TraceSlotModelKind::None));

  const CycleTraceValidator validator;
  const auto result = validator.CheckWaveAccounting(sink.events(), nullptr);
  EXPECT_TRUE(result.passed) << result.detail;
}

TEST(CycleValidatorTest, WaveAccountingPassesWithSummaryAllCompleted) {
  CollectingTraceSink sink;
  // Only WaveLaunch events in the trace, but summary says all completed
  const TraceWaveView wave{
      .dpc_id = 0, .ap_id = 0, .peu_id = 0, .slot_id = 0,
      .block_id = 0, .wave_id = 0, .pc = 0,
  };
  sink.OnEvent(MakeTraceWaveLaunchEvent(
      wave, 10, "wave_start", TraceSlotModelKind::None));

  TraceSummarySnapshot summary;
  summary.waves_launched = 4;
  summary.waves_completed = 4;  // All launched waves completed

  const CycleTraceValidator validator;
  const auto result = validator.CheckWaveAccounting(sink.events(), &summary);
  EXPECT_TRUE(result.passed) << result.detail;
}

// =============================================================================
// Resource Stall at High Occupancy Tests
// =============================================================================

TEST(CycleValidatorTest, ResourceStallAtHighOccupancyPassesWithContention) {
  ProgramCycleStats stats;
  stats.stall_resource = 100;

  OccupancyResult occ;
  occ.occupancy_ratio = 0.80f;
  occ.max_waves_per_peu = 8;

  const CycleTraceValidator validator;
  const auto result = validator.CheckResourceStallAtHighOccupancy(stats, occ);
  EXPECT_TRUE(result.passed) << result.detail;
}

TEST(CycleValidatorTest, ResourceStallAtHighOccupancyPassesWhenOccLow) {
  ProgramCycleStats stats;
  stats.stall_resource = 0;

  OccupancyResult occ;
  occ.occupancy_ratio = 0.30f;  // Low occupancy, no resource contention expected
  occ.max_waves_per_peu = 4;

  const CycleTraceValidator validator;
  const auto result = validator.CheckResourceStallAtHighOccupancy(stats, occ);
  EXPECT_TRUE(result.passed) << result.detail;
}

// =============================================================================
// Min Cycle Estimate Tests
// =============================================================================

TEST(CycleValidatorTest, MinCycleEstimatePassesOnRealisticWork) {
  ProgramCycleStats stats;
  stats.total_cycles = 1000;
  stats.instructions_executed = 500;

  GpuArchSpec spec;
  // All issue limits default to 1, so total issue width = 7

  const CycleTraceValidator validator;
  const auto result = validator.CheckMinCycleEstimate(stats, spec);
  EXPECT_TRUE(result.passed) << result.detail;
}

TEST(CycleValidatorTest, MinCycleEstimateFailsOnImpossiblyFast) {
  ProgramCycleStats stats;
  stats.total_cycles = 10;
  stats.instructions_executed = 1000;  // 1000 instructions in 10 cycles

  GpuArchSpec spec;
  // With defaults, each of 7 issue types = 1, so total issue width = 7

  const CycleTraceValidator validator;
  const auto result = validator.CheckMinCycleEstimate(stats, spec);
  EXPECT_FALSE(result.passed) << result.detail;
}

// =============================================================================
// ValidationConfig customization
// =============================================================================

TEST(CycleValidatorTest, CustomThresholdsChangeValidationBehavior) {
  ValidationConfig strict_config;
  strict_config.ipc_lower_bound = 1.0;   // Require at least IPC 1.0
  strict_config.ipc_upper_bound = 2.0;   // At most IPC 2.0

  const CycleTraceValidator strict_validator(strict_config);

  ProgramCycleStats stats;
  stats.instructions_executed = 500;
  stats.active_cycles = 100;  // IPC = 5.0 — violates both bounds with strict config

  const auto result = strict_validator.CheckIpcBounds(stats);
  EXPECT_FALSE(result.passed) << result.detail;

  // With default config (upper = 4.0, lower = 0.001), IPC=5.0 still fails upper
  const CycleTraceValidator default_validator;
  const auto default_result = default_validator.CheckIpcBounds(stats);
  EXPECT_FALSE(default_result.passed) << default_result.detail;
}

TEST(CycleValidatorTest, RelaxedConfigLetsMarginalValuesPass) {
  ValidationConfig relaxed;
  relaxed.ipc_upper_bound = 10.0;  // Allow up to IPC 10

  const CycleTraceValidator validator(relaxed);

  ProgramCycleStats stats;
  stats.instructions_executed = 500;
  stats.active_cycles = 100;  // IPC = 5.0

  const auto result = validator.CheckIpcBounds(stats);
  EXPECT_TRUE(result.passed) << result.detail;
}

// =============================================================================
// Integration Test: Validate a Real ExecEngine Trace
// =============================================================================

TEST(CycleValidatorIntegrationTest, ValidatesSmokeKernelTrace) {
  CollectingTraceSink sink;
  ExecEngine runtime(&sink);
  InstructionBuilder builder;
  builder.SMov("s0", 42);
  builder.VMov("v0", 1);
  builder.VAdd("v1", "v0", "v0");
  builder.BExit();
  const auto kernel = builder.Build("smoke_kernel");

  LaunchRequest request;
  request.kernel = &kernel;
  request.config.grid_dim_x = 1;
  request.config.block_dim_x = 64;

  const auto launch_result = runtime.Launch(request);
  ASSERT_TRUE(launch_result.ok) << launch_result.error_message;

  const CycleTraceValidator validator;
  const auto events = sink.events();
  ASSERT_GT(events.size(), 0u) << "no trace events recorded";

  // Validate with no summary/stats (just event-level checks)
  const auto result = validator.Validate(events);
  EXPECT_TRUE(result.AllPassed()) << result.ToString();
}

TEST(CycleValidatorIntegrationTest, ValidatesCycleModeKernelTrace) {
  CollectingTraceSink sink;
  ExecEngine runtime(&sink);
  InstructionBuilder builder;
  builder.SMov("s0", 42);
  builder.VMov("v0", 1);
  builder.VAdd("v1", "v0", "v0");
  builder.BExit();
  const auto kernel = builder.Build("cycle_smoke_kernel");

  LaunchRequest request;
  request.kernel = &kernel;
  request.config.grid_dim_x = 1;
  request.config.block_dim_x = 64;
  request.mode = ExecutionMode::Cycle;

  const auto launch_result = runtime.Launch(request);
  ASSERT_TRUE(launch_result.ok) << launch_result.error_message;

  const CycleTraceValidator validator;
  const auto events = sink.events();
  ASSERT_GT(events.size(), 0u) << "no trace events recorded";

  const auto result = validator.Validate(events);
  EXPECT_TRUE(result.AllPassed()) << result.ToString();
}

TEST(CycleValidatorIntegrationTest, ValidatesMultiWaveKernelTrace) {
  // Build a kernel that naturally generates multiple waves without requiring
  // kernel arguments (no SLoadArg).
  CollectingTraceSink sink;
  ExecEngine runtime(&sink);
  InstructionBuilder builder;
  // Pure compute: each wave does scalar and vector work
  for (int i = 0; i < 10; ++i) {
    builder.SMov("s0", static_cast<uint32_t>(i));
  }
  builder.VMov("v0", 1);
  builder.VAdd("v1", "v0", "v0");
  builder.BExit();
  const auto kernel = builder.Build("multi_wave_compute_kernel");

  LaunchRequest request;
  request.kernel = &kernel;
  request.config.grid_dim_x = 2;
  request.config.block_dim_x = 64;

  const auto launch_result = runtime.Launch(request);
  ASSERT_TRUE(launch_result.ok) << launch_result.error_message;

  const CycleTraceValidator validator;
  const auto events = sink.events();
  ASSERT_GT(events.size(), 0u);

  const auto result = validator.Validate(events);

  EXPECT_GT(result.checks.size(), 0u);
  EXPECT_TRUE(result.AllPassed()) << result.ToString();
}

TEST(CycleValidatorIntegrationTest, ValidatesAcrossMultipleLaunches) {
  CollectingTraceSink sink;
  ExecEngine runtime(&sink);

  InstructionBuilder builder;
  builder.SMov("s0", 1);
  builder.BExit();
  const auto kernel = builder.Build("multi_launch_kernel");

  // First launch
  {
    LaunchRequest req;
    req.kernel = &kernel;
    req.config.grid_dim_x = 1;
    req.config.block_dim_x = 64;
    const auto result = runtime.Launch(req);
    ASSERT_TRUE(result.ok);
  }

  // Second launch
  {
    LaunchRequest req;
    req.kernel = &kernel;
    req.config.grid_dim_x = 2;
    req.config.block_dim_x = 64;
    const auto result = runtime.Launch(req);
    ASSERT_TRUE(result.ok);
  }

  const CycleTraceValidator validator;
  const auto events = sink.events();
  ASSERT_GT(events.size(), 0u);

  const auto result = validator.Validate(events);
  EXPECT_TRUE(result.AllPassed()) << result.ToString();
}

// =============================================================================
// Result formatting tests
// =============================================================================

TEST(CycleValidatorTest, ResultToStringContainsSummary) {
  CycleValidationResult r;
  CheckResult pass;
  pass.name = "test_check";
  pass.passed = true;
  pass.detail = "everything is fine";
  r.checks.push_back(pass);

  const std::string s = r.ToString();
  EXPECT_NE(s.find("[PASS]"), std::string::npos);
  EXPECT_NE(s.find("test_check"), std::string::npos);
  EXPECT_NE(s.find("Passed: 1 / 1"), std::string::npos);
  EXPECT_NE(s.find("Failed: 0"), std::string::npos);
}

TEST(CycleValidatorTest, ResultFailuresReturnsOnlyFailed) {
  CycleValidationResult r;

  CheckResult pass;
  pass.name = "pass_check";
  pass.passed = true;
  pass.detail = "ok";
  r.checks.push_back(pass);

  CheckResult fail;
  fail.name = "fail_check";
  fail.passed = false;
  fail.detail = "not ok";
  r.checks.push_back(fail);

  const auto failures = r.Failures();
  ASSERT_EQ(failures.size(), 1u);
  EXPECT_EQ(failures[0].name, "fail_check");

  EXPECT_EQ(r.PassCount(), 1u);
  EXPECT_EQ(r.FailCount(), 1u);
  EXPECT_FALSE(r.AllPassed());
}

// =============================================================================
// Edge Case Tests
// =============================================================================

TEST(CycleValidatorTest, ValidateWithNoEventsPassesTrivially) {
  const CycleTraceValidator validator;
  const auto result = validator.Validate(std::vector<TraceEvent>{});
  EXPECT_TRUE(result.AllPassed()) << result.ToString();
}

TEST(CycleValidatorTest, SingleEventTracePasses) {
  CollectingTraceSink sink;
  sink.OnEvent(MakeTraceRuntimeLaunchEvent(0, "single launch"));

  const CycleTraceValidator validator;
  const auto result = validator.Validate(sink.events());
  EXPECT_TRUE(result.AllPassed()) << result.ToString();
}

TEST(CycleValidatorTest, ManyEventsAtSameCyclePasses) {
  // Events all at cycle 0 — valid monotonicity (non-decreasing)
  CollectingTraceSink sink;
  for (int i = 0; i < 100; ++i) {
    sink.OnEvent(MakeTraceRuntimeLaunchEvent(0, "event " + std::to_string(i)));
  }

  const CycleTraceValidator validator;
  const auto result = validator.Validate(sink.events());
  EXPECT_TRUE(result.AllPassed()) << result.ToString();
}

TEST(CycleValidatorTest, CheckStallWaitcntWithNoStalls) {
  TraceSummarySnapshot summary;
  summary.stall_waitcnt_global = 0;
  summary.stall_waitcnt_shared = 0;
  summary.stall_waitcnt_private = 0;
  summary.stall_warp_switch = 0;
  summary.stall_barrier_slot = 0;
  summary.stall_other = 0;
  summary.global_loads = 0;
  summary.global_stores = 0;
  summary.gpu_tot_sim_insn = 0;

  const CycleTraceValidator validator;
  const auto result = validator.CheckStallWaitcntForMemoryBound(summary);
  EXPECT_TRUE(result.passed) << result.detail;
}

TEST(CycleValidatorTest, CheckStallWaitcntWithMemoryOpsButNoStalls) {
  TraceSummarySnapshot summary;
  summary.stall_waitcnt_global = 0;
  summary.stall_waitcnt_shared = 0;
  summary.stall_waitcnt_private = 0;
  summary.stall_warp_switch = 0;
  summary.stall_barrier_slot = 0;
  summary.stall_other = 0;
  summary.global_loads = 100;  // memory ops exist
  summary.global_stores = 50;
  summary.gpu_tot_sim_insn = 200;

  const CycleTraceValidator validator;
  const auto result = validator.CheckStallWaitcntForMemoryBound(summary);
  EXPECT_FALSE(result.passed) << result.detail;
  EXPECT_TRUE(result.suggestion.has_value());
}

}  // namespace
}  // namespace gpu_model
