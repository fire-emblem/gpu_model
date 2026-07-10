# Issue Execution Global Stats Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add unified instruction execution, issue bundle, and global stats counters without changing memory model latency/residency or runtime API behavior.

**Architecture:** Introduce a small issue/execution stats helper layer under `execution/stats` and reuse existing issue classification sources under `execution/internal/issue_logic`. Execution producers record selected bundles, issued instructions, and executed instructions; trace renderers remain consumers only.

**Tech Stack:** C++20, CMake, GoogleTest, existing `gpu_model` static library and `gpu_model_tests`.

---

## File Structure

- Create: `src/execution/stats/issue_stats_recorder.h`
  - Defines `IssueTypeCounters` helpers and inline recording functions for `ProgramCycleStats`.
- Modify: `src/execution/stats/program_cycle_stats.h`
  - Adds selected/issued/executed counters, bundle counters, per issue type counters, and derived metrics.
- Modify: `src/execution/stats/program_cycle_tracker.cpp`
  - Routes executed instruction accounting through the new stats helper and keeps legacy `instructions_executed` synchronized.
- Modify: `src/execution/internal/cost_model/cycle_types.cpp`
  - Uses the new executed-instruction helper from `AccumulateProgramCycleStep`.
- Modify: `src/execution/internal/cost_model/cycle_types.h`
  - Includes the helper declaration where needed.
- Modify: `src/execution/cycle/cycle_exec_engine.cpp`
  - Records issue bundle selection and issued instruction counters in the modeled cycle path.
- Modify: `src/execution/encoded/program_object_exec_engine.cpp`
  - Records issue bundle selection and issued instruction counters in encoded cycle and encoded functional paths.
- Modify: `src/execution/internal/issue_logic/encoded_issue_type.h`
  - Reuse current encoded issue type mapping; only add small helper if needed for branch `s_branch`.
- Test: `tests/runtime/program_cycle_stats_test.cpp`
  - Adds derived metric and no-stall stats consistency tests.
- Test: `tests/runtime/executed_flow_program_cycle_stats_test.cpp`
  - Adds tracker-level selected/issued/executed and bundle-width tests.
- Test: `tests/execution/internal/issue_scheduler_test.cpp`
  - Adds helper-level bundle recording checks without changing scheduler behavior.
- Modify: `docs/module-development-status.md`
  - Records new issue/execution global stats observability once implementation passes.
- Modify: `task_plan.md`
  - Records the completed active track item once implementation passes.
- Modify: `CMakeLists.txt`
  - No new `.cpp` is planned; helper is header-only. If implementation grows beyond inline helpers, add `src/execution/stats/issue_stats_recorder.cpp` next to `program_cycle_tracker.cpp`.

---

### Task 1: ProgramCycleStats Issue Counter Surface

**Files:**
- Modify: `src/execution/stats/program_cycle_stats.h`
- Create: `src/execution/stats/issue_stats_recorder.h`
- Test: `tests/runtime/program_cycle_stats_test.cpp`

- [ ] **Step 1: Write the failing derived metrics test**

Append to `tests/runtime/program_cycle_stats_test.cpp`:

```cpp
TEST(ProgramCycleStatsTest, IssueBundleDerivedMetricsWork) {
  ProgramCycleStats stats;
  stats.issue_bundle_count = 3;
  stats.issue_cycles = 3;
  stats.sum_bundle_width = 7;
  stats.max_bundle_width = 3;
  stats.issued_instructions = 7;

  EXPECT_DOUBLE_EQ(stats.AverageBundleWidth(), 7.0 / 3.0);
  EXPECT_DOUBLE_EQ(stats.IssuedPerIssueCycle(), 7.0 / 3.0);
  EXPECT_DOUBLE_EQ(stats.IssueSlotUtilization(4), 7.0 / 12.0);
  EXPECT_EQ(stats.max_bundle_width, 3u);
}

TEST(ProgramCycleStatsTest, IssueBundleDerivedMetricsHandleZeroDenominators) {
  ProgramCycleStats stats;

  EXPECT_DOUBLE_EQ(stats.AverageBundleWidth(), 0.0);
  EXPECT_DOUBLE_EQ(stats.IssuedPerIssueCycle(), 0.0);
  EXPECT_DOUBLE_EQ(stats.IssueSlotUtilization(0), 0.0);
  EXPECT_DOUBLE_EQ(stats.IssueSlotUtilization(4), 0.0);
}
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```bash
cmake --build --preset dev-fast
./build-ninja/tests/gpu_model_tests --gtest_filter='ProgramCycleStatsTest.IssueBundleDerivedMetrics*'
```

Expected: compile failure because `ProgramCycleStats` has no `issue_bundle_count`, `issue_cycles`, `sum_bundle_width`, `max_bundle_width`, `issued_instructions`, or derived methods yet.

- [ ] **Step 3: Add counters and derived metrics**

In `src/execution/stats/program_cycle_stats.h`, add these fields after `instructions_executed`:

```cpp
  uint64_t selected_instructions = 0;  // Scheduler selected candidates.
  uint64_t issued_instructions = 0;    // Instructions that entered issue / WaveStep.
  uint64_t executed_instructions = 0;  // Instructions accounted after semantic execution.
```

Add these fields before `Cycle Breakdown`:

```cpp
  // === Issue Bundle Statistics ===
  uint64_t issue_bundle_count = 0;
  uint64_t issue_cycles = 0;
  uint64_t sum_bundle_width = 0;
  uint64_t max_bundle_width = 0;

  uint64_t issued_branch = 0;
  uint64_t issued_scalar_alu_or_memory = 0;
  uint64_t issued_vector_alu = 0;
  uint64_t issued_vector_memory = 0;
  uint64_t issued_local_data_share = 0;
  uint64_t issued_global_data_share_or_export = 0;
  uint64_t issued_special = 0;
```

Add these methods near existing derived metrics:

```cpp
  double AverageBundleWidth() const {
    return issue_bundle_count > 0
               ? static_cast<double>(sum_bundle_width) / issue_bundle_count
               : 0.0;
  }

  double IssuedPerIssueCycle() const {
    return issue_cycles > 0 ? static_cast<double>(issued_instructions) / issue_cycles : 0.0;
  }

  double IssueSlotUtilization(uint64_t theoretical_width) const {
    const uint64_t denominator = issue_cycles * theoretical_width;
    return denominator > 0 ? static_cast<double>(issued_instructions) / denominator : 0.0;
  }
```

- [ ] **Step 4: Add the header-only stats recorder**

Create `src/execution/stats/issue_stats_recorder.h`:

```cpp
#pragma once

#include <algorithm>
#include <span>

#include "execution/stats/program_cycle_stats.h"
#include "gpu_arch/issue_config/issue_config.h"

namespace gpu_model {

struct InstructionIssueClass {
  ExecutedStepClass step_class = ExecutedStepClass::Other;
  ArchitecturalIssueType issue_type = ArchitecturalIssueType::Special;
};

inline void IncrementIssuedTypeCounter(ProgramCycleStats& stats,
                                       ArchitecturalIssueType issue_type) {
  switch (issue_type) {
    case ArchitecturalIssueType::Branch:
      ++stats.issued_branch;
      return;
    case ArchitecturalIssueType::ScalarAluOrMemory:
      ++stats.issued_scalar_alu_or_memory;
      return;
    case ArchitecturalIssueType::VectorAlu:
      ++stats.issued_vector_alu;
      return;
    case ArchitecturalIssueType::VectorMemory:
      ++stats.issued_vector_memory;
      return;
    case ArchitecturalIssueType::LocalDataShare:
      ++stats.issued_local_data_share;
      return;
    case ArchitecturalIssueType::GlobalDataShareOrExport:
      ++stats.issued_global_data_share_or_export;
      return;
    case ArchitecturalIssueType::Special:
      ++stats.issued_special;
      return;
  }
}

inline void RecordIssueBundle(ProgramCycleStats& stats,
                              std::span<const InstructionIssueClass> selected_classes) {
  if (selected_classes.empty()) {
    return;
  }
  ++stats.issue_bundle_count;
  ++stats.issue_cycles;
  stats.selected_instructions += selected_classes.size();
  stats.sum_bundle_width += selected_classes.size();
  stats.max_bundle_width =
      std::max<uint64_t>(stats.max_bundle_width, selected_classes.size());
}

inline void RecordIssuedInstruction(ProgramCycleStats& stats,
                                    const InstructionIssueClass& issue_class) {
  ++stats.issued_instructions;
  IncrementIssuedTypeCounter(stats, issue_class.issue_type);
}

inline void RecordExecutedInstruction(ProgramCycleStats& stats) {
  ++stats.executed_instructions;
  ++stats.instructions_executed;
}

}  // namespace gpu_model
```

- [ ] **Step 5: Run test to verify it passes**

Run:

```bash
cmake --build --preset dev-fast
./build-ninja/tests/gpu_model_tests --gtest_filter='ProgramCycleStatsTest.IssueBundleDerivedMetrics*'
```

Expected: both new tests pass.

---

### Task 2: Stats Recorder Unit Coverage

**Files:**
- Modify: `tests/execution/internal/issue_scheduler_test.cpp`
- Modify: `src/execution/stats/issue_stats_recorder.h`

- [ ] **Step 1: Write failing recorder tests**

Append to `tests/execution/internal/issue_scheduler_test.cpp`:

```cpp
#include "execution/stats/issue_stats_recorder.h"
```

Add tests:

```cpp
TEST(IssueStatsRecorderTest, RecordsSelectedBundleWidthAndIssuedTypeCounters) {
  ProgramCycleStats stats;
  const InstructionIssueClass selected[] = {
      {.step_class = ExecutedStepClass::ScalarAlu,
       .issue_type = ArchitecturalIssueType::ScalarAluOrMemory},
      {.step_class = ExecutedStepClass::VectorAlu,
       .issue_type = ArchitecturalIssueType::VectorAlu},
      {.step_class = ExecutedStepClass::VectorMem,
       .issue_type = ArchitecturalIssueType::VectorMemory},
  };

  RecordIssueBundle(stats, selected);
  for (const auto& issue_class : selected) {
    RecordIssuedInstruction(stats, issue_class);
  }

  EXPECT_EQ(stats.issue_bundle_count, 1u);
  EXPECT_EQ(stats.issue_cycles, 1u);
  EXPECT_EQ(stats.selected_instructions, 3u);
  EXPECT_EQ(stats.issued_instructions, 3u);
  EXPECT_EQ(stats.sum_bundle_width, 3u);
  EXPECT_EQ(stats.max_bundle_width, 3u);
  EXPECT_EQ(stats.issued_scalar_alu_or_memory, 1u);
  EXPECT_EQ(stats.issued_vector_alu, 1u);
  EXPECT_EQ(stats.issued_vector_memory, 1u);
}

TEST(IssueStatsRecorderTest, RecordsExecutedInstructionWithLegacyCounter) {
  ProgramCycleStats stats;

  RecordExecutedInstruction(stats);
  RecordExecutedInstruction(stats);

  EXPECT_EQ(stats.executed_instructions, 2u);
  EXPECT_EQ(stats.instructions_executed, 2u);
}
```

- [ ] **Step 2: Run tests to verify they fail if Task 1 is not complete**

Run:

```bash
cmake --build --preset dev-fast
./build-ninja/tests/gpu_model_tests --gtest_filter='IssueStatsRecorderTest.*'
```

Expected after Task 1: pass. Expected before Task 1: compile failure because `issue_stats_recorder.h` does not exist.

- [ ] **Step 3: Adjust helper only if compile requires it**

If the array does not bind to `std::span`, call explicitly:

```cpp
RecordIssueBundle(stats, std::span<const InstructionIssueClass>(selected));
```

- [ ] **Step 4: Run tests to verify pass**

Run:

```bash
cmake --build --preset dev-fast
./build-ninja/tests/gpu_model_tests --gtest_filter='IssueStatsRecorderTest.*'
```

Expected: 2 tests pass.

---

### Task 3: ProgramCycleTracker Executed Counter Sync

**Files:**
- Modify: `src/execution/stats/program_cycle_tracker.cpp`
- Test: `tests/runtime/executed_flow_program_cycle_stats_test.cpp`

- [ ] **Step 1: Write failing tracker test**

Append to `tests/runtime/executed_flow_program_cycle_stats_test.cpp`:

```cpp
TEST(ExecutedFlowProgramCycleStatsTest,
     ProgramCycleTrackerKeepsExecutedAndLegacyInstructionCountersInSync) {
  ProgramCycleTracker agg;
  agg.MarkWaveLaunched(/*wave_id=*/0);
  agg.BeginWaveWork(/*wave_id=*/0, ExecutedStepClass::VectorAlu, /*cost_cycles=*/4);
  for (int i = 0; i < 4; ++i) {
    agg.AdvanceOneTick();
  }
  agg.MarkWaveCompleted(/*wave_id=*/0);

  const auto stats = agg.Finish();
  EXPECT_EQ(stats.executed_instructions, 1u);
  EXPECT_EQ(stats.instructions_executed, 1u);
}
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```bash
cmake --build --preset dev-fast
./build-ninja/tests/gpu_model_tests --gtest_filter='ExecutedFlowProgramCycleStatsTest.ProgramCycleTrackerKeepsExecutedAndLegacyInstructionCountersInSync'
```

Expected: test fails because `executed_instructions` remains 0 while legacy `instructions_executed` is 1.

- [ ] **Step 3: Route tracker execution accounting through helper**

Modify `src/execution/stats/program_cycle_tracker.cpp`:

Add include:

```cpp
#include "execution/stats/issue_stats_recorder.h"
```

In `ProgramCycleTracker::BeginWaveWork`, replace:

```cpp
  ++stats_.instructions_executed;
```

with:

```cpp
  RecordExecutedInstruction(stats_);
```

- [ ] **Step 4: Run focused tracker tests**

Run:

```bash
cmake --build --preset dev-fast
./build-ninja/tests/gpu_model_tests --gtest_filter='ExecutedFlowProgramCycleStatsTest.ProgramCycleTrackerKeepsExecutedAndLegacyInstructionCountersInSync:ExecutedFlowProgramCycleStatsTest.ProgramCycleTrackerAccumulatesWaveWorkByTick:ExecutedFlowProgramCycleStatsTest.WeightedProgramCycleTrackerKeepsBucketSumConsistent'
```

Expected: all selected tests pass.

---

### Task 4: Cost Model Executed Counter Sync

**Files:**
- Modify: `src/execution/internal/cost_model/cycle_types.cpp`
- Test: `tests/runtime/program_cycle_stats_test.cpp`

- [ ] **Step 1: Write failing cost-model-facing test**

Append to `tests/runtime/program_cycle_stats_test.cpp`:

```cpp
TEST(ProgramCycleStatsTest, CycleModeKeepsExecutedAndLegacyInstructionCountersInSync) {
  ExecEngine runtime;
  auto kernel = BuildSimpleVectorAluKernel();

  LaunchRequest request;
  request.kernel = &kernel;
  request.config.grid_dim_x = 1;
  request.config.block_dim_x = 64;
  request.mode = ExecutionMode::Cycle;

  const auto result = runtime.Launch(request);
  ASSERT_TRUE(result.ok) << result.error_message;
  ASSERT_TRUE(result.program_cycle_stats.has_value());

  const auto& stats = *result.program_cycle_stats;
  EXPECT_GT(stats.executed_instructions, 0u);
  EXPECT_EQ(stats.executed_instructions, stats.instructions_executed);
}
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```bash
cmake --build --preset dev-fast
./build-ninja/tests/gpu_model_tests --gtest_filter='ProgramCycleStatsTest.CycleModeKeepsExecutedAndLegacyInstructionCountersInSync'
```

Expected: test fails because `AccumulateProgramCycleStep` currently updates class counters but does not update `executed_instructions`.

- [ ] **Step 3: Update `AccumulateProgramCycleStep`**

Modify `src/execution/internal/cost_model/cycle_types.cpp`:

Add include:

```cpp
#include "execution/stats/issue_stats_recorder.h"
```

At the start of `AccumulateProgramCycleStep`, before bucket switch:

```cpp
  RecordExecutedInstruction(stats);
```

Remove any separate `program_cycle_stats_->instructions_executed += 1` calls in `src/execution/cycle/cycle_exec_engine.cpp` that would now double count modeled cycle execution. Specifically remove:

```cpp
          // Track total instructions
          program_cycle_stats_->instructions_executed += 1;
```

- [ ] **Step 4: Run focused stats tests**

Run:

```bash
cmake --build --preset dev-fast
./build-ninja/tests/gpu_model_tests --gtest_filter='ProgramCycleStatsTest.CycleModeKeepsExecutedAndLegacyInstructionCountersInSync:ProgramCycleStatsTest.TracksInstructionsAndWaves'
```

Expected: both tests pass.

---

### Task 5: Modeled Cycle Issue Bundle Recording

**Files:**
- Modify: `src/execution/cycle/cycle_exec_engine.cpp`
- Test: `tests/runtime/program_cycle_stats_test.cpp`

- [ ] **Step 1: Write failing modeled cycle issue stats test**

Append to `tests/runtime/program_cycle_stats_test.cpp`:

```cpp
TEST(ProgramCycleStatsTest, CycleModeRecordsSelectedIssuedAndBundleCounters) {
  ExecEngine runtime;
  auto kernel = BuildSimpleVectorAluKernel();

  LaunchRequest request;
  request.kernel = &kernel;
  request.config.grid_dim_x = 1;
  request.config.block_dim_x = 64;
  request.mode = ExecutionMode::Cycle;

  const auto result = runtime.Launch(request);
  ASSERT_TRUE(result.ok) << result.error_message;
  ASSERT_TRUE(result.program_cycle_stats.has_value());

  const auto& stats = *result.program_cycle_stats;
  EXPECT_GT(stats.issue_bundle_count, 0u);
  EXPECT_GT(stats.selected_instructions, 0u);
  EXPECT_GT(stats.issued_instructions, 0u);
  EXPECT_EQ(stats.selected_instructions, stats.issued_instructions);
  EXPECT_EQ(stats.issued_instructions, stats.executed_instructions);
  EXPECT_GE(stats.sum_bundle_width, stats.issue_bundle_count);
  EXPECT_GE(stats.max_bundle_width, 1u);
  EXPECT_GT(stats.issued_vector_alu, 0u);
}
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```bash
cmake --build --preset dev-fast
./build-ninja/tests/gpu_model_tests --gtest_filter='ProgramCycleStatsTest.CycleModeRecordsSelectedIssuedAndBundleCounters'
```

Expected: test fails because selected/issued/bundle counters are 0.

- [ ] **Step 3: Reuse modeled issue class helper in cycle engine**

Modify `src/execution/cycle/cycle_exec_engine.cpp`:

Add include:

```cpp
#include "execution/internal/issue_logic/instruction_issue_classification.h"
#include "execution/stats/issue_stats_recorder.h"
```

Where an issued modeled instruction has both `instruction` and `plan`, create the class through the shared helper:

```cpp
const InstructionIssueClass issue_class =
    ClassifyModeledInstructionIssue(instruction, plan);
```

- [ ] **Step 4: Record modeled bundle and issued counters**

In the modeled cycle path, after the scheduler returns a non-empty selected bundle and before iterating selected candidates, build:

```cpp
std::vector<InstructionIssueClass> selected_issue_classes;
selected_issue_classes.reserve(bundle.selected_candidate_indices.size());
```

For each selected candidate, after building its `OpPlan`, push the `issue_class` and call:

```cpp
RecordIssuedInstruction(*program_cycle_stats_, issue_class);
```

After all selected classes for that bundle are known, call:

```cpp
RecordIssueBundle(*program_cycle_stats_, selected_issue_classes);
```

Implementation note: if the current loop builds `OpPlan` only inside the per-candidate issue body, record the bundle immediately after the loop rather than before it. This still records the selected bundle from the execution producer and avoids duplicating plan construction.

- [ ] **Step 5: Run focused modeled cycle test**

Run:

```bash
cmake --build --preset dev-fast
./build-ninja/tests/gpu_model_tests --gtest_filter='ProgramCycleStatsTest.CycleModeRecordsSelectedIssuedAndBundleCounters:ProgramCycleStatsTest.CycleModeKeepsExecutedAndLegacyInstructionCountersInSync'
```

Expected: both tests pass.

---

### Task 6: Encoded Issue Type and Encoded Cycle Stats Recording

**Files:**
- Modify: `src/execution/internal/issue_logic/encoded_issue_type.h`
- Modify: `src/execution/encoded/program_object_exec_engine.cpp`
- Test: `tests/execution/issue_logic/encoded_issue_type_test.cpp`
- Test: `tests/runtime/program_cycle_stats_test.cpp`

- [ ] **Step 1: Write failing encoded branch issue type test**

Append to `tests/execution/issue_logic/encoded_issue_type_test.cpp`:

```cpp
TEST(EncodedIssueTypeTest, ClassifiesUnconditionalBranchAsBranchPipe) {
  EXPECT_EQ(
      ArchitecturalIssueTypeForEncodedInstruction(
          MakeDecoded("s_branch", EncodedGcnInstFormatClass::Sopp),
          EncodedInstructionDescriptor{.category = EncodedInstructionCategory::Scalar}),
      ArchitecturalIssueType::Branch);
}
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```bash
cmake --build --preset dev-fast
./build-ninja/tests/gpu_model_tests --gtest_filter='EncodedIssueTypeTest.ClassifiesUnconditionalBranchAsBranchPipe'
```

Expected: test fails because `s_branch` is not currently matched by `starts_with("s_cbranch")`.

- [ ] **Step 3: Fix encoded branch issue classification**

Modify `src/execution/internal/issue_logic/encoded_issue_type.h`:

Replace:

```cpp
  if (instruction.mnemonic.starts_with("s_cbranch")) {
    return ArchitecturalIssueType::Branch;
  }
```

with:

```cpp
  if (instruction.mnemonic == "s_branch" || instruction.mnemonic.starts_with("s_cbranch")) {
    return ArchitecturalIssueType::Branch;
  }
```

- [ ] **Step 4: Add encoded cycle issue stats test**

In `tests/runtime/program_cycle_stats_test.cpp`, add a test that launches a program-object or existing encoded fixture only if helper patterns already exist in the file. If no encoded fixture exists in this file, add this test to `tests/runtime/executed_flow_program_cycle_stats_test.cpp` using the existing encoded flow synthetic harness:

```cpp
TEST(ExecutedFlowProgramCycleStatsTest,
     ProgramCycleTrackerCanRepresentSelectedIssuedExecutedNoStallFlow) {
  ProgramCycleStats stats;
  const InstructionIssueClass selected[] = {
      {.step_class = ExecutedStepClass::VectorAlu,
       .issue_type = ArchitecturalIssueType::VectorAlu},
      {.step_class = ExecutedStepClass::ScalarAlu,
       .issue_type = ArchitecturalIssueType::ScalarAluOrMemory},
  };

  RecordIssueBundle(stats, selected);
  for (const auto& issue_class : selected) {
    RecordIssuedInstruction(stats, issue_class);
    RecordExecutedInstruction(stats);
  }

  EXPECT_EQ(stats.selected_instructions, 2u);
  EXPECT_EQ(stats.issued_instructions, 2u);
  EXPECT_EQ(stats.executed_instructions, 2u);
  EXPECT_EQ(stats.instructions_executed, 2u);
  EXPECT_EQ(stats.max_bundle_width, 2u);
}
```

- [ ] **Step 5: Record encoded cycle selected/issued stats**

Modify `src/execution/encoded/program_object_exec_engine.cpp`:

Add include:

```cpp
#include "execution/stats/issue_stats_recorder.h"
```

In `RunCycle()`, after `bundle.selected_candidate_indices` is known and before executing selected waves, build selected classes:

```cpp
std::vector<InstructionIssueClass> selected_issue_classes;
selected_issue_classes.reserve(bundle.selected_candidate_indices.size());
for (size_t selected_index : bundle.selected_candidate_indices) {
  const auto& decoded = image_.decoded_instructions().at(
      pc_to_index_.at(ordered_waves.at(selected_index)->wave.pc));
  const auto descriptor = DescribeEncodedInstruction(decoded);
  selected_issue_classes.push_back(InstructionIssueClass{
      .step_class = ClassifyEncodedInstructionStep(decoded, descriptor),
      .issue_type = ArchitecturalIssueTypeForEncodedInstruction(decoded, descriptor),
  });
}
if (program_cycle_stats_.has_value()) {
  RecordIssueBundle(*program_cycle_stats_, selected_issue_classes);
}
```

In `ExecuteWaveCycle`, after `step_class` and descriptor are available and before returning from actual issue, call:

```cpp
if (program_cycle_stats_.has_value()) {
  RecordIssuedInstruction(*program_cycle_stats_,
                          InstructionIssueClass{
                              .step_class = step_class,
                              .issue_type =
                                  ArchitecturalIssueTypeForEncodedInstruction(decoded, descriptor),
                          });
}
```

- [ ] **Step 6: Run encoded focused tests**

Run:

```bash
cmake --build --preset dev-fast
./build-ninja/tests/gpu_model_tests --gtest_filter='EncodedIssueTypeTest.*:ExecutedFlowProgramCycleStatsTest.ProgramCycleTrackerCanRepresentSelectedIssuedExecutedNoStallFlow'
```

Expected: selected tests pass.

---

### Task 7: Functional Synthetic Issue Stats

**Files:**
- Modify: `src/execution/functional/functional_exec_engine.cpp`
- Modify: `src/execution/encoded/program_object_exec_engine.cpp`
- Test: `tests/runtime/executed_flow_program_cycle_stats_test.cpp`

- [ ] **Step 1: Write failing functional-mode stats test**

If `tests/runtime/executed_flow_program_cycle_stats_test.cpp` has `LaunchSoftmaxStyleKernel` helpers, add:

```cpp
TEST(ExecutedFlowProgramCycleStatsTest,
     FunctionalModeRecordsWidthOneSyntheticIssueBundles) {
  const auto result = LaunchSoftmaxStyleKernel(ExecutionMode::Functional);
  ASSERT_TRUE(result.ok) << result.error_message;
  ASSERT_TRUE(result.program_cycle_stats.has_value());

  const auto& stats = *result.program_cycle_stats;
  EXPECT_GT(stats.issue_bundle_count, 0u);
  EXPECT_EQ(stats.max_bundle_width, 1u);
  EXPECT_EQ(stats.selected_instructions, stats.issued_instructions);
  EXPECT_EQ(stats.issued_instructions, stats.executed_instructions);
}
```

If that helper name differs, use the existing function in this file that launches the softmax-style or mixed-cost kernel in functional mode.

- [ ] **Step 2: Run test to verify it fails**

Run:

```bash
cmake --build --preset dev-fast
./build-ninja/tests/gpu_model_tests --gtest_filter='ExecutedFlowProgramCycleStatsTest.FunctionalModeRecordsWidthOneSyntheticIssueBundles'
```

Expected: test fails because functional path does not record issue bundle counters yet.

- [ ] **Step 3: Record width-one synthetic bundles in functional event aggregation**

In `src/execution/functional/functional_exec_engine.cpp`, locate the executed-flow aggregation where `agg.BeginWaveWork(...)` is called. For each begin-work event, also record:

```cpp
const InstructionIssueClass issue_class{
    .step_class = event.step_class,
    .issue_type = IssueTypeForExecutedStepClass(event.step_class),
};
RecordIssueBundle(stats, std::span<const InstructionIssueClass>(&issue_class, 1));
RecordIssuedInstruction(stats, issue_class);
```

Create a local helper near the aggregation code:

```cpp
ArchitecturalIssueType IssueTypeForExecutedStepClass(ExecutedStepClass step_class) {
  switch (step_class) {
    case ExecutedStepClass::ScalarAlu:
    case ExecutedStepClass::ScalarMem:
      return ArchitecturalIssueType::ScalarAluOrMemory;
    case ExecutedStepClass::VectorAlu:
    case ExecutedStepClass::Tensor:
      return ArchitecturalIssueType::VectorAlu;
    case ExecutedStepClass::VectorMem:
      return ArchitecturalIssueType::VectorMemory;
    case ExecutedStepClass::Branch:
      return ArchitecturalIssueType::Branch;
    case ExecutedStepClass::Sync:
    case ExecutedStepClass::Other:
      return ArchitecturalIssueType::Special;
  }
  return ArchitecturalIssueType::Special;
}
```

Use the same helper in encoded functional aggregation if that path aggregates through `EncodedExecutedFlowEventSource`.

- [ ] **Step 4: Run functional focused test**

Run:

```bash
cmake --build --preset dev-fast
./build-ninja/tests/gpu_model_tests --gtest_filter='ExecutedFlowProgramCycleStatsTest.FunctionalModeRecordsWidthOneSyntheticIssueBundles'
```

Expected: test passes.

---

### Task 8: Documentation and Final Verification

**Files:**
- Modify: `docs/module-development-status.md`
- Modify: `task_plan.md`

- [ ] **Step 1: Update status docs**

In `docs/module-development-status.md`, update:

- `M12` 已完成 column: add that issue/execution global stats now cover selected/issued/executed counters, bundle width, and per issue type counters.
- `M13` 已完成 column: add issue bundle utilization observability and selected/issued/executed distinction.

In `task_plan.md`, under active tracks, add a completed note below `ProgramCycleStats + cycle observability`:

```markdown
- 已新增 issue/execution global stats：selected/issued/executed 口径、bundle width、per issue type issued counters。
```

- [ ] **Step 2: Run focused verification**

Run:

```bash
cmake --build --preset dev-fast
./build-ninja/tests/gpu_model_tests --gtest_filter='IssueSchedulerTest.*:EncodedIssueTypeTest.*:ProgramCycleStatsTest.*:ExecutedFlowProgramCycleStatsTest.*'
```

Expected: all selected tests pass.

- [ ] **Step 3: Run light gate**

Run:

```bash
./scripts/run_push_gate_light.sh
```

Expected: script exits 0.

- [ ] **Step 4: Inspect final diff**

Run:

```bash
git diff --stat
git diff -- src/execution/stats/program_cycle_stats.h src/execution/stats/issue_stats_recorder.h src/execution/stats/program_cycle_tracker.cpp src/execution/internal/cost_model/cycle_types.cpp src/execution/cycle/cycle_exec_engine.cpp src/execution/encoded/program_object_exec_engine.cpp src/execution/functional/functional_exec_engine.cpp tests/runtime/program_cycle_stats_test.cpp tests/runtime/executed_flow_program_cycle_stats_test.cpp tests/execution/internal/issue_scheduler_test.cpp tests/execution/issue_logic/encoded_issue_type_test.cpp docs/module-development-status.md task_plan.md
```

Expected: diff only touches planned files and `.omc/` remains unrelated.

---

## Self-Review Notes

- Spec coverage: this plan covers selected/issued/executed counters, bundle count/width, per issue type counters, modeled/encoded/functional integration, tests, and docs.
- Summary observability: trace summary exports `program_cycle_stats_available`, `issued_type_total`, `issue_stats_self_consistent`, `selected_not_issued`, `issued_not_executed`, `issue_selection_rounds`, ready/selected selection-round counts, issue candidate/ready/selected counts and per-round maxima, not-ready blocked reason counts, ready-not-selected conflict reason counts, ready/selection rates, `issue_slot_theoretical_width`, `issue_policy_active_groups`, `issue_policy_max_group_width`, `eligible_wave_selection_policy`, `issue_slot_capacity`, `global_issue_slot_capacity`, `global_issue_slot_utilization_pct`, and placement-owned launch block/wave shape facts as producer-owned data so downstream analysis can distinguish missing stats from zero-valued stats, reject or diagnose inconsistent issue stats, and interpret scheduler pressure plus both issue-cycle-local and modeled-kernel-global issue slot utilization with explicit denominators, policy group structure, ready-wave selection policy, and launch shape without trace-side inference.
- Scope control: this plan does not implement memory latency/residency, runtime API closure, cache/coalescing, or trace-side inference.
- Type consistency: `InstructionIssueClass`, `RecordIssueBundle`, `RecordIssuedInstruction`, `RecordExecutedInstruction`, `selected_instructions`, `issued_instructions`, and `executed_instructions` are named consistently across tasks.
