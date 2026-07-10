# Issue Execution Global Stats Design

## Purpose

本设计面向当前项目的指令执行、发射行为和全局统计建模优化。

本批次不做 runtime API 兼容补齐，也不做 memory model latency / residency / cache 行为建模。目标是先把“指令被分类、被 scheduler 选中、被发射、被执行并进入全局统计”的口径统一起来，为后续 cycle model 和性能分析提供稳定事实基础。

## Scope

本批次只覆盖三类事实：

1. 指令执行分类
   - modeled path: `Instruction + OpPlan`
   - encoded path: `DecodedInstruction + EncodedInstructionDescriptor`
   - 统一映射到 `ExecutedStepClass` 与 `ArchitecturalIssueType`

2. 发射统计
   - scheduler 选中的 instruction bundle
   - 每个 bundle 的宽度
   - 每个 issue type 的发射数量
   - bundle 宽度、issue cycle、slot 利用率等派生指标

3. 全局统计口径
   - `selected` 表示 scheduler 选中候选
   - `issued` 表示实际进入 issue 并产生 `WaveStep`
   - `executed` 表示指令语义执行并被计入 completion / program stats

## Non-Goals

本批次明确不做：

- `hipMemGetInfo` / `hipHostMalloc` / host pinned allocation 等 runtime API closure
- global / shared / private / scalar memory latency 新模型
- cache residency、mmap residency、coalescing、bank conflict 新模型
- trace renderer 侧推断 issue 或 execution 状态
- 新增 cycle execution mode
- 改变 functional / cycle / encoded 的指令语义结果

## Current Problem

当前代码已经有 `ProgramCycleStats`、`ExecutionStats`、`IssueScheduler` 和 `IssueSelect/WaveStep/Commit` trace event，但仍存在三个建模问题：

1. `instructions_issued`、`instructions_executed`、`WaveStep` 的语义边界不够明确。
2. issue scheduler 能选择 bundle，但全局 stats 不能稳定回答 bundle 宽度、issue type 利用率、平均发射宽度。
3. modeled path 与 encoded path 的 instruction class / issue type 归因分散，后续分析 issue policy 或 issue limits 时缺少统一事实。

这些问题会影响性能分析：当 cycle 增长时，很难区分是 wave 不 ready、scheduler 选不中、bundle 填不满，还是 selected 后实际 issue/execution 口径混乱。

## Design

### 1. Unified Issue Classification

新增或收口一个轻量 helper，将指令统一投影为：

```cpp
struct InstructionIssueClass {
  ExecutedStepClass step_class = ExecutedStepClass::Other;
  ArchitecturalIssueType issue_type = ArchitecturalIssueType::Special;
};
```

候选位置：

- `src/execution/internal/issue_logic/instruction_issue_classification.h`
- `src/execution/internal/issue_logic/instruction_issue_classification.cpp`

接口建议：

```cpp
InstructionIssueClass ClassifyModeledInstructionIssue(
    const Instruction& instruction,
    const OpPlan& plan);

InstructionIssueClass ClassifyEncodedInstructionIssue(
    const DecodedInstruction& instruction,
    const EncodedInstructionDescriptor& descriptor);
```

规则：

- `s_waitcnt` / barrier / sync plan -> `Sync` + `Special`
- branch -> `Branch` + `Branch`
- scalar ALU / scalar compare -> `ScalarAlu` + `ScalarAluOrMemory`
- scalar memory -> `ScalarMem` + `ScalarAluOrMemory`
- vector ALU / vector compare -> `VectorAlu` + `VectorAlu`
- vector memory / flat / buffer -> `VectorMem` + `VectorMemory`
- LDS / DS -> `VectorMem` + `LocalDataShare`
- tensor / MFMA -> `Tensor` + `VectorAlu`
- mask / `s_endpgm` / `s_nop` / unsupported shell -> `Other` + `Special`

如果现有 helper 已能表达其中一半，本批次优先收口复用，不复制分类逻辑。

### 2. ProgramCycleStats Issue Counters

在 `ProgramCycleStats` 中新增 issue 相关 counters：

```cpp
uint64_t selected_instructions = 0;
uint64_t issued_instructions = 0;
uint64_t executed_instructions = 0;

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

`instructions_executed` 保留为兼容字段，但新代码应优先写入 `executed_instructions`，并在同一位置同步更新 `instructions_executed`，避免旧测试和导出断裂。

新增派生指标：

```cpp
double AverageBundleWidth() const;
double IssuedPerIssueCycle() const;
uint64_t IssueSlotCapacity(uint64_t theoretical_width) const;
double IssueSlotUtilization(uint64_t theoretical_width) const;
uint64_t GlobalIssueSlotCapacity(uint64_t theoretical_width) const;
double GlobalIssueSlotUtilization(uint64_t theoretical_width) const;
uint64_t SelectedNotIssued() const;
uint64_t IssuedNotExecuted() const;
```

口径：

- `AverageBundleWidth = sum_bundle_width / issue_bundle_count`
- `IssuedPerIssueCycle = issued_instructions / issue_cycles`
- `IssueSlotCapacity(width) = issue_cycles * width`
- `IssueSlotUtilization(width) = issued_instructions / (issue_cycles * width)`
- `GlobalIssueSlotCapacity(width) = total_cycles * width`
- `GlobalIssueSlotUtilization(width) = issued_instructions / (total_cycles * width)`
- `SelectedNotIssued = max(selected_instructions - issued_instructions, 0)`
- `IssuedNotExecuted = max(issued_instructions - executed_instructions, 0)`
- `width == 0` 或 denominator 为 0 时返回 `0.0`

### 3. Stats Recording API

新增小型 helper，避免各 backend 手写 counter：

```cpp
void RecordIssueBundle(ProgramCycleStats& stats,
                       std::span<const InstructionIssueClass> selected_classes);

void RecordIssuedInstruction(ProgramCycleStats& stats,
                             const InstructionIssueClass& issue_class);

void RecordExecutedInstruction(ProgramCycleStats& stats,
                               ExecutedStepClass step_class,
                               uint64_t cost_cycles,
                               uint64_t work_weight);
```

职责：

- `RecordIssueBundle`
  - bundle 非空时 `issue_bundle_count += 1`
  - `selected_instructions += bundle.size()`
  - `sum_bundle_width += bundle.size()`
  - 更新 `max_bundle_width`
  - `issue_cycles += 1`

- `RecordIssuedInstruction`
  - `issued_instructions += 1`
  - 按 `ArchitecturalIssueType` 增加 per-type counter

- `RecordExecutedInstruction`
  - `executed_instructions += 1`
  - 同步 `instructions_executed += 1`
  - 复用当前 `AccumulateProgramCycleStep` 的 cycle / instruction class 归因

### 4. Backend Integration

#### Cycle Modeled Path

在 `CycleExecEngine` 的 bundle selection 后：

1. 对 `bundle.selected_candidate_indices` 生成 `InstructionIssueClass` 列表。
2. 调用 `RecordIssueBundle`。
3. 每个 selected candidate 实际发出 `WaveStep` 时调用 `RecordIssuedInstruction`。
4. 语义执行完成归因时调用 `RecordExecutedInstruction`。

注意：

- `IssueSelect` event 仍由 execution producer 发出。
- trace consumer 不计算 bundle width。
- 如果 selected candidate 因内部错误没有发出 `WaveStep`，`selected` 与 `issued` 应真实分叉。

#### Encoded Cycle Path

在 `ProgramObjectExecEngine::RunCycle()` 使用同一套 issue classification：

1. scheduler 选出 bundle 后记录 selected bundle。
2. `ExecuteWaveCycle` 实际 issue 前记录 issued instruction。
3. executed-flow 进入 `ProgramCycleTracker` 或 equivalent stats path 时记录 executed instruction。

#### Functional / Encoded Functional Path

Functional 路径可以没有真实 multi-pipe bundle。它应记录宽度为 1 的 synthetic issue bundle，用于保持全局统计可比：

- 每个实际 `WaveStep` 记录一个 bundle width 1。
- `selected == issued == executed`，除非已有 wait / stall 逻辑明确阻止 issue。
- 不引入 ready -> selected 的额外调度空档。

## Data Flow

```text
instruction + execution state
    -> InstructionIssueClass
    -> IssueScheduler selects bundle
    -> RecordIssueBundle(selected)
    -> WaveStep issued
    -> RecordIssuedInstruction(issue_type)
    -> semantic execution / commit accounting
    -> RecordExecutedInstruction(step_class, cost, work_weight)
    -> ProgramCycleStats derived metrics
    -> recorder / trace summary consumers
```

## Invariants

- trace 只消费 producer 已经记录的 issue/execution facts。
- `selected <= issued <= executed` 不作为全局硬约束，因为不同 backend 可能在错误路径或 wait path 出现分叉；测试只在无 stall 的确定性 case 中要求三者相等。
- `executed_instructions` 与 legacy `instructions_executed` 必须保持一致。
- `issue_bundle_count` 只统计非空 selected bundle。
- `issue_cycles` 是模型发射周期计数，不是物理真实时间。
- Functional 不新增 cycle-style scheduler 空档。

## Error Handling

- 未识别 instruction class 时归入 `Other + Special`，不抛异常。
- 已经由现有 semantic handler 抛出的 unsupported instruction 行为不改变。
- 派生指标遇到 0 denominator 返回 0。
- 如果某 backend 暂时没有 `ProgramCycleStats`，helper 不应创建 trace side effects。

## Testing

### Unit Tests

新增或扩展：

- `tests/execution/issue_logic/instruction_issue_classification_test.cpp`
  - modeled scalar/vector/branch/sync 分类
  - encoded scalar/vector/global/shared/tensor 分类

- `tests/runtime/program_cycle_stats_test.cpp`
  - `AverageBundleWidth`
  - `IssuedPerIssueCycle`
- `IssueSlotUtilization`
- `IssuedTypeTotal`
- `IssueStatsSelfConsistent`
- zero denominator cases
- `executed_instructions == instructions_executed`

### Focused Integration Tests

新增或扩展：

- `tests/execution/internal/issue_scheduler_test.cpp`
  - mixed pipe bundle selected 后的 bundle width 统计
  - selection round 的 candidate / ready / selected 统计、not-ready blocked reason 与 ready-not-selected conflict reason 分解

- `tests/runtime/executed_flow_program_cycle_stats_test.cpp`
  - no-stall synthetic flow 中 `selected == issued == executed`
  - multi-width bundle 中 `max_bundle_width` 与 `sum_bundle_width`

- `tests/runtime/program_cycle_stats_test.cpp`
  - cycle multi-wave kernel 产生 `issue_bundle_count > 0`
  - cycle path 从真实 scheduler 输入/输出记录 `issue_selection_rounds`、ready/selected round 计数、candidate/ready/selected 累计与单轮峰值、blocked/conflict reason 和 ready/selection rate
  - per issue type counter 与 instruction class 匹配
  - self-consistency mismatch 能暴露 `selected_not_issued` / `issued_not_executed` 差额

- `tests/runtime/execution_stats_test.cpp`
  - launch summary 透传 `program_cycle_stats_available`
  - launch summary 透传 `issued_type_total`
  - launch summary 透传 `issue_stats_self_consistent`
  - launch summary 透传 `selected_not_issued` 与 `issued_not_executed`
  - launch summary 透传 `issue_selection_rounds`、ready/selected round 计数、candidate/ready/selected 累计与单轮峰值、not-ready blocked reason、ready-not-selected conflict reason 与 ready/selection rate
  - launch summary 透传 `issue_slot_theoretical_width`，使 `issue_slot_utilization_pct` 的分母口径可见
  - launch summary 透传 `issue_policy_active_groups` 与 `issue_policy_max_group_width`，使 `issue_slot_theoretical_width` 的 policy group 构成可见
  - launch summary 透传 `eligible_wave_selection_policy`，使 ready wave 选择策略可见
  - launch summary 透传 `issue_slot_capacity`，避免下游重复定义发射槽容量
  - launch summary 透传 `global_issue_slot_capacity` 与 `global_issue_slot_utilization_pct`，用于按 modeled kernel 总周期查看全局 issue 槽填充率
  - launch summary 从 `LaunchResult.placement` 透传 total blocks / total waves / max/average waves per block，使 dispatch/issue 压力的 launch shape 分母可见

### Regression Commands

最小验证：

```bash
cmake --build --preset dev-fast
./build-ninja/tests/gpu_model_tests --gtest_filter='IssueSchedulerTest.*:ProgramCycleStatsTest.*:ExecutedFlowProgramCycleStatsTest.*'
```

扩大验证：

```bash
./scripts/run_push_gate_light.sh
```

## Documentation Updates

实现完成后更新：

- `docs/module-development-status.md`
  - M12 记录 issue/execution global stats coverage
  - M13 记录 issue bundle utilization observability

- `task_plan.md`
  - 活跃 track 中补充本批次完成项

## Acceptance Criteria

1. `ProgramCycleStats` 能直接报告 selected / issued / executed instruction 计数。
2. `ProgramCycleStats` 能报告 bundle count、average bundle width、max bundle width 和 per issue type issued counters。
3. modeled path 与 encoded path 共用统一分类 helper 或等价单一规则源。
4. 无 stall 的 focused case 中 selected、issued、executed 三者相等。
5. mixed issue bundle case 能观察到 `max_bundle_width > 1`。
6. Functional 路径保持现有语义，不引入 cycle scheduler 空档。
7. 所有新增 stats 均由 execution producer 记录，不由 trace renderer 推断。
