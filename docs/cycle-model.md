# xcore Cycle 模型：契约、GCN 遗留审计与校准计划

本文是 xcore1000（C500 / MAP500）cycle 模型的当前规范。它记录：

1. 模型 cycle 的语义契约；
2. 当前 `xcore::Machine` cycle 引擎已经建模/尚未建模的内容；
3. 从 W7 前 GCN/AMD 后端继承下来的参数与机制，哪些可直接保留、哪些必须针对
   xcore MACA 重新推导；
4. 基于 C500 + `cycle-trace-ng` 的校准与对齐计划。

> 模型 cycle 是**抽象时钟 tick**，只用于相对排序、等待间隔和参数化性能评估，
> 不是物理时间。任何“绝对时长”结论都需要先完成第 6 节的校准。

## 1. 契约

### 1.1 分层边界

- **功能语义**（functional st/mt）与 **时序语义**（cycle）分离：cycle 模式不得改变
  指令结果、内存可见性或 barrier 语义。
- **eligible / selected / issued / committed / resumed** 是不同状态；`WaveStep`
  是“真正发射”的权威事实，`eligible` 不代表当拍一定发射。
- cycle 时间以单一 `global_cycle` 为唯一定位；wave 自身累计 cycle 不反推全局时间。
- trace 只消费 execution 产生的 typed event，不参与调度决策。

### 1.2 输入与输出

- 输入：`GpuArchSpec` 的拓扑/资源/时序字段、`CycleTimingConfig` overrides、
  kernel 元数据（寄存器/共享内存/barrier）、launch 配置。
- 输出：`LaunchResult.total_cycles`、`MachineCounters`、`WaveLaunch/WaveStep/
  Barrier/WaveExit` trace 事件、timeline/stats。
- 未校准参数必须在文档/参数表中显式标记 `uncalibrated`，不得当作硬件事实引用。

## 2. 当前 cycle 引擎（本阶段完成）

`src/xcore/xcore_machine.cpp` 的 cycle 分支当前模型：

- **块串行**：按 `block_launch_cycles` 逐块执行；块内 wave round-robin。
- **发射**：每 cycle 最多 `issue_width` 条指令；支持 **每类每周期发射上限**
  （branch/scalar/vector ALU/vector memory/shared/special）。
- **依赖记分牌**：每 wave 维护标量/向量寄存器可读 cycle；源操作数未就绪时该 wave
  阻塞，目的寄存器在 `issue + result_latency` 后可读。默认参数下行为与旧实现一致。
- **分类时延**：scalar/vector ALU、LDU、BSM、GVM 按类设置 issue 间隔与结果延迟；
  GVM/BSM/LDU 仍按类进入 `gvmcnt/bsmcnt/slcnt` 队列，`ARRIVE` 等待队列。
- **barrier**：全部未退出 wave 到达后，按 `max(ready)+barrier_cycles` 释放。
- **功能等价**：functional 与 cycle 走同一 `ExecuteInstruction`，结果逐位一致
  （`CycleTimingTest.FunctionalAndCycleResultsMatch`）。

尚未建模（第 5 节给出设计）：AP/PEU 拓扑并行、resident block/slot、L1/L2/DRAM
分层、coalescing/bank conflict、warp switch、wave 前端阶段、issue bundle 策略、
多 kernel/stream 并发。

## 3. GCN/AMD 遗留假设审计

W7 删除的 GCN 模型包含完整调度器（`cycle_exec_engine`、resident slot、issue bundle、
`kIssueTimelineQuantumCycles=4` 等）。当前 `GpuArchSpec`/`CycleTimingConfig` 的字段
大多源自该模型，但 xcore 引擎此前只消费了其中很小一部分。逐项结论：

| 参数/机制 | GCN 来源语义 | xcore 适用性 | 动作 |
|---|---|---|---|
| `default_issue_cycles = 4`、4-cycle issue quantum | GCN VALU 以 SIMD16 执行 wave64，约 4 拍/条 | **未确认**；xcore 发射/执行单元与 MACA 编译器 macro-op 不同 | 用 `dependent_chain`/`independent_chains` 在 C500 上实测；校准前默认 1 |
| `scalar_alu/vector_alu/memory/branch/sync_wait/mask` 分类覆盖 | GCN semantic families | 类别结构可沿用，但需按 xcore opcode class/encoding 重新映射（已实现 6 类） | 保留机制，重订参数 |
| `IssueCycleOpOverridesSpec`（`s_waitcnt`、`buffer_load_dword`、`ds_read_b32`…） | GCN mnemonic | **不适用**，xcore ISA mnemonic 不同 | 替换为 xcore mnemonic/opcode 覆盖或删除 |
| `wave_generation_cycles=128`、`wave_dispatch_cycles=256`、`wave_launch_cycles`、`arg_load_cycles=4` | GCN 前端生成/派发/启动阶段 | xcore 前端阶段与开销未知；当前引擎未消费 | 用空 kernel/多 wave 实测；校准前不引入默认成本 |
| `warp_switch_cycles = 1` | GCN scheduler 切换代价 | xcore 调度器行为未知 | 实测后启用 |
| `issue_limits`/`group_limits`/`type_to_group`（7 类，limit=1） | GCN 调度端口/组仲裁 | xcore 的 PEU issue port/吞吐需重新映射 | 保留抽象；按 xcore PEU 能力校准（当前默认 1/类/拍） |
| `max_resident_waves_per_peu=8`、`max_issuable_waves_per_peu=4` | GCN CU/SIMD 资源 | xcore 文档为 8 resident / 4 issuable 每 PEU，但需实测确认 | 作为 AP/PEU 调度输入，校准后确认 |
| `resident_block_limit_per_ap=2`、`barrier_slots_per_ap=16`、shared 64KB/AP | GCN CU 资源 | xcore C500 拓扑（104 AP、4 PEU/AP）与资源需按硬件手册/实测核对 | 纳入 AP 调度与 occupancy 模型 |
| Cache：`l1_hit=8`、`l2_hit=20`、`dram=40`、64B line、64/256 line 容量 | GCN 存储层次 | C500 为 HBM2e + 独立 L2/L1；具体延迟/带宽/line 行为不同 | 实测 L1/L2/HBM 延迟、带宽、coalescing；替换参数并实现分层 |
| `SharedBankModelSpec` 32 bank × 4B、dual-pump TODO | GCN LDS | xcore BSM bank 数、位宽、双泵行为未知；当前模型未启用 | 实测 bank conflict/吞吐后再启用 |
| AP/PEU resident slot、issue bundle、per-wave `next_issue_cycle`/`switch_ready_cycle` | GCN 调度器通用机制（非 GCN 独有） | 结构上适用于 xcore，但需按 104 AP × 4 PEU × 8 wave slot 重写 | **复用设计（历史实现可参考 `9054d5d^`），重建到 xcore 引擎** |
| 块串行、无 AP 并行 | W7 后的简化 | 与 xcore 拓扑不符，丢失 AP 级并行 | 重做为 AP/PEU 感知调度 |
| `gvmcnt/bsmcnt/slcnt` + ARRIVE | xcore 自有异步计数 | xcore 专有，必须保留 | 已适配；延迟参数待校准 |
| barrier 释放成本 `barrier_cycles=1` | GCN 估计 | xcore barrier 延迟未知 | 实测 |
| ProgramCycleStats issue-slot 统计/timeline | GCN 统计层 | 机制通用 | 重建 issue slot 容量/利用率与 stall 归因 |

**结论**：历史模型提供了可复用的**结构蓝图**（AP/PEU resident 调度、issue bundle、
per-wave issue state、统计/timeline），但其**参数值和若干语义是 GCN 专属**，不能
直接搬到 xcore。需要“结构复用 + 参数/语义重推导”。

## 4. xcore 需要的关键调整

1. **拓扑感知调度**（P0）
   - block → AP（104 个）放置，wave → PEU（4 个）放置；每 AP resident block 上限、
     shared/barrier slot 预算；所有 AP 并行推进，总 cycle 取最慢 AP。
   - 复用历史 `ExecutableBlock/ScheduledWave/ResidentIssueSlot/ApResidentState` 设计，
     替换为 xcore 拓扑常量。
2. **xcore 指令时序表**（P0）
   - 逐 opcode-class（VALU/SALU/LDU/BSM/GVM/MMA/SFU/conversion/branch/special）的
     issue 间隔与结果延迟；支持 macro-op（FMKA/FMAC/MFMA/宽 load-store）。
   - 废弃 GCN opcode 覆盖，建立 xcore opcode/mnemonic 覆盖。
3. **存储层次**（P0/P1）
   - L1/BSM：bank 几何、bank conflict、load/store 分离惩罚、dual-pump。
   - L2/HBM：延迟/带宽、line/transaction、coalescing、outstanding 请求与反压。
   - constant/private/Arg 路径；cache 策略位（sysc/devc 等）语义。
4. **前端与发射策略**（P1）
   - wave generation/dispatch/launch 阶段与开销、kernel/block launch gap、
     warp switch 代价；issue bundle 的 type/group 仲裁与 eligible 选择策略。
5. **统计与 trace**（P1）
   - issue slot 容量/利用率、stall 原因（依赖、队列、barrier、limit）、timeline
     逐 wave/逐指令对齐 `cycle-trace-ng`。

## 5. 校准与对齐计划（C500 + cycle-trace-ng）

### 5.1 微基准

| 基准 | 目标参数 |
|---|---|
| `dependent_chain`（FMKA 依赖链） | 每 wave 指令 issue 间隔、VALU 结果延迟、是否存在 4-cycle quantum |
| `independent_chains`（8 累加器 × 1/2/4/8 waves） | issue width、每类发射上限、PEU 级吞吐 |
| LDS 微基准（连续/跨 bank/广播） | LDS 延迟、bank 数/位宽、conflict 惩罚、dual-pump |
| GVM 微基准（coalesced/strided、不同 working set） | L1/L2/HBM 延迟、带宽、line/transaction、coalescing、outstanding |
| barrier 微基准（多 wave × 多 barrier） | barrier rendezvous 成本、barrier slot 限制 |
| 空 kernel/多 block | wave generation/dispatch/launch、block launch gap、resident 上限 |
| MMA/MFMA 基准 | MMA latency/throughput、与 VALU 的 issue 竞争 |

### 5.2 方法

1. `mxcc` 编译基准，C500 上运行；
2. 用 `clock64` 取端到端 cycle，用 `cycle-trace-ng` 取逐 wave/逐指令时间轴；
3. 将 trace 的指令时间戳/间隔与模型 `WaveStep` 对齐，拟合 5.1 的参数；
4. 参数写入 `configs/gpu_arch/xcore1000.json` 或专用 calibration profile，并记录
   “实测/文档/估计”的来源标签；
5. 每次模型改动在基准集上回归：相对误差、rank correlation、关键 case 断言。

### 5.3 验收

- 参数来源表（每个参数：值、来源、测量命令、日期）；
- 微基准集上的误差目标（先做相对排序与 ±15% 量级，再逐步收紧）；
- CI 中的 cycle 回归指标（同一 workload 的模型 cycle 与 C500 测量同时入库）。

## 6. 当前状态与下一步

- 已完成：分类 issue/结果延迟、寄存器依赖记分牌、每类发射上限、issue width
  配置化、cycle 回归测试（`CycleTimingTest`）。
- 下一步（按优先级）：
  1. AP/PEU 拓扑调度（历史设计复用）；
  2. C500 上跑 5.1 的 FMKA/independent/空 kernel 基准，确认 4-cycle quantum、
     issue width、wave/block 启动成本；
  3. 存储层次（LDS bank / GVM coalescing / L1-L2-HBM）；
  4. 与 `cycle-trace-ng` 的逐指令对齐与参数固化。

*最后更新: 2026-11-29*
