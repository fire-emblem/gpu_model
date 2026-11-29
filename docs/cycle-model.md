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

- **AP 并行**：block 按 `block_id % ap_count` 分配到 AP（与 `Mapper::Place` 一致），
  每个 AP 串行执行其块，总 cycle 取最慢 AP；同一 AP 上多个 resident block 的并发
  （硬件 16 barrier buffers、32 wave slots）尚未建模。块内 wave 仍 round-robin。`ap_count` 由 `GpuArchSpec::total_ap_count()`
  （xcore1000 = 104）经 `ExecEngine` 注入，直接调用 `xcore::Machine` 时默认为 1。
- **PEU wave 共享**：wave 按 `wave_id % peu_per_ap` 归属 PEU；同一 PEU 上每多一个
  更老的活跃 wave，该 wave 的 issue 间隔乘以 `100% + rank*60%`（最老 wave 保持
  100%）。这是对实测“第 2/3 个 wave 慢 1.5-1.7x / 1.8-2.3x、最老 wave 不慢”的
  现象学近似；wave 启动流水线（~0.4-0.6k/6k 分组延迟）和精确的 PEU 发射仲裁
  尚未建模。`peu_per_ap` 由 spec 注入（xcore1000 = 4），直接调用时默认 1（关闭）。
- **发射**：每 cycle 最多 `issue_width` 条指令；支持 **每类每周期发射上限**
  （branch/scalar/vector ALU/vector memory/shared/special）。每个 wave 维护
  **按指令类的独立发射流**（scalar/vector/shared/GVM 可重叠），类内按 issue
  间隔节流；`block_ready` 统一承载源依赖、ARRIVE 与 barrier 等待。C500 实测
  k_mix（8 FMKA + 标量链）68.75 拍/迭代 vs 串行模型 92 拍，故采用独立流。
  向量 ALU 再分两类：FMA/Mul/Mad/MulHigh、浮点算术、转换/特殊数学保持
  8 拍 issue / 36 拍延迟；Move/Bitwise/Shift/Compare/Select/MinMax 与整数
  Add/Sub 用简单类 3 拍 / 8 拍（由整数链实测估计，见 7.1）。
- **Wave 驻留**：每个 PEU 同时最多 `max_active_waves_per_peu`（默认 3，C500 实测）
  个已启动 wave；后续 wave 等同 PEU 更早 wave 退出后启动。块级 barrier 要求全部
  wave 到达时，待启动 wave 会自动放行（避免死锁）；wave dispatch 的固定延迟
  尚未建模。
- **依赖记分牌**：每 wave 维护标量/向量寄存器可读 cycle；源操作数未就绪时该 wave
  阻塞，目的寄存器在 `issue + result_latency` 后可读。默认参数下行为与旧实现一致。
- **分类时延**：scalar/vector ALU、LDU、BSM、GVM 按类分别设置 **issue 间隔** 与
  **结果延迟**（依赖操作数可读时间），默认值取自 2026-11-29 C500 实测（第 7 节）；
  GVM/BSM/LDU 仍按类进入 `gvmcnt/bsmcnt/slcnt` 队列，`ARRIVE` 等待队列。
- **barrier**：全部未退出 wave 到达后，按 `max(ready)+barrier_cycles` 释放；
  `barrier_cycles` 默认 140，与 barrier 指令自身 4 拍 special issue 合计约 144 拍
  （实测单 wave 单次 barrier 成本）。
- **BSM bank conflict**：按每条 shared load/store 的活跃 lane 地址统计每个 bank 的
  不同 word 数；`max(0, words_per_bank - 6) × replay_cycles` 加到该指令的 issue
  间隔（C500 实测：broadcast/stride-1/2 free，8/16/32/64 words/bank 分别
  +2.5/+10.5/+26.5/+58.5 拍/指令）。
- **GVM coalescing + 聚合带宽**：LDG 的 issue 间隔取
  `max(class cadence, 41 + 2 × distinct 128B lines, useful_bytes × active_blocks /
  168)`；STG 取 `max(class cadence, 20 + 1.65 × lines, useful_bytes ×
  active_blocks / 84)`。C500 单 block 拟合：load 45/49/169 vs 实测 44/50/166，
  store 23/23/126 vs 实测 22.6/22.6/124.4；104-block coalesced load 拟合 158.5
  vs 实测 158、store 317 vs 331。`active_blocks = min(grid_blocks, ap_count)`。
  带宽上限尚未覆盖完全散列满占用 load（169 vs 261）与 store 的分区效应
  （104 blocks 时散列 store 反而比 coalesced 快：291 vs 331）。
- **功能等价**：functional 与 cycle 走同一 `ExecuteInstruction`，结果逐位一致
  （`CycleTimingTest.FunctionalAndCycleResultsMatch`）。

尚未建模：同一 AP 上多个 resident block 的并发、wave dispatch 延迟（实测分组
~0.4-0.8k，run-to-run 噪声大）、L1/L2/DRAM 延迟分层（实测 flat）、warp switch、
issue bundle 策略、多 kernel/stream 并发。

## 3. GCN/AMD 遗留假设审计

W7 删除的 GCN 模型包含完整调度器（`cycle_exec_engine`、resident slot、issue bundle、
`kIssueTimelineQuantumCycles=4` 等）。当前 `GpuArchSpec`/`CycleTimingConfig` 的字段
大多源自该模型，但 xcore 引擎此前只消费了其中很小一部分。逐项结论：

| 参数/机制 | GCN 来源语义 | xcore 适用性 | 动作 |
|---|---|---|---|
| `default_issue_cycles = 4`、4-cycle issue quantum | GCN VALU 以 SIMD16 执行 wave64，约 4 拍/条 | **已删除该字段**：xcore 按类实测 cadence（VALU 4、SFU 16、MMA 8/16/32），不再有统一 quantum | 迁移为 xcore 类 cadence（第 7.5 节） |
| `scalar_alu/vector_alu/memory/branch/sync_wait/mask` 分类覆盖 | GCN semantic families | 类别结构可沿用，但需按 xcore opcode class/encoding 重新映射（已实现 6 类） | 保留机制，重订参数 |
| `IssueCycleOpOverridesSpec`（`s_waitcnt`、`buffer_load_dword`、`ds_read_b32`…） | GCN mnemonic | **不适用**，xcore ISA mnemonic 不同 | 替换为 xcore mnemonic/opcode 覆盖或删除 |
| `wave_generation_cycles=128`、`wave_dispatch_cycles=256`、`wave_launch_cycles`、`arg_load_cycles=4` | GCN 前端生成/派发/启动阶段 | xcore 前端阶段与开销未知；当前引擎未消费 | 用空 kernel/多 wave 实测；校准前不引入默认成本 |
| `warp_switch_cycles = 1` | GCN scheduler 切换代价 | xcore 调度器行为未知 | 实测后启用 |
| `issue_limits`/`group_limits`/`type_to_group`（7 类，limit=1） | GCN 调度端口/组仲裁 | xcore 无组仲裁；指令类别为 branch/scalar/vector_alu/vector_memory/shared_memory/sfu/mma/special | 已迁移为 8 个 xcore 类，删除 group/type 映射（每 PEU 1 条/cycle） |
| `max_resident_waves_per_peu=8`、`max_issuable_waves_per_peu=4` | GCN CU/SIMD 资源 | C500 实测：前 4 wave 各占一个 PEU 时无慢化；第 5-8 wave 共享 PEU 后约 1.5-1.7x；第 9-12 wave 延后 ~0.4-0.6k 启动、约 1.8-2.3x；第 13+ wave 等首波退出（~6k）后才启动 | 拓扑调度需按“4 PEU × 多 wave 共享 + 启动流水线”重建；数值见第 7 节 |
| `resident_block_limit_per_ap=2`、`barrier_slots_per_ap=16`、shared 64KB/AP | GCN CU 资源 | C500/LLVM：8 waves/PEU、32 waves/AP、16 barrier buffers/AP、block ≤1024；block 上限由 32/waves 与 16 barriers 共同决定 | occupancy 已改为 32 block 槽 + 16 barrier cap；cycle 引擎的多 block 共驻留待做 |
| Cache：`l1_hit=8`、`l2_hit=20`、`dram=40`、64B line、64/256 line 容量 | GCN 存储层次 | C500 实测**依赖 GVM load 延迟在 1MB/4MB/256MB working set 上均为 ~390 拍**，当前测量无法区分 L1/L2/HBM | 已将 GVM 结果延迟设为 390（flat load-to-use）；分层/带宽/coalescing 待后续微基准 |
| `SharedBankModelSpec` 32 bank × 4B、dual-pump TODO | GCN LDS | C500 live trace：BSM 事件中位 **4 拍**（独立与依赖自链），profiler `INST_CYCLES_BSM=INSTS*4` 一致；旧 72/27.5 是循环控制+索引地址计算 | 已改为 latency 4 / issue 4；bank conflict 增量不变（replay = max(0, words_per_bank-6)） |
| AP/PEU resident slot、issue bundle、per-wave `next_issue_cycle`/`switch_ready_cycle` | GCN 调度器通用机制（非 GCN 独有） | 结构上适用于 xcore，但需按 104 AP × 4 PEU × 8 wave slot 重写 | **复用设计（历史实现可参考 `9054d5d^`），重建到 xcore 引擎** |
| 块串行、无 AP 并行 | W7 后的简化 | 与 xcore 拓扑不符，丢失 AP 级并行 | 重做为 AP/PEU 感知调度 |
| `gvmcnt/bsmcnt/slcnt` + ARRIVE | xcore 自有异步计数 | xcore 专有，必须保留 | 已适配；延迟参数待校准 |
| barrier 释放成本 `barrier_cycles=1` | GCN 估计 | C500 实测单 wave 单次 ~144 拍（含 barrier 指令 issue），并随 wave 数增长 ~4 拍/wave | 已设 140（+ special issue 4） |
| ProgramCycleStats issue-slot 统计/timeline | GCN 统计层 | 机制通用 | 重建 issue slot 容量/利用率与 stall 归因 |

**结论**：历史模型提供了可复用的**结构蓝图**（AP/PEU resident 调度、issue bundle、
per-wave issue state、统计/timeline），但其**参数值和若干语义是 GCN 专属**，不能
直接搬到 xcore。需要“结构复用 + 参数/语义重推导”。

## 4. xcore 需要的关键调整

1. **拓扑感知调度**（P0）
   - ✅ 已完成 block → AP 的 round-robin 放置与 AP 并行推进（总 cycle 取最慢 AP）。
   - 待做：同一 AP 的多个 resident block 并发（16 barriers/AP、32 waves/AP）、wave → PEU 放置与 PEU 级发射带宽共享
     （实测 2 waves/PEU 时后到 wave 慢 1.5-1.7x，3 waves/PEU 慢约 1.8-2.3x）、
     shared/barrier slot 预算；复用历史 `ExecutableBlock/ScheduledWave/
     ResidentIssueSlot/ApResidentState` 设计并替换为 xcore 拓扑常量。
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

- 已完成：分类 issue/结果延迟（分离 issue 间隔与结果延迟）、寄存器依赖记分牌、
  每类发射上限、issue width 配置化、cycle 回归测试（`CycleTimingTest`）；
  C500 clock64 校准（第 7 节）与可复现基准（`tools/cycle_calibration/`）。
- 已完成：AP 级 block 并行（round-robin 放置，每 AP 串行执行其块）；PEU 级
  wave 归属与 rank 惩罚（最老 wave 100%，每多一个更老活跃 wave +60% issue 间隔）。
- 下一步（按优先级）：
  1. 同一 AP 的多个 resident block 并发（16 barriers/AP、32 waves/AP）；wave dispatch 固定延迟（~0.4-0.8k）
     需更多静置/重复测量后再固化；
  2. 波前/发射流水线（wave generation/dispatch/launch）与 block launch 成本；
  3. 存储层次：请求队列/事务服务（完全散列满占用 261 vs 模型 169 拍/load）、
     L1/L2/DRAM 分层（当前只有 flat ~390 拍延迟）；LDS bank conflict、单 block
     GVM coalescing 与聚合带宽上限已完成；
  4. 与 `cycle-trace-ng` 的逐指令对齐（需匹配驱动版本的 tracer；当前 3.7.0 tracer
     与 3.8.23 驱动只能取 wave token，见第 7.4 节）。

## 7. C500 实测校准（2026-11-29）

环境：MetaX C500（xcore1000）、物理 GPU 0；driver 3.8.23；
MACA 3.0.1465.20261104；mxcc 20261104；64-thread wave；104 blocks（每 AP 一块）；
`clock64()` 粒度 4 拍。原始 CSV 与复现脚本：
`tools/cycle_calibration/`（`run_calibration.sh` + `results/2026-11-29-c500-gpu0/`）。

### 7.1 实测值

| 项目 | 实测 | 说明/推导 |
|---|---|---|
| 向量 ALU 依赖延迟 | **36 拍/指令** | `dep` 8..256 迭代斜率 36.0/36.25/35.88/36.0/36.03 |
| 向量 ALU issue 间隔 | **8 拍/指令** | `ind` 1/2/4/8/16 链 @64 迭代 = 2304/2832/3856/5904/10000；每增一链每迭代 +8.0 |
| 标量 ALU 依赖延迟 | **~20 拍/指令（估计）** | `scalar` 每迭代 `smul`+`sadd` 依赖对 = 40 拍 |
| 标量 issue 成本 | **~4 拍/指令** | `mix`：8 FMKA + NS 标量链；每增 2 条标量链每迭代 +~640/64≈4/op |
| 整数向量链（估计简单类） | mad 链 40 拍/迭代；xorshift 链 56 拍/迭代（6 op，~9.3/op）；mad8 92 拍/迭代 | `alu_kinds` 临时基准；用于简单向量类的 3 拍 issue / 8 拍延迟估计 |
| BSM/LDS 依赖间隔 | **4 拍/load** | `mem_class_bench` dep8 + live trace：依赖自链 BSM 中位 4（224/273 恰为 4）；旧 72.6 含控制 36 + 索引/地址计算 |
| BSM/LDS issue 间隔 | **4 拍/load** | `mem_class_bench` + live trace：8 独立 LDS 的 BSM 中位 4；clock64 的 92/迭代 = 8×(LDS 4 + 结果 add 4) + 控制 ~28 |
| GVM 依赖延迟 | **~390 拍/load** | `gvmd` 1MB/4MB/256MB 分别 ~404/395/384 拍/load |
| GVM 独立 load 吞吐 | ~90-125 拍/load | `gvmtp` 8 outstanding；含地址运算，模式相关 |
| GVM coalescing（单 block） | lane stride 1/2/32：**44/50/166 拍/load** | `coalesce`，512 loads、8 outstanding；128B-line 拟合 41+2×lines |
| GVM coalescing（多 block） | 1/8 blocks 同单 block；32 blocks ~+13%；104 blocks **158/198/261** | 满占用时共享存储系统竞争；模型用 168 B/cycle 聚合带宽上限 |
| GVM store（单 block） | stride 1/2/32：**22.6/22.6/124.4 拍/store** | `store` mode；拟合 20+1.65×lines |
| GVM store（104 blocks） | **331/383/291 拍/store** | store 聚合带宽 ~84 B/cycle；散列 store 摊到更多分区 |
| barrier（1 wave） | **144 拍/次** | `barrier` 64 reps：(9248-32)/64 = 144 |
| barrier 随 wave 数 | **144 + 4×(waves-1)** | 2/4/8 waves：148/156/172 |
| 1-4 waves（每 PEU 1 个） | **无慢化** | `waves` 64..1024 threads，wave 0-3 均 5904 @64 迭代 |
| 2 waves/PEU | **1.5-1.7x** | 第 5-8 wave：block 0 9860-9868，跨块最小 9024-9068 |
| 3 waves/PEU | **~2.28x** | 第 9-12 wave：block 0 13460-13500，跨块最小 10460-11212；启动延后 ~400-800 |
| 4th wave/PEU | **等首波退出** | 短循环实验（`waves 8`）：首波 ~750 退出、第 4 组 ~1330 启动；64 迭代：~4.3-6.4k 启动（首波 ~5.9k 退出） |
| wave dispatch | 第 3 组延后 ~0.4-0.8k | 第 2 组 ~40-100；整组启动偏移 run-to-run 波动可达 ~2.5-3.7k，模型只编码时长惩罚，不编码起始偏移 |
| launch | 空 kernel dur=4 拍 | 但跨 AP 的 entry clock 相差 ~1.8M 拍 → **各 AP 时钟域不同，绝对时间戳不可跨 AP 比较** |

> `clock64` 读对本身 = 4 拍，所有数值为 4 的倍数；表中取跨 block 的最小/中位数。

### 7.2 模型映射（本次变更）

- `CycleTiming` 默认值：第一轮（7.5 已取代类时序）为 vector issue 8 + latency 36、
  scalar 4 + 20（估计）、BSM 28 + 72、GVM 390（flat）、LDU 44（trace）、
  barrier 140、branch/special 4。**当前值**：vector/scalar issue+latency 4/4、
  branch 4 + taken 18、SFU 16/16、MMA issue 8/16/16/32/32；BSM/LDU 已按 trace
  重标定为 4/4、44/4；GVM/barrier 沿用第一轮测量。
- `ExecEngine` 的 cycle 配置改为使用 `GpuArchSpec::scalar_load_latency` /
  `shared_load_latency` 与 `cache_model.dram_latency`；旧值（l1_hit=8 等）不再作为
  依赖延迟来源。
- LDS bank conflict 模型：每条 shared load/store 按活跃 lane 地址统计 bank 内的不同
  word 数，`max(0, words_per_bank - 6)` 追加到 shared 类发射流；`shared_bank_conflict`
  fixture 的 stride-32 用例在 shared 流内增加 512×58 = 29,696 拍，wall-clock 增量
  约 26.9k（标量/向量流与之重叠），`CycleTimingTest.SharedBankConflictsAddIssueCycles`
  断言 45-59 拍/load 的区间。
- GVM coalescing 模型：LDG issue 取
  `max(class, 41 + 2 × lines, useful_bytes × active_blocks / 168)`，STG 取
  `max(class, 20 + 1.65 × lines, useful_bytes × active_blocks / 84)`；单 block
  校准 + 104-block 聚合带宽；`gvm_coalesce` fixture 的 stride1→32 模型差值
  ~58.6k 拍 vs C500 单 block 61.9k（-5.4%，
  `CycleTimingTest.GvmCoalescingScalesWithLines`）；104-block 并发由
  `CycleTimingTest.GvmContentionScalesWithActiveBlocks` 覆盖；store 由
  `CycleTimingTest.GvmStoreCostScalesWithLines` 覆盖（模型 52.2k vs 实测
  52.1k）。
- 模型与实测对比（第一轮；类时序已在 7.5 重标定）：
  - `dependent_chain` 64 threads / 64 iters：第一轮模型 2882 拍、斜率 36/迭代
    与未展开 microbench 吻合；该 fixture 实际是 8× 展开代码，重标定后模型斜率
    7.75 拍/源迭代，对齐同形状 C500 驱动的 8.0（`k_ser8` = 64 拍/8 条）；
  - `independent_chains` 256 threads / 32 iters：第一轮模型 2980 拍 vs 未展开
    microbench 2960 拍；展开 fixture 重标定后模型 1774 拍（回归基线），硬件
    同形状驱动 `k_ind8` = 64 拍/8 条；
  - `gvm_coalesce` 单 block：模型 39,239/97,831 拍（stride 1/32）vs 实测
    23,256/85,192（+69%/+15%），差值仍与实测对齐（~58.6k vs 61.9k）；
  - `gvm_store` 单 block：模型 17,104/67,216 vs 实测 11,568/63,684
    （+48%/+6%）；
  - 104-block grid 的 cycle 总时长 = 单 block 时长（AP 并行），而旧实现为 104 倍
    串行（`CycleTimingTest.BlocksExecuteInParallelAcrossAps`）；
  - 4 waves（每 PEU 1 个）vs 8 waves（每 PEU 2 个），32 iters：模型
    3104 → 4288 拍（1.38x），实测约 2960 → 4512-4930 拍（1.5-1.7x）；
    `CycleTimingTest.PeuWaveSharingSlowsLaterWaves` 守住该行为。
- 校准回归：`CycleTimingTest.MatchesC500Calibration` 现在断言展开 fixture 的
  依赖链斜率 8.0±1.0 拍/源迭代（对齐同形状 `k_ser8` 驱动的 64 拍/8 条），
  以及 2-wave/PEU 慢化 1.2x–2.0x；绝对拍数作为展开 fixture 的模型回归基线。
  未展开 microbench 的 36/迭代 属于不同指令形状，不再作为 fixture 期望值。

### 7.3 仍未建模（对应第 4 节）

- 同一 AP 上多个 resident block 的并发（当前每 AP 串行执行其块；硬件 16 barrier
  buffers / 32 wave slots，grid ≤ 104 时偏保守）；
- PEU 发射仲裁的精确建模（当前是 rank 百分比惩罚，未模拟 token/管道占用和
  wave 退出后 rank 重排的完整动态；第 2/3 wave 的绝对慢化因子取 1.6/2.2x）；
- wave dispatch 延迟：第 3 组 ~0.4-0.8k 延后；起始偏移的 run-to-run 波动大
  （整组可达 2.5-3.7k）。驻留限制（3 waves/PEU）已建模，dispatch 固定延迟
  仍未建模；
- WAR/读完成停顿（`mov r9` 复用导致 8-FMKA 循环 92 vs 68 拍/迭代的差异）；
- 满占用下完全散列 load 的事务成本：带宽上限模型给 169 拍/load，实测 261；
  store 在 104 blocks 下出现分区效应（散列 291 vs coalesced 331），需要
  请求队列/分区级服务建模；
- L1/L2/DRAM 分层（当前 GVM 延迟 flat ~390 拍）；
- LDS 的 store write-masking、atomic 冲突、以及 128-bit/multi-phase BSM 的冲突
  细分（当前 load/store 同价，覆盖解释器实际执行的 BSM 路径）；
- warp switch、block launch gap。

### 7.4 采集限制：cycle-trace-ng 指令 token

指令级 trace 已打通（2026-11-29）。可用配方：被测应用通过 wrapper 注入
`MACA_EXT_FORCE_COMP_PERF_ENABLE=1`、`MACA_EXT_CYCLE_TRACE_MODE=1`、
`CYCLE_TRACE_MODE=1`，tracer 参数必须放在目标命令**之后**，并显式给出
`--token-msk inst_type,inst_pc,arrival,wave_start,wave_end,time,timestamp`；
`--target-peu` 是 wave slot 位图（1=slot 0，15=全部 4 slot）。应用需 ≥104 block，
否则 DPG 只产出 wave/metadata（ACL 的 1-block 测试即如此）。密集内核会丢 token，
逐指令校准前要核对事件数。详见 `docs/cycle-trace-investigation.md`。

### 7.5 重标定：inline-asm + live cycle trace（2026-11-29 夜）

7.1/7.2 的 36/48 拍来自编译器生成的循环：循环体除了被测指令还包含
`SADD_CO_I32 → SCMP → S_NOP → BRA`，且 `BRA` 后有约 18 拍的取指气泡。
用 volatile inline asm 固定指令流（`tools/cycle_calibration/issue_cadence_bench.cu`）
后，C500 的每类发射节拍为：

| 类别 | 发射间隔 | 证据 |
|---|---|---|
| 向量 ALU（FMA/FMKA/FMAC/MUL/ADD/整型/位运算） | **4 拍** | `valu.csv` K=1..8 串行/独立链斜率 4.0；live trace MTE 中位 4 拍 |
| SFU/Transcendental（exp/log/sqrt/rcp/sin/cos） | **16 拍** | `sfu.csv` 斜率 16.0；trace `Transcendental Function` 中位 16（224/255 恰为 16） |
| MMA i8 | **8 拍** | `mma.csv` i8 K=2..8 斜率 8.1 |
| MMA f16/bf16/tf32 | **16 拍** | f16/tf32 斜率 16.0；trace `MTE3 MMA` 中位 16（224/224 恰为 16） |
| MMA f32/f64/tf64 | **32 拍** | 斜率 32.1–32.2 |
| 循环控制（2 scalar + S_NOP + branch） | **~36 拍/迭代**（branch 后 ~18 拍气泡） | 三类 live trace 的迭代边界：末条类指令→下一迭代首条 = 36；STE(+4)、STE(+8)、S_NOP(+12)、Branch(+18) |
| 串行 FMKA 8 条/迭代（与 `dependent_chain` fixture 同形） | **64 拍/8 条 = 8 拍/源迭代** | 直接驱动 `k_ser8`（104 block）实测 64.0 |
| 8 独立 FMKA/迭代 | **64 拍/8 条** | 直接驱动 `k_ind8` 实测 64.0 |
| LDS/BSM 发射与依赖间隔 | **4 拍/条** | `mem_class_bench`；live trace BSM 中位 4（依赖自链同为 4）；profiler `INST_CYCLES_BSM=INSTS*4` |
| GVM Load（104 block，热地址） | 独立 **152**、依赖 **176** 拍/load | `trace_mem_driver`；模型带宽项 158 拍/load 接近独立值；冷地址微基准仍 ~390 |
| 2 waves/PEU 每 wave 开销 | fma 1.53x、exp 1.80x、f16 MMA 1.45–1.54x、LDS 1.47x | `class_share_bench`（block 256 vs 512，wave 0 vs wave 4） |
| LDU（常量/标量 load） | 依赖 **44 拍**，独立 issue **4 拍** | live trace LDU 中位 44（223/259 恰为 44）；独立 LDU trace 14/17 个间隔为 4；clock64 dep8 斜率 45.5 |

关键修正：

- 36/48 拍是**循环控制成本**，不是 FMA/SFU 的写作回延迟。去掉循环控制后，
  FMA/FMKA/FMAC/MUL/ADD 的依赖链间隔与发射节拍同为 4 拍；SFU 为 16 拍；
  MMA 的累加器可在发射间隔复用（串行链斜率 = 发射间隔）。
- `dependent_chain` fixture 是被 8× 展开的循环，其硬件成本是
  8 条依赖 FMKA + 控制 = 64 拍/8 条 = 8 拍/源迭代；旧测试把未展开 microbench
  的 36 拍/迭代当作该 fixture 的期望值，属于代码形状不匹配。测试已改为对拍
  同形状驱动（`MatchesC500Calibration`，斜率 8.0 ± 1.0/源迭代）。
- `independent_chains` fixture 同样是展开代码；其绝对拍数改为模型回归基线。
- mcProfiler 的 ISU 计数器只有 `MTE_4CYCLES / MTE_16CYCLES / MMA_16CYCLES /
  MMA_32CYCLES` 四个桶，与上述 4/16/16/32 类结构一致。

模型映射（`xcore::CycleTiming` 默认值）：vector/scalar issue+latency 4/4，
branch 4 + taken 18，SFU 16/16，MMA issue 8/16/16/32/32（i8/f16/tf32/f32/f64）
且 result latency = issue。`CycleIssueLimits` 中 SFU 复用 special 上限、MMA 复用
vector_alu 上限（每类仍独立计数）。

### 7.6 校准完成状态（2026-11-29）

所有 issue/latency 参数都已有 C500 `clock64` 或 live cycle-trace 证据：

| 类 | 实测 | 证据 | 模型 |
|---|---|---|---|
| VALU（FMA/FMKA/FMAC/MUL/ADD/整型/位运算） | issue 4 / 依赖 4 | `issue_cadence_bench`、live MTE | 4 / 4 |
| SFU（exp/log/sqrt/rcp/sin/cos） | issue 16 / 依赖 16 | `issue_cadence_bench`、`Transcendental Function` 中位 16 | 16 / 16 |
| MMA i8 / f16,tf32 / f32,f64 | issue 8 / 16 / 32 | inline asm + `MTE3 MMA` 中位 16 | 8/16/32，latency=issue |
| LDS/BSM | issue 4 / 依赖 4 | BSM 中位 4（独立与依赖链）、profiler `INST_CYCLES_BSM=INSTS*4` | 4 / 4 |
| LDU（常量/标量 load） | issue 4 / 依赖 44 | LDU 中位 44（223/259 恰为 44）；独立 LDU 稀疏 token 4 | 4 / 44 |
| 标量 ALU | issue 4 / 依赖 4 | 循环控制 + `sadd` 链 | 4 / 4 |
| branch / 取指气泡 | issue 4 / taken +18 | 迭代边界 STE→STE→S_NOP→Branch→+36 | 4 + 18 |
| barrier | 144 拍/次（+4/wave） | `barrier` 模式 | 140 + special issue 4 |
| GVM Load | 热 152/176，冷 ~390 拍/load；issue 由带宽项主导 | `mem_class_bench`、GVM Load trace | coalescing/带宽 + flat 390 冷值 |
| 多 wave/PEU 共享 | fma 1.53x、exp 1.80x、MMA ~1.5x、LDS 1.47x（2 waves） | `class_share_bench` | vector/sfu/mma +100%/rank、memory +50%/rank |

回归：117/117 测试；VALU/SFU/MMA/LDS 有同形 device ELF fixture 与
`CycleTimingTest` 斜率断言；GVM/BSM bank/barrier/wave-sharing 有既有测试。
`configs/gpu_arch/xcore1000.json` 的 latency 值已与 spec/`CycleTiming` 同步
（LDS 4、LDU 44），避免配置层覆盖校准值。

**不属于本轮参数校准的结构性缺口**（详见 7.3/10.4）：同一 AP 多 block 并发
驻留、L1/L2/DRAM 分层、请求队列/分区服务、wave dispatch 固定延迟、trace 的
PC/asm 逐 opcode 映射；这些需要调度器/存储层次改造，不是单参数标定。

### 7.7 vecadd 数据量/block 数对比（2026-11-29）

`vecadd_volume_bench.cu` 编译出 host + timed device kernel；提取同一份 device
ELF 交给 `vecadd_volume_model` 在 cycle 模式执行。N ∈ {4K,16K,64K,256K}，
每个数据量取 1..16 / 1..64 / 1..208 个 block（block=256，所有 block 都有工作）；
硬件指标取同 AP 时钟域内 `max(t1)-min(t0)` 的 AP span（与模型 `total_cycles`
对齐），同时记录 block 时长中位数；复现脚本
`tools/cycle_calibration/run_vecadd_volume_calibration.sh`。

| n | grid | HW AP span | HW block median | model | Δ span | Δ block |
|---:|---:|---:|---:|---:|---:|---:|
| 4096 | 1 | 6132 | 6132 | 8532 | +39.1% | +39.1% |
| 4096 | 8 | 1524 | 1448 | 1350 | -11.4% | -6.8% |
| 16384 | 1 | 22316 | 22316 | 33156 | +48.6% | +48.6% |
| 16384 | 16 | 1604 | 1500 | 2472 | +54.1% | +64.8% |
| 16384 | 64 | 612 | 508 | 1059 | +73.0% | +108.5% |
| 65536 | 1 | 85576 | 85576 | 131652 | +53.8% | +53.8% |
| 65536 | 52 | 2004 | 1840 | 3724 | +85.8% | +102.4% |
| 65536 | 104 | 2116 | 1104 | 3075 | +45.3% | +178.5% |
| 65536 | 208 | 1796 | 608 | 3399 | +89.3% | +459.0% |
| 262144 | 1 | 350760 | 350760 | 525636 | +49.9% | +49.9% |
| 262144 | 52 | 7804 | 7404 | 13924 | +78.4% | +88.1% |
| 262144 | 104 | 5336 | 3992 | 9494 | +77.9% | +137.8% |
| 262144 | 208 | 4100 | 2504 | 9818 | +139.5% | +292.1% |

单 block 斜率（4096→262144）：硬件 **1.336**、模型 **2.004** cycles/element
（**+50.0%**）；grid=8 同 slope 为 +51.0%。完整 20 行见
`tools/cycle_calibration/results/2026-11-29-c500-gpu0/vecadd_volume_compare.csv`。

结论：

1. **streaming vecadd 的 GVM 成本高估 ~50%**：模型每 wave 迭代约 128 拍，硬件
   约 86 拍。`global_load_base_issue_cycles=41 + 2/line` 是从 8 outstanding 的
   合成 coalesce 微基准拟合的，对“2 load + 1 store + add”的简单 streaming 循环
   偏大；下一步把 GVM 访问成本拆成 streaming / 高 outstanding 两档，或按本循环
   的 per-access 成本重标定。
2. **grid ≤ 104**：Δ span 约 +3%..+86%（4096/grid8 的 -11% 是 prologue/调度
   噪声）；主要由上述斜率差和 prologue/launch 高估贡献。
3. **grid=208**：模型在同一 AP 串行两个 block，硬件可重叠 → Δ span +89.3%
   （64K）/ +139.5%（256K），是**多 block/AP 驻留缺口**的直接量化。对 block
   时长中位数的 Δ 更大（+459%/+292%），因为硬件 block 时长随并发下降。
4. 硬件 AP span 与 block 中位数的差异反映 AP 间时钟/调度不均；模型假定 AP
   均匀，应以 AP span 作为对照，而不是 block 中位数。

### 7.8 vecadd 差异根因消融（2026-11-29）

用 `vecadd_volume_model --latency/--gvm ...` 对同一个 device ELF 做参数消融
（`run_vecadd_ablation.sh`，n=262144；括号内为相对硬件 AP span 的差异）：
硬件 span：grid=1 350760、grid=104 5336、grid=208 4100。

| 模型变体 | grid=1 | grid=104 | grid=208 |
|---|---:|---:|---:|
| base（L390 + coalescing/带宽） | 525640 (+49.9%) | 9498 (+78.0%) | 9826 (+139.5%) |
| flat latency 220 | 351560 (**+0.2%**) | 7798 (+46.2%) | 8126 (+98.2%) |
| flat latency 0 | 200008 (−43.0%) | 7438 (+39.4%) | 7766 (+89.4%) |
| GVM 模型关闭，L390 | 468282 (+33.5%) | 4884 (**−8.5%**) | 5198 (+26.8%) |
| GVM 模型关闭，L0 | 102714 (−70.7%) | 1314 (−75.4%) | 1628 (−60.3%) |
| 去掉带宽 cap（bw=10000），L390 | 525640 (+49.9%) | 6578 (+23.3%) | 6906 (+68.4%) |

结论（**两个随占用变化的根因 + 一个结构缺口**）：

1. **grid=1 / 低占用：flat LDG latency 是主因**。L220 时模型与硬件几乎完全一致
   （+0.2%），L390 高估 ~50%。1MB streaming 的有效 load-to-use 约 220 拍
   （L1/L2 命中为主），而模型对所有 GVM load 用冷地址 390。修复方向是
   L1/L2/DRAM 分层缓存，而不是全局降低 flat latency。
2. **grid=104 / 高占用：GVM coalescing/带宽 issue 模型是主因**。关闭后模型
   4884 vs 硬件 5336（−8.5%），base 则 +78%；去掉带宽 cap 仍 +23%，说明
   `41 + 2×line` 的 per-access 基数与 168/84 B/cycle 的 cap 是按
   “8 outstanding” 的 coalesce/store 微基准拟合的，对 vecadd 的
   “2 load + 1 store/迭代” 过度惩罚。修复方向是**按 outstanding/队列服务率**
   建模，而不是删除该模型。
3. **grid=208：多 block/AP 串行化**。即使关闭 GVM 模型仍 +26.8%，base +139.5%；
   硬件同一 AP 的两个 block 重叠，模型按 `block_id % 104` 串行。这是独立的
   结构缺口（多 block 驻留），与 cache/coalescing 参数无关。
4. LDU 不参与 vecadd 热循环（仅 prologue/kernarg 读取），其 44/4 校准不是
   本差异来源。

修复优先级：① outstanding/队列感知的 GVM 带宽（覆盖 grid≥104）；② L1/L2
分层 latency（覆盖低占用 streaming）；③ 多 block/AP 驻留（覆盖 grid>104）。
每步都用 `vecadd_volume_*`、`class_share_bench`、`mem_class_bench` 回归。

### 7.9 GVM outstanding/queue-aware 模型（token bucket，2026-11-29）

参考仓库内 `third_party/gpgpu-sim_distribution` 的 MSHR/队列和
`third_party/gem5` 的 read/write queue + 带宽概念，把原来“每次访问都乘
active_blocks 的带宽 cap”改成**每 block 的 MSHR 式 token bucket**：

- burst 容量 `global_queue_depth_bytes=2048`（约 8 个 64-lane 访问）；
- refill 速率 = 共享带宽 / active_blocks（load 168 B/cycle、store 84 B/cycle）；
- 访问消耗 useful bytes；tokens 足够时只付 coalescing base/per-line；
  tokens 不足时等待 refill，稳态退化为 `bytes * active / bandwidth`，
  与旧 cap 一致，因此 coalesce/store 微基准行为不变；
- 低 outstanding 的 streaming（vecadd 2 load + 1 store/迭代）不再被按每次
  访问收取满带宽成本。

n=262144 的模型前后对比（同一实现；硬件 span 见 compare CSV）：

| grid | 旧：per-access cap | 新：token bucket | 最新 HW span | 新 Δ span |
|---:|---:|---:|---:|---:|
| 1 | 525640 | 525640 | 357172 | +47.2% |
| 8 | 65988 | 65988 | 55088 | +19.8% |
| 52 | 13924 | 12119 | 9880 | +22.7% |
| 104 | 9498 | 8453 | 6912 | +22.3% |
| 208 | 9826 | 7752 | 5384 | +44.0% |

结论：

1. token bucket 把高占用的带宽过度惩罚去掉：grid=104 模型 −11%、
   grid=52 −13%、grid=208 −21%（grid=8 的 cap 本来未生效，数值不变）。
   这确认 **outstanding/带宽模型** 是 grid≥52 的主因，而不是 cache latency。
2. 剩余 grid=1 的 +47% 仍是 flat LDG latency（7.8 的 L220 对齐 +0.2%），
   需要 L1/L2 分层；grid=8/52/104 的 +20% 左右也主要是该 latency 与 prologue。
3. grid=208 的 +44% 仍是多 block/AP 串行化（token bucket 只能修内存成本）。
4. 硬件 AP span 在重复进程运行间有 ±20-30% 波动（尤其小 per-block work），
   百分比应在同一硬件 run 内配对比较；模型侧数值是确定性的。

下一步：L1/L2 分层 latency（现在低占用场景的主因）与多 block/AP 驻留。

### 7.10 GVM outstanding 容量标定（2026-11-29）

`gvm_outstanding_bench.cu` 每迭代发 N 个独立的冷地址 broadcast load（每个
128B line），先全部发完再 consume；编译器生成 LDG×N 后接 `arrive gvmcnt(N-1..0)`
的递减等待，正好暴露 outstanding 队列。C500 单 wave（64 threads）结果：

| N | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---:|---:|---:|---:|---:|---:|
| 每迭代 cycles | 414 | 431 | 469 | 527 | 664 | 931 |
| 每 load cycles | 414 | 216 | 117 | 66 | 41.5 | 29.1 |

- N=1..8 时延迟被逐步摊薄；N>8 后每多一个 load 约 **+16.7 cycles**，即单
  wave/block 的 **outstanding 容量 ≈ 8 个请求**。
- 104 blocks 时趋势相同（N=8 时 612 拍/迭代；N>8 每 load ~17 拍），只是
  N=1 的绝对延迟约 395。
- 模型 token bucket 的 2048 B burst = 8 × 256 B coalesced 访问，与该 knee 一致；
  refill 168/84 B/cycle 仍来自 coalesce/store 微基准。

与 `/data/cjxu` 的校准关系：

- **容量值不是从 /data/cjxu 直接读出的**。profiler 事件表提供的是
  `VL1 atul1_bp_*_lfifo_miss_full_event`、`VL1 p_perf_miss_cnt`、
  `L2C perf_dnoc_req_inflight_level` 等计数器，没有 FIFO/MSHR 深度常量；
  `mcruntime` 的 device attribute 也只暴露 L2 大小等，不暴露 outstanding 深度。
- vendored `third_party/gpgpu-sim_distribution`、`third_party/gem5` 仅有参考
  材料（4KB 目录），用于设计 MSHR/队列思路，不提供 C500 参数。
- 因此 burst=8 是 **C500 knee 实测**（不是 /data/cjxu 常量），这也是当前
  唯一有硬件证据的 outstanding 深度。
- 尚未标定：多 wave 共享同一 AP 时的容量（per-wave 8 vs per-AP 共享）、
  store 队列深度。token bucket 目前按 block 共享 2048 B，两个方向相同。

## 8. 当前对齐状态（2026-11-29）

| 实测行为 | 模型组件 | 校准数据/测试 | 状态 |
|---|---|---|---|
| 向量 FMA 依赖 36 拍、issue 8 | `vector_alu_*` + 记分牌 | `dep`/`ind`、`MatchesC500Calibration` | 对齐（斜率精确） |
| 简单向量整数/位运算 | `vector_simple_*`（3/8） | `alu`（mad 40/iter、xorshift ~9.3/op、mad8 11.5/op）、`SimpleVectorLatencyAffectsAddressMath` | 估计（未逐 op 校准） |
| 标量 ALU | `scalar_alu_*`（4/20） | `scalar`/`mix` | issue 实测，延迟估计 |
| LDS 延迟 4 / issue 4 / bank conflict | `shared_memory_*` + `SharedBankModelSpec` | `mem_class_bench`/live trace BSM、`SharedBankConflictsAddIssueCycles` | 对齐（trace + 计数器） |
| LDU 延迟 44 / issue 4 | `scalar_load_latency` / `scalar_memory_issue_cycles` | live trace LDU、`mem_class_bench ldumem` | 对齐（trace） |
| GVM load/store 事务 + 聚合带宽 | `GlobalAccessModelSpec` | `gvmd`/`coalesce`/`store`、GVM 三个测试 | 对齐（单 block；满占用散列/分区残余） |
| barrier 144 拍 + 4/wave | `barrier_cycles` | `barrier`、examples | 对齐 |
| AP 并行（104 AP） | `ap_count` | `BlocksExecuteInParallelAcrossAps` | 对齐 |
| PEU wave 共享（2/3 wave 慢化） | 按类 rank 惩罚（vector/sfu/mma +100%/rank、memory +50%/rank；scalar 无） | `share`、`class_share_bench`、`PeuSharingPenalizesMemoryNotScalar`、`SfuAndMmaWaveSharingPenalizesLaterWaves` | 近似（类间差异已对齐；4th wave 受 residency 影响） |
| 每 PEU 发射预算 | 当前 `peu_issue_width=1`、block 4 | 4-wave/4-PEU 拓扑 + xcore trace | 与 xcore trace 一致（每 PEU 每 cycle 至多一条、无同 cycle 多单元共发）；GCN 5 单元窗口仅作对照 |
| 占用率/拓扑（8 waves/PEU、32/AP、16 barriers） | occupancy 已修正；cycle 引擎未消费 | `OneWaveBlocksAreBarrierLimited` | occupancy 对齐；多 block 共驻留未建模 |
| 指令类别来源 | operation/encoding 启发式 + LLVM sched 对照 | `llvm-metaxgpu-backend.md` | SFU/Trans 未单列（LLVM WriteTrans 无资源/延迟） |
| 同 wave 混合发射 | 单条顺序流 + 类间串行 cadence | `mix_stream`、`MixedStreamsAreAdditiveNotOverlapped` | 近似（稀疏标量高估 ~40%，稠密混合 ~12%） |
| 多 wave 驻留 | `max_active_waves_per_peu`（默认关闭） | `waves`/`wavesreg`、`WaveResidencyDelaysExtraWaves` | 机制可用；上限资源相关（3-4 波动），默认关闭 |
| 请求队列/分区级服务 | 未建模（仅带宽上限） | `coalesce`/`store` 104-block 散列 | **缺口** |
| L1/L2/DRAM 延迟分层 | flat 390 拍 | `gvmd`（1MB/4MB/256MB 相同） | 未观测到差异 |
| 指令级 WAR/读完成停顿 | 未建模 | `ind` 的 mov 复用（92 vs 68 拍/迭代） | **缺口** |
| issue slot/停顿统计、timeline | 未建模 | — | **缺口** |

结论：除表中明确标注“估计”的项外，cycle 参数均来自 `tools/cycle_calibration/`
的 C500 `clock64` 测量；模型在微基准上的相对斜率/差值与单 block 绝对量级已由
`CycleTimingTest` 回归守住。剩余缺口（wave 启动/驻留、请求队列/分区、L1/L2、
WAR、统计）均已在第 7.3 节记录并附实测线索。

## 9. 发射单元级模型审计（2026-11-29）

### 9.1 模型结构

- 每个 wave 有 **一条按程序顺序的发射流**；指令按类别的 issue 间隔串行推进，
  `ready[w]` 统一承载源依赖、ARRIVE 与 barrier。
- 每个 **PEU 每周期最多 1 条发射**（`peu_issue_width=1`，per-class 上限同为每 PEU
  每周期 1）；block 默认 4 条/周期（`issue_width=4`，对应 4 PEU/AP）。
- 类内 issue 间隔（7.5 重标定）：vector/scalar 4、LDS 28、GVM 由事务/带宽模型
  给出、branch/special 4；SFU 16、MMA i8/f16/tf32/f32/f64 = 8/16/16/32/32。
  分支 taken 额外 18 拍重定向气泡。
- 硬件计数器类别（mcProfiler `event_all.json` 的 `perfList.ISU`）：
  `INSTS_VALU/MMA/SALU/GVM/BSM/LDU/MISC`、`INST_TRANS_FP32/FP16`；
  `INST_CYCLES_VALU`（+`_4CYCLES`/`_16CYCLES`）、`_SALU`、`_GVM`、`_BSM`、
  `_MMA`（+`_8CYCLES`/`_16CYCLES`/`_32CYCLES`）、`_MTE_NON_MMA_CYCLES`；
  仲裁 stall 为 `ISU_ARB_{WSM,VLS,DATA,VALU}`。模型类别与之一一对应
  （LDU→Scalar、TRANS→Sfu、MMA→Mma）；GCN 的 message/branch 对应
  MISC/branch。计数器没有“每窗口 5 条”的直接计数，5 单元窗口仍需 trace 判定。
- 同 PEU 多 wave 共享：**向量、SFU、MMA 与访存类**按 rank 加大 issue 间隔
  （vector/sfu/mma +100%/rank，memory +50%/rank）；scalar/branch/special 不受影响。
- 同 wave 内**不建模标量/向量重叠发射**：C500 k_mix 实测 ns1 68.75、ns8 124.75 拍/
  迭代（近似加法）；per-class 独立流会给出 ns8 ~64 拍，严重低估。
- wave 驻留上限为可选项（默认 0=关闭）；`SetCycleWaveResidencyLimit` 可开启。

### 9.2 实测验证

| 实验 | 结果 | 结论 |
|---|---|---|
| 标量链，block 256 vs 512（1 vs 2 waves/PEU） | 2724-2788 vs 2740-2780 | 标量单元按 wave 独立，**不共享慢化** |
| LDS 吞吐，block 256 vs 512 | 14.3k vs 21.4k（第二 wave ~1.5x） | 访存类共享，**memory rank step 50%** |
| FMKA 链逐迭代分解（64 iters） | 92.25 → 153.9 → 210.6 拍/迭代；向量部分随 rank 近似翻倍（cadence ×1.96 / ×2.85） | **vector rank step 100%**（phenomenological；单 wave 的 4 拍 cadence 见 7.5） |
| 16-wave block，寄存器压力 1/8/32 累加器 | 低寄存器：4 waves/PEU 可同时启动；8 累加器：第 4 个 wave 等首波退出；32 累加器：启动序列随资源/运行显著变化 | 驻留上限**资源相关**，固定 3/PEU 不稳健 → 默认关闭 |
| 同 wave 标量/向量混合（k_mix） | ns1 68.75、ns8 124.75 拍/迭代（近似加法） | 同 wave 内**不做 per-class 重叠**；单流模型给 ~96/~140（稀疏标量高估 ~40%，稠密混合 ~12%） |
| 4 waves 落 4 PEU（block 256） | 每 wave 5904 拍（vector 64 iters），无慢化 | per-PEU 发射/放置拓扑合理 |
| 每类 2 waves/PEU（block 512，wave 0 vs 4） | fma 1.53x、exp 1.80x、MMA 1.45–1.54x、LDS 1.47x | SFU/MMA 也共享 PEU 管道；模型给 +100% class cadence |

### 9.3 仍存近似与风险

- rank 惩罚是**现象学参数**，不是 PEU 发射 token/管道占用的精确模型；GVM 类共享、
  branch/control 共享尚未单独测量（GVM 暂按 memory step）。
- 同 wave 内标量/向量的发射仲裁仍是近似：单流模型对 ns1 高估 ~40%、ns8 +12%；
  实测介于“完全重叠”和“完全串行”之间，且随标量密度变化。需要 PEU 级发射服务
  （每类吞吐/优先级/FIFO）而不是简单的 per-class 重叠或纯串行。
- `peu_issue_width=1` 与现有 xcore 指令 trace 一致（每 PEU 每 cycle 至多一条、
  无同 cycle 多单元共发）；GCN 的 5 单元窗口仅作历史对照，不实现。
- 活跃 wave 上限应由占用率/资源（MTREG、slot）推导，而不是固定值；当前默认关闭，
  机制保留。`wavesreg` 数据显示低寄存器 kernel 可达 4 waves/PEU。
- wave dispatch 固定延迟、多 block/AP 共驻留仍未建模（第 7.3 节）。

结论：修正后的发射单元级结构（per-PEU 预算 + 每 wave 单条顺序流 + 按类 rank 惩罚）
与实测的类间差异一致。用户给出的“5 单元/4-cycle 窗口”是 AMD GCN 例子，xcore
指令 trace 未证实（每 PEU 每 cycle 至多一条、无同 cycle 共发），因此不作为模型
输入。SFU 与 MMA 已在 7.5 中按类实测落地；**多 block/AP 共驻留、请求队列/分区
服务、L1/L2 分层**仍是主要缺口（见第 7.3/10.4 节）。

## 10. 微架构规格对照与下一步（2026-11-29）

### 10.1 硬件规格（用户描述 + LLVM 后端）

- 4 PEU/AP；每 PEU 8 个 wave 槽（GCN 10），每 AP 32 waves；每 AP 16 个 barrier
  buffer（block）；block 1..1024 threads；shared 64KB/AP；每 PEU 一套 MTE/VALU
  （16-lane SIMD，4 个 VAL/AP）；scalar/memory/branch 单元 AP 共享。
- PEU 轮询：每 PEU 每 4 cycle 获得一个 issue 窗口；窗口内最多从 8 个驻留 wave
  中选 5 个就绪 wave，向 5 个不同功能单元各发一条；同一 wave 同一窗口通常一条。
  MTE/VALU 处理 wave64 需 4 cycle；scalar/memory/branch 1 cycle。
- LLVM 后端：`IssueWidth=1`、`MicroOpBufferSize=1`；ProcResource 为
  HWVALU/HWSALU/HWBranch/HWGVMArrive/HWScalarArrive/HWBSMArrive/HWExport；
  `WriteTrans`（transcendental/SFU）**没有 HWWriteRes**（无资源/延迟，后端缺口）。
- 占用率例子（用户）：64-thread block（1 wave）→ AP 最多 16 blocks（barrier
  buffers）→ 16 waves = 4 waves/PEU = 16/32 = 50%。

### 10.2 当前模型差异

| 维度 | 硬件规格 | 当前 cycle 模型 | 影响 |
|---|---|---|---|
| PEU issue 窗口 | **GCN 例子**：每 4 cycle 窗口最多 5 单元/5 wave；xcore 的 8 waves/PEU 混合 5 类 trace 中 1,226/1,343 个 4-cycle 窗口仅 1 条事件，未见 5 条 | 每 PEU 1 条/cycle + per-class 1/PEU/cycle | 证据倾向 1 条/窗口；不实现 5 单元 burst（token 采样/编码待源码确认） |
| 功能单元共享 | LLVM 资源类 HWVALU/HWSALU/GVM/BSM/Branch/Export；TPE/SFU 未建模；PEU/AP 级共享无编译器事实 | per-class 上限按 PEU；SFU 16 拍、MMA 8–32 拍已实测 | SFU/MMA 单 wave 已对齐；多 wave 共享待测 |
| 每 wave 发射 floor | ≥1 window（4 cycle） | 类 cadence（vector/scalar 4、SFU 16、MMA 8/16/32、LDS 4） | 与 live trace 的 4 拍 MTE/BSM/16 拍 SFU/MMA 一致 |
| wave 槽/驻留 | 8/PEU、32/AP、16 barrier buffers | occupancy 已修正；引擎 residency 可选 | 多 block 共驻留未建模 |
| 指令类别 | LLVM sched classes（VALU/SALU/VMEM/SMEM/BSMEM/Branch/Export；Trans 死代码）；MMA 8/16/32/64 类；TPE/SFU 硬件存在但无调度模型 | SFU（UnaryMath/Division）与 MMA（按输入类型）已按类实测并进入 `CycleTiming` | 已补 MMA/SFU 类；f8/tf64、多 wave 共享待补 |
| 多 block/AP | 不同 block 的 waves 可共存 | AP 内串行 block | 大 grid 下 AP 并行/占用形状不同 |

### 10.3 本轮完成的调整

- occupancy：`max_resident_blocks_per_ap` 2→32（AP 硬件 block 槽）；barrier buffer
  16 无条件封顶；AP wave 槽 = `max_waves_per_peu*peu_per_ap`；活跃 waves/PEU =
  AP waves / 4；新增 `OneWaveBlocksAreBarrierLimited`（64-thread → 16 blocks、
  4 waves/PEU、50%）。JSON/fallback/单测同步。
- 说明：cycle 引擎尚未消费多 block 驻留；指令级 trace 采集与 per-instruction
  校准见 [cycle-trace-investigation.md](./cycle-trace-investigation.md) 第 6 节。
- **live trace 交叉验证（2026-11-29）**：3.7.0 tracer + 环境 wrapper + 显式
  token mask 已能采到指令 token；fma/exp/MMA 驱动的同类事件中位间隔分别为
  **4 / 16 / 16 拍**，每 8 条后是 36 拍的循环控制间隙（STE、STE、S_NOP、
  Branch、+18 拍重定向）。此前把 `dep_small` 的 36 拍间隔解释为 FMA 依赖延迟
  是错的：那是单条指令循环的控制成本。trace `ts` 单位即 core cycles、`dur=4`
  仅是 issue-slot 标记。
- **SFU/MMA 类落地**：`CycleTiming` 新增 `sfu_*` 与 `mma_*`（按输入类型），
  `ResolveInstructionTiming` 把 UnaryMath/Division 归入 SFU、Mma 归入 MMA；
  VALU/scalar 的 issue/latency 改为 4/4，新增 taken-branch 18 拍。
- **mcTracer/mcProfiler（mxc500-20261104-1465 restricted ACL 测试）**：mcTracer
  需与匹配的 `libmcToolsExt_lite.so` 同目录并 `LD_PRELOAD=libmcruntime.so`
  （`MACA_EXT_MCTX_PROTO_VERSION` 由 libmcanalyzer 提供）；ACL elementwise/
  contraction 的 kernel 为 1 block×256 threads，DPG 不足以产出指令 token。
  mcProfiler 的 ISU 桶只有 MTE_4CYCLES/MTE_16CYCLES/MMA_16CYCLES/MMA_32CYCLES，
  独立佐证 4/16/32 类结构。

### 10.4 下一步（按优先级）

1. **多 block/AP 共驻留**：用 occupancy 结果做 block/wave 准入，8 waves/PEU、
   32/AP、16 barrier buffers；跨 block 的 wave 混合调度。
2. **SFU/MMA fixture 与逐 opcode 校准**：生成 SFU 与 f16/i8 MMA 的 device ELF
   fixture，用 C500 实测的 16/8 拍 cadence 做模型回归；补 F8/BF8/TF64 与
   多 wave SFU/MMA 共享。
3. **GVM 缓存/请求层**：live trace 的 104-block 热地址独立 load 为 152 拍/load
   （模型带宽项 158 接近），热依赖链 176 拍/load，而冷地址微基准仍为 ~390；
   当前 flat 390 是保守冷值。下一步补 L1/L2/DRAM 分层与请求队列/分区服务
   （104-block 散列 load 169 vs 261 拍/load）。LDS 4/4 已在 7.5 完成。
4. wave dispatch 固定延迟、WAR/读完成停顿与 issue-slot 统计。

*最后更新: 2026-11-29*
