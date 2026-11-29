# MetaX cycle-trace / profiler 调研与 xcore 发射行为证据（2026-11-29）

本文记录对 `/data/cjxu` 下 MetaX 工具链项目的调研结论，以及从现有 cycle-trace
原始数据中得到的 xcore（C500）发射行为证据。目的：决定 cycle 模型下一步如何与
硬件对齐，以及是否采用 AMD GCN 式的“5 单元发射窗口”（结论：**不采用**，见第 4 节）。

## 1. 背景

- 当前 cycle 模型此前用 `clock64()` 微基准校准（`tools/cycle_calibration/`），
  因为安装的 `cycle-trace-ng` 3.7.0 在驱动 3.8.23 / MACA 20261104 上采不到
  指令 token。
- 旧 tracer 的**解析器**本身支持指令 token；问题在采集侧（见第 3 节）。
- 用户提供的“每 PEU 每 4 cycle 窗口、最多 5 个不同单元/5 个 wave 共发射”是
  **AMD GCN 的例子**，不应当作 xcore 事实；需要用 xcore trace 验证。

## 2. 调研项目与定位

| 项目 | 定位 | 与 cycle 校准的关系 |
|---|---|---|
| `/data/cjxu/cycle-trace` | MetaX cycle trace 源码（gerrit `MACA/tool/cycle-trace` master）：`cycle-trace-sampler`（采集 DPG token）、`cycle-trace`（解析 raw DPG → pftrace/json）、`next_generation/`（新采样/解析、python plugin、ISA 映射）、`dpg_config.json`（observed token 类型） | **指令级 trace 的直接来源** |
| `/data/cjxu/llvm-project` | MetaXGPU LLVM 后端（调度模型、指令定义、occupancy 事实） | 提供功能单元/指令类别标签，**不是**硬件发射时序 |
| `/data/cjxu/mcpti` | MetaX Compute Profiler Tracer Interface（activity/PMU/perfcounter profiling） | kernel 级/计数器级 profiling；不是指令级 cycle trace |
| `/data/cjxu/profiler` | GUI/CLI profiler，消费 mcpti/xperf 数据并做格式转换 | 用于 kernel/PMU 时间线，不提供逐指令 cycle token |
| `/data/cjxu/mcruntime`, `mcruntime-test` | MACA runtime API 与测试；`mctxTracer` 软件 API trace、profile 状态 | 运行时功能/API 跟踪；不是硬件 cycle trace |
| `/data/cjxu/MC_API_Test` | 厂商 runtime API 测试（含 `mctxTracer` 测试） | 功能对齐；不提供指令级 cycle 数据 |

## 3. 工具链事实

### 3.1 已安装 tracer 的采集限制与根因（已解决）

- `/opt/maca/bin/cycle-trace-ng` 版本 3.7.0（2026-04），驱动 3.8.23（2026-11）。
- 直接在线采集只得到 wave/time token；raw DPG 仅 0–320 B，无指令 token。
- **根因不是版本不兼容，而是子进程缺少驱动 cycle-trace 模式环境变量**。需要让
  被 trace 的应用在以下环境中运行（可用 wrapper 注入）：

  ```bash
  export MACA_EXT_FORCE_COMP_PERF_ENABLE=1
  export MACA_EXT_CYCLE_TRACE_MODE=1
  export CYCLE_TRACE_MODE=1
  exec ./your_kernel_app "$@"
  ```

  然后用 3.7.0 tracer 以该 wrapper 作为应用启动，并且**必须显式给
  `--token-msk`**（本轮实测：默认 mask 在 3.8.23 上只得到 wave 事件；显式 mask
  才出现指令 token）：

  ```bash
  --token-msk inst_type,inst_pc,arrival,wave_start,wave_end,time,timestamp
  ```

  已验证：`dep_small`（128 blocks × 64 threads × 64 iters）单流得到 191 个 X
  事件（含 32 个 metadata/4 个 thread_name；执行事件 155），其中 MTE 68
  （= 64 次 FMKA + 4）、STE 23、Branch 11、Synchronization 10、S_NOP 6、LDU 3、
  GVM Load/Store 各 1，以及 16 个 wave start/end。`--target-peu 15`（四个 wave
  slot）时一次采样得到 314 个事件、其中两条流各 68 MTE；另两个 slot 只有 wave
  事件——说明采集仍有 slot/token 级不完整，逐指令校准前必须检查完整性。
- 另一个必要条件是 **grid 必须足够大**（目标 AP 上确实有 wave；沿用
  `grid > 104` 的经验规则）；单 block（grid=1）会被调度到不确定的 AP/PEU，
  可能完全采不到。目标 PEU 默认 `--target-peu 0x1`（wave slot 0）。
- 结论：**旧 3.7.0 tracer 在当前驱动上可用**；之前“版本不兼容”的判断是错的。
  采集脚本 `tools/cycle_calibration/run_cycle_trace.sh` 已加入显式 token mask 与
  `--target-peu 15` 默认值。

### 3.2 解析器能力已验证

用已安装的 3.7.0 解析器解析新仓库自带的 raw 数据
`/data/cjxu/cycle-trace/tests/C500.dat_dpc_0`（524 KB）：

```bash
cp /data/cjxu/cycle-trace/tests/C500.dat_dpc_0 /tmp/
/opt/maca/bin/cycle-trace-ng --only-parse --input-rawdata /tmp/C500.dat_dpc_0 \
  --format json --filename /tmp/C500parse --target-device 0 --target-ap 0
```

得到 **111,052 个事件 / 109,800 条指令 token**：MTE3 MMA 49,152；MTE 22,104；
BSM 13,824；GVM Load 9,216；STE 8,328；Synchronization 5,064；GVM Store 1,536；
Branch 384；LDU 168；S_NOP 24。说明 token 格式/解析器完整，缺的只是采集端。

### 3.3 新 cycle-trace 源码

- `cycle-trace-sampler/cycle_trace_sampler.cpp`：token mask 默认 `0xfff`（全部
  12 类）；`--token-msk` 可逐类选择；当 perfcounter sample 配置生效时会降级为
  `perf_counter|wave_start|wave_end|time|timestamp`。
- `dpg_config.json`：observed 流为 `[0,1,3,6,7,11]`，即 **inst_type(0)、inst_pc(1)**、
  user_data、wave_start/end、isu_starve_type。
- 新仓库的目标产物是 `bin/cycle-trace`（解析）与 `bin/cycle-trace-sampler`/`xperf`
  （采集）；`next_generation/` 提供 python plugin、`isa_type.csv` 与 PC/asm 映射。
- 构建需要 gerrit 子模块（`external/perfetto`、`external/perfetto-deps`，提供
  `metax/tcutl`、proto_api）；当前 checkout 的子模块为空。新 sampler 的采集路径
  是拿到自定义 kernel 指令级 trace 的关键（见第 6 节）。

### 3.4 mcpti/profiler 的互补能力

- `mcpti`/`profiler` 是 **PMU/activity profiler**，不是指令级 cycle trace。profiler
  可以产出 Summary、CE Statistics、**ISU Statistics**（含 “ISU stall cycles
  layout”）、Memory Statistics（VL1/L2C 命中率、DNOC 延迟直方图）、Workgroup
  Memory 等指标（`/tmp/mcpti_research/metrics.txt`）。
- profiler 通过 `profiler_server` + GUI/HTTP 客户端采集，依赖 pmu 事件配置
  （`*.pcd`，加密）。在 profiling-scope 测试中已产出 Summary/CE 指标，例如
  vectorAddition：**164,380 instructions / Total Cycles 2,600.55 Kcycles /
  Average Wave life 2,756.61 cycles**（with/without profiling 变体成功）；
  复合报告合计 1,479,539 instructions。ISU stall 指标在指标清单中，但本次报告
  只选了 Summary/CE 子集；profiler 流程仍偶发 segfault / “list index out of
  range”。
- 结论：profiler 的 instructions/cycles/wave-life（以及可选 ISU stall）可作为
  kernel 级/聚合校准的补充；指令级时序仍以 cycle-trace 为准。

### 3.5 已实际采集到的 live 指令 trace

- 用 3.1 的 wrapper 环境 + 显式 token mask + 3.7.0 tracer，`dep_small` 得到
  含指令 token 的 trace：单流 191 个 X 事件 / 68 条 MTE（见 3.1）；多 slot 采样
  314 事件 / 2 条指令流。另一个多 block 测试得到 **11,808 条指令事件**
  （MTE 3,444；S_NOP 1,968；LDU/STE/Synchronization 各 1,476；GVM Load 984；
  Branch/GVM Store 各 492）。
- 注意：目标 `--target-peu` 选择 wave slot（默认 slot 0），trace 只含该 slot
  可见的指令；多 wave/多 block 时 slot 会复用。做逐指令校准应使用足够大的 grid
  保证目标 AP 有 wave，并用 `--kernel-probe 0` 编译应用以启用 PC/asm 映射。
- 现有 live 采集还观察到 token 采样/丢弃的可能（小 kernel 的 dep trace 只有
  155 事件，而源指令数更多；DPG token 的 `drop_num` 字段存在），因此逐指令
  校准前应先确认捕获完整性与采样参数（`--dpg-page-num`、`--pack-timeout`、
  不使用会丢 token 的 `--filter`），或改用 next_generation 采样器。

### 3.8 mcTracer / mcProfiler 实操（2026-11-29）

**mcTracer（20261104.1465）**：

- `$MACA_PATH/bin/mcTracer` 自带 RPATH `/opt/maca/lib`（旧 3.7.0 库），直接运行报
  `undefined symbol: mctxTracerTeardown`；`LD_LIBRARY_PATH` 不能覆盖 RPATH。
- 可用做法：把 `mcTracer` 与匹配的 `$MACA_PATH/lib/libmcToolsExt_lite.so` 复制到
  同一目录（RPATH 的 `$ORIGIN` 先命中），并
  `LD_PRELOAD=$MACA_PATH/lib/libmcruntime.so`（`MACA_EXT_MCTX_PROTO_VERSION` 由
  libmcanalyzer 提供）：
  ```bash
  mkdir -p /tmp/mctracer_new
  cp $MACA_PATH/bin/mcTracer $MACA_PATH/lib/libmcToolsExt_lite.so /tmp/mctracer_new/
  MACA_VISIBLE_DEVICES=0 LD_PRELOAD=$MACA_PATH/lib/libmcruntime.so \
    /tmp/mctracer_new/mcTracer --mctx --odname acl_elem --name elem <app>
  ```
- 输出 `<odname>/<name>-<pid>.json`（Chrome trace）：`mcGetDevice`/`mcMalloc`/
  `mcMemcpy`/`mcLaunchKernel` 等 API 事件，以及 kernel 事件的 grid/block/
  registers_per_thread/occupancy/queue_ts/submit_ts。`--odname` 用相对名，
  传绝对路径会被二次拼接。
- **版本必须匹配**：3.7.0 的 mcTracer 配 20261104 runtime 会把 mctensor kernel
  判成“incompatible device”，且找不到 `libmctensor.so.1`。

**restricted ACL 测试**（`~/maca/workspace/out/Release/mxc500-20261104-1465/
linux/x86_64/restricted/Internal_Test/acl/bin`）：

- 6 个 mctensor 测试（compatibility/elementwise/reduction/contraction/
  contraction_batched/plan_cache）；elementwise 与 contraction 均为
  **grid=1 block × 256 threads（4 waves）**，regs 20–80、occupancy 15%。
- mctensor 的 contraction 走的是非 MMA 实现：mcProfiler 的 `MMA_16CYCLES`/
  `MMA_32CYCLES` 桶为 0。
- 对这类 1-block 测试做 cycle-trace-ng 指令采样只得到 metadata/wave 事件
  （DPG 需要 ≥104 block 才有足够 token），因此指令级验证改用 104-block 驱动。

**mcProfiler kit（20261112.1479，`/tmp/perfkit/mcProfiler-linux`）**：

```bash
./mcProfiler perf_exec --cmdline "<test>" --casename acl_elem --per-kernel
# 报告输出到 ./output<timestamp>/{report.txt,report.txt.json,*.csv,*.png}
```

- Summary（Total/Compute/Memory Instructions、Total Cycles、AP busy、RoofLine）、
  CE Statistics（WORKGROUPS/WAVES/Average Wave life）、ISU Statistics、
  Memory Statistics、各 DPC 计算周期与 ISU stall 布局。
- ISU 的 `Compute Instructions Cycles Rate` 只有四个桶：
  **`MTE_4CYCLES` / `MTE_16CYCLES` / `MMA_16CYCLES` / `MMA_32CYCLES`**，
  与 4.3 的 4/16 类节拍和 MMA 16/32 类一致，是厂商计数器侧的独立佐证。
- 该工具给聚合指标，不给逐指令时序；逐指令时序仍用 cycle-trace-ng。

### 3.9 硬件 ISU 计数器给出的指令类别（mcProfiler event list）

mcProfiler kit 的 `tools/events_generator/event_all.json` 在 `perfList.ISU`
中按 ID 枚举了 AP 性能事件，直接给出硬件侧的指令/周期类别：

- 指令计数：`AP_PERF_INSTS_VALU`、`_MMA`、`_SALU`、`_GVM`（+`_RD/_WR/_ATOMIC`）、
  `_BSM`、`_LDU`、`AP_PERF_INST_MISC`、`AP_PERF_INST_TRANS_FP32/FP16`；
  MMA 细分 F64/F32/TF32/FP16/BF16/INT8/TF64；GLOBAL/GENERIC/PRIVATE 的
  RD/WR/ATOMIC；另有 FMA_F32/F64、MOV_PRSV、SWAP。
- 周期计数：`AP_PERF_INST_CYCLES_VALU`（+`_4CYCLES`/`_16CYCLES`/
  `_MUL_THREAD`）、`_SALU`、`_GVM`（+`_RD/_WR`）、`_BSM`（+`_RD/_WR`）、
  `_MMA`（+`_8CYCLES`/`_16CYCLES`/`_32CYCLES`）、`_MTE_NON_MMA_CYCLES`、
  `_GLOBAL`。
- 仲裁 stall：`AP_PERF_ISU_ARB_{WSM,VLS,DATA,VALU}_STALL`；另有
  `AP_PERF_ISU_AP_BUSY`、IFU/IDU/EXU busy。
- 每 PEU：`AP_PERF_PEU0..3_WAVES`、`AP_PERF_PEU{00,01,10,11}_{MMA,CMD}_CYCLES`
  （4 个 PEU 的 MMA/CMD 周期）；EXU 解码：MDEC/SDEC/VDEC/SALU/SREG。

映射到模型类：VALU→VectorAlu（4/16 cycle，16-cycle 桶与 SFU/trans 重叠）、
SALU→Scalar、GVM→VectorMemory、BSM→SharedMemory、MMA→Mma（8/16/32）、
TRANS→Sfu、LDU→Scalar（只有 `INST_LDU` 计数，没有独立 CYCLES 桶）、
MISC/branch→Special/Branch。GCN 的 message/branch 在这里对应 MISC/branch，
而不是独立的 message 单元。

**关于“5 单元窗口”**：计数器里没有直接的“每窗口 5 条”计数；可见的仲裁资源是
4 类 stall（WSM/VLS/DATA/VALU）。因此“5 个不同单元各一条”目前只能靠
trace 的同窗口多类事件来判定，不能从 perf 计数器推出。

### 4.4 混合类/多 wave 同窗口实验（2026-11-29）

目的：验证“每 PEU 的 issue 窗口从 8 个 wave 中选最多 5 个不同单元各发一条”。
驱动：AP0 上放两个 1024-thread block（blocks 0 与 104；每 block 16 waves，2 block
= 32 waves/AP = 8 waves/PEU），wave 按 `wave_id % 5` 分别执行
FMA（MTE）、exp（SFU）、scalar（STE）、LDS（BSM）、LDG（GVM Load），每类 4 次
迭代；`--target-ap 0 --target-peu 15`，显式 token mask。

结果：

- 1,462 个非 wave 事件；同一 PEU 的 tid 上 MTE/STE/BSM/GVM Load/
  Transcendental Function 全部出现，确实有 5 类并发驻留。
- 按 4-cycle 窗口统计（同 tid）共 1,343 个窗口：**1,226 个只有 1 条事件，
  115 个 2 条，2 个 3 条，没有任何 5 条窗口**；2 条窗口以控制相关为主
  （STE+Branch、STE+S_NOP、S_NOP+MTE）以及少量 MTE+STE/BSM/Branch。
- 同 ts（精确相等）的多事件只有 6 组，最多 2 条。

结论与限制：在该混合负载上，trace 表现为“每 PEU 每 4-cycle 窗口约 1 条”，
没有 GCN 式的 5 单元 burst。但 trace 的 `inst_type` token 可能以 wave bitmap/
类别 token 聚合，token 采样也可能丢失部分指令；因此这条证据是**倾向于不支持
5 单元窗口**，还需要 token 格式/采样器源码确认（见 3.x 调研）后再下最终结论。
无论窗口宽度如何，指令类别本身已由 3.9 的 ISU 计数器钉死为
VALU/SALU/GVM/BSM/LDU/MMA/TRANS/MISC。

### 4.5 发射类别与窗口结论（截至 2026-11-29）

把 3.9 的硬件计数器与 4.4 的实验合起来，得到当前可落地的结论：

| xcore 类 | 硬件计数器 | GCN 类比 | 模型 `IssueClass` |
|---|---|---|---|
| VALU / MTE | `INSTS_VALU`、`INST_CYCLES_VALU(_4/_16/_MUL_THREAD)`、`MTE_NON_MMA_CYCLES` | MTE 向量 | `VectorAlu` |
| SALU | `INSTS_SALU`、`INST_CYCLES_SALU` | STE 标量 | `Scalar` |
| GVM | `INSTS_GVM(_RD/_WR/_ATOMIC)`、`INST_CYCLES_GVM` | LDG / LDG-ST | `VectorMemory` |
| BSM | `INSTS_BSM(_RD/_WR/_ATOMIC)`、`INST_CYCLES_BSM` | LDS / smem | `SharedMemory` |
| LDU | `INSTS_LDU`（无独立 cycles 桶） | 标量 load | `Scalar` |
| MMA | `INSTS_MMA`、`INST_CYCLES_MMA(_8/_16/_32)`、F16/BF16/F32/F64/TF32/TF64/INT8 细分 | — | `Mma` |
| TRANS | `INST_TRANS_FP32/FP16` | — | `Sfu` |
| MISC | `INST_MISC`、`MOV_PRSV`、`SWAP`、branch/control | message/branch | `Special` / `Branch` |

- GCN 的 5 类对应前 5 行（STE→SALU、MTE→VALU、message/branch→MISC、
  LDS→BSM、LDG→GVM）；xcore 另外有 MMA、TRANS 两个专用管道，所以**类别数是
  8 类，不是 5 类**。
- 仲裁 stall 只有 4 类（`ISU_ARB_{WSM,VLS,DATA,VALU}`），它们不是“5 个 issue
  单元”的直接证据。
- 窗口宽度：混合 5 类、8 waves/PEU 的 trace（4.4）中，1,226/1,343 个 4-cycle
  窗口只有 1 条事件，115 个 2 条、2 个 3 条，**没有 5 条窗口**；同 ts 多事件
  只有 6 组、最多 2 条。当前证据倾向“每 PEU 每 4-cycle 窗口约 1 条”，不支持
  GCN 式 5 单元 burst；token 编码/采样仍是未决 caveat（待 `/data/cjxu` 的
  cycle-trace/LLVM/runtime 源码审计确认）。
- cycle-trace 源码侧（2026-11-29 审计）：C500 `inst_type` token 是
  **8-bit wave bitmap + 3 个 4-bit 指令类字段 + drop_n**（C700 为 4 个 6-bit
  字段）。parser 对每个置位的 wave bit 消费一个类字段，最多表达 **4 条共发
  指令**（3 字段 + 4-wave BSM-drop 合成槽），**结构上不可能表达 5 条**。
  类枚举为 BRA/MMA/SYNC/MISC/GVM_{GENERIC,LD,ST,ATOMIC}/BSM/TRANS/MTE/LDU/
  STE/NOP/NULL；`isa_type.csv` 的 pipeline 列是 11 个编码族，归并为
  MTE/STE/BSM/GVM/LDU 五大家族 + MTE3(MMA) + sync/branch(STE1)。整个
  cycle-trace 仓库没有 issue window/arbitration/unit_sel/5-unit selection；
  `ISU_STARVE_TYPE` 只有 `pipe_id:2`（4 pipe）。实测 C500.dat 的 105,895 个
  INST_TYPE token：101,966 个带 1 条指令、3,929 个带 2 条、0 个带 3 条；
  `example.json` 同 (PEU,ts) 最多 4 条（1:31,850、2:522、3:96、4:6）。
- LLVM 源码侧（MetaXGPU 后端，2026-11-29 审计）：
  `TableGenSrc/MetaXGPUSchedule.td` 明确 `IssueWidth=1`、`MicroOpBufferSize=1`；
  post-RA hazard recognizer 的 `atIssueLimit()` 恒为 true（**每 cycle 只能发一条**），
  整个后端没有 5 单元/多指令 issue window。唯一的 superscalar 机制是 xcore2000
  （MXG）的 2 条 co-issue（SPE slot 0 + CPE/TPE slot 1，默认关闭），xcore1000
  不适用。资源也只有 `HWVALU/HWSALU/HWBranch/HWExport` 与三个 arrive 计数
  （`HWGVMArrive=63`、`HWBSMArrive=15`、`HWScalarArrive=1`），没有 HWTPE/HWMMA/
  HWMTE3；`WriteTrans` 是死代码，TPE/MMA 在 TableGen 里落到 `HWVALU`。
  MMA 的真实周期在 hazard 表：8/16/32/64-cycle 类，issue gap 1/3/7/15；
  `MMA_16X16X4F32`=32、`MMA_16X16X16F16`=16、`MMA_16X16X16I8`=8（我们实测的
  16/16/8 与之一致；f64 的实际 issue 间隔我们实测为 32，按 32 类处理）。
- runtime/profiler 源码侧（mcruntime/mcpti/profiler/MC_API_Test，2026-11-29
  审计）：ISU 事件表（`pf.xls` → `event_all.json`）里 `VALU` 即 MTE、
  `SALU` 即 STE；`INST_CYCLES_VALU_4CYCLES` 是普通 VALU，
  `VALU_16CYCLES` 是 `trans_fp32/fp64 + mte_pi_seg_sel_f64`（16-cycle SFU/
  trans 桶）；`MMA_16CYCLES` = i32/fp16/bf16，`MMA_32CYCLES` = int8/int4
  （旧映射为 8-cycle；我们的 inline-asm/trace 实测 i8=8，LLVM hazard 也为
  8-cycle 类，模型保留 8），`MMA_8CYCLES` 为 legacy。工具链没有 5 单元窗口/
  issue width 的文档或字段（`peu_instruction_width_` 声明后从未赋值）；
  profiler 利用率公式按 `AP cycle × 4`（4 PEU × 1 条）折算，不是 5。ISU 只有
  4 个仲裁 stall（WSM/VLS/DATA/VALU）和 `isu0/isu1` 两个 fetch client。
- 模型侧：保持“每 wave 类内节拍 + 每 PEU 每周期 1 条 + 每类上限”。LLVM、
  cycle-trace 与 profiler 源码都不支持 xcore1000 的 5 单元窗口，**不实现
  GCN 式 5 条 burst**；仅保留“每 PEU 1 条/cycle”的预算。

## 4. 从 `C500.dat_dpc_0` 得到的 xcore 发射行为

分析工具：`tools/cycle_calibration/analyze_trace.py`。该 trace 覆盖 4 AP × 2 PEU
（tid = (ap*256+peu)<<16|0xffff），共 312 个 wave start/end、24 个 wave-slot 组，
trace 时长约 257k cycle。

### 4.1 事件宽度与共发射

- 所有指令类事件（MTE/MTE3 MMA/BSM/GVM/STE/LDU/Branch/S_NOP）的 `dur` 都是
  **4 cycle**；Synchronization/Wave start/end 为 0。4 cycle 是 trace 的 issue-slot
  宽度，不是指令执行延迟。
- **没有同 cycle 多单元共发射**：109,800 个 (tid, ts) 中每个时间戳最多 1 条指令
  事件；按 4-cycle 窗口统计，99.8% 的窗口只有 1 条，217 个窗口有 2 条（但位于
  不同 cycle）。这直接反驳“每 PEU 同 cycle 向 5 个单元各发一条”的 GCN 假设。
- 每个 PEU 的事件流以 4-cycle 网格为主（每 tid 92% 以上 ts%4 同相位；不同 AP 的
  时钟域相位不同），表现为**每 PEU 每窗口至多一条指令**。

### 4.2 每 PEU 的类发射间隔（跨驻留 wave 聚合）

| 类 | 中位间隔（cycle） | 说明 |
|---|---|---|
| MTE | **4** | 向量/其他 MTE；模式 4/8/12 |
| STE | **4** | scalar 类 |
| MTE3 MMA | **16** | 本 kernel 的 MMA 类型；模式 16/32 |
| BSM | **16** | LDS |
| GVM Load | **32–48** | 随 PEU 不同 |
| GVM Store | 8–20 | |
| LDU | ~11 | 次数少 |
| Branch | ~4369 | 循环级 |
| Synchronization | 256 | barrier/arrive 等待 |

- Wave start 间隔在 PEU 内约 **56–60 cycle**；首个指令事件在 wave start 后约
  400 cycle（prologue/setup）。
- 这些间隔是“PEU 在有多 wave 驻留时的类服务节拍”，不是单 wave 的指令延迟；
  类 token 不含 mnemonic/PC，无法区分 FMKA 与其他 MTE。**注意**：对依赖链，
  相邻同类事件的“中位数”会被簇/令牌间隙污染；应看同一 wave 内该类事件的
  **span / mean interval**。
- **live 依赖链验证（dep_small，64 次 FMKA 链）**：MTE n=68/流，span 2416–2956
  cycles，mean interval **36.1–44.1 cycles**；同 wave 的 clock64 微基准为
  **36 cycles/次依赖 FMKA**。时间戳单位确为 core cycles，`dur=4`/4-cycle 网格
  只是 issue-slot 标记。**但 36 不是 FMKA 的写作回延迟**：该 kernel 的循环控制
  （STE→STE→S_NOP→Branch + 18 拍重定向）本身就是 36 拍/迭代，单条 FMKA 在
  循环里只占 4 拍（见 4.3）。
- wave 配对时长 3894–8442（含多 kernel/prologue），不能直接当单次 loop 时长。

### 4.3 逐类发射节拍：inline-asm + 三类驱动的 live trace

用 `tools/cycle_calibration/issue_cadence_bench.cu` 的 volatile inline asm 固定
指令序，消除编译器调度/rematerialize 的干扰；再用单次 launch、104 block 的
专用驱动在 C500 上采集同一指令流的 live trace：

| 类 | inline-asm 边际节拍 | live trace 事件 | 观测 |
|---|---|---|---|
| 向量 ALU（fma/fmka/fmac/mul/add/iadd/and/xor） | **4**（K=1..8 串行/独立链斜率 4.0） | MTE | 中位 4 拍，401/439 恰为 4；每 8 条后 36 拍控制间隙 |
| SFU（exp/log/sqrt/rcp/sin/cos） | **16** | `Transcendental Function` | 中位 16 拍，224/255 恰为 16；7×16 + 68 = 180/迭代 |
| MMA i8 | **8** | `MTE3 MMA` | — |
| MMA f16/tf32 | **16** | `MTE3 MMA` | 中位 16，224/224 恰为 16；7×16 + 100 = 212/迭代 |
| MMA f32/f64 | **32** | `MTE3 MMA` | 实测斜率 32.1–32.2 |
| LDS/BSM | **4** | `BSM` | 中位 4 拍（独立 224/273 恰为 4；依赖自链同为 4） |
| GVM Load（104 block，热地址） | 独立 **152** / 依赖 **176** 拍/load | `GVM Load` | 带宽项主导（模型 158 接近）；冷地址微基准 ~390 |
| LDU（常量/标量 load） | 依赖 **44** 拍 | `LDU` | 中位 44（223/259 恰为 44）；独立 LDU trace 稀疏但 14/17 个间隔为 4 |

- 循环控制结构（三类驱动的迭代边界完全一致）：
  `末条类指令 +4 STE +8 STE +12 S_NOP +18 Branch ... +36 下一迭代首条类指令`。
  也就是说 branch 后有 **~18 拍取指/重定向气泡**；一个循环体 = 类指令流 +
  36 拍控制。
- 串行 FMKA 直接驱动（与 `dependent_chain` fixture 同形：8 条/迭代）实测
  **64 拍/8 条**；单条/迭代为 36 拍（控制主导）。这解释了旧模型把 36 当
  依赖延迟的来历。
- `issue_cadence_bench` 的独立链 K 扫描斜率是 4/16/8/16/32；早期 compiler-loop
  微基准的 8/36 里混入了 rematerialized `mov` 与循环控制，不再作为类节拍。

### 3.6 LLVM 后端补充事实（MetaXGPU，2026-11-29）

- 调度模型 `MetaXGPUSchedule.td`：`IssueWidth=1`、`MicroOpBufferSize=1`；
  post-RA hazard 识别器明确 **“We can only issue one instruction per cycle”**
  （每 wave 一条）。`ProcResource<1>` 是编译器资源类（HWVALU/HWSALU/HWBranch/
  HWGVMArrive/HWScalarArrive/HWBSMArrive/HWExport），不是每 PEU 多实例硬件模型。
- **没有 GCN 式 5 单元/5 wave 窗口**；LLVM 没有 per-PEU 多 wave 发射仲裁。
- `WriteTrans`（transcendental）只有声明、无 HWWriteRes，**从未被使用**；
  exp/log/sqrt/rcp/sin/cos 等在 MTE1 中 `SchedRW=[WriteVALU]`，但硬件 TSFlag 是
  `IsTPE=1`（hazard 注释：“TPE (SIN/COS/RCP/RCPI/SQRT/RSQ/LOG/EXP)”）；SFU/TPE
  的实际延迟需要外部校准。
- MMA：hazard 模型给出 8/16/32/64 cycle 类与 issue gap 1/3/7/15；`fma_f32` 注释为
  “takes 4 or 16 cycles depending on the device”，xcore1000 属于哪种需实测。
- 拓扑/occupancy：warp 64、8 warps/PEU、4 PEU/AP、16 barriers/AP、block 1..1024；
  `getMaxBlocksPerAP` 对 1-wave block 返回 32，否则 `min(32/waves, 16)`。
- 结论：LLVM 支持“每 wave 每 cycle 一条、单流顺序发射”，但不提供 xcore 的
  PEU 级多 wave 发射端口/单元共享事实；必须用 cycle trace/计数器判定。

### 3.7 mcpti/profiler/mcruntime/MC_API_Test/mcruntime-test 补充

- **mcpti**（`/data/cjxu/mcpti`，API v18）：提供 kernel activity（`CONCURRENT_KERNEL`
  的 ns 级 start/end/queued）、host callbacks、以及 Event/Metric 硬件计数器路径
  （`AP_PERF_INSTS_*`、`AP_PERF_INST_CYCLES_*`、`AP_PERF_ISU_*`、`AP_PERF_WAVES`、
  `AP_PERF_PEU{0..3}_WAVES` 等）。限制：`KERNEL` activity 未实现（静默成功但无
  record）；**PC sampling 是 TODO stub**；`Profiler Target` 的 SetConfig 缺少
  NVPM ConfigImage builder；没有逐 wave/逐指令时间戳。
- **profiler**（`/data/cjxu/profiler`，mcProfiler）：有可用预编译 kit（`/tmp/perfkit/`
  或 `/tmp/perf-kit/`，version 20261112.1479），per-kernel 报告包含 instructions、
  total cycles、average wave life、ISU stall layout、指令类别计数（MTE/MMA/STE/
  GVM/BSM/LDU）、AP/DPC busy 等；没有逐指令/逐 wave 时间线。可作为聚合校验。
- **mcruntime 直接计数器路径（补充，未在本环境验证）**：`mcProfilerConfigFile({fp})`
  或设备初始化时的 `MACA_DBG_PROFILER_FILE=<cfg>` 在源码中可在每次 kernel 启动/
  结束时快照 CE/RM/ISU/SL1/VLS/VL1/L2C/L2A/L2X block counter 并写入
  `resultFile`；配置格式为 `blockType=ISU eventId=89,8,9,31,42` 等（无需
  mcProfiler server）。我们用 `MACA_DBG_PROFILER_FILE` + dep_small 实测**没有生成
  resultFile**（可能需特权/不同 runtime 构建或 C500 event-ID 校验），暂以
  mcProfiler kit/mcpti Event API 为准。ISU ID 表当前
  只核对过 C600（`cts/pv_test/c600/profiler_common/src/profiler_event_id.cpp`：
  INSTS_VALU=8、INSTS_MMA=9、INSTS_SALU=10、INSTS_GVM=11、INSTS_BSM=15、
  INSTS_LDU=16、AP_BUSY=89、ISU arb stall=79-82），C500 用法需先用
  `mcptiEventGetIdFromName` 验证。`MACA_EXT_CYCLE_TRACE_MODE` 取值 0 off / 1 user
  kernels / 2 whitelist / 3 DiDt / 4 builtin（`mcctrl/feature_deprecated.h`）。
- **mcruntime**：`mcGetDeviceProperties` 的 `multiProcessorCount` 是 AP 数、
  `maxThreadsPerMultiProcessor = wave*32`；`clockRate` 是 **max engine clock（标称
  1600 MHz）**，实际 DPM 最高 1125 MHz、空闲 ~428 MHz，不能当作运行 cycle 频率；
  `IsaInfo` 有未赋值的 `peu_width_/peu_instruction_width_`（不可用）；timestamp
  频率 1000 MHz（1 ns）。
- **MC_API_Test**：有 mcpti Event/Metric、mctx tracer、mcProfiler JSON 的 Catch2
  用例（`catch2/mc/module/pti`、`catch2/mc/tracer`、`catch2/mc/profiling`）；
  `cts/pv_test/c600/*` 是 C600 专用硬件计时探针（best_wave_launch 用 `RM busy /
  dispatched waves` 期望 <=6 cycle/wave，alu_peak 用 ISU/AP_BUSY 算 PEU 利用率）；
  C500 可复用的主要是计数器/device attribute 样例，且 C500 的 event ID 需现场验证。
- **工具/驱动版本分裂风险**：仓库（Nov 2026 build 2192）比两个用户态安装都新；
  cycle-trace-ng/xperf 只在旧 3.7.0 安装中，20261104 SDK 只带 mcTracer；mcTracer
  3.7.0 可用、20261104 独立运行缺 `mctxTracerTeardown`；mcProfiler kit 需
  `/tmp/perfkit`（或 /tmp/perf-kit）中的 20261112.1479 版本。`MACA_EXT_CYCLE_TRACE_MODE`
  取值 0 off / 1 user kernels / 2 whitelist / 3 DiDt / 4 builtin；采集用户 kernel
  用 1（wrapper 已设置）。
- **mcruntime-test**：AMD ROCm 4.2 HIP 快照（simdPerCU/MaxWavesPerSimd），
  与 C500 无关，不作校准依据。

## 5. 与当前模型对照的结论

1. **不实现 GCN 式 5 单元窗口**：用户已澄清 5 单元/4-cycle 窗口只是 AMD GCN 的
   举例；LLVM 后端只有“每 wave 每 cycle 一条指令”（IssueWidth=1，post-RA hazard
   注释），xcore trace 中同一 (tid,ts) 最多 1 条指令、4-cycle 窗口内 99% 以上只有
   1 条（109,800 指令样本无同 cycle 多单元共发）。模型继续保持每 wave 单条顺序流；
   是否再加“每 PEU 4-cycle 窗口”约束需要更多逐 slot trace 证据。
2. **类节拍需要重新校准**：trace 的类级聚合中位数（MTE 4、MMA 16、BSM 16、
   GVM 32–48、STE 4）会被簇/间隙污染；对依赖链，live trace 的 MTE span/mean
   已验证为 **36 cycles**，与 clock64 的 FMKA 依赖延迟一致。其余类（MMA/BSM/GVM/
   simple/scalar）仍需 **kernel-probe + PC/ISA 映射** 采到自定义 kernel 后逐指令
   校准；当前 `clock64` 的 FMKA 8 / LDS 72 / GVM 390 仍是已验证数据。
3. **Wave/PEU 拓扑**：8 waves/PEU、wave start ~56 cycle、4-cycle token 网格与
   occupancy 修正后的拓扑一致；wave dispatch/residency 仍可作为下一阶段。
4. **采集路径**：3.7.0 tracer + 3.1 的 cycle-trace 环境变量 + **显式 token mask**
   才能采集指令 token；新 sampler/next_generation 用于 per-PC 映射/更完整的采样
   控制。采集工具与回归见 `tools/cycle_calibration/run_cycle_trace.sh`。
5. **聚合计数器**：mcpti Event/Metric 与 mcProfiler kit 可交叉校验指令类别计数、
   per-AP/PEU wave 数、ISU stall/周期；它们不能替代逐指令 trace。

## 6. 下一步（校准路线）

1. 用 `tools/cycle_calibration/run_cycle_trace.sh`（3.7.0 tracer + 3.1 环境
   wrapper + 显式 token mask）对微基准（dependent/independent/share/waves）
   采集 JSON trace；应用用 `--kernel-probe 0` 编译以启用 PC/asm 映射，并先校验
   token 完整性（事件数/预期指令数、四个 slot 是否都有指令）。
2. 如需更完整的采样/PC 映射，再按 `cycle-trace` 的 `external/prebuild prefetch` +
   CMake 在 `/tmp` 副本中构建新 `cycle-trace-sampler`/`cycle-trace`（gerrit
   子模块 `perfetto`/`perfetto-deps` 提供 `tcutl`；不修改 `/data/cjxu` 原树）。
3. 逐指令校准：per-wave/per-class issue cadence（MTE/MMA/BSM/GVM/simple/scalar）、
   MMA 8/16/32/64 类、TPE/SFU、wave dispatch、barrier 行为；与 `clock64` 结果
   交叉验证，并用 mcpti/mcProfiler 的聚合计数器对照。
4. 在此之前，`docs/cycle-model.md` 的现有 clock64 参数保持不变；GCN 5 单元窗口
   仅作为历史对照，不作为 xcore 模型输入。

## 7. 复现命令

```bash
# 解析 MetaX 自带 raw 数据（已安装 3.7.0 解析器即可）
cp /data/cjxu/cycle-trace/tests/C500.dat_dpc_0 /tmp/
/opt/maca/bin/cycle-trace-ng --only-parse --input-rawdata /tmp/C500.dat_dpc_0 \
  --format json --filename /tmp/C500parse --target-device 0 --target-ap 0

# 统计类/共发射/间隔/wave
python3 tools/cycle_calibration/analyze_trace.py /tmp/C500parse_dpc_0.json

# 在线采集（显式 token mask + 四个 wave slot；wrapper 注入 cycle-trace 环境）
MACA_VISIBLE_DEVICES=0 tools/cycle_calibration/run_cycle_trace.sh \
  /tmp/cyclebench/dep_small dep_check 0
python3 tools/cycle_calibration/analyze_trace.py \
  tools/cycle_calibration/results/dep_check/trace_dpc_0.json
```

## 8. 调研结论（一句话）

MetaX cycle trace **现在可用**（3.7.0 tracer + 环境 wrapper + 显式 token mask，
tracer 参数必须放在目标命令之后），给出 4-cycle 粒度的逐 wave/逐类事件；时间戳
单位是 core cycles，`dur=4` 只是 issue-slot。用 inline-asm 固定指令序 + 三类
104-block 驱动实测：**向量 ALU 4 拍、SFU 16 拍、MMA i8/f16/tf32/f32/f64 =
8/16/16/32/32**；旧 36/48 拍是循环控制（2 scalar + S_NOP + Branch + 18 拍
重定向）而非依赖延迟。mcProfiler 的 ISU 桶 `MTE_4CYCLES / MTE_16CYCLES /
MMA_16CYCLES / MMA_32CYCLES` 独立佐证该结构。LLVM 后端与 trace 都不支持 GCN
式 5 单元窗口，xcore 发射模型按“每 wave 每周期一条、类内节拍”校准；
mcpti/mcProfiler 提供聚合计数器交叉校验，不提供逐指令时序。`docs/cycle-model.md`
的 5 单元窗口计划据此撤销。

*最后更新: 2026-11-29*
