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

  然后用 3.7.0 tracer 以该 wrapper 作为应用启动即可采到指令 token。已验证：
  `dep_small`（128 blocks × 64 threads × 64 iters）得到 155 个事件，其中
  MTE 68（= 64 次 FMKA + 4）、STE 23、Branch 11、Synchronization 10、S_NOP 6、
  LDU 3、GVM Load/Store 各 1，以及 16 个 wave start/end。
- 另一个必要条件是 **grid 必须足够大**（目标 AP 上确实有 wave；沿用
  `grid > 104` 的经验规则）；单 block（grid=1）会被调度到不确定的 AP/PEU，
  可能完全采不到。目标 PEU 默认 `--target-peu 0x1`（wave slot 0）。
- 结论：**旧 3.7.0 tracer 在当前驱动上可用**；之前“版本不兼容”的判断是错的。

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

- 用 3.1 的 wrapper 环境 + 3.7.0 tracer，`dep_small` 得到 155 事件的指令 trace
  （见 3.1）；另一个多 block 测试（agent 的 live2）得到 **11,808 条指令事件**
  （MTE 3,444；S_NOP 1,968；LDU/STE/Synchronization 各 1,476；GVM Load 984；
  Branch/GVM Store 各 492）。
- 注意：目标 `--target-peu` 选择 wave slot（默认 slot 0），trace 只含该 slot
  可见的指令；多 wave/多 block 时 slot 会复用。做逐指令校准应使用足够大的 grid
  保证目标 AP 有 wave，并用 `--kernel-probe 0` 编译应用以启用 PC/asm 映射。
- 现有 live 采集还观察到 token 采样/丢弃的可能（小 kernel 的 dep trace 只有
  155 事件，而源指令数更多；DPG token 的 `drop_num` 字段存在），因此逐指令
  校准前应先确认捕获完整性与采样参数（`--dpg-page-num`、`--pack-timeout`、
  不使用会丢 token 的 `--filter`），或改用 next_generation 采样器。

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
  类 token 不含 mnemonic/PC，无法区分 FMKA 与其他 MTE。

## 5. 与当前模型对照的结论

1. **不实现 GCN 式 5 单元窗口**：xcore trace 没有同 cycle 多单元共发射；模型保持
   “每 PEU 每 cycle 至多一条”的预算。可以增加“每 wave 4-cycle 发射窗口下限”的证据，
   但不把 5 单元 burst 写成硬件事实。
2. **类节拍需要重新校准**：trace 给出的 MTE 4、MMA 16、BSM 16、GVM 32–48、STE 4
   与当前模型的 FMA 8 / simple 3 / BSM 28 / GVM ~45 有差异；但 trace 是类级聚合，
   必须用 **kernel-probe + PC/ISA 映射** 采到自定义 kernel 后再逐指令校准。当前
   `clock64` 的 FMKA 8 / LDS 72 / GVM 390 仍是已验证数据。
3. **Wave/PEU 拓扑**：8 waves/PEU、wave start ~56 cycle、4-cycle token 网格与
   occupancy 修正后的拓扑一致；wave dispatch/residency 仍可作为下一阶段。
4. **采集路径**：3.7.0 tracer + 3.1 的 cycle-trace 环境变量即可采集；新
   sampler/next_generation 用于 per-PC 映射/更完整的采样控制。采集工具与回归
   见 `tools/cycle_calibration/run_cycle_trace.sh`。

## 6. 下一步（校准路线）

1. 用 `tools/cycle_calibration/run_cycle_trace.sh`（3.7.0 tracer + 3.1 环境
   wrapper）对微基准（dependent/independent/share/waves）采集 JSON trace；应用
   用 `--kernel-probe 0` 编译以启用 PC/asm 映射。
2. 如需更完整的采样/PC 映射，再按 `cycle-trace` 的 `external/prebuild prefetch` +
   CMake 在 `/tmp` 副本中构建新 `cycle-trace-sampler`/`cycle-trace`（gerrit
   子模块 `perfetto`/`perfetto-deps` 提供 `tcutl`；不修改 `/data/cjxu` 原树）。
3. 逐指令校准：per-wave/per-class issue cadence（MTE/MMA/BSM/GVM/simple/scalar）、
   wave dispatch、barrier 行为；与 `clock64` 结果交叉验证。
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
```

*最后更新: 2026-11-29*
