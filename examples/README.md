# Examples

面向用户的可执行 kernel 例子，按难度编号组织。仓库为 MACA/xcore-only。

`01-04` 通过 `examples/common/run_mxcc_case.sh` 用 `mxcc` 编译、在 C500 上运行校验，
再提取 device ELF 交给功能模型执行；缺少 `mxcc`/`MACA_PATH`/`CUDA_PATH` 时回退到
已提交的 `.device.elf` fixture。`01-04` 会分别生成 `st` / `mt` / `cycle` 三套结果
（真实 trace 由模型 TraceArtifactRecorder 输出）。`05-10`、`12`、`13`、`15` 使用
`run_maca_example.sh`（mxcc + C500，仅做 runtime 校验）；`16` 是 pure C++ occupancy
示例；`23` 是 xcore/mxcc runtime 追加例子。

## 执行模式

| 模式 | 全称 | 说明 |
|------|------|------|
| `st` | SingleThreaded | 单线程功能执行，确定性语义参考 |
| `mt` | MultiThreaded | 多线程功能执行：block 级 worker 池并行，结果与 st 一致 |
| `cycle` | Cycle | xcore tick 驱动 cycle 模型，输出模型周期时间线 |

各例子的实际执行方式：

- `01-04` 由 `run_mxcc_case.sh` 固定跑模型的 `st` / `mt` / `cycle`（含 trace 产物）
- `05-10`、`12`、`13`、`15`、`23` 只做 mxcc 编译 + C500 运行校验，不进入模型模式
- `16` 是 pure C++ occupancy 示例，不涉及 kernel 执行

## 运行要求

- `01-04`：设置 `MACA_PATH` / `CUDA_PATH` 且 `mxcc` 可用时，编译并在 C500 上运行；
  否则自动回退到已提交 fixture，仍执行 `st/mt/cycle` 模型。
- `05-10` / `12` / `13` / `15` / `23`：必须设置 `MACA_PATH`、`CUDA_PATH`，并确保
  `mxcc` 可用；每个 `run.sh` 会编译 `.cu`、在 C500 上运行并校验 stdout。
- `16`：先构建 `occupancy_analysis_demo`，再运行 `run.sh` 或直接执行 demo。

## 例子列表

| 编号 | 例子 | 作用 | 验证重点 |
|------|------|------|----------|
| 01 | [vecadd-basic](./01-vecadd-basic) | 最小 xcore/mxcc 端到端入门 | mxcc 编译 + C500 执行 + 功能/cycle 模型 |
| 02 | [fma-loop](./02-fma-loop) | xcore 循环 + 浮点累积 | mxcc/C500 + 模型结果校验 |
| 03 | [shared-reverse](./03-shared-reverse) | xcore shared memory + barrier | mxcc/C500 + 模型同步路径 |
| 04 | [atomic-reduction](./04-atomic-reduction) | xcore global atomic 归约 | mxcc/C500 + 模型原子语义 |
| 05 | [softmax-reduction](./05-softmax-reduction) | 多阶段归约 | 多次 barrier + 数值计算（mxcc/C500） |
| 06 | [mma-gemm](./06-mma-gemm) | MMA/MFMA 探针 | xcore MMA 能力检测（mxcc/C500） |
| 07 | [vecadd-cycle-splitting](./07-vecadd-cycle-splitting) | 写法对比 | 多种写法结果对比（mxcc/C500） |
| 08 | [conditional-multibarrier](./08-conditional-multibarrier) | 条件分支 + 多次 barrier | 合法 barrier 与条件分支共存（mxcc/C500） |
| 09 | [dynamic-shared-sum](./09-dynamic-shared-sum) | 动态 shared memory | `extern __shared__` 路径（mxcc/C500） |
| 10 | [block-reduce-sum](./10-block-reduce-sum) | 多 block 归约 | 独立 block reduction（mxcc/C500） |
| 12 | [schedule-strategy-comparison](./12-schedule-strategy-comparison) | 调度策略对比 | 多调度策略结果对比（mxcc/C500） |
| 13 | [algorithm-comparison](./13-algorithm-comparison) | 算法对比 | 多算法结果对比（mxcc/C500） |
| 15 | [sm-copy](./15-sm-copy) | shared-memory copy 专项 | mxcc + C500 runtime 校验 |
| 16 | [occupancy-analysis](./16-occupancy-analysis) | occupancy 分析 (pure C++) | xcore1000 occupancy 报告 |
| 23 | [saxpy](./23-saxpy) | xcore1000 mxcc runtime 追加例子 | mxcc 编译 + C500 执行校验 |

> 11、14、17-22 已随旧后端删除（W7），不再恢复。

## xcore1000 mxcc pipeline

`examples/common/run_mxcc_pipeline.sh` 编译并运行 01-04 与 23 的 mxcc 程序，再提取
01-04 的 device ELF 交给功能模型：

```bash
./examples/common/run_mxcc_pipeline.sh
```

需要 `mxcc`、`mxobjdump-open`、`llvm-objcopy`、`llvm-nm`、`MACA_PATH` 和
`CUDA_PATH`。产物写入 `examples/results/mxcc/`（已 gitignore）。

## 成功标准

`01-04` 模型模式：

- `stdout.txt` 包含 `... validation ok` 或 `mismatches=0`
- `trace.txt` 含 `[KERNEL]` / `[OCCUPANCY]` / `[event:wave_exit]`，`[SUMMARY]` 中
  `kernel_status=PASS`
- `trace.txt` / `trace.jsonl` / `timeline.perfetto.json` 非空

`05-10` / `12` / `13` / `15` / `23` 运行时校验：

- `run.sh` 编译成功，C500 程序退出码为 0
- stdout 命中各自的校验串（`validation ok` / `mismatches=0` / `PASS` 等）
- 结果写入该 example 的 `results/`

## Trace 产物

- `timeline.perfetto.json`: Chrome Trace / Perfetto 格式
- `trace.jsonl`: JSON Lines 快照 + 事件
- `trace.txt`: 文本摘要（RUN/MODEL_CONFIG/KERNEL/OCCUPANCY/EVENTS/SUMMARY）

模型时间说明：trace 中的 `cycle` 是模型推进计数，不是物理执行时间。
