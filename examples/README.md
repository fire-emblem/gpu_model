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

默认策略：

- 非对比型 example 默认只跑 `mt`
- 对比型 / 可视化型 example 显式保留 `st` / `mt` / `cycle`
- `15-sm-copy` 只跑 C500 runtime 校验
- `01-04` 由 `run_mxcc_case.sh` 固定跑 `st/mt/cycle`

## 例子列表

| 编号 | 例子 | 作用 | 验证重点 |
|------|------|------|----------|
| 01 | [vecadd-basic](./01-vecadd-basic) | 最小 xcore/mxcc 端到端入门 | mxcc 编译 + C500 执行 + 功能/cycle 模型 |
| 02 | [fma-loop](./02-fma-loop) | xcore 循环 + 浮点累积 | mxcc/C500 + 模型结果校验 |
| 03 | [shared-reverse](./03-shared-reverse) | xcore shared memory + barrier | mxcc/C500 + 模型同步路径 |
| 04 | [atomic-reduction](./04-atomic-reduction) | xcore global atomic 归约 | mxcc/C500 + 模型原子语义 |
| 05 | [softmax-reduction](./05-softmax-reduction) | 多阶段归约 | barrier + 数值计算，默认 `mt` |
| 06 | [mma-gemm](./06-mma-gemm) | MFMA 探针 | xcore MFMA 能力检测，默认 `mt` |
| 07 | [vecadd-cycle-splitting](./07-vecadd-cycle-splitting) | 写法对比 | 保留 `st/mt/cycle` 对比 |
| 08 | [conditional-multibarrier](./08-conditional-multibarrier) | 条件分支 + 多次 barrier | 合法 barrier 与条件分支共存，默认 `mt` |
| 09 | [dynamic-shared-sum](./09-dynamic-shared-sum) | 动态 shared memory | `extern __shared__` 路径，默认 `mt` |
| 10 | [block-reduce-sum](./10-block-reduce-sum) | 多 block 归约 | 独立 block reduction，默认 `mt` |
| 12 | [schedule-strategy-comparison](./12-schedule-strategy-comparison) | 调度策略对比 | 保留 `st/mt/cycle` 对比 |
| 13 | [algorithm-comparison](./13-algorithm-comparison) | 算法对比 | 保留 `st/mt/cycle` 对比 |
| 15 | [sm-copy](./15-sm-copy) | shared-memory copy 专项 | mxcc + C500 runtime 校验 |
| 16 | [occupancy-analysis](./16-occupancy-analysis) | occupancy 分析 (pure C++) | xcore1000 occupancy 报告 |
| 23 | [saxpy](./23-saxpy) | xcore1000 mxcc runtime 追加例子 | mxcc 编译 + C500 执行校验 |

> 11、14、17-22 已随 GCN/AMD 后端删除（W7），不再恢复。

## xcore1000 mxcc pipeline

`examples/common/run_mxcc_pipeline.sh` 编译并运行 01-04 与 23 的 mxcc 程序，再提取
01-04 的 device ELF 交给功能模型：

```bash
./examples/common/run_mxcc_pipeline.sh
```

需要 `mxcc`、`mxobjdump-open`、`llvm-objcopy`、`llvm-nm`、`MACA_PATH` 和
`CUDA_PATH`。产物写入 `examples/results/mxcc/`（已 gitignore）。

## 成功标准（01-04 模型模式）

- `stdout.txt` 包含 `... validation ok` 或 `mismatches=0`
- `trace.txt` 含 `[KERNEL]` / `[OCCUPANCY]` / `[event:wave_exit]`，`[SUMMARY]` 中
  `kernel_status=PASS`
- `trace.txt` / `trace.jsonl` / `timeline.perfetto.json` 非空

## Trace 产物

- `timeline.perfetto.json`: Chrome Trace / Perfetto 格式
- `trace.jsonl`: JSON Lines 快照 + 事件
- `trace.txt`: 文本摘要（RUN/MODEL_CONFIG/KERNEL/OCCUPANCY/EVENTS/SUMMARY）

模型时间说明：trace 中的 `cycle` 是模型推进计数，不是物理执行时间。
