# Examples

面向用户的可执行 kernel 例子，按难度编号组织。

`01-04` 已改造为 xcore1000/mxcc 例子，不再保留 HIP 版本：`run.sh` 通过
`examples/common/run_mxcc_case.sh` 用 `mxcc` 编译、在 C500 上运行校验，
再提取 device `.text` 交给功能模型执行。没有 mxcc/C500 时回退到已提交的
`.text` fixture；01-04 会分别生成 `st` / `mt` / `cycle` 三套结果，并保留原 HIP 例子的校验字符串。`05-13` 和 `15` 仍是原 HIP 例子。

## 执行模式

默认规则：

- 非对比型 example 默认只跑 `mt`
- 对比型 / 可视化型 example 显式保留 `st` / `mt` / `cycle`
- 专项例子可以只跑单一模式，例如 `15-sm-copy` 只跑 `cycle`
- 默认启用 `tools/hipcc_cache.sh` 复用 example 编译结果，可用 `GPU_MODEL_USE_HIPCC_CACHE=0` 关闭

模式说明：

| 模式 | 全称 | 说明 |
|------|------|------|
| `st` | SingleThreaded | 单线程功能执行，确定性语义参考 |
| `mt` | MultiThreaded | 多线程功能执行，Marl fiber 并行 |
| `cycle` | Cycle | Naive cycle 模型，带时间线估算 |

## 例子列表

| 编号 | 例子 | 作用 | 验证重点 |
|------|------|------|----------|
| 01 | [vecadd-basic](./01-vecadd-basic) | 最小 xcore/mxcc 端到端入门 | mxcc 编译 + C500 执行 + 功能模型 |
| 02 | [fma-loop](./02-fma-loop) | xcore 循环 + 浮点累积 | mxcc/C500 + 功能模型结果校验 |
| 03 | [shared-reverse](./03-shared-reverse) | xcore shared memory + barrier | mxcc/C500 + 功能模型同步路径 |
| 04 | [atomic-reduction](./04-atomic-reduction) | xcore global atomic 归约 | mxcc/C500 + 功能模型原子语义 |
| 05 | [softmax-reduction](./05-softmax-reduction) | 多阶段归约 | 多次 barrier + 数值计算、默认 `mt` |
| 06 | [mma-gemm](./06-mma-gemm) | MFMA 探针 | gfx90a/mfma 能力检测、默认 `mt` |
| 07 | [vecadd-cycle-splitting](./07-vecadd-cycle-splitting) | 写法对比 | 保留 `st/mt/cycle` 对比 |
| 08 | [conditional-multibarrier](./08-conditional-multibarrier) | 条件分支 + 多次 barrier | 合法 barrier 与条件分支共存、默认 `mt` |
| 09 | [dynamic-shared-sum](./09-dynamic-shared-sum) | 动态 shared memory | `extern __shared__` 路径、默认 `mt` |
| 10 | [block-reduce-sum](./10-block-reduce-sum) | 多 block 归约 | 独立 block reduction、默认 `mt` |
| 11 | [perfetto-waitcnt-slots](./11-perfetto-waitcnt-slots) | Perfetto 调试 | 保留 `st/mt/cycle` 可视化 |
| 12 | [schedule-strategy-comparison](./12-schedule-strategy-comparison) | 调度策略对比 | 保留 `st/mt/cycle` 对比 |
| 13 | [algorithm-comparison](./13-algorithm-comparison) | 算法对比 | 保留 `st/mt/cycle` 对比 |
| 14 | [chip-design-sweep](./14-chip-design-sweep) | 芯片设计扫参 | `cycle` 配置对比、AP 104/128、SMEM 64K/128K/192K |
| 15 | [sm-copy](./15-sm-copy) | shared-memory copy 专项 | 只跑 `cycle` |
| 16 | [occupancy-analysis](./16-occupancy-analysis) | occupancy 分析 (pure C++) | 只跑 `cycle` |
| 17 | [cycle-validation](./17-cycle-validation) | cycle 正确性验证 (6 kernels, pure C++) | 只跑 `cycle` |
| 18 | [anti-patterns](./18-cycle-anti-patterns) | 性能反模式检测 (5 对, pure C++) | 只跑 `cycle` |
| 19 | [operator-optimization](./19-operator-optimization) | 算子优化：全局内存合并 (pure C++) | 只跑 `cycle` |
| 20 | [hardware-arch-exploration](./20-hardware-architecture-exploration) | 硬件架构探索：AP/SMEM/DRAM 扫参 (pure C++) | 只跑 `cycle` |
| 21 | [compiler-optimization](./21-compiler-optimization) | 编译器优化：waitcnt/FMA/loop-unroll (pure C++) | 只跑 `cycle` |
| 22 | [wave32-vs-wave64](./22-wave32-vs-wave64) | Wave32 vs Wave64 occupancy 对比 (pure C++) | wave 大小对编译程序的优化效果评估 |
| 23 | [saxpy](./23-saxpy) | xcore1000 mxcc runtime 追加例子 | 真实 mxcc 编译 + C500 执行校验 |

## xcore1000 mxcc runtime pipeline

`examples/common/run_mxcc_pipeline.sh` 会编译并运行 01-04 与 23 的 mxcc 程序，
再提取 01-04 的 device `.text` 交给功能模型：

```bash
./examples/common/run_mxcc_pipeline.sh
```

需要 `mxcc`、`mxobjdump-open`、`llvm-objcopy`、`llvm-nm`、`MACA_PATH` 和
`CUDA_PATH`。产物写入 `examples/results/mxcc/`（已在 gitignore 中）。

## 阅读顺序

1. **01-05**: 基础功能验证，默认 `mt`
2. **06**: MFMA 能力探针，默认 `mt`，可能标记 `unsupported_yet`
3. **07**: 写法对比分析，保留 `st/mt/cycle`
4. **08-10**: 复杂同步模式，默认 `mt`
5. **11-13**: Trace / 调度 / 算法对比，保留 `st/mt/cycle`
6. **14**: 芯片设计扫参，保留 `cycle`，输出配置对比表
7. **16**: Occupancy 分析，pure C++ 示例
8. **17-18**: Cycle 正确性验证 + 性能反模式检测
9. **19-21**: 算子优化 / 硬件架构探索 / 编译器优化 — GPU model 价值演示
10. **22**: Wave32 vs Wave64 对比 — 架构设计决策依据
11. **23**: saxpy — mxcc/C500 追加 runtime 例子

## 成功标准

运行成功后：
- `stdout.txt` 包含 `... validation ok` 或 `mismatches=0`
- `trace.txt` [SUMMARY] 部分包含 `kernel_status=PASS` 和 `launch_index=`
- `trace.txt` / `trace.jsonl` / `timeline.perfetto.json` 非空

对非对比型 example，上述产物默认只在 `results/mt/` 下生成。
对芯片扫参类 example，重点看 `results/cycle_comparison.txt` 和 `results/stdout.txt`，不要求 trace 产物。

## 故障排查

```bash
# 1. 检查构建
cmake --build --preset dev-fast

# 2. 检查测试
./build-ninja/tests/gpu_model_tests --gtest_filter=*VecAdd*

# 3. 检查单个例子
./examples/01-vecadd-basic/run.sh
cat examples/01-vecadd-basic/results/mt/stdout.txt

# 4. 如需禁用 example 的 hipcc 缓存
GPU_MODEL_USE_HIPCC_CACHE=0 ./examples/01-vecadd-basic/run.sh
```

## Trace 产物

- `timeline.perfetto.json`: Chrome Trace 格式，用于可视化分析
- `trace.jsonl`: JSON Lines 格式，适合程序处理
- `trace.txt`: 纯文本格式，适合快速浏览

Slot 语义：
- `cycle`: `resident_fixed` (真实 resident slot)
- `st/mt`: `logical_unbounded` (逻辑 S* 轨道)
