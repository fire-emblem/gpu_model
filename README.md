# gpu_model

`gpu_model` 是一个面向 MetaX MACA xcore1000（C500 / MAP500）GPU kernel 的轻量级 C++ 功能模型与 naive cycle 模型。

A lightweight C++ functional and naive cycle model for MetaX MACA (xcore1000 / C500) GPU kernels.

## Quick Start

```bash
# Build (recommended: Ninja preset)
cmake --preset dev-fast
cmake --build --preset dev-fast

# Run tests
./build-ninja/tests/gpu_model_tests

# Run an example (st/mt/cycle model execution)
./examples/01-vecadd-basic/run.sh

# Run the pure C++ occupancy demo
./build-ninja/occupancy_analysis_demo --arch xcore1000
```

### 环境要求

- CMake >= 3.22
- C++20 编译器 (GCC / Clang)
- Ninja (推荐) 或 Make
- 模型与单元测试不需要 GPU、驱动或 MACA 工具链
- examples 01-10/12/13/15/23 与 mc_api 的 mxcc 测试需要 MACA 工具链：`MACA_PATH`、`CUDA_PATH`、`mxcc`、`mxobjdump-open`

## 项目定位

当前项目重点不是硬件级精准复刻，而是给 MACA 算子库优化、编译器 codegen 比较、硬件参数变更评估和 kernel 行为验证提供一个可执行、可追踪、可扩展的分析平台。仓库为 MACA-only：旧后端（runtime、loader、ISA、测试、示例与架构配置）已在 W7 删除。

## 核心能力

- **三种执行模式**: `st` (单线程功能执行)、`mt` (多线程功能执行)、`cycle` (tick-driven naive cycle 模型)
- **MACA 设备镜像执行**: 解析 `elf64-metaxgpu`（`.text` / `.note` / `.kd`）与 `.mcfb` bundle，经 `MacaRuntime -> ModelRuntime -> ExecEngine` 在模型中执行
- **xcore1000 ISA**: 572 条 golden 指令的原生解码与执行覆盖（`DecodeCoverageTest` / `ExecutionCoverageTest` / `OperandCoverageTest`）
- **MC API shim**: `mc_*` 子集、`<<<>>>` 隐式启动、graph/stream capture，均可同步运行在模型上
- **性能分析**: occupancy 计算、block/wave placement、cycle timing、指令/访存/barrier/wave 统计
- **Trace 可视化**: 输出 `trace.txt` / `trace.jsonl` / `timeline.perfetto.json`，支持 Perfetto / Chrome Trace Viewer

## 架构概览

```
mc_* MC API (gpu_model_mc_runtime, optional)
  -> MacaRuntime
  -> ModelRuntime
  -> ExecEngine
  -> XcoreFunctionalExecEngine -> xcore::Machine (functional st/mt or cycle)
```

| 层级 | 核心组件 |
|------|----------|
| runtime | MC API, MacaRuntime, ModelRuntime, ExecEngine |
| program | MacaKernel, MacaDeviceImageLoader |
| instruction | xcore ISA 表、原生二进制解码 |
| execution | XcoreFunctionalExecEngine, xcore::Machine (st/mt/cycle) |
| arch | GpuArchSpec, ArchRegistry, OccupancyCalculator, Mapper |
| trace | TraceSink / Recorder, trace.txt/jsonl, Perfetto timeline |

详细架构见 [CLAUDE.md](CLAUDE.md) 和 [docs/runtime-layering.md](docs/runtime-layering.md)。

## Examples

详见 [examples/README.md](examples/README.md)。examples 01-10、12、13、15、23 是 mxcc/C500 程序，16 是 pure C++ occupancy 示例；11、14、17-22 已随旧后端删除。

| 编号 | 例子 | 验证重点 |
|------|------|----------|
| 01 | vecadd-basic | mxcc 编译 + C500 执行 + 模型 st/mt/cycle |
| 02 | fma-loop | 循环 + 浮点累积 |
| 03 | shared-reverse | shared memory + barrier |
| 04 | atomic-reduction | global atomic 归约 |
| 05 | softmax-reduction | 多阶段归约 |
| 06 | mma-gemm | MMA 能力探针 |
| 07 | vecadd-cycle-splitting | 写法对比 |
| 08 | conditional-multibarrier | 条件分支 + 多次 barrier |
| 09 | dynamic-shared-sum | 动态 shared memory |
| 10 | block-reduce-sum | 多 block 归约 |
| 12 | schedule-strategy-comparison | 调度策略对比 |
| 13 | algorithm-comparison | 算法对比 |
| 15 | sm-copy | shared-memory copy 专项 |
| 16 | occupancy-analysis | occupancy 分析 (pure C++) |
| 23 | saxpy | mxcc/C500 runtime 追加例子 |

## Scripts

| 脚本 | 用途 |
|------|------|
| `./scripts/run_push_gate_light.sh` | 轻量门禁：xcore/MACA smoke + mc_api ctest (推荐日常使用) |
| `./scripts/run_push_gate.sh` | 全量门禁：全部 gtest + mc_api ctest + MACA examples 01-04 |
| `./scripts/run_disable_trace_smoke.sh` | 关闭 trace 后结果一致性检查 |
| `./scripts/run_upstream_mc_api_tests.sh` | 上游 mcruntime runtime_api 矩阵 |
| `./scripts/run_mc_api_test_suite.sh` | 厂商 MC_API_Test runtimeApi 矩阵 |
| `./scripts/install_quality_tools.sh` | 安装质量检查工具 |
| `./scripts/run_quality_checks.sh` | 手动一键质量扫描入口，不纳入默认 push gate |
| `./scripts/install_git_hooks.sh` | 安装 git hooks (pre-push 跑轻量门禁) |
| `./scripts/setup_env.sh` | 加入 repo-local ccache/mold 并提示 MACA_PATH |

详见 [scripts/README.md](scripts/README.md)。

## 文档导航

- **现行规范**: [docs/README.md](docs/README.md) → [docs/runtime-layering.md](docs/runtime-layering.md) → [docs/test-matrix.md](docs/test-matrix.md)
- **xcore1000 架构与 ISA**: [docs/architecture/xcore1000/README.md](docs/architecture/xcore1000/README.md)
- **工程参考**: [CLAUDE.md](CLAUDE.md) / [AGENTS.md](AGENTS.md)

## 当前限制

- 仅支持 xcore1000（C500 / MAP500）；xcore1500/1600/2500 只有预留接口
- cycle 模型为 naive 近似：block 串行、wave round-robin 发射，用于相对比较而非硬件精确仿真
- `trace.txt` / `timeline.perfetto.json` 中的 `cycle` 为模型时间，非物理时间
- MC API 覆盖为子集：managed/SVM、cooperative groups、多设备 P2P、IPC、设备侧动态并行等仍未完整建模
- 设备侧 private memory / malloc 与部分异步并发语义仍未建模

## 近期路线

1. 补齐 xcore1000 ISA 执行语义与覆盖率
2. 扩展 MC API 子集并对齐 vendor CTS / MC_API_Test 余留用例
3. 完善 cycle timing、occupancy 与执行统计模型
4. 收敛 kernel metadata / module-load / launch 接口
5. 持续同步 trace 与文档
