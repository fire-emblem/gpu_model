# Building and Testing gpu_model

MACA/xcore-only 仓库的标准构建/测试流程。

## Prerequisites

```bash
# 可选：把仓库本地 ccache/mold 加入 PATH，并检查 MACA_PATH
source scripts/setup_env.sh
```

模型与单元测试不需要 ROCm/MACA 工具链；只有 mxcc 示例与 `gpu_model_mc_runtime`
（需 `<MACA_PATH>/include/mcr/mc_runtime_api.h`）需要 MACA 工具链。

## Build Commands

```bash
cmake --preset dev-fast
cmake --build --preset dev-fast
```

- Library: `libgpu_model.so`（`build-ninja/`）
- Tests: `build-ninja/tests/gpu_model_tests`
- Demos: `occupancy_analysis_demo`、`gpu_model_examples_demo`
- MC API shim: `libgpu_model_mc_runtime.so`（找到 MACA 头文件时）

## Test Commands

```bash
# 全量单元测试（93 cases / 18 suites）
./build-ninja/tests/gpu_model_tests

# xcore ISA + MACA runtime
./build-ninja/tests/gpu_model_tests \
  --gtest_filter='DecodeCoverageTest.*:ExecutionCoverageTest.*:OperandCoverageTest.*:VecaddTest.*:ExampleKernelsTest.*:GenericExecutionTest.*:MacaDeviceImageLoaderTest.*:MacaRuntimeTest.*'

# MC API ctest
ctest --test-dir build-ninja -R mc_api --output-on-failure

# 单个测试
./build-ninja/tests/gpu_model_tests --gtest_filter=MacaRuntimeTest.*
```

测试二进制默认 functional `mt`、trace off、loguru off；需要 trace 的测试自行
设置 `GPU_MODEL_DISABLE_TRACE=0`。

## Push Gates

```bash
./scripts/run_push_gate_light.sh   # 构建 + xcore/MACA smoke + mc_api
./scripts/run_push_gate.sh         # 全量单测 + mc_api + examples 01-04
./scripts/run_disable_trace_smoke.sh
```

## Examples

```bash
./examples/01-vecadd-basic/run.sh   # 模型 st/mt/cycle
./examples/05-softmax-reduction/run.sh  # C500 runtime
./examples/16-occupancy-analysis/run.sh # pure C++ occupancy
./examples/common/run_mxcc_pipeline.sh  # 01-04 + 23 端到端
```

## Environment Variables

| Variable | Purpose |
|----------|---------|
| `GPU_MODEL_DISABLE_TRACE=1` | 关闭 trace 输出 |
| `GPU_MODEL_TRACE_DIR=...` | trace 输出目录 |
| `GPU_MODEL_EXECUTION_MODE=functional\|cycle` | 选择执行引擎 |
| `GPU_MODEL_FUNCTIONAL_MODE=st\|mt` | functional 执行策略 |
| `GPU_MODEL_FUNCTIONAL_WORKERS=N` | mt worker 数 |
| `GPU_MODEL_BUILD_DIR=...` | 覆盖构建目录 |
| `MACA_PATH` / `CUDA_PATH` | mxcc 示例与 MC API shim 所需 |

## Troubleshooting

- 构建失败先确认 `cmake --preset dev-fast` 成功；库目标带 `-Werror`。
- MC API ctest 未注册：configure 时未找到 `<MACA_PATH>/include/mcr/mc_runtime_api.h`。
- 指令执行报 unsupported：在 `src/xcore/xcore_machine.cpp` 补语义，并保持
  `DecodeCoverageTest` / `ExecutionCoverageTest` / `OperandCoverageTest` 通过。
