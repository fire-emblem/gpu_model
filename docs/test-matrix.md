# 测试矩阵

本文档按 MACA/xcore 后端整理当前测试覆盖。仓库为 MACA-only（W7 已删除
GCN/AMD/HIP 源码、测试与示例）；所有命令使用 `dev-fast` preset 的 `build-ninja/`。

## 1. xcore1000 ISA 解码与执行（gtest）

| 测试文件 | 覆盖范围 | 优先级 |
|----------|----------|--------|
| `tests/xcore/decode_coverage_test.cpp` | 全部 572 个 golden opcode 解码、classification/metadata、GVM segment、SHFL 扩展 | P0 |
| `tests/xcore/execution_coverage_test.cpp` | 全部 572 个 golden opcode 均有执行路径 | P0 |
| `tests/xcore/operand_coverage_test.cpp` | streg / mtreg / inline / const / shuffle 操作数变体解码 + 执行 | P0 |
| `tests/xcore/vecadd_test.cpp` | 真实 mxcc vecadd 文本解码与功能执行 | P0 |
| `tests/xcore/example_kernels_test.cpp` | fma-loop / shared-reverse / atomic-reduction 示例执行 | P0 |
| `tests/xcore/generic_execution_test.cpp` | generic 向量 ALU、宽 global store、通用执行路径 | P1 |

```bash
./build-ninja/tests/gpu_model_tests \
  --gtest_filter='DecodeCoverageTest.*:ExecutionCoverageTest.*:OperandCoverageTest.*:VecaddTest.*:ExampleKernelsTest.*:GenericExecutionTest.*'
```

## 2. MACA runtime（loader + MacaRuntime + 模式/cycle/trace）

| 测试文件 | 覆盖范围 | 优先级 |
|----------|----------|--------|
| `tests/xcore/maca_device_image_loader_test.cpp` | `elf64-metaxgpu` loader（`.macahca_kernel` + `.kd`）、mcFuncAttributes 等价接口、launch 校验；vecadd / shared / 2D sm_copy / multi-wave barrier / dynamic shared / block reduce 执行；`functional st == mt`；`cycle == functional`（含 shared + barrier）；cycle 延迟模型；trace/occupancy/stats 快照 | P0 |

```bash
./build-ninja/tests/gpu_model_tests --gtest_filter='MacaDeviceImageLoaderTest.*:MacaRuntimeTest.*'
```

## 3. Arch / occupancy / ISA table / mapper（gtest）

| 测试文件 | 覆盖范围 | 优先级 |
|----------|----------|--------|
| `tests/arch/*` | ArchRegistry、xcore1000 spec/profile、topology 默认值 | P0 |
| `tests/occupancy/occupancy_calculator_test.cpp` | VGPR/SGPR/SMEM/block 占用计算；synthetic wave32 vs wave64 对比 | P0 |
| `tests/isa/isa_table_test.cpp` | xcore golden ISA 表完整性 | P0 |
| `tests/functional/mapper_test.cpp` | block→AP、wave→PEU placement | P1 |

```bash
./build-ninja/tests/gpu_model_tests \
  --gtest_filter='ArchRegistryTest.*:ArchProfileTest.*:GenerationTest.*:GpuArchSpecTest.*:TopologyDefaultsTest.*:OccupancyCalculatorTest.*:ArchConfigTest.*:WaveSizeComparison.*:IsaTableTest.*:MapperTest.*'
```

## 4. Model-backed MACA runtime API（mc_* ABI，ctest）

| 测试 | 覆盖范围 |
|------|----------|
| `tests/maca_api/mc_api_memory_test.cpp` | malloc/free/managed/pinned、H2D/D2H/D2D、memset、stream、device 属性 |
| `maca_api/mc_api_moduleload_test.cpp` | `mcModuleLoad`（`.mcfb`）、`mcModuleGetFunction/LaunchKernel`、`mcFuncGetAttributes`、vectoradd 校验 |
| `maca_api/mc_api_device_test.cpp` | 设备属性/枚举、错误状态、`mcMallocHost`、async memcpy/memset |
| `maca_api/mc_api_fatbin_module_test.cpp` | `mcModuleLoadFatBinary` / `mcModuleLoadData` + 执行 |
| `maca_api/mc_api_implicit_vectoradd_test.cpp` | mxcc `<<<>>>` 隐式启动（`__mcRegisterFatBinary/Function`、`__mcPush/PopCallConfiguration`） |
| `maca_api/mc_api_streams_test.cpp` | 多 stream（同步语义）、`mcDeviceReset` |
| `maca_api/mc_api_graph_test.cpp` | stream capture → `mcGraphInstantiate`/`Launch` |

```bash
ctest --test-dir build-ninja -R mc_api --output-on-failure
```

## 5. 外部矩阵（需要 MACA 工具链）

- `scripts/run_upstream_mc_api_tests.sh`：上游 mcruntime `runtime_api` 矩阵（mxcc + model shim）。
- `scripts/run_mc_api_test_suite.sh`：vendor `MC_API_Test` `runtimeApi` 树。
- CTS smoke（`/tmp/mc_api_test`，逐用例）：当前 **20/26** 通过；剩余为已登记模型缺口
  （private memory、设备端动态并行、hostcall、managed/SVM 指针追踪、`math_func` 的
  remquof 精度与测试自身空指针诊断崩溃）。

## 6. 示例与门禁

```bash
# 模型 st/mt/cycle + 真实 trace（01-04）
./examples/01-vecadd-basic/run.sh
./examples/04-atomic-reduction/run.sh

# C500 runtime 校验（05-10/12/13/15/23）
./examples/05-softmax-reduction/run.sh
./examples/23-saxpy/run.sh

# occupancy（16）
./examples/16-occupancy-analysis/run.sh

# 轻量 / 全量 push gate
./scripts/run_push_gate_light.sh
./scripts/run_push_gate.sh

# trace 关闭一致性
./scripts/run_disable_trace_smoke.sh
```

## 7. 测试统计

| 分类 | 套件数 | 用例数 |
|------|--------|--------|
| xcore ISA + MACA runtime | 8 | 33 |
| arch + occupancy | 8 | 44 |
| ISA table + mapper | 2 | 16 |
| **总计（`gpu_model_tests`）** | **18** | **93** |
| MC API ctest | 7 | 7 |

---

*最后更新: 2026-11-28*
