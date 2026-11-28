# 测试矩阵

本文档按 MACA/xcore 后端整理测试覆盖。仓库已进入 MACA-only 迁移（W0–W7），
gate 只依赖 xcore/MACA 与 model 本体，不需要 ROCm/HIP 工具链；GCN/AMD/HIP 测试
仍保留在树内，统一标记为 **待 W7 删除**，其 gtest 过滤命令暂按现状记录，
不代表已删除。

所有命令默认使用 `dev-fast` preset 的 `build-ninja/`；model 单元测试不需要
`MACA_PATH`，MC API ctest 与 mxcc 示例需要 MACA 工具链（缺失时自动跳过）。

## 1. xcore1000 ISA 解码与执行（gtest）

| 测试文件 | 覆盖范围 | 优先级 |
|----------|----------|--------|
| `tests/xcore/decode_coverage_test.cpp` | 全部 572 个 golden opcode 解码、classification/metadata、GVM segment、SHFL 扩展 | P0 |
| `tests/xcore/execution_coverage_test.cpp` | 全部 572 个 golden opcode 均有执行路径（逐条单指令 probe，无 unsupported） | P0 |
| `tests/xcore/operand_coverage_test.cpp` | 全部指令的 streg / mtreg / inline / const / shuffle 操作数变体解码 + 单指令执行覆盖 | P0 |
| `tests/xcore/vecadd_test.cpp` | 真实 mxcc vecadd 文本解码与功能执行 | P0 |
| `tests/xcore/example_kernels_test.cpp` | fma-loop / shared-reverse / atomic-reduction 示例执行 | P0 |
| `tests/xcore/generic_execution_test.cpp` | generic 向量 ALU、宽 global store、通用执行路径 | P1 |

套件：`DecodeCoverageTest`、`ExecutionCoverageTest`、`OperandCoverageTest`、
`VecaddTest`、`ExampleKernelsTest`、`GenericExecutionTest`（6 suites / 15 cases）。

```bash
./build-ninja/tests/gpu_model_tests \
  --gtest_filter='DecodeCoverageTest.*:ExecutionCoverageTest.*:OperandCoverageTest.*:VecaddTest.*:ExampleKernelsTest.*:GenericExecutionTest.*'
```

## 2. MACA runtime（MacaDeviceImageLoader / MacaRuntime）

| 测试文件 | 覆盖范围 | 优先级 |
|----------|----------|--------|
| `tests/xcore/maca_device_image_loader_test.cpp` | `elf64-metaxgpu` loader（`.macahca_kernel` + `.kd`）、mcFuncAttributes 等价接口、launch 校验，以及 vecadd / shared / 2D sm_copy / multi-wave barrier / dynamic shared / block reduce 的 `MacaRuntime -> ModelRuntime -> ExecEngine` 执行 | P0 |

套件：`MacaDeviceImageLoaderTest`（3 cases）、`MacaRuntimeTest`（12 cases），
覆盖 mcModuleGetFunction / mcFuncGetAttributes、kernarg 布局与隐藏参数、静态/动态
shared memory、`max_block_size` 校验、1D/2D/3D launch、多 wave barrier rendezvous
以及 xmsk/cmsk/smsk 寄存器别名。

```bash
# loader + runtime gtest
./build-ninja/tests/gpu_model_tests \
  --gtest_filter='MacaDeviceImageLoaderTest.*:MacaRuntimeTest.*'

# mxcc 编译 + C500 runtime + 提取 device .text + 功能模型执行
./examples/common/run_mxcc_pipeline.sh

# examples 01-04：mxcc 编译，st/mt/cycle 三模式执行（需 MACA_PATH/CUDA_PATH）
./examples/01-vecadd-basic/run.sh
./examples/02-fma-loop/run.sh
./examples/03-shared-reverse/run.sh
./examples/04-atomic-reduction/run.sh
```

> `run_mxcc_pipeline.sh` 与 examples 01-04 需要 `MACA_PATH`、`CUDA_PATH`、`mxcc`、
> `mxobjdump-open`；工具缺失时 push gate 会打印 skip 而不是失败。

## 3. Model-backed MC API ctest（mc_* ABI）

| 测试 | 覆盖范围 | 优先级 |
|------|----------|--------|
| `tests/maca_api/mc_api_memory_test.cpp` | mcMalloc/Free/MallocManaged/MallocHost、H2D/D2H/D2D memcpy、memset、stream 生命周期、设备属性 | P0 |
| `tests/maca_api/mc_api_moduleload_test.cpp` | mcModuleLoad（`.mcfb` offload bundle）、mcModuleGetFunction、mcModuleLaunchKernel（MC_LAUNCH_PARAM_BUFFER）、mcFuncGetAttributes、vectoradd 结果校验 | P0 |
| `tests/maca_api/mc_api_device_test.cpp` | 设备枚举/属性（warp、block/grid 维度、shared、regs、clock、L2、managed 等）、`mcDeviceGetName`、`mcGetLastError` 错误状态、`mcMallocHost`、`mcMemcpyAsync`、`mcMemsetAsync`、stream | P0 |
| `tests/maca_api/mc_api_fatbin_module_test.cpp` | `mcModuleLoadFatBinary` / `mcModuleLoadData`（内存中的 `.mcfb` bundle）+ 函数解析/launch + vectoradd 结果校验 | P0 |
| `tests/maca_api/mc_api_implicit_vectoradd_test.cpp` | mxcc `<<<>>>` 隐式启动（`__mcRegisterFatBinary/Function`、`__mcPush/PopCallConfiguration`、`mcLaunchKernel`）+ vectoradd 结果校验 | P0 |
| `tests/maca_api/mc_api_streams_test.cpp` | 多 stream（同步语义）、空 kernel 隐式启动、`mcDeviceReset`；精简自 stream/mcMultiStreams.cpp | P1 |
| `tests/maca_api/mc_api_graph_test.cpp` | stream capture（HtoD + kernel + DtoH）→ `mcGraphInstantiate`/`mcGraphLaunch` + 结果校验 | P0 |

前 4 个测试直接链接 `gpu_model_mc_runtime`；后 3 个由 mxcc 编译，ctest 通过
`LD_PRELOAD` 预载 model shim（`libmccompiler.so` 也导出编译器 runtime 钩子）。
这些 ctest 仅在 configure 时找到 `mcr/mc_runtime_api.h` 后才注册。

```bash
ctest --test-dir build-ninja -R mc_api --output-on-failure
```

## 4. 外部 CTS / MC_API_Test 矩阵

两项外部矩阵都用 mxcc 编译上游源码，并以 `libgpu_model_mc_runtime.so` 预载执行；
不纳入日常 push gate，按需运行。

### 4.1 上游 mcruntime runtime_api 全量

`scripts/run_upstream_mc_api_tests.sh` 编译并执行默认位于
`/data/cjxu/mcruntime/tests/runtime_api` 的全部 49 个测试。

**当前基线：28 PASS / 16 UNSUPPORTED / 5 BUILD_FAIL（上游源码问题）/ 0 regression。**

- PASS：device/device_memory、moduleload、vectoradd（普通与 async）、streams、memory 的
  malloc/memcpy/memset/2D/3D/param2D/host-register/pointer-attributes，以及 graph 的
  vectorAdd/manual/capture/HtoDAsync 4 个用例
- UNSUPPORTED：conditional graph、device-global 重定位（`testGetSymbolAddress`、
  `mcMemcpyToFromSymbolAsync`）、managed memory 主机侧解引用、设备侧 malloc/private memory
  （`test_device_memory`）、3D host memset（UVA 假设）、双设备 DtoD、`mcMemMapIova`、
  `testMemsetKernel` 的循环形态、IPC、mcrtc JIT
- BUILD_FAIL：`testIpcMemHandle`、`testMalloc`、`testManaged`、`rtc/link/link_demo`、
  `stream_parallel`（上游源码自身编译错误）

```bash
MACA_PATH=... ./scripts/run_upstream_mc_api_tests.sh [/path/to/tests/runtime_api]
```

### 4.2 厂商 MC_API_Test（runtimeApi）

`scripts/run_mc_api_test_suite.sh` 编译并执行默认位于
`/data/cjxu/MC_API_Test/runtime_api/src/runtimeApi` 的 12 个目录（145 个源文件，
127 个可执行），以 `scripts/mc_api_test_expected_pass.txt` 作为回归门槛。

**当前基线：57 PASS / 70 FAIL（其中 11 timeout）/ 12 BUILD_FAIL（上游源码自身编译错误）/ 0 regression。**

- PASS 覆盖：device 查询/属性/版本、memory 的 malloc/memcpy/memset/2D/3D/pointer/数组、
  module 的 unload/load-unload stress/func attribute、stream（callback、优先级、多流）、
  event record、error、p2p 查询等。
- FAIL 类别（模型限制或测试需要参数）：
  - 异步/时序语义：依赖 kernel 与 async copy 并发、事件计时或超大循环的用例（同步功能模型下会超时/断言）。
  - cooperative groups 的 `grid.sync()` / 多 grid（跨 block 同步未建模）。
  - managed memory / `__managed__` 变量的主机侧直接访问。
  - 多线程并发调用 runtime（shim 状态未加锁）。
  - IPC、多设备 P2P、数组/纹理的完整语义。
  - 少数测试需要 CLI 参数，无参数时打印 `Invalid Test Case`。

```bash
MACA_PATH=... ./scripts/run_mc_api_test_suite.sh [/path/to/MC_API_Test]
```

## 5. Trace / Occupancy / 架构覆盖

| 测试文件 | 套件 | 覆盖范围 | 优先级 |
|----------|------|----------|--------|
| `tests/runtime/trace_*_test.cpp`（8 个文件） | `TraceEventTest`、`TraceRecorderTest`、`TraceSinkTest`、`TraceFlowTest`、`TraceFunctionalTest`、`TraceEncodedTest`、`TracePerfettoTest`、`TraceWaveStatsTest` | trace 事件模型、recorder、sink、flow、Perfetto、wave 统计 | P1（GCN legacy，待 W7 port-or-delete） |
| `tests/runtime/cycle_timeline_test.cpp` | `CycleTimelineTest` | cycle timeline 渲染与 Perfetto 输出 | P1（GCN legacy，待 W7 port-or-delete） |
| `tests/occupancy/occupancy_calculator_test.cpp` | `OccupancyCalculatorTest`、`ArchConfigTest`、`WaveSizeComparison` | occupancy 计算、VGPR/SMEM/block sweep、xcore1000 JSON 加载、基于 xcore1000 合成 spec 的 wave32/wave64 对比 | P0 |
| `tests/arch/*_test.cpp` | `ArchProfileTest`、`GenerationTest`、`ArchRegistryTest`、`GpuArchSpecTest`、`IssueConfigTest`、`TopologyDefaultsTest` | arch spec / registry / topology / issue config | P1 |

Trace/timeline 共 9 suites / 131 cases；occupancy/arch 共 9 suites / 46 cases。

> Trace/timeline 套件（以及 6.3 节的 `ExecutionStatsTest`、
> `ExecutedFlowProgramCycleStatsTest` 等 stats 套件）目前由 GCN `InstructionBuilder` /
> 指令对象 / `llvm-mc` 夹具驱动，仍属 GCN legacy 路径：计划在 W7 前移植到 xcore
> 事件模型，或随 GCN 代码一并删除；它们不构成 MACA 覆盖。

occupancy 在 launch 时计算，输出到 `trace.txt` 的 `[OCCUPANCY]` 段和
`trace.jsonl` 的 `kernel_snapshot`。

```bash
./build-ninja/tests/gpu_model_tests \
  --gtest_filter='TraceEventTest.*:TraceRecorderTest.*:TraceSinkTest.*:TraceFlowTest.*:TracePerfettoTest.*:TraceWaveStatsTest.*:CycleTimelineTest.*'
./build-ninja/tests/gpu_model_tests \
  --gtest_filter='OccupancyCalculatorTest.*:ArchConfigTest.*:WaveSizeComparison.*:ArchRegistryTest.*:GpuArchSpecTest.*'
```

## 6. GCN/HIP 旧路径测试（待 W7 删除）

以下套件仍随当前树编译执行，保留过滤命令供参考；GCN/AMD/HIP 代码与这些测试将在
W7 一并删除，之后由第 1–5 节的 xcore/MACA 覆盖替代。

### 6.1 HIP runtime 与 LD_PRELOAD（待 W7 删除）

| 测试文件 | 套件 |
|----------|------|
| `tests/runtime/hip_ld_preload_test.cpp` | `HipLdPreloadTest` |
| `tests/runtime/hip_runtime_test.cpp` | `HipRuntimeTest`、`ModelRuntimeCoreTest` |
| `tests/runtime/hip_cts_test.cpp` | `HipCtsLdPreloadTest`、`HipCtsModelRuntimeTest`、`ModelRuntimeCtsTest` |
| `tests/runtime/hip_feature_cts_test.cpp` | `HipFeatureLdPreloadTest`、`HipFeatureModelRuntimeTest`、`ModelRuntimeFeatureCtsTest` |
| `tests/runtime/hip_cycle_validation_test.cpp` | `HipCycleValidationTest` |
| `tests/runtime/hipcc_parallel_execution_test.cpp` | `HipccParallelExecutionTest` |

```bash
./build-ninja/tests/gpu_model_tests \
  --gtest_filter='HipLdPreloadTest.*:HipRuntimeTest.*:ModelRuntimeCoreTest.*:HipCtsLdPreloadTest.*:HipCtsModelRuntimeTest.*:ModelRuntimeCtsTest.*:HipFeatureLdPreloadTest.*:HipFeatureModelRuntimeTest.*:ModelRuntimeFeatureCtsTest.*:HipCycleValidationTest.*:HipccParallelExecutionTest.*'
```

**原因**：HIP C ABI / LD_PRELOAD 互操作已被 MACA `mc_*` runtime 取代；`ModelRuntime`
与 `ExecEngine` 本体保留，由第 2 节 `MacaRuntimeTest` 覆盖。

### 6.2 GCN 编码解码 / ISA / loader（待 W7 删除）

| 测试文件 | 套件 |
|----------|------|
| `tests/instruction/*_test.cpp`、`tests/instruction/internal/*_test.cpp` | `InstructionDecoderTest`、`GcnInstFormatTest`、`EncodedInstructionBindingTest`、`EncodedInstructionDescriptorTest`、`InstructionArrayParserTest`、`InstructionFormatterTest`、`InstructionNamingTest`、`InstructionObjectExecuteTest`、`GcnInstDbLookupTest`、`GeneratedGcnFullOpcodeTableTest`、`GeneratedGcnInstDbTest`、`TensorOpUtilsTest` |
| `tests/isa/opcode_descriptor_test.cpp` | `OpcodeDescriptorTest` |
| `tests/loader/*_test.cpp` | `AmdgpuCodeObjectDecoderTest`、`AmdgpuObjLoaderTest`、`ArtifactParserTest`、`AsmModuleIntegrationTest`、`AsmParserTest`、`DeviceImageLoaderTest`、`DeviceSegmentImageTest`、`ExecutableImageIOTest`、`GcnTextParserTest`、`ProgramBundleIOTest`、`ProgramObjectLaunchTest`、`LoaderAsmFixtureTest` |

```bash
./build-ninja/tests/gpu_model_tests \
  --gtest_filter='InstructionDecoderTest.*:GcnInstFormatTest.*:EncodedInstructionBindingTest.*:EncodedInstructionDescriptorTest.*:GcnInstDbLookupTest.*:GeneratedGcnFullOpcodeTableTest.*:GeneratedGcnInstDbTest.*:OpcodeDescriptorTest.*:AmdgpuCodeObjectDecoderTest.*:AmdgpuObjLoaderTest.*:GcnTextParserTest.*:DeviceImageLoaderTest.*'
```

**原因**：GCN opcode 表、AMDGPU 对象/汇编 loader 由 xcore native decoder 与
`MacaDeviceImageLoader` 取代；GCN 表生成脚本与 checked-in 表随 GCN 代码在 W7 删除。

**例外**：`tests/isa/isa_table_test.cpp`（`IsaTableTest`）验证 xcore1000 golden ISA 表
（字段表、opcode 区间、classification、metadata），属 xcore 覆盖，保留在树内，
不在上述删除清单内；`tests/isa/` 下只有 `opcode_descriptor_test.cpp` 属于 GCN 删除范围。

### 6.3 Cycle / Functional（InstructionBuilder，GCN 语义）（待 W7 删除）

| 测试目录 | 套件 |
|----------|------|
| `tests/cycle/*_test.cpp` | `CycleSmokeTest`、`AsyncMemoryCycleTest`、`CacheCycleTest`、`ConstantMemoryCycleTest`、`SharedBankConflictCycleTest`、`SharedBarrierCycleTest`、`CycleApResidentBlocksTest`、`WaitcntBarrierSwitchFocusedTest`、`DivRemCycleTest`、`FmaLoopCycleTest`、`AdvancedSyntaxCycleTest` 等 |
| `tests/functional/*_test.cpp`（`mapper_test.cpp` 除外） | `DivRemFunctionalTest`、`FmaLoopFunctionalTest`、`SharedBarrierFunctionalTest`、`SharedSyncFunctionalTest`、`WaitcntFunctionalTest`、`FunctionalVecAddTest` 等 |
| `tests/execution/*_test.cpp` | `EncodedSemanticHandlerRegistryTest`、`EncodedSemanticExecuteTest`、`SemanticHandlerTest`、`ExecutionMemoryOpsTest`、`SyncOpsTest`、`BarrierResourcePoolTest` 等 |
| `tests/validation/cycle_validation_test.cpp` | `CycleValidatorTest`、`CycleValidatorIntegrationTest` |
| `tests/runtime/*stats*_test.cpp` | `ExecutionStatsTest`、`ExecutedFlowProgramCycleStatsTest`、`ProgramCycleStatsTest` |

```bash
# Cycle
./build-ninja/tests/gpu_model_tests \
  --gtest_filter='CycleSmokeTest.*:AsyncMemoryCycleTest.*:SharedBarrierCycleTest.*:CycleApResidentBlocksTest.*:WaitcntBarrierSwitchFocusedTest.*'
# Functional
./build-ninja/tests/gpu_model_tests \
  --gtest_filter='DivRemFunctionalTest.*:FmaLoopFunctionalTest.*:SharedBarrierFunctionalTest.*:SharedSyncFunctionalTest.*'
# Handler
./build-ninja/tests/gpu_model_tests \
  --gtest_filter='EncodedSemanticHandlerRegistryTest.*:EncodedSemanticExecuteTest.*:SemanticHandlerTest.*'
```

**原因**：这些 cycle/functional 套件通过 GCN `InstructionBuilder`/指令对象驱动；
MACA cycle 引擎是独立缺口（W3），xcore functional 覆盖见第 1–2 节。

## 7. 快速验证命令

### 轻量 gate（推荐日常使用）

```bash
./scripts/run_push_gate_light.sh
```

单次 `dev-fast`（Ninja）构建后执行：xcore/MACA smoke 过滤
（`DecodeCoverageTest` / `ExecutionCoverageTest` / `OperandCoverageTest` /
`VecaddTest` / `ExampleKernelsTest` / `GenericExecutionTest` /
`MacaDeviceImageLoaderTest` / `MacaRuntimeTest`，当前 8 suites / 30 cases）+
`ctest -R mc_api`。不需要 ROCm；MACA 头文件缺失时 mc_api ctest 打印 skip。

### 完整 gate

```bash
./scripts/run_push_gate.sh
```

执行全量 `gpu_model_tests`（当前 147 suites / 989 cases）+ `ctest -R mc_api`；
当 `MACA_PATH`/`CUDA_PATH`/`mxcc`/`mxobjdump-open` 可用时再运行 MACA examples
01-04（st/mt/cycle），否则打印 skip。环境变量：
`GPU_MODEL_GATE_BUILD_DIR`、`GPU_MODEL_GATE_LOG_DIR`、
`GPU_MODEL_GATE_LIGHT_GTEST_FILTER`、`GPU_MODEL_GATE_FULL_GTEST_FILTER`、
`GPU_MODEL_GATE_RUN_EXAMPLES`。

### 其他常用过滤

```bash
# 全量（含 full profile 扩展矩阵）
GPU_MODEL_TEST_PROFILE=full ./build-ninja/tests/gpu_model_tests

# Functional 完整验证
./build-ninja/tests/gpu_model_tests \
  --gtest_filter='FunctionalExecEngineWaitcntTest.*:WaitcntFunctionalTest.*:FunctionalWaitcntTest.*'
```

## 8. 测试统计

2026-11-28 在 `build-ninja` 上执行 `--gtest_list_tests` 的结果：

| 分类 | 套件数 | 用例数 | 状态 |
|------|--------|--------|------|
| xcore1000 ISA + MACA runtime（gtest） | 8 | 30 | 保留 |
| Model-backed MC API（ctest） | — | 7 | 保留 |
| Trace / timeline | 9 | 131 | 保留（GCN legacy，待 port-or-delete） |
| Occupancy / arch | 9 | 46 | 保留 |
| GCN/HIP legacy 及其余通用模型套件 | 其余 | 其余 | 部分待 W7 删除 |
| **gpu_model_tests 总计** | **147** | **989** | |

W0 基线（`docs/maca-parity.md`）：全量 `gpu_model_tests` 980 通过 / 0 失败 / 8 skip；
`ctest -R mc_api` 7/7；xcore/MACA gtest 过滤全通过。
`CycleValidatorIntegrationTest.ValidatesAcrossMultipleLaunches` 在全量运行下偶发失败、
单独运行稳定通过，属既有 flaky，与 MACA 改动无关。

---

*最后更新: 2026-11-28*
