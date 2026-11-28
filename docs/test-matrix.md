# 测试矩阵

本文档按 runtime / memory / ISA / semantic 分类整理现有测试，建立轻量级但完备的测试覆盖视图。

## 1. Runtime 测试

| 测试文件 | 覆盖范围 | 优先级 |
|----------|----------|--------|
| `runtime/hip_ld_preload_test.cpp` | HIP C ABI 入口、LD_PRELOAD | P0 |
| `runtime/hip_cts_test.cpp` | HIP 兼容性测试套件 | P0 |
| `runtime/hip_feature_cts_test.cpp` | HIP 特性测试 | P0 |
| `runtime/exec_engine.cpp` | ExecEngine 入口 | P0 |
| `runtime/execution_stats_test.cpp` | 执行统计 | P1 |
| `runtime/device_memory_manager_test.cpp` | 设备内存管理 | P1 |
| `runtime/trace_test.cpp` | Trace 事件模型 | P0 |
| `runtime/cycle_timeline_test.cpp` | Cycle timeline 渲染 | P0 |
| `runtime/executed_flow_program_cycle_stats_test.cpp` | ProgramCycleStats | P0 |

**运行命令：**
```bash
./build-ninja/tests/gpu_model_tests --gtest_filter='HipLdPreloadTest.*:HipRuntimeTest.*:ExecEngineTest.*'
```

## 2. Memory 测试

| 测试文件 | 覆盖范围 | 优先级 |
|----------|----------|--------|
| `execution/memory_ops_test.cpp` | 内存操作语义 | P0 |
| `cycle/async_memory_cycle_test.cpp` | 异步内存 flow | P0 |
| `cycle/cache_cycle_test.cpp` | 缓存模型 | P1 |
| `cycle/constant_memory_cycle_test.cpp` | 常量内存 | P1 |
| `cycle/shared_bank_cycle_test.cpp` | 共享存储 bank 冲突 | P1 |

**运行命令：**
```bash
./build-ninja/tests/gpu_model_tests --gtest_filter='AsyncMemoryCycleTest.*:CacheCycleTest.*:MemoryOpsTest.*'
```

## 3. ISA 测试

| 测试文件 | 覆盖范围 | 优先级 |
|----------|----------|--------|
| `isa/opcode_descriptor_test.cpp` | Opcode 描述符 | P0 |
| `instruction/instruction_decoder_test.cpp` | 指令解码 | P0 |
| `instruction/encoded_gcn_inst_format_test.cpp` | GCN 编码格式 | P0 |
| `instruction/encoded_instruction_binding_test.cpp` | 指令绑定 | P0 |
| `loader/amdgpu_code_object_decoder_test.cpp` | 代码对象解码 | P1 |
| `loader/amdgpu_obj_loader_test.cpp` | AMDGPU 对象加载 | P1 |

**运行命令：**
```bash
./build-ninja/tests/gpu_model_tests --gtest_filter='InstructionDecoderTest.*:EncodedGcnInstFormatTest.*:OpcodeDescriptorTest.*'
```

## 4. Semantic 测试

### 4.1 Functional 语义

| 测试文件 | 覆盖范围 | 优先级 |
|----------|----------|--------|
| `functional/divrem_functional_test.cpp` | 整数除法/取模 | P0 |
| `functional/fma_loop_functional_test.cpp` | FMA 循环 | P0 |
| `functional/constant_memory_functional_test.cpp` | 常量内存访问 | P1 |
| `functional/builtin_scalarbit_functional_test.cpp` | 内置标量位操作 | P1 |

### 4.2 Cycle 语义

| 测试文件 | 覆盖范围 | 优先级 |
|----------|----------|--------|
| `cycle/cycle_smoke_test.cpp` | Cycle 模型基础 | P0 |
| `cycle/shared_barrier_cycle_test.cpp` | Barrier 同步 | P0 |
| `cycle/waitcnt_barrier_switch_focused_test.cpp` | Waitcnt/Barrier 切换 | P0 |
| `cycle/cycle_ap_resident_blocks_test.cpp` | AP resident block 管理 | P0 |

### 4.3 Handler 语义

| 测试文件 | 覆盖范围 | 优先级 |
|----------|----------|--------|
| `execution/encoded_semantic_handler_registry_test.cpp` | Handler 注册 | P0 |
| `execution/encoded_semantic_execute_test.cpp` | Handler 执行 | P0 |

### 4.4 xcore1000 原生命令解码与执行

| 测试文件 | 覆盖范围 | 优先级 |
|----------|----------|--------|
| `xcore/decode_coverage_test.cpp` | 全部 572 个 golden opcode 解码、classification/metadata、GVM segment、SHFL 扩展 | P0 |
| `xcore/execution_coverage_test.cpp` | 全部 572 个 golden opcode 均有执行路径（逐条单指令 probe，无 unsupported） | P0 |
| `xcore/operand_coverage_test.cpp` | 全部指令的 streg / mtreg / inline / const / shuffle 操作数变体解码 + 单指令执行覆盖 | P0 |
| `xcore/vecadd_test.cpp` | 真实 mxcc vecadd 文本解码与功能执行 | P0 |
| `xcore/example_kernels_test.cpp` | fma-loop / shared-reverse / atomic-reduction 示例执行 | P0 |
| `xcore/generic_execution_test.cpp` | generic 向量 ALU、宽 global store、通用执行路径 | P1 |
| `xcore/maca_device_image_loader_test.cpp` | elf64-metaxgpu loader（`.macahca_kernel` + `.kd`）、mcFuncAttributes 等价接口、launch 校验，以及 vecadd / shared / 2D sm_copy / multi-wave barrier / dynamic shared / block reduce 的 MacaRuntime -> ModelRuntime -> ExecEngine 执行 | P0 |

```bash
./build-ninja/tests/gpu_model_tests --gtest_filter='DecodeCoverageTest.*:ExecutionCoverageTest.*:OperandCoverageTest.*:VecaddTest.*:ExampleKernelsTest.*:GenericExecutionTest.*:MacaDeviceImageLoaderTest.*:MacaRuntimeTest.*'

# mxcc 编译 + C500 runtime + 提取 device .text + 功能模型执行
./examples/common/run_mxcc_pipeline.sh
```

### 4.5 Model-backed MACA runtime API（mc_* ABI）

| 测试 | 覆盖范围 | 优先级 |
|------|----------|--------|
| `maca_api/mc_api_memory_test.cpp` | mcMalloc/Free/MallocManaged/MallocHost、H2D/D2H/D2D memcpy、memset、stream 生命周期、设备属性 | P0 |
| `maca_api/mc_api_moduleload_test.cpp` | mcModuleLoad（`.mcfb` offload bundle）、mcModuleGetFunction、mcModuleLaunchKernel（MC_LAUNCH_PARAM_BUFFER）、mcFuncGetAttributes、vectoradd 结果校验 | P0 |
| `maca_api/mc_api_implicit_vectoradd_test.cpp` | mxcc `<<<>>>` 隐式启动（`__mcRegisterFatBinary/Function`、`__mcPush/PopCallConfiguration`、`mcLaunchKernel`）+ vectoradd 结果校验；通过 `LD_PRELOAD` 使用 model shim | P0 |
| `maca_api/mc_api_streams_test.cpp` | 多 stream（同步语义）、空 kernel 隐式启动、`mcDeviceReset`；精简自 stream/mcMultiStreams.cpp | P1 |
| `maca_api/mc_api_device_test.cpp` | 设备枚举/属性（warp、block/grid 维度、shared、regs、clock、L2、managed 等）、`mcDeviceGetName`、`mcGetLastError` 错误状态、`mcMallocHost`、`mcMemcpyAsync`、`mcMemsetAsync`、stream | P0 |
| `maca_api/mc_api_fatbin_module_test.cpp` | `mcModuleLoadFatBinary` / `mcModuleLoadData`（内存中的 `.mcfb` bundle）+ `mcModuleGetFunction`/`mcModuleLaunchKernel` + vectoradd 结果校验 | P0 |

| `maca_api/mc_api_graph_test.cpp` | stream capture（HtoD + kernel + DtoH）→ `mcGraphInstantiate`/`mcGraphLaunch` + 结果校验（mxcc 编译，`LD_PRELOAD`） | P0 |

```bash
ctest --test-dir build-ninja -R mc_api --output-on-failure
```

#### 上游 mcruntime runtime_api 全量矩阵

`scripts/run_upstream_mc_api_tests.sh` 会用 mxcc 编译 `/data/cjxu/mcruntime/tests/runtime_api`
下的全部 49 个测试，并用 model shim 执行。当前结果：**28 PASS / 16 UNSUPPORTED / 5 BUILD_FAIL（上游源码问题）/ 0 regression**。

- PASS：device/device_memory、moduleload、vectoradd（普通与 async）、streams、memory 的 malloc/memcpy/memset/2D/3D/param2D/host-register/pointer-attributes，以及 graph 的 vectorAdd/manual/capture/HtoDAsync 4 个用例
- UNSUPPORTED：conditional graph、device-global 重定位（`testGetSymbolAddress`、`mcMemcpyToFromSymbolAsync`）、managed memory 主机侧解引用、设备侧 malloc/private memory（`test_device_memory`）、3D 的 host memset（UVA 假设）、双设备 DtoD、`mcMemMapIova`、`testMemsetKernel` 的循环形态、IPC、mcrtc JIT
- BUILD_FAIL：`testIpcMemHandle`、`testMalloc`、`testManaged`、`rtc/link/link_demo`、`stream_parallel`（上游源码自身编译错误）

#### MC_API_Test 全量（runtimeApi）

`scripts/run_mc_api_test_suite.sh` 用 mxcc 编译 `/data/cjxu/MC_API_Test/runtime_api/src/runtimeApi`
下 12 个目录的全部源文件（145 个，127 个可执行），并用 model shim 执行：

**57 PASS / 70 FAIL（其中 11 timeout） / 12 BUILD_FAIL（上游源码自身编译错误）**

- PASS 覆盖：device 查询/属性/版本、memory 的 malloc/memcpy/memset/2D/3D/pointer/数组、module 的
  unload/load-unload stress/func attribute、stream（callback、优先级、多流）、event record、error、
  p2p 查询等。
- FAIL 类别（模型限制或测试需要参数）：
  - 异步/时序语义：依赖 kernel 与 async copy 并发、事件计时或超大循环的用例（同步功能模型下会超时/断言）。
  - cooperative groups 的 `grid.sync()`/多 grid（跨 block 同步未建模）。
  - managed memory / `__managed__` 变量的主机侧直接访问。
  - 多线程并发调用 runtime（shim 状态未加锁）。
  - IPC、多设备 P2P、数组/纹理的完整语义。
  - 少数测试需要 CLI 参数，无参数时打印 `Invalid Test Case`。

**运行命令：**
```bash
# Functional
./build-ninja/tests/gpu_model_tests --gtest_filter='DivremFunctionalTest.*:FmaLoopFunctionalTest.*'

# Cycle
./build-ninja/tests/gpu_model_tests --gtest_filter='CycleSmokeTest.*:SharedBarrierCycleTest.*:CycleApResidentBlocksTest.*'

# Handler
./build-ninja/tests/gpu_model_tests --gtest_filter='EncodedSemanticHandlerRegistryTest.*:EncodedSemanticExecuteTest.*'
```

## 5. 快速验证命令

### 轻量级 Smoke (P0 核心)
```bash
./scripts/run_push_gate_light.sh
```

### Cycle 完整验证
```bash
./build-ninja/tests/gpu_model_tests --gtest_filter='CycleSmokeTest.*:AsyncMemoryCycleTest.*:SharedBarrierCycleTest.*:CycleApResidentBlocksTest.*:WaitcntBarrierSwitchFocusedTest.*'
```

### Functional 完整验证
```bash
./build-ninja/tests/gpu_model_tests --gtest_filter='FunctionalExecEngineWaitcntTest.*:WaitcntFunctionalTest.*:FunctionalWaitcntTest.*'
```

### Runtime 完整验证
```bash
./build-ninja/tests/gpu_model_tests --gtest_filter='HipLdPreloadTest.*:HipRuntimeTest.*:TraceTest.*:ExecutedFlowProgramCycleStatsTest.*'
```

## 6. 测试统计

| 分类 | 测试套件数 | 测试用例数 |
|------|-----------|-----------|
| Runtime | ~20 | ~150 |
| Memory | ~8 | ~50 |
| ISA | ~15 | ~100 |
| Semantic | ~80 | ~500 |
| **总计** | **123** | **813** |

---

*最后更新: 2026-11-28*
