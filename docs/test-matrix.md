# 测试矩阵

本文档按 MACA/xcore 后端整理当前测试覆盖。仓库为 MACA-only：旧后端的 runtime
兼容层、ISA 解码/loader、functional/cycle/encoded 引擎、相关测试与示例均已在
W7 删除，本文不再为它们提供过滤命令。所有命令使用 `dev-fast` preset 的
`build-ninja/`。

## 1. xcore1000 ISA 解码与执行（gtest）

| 测试文件 | 覆盖范围 | 优先级 |
|----------|----------|--------|
| `tests/xcore/decode_coverage_test.cpp` | 全部 572 个 golden opcode 解码、classification/metadata、GVM segment、SHFL 扩展 | P0 |
| `tests/xcore/execution_coverage_test.cpp` | 全部 572 个 golden opcode 均有执行路径 | P0 |
| `tests/xcore/operand_coverage_test.cpp` | streg / mtreg / inline / const / shuffle 操作数变体解码 + 执行 | P0 |
| `tests/xcore/vecadd_test.cpp` | 真实 mxcc vecadd 文本解码与功能执行 | P0 |
| `tests/xcore/shared_memory_test.cpp` | 动态 shared + 全局 work-item 索引（`SSHL*_ADD_U32` 移位加）跨 block 回归 | P0 |
| `tests/xcore/fma_test.cpp` | FMA_F32/FMAC_F32 单次舍入；mxcc remquof 软件序列逐位对齐主机 | P0 |
| `tests/xcore/atomic_test.cpp` | atomicAdd 返回值目标、64 位 MAD_U32 地址、cmpswap 操作数顺序；SVM 风格主机映射哈希表 | P0 |
| `tests/xcore/cycle_timing_test.cpp` | cycle 发射间隔、issue width、依赖记分牌与 functional/cycle 等价 | P0 |
| `tests/xcore/example_kernels_test.cpp` | fma-loop / shared-reverse / atomic-reduction 示例执行 | P0 |
| `tests/xcore/generic_execution_test.cpp` | generic 向量 ALU、宽 global store、通用执行路径 | P1 |

```bash
./build-ninja/tests/gpu_model_tests \
  --gtest_filter='DecodeCoverageTest.*:ExecutionCoverageTest.*:OperandCoverageTest.*:VecaddTest.*:SharedMemoryTest.*:FmaTest.*:AtomicTest.*:CycleTimingTest.*:ExampleKernelsTest.*:GenericExecutionTest.*'
```

## 2. MACA runtime（loader + MacaRuntime + 模式/cycle/trace）

| 测试文件 | 覆盖范围 | 优先级 |
|----------|----------|--------|
| `tests/xcore/maca_device_image_loader_test.cpp` | `elf64-metaxgpu` loader（`.macahca_kernel` + `.kd`）、data relocation、mcFuncAttributes 等价接口、launch 校验；vecadd / shared / 2D sm_copy / multi-wave barrier / dynamic shared / block reduce 执行；模块 `.text` + `get_pc/set_pc` 的 noinline device function 调用；`functional st == mt`；`cycle == functional`（含 shared + barrier）；cycle 延迟模型；trace/occupancy/stats 快照 | P0 |

```bash
./build-ninja/tests/gpu_model_tests --gtest_filter='MacaDeviceImageLoaderTest.*:MacaRuntimeTest.*'
```

## 3. Arch / occupancy / ISA table / mapper（gtest）

| 测试文件 | 覆盖范围 | 优先级 |
|----------|----------|--------|
| `tests/arch/*` | ArchRegistry、xcore1000 spec/profile、topology 默认值 | P0 |
| `tests/occupancy/occupancy_calculator_test.cpp` | MTREG/STREG/SMEM/block 占用计算；synthetic wave32 vs wave64 对比 | P0 |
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

## 5. 外部 CTS / MC_API_Test 矩阵（需要 MACA 工具链）

外部矩阵都用 `mxcc` 编译上游源码，并以 `libgpu_model_mc_runtime.so` model shim
预载执行；不纳入日常 push gate，按需运行。

### 5.1 上游 mcruntime runtime_api 全量

`scripts/run_upstream_mc_api_tests.sh` 编译并执行默认位于
`/data/cjxu/mcruntime/tests/runtime_api` 的全部 49 个测试。

**最近基线：34 PASS / 10 UNSUPPORTED / 5 BUILD_FAIL（上游源码问题）/ 0 regression。**

- PASS：device/test_device、moduleload、vectoradd（普通与 async）、streams、memory 的
  malloc-host/managed/host-register/memcpy/2D/3D/3D-async/param2D/pointer-attributes/
  memset/3D/memset2D-D2D/kernel-blit/MemGetAddressRange/GetSymbolAddress/MemMapIova，
  以及 graph 的 vectorAdd/manual/capture/symbol+async memcpy
- UNSUPPORTED：device_memory、IPC（client/server）、conditional graph、双设备 DtoD、
  mcrtc JIT（lowered name/type name/saxpy 3 项）
- BUILD_FAIL：上游源码自身编译错误
- `mcGetSymbolAddress` 依赖设备镜像的 64 位 data relocation；`MapDeviceImage` 会按
  `MacaImageRelocation` 把 GOT/data 槽重定位到 model 基址。`mcMemMapIova` 为 identity
  映射；`mcMalloc3D` 返回 host 可直接访问的 mapped pitched 分配，
  `ReadBytesFrom/WriteBytesTo` 统一走 `ResolveDeviceAddress`。
- 单测预算默认 45s（`GPU_MODEL_MC_API_TEST_TIMEOUT` 可覆盖）；包含 call site 的
  kernel 按模块 `.text` 执行，普通 kernel 使用切片快速路径。

```bash
MACA_PATH=... ./scripts/run_upstream_mc_api_tests.sh [/path/to/tests/runtime_api]
```

### 5.2 厂商 MC_API_Test runtimeApi

`scripts/run_mc_api_test_suite.sh` 编译并执行默认位于
`/data/cjxu/MC_API_Test/runtime_api/src/runtimeApi` 的 12 个目录（145 个源文件、
127 个可执行），以 `scripts/mc_api_test_expected_pass.txt` 作为回归门槛。

**最近基线：67 PASS / 47 FAIL（其中 13 timeout）/ 12 BUILD_FAIL（上游源码自身编译错误）/ 0 regression。**
（45s 测试预算提升后重跑，`GPU_MODEL_MC_API_TEST_TIMEOUT` 默认 45s。）

```bash
MACA_PATH=... ./scripts/run_mc_api_test_suite.sh [/path/to/MC_API_Test]
```

### 5.3 CTS smoke

CTS smoke（`/tmp/mc_api_test`，逐用例）：当前 **24/26** 通过。已修复：`force_private_mem`
（私有内存 ldp/stp 建模）、`generic_ptr_to_host_mem`（`SSHL1-4_ADD_U32` 移位加语义）、
`math_func`（FMA_F32/FMAC_F32 单次舍入，remquof 逐位对齐主机）、
`svm_fine_grain_memory_consistency_29`（atomicAdd 返回寄存器、`MAD_U32` 64 位加数、
cmpswap 的 `src/cmp` 操作数顺序）。剩余 2 项均为非目标：设备端动态并行
（`basic_kernel_call_kernel`）与 hostcall/printf（`hostcall_fprint1`）。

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
| xcore ISA + MACA runtime | 12 | 55 |
| arch + occupancy | 8 | 45 |
| ISA table + mapper | 2 | 16 |
| **总计（`gpu_model_tests`）** | **22** | **116** |
| MC API ctest | 7 | 7 |

> 旧后端的 runtime 兼容层/ld_preload、instruction/execution/state/cycle/loader/program/
> validation 套件、trace/timeline 套件与 IssueConfig 已随 W7 删除，不再提供 gtest
> 过滤命令；当前覆盖由第 1-6 节承担。

当前基线（2026-11-29）：`gpu_model_tests` 116/116 通过；`ctest -R mc_api` 7/7；
`gpu_model_examples_demo`（01-04 fixtures）4/4 PASS；CTS smoke 24/26。

---

*最后更新: 2026-11-29*
