# Runtime Layering

## 目标

仓库为 MACA/xcore-only。runtime 主线只保留一条链路：

```
mc_* MC API（gpu_model_mc_runtime，可选 shim）
  -> MacaRuntime
  -> ModelRuntime
  -> ExecEngine
  -> XcoreFunctionalExecEngine
  -> xcore::Machine（functional st/mt 或 cycle）
```

`ExecEngine` 是 `ModelRuntime` 内部执行主链的一部分，不单独作为对外 runtime 层。
依赖方向严格单向：`ModelRuntime` / `ExecEngine` 不得依赖 `MacaRuntime` 或 MC API shim。

## Layer 1: MC API

当前包括：

- `src/runtime/maca_runtime/mc_runtime_api.cpp`（可选 target `gpu_model_mc_runtime`）

职责：

- 实现 `mc_runtime_api.h` 子集：内存（malloc/free/memcpy/memset/2D/3D/managed/pinned）、
  module/function、kernel launch（`MC_LAUNCH_PARAM_BUFFER` 与 `<<<>>>` 隐式启动）、
  stream/event、graph/capture、device 属性。
- 把真实 mcruntime 的 C ABI 语义映射到 model。
- 处理 device pointer 编码、managed/pinned 主机可见内存（mmap 映射）、host↔device 同步。
- 按 `GPU_MODEL_EXECUTION_MODE` 选择 functional/cycle。

约束：

- 这层不拥有独立 kernel 执行逻辑；launch 全部转发到 `MacaRuntime`。
- `libmccompiler` 也导出部分注册钩子，因此 `<<<>>>` 测试需要 `LD_PRELOAD` 本 shim。
- 该 shim 只在 configure 时找到 `mcr/mc_runtime_api.h` 后构建；缺失时 mc_api ctest 自动跳过。

## Layer 2: MacaRuntime

当前包括：

- `src/runtime/maca_runtime/maca_runtime.{h,cpp}`

职责：

- `MacaDeviceImageLoader` 解析 `elf64-metaxgpu` / `.mcfb`，映射 `.rodata/.data/.bss`
  与数据符号。
- kernel 元数据（`.macahca_kernel` + `.kd`）：kernarg 布局、隐藏参数、静态/动态
  shared memory、block 上限、资源统计。
- 构建 `MacaLaunchRequest` 并进入 `ModelRuntime`。
- `mcFuncGetAttributes` 等价属性计算。

## Layer 3: ModelRuntime

当前包括：

- `src/runtime/model_runtime/core/model_runtime.h`
- `src/runtime/model_runtime/core/*.cpp`

职责：

- memory allocation / memcpy / memset
- device count / device selection / properties / attributes / reset
- 统一 `LaunchMacaKernel` facade，把 launch 请求交给 `ExecEngine`

约束：

- `ModelRuntime` 不依赖 `MacaRuntime` 或 MC API。
- 设备状态、内存和 launch 语义在本层统一收口。

## Layer 4: ExecEngine

当前包括：

- `src/runtime/exec_engine/exec_engine.{h,cpp}`
- `launch_trace_emitter.*` / `cycle_timing_config_resolver.*` /
  `runtime_startup_config.*` / `trace_sink_resolver.*`

职责：

- launch 校验（模式/设备上限/block size/shared memory/kernarg）
- 从 `ArchRegistry` 解析 xcore1000 spec，计算 occupancy 与 Mapper placement
- 发出 trace 快照与事件（WaveLaunch/WaveStep/WaveExit/Barrier、`[OCCUPANCY]`、
  `kernel_snapshot`、summary）
- 从 spec 与 override 解析 cycle timing
- 汇总 `ExecutionStats` / `ProgramCycleStats`（指令、访存、barrier、wave 计数）

约束：

- `ExecEngine` 是执行主链，不是独立对外 runtime facade。
- trace 只消费 `ExecEngine` 产生的 typed event / snapshot，不参与执行决策。

## Layer 5: xcore 执行后端

当前包括：

- `src/execution/xcore/xcore_functional_exec_engine.{h,cpp}`
- `src/xcore/xcore_machine.{h,cpp}`

职责：

- `XcoreFunctionalExecEngine::Run` 把 `MacaLaunchRequest` 适配为 `xcore::Machine`
  的 launch 参数
- `xcore::Machine` 执行 xcore1000 native 指令：解码缓存、per-block waves、
  shared memory、barrier、atomics、`arrive` 计数等待

执行模式：

| 模式 | 引擎行为 |
|---|---|
| `functional st` | 单线程按 block 顺序执行；block 内 wave 锁步（每个 wave 每轮一条指令） |
| `functional mt` | block 间共享 worker 池并行；block 内 wave 锁步；全局内存/原子由 `MemorySystem` 互斥串行化 |
| `cycle` | tick 驱动：单一模型时钟、每 cycle issue 预算、按 wave 的 `arrive gvmcnt/bsmcnt/slcnt` 等待、barrier 汇合、GVM/LDU/BSM 分类延迟 |

约束：

- cycle 模式按 block 串行推进，block 内 wave round-robin 发射；它是 naive 模型，
  不是 AP/PEU 级并行时序复刻。
- `cycle` 是模型时间，不是物理执行时间。

## 关键交互

### 1. 无 kernel launch 的 memory 主线

`mcMalloc/mcMemcpy/mcMemset` → `mc_runtime_api` → `MacaRuntime`/`MemorySystem`。

- device pointer 为带 tag 的 model 地址。
- managed/pinned host 内存通过 `mmap` 分配并映射进 model 地址空间（SVM 语义）。
- `__managed__` 变量的主机槽位与镜像内 `.managed` 设备槽位由
  `__mcRegisterManagedVar` 绑定。

这条路径必须可独立于 kernel launch 被测试覆盖（`mc_api_memory_test`）。

### 2. kernel launch 主线

```
mcLaunchKernel / <<<>>>
  -> MacaRuntime::LaunchKernel
  -> ModelRuntime::LaunchMacaKernel
  -> ExecEngine::LaunchMacaKernel
  -> XcoreFunctionalExecEngine
  -> xcore::Machine (functional st/mt 或 cycle)
```

launch 时由 `ExecEngine` 统一处理：

- 模式校验（functional/cycle）与 device 上限（block size / 维度 / shared memory）
- arch spec（`xcore1000`）与 Mapper placement
- occupancy 计算与 `[OCCUPANCY]` / `kernel_snapshot`
- trace 事件（WaveLaunch/WaveStep/WaveExit/Barrier、快照、summary）
- `ExecutionStats` / `ProgramCycleStats`

### 3. trace / log 主线

- 日志统一收口到 `loguru`（可通过 `GPU_MODEL_DISABLE_LOGURU` 关闭）
- trace 只消费执行结果，不反向参与业务决策
- `trace.txt` / `trace.jsonl` / `timeline.perfetto.json` 必须可全局关闭，
  并且关闭后不影响执行事实

## Trace 与模型时间

- trace 只消费事件，不参与业务决策；`GPU_MODEL_DISABLE_TRACE=1` 下行为必须一致。
- trace 中的 `cycle` 是模型时间（模型推进计数），不是物理执行时间。
- functional 的 `cycle` 是调度虚拟计数；cycle 模式的 `cycle` 是 cycle 引擎的模型周期。

## 当前状态

已具备：

- `mc_*` C ABI 子集与可选 `gpu_model_mc_runtime` shim
- `MacaRuntime` 设备镜像加载 / 属性查询 / launch
- `ModelRuntime` memory / device / reset / launch facade
- `ExecEngine` 校验、occupancy、placement、trace、stats、cycle timing
- xcore functional st/mt 与 tick-driven cycle
- `trace.txt` / `trace.jsonl` / `timeline.perfetto.json` / `launch_summary.txt`
- `ctest -R mc_api`（7 个测试）

当前还缺：

- 更完整的 MC API 子集（managed/SVM 边界、cooperative groups、多设备 P2P、IPC 等）
- 设备侧 private memory / malloc 与部分异步并发语义
- 更细的 cycle 时序（AP/PEU 级并行、真实的 block 重叠）
- 更完整的属性 / attribute 覆盖
- 与正式设计文档持续同步的 runtime 边界维护

## 正式解释规则

1. runtime 设计与职责边界，以本文件为准。
2. 旧文档中若出现其他 runtime 层级或中间过渡包装，不应据此反向解释当前代码。
3. `ExecEngine` 是 `ModelRuntime` 内部执行主链，不是独立对外 runtime。
4. MACA kernel 的主路径固定理解为：

   ```
   mxcc 编译的 host program
     -> mc_* MC API（或 gpu_model_mc_runtime shim）
     -> MacaRuntime
     -> ModelRuntime
     -> ExecEngine
     -> XcoreFunctionalExecEngine
     -> xcore::Machine（functional st/mt 或 cycle）
   ```
