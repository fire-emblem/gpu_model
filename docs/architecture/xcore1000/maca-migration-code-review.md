# MACA 化代码 Review 与改造建议

> 历史分析快照：本文件记录 W7（MACA-only 迁移）之前的架构/分析，其中 HipRuntime、GCN ISA/执行栈等已被删除，仅作历史参考，不代表当前代码事实。


本文对当前仓库实现做一次面向 **MACA 软件栈（xcore 架构 / C500 产品）runtime、工具链、执行模型、功能执行和 cycle 发射/执行逻辑** 的代码审查，并给出分阶段改造建议。

## 1. 审查范围与方法

- 源码规模：`src/` 约 52.6k 行 C++；重点阅读 runtime、program/loader、execution、gpu_arch、xcore、trace、examples。
- 静态耦合检查：`src/ CMakeLists.txt cmake/ scripts/` 中 AMD/GCN/ROCm/hipcc/gfx90a/gfx1100/gfx1201 命中约 165 处。
- 运行验证：
  - xcore 定向测试 33/33 通过（`DecodeCoverageTest`、`ExecutionCoverageTest`、`OperandCoverageTest`、`VecaddTest`、`ExampleKernelsTest`、`GenericExecutionTest`、`IsaTableTest`、`ArchProfileTest`、`GenerationTest`）。
  - `examples/01-15` 已全部通过 `mxcc` 在 C500 上编译并完成 host 校验。
  - `examples/01-04` 额外通过功能模型执行并生成 `st/mt/cycle` trace 产物。
- 结论优先级：P0 阻断 MACA 化主线；P1 影响正确性/可维护性；P2 为清理项。

## 1.1 实施状态（2026-11-28）

- 已新增 `MacaRuntime`、`MacaDeviceImageLoader`、`XcoreFunctionalExecEngine`，并在 `ExecEngine`/`ModelRuntime` 增加 MACA launch 入口。
- `examples/01-04` 已改为通过 `MacaRuntime -> ModelRuntime -> ExecEngine -> XcoreFunctionalExecEngine` 执行，示例不再直接调用 `xcore::Machine`。
- `MacaDeviceImageLoader` 已解析 `elf64-metaxgpu` 的 `.text`、符号表和 `MetaX` `.note` 中的 `.macahca_kernel` 元数据（kernarg/registers/max block/args）。
- 第二轮：loader 解析 `macahca.version`、`.dcompcapab`、`.kd_symbol` 及 `.rodata` 中的 64 字节 `.kd` descriptor（entry offset + `mxc_compute_program_resource1/2` 位域）；`MacaRuntime` 增加 `GetFunction`/`GetFuncAttributes`（对齐 `mcFuncGetAttributes`），按 metadata 自动设置静态 shared、校验 `max_block_size` 与参数、填充 hidden global offsets、按 `kernarg_align_bytes` 对齐 kernarg。
- 第三轮：`xcore::Machine` 支持 1D/2D/3D launch、HSA 风格 dispatch packet（work-item 粒度 grid、private/group segment、kernarg 地址）、按 `.kd` `enable_setup_of_stregs` 分配 dispatch/kernarg 指针 STReg、WGID 从 `s[user_streg_count]` 起、block 内多 wave 锁步调度 + barrier rendezvous；补齐 xmsk/cmsk/smsk 别名（s124/125、s106/107、s104/105）、CSEL/SCMOV/SCSEL、SANDN/ORN 与 16-bit 子寄存器写规则。
- 第四轮：新增 model 版 MACA runtime API（`gpu_model_mc_runtime`），实现设备查询、mcMalloc/mcMemcpy/mcMemset/mcMallocManaged、stream、`mcModuleLoad`（`.mcfb`/`elf64-metaxgpu`）、`mcModuleGetFunction`、`mcModuleLaunchKernel`（含 `MC_LAUNCH_PARAM_BUFFER`）与 `mcFuncGetAttributes`；`MacaDeviceImageLoader` 直接解析 Clang offload bundle；从 mcruntime `tests/runtime_api` 移植 memory 与 moduleload 两个测试并通过 CTest 在模型上执行。
- 第五轮：支持编译器 `<<<>>>` 隐式启动——`__mcRegisterFatBinary` 解析 `.mc_fatbin` fatbin、`__mcRegisterFunction` 建立 host stub→kernel 映射、`__mcPush/PopCallConfiguration` 传递 launch 配置、`mcLaunchKernel(stub, ...)` 解包参数并走 `MacaRuntime`。mxcc 编译的 vectoradd 测试以 `LD_PRELOAD` 方式接入 CTest。
- 第六轮：补齐 runtime API 测试面——`mcDeviceGetName/mcDeviceGetAttribute`、`mcMemsetAsync`、`mcModuleLoadData/mcModuleLoadFatBinary`、`mcSetDevice` 校验与 `mcGetLastError` 错误状态；新增 device/attribute 与内存镜像 module 测试，MC API 测试共 6 个。
- 第七轮：实现 2D/3D pitched 内存（`mcMallocPitch/mcMalloc3D/mcMemcpy2D/3D/mcMemset2D/3D` 及 async 变体）、指针属性/地址范围、host register、symbol 与 event API；实现 graph（手动节点 + 依赖）与 stream capture（`mcStreamBeginCapture/EndCapture`、`mcGraphInstantiate/Launch`）。修正 GVM `saddr` 的偶 STReg 对编码与带 saddr 的 LDG/STG 执行路径。原生 mcruntime `tests/runtime_api` 全量矩阵：28 PASS / 16 UNSUPPORTED / 5 上游编译失败（脚本 `scripts/run_upstream_mc_api_tests.sh`）；新增 CTest graph 用例后 MC API 测试共 7 个。
- 第八轮：接入厂商 `MC_API_Test` 的 `runtimeApi` 全量套件（145 源文件 / 127 可执行，mxcc 编译 + `LD_PRELOAD` model 执行）。补齐 `mcStreamAddCallback`、`mcOccupancy*`、`mcLaunchCooperativeKernel`、`mcFuncSet*`、`mcEventQuery`、`mcDeviceGetTotalMem/ComputeCapability/DeviceGet`、`mcGetDeviceFlags`、`mcMallocArray/3DArray/mcFreeArray/mcMemcpyToArray/2DToArray`、`mcIpcOpenMemHandle`（返回 NotSupported）、`mcStreamCreateWithPriority/GetPriority/GetFlags`、managed var/error wrapper 等 API，并加固镜像 extent 解析。结果：57 PASS / 70 FAIL（11 timeout）/ 12 上游编译失败；失败集中于异步时序、cooperative grid sync、managed 主机访问、多线程并发、IPC/多设备等模型限制（脚本 `scripts/run_mc_api_test_suite.sh`）。
- 仍未完成：managed memory 主机侧直接解引用、graph/IPC/host-register/2D-3D memcpy/event 等 API、private segment 基址、`queue_ptr`/`private_segment_buffer` 等 setup 位、ADD_CO/ADDC 的 CMSK carry、16-bit `_hi/_lo` 选择（目前仅覆盖 ADD_U16 清零惯用式）、MACA cycle backend、05-15 的 demo 接线、trace 原生事件。

## 2. 当前架构事实

### 2.1 Runtime 两条互不相连的路径

```text
路径 A（AMD/HIP 兼容路径）
host HIP program
  -> HipRuntime (hip_ld_preload.cpp C ABI)
  -> ModelRuntime
  -> ExecEngine
  -> ProgramObjectExecEngine / FunctionalExecEngine / CycleExecEngine
  -> GCN loader / GCN semantics

路径 B（xcore/MACA 路径）
mxcc executable
  -> 真实 C500 执行（examples shell）
  或 MacaRuntime -> ModelRuntime -> ExecEngine -> XcoreFunctionalExecEngine
  -> xcore::BinaryDecoder + xcore::Machine
  -> 独立 wave 状态 / 手写 instructions
```

两条路径没有共享 `ModelRuntime`、`ExecEngine`、trace、occupancy、cycle 资源模型。

### 2.2 xcore 执行边界

- `src/xcore/xcore_machine.h:14-18`：`LaunchConfig` 只有 `grid_dim_x/block_dim_x/shared_memory_bytes`，没有 y/z 维。
- `src/xcore/xcore_machine.cpp:2526-2534`：每个 block 内按 wave 顺序串行执行，`waves_per_block = ceil(block_dim_x / 64)`。
- `src/xcore/xcore_machine.cpp:2468-2473`：`BARRIER`/`SNOP`/`ARRIVE` 统一 no-op，没有 block 内多 wave 同步。
- `src/xcore/xcore_machine.cpp` 中 GVM/BSM/LDU 的 decode/execute 逻辑和 Xcore ISA table 耦合，缺少 runtime metadata / module loader。
- `Machine` 没有 `TraceSink`、occupancy、cycle 配置或资源统计接口。

### 2.3 Toolchain / CMake

- `CMakeLists.txt:348-368` 只探测 `${ROCM_PATH}/include/hip/hip_runtime_api.h`，只构建 `gpu_model_hip_ld_preload`。
- 没有 `MACA_PATH` / `CUDA_PATH` / `mxcc` / `mxobjdump-open` / `llvm-objcopy` 的 CMake 探测。
- `examples/*/run.sh` 直接调用 shell 工具，模型执行依赖 `examples_demo` 和 `run_mxcc_case.sh`，没有被 CTest 或统一 runtime target 覆盖。

### 2.4 Program / Loader

- `src/program/loader/amdgpu_target_config.h:12-14` 固定 `amdgcn-amd-amdhsa--gfx90a`。
- `src/program/loader/code_object_materializer.cpp:73-85` 只接受 AMDGPU code object 或 `.hip_fatbin`。
- `src/program/loader` 的 GCN text parser、ELF notes、kernel descriptor 都按 AMDGPU ABI 解析。
- 没有 `elf64-metaxgpu`、`.macahca_kernel`、`.kd` dispatch/kernarg 元数据的 loader。

### 2.5 Microarchitecture 配置

- `src/gpu_arch/device/gpu_arch_spec.h`：
  - 同时包含静态架构参数（AP/DPC/PEU、wave、shared memory）和 cycle-only 参数（launch_timing、issue overrides、cycle_resources）；代码注释已承认需要拆分。
  - 寄存器字段仍使用 AMD 命名 `vgpr_count_per_peu/sgpr_count_per_peu/agpr_count_per_peu`，没有 MTReg/STReg/BSM 计数器语义。
- `configs/gpu_arch/xcore1000.json`：
  - topology 与 C500 实测一致（8 DPC × 13 AP × 4 PEU）。
  - `wave_size=64`、`max_resident_waves_per_peu=8`、`barrier_slot_capacity=16`、shared 64 KiB 与 LLVM backend 提取一致。
  - 仍有 `max_resident_blocks_per_ap=2` 固定值，LLVM 公式按 block size 返回 32/4/2，需要校准。
  - 寄存器分配粒度与 LLVM 的 MTReg/STReg 粒度存在命名/映射不一致（见 `docs/architecture/xcore1000/llvm-metaxgpu-backend.md`）。

### 2.6 Functional 执行

- `src/execution/functional/functional_exec_engine.cpp` 处理 generic `WaveContext`、`s_waitcnt`、memory arrive/scoreboard；主要面向 AMD/GCN modeled instruction。
- `src/xcore/xcore_machine.cpp` 是独立解释器：直接 switch opcode + generic fallback，缺少统一的 `Instruction`/`OpPlan`/wave scheduler/trace。
- 现有 xcore 例子 05-13/15 只做到 C500 runtime 校验，尚未进入功能模型；原因包括 2D grid/block、multi-wave barrier、2D threadIdx、dynamic shared 等。

### 2.7 Cycle 发射与执行

- `src/execution/internal/issue_logic/instruction_issue_classification.h` 的 issue type 直接绑定 GCN mnemonic：`s_waitcnt`、`s_barrier`、`s_branch`、`ds_*`、`EncodedInstructionCategory`。
- `src/gpu_arch/issue_config/issue_config.h` 的 issue type 是 AMD 风格：Branch、ScalarAluOrMemory、VectorAlu、VectorMemory、LocalDataShare、GlobalDataShareOrExport、Special。
- `CycleExecEngine` 按 `SWaitCnt`/memory scoreboard/barrier pool 调度，不识别 MC 的 `ARRIVE SLCNT/GVMCNT/BSMCNT/EXPCNT`、`xmsk/cmsk`、GVM/BSM 指令族。
- xcore 没有 cycle backend；`examples_demo` 的 cycle 产物只是 `instructions_executed` 派生的兼容输出（`examples/common/examples_demo.cpp:234-303`）。

### 2.8 Trace / occupancy / observability

- generic `TraceSink` 主要由 AMD `ExecutionMode`/`CycleExecEngine` 消费。
- xcore Machine 没有 trace 回调；示例 trace 由 demo 在模型执行后补写，事件不是执行引擎原生输出。
- occupancy calculator 读取 `vgpr_count/sgpr_count/...` AMD 元数据；xcore MX metadata 的 MTReg/STReg/BSM 资源尚未接入。

## 3. 主要问题清单

### P0：阻断 MC 主线

1. **没有 MACA runtime 入口**
   - `HipRuntime` 仍是唯一 C ABI 兼容层（`src/runtime/hip_runtime/hip_ld_preload.cpp`）。
   - `docs/runtime-layering.md` 仍以 `HipRuntime` 为 Layer 1。
   - 第一版已补 `MacaRuntime -> ModelRuntime -> ExecEngine -> XcoreFunctionalExecEngine`；仍需补 MACA C ABI/preload 与 05-15 的模型路径。

2. **Loader/ABI 仍不完整**
   - `amdgpu_target_config.h`、`code_object_materializer.cpp` 只处理 AMDGPU/HIP fatbin。
   - 没有解析 `elf64-metaxgpu`、`.macahca_kernel`、`.kd`、dispatch/kernarg 布局。
   - 第一版已支持 `.note`/`.macahca_kernel` 和 kernel `.text`；第二轮补齐 `macahca.version`、`.kd` descriptor 与 `mcFuncAttributes` 等价接口。
   - `.kd +0x38` 已确认是 `enable_setup_of_stregs`，`+0x3c` 是 `comp_resource_limits`；dispatch/kernarg 指针 STReg 与 WGID 分配已按该字段实现。剩余：`queue_ptr`/`private_segment_buffer` 等 setup 位。
   - 1D/2D/3D launch 与 block 内多 wave barrier 已可用；05-15 的 demo 接线与 cycle 仍待补。

3. **xcore 执行模型已覆盖基础 kernel 形状（第三轮）**
   - 已支持 1D/2D/3D launch、dynamic shared、block 内多 wave 锁步调度与 barrier rendezvous；cmb/dyn_shared/sm_copy/block_reduce 已进入模型测试。
   - 仍有差距：16-bit `_hi/_lo` 选择与 ADD_CO/ADDC carry 未完全建模；05-15 的 examples_demo/run.sh 接线未完成。

4. **Cycle 模型不认 MC 指令/等待语义**
   - issue 分类硬编码 GCN mnemonic（`instruction_issue_classification.h`）。
   - 没有 MC `ARRIVE` 计数器、GVM/BSM 资源、xmsk/cmsk 和 MC issue group。
   - 结果：即便接入 xcore functional，cycle 语义也不正确。

5. **构建系统没有 MC 工具链**
   - CMake 只探测 ROCm（`CMakeLists.txt:348-368`）。
   - 示例通过 shell 手工调用 mxcc/mxobjdump，没有可复用的 CMake target、CTest fixture 或统一安装/路径探测。

### P1：正确性/维护性

6. **`GpuArchSpec` 混合静态架构与 cycle 策略**
   - `gpu_arch_spec.h` 注释已标注 future refactor；建议拆成 `XcoreArchSpec` + `CycleExecutionConfig`/`FunctionalExecutionConfig`。

7. **寄存器/资源命名与 MC 语义不一致**
   - `vgpr/sgpr/agpr` 与 MTReg/STReg 命名混用；xcore1000 配置的 VGPR/SGPR granule 与 LLVM MTReg/STReg 相反，需建立唯一映射表并修正配置。

8. **`ModelRuntime` 默认 arch 硬编码 xcore1000**
   - `model_runtime.cpp:100-102`、`model_runtime.h` 默认参数、`hip_ld_preload.cpp:345/594` 都硬编码 xcore1000；没有 backend 选择/设备属性来源。

9. **Trace 不是执行引擎原生**
   - xcore trace 由 demo 补写；事件粒度不能反映真实 instruction/commit/ARRIVE 时序。
   - 应给 `Machine` 增加 `TraceSink`/回调，与 generic trace 格式统一。

10. **Occupancy 未接 MC 元数据**
    - xcore 的 MTReg/STReg/BSM 资源已由 `MacaFuncAttributes` 暴露，但尚未接入 `OccupancyCalculator`；barrier 资源仍未从 metadata 解析。
    - 01-04 的 demo 使用固定配置，不能对通用 mxcc kernel 自动计算 occupancy。

11. **示例/文档漂移**
    - 01-04 README 仍描述 HIP/hipcc/LD_PRELOAD（按用户要求未改），但实际已是 MACA/C500 + model。
    - 05-15 README 预期 model `st/mt/cycle` 产物，但当前只做到 C500 runtime。
    - `docs/runtime-layering.md` 仍以 HIP 为主线。

12. **测试覆盖缺口**
    - `MacaDeviceImageLoaderTest`/`MacaRuntimeTest` 已覆盖 mxcc ELF loader、`.kd`/metadata 与 launch 校验；仍缺 cycle ARRIVE/计数器、2D/多 wave barrier、occupancy-from-MX-metadata 测试。
    - 全量测试仍大量依赖 AMD loader/hipcc 工具链，MACA 化后需要拆分 test profiles。

### P2：结构与清理

13. `xcore_machine.cpp` 约 2.5k 行，显式 switch + generic fallback + 手写语义混杂；建议按 encoding/semantic family 拆分文件，生成 opcode/operand/semantic 表。
14. `examples/common` 兼容脚本较多（`run_mxcc_case.sh`、`run_maca_example.sh`、`run_mxcc_pipeline.sh`），应逐步收口到 CTest/CMake。
15. `tools/` 中既有 ISA 生成器又有外部工具路径假设，需文档化版本与校验。
16. `HipRuntime`/`ModelRuntime` 接口命名、`arch_name` 字符串默认值、AMD 专有类型（VGPR/SGPR/AGPR、s_waitcnt）应逐步改成 backend-neutral 或 MC 专有。

## 4. 建议目标架构

```text
mxcc / host app
  -> MacaRuntime (C ABI: mcMalloc/mcMemcpy/mcLaunchKernel/mcModuleLoad...)
      -> McModelRuntime (memory/module/stream/error)
          -> ExecEngine
              -> XcoreFunctionalBackend
                   -> McWaveScheduler
                   -> McConstant/Global/BSM/Private memory
                   -> McTraceSink
              -> XcoreCycleBackend
                   -> MC issue groups + ARRIVE counters + calibration
          -> MacaModuleLoader
               -> elf64-metaxgpu
               -> .macahca_kernel / .kd
               -> kernarg / dispatch / resource metadata
          -> XcoreArchSpec / McCycleConfig
```

### 4.1 MACA runtime

- 新增 `src/runtime/maca_runtime/`，提供：
  - `MacaRuntime` facade（C ABI 适配 + `ModelRuntime` 复用）
  - `mc_ld_preload.cpp`（按需，若需要拦截 cu-bridge API）
  - `MacaRuntimeConfig`（MACA_PATH、CUDA_PATH、device index）
- 保持 `ModelRuntime -> ExecEngine` 不变；`MacaRuntime` 只做 ABI/参数/错误码适配，不重复执行逻辑。
- 目标 API 以 cu-bridge 暴露的 `cuda*` 为最小集合，同时保留 `mc*` 命名的内部接口，避免继续使用 `hip*` 命名。

### 4.2 MC 工具链 / CMake

- 新增 CMake 探测：
  ```cmake
  option(GPU_MODEL_ENABLE_MACA "Enable MACA/MetaX toolchain" ON)
  set(GPU_MODEL_MACA_PATH "$ENV{MACA_PATH}" CACHE PATH ...)
  find_program(MXCC_EXECUTABLE mxcc HINTS "${GPU_MODEL_MACA_PATH}/mxgpu_llvm/bin")
  find_program(MXOBJDUMP_OPEN_EXECUTABLE mxobjdump-open ...)
  find_program(LLVM_OBJCOPY_EXECUTABLE llvm-objcopy ...)
  ```
- 提供 `gpu_model_mc_ld_preload`/`gpu_model_mc_runtime` target 与 `mc_smoke` CTest。
- 用 CMake custom command 从 `.cu` 生成 device ELF/`.text` fixture，替代 shell 中重复的 mxcc/mxobjdump 调用。
- 支持 `MACA_ROOT`/`CUDA_PATH` 作为 toolchain file 输入；无 MACA 时显式跳过 MC target，不静默退回 HIP。

### 4.3 MC loader / ABI

- 定义 `MacaDeviceImageLoader`，解析：
  - `elf64-metaxgpu`、`.text`/`.rodata`
  - `.macahca_kernel` 元数据：`max_block_size`、`kernarg_size`、`streg_count`、`mtreg_count`、`dcompcapab`、`kd_symbol`、完整参数表
  - `.kd` kernel descriptor、kernarg 偏移、hidden args
  - 状态：`.text`、`.macahca_kernel`、`.kd`（entry offset + resource1/2）与 hidden args 已实现；dispatch 报文全 ABI 未实现。
- 统一 `DeviceLoadResult`/`KernelMetadata` 的字段来源；不再通过 shell 的 `extract_kernel_text.py` 手工切片。
- 目标：`ModelRuntime.LoadModule` 直接接收 mxcc 产出的 host executable/device ELF，不依赖 example 脚本。

### 4.4 MC microarchitecture

- 新增/重命名 `XcoreArchSpec`（或 `XcoreArchSpec`）字段：
  - `dpc_count=8`、`ap_per_dpc=13`、`peu_per_ap=4`、`wave_size=64`
  - `max_warps_per_peu=8`、`barrier_slots_per_ap=16`
  - `shared_memory_bytes=65536`、`private_memory_per_thread=512KiB`
  - `mtreg_count=256/512`、`streg_count=104/800`、`mtreg_alloc_granule=8`、`streg_alloc_granule=16`
  - `bsm_allocation_granule=512`、`xmsk/cmsk=64-bit`
  - `asynchronous_counters = {SLCNT, GVMCNT, BSMCNT, EXPCNT, ASYNC}`
- 拆分 `GpuArchSpec` 的 cycle-only 字段到 `CycleExecutionConfig`；MC 配置不再复用 `vgpr/sgpr/agpr` 名称。
- 用 LLVM 提取的 `metaxgpu_backend.json` 作为参数来源，cycle 值只作为初始种子，最终以 C500 校准。

### 4.5 MC functional 执行

- 把 `xcore::Machine` 提升为 `XcoreFunctionalBackend`：
  - 输入 `ExecutableKernel`/`MacaKernel` + `LaunchConfig`（支持 2D/3D）。
  - 引入 `WaveScheduler`：block 内多 wave、共享内存 barrier、ARRIVE 计数器、xmsk/cmsk。
  - 从 MX metadata 读取 `blockIdx.x/y/z`、`threadIdx.x/y/z` 寄存器映射；当前 Machine 只设置 `s6=block x`、`r0=thread x`。
  - `BARRIER` 实现为 block 内 wave 集合屏障，而不是 no-op。
- 统一 `TraceSink`：Machine 发出 `Launch/WaveStep/Commit/WaveExit/Memory/Barrier/Arrive`；不再由 examples demo 补写。
- Occupancy：从 MX metadata 的 MTReg/STReg/BSM/barrier 使用量填入 `KernelResourceUsage`，复用 `OccupancyCalculator`。

### 4.6 MC cycle 发射与执行

- 新增 `XcoreCycleBackend` 或 `CyclePolicy`：
  - issue groups：Branch、SALU、VALU、MTE、GVM、BSM、Special；不再使用 AMD `LocalDataShare/GlobalDataShareOrExport` 命名。
  - 队列/异步：SLCNT/GVMCNT/BSMCNT/EXPCNT/ASYNC 的 ARRIVE 阈值；barrier 与 wave 释放。
  - 每类 instruction 的 issue latency 从 `metaxgpu_backend.json` 的 `resources/latencies` 初始化。
  - 多 wave block barrier、2D/3D launch、xmsk/cmsk 参与 eligibility。
- 保留现有 `EventQueue`/`ProgramCycleStats`/`IssueScheduler` 作为通用基础设施，替换 GCN-specific classification 和 waitcnt 逻辑。
- 校准流程：C500 trace/实测 → 调整 latency/buffer/issue limits → 建立回归基线；避免把 LLVM compiler cost model 当作硬件周期。

## 5. 分阶段改造建议

### Phase 0：接口与构建收口（P0）

1. 新增 `MacaRuntime`/`MacaModuleLoader` 接口骨架和 `GPU_MODEL_ENABLE_MACA` CMake 探测。
2. 将 examples 中的 mxcc/objdump 逻辑收口到 CMake target/CTest。
3. 明确 `GpuArchSpec`/`XcoreArchSpec`/`CycleExecutionConfig` 的边界。
4. 验收：`mc_smoke` 能在无 HIP 环境构建；`ModelRuntime` 可加载一个 mxcc device ELF 并完成一次 launch（可先用 1D kernel）。

### Phase 1：MC functional backend（P0）

1. 把 `xcore::Machine` 接入 `ExecEngine`，支持 1D/2D/3D launch、多 wave、barrier、ARRIVE、occupancy、trace。
2. 用 loader 解析 `.macahca_kernel`/`.kd`，自动设置 kernarg/dispatch/block 资源。
3. 让 01-15 全部走 `MacaRuntime -> ModelRuntime -> XcoreFunctionalBackend`，不再使用 examples 的旁路执行。
4. 验收：01-15 的模型结果与 C500 host 校验一致；05/08/09/10 的 barrier/shared 行为可回归。

### Phase 2：MC cycle backend（P1）

1. 完成 MC issue group/counter/wait 语义。
2. 用 C500 校准 latency/limit/buffer，建立 cycle 基线。
3. 让 examples 的 cycle 产物来自真实 `XcoreCycleBackend`，删除 demo 合成 trace。
4. 验收：01-15 的 cycle 结果可重复，关键 kernel 与 C500 趋势一致。

### Phase 3：清理与命名（P2）

1. 将 `HipRuntime` 降为可选 backend adapter；主路径改为 MC。
2. 清理 GCN-only loader/opcode/issue 代码路径，保留可复用模块（memory、trace、occupancy、scheduler、stats）。
3. 重命名 runtime-layering/docs、example README、测试 profile，删除历史兼容 shell。

## 6. 快速收益项

- 将 `examples/common/run_maca_example.sh` 的编译/运行结果纳入 CTest，避免 examples 与测试脱节。
- 给 `xcore::Machine` 增加 `TraceSink*` 参数，至少输出 01-04 的真实 `WaveStep/Commit/WaveExit`。
- 把 `xcore1000.json` 的 VGPR/SGPR 命名映射改为 MTReg/STReg，修正 granule 与 LLVM 的一致性。
- 在 `ModelRuntime` 中把默认 `arch_name="xcore1000"` 改为显式 backend 选择，避免 HIP/AMD loader 与 xcore 语义混淆。
- 增加 `McLoaderTest`：解析 mxcc 生成的 `.text`/metadata，断言 kernarg offset 和资源字段。

## 7. 验证基线（2026-11-28 更新）

```text
MacaDeviceImageLoaderTest + MacaRuntimeTest: 14/14 PASS
xcore focused tests (loader/runtime/decode/execution/operand/examples): 29/29 PASS
model-backed MC API tests (ctest -R mc_api): 7/7 PASS (memory, moduleload, device, fatbin module, implicit vectoradd, streams, graph)
upstream mcruntime runtime_api matrix: 28 PASS / 16 UNSUPPORTED / 5 upstream build failures / 0 regression
vendor MC_API_Test runtimeApi: 57 PASS / 70 FAIL (11 timeouts) / 12 upstream build failures
examples 01-04 run.sh + mxcc pipeline: PASS
full gpu_model_tests: 988 tests / 147 suites, 980 PASSED, 8 SKIPPED, 0 FAILED
```

> 注意：examples 05-15 当前只有 C500 runtime 验证；其模型/cycle 验收依赖 Phase 1/2。01-04 的 `cycle` 目前是兼容 runner 的指令计数近似，不是 `XcoreCycleBackend`。
