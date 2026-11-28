# gpu_model 当前架构分析与 xcore1000 适配缺口

> 历史分析快照：本文件记录 W7（MACA-only 迁移）之前的架构/分析，其中 HipRuntime、GCN ISA/执行栈等已被删除，仅作历史参考，不代表当前代码事实。


本文是对 `gpu_model` 现有执行架构的代码级分析，以及把 MetaX xcore1000（C500 / MAP500）接入该架构的缺口清单。

目标不是复述目录结构，而是回答三个问题：

1. 一条 kernel 从 runtime 到 wave 执行，实际经过哪些层、哪些数据结构？
2. GCN 的 modeled 路径与 encoded 路径分别在哪些点写死了 ISA/架构假设？
3. 接入 xcore1000 时，哪些能力可以复用，哪些必须新增，边界应放在哪里？

---

## 1. 总体执行主线

### 1.1 公开分层

公开调用链仍是：

```text
HipRuntime (C ABI / LD_PRELOAD)
  -> ModelRuntime (core/compat)
    -> ExecEngine
      -> FunctionalExecEngine / CycleExecEngine / ProgramObjectExecEngine
```

`ExecEngine` 不是与 `ModelRuntime` 并列的一层，而是 `ModelRuntime` 执行链的一部分。`src/runtime/exec_engine/launch_dispatcher.cpp` 是执行后端选择点。

### 1.2 Launch 选择流程

关键入口：

- `src/runtime/exec_engine/launch_request_validator.cpp`
- `src/runtime/exec_engine/launch_dispatcher.cpp`
- `src/utils/config/launch_request.h`

`LaunchRequest` 同时可能携带：

- `arch_name` / `arch_spec_override`
- `kernel`（已构造的 `ExecutableKernel`）
- `program_object`（`ProgramObject`，可能是 canonical asm，也可能是 encoded payload）
- `device_load`、`args`、`config`、`mode`

`ValidateAndPrepareLaunch` 的决策顺序：

1. 解析架构：`arch_spec_override` > `arch_name` > `program_object.metadata["arch"]` > 默认 `xcore1000`。
2. 从 `ArchRegistry` 取 `GpuArchSpec`；未知架构直接报错。
3. `use_program_object_payload = program_object != nullptr && program_object->has_encoded_payload()`。
4. 如果没有 encoded payload 且没有现成 kernel，则 `AsmParser{}.Parse(*program_object)`，把 `ProgramObject::assembly_text()` 解析成 `ExecutableKernel`。
5. 解析 kernel metadata（`ParseKernelLaunchMetadata`），校验 arch / entry / arg_count / shared memory / block size 等。

`DispatchLaunch` 的后端选择：

| 条件 | Functional | Cycle |
|---|---|---|
| 有 encoded payload | `ProgramObjectExecEngine` | `ProgramObjectExecEngine` |
| 无 encoded payload | `FunctionalExecEngine` | `CycleExecEngine` |

也就是说，项目当前其实有 **两条执行路径**：

- **Modeled path**：`ExecutableKernel` + 高层 `Opcode` + `SemanticHandler` -> `OpPlan`。
- **Encoded path**：GCN 机器码 -> `EncodedGcnInstruction` / `DecodedInstruction` -> mnemonic handler。

这两条路径共享 `GpuArchSpec`、`Mapper`、`WaveContext`、`MemorySystem`、trace、`ProgramCycleStats`，但在指令表示与语义层完全分开。

---

## 2. Modeled path：`Instruction` -> `OpPlan` -> 引擎

### 2.1 指令表示

`src/instruction/isa/instruction.h`：

```cpp
struct Instruction {
  Opcode opcode;
  uint32_t size_bytes = 4;
  std::vector<Operand> operands;
  DebugLoc debug_loc;
};
```

`Opcode` 是项目自定义的**高层语义 opcode**（约 100 个），不是 GCN/MAP500 原生 opcode：

- 标量：`SMov/SAdd/SSub/SMul/SAnd/SOr/SXor/SCmp*`
- 向量：`VMov/VAdd/VAddF32/VFmacF32/VMul/VMad*`
- 内存：`MLoadGlobal/MStoreGlobal/MLoadGlobalAddr/MStoreGlobalAddr/MLoadShared/MLoadPrivate/MLoadConst`
- 控制/同步：`BBranch/BIfSmask/BIfNoexec/SyncBarrier/SWaitCnt/BExit`
- 内置维度：`SysBlockIdxX/SysLocalIdX/...`

操作数 `Operand` 只区分：

- `RegisterFile::Scalar` / `RegisterFile::Vector`
- `Register/Range/Immediate/ArgumentIndex/BranchTarget`

这层表示不区分 GCN 的 `s/v/vcc/exec` 和 MAP500 的 `s/r/cmsk/xmsk/md`，只保留“标量寄存器 / 向量寄存器 / 立即数 / 分支目标”四种抽象。

### 2.2 语义计划 `OpPlan`

`src/execution/internal/plan/op_plan.h`：

```cpp
struct OpPlan {
  uint32_t issue_cycles;
  bool advance_pc, exit_wave, sync_barrier, sync_wave_barrier, wait_cnt;
  std::optional<uint64_t> branch_target;
  std::vector<ScalarWrite> scalar_writes;
  std::vector<VectorWrite> vector_writes;
  std::optional<std::bitset<64>> exec_write;
  std::optional<std::bitset<64>> cmask_write;
  std::optional<uint64_t> smask_write;
  std::optional<MemoryRequest> memory;
};
```

`SemanticHandlerRegistry::Build` 根据 `OpcodeExecutionInfo.family` 选择 handler：

- `Builtin/ScalarAlu/ScalarCompare/VectorAlu/VectorMemory/Mask/Branch/Sync/Special`
- handler 返回 `OpPlan`
- 引擎统一应用：`ApplyExecutionPlanRegisterWrites`、`ApplyExecutionPlanControlFlow`、memory completion、trace、stats

**关键点**：xcore1000 如果走 modeled path，扩展点是：

- 扩展 `Opcode` / `SemanticFamily` / handler
- 或在 xcore 前端把原生指令 **lowering** 到现有 opcode
- `OpPlan` 已支持标量/向量写、`exec/cmask/smask`、内存请求、分支、等待、barrier

### 2.3 Functional 执行

`src/execution/functional/functional_exec_engine.cpp`：

- 逐 wave -> 逐指令
- `Semantics::BuildPlan(instruction, wave, context)` 生成 `OpPlan`
- 应用寄存器写、控制流、内存请求
- 用 pending memory ops + `waitcnt` 状态机实现等待/恢复
- `st` 为确定性参考；`mt` 为 runnable wave 竞争

### 2.4 Cycle 执行

`src/execution/cycle/cycle_exec_engine.cpp` 是 tick 驱动的状态机：

- 初始化：`MaterializeBlocks`、`BuildPeuSlots`、resident block admission、wave generation/dispatch/launch
- 每个 cycle：
  1. `events.RunReady(cycle)`
  2. `FillDispatchWindow`
  3. 检查所有 wave 是否退出
  4. 对每个 PEU slot 构建 resident issue candidates
  5. `IssueScheduler::SelectIssueBundle`
  6. 执行选中 bundle，生成 `OpPlan`，累加成本/统计
  7. 推进 pending memory、waitcnt、barrier、stall
  8. `cycle++`

成本/策略输入：

- `GpuArchSpec::default_issue_cycles`
- `CycleResourceSpec`（resident blocks/slots、barrier slots、issue limits/policy、eligible wave selection）
- `LaunchTimingSpec`（wave generation/dispatch/launch、warp switch、arg load）
- `CacheModelSpec` / `SharedBankModelSpec`
- `IssueCycleClassOverridesSpec` / `IssueCycleOpOverridesSpec`
- `ProgramCycleStatsConfig`（tensor 16、shared 24、scalar 128、global 1024 等默认成本）

issue 分类：

- `ArchitecturalIssueType`：Branch / ScalarAluOrMemory / VectorAlu / VectorMemory / LocalDataShare / GlobalDataShareOrExport / Special
- `ExecutedStepClass`：ScalarAlu / ScalarMem / VectorAlu / VectorMem / Branch / Sync / Tensor / Other
- modeled 路径由 `Opcode` 推导；encoded 路径由 GCN `EncodedInstructionDescriptor` 推导

xcore1000 要做的不是重写 cycle 引擎，而是：

- 为 MAP500 mnemonic 提供正确的 issue type / step class
- 提供正确的 issue cycles、latency、pipe 资源限制
- 用实机 trace 校准这些参数

---

## 3. Encoded path：GCN 二进制加载与执行

### 3.1 加载链

`src/program/loader/code_object_builder.cpp`：

```text
host binary / .o
  -> MaterializeDeviceCodeObject
       - readelf -h 判断 AMDGPU ELF
       - 否则 .hip_fatbin + clang-offload-bundler 解包 amdgcn-amd-amdhsa
  -> readelf -Ws 取 symbol
  -> readelf --notes / llvm-readelf --notes 取 kernel metadata
  -> .rodata 取 kernel descriptor
  -> .text 按 symbol 切出 kernel code slice
  -> InstructionArrayParser::ParseRaw / Decode
  -> llvm-mc --disassemble 反汇编并绑定 asm_text
  -> ProgramObject{code_bytes, EncodedGcnInstruction, DecodedInstruction, InstructionObject}
```

外部工具封装在 `ExternalToolExecutor`：

- `readelf` / `llvm-readelf` / `llvm-readobj`
- `llvm-objcopy --dump-section`
- `clang-offload-bundler --list/--unbundle`
- `llvm-mc --disassemble --triple=amdgcn-amd-amdhsa --mcpu=gfx90a`

对 xcore1000 的直接启示：

- `elf64-metaxgpu` 的 `.text` 切片、symbol、`.note` 元数据完全可以用同类外部工具链实现
- 但 tool 换成 `mxobjdump-open` / `llvm-objdump-open`（target `mxc`），triple 换成 `maca-mxc-metax-macahca--xcore1000`

### 3.2 GCN 解码与语义

- `EncodedGcnInstFormatClass`：Sop2/Sopk/Sop1/Sopc/Sopp/Smrd/Smem/Vop*/Ds/Flat/Mubuf/Mtbuf/Mimg/Exp
- `EncodedGcnEncodingDef` + generated full opcode table + DB lookup
- `DecodedInstruction` 包含 GCN layout union、`GcnOperandInfo`、`EncodedGcnInstFormatClass`
- `EncodedSemanticHandlerRegistry` 按 mnemonic / generated semantic_family 找 handler
- handlers 假设 GCN 的 `wave.sgpr/vgpr/vcc/exec`、`EncodedWaveContext`

**这些类型从命名到字段都是 GCN-specific**，不适合直接塞入 MAP500 的 `s/r/cmsk/xmsk/md` 与 8 字节 encoding。

---

## 4. 共享状态与架构模型

### 4.1 `GpuArchSpec`

`src/gpu_arch/device/gpu_arch_spec.h`：

- 拓扑：`dpc_count`、`ap_per_dpc`、`peu_per_ap`、`wave_size`
- wave slot：`max_resident_waves_per_peu`、`max_issuable_waves_per_peu`
- 寄存器：`vgpr/sgpr/agpr_count_per_peu` + allocation granule
- 内存：shared/private per wave、shared per block/multiprocessor、barrier slots
- latency：shared/scalar/private load/store、store multiplier
- cache/shared bank
- `LaunchTimingSpec`、`IssueCycle*OverridesSpec`、`CycleResourceSpec`

`xcore1000` 配置已经与实机一致：

- 104 AP = 8 DPC × 13 AP/DPC
- 4 PEU/AP = 416 PEU
- wave64
- 8 resident / 4 issuable waves per PEU
- VGPR 512、SGPR 800、AGPR 256 per PEU
- shared 64 KiB/AP，2 resident blocks/AP，16 barrier slots/AP

### 4.2 `WaveContext`

`src/state/wave/wave_runtime_state.h`：

- block/wave/ap/peu/dpc id、pc、thread_count
- `exec` / `cmask` / `smask`（均 64 lane）
- pending global/shared/private/scalar-buffer memory ops
- run_state / wait_reason / barrier_generation
- `SGPRFile`（64-bit × N）、`VGPRFile` / `AGPRFile`（64-bit × 64 lanes × N）

映射到 MAP500 时：

| MAP500 | 现有模型 |
|---|---|
| `s0..s103` | `SGPRFile` |
| `r0..r255` | `VGPRFile`（每 lane 一份） |
| `cmsk` | `wave.cmask` |
| `xmsk` | 可映射到 `wave.exec`，或新增独立 mask |
| `smsk` | `wave.smask` bit0 |
| `md` | 无对应字段，需要新增 |
| `pred_reg` / predicate operand | 无对应字段，需要新增/用 xmsk 代替 |
| `prvt_lo/hi`、`t0..t15` | 无对应字段 |

### 4.3 内存

`MemorySystem` 是 8 个独立 pool 的字节数组：

```text
Global / Constant / Shared / Private / Managed / Kernarg / Code / RawData
```

每个 pool 有固定基址（`MemoryPoolBase`），地址空间通过 `uint64_t addr` 直接索引。

`MemoryRequest` 已表达：

- space（global/shared/private/constant）
- kind（load/store/atomic）
- lane access、offset、size
- dst/src register

MAP500 的访存：

- `GVM`：`SADDR`（可选 scalar base）+ `ADDR`（32/48-bit offset 或地址）+ `OFFSET` + `DATA`
- `BSM`：shared offset/address/data
- `LDU`：scalar data memory，`SBASE[2] + signed 21-bit byte offset`

都可以映射到现有 `MemoryRequest`，但需要新增地址计算与 LDU 多 dword 写回。

### 4.4 启动 ABI

当前 GCN ABI 由 `KernelLaunchMetadata` / `KernelArgLayoutEntry` / `KernelHiddenArgLayoutEntry` 驱动：

- `arg_layout`、`hidden_arg_layout`、`kernarg_segment_size`
- `group_segment_fixed_size`、`private_segment_fixed_size`
- `sgpr_count/vgpr_count/agpr_count/wavefront_size`
- wave 初始 SGPR/VGPR 由 descriptor + metadata 装载

xcore1000 需要一套 **MAP500 launch ABI**：

- `.macahca_kernel` 元数据：`streg_count`、`mtreg_count`、`max_block_size`、`kernarg_size`、`block_id_x_on`、`kernarg_segm_ptr_on`、`dispatch_ptr_on` 等
- 从 vecadd 实机汇编推断的入口约定：
  - `s0/s1` → dispatch pointer（读 blockDim/gridDim）
  - `s2/s3` → kernarg pointer
  - `s6` → block idx x
  - `r0` → thread idx x
- `.metaxgpu_metadata` 中的 `kernarg_size_bytes`、`arg_offset_bytes`、`arg_param_pass`、`hidden_*` 需要映射到 `KernelLaunchMetadata` 或新的 `XcoreKernelMetadata`
- `BuildKernargImage` 可以复用，但需要 MAP500 的 `arg_layout` 解析

---

## 5. xcore1000 已落地部分

### 5.1 代际与架构谱系

`src/gpu_arch/xcore/`：

- `XcoreGeneration`：xcore1000 / xcore1500 / xcore1600 / xcore2500
- `XcoreArchProfile`：canonical name、aliases、supported、ISA 名称/版本、arch config、`MetaXComputeProfile`
- 仅 xcore1000 支持；xcore1500/C600、xcore1600/C600U、xcore2500/C700 注册为 `supported=false`
- `c500` 是 xcore1000 市场别名；旧模型名已全部收口为 `xcore1000`

### 5.2 Golden ISA 数据层

- `tools/xcore_isa/extract_map500_isa.py`
- `configs/isa/xcore1000/map500_isa_v1.5.json`
- `src/instruction/decode/xcore/internal/generated_xcore1000_isa_table.{h,cpp}`
- `src/instruction/decode/xcore/xcore_isa_table.{h,cpp}`

已覆盖：

- 572 条指令、11 种 encoding
- 字段位宽、操作数语法、伪代码、operand grammar、MMA layout
- 字段值表（例如 `SSRC0` 的 0-103=s 寄存器、128=0、129-192=1..64、251=cmskz 等）
- `--check` 保证生成物与 Excel 一致

---

## 6. xcore1000 适配缺口

| 能力 | 现状 | xcore1000 需要 | 建议落点 |
|---|---|---|---|
| 架构配置 | **已完成** | xcore1000/c500 别名，104 AP/416 PEU | `configs/gpu_arch/xcore1000.json`、`ArchRegistry` |
| ISA 表 | **已完成** | 572/11 + 字段/伪代码 | `instruction/decode/xcore` |
| ISA 字段值表 | JSON 有，C++ 表未生成 | 源寄存器/立即数/内联常量解码 | 扩展 generator 生成 `XcoreSourceCodeDef` |
| 二进制容器 | 缺 | `elf64-metaxgpu`、`.text`/`.note`/`.rodata`、host bundle | 新增 `XcoreElfLoader` |
| 反汇编对照 | 缺 | `mxobjdump-open` / `llvm-objdump-open` 验证 | loader/tool 适配 |
| 指令解码 | 缺 | encoding/opcode/operand/modifier/SHFL | `XcoreInstructionDecoder` |
| 指令表示 | 缺 | s/r/cmsk/xmsk/md/literal/predicate | 新增 `XcoreDecodedInstruction` |
| 语义执行 | 缺 | vecadd 子集 -> 全 ISA | lowering 到 modeled opcode + 新 opcode |
| 启动 ABI | 缺 | `.macahca_kernel`、kernarg/dispatch/block/thread | `XcoreKernelMetadata` + wave init |
| 内存地址 | 部分 | LDU/GVM/BSM 地址计算 | `MemoryRequest` + 新语义 |
| mask/条件 | 部分 | cmsk/xmsk/smsk/pred | 扩展 `WaveContext` / `OpPlan` |
| issue/cycle 分类 | 部分 | STE/MTE/GVM/BSM/LDU/MMA pipe | 扩展 `ArchitecturalIssueType` 映射 |
| 实机校准 | 缺 | cycle-trace-ng / 时钟 / compute profile | `MetaXComputeProfile` + 校准实验 |

### 6.1 关键架构判断

**不建议**把 MAP500 直接塞进现有 GCN encoded 类型：

- `EncodedGcnInstFormatClass`、`GcnInstLayout`、`GcnOperandInfo`、`DecodedInstruction` 都带死 GCN 语义
- `ProgramObject` 的 `AmdgpuKernelDescriptor` / `EncodedGcnInstruction` 同样是 GCN-specific
- 强行复用会让后续 xcore1500/xcore1600/xcore2500 的 ISA 差异继续堆在 GCN 类型上

**建议**采用“独立 xcore 前端 + lowering 到 modeled 引擎”的垂直切片：

```text
elf64-metaxgpu
  -> XcoreElfLoader
    -> XcoreInstructionDecoder (table-driven, per-generation)
      -> XcoreDecodedInstruction (s/r/cmsk/xmsk/md/pred/literal)
        -> XcoreLowering
          -> modeled Instruction/Opcode (+ 少量新 Opcode)
            -> FunctionalExecEngine / CycleExecEngine
```

优点：

- 复用现有 functional/cycle、memory、trace、occupancy、stats
- 不污染 GCN encoded 路径
- 代际扩展点清晰：新增 ISA 表 + 解码器 + lowering 规则
- 可以先用 vecadd 子集闭环，再逐步扩大到共享内存、atomic、MMA

代价：

- 需要设计 `XcoreDecodedInstruction` 和 lowering 映射
- 需要新增少量 `Opcode`（LDU、ARRIVE、xmsk mask 操作、mask compare、predicate 等）

后续若需要“完全保真的 encoded 执行”，再考虑把 `ProgramObjectExecEngine` 抽象成通用 encoded instruction 接口；第一阶段不做。

---

## 7. VecAdd 垂直切片：逐条映射

实机 `vecadd` 来自 `~/test/a_device.s` / `llvm-objdump-open -d`：

- 200 字节，24 条 8 字节指令
- `.macahca_kernel`：`streg_count=12`、`mtreg_count=8`、`max_block_size=512`、`kernarg_size=112`
- `user_streg_count=6`，`block_id_x_on=1`，`kernarg_segm_ptr_on=1`，`dispatch_ptr_on=1`

| 地址 | 指令 | 现有可复用 | 需要新增 |
|---|---|---|---|
| 0x1100 | `ldu_b32 s0, s0, 0x4` | `MLoadConst` 思路 | `XcoreLduB32`（base pair + signed offset） |
| 0x1108 | `ldu_b32 s1, s2, 0x18` | 同上 | 同上 |
| 0x1110 | `and_b32 r0, 0x3ff, r0` | `VAnd` | literal + vector src 解码 |
| 0x1118 | `arrive slcnt(0)` | `SWaitCnt` | `XcoreArrive`（scalar/global/bsm count） |
| 0x1120 | `sand_b32 s0, 0xffff, s0` | `SAnd` | 无 |
| 0x1128 | `smul_i32 s0, s6, s0` | `SMul` | 无 |
| 0x1130 | `add_u32 r0, s0, r0` | `VAdd`（scalar broadcast） | 无 |
| 0x1138 | `cmp_lt_i32 s0, r0, s1` | `VCmpLtCmask` 思路 | 写 64-bit mask 到 s pair 的 compare op |
| 0x1140 | `snop 3` | 无 | `XcoreNop`（8 字节，可计数） |
| 0x1148 | `and_xmsk s4, s0` | `MaskSaveExec` + `MaskAndExecCmask` 思路 | `MaskSaveAndXmsk`（写 s pair，更新 exec/xmsk/smask） |
| 0x1150 | `snop 0` | 无 | `XcoreNop` |
| 0x1158 | `bra_xmskz LBB2_2` | `BIfNoexec` | 无（exec==0） |
| 0x1160 | `ldu_b256 s0, s2, 0x0` | `MLoadConst` | `XcoreLduB256`（8 个 scalar dword） |
| 0x1168 | `arrive slcnt(0)` | `SWaitCnt` | `XcoreArrive` |
| 0x1170 | `mad_i32 r6, r0, 4, s0` | `VMadU64U32` | 确认 32×32+64 语义与 cmsk_out |
| 0x1178 | `mad_i32 r4, r0, 4, s2` | 同上 | 同上 |
| 0x1180 | `mad_i32 r2, r0, 4, s4` | 同上 | 同上 |
| 0x1188 | `ldg_b32 r1, r6, 0x0` | `MLoadGlobalAddr` | GVM SADDR/ADDR/OFFSET 解码 |
| 0x1190 | `ldg_b32 r0, r4, 0x0` | 同上 | 同上 |
| 0x1198 | `arrive gvmcnt(0)` | `SWaitCnt(global=0)` | `XcoreArrive` |
| 0x11a0 | `add_f32 r0, r1, r0` | `VAddF32` | 无 |
| 0x11a8 | `snop 1` | 无 | `XcoreNop` |
| 0x11b0 | `stg_b32 r2, 0x0, r0` | `MStoreGlobalAddr` | GVM 解码 + `devc` 忽略/建模 |
| 0x11b8 | `snop 2` | 无 | `XcoreNop` |
| 0x11c0 | `endk` | `BExit` | 无 |

结论：vecadd 的 24 条指令里，大约一半可以直接映射到现有 modeled opcode；剩余集中在 4 类：

1. LDU（scalar/constant 多 dword 读）
2. ARRIVE（MAP500 的 scoreboard 等待）
3. xmsk 相关的 mask compare/save/and
4. GVM 的地址/offset 解码

---

## 8. Cycle 校准接口分析

### 8.1 现有可调参数

`GpuArchSpec` / `CycleTimingConfig` 已经提供：

- `default_issue_cycles`（当前 4）
- `IssueCycleClassOverridesSpec`（scalar/vector/scalar-memory/vector-memory/branch/sync/mask）
- `IssueCycleOpOverridesSpec`（waitcnt、buffer load/store、ds read/write、atomic）
- `IssueLimits` + `ArchitecturalIssuePolicy`（7 类 issue type、group limits、eligible wave selection）
- `LaunchTimingSpec`（wave generation 128、dispatch 256、launch、warp switch、arg load）
- `CacheModelSpec`（L1 8、L2 20、DRAM 40、line 64）
- `SharedBankModelSpec`
- `ProgramCycleStatsConfig`（tensor 16、shared 24、scalar 128、global 1024、private 1024）

### 8.2 MAP500 需要的映射

| MAP500 家族 | 现有 issue type | 备注 |
|---|---|---|
| STE1 / STE2A / STE2B | `ScalarAluOrMemory` 或 `Branch`/`Special` | 标量 ALU、比较、分支、barrier、arrive |
| MTE1 / MTE2A / MTE2C / MTE3 | `VectorAlu` | 向量 ALU、转换、MMA |
| MTE2B | `VectorAlu` | 比较，写 cmsk |
| GVM | `VectorMemory`（global） | 需与 LDS 区分 |
| BSM | `LocalDataShare` | shared load/store/atomic |
| LDU | `ScalarAluOrMemory` / scalar memory | 独立 scalar load pipe |
| SHFL | `VectorAlu` / special | 附加 dword |
| BARRIER / ARRIVE | `Special` / sync | 需要 stall taxonomy |

### 8.3 校准数据源

| 数据 | 工具 |
|---|---|
| 设备拓扑/时钟/显存/cacheline | `macainfo`、`mx-smi` |
| 指令级时间轴、wave start/end、arrival、stall | `/opt/maca/bin/cycle-trace-ng`（`--format json`，tokens: inst_pc/inst_type/timestamp/wave_start/wave_end/arrival/event/isu_starve_type） |
| kernel 资源、寄存器压力、occupancy | `maca_kernel_doctor`（`~/maca_kernel_doctor`） |
| 各代算力峰值、带宽、MMA 参数 | tilefoundry / maca-device-calibration 经验数据；填入 `MetaXComputeProfile` 的 optional 字段 |
| 端到端计时 | `mxvs` / `mcTracer` / `mcProfiler`（按需） |

### 8.4 校准原则

- 先锁定 **功能正确性**（vecadd 输出逐元素一致），再校准 cycle。
- cycle 仍然只是模型时间；文档必须区分 modeled cycle 与物理时间。
- 校准顺序建议：
  1. vecadd baseline：真实 cycle-trace-ng 总 cycle vs 模型 cycle
  2. 单指令微基准：STE ALU、MTE ALU、GVM load/store、BSM、LDU、BARRIER、ARRIVE
  3. 依赖链/延迟：load->use、shared->barrier、MMA 吞吐
  4. 多 wave/多 block：issue policy、resident limits、wave generation/dispatch
  5. 用 fma-loop / shared reduction / softmax 验证趋势
- 参数只从实测和公开/内部工具数据填入；未知字段保持 optional 为空。

---

## 9. 风险与待确认问题

1. **ELF metadata 来源**：`.note` 中的 `.metaxgpu_metadata` YAML、`.rodata` 的 `.kd` descriptor、`.macahca_kernel` 指令，三者谁是权威？需要一次专门的二进制检查。
2. **指令长度**：基础 8 字节；`SHFL` 作为附加 dword 何时出现、如何判定总长度，需要从反汇编/编码验证。
3. **S0SEL=2**：shuffle 语义；MTE1/MTE2A/MTE2B 的 SHFL 扩展需要单独建模。
4. **predicate**：`pred_reg:s18` 与 `cmsk/xmsk` 的关系；是否需要独立 predicate 状态。
5. **kernarg/dispatch 指针**：`s0/s1`、`s2/s3` 的具体分配需要更多样例确认（vecadd 只是单一样本）。
6. **多 kernel module**：symbol 选择、kernel 名、多个 `.text` section。
7. **cycle-trace-ng 权限**：DPG/token 采集可能需要 root 或特定驱动配置；需要在实机上验证。
8. **xcore1500/1600/2500**：只保留接口，不得用 xcore1000 的 ISA 表/算力参数替代。

---

## 10. 结论

- 当前模型的 **架构规格层** 已经与 C500 对齐，`xcore1000` 只差 ISA 与执行前端。
- 现有 **modeled path** 是复用价值最高的落点：`OpPlan` 已覆盖寄存器写、mask、内存、分支、等待；xcore1000 通过 lowering 接入，新增 opcode 数量可控。
- 现有 **encoded path** 的 GCN 类型不可直接复用；xcore1000 应新增独立的 `instruction/decode/xcore` 前端。
- 第一闭环应锁定 vecadd 的 24 条指令、启动 ABI 和 LDU/GVM/ARRIVE/mask 四类语义；验证通过后再扩展到 BSM/atomic/MMA，最后用 cycle-trace-ng 做分段校准。
