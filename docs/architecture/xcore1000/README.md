# MetaX xcore1000 / C500 / MAP500

本文档记录 `gpu_model` 对 MetaX xcore 架构族的适配状态与接口边界。

当前只实现 **xcore1000 (C500 / MAP500)**；其余代际只保留接口，不注册伪造的 ISA 表或 `GpuArchSpec`。

## 1. 代际与支持矩阵

| Generation | Market | ISA | 状态 |
|---|---|---|---|
| `xcore1000` | C500 | MAP500 v1.5 | 已支持（架构配置 + Golden ISA 表） |
| `xcore1500` | C600 | — | 预留接口，未支持 |
| `xcore1600` | C600U | — | 预留接口，未支持 |
| `xcore2500` | C700 | — | 预留接口，未支持 |

市场别名：

- `c500` → `xcore1000`
- `c600` → `xcore1500`
- `c600u` → `xcore1600`
- `c700` → `xcore2500`

代码入口：

- `src/gpu_arch/xcore/xcore_generation.h` — `XcoreGeneration`
- `src/gpu_arch/xcore/xcore_arch_profile.h/.cpp` — `XcoreArchProfile`、`MetaXComputeProfile`
- `src/instruction/decode/xcore/xcore_isa_table.h/.cpp` — 按代际查找 ISA 表

不支持代际的查询行为是确定的：

- `FindXcoreArchProfile("c600")` 返回 profile，但 `supported == false`
- `LoadXcoreArchSpec("c600")` 返回 `nullptr`
- `FindXcoreIsaTable(XcoreGeneration::Xcore1500)` 返回 `nullptr`

后续新增代际时，只需增加 ISA 表和 profile 条目，不改变调用方接口。

## 2. C500 实测设备事实

来源：`macainfo` / `mx-smi`（2026-11-28，4 张 MetaX C500）：

- Name: `XCORE1000`；Market: `MetaX C500`；Vendor: `METAX`
- 104 AP = 8 DPC × 13 AP/DPC；4 PEU/AP；416 PEU
- 1600 MHz；64 GiB；128 B cacheline
- MACA 3.0.1465.20261104；driver 3.8.23；mxcc 1.0.0（LLVM target `mxc`）

这些拓扑参数与 `configs/gpu_arch/xcore1000.json` 一致，因此 `xcore1000` 与 `c500` 共享同一份 `GpuArchSpec`。

`MetaXComputeProfile` 中预留了 FP32/FP16/BF16/INT8/FP8 峰值与 HBM 带宽字段；这些字段必须来自 `maca_kernel_doctor`、tilefoundry 或实测校准，不得用猜测值填充。

## 3. MAP500 Golden ISA

Golden 来源：本目录下的 `map500_ISA_golden_v1.5.xlsx`。

结构：

- 572 条指令，11 种 encoding：`STE1(0)`、`STE2A(1)`、`STE2B(2)`、`LDU(4)`、`MTE1(5)`、`MTE2A(6)`、`MTE2B(7)`、`MTE2C(8)`、`MTE3(9)`、`BSM(11)`、`GVM(12)`
- `SHFL` 是附加 dword，可跟在部分 MTE 指令之后，不是独立 primary encoding
- 基础指令为 8 字节；encoding 在 `[3:0]`，opcode 在 `[12:4]`
- 操作数包括 `s0..s103`（single-thread）、`r0..r255`（multi-thread）、`cmsk/xmsk/md`、literal
- 每条指令都带操作数语法和伪代码，可直接作为语义实现依据

生成物：

- `configs/isa/xcore1000/map500_isa_v1.5.json` — 完整结构化 ISA 数据（字段位宽、字段值表、操作数语法、伪代码、opcode range、MMA layout、覆盖统计）
- `configs/isa/xcore1000/map500_isa_coverage.json` — 覆盖报告（逐 encoding 数量/opcode 范围/位覆盖/重复 opcode/语义分类统计）
- `configs/isa/xcore1000/map500_isa_index.csv` — 逐指令扁平索引
- `src/instruction/decode/xcore/internal/generated_xcore1000_isa_table.{h,cpp}` — C++ 查表数据（含语义分类、GVM segment、字段值表、opcode range）
- `docs/architecture/xcore1000/isa/` — 可读参考：[README](./isa/README.md)、逐 encoding 文档、`opcode-classification.md`（完整 opcode/operand 分类）、`encodings.md`、`operands.md`、`mma.md` 与 MMA layout 图片

覆盖结论：

- 572 条指令全部有 syntax 和 pseudocode
- 11 种 encoding 的 64 位字段均被完整覆盖，无未定义 bit
- 31 个重复 opcode 组全部位于 GVM，可由 `SEG[28:27]` 区分（generic/private/global）
- 12 个语义族：ScalarAlu/ScalarCompare/ScalarMemory/VectorAlu/VectorCompare/VectorMemory/LocalDataShare/Mask/Branch/Sync/Special/Tensor
- opcode 细分类：26 个 category、0 条 unclassified；556/572 条指令有结构化 operand schema（1697 个 operand）；含 operation、数据类型、宽度、memory segment、atomic/branch/sync/tensor/conversion/compare 标志
- 详细分类见 [isa/opcode-classification.md](./isa/opcode-classification.md)
- 7 个 MMA layout 名称；其中 5 个带布局图（共 10 张），BF16/TF64 复用对应 F16/F64 布局
- `SHFL` 是 MTE1/MTE2A/MTE2B 后可跟的附加 dword；基础指令 8 字节，带 SHFL 时 16 字节
- 原生 decoder 已覆盖全部 572 个 golden opcode（`DecodeCoverageTest`）：每条指令返回完整 `XcoreInstructionDef` / `XcoreOpcodeInfoDef` 元数据；GVM 按 `SEG[28:27]` 消除同 opcode 歧义，MTE1/MTE2A/MTE2B 的 `S0SEL=2` 会解析后续 SHFL dword
- 原生 Machine 执行：全部 572 个 golden opcode 均有执行路径（`ExecutionCoverageTest` 逐条探测，无 unsupported）；覆盖 scalar/vector ALU、compare/mask、conversion/rounding/unary math、bitfield、fused ops、division、MMA、8/16/32/64/96/128/256-bit LDU/BSM/GVM load/store、16/32/64-bit atomics、branch/control。MMA layout、division 边界与少数硬件特殊语义按功能模型近似实现，后续需按硬件文档/实测继续校准；当前全部 xcore examples 通过
- 操作数覆盖：`OperandCoverageTest` 对全部 572 条指令生成 `streg` / `mtreg` / `inline` / `const` / `shuffle` 变体，逐条校验解码并经 Machine 单指令执行；`GenericExecutionTest` 对 MTREG、STREG、INLINE、CONST、SHFL mirror 模式做带结果断言的实际执行校验
- mxcc 端到端：`examples/common/run_mxcc_pipeline.sh` 用真实 `mxcc` 编译 5 个基础程序并在 C500 上运行验证，再提取 device `.text` 交给功能模型执行 4 个 kernel（全部 PASS）
- 示例兼容：`examples/01-15` 已全部转换为 MACA `.cu` 并用 `mxcc` 在 C500 执行；`examples/01-04` 已通过 `MacaRuntime -> ModelRuntime -> ExecEngine -> XcoreFunctionalExecEngine` 在功能模型中生成 `st`/`mt`/`cycle` 三套 `stdout.txt`/`trace.txt`/`trace.jsonl`/`timeline.perfetto.json`/`launch_summary.txt`，不再直接调用 `xcore::Machine`

生成与校验：

```bash
python3 tools/xcore_isa/extract_map500_isa.py
python3 tools/xcore_isa/extract_map500_isa.py --check
```

不要手工修改生成物；更换 golden workbook 后重新运行生成脚本。后续代际应生成自己的 `generated_xcoreNNNN_isa_table` 并在 `FindXcoreIsaTable` 中注册。

## 4. 启动 ABI 与工具链事实

来自真实 `mxcc` 输出（`~/test/a.s`、`~/test/a_device.s` 的 vecadd）：

- `.macahca_kernel`（`.note` 中的 MetaX MessagePack）给出 `macahca.version`，以及每个 kernel 的 `streg_count`、`mtreg_count`、`max_block_size`、`kernarg_size/align`、`share_memory_size`、`private_memory_size`、`dcompcapab`、`kd_symbol` 和完整参数表（可见参数 + `hidden_*` 参数）
- `.kd` descriptor（`.rodata` 中 `<kernel>.kd` 符号，64 字节）就是 `mql_packet.hpp` 的 `kernel_object_t`：`+0x10` 为相对 descriptor 的 kernel entry 偏移；`+0x30`/`+0x34` 为 `compute_pgm_rsrc1/2`；`+0x38` 为 `enable_setup_of_stregs`（bit1=dispatch_ptr、bit3=kernarg_segment_ptr 等）；`+0x3c` 为 `comp_resource_limits`（bits[9:0]=waves_per_dpc_limit=416，bits[14:10]=workgroups_per_ap=16）。resource2 bits[23:15] 是静态 BSM 分配（512 B 粒度向上取整：256→1、512→1、1024→2、1088→3）
- 指针 STReg 按 `enable_setup_of_stregs` 的 bit 顺序成对分配：dispatch→`s0:s1`、kernarg→`s2:s3`；只有 kernarg 时它在 `s0:s1`（sm_copy/transpose_shared），两者都有时 dispatch 在 s0、kernarg 在 s2（vecadd 等）。`WGID.x/y/z` 固定在 `s[user_streg_count]` 起的 3 个寄存器
- thread id 在 `r0` 中按 10-bit 字段打包：`x | y<<10 | z<<20`（kernel 用 `and 0x3ff` / `bfe 10,10` 解包）；wave 内 lane 仍按线性 tid 排列
- dispatch 块是 HSA 风格的 64 B packet：`+0x4` 起 u16 `workgroup_size_x/y/z` + reserved；`+0x0c` 起 u32 `grid_size_x/y/z`，**单位是 work-item 总数（gridDim × blockDim）**；`+0x18` private segment size、`+0x1c` group segment size、`+0x28` kernarg 地址（kernel 用 `ldu_b32 s0, s0, 0x4` 读 blockDim，`ldu_b32 s0, s0, 0xc` 读总线程数）
- `.mcfb` 是 Clang offload bundle：magic `__CLANG_OFFLOAD_BUNDLE__` + u64 entry 数 + 每项 `{u64 offset, u64 size, u64 triple_len, triple_bytes}`（无 padding）；选取 `maca-mxc-metax-macahca--map500`（非 `-bc`）条目即为 `elf64-metaxgpu`。`MacaDeviceImageLoader` 已直接支持
- `enable_setup_of_stregs` 目前见过的组合：`0x0a`=dispatch+kernarg、`0x08`=kernarg、`0x2a`=dispatch+kernarg+flat_private_init（bit5 也按成对 STReg 占位；模型用 0 基址）
- mask 寄存器别名：`s104/s105 = smsk`、`s106/s107 = cmsk`、`s124/s125 = xmsk`；反汇编只打印基名（如 `s2`），寄存器宽度由指令规则决定（B64 操作数即 `sN:sN+1` 对）
- mxcc host 可执行文件把 device 代码放进 `.mc_fatbin`（Clang offload bundle），`.mcFatBinSegment` 的 wrapper（magic `ACAM`、version、image 指针）由构造器传给 `__mcRegisterFatBinary`；随后 `__mcRegisterFunction(handle, host_stub, device_name, ...)` 建立 stub→kernel 映射，`__mcRegisterVar` 注册 device globals
- `<<<>>>` lowering：`__mcPushCallConfiguration(grid, block, shared, stream)` → host stub `__device_stub__*` → `__mcPopCallConfiguration` → `mcLaunchKernel(stub, grid, block, args, shared, stream)`
- `libmccompiler.so` 也导出 `__mcRegister*` 钩子；模型 shim 需要以 `LD_PRELOAD` 方式优先接管这些符号
- 16-bit 指令的反汇编会标 `_lo/_hi` 半寄存器，但当前 decoder 未暴露该选择位；模型里 16-bit 写按低半处理，并把 `add_u16 <dst>, 0, 0` 视为高半清零惯用式（待补完整 half 建模）
- 条件执行使用 `cmsk/xmsk`，同步使用 `arrive slcnt(...)/gvmcnt(...)`，结束使用 `endk`
- vecadd 共 ~24 条指令、200 字节，是最小可用的功能验证闭环

设备码提取与反汇编：

```bash
mxobjdump-open --extract-elf <host.out>
llvm-objdump-open -d <extracted-device-elf>
mxobjdump-open --print-code --print-instruction-encoding <host.out>
```

`llvm-objdump-open` 的 target 为 `mxc`，输出格式为 `elf64-metaxgpu`。

## 5. 维护约束

- 指令定义只以 golden Excel 为准；生成表是派生数据。
- 未支持的代际不得注册 `GpuArchSpec` 或 ISA 表，查询必须显式返回 unsupported。
- 设备/算力参数必须记录来源（macainfo、mx-smi、maca_kernel_doctor、tilefoundry、实测校准），未知字段保持为空。

## 6. LLVM MetaXGPU backend 交叉核对（仅 xcore1000）

来源：MetaXGPU LLVM 后端的 `llvm/lib/Target/MetaXGPU`。本仓库只提取 **xcore1000**；`xcore1500`、`xcore1600`、`xcore2500` 的字段留空，不写入任何推测数据。

生成物：

- `configs/isa/xcore1000/metaxgpu_backend.json` — 后端指令表、编码 summary、微架构参数、调度模型、异步计数器和 golden ISA 交叉核对
- `configs/isa/xcore1000/metaxgpu_backend_isa.csv` — 合并后的逐指令扁平列表（600 行 = 570 条两边共有 + 28 条仅 LLVM + 2 条仅 Excel）
- `docs/architecture/xcore1000/llvm-metaxgpu-backend.md` — 可读报告
- `tools/xcore_isa/extract_metaxgpu_backend.py` — 提取脚本

```bash
python3 tools/xcore_isa/extract_metaxgpu_backend.py
python3 tools/xcore_isa/extract_metaxgpu_backend.py --check
```

ISA 交叉核对结论：

- Golden workbook 572 条，LLVM xcore1000 598 个 mnemonic，570 条交集；570 条共有指令的 opcode **全部一致**（0 mismatch）
- 28 条仅 LLVM：MTE1 的 `CVT_F32TOTF32`/`CVT_F32TOBF16`/`CVT_PK_F8TOF16`/`CVT_PK_BF8TOF16`、MTE2A 的 12 条 `CVT_PK4_*`、MTE3 的 11 条 MMA/FMA（含 BF16/F8/BF8/TF32/TF64）、STE1 的 `KILL_MX`
- 2 条仅 workbook：`KILL`（LLVM 侧改名为 `KILL_MX`）、`INV_KL1`（LLVM 只在 xcore2000 定义）
- 11 种 encoding 的 ID、opcode 位段和指令宽度与 golden workbook 一致；GVM 重复 opcode 由 `SEG[28:27]` 区分，MTE3 的重复 opcode 是汇编别名

微架构参数（xcore1000）：

- warp 64；shared memory 64 KiB/AP；max warps/PEU = 8；PEU/AP = 4；barriers/AP = 16；block size 1..1024（默认 512）
- STReg（scalar）：104 个可寻址、800 个物理寄存器、分配粒度 16、额外保留 4、trap 保留 16
- MTReg（vector）：256 个可寻址、512 个物理寄存器、分配粒度 8
- private memory 512 KiB/thread（32 MiB/warp）；BSM 分配粒度 512 B；xmsk/cmsk 均为 64 位
- 异步计数器：`SLCNT`（LDU）、`BSMCNT`（shared）、`GVMCNT`（global/private/generic）、`EXPCNT`（export）、`ASYNC`

调度模型（LLVM cost model，**不是硬件实测周期**）：

- `IssueWidth=1`；buffer：branch 1、export 7、GVM arrive 63、BSM arrive 15、scalar arrive 1
- latency：branch 5、export 4、SALU 1、SCMP 2、VCMP 4、VALU 1、VMEM 120、SMEM 6、BSM 5、barrier 500
- cycle 校准只能把这些值当作排序种子，不能直接当成 C500 物理周期

与 `configs/gpu_arch/xcore1000.json` 的交叉核对：

- 一致：warp size、shared memory、resident waves/PEU、barrier slots、STReg/MTReg 物理总数
- 一致：模型 MTREG 分配粒度 8、STREG 分配粒度 16，与 LLVM MTReg/STReg 粒度一致（2026-11-29 对齐）
- `max_resident_blocks_per_ap=32` 是 AP 的硬件 block 槽上限；LLVM 公式随 block size
  变化（64/512/1024 threads → 32/4/2）。occupancy 计算再用每 AP 的 16 个 barrier
  buffer 封顶 block 数，并用 `max_waves_per_peu*peu_per_ap` 作为 AP 的 32 个 wave 槽：
  64-thread 单 wave block → 16 blocks / 16 waves（4 waves/PEU，50%）。
- 发射窗口结论（2026-11-29 源码 + 实测审计）：xcore1000 **不支持** GCN 式“每
  窗口 5 个不同单元各发一条”。LLVM `IssueWidth=1` / hazard
  `atIssueLimit()==true`（每 cycle 一条）；cycle-trace 的 `inst_type` token
  最多编码 4 条共发（8-bit wave bitmap + 3 个类字段，C700 为 4 个），且
  8 waves/PEU 混合 5 类实测中 1,226/1,343 个 4-cycle 窗口只有 1 条事件。
  MTE/VALU 每 PEU 独占、scalar/memory/branch AP 共享仍成立；cycle 引擎用
  per-PEU 1 条/cycle + per-class 上限，细节见
  `docs/cycle-trace-investigation.md` 4.5。
- `max_issuable_waves_per_peu=4` 是模型调度参数，LLVM 无对应字段

## 7. 相关分析

- [llvm-metaxgpu-backend.md](./llvm-metaxgpu-backend.md) — LLVM MetaXGPU 后端 ISA/微架构完整提取与逐指令列表（生成物）。
- [../../../cycle-model.md](../../cycle-model.md) — xcore cycle 模型契约、C500 校准与发射类别。
- [../../../cycle-trace-investigation.md](../../cycle-trace-investigation.md) — cycle-trace/profiler 调研、ISU 类别与发射窗口证据。
