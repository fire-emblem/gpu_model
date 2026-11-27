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

生成与校验：

```bash
python3 tools/xcore_isa/extract_map500_isa.py
python3 tools/xcore_isa/extract_map500_isa.py --check
```

不要手工修改生成物；更换 golden workbook 后重新运行生成脚本。后续代际应生成自己的 `generated_xcoreNNNN_isa_table` 并在 `FindXcoreIsaTable` 中注册。

## 4. 启动 ABI 与工具链事实

来自真实 `mxcc` 输出（`~/test/a.s`、`~/test/a_device.s` 的 vecadd）：

- `.macahca_kernel` 元数据给出 `user_streg_count`、`streg_count`、`mtreg_count`、`max_block_size`、`kernarg_size`、`block_id_x_on`、`kernarg_segm_ptr_on`、`dispatch_ptr_on` 等启动参数
- kernel 入口通常用 `ldu_b32/ldu_b256` 从 dispatch/kernarg 指针读取维度与参数
- block index 在 `s6`，thread index 在 `r0`（vecadd 样例）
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

## 6. 相关分析

- [model-architecture-analysis.md](./model-architecture-analysis.md) — 当前 modeled/encoded 两条执行路径、共享状态、xcore1000 缺口矩阵、vecadd 逐指令映射与 cycle 校准接口。
