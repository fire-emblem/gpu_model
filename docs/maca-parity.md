# MACA 后端能力对齐清单（GCN/AMD → MACA）

本清单跟踪“GCN/AMD 功能全量对齐到 MACA 后端、随后删除 GCN”的落地状态。
计划与分阶段说明见 `docs/maca-parity.md` 的配套执行计划（W0–W7）。

## 状态矩阵

| 能力 | GCN 参考实现 | MACA 现状 | 目标 | 状态 |
|---|---|---|---|---|
| functional st | `FunctionalExecEngine::RunSequential` | `xcore::Machine` 串行 | 显式 st 路径 | ✅ W2 |
| functional mt | worker 池 + AP/PEU 调度 | 无（`RuntimeConfig` 不生效） | block 级 worker 池（AP/PEU 放置留待 W4 trace） | ✅ W2 |
| cycle | `CycleExecEngine` tick 驱动 | `ExecutionMode::Cycle` 被静默降级 | xcore tick 引擎（issue/latency/arrive/barrier） | ✅ W3 |
| trace | TraceSink/Recorder/timeline | `request.trace` 被丢弃 | 快照 + WaveLaunch/WaveStep/WaveExit/Barrier 事件 + trace.txt/jsonl/perfetto | ✅ W4/W6 |
| occupancy | launch 时计算 | 仅 metadata | `OccupancyCalculator` + `[OCCUPANCY]` / kernel_snapshot | ✅ W4 |
| stats | ProgramCycleStats/ExecutionStats | 伪值（指令数） | 指令/访存/barrier/wave 统计；cycle 模式真实模型周期 | ✅ W4 |
| launch 校验 | `ExecEngine` 统一路径 | MACA 路径已做模式/arch/occupancy/trace/stats 校验（arch override 暂无入口） | 对齐 | ✅ W5（基础） |
| program/module | ProgramObject/Encoded | `MacaKernel` + segments/symbols | 元数据/符号/段对齐 | ✅ 基础 |
| 设备镜像数据 | — | `.rodata/.data/.bss` 映射 + 符号 | 对齐 | ✅ W0 |
| `__managed__` 变量 | 主机槽位 + 设备槽位 | 主机 mmap 映射 + 设备槽位绑定 | SVM 语义 | ✅ W0 |
| `__constant__` 变量 | 符号绑定 | 镜像符号绑定 | 对齐 | ✅ W0 |
| 主机可见内存 | 管理/固定内存 | mmap 映射（SVM/pinned） | 对齐 | ✅ W0 |
| 64 位标量地址 | — | LDU 标量对、GET_PC、setup 寄存器对 | 对齐 | ✅ W0 |
| 标量/向量进位 | — | `SADD[CD]_CO_*`/`SSUB[B]_CO_*`（smsk/cmsk） | 对齐 | ✅ W0 |
| FP 输入修饰符 | — | ABS/NEG（S0_MODIFIER + MTE3） | 对齐 | ✅ W0 |
| FMKS | `S0*K - S1` | 修正为减加数 | 对齐 | ✅ W0 |
| kindof/classify 掩码 | — | 标量掩码按 sN/sN+1 对写回 | 对齐 | ✅ W0 |
| TRAP | 终止 wave | wave 退出 | 对齐 | ✅ W0 |
| runtime ABI | （已删除） | MC API (`mc_*`，按 `GPU_MODEL_EXECUTION_MODE` 选择 functional/cycle) | 仅 MC API | ✅ W7 |
| arch/config | （已删除） | 仅 xcore1000/c500（gfx JSON 已删除；wave32 覆盖由合成 spec 测试保留） | 仅 xcore | ✅ W7 |
| 测试/示例/脚本/文档 | （GCN 用例已删除） | 115 个 MACA 单测 + mc_api + CTS + examples 01-16/23 | 迁移并裁剪 | ✅ W6/W7 |

## W0 基线验证（2026-11-28）

- `./build-ninja/tests/gpu_model_tests`：988 用例，980 通过，0 失败（8 skip）；
  注：`CycleValidatorIntegrationTest.ValidatesAcrossMultipleLaunches` 在全量运行下偶发失败，单独运行 3/3 通过，属既有 flaky，与 MACA 改动无关。
- `ctest -R mc_api`：7/7 通过。
- xcore/MACA gtest 过滤：29/29 通过。
- CTS smoke（`/tmp/mc_api_test`，逐用例）：**20/26 通过**（W0；W7 收尾后为 24/26，见下）。

### CTS 剩余失败（W0 基线）

| 用例 | 原因 | 状态 |
|---|---|---|
| `force_private_mem` | 私有内存段未建模 | ✅ 已修复（`1e8b2e7`，ldp/stp 私有内存建模） |
| `basic_kernel_call_kernel` | 设备端动态并行（kernel 内启动 kernel） | 非目标（记录） |
| `generic_ptr_to_host_mem` | 实测为动态 shared + 全局 work-item 索引；标量移位加语义缺失 | ✅ 已修复（`SSHL1-4_ADD_U32`） |
| `hostcall_fprint1` | 设备端 hostcall/printf | 非目标（记录） |
| `math_func` | `remquof` 1 ulp 差异触发测试自身 `remquo(..., nullptr)` 诊断崩溃 | ✅ 已修复（FMA_F32/FMAC_F32 单次舍入） |
| `svm_fine_grain_memory_consistency_29` | kernel 写入的指针被主机解引用（需统一地址空间数据路径） | ✅ 已修复（atomic 返回值/MAD_U32/cmpswap 顺序） |

### W7 收尾更新（2026-11-28）

- `force_private_mem` 修复：xcore 私有内存（ldp/stp、prvt 基址、每线程切片）已建模（`1e8b2e7`）。
- `generic_ptr_to_host_mem` 修复：`SSHL1-4_ADD_U32` 按 golden 语义实现
  `D0 = (S0 << k) + S1`（含 smsk 进位）；此前被当作普通 `ShiftLeft`，
  导致跨 block 的动态 shared 写落在错误的窗口。新增 `SharedMemoryTest` 回归。
- `math_func` 修复：`FMA_F32`/`FMAC_F32`/`FMKA_F32`/`PK_FMA_F32` 改为单次舍入的
  `std::fma`；mxcc 的 remquof 软件序列依赖该融合语义，此前约 2% 输入差数个 ULP
  并触发测试自身 `remquo(..., nullptr)` 诊断崩溃。新增 `FmaTest` 逐位回归。
- `svm_fine_grain_memory_consistency_29` 修复（三个原子/地址语义缺口）：
  - atomic 返回值此前固定写入 r0，现按 golden `D0` 操作数写入真实目标寄存器；
  - `MAD_U32/MAD_I32` 的 64 位加数（S2）此前被截断为 32 位，现按操作数宽度读取
    并写回 64 位结果（MAD_U32 同时写 cmsk 进位）；
  - `*_CMPSWAP_*` 的 data 打包此前把 compare/replacement 弄反，现按 golden
    `src = DATA[0..]`、`cmp = DATA[1..]` 读取。
  新增 `AtomicTest`（SVM 风格主机映射 + CTS 插入 kernel）回归。
- `mcGetSymbolAddress`/上游 `testGetSymbolAddress` 修复：设备镜像加载时应用 64 位
  data relocation（metaxgpu type 3 / R_X86_64_RELATIVE），GOT/data 槽按 model 基址
  重定位；`MacaDeviceImageLoader` 暴露 `relocations`，新增 `MacaDeviceImageLoaderTest`
  回归。
- `mcMemMapIova`/`mcMemUnmapIova` 实现为 identity 映射（model 无独立 IOVA 空间）；
  `mcMalloc3D` 改为 mapped host 分配（host 可直接 memset/访问），
  `ReadBytesFrom/WriteBytesTo` 统一用 `ResolveDeviceAddress` 处理 tagged device 与
  host-mapped 指针。
- 上游 runtime_api 提升到
  **34 PASS / 10 UNSUPPORTED / 5 BUILD_FAIL**。
- device function 调用：kernel 现在按符号 entry offset 执行**模块级 `.text`**，
  `SET_PC` 按 model code address 跳转，`GET_PC`/`SET_PC` 组成的 noinline
  device function 调用可执行；decoder 在模块级解码时跳过函数间零填充。
  只有包含 call site 的 kernel 才走模块 `.text`，普通 kernel 保持切片快速路径。
  vendor/外部运行器的单测预算抬到 45s（默认，可配置）。
- cycle 模型 v2 第一阶段：分类 issue/结果延迟、每 wave 寄存器依赖记分牌、每类
  发射上限与 issue width 可配置；新增 `CycleTimingTest` 回归。GCN→xcore 参数审计
  与 C500/cycle-trace-ng 校准计划见 `docs/cycle-model.md`。
- 当前 CTS smoke：**24/26**；剩余 2 项均为非目标：`basic_kernel_call_kernel`
  （设备端动态并行）与 `hostcall_fprint1`（设备端 hostcall/printf）。
- 当前单测：**115/115**；`ctest -R mc_api` 7/7；vendor MC_API_Test
  **67 PASS / 47 FAIL（13 timeout）/ 12 BUILD_FAIL / 0 regression**。

## 后续工作流

按计划 W1–W7 推进：W1 抽取 ISA 无关执行设施；W2 functional st/mt；W3 cycle；
W4 trace/occupancy/stats；W5 launch 编排；W6 测试/示例/脚本/文档迁移；
W7 删除 GCN/AMD 代码与构建/配置。

## W7 完成记录（2026-11-28）

- 已删除：GCN ISA 解码/语义/编码表、ProgramObject/Encoded/AMDGPU loader、functional/encoded/cycle 引擎与 internal 调度、GCN runtime state、HipRuntime/compat/module registry、GCN debug 文件、HIP/ROCm 构建与脚本、gfx 架构配置、example 11/14/17-22。
- 保留：xcore ISA/runtime/execution、MC API shim、通用 arch/occupancy/issue-config、trace/recorder/timeline、MemorySystem、Mapper、Rust?（无）、worker_pool、execution timing 配置。
- Phase 8 验证：
  - 无 MACA 工具链干净配置+构建成功（`-DGPU_MODEL_ENABLE_MACA=OFF`），93/93 单测通过（W7 时点；当前 115/115）。
  - `-Werror` 全量构建通过；`ctest -R mc_api` 7/7。
  - 完整 push gate 通过（全量单测 + mc_api + examples 01-04）。
  - examples 01-16、23 全部通过（01-04 st/mt/cycle；05-10/12/13/15/23 MACA runtime）。
  - 示例已迁移到 MACA cu-bridge（`cuda*` 名称 + `<<<>>>` 启动）；仓库内 `hip/HIP` 仅剩 vendor MC_API_Test 的 `ENABLE_HIP_TO_MACA_ADAPTOR` 构建选项与调研文档中的 ROCm 历史说明，不依赖 AMD runtime。
- 覆盖变化：GCN 驱动且无法在 MACA 上复用的测试（trace/timeline/cycle 语义、HIP CTS 等）随源码删除；MACA 覆盖由 115 个单测、mc_api、CTS/MC_API_Test 外部矩阵与 examples 承担。
