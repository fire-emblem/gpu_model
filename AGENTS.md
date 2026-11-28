# GPU Model Engineering Constraints

本文件记录当前 MACA/xcore-only 仓库的主架构约束与实现边界。后续功能开发、重构、测试和文档更新都应遵守这些约束。

## 1. 后端边界

当前仓库只支持一条后端主线：

- 架构：MetaX xcore1000（C500 / MAP500）
- runtime ABI：MACA `mc_*` MC API
- 设备镜像：`elf64-metaxgpu`（`.text` + `.note` + `.kd`）与 `.mcfb` / `.mc_fatbin` bundle

约束：

- 旧后端（AMD/GCN 路径及 HIP/ROCm 兼容层）已在 W7 删除，不再支持，也不得重新引入。
- 不新增非 xcore 的架构配置、ISA 表、loader 或 runtime ABI。
- `xcore1500` / `xcore1600` / `xcore2500` 只保留 `supported == false` 的代际接口，不注册伪造的 `GpuArchSpec` 或 ISA 表。
- 所有新增 kernel 执行能力都应落到 `mc_*` MC API -> `MacaRuntime` -> `ModelRuntime` -> `ExecEngine` -> xcore 执行后端这条主链上。

## 2. Runtime 主架构

当前 runtime 主线按以下顺序理解：

1. MC API（`src/runtime/maca_runtime/mc_runtime_api.cpp`，可选 target `gpu_model_mc_runtime`）
2. `MacaRuntime`（`src/runtime/maca_runtime/maca_runtime.h/.cpp`）
3. `ModelRuntime`（`src/runtime/model_runtime/core/`）
4. `ExecEngine`（`src/runtime/exec_engine/`）
5. xcore 执行后端（`src/execution/xcore/` + `src/xcore/xcore_machine.*`）

职责：

- MC API 层承接 `mc_*` C ABI 语义和编译器注册钩子（`__mcRegisterFatBinary` / `__mcPush/PopCallConfiguration` / `mcLaunchKernel`）。
- `MacaRuntime` 负责设备镜像加载、函数/属性查询、kernarg 与隐藏参数打包、静态 shared memory、launch 编排。
- `ModelRuntime` 是项目核心实现层，负责 memory、device 状态、reset 与 launch facade。
- `ExecEngine` 是执行主链，负责 launch 校验、arch spec / occupancy / mapper、cycle timing 解析、trace 快照与事件发射，并分发到 xcore 执行后端。

禁止：

- 不允许依赖方向反转：`ModelRuntime` / `ExecEngine` 不得依赖 `MacaRuntime` 或 MC API shim。
- 不再新增独立的 `interposer` / 兼容包装层概念；MC API shim 只作为 C ABI 入口存在。
- 不允许 `MacaRuntime` 之外再复制一套 program load / launch / memory 语义。

## 3. MC API 入口语义

约束：

- `src/runtime/maca_runtime/mc_runtime_api.cpp` 是 `mc_*` MC API 的 C ABI 入口实现载体。
- `gpu_model_mc_runtime` 只在 configure 时找到 `mcr/mc_runtime_api.h` 后构建；它是可选的 model shim，不是新的 runtime 层。
- MC API 层不得拥有独立的 kernel 执行逻辑，必须转发到 `MacaRuntime`。
- 隐式 `<<<>>>` 启动、graph capture / instantiate / launch 都同步执行在 model 上；不要求真实设备并发语义。

## 4. ExecEngine 命名

约束：

- `ExecEngine` 是执行核心的正式命名。
- 不再新增 `RuntimeEngine` 新引用。
- 如果发现旧文档或旧代码中仍有 `RuntimeEngine`，应优先收口到 `ExecEngine`。

## 5. Functional 与 Cycle 模型边界

约束：

- `Functional` 模型允许 `st/mt` 两种宿主执行策略。
- `Functional st` 是串行 block 循环，作为确定性语义参考。
- `Functional mt` 通过 `GlobalFunctionalWorkerPool` 做 block 级并行，结果必须与 `st` 一致；worker 数由 `GPU_MODEL_FUNCTIONAL_WORKERS` 控制（默认约 90% 硬件线程）。
- `Cycle` 模型必须保持唯一时序模型，不区分 `cycle st` / `cycle mt`。
- Cycle 执行必须由 `xcore::Machine` 的 tick 驱动状态机推进，不得由 trace 驱动。
- 如果需要表达更激进或更保守的 cycle 行为，必须通过：
  - arch / cycle resource 参数
  - timing 参数（`MacaCycleTiming`）
  - issue width / launch timing 参数
  来表达，而不是引入新的 cycle 执行模式。
- 当前 cycle 模型按 block 串行推进（block 之间计入 `block_launch_cycles`），block 内按 wave round-robin 发射；它是 naive 模型，不是 AP/PEU 级并行时序复刻。

## 6. Trace 与业务逻辑边界

这是硬约束。

约束：

- trace 只负责消费已经产生的事件，并序列化为：
  - text
  - json / jsonl
  - perfetto / google trace
- trace 不能参与任何业务逻辑决策。
- 没有 trace sink 时，functional / cycle 行为必须与开启 trace 时一致。

禁止：

- 不允许 trace 层推断状态机边。
- 不允许 trace 层补延迟。
- 不允许 trace 层反推 wait / arrive / resume。
- 不允许为了画 timeline 在 trace 层伪造业务事件。

统一原则：

- 先业务状态变化
- 再记录 typed event
- 最后由 trace 消费

这条原则对 `Functional` 和 `Cycle` 两条主线都成立。

补充约束：

- 必须支持通过全局环境变量关闭默认 trace。
- 统一使用：`GPU_MODEL_DISABLE_TRACE=1`。
- 当该开关打开时：
  - runtime 不应创建默认 trace artifact recorder
  - ExecEngine 不应向外部 trace sink 发事件
  - 非 trace 模块测试必须仍可通过

## 6.1 Trace Cycle 字段语义

这是硬约束。

约束：

- `trace.txt` / `trace.jsonl` / `timeline.perfetto.json` 中的 `cycle` 字段，在当前工程里一律不是物理真实执行时间戳。
- 无论 `Functional st`、`Functional mt` 还是 `Cycle` 模型：
  - `cycle` 都只是对应模型内部推进后的计数时间轴。
  - 它首先用于表达模型中的相对顺序、等待区间、依赖关系和调度结果。
  - 它不能直接等价解释为真实硬件上的绝对时间。
- 当前 `Cycle` 模型的 `cycle`：
  - 本质是 xcore cycle engine 的模型计数时间，不是经过真实硬件校准后的物理时间。

禁止：

- 不允许在文档、README、测试说明里把当前任意模型 trace 的 `cycle` 直接称为“真实时间戳”。
- 不允许用当前 trace 的 `cycle` 直接证明真实硬件上的真实重叠执行或真实耗时。
- 不允许在没有额外校准口径的前提下，把当前 trace `cycle` 当成物理时间来做性能结论。

## 7. Cycle 模型实现原则

约束：

- cycle 模型应是独立、自洽、tick-driven 的状态机。
- 每个 cycle/tick 的推进顺序必须由 engine/state machine 决定，而不是由 trace 驱动。
- future event / arrival / resume / dispatch 都应由 cycle 状态机或事件队列推进。

当前 `xcore::Machine` cycle 模式的最小 tick 语义：

1. 检查所有 wave 的 `ready` 时间与 barrier 等待状态
2. 在 `issue_width` 内按 round-robin 发射 eligible wave
3. 处理 `ARRIVE` 的 GVM/LDU/BSM 等待目标
4. 全部 wave 等待 barrier 时推进 barrier release
5. 无指令可发时跳到下一个 ready cycle；无进展则报 deadlock

约束：

- 这些必须先在 engine/state machine 中成为真实状态和真实 cycle 空档。
- trace 只消费这些事件，不定义这些事件。

## 8. Functional 与 Cycle 的 Ready / Issue 语义

这是硬约束。

约束：

- `ready` 只表示 wave 达到可发射条件，不保证同一 cycle 一定发生 issue。
- `WaveStep` 表示真正 issue；是 trace 中权威的执行事实。
- Cycle 模型中不允许 preemption 语义；wave 在 barrier / arrive 等待期间不发射。
- Functional st 保持串行、确定性；Functional mt 只允许 block 级并行，wave 内/block 内语义与 st 保持一致。
- 不允许把 `ready` 误解为“已经发射”。

## 9. Example 结果管理

约束：

- examples 结果目录直接写回各自 example 下的 `results/`
- 不再使用仓库根目录 `.cache/example-results/` 作为默认落盘位置
- 01-04 会生成 `st` / `mt` / `cycle` 三套模型结果与 trace artifacts
- 05-10 / 12 / 13 / 15 / 23 是 mxcc + C500 runtime 校验，不生成模型 trace
- 16 是 pure C++ occupancy 示例
- 11、14、17-22 已随旧后端删除，不要恢复

目的：

- 避免“默认结果”和“实际检查结果”分叉造成误读。
- README、脚本输出、测试断言都应与 `results/` 实际路径保持一致。

## 10. Push 门禁

约束：

- `pre-push` 默认只跑轻量 smoke：
  - `scripts/run_push_gate_light.sh`
- 全量 gate 仍保留：
  - `scripts/run_push_gate.sh`
- 两个 gate 都只依赖 xcore/MACA 与 model 本体，不引入旧工具链依赖。
- 全量 gate 的 examples 01-04 在缺少 `MACA_PATH` / `CUDA_PATH` / `mxcc` / `mxobjdump-open` 时必须跳过而不是失败。

目的：

- 日常 push 保持快速反馈
- 全量验证仍可手动执行

## 11. 文档策略

约束：

- 主文档必须反映当前代码事实。
- 历史 plans/spec 存档可以做术语收口，但不能改坏原始历史语境。
- 如果主文档与代码冲突，以修正文档到当前实现为优先。
- `docs/README.md` 区分当前 MACA 文档与分析快照；已删除的文件不再保留链接。

## 12. 修改原则

后续开发默认遵循：

- 先确定职责边界，再写代码
- 新行为先落 engine/state machine，再接 trace
- 优先新增 typed event，不扩展 message-based 猜测逻辑
- xcore ISA 变更必须先改 golden workbook，再用 `tools/xcore_isa/extract_map500_isa.py` 重新生成 checked-in 表；不要手改生成文件
- ISA 指令遇到真实 kernel 或 decoder 已覆盖但执行主线不支持时，默认应正向补齐 `src/xcore/xcore_machine.cpp` 的执行路径，并用 `DecodeCoverageTest` / `ExecutionCoverageTest` / `OperandCoverageTest` 守住覆盖
- 优先做小步、可验证、可回滚的改动
