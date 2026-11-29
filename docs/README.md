# `docs`

本项目文档入口。仓库只保留**当前规范**和有长期价值的参考材料；已完成计划、
阶段规格、状态日志和过时的架构分析不再入库（需要背景时从 git 历史获取）。
仓库为 MACA/xcore-only（W7 已删除旧后端内容）。

## 1. 当前主文档

这些文档反映当前代码事实：

- [maca-parity.md](./maca-parity.md) — 旧后端→MACA 能力对齐清单与 W7 完成记录
- [runtime-layering.md](./runtime-layering.md) — MC API → MacaRuntime → ModelRuntime → ExecEngine → xcore 后端
- [test-matrix.md](./test-matrix.md) — 当前测试矩阵与 gtest/ctest 命令
- [trace-structured-output.md](./trace-structured-output.md) — trace.txt / trace.jsonl 字段说明
- [cycle-model.md](./cycle-model.md) — xcore cycle 模型契约、C500 校准与发射类别
- [cycle-trace-investigation.md](./cycle-trace-investigation.md) — MetaX cycle-trace/profiler 工具链调研、ISU 类别与发射窗口证据
- [architecture/xcore1000/README.md](./architecture/xcore1000/README.md) — MetaX C500 / xcore1000 Golden ISA 与代际接口
- [architecture/xcore1000/isa/README.md](./architecture/xcore1000/isa/README.md) — MAP500 完整 ISA 参考（572 指令 / 11 encoding）
- [architecture/xcore1000/llvm-metaxgpu-backend.md](./architecture/xcore1000/llvm-metaxgpu-backend.md) — LLVM MetaXGPU 后端提取与 golden ISA 交叉核对

## 2. 参考材料

- [references/HPCA_2021_NVArchSim.pdf](./references/HPCA_2021_NVArchSim.pdf) — GPU 模拟器架构参考
- [references/navisim_pact_2022.pdf](./references/navisim_pact_2022.pdf) — Navisim 建模参考

## 3. 维护原则

- 主文档必须反映当前代码事实；若冲突，优先修正文档到当前实现。
- 已完成计划、阶段 spec、任务/状态日志、过时架构分析不保留在仓库内；
  需要背景时从 git 历史获取。
- `docs/` 下不再新增 `plans/`、`archive/`、`superpowers/` 一类历史目录。
- 根目录不再保留松散的计划、进展和报告文件；生成型报告写入各 example 的
  `results/`（已 gitignore）。
