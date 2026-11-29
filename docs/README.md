# `docs`

本项目文档入口页。仓库只保留**当前规范**和**仍有参考价值的分析快照**；已完成计划、
历史草稿和工具状态日志不再入库。仓库为 MACA/xcore-only（W7 已删除旧后端内容）。

## 1. 当前主文档

这些文档反映当前代码事实：

- [maca-parity.md](./maca-parity.md) — 旧后端→MACA 能力对齐清单与 W7 完成记录
- [runtime-layering.md](./runtime-layering.md) — MC API → MacaRuntime → ModelRuntime → ExecEngine → xcore 后端
- [test-matrix.md](./test-matrix.md) — 当前测试矩阵与 gtest/ctest 命令
- [trace-structured-output.md](./trace-structured-output.md) — trace.txt / trace.jsonl 字段说明
- [cycle-model.md](./cycle-model.md) — xcore cycle 模型契约、GCN 遗留假设审计与 C500 校准计划
- [cycle-trace-investigation.md](./cycle-trace-investigation.md) — MetaX cycle-trace/profiler 工具链调研、xcore 发射行为证据与校准路线
- [architecture/xcore1000/README.md](./architecture/xcore1000/README.md) — MetaX C500 / xcore1000 Golden ISA 与代际接口
- [architecture/xcore1000/isa/README.md](./architecture/xcore1000/isa/README.md) — MAP500 完整 ISA 参考（572 指令 / 11 encoding）
- [architecture/xcore1000/llvm-metaxgpu-backend.md](./architecture/xcore1000/llvm-metaxgpu-backend.md) — xcore1000 LLVM MetaXGPU 后端提取与 golden ISA 交叉核对

## 2. 历史分析快照

以下文档记录 W7（MACA-only 迁移）之前的设计/分析，其中旧 runtime 兼容层、旧 ISA
解码/loader、旧 functional/cycle/encoded 引擎等已被删除；保留作背景材料，不代表
当前代码事实：

- [my_design.md](./my_design.md)
- [architecture-restructuring-plan.md](./architecture-restructuring-plan.md)
- [cycle-issue-eligibility-policy.md](./cycle-issue-eligibility-policy.md)
- [cycle-issue-design-gap-analysis.md](./cycle-issue-design-gap-analysis.md)
- [cycle-timeline-validation.md](./cycle-timeline-validation.md)
- [module-development-status.md](./module-development-status.md)
- [memory-hierarchy-interface-reservation.md](./memory-hierarchy-interface-reservation.md)
- [architecture/high-level-design.md](./architecture/high-level-design.md)
- [architecture/low-level-design.md](./architecture/low-level-design.md)
- [architecture/project_architecture_refactor_analysis.md](./architecture/project_architecture_refactor_analysis.md)
- [architecture/src_quality_priority_analysis.md](./architecture/src_quality_priority_analysis.md)
- [architecture/xcore1000/model-architecture-analysis.md](./architecture/xcore1000/model-architecture-analysis.md)
- [architecture/xcore1000/maca-migration-code-review.md](./architecture/xcore1000/maca-migration-code-review.md)

已删除：`wave32-vs-wave64-research.md`、`isa_coverage_report.md/json`。

## 3. 维护原则

- 主文档必须反映当前代码事实；若冲突，优先修正文档到当前实现。
- 已完成计划、阶段性 spec、任务日志、agent / 工具状态日志不保留在仓库内。
- `docs/` 下不再新增 `plans/`、`archive/`、`superpowers/` 一类历史目录。
- 根目录不再保留松散的计划、进展和报告文件；生成型报告写入各 example 的 `results/`（已 gitignore）。
