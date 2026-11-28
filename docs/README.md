# `docs`

本项目文档入口页。仓库只保留**当前规范**和**仍有参考价值的分析**；已完成计划、历史草稿和工具状态日志不再入库。

## 1. 当前主文档

这些文档应视为当前项目的现行规范或现状说明：

- [my_design.md](./my_design.md)
- [architecture-restructuring-plan.md](./architecture-restructuring-plan.md)
- [cycle-issue-eligibility-policy.md](./cycle-issue-eligibility-policy.md)
- [cycle-issue-design-gap-analysis.md](./cycle-issue-design-gap-analysis.md)
- [runtime-layering.md](./runtime-layering.md)
- [module-development-status.md](./module-development-status.md)
- [memory-hierarchy-interface-reservation.md](./memory-hierarchy-interface-reservation.md)
- [architecture/high-level-design.md](./architecture/high-level-design.md)
- [architecture/low-level-design.md](./architecture/low-level-design.md)
- [architecture/xcore1000/README.md](./architecture/xcore1000/README.md) — MetaX C500 / xcore1000 Golden ISA 与代际接口
- [architecture/xcore1000/isa/README.md](./architecture/xcore1000/isa/README.md) — MAP500 完整 ISA 参考（572 指令 / 11 encoding / opcode 分类，生成物）
- [architecture/xcore1000/llvm-metaxgpu-backend.md](./architecture/xcore1000/llvm-metaxgpu-backend.md) — xcore1000 LLVM MetaXGPU 后端 ISA/微架构提取与 golden ISA 交叉核对
- [architecture/xcore1000/maca-migration-code-review.md](./architecture/xcore1000/maca-migration-code-review.md) — MACA runtime/工具链/执行/cycle 代码 Review 与改造建议

补充说明：

- [isa_coverage_report.md](./isa_coverage_report.md) 是生成型覆盖率快照，不应被误读为“完整 ISA 已全部支持”的唯一依据。
- [cycle-issue-eligibility-policy.md](./cycle-issue-eligibility-policy.md) 固定 cycle model 中 `eligible -> selected -> issue` 的语义边界。
- [cycle-issue-design-gap-analysis.md](./cycle-issue-design-gap-analysis.md) 记录当前 `cycle_exec_engine` 在 wave issue 选择上的主要差距与调整方向。

正式阅读顺序：

1. [my_design.md](./my_design.md) — 正式设计约束和模块语义
2. [architecture-restructuring-plan.md](./architecture-restructuring-plan.md) — 目录分层与结构收口口径
3. [cycle-issue-eligibility-policy.md](./cycle-issue-eligibility-policy.md) — cycle issue 语义边界
4. [cycle-issue-design-gap-analysis.md](./cycle-issue-design-gap-analysis.md) — 设计目标与代码差距
5. [runtime-layering.md](./runtime-layering.md) — runtime 正式分层
6. [module-development-status.md](./module-development-status.md) — 模块完成度与推进顺序

## 2. 分析参考

这些文档保留现实参考价值，但应按“分析快照 / 背景材料”理解，不是当前代码事实：

- [architecture/project_architecture_refactor_analysis.md](./architecture/project_architecture_refactor_analysis.md)
- [architecture/src_quality_priority_analysis.md](./architecture/src_quality_priority_analysis.md)
- [architecture/xcore1000/model-architecture-analysis.md](./architecture/xcore1000/model-architecture-analysis.md) — 当前执行架构与 xcore1000 适配缺口分析
- [wave32-vs-wave64-research.md](./wave32-vs-wave64-research.md) — RDNA wave32 vs GCN wave64 架构研究报告
- [cycle-timeline-validation.md](./cycle-timeline-validation.md) — cycle timeline 验证记录

## 3. 测试与 Trace 参考

- [test-matrix.md](./test-matrix.md) — 测试分类与 gtest 过滤命令
- [trace-structured-output.md](./trace-structured-output.md) — trace.txt / trace.jsonl 结构化字段说明

## 4. 维护原则

- 主文档必须反映当前代码事实；若冲突，优先修正文档到当前实现。
- 已完成计划、阶段性 spec、任务日志、agent / 工具状态日志不保留在仓库内。
- `docs/` 下不再新增 `plans/`、`archive/`、`superpowers/` 一类历史目录；需要留档的内容先蒸馏回主文档。
- 根目录不再保留松散的计划、进展和报告文件；生成型报告写入各 example 的 `results/`（已 gitignore）。
