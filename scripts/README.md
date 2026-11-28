# scripts

仓库级辅助脚本（MACA/xcore-only 仓库）。

## 构建/环境

- `setup_env.sh`
  - 把项目本地工具（conda/ccache、mold）加入 PATH，并提示 `MACA_PATH`
  - 用法：`source scripts/setup_env.sh`
- `install_deps.sh`
  - 安装本地依赖：cmake（pip）、ccache（conda-forge）、mold（可选）

## 门禁

- `run_push_gate_light.sh`
  - `git push` 前的轻量门禁：构建 + xcore/MACA smoke gtest + `ctest -R mc_api`
  - 默认使用 `build-ninja`；可用 `GPU_MODEL_GATE_LIGHT_GTEST_FILTER` 覆盖过滤
- `run_push_gate.sh`
  - 全量门禁：全量 `gpu_model_tests`、MC API ctest、MACA examples 01-04（存在 mxcc/C500 时）
  - 日志默认落到 `results/push-gate/`，生成 `*.slowest.txt` 与 gtest XML
- `install_git_hooks.sh`
  - 安装仓库内 git hooks（pre-push 运行轻量门禁）

## MACA 回归

- `run_disable_trace_smoke.sh`
  - 验证 `GPU_MODEL_DISABLE_TRACE=1` 下 MACA 测试行为一致
  - 默认过滤：`VecaddTest.*:GenericExecutionTest.*:MacaRuntimeTest.*:MacaDeviceImageLoaderTest.*`
- `run_upstream_mc_api_tests.sh`
  - 用 mxcc 编译并执行上游 `mcruntime` `runtime_api` 全量矩阵（model shim）
- `run_mc_api_test_suite.sh`
  - 执行 vendor `MC_API_Test` `runtimeApi` 树（mxcc + LD_PRELOAD）
- `mc_api_test_expected_pass.txt`
  - `run_mc_api_test_suite.sh` 的期望通过清单

## 质量检查（手动，不在 push gate）

- `install_quality_tools.sh`
  - 安装 `lizard`（圈复杂度）、`jscpd`（重复率）、`cppcheck`（静态检查）
- `run_quality_checks.sh`
  - 运行三类检查并输出到 `results/quality/`
  - `GPU_MODEL_QUALITY_STRICT=1` 时把告警升级为失败

## ISA 生成

- `tools/xcore_isa/extract_map500_isa.py`：从 golden workbook 生成 xcore1000 ISA 表
  （`--check` 校验已提交产物）
- `tools/xcore_isa/extract_metaxgpu_backend.py`：生成/校验 MetaXGPU LLVM 后端视图
