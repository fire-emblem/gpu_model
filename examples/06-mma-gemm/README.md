# 06 MMA GEMM

xcore1000 的 MMA/MFMA 能力探针。

目的：

- 确认当前 `mxcc` / C500 工具链支持 `__builtin_mxc_mma_16x16x4f32`
- 支持时验证最小 MMA 路径能在 C500 上跑通
- 不支持时输出明确的 `unsupported_yet` 状态，而不是静默失败

## 运行方式

```bash
./examples/06-mma-gemm/run.sh
```

## 预期结果

### 情况 A：工具链支持 MMA

- `results/mt/stdout.txt` 包含 `mma_gemm out=4.000000 expected=4.000000`

### 情况 B：工具链不支持 MMA

- `results/mt/stdout.txt` 包含 `STATUS: unsupported_yet`
- 属于预期行为，不算失败

## 说明

该例子是 C500 runtime 能力探针，不产生模型 trace；模型侧 MFMA 指令由
`ExecutionCoverageTest` / `OperandCoverageTest` 覆盖。
