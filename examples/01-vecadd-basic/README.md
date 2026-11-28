# 01 VecAdd Basic

最小端到端入门例子，用来确认整条 MACA/xcore 路径已经接通：

- `mxcc` 可以编译 [vecadd.cu](vecadd.cu) 并在 C500 上运行
- device ELF 可以被 `MacaDeviceImageLoader` 解析并交给功能模型
- `st` / `mt` / `cycle` 三种执行模式都能跑通
- 真实 trace / timeline / launch summary 能正常落盘

如果这个例子不能稳定通过，后面的例子基本不值得继续看。

## 运行方式

```bash
./examples/01-vecadd-basic/run.sh
```

脚本会：

1. 用 `mxcc` 编译并以 C500 校验 host 路径
2. 提取 device ELF（无工具链时使用已提交的 `vecadd.device.elf`）
3. 通过 `gpu_model_examples_demo` 分别运行 `st` / `mt` / `cycle`
4. 检查每个模式的 `stdout.txt` 是否包含 `vecadd validation ok`

## 关键产物

- `results/model-device/.../vecadd.device.elf`
- `results/<mode>/stdout.txt`
- `results/<mode>/trace.txt`
- `results/<mode>/trace.jsonl`
- `results/<mode>/timeline.perfetto.json`
- `results/<mode>/launch_summary.txt`

## 预期结果

- `st` / `mt` / `cycle` 的 `stdout.txt` 均包含 `vecadd validation ok`
- `trace.txt` 含 `[KERNEL]`、`[OCCUPANCY]`、`[event:wave_exit]`，`[SUMMARY]` 含 `kernel_status=PASS`
- `trace.jsonl` 与 `timeline.perfetto.json` 非空
- `launch_summary.txt` 含 `ok=1`

## 建议观察项

- `st` 与 `mt` 的 `gpu_tot_sim_cycle` 应一致（同一功能语义）
- `cycle` 的 `gpu_tot_sim_cycle` 是模型周期（含访存/issue 延迟），通常大于指令数
- `[OCCUPANCY]` 由 `xcore1000` spec 与 kernel 元数据计算

trace 中的 `cycle` 是模型时间，不是物理执行时间。
