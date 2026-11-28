# 07 VecAdd Cycle Splitting

比较不同 MACA/xcore 写法对模型 cycle 开销的影响。

三个功能等价的 vecadd 变体：

- `vecadd_direct.cu`：一元素一线程，baseline
- `vecadd_grid_stride.cu`：grid-stride 循环，额外控制流与重复访存
- `vecadd_chunk2.cu`：单线程处理两个元素，改变线程粒度

## 运行方式

```bash
./examples/07-vecadd-cycle-splitting/run.sh
```

脚本会分别编译三个变体，并在 `st` / `mt` / `cycle` 下运行功能模型，
汇总 `cycle` 模式的 `total_cycles` 到 `results/cycle_comparison.txt`。

## 预期结果

- 三个变体在三种模式下 host 校验通过（`<variant> validation ok`）
- `results/cycle_comparison.txt` 中三个 `total_cycles` 均为正整数
- 三种写法的 cycle 总数不应全部相同（否则对比失去意义）

## 说明

- `st` 与 `mt` 结果一致；`mt` 是 block 级并行
- `cycle` 使用 xcore tick 引擎（issue 预算 + 访存/arrive 延迟），是模型时间
- 观察开销差异时结合 `trace.txt` 与 `timeline.perfetto.json`
