# 03 Shared Reverse

第一个明确依赖 shared memory 和 block 内同步的 MACA/xcore 例子。

它用一个直观的“block 内逆序写回”验证：

- shared memory 读写是否正确
- `__syncthreads()`（xcore barrier）是否真的起到同步作用
- block 内线程之间的数据可见性是否符合预期

## 运行方式

```bash
./examples/03-shared-reverse/run.sh
```

脚本会：

1. 用 `mxcc` 编译 [shared_reverse.cu](shared_reverse.cu) 并在 C500 上校验
2. 提取 device ELF（无工具链时使用已提交 fixture）
3. 以 `st` / `mt` / `cycle` 运行功能模型
4. 检查 `stdout.txt` 是否包含 `shared_reverse mismatches=0`

## 预期结果

- 三个模式的 `stdout.txt` 都包含 `shared_reverse mismatches=0`
- `launch_summary.txt` 含 `ok=1`
- `trace.txt` 能看到 barrier 事件（`[event:wave_exit]` 与 barrier 行）且 `[SUMMARY]` 为 `PASS`
- `cycle` 模式必须与 `functional` 结果一致（barrier 汇合在 tick 引擎中建模）

## 建议观察项

- barrier 前后的 shared 访问顺序
- `cycle` 模式下 barrier release 的模型周期
- 更复杂的多次 barrier 请看 `08-conditional-multibarrier`
