# xcore1000 mxcc runtime pipeline

This directory compiles and runs real MACA/CUDA-style programs with the MetaX
`mxcc` toolchain, then feeds the generated xcore1000 device kernels into the
functional model.

## Programs

| Program | Validation |
|---|---|
| `vecadd.cu` | `C[i] = A[i] + B[i]` |
| `saxpy.cu` | `y[i] = 2.5 * x[i] + y[i]` |
| `fma_loop.cu` | five `v = v * 2 + 3` iterations per thread |
| `shared_reverse.cu` | `__shared__` + `__syncthreads()` reverse |
| `atomic_reduction.cu` | global `atomicAdd` sum `0..63` |

Each executable prints `PASS` only after copying results back and validating on
the host.

## Pipeline

```bash
./examples/xcore/mxcc/run_pipeline.sh
```

The script:

1. Builds `gpu_model_xcore_examples_demo`.
2. Compiles and runs all five runtime programs on the C500 device.
3. Compiles the four model-compatible kernels from `examples/xcore/0*` with
   `mxcc`.
4. Extracts the device ELF (`mxobjdump-open --extract-elf`), then extracts the
   first strong kernel symbol's `.text` slice with
   `extract_kernel_text.py`.
5. Runs `gpu_model_xcore_examples_demo --text-dir <extracted-text-root>` and
   validates all four functional-model cases.

Artifacts are written under `examples/xcore/mxcc/results/` (ignored by git):
`runtime/` for real GPU runs, `model/` for device ELFs, and `model-text/` for
the extracted kernels used by the functional model.

## Requirements

- `mxcc`, `mxobjdump-open`, `llvm-objcopy`, and `llvm-nm` on `PATH`
- `MACA_PATH` and `CUDA_PATH` (the cu-bridge headers) exported
- A C500 device visible to the MACA runtime

Environment overrides: `GPU_MODEL_BUILD_DIR`, `GPU_MODEL_MXCC_OUT`,
`GPU_MODEL_MXCC_MODEL_CASES`, `MXCC`, `MXOBJDUMP`.
