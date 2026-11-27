# xcore examples (xcore1000 / C500)

Functional-model examples built from real `mxcc` xcore1000 device text.

Each case stores the extracted `.text` bytes and the original CUDA source used to
produce them. The model does not need a GPU or ROCm to run these cases; `mxcc` is
only needed when regenerating the fixture.

## Cases

| Case | Source | Fixture | Validation |
|---|---|---|---|
| `01-vecadd` | `vecadd.cu` | `vecadd.text` | `C[i] = A[i] + B[i]` |
| `02-fma-loop` | `fma_loop.cu` | `fma_loop.text` | unrolled `v = v*2+3` → 45 |
| `03-shared-reverse` | `shared_reverse.cu` | `shared_reverse.text` | shared-memory reverse |
| `04-atomic-reduction` | `atomic_reduction.cu` | `atomic_reduction.text` | global atomicAdd sum (2016) |

## Build and run

```bash
cmake --preset dev-fast
cmake --build --preset dev-fast --target gpu_model_xcore_examples_demo

./examples/xcore/01-vecadd/run.sh
./examples/xcore/02-fma-loop/run.sh
./examples/xcore/03-shared-reverse/run.sh
./examples/xcore/04-atomic-reduction/run.sh

# all cases
./examples/xcore/run_all.sh

# direct
./build-ninja/gpu_model_xcore_examples_demo --case vecadd
```

## mxcc runtime pipeline

`examples/xcore/mxcc/` contains five validated CUDA-style programs that are
compiled and executed with the real MetaX `mxcc`/C500 toolchain, plus a pipeline
that extracts the generated device `.text` and executes those kernels in the
functional model:

```bash
./examples/xcore/mxcc/run_pipeline.sh
```

See [mxcc/README.md](./mxcc/README.md) for details. The model demo also accepts
`--text-dir <root>` to run freshly extracted kernels instead of the committed
fixtures.

Results are written under each case's `results/stdout.txt`.

## Regenerating a fixture

```bash
CUDA_INC=$CUDA_PATH/include
MACA_LIB=$MACA_PATH/lib
mxcc -O2 -offload-arch=xcore1000 -I"$CUDA_INC" -L"$MACA_LIB" -lruntime_cu \
  vecadd.cu -o vecadd.out
mxobjdump-open --extract-elf vecadd.out
llvm-objdump-open -d vecadd.out.0.out
```

The committed `.text` slices are the kernel symbol ranges from the extracted
`elf64-metaxgpu` image; trailing zero padding is ignored by the decoder.

## Current model boundary

The functional machine currently executes a single wave per block for these
cases. Multi-wave `barrier` synchronization and the wider ISA are the next
extension points; see `docs/architecture/xcore1000/model-architecture-analysis.md`.
