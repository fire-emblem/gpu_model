#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$DIR/../.." && pwd)"
BUILD_DIR="${GPU_MODEL_BUILD_DIR:-$ROOT/build-ninja}"
OUT_DIR="${GPU_MODEL_EXAMPLES_OUT:-$ROOT/examples/results/mxcc}"

: "${MACA_PATH:?MACA_PATH is required}"
: "${CUDA_PATH:?CUDA_PATH (cu-bridge) is required}"
MXCC="${MXCC:-mxcc}"
MXOBJDUMP="${MXOBJDUMP:-mxobjdump-open}"

mkdir -p "$OUT_DIR/runtime" "$OUT_DIR/model" "$OUT_DIR/model-text"

echo "== building model demo =="
cmake --build "$BUILD_DIR" --target gpu_model_examples_demo \
  -j "${JOBS:-8}" >/dev/null

cases=(
  "01-vecadd-basic vecadd"
  "02-fma-loop fma_loop"
  "03-shared-reverse shared_reverse"
  "04-atomic-reduction atomic_reduction"
)
runtime_cases=("${cases[@]}" "23-saxpy saxpy")

echo "== compiling and running mxcc programs on C500 =="
for entry in "${runtime_cases[@]}"; do
  set -- $entry
  case_dir="$1"
  case_name="$2"
  "$MXCC" -O2 -offload-arch=xcore1000 \
    -I"$CUDA_PATH/include" -L"$MACA_PATH/lib" -lruntime_cu \
    "$ROOT/examples/$case_dir/$case_name.cu" -o "$OUT_DIR/runtime/$case_name.out"
  timeout 120 "$OUT_DIR/runtime/$case_name.out" \
    | tee "$OUT_DIR/runtime/$case_name.stdout"
  grep -Eq 'PASS|validation ok|host path ok|mismatches=0|expected=257' \
    "$OUT_DIR/runtime/$case_name.stdout"
done

echo "== extracting device .text for functional-model cases =="
for entry in "${cases[@]}"; do
  set -- $entry
  case_dir="$1"
  case_name="$2"
  mkdir -p "$OUT_DIR/model-text/$case_dir"
  cp "$OUT_DIR/runtime/$case_name.out" "$OUT_DIR/model/$case_name.out"
  "$MXOBJDUMP" --extract-elf "$OUT_DIR/model/$case_name.out" \
    >"$OUT_DIR/model/$case_name.extract.log"
  python3 "$DIR/extract_kernel_text.py" \
    "$OUT_DIR/model/$case_name.out.0.out" \
    "$OUT_DIR/model-text/$case_dir/$case_name.text"
done

echo "== executing mxcc-compiled kernels in the functional model =="
"$BUILD_DIR/gpu_model_examples_demo" --text-dir "$OUT_DIR/model-text" \
  | tee "$OUT_DIR/model/stdout.txt"
grep -q 'case=vecadd status=PASS' "$OUT_DIR/model/stdout.txt"
grep -q 'case=fma_loop status=PASS' "$OUT_DIR/model/stdout.txt"
grep -q 'case=shared_reverse status=PASS' "$OUT_DIR/model/stdout.txt"
grep -q 'case=atomic_reduction status=PASS' "$OUT_DIR/model/stdout.txt"

echo "pipeline PASS"
