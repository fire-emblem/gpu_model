#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$DIR/../../.." && pwd)"
BUILD_DIR="${GPU_MODEL_BUILD_DIR:-$ROOT/build-ninja}"
OUT_DIR="${GPU_MODEL_MXCC_OUT:-$DIR/results}"
MODEL_CASES_DIR="${GPU_MODEL_MXCC_MODEL_CASES:-$ROOT/examples/xcore}"

: "${MACA_PATH:?MACA_PATH is required}"
: "${CUDA_PATH:?CUDA_PATH (cu-bridge) is required}"
MXCC="${MXCC:-mxcc}"
MXOBJDUMP="${MXOBJDUMP:-mxobjdump-open}"

mkdir -p "$OUT_DIR/runtime" "$OUT_DIR/model" "$OUT_DIR/model-text"

echo "== building model demo =="
cmake --build "$BUILD_DIR" --target gpu_model_xcore_examples_demo \
  -j "${JOBS:-8}" >/dev/null

echo "== compiling and running runtime programs =="
for case in vecadd saxpy fma_loop shared_reverse atomic_reduction; do
  "$MXCC" -O2 -offload-arch=xcore1000 \
    -I"$CUDA_PATH/include" -L"$MACA_PATH/lib" -lruntime_cu \
    "$DIR/$case.cu" -o "$OUT_DIR/runtime/$case.out"
  timeout 120 "$OUT_DIR/runtime/$case.out" | tee "$OUT_DIR/runtime/$case.stdout"
  grep -q ' PASS' "$OUT_DIR/runtime/$case.stdout"
done

echo "== compiling model-compatible kernels and extracting device .text =="
model_cases=(
  "01-vecadd vecadd"
  "02-fma-loop fma_loop"
  "03-shared-reverse shared_reverse"
  "04-atomic-reduction atomic_reduction"
)
for entry in "${model_cases[@]}"; do
  set -- $entry
  case_dir="$1"
  case_name="$2"
  mkdir -p "$OUT_DIR/model-text/$case_dir"
  "$MXCC" -O2 -offload-arch=xcore1000 \
    -I"$CUDA_PATH/include" -L"$MACA_PATH/lib" -lruntime_cu \
    "$MODEL_CASES_DIR/$case_dir/$case_name.cu" -o "$OUT_DIR/model/$case_name.out"
  "$MXOBJDUMP" --extract-elf "$OUT_DIR/model/$case_name.out" \
    >"$OUT_DIR/model/$case_name.extract.log"
  python3 "$DIR/extract_kernel_text.py" \
    "$OUT_DIR/model/$case_name.out.0.out" \
    "$OUT_DIR/model-text/$case_dir/$case_name.text"
done

echo "== executing mxcc-compiled kernels in the functional model =="
"$BUILD_DIR/gpu_model_xcore_examples_demo" --text-dir "$OUT_DIR/model-text" \
  | tee "$OUT_DIR/model/stdout.txt"
grep -q 'case=vecadd status=PASS' "$OUT_DIR/model/stdout.txt"
grep -q 'case=fma_loop status=PASS' "$OUT_DIR/model/stdout.txt"
grep -q 'case=shared_reverse status=PASS' "$OUT_DIR/model/stdout.txt"
grep -q 'case=atomic_reduction status=PASS' "$OUT_DIR/model/stdout.txt"

echo "pipeline PASS"
