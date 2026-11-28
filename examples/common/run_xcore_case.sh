#!/usr/bin/env bash
set -euo pipefail

CASE="$1"
CASE_DIR="$(cd "$2" && pwd)"
ROOT="$(cd "$CASE_DIR/../.." && pwd)"
CASE_NAME="$(basename "$CASE_DIR")"
BUILD_DIR="${GPU_MODEL_BUILD_DIR:-}"
if [[ -z "$BUILD_DIR" ]]; then
  if [[ -d "$ROOT/build-ninja" ]]; then
    BUILD_DIR="$ROOT/build-ninja"
  else
    BUILD_DIR="$ROOT/build"
  fi
fi

cmake --build "$BUILD_DIR" --target gpu_model_xcore_examples_demo \
  -j "${JOBS:-8}" >/dev/null

if [[ "${GPU_MODEL_DISABLE_RUNTIME:-0}" == "1" ]] ||
   ! command -v mxcc >/dev/null 2>&1 ||
   [[ -z "${MACA_PATH:-}" ]] || [[ -z "${CUDA_PATH:-}" ]]; then
  echo "[xcore-runtime] mxcc/C500 unavailable, falling back to committed fixture"
  exec "$BUILD_DIR/gpu_model_xcore_examples_demo" --case "$CASE"
fi

OUT_DIR="$CASE_DIR/results/mxcc"
MODEL_ROOT="$CASE_DIR/results/model-text"
mkdir -p "$OUT_DIR" "$MODEL_ROOT/$CASE_NAME"

echo "[xcore-runtime] compiling $CASE with mxcc"
mxcc -O2 -offload-arch=xcore1000 \
  -I"$CUDA_PATH/include" -L"$MACA_PATH/lib" -lruntime_cu \
  "$CASE_DIR/$CASE.cu" -o "$OUT_DIR/$CASE.out"

echo "[xcore-runtime] running $CASE on C500"
timeout 120 "$OUT_DIR/$CASE.out" | tee "$OUT_DIR/runtime.stdout"
grep -q ' PASS' "$OUT_DIR/runtime.stdout"

echo "[xcore-runtime] extracting device .text"
mxobjdump-open --extract-elf "$OUT_DIR/$CASE.out" >"$OUT_DIR/extract.log"
python3 "$ROOT/examples/common/extract_kernel_text.py" \
  "$OUT_DIR/$CASE.out.0.out" "$MODEL_ROOT/$CASE_NAME/$CASE.text"

echo "[xcore-runtime] executing extracted kernel in the functional model"
"$BUILD_DIR/gpu_model_xcore_examples_demo" --case "$CASE" \
  --text-dir "$MODEL_ROOT" | tee "$OUT_DIR/model.stdout"
grep -q "status=PASS" "$OUT_DIR/model.stdout"
