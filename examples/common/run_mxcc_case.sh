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

case "$CASE" in
  vecadd) validation="vecadd validation ok" ;;
  fma_loop) validation="fma_loop host path ok" ;;
  shared_reverse) validation="shared_reverse mismatches=0" ;;
  atomic_reduction) validation="atomic_reduction value=257 expected=257" ;;
  *) validation="$CASE validation ok" ;;
esac

cmake --build "$BUILD_DIR" --target gpu_model_examples_demo \
  -j "${JOBS:-8}" >/dev/null

RESULT_DIR="$CASE_DIR/results"
MODEL_ROOT="$RESULT_DIR/model-text"
mkdir -p "$RESULT_DIR" "$MODEL_ROOT/$CASE_NAME"

if [[ "${GPU_MODEL_DISABLE_RUNTIME:-0}" == "1" ]] ||
   ! command -v mxcc >/dev/null 2>&1 ||
   [[ -z "${MACA_PATH:-}" ]] || [[ -z "${CUDA_PATH:-}" ]]; then
  echo "[mxcc-runtime] mxcc/C500 unavailable, falling back to committed fixture" >&2
  rm -rf "$RESULT_DIR/st" "$RESULT_DIR/mt" "$RESULT_DIR/cycle"
  for mode in st mt cycle; do
    "$BUILD_DIR/gpu_model_examples_demo" --case "$CASE" --mode "$mode" \
      --trace-dir "$RESULT_DIR/$mode" >/dev/null
    grep -q "$validation" "$RESULT_DIR/$mode/stdout.txt"
  done
  exit 0
fi

echo "[mxcc-runtime] compiling $CASE with mxcc"
mxcc -O2 -offload-arch=xcore1000 \
  -I"$CUDA_PATH/include" -L"$MACA_PATH/lib" -lruntime_cu \
  "$CASE_DIR/$CASE.cu" -o "$RESULT_DIR/$CASE.out"

echo "[mxcc-runtime] running $CASE on C500"
timeout 120 "$RESULT_DIR/$CASE.out" | tee "$RESULT_DIR/stdout.txt"
grep -q "$validation" "$RESULT_DIR/stdout.txt"

echo "[mxcc-runtime] extracting device .text"
mxobjdump-open --extract-elf "$RESULT_DIR/$CASE.out" \
  >"$RESULT_DIR/extract.log"
python3 "$ROOT/examples/common/extract_kernel_text.py" \
  "$RESULT_DIR/$CASE.out.0.out" "$MODEL_ROOT/$CASE_NAME/$CASE.text"

echo "[mxcc-runtime] executing $CASE in st/mt/cycle modes"
for mode in st mt cycle; do
  rm -rf "$RESULT_DIR/$mode"
  "$BUILD_DIR/gpu_model_examples_demo" --case "$CASE" \
    --text-dir "$MODEL_ROOT" --mode "$mode" \
    --trace-dir "$RESULT_DIR/$mode" >/dev/null
  grep -q "$validation" "$RESULT_DIR/$mode/stdout.txt"
  grep -q 'kernel_status=PASS' "$RESULT_DIR/$mode/trace.txt"
  grep -q 'Launch' "$RESULT_DIR/$mode/trace.txt"
  grep -q 'WaveStep' "$RESULT_DIR/$mode/trace.txt"
  grep -q 'Commit' "$RESULT_DIR/$mode/trace.txt"
  grep -q 'WaveExit' "$RESULT_DIR/$mode/trace.txt"
  grep -q 'ok=1' "$RESULT_DIR/$mode/launch_summary.txt"
  test -s "$RESULT_DIR/$mode/trace.jsonl"
  test -s "$RESULT_DIR/$mode/timeline.perfetto.json"
done

echo "[mxcc-runtime] $CASE PASS (st/mt/cycle)"
