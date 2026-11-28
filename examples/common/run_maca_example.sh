#!/usr/bin/env bash
set -euo pipefail

CASE_DIR="$(cd "$1" && pwd)"
EXPECTED="$2"
shift 2

ROOT="$(cd "$CASE_DIR/../.." && pwd)"
OUT_DIR="$CASE_DIR/results"
mkdir -p "$OUT_DIR"

: "${MACA_PATH:?MACA_PATH is required}"
: "${CUDA_PATH:?CUDA_PATH (cu-bridge) is required}"

for name in "$@"; do
  src="$CASE_DIR/$name.cu"
  echo "[maca] compiling $name"
  mxcc -O2 -offload-arch=xcore1000 \
    -I"$CUDA_PATH/include" -I"$ROOT/examples/common" \
    -L"$MACA_PATH/lib" -lruntime_cu \
    "$src" -o "$OUT_DIR/$name.out"
  echo "[maca] running $name on C500"
  timeout 120 "$OUT_DIR/$name.out" | tee "$OUT_DIR/$name.stdout"
  grep -Eq "$EXPECTED" "$OUT_DIR/$name.stdout"
done
