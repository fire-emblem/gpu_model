#!/usr/bin/env bash
set -euo pipefail

CASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$CASE_DIR/../.." && pwd)"
OUT_DIR="$CASE_DIR/results"
mkdir -p "$OUT_DIR"

: "${MACA_PATH:?MACA_PATH is required}"
: "${CUDA_PATH:?CUDA_PATH (cu-bridge) is required}"

mxcc -O2 -offload-arch=xcore1000 \
  -I"$CUDA_PATH/include" -L"$MACA_PATH/lib" -lruntime_cu \
  "$CASE_DIR/saxpy.cu" -o "$OUT_DIR/saxpy.out"
timeout 120 "$OUT_DIR/saxpy.out" | tee "$OUT_DIR/stdout.txt"
grep -q ' PASS' "$OUT_DIR/stdout.txt"
