#!/usr/bin/env bash
set -euo pipefail

CASE="$1"
CASE_DIR="$2"
ROOT="$(cd "$CASE_DIR/../.." && pwd)"
BUILD_DIR="${GPU_MODEL_BUILD_DIR:-}"
if [[ -z "$BUILD_DIR" ]]; then
  if [[ -d "$ROOT/build-ninja" ]]; then
    BUILD_DIR="$ROOT/build-ninja"
  else
    BUILD_DIR="$ROOT/build"
  fi
fi

cmake --build "$BUILD_DIR" --target gpu_model_xcore_examples_demo -j "${JOBS:-8}" >/dev/null
OUT_DIR="$CASE_DIR/results"
mkdir -p "$OUT_DIR"
"$BUILD_DIR/gpu_model_xcore_examples_demo" --case "$CASE" | tee "$OUT_DIR/stdout.txt"
grep -q 'status=PASS' "$OUT_DIR/stdout.txt"
